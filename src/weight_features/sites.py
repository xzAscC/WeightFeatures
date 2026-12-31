"""Write sites of a model: the MLP output matrix and the attention output matrix."""

from dataclasses import dataclass

import torch

from .models import Layer, layers, weight
from .spectral import band_spectrum, blockwise, quantization_floor

KINDS = ("down", "o_proj")
PATHWAYS = (*KINDS, "down+o_proj")


@dataclass(eq=False)
class Site:
    """One residual write, with the fields that every edit and capture reads.

    Hooks on down receive the input of the write and return its raw output. The
    output norm of a post-norm model follows as mlp_post, whichever kind it is.
    """

    layer: Layer
    index: int
    kind: str

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"unknown write site: {self.kind}")

    @property
    def block(self):
        return self.layer.block

    @property
    def post(self):
        return self.layer.post

    @property
    def parallel(self):
        return self.layer.parallel

    @property
    def heads(self):
        return self.layer.heads

    @property
    def down(self):
        return self.layer.down if self.kind == "down" else self.layer.out

    @property
    def mlp_post(self):
        return self.layer.mlp_post if self.kind == "down" else self.layer.attn_post

    @property
    def W_down(self):
        return weight(self.down).float()

    @property
    def token_only(self):
        """Whether the write sees nothing but the last token."""
        return self.kind == "down" and self.index == 0 and self.layer.parallel

    @property
    def name(self):
        return f"{self.index}/{self.kind}"


def sites(model, pathway="down"):
    """Write sites in the order in which a forward pass reaches them."""
    if pathway not in PATHWAYS:
        raise ValueError(f"unknown pathway: {pathway}")
    # Attention runs before the MLP of its block, also where both are parallel.
    kinds = [kind for kind in ("o_proj", "down") if kind in pathway.split("+")]
    return [
        Site(layer, index, kind)
        for index, layer in enumerate(layers(model))
        for kind in kinds
    ]


def site_numbers(indices, pathway):
    """Positions of whole layers in the list that sites() returns."""
    count = len(pathway.split("+"))
    return [count * index + j for index in indices for j in range(count)]


def head_gauge(layer):
    """FP64 Cholesky factors [heads, h, h] of V V.T, the metric of head inputs.

    Replacing O by O A and V by A^-1 V changes no output of a head but does change the
    singular values of O. Those of O L do not depend on A when L L.T = V V.T. Query
    heads that share a value head share its factor.
    """
    return value_gauge(torch.stack([layer.factors(p)[1] for p in range(layer.heads)]))


def value_gauge(values):
    v = values.double()
    metric = v @ v.mT
    scale = metric.diagonal(dim1=-2, dim2=-1).mean(-1)
    if not torch.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("degenerate value head")
    # A fixed isotropic ridge is not equivariant to a change of value coordinates.
    # Only add it to heads where the exact Cholesky factor does not exist.
    lower, info = torch.linalg.cholesky_ex(metric)
    if info.any():
        bad = info != 0
        ridge = (
            scale[bad, None, None]
            * torch.eye(v.size(1), device=v.device, dtype=v.dtype)
            * 1e-12
        )
        lower[bad] = torch.linalg.cholesky(metric[bad] + ridge)
    return lower


def site_gauge(site):
    return None if site.kind == "down" else head_gauge(site.layer)


def canonical(matrix, gauge):
    """The matrix whose spectrum is studied, in FP64."""
    matrix = matrix.double()
    if gauge is None:
        return matrix
    # matrix @ diag(L_p) is the transpose of diag(L_p.T) @ matrix.T.
    return blockwise(gauge.transpose(1, 2), matrix.T).T


def canonical_input(x, gauge):
    """Express columns of native write inputs in the coordinates of canonical()."""
    if gauge is None:
        return x.double()
    count, h, _ = gauge.shape
    blocks = x.to(gauge).reshape(count, h, -1)
    return torch.linalg.solve_triangular(gauge, blocks, upper=False).reshape(x.shape)


def released_write(site):
    from .models import stored_write

    checkpoint = getattr(site.down, "_wf_checkpoint", None)
    if checkpoint is not None:
        return stored_write(checkpoint, site.index, site.kind)
    return site.W_down.cpu()


def update_floor(site, parent, gauge=None):
    scale = None if gauge is None else gauge.norm(dim=2).flatten()
    # The pipeline attaches release tensors lazily, before canonicalization
    # can mask their original storage precision.
    current, old = [released_write(s) for s in (site, parent)]
    factors = [
        torch.as_tensor(getattr(s.down, "_wf_scale", 1.0)) for s in (site, parent)
    ]
    multiplier = torch.maximum(*factors)
    if scale is not None:
        multiplier = multiplier * scale.cpu()
    return quantization_floor(current, old, multiplier)


def truncate_update(spec, site, parent):
    """Apply the release floor to a legacy leading SVD without changing its signs."""
    floor = update_floor(site, parent)
    k = int((spec.s > floor).sum())
    if k < len(spec.s):
        spec.rank = k
        spec.u, spec.s, spec.v = spec.u[:, :k], spec.s[:k], spec.v[:, :k]
    spec.quant_floor = floor
    return spec


def site_spectrum(site, band="leading", *, parent=None, quant_floor=0.0, device=None):
    """One band of a write, or of its update from parent, for native inputs.

    The right vectors are pulled back, so z @ v * s are the coordinates of the write
    in the basis u for the native input z. An update uses the gauge of the parent.
    """
    matrix = site.W_down
    if device is not None:
        matrix = matrix.to(device)
    if parent is not None:
        matrix = matrix - parent.W_down.to(matrix.device)
    gauge = site_gauge(site if parent is None else parent)
    if gauge is not None:
        gauge = gauge.to(matrix.device)
    if parent is not None:
        quant_floor = max(quant_floor, update_floor(site, parent, gauge))
    spec = band_spectrum(canonical(matrix, gauge), band, quant_floor=quant_floor)
    spec.quant_floor = quant_floor
    if gauge is None:
        return spec
    # V.T @ L^-1 @ z = (L^-T @ V).T @ z
    inverse = torch.linalg.inv(gauge).transpose(1, 2)
    spec.v = blockwise(inverse, spec.v.double()).float().contiguous()
    spec.gauge = inverse.float()
    return spec
