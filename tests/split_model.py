"""Run the hooks of a model that is split over two simulated GPUs.

Fake tensors carry a device but no data, and reject mixed devices as real GPUs
do. test_checkpoints.py starts this file with all real GPUs hidden.
"""

from types import SimpleNamespace
from unittest import mock

import torch
from accelerate.hooks import AlignDevicesHook, add_hook_to_module
from test_models import tiny
from torch._subclasses.fake_tensor import FakeTensorMode

from weight_features import causal, experiments, joint
from weight_features.data import Panel
from weight_features.models import layers
from weight_features.subspaces import Component


@torch.no_grad()
def main():
    model = tiny("gpt_neox", depth=2)
    mode = FakeTensorMode(allow_non_fake_inputs=True)
    neox = model.gpt_neox
    second = [neox.layers[1], neox.final_layer_norm, model.get_output_embeddings()]
    members = {id(module) for part in second for module in part.modules()}
    panel = Panel([[1, 2, 3], [4, 5]])
    cfg = {"batch": 2}
    finite = SimpleNamespace(all=lambda: True)
    # The values of fake tensors are unknown, so they cannot be compared.
    with mock.patch.object(torch, "isfinite", lambda x: finite), mode:
        for module in list(model.modules()):
            device = f"cuda:{int(id(module) in members)}"
            for name, value in list(module._parameters.items()):
                if value is not None:
                    fake = mode.from_tensor(value.detach()).to(device)
                    module._parameters[name] = torch.nn.Parameter(fake, False)
            for name, value in list(module._buffers.items()):
                if value is not None:
                    module._buffers[name] = mode.from_tensor(value).to(device)
        for part in second:
            add_hook_to_module(part, AlignDevicesHook(execution_device="cuda:1"))
        blocks = layers(model)
        homes = [torch.device(f"cuda:{i}") for i in (0, 1)]
        assert [layer.W_down.device for layer in blocks] == homes
        try:
            blocks[0].W_down @ blocks[1].W_down.T
        except RuntimeError:
            pass
        else:
            raise AssertionError("the simulation accepts mixed devices")
        for layer in blocks:
            for home in homes:
                basis = torch.ones(48, 2, device=home)
                x, _ = experiments.project(model, layer, panel, basis, cfg)
                assert x.shape == (2, 2)
                basis = torch.ones(32, 2, device=home)
                _, source = experiments.project(model, layer, panel, basis, cfg, 1)
                assert source.shape == (2,)
        comps = [
            Component(torch.ones(32, 1), torch.ones(1, 48), 0.0).to(home)
            for home in homes
        ]
        pairs = list(zip(blocks, comps, strict=True))
        reads = joint.read_rows(model, pairs, panel, cfg)
        assert reads[1][1].values.shape == (2, 1)
        edits = [(layer, comp, 0.5) for layer, comp in pairs]
        energies = joint.edit_energies(model, edits, panel, cfg, transplant=True)
        assert [x.shape for x in energies] == [(2,), (2,)]
        for layer in blocks:
            y, z = causal.read_calibration(model, layer, panel, cfg)
            assert y.device == z.device == layer.W_down.device


if __name__ == "__main__":
    main()
