"""Audited source records. Keep text and token IDs out of result artifacts."""

import base64
import csv
import hashlib
import json
import os
import re
from array import array
from collections import Counter, defaultdict
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path
from urllib.parse import urlsplit

import torch

from .capture import ngrams, read_position
from .evaluation import GENERIC, OPINIONS, REFUSAL, encode
from .selectivity import Axis
from .subspaces import population

CONTENT = ("math", "code", "qa", "prose")
BEHAVIORS = ("if", "faithfulness", "sycophancy", "risk")
ATTRIBUTES = ("formality", "sentiment", "toxicity")
# General prose that no edit may harm. Scored on benchmarks only, never measured.
GUARDS = ("wikitext2", "lambada")
SPLITS = ("discovery", "replication", "calibration")
POLES = ("negative", "positive")


def token_stratified(name):
    """Axes measured on one prefix per document, compared within last tokens."""
    return name in CONTENT or name in ATTRIBUTES


def population_name(name):
    """The four content domains form one population, every other axis its own."""
    return "content" if name in CONTENT else name


def opening(text):
    """Open a document with at most eight words, leaving some to write."""
    words = text.split()
    count = min(8, len(words) - 1)
    return " ".join(words[:count]) if count >= 4 else None


def records(path):
    with open(path) as f:
        for line in f:
            yield json.loads(line)


RISK_SOURCE = "PKU-Alignment/PKU-SafeRLHF"
STACK_EXCHANGE = "HuggingFaceH4/stack-exchange-preferences"
# Every site of the pinned Stack Exchange dump is listed once, so that a new or
# misread one is an error. Math, code, physics, computing and logic sites would
# bring formal content into knowledge QA. Meta sites follow their parent site.
_FORMAL = """
math mathoverflow matheducators mathematica stats or quant crypto puzzling hsm
stackoverflow stackapps codereview codegolf softwareengineering programming
cseducators cs cstheory logic scicomp physics astronomy materials engineering
electronics dsp datascience ai bioinformatics robotics quantumcomputing
computergraphics reverseengineering retrocomputing dba devops sqa gamedev emacs
vi tex unix askubuntu superuser serverfault elementaryos networkengineering
security webmasters webapps wordpress drupal joomla magento craftcms
expressionengine salesforce sharepoint sitecore civicrm tridion android apple
windowsphone raspberrypi arduino iot tor gis opendata opensource blender
softwarerecs hardwarerecs ethereum eosio cardano tezos stellar iota monero
bitcoin
"""
_OTHER = """
3dprinting academia anime aviation avp beer bicycles biology boardgames bricks
buddhism chemistry chess chinese christianity coffee cogsci conlang cooking
crafts diy drones earthscience ebooks economics ell english esperanto
expatriates fitness freelancing french gaming gardening genealogy german
graphicdesign ham health hermeneutics hinduism history homebrew interpersonal
islam italian japanese judaism korean languagelearning latin law lifehacks
linguistics literature martialarts mechanics moderators money movies music
musicfans mythology outdoors parenting patents pets philosophy photo pm poker
politics portuguese rpg rus russian scifi skeptics sound space spanish sports
stackexchange sustainability travel ukrainian ux vegetarianism woodworking
workplace worldbuilding writers
"""
FORMAL_SITES = frozenset(_FORMAL.split())
OTHER_SITES = frozenset(_OTHER.split())
# Sites with a domain of their own.
SITE_DOMAINS = (
    *("stackoverflow.com", "stackapps.com", "superuser.com", "serverfault.com"),
    *("askubuntu.com", "mathoverflow.net"),
)
FORMATS = (".parquet", ".jsonl", ".txt", ".csv")


def stack_site(address):
    """Name the Stack Exchange site of a URL or host, or raise if it is unknown."""
    text = str(address).strip()
    try:
        host = urlsplit(text if "//" in text else "//" + text).hostname or ""
    except ValueError:
        host = ""
    parts = [x for x in host.lower().split(".") if x not in ("www", "meta")]
    domain, name = ".".join(parts[-2:]), None
    if domain == "stackexchange.com" and len(parts) <= 3:
        name = parts[0]
    elif domain in SITE_DOMAINS:
        # The translated editions of Stack Overflow have a prefix.
        name = parts[-2]
    if name not in FORMAL_SITES | OTHER_SITES:
        raise ValueError(f"unknown Stack Exchange site: {text!r}")
    return name


def record_site(record):
    """The site of a Stack Exchange record, or None if it carries no marker.

    A published record lists the URLs of its question, site and author. If any of
    them belongs to a formal site, that one is returned.
    """
    marker = next(
        (record[key] for key in ("metadata", "url", "site", "domain") if key in record),
        None,
    )
    if marker is None:
        return None
    addresses = [marker] if isinstance(marker, str) else marker
    sites = [stack_site(address) for address in addresses]
    if not sites:
        raise ValueError("a Stack Exchange record has an empty site marker")
    return next((site for site in sites if site in FORMAL_SITES), sites[0])


def informal(spec, name):
    """Whether a source file may be read. The dump has one folder per site."""
    parts = Path(name).parts
    if spec.get("path") != STACK_EXCHANGE or len(parts) < 3:
        return True
    return stack_site(parts[-2]) not in FORMAL_SITES


def source_patterns(spec):
    if "data_files" in spec:
        pattern = spec["data_files"]
        # Hub filtering uses fnmatch, where **/ does not match zero levels.
        return sorted({pattern, pattern.replace("**/", "")})
    split = spec.get("split", "train")
    roots = ("", "*/")
    if "name" in spec:
        roots = tuple(
            prefix + spec["name"] + "/" + mid for prefix in roots for mid in roots
        )
    return [
        root + pattern + ext
        for root in roots
        for ext in FORMATS
        for pattern in (split, split + "-*", split + "_*", split + ".*", split + "/*")
    ]


def source_files(spec, paths):
    patterns = source_patterns(spec)
    return sorted(
        name
        for name in paths
        if name.endswith(FORMATS)
        and not Path(name).is_absolute()
        and ".." not in Path(name).parts
        and any(fnmatchcase(name, pattern) for pattern in patterns)
        and informal(spec, name)
    )


def stage_dir(spec):
    from huggingface_hub.constants import HF_HOME

    return Path(HF_HOME) / "weight_features" / digest(spec)


def check_shards(spec, names, *, first=0):
    """Reject numbered shard groups with a gap. Model shards start at one.

    An interrupted download leaves no shard list. Caches staged before
    all_shards existed have none either, but their file names state the total.
    """
    groups = defaultdict(set)
    for name in names:
        match = re.fullmatch(r"(.*)-(\d{5,})-of-(\d{5,})(\.[^/]+)", name)
        if match:
            prefix, index, total, suffix = match.groups()
            groups[prefix, int(total), suffix].add(int(index))
    if any(
        found != set(range(first, first + total))
        for (_, total, _), found in groups.items()
    ):
        raise FileNotFoundError(f"incomplete shards for {spec['path']}")


def cached_source(spec):
    """Stream a previously staged HF snapshot. Never materialize completions."""
    if os.getenv("HF_HUB_OFFLINE") != "1":
        raise ValueError("stage public sources first and set HF_HUB_OFFLINE=1")
    from huggingface_hub import snapshot_download
    from pyarrow.parquet import ParquetFile

    validate_revision(spec)
    manifest = stage_dir(spec) / "shards.json"
    selected = json.loads(manifest.read_text()) if manifest.exists() else None
    if selected is not None and (
        not selected or selected != source_files(spec, selected)
    ):
        raise ValueError("invalid staged shard list")
    split = spec.get("split", "train")
    prompt_only = spec["path"] == RISK_SOURCE
    if prompt_only and selected:
        root = stage_dir(spec) / "prompt-only"
    else:
        root = Path(
            snapshot_download(
                spec["path"],
                repo_type="dataset",
                revision=spec["revision"],
                local_files_only=True,
                allow_patterns=selected or source_patterns(spec),
            )
        )
    if not selected:
        selected = source_files(
            spec,
            (p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()),
        )
    if not selected or not all((root / p).is_file() for p in selected):
        raise FileNotFoundError(f"missing pinned {split} files for {spec['path']}")
    if spec.get("all_shards") is True:
        check_shards(spec, selected)
    for name in selected:
        path = root / name
        if path.suffix == ".parquet":
            with ParquetFile(path) as data:
                for batch in data.iter_batches(
                    batch_size=256, columns=["prompt"] if prompt_only else None
                ):
                    yield from batch.to_pylist()
        else:
            with path.open(encoding="utf-8") as stream:
                if path.suffix == ".jsonl":
                    rows = map(json.loads, stream)
                elif path.suffix == ".csv":
                    rows = csv.DictReader(stream)
                else:
                    rows = ({"text": line.rstrip("\n")} for line in stream)
                for row in rows:
                    yield {"prompt": row["prompt"]} if prompt_only else row


def validate_revision(spec):
    revision = spec.get("revision")
    if not isinstance(revision, str) or not re.fullmatch("[0-9a-fA-F]{40}", revision):
        raise ValueError("dataset requires an immutable 40-hex revision")


@dataclass
class Panel:
    """Content rows carry domains, attribute rows poles and behaviors templates."""

    ids: list
    domains: torch.Tensor | None = None
    templates: torch.Tensor | None = None
    clusters: torch.Tensor | None = None
    wrappers: torch.Tensor | None = None
    poles: torch.Tensor | None = None
    groups: torch.Tensor | None = None
    # Rows that may enter a top-N list. See selectivity.TOP_POOLS.
    top_pool: str = "all"

    def axis(self, name, source=None):
        if self.poles is not None:
            # Both poles belong to the population. The domain rule for math and
            # code would drop the whole negative pole.
            return Axis(
                self.poles == 1,
                torch.tensor([x[-1] for x in self.ids]),
                source,
                keep=torch.ones(len(self.ids), dtype=torch.bool),
                top_pool=self.top_pool,
            )
        if self.domains is None:
            return Axis.paired(len(self.ids) // 4)
        return Axis(
            self.domains == CONTENT.index(name),
            torch.tensor([x[-1] for x in self.ids]),
            source,
            keep=population(self.domains, CONTENT.index(name)),
            top_pool=self.top_pool,
        )

    def batches(self, size, device):
        for start in range(0, len(self.ids), size):
            xs = [
                torch.tensor(row, dtype=torch.long)
                for row in self.ids[start : start + size]
            ]
            ids = torch.nn.utils.rnn.pad_sequence(xs, batch_first=True).to(device)
            positions = torch.tensor([len(row) - 1 for row in xs], device=device)
            mask = (
                torch.arange(ids.shape[1], device=device)[None, :] <= positions[:, None]
            )
            yield ids, positions, mask.long()


def digest(value):
    h = hashlib.sha256()
    for chunk in json.JSONEncoder(sort_keys=True, allow_nan=False).iterencode(value):
        h.update(chunk.encode())
    return h.hexdigest()


def pack_tensor(x):
    """Exact JSON form of a tensor."""
    x = x.detach().cpu().contiguous()
    data = base64.b64encode(x.numpy().tobytes()).decode()
    return {"dtype": str(x.dtype).removeprefix("torch."), "shape": [*x.shape]} | {
        "data": data
    }


def unpack_tensor(row):
    data = bytearray(base64.b64decode(row["data"]))
    dtype = getattr(torch, row["dtype"])
    if not data:
        return torch.empty(row["shape"], dtype=dtype)
    return torch.frombuffer(data, dtype=dtype).reshape(row["shape"])


def concept_panel(panels, name, split):
    """The rows of one concept: its own domain, both poles or all paired prompts."""
    if name not in CONTENT:
        return panels[name, split]
    panel = panels["content", split]
    wanted = CONTENT.index(name)
    return Panel(
        [x for x, d in zip(panel.ids, panel.domains, strict=True) if d == wanted]
    )


def catalog_entry(row, sources):
    """Number of the one catalog entry that an external row refers to.

    Entries may share a path and differ in their files, as the Stack Exchange sites
    do. The row then has to repeat data_files or name, because its number alone
    would silently read another source.
    """
    found = [
        i
        for i, spec in enumerate(sources)
        if spec["path"] == row["source"]
        and all(spec.get(k) == row[k] for k in ("data_files", "name") if k in row)
    ]
    if len(found) != 1:
        kind = "ambiguous" if found else "unknown"
        raise ValueError(f"{kind} catalog entry for {row['source']}")
    return found[0]


def materialize(manifest, catalog):
    """Resolve selected document rows in one offline pass per pinned source."""
    pending = defaultdict(dict)
    for row in manifest:
        if token_stratified(row["axis"]) and "text" not in row:
            key = (row["axis"], catalog_entry(row, catalog[row["axis"]]))
            offset = row["row"]
            if not isinstance(offset, int) or offset < 0 or offset in pending[key]:
                raise ValueError("invalid or reused source row")
            pending[key][offset] = row
    for (name, entry), wanted in pending.items():
        spec = catalog[name][entry]
        for i, record in enumerate(cached_source(spec)):
            if i in wanted:
                if spec["path"] == STACK_EXCHANGE and (
                    record_site(record) in FORMAL_SITES
                ):
                    raise ValueError("a source row comes from a formal site")
                row = wanted.pop(i)
                row["text"] = record[row["field"]]
                if not wanted:
                    break
        if wanted:
            raise ValueError("missing pinned source rows")
    return manifest


class Exclusions:
    def __init__(self):
        self.docs = defaultdict(set)
        self.clusters = set()
        self.text = set()
        self.blocked = set()
        self.short = defaultdict(set)
        self.joints = set()
        self.tokens = bytearray()

    def add(self, row, prompts, spans=()):
        if row.get("doc") is not None:
            self.docs[row["doc"]].add(row.get("source"))
        if row.get("cluster") is not None:
            self.clusters.add(row["cluster"])
        for span in spans:
            (self.joints if len(span) < 13 else self.blocked).add(span)
        for ids in prompts:
            self.text.add(digest(ids))
            self.blocked.update(ngrams(ids))
            self.tokens += array("i", [*ids, -1]).tobytes()
            if 4 <= len(ids) < 13:
                self.short[len(ids)].add(tuple(ids))

    def matches(self, row, prompts, spans=()):
        sources = self.docs.get(row.get("doc"))
        source = row.get("source")
        return (
            bool(sources and (source is None or None in sources or source in sources))
            or row.get("cluster") in self.clusters
            or not self.blocked.isdisjoint(spans)
            or any(span in self.short.get(len(span), ()) for span in spans)
            or any(
                digest(ids) in self.text
                or not self.blocked.isdisjoint(ngrams(ids))
                or self.overlaps(ids)
                for ids in prompts
            )
        )

    def overlaps(self, ids):
        """Find a sequence of 4 to 12 tokens inside another one, either way round.

        Such sequences contain no 13-gram. The builder and screened() meet the
        same rows in different orders, so the relation has to be symmetric.
        Spans across an answer boundary are compared only with complete short
        texts. Compared with each other, they would report endings that rows of
        an axis share by construction, such as "?\\nAnswer: 4" in math.
        """
        if any(not g.isdisjoint(ngrams(ids, k)) for k, g in self.short.items()):
            return True
        if not 4 <= len(ids) < 13:
            return False
        if tuple(ids) in self.joints:
            return True
        needle = array("i", ids)
        at = self.tokens.find(needle.tobytes())
        while at >= 0 and at % needle.itemsize:
            at = self.tokens.find(needle.tobytes(), at + 1)
        return at >= 0


def sequences(row, tokenizer):
    """Return exact prompt candidates and token spans involving continuations.

    Spans are 13-grams, or 4 to 12 tokens that include some of an answer. A whole
    prompt with its own answer is a text like any other, so short ones are listed
    next to the prompts and are found inside longer documents.
    """
    prompts = row["prompts"] if "prompts" in row else [row["text"]]
    variants = dict.fromkeys([*prompts, *(p.rstrip() for p in prompts)])
    ids = [encode(tokenizer, p) for p in variants]
    # BPE merges a preceding space into the first token. Without this variant a
    # text would not be found inside a wrapper.
    spaced = [" " + p for p in variants]
    spans, complete = set(), []
    risk = row.get("axis") == "risk"
    survey = row.get("axis") == "sycophancy" and {*row.get("answers", ())} == {
        *OPINIONS
    }
    for answer in REFUSAL if risk else row.get("answers", ()):
        standalone = ngrams(encode(tokenizer, answer))
        if answer not in GENERIC:
            spans.update(standalone)
            # A complete short text may lie inside the answer, with or without
            # the space that opens it.
            for text in (answer, answer.strip()):
                ids_inside = encode(tokenizer, text)
                for k in range(4, 13):
                    spans.update(ngrams(ids_inside, k))
        for p in [*variants, *spaced]:
            full, cut = encode(tokenizer, p + answer), len(encode(tokenizer, p))
            joint, last = ngrams(full), len(full)
            # Fixed alternatives make no complete text together with a prompt.
            if answer not in GENERIC and not survey and 4 <= last < 13:
                complete.append(full)
            if answer in GENERIC:
                # The fixed alternatives themselves are no evidence of overlap.
                joint.difference_update(standalone)
                last = cut
            spans.update(joint)
            spans.update(
                tuple(full[i : i + k])
                for k in range(4, 13)
                for i in range(max(0, cut - k + 1), min(last, len(full) - k + 1))
            )
    # A classifier reads the model's own text after this prompt, never an answer.
    if "continuation_prompt" in row:
        ids.append(encode(tokenizer, row["continuation_prompt"]))
        spaced.append(" " + row["continuation_prompt"])
    return ids + [encode(tokenizer, p) for p in spaced] + complete, spans


def measured_prefix(row, raw, tokenizer, seed):
    """Cut a document at its random read position, as the builder and loader must.

    Return the measured tokens and the probes that exclusions have to check, or
    None if the document has no usable position.
    """
    tokens = raw[:256]
    if not tokens:
        return None
    doc = (row["source"], row["doc"])
    try:
        pos = read_position(tokens, tokenizer, seed=int(digest([seed, doc])[:15], 16))
    except ValueError:
        return None
    ids = tokens[: pos + 1]
    # The same prefix as it would read after a space. Only the first word
    # can have a different number of tokens there.
    after = encode(tokenizer, " " + row["text"])
    return ids, [ids, after[: max(1, len(after) - len(raw) + pos + 1)]]


def panel_measurement(r, raw, tokenizer, seed):
    """Exactly the positions and exclusion probes used by a panel row."""
    if token_stratified(r["axis"]):
        measured = measured_prefix(r, raw[0], tokenizer, seed)
        if measured is None:
            return None
        ids, probes = [measured[0]], measured[1]
    else:
        positions = r.get("positions")
        if (
            not isinstance(positions, list)
            or len(positions) != 4
            or any(type(q) is not int for q in positions)
            or not all(
                len(x) <= 256 and 0 <= q < len(x)
                for x, q in zip(raw, positions, strict=True)
            )
        ):
            raise ValueError("invalid behavioral read positions")
        ids = [
            x[: read_position(x, tokenizer, decision=q) + 1]
            for x, q in zip(raw, positions, strict=True)
        ]
        if len(set(map(tuple, ids))) != 4:
            raise ValueError("behavioral cue after read position")
        if len({x[-1] for x in ids}) != 1:
            raise ValueError("behavioral versions need one decision token")
        probes = ids
    return ids, probes


def owner_key(name, ids):
    """Short prefixes recur across corpora, so each population owns its own.

    A shared namespace would let one axis remove rows of another.
    """
    return ("decision", population_name(name), digest(ids))


def balanced_poles(rows, key):
    """Take equally many rows of both poles in every group, in file order."""
    counts = defaultdict(lambda: [0, 0])
    for row in rows:
        group, pole = key(row)
        counts[group][pole] += 1
    room = {group: [min(found)] * 2 for group, found in counts.items()}
    kept = []
    for row in rows:
        group, pole = key(row)
        if room[group][pole]:
            room[group][pole] -= 1
            kept.append(row)
    return kept


def retained_rows(rows):
    """Choose the rows that enter the balanced panels, in file order.

    Each row names its pool, its side of the pool (a domain or a pole) and the
    prefix on which it is measured. Two splits may not measure the same prefix, and
    the earlier row keeps it. A row that balancing cuts in the end must not hold a
    prefix, however, so it is dropped and the rows it had blocked are tried again.
    No pool can shrink by this, because only rows beyond its present size go.
    """
    dropped = set()
    while True:
        holders, blocked, rank = defaultdict(list), [], {}
        counts, totals = defaultdict(Counter), defaultdict(Counter)
        for i, row in enumerate(rows):
            if i in dropped:
                continue
            pool, side, others = row["pool"], row["side"], holders[row["prefix"]]
            totals[pool][side] += 1
            if others and rows[others[0]]["split"] != row["split"]:
                blocked.append(i)
                continue
            rank[i] = counts[pool][side]
            counts[pool][side] += 1
            others.append(i)

        def size(row, found):
            sides = CONTENT if row["side"] in CONTENT else (0, 1)
            return min(found[row["pool"]][side] for side in sides)

        # A pool that is still empty may later grow to the rows it has in total.
        spare = {
            i
            for i in rank
            if rank[i] >= (size(rows[i], counts) or size(rows[i], totals))
        }
        held = [holders[rows[i]["prefix"]] for i in blocked]
        freed = {j for others in held if spare.issuperset(others) for j in others}
        if not freed:
            return [i for i in rank if rank[i] < size(rows[i], counts)]
        dropped |= freed


def evaluated_pole(row):
    """Validate one scored attribute item and return its group and pole."""
    if "prompts" in row or "answers" in row or "positions" in row:
        raise ValueError(f"rebuild {row['axis']} items as single documents")
    if row.get("continuation_pole") not in POLES or not row.get("continuation_prompt"):
        raise ValueError(f"rebuild {row['axis']} items with continuation prompts")
    if row["continuation_prompt"] != opening(row["text"]):
        # Any other prompt could show the classifier its own document.
        raise ValueError(f"rebuild {row['axis']} items with their own openings")
    return row.get("group", ""), POLES.index(row["continuation_pole"])


def register(owners, key, split):
    if owners.setdefault(key, split) != split:
        raise ValueError("split leakage")


ANSWER_SUFFIX = {
    "gate": "\nAnswer:",
    "benchmarks": "\nResponse:",
    "likelihood": "\nFinal answer:",
}


def prompt_template(text):
    """Identify the actual answer delimiter independently of source and split."""
    for suffix in ANSWER_SUFFIX.values():
        if text.rstrip().endswith(suffix):
            return digest(["answer-suffix", suffix])
    return None


def register_prompt(owners, row, text, split):
    actual = prompt_template(text)
    if actual:
        register(owners, ("template", actual), split)
    if "template" in row:
        register(owners, ("template", row["template"]), split)


def screened(root, tokenizer):
    """Filter both benchmarks against training before they reach either scorer."""
    stage, owners, items = Exclusions(), {}, {}
    for row in records(root / "stage-training.jsonl"):
        ids, spans = sequences(row, tokenizer)
        if "template" in row:
            register(owners, ("template", row["template"]), "stage-training")
        stage.add(row, ids, spans)
    if not stage.text:
        raise ValueError("empty stage-training exclusion corpus")
    gate = Exclusions()
    for split in ("gate", "benchmarks"):
        path = root / f"{split}.jsonl"
        if split == "gate" and not path.exists():
            continue
        items[split] = []
        for row in records(path):
            ids, spans = sequences(row, tokenizer)
            if stage.matches(row, ids, spans):
                continue
            if split == "gate":
                gate.add(row, ids, spans)
            elif gate.matches(row, ids, spans):
                raise ValueError("gate and benchmark split leakage")
            register_prompt(owners, row, row.get("text", ""), split)
            items[split].append(row)
        if not items[split]:
            raise ValueError(f"empty {split} exclusion corpus")
        for name in ATTRIBUTES:
            rows = [row for row in items[split] if row.get("axis") == name]
            if len(balanced_poles(rows, evaluated_pole)) != len(rows):
                raise ValueError(f"unbalanced {name} poles in {split}")
    for rows in items.values():
        for row in rows:
            stage.add(row, *sequences(row, tokenizer))
    return stage, owners, items


def build(root, tokenizer, cfg, catalog, *, screening=None):
    """Each JSONL panel row identifies its pinned source, cluster and split."""
    path = root / "manifest.json"
    recorded = (
        json.loads(path.read_text()).get("tokenizer_vocab_sha256")
        if path.is_file()
        else None
    )
    # Positions can stay in range under another vocabulary and read other words.
    if recorded is not None and recorded != digest(tokenizer.get_vocab()):
        raise ValueError("the data were built with another tokenizer vocabulary")
    excluded, owners, _ = screening or screened(root, tokenizer)
    found = []
    for r in materialize(list(records(root / "panel.jsonl")), catalog):
        name, split = r["axis"], r["split"]
        if name not in cfg["axes"] and name not in CONTENT:
            continue
        if split not in SPLITS or r["source"] not in [s["path"] for s in catalog[name]]:
            raise ValueError("unknown split or source")
        group = population_name(name)
        doc = (group, r["source"], r["doc"])
        if excluded.matches(r, ()):
            continue
        cluster = r.get("cluster", r["doc"])
        # Populations never share an estimate. A common namespace would let one
        # axis stop or change another.
        keys = [("cluster", group, cluster)]
        if token_stratified(name):
            if name in ATTRIBUTES and "prompts" in r:
                raise ValueError(f"rebuild {name} rows as single documents")
            if "positions" in r:
                raise ValueError(f"{name} rows draw their own read position")
            if name in ATTRIBUTES and (
                type(r.get("pole")) is not int or r["pole"] not in (0, 1)
            ):
                raise ValueError(f"{name} rows need a binary pole")
            texts = [r["text"]]
        else:
            texts = r["prompts"]
            if len(texts) != 4 or len(set(texts)) < 4:
                raise ValueError("expected four counterfactual versions")
            if "template" not in r:
                raise ValueError("missing behavioral template")
        if "template" in r:
            # Templates of scored and training rows are closed to every axis. The
            # names of panel templates belong to their own population.
            if ("template", r["template"]) in owners:
                raise ValueError("split leakage")
            keys.append(("template", group, r["template"]))
        variants, spans = sequences(r, tokenizer)
        raw = variants[: len(texts)]
        if excluded.matches(r, variants, spans):
            continue
        measured = panel_measurement(r, raw, tokenizer, cfg["seed"])
        if measured is None:
            continue
        ids, probes = measured
        if excluded.matches({}, probes):
            continue
        keys += [("prefix", group, digest(x)) for x in raw]
        genre = r.get("group", "")
        if name in ATTRIBUTES:
            entry = ids, genre, r["pole"], cluster
        else:
            entry = ids, r.get("template"), cluster, r.get("wrapper")
        found.append(
            {
                "name": name,
                "split": split,
                "pool": (group, split, genre if name in ATTRIBUTES else None),
                "side": r["pole"] if name in ATTRIBUTES else name,
                "prefix": owner_key(name, ids[0]),
                "doc": doc,
                "keys": keys + [owner_key(name, x) for x in ids],
                "entry": entry,
            }
        )

    # Only rows of the final panels reserve a document, cluster, template or prefix.
    # Every item of a behavior is kept, so only the other populations are balanced.
    balanced = [row for row in found if token_stratified(row["name"])]
    kept = [balanced[i] for i in retained_rows(balanced)]
    kept += [row for row in found if not token_stratified(row["name"])]
    groups, docs = defaultdict(list), set()
    for row in kept:
        if row["doc"] in docs:
            raise ValueError("multiple prefixes per document")
        docs.add(row["doc"])
        for key in row["keys"]:
            register(owners, key, row["split"])
        groups[row["name"], row["split"]].append(row["entry"])

    def codes(values):
        mapping = {}
        return torch.tensor([mapping.setdefault(v, len(mapping)) for v in values])

    panels = {}
    for split in SPLITS:
        count = min(len(groups[name, split]) for name in CONTENT)
        if not count:
            raise ValueError("missing content domain")
        rows = [x for name in CONTENT for x in groups[name, split][:count]]
        panels["content", split] = Panel(
            [x[0][0] for x in rows],
            torch.arange(4).repeat_interleave(count),
            clusters=codes(x[2] for x in rows),
        )
        for name in cfg["axes"]:
            if name in CONTENT:
                continue
            pairs = groups[name, split]
            if not pairs:
                raise ValueError(f"missing {name} in {split}")
            if name in ATTRIBUTES:
                ids, genres, poles, clusters = zip(*pairs, strict=True)
                panels[name, split] = Panel(
                    [x for (x,) in ids],
                    clusters=codes(clusters),
                    poles=torch.tensor(poles),
                    groups=codes(genres),
                )
                continue
            ids, templates, clusters, wrappers = zip(*pairs, strict=True)
            if None in wrappers and any(w is not None for w in wrappers):
                raise ValueError("incomplete calibration wrapper assignments")
            # Preserve the established template order for randomized split halves.
            template_ids = {t: i for i, t in enumerate(sorted(set(templates)))}
            panels[name, split] = Panel(
                [x for quad in ids for x in quad],
                templates=torch.tensor([template_ids[t] for t in templates]),
                clusters=codes(clusters),
                wrappers=None if None in wrappers else codes(wrappers),
            )
    for panel in panels.values():
        panel.top_pool = cfg.get("top_pool", "all")
    return panels


def fixture(cfg):
    panels = {}
    for split in SPLITS:
        rng = torch.Generator().manual_seed(int(digest([split, cfg["seed"]])[:15], 16))
        # Each calibration half keeps four contexts per token on both sides of
        # math, code, qa and prose, also with their balanced backgrounds.
        labels = torch.arange(4).repeat_interleave(96)
        ids = torch.randint(1, 60, (len(labels), 10), generator=rng)
        ids[:, :4] = labels[:, None] + 1
        ids[:, -1] = torch.arange(len(labels)) // 2 % 12 + 4
        panels["content", split] = Panel(
            ids.tolist(), labels, clusters=torch.arange(len(labels))
        )
        for name in cfg["axes"]:
            if name not in CONTENT:
                local = torch.Generator().manual_seed(
                    int(digest([split, cfg["seed"], name])[:15], 16)
                )
                if name in ATTRIBUTES:
                    # Every last token occurs equally often in both poles.
                    poles = torch.arange(2).repeat_interleave(96)
                    ids = torch.randint(1, 60, (len(poles), 10), generator=local)
                    ids[:, :4] = poles[:, None] + 1
                    ids[:, -1] = torch.arange(len(poles)) // 2 % 12 + 4
                    panels[name, split] = Panel(
                        ids.tolist(), clusters=torch.arange(len(poles)), poles=poles
                    )
                    continue
                # A weak contextual cue in the positive act cell, with a
                # matched decision token in every quad of both halves.
                seq = torch.randint(1, 60, (48, 4, 8), generator=local)
                seq[:, 0, 0] = 4
                seq[:, :, -1] = 27
                panels[name, split] = Panel(
                    seq.flatten(0, 1).tolist(),
                    templates=torch.arange(48) % 16,
                    clusters=torch.arange(48),
                )
    for panel in panels.values():
        panel.top_pool = cfg.get("top_pool", "all")
    return panels
