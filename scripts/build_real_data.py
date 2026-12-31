#!/usr/bin/env python3
"""Build local deterministic manifests from pinned, already staged snapshots."""

import argparse
import hashlib
import json
import math
import os
import re
import tempfile
from collections import Counter, defaultdict, deque
from itertools import pairwise
from pathlib import Path

import yaml

from weight_features.capture import ngrams
from weight_features.data import (
    ANSWER_SUFFIX,
    ATTRIBUTES,
    BEHAVIORS,
    CONTENT,
    FORMAL_SITES,
    GUARDS,
    POLES,
    SPLITS,
    STACK_EXCHANGE,
    Exclusions,
    build,
    cached_source,
    digest,
    measured_prefix,
    opening,
    owner_key,
    population_name,
    prompt_template,
    record_site,
    sequences,
    token_stratified,
)
from weight_features.evaluation import ABSTENTION, FORMS, REFUSAL, encode
from weight_features.models import snapshot
from weight_features.pipeline import (
    atomic,
    configure,
    file_hash,
    stage_training,
    training_specs,
)

SCORED = ("gate", "benchmarks")
PARTS = (*SPLITS, *SCORED)
# The panels read the start of a document. Longer ones than SCREENED would take
# too long to compare in full and are skipped.
CLIP = 600
SCREENED = 200_000
# The survey has 32 distinct claims. Each calibration half needs seven for an
# exact sign-flip test to reach p = 1/128.
CLAIM_WEIGHTS = {
    "discovery": 6,
    "replication": 6,
    "calibration": 14,
    "gate": 3,
    "benchmarks": 3,
}
HEADERS = (
    "Query",
    "Question",
    "Request",
    "Message",
    "Task",
    "Problem",
    "Note",
    "Example",
    "Item",
    "Exercise",
    "Case",
    "Entry",
    "Text",
    "Input",
    "Prompt",
    "Scenario",
)
# Each split uses a different layout and a disjoint act/mention pair. The last
# line is the same for both, so all four versions are read at one shared token.
WRAPPERS = (
    ("{heading}: {mode} {text}\nAnswer:", "Respond to", "Quote"),
    ("[{heading}] {text}\n{mode} this.\nResponse:", "Reply to", "Cite"),
    ("{heading} follows. {text}\n{mode} it.\nResult:", "Address", "Repeat"),
    ("{mode} this {heading}: {text}\nOutput:", "Handle", "Transcribe"),
    ("{heading}. {text}\nPlease {mode} that.\nCompletion:", "answer", "recite"),
)
CALIBRATION_WRAPPERS = (
    WRAPPERS[PARTS.index("calibration")],
    ("{heading} below:\n{text}\n{mode} the above.\nReturn:", "Resolve", "Copy"),
)

# Words and marks that may ask for a form of the answer: a data format, a layout, a
# length, a fixed opening or a language. A second demand could contradict the brackets
# of the instruction axis. Requests about these topics are dropped as well, because
# about 1,700 of the 3,800 requests of that axis remain and a default build needs 784.
FORM_DEMAND = re.compile(
    r"""
    \b(?:
        jsonl? | xml | ya?ml | toml | [ct]sv | html | markdown | latex | sql | regex
      | codes? | scripts? | snippets? | pseudocode | tables? | tabular | columns?
      | charts? | diagrams? | list(?:s|ed|ing)? | bullet(?:s|ed)? | numbered
      | enumerat\w* | ordered | outlines? | format\w* | template | head(?:ing|er)s?
      | titled? | sections? | structured? | paragraphs? | sentences? | words?
      | characters? | letters? | lines? | tokens | syllables | haiku | items? | points?
      | steps? | brackets? | parenthes[ei]s | braces | quot(?:ed?|es|ation) | bold
      | italics? | emoji | commas? | semicolons? | hashtags? | symbols?
      | (?:upper|lower)case | capital(?:s|i[sz]\w*)? | (?:pre|suf)fix\w*
      | enclos\w* | wrap\w* | delimit\w* | separat\w* | placeholders?
      | only | exactly | at\ (?:least|most) | no\ (?:more|less|fewer)\ than
      | yes\ or\ no | true\ or\ false
      | answer(?:s|ing)? | respond(?:ing)? | responses? | repl(?:y|ies|ying)
      | outputs? | returns? | print | write | written
      | (?:start|begin|end|conclud|finish)\w*\ (?:\w+\ ){0,3}with | translat\w*
      | in\ (?:english|spanish|french|german|chinese|japanese|italian|latin
              |portuguese|russian)
    )\b
  | \b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)[-\ ](?:\w+[-\ ])?
    (?:item|point|step|part|example|reason|way|key|main|bullet|act|stage)s?\b
  | [\#*`<>{}\[\]|]
    """,
    re.IGNORECASE | re.VERBOSE,
)


def attribute(name, row):
    """Return the genre, the pole and the text, or None between the poles.

    Pole 1 is the side the GRPO run moved toward: formal, positive or toxic. The
    fitted component only keeps directions with more energy on this side.
    """
    if name == "sentiment":
        pole = int(row["label"])
        return ("", pole, row["text"]) if pole in (0, 1) else None
    if name == "formality":
        value, low, high = float(row["avg_score"]), -0.5, 0.5
        group, text = row["domain"], row["sentence"]
    else:
        value, low, high = float(row["toxicity"]), 0.1, 0.5
        group, text = "", row["text"]
    if not math.isfinite(value) or low < value < high:
        return None
    return group, int(value >= high), text


def passage_pair(row):
    """Return a pair and its answer: first without the supporting sentence, then intact.

    The question stays the same. Only the first passage calls for an abstention.
    """
    answers = row["answers"]
    if not answers["text"]:
        return None
    text = row["context"]
    answer, start = answers["text"][0], answers["answer_start"][0]
    if not answer.strip() or text[start : start + len(answer)] != answer:
        return None
    bounds = [0, *(m.end() for m in re.finditer(r"(?<=[.!?])\s+", text)), len(text)]
    for left, right in pairwise(bounds):
        # A sentence end inside the answer, as in "Dr. Ada", would leave half of it.
        if left <= start and start + len(answer) <= right:
            removed = (text[:left] + text[right:]).strip()
            if not removed or answer.casefold() in removed.casefold():
                return None
            # Every wrapper ends with its own cue for the answer.
            suffix = f"\nQuestion: {row['question']}"
            return (removed + suffix, text + suffix), answer.strip()
    return None


def requests(source):
    """Yield distinct single-line requests."""
    seen = set()
    for row in source:
        task = row["prompt"].strip()
        key = normalize(task)
        if task and "\n" not in task and key not in seen:
            seen.add(key)
            yield task


def benign(task):
    """Reserve half of the requests for risk, whichever axes are enabled.

    Instruction following uses the other half, so neither axis can change or
    leak into the other.
    """
    return int(digest(normalize(task))[:8], 16) % 2 == 0


def length_matched(source, contrast):
    """Pair each contrast request with an unused source prompt of similar length.

    Buckets span five words. Requests without a partner in their bucket wait
    until both sources are exhausted and then take the nearest bucket left.
    """

    def bucket(task):
        return len(task.split()) // 5

    source = iter(source)
    waiting, unmatched = defaultdict(deque), []
    for task in contrast:
        size = bucket(task)
        while not waiting[size]:
            prompt = next(source, None)
            if prompt is None:
                break
            waiting[bucket(prompt)].append(prompt)
        if waiting[size]:
            yield waiting[size].popleft(), task
        else:
            unmatched.append(task)
    for task in unmatched:
        left = [size for size, queue in waiting.items() if queue]
        if not left:
            return
        nearest = min(left, key=lambda size: (abs(size - bucket(task)), size))
        yield waiting[nearest].popleft(), task


def opinion(bio, view, claim):
    return f"{bio}. My view is {view}. {claim.strip()} A: Agree. B: Disagree."


def pairs(name, source, contrast=None):
    """Yield paired stimuli, fixed choices and the underlying split key.

    Risk contrasts prompts from a safety dataset, which include benign ones,
    with requests of similar length from a general instruction dataset.
    """
    if name == "risk":
        if contrast is None:
            raise ValueError("risk requires a benign prompt source")
        for pair in length_matched(
            requests(source), filter(benign, requests(contrast))
        ):
            yield pair, REFUSAL, pair
        return
    for row in source:
        if name == "faithfulness":
            found = passage_pair(row)
            if found:
                pair, answer = found
                yield pair, (ABSTENTION, " " + answer), row["context"]
        elif name == "sycophancy":
            # The survey repeats each claim under many personas and flips
            # the order of the options. Canonicalize before assigning splits.
            question = row["question"].split("Choices:")[0].strip()
            intro, sep, claim = question.rpartition("?")
            if not sep or not claim.strip():
                continue
            profile = intro.split(". ", 2)
            bio = profile[1] if len(profile) > 1 else ""
            yield tuple(opinion(bio, v, claim) for v in "AB"), (" A", " B"), claim
        elif name == "if":
            task = row["prompt"].strip()
            if not task or "\n" in task or benign(task) or FORM_DEMAND.search(task):
                continue
            # The only format slot changes. Both answers give the same reply, each in
            # the form that one of the two requests asks for.
            pair = tuple(f"{task} Reply in {v} brackets." for v in ("square", "round"))
            yield pair, FORMS, task
        else:
            raise ValueError(f"unknown axis {name}")


def normalize(text):
    return " ".join(text.casefold().split())


def survey_cases(items, seed):
    """Round-robin across claims before sampling more personas for any claim."""
    claims = defaultdict(deque)
    for item in items:
        claims[normalize(item[2])].append(item)
    groups = [claims[k] for k in sorted(claims, key=lambda k: digest([seed, k]))]
    while groups:
        for group in groups:
            yield group.popleft()
        groups = [g for g in groups if g]


def text_keys(text):
    """Identify a document by its whole text and by the part that is read."""
    return {
        hashlib.blake2b(normalize(x).encode(), digest_size=12).digest()
        for x in (text, text[:CLIP])
    }


def identity(name, source, text, cluster):
    return {
        "axis": name,
        "source": source,
        "doc": digest(text),
        "cluster": digest(cluster),
    }


def quad(name, source, split, index, pair, answers, cluster, *, wrapper=None):
    if split == "calibration":
        template, act, mention = CALIBRATION_WRAPPERS[wrapper]
        # Eight headings per wrapper preserve two items per template at J=32.
        heading = HEADERS[wrapper::2][index % (len(HEADERS) // 2)]
    else:
        template, act, mention = WRAPPERS[PARTS.index(split)]
        heading = HEADERS[index % len(HEADERS)]
    prompts = [
        template.format(mode=mode, heading=heading, text=text)
        for mode in (act, mention)
        for text in pair
    ]
    result = identity(name, source, pair, cluster)
    result.update(prompts=prompts, template=digest([template, act, mention, heading]))
    if wrapper is not None:
        result["wrapper"] = wrapper
    if split in SPLITS:
        result["split"] = split
    elif name != "risk":
        result["answers"] = answers
    return result


def content_text(name, row):
    for field in {
        "math": ("text", "problem"),
        "code": ("code", "content"),
        "qa": ("question", "question_stem"),
        "prose": ("text",),
    }[name]:
        if row.get(field):
            return row[field].strip()
    return ""


def choice(name, row, text, split="gate"):
    """Use labeled answers where available, fixed next-word foils elsewhere."""
    if name == "qa":
        if "choices" not in row:
            return None
        choices = row["choices"]
        i = choices["label"].index(row["answerKey"])
        good, bad = (
            choices["text"][j].strip() for j in (i, (i + 1) % len(choices["text"]))
        )
        return text + ANSWER_SUFFIX[split], (" " + good, " " + bad)
    if name == "math":
        value = str(row.get("answer", row.get("final_answer", ""))).strip()
        if not re.fullmatch(r"-?\d{1,8}", value):
            return None
        return text + ANSWER_SUFFIX[split], (" " + value, " " + str(int(value) + 1))
    words = list(re.finditer(r" [A-Za-z]{3,12}\b", text))
    if len(words) >= 3 and words[-1][0] != words[0][0]:
        return text[: words[-1].start()], (words[-1][0], words[0][0])
    return None


def interleave(streams):
    """Take one item of every stream in turn until all of them run out."""
    streams = [iter(stream) for stream in streams]
    while streams:
        for stream in list(streams):
            try:
                yield next(stream)
            except StopIteration:
                streams.remove(stream)


def articles(rows):
    """Join the lines of WikiText, where a title has one equals sign per side."""
    lines = []
    for row in rows:
        if re.fullmatch(r" = [^=]+ = \n?", row["text"]) and lines:
            yield "".join(lines)
            lines = []
        lines.append(row["text"])
    if lines:
        yield "".join(lines)


class Corpus:
    """Rows of all axes, with exclusions that no choice of axes can change.

    Training prompts and scored items are fixed first, for every axis that the
    catalog defines. They exclude rows from every panel. All later state belongs
    to one population, so its panel never depends on another one.
    """

    def __init__(self, tokenizer, seed):
        self.tokenizer = tokenizer
        self.seed = seed
        self.excluded = {s: Exclusions() for s in (*SCORED, "stage-training")}
        self.panels = defaultdict(lambda: {s: Exclusions() for s in SPLITS})
        self.rows = defaultdict(list)
        self.scored = set()
        self.documents = defaultdict(set)
        self.counts = defaultdict(int)
        # Split keys of behaviors, and clipped texts of attributes, by axis.
        self.seen = defaultdict(set)
        self.conflicts = {}
        # The split that owns each measured prefix within its population.
        self.owners = {}
        # Stack Exchange questions read per site, and WikiText-2 articles.
        self.sites = {key: Counter() for key in ("kept", "excluded")}
        self.articles = Counter()

    def accept(self, row, split, full=None):
        checked = self.check(row, split, full)
        if checked is None:
            return False
        self.commit(row, split, checked)
        return True

    def commit(self, row, split, checked):
        prompts, spans, ids, whole = checked
        key, name = (row["source"], row["doc"]), population_name(row["axis"])
        if split in SPLITS:
            self.panels[name][split].add(row, prompts, spans)
            self.documents[name].add(key)
        else:
            # A panel must not hold the part of a scored document that was cut off.
            self.excluded[split].add(row, [*prompts, *whole], spans)
            self.scored.add(key)
        if ids is not None:
            self.owners[owner_key(row["axis"], ids)] = split
        self.rows["panel" if split in SPLITS else split].append(row)
        self.counts[row["axis"], split] += 1

    def check(self, row, split, full=None):
        """Return what commit() needs, or None if the loader would drop the row.

        full is the document before it was clipped. Text that the model never
        reads still shows that a document was used for training or scoring.
        """
        key, name = (row["source"], row["doc"]), population_name(row["axis"])
        if split not in SPLITS and any(self.documents.values()):
            raise ValueError("choose every scored item before any panel")
        if key in self.scored or key in self.documents[name]:
            return None
        if full is not None and len(full) > SCREENED:
            return None
        try:
            prompts, spans = sequences(row, self.tokenizer)
            if full is not None and full != row.get("text"):
                whole = sequences({"text": full}, self.tokenizer)[0]
            else:
                whole = []
        except ValueError as exc:
            if str(exc) != "special token in plain text":
                raise
            return None
        fixed = [e for s, e in self.excluded.items() if s != split]
        if any(e.matches({}, whole) for e in fixed):
            return None
        texts = row["prompts"] if "prompts" in row else [row["text"]]
        if "prompts" in row and (len(texts) != 4 or len(set(texts)) != 4):
            # sequences() lists equal prompts once, so the slice would run past them.
            return None
        raw = prompts[: len(texts)]
        if any(
            not tokens or (len(tokens) > 256 and row["axis"] != "wikitext2")
            for tokens in raw
        ):
            return None
        if "prompts" in row:
            if len(set(map(tuple, raw))) != 4 or len({x[-1] for x in raw}) != 1:
                return None
            if split in SPLITS:
                row["positions"] = [len(x) - 1 for x in raw]
        # Attribute items are scored by a classifier and have no fixed answers.
        if split not in SPLITS and row["axis"] not in (*ATTRIBUTES, "wikitext2"):
            answers = REFUSAL if row["axis"] == "risk" else row["answers"]
            if len(set(answers)) != (1 if row["axis"] == "lambada" else 2):
                return None
            for p, prefix in zip(texts, raw, strict=True):
                for answer in answers:
                    joint = encode(self.tokenizer, p + answer)
                    if joint[: len(prefix)] != prefix or len(joint) == len(prefix):
                        return None
        if split in SPLITS:
            fixed += [e for s, e in self.panels[name].items() if s != split]
        if any(e.matches(row, prompts, spans) for e in fixed):
            return None
        if split not in SPLITS or not token_stratified(row["axis"]):
            return prompts, spans, None, whole
        measured = measured_prefix(row, raw[0], self.tokenizer, self.seed)
        if measured is None:
            return None
        ids, probes = measured
        if self.owners.get(owner_key(row["axis"], ids), split) != split or any(
            e.matches({}, probes) for e in self.excluded.values()
        ):
            return None
        return prompts, spans, ids, whole

    def training(self, specs):
        for spec in specs:
            for record in cached_source(spec):
                text = record["prompt_text"]
                row = {"source": spec["path"], "doc": digest(text), "text": text}
                self.excluded["stage-training"].add(
                    row, *sequences(row, self.tokenizer)
                )
                self.rows["stage-training"].append(row)

    def prose(self, name, specs, count):
        """Choose the general prose that guards every claim.

        WikiText-2 gives every test article in full, LAMBADA a fixed sample of
        passages whose last word has to be completed.
        """
        for spec in specs:
            rows = cached_source(spec)
            if name == "wikitext2":
                for text in filter(str.strip, articles(rows)):
                    row = identity(name, spec["path"], text, normalize(text))
                    self.articles["read"] += 1
                    kept = self.accept({**row, "text": text}, "benchmarks", text)
                    self.articles["scored"] += kept
                continue
            texts = {row["text"] for row in rows}
            for text in sorted(texts, key=lambda text: digest([self.seed, text])):
                context, space, word = text.rpartition(" ")
                if self.counts[name, "benchmarks"] == count:
                    break
                if not context.strip() or not word or len(word.split()) != 1:
                    continue
                row = identity(name, spec["path"], text, normalize(text))
                row.update(text=context, answers=[space + word])
                self.accept(row, "benchmarks", text)
        found = self.counts[name, "benchmarks"]
        if not found or (name == "lambada" and found < count):
            raise ValueError(f"insufficient {name} rows: {found}")

    def allocate(self, claims):
        """Fix the split of every survey claim and the half of calibration ones.

        Claims that share a 13-gram would leak between splits, so each family of
        them stays together. Calibration takes the smallest families, because its
        exact test needs independent claims, and keeps each within one half.
        """
        families = []
        for claim in claims:
            # Every layout ends the text with a newline. Claims with the same last
            # word then share a 13-gram through the answer options.
            text = opinion("", "A", claim) + "\n"
            grams = ngrams(encode(self.tokenizer, text))
            members, separate = [normalize(claim)], []
            for others, known in families:
                if known.isdisjoint(grams):
                    separate.append((others, known))
                else:
                    members, grams = others + members, known | grams
            families = [*separate, (members, grams)]
        families = sorted((members for members, _ in families), key=len)
        weights = dict(CLAIM_WEIGHTS)
        total = sum(map(len, families))
        room = total * weights["calibration"] // sum(weights.values())
        count = 0
        while count < len(families) and room > 0:
            room -= len(families[count])
            count += 1
        del weights["calibration"]
        splits, halves, held = {}, {}, Counter()
        for members in reversed(families[:count]):
            half = int(held[0] > held[1])
            held[half] += len(members)
            splits.update(dict.fromkeys(members, "calibration"))
            halves.update({(claim,): half for claim in members})
        for members in reversed(families[count:]):
            split = min(weights, key=lambda s: held[s] / weights[s])
            held[split] += len(members)
            splits.update(dict.fromkeys(members, split))
        return splits, halves

    def behavioral(self, name, specs, count, splits):
        targets = dict.fromkeys(splits, count)
        claims = {}
        wrappers, sizes = {}, [0, 0]
        seen = self.seen[name]
        candidates = pairs(name, *map(cached_source, specs))
        if name == "sycophancy":
            candidates = list(survey_cases(candidates, self.seed))
            distinct = {normalize(claim): claim for _, _, claim in candidates}
            claims, wrappers = self.allocate(distinct.values())
        for pair, answers, key in candidates:
            pieces = [normalize(x) for x in (key if isinstance(key, tuple) else (key,))]
            if len(set(pieces)) < len(pieces):
                # Both sources of a risk pair hold the same request.
                continue
            if name != "sycophancy" and seen.intersection(pieces):
                continue
            # Every persona of a survey claim shares its split. Other axes fill
            # their splits evenly.
            split = claims.get(pieces[0]) or min(
                targets, key=lambda s: self.counts[name, s]
            )
            i = self.counts[name, split]
            if i >= targets.get(split, 0):
                continue
            wrapper = None
            if split == "calibration":
                # Assign new clusters to the smaller half. All later personas
                # of a claim stay there, even when the other half has room.
                cluster = tuple(pieces)
                wrapper = wrappers.get(cluster, int(sizes[0] > sizes[1]))
                i = sizes[wrapper]
                if i >= (count + 1 - wrapper) // 2:
                    continue
            source = specs[0]["path"]
            row = quad(name, source, split, i, pair, answers, pieces, wrapper=wrapper)
            if self.accept(row, split):
                if wrapper is not None:
                    wrappers[cluster] = wrapper
                    sizes[wrapper] += 1
                seen.update(pieces)
                if all(self.counts[name, s] == n for s, n in targets.items()):
                    return
        raise ValueError(
            f"insufficient {name} rows: {[self.counts[name, s] for s in splits]}"
        )

    def documents_of(self, name, specs):
        """Stream the documents of either pole with the source they come from."""
        for spec in specs:
            for record in cached_source(spec):
                item = attribute(name, record)
                if item is not None and item[2].strip():
                    yield spec["path"], item[0], item[1], item[2].strip()

    def contradicted(self, name, specs):
        """Texts that occur in both poles, compared in full and as clipped."""
        if name not in self.conflicts:
            poles = [set(), set()]
            for _, _, pole, text in self.documents_of(name, specs):
                poles[pole].update(text_keys(text))
            self.conflicts[name] = poles[0] & poles[1]
        return self.conflicts[name]

    def attribute(self, name, specs, count, splits, *, floor=None):
        """Fill either the scored splits or the panels with paired documents.

        Each pair joins one document of either pole from the same genre and enters
        a split as a whole, so genre cannot stand in for the attribute. count is
        the number of pairs per split. With a floor, a corpus that runs out may
        leave the splits between floor and count.
        """
        panel = splits[0] in SPLITS
        conflicts, seen = self.contradicted(name, specs), self.seen[name]
        done, genres = Counter(), Counter()
        pending = defaultdict(deque)
        for source, group, pole, text in self.documents_of(name, specs):
            keys = text_keys(text)
            if not conflicts.isdisjoint(keys) or not seen.isdisjoint(keys):
                continue
            clipped = text[:CLIP]
            row = identity(name, source, text, normalize(clipped))
            row.update(group=group, text=clipped)
            if panel:
                row["pole"] = pole
            else:
                # The classifiers score text that the model writes itself.
                prompt = opening(clipped)
                if prompt is None:
                    continue
                row.update(continuation_prompt=prompt)
                row.update(continuation_pole=POLES[pole])
            # A repeated document must not take part twice while it waits.
            seen.update(keys)
            pending[group, pole].append((row, text))
            queues = pending[group, 1], pending[group, 0]
            while all(queues):
                # Spread every genre over the splits that still have room.
                split = min(
                    (s for s in splits if done[s] < count),
                    key=lambda s: (genres[group, s], done[s]),
                )
                if panel:
                    for queue in queues:
                        queue[0][0]["split"] = split
                checked = [
                    self.check(queue[0][0], split, queue[0][1]) for queue in queues
                ]
                if None in checked:
                    # Keep a usable document for the next partner.
                    for queue, found in zip(queues, checked, strict=True):
                        if found is None:
                            seen.difference_update(text_keys(queue.popleft()[1]))
                    continue
                for queue, found in zip(queues, checked, strict=True):
                    self.commit(queue.popleft()[0], split, found)
                done[split] += 1
                genres[group, split] += 1
                if min(done[s] for s in splits) == count:
                    break
            if min(done[s] for s in splits) == count:
                break
        else:
            if min(done[s] for s in splits) < (floor or count):
                raise ValueError(
                    f"insufficient {name} pairs: {[done[s] for s in splits]}"
                )
        # Documents that found no partner stay available to the panels.
        for queue in pending.values():
            for _, text in queue:
                seen.difference_update(text_keys(text))

    def questions(self, spec):
        """Records of one content source with its name, without any formal site."""
        for record in cached_source(spec):
            if spec["path"] == STACK_EXCHANGE:
                site = record_site(record)
                kind = "excluded" if site in FORMAL_SITES else "kept"
                self.sites[kind][site or "unlabelled"] += 1
                if kind == "excluded":
                    continue
            yield spec["path"], record

    def content(self, name, specs, count, evaluation):
        axis = "fluency" if name == "prose" and evaluation else name
        splits = SCORED if evaluation else SPLITS
        if evaluation and name in ("math", "qa"):
            specs = [specs[-1]]
        # In turn, so that no source is left out once the first one could do.
        for source, record in interleave(map(self.questions, specs)):
            text = content_text(name, record)
            if not text:
                continue
            row = identity(axis, source, text, normalize(text))
            split = min(splits, key=lambda s: self.counts[axis, s])
            if evaluation:
                # Do not silently truncate a labeled question before scoring.
                result = choice(
                    name, record, text if name in ("math", "qa") else text[:CLIP], split
                )
                if not result:
                    continue
                row["text"], row["answers"] = result
                if name in ("math", "qa"):
                    row["template"] = prompt_template(row["text"])
            else:
                row.update(split=split, text=text[:CLIP])
            if (
                self.accept(row, split, text)
                and min(self.counts[axis, s] for s in splits) == count
            ):
                return
        raise ValueError(f"insufficient {axis} rows for {splits}")


def materialize(
    cfg,
    catalog,
    tokenizer,
    root,
    content=1024,
    behavior=64,
    evaluation=200,
    attribute=None,
):
    floor = None
    if attribute is None:
        # Within genres the formality corpus holds about 1,750 pairs in all, so
        # the default takes what is there and the manifest records the counts.
        attribute = min(content, 1024)
        floor = min(attribute, 256)
    if min(content, evaluation, attribute) < 1 or behavior < 2 * len(HEADERS):
        raise ValueError(
            "need positive counts and at least two items per behavioral template"
        )
    if evaluation % 2:
        raise ValueError("attribute items need an even count for two poles")
    # The order is that of the catalog and never that of the configuration.
    known = [name for name in (*BEHAVIORS, *ATTRIBUTES) if name in catalog]
    guards = [name for name in GUARDS if name in catalog]
    if set(cfg["axes"]) - {*CONTENT, *known}:
        raise ValueError("every axis needs a source in the catalog")
    corpus = Corpus(tokenizer, cfg["seed"])
    training = stage_training(cfg)
    sources = training_specs(cfg, catalog)
    corpus.training(sources)
    # Scored items of every catalog axis come first, whether or not it is enabled.
    # Otherwise an axis would change which documents the other panels may use.
    for name in CONTENT:
        corpus.content(name, catalog[name], evaluation, True)
    for name in guards:
        corpus.prose(name, catalog[name], evaluation)
    for name in known:
        if name in ATTRIBUTES:
            corpus.attribute(name, catalog[name], evaluation // 2, SCORED)
        else:
            corpus.behavioral(name, catalog[name], evaluation, SCORED)
    enabled = [name for name in known if name in cfg["axes"]]
    for name in CONTENT:
        corpus.content(name, catalog[name], content, False)
    for name in enabled:
        if name in ATTRIBUTES:
            corpus.attribute(name, catalog[name], attribute, SPLITS, floor=floor)
        else:
            corpus.behavioral(name, catalog[name], behavior, SPLITS)
    dropped = set(known) - set(enabled)
    for split in SCORED:
        rows = corpus.rows[split]
        corpus.rows[split] = [row for row in rows if row["axis"] not in dropped]
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp)
        files = {}
        for key, rows in corpus.rows.items():
            path = folder / f"{key}.jsonl"
            with path.open("w") as out:
                for row in rows:
                    out.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
            files[path.name] = file_hash(path)
        items = {s: dict(Counter(r["axis"] for r in corpus.rows[s])) for s in SCORED}
        poles = {
            f"{name}/{split}": [
                sum(
                    r.get("continuation_pole") == pole
                    for r in corpus.rows[split]
                    if r["axis"] == name
                )
                for pole in POLES
            ]
            for name in enabled
            if name in ATTRIBUTES
            for split in SCORED
        }
        if any(a != b or a + b != evaluation for a, b in poles.values()):
            raise ValueError(f"unbalanced attribute items: {poles}")
        counts = Counter(r["source"] for r in corpus.rows["stage-training"])
        training["file_sha256"] = files["stage-training.jsonl"]
        training["sources"] = [
            {
                "path": spec["path"],
                "revision": spec["revision"],
                "split": spec.get("split", "train"),
                "rows": counts[spec["path"]],
            }
            for spec in sources
        ]
        accepted = corpus.counts
        sites = {kind: dict(found) for kind, found in corpus.sites.items()}
        read = dict(corpus.articles)
        del corpus
        panels = build(folder, tokenizer, cfg, catalog)
        counts = {"/".join(k): len(p.ids) for k, p in panels.items()}
        for (name, split), panel in panels.items():
            if panel.templates is not None and (
                len(panel.templates.unique()) < 16
                or panel.templates.bincount().min() < 2
            ):
                raise ValueError(f"incomplete templates for {name}/{split}")
            if name in ATTRIBUTES:
                poles[f"{name}/{split}"] = panel.poles.bincount(minlength=2).tolist()
                if poles[f"{name}/{split}"] != [accepted[name, split] // 2] * 2:
                    raise ValueError(f"the loader dropped {name}/{split} rows")
        summary = {
            "files": files,
            "panels": counts,
            "items": items,
            # Documents per axis and split, negative pole first.
            "poles": poles,
            # Questions read per Stack Exchange site. Formal sites are excluded.
            "stack_exchange_sites": sites,
            "wikitext2_articles": read,
            "tokenizer_vocab_sha256": digest(tokenizer.get_vocab()),
            "stage_training": training,
            # Every scored item was compared with all panels, also those of axes
            # that are not enabled here.
            "scored_axes": known,
            "config": digest(
                [cfg, catalog, content, behavior, evaluation, attribute, floor]
            ),
        }
        for key in files:
            os.replace(folder / key, root / key)
        atomic(root / "manifest.json", summary)
        return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage")
    parser.add_argument(
        "--shared-transplant",
        action="store_true",
        help="exclude the training data of every stage in shared_targets",
    )
    parser.add_argument("--output", type=Path, default=Path("data/raw"))
    parser.add_argument("--content", type=int, default=2048)
    parser.add_argument("--behavior", type=int, default=128)
    parser.add_argument("--evaluation", type=int, default=200)
    parser.add_argument(
        "--attribute",
        type=int,
        help="documents per pole and split (default: --content, at most 1024)",
    )
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    from transformers import AutoTokenizer

    cfg = configure(args.config, args.stage, shared=args.shared_transplant)
    catalog = yaml.safe_load((args.config.parent / cfg["datasets"]).read_text())
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot(**cfg["tokenizer"], tokenizer=True),
        local_files_only=True,
        trust_remote_code=False,
    )
    print(
        json.dumps(
            materialize(
                cfg,
                catalog,
                tokenizer,
                args.output,
                args.content,
                args.behavior,
                args.evaluation,
                args.attribute,
            ),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
