"""NER: словари и регулярки, GLiNER zero-shot и гибрид (в системе — config.yaml → ner.model).

extract(text) -> [{start, end, type, text}], offsets по символам, без перекрытий.
"""
from __future__ import annotations

import re

from src import CFG

N = CFG["ner"]


def resolve(ents: list[dict]) -> list[dict]:
    """Без перекрытий: длиннее раньше, при равной длине — по приоритету типа."""
    pr = N["priority"]
    keep: list[dict] = []
    for e in sorted(ents, key=lambda e: (-(e["end"] - e["start"]), pr.get(e["type"], 9), e["start"])):
        if all(e["end"] <= k["start"] or e["start"] >= k["end"] for k in keep):
            keep.append(e)
    return sorted(keep, key=lambda e: e["start"])


class Rules:
    name = "rules"

    def __init__(self):
        self.rx = [(re.compile(r), t) for t, r in N["rules"]]

    def extract(self, text: str) -> list[dict]:
        return resolve([{"start": m.start(), "end": m.end(), "type": t, "text": m.group(0)}
                        for r, t in self.rx for m in r.finditer(text or "")])


class Gliner:
    name = "gliner"

    def __init__(self, threshold: float | None = None):
        from gliner import GLiNER

        g = N["gliner"]
        self.m = GLiNER.from_pretrained(g["model"])
        self.m.eval()
        self.labels = g["labels"]
        self.back = {v: k for k, v in self.labels.items()}
        self.threshold = g["threshold"] if threshold is None else threshold

    @staticmethod
    def chunks(text: str) -> list[tuple[int, str]]:
        """Куски ≤ chunk_words слов по границам предложений -> (смещение, текст)."""
        n, out, start, words = N["gliner"]["chunk_words"], [], 0, 0
        for m in re.finditer(r"[^.!?\n]+[.!?\n]*\s*", text):
            w = len(m.group(0).split())
            if words and words + w > n:
                out.append((start, text[start:m.start()]))
                start, words = m.start(), 0
            words += w
        if start < len(text):
            out.append((start, text[start:]))
        return out

    def extract(self, text: str) -> list[dict]:
        ents = []
        for off, chunk in self.chunks(text or ""):
            for e in self.m.predict_entities(chunk, list(self.labels.values()), threshold=self.threshold):
                ents.append({"start": off + e["start"], "end": off + e["end"], "type": self.back[e["label"]],
                             "text": text[off + e["start"]:off + e["end"]]})
        return resolve(ents)


class Hybrid:
    """Типы из N["hybrid"]["rules_types"] — словари и регулярки, остальные — GLiNER; перекрытия — resolve()."""
    name = "hybrid"

    def __init__(self):
        self.rules, self.gliner = Rules(), Gliner()
        self.rt = set(N["hybrid"]["rules_types"])

    def extract(self, text: str) -> list[dict]:
        return resolve([e for e in self.rules.extract(text) if e["type"] in self.rt] +
                       [e for e in self.gliner.extract(text) if e["type"] not in self.rt])


def load(name: str | None = None):
    return {"rules": Rules, "gliner": Gliner, "hybrid": Hybrid}[name or N["model"]]()
