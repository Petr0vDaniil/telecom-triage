"""Сквозной пайплайн: сообщение или реплики диалога → классификация → маршрут → статья БЗ → черновик или отказ; NER.

  analyze("my phone has no signal since yesterday")
  analyze([{"speaker": "client", "text": "..."}, {"speaker": "agent", "text": "..."}, ...])   # реплики до момента t

Модели грузятся один раз (при первом вызове).
"""
from __future__ import annotations

import re
import time
from functools import lru_cache

import numpy as np

from src import CFG
from src import draft as D
from src.classify import Classifier
from src.ner import load as load_ner
from src.retrieval import Retriever

I = CFG["inputs"]
_PROBLEM, _AUTH, _ACK = re.compile(I["problem_rx"]), re.compile(I["auth_rx"]), re.compile(I["ack_rx"])
_ACTION = re.compile(I["agent_action_rx"])
_M_TURN = [(re.compile(p), r) for p, r in I["mask_turn"]]
_M_REQ = [(re.compile(p), r) for p, r in I["mask_request"]]


def mask(text: str) -> str:
    for rules in (_M_TURN, _M_REQ):
        for rx, rep in rules:
            text = rx.sub(rep, text)
    return text


def _skip(text: str) -> bool:
    low = text.lower()
    return bool((_AUTH.search(low) and not _PROBLEM.search(low)) or _ACK.fullmatch(low))


def inputs_from_turns(turns: list[dict]) -> dict[str, str]:
    """Реплики {speaker: client|agent, text} до момента t -> {request_pre_agent, client_all}.
    pre_agent — первая содержательная реплика клиента (из первых 4) + его реплики до первой реплики агента с действием
    или диагнозом; client_all — все реплики клиента."""
    T = [(i, t["speaker"], (t.get("text") or "").strip()) for i, t in enumerate(turns)]
    client = [(i, x) for i, s, x in T if s == "client" and x]
    out = {"request_pre_agent": "", "client_all": mask(" ".join(x for _, x in client))}
    cand = [(i, x) for i, x in client[: I["max_client_turns"]] if not _skip(x)]
    if not cand:
        return out
    t1, c1 = cand[0]
    stop = next((i for i, s, x in T if s == "agent" and i > t1 and _ACTION.search(x)), None)
    pre = [x for i, s, x in T if s == "client" and i > t1 and (stop is None or i < stop) and x and not _skip(x)]
    out["request_pre_agent"] = mask(" ".join([c1, *pre]))
    return out


class Triage:
    def __init__(self):
        self.cls = Classifier()
        self.r = Retriever()
        self.arts = self.r.articles
        self.ner = load_ner()

    def best_article(self, c: dict, row: np.ndarray, removed: np.ndarray | None = None) -> tuple[int | None, float, list[int]]:
        """Лучшая статья среди статей top-k sub_intent -> (индекс | None, косинус, порядок кандидатов)."""
        order = self.r.rank(row, {s for s, _ in c["top"]}, removed)
        return (order[0], float(row[order[0]]), order) if order else (None, float("nan"), order)

    def __call__(self, x: str | list[dict]) -> dict:
        if isinstance(x, str):
            pre = all_ = (x or "").strip()
        else:
            inp = inputs_from_turns(x)
            pre, all_ = inp["request_pre_agent"], inp["client_all"]
        t, t0 = {}, time.perf_counter()
        c = self.cls.predict({"request_pre_agent": [pre], "client_all": [all_]})[0]
        t["classifier"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        row = self.r.scores([pre])[0]
        j, score, order = self.best_article(c, row)
        t["search"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        art = self.arts[j] if j is not None else None
        rt = D.route(c["intent"], c["sub_intent"], c["urgency"])
        reasons = D.refusal_reasons(c, art, score)
        text = D.refusal(rt) if reasons else D.template(art, rt)
        t["draft"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        ents = self.ner.extract(all_)
        t["ner"] = time.perf_counter() - t0
        link = CFG["demo"]["source_link"]
        return {
            "input": {"request_pre_agent": pre, "client_all": all_},
            "intent": c["intent"], "sub_intent": c["sub_intent"],
            "sub_intent_top3": [{"sub_intent": s, "prob": round(p, 3)} for s, p in c["top"]],
            "urgency": c["urgency"], "sentiment": c["sentiment"],
            "entities": [{k: e[k] for k in ("type", "text", "start", "end")} for e in ents],
            "queue": rt["queue"], "priority": rt["priority"], "route_rule": rt["rule"],
            "articles": [{**{k: self.arts[i][k] for k in ("id", "title", "sub_intent", "symptom", "steps", "escalate_if",
                                                          "sources", "n_dialogs")},
                          "score": round(float(row[i]), 3), "source_links": [link.format(cid=s) for s in self.arts[i]["sources"]]}
                         for i in order[:3]],
            "chosen_article": art["id"] if art else None, "refused": bool(reasons), "refusal_reasons": reasons,
            "draft": text,
            "latency_ms": {**{k: round(1000 * v, 1) for k, v in t.items()}, "total": round(1000 * sum(t.values()), 1)},
        }


@lru_cache(maxsize=1)
def triage() -> Triage:
    return Triage()


def analyze(x: str | list[dict]) -> dict:
    """Текст клиента (все его реплики до текущего момента) или реплики диалога до момента t -> результат пайплайна."""
    return triage()(x)
