"""Пересчёт метрик на эталоне 300 (и val для классификаторов) -> reports/evaluation.json, reports/predictions_reference.csv.

  uv run python -m src.evaluate        # ~5 мин на CPU: эмбеддинги BGE-M3 и GLiNER

Классификация — macro-F1, accuracy, accuracy@k; NER — entity P/R/F1 strict и partial; поиск — Recall@k, MRR
(строгая и мягкая релевантность); отказ — на полной БЗ и в тесте «статьи нет»; согласие эталона с человеком; латентность.
95% CI — перцентильный bootstrap, seed из config.yaml.
"""
from __future__ import annotations

import json
import random
import time

import numpy as np
import polars as pl

from src import CFG, path
from src import draft as D
from src import metrics as M
from src.classify import intent_proba
from src.ner import Gliner, Hybrid, Rules
from src.pipeline import triage
from src.train import load

E, RF = CFG["evaluate"], CFG["refusal"]
NB = E["n_boot"]


def topk(P: np.ndarray, classes: list[str], k: int) -> list[list[str]]:
    return [[classes[j] for j in row] for row in np.argsort(-P, axis=1)[:, :k]]


def classification(tr, df: pl.DataFrame) -> dict:
    out, k = {}, max(E["ks"])
    P, cl = tr.cls.proba("sub_intent", df["request_pre_agent"].to_list())
    PI, ci = intent_proba(P, cl)
    for name, (p, c) in {"sub_intent": (P, cl), "intent": (PI, ci)}.items():
        top = topk(p, c, k)
        out[name] = M.classification(df[name].to_list(), [t[0] for t in top], top, ks=(3, 5), n_boot=NB)
    for t in ("urgency", "sentiment"):
        p, c = tr.cls.proba(t, df[CFG["classifier"]["inputs"][t]].to_list())
        out[t] = M.classification(df[t].to_list(), [c[j] for j in p.argmax(1)], n_boot=NB)
    return out


def human(df: pl.DataFrame, pred_intent: list[str], pred_sub: list[str]) -> dict:
    h = pl.read_csv(path(CFG["data"]["human_check"]))
    j = h.join(df.select("conversation_id", "intent", "sub_intent").with_columns(
        pl.Series("p_intent", pred_intent), pl.Series("p_sub", pred_sub)), on="conversation_id", suffix="_ref")
    return {"n": j.height,
            "reference": {f: M.agreement(j[f], j[f + "_ref"], NB) for f in ("intent", "sub_intent")},
            "classifier": {"intent": M.agreement(j["intent"], j["p_intent"], NB), "sub_intent": M.agreement(j["sub_intent"], j["p_sub"], NB)}}


def ner() -> dict:
    rows = [json.loads(x) for x in path(CFG["data"]["ner_reference"]).read_text().splitlines()]
    gold, types = [r["entities"] for r in rows], CFG["ner"]["types"]
    out = {"n_texts": len(rows), "n_gold": {t: sum(e["type"] == t for g in gold for e in g) for t in [*types, "AMOUNT"]}}
    for m in (Rules(), Gliner(), Hybrid()):
        pred, ts = [], []
        for r in rows:
            t0 = time.perf_counter()
            pred.append(m.extract(r["text"]))
            ts.append(1000 * (time.perf_counter() - t0))
        out[m.name] = {mode: M.entity_scores(gold, pred, mode, types, NB) for mode in ("strict", "partial")}
        out[m.name]["latency_ms"] = {"mean": float(np.mean(ts[1:])), "p95": float(np.percentile(ts[1:], 95))}
    return out


def holdout(subs: list[str]) -> list[str]:
    return sorted(random.Random(RF["test_seed"]).sample(sorted(s for s in set(subs) if s != "other"), RF["test_removed"]))


def retrieval_and_refusal(tr, df: pl.DataFrame) -> tuple[dict, dict, list[dict]]:
    arts, r = tr.arts, tr.r
    by = {(a["sub_intent"], a["symptom"]): i for i, a in enumerate(arts)}
    rel = [by.get((s, y), by[(s, None)]) for s, y in zip(df["sub_intent"], df["symptom"])]
    c = tr.cls.predict({k: df[k].to_list() for k in ("request_pre_agent", "client_all")})
    S = r.scores(df["request_pre_agent"].to_list())
    ret, rows = {}, []
    for flt in ("none", "sub_top3"):
        strict, soft = [], []
        for i in range(df.height):
            order = r.rank(S[i], None if flt == "none" else {s for s, _ in c[i]["top"]})
            strict.append(order.index(rel[i]) + 1 if rel[i] in order else 0)
            soft.append(next((p + 1 for p, j in enumerate(order) if r.subs[j] == df["sub_intent"][i]), 0))
        ret[flt] = {"strict": M.ranking(strict, E["ks"], NB), "soft": M.ranking(soft, E["ks"], NB)}
        if flt == "sub_top3":
            ranks = (strict, soft)

    def stats(removed_subs: list[str]) -> dict[str, np.ndarray]:
        removed = np.isin(r.subs, removed_subs)
        st = {k: [] for k in ("p_art", "other", "has_art", "score", "in_top", "correct", "strict", "art")}
        for i in range(df.height):
            j, sc, _ = tr.best_article(c[i], S[i], removed)
            a = arts[j] if j is not None else None
            st["p_art"].append(dict(c[i]["top"]).get(a["sub_intent"], 0.0) if a else c[i]["prob"])
            st["other"].append(c[i]["sub_intent"] == "other")
            st["has_art"].append(j is not None)
            st["score"].append(sc if j is not None else -1.0)
            st["in_top"].append(j is not None and r.subs[j] in {s for s, _ in c[i]["top"]})
            st["correct"].append(j is not None and r.subs[j] == df["sub_intent"][i])
            st["strict"].append(j == rel[i])
            st["art"].append(j)
        return {k: np.array(v) for k, v in st.items()}

    def refuse(st, tau1, tau2=RF["tau2"]):
        return st["other"] | (st["p_art"] < tau1) | ~st["has_art"] | (st["score"] < tau2) | ~st["in_top"]

    full = stats([])
    rf = refuse(full, RF["tau1"])
    rm = holdout(list(r.subs))
    st = stats(rm)
    ood = df["sub_intent"].is_in(rm).to_numpy()
    m = refuse(st, RF["tau1"])
    grid = np.round(np.arange(RF["tau1_grid"][0], RF["tau1_grid"][1] + 1e-9, RF["tau1_grid"][2]), 4)
    curve = []
    for a in grid:
        mf, mt = refuse(full, a), refuse(st, a)
        curve.append({"tau1": float(a), "refusal_rate": float(mf.mean()),
                      "answered_correct": float(full["correct"][~mf].mean()) if (~mf).any() else float("nan"),
                      "refusal_ood": float(mt[ood].mean()), "false_refusal": float(mt[~ood].mean())})
    refusal = {"tau1": RF["tau1"], "tau2": RF["tau2"],
               "full": {"refusal_rate": M.share(rf, NB), "answered_correct_soft": M.share(full["correct"][~rf], NB),
                        "answered_correct_strict": M.share(full["strict"][~rf], NB),
                        "correct_without_refusal": M.share(full["correct"], NB)},
               "test": {"removed": rm, "n_ood": int(ood.sum()), "n_in": int((~ood).sum()),
                        "refusal_ood": M.share(m[ood], NB), "false_refusal": M.share(m[~ood], NB), "curve_tau1": curve}}
    for i, (ci, cid) in enumerate(zip(c, df["conversation_id"])):
        j = full["art"][i]
        rt = D.route(ci["intent"], ci["sub_intent"], ci["urgency"])
        rows.append({"conversation_id": cid, "true_sub_intent": df["sub_intent"][i], "pred_sub_intent": ci["sub_intent"],
                     "prob": round(ci["prob"], 4), "top3": "|".join(s for s, _ in ci["top"]), "pred_intent": ci["intent"],
                     "urgency": ci["urgency"], "sentiment": ci["sentiment"],
                     "article": arts[j]["id"] if j is not None else None, "relevant_article": arts[rel[i]]["id"],
                     "rank_strict": ranks[0][i], "rank_soft": ranks[1][i], "refused": bool(rf[i]),
                     "correct_soft": bool(full["correct"][i]), "correct_strict": bool(full["strict"][i]),
                     "queue": rt["queue"], "priority": rt["priority"],
                     "draft": D.refusal(rt) if rf[i] else D.template(arts[j], rt)})
    return ret, refusal, rows


def latency(tr, texts: list[str]) -> dict:
    tr(texts[0])
    L = [tr(t)["latency_ms"] for t in texts]
    return {k: {"mean": float(np.mean([x[k] for x in L])), "p95": float(np.percentile([x[k] for x in L], 95))} for k in L[0]}


def fmt(x: list[float]) -> str:
    return f"{x[0]:.3f} [{x[1]:.3f}–{x[2]:.3f}]"


def main() -> None:
    t0 = time.perf_counter()
    tr = triage()
    ref, val = load("reference"), load("val")
    res = {"classification": {"reference": classification(tr, ref), "val": classification(tr, val)}}
    p = tr.cls.predict({k: ref[k].to_list() for k in ("request_pre_agent", "client_all")})
    res["human_agreement"] = human(ref, [x["intent"] for x in p], [x["sub_intent"] for x in p])
    res["retrieval"], res["refusal"], rows = retrieval_and_refusal(tr, ref)
    res["ner"] = ner()
    res["latency_ms"] = latency(tr, ref["request_pre_agent"].to_list()[: E["latency_n"]])
    path(E["out"]).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    pl.DataFrame(rows).write_csv(path(E["predictions"]))

    c, rr, rf, n, h = res["classification"]["reference"], res["retrieval"], res["refusal"], res["ner"], res["human_agreement"]
    print("эталон 300, 95% CI:")
    for t in ("sub_intent", "intent", "urgency", "sentiment"):
        print(f"  {t:10s} macro-F1 {fmt(c[t]['macro_f1'])}  accuracy {fmt(c[t]['accuracy'])}"
              + (f"  acc@3 {c[t]['acc@3'][0]:.3f}" if "acc@3" in c[t] else ""))
    for m in ("rules", "gliner", "hybrid"):
        print(f"  NER {m:6s} strict F1 {fmt(n[m]['strict']['f1'])}  partial F1 {n[m]['partial']['f1'][0]:.3f}  "
              f"{n[m]['latency_ms']['mean']:.0f} мс/текст")
    for flt in ("none", "sub_top3"):
        for rel in ("strict", "soft"):
            x = rr[flt][rel]
            print(f"  поиск {flt:8s} {rel:6s} R@1 {fmt(x['R@1'])}  R@5 {x['R@5'][0]:.3f}  MRR {x['MRR'][0]:.3f}")
    print(f"  отказ (τ1 {rf['tau1']}, τ2 {rf['tau2']}): отказов {fmt(rf['full']['refusal_rate'])}, верных среди ответов "
          f"{rf['full']['answered_correct_soft'][0]:.3f}; статьи нет — отказ {fmt(rf['test']['refusal_ood'])}, "
          f"ложный {fmt(rf['test']['false_refusal'])}")
    print(f"  эталон против человека (n={h['n']}): sub_intent accuracy {fmt(h['reference']['sub_intent']['accuracy'])}, "
          f"κ {h['reference']['sub_intent']['kappa'][0]:.3f}")
    la = res["latency_ms"]
    print(f"  латентность analyze(), мс: всего {la['total']['mean']:.0f} / p95 {la['total']['p95']:.0f}")
    print(f"-> {E['out']}, {E['predictions']} ({time.perf_counter() - t0:.0f} с)")


if __name__ == "__main__":
    main()
