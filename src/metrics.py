"""Метрики с перцентильным bootstrap 95% CI: macro-F1, accuracy, accuracy@k, entity P/R/F1, Recall@k, MRR, κ."""
from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from sklearn.metrics import cohen_kappa_score, f1_score

SEED = 42


def bootstrap_ci(fn: Callable[[np.ndarray], float], n: int, n_boot: int = 1000, ci: float = 0.95,
                 seed: int = SEED) -> tuple[float, float, float]:
    """fn(индексы) -> метрика. -> (точечная оценка, нижняя, верхняя граница)."""
    rng = np.random.default_rng(seed)
    point = fn(np.arange(n))
    vals = np.array([fn(rng.integers(0, n, n)) for _ in range(n_boot)])
    a = (1 - ci) / 2
    return float(point), float(np.quantile(vals, a)), float(np.quantile(vals, 1 - a))


def macro_f1(y_true: Sequence, y_pred: Sequence) -> float:
    return float(f1_score(list(y_true), list(y_pred), average="macro", zero_division=0))


def accuracy(y_true: Sequence, y_pred: Sequence) -> float:
    return float(np.mean(np.asarray(y_true, dtype=object) == np.asarray(y_pred, dtype=object)))


def _macro_f1_int(t: np.ndarray, p: np.ndarray, n_lab: int) -> float:
    """macro-F1 по классам, встретившимся в t или p (как sklearn на подвыборке)."""
    tp = np.bincount(t[t == p], minlength=n_lab)
    nt, npred = np.bincount(t, minlength=n_lab), np.bincount(p, minlength=n_lab)
    present = (nt + npred) > 0
    f = np.where(nt + npred > 0, 2 * tp / np.maximum(nt + npred, 1), 0.0)
    return float(f[present].mean()) if present.any() else 0.0


def classification(y_true: Sequence, y_pred: Sequence, topk: Sequence[Sequence] | None = None, ks: Sequence[int] = (3,),
                   n_boot: int = 1000, seed: int = SEED) -> dict:
    """macro-F1, accuracy (+ accuracy@k по topk) с CI на одних и тех же ресэмплах. -> {name: [точка, низ, верх]}."""
    yt, yp = np.asarray(y_true, dtype=object), np.asarray(y_pred, dtype=object)
    labs = {v: j for j, v in enumerate(sorted(set(yt) | set(yp), key=str))}
    ti, pi = np.array([labs[v] for v in yt]), np.array([labs[v] for v in yp])
    fns = {"macro_f1": lambda i: _macro_f1_int(ti[i], pi[i], len(labs)), "accuracy": lambda i: float(np.mean(ti[i] == pi[i]))}
    if topk is not None:
        for k in ks:
            hit = np.array([t in list(c)[:k] for t, c in zip(yt, topk)], dtype=float)
            fns[f"acc@{k}"] = lambda i, h=hit: float(h[i].mean())
    out = {"n": len(yt)}
    for name, fn in fns.items():
        out[name] = list(bootstrap_ci(fn, len(yt), n_boot, seed=seed))
    return out


def per_class_f1(y_true: Sequence, y_pred: Sequence) -> dict[str, float]:
    labels = sorted(set(y_true) | set(y_pred))
    return dict(zip(labels, map(float, f1_score(list(y_true), list(y_pred), labels=labels, average=None, zero_division=0))))


def share(x: Sequence[bool], n_boot: int = 1000, seed: int = SEED) -> list[float]:
    """Доля True с CI (nan, если пусто)."""
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return [float("nan")] * 3
    return list(bootstrap_ci(lambda i: float(x[i].mean()), len(x), n_boot, seed=seed))


# ------------------------------------------------------------------------------------------------------------ поиск
def ranking(ranks: Sequence[int], ks: Sequence[int] = (1, 3, 5), n_boot: int = 1000, seed: int = SEED) -> dict:
    """ranks: позиция первой релевантной статьи (1…), 0 — нет в выдаче. -> Recall@k и MRR с CI."""
    rk = np.asarray(ranks)
    out = {f"R@{k}": share((rk > 0) & (rk <= k), n_boot, seed) for k in ks}
    rr = np.where(rk > 0, 1.0 / np.maximum(rk, 1), 0.0)
    out["MRR"] = list(bootstrap_ci(lambda i: float(rr[i].mean()), len(rr), n_boot, seed=seed))
    return out


# -------------------------------------------------------------------------------------------------------------- NER
def _key(e: dict) -> tuple:
    return e["start"], e["end"], e["type"]


def match(gold: list[dict], pred: list[dict], mode: str) -> tuple[int, int, int]:
    """-> tp, n_pred, n_gold. strict: тип и границы; partial: тот же тип и пересечение, один к одному."""
    if mode == "strict":
        g = {_key(e) for e in gold}
        return sum(_key(e) in g for e in pred), len(pred), len(gold)
    used, tp = set(), 0
    for p in pred:
        for i, g in enumerate(gold):
            if i not in used and g["type"] == p["type"] and p["start"] < g["end"] and g["start"] < p["end"]:
                used.add(i)
                tp += 1
                break
    return tp, len(pred), len(gold)


def prf(tp: float, n_pred: float, n_gold: float) -> tuple[float, float, float]:
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def entity_scores(gold: list[list[dict]], pred: list[list[dict]], mode: str, types: list[str], n_boot: int = 1000,
                  seed: int = SEED) -> dict:
    """Микро P/R/F1 с CI (bootstrap по текстам) и F1 по типам."""
    keep = lambda es, ts: [e for e in es if e["type"] in ts]  # noqa: E731
    A = np.array([match(keep(g, types), keep(p, types), mode) for g, p in zip(gold, pred)], dtype=float)
    rng = np.random.default_rng(seed)
    boots = np.array([prf(*A[rng.integers(0, len(A), len(A))].sum(0)) for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    out = {name: [v, float(lo[j]), float(hi[j])] for j, (name, v) in enumerate(zip(("precision", "recall", "f1"), prf(*A.sum(0))))}
    out["by_type"] = {}
    for t in types:
        B = np.array([match(keep(g, [t]), keep(p, [t]), mode) for g, p in zip(gold, pred)], dtype=float)
        fb = np.array([prf(*B[rng.integers(0, len(B), len(B))].sum(0))[2] for _ in range(n_boot)])
        out["by_type"][t] = {"f1": [prf(*B.sum(0))[2], *map(float, np.percentile(fb, [2.5, 97.5]))],
                             "n_gold": int(B[:, 2].sum()), "n_pred": int(B[:, 1].sum())}
    return out


# -------------------------------------------------------------------------------------------------------- согласие
def agreement(a: Sequence, b: Sequence, n_boot: int = 1000, seed: int = SEED) -> dict:
    """Доля совпадений и κ Коэна с CI."""
    a, b = np.asarray(a, dtype=object), np.asarray(b, dtype=object)

    def kappa(x, y):
        return float(cohen_kappa_score(list(x), list(y))) if len(set(x) | set(y)) > 1 else 1.0

    rng = np.random.default_rng(seed)
    boots = np.array([(float((a[i] == b[i]).mean()), kappa(a[i], b[i]))
                      for i in (rng.integers(0, len(a), len(a)) for _ in range(n_boot))])
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    return {"accuracy": [float((a == b).mean()), float(lo[0]), float(hi[0])], "kappa": [kappa(a, b), float(lo[1]), float(hi[1])]}


def paired_diff(y_true: Sequence, pred_a: Sequence, pred_b: Sequence, n_boot: int = 1000, seed: int = SEED) -> dict:
    """macro-F1(b) − macro-F1(a) на одних ресэмплах -> {diff: [точка, низ, верх], p_b_better}."""
    yt, pa, pb = (np.asarray(x, dtype=object) for x in (y_true, pred_a, pred_b))
    labs = {v: j for j, v in enumerate(sorted(set(yt) | set(pa) | set(pb), key=str))}
    t, a, b = (np.array([labs[v] for v in x]) for x in (yt, pa, pb))
    fn = lambda i: _macro_f1_int(t[i], b[i], len(labs)) - _macro_f1_int(t[i], a[i], len(labs))  # noqa: E731
    rng = np.random.default_rng(seed)
    vals = np.array([fn(rng.integers(0, len(t), len(t))) for _ in range(n_boot)])
    return {"diff": [fn(np.arange(len(t))), float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))],
            "p_b_better": float(np.mean(vals > 0))}
