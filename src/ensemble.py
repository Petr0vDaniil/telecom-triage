"""Ансамбль TF-IDF + DeBERTa по сохранённым вероятностям (DeBERTa обучается в notebooks/colab_deberta.ipynb).

Вход: reports/deberta_<задача>_{val,reference}.csv из Colab. p = w · DeBERTa + (1 − w) · TF-IDF; w подбирается на val
по macro-F1, эталон — только итоговая таблица. Выход: reports/ensemble.json.

  uv run python -m src.ensemble
"""
from __future__ import annotations

import json

import numpy as np
import polars as pl

from src import CFG, path
from src import metrics as M
from src.classify import C, Classifier, intent_proba, no_substance
from src.train import load

E = CFG["ensemble"]


def probs(task: str, split: str, clf: Classifier) -> tuple[pl.DataFrame, np.ndarray, np.ndarray, list[str]]:
    """-> (кадр split в порядке DeBERTa, P TF-IDF, P DeBERTa, классы) — колонки классов выровнены по именам."""
    db = pl.read_csv(path(E["deberta"].format(task=task, split=split)))
    df = load(split).join(db.select("conversation_id"), on="conversation_id", how="semi")
    df = db.select("conversation_id").join(df, on="conversation_id", how="left")
    P, cl = clf.proba(task, df[C["inputs"][task]].to_list())
    classes = [c for c in db.columns if c not in ("conversation_id", "true")]
    assert set(classes) == set(cl), f"{task}: классы DeBERTa и TF-IDF различаются"
    B = db.select(classes).to_numpy().copy()
    if task == "sub_intent":   # правило «нет сути» -> other одинаково для всех моделей
        ns = np.array([no_substance(t) for t in df[C["inputs"][task]]], dtype=bool)
        B[ns] = np.eye(len(classes))[classes.index("other")]
    return df, P[:, [cl.index(c) for c in classes]], B, classes


def scores(y, P, classes, n_boot, topk=False):
    order = np.argsort(-P, axis=1)
    pred = [classes[j] for j in order[:, 0]]
    top = [[classes[j] for j in r[:3]] for r in order] if topk else None
    return pred, M.classification(y, pred, top, ks=(3,), n_boot=n_boot)


def main() -> None:
    clf, out = Classifier(), {}
    for task in E["tasks"]:
        f = path(E["deberta"].format(task=task, split="val"))
        if not f.exists():
            print(f"{task}: нет {f.name} — пропуск (обучить в notebooks/colab_deberta.ipynb)")
            continue
        d = {s: probs(task, s, clf) for s in ("val", "reference")}
        grid = np.round(np.arange(0, 1 + 1e-9, E["w_step"]), 4)
        dv, tv, bv, cl = d["val"]
        curve = [(float(w), M.macro_f1(dv[task], [cl[j] for j in (w * bv + (1 - w) * tv).argmax(1)])) for w in grid]
        w = max(curve, key=lambda x: (round(x[1], 6), -x[0]))[0]   # при равенстве — меньший вес DeBERTa
        res = {"w_deberta": w, "curve_val": curve}
        for split, (df, tf, db, cl) in d.items():
            y = df[task].to_list()
            r, preds = {}, {}
            for name, P in (("tfidf", tf), ("deberta", db), ("ensemble", w * db + (1 - w) * tf)):
                preds[name], r[name] = scores(y, P, cl, CFG["evaluate"]["n_boot"], topk=task == "sub_intent")
                if task == "sub_intent":
                    PI, ci_ = intent_proba(P, cl)
                    r[name]["intent"] = M.classification(df["intent"].to_list(), [ci_[j] for j in PI.argmax(1)],
                                                         n_boot=CFG["evaluate"]["n_boot"])
            for name in ("deberta", "ensemble"):
                r[f"{name}_minus_tfidf"] = M.paired_diff(y, preds["tfidf"], preds[name], CFG["evaluate"]["n_boot"])
            res[split] = r
        out[task] = res
        print(f"{task}: w(DeBERTa) = {w} по val")
        for split in ("val", "reference"):
            r = res[split]
            print(f"  {split:9s} macro-F1: " + "  ".join(f"{n} {r[n]['macro_f1'][0]:.3f} [{r[n]['macro_f1'][1]:.3f}–{r[n]['macro_f1'][2]:.3f}]"
                                                     for n in ("tfidf", "deberta", "ensemble"))
                  + f"  | ансамбль − TF-IDF {r['ensemble_minus_tfidf']['diff'][0]:+.3f} "
                    f"[{r['ensemble_minus_tfidf']['diff'][1]:+.3f}…{r['ensemble_minus_tfidf']['diff'][2]:+.3f}]")
    if out:
        path(E["out"]).write_text(json.dumps(out, ensure_ascii=False, indent=1))
        print("->", E["out"])


if __name__ == "__main__":
    main()
