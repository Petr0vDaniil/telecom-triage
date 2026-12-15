"""Обучение классификаторов на data/train.csv -> models/{sub_intent,urgency,sentiment}.joblib (~1 мин на CPU).

  uv run python -m src.train
"""
from __future__ import annotations

import time

import joblib
import polars as pl

from src import CFG, path
from src.classify import C, TARGETS, fit


def load(split: str) -> pl.DataFrame:
    return pl.read_csv(path(CFG["data"][split]), infer_schema_length=None).with_columns(
        pl.col("request_pre_agent", "client_all").fill_null(""))


def main() -> None:
    tr = load("train")
    for t in TARGETS:
        t0 = time.perf_counter()
        inp = C["inputs"][t]
        m = fit(tr[inp].to_list(), tr[t].to_list())
        joblib.dump({"input": inp, **m}, path(f"{CFG['models_dir']}/{t}.joblib"))
        print(f"  {t:10s} вход {inp:18s} классов {len(m['clf'].classes_):2d}  train {tr.height}  {time.perf_counter() - t0:.0f} с")


if __name__ == "__main__":
    main()
