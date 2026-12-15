"""Telecom Support Triage: конфиг и схема меток, общие для всех модулей."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))


def path(rel: str) -> Path:
    p = ROOT / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


@lru_cache(maxsize=1)
def schema() -> dict:
    return yaml.safe_load(path(CFG["data"]["schema"]).read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def sub2intent() -> dict[str, str]:
    return {sub: it for it, d in schema()["intents"].items() for sub in d["sub_intents"]}
