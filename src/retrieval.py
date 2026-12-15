"""Поиск статей БЗ: dense BGE-M3 (CLS-вектор, косинус) по статьям top-3 sub_intent классификатора."""
from __future__ import annotations

import json

import numpy as np

from src import CFG, path

R = CFG["retrieval"]


def load_articles() -> list[dict]:
    return json.loads(path(CFG["data"]["articles"]).read_text(encoding="utf-8"))


def article_text(a: dict) -> str:
    parts = [a["title"] + ".", "Symptoms: " + "; ".join(a["symptoms"]) + ".", "Steps: " + " ".join(a["steps"])]
    if a.get("escalate_if"):
        parts.append("Escalate if: " + a["escalate_if"])
    return " ".join(parts)


class Encoder:
    def __init__(self, model: str = R["model"]):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModel.from_pretrained(model).eval()

    def __call__(self, texts: list[str], max_len: int) -> np.ndarray:
        torch, out = self.torch, []
        with torch.inference_mode():
            for i in range(0, len(texts), R["batch_size"]):
                b = self.tok(texts[i:i + R["batch_size"]], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
                v = self.model(**b).last_hidden_state[:, 0].float()
                out.append(torch.nn.functional.normalize(v, p=2, dim=-1).numpy())
        return np.vstack(out) if out else np.zeros((0, 1024), dtype=np.float32)


class Retriever:
    def __init__(self, articles: list[dict] | None = None, encoder: Encoder | None = None):
        self.articles = articles or load_articles()
        self.enc = encoder or Encoder()
        self.a_emb = self.enc([article_text(a) for a in self.articles], R["article_max_len"])
        self.subs = np.array([a["sub_intent"] for a in self.articles])

    def scores(self, queries: list[str]) -> np.ndarray:
        """Косинус запрос × статья: (n_queries, n_articles)."""
        return self.enc(queries, R["query_max_len"]) @ self.a_emb.T

    def allowed(self, subs: set[str] | None, removed: np.ndarray | None = None) -> np.ndarray:
        """Индексы статей с sub_intent из subs (None — вся БЗ), без убранных."""
        idx = np.arange(len(self.articles)) if subs is None else np.flatnonzero(np.isin(self.subs, list(subs)))
        return idx[~removed[idx]] if removed is not None else idx

    def rank(self, row: np.ndarray, subs: set[str] | None, removed: np.ndarray | None = None) -> list[int]:
        idx = self.allowed(subs, removed)
        return [int(i) for i in idx[np.argsort(-row[idx], kind="stable")]]
