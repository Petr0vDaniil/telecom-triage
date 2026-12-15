"""Классификаторы: TF-IDF (слова 1–2 + символы 3–5) → LogisticRegression.

sub_intent и urgency — по request_pre_agent, sentiment — по client_all (config.yaml → classifier.inputs).
intent — по иерархии label_schema: вероятности sub_intent суммируются по intent.
"""
from __future__ import annotations

import re

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

from src import CFG, path, sub2intent

C = CFG["classifier"]
TARGETS = list(C["inputs"])


def vectorizer() -> FeatureUnion:
    w, c = dict(C["tfidf_word"]), dict(C["tfidf_char"])
    w["ngram_range"], c["ngram_range"] = tuple(w["ngram_range"]), tuple(c["ngram_range"])
    return FeatureUnion([("word", TfidfVectorizer(**w)), ("char", TfidfVectorizer(**c))])


def fit(texts: list[str], labels: list[str]) -> dict:
    vec = vectorizer()
    X = vec.fit_transform(texts)
    clf = LogisticRegression(**C["logreg"], random_state=CFG["seed"]).fit(X, labels)
    return {"vec": vec, "clf": clf}


def intent_proba(P: np.ndarray, classes: list[str]) -> tuple[np.ndarray, list[str]]:
    m = sub2intent()
    intents = sorted({m[c] for c in classes})
    agg = np.zeros((P.shape[0], len(intents)))
    for j, c in enumerate(classes):
        agg[:, intents.index(m[c])] += P[:, j]
    return agg, intents


_NS = C["no_substance"]
_GREET = re.compile(_NS["greeting_rx"])


def no_substance(text: str) -> bool:
    """Обращение без сути: пусто или одни приветствия (например, реплика агента, попавшая к клиенту)."""
    rest = _GREET.sub(" ", text or "")
    return len(re.findall(r"[a-z0-9']+", rest.lower())) < _NS["min_words"]


class Classifier:
    def __init__(self):
        self.m = {t: joblib.load(path(f"{CFG['models_dir']}/{t}.joblib")) for t in TARGETS}
        self.k = C["topk"]

    def proba(self, target: str, texts: list[str], rules: bool = True) -> tuple[np.ndarray, list[str]]:
        """Вероятности классов; для sub_intent обращения без сути -> other с вероятностью 1 (rules=False — без правила)."""
        m = self.m[target]
        P, cl = m["clf"].predict_proba(m["vec"].transform(texts)), list(m["clf"].classes_)
        if rules and target == "sub_intent":
            ns = np.array([no_substance(t) for t in texts], dtype=bool)
            if ns.any():
                P[ns] = 0.0
                P[ns, cl.index("other")] = 1.0
        return P, cl

    def predict(self, inputs: dict[str, list[str]]) -> list[dict]:
        """inputs: имя входа (request_pre_agent, client_all) -> тексты. -> по примеру: sub_intent, prob, top (k пар),
        intent, urgency, sentiment."""
        P, cl = self.proba("sub_intent", inputs[C["inputs"]["sub_intent"]])
        PI, ci = intent_proba(P, cl)
        out = []
        for row, irow in zip(P, PI):
            idx = np.argsort(-row)[: self.k]
            out.append({"sub_intent": cl[idx[0]], "prob": float(row[idx[0]]), "top": [(cl[j], float(row[j])) for j in idx],
                        "intent": ci[int(irow.argmax())]})
        for t in ("urgency", "sentiment"):
            Pt, ct = self.proba(t, inputs[C["inputs"][t]])
            for o, row in zip(out, Pt):
                o[t] = ct[int(row.argmax())]
        return out
