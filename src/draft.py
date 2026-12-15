"""Маршрут, отказ и черновик для агента.

Маршрут: intent -> очередь, urgency -> приоритет, правила-исключения (config.yaml → routing).
Отказ: other; вероятность класса найденной статьи < tau1; косинус < tau2; статьи нет или её sub_intent вне top-3.
Черновик: шаги статьи дословно со ссылкой [KB-xx], условие эскалации и очередь.
"""
from __future__ import annotations

from src import CFG

RT, RF = CFG["routing"], CFG["refusal"]


def route(intent: str, sub_intent: str, urgency: str) -> dict:
    queue, rule = RT["queues"].get(intent, RT["queues"]["other"]), None
    for r in RT["rules"]:
        w = r["when"]
        if sub_intent in w.get("sub_intent", [sub_intent]) and urgency in w.get("urgency", [urgency]):
            queue, rule = r["queue"], r["name"]
            break
    return {"queue": queue, "priority": RT["priority"][urgency], "rule": rule}


def article_prob(c: dict, article: dict | None) -> float:
    """Вероятность sub_intent статьи по классификатору (0, если он вне top-k); без статьи — max prob."""
    return c["prob"] if article is None else dict(c["top"]).get(article["sub_intent"], 0.0)


def refusal_reasons(c: dict, article: dict | None, score: float, tau1: float = RF["tau1"], tau2: float = RF["tau2"]) -> list[str]:
    r = []
    if c["sub_intent"] == "other":
        r.append("other")
    if article_prob(c, article) < tau1:
        r.append("low_prob")
    if article is None:
        r.append("no_article")
    else:
        if score < tau2:
            r.append("low_score")
        if article["sub_intent"] not in {s for s, _ in c["top"]}:
            r.append("not_in_topk")
    return r


def template(article: dict, rt: dict) -> str:
    aid = article["id"]
    lines = [f"Маршрут: {rt['queue']}, приоритет {rt['priority']}", f"Инструкция [{aid}] {article['title']}"]
    lines += [f"{i}. {s} [{aid}]" for i, s in enumerate(article["steps"], 1)]
    lines.append(f"Эскалация: {article.get('escalate_if') or 'условие в статье не указано'} → {rt['queue']}")
    return "\n".join(lines)


def refusal(rt: dict) -> str:
    return RF["text"].format(queue=rt["queue"])
