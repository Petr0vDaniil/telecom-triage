"""Демо Gradio: сообщение клиента → intent / sub_intent / urgency / sentiment, сущности → очередь и приоритет →
статьи БЗ → черновик или отказ. CPU, без API-ключей; модели грузятся один раз при старте.

  uv run python -m src.app        # http://127.0.0.1:7860
"""
from __future__ import annotations

import html
import random
import time
from functools import lru_cache

from src import CFG
from src.pipeline import analyze, triage
from src.train import load

DM = CFG["demo"]


@lru_cache(maxsize=1)
def examples() -> dict[str, str]:
    """По одному примеру эталона на sub_intent (случайные sub_intent, seed): подпись -> текст."""
    import polars as pl

    ref = load("reference").filter(pl.col("request_pre_agent").str.split(" ").list.len() >= DM["examples_min_words"])
    rng = random.Random(CFG["seed"])
    subs = sorted(set(ref["sub_intent"]))
    rng.shuffle(subs)
    out = {}
    for s in subs[: DM["n_examples"]]:
        g = ref.filter(pl.col("sub_intent") == s)
        t = g["request_pre_agent"][rng.randrange(g.height)]
        out[f"{len(out) + 1:02d}. [{s}] {t[:70]}…"] = t
    return out


def _md_class(r: dict) -> str:
    top = "<br>".join(f"{i}. `{x['sub_intent']}` — {x['prob']:.2f}" for i, x in enumerate(r["sub_intent_top3"], 1))
    return (f"**intent:** `{r['intent']}`  \n**sub_intent (top-3):**<br>{top}  \n"
            f"**urgency:** `{r['urgency']}` · **sentiment:** `{r['sentiment']}`")


def _md_route(r: dict) -> str:
    rule = f" (правило `{r['route_rule']}`)" if r["route_rule"] else ""
    st = "**ОТКАЗ** — " + ", ".join(r["refusal_reasons"]) if r["refused"] else f"инструкция `{r['chosen_article']}`"
    return f"**очередь:** `{r['queue']}`{rule}  \n**приоритет:** `{r['priority']}`  \n**решение:** {st}"


def _html_articles(r: dict) -> str:
    parts = []
    for a in r["articles"]:
        steps = "".join(f"<li>{html.escape(s)}</li>" for s in a["steps"])
        esc = f"<p><b>Эскалация:</b> {html.escape(a['escalate_if'])}</p>" if a["escalate_if"] else ""
        src = ", ".join(f'<a href="{u}" target="_blank">{c[:8]}</a>' for c, u in zip(a["sources"], a["source_links"]))
        mark = " ✓" if a["id"] == r["chosen_article"] and not r["refused"] else ""
        sym = f" / {a['symptom']}" if a["symptom"] else ""
        parts.append(f"<details><summary><b>[{a['id']}]{mark}</b> {html.escape(a['title'])} — <code>{a['sub_intent']}{sym}</code>, "
                     f"cos {a['score']:.3f}</summary><ol>{steps}</ol>{esc}<p><b>Источники</b> "
                     f"({a['n_dialogs']} успешных диалогов в группе): {src}</p></details>")
    return "".join(parts) or "<p>Статей нет</p>"


def render(text: str):
    if not (text or "").strip():
        return "Введите сообщение клиента", "", "", "", "", None
    r = analyze(text)
    hl = {"text": text.strip(), "entities": [{"entity": e["type"], "start": e["start"], "end": e["end"]} for e in r["entities"]]}
    tm = " · ".join(f"{k}: {v:.0f} мс" for k, v in r["latency_ms"].items())
    return _md_class(r), _md_route(r), r["draft"], _html_articles(r), tm, hl


def build_ui():
    import gradio as gr

    ex = examples()
    with gr.Blocks(title="Telecom Support Triage") as ui:
        gr.Markdown("# Telecom Support Triage\nСообщение клиента → классификация → маршрут и срочность → инструкция из БЗ → "
                    "черновик для агента или отказ.")
        pick = gr.Dropdown(choices=list(ex), label="Пример из эталона (подставит текст)", value=None)
        text = gr.Textbox(lines=5, label="Сообщение клиента (все его реплики до текущего момента)")
        btn = gr.Button("Анализ", variant="primary")
        ents = gr.HighlightedText(label="Сущности (NER)", combine_adjacent=False, show_legend=True)
        with gr.Row():
            cls = gr.Markdown()
            rt = gr.Markdown()
        draft = gr.Textbox(lines=10, label="Черновик для агента", buttons=["copy"])
        gr.Markdown("### Top-3 статьи БЗ")
        arts = gr.HTML()
        tm = gr.Markdown()
        pick.change(lambda k: ex.get(k, ""), pick, text)
        outs = [cls, rt, draft, arts, tm, ents]
        btn.click(render, text, outs)
        text.submit(render, text, outs)
    return ui


def main() -> None:
    t0 = time.perf_counter()
    triage()
    print(f"модели загружены за {time.perf_counter() - t0:.0f} с")
    build_ui().launch(server_name=DM["host"], server_port=DM["port"])


if __name__ == "__main__":
    main()
