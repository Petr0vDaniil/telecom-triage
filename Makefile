PY := uv run python

.PHONY: setup train evaluate demo test ensemble

# зависимости из uv.lock (torch CPU); при первом запуске модели BGE-M3 и GLiNER (~3 ГБ) скачиваются с Hugging Face
setup:
	uv sync --frozen

# TF-IDF-классификаторы на data/train.csv -> models/ (~1 мин)
train:
	$(PY) -m src.train

# метрики на эталоне -> reports/evaluation.json, reports/predictions_reference.csv (~7 мин на CPU)
evaluate:
	$(PY) -m src.evaluate

# ансамбль TF-IDF + DeBERTa: нужны reports/deberta_*_{val,reference}.csv из notebooks/colab_deberta.ipynb
ensemble:
	$(PY) -m src.ensemble

# http://127.0.0.1:7860
demo:
	$(PY) -m src.app

test:
	uv run pytest tests/ -q
