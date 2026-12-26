# Запуск

Скачайте [данные соревнования](https://www.kaggle.com/competitions/mipt-gnn-2026/data) и распакуйте в каталог `data/` в корне репозитория файлы `df_nodes.parquet`, `df_edges.parquet`, `train.csv`, `test.csv` и `sample_submission.csv`.

В корне репозитория выполните команды для Python 3.11:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py
```

Прогнозы сохранятся в `submission.csv`. Для проверки ROC AUC на двух разбиениях выполните `python run.py --validate`.
