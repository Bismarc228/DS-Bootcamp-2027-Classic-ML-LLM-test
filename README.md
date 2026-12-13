# DS Bootcamp 2027 Classic ML + LLM test

## Быстрый запуск

Нужны Python 3.14 и файлы `train.csv.gz` и `test.csv.gz` из задания. При первом запуске скачиваются веса RuBERT и E5 с Hugging Face. Исходный запуск был на Tesla T4 (16 ГБ). Для запуска без GPU укажите `--device cpu`.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train.py --data-dir /path/to/data --device cuda
python make_submission.py --data-dir /path/to/data
```

Для шага «Отправка решения» нужен `artifacts/submission-top10.txt`. Чтобы получить ещё и CSV, добавьте `--csv artifacts/submission.csv` к последней команде.

## Архитектура

- **60%** — трансформер. Attention связывает объявления одной выдачи. На вход идут табличные признаки, совпадения слов и триграмм, сходство эмбеддингов запроса и заголовка.
- **30%** — ансамбль на табличных и лексических признаках. В него входят гистограммные бустинги, LightGBM LambdaRank и SetNet.
- **10%** — CatBoost YetiRank на тех же признаках, что и у трансформера.

RuBERT-tiny2 и multilingual E5-small используются с замороженными весами. Для признаков истории на день `d` берём события по день `d−2` включительно. Коэффициенты смешивания лежат в [configs/final.json](configs/final.json).

[Версия V2 для CPU](https://github.com/Bismarc228/DS-Bootcamp-2027-Classic-ML-LLM-test-V2) обходится без нейросетей, поэтому заметно быстрее обучается и строит прогнозы. На Core i7-12700H обучение заняло 90 секунд, прогноз на всём тесте — 55 секунд, включая расчёт признаков. На Stepik V2 уступила 0,0111 по NDCG@10 (0,2982 против 0,3093).
