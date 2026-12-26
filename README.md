# Калибровка камеры по нескольким шахматным доскам

## Прогноз ошибки на контрольных снимках

[Сравнение трёх методов](docs/refined.md). Запуск через `uv run --locked python src/refine.py`. В `results/refined/shortlist.csv` сначала проверяйте сочетания с большим refined внутри одного кадра и числа потерь.

## Устойчивость калибровки при замене одной доски

[Эксперимент, результаты и команды запуска](docs/stability.md)

Для ранжирования возможных пропусков без перебора выполните `uv run --locked python src/transfer.py`. В `results/stability/shortlist.csv` больший балл priority означает более высокий приоритет проверки внутри одного кадра при равном числе пропусков.

## Потеря нескольких досок

[Обзор литературы, метод и результаты](docs/robustness.md)

Из корня проекта в PowerShell с Python 3.12.10 и uv

```powershell
git submodule update --init --recursive
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
uv run --locked python src/research.py
uv run --locked python results/scripts/plot_robustness.py
```

Для одного прогноза без перебора достаточно `uv run --locked python src/predict.py`.
Полный запуск сначала делает прогноз, затем выполняет `benchmark.py`, `analyze.py`, `summary.py` и `diagnostics.py`. При изменении настроек повторите полный запуск. Данные в `results/robustness/` перезаписываются.

- `forecast.csv` — прогноз доли превышений по кадру и числу пропусков. В `sample.csv` указаны локальные номера исключённых досок, прогноз сдвига в процентах и балл для ранжирования по риску ошибки проекции (чем выше, тем хуже).
- `observations.csv` — полный перебор. Пустое поле removed означает исходный кадр.
- `geometry.csv`, `metrics.csv`, `comparisons.csv` — характеристики кадров, оценки для каждого числа пропусков и отдельных сочетаний.
- `summary.csv`, `series.csv`, `diagnostics.csv` — сводки по методам, сериям и двум критериям. Пустая AUC означает отсутствие одного из классов.
- `budgets.csv`, `sensitivity.csv`, `counts.json` — анализ выборки, порогов и счётчики эксперимента.
- График сохраняется в `results/scripts/assets/robustness.svg`.

## Исходный эксперимент

Как изменятся фокусное расстояние и ошибка репроекции, если убрать из расчёта одну из досок в кадре?

В [датасете](https://github.com/domster704/multiboard-camera-calibration-dataset) 117 фотографий с Samsung Galaxy S24 Ultra. Для 65 кадров с 4–11 досками программа по очереди исключает каждую доску и заново калибрует камеру.

## Запуск

Нужны Python 3.12.10 и uv. Команды для PowerShell из корня проекта.

```powershell
git submodule update --init --recursive
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
uv run --locked python src/main.py
```

Разметка уже есть в датасете. Чтобы пропустить повторный поиск углов, укажите `AUDIT=false` в `.env`.

## Результаты

- `results/calibration/original/` — расчёт по разметке датасета. Начните с `summary.json` и `frames.csv`.
- `results/calibration/redetected/` — тот же расчёт после повторного поиска углов.
- `results/audit/` — сравнение двух прогонов.
- `results/annotations/` — разметка и превью из `src/annotate.py` и `src/prepare_dataset.py`.

Для проверки разметки и воспроизведения материалов статьи после `src/main.py` выполните команды из корня проекта.

```powershell
uv run --locked python src/annotate.py
uv run --locked python results/scripts/compare_single_and_pair_dropout.py
uv run --locked python results/scripts/summarize_board_exclusions.py
uv run --locked python results/scripts/prepare_article_figures.py
```

На исходном датасете проверка всех 117 кадров сохраняется в `results/annotations/check/`. Парные исключения попадают в `results/experiments/pair_dropout/`, сводная таблица и рисунки в `results/scripts/assets/`. Скрипт также копирует рисунки в `multiboard-camera-calibration-article/figures/`.
