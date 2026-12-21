# Калибровка камеры по нескольким шахматным доскам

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
