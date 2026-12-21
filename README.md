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

- `results/summary.json` — сводка по группам и количеству досок
- `results/frames.csv` — результаты по каждому кадру
- `results/cases.csv` — отдельные калибровки. При `omitted=0` использованы все доски
- `results/sensitivity.svg` — график изменения фокусного расстояния
