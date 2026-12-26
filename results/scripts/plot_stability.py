import csv
from pathlib import Path
from xml.sax.saxutils import escape

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    """Строит интервалы парной разности по сводке эксперимента."""
    results = ROOT / str(dotenv_values(ROOT / ".env")["RESULTS_DIR"])
    source = results / "stability" / "paired_summary.csv"
    with source.open(encoding="utf-8-sig") as stream:
        metrics = {
            row["metric"]: row
            for row in csv.DictReader(stream, delimiter=";")
            if float(row["tolerance"]) == 0.01
        }
    data = [
        ("hidden_30", "Разные оценки фокуса", "Исходная разметка, 30 итераций"),
        ("hidden_sb", "Разные оценки фокуса", "Повторный поиск углов, 30 итераций"),
        ("hidden_200", "Разные оценки фокуса", "Исходная разметка, 200 итераций"),
        ("control_auto", "Ухудшение на контроле", "Стандартный расчёт"),
        ("control_all", "Ухудшение на контроле", "Одновременно во всех четырёх режимах"),
    ]
    first = metrics["hidden_30"]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="610" viewBox="0 0 1060 610">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="Arial,sans-serif" fill="#192d42">',
    ]

    def label(
        x: float, y: int, value: str, size: int = 16, weight: int = 400, align: str = "start"
    ) -> None:
        svg.append(
            f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" font-weight="{weight}">{escape(value)}</text>'
        )

    def position(change: float) -> float:
        return 726 + 600 * change

    label(30, 40, "Что меняет одна доска на другой плоскости", 28, 700)
    label(
        30,
        72,
        f"{first['pairs']} пары на {first['frames']} кадрах. Число досок одинаково, разница охвата не превышает 1 п. п.",
        17,
    )
    label(30, 115, "Событие", 16, 700)
    label(355, 115, "До → после, %", 16, 700)
    label(726, 115, "Изменение доли, п. п.", 16, 700, "middle")
    for tick in range(-40, 41, 10):
        x = position(tick / 100)
        color = "#536373" if tick == 0 else "#d7dfe7"
        svg.append(f'<line x1="{x}" x2="{x}" y1="136" y2="471" stroke="{color}" />')
        label(x, 496, str(tick), 15, 400, "middle")
    for index, (key, name, detail) in enumerate(data):
        row = metrics[key]
        y = 168 + 67 * index
        label(30, y - 2, name, 18, 700)
        label(30, y + 19, detail, 14)
        label(
            355,
            y + 5,
            f"{100 * float(row['before']):.1f} → {100 * float(row['after']):.1f}".replace(".", ","),
            18,
        )
        low, center, high = [position(float(row[field])) for field in ("low", "delta", "high")]
        color = "#006b70" if index < 3 else "#ac4a20"
        svg.append(
            f'<path d="M {low} {y} H {high} M {low} {y - 6} v12 M {high} {y - 6} v12" stroke="{color}" stroke-width="2.5"/><circle cx="{center}" cy="{y}" r="6" fill="{color}"/>'
        )
    label(
        30,
        535,
        "Фокус расходится больше чем на 5% при разнице ошибок подгонки меньше 0,01 пикселя.",
        16,
    )
    label(
        30,
        559,
        "Ухудшение означает рост контрольной ошибки больше чем на 0,25 пикселя или сбой проверки.",
        16,
    )
    label(
        30,
        583,
        "Точка показывает среднее изменение по кадрам. Отрезок показывает 95%-й бутстреп-интервал.",
        16,
    )
    output = results / "scripts" / "assets" / "stability.svg"
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text("\n".join([*svg, "</g></svg>"]), encoding="utf-8")


if __name__ == "__main__":
    main()
