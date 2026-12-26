import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from config import load_settings
from infrastructure.dataset import rows


def main() -> None:
    """Рисует сравнение методов при двух разных событиях на одних фотографиях."""
    settings = load_settings()
    source = rows(settings.results / "robustness" / "diagnostics.csv")
    scores = {
        (row["method"], row["target"]): float(row["auc"])
        for row in source
        if row["clean"] == "False"
    }
    chart = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="510" viewBox="0 0 1000 510">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="Arial, sans-serif" fill="#192d40" font-size="18">',
    ]

    def label(x: int, y: int, text: str, size: int = 18) -> None:
        chart.append(f'<text x="{x}" y="{y}" font-size="{size}">{text}</text>')

    label(35, 45, "Ранжирование сочетаний при потере двух и более досок", 28)
    label(
        35, 78, "Средняя ROC AUC по кадрам. Значение 0,5 соответствует случайному ранжированию.", 18
    )
    for index in range(5):
        x = 280 + index * 150
        chart.append(f'<path d="M{x} 131 V455" stroke="#d4dce4"/>')
        label(x - 12, 480, f"{0.5 + index / 10:.1f}".replace(".", ","))
    methods = {
        "hybrid": "Гибридный прогноз",
        "joint": "Линеаризация",
        "additive": "Сумма сдвигов",
        "geometry": "Потеря информации",
        "coverage": "Сокращение охвата",
    }
    for index, (method, name) in enumerate(methods.items()):
        y = 160 + index * 65
        label(35, y + 7, name)
        for offset, (target, color) in enumerate([("focus", "#126f79"), ("control", "#bb531f")]):
            value = scores[method, target]
            length = (value - 0.5) * 1500
            top = y - 18 + offset * 23
            chart.append(
                f'<rect x="{280 + min(0, length)}" y="{top}" width="{abs(length)}" height="17" fill="{color}"/>'
            )
            label(round(290 + length), top + 15, f"{value:.3f}".replace(".", ","), 16)
            if index == 0:
                x = 280 + offset * 340
                chart.append(f'<rect x="{x}" y="102" width="16" height="16" fill="{color}"/>')
                label(
                    x + 23,
                    116,
                    f"Сдвиг фокуса свыше {settings.shift_pct} %"
                    if not offset
                    else "Рост RMS > 0,25 пикс. или сбой",
                )
    chart.append("</g></svg>")
    output = Path(__file__).parent / "assets"
    output.mkdir(exist_ok=True)
    (output / "robustness.svg").write_text("\n".join(chart), encoding="utf-8")


if __name__ == "__main__":
    main()
