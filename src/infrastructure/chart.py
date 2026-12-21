from math import ceil
from pathlib import Path

from application.experiment import ResultRow, metric
from domain.models import Group


def plot(path: Path, frames: list[ResultRow]) -> None:
    """Строит парный график типичного и худшего сдвига для каждого снимка."""
    rows = sorted(
        (
            frame
            for frame in frames
            if frame["group"] == Group.DROPOUT and "worst_delta_f_max_pct" in frame
        ),
        key=lambda frame: (int(frame["boards"]), int(frame["id"])),
    )

    if not rows:
        return

    axis_max = max(5, 5 * ceil(max(metric(frame, "worst_delta_f_max_pct") for frame in rows) / 5))
    width = max(760, 200 + 32 * len(rows))

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="540" viewBox="0 0 {width} 540">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="Arial,sans-serif" font-size="14" fill="#1e3348">',
        '<text x="35" y="38" font-size="22" font-weight="bold">Изменение фокусного расстояния при исключении одной доски</text>',
        '<text x="35" y="68">Максимум по осям x и y, % от полной конфигурации кадра</text>',
        '<text x="35" y="97" fill="#087f82">● Медиана по исключениям</text>',
        '<text x="280" y="97" fill="#b64a20">● Худшее исключение</text>',
    ]

    for index in range(6):
        y = 430 - 60 * index
        svg.append(
            f'<path d="M92 {y} H{width - 32}" stroke="#dbe3eb"/><text x="60" y="{y + 5}">{axis_max * index / 5:g}</text>'
        )

    svg.append('<text x="20" y="461">Кадр</text><text x="20" y="490">Досок</text>')

    for index, frame in enumerate(rows):
        x = 110 + 32 * index
        median_y = 430 - 300 * metric(frame, "median_delta_f_max_pct") / axis_max
        worst_y = 430 - 300 * metric(frame, "worst_delta_f_max_pct") / axis_max
        svg.append(f'<path d="M{x} {median_y} V{worst_y}" stroke="#73899c" stroke-width="2"/>')
        for y, color in ((median_y, "#087f82"), (worst_y, "#b64a20")):
            svg.append(f'<circle cx="{x}" cy="{y}" r="5" fill="{color}"/>')
        svg.append(
            f'<text x="{x}" y="461" text-anchor="middle">{frame["id"]}</text><text x="{x}" y="490" text-anchor="middle">{frame["boards"]}</text>'
        )

    path.write_text("\n".join([*svg, "</g></svg>"]), encoding="utf-8")
