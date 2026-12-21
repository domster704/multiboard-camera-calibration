from collections.abc import Iterator
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

type PixelPoint = tuple[float, float]
type Grid = tuple[PixelPoint, ...]
SIZE = (4000, 3000)
SIDE = 7


class Group(StrEnum):
    REFERENCE = "A_reference"
    HOLDOUT = "B_holdout"
    DROPOUT = "C_dropout"
    SPARSE = "D_sparse"
    OCCLUSION = "E_occlusion"


@dataclass(frozen=True)
class Frame:
    id: int
    group: Group
    path: Path
    boards: tuple[Grid, ...]
    omitted: tuple[int, ...] = ()

    def cases(self) -> Iterator[tuple[int, tuple[Grid, ...]]]:
        """Возвращает полный кадр (0) и исключения по плану."""
        yield 0, self.boards
        for board_number in self.omitted:
            yield board_number, self.boards[: board_number - 1] + self.boards[board_number:]


@dataclass(frozen=True)
class Camera:
    fx: float
    fy: float
    cx: float
    cy: float
    k1: float
    k2: float
    train_rms_px: float

    def radial_min_slope(self) -> float:
        """Находит минимум производной r' на радиусах идеального кадра."""
        max_radius_squared = max(
            ((x - self.cx) / self.fx) ** 2 + ((y - self.cy) / self.fy) ** 2
            for x in (0, SIZE[0] - 1)
            for y in (0, SIZE[1] - 1)
        )
        # Производная радиального отображения квадратична по radius_squared = r².
        candidates = [0.0, max_radius_squared]
        if self.k2 > 0:
            stationary_point = -3 * self.k1 / (10 * self.k2)
            if 0 < stationary_point < max_radius_squared:
                candidates.append(stationary_point)

        return min(
            1 + 3 * self.k1 * radius_squared + 5 * self.k2 * radius_squared * radius_squared
            for radius_squared in candidates
        )

    def change(self, other: "Camera") -> dict[str, float]:
        """Вычисляет отклонение от заданной калибровки.

        Args:
            other: Опорная модель или модель до исключения доски.

        Returns:
            Изменения фокусных расстояний, главной точки и дисторсии.
        """
        horizontal_change = 100 * (self.fx / other.fx - 1)
        vertical_change = 100 * (self.fy / other.fy - 1)

        return dict(
            fx_pct=horizontal_change,
            fy_pct=vertical_change,
            f_max_pct=max(abs(horizontal_change), abs(vertical_change)),
            cx_px=self.cx - other.cx,
            cy_px=self.cy - other.cy,
            k1=self.k1 - other.k1,
            k2=self.k2 - other.k2,
        )
