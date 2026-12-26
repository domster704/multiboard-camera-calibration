from dataclasses import dataclass
from math import comb
from random import Random

import numpy as np
from numpy.typing import NDArray

type Array = NDArray[np.float64]
type Subset = tuple[int, ...]


def sample_subsets(count: int, lost: int, budget: int, seed: int) -> list[Subset]:
    """Выбирает сочетания по рангам без построения полного списка. Номера с единицы."""
    if not 1 <= lost <= count - 3 or budget < 1:
        raise ValueError("Нужны положительный бюджет и минимум три оставшиеся доски")

    total = comb(count, lost)
    ranks = Random(seed).sample(range(total), min(total, budget))
    result: list[Subset] = []
    for rank in ranks:
        selected: list[int] = []
        for number in range(1, count + 1):
            block = comb(count - number, lost - len(selected) - 1)
            if rank < block:
                selected.append(number)
                if len(selected) == lost:
                    break
            else:
                rank -= block
        result.append(tuple(selected))
    return result


def reduce_pose(pose: Array, intrinsics: Array, residual: Array) -> tuple[Array, Array]:
    """Исключает шесть параметров позы из локальной задачи методом наименьших квадратов."""
    block = np.column_stack((intrinsics, residual))
    reduced = block - pose @ np.linalg.lstsq(pose, block, rcond=None)[0]
    design = reduced[:, :-1]
    return design.T @ design, design.T @ reduced[:, -1]


@dataclass(frozen=True)
class Influence:
    information: Array
    gradient: Array
    angle: float

    def predict(self, removed: Subset) -> tuple[float, float]:
        """Оценивает сдвиг фокуса в процентах и потерю информации в логарифмах.

        Args:
            removed: Номера исключаемых досок, начиная с единицы.

        Returns:
            Максимальный по осям сдвиг и отрицательный логарифм определителя.
            При потере ранга обе оценки бесконечны.
        """
        count = len(self.information)
        if (
            len(set(removed)) != len(removed)
            or any(i < 1 or i > count for i in removed)
            or count - len(removed) < 3
        ):
            raise ValueError("Некорректное подмножество")
        keep = np.ones(count, dtype=bool)
        keep[np.asarray(removed, dtype=int) - 1] = False
        remaining = self.information[keep].sum(axis=0)
        eigenvalues = np.linalg.eigvalsh(remaining)
        if eigenvalues[0] <= 1e-12 * eigenvalues[-1]:
            return float("inf"), float("inf")
        # Невязка определена как проекция минус измерение.
        # Градиент полного решения вычитается для компенсации остатка оптимизации.
        step = np.linalg.solve(remaining, self.gradient[~keep].sum(axis=0))
        return 100 * float(np.abs(step[:2]).max()), -float(np.log(eigenvalues).sum())
