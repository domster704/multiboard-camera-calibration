from dataclasses import dataclass

import numpy as np

from domain.influence import Array, Subset


def test_jacobian(pose: Array, intrinsics: Array, training: np.ndarray) -> Array:
    """Учитывает подстройку позы по одной половине углов при проверке другой."""
    adjustment = np.linalg.lstsq(pose[training], intrinsics[training], rcond=None)[0]
    return intrinsics[~training] - pose[~training] @ adjustment


@dataclass(frozen=True)
class Transfer:
    information: Array
    gradients: Array
    metric: Array
    noise_variance: float
    normals: Array

    def fixed_center(self) -> "Transfer":
        """Оставляет в локальной модели только fx, fy, k1 и k2.

        Главная точка сохраняет координаты, полученные по опорным снимкам.
        Исключаем столбцы до обращения матрицы информации.
        """
        active = [0, 1, 4, 5]
        return Transfer(
            self.information[:, active, :][:, :, active],
            self.gradients[:, active],
            self.metric[np.ix_(active, active)],
            self.noise_variance,
            self.normals,
        )

    def angle(self, removed: Subset) -> float:
        """Вычисляет максимальный острый угол между оставшимися плоскостями."""
        normals = np.delete(self.normals, np.asarray(removed, dtype=int) - 1, axis=0)
        return float(np.degrees(np.arccos(np.clip(abs(normals @ normals.T).min(), 0, 1))))

    def scores(self, removed: Subset) -> dict[str, float]:
        """Оценивает перенос на опорные позы после потери указанных досок.

        Args:
            removed: Номера удалённых досок в пределах кадра, начиная с 1.

        Returns:
            Баллы в пределах одного снимка. Чем выше балл, тем опаснее потеря.
        """
        count = len(self.information)
        if (
            count - len(removed) < 3
            or len(set(removed)) != len(removed)
            or any(i < 1 or i > count for i in removed)
        ):
            raise ValueError("Недопустимый набор досок")

        keep = np.ones(count, dtype=bool)
        keep[np.asarray(removed, dtype=int) - 1] = False
        remaining = self.information[keep].sum(axis=0)
        values, vectors = np.linalg.eigh(remaining)
        # Относительный порог совпадает с диагностикой исходной модели.
        if values[-1] <= 0 or values[0] <= 1e-12 * values[-1]:
            return dict.fromkeys(
                ("anchor_det", "variance", "bias", "transfer", "focal_step"), float("inf")
            )

        inverse = (vectors / values) @ vectors.T
        step = -inverse @ self.gradients[keep].sum(axis=0)
        variance = self.noise_variance * float(np.trace(self.metric @ inverse))
        bias = float(step @ self.metric @ step)

        return dict(
            anchor_det=-float(np.log(values).sum()),
            variance=variance,
            bias=bias,
            transfer=variance + bias,
            focal_step=100 * float(np.max(np.abs(step[:2]))),
        )
