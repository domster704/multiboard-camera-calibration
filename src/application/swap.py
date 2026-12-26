import cv2
import numpy as np

from domain.influence import Subset
from domain.models import SIZE, Frame
from infrastructure.dataset import CsvRow

type Key = tuple[int, Subset]


def coverage(frame: Frame, removed: Subset) -> float:
    """Измеряет охват по всем оставшимся внутренним углам."""
    points = np.array(
        [grid for index, grid in enumerate(frame.boards, 1) if index not in removed], np.float32
    )
    return cv2.contourArea(cv2.convexHull(points.reshape(-1, 2))) / (SIZE[0] * SIZE[1])


def select_swaps(frames: dict[int, Frame], scores: list[CsvRow], threshold: int) -> list[dict]:
    """Возвращает одну наклонную доску, исключая одну из параллельных.

    Для каждого случая потери разнообразия поз выбирает единственный обмен с
    минимальной разницей охвата. Исходы калибровки при выборе не используются.
    """
    angles: dict[Key, float] = {}
    for row in scores:
        removed = tuple(map(int, row["removed"].split()))
        if len(removed) >= 2 and float(row["full_angle"]) >= threshold:
            angles[int(row["id"]), removed] = float(row["angle"])

    records = []
    for (frame_id, removed), angle in angles.items():
        if angle >= threshold:
            continue
        frame = frames[frame_id]
        before = coverage(frame, removed)
        candidates = []
        for restored in removed:
            for index in range(1, len(frame.boards) + 1):
                if index in removed:
                    continue
                replacement = tuple(sorted((set(removed) - {restored}) | {index}))
                if angles[frame_id, replacement] < threshold:
                    continue
                after = coverage(frame, replacement)
                candidates.append((abs(after - before), replacement, after))
        if candidates:
            difference, replacement, after = min(candidates)
            # Контрольный обмен сохраняет то же ядро, но возвращает параллельную доску.
            outgoing = (set(replacement) - set(removed)).pop()
            controls = []
            for restored in removed:
                candidate = tuple(sorted((set(removed) - {restored}) | {outgoing}))
                if angles[frame_id, candidate] < threshold:
                    area = coverage(frame, candidate)
                    controls.append((abs(area - after), candidate))
            gap, control = min(controls) if controls else (None, ())
            records.append(
                dict(
                    id=frame_id,
                    k=len(removed),
                    removed=" ".join(map(str, removed)),
                    replacement=" ".join(map(str, replacement)),
                    control=" ".join(map(str, control)),
                    control_difference=gap,
                    coverage_before=before,
                    coverage_after=after,
                    difference=difference,
                    angle_before=angle,
                    angle_after=angles[frame_id, replacement],
                )
            )
    return records
