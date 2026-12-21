from collections.abc import Callable
from dataclasses import asdict, dataclass
from math import sqrt
from statistics import mean, median
from typing import NotRequired, TypedDict

from domain.models import Camera, Frame, Grid, Group

type Fit = Callable[[tuple[Grid, ...]], Camera]
type Validate = Callable[[Camera, Grid], float]

type ResultRow = dict[str, int | float | str]


class HoldoutScore(TypedDict):
    """Результат проверки на одном контрольном кадре."""

    id: int
    omitted: int
    holdout_id: int
    rms_px: NotRequired[float]
    error: NotRequired[str]


def metric(row: ResultRow, name: str) -> float:
    """Читает числовую метрику из строки с динамическими названиями столбцов."""
    value = row[name]
    if isinstance(value, str):
        raise TypeError(f"В столбце {name} ожидалось число")
    return value


@dataclass
class Study:
    reference: Camera
    cases: list[ResultRow]
    scores: list[HoldoutScore]
    frames: list[ResultRow]


def score(
    camera: Camera,
    holdout_frames: list[Frame],
    validate: Validate,
    frame_id: int,
    omitted_board: int,
    scores: list[HoldoutScore],
) -> dict[str, int | float]:
    """Считает общую ошибку только при успешной проверке на всех кадрах B."""
    holdout_errors: list[float] = []

    for frame in holdout_frames:
        row: HoldoutScore = dict(id=frame_id, omitted=omitted_board, holdout_id=frame.id)

        try:
            measurement = validate(camera, frame.boards[0])
            holdout_errors.append(measurement)
            row["rms_px"] = measurement
        except ArithmeticError as exc:
            row["error"] = str(exc)
        scores.append(row)

    result: dict[str, int | float] = {"holdout_failures": len(holdout_frames) - len(holdout_errors)}
    if len(holdout_errors) == len(holdout_frames):
        result["holdout_rms_px"] = sqrt(
            mean(measurement * measurement for measurement in holdout_errors)
        )

    return result


def summarize(rows: list[ResultRow]) -> ResultRow:
    """Находит худшее исключение отдельно для каждой метрики."""
    full_case, *cases = rows
    result: ResultRow = dict(
        id=full_case["id"],
        group=full_case["group"],
        boards=full_case["boards"],
        full_status=full_case["status"],
        cases=len(cases),
        failed_fits=sum(case["status"] == "fit_failed" for case in cases),
        failed_controls=sum(case["status"] == "control_failed" for case in cases),
    )

    for name in ("ref_f_max_pct", "holdout_rms_px"):
        if name in full_case:
            result["full_" + name] = full_case[name]

    if not cases:
        return result

    for name in ("delta_f_max_pct", "ref_f_max_pct", "holdout_rms_px"):
        if all(name in case for case in cases):
            worst = max(cases, key=lambda case: metric(case, name))
            result["worst_" + name] = worst[name]
            result["omitted_" + name] = worst["omitted"]
            result["median_" + name] = median(metric(case, name) for case in cases)

    if "worst_holdout_rms_px" in result and "holdout_rms_px" in full_case:
        result["worst_increase_px"] = metric(result, "worst_holdout_rms_px") - metric(
            full_case, "holdout_rms_px"
        )

    return result


def parameter_changes(camera: Camera, baseline: Camera, prefix: str) -> dict[str, float]:
    """Помечает отклонения от опорной модели или от полного набора досок."""
    return {prefix + name: change for name, change in camera.change(baseline).items()}


def evaluate_frame(
    frame: Frame, study: Study, holdout_frames: list[Frame], fit: Fit, validate: Validate
) -> list[ResultRow]:
    """Сравнивает каждое исключение с полной конфигурацией этого же снимка."""
    rows: list[ResultRow] = []
    full_camera: Camera | None = None

    for omitted_board, boards in frame.cases():
        row: ResultRow = dict(
            id=frame.id, group=frame.group, omitted=omitted_board, boards=len(boards), status="ok"
        )
        rows.append(row)

        try:
            camera = fit(boards)
        except ArithmeticError as exc:
            row.update(status="fit_failed", error=str(exc))
            continue

        if omitted_board == 0:
            full_camera = camera

        row.update(asdict(camera))
        row["radial_min_slope"] = camera.radial_min_slope()

        row.update(parameter_changes(camera, study.reference, "ref_"))
        if full_camera is not None and omitted_board:
            row.update(parameter_changes(camera, full_camera, "delta_"))

        row.update(score(camera, holdout_frames, validate, frame.id, omitted_board, study.scores))
        if row["holdout_failures"]:
            row["status"] = "control_failed"

    return rows


def run(frames: list[Frame], fit: Fit, validate: Validate) -> Study:
    """Выполняет опорную и покадровые калибровки.

    Args:
        frames: Проверенные данные всех серий.
        fit: Оценка внутренних параметров по набору плоскостей.
        validate: Оценка ошибки на отложенной сетке.

    Returns:
        Параметры, индивидуальные проверки и сводка по кадрам.
    """
    holdout_frames = [frame for frame in frames if frame.group == Group.HOLDOUT]
    reference_boards: tuple[Grid, ...] = tuple(
        frame.boards[0] for frame in frames if frame.group == Group.REFERENCE
    )
    reference = fit(reference_boards)
    study = Study(reference, [], [], [])

    baseline = score(reference, holdout_frames, validate, 0, 0, study.scores)
    study.cases.append(
        dict(
            id=0,
            group=Group.REFERENCE,
            omitted=0,
            boards=len(reference_boards),
            status="control_failed" if baseline["holdout_failures"] else "ok",
            radial_min_slope=reference.radial_min_slope(),
            **asdict(reference),
            **baseline,
        )
    )

    for frame in frames:
        if frame.group not in (Group.DROPOUT, Group.SPARSE):
            continue

        rows = evaluate_frame(frame, study, holdout_frames, fit, validate)
        study.cases.extend(rows)
        study.frames.append(summarize(rows))

    return study
