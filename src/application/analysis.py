from statistics import median

from application.experiment import ResultRow, Study, metric
from domain.models import Group

type MetricSummary = dict[str, int | float]
type GroupSummary = dict[str, int | MetricSummary]


def describe(rows: list[ResultRow], key: str) -> MetricSummary:
    """Сводит доступные измерения, явно указывая знаменатель."""
    values: list[float] = [metric(record, key) for record in rows if key in record]

    if not values:
        return {"n": 0}

    return dict(n=len(values), median=median(values), maximum=max(values))


def statistics(study: Study) -> dict[str, GroupSummary]:
    """Сравнивает серии и страты с одинаковым исходным числом мишеней."""
    result: dict[str, GroupSummary] = {}

    for group in (Group.DROPOUT, Group.SPARSE):
        frames = [record for record in study.frames if record["group"] == group]
        cases = [record for record in study.cases if record["group"] == group]

        for board_count in [None, *sorted({int(record["boards"]) for record in frames})]:
            sample = [
                record
                for record in frames
                if board_count is None or record["boards"] == board_count
            ]
            frame_ids: set[int] = {int(record["id"]) for record in sample}
            sample_cases = [record for record in cases if record["id"] in frame_ids]

            row: GroupSummary = dict(
                frames=len(sample),
                calibrations=len(sample_cases),
                fit_failed=sum(case["status"] == "fit_failed" for case in sample_cases),
                control_failed=sum(case["status"] == "control_failed" for case in sample_cases),
                radial_warnings=sum(
                    "radial_min_slope" in case and metric(case, "radial_min_slope") <= 0
                    for case in sample_cases
                ),
            )

            keys = ["full_ref_f_max_pct", "full_holdout_rms_px"]
            if group == Group.DROPOUT:
                keys += [
                    "worst_delta_f_max_pct",
                    "worst_ref_f_max_pct",
                    "worst_holdout_rms_px",
                    "worst_increase_px",
                ]

            row.update({key: describe(sample, key) for key in keys})
            result[f"{group}_{board_count or 'all'}"] = row

    return result
