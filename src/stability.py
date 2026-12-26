import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np

from application.stability import (
    Cases,
    Key,
    Record,
    discrepancy,
    outcomes,
    paired_interval,
    ranking,
    summarize_pairs,
)
from config import load_settings
from infrastructure.dataset import CsvRow, rows
from infrastructure.report import table

PROTOCOLS = ("auto", "fixed_start", "sb", "sb_fixed_start")


def indexed(path: Path) -> Cases:
    """Выявляет повтор строк по номеру кадра и набору потерь."""
    records = rows(path)
    lookup = {(int(row["id"]), row["removed"]): row for row in records}
    if len(lookup) != len(records):
        raise ValueError(f"Повтор сочетания в {path}")
    return lookup


def flags(data: dict[str, Cases], key: Key, threshold: int) -> Record:
    """Различает эффекты координат, старта оптимизатора и воспроизводимые события."""
    fields: Record = {}
    for protocol, cases in data.items():
        events = outcomes(cases[key], cases[key[0], ""], threshold)
        for label, event in events.items():
            fields[f"{label}_{protocol}"] = event
    for label in ("focus", "control"):
        auto, initial, sb, both = [fields[f"{label}_{mode}"] for mode in PROTOCOLS]
        fields[label + "_all"] = auto and initial and sb and both
        fields[label + "_any"] = auto or initial or sb or both
        fields[label + "_start_flip"] = auto != initial
        fields[label + "_corner_flip"] = auto != sb
    return fields


def ambiguity(first: CsvRow, second: CsvRow, threshold: int) -> Record:
    """Проверяет, совместимы ли близкие ошибки подгонки с разными параметрами."""
    gap = discrepancy(first, second)
    if not np.isfinite(gap):
        return dict(divergent=np.nan, hidden=np.nan, strict=np.nan)
    residual = abs(float(first["train_rms_px"]) - float(second["train_rms_px"]))
    return dict(
        divergent=gap > threshold,
        hidden=gap > threshold and residual < 0.01,
        strict=gap > threshold and residual < 0.001,
    )


def swap_report(folder: Path, records: dict[Key, Record], seed: int) -> None:
    """Сравнивает потерю последнего наклона с ближайшей заменой одной доски."""
    pairs = []
    controls = {}
    for pair in rows(folder / "swaps.csv"):
        before = records[int(pair["id"]), pair["removed"]]
        after = records[int(pair["id"]), pair["replacement"]]
        fields = [
            name
            for name in before
            if name.startswith(("focus_", "control_", "hidden_", "divergent_", "strict_", "rms_"))
        ]
        pair_data: Record = dict(pair)
        for name in fields:
            pair_data[name + "_before"] = before[name]
            pair_data[name + "_after"] = after[name]
        pairs.append(pair_data)
        if pair["control"]:
            other = records[int(pair["id"]), pair["control"]]
            controls[pair["id"], pair["control"], pair["replacement"]] = {
                **pair_data,
                **{name + "_before": other[name] for name in fields},
            }

    if not pairs:
        raise ValueError("Нет сопоставимых обменов при этом угле")
    table(folder / "paired.csv", pairs)
    continuous = []
    for protocol in PROTOCOLS:
        changes = defaultdict(list)
        for item in pairs:
            if float(item["difference"]) > 0.01:
                continue
            delta = item[f"rms_{protocol}_after"] - item[f"rms_{protocol}_before"]
            if np.isfinite(delta):
                changes[item["id"]].append(delta)
        if changes:
            medians = [float(np.median(values)) for values in changes.values()]
            continuous.append(
                dict(
                    protocol=protocol,
                    frames=len(changes),
                    valid_pairs=sum(map(len, changes.values())),
                    improved_frames=sum(value < 0 for value in medians),
                    **paired_interval(medians, seed),
                )
            )
    table(folder / "paired_rms.csv", continuous)
    summary = []
    for tolerance in (1.0, 0.01, 0.005):
        selected = [row for row in pairs if float(row["difference"]) <= tolerance]
        summary.extend(
            dict(tolerance=tolerance, **result)
            for result in summarize_pairs(selected, fields, seed)
        )
    table(folder / "paired_summary.csv", summary)
    summary = []
    for tolerance in (1.0, 0.01, 0.005):
        selected = [
            row for row in controls.values() if float(row["control_difference"]) <= tolerance
        ]
        summary.extend(
            dict(tolerance=tolerance, **result)
            for result in summarize_pairs(selected, fields, seed)
        )
    table(folder / "same_core.csv", summary)


def main() -> None:
    """Сверяет четыре эксперимента на идентичных подмножествах и оценивает прогнозы."""
    settings = load_settings()
    old = settings.results / "robustness"
    folder = settings.results / "stability"
    metadata = json.loads((folder / "inputs.json").read_text(encoding="utf-8-sig"))
    for source in [
        old / "observations.csv",
        settings.results / "audit" / "corners_sb.csv",
        *sorted(settings.assets.glob("*.csv")),
    ]:
        if sha256(source.read_bytes()).hexdigest() != metadata["hashes"][source.name]:
            raise ValueError(f"Изменён входной файл {source}")
    data = {"auto": indexed(old / "observations.csv")}
    for label in PROTOCOLS[1:]:
        data[label] = indexed(folder / f"{label}.csv")
    prediction = indexed(folder / "transfer.csv")
    if any(cases.keys() != prediction.keys() for cases in data.values()):
        raise ValueError("Сочетания досок не совпадают")

    original = indexed(old / "comparisons.csv")
    longer = {
        (int(row["id"]), row["removed"], row["start"]): row
        for row in rows(folder / "iterations200.csv")
    }
    records: dict[Key, Record] = {}
    groups: dict[tuple[int, int], list[Record]] = defaultdict(list)
    for key, score in prediction.items():
        frame_id, removed = key
        lost = len(removed.split())
        if lost < 2:
            continue
        row: Record = dict(score)
        row.update(flags(data, key, settings.shift_pct))
        for mode, cases in data.items():
            row["rms_" + mode] = (
                float(cases[key]["rms"]) if cases[key]["status"] == "ok" else np.nan
            )
        row.update(
            {name: original[key][name] for name in ("hybrid", "geometry", "joint", "additive")}
        )
        row["regime"] = (
            "parallel"
            if float(score["full_angle"]) < settings.angle_deg
            else ("collapse" if float(score["angle"]) < settings.angle_deg else "diverse")
        )
        for mode, first, second in [
            ("30", data["auto"][key], data["fixed_start"][key]),
            ("sb", data["sb"][key], data["sb_fixed_start"][key]),
        ]:
            for label, event in ambiguity(first, second, settings.shift_pct).items():
                row[f"{label}_{mode}"] = event
        if (*key, "auto") in longer:
            for label, event in ambiguity(
                longer[*key, "auto"], longer[*key, "fixed_start"], settings.shift_pct
            ).items():
                row[f"{label}_200"] = event
        records[key] = row
        groups[frame_id, lost].append(row)

    table(folder / "events.csv", list(records.values()))
    swap_report(folder, records, settings.seed)
    stats = []
    for regime in ("all", "parallel", "collapse", "diverse"):
        subset = [row for row in records.values() if regime == "all" or row["regime"] == regime]
        if subset:
            stats.append(
                dict(
                    regime=regime,
                    frames=len({row["id"] for row in subset}),
                    cases=len(subset),
                    **{
                        field: sum(bool(row[field]) for row in subset if np.isfinite(row[field]))
                        for field in subset[0]
                        if field.startswith(
                            ("focus_", "control_", "hidden_30", "strict_30", "divergent_30")
                        )
                    },
                )
            )
    table(folder / "regimes.csv", stats)

    methods = ["geometry", "hybrid", "anchor_det", "variance", "bias", "transfer", "priority"]
    results = []
    shortlist = indexed(folder / "shortlist.csv")
    sampled = defaultdict(list)
    for key, values in shortlist.items():
        sampled[key[0], len(key[1].split())].append(
            {**records[key], "priority": values["priority"]}
        )
    for name, pool in (("full", groups), ("sample", sampled)):
        for target in ["control_" + mode for mode in (*PROTOCOLS, "all", "any")] + [
            "focus_auto",
            "focus_all",
        ]:
            results.extend(
                dict(pool=name, **metric)
                for metric in ranking(pool, target, methods, settings.seed)
            )
    table(folder / "ranking.csv", results)


if __name__ == "__main__":
    main()
