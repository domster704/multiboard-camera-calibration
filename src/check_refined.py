from collections import defaultdict
from collections.abc import Iterable

import numpy as np

from application.stability import Record, paired_interval, ranking
from config import load_settings
from infrastructure.dataset import rows
from infrastructure.report import table
from stability import PROTOCOLS, indexed
from transfer import rank_scores, run

type Pair = tuple[Record, Record]
METHODS = ["priority", "geometry", "refined"]
TARGETS = ["control_" + name for name in (*PROTOCOLS, "all")]


def compare_pairs(
    pairs: Iterable[Pair], target: str, methods: list[str], seed: int
) -> list[Record]:
    """Сравнивает только пары с разными исходами. За равные баллы даёт пол-очка."""
    scores = defaultdict(list)
    for before, after in pairs:
        if before[target] == after[target]:
            continue
        bad, good = (before, after) if before[target] else (after, before)
        values = []
        for method in methods:
            risk, safe = float(bad[method]), float(good[method])
            values.append(0.5 if risk == safe else float(risk > safe))
        scores[before["id"]].append(values)
    if not scores:
        return []
    per_frame = np.array([np.mean(block, axis=0) for block in scores.values()])
    all_pairs = np.concatenate(list(scores.values()))
    return [
        dict(
            target=target,
            method=method,
            frames=len(scores),
            pairs=len(all_pairs),
            correct=int(sum(all_pairs[:, index] == 1)),
            ties=int(sum(all_pairs[:, index] == 0.5)),
            pair_mean=all_pairs[:, index].mean(),
            frame_mean=per_frame[:, index].mean(),
            baseline=methods[0],
            **paired_interval((per_frame[:, index] - per_frame[:, 0]).tolist(), seed),
        )
        for index, method in enumerate(methods)
    ]


def neighbors(groups: dict[tuple[int, int], list[Record]]) -> Iterable[Pair]:
    """Находит все однократные замены с сохранением класса наклонов."""
    for group in groups.values():
        previous = {}
        for record in group:
            removed = frozenset(map(int, record["removed"].split()))
            for outgoing in removed:
                core = removed - {outgoing}
                for other in previous.get((record["regime"], core), []):
                    yield other, record
                previous.setdefault((record["regime"], core), []).append(record)


def evaluate() -> None:
    """Сверяет независимые от контрольных исходов баллы с таблицами перебора."""
    settings = load_settings()
    old = settings.results / "stability"
    folder = settings.results / "refined"
    events = indexed(old / "events.csv")
    scores = indexed(folder / "transfer.csv")
    if set(events) != {key for key in scores if len(key[1].split()) >= 2}:
        raise ValueError("Разные наборы потерь")
    for split in (0, 1):
        for key, row in indexed(folder / f"reference_{split}.csv").items():
            scores[key][f"split_{split}"] = row["refined"]
    groups = defaultdict(list)
    records = {}
    for key, event in events.items():
        score = scores[key]
        if any(
            float(score[name]) != float(event[name]) for name in ("priority", "angle", "anchor_det")
        ):
            raise ValueError(f"Исходный прогноз изменился для {key}")
        record: Record = {**event, **score}
        for target in TARGETS:
            record[target] = event[target] == "True"
        records[key] = record
        groups[key[0], len(key[1].split())].append(record)
    sample = defaultdict(list)
    for key, row in indexed(folder / "shortlist.csv").items():
        sample[key[0], len(key[1].split())].append({**records[key], **row})

    pairs = []
    for row in rows(old / "swaps.csv"):
        if float(row["difference"]) <= 0.01:
            frame = int(row["id"])
            pairs.append((records[frame, row["removed"]], records[frame, row["replacement"]]))
    # В списке из двух кандидатов несогласие двух рангов означает ничью.
    direct = []
    for left, right in pairs:
        candidates = [left.copy(), right.copy()]
        rank_scores(candidates, settings.angle_deg, refined=True)
        direct.append(tuple(candidates))
    series = {row["id"]: row["series"] for row in rows(settings.assets / "S24_manifest.csv")}
    extra = ["center_bias", "center_variance", "split_0", "split_1"]
    metrics = []
    tests = []
    for target in TARGETS:
        methods = METHODS + extra if target == "control_auto" else METHODS
        for pool, data in (("full", groups), ("sample", sample)):
            names = methods if pool == "full" else METHODS
            metrics.extend(
                dict(pool=pool, **item) for item in ranking(data, target, names, settings.seed)
            )
        tests.extend(
            dict(pool="matched", **item)
            for item in compare_pairs(pairs, target, methods, settings.seed)
        )
    for label, subset in [
        ("two_only", direct),
        (
            "without_two_walls",
            [(left, right) for left, right in pairs if series[left["id"]] != "F4_two_walls"],
        ),
        ("before_worse", [(left, right) for left, right in pairs if left["control_auto"]]),
        ("after_worse", [(left, right) for left, right in pairs if right["control_auto"]]),
        ("same_regime", neighbors(groups)),
        (
            "both_valid",
            [
                (left, right)
                for left, right in pairs
                if np.isfinite([float(left["rms_auto"]), float(right["rms_auto"])]).all()
            ],
        ),
    ]:
        tests.extend(
            dict(pool=label, **item)
            for item in compare_pairs(
                subset,
                "control_auto",
                METHODS + ["center_bias"] if label == "two_only" else METHODS,
                settings.seed,
            )
        )
    table(folder / "ranking.csv", metrics)
    table(folder / "pairs.csv", tests)
    table(
        folder / "matched.csv",
        [
            {
                f"{name}_{side}": case[name]
                for side, case in (("before", left), ("after", right))
                for name in ("id", "removed", "control_auto", "rms_auto", *METHODS)
            }
            for left, right in pairs
        ],
    )


def main() -> None:
    """Воспроизводит прогнозы по полной опоре и двум её половинам."""
    run(refined=True)
    run(exhaustive=True, refined=True)
    for split in (0, 1):
        run(exhaustive=True, refined=True, split=split)
    evaluate()


if __name__ == "__main__":
    main()
