import os
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

from config import load_settings
from infrastructure.annotation import AnnotationInput, annotate
from infrastructure.dataset import load, rows
from infrastructure.report import table


def prepare(root: Path, output_dir: Path) -> None:
    """Обновляет разметку кадров 81–117, сохраняя исходные идентификаторы.

    Args:
        root: Каталог датасета с исходными JPEG.
        output_dir: Каталог разметки для выбранных кадров.

    Raises:
        ValueError: При расхождении состава серий или числа досок.
    """
    manifest = rows(root / "S24_manifest.csv")
    session_records = [record for record in manifest if 81 <= int(record["id"]) <= 117]
    session_ids = {int(record["id"]) for record in session_records}

    if session_ids != set(range(81, 118)) or len(session_records) != len(session_ids):
        raise ValueError("Нарушена нумерация кадров 81–117")

    files: list[AnnotationInput] = [
        (int(record["id"]), root / record["path"], int(record["detected_boards"]))
        for record in session_records
    ]
    series: dict[int, str] = {int(record["id"]): record["series"] for record in session_records}

    for record in manifest:
        if sha256((root / record["path"]).read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError(f"Изменён снимок {record['path']}")

    annotations = annotate(root, files, output_dir, series=series)
    if any(record["status"] != "ok" for record in annotations):
        raise ValueError("Требуется проверка новых сеток. Исходные таблицы сохранены.")

    for record, result in zip(session_records, annotations, strict=True):
        record["upper_centers"] = str(result["upper_centers"])
        record["dropout_cases"] = str(result["dropout_cases"])

    with TemporaryDirectory(dir=root) as temporary_dir:
        stage = Path(temporary_dir)
        table(stage / "S24_manifest.csv", manifest)
        for name in ("corners.csv", "dropout.csv"):
            unchanged_records = [
                record for record in rows(root / name) if int(record["id"]) not in session_ids
            ]
            table(stage / name, unchanged_records + rows(output_dir / name))

        load(root, tables=stage)

        for name in ("corners.csv", "dropout.csv", "S24_manifest.csv"):
            os.replace(stage / name, root / name)


if __name__ == "__main__":
    settings = load_settings()
    cv2.setNumThreads(settings.threads)
    prepare(settings.assets, settings.results / "annotations" / "session_81_117")
