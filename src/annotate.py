import cv2

from config import load_settings
from domain.models import Group
from infrastructure.agreement import compare_corners
from infrastructure.annotation import AnnotationInput, annotate
from infrastructure.dataset import rows


def main() -> None:
    """Размечает JPEG отдельно от калибровки и исходных таблиц."""
    settings = load_settings()
    cv2.setNumThreads(settings.threads)
    root = settings.assets

    manifest = rows(root / "S24_manifest.csv")
    known = {root / record["path"] for record in manifest}
    images = sorted(
        path
        for group in Group
        for path in (root / group.value).glob("*")
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg"} and path not in known
    )

    files: list[AnnotationInput]
    series: dict[int, str] | None = None
    if images:
        output_dir = settings.results / "annotations" / "incoming"
        start = 1 + max(int(record["id"]) for record in manifest)
        files = [
            (frame_id, path, settings.expected_boards)
            for frame_id, path in enumerate(images, start)
        ]
    else:
        print("Нет новых JPEG. Проверка снимков из манифеста.")
        series = {int(record["id"]): record["series"] for record in manifest}
        output_dir = settings.results / "annotations" / "check"
        files = [
            (int(record["id"]), root / record["path"], int(record["detected_boards"]))
            for record in manifest
        ]

    records = annotate(root, files, output_dir, series=series)

    if not images:
        compare_corners(root / "corners.csv", output_dir)

    errors = sum(record["status"] != "ok" for record in records)
    print(f"Кадров: {len(records)}, с предупреждениями: {errors}. Результаты: {output_dir}")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
