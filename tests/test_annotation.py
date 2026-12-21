from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from domain.models import Group
from infrastructure.annotation import annotate
from infrastructure.dataset import rows
from infrastructure.detection import detect


def test_two_boards() -> None:
    """Находит две доски на изображении с известными углами."""
    image = np.full((640, 1250), 240, np.uint8)
    pattern = ((np.indices((8, 8)).sum(axis=0) % 2) * 210 + 30).astype(np.uint8)

    for x in (100, 700):
        image[120:520, x : x + 400] = np.repeat(np.repeat(pattern, 50, axis=0), 50, axis=1)

    found = detect(image)
    assert len(found) == 2

    for board, x in zip(found, (100, 700), strict=True):
        assert len(board) == 49
        for column in range(1, 8):
            for row in range(1, 8):
                expected_point = (x + 50 * column - 0.5, 120 + 50 * row - 0.5)
                assert np.linalg.norm(np.array(board) - expected_point, axis=1).min() < 0.5


def test_only_dropout_group_generates_cases(tmp_path: Path) -> None:
    """Исключает кадры с перекрытиями из плана даже при четырёх найденных досках."""
    files = []
    for frame_id, group in enumerate((Group.DROPOUT, Group.OCCLUSION), start=1):
        photo = tmp_path / group / "frame.jpg"
        photo.parent.mkdir()
        photo.write_bytes(group.encode())
        files.append((frame_id, photo, 4))

    output_dir = tmp_path / "run"
    boards = [((0.0, 0.0),) * 49] * 4
    with patch("infrastructure.annotation.process_image", return_value=(boards, "ok", "")):
        records = annotate(tmp_path, files, output_dir)

    assert [record["dropout_cases"] for record in records] == [4, 0]
    cases = rows(output_dir / "dropout.csv")
    assert [case["id"] for case in cases] == ["1"] * 4
    assert [case["omitted_local_board"] for case in cases] == ["1", "2", "3", "4"]


def test_missing_boards(tmp_path: Path) -> None:
    """Сохраняет диагностическую строку, когда кадр пуст или испорчен."""
    source = tmp_path / "my_raw" / "F1_floor"
    source.mkdir(parents=True)
    file = source / "тест.jpg"
    file.write_bytes(cv2.imencode(".jpg", np.full((3000, 4000), 255, np.uint8))[1].tobytes())

    broken = source / "empty.jpg"
    broken.write_bytes(b"")

    output_dir = tmp_path / "run"
    records = annotate(tmp_path, [(81, file, 10), (82, broken, 10)], output_dir)

    assert [record["status"] for record in records] == ["count_mismatch", "unreadable"]
    assert records[0]["series"] == "F1_floor"
    assert (output_dir / records[0]["preview"]).is_file()
    assert rows(output_dir / "corners.csv") == rows(output_dir / "dropout.csv") == []
