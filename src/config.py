from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True, slots=True)
class Settings:
    """Настройки одного запуска эксперимента."""

    assets: Path
    results: Path
    audit: bool
    threads: int
    expected_boards: int
    workers: int = 12
    angle_deg: int = 30
    shift_pct: int = 5
    budget: int = 32
    seed: int = 20261226


def load_settings(path: Path = ROOT / ".env") -> Settings:
    """Читает параметры из файла без изменения окружения процесса.

    Args:
        path: Путь к файлу настроек проекта.

    Returns:
        Проверенные настройки с абсолютными путями.

    Raises:
        FileNotFoundError: Если файл или каталог данных отсутствует.
        ValueError: Если параметры не заданы или несовместимы.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Создайте {path} по образцу .env.example")

    values = dotenv_values(path, encoding="utf-8-sig", interpolate=False)

    def required(name: str) -> str:
        value = values.get(name)
        if not value or not value.strip():
            raise ValueError(f"В {path} не задан {name}")
        return value.strip()

    def positive_integer(name: str) -> int:
        value = required(name)
        if not value.isdecimal() or int(value) < 1:
            raise ValueError(f"{name} должен быть положительным целым числом")
        return int(value)

    assets = (path.parent / required("ASSETS_DIR")).resolve()
    results = (path.parent / required("RESULTS_DIR")).resolve()

    if not assets.is_dir():
        raise FileNotFoundError(f"Каталог данных отсутствует: {assets}")
    if results.is_relative_to(assets) or assets.is_relative_to(results):
        raise ValueError("Каталоги данных и результатов не должны пересекаться")

    audit_flag = required("AUDIT").lower()
    if audit_flag not in {"true", "false"}:
        raise ValueError("AUDIT принимает true или false")

    angle = positive_integer("ANGLE_DEG") if "ANGLE_DEG" in values else 30
    if angle > 90:
        raise ValueError("ANGLE_DEG не должен превышать 90 градусов")

    return Settings(
        assets=assets,
        results=results,
        audit=audit_flag == "true",
        threads=positive_integer("OPENCV_THREADS"),
        expected_boards=positive_integer("EXPECTED_BOARDS"),
        seed=positive_integer("SEED") if "SEED" in values else 20261226,
        budget=positive_integer("BUDGET") if "BUDGET" in values else 32,
        shift_pct=positive_integer("SHIFT_PCT") if "SHIFT_PCT" in values else 5,
        angle_deg=angle,
        workers=positive_integer("WORKERS") if "WORKERS" in values else 12,
    )
