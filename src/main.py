import sys
from pathlib import Path


def main() -> None:
    # При запуске через -m Python добавляет в путь поиска корень проекта вместо src.
    if __package__ == "src":
        sys.path.insert(0, str(Path(__file__).resolve().parent))

    from config import load_settings
    from pipeline import run_study

    try:
        settings = load_settings()
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Ошибка конфигурации: {exc}") from exc
    run_study(settings)
    print(f"Результаты сохранены в {settings.results}")


if __name__ == "__main__":
    main()
