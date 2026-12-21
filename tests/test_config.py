from pathlib import Path

import pytest

from config import load_settings


@pytest.fixture
def env_file(tmp_path: Path) -> Path:
    """Создаёт настройки со стандартными параметрами."""
    (tmp_path / "assets").mkdir()
    path = tmp_path / ".env"
    path.write_text(
        "ASSETS_DIR=assets\nRESULTS_DIR=results\nAUDIT=false\nOPENCV_THREADS=2\nEXPECTED_BOARDS=10\n",
        encoding="utf-8",
    )
    return path


def test_settings(env_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Проверяет привязку путей к файлу и приоритет его значений."""
    monkeypatch.setenv("AUDIT", "true")
    settings = load_settings(env_file)
    assert settings.assets == env_file.parent / "assets"
    assert settings.results == env_file.parent / "results"
    assert not settings.audit
    assert settings.threads == 2


@pytest.mark.parametrize(
    ("old", "new"), [("false", "no"), ("=2", "=0"), ("results", "assets/output"), ("results", "")]
)
def test_invalid_settings(env_file: Path, old: str, new: str) -> None:
    """Отклоняет ошибочные параметры до чтения фотографий."""
    env_file.write_text(env_file.read_text(encoding="utf-8").replace(old, new), encoding="utf-8")
    with pytest.raises(ValueError):
        load_settings(env_file)
