from pathlib import Path

import pytest

from minirt.errors import RtError, SceneFormatError
from minirt.parser import parse_scene, parse_scene_text

BAD = Path(__file__).resolve().parents[1] / "scenes" / "bad"
CASES: dict[str, tuple[int, str]] = {
    "duplicate_a": (4, "повторный элемент A"),
    "duplicate_c": (4, "повторный элемент C"),
    "brightness": (1, "яркость фонового света должна быть"),
    "light": (4, "яркость источника"),
    "color": (4, "три целых"),
    "fraction": (4, "три целых"),
    "zero": (4, "нулевой вектор"),
    "axis": (4, "компоненты направления"),
    "fov": (2, "угол обзора"),
    "diameter": (4, "диаметр"),
    "height": (4, "высота"),
    "vector": (4, "три координаты"),
    "number": (4, "конечное число"),
    "unknown": (4, "неизвестный элемент"),
    "count": (4, "ожидается 3 полей, получено 2"),
    "missing_a": (3, "отсутствует элемент A"),
    "missing_c": (3, "отсутствует элемент C"),
    "missing_l": (3, "отсутствует элемент L"),
}


@pytest.mark.parametrize("file", sorted(BAD.glob("*.rt")), ids=lambda path: path.stem)
def test_bad_scene(file: Path) -> None:
    line, message = CASES[file.stem]
    with pytest.raises(SceneFormatError) as err:
        parse_scene(file)
    assert isinstance(err.value, RtError)
    assert str(err.value).startswith(f"строка {line}: ")
    assert message in str(err.value)


def test_all_bad_files_present() -> None:
    assert set(CASES) == {p.stem for p in BAD.glob("*.rt")}


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        parse_scene(tmp_path / "absent.rt")


def test_extension() -> None:
    with pytest.raises(SceneFormatError, match="расширением"):
        parse_scene("scene.txt")


@pytest.mark.parametrize("token", ["inf", "-nan", "1e9999", "1_000", "a", "-"])
def test_invalid_number(token: str) -> None:
    with pytest.raises(SceneFormatError, match="строка 2: ожидается конечное число"):
        parse_scene_text(f"# comment\nA {token} 1,2,3")


def test_encoding(tmp_path: Path) -> None:
    p = tmp_path / "test.rt"
    p.write_bytes(b"#\n\xff")
    with pytest.raises(SceneFormatError, match="строка 2: ожидается текст UTF-8"):
        parse_scene(p)
