from pathlib import Path

import pytest
from PIL import Image

from main import main

SCENES = Path(__file__).resolve().parents[1] / "scenes"


def test_png(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "кадр.png"
    assert (
        main(
            [
                str(SCENES / "three.rt"),
                "--width",
                "110",
                "--height",
                "55",
                "--out",
                str(out),
                "--no-window",
            ]
        )
        == 0
    )
    assert "render 110x55" in capsys.readouterr().err
    with Image.open(out) as im:
        assert im.format == "PNG" and im.size == (110, 55) and im.mode == "RGB"
        im.verify()


@pytest.mark.parametrize(
    "file",
    [*sorted((SCENES / "bad").glob("*.rt")), SCENES / "absent.rt"],
    ids=lambda path: path.name,
)
def test_error_code(file: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main([str(file), "--no-window"]) == 1
    io = capsys.readouterr()
    assert io.out == "" and io.err.startswith("Error\n")
    assert len(io.err.splitlines()) == 2


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["a.rt", "--width", "0"],
        ["a.rt", "--height", "-1"],
        ["a.rt", "--bad"],
        ["a.rt", "--out", "a.rt"],
    ],
)
def test_bad_flags(args: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2
    assert "--no-window" in capsys.readouterr().err


@pytest.mark.parametrize("flag", ["--samples", "--workers"])
def test_negative_options(flag: str) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["test.rt", flag, "-2"])
    assert exc.value.code == 2


def test_output_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "absent" / "frame.png"
    assert (
        main(
            [
                str(SCENES / "three.rt"),
                "--width",
                "12",
                "--height",
                "9",
                "--out",
                str(out),
                "--no-window",
            ]
        )
        == 1
    )
    assert capsys.readouterr().err.startswith("Error\n")
