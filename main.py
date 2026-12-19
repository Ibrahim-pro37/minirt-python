"""Запуск miniRT из командной строки."""

import argparse
import sys
from pathlib import Path
from time import perf_counter
from typing import NoReturn

from PIL import Image

from minirt.errors import RtError
from minirt.parser import parse_scene
from minirt.render import render


class Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        self.print_help(sys.stderr)
        self.exit(2, f"\n{self.prog}: {message}\n")


def positive(value: str) -> int:
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError("требуется положительное целое число")
    return n


def main(argv: list[str] | None = None) -> int:
    parser = Parser(description="miniRT — трассировка лучей", allow_abbrev=False)
    parser.add_argument("scene", type=Path, help="путь к файлу .rt")
    parser.add_argument("--width", type=positive, default=800, help="ширина (800)")
    parser.add_argument("--height", type=positive, default=600, help="высота (600)")
    parser.add_argument("--out", type=Path, help="сохранить PNG")
    parser.add_argument("--no-window", action="store_true", help="не открывать окно")
    parser.add_argument("--specular", action="store_true", help="добавить зеркальные блики")
    parser.add_argument(
        "--samples", type=positive, default=1, metavar="N", help="N на N лучей на пиксель"
    )
    parser.add_argument(
        "--workers",
        type=positive,
        default=1,
        metavar="K",
        help="число процессов для расчёта полос",
    )
    args = parser.parse_args(argv)
    if args.out and args.out.suffix.lower() != ".png":
        parser.error("--out требует расширение .png")
    try:
        scene = parse_scene(args.scene)
        start = perf_counter()
        image = render(
            scene,
            args.width,
            args.height,
            specular=args.specular,
            samples=args.samples,
            workers=args.workers,
        )
        elapsed = perf_counter() - start
        if args.out:
            Image.fromarray(image).save(args.out, format="PNG")
        print(f"render {args.width}x{args.height}: {elapsed:.4f} s", file=sys.stderr)
        if not args.no_window:
            from minirt.window import show_image

            show_image(image, f"miniRT — {args.scene.name} — {elapsed:.3f} s")
    except (
        OSError,
        RtError,
        ValueError,
        ArithmeticError,
        MemoryError,
        RuntimeError,
        ImportError,
    ) as exc:
        print(f"Error\n{exc or type(exc).__name__}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
