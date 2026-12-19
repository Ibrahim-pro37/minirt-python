"""Запуск из корня проекта через python -m tools.benchmark."""

import platform
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from minirt.parser import parse_scene
from minirt.render import render


def benchmark() -> None:
    print(platform.system(), platform.release(), platform.machine(), platform.processor())
    print("Python", platform.python_version(), "NumPy", np.__version__)
    root = Path(__file__).resolve().parents[1] / "scenes"
    previous = None
    for name, samples, workers in [
        ("three", 1, 1),
        ("cylinders", 1, 1),
        ("three", 2, 1),
        ("bonus", 2, 1),
        ("bonus", 2, 4),
    ]:
        scene = parse_scene(root / f"{name}.rt")
        times = []
        for _ in range(3):
            start = perf_counter()
            frame = render(
                scene, 800, 600, samples=samples, workers=workers, specular=name == "bonus"
            )
            times.append(perf_counter() - start)
        print(
            f"{name}.rt 800x600 N={samples} K={workers}",
            *(f"{t:.4f}" for t in times),
            f"median={median(times):.4f}",
            flush=True,
        )
        if workers > 1 and previous is not None:
            np.testing.assert_array_equal(frame, previous)
            print("RGB frames match.")
        previous = frame


if __name__ == "__main__":
    benchmark()
