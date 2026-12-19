"""Разбор .rt. Файловые ошибки передаются вызывающему коду."""

import math
import re
from pathlib import Path

import numpy as np

from .errors import SceneFormatError
from .scene import Ambient, Camera, Cone, Cylinder, Light, Object, Plane, Scene, Sphere, Vec

FIELDS = {"A": 2, "C": 3, "L": 3, "sp": 3, "pl": 3, "cy": 5, "co": 5}
NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


def number(token: str, line: int) -> float:
    if not NUMBER.fullmatch(token) or not math.isfinite(value := float(token)):
        raise SceneFormatError(line, f"ожидается конечное число, получено {token}")
    return value


def positive(token: str, label: str, line: int) -> float:
    value = number(token, line)
    if value <= 0:
        raise SceneFormatError(
            line,
            f"{label} должен быть больше нуля"
            if label == "диаметр"
            else "высота должна быть больше нуля",
        )
    return value


def ratio(token: str, label: str, line: int) -> float:
    value = number(token, line)
    if not 0 <= value <= 1:
        raise SceneFormatError(
            line, f"яркость {label} должна быть в диапазоне 0..1, получено {token}"
        )
    return value


def vector(token: str, line: int, *, unit: bool = False) -> Vec:
    parts = token.split(",")
    if len(parts) != 3:
        raise SceneFormatError(line, "вектор должен содержать три координаты")
    v = np.array([number(x, line) for x in parts], dtype=np.float64)
    if unit:
        if np.any(np.abs(v) > 1):
            raise SceneFormatError(
                line, "компоненты направления должны лежать в диапазоне -1..1"
            )
        length = math.hypot(*v)
        if length == 0:
            raise SceneFormatError(line, "нулевой вектор направления")
        v /= length
    return v


def color(token: str, line: int) -> Vec:
    parts = token.split(",")
    if len(parts) != 3 or any(
        not re.fullmatch(r"[0-9]+", x)
        or len(x.lstrip("0")) > 3
        or int(x.lstrip("0") or "0") > 255
        for x in parts
    ):
        raise SceneFormatError(line, "цвет должен содержать три целых числа 0..255")
    return np.array([int(x.lstrip("0") or "0") for x in parts], dtype=np.float64) / 255.0


def parse_scene_text(text: str) -> Scene:
    ambient = None
    camera = None
    lights: list[Light] = []
    objects: list[Object] = []
    lines = text.lstrip("\ufeff").splitlines()
    for line, raw in enumerate(lines, 1):
        tokens = raw.partition("#")[0].split()
        if not tokens:
            continue
        tag, *fields = tokens
        if tag not in FIELDS:
            raise SceneFormatError(line, f"неизвестный элемент {tag}")
        checker = tag in {"sp", "pl", "cy", "co"} and fields[-1:] == ["checker"]
        if checker:
            fields.pop()
        if len(fields) != FIELDS[tag]:
            raise SceneFormatError(
                line,
                f"у элемента {tag} ожидается {FIELDS[tag]} полей, получено {len(fields)}",
            )
        if tag == "A":
            if ambient is not None:
                raise SceneFormatError(line, "повторный элемент A")
            ambient = Ambient(
                ratio(fields[0], "фонового света", line), color(fields[1], line)
            )
            continue
        point = vector(fields[0], line)
        if tag == "C":
            if camera is not None:
                raise SceneFormatError(line, "повторный элемент C")
            fov = number(fields[2], line)
            if not 0 < fov < 180:
                raise SceneFormatError(line, "угол обзора должен быть строго между 0 и 180")
            camera = Camera(point, vector(fields[1], line, unit=True), fov)
            continue
        rgb = color(fields[-1], line)
        if tag == "L":
            lights.append(Light(point, ratio(fields[1], "источника", line), rgb))
        elif tag == "sp":
            objects.append(
                Sphere(point, positive(fields[1], "диаметр", line) / 2, rgb, checker)
            )
        elif tag == "pl":
            objects.append(Plane(point, vector(fields[1], line, unit=True), rgb, checker))
        else:
            axis = vector(fields[1], line, unit=True)
            radius = positive(fields[2], "диаметр", line) / 2
            height = positive(fields[3], "высота", line)
            if tag == "cy":
                objects.append(Cylinder(point, axis, radius, height, rgb, checker))
            else:
                objects.append(Cone(point, axis, radius, height, rgb, checker))
    end = len(lines) + 1
    if ambient is None:
        raise SceneFormatError(end, "отсутствует элемент A")
    if camera is None:
        raise SceneFormatError(end, "отсутствует элемент C")
    if not lights:
        raise SceneFormatError(end, "отсутствует элемент L")
    return Scene(ambient, camera, lights, objects)


def parse_scene(path: str | Path) -> Scene:
    file = Path(path)
    if file.suffix != ".rt":
        raise SceneFormatError(1, "требуется файл с расширением .rt")
    data = file.read_bytes()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise SceneFormatError(
            data[: exc.start].count(b"\n") + 1, "ожидается текст UTF-8"
        ) from exc
    return parse_scene_text(text)
