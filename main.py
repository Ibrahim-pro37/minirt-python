import argparse
import sys
from pathlib import Path

from minirt.errors import RtError
from minirt.parser import parse_scene


def main() -> int:
    parser = argparse.ArgumentParser(description="miniRT — проверка файла сцены")
    parser.add_argument("scene", type=Path)
    args = parser.parse_args()
    try:
        scene = parse_scene(args.scene)
        print(f"Объекты: {len(scene.objects)}, источники: {len(scene.lights)}")
    except (OSError, RtError) as exc:
        print(f"Error\n{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
