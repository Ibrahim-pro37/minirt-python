"""Единственное место, где используется pygame."""

import os

from .errors import RtError
from .scene import Image


def show_image(image: Image, title: str = "miniRT") -> None:
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    import pygame

    height, width = image.shape[:2]
    try:
        pygame.display.init()
        screen = pygame.display.set_mode((width, height))
        pygame.display.set_caption(title)
        screen.blit(pygame.image.frombytes(image.tobytes(), (width, height), "RGB"), (0, 0))
        pygame.display.flip()
        while True:
            event = pygame.event.wait()
            if event.type == pygame.QUIT or (
                event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
            ):
                break
    except pygame.error as exc:
        raise RtError(f"не удалось открыть окно ({exc}). Попробуйте --no-window") from exc
    finally:
        pygame.display.quit()
