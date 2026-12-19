"""Ошибки, для которых точка входа выводит понятное сообщение."""


class RtError(Exception):
    """Базовая ошибка приложения."""


class SceneFormatError(RtError):
    def __init__(self, line: int, reason: str) -> None:
        self.line = line
        self.reason = reason
        super().__init__(f"строка {line}: {reason}")
