"""Data models untuk hasil ekstraksi layout teks slide."""

from dataclasses import dataclass


@dataclass(frozen=True)
class BoundingBox:
    x: float
    y: float
    width: float
    height: float

    @property
    def x2(self) -> float:
        return self.x + self.width

    @property
    def y2(self) -> float:
        return self.y + self.height

    @property
    def cx(self) -> float:
        return self.x + self.width / 2.0

    @property
    def cy(self) -> float:
        return self.y + self.height / 2.0


@dataclass(frozen=True)
class TextLine:
    text: str
    confidence: float
    bbox: BoundingBox
    polygon: tuple[tuple[float, float], ...]
    text_color_hex: str
    bg_color_hex: str
    font_size_px: float
    font_weight: int


@dataclass(frozen=True)
class TextBlock:
    block_id: str
    lines: tuple[TextLine, ...]
    bbox: BoundingBox
    text_color_hex: str
    bg_color_hex: str
    font_size_px: float
    font_weight: int
    text_align: str
    line_height: float

    @property
    def text(self) -> str:
        return "\n".join(line.text for line in self.lines)
