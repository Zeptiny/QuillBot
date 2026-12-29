"""What a model alert says about Artificial Analysis scores: who to compare with, and the chart.

The scores come from ``core/model_sources.py``; ``cogs/model_watch.py`` stores and
posts them. The chart is drawn with Pillow, which the bot already has.
"""

from __future__ import annotations

import io
import math
import unicodedata
from collections.abc import Callable, Iterable
from functools import lru_cache

from PIL import Image, ImageDraw, ImageFont

from core.model_sources import AREAS, LABS, Score

_MAX_ROWS = 14


def best(scores: Iterable[Score]) -> Score | None:
    """The configuration with the highest Intelligence Index, or None if none has one."""
    return max((s for s in scores if s.intelligence is not None), key=lambda s: s.intelligence, default=None)


def rank(scores: dict[str, list[Score]], key: str) -> tuple[int, int]:
    """The place of the model *key* by Intelligence Index, and among how many models."""
    tops = {k: top.intelligence for k, s in scores.items() if (top := best(s))}
    return 1 + sum(value > tops[key] for value in tops.values()), len(tops)


def rivals(scores: dict[str, list[Score]], keys: Iterable[str]) -> list[Score]:
    """The models to show *keys* against: the best other one of each major lab, and of their own labs."""
    keys = set(keys)
    labs = {*LABS, *(key.partition('/')[0] for key in keys)}
    tops: dict[str, Score] = {}
    for key, configurations in scores.items():
        lab, top = key.partition('/')[0], best(configurations)
        if key not in keys and lab in labs and top and (lab not in tops or top.intelligence > tops[lab].intelligence):
            tops[lab] = top
    return sorted(tops.values(), key=lambda s: -s.intelligence)[:max(0, _MAX_ROWS - len(keys))]


# ---------------------------------------------------------------------------
# Chart
# ---------------------------------------------------------------------------

# Dark, as most people use Discord. The three hues can be told apart with any color vision.
_SURFACE, _GRID, _INK, _MUTED, _OTHERS = '#191919', '#303030', '#efefef', '#9c9c9c', '#6b6b6b'
_HUES = ('#338ced', '#e76624', '#00a888')

_SCALE = 2  # drawn at twice the size, for sharp text on phones
_WIDTH, _PAD = 720, 22
_LABELS = 218  # width of the names' column
_ROW, _BAR = 27, 15
_FONTS = (('DejaVuSans.ttf', 'DejaVuSans-Bold.ttf'), ('arial.ttf', 'arialbd.ttf'), ('Arial.ttf', 'Arial Bold.ttf'))


@lru_cache(maxsize=None)
def _font(size: int, bold: bool = False) -> tuple[ImageFont.FreeTypeFont | ImageFont.ImageFont, bool]:
    """A font, and whether it has accented letters: Pillow's own, the last resort, doesn't."""
    for names in _FONTS:
        try:
            return ImageFont.truetype(names[bold], size * _SCALE), True
        except OSError:
            continue
    return ImageFont.load_default(size * _SCALE), False


class _Canvas:
    """A Pillow image measured in points, ``_SCALE`` pixels each."""

    def __init__(self, height: float):
        self.image = Image.new('RGB', (_WIDTH * _SCALE, round(height * _SCALE)), _SURFACE)
        self.draw = ImageDraw.Draw(self.image)

    def text(
        self, x: float, y: float, text: str, *, size: int = 13, bold: bool = False, ink: str = _INK,
        anchor: str = 'lm', width: float | None = None,
    ) -> float:
        """Write *text*, cut to *width*, and return how wide it is. *anchor* is Pillow's, ``m`` = centered on *y*."""
        font, accents = _font(size, bold)
        if not accents:
            text = unicodedata.normalize('NFKD', text).encode('ascii', 'ignore').decode()
        if width is not None and font.getlength(text) > width * _SCALE:
            while text and font.getlength(text + '...') > width * _SCALE:
                text = text[:-1]
            text = text.rstrip() + '...'
        self.draw.text((x * _SCALE, y * _SCALE), text, font=font, fill=ink, anchor=anchor)
        return font.getlength(text) / _SCALE

    def line(self, x0: float, y0: float, x1: float, y1: float) -> None:
        self.draw.line([v * _SCALE for v in (x0, y0, x1, y1)], fill=_GRID, width=_SCALE)

    def bar(self, x: float, y: float, width: float, color: str) -> None:
        """A bar from *x*, centered on *y*, rounded only at its end."""
        box = [v * _SCALE for v in (x, y - _BAR / 2, x + max(width, 2), y + _BAR / 2)]
        self.draw.rounded_rectangle(box, min(4, width / 2) * _SCALE, fill=color, corners=(False, True, True, False))

    def dot(self, x: float, y: float, color: str, radius: float = 5) -> None:
        for r, fill in ((radius + 1.5, _SURFACE), (radius, color)):
            self.draw.ellipse([v * _SCALE for v in (x - r, y - r, x + r, y + r)], fill=fill)


def _decimal(value: float, places: int) -> str:
    return f'{value:.{places}f}'.replace('.', ',')


def money(value: float) -> str:
    """US$ with the cents that matter: ``0,004``, ``0,35``, ``12,40``."""
    return _decimal(value, 2 if value >= 0.1 else 3)


# (title, what it means, a model's value, how it is written)
_COLUMNS: tuple[tuple[str, str, Callable[[Score], float | None], Callable[[float], str]], ...] = (
    ('Intelligence Index', 'maior é melhor', lambda s: s.intelligence, lambda v: _decimal(v, 0)),
    ('US$ por tarefa', 'menor é melhor', lambda s: s.cost, money),
    ('Tokens por segundo', 'maior é melhor', lambda s: s.speed, lambda v: _decimal(v, 0)),
)


def render_chart(new: list[Score], others: list[Score]) -> bytes:
    """A PNG of the *new* models, in color, against the *others*, in gray.

    Bars for the index, cost and speed, one row per model, and below them the index of each area.
    With more than three new models they share one color, and the areas, where only color tells
    them apart, are left out.
    """
    few = len(new) <= len(_HUES)
    colors = {s.id: _HUES[i] if few else _HUES[0] for i, s in enumerate(new)}
    rows = sorted([*new, *others], key=lambda s: -(s.intelligence or 0))
    columns = [c for c in _COLUMNS if any(c[2](s) is not None for s in new)]
    areas = [a for a in AREAS if any(a in s.areas for s in new)] if few else []

    bars_top = 92
    bars_end = bars_top + _ROW * len(rows)
    legend = 24 if len(new) > 1 else 0
    areas_top = bars_end + 60 + legend
    canvas = _Canvas(areas_top + _ROW * len(areas) + 34 if areas else bars_end + 16)

    canvas.text(_PAD, 26, 'O melhor resultado de cada modelo', size=15, bold=True)
    x = _WIDTH - _PAD - canvas.text(_WIDTH - _PAD, 26, 'melhor de cada laboratório', size=11, ink=_MUTED, anchor='rm')
    canvas.dot(x - 10, 26, _OTHERS, 4)
    _bars(canvas, bars_top, rows, columns, colors)
    if areas:
        _area_dots(canvas, areas_top, areas, new, others, colors)

    out = io.BytesIO()
    canvas.image.save(out, 'PNG', optimize=True)
    return out.getvalue()


def _bars(canvas: _Canvas, top: float, rows: list[Score], columns: list[tuple], colors: dict[str, str]) -> None:
    left, gap = _PAD + _LABELS, 16
    width = (_WIDTH - _PAD - left + gap) / len(columns) - gap
    middles = [top + _ROW * (i + 0.5) for i in range(len(rows))]
    for y, score in zip(middles, rows):
        new = score.id in colors
        # The configuration is kept whole: the name gives way.
        effort = f' ({score.effort})' if score.effort else ''
        effort_width = _font(11)[0].getlength(effort) / _SCALE
        used = canvas.text(
            _PAD, y, score.name, bold=new, ink=_INK if new else _MUTED, width=_LABELS - 10 - effort_width,
        )
        canvas.text(_PAD + used, y, effort, size=11, ink=_MUTED)
    for i, (title, meaning, value_of, write) in enumerate(columns):
        x = left + i * (width + gap)
        canvas.text(x, top - 30, title, size=12, bold=True, width=width)
        canvas.text(x, top - 13, meaning, size=10, ink=_MUTED)
        canvas.line(x, top, x, top + _ROW * len(rows))
        values = [value_of(s) for s in rows]
        longest = max(v for v in values if v is not None) or 1
        room = width - 44  # for the value at the end of the bar
        for y, score, value in zip(middles, rows, values):
            if value is None:
                canvas.text(x + 6, y, '-', size=12, ink=_MUTED)
                continue
            length = room * value / longest
            canvas.bar(x, y, length, colors.get(score.id, _OTHERS))
            new = score.id in colors
            canvas.text(x + max(length, 2) + 6, y, write(value), size=12, bold=new, ink=_INK if new else _MUTED)


def _area_dots(
    canvas: _Canvas, top: float, areas: list[str], new: list[Score], others: list[Score], colors: dict[str, str],
) -> None:
    canvas.text(_PAD, top - (46 if len(new) > 1 else 22), 'Índices por área', size=15, bold=True)
    x = _PAD
    for score in new if len(new) > 1 else ():
        canvas.dot(x + 5, top - 22, colors[score.id])
        x += 14 + canvas.text(x + 14, top - 22, score.name, size=11, ink=_MUTED, width=200) + 16
    # The new models' values go in columns at the right, in their order.
    column = 44
    left, right = _PAD + _LABELS, _WIDTH - _PAD - column * len(new) - 8
    values = [s.areas[a] for s in [*new, *others] for a in areas if a in s.areas]
    low, high = math.floor(min(values) / 10) * 10, math.ceil(max(values) / 10) * 10
    high = max(high, low + 10)
    bottom = top + _ROW * len(areas)
    step = 10 if high - low <= 60 else 20

    def at(value: float) -> float:
        return left + (right - left) * (value - low) / (high - low)

    for tick in range(low, high + 1, step):
        canvas.line(at(tick), top, at(tick), bottom)
        canvas.text(at(tick), bottom + 13, str(tick), size=10, ink=_MUTED, anchor='mm')
    for i, area in enumerate(areas):
        y = top + _ROW * (i + 0.5)
        canvas.text(_PAD, y, AREAS[area], width=_LABELS - 16)
        for score in others:
            if area in score.areas:
                canvas.dot(at(score.areas[area]), y, _OTHERS, 4)
        for j, score in enumerate(new):
            x = _WIDTH - _PAD - column * (len(new) - 1 - j)
            if len(new) > 1 and i == 0:
                canvas.dot(x - 8, top - 8, colors[score.id], 4)
            if area in score.areas:
                canvas.dot(at(score.areas[area]), y, colors[score.id])
            text = _decimal(score.areas[area], 0) if area in score.areas else '-'
            canvas.text(x, y, text, size=12, bold=True, anchor='rm')
