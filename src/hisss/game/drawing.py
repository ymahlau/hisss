"""Draws the board of a game as an SVG image.

The image shows the snakes, food, hazards, the view radius of the restricted mode and the lasers of the last turn.
It is shown directly in a Jupyter notebook and can be saved as a file.
"""

import html
import itertools
import math
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from hisss.game.battlesnake import BattleSnakeGame

Color = tuple[int, int, int]

BACKGROUND: Color = (30, 30, 36)
_GRID: Color = (50, 50, 62)
_FOOD: Color = (255, 0, 68)
_HAZARD: Color = (150, 100, 255)
_UNKNOWN_SHOOTER: Color = (255, 60, 60)
_BLACK: Color = (0, 0, 0)
_WHITE: Color = (255, 255, 255)

#: Colors of the snakes, by index of the player.
SNAKE_COLORS: list[Color] = [
    (46, 204, 113),
    (52, 152, 219),
    (241, 196, 15),
    (155, 89, 182),
    (230, 126, 34),
    (26, 188, 156),
    (232, 67, 147),
    (189, 195, 199),
]

# direction of a laser (UP, RIGHT, DOWN, LEFT) as a unit vector in image orientation, where y points down
_DIRECTION_VECTORS = {0: (0, -1), 1: (1, 0), 2: (0, 1), 3: (-1, 0)}
# side of a cell on which an adjacent cell lies, in image orientation, for an offset in board coordinates
_SIDES = {(1, 0): "R", (-1, 0): "L", (0, 1): "T", (0, -1): "B"}

# additive light, similar to the "lighter" composition of an HTML canvas
_GLOW = 'style="mix-blend-mode:screen"'

# layout of the sidebar for an image width of 500, scaled with larger images
_SIDEBAR_WIDTH = 200
_SIDEBAR_PADDING = 16
_SIDEBAR_INFO_HEIGHT = 20
_SIDEBAR_ROW_GAP = 6
_SIDEBAR_BAR_HEIGHT = 24
_SIDEBAR_ENTRY_GAP = 16
_SIDEBAR_ENTRY_STEP = (
    _SIDEBAR_INFO_HEIGHT + _SIDEBAR_ROW_GAP + _SIDEBAR_BAR_HEIGHT + _SIDEBAR_ENTRY_GAP
)


class BoardImage:
    """An SVG image of a game board. A Jupyter notebook shows it directly.

    Attributes:
        svg: The SVG document as a string.
    """

    def __init__(self, svg: str):
        self.svg = svg

    def _repr_svg_(self) -> str:
        return self.svg

    def save(self, path: str):
        """Write the SVG document to a file.

        Args:
            path: Path of the file, usually with the ending ``.svg``.
        """
        with open(path, "w") as f:
            f.write(self.svg)


def snake_color(player: int) -> Color:
    """Color of the snake of a player."""
    return SNAKE_COLORS[player % len(SNAKE_COLORS)]


def _num(value: float) -> str:
    return f"{value:.2f}".rstrip("0").rstrip(".")


def _rgb(color: Color) -> str:
    return f"rgb({color[0]},{color[1]},{color[2]})"


def _paint(attribute: str, color: Color, alpha: float = 1.0) -> str:
    # rgba() is not valid in SVG 1.1, so the opacity is a separate attribute
    return f'{attribute}="{_rgb(color)}" {attribute}-opacity="{_num(alpha)}"'


def _rounded_polygon(vertices: list[tuple[float, float, float]]) -> str:
    """SVG path data of a closed polygon. Each vertex is ``(x, y, radius)``, and a radius above zero rounds the corner
    with an arc that touches both adjacent edges.
    """
    parts = []
    for i, (x, y, radius) in enumerate(vertices):
        command = "M" if i == 0 else "L"
        if radius <= 0:
            parts.append(f"{command}{_num(x)},{_num(y)}")
            continue
        px, py, _ = vertices[i - 1]
        nx, ny, _ = vertices[(i + 1) % len(vertices)]
        len_in, len_out = math.hypot(x - px, y - py), math.hypot(nx - x, ny - y)
        d1 = ((x - px) / len_in, (y - py) / len_in)
        d2 = ((nx - x) / len_out, (ny - y) / len_out)
        # the arc turns in the same direction as the path, y points down in an SVG image
        sweep = 1 if d1[0] * d2[1] - d1[1] * d2[0] > 0 else 0
        parts.append(f"{command}{_num(x - radius * d1[0])},{_num(y - radius * d1[1])}")
        parts.append(
            f"A{_num(radius)},{_num(radius)} 0 0 {sweep} {_num(x + radius * d2[0])},{_num(y + radius * d2[1])}"
        )
    return "".join(parts) + "Z"


def _rounded_rect(
    x0: float, y0: float, x1: float, y1: float, radii: tuple[float, float, float, float]
) -> str:
    """Path data of a rectangle with the corner radii (top left, top right, bottom right, bottom left)."""
    tl, tr, br, bl = radii
    return _rounded_polygon([(x0, y0, tl), (x1, y0, tr), (x1, y1, br), (x0, y1, bl)])


class _Canvas:
    """Collects the elements of an SVG image and converts board coordinates into image coordinates."""

    def __init__(
        self, w: int, h: int, size: int, sidebar_entries: int = 0, wrapped: bool = False
    ):
        self.w = w
        self.h = h
        # in the wrapped mode, cells on opposite edges of the board are neighbours through the wall
        self.wrapped = wrapped
        self.cell = size / w
        # fixed sizes are tuned for an image width of 500 and scale with larger images
        self.scale = size / 500
        # size of the board and of the whole image, which also holds the sidebar
        self.width = size
        self.height = self.cell * h
        self.image_width = self.width
        self.image_height = self.height
        if sidebar_entries:
            self.image_width += _SIDEBAR_WIDTH * self.scale
            # the last entry needs no gap below it
            sidebar_height = (
                2 * _SIDEBAR_PADDING
                + sidebar_entries * _SIDEBAR_ENTRY_STEP
                - _SIDEBAR_ENTRY_GAP
            )
            self.image_height = max(self.height, sidebar_height * self.scale)
        self.defs: list[str] = []
        self.elements: list[str] = []
        self.id_prefix = f"hisss{uuid.uuid4().hex[:8]}"
        self.id_counter = 0

    def on_board(self, cell: tuple[int, int]) -> bool:
        return 0 <= cell[0] < self.w and 0 <= cell[1] < self.h

    def corner(self, x: float, y: float) -> tuple[float, float]:
        """Image coordinates of the top left corner of the cell ``(x, y)``. The y-axis of the board points up."""
        return x * self.cell, self.height - (y + 1) * self.cell

    def center(self, x: float, y: float) -> tuple[float, float]:
        px, py = self.corner(x, y)
        return px + self.cell / 2, py + self.cell / 2

    def cell_path(self, x: int, y: int) -> str:
        """Path data of the square of a cell."""
        px, py = self.corner(x, y)
        size = _num(self.cell)
        return f"M{_num(px)},{_num(py)}h{size}v{size}h-{size}Z"

    def new_id(self) -> str:
        """A new id for a definition, unique also between several images on one page."""
        self.id_counter += 1
        return f"{self.id_prefix}x{self.id_counter}"

    def radial_gradient(
        self, cx: float, cy: float, r: float, stops: list[tuple[float, Color, float]]
    ) -> str:
        """Define a radial gradient and return a reference for a ``fill``. Each stop is (offset, color, alpha)."""
        gradient_id = self.new_id()
        stop_elements = "".join(
            f'<stop offset="{_num(offset)}" stop-color="{_rgb(color)}" stop-opacity="{_num(alpha)}"/>'
            for offset, color, alpha in stops
        )
        self.defs.append(
            f'<radialGradient id="{gradient_id}" gradientUnits="userSpaceOnUse" cx="{_num(cx)}" cy="{_num(cy)}" '
            f'r="{_num(r)}">{stop_elements}</radialGradient>'
        )
        return f"url(#{gradient_id})"

    def fill(self, path: str, color: Color, alpha: float = 1.0, extra: str = ""):
        if path:
            self.elements.append(
                f'<path d="{path}" {_paint("fill", color, alpha)}{extra}/>'
            )

    def stroke(
        self, path: str, color: Color, width: float, alpha: float = 1.0, extra: str = ""
    ):
        if path:
            self.elements.append(
                f'<path d="{path}" fill="none" {_paint("stroke", color, alpha)} '
                f'stroke-width="{_num(width)}"{extra}/>'
            )

    def circle(self, cx: float, cy: float, r: float, fill: str, extra: str = ""):
        self.elements.append(
            f'<circle cx="{_num(cx)}" cy="{_num(cy)}" r="{_num(r)}" fill="{fill}"{extra}/>'
        )

    def svg(self) -> str:
        width, height = _num(self.image_width), _num(self.image_height)
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}">'
            f'<rect x="0" y="0" width="{width}" height="{height}" {_paint("fill", BACKGROUND)}/>'
            f"<defs>{''.join(self.defs)}</defs>{''.join(self.elements)}</svg>"
        )


def _draw_grid(canvas: _Canvas):
    lines = [
        f"M{_num(i * canvas.cell)},0V{_num(canvas.height)}" for i in range(canvas.w + 1)
    ]
    lines += [
        f"M0,{_num(i * canvas.cell)}H{_num(canvas.width)}" for i in range(canvas.h + 1)
    ]
    canvas.stroke("".join(lines), _GRID, 2 * canvas.scale)


def _draw_hazards(canvas: _Canvas, hazards: np.ndarray):
    if not hazards.any():
        return
    pattern_id = canvas.new_id()
    spacing = canvas.cell / 4
    canvas.defs.append(
        f'<pattern id="{pattern_id}" patternUnits="userSpaceOnUse" width="{_num(spacing)}" height="{_num(spacing)}" '
        f'patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="{_num(spacing)}" '
        f'{_paint("stroke", _HAZARD, 0.35)} stroke-width="{_num(spacing / 3)}"/></pattern>'
    )
    path = "".join(canvas.cell_path(int(x), int(y)) for x, y in np.argwhere(hazards))
    canvas.fill(path, _HAZARD, 0.16)
    canvas.elements.append(f'<path d="{path}" fill="url(#{pattern_id})"/>')


def _link_side(
    canvas: _Canvas, cell: tuple[int, int], other: tuple[int, int]
) -> str | None:
    """Side of ``cell`` on which the adjacent cell ``other`` lies, in image orientation. In the wrapped mode, a cell
    on the opposite edge of the board lies beyond the wall.
    """
    dx, dy = other[0] - cell[0], other[1] - cell[1]
    if canvas.wrapped:
        if abs(dx) == canvas.w - 1 and dy == 0:
            dx = -1 if dx > 0 else 1
        elif abs(dy) == canvas.h - 1 and dx == 0:
            dy = -1 if dy > 0 else 1
    return _SIDES.get((dx, dy))


def _seam(canvas: _Canvas, cell: tuple[int, int], side: str | None) -> str:
    """Path data of a light line on one side of a body part, which marks the border to the next part."""
    px, py = canvas.corner(*cell)
    size, inset = canvas.cell, canvas.cell * 0.10
    if side in ("L", "R"):
        x = px + size if side == "R" else px
        return f"M{_num(x)},{_num(py + inset)}V{_num(py + size - inset)}"
    if side in ("T", "B"):
        y = py if side == "T" else py + size
        return f"M{_num(px + inset)},{_num(y)}H{_num(px + size - inset)}"
    return ""


def _body_part(canvas: _Canvas, cell: tuple[int, int], links: set[str | None]) -> str:
    """Path data of one body part. Sides facing a neighbouring part run up to the cell edge, so that consecutive parts
    join seamlessly. Free sides are inset, and corners without a neighbour on either side are rounded.
    """
    size = canvas.cell
    inset = size * 0.10
    cap = (size - 2 * inset) * 0.3
    o_l, o_t = canvas.corner(*cell)
    o_r, o_b = o_l + size, o_t + size
    c_l, c_r, c_t, c_b = "L" in links, "R" in links, "T" in links, "B" in links
    if (c_l or c_r) and (c_t or c_b):
        # A turn: the body is an L around the cell corner shared by both neighbours
        cx, cy = (o_r if c_r else o_l), (o_t if c_t else o_b)
        sx, sy = (-1 if c_r else 1), (1 if c_t else -1)
        arm = size - inset
        return _rounded_polygon(
            [
                (cx + sx * arm, cy, 0),
                (cx + sx * arm, cy + sy * arm, cap),
                (cx, cy + sy * arm, 0),
                (cx, cy + sy * inset, 0),
                (cx + sx * inset, cy + sy * inset, inset),
                (cx + sx * inset, cy, 0),
            ]
        )
    # a straight part: linked sides reach the cell edge, free ends are inset and rounded
    left = o_l if c_l else o_l + inset
    right = o_r if c_r else o_r - inset
    top = o_t if c_t else o_t + inset
    bottom = o_b if c_b else o_b - inset
    if c_t or c_b:
        r_t, r_b = (0 if c_t else cap), (0 if c_b else cap)
        return _rounded_rect(left, top, right, bottom, (r_t, r_t, r_b, r_b))
    r_l, r_r = (0 if c_l else cap), (0 if c_r else cap)
    return _rounded_rect(left, top, right, bottom, (r_l, r_r, r_r, r_l))


def _draw_snake_parts(
    canvas: _Canvas,
    parts: list[tuple[int, int]],
    color: Color,
    with_head: bool,
    dead: bool,
    fade: float,
):
    """Draw a run of consecutive body parts. The first part is the head if ``with_head`` is True."""
    body_alpha = 0.3 * fade if dead else 1.0
    stroke_alpha = 0.1 * fade if dead else 1.0
    size = canvas.cell
    path, seams = [], []
    for i, cell in enumerate(parts):
        neighbours = parts[max(0, i - 1) : i] + parts[i + 1 : i + 2]
        path.append(
            _body_part(canvas, cell, {_link_side(canvas, cell, n) for n in neighbours})
        )
        # a light seam between consecutive parts shows the segments of a straight body
        if i + 1 < len(parts):
            following = parts[i + 1]
            seams.append(_seam(canvas, cell, _link_side(canvas, cell, following)))
            if abs(following[0] - cell[0]) > 1 or abs(following[1] - cell[1]) > 1:
                # the body goes through the wall, the seam is on both edges of the board
                seams.append(
                    _seam(canvas, following, _link_side(canvas, following, cell))
                )
    # The outline is drawn first. The fill then covers the outline between two parts, so that only the silhouette
    # keeps an outline.
    canvas.stroke("".join(path), _BLACK, 2 * canvas.scale, stroke_alpha)
    canvas.fill("".join(path), color, body_alpha)
    canvas.stroke(
        "".join(seams), (215, 215, 215), max(1.0, size * 0.045), 0.55 * body_alpha
    )
    if not with_head:
        return
    px, py = canvas.corner(*parts[0])
    eyes = [(px + size * 0.3, py + size * 0.3), (px + size * 0.7, py + size * 0.3)]
    if dead:
        # crossed out eyes, fading with the body
        o = size * 0.12
        crosses = "".join(
            f"M{_num(ex - o)},{_num(ey - o)}L{_num(ex + o)},{_num(ey + o)}"
            f"M{_num(ex + o)},{_num(ey - o)}L{_num(ex - o)},{_num(ey + o)}"
            for ex, ey in eyes
        )
        canvas.stroke(crosses, _BLACK, max(1.0, size * 0.08), fade)
    else:
        for ex, ey in eyes:
            canvas.circle(ex, ey, size * 0.15, "white")


def _draw_snake(
    canvas: _Canvas,
    body: list[tuple[int, int]],
    color: Color,
    dead: bool = False,
    fade: float = 1.0,
    visible: np.ndarray | None = None,
):
    """Draw a snake. If ``visible`` is given, only the visible runs of the body are drawn, each as its own piece."""

    def is_visible(item: tuple[int, tuple[int, int]]) -> bool:
        cell = item[1]
        return visible is None or (canvas.on_board(cell) and bool(visible[cell]))

    for shown, run in itertools.groupby(enumerate(body), key=is_visible):
        if shown:
            run = list(run)
            parts = [cell for _, cell in run]
            _draw_snake_parts(canvas, parts, color, run[0][0] == 0, dead, fade)


def _draw_region(canvas: _Canvas, region: np.ndarray, color: Color, fill_alpha: float):
    """Fill the cells of a region and outline its border, as the view radius of the restricted mode."""
    cells, edges = [], []
    size = _num(canvas.cell)
    for x, y in np.argwhere(region):
        x, y = int(x), int(y)
        cells.append(canvas.cell_path(x, y))
        px, py = canvas.corner(x, y)
        left, top = _num(px), _num(py)
        right, bottom = _num(px + canvas.cell), _num(py + canvas.cell)
        for (nx, ny), edge in [
            ((x, y + 1), f"M{left},{top}h{size}"),
            ((x, y - 1), f"M{left},{bottom}h{size}"),
            ((x + 1, y), f"M{right},{top}v{size}"),
            ((x - 1, y), f"M{left},{top}v{size}"),
        ]:
            if not canvas.on_board((nx, ny)) or not region[nx, ny]:
                edges.append(edge)
    canvas.fill("".join(cells), color, fill_alpha)
    canvas.stroke("".join(edges), color, 2 * canvas.scale, 0.8)


def _draw_head_hits(canvas: _Canvas, impacts: dict):
    # head hits deal far more damage: a glowing ball on the head, below the beams
    size = canvas.cell
    for (x, y), (is_head, _) in impacts.items():
        if not is_head:
            continue
        cx, cy = canvas.center(x, y)
        haze = canvas.radial_gradient(
            cx, cy, size * 0.9, [(0, (255, 110, 30), 0.7), (1, (255, 60, 10), 0)]
        )
        canvas.circle(cx, cy, size * 0.9, haze, " " + _GLOW)
        heat = canvas.radial_gradient(
            cx,
            cy,
            size * 0.42,
            [
                (0, (255, 255, 240), 1),
                (0.3, (255, 225, 120), 1),
                (0.65, (255, 130, 30), 0.95),
                (1, (220, 40, 10), 0.9),
            ],
        )
        canvas.circle(cx, cy, size * 0.42, heat)


def _draw_laser(
    canvas: _Canvas,
    cells: list[tuple[int, int]],
    direction: int,
    origin: tuple[int, int] | None,
    color: Color,
):
    dx, dy = _DIRECTION_VECTORS[direction]
    size = canvas.cell
    half = size / 2
    # One sub-path per cell, from the edge where the laser enters to the edge where it leaves. Lasers that wrap around
    # the board need no special case.
    path = ""
    for x, y in cells:
        cx, cy = canvas.center(x, y)
        path += f"M{_num(cx - dx * half)},{_num(cy - dy * half)}L{_num(cx + dx * half)},{_num(cy + dy * half)}"
    for alpha, width in [(0.25, 0.5), (0.6, 0.28)]:
        canvas.stroke(
            path, color, size * width, alpha, f' stroke-linecap="butt" {_GLOW}'
        )
    canvas.stroke(path, _WHITE, size * 0.09, 0.95, ' stroke-linecap="butt"')
    if origin is None:
        return
    # muzzle flash on the front edge of the head of the shooter, which keeps the eyes visible
    ox, oy = canvas.center(*origin)
    fx, fy = ox + dx * half, oy + dy * half
    outer, inner = size * 0.85, size * 0.14
    glow = canvas.radial_gradient(fx, fy, outer * 0.8, [(0, color, 0.8), (1, color, 0)])
    canvas.circle(fx, fy, outer * 0.8, glow, " " + _GLOW)
    # an eight-pointed star with its main spikes along and across the laser, white-hot in the center
    star = canvas.radial_gradient(
        fx,
        fy,
        outer,
        [(0, _WHITE, 1), (0.3, _WHITE, 0.95), (0.55, color, 0.9), (1, color, 0)],
    )
    points = []
    for i in range(16):
        angle = i * math.pi / 8
        radius = outer if i % 4 == 0 else (outer * 0.55 if i % 2 == 0 else inner)
        points.append(
            f"{_num(fx + math.cos(angle) * radius)},{_num(fy + math.sin(angle) * radius)}"
        )
    canvas.elements.append(f'<polygon points="{" ".join(points)}" fill="{star}"/>')


def _draw_impacts(canvas: _Canvas, impacts: dict):
    # impact bursts on the hit cells, over the beams
    for (x, y), (is_head, axes) in impacts.items():
        cx, cy = canvas.center(x, y)
        size = canvas.cell * (1.0 if is_head else 0.75)
        glow = canvas.radial_gradient(
            cx, cy, size * 0.6, [(0, (255, 150, 50), 0.95), (1, (255, 90, 20), 0)]
        )
        canvas.circle(cx, cy, size * 0.6, glow, " " + _GLOW)
        # sparks fanning out across the beam, on both sides
        sparks = ""
        for axis in axes:
            base = math.pi / 2 if axis == "h" else 0.0
            for side in (0.0, math.pi):
                for offset in (-0.6, 0.0, 0.6):
                    angle = base + side + offset
                    length = 0.6 if offset == 0 else 0.45
                    cos, sin = math.cos(angle) * size, math.sin(angle) * size
                    sparks += f"M{_num(cx + cos * 0.15)},{_num(cy + sin * 0.15)}"
                    sparks += f"L{_num(cx + cos * length)},{_num(cy + sin * length)}"
        canvas.stroke(
            sparks, (255, 210, 140), canvas.cell * 0.05, extra=' stroke-linecap="round"'
        )
        canvas.circle(cx, cy, size * 0.12, "white")


@dataclass
class _SidebarEntry:
    name: str
    color: Color
    health: int | None  # None if unknown
    max_health: int
    length: int | None  # None if unknown
    dead: bool


def _text(
    x: float, y: float, content: str, size: float, fill: str, extra: str = ""
) -> str:
    return (
        f'<text x="{_num(x)}" y="{_num(y)}" dominant-baseline="central" '
        f'font-family="Helvetica, Arial, sans-serif" font-weight="bold" font-size="{_num(size)}" '
        f"{fill}{extra}>{html.escape(content)}</text>"
    )


def _draw_sidebar(canvas: _Canvas, entries: list[_SidebarEntry]):
    """Draw the name, length and health of every snake next to the board."""
    s = canvas.scale
    x0 = canvas.width + _SIDEBAR_PADDING * s
    x1 = canvas.width + (_SIDEBAR_WIDTH - _SIDEBAR_PADDING) * s
    bar_w, bar_h, radius = x1 - x0, _SIDEBAR_BAR_HEIGHT * s, 4 * s
    canvas.stroke(f"M{_num(canvas.width)},0V{_num(canvas.image_height)}", _GRID, 2 * s)
    for i, entry in enumerate(entries):
        y = (_SIDEBAR_PADDING + i * _SIDEBAR_ENTRY_STEP) * s
        # top row: color swatch, name and length
        swatch = 14 * s
        center_y = y + _SIDEBAR_INFO_HEIGHT * s / 2
        decoration = ' text-decoration="line-through"' if entry.dead else ""
        length = "?" if entry.length is None else str(entry.length)
        parts = [
            f'<rect x="{_num(x0)}" y="{_num(center_y - swatch / 2)}" width="{_num(swatch)}" '
            f'height="{_num(swatch)}" rx="{_num(3 * s)}" {_paint("fill", entry.color)}/>',
            _text(
                x0 + swatch + 8 * s,
                center_y,
                entry.name,
                15 * s,
                'fill="white"',
                decoration,
            ),
            _text(x1, center_y, length, 16 * s, 'fill="white"', ' text-anchor="end"'),
        ]
        # bottom row: health bar with the health value. The fill is clipped to the rounded track.
        bar_y = y + (_SIDEBAR_INFO_HEIGHT + _SIDEBAR_ROW_GAP) * s
        track = f'x="{_num(x0)}" y="{_num(bar_y)}" height="{_num(bar_h)}" rx="{_num(radius)}"'
        parts.append(f'<rect {track} width="{_num(bar_w)}" fill="#222"/>')
        health = 0 if entry.dead else entry.health
        if health:
            clip_id = canvas.new_id()
            canvas.defs.append(
                f'<clipPath id="{clip_id}"><rect {track} width="{_num(bar_w)}"/></clipPath>'
            )
            fill_w = bar_w * min(1.0, max(0.0, health / entry.max_health))
            parts.append(
                f'<rect x="{_num(x0)}" y="{_num(bar_y)}" width="{_num(fill_w)}" height="{_num(bar_h)}" '
                f'{_paint("fill", entry.color)} clip-path="url(#{clip_id})"/>'
            )
        label = "?" if health is None else str(health)
        text_x, text_y = x0 + 10 * s, bar_y + bar_h / 2
        # a dark shadow keeps the value readable on light colors
        parts.append(
            _text(text_x + s, text_y + s, label, 13 * s, _paint("fill", _BLACK, 0.8))
        )
        parts.append(_text(text_x, text_y, label, 13 * s, 'fill="white"'))
        opacity = ' opacity="0.4"' if entry.dead else ""
        canvas.elements.append(f"<g{opacity}>{''.join(parts)}</g>")


def draw_game(
    game: "BattleSnakeGame",
    player: int | None = None,
    size: int = 500,
    sidebar: bool = True,
    names: Sequence[str] | None = None,
) -> BoardImage:
    """Draw the current board of a game as an SVG image.

    The image shows the snakes, food, hazards and the lasers fired in the last turn (laser mode). Eliminated snakes
    fade out over the turns after their elimination. In the restricted mode (``view_radius``), the view radius of
    every snake is marked. If a player is given, the image shows the board as this snake sees it: everything the snake
    cannot see is hidden.

    A sidebar next to the board shows the name, length and health of every snake. In the view of a player, the length
    and health of the other snakes are unknown and shown as ``?``.

    Args:
        game: The game to draw.
        player: Index of the player whose view is shown, or None to show the whole board.
        size: Width of the board in pixels. The height follows from the shape of the board. The sidebar adds
            ``0.4 * size`` pixels to the width.
        sidebar: Whether to draw the sidebar with the name, length and health of the snakes.
        names: Names of the snakes in the sidebar, by index of the player. Defaults to ``Snake 0``, ``Snake 1``, ...

    Returns:
        The image. A Jupyter notebook shows it directly, and :meth:`BoardImage.save` writes it to a file.

    Raises:
        ValueError: If the game is closed.

    Example:
        >>> game = hisss.BattleSnakeGame(hisss.duel_config())
        >>> game.draw().save("board.svg")
    """
    if game.is_closed:
        raise ValueError("Cannot draw a closed game")
    cfg = game.cfg
    if names is not None and len(names) != game.num_players:
        raise ValueError(f"Expected {game.num_players} names, got {len(names)}")
    canvas = _Canvas(
        cfg.w, cfg.h, size, game.num_players if sidebar else 0, wrapped=cfg.wrapped
    )
    state = game.get_state()
    # the cells of the bodies, a stacked tail is a single cell
    bodies = {
        p: [(int(x), int(y)) for x, y in cells] for p, cells in state.snake_pos.items()
    }
    # in the view of a player, everything the player cannot see is hidden
    visible = (
        game.visible_cells(player)
        if player is not None and cfg.view_radius is not None
        else None
    )
    alive = game.players_alive()
    events = state.elimination_events or {}

    _draw_grid(canvas)
    hazards = game.get_hazards()
    _draw_hazards(canvas, hazards if visible is None else hazards & visible)
    # eliminated snakes fade out over 30 turns
    for p, event in events.items():
        turns_dead = state.turn - event.turn
        if turns_dead <= 30:
            fade = 1.0 - max(0, turns_dead - 10) / 20
            _draw_snake(canvas, bodies[p], snake_color(p), True, fade, visible)
    # food, newly spawned food is visible for all snakes
    spawn_turns = game.food_spawn_turns()
    for (x, y), spawn_turn in zip(game.food_pos().tolist(), spawn_turns):
        if visible is None or visible[x, y] or spawn_turn == state.turn:
            canvas.circle(*canvas.center(x, y), canvas.cell / 2.5, _rgb(_FOOD))
    # view radius of the restricted mode
    if cfg.view_radius is not None:
        if visible is None:
            xs, ys = np.arange(cfg.w)[:, None], np.arange(cfg.h)[None, :]
            for p in alive:
                hx, hy = bodies[p][0]
                diamond = (np.abs(xs - hx) + np.abs(ys - hy)) <= cfg.view_radius
                _draw_region(canvas, diamond, snake_color(p), 0.15)
        else:
            assert player is not None
            _draw_region(canvas, visible, snake_color(player), 0.08)
    for p in alive:
        _draw_snake(
            canvas, bodies[p], snake_color(p), visible=None if p == player else visible
        )
    # lasers and the cells they hit. Snakes eliminated in this turn were also hit.
    lasers = game.lasers()
    hit_snakes = alive + [p for p, event in events.items() if event.turn == state.turn]
    impacts: dict[tuple[int, int], tuple[bool, set[str]]] = {}
    for laser in lasers:
        laser_cells = set(laser.cells)
        axis = "h" if laser.direction in (1, 3) else "v"
        for p in hit_snakes:
            for i, cell in enumerate(bodies[p]):
                if cell in laser_cells:
                    is_head, axes = impacts.get(cell, (False, set()))
                    impacts[cell] = (is_head or i == 0, axes | {axis})
    _draw_head_hits(canvas, impacts)
    for laser in lasers:
        # in the restricted view, the shooter is only revealed if the origin of the laser is visible
        if visible is None or visible[laser.origin]:
            _draw_laser(
                canvas,
                laser.cells,
                laser.direction,
                laser.origin,
                snake_color(laser.snake),
            )
        else:
            _draw_laser(canvas, laser.cells, laser.direction, None, _UNKNOWN_SHOOTER)
    _draw_impacts(canvas, impacts)
    # everything a snake cannot see is darkened. A snake always knows its own body.
    if visible is not None and player is not None:
        known = visible.copy()
        for cell in bodies[player]:
            if canvas.on_board(cell):
                known[cell] = True
        hidden = "".join(
            canvas.cell_path(int(x), int(y)) for x, y in np.argwhere(~known)
        )
        canvas.fill(hidden, _BLACK, 0.55)
    if sidebar:
        healths, lengths = game.player_healths(), game.player_lengths()
        assert cfg.max_snake_health is not None
        entries = []
        for p in range(game.num_players):
            # in the view of a player, health and length of the other snakes are unknown
            known_stats = visible is None or p == player
            entries.append(
                _SidebarEntry(
                    name=f"Snake {p}" if names is None else names[p],
                    color=snake_color(p),
                    health=healths[p] if known_stats else None,
                    max_health=cfg.max_snake_health[p],
                    length=lengths[p] if known_stats else None,
                    dead=p not in alive,
                )
            )
        _draw_sidebar(canvas, entries)
    return BoardImage(canvas.svg())
