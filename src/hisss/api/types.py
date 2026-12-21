"""Typed objects for the requests of the Battlesnake API, as an agent server receives them.

:func:`parse_request` converts the JSON of a ``/start``, ``/move`` or ``/end`` request into a :class:`Request`. The
names of the attributes follow the JSON keys in snake case, for example ``spawn_turn`` and ``view_radius``.

In the restricted view of Battlesnake Blackout, a run of hidden body parts of another snake is sent as the single
position ``{"x": -1, "y": -1}``. :func:`parse_request` turns such a position into ``None``.
"""

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from hisss.game.state import EliminationEvent

# offset of a move on the board, the y-axis points up
_DELTAS = {"up": (0, 1), "right": (1, 0), "down": (0, -1), "left": (-1, 0)}
# index of a move in hisss (UP, RIGHT, DOWN, LEFT)
_ACTIONS = {"up": 0, "right": 1, "down": 2, "left": 3}


class Direction(str, Enum):
    """A move of a snake. The value is the name in the Battlesnake API, for example ``"up"``."""

    UP = "up"
    RIGHT = "right"
    DOWN = "down"
    LEFT = "left"

    @property
    def action(self) -> int:
        """Index of the move in hisss, for :meth:`hisss.BattleSnakeGame.step`."""
        return _ACTIONS[self.value]

    @classmethod
    def from_action(cls, action: int) -> "Direction":
        """The direction of a move index of hisss."""
        return list(cls)[action]

    @property
    def delta(self) -> tuple[int, int]:
        """Offset ``(dx, dy)`` of the move on the board. The y-axis points up."""
        return _DELTAS[self.value]

    @property
    def dx(self) -> int:
        return self.delta[0]

    @property
    def dy(self) -> int:
        return self.delta[1]

    @classmethod
    def from_delta(cls, delta: tuple[int, int]) -> "Direction | None":
        """The direction of an offset ``(dx, dy)``, or None if it is not a single step."""
        for direction in cls:
            if direction.delta == tuple(delta):
                return direction
        return None


@dataclass(frozen=True)
class Point:
    """A cell of the board."""

    x: int
    y: int


@dataclass(frozen=True)
class Food(Point):
    """A food on the board."""

    #: Turn in which the food spawned. Food that spawned in the current turn is visible to all snakes.
    spawn_turn: int | None = None


@dataclass
class Snake:
    """A snake as seen by the snake that receives the request."""

    id: str
    name: str
    #: Health of the snake, None if it is unknown (other snakes in the restricted view).
    health: int | None
    #: Body parts, head first. A run of hidden parts is a single None.
    body: list[Point | None]
    #: Head of the snake, None if it is hidden.
    head: Point | None
    #: Number of entries of :attr:`body`. Only a lower bound of the real length if parts are hidden.
    length: int
    latency: str | None = None
    shout: str | None = None
    squad: str | None = None
    customizations: dict[str, Any] = field(default_factory=dict)
    elimination_event: EliminationEvent | None = None

    @property
    def visible_body(self) -> list[Point]:
        """The visible body parts, head first."""
        return [part for part in self.body if part is not None]

    @property
    def fully_visible(self) -> bool:
        """Whether every body part is visible."""
        return None not in self.body


@dataclass
class Laser:
    """The visible part of a laser fired in the last turn (laser mode)."""

    #: Id of the shooter, None if the shooter is hidden.
    snake_id: str | None
    #: Head of the shooter when firing, None if it is hidden. Not part of :attr:`cells`.
    origin: Point | None
    #: Direction of the laser, None if the shooter is hidden.
    direction: Direction | None
    #: Visible cells hit by the laser.
    cells: list[Point]


@dataclass
class Settings:
    """Settings of the rules."""

    food_spawn_chance: int
    minimum_food: int
    hazard_damage_per_turn: int
    #: Turns between two shrinks of the board in the royale mode.
    shrink_every_n_turns: int = 25
    #: Radius of the restricted view, None if the whole board is visible.
    view_radius: int | None = None
    laser_enabled: bool = False
    laser_body_damage: int = 10
    laser_head_damage: int = 50


@dataclass
class Ruleset:
    name: str
    version: str
    settings: Settings


@dataclass
class Game:
    id: str
    ruleset: Ruleset
    #: Time for a move in milliseconds.
    timeout: int
    source: str = ""
    map: str | None = None


@dataclass
class Board:
    width: int
    height: int
    food: list[Food]
    hazards: list[Point]
    #: The living snakes, including the snake that receives the request.
    snakes: list[Snake]
    #: The visible lasers of the last turn (laser mode).
    lasers: list[Laser] = field(default_factory=list)


@dataclass
class Request:
    """A request of the Battlesnake API to an agent."""

    game: Game
    turn: int
    board: Board
    #: The snake that receives the request, always fully visible.
    you: Snake
    #: The JSON of the request.
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


def _point(data: dict | None) -> Point | None:
    if data is None or (data["x"] == -1 and data["y"] == -1):
        return None
    return Point(int(data["x"]), int(data["y"]))


def _elimination_event(data: dict | None) -> EliminationEvent | None:
    if data is None:
        return None
    return EliminationEvent(cause=data["cause"], turn=data["turn"], by=data.get("by"))


def _snake(data: dict) -> Snake:
    body = [_point(part) for part in data["body"]]
    return Snake(
        id=data["id"],
        name=data.get("name", ""),
        health=data.get("health"),
        body=body,
        head=_point(data.get("head")),
        length=data.get("length", len(body)),
        latency=data.get("latency"),
        shout=data.get("shout"),
        squad=data.get("squad"),
        customizations=data.get("customizations") or {},
        elimination_event=_elimination_event(data.get("elimination_event")),
    )


def _laser(data: dict) -> Laser:
    direction = data.get("direction")
    return Laser(
        snake_id=data.get("snake_id"),
        origin=_point(data.get("origin")),
        direction=Direction(direction) if direction is not None else None,
        cells=[Point(int(c["x"]), int(c["y"])) for c in data.get("cells", [])],
    )


def _settings(data: dict) -> Settings:
    laser = data.get("laser") or {}
    view_radius = data.get("viewRadius")
    return Settings(
        food_spawn_chance=data.get("foodSpawnChance", 15),
        minimum_food=data.get("minimumFood", 1),
        hazard_damage_per_turn=data.get("hazardDamagePerTurn", 14),
        shrink_every_n_turns=(data.get("royale") or {}).get("shrinkEveryNTurns", 25),
        view_radius=view_radius
        if view_radius is not None and view_radius >= 0
        else None,
        laser_enabled=laser.get("enabled", False),
        laser_body_damage=laser.get("bodyDamage", 10),
        laser_head_damage=laser.get("headDamage", 50),
    )


def parse_game(data: dict) -> Game:
    """Convert the ``game`` object of a request or a replay into a :class:`Game`."""
    ruleset = data.get("ruleset") or {}
    return Game(
        id=data["id"],
        ruleset=Ruleset(
            name=ruleset.get("name", "standard"),
            version=ruleset.get("version", ""),
            settings=_settings(ruleset.get("settings") or {}),
        ),
        timeout=data.get("timeout", 500),
        source=data.get("source", ""),
        map=data.get("map"),
    )


def parse_board(data: dict) -> Board:
    """Convert the ``board`` object of a request or a replay into a :class:`Board`. The eliminated snakes of a replay
    (``dead_snakes``) are not part of the result.
    """
    return Board(
        width=data["width"],
        height=data["height"],
        food=[
            Food(int(f["x"]), int(f["y"]), f.get("spawn_turn")) for f in data["food"]
        ],
        hazards=[Point(int(h["x"]), int(h["y"])) for h in data.get("hazards", [])],
        snakes=[_snake(s) for s in data["snakes"]],
        lasers=[_laser(laser) for laser in data.get("lasers", [])],
    )


def parse_request(data: str | bytes | dict) -> Request:
    """Convert the JSON of a request of the Battlesnake API into a :class:`Request`.

    Args:
        data: The request as a JSON string or as a dictionary.

    Returns:
        The request. Hidden body parts are None, and :attr:`Request.raw` holds the JSON as a dictionary.

    Example:
        >>> request = hisss.parse_request(hisss.to_battlesnake_json(game, player=0))
        >>> request.you.head
        Point(x=1, y=1)
    """
    if isinstance(data, (str, bytes)):
        data = json.loads(data)
    assert isinstance(data, dict)
    return Request(
        game=parse_game(data["game"]),
        turn=data["turn"],
        board=parse_board(data["board"]),
        you=_snake(data["you"]),
        raw=data,
    )
