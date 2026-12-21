from dataclasses import dataclass

CAUSE_INT_TO_STR: dict[int, str] = {
    1: "wall-collision",
    2: "out-of-health",
    3: "snake-self-collision",
    4: "snake-collision",
    5: "head-collision",
    6: "hazard",
    7: "laser",
}
CAUSE_STR_TO_INT: dict[str, int] = {v: k for k, v in CAUSE_INT_TO_STR.items()}


@dataclass
class EliminationEvent:
    cause: str
    turn: int
    by: str | None = None


@dataclass
class Laser:
    """A laser fired in the last turn by a snake that ate food (laser mode)."""

    #: Index of the shooting snake.
    snake: int
    #: Head of the shooter when firing. Not part of :attr:`cells`.
    origin: tuple[int, int]
    #: Direction of the laser (UP=0, RIGHT=1, DOWN=2, LEFT=3).
    direction: int
    #: All cells hit by the laser.
    cells: list[tuple[int, int]]


@dataclass
class BattleSnakeState:
    turn: int
    snakes_alive: list[bool]
    snake_pos: dict[int, list[tuple[int, int]]]  # includes dead snakes
    food_pos: list[list[int]]
    snake_health: list[int]  # includes dead snakes
    snake_len: list[int]  # includes dead snakes
    food_spawn_turns: list[int] | None = None
    elimination_events: dict[int, "EliminationEvent"] | None = None
    #: Hazard tiles as ``[x, y]`` pairs. ``None`` uses the hazards of the game config.
    hazards: list[list[int]] | None = None
    #: Lasers fired in the last turn (laser mode).
    lasers: list[Laser] | None = None
