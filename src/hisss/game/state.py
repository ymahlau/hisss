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
    """Describes how and when a snake was eliminated."""

    #: Cause of the elimination: ``"wall-collision"``, ``"out-of-health"``, ``"snake-self-collision"``,
    #: ``"snake-collision"``, ``"head-collision"``, ``"hazard"`` or ``"laser"``.
    cause: str
    #: Turn of the elimination, which is the turn after the step in which the snake was eliminated.
    turn: int
    #: Id of the snake that eliminated this snake (for example ``"snake-1"``), or None.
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
    """All information about a game at one point in time. :meth:`BattleSnakeGame.get_state` returns the state of a
    game, and :meth:`BattleSnakeGame.set_state` loads a state into a game with the same configuration.
    """

    #: Number of turns played.
    turn: int
    #: Whether each snake is alive.
    snakes_alive: list[bool]
    #: Body cells of each snake, head first. Includes the eliminated snakes.
    snake_pos: dict[int, list[tuple[int, int]]]
    #: Position ``[x, y]`` of each food.
    food_pos: list[list[int]]
    #: Health of each snake, including the eliminated snakes.
    snake_health: list[int]
    #: Length of each snake, including the eliminated snakes. If the length is larger than the number of body cells,
    #: the tail is stacked and stays in place during the next move.
    snake_len: list[int]
    #: Turn in which each food spawned, in the same order as the food positions.
    food_spawn_turns: list[int] | None = None
    #: Elimination of each eliminated snake, by index of the snake.
    elimination_events: dict[int, "EliminationEvent"] | None = None
    #: Hazard tiles as ``[x, y]`` pairs. ``None`` uses the hazards of the game config.
    hazards: list[list[int]] | None = None
    #: Lasers fired in the last turn (laser mode).
    lasers: list[Laser] | None = None
