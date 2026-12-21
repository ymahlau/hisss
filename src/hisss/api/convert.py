"""Converts the rules of a request and the boards of a replay into games of hisss.

:func:`config_from_game` creates the configuration of hisss with the rules of a game, for example to simulate an
estimate of the current state inside an agent. A replay stores the whole board of every turn, so
:func:`state_from_board` and :class:`Replay` restore the game of every turn exactly.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hisss.api.types import Direction, Game, parse_game
from hisss.game.battlesnake import BattleSnakeGame
from hisss.game.config import BattleSnakeConfig
from hisss.game.encoding import (
    BattleSnakeEncodingConfig,
    SimpleBattleSnakeEncodingConfig,
)
from hisss.game.export import battlesnake_board, battlesnake_game_info
from hisss.game.state import BattleSnakeState, EliminationEvent, Laser

_WRAPPED = {"wrapped", "wrapped_royale", "wrapped_constrictor"}
_ROYALE = {"royale", "royal", "wrapped_royale"}
_CONSTRICTOR = {"constrictor", "wrapped_constrictor"}


def config_from_game(
    game: Game | dict,
    width: int,
    height: int,
    num_players: int,
    ec: BattleSnakeEncodingConfig | None = None,
) -> BattleSnakeConfig:
    """Create the configuration of hisss for the ``game`` object of a request or a replay.

    Args:
        game: The ``game`` object, parsed or as a dictionary.
        width: Width of the board.
        height: Height of the board.
        num_players: Number of snakes.
        ec: Encoding of the observations, :class:`~hisss.game.encoding.SimpleBattleSnakeEncodingConfig` by default.

    Returns:
        The configuration with the rules and settings of the game.
    """
    if isinstance(game, dict):
        game = parse_game(game)
    settings = game.ruleset.settings
    name = game.ruleset.name
    wrapped = name in _WRAPPED
    if ec is None:
        ec = SimpleBattleSnakeEncodingConfig()
        ec.include_board = not wrapped
    return BattleSnakeConfig(
        w=width,
        h=height,
        num_players=num_players,
        ec=ec,
        min_food=settings.minimum_food,
        food_spawn_chance=settings.food_spawn_chance,
        wrapped=wrapped,
        royale=name in _ROYALE,
        constrictor=name in _CONSTRICTOR,
        shrink_n_turns=settings.shrink_every_n_turns,
        hazard_damage=settings.hazard_damage_per_turn,
        view_radius=settings.view_radius,
        laser=settings.laser_enabled,
        laser_body_damage=settings.laser_body_damage,
        laser_head_damage=settings.laser_head_damage,
    )


@dataclass
class ConvertedState:
    """The board of a game of the Battlesnake API, converted into a configuration and a state of hisss."""

    #: Configuration with the rules of the game.
    config: BattleSnakeConfig
    #: The state of the game.
    state: BattleSnakeState
    #: Id of the snake of each player of hisss.
    snake_ids: list[str]

    def player(self, snake_id: str) -> int:
        """Index of the player of a snake in the state."""
        return self.snake_ids.index(snake_id)

    def to_game(self) -> BattleSnakeGame:
        """Create a game of hisss in this state. Close it with :meth:`~hisss.BattleSnakeGame.close` when it is not
        needed anymore.
        """
        game = BattleSnakeGame(self.config)
        try:
            game.set_state(self.state)
        except Exception:
            game.close()
            raise
        return game


def _cells(body: Sequence[dict | Any]) -> list[tuple[int, int]]:
    cells = []
    for part in body:
        x, y = (part["x"], part["y"]) if isinstance(part, dict) else (part.x, part.y)
        if (x, y) == (-1, -1):
            continue
        cells.append((int(x), int(y)))
    return cells


def _unique(cells: list[tuple[int, int]]) -> list[tuple[int, int]]:
    # a stacked tail repeats the last cell
    return [c for i, c in enumerate(cells) if i == 0 or c != cells[i - 1]]


def _build_state(
    snakes: list[dict],
    alive: list[bool],
    board: dict,
    turn: int,
    health: Sequence[int],
) -> tuple[BattleSnakeState, list[str]]:
    ids = [s["id"] for s in snakes]
    index = {snake_id: p for p, snake_id in enumerate(ids)}

    def label(snake_id: str | None) -> str | None:
        return f"snake-{index[snake_id]}" if snake_id in index else None

    bodies = [_cells(s["body"]) for s in snakes]
    events = {}
    for p, s in enumerate(snakes):
        event = s.get("elimination_event")
        if event is not None and not alive[p]:
            events[p] = EliminationEvent(
                cause=event["cause"], turn=event["turn"], by=label(event.get("by"))
            )
    food = board["food"]
    lasers = []
    for laser in board.get("lasers", []):
        if laser.get("snake_id") in index and laser.get("origin") is not None:
            lasers.append(
                Laser(
                    snake=index[laser["snake_id"]],
                    origin=(laser["origin"]["x"], laser["origin"]["y"]),
                    direction=Direction(laser["direction"]).action,
                    cells=[(c["x"], c["y"]) for c in laser["cells"]],
                )
            )
    state = BattleSnakeState(
        turn=turn,
        snakes_alive=alive,
        snake_pos={p: _unique(body) for p, body in enumerate(bodies)},
        food_pos=[[f["x"], f["y"]] for f in food],
        snake_health=list(health),
        snake_len=[len(body) for body in bodies],
        food_spawn_turns=[
            f["spawn_turn"] if f.get("spawn_turn") is not None else turn for f in food
        ],
        elimination_events=events or None,
        hazards=[[h["x"], h["y"]] for h in board.get("hazards", [])],
        lasers=lasers,
    )
    return state, ids


def state_from_board(
    game: Game | dict,
    board: dict,
    turn: int,
    snake_ids: Sequence[str] | None = None,
    ec: BattleSnakeEncodingConfig | None = None,
) -> ConvertedState:
    """Convert a whole board, as a replay stores it, into a state of hisss.

    The board must show everything: the living snakes in ``snakes`` and the eliminated snakes in ``dead_snakes``.

    Args:
        game: The ``game`` object of the replay or request.
        board: The board as a dictionary.
        turn: The turn of the board.
        snake_ids: Order of the snakes in the state. By default the living snakes in their order, followed by the
            eliminated snakes.
        ec: Encoding of the observations, see :func:`config_from_game`.

    Returns:
        The configuration, the state and the ids of the snakes.
    """
    all_snakes = {s["id"]: s for s in board["snakes"] + board.get("dead_snakes", [])}
    ids = list(snake_ids) if snake_ids is not None else list(all_snakes)
    if set(ids) != set(all_snakes):
        raise ValueError(
            f"The snake ids {ids} do not match the snakes of the board {list(all_snakes)}"
        )
    snakes = [all_snakes[snake_id] for snake_id in ids]
    alive = [s.get("elimination_event") is None for s in snakes]
    health = [s["health"] if s.get("health") is not None else 0 for s in snakes]
    state, ids = _build_state(snakes, alive, board, turn, health)
    config = config_from_game(game, board["width"], board["height"], len(ids), ec)
    return ConvertedState(config=config, state=state, snake_ids=ids)


@dataclass
class Replay:
    """A replay of a game: the ``game`` object and the whole board of every turn, in the format of the replays of the
    competition.

    To record a game of hisss, create the replay with :meth:`start` and add the board after every step with
    :meth:`add_turn`.

    Example:
        >>> replay = hisss.api.Replay.start(game)
        >>> while not game.is_terminal():
        ...     game.step(actions)
        ...     replay.add_turn(game)
        >>> replay.save("game.replay")
    """

    #: The ``game`` object of the replay.
    game: dict[str, Any]
    #: The board of every turn, as dictionaries in the format of the Battlesnake API.
    boards: list[dict[str, Any]]
    #: Ids of the snakes, in the order of the players of hisss.
    snake_ids: list[str] = field(default_factory=list)
    # names and colors of the snakes for the boards added with add_turn
    _names: list[str] | None = field(default=None, repr=False, compare=False)
    _colors: list[Sequence[int]] | None = field(default=None, repr=False, compare=False)

    @classmethod
    def start(
        cls,
        game: BattleSnakeGame,
        *,
        snake_ids: Sequence[str] | None = None,
        names: Sequence[str] | None = None,
        colors: Sequence[Sequence[int]] | None = None,
        game_id: str | None = None,
        timeout: int = 500,
    ) -> "Replay":
        """Start the replay of a game with its current board.

        Args:
            game: The game.
            snake_ids: Id of each snake, ``snake-0``, ``snake-1``, ... by default.
            names: Name of each snake, ``Snake 0``, ``Snake 1``, ... by default.
            colors: Color of each snake as ``(r, g, b)``.
            game_id: Id of the game, a random id by default.
            timeout: Time for a move in milliseconds, as stored in the ``game`` object.

        Returns:
            The replay with the current board as its first turn.
        """
        ids = (
            list(snake_ids)
            if snake_ids is not None
            else [f"snake-{p}" for p in range(game.num_players)]
        )
        replay = cls(
            game=battlesnake_game_info(game, game_id, timeout),
            boards=[],
            snake_ids=ids,
            _names=list(names) if names is not None else None,
            _colors=list(colors) if colors is not None else None,
        )
        replay.add_turn(game)
        return replay

    def add_turn(self, game: BattleSnakeGame) -> None:
        """Add the current board of a game, usually after every step."""
        self.boards.append(
            battlesnake_board(
                game, snake_ids=self.snake_ids, names=self._names, colors=self._colors
            )
        )

    def __post_init__(self):
        if not self.snake_ids and self.boards:
            first = self.boards[0]
            self.snake_ids = [
                s["id"] for s in first["snakes"] + first.get("dead_snakes", [])
            ]

    def __len__(self) -> int:
        return len(self.boards)

    @property
    def names(self) -> list[str]:
        """Names of the snakes, in the order of the players."""
        snakes = {
            s["id"]: s
            for s in self.boards[0]["snakes"] + self.boards[0].get("dead_snakes", [])
        }
        return [snakes[snake_id].get("name", snake_id) for snake_id in self.snake_ids]

    def state(
        self, turn: int, ec: BattleSnakeEncodingConfig | None = None
    ) -> ConvertedState:
        """The state of a turn."""
        return state_from_board(self.game, self.boards[turn], turn, self.snake_ids, ec)

    def game_at(self, turn: int) -> BattleSnakeGame:
        """A game of hisss in the state of a turn, for example to try other moves."""
        return self.state(turn).to_game()

    def video(self, size: int = 500, fps: float = 5.0, player: int | None = None):
        """A video of the replay, see :class:`~hisss.GameVideo`."""
        from hisss.game.video import GameVideo

        video = GameVideo(size=size, fps=fps, player=player, names=self.names)
        for turn in range(len(self.boards)):
            game = self.game_at(turn)
            video.add_frame(game)
            game.close()
        return video

    def to_dict(self) -> dict[str, Any]:
        return {
            "game": self.game,
            "total_turns": len(self.boards),
            "moves": self.boards,
        }

    def save(self, path: str | Path) -> None:
        """Save the replay as a JSON file."""
        Path(path).write_text(json.dumps(self.to_dict()))


def load_replay(path: str | Path) -> Replay:
    """Load a replay from a JSON file with the keys ``game``, ``total_turns`` and ``moves``.

    Args:
        path: Path of the file.

    Returns:
        The replay.
    """
    data = json.loads(Path(path).read_text())
    return Replay(game=data["game"], boards=data["moves"])
