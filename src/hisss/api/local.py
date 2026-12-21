"""Plays a game between agents on this computer, with the requests and the timing of the competition engine."""

import sys
import time
import traceback
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hisss.api.agent import Agent
from hisss.api.convert import Replay
from hisss.api.types import Direction, parse_request
from hisss.game.battlesnake import BattleSnakeGame, set_seed
from hisss.game.config import BattleSnakeConfig, blackout27_config
from hisss.game.export import _SNAKE_COLORS, battlesnake_request
from hisss.game.state import EliminationEvent
from hisss.game.video import GameVideo

# time for the /start and /end requests in seconds
_START_END_TIMEOUT = 2.0


@dataclass
class GameResult:
    """The result of a game played with :func:`play_api_match`."""

    #: Number of turns played.
    turns: int
    #: Index of the snake that won, None if no snake or several snakes survived.
    winner: int | None
    #: Indices of the snakes alive at the end.
    alive: list[int]
    #: Elimination of each eliminated snake, by index.
    eliminations: dict[int, EliminationEvent]
    #: Name of each snake.
    names: list[str]
    #: The replay of the game, see :class:`~hisss.api.Replay`.
    replay: Replay
    #: The move answered by each snake in every turn, None if it was missing, late or invalid.
    moves: list[dict[int, Direction | None]] = field(default_factory=list)
    #: The video of the game, if it was recorded.
    video: GameVideo | None = None

    def save_replay(self, path: str | Path) -> None:
        """Save the replay of the game as a JSON file."""
        self.replay.save(path)


def _hex_to_rgb(color: str | None) -> tuple[int, int, int] | None:
    if not color or not color.startswith("#") or len(color) != 7:
        return None
    try:
        return int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16)
    except ValueError:
        return None


def _current_direction(body: list[tuple[int, int]]) -> Direction | None:
    """Direction of the last move of a snake, from its neck to its head, as the competition engine determines it."""
    if len(body) < 2:
        return None
    (hx, hy), (nx, ny) = body[0], body[1]
    if hx == nx + 1:
        return Direction.RIGHT
    if hx == nx - 1:
        return Direction.LEFT
    if hy == ny + 1:
        return Direction.UP
    if hy == ny - 1:
        return Direction.DOWN
    # wrapped mode, the snake moved over the edge of the board
    if hx == 0 and nx > 0:
        return Direction.RIGHT
    if nx == 0 and hx > 0:
        return Direction.LEFT
    if hy == 0 and ny > 0:
        return Direction.UP
    if ny == 0 and hy > 0:
        return Direction.DOWN
    return None


def _to_direction(result: Any) -> Direction | None:
    if isinstance(result, tuple):
        result = result[0] if result else None
    try:
        return Direction(result) if result is not None else None
    except ValueError:
        return None


def _call(
    method: Callable, request: dict, timeout: float, name: str, verbose: bool
) -> tuple[Any, float]:
    """Call a method of an agent. The result is None if the call raises an exception or takes too long."""
    start = time.time()
    try:
        result = method(parse_request(request))
    except Exception:
        if verbose:
            traceback.print_exc(file=sys.stderr)
        print(f"Agent {name} raised an exception", file=sys.stderr)
        result = None
    duration = time.time() - start
    if duration > timeout:
        print(
            f"Agent {name} took {duration:.3f}s, more than {timeout:.3f}s",
            file=sys.stderr,
        )
        result = None
    return result, duration


def play_api_match(
    agents: Sequence[Agent],
    config: BattleSnakeConfig | None = None,
    timeout: float = 0.5,
    seed: int | None = None,
    video: bool = False,
    video_size: int = 500,
    max_turns: int | None = None,
    verbose: bool = False,
) -> GameResult:
    """Play a match between agents through the Battlesnake API, as the competition engine runs it.

    This is much slower than :func:`hisss.play`, which plays directly with the simulator, but it tests agents under the
    conditions of the competition.

    Every agent receives exactly the requests that the engine sends: ``/start`` for all snakes in the first turn,
    ``/move`` for every living snake in every turn and ``/end`` when a snake is eliminated or the game ends. A move
    that is missing, invalid or later than ``timeout`` counts as no move, and the snake continues in its current
    direction. Agents can run in this program or as servers, with :class:`~hisss.api.RemoteAgent`.

    Like the engine, an eliminated snake receives its ``/end`` request after the next turn, and all snakes receive an
    ``/end`` request when the game ends. The ``turn`` of an ``/end`` request is the turn before the last step.

    Args:
        agents: One agent for each snake.
        config: Rules of the game, :func:`~hisss.blackout27_config` by default.
        timeout: Time for a move in seconds.
        seed: Seed of the random start positions and food. None for a random game.
        video: Whether to record a video of the game.
        video_size: Width of the board in the video in pixels.
        max_turns: Stop the game after this number of turns. None plays until the game ends.
        verbose: Whether to print the exceptions of the agents.

    Returns:
        The result with the replay and the video of the game.

    Example:
        >>> result = hisss.play_api_match([hisss.HungryAgent(), hisss.RandomAgent()] * 2, video=True)
        >>> result.video
    """
    num_players = len(agents)
    if config is None:
        config = blackout27_config(num_players)
    if config.num_players != num_players:
        raise ValueError(
            f"The config has {config.num_players} snakes, but there are {num_players} agents"
        )
    if seed is not None:
        set_seed(seed)
    game = BattleSnakeGame(config)
    try:
        return _play(game, agents, timeout, video, video_size, max_turns, verbose)
    finally:
        game.close()


def _play(
    game: BattleSnakeGame,
    agents: Sequence[Agent],
    timeout: float,
    video: bool,
    video_size: int,
    max_turns: int | None,
    verbose: bool,
) -> GameResult:
    n = len(agents)
    names = [agent.get_name() for agent in agents]
    colors = [
        _hex_to_rgb(agent.get_color()) or _SNAKE_COLORS[p % len(_SNAKE_COLORS)]
        for p, agent in enumerate(agents)
    ]
    snake_ids = [f"snake-{uuid.uuid4().hex}" for _ in range(n)]
    game_id = f"game-{uuid.uuid4().hex}"
    timeout_ms = int(timeout * 1000)
    latencies: list[str | None] = [None] * n
    restricted = game.cfg.view_radius is not None

    def request(p: int, end_turn: int | None = None) -> dict:
        data = battlesnake_request(
            game,
            p,
            snake_ids=snake_ids,
            names=names,
            colors=colors,
            game_id=game_id,
            timeout=timeout_ms,
        )
        for snake in data["board"]["snakes"] + [data["you"]]:
            snake["latency"] = latencies[snake_ids.index(snake["id"])]
        if end_turn is not None:
            # The engine creates an /end request with the turn before the step, which hides the food that spawned in
            # the step outside the view of the snake.
            data["turn"] = end_turn
            if restricted:
                visible = game.visible_cells(p)
                data["board"]["food"] = [
                    f for f in data["board"]["food"] if visible[f["x"], f["y"]]
                ]
        return data

    recording = GameVideo(size=video_size, names=names) if video else None
    if recording is not None:
        recording.add_frame(game)
    replay = Replay.start(
        game,
        snake_ids=snake_ids,
        names=names,
        colors=colors,
        game_id=game_id,
        timeout=timeout_ms,
    )
    moves: list[dict[int, Direction | None]] = []

    for p, agent in enumerate(agents):
        _call(agent.start, request(p), _START_END_TIMEOUT, names[p], verbose)
    while not game.is_terminal() and (
        max_turns is None or game.turns_played < max_turns
    ):
        turn = game.turns_played
        actions, answers = [], {}
        for p in game.players_at_turn():
            result, duration = _call(
                agents[p].move, request(p), timeout, names[p], verbose
            )
            latencies[p] = str(int(duration * 1000))
            direction = _to_direction(result)
            answers[p] = direction
            if direction is None:
                direction = _current_direction(game.player_pos(p)) or Direction.UP
            actions.append(direction.action)
        moves.append(answers)
        game.step(tuple(actions))
        replay.add_turn(game)
        if recording is not None:
            recording.add_frame(game)
        game_over = game.is_terminal()
        events = game.get_state().elimination_events or {}
        for p, agent in enumerate(agents):
            eliminated_last_turn = p in events and events[p].turn == turn
            if eliminated_last_turn or game_over:
                _call(
                    agent.end,
                    request(p, end_turn=turn),
                    _START_END_TIMEOUT,
                    names[p],
                    verbose,
                )

    if not game.is_terminal():
        # the game was stopped after max_turns, which the engine does not do: every snake gets an /end request
        for p, agent in enumerate(agents):
            _call(agent.end, request(p), _START_END_TIMEOUT, names[p], verbose)
    alive = game.players_alive()
    return GameResult(
        turns=game.turns_played,
        winner=alive[0] if len(alive) == 1 else None,
        alive=alive,
        eliminations=dict(game.get_state().elimination_events or {}),
        names=names,
        replay=replay,
        moves=moves,
        video=recording,
    )
