"""Exports a game in the JSON format of the Battlesnake API.

:func:`to_battlesnake_json` and :func:`battlesnake_request` create the request that a snake receives, from its own
view. :func:`battlesnake_board` exports the whole board with the eliminated snakes, as a replay stores every turn.
"""

import json
import uuid
from collections.abc import Callable, Sequence

import numpy as np

from hisss.game.battlesnake import BattleSnakeGame

_SNAKE_COLORS = [
    (255, 0, 0),
    (0, 255, 0),
    (0, 0, 255),
    (255, 255, 0),
    (255, 0, 255),
    (0, 255, 255),
    (255, 128, 0),
    (128, 0, 255),
]

_DIRECTION_NAMES = ["up", "right", "down", "left"]

_HIDDEN = {"x": -1, "y": -1}


def _ruleset_name(cfg) -> str:
    if cfg.constrictor:
        return "wrapped_constrictor" if cfg.wrapped else "constrictor"
    if cfg.royale:
        return "wrapped_royale" if cfg.wrapped else "royal"
    if cfg.wrapped:
        return "wrapped"
    return "standard"


def _map_name(cfg) -> str:
    if cfg.royale:
        return "royale"
    return "standard"


def _pos(x, y) -> dict:
    return {"x": int(x), "y": int(y)}


class _Exporter:
    """Converts the parts of a game into the JSON objects of the Battlesnake API."""

    def __init__(
        self,
        game: BattleSnakeGame,
        snake_ids: Sequence[str] | None,
        names: Sequence[str] | None,
        colors: Sequence[Sequence[int]] | None,
    ):
        if game.is_closed:
            raise ValueError("Cannot serialize a closed game")
        n = game.num_players
        for name, values in [
            ("snake_ids", snake_ids),
            ("names", names),
            ("colors", colors),
        ]:
            if values is not None and len(values) != n:
                raise ValueError(f"Expected {n} {name}, got {len(values)}")
        self.game = game
        self.cfg = game.cfg
        self.ids = (
            list(snake_ids)
            if snake_ids is not None
            else [f"snake-{p}" for p in range(n)]
        )
        self.names = (
            list(names) if names is not None else [f"Snake {p}" for p in range(n)]
        )
        self.colors = (
            [list(c) for c in colors]
            if colors is not None
            else [list(_SNAKE_COLORS[p % len(_SNAKE_COLORS)]) for p in range(n)]
        )
        self.state = game.get_state()
        self.healths = game.player_healths()
        self.lengths = game.player_lengths()

    def snake_id(self, label: str | None) -> str | None:
        """Id of a snake from the label ``snake-<index>`` of hisss."""
        if label is None:
            return None
        return self.ids[int(label.split("-")[1])]

    def full_body(self, p: int) -> list[tuple[int, int]]:
        # stacked tail segments are exported explicitly (as in the Battlesnake API)
        body = [(int(x), int(y)) for x, y in self.game.player_pos(p)]
        if body and int(self.lengths[p]) > len(body):
            body += [body[-1]] * (int(self.lengths[p]) - len(body))
        return body

    def elimination_event(self, p: int) -> dict | None:
        events = self.state.elimination_events
        if self.game.is_player_alive(p) or not events or p not in events:
            return None
        event = events[p]
        return {"cause": event.cause, "turn": event.turn, "by": self.snake_id(event.by)}

    def snake(self, p: int, visible: Callable[[int, int], bool] | None = None) -> dict:
        """A snake. If ``visible`` is given, the hidden parts of its body are hidden."""
        body = self.full_body(p)
        if visible is not None:
            # visible body parts, collections of hidden parts are summarized by a single dummy position
            body_list = []
            for i, (x, y) in enumerate(body):
                if visible(x, y):
                    body_list.append(_pos(x, y))
                elif i == 0 or visible(*body[i - 1]):
                    body_list.append(dict(_HIDDEN))
            if not body_list:
                body_list.append(dict(_HIDDEN))
            health = None  # health would reveal the length of the snake
            head = body_list[0] if body_list[0] != _HIDDEN else None
        else:
            body_list = [_pos(x, y) for x, y in body]
            health = int(self.healths[p])
            head = body_list[0] if body_list else None
        return {
            "id": self.ids[p],
            "name": self.names[p],
            "health": health,
            "latency": "0",
            "body": body_list,
            "length": len(body_list),
            "elimination_event": self.elimination_event(p),
            "head": head,
            "shout": "",
            "squad": None,
            "customizations": {
                "color": self.colors[p],
                "head": "default",
                "tail": "default",
            },
        }

    def board(
        self, viewer: int | None, include_eliminated: bool, dead_snakes: bool
    ) -> dict:
        """The board, from the view of the snake ``viewer`` or completely if it is None."""
        game, cfg = self.game, self.cfg
        restricted = viewer is not None and cfg.view_radius is not None
        visible_cells = (
            game.visible_cells(viewer) if restricted and viewer is not None else None
        )

        def visible(x: int, y: int) -> bool:
            if visible_cells is None:
                return True
            return 0 <= x < cfg.w and 0 <= y < cfg.h and bool(visible_cells[x, y])

        # food: in the restricted view, newly spawned food is visible to all snakes for one turn
        spawn_turns = game.food_spawn_turns()
        food_list = [
            {"x": int(x), "y": int(y), "spawn_turn": int(spawn_turns[i])}
            for i, (x, y) in enumerate(game.food_pos())
            if visible(int(x), int(y)) or spawn_turns[i] == game.turns_played
        ]
        hazards_list = [
            _pos(x, y)
            for x, y in np.argwhere(game.get_hazards())
            if visible(int(x), int(y))
        ]
        snakes_list = []
        for p in range(game.num_players):
            if game.is_player_alive(p):
                hide = restricted and p != viewer
                snakes_list.append(self.snake(p, visible if hide else None))
            elif include_eliminated:
                snakes_list.append(self.snake(p))
        board = {
            "height": int(cfg.h),
            "width": int(cfg.w),
            "food": food_list,
            "hazards": hazards_list,
            "snakes": snakes_list,
        }
        # laser mode: in the restricted view only the visible part of the lasers is exported. The shooter, origin and
        # direction are only revealed if the origin is visible.
        lasers_list = []
        for laser in game.lasers():
            cells = [_pos(x, y) for x, y in laser.cells if visible(x, y)]
            origin_visible = visible(*laser.origin)
            if restricted and not origin_visible and not cells:
                continue
            lasers_list.append(
                {
                    "snake_id": self.ids[laser.snake] if origin_visible else None,
                    "origin": _pos(*laser.origin) if origin_visible else None,
                    "direction": _DIRECTION_NAMES[laser.direction]
                    if origin_visible
                    else None,
                    "cells": cells,
                }
            )
        if lasers_list:
            board["lasers"] = lasers_list
        if dead_snakes:
            board["dead_snakes"] = [
                self.snake(p)
                for p in range(game.num_players)
                if not game.is_player_alive(p)
            ]
        return board


def battlesnake_game_info(
    game: BattleSnakeGame, game_id: str | None = None, timeout: int = 500
) -> dict:
    """The ``game`` object of the Battlesnake API: id, ruleset with its settings and the time for a move.

    Args:
        game: The game.
        game_id: Id of the game, a random id by default.
        timeout: Time for a move in milliseconds.

    Returns:
        The ``game`` object as a dictionary.
    """
    cfg = game.cfg
    view_radius = cfg.view_radius
    return {
        "id": game_id if game_id is not None else str(uuid.uuid4()),
        "ruleset": {
            "name": _ruleset_name(cfg),
            "version": "v1.0.0",
            "settings": {
                "foodSpawnChance": cfg.food_spawn_chance,
                "minimumFood": cfg.min_food,
                "hazardDamagePerTurn": cfg.hazard_damage,
                "royale": {"shrinkEveryNTurns": cfg.shrink_n_turns},
                "squad": {
                    "allowBodyCollisions": True,
                    "sharedElimination": True,
                    "sharedHealth": True,
                    "sharedLength": True,
                },
                "viewRadius": view_radius if view_radius is not None else -1,
                "laser": {
                    "enabled": cfg.laser,
                    "bodyDamage": cfg.laser_body_damage,
                    "headDamage": cfg.laser_head_damage,
                },
            },
        },
        "map": _map_name(cfg),
        "source": "hisss",
        "timeout": timeout,
    }


def battlesnake_request(
    game: BattleSnakeGame,
    player: int,
    include_eliminated: bool = False,
    *,
    snake_ids: Sequence[str] | None = None,
    names: Sequence[str] | None = None,
    colors: Sequence[Sequence[int]] | None = None,
    game_id: str | None = None,
    timeout: int = 500,
) -> dict:
    """The request of the Battlesnake API that a snake receives, as a dictionary. See :func:`to_battlesnake_json`."""
    exporter = _Exporter(game, snake_ids, names, colors)
    return {
        "game": battlesnake_game_info(game, game_id, timeout),
        "turn": game.turns_played,
        "board": exporter.board(player, include_eliminated, dead_snakes=False),
        "you": exporter.snake(player),
    }


def to_battlesnake_json(
    game: BattleSnakeGame,
    player: int,
    include_eliminated: bool = False,
    *,
    snake_ids: Sequence[str] | None = None,
    names: Sequence[str] | None = None,
    colors: Sequence[Sequence[int]] | None = None,
    game_id: str | None = None,
    timeout: int = 500,
) -> str:
    """Serialize a BattleSnakeGame state to a Battlesnake API-compatible JSON string.

    The format matches the ``/move`` request of the Battlesnake API, including some extensions
    (food spawn turns, elimination events, lasers and the restricted view).

    Args:
        game: The game instance to serialize.
        player: Zero-based index of the player whose perspective to use as ``"you"``.
        include_eliminated: When ``True``, dead snakes are included in ``board.snakes``.
            Their ``"elimination_event"`` describes how they died.
        snake_ids: Id of each snake, ``snake-0``, ``snake-1``, ... by default.
        names: Name of each snake, ``Snake 0``, ``Snake 1``, ... by default.
        colors: Color of each snake as ``(r, g, b)``.
        game_id: Id of the game, a random id by default.
        timeout: Time for a move in milliseconds.

    Returns:
        JSON string matching the Battlesnake API ``/move`` request body format.

    Raises:
        ValueError: If the game is closed.
    """
    return json.dumps(
        battlesnake_request(
            game,
            player,
            include_eliminated,
            snake_ids=snake_ids,
            names=names,
            colors=colors,
            game_id=game_id,
            timeout=timeout,
        )
    )


def battlesnake_board(
    game: BattleSnakeGame,
    *,
    snake_ids: Sequence[str] | None = None,
    names: Sequence[str] | None = None,
    colors: Sequence[Sequence[int]] | None = None,
) -> dict:
    """The whole board in the JSON format of the Battlesnake API, without a restricted view.

    The living snakes are in ``snakes`` and the eliminated snakes in ``dead_snakes``, as a replay stores every turn.

    Args:
        game: The game.
        snake_ids: Id of each snake, ``snake-0``, ``snake-1``, ... by default.
        names: Name of each snake, ``Snake 0``, ``Snake 1``, ... by default.
        colors: Color of each snake as ``(r, g, b)``.

    Returns:
        The board as a dictionary.
    """
    exporter = _Exporter(game, snake_ids, names, colors)
    return exporter.board(None, include_eliminated=False, dead_snakes=True)
