import json
import uuid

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


def to_battlesnake_json(
    game: BattleSnakeGame, player: int, include_eliminated: bool = False
) -> str:
    """Serialize a BattleSnakeGame state to a Battlesnake API-compatible JSON string.

    The format matches the ``/move`` request of the Battlesnake API, including some extensions
    (food spawn turns, elimination events, lasers and the restricted view).

    Args:
        game: The game instance to serialize.
        player: Zero-based index of the player whose perspective to use as ``"you"``.
        include_eliminated: When ``True``, dead snakes are included in ``board.snakes``.
            Their ``"elimination_event"`` describes how they died.

    Returns:
        JSON string matching the Battlesnake API ``/move`` request body format.

    Raises:
        ValueError: If the game is closed.
    """
    if game.is_closed:
        raise ValueError("Cannot serialize a closed game")

    cfg = game.cfg
    view_radius = cfg.view_radius
    restricted = view_radius is not None
    visible = game.visible_cells(player)

    def _visible(x: int, y: int) -> bool:
        if not restricted:
            return True
        return 0 <= x < cfg.w and 0 <= y < cfg.h and bool(visible[x, y])

    game_section = {
        "id": str(uuid.uuid4()),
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
        "timeout": 500,
    }

    # food: in the restricted view, newly spawned food is visible to all snakes for one turn
    food_arr = game.food_pos()  # shape (n, 2), rows are [x, y]
    spawn_turns = game.food_spawn_turns()
    food_list = [
        {"x": int(row[0]), "y": int(row[1]), "spawn_turn": int(spawn_turns[i])}
        for i, row in enumerate(food_arr)
        if _visible(int(row[0]), int(row[1])) or spawn_turns[i] == game.turns_played
    ]

    hazard_coords = np.argwhere(game.get_hazards())
    hazards_list = [_pos(x, y) for x, y in hazard_coords if _visible(int(x), int(y))]

    healths = game.player_healths()
    lengths = game.player_lengths()
    _state = game.get_state()

    def _full_body(p: int) -> list[tuple[int, int]]:
        # stacked tail segments are exported explicitly (as in the Battlesnake API)
        body = [(int(x), int(y)) for x, y in game.player_pos(p)]
        if body and int(lengths[p]) > len(body):
            body += [body[-1]] * (int(lengths[p]) - len(body))
        return body

    def _elimination_event(p: int) -> dict | None:
        if game.is_player_alive(p) or not _state.elimination_events:
            return None
        ev = _state.elimination_events.get(p)
        if ev is None:
            return None
        return {"cause": ev.cause, "turn": ev.turn, "by": ev.by}

    def _make_snake(p: int, hide: bool) -> dict:
        body = _full_body(p)
        if hide:
            # visible body parts, collections of hidden parts are summarized by a single dummy position
            body_list = []
            for i, (x, y) in enumerate(body):
                if _visible(x, y):
                    body_list.append(_pos(x, y))
                elif i == 0 or _visible(*body[i - 1]):
                    body_list.append(dict(_HIDDEN))
            if not body_list:
                body_list.append(dict(_HIDDEN))
            health = None  # health would reveal the length of the snake
            head = body_list[0] if body_list[0] != _HIDDEN else None
        else:
            body_list = [_pos(x, y) for x, y in body]
            health = int(healths[p])
            head = body_list[0] if body_list else None
        return {
            "id": f"snake-{p}",
            "name": f"Snake {p}",
            "health": health,
            "latency": "0",
            "body": body_list,
            "length": len(body_list),
            "elimination_event": _elimination_event(p),
            "head": head,
            "shout": "",
            "squad": None,
            "customizations": {
                "color": list(_SNAKE_COLORS[p % len(_SNAKE_COLORS)]),
                "head": "default",
                "tail": "default",
            },
        }

    snakes_list = []
    for p in range(game.num_players):
        if game.is_player_alive(p):
            snakes_list.append(_make_snake(p, hide=restricted and p != player))
        elif include_eliminated:
            snakes_list.append(_make_snake(p, hide=False))

    board_section = {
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
        cells = [_pos(x, y) for x, y in laser.cells if _visible(x, y)]
        origin_visible = _visible(*laser.origin)
        if restricted and not origin_visible and not cells:
            continue
        lasers_list.append(
            {
                "snake_id": f"snake-{laser.snake}" if origin_visible else None,
                "origin": _pos(*laser.origin) if origin_visible else None,
                "direction": _DIRECTION_NAMES[laser.direction]
                if origin_visible
                else None,
                "cells": cells,
            }
        )
    if lasers_list:
        board_section["lasers"] = lasers_list

    return json.dumps(
        {
            "game": game_section,
            "turn": game.turns_played,
            "board": board_section,
            "you": _make_snake(player, hide=False),
        }
    )
