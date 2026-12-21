"""Play Battlesnake through the Battlesnake API, as in the Battlesnake Blackout competition.

The most important names are also available directly from ``hisss``, for example ``hisss.Agent``, ``hisss.play_api_match``
and ``hisss.HungryAgent``.

* :class:`Agent` is the interface of an agent, and :func:`parse_request` converts a request into typed objects.
* :func:`serve` runs an agent as a server, and :class:`RemoteAgent` plays through a server.
* :func:`play_api_match` plays a game between agents on this computer, as the competition engine runs it.
* :class:`RandomAgent` and :class:`HungryAgent` are simple opponents and templates. Their helper functions
  :func:`obstacle_map`, :func:`safe_directions`, :func:`vision_mask` and :func:`a_star` are useful for other agents.
* :func:`config_from_game` converts the rules of a request into a configuration of hisss, and :func:`load_replay`
  loads a replay, whose turns can be restored as games of hisss.
"""

from hisss.api.agent import Agent
from hisss.api.baselines import (
    HungryAgent,
    RandomAgent,
    a_star,
    obstacle_map,
    safe_directions,
    vision_mask,
)
from hisss.api.convert import (
    ConvertedState,
    Replay,
    config_from_game,
    load_replay,
    state_from_board,
)
from hisss.api.local import GameResult, play_api_match
from hisss.api.remote import RemoteAgent
from hisss.api.server import AgentServer, serve
from hisss.api.types import (
    Board,
    Direction,
    Food,
    Game,
    Laser,
    Point,
    Request,
    Ruleset,
    Settings,
    Snake,
    parse_board,
    parse_game,
    parse_request,
)

__all__ = [
    "Agent",
    "AgentServer",
    "Board",
    "ConvertedState",
    "Direction",
    "Food",
    "Game",
    "GameResult",
    "HungryAgent",
    "Laser",
    "Point",
    "RandomAgent",
    "RemoteAgent",
    "Replay",
    "Request",
    "Ruleset",
    "Settings",
    "Snake",
    "a_star",
    "config_from_game",
    "load_replay",
    "obstacle_map",
    "parse_board",
    "parse_game",
    "parse_request",
    "play_api_match",
    "safe_directions",
    "serve",
    "state_from_board",
    "vision_mask",
]
