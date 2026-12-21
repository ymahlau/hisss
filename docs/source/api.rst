API Reference
=============

This page lists every class and function that ``hisss`` exports. Each name links to a page with its full
description.

.. currentmodule:: hisss

Game
----

A ``BattleSnakeGame`` holds the state of a game and performs the steps. The actions of the snakes are the constants
``hisss.UP``, ``hisss.RIGHT``, ``hisss.DOWN`` and ``hisss.LEFT``, which are the integers 0 to 3. ``play`` plays a
whole game, in which every snake chooses its actions with a policy. ``BattleSnakeBatch`` steps and encodes many
games together in C++, in parallel threads.

.. autosummary::
   :toctree: generated

   BattleSnakeGame
   BattleSnakeBatch
   set_seed
   play
   random_policy
   PlayResult

Configuration
-------------

A ``BattleSnakeConfig`` describes a game: the size of the board, the number of snakes, the food, the game mode and
the observations. The functions return the configurations of the most common game modes.

.. autosummary::
   :toctree: generated

   BattleSnakeConfig
   duel_config
   standard_config
   restricted_duel_config
   restricted_standard_config
   blackout27_config

Observations
------------

An observation is an array with several layers, for example the food or the bodies of the snakes. The encoding
configuration selects these layers.

.. autosummary::
   :toctree: generated

   BattleSnakeEncodingConfig
   encoding_layer_indices

Rewards
-------

A reward configuration decides which reward a snake gets in a step, for example for a win or a kill.

.. autosummary::
   :toctree: generated

   BattleSnakeRewardConfig
   StandardBattleSnakeRewardConfig
   KillBattleSnakeRewardConfig

State and Export
----------------

A state holds all information about a game at one point in time. It can be saved and loaded into a game again. The
export converts a game into the JSON format of the Battlesnake API.

.. autosummary::
   :toctree: generated

   BattleSnakeState
   EliminationEvent
   Laser
   to_battlesnake_json
   battlesnake_request
   battlesnake_board

Drawing and Videos
------------------

These classes and functions draw the board of a game as an SVG image and record a game as a video.

.. autosummary::
   :toctree: generated

   draw_game
   BoardImage
   GameVideo

Equilibria
----------

A Nash equilibrium is a strategy for every snake, such that no snake can do better by changing only its own strategy.

.. autosummary::
   :toctree: generated

   calculate_nash_equilibrium

Battlesnake API
---------------

.. currentmodule:: hisss.api

The module ``hisss.api`` plays Battlesnake through the Battlesnake API, as in the Battlesnake Blackout competition. An
``Agent`` receives a ``Request`` and returns a ``Direction``. It runs as a server with ``serve`` and plays local games
with ``play_api_match``, exactly as the competition engine runs them. The most important names are also available directly
from ``hisss``: ``Agent``, ``Direction``, ``RandomAgent``, ``HungryAgent``, ``play_api_match``, ``serve``, ``AgentServer``,
``RemoteAgent``, ``parse_request`` and ``load_replay``.

.. autosummary::
   :toctree: generated

   Agent
   Direction
   parse_request
   Request
   Game
   Ruleset
   Settings
   Board
   Snake
   Food
   Point
   Laser
   serve
   AgentServer
   RemoteAgent
   play_api_match
   GameResult
   RandomAgent
   HungryAgent
   obstacle_map
   safe_directions
   vision_mask
   a_star

``config_from_game`` creates the configuration of hisss with the rules of a request, for example to simulate an
estimate of the current state. Replays store the whole board of every turn and can be restored as games of hisss.

.. autosummary::
   :toctree: generated

   state_from_board
   config_from_game
   ConvertedState
   load_replay
   Replay
