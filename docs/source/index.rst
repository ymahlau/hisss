.. image:: _static/hisss_cover.jpg
   :alt: The hisss cover image
   :width: 100%
   :align: center

Hisss: High-Speed Snake Simulator 🐍
====================================

Hisss is a very fast simulator for the game of `Battlesnake <https://play.battlesnake.com>`_.
In Battlesnake, several snakes move on a grid at the same time. A snake grows when it eats food and loses when it
hits a wall, another snake or runs out of health. The game logic of hisss is written in C++, and Python bindings make
it easy to use. Hisss is made for reinforcement learning and game-theoretic search, where millions of game steps are
necessary.

Key Features
------------

- **High Performance**: The game logic runs in C++, a step of the game takes only a few microseconds
- **All Game Modes**: Standard, Wrapped, Royale, Constrictor, the Restricted mode with a limited view radius and the
  Laser mode
- **Observations for Neural Networks**: Configurable observation arrays with symmetries for data augmentation
- **Beautiful Rendering**: Draw a board as an SVG image, also from the view of a single snake, and record a game as
  a video
- **Strategy Utilities**: A solver for Nash equilibria of the simultaneous moves
- **Battlesnake API**: Run an agent as a server of the Battlesnake API, play local games exactly like the competition
  engine, and load replays as games of hisss

Installation
------------

Install ``hisss`` using pip, which installs pre-compiled binaries:

.. code-block:: bash

   pip install hisss

To change the code of hisss, clone the repository and install it in editable mode. This compiles the C++ code, so
you need a C++ compiler such as ``g++``:

.. code-block:: bash

   git clone https://github.com/ymahlau/hisss
   cd hisss
   pip install -e ".[dev]"

Usage
-----

In the example below, two snakes play a duel on an 11x11 board with random moves until the game ends.

.. code-block:: python

   import random

   import hisss

   game = hisss.BattleSnakeGame(hisss.duel_config())
   while not game.is_terminal():
       # one action for every snake that is alive: UP, RIGHT, DOWN or LEFT
       actions = tuple(random.choice(game.available_actions(p)) for p in game.players_at_turn())
       rewards, done, info = game.step(actions)
   print(game.turns_played, rewards)
   game.draw().save("board.svg")
   game.close()

The :doc:`quickstart` explains the game, the observations for neural networks and the drawing of a board step by
step. The tutorials about the :doc:`game modes <modes/index>` and the :doc:`advanced topics <advanced/index>`, among them
:doc:`reinforcement learning <advanced/reinforcement_learning>`, explain the other features. For the Battlesnake
Blackout competition, the tutorial :doc:`Building an Agent <competition/agent>` shows how to write, test and run an
agent.

Citation
--------

Hisss was developed for `Albatross <https://github.com/ymahlau/albatross>`_. If you find hisss helpful for your
work, please consider citing:

.. code-block:: bibtex

   @inproceedings{mahlau_albatross_24,
     author = {Yannik Mahlau and Frederik Schubert and Bodo Rosenhahn},
     title = {Mastering Zero-Shot Interactions in Cooperative and Competitive Simultaneous Games},
     booktitle = {Proceedings of the 41st International Conference on Machine Learning (ICML)},
     year = {2024},
     month = jul
   }


License
-------

Hisss is licensed under the `MIT License <https://github.com/ymahlau/hisss/blob/main/LICENSE>`_.

.. toctree::
   :maxdepth: 1
   :hidden:

   quickstart
   modes/index
   competition/index
   advanced/index
   api
   contributing
