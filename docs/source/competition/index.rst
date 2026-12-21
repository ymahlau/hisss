Blackout Competition
====================

The Battlesnake Blackout competition combines a restricted view and lasers on a board of 15x15 cells, see the
:doc:`rules`. Every agent runs as a web server and receives the view of its snake as a request of
the Battlesnake API. The module :mod:`hisss.api` contains everything to build, test and run such an agent.

.. grid:: 1 2 3 3
   :gutter: 3

   .. grid-item-card:: Game Rules
      :link: rules
      :link-type: doc
      :img-top: ../_static/previews/rules.svg
      :class-card: hisss-tile

      The rules of Blackout 2027: a restricted view and lasers on a board of 15x15 cells.

   .. grid-item-card:: Building an Agent
      :link: agent
      :link-type: doc
      :img-top: ../_static/previews/agent.png
      :class-card: hisss-tile

      Write an agent, test it in local matches, run it as a server and look ahead with hisss.

.. toctree::
   :maxdepth: 1
   :hidden:

   rules
   agent
