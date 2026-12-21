"""Two simple agents, as opponents for local games and as templates for your own agent.

Adapted from the Battlesnake Blackout starter kit, Copyright (c) 2026 Lukas Berg, MIT License.

* :class:`RandomAgent` chooses a random move that does not run into a wall or a visible body.
* :class:`HungryAgent` remembers the food it has seen and moves to the closest one with an A* search. Without
  reachable food it follows its own tail, and as a last resort it moves randomly.
"""

import heapq
import random
from dataclasses import dataclass

import numpy as np

from hisss.api.agent import Agent
from hisss.api.types import Direction, Food, Point, Request


def obstacle_map(request: Request) -> np.ndarray:
    """Cells blocked by the visible body parts of all snakes, without their tails, which move away in the next turn.

    Returns:
        Boolean array of shape ``(height, width)``, indexed as ``[y, x]``.
    """
    board = request.board
    obstacles = np.zeros((board.height, board.width), dtype=bool)
    for snake in board.snakes:
        for part in snake.body[:-1]:
            if part is None:
                continue  # a hidden run of parts, which can be many parts long
            obstacles[part.y, part.x] = True
    return obstacles


def vision_mask(width: int, height: int, center: Point, radius: int) -> np.ndarray:
    """Cells within a Manhattan distance of ``radius`` around ``center``, indexed as ``[y, x]``."""
    y, x = np.ogrid[:height, :width]
    return abs(x - center.x) + abs(y - center.y) <= radius


def safe_directions(request: Request, obstacles: np.ndarray) -> list[Direction]:
    """Moves that do not run into a wall or an obstacle."""
    head = request.you.head
    assert head is not None
    result = []
    for d in Direction:
        x, y = head.x + d.dx, head.y + d.dy
        if (
            0 <= x < request.board.width
            and 0 <= y < request.board.height
            and not obstacles[y, x]
        ):
            result.append(d)
    return result


class RandomAgent(Agent):
    """Chooses a random move that does not run into a wall or a visible body."""

    def get_name(self) -> str:
        return "Mr. Unpredictable"

    def get_color(self) -> str:
        return "#32CD32"

    def get_author(self) -> str:
        return "Chaos Itself"

    def move(self, request: Request) -> Direction:
        options = safe_directions(request, obstacle_map(request))
        return random.choice(options) if options else Direction.UP


@dataclass
class _Memory:
    possible_food: list[Food]


class HungryAgent(Agent):
    """Moves to the closest known food. It remembers food outside of its view until it sees that the food is gone."""

    def __init__(self):
        # memory of every snake that this agent plays, by game and snake
        self.memory: dict[tuple[str, str], _Memory] = {}

    def get_name(self) -> str:
        return "Hungry Caterpillar"

    def get_color(self) -> str:
        return "#FFC13C"

    def get_author(self) -> str:
        return "Gluttony"

    def start(self, request: Request) -> None:
        self.memory[(request.game.id, request.you.id)] = _Memory(possible_food=[])

    def move(self, request: Request) -> Direction:
        memory = self.memory.setdefault((request.game.id, request.you.id), _Memory([]))
        head = request.you.head
        assert head is not None
        board = request.board
        radius = request.game.ruleset.settings.view_radius
        if radius is None:
            radius = board.width + board.height
        visible = vision_mask(board.width, board.height, head, radius)
        # forget remembered food in the view, the visible food is added again
        food = [f for f in memory.possible_food if not visible[f.y, f.x]]
        food += [f for f in board.food if f not in food]
        memory.possible_food = food

        obstacles = obstacle_map(request)
        best, best_length = None, float("inf")
        for f in food:
            direction, length = _first_step(obstacles, head, f)
            if direction is not None and length < best_length:
                best, best_length = direction, length
        # first fallback: follow the own tail
        if best is None:
            tail = request.you.body[-1]
            assert tail is not None
            best, _ = _first_step(obstacles, head, tail)
        # second fallback: a random move that does not run into anything
        if best is None:
            options = safe_directions(request, obstacles)
            best = random.choice(options) if options else Direction.UP
        return best

    def end(self, request: Request) -> None:
        self.memory.pop((request.game.id, request.you.id), None)


def _first_step(
    grid: np.ndarray, start: Point, goal: Point
) -> tuple[Direction | None, float]:
    """First move and length of the shortest path from start to goal, or (None, inf) without a path."""
    path = a_star(grid, (start.y, start.x), (goal.y, goal.x))
    if path is None or len(path) < 2:
        return None, float("inf")
    y, x = path[1]
    return Direction.from_delta((x - start.x, y - start.y)), len(path)


def a_star(
    grid: np.ndarray, start: tuple[int, int], goal: tuple[int, int]
) -> list[tuple[int, int]] | None:
    """Shortest path on a grid of obstacles from ``start`` to ``goal``, both as ``(row, column)``.

    Returns:
        The cells of the path including start and goal, or None if there is no path.
    """
    h, w = grid.shape
    open_set: list[tuple[int, tuple[int, int]]] = [(0, start)]
    g_score = {start: 0}
    came_from: dict[tuple[int, int], tuple[int, int]] = {}
    while open_set:
        _, current = heapq.heappop(open_set)
        if current == goal:
            path = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            return path[::-1]
        r, c = current
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and not grid[nr, nc]:
                neighbor, new_g = (nr, nc), g_score[current] + 1
                if new_g < g_score.get(neighbor, h * w + 1):
                    came_from[neighbor] = current
                    g_score[neighbor] = new_g
                    f_score = new_g + abs(nr - goal[0]) + abs(nc - goal[1])
                    heapq.heappush(open_set, (f_score, neighbor))
    return None
