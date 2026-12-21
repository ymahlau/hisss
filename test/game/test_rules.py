"""
Tests for the game rules: order of operations, eliminations, food spawning, constrictor, initial placement and royale.
"""

import unittest

import numpy as np

from hisss.game.battlesnake import DOWN, LEFT, RIGHT, UP, BattleSnakeGame
from hisss.game.config import BattleSnakeConfig


def _game(snake_pos, food_pos=None, health=None, snake_len=None, w=11, h=11, **kwargs):
    n = len(snake_pos)
    gc = BattleSnakeConfig(
        w=w,
        h=h,
        num_players=n,
        min_food=kwargs.pop("min_food", 0),
        food_spawn_chance=kwargs.pop("food_spawn_chance", 0),
        init_snake_pos=snake_pos,
        init_food_pos=food_pos or [],
        init_snake_len=snake_len or [max(3, len(snake_pos[i])) for i in range(n)],
        init_snake_health=health,
        all_actions_legal=True,
        **kwargs,
    )
    return BattleSnakeGame(gc)


def _events(game: BattleSnakeGame) -> dict:
    events = game.get_state().elimination_events or {}
    return {i: (ev.cause, ev.turn, ev.by) for i, ev in events.items()}


class TestEliminationOrder(unittest.TestCase):
    def test_starving_snake_body_does_not_kill(self):
        # snake 0 starves in this turn, snake 1 moves into its body and survives
        game = _game(
            {0: [[3, 3], [3, 2], [3, 1]], 1: [[2, 2], [1, 2], [0, 2]]}, health=[1, 50]
        )
        game.step((UP, RIGHT))
        self.assertEqual({0: ("out-of-health", 1, None)}, _events(game))
        self.assertEqual([1], game.players_alive())
        game.close()

    def test_starving_snake_loses_head_to_head(self):
        # snake 0 is longer, but starves. Snake 1 survives the head-to-head collision
        game = _game(
            {0: [[4, 5], [3, 5], [2, 5], [1, 5]], 1: [[6, 5], [7, 5], [8, 5]]},
            health=[1, 50],
        )
        game.step((RIGHT, LEFT))
        self.assertEqual({0: ("out-of-health", 1, None)}, _events(game))
        game.close()

    def test_wall_snake_body_does_not_kill(self):
        # snake 0 moves out of bounds, snake 1 moves into its body and survives
        game = _game({0: [[0, 3], [1, 3], [2, 3]], 1: [[1, 4], [1, 5], [1, 6]]})
        game.step((LEFT, DOWN))
        self.assertEqual({0: ("wall-collision", 1, None)}, _events(game))
        self.assertEqual([1], game.players_alive())
        game.close()

    def test_hazard_elimination(self):
        # snake 0 is eliminated by the hazard before the collision checks, snake 1 moves into its body and survives
        game = _game(
            {0: [[3, 3], [3, 2], [3, 1]], 1: [[2, 2], [1, 2], [0, 2]]},
            health=[10, 50],
            init_hazards=[[3, 4]],
            hazard_damage=14,
        )
        game.step((UP, RIGHT))
        self.assertEqual({0: ("hazard", 1, None)}, _events(game))
        self.assertEqual([1], game.players_alive())
        game.close()

    def test_food_protects_from_hazard(self):
        game = _game(
            {0: [[3, 3], [3, 2], [3, 1]], 1: [[8, 8]]},
            food_pos=[[3, 4]],
            health=[10, 50],
            init_hazards=[[3, 4]],
        )
        game.step((UP, UP))
        self.assertEqual([100, 49], game.player_healths())
        game.close()

    def test_hazard_damage_without_royale(self):
        game = _game(
            {0: [[3, 3]], 1: [[8, 8]]}, init_hazards=[[3, 4]], hazard_damage=20
        )
        game.step((UP, UP))
        self.assertEqual([79, 99], game.player_healths())
        game.close()

    def test_self_collision_by_self(self):
        game = _game({0: [[3, 3], [3, 2], [3, 1]], 1: [[8, 8]]})
        game.step((DOWN, UP))
        self.assertEqual({0: ("snake-self-collision", 1, "snake-0")}, _events(game))
        game.close()

    def test_head_to_head_attribution_by_length(self):
        # three snakes meet at (5, 5). The elimination is attributed to the shortest snake that wins.
        game = _game(
            {
                0: [[5, 4], [5, 3], [5, 2], [5, 1], [5, 0]],  # length 5
                1: [[4, 5], [3, 5], [2, 5]],  # length 3
                2: [[6, 5], [7, 5], [8, 5], [9, 5]],  # length 4
            }
        )
        game.step((UP, RIGHT, LEFT))
        self.assertEqual(
            {1: ("head-collision", 1, "snake-2"), 2: ("head-collision", 1, "snake-0")},
            _events(game),
        )
        game.close()

    def test_body_collision_before_head_to_head(self):
        # snake 1 moves into the body of snake 0 and meets the (longer) head of snake 2 at the same time
        game = _game(
            {
                0: [[5, 6], [5, 5], [5, 4], [5, 3]],
                1: [[4, 5], [3, 5], [2, 5]],
                2: [[6, 5], [7, 5], [8, 5], [9, 5], [10, 5]],
            }
        )
        game.step((UP, RIGHT, LEFT))
        events = _events(game)
        self.assertEqual(("snake-collision", 1, "snake-0"), events[1])
        self.assertEqual(("snake-collision", 1, "snake-0"), events[2])
        game.close()


class TestFoodSpawning(unittest.TestCase):
    def test_minimum_food_without_extra_roll(self):
        # snake 0 eats one of the three food. Below the minimum, exactly the missing food is spawned (no additional
        # roll, even with a spawn chance of 100)
        for _ in range(20):
            game = _game(
                {0: [[1, 1]], 1: [[9, 9]]},
                min_food=3,
                food_pos=[[1, 2], [6, 6], [7, 7]],
                food_spawn_chance=100,
            )
            game.step((UP, UP))
            self.assertEqual(3, game.num_food())
            game.close()

    def test_no_food_next_to_heads(self):
        found = set()
        for _ in range(50):
            game = _game(
                {0: [[1, 1]]},
                w=3,
                h=3,
                min_food=1,
                food_pos=[[0, 0]],
                snake_len=[1],
                food_spawn_chance=100,
            )
            game.step((UP,))  # eats nothing, head at (1, 2)
            found.update(tuple(int(v) for v in f) for f in game.food_pos())
            game.close()
        # never on the snake or next to its head
        self.assertEqual(set(), found & {(1, 2), (0, 2), (2, 2), (1, 1)})
        self.assertEqual({(0, 0), (1, 0), (2, 0), (0, 1), (2, 1)}, found)

    def test_food_neighbors_not_wrapped(self):
        # The neighbors of heads are not wrapped when excluding food spawn cells.
        found = set()
        for _ in range(200):
            game = _game(
                {0: [[0, 0]]},
                w=4,
                h=4,
                min_food=1,
                food_pos=[[3, 3]],
                wrapped=True,
                snake_len=[1],
                ec=_no_board_ec(),
                food_spawn_chance=100,
            )
            game.step((LEFT,))  # head moves to (3, 0) by wrapping, eats nothing
            found.update(tuple(int(v) for v in f) for f in game.food_pos())
            game.close()
        # (0, 0) is a neighbor of (3, 0) only through the wrap and can receive food
        self.assertIn((0, 0), found)

    def test_food_spawns_on_cells_of_eliminated_snakes(self):
        # 3x3 board: snake 0 eats, snake 1 starves. Food is spawned after the eliminations, so the body of snake 1
        # does not block the cell (2, 2) anymore.
        found = set()
        for _ in range(60):
            game = _game(
                {0: [[1, 0], [0, 0], [0, 1], [0, 2]], 1: [[2, 2], [2, 1], [2, 0]]},
                w=3,
                h=3,
                health=[100, 1],
                min_food=1,
                food_pos=[[1, 1]],
                snake_len=[4, 3],
            )
            game.step((UP, LEFT))
            self.assertEqual([0], game.players_alive())
            self.assertEqual(1, game.num_food())
            found.update(tuple(int(v) for v in f) for f in game.food_pos())
            game.close()
        self.assertEqual({(0, 2), (2, 0), (2, 2)}, found)


def _no_board_ec():
    from hisss.game.encoding import SimpleBattleSnakeEncodingConfig

    ec = SimpleBattleSnakeEncodingConfig()
    ec.include_board = False
    return ec


class TestConstrictor(unittest.TestCase):
    def test_growth_and_health(self):
        gc = BattleSnakeConfig(
            w=11, h=11, num_players=2, constrictor=True, all_actions_legal=False
        )
        game = BattleSnakeGame(gc)
        self.assertEqual(0, game.num_food())
        lengths = [game.player_lengths()[0]]
        for _ in range(4):
            if game.is_terminal():
                break
            actions = tuple(
                game.available_actions(p)[0] for p in game.players_at_turn()
            )
            game.step(actions)
            lengths.append(game.player_lengths()[0])
            self.assertEqual([100, 100], game.player_healths())
            self.assertEqual(0, game.num_food())
        # the tail is stacked in the first turn, then the snake grows every turn
        self.assertEqual([3, 3, 4, 5, 6], lengths)
        game.close()


class TestInitialPlacement(unittest.TestCase):
    def test_small_board_random_placement(self):
        heads = set()
        for _ in range(200):
            game = BattleSnakeGame(BattleSnakeConfig(w=5, h=5, num_players=3))
            for p in range(3):
                head = tuple(int(v) for v in game.player_pos(p)[0])
                self.assertEqual(0, sum(head) % 2)
                self.assertNotEqual((2, 2), head)
                heads.add(head)
            self.assertEqual(3, game.num_food())  # one random food per snake
            game.close()
        self.assertEqual(12, len(heads))

    def test_fixed_placement(self):
        fixed = {(1, 1), (1, 9), (9, 1), (9, 9), (1, 5), (5, 1), (5, 9), (9, 5)}
        for n in [2, 4, 6, 8]:
            game = BattleSnakeGame(BattleSnakeConfig(w=11, h=11, num_players=n))
            heads = {tuple(int(v) for v in game.player_pos(p)[0]) for p in range(n)}
            self.assertEqual(n, len(heads))
            self.assertTrue(heads <= fixed)
            # on 11x11 every snake gets one food nearby, plus one food in the center
            self.assertEqual(n + 1, game.num_food())
            self.assertIn((5, 5), [tuple(f) for f in game.food_pos()])
            game.close()

    def test_distributed_placement(self):
        game = BattleSnakeGame(BattleSnakeConfig(w=11, h=11, num_players=12))
        heads = [tuple(int(v) for v in game.player_pos(p)[0]) for p in range(12)]
        self.assertEqual(12, len(set(heads)))
        quads = [
            sum((x > 5) * 1 + (y > 5) * 2 == q for x, y in heads) for q in range(4)
        ]
        self.assertEqual([3, 3, 3, 3], quads)
        game.close()

    def test_non_square_board(self):
        game = BattleSnakeGame(BattleSnakeConfig(w=8, h=6, num_players=3))
        self.assertEqual(3, game.num_players_alive())
        game.close()


class TestRoyale(unittest.TestCase):
    def test_shrink_one_side_per_interval(self):
        # snake circles in the center, the safe area shrinks by one side every turn
        gc = BattleSnakeConfig(
            w=11,
            h=11,
            num_players=1,
            royale=True,
            shrink_n_turns=2,
            hazard_damage=0,
            init_snake_pos={0: [[5, 5]]},
            init_food_pos=[],
            min_food=0,
            food_spawn_chance=0,
            all_actions_legal=True,
        )
        game = BattleSnakeGame(gc)
        moves = [UP, RIGHT, DOWN, LEFT]
        for t in range(1, 13):
            game.step((moves[(t - 1) % 4],))
            hazards = game.get_hazards()
            xs, ys = np.nonzero(~hazards)
            size = (xs.max() - xs.min() + 1) + (ys.max() - ys.min() + 1)
            self.assertEqual(22 - t // 2, size)
            self.assertEqual(
                121,
                hazards.sum() + (xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1),
            )
        game.close()
