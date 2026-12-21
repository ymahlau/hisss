import json
import unittest

import numpy as np

from hisss.game.battlesnake import DOWN, LEFT, RIGHT, UP, BattleSnakeGame
from hisss.game.config import BattleSnakeConfig, encoding_layer_indices
from hisss.game.encoding import (
    PresetRestrictedEncodingConfig,
    SimpleBattleSnakeEncodingConfig,
)
from hisss.game.export import to_battlesnake_json
from hisss.game.state import EliminationEvent


def _laser_game(
    snake_pos,
    food_pos,
    health=None,
    wrapped=False,
    laser=True,
    w=11,
    h=11,
    view_radius=None,
    ec=None,
    body_damage=10,
    head_damage=50,
):
    n = len(snake_pos)
    if ec is None:
        ec = SimpleBattleSnakeEncodingConfig()
        if wrapped:
            ec.include_board = False
    gc = BattleSnakeConfig(
        w=w,
        h=h,
        num_players=n,
        min_food=0,
        food_spawn_chance=0,
        init_snake_pos=snake_pos,
        init_food_pos=food_pos,
        init_snake_len=[len(snake_pos[i]) for i in range(n)],
        init_snake_health=health,
        all_actions_legal=True,
        wrapped=wrapped,
        laser=laser,
        laser_body_damage=body_damage,
        laser_head_damage=head_damage,
        view_radius=view_radius,
        ec=ec,
    )
    return BattleSnakeGame(gc)


# snake 0 moves right and eats the food at (3, 5), which fires a laser along row 5
SHOOTER = [[2, 5], [1, 5], [0, 5]]
SHOOTER_FOOD = [[3, 5]]


class TestLaser(unittest.TestCase):
    def test_body_hit(self):
        game = _laser_game(
            {0: SHOOTER, 1: [[7, 7], [7, 6], [7, 5], [7, 4]]}, SHOOTER_FOOD
        )
        game.step((RIGHT, UP))
        game.render()
        lasers = game.lasers()
        self.assertEqual(1, len(lasers))
        self.assertEqual(0, lasers[0].snake)
        self.assertEqual((3, 5), lasers[0].origin)
        self.assertEqual(RIGHT, lasers[0].direction)
        self.assertEqual([(x, 5) for x in range(4, 11)], lasers[0].cells)
        # one body cell of snake 1 is on the laser: 100 - 1 - 10
        self.assertEqual([100, 89], game.player_healths())
        self.assertEqual(4, game.player_lengths()[0])
        game.close()

    def test_head_hit(self):
        game = _laser_game({0: SHOOTER, 1: [[7, 6], [7, 7], [7, 8]]}, SHOOTER_FOOD)
        game.step((RIGHT, DOWN))  # head of snake 1 moves onto the laser
        self.assertEqual([100, 49], game.player_healths())
        game.close()

    def test_custom_damage(self):
        game = _laser_game(
            {0: SHOOTER, 1: [[7, 6], [7, 7], [7, 8]]},
            SHOOTER_FOOD,
            body_damage=3,
            head_damage=7,
        )
        game.step((RIGHT, DOWN))
        self.assertEqual([100, 92], game.player_healths())
        game.close()

    def test_same_food_both_fire_before_head_collision(self):
        # Two snakes move head-on onto the same food. Both eat and fire before the eliminations, so the shorter snake
        # also fires its laser, although it is eliminated in the head-to-head collision of the same turn.
        game = _laser_game(
            {0: [[4, 5], [3, 5], [2, 5]], 1: [[6, 5], [7, 5], [8, 5], [9, 5]]},
            [[5, 5]],
        )
        game.step((RIGHT, LEFT))
        lasers = game.lasers()
        self.assertEqual([0, 1], [laser.snake for laser in lasers])
        self.assertEqual([(5, 5), (5, 5)], [laser.origin for laser in lasers])
        self.assertEqual([RIGHT, LEFT], [laser.direction for laser in lasers])
        # the common origin is no laser cell, so no laser hits the head of the other snake
        self.assertEqual([(x, 5) for x in range(6, 11)], lasers[0].cells)
        self.assertEqual([(x, 5) for x in range(4, -1, -1)], lasers[1].cells)
        # both ate (health 100, length + 1), then: snake 0 takes 2 x 10, snake 1 takes 3 x 10 body damage
        self.assertEqual([80, 70], game.player_healths())
        self.assertEqual([4, 5], game.player_lengths())
        state = game.get_state()
        assert state.elimination_events is not None
        self.assertEqual(
            EliminationEvent(cause="head-collision", turn=1, by="snake-1"),
            state.elimination_events[0],
        )
        self.assertEqual([1], game.players_alive())
        game.close()

    def test_same_food_equal_length_both_fire_and_both_eliminated(self):
        game = _laser_game(
            {0: [[4, 5], [3, 5], [2, 5]], 1: [[6, 5], [7, 5], [8, 5]]}, [[5, 5]]
        )
        game.step((RIGHT, LEFT))
        self.assertEqual([0, 1], [laser.snake for laser in game.lasers()])
        self.assertEqual([80, 80], game.player_healths())
        state = game.get_state()
        assert state.elimination_events is not None
        self.assertEqual("head-collision", state.elimination_events[0].cause)
        self.assertEqual("head-collision", state.elimination_events[1].cause)
        self.assertEqual([], game.players_alive())
        self.assertTrue(game.is_terminal())
        game.close()

    def test_laser_of_snake_eliminated_in_head_collision_still_kills(self):
        # the laser of snake 0, which loses the head-to-head collision, eliminates snake 2 in the same turn
        game = _laser_game(
            {
                0: [[4, 5], [3, 5], [2, 5]],
                1: [[6, 5], [7, 5], [8, 5], [9, 5]],
                2: [[10, 6], [10, 5], [10, 4]],
            },
            [[5, 5]],
            health=[100, 100, 5],
        )
        game.step((RIGHT, LEFT, UP))
        state = game.get_state()
        assert state.elimination_events is not None
        self.assertEqual(
            EliminationEvent(cause="laser", turn=1, by="snake-0"),
            state.elimination_events[2],
        )
        self.assertEqual("head-collision", state.elimination_events[0].cause)
        self.assertEqual([1], game.players_alive())
        game.close()

    def test_laser_only_for_one_turn(self):
        game = _laser_game(
            {0: SHOOTER, 1: [[7, 7], [7, 6], [7, 5], [7, 4]]}, SHOOTER_FOOD
        )
        game.step((RIGHT, UP))
        self.assertEqual(1, len(game.lasers()))
        game.step((RIGHT, UP))
        self.assertEqual(0, len(game.lasers()))
        game.close()

    def test_no_laser_if_disabled(self):
        game = _laser_game(
            {0: SHOOTER, 1: [[7, 7], [7, 6], [7, 5], [7, 4]]}, SHOOTER_FOOD, laser=False
        )
        game.step((RIGHT, UP))
        self.assertEqual(0, len(game.lasers()))
        self.assertEqual([100, 99], game.player_healths())
        game.close()

    def test_vertical_laser_stops_at_wall(self):
        game = _laser_game({0: [[5, 2], [5, 1], [5, 0]], 1: [[9, 9]]}, [[5, 3]])
        game.step((UP, UP))
        self.assertEqual([(5, y) for y in range(4, 11)], game.lasers()[0].cells)
        game.close()

    def test_wrapped_laser_hits_own_neck(self):
        # in wrapped mode, the laser travels around the board until it reaches the origin again
        game = _laser_game(
            {0: SHOOTER, 1: [[7, 9], [6, 9], [5, 9]]}, SHOOTER_FOOD, wrapped=True
        )
        game.step((RIGHT, RIGHT))
        cells = game.lasers()[0].cells
        self.assertEqual(10, len(cells))
        self.assertEqual((4, 5), cells[0])
        self.assertEqual((2, 5), cells[-1])
        # the shooter is hit by its own laser on the two body cells behind the head
        self.assertEqual([80, 99], game.player_healths())
        game.close()

    def test_kill_attribution(self):
        # Snake 2 is hit once by the laser of snake 0 (row 5) and once by the laser of snake 1 (row 3).
        # Equal damage: the longer shooter gets the kill. Equal length: the shooter with the lower index.
        shooter_b_short = [[2, 3], [1, 3], [0, 3]]
        shooter_b_long = [[2, 3], [1, 3], [0, 3], [0, 2], [0, 1]]
        victim = [[7, 6], [7, 5], [7, 4], [7, 3], [7, 2]]
        for shooter_b, expected_killer in [
            (shooter_b_long, "snake-1"),
            (shooter_b_short, "snake-0"),
        ]:
            game = _laser_game(
                {0: SHOOTER, 1: shooter_b, 2: victim},
                SHOOTER_FOOD + [[3, 3]],
                health=[100, 100, 5],
            )
            game.step((RIGHT, RIGHT, UP))
            self.assertEqual(2, len(game.lasers()))
            self.assertEqual([0, 1], game.players_alive())
            ev = game.get_state().elimination_events[2]  # type: ignore[index]
            self.assertEqual("laser", ev.cause)
            self.assertEqual(expected_killer, ev.by)
            self.assertEqual(1, ev.turn)
            self.assertEqual(0, game.player_healths()[2])
            game.close()

    def test_more_damage_gets_kill(self):
        # snake 1 hits the head of the victim (50), snake 0 only one body cell (10)
        game = _laser_game(
            {
                0: SHOOTER,
                1: [[2, 3], [1, 3], [0, 3]],
                2: [[7, 4], [7, 5], [7, 6], [7, 7]],
            },
            SHOOTER_FOOD + [[3, 3]],
            health=[100, 100, 30],
        )
        game.step((RIGHT, RIGHT, DOWN))
        ev = game.get_state().elimination_events[2]  # type: ignore[index]
        self.assertEqual(("laser", "snake-1"), (ev.cause, ev.by))
        game.close()

    def test_laser_killed_snake_body_no_collision(self):
        game = _laser_game(
            {
                0: SHOOTER,
                1: [[9, 9]],
                2: [[7, 6], [7, 5], [7, 4], [7, 3]],
                3: [[8, 6], [9, 6], [10, 6]],
            },
            SHOOTER_FOOD,
            health=[100, 100, 5, 100],
        )
        # snake 2 moves up to (7, 7) and is killed by the laser (body cell (7, 5)). Snake 3 moves into the body
        # cell (7, 6) of snake 2, but survives because laser eliminations are applied before the collision checks.
        game.step((RIGHT, UP, UP, LEFT))
        state = game.get_state()
        assert state.elimination_events is not None
        self.assertEqual("laser", state.elimination_events[2].cause)
        self.assertIn(3, game.players_alive())
        game.close()

    def test_starving_snake_hit_is_laser_kill(self):
        game = _laser_game(
            {0: SHOOTER, 1: [[9, 9]], 2: [[7, 7], [7, 6], [7, 5], [7, 4]]},
            SHOOTER_FOOD,
            health=[100, 100, 1],
        )
        game.step((RIGHT, UP, UP))
        ev = game.get_state().elimination_events[2]  # type: ignore[index]
        self.assertEqual(("laser", "snake-0"), (ev.cause, ev.by))
        game.close()

    def test_state_round_trip_and_copy(self):
        game = _laser_game(
            {0: SHOOTER, 1: [[7, 7], [7, 6], [7, 5], [7, 4]]}, SHOOTER_FOOD
        )
        game.step((RIGHT, UP))
        state = game.get_state()
        self.assertEqual(game.lasers(), state.lasers)
        game2 = _laser_game(
            {0: SHOOTER, 1: [[7, 7], [7, 6], [7, 5], [7, 4]]}, SHOOTER_FOOD
        )
        game2.set_state(state)
        self.assertEqual(game.lasers(), game2.lasers())
        self.assertTrue(game == game2)
        cpy = game.get_copy()
        self.assertEqual(game.lasers(), cpy.lasers())
        self.assertTrue(game == cpy)
        for g in [game, game2, cpy]:
            g.close()

    def test_render(self):
        game = _laser_game(
            {0: SHOOTER, 1: [[7, 7], [7, 6], [7, 5], [7, 4]]}, SHOOTER_FOOD
        )
        game.step((RIGHT, UP))
        self.assertIn("*", game.get_str_repr())
        game.close()

    def test_laser_layer(self):
        ec = SimpleBattleSnakeEncodingConfig()
        ec.include_lasers = True
        game = _laser_game(
            {0: SHOOTER, 1: [[7, 7], [7, 6], [7, 5], [7, 4]]}, SHOOTER_FOOD, ec=ec
        )
        game.step((RIGHT, UP))
        obs, _, _ = game.get_obs(symmetry=0)
        layer = obs[0, :, :, encoding_layer_indices(game.cfg)["lasers"]]
        xs, ys = np.nonzero(layer)
        # border offset of 1 in the non-centered encoding
        self.assertEqual(
            [(x + 1, 6) for x in range(4, 11)], sorted(zip(xs.tolist(), ys.tolist()))
        )
        game.close()

    def test_laser_cells_visible_in_restricted_view(self):
        # snake 1 is far away from snake 0 (radius 2), but its body on the laser is revealed. The origin of the
        # laser is not visible for snake 1, so the shooter is not revealed.
        ec = PresetRestrictedEncodingConfig()
        ec.centered = False
        ec.include_lasers = True
        game = _laser_game(
            {0: SHOOTER, 1: [[9, 7], [9, 6], [9, 5], [9, 4]]},
            SHOOTER_FOOD,
            view_radius=2,
            ec=ec,
        )
        game.step((RIGHT, UP))
        visible = game.visible_cells(1)
        for x, y in game.lasers()[0].cells:
            self.assertTrue(visible[x, y])
        self.assertFalse(visible[3, 5])  # origin
        data = json.loads(to_battlesnake_json(game, 1))
        self.assertEqual(1, len(data["board"]["lasers"]))
        laser = data["board"]["lasers"][0]
        self.assertIsNone(laser["snake_id"])
        self.assertIsNone(laser["origin"])
        self.assertIsNone(laser["direction"])
        self.assertEqual([{"x": x, "y": 5} for x in range(4, 11)], laser["cells"])
        # from the perspective of snake 0, only the body cell (9, 5) of snake 1 is visible (because of the laser)
        data = json.loads(to_battlesnake_json(game, 0))
        enemy = next(s for s in data["board"]["snakes"] if s["id"] == "snake-1")
        self.assertEqual([{"x": -1, "y": -1}, {"x": 9, "y": 5}], enemy["body"])
        self.assertIsNone(enemy["head"])
        # observation of snake 0: the visible enemy body cell (9, 5) is the only one in the one-hot body layer
        obs, _, _ = game.get_obs(symmetry=0)
        le = game.layer_explanation
        body = obs[0, :, :, le["1_snake_body_as_one_hot"]]
        xs, ys = np.nonzero(body)
        self.assertEqual(
            [(10, 6)], list(zip(xs.tolist(), ys.tolist()))
        )  # border offset of 1
        self.assertEqual(1.0, obs[0, 10, 6, le["view_mask"]])
        game.close()
