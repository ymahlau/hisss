import itertools
import unittest

import numpy as np

from hisss.game.battlesnake import RIGHT, UP, BattleSnakeGame
from hisss.game.config import BattleSnakeConfig
from hisss.game.encoding import PresetRestrictedEncodingConfig

LAYERS = [
    "current_food",
    "hazards",
    "lasers",
    "1_snake_body_as_one_hot",
    "1_snake_head",
    "view_mask",
]


def _game(centered: bool, wrapped: bool, flatten: bool = False) -> BattleSnakeGame:
    ec = PresetRestrictedEncodingConfig()
    ec.centered = centered
    ec.include_board = not wrapped
    ec.include_hazards = True
    ec.include_lasers = True
    ec.flatten = flatten
    gc = BattleSnakeConfig(
        w=11,
        h=11,
        num_players=2,
        min_food=0,
        food_spawn_chance=0,
        # snake 0 eats the food at (3, 5) and fires a laser along row 5
        init_snake_pos={
            0: [[2, 5], [1, 5], [0, 5]],
            1: [[9, 7], [9, 6], [9, 5], [9, 4]],
        },
        init_food_pos=[[3, 5], [4, 7], [10, 0], [0, 10]],
        init_snake_len=[3, 4],
        init_hazards=[
            [x, y]
            for x in range(11)
            for y in range(11)
            if x == 0 or y == 10 or (x + y) % 7 == 0
        ],
        hazard_damage=0,
        all_actions_legal=True,
        wrapped=wrapped,
        view_radius=3,
        laser=True,
        ec=ec,
    )
    game = BattleSnakeGame(gc)
    game.step((RIGHT, UP))
    assert len(game.lasers()) == 1
    return game


class TestViewRestriction(unittest.TestCase):
    def test_symmetries_consistent(self):
        # masking has to commute with the rotations and flips of the observation
        for centered, wrapped in itertools.product([True, False], [True, False]):
            game = _game(centered, wrapped)
            obs0, _, _ = game.get_obs(symmetry=0)
            for sym in range(game.get_symmetry_count()):
                obs, _, _ = game.get_obs(symmetry=sym)
                expected = np.rot90(obs0, k=(sym % 8) // 2, axes=(1, 2))
                if sym % 2 == 1:
                    expected = np.flip(expected, axis=2)
                np.testing.assert_array_equal(
                    expected, obs, err_msg=f"{centered=} {wrapped=} {sym=}"
                )
            game.close()

    def test_centered_equals_uncentered(self):
        for wrapped in [False, True]:
            game_c, game_u = _game(True, wrapped), _game(False, wrapped)
            obs_c, _, _ = game_c.get_obs(symmetry=0)
            obs_u, _, _ = game_u.get_obs(symmetry=0)
            le = game_c.layer_explanation
            off_u = 0 if wrapped else 1
            for p_idx, p in enumerate(game_c.players_at_turn()):
                head_x, head_y = game_c.player_pos(p)[0]
                x_off, y_off = 11 - head_x - 1, 11 - head_y - 1
                tiles = (
                    [(dx, dy) for dx in (-11, 0, 11) for dy in (-11, 0, 11)]
                    if wrapped
                    else [(0, 0)]
                )
                for name in LAYERS:
                    for x, y in itertools.product(range(11), range(11)):
                        val = obs_u[p_idx, x + off_u, y + off_u, le[name]]
                        for dx, dy in tiles:
                            xc, yc = x + x_off + dx, y + y_off + dy
                            if 0 <= xc < 21 and 0 <= yc < 21:
                                self.assertEqual(
                                    val,
                                    obs_c[p_idx, xc, yc, le[name]],
                                    (wrapped, name, p, x, y),
                                )
            game_c.close()
            game_u.close()

    def test_visibility(self):
        game = _game(False, False)
        obs, _, _ = game.get_obs(symmetry=0)
        le = game.layer_explanation
        # player 0 (head at (3, 5)): food at (4, 7) visible, food at (0, 10) and (10, 0) hidden
        food = obs[0, :, :, le["current_food"]]
        self.assertEqual(1, food[5, 8])
        self.assertEqual(0, food[1, 11])
        self.assertEqual(0, food[11, 1])
        # hazards are only visible within the view radius or on laser cells
        hazards = obs[0, :, :, le["hazards"]]
        self.assertEqual(0, hazards[1, 11])  # (0, 10)
        self.assertEqual(1, hazards[1, 6])  # (0, 5), distance 3
        self.assertEqual(1, hazards[10, 6])  # (9, 5), laser cell
        # the enemy is hidden except for its body cell on the laser
        body = obs[0, :, :, le["1_snake_body_as_one_hot"]]
        self.assertEqual([(10, 6)], list(zip(*[a.tolist() for a in np.nonzero(body)])))
        self.assertEqual(0, obs[0, :, :, le["1_snake_head"]].sum())
        self.assertEqual(0, obs[0, :, :, le["1_snake_health"]].sum())
        self.assertEqual(0, obs[0, :, :, le["1_snake_length"]].sum())
        # cells outside the board are not part of the view mask
        self.assertEqual(0, obs[0, :, 0, le["view_mask"]].sum())
        game.close()

    def test_wrapped_view_does_not_wrap(self):
        # the view kernel is not wrapped around the board edges
        game = _game(False, True)
        visible = game.visible_cells(1)  # head of snake 1 at (9, 8)
        self.assertTrue(visible[10, 8])
        self.assertFalse(visible[0, 8])  # distance 2 when wrapping around
        self.assertFalse(visible[9, 0])  # distance 3 when wrapping around
        self.assertTrue(visible[0, 5])  # laser cell
        game.close()

    def test_flatten(self):
        game = _game(True, False, flatten=True)
        obs, _, _ = game.get_obs(symmetry=0)
        self.assertEqual((2,) + game.get_obs_shape(), obs.shape)
        game_u = _game(True, False)
        obs_u, _, _ = game_u.get_obs(symmetry=0)
        np.testing.assert_array_equal(obs_u.reshape(2, -1), obs)
        game.close()
        game_u.close()
