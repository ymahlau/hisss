import json
import random
import unittest

import numpy as np

import hisss
from hisss import BattleSnakeConfig, BattleSnakeGame, to_battlesnake_json
from hisss.game.battlesnake import DOWN, LEFT, RIGHT, UP
from hisss.game.encoding import SimpleBattleSnakeEncodingConfig
from hisss.game.state import EliminationEvent, Laser
from test.bootcamp.test_envs_3x3 import perform_choke_2_player


def _config(**kwargs) -> BattleSnakeConfig:
    ec = SimpleBattleSnakeEncodingConfig()
    ec.include_board = not kwargs.get("wrapped", False)
    ec.include_view_mask = kwargs.get("view_radius") is not None
    ec.include_lasers = kwargs.get("laser", False)
    return BattleSnakeConfig(ec=ec, **kwargs)


def _all_modes() -> dict[str, BattleSnakeConfig]:
    configs = {
        "duel": hisss.duel_config(),
        "standard": hisss.standard_config(),
        "restricted": hisss.restricted_standard_config(),
    }
    for legal in [True, False]:
        sfx = "" if legal else "_legal_only"
        configs |= {
            "wrapped" + sfx: _config(
                w=7, h=7, num_players=3, wrapped=True, all_actions_legal=legal
            ),
            "royale" + sfx: _config(
                w=7,
                h=7,
                num_players=3,
                royale=True,
                shrink_n_turns=3,
                all_actions_legal=legal,
            ),
            "constrictor" + sfx: _config(
                w=6,
                h=6,
                num_players=3,
                wrapped=True,
                constrictor=True,
                all_actions_legal=legal,
            ),
            "blackout" + sfx: _config(
                w=15,
                h=15,
                num_players=4,
                laser=True,
                view_radius=5,
                min_food=5,
                all_actions_legal=legal,
            ),
            "laser_wrapped" + sfx: _config(
                w=7,
                h=7,
                num_players=3,
                laser=True,
                wrapped=True,
                min_food=3,
                all_actions_legal=legal,
            ),
            "hazards" + sfx: _config(
                w=7,
                h=7,
                num_players=2,
                init_hazards=[[x, 3] for x in range(7)],
                hazard_damage=30,
                all_actions_legal=legal,
            ),
            "single" + sfx: _config(w=5, h=5, num_players=1, all_actions_legal=legal),
        }
    return configs


def _json_without_id(game: BattleSnakeGame, player: int) -> dict:
    data = json.loads(to_battlesnake_json(game, player=player))
    del data["game"]["id"]
    return data


class TestState(unittest.TestCase):
    def assert_same_game(self, game: BattleSnakeGame, other: BattleSnakeGame):
        self.assertEqual(game.get_state(), other.get_state())
        self.assertTrue(game == other)
        self.assertEqual(game.is_terminal(), other.is_terminal())
        self.assertEqual(game.players_at_turn(), other.players_at_turn())
        for p in range(game.num_players):
            self.assertEqual(_json_without_id(game, p), _json_without_id(other, p))
        if not game.is_terminal():
            for p in game.players_at_turn():
                self.assertEqual(game.available_actions(p), other.available_actions(p))
            obs, _, _ = game.get_obs(symmetry=0)
            other_obs, _, _ = other.get_obs(symmetry=0)
            np.testing.assert_array_equal(obs, other_obs)

    def test_state_choke(self):
        game_cfg = perform_choke_2_player(centered=True, fully_connected=True)
        game = BattleSnakeGame(game_cfg)
        game.step((0, 0))
        state = game.get_state()

        game2 = BattleSnakeGame(game_cfg)
        game2.set_state(state)
        self.assert_same_game(game, game2)

        game2.step((0, 0))
        game.set_state(game2.get_state())
        self.assert_same_game(game, game2)
        game.close()
        game2.close()

    def test_round_trip_in_all_modes(self):
        # In every turn of random games, the state is loaded into a new game. Both games must be identical, also after
        # the next step with the same actions and the same random seed.
        for name, cfg in _all_modes().items():
            for seed in range(2):
                with self.subTest(mode=name, seed=seed):
                    rng = random.Random(seed)
                    hisss.set_seed(seed)
                    game = BattleSnakeGame(cfg)
                    while True:
                        restored = BattleSnakeGame(cfg)
                        restored.set_state(game.get_state())
                        self.assert_same_game(game, restored)
                        if game.is_terminal() or game.turns_played >= 60:
                            restored.close()
                            break
                        actions = tuple(
                            rng.choice(game.available_actions(p))
                            for p in game.players_at_turn()
                        )
                        step_seed = rng.randrange(10**6)
                        for g in (game, restored):
                            g.set_seed(
                                step_seed
                            )  # the same random numbers in both games
                            g.step(actions)
                        self.assert_same_game(game, restored)
                        restored.close()
                    game.close()

    def test_round_trip_keeps_body_of_snake_that_ran_into_itself(self):
        # regression: the body of such a snake contains its head twice, and set_state removed the second cell
        cfg = BattleSnakeConfig(
            w=5,
            h=5,
            num_players=2,
            init_snake_pos={0: [[2, 2], [2, 1], [2, 0]], 1: [[4, 4], [4, 3], [4, 2]]},
            init_snake_len=[3, 3],
            init_food_pos=[],
            min_food=0,
        )
        game = BattleSnakeGame(cfg)
        game.step((DOWN, LEFT))  # snake 0 moves into its own neck
        state = game.get_state()
        self.assertEqual([(2, 1), (2, 2), (2, 1)], state.snake_pos[0])
        assert state.elimination_events is not None
        self.assertEqual("snake-self-collision", state.elimination_events[0].cause)
        restored = BattleSnakeGame(cfg)
        restored.set_state(state)
        self.assert_same_game(game, restored)
        game.close()
        restored.close()

    def test_round_trip_with_lasers_and_eliminations(self):
        cfg = BattleSnakeConfig(
            w=11,
            h=11,
            num_players=3,
            laser=True,
            min_food=0,
            food_spawn_chance=0,
            init_snake_pos={
                0: [[2, 5], [1, 5], [0, 5], [0, 4]],
                1: [[7, 7], [7, 6], [7, 5], [7, 4]],
                2: [[9, 6], [9, 7], [9, 8]],
            },
            init_food_pos=[[3, 5]],
            init_snake_len=[4, 4, 3],
            init_snake_health=[100, 100, 30],
        )
        game = BattleSnakeGame(cfg)
        game.step((RIGHT, UP, DOWN))  # snake 0 eats and its laser eliminates snake 2
        state = game.get_state()
        self.assertTrue(state.lasers)
        assert state.elimination_events is not None
        self.assertEqual(
            EliminationEvent(cause="laser", turn=1, by="snake-0"),
            state.elimination_events[2],
        )
        restored = BattleSnakeGame(cfg)
        restored.set_state(state)
        self.assert_same_game(game, restored)
        game.close()
        restored.close()

    def test_stacked_tail_as_repeated_cells(self):
        # as in the Battlesnake API, a stacked tail can be given as repeated cells
        game = BattleSnakeGame(hisss.duel_config())
        state = game.get_state()
        state.snake_pos = {0: [(1, 1), (1, 1), (1, 1)], 1: [(9, 9), (9, 8), (9, 8)]}
        state.snake_len = [3, 3]
        game.set_state(state)
        self.assertEqual([(1, 1)], game.player_pos(0))
        self.assertEqual([(9, 9), (9, 8)], game.player_pos(1))
        self.assertEqual([3, 3], game.player_lengths())
        game.close()

    def test_state_is_independent_of_game(self):
        game = BattleSnakeGame(hisss.duel_config())
        state = game.get_state()
        state.snake_pos[0].append((5, 5))
        state.food_pos.clear()
        self.assertNotEqual(state, game.get_state())
        game.close()

    def test_set_state_on_closed_game_raises(self):
        # regression: freed the C++ state a second time and crashed the process
        game = BattleSnakeGame(hisss.duel_config())
        state = game.get_state()
        game.close()
        with self.assertRaises(ValueError):
            game.set_state(state)
        with self.assertRaises(ValueError):
            game.get_state()

    def test_close_twice(self):
        # regression: freed the C++ state a second time and crashed the process
        game = BattleSnakeGame(hisss.duel_config())
        game.close()
        game.close()
        self.assertTrue(game.is_closed)

    def test_invalid_states_raise_and_keep_game_unchanged(self):
        # regression: invalid states were passed to C++, which read and wrote outside of its arrays, and an error left
        # the game with a freed C++ state
        def modify(change):
            game = BattleSnakeGame(hisss.duel_config())
            game.step((UP, DOWN))  # the bodies have two cells now
            state = game.get_state()
            game.close()
            change(state)
            return state

        def set_attribute(name, value):
            return lambda state: setattr(state, name, value)

        cases = {
            "snake_health too short": set_attribute("snake_health", [100]),
            "snake_len too long": set_attribute("snake_len", [3, 3, 3]),
            "snakes_alive too short": set_attribute("snakes_alive", [True]),
            "snake_pos of a missing snake": set_attribute("snake_pos", {0: [(1, 1)]}),
            "snake_pos with string keys": set_attribute(
                "snake_pos", {"0": [(1, 1)], "1": [(9, 9)]}
            ),
            "empty body": set_attribute("snake_pos", {0: [], 1: [(9, 9)]}),
            "body outside the board": set_attribute(
                "snake_pos", {0: [(11, 1)], 1: [(9, 9)]}
            ),
            "negative body cell": set_attribute(
                "snake_pos", {0: [(-1, 1)], 1: [(9, 9)]}
            ),
            "length smaller than body": set_attribute("snake_len", [1, 1]),
            "food outside the board": set_attribute("food_pos", [[5, 11]]),
            "food spawn turns too short": set_attribute("food_spawn_turns", [0]),
            "hazard outside the board": set_attribute("hazards", [[-1, 0]]),
            "laser of unknown snake": set_attribute(
                "lasers", [Laser(snake=5, origin=(1, 1), direction=UP, cells=[(1, 2)])]
            ),
            "laser outside the board": set_attribute(
                "lasers", [Laser(snake=0, origin=(1, 1), direction=UP, cells=[(1, 12)])]
            ),
            "elimination of unknown snake": set_attribute(
                "elimination_events", {4: EliminationEvent("wall-collision", 1)}
            ),
            "elimination by unknown snake": set_attribute(
                "elimination_events",
                {1: EliminationEvent("head-collision", 1, by="snake-7")},
            ),
        }
        for name, change in cases.items():
            with self.subTest(name):
                game = BattleSnakeGame(hisss.duel_config())
                game.step((UP, DOWN))
                before = game.get_state()
                with self.assertRaises(ValueError):
                    game.set_state(modify(change))
                self.assertEqual(before, game.get_state())
                game.step((UP, DOWN))  # the game is still usable
                game.close()
                game.close()

    def test_eliminated_snake_outside_the_board(self):
        # the head of a snake that ran into a wall is outside the board, which a state may contain
        cfg = BattleSnakeConfig(
            w=5,
            h=5,
            num_players=2,
            init_snake_pos={0: [[0, 2], [1, 2], [2, 2]], 1: [[4, 4], [4, 3], [4, 2]]},
            init_snake_len=[3, 3],
            init_food_pos=[],
            min_food=0,
        )
        game = BattleSnakeGame(cfg)
        game.step((LEFT, LEFT))
        state = game.get_state()
        self.assertEqual((-1, 2), state.snake_pos[0][0])
        restored = BattleSnakeGame(cfg)
        restored.set_state(state)
        self.assert_same_game(game, restored)
        game.close()
        restored.close()

    def test_json_export_for_every_player_until_the_end(self):
        # the export is valid JSON for every snake in every turn, also for eliminated snakes and terminal states
        for name in ["standard", "blackout", "laser_wrapped"]:
            with self.subTest(mode=name):
                rng = random.Random(3)
                hisss.set_seed(3)
                game = BattleSnakeGame(_all_modes()[name])
                while True:
                    for p in range(game.num_players):
                        data = _json_without_id(game, p)
                        self.assertEqual(f"snake-{p}", data["you"]["id"])
                        self.assertEqual(game.turns_played, data["turn"])
                    if game.is_terminal():
                        break
                    game.step(
                        tuple(
                            rng.choice(game.available_actions(p))
                            for p in game.players_at_turn()
                        )
                    )
                game.close()
