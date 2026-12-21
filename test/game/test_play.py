import unittest

import numpy as np

import hisss
from hisss import BattleSnakeConfig, BattleSnakeGame, play, random_policy


class TestPlay(unittest.TestCase):
    def test_new_game_until_the_end(self):
        result = play(hisss.standard_config(), [random_policy] * 4, seed=0)
        self.assertGreater(result.turns, 0)
        self.assertLessEqual(len(result.alive), 1)
        self.assertEqual(4 - len(result.alive), len(result.eliminations))
        self.assertEqual(result.alive[0] if result.alive else None, result.winner)
        self.assertEqual((4,), result.rewards.shape)
        self.assertIsNone(result.video)

    def test_same_seed_same_game(self):
        first = play(hisss.duel_config(), [random_policy] * 2, seed=3)
        second = play(hisss.duel_config(), [random_policy] * 2, seed=3)
        self.assertEqual(first.turns, second.turns)
        np.testing.assert_array_equal(first.rewards, second.rewards)

    def test_existing_game_stays_open(self):
        game = BattleSnakeGame(hisss.duel_config())
        game.step((hisss.UP, hisss.DOWN))
        result = play(game, [random_policy] * 2, max_turns=3)
        self.assertFalse(game.is_closed)
        self.assertEqual(game.turns_played, result.turns)
        self.assertLessEqual(result.turns, 4)
        game.close()

    def test_policies_and_rewards(self):
        # snake 0 runs into the wall, snake 1 wins
        config = BattleSnakeConfig(
            w=5,
            h=5,
            num_players=2,
            init_snake_pos={0: [[0, 2]], 1: [[4, 2]]},
            init_food_pos=[],
            min_food=0,
        )
        result = play(
            config,
            [lambda g, p: hisss.LEFT, lambda g, p: hisss.UP],
            video=True,
            video_size=100,
        )
        self.assertEqual(1, result.turns)
        self.assertEqual(1, result.winner)
        np.testing.assert_array_equal([-1, 1], result.rewards)
        self.assertEqual("wall-collision", result.eliminations[0].cause)
        assert result.video is not None
        self.assertEqual(2, len(result.video))

    def test_wrong_number_of_policies(self):
        with self.assertRaises(ValueError):
            play(hisss.duel_config(), [random_policy])


class TestReplay(unittest.TestCase):
    def test_record_own_loop(self):
        # every turn of a saved and loaded replay restores the state of the game exactly
        import random
        import tempfile
        from pathlib import Path

        config = hisss.blackout27_config()
        config.all_actions_legal = False
        hisss.set_seed(7)
        rng = random.Random(7)
        game = BattleSnakeGame(config)
        replay = hisss.api.Replay.start(game)
        states = [game.get_state()]
        while not game.is_terminal() and game.turns_played < 60:
            game.step(
                tuple(
                    rng.choice(game.available_actions(p))
                    for p in game.players_at_turn()
                )
            )
            replay.add_turn(game)
            states.append(game.get_state())
        game.close()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "game.replay"
            replay.save(path)
            loaded = hisss.load_replay(path)
        self.assertEqual(len(states), len(loaded))
        self.assertEqual(["Snake 0", "Snake 1", "Snake 2", "Snake 3"], loaded.names)
        for turn, state in enumerate(states):
            self.assertEqual(state, loaded.state(turn).state)
        restored = loaded.game_at(len(loaded) - 1)
        self.assertEqual(states[-1], restored.get_state())
        self.assertEqual(config.view_radius, restored.cfg.view_radius)
        self.assertTrue(restored.cfg.laser)
        restored.close()

    def test_play_with_replay(self):
        result = play(
            hisss.duel_config(), [random_policy] * 2, seed=1, replay=True, max_turns=20
        )
        assert result.replay is not None
        self.assertEqual(result.turns + 1, len(result.replay))
        last = result.replay.game_at(len(result.replay) - 1)
        self.assertEqual(result.alive, last.players_alive())
        last.close()
        without = play(hisss.duel_config(), [random_policy] * 2, seed=1)
        self.assertIsNone(without.replay)
        with self.assertRaises(ValueError):
            without.save_replay("game.replay")

    def test_custom_ids_and_names(self):
        game = BattleSnakeGame(hisss.duel_config())
        replay = hisss.api.Replay.start(
            game, snake_ids=["a", "b"], names=["Alpha", "Beta"], game_id="g"
        )
        game.step((hisss.UP, hisss.DOWN))
        replay.add_turn(game)
        game.close()
        self.assertEqual(["a", "b"], replay.snake_ids)
        self.assertEqual(["Alpha", "Beta"], replay.names)
        self.assertEqual("g", replay.game["id"])
        self.assertEqual(2, len(replay))
