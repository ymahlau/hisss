import random
import unittest
from concurrent.futures import ThreadPoolExecutor

import hisss
from hisss import BattleSnakeGame


def _config() -> hisss.BattleSnakeConfig:
    config = hisss.standard_config()
    config.all_actions_legal = False
    config.food_spawn_chance = 50
    return config


def _play(
    game: BattleSnakeGame, seed: int, max_turns: int = 200
) -> hisss.BattleSnakeState:
    rng = random.Random(seed)
    while not game.is_terminal() and game.turns_played < max_turns:
        game.step(
            tuple(rng.choice(game.available_actions(p)) for p in game.players_at_turn())
        )
    return game.get_state()


class TestRandomNumbers(unittest.TestCase):
    def test_global_seed_reproduces_a_game(self):
        states = []
        for _ in range(2):
            hisss.set_seed(3)
            game = BattleSnakeGame(_config())
            states.append(_play(game, seed=3))
            game.close()
        self.assertEqual(states[0], states[1])

    def test_game_seed(self):
        # two games with the same state, seed and actions are the same, the food spawns the same way
        hisss.set_seed(4)
        first = BattleSnakeGame(_config())
        second = BattleSnakeGame(_config())
        second.set_state(first.get_state())
        first.set_seed(10)
        second.set_seed(10)
        self.assertEqual(_play(first, seed=1), _play(second, seed=1))
        first.close()
        second.close()

    def test_copies_have_different_random_numbers(self):
        hisss.set_seed(5)
        game = BattleSnakeGame(_config())
        copies = [game.get_copy() for _ in range(5)]
        final = [_play(copy, seed=2, max_turns=30) for copy in copies]
        self.assertFalse(all(state == final[0] for state in final))
        # seeded copies are the same
        for copy in copies:
            copy.close()
        copies = [game.get_copy() for _ in range(2)]
        for copy in copies:
            copy.set_seed(7)
        self.assertEqual(_play(copies[0], seed=2), _play(copies[1], seed=2))
        for copy in copies + [game]:
            copy.close()

    def test_reset_and_set_state_keep_the_random_numbers(self):
        def run() -> list[hisss.BattleSnakeState]:
            hisss.set_seed(6)
            game = BattleSnakeGame(_config())
            first = _play(game, seed=1)
            game.reset()
            second = _play(game, seed=1)
            game.set_state(first)
            third = _play(game, seed=2)
            game.close()
            return [first, second, third]

        self.assertEqual(run(), run())

    def test_threads(self):
        # games in parallel threads use only their own random numbers: the result is the same as one after another
        num_games = 16

        def games() -> list[BattleSnakeGame]:
            hisss.set_seed(8)
            result = [BattleSnakeGame(_config()) for _ in range(num_games)]
            for i, game in enumerate(result):
                game.set_seed(100 + i)
            return result

        sequential = games()
        expected = [_play(game, seed=i) for i, game in enumerate(sequential)]
        parallel = games()
        with ThreadPoolExecutor(8) as executor:
            states = list(
                executor.map(
                    lambda item: _play(item[1], seed=item[0]), enumerate(parallel)
                )
            )
        self.assertEqual(expected, states)
        for game in sequential + parallel:
            game.close()

    def test_set_seed_of_closed_game(self):
        game = BattleSnakeGame(_config())
        game.close()
        with self.assertRaises(ValueError):
            game.set_seed(1)
