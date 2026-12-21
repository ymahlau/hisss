"""A batch of games must behave exactly like the same number of single games."""

import gc
import multiprocessing
import os
import signal
import subprocess
import sys
import textwrap
import time
import unittest

import numpy as np

import hisss
from hisss import BattleSnakeBatch, BattleSnakeConfig, BattleSnakeGame
from hisss.game.encoding import (
    PresetBattleSnakeEncodingConfig,
    PresetConstrictorEncodingConfig,
    PresetRestrictedEncodingConfig,
    SimpleBattleSnakeEncodingConfig,
    SimpleConstrictorEncodingConfig,
    VanillaBattleSnakeEncodingConfig,
)
from hisss.game.rewards import (
    CooperationBattleSnakeRewardConfig,
    KillBattleSnakeRewardConfig,
)


def _config(ec=None, **kwargs) -> BattleSnakeConfig:
    if ec is None:
        ec = SimpleBattleSnakeEncodingConfig()
    if kwargs.get("wrapped"):
        ec.include_board = False
    return BattleSnakeConfig(ec=ec, **kwargs)


def _modes() -> dict[str, BattleSnakeConfig]:
    modes = {
        "duel": hisss.duel_config(),
        "standard": hisss.standard_config(),
        "restricted": hisss.restricted_standard_config(),
        "blackout": hisss.blackout27_config(),
    }
    for legal in [True, False]:
        sfx = "" if legal else "_legal_only"
        modes |= {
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
                w=7, h=7, num_players=2, constrictor=True, all_actions_legal=legal
            ),
            "laser" + sfx: _config(
                w=7, h=7, num_players=4, laser=True, min_food=4, all_actions_legal=legal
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
            "nonsquare" + sfx: _config(
                w=9, h=5, num_players=3, view_radius=2, all_actions_legal=legal
            ),
            "fixed_start" + sfx: _config(
                w=7,
                h=7,
                num_players=2,
                init_snake_pos={0: [[1, 1], [1, 2]], 1: [[5, 5], [5, 4]]},
                init_food_pos=[[3, 3]],
                init_snake_len=[2, 2],
                all_actions_legal=legal,
            ),
        }
    return modes


def _singles(
    config: BattleSnakeConfig, num_games: int, seed: int
) -> list[BattleSnakeGame]:
    hisss.set_seed(seed)
    return [BattleSnakeGame(config) for _ in range(num_games)]


def _random_actions(legal: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    actions = np.zeros(legal.shape[:2], dtype=int)
    for g in range(legal.shape[0]):
        for p in range(legal.shape[1]):
            options = np.flatnonzero(legal[g, p])
            actions[g, p] = rng.choice(options) if len(options) else 0
    return actions


def _close(games) -> None:
    for game in games:
        game.close()


class TestBatchEquivalence(unittest.TestCase):
    def assert_same(self, batch: BattleSnakeBatch, singles: list[BattleSnakeGame]):
        alive, at_turn, legal, done = (
            batch.alive(),
            batch.at_turn(),
            batch.legal_actions(),
            batch.done(),
        )
        for i, game in enumerate(singles):
            self.assertEqual(game.get_state(), batch.get_state(i))
            self.assertEqual(game.players_alive(), np.flatnonzero(alive[i]).tolist())
            self.assertEqual(
                game.players_at_turn(), np.flatnonzero(at_turn[i]).tolist()
            )
            self.assertEqual(game.is_terminal(), bool(done[i]))
            for p in range(game.num_players):
                self.assertEqual(
                    game.available_actions(p), np.flatnonzero(legal[i, p]).tolist()
                )

    def run_games(
        self,
        config,
        auto_reset: bool,
        num_threads: int | None = None,
        steps: int = 40,
        seed: int = 0,
    ):
        num_games = 5
        batch = BattleSnakeBatch(
            config, num_games, num_threads=num_threads, auto_reset=auto_reset, seed=seed
        )
        singles = _singles(config, num_games, seed)
        rng = np.random.default_rng(seed)
        self.assert_same(batch, singles)
        for _ in range(steps):
            actions = _random_actions(batch.legal_actions(), rng)
            rewards, done = batch.step(actions)
            for i, game in enumerate(singles):
                if game.is_terminal():
                    # without automatic reset, a game that ended does not change
                    self.assertFalse(auto_reset)
                    self.assertTrue(done[i])
                    np.testing.assert_array_equal(
                        np.zeros(game.num_players), rewards[i]
                    )
                    continue
                single_rewards, single_done, _ = game.step(
                    tuple(actions[i, p] for p in game.players_at_turn())
                )
                np.testing.assert_allclose(single_rewards, rewards[i])
                self.assertEqual(single_done, bool(done[i]))
                if single_done and auto_reset:
                    final = batch.final_game(i)
                    assert final is not None
                    self.assertEqual(game.get_state(), final.get_state())
                    final.close()
                    game.reset()
                elif not single_done:
                    self.assertIsNone(batch.final_game(i))
            self.assert_same(batch, singles)
        batch.close()
        _close(singles)

    def test_creation(self):
        for name, config in _modes().items():
            with self.subTest(mode=name):
                batch = BattleSnakeBatch(config, 6, seed=1)
                singles = _singles(config, 6, seed=1)
                self.assert_same(batch, singles)
                batch.close()
                _close(singles)

    def test_steps_with_automatic_reset(self):
        for name, config in _modes().items():
            with self.subTest(mode=name):
                self.run_games(config, auto_reset=True)

    def test_steps_without_automatic_reset(self):
        for name, config in _modes().items():
            with self.subTest(mode=name):
                self.run_games(config, auto_reset=False)

    def test_number_of_threads_does_not_matter(self):
        for name in ["standard", "blackout", "laser_legal_only"]:
            config = _modes()[name]
            results = []
            for threads in [1, 3, 16]:
                batch = BattleSnakeBatch(config, 40, num_threads=threads, seed=2)
                rng = np.random.default_rng(2)
                history = []
                for _ in range(30):
                    rewards, done = batch.step(
                        _random_actions(batch.legal_actions(), rng)
                    )
                    history.append((rewards, done))
                obs, _, _ = batch.get_obs()
                states = [batch.get_state(i) for i in range(40)]
                results.append((history, obs, states))
                batch.close()
            for history, obs, states in results[1:]:
                for (r0, d0), (r1, d1) in zip(results[0][0], history):
                    np.testing.assert_array_equal(r0, r1)
                    np.testing.assert_array_equal(d0, d1)
                np.testing.assert_array_equal(results[0][1], obs)
                self.assertEqual(results[0][2], states)


class TestBatchObservations(unittest.TestCase):
    def encodings(self) -> dict[str, BattleSnakeConfig]:
        def centered(ec):
            ec.centered = True
            return ec

        def uncompressed(ec):
            ec.compress_enemies = False
            return ec

        def flat(ec):
            ec.flatten = True
            return ec

        def with_lasers(ec):
            ec.include_lasers = True
            return ec

        return {
            "simple": _config(
                SimpleBattleSnakeEncodingConfig(), w=7, h=7, num_players=2
            ),
            "vanilla": _config(
                VanillaBattleSnakeEncodingConfig(), w=7, h=7, num_players=3
            ),
            "preset": _config(
                PresetBattleSnakeEncodingConfig(), w=7, h=7, num_players=4
            ),
            "preset_centered": _config(
                centered(PresetBattleSnakeEncodingConfig()), w=7, h=7, num_players=2
            ),
            "preset_uncompressed": _config(
                uncompressed(PresetBattleSnakeEncodingConfig()), w=7, h=7, num_players=3
            ),
            "preset_flat": _config(
                flat(PresetBattleSnakeEncodingConfig()), w=7, h=7, num_players=2
            ),
            "restricted": _config(
                PresetRestrictedEncodingConfig(), w=9, h=9, num_players=4, view_radius=3
            ),
            "restricted_centered": _config(
                centered(PresetRestrictedEncodingConfig()),
                w=9,
                h=9,
                num_players=3,
                view_radius=3,
            ),
            "restricted_uncompressed": _config(
                uncompressed(PresetRestrictedEncodingConfig()),
                w=9,
                h=9,
                num_players=3,
                view_radius=2,
            ),
            "restricted_wrapped": _config(
                with_lasers(PresetRestrictedEncodingConfig()),
                w=9,
                h=9,
                num_players=3,
                view_radius=3,
                wrapped=True,
            ),
            "restricted_wrapped_centered": _config(
                centered(PresetRestrictedEncodingConfig()),
                w=9,
                h=9,
                num_players=2,
                view_radius=3,
                wrapped=True,
            ),
            "blackout": hisss.blackout27_config(),
            "laser": _config(
                with_lasers(PresetBattleSnakeEncodingConfig()),
                w=7,
                h=7,
                num_players=3,
                laser=True,
            ),
            "royale": _config(
                PresetBattleSnakeEncodingConfig(),
                w=7,
                h=7,
                num_players=2,
                royale=True,
                shrink_n_turns=2,
            ),
            "constrictor": _config(
                SimpleConstrictorEncodingConfig(),
                w=7,
                h=7,
                num_players=2,
                constrictor=True,
            ),
            "constrictor_preset": _config(
                PresetConstrictorEncodingConfig(),
                w=7,
                h=7,
                num_players=3,
                constrictor=True,
            ),
            "wrapped": _config(
                PresetBattleSnakeEncodingConfig(), w=7, h=7, num_players=2, wrapped=True
            ),
        }

    def test_observations_and_symmetries(self):
        for name, config in self.encodings().items():
            config.all_actions_legal = False
            with self.subTest(encoding=name):
                batch = BattleSnakeBatch(config, 4, seed=3)
                singles = _singles(config, 4, seed=3)
                rng = np.random.default_rng(3)
                for step in range(12):
                    if step % 4 == 0:
                        count = batch.get_symmetry_count()
                        for symmetry in sorted(
                            {0, 1, 2, 3, 5, 7, count - 1, min(8, count - 1)}
                        ):
                            obs, perm, inv_perm = batch.get_obs(symmetry)
                            for i, game in enumerate(singles):
                                if game.is_terminal():
                                    self.assertFalse(obs[i].any())
                                    continue
                                single_obs, single_perm, single_inv = game.get_obs(
                                    symmetry
                                )
                                np.testing.assert_array_equal(
                                    single_obs, obs[i, game.players_at_turn()]
                                )
                                not_at_turn = [
                                    p
                                    for p in range(game.num_players)
                                    if p not in game.players_at_turn()
                                ]
                                self.assertFalse(obs[i, not_at_turn].any())
                                self.assertEqual(single_perm, perm)
                                self.assertEqual(single_inv, inv_perm)
                    actions = _random_actions(batch.legal_actions(), rng)
                    batch.step(actions)
                    for i, game in enumerate(singles):
                        if game.is_terminal():
                            continue
                        _, done, _ = game.step(
                            tuple(actions[i, p] for p in game.players_at_turn())
                        )
                        if done:
                            game.reset()
                batch.close()
                _close(singles)

    def test_temperatures_are_not_supported(self):
        ec = SimpleBattleSnakeEncodingConfig()
        ec.temperature_input = True
        batch = BattleSnakeBatch(_config(ec, w=7, h=7, num_players=2), 2)
        with self.assertRaises(ValueError):
            batch.get_obs()
        batch.close()


class TestBatchApi(unittest.TestCase):
    def test_illegal_actions_change_nothing(self):
        # snake 0 starts in the corner: LEFT and DOWN leave the board, UP runs into its neck
        config = _config(
            w=7,
            h=7,
            num_players=2,
            all_actions_legal=False,
            init_snake_pos={0: [[0, 0], [0, 1], [0, 2]], 1: [[5, 5], [5, 4], [5, 3]]},
            init_food_pos=[[3, 3]],
            init_snake_len=[3, 3],
        )
        batch = BattleSnakeBatch(config, 4, seed=4)
        states = [batch.get_state(i) for i in range(4)]
        legal = batch.legal_actions()
        np.testing.assert_array_equal([False, True, False, False], legal[2, 0])
        actions = _random_actions(legal, np.random.default_rng(4))
        actions[2, 0] = hisss.LEFT
        with self.assertRaises(ValueError):
            batch.step(actions)
        self.assertEqual(states, [batch.get_state(i) for i in range(4)])
        with self.assertRaises(ValueError):
            batch.step(np.zeros((3, 2), dtype=int))
        batch.close()
        batch = BattleSnakeBatch(_config(w=7, h=7, num_players=2), 2)
        with self.assertRaises(ValueError):
            batch.step(np.full((2, 2), 7))
        batch.close()

    def test_reset(self):
        config = _config(w=7, h=7, num_players=2, all_actions_legal=False)
        batch = BattleSnakeBatch(config, 4, auto_reset=False, seed=5)
        singles = _singles(config, 4, seed=5)
        rng = np.random.default_rng(5)
        for _ in range(5):
            actions = _random_actions(batch.legal_actions(), rng)
            batch.step(actions)
            for i, game in enumerate(singles):
                if not game.is_terminal():
                    game.step(tuple(actions[i, p] for p in game.players_at_turn()))
        batch.reset([1, 3])
        singles[1].reset()
        singles[3].reset()
        for i, game in enumerate(singles):
            self.assertEqual(game.get_state(), batch.get_state(i))
        batch.reset(np.array([True, False, False, False]))
        singles[0].reset()
        batch.reset()
        for game in singles:
            game.reset()
        for i, game in enumerate(singles):
            self.assertEqual(game.get_state(), batch.get_state(i))
        with self.assertRaises(IndexError):
            batch.reset([4])
        batch.close()
        _close(singles)

    def test_seeds(self):
        config = _config(
            w=7, h=7, num_players=2, all_actions_legal=False, food_spawn_chance=60
        )
        batch = BattleSnakeBatch(config, 3, seed=6)
        singles = _singles(config, 3, seed=6)
        batch.set_seed(100)
        for i, game in enumerate(singles):
            game.set_seed(100 + i)
        rng = np.random.default_rng(6)
        for _ in range(15):
            actions = _random_actions(batch.legal_actions(), rng)
            batch.step(actions)
            for i, game in enumerate(singles):
                if game.is_terminal():
                    continue
                _, done, _ = game.step(
                    tuple(actions[i, p] for p in game.players_at_turn())
                )
                if done:
                    game.reset()
        for i, game in enumerate(singles):
            self.assertEqual(game.get_state(), batch.get_state(i))
        batch.set_seed([1, 2, 3])
        with self.assertRaises(ValueError):
            batch.set_seed([1, 2])
        batch.close()
        _close(singles)

    def test_get_and_set_state(self):
        config = hisss.standard_config()
        batch = BattleSnakeBatch(config, 3, seed=7)
        other = BattleSnakeGame(config)
        other.step((hisss.UP, hisss.DOWN, hisss.LEFT, hisss.RIGHT))
        batch.set_state(1, other.get_state())
        self.assertEqual(other.get_state(), batch.get_state(1))
        copy = batch.game(1)
        self.assertTrue(copy == other)
        self.assertEqual(other.turns_played, copy.turns_played)
        copy.close()
        other.close()
        with self.assertRaises(IndexError):
            batch.game(3)
        batch.close()

    def test_set_state_does_not_use_global_random_numbers(self):
        config = hisss.standard_config()
        hisss.set_seed(8)
        expected = BattleSnakeGame(config).get_state()
        batch = BattleSnakeBatch(config, 1, seed=9)
        state = batch.get_state(0)
        hisss.set_seed(8)
        batch.set_state(0, state)
        self.assertEqual(expected, BattleSnakeGame(config).get_state())
        batch.close()

    def test_rewards(self):
        standard = _config(w=7, h=7, num_players=2)
        standard.reward_cfg.living_reward = 0.1
        kill = hisss.standard_config()
        kill.reward_cfg = KillBattleSnakeRewardConfig()
        for config in [standard, kill]:
            config.all_actions_legal = False
            batch = BattleSnakeBatch(config, 4, seed=10)
            singles = _singles(config, 4, seed=10)
            rng = np.random.default_rng(10)
            for _ in range(60):
                actions = _random_actions(batch.legal_actions(), rng)
                rewards, _ = batch.step(actions)
                for i, game in enumerate(singles):
                    single_rewards, done, _ = game.step(
                        tuple(actions[i, p] for p in game.players_at_turn())
                    )
                    np.testing.assert_allclose(single_rewards, rewards[i])
                    if done:
                        game.reset()
            batch.close()
            _close(singles)
        cooperation = _config(
            w=7, h=7, num_players=2, reward_cfg=CooperationBattleSnakeRewardConfig()
        )
        with self.assertRaises(ValueError):
            BattleSnakeBatch(cooperation, 2)

    def test_close(self):
        batch = BattleSnakeBatch(hisss.duel_config(), 2)
        batch.close()
        batch.close()
        self.assertTrue(batch.is_closed)
        with self.assertRaises(ValueError):
            batch.step(np.zeros((2, 2), dtype=int))
        with self.assertRaises(ValueError):
            batch.get_obs()
        with BattleSnakeBatch(hisss.duel_config(), 2) as batch:
            self.assertEqual(2, len(batch))
        self.assertTrue(batch.is_closed)

    def test_freed_by_garbage_collection(self):
        batch = BattleSnakeBatch(hisss.duel_config(), 2)
        finalizer = batch._finalizer
        del batch
        gc.collect()
        self.assertFalse(finalizer.alive)

    def test_invalid_number_of_games(self):
        with self.assertRaises(ValueError):
            BattleSnakeBatch(hisss.duel_config(), 0)


_CHILD = textwrap.dedent(
    """
    import sys
    import numpy as np
    import hisss

    batch = hisss.BattleSnakeBatch(hisss.blackout27_config(), 2000, num_threads=4, seed=0)
    print("ready", flush=True)
    rng = np.random.default_rng(0)
    if sys.argv[1] == "loop":
        while True:
            batch.step(rng.integers(0, 4, size=(2000, 4)))
            batch.get_obs()
    print("exit without close", flush=True)
    """
)


@unittest.skipIf(
    sys.platform == "win32", "signals and fork work differently on Windows"
)
class TestBatchRobustness(unittest.TestCase):
    def start(self, mode: str) -> subprocess.Popen:
        process = subprocess.Popen(
            [sys.executable, "-c", _CHILD, mode],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert process.stdout is not None
        self.assertEqual("ready", process.stdout.readline().strip())
        return process

    def test_ctrl_c_during_steps(self):
        # Ctrl+C interrupts the program after the current call, the program ends normally without hanging
        process = self.start("loop")
        time.sleep(0.5)
        process.send_signal(signal.SIGINT)
        try:
            _, stderr = process.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
            self.fail("the program did not end after Ctrl+C")
        self.assertIn("KeyboardInterrupt", stderr)
        self.assertNotIn("Segmentation", stderr)
        self.assertNotIn("terminate called", stderr)

    def test_exit_without_close(self):
        process = self.start("exit")
        try:
            stdout, stderr = process.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
            self.fail("the program did not end")
        self.assertEqual(0, process.returncode, stderr)
        self.assertIn("exit without close", stdout)

    @unittest.skipIf(not hasattr(os, "fork"), "needs fork")
    def test_batch_in_forked_process(self):
        # a forked process has a copy of the batch, which works without any threads of the parent
        global _FORKED_BATCH
        _FORKED_BATCH = BattleSnakeBatch(
            hisss.standard_config(), 64, num_threads=4, seed=11
        )
        _FORKED_BATCH.step(np.zeros((64, 4), dtype=int))
        context = multiprocessing.get_context("fork")
        with context.Pool(2) as pool:
            results = pool.map(_step_in_child, [0, 1])
        self.assertEqual(results[0], results[1])
        self.assertEqual(results[0], _step_in_child(0))
        _FORKED_BATCH.close()
        _FORKED_BATCH = None


_FORKED_BATCH: BattleSnakeBatch | None = None


def _step_in_child(index: int) -> list:
    batch = _FORKED_BATCH
    assert batch is not None
    rewards, done = batch.step(
        np.zeros((batch.num_games, batch.num_players), dtype=int)
    )
    obs, _, _ = batch.get_obs()
    return [rewards.tolist(), done.tolist(), float(obs.sum())]
