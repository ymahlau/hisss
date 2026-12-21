"""Many games that are stepped and encoded together in C++, spread over several threads.

The worker threads only live during a single call: every call starts its threads and waits for all of them before it
returns. A call always finishes completely, also if the program is interrupted with Ctrl+C, which Python handles after
the call. No thread survives a call, and the memory of the games is freed automatically when the batch is garbage
collected or the program ends.
"""

import ctypes as ct
import math
import os
import weakref
from collections.abc import Sequence

import numpy as np

from hisss.cpp.lib import CPP_LIB
from hisss.game.battlesnake import (
    BattleSnakeGame,
    _action_permutation,
    _cpp_obs_shape,
    _init_arguments,
    set_seed,
)
from hisss.game.config import (
    BattleSnakeConfig,
    encoding_layer_indices,
    post_init_battlesnake_cfg,
    validate_battlesnake_cfg,
)
from hisss.game.encoding import layers_per_enemy, layers_per_player, num_layers_general
from hisss.game.rewards import (
    KillBattleSnakeRewardConfig,
    StandardBattleSnakeRewardConfig,
)
from hisss.game.state import BattleSnakeState
from hisss.game.utils import int_to_perm

# the flags of the encoding in the order of batch_encode_cpp
_ENCODING_FLAGS = [
    "include_current_food",
    "include_next_food",
    "include_board",
    "include_number_of_turns",
    "compress_enemies",
    "include_snake_body_as_one_hot",
    "include_snake_body",
    "include_snake_head",
    "include_snake_tail",
    "include_snake_health",
    "include_snake_length",
    "centered",
    "include_distance_map",
    "include_area_control",
    "include_food_distance",
    "include_hazards",
    "include_tail_distance",
    "include_num_food_on_board",
    "include_lasers",
]


def _pointer(arr: np.ndarray, ctype):
    return arr.ctypes.data_as(ct.POINTER(ctype))


def _check(code: int) -> None:
    if code != 0:
        raise RuntimeError("An error occurred in the C++ code of the batch")


class BattleSnakeBatch:
    """Many games with the same configuration, which are stepped and encoded together in C++, in parallel threads.

    A batch has the same rules and random numbers as single games: after ``hisss.set_seed(seed)``, a batch of ``n``
    games is the same as ``n`` games of :class:`BattleSnakeGame` created one after another, and stays the same with the
    same actions. The results do not depend on the number of threads.

    The arrays have one row for every game and one column for every snake. Actions of snakes that are not at turn are
    ignored, and the observations of snakes that are not at turn are zero.

    With ``auto_reset``, a game that ends in a step is reset at once: :meth:`step` returns its final rewards and
    ``done``, and :meth:`final_game` returns the game as it ended. Without ``auto_reset``, a game that ended stays as it
    is until :meth:`reset`.

    Example:
        >>> batch = hisss.BattleSnakeBatch(hisss.standard_config(), num_games=256, seed=0)
        >>> obs, _, _ = batch.get_obs()
        >>> actions = policy(obs)  # shape (256, 4)
        >>> rewards, done = batch.step(actions)
        >>> batch.close()

    Args:
        config: The configuration of all games. Only the standard and the kill rewards are supported.
        num_games: Number of games.
        num_threads: Number of threads, the number of CPU cores by default.
        auto_reset: Whether a game that ends is reset at once.
        seed: If given, :func:`hisss.set_seed` is called with it before the games are created.

    Raises:
        ValueError: If the configuration is not supported by a batch.
    """

    def __init__(
        self,
        config: BattleSnakeConfig,
        num_games: int,
        num_threads: int | None = None,
        auto_reset: bool = True,
        seed: int | None = None,
    ):
        if num_games < 1:
            raise ValueError("A batch needs at least one game")
        post_init_battlesnake_cfg(config)
        validate_battlesnake_cfg(config)
        reward_cfg = config.reward_cfg
        if type(reward_cfg) is StandardBattleSnakeRewardConfig:
            reward_type = 0
        elif type(reward_cfg) is KillBattleSnakeRewardConfig:
            if reward_cfg.living_reward != 0 or reward_cfg.terminal_reward != 1:
                raise ValueError(
                    "The kill rewards need a living reward of 0 and a terminal reward of 1"
                )
            reward_type = 1
        else:
            raise ValueError(
                f"A batch only supports the standard and the kill rewards, not {type(reward_cfg).__name__}"
            )
        self.cfg = config
        self.num_games = num_games
        self.num_players = config.num_players
        self.num_threads = (
            num_threads if num_threads is not None else (os.cpu_count() or 1)
        )
        self.auto_reset = auto_reset
        if seed is not None:
            set_seed(seed)
        args, keep_alive = _init_arguments(config)
        pointer = CPP_LIB.lib.batch_create_cpp(
            num_games,
            self.num_threads,
            config.all_actions_legal,
            reward_type,
            float(reward_cfg.living_reward),
            float(reward_cfg.terminal_reward),
            auto_reset,
            *args,
        )
        del keep_alive
        if not pointer:
            raise ValueError("Not enough space to place snakes on the board")
        self._pointer = pointer
        # frees the games when the batch is closed, garbage collected or the program ends, but never twice
        self._finalizer = weakref.finalize(self, CPP_LIB.lib.batch_close_cpp, pointer)
        g, p = num_games, self.num_players
        self._alive = np.zeros((g, p), dtype=bool)
        self._at_turn = np.zeros((g, p), dtype=bool)
        self._legal = np.zeros((g, p, 4), dtype=bool)
        self._done = np.zeros(g, dtype=bool)
        self._info_valid = False
        # observations
        self._obs_shape = _cpp_obs_shape(config)
        self._restricted = config.view_radius is not None
        self._view_mask = self._restricted and config.ec.include_view_mask
        layers = encoding_layer_indices(config)
        codes = np.zeros(self._obs_shape[2], dtype=ct.c_int)
        if self._restricted:
            # the same layers as BattleSnakeGame._restrict_view
            if "current_food" in layers:
                codes[layers["current_food"]] = 2
            if "hazards" in layers:
                codes[layers["hazards"]] = 1
            for player in range(1, self.num_players):
                for name in ["snake_health", "snake_length", "tail_distance"]:
                    if f"{player}_{name}" in layers:
                        codes[layers[f"{player}_{name}"]] = 3
                for name in [
                    "snake_body",
                    "snake_body_as_one_hot",
                    "snake_head",
                    "snake_tail",
                ]:
                    if f"{player}_{name}" in layers:
                        codes[layers[f"{player}_{name}"]] = 1
        self._layer_codes = codes
        self._flags = np.asarray(
            [bool(getattr(config.ec, name)) for name in _ENCODING_FLAGS], dtype=bool
        )

    # ------------------------------------------------------------------ helpers
    @property
    def is_closed(self) -> bool:
        """Whether the batch is closed."""
        return not self._finalizer.alive

    def _batch(self):
        if self.is_closed:
            raise ValueError("Cannot call function on closed batch")
        return self._pointer

    def _update_info(self) -> None:
        if not self._info_valid:
            _check(
                CPP_LIB.lib.batch_info_cpp(
                    self._batch(),
                    _pointer(self._alive, ct.c_bool),
                    _pointer(self._at_turn, ct.c_bool),
                    _pointer(self._legal, ct.c_bool),
                    _pointer(self._done, ct.c_bool),
                )
            )
            self._info_valid = True

    def _game_index(self, game: int) -> int:
        if not 0 <= game < self.num_games:
            raise IndexError(f"Game index out of range: {game}")
        return game

    def __len__(self) -> int:
        return self.num_games

    # ------------------------------------------------------------------ status
    def alive(self) -> np.ndarray:
        """Bool array of shape ``(num_games, num_players)``: whether each snake is alive."""
        self._update_info()
        return self._alive.copy()

    def at_turn(self) -> np.ndarray:
        """Bool array of shape ``(num_games, num_players)``: whether each snake is at turn, alive and with a legal
        action, as :meth:`BattleSnakeGame.players_at_turn`.
        """
        self._update_info()
        return self._at_turn.copy()

    def legal_actions(self) -> np.ndarray:
        """Bool array of shape ``(num_games, num_players, 4)``: whether each action (UP, RIGHT, DOWN, LEFT) of each
        snake is legal, as :meth:`BattleSnakeGame.available_actions`.
        """
        self._update_info()
        return self._legal.copy()

    def done(self) -> np.ndarray:
        """Bool array of shape ``(num_games,)``: whether each game has ended."""
        self._update_info()
        return self._done.copy()

    # ------------------------------------------------------------------ steps
    def step(
        self, actions: np.ndarray | Sequence[Sequence[int]]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Perform a step in every game.

        Args:
            actions: Integer array of shape ``(num_games, num_players)`` with the action of every snake. Actions of
                snakes that are not at turn are ignored.

        Returns:
            The rewards as a float array of shape ``(num_games, num_players)`` and whether each game ended in this
            step (or has ended before, without ``auto_reset``), as a bool array of shape ``(num_games,)``.

        Raises:
            ValueError: If the shape is wrong or an action of a snake at turn is not legal. Then no game changes.
        """
        batch = self._batch()
        actions_arr = np.ascontiguousarray(actions, dtype=ct.c_int)
        if actions_arr.shape != (self.num_games, self.num_players):
            raise ValueError(
                f"Expected actions of shape {(self.num_games, self.num_players)}, got {actions_arr.shape}"
            )
        rewards = np.zeros((self.num_games, self.num_players), dtype=np.float64)
        done = np.zeros(self.num_games, dtype=bool)
        code = CPP_LIB.lib.batch_step_cpp(
            batch,
            _pointer(actions_arr, ct.c_int),
            _pointer(rewards, ct.c_double),
            _pointer(done, ct.c_bool),
        )
        if code > 0:
            raise ValueError(
                f"An action in game {code - 1} is not legal: {actions_arr[code - 1].tolist()}"
            )
        self._info_valid = False
        _check(code)
        return rewards, done

    def reset(self, games: np.ndarray | Sequence[int] | None = None) -> None:
        """Reset games, like :meth:`BattleSnakeGame.reset`. The games keep their random number generators.

        Args:
            games: Indices of the games, or a bool array of shape ``(num_games,)``. None resets all games.
        """
        batch = self._batch()
        if games is None:
            which = None
        else:
            selection = np.asarray(games)
            if selection.dtype == bool:
                if selection.shape != (self.num_games,):
                    raise ValueError(f"Expected a mask of shape {(self.num_games,)}")
                which_arr = np.ascontiguousarray(selection)
            else:
                which_arr = np.zeros(self.num_games, dtype=bool)
                which_arr[[self._game_index(int(i)) for i in selection.reshape(-1)]] = (
                    True
                )
            which = _pointer(which_arr, ct.c_bool)
        self._info_valid = False
        _check(CPP_LIB.lib.batch_reset_cpp(batch, which))

    def set_seed(self, seed: int | Sequence[int]) -> None:
        """Seed the random number generators of the games, like :meth:`BattleSnakeGame.set_seed`.

        Args:
            seed: One seed for every game, or a single seed: then game ``i`` gets the seed ``seed + i``.
        """
        batch = self._batch()
        if isinstance(seed, (int, np.integer)):
            seeds = np.arange(self.num_games, dtype=np.int64) + int(seed)
        else:
            seeds = np.asarray(seed, dtype=np.int64)
            if seeds.shape != (self.num_games,):
                raise ValueError(f"Expected {self.num_games} seeds")
        seeds_arr = np.ascontiguousarray(
            seeds.astype(np.int64) % (2**31), dtype=ct.c_int
        )
        _check(CPP_LIB.lib.batch_set_seeds_cpp(batch, _pointer(seeds_arr, ct.c_int)))

    # ------------------------------------------------------------------ observations
    def get_symmetry_count(self) -> int:
        """Number of symmetries, see :meth:`BattleSnakeGame.get_symmetry_count`."""
        if self.cfg.ec.compress_enemies:
            return 8
        return 8 * math.factorial(self.num_players - 1)

    def get_obs(
        self, symmetry: int | None = 0
    ) -> tuple[np.ndarray, dict[int, int], dict[int, int]]:
        """The observations of all snakes in all games, the same as :meth:`BattleSnakeGame.get_obs`.

        Args:
            symmetry: Index of the symmetry, applied to all games. ``None`` chooses a random symmetry.

        Returns:
            The observations as a float32 array of shape ``(num_games, num_players, width, height, channels)``, or
            ``(num_games, num_players, width * height * channels)`` with ``flatten``, and the mapping of the actions
            to the actions in the observation and back. The observations of snakes that are not at turn, and of games
            that have ended, are zero.

        Raises:
            ValueError: If the encoding needs temperatures, which a batch does not support.
        """
        batch = self._batch()
        ec = self.cfg.ec
        if ec.temperature_input:
            raise ValueError("A batch does not support temperatures in the encoding")
        if symmetry is None:
            symmetry = np.random.randint(self.get_symmetry_count())
        x_dim, y_dim, z_raw = self._obs_shape
        z_out = z_raw + int(self._view_mask)
        obs = np.zeros(
            (self.num_games, self.num_players, x_dim, y_dim, z_out), dtype=np.float32
        )
        _check(
            CPP_LIB.lib.batch_encode_cpp(
                batch,
                _pointer(obs, ct.c_float),
                x_dim,
                y_dim,
                z_raw,
                _pointer(self._flags, ct.c_bool),
                float(ec.fixed_food_spawn_chance),
                self.cfg.view_radius if self._restricted else -1,
                _pointer(self._layer_codes, ct.c_int),
                self._view_mask,
            )
        )
        # the symmetry, the same as BattleSnakeGame.get_obs
        sym_rot = symmetry % 8
        flip = sym_rot % 2 == 1
        num_rot = sym_rot // 2
        if not ec.compress_enemies and self.num_players > 2:
            enemy_perm = int_to_perm(symmetry // 8, self.num_players - 1)
            offset = num_layers_general(ec) + layers_per_player(ec)
            per_enemy = layers_per_enemy(ec)
            left, right = [], []
            for sub_layer in range(per_enemy):
                for enemy in range(self.num_players - 1):
                    left.append(offset + enemy * per_enemy + sub_layer)
                for idx in enemy_perm:
                    right.append(offset + idx * per_enemy + sub_layer)
            obs[..., left] = obs[..., right]
        if num_rot or flip:
            obs = np.rot90(obs, k=num_rot, axes=(-3, -2))
            if flip:
                obs = np.flip(obs, axis=-2)
            obs = np.ascontiguousarray(obs)
        perm, inv_perm = _action_permutation(num_rot, flip, self.cfg.num_actions)
        if ec.flatten:
            obs = obs.reshape(self.num_games, self.num_players, -1)
        return obs, perm, inv_perm

    # ------------------------------------------------------------------ single games
    def _wrap(self, state_p) -> BattleSnakeGame:
        game = BattleSnakeGame(self.cfg, state_p=state_p)
        game.turns_played = CPP_LIB.lib.turn_cpp(state_p)
        return game

    def game(self, game: int) -> BattleSnakeGame:
        """A copy of a game as a :class:`BattleSnakeGame`, for example to draw or export it. Close it when it is not
        needed anymore.
        """
        state_p = CPP_LIB.lib.batch_copy_game_cpp(
            self._batch(), self._game_index(game), False
        )
        if not state_p:
            raise RuntimeError("The game could not be copied")
        return self._wrap(state_p)

    def final_game(self, game: int) -> BattleSnakeGame | None:
        """A copy of the game as it ended in the last step, before it was reset automatically, or None if the game
        did not end in the last step.
        """
        state_p = CPP_LIB.lib.batch_copy_game_cpp(
            self._batch(), self._game_index(game), True
        )
        return self._wrap(state_p) if state_p else None

    def get_state(self, game: int) -> BattleSnakeState:
        """The state of a game, see :meth:`BattleSnakeGame.get_state`."""
        copy = self.game(game)
        try:
            return copy.get_state()
        finally:
            copy.close()

    def set_state(self, game: int, state: BattleSnakeState) -> None:
        """Load a state into a game, see :meth:`BattleSnakeGame.set_state`. The game keeps its random numbers."""
        batch = self._batch()
        index = self._game_index(game)
        # a copy of the game, a new game would take random numbers from hisss.set_seed
        temporary = self.game(index)
        try:
            temporary.set_state(state)
            _check(CPP_LIB.lib.batch_set_game_cpp(batch, index, temporary.state_p))
        finally:
            temporary.close()
        self._info_valid = False

    # ------------------------------------------------------------------ closing
    def close(self) -> None:
        """Free the games. Closing a batch twice has no effect, and a batch that is not closed is freed when it is
        garbage collected or the program ends.
        """
        self._finalizer()

    def __enter__(self) -> "BattleSnakeBatch":
        return self

    def __exit__(self, *args) -> None:
        self.close()
