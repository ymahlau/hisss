import ctypes as ct
import itertools
import math
import random
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Optional

import numpy as np

from hisss.cpp.lib import CPP_LIB
from hisss.game.state import (
    CAUSE_INT_TO_STR,
    CAUSE_STR_TO_INT,
    BattleSnakeState,
    EliminationEvent,
    Laser,
)
from hisss.game.config import (
    BattleSnakeConfig,
    encoding_layer_indices,
    post_init_battlesnake_cfg,
    validate_battlesnake_cfg,
)
from hisss.game.encoding import num_layers_general, layers_per_player, layers_per_enemy
from hisss.game.rewards import get_battlesnake_reward_func_from_cfg
from hisss.game.utils import int_to_perm

if TYPE_CHECKING:
    from hisss.game.drawing import BoardImage


def set_seed(seed: int):
    """Seed the random numbers of new games. The simulation uses random numbers for the start positions, the food and
    the shrinking of the board in the royale mode. With the same seed and the same actions, a game created after this
    call is the same every time.

    Every game has its own random number generators: a new game copies the seeded generators, which then continue
    with an independent stream for the next game. :meth:`BattleSnakeGame.set_seed` seeds an existing game.

    Args:
        seed: The seed.
    """
    CPP_LIB.lib.set_seed(seed)


#: Constant representing the UP-direction in the Grid world
UP: int = 0

#: Constant representing the RIGHT-direction in the Grid world
RIGHT: int = 1

#: Constant representing the DOWN-direction in the Grid world
DOWN: int = 2

#: Constant representing the LEFT-direction in the Grid world
LEFT: int = 3


def _init_arguments(cfg: BattleSnakeConfig) -> tuple[tuple, list]:
    """The arguments of ``init_cpp`` for a configuration, without the source of the random number generators.

    Returns:
        The arguments, and the arrays that must stay alive as long as the arguments are used.
    """
    # snakes
    spawn_snakes_randomly = True if cfg.init_snake_pos is None else False
    if cfg.init_snake_pos is not None:
        # find the longest body, this determines the array shape
        snake_pos = {}  # we need a separate dict to not alter the config object
        body_lengths = []
        for s in range(cfg.num_players):
            cur_snake_pos = []
            for pos in cfg.init_snake_pos[s]:
                cur_snake_pos.append((pos[0], pos[1]))
            cur_snake_pos = list(dict.fromkeys(cur_snake_pos))  # remove duplicates
            snake_pos[s] = cur_snake_pos
            body_lengths.append(len(cur_snake_pos))
        max_body_len = max(body_lengths)
        body_len_arr = np.asarray(body_lengths, dtype=ct.c_int)
        body_len_p = body_len_arr.ctypes.data_as(ct.POINTER(ct.c_int))
        snake_pos_arr = (
            np.zeros(shape=(cfg.num_players, max_body_len, 2), dtype=ct.c_int) - 1
        )
        for s in range(cfg.num_players):  # convert dictionary to numpy array
            for i, pos in enumerate(snake_pos[s]):
                snake_pos_arr[s, i, 0] = pos[0]
                snake_pos_arr[s, i, 1] = pos[1]
        snake_pos_p = snake_pos_arr.ctypes.data_as(ct.POINTER(ct.c_int))
    else:
        body_len_p = ct.cast(0, ct.POINTER(ct.c_int))  # NULL-Pointer
        snake_pos_p = ct.cast(0, ct.POINTER(ct.c_int))  # NULL-Pointer
        max_body_len = -1
    # snake length
    snake_len_arr = np.asarray(cfg.init_snake_len, dtype=ct.c_int)
    snake_health_arr = np.asarray(cfg.init_snake_health, dtype=ct.c_int)
    if cfg.constrictor:
        # The constrictor stage also runs on initialization. Snakes get max health and
        # grow by one segment if their tail is not stacked (only possible with custom start positions).
        snake_health_arr = np.asarray(cfg.max_snake_health, dtype=ct.c_int)
        if cfg.init_snake_pos is not None:
            for s in range(cfg.num_players):
                num_cells = len(snake_pos[s])
                if 2 <= snake_len_arr[s] <= num_cells:
                    snake_len_arr[s] += 1
    snake_len_p = snake_len_arr.ctypes.data_as(ct.POINTER(ct.c_int))
    # snakes alive
    snake_alive_arr = np.asarray(cfg.init_snakes_alive, dtype=bool)
    snake_alive_p = snake_alive_arr.ctypes.data_as(ct.POINTER(ct.c_bool))
    # health
    snake_health_p = snake_health_arr.ctypes.data_as(ct.POINTER(ct.c_int))
    snake_max_health_arr = np.asarray(cfg.max_snake_health, dtype=ct.c_int)
    snake_max_health_p = snake_max_health_arr.ctypes.data_as(ct.POINTER(ct.c_int))
    # food
    if cfg.init_food_pos is None:
        num_init_food = -1  # -1 is signal for random food spawning
        food_pos_p = ct.cast(0, ct.POINTER(ct.c_int))  # NULL-Pointer
    elif not cfg.init_food_pos:
        num_init_food = (
            -2
        )  # flag to indicate that no food should be spawned at beginning
        food_pos_p = ct.cast(0, ct.POINTER(ct.c_int))
    else:
        num_init_food = len(cfg.init_food_pos)
        np_arr = np.asarray(cfg.init_food_pos, dtype=ct.c_int)
        food_pos_p = np_arr.ctypes.data_as(ct.POINTER(ct.c_int))
    # food spawn turns: NULL lets C++ fill in init_turns_played as fallback
    food_spawn_turns_p = ct.cast(0, ct.POINTER(ct.c_int))
    # hazards, we need to transpose because cpp uses flattened array (this is more efficient)
    hazard_arr = np.zeros(shape=(cfg.h, cfg.w), dtype=bool)
    if cfg.init_hazards is not None:
        for hazard_tile in cfg.init_hazards:
            hazard_arr[hazard_tile[1], hazard_tile[0]] = True
    hazards_p = hazard_arr.ctypes.data_as(ct.POINTER(ct.c_bool))
    keep_alive = [
        snake_len_arr,
        snake_health_arr,
        snake_alive_arr,
        snake_max_health_arr,
        hazard_arr,
    ]
    if cfg.init_snake_pos is not None:
        keep_alive += [body_len_arr, snake_pos_arr]
    if num_init_food > 0:
        keep_alive.append(np_arr)
    args = (
        cfg.w,
        cfg.h,
        cfg.num_players,
        cfg.min_food,
        cfg.food_spawn_chance,
        cfg.init_turns_played,
        spawn_snakes_randomly,
        body_len_p,
        max_body_len,
        snake_pos_p,
        num_init_food,
        food_pos_p,
        food_spawn_turns_p,
        snake_alive_p,
        snake_health_p,
        snake_len_p,
        snake_max_health_p,
        cfg.wrapped,
        cfg.royale,
        cfg.shrink_n_turns,
        cfg.hazard_damage,
        hazards_p,
        cfg.constrictor,
        cfg.laser,
        cfg.laser_body_damage,
        cfg.laser_head_damage,
    )
    return args, keep_alive


def _cpp_obs_shape(cfg: BattleSnakeConfig) -> tuple[int, int, int]:
    """Shape of the encoding computed by the C++ library, without the view mask layer."""
    num_enemies = 1 if cfg.ec.compress_enemies else (cfg.num_players - 1)
    offset = num_layers_general(cfg.ec) + layers_per_player(cfg.ec)
    z_dim = offset + num_enemies * layers_per_enemy(cfg.ec)
    width = cfg.w
    height = cfg.h
    if cfg.ec.centered:
        width = 2 * cfg.w - 1
        height = 2 * cfg.h - 1
    elif not cfg.wrapped:  # wrapped does not have a border
        # +1 on every side for border of field
        width = cfg.w + 2
        height = cfg.h + 2
    return width, height, z_dim


def _action_permutation(
    num_rot: int, flip: bool, num_actions: int
) -> tuple[dict[int, int], dict[int, int]]:
    """Mapping of the actions on the board to the actions in a rotated and flipped observation, and back."""
    # offset of a counterclockwise rotation of 90 degrees is -1, a flip swaps UP and DOWN
    # original: UP=0, RIGHT=1, DOWN=2, LEFT=3
    action_offset: int = -num_rot
    perm, inv_perm = dict(), dict()
    for a in range(num_actions):
        a_new = (a + action_offset) % num_actions
        if flip:
            if a_new == 2:
                a_new = 0
            elif a_new == 0:
                a_new = 2
        perm[a] = a_new
        inv_perm[a_new] = a
    return perm, inv_perm


class BattleSnakeGame:
    """Battlesnake game environment backed by a C++ simulation engine.

    Wraps a heap-allocated C++ ``GameState`` object.  Always call :meth:`close`
    when the environment is no longer needed — or use it as a context manager —
    to free the underlying C++ memory.  :meth:`__del__` provides a fallback but
    is not guaranteed to run promptly.

    Attributes:
        cfg: Game configuration used to create this environment.
        turns_played: Number of turns elapsed since the last :meth:`reset`.
        is_closed: Whether :meth:`close` has already been called.
        layer_explanation: Mapping from channel name to index in the observation
            tensor returned by :meth:`get_obs`.
    """

    def __init__(
        self,
        cfg: BattleSnakeConfig,
        state_p=None,  # Optional[ct.POINTER(Struct)],
    ):
        """Initialise a new BattleSnakeGame.

        Args:
            cfg: Configuration dataclass that controls board size, number of
                players, food rules, game mode, encoding, and rewards.
            state_p: Optional pre-existing C++ game-state pointer.  When
                ``None`` (the default) a fresh game is created from *cfg*.
                Pass an existing pointer only when cloning an environment
                internally.

        Note:
            :func:`post_init_battlesnake_cfg` and
            :func:`validate_battlesnake_cfg` are called automatically when
            *state_p* is ``None``.
        """
        self.cfg = cfg
        self._cum_rewards = np.zeros(shape=(self.cfg.num_players,), dtype=float)
        self._last_actions: Optional[tuple[int, ...]] = None
        self.turns_played = 0
        self.is_closed = False
        self.cfg = cfg
        self.turns_played = self.cfg.init_turns_played
        # state pointer
        self.state_p = state_p
        if self.state_p is None:
            # this is the first time the game was started, run post init and validate
            post_init_battlesnake_cfg(self.cfg)
            validate_battlesnake_cfg(self.cfg)
            self.state_p = self._init_cpp()
        # buffers for the calls into C++ in every step, reused to avoid allocating arrays
        self._action_buffer = (ct.c_int * self.cfg.num_players)()
        self._alive_buffer = (ct.c_bool * self.cfg.num_players)()
        self._legal_buffer = (ct.c_int * self.cfg.num_actions)()
        # attributes for saving the current game state
        self.obs_dict: dict[int, np.ndarray] = dict()
        self.available_actions_save: dict[int, list[int]] = dict()
        self.players_at_turn_save: Optional[list[int]] = None
        self.players_at_turn_last: Optional[list[int]] = None  # property of last step
        self.players_alive_save: Optional[list[int]] = None
        self.players_alive_last: Optional[list[int]] = None  # property of last step
        self.reward_func = get_battlesnake_reward_func_from_cfg(self.cfg.reward_cfg)
        self.layer_explanation = encoding_layer_indices(self.cfg)

    @property
    def num_actions(self):
        """Number of actions available to each player (always 4: UP, RIGHT, DOWN, LEFT)."""
        return self.cfg.num_actions

    def available_joint_actions(self) -> list[tuple[int, ...]]:
        """Return every legal combination of actions for all players currently at turn.
        Legal actions may be restricted by actions that would lead to a certain death,
        depending on the game configuration.

        Returns:
            List of tuples, one entry per player at turn.  Each tuple element
            is an action index for the corresponding player returned by
            :meth:`players_at_turn`.
        """
        action_lists = []
        for player in range(self.num_players):
            current_list = self.available_actions(player)
            if current_list:
                action_lists.append(current_list)
        result = list(itertools.product(*action_lists))
        return result

    def illegal_actions(self, player: int) -> list[int]:
        """Return the action indices that are illegal for *player*.

        Args:
            player: Zero-based player index.

        Returns:
            List of action indices not present in :meth:`available_actions`.

        Raises:
            ValueError: If *player* is out of range.
        """
        if player < 0 or player >= self.num_players:
            raise ValueError(f"Snake index out of range: {player}")
        all_action_set = {i for i in range(self.num_actions)}
        legal_action_set: set[int] = set(self.available_actions(player))
        illegal_action_set = all_action_set - legal_action_set
        illegal_actions = list(illegal_action_set)
        return illegal_actions

    def illegal_joint_actions(self) -> list[tuple[int, ...]]:
        """Return every joint-action combination that is not fully legal.

        Returns:
            List of tuples that are absent from :meth:`available_joint_actions`.
        """
        action_lists = [
            [i for i in range(self.num_actions)] for _ in range(self.num_players)
        ]
        all_action_set: set[tuple[int, ...]] = set(itertools.product(*action_lists))
        available_joint_action_set: set[tuple[int, ...]] = set(
            self.available_joint_actions()
        )
        illegal_action_set = all_action_set - available_joint_action_set
        return list(illegal_action_set)

    def _init_cpp(self, rng_source=None):
        """Create a new C++ game state from the config and return it. The new state continues the random number
        generators of ``rng_source``, or copies the generators of hisss.set_seed if it is None.
        """
        args, _keep_alive = _init_arguments(self.cfg)
        state_p = CPP_LIB.lib.init_cpp(*args, rng_source)
        if not state_p:
            raise ValueError("Not enough space to place snakes on the board")
        return state_p

    def reset_saved_properties(self):
        """Clear all intra-turn caches (observations, available actions, player lists).

        Called automatically after each :meth:`step` and :meth:`reset`.  Only
        call this manually if you mutate the game state externally.
        """
        self.obs_dict: dict[int, np.ndarray] = dict()
        self.available_actions_save: dict[int, list[int]] = dict()
        self.players_at_turn_save = None
        self.players_at_turn_last = None
        self.players_alive_save = None
        self.players_alive_last = None

    def get_obs_shape(self, never_flatten=False) -> tuple[int, ...]:
        """Return the shape of a single-player observation tensor.

        Args:
            never_flatten: When ``True``, return the spatial shape
                ``(width, height, channels)`` even if the encoding config has
                ``flatten=True``.

        Returns:
            Tuple of ints describing the observation shape.  Returns a
            1-element tuple ``(n,)`` when the config requests flattening (and
            *never_flatten* is ``False``), otherwise ``(width, height, channels)``.

        Raises:
            ValueError: If the game has been closed.
        """
        if self.is_closed:
            raise ValueError("Cannot call function on closed game")
        width, height, z_dim = self._cpp_obs_shape()
        if self.cfg.ec.include_view_mask:
            z_dim += 1  # the view mask layer is appended in python
        # number of dim
        if self.cfg.ec.flatten and not never_flatten:
            dim = width * height * z_dim
            return tuple(
                [
                    dim,
                ]
            )
        return width, height, z_dim

    def _cpp_obs_shape(self) -> tuple[int, int, int]:
        return _cpp_obs_shape(self.cfg)

    def step(self, actions: tuple[int, ...]) -> tuple[np.ndarray, bool, dict]:
        """Advance the game by one turn.

        Args:
            actions: Joint action tuple — one action per player currently at
                turn, in the order returned by :meth:`players_at_turn`.
                Actions must come from :meth:`available_joint_actions`.

        Returns:
            A 3-tuple ``(rewards, done, info)`` where *rewards* is a
            ``float64`` array of shape ``(num_players,)``, *done* is ``True``
            when the game has reached a terminal state, and *info* is an empty
            dict (reserved for future use).

        Raises:
            Exception: If the game is already in a terminal state.
            ValueError: If the length of *actions* does not match the number
                of players at turn, or if *actions* is not a legal joint action.
        """
        if self.is_terminal():
            raise Exception("Cannot call step on terminal state")
        players = self.players_at_turn()
        if len(actions) != len(players):
            raise ValueError(f"Invalid action length: {actions}")
        for player, action in zip(players, actions):
            if action not in self.available_actions(player):
                raise ValueError(f"Calling step with non-legal actions: {actions}")
        reward, done, info = self._step(actions)
        self._cum_rewards += reward
        self._last_actions = actions
        self.turns_played += 1
        return reward, done, info

    def _step(
        self,
        actions: tuple[int, ...],
    ) -> tuple[np.ndarray, bool, dict]:
        # test if actions are actually legal to perform
        if self.is_closed:
            raise ValueError("Cannot call function on closed game")
        # fill actions of players not at turn with zeros
        action_buffer = self._action_buffer
        for player in range(self.num_players):
            action_buffer[player] = 0
        for player, action in zip(self.players_at_turn(), actions):
            action_buffer[player] = int(action)
        # shift player alive and at turn
        self.players_at_turn_last = self.players_at_turn()
        self.players_alive_last = self.players_alive()
        # perform step
        CPP_LIB.lib.step_cpp(self.state_p, action_buffer)
        # reset saved properties
        self.obs_dict = dict()
        self.available_actions_save = dict()
        self.players_at_turn_save = None
        self.players_alive_save = None
        # compute return values
        done = self.is_terminal()
        rewards = self.reward_func(
            done, self.num_players, self.players_at_turn(), self.players_at_turn_last
        )
        return rewards, done, {}

    def get_copy(self) -> "BattleSnakeGame":
        """Return an independent deep copy of this environment.

        The copy shares the same :attr:`cfg` reference but has its own C++
        game-state object, cumulative rewards, and caches.  Both the original
        and the copy must be closed independently. Like a new game, the copy gets new random number generators
        from :func:`hisss.set_seed`, so its food spawns differently. :meth:`set_seed` seeds the copy.

        Returns:
            A new :class:`BattleSnakeGame` with identical state.
        """
        cpy = self._get_copy()
        cpy._last_actions = self._last_actions
        cpy._cum_rewards = self._cum_rewards.copy()
        cpy.turns_played = self.turns_played
        return cpy

    def set_seed(self, seed: int):
        """Seed the random number generators of this game, which decide where food spawns and how the board shrinks
        in the royale mode.

        Every game has its own random number generators, so games can run in parallel threads. A new game and a copy
        from :meth:`get_copy` get new generators from :func:`hisss.set_seed`, while :meth:`reset` and
        :meth:`set_state` keep the generators of the game.

        Args:
            seed: The seed.

        Raises:
            ValueError: If the game is closed.
        """
        if self.is_closed:
            raise ValueError("Cannot call function on closed game")
        CPP_LIB.lib.set_game_seed_cpp(self.state_p, seed)

    def is_player_at_turn(self, player: int) -> bool:
        """Return whether *player* must provide an action this turn.

        Args:
            player: Zero-based player index.

        Returns:
            ``True`` if the player is alive and has at least one legal action.
        """
        return player in self.players_at_turn()

    @property
    def num_players(self) -> int:
        """Total number of players (snakes) in this game, including dead ones."""
        return self.cfg.num_players

    def num_players_at_turn(self) -> int:
        """Return the number of players who must act this turn."""
        return len(self.players_at_turn())

    def players_not_alive(self) -> list[int]:
        """Return the indices of all dead (eliminated) players.

        Returns:
            List of player indices that are no longer alive.
        """
        result = set(range(self.num_players)) - set(self.players_alive())
        return list(result)

    def num_players_alive(self) -> int:
        """Return the number of players that are still alive."""
        return len(self.players_alive())

    def is_player_alive(self, player: int) -> bool:
        """Return whether *player* is still alive.

        Args:
            player: Zero-based player index.
        """
        return player in self.players_alive()

    def get_last_actions(self) -> Optional[tuple[int, ...]]:
        """Return the joint action that was passed to the most recent :meth:`step`.

        Returns:
            Tuple of action indices, or ``None`` if no step has been taken yet.
        """
        return self._last_actions

    def set_last_actions(self, last_actions: Optional[tuple[int, ...]]):
        """Override the recorded last-step joint action.

        Args:
            last_actions: Tuple of action indices, or ``None`` to clear.
        """
        self._last_actions = last_actions

    def get_cum_rewards(self) -> np.ndarray:
        """Return the cumulative rewards accumulated since the last :meth:`reset`.

        Returns:
            Float array of shape ``(num_players,)``.
        """
        return self._cum_rewards

    def set_cum_rewards(self, cum_rewards: np.ndarray):
        """Override the cumulative rewards array.

        Args:
            cum_rewards: Float array of shape ``(num_players,)``.
        """
        self._cum_rewards = cum_rewards

    def play_random_steps(self, steps: int):
        """Advance the game by up to *steps* turns using uniformly random actions.

        Stops early if the game reaches a terminal state before all steps are
        consumed.

        Args:
            steps: Maximum number of turns to play.
        """
        rndm = random.Random()
        while (not self.is_terminal()) and steps > 0:
            steps -= 1
            self.step(rndm.choice(self.available_joint_actions()))

    def get_last_action(self) -> Optional[tuple[int, ...]]:
        """Alias for :meth:`get_last_actions`."""
        return self._last_actions

    def _get_copy(self) -> "BattleSnakeGame":
        # clone the c++ env and initialize it on python side
        if self.is_closed:
            raise ValueError("Cannot call function on closed game")
        state_p2 = CPP_LIB.lib.clone_cpp(self.state_p)
        cpy = BattleSnakeGame(
            cfg=self.cfg,
            state_p=state_p2,
        )
        # copy properties
        cpy.available_actions_save = self.available_actions_save.copy()
        cpy.obs_dict = self.obs_dict.copy()
        if self.players_at_turn_save is not None:
            cpy.players_at_turn_save = self.players_at_turn_save.copy()
        if self.players_at_turn_last is not None:
            cpy.players_at_turn_last = self.players_at_turn_last.copy()
        if self.players_alive_save is not None:
            cpy.players_alive_save = self.players_alive_save.copy()
        if self.players_alive_last is not None:
            cpy.players_alive_last = self.players_alive_last.copy()
        return cpy

    def close(self):
        """Free the underlying C++ game-state object.

        Must be called when the environment is no longer needed to avoid
        memory leaks.  Calling any other method after ``close()`` will raise a
        ``ValueError``. Closing a game twice has no effect.
        """
        if self.is_closed:
            return
        CPP_LIB.lib.close_cpp(self.state_p)
        self.is_closed = True

    def reset(self):
        """Reinitialise the game to its starting state.

        Resets cumulative rewards, turn counter, and last actions, then
        re-creates the C++ game state from the original config.
        """
        self._cum_rewards = np.zeros(shape=(self.num_players,), dtype=float)
        self._last_actions = None
        self.turns_played = self.cfg.init_turns_played
        self._reset()

    def _reset(self):
        if self.is_closed:
            raise ValueError("Cannot call function on closed game")
        # the game keeps its random number generators, the new state is created before the old one is freed
        new_state_p = self._init_cpp(rng_source=self.state_p)
        CPP_LIB.lib.close_cpp(self.state_p)
        self.state_p = new_state_p
        self.reset_saved_properties()

    def available_actions(self, player: int) -> list[int]:
        """Return the legal action indices for *player* in the current state.

        Results are cached for the lifetime of the current turn.

        Args:
            player: Zero-based player index.

        Returns:
            List of legal action indices.  Returns an empty list if the player
            is dead.

        Raises:
            ValueError: If the game is closed or *player* is out of range.
        """
        if self.is_closed:
            raise ValueError("Cannot call function on closed game")
        if player < 0 or player >= self.cfg.num_players:
            raise ValueError(f"Snake index out of range: {player}")
        if player not in self.players_alive():
            return []  # what is dead cannot move
        if self.cfg.all_actions_legal:
            return [0, 1, 2, 3]
        saved = self.available_actions_save.get(player)
        if saved is not None:  # use saved actions from last function call
            return saved
        # ask c++ lib what actions are legal
        legal = self._legal_buffer
        CPP_LIB.lib.actions_cpp(self.state_p, player, legal)
        action_list = [a for a in range(self.cfg.num_actions) if legal[a]]
        self.available_actions_save[player] = action_list
        return action_list

    def players_at_turn(self) -> list[int]:
        """Return the indices of all players that must act this turn.

        A player is at turn if they are alive and have at least one legal
        action.  Results are cached until the next :meth:`step`.

        Returns:
            Sorted list of player indices.

        Raises:
            ValueError: If the game is closed.
        """
        if self.is_closed:
            raise ValueError("Cannot call function on closed game")
        if self.players_at_turn_save is None:
            # only snakes with available actions are at turn
            self.players_at_turn_save = []
            for player in range(self.num_players):
                if self.is_player_alive(player) and self.available_actions(player):
                    self.players_at_turn_save.append(player)
        return self.players_at_turn_save

    def players_alive(self) -> list[int]:
        """Return the indices of all living players.

        Results are cached until the next :meth:`step`.

        Returns:
            List of player indices that are still alive.

        Raises:
            ValueError: If the game is closed.
        """
        if self.is_closed:
            raise ValueError("Cannot call function on closed game")
        # call c++
        if self.players_alive_save is None:
            alive = self._alive_buffer
            CPP_LIB.lib.alive_cpp(self.state_p, alive)
            self.players_alive_save = [p for p in range(self.num_players) if alive[p]]
        return self.players_alive_save

    def player_lengths(self) -> list[int]:
        """Return the length (number of segments) of each snake.

        Returns:
            List of length ``num_players``.  Dead snakes retain their last
            known length value from C++.

        Raises:
            ValueError: If the game is closed.
        """
        if self.is_closed:
            raise ValueError("Cannot call function on closed game")
        res_arr = np.zeros(shape=(self.num_players,), dtype=ct.c_int)
        res_p = res_arr.ctypes.data_as(ct.POINTER(ct.c_int))
        CPP_LIB.lib.snake_length_cpp(self.state_p, res_p)
        return res_arr.tolist()

    def player_healths(self) -> list[int]:
        """Return the current health value of each snake.

        Returns:
            List of health values of length ``num_players``.

        Raises:
            ValueError: If the game is closed.
        """
        if self.is_closed:
            raise ValueError("Cannot call function on closed game")
        res_arr = np.zeros(shape=(self.num_players,), dtype=ct.c_int)
        res_p = res_arr.ctypes.data_as(ct.POINTER(ct.c_int))
        CPP_LIB.lib.snake_health_cpp(self.state_p, res_p)
        return res_arr.tolist()

    def player_pos(
        self, player: int
    ) -> list[tuple[int, int]]:  # returns list of length BODY_LEN != SNAKE_LEN
        """Return the body positions of *player*'s snake as ``(x, y)`` tuples.

        The first element is the head.  Note that the body array length
        (``BODY_LEN``) may differ from the logical snake length
        (``SNAKE_LEN``) during the turn the snake just ate food.

        This method calls into C++ on every invocation and should only be
        used for debugging or infrequent queries.

        Args:
            player: Zero-based player index.

        Returns:
            List of ``(x, y)`` coordinate pairs, head first.

        Raises:
            ValueError: If the game is closed.
        """
        if self.is_closed:
            raise ValueError("Cannot call function on closed game")
        # this is inefficient and should only be used for debugging
        body_len = CPP_LIB.lib.snake_body_length_cpp(self.state_p, player)
        res_arr = np.zeros(shape=(body_len, 2), dtype=ct.c_int)
        CPP_LIB.lib.snake_pos_cpp(
            self.state_p, player, res_arr.ctypes.data_as(ct.POINTER(ct.c_int))
        )
        res_list = []
        for idx in range(res_arr.shape[0]):
            res_list.append((int(res_arr[idx, 0]), int(res_arr[idx, 1])))
        return res_list

    def all_player_pos(self) -> dict[int, list[tuple[int, int]]]:
        """Return body positions for every snake.

        This method calls into C++ for each alive snake and should only be
        used for debugging or infrequent queries.

        Returns:
            Dict mapping player index to a list of ``(x, y)`` tuples (head
            first).  Dead players map to an empty list.

        Raises:
            ValueError: If the game is closed.
        """
        if self.is_closed:
            raise ValueError("Cannot call function on closed game")
        # this is inefficient and should only be used for debugging
        res_dict = {}
        for player in range(self.num_players):
            if self.is_player_alive(player):
                res_dict[player] = self.player_pos(player)
            else:
                res_dict[player] = []
        return res_dict

    def num_food(self) -> int:
        """Return the number of food items currently on the board.

        Raises:
            ValueError: If the game is closed.
        """
        if self.is_closed:
            raise ValueError("Cannot call function on closed game")
        return CPP_LIB.lib.num_food_cpp(self.state_p)

    def get_hazards(self) -> np.ndarray:
        """Return a boolean array indicating hazard tiles.

        Returns:
            Bool array of shape ``(w, h)`` indexed by ``[x, y]`` — ``True`` where a hazard tile
            exists (e.g. the shrinking ring in royale mode).

        Raises:
            ValueError: If the game is closed.
        """
        if self.is_closed:
            raise ValueError("Cannot call function on closed game")
        arr = np.zeros(
            shape=(self.cfg.h, self.cfg.w), dtype=bool
        )  # c++ layout is [y, x]
        arr_p = arr.ctypes.data_as(ct.POINTER(ct.c_bool))
        CPP_LIB.lib.hazards_cpp(self.state_p, arr_p)
        return arr.T

    def food_pos(self) -> np.ndarray:
        """Return the coordinates of all food items on the board.

        Returns:
            Integer array of shape ``(num_food, 2)`` where each row is
            ``[x, y]``.

        Raises:
            ValueError: If the game is closed.
        """
        # returns array of shape (num_food, 2)
        if self.is_closed:
            raise ValueError("Cannot call function on closed game")
        n = self.num_food()
        res_arr = np.zeros(shape=(n, 2), dtype=ct.c_int)
        CPP_LIB.lib.food_pos_cpp(
            self.state_p, res_arr.ctypes.data_as(ct.POINTER(ct.c_int))
        )
        return res_arr

    def food_spawn_turns(self) -> np.ndarray:
        """Return the turn each food item spawned, in the same order as food_pos().

        Returns:
            Integer array of shape ``(num_food,)`` where each element is the
            turn the corresponding food item first appeared on the board.

        Raises:
            ValueError: If the game is closed.
        """
        if self.is_closed:
            raise ValueError("Cannot call function on closed game")
        n = self.num_food()
        res_arr = np.zeros(shape=(n,), dtype=ct.c_int)
        CPP_LIB.lib.food_spawn_turns_cpp(
            self.state_p, res_arr.ctypes.data_as(ct.POINTER(ct.c_int))
        )
        return res_arr

    def is_terminal(self) -> bool:
        """Return whether the game has ended.

        The game is terminal when fewer than two players are at turn (in a
        multi-player game) or when no player is at turn (in a single-player
        game).

        Raises:
            ValueError: If the game is closed.
        """
        if self.is_closed:
            raise ValueError("Cannot call function on closed game")
        # a game has ended if no / only the last player alive is at turn
        num_at_turn = len(self.players_at_turn())
        if self.num_players == 1:
            return num_at_turn == 0
        return num_at_turn <= 1

    def area_control(
        self,
        weight: float = 1.0,  # weight of normal tile
        food_weight: float = 1.0,
        hazard_weight: float = 1.0,
        food_in_hazard_weight: float = 1.0,
    ) -> dict[str, np.ndarray]:
        """
        Args:
            weight (): weight of normal tile
            food_weight (): weight of food tile
            hazard_weight (): weight of hazard tile
            food_in_hazard_weight (): weight of hazard tile that contains food

        Returns:
            Dictionary of:
            - area control for each player
            - food distance for each player  (w+h if not reachable)
            - tail distance for each player  (w+h if not reachable)
            - bool array indicating if tail is reachable for each player
            - bool array indicating if food is reachable for each player
        """
        if self.is_closed:
            raise ValueError("Cannot call function on closed game")
        ac, fd, td, tr, fr = CPP_LIB.get_area_control(
            self.num_players,
            self.state_p,
            weight,
            food_weight,
            hazard_weight,
            food_in_hazard_weight,
        )
        res_dict = {
            "area_control": ac,
            "food_distance": fd,
            "tail_distance": td,
            "tail_reachable": tr,
            "food_reachable": fr,
        }
        return res_dict

    def render(self):
        """Print an ASCII representation of the current board to stdout.

        Raises:
            ValueError: If the game is closed.
        """
        if self.is_closed:
            raise ValueError("Cannot call function on closed game")
        str_repr = self.get_str_repr()
        print(str_repr)

    def draw(
        self,
        player: Optional[int] = None,
        size: int = 500,
        sidebar: bool = True,
        names: Optional[Sequence[str]] = None,
    ) -> "BoardImage":
        """Draw the current board as an SVG image. A Jupyter notebook shows the image directly.

        The image shows the snakes, food, hazards and the lasers fired in the last turn. A sidebar next to the board
        shows the name, length and health of every snake. If a player is given in the restricted mode
        (``view_radius``), everything this snake cannot see is hidden.

        Args:
            player: Index of the player whose view is shown, or None to show the whole board.
            size: Width of the board in pixels. The sidebar adds ``0.4 * size`` pixels.
            sidebar: Whether to draw the sidebar with the name, length and health of the snakes.
            names: Names of the snakes in the sidebar. Defaults to ``Snake 0``, ``Snake 1``, ...

        Returns:
            The image. Use :meth:`~hisss.BoardImage.save` to write it to a file.
        """
        from hisss.game.drawing import draw_game

        return draw_game(self, player=player, size=size, sidebar=sidebar, names=names)

    def get_str_repr(self) -> str:
        """Return an ASCII string representation of the current board.

        Returns:
            Multi-line string visualising the board (snakes, food, hazards).

        Raises:
            ValueError: If the game is closed.
        """
        if self.is_closed:
            raise ValueError("Cannot call function on closed game")
        arr = ct.create_string_buffer(self.cfg.w * self.cfg.h * 3)
        CPP_LIB.lib.str_cpp(self.state_p, arr)
        str_repr = arr.value.decode("utf-8")
        return str_repr

    def _get_cpp_encoding(
        self,
        player: int,
        temperatures: Optional[list[float]],
        single_temperature: Optional[bool],
    ):
        obs_arr = np.zeros(shape=self._cpp_obs_shape(), dtype=np.float32)
        obs_p = obs_arr.ctypes.data_as(ct.POINTER(ct.c_float))
        t_arr = np.asarray(temperatures, dtype=ct.c_float)
        t_p = t_arr.ctypes.data_as(ct.POINTER(ct.c_float))
        CPP_LIB.lib.custom_encode_cpp(
            self.state_p,
            obs_p,
            self.cfg.ec.include_current_food,
            self.cfg.ec.include_next_food,
            self.cfg.ec.include_board,
            self.cfg.ec.include_number_of_turns,
            self.cfg.ec.compress_enemies,
            player,
            self.cfg.ec.include_snake_body_as_one_hot,
            self.cfg.ec.include_snake_body,
            self.cfg.ec.include_snake_head,
            self.cfg.ec.include_snake_tail,
            self.cfg.ec.include_snake_health,
            self.cfg.ec.include_snake_length,
            self.cfg.ec.centered,
            self.cfg.ec.include_distance_map,
            self.cfg.ec.include_area_control,
            self.cfg.ec.include_food_distance,
            self.cfg.ec.include_hazards,
            self.cfg.ec.include_tail_distance,
            self.cfg.ec.include_num_food_on_board,
            self.cfg.ec.include_lasers,
            self.cfg.ec.fixed_food_spawn_chance,
            self.cfg.ec.temperature_input,
            self.cfg.ec.single_temperature_input
            if single_temperature is None
            else single_temperature,
            t_p,
        )
        return obs_arr

    def _get_custom_state_encoding(
        self,
        player: int,
        perm: Optional[np.ndarray],
        temperatures: Optional[list[float]],
        single_temperature: Optional[bool],
    ) -> np.ndarray:
        if self.is_closed:
            raise ValueError("Cannot call function on closed game")
        player_list = self.players_at_turn()
        # if the player is dead we give him an arbitrary encoding (just to match shapes, it is discarded later)
        if player not in player_list:
            raise Exception("Cannot get an encoding for a dead snake (duh)")
        # check if we already computed an encoding for this player
        if player not in self.obs_dict or temperatures is not None:
            obs_arr = self._get_cpp_encoding(
                player=player,
                temperatures=temperatures,
                single_temperature=single_temperature,
            )
            self.obs_dict[player] = obs_arr.copy()
        else:
            obs_arr = np.copy(self.obs_dict[player])
        # rotate encodings of enemy players according to permutation
        if (not self.cfg.ec.compress_enemies) and self.cfg.num_players > 2:
            if perm is None:
                perm = np.random.permutation(self.cfg.num_players - 1)
            left, right = [], []
            offset = num_layers_general(self.cfg.ec) + layers_per_player(self.cfg.ec)
            num_enemy_layer = layers_per_enemy(self.cfg.ec)
            for sub_layer in range(num_enemy_layer):
                for enemy in range(0, self.cfg.num_players - 1):
                    left.append(offset + enemy * num_enemy_layer + sub_layer)
                for idx in perm:
                    right.append(offset + idx * num_enemy_layer + sub_layer)
            obs_arr[:, :, left] = obs_arr[:, :, right]
        return obs_arr

    def __eq__(self, other: Any):
        """Return whether this game state is identical to *other*.

        Delegates the comparison to the C++ engine.

        Args:
            other: Object to compare against.

        Returns:
            ``True`` if *other* is a :class:`BattleSnakeGame` with the same
            C++ state, ``False`` otherwise.

        Raises:
            ValueError: If this game is closed.
        """
        if not isinstance(other, BattleSnakeGame):
            return False
        if self.is_closed:
            raise ValueError("Cannot call function on closed game")
        equal = CPP_LIB.lib.equals_cpp(self.state_p, other.state_p)
        return equal

    def get_symmetry_count(self):
        """Return the total number of distinct board symmetries.

        Symmetries combine 8 spatial transformations (4 rotations × 2 flips)
        with permutations of enemy player slots.  When ``compress_enemies`` is
        enabled there is only one enemy slot, so only 8 symmetries exist.
        Otherwise there are ``8 × (num_players − 1)!`` symmetries.

        Returns:
            Integer count of symmetries.

        Raises:
            ValueError: If the game is closed.
        """
        if self.is_closed:
            raise ValueError("Cannot call function on closed game")
        if self.cfg.ec.compress_enemies:
            return 8
        else:
            return 8 * math.factorial(self.cfg.num_players - 1)

    def get_obs(
        self,
        symmetry: Optional[int] = 0,
    ) -> tuple[
        np.ndarray,
        dict[int, int],
        dict[int, int],
    ]:
        """Return observation tensors for all players currently at turn.

        The observations are stacked along axis 0 in :meth:`players_at_turn`
        order.  A symmetry transformation (rotation and/or flip, plus an
        optional enemy-slot permutation) may be applied.

        Args:
            symmetry: Integer index selecting the transformation to apply.
                ``0`` is the identity.  ``None`` samples a transformation
                uniformly at random.  Valid range is
                ``[0, get_symmetry_count())``.

        Returns:
            A 3-tuple ``(obs, perm, inv_perm)`` where:

            - *obs* — float32 array of shape
              ``(num_players_at_turn, width, height, channels)`` or
              ``(num_players_at_turn, width * height * channels)`` when
              flattening is enabled.
            - *perm* — dict mapping original action indices to transformed
              action indices.
            - *inv_perm* — inverse of *perm*.

        Raises:
            ValueError: If the game is closed or already in a terminal state.
        """
        temperatures = None
        single_temperature = None
        if self.is_closed:
            raise ValueError("Cannot call function on closed game")
        if self.is_terminal():
            raise ValueError("Cannot get encoding on terminal state")
        if not self.cfg.ec.temperature_input and temperatures is not None:
            raise ValueError("Cannot process temperatures if ec specifies no input")
        if self.cfg.ec.temperature_input:
            single_temp = (
                self.cfg.ec.single_temperature_input
                if single_temperature is None
                else single_temperature
            )
            if temperatures is None:
                raise ValueError("Need temperatures to generate encoding")
            if single_temp and len(temperatures) != 1:
                raise ValueError(
                    "Cannot process multiple temperatures if single temperature input specified"
                )
            if not single_temp and len(temperatures) != self.num_players:
                raise ValueError(f"Invalid temperature length: {temperatures}")
        if symmetry is None:
            symmetry = np.random.randint(self.get_symmetry_count())
        # last 3 bits of symmetry represent rotation and flip
        sym_rot = symmetry % 8
        flip = sym_rot % 2 == 1  # if symmetry is odd then mirror it
        num_rot = math.floor(sym_rot / 2)
        # symmetry except last 3 bit describes player permutation
        sym_player = math.floor(symmetry / 8)
        perm = int_to_perm(sym_player, self.num_players - 1)
        # get encoding and stack them
        obs_list = []
        for player in self.players_at_turn():
            obs = self._get_custom_state_encoding(
                player=player,
                perm=perm,
                temperatures=temperatures,
                single_temperature=single_temperature,
            )
            obs_list.append(obs)
        obs = np.stack(obs_list)
        # apply rotation and flip
        obs_res = np.rot90(obs, k=num_rot, axes=(-3, -2))
        if flip:
            obs_res = np.flip(obs_res, axis=-2)
        # calculate action mapping by using offset: counterclockwise rotation of 90 is -1
        # flip is offset of 2 (left -> right, up -> down,...)
        # original: UP=0, RIGHT=1, DOWN=2, LEFT=3
        perm, inv_perm = _action_permutation(num_rot, flip, self.cfg.num_actions)
        # sanity check
        if obs_res.shape[0] != self.num_players_at_turn():
            raise Exception("Unknown Exception with observation shape")
        result = obs_res.copy()  # necessary because of negative stride
        # view radius
        if self.cfg.view_radius is not None:
            result = self._restrict_view(result, num_rot, flip)
        if self.cfg.ec.flatten:
            result = result.reshape(self.num_players_at_turn(), -1)
        return result, perm, inv_perm

    def visible_cells(self, player: int) -> np.ndarray:
        """Return the board cells visible to *player* in restricted mode.

        All cells within
        Manhattan distance ``view_radius`` of the snake's head (not wrapped around
        the board edges, even in wrapped mode) and all cells hit by a laser in the
        last turn.

        Args:
            player: Zero-based player index.

        Returns:
            Bool array of shape ``(w, h)`` indexed by ``[x, y]``. All cells are
            visible if no view radius is configured.

        Raises:
            ValueError: If the game is closed.
        """
        if self.is_closed:
            raise ValueError("Cannot call function on closed game")
        w, h = self.cfg.w, self.cfg.h
        if self.cfg.view_radius is None:
            return np.ones(shape=(w, h), dtype=bool)
        head_x, head_y = self.player_pos(player)[0]
        xs = np.arange(w)[:, None]
        ys = np.arange(h)[None, :]
        mask = (np.abs(xs - head_x) + np.abs(ys - head_y)) <= self.cfg.view_radius
        for laser in self.lasers():
            for x, y in laser.cells:
                mask[x, y] = True
        return mask

    def _board_to_obs_mask(
        self,
        board_mask: np.ndarray,
        player: int,
        num_rot: int,
        flip: bool,
    ) -> np.ndarray:
        """Transform a board-space mask of shape ``(w, h)`` into observation space.

        Replicates the coordinate transformation applied by the C++ encoder (border
        offset or centering + tiling for wrapped boards) followed by the rotation and
        flip applied to the full observation. Cells outside the board are zero.
        """
        w, h = self.cfg.w, self.cfg.h
        if self.cfg.ec.centered:
            pre_w, pre_h = 2 * w - 1, 2 * h - 1
            head_x, head_y = self.player_pos(player)[0]
            x_off, y_off = w - head_x - 1, h - head_y - 1
        elif self.cfg.wrapped:
            pre_w, pre_h = w, h
            x_off, y_off = 0, 0
        else:
            pre_w, pre_h = w + 2, h + 2
            x_off, y_off = 1, 1
        offsets = [(x_off, y_off)]
        if self.cfg.wrapped and self.cfg.ec.centered:
            offsets = [
                (x_off + dx, y_off + dy) for dx in (-w, 0, w) for dy in (-h, 0, h)
            ]
        mask = np.zeros((pre_w, pre_h), dtype=np.float32)
        board_mask = board_mask.astype(np.float32)
        for ox, oy in offsets:
            x0, x1 = max(ox, 0), min(ox + w, pre_w)
            y0, y1 = max(oy, 0), min(oy + h, pre_h)
            if x0 >= x1 or y0 >= y1:
                continue
            mask[x0:x1, y0:y1] = np.maximum(
                mask[x0:x1, y0:y1], board_mask[x0 - ox : x1 - ox, y0 - oy : y1 - oy]
            )
        mask = np.rot90(mask, k=num_rot, axes=(0, 1))
        if flip:
            mask = np.flip(mask, axis=1)
        return mask

    def _restrict_view(
        self,
        result: np.ndarray,  # shape (num_players_at_turn, x, y, z)
        num_rot: int,
        flip: bool,
    ) -> np.ndarray:
        """Hide everything a snake cannot see (see :meth:`visible_cells`)."""
        le = self.layer_explanation
        # food that spawned this turn is visible for all snakes
        new_food_pos = None
        if "current_food" in le:
            new_food_pos = self.food_pos()[self.food_spawn_turns() == self.turns_played]
        masks = []
        for idx, p_self in enumerate(self.players_at_turn()):
            visible = self.visible_cells(p_self)
            cur_mask = self._board_to_obs_mask(visible, p_self, num_rot, flip)
            masks.append(cur_mask)
            if "current_food" in le:
                food_visible = visible.copy()
                if new_food_pos is not None:
                    for fx, fy in new_food_pos:
                        food_visible[fx, fy] = True
                food_mask = self._board_to_obs_mask(food_visible, p_self, num_rot, flip)
                result[idx, :, :, le["current_food"]] *= food_mask
            if "hazards" in le:
                result[idx, :, :, le["hazards"]] *= cur_mask
            for p in range(1, self.num_players):  # do not restrict view on own player
                for name in ["snake_health", "snake_length", "tail_distance"]:
                    if f"{p}_{name}" in le:
                        result[idx, :, :, le[f"{p}_{name}"]] = 0
                for name in [
                    "snake_body",
                    "snake_body_as_one_hot",
                    "snake_head",
                    "snake_tail",
                ]:
                    if f"{p}_{name}" in le:
                        result[idx, :, :, le[f"{p}_{name}"]] *= cur_mask
        # make mask layer
        if self.cfg.ec.include_view_mask:
            mask_arr = np.asarray(masks, dtype=result.dtype)
            result = np.concatenate((result, mask_arr[:, :, :, None]), axis=-1)
        return result

    def lasers(self) -> list[Laser]:
        """Return the lasers fired in the last turn (laser mode).

        Returns:
            List of :class:`~hisss.game.state.Laser` in the order they were fired
            (by index of the shooting snake). Empty if no laser was fired.

        Raises:
            ValueError: If the game is closed.
        """
        if self.is_closed:
            raise ValueError("Cannot call function on closed game")
        result = []
        for i in range(CPP_LIB.lib.num_lasers_cpp(self.state_p)):
            info = np.zeros(shape=(5,), dtype=ct.c_int)
            CPP_LIB.lib.laser_info_cpp(
                self.state_p, i, info.ctypes.data_as(ct.POINTER(ct.c_int))
            )
            cells = np.zeros(shape=(int(info[4]), 2), dtype=ct.c_int)
            CPP_LIB.lib.laser_cells_cpp(
                self.state_p, i, cells.ctypes.data_as(ct.POINTER(ct.c_int))
            )
            result.append(
                Laser(
                    snake=int(info[0]),
                    origin=(int(info[1]), int(info[2])),
                    direction=int(info[3]),
                    cells=[(int(x), int(y)) for x, y in cells],
                )
            )
        return result

    def __del__(self):
        self.close()

    def get_bool_board_matrix(self) -> np.ndarray:
        """Return the board occupancy matrix (constrictor mode only).

        Returns:
            Int8 array of shape ``(w, h)`` encoding which tiles are occupied.

        Raises:
            ValueError: If the game is not configured for constrictor mode.
        """
        if not self.cfg.constrictor:
            raise ValueError("Board matrix currently only supported in constrictor")
        arr = np.zeros((self.cfg.w, self.cfg.h), dtype=ct.c_int8)
        arr_p = arr.ctypes.data_as(ct.POINTER(ct.c_int8))
        CPP_LIB.lib.char_game_matrix_cpp(self.state_p, arr_p)
        return arr

    def get_state(self) -> BattleSnakeState:
        """Capture the current game state as a serialisable snapshot.

        The returned :class:`~hisss.game.state.BattleSnakeState` can be
        passed to :meth:`set_state` (on any compatible environment) to restore
        this exact position.

        Returns:
            A :class:`~hisss.game.state.BattleSnakeState` describing the
            current board.
        """
        snakes_alive = self.players_alive()
        snakes_alive_bool = [i in snakes_alive for i in range(self.num_players)]
        player_pos = {i: self.player_pos(i) for i in range(self.num_players)}
        food_pos_arr = self.food_pos()
        food_spawn_turns_arr = self.food_spawn_turns()
        food_list = [
            [int(food_pos_arr[i, 0]), int(food_pos_arr[i, 1])]
            for i in range(food_pos_arr.shape[0])
        ]
        snake_health = self.player_healths()
        snake_len = self.player_lengths()
        elimination_events: dict[int, EliminationEvent] = {}
        for i in range(self.num_players):
            if not snakes_alive_bool[i]:
                cause_int = CPP_LIB.lib.snake_elim_cause_cpp(self.state_p, i)
                killer_int = CPP_LIB.lib.snake_elim_killer_cpp(self.state_p, i)
                elim_turn = CPP_LIB.lib.snake_elim_turn_cpp(self.state_p, i)
                cause_str = CAUSE_INT_TO_STR.get(cause_int)
                if cause_str is not None:
                    by_str = f"snake-{killer_int}" if killer_int >= 0 else None
                    elimination_events[i] = EliminationEvent(
                        cause=cause_str, turn=elim_turn, by=by_str
                    )
        state = BattleSnakeState(
            snakes_alive=snakes_alive_bool,
            snake_pos=player_pos,
            food_pos=food_list,
            snake_health=snake_health,
            snake_len=snake_len,
            turn=self.turns_played,
            food_spawn_turns=food_spawn_turns_arr.tolist(),
            elimination_events=elimination_events if elimination_events else None,
            hazards=[[int(x), int(y)] for x, y in np.argwhere(self.get_hazards())],
            lasers=self.lasers(),
        )
        return state

    def set_state(self, state: BattleSnakeState):
        """Restore the game to a previously captured state.

        Resets cumulative rewards and last actions, then re-initialises the
        C++ game state from *state*.

        Args:
            state: Snapshot obtained from :meth:`get_state` (on any
                compatible environment with the same config).

        Raises:
            ValueError: If the game is closed or the state does not fit the configuration of the game, for example
                because of a different number of snakes or positions outside the board. The game is not changed then.
        """
        if self.is_closed:
            raise ValueError("Cannot call function on closed game")
        self._validate_state(state)
        self._set_state(state)
        self._cum_rewards = np.zeros(shape=(self.cfg.num_players,), dtype=float)
        self._last_actions = None

    def _validate_state(self, state: BattleSnakeState):
        """Raise a ValueError if a state does not fit the configuration of this game."""
        n, w, h = self.cfg.num_players, self.cfg.w, self.cfg.h

        def off_board(cells) -> list:
            return [c for c in cells if not (0 <= c[0] < w and 0 <= c[1] < h)]

        for name in ["snakes_alive", "snake_health", "snake_len"]:
            if len(getattr(state, name)) != n:
                raise ValueError(
                    f"state.{name} needs one entry for each of the {n} snakes, got {len(getattr(state, name))}"
                )
        if set(state.snake_pos) != set(range(n)):
            raise ValueError(
                f"state.snake_pos needs the bodies of the snakes 0 to {n - 1}, got the keys {list(state.snake_pos)}"
            )
        for p in range(n):
            body = state.snake_pos[p]
            if not body:
                raise ValueError(f"The body of snake {p} is empty")
            if not state.snakes_alive[p]:
                continue  # the head of an eliminated snake may be outside the board
            if off_board(body):
                raise ValueError(
                    f"The body of snake {p} is outside the board: {off_board(body)}"
                )
            num_cells = sum(
                1
                for i, c in enumerate(body)
                if i == 0 or tuple(c) != tuple(body[i - 1])
            )
            if state.snake_len[p] < num_cells:
                raise ValueError(
                    f"The length {state.snake_len[p]} of snake {p} is smaller than its {num_cells} body cells"
                )
        if off_board(state.food_pos):
            raise ValueError(f"Food is outside the board: {off_board(state.food_pos)}")
        if state.food_spawn_turns is not None and len(state.food_spawn_turns) != len(
            state.food_pos
        ):
            raise ValueError(
                f"state.food_spawn_turns needs one entry for each of the {len(state.food_pos)} food, "
                f"got {len(state.food_spawn_turns)}"
            )
        if state.hazards is not None and off_board(state.hazards):
            raise ValueError(
                f"Hazards are outside the board: {off_board(state.hazards)}"
            )
        for laser in state.lasers or []:
            if not 0 <= laser.snake < n:
                raise ValueError(f"A laser is fired by the unknown snake {laser.snake}")
            if off_board(laser.cells):
                raise ValueError(
                    f"A laser hits cells outside the board: {off_board(laser.cells)}"
                )
        for p, event in (state.elimination_events or {}).items():
            if not 0 <= p < n:
                raise ValueError(
                    f"An elimination event belongs to the unknown snake {p}"
                )
            if event.by is not None and event.by not in [
                f"snake-{i}" for i in range(n)
            ]:
                raise ValueError(
                    f"Snake {p} was eliminated by the unknown snake {event.by!r}"
                )

    def _set_state(self, state: BattleSnakeState):
        # find the longest body, this determines the array shape
        snake_pos = {}  # we need a separate dict to not alter the config object
        body_lengths = []
        for s in range(self.cfg.num_players):
            # A stacked tail can be given as repeated cells, as in the Battlesnake API. Only consecutive repeats are
            # removed: the body of a snake that ran into itself contains its head twice.
            cur_snake_pos = []
            for pos in state.snake_pos[s]:
                if not cur_snake_pos or cur_snake_pos[-1] != (pos[0], pos[1]):
                    cur_snake_pos.append((pos[0], pos[1]))
            snake_pos[s] = cur_snake_pos
            body_lengths.append(len(cur_snake_pos))
        max_body_len = max(body_lengths)
        body_len_arr = np.asarray(body_lengths, dtype=ct.c_int)
        body_len_p = body_len_arr.ctypes.data_as(ct.POINTER(ct.c_int))
        snake_pos_arr = (
            np.zeros(shape=(self.cfg.num_players, max_body_len, 2), dtype=ct.c_int) - 1
        )
        for s in range(self.cfg.num_players):  # convert dictionary to numpy array
            for i, pos in enumerate(snake_pos[s]):
                snake_pos_arr[s, i, 0] = pos[0]
                snake_pos_arr[s, i, 1] = pos[1]
        snake_pos_p = snake_pos_arr.ctypes.data_as(ct.POINTER(ct.c_int))
        # snake length
        snake_len_arr = np.asarray(state.snake_len, dtype=ct.c_int)
        snake_len_p = snake_len_arr.ctypes.data_as(ct.POINTER(ct.c_int))
        # snakes alive
        snake_alive_arr = np.asarray(state.snakes_alive, dtype=bool)
        snake_alive_p = snake_alive_arr.ctypes.data_as(ct.POINTER(ct.c_bool))
        # health
        snake_health_arr = np.asarray(state.snake_health, dtype=ct.c_int)
        snake_health_p = snake_health_arr.ctypes.data_as(ct.POINTER(ct.c_int))
        snake_max_health_arr = np.asarray(self.cfg.max_snake_health, dtype=ct.c_int)
        snake_max_health_p = snake_max_health_arr.ctypes.data_as(ct.POINTER(ct.c_int))
        # food
        num_init_food = len(state.food_pos)
        np_arr = np.asarray(state.food_pos, dtype=ct.c_int)
        food_pos_p = np_arr.ctypes.data_as(ct.POINTER(ct.c_int))
        if state.food_spawn_turns is not None:
            fst_arr = np.asarray(state.food_spawn_turns, dtype=ct.c_int)
        else:
            fst_arr = np.full(num_init_food, state.turn, dtype=ct.c_int)
        food_spawn_turns_p = fst_arr.ctypes.data_as(ct.POINTER(ct.c_int))
        # hazards, we need to transpose because cpp uses flattened array (this is more efficient)
        hazard_arr = np.zeros(shape=(self.cfg.h, self.cfg.w), dtype=bool)
        hazard_tiles = (
            state.hazards if state.hazards is not None else self.cfg.init_hazards
        )
        if hazard_tiles is not None:
            for hazard_tile in hazard_tiles:
                hazard_arr[hazard_tile[1], hazard_tile[0]] = True
        hazards_p = hazard_arr.ctypes.data_as(ct.POINTER(ct.c_bool))
        # The new state is built completely before the old one is freed, so that an error leaves the game unchanged
        new_state_p = CPP_LIB.lib.init_cpp(
            self.cfg.w,
            self.cfg.h,
            self.cfg.num_players,
            self.cfg.min_food,
            self.cfg.food_spawn_chance,
            state.turn,
            False,
            body_len_p,
            max_body_len,
            snake_pos_p,
            num_init_food,
            food_pos_p,
            food_spawn_turns_p,
            snake_alive_p,
            snake_health_p,
            snake_len_p,
            snake_max_health_p,
            self.cfg.wrapped,
            self.cfg.royale,
            self.cfg.shrink_n_turns,
            self.cfg.hazard_damage,
            hazards_p,
            self.cfg.constrictor,
            self.cfg.laser,
            self.cfg.laser_body_damage,
            self.cfg.laser_head_damage,
            self.state_p,  # the game keeps its random number generators
        )
        if not new_state_p:
            raise ValueError("Not enough space to place snakes on the board")
        if state.elimination_events:
            for snake_id, event in state.elimination_events.items():
                cause_int = CAUSE_STR_TO_INT.get(event.cause, 0)
                killer_int = int(event.by.split("-")[1]) if event.by is not None else -1
                CPP_LIB.lib.set_elim_info_cpp(
                    new_state_p, snake_id, cause_int, killer_int, event.turn
                )
        if state.lasers:
            for laser in state.lasers:
                cells = np.asarray(laser.cells, dtype=ct.c_int).reshape(-1, 2)
                CPP_LIB.lib.add_laser_cpp(
                    new_state_p,
                    laser.snake,
                    laser.origin[0],
                    laser.origin[1],
                    laser.direction,
                    cells.shape[0],
                    cells.ctypes.data_as(ct.POINTER(ct.c_int)),
                )
        CPP_LIB.lib.close_cpp(self.state_p)
        self.state_p = new_state_p
        self.turns_played = state.turn
        self.reset_saved_properties()
