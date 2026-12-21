import ctypes as ct
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Tuple

import numpy as np

file_path = Path(__file__)


def _find_library() -> Path:
    compiled_dir = file_path.parent
    if sys.platform == "win32":
        candidates = [compiled_dir / "link.dll"]
    elif sys.platform == "darwin":
        candidates = [compiled_dir / "liblink.dylib", compiled_dir / "liblink.so"]
    else:
        candidates = [compiled_dir / "liblink.so"]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Could not find compiled hisss library in {compiled_dir}. "
        f"Searched: {[str(c) for c in candidates]}. "
        f"Run 'pip install -e .' to recompile."
    )


class Struct(ct.Structure):
    pass


class CPPLibrary:
    def __init__(
        self,
    ):
        self.lib = ct.cdll.LoadLibrary(str(_find_library()))
        self._init_functions()

    def _init_functions(self):
        self.lib.init_cpp.argtypes = [
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.c_bool,
            ct.POINTER(ct.c_int),
            ct.c_int,
            ct.POINTER(ct.c_int),
            ct.c_int,
            ct.POINTER(ct.c_int),
            ct.POINTER(ct.c_int),
            ct.POINTER(ct.c_bool),
            ct.POINTER(ct.c_int),
            ct.POINTER(ct.c_int),
            ct.POINTER(ct.c_int),
            ct.c_bool,  # wrapped
            ct.c_bool,  # royale
            ct.c_int,  # shrink_n_turns
            ct.c_int,  # hazard_damage
            ct.POINTER(ct.c_bool),  # init_hazards
            ct.c_bool,  # constrictor
            ct.c_bool,  # laser_enabled
            ct.c_int,  # laser_body_damage
            ct.c_int,  # laser_head_damage
            ct.POINTER(
                Struct
            ),  # rng_source, the game whose random number generators are continued, or None
        ]
        self.lib.init_cpp.restype = ct.POINTER(Struct)
        self.lib.set_game_seed_cpp.argtypes = [ct.POINTER(Struct), ct.c_int]
        self.lib.turn_cpp.argtypes = [ct.POINTER(Struct)]
        self.lib.turn_cpp.restype = ct.c_int
        # batches of games, a batch is an opaque pointer
        self.lib.batch_create_cpp.argtypes = (
            [
                ct.c_int,  # num_games
                ct.c_int,  # num_threads
                ct.c_bool,  # all_actions_legal
                ct.c_int,  # reward_type
                ct.c_double,  # living_reward
                ct.c_double,  # terminal_reward
                ct.c_bool,  # auto_reset
            ]
            + list(self.lib.init_cpp.argtypes[:-1])
        )
        self.lib.batch_create_cpp.restype = ct.c_void_p
        self.lib.batch_close_cpp.argtypes = [ct.c_void_p]
        self.lib.batch_info_cpp.argtypes = [ct.c_void_p] + [ct.POINTER(ct.c_bool)] * 4
        self.lib.batch_info_cpp.restype = ct.c_int
        self.lib.batch_step_cpp.argtypes = [
            ct.c_void_p,
            ct.POINTER(ct.c_int),
            ct.POINTER(ct.c_double),
            ct.POINTER(ct.c_bool),
        ]
        self.lib.batch_step_cpp.restype = ct.c_int
        self.lib.batch_reset_cpp.argtypes = [ct.c_void_p, ct.POINTER(ct.c_bool)]
        self.lib.batch_reset_cpp.restype = ct.c_int
        self.lib.batch_set_seeds_cpp.argtypes = [ct.c_void_p, ct.POINTER(ct.c_int)]
        self.lib.batch_set_seeds_cpp.restype = ct.c_int
        self.lib.batch_encode_cpp.argtypes = [
            ct.c_void_p,
            ct.POINTER(ct.c_float),
            ct.c_int,  # x_dim
            ct.c_int,  # y_dim
            ct.c_int,  # z_raw
            ct.POINTER(ct.c_bool),  # flags of the encoding
            ct.c_float,  # fixed_food_spawn_chance
            ct.c_int,  # view_radius, -1 for the whole board
            ct.POINTER(ct.c_int),  # layer_codes
            ct.c_bool,  # view_mask
        ]
        self.lib.batch_encode_cpp.restype = ct.c_int
        self.lib.batch_copy_game_cpp.argtypes = [ct.c_void_p, ct.c_int, ct.c_bool]
        self.lib.batch_copy_game_cpp.restype = ct.POINTER(Struct)
        self.lib.batch_set_game_cpp.argtypes = [
            ct.c_void_p,
            ct.c_int,
            ct.POINTER(Struct),
        ]
        self.lib.batch_set_game_cpp.restype = ct.c_int
        self.lib.close_cpp.argtypes = [ct.POINTER(Struct)]
        self.lib.str_cpp.argtypes = [
            ct.POINTER(Struct),
            ct.c_char_p,
        ]
        self.lib.clone_cpp.argtypes = [ct.POINTER(Struct)]
        self.lib.clone_cpp.restype = ct.POINTER(Struct)
        self.lib.actions_cpp.argtypes = [
            ct.POINTER(Struct),
            ct.c_int,
            ct.POINTER(ct.c_int),  # array of 4 entries
        ]
        self.lib.equals_cpp.argtypes = [
            ct.POINTER(Struct),
            ct.POINTER(Struct),
        ]
        self.lib.equals_cpp.restype = ct.c_bool
        self.lib.step_cpp.argtypes = [
            ct.POINTER(Struct),
            ct.POINTER(ct.c_int),
        ]
        self.lib.custom_encode_cpp.argtypes = [
            ct.POINTER(Struct),
            ct.POINTER(ct.c_float),
            ct.c_bool,
            ct.c_bool,
            ct.c_bool,
            ct.c_bool,
            ct.c_bool,
            ct.c_int,
            ct.c_bool,
            ct.c_bool,
            ct.c_bool,
            ct.c_bool,
            ct.c_bool,
            ct.c_bool,
            ct.c_bool,
            ct.c_bool,
            ct.c_bool,
            ct.c_bool,
            ct.c_bool,
            ct.c_bool,
            ct.c_bool,
            ct.c_bool,  # include_lasers
            ct.c_float,
            ct.c_bool,
            ct.c_bool,
            ct.POINTER(ct.c_float),
        ]
        self.lib.clone_cpp.argtypes = [ct.POINTER(Struct)]
        self.lib.clone_cpp.restype = ct.POINTER(Struct)
        self.lib.alive_cpp.argtypes = [
            ct.POINTER(Struct),
            ct.POINTER(ct.c_bool),
        ]
        self.lib.snake_length_cpp.argtypes = [
            ct.POINTER(Struct),
            ct.POINTER(ct.c_int),
        ]
        self.lib.snake_body_length_cpp.argtypes = [
            ct.POINTER(Struct),
            ct.c_int,
        ]
        self.lib.snake_body_length_cpp.restype = ct.c_int
        self.lib.snake_pos_cpp.argtypes = [
            ct.POINTER(Struct),
            ct.c_int,
            ct.POINTER(ct.c_int),
        ]
        self.lib.num_food_cpp.argtypes = [ct.POINTER(Struct)]
        self.lib.num_food_cpp.restype = ct.c_int
        self.lib.food_pos_cpp.argtypes = [
            ct.POINTER(Struct),
            ct.POINTER(ct.c_int),
        ]
        self.lib.food_spawn_turns_cpp.argtypes = [
            ct.POINTER(Struct),
            ct.POINTER(ct.c_int),
        ]
        self.lib.turns_played_cpp.argtypes = [ct.POINTER(Struct)]
        self.lib.turns_played_cpp.restype = ct.c_int
        self.lib.snake_health_cpp.argtypes = [
            ct.POINTER(Struct),
            ct.POINTER(ct.c_int),
        ]
        self.lib.area_control_cpp.argtypes = [
            ct.POINTER(Struct),
            ct.POINTER(ct.c_float),
            ct.POINTER(ct.c_int),
            ct.POINTER(ct.c_int),
            ct.POINTER(ct.c_bool),
            ct.POINTER(ct.c_bool),
            ct.c_float,
            ct.c_float,
            ct.c_float,
            ct.c_float,
        ]
        self.lib.hazards_cpp.argtypes = [
            ct.POINTER(Struct),
            ct.POINTER(ct.c_bool),
        ]
        self.lib.snake_elim_cause_cpp.argtypes = [ct.POINTER(Struct), ct.c_int]
        self.lib.snake_elim_cause_cpp.restype = ct.c_int
        self.lib.snake_elim_killer_cpp.argtypes = [ct.POINTER(Struct), ct.c_int]
        self.lib.snake_elim_killer_cpp.restype = ct.c_int
        self.lib.snake_elim_turn_cpp.argtypes = [ct.POINTER(Struct), ct.c_int]
        self.lib.snake_elim_turn_cpp.restype = ct.c_int
        self.lib.set_elim_info_cpp.argtypes = [
            ct.POINTER(Struct),
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.c_int,
        ]
        self.lib.set_elim_info_cpp.restype = None
        self.lib.num_lasers_cpp.argtypes = [ct.POINTER(Struct)]
        self.lib.num_lasers_cpp.restype = ct.c_int
        self.lib.laser_info_cpp.argtypes = [
            ct.POINTER(Struct),
            ct.c_int,
            ct.POINTER(ct.c_int),
        ]
        self.lib.laser_info_cpp.restype = None
        self.lib.laser_cells_cpp.argtypes = [
            ct.POINTER(Struct),
            ct.c_int,
            ct.POINTER(ct.c_int),
        ]
        self.lib.laser_cells_cpp.restype = None
        self.lib.add_laser_cpp.argtypes = [
            ct.POINTER(Struct),
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.POINTER(ct.c_int),
        ]
        self.lib.add_laser_cpp.restype = None

        self.lib.compute_nash_cpp.argtypes = [
            ct.c_int,
            ct.POINTER(ct.c_int),
            ct.POINTER(ct.c_int),
            ct.POINTER(ct.c_int),
            ct.POINTER(ct.c_double),
            ct.POINTER(ct.c_double),
            ct.POINTER(ct.c_double),
        ]
        self.lib.compute_nash_cpp.restype = ct.c_int
        self.lib.set_seed.argtypes = [
            ct.c_int,
        ]

        self.lib.char_game_matrix_cpp.argtypes = [
            ct.POINTER(Struct),
            ct.POINTER(ct.c_int8),
        ]

    def get_area_control(
        self,
        num_snakes: int,
        state_p,  # ct.POINTER(Struct)
        weight: float,
        food_weight: float,
        hazard_weight: float,
        food_in_hazard_weight: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        # area array
        area_control_arr = np.zeros(shape=(num_snakes,), dtype=ct.c_float)
        area_control_p = area_control_arr.ctypes.data_as(ct.POINTER(ct.c_float))
        # food dist array
        food_dist_arr = np.zeros(shape=(num_snakes,), dtype=ct.c_int)
        food_dist_p = food_dist_arr.ctypes.data_as(ct.POINTER(ct.c_int))
        # tail dist array
        tail_dist_arr = np.zeros(shape=(num_snakes,), dtype=ct.c_int)
        tail_dist_p = tail_dist_arr.ctypes.data_as(ct.POINTER(ct.c_int))
        # reached tail array
        reached_tail_arr = np.zeros(shape=(num_snakes,), dtype=bool)
        reached_tail_p = reached_tail_arr.ctypes.data_as(ct.POINTER(ct.c_bool))
        # reached food array
        reached_food_arr = np.zeros(shape=(num_snakes,), dtype=bool)
        reached_food_p = reached_food_arr.ctypes.data_as(ct.POINTER(ct.c_bool))
        self.lib.area_control_cpp(
            state_p,
            area_control_p,
            food_dist_p,
            tail_dist_p,
            reached_tail_p,
            reached_food_p,
            weight,
            food_weight,
            hazard_weight,
            food_in_hazard_weight,
        )
        return (
            area_control_arr,
            food_dist_arr,
            tail_dist_arr,
            reached_tail_arr,
            reached_food_arr,
        )

    def compute_nash(
        self,
        available_actions: Sequence[
            Sequence[int]
        ],  # maps player(index of player_at_turn) to available actions
        joint_action_list: Sequence[tuple[int, ...]],
        joint_action_value_arr: np.ndarray,  # shape (num_joint_actions, num_player_at_turn)
        error_counter=None,  # mp.Array
    ) -> tuple[list[float], list[np.ndarray]]:
        # number of players and actions
        num_player = len(available_actions)
        num_available_actions = np.asarray(
            [len(available_actions[p]) for p in range(num_player)], dtype=ct.c_int
        )
        num_available_actions_p = num_available_actions.ctypes.data_as(
            ct.POINTER(ct.c_int)
        )
        # available actions
        flat_action_list = [a for sublist in available_actions for a in sublist]
        available_actions_arr = np.asarray(flat_action_list, dtype=ct.c_int)
        available_actions_p = available_actions_arr.ctypes.data_as(ct.POINTER(ct.c_int))
        joint_actions_arr = np.asarray(joint_action_list, dtype=ct.c_int).flatten()
        joint_actions_p = joint_actions_arr.ctypes.data_as(ct.POINTER(ct.c_int))
        joint_action_value_arr_flat = joint_action_value_arr.astype(
            ct.c_double
        ).flatten()
        joint_action_value_p = joint_action_value_arr_flat.ctypes.data_as(
            ct.POINTER(ct.c_double)
        )
        # result arrays
        result_values = np.zeros(shape=(num_player,), dtype=ct.c_double)
        result_values_p = result_values.ctypes.data_as(ct.POINTER(ct.c_double))
        result_policies = np.zeros_like(available_actions_arr, dtype=ct.c_double)
        result_policies_p = result_policies.ctypes.data_as(ct.POINTER(ct.c_double))
        res_code: int = self.lib.compute_nash_cpp(
            num_player,
            num_available_actions_p,
            available_actions_p,
            joint_actions_p,
            joint_action_value_p,
            result_values_p,
            result_policies_p,
        )
        if res_code != 0:
            # raise Exception(f'Unknown c++ Nash error: {available_actions=}\n\n {joint_action_list=}\n\n'
            #                 f' {joint_action_value_arr=}')
            print("C++ Nash Error (probably due to numerical issues)", flush=True)
            if error_counter is not None:
                with error_counter.get_lock():
                    error_counter.value += 1
            avg_values = np.mean(joint_action_value_arr, axis=0)
            value_list = list(avg_values)
            result_policy_list = []
            for aa in available_actions:
                result_policy_list.append(
                    np.ones(shape=(len(aa),), dtype=ct.c_float) / len(aa)
                )
        else:
            value_list = list(result_values)
            result_policy_list = []
            start_idx = 0
            for p in range(num_player):
                end_idx = start_idx + num_available_actions[p]
                result_policy_list.append(result_policies[start_idx:end_idx])
                start_idx = end_idx
        return value_list, result_policy_list


CPP_LIB = CPPLibrary()
