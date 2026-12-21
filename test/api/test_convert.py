import json
import random
import unittest
from pathlib import Path

import hisss
from hisss.api import (
    config_from_game,
    parse_request,
    state_from_board,
)
from hisss.game.export import (
    battlesnake_board,
    battlesnake_game_info,
    battlesnake_request,
)

DATA = Path(__file__).parent / "data"


def _random_games():
    configs = {
        "standard": hisss.standard_config(),
        "blackout": hisss.blackout27_config(),
        "wrapped": hisss.BattleSnakeConfig(w=7, h=7, num_players=3, wrapped=True),
        "royale": hisss.BattleSnakeConfig(
            w=7, h=7, num_players=2, royale=True, shrink_n_turns=3
        ),
        "constrictor": hisss.BattleSnakeConfig(
            w=7, h=7, num_players=2, constrictor=True
        ),
    }
    configs["wrapped"].ec.include_board = False
    for name, config in configs.items():
        config.all_actions_legal = False
        rng = random.Random(len(name))
        hisss.set_seed(len(name))
        game = hisss.BattleSnakeGame(config)
        while True:
            yield name, game
            if game.is_terminal() or game.turns_played > 40:
                break
            game.step(
                tuple(
                    rng.choice(game.available_actions(p))
                    for p in game.players_at_turn()
                )
            )
        game.close()


class TestConvert(unittest.TestCase):
    def test_board_round_trip(self):
        # the whole board of every turn, as in a replay, restores the game exactly
        for name, game in _random_games():
            with self.subTest(mode=name, turn=game.turns_played):
                ids = [f"id-{p}" for p in range(game.num_players)]
                board = json.loads(json.dumps(battlesnake_board(game, snake_ids=ids)))
                converted = state_from_board(
                    battlesnake_game_info(game), board, game.turns_played, ids
                )
                self.assertEqual(game.get_state(), converted.state)
                restored = converted.to_game()
                self.assertTrue(game == restored)
                restored.close()

    def test_config_from_game(self):
        for name, game in _random_games():
            if game.turns_played > 0:
                continue
            converted = config_from_game(
                battlesnake_game_info(game), game.cfg.w, game.cfg.h, game.num_players
            )
            for attribute in [
                "w",
                "h",
                "num_players",
                "min_food",
                "food_spawn_chance",
                "wrapped",
                "royale",
                "constrictor",
                "shrink_n_turns",
                "hazard_damage",
                "view_radius",
                "laser",
                "laser_body_damage",
                "laser_head_damage",
            ]:
                self.assertEqual(
                    getattr(game.cfg, attribute),
                    getattr(converted, attribute),
                    (name, attribute),
                )

    def test_config_of_engine_requests(self):
        for name in ["move_laser", "move_partly_hidden", "end_eliminated"]:
            request = parse_request(json.loads((DATA / f"{name}.json").read_text()))
            board = request.board
            config = config_from_game(
                request.game, board.width, board.height, len(board.snakes)
            )
            self.assertEqual((15, 15), (config.w, config.h))
            self.assertEqual(5, config.view_radius)
            self.assertTrue(config.laser)
            self.assertEqual(
                (10, 50), (config.laser_body_damage, config.laser_head_damage)
            )
            self.assertFalse(config.wrapped or config.royale or config.constrictor)
            hisss.BattleSnakeGame(config).close()

    def test_export_with_ids_names_and_colors(self):
        config = hisss.BattleSnakeConfig(
            w=11,
            h=11,
            num_players=2,
            laser=True,
            min_food=0,
            food_spawn_chance=0,
            init_snake_pos={0: [[2, 5], [1, 5], [0, 5]], 1: [[7, 6], [7, 7], [7, 8]]},
            init_food_pos=[[3, 5]],
            init_snake_len=[3, 3],
            init_snake_health=[100, 40],
        )
        game = hisss.BattleSnakeGame(config)
        game.step(
            (hisss.RIGHT, hisss.DOWN)
        )  # snake 0 eats, its laser hits the head of snake 1
        data = battlesnake_request(
            game,
            1,
            snake_ids=["a", "b"],
            names=["Alpha", "Beta"],
            colors=[(1, 2, 3), (4, 5, 6)],
            game_id="g",
            timeout=300,
        )
        self.assertEqual("g", data["game"]["id"])
        self.assertEqual(300, data["game"]["timeout"])
        self.assertEqual("b", data["you"]["id"])
        self.assertEqual("Beta", data["you"]["name"])
        self.assertEqual([4, 5, 6], data["you"]["customizations"]["color"])
        self.assertEqual(
            {"cause": "laser", "turn": 1, "by": "a"}, data["you"]["elimination_event"]
        )
        self.assertEqual("a", data["board"]["lasers"][0]["snake_id"])
        with self.assertRaises(ValueError):
            battlesnake_request(game, 0, snake_ids=["a"])
        game.close()
