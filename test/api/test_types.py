import json
import unittest
from pathlib import Path

import numpy as np

import hisss
from hisss.api import Direction, Point, parse_request
from hisss.api.baselines import HungryAgent, RandomAgent, obstacle_map

DATA = Path(__file__).parent / "data"


def _load(name: str) -> dict:
    return json.loads((DATA / f"{name}.json").read_text())


class TestDirection(unittest.TestCase):
    def test_actions_match_hisss(self):
        self.assertEqual(hisss.UP, Direction.UP.action)
        self.assertEqual(hisss.RIGHT, Direction.RIGHT.action)
        self.assertEqual(hisss.DOWN, Direction.DOWN.action)
        self.assertEqual(hisss.LEFT, Direction.LEFT.action)
        for action in range(4):
            self.assertEqual(action, Direction.from_action(action).action)

    def test_deltas(self):
        self.assertEqual((0, 1), Direction.UP.delta)
        self.assertEqual((-1, 0), Direction.LEFT.delta)
        self.assertEqual(Direction.DOWN, Direction.from_delta((0, -1)))
        self.assertIsNone(Direction.from_delta((1, 1)))
        self.assertEqual("up", Direction("up").value)


class TestParseRequest(unittest.TestCase):
    def test_hidden_parts_and_laser(self):
        data = _load("move_laser")
        request = parse_request(json.dumps(data))
        self.assertEqual(data, request.raw)
        self.assertEqual(5, request.game.ruleset.settings.view_radius)
        self.assertTrue(request.game.ruleset.settings.laser_enabled)
        self.assertEqual(500, request.game.timeout)
        # the own snake is always visible
        self.assertTrue(request.you.fully_visible)
        self.assertIsNotNone(request.you.health)
        others = [s for s in request.board.snakes if s.id != request.you.id]
        for snake in others:
            self.assertEqual([None], snake.body)
            self.assertIsNone(snake.head)
            self.assertIsNone(snake.health)
        # a laser whose shooter is hidden
        laser = request.board.lasers[0]
        self.assertIsNone(laser.snake_id)
        self.assertIsNone(laser.origin)
        self.assertIsNone(laser.direction)
        self.assertEqual(Point(5, 0), laser.cells[0])

    def test_partly_hidden_snake(self):
        request = parse_request(_load("move_partly_hidden"))
        partly = [
            s for s in request.board.snakes if not s.fully_visible and s.visible_body
        ]
        self.assertTrue(partly)
        snake = partly[0]
        self.assertIn(None, snake.body)
        self.assertEqual([p for p in snake.body if p is not None], snake.visible_body)

    def test_eliminated_you(self):
        request = parse_request(_load("end_eliminated"))
        event = request.you.elimination_event
        assert event is not None
        self.assertEqual("snake-collision", event.cause)
        self.assertNotIn(request.you.id, [s.id for s in request.board.snakes])

    def test_all_modes_of_hisss(self):
        configs = [
            hisss.duel_config(),
            hisss.standard_config(),
            hisss.blackout27_config(),
        ]
        for config in configs:
            game = hisss.BattleSnakeGame(config)
            for p in range(game.num_players):
                request = parse_request(hisss.to_battlesnake_json(game, p))
                self.assertEqual(game.turns_played, request.turn)
                self.assertEqual(config.w, request.board.width)
                self.assertEqual(
                    config.view_radius, request.game.ruleset.settings.view_radius
                )
                head = game.player_pos(p)[0]
                self.assertEqual(Point(*head), request.you.head)
                self.assertEqual(game.player_lengths()[p], request.you.length)
            game.close()

    def test_unknown_keys_are_ignored(self):
        data = _load("move_laser")
        data["board"]["something_new"] = 1
        data["you"]["new_field"] = {"a": 1}
        parse_request(data)


class TestBaselines(unittest.TestCase):
    def test_hidden_parts_are_no_obstacles(self):
        # regression: a hidden part {"x": -1, "y": -1} was read as a cell and blocked the top right corner
        request = parse_request(_load("move_partly_hidden"))
        obstacles = obstacle_map(request)
        visible = {
            (p.x, p.y)
            for s in request.board.snakes
            for p in s.body[:-1]
            if p is not None
        }
        self.assertEqual(visible, {(int(x), int(y)) for y, x in np.argwhere(obstacles)})

    def test_baselines_move_in_every_example(self):
        for name in ["move_laser", "move_partly_hidden"]:
            request = parse_request(_load(name))
            for agent in [RandomAgent(), HungryAgent()]:
                agent.start(request)
                self.assertIsInstance(agent.move(request), Direction)
                agent.end(request)

    def test_hungry_agent_remembers_food_per_snake(self):
        agent = HungryAgent()
        request = parse_request(_load("move_laser"))
        agent.start(request)
        agent.move(request)
        self.assertIn((request.game.id, request.you.id), agent.memory)
        agent.end(parse_request(_load("move_laser")))
        self.assertNotIn((request.game.id, request.you.id), agent.memory)
