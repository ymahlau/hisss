import random
import tempfile
import time
import unittest
from pathlib import Path

import hisss
from hisss.api import (
    Agent,
    AgentServer,
    Direction,
    HungryAgent,
    RandomAgent,
    RemoteAgent,
    load_replay,
    play_api_match,
)
from hisss.api.local import _current_direction


class _Logger(Agent):
    """Logs every call and plays randomly without running into walls or bodies."""

    def __init__(self, inner: Agent | None = None):
        self.inner = inner or RandomAgent()
        self.calls: list[tuple[str, int, bool]] = []

    def start(self, request):
        self.calls.append(
            ("start", request.turn, request.you.elimination_event is None)
        )

    def move(self, request):
        self.calls.append(("move", request.turn, True))
        return self.inner.move(request)

    def end(self, request):
        self.calls.append(("end", request.turn, request.you.elimination_event is None))


class _Fixed(Agent):
    def __init__(self, answer=None, delay=0.0, fail=False):
        self.answer, self.delay, self.fail = answer, delay, fail

    def move(self, request):
        time.sleep(self.delay)
        if self.fail:
            raise RuntimeError("failure")
        return self.answer


def _small_config(**kwargs) -> hisss.BattleSnakeConfig:
    return hisss.BattleSnakeConfig(
        w=7,
        h=7,
        num_players=2,
        init_snake_pos={0: [[1, 1], [1, 0]], 1: [[5, 5], [5, 6]]},
        init_snake_len=[2, 2],
        init_food_pos=[],
        min_food=0,
        food_spawn_chance=0,
        **kwargs,
    )


class TestPlayGame(unittest.TestCase):
    def test_blackout_game(self):
        random.seed(0)
        agents = [HungryAgent(), RandomAgent(), HungryAgent(), RandomAgent()]
        result = play_api_match(agents, seed=0, video=True, video_size=120)
        self.assertGreater(result.turns, 0)
        self.assertEqual(result.turns + 1, len(result.replay))
        assert result.video is not None
        self.assertEqual(result.turns + 1, len(result.video))
        self.assertEqual(["Hungry Caterpillar", "Mr. Unpredictable"] * 2, result.names)
        self.assertEqual(4 - len(result.alive), len(result.eliminations))
        self.assertTrue(result.winner is None or result.alive == [result.winner])
        self.assertEqual(result.turns, len(result.moves))

    def test_call_order_of_the_engine(self):
        # /start for all snakes in turn 0, /move for the living snakes, /end after the next turn of an elimination
        # and for all snakes at the end of the game. The turn of /end is the turn before the step.
        random.seed(1)
        agents = [_Logger() for _ in range(4)]
        result = play_api_match(agents, seed=1)
        events = result.eliminations
        last = result.turns - 1
        for p, agent in enumerate(agents):
            self.assertEqual(("start", 0, True), agent.calls[0])
            moves = [turn for call, turn, _ in agent.calls if call == "move"]
            dead_turn = events[p].turn if p in events else result.turns
            self.assertEqual(list(range(dead_turn)), moves)
            ends = [(turn, alive) for call, turn, alive in agent.calls if call == "end"]
            expected = []
            if p in events and events[p].turn <= last:
                expected.append((events[p].turn, False))
            if not expected or expected[-1][0] != last:
                expected.append((last, p not in events))
            self.assertEqual(expected, ends)

    def test_missing_move_continues_in_current_direction(self):
        # snake 0 moves up from (1, 1), snake 1 moves down from (5, 5)
        for agent in [
            _Fixed(None),
            _Fixed(fail=True),
            _Fixed("sideways"),
            _Fixed(Direction.LEFT, delay=0.3),
        ]:
            result = play_api_match(
                [agent, _Fixed(Direction.DOWN)],
                config=_small_config(),
                timeout=0.1,
                max_turns=2,
            )
            self.assertEqual({0: None, 1: Direction.DOWN}, result.moves[0])
            head = result.replay.boards[2]["snakes"][0]["body"][0]
            self.assertEqual({"x": 1, "y": 3}, head)

    def test_current_direction(self):
        self.assertIsNone(_current_direction([(3, 3)]))
        self.assertEqual(Direction.UP, _current_direction([(3, 4), (3, 3)]))
        self.assertEqual(Direction.LEFT, _current_direction([(2, 3), (3, 3)]))
        # over the edge of a wrapped board
        self.assertEqual(Direction.RIGHT, _current_direction([(0, 3), (6, 3)]))
        self.assertEqual(Direction.DOWN, _current_direction([(3, 6), (3, 0)]))

    def test_max_turns_ends_every_snake(self):
        agents = [_Logger(_Fixed(Direction.UP)), _Logger(_Fixed(Direction.DOWN))]
        config = _small_config()
        config.init_snake_pos = {0: [[1, 1]], 1: [[5, 5]]}
        result = play_api_match(agents, config=config, max_turns=2)
        self.assertEqual(2, result.turns)
        for agent in agents:
            self.assertEqual(("end", 2, True), agent.calls[-1])

    def test_wrong_number_of_agents(self):
        with self.assertRaises(ValueError):
            play_api_match([RandomAgent()], config=hisss.duel_config())

    def test_remote_agents(self):
        random.seed(2)
        with AgentServer(HungryAgent()) as server:
            agents = [RemoteAgent(server.url), RandomAgent()]
            result = play_api_match(
                agents, config=hisss.blackout27_config(2), seed=2, max_turns=30
            )
        self.assertEqual("Hungry Caterpillar", result.names[0])
        self.assertTrue(
            all(moves.get(0) is not None for moves in result.moves if 0 in moves)
        )

    def test_replay(self):
        random.seed(3)
        result = play_api_match(
            [HungryAgent(), RandomAgent()],
            config=hisss.blackout27_config(2),
            seed=3,
            max_turns=20,
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "game.replay"
            result.save_replay(str(path))
            replay = load_replay(path)
        self.assertEqual(len(result.replay), len(replay))
        self.assertEqual(result.names, replay.names)
        self.assertEqual(result.replay.snake_ids, replay.snake_ids)
        last = replay.game_at(len(replay) - 1)
        self.assertEqual(result.turns, last.turns_played)
        self.assertEqual(sorted(result.alive), last.players_alive())
        last.close()
        video = replay.video(size=100)
        self.assertEqual(len(replay), len(video))
