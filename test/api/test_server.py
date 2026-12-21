import json
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from hisss.api import Agent, AgentServer, Direction, RemoteAgent, parse_request

DATA = Path(__file__).parent / "data"


def _example() -> dict:
    return json.loads((DATA / "move_laser.json").read_text())


class _Recorder(Agent):
    def __init__(self, answer=Direction.LEFT, delay=0.0, fail=False):
        self.calls = []
        self.answer = answer
        self.delay = delay
        self.fail = fail

    def get_name(self):
        return "Recorder"

    def get_color(self):
        return "#123456"

    def get_author(self):
        return "Tester"

    def start(self, request):
        self.calls.append(("start", request.turn))

    def move(self, request):
        self.calls.append(("move", request.turn))
        time.sleep(self.delay)
        if self.fail:
            raise RuntimeError("the agent failed")
        return self.answer

    def end(self, request):
        self.calls.append(("end", request.turn))


def _get(url: str) -> tuple[int, dict]:
    with urllib.request.urlopen(url, timeout=2) as response:
        return response.status, json.loads(response.read())


def _post(url: str, data) -> tuple[int, bytes, str]:
    body = data if isinstance(data, bytes) else json.dumps(data).encode()
    request = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=2) as response:
            return response.status, response.read(), response.headers["Content-Type"]
    except urllib.error.HTTPError as error:
        return error.code, error.read(), error.headers["Content-Type"]


class TestServer(unittest.TestCase):
    def test_info(self):
        with AgentServer(_Recorder()) as server:
            # like the starter server: author and color, the name only for the engine's "kilab" query
            self.assertEqual(
                (200, {"author": "Tester", "color": "#123456"}), _get(server.url + "/")
            )
            status, data = _get(server.url + "/?kilab=1")
            self.assertEqual(
                {"author": "Tester", "color": "#123456", "name": "Recorder"}, data
            )

    def test_info_without_author_and_color(self):
        class Plain(Agent):
            def move(self, request):
                return Direction.UP

        with AgentServer(Plain()) as server:
            self.assertEqual((200, {}), _get(server.url))
            self.assertEqual({"name": "Plain"}, _get(server.url + "/?kilab")[1])

    def test_start_move_end(self):
        agent = _Recorder()
        with AgentServer(agent) as server:
            self.assertEqual((200, b"ok"), _post(server.url + "/start", _example())[:2])
            status, body, content_type = _post(server.url + "/move", _example())
            self.assertEqual(200, status)
            self.assertEqual({"move": "left"}, json.loads(body))
            self.assertEqual("application/json", content_type)
            self.assertEqual((200, b"ok"), _post(server.url + "/end", _example())[:2])
        turn = _example()["turn"]
        self.assertEqual([("start", turn), ("move", turn), ("end", turn)], agent.calls)

    def test_move_with_shout(self):
        with AgentServer(_Recorder(answer=(Direction.DOWN, "hiss"))) as server:
            body = _post(server.url + "/move", _example())[1]
        self.assertEqual({"move": "down", "shout": "hiss"}, json.loads(body))

    def test_errors(self):
        with AgentServer(_Recorder(fail=True)) as server:
            self.assertEqual(500, _post(server.url + "/move", _example())[0])
            self.assertEqual(400, _post(server.url + "/move", b"not json")[0])
            self.assertEqual(404, _post(server.url + "/other", _example())[0])
            with self.assertRaises(urllib.error.HTTPError):
                _get(server.url + "/other")
            # the server keeps running after an error
            self.assertEqual(200, _post(server.url + "/start", _example())[0])


class TestRemoteAgent(unittest.TestCase):
    def test_plays_through_server(self):
        agent = _Recorder(answer=Direction.RIGHT)
        with AgentServer(agent) as server:
            remote = RemoteAgent(server.url)
            self.assertEqual("Recorder", remote.get_name())
            self.assertEqual("#123456", remote.get_color())
            self.assertEqual("Tester", remote.get_author())
            request = parse_request(_example())
            remote.start(request)
            self.assertEqual(Direction.RIGHT, remote.move(request))
            remote.end(request)
        self.assertEqual(["start", "move", "end"], [call for call, _ in agent.calls])

    def test_url_without_scheme(self):
        with AgentServer(_Recorder()) as server:
            remote = RemoteAgent(f"127.0.0.1:{server.port}")
            self.assertEqual("Recorder", remote.get_name())

    def test_failed_moves_are_none(self):
        request = parse_request(_example())
        request.game.timeout = 100
        with AgentServer(_Recorder(fail=True)) as server:
            self.assertIsNone(RemoteAgent(server.url).move(request))
        with AgentServer(_Recorder(delay=0.5)) as server:
            self.assertIsNone(RemoteAgent(server.url).move(request))
        with AgentServer(_Recorder(answer="sideways")) as server:  # type: ignore[arg-type]
            self.assertIsNone(RemoteAgent(server.url).move(request))

    def test_unreachable_server(self):
        server = AgentServer(_Recorder())
        url = server.url
        server.httpd.server_close()
        with self.assertRaises(ValueError):
            RemoteAgent(url)
        remote = RemoteAgent(url, allow_failure=True)
        self.assertEqual("RemoteBattlesnake", remote.get_name())
        self.assertIsNone(remote.move(parse_request(_example())))


class TestEndOfEliminatedSnake(unittest.TestCase):
    def _end_request(self, cause: str) -> dict:
        import hisss
        from hisss.game.export import battlesnake_request

        config = hisss.BattleSnakeConfig(
            w=11,
            h=11,
            num_players=2,
            laser=True,
            view_radius=5,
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
        )  # snake 0 eats, its laser eliminates snake 1
        data = battlesnake_request(game, 1)
        game.close()
        self.assertEqual("laser", data["you"]["elimination_event"]["cause"])
        data["you"]["elimination_event"]["cause"] = cause
        return data

    def test_every_elimination_cause_is_accepted(self):
        # regression: the types of the starter kit did not know the causes "laser" and "hazard", and the server
        # answered the /end request of such a snake with an error
        from hisss.api import HungryAgent, RandomAgent

        for cause in ["laser", "hazard", "snake-collision"]:
            for agent in [HungryAgent(), RandomAgent()]:
                with self.subTest(cause=cause, agent=agent.get_name()):
                    with AgentServer(agent) as server:
                        status, body, _ = _post(
                            server.url + "/end", self._end_request(cause)
                        )
                    self.assertEqual((200, b"ok"), (status, body))
                    event = parse_request(
                        self._end_request(cause)
                    ).you.elimination_event
                    assert event is not None
                    self.assertEqual(cause, event.cause)
