"""An agent that plays through a server of the Battlesnake API, as the competition engine calls it."""

import json
import sys
import urllib.error
import urllib.request

from hisss.api.agent import Agent
from hisss.api.types import Direction, Request


def _join(*parts: str) -> str:
    return "/".join(part.rstrip("/") for part in parts)


class RemoteAgent(Agent):
    """An agent that runs as a server somewhere else, for example a deployed agent or one started with
    :func:`~hisss.api.serve`. It sends the requests like the competition engine.

    When created, it asks the server for its name, author and color (``GET /?kilab=1``). A move that is missing, too
    late or invalid is None, and the snake then continues in its current direction.

    Args:
        url: URL of the server, for example ``http://localhost:8080``.
        name: Name of the agent. Defaults to the name the server reports.
        timeout_grace_factor: Additional time for a request, as a fraction of the timeout of the game.
        allow_failure: Whether to accept a server that does not answer when the agent is created.

    Raises:
        ValueError: If the server does not answer, unless ``allow_failure`` is True.
    """

    def __init__(
        self,
        url: str,
        name: str | None = None,
        timeout_grace_factor: float = 0.0,
        allow_failure: bool = False,
    ):
        if not url.startswith("http"):
            url = "http://" + url
        self.url = url
        self.name = name
        self.author: str | None = None
        self.color: str | None = None
        self.timeout_grace_factor = timeout_grace_factor
        try:
            with urllib.request.urlopen(
                _join(url, "?kilab=1"), timeout=0.5
            ) as response:
                info = json.loads(response.read())
        except (OSError, ValueError) as error:
            if not allow_failure:
                raise ValueError(f"agent did not respond ({url})") from error
            print(f"RemoteAgent ({url} did not respond initially)", file=sys.stderr)
            return
        if self.name is None:
            self.name = info.get("name")
        self.author = info.get("author")
        self.color = info.get("color")

    def get_name(self) -> str:
        return self.name or "RemoteBattlesnake"

    def get_color(self) -> str | None:
        return self.color

    def get_author(self) -> str | None:
        return self.author

    def _post(self, endpoint: str, request: Request) -> bytes | None:
        timeout = request.game.timeout / 1000 * (1 + self.timeout_grace_factor)
        http_request = urllib.request.Request(
            _join(self.url, endpoint),
            data=json.dumps(request.raw).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(http_request, timeout=timeout) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            print(
                f"ERROR: agent did not return 200 on {endpoint} call ({error.code})",
                file=sys.stderr,
            )
        except OSError:
            print(f"RemoteAgent ({self.url} raises request exception)", file=sys.stderr)
        return None

    def start(self, request: Request) -> None:
        self._post("start", request)

    def move(self, request: Request) -> Direction | tuple[Direction, str] | None:
        answer = self._post("move", request)
        if answer is None:
            return None
        try:
            data = json.loads(answer)
            direction = Direction(data["move"])
        except (ValueError, KeyError, TypeError):
            return None
        shout = data.get("shout")
        return (direction, shout) if shout is not None else direction

    def end(self, request: Request) -> None:
        self._post("end", request)
