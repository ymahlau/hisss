"""Runs an agent as a web server of the Battlesnake API, as the competition engine calls it.

The server answers ``GET /`` with the author and color of the agent (and its name, if the query contains ``kilab``),
``POST /start`` and ``POST /end`` with ``ok`` and ``POST /move`` with the move of the agent as JSON, for example
``{"move": "up"}``. It only needs the Python standard library.
"""

import json
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from hisss.api.agent import Agent, move_to_json
from hisss.api.types import parse_request


def _make_handler(agent: Agent, verbose: bool) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            # no log line for every request
            pass

        def _send(self, status: int, body: str, content_type: str) -> None:
            data = body.encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _send_json(self, data: dict) -> None:
            self._send(200, json.dumps(data) + "\n", "application/json")

        def _send_error(self, status: int, message: str) -> None:
            self._send(status, message, "text/plain; charset=utf-8")

        def do_GET(self) -> None:
            url = urlparse(self.path)
            if url.path != "/":
                self._send_error(404, "Not Found")
                return
            data = {"author": agent.get_author(), "color": agent.get_color()}
            data = {key: value for key, value in data.items() if value is not None}
            # the competition engine asks for the name with the query parameter "kilab"
            if "kilab" in parse_qs(url.query, keep_blank_values=True):
                data["name"] = agent.get_name()
            self._send_json(data)

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            if path not in ("/start", "/move", "/end"):
                self._send_error(404, "Not Found")
                return
            start_time = time.time()
            try:
                length = int(self.headers.get("Content-Length", 0))
                request = parse_request(self.rfile.read(length))
            except (ValueError, KeyError, TypeError):
                self._send_error(400, "Bad Request")
                return
            try:
                if path == "/move":
                    answer = move_to_json(agent.move(request))
                    if verbose:
                        print(
                            f"MOVE: {answer['move']}, {time.time() - start_time:.3f}s"
                        )
                    self._send_json(answer)
                    return
                if path == "/start":
                    agent.start(request)
                else:
                    agent.end(request)
                if verbose:
                    print(path[1:].upper())
                self._send(200, "ok", "text/html; charset=utf-8")
            except Exception:
                traceback.print_exc(file=sys.stderr)
                self._send_error(500, "Internal Server Error")

    return Handler


class AgentServer:
    """A server for an agent, which runs in a background thread. It is useful for tests and notebooks.

    Example:
        >>> with hisss.AgentServer(hisss.RandomAgent(), port=0) as server:
        ...     remote = hisss.RemoteAgent(server.url)

    Args:
        agent: The agent.
        port: Port of the server, 0 selects a free port.
        host: Address the server listens on. ``0.0.0.0`` accepts connections from other computers.
        verbose: Whether to print every request.
    """

    def __init__(
        self,
        agent: Agent,
        port: int = 0,
        host: str = "127.0.0.1",
        verbose: bool = False,
    ):
        self.httpd = ThreadingHTTPServer((host, port), _make_handler(agent, verbose))
        self.httpd.daemon_threads = True
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        return int(self.httpd.server_address[1])

    @property
    def url(self) -> str:
        """URL of the server on this computer."""
        host = str(self.httpd.server_address[0])
        if host == "0.0.0.0":
            host = "127.0.0.1"
        return f"http://{host}:{self.port}"

    def start(self) -> "AgentServer":
        """Start the server in a background thread."""
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        """Stop the server."""
        self.httpd.shutdown()
        self.httpd.server_close()
        if self._thread is not None:
            self._thread.join()

    def __enter__(self) -> "AgentServer":
        return self.start()

    def __exit__(self, *args) -> None:
        self.stop()


def serve(agent: Agent, port: int, host: str = "0.0.0.0", verbose: bool = True) -> None:
    """Run an agent as a server of the Battlesnake API until the program is stopped.

    Open ``http://<address>:<port>/`` in a browser to check that the server runs: it shows the author and color of the
    agent.

    Args:
        agent: The agent.
        port: Port of the server.
        host: Address the server listens on. The default ``0.0.0.0`` accepts connections from other computers.
        verbose: Whether to print every request.

    Example:
        >>> hisss.serve(hisss.HungryAgent(), port=8080)
    """
    if port is None:
        raise ValueError("please select your port")
    server = AgentServer(agent, port=port, host=host, verbose=verbose)
    print(f"\nRunning Battlesnake at http://{host}:{port}")
    try:
        server.httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.httpd.server_close()
