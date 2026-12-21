"""The interface of an agent that plays Battlesnake through the Battlesnake API."""

from abc import ABC, abstractmethod

from hisss.api.types import Direction, Request


class Agent(ABC):
    """An agent that plays Battlesnake. It receives a :class:`~hisss.api.Request` and returns its move.

    The same agent can run as a server with :func:`~hisss.api.serve` and play local games with
    :func:`~hisss.api.play_api_match`. Subclasses implement :meth:`move`, all other methods are optional.

    Example:
        >>> class AlwaysUp(hisss.Agent):
        ...     def move(self, request):
        ...         return hisss.Direction.UP
    """

    def get_name(self) -> str:
        """Name of the agent."""
        return type(self).__name__

    def get_color(self) -> str | None:
        """Color of the snake as hex string, for example ``"#32CD32"``."""
        return None

    def get_author(self) -> str | None:
        """Author of the agent."""
        return None

    def start(self, request: Request) -> None:
        """Called once at the start of every game."""

    @abstractmethod
    def move(self, request: Request) -> Direction | tuple[Direction, str] | None:
        """Called in every turn in which the snake is alive.

        Args:
            request: What the snake sees in this turn.

        Returns:
            The move, optionally together with a shout. If the move is missing or invalid, the snake continues in its
            current direction.
        """

    def end(self, request: Request) -> None:
        """Called when the snake is eliminated or the game ends."""


def move_to_json(result: Direction | tuple[Direction, str] | None) -> dict:
    """Convert the result of :meth:`Agent.move` into the JSON answer of a ``/move`` request."""
    shout = None
    if isinstance(result, tuple):
        result, shout = result
    if result is None:
        raise ValueError("The agent returned no move")
    answer: dict = {"move": Direction(result).value}
    if shout is not None:
        answer["shout"] = shout
    return answer
