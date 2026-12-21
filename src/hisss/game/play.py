"""Plays a whole game directly with the simulator of hisss, for example to evaluate policies."""

import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from hisss.game.battlesnake import BattleSnakeGame, set_seed
from hisss.game.config import BattleSnakeConfig
from hisss.game.state import EliminationEvent
from hisss.game.video import GameVideo

if TYPE_CHECKING:
    from hisss.api.convert import Replay

#: A policy returns the action (UP, RIGHT, DOWN or LEFT) of a player in the current state of a game.
Policy = Callable[[BattleSnakeGame, int], int]


def random_policy(game: BattleSnakeGame, player: int) -> int:
    """A random available action of the player."""
    return random.choice(game.available_actions(player))


@dataclass
class PlayResult:
    """The result of a game played with :func:`play`."""

    #: Number of turns played in total.
    turns: int
    #: Sum of the rewards of each player in the turns of this game played by :func:`play`.
    rewards: np.ndarray
    #: Players alive at the end.
    alive: list[int]
    #: Player that won, None if no player or several players are alive.
    winner: int | None
    #: Elimination of each eliminated player.
    eliminations: dict[int, EliminationEvent]
    #: The video of the game, if it was recorded.
    video: GameVideo | None = None
    #: The replay of the game, if it was recorded, see :class:`~hisss.api.Replay`.
    replay: "Replay | None" = None

    def save_replay(self, path: str | Path) -> None:
        """Save the replay of the game as a JSON file.

        Raises:
            ValueError: If the game was played without ``replay=True``.
        """
        if self.replay is None:
            raise ValueError("The game has no replay, play it with replay=True")
        self.replay.save(path)


def play(
    game: BattleSnakeConfig | BattleSnakeGame,
    policies: Sequence[Policy],
    max_turns: int | None = None,
    seed: int | None = None,
    video: bool = False,
    video_size: int = 500,
    replay: bool = False,
) -> PlayResult:
    """Play a game with the simulator of hisss until it ends.

    In every turn, every player at turn chooses its action with its policy, a function ``policy(game, player)`` that
    returns an action. This is the fast way to play many games, for example to evaluate policies. To test agents of the
    Battlesnake API under the conditions of the competition, use :func:`~hisss.api.play_api_match`.

    Args:
        game: A configuration, for which a new game is created and closed at the end, or a game, which is played from
            its current state and stays open.
        policies: One policy for each player.
        max_turns: Stop after this number of turns. None plays until the game ends.
        seed: Seed of the random start positions and food of a new game, and of :func:`random_policy`.
        video: Whether to record a video of the game.
        video_size: Width of the board in the video in pixels.
        replay: Whether to record a replay of the game, which :meth:`~hisss.api.Replay.save` saves as a file.

    Returns:
        The rewards, the players alive at the end and the eliminations, and the video and replay if recorded.

    Example:
        >>> result = hisss.play(hisss.duel_config(), [hisss.random_policy, hisss.random_policy])
        >>> print(result.turns, result.winner, result.rewards)
    """
    if seed is not None:
        set_seed(seed)
        random.seed(seed)
    own_game = isinstance(game, BattleSnakeConfig)
    if isinstance(game, BattleSnakeConfig):
        game = BattleSnakeGame(game)
    try:
        if len(policies) != game.num_players:
            raise ValueError(
                f"The game has {game.num_players} players, but there are {len(policies)} policies"
            )
        recording = GameVideo(size=video_size) if video else None
        if recording is not None:
            recording.add_frame(game)
        recorded_replay = None
        if replay:
            # the replay is in the format of the Battlesnake API, which hisss.api implements
            from hisss.api.convert import Replay

            recorded_replay = Replay.start(game)
        rewards = np.zeros(game.num_players)
        turns = 0
        while not game.is_terminal() and (max_turns is None or turns < max_turns):
            actions = tuple(policies[p](game, p) for p in game.players_at_turn())
            step_rewards, _, _ = game.step(actions)
            rewards += step_rewards
            turns += 1
            if recording is not None:
                recording.add_frame(game)
            if recorded_replay is not None:
                recorded_replay.add_turn(game)
        alive = game.players_alive()
        return PlayResult(
            turns=game.turns_played,
            rewards=rewards,
            alive=alive,
            winner=alive[0] if len(alive) == 1 else None,
            eliminations=dict(game.get_state().elimination_events or {}),
            video=recording,
            replay=recorded_replay,
        )
    finally:
        if own_game:
            game.close()
