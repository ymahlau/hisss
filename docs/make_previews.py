"""Draws the preview images of the tiles on the overview pages of the documentation.

Run it from the root of the repository: ``python docs/make_previews.py``, or ``python docs/make_previews.py batch``
for single previews. The images are written to ``docs/source/_static/previews``.
"""

import html
import json
import random
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

import hisss

OUT = Path(__file__).parent / "source" / "_static" / "previews"
SIZE = 300
BACKGROUND = "rgb(30,30,36)"


def find_game(
    config: hisss.BattleSnakeConfig,
    condition: Callable[[hisss.BattleSnakeGame], bool],
    max_turns: int = 300,
) -> hisss.BattleSnakeGame:
    """Play random games until a turn fulfills the condition and return the game in this turn."""
    for seed in range(500):
        random.seed(seed)
        hisss.set_seed(seed)
        game = hisss.BattleSnakeGame(config)
        while not game.is_terminal() and game.turns_played < max_turns:
            if condition(game):
                return game
            game.step(
                tuple(
                    random.choice(game.available_actions(p))
                    for p in game.players_at_turn()
                )
            )
        game.close()
    raise RuntimeError("no game fulfills the condition")


def crosses_edge(game: hisss.BattleSnakeGame, min_cells: int) -> bool:
    """Whether a snake goes through the wall with at least ``min_cells`` body cells on each side."""
    for p in game.players_alive():
        body = game.player_pos(p)
        for i, ((x0, y0), (x1, y1)) in enumerate(zip(body, body[1:])):
            if (abs(x0 - x1) > 1 or abs(y0 - y1) > 1) and min(
                i + 1, len(body) - i - 1
            ) >= min_cells:
                return True
    return False


def save(name: str, image: hisss.BoardImage) -> None:
    image.save(str(OUT / f"{name}.svg"))


def wrapped() -> None:
    config = hisss.BattleSnakeConfig(
        w=11, h=11, num_players=2, wrapped=True, all_actions_legal=False, min_food=6
    )
    config.ec.include_board = False
    game = find_game(
        config, lambda g: len(g.players_alive()) == 2 and crosses_edge(g, min_cells=4)
    )
    save("wrapped", game.draw(size=SIZE, sidebar=False))


def royale() -> None:
    config = hisss.standard_config()
    config.royale = True
    config.shrink_n_turns = 8
    config.all_actions_legal = False
    game = find_game(
        config, lambda g: g.turns_played > 40 and len(g.players_alive()) >= 3
    )
    save("royale", game.draw(size=SIZE, sidebar=False))


def constrictor() -> None:
    config = hisss.duel_config()
    config.constrictor = True
    config.all_actions_legal = False
    game = find_game(
        config, lambda g: g.turns_played > 30 and len(g.players_alive()) == 2
    )
    save("constrictor", game.draw(size=SIZE, sidebar=False))


def laser() -> None:
    config = hisss.standard_config()
    config.laser = True
    config.min_food = 4
    config.all_actions_legal = False
    game = find_game(
        config,
        lambda g: (
            len(g.lasers()) >= 1 and len(g.players_alive()) == 4 and g.turns_played > 5
        ),
    )
    save("laser", game.draw(size=SIZE, sidebar=False))


def restricted() -> None:
    config = hisss.restricted_standard_config()
    config.all_actions_legal = False

    def condition(game):
        if game.turns_played < 15 or 0 not in game.players_alive():
            return False
        visible = game.visible_cells(0)
        others = [c for p in game.players_alive() if p != 0 for c in game.player_pos(p)]
        return any(visible[x, y] for x, y in others)

    game = find_game(config, condition)
    save("restricted", game.draw(player=0, size=SIZE, sidebar=False))


def rules() -> None:
    config = hisss.blackout27_config()
    config.all_actions_legal = False
    game = find_game(
        config,
        lambda g: (
            len(g.lasers()) >= 1 and len(g.players_alive()) == 4 and g.turns_played > 10
        ),
    )
    save("rules", game.draw(size=SIZE, sidebar=False))


def nash() -> None:
    config = hisss.duel_config()
    config.all_actions_legal = False
    config.init_snake_pos = {
        0: [[4, 4], [3, 4], [2, 4], [1, 4], [0, 4]],
        1: [[5, 5], [6, 5], [6, 6], [5, 6]],
    }
    config.init_snake_len = [6, 5]
    config.init_food_pos = [[9, 1]]
    game = hisss.BattleSnakeGame(config)
    save("nash", game.draw(size=SIZE, sidebar=False))


def batch() -> None:
    # nine games of a batch, in a grid
    config = hisss.standard_config()
    config.all_actions_legal = False
    games = hisss.BattleSnakeBatch(config, num_games=9, seed=3)
    rng = np.random.default_rng(3)
    for _ in range(25):
        scores = rng.random((9, 4, 4)) * games.legal_actions()
        games.step(scores.argmax(axis=-1))
    size, gap = 94, 6
    # a lighter background separates the boards
    parts = [f'<rect width="{SIZE}" height="{SIZE}" fill="rgb(90,90,108)"/>']
    for i in range(9):
        game = games.game(i)
        svg = game.draw(size=size, sidebar=False).svg
        game.close()
        x, y = 3 + (i % 3) * (size + gap), 3 + (i // 3) * (size + gap)
        parts.append(svg.replace("<svg ", f'<svg x="{x}" y="{y}" ', 1))
    games.close()
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{SIZE}" height="{SIZE}" '
        f'viewBox="0 0 {SIZE} {SIZE}">{"".join(parts)}</svg>'
    )
    (OUT / "batch.svg").write_text(svg)


def reinforcement_learning() -> None:
    # three layers of an observation as heat maps
    config = hisss.BattleSnakeConfig(
        w=7,
        h=7,
        num_players=2,
        init_snake_pos={
            0: [[1, 1], [1, 2], [1, 3], [2, 3]],
            1: [[5, 5], [5, 4], [4, 4]],
        },
        init_food_pos=[[3, 1], [4, 6]],
        init_snake_len=[4, 3],
    )
    game = hisss.BattleSnakeGame(config)
    obs, _, _ = game.get_obs()
    layers = hisss.encoding_layer_indices(config)
    names = [
        ("current_food", (255, 0, 68)),
        ("0_snake_body", (46, 204, 113)),
        ("1_snake_body", (52, 152, 219)),
    ]
    cell, gap = 12, 6
    width = 9 * cell
    parts = [f'<rect width="{SIZE}" height="{SIZE}" fill="{BACKGROUND}"/>']
    for i, (name, (r, g, b)) in enumerate(names):
        layer = np.flipud(obs[0, :, :, layers[name]].T)
        ox, oy = 30 + i * 72, 30 + i * 72
        parts.append(
            f'<rect x="{ox - gap}" y="{oy - gap}" width="{width + 2 * gap}" height="{width + 2 * gap}" '
            f'rx="6" fill="rgb(40,40,48)" stroke="rgb(80,80,96)"/>'
        )
        for y in range(layer.shape[0]):
            for x in range(layer.shape[1]):
                value = float(np.clip(abs(layer[y, x]), 0, 1))
                if value > 0:
                    alpha = 0.35 + 0.65 * value
                    parts.append(
                        f'<rect x="{ox + x * cell}" y="{oy + y * cell}" width="{cell - 1}" '
                        f'height="{cell - 1}" fill="rgb({r},{g},{b})" fill-opacity="{alpha:.2f}"/>'
                    )
                else:
                    parts.append(
                        f'<rect x="{ox + x * cell}" y="{oy + y * cell}" width="{cell - 1}" '
                        f'height="{cell - 1}" fill="rgb(55,55,66)"/>'
                    )
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{SIZE}" height="{SIZE}" '
        f'viewBox="0 0 {SIZE} {SIZE}">{"".join(parts)}</svg>'
    )
    (OUT / "reinforcement_learning.svg").write_text(svg)
    game.close()


def export() -> None:
    # the beginning of the JSON of a snake in a request
    game = hisss.BattleSnakeGame(hisss.restricted_duel_config())
    data = json.loads(hisss.to_battlesnake_json(game, player=0))
    snake = {
        key: data["you"][key] for key in ["id", "health", "length", "head", "body"]
    }
    lines = ["{", f'  "turn": {data["turn"]},', '  "you": {']
    lines += ["    " + line for line in json.dumps(snake, indent=2).splitlines()[1:-1]]
    lines += ["  },", '  "board": { ... }', "}"]
    text = "".join(
        f'<text x="24" y="{40 + 18 * i}" font-family="monospace" font-size="13" fill="rgb(220,220,230)">'
        f"{html.escape(line)}</text>"
        for i, line in enumerate(lines[:14])
    )
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{SIZE}" height="{SIZE}" viewBox="0 0 {SIZE} {SIZE}">'
        f'<rect width="{SIZE}" height="{SIZE}" fill="{BACKGROUND}"/>{text}</svg>'
    )
    (OUT / "export.svg").write_text(svg)
    game.close()


if __name__ == "__main__":
    # all previews, or only the previews named on the command line
    previews = [
        wrapped,
        royale,
        constrictor,
        laser,
        restricted,
        rules,
        nash,
        batch,
        reinforcement_learning,
        export,
    ]
    names = sys.argv[1:]
    OUT.mkdir(parents=True, exist_ok=True)
    for make in previews:
        if not names or make.__name__ in names:
            make()
            print("drew", make.__name__)
