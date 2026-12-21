import os
import tempfile
import unittest
import xml.etree.ElementTree as ET

from hisss import BattleSnakeConfig, BattleSnakeGame, BoardImage, draw_game
from hisss.game.battlesnake import DOWN, LEFT, RIGHT, UP
from hisss.game.encoding import SimpleBattleSnakeEncodingConfig

SVG = "{http://www.w3.org/2000/svg}"


def _laser_game(view_radius=None, wrapped=False) -> BattleSnakeGame:
    ec = SimpleBattleSnakeEncodingConfig()
    ec.include_board = not wrapped
    gc = BattleSnakeConfig(
        w=11,
        h=11,
        num_players=4,
        min_food=0,
        food_spawn_chance=0,
        init_snake_pos={
            0: [[2, 5], [1, 5], [0, 5], [0, 4]],
            1: [[7, 7], [7, 6], [7, 5], [7, 4]],
            2: [[9, 6], [9, 7], [9, 8]],
            3: [[3, 9], [4, 9], [5, 9]],
        },
        init_food_pos=[[3, 5], [5, 2]],
        init_snake_len=[4, 4, 3, 3],
        init_snake_health=[100, 100, 100, 1],
        init_hazards=[[10, y] for y in range(11)],
        hazard_damage=0,
        laser=True,
        view_radius=view_radius,
        wrapped=wrapped,
        ec=ec,
    )
    game = BattleSnakeGame(gc)
    # snake 0 eats and fires along row 5, the head of snake 2 moves onto the laser, snake 3 starves
    game.step((RIGHT, UP, DOWN, LEFT))
    return game


class TestDrawing(unittest.TestCase):
    def test_valid_svg(self):
        game = _laser_game()
        image = game.draw()
        self.assertIsInstance(image, BoardImage)
        root = ET.fromstring(image.svg)
        self.assertEqual(f"{SVG}svg", root.tag)
        self.assertEqual("700", root.get("width"))  # board and sidebar
        self.assertEqual(image.svg, image._repr_svg_())
        # muzzle flash and the glow of the head hit and the impacts use gradients
        self.assertGreater(len(root.findall(f".//{SVG}radialGradient")), 3)
        self.assertEqual(1, len(root.findall(f".//{SVG}polygon")))  # muzzle flash
        game.close()

    def test_size_and_shape(self):
        gc = BattleSnakeConfig(
            w=12,
            h=6,
            num_players=2,
            init_snake_pos={0: [[1, 1]], 1: [[8, 4]]},
            init_food_pos=[],
            min_food=0,
        )
        game = BattleSnakeGame(gc)
        root = ET.fromstring(game.draw(size=600, sidebar=False).svg)
        self.assertEqual("600", root.get("width"))
        self.assertEqual("300", root.get("height"))
        root = ET.fromstring(game.draw(size=600).svg)
        self.assertEqual("840", root.get("width"))
        self.assertEqual("300", root.get("height"))
        game.close()

    def test_sidebar(self):
        game = _laser_game()
        texts = [e.text for e in ET.fromstring(game.draw().svg).iter(f"{SVG}text")]
        for p in range(game.num_players):
            self.assertIn(f"Snake {p}", texts)
        for health in game.player_healths():
            self.assertIn(str(health), texts)
        image = game.draw(sidebar=False)
        self.assertFalse(list(ET.fromstring(image.svg).iter(f"{SVG}text")))
        game.close()

    def test_sidebar_names(self):
        game = _laser_game()
        names = ["<Alice>", "Bob", "Carol", "Dave"][: game.num_players]
        texts = [
            e.text for e in ET.fromstring(game.draw(names=names).svg).iter(f"{SVG}text")
        ]
        for name in names:
            self.assertIn(name, texts)
        with self.assertRaises(ValueError):
            game.draw(names=["Alice"])
        game.close()

    def test_sidebar_player_view(self):
        # health and length of the other snakes are unknown in the view of a player
        game = _laser_game(view_radius=3)
        texts = [
            e.text for e in ET.fromstring(game.draw(player=0).svg).iter(f"{SVG}text")
        ]
        # unknown length of the other snakes and the unknown health of the living ones, drawn twice with its shadow.
        # Eliminated snakes have no health.
        others = game.num_players - 1
        living_others = len([p for p in game.players_alive() if p != 0])
        self.assertEqual(others + 2 * living_others, texts.count("?"))
        self.assertIn(str(game.player_healths()[0]), texts)
        game.close()

    def test_sidebar_taller_than_board(self):
        gc = BattleSnakeConfig(
            w=8,
            h=2,
            num_players=4,
            init_food_pos=[],
            min_food=0,
            init_snake_pos={0: [[0, 0]], 1: [[2, 1]], 2: [[4, 0]], 3: [[6, 1]]},
        )
        game = BattleSnakeGame(gc)
        root = ET.fromstring(game.draw(size=400).svg)
        self.assertGreater(float(root.get("height", "0")), 100)
        game.close()

    def test_unique_ids(self):
        # several images on one page must not share the ids of their gradients
        game = _laser_game()
        ids_1 = {
            e.get("id") for e in ET.fromstring(game.draw().svg).iter() if e.get("id")
        }
        ids_2 = {
            e.get("id") for e in ET.fromstring(game.draw().svg).iter() if e.get("id")
        }
        self.assertTrue(ids_1)
        self.assertFalse(ids_1 & ids_2)
        game.close()

    def test_player_view_hides_shooter(self):
        game = _laser_game(view_radius=3)
        full = game.draw()
        own_view = game.draw(player=0)
        other_view = game.draw(player=2)
        # the origin of the laser is not visible for snake 2, so there is no muzzle flash
        self.assertEqual(
            1, len(ET.fromstring(own_view.svg).findall(f".//{SVG}polygon"))
        )
        self.assertEqual(
            0, len(ET.fromstring(other_view.svg).findall(f".//{SVG}polygon"))
        )
        self.assertNotEqual(full.svg, own_view.svg)
        game.close()

    def test_wrapped(self):
        game = _laser_game(wrapped=True)
        ET.fromstring(game.draw().svg)
        game.close()

    def test_save(self):
        game = _laser_game()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "board.svg")
            draw_game(game).save(path)
            with open(path) as f:
                ET.fromstring(f.read())
        game.close()

    def test_closed_game(self):
        game = _laser_game()
        game.close()
        with self.assertRaises(ValueError):
            game.draw()


class TestWrappedDrawing(unittest.TestCase):
    def _fill_coordinates(
        self, svg: str, color: str
    ) -> tuple[list[float], list[float]]:
        import re

        root = ET.fromstring(svg)
        xs, ys = [], []
        for element in root.iter(f"{SVG}path"):
            if element.get("fill") == color:
                for x, y in re.findall(r"[ML]([\d.]+),([\d.]+)", element.get("d", "")):
                    xs.append(float(x))
                    ys.append(float(y))
        return xs, ys

    def test_body_goes_through_the_wall(self):
        # regression: the parts on both sides of the wall were drawn as separate pieces, which did not reach the edge
        config = BattleSnakeConfig(
            w=11,
            h=11,
            num_players=2,
            wrapped=True,
            init_food_pos=[],
            min_food=0,
            init_snake_pos={
                0: [[1, 5], [0, 5], [10, 5], [9, 5]],
                1: [[3, 0], [3, 10], [4, 10], [4, 9]],
            },
            init_snake_len=[4, 4],
        )
        config.ec.include_board = False
        game = BattleSnakeGame(config)
        svg = game.draw(size=330, sidebar=False).svg
        game.close()
        # snake 0 goes through the left and right wall, snake 1 through the bottom and top wall
        xs, _ = self._fill_coordinates(svg, "rgb(46,204,113)")
        self.assertEqual((0, 330), (min(xs), max(xs)))
        _, ys = self._fill_coordinates(svg, "rgb(52,152,219)")
        self.assertEqual((0, 330), (min(ys), max(ys)))
