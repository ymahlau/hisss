import os
import random
import tempfile
import unittest

from hisss import BattleSnakeConfig, BattleSnakeGame, GameVideo

try:
    import cairosvg  # noqa: F401
    import imageio_ffmpeg
    from PIL import Image

    HAS_VIDEO_DEPENDENCIES = True
except (ImportError, OSError):
    HAS_VIDEO_DEPENDENCIES = False


def _record(num_turns: int = 6, **kwargs) -> GameVideo:
    gc = BattleSnakeConfig(
        w=7, h=7, num_players=2, all_actions_legal=False, laser=True, view_radius=2
    )
    game = BattleSnakeGame(gc)
    video = GameVideo(size=140, fps=10, **kwargs)
    video.add_frame(game)
    rng = random.Random(0)
    while not game.is_terminal() and game.turns_played < num_turns:
        game.step(
            tuple(rng.choice(game.available_actions(p)) for p in game.players_at_turn())
        )
        video.add_frame(game)
    game.close()
    return video


class TestVideo(unittest.TestCase):
    def test_frames(self):
        video = _record()
        self.assertGreater(len(video), 1)
        self.assertEqual(list(range(len(video))), video.turns)
        self.assertTrue(video.frame(0).svg.startswith("<svg"))

    def test_player_view(self):
        video = _record(player=0)
        self.assertNotEqual(video.frames[0], _record().frames[0])

    def test_html(self):
        video = _record()
        player = video._repr_html_()
        self.assertIn("<script>", player)
        self.assertEqual(
            1, player.count("</script>")
        )  # the frames must not end the script early
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "game.html")
            video.save(path)
            with open(path) as f:
                self.assertIn("<!DOCTYPE html>", f.read())

    def test_html_frames_are_compressed(self):
        import base64
        import json
        import re
        import zlib

        video = _record()
        player = video.to_html()
        # the first frame is shown without JavaScript, all frames are stored compressed
        self.assertIn(video.frames[0], player)
        encoded = re.search(r'atob\("([A-Za-z0-9+/=]+)"\)', player)
        assert encoded is not None
        self.assertEqual(
            video.frames,
            json.loads(zlib.decompress(base64.b64decode(encoded.group(1)))),
        )
        self.assertLess(len(player), sum(len(frame) for frame in video.frames))

    def test_errors(self):
        with self.assertRaises(ValueError):
            GameVideo().save("empty.html")
        with self.assertRaises(ValueError):
            _record().save("game.avi")
        self.assertIn("no frames", GameVideo().to_html())

    @unittest.skipUnless(
        HAS_VIDEO_DEPENDENCIES, "optional dependencies for videos are missing"
    )
    def test_gif(self):
        video = _record()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "game.gif")
            video.save(path, end_pause=0)
            with Image.open(path) as image:
                self.assertEqual((196, 140), image.size)
                self.assertGreater(getattr(image, "n_frames", 1), 1)

    @unittest.skipUnless(
        HAS_VIDEO_DEPENDENCIES, "optional dependencies for videos are missing"
    )
    def test_mp4(self):
        video = _record()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "game.mp4")
            video.save(path, end_pause=0.5)
            reader = imageio_ffmpeg.read_frames(path)
            meta = next(reader)
            self.assertEqual((196, 140), tuple(meta["size"]))
            self.assertEqual(len(video) + 5, sum(1 for _ in reader))
