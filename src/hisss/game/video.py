"""Records the boards of a game turn by turn and turns them into a video.

A video is shown as an interactive player in a Jupyter notebook and can be saved as an HTML file, a GIF or an MP4.
"""

import base64
import functools
import importlib
import io
import json
import uuid
import zlib
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from hisss.game.drawing import BoardImage, draw_game

if TYPE_CHECKING:
    from hisss.game.battlesnake import BattleSnakeGame

# the codec and the quality settings of ffmpeg for every video format
_VIDEO_CODECS = {
    ".mp4": ("libx264", ["-crf", "20"]),
    ".webm": ("libvpx-vp9", ["-crf", "32", "-b:v", "0"]),
}


class GameVideo:
    """A video of a game, recorded turn by turn.

    Call :meth:`add_frame` after every step of the game to record the board. A Jupyter notebook shows the video as an
    interactive player with buttons to play, pause and step through the turns. :meth:`save` writes the video to an HTML
    file, a GIF or an MP4.

    Example:
        >>> game = hisss.BattleSnakeGame(hisss.duel_config())
        >>> video = hisss.GameVideo()
        >>> video.add_frame(game)
        >>> while not game.is_terminal():
        ...     game.step(tuple(random.choice(game.available_actions(p)) for p in game.players_at_turn()))
        ...     video.add_frame(game)
        >>> video.save("game.mp4")

    Args:
        size: Width of the board in pixels. The sidebar adds ``0.4 * size`` pixels.
        fps: Number of frames per second.
        player: Index of the player whose view is shown in the restricted mode, or None to show the whole board.
        sidebar: Whether to draw the sidebar with the name, length and health of the snakes.
        names: Names of the snakes in the sidebar. Defaults to ``Snake 0``, ``Snake 1``, ...
    """

    def __init__(
        self,
        size: int = 500,
        fps: float = 5.0,
        player: int | None = None,
        sidebar: bool = True,
        names: Sequence[str] | None = None,
    ):
        self.fps = fps
        self._draw = functools.partial(
            draw_game, player=player, size=size, sidebar=sidebar, names=names
        )
        #: The frames as SVG documents.
        self.frames: list[str] = []
        #: The turn of each frame.
        self.turns: list[int] = []

    def __len__(self) -> int:
        return len(self.frames)

    def add_frame(self, game: "BattleSnakeGame"):
        """Draw the current board of a game and append it as a new frame.

        Args:
            game: The game to draw.
        """
        self.frames.append(self._draw(game).svg)
        self.turns.append(game.turns_played)

    def frame(self, index: int) -> BoardImage:
        """Return a single frame as an image.

        Args:
            index: Index of the frame.

        Returns:
            The image of the frame.
        """
        return BoardImage(self.frames[index])

    @property
    def _frame_duration_ms(self) -> int:
        return max(1, round(1000 / self.fps))

    def to_html(self) -> str:
        """Return an HTML player for the video. The player needs no files and no internet connection.

        Returns:
            HTML code with the frames and a small script to play them.
        """
        if not self.frames:
            return "<p>The video has no frames.</p>"
        player_id = f"hisss-video-{uuid.uuid4().hex[:8]}"
        # Consecutive frames are almost identical, so the compressed frames are much smaller. The browser decompresses
        # them, the first frame is also stored uncompressed for viewers without JavaScript.
        frames = base64.b64encode(
            zlib.compress(json.dumps(self.frames).encode(), 9)
        ).decode()
        button = (
            "background:#32323e;color:#eee;border:none;border-radius:4px;padding:4px 10px;cursor:pointer;"
            "font-size:14px;line-height:1.2;margin:0"
        )
        return f"""<div id="{player_id}" style="display:inline-block;max-width:100%">
<style>#{player_id} .hisss-frame svg {{max-width:100%;height:auto;display:block}}</style>
<div class="hisss-frame" style="line-height:0">{self.frames[0]}</div>
<div style="display:flex;align-items:center;gap:6px;padding:6px;background:#1e1e24;color:#eee;font-family:sans-serif;font-size:14px">
<button class="hisss-prev" style="{button}" title="Previous turn">&#9664;</button>
<button class="hisss-play" style="{button}" title="Play / pause">&#9654;</button>
<button class="hisss-next" style="{button}" title="Next turn">&#9654;&#124;</button>
<input class="hisss-slider" type="range" min="0" max="{len(self.frames) - 1}" value="0" style="flex:1">
<span class="hisss-turn" style="min-width:5.5em;text-align:right">turn {self.turns[0]}</span>
</div>
<script>
(function() {{
    const root = document.getElementById("{player_id}");
    const turns = {json.dumps(self.turns)};
    let frames = null;
    const view = root.querySelector(".hisss-frame");
    const slider = root.querySelector(".hisss-slider");
    const label = root.querySelector(".hisss-turn");
    const play = root.querySelector(".hisss-play");
    let index = 0;
    let timer = null;
    if (typeof DecompressionStream === "undefined") {{
        label.textContent = "needs a newer browser";
    }} else {{
        const bytes = Uint8Array.from(atob("{frames}"), function(c) {{ return c.charCodeAt(0); }});
        const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate"));
        new Response(stream).text().then(function(text) {{ frames = JSON.parse(text); }});
    }}
    function show(i) {{
        if (frames === null) return;
        index = Math.max(0, Math.min(frames.length - 1, i));
        view.innerHTML = frames[index];
        slider.value = index;
        label.textContent = "turn " + turns[index];
    }}
    function stop() {{
        clearInterval(timer);
        timer = null;
        play.innerHTML = "&#9654;";
    }}
    play.onclick = function() {{
        if (frames === null) return;
        if (timer !== null) {{ stop(); return; }}
        if (index === frames.length - 1) show(0);
        play.innerHTML = "&#10074;&#10074;";
        timer = setInterval(function() {{
            if (index >= frames.length - 1) {{ stop(); return; }}
            show(index + 1);
        }}, {self._frame_duration_ms});
    }};
    root.querySelector(".hisss-prev").onclick = function() {{ stop(); show(index - 1); }};
    root.querySelector(".hisss-next").onclick = function() {{ stop(); show(index + 1); }};
    slider.oninput = function() {{ stop(); show(parseInt(slider.value)); }};
}})();
</script>
</div>"""

    def _repr_html_(self) -> str:
        return self.to_html()

    def save(self, path: str, end_pause: float = 1.0):
        """Save the video. The ending of the path selects the format.

        ``.html`` saves the interactive player and needs no other packages. ``.gif``, ``.mp4`` and ``.webm`` need the
        optional dependencies of hisss for videos, which ``pip install hisss[video]`` installs.

        Args:
            path: Path of the file, ending with ``.html``, ``.gif``, ``.mp4`` or ``.webm``.
            end_pause: Number of seconds that a GIF or a video shows the last frame before it ends or starts again.

        Raises:
            ValueError: If the video has no frames or the ending of the path is unknown.
            ImportError: If the optional dependencies for videos are missing.
        """
        if not self.frames:
            raise ValueError("The video has no frames")
        suffix = Path(path).suffix.lower()
        if suffix == ".html":
            Path(path).write_text(
                f"<!DOCTYPE html>\n<html><body style='background:#111'>{self.to_html()}</body></html>\n"
            )
            return
        if suffix != ".gif" and suffix not in _VIDEO_CODECS:
            raise ValueError(
                f"Unknown video format: {suffix}. Use .html, .gif, .mp4 or .webm"
            )
        images = self._rasterize()
        images += [images[-1]] * max(0, round(end_pause * self.fps))
        if suffix == ".gif":
            images[0].save(
                path,
                save_all=True,
                append_images=images[1:],
                duration=self._frame_duration_ms,
                loop=0,
            )
            return
        codec, quality = _VIDEO_CODECS[suffix]
        writer = _optional_import("imageio_ffmpeg").write_frames(
            path,
            images[0].size,
            fps=self.fps,
            codec=codec,
            quality=None,
            pix_fmt_out="yuv420p",
            macro_block_size=1,
            # the usual video codecs need an even width and height
            output_params=quality
            + ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2:color=0x1e1e24"],
            ffmpeg_log_level="error",
        )
        writer.send(None)
        for image in images:
            writer.send(image.tobytes())
        writer.close()

    def _rasterize(self) -> list:
        cairosvg = _optional_import("cairosvg")
        image_module = _optional_import("PIL.Image")
        return [
            image_module.open(
                io.BytesIO(cairosvg.svg2png(bytestring=svg.encode()))
            ).convert("RGB")
            for svg in self.frames
        ]


def _optional_import(name: str) -> Any:
    """Import one of the optional dependencies for videos."""
    try:
        return importlib.import_module(name)
    except (ImportError, OSError) as error:
        # cairosvg raises an OSError if the cairo library of the system is missing
        raise ImportError(
            "Saving a GIF or a video needs the optional dependencies for videos: pip install hisss[video]"
        ) from error
