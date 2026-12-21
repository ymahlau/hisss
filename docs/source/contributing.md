# Contributing

Contributions to hisss are welcome. This page explains how to set up the repository, how the code is organized and
how to check a change.

## Setup

Clone the repository and install it in editable mode with the dependencies for development. The installation
compiles the C++ code, so you need a C++ compiler such as `g++`.

```bash
git clone https://github.com/ymahlau/hisss
cd hisss
uv sync --extra dev    # or: pip install -e ".[dev]"
```

After a change of the C++ code, the library has to be compiled again. `uv run --reinstall-package hisss ...` or
`pip install -e .` does this.

## Structure of the code

The code has three layers:

1. The C++ simulation in `src/hisss/cpp/` holds the rules of the game (`battlesnake.cpp`), the observations and
   other helper functions (`battlesnake_helper.cpp`) and a solver for Nash equilibria (`nash.cpp`). The file
   `link.cpp` defines the C functions that Python calls.
2. `src/hisss/cpp/lib.py` loads the compiled library with `ctypes` and declares the types of the C functions.
3. The Python package in `src/hisss/game/` wraps the C++ game in the class `BattleSnakeGame` and adds the
   configuration, the rewards, the export to JSON, the drawing of boards and the videos.

## Checks

Run the tests and the hooks of pre-commit before every commit. Both must pass.

```bash
uv run pytest
uv run pre-commit run --all-files
```

The hooks run ruff (lint and format), ty (type checks) and zizmor (checks of the GitHub workflows).

## Documentation

The documentation uses Sphinx. Build it with:

```bash
uv run sphinx-build -W --keep-going docs/source docs/build
```

The tutorials are Jupyter notebooks in `docs/source`. The build does not execute them, so they are stored with their
outputs. After you change a tutorial, run all of its cells in Jupyter and save the notebook with the outputs. Use
`hisss.set_seed` and `random.seed` at the start of a game, so that the outputs stay the same when the notebook runs
again.
