# Big Flappy Bird

Play Flappy Bird with lateral raises.

## Run it

Python 3.14 and [uv](https://docs.astral.sh/uv/getting-started/installation/).

```sh
git clone https://github.com/2bato/big-flappy-bird.git
cd big-flappy-bird
uv sync --locked
uv run flappy.py
```

Raise either arm to flap. Lower both arms between reps. **Space** works too, and **Esc** quits.

MediaPipe compares wrist and shoulder height. Pygame draws the game and the webcam preview. The pose model downloads on the first camera run, and all frame processing happens locally.

Use `--keyboard` to skip the webcam or `--camera 1` to pick a different one.

Sprites from [samuelcust/flappy-bird-assets](https://github.com/samuelcust/flappy-bird-assets).
