"""Icarus in C: the same matches as icarus.py to the last bit, much faster. Needs numpy and a C compiler (gcc or cc).

The machine that runs the agents on ML-Arena has no compiler. To look ahead inside an agent, run `python icarus_c.py` on Linux x86-64
(Colab is): it writes libicarus.so. Submit it next to agent.py, with icarus.py and this file, which then uses it as it is.

Match(seed)    the Match of icarus.py: same methods, same state, same scores.
Batch(seeds)   many matches at once, for learning and for planning:

    batch = Batch(range(1000))                       # match n is Match(seed=n)
    while not batch.over:
        batch.step(efforts)                          # an array [1000, 24]
        batch.height, batch.light, ...               # arrays [1000, 24], see Batch
    print(batch.scores())

    batch = Batch.after(state, 1000)                 # a planner: 1000 copies of the match its agent sees, to try 1000 futures
"""
import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

import icarus
from icarus import ASCENTS, FLYERS, LIT, TICKS, WORTH

READY = Path(__file__).with_name("libicarus.so")
FLAGS = ["-O3", "-ffp-contract=off", "-fPIC", "-shared"]
CONSTANTS = ["FLYERS", "FLARES", "LIT", "LIFT", "SINK", "DIVE", "GRIP", "GAIN", "COST", "FULL", "BURN", "FALL"]


def _library():
    """libicarus.so when it is next to this file; else icarus.c compiled with the constants of icarus.py, kept in __pycache__ (or in a new
    temporary folder when that one is read-only)."""
    if READY.exists() and __name__ != "__main__":
        return READY
    source = Path(__file__).with_name("icarus.c")
    flags = FLAGS + [f"-D{name}={getattr(icarus, name)!r}" for name in CONSTANTS]
    key = hashlib.sha256(source.read_bytes() + repr((flags, platform.platform())).encode()).hexdigest()[:16]
    folder = source.parent / "__pycache__"
    if not (folder / f"icarus_{key}.so").exists():
        try:
            folder.mkdir(exist_ok=True)
            fresh = tempfile.mkdtemp(dir=folder)
        except OSError:
            folder = Path(tempfile.mkdtemp())
            fresh = folder
        built = Path(fresh) / "built.so"
        for compiler in ("gcc", "cc"):
            try:
                subprocess.run([compiler, *flags, str(source), "-o", str(built), "-lm"], check=True)
                break
            except FileNotFoundError:
                if compiler == "cc":
                    raise
        os.replace(built, folder / f"icarus_{key}.so")          # in one move: several processes may compile at the same time
        if fresh != folder:
            os.rmdir(fresh)
    return folder / f"icarus_{key}.so"


def _array(kind):
    return np.ctypeslib.ndpointer(kind, flags="C_CONTIGUOUS")


_step = ctypes.CDLL(str(_library())).step
_step.restype = None
_step.argtypes = [ctypes.c_int, *[_array(np.float64)] * 3, _array(np.int32), _array(np.float64), *[_array(np.int32)] * 3,
                  ctypes.c_int, *[_array(np.float64)] * 2]


class Match(icarus.Match):
    """The rules' own Match; only the arithmetic of a tick is done in C."""

    def step(self, efforts):
        height, speed, breath, light = (np.array(x, np.float64) for x in (self.height, self.speed, self.breath, self.light))
        falling, burns, tick, flares = (np.array(x, np.int32) for x in (self.falling, self.burns, [self.tick], self.flares))
        asked, paid = np.array(efforts, np.float64), np.empty(FLYERS)
        assert asked.shape == (FLYERS,)
        _step(1, height, speed, breath, falling, light, burns, tick, flares, WORTH[self.ascent], asked, paid)
        self.height, self.speed, self.breath, self.light = height.tolist(), speed.tolist(), breath.tolist(), light.tolist()
        self.falling, self.burns, self.tick = falling.tolist(), burns.tolist(), int(tick[0])
        self.story[-1]["ticks"].append((list(self.height), paid.tolist(), list(self.falling), list(self.light)))
        if self.tick == TICKS and self.ascent < ASCENTS - 1:
            self._take_off()


def starts(seed):
    """The four starts of Match(seed), drawn by icarus.py itself: heights [ASCENTS, FLYERS] and flares [ASCENTS, FLARES, 2]."""
    match, heights = icarus.Match(seed), []
    heights.append(match.height)
    while match.ascent < ASCENTS - 1:
        match._take_off()
        heights.append(match.height)
    return np.array(heights), np.array([ascent["flares"] for ascent in match.story], np.int32)


class Batch:
    """Many matches, all at the same tick. Read or change its arrays between two steps:

    height, speed, breath, light   float64 [matches, 24]
    falling, burns                 int32   [matches, 24]
    paid                           float64 [matches, 24]: the efforts of the last tick as flown, after breath and falls
    ticks                          int32   [matches], in the ascent
    flares                         int32   [matches, 8, 2]: tick, how many burn, in this ascent
    ascent                         the same for all
    """

    def __init__(self, seeds):
        self.reset(seeds=seeds)

    def reset(self, seeds=None, drawn=None):
        """New matches, from their seeds or from starts already drawn: (heights [matches, 4, 24], flares [matches, 4, 8, 2])."""
        if drawn is None:
            drawn = [np.stack(part) for part in zip(*map(starts, seeds))]
        self.starts, self.matches = drawn, len(drawn[0])
        self.light, self.burns = np.zeros((self.matches, FLYERS)), np.zeros((self.matches, FLYERS), np.int32)
        self.paid = np.zeros((self.matches, FLYERS))
        self.ascent = -1
        self._take_off()

    def _take_off(self):
        self.ascent += 1
        self.height = np.array(self.starts[0][:, self.ascent], np.float64)
        self.flares = np.array(self.starts[1][:, self.ascent], np.int32)
        self.speed, self.breath = np.zeros_like(self.height), np.full_like(self.height, icarus.BREATH)
        self.falling, self.ticks = np.zeros_like(self.burns), np.zeros(self.matches, np.int32)

    @classmethod
    def after(cls, state, matches):
        """Copies of the match of a `state`, as an agent receives it. They stop at the end of this ascent: `over` is then true."""
        batch = cls.__new__(cls)
        batch.matches, batch.starts, batch.ascent = matches, None, state["ascent"]
        for name in ("height", "speed", "breath", "light"):
            setattr(batch, name, np.tile(np.array(state[name], np.float64), (matches, 1)))
        batch.falling, batch.burns = np.tile(np.array(state["falling"], np.int32), (matches, 1)), np.zeros((matches, FLYERS), np.int32)
        batch.ticks, batch.flares = np.full(matches, state["tick"], np.int32), np.tile(np.array(state["flares"], np.int32), (matches, 1, 1))
        batch.paid = np.zeros((matches, FLYERS))
        return batch

    @property
    def over(self):
        return self.ticks[0] == TICKS and (self.starts is None or self.ascent == ASCENTS - 1)

    def step(self, efforts):
        """One tick of every match. efforts [matches, 24]."""
        efforts = np.ascontiguousarray(efforts, np.float64)
        assert efforts.shape == (self.matches, FLYERS)
        _step(self.matches, self.height, self.speed, self.breath, self.falling, self.light, self.burns, self.ticks, self.flares,
              WORTH[self.ascent], efforts, self.paid)
        if self.ticks[0] == TICKS and not self.over:
            self._take_off()

    def scores(self):
        """[matches, 24]: as Match.scores."""
        most = LIT * (TICKS * sum(WORTH[:self.ascent]) + int(self.ticks[0]) * WORTH[self.ascent])
        return 100 * self.light / max(most, 1)


if __name__ == "__main__":
    shutil.copy(_library(), READY)
    print(f"{READY.name} written, for {platform.system()} {platform.machine()}")
