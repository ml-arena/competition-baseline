"""Windlords: the rules and the physics. The referee runs this file; use it to practise.

Two crews of five balloons, three zones, 72 hours of real wind. A balloon has no engine: you choose
its height, and each height has its own wind. A zone belongs to the last crew that had more
balloons in it than the other, and pays its owner one point an hour. The zones move every 24 hours.
A match is two legs in the same wind: the crews swap launch sites. Most points wins.

    game = Game(forecast, seed, cycle="2026-12-22T12")
    while not game.over:
        game.step([agent.act(game.state(player)) for player, agent in enumerate(agents)])

Units: x degrees east and y degrees north of the window's south-west corner, wind in m/s,
level 0 (20 hPa, the highest, 26 km) to 5 (150 hPa, the lowest, 14 km).
Wind arrays: [lead, level, y, x, (east, north)], a lead every 6 hours, a point every 2 degrees.
"""
import functools
import pathlib
import reprlib

import numpy as np

LEVELS_HPA = [20, 30, 50, 70, 100, 150]
WIDTH, HEIGHT = 40.0, 24.0
GRID = 2.0                      # degrees between two points of a wind array
LEAD_HOURS = 6
HOURS, STEP_HOURS = 72, 0.5
STEPS = 144                     # decisions in a leg
DAY = 48                        # steps before the zones move
BALLOONS, ZONES, RADIUS = 5, 3, 2.5
START_LEVEL = 3
DEGREES = 3.6 / 111 * STEP_HOURS       # degrees flown in a step at 1 m/s
ARENAS = 45                     # the window is one of the 45 best of 180, a quarter

ROWS, COLUMNS = int(HEIGHT / GRID) + 1, int(WIDTH / GRID) + 1


# -- the wind -------------------------------------------------------------------

def wind_at(winds, hour, level, x, y):
    """The wind (..., 2) at arrays of levels and places, at one hour."""
    lead = min(int(hour // LEAD_HOURS), len(winds) - 2)
    part = hour / LEAD_HOURS - lead
    level, x, y = np.asarray(level), np.asarray(x) / GRID, np.asarray(y) / GRID
    i, j = np.minimum(y.astype(int), ROWS - 2), np.minimum(x.astype(int), COLUMNS - 2)
    a, b = (y - i)[..., None], (x - j)[..., None]
    total = 0.0
    for field, share in ((winds[lead], 1 - part), (winds[lead + 1], part)):
        south = field[level, i, j] * (1 - b) + field[level, i, j + 1] * b
        north = field[level, i + 1, j] * (1 - b) + field[level, i + 1, j + 1] * b
        total = total + share * (south * (1 - a) + north * a)
    return total


def fly(winds, hour, level, x, y):
    """Where balloons are one step later. The window's edge stops them."""
    wind = wind_at(winds, hour, level, x, y)
    return np.clip(x + wind[..., 0] * DEGREES, 0, WIDTH), np.clip(y + wind[..., 1] * DEGREES, 0, HEIGHT)


@functools.cache
def _errors():
    with np.load(pathlib.Path(__file__).with_name("errors.npz")) as file:
        parts = file["parts"] * file["scale"]
    return parts[0] + 1j * parts[1]


def links():
    """How much of the archive's covariance is kept between two leads, and between two latitudes. 17
    cycles cannot tell a real link between far places from chance, and kept whole the chance links let
    an agent work out most of the error from the little wind it feels. So links fade over 18 hours
    and 6 degrees (as inferable as real errors left out), and unrelated heights get none."""
    hours, degrees = np.arange(12) * LEAD_HOURS, np.arange(ROWS) * GRID
    leads, rows = (np.exp(-0.5 * ((at[:, None] - at) / size) ** 2) for at, size in ((hours, 18.0), (degrees, 6.0)))
    return leads, rows


def draw_error(rng):
    """A new forecast error around the globe, (13, 6, 13, 180, 2): a Gaussian field with the
    covariance of the real ones, near by. No past error is in it, so none can be looked up."""
    spectra = _errors()                                             # case, lead, level, y, component, wavenumber
    cases, *place, _, waves = spectra.shape
    noise = rng.normal(size=(2, cases, *place, waves))
    weights = (noise[0] + 1j * noise[1]) / np.sqrt(2 * cases)
    weights[..., [0, -1]] = noise[0][..., [0, -1]] / np.sqrt(cases)     # these two are real in a real field
    leads, rows = map(np.linalg.cholesky, links())
    weights = np.einsum("lm,yz,nmhzk->nlhyk", leads, rows, weights, optimize=True)
    error = np.fft.irfft(np.einsum("nlhyck,nlhyk->lhyck", spectra, weights), n=180, axis=-1)
    return np.concatenate([np.zeros_like(error[:1]), error]).swapaxes(-1, -2)       # the present is known


# -- the world ------------------------------------------------------------------

def arenas(band):
    """The windows (index of their west side) where heights steer best, best first. A place can be
    held when the winds of its six heights do not all blow to one side."""
    angle = np.sort(np.arctan2(band[[0, 4, 8, 12], ..., 1], band[[0, 4, 8, 12], ..., 0]), axis=1)
    gap = np.diff(np.concatenate([angle, angle[:, :1] + 2 * np.pi], 1), axis=1).max(1)
    held = (gap < np.pi).mean((0, 1))                               # share of each longitude
    share = [held[(west + np.arange(COLUMNS)) % 180].mean() for west in range(180)]
    return np.argsort(share)[::-1][:ARENAS]


def draw_zones(rng):
    """[day][zone] -> (x, y). Two zones of a day never overlap."""
    days = []
    for _ in range(STEPS // DAY):
        zones = []
        while len(zones) < ZONES:
            place = rng.uniform([5, 4.5], [WIDTH - 5, HEIGHT - 4.5])
            if all(np.hypot(*(place - other)) > 6 for other in zones):
                zones.append(place)
        days.append(np.round(zones, 3))
    return np.array(days)


class World:
    """One match's sky. `forecast` is the published one, (13, 6, 21, 180, 2) from 20S to 20N."""

    def __init__(self, forecast, seed):
        if forecast.shape != (13, 6, 21, 180, 2) or not np.isfinite(forecast).all():
            raise ValueError(f"not a full forecast: {forecast.shape}")
        rng = np.random.default_rng(seed)                           # what the agents see
        secret = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
        band = forecast[:, :, 4:17]                                 # 12S to 12N
        west = int(rng.choice(arenas(band)))
        columns = (west + np.arange(COLUMNS)) % 180
        self.lon0, self.lat0 = west * 2.0, -12.0
        self.forecast = band[:, :, :, columns].astype(np.float32)
        self.wind = np.round(self.forecast + draw_error(secret)[:, :, :, columns], 2).astype(np.float32)
        self.zones = draw_zones(rng)
        self.sites = np.round(rng.uniform([4, 4], [WIDTH - 4, HEIGHT - 4], (2, BALLOONS, 2)), 3)


# -- the match ------------------------------------------------------------------

class _Shown(reprlib.Repr):
    """An answer in a few words, for an error message."""

    def repr_ndarray(self, array, _):
        return f"an array of shape {array.shape} and kind {array.dtype.kind!r}"        # printed whole, a small one can take minutes


def _is_move(m):
    number = m.dtype.kind in "iuf" if isinstance(m, np.generic) else isinstance(m, (int, float)) and not isinstance(m, bool)
    return number and m in (-1, 0, 1)


def read_moves(answer):
    """An agent's answer: five whole numbers, -1 (climb), 0 (hold) or +1 (sink), as a list, a tuple or
    an array. Anything else is a ValueError."""
    if isinstance(answer, np.ndarray):
        fits = answer.shape == (BALLOONS,) and answer.dtype.kind in "iufO"       # first: reading an item of another kind can crash numpy
    else:
        fits = isinstance(answer, (list, tuple)) and len(answer) == BALLOONS
    if not fits or not all(map(_is_move, answer)):
        raise ValueError(f"expected {BALLOONS} moves in -1, 0, 1, got {_Shown().repr(answer)[:100]}")
    return [int(m) for m in answer]


class Game:
    """A match between player 0 and player 1. The seed gives the window, the zones, the launch sites and the
    error, so a real match needs a long secret one, `secrets.randbits(128)`: a short one is found by trying them all."""

    def __init__(self, forecast, seed, cycle="1970-01-01T00", names=("0", "1")):
        self.world, self.cycle, self.names = World(forecast, seed), cycle, names
        self.legs = []
        self.over = False
        self._start_leg()

    def _start_leg(self):
        self.leg = len(self.legs)
        self.step_index = 0
        self.crew_of = [0, 1] if self.leg == 0 else [1, 0]          # launch site -> player
        self.xy = self.world.sites[self.crew_of].copy()             # player, balloon, (x, y): the swap is its own inverse
        self.level = np.full((2, BALLOONS), START_LEVEL)
        self.holder = np.full(ZONES, -1)                            # player, or -1
        self.points = [0.0, 0.0]
        self.legs.append(dict(leg=self.leg, crew_of=self.crew_of, wind=self.world.wind.astype(float).round(2).tolist(),
                              zones=[[dict(x=float(x), y=float(y)) for x, y in day] for day in self.world.zones], steps=[]))
        self._note([])

    @property
    def scores(self):
        done = [leg["steps"][-1]["points"] for leg in self.legs]
        return [sum(points[p] for points in done) for p in (0, 1)]

    @property
    def winner(self):
        a, b = self.scores
        return None if not self.over or a == b else int(b > a)

    def start(self):
        """What an agent gets once, at the start of a leg."""
        return dict(leg=self.leg, cycle=self.cycle, lon0=self.world.lon0, lat0=self.world.lat0,
                    zones=self.world.zones.tolist(), forecast=self.world.forecast.copy())

    def state(self, player):
        """What an agent gets at each decision."""
        hour = self.step_index * STEP_HOURS
        felt = wind_at(self.world.wind, hour, self.level[player], *self.xy[player].T).round(2)
        mine, rival = ([dict(x=float(x), y=float(y), level=int(level)) for (x, y), level in zip(self.xy[p], self.level[p])]
                       for p in (player, 1 - player))
        for balloon, (u, v) in zip(mine, felt):
            balloon["wind"] = [float(u), float(v)]
        owner = {-1: None, player: "me", 1 - player: "rival"}
        return dict(leg=self.leg, step=self.step_index, hour=hour, me=mine, rival=rival,
                    zones=[dict(x=float(x), y=float(y), owner=owner[int(h)])
                           for (x, y), h in zip(self.world.zones[self.step_index // DAY], self.holder)],
                    points=[self.points[player], self.points[1 - player]])

    def step(self, moves):
        """Plays half an hour. `moves`: [player 0's five, player 1's five], from read_moves."""
        if self.over:
            raise RuntimeError("the match is over")
        zones = self.world.zones[self.step_index // DAY]
        self.level = np.clip(self.level + np.array(moves), 0, len(LEVELS_HPA) - 1)
        x, y = fly(self.world.wind, self.step_index * STEP_HOURS, self.level, self.xy[..., 0], self.xy[..., 1])
        self.xy = np.stack([x, y], -1).round(3)
        inside = np.hypot(*np.moveaxis(self.xy[:, :, None] - zones, -1, 0)) < RADIUS
        count = inside.sum(1)
        before = self.holder
        self.holder = np.where(count[0] > count[1], 0, np.where(count[1] > count[0], 1, before))
        self.points = [self.points[p] + STEP_HOURS * int((self.holder == p).sum()) for p in (0, 1)]
        events = [dict(type="capture", zone=int(z), player=int(self.holder[z])) for z in np.flatnonzero(self.holder != before)]
        self.step_index += 1
        if self.step_index % DAY == 0 and self.step_index < STEPS:
            self.holder = np.full(ZONES, -1)                        # the new zones belong to nobody
        self._note(events)
        if self.step_index == STEPS:
            if len(self.legs) == 2:
                self.over = True
            else:
                self._start_leg()

    def _note(self, events):
        crews = [[dict(x=float(x), y=float(y), level=int(level)) for (x, y), level in zip(self.xy[p], self.level[p])]
                 for p in self.crew_of]
        self.legs[-1]["steps"].append(dict(
            hour=self.step_index * STEP_HOURS, balloons=crews, holder=[None if h < 0 else int(h) for h in self.holder],
            points=list(self.points), events=events))

    @property
    def record(self):
        """The match as JSON, for the replay. `balloons` and `crew_of` go by launch site, `points` by player."""
        date, hour = self.cycle.split("T")
        return dict(version=1, date=date, cycle=hour, lon0=self.world.lon0, lat0=self.world.lat0, width=WIDTH, height=HEIGHT,
                    levels_hpa=LEVELS_HPA, players=[dict(id=p, name=name) for p, name in enumerate(self.names)],
                    legs=self.legs, scores=self.scores, winner=self.winner)
