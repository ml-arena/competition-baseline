"""Last Penguin: the rules of the ice, exactly as played on ML-Arena. Only numpy is needed.

    storm = Storm(seed)                     one night: 16 penguins on a ring, the wind turns, the last one standing wins
    storm.state(seat)                       what the penguin of this seat sees (the table below)
    storm.step(actions)                     one decision of the 16 penguins, 0.5 s of play: 16 times [x, y]
    storm.places()                          1 to 16, seat by seat
    Storm.from_state(state)                 the storm of a state, to look ahead from it (you are seat 0)
    Match(seed)                             4 storms and their final order
    play(agents, seed)                      a whole match between 16 objects with an act(state) method

Metres, seconds, metres per second; heat goes from 0 (out) to 100. An action is a vector: its direction is where you walk, its
length how hard you try, from 0 (stand still) to 1 (a longer one is shortened to 1).

THE STATE  A dict of plain numbers and lists, the same shape from the first decision to the last:

    key      shape    what
    time     number   seconds since the start of this storm: 0.0 says that a new storm begins
    wind     2        [dx, dy], length 1: where the wind blows TO. Shelter is on that side of the others
    turns    2 x 3    the next two turns of the wind, the soonest first: [seconds from now, dx, dy], the new direction
    me       5        [x, y, vx, vy, heat]
    others   15 x 5   the same five numbers for each of the others. Heat 0: out, and lying at x, y

  - Positions, speeds and heats are rounded to 0.01. A speed is that of the last 0.1 s, the pushes of the others included.
  - The wind turns every 10 s and you know it 20 s ahead: `turns` holds every turn from now to 20 s from now, that one
    included. Nothing tells what follows.
  - Line k of `others` is the same penguin for the whole of a storm. The lines are shuffled anew for every storm and for every
    seat, and so are the places on the starting ring: nothing says who a penguin is, or who it was in the storm before.
  - A penguin that is out is not asked any more until the next storm.

LOOK AHEAD  `ahead = Storm.from_state(state)`, then `ahead.step(actions)` as often as you like, `ahead.copy()` to try several
futures. You are seat 0 and line k of `others` is seat k + 1; what the others will do is yours to guess. After the last turn you
know, the wind stays as it is, unless you give the turns that follow: `Storm.from_state(state, later=[[dx, dy], ...])`, one
every 10 s; `next_wind([dx, dy])` draws one as the storm does. penguins.c does the same thing, much faster.

THE FILM  With film=True a storm keeps what is needed to draw each 0.1 s of it. Seats are numbered 0 to 15, the same penguin
in the 4 storms of a match (`match.storms`):

    storm.film    list of arrays, float32, 16 x 5, one line per seat: x, y, heading, heat, exposure.
                  film[k] is the ice at k x 0.1 s; film[0] is the start and film[-1] the end of the storm.
                  heading: radians, 0 along x, counted towards y: where the penguin tries to walk. It jumps when a decision
                  changes it (every 5 images) and stays when the penguin stands still; at the start it looks at the centre.
                  exposure: 1 in the full wind, 0 in perfect shelter; 1 at the start, before the first gust.
                  A penguin that is out keeps the position and heading where it fell, with heat 0 and exposure 1.
    storm.winds   list of [dx, dy]: winds[k // 100] blows between film[k] and film[k + 1], 100 images a wind.
    storm.exits   list of (k, seat), the first to leave first: film[k] is the first image where its heat is 0.
                  Two exits on the same image are in the order of the places.
    storm.places()  the places at the end of the film.
"""
import math
import random

import numpy as np

PENGUINS, STORMS = 16, 4
DT, STEPS = 0.1, 5                          # a step of the physics; a decision holds for 5 of them, 0.5 s
RING, JITTER = 6.0, 0.1                     # the start: a ring of this radius, each place moved a little (standard deviation)
START, HOTTEST = 45.0, 100.0                # heat
LAST = 1000                                 # steps: at 100 s the storm ends, the warmest first

SPEED, SLOWEST = 1.2, 0.4                   # speed = SPEED x action x (SLOWEST + (1 - SLOWEST) x strength)
SLEEPY, WEAKEST = 40.0, 0.3                 # strength: 1 up to heat SLEEPY, then down in a straight line to WEAKEST at 100
PASSES, PUSH = 4, 0.32                      # contacts: 4 times per step, two penguins closer than 1 m are moved apart by this
                                            # part of the overlap, shared between them: the stronger moves less

TURN, TURN_MIN, TURN_MAX = 100, 80.0, 150.0     # the wind turns every 100 steps, by 80 to 150 degrees, left or right
FORECAST = 2                                # the turns that are public
SIDE, LENGTH, BEHIND = 3.5, 10.0, 0.15      # a body shelters this far to its side and downwind, from BEHIND on
SHELTER = 5.0                               # exposure = 1 / (1 + (bodies upwind / SHELTER)^4)

COLD, COLDER = 2.0, 0.01                    # heat lost per second in the full wind: COLD + COLDER x time
WARMTH, NEAR, MOST = 0.15, 1.35, 3          # heat got per second from each penguin nearer than NEAR, MOST of them at most
EFFORT = 0.3                                # heat lost per second by an action of length 1: EFFORT x length^2

_WINDS = LAST // TURN + 1 + FORECAST


def next_wind(wind, rng=random):
    """The direction [dx, dy] after the next turn of this one, drawn as a storm draws it."""
    turn = math.radians(rng.uniform(TURN_MIN, TURN_MAX)) * rng.choice((-1, 1))
    angle = math.atan2(wind[1], wind[0]) + turn
    return [math.cos(angle), math.sin(angle)]


def strength(heat):
    """1 up to heat 40, then less and less: 0.3 at heat 100. A warm penguin is slow and gives way."""
    return np.minimum(1.0, 1.0 - (1.0 - WEAKEST) * (heat - SLEEPY) / (HOTTEST - SLEEPY))


def exposure(x, y, standing, wind):
    """For each penguin, how much of the wind it takes (1: all of it) and how many others are near enough to warm it.
    x, y and standing (1.0 or 0.0) are arrays of the same length."""
    dx, dy = x - x[:, None], y - y[:, None]             # [j, i]: from penguin j to penguin i
    along = dx * wind[0] + dy * wind[1]                 # how far i is downwind of j, and to its side
    side = dx * wind[1] - dy * wind[0]
    across = np.maximum(0.0, 1.0 - side * side / (SIDE * SIDE))
    body = across * across * np.maximum(0.0, 1.0 - along / LENGTH) * (along > BEHIND) * standing[:, None]
    shelter = body.sum(0) / SHELTER
    shelter = shelter * shelter
    near = ((dx * dx + dy * dy < NEAR * NEAR) * standing[:, None]).sum(0) - standing
    return 1.0 / (1.0 + shelter * shelter), near


class Storm:
    """One night. x, y, vx, vy, heat are arrays by seat, standing is 1.0 or 0.0, steps counts the 0.1 s played.

    The same seed gives the same storm. `shift` moves every seat this many places round the ring and `mirror` plays the storm
    in a mirror (y becomes -y), wind and start alike: the same night again with other places, to compare two agents fairly."""

    def __init__(self, seed=None, shift=0, mirror=False, film=False):
        rng = random.Random(seed)
        angle = rng.uniform(0, 2 * math.pi)
        self.winds = [[math.cos(angle), math.sin(angle)]]
        while len(self.winds) < _WINDS:
            self.winds.append(next_wind(self.winds[-1], rng))
        ring = [angle + (k + 0.5) * 2 * math.pi / PENGUINS for k in range(PENGUINS)]
        ring = np.array([[RING * math.cos(a) + rng.gauss(0, JITTER), RING * math.sin(a) + rng.gauss(0, JITTER)] for a in ring])
        slots = rng.sample(range(PENGUINS), PENGUINS)               # the place of each seat on the ring
        self.order = []                                             # what each seat sees as others[0], others[1], ...
        for seat in range(PENGUINS):
            others = [other for other in range(PENGUINS) if other != seat]
            rng.shuffle(others)
            self.order.append(others)
        self._begin(ring[(np.array(slots) + shift) % PENGUINS], film)
        if mirror:
            self.winds = [[dx, -dy] for dx, dy in self.winds]
            self.y, self.heading = -self.y, -self.heading
        if film:
            self._picture()

    def _begin(self, places, film):
        self.steps = 0
        self.x, self.y = places[:, 0].copy(), places[:, 1].copy()
        self.vx, self.vy = np.zeros(PENGUINS), np.zeros(PENGUINS)
        self.heat, self.standing = np.full(PENGUINS, START), np.ones(PENGUINS)
        self.exposure, self.heading = np.ones(PENGUINS), np.arctan2(-self.y, -self.x)
        self.survival = np.zeros(PENGUINS)              # seconds; exits of the same step differ by their loss / 1000
        self.exits = []
        self.film = [] if film else None

    @property
    def time(self):
        return self.steps * DT

    @property
    def over(self):
        return self.steps >= LAST or self.standing.sum() <= 1

    def _wind(self, k):
        return self.winds[min(k, len(self.winds) - 1)]

    def step(self, actions):
        """0.5 s of play: `actions` is 16 x [x, y]; those of the penguins that are out are not read."""
        if self.over:
            raise RuntimeError("this storm is over")
        actions = np.array(actions, dtype=float)
        if actions.shape != (PENGUINS, 2):
            raise ValueError(f"expected {PENGUINS} actions [x, y], got an array of shape {actions.shape}")
        actions[self.standing == 0] = 0.0
        if not np.isfinite(actions).all():
            raise ValueError("an action is not finite")
        ax, ay = actions[:, 0], actions[:, 1]
        largest = np.maximum(1.0, np.maximum(abs(ax), abs(ay)))         # first, so that no square overflows
        ax, ay = ax / largest, ay / largest
        length = np.maximum(1.0, np.sqrt(ax * ax + ay * ay))
        ax, ay = ax / length, ay / length
        self.heading = np.where((ax != 0) | (ay != 0), np.arctan2(ay, ax), self.heading)
        for _ in range(STEPS):
            self._physics(ax, ay)
            if self.film is not None:
                self._picture()
            if self.over:
                break

    def _physics(self, ax, ay):
        standing = self.standing
        force = strength(self.heat)
        walk = SPEED * (SLOWEST + (1.0 - SLOWEST) * force) * DT * standing
        x, y = self.x + walk * ax, self.y + walk * ay
        push = PUSH * force[:, None] / (force[:, None] + force) * standing[:, None] * standing      # [j, i]: j pushes i
        for _ in range(PASSES):
            dx, dy = x - x[:, None], y - y[:, None]
            d = np.sqrt(dx * dx + dy * dy + 1e-6)
            k = np.maximum(0.0, 1.0 - d) * push / d
            x, y = x + (k * dx).sum(0), y + (k * dy).sum(0)
        bare, near = exposure(x, y, standing, self._wind(self.steps // TURN))
        loss = (COLD + COLDER * self.time) * bare - WARMTH * np.minimum(near, MOST) + EFFORT * (ax * ax + ay * ay)
        self.vx, self.vy = (x - self.x) / DT, (y - self.y) / DT
        self.x, self.y, self.steps = x, y, self.steps + 1
        self.exposure = np.where(standing, bare, 1.0)
        self.heat = np.where(standing, np.minimum(HOTTEST, self.heat - loss * DT), 0.0)
        out = np.flatnonzero((standing > 0) & (self.heat <= 0))
        if len(out):
            out = out[np.argsort(-loss[out], kind="stable")]            # who loses heat the fastest leaves first
            self.exits += [(self.steps, int(seat)) for seat in out]
            self.standing = standing.copy()
            self.standing[out] = self.heat[out] = self.vx[out] = self.vy[out] = 0.0
            self.exposure[out] = 1.0
            self.survival[out] = self.time - loss[out] / 1000
        self.survival = np.where(self.standing, self.time, self.survival)

    def _picture(self):
        self.film.append(np.stack([self.x, self.y, self.heading, self.heat, self.exposure], 1).astype(np.float32))

    def places(self):
        """1 to 16 by seat: the last to leave first; those still standing come before, the warmest first. A tie shares the
        better place. Before the end of the storm, the places if it stopped now."""
        key = np.where(self.standing, 1000.0 + self.heat, self.survival)
        return [int((key > mine).sum()) + 1 for mine in key]

    def state(self, seat):
        """What the penguin of this seat sees. The shape is in the table at the top of the file."""
        table = np.stack([self.x, self.y, self.vx, self.vy, self.heat], 1)
        table[:, 4] = np.where(self.standing, np.maximum(table[:, 4], 0.01), 0.0)     # 0 means out, and nothing else
        table = np.round(table, 2) + 0.0                                              # + 0.0: no -0.0
        k = self.steps // TURN
        return {
            "time": round(self.time, 1),
            "wind": [round(v, 4) for v in self._wind(k)],
            "turns": [[round((n * TURN - self.steps) * DT, 1), *(round(v, 4) for v in self._wind(n))]
                      for n in range(k + 1, k + 1 + FORECAST)],
            "me": table[seat].tolist(),
            "others": table[self.order[seat]].tolist(),
        }

    @classmethod
    def from_state(cls, state, later=()):
        """The storm of a state: whoever sees it is seat 0, line k of `others` is seat k + 1. `later`: the directions of the wind
        after the last turn of the state, one every 10 s; without them that last wind goes on. The penguins already out when the
        state was seen share one place, behind all the others."""
        storm = cls.__new__(cls)
        table = np.array([state["me"], *state["others"]], dtype=float)
        storm._begin(table[:, :2], film=False)
        storm.vx, storm.vy, storm.heat = table[:, 2].copy(), table[:, 3].copy(), table[:, 4].copy()
        storm.standing = (storm.heat > 0).astype(float)
        storm.steps = round(state["time"] / DT)
        storm.survival = np.where(storm.standing, storm.time, 0.0)
        storm.winds = [state["wind"]] * (storm.steps // TURN + 1) + [turn[1:] for turn in state["turns"]] + [list(w) for w in later]
        storm.order = [[other for other in range(PENGUINS) if other != seat] for seat in range(PENGUINS)]
        return storm

    def copy(self):
        """The same storm, to be played on apart from this one. The film does not follow."""
        storm = Storm.__new__(Storm)
        for name, value in self.__dict__.items():
            setattr(storm, name, value.copy() if isinstance(value, np.ndarray) else value)
        storm.exits, storm.film = list(self.exits), None
        return storm


class Match:
    """4 storms. Every storm draws its own wind, its own places on the ring and its own order of the others.

    match.storm        the storm being played: state(seat), standing, time ... `match.storms` holds those played so far
    match.step(...)    one decision; when a storm ends the next one begins at once, at its own time 0
    match.over         True after the last storm"""

    def __init__(self, seed=None, film=False):
        rng = random.Random(seed)
        self.film = film
        self.seeds = [rng.getrandbits(128) for _ in range(STORMS)]
        self.storms = [Storm(self.seeds[0], film=film)]

    @property
    def storm(self):
        return self.storms[-1]

    @property
    def over(self):
        return len(self.storms) == STORMS and self.storm.over

    def seats(self):
        """The seats still standing: those who must be asked for an action."""
        return np.flatnonzero(self.storm.standing).tolist()

    def step(self, actions):
        self.storm.step(actions)
        if self.storm.over and len(self.storms) < STORMS:
            self.storms.append(Storm(self.seeds[len(self.storms)], film=self.film))

    def results(self):
        """By seat: (sum of the places, minus the total survival time in seconds): the smaller the better. A match stopped early
        counts its last storm as if it ended there, and not the storms that did not begin."""
        played = self.storms if self.storm.steps else self.storms[:-1]
        places = np.array([storm.places() for storm in played]).reshape(-1, PENGUINS).sum(0)
        survival = np.array([storm.survival for storm in played]).reshape(-1, PENGUINS).sum(0)
        return [(int(p), -round(float(s), 6)) for p, s in zip(places, survival)]

    def places(self):
        """The final places by seat, 1 to 16; a tie shares the better place."""
        results = self.results()
        return [1 + sum(other < mine for other in results) for mine in results]

    def order(self):
        """The seats from the first to the last."""
        return sorted(range(PENGUINS), key=self.places().__getitem__)


def play(agents, seed=None, film=False):
    """A whole match between 16 objects with an act(state) method. Returns the finished match."""
    match = Match(seed, film)
    while not match.over:
        actions = [[0.0, 0.0]] * PENGUINS
        for seat in match.seats():
            actions[seat] = agents[seat].act(match.storm.state(seat))
        match.step(actions)
    return match
