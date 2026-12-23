"""Dark Traffic: two unarmed drones look for each other under real ship traffic. The rules, as the referee plays them (numpy only).

    import dark
    from agent import Agent
    result = dark.play(Agent(), Agent())        # {"score": [41, 33], "winner": 0, "tags": [2, 0], ...}

An agent is an object with `act(state) -> {"heading": degrees, "speed": 0 to 1.2 km per tick, "ping": bool, "tag": degrees or None}`;
`ping` and `tag` may be left out. Positions are km in a 40 x 40 box centred on (0, 0). Headings and bearings are degrees, 0 = +x,
counter-clockwise. A match is 4 rounds of 70 ticks, each round on another window of traffic.

`state`, before each tick:
  round, t                  0 to 3, 0 to 69
  x, y                      your position
  contracts, progress       the ships you must scan (indices into `ships`), and the ticks of scan done on each
  reload                    ticks before you can tag again: a tag that you ask for works when this is 0 or 1
  score, rival_score        points so far, over the whole match
  hear                      (36,) by 10-degree direction (index i = bearing 10 * i): the sound the known ships do not explain
  doubt                     (36,) the standard deviation of `hear` when no rival is near
  rival_at                  [x, y] of the rival after a ping or a miss of its own, else None
  i_hit, i_was_hit          what a tag did in the last tick
  clock                     the seconds of thinking you have left for the match
  ships                     at t = 0 only, else None: "xy" (n, 71, 2) the whole track of every ship, "kind", "length" in metres,
                            "loud" its loudness (the true one is within about 25 % of it)
"""
import math
import os
import reprlib
import time

import numpy as np

# --- the constants of the game -------------------------------------------------------------------------------
HALF = 20.0            # the box is [-HALF, HALF] on both axes, km
T = 70                 # ticks in a round (one tick = 2 minutes of real traffic)
ROUNDS = 4
VMAX = 1.2             # drone speed, km per tick
N_CONTRACTS = 3
SCAN_RANGE, SCAN_TICKS, SCAN_POINTS = 1.5, 5, 2
TAG_RANGE, TAG_HALF_ANGLE, TAG_POINTS, TAG_RELOAD = 6.0, 10.0, 5, 6
PING_RELOAD = 3        # a ping uses the same battery: it adds 3 ticks to the reload
CLOCK = 60.0           # seconds of thinking per agent and match; a drone whose clock is out stands still to the end
BINS = 36              # hearing: one number per 10 degrees, bin i is centred on 10 * i degrees
BEAM = 9.0             # standard deviation of the hearing beam, degrees
NOISE_IDLE, NOISE_SPEED = 4.0, 110.0   # drone loudness = NOISE_IDLE + NOISE_SPEED * speed ** 2
SHIP_LOUD = 6.0        # ship loudness per metre of length
LOUD_ERR, LOUD_MEMORY = 0.25, 0.93     # relative error on a ship's loudness, and its tick-to-tick memory
NEAR = 0.5             # km, softens the 1 / distance ** 2 law
BIN_DEG = np.arange(BINS) * 360.0 / BINS


# --- physics, public: an agent may import these ----------------------------------------------------------------
def wrap(a):
    """Angle difference in [-180, 180]."""
    return a - 360.0 * np.rint(np.asarray(a) / 360.0)


def bearing(src, dst):
    d = np.asarray(dst, float) - np.asarray(src, float)
    return np.degrees(np.arctan2(d[..., 1], d[..., 0])) % 360.0


def drone_loudness(speed):
    return NOISE_IDLE + NOISE_SPEED * np.asarray(speed) ** 2


def heard(listener, sources, loudness):
    """(n, BINS): what each source adds to the hearing of a drone at `listener`."""
    d = np.asarray(sources, float) - np.asarray(listener, float)
    r2 = (d ** 2).sum(-1) + NEAR ** 2
    ang = np.degrees(np.arctan2(d[..., 1], d[..., 0]))
    return (loudness / r2)[..., None] * np.exp(-0.5 * (wrap(BIN_DEG - ang[..., None]) / BEAM) ** 2)


def doubt_at(listener, ships_xy, loud):
    """(BINS,): standard deviation of `hear` for a drone at `listener`."""
    return np.sqrt(1.0 + ((LOUD_ERR * heard(listener, ships_xy, loud)) ** 2).sum(0))


def scan_eta(tracks, pos, t, need=SCAN_TICKS):
    """For each ship, (first tick in scan range, tick the scan ends) going at full speed from `pos` at tick t; 9999 = never."""
    xy, k = tracks[:, t + 1:], np.arange(len(tracks))
    n = xy.shape[1]
    never = np.full(len(tracks), 9999)
    if n == 0 or len(tracks) == 0:
        return never, never
    need = np.broadcast_to(np.asarray(need), len(tracks))
    reach = (np.sqrt(((xy - np.asarray(pos)) ** 2).sum(-1)) - 0.9 * SCAN_RANGE <= VMAX * np.arange(1, n + 1))
    miss = np.concatenate([np.zeros((len(k), 1), int), np.cumsum(~(reach & (np.abs(xy) <= HALF).all(-1)), 1)], 1)
    end = np.arange(n) + need[:, None] - 1                       # a scan started at i ends at end[i]
    last = np.minimum(end, n - 1)
    run = np.sqrt(((np.take_along_axis(xy, last[..., None], 1) - xy) ** 2).sum(-1))
    ok = (end < n) & (np.take_along_axis(miss, last + 1, 1) == miss[:, :-1]) \
        & (run <= VMAX * (need[:, None] - 1) + 1.6 * SCAN_RANGE)  # a ship faster than the drone passes through
    first = ok.argmax(1)
    return np.where(ok.any(1), first + t + 1, never), np.where(ok.any(1), first + need + t, never)


# --- traffic ---------------------------------------------------------------------------------------------------
# A window: {"xy": (n, 71, 2) km, x east and y north, "kind": n names, "length": (n,) metres, "lon0", "lat0": its centre,
# "start": the UTC time of tick 0}.
KINDS = ("passenger", "cargo", "tanker", "other")


def load_windows(path=None):
    """Windows of real traffic from `windows.npz`, next to this file. Ships: Fintraffic / digitraffic.fi, CC BY 4.0."""
    z = np.load(path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "windows.npz"), allow_pickle=False)
    xy, first = z["xy"] * float(z["unit"]), z["first"]              # window i holds the ships first[i] to first[i + 1]
    return [{"xy": xy[a:b], "kind": [KINDS[k] for k in z["kind"][a:b]], "length": z["length"][a:b].astype(float),
             "lon0": float(z["lon0"][i]), "lat0": float(z["lat0"][i]), "start": str(z["start"][i])}
            for i, (a, b) in enumerate(zip(first[:-1], first[1:]))]


def synthetic_window(rng):
    """An invented window, for as many as you like: ships on two crossing lanes, both ways, that turn a little."""
    n, lane = int(rng.integers(18, 30)), rng.uniform(0, 180) + np.array([0.0, rng.uniform(50, 130)])
    course = np.radians(lane[(rng.random(n) < 0.35).astype(int)] + 180.0 * rng.integers(0, 2, n) + rng.normal(0, 8, n))
    turns = np.where(rng.random((n, T)) < 0.02, rng.normal(0, 0.3, (n, T)), 0.0)
    course = course[:, None] + np.cumsum(turns, 1) - turns.sum(1, keepdims=True) / 2
    step = rng.uniform(0.35, 1.0, n)[:, None, None] * np.stack([np.cos(course), np.sin(course)], -1)
    xy = np.concatenate([np.zeros((n, 1, 2)), np.cumsum(step, 1)], 1)
    k = np.arange(n)
    xy += (rng.uniform(-14, 14, (n, 2)) - xy[k, rng.integers(10, T - 10, n)])[:, None]       # where it is at some tick
    return {"xy": xy, "kind": [KINDS[i] for i in rng.choice(4, n, p=[0.15, 0.5, 0.2, 0.15])], "length": rng.uniform(60, 250, n).round(),
            "lon0": 25.0, "lat0": 59.8, "start": "2026-01-01T00:00:00Z"}


# --- an answer -------------------------------------------------------------------------------------------------
_short = reprlib.Repr()                 # an answer can be huge: a message shows its beginning
_short.maxother = _short.maxstring = 80
_short.maxlevel = 2


def _shown(value):
    if isinstance(value, np.ndarray):
        return f"an array of shape {value.shape}"
    try:
        return " ".join(_short.repr(value).split())[:200]
    except Exception:                   # keys that cannot be compared, a number with too many digits
        return f"a {type(value).__name__}"


def _number(name, value):
    if type(value) not in (int, float) and not isinstance(value, (np.integer, np.floating)):
        raise ValueError(f"{name} must be a number, got {_shown(value)}")
    try:
        value = float(value)
    except OverflowError:
        value = math.inf
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got NaN, infinity or a number too big")
    return value


def read_answer(answer):
    """(heading, speed, ping, tag) of what `act` returned, or a ValueError that says what is wrong. Angles are taken modulo 360, the
    speed is cut to 0 .. VMAX. In a real match an answer that is not valid loses the match."""
    if type(answer) is not dict:
        raise ValueError(f"act must return a dict, got a {type(answer).__name__}: {_shown(answer)}")
    if len(answer) > 4 or not set(answer) <= {"heading", "speed", "ping", "tag"}:
        raise ValueError(f"the keys must be heading, speed, ping and tag, got {_shown(list(answer)[:6])}")
    for key in ("heading", "speed"):
        if key not in answer:
            raise ValueError(f"{key} is missing")
    ping, tag = answer.get("ping", False), answer.get("tag")
    if not isinstance(ping, (bool, np.bool_)):
        raise ValueError(f"ping must be True or False, got {_shown(ping)}")
    return (_number("heading", answer["heading"]) % 360.0, min(max(_number("speed", answer["speed"]), 0.0), VMAX), bool(ping),
            None if tag is None else _number("tag", tag) % 360.0)


STILL = (0.0, 0.0, False, None)         # the answer of a drone whose clock is out


# --- the match -------------------------------------------------------------------------------------------------
class Drone:
    def __init__(self):
        self.score = 0
        self.last = 0                          # when it last scored, in ticks since the start of the match
        self.tags = self.scans = self.shots = self.pings = 0


class Match:
    """`while not m.over: m.step([read_answer(agent.act(state)) for agent, state in zip(agents, m.states())])`

    A real match never gets a seed from anything a player can guess: with it, every secret of the match is known. Without one,
    `match.seed` holds 128 fresh random bits."""

    def __init__(self, windows, seed=None):
        bits = np.random.SeedSequence(seed)
        self.seed, self.rng = bits.entropy, np.random.default_rng(bits)
        self.drones = [Drone(), Drone()]
        self.rounds = []                       # what the film is drawn from, see `record`
        picks = self.rng.choice(len(windows), ROUNDS, replace=len(windows) < ROUNDS)
        self.windows = [windows[i] for i in picks]
        self._start_round(0)

    @property
    def over(self):
        return self.round == ROUNDS - 1 and self.t == T

    @property
    def ticks(self):
        return self.round * T + self.t

    @property
    def winner(self):
        """0, 1 or None. On equal points, the drone that got there first."""
        a, b = ((d.score, -d.last) for d in self.drones)
        return None if a == b else int(b > a)

    # - round set-up -
    def _start_round(self, r):
        rng, window = self.rng, self.windows[r]
        a, m = rng.uniform(0, 2 * np.pi), rng.choice([-1.0, 1.0])
        rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]) * np.array([1.0, m])
        xy = window["xy"] @ rot.T
        keep = (np.abs(xy) <= HALF + 3).all(-1).any(1)
        order = rng.permutation(np.flatnonzero(keep))
        self.round, self.t, self.xy = r, 0, xy[order]
        self.length = window["length"][order]
        self.kind = [window["kind"][i] for i in order]
        self.loud = SHIP_LOUD * self.length
        self.err = rng.normal(0, LOUD_ERR, len(order))
        start = self._edge()
        for i, d in enumerate(self.drones):
            d.pos, d.speed, d.reload = start * (1 - 2 * i), 0.0, 0
            d.contracts, d.progress = [], []
            d.news = {}
        self._deal()
        self.rounds.append({"lon0": window["lon0"], "lat0": window["lat0"], "start": window["start"], "turn": rot, "ships": self.xy,
                            "kind": self.kind, "length": self.length, "events": [],
                            **{key: [] for key in ("drones", "speed", "contracts", "progress", "score", "reload", "hear", "doubt")}})
        self._note()

    def _note(self):
        """The tick that ends, for the film."""
        r, (a, b) = self.rounds[-1], self.drones
        r["drones"].append([a.pos.copy(), b.pos.copy()])
        for key in ("speed", "score", "reload"):
            r[key].append([getattr(a, key), getattr(b, key)])
        for key in ("contracts", "progress"):
            r[key].append([list(getattr(a, key)), list(getattr(b, key))])

    def _event(self, i, kind, brg=None, ship=None, to=None):
        self.rounds[-1]["events"].append({"t": self.t, "drone": i, "kind": kind, "bearing": brg, "ship": ship,
                                          "from": self.drones[i].pos.tolist(), "to": None if to is None else to.tolist()})

    def _edge(self):
        p = np.array([HALF * self.rng.choice([-1, 1]), self.rng.uniform(-HALF, HALF)])
        return p if self.rng.random() < 0.5 else p[::-1].copy()

    def _tour(self, pos, ships):
        """Ticks to scan `ships` one after the other, nearest first: the travel cost of a set of contracts."""
        t, total, left = 0, 0, list(ships)
        while left:
            end = scan_eta(self.xy[left], pos, t)[1] if t < T else np.full(len(left), 9999)
            j = int(end.argmin())
            if end[j] >= 9999:
                return total + 1000 * len(left)
            t = int(end[j])
            total += t
            pos = self.xy[left[j], t]
            left.pop(j)
        return total

    def _deal(self):
        """Both sides get three contracts of (nearly) the same travel cost."""
        sets = []
        for d in self.drones:
            ok = np.flatnonzero(scan_eta(self.xy, d.pos, 0)[1] < 9999)
            draws = [self.rng.choice(ok, min(N_CONTRACTS, len(ok)), replace=False) for _ in range(12)]
            sets.append([(self._tour(d.pos, s), s) for s in draws])
        _, i, j = min((abs(ca - cb), i, j) for i, (ca, _) in enumerate(sets[0]) for j, (cb, _) in enumerate(sets[1]))
        for d, s in zip(self.drones, (sets[0][i][1], sets[1][j][1])):
            d.contracts, d.progress = [int(k) for k in s], [0] * len(s)

    def _new_contract(self, d, t):
        """A ship of middling travel cost: neither a gift nor a journey."""
        end = scan_eta(self.xy, d.pos, t)[1].astype(float)
        end[d.contracts] = 9999
        ok = np.flatnonzero(end < 9999)
        if len(ok) == 0:
            return None
        ok = ok[np.argsort(end[ok])]
        lo, hi = len(ok) // 4, max(len(ok) // 4 + 1, (3 * len(ok) + 3) // 4)
        return int(self.rng.choice(ok[lo:hi]))

    # - one tick -
    def states(self):
        """What each drone knows before the tick, `clock` excepted. To be called once per tick: the noise is drawn here."""
        self.sound = [self._listen(i) for i in (0, 1)]
        return [self._state(i, *self.sound[i]) for i in (0, 1)]

    def _listen(self, i):
        d, o = self.drones[i], self.drones[1 - i]
        g = heard(d.pos, self.xy[:, self.t], self.loud)
        doubt = np.sqrt(1.0 + ((LOUD_ERR * g) ** 2).sum(0))
        return self.err @ g + heard(d.pos, o.pos[None], drone_loudness(o.speed))[0] + self.rng.normal(0, 1, BINS), doubt

    def _state(self, i, hear, doubt):
        d, o = self.drones[i], self.drones[1 - i]
        s = {"round": self.round, "t": self.t, "x": float(d.pos[0]), "y": float(d.pos[1]),
             "contracts": list(d.contracts), "progress": list(d.progress), "reload": d.reload,
             "score": d.score, "rival_score": o.score, "hear": hear.copy(), "doubt": doubt.copy(),
             "rival_at": None, "i_hit": False, "i_was_hit": False, "ships": None}
        s.update(d.news)
        if self.t == 0:
            s["ships"] = {"xy": self.xy.copy(), "kind": list(self.kind), "length": self.length.copy(),
                          "loud": self.loud.copy()}
        return s

    def _tag(self, i, brg):
        """(is the rival hit, the ship that absorbs the tag or None)."""
        me, o, ships = self.drones[i].pos, self.drones[1 - i].pos, self.xy[:, self.t]
        r, rs = float(np.linalg.norm(o - me)), np.linalg.norm(ships - me, axis=1)
        rs = np.where(np.abs(wrap(bearing(me, ships) - brg)) <= TAG_HALF_ANGLE, rs, np.inf)      # the ships in the beam
        ship = int(rs.argmin()) if len(rs) else None
        if r <= TAG_RANGE and abs(wrap(bearing(me, o) - brg)) <= TAG_HALF_ANGLE and (ship is None or rs[ship] >= r):
            return True, None
        return False, ship if ship is not None and rs[ship] <= TAG_RANGE else None

    def step(self, acts):
        """One tick with the two answers, as `read_answer` gives them."""
        self.t = t = self.t + 1
        for key, k in (("hear", 0), ("doubt", 1)):
            self.rounds[-1][key].append([self.sound[0][k], self.sound[1][k]])
        before = [d.score for d in self.drones]
        for d, (h, v, _, _) in zip(self.drones, acts):       # 1. both move
            d.news, d.speed = {}, v
            d.pos = np.clip(d.pos + v * np.array([math.cos(math.radians(h)), math.sin(math.radians(h))]), -HALF, HALF)
            d.reload = max(0, d.reload - 1)
        hits = [False, False]
        for i, (_, _, _, tag) in enumerate(acts):             # 2. tags, from the new positions
            d, o = self.drones[i], self.drones[1 - i]
            if tag is None or d.reload:
                continue
            d.reload, d.shots = TAG_RELOAD, d.shots + 1
            hits[i], ship = self._tag(i, tag)
            to = o.pos if hits[i] else None if ship is None else self.xy[ship, t]
            self._event(i, "tag" if hits[i] else "miss" if ship is None else "absorbed", tag, ship, to)
            if not hits[i]:
                o.news["rival_at"] = [float(c) for c in d.pos]
        for i, (_, _, ping, _) in enumerate(acts):            # 3. pings: both learn where the other is
            if ping:
                self.drones[i].pings += 1
                self.drones[i].reload += PING_RELOAD
                self._event(i, "ping")
                for j in (0, 1):
                    self.drones[j].news["rival_at"] = [float(c) for c in self.drones[1 - j].pos]
        for i, d in enumerate(self.drones):                   # 4. scans
            for j, k in enumerate(d.contracts):
                if np.linalg.norm(self.xy[k, t] - d.pos) <= SCAN_RANGE:
                    d.progress[j] += 1
                    if d.progress[j] >= SCAN_TICKS:
                        d.score, d.scans = d.score + SCAN_POINTS, d.scans + 1
                        self._event(i, "scan", ship=k, to=self.xy[k, t])
        for i in (0, 1):                                      # 5. a tagged drone is moved to a random edge
            if hits[i]:
                d, o = self.drones[i], self.drones[1 - i]
                d.score, d.tags = d.score + TAG_POINTS, d.tags + 1
                d.news["i_hit"], o.news["i_was_hit"] = True, True
                o.pos = self._edge()
                d.news.pop("rival_at", None)
        for d, old in zip(self.drones, before):
            if d.score > old:
                d.last = self.round * T + t
        for d in self.drones:                                 # 6. scanned or departed contracts are replaced
            for j in reversed(range(len(d.contracts))):
                k = d.contracts[j]
                gone = not (np.abs(self.xy[k, t:]) <= HALF).all(-1).any()
                if d.progress[j] >= SCAN_TICKS or gone:
                    new = self._new_contract(d, t) if t < T else None
                    if new is None:
                        del d.contracts[j], d.progress[j]
                    else:
                        d.contracts[j], d.progress[j] = new, 0
        self.err = LOUD_MEMORY * self.err + self.rng.normal(0, LOUD_ERR * math.sqrt(1 - LOUD_MEMORY ** 2), len(self.err))
        self._note()
        if t == T and self.round < ROUNDS - 1:
            self._start_round(self.round + 1)

    def record(self, names, winner, ending, note=""):
        """The match as plain arrays and JSON values: all that the film is drawn from (DESIGN.md, section 6)."""
        shapes = {"drones": (2, 2), "speed": (2,), "score": (2,), "reload": (2,), "hear": (2, BINS), "doubt": (2, BINS)}
        kinds = {"score": np.int64, "reload": np.int64, "hear": np.float32, "doubt": np.float32}
        return {"names": list(names), "winner": winner, "ending": ending, "note": note, "seed": str(self.seed),
                "rounds": [{**r, **{key: np.array(r[key], kinds.get(key, float)).reshape(-1, *shape) for key, shape in shapes.items()}}
                           for r in self.rounds]}


def play(agent_a, agent_b, windows=None, seed=None, names=("A", "B")):
    """A whole match on your machine, with the clocks of a real one. `windows`: 4 or more, `load_windows()` by default. An agent that
    raises or answers nonsense raises here: in a real match it loses at once. "record" in the result is what the film is drawn from."""
    match, agents, clock = Match(load_windows() if windows is None else windows, seed), (agent_a, agent_b), [CLOCK, CLOCK]
    while not match.over:
        acts = [STILL, STILL]
        for i, state in enumerate(match.states()):
            if clock[i] > 0:
                started = time.perf_counter()
                answer = agents[i].act(state | {"clock": clock[i]})
                clock[i] -= time.perf_counter() - started
                acts[i] = read_answer(answer) if clock[i] > 0 else STILL
        match.step(acts)
    a, b = match.drones
    ending = "tie" if a.score == b.score else "points"
    return {"score": [a.score, b.score], "winner": match.winner, "rounds": [r["score"][-1] for r in match.rounds],
            **{key: [getattr(a, key), getattr(b, key)] for key in ("tags", "scans", "shots", "pings")},
            "clock": clock, "seed": match.seed, "record": match.record(names, match.winner, ending)}
