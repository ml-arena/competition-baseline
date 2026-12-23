"""Grand Finale: the rules. The platform plays every match with this file. Same barges + same actions = same match.

Two fleets of lantern barges fire shells at each other across a river, at night.
1. A loaded barge fires a shell at any angle; a shell that lands on a rival barge scores 1.
2. You may burst any of your shells in flight. The longer it has flown, the wider the burst, up to 5 s.
3. Every rival shell inside the burst turns your colour and flies back the way it came.
4. For its first second, a new or turned shell cannot burst or be caught. Of two shells that burst together, the older wins.
5. Five rounds of 20 s, each from an empty sky; in the last, the grand finale, barges reload twice as fast. Most points wins.
"""
import math
import random
from numbers import Integral, Real

WIDTH = 200.0          # the river; y is the height above the water
GRAVITY = 8.0          # no wind, no drag: a shell fired at (vx, vy) is back on the water after vy / 4 seconds
VMAX = 40.0            # fastest launch
DT = 0.1               # one tick, in seconds
DECIDE = 2             # ticks between two calls of the agents: 500 calls a match
BARGES, HIT = 5, 4.0   # barges a side; a shell landing within HIT of a barge's centre hits it
RELOAD = 20            # ticks between two shots of one barge
FINALE_RELOAD = 10     # the same, in the last round
GROW = 50              # ticks of flight after which a burst is full size
SAFE = 10              # ticks during which a new or turned shell is out of play
ROUND, TICKS = 200, 1000


def radius(age):
    """Burst radius of a shell that has flown `age` ticks: 4 at first, 16 from 5 seconds on."""
    return 4.0 + 12.0 * min(age, GROW) / GROW


def _items(action, key):
    """action[key] as a list, whatever the agent returned."""
    items = action.get(key) if isinstance(action, dict) else None
    if hasattr(items, "tolist"):
        items = items.tolist()
    return items[:200] if isinstance(items, (list, tuple)) else []


def _is(kind, *values):
    return all(isinstance(v, kind) and not isinstance(v, bool) for v in values)


def read_action(action):
    """The valid part of what an agent returned: ([(barge, vx, vy)], {shell ids}). Anything else is ignored."""
    fire = []
    for shot in _items(action, "fire"):
        if not isinstance(shot, (list, tuple)) or len(shot) != 3 or not _is(Integral, shot[0]) or not _is(Real, *shot[1:]):
            continue
        barge, vx, vy = shot
        if 0 <= barge < BARGES and abs(vx) <= VMAX and 0 < vy <= VMAX and vx * vx + vy * vy <= VMAX * VMAX * 1.000001:
            fire.append((int(barge), float(vx), float(vy)))
    return fire, {int(i) for i in _items(action, "burst") if _is(Integral, i)}


class Shell:
    __slots__ = ("id", "own", "x", "y", "vx", "vy", "age", "turns")

    def __init__(self, id, own, x, vx, vy):
        self.id, self.own, self.x, self.y, self.vx, self.vy, self.age, self.turns = id, own, x, 0.0, vx, vy, 0, 0


def inside(shell, burst):
    return (shell.x - burst.x) ** 2 + (shell.y - burst.y) ** 2 <= radius(burst.age) ** 2


class Match:
    def __init__(self, seed=None, left=None):
        """`left`: the x of the left fleet's barges, drawn from `seed` if absent. The right fleet is its mirror image."""
        if left is None:
            rng = random.Random(seed)
            gaps = [0.15 + rng.random() for _ in range(BARGES)]
            left = [5 + 9 * i + 18 * sum(gaps[:i + 1]) / sum(gaps) for i in range(BARGES)]
        self.barges = [list(left), [WIDTH - x for x in left]]
        self.reload = [[0] * BARGES, [0] * BARGES]
        self.score, self.t, self.shells, self.next_id, self.events = [0, 0], 0, [], 0, []

    def step(self, actions):
        """Play one decision. actions[p] = {"fire": [(barge, vx, vy), ...], "burst": [shell id, ...]}"""
        orders = [read_action(a) for a in actions]
        for _ in range(DECIDE):
            self.tick(orders)
            orders = [([], ()), ([], ())]

    def tick(self, orders):
        self.events = []
        # 1. Launches.
        for p, (fire, _) in enumerate(orders):
            for barge, vx, vy in fire:
                if self.reload[p][barge] == 0:
                    self.reload[p][barge] = FINALE_RELOAD if self.t >= TICKS - ROUND else RELOAD
                    self.shells.append(Shell(self.next_id, p, self.barges[p][barge], vx, vy))
                    self.events.append(["launch", self.next_id, p, barge, self.barges[p][barge]])
                    self.next_id += 1
        # 2. Bursts, the oldest first. A younger rival shell asked to burst inside an older burst does not go off: it is caught.
        asked = sorted((s for s in self.shells if s.id in orders[s.own][1] and s.age >= SAFE), key=lambda s: -s.age)
        bursts, cancelled = [], set()
        for s in asked:
            if s.id not in cancelled:
                bursts.append(s)
                cancelled |= {o.id for o in asked if o.own != s.own and o.age < s.age and inside(o, s)}
        gone = {s.id for s in bursts}
        self.shells = [s for s in self.shells if s.id not in gone]
        caught = set()
        for s in bursts:
            ids = [o.id for o in self.shells if o.own != s.own and o.age >= SAFE and inside(o, s)]
            caught.update(ids)
            self.events.append(["burst", s.id, s.own, s.x, s.y, radius(s.age), ids])
        # 3. Caught shells change side and fly back the way they came.
        for s in self.shells:
            if s.id in cancelled:
                self.events.append(["cancel", s.id, s.own, s.x, s.y])
            if s.id in caught:
                s.own, s.vx, s.vy, s.age, s.turns = 1 - s.own, -s.vx, -s.vy, 0, s.turns + 1
        # 4. Flight and landings.
        flying = []
        for s in self.shells:
            x0, y0 = s.x, s.y
            s.x += s.vx * DT
            s.y += s.vy * DT - 0.5 * GRAVITY * DT * DT
            s.vy -= GRAVITY * DT
            s.age += 1
            if s.y > 1e-9 or s.vy >= 0:
                flying.append(s)
                continue
            x = x0 + (y0 / (y0 - s.y) if y0 > 1e-9 else 0) * (s.x - x0)
            barge = next((i for i, b in enumerate(self.barges[1 - s.own]) if abs(b - x) <= HIT), -1)
            self.score[s.own] += barge >= 0
            self.events.append(["land", s.id, s.own, x, int(barge >= 0), barge])
        self.shells = flying
        self.reload = [[max(0, r - 1) for r in side] for side in self.reload]
        self.t += 1
        if self.t % ROUND == 0:                                          # a new round: empty sky, loaded barges
            self.shells, self.reload = [], [[0] * BARGES, [0] * BARGES]

    @property
    def over(self):
        return self.t >= TICKS

    def state(self, p):
        """What player p receives: everything, mirrored so that everybody fires from left to right."""
        def x(v):
            return v if p == 0 else WIDTH - v

        def see(own):
            return [{"id": s.id, "x": x(s.x), "y": s.y, "vx": s.vx if p == 0 else -s.vx, "vy": s.vy,
                     "age": s.age, "radius": radius(s.age)} for s in self.shells if s.own == own]
        return {"t": self.t, "score": self.score[p], "rival_score": self.score[1 - p],
                "barges": [x(b) for b in self.barges[p]], "rival_barges": [x(b) for b in self.barges[1 - p]],
                "reload": list(self.reload[p]), "rival_reload": list(self.reload[1 - p]),
                "shells": see(p), "rival_shells": see(1 - p)}

    @staticmethod
    def unmirror(p, action):
        """The action of player p, given in its own mirrored view, in the coordinates of the match."""
        fire, burst = read_action(action)
        return {"fire": [(b, vx if p == 0 else -vx, vy) for b, vx, vy in fire], "burst": list(burst)}
