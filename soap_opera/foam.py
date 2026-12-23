"""Soap Opera: the rules. This file referees the matches; it needs only Python.

A dish of soap bubbles, flat between two sheets of glass. John von Neumann found in 1952 how such a foam ages: air leaks through the
walls, and the area of a bubble changes at a rate that depends on its number of sides and on nothing else. With more than six it
grows; with fewer it shrinks, and pops.

    foam = Foam.from_state(state)       # inside an agent: you are player 0
    for wall in foam.walls():           # every wall you can pinch now
        after = foam.copy()
        after.play(wall)
        after.forecast(0)               # your part of the dish at the end if nobody touched it any more
"""
import math
import random

N = 48              # bubbles at the start, half of each colour
GLASS = N           # the dish itself, in the lists of neighbours
TURNS = 80          # turns in an act, the two players one after the other
CLOCK = 40.0        # seconds a player has to think in a match, its two acts together
GROWTH = 4.0        # area gained in a turn for each side above six, lost for each side below; the mean bubble starts at 100
FRESH = 8           # a new wall cannot be pinched during the next 8 turns


class Foam:
    def __init__(self, ring, area, colour, fresh=(), turn=0):
        self.ring = [list(r) for r in ring]     # ring[b]: the neighbours of bubble b, in order around it; empty once b has popped
        self.area = list(area)                  # area[b], 0.0 once b has popped
        self.colour = list(colour)              # colour[b]: 0 or 1, the player it belongs to
        self.fresh = list(fresh)                # the walls made by the last FRESH turns, oldest first; None for a turn without a pinch
        self.turn = turn                        # turns played

    @classmethod
    def from_state(cls, state):
        """The foam an agent receives. Its own bubbles have colour 0."""
        fresh = [wall and tuple(wall) for wall in state["fresh"]]
        return cls(state["ring"], state["area"], state["colour"], fresh, state["turn"])

    def state(self, player):
        """The foam as `player` receives it, in plain numbers and lists; env.py adds the act, the first act's share and the clock."""
        return {"ring": [list(r) for r in self.ring], "area": list(self.area), "colour": [int(c != player) for c in self.colour],
                "fresh": [wall and list(wall) for wall in self.fresh], "turn": self.turn, "left": TURNS - self.turn,
                "share": self.share(player)}

    def copy(self):
        return Foam(self.ring, self.area, self.colour, self.fresh, self.turn)

    # ---- the law
    def sides(self, b):
        """The sides that count in the law. The glass counts for two, and its curve gives six more, shared by the bubbles that touch it."""
        n = len(self.ring[b])
        return n + 1 + 6 / len(self.ring[GLASS]) if GLASS in self.ring[b] else n

    def age(self, time):
        """`time` turns go by. Areas move in straight lines; the instant one reaches zero, that bubble pops and the lines change."""
        area = self.area
        while True:
            alive = [b for b in range(N) if self.ring[b]]
            rate = [GROWTH * (self.sides(b) - 6) for b in alive]
            when, first = min(((area[b] / -r, b) for b, r in zip(alive, rate) if r < 0), default=(time, None))
            if when > time:
                when, first = time, None
            for b, r in zip(alive, rate):
                area[b] = max(0.0, area[b] + r * when)
            if first is None:
                return
            time -= when
            self.pop(first)

    def pop(self, b):
        """A dead bubble gives up its walls one by one, the one it shares with its smallest neighbour first (the glass last), until
        three are left; then the hole closes, and those three neighbours have lost a side."""
        while len(self.ring[b]) > 3:
            weakest = min((math.inf if c == GLASS else self.area[c], c) for c in self.ring[b] if self.can_turn(b, c))[1]
            self.turn_wall(b, weakest)
        for c in self.ring[b]:
            self.ring[c].remove(b)
        self.ring[b] = []
        self.area[b] = 0.0

    # ---- the move
    def ends(self, a, b):
        """The two neighbours at the ends of the wall between a and b (one of the four may be the glass)."""
        ring = self.ring[a]
        i = ring.index(b)
        return ring[(i + 1) % len(ring)], ring[i - 1]

    def can_turn(self, a, b):
        """The wall between a and b can turn if the two at its ends do not touch each other already."""
        c, d = self.ends(a, b)
        return c != d and c not in self.ring[d]

    def turn_wall(self, a, b):
        """The wall between a and b closes and a new one opens across it: a and b lose a side, the two at the ends gain one."""
        c, d = self.ends(a, b)
        self.ring[a].remove(b)
        self.ring[b].remove(a)
        for here, new in ((c, d), (d, c)):
            ring = self.ring[here]
            i, j = sorted((ring.index(a), ring.index(b)))
            ring.insert(j if j == i + 1 else len(ring), new)
        return min(c, d), max(c, d)

    def why_not(self, a, b):
        """Why the wall between a and b cannot be pinched now, or None if it can."""
        if a == b or not (0 <= a <= N and 0 <= b <= N) or b not in self.ring[a]:
            return "they do not touch"
        if (min(a, b), max(a, b)) in self.fresh:
            return "one of the last 8 turns made that wall"
        if not self.can_turn(a, b):
            return "the two at its ends touch already"
        return None

    def walls(self):
        """Every wall that can be pinched now, as (a, b) with a < b."""
        return [(a, b) for a in range(N) for b in self.ring[a] if a < b and (a, b) not in self.fresh and self.can_turn(a, b)]

    def play(self, wall):
        """One turn: pinch a wall (None: nothing), then the foam ages for a turn."""
        self.fresh = (self.fresh + [self.turn_wall(*wall) if wall else None])[-FRESH:]
        self.age(1.0)
        self.turn += 1

    @property
    def over(self):
        """The act is finished: no turn left, or a player without a bubble."""
        return self.turn == TURNS or len({self.colour[b] for b in range(N) if self.ring[b]}) < 2

    # ---- counting
    def share(self, player):
        """The part of the dish that has the player's colour."""
        part = whole = 0.0                      # added one by one: `sum` rounds differently from one Python to the next
        for b in range(N):
            whole += self.area[b]
            if self.colour[b] == player:
                part += self.area[b]
        return part / whole

    def forecast(self, player):
        """The same at the end of the act, if nobody pinched anything any more."""
        future = self.copy()
        future.age(float(TURNS - self.turn))
        return future.share(player)


def new_foam(rng):
    """The start of a match, drawn with a `random.Random`: a honeycomb of 48 bubbles shaken by random pinches, which are
    mostly undone when they take bubbles away from six sides; bubbles with more sides are larger, as in real foams; the colours fall at
    random, 24 of each."""
    around = ((1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1))
    while True:
        x, y = rng.random(), rng.random()
        cells = sorted(((q + r / 2 - x) ** 2 + 0.75 * (r - y) ** 2, q, r) for q in range(-9, 10) for r in range(-9, 10))[:N]
        name = {(q, r): b for b, (_, q, r) in enumerate(cells)}
        ring = []
        for _, q, r in cells:
            seen = [name.get((q + dq, r + dr), GLASS) for dq, dr in around]
            ring.append([b for i, b in enumerate(seen) if b != GLASS or seen[i - 1] != GLASS])
        if all(r.count(GLASS) < 2 for r in ring):
            break
    rim = [next(b for b in range(N) if GLASS in ring[b])]
    while True:
        before = ring[rim[-1]][ring[rim[-1]].index(GLASS) - 1]
        if before == rim[0]:
            break
        rim.append(before)
    foam = Foam(ring + [rim], [100.0] * N, [0] * N)

    def whole_sides(b):
        return len(foam.ring[b]) + (GLASS in foam.ring[b])

    for _ in range(600):
        a = rng.randrange(N)
        b = rng.choice(foam.ring[a])
        four = (a, b, *foam.ends(a, b))
        if GLASS not in four and foam.can_turn(a, b):
            unrest = sum((whole_sides(c) - 6) ** 2 for c in four)
            new = foam.turn_wall(a, b)
            unrest = sum((whole_sides(c) - 6) ** 2 for c in four) - unrest
            if rng.random() >= 0.6 ** unrest:
                foam.turn_wall(*new)
    size = [(whole_sides(b) - 2) * rng.uniform(0.7, 1.3) for b in range(N)]
    foam.area = [round(100 * N * s / sum(size), 1) for s in size]
    for b in rng.sample(range(N), N // 2):
        foam.colour[b] = 1
    return foam


def play_match(first, second, start):
    """A match without the referee's clock: `first` and `second` are functions from a state to a wall. Two acts on the same foam: each opens
    one, and the one who opens has the bubbles of colour 0. Returns the part of the dish of each, in percent, the mean of the two acts."""
    players, shares = (first, second), []       # shares: those of the two players at the end of each act
    for opener in (0, 1):
        foam = start.copy()
        while not foam.over:
            side = foam.turn % 2
            seat = side ^ opener
            before = shares[0][seat] if shares else None
            wall = players[seat]({**foam.state(side), "act": opener + 1, "before": before, "clock": CLOCK})
            if wall and foam.why_not(*wall):
                raise ValueError(f"{wall} cannot be pinched: {foam.why_not(*wall)}")
            foam.play(wall)
        shares.append([foam.share(seat ^ opener) for seat in (0, 1)])
    return [50 * (shares[0][seat] + shares[1][seat]) for seat in (0, 1)]


if __name__ == "__main__":
    dice = random.Random(1)
    print(play_match(lambda s: dice.choice(Foam.from_state(s).walls()), lambda s: None, new_foam(dice)))
