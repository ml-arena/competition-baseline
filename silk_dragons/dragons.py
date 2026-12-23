"""Silk Dragons: the rules, exactly as played on ML-Arena. Standard library only.

    game = Game(seed)                         a match; side 0 starts on the left, side 1 on the right
    game.state(side)                          what a player sees: side 1 sees the sky turned by half a turn, so both start on the left
    game.tick(action0, action1)               1/15 s of play, one decision of each player: [turn, boost]
    from_state(state)                         a game that goes on from this state, to look ahead (you are side 0)
    play(agent0, agent1, seed)                a whole match between two objects with an act(state) method

Positions x to the right, y up, the centre of the sky at (0, 0). Lengths in units, times in seconds.
A body is a list of points, one per step of the head: [x, y, distance flown by the head so far], from tail to head.
"""
import itertools
import math
import random

SKY = (15.0, 8.6)               # half axes of the elliptic sky; outside it the wind turns a dragon back to the centre
TIME = 100                      # length of a match
HZ, STEPS = 30, 2               # physics steps per second, physics steps per decision
SPEED, TURN = 6.0, 4.2          # speed of a head, its turn rate at turn = 1 (rad/s): it can circle with a radius of 1.43
FULL, FLOOR, GROW = 14.0, 4.67, 2.33    # silk: the most, the least, regrowth per second
BOOST, BURN = 0.6, 3.0          # a full boost adds this share of speed, and burns this much silk per second instead of regrowing
TOUCH = 0.35                    # a head touches a body nearer than this
NECK = 3.0                      # the silk just behind your head, which cannot close your ring
CUT, SAFE = 5.0, 8             # the least silk that can fall in a cut; seconds without another cut after one
NOTICE, EVERY, LIFE = 3, 5, 12  # a swarm is announced, this long before it is lit; one every; it stays lit
MANY, WIDE = (8, 14), (1.0, 1.7)        # lanterns in a swarm, radius of a swarm
DRIFT, LOOSE = 0.4, 8         # speed of a swarm; seconds a lantern made of cut silk stays lit

_DT = 1.0 / HZ
_LAST = TIME * HZ


def _splitmix(seed):
    """Endless 64-bit random integers from one integer."""
    mask = 2 ** 64 - 1
    while True:
        seed = (seed + 0x9E3779B97F4A7C15) & mask
        z = ((seed ^ (seed >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        yield z ^ (z >> 31)


def _disc(uniform):
    """A random point of the unit disc."""
    while True:
        x, y = 2 * next(uniform) - 1, 2 * next(uniform) - 1
        if 0 < x * x + y * y <= 1:
            return x, y


def _far(x, y, u, v):
    return math.sqrt((x - u) * (x - u) + (y - v) * (y - v))


def _touch(body, x, y, start):
    """The first point of the body that (x, y) touches, going from the head to the tail, at least `start` behind the head."""
    flown = body[-1][2]
    for i in range(len(body) - 1, -1, -1):
        px, py, at = body[i]
        if flown - at >= start and (px - x) * (px - x) + (py - y) * (py - y) < TOUCH * TOUCH:
            return i
    return None


def _inside(loop, x, y):
    odd = False
    px, py, _ = loop[-1]
    for qx, qy, _ in loop:
        if (qy > y) != (py > y) and x < (px - qx) * (y - qy) / (py - qy) + qx:
            odd = not odd
        px, py = qx, qy
    return odd


class Dragon:
    def __init__(self, x, dy):
        n = int(FLOOR / 0.2) + 2
        self.body = [[x, -dy * (n - 1 - k) * 0.2, k * 0.2] for k in range(n)]
        self.dx, self.dy = 0.0, dy
        self.silk, self.boost = FLOOR, 0.0
        self.safe_until, self.scored_at = 0, 0          # steps: the end of the protection, the last points
        self._drop_tail()

    def _drop_tail(self):
        """The body is the last `silk` units of the path of the head."""
        flown = self.body[-1][2]
        while flown - self.body[0][2] > self.silk:
            del self.body[0]

    def fly(self, turn, boost):
        turn, boost = min(1.0, max(-1.0, turn)), min(1.0, max(0.0, boost))
        x, y, flown = self.body[-1]
        if self.silk - FLOOR < BURN * _DT:              # not enough silk to pay for a boost
            boost = 0.0
        if x * x / (SKY[0] * SKY[0]) + y * y / (SKY[1] * SKY[1]) > 1:
            turn = 1.0 if self.dy * x - self.dx * y >= 0 else -1.0
        t = turn * TURN * _DT * 0.5
        c, s = (1 - t * t) / (1 + t * t), 2 * t / (1 + t * t)
        dx, dy = self.dx * c - self.dy * s, self.dy * c + self.dx * s
        norm = math.sqrt(dx * dx + dy * dy)
        self.dx, self.dy, self.boost = dx / norm, dy / norm, boost
        step = SPEED * (1 + BOOST * boost) * _DT
        self.body.append([x + self.dx * step, y + self.dy * step, flown + step])
        self.silk = min(FULL, max(FLOOR, self.silk + (GROW * (1 - boost) - BURN * boost) * _DT))
        self._drop_tail()


class Game:
    def __init__(self, seed=None, film=False):
        """Without a seed the swarms come from the system's entropy: nobody can guess them."""
        system = random.SystemRandom()
        self._seeds = _splitmix(seed) if seed is not None else (system.getrandbits(64) for _ in itertools.count())
        self._ids = itertools.count()
        self.step = 0
        self.score = [0, 0]
        self.dragons = [Dragon(-0.6 * SKY[0], 1.0), Dragon(0.6 * SKY[0], -1.0)]
        self.lanterns = []      # [x, y, vx, vy, lit at step, out at step, swarm or None, id]
        self.swarms = []        # [x, y, vx, vy, lit at step, out at step, radius, lanterns left]
        self.film = {"hz": HZ, "sky": list(SKY), "start": [[p[:2] for p in d.body] for d in self.dragons],
                     "frames": [], "events": []} if film else None
        self._announce()

    @property
    def time(self):
        return self.step / HZ

    @property
    def over(self):
        return self.step >= _LAST

    @property
    def winner(self):
        """The side that leads; at equal scores, the first to have reached it; None if both did at the same moment."""
        (a, b), (d, e) = self.score, self.dragons
        if a != b:
            return 0 if a > b else 1
        if d.scored_at != e.scored_at:
            return 0 if d.scored_at < e.scored_at else 1
        return None

    def _event(self, kind, **what):
        if self.film is not None:
            self.film["events"].append({"t": self.time, "kind": kind, **what})

    def _announce(self):
        """A new swarm, as far from one head as from the other, away from the heads and from the other swarms."""
        uniform = ((z >> 11) / 2 ** 53 for z in _splitmix(next(self._seeds)))
        (x0, y0, _), (x1, y1, _) = (d.body[-1] for d in self.dragons)
        apart = _far(x0, y0, x1, y1)
        ux, uy = ((y0 - y1) / apart, (x1 - x0) / apart) if apart > 1e-9 else (1.0, 0.0)
        best = math.inf
        for _ in range(32):
            shift = 40 * next(uniform) - 20
            px, py = (x0 + x1) * 0.5 + shift * ux, (y0 + y1) * 0.5 + shift * uy
            rim = px * px / (SKY[0] * SKY[0]) + py * py / (SKY[1] * SKY[1])
            if rim > 0.64:                              # not too near the rim
                px, py = px * 0.8 / math.sqrt(rim), py * 0.8 / math.sqrt(rim)
            d0, d1 = _far(px, py, x0, y0), _far(px, py, x1, y1)
            cost = abs(d0 - d1) + (5 if min(d0, d1) < 4 else 0) + sum(5 for w in self.swarms if _far(px, py, w[0], w[1]) < 5)
            if cost < best:
                best, x, y = cost, px, py
        n = MANY[0] + int(next(uniform) * (MANY[1] - MANY[0] + 1))
        radius = WIDE[0] + (WIDE[1] - WIDE[0]) * next(uniform)
        vx, vy = _disc(uniform)
        speed = DRIFT / math.sqrt(vx * vx + vy * vy) * (-1 if x * vx + y * vy > 0 else 1)      # it drifts inwards
        vx, vy = vx * speed, vy * speed
        lit = self.step + NOTICE * HZ
        out = lit + LIFE * HZ
        swarm = [x, y, vx, vy, lit, out, radius, n]
        self.swarms.append(swarm)
        for _ in range(n):
            dx, dy = _disc(uniform)
            self.lanterns.append([x + radius * dx, y + radius * dy, vx, vy, lit, out, swarm, next(self._ids)])
        self._event("swarm", x=x, y=y, vx=vx, vy=vy, r=radius, n=n, lit_at=lit / HZ)

    def _cut(self, dragon, at, loop=None):
        """Cut a dragon `at` units behind its head. The silk that falls becomes lanterns, but for what is inside the loop."""
        at = max(at, FLOOR)
        flown, following, new = dragon.body[-1][2], at + 0.5, []
        for x, y, was in reversed(dragon.body):
            if flown - was >= following:
                following += 1
                if loop is None or not _inside(loop, x, y):
                    new.append(next(self._ids))
                    self.lanterns.append([x, y, 0.0, 0.0, self.step, self.step + LOOSE * HZ, None, new[-1]])
        dragon.silk = min(dragon.silk, at)
        return new

    def tick(self, action0, action1):
        """1/15 s of play. An action is [turn, boost]: turn from -1 (right) to 1 (left), boost from 0 to 1."""
        if not all(math.isfinite(v) for v in (*action0, *action1)):
            raise ValueError("an action is two finite numbers")
        for _ in range(STEPS):
            self._physics(action0, action1)

    def _physics(self, action0, action1):
        dragons = self.dragons
        self.step += 1
        now = self.step
        dragons[0].fly(*action0)
        dragons[1].fly(*action1)
        for thing in self.lanterns + self.swarms:
            thing[0] += thing[2] * _DT
            thing[1] += thing[3] * _DT
        self.lanterns = [l for l in self.lanterns if now < l[5]]
        self.swarms = [w for w in self.swarms if now < w[5] and w[7]]
        if self._seeds is not None and self.step % (EVERY * HZ) == 0 and self.step < _LAST - (NOTICE + 4) * HZ:
            self._announce()

        # Cuts: a head on the rival's silk. Both are found before either is made.
        cuts = [None, None]
        for side in (0, 1):
            rival = dragons[1 - side].body
            i = _touch(rival, *dragons[side].body[-1][:2], FLOOR)
            if i is not None:
                cuts[side] = i, rival[-1][2] - rival[i][2]
        for side in (0, 1):
            rival = dragons[1 - side]
            if cuts[side] and rival.silk - cuts[side][1] > CUT and now >= rival.safe_until:
                i, at = cuts[side]
                where, lost = rival.body[i][:2], rival.silk - at
                rival.safe_until = now + SAFE * HZ
                self._event("cut", side=side, at=where, lost=lost, new=self._cut(rival, at))
        for d in dragons:
            d._drop_tail()

        # Rings: a head on its own silk. Rings closed at the same moment both take what is inside.
        loops = [None, None]
        for side in (0, 1):
            body = dragons[side].body
            i = _touch(body, *body[-1][:2], NECK)
            if i is not None:
                loops[side] = body[i:]
        taken, caught = [[], []], [None, None]
        for side in (0, 1):
            if loops[side]:
                rival, following, silk = dragons[1 - side], -0.1, 0      # not 0: points lie 0.2 apart, rounding would choose
                taken[side] = [l for l in self.lanterns if l[4] <= now and _inside(loops[side], l[0], l[1])]
                for x, y, was in reversed(rival.body):      # one unit of the rival's silk counts as one lantern
                    behind = rival.body[-1][2] - was
                    if behind >= following:
                        following += 1
                        if _inside(loops[side], x, y):
                            silk += 1
                            if caught[side] is None:
                                caught[side] = behind
                n = len(taken[side]) + silk
                points = n * (n + 1) // 2
                if points:
                    self.score[side] += points
                    dragons[side].scored_at = self.step
                self._event("ring", side=side, loop=[p[:2] for p in loops[side]], taken=[l[7] for l in taken[side]], silk=silk,
                            head=caught[side] == 0, points=points, empty=n == 0)
        gone = {l[7]: l[6] for l in taken[0] + taken[1]}
        for swarm in gone.values():
            if swarm:
                swarm[7] -= 1
        self.lanterns = [l for l in self.lanterns if l[7] not in gone]
        for side in (0, 1):
            if caught[side] is not None:
                self._cut(dragons[1 - side], caught[side], loops[side])
        for side in (0, 1):
            if loops[side]:
                dragons[side].silk = FLOOR
        for d in dragons:
            d._drop_tail()

        if self.film is not None:
            self.film["frames"].append({
                "t": self.time, "score": list(self.score), "l": [[l[7], l[0], l[1], l[4] <= now] for l in self.lanterns],
                "d": [{"x": d.body[-1][0], "y": d.body[-1][1], "c": d.dx, "s": d.dy, "len": d.silk, "boost": d.boost,
                       "safe": max(0, d.safe_until - now) / HZ} for d in dragons]})

    def state(self, side):
        """What a player sees, as plain numbers. Side 1 sees the sky turned by half a turn."""
        z, now = 1.0 if side == 0 else -1.0, self.step
        me, rival = ({"head": [z * d.body[-1][0], z * d.body[-1][1]], "dir": [z * d.dx, z * d.dy], "silk": d.silk,
                      "safe": max(0, d.safe_until - now) / HZ, "body": [[z * x, z * y] for x, y, _ in reversed(d.body)]}
                     for d in (self.dragons[side], self.dragons[1 - side]))
        return {
            "time": self.time,
            "score": [self.score[side], self.score[1 - side]],
            "me": me,
            "rival": rival,
            "lanterns": [[z * x, z * y, z * vx, z * vy, max(0, lit - now) / HZ, (out - now) / HZ]     # lit in, seconds left
                         for x, y, vx, vy, lit, out, _, _ in self.lanterns],
            "swarms": [[z * x, z * y, z * vx, z * vy, radius, n, max(0, lit - now) / HZ, (out - now) / HZ]
                       for x, y, vx, vy, lit, out, radius, n in self.swarms if n],
        }


def from_state(state):
    """A game that goes on from what a player sees; he is side 0. No new swarm will come."""
    game = Game(0)
    game._seeds, game._ids = None, itertools.count()
    game.step, game.score = round(state["time"] * HZ), list(state["score"])
    now = game.step
    for d, seen in zip(game.dragons, (state["me"], state["rival"])):
        points = seen["body"][::-1]
        steps = [0.0] + [_far(*p, *q) for p, q in zip(points, points[1:])]
        d.body = [[x, y, flown] for (x, y), flown in zip(points, itertools.accumulate(steps))]
        (d.dx, d.dy), d.silk, d.safe_until = seen["dir"], seen["silk"], now + round(seen["safe"] * HZ)
    game.swarms = [[x, y, vx, vy, now + round(lit_in * HZ), now + round(left * HZ), radius, n]
                   for x, y, vx, vy, radius, n, lit_in, left in state["swarms"]]
    by_speed = {(w[2], w[3]): w for w in game.swarms}       # the lanterns of a swarm drift exactly as it does
    game.lanterns = [[x, y, vx, vy, now + round(lit_in * HZ), now + round(left * HZ), by_speed.get((vx, vy)), next(game._ids)]
                     for x, y, vx, vy, lit_in, left in state["lanterns"]]
    return game


def play(agent0, agent1, seed=None, film=False):
    """A whole match. Returns the finished game: game.score, game.winner (and game.film)."""
    game = Game(seed, film)
    while not game.over:
        game.tick(agent0.act(game.state(0)), agent1.act(game.state(1)))
    return game
