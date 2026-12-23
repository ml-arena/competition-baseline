"""Match Point: the rules, the file that referees the matches on ML-Arena. It needs only numpy.

Two wooden fencers on a desk, two matches, one flame. Only the fire scores.

    match = play(MyAgent(), Agent())             # a whole match between two objects with act(see), as on the platform
    duel = Duel(1000)                            # 1,000 points at once, to train or to test; on a GPU: Duel(1000, torch, "cuda")
    see = duel.see()                             # (1000, 2, 22): what each fencer sees, the columns of SEE
    won, how = duel.step(orders)                 # orders (1000, 2, 4): feet, reach, height, angle of each fencer

Centimetres, degrees, seconds. Every fencer sees itself on the left and fences to the right.
"""
import math

import numpy as np

TICK, STEPS = 1 / 30, 8                          # agents answer 30 times a second; between two answers the world moves 8 times
DESK, NEAR = 70.0, 20.0                          # the desk ends at -70 and 70; the bodies stay 20 apart
MATCH, GRIP, BURN = 16.0, 2.0, 9.0               # a match; what the fingers hold of it; the seconds the fire needs to reach them
BODY, LOW, TOP = 3.0, 5.0, 28.0                  # the wood that counts: 3 on each side of the body's axis, between these heights
REACH, HEIGHT, ANGLE = (4.0, 14.0), (10.0, 28.0), (-75.0, 75.0)   # the hand: in front of the body, above the desk; the match: 0 is level
RUN, BACK, PUSH, PULL = 21.0, 16.0, 42.0, 35.0   # the feet: top speeds forward and back, accelerations forward and back
HAND, HAND_TOP, SPIN, SPIN_TOP = 88.0, 39.0, 800.0, 290.0         # accelerations and top speeds: of the hand, of the match's angle
LATE = 7                                         # ticks: a fencer sees its rival as it was 0.23 s ago
FLAME = 4.0                                      # a burning match crossed this near its tip loses its flame to the other
KNOCK, NUMB, APART = 170.0, 0.25, 0.1            # a match knocked aside: its speed, how long the hand is numb; matches apart this long clash anew
SHOVE = 720.0                                    # degrees per second: the fastest that a match in contact is pushed out of the way
POINTS = 10                                      # the points that win a match

X, V, R, VR, H, VH, A, VA, M, N = range(10)      # a fencer: feet, reach, height, angle, each with its speed; length of the match; seconds of numb hand
SEE = ("x v reach v_reach height v_height angle v_angle match numb gap r_v r_reach r_v_reach r_height r_v_height r_angle r_v_angle "
       "r_match r_numb fire apart").split()
START = {X: (-42.0, -28.0), R: (4.0, 10.0), H: (13.0, 25.0), A: (-40.0, 60.0)}    # a point starts anywhere in there, both fencers alike
TOUCHED, BURNT, FELL = 1, 2, 3                   # how a point ends


def move(xp, F, fire, apart, orders):
    """One tick, without memory and without chance. F: the ten values of each fencer; fire: 0. or 1., whose match burns; apart: seconds
    since the matches touched; orders: four values for each fencer. A value is a float (xp = Floats), or an array with one item per
    point (xp = numpy, torch, jax.numpy). Returns the new F, fire, apart, then: won, 1 (fencer 0 scores), -1 (fencer 1) or 0; how;
    and the clash of this tick: [0 none, 1 knocked aside, 2 and its flame jumped; who was knocked; how far from each hand]."""
    pick, dt, rad = xp.where, TICK / STEPS, math.pi / 180
    none, one = fire * 0, fire * 0 + 1
    F, won, how, clash, wish = [list(f) for f in F], none, none, [none] * 4, []

    def lines():
        """The two matches, seen from the hand of fencer 0: their angles, the other hand, the stretch of desk below both (from, to), how much
        higher the match of fencer 0 is at its two ends, and which is on top there: 1 fencer 0's, -1 fencer 1's, 0 none (they cross, or none)."""
        P, Q = F
        p, q, gap, rise = P[A] * rad, Q[A] * rad, -(P[X] + Q[X]) - P[R] - Q[R], Q[H] - P[H]
        near, far = xp.clip(gap - Q[M] * xp.cos(q), 0, 99), xp.minimum(gap, P[M] * xp.cos(p))
        i, j = (x * xp.tan(p) - rise - (gap - x) * xp.tan(q) for x in (near, far))
        return p, q, gap, rise, near, far, i, j, pick((far > near) & (i * j > 0), xp.sign(i), none)

    def beside(a, m, other, length, high, gap):
        """Seen from a hand, with its match at the angle a: the angles that lay it under and over the other match, whose hand is gap away and high above."""
        ux, uy = -xp.cos(other), xp.sin(other)
        b = gap * ux + high * uy
        d = xp.sqrt(xp.clip(b * b - gap * gap - high * high + m * m, 0, 9999))
        length = xp.minimum(length, xp.clip(gap, 0, 99) / -ux)                          # only what is in front of the hand
        ends = [xp.minimum(xp.clip(e, 0, 99), length) for e in (-b - d, d - b)]
        ends = [xp.arctan2(high + e * uy, gap + e * ux) for e in ends]
        return xp.minimum(*ends) - 0.004, xp.maximum(*ends) + 0.004

    def servo(p, v, goal, push, top):            # towards its goal as fast as the limits allow, braking in time
        gap = goal - p
        best = xp.sign(gap) * xp.clip(xp.sqrt(1.6 * push * xp.abs(gap)), 0, top)
        v = v + xp.clip(best - v, -push * dt, push * dt)
        return p + v * dt, v

    for feet, *rest in orders:
        feet = xp.clip(feet, -1, 1)
        wish.append((feet * pick(feet > 0, RUN * one, BACK * one), *(xp.clip(o, *limits) for o, limits in zip(rest, (REACH, HEIGHT, ANGLE)))))

    for _ in range(STEPS):
        live, floor, top = won == 0, [], lines()[-1]
        for k in (0, 1):
            x, v, r, vr, h, vh, a, va, m, numb = F[k]
            v = v + xp.clip(wish[k][0] - v, -dt * pick(wish[k][0] > v, PUSH * one, PULL * one), dt * PUSH * one)
            r, vr = servo(r, vr, wish[k][1], HAND, HAND_TOP)
            h, vh = servo(h, vh, wish[k][2], HAND, HAND_TOP)
            steered, faster = servo(a, va, wish[k][3], SPIN, SPIN_TOP)
            slower = va * (1 - 4 * dt)           # a numb hand lets the match swing
            a, va = pick(numb > 0, a + slower * dt, steered), pick(numb > 0, slower, faster)
            low = xp.maximum(ANGLE[0] * one, -xp.arcsin(xp.clip((h - 0.5) / m, 0, 1)) / rad)       # the desk stops a match
            va = pick((a < low) | (a > ANGLE[1]), none, va)
            F[k] = [x + v * dt, v, r, vr, h, vh, xp.clip(xp.maximum(a, low), -90, ANGLE[1]), va, m, xp.clip(numb - dt, 0.0, 9.0)]
            floor.append(low * rad)
        P, Q = F
        push = xp.clip(NEAR + P[X] + Q[X], 0, 99)
        for f in F:
            f[X], f[V] = f[X] - push / 2, pick(push > 1e-4, xp.clip(f[V], -99.0, 0.0), f[V])

        # Do the matches meet? They cross, or the one on top has just gone under the other. s and t: how far from the hands of fencers 0 and 1.
        p, q, gap, rise, near, far, i, j, now = lines()
        burning = fire > 0.5                     # True: fencer 1's
        through = now * top < 0                  # held parallel, they meet all along: at the flame too
        cross = (far > near) & (i * j <= 0) | through
        x = pick(through, pick(burning, near, far), near + (far - near) * i / pick(i == j, one, i - j))
        s, t = x / xp.cos(p), (gap - x) / xp.cos(q)
        # One of the two gives way: a burning match crossed in its flame, else the one crossed nearer its tip.
        lit = pick(burning, Q[M] - t, P[M] - s) < FLAME
        weak = pick(lit, burning, s * Q[M] < t * P[M])                                   # True: fencer 1's
        # It goes to the nearer side of the other, or back where it came from if it went through. Without room there (the desk, the range
        # of the angle) the other one goes, if it can.
        below, above = beside(p, P[M], q, Q[M], rise, gap)
        under, over = beside(q, Q[M], p, P[M], -rise, gap)
        up = [pick(through, top > 0, above - p < p - below), pick(through, top < 0, over - q < q - under)]
        room = [pick(up[0], above < ANGLE[1] * rad, below > floor[0]), pick(up[1], over < ANGLE[1] * rad, under > floor[1])]
        gives = weak == pick(weak, room[1], room[0])                                     # True: fencer 1's
        moved, shove = cross & pick(gives, room[1], room[0]), pick(through, 180 * one, SHOVE * dt * one)
        fresh = cross & (apart >= APART) & live
        for k, angle in enumerate((pick(up[0], above, below), pick(up[1], over, under))):
            side, mine, a, va = pick(up[k], one, -one), moved & (gives == k), F[k][A], F[k][VA]
            F[k][A] = pick(mine, a + xp.maximum(-shove, xp.minimum(angle / rad - a, shove)), a)
            F[k][VA] = pick(mine, side * pick(fresh & (weak == k), KNOCK * one, xp.clip(side * va, 0, 9999)), pick(fresh, 0.6 * va, va))
            F[k][N] = pick(fresh & (weak == k), NUMB * one, F[k][N])
        steal = fresh & lit                      # the flame jumps
        clash = [pick(fresh, new, old) for new, old in zip((one + steal, one * weak, s, t), clash)]
        fire, apart = pick(steal, one - fire, fire), pick(cross, none, apart + dt)

        # The burning match gets shorter; its tip is the fire.
        for k in (0, 1):
            F[k][M] = F[k][M] - (MATCH - GRIP) / BURN * dt * (fire if k else one - fire)
        r, h, a, m = (pick(fire > 0.5, Q[i], P[i]) for i in (R, H, A, M))
        tip, z = r + m * xp.cos(a * rad) + P[X] + Q[X], h + m * xp.sin(a * rad)          # past the rival's axis; above the desk
        touch, burnt = (tip > -BODY) & (tip < BODY) & (z > LOW) & (z < TOP), m <= GRIP
        holder, out = one - 2 * fire, [f[X] < -DESK for f in F]
        fell = pick(out[0] & out[1], -holder, one * out[1] - one * out[0])
        now = pick(touch, holder, pick(burnt, -holder, fell))
        how = pick(live, pick(touch, TOUCHED * one, pick(burnt, BURNT * one, FELL * one * (fell != 0))), how)
        won = pick(live, now, won)
    return F, fire, apart, won, how, clash


def eyes(xp, me, rival, fire, apart):
    """What a fencer sees, in the order of SEE. rival: as it was LATE ticks ago; fire: 1. if my match burns."""
    return [*me, -(me[X] + rival[X]), *rival[1:], fire, xp.clip(apart, 0.0, 1.0)]


class Floats:
    """What `move` needs of numpy, for plain numbers: a single point runs ten times faster than with arrays."""
    where = staticmethod(lambda c, a, b: a if c else b)
    clip = staticmethod(lambda a, low, high: low if a < low else high if a > high else a)
    sign = staticmethod(lambda a: (a > 0) - (a < 0))
    minimum, maximum, abs = min, max, abs
    sqrt, sin, cos, tan, arcsin, arctan2 = math.sqrt, math.sin, math.cos, math.tan, math.asin, math.atan2


class Match:
    """One match, point after point, as the platform runs it. film keeps what the replay draws."""

    def __init__(self, seed=None, film=False):
        self.random, self.film = np.random.default_rng(seed), film
        self.score, self.steals, self.points, self.over = [0, 0], [0, 0], [], False
        self.first = int(self.random.integers(2))               # who has the flame first; then each in turn
        self._start()

    def _start(self):
        pose = [0.0] * 10
        pose[M] = MATCH
        for i, (low, high) in START.items():
            pose[i] = low + (high - low) * self.random.random()
        self.F = [pose, list(pose)]
        self.fire, self.apart, self.ticks, self.past = float(self.first), 9.0, 0, [self.F] * (LATE + 1)
        self.points.append({"first": self.first, "F": [self.F], "fire": [self.fire], "clash": [[0.0] * 4]})

    def see(self, k):
        """What the agent of fencer k receives in act."""
        seen = dict(zip(SEE, eyes(Floats, self.F[k], self.past[0][1 - k], self.fire if k else 1 - self.fire, self.apart)))
        return {**seen, "time": self.ticks * TICK, "score": [self.score[k], self.score[1 - k]]}

    def tick(self, orders):
        """orders: [feet, reach, height, angle] of fencer 0, then of fencer 1. True when it ends a point."""
        orders = [[float(value) for value in order] for order in orders]
        self.F, self.fire, self.apart, won, how, clash = move(Floats, self.F, self.fire, self.apart, orders)
        self.past, self.ticks, point = self.past[1:] + [self.F], self.ticks + 1, self.points[-1]
        if self.film:
            for key, value in (("F", self.F), ("fire", self.fire), ("clash", clash)):
                point[key].append(value)
        if clash[0] == 2:
            self.steals[int(self.fire)] += 1
        if won:
            winner = 0 if won > 0 else 1
            self.score[winner] += 1
            point.update(winner=winner, how=int(how), score=list(self.score), ticks=self.ticks)
            self.first, self.over = 1 - self.first, max(self.score) >= POINTS
            if not self.over:
                self._start()
        return bool(won)


def play(left, right, seed=None, film=False):
    """A match between two agents, without the platform's clock. An answer that loses the match there is an error here."""
    match = Match(seed, film)
    while not match.over:
        orders = [left.act(match.see(0)), right.act(match.see(1))]
        for order in orders:
            if not isinstance(order, (list, tuple, np.ndarray)) or np.shape(order) != (4,) or not all(map(math.isfinite, order)):
                raise ValueError(f"act must return four finite numbers [feet, reach, height, angle], not {order!r}")
        match.tick(orders)
    return match


class Duel:
    """n points at the same time, with numpy or torch. A finished point goes on until reset(where, fire) starts a new one in its place."""

    def __init__(self, n=1, xp=np, device=None, seed=None, compiled=None):
        self.n, self.xp, self.device, self.advance = n, xp, device, compiled or advance
        self.random = np.random.default_rng(seed)
        self.S, self.past = self._zeros(n, 2, 10), self._zeros(n, LATE + 1, 2, 10)
        self.fire, self.apart, self.time = self._zeros(n), self._zeros(n), self._zeros(n)
        self.reset(self.time == 0, (self._draw() < 0.5) + self._zeros(n))

    def _zeros(self, *shape):
        return np.zeros(shape) if self.xp is np else self.xp.zeros(shape, device=self.device)

    def _draw(self):
        return self.random.random(self.n) if self.xp is np else self.xp.rand(self.n, device=self.device)

    def reset(self, where, fire):
        """A new point where `where` is true. fire (n,): 0. or 1., the fencer whose match burns first."""
        S = self._zeros(self.n, 2, 10)
        S[..., M] = MATCH
        for i, (low, high) in START.items():
            S[..., i] = (low + (high - low) * self._draw())[:, None]
        new = lambda a, b: self.xp.where(where.reshape((-1,) + (1,) * (b.ndim - 1)), a, b)
        self.S, self.fire, self.time = new(S, self.S), new(fire, self.fire), new(0 * self.time, self.time)
        self.apart, self.past = new(0 * self.apart + 9, self.apart), new(0 * self.past + S[:, None], self.past)

    def see(self):
        """(n, 2, 22): the columns of SEE, for each fencer."""
        S, past = self.S, self.past[:, 0]
        return self.xp.stack([self.xp.stack(eyes(self.xp, [S[:, k, i] for i in range(10)], [past[:, 1 - k, i] for i in range(10)],
                                                 self.fire if k else 1 - self.fire, self.apart), -1) for k in (0, 1)], 1)

    def step(self, orders):
        """One tick. Returns won (n,): 1 if fencer 0 scores, -1 if fencer 1 does, 0 while they fence; and how (n,)."""
        self.S, self.fire, self.apart, won, how, self.clash = self.advance(self.xp, self.S, self.fire, self.apart, orders)
        self.past, self.time = self.xp.concatenate([self.past[:, 1:], self.S[:, None]], 1), self.time + TICK
        return won, how


def advance(xp, S, fire, apart, orders):
    """`move` on arrays: S (n, 2, 10), fire (n,), apart (n,), orders (n, 2, 4). A pure function: torch.compile and jax.jit take it."""
    F, fire, apart, won, how, clash = move(xp, [[S[:, k, i] for i in range(10)] for k in (0, 1)], fire, apart,
                                           [[orders[:, k, i] for i in range(4)] for k in (0, 1)])
    return xp.stack([xp.stack(f, -1) for f in F], 1), fire, apart, won, how, xp.stack(clash, 1)
