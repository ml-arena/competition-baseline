"""Tipping Point: the rules and the physics of the plate, exactly as played on ML-Arena. numpy and the standard library.

    simulate(state, mine, theirs)      what would happen: n pairs of throws at once, seen by you
    check_throw(state, reply)          your reply as the referee reads it, or a ValueError that says what is wrong
    Game(seed)                         one game: .state(side), .play(throw0, throw1), .over, .round, .scores
    play([agent0, agent1], seed)       a whole match between two objects with a throw(state) method

Metres, seconds, kilograms, degrees. In your view you throw from the bottom edge (y = -9) upwards, and the rival from the
top. The rival's view is yours after a half turn: they too throw from y = -9 upwards.
"""
import math
import random
import time

import numpy as np

RADIUS = 10.0                               # the plate, balanced on its centre
STONES = {"light": (1, .45), "medium": (2, .60), "heavy": (4, .80)}     # mass, radius
HAND = {"light": 3, "medium": 3, "heavy": 2}
BOULDER = (3, .70)                          # neutral stones, two pairs symmetric by a half turn
STIFFNESS = 7.5                             # the plate leans by sum(mass * position) / STIFFNESS degrees ...
MAX_TILT = 18.0                             # ... up to this
SWING = 2.0                                 # how fast it gets there (critically damped, rad/s)
STATIC, SLIDING = .17, .12                  # friction: a resting stone lets go when the slope passes STATIC (9.7 degrees)
BOUNCE, SOFT = .8, .3                       # restitution of a shock, none below SOFT m/s
LINE, WIDE = 9.0, 4.0                       # you throw from y = -LINE, x between -WIDE and WIDE
SLOWEST, FASTEST = 1.0, 8.0                 # speed of a throw
ROUNDS, GAMES, CLOCK = 8, 5, 60.0           # throws in a game, games in a match, seconds to think in a match
LONGEST = 20.0                              # a round stops after this long, whatever still moves
STEP = 1 / 25                               # of the physics
KINDS = tuple(STONES)

_G, _DEG = 9.81, .017453292519943295
_LET_GO = STATIC / _DEG                     # the slope that starts a resting stone, in degrees
_MASS = np.array([STONES[k][0] for k in KINDS] + [0.0])                 # the last one: no throw
_SIZE = np.array([STONES[k][1] for k in KINDS] + [0.1])
_SKIN = 1.5                                 # pairs of stones closer than this are watched for a contact


# Everything below works on arrays [stone, simulation]. Stones come in pairs of slots (2k, 2k + 1) that a half turn swaps:
# the boulders first, then the two throws of each round. Every sum and every contact is taken in an order that the swap
# leaves alone, so both players get the same numbers to the last bit.

def _add(a):
    return np.add.accumulate(a[::2] + a[1::2])[-1]          # row after row; np.add.reduce changes its order for a batch of 1


def _swing(mass, x, y, tx, ty, wx, wy):
    """A step of the plate: the lean it goes to, its lean and its speed."""
    qx, qy = _add(mass * x) / STIFFNESS, _add(mass * y) / STIFFNESS
    cap = MAX_TILT / np.maximum(np.sqrt(qx * qx + qy * qy), MAX_TILT)
    qx, qy = qx * cap, qy * cap
    wx = wx + STEP * (SWING * SWING * (qx - tx) - 2 * SWING * wx)
    wy = wy + STEP * (SWING * SWING * (qy - ty) - 2 * SWING * wy)
    return qx, qy, tx + STEP * wx, ty + STEP * wy, wx, wy


def _launch(x, y, size, mass, vx, vy, throws, side):
    """Put a throw of `side` in the slot -2 + side. A taken place moves the start to the nearest free one on the line."""
    k, sign = len(x) - 2 + side, 1 - 2 * side
    kind = throws[:, 0].astype(int)
    start = throws[:, 1].copy()
    mass[k], size[k] = _MASS[kind], _SIZE[kind]
    ox, oy = sign * x[:-2], sign * y[:-2]
    reach = (size[:-2] + size[k]) ** 2 - (oy + LINE) ** 2
    blocked = np.nonzero(((ox - start) ** 2 < reach).any(0) & (kind >= 0))[0]
    lost = kind < 0
    for s in blocked:
        near = reach[:, s] > 0
        c, half = ox[near, s], np.sqrt(reach[near, s]) + 1e-6
        ends = np.concatenate([c + half, c - half])
        ends = ends[(np.abs(ends) <= WIDE) & (np.abs(ends[:, None] - c) >= half - 1e-9).all(1)]
        if len(ends):
            start[s] = ends[np.argmin(np.abs(ends - start[s]))]
        else:
            lost[s] = True                  # no room at all on the line: the stone is lost
    dx, dy = throws[:, 2] - start, throws[:, 3] + LINE
    d = np.sqrt(dx * dx + dy * dy)
    far = d > 1e-9                          # an aim on the start itself gives no direction: straight ahead
    dx, dy, d = np.where(far, dx, 0.0), np.where(far, dy, 1.0), np.where(far, d, 1.0)
    x[k], y[k] = sign * start, -sign * LINE
    vx[k], vy[k] = sign * throws[:, 4] * dx / d, sign * throws[:, 4] * dy / d
    x[k, lost], vx[k, lost], vy[k, lost], mass[k, lost] = 1e3 * (k + 1), 0.0, 0.0, 0.0


def _collide(x, y, vx, vy, mass, size, a, b, stage, sim, hits):
    """Shocks between the overlapping stones a and b (flat indexes): taken back to the contact, bounced, moved on."""
    deep = np.zeros(x.shape[1], bool)
    # one stone can touch several others: the contacts of one simulation are solved stage by stage
    key = sim * 64 + stage
    order = np.argsort(key, kind="stable")
    a, b, sim, key = a[order], b[order], sim[order], key[order]
    new = np.ones((2, len(a)), bool)
    new[0, 1:], new[1, 1:] = sim[1:] != sim[:-1], key[1:] != key[:-1]
    rank = np.cumsum(new[1])
    rank -= rank[new[0]][np.cumsum(new[0]) - 1]
    x, y, vx, vy, mass, size = (v.reshape(-1) for v in (x, y, vx, vy, mass, size))
    for r in range(rank.max() + 1):
        w = np.nonzero(rank == r)[0]
        i, j = a[w], b[w]
        dx, dy = x[j] - x[i], y[j] - y[i]
        ux, uy = vx[j] - vx[i], vy[j] - vy[i]
        q, u2, du = size[i] + size[j], ux * ux + uy * uy, dx * ux + dy * uy
        back = (du + np.sqrt(np.maximum(du * du + u2 * (q * q - dx * dx - dy * dy), 0.0))) / np.maximum(u2, 1e-12)
        back *= (back > 0) & (back <= STEP)         # more than a step ago: they were already touching
        dx, dy = dx - back * ux, dy - back * uy
        d = np.maximum(np.sqrt(dx * dx + dy * dy), 1e-9)
        dx, dy = dx / d, dy / d
        closing = np.maximum(-(ux * dx + uy * dy), 0.0)
        mi, mj = 1 / mass[i], 1 / mass[j]
        hit = (1 + np.where(closing > SOFT, BOUNCE, 0.0)) * closing / (mi + mj)
        gap = np.maximum(q - d, 0.0)
        push = gap / (mi + mj)
        for v, p, n in ((vx, x, dx), (vy, y, dy)):
            ki, kj = hit * mi * n, hit * mj * n
            v[i] -= ki
            v[j] += kj
            p[i] -= back * ki + push * mi * n
            p[j] += back * kj + push * mj * n
        deep[sim[w[gap > 1e-3]]] = True
        if hits is not None:
            hits.extend((float(back[c]), int(i[c]), int(j[c]), float(hit[c])) for c in range(len(w)) if hit[c] > .05)
    return deep


def _roll(slots, x, y, vx, vy, mass, size, tx, ty, film=None):
    """Run n rounds to their end. Returns x, y (nan: fallen) and the lean of the plate."""
    k, n = x.shape
    end_x, end_y, end_tx, end_ty = np.full((k, n), np.nan), np.full((k, n), np.nan), np.empty(n), np.empty(n)
    wx, wy = np.zeros(n), np.zeros(n)
    first, second = np.triu_indices(k, 1)
    stages = np.asarray(slots)[first] ^ np.asarray(slots)[second]
    far = 1e3 * np.arange(1, k + 1)[:, None]
    column = np.arange(n)
    x0, y0 = np.full((k, n), 1e6), np.zeros((k, n))     # where the stones were when their pairs were last listed
    pair = where = np.empty(0, int)
    pull, drag = _G * _DEG * STEP, SLIDING * _G * STEP
    if film is not None:
        film["track"].append((tx[0], ty[0], x[:, 0].copy(), y[:, 0].copy(), mass[:, 0] > 0))
    for step in range(1, round(LONGEST / STEP) + 1):
        qx, qy, tx, ty, wx, wy = _swing(mass, x, y, tx, ty, wx, wy)
        slope = np.sqrt(tx * tx + ty * ty)
        # the stones slide
        awake = (mass > 0) & ((vx * vx + vy * vy > 0) | (slope >= _LET_GO))
        vx += awake * (pull * tx)
        vy += awake * (pull * ty)
        keep = 1 - drag / np.maximum(np.sqrt(vx * vx + vy * vy), drag)
        vx *= keep
        vy *= keep
        x += STEP * vx
        y += STEP * vy
        # they collide
        dx, dy = x - x0, y - y0
        stale = (dx * dx + dy * dy).max(0) > (_SKIN / 2) ** 2
        if stale.any():
            s = np.nonzero(stale)[0]
            xs, ys, zs = x[:, s], y[:, s], size[:, s] + _SKIN / 2
            dx, dy, q = xs[first] - xs[second], ys[first] - ys[second], zs[first] + zs[second]
            p, c = np.nonzero(dx * dx + dy * dy < q * q)
            old = ~stale[where]
            pair, where = np.concatenate([pair[old], p]), np.concatenate([where[old], s[c]])
            x0[:, s], y0[:, s] = xs, ys
            m = x.shape[1]
            a, b = first[pair] * m + where, second[pair] * m + where
            q2 = (size.reshape(-1)[a] + size.reshape(-1)[b]) ** 2
        fx, fy = x.reshape(-1), y.reshape(-1)
        fu, fv = vx.reshape(-1), vy.reshape(-1)
        dx, dy, ux, uy = fx[a] - fx[b], fy[a] - fy[b], fu[a] - fu[b], fv[a] - fv[b]
        near = np.minimum(np.maximum((dx * ux + dy * uy) / np.maximum(ux * ux + uy * uy, 1e-12), 0.0), STEP)
        dx, dy = dx - near * ux, dy - near * uy     # at their closest during the step
        c = np.nonzero(dx * dx + dy * dy < q2)[0]
        deep = np.False_
        if len(c):
            hits = None if film is None else []
            deep = _collide(x, y, vx, vy, mass, size, a[c], b[c], stages[pair[c]], where[c], hits)
            if hits:
                film["hits"] += [(step * STEP - t, i, j, p) for t, i, j, p in hits]
        # they fall
        gone = (x * x + y * y > RADIUS * RADIUS) & (mass > 0)
        if gone.any():
            if film is not None:
                film["falls"] += [(step * STEP, i, x[i, 0], y[i, 0], vx[i, 0], vy[i, 0]) for i in np.nonzero(gone[:, 0])[0]]
            mass[gone] = vx[gone] = vy[gone] = 0.0
            x[gone] = np.broadcast_to(far, x.shape)[gone]
        if film is not None:
            film["track"].append((tx[0], ty[0], x[:, 0].copy(), y[:, 0].copy(), mass[:, 0] > 0))
        # a round is over when no stone moves and the lean, on its way to its target, cannot start one
        if step % 5 == 0:
            steepest = np.sqrt(np.maximum(slope * slope, qx * qx + qy * qy)) + np.sqrt(wx * wx + wy * wy) / (2.7 * SWING)
            done = ~((vx != 0) | (vy != 0)).any(0) & (steepest < _LET_GO) & ~deep & ~gone.any(0)
            if done.any():
                s, to = np.nonzero(done)[0], column[done]
                on = mass[:, s] > 0
                end_x[:, to], end_y[:, to] = np.where(on, x[:, s], np.nan), np.where(on, y[:, s], np.nan)
                qx, qy = _add(mass[:, s] * x[:, s]) / STIFFNESS, _add(mass[:, s] * y[:, s]) / STIFFNESS
                end_tx[to], end_ty[to] = qx, qy
                s = ~done
                column = column[s]
                if not len(column):
                    break
                # in C order, or the flat views of the next step would be copies
                x, y, vx, vy, mass, size, x0, y0 = (np.ascontiguousarray(v[:, s])
                                                    for v in (x, y, vx, vy, mass, size, x0, y0))
                tx, ty, wx, wy = tx[s], ty[s], wx[s], wy[s]
                old, new = s[where], np.cumsum(s) - 1
                pair, where, q2 = pair[old], new[where[old]], q2[old]
                m = x.shape[1]
                a, b = first[pair] * m + where, second[pair] * m + where
    else:                                   # time is up: they stay where they are
        end_x[:, column], end_y[:, column] = np.where(mass > 0, x, np.nan), np.where(mass > 0, y, np.nan)
        end_tx[column], end_ty[column] = tx, ty
        film = None
    if film is not None:                    # the round is decided: the film also shows the plate settle
        while np.abs(qx - tx) + np.abs(qy - ty) + np.abs(wx) + np.abs(wy) >= .4:
            qx, qy, tx, ty, wx, wy = _swing(mass, x, y, tx, ty, wx, wy)
            film["track"].append((tx[0], ty[0], x[:, 0].copy(), y[:, 0].copy(), mass[:, 0] > 0))
    return tuple(np.round(v, 4) + 0.0 for v in (end_x, end_y, end_tx, end_ty))


def _round(stones, tilt, mine, theirs, film=None):
    """stones: (slot, mass, size, x, y) of the stones on the plate. Rests [stone, simulation] of slots, x, y and the lean."""
    n = len(mine)
    slots = sorted({s for stone in stones for s in (stone[0] & ~1, stone[0] | 1)})
    k = len(slots) + 2
    x, y, vx, vy, mass, size = np.zeros((6, k, n))
    size += .1
    x += 1e3 * np.arange(1, k + 1)[:, None]
    for slot, m, r, sx, sy in stones:
        i = slots.index(slot)
        mass[i], size[i], x[i], y[i] = m, r, sx, sy
    slots += [32, 33]                       # the two throws
    _launch(x, y, size, mass, vx, vy, mine, 0)
    _launch(x, y, size, mass, vx, vy, theirs, 1)
    kinds = mass[-2:].copy()
    return slots, kinds, _roll(slots, x, y, vx, vy, mass, size, np.full(n, float(tilt[0])), np.full(n, float(tilt[1])), film)


def _pay(mass, x, y):
    """mass * distance / RADIUS of stones [stone, simulation]; a fallen one (nan) pays nothing."""
    return np.add.accumulate(np.nan_to_num(mass * np.sqrt(x * x + y * y)) / RADIUS)[-1]


def as_rows(throws):
    """Throws as `simulate` takes them: one row [kind 0 light, 1 medium, 2 heavy, start x, aim x, aim y, speed] each."""
    return np.array([[KINDS.index(t["stone"]), t["x"], *t["aim"], t["speed"]] for t in throws], float)


def simulate(state, mine, theirs=None):
    """What n pairs of throws would do now: rows [kind, x, aim x, aim y, speed], see `as_rows`. No throw: kind -1.

    Each player's rows are in their own view: `theirs` too is thrown from y = -9 upwards. `rests` is in yours.
    Returns gains (n, 2), what this round pays you and the rival, and rests (n, stones, 2): where state["stones"], then your
    stone and the rival's end up; nan for a stone that is not on the plate. Exactly what the referee would compute.
    """
    mine = np.asarray(mine, float)
    theirs = np.full((len(mine), 5), -1.0) if theirs is None else np.asarray(theirs, float)
    stones = [(s["id"], s["mass"], s["radius"], s["x"], s["y"]) for s in state["stones"]]
    slots, thrown, (x, y, _, _) = _round(stones, state["tilt"], mine, theirs)
    order = [slots.index(s[0]) for s in stones] + [len(slots) - 2, len(slots) - 1]
    x, y = x[order], y[order]
    gains = []
    for side, owner in enumerate(("me", "rival")):
        own = [i for i, s in enumerate(state["stones"]) if s["owner"] == owner]
        mass = np.array([stones[i][1] for i in own] + [0.0])[:, None] * np.ones(len(mine))
        mass[-1] = thrown[side]
        own.append(len(stones) + side)
        gains.append(np.round(_pay(mass, x[own], y[own]), 4))
    return np.stack(gains, 1), np.stack([x.T, y.T], 2)


_NUMBERS = {int, float} | {np.dtype(code).type for code in np.typecodes["AllInteger"] + np.typecodes["Float"]}


def _shown(value):
    """A number or a short string as it is, the rest by its type: to print it could take for ever, or run the agent's code."""
    if type(value) is str and len(value) <= 40:
        return repr(value)
    if type(value) in _NUMBERS and not (type(value) is int and abs(value) > 10 ** 15):
        return str(value)
    return f"a value of type {type(value).__name__[:40]}"


def check_throw(state, reply):
    """The reply as a clean throw, or a ValueError with a message for its author."""
    def number(name, value, low, high):
        if type(value) not in _NUMBERS or not low <= value <= high:
            raise ValueError(f"{name} must be a number from {low:g} to {high:g}, not {_shown(value)}")
        return float(value)

    if type(reply) is not dict or len(reply) != 4 or {k for k in reply if type(k) is str} != {"stone", "x", "aim", "speed"}:
        got = f"a dict with {', '.join(map(_shown, list(reply)[:6])) or 'nothing'}" if type(reply) is dict else _shown(reply)
        raise ValueError(f'a throw is a dict like {{"stone": "heavy", "x": 0.0, "aim": [1.0, 2.5], "speed": 4.2}}, not {got}')
    stone, aim = reply["stone"], reply["aim"]
    if type(aim) is np.ndarray and aim.shape == (2,):       # not another: tolist() of a (10**9, 0) fills the memory
        aim = aim.tolist()
    if type(stone) not in (str, np.str_) or stone not in STONES:
        raise ValueError(f"stone must be one of {', '.join(KINDS)}, not {_shown(stone)}")
    if not state["hand"][stone]:
        raise ValueError(f"no {stone} stone left in your hand")
    if type(aim) not in (list, tuple) or len(aim) != 2:
        raise ValueError(f"aim must be a point [x, y], not {_shown(aim)}")
    return {"stone": str(stone), "x": number("x", reply["x"], -WIDE, WIDE),
            "aim": [number("aim x", aim[0], -100, 100), number("aim y", aim[1], -100, 100)],
            "speed": number("speed", reply["speed"], SLOWEST, FASTEST)}


class Game:
    """One game. `number`, `totals` and `clocks` only fill the state: the match so far and the seconds each player has left."""

    def __init__(self, seed=None, film=False, number=0, totals=(0.0, 0.0), clocks=(CLOCK, CLOCK)):
        self.round, self.scores, self.number = 0, [0.0, 0.0], number
        self.totals, self.clocks = list(totals), list(clocks)
        self.hands, self.tilt = [dict(HAND), dict(HAND)], (0.0, 0.0)
        self.stones = []                    # (slot, mass, radius, x, y) on the plate, in the view of player 0
        self.film = {"stones": [], "rounds": []} if film else None
        draw = random.Random(seed)
        mass, r = BOULDER
        while len(self.stones) < 4:
            x, y = round(draw.uniform(-7, 7), 4), round(draw.uniform(-7, 7), 4)
            if 4 <= x * x + y * y <= 49 and all((x - s[3]) ** 2 + (y - s[4]) ** 2 > (2 * r + .3) ** 2 for s in self.stones):
                k = len(self.stones)
                self.stones += [(k, mass, r, x, y), (k + 1, mass, r, -x, -y)]
        self.kinds = {k: "boulder" for k in range(4)}
        self.names = {k: k for k in range(4)}               # slot -> id in the record
        if film:
            self.film["stones"] = [{"id": k, "owner": -1, "mass": mass, "radius": r} for k in range(4)]
            for side in (0, 1):
                for kind, count in HAND.items():
                    self.film["stones"] += [{"id": len(self.film["stones"]) + c, "owner": side, "mass": STONES[kind][0],
                                             "radius": STONES[kind][1]} for c in range(count)]

    @property
    def over(self):
        return self.round >= ROUNDS

    def state(self, side):
        sign, other = 1 - 2 * side, 1 - side
        stones = []
        for slot, m, r, x, y in sorted((s[0] ^ side, *s[1:]) for s in self.stones):
            owner = "boulder" if slot < 4 else ("me", "rival")[slot & 1]
            stones.append({"id": slot, "owner": owner, "kind": self.kinds[slot ^ side], "mass": m, "radius": r,
                           "x": sign * x + 0.0, "y": sign * y + 0.0})
        return {"game": self.number, "round": self.round, "stones": stones, "tilt": [sign * t + 0.0 for t in self.tilt],
                "hand": dict(self.hands[side]), "rival_hand": dict(self.hands[other]),
                "score": self.scores[side], "rival_score": self.scores[other],
                "total": self.totals[side], "rival_total": self.totals[other], "clock": self.clocks[side]}

    def play(self, throw0, throw1):
        """One round, from two checked throws. Returns what it paid."""
        throws = (throw0, throw1)
        film = {"track": [], "falls": [], "hits": []} if self.film else None
        slots, thrown, (x, y, tx, ty) = _round(self.stones, self.tilt, as_rows([throw0]), as_rows([throw1]), film)
        new = 4 + 2 * self.round
        slots = slots[:-2] + [new, new + 1]
        size = {s[0]: s[1:3] for s in self.stones}
        for side, t in enumerate(throws):
            size[new + side], self.kinds[new + side] = STONES[t["stone"]], t["stone"]
            before = sum(HAND[k] for k in KINDS[:KINDS.index(t["stone"])]) + HAND[t["stone"]] - self.hands[side][t["stone"]]
            self.names[new + side] = 4 + side * sum(HAND.values()) + before
            self.hands[side][t["stone"]] -= 1
        self.stones = [(s, *size[s], float(x[i, 0]), float(y[i, 0])) for i, s in enumerate(slots) if x[i, 0] == x[i, 0]]
        self.tilt = (float(tx[0]), float(ty[0]))
        income = []
        for side in (0, 1):
            own = np.array([s[1:] for s in self.stones if s[0] >= 4 and s[0] & 1 == side] or [[0, 0, 0, 0]], float).T
            income.append(float(np.round(_pay(own[0][:, None], own[2][:, None], own[3][:, None]), 4)[0]))
            self.scores[side] = round(self.scores[side] + income[side], 4)
        if self.film:
            name = [self.names.get(s) for s in slots]
            start = film["track"][0][2][-2:]                # where the throws really started
            self.film["rounds"].append({
                "round": self.round, "hz": round(1 / STEP),
                "throws": [{"id": self.names[new + s], "x": round(float(start[s]), 3),
                            "aim": [(1 - 2 * s) * a + 0.0 for a in t["aim"]], "speed": t["speed"]} for s, t in enumerate(throws)],
                "track": [{"tilt": [round(float(a), 3), round(float(b), 3)],
                           "pos": {str(name[i]): [round(float(px[i]), 3), round(float(py[i]), 3)] for i in np.nonzero(on)[0]}}
                          for a, b, px, py, on in film["track"]],
                "falls": [{"id": name[i], "t": round(t, 3), "pos": [round(float(a), 3), round(float(b), 3)],
                           "vel": [round(float(c), 3), round(float(d), 3)]} for t, i, a, b, c, d in film["falls"]],
                "hits": [{"t": round(t, 3), "a": name[i], "b": name[j], "impulse": round(p, 3)} for t, i, j, p in film["hits"]],
                "income": income, "scores": list(self.scores)})
        self.round += 1
        return income


def play(agents, seed=None, players=("you", "rival"), film=False):
    """A whole match. Returns its record: "totals", "winner" (0, 1 or None) and, with film=True, everything that happened."""
    draw = random.Random(seed)
    totals, clocks, games = [0.0, 0.0], [CLOCK, CLOCK], []
    for number in range(GAMES):
        game = Game(draw.getrandbits(64), film, number, totals, clocks)
        while not game.over:
            throws = []
            for side in (0, 1):
                state, start = game.state(side), time.perf_counter()
                reply = agents[side].throw(state)
                game.clocks[side] -= time.perf_counter() - start
                throws.append(check_throw(game.state(side), reply))     # not `state`: the agent could have changed it
            game.play(*throws)
        clocks = game.clocks
        totals = [round(totals[s] + game.scores[s], 4) for s in (0, 1)]
        games.append({**(game.film or {}), "scores": game.scores})
    winner = None if totals[0] == totals[1] else int(totals[1] > totals[0])
    return {"players": list(players), "games": games, "totals": totals, "clocks": clocks, "ended": None, "winner": winner}
