"""Domino Effect: the rules, the table, and what an agent needs to look ahead. numpy only.

White dominoes stand on a table in lines that meet three by three: a web. 60 of them are missing. In turn, each player picks
an empty hole and puts in a DOMINO, which lets a wave through, or a STONE, which stops it. When no hole is empty, both players
push at the same instant, each at its own start, a crossing of the web. Every tick each wave moves on by one domino, and at a
crossing it goes on into the two other lines. A domino falls once, for the wave that reaches it first; at the same tick, for
the wave of the player who played second. A match is two legs on the same web: starts and first move are swapped. The most
dominoes over the two legs wins.

A web is a dict of arrays:
  lines   (L, 3)  for each line: its crossing at one end, its crossing at the other, its number of places for a domino
  holes   (H, 2)  for each hole: its line, and its place in that line, counted from 0 at the first end
  starts  (2,)    the crossing where the first player pushes, and the second player's
  xy      (C, 2)  where the crossings are on the table, in metres. The end of a spiral is a crossing with one line only.
The state of a leg is `pieces` (H,): EMPTY, DOMINO or STONE for each hole.

  moves(pieces)          every legal move, (hole, piece)
  after(pieces, moves)   the states that these moves lead to
  leads(web, tables)     for many states at once: the first player's dominoes minus the second's, if both pushed now
  fall(web, pieces)      domino by domino: the tick at which each one falls, and for which wave
  new_web(seed)          a new table, drawn as in a match
  view(...)              what an agent receives
  play(a, b, seed)       a whole match between two agents, on your machine
"""
import math
import time

import numpy as np

EMPTY, DOMINO, STONE = 0, 1, 2
HOLES = 60                               # so 30 moves for each player in a leg
CLOCK = 60.0                             # seconds of thinking for a match, for each player
WIDTH, HEIGHT = 2.6, 1.6                 # the table, metres
FAR = 1 << 13                            # later than any arrival; twice this still fits 16 bits


# ---- the rules ----
def moves(pieces):
    """(2 x empty holes, 2): every legal move, a hole and DOMINO or STONE."""
    empty = np.flatnonzero(np.asarray(pieces) == EMPTY)
    return np.stack([np.repeat(empty, 2), np.tile([DOMINO, STONE], len(empty))], 1)


def after(pieces, moves):
    """(len(moves), H): the state after each move."""
    tables = np.repeat(np.asarray(pieces, np.int8)[None], len(moves), 0)
    tables[np.arange(len(moves)), moves[:, 0]] = moves[:, 1]
    return tables


def arrivals(web, tables):
    """(B, C): when a wave gets to each crossing, and which: 2 * tick + 1 for the first player's, 2 * tick for the second's."""
    a, b, n = web["lines"].T
    cost = np.repeat(2 * n[:, None].astype(np.int16), len(tables), 1)       # one row for each line: whole rows are fast to take
    cost[web["holes"][:, 0]] = np.where(tables.T == DOMINO, cost[web["holes"][:, 0]], FAR)
    ends, line = np.concatenate([a, b]), np.tile(np.arange(len(n)), 2)
    order = np.argsort(ends, kind="stable")
    rank = np.arange(len(order)) - np.searchsorted(ends[order], ends[order])
    near = np.zeros((3, len(web["xy"])), int)                   # the crossing at the other end of each of the 3 lines
    way = np.full((3, len(web["xy"])), len(n))                  # and the line; a missing one is a line that is closed
    near[rank, ends[order]], way[rank, ends[order]] = np.concatenate([b, a])[order], line[order]
    cost = np.concatenate([cost, np.full((1, len(tables)), FAR, np.int16)])
    steps = [cost[w] for w in way]
    when = np.full((len(web["xy"]), len(tables)), FAR, np.int16)
    when[web["starts"][0]], when[web["starts"][1]] = 1, 0
    while True:
        new = when
        for k in range(3):
            new = np.minimum(new, when[near[k]] + steps[k])
        if np.array_equal(new, when):
            return when.T
        when = new


def counts(web, tables):
    """(B, 2): the dominoes that fall for the first player and for the second, in each state, if both pushed now."""
    tables = np.atleast_2d(np.asarray(tables, np.int8))
    a, b, n = web["lines"].T.astype(int)
    when = arrivals(web, tables).astype(int)
    from_a, from_b = when[:, a], when[:, b]
    whole = np.ones(from_a.shape, bool)
    whole[:, web["holes"][:, 0]] = tables == DOMINO
    place = np.zeros(len(n), int)
    place[web["holes"][:, 0]] = web["holes"][:, 1]
    left = np.where(whole, np.clip((from_b - from_a + 2 * n + 1) // 4, 0, n), place)        # falls from the first end
    right = np.where(whole, n - left, n - 1 - place)
    left, right = left * (from_a < FAR), right * (from_b < FAR)
    first = (left * (from_a & 1)).sum(1) + (right * (from_b & 1)).sum(1)
    return np.stack([first, left.sum(1) + right.sum(1) - first], 1)


def leads(web, tables):
    """(B,): the first player's dominoes minus the second's, in each state, if both pushed now."""
    c = counts(web, tables)
    return c[:, 0] - c[:, 1]


def fall(web, pieces):
    """What happens to each place of the web, line after line, if both push now: the tick at which its domino falls (-1: it stays
    up, or there is none) and the wave that takes it (0 the first player's, 1 the second's, -1 none). Domino by domino, as said
    in the rules: slow, and the reference for everything above."""
    lines, holes = web["lines"], web["holes"]
    base = np.concatenate([[0], np.cumsum(lines[:, 2])])
    there = np.ones(base[-1], bool)
    there[base[holes[:, 0]] + holes[:, 1]] = np.asarray(pieces) == DOMINO
    next_to = [[] for _ in range(base[-1])]
    around = [[] for _ in web["xy"]]                            # the domino of each line next to a crossing
    for k, (a, b, n) in enumerate(lines):
        for p in range(base[k], base[k + 1] - 1):
            next_to[p].append(p + 1)
            next_to[p + 1].append(p)
        around[a].append(base[k])
        around[b].append(base[k + 1] - 1)
    for group in around:
        for p in group:
            next_to[p] += [q for q in group if q != p]
    tick, wave = np.full(base[-1], -1), np.full(base[-1], -1)
    front = [around[web["starts"][0]], around[web["starts"][1]]]
    now = 0
    while front[0] or front[1]:
        for player in (1, 0):                                   # at the same tick, the second player's wave takes it
            hit = [p for p in dict.fromkeys(front[player]) if there[p] and tick[p] < 0]
            tick[hit], wave[hit] = now, player
            front[player] = [q for p in hit for q in next_to[p]]
        now += 1
    return tick, wave


# ---- the table ----
ARM, STEP, SPIRAL_STEP = 0.019, 0.038, 0.034      # the first domino of a line to its crossing; between two dominoes; in a spiral
NEAREST = 0.026                                   # two dominoes never stand closer: they are 24 mm wide and 7.5 mm thick
MARGIN = 0.20                                     # the crossings; the lines between them bend outwards by up to 0.18


def new_web(seed, cells=34, spirals=11, holes=HOLES, apart=0.45):
    """A new table. `places` (P, 3), only for the eye, is where each domino stands, line after line: x, y, angle."""
    rng = np.random.default_rng(seed)
    while True:
        web = _draw(rng, cells, spirals, holes, apart)
        if web:
            return web


def _cells(rng, n):
    """The table cut into n cells of about the same size (Voronoi cells, relaxed): their corners."""
    low, high = np.array([MARGIN, MARGIN]), np.array([WIDTH - MARGIN, HEIGHT - MARGIN])
    box = [(MARGIN, MARGIN), (WIDTH - MARGIN, MARGIN), (WIDTH - MARGIN, HEIGHT - MARGIN), (MARGIN, HEIGHT - MARGIN)]
    centre = low + rng.random((n, 2)) * (high - low)

    def corners(i):
        shape = box
        for j in np.argsort(np.hypot(*(centre - centre[i]).T))[1:18]:
            middle, way = ((centre[i] + centre[j]) / 2).tolist(), (centre[j] - centre[i]).tolist()
            side = [(x - middle[0]) * way[0] + (y - middle[1]) * way[1] for x, y in shape]
            cut = []
            for k in range(len(shape)):
                p, q, s, t = shape[k], shape[(k + 1) % len(shape)], side[k], side[(k + 1) % len(shape)]
                if s <= 0:
                    cut.append(p)
                if s * t < 0:
                    u = s / (s - t)
                    cut.append((p[0] + u * (q[0] - p[0]), p[1] + u * (q[1] - p[1])))
            shape = cut
        return shape

    for _ in range(3):
        new = []
        for i in range(n):
            x, y = np.array(corners(i)).T
            x2, y2 = np.roll(x, -1), np.roll(y, -1)
            w = x * y2 - x2 * y
            new.append((((x + x2) @ w) / (3 * w.sum()), ((y + y2) @ w) / (3 * w.sum())))
        centre = np.array(new)
    return [corners(i) for i in range(n)]


def _arms(angles):
    """Three directions 120 degrees apart, the closest to the three given ones: that is how three lines meet."""
    order, best = np.argsort(angles), None
    for turn in range(3):
        d = np.array(angles)[order] - (np.arange(3) + turn) * 2 * math.pi / 3
        mean = math.atan2(np.sin(d).sum(), np.cos(d).sum())
        error = (1 - np.cos(d - mean)).sum()
        if best is None or error < best[0]:
            best = error, mean, turn
    arms = np.empty(3)
    arms[order] = best[1] + (np.arange(3) + best[2]) * 2 * math.pi / 3
    return arms


def _curve(p, angle_p, q, angle_q):
    """A smooth line from p, leaving along angle_p, to q, arriving along angle_q."""
    t = np.linspace(0, 1, 64)[:, None]
    pull = 1.05 * np.hypot(*(q - p))
    a, b = pull * np.array([math.cos(angle_p), math.sin(angle_p)]), pull * np.array([math.cos(angle_q), math.sin(angle_q)])
    return (2 * t**3 - 3 * t**2 + 1) * p + (t**3 - 2 * t**2 + t) * a + (3 * t**2 - 2 * t**3) * q + (t**3 - t**2) * b


def _stand(curve, tail, step):
    """Dominoes at equal steps along a curve, the first one ARM after its start, the last one `tail` before its end."""
    along = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(curve, axis=0).T))])
    n = max(2, round((along[-1] - ARM - tail) / step) + 1)
    at = np.linspace(ARM, along[-1] - tail, n)
    x, y = (np.interp(at, along, curve[:, k]) for k in (0, 1))
    dx, dy = (np.interp(at + 1e-3, along, curve[:, k]) - np.interp(at - 1e-3, along, curve[:, k]) for k in (0, 1))
    return np.stack([x, y, np.arctan2(dy, dx)], 1)


def _touch(lines, ways, places, gap, spirals):
    """True when a domino that falls would hit one of another line, away from the crossing they share. In a spiral, one of the last
    `spirals` lines, a wave only goes in; elsewhere it goes both ways."""
    line = np.repeat(np.arange(len(ways)), [len(way) for way in ways])
    end = np.concatenate([[v, v] + [-1] * (len(way) - 4) + [w, w] for (v, w), way in zip(lines, ways)])
    i, j = np.nonzero(gap < 0.068)
    apart = (line[i] != line[j]) & ((end[i] != end[j]) | (end[i] < 0))
    i, j = i[apart], j[apart]
    x, y = (places[j, :2] - places[i, :2]).T
    c, s, turn = np.cos(places[i, 2]), np.sin(places[i, 2]), places[j, 2] - places[i, 2]
    c2, s2, ahead = np.abs(np.cos(turn)), np.abs(np.sin(turn)), x * c + y * s
    along, across = np.abs(ahead) - 0.00375 * c2 - 0.012 * s2, np.abs(y * c - x * s) - 0.012 * c2 - 0.00375 * s2
    falls = (ahead > 0) | (line[i] < len(ways) - spirals)
    return bool((falls & (along < 0.052) & (across < 0.012)).any())         # 24 mm wide, 7.5 mm thick, 48 mm tall


def _draw(rng, n, spirals, holes, apart):
    """One try at a table, or None when it has a flaw (a line too short, two dominoes too close)."""
    nodes, faces = [], []
    for shape in _cells(rng, n):                                # the corners shared by the cells are the crossings
        face = []
        for p in shape:
            near = [i for i, q in enumerate(nodes) if abs(p[0] - q[0]) + abs(p[1] - q[1]) < 1e-6]
            if not near:
                nodes.append(p)
            face.append(near[0] if near else len(nodes) - 1)
        faces.append([v for v, w in zip(face, face[1:] + face[:1]) if v != w])
    beside = [set() for _ in nodes]
    for face in faces:
        for v, w in zip(face, face[1:] + face[:1]):
            beside[v].add(w)
            beside[w].add(v)
    for v, both in enumerate(beside):                           # a corner of the table: one line goes round it
        if len(both) == 2:
            p, q = both
            if q in beside[p]:
                return None
            beside[p] = beside[p] - {v} | {q}
            beside[q] = beside[q] - {v} | {p}
            beside[v] = set()
            faces = [[w for w in face if w != v] for face in faces]
    if any(len(both) not in (0, 3) for both in beside):
        return None
    lines = [(v, w) for v in range(len(nodes)) for w in sorted(beside[v]) if v < w]
    xy = [np.array(p) for p in nodes]

    # the spirals: in the roomiest cells, each hung from the middle of the cell's longest line
    def room(i):
        c = np.mean([xy[v] for v in faces[i]], 0)
        return min(np.hypot(*(c - (xy[v] + xy[w]) / 2)) for v, w in zip(faces[i], faces[i][1:] + faces[i][:1]))

    hung = []
    for i in sorted(range(n), key=room, reverse=True):
        if len(hung) == spirals:
            break
        face = faces[i]
        sides = [(np.hypot(*(xy[v] - xy[w])), v, w) for v, w in zip(face, face[1:] + face[:1]) if (min(v, w), max(v, w)) in lines]
        if not sides or max(sides)[0] < 0.22:
            continue
        _, v, w = max(sides)
        m, middle = len(xy), (xy[v] + xy[w]) / 2
        xy.append(middle - 0.1 * (np.mean([xy[u] for u in face], 0) - middle))
        lines.remove((min(v, w), max(v, w)))
        lines += [(v, m), (w, m)]
        hung.append((m, i))
        faces = [[u for p, q in zip(f, f[1:] + f[:1]) for u in ([p, m] if {p, q} == {v, w} else [p])] for f in faces]

    xy, (a, b) = np.array(xy), np.array(lines).T
    for _ in range(400):                                        # the short lines grow
        d = xy[b] - xy[a]
        length = np.hypot(*d.T)
        push = (np.clip(0.154 - length, 0, None) / 4 / length)[:, None] * d
        np.add.at(xy, a, -push)
        np.add.at(xy, b, push)
        xy = np.clip(xy, MARGIN - 0.04, (WIDTH - MARGIN + 0.04, HEIGHT - MARGIN + 0.04))

    arm = {}
    for v in sorted({v for line in lines for v in line}):
        others = [w if u == v else u for u, w in lines if v in (u, w)]
        angles = [math.atan2(*(xy[w] - xy[v])[::-1]) for w in others]
        inside = [i for m, i in hung if m == v]
        if inside:
            angles.append(math.atan2(*(np.mean([xy[u] for u in faces[inside[0]]], 0) - xy[v])[::-1]))
        for w, angle in zip(others + [None], _arms(angles)):
            arm[v, w] = angle
    ways = [_stand(_curve(xy[v], arm[v, w], xy[w], arm[w, v] + math.pi), ARM, STEP) for v, w in lines]

    for m, i in hung:
        face = faces[i]
        rim = np.concatenate([way[:, :2] for (v, w), way in zip(lines, ways) if v in face and w in face])
        c = np.mean([xy[v] for v in face], 0)
        for _ in range(60):                                     # to the middle of the free room
            d = c - rim
            r = np.hypot(*d.T)
            near = r.argsort()[:4]
            c = c + 0.002 * (d[near] / r[near][:, None]).mean(0)
        outer = np.hypot(*(c - rim).T).min() - 0.040
        turns = (outer - 0.030) / 0.042
        if turns < 0.8:
            return None
        t = np.linspace(0, 1, 200)
        side = rng.choice([-1, 1])
        angle = math.atan2(*(xy[m] - c)[::-1]) + side * (0.9 + 2 * math.pi * turns * t)
        spiral = c + ((outer + (0.030 - outer) * t) * [np.cos(angle), np.sin(angle)]).T
        inlet = _curve(xy[m], arm[m, None], spiral[0], math.atan2(*(spiral[1] - spiral[0])[::-1]))
        lines.append((m, len(xy)))
        xy = np.vstack([xy, spiral[-1]])
        ways.append(_stand(np.concatenate([inlet, spiral[1:]]), 0, SPIRAL_STEP))

    places = np.concatenate(ways)
    gap = np.hypot(places[:, None, 0] - places[None, :, 0], places[:, None, 1] - places[None, :, 1]) + np.eye(len(places))
    if gap.min() < NEAREST or _touch(lines, ways, places, gap, len(hung)):
        return None

    used = sorted({v for line in lines for v in line})
    number = {v: k for k, v in enumerate(used)}
    xy = xy[used]
    lines = np.array([(number[v], number[w], len(way)) for (v, w), way in zip(lines, ways)], np.int32)
    degree, middle = np.bincount(lines[:, :2].ravel()), np.array([WIDTH / 2, HEIGHT / 2])
    for _ in range(8):                                          # the starts and the holes, until neither place is much better
        way = apart * np.array([math.cos(turn := rng.uniform(-0.7, 0.7)), math.sin(turn)])
        starts = [int((np.hypot(*(xy - p).T) + 9 * (degree < 3)).argmin()) for p in (middle - way, middle + way)]
        free = np.flatnonzero((lines[:, 2] >= 4) & ~np.isin(lines[:, :2], starts).any(1))
        if len(free) < holes:
            continue
        spiral = degree[lines[free, 1]] == 1                     # a spiral has a hole, so it can be closed, unless it hangs from a start
        chosen = np.sort(np.concatenate([free[spiral], rng.permutation(free[~spiral])[:holes - spiral.sum()]]))
        place = np.where(degree[lines[chosen, 1]] == 1, 2, lines[chosen, 2] // 2)
        web = {"lines": lines, "holes": np.stack([chosen, place], 1).astype(np.int32), "starts": np.array(starts, np.int32),
               "xy": xy.astype(np.float32), "places": places.astype(np.float32)}
        lead = leads(web, rng.integers(DOMINO, STONE + 1, (400, holes))).mean()     # over random ends
        if abs(lead) < 60:
            return web if lead < 0 else web | {"starts": web["starts"][::-1].copy()}        # the first move is worth as much
    return None


# ---- a match on your machine ----
def view(web, pieces, me, leg, ahead, clock):
    """What an agent receives when it is its turn. `me` is 0 when it is the first player of this leg, 1 when it is the second;
    `moves` holds every legal move, and `leads` its dominoes minus its rival's if both pushed right after that move; `ahead` is its
    lead in the leg before (0 in the first one); `clock` the seconds of thinking it has left for the match."""
    legal = moves(pieces)
    lead = leads(web, after(pieces, legal))
    return {"web": {key: web[key].copy() for key in ("lines", "holes", "starts", "xy")}, "pieces": pieces.copy(), "me": me,
            "moves": legal, "leads": lead if me == 0 else -lead, "leg": leg, "ahead": ahead, "clock": clock}


def play(a, b, seed=None, clock=CLOCK, web=None):
    """`a` against `b`, two objects with a method `act(obs)`. In the first leg `a` plays first. Returns the dominoes of each over
    the two legs, and the record of the match. A move that is not legal or an empty clock, which lose a real match, raise ValueError."""
    web = web or new_web(seed)
    agents, left, total, record = (a, b), [clock, clock], [0, 0], []
    for leg in (0, 1):
        pieces, played = np.zeros(len(web["holes"]), np.int8), []
        for turn in range(len(pieces)):
            me = turn % 2                                       # 0: the first player of this leg
            who = me ^ leg
            obs = view(web, pieces, me, leg, total[who] - total[1 - who], left[who])
            started = time.perf_counter()
            hole, piece = agents[who].act(obs)
            left[who] -= time.perf_counter() - started
            if left[who] <= 0:
                raise ValueError(f"agent {who}, leg {leg + 1}, move {turn}: out of time")
            if not 0 <= hole < len(pieces) or pieces[hole] != EMPTY or piece not in (DOMINO, STONE):
                raise ValueError(f"agent {who}, leg {leg + 1}, move {turn}: ({hole}, {piece}) is not a legal move")
            pieces[hole] = piece
            played.append((int(hole), int(piece)))
        fallen = counts(web, pieces)[0]
        for me in (0, 1):
            total[me ^ leg] += int(fallen[me])
        record.append({"moves": played, "fallen": fallen.tolist()})
    return total, {"web": web, "legs": record, "clock": left}
