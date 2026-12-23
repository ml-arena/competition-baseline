"""Starcatchers: the rules, what an agent sees, and a whole match on your machine. numpy only.

Night, a round meadow, 8 villages on its rim, 16 lantern runners each. Stars fall on the meadow; only stars brought home count.
A lantern is lit again at home and burns down from the moment its runner leaves: the brighter lantern catches the dimmer one, and
the caught runner hands over all its stars and walks home. A star you picked up is worth 1 point and a star you took from another
village 2, but only the first 3 that you bring home from each village count in a match. Three nights; the most points wins.

  play(agents, seed)          a match between 8 objects that have a method act(obs): scores and places
  World(rng, batch)           `batch` matches at once, to train. Every array starts with the match.
    .step(actions)            actions (batch, 8, 16, 2), as the agents give them: the next decision, which is 2 ticks of 0.1 s
    .scores()  .places()      (batch, 8) by village
  view(world, match, village) the `obs` of that village: see its text
  record(world)               one match as arrays, for a drawing; the world must be made with keep=True

Runners are numbered village * 16 + k. Only + - * /, sqrt and rint are used once the stars are drawn, so that the C copy of the rules
(bots/engine.c) gives the same numbers to the last bit.
"""
import numpy as np

VILLAGES, SQUAD = 8, 16
RUNNERS = VILLAGES * SQUAD
MEADOW = 54.0                       # metres, the radius of the hard rim
RIM_HOMES = 50.0                    # from the centre to a home
HOME = 4.0                          # the radius of a home
EDGE = 3.99                         # where a runner stops that would leave it with its lantern still out
SPEED, SLOWEST, LOAD = 6.0, 2.0, 0.5    # top speed with c stars: max(SLOWEST, SPEED - LOAD * c), in m/s
ACCELERATION = 10.0                 # m/s2
REACH = 1.0                         # metres, to catch a runner or to pick up a star
FINE = 1e9                          # squared distances are compared in whole billionths of a m2: a rounding error never decides, the lot does

DT = 0.1                            # seconds, one tick
DECISION = 2                        # ticks for one decision of the agents
NIGHTS, NIGHT = 3, 480              # and the ticks of a night
GAP = 10                            # ticks: a catcher left home at least that long after the runner it catches
RELIGHT = 20                        # ticks at home before the lantern is lit again
BURN = 60                           # ticks that a star stays on the ground
ANNOUNCED = 100                     # ticks between the announcement of a star and its landing
SHOWERS = (60, 130, 200, 270)       # the landing ticks; each is two opposite groups of SHOWER stars
SHOWER, SHOWER_RADIUS, SHOWER_FROM, SHOWER_TO = 10, 4.0, 8.0, 20.0      # their centres are that far from the middle
GREAT_FALL, GREAT, GREAT_RADIUS = 350, 80, 12.0                         # tick, stars, metres around the middle
STARS = 2 * SHOWER * len(SHOWERS) + GREAT       # in a night

STOLEN = 2                          # points for a star taken from a runner of another village; one picked up is 1
LIMIT = 3                           # but only so many count in a match from each other village: the rest is worth nothing

AT_HOME, OUT, CAUGHT = 0, 1, 2      # the modes of a runner

_H = np.sqrt(0.5)                   # cosine and sine of 0, 45, ... 315 degrees, exact where they can be
COS = np.array([1, _H, 0, -_H, -1, -_H, 0, _H])
SIN = np.array([0, _H, 1, _H, 0, -_H, -1, -_H])
# who sits next to whom, by night: each row goes around the meadow, and no two villages are neighbours twice. Where it starts is drawn
CIRCLES = np.array([[0, 1, 2, 7, 3, 6, 4, 5], [0, 2, 3, 1, 4, 7, 5, 6], [0, 3, 4, 2, 5, 1, 6, 7]])
VILLAGE = np.repeat(np.arange(VILLAGES), SQUAD)         # of each runner


def draw_stars(rng):
    """One night: (STARS, 2) places and (STARS,) landing ticks, in the order they land; those of one fall in a random order, so that the
    first of them is not always on the same side. Every village has the same chances over the night."""
    places, ticks = [], []
    axes = rng.permutation(4)                           # each shower takes another pair of opposite gaps between two homes
    for axis, tick in zip(axes, SHOWERS):
        angle = (axis + 0.5) * np.pi / 4 + np.radians(rng.uniform(-8, 8))
        centre = rng.uniform(SHOWER_FROM, SHOWER_TO) * np.array([np.cos(angle), np.sin(angle)])
        one = centre + _disc(rng, SHOWER, 0.0, SHOWER_RADIUS)
        places += [one, -one]
        ticks += [tick] * (2 * SHOWER)
    slice_ = _disc(rng, GREAT // VILLAGES, 0.5, GREAT_RADIUS)       # one eighth of the Great Fall, turned 8 times
    places += [_turn(slice_, k) for k in range(VILLAGES)]
    ticks += [GREAT_FALL] * GREAT
    order = np.lexsort((rng.permutation(STARS), ticks))
    return np.concatenate(places)[order], np.array(ticks)[order]


def _disc(rng, n, inner, outer):
    radius, angle = inner + (outer - inner) * np.sqrt(rng.random(n)), rng.random(n) * 2 * np.pi
    return np.stack([radius * np.cos(angle), radius * np.sin(angle)], -1)


def _turn(xy, eighths):
    """Points turned by eighths of a circle, anticlockwise."""
    c, s = COS[eighths % 8], SIN[eighths % 8]
    return np.stack([xy[..., 0] * c - xy[..., 1] * s, xy[..., 0] * s + xy[..., 1] * c], -1)


class World:
    """`batch` matches that advance together.

    pos, vel   (B, 128, 2)     metres and m/s, the centre of the meadow is (0, 0)
    mode       (B, 128)        AT_HOME, OUT or CAUGHT
    bag        (B, 128, 8)     the stars a runner carries, by the village it took them from; its own: picked up
    left, rest (B, 128)        the tick it left home; the ticks it has been at home
    banked     (B, 3, 8)       points of each night
    quota      (B, 8, 8)       quota[b, v, u]: how many more stars taken from village u can count for v
    seat, home (B, 8), (B, 8, 2)   where each village is this night: its angle is seat * 45 degrees
    star, land, up             (B, S, 2), (B, S), (B, S): places, landing ticks, still there (or still to come)
    night, tick                the same for all the matches
    """

    def __init__(self, rng, batch=1, keep=False):
        self.rng, self.batch, self.keep = rng, batch, keep
        self.names = np.stack([rng.permutation(VILLAGES) for _ in range(batch)])    # which village plays which part of CIRCLES
        self.banked = np.zeros((batch, NIGHTS, VILLAGES))
        self.quota = np.full((batch, VILLAGES, VILLAGES), LIMIT)
        self.quota[:, range(VILLAGES), range(VILLAGES)] = NIGHTS * STARS     # what you pick up always counts
        self.last = np.full((batch, VILLAGES), -1)                                  # the tick of the match of the last bank
        self.done = False
        self.frames, self.nights, self.catches, self.banks = [], [], [], []         # filled if keep
        self._new_night(0)

    def _new_night(self, night):
        B = self.batch
        self.night, self.tick = night, 0
        self.seat = (np.argsort(self.names[:, CIRCLES[night]], axis=1) + self.rng.integers(VILLAGES, size=(B, 1))) % VILLAGES
        self.home = RIM_HOMES * np.stack([COS[self.seat], SIN[self.seat]], -1)
        k = np.arange(SQUAD)
        ring = (0.6 + 2.2 * (k % 2))[:, None] * np.stack([np.cos(k * np.pi / 8), np.sin(k * np.pi / 8)], -1)
        self.pos = (self.home[:, :, None] + _turn(ring, self.seat[:, :, None])).reshape(B, RUNNERS, 2)
        self.vel = np.zeros((B, RUNNERS, 2))
        self.mode = np.zeros((B, RUNNERS), int)
        self.bag = np.zeros((B, RUNNERS, VILLAGES), int)
        self.left = np.zeros((B, RUNNERS), int)
        self.rest = np.full((B, RUNNERS), RELIGHT)
        self.lot = np.stack([self.rng.permutation(RUNNERS) for _ in range(B)])      # settles two equal distances
        drawn = [draw_stars(self.rng) for _ in range(B)]
        self.star, self.land = np.stack([d[0] for d in drawn]), np.stack([d[1] for d in drawn])
        self.up = np.ones(self.land.shape, bool)
        if self.keep:
            self.nights.append({"star": self.star, "land": self.land, "seat": self.seat,
                                "end": self.land + BURN + 1, "by": np.full(self.land.shape, -1)})

    # ---- what a program that plays needs ----
    def step(self, actions):
        """One decision: `actions` (B, 8, 16, 2) in m/s, each village in its own view. Returns True when the match is over."""
        actions = np.asarray(actions, float)
        if actions.shape != (self.batch, VILLAGES, SQUAD, 2) or not np.isfinite(actions).all():
            raise ValueError(f"actions must be finite numbers of shape {(self.batch, VILLAGES, SQUAD, 2)}")
        return self.advance(_turn(actions, (self.seat - 6)[:, :, None]).reshape(self.batch, RUNNERS, 2))

    def advance(self, wanted):
        """The same with `wanted` (B, 128, 2), velocities on the meadow itself."""
        if self.done:
            raise RuntimeError("the match is over")
        for _ in range(DECISION):
            self._tick(wanted)
        if self.tick == NIGHT:
            if self.night + 1 < NIGHTS:
                self._new_night(self.night + 1)
            else:
                self.done = True
        return self.done

    def scores(self):
        """(B, 8): the points of each village."""
        return self.banked.sum(1)

    def places(self):
        """(B, 8): 1 is the best. Equal scores: more points in night 3, then in night 2, then the earlier last star.
        Villages that are still equal share the better place."""
        keys = np.stack([self.scores(), self.banked[:, 2], self.banked[:, 1], -self.last], -1)
        above, tied = np.zeros((self.batch, VILLAGES, VILLAGES), bool), np.ones((self.batch, VILLAGES, VILLAGES), bool)
        for key in np.moveaxis(keys, -1, 0):
            mine, other = key[:, :, None], key[:, None, :]
            above |= tied & (other > mine)
            tied &= other == mine
        return 1 + above.sum(2)

    # ---- a tick: move, home, catch, pick up ----
    def _tick(self, wanted):
        self._move(wanted)
        self._homes()
        self._catch()
        self._pick_up()
        self.tick += 1
        if self.keep:
            age = np.where(self.mode == OUT, (self.tick - self.left) * DT, 0.0)
            self.frames.append((self.pos.copy(), self.mode.copy(), self.bag.sum(2), age, self.scores()))

    def _move(self, wanted):
        homeward = self.home[:, VILLAGE] - self.pos
        far = _length(homeward)
        caught, waiting = self.mode == CAUGHT, (self.mode == AT_HOME) & (self.rest < RELIGHT)
        top = np.where(caught, SPEED, np.maximum(SLOWEST, SPEED - LOAD * self.bag.sum(2)))
        aim = np.where(caught[..., None], homeward / np.where(caught, far, 1.0)[..., None] * SPEED, wanted)
        aim = np.where(caught[..., None], aim, _shorten(aim, top))
        aim[waiting] = 0.0
        self.vel = self.vel + _shorten(aim - self.vel, ACCELERATION * DT)
        self.pos = _shorten(self.pos + DT * self.vel, MEADOW)

    def _homes(self):
        away = self.home[:, VILLAGE] - self.pos
        inside = away[..., 0] * away[..., 0] + away[..., 1] * away[..., 1] < HOME * HOME
        was_home = self.mode == AT_HOME
        held = was_home & ~inside & (self.rest < RELIGHT)                   # it runs on after it arrived: its home keeps it until its lantern is lit
        self.pos[held] = self.home[:, VILLAGE][held] - _shorten(away[held], EDGE)
        self.vel[held] = 0
        inside |= held
        self.rest[was_home & inside] += 1
        leaves = was_home & ~inside
        self.mode[leaves], self.left[leaves] = OUT, self.tick
        arrives = ~was_home & inside
        for b, i in np.argwhere(arrives & self.bag.any(2)):                 # one by one: they share the quota of their village
            village, bag = i // SQUAD, self.bag[b, i]
            counted = np.minimum(bag, self.quota[b, village])
            own = counted[village]
            counted[village] = 0
            self.quota[b, village] -= counted
            points = own + STOLEN * counted.sum()
            self.banked[b, self.night, village] += points
            self.last[b, village] = self.night * NIGHT + self.tick
            if self.keep:
                self.banks.append((b, self.night * NIGHT + self.tick, i, bag.sum(), points))
        self.bag[arrives], self.rest[arrives], self.mode[arrives] = 0, 0, AT_HOME

    def _catch(self):
        """Each runner is caught by the brightest lantern that reaches it; then the nearest; then by lot."""
        for b in range(self.batch):
            on = np.flatnonzero(self.mode[b] == OUT)
            x, y, left = self.pos[b, on, 0], self.pos[b, on, 1], self.left[b, on]
            dx, dy = x[:, None] - x, y[:, None] - y
            far = np.rint(FINE * (dx * dx + dy * dy))
            can = (far < FINE * REACH * REACH) & (left >= left[:, None] + GAP) & (VILLAGE[on] != VILLAGE[on][:, None])
            victims = np.flatnonzero(can.any(1))
            for v in victims[np.argsort(left[victims], kind="stable")]:     # the oldest first: its stars may move on at once
                near = np.flatnonzero(can[v])
                c = near[np.lexsort((self.lot[b, on[near]], far[v, near], -left[near]))[0]]
                victim, catcher = on[v], on[c]
                if self.keep:
                    self.catches.append((b, self.night * NIGHT + self.tick, victim, catcher, self.bag[b, victim].sum()))
                self.bag[b, catcher, victim // SQUAD] += self.bag[b, victim].sum()
                self.bag[b, victim], self.mode[b, victim] = 0, CAUGHT

    def _pick_up(self):
        """Each star on the ground goes to the nearest runner within reach; then by lot."""
        self.up &= self.tick <= self.land + BURN
        for b in range(self.batch):
            down, on = np.flatnonzero(self.up[b] & (self.land[b] <= self.tick)), np.flatnonzero(self.mode[b] == OUT)
            if not len(down) or not len(on):
                continue
            dx, dy = (self.star[b, down, None, a] - self.pos[b, on, a] for a in (0, 1))
            far = np.rint(FINE * (dx * dx + dy * dy))
            for s in np.flatnonzero((far < FINE * REACH * REACH).any(1)):
                runner = on[np.lexsort((self.lot[b, on], far[s]))[0]]
                self.bag[b, runner, runner // SQUAD] += 1
                self.up[b, down[s]] = False
                if self.keep:
                    self.nights[-1]["end"][b, down[s]], self.nights[-1]["by"][b, down[s]] = self.tick, runner


def _length(xy):
    return np.sqrt(xy[..., 0] * xy[..., 0] + xy[..., 1] * xy[..., 1])


def _shorten(xy, longest):
    """Vectors made no longer than `longest`."""
    size = _length(xy)
    return np.where((size > longest)[..., None], xy * (longest / np.where(size > longest, size, 1.0))[..., None], xy)


def view(world, match, village):
    """What the agent of `village` sees. The meadow is turned so that its home is at (0, -50); in every array the villages are
    its own first, then the seven others clockwise around the meadow.

    night   0, 1 or 2                       t       seconds since the night began
    score   (8,)                            quota   (8, 8) quota[i, j]: how many more stars taken from village j can count for village i
    pos     (8, 16, 2) metres               vel     (8, 16, 2) m/s
    mode    (8, 16) 0 home, 1 out, 2 caught
    carry   (8, 16) stars carried           bag     (8, 16, 8) the same, by the village they were taken from; its own: picked up
    age     (8, 16) seconds since the runner left home, 0 if it is not out: the smaller age catches
    rest    (8, 16) seconds it has been at home, 0 if it is not there: it can leave once it is 2, as at the start of a night
    stars   (M, 3)  x, y, seconds until it lands; negative: it has been on the ground that long, and burns out at -6;
            in the order they land
    """
    b, seat = match, world.seat[match]
    order = np.argsort((seat[village] - seat) % VILLAGES)
    turn = 6 - seat[village]
    who = (order[:, None] * SQUAD + np.arange(SQUAD))
    mode = world.mode[b, who]
    bag = world.bag[b, who][..., order]
    seen = world.up[b] & (world.land[b] - world.tick <= ANNOUNCED) & (world.tick <= world.land[b] + BURN)
    return {
        "night": world.night, "t": world.tick * DT,
        "score": world.scores()[b, order],
        "quota": world.quota[b][np.ix_(order, order)],
        "pos": _turn(world.pos[b, who], turn), "vel": _turn(world.vel[b, who], turn),
        "mode": mode, "carry": bag.sum(2), "bag": bag,
        "age": np.where(mode == OUT, (world.tick - world.left[b, who]) * DT, 0.0),
        "rest": np.where(mode == AT_HOME, world.rest[b, who] * DT, 0.0),
        "stars": np.column_stack([_turn(world.star[b, seen], turn), (world.land[b, seen] - world.tick) * DT]),
    }


def play(agents, seed=None, keep=False):
    """A match between 8 objects with a method act(obs). Returns its scores, its places, and the world, over."""
    world = World(np.random.default_rng(seed), keep=keep)
    while not world.done:
        world.step([[agent.act(view(world, 0, v)) for v, agent in enumerate(agents)]])
    return world.scores()[0], world.places()[0], world


def record(world, names, match=0):
    """The match as arrays, one row for each tick: what the film is drawn from."""
    b = match
    pos, mode, carry, age, score = (np.stack([frame[k][b] for frame in world.frames]) for k in range(5))
    stars = [np.column_stack([np.full(STARS, n), night["star"][b], night["land"][b], night["end"][b], night["by"][b]])
             for n, night in enumerate(world.nights)]
    mine = lambda events: np.array([e[1:] for e in events if e[0] == b], np.int32).reshape(-1, 4)
    return {
        "pos": pos.astype(np.float32), "mode": mode.astype(np.uint8), "carry": carry.astype(np.uint8),
        "age": age.astype(np.float32), "score": score.astype(np.float32),
        "seat": np.stack([night["seat"][b] for night in world.nights]).astype(np.uint8),
        "stars": np.concatenate(stars).astype(np.float32),
        "catches": mine(world.catches), "banks": mine(world.banks),
        "names": list(names), "place": world.places()[b].astype(np.uint8),
    }
