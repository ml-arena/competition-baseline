"""Counting Sheep: the rules, in one file (numpy only). The platform referees with this very file.

Two teams of three sheepdogs share a meadow. 199 sheep come through it, and every sheep gets sleepy sooner or
later. A sheep that goes through your gate sleeps in your pen: the first team with 100 sheep in bed wins.

      x = 0                              x = 84
        +------------ north wall ----------+  y = 0       An AWAKE sheep grazes, runs from the dogs and follows the
        |                                  |              sheep around it. Being chased makes it tired.
   your gate       y grows downwards   rival's gate       A SLEEPY sheep ignores the dogs and walks to the gate of
        |                                  |              the half it stands in.
        +------------ south wall ----------+  y = 60

One brain drives the three dogs of a team: `act(obs)` is called 5 times a second and returns the velocity it wants
for each dog, an array (3, 2) in metres per second. Each team sees the meadow with ITS gate at x = 0: for the right
team the whole picture is turned by half a turn, x and y are both reversed.

    from sheep import Meadow, play
    print(play(MyAgent(), OtherAgent(), seed=1))       # one match, clocks included; a seed gives the same start

Everything is batched: `Meadow(n)` plays n matches at once, for training. The simulator is yours to plan with, too:

    m = Meadow.from_obs(obs, n=64)                     # 64 copies of the match in front of you
    m.step(my_actions, rival_actions)                  # (64, 3, 2) each: try 64 futures. Each team in ITS frame:
                                                       # a rival dog that runs towards your gate has vx > 0

A step takes about 1 ms on the platform's machine for one match, 4 ms for 16 copies and 19 ms for 64.
"""
import time

import numpy as np

# ---- the match
W, H = 84.0, 60.0          # the meadow, in metres
GATE = 5.5                 # a gate spans y = 30 - 5.5 .. 30 + 5.5
SHEEP, GOAL = 199, 100     # sheep in a match (fewer if the time runs out first), sheep in bed to win
ROOM = 80                  # most sheep on the meadow at once
DT, SUBSTEPS = 0.2, 2      # seconds between two decisions; the physics runs twice as fast
LIMIT = 600                # last decision (120 s): the sheep still on the meadow count for the half they stand in
CLOCK = 30.0               # seconds of thinking a team has for the whole match; at zero its dogs lie down
FLOCK, EVERY = 6, 25       # every 25 decisions, 6 sheep jump over each long wall (if there is room for 12):
SPREAD = 18.0              # the north flock at x = 42 + u, the south one at x = 42 - u, u uniform in -18..18

# ---- the dogs
DOG_SPEED, DOG_PULL = 14.0, 45.0    # top speed (m/s), acceleration (m/s2)

# ---- the sheep: speeds in m/s, distances in metres, times in seconds
RUN, GRAZE, BED = 9.0, 0.8, 5.0            # top speed in panic, when calm, when walking to bed
AWAKE, TIRING = 40.0, 7 / 3                # seconds of energy of a new sheep (+-20 %; 12 to 48 at the start); panic burns 1 + 7/3 a second
SIGHT, CREEP = 13.0, 0.35                  # it feels a dog within 13 m; a dog that stands still counts 0.35 of a running one
SEE_SHEEP, BODY = 7.5, 2.3                 # it follows sheep within 7.5 m and keeps 2.3 m apart
FLEE, FOLLOW, GATHER, ELBOW, WANDER = 16.0, 0.9, 0.48, 7.0, 1.1    # strengths, in m/s of wanted velocity
RISE, CALM, CATCH, TURN = 5.0, 0.45, 1.6, 5.0      # rates per second: fear rises, fades, spreads; a sheep turns
SQUEEZE, PATIENCE, BOLT = 0.18, 0.8, 1.6   # pushed two ways at once (80 degrees apart can be enough) for 0.8 s, it bolts for 1.6 s


class Meadow:
    """n matches side by side, in plain arrays, in the frame of team 0 (its gate at x = 0):

    x, v    (n, 80, 2)  sheep: places, velocities           dog, dogv (n, 6, 2)  dogs 0-2 are team 0's, 3-5 team 1's
    fear    (n, 80)     0 calm .. 1 panic                   score     (n, 2)     sheep in bed
    energy  (n, 80)     seconds awake left if it stays      left      (n,)       sheep still to come
                        calm; sleepy at 0                   u         (n,)       where the next flock lands
    nerve   (n, 80)     seconds pushed two ways at once, or t         (n,)       decisions played
                        minus the seconds of bolt left      winner    (n,)       0 or 1, -1 while playing
    on, id  (n, 80)     is the place taken; sheep number, -1 in a free place"""

    def __init__(self, n=1, seed=None):
        self.n, self.rng = n, np.random.default_rng(seed)
        r, k = self.rng, ROOM // 2 - 1                           # 39 pairs of sheep, one the mirror of the other,
        clumps = r.normal(size=(n, 4, 2)) * [11, 13]             # so that both teams start from the same picture
        half = np.take_along_axis(clumps, r.integers(0, 4, (n, k, 1)).repeat(2, -1), 1) + 4.2 * r.normal(size=(n, k, 2))
        half = np.clip(half, [-0.3 * W, 4 - H / 2], [0.3 * W, H / 2 - 4])
        centre, odd = np.array([W / 2, H / 2]), r.uniform(-1, 1, (n, 1, 2))     # and the odd one, near the centre
        self.x = np.concatenate([centre + half, centre - half, centre + odd, 0 * odd], 1).astype(np.float32)
        tired = AWAKE * r.uniform(0.3, 1.2, (n, k + 1))
        self.energy = np.concatenate([tired[:, :k], tired[:, :k], tired[:, k:], 0 * tired[:, k:]], 1).astype(np.float32)
        self.on = np.zeros((n, ROOM), bool)
        self.on[:, :2 * k] = True
        for _ in range(12):                                      # move them apart where they touch, rounding errors included
            self._unstack()
            self.x[:, k:2 * k] = 2 * centre - self.x[:, :k]
        self.on[:, 2 * k] = True
        self.id = np.where(self.on, np.arange(ROOM), -1)
        self.v, self.fear, self.nerve = np.zeros_like(self.x), np.zeros_like(self.energy), np.zeros_like(self.energy)
        mine = np.array([[10, H / 2 - 11], [10, H / 2], [10, H / 2 + 11]])
        self.dog = np.broadcast_to(np.concatenate([mine, 2 * centre - mine]), (n, 6, 2)).astype(np.float32)
        self.dogv = np.zeros_like(self.dog)
        self.score, self.left = np.zeros((n, 2), int), np.full(n, SHEEP - 2 * k - 1)
        self.u, self.t, self.winner = r.uniform(-SPREAD, SPREAD, n), np.zeros(n, int), np.full(n, -1)

    # ---------------------------------------------------------------- one decision
    def step(self, team0, team1):
        """Play 0.2 s with the wanted dog velocities (n, 3, 2) of the two teams, each in its own frame."""
        want = np.concatenate([np.asarray(team0, float), -np.asarray(team1, float)], 1).clip(-1e6, 1e6).astype(np.float32)
        want = want * np.minimum(1, DOG_SPEED / np.maximum(_norm(want), 1e-6))
        dt = DT / SUBSTEPS
        for _ in range(SUBSTEPS):
            pull = want - self.dogv
            self.dogv = self.dogv + pull * np.minimum(1, DOG_PULL * dt / np.maximum(_norm(pull), 1e-6))
            to = np.clip(self.dog + self.dogv * dt, 0.8, [W - 0.8, H - 0.8]).astype(np.float32)
            self.dogv, self.dog = (to - self.dog) / dt, to
            self._sheep(dt)
        self.t += self.winner < 0
        self._flocks()
        if ((self.t >= LIMIT) & (self.winner < 0)).any():
            self.stop(self.t >= LIMIT)

    def _sheep(self, dt):
        on, x, v, fear = self.on, self.x, self.v, self.fear
        awake = on & (self.energy > 0)
        # the sheep around: keep apart, follow, gather, catch their fear
        d = self._distances()
        near = (d < SEE_SHEEP).astype(np.float32)
        count = np.maximum(near.sum(-1), 1)[..., None]
        push = np.maximum(1 - d / BODY, 0) / np.maximum(d, 0.05)
        apart = x * push.sum(-1)[..., None] - push @ x
        gather = (near @ x) / count - x * (near.sum(-1) > 0)[..., None]
        follow = (near @ v) / count
        around = (near @ fear[..., None])[..., 0] / count[..., 0]
        # the dogs: the closer and the faster, the scarier; a sleepy sheep does not care
        away = x[:, :, None] - self.dog[:, None]
        r = np.sqrt((away * away).sum(-1))
        scare = np.maximum(1 - r / SIGHT, 0) * (CREEP + (1 - CREEP) * _norm(self.dogv)[:, None, :, 0] / DOG_SPEED) * awake[..., None]
        flee = (away * (scare / np.maximum(r, 0.3))[..., None]).sum(2)
        squeezed = scare.sum(-1) - _norm(flee)[..., 0] > SQUEEZE        # the pushes of the dogs partly cancel out
        alarm = np.minimum(2.2 * scare.max(-1), 1)
        fear = fear + dt * (RISE * np.maximum(alarm - fear, 0) + CATCH * np.maximum(0.85 * around - fear, 0)
                            - CALM * fear * (alarm <= fear))
        fear = (np.clip(fear, 0, 1) * awake).astype(np.float32)
        self.energy = np.maximum(self.energy - dt * (1 + TIRING * fear), 0) * on
        # what it wants
        bed = np.stack([np.where(x[..., 0] < W / 2, -4.0, W + 4.0), np.full(on.shape, H / 2)], -1) - x
        door = np.abs(x[..., 1] - H / 2) < GATE
        wall = np.maximum(1 - x / 3, 0) - np.maximum(1 - ([W, H] - x) / 3, 0)
        wall[..., 0] *= ~door
        f = fear[..., None]
        run = (FLEE * flee + f * f * GATHER * gather + (0.25 + 0.75 * f) ** 2 * FOLLOW * follow + 0.03 * (1 - f) * gather
               + WANDER * self.rng.standard_normal(x.shape, np.float32))
        want = np.where(awake[..., None], run, BED * bed / _norm(bed)) + ELBOW * apart + 8 * wall
        want *= np.minimum(1, np.where(awake[..., None], GRAZE + (RUN - GRAZE) * f, BED) / np.maximum(_norm(want), 1e-6))
        # squeezed for too long, it jumps aside, at a right angle to the nearest dog, and runs on until the bolt is over
        nerve = self.nerve * awake
        bolting = nerve < 0
        nerve = np.where(bolting, np.minimum(nerve + dt, 0), np.where(squeezed, nerve + dt, np.maximum(nerve - dt, 0)))
        start = ~bolting & (nerve >= PATIENCE)
        if start.any():
            e = np.take_along_axis(away, r.argmin(-1)[..., None, None].repeat(2, -1), 2)[:, :, 0]
            aside = np.stack([-e[..., 1], e[..., 0]], -1) / np.maximum(_norm(e), 0.3)
            aside *= np.where((aside * v).sum(-1) >= 0, 1, -1)[..., None]
            v = np.where(start[..., None], RUN * aside, v)
            nerve = np.where(start, -BOLT, nerve)
        dash = v + 8 * wall
        want = np.where((nerve < 0)[..., None], RUN * dash / np.maximum(_norm(dash), 1e-6), want)
        # move, and through a gate?
        v = (v + (want - v) * TURN * dt) * on[..., None]
        x = x + v * dt
        door = np.abs(x[..., 1] - H / 2) < GATE
        inside = on & door & (self.winner < 0)[:, None]
        west, east = inside & (x[..., 0] < 0), inside & (x[..., 0] > W)
        edge = np.where(door, -1.0, 0.3)
        x = np.stack([np.clip(x[..., 0], edge, W - edge), np.clip(x[..., 1], 0.3, H - 0.3)], -1)
        self.on = on = on & ~(west | east)
        self.x, self.v = x.astype(np.float32), (v * on[..., None]).astype(np.float32)
        self.fear, self.nerve, self.energy = fear * on, (nerve * on).astype(np.float32), (self.energy * on).astype(np.float32)
        self.score += np.stack([west.sum(1), east.sum(1)], 1)
        won = (self.score >= GOAL).any(1) & (self.winner < 0)
        self.winner[won] = (self.score[won, 1] > self.score[won, 0]).astype(int)

    def _flocks(self):
        due = (self.t % EVERY == 0) & (self.t < LIMIT) & (self.winner < 0) & (self.left > 0)
        due &= (~self.on).sum(1) >= 2 * FLOCK
        for k in np.nonzero(due)[0]:
            seat = np.nonzero(~self.on[k])[0][:2 * FLOCK]
            across, deep = self.u[k] + 2.2 * self.rng.normal(size=FLOCK), self.rng.uniform(1.5, 5, FLOCK)
            north, energy = np.stack([W / 2 + across, deep], -1), AWAKE * self.rng.uniform(0.8, 1.2, FLOCK)
            self.x[k, seat] = np.concatenate([north, [W, H] - north])
            self.v[k, seat] = np.repeat([[0, 3], [0, -3]], FLOCK, 0)
            self.energy[k, seat] = np.tile(energy, 2)
            self.fear[k, seat] = self.nerve[k, seat] = 0
            self.id[k, seat] = SHEEP - self.left[k] + np.arange(2 * FLOCK)
            self.on[k, seat] = True
            self.left[k] -= 2 * FLOCK
            self.u[k] = self.rng.uniform(-SPREAD, SPREAD)
        self.id[~self.on] = -1

    def stop(self, which=slice(None)):
        """The time limit: the sheep on the meadow count for the half they stand in. With those in bed they are always an
        odd number: no draw."""
        end = np.zeros(self.n, bool)
        end[which] = True
        end &= self.winner < 0
        east = self.x[..., 0] > W / 2
        self.score[end] += np.stack([(self.on & ~east).sum(1), (self.on & east).sum(1)], 1)[end]
        self.winner[end] = (self.score[end, 1] > self.score[end, 0]).astype(int)

    def _distances(self):
        """(n, 80, 80) distances between sheep; 1000 from a free place, and from a sheep to itself."""
        dx = self.x[:, :, None, 0] - self.x[:, None, :, 0]
        dy = self.x[:, :, None, 1] - self.x[:, None, :, 1]
        d = np.sqrt(dx * dx + dy * dy)
        d[~(self.on[:, :, None] & self.on[:, None])] = 1000
        d[:, np.arange(ROOM), np.arange(ROOM)] = 1000
        return d

    def _unstack(self):
        d = self._distances()
        push = np.maximum(1 - d / BODY, 0) / np.maximum(d, 0.05)
        x = self.x + 0.5 * (self.x * push.sum(-1)[..., None] - push @ self.x)
        self.x = np.where(self.on[..., None], np.clip(x, 1, [W - 1, H - 1]), self.x).astype(np.float32)

    # ---------------------------------------------------------------- what an agent sees, and back
    def obs(self, team, k=0):
        """What `act` receives in match k, with the team's own gate at x = 0: the whole state of the match. The referee
        adds `clock`, the seconds of thinking the team has left."""
        on, mine, theirs = self.on[k], slice(3 * team, 3 * team + 3), slice(3 - 3 * team, 6 - 3 * team)
        place = (lambda p: p) if team == 0 else (lambda p: np.array([W, H], np.float32) - p)
        speed = (lambda v: v) if team == 0 else (lambda v: -v)
        dogs = np.concatenate([place(self.dog[k]), speed(self.dogv[k])], -1)
        state = np.stack([self.fear[k, on], self.energy[k, on], self.nerve[k, on]], -1)
        return {
            "sheep": np.concatenate([place(self.x[k, on]), speed(self.v[k, on]), state], -1),   # x y vx vy fear energy nerve
            "id": self.id[k, on],                                                               # the number of each sheep
            "dogs": dogs[mine], "rivals": dogs[theirs],                                         # x y vx vy
            "score": np.array([self.score[k, team], self.score[k, 1 - team]]),                  # yours, theirs
            "next": float(self.u[k]), "left": int(self.left[k]), "t": int(self.t[k]),
        }

    @classmethod
    def from_obs(cls, obs, n=1, seed=None):
        """n copies of the match an agent sees, the agent being team 0. What is random from now on is drawn anew in each."""
        m, k = cls.__new__(cls), len(obs["sheep"])
        table = np.zeros((ROOM, 9), np.float32)
        table[:k, :7], table[:k, 7], table[:, 8] = obs["sheep"], 1, -1
        table[:k, 8] = obs["id"]
        dogs = np.concatenate([obs["dogs"], obs["rivals"]]).astype(np.float32)
        table, dogs = np.repeat(table[None], n, 0), np.repeat(dogs[None], n, 0)
        m.n, m.rng, m.x, m.v = n, np.random.default_rng(seed), table[..., :2].copy(), table[..., 2:4].copy()
        m.fear, m.energy, m.nerve = (table[..., i].copy() for i in (4, 5, 6))
        m.on, m.id, m.dog, m.dogv = table[..., 7] > 0, table[..., 8].astype(int), dogs[..., :2].copy(), dogs[..., 2:].copy()
        m.score, m.left = np.repeat(np.asarray(obs["score"], int)[None], n, 0), np.full(n, obs["left"])
        m.u, m.t, m.winner = np.full(n, float(obs["next"])), np.full(n, obs["t"]), np.full(n, -1)
        return m


def _norm(a):
    return np.sqrt((a * a).sum(-1, keepdims=True))


def checked(reply):
    """An agent's answer as an array, or ValueError where the platform counts a loss. Numpy arrays, numbers and lists of
    them reach the platform; a PyTorch tensor (return `x.numpy()`) and an array of one number inside a list do not."""
    def arrives(part):
        if isinstance(part, (list, tuple)):
            return all(map(arrives, part))
        return part.ndim > 0 if isinstance(part, np.ndarray) else type(part) in (int, float) or isinstance(part, np.number)

    answer = np.asarray(reply) if arrives(reply) else np.empty(0)
    if answer.shape != (3, 2) or answer.dtype.kind not in "iuf" or not np.isfinite(answer.astype(np.float32)).all():
        raise ValueError(f"act must return a (3, 2) numpy array or list of finite numbers, not {reply!r}")
    return answer


def play(orange, blue, seed=None, watch=None):
    """One match between two agents, clocks included; `orange` is on the left of the video. `watch(meadow)`, if given, is called at the start and after every
    decision. `clock` is what is left to each team: the platform's clock also counts the trip to your agent, about 1 ms a call.
    `longest_call`, in seconds: the platform also has a limit for one call, `play` does not."""
    m, clock, longest, decisions = Meadow(1, seed), [CLOCK, CLOCK], [0.0, 0.0], 0
    if watch:
        watch(m)
    while m.winner[0] < 0:
        want = np.zeros((2, 1, 3, 2))
        for team, agent in enumerate((orange, blue)):
            if clock[team] > 0:
                start = time.perf_counter()
                reply = agent.act(m.obs(team) | {"clock": clock[team]})
                spent = time.perf_counter() - start
                clock[team], longest[team] = clock[team] - spent, max(longest[team], spent)
                answer = checked(reply)
                want[team, 0] = answer if clock[team] > 0 else 0
        m.step(want[0], want[1])
        decisions += 1
        if watch:
            watch(m)
    return {"winner": ("orange", "blue")[m.winner[0]], "orange": int(m.score[0, 0]), "blue": int(m.score[0, 1]),
            "seconds": round(decisions * DT, 1), "clock": [round(max(c, 0.0), 1) for c in clock],
            "longest_call": [round(s, 3) for s in longest]}
