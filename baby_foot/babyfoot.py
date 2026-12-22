"""Baby-foot: the rules and the physics of the table, exactly as played on ML-Arena. Standard library only.

    game = Game(seed)                         a table; side 0 attacks to the right, side 1 to the left
    game.state(side)                          what a player sees: its own side always attacks to the right
    game.tick(action0, action1)               50 ms of play, one decision of each player
    Game.from_state(state)                    the table of a state, to look ahead from it (you are side 0)
    play(agent0, agent1, seed)                a whole match between two objects with an act(state) method

Lengths in centimetres, times in seconds, angles in degrees (radians inside). A rod is always written
[slide, angle]: the slide moves its men along y, a positive angle swings their feet towards the goal they attack.
"""
import math
import random

LENGTH, WIDTH = 120.0, 68.0                 # the field: x from -60 to 60, y from -34 to 34
GOAL = 26.0                                 # width of a goal, in the middle of each end wall
BALL = 1.75                                 # radius of the ball
ROD_X = (-52.5, -37.5, -7.5, 22.5)          # your rods: goalkeeper, defence, midfield, attack (the rival's: -ROD_X)
MEN = (1, 2, 5, 3)                          # men on each rod
GAP = (0.0, 24.0, 12.0, 19.0)               # distance between two men of a rod
TRAVEL = (12.0, 20.0, 8.0, 13.0)            # a rod slides from -TRAVEL to TRAVEL
LEG = 7.6                                   # from the rod to the foot: the foot is at x = rod + LEG * sin(angle)
FOOT, HALF = 0.8, 0.5                       # a foot: a segment of half length HALF along y, with this radius around it
MAX_ANGLE = 80.0                            # largest angle you can ask for
UP = 48.0                                   # beyond this angle a man is up: the ball passes under him
SLIDE, SLIDE_ACC = 60.0, 1200.0             # speed and acceleration of a slide
TURN, TURN_ACC = 40.0, 1600.0               # speed and acceleration of a turn, in radians
KICK, SOFT, GRIP = 0.45, 25.0, 0.35         # bounce on a foot (none below SOFT cm/s), sideways grip of a foot
WALL, ROLL, FASTEST = 0.8, 30.0, 800.0      # bounce on a wall, rolling friction (cm/s2), top speed of the ball
CORNER, SLOPE = 45.0, 120.0                 # beyond this x, beside the goals, the floor slopes towards the field (cm/s2)
TICK = 0.05                                 # time between two decisions
GOALS, TIME, EXTRA = 10, 120.0, 60.0        # first to 10, or the best after 120 s; if level, up to 60 s of golden goal
HOLD = 5.0                                  # a side that keeps the ball on its own rods this long loses it
DEAD, NEAR = 8.0, 2.0                       # a ball that stays this long within NEAR cm of one y is served again

_OWNER = (0, 0, 1, 0, 1, 0, 1, 1)           # whose rod is in each 15 cm strip, from left to right
_R, _TOP, _END, _UP, _DEG = BALL + FOOT, WIDTH / 2 - BALL, LENGTH / 2 - BALL, UP * (math.pi / 180), math.pi / 180
_RODS = [(1.0, ROD_X[i], MEN[i], GAP[i]) for i in range(4)] + [(-1.0, -ROD_X[i], MEN[i], GAP[i]) for i in range(4)]


def men(rod, slide):
    """The y of the men of your rod 0 to 3 when it is slid to `slide`."""
    return [slide + (k - (MEN[rod] - 1) * 0.5) * GAP[rod] for k in range(MEN[rod])]


def _clip(v, low, high):
    return low if v < low else high if v > high else v


def _overlap(rod, k, x, y):
    """How deep the ball at x, y is in the nearest foot of rod k, and the direction that pushes it out."""
    d, rod_x, n, gap = _RODS[k]
    dx = x - rod_x - d * LEG * math.sin(rod[1])
    if abs(dx) >= _R:
        return 0.0, 0.0, 0.0
    man = _clip(math.floor((y - rod[0]) / gap + (n - 1) * 0.5 + 0.5), 0, n - 1) if gap else 0
    dy = y - (rod[0] + (man - (n - 1) * 0.5) * gap)
    ey = dy - _clip(dy, -HALF, HALF)
    q = dx * dx + ey * ey
    if q >= _R * _R:
        return 0.0, 0.0, 0.0
    q = math.sqrt(q)
    if q < 1e-9:
        return _R, d, 0.0
    return _R - q, dx / q, ey / q


class Game:
    def __init__(self, seed=None, film=False):
        self.random = random.Random(seed)
        self.score, self.time = [0, 0], 0.0
        self.log = []                       # in order: (time, "serve" or "held", side), (time, "dead", None), (time, "goal", side,
                                            # last rod to touch the ball: 0 to 3 are side 0's, 4 to 7 side 1's, None: nobody did,
                                            # speed of the ball)
        self.film = [] if film else None    # one list per serve: every 5 ms, (time, ball x, y, then slide, angle of the 8 rods)
        self.serve(self.random.randrange(2))

    def serve(self, side, y=None, vy=None):
        """All the rods go back to the centre and the ball rolls in front of the middle man of `side`'s midfield."""
        s = 1.0 if side == 0 else -1.0
        y = self.random.uniform(-8, 8) if y is None else y
        vy = self.random.uniform(-15, 15) if vy is None else vy
        self.rods = [[0.0] * 6 for _ in range(8)]       # slide, angle, their speeds, their targets
        self.ball = [s * (ROD_X[2] + 5), s * y, 0.0, s * vy]
        self.holder, self.held, self.last = side, 0.0, None      # who has the ball, since when; the last rod to touch it
        self.line = [self.ball[1], 0.0]                 # the ball stays near this y, since when
        self.log.append((self.time, "serve", side))
        if self.film is not None:
            self.film.append([self._picture()])

    def _picture(self):
        return (self.time, self.ball[0], self.ball[1], *(v for rod in self.rods for v in (rod[0], rod[1] / _DEG)))

    @property
    def over(self):
        a, b = self.score
        return max(a, b) >= GOALS or (self.time > TIME - 1e-6 and a != b) or self.time > TIME + EXTRA - 1e-6

    def tick(self, action0, action1):
        """50 ms of play. An action is four [slide, angle] targets: goalkeeper, defence, midfield, attack.
        Returns the side that scored, or None."""
        for k in range(8):
            slide, angle = (action0 if k < 4 else action1)[k % 4]
            travel = TRAVEL[k % 4]
            self.rods[k][4] = (1.0 if k < 4 else -1.0) * _clip(slide, -travel, travel)
            self.rods[k][5] = _clip(angle, -MAX_ANGLE, MAX_ANGLE) * _DEG
        for ms in range(50):
            goal = self._millisecond()
            if self.film is not None and (ms % 5 == 4 or goal is not None):
                self.film[-1].append(self._picture())
            if goal is not None:
                self.score[goal] += 1
                self.log.append((self.time, "goal", goal, self.last, math.hypot(*self.ball[2:])))
                self.serve(1 - goal)
                return goal
        holder = _OWNER[int(_clip(math.floor((self.ball[0] + 60) / 15), 0, 7))]
        self.held = self.held + TICK if holder == self.holder else 0.0
        self.holder = holder
        self.line = [self.ball[1], 0.0] if abs(self.ball[1] - self.line[0]) > NEAR else [self.line[0], self.line[1] + TICK]
        if self.held > HOLD - 1e-9:
            self.log.append((self.time, "held", holder))
            self.serve(1 - holder)
        elif self.line[1] > DEAD - 1e-9:
            self.log.append((self.time, "dead", None))
            self.serve(self.random.randrange(2))
        return None

    def _millisecond(self):
        dt = 0.001
        x0, y0, vx, vy = self.ball
        v = math.sqrt(vx * vx + vy * vy)
        if v > FASTEST:
            vx *= FASTEST / v
            vy *= FASTEST / v
            v = FASTEST
        if abs(x0) > CORNER and abs(y0) > GOAL / 2:
            vx -= math.copysign(SLOPE * dt, x0)
        elif v > 0:
            k = 1 - ROLL * dt / v
            if k < 0:
                k = 0.0
            vx *= k
            vy *= k
        x, y = x0 + vx * dt, y0 + vy * dt

        near, touching = [], []
        slide_step, turn_step = SLIDE_ACC * dt, TURN_ACC * dt
        for k, rod in enumerate(self.rods):
            y1, a1, slide_speed, turn_speed, slide_to, turn_to = rod
            want = (slide_to - y1) * 40
            want = -SLIDE if want < -SLIDE else SLIDE if want > SLIDE else want
            step = want - slide_speed
            slide_speed += -slide_step if step < -slide_step else slide_step if step > slide_step else step
            want = (turn_to - a1) * 60
            want = -TURN if want < -TURN else TURN if want > TURN else want
            step = want - turn_speed
            turn_speed += -turn_step if step < -turn_step else turn_step if step > turn_step else step
            rod[0], rod[1], rod[2], rod[3] = y1 + slide_speed * dt, a1 + turn_speed * dt, slide_speed, turn_speed
            if abs(x - _RODS[k][1]) < 9.5 and abs(rod[1]) < _UP:
                near.append((k, y1, a1))
        if len(near) == 2 and (
                _overlap(self.rods[near[1][0]], near[1][0], x, y)[0] > _overlap(self.rods[near[0][0]], near[0][0], x, y)[0]):
            near.reverse()                  # the deeper contact first, whoever's it is: the table is the same for both sides
        for k, y1, a1 in near:
            rod, d = self.rods[k], _RODS[k][0]
            deep, nx, ny = _overlap(rod, k, x, y)
            if deep <= 0:
                continue
            if abs(a1) >= _UP:              # he would come down on the ball: he stays up
                rod[1], rod[3] = a1, 0.0
                continue
            ux = vx - d * LEG * math.cos(rod[1]) * rod[3]       # speed of the ball seen from the foot
            uy = vy - rod[2]
            un = ux * nx + uy * ny
            if un < 0:
                push = -(1 + (KICK if un < -SOFT else 0)) * un
                rub = _clip(uy * nx - ux * ny, -GRIP * push, GRIP * push)
                vx += push * nx + rub * ny
                vy += push * ny - rub * nx
            self.last = k
            x += nx * deep
            y += ny * deep
            touching.append((k, y1, a1))

        wall = False
        if abs(y) > _TOP:
            y, wall = math.copysign(_TOP, y), True
            if vy * y > 0:
                vy *= -WALL
        if abs(x) > _END:
            if abs(y) < GOAL / 2:
                if abs(x) > LENGTH / 2:
                    self.ball = [x, y, vx, vy]
                    self.time += dt
                    return 0 if x > 0 else 1
                px, py = math.copysign(LENGTH / 2, x), math.copysign(GOAL / 2, y)      # the nearest post
                dx, dy = x - px, y - py
                q = math.sqrt(dx * dx + dy * dy)
                if 0 < q < BALL:
                    dx /= q
                    dy /= q
                    un = vx * dx + vy * dy
                    wall = True
                    if un < 0:
                        vx -= (1 + WALL) * un * dx
                        vy -= (1 + WALL) * un * dy
                    x, y = px + dx * BALL, py + dy * BALL
            else:
                x, wall = math.copysign(_END, x), True
                if vx * x > 0:
                    vx *= -WALL
        if touching and (wall or len(touching) > 1):    # jammed between a foot and a wall, or two feet: nothing moves
            if any(_overlap(self.rods[k], k, x, y)[0] > 0.02 for k, _, _ in touching):
                for k, y1, a1 in touching:
                    self.rods[k][:4] = y1, a1, 0.0, 0.0
                x, y, vx, vy = x0, y0, 0.0, 0.0
        self.ball = [x, y, vx, vy]
        self.time += dt
        return None

    def state(self, side):
        """What a player sees, as plain numbers. A rod is [slide, angle, slide speed, angle speed]."""
        s = 1.0 if side == 0 else -1.0
        rods = [[s * r[0], r[1] / _DEG, s * r[2], r[3] / _DEG] for r in self.rods]
        return {
            "ball": [s * v for v in self.ball],                     # x, y, vx, vy
            "mine": rods[4 * side:4 * side + 4],                    # goalkeeper, defence, midfield, attack
            "theirs": rods[4 - 4 * side:8 - 4 * side],              # the same order: their goalkeeper is at x = 52.5
            "held": self.held if self.holder == side else -self.held,   # how long you (> 0) or they (< 0) have had the ball
            "score": [self.score[side], self.score[1 - side]],
            "time": self.time,
            "line": [s * self.line[0], self.line[1]],              # the ball has stayed near this y for so many seconds
        }

    @classmethod
    def from_state(cls, state):
        """A table in this state; the player who sees the state is side 0."""
        game = cls(0)
        game.ball = list(state["ball"])
        for k, (slide, angle, slide_speed, turn_speed) in enumerate(state["mine"] + state["theirs"]):
            game.rods[k] = [slide, angle * _DEG, slide_speed, turn_speed * _DEG, slide, angle * _DEG]
        game.score, game.time, game.log = list(state["score"]), state["time"], []
        game.held, game.line = abs(state["held"]), list(state["line"])
        game.holder = _OWNER[int(_clip(math.floor((game.ball[0] + 60) / 15), 0, 7))]
        return game


def play(agent0, agent1, seed=None, film=False):
    """A whole match. Returns the finished game: game.score, game.time, game.log (and game.film)."""
    game = Game(seed, film)
    while not game.over:
        game.tick(agent0.act(game.state(0)), agent1.act(game.state(1)))
    return game
