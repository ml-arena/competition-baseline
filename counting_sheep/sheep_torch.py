"""The rules of sheep.py on a GPU (PyTorch): thousands of matches at once, for training. Same names, same numbers.

    from sheep_torch import Meadow         # needs sheep.py next to it
    m = Meadow(2048, device="cuda")
    m.step(team0, team1)                   # (2048, 3, 2) wanted velocities, each team in its own frame
    m.reset(m.winner >= 0)                 # a new match wherever one has ended
    m._sheep = torch.compile(m._sheep)     # optional: about four times faster

The state is in the tensors `x`, `v`, `fear`, `energy`, `nerve`, `on`, `dog`, `dogv`, as the left team sees it. Not here:
`obs`, `from_obs` and the numbers of the sheep. One decision of 2048 matches takes about 20 ms on an NVIDIA GB10, not
compiled. `sheep.py` is the referee: when the two files disagree, this one is wrong.
"""
import torch

import sheep as S
from sheep import (BED, BODY, BOLT, CALM, CATCH, CREEP, DOG_PULL, DOG_SPEED, DT, ELBOW, EVERY, FLEE, FLOCK, FOLLOW, GATE, GATHER, GOAL,
                   GRAZE, H, LIMIT, PATIENCE, RISE, ROOM, RUN, SEE_SHEEP, SHEEP, SIGHT, SPREAD, SQUEEZE, SUBSTEPS, TIRING, TURN, W)

STATE = "x v fear energy nerve on dog dogv score left u t winner".split()        # everything but the numbers of the sheep


class Meadow:
    def __init__(self, n, device="cuda", seed=0):
        self.n, self.device, self.rng = n, device, torch.Generator(device).manual_seed(seed)
        self.size, self.centre = torch.tensor([W, H], device=device), torch.tensor([W / 2, H / 2], device=device)
        self.same = torch.eye(ROOM, dtype=torch.bool, device=device)
        for name, value in self._fresh(n).items():
            setattr(self, name, value)

    @classmethod
    def of(cls, meadow, device="cpu"):
        """The same matches as a sheep.Meadow of numpy arrays."""
        m = cls(meadow.n, device)
        for name in STATE:
            setattr(m, name, torch.as_tensor(getattr(meadow, name), device=device).to(getattr(m, name).dtype))
        return m

    def rand(self, *shape):
        return torch.rand(shape, device=self.device, generator=self.rng)

    def randn(self, *shape):
        return torch.randn(shape, device=self.device, generator=self.rng)

    def reset(self, which):
        """Start a new match where `which` (n,) is true."""
        k = which.nonzero()[:, 0]
        if len(k):
            for name, value in self._fresh(len(k)).items():
                getattr(self, name)[k] = value

    def _fresh(self, n):
        k, c, dev = ROOM // 2 - 1, self.centre, self.device
        clumps = self.randn(n, 4, 2) * torch.tensor([11.0, 13.0], device=dev)
        pick = torch.randint(0, 4, (n, k, 1), device=dev, generator=self.rng).expand(-1, -1, 2)
        half = clumps.gather(1, pick) + 4.2 * self.randn(n, k, 2)
        half = torch.stack([half[..., 0].clamp(-0.3 * W, 0.3 * W), half[..., 1].clamp(4 - H / 2, H / 2 - 4)], -1)
        odd = 2 * self.rand(n, 1, 2) - 1
        x = torch.cat([c + half, c - half, c + odd, 0 * odd], 1)
        tired = S.AWAKE * (0.3 + 0.9 * self.rand(n, k + 1))
        energy = torch.cat([tired[:, :k], tired[:, :k], tired[:, k:], 0 * tired[:, k:]], 1)
        on = torch.zeros(n, ROOM, dtype=torch.bool, device=dev)
        on[:, :2 * k] = True
        for _ in range(12):
            d = self._distances(x, on)
            push = (1 - d / BODY).clamp(min=0) / d.clamp(min=0.05)
            moved = x + 0.5 * (x * push.sum(-1)[..., None] - push @ x)
            x = torch.where(on[..., None], torch.minimum(moved.clamp(min=1), self.size - 1), x)
            x[:, k:2 * k] = 2 * c - x[:, :k]
        on[:, 2 * k] = True
        mine = torch.tensor([[10, H / 2 - 11], [10, H / 2], [10, H / 2 + 11]], device=dev)
        dog = torch.cat([mine, 2 * c - mine]).expand(n, 6, 2).clone()
        zero = torch.zeros(n, dtype=torch.long, device=dev)
        return dict(x=x, v=0 * x, fear=0 * energy, energy=energy, nerve=0 * energy, on=on, dog=dog, dogv=0 * dog,
                    score=torch.zeros(n, 2, dtype=torch.long, device=dev), left=zero + SHEEP - 2 * k - 1,
                    u=SPREAD * (2 * self.rand(n) - 1), t=zero.clone(), winner=zero - 1)

    def step(self, team0, team1):
        want = torch.cat([team0, -team1], 1).clamp(-1e6, 1e6)
        want = want * (DOG_SPEED / _norm(want).clamp(min=1e-6)).clamp(max=1)
        dt = DT / SUBSTEPS
        for _ in range(SUBSTEPS):
            pull = want - self.dogv
            self.dogv = self.dogv + pull * (DOG_PULL * dt / _norm(pull).clamp(min=1e-6)).clamp(max=1)
            to = torch.minimum((self.dog + self.dogv * dt).clamp(min=0.8), self.size - 0.8)
            self.dogv, self.dog = (to - self.dog) / dt, to
            self._sheep(dt)
        self.t = self.t + (self.winner < 0)
        self._flocks()
        self._stop((self.t >= LIMIT) & (self.winner < 0))

    def _sheep(self, dt):
        on, x, v, fear = self.on, self.x, self.v, self.fear
        awake = on & (self.energy > 0)
        # the sheep around
        d = self._distances(x, on)
        near = (d < SEE_SHEEP).float()
        some = near.sum(-1)
        count = some.clamp(min=1)[..., None]
        push = (1 - d / BODY).clamp(min=0) / d.clamp(min=0.05)
        apart = x * push.sum(-1)[..., None] - push @ x
        gather = (near @ x) / count - x * (some > 0)[..., None]
        follow = (near @ v) / count
        around = (near @ fear[..., None])[..., 0] / count[..., 0]
        # the dogs
        away = x[:, :, None] - self.dog[:, None]
        r = _norm(away)[..., 0]
        scare = (1 - r / SIGHT).clamp(min=0) * (CREEP + (1 - CREEP) * _norm(self.dogv)[:, None, :, 0] / DOG_SPEED) * awake[..., None]
        flee = (away * (scare / r.clamp(min=0.3))[..., None]).sum(2)
        squeezed = scare.sum(-1) - _norm(flee)[..., 0] > SQUEEZE
        alarm = (2.2 * scare.amax(-1)).clamp(max=1)
        fear = fear + dt * (RISE * (alarm - fear).clamp(min=0) + CATCH * (0.85 * around - fear).clamp(min=0)
                            - CALM * fear * (alarm <= fear))
        fear = fear.clamp(0, 1) * awake
        energy = (self.energy - dt * (1 + TIRING * fear)).clamp(min=0) * on
        # what it wants
        bed = torch.stack([torch.where(x[..., 0] < W / 2, -4.0, W + 4.0), torch.full_like(fear, H / 2)], -1) - x
        door = (x[..., 1] - H / 2).abs() < GATE
        wall = (1 - x / 3).clamp(min=0) - (1 - (self.size - x) / 3).clamp(min=0)
        wall = torch.stack([wall[..., 0] * ~door, wall[..., 1]], -1)
        f = fear[..., None]
        run = (FLEE * flee + f * f * GATHER * gather + (0.25 + 0.75 * f) ** 2 * FOLLOW * follow + 0.03 * (1 - f) * gather
               + S.WANDER * self.randn(*x.shape))
        want = torch.where(awake[..., None], run, BED * bed / _norm(bed)) + ELBOW * apart + 8 * wall
        want = want * (torch.where(awake[..., None], GRAZE + (RUN - GRAZE) * f, BED) / _norm(want).clamp(min=1e-6)).clamp(max=1)
        # the bolt
        nerve = self.nerve * awake
        nerve = torch.where(nerve < 0, (nerve + dt).clamp(max=0), torch.where(squeezed, nerve + dt, (nerve - dt).clamp(min=0)))
        start = ~(self.nerve * awake < 0) & (nerve >= PATIENCE)
        e = away.gather(2, r.argmin(-1)[..., None, None].expand(-1, -1, -1, 2))[:, :, 0]
        aside = torch.stack([-e[..., 1], e[..., 0]], -1) / _norm(e).clamp(min=0.3)
        aside = aside * torch.where((aside * v).sum(-1) >= 0, 1.0, -1.0)[..., None]
        v = torch.where(start[..., None], RUN * aside, v)
        nerve = torch.where(start, -BOLT, nerve)
        dash = v + 8 * wall
        want = torch.where((nerve < 0)[..., None], RUN * dash / _norm(dash).clamp(min=1e-6), want)
        # move, and through a gate?
        v = (v + (want - v) * TURN * dt) * on[..., None]
        x = x + v * dt
        door = (x[..., 1] - H / 2).abs() < GATE
        inside = on & door & (self.winner < 0)[:, None]
        west, east = inside & (x[..., 0] < 0), inside & (x[..., 0] > W)
        edge = torch.where(door, -1.0, 0.3)
        x = torch.stack([torch.minimum(torch.maximum(x[..., 0], edge), W - edge), x[..., 1].clamp(0.3, H - 0.3)], -1)
        self.on = on = on & ~(west | east)
        self.x, self.v, self.fear, self.nerve, self.energy = x, v * on[..., None], fear * on, nerve * on, energy * on
        self.score = self.score + torch.stack([west.sum(1), east.sum(1)], 1)
        won = (self.score >= GOAL).any(1) & (self.winner < 0)
        self.winner = torch.where(won, (self.score[:, 1] > self.score[:, 0]).long(), self.winner)

    def _flocks(self):
        free = ~self.on
        due = (self.t % EVERY == 0) & (self.t < LIMIT) & (self.winner < 0) & (self.left > 0) & (free.sum(1) >= 2 * FLOCK)
        k = due.nonzero()[:, 0]
        if not len(k):
            return
        n = len(k)
        seat = free[k].float().topk(2 * FLOCK, dim=1).indices                 # any 12 free places
        north = torch.stack([W / 2 + self.u[k, None] + 2.2 * self.randn(n, FLOCK), 1.5 + 3.5 * self.rand(n, FLOCK)], -1)
        down = torch.tensor([[0.0, 3.0]] * FLOCK + [[0.0, -3.0]] * FLOCK, device=self.device)
        row = k[:, None]
        self.x[row, seat] = torch.cat([north, self.size - north], 1)
        self.v[row, seat] = down.expand(n, -1, -1)
        self.energy[row, seat] = (S.AWAKE * (0.8 + 0.4 * self.rand(n, FLOCK))).repeat(1, 2)
        self.fear[row, seat] = self.nerve[row, seat] = 0.0
        self.on[row, seat] = True
        self.left[k] -= 2 * FLOCK
        self.u[k] = SPREAD * (2 * self.rand(n) - 1)

    def _stop(self, end):
        east = self.x[..., 0] > W / 2
        still = torch.stack([(self.on & ~east).sum(1), (self.on & east).sum(1)], 1)
        self.score = self.score + still * end[:, None]
        self.winner = torch.where(end, (self.score[:, 1] > self.score[:, 0]).long(), self.winner)

    def _distances(self, x, on):
        dx, dy = x[:, :, None, 0] - x[:, None, :, 0], x[:, :, None, 1] - x[:, None, :, 1]
        return torch.where(on[:, :, None] & on[:, None] & ~self.same, (dx * dx + dy * dy).sqrt(), 1000.0)


def _norm(a):
    return (a * a).sum(-1, keepdim=True).sqrt()
