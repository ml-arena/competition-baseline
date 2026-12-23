"""Icarus: the rules. This file referees the matches; it needs only Python.

Twenty-four flyers with wings of wax. A height goes from 0, the sea, to 100, the sun. Nobody touches anybody.

A match is ASCENTS ascents. At each tick every flyer answers one number, all at the same time: its effort, from -1 to 1. An effort of 1
beats the wings as hard as it can, 0 glides, -1 folds the wings and dives. Then:
1. Breath: GAIN comes back, and an effort above 0 spends COST x effort^2. Without the breath for it, the effort is only what the breath
   can pay. Diving is free.
2. Speed: it moves toward LIFT x effort x (1 - height / 100) - SINK, or toward DIVE x effort - SINK when the effort is negative, by GRIP
   at most. The air is thinner near the sun. Then the height moves by the speed.
3. Light: the highest flyer earns 12, the second 11, ... the twelfth 1, the others nothing. Equal heights share. In the last ascent the
   light counts double.
4. At a flare the k highest burn, with whoever is level with the last of them: they fall BURN metres per tick during FALL ticks, whatever
   they answer. In the sea nobody burns.
In each ascent the FLARES flares burn 1, 2, ... FLARES flyers, in an order drawn at random. The tick and the size of each one are known
from the start of the ascent. The most light at the end of the match wins.

To try things out:

    match = Match(seed=1)
    while not match.over:
        match.step([my_effort(match.state(seat)) for seat in range(FLYERS)])
    print(match.scores())
"""
import math
import random

FLYERS = 24
ASCENTS, WORTH = 4, (1, 1, 1, 2)        # in a match; what the light of each one counts
FLARES = 8                              # in an ascent
GAP, SPAN, TAIL = (12, 20), 128, 16     # ticks between two flares; of the last flare; played after it
TICKS = SPAN + TAIL                     # in an ascent
LIT = 12                                # flyers that earn light at each tick
LIFT, SINK, DIVE, GRIP = 5.0, 1.0, 2.0, 2.0
GAIN, COST, FULL = 1.5, 10.0, 100.0     # breath: what a tick gives back, what an effort of 1 costs, the most one can hold
BURN, FALL = 5.0, 4
START, STEP, BREATH = 45.0, 0.25, 60.0  # height of the middle of the flock, metres between two flyers, breath: at the start


class Match:
    def __init__(self, seed=None):
        self.random = random.Random(seed)
        self.light, self.burns = [0.0] * FLYERS, [0] * FLYERS
        self.story = []                 # by ascent: {"flares", "ticks": [(heights, efforts, falling, light) after each tick]}, for the film
        self.ascent = -1
        self._take_off()

    def _take_off(self):
        """All start in a tight flock, in an order drawn at random; the second and the fourth ascent in the reverse of the one before."""
        self.ascent, self.tick = self.ascent + 1, 0
        if self.ascent % 2:
            self.order = [FLYERS - 1 - place for place in self.order]
        else:
            self.order = self.random.sample(range(FLYERS), FLYERS)
        self.height = [START + STEP * (place - (FLYERS - 1) / 2) for place in self.order]
        self.speed, self.breath, self.falling = [0.0] * FLYERS, [BREATH] * FLYERS, [0] * FLYERS
        gaps = [SPAN // FLARES] * FLARES
        for _ in range(200):
            i, j = self.random.sample(range(FLARES), 2)
            if gaps[i] < GAP[1] and gaps[j] > GAP[0]:
                gaps[i], gaps[j] = gaps[i] + 1, gaps[j] - 1
        sizes = self.random.sample(range(1, FLARES + 1), FLARES)
        self.flares = [[sum(gaps[:n + 1]), sizes[n]] for n in range(FLARES)]    # [tick, how many burn]
        self.story.append({"flares": self.flares, "ticks": []})

    @property
    def over(self):
        return self.ascent == ASCENTS - 1 and self.tick == TICKS

    def state(self, seat):
        """What the agent of this seat receives. Lists are by flyer; the numbers of the flyers stay the same for the whole match."""
        return {
            "me": seat,
            "ascent": self.ascent,                      # 0 to 3
            "tick": self.tick,                          # played so far in this ascent, 0 to 143
            "flares": [list(flare) for flare in self.flares],   # [at the end of which tick, how many burn]: the 8 of this ascent
            "height": list(self.height),
            "speed": list(self.speed),                  # metres per tick, from where the next tick changes it
            "breath": list(self.breath),                # 0 to 100
            "falling": list(self.falling),              # ticks of fall left, 0 when flying
            "light": list(self.light),                  # so far in the match
        }

    def step(self, efforts):
        """One tick. `efforts[seat]`: a number; anything outside -1 to 1 counts as the nearest of the two."""
        efforts = list(efforts)
        for i in range(FLYERS):
            if self.falling[i]:
                self.falling[i] -= 1
                self.breath[i] = min(FULL, self.breath[i] + GAIN)
                self.height[i] = max(0.0, self.height[i] - BURN)
                self.speed[i] = -BURN if self.falling[i] else 0.0
                efforts[i] = 0.0
                continue
            effort = min(1.0, max(-1.0, efforts[i]), math.sqrt((self.breath[i] + GAIN) / COST))
            beat, dive = max(effort, 0.0), min(effort, 0.0)
            self.breath[i] = min(FULL, max(0.0, self.breath[i] + GAIN - COST * beat * beat))
            wanted = LIFT * beat * (1 - self.height[i] / 100) + DIVE * dive - SINK
            self.speed[i] += min(GRIP, max(-GRIP, wanted - self.speed[i]))
            self.height[i] += self.speed[i]
            if self.height[i] < 0:
                self.height[i] = self.speed[i] = 0.0
            efforts[i] = effort
        self.tick += 1
        higher = [sum(other > mine for other in self.height) for mine in self.height]
        for i in range(FLYERS):         # equal heights share the light of their places
            equals = higher.count(higher[i])
            self.light[i] += WORTH[self.ascent] * sum(max(LIT - higher[i] - n, 0) for n in range(equals)) / equals
        for tick, k in self.flares:
            if tick == self.tick:
                for i in range(FLYERS):
                    if higher[i] < k and self.height[i] > 0:
                        self.falling[i] = FALL
                        self.burns[i] += 1
        self.story[-1]["ticks"].append((list(self.height), list(efforts), list(self.falling), list(self.light)))
        if self.tick == TICKS and self.ascent < ASCENTS - 1:
            self._take_off()

    def scores(self):
        """By seat: the light earned so far, out of 100: 100 is the highest flyer at every tick played."""
        most = LIT * (TICKS * sum(WORTH[:self.ascent]) + self.tick * WORTH[self.ascent])
        return [100 * light / max(most, 1) for light in self.light]
