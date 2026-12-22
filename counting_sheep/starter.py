"""Counting Sheep starter: each dog runs behind the nearest awake sheep and pushes it home.

`act(obs)` is called 5 times a second and returns the velocity (vx, vy) of your 3 dogs, in m/s.
The meadow is 84 m x 60 m and your gate is always on the left, at x = 0. Useful for a start:
  obs["sheep"]  one row per sheep: x, y, vx, vy, fear, energy, nerve (energy 0 = sleepy)
  obs["dogs"]   one row per dog of yours: x, y, vx, vy (obs["rivals"]: the other team's)
"""
import numpy as np

GATE = np.array([0.0, 30.0])      # the middle of your gate


class Agent:
    def act(self, obs):
        sheep, dogs = obs["sheep"], obs["dogs"]
        velocities = np.zeros((3, 2))
        # A sleepy sheep ignores dogs, and it walks to YOUR gate if it stands in your half (x < 42).
        # So the sheep to push are the awake ones that are not deep in your half yet (30 is a guess: try others).
        awake = sheep[:, 5] > 0
        targets = sheep[awake & (sheep[:, 0] > 30), :2]
        if len(targets) == 0:
            return velocities     # nothing to push: wait
        for i in range(3):
            dog = dogs[i, :2]
            # TODO: two dogs often choose the same sheep. Give each dog its own, or its own part of the meadow.
            distances = np.linalg.norm(targets - dog, axis=1)
            target = targets[distances.argmin()]
            # A sheep runs away from the dog: stand behind it, on the line from the gate through the sheep.
            # TODO: on the way there the dog scares the sheep the wrong way. Run around it.
            away = (target - GATE) / np.linalg.norm(target - GATE)
            behind = target + 5 * away
            velocities[i] = 4 * (behind - dog)     # the top speed is 14 m/s, faster is cut to that
        # TODO: sheep follow each other. Push a whole flock, and be there when the next one lands (obs["next"]).
        return velocities
