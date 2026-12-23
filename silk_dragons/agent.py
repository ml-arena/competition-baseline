"""Starter: fly to the nearest swarm, pass beside it, then turn until your head meets your own silk: the ring closes."""
import math


class Agent:
    def act(self, state):
        x, y = state["me"]["head"]
        dx, dy = state["me"]["dir"]
        swarms = state["swarms"]                            # [x, y, vx, vy, radius, count, lit_in, left]
        if not swarms:
            return [0.3, 0]
        near = min(swarms, key=lambda s: math.hypot(s[0] - x, s[1] - y))     # idea: count, lit_in and the rival matter too
        ahead, left = near[0] - x, near[1] - y
        distance = math.hypot(ahead, left)
        if distance < 2:
            return [0.85, 0]                                # turn left in a circle of radius 1.7 around it
        angle = math.atan2(dx * left - dy * ahead, dx * ahead + dy * left)     # where it is: > 0 to my left
        aim = angle - math.asin(1.6 / distance)             # keep it 1.6 to my left
        return [max(-1, min(1, 4 * aim)), 0]                # idea: boost (the second number) when it is far
