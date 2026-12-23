"""Starter: walk to the middle of the pack."""
import math


class Agent:
    def act(self, state):
        x, y, vx, vy, heat = state["me"]
        pack = [other for other in state["others"] if other[4] > 0]     # heat 0: out
        dx = sum(other[0] for other in pack) / len(pack) - x
        dy = sum(other[1] for other in pack) / len(pack) - y
        distance = max(math.hypot(dx, dy), 0.6)                         # slow down over the last 0.6 m
        return [dx / distance, dy / distance]
        # The wind does not count here yet: state["wind"] now, state["turns"] for the next 20 s.
        # The middle of the pack is warm, and the place just downwind of it warmer still. Where will that be after the turn?
