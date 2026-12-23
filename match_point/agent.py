"""Splinter, the starter fencer.

With the flame, it walks in and thrusts where the rival's match is not.
Without it, it crosses the rival's flame with its own match to take it.
"""
import math
import random

LATE = 7 / 30                    # seconds: the rival is seen as it was 0.23 s ago


class Agent:
    def act(self, see):
        # A new point, or my match was knocked aside: a new plan.
        if see["time"] == 0 or see["numb"] > 0:
            self.guard, self.thrust = random.uniform(0, 40), [1, 14, 27, -10]

        # Where the rival's hand and the tip of its match are now, if they went on as
        # I saw them (the angle as it was): how far from me, how high.
        reach = see["r_reach"] + see["r_v_reach"] * LATE
        height = see["r_height"] + see["r_v_height"] * LATE
        angle = math.radians(see["r_angle"])
        far = see["gap"] - see["r_v"] * LATE - reach - see["r_match"] * math.cos(angle)
        high = height + see["r_match"] * math.sin(angle)

        if see["fire"]:          # my match burns
            # Too far to touch: walk, the hand close to the body.
            if see["gap"] > 26 + see["match"]:
                return [1, 5, 19, self.guard]
            # Three times a second, choose again where to thrust: under the rival's
            # match when it is high, over it when it is low.
            if random.random() < 0.1:
                under = (height + high) / 2 > 19
                self.thrust = [1, 14, 11, 10] if under else [1, 14, 27, -10]
            return self.thrust

        # The rival's match burns: step back, my hand under its flame, my match
        # pointing up across it.
        hand = max(10, min(28, high - 5))
        aim = math.degrees(math.atan2(high + 3 - hand, max(far - 5, 1)))
        return [-1 if see["gap"] < 40 else 0, 5, hand, aim]
