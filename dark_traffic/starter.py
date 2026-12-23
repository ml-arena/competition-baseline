"""Dark Traffic starter: sail to the first contract ship, tag towards a clear sound.

`act(state)` is called once per tick: 70 ticks a round, 4 rounds a match. Useful for a start:
  state["x"], state["y"]         your place in km: the box goes from -20 to 20 on both axes
  state["contracts"]             the ships to scan: 5 ticks within 1.5 km of one = 2 points
  state["hear"], state["doubt"]  sound no known ship explains, and its uncertainty: entry i looks towards 10 * i degrees
Angles are in degrees: 0 = towards +x, 90 = towards +y.
"""
import numpy as np


class Agent:
    def act(self, state):
        if state["ships"]:                            # first tick of a round: every ship, at all 71 ticks of the round
            self.tracks = state["ships"]["xy"]        # array (ships, 71, 2)
        action = {"heading": 0.0, "speed": 0.0, "tag": None}

        if state["contracts"]:
            # TODO: contracts[0] can be the farthest of the three. Go to the nearest one.
            ship = state["contracts"][0]
            # TODO: this chases the ship. You know its whole track: sail straight to where you can meet it.
            # A ship can still be outside the box: this drone then waits at the side.
            x, y = self.tracks[ship, state["t"] + 1]
            dx, dy = x - state["x"], y - state["y"]
            action["heading"] = np.degrees(np.arctan2(dy, dx))
            action["speed"] = min(1.2, np.hypot(dx, dy))        # km in one tick, 1.2 at most

        sound = state["hear"] / state["doubt"]        # how unusual each direction sounds
        # TODO: 8 waits for a very clear sound, so the rival is close. Try lower: more tags, and more misses.
        if sound.max() > 8:
            action["tag"] = 10.0 * sound.argmax()
        return action
