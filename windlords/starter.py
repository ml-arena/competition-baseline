"""Starter: each balloon goes to the height whose wind points best at the nearest zone."""
import math

SIX_HOURS = 6 * 3.6 / 111                                      # degrees flown in 6 hours by a wind of 1 m/s


class Agent:
    def reset(self, start):
        self.forecast = start["forecast"]                      # wind in m/s: [lead, level, y, x, (east, north)]

    def act(self, state):
        moves = []
        for balloon in state["me"]:
            x, y = balloon["x"], balloon["y"]
            zone = min(state["zones"], key=lambda z: math.dist((x, y), (z["x"], z["y"])))
            miss = []                                          # how far from the zone each height leaves us in 6 hours
            for level in range(6):                             # a forecast every 6 hours, a point every 2 degrees: the nearest
                east, north = self.forecast[round(state["hour"] / 6), level, round(y / 2), round(x / 2)]
                miss.append(math.dist((x + SIX_HOURS * east, y + SIX_HOURS * north), (zone["x"], zone["y"])))
            best = miss.index(min(miss))                       # 0 is the highest, 5 the lowest
            moves.append((best > balloon["level"]) - (best < balloon["level"]))       # -1 climbs, +1 sinks
        return moves
