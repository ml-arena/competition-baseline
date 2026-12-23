"""Starcatchers, the starter: every runner takes the star it can be under first, and goes home with two."""
import numpy as np

HOME = np.array([0.0, -50.0])
SPEED = 6.0


class Agent:
    def act(self, obs):
        pos, carry, stars = obs["pos"][0], obs["carry"][0], obs["stars"]
        to_home = HOME - pos
        time_left = 48 - obs["t"]
        full = (carry >= 2) | (carry > 0) & (time_left < np.linalg.norm(to_home, axis=1) / 5 + 1)

        orders = to_home.copy()                                     # with nothing better to do, go home
        # when[k, s]: the seconds before runner k has star s: it must get there, and the star must have landed
        walk = np.linalg.norm(stars[None, :, :2] - pos[:, None], axis=2) / SPEED
        when = np.maximum(walk, stars[:, 2])
        when[walk > stars[:, 2] + 6] = np.inf                       # burnt out before we are there
        when[full] = np.inf
        while when.size and np.isfinite(when.min()):                # the soonest pair first, then without this runner and this star
            runner, star = np.unravel_index(when.argmin(), when.shape)
            wait = obs["mode"][0, runner] == 0 and stars[star, 2] > walk[runner, star] + 0.5
            orders[runner] = 0 if wait else stars[star, :2] - pos[runner]       # a lantern burns only outside: leave just in time
            when[runner], when[:, star] = np.inf, np.inf
        return orders * 5                                           # m/s; the referee cuts it to the top speed
