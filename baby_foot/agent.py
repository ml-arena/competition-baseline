"""Starter: the man closest to the ball follows it, and kicks when it is in front of his foot."""
import random

ROD_X = [-52.5, -37.5, -7.5, 22.5]                                  # goalkeeper, defence, midfield, attack
MEN = [[0], [-12, 12], [-24, -12, 0, 12, 24], [-19, 0, 19]]         # y of the men of each rod when it is centred


class Agent:
    def __init__(self):
        self.aim = 0.0                                              # hit the ball this far off its middle: the shot leaves at an angle

    def act(self, state):
        x, y, vx, vy = state["ball"]                                # you attack to the right: their goal is at x = 60
        y -= self.aim
        action = []
        for rod in range(4):
            slide, angle, _, _ = state["mine"][rod]
            man = min((slide + m for m in MEN[rod]), key=lambda m: abs(m - y))
            ahead = x - ROD_X[rod]
            if ahead < 0:
                target = 70                                         # the ball is behind him: feet up, let it pass
            elif ahead < 8 and angle < -30 and abs(man - y) < 0.8:
                target = 60                                         # kick
                self.aim = random.uniform(-1.5, 1.5)
            else:
                target = -45                                        # feet back, ready
            action.append([slide + y - man, target])
        return action
