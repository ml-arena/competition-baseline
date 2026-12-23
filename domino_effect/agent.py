"""Domino Effect, the starter: play the move after which you would lead the most if both players pushed now."""


class Agent:
    def act(self, obs):
        return obs["moves"][obs["leads"].argmax()]
