"""Starter: climb at a steady pace, and fold the wings when the sun is about to burn me."""


class Agent:
    def act(self, state):
        height, me = state["height"], state["me"]
        higher = sum(other > height[me] for other in height)       # how many fly above me
        for tick, burned in state["flares"]:
            if 0 < tick - state["tick"] <= 3 and higher < burned:  # a flare that would burn me
                return -1.0
        return 0.4                                                 # what the breath gives back
        # The breath does not count here yet: state["breath"], up to 100. When is it worth spending?
        # Folding the wings loses height to climb again. How early is needed, and how far down?
