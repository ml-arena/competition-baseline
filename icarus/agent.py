"""Starter: climb at a steady pace, and fold the wings when the sun is about to burn me."""


class Agent:
    def act(self, state):
        height, me = state["height"], state["me"]
        higher = sum(other > height[me] for other in height)            # how many fly above me
        for tick, burned in state["flares"]:
            if 0 < tick - state["tick"] <= 3 and higher < burned:       # a flare in 3 ticks or less, and I am among those it burns
                return -1.0
        return 0.4                                                      # about what the breath gives back at each tick
        # The breath does not count here yet: state["breath"], up to 100. When is it worth spending?
        # Folding the wings loses height that has to be climbed again. How early is needed, and how far down?
