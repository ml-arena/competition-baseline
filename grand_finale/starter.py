import random

GRAVITY, SAFE = 8, 10       # from the rules: a shell under 10 ticks of age cannot burst or be caught


class Agent:
    def act(self, state):
        fire, burst = [], []
        for barge, x in enumerate(state["barges"]):                      # every loaded barge fires at a random rival barge
            if state["reload"][barge] == 0:
                flight = random.uniform(6, 8)                            # seconds in the air: always slow enough
                target = random.choice(state["rival_barges"])
                fire.append((barge, (target - x) / flight, GRAVITY / 2 * flight))
        for s in state["shells"]:                                        # a shell bursts when it catches two rival shells
            caught = [r for r in state["rival_shells"] if s["age"] >= SAFE and r["age"] >= SAFE
                      and (r["x"] - s["x"]) ** 2 + (r["y"] - s["y"]) ** 2 <= s["radius"] ** 2]
            if len(caught) >= 2:
                burst.append(s["id"])
        return {"fire": fire, "burst": burst}
