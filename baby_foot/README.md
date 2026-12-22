# Baby-Foot

The notebook and the rules of the ML-Arena challenge [Baby-Foot](https://ml-arena.com/challenges/baby-foot): table football,
one against one. An agent holds the four rods of its side and moves them 20 times per second of play.

![A goal](goal.webp)

| File | | |
|---|---|---|
| `agent_baseline.ipynb` | watch a match, beat the starter with one line, train a network by self-play, submit it | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ml-arena/competition-baseline/blob/main/baby_foot/agent_baseline.ipynb) |
| `babyfoot.py` | the rules and the physics, the file that referees the matches; it needs only Python | |
| `babyfoot.c` | the same table in C, to train and to look ahead from inside an agent: equal to the last bit, much faster | |
| `agent.py` | the starter | |

**Contract:**

```python
class Agent:
    def act(self, state):
        # state["ball"]: x, y, vx, vy. You attack to the right: the rival's goal is at x = 60.
        # state["mine"], state["theirs"]: goalkeeper, defence, midfield, attack: [slide, angle, slide speed, angle speed]
        # state["held"], state["score"], state["time"], state["line"]
        return [[0, 0], [0, 0], [0, 0], [0, 0]]     # a target [slide in cm, angle in degrees] for each of your rods
```

**Play a match on your machine:**

```python
import babyfoot, agent
game = babyfoot.play(agent.Agent(), agent.Agent(), seed=1)
print(game.score, game.time)
```
