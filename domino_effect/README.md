# Domino Effect

The notebook and the rules of the ML-Arena challenge [Domino Effect](https://ml-arena.com/challenges/domino-effect): two agents
fill the 60 holes of a web of dominoes, with a domino, which lets a wave through, or with a stone, which stops it. Then both push.
Each domino belongs to the wave that reaches it first.

![Two waves cross the table](domino_effect.webp)

| File | | |
|---|---|---|
| `agent_baseline.ipynb` | draw a table, play a match, write a Monte Carlo player that beats the starter, submit it | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ml-arena/competition-baseline/blob/main/domino_effect/agent_baseline.ipynb) |
| `domino.py` | the rules, the file that referees the matches; it needs only numpy | |
| `agent.py` | the starter | |

**Contract:**

```python
class Agent:
    def act(self, obs):
        # obs["moves"]: every legal move, (hole, piece): piece 1 is a domino, 2 a stone
        # obs["leads"]: for each of them, your dominoes minus your rival's if both pushed right after it
        # obs["web"], obs["pieces"], obs["me"], obs["leg"], obs["ahead"], obs["clock"]
        return obs["moves"][obs["leads"].argmax()]
```

**Play a match on your machine:**

```python
import domino, agent
total, record = domino.play(agent.Agent(), agent.Agent(), seed=1)
print(total)
```
