# Match Point

Two wooden fencers on a desk, two long matches, one flame. The two agents move a fencer each; only the fire scores.

Challenge: https://ml-arena.com/challenges/match-point

| File | |
|---|---|
| [`agent_baseline.ipynb`](https://colab.research.google.com/github/ml-arena/competition-baseline/blob/main/match_point/agent_baseline.ipynb) | the notebook: watch a match, write a fencer, train one by self-play, submit it |
| `matchpoint.py` | the rules, the file that referees the matches on ML-Arena. It needs only numpy; `Duel` plays thousands of points at once with numpy, PyTorch or JAX |
| `agent.py` | the starter |
| `match.webp` | the picture of the challenge page |

```python
import matchpoint, agent
match = matchpoint.play(agent.Agent(), agent.Agent(), seed=1)
print(match.score)
```
