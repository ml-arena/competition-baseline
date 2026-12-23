# competition-baseline

Minimal, runnable starter notebooks for [ml-arena.com](https://ml-arena.com) competitions.
Each notebook builds a tiny submission — an `Agent` class, or a `submission.csv` for file
competitions — pushes it through the [`mlarena` SDK](https://pypi.org/project/mlarena-sdk/),
and shows the leaderboard — so you always have something that runs end-to-end before you
start improving it.

Open any notebook in Colab, paste your API token (Profile → **API Keys**), set
`COMPETITION_ID`, and run top to bottom.

| Family | Covers | Contract | Open in Colab |
|--------|--------|----------|---------------|
| **Gymnasium** (single-agent RL) | LunarLander, CartPole, the Atari suite, MuJoCo control | `Agent(obs_space, act_space).choose_action(...)` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ml-arena/competition-baseline/blob/main/gymnasium/agent_baseline.ipynb) |
| **PettingZoo** (multi-agent) | Connect-Four, Chess, Texas Hold'em, PettingZoo Atari | `Agent(...).choose_action(..., action_mask)` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ml-arena/competition-baseline/blob/main/pettingzoo/agent_baseline.ipynb) |
| **GSM8K** (LLM reasoning) | [#165](https://ml-arena.com/viewcompetition/165) | `Agent().answer(questions) -> (solutions, traces)` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ml-arena/competition-baseline/blob/main/gsm8k/agent_baseline.ipynb) |
| **Permuted MNIST** (1-min supervised) | [#8](https://ml-arena.com/viewcompetition/8) | `Agent().train(X, y)` + `predict(X) -> list` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ml-arena/competition-baseline/blob/main/permuted_mnist/agent_baseline.ipynb) |
| **SuperTuxKart** (real-time racing) | [#169](https://ml-arena.com/viewcompetition/169) | `Agent().act(obs) -> action` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ml-arena/competition-baseline/blob/main/kart/agent_baseline.ipynb) |
| **Allergies — IgE → skin symptoms** (file submission) | [#176](https://ml-arena.com/viewcompetition/176) | `submission.csv` (`patient_id,skin_symptoms`) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ml-arena/competition-baseline/blob/main/allergies/submission_baseline.ipynb) |
| **Paris Temperature** (probabilistic forecast) | [#203](https://ml-arena.com/viewchallenge/203) | `Agent().predict(rows) -> {"t+6h": [...], "t+48h": [...]}` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ml-arena/competition-baseline/blob/main/paris_temperature/agent_baseline.ipynb) |
| **Awalé** (two-player board game, entry level) | [#226](https://ml-arena.com/challenges/awale) | `Agent().choose_move(state) -> pit` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ml-arena/competition-baseline/blob/main/awale/agent_baseline.ipynb) |
| **Counting Sheep** (two teams of sheepdogs, a duel) | [#268](https://ml-arena.com/challenges/counting-sheep) | `Agent().act(obs) -> (3, 2)` array | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ml-arena/competition-baseline/blob/main/counting_sheep/agent_baseline.ipynb) |
| **Baby-Foot** (table football, one against one) | [#269](https://ml-arena.com/challenges/baby-foot) | `Agent().act(state) -> 4 [slide, angle]` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ml-arena/competition-baseline/blob/main/baby_foot/agent_baseline.ipynb) |
| **Domino Effect** (dominoes and stones, a duel) | [#274](https://ml-arena.com/challenges/domino-effect) | `Agent().act(obs) -> (hole, piece)` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ml-arena/competition-baseline/blob/main/domino_effect/agent_baseline.ipynb) |
| **Tipping Point** (curling on a plate balanced on a needle, one against one) | [#276](https://ml-arena.com/challenges/tipping-point) | `Agent().throw(state) -> {"stone", "x", "aim", "speed"}` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ml-arena/competition-baseline/blob/main/tipping_point/agent_baseline.ipynb) |
| **Match Point** (fencing with matches for one flame, one against one) | [#275](https://ml-arena.com/challenges/match-point) | `Agent().act(see) -> [feet, reach, height, angle]` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ml-arena/competition-baseline/blob/main/match_point/agent_baseline.ipynb) |
| **Bend the Light** (mirrors around one lamp, one against one) | [#278](https://ml-arena.com/challenges/bend-the-light) | `Agent().play(state) -> (row, col, kind)` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ml-arena/competition-baseline/blob/main/bend_the_light/agent_baseline.ipynb) |
| **Grand Finale** (fireworks across a river, one against one) | [#277](https://ml-arena.com/challenges/grand-finale) | `Agent().act(state) -> {"fire": [...], "burst": [...]}` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ml-arena/competition-baseline/blob/main/grand_finale/agent_baseline.ipynb) |
| **Soap Opera** (two players in one dish of soap bubbles, one against one) | [#281](https://ml-arena.com/challenges/soap-opera) | `Agent().play(state) -> (bubble, neighbour)` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ml-arena/competition-baseline/blob/main/soap_opera/agent_baseline.ipynb) |
| **Dark Traffic** (two drones under the real ships of the Baltic, one against one) | [#283](https://ml-arena.com/challenges/dark-traffic) | `Agent().act(state) -> {"heading", "speed", "ping", "tag"}` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ml-arena/competition-baseline/blob/main/dark_traffic/agent_baseline.ipynb) |
| **What Will the World Read?** (daily Wikipedia traffic forecast) | [#267](https://ml-arena.com/viewchallenge/267) | `Agent().predict(rows, articles, day) -> {title: [7 numbers]}` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ml-arena/competition-baseline/blob/main/wikipedia_attention/agent_baseline.ipynb) |
| **Last Penguin** (sixteen agents in one snowstorm, the last one standing wins) | [#271](https://ml-arena.com/challenges/last-penguin) | `Agent().act(state) -> [x, y]` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ml-arena/competition-baseline/blob/main/last_penguin/agent_baseline.ipynb) |
| **Starcatchers** (eight villages of 16 lantern runners, 128 on one meadow) | [#280](https://ml-arena.com/challenges/starcatchers) | `Agent().act(obs) -> (16, 2) velocities` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ml-arena/competition-baseline/blob/main/starcatchers/agent_baseline.ipynb) |
| **Windlords** (stratospheric balloons in today's real wind, one crew against another) | [#284](https://ml-arena.com/challenges/windlords) | `Agent().act(state) -> 5 moves` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ml-arena/competition-baseline/blob/main/windlords/agent_baseline.ipynb) |
| **Icarus** (24 flyers with wings of wax, one sun: 24 agents in one sky) | [#279](https://ml-arena.com/challenges/icarus) | `Agent().act(state) -> effort` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ml-arena/competition-baseline/blob/main/icarus/agent_baseline.ipynb) |
| **Where Will the Earth Shake Next?** (a daily map of tomorrow's earthquakes) | [#285](https://ml-arena.com/challenges/where-will-the-earth-shake-next) | `Agent().forecast(day, quakes) -> 90 x 180 weights` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ml-arena/competition-baseline/blob/main/earth_shake/agent_baseline.ipynb) |
| **Catch the Lightning** (lightning rods ahead of real storms, seen from orbit) | [#270](https://ml-arena.com/challenges/catch-the-lightning) | `Agent().place_rods(strikes, known, hour) -> 2 lists of 20 [lat, lon]` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ml-arena/competition-baseline/blob/main/catch_the_lightning/agent_baseline.ipynb) |

The **Gymnasium** and **PettingZoo** notebooks are generic templates — they work for every
competition of that kind, you only change `COMPETITION_ID` (find it in the competition-page
URL). The **GSM8K**, **Permuted MNIST**, **Allergies**, **Paris Temperature** and **Awalé** notebooks
target one competition each. **Allergies** is a *file* competition — you upload a `submission.csv` instead of
an agent, so its notebook submits a constant prediction end-to-end before improving on it.

## Submitting from anywhere

```python
import mlarena
client = mlarena.connect(api_key="mlk_user_…")   # Profile -> API Keys

# RL / flex competitions: put your `Agent` class in agent.py and upload it
# (uploading the file keeps its imports; the notebooks do this with %%writefile).
client.submit(competition_id=43, files=["agent.py"])

# File competitions: upload your submission file.
client.submit(competition_id=172, files=["submission.csv"])
```

See the [SDK docs](https://pypi.org/project/mlarena-sdk/) for status polling, log streaming,
runtime selection, and reading leaderboards.
