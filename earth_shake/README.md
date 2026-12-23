# Where Will the Earth Shake Next?

The notebook and the data of the ML-Arena challenge
[Where Will the Earth Shake Next?](https://ml-arena.com/viewchallenge/285): every morning, draw a map of
how likely each place on Earth is to be struck by an earthquake the next day.

| Notebook | | Colab |
|---|---|---|
| `agent_baseline.ipynb` | load the quakes since 2000, build a map, score it like the challenge on 1,080 past days, submit it | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ml-arena/competition-baseline/blob/main/earth_shake/agent_baseline.ipynb) |

**Contract:**

```python
class Agent:
    def forecast(self, day, quakes):
        # day: "2026-12-23", the day to forecast (UTC): tomorrow
        # quakes: [{"timestamp", "latitude", "longitude", "depth_km", "magnitude"}, ...], the last 365 days
        return weights                               # 90 rows of 180 numbers, one per cell of 2 degrees
```

`data/earthquakes.csv.gz` holds the quakes of magnitude 4 and above since 2000, with the columns of
`quakes`. Source: [USGS earthquake catalogue](https://earthquake.usgs.gov/fdsnws/event/1/) (public domain).
Credit: U.S. Geological Survey, ANSS Comprehensive Earthquake Catalog, and the seismic networks that
contribute to it. These maps are not for safety decisions.
