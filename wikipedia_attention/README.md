# What Will the World Read?

The notebook and the data of the ML-Arena challenge
[What Will the World Read?](https://ml-arena.com/viewchallenge/267): every day, forecast the
views of the 200 most-read articles of English Wikipedia on each of the next 7 days.

| Notebook | | Colab |
|---|---|---|
| `agent_baseline.ipynb` | load the past lists, train a linear model, score it like the challenge, submit it | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ml-arena/competition-baseline/blob/main/wikipedia_attention/agent_baseline.ipynb) |

**Contract:**

```python
class Agent:
    def predict(self, rows, articles, day):
        df = pd.DataFrame(rows)                      # day, article, views: the last 28 lists
        return {title: [v1, ..., v7], ...}           # views on day + 1 ... day + 7, for each title of `articles`
```

`data/top_articles.csv.gz` holds the past lists, one row per article and day, the columns of
`rows`. Source: [Wikimedia Pageviews API](https://doc.wikimedia.org/generated-data-platform/aqs/analytics-api/reference/page-views.html)
(CC0), articles only. Read it with `pd.read_csv(..., keep_default_na=False)`: `NaN` is an article.
