# history.npz

Lightning over the Americas, hour by hour, for [Catch the Lightning](https://ml-arena.com).

| Array | Shape | Meaning |
|---|---|---|
| `hours` | hours | start of the hour, ISO, UTC |
| `strikes` | hours x 216 x 220, `uint16` | flashes in each cell of 0.5 degree; row 0 at 54 S, column 0 at 130 W |
| `known` | hours, `bool` | `False`: too few files of that hour exist, its map is 0 |

- **14** blocks of 10 consecutive days, 3,360 hours (5 unknown), spread over the seasons: from 2025-05-10, 2025-06-25,
  2025-08-10, 2025-10-01, 2025-11-20, 2026-01-05, 2026-02-10, 2026-03-20, 2026-05-05, 2026-06-20,
  2026-08-01, 2026-09-20, 2026-11-05 and 2026-12-12.
- **Sampling.** The satellite writes 180 files of 20 seconds an hour. These maps read 30 of them, the
  one that starts in the first 20 seconds of every even minute, and multiply the counts by 6: every
  count is a multiple of 6. The live maps of the challenge read all 180. Checked on
  14 days read both ways: 12 % of the storm cells of one map or the other are in one only, and the best
  20 rods of the sampled map catch 98.5 % of what the best rods of the full map catch.
- **Cleaning.** Flashes whose quality flag is 0 only, then `rods.clean`. It always empties the 3 x 3
  cells around four faulty detector elements, near 21 N 29 W, 21 S 122 W, 3 N 128 W and 3 S 22 W.
- **Source.** NOAA GOES-19 Geostationary Lightning Mapper, level 2 (`GLM-L2-LCFA`), public domain,
  read from the bucket `gcp-public-data-goes-19`.
