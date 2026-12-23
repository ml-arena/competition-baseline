"""Catch the Lightning — the rules, as the platform applies them.

The sky is a grid of 0.5 degree cells, `ROWS` x `COLS`, seen by the GOES-19
satellite: row 0 is the southernmost (54 S), column 0 the westernmost (130 W).
A cell is a **storm cell** in an hour when it holds at least STORM_FLASHES
flashes. A rod catches every storm cell whose centre is within ROD_KM of it.

    score = 100 x (storm cells your rods catch) / (storm cells the best rods catch)

"The best rods" are `place(storms)` run on the sky that really came: RODS rods
put one after the other where they catch the most.

Only numpy is needed. This file is the one env.py imports: a score computed here
is the platform's.
"""
import numpy as np

SOUTH, WEST, STEP = -54.0, -130.0, 0.5
ROWS, COLS = 216, 220
LATS = SOUTH + STEP * (np.arange(ROWS) + 0.5)      # centre of each row
LONS = WEST + STEP * (np.arange(COLS) + 0.5)       # centre of each column
RODS = 20
ROD_KM = 250.0
STORM_FLASHES = 60
# The detector elements known to see flashes that are not there, each at the centre of the
# 3 x 3 block it spoils: on open sea, some months of the year, in one cell or on a corner.
FAULTS = ((-3.25, -22.25), (3.25, -127.75), (21.25, -28.75), (-21.25, -121.75))
ARTEFACT_HOURS, ARTEFACT_SHARE = 12, 2 / 3         # a new fault, see clean()
LEADS = (3, 6)                                     # hours after the newest one
EARTH_KM = 6371.0


def storms(flashes):
    """The storm cells of an hour (or of a stack of hours): 1.0 or 0.0 per cell."""
    return (np.asarray(flashes) >= STORM_FLASHES).astype(np.float64)


def clean(flashes, known):
    """A stack of consecutive hours (hours x ROWS x COLS) without the sensor's artefacts.

    The blocks of FAULTS are emptied at every hour. A new fault shows as one cell of an
    empty sky, hour after hour: it is lit in at least ARTEFACT_HOURS of the last 24 known
    hours, this one included, and holds over them more than ARTEFACT_SHARE of the flashes
    of its 3 x 3 block (a lasting storm fills its neighbours too). Its block is emptied that
    hour; only the past is used, so not in the first hours of a stack."""
    out = np.array(flashes)
    for lat, lon in FAULTS:
        r, c = int((lat - SOUTH) // STEP), int((lon - WEST) // STEP)
        out[:, r - 1:r + 2, c - 1:c + 2] = 0
    lit, total = np.zeros((ROWS, COLS), dtype=np.int64), np.zeros((ROWS, COLS), dtype=np.int64)
    hours = np.flatnonzero(known)
    for n, hour in enumerate(hours):
        lit += flashes[hour] > 0
        total += flashes[hour]
        if n >= 24:
            lit -= flashes[hours[n - 24]] > 0
            total -= flashes[hours[n - 24]]
        for r, c in np.argwhere(lit >= ARTEFACT_HOURS):
            around = np.s_[max(r - 1, 0):r + 2, max(c - 1, 0):c + 2]
            if total[r, c] > ARTEFACT_SHARE * total[around].sum():
                out[hour][around] = 0
    return out


def _discs():
    """The disc of a rod at the centre of each cell, as spans of columns: in row
    r + d - REACH it covers columns start to end - 1. Returned as positions in a map
    of COLS + 1 columns, shape (2 x REACH + 1, ROWS, COLS); start = end off the grid."""
    reach = int(ROD_KM / (EARTH_KM * np.radians(STEP))) + 1
    offsets, columns = np.radians(STEP * np.arange(COLS)), np.arange(COLS)
    start = np.zeros((2 * reach + 1, ROWS, COLS), dtype=np.int64)
    end = start.copy()
    for d in range(2 * reach + 1):
        for r in range(max(reach - d, 0), min(ROWS + reach - d, ROWS)):
            row = r + d - reach
            a, b = np.radians(LATS[r]), np.radians(LATS[row])
            cosine = np.sin(a) * np.sin(b) + np.cos(a) * np.cos(b) * np.cos(offsets)
            width = np.count_nonzero(cosine >= np.cos(ROD_KM / EARTH_KM))
            if width:
                start[d, r] = row * (COLS + 1) + np.maximum(columns - width + 1, 0)
                end[d, r] = row * (COLS + 1) + np.minimum(columns + width, COLS)
    return reach, start, end


_REACH, _START, _END = _discs()


def _sums(weights):
    """Sums along each row, from a leading 0: a span of columns is one difference."""
    return np.concatenate([np.zeros((len(weights), 1)), np.cumsum(weights, axis=1)], axis=1)


def reachable(weights):
    """What one rod at the centre of each cell would catch of `weights` (ROWS x COLS)."""
    sums = _sums(weights)
    return (sums.take(_END) - sums.take(_START)).sum(axis=0)


def covered(rods):
    """The cells within ROD_KM of at least one of `rods` ([[lat, lon], ...]): a boolean map."""
    out = np.zeros((ROWS, COLS), dtype=bool)
    lat, lon = np.radians(LATS)[:, None], np.radians(LONS)[None, :]
    for rod in rods:
        a, b = np.radians(rod[0]), np.radians(rod[1])
        out |= np.sin(a) * np.sin(lat) + np.cos(a) * np.cos(lat) * np.cos(lon - b) >= np.cos(ROD_KM / EARTH_KM)
    return out


def place(weights):
    """RODS rods for a map of expected storms, one after the other where they catch the
    most of what is left. Once nothing is left, the last rod is repeated."""
    left = np.array(weights, dtype=np.float64)
    if left.shape != (ROWS, COLS) or not np.isfinite(left).all() or (left < 0).any():
        raise ValueError(f"weights must be a {ROWS} x {COLS} map of numbers >= 0")
    sums, gain, rods = _sums(left), reachable(left), []
    for _ in range(RODS):
        r, c = np.unravel_index(int(gain.argmax()), gain.shape)
        if gain[r, c] <= 1e-9:
            break
        rods.append([float(LATS[r]), float(LONS[c])])
        # Only the rows within one reach of the rod change, and the gains within two.
        near = slice(max(r - _REACH, 0), r + _REACH + 1)
        around = slice(max(r - 2 * _REACH, 0), r + 2 * _REACH + 1)
        for start, end in zip(_START[:, r, c], _END[:, r, c]):
            left[start // (COLS + 1), start % (COLS + 1):start % (COLS + 1) + end - start] = 0.0
        sums[near] = _sums(left[near])
        gain[around] = (sums.take(_END[:, around]) - sums.take(_START[:, around])).sum(axis=0)
    rods = rods or [[0.0, -60.0]]
    return rods + [rods[-1]] * (RODS - len(rods))


def caught(rods, storm):
    """How many storm cells of the map `storm` the rods catch."""
    return float(np.asarray(storm)[covered(rods)].sum())


def score(rods, storm):
    """0 to 100 for one hour, or None when the sky had no storm cell. The board divides
    the sums over a week, not the hours one by one."""
    best = caught(place(storm), storm)
    return 100.0 * caught(rods, storm) / best if best else None


def smooth(x, sigma=1.2):
    """A Gaussian blur of a map, in cells, without scipy."""
    half = int(4 * sigma) + 1
    kernel = np.exp(-0.5 * (np.arange(-half, half + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    for axis in (0, 1):
        x = np.apply_along_axis(np.convolve, axis, x, kernel, mode="same")
    return x
