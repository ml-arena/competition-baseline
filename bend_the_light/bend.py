"""Bend the Light: the rules, the file that referees the matches. `bend.c` is the same in C.

Rows and columns go from 0 to 12, row 0 at the top. Player 0 is Amber, the left half; player 1 is Blue, the right half.
An action is (row, col, kind), kind "/" or "\\\\": it sets a mirror on an empty cell, or turns one that is yours or neutral.

    game = Game(new_start(random.Random(1)), opener=0)
    while not game.over:
        side = game.player
        action = agents[side].play(game.state(side))        # the board as this player sees it, its half on the left
        game.play(*unturn(action, side))                    # the same action on the real board
"""
SIZE = 13
LAMP = (6, 6)
ACTIONS = 59            # in a game: one for the first turn, two for each of the 29 others
CLOCK = 40.0            # seconds of thinking per player for the two games of a match
PAIRS = 4
KINDS = ("/", "\\")


def new_start(rng):
    """The eight neutral mirrors of a match, [(row, col, kind), ...]: each is followed by its reflection."""
    start = []
    while len(start) < 2 * PAIRS:
        r, c, kind = rng.randrange(SIZE), rng.randrange(SIZE // 2), rng.choice(KINDS)
        if all((r, c) != mirror[:2] for mirror in start):
            start += [(r, c, kind), unturn((r, c, kind), 1)]
    return start


def unturn(action, side):
    """An action of `side`, from the board it sees to the real one (and back)."""
    r, c, kind = action
    return (r, SIZE - 1 - c, "\\" if kind == "/" else "/") if side else (r, c, kind)


def trace(board):
    """The two beams of the lamp, up then down: the cells each one crosses in order (without the lamp), its hits, the last cell
    before it leaves the board (None: it came back to the lamp), and the player it pays (None: nobody)."""
    beams = []
    for dr in (-1, 1):
        dc, (r, c), cells, hits = 0, LAMP, [], 0
        while True:
            r, c = r + dr, c + dc
            if (r, c) == LAMP:
                exit = pays = None
                break
            if not (0 <= r < SIZE and 0 <= c < SIZE):
                exit = cells[-1]
                pays = None if c == LAMP[1] else int(c > LAMP[1])
                break
            cells.append([r, c])
            if board[r][c] == "/":
                dr, dc, hits = -dc, -dr, hits + 1
            elif board[r][c] == "\\":
                dr, dc, hits = dc, dr, hits + 1
        beams.append({"cells": cells, "hits": hits, "exit": exit, "pays": pays})
    return beams


class Game:
    """`board` holds "." (empty), "/", "\\\\" and "*" (the lamp); `owner` 0 nobody, 1 Amber, 2 Blue; `player` is the one to act;
    `left` the actions left; `last` the mirror nobody may turn now; `beams` where the light goes now."""

    def __init__(self, start, opener, before=(0, 0)):
        self.board = [["."] * SIZE for _ in range(SIZE)]
        self.owner = [[0] * SIZE for _ in range(SIZE)]
        self.board[LAMP[0]][LAMP[1]] = "*"
        for r, c, kind in start:
            self.board[r][c] = kind
        self.opener = self.player = opener
        self.last, self.left = None, ACTIONS
        self.score, self.before = [0, 0], list(before)      # Amber, Blue: in this game, in the other one
        self.clock = [CLOCK, CLOCK]                         # the env's to update
        self.actions = []                                   # [player, row, col, kind], from the first one
        self.beams = trace(self.board)

    @property
    def over(self):
        return self.left == 0

    def why_not(self, r, c, kind):
        """None when the player to act may play this, or the reason."""
        if self.over:
            return "the game is over"
        if not (0 <= r < SIZE and 0 <= c < SIZE):
            return "this cell is not on the board"
        if kind not in KINDS:
            return "a mirror is / or \\"
        if (r, c) == LAMP:
            return "this is the lamp"
        if self.board[r][c] == ".":
            return None
        if self.owner[r][c] == 2 - self.player:
            return "this mirror is the rival's"
        if self.last == [r, c]:
            return "the previous action set or turned this mirror"
        if self.board[r][c] == kind:
            return "this mirror already stands that way"
        return None

    def legal(self, r, c, kind):
        return self.why_not(r, c, kind) is None

    def play(self, r, c, kind):
        """None, or {"pay": [Amber, Blue], "beams": trace(board)} when the action ends a turn."""
        reason = self.why_not(r, c, kind)
        if reason:
            raise ValueError(f"({r}, {c}, {kind}): {reason}")
        if self.board[r][c] == ".":
            self.owner[r][c] = self.player + 1
        self.board[r][c] = kind
        self.actions.append([self.player, r, c, kind])
        self.last = [r, c]
        self.left -= 1
        self.beams = trace(self.board)
        if self.left % 2:                                   # the first of the two actions of a turn
            return None
        pay = [sum(beam["hits"] for beam in self.beams if beam["pays"] == side) for side in (0, 1)]
        self.score = [self.score[side] + pay[side] for side in (0, 1)]
        self.player = 1 - self.player
        return {"pay": pay, "beams": self.beams}

    def state(self, side):
        """What the agent of `side` reads: its half is on the left, so Blue sees the board reflected."""
        def column(c):
            return SIZE - 1 - c if side else c

        turned = {"/": "\\", "\\": "/"} if side else {}
        whose = {0: 0, side + 1: 1, 2 - side: -1}
        light = dict.fromkeys((r, column(c)) for beam in self.beams for r, c in beam["cells"])
        return {
            "board": [[turned.get(cell, cell) for cell in (row[::-1] if side else row)] for row in self.board],
            "owner": [[whose[cell] for cell in (row[::-1] if side else row)] for row in self.owner],
            "last": self.last and [self.last[0], column(self.last[1])],
            "light": [list(cell) for cell in light],
            "score": [self.score[side], self.score[1 - side]],
            "before": [self.before[side], self.before[1 - side]],
            "game": self.opener,                            # Amber opens the first game of a match, Blue the second
            "left": self.left,
            "turn_left": 2 - self.left % 2,
            "clock": self.clock[side],
        }


def play_match(amber, blue, start):
    """The two games of a match between two agents, without a clock."""
    games, before = [], (0, 0)
    for opener in (0, 1):
        game = Game(start, opener, before)
        while not game.over:
            side = game.player
            game.play(*unturn((amber, blue)[side].play(game.state(side)), side))
        games.append(game)
        before = game.score
    return games
