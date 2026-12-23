"""Starter: try every action on the light, keep the one that pays the most now."""


def flash(board):
    """What the lamp pays now: my points minus the rival's. My half is on the left."""
    gain = 0
    for dr in (-1, 1):
        r, c, dc, hits = 6 + dr, 6, 0, 0
        while 0 <= r < 13 and 0 <= c < 13 and board[r][c] != "*":
            if board[r][c] != ".":
                dr, dc = (-dc, -dr) if board[r][c] == "/" else (dc, dr)
                hits += 1
            r, c = r + dr, c + dc
        if (r, c) != (6, 6):
            gain += hits if c < 6 else -hits if c > 6 else 0
    return gain


class Agent:
    def play(self, state):
        board, best = state["board"], None
        for r, c in state["light"]:
            old = board[r][c]
            if state["owner"][r][c] == -1 or [r, c] == state["last"]:
                continue                # the rival's mirror, or the one that was just played
            for kind in "/\\":
                if kind != old:
                    board[r][c] = kind
                    gain = flash(board)
                    if best is None or gain > best[0]:
                        best = gain, r, c, kind
            board[r][c] = old
        if best:
            return best[1:]
        return next((r, c, "/") for r in range(13) for c in range(13) if board[r][c] == ".")
