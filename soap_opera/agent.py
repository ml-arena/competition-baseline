"""Starter: count the sides. Pinch the wall that takes sides from the rival's bubbles and gives sides to mine."""


class Agent:
    def play(self, state):
        ring, sign = state["ring"], [1 - 2 * c for c in state["colour"]] + [0]     # 1: mine, -1: the rival's, 0: the glass
        best, move = -9, None
        for a in range(48):
            for i, b in enumerate(ring[a]):
                c, d = ring[a][i - 1], ring[a][(i + 1) % len(ring[a])]      # the two at the ends of the wall between a and b
                if a > b or [a, b] in state["fresh"] or c == d or c in ring[d]:
                    continue                                                # seen already, or a wall that cannot be pinched
                gain = sign[c] + sign[d] - sign[a] - sign[b]                # c and d gain a side, a and b lose one
                if gain > best:
                    best, move = gain, (a, b)
        return move
