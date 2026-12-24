"""Interleave discrete winding and finger moves with ordinary pixel trials."""
from geometry.tunable_lc import ARMS, FINGERS


class ResonatorMoves:
    def __init__(self, rng):
        self.rng = rng
        self.pending = []
        self.countdown = 0

    def cycle(self):
        singles = []
        for group in (ARMS, FINGERS):
            for i in self.rng.permutation(group):
                for side in self.rng.permutation((0,69)):
                    singles.append((int(i+side),))
        # Span larger capacitance changes in addition to single-finger moves.
        for idx, (side, step) in enumerate(((0,3),(69,3),(0,2),(69,2))):
            singles.insert(3+idx*6, tuple(side+i for i in FINGERS[::step]))
        return singles

    def interleave(self, pixels, selected):
        if not self.pending:
            self.pending = self.cycle()
        remaining = len(self.pending)
        for move in pixels:
            if self.countdown == 0 and remaining:
                ids = self.pending.pop(0)
                remaining -= 1
                if not self.pending:
                    self.pending = self.cycle()
                # A batch only removes or only restores metal in one proposal.
                if not all(i in selected for i in ids):
                    ids = tuple(i for i in ids if i not in selected)
                self.countdown = 3
                yield tuple((-1,i) for i in ids)
            self.countdown = max(0,self.countdown-1)
            yield move
