"""Connected pixel moves and round-robin exploration of the design area."""
from collections import defaultdict, deque


class RegionalMoves:
    def __init__(self, shape, cells):
        self.shape = shape
        self.sectors = tuple(min(5, n) for n in shape)
        self.cursor = 0
        by_sector = defaultdict(lambda: defaultdict(list))
        allowed = set(cells)
        forms = [((0, 0),)]
        for n in (2, 3, 4):
            forms.extend([tuple((0, i) for i in range(n)), tuple((i, 0) for i in range(n))])
        forms.extend([((0, 0), (1, 0), (1, 1)), ((0, 0), (0, 1), (1, 1)),
                      ((0, 0), (0, 1), (1, 0), (1, 1))])
        for r, c in cells:
            sector = self.region((r, c))
            for form in forms:
                move = tuple((r+dr, c+dc) for dr, dc in form)
                if all(cell in allowed for cell in move):
                    by_sector[sector][len(move)].append(move)
        self.buckets = tuple(by_sector[sector] for sector in sorted(by_sector))

    def region(self, cell):
        return tuple(c*s//n for c, s, n in zip(cell, self.sectors, self.shape))

    def sweep(self, rng):
        # Continue at the next region even when greedy accepts early.
        n = len(self.buckets)
        slots = deque((self.cursor+i) % n for i in range(n))
        streams = {}
        while slots:
            region = slots.popleft()
            if region not in streams:
                sizes = list(self.buckets[region].values())
                ordered = deque((moves, iter(rng.permutation(len(moves))))
                                for i in rng.permutation(len(sizes)) for moves in (sizes[i],))
                streams[region] = ordered
            active = streams[region]
            while active:
                moves, order = active.popleft()
                index = next(order, None)
                if index is not None:
                    active.append((moves, order))
                    slots.append(region)
                    self.cursor = (region+1) % n
                    yield moves[index]
                    break
