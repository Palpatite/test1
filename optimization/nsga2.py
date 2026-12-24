"""Steady-state binary NSGA-II selection using existing pixel mutation operators."""
import numpy as np

from optimization.genetic import Population


def objectives(metrics, target):
    if metrics.get('scoring_mode') == 'lower_stop_s21':
        return (metrics['lower_stop_s21_db'], metrics['worst_s11_db'],
                -metrics['worst_pass_s21_db'], metrics['upper_stop_s21_db'])
    if metrics.get('scoring_mode', 'all') != 'all':
        return (metrics['total'],)
    stops = tuple(item['worst_s21_db']-target.stop_s21_max_db
                  for item in metrics.get('stopband_metrics', ()))
    if not stops:
        stops = (metrics['worst_stop_s21_db']-target.stop_s21_max_db,)
    return (metrics['worst_s11_db']-target.pass_s11_max_db,
            target.pass_s21_min_db-metrics['worst_pass_s21_db'],
            *stops)


def rank_and_crowding(vectors, feasibility):
    vectors = np.asarray(vectors, float)
    count = len(vectors)
    dominates = [[] for _ in range(count)]
    incoming = np.zeros(count, int)
    ranks = np.zeros(count, int)
    for a in range(count):
        for b in range(count):
            if a == b:
                continue
            better = (feasibility[a] < feasibility[b] or feasibility[a] == feasibility[b]
                      and np.all(vectors[a] <= vectors[b]) and np.any(vectors[a] < vectors[b]))
            if better:
                dominates[a].append(b)
                incoming[b] += 1
    fronts = []
    front = list(np.flatnonzero(incoming == 0))
    while front:
        fronts.append(front)
        nxt = []
        for a in front:
            ranks[a] = len(fronts)-1
            for b in dominates[a]:
                incoming[b] -= 1
                if incoming[b] == 0:
                    nxt.append(b)
        front = sorted(nxt)
    crowding = np.zeros(count)
    for front in fronts:
        if len(front) <= 2:
            crowding[front] = np.inf
            continue
        for axis in range(vectors.shape[1]):
            ordered = sorted(front, key=lambda i: (vectors[i, axis], i))
            span = vectors[ordered[-1], axis]-vectors[ordered[0], axis]
            if span == 0:
                continue
            crowding[ordered[0]] = crowding[ordered[-1]] = np.inf
            for j in range(1, len(ordered)-1):
                crowding[ordered[j]] += (vectors[ordered[j+1], axis]-vectors[ordered[j-1], axis])/span
    return ranks, crowding


class NSGAPopulation(Population):
    """Non-dominated sorting, crowding survival and binary tournament parents."""
    def __init__(self, shape, cells, rng, size, target):
        super().__init__(shape, cells, rng, size)
        self.target = target
        self.records = {}
        self.quality = {}

    @staticmethod
    def key(mask):
        return np.packbits(mask).tobytes()

    def _sort(self):
        data = [self.records[self.key(m)] for _, m in self.members]
        ranks, distances = rank_and_crowding([d['objectives'] for d in data],
                                              [d['metrics']['rank'][0] for d in data])
        return ranks, distances

    def offer(self, mask, metrics, scattering):
        key = self.key(mask)
        if key in self.records:
            return
        self.members.append((tuple(metrics['rank']), np.array(mask, bool, copy=True)))
        self.records[key] = dict(metrics=dict(metrics), objectives=objectives(metrics, self.target),
                                 scattering=np.array(scattering, copy=True))
        ranks, distances = self._sort()
        ordered = sorted(range(len(self.members)),
                         key=lambda i: (ranks[i], -distances[i], self.members[i][0], i))[:self.size]
        self.members = [self.members[i] for i in ordered]
        keys = {self.key(m) for _, m in self.members}
        self.records = {k: v for k, v in self.records.items() if k in keys}
        ranks, distances = self._sort()
        self.quality = {self.key(m): (int(ranks[i]), -float(distances[i]))
                        for i, (_, m) in enumerate(self.members)}

    def _parent(self):
        a, b = self.rng.integers(len(self.members), size=2)
        i = min((int(a), int(b)), key=lambda j: self.quality[self.key(self.members[j][1])])
        return self.members[i][1]

    def front(self):
        return [dict(mask=m.copy(), **self.records[self.key(m)]) for _, m in self.members
                if self.quality[self.key(m)][0] == 0]
