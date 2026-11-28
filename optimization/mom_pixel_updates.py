"""Preview and commit low-rank changes to active branches of a MoM PNGF table."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve


@dataclass
class Trial:
    version: int
    ids: np.ndarray
    scattering: np.ndarray
    kind: str = 'none'
    keep: np.ndarray = None
    cross: np.ndarray = None
    pivot: np.ndarray = None


class FrequencyState:
    def __init__(self, table, ids, refresh_every=32):
        self.table = table
        self.refresh_every = refresh_every
        self.version = 0
        self.updates = 0
        self._reset(ids)

    def _reset(self, ids):
        self.ids = np.asarray(ids, dtype=int).copy()
        if len(self.ids):
            self.inverse = solve(self.table.block(self.ids, self.ids), np.eye(len(self.ids)), assume_a='sym')
        else:
            self.inverse = np.empty((0, 0), complex)
        self._refresh_outputs()

    def _refresh_outputs(self):
        self.current = self.inverse @ self.table.incident[self.ids]
        self.scattering = self.table.background + self.table.observe[:, self.ids] @ self.current

    def propose(self, ids):
        table, old, inv = self.table, self.ids, self.inverse
        ids = np.asarray(ids, dtype=int)
        add = np.setdiff1d(ids, old, assume_unique=True)
        removed = np.flatnonzero(~np.isin(old, ids, assume_unique=True))
        if len(add) and len(removed):
            # Arbitrary replacement; the per-pixel path only adds or removes.
            trial = FrequencyState(table, ids)
            return Trial(self.version, ids, trial.scattering, 'rebuild')
        if len(add):
            cross = table.block(old, add)
            w = inv @ cross
            pivot = table.block(add, add) - cross.T @ w
            q = solve(pivot, table.incident[add]-cross.T @ self.current, assume_a='sym')
            scattering = self.scattering + (table.observe[:, add] - table.observe[:, old] @ w) @ q
            return Trial(self.version, np.r_[old, add], scattering, 'add', cross=w, pivot=pivot)
        if len(removed):
            keep = np.flatnonzero(np.isin(old, ids, assume_unique=True))
            pivot = inv[np.ix_(removed, removed)]
            q = solve(pivot, self.current[removed], assume_a='sym')
            scattering = self.scattering - (table.observe[:, old] @ inv[:, removed]) @ q
            return Trial(self.version, old[keep], scattering, 'remove', keep,
                         inv[np.ix_(keep, removed)], pivot)
        return Trial(self.version, old.copy(), self.scattering.copy())

    def commit(self, trial):
        if trial.version != self.version:
            raise ValueError('Trial no longer matches the current state')
        self.version += 1
        if trial.kind == 'none':
            return
        self.updates += 1
        if trial.kind == 'rebuild' or self.updates % self.refresh_every == 0:
            self._reset(trial.ids)
            return
        w, pivot, inv = trial.cross, trial.pivot, self.inverse
        if trial.kind == 'add':
            tiny = solve(pivot, np.eye(len(pivot)), assume_a='sym')
            edge = -w @ tiny
            self.inverse = np.block([[inv-edge @ w.T, edge], [edge.T, tiny]])
        else:
            correction = solve(pivot, w.T, assume_a='sym')
            self.inverse = inv[np.ix_(trial.keep, trial.keep)] - w @ correction
        self.ids = trial.ids
        self._refresh_outputs()


class PixelNetwork:
    """Multi-frequency S-parameter oracle; preview does not change the pixel mask."""
    def __init__(self, store, frequencies_hz, mask):
        self.store = store
        self.mask = np.asarray(mask).copy()
        ids = store.ids(self.mask)
        self.states = [FrequencyState(store.port_table(f), ids) for f in frequencies_hz]
        if not self.states:
            raise ValueError('At least one frequency is required')

    def propose_flip(self, row, column):
        return self.propose_group(((row, column),))

    def propose_group(self, cells):
        cells = tuple(cells)
        if not cells or len(cells) != len(set(cells)):
            raise ValueError('Expected distinct pixels for a trial')
        if any(not (0 <= r < self.mask.shape[0] and 0 <= c < self.mask.shape[1]) for r, c in cells):
            raise IndexError('Pixel outside the design region')
        mask = self.mask.copy()
        for cell in cells:
            mask[cell] = not mask[cell]
        ids = self.store.ids(mask)
        return mask, tuple(state.propose(ids) for state in self.states)

    @staticmethod
    def result(proposal):
        return np.array([trial.scattering for trial in proposal[1]])

    def current_result(self):
        return np.array([state.scattering for state in self.states])

    def evaluate_mask(self, mask):
        """Evaluate a population member without replacing the active search state."""
        ids = self.store.ids(mask)
        s = []
        for state in self.states:
            table = state.table
            if len(ids):
                current = solve(table.block(ids, ids), table.incident[ids], assume_a='sym')
                s.append(table.background + table.observe[:, ids] @ current)
            else:
                s.append(table.background.copy())
        return np.asarray(s)

    def reset_mask(self, mask):
        """Atomically restore a committed mask, rebuilding its frequency states."""
        mask = np.asarray(mask).copy()
        ids = self.store.ids(mask)
        states = []
        for state in self.states:
            restored = FrequencyState(state.table, ids, state.refresh_every)
            restored.version = state.version+1
            states.append(restored)
        self.mask, self.states = mask, states

    def accept(self, proposal):
        mask, trials = proposal
        if len(trials) != len(self.states) or any(t.version != s.version for t, s in zip(trials, self.states)):
            raise ValueError('Trial no longer matches this network state')
        for state, trial in zip(self.states, trials):
            state.commit(trial)
        self.mask = mask
