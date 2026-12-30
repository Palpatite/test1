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
            block = self.table.block(self.ids, self.ids)
            # Preserve reciprocity at initialization as well as after mixed updates.
            self.inverse = solve(block, np.eye(len(self.ids)), assume_a='sym')
        else:
            self.inverse = np.empty((0, 0), complex)
        self._refresh_outputs()

    def _refresh_outputs(self):
        # The Schur updates use ordinary transposes. Suppress antisymmetric roundoff
        # before the next update can amplify it in nearly dependent loop currents.
        self.inverse += self.inverse.T
        self.inverse *= .5
        self.current = self.inverse @ self.table.incident[self.ids]
        observe = self.table.observe[:, self.ids]
        self.observe_inverse = observe @ self.inverse
        self.scattering = self.table.background + observe @ self.current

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
            scattering = self.scattering + (table.observe[:, add] - self.observe_inverse @ cross) @ q
            return Trial(self.version, np.r_[old, add], scattering, 'add', cross=w, pivot=pivot)
        if len(removed):
            keep = np.flatnonzero(np.isin(old, ids, assume_unique=True))
            pivot = inv[np.ix_(removed, removed)]
            q = solve(pivot, self.current[removed], assume_a='sym')
            scattering = self.scattering - self.observe_inverse[:, removed] @ q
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


class MixedState(FrequencyState):
    """Simultaneous branch insertion and removal for mixed-polarity mirror groups."""
    def _replacement(self,ids,added,removed):
        old,table,inv = self.ids,self.table,self.inverse
        keep = np.flatnonzero(np.isin(old,ids,assume_unique=True))
        cross = table.block(old,added)
        w = inv@cross
        # Enforce zero current on withdrawn branches by multipliers. Reciprocity
        # requires an ordinary transpose; the PEEC system is complex symmetric.
        pivot = np.block([[-inv[np.ix_(removed,removed)], w[removed]],
                          [w[removed].T,table.block(added,added)-cross.T@w]])
        rhs = np.vstack((self.current[removed],table.incident[added]-cross.T@self.current))
        q = solve(pivot,rhs,assume_a='sym')
        obs = np.hstack((self.observe_inverse[:,removed],
                         table.observe[:,added]-self.observe_inverse@cross))
        return Trial(self.version,np.r_[old[keep],added],self.scattering+obs@q,
                     'replace',keep,np.hstack((inv[np.ix_(keep,removed)],-w[keep])),pivot)

    def propose(self,ids):
        added = np.setdiff1d(ids,self.ids,assume_unique=True)
        removed = np.flatnonzero(~np.isin(self.ids,ids,assume_unique=True))
        if len(added) and len(removed):
            return self._replacement(ids,added,removed)
        return super().propose(ids)

    def commit(self,trial):
        if trial.kind!='replace':
            return super().commit(trial)
        if trial.version!=self.version:
            raise ValueError('Stale replacement proposal')
        self.version += 1
        self.updates += 1
        if self.updates % self.refresh_every==0:
            return self._reset(trial.ids)
        k = len(trial.keep)
        n = len(trial.ids)-k
        link = np.vstack((trial.cross,np.eye(len(trial.pivot))[-n:]))
        inv = link@solve(trial.pivot,link.T,assume_a='gen')
        inv[:k,:k] += self.inverse[np.ix_(trial.keep,trial.keep)]
        self.ids = trial.ids
        self.inverse = inv
        self._refresh_outputs()


class PixelNetwork:
    """Multi-frequency S-parameter oracle; preview does not change the pixel mask."""
    dbs_pool = None

    def __init__(self, store, frequencies_hz, mask, *, mixed=False):
        self.store = store
        self.frequency_pool = None
        self.mask = np.asarray(mask).copy()
        ids = store.ids(self.mask)
        state_type = FrequencyState
        if mixed == 'dbs':
            state_type = MixedState
        elif mixed:
            from optimization.corner_moves import CornerState
            state_type = CornerState
        self.states = [state_type(store.port_table(f), ids) for f in frequencies_hz]
        if not self.states:
            raise ValueError('At least one frequency is required')

    def fork(self, mask):
        """Private DBS state sharing the immutable frequency tables and worker pool."""
        from copy import copy
        branch = copy(self)
        changed = np.argwhere(mask != self.mask)
        if len(changed) <= 48:
            branch.mask = self.mask.copy()
            branch.states = [copy(state) for state in self.states]
            if len(changed):
                branch.accept(branch.propose_group(map(tuple, changed.tolist())))
            for orig, state in zip(self.states, branch.states):
                if state.inverse is orig.inverse:
                    state.ids = orig.ids.copy()
                    state.inverse = orig.inverse.copy()
                    state.current = orig.current.copy()
                    state.observe_inverse = orig.observe_inverse.copy()
                    state.scattering = orig.scattering.copy()
        else:
            ids = self.store.ids(mask)
            def initialize(state):
                return type(state)(state.table, ids, state.refresh_every)
            ordered = self.dbs_pool.map if self.dbs_pool else map
            branch.states = list(ordered(initialize, self.states))
            branch.mask = mask.copy()
        return branch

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
        if self.dbs_pool is not None:
            return mask, tuple(self.dbs_pool.map(lambda state: state.propose(ids), self.states))
        return mask, tuple(state.propose(ids) for state in self.states)

    @staticmethod
    def result(proposal):
        return np.array([trial.scattering for trial in proposal[1]])

    def current_result(self):
        return np.array([state.scattering for state in self.states])

    def evaluate_mask(self, mask):
        """Evaluate a population member without replacing the active search state."""
        ids = self.store.ids(mask)

        def solve_one(state):
            table = state.table
            if not len(ids):
                return table.background.copy()
            current = solve(table.block(ids, ids), table.incident[ids], assume_a='sym')
            return table.background + table.observe[:, ids] @ current

        pool = self.frequency_pool or self.dbs_pool
        ordered_map = pool.map if pool is not None else map
        return np.asarray(list(ordered_map(solve_one, self.states)))

    def reset_mask(self, mask):
        """Atomically restore a committed mask, reusing low-rank or pooled fork."""
        versions = [state.version + 1 for state in self.states]
        restored = self.fork(np.asarray(mask, dtype=bool))
        for state, version in zip(restored.states, versions):
            state.version = version
        self.mask, self.states = restored.mask, restored.states

    def accept(self, proposal):
        mask, trials = proposal
        if len(trials) != len(self.states) or any(t.version != s.version for t, s in zip(trials, self.states)):
            raise ValueError('Trial no longer matches this network state')
        if self.dbs_pool is None:
            for state, trial in zip(self.states, trials):
                state.commit(trial)
        else:
            # Each frequency owns its arrays. Finish the entire commit before publishing the mask.
            list(self.dbs_pool.map(lambda state, trial: state.commit(trial), self.states, trials))
        self.mask = mask
