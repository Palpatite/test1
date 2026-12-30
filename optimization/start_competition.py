"""Bounded multi-start selection. Keep masks between rounds, one solver at a time."""
from dataclasses import dataclass
from math import ceil

import numpy as np


def rounds(count, strategy, budget):
    """Additional trials per survivor, reserving most of a finite budget for DBS."""
    if count < 2:
        return []
    limits = {'quick': (8,20,50), 'balanced': (20,90,300), 'auto': (30,150,500),
              'deep': (40,200,700), 'fine': (12,50,150)}[strategy]
    remaining = max(count, budget//4) if budget else None
    result = []
    for limit in limits:
        if remaining is not None:
            limit = min(limit,remaining//count)
            remaining -= limit*count
        if not limit:
            break
        result.append((count,limit))
        if count <= 2:
            break
        count = ceil(count/2)
    return result


@dataclass(eq=False)
class Entry:
    mask: np.ndarray
    style: str
    metrics: dict = None
    initial: float = None
    slot: int = 1

    def gain(self):
        return (self.initial-self.metrics['total']) / max(abs(self.initial),1.)


def promote(entries, count):
    """Keep the electrical leader, then reward improvement and structural distance."""
    pool = sorted(entries,key=lambda e:e.metrics['rank'])
    kept = pool[:1]
    pool = pool[1:]
    while pool and len(kept)<count:
        def priority(entry):
            diversity = min(np.mean(entry.mask != x.mask) for x in kept)
            adjusted = entry.metrics['total']-max(1.,abs(entry.metrics['total']))*(
                .25*max(0.,entry.gain())+.2*diversity)
            return entry.metrics['rank'][0],adjusted
        choice = min(pool,key=priority)
        kept.append(choice)
        pool.remove(choice)
    return kept


class LocalNetwork:
    """Maintain an accepted local reference, isolated from the published network."""
    def __init__(self, oracle, seed):
        self.private = hasattr(oracle,'fork')
        self.net = oracle.fork(seed) if self.private else oracle
        self.pending = None

    def preview(self, mask):
        cells = tuple(map(tuple,np.argwhere(mask != self.net.mask).tolist()))
        self.pending = None
        if not cells:
            return self.net.current_result()
        self.pending = (self.net.propose_flip(*cells[0]) if len(cells) == 1
                        else self.net.propose_group(cells))
        return self.net.result(self.pending)

    def advance(self):
        if self.private and self.pending is not None:
            self.net.accept(self.pending)
        self.pending = None

    def sync(self, oracle, target_mask):
        if np.array_equal(oracle.mask, target_mask):
            return
        if self.private and np.count_nonzero(target_mask != self.net.mask) <= 48:
            versions = [state.version + 1 for state in oracle.states]
            restored = self.net.fork(np.asarray(target_mask, dtype=bool))
            for state, version in zip(restored.states, versions):
                state.version = version
            oracle.mask, oracle.states = restored.mask, restored.states
            return
        if hasattr(oracle, 'reset_mask'):
            oracle.reset_mask(target_mask)
        else:
            changed = tuple(map(tuple, np.argwhere(oracle.mask != target_mask).tolist()))
            proposal = (oracle.propose_flip(*changed[0]) if len(changed) == 1
                        else oracle.propose_group(changed))
            oracle.accept(proposal)


def train(oracle, entry, budget, groups, rng, topology, stopped, evaluate, progress,
          on_reject=None, on_finish=None):
    """Advance a single local trajectory. The caller alone may publish a checkpoint."""
    if stopped():
        return 0
    progress(0)
    if stopped():
        return 0
    network = LocalNetwork(oracle,entry.mask)
    choices = []
    used = 0
    improved = True
    initial = entry.metrics is None
    while used < budget and not stopped():
        if initial:
            mask = entry.mask
        else:
            if not choices:
                if not improved:
                    break
                choices = list(groups)
                rng.shuffle(choices)
                improved = False
            mask = entry.mask.copy()
            mask[tuple(zip(*choices.pop()))] ^= True
        topo = topology.inspect(mask)
        if not topo.valid:
            if on_reject is not None:
                on_reject()
            if initial:
                break
            continue
        response = network.preview(mask)
        metrics = evaluate(mask,response,topo)
        used += 1
        if metrics is not None:
            if initial:
                entry.initial = metrics['total']
            if initial or metrics.get('guide_rank',metrics['rank']) < entry.metrics.get('guide_rank',entry.metrics['rank']):
                entry.mask,entry.metrics = mask,metrics
                network.advance()
                improved = True
        progress(used)
        if initial and metrics is None:
            break
        initial = False
    if on_finish is not None:
        on_finish(network)
    return used


def compete(oracle, current, groups, mode, topology, config, rng, report, stopped, evaluate, emit,
            on_reject=None, on_finish=None):
    """Screen independent styles, never counting initialization as a second trial."""
    from optimization.multiscale import GROWTH_STYLES, dual_candidates
    if config.dbs_tree_growth:
        from optimization.tree_growth import TREE_STYLES, supports_tree, tree_candidates
        if supports_tree(topology):
            GROWTH_STYLES, dual_candidates = TREE_STYLES, tree_candidates
        else:
            report['tree_fallback'] = True
    first_style = GROWTH_STYLES[0] if config.dbs_random_start else '当前起点'
    start_style = 1 if config.dbs_random_start else 0
    entries = [Entry(oracle.mask.copy(),first_style,current,current['total'],1)]
    seen = {np.packbits(oracle.mask).tobytes()}
    editable = {cell for group in groups for cell in group}
    candidates = dual_candidates(topology,rng,mode,config.dbs_starts,lambda: not stopped(),start_style=start_style)
    for i,mask in enumerate(candidates):
        key = np.packbits(mask).tobytes()
        if key in seen or any(tuple(p) not in editable for p in np.argwhere(mask != oracle.mask)):
            continue
        seen.add(key)
        entries.append(Entry(mask,GROWTH_STYLES[(start_style+i)%len(GROWTH_STYLES)],slot=len(entries)+1))
        if len(entries) >= config.dbs_starts:
            break
    report['starts'] = 1
    stages = report['screening'] = []
    limit = config.evaluation_budget
    if limit and config.dbs_structural:
        # Reserve a third of the startup allowance for locally tuned coarse moves.
        limit = max(1, limit * 2 // 3)
    for number,(count,budget) in enumerate(rounds(len(entries),config.dbs_strategy,limit),1):
        if number > 1:
            valid = [x for x in entries if x.metrics is not None]
            if not valid:
                break
            entries = promote(valid,count)
        stage = []
        stages.append(stage)
        for index,entry in enumerate(entries,1):
            if stopped():
                return None

            def progress(done):
                score = entry.metrics['total'] if entry.metrics is not None else None
                info = dict(index=index,count=len(entries),style=entry.style,round=number,
                            done=done,budget=budget,initial=entry.initial,current=score,
                            candidate=dict(key=f'screen:{entry.slot}', stage=f'起点第{number}轮',
                                           index=entry.slot, action=entry.style, score=score,
                                           mask=entry.mask.copy()))
                emit(info,done==0)

            if number==1 and index>1:
                report['starts'] += 1
            used = train(oracle,entry,budget,groups,rng,topology,stopped,evaluate,progress,on_reject,on_finish)
            stage.append(dict(style=entry.style,trials=used,initial=entry.initial,
                              total=entry.metrics['total'] if entry.metrics is not None else None))
    valid = [x for x in entries if x.metrics is not None]
    return min(valid, key=lambda e: e.metrics['rank']) if valid else None
