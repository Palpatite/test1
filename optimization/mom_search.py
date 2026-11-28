"""Budgeted pixel search driven by an S-parameter oracle; importing starts no work."""
from dataclasses import asdict, dataclass, field, replace
import json
import math
from pathlib import Path
from time import sleep

import numpy as np

from optimization.mom_pixel_updates import PixelNetwork
from optimization.genetic import BottleneckWatch, Population
from optimization.objective import PASSBAND_GHZ, PASS_S11_MAX_DB, PASS_S21_MIN_DB, score as rf_score
from optimization.pixel_topology import PixelTopology
from optimization.regional_moves import RegionalMoves
from optimization.filter_target import FilterTarget, target_from
from optimization.restart_moves import perturb, RANGES
from optimization.nsga2 import NSGAPopulation
from optimization.map_elites import MapElites


@dataclass(frozen=True)
class SearchConfig:
    seed: int = 42
    enhancement: str = 'tabu'
    evaluation_budget: int = 1000
    tabu_tenure: int = 5
    escape_steps: int = 12
    max_excursion: float = 2.0
    island_weight: float = 0.1
    temperature: float = 1.0
    cooling: float = 0.9
    regional_groups: bool = False
    matching_focus: bool = False

    # Experimental limits relative to the fixed seed, not new RF specifications.
    pass_s21_guard_db: float = .25
    stop_s21_guard_db: float = .5
    genetic_on_stall: bool = False
    genetic_patience: int = 250
    genetic_trials: int = 60
    genetic_population: int = 6
    lowband_first: bool = False
    hybrid_refinement: bool = True
    refinement_trials: int = 12
    target: FilterTarget = field(default_factory=FilterTarget)
    genetic_external_seeds: bool = False
    restart_enabled: bool = False
    restart_patience: int = 150
    restart_candidates: int = 5
    restart_batches: int = 4
    genetic_selection: str = 'nsga2'
    map_bins: int = 6

    def __post_init__(self):
        object.__setattr__(self, 'target', target_from(self.target))
        if (self.lowband_first or self.matching_focus) and self.target != FilterTarget():
            raise ValueError('低频优先和 S11 专项试验仅支持原默认低通指标，请关闭后使用新目标')
        if self.lowband_first and self.matching_focus:
            raise ValueError('Choose either lowband-first or matching-focus')
        if self.enhancement not in ('none', 'tabu', 'anneal', 'genetic', 'nsga2', 'map_elites'):
            raise ValueError('Choose none, tabu, anneal or genetic')
        if min(self.evaluation_budget, self.tabu_tenure) < 1 or self.escape_steps < 0:
            raise ValueError('Invalid evaluation, escape or tabu budget')
        if min(self.genetic_patience, self.genetic_trials) < 1 or self.genetic_population < 2:
            raise ValueError('Invalid genetic-search patience, budget or population')
        if self.refinement_trials < 1:
            raise ValueError('Refinement trials must be positive')
        if min(self.restart_patience, self.restart_candidates, self.restart_batches) < 1:
            raise ValueError('Restart patience and candidate count must be positive')
        if type(self.map_bins) is not int or not 2 <= self.map_bins <= 20:
            raise ValueError('MAP-Elites bins must be an integer from 2 to 20')
        if self.genetic_selection not in ('scalar', 'nsga2', 'map_elites'):
            raise ValueError('Choose scalar or nsga2 genetic selection')
        if not all(math.isfinite(v) for v in (self.max_excursion, self.island_weight, self.temperature, self.cooling,
                                               self.pass_s21_guard_db, self.stop_s21_guard_db)):
            raise ValueError('Search parameters must be finite')
        if min(self.max_excursion, self.island_weight, self.pass_s21_guard_db,
               self.stop_s21_guard_db) < 0 or self.temperature <= 0 or not 0 < self.cooling <= 1:
            raise ValueError('Invalid loss limit, island penalty or cooling')


def assess(frequencies_ghz, scattering, topology, island_weight, matching_focus=False, lowband_first=False,
           target=None):
    s = np.asarray(scattering)
    if s.shape != (len(frequencies_ghz), 2, 2) or not np.isfinite(s).all():
        raise ValueError('Expected a finite 2-port result at every search frequency')
    db = 20*np.log10(np.maximum(np.abs(s[:, (0, 1), 0]), 1e-15))
    electrical = rf_score(((float(f), float(a), float(b))
                           for f, (a, b) in zip(frequencies_ghz, db)), target)
    penalty = island_weight * topology.floating_islands
    total = electrical['score'] + penalty
    metrics = dict(electrical, island_penalty=penalty, floating_islands=topology.floating_islands,
                   floating_pixels=topology.floating_pixels, total=total,
                   valid=topology.valid, connected=topology.connected,
                   require_connected=topology.require_connected, ports_attached=topology.ports_attached,
                   rank=(int(not electrical['feasible']), total))
    if matching_focus:
        f = np.asarray(frequencies_ghz)
        pb = (PASSBAND_GHZ[0] <= f) & (f <= PASSBAND_GHZ[1])
        mid = (3 <= f) & (f <= 6)
        excess = np.maximum(0., db[:, 0]-PASS_S11_MAX_DB)
        mid_excess = float(excess[mid].max()) if mid.any() else 0.
        focus = float(excess[pb].max() + .75*mid_excess + .2*np.sqrt(np.mean(excess[pb]**2))) + penalty
        if not electrical['feasible']:
            metrics['rank'] = (1, focus, total)
        metrics.update(matching_cost=focus, midband_worst_s11_db=float(db[mid, 0].max()) if mid.any() else None)
    if lowband_first:
        f = np.asarray(frequencies_ghz)
        if not any(abs(f-4.) < 1e-8):
            raise ValueError('Lowband-first requires a sample at 4 GHz')
        low = (f >= PASSBAND_GHZ[0]) & (f <= 4.)
        a = np.maximum(0., db[low, 0]-PASS_S11_MAX_DB)
        b = np.maximum(0., PASS_S21_MIN_DB-db[low, 1])
        cost = float(np.mean(a*a)+np.mean(b*b))
        done = bool(not a.any() and not b.any())
        metrics.update(lowband_feasible=done, lowband_cost=cost,
                       lowband_worst_s11_db=float(db[low, 0].max()),
                       lowband_min_s21_db=float(db[low, 1].min()),
                       objective_stage='fullband' if done else 'lowband')
        if not done:
            metrics['rank'] = (2, cost, total)
    return metrics


def _save_best(path, mask, scattering, ghz, metrics, config, evaluation, geometry=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.name}.{evaluation:08d}.tmp')
    summary = json.dumps(dict(best=metrics, config=asdict(config), evaluation=evaluation, geometry=geometry,
                              dc_path_policy='disconnected' if config.target.kind == 'bandpass' else 'connected'))

    def write(target):
        with target.open('wb') as f:
            np.savez_compressed(f, mask=mask, scattering=scattering, frequencies_ghz=ghz, summary=summary)

    write(tmp)
    for delay in (.03, .08, .16, 0):
        try:
            tmp.replace(path)
            return path
        except PermissionError as exc:
            if getattr(exc, 'winerror', None) not in (5, 32, 33):
                raise
            if delay:
                sleep(delay)
    # A long-lived reader may hold the Windows destination open. Never write
    # over the older valid checkpoint; publish this evaluation separately.
    fallback = path.with_name(f'{path.stem}-{evaluation:08d}{path.suffix}')
    write(fallback)
    try:
        tmp.unlink(missing_ok=True)
    except PermissionError:
        pass
    return fallback


def search(oracle, topology, frequencies_ghz, config=SearchConfig(), cells=None, checkpoint=None,
           *, observe=None, can_continue=None, genetic_seeds=(), genetic_patience=None):
    """Run greedy search followed by the selected escape strategy on a supplied oracle.

    The oracle separates preview from commit. History includes every simulated
    candidate; a topology rejection never consumes the simulation budget.
    Optional callbacks observe safe states and stop cooperatively between operations.
    """
    frequencies_ghz = tuple(frequencies_ghz)
    topology = replace(topology, require_connected=config.target.kind != 'bandpass')
    model_geometry = getattr(getattr(oracle, 'store', None), 'geometry', None)
    if cells is None:
        cells = tuple(np.ndindex(topology.shape))
    else:
        cells = tuple((int(r), int(c)) for r, c in cells)
    if not cells or len(set(cells)) != len(cells) or any(
            not (0 <= r < topology.shape[0] and 0 <= c < topology.shape[1]) for r, c in cells):
        raise ValueError('Search cells must be distinct and inside the pixel grid')
    start_topology = topology.validate(oracle.mask)
    rng = np.random.default_rng(config.seed)
    regional = RegionalMoves(topology.shape, cells) if config.regional_groups else None
    first = oracle.current_result()
    watch = BottleneckWatch(frequencies_ghz, first, target=config.target) if (
        config.genetic_on_stall or config.enhancement in ('genetic', 'nsga2', 'map_elites')) else None
    ga_count, refine_count, trigger = 0, 0, (
        'direct_genetic' if config.enhancement in ('genetic', 'nsga2', 'map_elites') else None)
    selection = (config.enhancement if config.enhancement in ('nsga2', 'map_elites') else 'scalar'
                 if config.enhancement == 'genetic' else config.genetic_selection)
    applied_patience = config.genetic_patience
    patience_changes = []
    opponent = None
    duplicate_count = genetic_rounds = 0
    current = assess(frequencies_ghz, first, start_topology, config.island_weight,
                     config.matching_focus, config.lowband_first, config.target)
    best = current
    best_mask = np.array(oracle.mask, copy=True)
    best_s = first.copy()
    saved_checkpoint = None
    if checkpoint is not None:
        saved_checkpoint = _save_best(checkpoint, best_mask, best_s, frequencies_ghz, best, config, 0, model_geometry)
    history = []
    tabu_until = {}
    topology_rejections = moves = escape_count = 0
    mode = 'greedy'
    stop_reason = 'evaluation_budget'
    cancelled = False
    last_best = last_restart = restart_level = restart_count = restart_evaluations = 0
    restart_events = []
    perturbations_seen = {np.packbits(best_mask).tobytes()}
    guard = dict(min_pass_s21_db=current['worst_pass_s21_db']-config.pass_s21_guard_db,
                 max_stop_s21_db=current['worst_stop_s21_db']+config.stop_s21_guard_db)

    def notify(kind, **fields):
        if observe is not None:
            observe(dict(kind=kind, evaluations=len(history), accepted_moves=moves,
                         topology_rejections=topology_rejections, restart_count=restart_count,
                         genetic_selection=selection,
                         archive_count=len(opponent.archive) if isinstance(opponent, MapElites) else 0,
                         archive_capacity=config.map_bins**2 if selection == 'map_elites' else 0,
                         phase=mode, **fields))

    def allowed():
        return can_continue is None or can_continue()

    def patience():
        nonlocal applied_patience
        value = genetic_patience() if genetic_patience is not None else None
        value = config.genetic_patience if value is None else value
        if type(value) is not int or value < 1:
            raise ValueError('Genetic patience must be a positive integer')
        if value != applied_patience:
            change = dict(evaluation=len(history), parameter='genetic_patience',
                          previous=applied_patience, value=value)
            patience_changes.append(change)
            applied_patience = value
            notify('parameter_change', **change)
        return applied_patience

    def new_population():
        if selection == 'map_elites':
            return MapElites(topology.shape, cells, rng, config.map_bins)
        return (NSGAPopulation(topology.shape, cells, rng, config.genetic_population, config.target)
                if selection == 'nsga2' else Population(topology.shape, cells, rng, config.genetic_population))

    def offer(mask, metrics, scattering):
        if isinstance(opponent, (NSGAPopulation, MapElites)):
            opponent.offer(mask, metrics, scattering)
        else:
            opponent.offer(mask, metrics['rank'])

    notify('initial', evaluation=0, best_update=False, metrics=current.copy(),
           mask=best_mask.copy(), scattering=best_s.copy(), checkpoint_path=saved_checkpoint)

    def within_escape(candidate):
        # Never give back verified electrical feasibility to escape a plateau.
        if candidate['rank'][0] > best['rank'][0]:
            return False
        return (candidate['rank'][0] < best['rank'][0]
                or candidate['rank'][1] <= best['rank'][1] + config.max_excursion)

    def is_guarded(candidate):
        if config.lowband_first and best['lowband_feasible'] and not candidate['lowband_feasible']:
            return True

        return config.matching_focus and (
            candidate['worst_pass_s21_db'] < guard['min_pass_s21_db']
            or candidate['worst_stop_s21_db'] > guard['max_stop_s21_db'])

    def stalled():
        return config.restart_enabled and len(history)-max(last_best, last_restart) >= config.restart_patience

    def restore(mask):
        if np.array_equal(oracle.mask, mask):
            return
        if hasattr(oracle, 'reset_mask'):
            oracle.reset_mask(mask)
        else:
            changed = tuple(map(tuple, np.argwhere(oracle.mask != mask)))
            proposal = (oracle.propose_flip(*changed[0]) if len(changed) == 1
                        else oracle.propose_group(changed))
            oracle.accept(proposal)

    def restart_batch(style='clustered', retry_batch=1):
        nonlocal current, best, best_mask, best_s, moves, mode, escape_count, saved_checkpoint
        nonlocal last_best, last_restart, restart_level, restart_count, restart_evaluations, stop_reason, watch
        nonlocal topology_rejections
        if not allowed():
            stop_reason = 'user_stop'
            return False
        restart_count += 1
        mode = 'restart'
        base = best_mask.copy()
        event = dict(restart=restart_count, evaluation=len(history), level=restart_level+1,
                     retry_batch=retry_batch, operator=style,
                     flip_range=list(RANGES[min(restart_level, 2)]), base_rank=list(best['rank']),
                     selected_evaluation=None, trials=[])
        restart_events.append(event)
        restore(base)
        if current is not best:
            moves += 1
            current = best
            notify('accepted', evaluation=len(history), best_update=False, metrics=current.copy(),
                   mask=base.copy(), scattering=best_s.copy(), checkpoint_path=None, action='rollback')
        selected = None
        attempts = 0
        while len(event['trials']) < config.restart_candidates and len(history) < config.evaluation_budget:
            if not allowed():
                stop_reason = 'user_stop'
                event['outcome'] = 'user_stop'
                return False
            attempts += 1
            if attempts > max(200, config.restart_candidates*100):
                break
            mask, move = perturb(base, cells, rng, restart_level, style)
            if not move:
                continue
            key = np.packbits(mask).tobytes()
            if key in perturbations_seen:
                continue
            topo = topology.inspect(mask)
            if not topo.valid:
                topology_rejections += 1
                continue
            perturbations_seen.add(key)
            proposal = oracle.propose_flip(*move[0]) if len(move) == 1 else oracle.propose_group(move)
            s = oracle.result(proposal)
            candidate = assess(frequencies_ghz, s, topo, config.island_weight,
                               config.matching_focus, config.lowband_first, config.target)
            guarded = is_guarded(candidate) or not within_escape(candidate)
            row = dict(evaluation=len(history)+1, move=moves, phase='restart', cell=None,
                       candidate=candidate, accepted=False, new_best=False, guard_rejection=guarded,
                       restart=restart_count, cells=[list(p) for p in move], size=len(move))
            row['operator'] = style
            history.append(row)
            restart_evaluations += 1
            event['trials'].append(row['evaluation'])
            notify('progress')
            if not guarded and (selected is None or candidate['rank'] < selected[2]['candidate']['rank']):
                selected = (proposal, s.copy(), row)
        event['proposal_attempts'] = attempts
        last_restart = len(history)
        if not allowed():
            stop_reason = 'user_stop'
            event['outcome'] = 'user_stop'
            return False
        if selected is None:
            stop_reason = ('evaluation_budget' if len(history) >= config.evaluation_budget
                           else 'restart_no_admissible')
            event['outcome'] = stop_reason
            return False
        proposal, s, row = selected
        oracle.accept(proposal)
        moves += 1
        current = row['candidate']
        row['accepted'] = True
        event['selected_evaluation'] = row['evaluation']
        if current['rank'] < best['rank']:
            best, best_mask, best_s = current, np.array(oracle.mask, copy=True), s.copy()
            row['new_best'] = True
            last_best, restart_level = len(history), 0
            last_best, restart_level = len(history), 0
            if checkpoint is not None:
                saved_checkpoint = _save_best(checkpoint, best_mask, best_s, frequencies_ghz,
                                              best, replace(config, genetic_patience=applied_patience),
                                              row['evaluation'], model_geometry)
        else:
            restart_level = min(2, restart_level+1)
        event['outcome'] = 'new_best' if row['new_best'] else 'perturbed'
        tabu_until.clear()
        escape_count = 0
        if watch is not None:
            watch.update(s, len(history))
        notify('accepted', evaluation=row['evaluation'], best_update=row['new_best'],
               metrics=current.copy(), mask=np.array(oracle.mask, copy=True), scattering=s.copy(),
               checkpoint_path=saved_checkpoint if row['new_best'] else None, action='perturbation')
        return True

    def restart():
        nonlocal stop_reason, restart_level
        styles = ('clustered', 'local', 'relocate', 'reseed_patch')
        for batch in range(config.restart_batches):
            if restart_batch(styles[batch % len(styles)], batch+1):
                stop_reason = 'evaluation_budget'
                return True
            if stop_reason != 'restart_no_admissible':
                return False
            restart_level = max(0, restart_level-1)
        return False

    while trigger is None and len(history) < config.evaluation_budget:
        offered = None
        restarted = False
        candidates = regional.sweep(rng) if regional is not None else ((cells[i],) for i in rng.permutation(len(cells)))
        for move in candidates:
            if not allowed():
                cancelled = True
                stop_reason = 'user_stop'
                break
            if watch is not None and len(history)-watch.last >= patience():
                trigger = 'bottleneck_plateau'
                break
            if stalled():
                restarted = restart()
                cancelled = not restarted
                if cancelled and stop_reason == 'restart_no_admissible' and watch is not None:
                    trigger = 'restart_batches_exhausted'
                    cancelled = False
                break
            cell = move[0]
            adding = not oracle.mask[cell]
            if len(move) > 1 and any(oracle.mask[p] != oracle.mask[cell] for p in move[1:]):
                continue
            mask = np.array(oracle.mask, copy=True)
            for p in move:
                mask[p] = adding
            topo = topology.inspect(mask)
            if not topo.valid:
                topology_rejections += 1
                continue
            proposal = oracle.propose_flip(*cell) if len(move) == 1 else oracle.propose_group(move)
            s = oracle.result(proposal)
            candidate = assess(frequencies_ghz, s, topo, config.island_weight,
                               config.matching_focus, config.lowband_first, config.target)
            blocked = mode == 'tabu' and any(moves < tabu_until.get(p, 0) for p in move)
            aspiration = blocked and candidate['rank'] < best['rank']
            row = dict(evaluation=len(history)+1, move=moves, phase=mode, cell=list(cell),
                       candidate=candidate, tabu=blocked, aspiration=aspiration,
                       accepted=False, new_best=False)
            if regional is not None:
                row.update(cells=[list(p) for p in move], size=len(move),
                           region=list(regional.region(cell)))
            guarded = is_guarded(candidate)
            if config.matching_focus or config.lowband_first:
                row['guard_rejection'] = guarded
            history.append(row)
            notify('progress')
            if guarded:
                if len(history) == config.evaluation_budget:
                    break
                continue
            item = (proposal, s, row)
            improves = candidate['rank'] < current['rank']
            if mode == 'greedy' and improves:
                offered = item
                break
            if mode == 'tabu' and (not blocked or aspiration) and within_escape(candidate):
                if offered is None or candidate['rank'] < offered[2]['candidate']['rank']:
                    offered = item
            if mode == 'anneal' and within_escape(candidate):
                delta = max(0.0, candidate['rank'][1] - current['rank'][1])
                temp = max(1e-12, config.temperature * config.cooling**escape_count)
                if improves or rng.random() < math.exp(-delta/temp):
                    offered = item
                    break
            if len(history) == config.evaluation_budget:
                break

        if restarted:
            mode = 'greedy'
            continue
        if cancelled:
            break
        if trigger:
            break
        if offered is None:
            if len(history) == config.evaluation_budget:
                break
            if mode == 'greedy' and config.enhancement != 'none' and escape_count < config.escape_steps:
                mode = config.enhancement
                continue
            stop_reason = 'local_minimum' if mode == 'greedy' else 'no_admissible_escape'
            break

        proposal, s, row = offered
        if not allowed():
            stop_reason = 'user_stop'
            break
        oracle.accept(proposal)
        if watch is not None:
            watch.update(s, len(history))
        moves += 1
        current = row['candidate']
        row['accepted'] = True
        if current['rank'] < best['rank']:
            best, best_mask, best_s = current, np.array(oracle.mask, copy=True), s.copy()
            row['new_best'] = True
            if checkpoint is not None:
                saved_checkpoint = _save_best(checkpoint, best_mask, best_s, frequencies_ghz,
                                              best, replace(config, genetic_patience=applied_patience),
                                              row['evaluation'], model_geometry)
        if config.enhancement == 'tabu':
            expiry = moves + config.tabu_tenure
            for p in row.get('cells', (row['cell'],)):
                tabu_until[tuple(p)] = expiry
            row['tabu_until_move'] = expiry
        notify('accepted', evaluation=row['evaluation'], best_update=row['new_best'],
               metrics=current.copy(), mask=np.array(oracle.mask, copy=True), scattering=s.copy(),
               checkpoint_path=saved_checkpoint if row['new_best'] else None)
        if mode != 'greedy':
            escape_count += 1
            if escape_count >= config.escape_steps:
                stop_reason = 'escape_budget'
                break
            if row['new_best']:
                mode = 'greedy'

    final_mask = np.array(oracle.mask, copy=True)
    if (watch is not None and stop_reason != 'user_stop' and len(history) < config.evaluation_budget
            and (trigger or stop_reason in ('local_minimum', 'no_admissible_escape'))):
        trigger = trigger or stop_reason
        mode = 'genetic'
        opponent = new_population()
        parent_allowed = opponent.allowed
        opponent.remember(best_mask)
        offer(best_mask, best, best_s)
        cap = min(config.genetic_trials, config.evaluation_budget-len(history))
        max_proposals = max(150, (config.evaluation_budget-len(history))*40 if config.hybrid_refinement else cap*30)
        seeds = iter(genetic_seeds)
        batch_count, refine_left = 0, 0
        refine_base = best_mask.copy()
        refine_rank = best['rank']
        genetic_rounds = 1
        notify('progress')
        for _ in range(max_proposals):
            if not allowed():
                stop_reason = 'user_stop'
                break
            patience()
            if stalled():
                if not restart():
                    final_mask = np.array(oracle.mask, copy=True)
                    if stop_reason == 'restart_no_admissible':
                        stop_reason = 'evaluation_budget'
                        continue
                    break
                final_mask = np.array(oracle.mask, copy=True)
                opponent.remember(best_mask)
                offer(best_mask, best, best_s)
                opponent.remember(final_mask)
                offer(final_mask, current, oracle.current_result())
                refine_base, refine_rank = final_mask.copy(), current['rank']
                refine_left = config.refinement_trials if config.hybrid_refinement else 0
                batch_count = 0
                if len(history) >= config.evaluation_budget:
                    stop_reason = 'evaluation_budget'
                    break
            refining = refine_left > 0
            mode = 'refine' if refining else 'genetic'
            seed = None if refining else next(seeds, None)
            if refining:
                refine_left -= 1
                if regional is not None:
                    move = next(regional.sweep(rng))
                else:
                    move = (cells[int(rng.integers(len(cells)))],)
                mask = refine_base.copy()
                if len(move) > 1 and any(mask[p] != mask[move[0]] for p in move[1:]):
                    continue
                for p in move:
                    mask[p] = not mask[p]
                meta = dict(operator='local_refinement', mutation_cells=[list(p) for p in move])
            elif seed is not None:
                other = np.asarray(seed, bool)
                if other.shape != final_mask.shape:
                    raise ValueError('Genetic seed geometry does not match the project')
                mask = np.where(parent_allowed, other, best_mask)
                meta = dict(operator='seed', mutation_cells=[])
            else:
                mask, meta = opponent.child()
            if not opponent.remember(mask):
                duplicate_count += 1
                continue
            topo = topology.inspect(mask)
            if not topo.valid:
                topology_rejections += 1
                continue
            s = oracle.evaluate_mask(mask)
            if refining:
                refine_count += 1
            else:
                ga_count += 1
                batch_count += 1
            candidate = assess(frequencies_ghz, s, topo, config.island_weight,
                               config.matching_focus, config.lowband_first, config.target)
            guarded = is_guarded(candidate)
            row = dict(evaluation=len(history)+1, move=moves, phase=mode, cell=None,
                       candidate=candidate, accepted=False, new_best=False,
                       guard_rejection=guarded, **meta)
            history.append(row)
            notify('progress')
            if not allowed():
                stop_reason = 'user_stop'
                break
            if not guarded:
                offer(mask, candidate, s)
                if refining and candidate['rank'] < refine_rank:
                    refine_base, refine_rank = mask.copy(), candidate['rank']
                if candidate['rank'] < best['rank']:
                    moves += 1
                    current = best = candidate
                    best_mask, best_s, final_mask = mask.copy(), s.copy(), mask.copy()
                    row['accepted'] = row['new_best'] = True
                    last_best, restart_level = len(history), 0
                    if checkpoint is not None:
                        saved_checkpoint = _save_best(checkpoint, best_mask, best_s, frequencies_ghz,
                                                      best, replace(config, genetic_patience=applied_patience),
                                                      row['evaluation'], model_geometry)
                    notify('accepted', evaluation=row['evaluation'], best_update=True, metrics=best.copy(),
                           mask=best_mask.copy(), scattering=best_s.copy(), checkpoint_path=saved_checkpoint)
                    if config.hybrid_refinement and not refining:
                        refine_left = config.refinement_trials
                        refine_base, refine_rank = mask.copy(), candidate['rank']
            if len(history) >= config.evaluation_budget:
                stop_reason = 'evaluation_budget'
                break
            if batch_count >= cap and not refining:
                if not config.hybrid_refinement:
                    stop_reason = 'genetic_budget'
                    break
                # Refine a distinct archived parent, then start another generation batch.
                refine_base = opponent.members[int(rng.integers(len(opponent.members)))][1].copy()
                refine_rank = next(rank for rank, m in opponent.members if np.array_equal(m, refine_base))
                refine_left = config.refinement_trials
                batch_count = 0
                genetic_rounds += 1
        else:
            stop_reason = 'genetic_no_candidates'

    return dict(best_mask=best_mask, best_scattering=best_s, best=best,
                final_mask=final_mask, final=current,
                history=history, evaluations=len(history), accepted_moves=moves,
                topology_rejections=topology_rejections, escape_moves=escape_count,
                seed=config.seed, stop_reason=stop_reason,
                guard_limits=guard if config.matching_focus else None,
                genetic_evaluations=ga_count, genetic_trigger=trigger,
                refinement_evaluations=refine_count, genetic_rounds=genetic_rounds,
                duplicate_proposals=duplicate_count,
                population_min_pixel_distance=(int(min(np.count_nonzero(a[1] != b[1])
                    for i, a in enumerate(opponent.members) for b in opponent.members[i+1:]))
                    if genetic_rounds and len(opponent.members) > 1 else None),
                genetic_probes_ghz=watch.frequencies if watch is not None else None,
                checkpoint_path=str(saved_checkpoint) if saved_checkpoint is not None else None,
                restart_count=restart_count, restart_evaluations=restart_evaluations,
                restart_events=restart_events, genetic_selection=selection,
                effective_genetic_patience=applied_patience, genetic_patience_changes=patience_changes,
                pareto_front=opponent.front() if isinstance(opponent, NSGAPopulation) else [],
                diversity_archive=opponent.front() if isinstance(opponent, MapElites) else [],
                archive_capacity=config.map_bins**2 if selection == 'map_elites' else 0)


def multistart(oracle_factory, topology, frequencies_ghz, runs, cells=None):
    """Run explicit (start mask, SearchConfig) pairs; return the best and all runs."""
    frequencies_ghz = tuple(frequencies_ghz)
    if cells is not None:
        cells = tuple(cells)
    results = [search(oracle_factory(mask), topology, frequencies_ghz, config, cells)
               for mask, config in runs]
    if not results:
        raise ValueError('Provide at least one explicitly configured run')
    return dict(best_run=min(results, key=lambda r: r['best']['rank']), runs=results)


def search_mom(store, frequencies_ghz, initial_mask, config, cells=None, checkpoint=None,
               *, observe=None, can_continue=None, genetic_seeds=(), genetic_patience=None):
    """Explicit entry point for a future real run; there is intentionally no CLI."""
    frequencies_ghz = tuple(frequencies_ghz)
    topology = PixelTopology.from_layout(store.layout, config.target.kind != 'bandpass')
    topology.validate(initial_mask)
    oracle = PixelNetwork(store, np.asarray(frequencies_ghz)*1e9, initial_mask)
    return search(oracle, topology, frequencies_ghz, config, cells, checkpoint,
                  observe=observe, can_continue=can_continue, genetic_seeds=genetic_seeds,
                  genetic_patience=genetic_patience)
