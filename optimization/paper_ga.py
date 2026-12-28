"""Generational GA inspired by Karahan et al., JSSC 2023, p.3082.

Independent implementation: tournament best-two parents, row-cut crossover,
independent bit flips with a linear schedule, and explicit elite carryover.
Adaptations: fixed ports, existing filter ranking/guards/PNGF, bounded generation fill attempts,
and smaller configurable population. No CNN or author code is used.
"""
from collections import deque

import numpy as np

from optimization.pixel_topology import clean_generated


def random_individual(config, rng, shape):
    low = config.paper_initial_density
    high = config.paper_density_max
    probability = low if high is None or low == high else float(rng.uniform(low, high))
    return rng.random(shape) < probability, probability


def random_first(config, topology, locked, can_continue, *, symmetry='none'):
    # DBS can draw one independent bit per reflection orbit before topology validation.
    if symmetry != 'none':
        rows, cols = np.indices(topology.shape)
        if symmetry in ('ud', 'quad'):
            rows = np.minimum(rows, topology.shape[0]-1-rows)
        if symmetry in ('lr', 'quad'):
            cols = np.minimum(cols, topology.shape[1]-1-cols)
        locked = tuple((rows[cell], cols[cell]) for cell in locked)
    # Separate stream so the GA never repeats the first draw at population fill.
    rng = np.random.default_rng(np.random.SeedSequence(config.seed, spawn_key=(0,)))
    for attempt in range(1, 10001):
        if not can_continue():
            return None, None
        mask, probability = random_individual(config, rng, topology.shape)
        for cell in locked:
            mask[cell] = True
        if symmetry != 'none':
            mask = mask[rows, cols]
        if config.forbid_diagonal or not config.allow_islands:
            mask = clean_generated(mask, topology, config, rng, symmetry)
            if any(not mask[cell] for cell in locked):
                continue
        if topology.inspect(mask).valid:
            return mask, dict(probability=probability, attempts=attempt, metal_fraction=float(mask.mean()))
    raise ValueError('随机起点连续 10000 次未通过拓扑检查，请调整金属概率或直通要求')


def inheritance_plan(size):
    elite = size // 2
    diverse = size // 4
    random_count = max(1, round(size / 16))
    return elite, diverse, size - elite - diverse - random_count, random_count


def inherited_seeds(ranked, fixed, allowed, size):
    """Return distinct high-ranked masks, then greedy max-min Hamming selections."""
    elite, diverse, _, _ = inheritance_plan(size)
    selected = [fixed]
    seen = {np.packbits(fixed).tobytes()}
    pool = []
    for mask in ranked:
        if mask.shape != fixed.shape or not np.array_equal(mask[~allowed], fixed[~allowed]):
            raise ValueError('历史种群尺寸或固定像素不一致')
        key = np.packbits(mask).tobytes()
        if key in seen:
            continue
        seen.add(key)
        if len(selected) < elite:
            selected.append(mask)
        else:
            pool.append(mask)
    if pool:
        candidates = np.stack(pool)
        distances = np.full(len(pool), fixed.size + 1)
        for mask in selected:
            np.minimum(distances, np.count_nonzero(candidates != mask, axis=(1, 2)), out=distances)
        for _ in range(min(diverse, len(pool))):
            mask = pool[int(distances.argmax())]
            selected.append(mask)
            np.minimum(distances, np.count_nonzero(candidates != mask, axis=(1, 2)), out=distances)
    return selected


def local_variant(parent, allowed, rng):
    row, col = np.argwhere(allowed)[rng.integers(allowed.sum())]
    radius = int(rng.integers(1, 4))
    region = np.s_[max(0, row-radius):row+radius+1, max(0, col-radius):col+radius+1]
    child = parent.copy()
    child[region] ^= allowed[region] & (rng.random(child[region].shape) < .25)
    child[row, col] = not parent[row, col]
    return child


def mutation_probability(generation, generations, start, end):
    if not 1 <= generation <= generations:
        raise ValueError('Generation outside mutation schedule')
    return float(start if generations == 1 else start+(end-start)*(generation-1)/(generations-1))


def tournament_parents(population, size, rng):
    indices = rng.choice(len(population), size=min(size, len(population)), replace=False)
    ordered = sorted(map(int, indices), key=lambda i: (tuple(population[i]['metrics']['rank']), i))
    return ordered[0], ordered[1]


def crossover_mutate(a, b, allowed, fixed, probability, rng):
    cut = int(rng.integers(1, a.shape[0])) if a.shape[0] > 1 else 1
    if rng.random() < .5:
        a, b = b, a
    crossed = np.concatenate((a[:cut], b[cut:]), axis=0)
    crossed = np.where(allowed, crossed, fixed)
    flips = (rng.random(a.shape) < probability) & allowed
    return crossed ^ flips, dict(cut_row=cut, mutation_count=int(flips.sum()))


def search_generations(oracle, topology, ghz, config, cells, checkpoint=None, *,
                       observe=None, can_continue=None, genetic_seeds=()):
    from optimization.mom_search import assess, _save_best, protection_limits, violates_protection

    rng = np.random.default_rng(config.seed)
    fixed = np.asarray(oracle.mask, bool).copy()
    allowed_cells = np.zeros(topology.shape, bool)
    allowed_cells[tuple(zip(*cells))] = True
    store = getattr(oracle,'store',None)
    model_geometry = getattr(store,'checkpoint_geometry',getattr(store,'geometry',None))
    first_s = np.asarray(oracle.current_result()).copy()
    initial = assess(ghz, first_s, topology.validate(fixed), config.island_weight,
                     config.matching_focus, False, config.target, config.scoring_mode, config.lc_pass_priority)
    limits = protection_limits(initial, config)
    strict_limits = protection_limits(initial, config, strict=True)
    first = dict(mask=fixed.copy(), metrics=initial, scattering=first_s, evaluation=0)
    best = first
    history, generations = [], []
    population = [first]
    cache = {np.packbits(fixed).tobytes(): first}
    moves = rejections = cache_hits = guard_rejections = draws = completed = 0
    generation = 0
    rate = None
    stop_reason = None
    saved = (_save_best(checkpoint, fixed, first_s, ghz, initial, config, 0, model_geometry)
             if checkpoint is not None else None)

    def allowed():
        return can_continue is None or can_continue()

    def unique_count(members):
        return len({np.packbits(m['mask']).tobytes() for m in members})

    def notify(kind, **fields):
        if observe is not None:
            observe(dict(kind=kind, evaluations=len(history), accepted_moves=moves,
                         topology_rejections=rejections, restart_count=0,
                         genetic_selection='paper_ga', archive_count=0, archive_capacity=0,
                         phase='paper_initial' if generation == 0 else 'paper_generation',
                         paper_generation=generation, paper_generations=config.paper_generations,
                         paper_population=len(population), paper_population_unique=unique_count(population),
                         paper_mutation_probability=rate, **fields))

    def commit(mask):
        if hasattr(oracle, 'reset_mask'):
            oracle.reset_mask(mask)
        else:
            changed = tuple(map(tuple, np.argwhere(oracle.mask != mask)))
            if changed:
                proposal = (oracle.propose_flip(*changed[0]) if len(changed) == 1
                            else oracle.propose_group(changed))
                oracle.accept(proposal)

    def evaluate(key, mask, metadata, topo, scattering):
        nonlocal best, moves, guard_rejections, saved, stop_reason
        scattering = np.asarray(scattering).copy()
        metrics = assess(ghz, scattering, topo, config.island_weight,
                         config.matching_focus, False, config.target, config.scoring_mode, config.lc_pass_priority)
        guarded = violates_protection(metrics, config, limits)
        if config.bounded_exploration:
            metrics['exploration_only'] = violates_protection(metrics, config, strict_limits)
        row = dict(evaluation=len(history)+1, move=moves, phase='paper_ga', generation=generation,
                   mutation_probability=rate, candidate=metrics, accepted=False, new_best=False,
                   guard_rejection=guarded, **metadata)
        history.append(row)
        member = dict(mask=mask.copy(), metrics=metrics, scattering=scattering, evaluation=len(history))
        cache[key] = member
        notify('progress')
        if not allowed():
            stop_reason = 'user_stop'
            return None
        if guarded:
            guard_rejections += 1
            return None
        if metrics['rank'] < best['metrics']['rank'] and not (
                config.bounded_exploration and violates_protection(metrics, config, strict_limits)):
            commit(mask)
            best = member
            moves += 1
            row['accepted'] = row['new_best'] = True
            if checkpoint is not None:
                saved = _save_best(checkpoint, mask, scattering, ghz, metrics, config, len(history), model_geometry)
            notify('accepted', evaluation=len(history), best_update=True, metrics=metrics.copy(),
                   mask=mask.copy(), scattering=scattering.copy(), checkpoint_path=saved)
        return member

    def generation_record(complete, attempts):
        record = dict(generation=generation, completed=complete, evaluations=len(history),
                      mutation_probability=rate, population_size=len(population),
                      unique_masks=unique_count(population), best_rank=list(best['metrics']['rank']),
                      offspring_attempts=attempts, elite_count=0 if generation == 0 else config.paper_elites)
        generations.append(record)

    notify('initial', evaluation=0, best_update=False, metrics=initial.copy(), mask=fixed.copy(),
           scattering=first_s.copy(), checkpoint_path=saved)
    seeds = iter(() if config.paper_random_start else genetic_seeds)
    initial_keys = {np.packbits(fixed).tobytes()}
    attempt_limit = max(1000, config.paper_population*200)

    inherited = config.paper_inherit
    origins = ['inherited_best'] if inherited else []
    if inherited:
        if not len(genetic_seeds):
            raise ValueError('未提供历史种群')
        elite, _, _, random_count = inheritance_plan(config.paper_population)
        selected = inherited_seeds(genetic_seeds, fixed, allowed_cells, config.paper_population)
        seeds = iter(enumerate(selected[1:], 1))
        local_attempts = 0

    def draw_candidate(slot):
        nonlocal local_attempts
        if generation:
            a, b = tournament_parents(parents, config.paper_tournament, rng)
            mask, metadata = crossover_mutate(parents[a]['mask'], parents[b]['mask'],
                                               allowed_cells, fixed, rate, rng)
            metadata.update(operator='row_cut+independent_mutation', parent_evaluations=[
                parents[a]['evaluation'], parents[b]['evaluation']])
            return mask, metadata
        if inherited:
            item = next(seeds, None)
            if item is not None:
                index, mask = item
                return mask, dict(operator='inherited_best' if index < elite else 'inherited_diverse')
            if slot < config.paper_population - random_count and local_attempts < attempt_limit // 2:
                local_attempts += 1
                index = int(rng.integers(min(elite, len(selected))))
                return local_variant(selected[index], allowed_cells, rng), dict(
                    operator='inherited_local', parent_index=index)
        seed = next(seeds, None)
        if seed is not None:
            if np.asarray(seed).shape != fixed.shape:
                raise ValueError('Paper-GA seed geometry does not match the project')
            return np.where(allowed_cells, np.asarray(seed, bool), fixed), dict(operator='external_seed')
        draw, probability = random_individual(config, rng, fixed.shape)
        return np.where(allowed_cells, draw, fixed), dict(operator='independent_initialization',
                                                          probability=probability)

    def fill(members):
        """Queue only within one frozen generation. Commit in the serial draw order."""
        nonlocal stop_reason, cache_hits, rejections
        attempts = 0
        pending, inflight = deque(), {}
        submit = getattr(oracle, 'submit_mask', None)
        depth = oracle.prefetch if submit else 1
        while len(members) < config.paper_population:
            if not allowed():
                stop_reason = 'user_stop'
                break
            if (attempts < attempt_limit and len(pending) < depth
                    and len(members) + len(pending) < config.paper_population):
                attempts += 1
                mask, metadata = draw_candidate(len(members) + len(pending))
                if (config.forbid_diagonal or not config.allow_islands) and metadata['operator'] in (
                        'independent_initialization', 'row_cut+independent_mutation', 'inherited_local'):
                    mask = np.where(allowed_cells, clean_generated(mask, topology, config, rng), fixed)
                key = np.packbits(mask).tobytes()
                if not generation and (key in initial_keys or key in inflight):
                    cache_hits += 1
                    continue
                if key not in cache and key not in inflight:
                    topo = topology.inspect(mask)
                    if not topo.valid:
                        rejections += 1
                        notify('progress')
                        continue
                    inflight[key] = (topo, submit(mask) if submit else None)
                pending.append((key, mask, metadata))
                continue
            if not pending:
                break
            key, mask, metadata = pending.popleft()
            if key in cache:
                cache_hits += 1
                member = cache[key]
                if ((not generation and key in initial_keys) or
                        violates_protection(member['metrics'], config, limits)):
                    continue
            else:
                topo, future = inflight.pop(key)
                scattering = future.result() if submit else oracle.evaluate_mask(mask)
                member = evaluate(key, mask, metadata, topo, scattering)
            if stop_reason is not None:
                break
            if member is not None:
                members.append(member)
                if not generation:
                    initial_keys.add(key)
                    if inherited:
                        origins.append(metadata['operator'])
        return attempts

    draws = fill(population)
    initial_population_size = len(population)
    if inherited:
        from collections import Counter
        initial_counts = dict(Counter(origins))
    generation_record(len(population) == config.paper_population, draws)
    if inherited:
        generations[0]['origins'] = initial_counts
    if stop_reason is None and len(population) < config.paper_population:
        stop_reason = 'paper_initialization_exhausted'

    if stop_reason is None:
        for generation in range(1, config.paper_generations+1):
            rate = mutation_probability(generation, config.paper_generations,
                                        config.paper_mutation_start, config.paper_mutation_end)
            # Parents are frozen throughout this generation. Better children only
            # update the global best until the entire next population is ready.
            parents = tuple(population)
            ordered = sorted(parents, key=lambda m: tuple(m['metrics']['rank']))
            offspring = list(ordered[:config.paper_elites])
            notify('progress')
            attempts = fill(offspring)
            if len(offspring) == config.paper_population:
                population = offspring
                completed += 1
                generation_record(True, attempts)
                notify('progress')
            else:
                generation_record(False, attempts)
                stop_reason = stop_reason or 'paper_no_admissible_offspring'
                break
        else:
            stop_reason = 'generation_budget'

    return dict(best_mask=best['mask'].copy(), best_scattering=best['scattering'].copy(), best=best['metrics'],
                final_mask=best['mask'].copy(), final=best['metrics'], history=history, evaluations=len(history),
                accepted_moves=moves, topology_rejections=rejections, escape_moves=0, seed=config.seed,
                stop_reason=stop_reason, guard_limits=limits, genetic_evaluations=len(history),
                genetic_trigger='direct_paper_ga', refinement_evaluations=0, genetic_rounds=completed,
                duplicate_proposals=cache_hits, population_min_pixel_distance=None, genetic_probes_ghz=None,
                checkpoint_path=str(saved) if saved is not None else None, restart_count=0,
                restart_evaluations=0, restart_events=[], genetic_selection='paper_ga',
                effective_genetic_patience=config.genetic_patience, genetic_patience_changes=[],
                pareto_front=[], diversity_archive=[], archive_capacity=0,
                paper_completed_generations=completed, paper_initial_population_size=initial_population_size,
                paper_cache_hits=cache_hits, paper_guard_rejections=guard_rejections,
                paper_initialization_draws=draws, paper_generation_history=generations, paper_population=population)
