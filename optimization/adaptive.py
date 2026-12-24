"""Constraint-first steady-state NSGA-II with a minimax incumbent."""
import numpy as np

from optimization.mom_search import assess, _save_best
from optimization.nsga2 import rank_and_crowding
from optimization.cooperative import Islands, LABELS, learning_values, profile, rank_member


def measures(frequencies, scattering, target):
    """All components are upper bounds in dB (insertion loss is positive)."""
    f = np.asarray(frequencies)
    s11, s21 = (20*np.log10(np.maximum(np.abs(scattering[:, :2, 0]), 1e-15))).T
    values, limits = {}, {}
    excess = []

    def add(name, samples, limit):
        if len(samples):
            values[name] = float(np.max(samples))
            limits[name] = limit
            excess.append(float(np.maximum(0, samples-limit).mean()) / max(1., abs(limit)))

    for i, (a, b) in enumerate(target.pass_intervals):
        inside = (f >= a-1e-8) & (f <= b+1e-8)
        add(f'pass{i}_s11', s11[inside], target.pass_s11_max_db)
        add(f'pass{i}_loss', -s21[inside], -target.pass_s21_min_db)
    for i, (a, b) in enumerate(target.stopbands):
        inside = (f >= a-1e-8) & (f <= b+1e-8)
        limit = target.stop_s21_max_db
        if target.kind == 'bandpass' and i == 1 and a < 10 < b:
            add('high_edge', s21[inside & (f < 10)], limit)
            add('high_far', s21[inside & (f >= 10)], limit)
        else:
            add(f'stop{i}', s21[inside], limit)
        if target.kind == 'bandpass' and i == 0:
            # Explicitly track the rebound and the last transition-width of stopband.
            add('low_rebound', s21[inside & (f <= 3.5)], limit)
            add('low_edge', s21[inside & (f >= b-(target.passband[0]-b))], limit)
    return values, limits, float(np.mean(excess))


def protections(config, initial):
    guards = {}
    if config.protect_other_metrics:
        for key in initial:
            if key.startswith(('pass', 'high_')) or (key == 'stop1' and config.target.kind == 'bandpass'):
                guards[key] = initial[key]
    if config.reference_high_db:
        for key, bound in zip(('high_edge', 'high_far'), config.reference_high_db):
            if key not in initial:
                raise ValueError('原版高侧保护需要 10 GHz 两侧的高侧阻带采样')
            guards['reference_'+key] = bound
    if config.lc_pass_priority:
        guards['notch4'] = -20.
    return guards


def score(metrics, values, limits, excess, guards):
    values = dict(values)
    for key in guards:
        if key.startswith('reference_'):
            values[key] = values[key.removeprefix('reference_')]
    if 'notch4' in guards:
        values['notch4'] = metrics['s21_4ghz_db']
    gaps = {k: (values[k]-v)/max(abs(v), 1.) for k, v in limits.items()}
    guard = {k: max(0., values[k]-v-1e-8)/max(abs(v), 1.) for k, v in guards.items()}
    violation = max(guard.values(), default=0.)
    gap = max(0., max(gaps.values()))
    fixed = max((v for k, v in guard.items() if not k.startswith('reference_')), default=0.)
    stage = 2 if violation else int(not metrics['feasible'])
    # Within the feasible set improve the least attenuated stopband point.
    rank = (stage, fixed, violation, sum(guard.values()), gap, excess,
            metrics['worst_stop_s21_db'], metrics['floating_islands'])
    # Keep the displayed primary score ordered when the active constraint changes.
    primary = violation if stage == 2 else gap
    total = stage + primary/(1.+primary) if stage else metrics['worst_stop_s21_db']
    metrics.update(rank=rank, legacy_total=metrics['total'], total=total, stage=stage,
                   guard_ok=not violation, guard_violation=violation,
                   bottleneck=max(guard, key=guard.get) if violation else
                   max(gaps, key=gaps.get) if stage else 'stop_s21',
                   max_gap=gap, mean_excess=excess, band_values_db=values)
    return (*gaps.values(), excess, *guard.values(), metrics['floating_islands'])


def mutate_lc(selected, corner, rng, local):
    if corner:
        from geometry.corner_bank import LIMITS
        state = list(selected)
        i = int(rng.integers(len(state)))
        state[i] = (state[i]+int(rng.integers(1, LIMITS[i]))) % LIMITS[i]
        return tuple(state)
    from geometry.tunable_lc import ELEMENTS, FINGERS
    if not local and rng.random() < .4:
        side = 69*int(rng.integers(2))
        start = int(rng.integers(len(FINGERS)-2))
        change = [side+i for i in FINGERS[start:start+3]]
    else:
        change = [int(rng.choice(ELEMENTS))]
    return tuple(sorted(set(selected).symmetric_difference(change)))


def order(pool):
    ranks, distance = rank_and_crowding([p['objectives'] for p in pool],
                                       [p['metrics']['rank'][:2] for p in pool])
    return ranks, lambda i: (ranks[i], -distance[i], pool[i]['metrics']['rank'])


def search_adaptive(oracle, topology, frequencies, config, cells, checkpoint, observe, can_continue):
    from optimization.online_learning import (ACTIONS, PHASES, Learner, bounds, diagnose,
                                               extra_frequency, guard_focus, priority)
    rng = np.random.default_rng(config.seed)
    store, target = oracle.store, config.target
    corner = hasattr(store, 'bank')
    initial = oracle.current_result()
    guards = protections(config, measures(frequencies, initial, target)[0])
    history, seen, sampling = [], set(), []
    rejected = duplicates = moves = refined = 0
    boundary = []
    width = topology.shape[1]
    if config.tune_lc:
        reserved = set(topology.empty_cells)
        for r,c in cells:
            if any(y*width+x in reserved for y,x in ((r-1,c),(r+1,c),(r,c-1),(r,c+1))
                   if 0 <= x < width and 0 <= y < topology.shape[0]):
                boundary.append((r,c))
    g = getattr(store,'geometry',{})
    settings = getattr(store,'settings',{})
    centres = settings.get('centres_mm',[])
    if 'centre_mm' in settings:
        centres = [settings['centre_mm']]
    via_cells = []
    for x,y in centres:
        region = g['optimization_region']
        via_cells.append((int((y-region['y_min'])/g['pixel_size']),
                          int((x-region['x_min'])/g['pixel_size'])))
    learner = Learner(topology.shape,cells,rng,via_cells)
    phase, saved = 'adaptive', None
    dynamic = not hasattr(store,'trial_ids') and hasattr(oracle,'states') and hasattr(store,'port_table')
    interval = max(20,config.evaluation_budget//7)
    specialists = {}
    islands = None
    cooperative = target.kind=='bandpass'

    def member(mask, state, response, topo):
        metrics = assess(frequencies, response, topo, config.island_weight, target=target)
        if config.tune_lc:
            metrics['lc_elements'] = list(state)
        objectives = score(metrics, *measures(frequencies, response, target), guards)
        diag = diagnose(frequencies,response,target)
        if not metrics['guard_ok']:
            guard_focus(diag,metrics['bottleneck'],frequencies,response,target)
        metrics.update(diagnosis=diag, sample_ghz=list(frequencies))
        metrics['rank'] = priority(diag,metrics,target)
        if cooperative:
            p = metrics['stop_profile'] = profile(frequencies,response,target,diag)
            diag['district_costs'] = {k:p['bands'][k]['cost'] for k in 'ABCD'}
            diag['district_costs']['high'] = p['high']
            metrics['rank'] = rank_member(metrics)
            if metrics['stage']==1:
                # Display the same pass gates and composite as the acceptance rank.
                penalty = max(0.,diag['coarse']-1)+max(0.,diag['fine']-1)+p['composite']
                metrics['total'] = 1+penalty/(1+penalty)
            objectives = (*objectives,*diag['district_costs'].values(),p['low'])
        # Keep slopes as secondary Pareto objectives; no hard transition limits.
        slopes = tuple(-e['slope'] for e in diag['edges'])
        return dict(mask=mask.copy(), state=state, scattering=response.copy(), topo=topo,
                    metrics=metrics, objectives=objectives+(diag['match'],diag['edge_db'])+slopes)

    def diagnose_member(p):
        return p['metrics']['diagnosis']

    def remember(p):
        if not p['metrics']['guard_ok']:
            return
        for k,value in learning_values(diagnose_member(p))['costs'].items():
            if k not in specialists or value < learning_values(diagnose_member(specialists[k]))['costs'][k]:
                specialists[k] = p

    def violations(p):
        limits = bounds(diagnose_member(anchor),target)
        return [k for k,v in limits.items() if diagnose_member(p)['costs'][k]>v+1e-8]

    def can_replace(p, breaches):
        m, old = p['metrics'],best['metrics']
        return m['rank'] < old['rank'] and (not breaches or m['stage'] < old['stage'])

    def learning_state():
        return {key:dict(arms=arms.tolist(),regions=regions.tolist())
                for key,(arms,regions) in learner.stats.items()}

    def report():
        d = diagnose_member(best)
        active = islands.focus if islands and islands.focus else d['focus']
        arms, areas = learner.arrays(active)
        heat = areas[1]/(.5+areas[0])
        return dict(phase=PHASES[d['stage']] if best['metrics']['guard_ok'] else '修复保护线',
                    issue=d['name'], ghz=d['ghz'], db=d['db'],
                    focus=active, heat=heat.reshape(5,5).tolist(),
                    cooperation=(dict(task=LABELS[islands.task], counts=islands.counts.copy(),
                                      exchanges=islands.exchanges, profile=best['metrics']['stop_profile'])
                                 if islands else None),
                    counts=areas[0].reshape(5,5).tolist(),
                    action=ACTIONS.get(action,'初始诊断' if action=='initial' else '补频择优'),
                    hit_rate=sum(learner.recent)/max(1,len(learner.recent)),
                    stale=learner.stale, protection=bounds(diagnose_member(anchor),target),
                    samples=len(frequencies), dynamic=dynamic, added=[s['ghz'] for s in sampling],
                    operators={k:[float(a),float(b)] for k,(a,b) in zip(ACTIONS,arms.T)},
                    edges=d['edges'], peaks=d['peaks'][:5])

    def emit(kind, **extra):
        if observe:
            observe(dict(kind=kind, evaluations=len(history), accepted_moves=moves,
                         topology_rejections=rejected, restart_count=0, phase=phase,
                         genetic_selection='nsga2', archive_count=len(pool),
                         archive_capacity=config.genetic_population, learning=report(), **extra))

    def publish(kind):
        nonlocal saved
        if checkpoint is not None:
            geometry = getattr(store, 'checkpoint_geometry', getattr(store, 'geometry', None))
            saved = _save_best(checkpoint, best['mask'], best['scattering'], frequencies,
                               best['metrics'], config, len(history), geometry)
        emit(kind, evaluation=len(history), best_update=kind=='accepted',
             action=action, metrics=best['metrics'].copy(), mask=best['mask'].copy(),
             scattering=best['scattering'].copy(), checkpoint_path=saved)

    def resample(hz_ghz):
        # Stage one real new frequency before committing anything. Re-evaluate
        # every live comparator including the original explicit guard reference.
        nonlocal frequencies, guards, pool, best, anchor, origin, action, moves
        at = int(np.searchsorted(frequencies,hz_ghz))
        state = type(oracle.states[0])(store.port_table(hz_ghz*1e9),store.ids(best['mask']))
        regional = islands.live() if islands else []
        live = {id(p):p for p in [origin,anchor,best,*pool,*specialists.values(),*regional]}
        responses = {}
        for ident,p in live.items():
            if can_continue and not can_continue():
                return False
            s = state.propose(store.ids(p['mask'])).scattering
            responses[ident] = np.insert(p['scattering'],at,s,axis=0)
        frequencies = (*frequencies[:at],hz_ghz,*frequencies[at:])
        guards = protections(config,measures(frequencies,responses[id(origin)],target)[0])
        updated = {i:member(p['mask'],p['state'],responses[i],p['topo']) for i,p in live.items()}
        origin,anchor,best = (updated[id(p)] for p in (origin,anchor,best))
        pool = [updated[id(p)] for p in pool]
        if islands:
            islands.refresh(updated)
        specialists.clear()
        for p in updated.values():
            remember(p)
        oracle.states.insert(at,state)
        sampling.append(dict(after=len(history),ghz=hz_ghz,rechecked=len(updated)))
        publish('recheck')
        # A previously hidden peak can reverse the ranking. Promote a rechecked
        # survivor only when the mask changes and its protected rank improves.
        eligible = [p for p in updated.values() if can_replace(p,violations(p))
                    and not np.array_equal(p['mask'],best['mask'])]
        if eligible:
            winner = min(eligible,key=lambda p:p['metrics']['rank'])
            edits = tuple(map(tuple,np.argwhere(winner['mask']!=oracle.mask)))
            oracle.accept(oracle.propose_group(edits))
            if all(p is not winner for p in pool):
                pool = [winner if p is best else p for p in pool]
            best = anchor = winner
            action = 'resample_best'
            moves += 1
            learner.stale = 0
            sampling[-1]['promoted_step'] = moves
            publish('accepted')
        return True

    action = 'initial'
    state = tuple(store.selected) if config.tune_lc else ()
    origin = anchor = best = member(oracle.mask,state,initial,topology.validate(oracle.mask))
    pool = [best]
    if cooperative:
        islands = Islands(best,config.genetic_population)
    remember(best)
    seen.add((np.packbits(oracle.mask).tobytes(), state))
    publish('initial')
    reason = 'evaluation_budget'
    ranks, key = order(pool)
    failures = 0
    next_check = interval
    while len(history) < config.evaluation_budget:
        if can_continue and not can_continue():
            reason = 'user_stop'
            break
        if failures >= max(160, len(cells)*3):
            reason = 'genetic_no_candidates'
            break
        if dynamic and len(history)>=next_check and len(sampling)<6:
            next_check += interval
            extra = extra_frequency(frequencies,best['scattering'],target,len(sampling))
            if extra is not None:
                if not resample(extra):
                    reason = 'user_stop'
                    break
                ranks,key = order(pool)
                if can_continue and not can_continue():
                    reason = 'user_stop'
                    break
        d = diagnose_member(best)
        focus = d['focus']
        stalled = learner.stale >= 50
        if stalled and rng.random()<.35:
            focus = str(rng.choice(list(d['costs'])))
        local = (not stalled and (len(history)%5==4 or (d['stage']==4 and rng.random()<.6)))
        phase = 'refine' if local else 'adaptive'
        parent = best if local or rng.random()<.35 else pool[min(rng.integers(len(pool),size=2),key=key)]
        regional = []
        if islands:
            specialist,task_focus = islands.select(len(history),rng)
            if specialist is not None:
                parent,focus = specialist,task_focus
                local = False
                phase = 'adaptive'
            islands.focus = focus
            regional = [group[0] for group in islands.populations.values()]
        donors = [p for p in [*specialists.values(),*pool,*regional] if p is not parent]
        action,cell = learner.choose(focus,local,bool(donors),config.tune_lc,boundary,failures)
        mask,state = parent['mask'].copy(),parent['state']
        if action in ('lc','lc_pixel'):
            state = mutate_lc(state,corner,rng,local)
        if cell is not None:
            donor = None
            if action=='crossover':
                other = donors[rng.integers(len(donors))]
                donor = other['mask']
                if rng.random()<.5:
                    state = other['state']
            learner.change(mask,action,cell,donor)
        identity = (np.packbits(mask).tobytes(), state)
        failures += 1
        if identity in seen:
            duplicates += 1
            continue
        seen.add(identity)
        topo = topology.inspect(mask)
        if not topo.valid:
            rejected += 1
            continue
        failures = 0
        if config.tune_lc:
            ids = store.trial_ids(mask, state)
            proposal = mask.copy(), tuple(s.propose(ids) for s in oracle.states), state
        else:
            proposal = oracle.propose_group(tuple(map(tuple, np.argwhere(mask != oracle.mask))))
        candidate = member(mask, state, oracle.result(proposal), topo)
        refined += int(local)
        metrics = candidate['metrics']
        child = diagnose_member(candidate)
        breaches = violations(candidate)
        # Explicit guards always take precedence. Temporary setbacks can survive
        # in the exploration pool, never replacing a protected incumbent.
        improved = can_replace(candidate,breaches)
        changed = np.argwhere(parent['mask']!=mask)
        point_gain = None
        focus_ghz = d['ghz'] if focus==d['focus'] else None
        if islands and focus in ('A','B','C','D','high'):
            band = parent['metrics']['stop_profile']['bands'][focus]
            focus_ghz = (band['rebound'] or {}).get('ghz',band['worst_ghz'])
        elif islands and islands.task=='edge':
            focus_ghz = max(diagnose_member(parent)['edges'],key=lambda e:e['db'])['ghz']
        if focus_ghz is not None and focus not in ('loss','s11'):
            i = frequencies.index(focus_ghz)
            def db(p):
                return float(20*np.log10(max(1e-15,abs(p['scattering'][i,1,0]))))
            point_gain = (focus,db(parent)-db(candidate))
        learner.learn(learning_values(diagnose_member(parent)),learning_values(child),action,changed,improved,
                      (bool(breaches) or not metrics['guard_ok']) and (not islands or islands.task=='global_search'),point_gain)
        history.append(dict(evaluation=len(history)+1, phase=phase, action=action,
                            focus=focus, focus_ghz=focus_ghz,
                            population=islands.task if islands else 'global_search',
                            point_gain_db=point_gain[1] if point_gain else None,
                            protected_breaches=breaches, region=learner.region(*cell)
                            if cell is not None else None, accepted=improved, new_best=improved, metrics=metrics))
        remember(candidate)
        if improved:
            oracle.accept(proposal)
            best = candidate
            moves += 1
            old = diagnose_member(anchor)
            if (min(2,child['stage'])>min(2,old['stage']) or child['stage']==4 and old['stage']!=4
                    or all(child['costs'][k]<=v for k,v in old['costs'].items())):
                anchor = best
            publish('accepted')
        migrants = islands.advance(len(history),candidate,best) if islands else []
        for addition in [candidate,*migrants]:
            if all(p is not addition for p in pool):
                pool.append(addition)
        ranks, key = order(pool)
        while len(pool) > config.genetic_population:
            pool.pop(max((i for i,p in enumerate(pool) if p is not best),key=key))
            ranks, key = order(pool)
        emit('progress')

    return dict(learning=report(), learning_state=learning_state(), operator_order=list(ACTIONS),
                sampling=sampling, frequencies_ghz=frequencies,
                specialists=specialists, best_mask=best['mask'], best_scattering=best['scattering'], best=best['metrics'],
                final_mask=best['mask'], final=best['metrics'], history=history, evaluations=len(history),
                accepted_moves=moves, topology_rejections=rejected, escape_moves=0, seed=config.seed,
                stop_reason=reason, guard_limits=guards, genetic_evaluations=len(history)-refined,
                genetic_trigger='adaptive', refinement_evaluations=refined,
                genetic_rounds=len(history)-refined, duplicate_proposals=duplicates,
                population_min_pixel_distance=None, genetic_probes_ghz=None,
                checkpoint_path=str(saved) if saved else None, restart_count=0, restart_evaluations=0,
                restart_events=[], genetic_selection='nsga2', effective_genetic_patience=config.genetic_patience,
                genetic_patience_changes=[], pareto_front=[p for i, p in enumerate(pool) if ranks[i] == 0],
                diversity_archive=[], archive_capacity=0)
