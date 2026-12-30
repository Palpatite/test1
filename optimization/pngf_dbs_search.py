"""First-improvement DBS on the project S-parameter oracle (Sun et al., Fig. 2b)."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from optimization.restart_moves import RANGES, perturb

MULTISCALE = 'dbs_multiscale'
RESTART_METHODS = ('dbs_restart', MULTISCALE)
DBS_METHODS = ('dbs', 'dbs_two_stage', *RESTART_METHODS)
SYMMETRY_POLICIES = {'free': '完全自由', 'auto': '自动判断', 'staged': '先对称后自由', 'force': '强制对称'}


def releases_symmetry(method, policy):
    return policy == 'staged' or (policy == 'auto' and method in ('dbs_two_stage', *RESTART_METHODS))


SYMMETRIES = {'none': '单像素', 'ud': '上下对称（y=0）', 'lr': '左右镜像', 'quad': '四象限镜像'}


TEMPLATES = {'empty': '空白起点', 'gap': '极简留缝'}


def template_mask(geometry, template, centres=(), locked=()):
    """Centre-row one-cell traces, with optional Manhattan taps to fixed vias."""
    rows, cols = geometry['rows_y'], geometry['columns_x']
    if template not in TEMPLATES or (rows % 2 == 0 and not geometry.get('custom_grid')) or cols < 4:
        raise ValueError('起点需要奇数行和至少四列')
    mid = rows // 2
    arm = 1 if template == 'empty' else (cols-1)//2
    mask = np.zeros((rows, cols), dtype=bool)
    mask[mid, :arm] = mask[mid, -arm:] = True
    region, pitch = geometry['optimization_region'], geometry['pixel_size']
    for x, y in centres:
        col = int(np.floor((x-region['x_min'])/pitch))
        row = mid + int(np.sign(y)*np.floor(abs(y)/pitch + 1e-9))
        if not (0 <= row < rows and 0 <= col < cols):
            raise ValueError('BV 中心位于像素区外')
        tap = min(col, arm-1) if col < cols//2 else max(col, cols-arm)
        mask[min(row, mid):max(row, mid)+1, tap] = True
        if row != mid:
            mask[row, min(tap, col):max(tap, col)+1] = True
    for cell in locked:
        mask[cell] = True
    return mask


def automatic_symmetry(geometry, settings, mask):
    """The project's centred two-port feed is invariant under y -> -y only."""
    region = geometry['optimization_region']
    if geometry['rows_y'] % 2 == 0 or abs(region['y_min'] + region['y_max']) > 1e-10:
        return 'none', '未确认中心行与馈电沿 y=0 对称'
    if settings is not None:
        kind = settings.get('kind')
        if kind == 'fixed_stadium_bv':
            centres = [settings['centre_mm']]
        elif kind == 'positioned_stadium_bv':
            centres = settings['centres_mm']
        else:
            return 'none', '固定支路或其他结构未确认上下对称'
        points = sorted((round(x, 10), round(y, 10)) for x, y in centres)
        if points != sorted((x, -y) for x, y in points):
            return 'none', '固定 BV 位置不关于 y=0 对称'
    if mask is not None and not np.array_equal(mask, mask[::-1]):
        return 'none', '指定起点上下不对称，保留原版图自由度'
    return 'ud', '沿 y=0 镜像成组，中心行只翻一次。全随机起点同步镜像生成。'


def flip_groups(shape, cells, symmetry):
    """Partition into disjoint reflection orbits. Never split an orbit at a lock."""
    rows, cols = shape
    allowed = set(cells)
    groups = []
    for r, c in sorted(allowed):
        ys = {r, rows-1-r} if symmetry in ('ud', 'quad') else {r}
        xs = {c, cols-1-c} if symmetry in ('lr', 'quad') else {c}
        orbit = {(y, x) for y in ys for x in xs}
        if (r, c) == min(orbit) and orbit <= allowed:
            groups.append(tuple(sorted(orbit)))
    if not groups:
        raise ValueError('没有完整可翻转的像素组，请检查对称方式及锁定区域')
    return groups


def search_dbs(oracle, topology, ghz, config, cells, checkpoint=None, observe=None, can_continue=None):
    args = oracle, topology, ghz, config, cells, checkpoint, observe, can_continue
    if config.dbs_workers == 1 or len(ghz) == 1:
        return _scan(*args)
    with ThreadPoolExecutor(min(config.dbs_workers, len(ghz)), thread_name_prefix='dbs') as pool:
        oracle.dbs_pool = pool
        try:
            return _scan(*args)
        finally:
            oracle.dbs_pool = None


def _scan(oracle, topology, ghz, config, cells, checkpoint, observe, can_continue):
    from optimization.mom_search import assess, _save_best, protection_limits, violates_protection

    mode = config.dbs_symmetry
    groups = fine_groups = flip_groups(topology.shape, cells, mode)
    forced = config.dbs_symmetry_policy == 'force'
    if forced and not np.array_equal(oracle.mask, oracle.mask[::-1]):
        raise ValueError('强制对称要求起点上下对称')
    orbits = {cell: group for group in fine_groups for cell in group} if forced else {}

    def mirror_move(move):
        if not all(cell in orbits for cell in move):
            return ()
        return tuple(sorted({p for cell in move for p in orbits[cell]}))

    release = None
    rng = np.random.default_rng(config.seed)
    policy = None
    if config.enhancement == MULTISCALE:
        from optimization.multiscale import Multiscale, blended_score, restart_allowed
        policy = Multiscale(topology.shape, cells, config, rng)
        if config.dbs_spatial:
            from optimization.spatial_dbs import SpatialExplorer
            policy.spatial = SpatialExplorer(topology, cells, rng)
    auto = policy is not None and config.dbs_strategy != 'legacy'
    unlimited = policy is not None and config.dbs_unlimited
    phase = None
    timed_out = False
    if auto:
        from optimization.auto_dbs import apply_score, SCORE_VERSION, rank, batch_size, check_grid
        policy.summary.update(score_version=SCORE_VERSION, strategy=config.dbs_strategy, dense_checks=[], phases=[])
    if policy and config.dbs_time_limit:
        from time import monotonic
        deadline = monotonic() + config.dbs_time_limit
        boundary = can_continue
        def can_continue():
            nonlocal timed_out
            if boundary and not boundary():
                return False
            timed_out = monotonic() >= deadline
            return not timed_out
    store = getattr(oracle, 'store', None)
    geometry = getattr(store, 'checkpoint_geometry', getattr(store, 'geometry', None))
    focus = getattr(oracle, 'focus', None) if config.lc_pass_priority else None
    history = []
    order = groups
    sweep = scanned = moves = rejected = guarded = 0
    restarts = stale_restarts = restart_evals = 0
    restart_events = []
    seen_basins = set()
    seen_perturbations = set()
    basin_improved_best = False
    saved = None

    def budget_exhausted():
        return config.evaluation_budget is not None and len(history) >= config.evaluation_budget

    def restore_oracle(target_mask):
        if np.array_equal(oracle.mask, target_mask):
            return
        if hasattr(oracle, 'reset_mask'):
            oracle.reset_mask(target_mask)
        else:
            changed = tuple(map(tuple, np.argwhere(oracle.mask != target_mask)))
            proposal = (oracle.propose_flip(*changed[0]) if len(changed) == 1
                        else oracle.propose_group(changed))
            oracle.accept(proposal)

    def score(s, topo, reference=None):
        metrics = assess(ghz, s, topo, config.island_weight, config.matching_focus, False,
                         config.target, config.scoring_mode, config.lc_pass_priority)
        if policy:
            s22 = None
            if config.dbs_s22:
                s22 = s[[config.target.is_passband(f) for f in ghz], 1, 1]
            blended_score(metrics, config.target, s22)
            metrics['sample_ghz'] = ghz
            if auto:
                apply_score(metrics, s, ghz, config)
                metrics['guide_rank'] = rank(metrics,phase or metrics['phase'])
        if focus is not None:
            focus(metrics, ghz, s, reference)
        return metrics

    activity = None
    live_candidate = None

    def notify(kind, **extra):
        if observe is not None:
            if policy:
                extra['dbs_stage'] = policy.stage
                if auto:
                    extra['dbs_stage'] += ' · ' + phase
                if policy.active and policy.stage == '主动探索':
                    extra['dbs_active_cycle'] = len(policy.active.cycles) + int(extra.get('dbs_stage_changed', False))
                if policy.spatial:
                    extra['dbs_port_trials'] = dict(policy.spatial.counts)
            if activity is not None:
                extra.setdefault('dbs_activity', dict(activity))
            if kind == 'progress' and live_candidate is not None:
                extra.setdefault('dbs_candidate', live_candidate)
            observe(dict(kind=kind, phase='dbs', evaluations=len(history), accepted_moves=moves,
                         topology_rejections=rejected, restart_count=restarts,
                         archive_count=len(policy.active.archive) if policy and policy.active else 0,
                         archive_capacity=8 if policy and policy.active else 0,
                         genetic_selection=None, dbs_sweep=sweep, dbs_scanned=scanned,
                         dbs_groups=len(order) if scanned else len(groups), dbs_active_symmetry=mode,
                         dbs_restarts=restarts, dbs_stale_restarts=stale_restarts, **extra))

    def publish(kind, *, best_update=None, action='search', **extra):
        nonlocal saved
        if best_update is None:
            best_update = kind == 'accepted'
        save = kind in ('initial', 'recheck') or best_update
        if checkpoint is not None and save:
            saved = _save_best(checkpoint, best_mask, best_scattering, ghz, best, config, len(history), geometry)
        notify(kind, evaluation=len(history), best_update=best_update, metrics=current.copy(),
               mask=oracle.mask.copy(), scattering=scattering.copy(),
               checkpoint_path=saved if save else None,
               action=action, **extra)

    scattering = oracle.current_result()
    initial = current = best = score(scattering, topology.validate(oracle.mask))
    if auto:
        phase = current['phase']
    best_mask = oracle.mask.copy()
    best_scattering = scattering.copy()
    seen_perturbations.add(np.packbits(best_mask).tobytes())
    limits = protection_limits(initial, config, strict=True)
    publish('initial')
    reason = None

    def train_start(mask, budget, action, local_groups=None, activity_meta=None):
        # A private seed uses its own network and rank. Only expose an improved fixed checkpoint.
        from optimization.start_competition import LocalNetwork
        nonlocal current,best,best_mask,scattering,best_scattering,moves,reason,rejected,guarded,activity,live_candidate
        local = mask.copy()
        network = LocalNetwork(oracle, local)
        incumbent = None
        incumbent_total = None
        champion = None
        choices = []
        improved = True
        orbit_groups = flip_groups(topology.shape,cells,mode) if local_groups is None else local_groups
        used = 0
        while used < budget and not budget_exhausted():
            if can_continue and not can_continue():
                reason = 'user_stop'
                return used
            if incumbent is None:
                trial_mask = local
            else:
                if not choices:
                    if not improved or not orbit_groups:
                        break
                    choices = list(orbit_groups)
                    rng.shuffle(choices)
                    improved = False
                trial_mask = local.copy()
                for cell in choices.pop():
                    trial_mask[cell] ^= True
            topo = topology.inspect(trial_mask)
            if not topo.valid:
                rejected += 1
                if incumbent is None:
                    break
                continue
            delta = tuple(map(tuple,np.argwhere(trial_mask != oracle.mask).tolist()))
            if delta:
                response = network.preview(trial_mask)
                metrics = score(response,topo,initial)
                blocked = (violates_protection(metrics,config,limits) or
                           (best['feasible'] and not metrics['feasible']) or
                           (config.dbs_loss_pct == 0
                            and not restart_allowed(best,metrics,0)))
                guarded += int(blocked)
                row = dict(evaluation=len(history)+1,move=moves,phase='dbs',operator=action,
                           cells=delta,candidate=metrics,accepted=False,new_best=False,guard_rejection=blocked)
                policy.record(row)
                history.append(row)
                used += 1
                shown_total = incumbent_total if incumbent_total is not None else metrics['total']
                shown_mask = trial_mask if incumbent is None else local
                if activity_meta is not None:
                    activity = dict(activity_meta, done=used, budget=budget)
                    slot = activity_meta.get('index', activity_meta.get('restart', 1))
                    live_candidate = dict(key=f"{activity_meta['kind']}:{sweep}:{slot}",
                                          stage=activity_meta.get('stage', '独立起点'),
                                          index=slot, action=action, score=shown_total,
                                          mask=shown_mask.copy())
                notify('progress', dbs_stage_changed=bool(activity_meta and used == 1))
                if blocked:
                    if incumbent is None:
                        break
                    continue
                target_base = best if action == 'independent' else current
                target_key = (champion[1] if champion else target_base).get(
                    'guide_rank', (champion[1] if champion else target_base)['rank']
                ) if action != 'independent' else (champion[1] if champion else target_base)['rank']
                cand_key = metrics.get('guide_rank', metrics['rank']) if action != 'independent' else metrics['rank']
                if cand_key < target_key:
                    champion = trial_mask.copy(),metrics,response.copy(),row
            else:
                metrics = current
            key = metrics.get('guide_rank',metrics['rank'])
            if incumbent is None or key < incumbent:
                local,incumbent = trial_mask,key
                incumbent_total = metrics['total']
                if delta:
                    network.advance()
                improved = True
        if can_continue and not can_continue():
            reason = 'user_stop'
            return used
        if champion:
            champ_mask,champ_metrics,champ_scattering,row = champion
            network.sync(oracle, champ_mask)
            current,scattering = champ_metrics,champ_scattering
            is_new_best = champ_metrics['rank'] < best['rank']
            if is_new_best:
                best_mask,best,best_scattering = champ_mask,champ_metrics,champ_scattering
            moves += 1
            row.update(accepted=True,new_best=is_new_best)
            publish('accepted',best_update=is_new_best,action=action)
        return used

    def screen_starts():
        from optimization.multiscale import dual_candidates, start_masks
        from optimization.pixel_topology import clean_generated
        nonlocal reason, current, best, best_mask, scattering, best_scattering, moves, rejected, guarded
        nonlocal activity, live_candidate
        if config.dbs_starts == 1 or (config.dbs_strict_start and not config.dbs_random_start):
            return
        if config.dbs_tree_growth:
            from optimization.tree_growth import tree_candidates as dual_candidates
        if auto and config.dbs_dual_growth:
            from optimization.start_competition import compete
            champion = None
            screen_info = None

            def stop_screen():
                nonlocal reason
                if can_continue and not can_continue():
                    reason = 'user_stop'
                elif budget_exhausted() and reason is None:
                    reason = 'evaluation_budget'
                return reason is not None

            def on_reject():
                nonlocal rejected
                rejected += 1

            def emit_screen(info, changed):
                nonlocal screen_info, live_candidate
                payload = dict(info)
                live_candidate = payload.pop('candidate', None)
                screen_info = payload
                notify('progress', dbs_screen=payload, dbs_stage_changed=changed)

            def eval_screen(mask, response, topo):
                nonlocal champion, guarded
                delta = tuple(map(tuple, np.argwhere(mask != oracle.mask).tolist()))
                metrics = score(response, topo, initial)
                blocked = (violates_protection(metrics, config, limits) or
                           (best['feasible'] and not metrics['feasible']))
                guarded += int(blocked)
                row = dict(evaluation=len(history)+1, move=moves, phase='dbs', operator='pretrain',
                           candidate=metrics, accepted=False, new_best=False, guard_rejection=blocked)
                if delta:
                    row['cells'] = delta
                policy.record(row)
                history.append(row)
                if not blocked and metrics['rank'] < (champion[1] if champion else best)['rank']:
                    champion = mask.copy(), metrics, response.copy(), row
                return None if blocked else metrics

            def finish_round(network):
                nonlocal champion, best_mask, best, best_scattering, current, scattering, moves, reason
                if can_continue and not can_continue():
                    reason = 'user_stop'
                    return
                if champion is None:
                    return
                best_mask, best, best_scattering, row = champion
                champion = None
                network.sync(oracle, best_mask)
                current, scattering = best, best_scattering
                moves += 1
                row.update(move=moves, accepted=True, new_best=True)
                extra = dict(dbs_screen=screen_info) if screen_info else {}
                publish('accepted', best_update=True, action='pretrain', **extra)

            try:
                compete(oracle, current, fine_groups, mode, topology, config, rng, policy.summary,
                        stop_screen, eval_screen, emit_screen, on_reject, finish_round)
            finally:
                live_candidate = None
            return
        editable = {p for group in groups for p in group}
        screened = {np.packbits(best_mask).tobytes()}
        starts = (dual_candidates(topology, rng, mode, config.dbs_starts, can_continue)
                  if config.dbs_dual_growth else start_masks(best_mask, groups, rng, config.dbs_starts))
        for mask in starts:
            if config.dbs_dual_growth and (np.packbits(mask).tobytes() in screened or
                    any(tuple(p) not in editable for p in np.argwhere(mask != best_mask))):
                continue
            if can_continue and not can_continue():
                reason = 'user_stop'
                return
            if not config.dbs_dual_growth and (config.forbid_diagonal or not config.allow_islands):
                cleaned = clean_generated(mask, topology, config, rng, mode)
                key = np.packbits(cleaned).tobytes()
                if key in screened or any(tuple(p) not in editable for p in np.argwhere(cleaned != mask)):
                    continue
                screened.add(key)
                mask = cleaned
            topo = topology.inspect(mask)
            if not topo.valid:
                rejected += 1
                continue
            trial = oracle.evaluate_mask(mask)
            candidate = score(trial, topo)
            policy.summary['starts'] += 1
            improved = candidate['rank'] < best['rank']
            row = dict(evaluation=len(history)+1, move=moves, phase='dbs', operator='start',
                       candidate=candidate, accepted=improved, new_best=improved)
            policy.record(row)
            history.append(row)
            if improved:
                restore_oracle(mask)
                current = best = candidate
                best_mask = mask.copy()
                scattering = best_scattering = trial
                moves += 1
                publish('accepted', action='screen_start')
            activity = dict(kind='starts', done=policy.summary['starts'], budget=config.dbs_starts)
            live_candidate = dict(key=f"start:{policy.summary['starts']}", stage='起点筛选',
                                  index=policy.summary['starts'], action='随机起点',
                                  score=candidate['total'], mask=mask.copy())
            notify('progress')
            activity = None
            live_candidate = None
            if budget_exhausted():
                reason = 'evaluation_budget'
                return
            if policy.summary['starts'] >= config.dbs_starts:
                return

    def refine_grid():
        from optimization.multiscale import expand_grid, midpoints, probe_margin
        nonlocal ghz, reason, current, scattering, best, best_scattering
        nonlocal moves, phase, activity
        policy.refined = True
        if auto and current is not best:
            restore_oracle(best_mask)
            current, scattering = best, best_scattering
            moves += 1
            publish('accepted', best_update=True, action='restore_best')
        grid = list(check_grid(ghz,config.target) if auto else midpoints(ghz,config.target))
        policy.stage = '补频检查'
        probes = []
        try:
            activity = dict(kind='probe', done=0, budget=len(grid))
            notify('progress', dbs_stage_changed=True)
            for idx, f in enumerate(grid, 1):
                if can_continue and not can_continue():
                    reason = 'user_stop'
                    return
                margin = probe_margin(oracle, f, config.target, config.dbs_s22)
                probes.append((margin, f))
                row = dict(evaluation=len(history)+1, move=moves, phase='dbs', operator='frequency_probe',
                           frequency_ghz=f, margin_db=margin, accepted=False, new_best=False)
                policy.record(row)
                history.append(row)
                policy.summary['probes'] += 1
                activity = dict(kind='probe', done=idx, budget=len(grid))
                notify('progress')
                if budget_exhausted():
                    reason = 'evaluation_budget'
                    break
            if auto:
                checks = policy.summary['dense_checks']
                eligible = set(midpoints(ghz,config.target))
                held_out = [(margin,f) for margin,f in probes if f not in eligible]
                checks.append(dict(evaluation=len(history), complete=len(grid)==len(probes),
                                   points=len(held_out), worst=max(held_out,default=None),
                                   margins=held_out, best_total=best['total']))
                probes = [(margin,f) for margin,f in probes if f in eligible]
                if reason:
                    return
            added = sorted(f for _, f in sorted(probes, reverse=True)[:config.dbs_refine_points])
            if not added:
                return
            activity = dict(kind='probe_add', count=len(added))
            notify('progress', dbs_stage_changed=True)
            updated = expand_grid(oracle, ghz, added, can_continue)
        finally:
            activity = None
        if updated is None:
            reason = 'user_stop'
            return
        ghz = updated
        policy.summary['added_ghz'].extend(added)
        # Compare subsequent candidates only on the newly expanded grid.
        scattering = best_scattering = oracle.current_result()
        current = best = score(scattering, topology.validate(oracle.mask))
        if auto:
            phase = current['phase']
        policy.heat.fill(0.)
        if policy.active:
            policy.active.rebase(best['total'], keep_contenders=True)
        publish('recheck')

    def independent_restart():
        nonlocal restarts,reason,basin_improved_best,stale_restarts,restart_evals,activity,live_candidate
        from optimization.multiscale import dual_candidates
        if config.dbs_tree_growth:
            from optimization.tree_growth import tree_candidates as dual_candidates
        allowed = set(cells)
        before = best['rank']
        policy.stage = '独立起点'
        ind_budget = 1200 if config.dbs_strategy == 'deep' else 400
        def proposals():
            if len(allowed)==best_mask.size and topology.shape[1]>=3:
                yield from dual_candidates(topology,rng,mode,1,can_continue)
            for i in rng.permutation(len(fine_groups)):
                mask = best_mask.copy()
                mask[tuple(zip(*fine_groups[i]))] ^= True
                yield mask
        try:
            for mask in proposals():
                if can_continue and not can_continue():
                    reason = 'user_stop'
                    return False
                if np.array_equal(mask,best_mask) or not topology.inspect(mask).valid:
                    continue
                attempts = train_start(mask, ind_budget, 'independent',
                                       activity_meta=dict(kind='independent', restart=restarts+1))
                if reason:
                    return False
                if attempts:
                    restart_evals += attempts
                    restarts += 1
                    basin_improved_best = best['rank'] < before
                    if basin_improved_best:
                        stale_restarts = 0
                    restart_events.append(dict(restart=restarts,evaluation=len(history),operator='independent',
                                               level=4,flipped_pixels=int(np.count_nonzero(mask!=best_mask)),
                                               trials=list(range(len(history)-attempts+1,len(history)+1)),
                                               new_best=basin_improved_best))
                    if budget_exhausted():
                        reason = 'evaluation_budget'
                        return False
                    return True
        finally:
            activity = None
            live_candidate = None
        reason = 'restart_no_admissible'
        return False

    def try_restart_perturbation():
        nonlocal reason, current, scattering, best, best_mask, best_scattering
        nonlocal moves, rejected, guarded, restarts, stale_restarts, restart_evals, basin_improved_best
        nonlocal activity, live_candidate
        if unlimited and stale_restarts % 16 == 15:
            return independent_restart()
        before_jump = oracle.mask.copy()
        restore_oracle(best_mask)
        level = min(stale_restarts, len(RANGES) - 1)
        if auto and unlimited:
            level = min((stale_restarts % 16)//3, len(RANGES)-1)
        styles = ('adaptive',) if policy else ('clustered', 'reseed_patch', 'relocate')
        ordered_styles = tuple(styles[(restarts + i) % len(styles)] for i in range(len(styles)))
        selected = None
        trials = []
        guided = []
        if policy and policy.spatial:
            batch = policy.spatial.proposals(best_mask, mode, 4)
            batch = [item for item in batch if len(item[0]) > 1]
            guided = list(reversed(batch[:(config.dbs_restart_candidates+1)//2]))
        for batch_index, style in enumerate(ordered_styles):
            batch_level = max(0, level - (1 if batch_index == len(ordered_styles) - 1 else 0))
            attempts = 0
            max_attempts = max(120, config.dbs_restart_candidates * 80)
            while len(trials) < config.dbs_restart_candidates and not budget_exhausted():
                if can_continue is not None and not can_continue():
                    reason = 'user_stop'
                    return False
                attempts += 1
                if attempts > max_attempts:
                    break
                side = None
                if policy:
                    batch_level = level
                    if guided:
                        move, side, style = guided.pop()
                    else:
                        style = 'adaptive'
                        move = policy.perturb(best_mask, level)
                else:
                    cand_mask, move = perturb(best_mask, cells, rng, batch_level, style)
                if forced and move:
                    move = mirror_move(move)
                if not move:
                    continue
                if policy or forced:
                    cand_mask = best_mask.copy()
                    for cell in move:
                        cand_mask[cell] ^= True
                key = np.packbits(cand_mask).tobytes()
                if key in seen_perturbations or key in seen_basins:
                    continue
                topo = topology.inspect(cand_mask)
                if not topo.valid:
                    rejected += 1
                    continue
                seen_perturbations.add(key)
                proposal = oracle.propose_flip(*move[0]) if len(move) == 1 else oracle.propose_group(move)
                trial = oracle.result(proposal)
                candidate = score(trial, topo, initial)
                blocked = violates_protection(candidate, config, limits) or bool(candidate.get('corner_guard'))
                if policy and not restart_allowed(best, candidate, config.dbs_loss_pct):
                    blocked = True
                    policy.summary['loss_rejections'] = policy.summary.get('loss_rejections', 0) + 1
                guarded += int(blocked)
                row = dict(evaluation=len(history)+1, move=moves, phase='dbs', operator=style,
                           restart=restarts+1, sweep=sweep, scanned=scanned,
                           dbs_active_symmetry=mode, cells=move, candidate=candidate,
                           guard_rejection=blocked, accepted=False, new_best=False)
                if side:
                    row['side'] = side
                if policy:
                    policy.record(row)
                history.append(row)
                restart_evals += 1
                trials.append(row['evaluation'])
                activity = dict(kind='perturb', restart=restarts+1, stale=stale_restarts,
                                done=len(trials), budget=config.dbs_restart_candidates)
                live_candidate = dict(key=f'perturb:{restarts+1}', stage=f'扰动{restarts+1}次',
                                      index=len(trials), action=style, score=candidate['total'],
                                      mask=cand_mask.copy())
                notify('progress')
                activity = None
                live_candidate = None
                if not blocked and (selected is None or candidate['rank'] < selected[2]['rank']):
                    selected = (proposal, trial, candidate, row, style, move, batch_level)
            if selected is not None or budget_exhausted():
                break
        if can_continue is not None and not can_continue():
            reason = 'user_stop'
            return False
        if selected is None:
            if unlimited and not budget_exhausted():
                restore_oracle(before_jump)
                return independent_restart()
            reason = 'evaluation_budget' if budget_exhausted() else 'restart_no_admissible'
            return False
        proposal, trial, candidate, row, style, move, used_level = selected
        restarts += 1
        basin_improved_best = False
        oracle.accept(proposal)
        current, scattering = candidate, trial
        moves += 1
        row['accepted'] = True
        is_new_best = current['rank'] < best['rank']
        if is_new_best:
            best, best_mask, best_scattering = current, oracle.mask.copy(), scattering.copy()
            row['new_best'] = True
            stale_restarts = 0
            basin_improved_best = True
        restart_events.append(dict(restart=restarts, evaluation=row['evaluation'], operator=style,
                                   level=used_level+1, flipped_pixels=len(move),
                                   trials=trials, new_best=is_new_best))
        publish('accepted', best_update=is_new_best, action='perturbation')
        notify('progress', dbs_stage_changed=True)
        if budget_exhausted():
            reason = 'evaluation_budget'
            return False
        return True

    def active_step(accepted, count=1, escape=False):
        nonlocal reason, current, scattering, best, best_mask, best_scattering
        nonlocal moves, stale_restarts, basin_improved_best, activity, live_candidate
        if not policy or not policy.active or policy.scale not in (1, None):
            return False
        schedule = policy.active
        trigger = 'escape' if escape else None
        cause = None
        for idx in range(count):
            trigger = schedule.platform(best['total']) or trigger
            if policy.scale == 1:
                cause = schedule.tick(accepted and idx == count-1, best['total']) or cause
        macro = bool(trigger and policy.spatial)
        if not (cause or macro) or budget_exhausted():
            return False
        from optimization.active_dbs import explore

        def stopped():
            nonlocal reason
            if can_continue and not can_continue():
                reason = 'user_stop'
            return reason is not None or budget_exhausted()

        winner = None
        activity_changed = False

        def set_activity(info, changed=False):
            nonlocal activity, activity_changed, live_candidate
            payload = dict(info)
            cand = payload.pop('candidate', None)
            if cand is not None:
                live_candidate = cand
            activity = payload
            if changed:
                activity_changed = True

        def evaluate(mask, kind, side, operator, limit, depth, change, precomputed=None):
            nonlocal winner, rejected, guarded, activity_changed
            if np.array_equal(mask, oracle.mask):
                return None
            topo = topology.inspect(mask)
            if not topo.valid:
                rejected += 1
                return None
            delta = tuple(map(tuple, np.argwhere(mask != oracle.mask).tolist()))
            if precomputed is None:
                # Proposals use the same committed network version until the cycle ends.
                proposal = oracle.propose_flip(*delta[0]) if len(delta) == 1 else oracle.propose_group(delta)
                trial = oracle.result(proposal)
            else:
                proposal = None
                trial = precomputed
            metrics = score(trial, topo, initial)
            blocked = (violates_protection(metrics, config, limits) or bool(metrics.get('corner_guard'))
                       or not restart_allowed(best, metrics, limit)
                       or (kind == 'macro' and best['feasible'] and not metrics['feasible']))
            guarded += int(blocked)
            row = dict(evaluation=len(history)+1, move=moves, phase='dbs', sweep=sweep, scanned=scanned,
                       branch=kind, operator=operator, branch_depth=depth, branch_change=change,
                       dbs_active_symmetry=mode, cells=delta, candidate=metrics, guard_rejection=blocked,
                       accepted=False, new_best=False)
            if side:
                row['side'] = side
            history.append(row)
            policy.record(row)
            if not blocked and metrics['rank'] < (winner[3] if winner else best)['rank']:
                winner = proposal, mask.copy(), trial.copy(), metrics, row
            changed, activity_changed = activity_changed and kind == 'macro', False
            notify('progress', dbs_stage_changed=changed)
            return metrics, blocked, trial

        previous_stage = policy.stage
        policy.stage = '宏观调谐' if macro else '主动探索'
        macro_base = oracle.mask.copy() if macro else best_mask
        prev_best_total = best['total']
        hop = None
        if macro:
            macro_round = len(policy.summary.get('macro_cycles', ())) + 1
            activity = dict(kind='macro', round=macro_round,
                            level=None if config.dbs_strategy == 'legacy' else 1)
        else:
            activity = dict(kind='active', round=len(schedule.cycles) + 1)
        try:
            notify('progress', dbs_stage_changed=True)
            if macro:
                from optimization.macro_dbs import tune
                hop = tune(policy, mode, macro_base, best, trigger, len(history), evaluate, stopped,
                           oracle=oracle, progress=set_activity)
            else:
                explore(schedule, policy, mode, best_mask, best, cause, len(history), evaluate, stopped,
                        progress=set_activity)
        finally:
            activity = None
            live_candidate = None
            policy.stage = previous_stage
        notify('progress', dbs_stage_changed=True)
        if budget_exhausted() and reason is None:
            reason = 'evaluation_budget'
        if reason == 'user_stop':
            return False
        if winner is None:
            if (macro and hop is not None and reason is None and config.dbs_loss_pct > 0
                    and (trigger in ('plateau', 'stagnation', 'escape') or schedule.slow)):
                hop_mask, hop_metrics, hop_scattering, hop_summary = hop
                hop_limit = max(config.dbs_loss_pct, 30 if trigger in ('stagnation', 'escape') else 25)
                hop_key = np.packbits(hop_mask).tobytes()
                min_hop_diff = max(6, best_mask.size // 300)
                if (hop_key not in seen_basins
                        and np.count_nonzero(hop_mask != oracle.mask) >= min_hop_diff
                        and np.count_nonzero(hop_mask != best_mask) >= min_hop_diff
                        and not violates_protection(hop_metrics, config, limits)
                        and not hop_metrics.get('corner_guard')
                        and not (best['feasible'] and not hop_metrics['feasible'])
                        and restart_allowed(best, hop_metrics, hop_limit)):
                    seen_basins.add(np.packbits(oracle.mask).tobytes())
                    seen_basins.add(hop_key)
                    delta_len = int(np.count_nonzero(hop_mask != oracle.mask))
                    restore_oracle(hop_mask)
                    current, scattering = hop_metrics, hop_scattering.copy()
                    moves += 1
                    policy.summary.setdefault('macro_hops', []).append(
                        dict(evaluation=len(history), move=moves, trigger=trigger,
                             source=hop_summary.get('source'), total=hop_metrics['total'],
                             best_total=best['total'], diff_pixels=delta_len))
                    publish('accepted', best_update=False, action='macro_hop')
                    schedule.last_reopen = moves
                    next_scale(reopen=True)
                    return True
            # Never keep rewinding a complete sweep of the same incumbent.
            if (macro and trigger not in ('probe','escape') and reason is None
                    and schedule.last_reopen != moves):
                schedule.last_reopen = moves
                next_scale(reopen=True)
                return True
            return False
        proposal, win_mask, trial, metrics, row = winner
        if proposal is not None:
            oracle.accept(proposal)
            scattering = best_scattering = trial.copy()
        else:
            restore_oracle(win_mask)
            scattering = best_scattering = oracle.current_result()
        current = best = metrics
        best_mask = oracle.mask.copy()
        moves += 1
        stale_restarts = 0
        basin_improved_best = True
        row.update(accepted=True, new_best=True)
        publish('accepted', best_update=True, action='active_exploration')
        significant = (int(np.count_nonzero(win_mask != macro_base)) >= max(6, win_mask.size // 300)
                       or (prev_best_total - best['total']) >= .003 * max(1., abs(prev_best_total)))
        if macro and reason is None and significant:
            schedule.last_reopen = moves
            next_scale(reopen=True)
        return True

    def structural_pass():
        from optimization.structure_coarse import candidates, neighbourhood
        from optimization.spatial_dbs import SpatialExplorer
        nonlocal reason, stale_restarts, basin_improved_best, activity, live_candidate
        base = oracle.mask.copy()
        space = policy.spatial or SpatialExplorer(topology,cells,rng)
        batch = candidates(base,space,mode,policy.scale,groups,oracle,ghz,config.target)
        if not batch:
            return False
        stage_name = '支路粗搜' if policy.scale == 4 else '耦合粗搜'
        policy.stage = stage_name
        limit = config.evaluation_budget
        budget = 90
        if limit is not None:
            budget = min(budget,limit//(24 if policy.summary.get('screening') else 8))
        before = best['rank']
        try:
            activity = dict(kind='coarse', stage=stage_name, index=1, count=len(batch),
                            action=batch[0][0], done=0, budget=max(1, budget//len(batch)))
            notify('progress', dbs_stage_changed=True)
            for i,(action,trial) in enumerate(batch):
                if budget <= 0 or budget_exhausted() or reason:
                    break
                if can_continue and not can_continue():
                    reason = 'user_stop'
                    break
                if np.array_equal(trial,oracle.mask):
                    continue
                local = neighbourhood(base,trial,fine_groups)
                quota = max(1,budget//(len(batch)-i))
                budget -= train_start(trial, quota, action, local,
                                      dict(kind='coarse', stage=stage_name,
                                           index=i+1, count=len(batch), action=action))
        finally:
            activity = None
            live_candidate = None
        if best['rank'] < before:
            stale_restarts = 0
            basin_improved_best = True
        if budget_exhausted() and not reason:
            reason = 'evaluation_budget'
        return True

    def next_scale(reopen=False):
        nonlocal groups, scanned
        if reopen:
            policy.reopen(mode)
            policy.summary.setdefault('coarse_reentries', []).append(len(history))
        groups = policy.next_scale(mode, fine_groups)
        if policy.active and policy.scale == 1 and not policy.active.recent:
            policy.active.rebase(best['total'])
        scanned = 0
        notify('progress', dbs_stage_changed=True)

    if policy:
        screen_starts()
        if reason is None:
            next_scale()

    # Cap permanent table growth; additional probes are independent direct solves.
    interval = {'quick':10000, 'auto':5000, 'balanced':7500, 'deep':3000, 'fine':2000}
    next_probe = interval.get(config.dbs_strategy,5000)
    probe_rounds = {'quick':1,'auto':4,'balanced':3,'deep':6,'fine':5}
    while reason is None:
        if auto:
            phase = best['phase']
            changes = policy.summary['phases']
            if not changes or changes[-1][1] != phase:
                changes.append((len(history),phase))
            if (store is not None and config.dbs_refine_points and len(history)>=next_probe
                    and len(policy.summary['dense_checks']) < probe_rounds[config.dbs_strategy]):
                refine_grid()
                next_probe = len(history)+interval[config.dbs_strategy]
                if reason is not None:
                    break
                next_scale(reopen=True)
        sweep += 1
        scanned = 0
        if release and sweep == release['sweep'] + 1:
            notify('progress', dbs_stage_changed=True)
        if auto and config.dbs_structural and groups and policy.scale in (4,2) and structural_pass():
            if reason:
                break
            if policy.scale == 4 or not policy.spatial:
                next_scale()
                continue
            # Keep ordinary two-port growth after both structural stages. An empty
            # block list lets accepted spatial moves refresh the frontier alone.
            groups = []
            policy.stage = '空间探索'
            notify('progress', dbs_stage_changed=True)
        spatial = {}
        # Keep the original exhaustive sweep. Refresh fronts after every accepted move.
        if policy and policy.spatial and policy.scale in (4, 2, None):
            for group, side, kind in policy.spatial.proposals(oracle.mask, mode, policy.scale or 4):
                # A full fine sweep just rejected single-orbit moves before pairing.
                if policy.scale is None and (len(group) == 1 or (forced and group == orbits[group[0]])):
                    continue
                spatial[group] = (side, kind)
        order = list(spatial)
        order.extend(groups[i] for i in rng.permutation(len(groups)) if groups[i] not in spatial)
        # Compare a full batch against ONE committed network version.
        size = 1
        if auto and policy.scale == 1:
            size = batch_size(config.dbs_strategy,phase,stale_restarts or
                              (policy.active and policy.active.failures >= 4))
        while scanned < len(order):
            selected = None
            actual = 0
            baseline = rank(current,phase) if auto else current['rank']
            while scanned < len(order) and actual < size and not budget_exhausted():
                if can_continue is not None and not can_continue():
                    reason = 'user_stop'
                    break
                group = order[scanned]
                scanned += 1
                mask = oracle.mask.copy()
                for cell in group:
                    mask[cell] = not mask[cell]
                topo = topology.inspect(mask)
                if not topo.valid:
                    rejected += 1
                    notify('progress')
                    continue
                proposal = oracle.propose_flip(*group[0]) if len(group)==1 else oracle.propose_group(group)
                trial = oracle.result(proposal)
                candidate = score(trial, topo, initial)
                blocked = violates_protection(candidate, config, limits) or bool(candidate.get('corner_guard'))
                guarded += int(blocked)
                row = dict(evaluation=len(history)+1, move=moves, phase='dbs', sweep=sweep, scanned=scanned,
                           dbs_active_symmetry=mode, cells=group, candidate=candidate, guard_rejection=blocked,
                           accepted=False, new_best=False)
                if auto:
                    row['batch_size'] = size
                if group in spatial:
                    row['side'], row['operator'] = spatial[group]
                if restarts:
                    row['restart'] = restarts
                if policy:
                    policy.record(row)
                history.append(row)
                actual += 1
                notify('progress')
                key = candidate.get('guide_rank',candidate['rank'])
                if policy and (blocked or key >= baseline):
                    policy.learn(group, candidate['total']-current['total'],False)
                if not blocked and key < baseline and (selected is None or key < selected[0]):
                    selected = key,proposal,trial,candidate,row
            if reason or (can_continue is not None and not can_continue()):
                reason = 'user_stop'
                break
            if selected is not None:
                _,proposal,trial,candidate,row = selected
                if policy:
                    policy.learn(row['cells'],candidate['total']-current['total'],True)
                oracle.accept(proposal)
                current, scattering = candidate, trial
                moves += 1
                row['accepted'] = True
                is_new_best = current['rank'] < best['rank']
                if is_new_best:
                    best, best_mask, best_scattering = current, oracle.mask.copy(), scattering.copy()
                    row['new_best'] = True
                    stale_restarts = 0
                    basin_improved_best = True
                publish('accepted', best_update=is_new_best)
                if not active_step(True, actual) and policy and policy.scale is None and reason is None:
                    next_scale()
                # Every previous rejection referred to a different mask.
                if budget_exhausted():
                    reason = 'evaluation_budget'
                break
            if active_step(False,actual) or reason is not None:
                break
            if budget_exhausted() and scanned < len(order):
                reason = 'evaluation_budget'
                break
        else:
            if policy and budget_exhausted():
                reason = 'evaluation_budget'
            elif policy and policy.scale in (2, 4):
                next_scale()
            elif mode == 'ud' and releases_symmetry(config.enhancement, config.dbs_symmetry_policy):
                if budget_exhausted():
                    reason = 'evaluation_budget'
                elif can_continue is not None and not can_continue():
                    reason = 'user_stop'
                else:
                    # Continue with the exact accepted network, original guards and RNG stream.
                    release = dict(sweep=sweep, evaluations=len(history), accepted_moves=moves,
                                   groups=len(groups))
                    mode = 'none'
                    groups = fine_groups = flip_groups(topology.shape, cells, mode)
                    if policy:
                        policy.stage = '单像素'
            elif policy and policy.scale == 1:
                groups = policy.pairs(oracle.mask)
                if forced:
                    policy.stage = '对称双组'
                    pairs = (mirror_move(pair) for pair in groups)
                    groups = list(dict.fromkeys(g for g in pairs if g and g != orbits[g[0]]))
                scanned = 0
                notify('progress', dbs_stage_changed=True)
            elif policy and not policy.refined and (not auto or store is not None):
                refine_grid()
                if reason is None:
                    next_scale(reopen=bool(policy.summary['added_ghz']))
            elif config.enhancement not in RESTART_METHODS:
                reason = 'converged'
            else:
                seen_basins.add(np.packbits(oracle.mask).tobytes())
                if restarts > 0 and not basin_improved_best:
                    stale_restarts += 1
                if budget_exhausted():
                    reason = 'evaluation_budget'
                elif can_continue is not None and not can_continue():
                    reason = 'user_stop'
                elif (auto and store is not None and config.dbs_refine_points and restarts
                      and len(policy.summary['dense_checks']) < min(restarts+1,probe_rounds[config.dbs_strategy])):
                    refine_grid()
                    next_probe = len(history)+interval[config.dbs_strategy]
                    if reason is None:
                        next_scale(reopen=True)
                elif not unlimited and stale_restarts >= config.dbs_restart_patience:
                    reason = 'converged'
                else:
                    if policy:
                        policy.stage = '自适应扰动'
                    if (auto and unlimited and policy.active and policy.spatial
                            and stale_restarts % 16 in (10,12,14)):
                        if active_step(False,0,escape=True) or reason:
                            continue
                    before_restart, prior_moves = oracle.mask.copy(), moves
                    if try_restart_perturbation():
                        if policy:
                            next_scale(reopen=True)
                    elif moves == prior_moves:
                        # A failed jump must leave the last published state intact.
                        restore_oracle(before_restart)

    active = policy.active if policy else None
    archive = active.export(cells, rng) if active else []
    extra = dict(multiscale=policy.report(), frequencies_ghz=ghz) if policy else {}
    if timed_out:
        reason = 'time_limit'
    return dict(**extra, best_mask=best_mask.copy(), best_scattering=best_scattering.copy(), best=best,
                final_mask=oracle.mask.copy(), final=current, history=history, evaluations=len(history),
                accepted_moves=moves, topology_rejections=rejected, stop_reason=reason, seed=config.seed,
                checkpoint_path=saved, guard_limits=limits, dbs_sweep=sweep, dbs_scanned=scanned,
                dbs_active_symmetry=mode, dbs_release=release,
                dbs_groups=len(order), dbs_guard_rejections=guarded, dbs_converged=reason == 'converged',
                dbs_restarts=restarts, dbs_stale_restarts=stale_restarts,
                escape_moves=0, restart_events=restart_events, restart_count=restarts, restart_evaluations=restart_evals,
                genetic_evaluations=0, genetic_trigger=None, genetic_probes_ghz=None, genetic_rounds=0,
                genetic_selection=None, genetic_patience_changes=[], effective_genetic_patience=None,
                refinement_evaluations=0, duplicate_proposals=0, pareto_front=[], diversity_archive=archive,
                archive_capacity=8 if active else 0, population_min_pixel_distance=None)
