"""First-improvement DBS on the project S-parameter oracle (Sun et al., Fig. 2b)."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

DBS_METHODS = ('dbs', 'dbs_two_stage')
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
    groups = flip_groups(topology.shape, cells, mode)
    release = None
    rng = np.random.default_rng(config.seed)
    store = getattr(oracle, 'store', None)
    geometry = getattr(store, 'checkpoint_geometry', getattr(store, 'geometry', None))
    focus = getattr(oracle, 'focus', None) if config.lc_pass_priority else None
    history = []
    sweep = scanned = moves = rejected = guarded = 0
    saved = None

    def score(s, topo, reference=None):
        metrics = assess(ghz, s, topo, config.island_weight, config.matching_focus, False,
                         config.target, config.scoring_mode, config.lc_pass_priority)
        if focus is not None:
            focus(metrics, ghz, s, reference)
        return metrics

    def notify(kind, **extra):
        if observe is not None:
            observe(dict(kind=kind, phase='dbs', evaluations=len(history), accepted_moves=moves,
                         topology_rejections=rejected, restart_count=0, archive_count=0, archive_capacity=0,
                         genetic_selection=None, dbs_sweep=sweep, dbs_scanned=scanned,
                         dbs_groups=len(groups), dbs_active_symmetry=mode, **extra))

    def publish(kind):
        nonlocal saved
        if checkpoint is not None:
            saved = _save_best(checkpoint, oracle.mask, scattering, ghz, current, config, len(history), geometry)
        notify(kind, evaluation=len(history), best_update=kind == 'accepted', metrics=current.copy(),
               mask=oracle.mask.copy(), scattering=scattering.copy(), checkpoint_path=saved)

    scattering = oracle.current_result()
    initial = current = score(scattering, topology.validate(oracle.mask))
    limits = protection_limits(initial, config, strict=True)
    publish('initial')
    reason = None
    while reason is None:
        sweep += 1
        scanned = 0
        if release and sweep == release['sweep'] + 1:
            notify('progress', dbs_stage_changed=True)
        for index in rng.permutation(len(groups)):
            if can_continue is not None and not can_continue():
                reason = 'user_stop'
                break
            group = groups[index]
            mask = oracle.mask.copy()
            for cell in group:
                mask[cell] = not mask[cell]
            topo = topology.inspect(mask)
            scanned += 1
            if not topo.valid:
                rejected += 1
                notify('progress')
                continue
            proposal = oracle.propose_flip(*group[0]) if len(group) == 1 else oracle.propose_group(group)
            trial = oracle.result(proposal)
            candidate = score(trial, topo, initial)
            blocked = violates_protection(candidate, config, limits) or bool(candidate.get('corner_guard'))
            guarded += int(blocked)
            row = dict(evaluation=len(history)+1, move=moves, phase='dbs', sweep=sweep, scanned=scanned,
                       dbs_active_symmetry=mode, cells=group, candidate=candidate, guard_rejection=blocked, accepted=False, new_best=False)
            history.append(row)
            notify('progress')
            if can_continue is not None and not can_continue():
                reason = 'user_stop'
                break
            if not blocked and candidate['rank'] < current['rank']:
                oracle.accept(proposal)
                current, scattering = candidate, trial
                moves += 1
                row['accepted'] = row['new_best'] = True
                publish('accepted')
                # Every previous rejection referred to a different mask.
                if len(history) == config.evaluation_budget:
                    reason = 'evaluation_budget'
                break
            if len(history) == config.evaluation_budget and scanned < len(groups):
                reason = 'evaluation_budget'
                break
        else:
            if config.enhancement != 'dbs_two_stage' or mode != 'ud':
                reason = 'converged'
            elif len(history) == config.evaluation_budget:
                reason = 'evaluation_budget'
            elif can_continue is not None and not can_continue():
                reason = 'user_stop'
            else:
                # Continue with the exact accepted network, original guards and RNG stream.
                release = dict(sweep=sweep, evaluations=len(history), accepted_moves=moves,
                               groups=len(groups))
                mode = 'none'
                groups = flip_groups(topology.shape, cells, mode)

    return dict(best_mask=oracle.mask.copy(), best_scattering=scattering.copy(), best=current,
                final_mask=oracle.mask.copy(), final=current, history=history, evaluations=len(history),
                accepted_moves=moves, topology_rejections=rejected, stop_reason=reason, seed=config.seed,
                checkpoint_path=saved, guard_limits=limits, dbs_sweep=sweep, dbs_scanned=scanned,
                dbs_active_symmetry=mode, dbs_release=release,
                dbs_groups=len(groups), dbs_guard_rejections=guarded, dbs_converged=reason == 'converged',
                escape_moves=0, restart_events=[], restart_count=0, restart_evaluations=0,
                genetic_evaluations=0, genetic_trigger=None, genetic_probes_ghz=None, genetic_rounds=0,
                genetic_selection=None, genetic_patience_changes=[], effective_genetic_patience=None,
                refinement_evaluations=0, duplicate_proposals=0, pareto_front=[], diversity_archive=[],
                archive_capacity=0, population_min_pixel_distance=None)
