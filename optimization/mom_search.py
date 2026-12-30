"""Budgeted pixel search driven by an S-parameter oracle; importing starts no work."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field, replace
import json
import math
from pathlib import Path
from time import sleep

import numpy as np

from optimization.pngf_dbs_search import DBS_METHODS, RESTART_METHODS, MULTISCALE
from optimization.mom_pixel_updates import PixelNetwork
from optimization.genetic import BottleneckWatch, Population
from optimization.objective import PASSBAND_GHZ, PASS_S11_MAX_DB, SCORING_MODES, score as rf_score
from optimization.pixel_topology import PixelTopology, connection_requirement, path_policy
from optimization.regional_moves import RegionalMoves
from optimization.filter_target import FilterTarget, target_from
from optimization.restart_moves import perturb, RANGES
from optimization.nsga2 import NSGAPopulation
from optimization.map_elites import MapElites


class _DefaultBudget(int):
    # Distinguish an omitted budget from an explicit cap of 1000.
    pass


@dataclass(frozen=True)
class SearchConfig:
    seed: int = 42
    enhancement: str = 'tabu'
    evaluation_budget: int | None = _DefaultBudget(1000)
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
    scoring_mode: str = 'all'
    protect_other_metrics: bool = False
    bounded_exploration: bool = False
    explore_pass_s21_db: float = .3
    explore_pass_s11_db: float = 2.
    explore_upper_stop_db: float = 1.
    dc_path_policy: str = 'auto'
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
    paper_workers: int = 1
    paper_population: int = 64
    paper_generations: int = 15
    paper_tournament: int = 4
    paper_elites: int = 2
    paper_mutation_start: float = .1
    paper_mutation_end: float = 0.
    paper_initial_density: float = .6
    paper_density_max: float | None = None
    paper_random_start: bool = False
    paper_inherit: bool = False
    lc_pass_priority: bool = False
    tune_lc: bool = False
    reference_high_db: tuple = ()
    dbs_symmetry: str = 'none'
    dbs_workers: int = 1
    dbs_random_start: bool = False
    dbs_dual_growth: bool = False
    dbs_template: str = ''
    dbs_restart_patience: int = 5
    dbs_restart_candidates: int = 4
    dbs_starts: int = 4
    dbs_strict_start: bool = True
    dbs_spatial: bool = True
    dbs_s22: bool = False
    dbs_loss_pct: int = 5
    dbs_strategy: str = 'legacy'
    dbs_auto_seed: bool = False
    dbs_unlimited: bool = False
    dbs_time_limit: int = 0
    dbs_active: bool = True
    dbs_interval: int = 20
    dbs_pairs: int = 2000
    dbs_refine_points: int = 4
    allow_islands: bool = True
    forbid_diagonal: bool = False
    dbs_symmetry_policy: str = 'free'
    dbs_tree_growth: bool = False
    dbs_structural: bool = True

    @property
    def network_mode(self):
        if self.enhancement in DBS_METHODS and (self.dbs_symmetry != 'none' or self.enhancement in RESTART_METHODS):
            return 'dbs'
        return self.enhancement == 'adaptive'

    def __post_init__(self):
        object.__setattr__(self, 'target', target_from(self.target))
        if type(self.dbs_tree_growth) is not bool or type(self.dbs_structural) is not bool:
            raise ValueError('树状生长与结构粗搜开关必须是布尔值')
        if self.dbs_tree_growth and (self.enhancement != MULTISCALE or
                                     self.dbs_dual_growth is not True or self.dbs_random_start is not True):
            raise ValueError('双端树状生长仅用于自适应多尺度 DBS 双端随机起点')
        if type(self.forbid_diagonal) is not bool:
            raise ValueError('禁止对角接触必须是布尔值')
        if type(self.allow_islands) is not bool:
            raise ValueError('允许孤岛必须是布尔值')
        connection_requirement(self.target, self.dc_path_policy)
        if isinstance(self.evaluation_budget, _DefaultBudget):
            object.__setattr__(self, 'evaluation_budget', None if self.enhancement in DBS_METHODS else 1000)
        if self.enhancement in DBS_METHODS:
            from optimization.pngf_dbs_search import SYMMETRIES, SYMMETRY_POLICIES, TEMPLATES
            if self.dbs_symmetry_policy not in SYMMETRY_POLICIES:
                raise ValueError('未知 DBS 对称策略')
            if self.dbs_symmetry_policy == 'force' and self.dbs_symmetry != 'ud':
                raise ValueError('强制对称要求起点和结构均上下对称')
            # Historical callers supply the resolved mirror mode directly.
            if self.dbs_symmetry_policy == 'free' and self.dbs_symmetry != 'none':
                object.__setattr__(self, 'dbs_symmetry_policy', 'auto')
            if self.enhancement == MULTISCALE:
                if self.dbs_strategy not in ('auto','quick','balanced','fine','deep','legacy'):
                    raise ValueError('未知多尺度策略')
                if type(self.dbs_time_limit) is not int or self.dbs_time_limit < 0:
                    raise ValueError('运行时限必须为非负整数秒')
                if any(type(v) is not bool for v in (self.dbs_auto_seed, self.dbs_unlimited)):
                    raise ValueError('随机种子与重启开关必须是布尔值')
                if self.scoring_mode != 'all' or self.matching_focus or self.lc_pass_priority:
                    raise ValueError('自适应多尺度 DBS 需要综合指标')
                if self.dbs_symmetry not in ('none', 'ud'):
                    raise ValueError('自适应多尺度 DBS 仅支持上下对称或单像素')
                if any(type(v) is not bool for v in (self.dbs_strict_start, self.dbs_spatial, self.dbs_s22, self.dbs_active)):
                    raise ValueError('多尺度策略开关必须是布尔值')
                for value, lo, hi in ((self.dbs_interval, 1, 500), (self.dbs_loss_pct, -1, 100), (self.dbs_starts, 1, 32), (self.dbs_pairs, 1, 10000),
                                      (self.dbs_refine_points, 0, 16)):
                    if type(value) is not int or not lo <= value <= hi:
                        raise ValueError('自适应多尺度 DBS 参数越界')
            if self.dbs_dual_growth and (self.enhancement != MULTISCALE or not self.dbs_random_start):
                raise ValueError('双端随机生长仅用于自适应多尺度 DBS 随机起点')
            if self.dbs_template and (self.dbs_template not in TEMPLATES or self.dbs_random_start):
                raise ValueError('DBS 起点配置冲突')
            if self.dbs_symmetry not in SYMMETRIES or type(self.dbs_workers) is not int or not 1 <= self.dbs_workers <= 64:
                raise ValueError('Invalid DBS symmetry or frequency worker count')
            if (type(self.dbs_restart_patience) is not int or not 1 <= self.dbs_restart_patience <= 100
                    or type(self.dbs_restart_candidates) is not int or not 1 <= self.dbs_restart_candidates <= 32):
                raise ValueError('Invalid DBS restart patience or candidate count')
            if self.evaluation_budget is not None and (type(self.evaluation_budget) is not int or self.evaluation_budget < 1):
                raise ValueError('DBS 安全上限须为正整数或留空')
            for key in ('genetic_on_stall', 'genetic_external_seeds', 'regional_groups', 'restart_enabled',
                        'hybrid_refinement', 'bounded_exploration', 'tune_lc', 'paper_random_start', 'paper_inherit'):
                object.__setattr__(self, key, False)
        # Accept old saved configurations, but never reactivate the retired low-band stage.
        object.__setattr__(self, 'lowband_first', False)
        if self.scoring_mode not in SCORING_MODES:
            raise ValueError('Unknown scoring mode')
        if self.scoring_mode == 'lower_stop_s21' and self.target.kind != 'bandpass':
            raise ValueError('低侧阻带探索仅适用于带通目标')
        if self.bounded_exploration and self.scoring_mode != 'lower_stop_s21':
            raise ValueError('有限退让仅适用于低侧阻带S21探索')
        if any(not math.isfinite(v) or v < 0 for v in (
                self.explore_pass_s21_db, self.explore_pass_s11_db, self.explore_upper_stop_db)):
            raise ValueError('探索退让量必须为非负有限dB值')
        if self.scoring_mode != 'all':
            object.__setattr__(self, 'matching_focus', False)
        if self.matching_focus and self.target != FilterTarget():
            raise ValueError('旧S11专项试验仅支持原默认低通指标')
        if self.enhancement not in ('none', 'tabu', 'anneal', 'genetic', 'nsga2', 'map_elites', 'paper_ga', 'adaptive', *DBS_METHODS):
            raise ValueError('Choose none, tabu, anneal or genetic')
        if type(self.paper_workers) is not int or not 1 <= self.paper_workers <= 61:
            raise ValueError('Invalid paper GA worker count')
        if (type(self.paper_population) is not int or self.paper_population < 4
                or type(self.paper_generations) is not int or self.paper_generations < 1
                or type(self.paper_tournament) is not int or not 2 <= self.paper_tournament <= self.paper_population
                or type(self.paper_elites) is not int or not 1 <= self.paper_elites <= self.paper_population-2):
            raise ValueError('Invalid paper-GA population, generations, tournament or elites')
        if (not all(math.isfinite(v) for v in (self.paper_mutation_start, self.paper_mutation_end, self.paper_initial_density))
                or not 0 <= self.paper_mutation_end <= self.paper_mutation_start <= 1
                or not 0 < self.paper_initial_density < 1):
            raise ValueError('Invalid paper-GA mutation schedule or initialization density')
        if self.paper_density_max is not None and not self.paper_initial_density <= self.paper_density_max < 1:
            raise ValueError('初始金属概率须满足 0 < 下限 ≤ 上限 < 1')
        if self.enhancement == 'adaptive':
            if self.reference_high_db and (len(self.reference_high_db) != 2 or
                                           not all(map(math.isfinite, self.reference_high_db))):
                raise ValueError('需要两段高侧保护上限')
            for key in ('genetic_on_stall', 'genetic_external_seeds', 'restart_enabled',
                        'matching_focus', 'bounded_exploration'):
                object.__setattr__(self, key, False)
            object.__setattr__(self, 'scoring_mode', 'all')
        if self.enhancement == 'paper_ga':
            if self.paper_inherit:
                if self.paper_random_start:
                    raise ValueError('全随机和继承种群不能同时启用')
                object.__setattr__(self, 'genetic_external_seeds', False)
            # Ignore legacy numeric budgets, including those supplied by old scripts.
            object.__setattr__(self, 'evaluation_budget', None)
            for key in ('genetic_on_stall', 'regional_groups', 'restart_enabled', 'hybrid_refinement'):
                object.__setattr__(self, key, False)
        elif self.enhancement not in DBS_METHODS and (self.evaluation_budget is None or self.evaluation_budget < 1):
            raise ValueError('Invalid evaluation budget')
        if self.tabu_tenure < 1 or self.escape_steps < 0:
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
           target=None, scoring_mode='all', lc_pass_priority=False):
    """Rank actual samples; lowband_first is an ignored legacy argument."""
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
                   singletons=topology.singletons, rank=(int(not electrical['feasible']), total))
    if hasattr(topology,'signal_ground_connected'):
        metrics['signal_ground_connected'] = topology.signal_ground_connected
    if scoring_mode not in SCORING_MODES:
        raise ValueError('Unknown scoring mode')
    metrics['scoring_mode'] = scoring_mode
    four = np.flatnonzero(np.asarray(frequencies_ghz) == 4.)
    if len(four):
        metrics['s21_4ghz_db'] = float(db[four[0], 1])
    if lc_pass_priority:
        if len(four) != 1 or scoring_mode != 'all' or matching_focus:
            raise ValueError('双支路通带优先需要综合评分和唯一的 4 GHz 采样')
        if not electrical['feasible']:
            reflection = max(0., electrical['worst_s11_db']-target.pass_s11_max_db)
            loss = max(0., target.pass_s21_min_db-electrical['worst_pass_s21_db'])
            cost = reflection**2 + 4*loss**2 + .1*electrical['violation_cost']
            metrics.update(score=cost, total=cost+penalty, rank=(1, cost+penalty))
        return metrics
    if scoring_mode != 'all':
        from optimization.objective import SINGLE_METRICS
        key,direction=SINGLE_METRICS[scoring_mode]
        value = direction*electrical[key]
        metrics.update(score=value, total=value+penalty, rank=(0, value+penalty))
        return metrics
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
    return metrics


def protection_limits(initial, config, *, strict=False):
    """Fixed-start guards shared by all search algorithms."""
    if config.lc_pass_priority:
        if initial['s21_4ghz_db'] > -20. + 1e-8:
            raise ValueError('起点 4 GHz S21 未达到 −20 dB，不能启用保护')
        return dict(max_4ghz_db=-20.)
    if config.scoring_mode == 'lower_stop_s21' and (config.bounded_exploration or config.protect_other_metrics):
        relaxed = config.bounded_exploration and not strict
        return dict(max_pass_s11_db=initial['worst_s11_db']+(config.explore_pass_s11_db if relaxed else 0.),
                    min_pass_s21_db=initial['worst_pass_s21_db']-(config.explore_pass_s21_db if relaxed else 0.),
                    max_upper_stop_db=initial['upper_stop_s21_db']+(config.explore_upper_stop_db if relaxed else 0.))
    if config.protect_other_metrics and config.scoring_mode != 'all':
        mode=config.scoring_mode
        limits={}
        if mode!='stop_s21': limits['max_stop_s21_db']=initial['worst_stop_s21_db']
        if mode!='pass_s11': limits['max_pass_s11_db']=initial['worst_s11_db']
        if mode!='pass_s21': limits['min_pass_s21_db']=initial['worst_pass_s21_db']
        if mode=='stop_s21': limits['min_stop_s11_db']=initial['lowest_stop_s11_db']
        return limits
    if config.matching_focus:
        return dict(min_pass_s21_db=initial['worst_pass_s21_db']-config.pass_s21_guard_db,
                    max_stop_s21_db=initial['worst_stop_s21_db']+config.stop_s21_guard_db)
    return None


def violates_protection(candidate, config, limits):
    if limits is None:
        return False
    tol = 1e-9 if config.protect_other_metrics and config.scoring_mode != 'all' else 0.
    return (('max_4ghz_db' in limits and candidate['s21_4ghz_db'] > limits['max_4ghz_db']+1e-8)
            or ('max_upper_stop_db' in limits and candidate['upper_stop_s21_db'] > limits['max_upper_stop_db']+tol)
            or ('max_stop_s21_db' in limits and candidate['worst_stop_s21_db'] > limits['max_stop_s21_db']+tol)
            or ('min_stop_s11_db' in limits and candidate['lowest_stop_s11_db'] < limits['min_stop_s11_db']-tol)
            or ('max_pass_s11_db' in limits and candidate['worst_s11_db'] > limits['max_pass_s11_db']+tol)
            or ('min_pass_s21_db' in limits and candidate['worst_pass_s21_db'] < limits['min_pass_s21_db']-tol))


def _save_best(path, mask, scattering, ghz, metrics, config, evaluation, geometry=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.name}.{evaluation:08d}.tmp')
    summary = json.dumps(dict(best=metrics, config=asdict(config), evaluation=evaluation, geometry=geometry,
                              dc_path_policy=path_policy(config.target, config.dc_path_policy,
                                                         has_bv=bool((geometry or {}).get('model_settings'))),
                              island_policy='allow_all_penalized' if config.allow_islands else 'forbid_floating'))

    def write(target):
        with target.open('wb') as f:
            features = (geometry or {}).get('model_features',())
            extra = dict(requires_model_features=np.array(features)) if features else {}
            np.savez_compressed(f, mask=mask, scattering=scattering, frequencies_ghz=ghz, summary=summary, **extra)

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
    topology = replace(topology, allow_islands=config.allow_islands, forbid_diagonal=config.forbid_diagonal,
                       require_connected=connection_requirement(
        config.target, config.dc_path_policy, has_bv=topology.has_bv))
    store = getattr(oracle,'store',None)
    model_geometry = getattr(store,'checkpoint_geometry',getattr(store,'geometry',None))
    if cells is None:
        cells = tuple(np.ndindex(topology.shape))
    else:
        cells = tuple((int(r), int(c)) for r, c in cells)
    if not cells or len(set(cells)) != len(cells) or any(
            not (0 <= r < topology.shape[0] and 0 <= c < topology.shape[1]) for r, c in cells):
        raise ValueError('Search cells must be distinct and inside the pixel grid')
    start_topology = topology.validate(oracle.mask)
    if config.enhancement in DBS_METHODS:
        if config.enhancement == MULTISCALE and topology.has_bv:
            raise ValueError('自适应多尺度 DBS 仅支持普通像素版图')
        from optimization.pngf_dbs_search import search_dbs
        return search_dbs(oracle, topology, frequencies_ghz, config, cells, checkpoint, observe, can_continue)
    if config.enhancement == 'adaptive':
        from optimization.adaptive import search_adaptive
        return search_adaptive(oracle, topology, frequencies_ghz, config, cells, checkpoint,
                               observe, can_continue)
    if config.enhancement == 'paper_ga':
        from optimization.paper_ga import search_generations
        return search_generations(oracle, topology, frequencies_ghz, config, cells, checkpoint,
                                  observe=observe, can_continue=can_continue, genetic_seeds=genetic_seeds)
    rng = np.random.default_rng(config.seed)
    regional = RegionalMoves(topology.shape, cells) if config.regional_groups else None
    first = oracle.current_result()
    watch = BottleneckWatch(frequencies_ghz, first, target=config.target, scoring_mode=config.scoring_mode) if (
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
                     config.matching_focus, False, config.target, config.scoring_mode, config.lc_pass_priority)
    resonators = None
    focus = getattr(oracle, 'focus', None) if config.lc_pass_priority else None
    if focus is not None:
        focus(current,frequencies_ghz,first)
        initial = current.copy()
    if config.tune_lc:
        from optimization.lc_moves import ResonatorMoves
        resonators = getattr(oracle, 'move_factory', ResonatorMoves)(rng)
        current['lc_elements'] = list(store.selected)
    single_guard = protection_limits(current, config)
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
    eligible_cells = set(cells)
    cancelled = False
    last_best = last_restart = restart_level = restart_count = restart_evaluations = 0
    restart_events = []
    perturbations_seen = {np.packbits(best_mask).tobytes()}
    guard = dict(min_pass_s21_db=current['worst_pass_s21_db']-config.pass_s21_guard_db,
                 max_stop_s21_db=current['worst_stop_s21_db']+config.stop_s21_guard_db)
    protect_single = (config.protect_other_metrics or config.bounded_exploration) and config.scoring_mode != 'all'
    shared_limits = single_guard
    strict_limits = protection_limits(current, config, strict=True)

    def improves_best(candidate):
        return (candidate['rank'] < best['rank'] and not (
            config.bounded_exploration and violates_protection(candidate, config, strict_limits)))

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
        if config.bounded_exploration:
            candidate['exploration_only'] = violates_protection(candidate, config, strict_limits)
        return violates_protection(candidate, config, shared_limits)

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
                               config.matching_focus, False, config.target, config.scoring_mode, config.lc_pass_priority)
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
        if improves_best(current):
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
        if resonators is not None:
            candidates = resonators.interleave(candidates, store.selected)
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
            lc_move = resonators is not None and cell[0] == -1
            paired = lc_move and len(move)==2 and move[1][0]>=0
            if paired:
                pixel = move[1]
                if pixel not in eligible_cells or not oracle.mask[pixel]:
                    continue
                mask = oracle.mask.copy()
                mask[pixel] = False
                topo = topology.inspect(mask)
                if not topo.valid:
                    topology_rejections += 1
                    continue
                proposal = oracle.propose_lc((cell[1],),mask)
            elif lc_move:
                topo = topology.inspect(oracle.mask)
                proposal = oracle.propose_lc(tuple(p[1] for p in move))
            else:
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
                               config.matching_focus, False, config.target, config.scoring_mode, config.lc_pass_priority)
            if focus is not None:
                focus(candidate,frequencies_ghz,s,initial)
            blocked = mode == 'tabu' and any(moves < tabu_until.get(p, 0) for p in move)
            aspiration = blocked and candidate['rank'] < best['rank']
            row = dict(evaluation=len(history)+1, move=moves, phase=mode, cell=list(cell),
                       candidate=candidate, tabu=blocked, aspiration=aspiration,
                       accepted=False, new_best=False)
            if resonators is not None:
                candidate['lc_elements'] = list(proposal[2] if lc_move else store.selected)
            if paired:
                row.update(cell=list(pixel),operator='resonator_pixel',lc_toggles=[int(cell[1])])
            elif lc_move:
                row.update(cell=None, operator='resonator', lc_toggles=[int(p[1]) for p in move])
            elif regional is not None:
                row.update(cells=[list(p) for p in move], size=len(move),
                           region=list(regional.region(cell)))
            if lc_move and focus is not None:
                row.update(oracle.region_trial(cell[1],current,candidate))
            guarded = is_guarded(candidate) or bool(candidate.get('corner_guard'))
            if config.matching_focus or protect_single or config.lc_pass_priority:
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
        if improves_best(current):
            best, best_mask, best_s = current, np.array(oracle.mask, copy=True), s.copy()
            row['new_best'] = True
            if checkpoint is not None:
                saved_checkpoint = _save_best(checkpoint, best_mask, best_s, frequencies_ghz,
                                              best, replace(config, genetic_patience=applied_patience),
                                              row['evaluation'], model_geometry)
        if config.enhancement == 'tabu':
            expiry = moves + config.tabu_tenure
            keys = [(-1,i) for i in row['lc_toggles']] if 'lc_toggles' in row else row.get('cells', (row['cell'],))
            if row.get('operator')=='resonator_pixel':
                keys.append(row['cell'])
            for p in keys:
                tabu_until[tuple(p)] = expiry
            row['tabu_until_move'] = expiry
        notify('accepted', evaluation=row['evaluation'], best_update=row['new_best'],
               metrics=current.copy(), mask=np.array(oracle.mask, copy=True), scattering=s.copy(),
               action='resonator' if 'lc_toggles' in row else 'search',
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
                               config.matching_focus, False, config.target, config.scoring_mode, config.lc_pass_priority)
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
                if improves_best(candidate):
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

    if focus is not None:
        single_guard.update(max_pass_s11_db=max(-15.,initial['worst_s11_db']),
                            min_pass_s21_db=min(-1.5,initial['worst_pass_s21_db']),
                            max_12ghz_db=max(-20.,initial['s21_12_db']),
                            max_12_5ghz_db=max(-20.,initial['s21_12_5_db']))
    return dict(best_mask=best_mask, best_scattering=best_s, best=best,
                final_mask=final_mask, final=current,
                history=history, evaluations=len(history), accepted_moves=moves,
                topology_rejections=topology_rejections, escape_moves=escape_count,
                seed=config.seed, stop_reason=stop_reason,
                guard_limits=single_guard if protect_single or config.lc_pass_priority else guard if config.matching_focus else None,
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
    topology = PixelTopology.from_layout(store.layout, connection_requirement(config.target, config.dc_path_policy))
    if initial_mask is not None:
        replace(topology, allow_islands=config.allow_islands, forbid_diagonal=config.forbid_diagonal).validate(initial_mask)
    if config.enhancement == 'paper_ga' and config.paper_workers > 1:
        from optimization.paper_processes import population_network
        with population_network(store, np.asarray(frequencies_ghz)*1e9, initial_mask,
                                config.paper_workers) as oracle:
            return search(oracle, topology, frequencies_ghz, config, cells, checkpoint,
                          observe=observe, can_continue=can_continue, genetic_seeds=genetic_seeds,
                          genetic_patience=genetic_patience)
    oracle = PixelNetwork(store, np.asarray(frequencies_ghz)*1e9, initial_mask,
                          mixed=config.network_mode)
    # Reuse one worker per frequency across the generation loop, preserving sample order.
    pool = (ThreadPoolExecutor(max_workers=len(frequencies_ghz), thread_name_prefix='pngf')
            if config.enhancement == 'paper_ga' else nullcontext())
    with pool as oracle.frequency_pool:
        return search(oracle, topology, frequencies_ghz, config, cells, checkpoint,
                      observe=observe, can_continue=can_continue, genetic_seeds=genetic_seeds,
                      genetic_patience=genetic_patience)
