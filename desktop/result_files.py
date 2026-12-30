"""Shared result names and offline snapshot exports; run_storage owns run paths."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
import re
import shutil

import numpy as np

from geometry.pixel_design import ROOT, export
from optimization.pngf_dbs_search import DBS_METHODS, MULTISCALE
from optimization.filter_target import target_from
from optimization.objective import SCORING_MODES
from optimization.pixel_topology import PATH_POLICIES

RESULT_ROOT = ROOT/'optimization_results'
INITIAL = '起始版图及S参数'
PROCESS = '中间过程'
BEST = '最优版图及S参数'
ALGORITHMS = dict(dbs='PNGF_DBS', dbs_two_stage='PNGF_DBS_先对称后单像素', dbs_restart='PNGF_DBS_重启扰动',
                  dbs_multiscale='PNGF_DBS_自适应多尺度', adaptive='自适应NSGAII_极小极大_精修', none='贪心',
                  tabu='贪心_禁忌', anneal='贪心_退火', genetic='直接遗传_精修', nsga2='NSGAII_精修',
                  map_elites='MAPElites_结构探索', paper_ga='论文式_代际遗传')


def results_directory(geometry):
    experiment = geometry.get('experiment_id')
    if experiment is None:
        return RESULT_ROOT
    if not isinstance(experiment, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', experiment):
        raise ValueError('Invalid experiment identifier')
    return ROOT/f'optimization_results_{experiment}'


def discard_run(directory, output_root):
    """Remove one verified optimizer run inside its explicitly selected output root."""
    from desktop.run_storage import SCHEMA, RUN_ID, run_path
    original = Path(directory)
    if original.is_symlink() or original.is_junction():
        raise ValueError(f'拒绝删除链接目录：{original}')
    root, target = Path(output_root).resolve(), Path(directory).resolve()
    if target == root or not target.is_relative_to(root):
        raise ValueError(f'拒绝清理运行目录之外的路径：{target}')
    manifest = json.loads((target/'manifest.json').read_text(encoding='utf-8'))
    if not isinstance(manifest.get('config'), dict) or 'initial_grid' not in manifest:
        raise ValueError(f'不是有效的优化运行目录，未删除：{target}')
    info = manifest.get('run_layout', {})
    if info.get('schema') == SCHEMA:
        if (not RUN_ID.fullmatch(info.get('run_id', '')) or manifest.get('run_id') != info['run_id']
                or Path(info.get('root', '')).resolve() != root):
            raise ValueError(f'运行身份或根目录不一致，未删除：{target}')
        expected = {run_path(root, info).resolve()}
        if (target/'summary.json').is_file():
            summary = json.loads((target/'summary.json').read_text(encoding='utf-8'))
            status = '已完成' if summary.get('completion_status') == 'completed' else '未完成'
            expected.add(run_path(root, info, summary.get('evaluations', 0), status).resolve())
        if target not in expected:
            raise ValueError(f'目录与本轮归档设置不一致，未删除：{target}')
    elif not re.fullmatch(r'\d{8}-\d{6}-[0-9a-f]{8}', target.name):
        raise ValueError(f'不是有效的优化运行目录，未删除：{target}')
    shutil.rmtree(target)


def target_folder(target):
    return dict(lowpass='低通', bandpass='带通', highpass='高通', multiband='多通带')[target_from(target).kind]


def save_target_description(run, manifest, summary=None):
    """Publish a readable specification from this run's saved configuration."""
    config = manifest['config']
    summary = {} if summary is None else summary
    changes = summary.get('genetic_patience_changes', [])
    log = run/PROCESS/'runtime_parameters.jsonl'
    if not changes and log.is_file():
        changes = [json.loads(line) for line in log.read_text(encoding='utf-8').splitlines() if line.strip()]
    effective_patience = summary.get('effective_genetic_patience',
        changes[-1]['value'] if changes else config.get('genetic_patience'))
    status = summary.get('completion_status', manifest.get('completion_status', 'running'))
    status_label = {'running': '运行中', 'completed': '已结束（不代表指标达标）',
                    'interrupted': '中途停止，未完整结束', 'error': '异常结束'}.get(status, status)
    reason = summary.get('stop_reason', '尚未结束')
    reason_label = {'evaluation_budget': '候选试算预算用尽', 'user_stop': '用户停止',
                    'error': '运行异常', 'local_minimum': '局部搜索无改善',
                    'escape_budget': '跳出步预算用尽', 'genetic_budget': '遗传预算用尽',
                    'genetic_no_candidates': '无法生成新遗传候选',
                    'no_admissible_escape': '无符合保护要求的跳出候选',
                    'restart_no_admissible': '回退扰动无可接受候选'}.get(reason, reason)
    reason_label = {'converged': '完整扫描无改善，DBS 已收敛', 'generation_budget': '论文式GA计划代数已完成',
                    'paper_initialization_exhausted': '未能补足合法且通过保护的初始种群',
                    'paper_no_admissible_offspring': '本代无法补足通过约束的后代'}.get(reason, reason_label)
    target = target_from(config.get('target'))
    frequencies = manifest['frequencies_ghz']
    bands = lambda band: f'{band[0]:g}–{band[1]:g} GHz'
    policy = manifest.get('dc_path_policy', 'not_recorded')
    islands = ('允许单格及多格浮置岛，按岛数软惩罚' if manifest.get('island_policy') in ('allow_all_penalized','allow_floating_penalized_grounded_not_penalized')
               else '历史未记录，不能按当前规则推断')
    mode = config.get('scoring_mode', 'all')
    rule = ('未达标先减少超标，各段阻带等权计算平均平方超标；NSGA-II分别评价各段阻带最高S21；全部达标后继续压低所有阻带里最高的S21。' if mode == 'all' else
            '只降低通带最高S11；其他电气指标只展示，不限制接受。' if mode == 'pass_s11' else
            '只提高通带最低S21；其他电气指标只展示，不限制接受。')
    protection = config.get('protect_other_metrics', False) and mode != 'all'
    bounded = config.get('bounded_exploration', False) and mode == 'lower_stop_s21'
    single_rules={'pass_s11':'降低通带最高S11','pass_s21':'提高通带最低S21',
                  'lower_stop_s21':'降低低侧阻带最高S21','stop_s21':'降低所有阻带里最高S21','stop_s11':'提高所有阻带里最低S11，使最弱反射接近0 dB'}
    if mode!='all': rule=single_rules[mode]+'；未勾选保护时，其他电气指标只展示，不限制接受。'
    if config.get('lc_pass_priority'):
        rule = ('4 GHz 的 S21 不高于 −20 dB，否则拒绝。未达标时通带最差 S11 超标平方加上通带最低 S21 '
                '超标平方的 4 倍，再加原综合超标代价的 0.1 倍和浮置岛罚分。达标后继续压低最差阻带 S21。')
    if protection:
        rule = single_rules[mode] + '；其他电气指标的最差值不得差于本轮起点。'
    if bounded:
        rule = '降低低侧阻带最高S21；候选按配置允许有限退让，正式最佳仍要求通带S11/S21及高侧S21不差于起点。'
    selection = (config.get('enhancement') if config.get('enhancement') in ('nsga2', 'map_elites', 'paper_ga') else 'scalar'
                 if config.get('enhancement') == 'genetic' else config.get('genetic_selection', 'scalar'))
    adaptive = config.get('enhancement') == 'adaptive'
    multiscale = config.get('enhancement') == MULTISCALE
    if multiscale:
        rule = ('未达标时按均方超标 60% 和最差点超标平方 40% 评分，各段阻带等权。'
                '全部达标后继续压低最差阻带 S21。')
    if config.get('enhancement') in DBS_METHODS:
        selection = '未启用'
    if adaptive:
        islands = '允许浮置岛，岛数参与非支配排序和同分比较'
        rule = ('先检查显式保护，优先建立通带并改善匹配，再控制带边、反弹和最差相对超标量。'
                '通带 S11、插损及已保护阻带的自动退让上限分别为 1、0.3、2 dB，达标项优先守住目标。'
                '全部达标后降低最高阻带 S21。按父代收益学习区域与变异方式，浮置岛数参与排序。')
        if manifest.get('cooperation'):
            rule += (' 带通五种群共享候选预算。通带门槛和显式保护优先，未达标时综合最差泄漏、'
                     '分区峰值、按频宽积分的超标面积、超标带宽、反弹与通带缺口。')
        if manifest.get('sample_plans'):
            rule += f" 本轮由 {len(manifest['sample_plans'][0])} 点增至 {len(frequencies)} 点，补频记录见中间过程 learning.json。"
    elif config.get('allow_islands', True):
        rule += '浮置岛罚分仍计入总分。'
    if not config.get('allow_islands', True):
        islands = '禁止浮置孤岛（包括单格），已接地分量除外，违规候选在电磁求解前淘汰'
        rule = rule.replace('浮置岛数参与排序。', '').replace('和浮置岛罚分', '')
    topology = dict(disconnected='禁止两端连续金属直通；两端各自接触设计区，允许耦合传输',
                    unrestricted='允许两端直通或不直通；优化中可建立或打断直通路径',
                    connected='两端须通过共边金属连通', not_recorded='历史运行未记录，不能按新规则推断')[policy]
    text = [
        '# 本轮优化目标与参数', '',
        f'- 运行ID：{manifest.get("run_id", "未记录")}',
        f'- 起始版图：{manifest.get("initial_grid", "未记录")}',
        f'- 直通选项：{PATH_POLICIES.get(config.get("dc_path_policy", "auto"), "未记录")}',
        f'- 类型：{target_folder(target)}',
        f'- 导通拓扑：{topology}',
        f'- 孤岛规则：{islands}',
        '- 像素对角接触：' + ('禁止，仅角点相接的金属像素对会被淘汰' if config.get('forbid_diagonal') else '允许'),
        f'- 评分模式：{SCORING_MODES[mode]}',
        f'- 通带：{" / ".join(bands(b) for b in target.pass_intervals)}',
        f'- 通带 S11 ≤ {target.pass_s11_max_db:g} dB',
        f'- 通带 S21 ≥ {target.pass_s21_min_db:g} dB',
        f'- 阻带：{"；".join(bands(b) for b in target.stopbands)}',
        f'- 所有阻带内 S21 ≤ {target.stop_s21_max_db:g} dB',
        f'- 过渡带：{"；".join(f"{bands(b)}（宽 {b[1]-b[0]:g} GHz）" for b in target.transitions)}，内部不评分。',
        f'- 当前接受与排名规则：{rule}',
        f'- 单项优化保护其他指标：{"开启，以起点最差值为固定底线" if protection else "关闭或综合模式不使用"}',
        f'- 低侧零点有限退让：{"开启" if bounded else "关闭"}；相对本轮起点，通带最低S21可下降{config.get("explore_pass_s21_db", .3):g} dB，通带最差S11可升高{config.get("explore_pass_s11_db", 2.):g} dB，高侧最高S21可升高{config.get("explore_upper_stop_db", 1.):g} dB。仅放行探索候选；正式最佳的上述三项仍不可差于起点，最终设计阈值不变。',
        f'- 保护底线（dB）：{json.dumps(summary.get("guard_limits"), ensure_ascii=False) if summary.get("guard_limits") is not None else "未启用或待初始仿真确定"}',
        f'- S11 专项模式：{"开启" if config.get("matching_focus") else "关闭"}',
        (f'- 每个浮置岛罚分：{config.get("island_weight", .1):g}' if config.get('allow_islands', True)
         else '- 浮置岛罚分不适用，已启用硬约束'),
        f'- 遗传选择：{selection}；初始遗传停滞阈值 {config.get("genetic_patience", 250)} 次（运行中修改另记日志）',
        f'- MAP-Elites每轴分箱：{config.get("map_bins", 6)}；容量上限 {config.get("map_bins", 6)**2}（仅该方法生效）',
        f'- 停滞回退扰动：{"开启" if config.get("restart_enabled", False) else "关闭或历史未记录"}；'
        f'停滞 {config.get("restart_patience", 150)} 次；每批 {config.get("restart_candidates", 5)} 张；'
        f'最多重试 {config.get("restart_batches", 1)} 批',
        f'- 采样点数：{len(frequencies)}',
        f'- 实算采样频率 / GHz：{", ".join(f"{f:g}" for f in frequencies)}',
        '', '以上是本轮设置，不是已达到的性能；稀疏采样达标仍需密扫和独立验证。',
        '来源：manifest.json 中的 config.target、frequencies_ghz 和搜索配置。', '',
    ]
    if adaptive:
        inactive = ('- 单项优化', '- 低侧零点', '- S11 专项', '- 每个浮置岛', '- 遗传选择', '- MAP-Elites', '- 停滞回退')
        text = [line for line in text if not line.startswith(inactive)]
    if target.span[0] == 0:
        text += ['0 GHz仅为设计边界；本模型不计算直流。低于首个实际频点的性能未验证。', '']
    corner = (manifest.get('model_settings') or {}).get('kind')=='four_corner_41x40_v1'
    if adaptive and corner:
        text += ['## 四角分频', '', '四角与像素共同变异。' if config.get('tune_lc') else '固定四角，仅调整像素。', '']
        if 'lc_elements' in (summary.get('best') or {}):
            from geometry.corner_bank import describe
            text += ['最佳版 '+describe(summary['best']['lc_elements']), '']
    elif corner and 'corner_windows' in manifest:
        text += ['## 四角分频搜索', '',
                 '左上 3.9–4.1 GHz，右上 5–6 GHz，左下 11–12 GHz，右下 16–17 GHz。四角共同参与整图求解。',
                 '四角与主体联合调整。' if config.get('tune_lc') else '本轮固定四角，只调整主体。',
                 '保护开启时，4 GHz S21 ≤ −20 dB。通带最差 S11、最低 S21 和 12、12.5 GHz S21 各守住起点或目标线。每个窗口额外计入最高和平均平方超标量的均值，权重 0.25。谐振器改动还要守住对应窗口当前最高 S21 或 −20 dB。'
                 if config.get('lc_pass_priority') else '未启用四窗口附加评分与保护。','']
        best = (summary or {}).get('best',{})
        if 'lc_elements' in best:
            from geometry.corner_bank import describe
            text += ['最佳版 '+describe(best['lc_elements']),'']
        for k,v in best.get('corner_windows',{}).items():
            text += [f"- {manifest['corner_windows'][k][0]}窗口 S21 最高 {v['peak_db']:.2f} dB（{v['peak_ghz']:g} GHz），最低 {v['minimum_db']:.2f} dB（{v['minimum_ghz']:g} GHz）。"]
    elif corner:
        text += ['## 四角联合搜索', '',
                 '上方调齿，下方独立切换绕线、接入点、信号齿长度和去齿数。' if config.get('tune_lc') else '本轮固定四角，只调整主体。',
                 '通带最差 S11、S21 及 12、12.5 GHz S21 不劣于起点或对应指标线，4 GHz S21 ≤ −20 dB。两个高频窗口的最差超标量平方各加权 0.25。'
                 if config.get('lc_pass_priority') else '未启用四角联合保护。', '']
        if summary and 'lc_elements' in summary.get('best', {}):
            from geometry.corner_bank import describe
            text += ['最佳版 '+describe(summary['best']['lc_elements']), '']
    elif config.get('tune_lc'):
        text += ['## 谐振器联合优化', '',
                 '左右各有 13 根可切换的信号叉指和 4 段 36/18 μm 可切换的螺旋竖线。谐振器和主体像素均可调整。'
                 '下方物理设置描述起点。最佳版以 best.npz 中的 lc_mm 和导出的 M1_rectangles_mm.csv 为准。', '']
        if summary and 'lc_elements' in summary.get('best', {}):
            text += [f"最佳版移除或收窄的矩形编号（从 0 开始）为 {summary['best']['lc_elements']}。", '']
    if manifest.get('model_settings'):
        text += ['## BV物理设置', '',
                 ('四个谐振 BV 经叉指隔直，另两个 BV 与主体相接。下列设置对应起点。' if corner else
                  '两条固定 LC 支路经串联电容隔直，支路入口和原两个 BV 接入端口信号网络。背面地不计为 M1 直通路径。'
                  if manifest['model_settings'].get('lc_mm') else
                  '本轮BV数量、位置及精确M1接触区固定，各BV须通过M1接入端口信号网络。P1–P2按本轮所选直通设置检查；背面地不计为M1直通路径。'),
                 '接地分量不按浮置岛处罚。该模型为准静态工程原型，尚未通过ADS或完整三维BV验证。',
                 '```json',json.dumps(manifest['model_settings'],ensure_ascii=False,indent=2),'```','']
    labels = {
        'seed': '随机数种子', 'enhancement': '搜索算法', 'evaluation_budget': '整轮候选试算预算',
        'tabu_tenure': '禁忌期限（接受步）', 'escape_steps': '跳出接受步预算',
        'max_excursion': '相对历史最佳的最大允许变差', 'island_weight': '每个浮置岛罚分', 'allow_islands': '允许孤岛',
        'forbid_diagonal': '禁止对角接触',
        'temperature': '退火初温', 'cooling': '退火冷却比例', 'regional_groups': '全图分区与组翻转',
        'matching_focus': '旧S11专项保护', 'pass_s21_guard_db': '旧专项通带S21保护余量（dB）',
        'stop_s21_guard_db': '旧专项阻带S21保护余量（dB）', 'genetic_on_stall': '停滞后遗传接力',
        'genetic_patience': '初始遗传停滞试算数', 'genetic_trials': '每批遗传试算预算',
        'genetic_population': '遗传种群上限', 'lowband_first': '旧低频优先（新任务已移除）',
        'tune_lc': '联合调整四角与主体' if corner else '联合调整左右叉指与螺旋线宽',
        'lc_pass_priority': '四角通带与阻带保护' if corner else '双支路保护 4 GHz 并优先恢复通带', 'scoring_mode': '评分模式', 'dc_path_policy': '直通选项', 'hybrid_refinement': '遗传与精修交替',
        'bounded_exploration': '低侧零点有限退让探索',
        'explore_pass_s21_db': '通带S21最多下降（dB）',
        'explore_pass_s11_db': '通带S11最多升高（dB）',
        'explore_upper_stop_db': '高侧S21最多升高（dB）',
        'protect_other_metrics': '单项模式保护其他指标（不差于起点）',
        'refinement_trials': '每批精修候选数', 'genetic_external_seeds': '允许其他起点作父代',
        'restart_enabled': '停滞后回退', 'restart_patience': '回退前停滞试算数',
        'restart_candidates': '每批回退候选数', 'restart_batches': '回退最大重试批数',
        'genetic_selection': '接力遗传选择', 'map_bins': 'MAP-Elites每轴分箱数',
        'dbs_dual_growth': '双端生长', 'dbs_tree_growth': '双端树状生长',
        'dbs_structural': '支路与耦合区粗搜（原有手动策略忽略）',
        'dbs_template': 'DBS 预设起点', 'dbs_random_start': 'DBS 随机起点', 'dbs_symmetry': 'DBS 初始翻转方式',
        'dbs_symmetry_policy': 'DBS 对称策略',
        'dbs_workers': 'DBS 频点线程数',
        'dbs_strategy': '搜索策略', 'dbs_auto_seed': '自动种子', 'dbs_unlimited': '不限重启',
        'dbs_time_limit': '搜索时限（秒，0 不限）',
        'dbs_active': '主动探索',
        'dbs_interval': '主动探索间隔（精修接受步）',
        'dbs_strict_start': '严格使用指定或模板起点',
        'dbs_spatial': '多尺度空间探索',
        'dbs_s22': '通带 S22 与 S11 共用上限',
        'dbs_loss_pct': '重启最大退让百分比（-1 不限）',
        'dbs_starts': '多尺度起点数（含原始起点）',
        'dbs_pairs': '每轮双像素候选上限',
        'dbs_refine_points': '补频点数上限',
        'dbs_restart_patience': 'DBS 连续无改善重启上限',
        'dbs_restart_candidates': 'DBS 每次重启扰动候选数',
        'paper_workers': '论文式GA普通像素候选进程数（1 为频点线程模式）',
        'paper_population': '论文式GA种群规模', 'paper_generations': '论文式GA计划繁殖代数',
        'paper_tournament': '论文式GA锦标赛规模（其中选最好两个）', 'paper_elites': '论文式GA每代精英数',
        'paper_mutation_start': '论文式GA初始逐像素翻转概率', 'paper_mutation_end': '论文式GA最终逐像素翻转概率',
        'paper_initial_density': '论文式GA初始金属概率下限或固定值',
        'paper_density_max': '论文式GA初始金属概率上限（空表示固定）',
        'paper_inherit': '论文式GA继承上轮种群',
        'paper_random_start': '论文式GA全随机起点',
    }
    def display(key, value):
        if isinstance(value, bool):
            return '开启' if value else '关闭'
        if key == 'dbs_template':
            from optimization.pngf_dbs_search import TEMPLATES
            return TEMPLATES.get(value, '未启用')
        if key == 'dbs_symmetry_policy':
            from optimization.pngf_dbs_search import SYMMETRY_POLICIES
            return SYMMETRY_POLICIES[value]
        if key == 'dbs_symmetry':
            from optimization.pngf_dbs_search import SYMMETRIES
            return SYMMETRIES[value]
        if key == 'evaluation_budget' and value is None and config.get('enhancement') in DBS_METHODS:
            return '不限（按收敛停止）'
        if key == 'evaluation_budget' and value is None and config.get('enhancement') == 'paper_ga':
            return '不限（按计划代数结束）'
        if key == 'enhancement':
            return ALGORITHMS.get(value, value)
        if key == 'scoring_mode':
            return SCORING_MODES.get(value, value)
        if key == 'dc_path_policy':
            return PATH_POLICIES.get(value, value)
        return str(value)

    if adaptive:
        labels.update(protect_other_metrics='保护起点通带与带通高侧', reference_high_db='原版高侧保护（dB）',
                      lc_pass_priority='保护 4 GHz ≤ −20 dB')
    text += ['## 启动时的搜索设置', '', '未启用阶段的参数仅作记录，不代表该阶段实际执行。', '',
             '| 参数 | 本轮设置 |', '|---|---|']
    text += [f'| {labels.get(key, key)} | {display(key, value)} |'
             for key, value in config.items() if key != 'target']
    if manifest.get('population_source'):
        source = manifest['population_source']
        counts = source.get('accepted', {})
        origin = '起点及已接受历史' if source.get('kind') == 'accepted_history' else '原种群'
        text += ['', '## 继承上轮种群', '', f"来源文件 {source['path']}", '',
                 f"{origin} {source['size']} 张。按原排名挑选，在本轮重新仿真评分。"]
        if source.get('supplement'):
            text.append(f"优先使用本轮历史，去重后从来源种群补充。来源文件 {source['supplement']}")
        if counts:
            text.append(f"首代实际入选优秀图 {counts.get('inherited_best', 0)} 张、"
                        f"差异图 {counts.get('inherited_diverse', 0)} 张、"
                        f"局部变异 {counts.get('inherited_local', 0)} 张、"
                        f"全随机 {counts.get('independent_initialization', 0)} 张。")
    text += ['', '## 运行中调整与结束状态', '',
             '- 自适应多目标不使用停滞接力。' if adaptive else f'- 遗传停滞阈值最终生效值：{effective_patience if effective_patience is not None else "未记录"}',
             f'- 当前状态：{status_label}（{status}）',
             f'- 停止原因：{reason_label}（{reason}）',
             f'- 候选试算数：{summary.get("evaluations", "尚未结束")}',
             f'- 接受步数：{summary.get("accepted_moves", "尚未结束")}',
             f'- 历史最佳更新数：{summary.get("best_updates", "尚未结束")}',
             f'- 运行时间（秒）：{summary.get("elapsed_seconds", "尚未结束")}',
             f'- 实际遗传试算数：{summary.get("genetic_evaluations", "尚未执行或未记录")}',
             f'- 实际精修试算数：{summary.get("refinement_evaluations", "尚未执行或未记录")}',
             f'- 实际遗传选择：{summary.get("genetic_selection", "尚未执行或未记录")}',
             f'- 实际回退次数：{summary.get("restart_count", "尚未结束")}',
             f'- 最佳检查点：{summary.get("best_checkpoint", "尚未结束")}', '']
    if config.get('enhancement') == 'adaptive':
        learning = summary.get('learning')
        if learning:
            text += ['## 在线诊断', '',
                     f"- 结束阶段 {learning['phase']}，当前重点 {learning['issue']}，"
                     f"{learning['db']:.3f} dB @ {learning['ghz']:g} GHz。",
                     f"- 实算新增频点（GHz） {learning['added'] or '无'}。",
                     f"- 自动保护上限（dB，loss 为正插损） {learning['protection']}。",
                     '- 专项版、变异统计和补频复查见中间过程目录。热图只反映本轮历史关联。', '']
        if manifest.get('cooperation'):
            from optimization.cooperative import LABELS
            plan = manifest['cooperation']
            text += ['## 带通多种群协同', '',
                     '- 低侧分区（GHz）  '+' / '.join(map(bands,plan['lower_ghz'])),
                     f"- 每 {plan['migration_period']} 次有效试算交换优秀个体。各专项种群容量 {plan['specialist_size']}，综合种群容量 {config['genetic_population']}。"]
            coop = (learning or {}).get('cooperation')
            if coop:
                text += ['- 各种群试算数  '+'，'.join(f'{LABELS[k]} {v}' for k,v in coop['counts'].items()),
                         f"- 已交换 {coop['exchanges']} 次。面积和带宽按相邻实算点之间的分段线性曲线估计。", '',
                         '| 阻带 | 最差 S21 / dB | 频率 / GHz | 超标面积 / dB·GHz | 超标带宽 / GHz |',
                         '|---|---:|---:|---:|---:|']
                for key,b in coop['profile']['bands'].items():
                    name = LABELS.get(key,key)
                    peak = '— | —' if b['worst_db'] is None else f"{b['worst_db']:.3f} | {b['worst_ghz']:g}"
                    text.append(f"| {name} | {peak} | {b['area_db_ghz']:.3f} | {b['width_ghz']:.3f} |")
            text.append('')
        status = {0: '已达标', 1: '保护满足，设计未达标', 2: '修复中，保护未满足'}
        text += ['## 自适应多目标', '',
                 f'- 最佳状态 {status.get((summary.get("best") or {}).get("stage"), "待评估")}',
                 f'- 保护上限（dB，loss 为正插损） {summary.get("guard_limits")}',
                 '- 稳态 NSGA-II、结构变异、交叉与精修。种群可保留非最佳候选。',
                 '- 保存前沿与已接受步骤，不能恢复随机数和求解器状态。', '']
    if multiscale:
        structural = config.get('dbs_structural') and config.get('dbs_strategy', 'legacy') != 'legacy'
        coarse = '支路与耦合区粗搜' if structural else '分块粗搜'
        text += ['', '## 自适应多尺度 DBS', '',
                 f'按起点设置进入{coarse}，按所选对称策略精修和联合翻转。'
                 '补频后以新频点集合重新排名。连续扰动重启无改善或达到安全上限时停止。',
                 '准静态 PEEC 筛选，未经 ADS 全波校准。']
        if config.get('dbs_tree_growth') and manifest.get('random_first', {}).get('mode') == 'dual':
            text.append('- 当前网格或馈点不支持树状生长，首张版图已回退到双端随机生长。')
        if config.get('dbs_s22'):
            text.append('- 通带 S22 按 S11 上限参与评分、达标判断与补频。')
        details = summary.get('multiscale')
        if details and details.get('score_version'):
            text.append(f"- 评分版本 {details['score_version']}，按频带积分并保留最差点。达标以真实 S 参数判定。")
        if details and 'active' in details:
            active = details['active']
            counts = active['trials']
            text += [f"- 主动探索 {len(active['cycles'])} 轮，刷新最佳 {sum(c['improved'] for c in active['cycles'])} 轮，"
                     f"保留 {len(active['archive'])} 个差异版图。",
                     f"- 调度试算次数：精修 {counts.get('fine', 0)}，分块 {counts.get('blocks', 0)}，"
                     f"路径 {counts.get('paths', 0)}，重建 {counts.get('rebuild', 0)}，双格 {counts.get('pairs', 0)}。"]
        if details and details.get('strategy'):
            text.append(f"- 引导阶段变更 {details.get('phases', [])}。固定排名用于保存最佳版图。")
            for scan in details.get('dense_checks', []):
                worst = scan['worst']
                if worst:
                    state = '完整' if scan['complete'] else '未完成'
                    text.append(f"- 第 {scan['evaluation']} 次试算的独立检查（{state}）"
                                f"共 {scan['points']} 点，最大超标余量 {worst[0]:.3f} dB，"
                                f"频率 {worst[1]:g} GHz。正值表示超标。")
        if details and details.get('macro_cycles'):
            cycles = details['macro_cycles']
            branches = [b for cycle in cycles for b in cycle['branches']]
            text.append(f"- 宏观调谐 {len(cycles)} 轮，{len(branches)} 条分支，"
                        f"实算 {sum(b['trials'] for b in branches)} 次，"
                        f"其中拆旧建新 {sum(b['removed'] > 0 for b in branches)} 条。")
        if details and details.get('coarse_reentries'):
            text.append(f"- 恢复{coarse} {len(details['coarse_reentries'])} 次。")
        if details and 'port_trials' in details:
            ports = details['port_trials']
            text.append(f"- 空间候选实算 P1 {ports.get('P1', 0)} 次，P2 {ports.get('P2', 0)} 次，"
                        f"双端联合 {ports.get('both', 0)} 次，"
                        f"共用导体 {ports.get('shared', 0)} 次。全部翻转试算覆盖 {details['visited_cells']} 格。"
                        f"重启退让超限 {details.get('loss_rejections', 0)} 次。")
        if details:
            added = '、'.join(f'{f:g}' for f in details['added_ghz'])
            pair_label = '对称双组' if config.get('dbs_symmetry_policy') == 'force' else '双像素'
            text += [f"- 实际起点 {details['starts']} 个，{pair_label} {details['pair_trials']} 次，重启 {summary.get('dbs_restarts', 0)} 次。",
                     '- 补频 ' + (added + ' GHz' if added else '未新增频点'),
                     '- 各阶段试算次数 ' + '、'.join(f'{name} {n}' for name, n in details['stages'].items())]
    elif config.get('enhancement') in DBS_METHODS:
        text += ['', '## PNGF · DBS', '',
                 '每轮无放回随机扫描。合法、通过保护且排名严格改善才提交，接受后重新打乱。最后阶段完整一轮无改善即收敛。',
                 '镜像组整体翻转，遇锁定区跳过整组。固定谐振支路，仅调整像素。准静态 PEEC 筛选，未经 ADS 全波校准。',
                 f"- 最后扫描轮次 {summary.get('dbs_sweep', 0)}，进度 {summary.get('dbs_scanned', 0)}/{summary.get('dbs_groups', 0)} 组",
                 f"- 保护淘汰 {summary.get('dbs_guard_rejections', 0)} 次，收敛状态 {'已收敛' if summary.get('dbs_converged') else '未确认收敛'}"]
        from optimization.pngf_dbs_search import releases_symmetry
        policy = config.get('dbs_symmetry_policy', 'auto')
        if config.get('dbs_symmetry') == 'none':
            text.append('- 从第一步开始不绑定镜像像素。')
        elif policy == 'force':
            text.append('- 全程保持上下对称，包括联合翻转和扰动重启。')
        elif config.get('dbs_symmetry') == 'ud' and releases_symmetry(config.get('enhancement'), policy):
            text.append('- 上下对称扫描无改善后自动解除对称，沿用最优版、保护底线和剩余试算预算。')
            release = summary.get('dbs_release')
            if release:
                text.append(f"- 第 {release['sweep']} 轮对称收敛，累计试算 {release['evaluations']} 次，"
                            f"接受 {release['accepted_moves']} 步。随后单像素试算 "
                            f"{summary['evaluations']-release['evaluations']} 次，"
                            f"接受 {summary['accepted_moves']-release['accepted_moves']} 步。")
            elif 'dbs_release' in summary:
                text.append('- 未进入单像素阶段。')
        if config.get('enhancement') == 'dbs_restart':
            text.append(f"- 局部收敛后从历史最优版随机多像素扰动跳出（连续无改善上限 {config.get('dbs_restart_patience', 5)} 轮，"
                        f"每次择优 {config.get('dbs_restart_candidates', 4)} 张候选）；"
                        f"实际触发重启 {summary.get('dbs_restarts', 0)} 次，"
                        f"扰动试算 {summary.get('restart_evaluations', 0)} 次，"
                        f"结束时连续未刷新最佳 {summary.get('dbs_stale_restarts', 0)} 轮。")
    if config.get('enhancement') == 'paper_ga':
        text += [f'- 论文式GA已完整完成代数：{summary.get("paper_completed_generations", "尚未结束")} / {config.get("paper_generations")}',
                 f'- 初始种群实际填充数：{summary.get("paper_initial_population_size", "尚未结束")}',
                 f'- 重复版图缓存命中：{summary.get("paper_cache_hits", "尚未结束")}',
                 '- 初始种群为第 0 代，按计划代数降低变异率，不使用贪心、精修、回退或停滞接力。',
                 ('- 试算次数不限。完成计划代数后结束，手动停止或无法补足合法种群时提前退出。'
                  if config.get('evaluation_budget') is None else '- 历史运行同时受试算预算限制。'),
                 '- 种群快照和代际日志用于回看，不包含完整随机数/求解器恢复状态，不支持原进度无缝恢复。', '']
    for change in changes:
        text.append(f'- 第{change["evaluation"]}次试算：遗传停滞阈值由{change["previous"]}改为{change["value"]}。')
    if not changes:
        text.append('- 未记录运行中参数修改。')
    text += ['', '## 几何、模型与完整配置', '',
             f'曲线来源：{manifest.get("source", "未记录")}；模型指纹：{manifest.get("model_identity", "尚未载入或未记录")}。',
             'PNGF快速筛选结果不等于ADS验证结果。', '',
             '以下为本轮实际保存的全部启动配置与几何，未用当前默认值覆盖历史设置。', '',
             '```json', json.dumps(dict(config=config, geometry=manifest.get('geometry')),
                                   ensure_ascii=False, indent=2), '```', '']
    record = dict(target=asdict(target), frequencies_ghz=frequencies,
                  forbid_diagonal=config.get('forbid_diagonal', False),
                  scoring_mode=mode, island_policy=manifest.get('island_policy', 'not_recorded'),
                  protect_other_metrics=config.get('protect_other_metrics', False) if adaptive else protection, guard_limits=summary.get('guard_limits'),
                  bounded_exploration=bounded,
                  exploration_allowances_db={key: config.get(key, default) for key, default in (
                      ('explore_pass_s21_db', .3), ('explore_pass_s11_db', 2.), ('explore_upper_stop_db', 1.))},
                  dc_path_policy=policy,
                  transition_bands_ghz=target.transitions,
                  lowband_first=config.get('lowband_first', False),
                  matching_focus=config.get('matching_focus', False),
                  island_weight=config.get('island_weight', .1),
                  restart_enabled=config.get('restart_enabled', False),
                  restart_patience=config.get('restart_patience', 150),
                  restart_candidates=config.get('restart_candidates', 5),
                  restart_batches=config.get('restart_batches', 1), genetic_selection=selection,
                  genetic_patience=config.get('genetic_patience', 250),
                  search_config=config, geometry=manifest.get('geometry'),
                  model_identity=manifest.get('model_identity'),
                  effective_genetic_patience=effective_patience, runtime_parameter_changes=changes,
                  completion={key: summary[key] for key in ('completion_status', 'stop_reason', 'evaluations',
                      'accepted_moves', 'best_updates', 'elapsed_seconds') if key in summary},
                  dbs={key: value for key, value in summary.items() if key.startswith('dbs_')},
                  paper_ga={key: value for key, value in summary.items() if key.startswith('paper_')},
                  model_settings=manifest.get('model_settings'),
                  source='manifest.json', inferred_default='target' not in config)
    if multiscale and 'multiscale' in summary:
        record['multiscale'] = summary['multiscale']
    if manifest.get('cooperation'):
        record['cooperation'] = manifest['cooperation']
        record['cooperation_result'] = (summary.get('learning') or {}).get('cooperation')
    if manifest.get('corner_windows'):
        record['corner_windows'] = manifest['corner_windows']
    (run/'optimization_target.json').write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
    (run/'优化目标.md').write_text('\n'.join(text), encoding='utf-8')
    (run/'目标与参数说明.md').write_text('\n'.join(text), encoding='utf-8')


def algorithm_folder(config):
    name = ALGORITHMS[config.enhancement]
    if config.enhancement == MULTISCALE and config.dbs_active:
        name += '_主动探索'
    if config.genetic_on_stall and config.enhancement not in ('genetic', 'nsga2', 'map_elites', 'paper_ga'):
        name += ('_MAPElites接力' if config.genetic_selection == 'map_elites' else
                 '_NSGAII接力' if config.genetic_selection == 'nsga2' else '_遗传接力')
    if config.scoring_mode != 'all':
        name += '_低侧零点探索' if config.scoring_mode == 'lower_stop_s21' else '_仅' + ('阻带' if config.scoring_mode.startswith('stop_') else '通带') + ('S11' if config.scoring_mode.endswith('s11') else 'S21')
    if config.lowband_first:  # Historical directory labels only; new SearchConfig disables this.
        name += '_低频优先'
    return name


def snapshot_path(run, step, version=2):
    if version == 1:
        return run/f'accepted_{step:05d}.npz'
    return run/(INITIAL if step == 0 else PROCESS)/f'accepted_{step:05d}.npz'


def export_images(run, snapshot, target):
    """A separate process keeps matplotlib away from the Qt worker's threads."""
    completed = subprocess.run([sys.executable, '-B', '-m', 'desktop.result_files',
                                '--run', str(run), '--snapshot', str(snapshot), '--target', str(target)],
                               cwd=ROOT, capture_output=True, text=True, encoding='utf-8', errors='replace')
    if completed.returncode:
        raise RuntimeError(f'结果图片导出失败：{completed.stderr}')


def render(run, snapshot, target):
    from desktop.run_storage import resolve_path
    run, snapshot, target = map(resolve_path, (run, snapshot, target))
    from simulation.mom_comparison import drawing_rectangles, write_sweep
    from simulation.plot_mom_comparison import plot_layout
    from desktop.sparameter_report import export_report
    manifest = json.loads((run/'manifest.json').read_text(encoding='utf-8'))
    g = manifest['geometry']
    with np.load(snapshot, allow_pickle=False) as data:
        mask, ghz, s = (data[key] for key in ('mask', 'frequencies_ghz', 'scattering'))
    export(g, mask.astype(int).tolist(), target)
    rectangles = drawing_rectangles(g,mask.astype(int))
    overlays, markers = (), ()
    model = manifest.get('model_settings')
    if model and model.get('lc_mm'):
        from desktop.model_selection import metadata
        model = metadata(snapshot).get('model_settings', model)
    if model is not None:
        from simulation.positioned_bv_model import entries
        physical=entries(model)
        contacts = physical[2:4] if model.get('lc_mm') else physical
        rectangles.extend(('bv_contact',*spec.contact_mm(centre)) for spec,centre in contacts)
        rectangles.extend(('lc', *rect) for rect in model.get('lc_mm', ()))
        overlays=tuple(spec.outline_mm(centre) for spec,centre in physical)
        markers=tuple(dict(x_mm=c[0],y_mm=c[1],label=f'BV{i} / finite R,L') for i,(_,c) in enumerate(physical,1))
        data=json.loads((target/'grid.json').read_text(encoding='utf-8'))
        data.update(requires_model_features=model['features'],model_settings=model)
        (target/'grid.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
        import csv
        if model.get('lc_mm'):
            with (target/'M1_rectangles_mm.csv').open('w', encoding='utf-8', newline='') as stream:
                writer=csv.writer(stream)
                writer.writerow(['part','xmin_mm','xmax_mm','ymin_mm','ymax_mm'])
                writer.writerows(rectangles)
        with (target/'bv_contacts.csv').open('w',encoding='utf-8',newline='') as stream:
            writer=csv.writer(stream);writer.writerow(['id','x_mm','y_mm','x_min_mm','x_max_mm','y_min_mm','y_max_mm'])
            for i,(spec,c) in enumerate(physical,1): writer.writerow([i,*c,*spec.contact_mm(c)])
        with (target/'bv_outlines.csv').open('w',encoding='utf-8',newline='') as stream:
            writer=csv.writer(stream);writer.writerow(['id','vertex','x_mm','y_mm'])
            for i,(spec,c) in enumerate(physical,1):
                for j,point in enumerate(spec.outline_mm(c)): writer.writerow([i,j,*point])
    if model and 'four_corner_lc' in model.get('features',()):
        import matplotlib
        from geometry.corner_bank import COILS
        from simulation.four_corner_trial import draw_layout, compare
        turns = [group[model['lc_elements'][4*i]][0] for i,group in enumerate(COILS)]
        with matplotlib.rc_context({'font.family':'Microsoft YaHei','axes.unicode_minus':False}):
            windows = manifest.get('corner_windows')
            draw_layout(target,rectangles,model,turns,windows)
            if target.name==BEST and snapshot_path(run,0).is_file():
                with np.load(snapshot_path(run,0)) as origin:
                    old = dict(zip(origin['frequencies_ghz'],origin['scattering']))
                compare(target,ghz.tolist(),s,old,('分频起点' if windows else '四角起点','联合最佳'),windows)
    else:
        plot_layout(g,mask,rectangles,'Saved optimization layout',None,target,
                    point_markers=markers,polygon_overlays=overlays)
    export_report(target, ghz, s, manifest.get('config', {}).get('target'),
                  manifest.get('source', 'Snapshot source not recorded'),
                  f'{manifest.get("run_id", run.name)} / {snapshot.stem}', g['feed']['reference_impedance_ohm'])
    write_sweep(target, ghz, s, g['feed']['reference_impedance_ohm'], 'response',
                g['feed'].get('port_location', 'pad_outer_edge'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'snapshot', 'target'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    render(args.run, args.snapshot, args.target)
