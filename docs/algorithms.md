# 优化算法入口与复用指南

[项目首页](../README.md) · [代码清单](code_index.md) · [多尺度实施记录](superpowers/plans/2026-12-26-multiscale-dbs.md)

## 选择算法

在主窗口选择算法，或从工程根目录预选入口。以下命令停在待开始状态。给 DBS 指定 `--algorithm` 且省略 `--initial-grid` 时，命令行入口默认全随机，窗口内仍可切换起点。

```powershell
$py = '.\tools\python313\tools\python.exe'
& $py -B -m desktop.app --algorithm dbs_multiscale
& $py -B -m desktop.app --help
```

| 任务 | 窗口选项 / 参数值 | 搜索模块与适用场景 |
|---|---|---|
| 单轮局部搜索 | 论文 PNGF · DBS / `dbs` | [search_dbs](../optimization/pngf_dbs_search.py)，按对称策略在镜像组或单格邻域中扫描 |
| 对称主体后精修 | 先对称后单像素 / `dbs_two_stage` | 复用上述扫描，自动判断时先镜像再解除，完全自由时直接单格 |
| 从局部最优重启 | 重启扰动跳出 / `dbs_restart` | 两阶段后从历史最佳出发，轮换成簇翻转、区域重画和局部平移 |
| 生成主体并调整间隙 | 自适应多尺度 DBS / `dbs_multiscale` | [阶段策略](../optimization/multiscale.py) 和 [翻转生成](../optimization/multiscale_moves.py)，仅普通像素综合评分 |
| 基本局部搜索 | 仅贪心 / `none`，贪心后禁忌 / `tabu`，贪心后退火 / `anneal` | [mom_search.search](../optimization/mom_search.py) 负责候选、回退与可选停滞处理 |
| 种群探索与精修 | 直接遗传 / `genetic` | [Population](../optimization/genetic.py)，单一排名选优 |
| 多指标折中 | NSGA-II / `nsga2` | [NSGAPopulation](../optimization/nsga2.py)，非支配分层与拥挤度 |
| 多种结构 | MAP-Elites / `map_elites` | [MapElites](../optimization/map_elites.py)，按金属比例和纵向跨度分箱 |
| 论文式代际遗传 | 预设或自定义 / `paper_ga` | [search_generations](../optimization/paper_ga.py)，按代运行，支持种群继承。窗口预设与自定义共用引擎 |
| 自动多目标 | 自动优化 / `adaptive` | [search_adaptive](../optimization/adaptive.py)，稳态种群、专项解与补频，带通由 [cooperative](../optimization/cooperative.py) 协同 |

`adaptive` 和 `dbs_multiscale` 是独立入口。多尺度没有父代、交叉、种群迭代或 GA 精修。四种 DBS 都可以从指定图、随机、空白或极简起步，固定结构另受模型限制。全随机首图只复用随机抽样和拓扑验证。通用代数示例 [pngf_dbs.py](../optimization/pngf_dbs.py) 不参与桌面搜索。

## DBS 对称策略

在手动窗口选择任一 DBS，起点旁的「对称策略」决定如何生成全随机版图，以及扫描时是否同时翻转上下镜像位置。指定版图保持原样。

| 策略 | 兼容的结构和起点 | 结构或起点不兼容 |
|---|---|---|
| 完全自由（默认） | 全随机按格抽样，从第一步独立搜索 | 同左 |
| 自动判断 | 原始 DBS 保持镜像，其余三种在镜像精修整轮无改善后解除 | 自由搜索 |
| 先对称后自由 | 四种算法均在镜像精修整轮无改善后解除，沿用最优版和剩余预算 | 自由搜索 |
| 强制对称 | 全程镜像，联合翻转按两组镜像像素执行，重启也保持对称 | 拒绝启动，保留原图 |

兼容要求奇数行、区域与馈电关于 y=0 居中、固定结构可确认上下对称，且指定起点上下对称。启用镜像时全随机按镜像组抽样。种子与设置相同可复现，换种子可换起点。拓扑约束和锁定格仍生效。预算耗尽可能早于解除镜像。完全自由下原始和两阶段 DBS 的扫描方式相同。

## 直通、孤岛与对角接触

「禁止对角接触」对应 `SearchConfig.forbid_diagonal`，默认关闭，旧记录沿用关闭。勾选后，任意 2×2 窗口都不能仅有两个对角格为金属，即使两块金属在别处已连通。生成随机图案时，必须直通的任务通过补金属消除冲突，其余任务通过减金属消除冲突，随后复核拓扑。导入图和局部扫描候选不自动修补。

```text
禁止        禁止        允许        允许
■ □         □ ■         ■ □         ■ ■
□ ■         ■ □         ■ ■         ■ ■
```

主窗口「允许孤岛」对手动和自动搜索生效，默认勾选，保留原算法的浮置岛评分。取消后，任一未接到端口或 BV 的金属分量都违反硬约束，单格也计入。仅角点接触不算连通。禁止孤岛与禁止直通可以同时使用，例如左右各接一个端口的留缝版图。

导入图不会被改写。随机起点可清除浮置分量，金属填充率可能低于抽样概率。原始设置见 `manifest.json` 的 `config.allow_islands`，禁用时 `island_policy` 为 `forbid_floating`。

## 自适应多尺度 DBS

### 运行顺序

1. 将用户选择的首图纳入比较。按种子交替生成独立随机图和首图局部变体，仅改允许编辑的完整翻转组。对合法且不重复的候选逐张求解，选择排名最高的一张继续搜索。尝试次数有限，实际起点可能少于设定。此处只做初筛，每张图不单独收敛。
2. 在同一张细网格 PNGF 上依次翻转 4×4、2×2 区块。边界和锁定区可缩小区块，一两格的碎块留给后续精修。上下对称时同步翻转镜像区域，中心行只计一次。
3. 按上述策略决定是否镜像精修和解除镜像。强制模式始终以完整镜像组为单位。单格整轮无改善后，从相邻金属交换、其他近邻组合和远距抽样中筛选双像素候选。联合翻转严格改善即返回单格精修，避免穷举全部像素对。
4. 第一次双像素阶段停滞时，在同一通带或阻带内探测相邻频点的中点。按离指标线的最差有符号偏差排序，优先加入超标或最靠近限值的点。禁止跨过渡带取点。重算当前最佳，更新检查点，清空旧灵敏度，按新频点继续精修。只做一轮补频，不保证连续频带达标。
5. 仍停滞时从当前采样下的最佳图出发扰动。每次有效试算按总分变化幅度及接近改善程度积累像素权重，普通搜索接受新图后旧权重乘 0.9。优先预留约四分之一名额给高权重格，四分之一给边缘格，其余通过成簇和随机翻转填充。连续无改善时规模依次为 4–8、12–20、24–40 格，受可编辑格数限制。择优跳转可以暂时变差，随后继续单格和双格精修，历史最佳单独保存。

### 参数和停止条件

| 参数 | 默认 | 范围与含义 |
|---|---:|---|
| `dbs_starts` | 4 | 1–32，含首图。继承已有优良版图且希望只从它出发时设 1 |
| `dbs_pairs` | 2000 | 1–10000，每次进入联合搜索的候选上限，拓扑淘汰后实算更少 |
| `dbs_refine_points` | 4 | 0–16，最多加入的频点数。0 关闭，便于固定频点对比 |
| `dbs_restart_patience` | 5 | 1–100，连续未刷新最佳的重启轮次上限 |
| `dbs_restart_candidates` | 4 | 1–32，每次重启尝试评估的候选数 |
| `dbs_workers` | 1 | 1–64，并行计算频点，起点仍顺序筛选 |
| `evaluation_budget` | 不限 | 窗口 0 表示不限。命令行省略 `--budget` 表示不限 |

初始图求解不占试算上限。每次额外起点评估、合法翻转、扰动候选和单频探测各占一次。拓扑淘汰、状态恢复和扩展求解器不另计。探测数量通常超过加入频点数。预算不足时可能尚未进入双像素或重启阶段。检查 `stop_reason`，区分 `evaluation_budget`、`user_stop`、`restart_no_admissible` 和 `converged`。收敛仅说明当前搜索的停止条件成立。

### 评分与结果解释

[objective.score](../optimization/objective.py) 按实际采样判断三项硬指标。多尺度在未达标时将原电气超标均方按 60% 计入，加上各指标最差点超标平方的 40%。各独立阻带等权，通带取全部通带样点。浮岛惩罚另加一次。达标优先，达标后沿用原阻带余量评分。原始均方保留在 `violation_cost`，混合后的电气分见 `score`，含浮岛惩罚见 `total`。

查阅 `summary.json` 的 `multiscale` 可看实际起点数、阶段实算量、双像素次数、探测数和新增频点。补频只更新当时的最佳，历史快照保留当时的采样计划，早期所有淘汰图不会重新参赛。对比不同轮次时，统一模型指纹、起点、目标和最终复算网格，另报实际用时。不同频点或不同评分模式的总分不能直接排名。

## 开发入口

| 职责 | 唯一或主要入口 | 扩展时复用 |
|---|---|---|
| 控件与参数 | [MainWindow](../desktop/app.py)、[TargetEditor](../desktop/target_editor.py) | 复用 SearchConfig、DBS_METHODS 和 RESTART_METHODS，同步更新可用模型及报告 |
| 任务和落盘 | [SearchWorker](../desktop/worker.py) → [run_task](../desktop/session.py) | 共用 RunControl、事件计数、暂停停止、快照、补频回读 |
| 物理求解 | [Store](../simulation/mom_global_pngf.py) → [PixelNetwork](../optimization/mom_pixel_updates.py) | 先检查拓扑，再预览翻转。插入和移除并存时使用 MixedState |
| 统一分派 | [search_mom → search](../optimization/mom_search.py) | 固定结构另经 model.search。指定若干完整独立运行可用 multistart，跨采样计划须另行统一复算 |
| DBS 引擎 | [search_dbs → _scan](../optimization/pngf_dbs_search.py) | 共用首个改善即接受、预算、重启、检查点和线程池。新策略只提供候选、评分及阶段切换 |
| 结果与版图库 | [result_files](../desktop/result_files.py) → [run_storage](../desktop/run_storage.py) → [archive](../desktop/archive.py) | 中文算法名、目标报告、结果树和索引使用同一份配置 |

算法效果尚待同条件多种子对照。当前为本地准静态模型，未完成 ADS 全波校准。此次扩展仅复用工程已有实现，未引入外部算法源码或新增第三方依赖。
