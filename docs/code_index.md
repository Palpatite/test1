# 当前代码清单

[回到首页](../README.md) · [算法入口](algorithms.md) · [工程维护规则](../AGENTS.md)

按目录和文件名排列。新增、移动或删除项目源码时同步更新本表及首页的模块入口。运行时、生成的求解数据和历史脚本不计入源码。

## desktop · 桌面与结果管理

| 文件 | 作用 |
|---|---|
| [`desktop/app.py`](../desktop/app.py) | 「全波逆向」主窗口，跨算法最佳版图交接与起点冲突提示，多尺度 DBS 启动、阶段显示、停止原因与采样达标状态、孤岛与对角接触开关、顶部衬底与尺寸切换、自定义尺寸入口、BV 切换、DBS 空白和极简起点预览、自动翻转方式与阶段提示、安全上限与扫描进度，统一归档目录浏览与上轮最优起点加载、数字框自适应宽度、选图与预览、普通 PNGF 文件预检、在线诊断、种群与低侧分区展示和热图控制、论文式 GA 起点模式与补充种群选择、预设与按代显示、手动选算法与自动优化、结构约束、运行控制、总用时与平均每版用时、自适应指标表、版图和接受历史分栏回看。 |
| [`desktop/archive.py`](../desktop/archive.py) | 读取衬底材料，兼容新旧树形目录，删除前检查目录范围和存档状态，扫描存档和随机网格（含 100 μm 边缘 BV 库）、解析设计规格和起点、按本轮频点计划验证各步快照并计算分频段采样极值。 |
| [`desktop/batch.py`](../desktop/batch.py) | 同频点运行多个起点，保留并标注中断子运行，停止后不再启动其他种子，兼容排除旧discarded记录。 |
| [`desktop/bv_launcher.py`](../desktop/bv_launcher.py) | 独立41×40 BV带通准备、代数核查及桌面启动入口。 |
| [`desktop/fine_screen.py`](../desktop/fine_screen.py) | PNGF 候选初筛，细网格三点护栏及全通阻带复核；可独立试算 5–8 格支路变异。 |
| [`desktop/initial_target.py`](../desktop/initial_target.py) | 跳过随机起点的目标导入，解析历史结果目标和来源几何约束、显式字段/多记录一致性校验与采样边界补齐；不继承算法，不猜填历史目标。 |
| [`desktop/launcher.py`](../desktop/launcher.py) | 桌面无控制台启动包装，记录启动日志和异常回溯，失败时弹出原因与日志路径。 |
| [`desktop/library.py`](../desktop/library.py) | 显示同名目标的参数差异、按衬底和动态尺寸筛选、后台移到回收站并保留树的展开与邻近选中项、全随机新建、目标下的随机起点分支和优化结果时间树，最优版检索、来源回溯、指标与曲线参考来源联动、双版及 ADS 对比、最优版再利用、手动与自动优化入口。 |
| [`desktop/library_maintenance.py`](../desktop/library_maintenance.py) | 显式简化现有随机版图目录及配套文件名称、保留历史路径映射、集中去重纯设计目标并记录迁移。 |
| [`desktop/matching_trial.py`](../desktop/matching_trial.py) | 显式运行馈电及主通路范围内的 S11 优先试验或原评分对照。 |
| [`desktop/matching_validation.py`](../desktop/matching_validation.py) | 用统一的细网格和频点直接复算固定版图，生成 S 参数、曲线和指标摘要。 |
| [`desktop/migrate_targets.py`](../desktop/migrate_targets.py) | 将目标库转为仅设计目标并合并重复项，核对ZIP备份、修正历史预设路径引用。 |
| [`desktop/model_selection.py`](../desktop/model_selection.py) | 区分普通多尺度 DBS 与固定结构兼容方法、版图结构、模型构造、目录后缀和搜索限制，从 JSON、NPZ 或运行记录识别物理模型。 |
| [`desktop/plots.py`](../desktop/plots.py) | 绘制版图、区域热图和变化图，管理优化窗口与版图库共用的 S 参数频带、分段限值和采样点悬停，支持独立频率轴的多源曲线、图例与初始计算入口。 |
| [`desktop/prepare_experiment.py`](../desktop/prepare_experiment.py) | 为独立几何或多尺寸共享衬底根目录生成随机库/基线、可选并行建立专用PNGF，提供共用三频点校验，核对固定版图及单格预览并保存CSV/NPZ，不启动优化。 |
| [`desktop/presets.py`](../desktop/presets.py) | Qt无关设计目标文件，旧预设仅提取目标，按目标校验、命名、去重并避免覆盖。 |
| [`desktop/organize_tree.py`](../desktop/organize_tree.py) | 预览及迁移旧编号和已保存结果到所属衬底的统一目标、尺寸、时间目录，备份元数据并核对文件哈希和旧路径。 |
| [`desktop/custom_size.py`](../desktop/custom_size.py) | 自定义网格对话框、容量估算、直通与留缝基线、后台建表与校验后发布。 |
| [`desktop/profiles.py`](../desktop/profiles.py) | 生成并登记自定义尺寸，统一版图库和起点选择器的多衬底在用几何顺序，区分旧版 SiC 合并根目录与独立衬底根目录范围。 |
| [`desktop/random_start.py`](../desktop/random_start.py) | 版图库与优化窗口共用的起点衬底、自定义及预设尺寸选择及按尺寸查找已验证 BV 孔位。 |
| [`desktop/result_files.py`](../desktop/result_files.py) | DBS 两阶段与重启扰动统计、起点、收敛与设置说明、实验路径/命名、快照导出、种群继承来源及构成、候选进程数和按代停止说明、在线诊断与分区面积说明、核验身份后删除指定运行，以及完整设置/保护底线/结束说明；具体目录由run_storage管理。 |
| [`desktop/run_storage.py`](../desktop/run_storage.py) | Qt 无关的目标规格说明/尺寸/日期/方法/来源目录、旧版 SiC 统一归档与独立衬底根目录隔离、标记预设起点，按四种 DBS 收敛、计划代数或试算预算命名、全随机种子标记、随机编号与父级归档识别、结束归档与空父目录安全清理、旧路径解析、结果索引及带哈希预检的历史迁移CLI。 |
| [`desktop/session.py`](../desktop/session.py) | Qt 无关的会话与协作控制，DBS 随机和预设起点、统一起点拓扑构造、界面和后台共用的指定版图及模板预检、阶段切换、补频重算与多尺度统计，历史种群及已接受快照读取、直接来源补充与模型验证、全随机首图生成和归档，从统一目录和旧目录按尺寸和时间查找已保存的最佳检查点，保存分步采样快照、学习统计、协同调度配置和专项版，处理停止保存和放弃，维护索引及说明。 |
| [`desktop/sparameter_report.py`](../desktop/sparameter_report.py) | 从实际复数样点分别汇总每段通带/阻带的最差值/频率及裕量，输出曲线、CSV、JSON和中文说明，明确未求解DC。 |
| [`desktop/target_editor.py`](../desktop/target_editor.py) | 目标与采样弹窗、四种 DBS 的线程、重启和多尺度参数联动、论文式 GA 金属概率范围和候选进程设置、自动补频提示、悬停说明和纯目标保存导入，保留旧入口参数编辑。 |
| [`desktop/worker.py`](../desktop/worker.py) | 用后台 QThread 和信号连接界面与现有搜索流程，支持首次建表和单张起点 S 参数预览。 |

## geometry · 版图与坐标

| 文件 | 作用 |
|---|---|
| [`geometry/ads_runtime_client.py`](../geometry/ads_runtime_client.py) | 通过EDA Runtime提交/保存ADS几何工作流请求；区分完成、失败和待检查的后台任务，不绕过官方接口。 |
| [`geometry/backside_via.py`](../geometry/backside_via.py) | 实际跑道截面、面积/周长/轮廓/均匀采样及精确非网格M1接触并集、面片与共享边支路生成。 |
| [`geometry/branch_bandpass_41x40.py`](../geometry/branch_bandpass_41x40.py) | 构造41×40叉指耦合主路、接地支路与串联方形螺旋模板，核对绕线无捷径及端口与BV接触区的直流隔离。 |
| [`geometry/compact_idc_41x40.py`](../geometry/compact_idc_41x40.py) | 在 41×40 像素主路和中心 BV 螺旋之间铺设亚像素 M1 叉指及引线，供独立支路与整图复算。 |
| [`geometry/corner_bank.py`](../geometry/corner_bank.py) | 四角互斥几何、可选绕线和接点、叉指截短、右上去齿档位及实际 M1 与状态映射。 |
| [`geometry/corner_lc_41x40.py`](../geometry/corner_lc_41x40.py) | 将螺旋、BV 和叉指放在左上角，确定整格预留区和底边接入点。 |
| [`geometry/four_corner_lc.py`](../geometry/four_corner_lc.py) | 从新旧目录定位 8c764a38 并 拼接下方两个 LC 区，校验六孔、直通、隔直和金属净距。 |
| [`geometry/grounded_lc_41x40.py`](../geometry/grounded_lc_41x40.py) | 构造叉指电容、BV 接地折线和中心 BV 螺旋，验证走线无共享边捷径与电容直流隔离。 |
| [`geometry/mom_layout.py`](../geometry/mom_layout.py) | 将像素和Pad离散为面片与共边支路，确定端口节点；支持零连接长度并跳过零面积连接面片。 |
| [`geometry/pixel_design.py`](../geometry/pixel_design.py) | 读取配置、校验单/双层介质厚度与尺寸，按自定义标志/衬底材料/像素尺寸/行列数/直接Pad馈电标识隔离基线及种子，生成/翻转并导出完整几何网格。 |
| [`geometry/seed_files.py`](../geometry/seed_files.py) | 定位短名称随机JSON/PNG并兼容旧grid.json/layout.png，供随机库生成及缓存准备使用。 |
| [`geometry/sir_lowpass.py`](../geometry/sir_lowpass.py) | 41×40阶跃主路及耦合SIR的M1预布局、拟接BV位置和共享边连通检查，拒绝信号主路到BV的直流短路；不假设BV孔口尺寸。 |
| [`geometry/stacked_lc_41x40.py`](../geometry/stacked_lc_41x40.py) | 在单层 M1 内上下排列矩形螺旋和叉指，计算占地、校验金属净距和直流拓扑。 |
| [`geometry/tunable_lc.py`](../geometry/tunable_lc.py) | 定义左右叉指和绕线的可调区域、实际几何与网格映射。 |

## config · 物理配置

| 文件 | 作用 |
|---|---|
| [`config/bv_stadium_41x40.json`](../config/bv_stadium_41x40.json) | 用户确认的跑道BV半径/直线长度、y方向、72×102 μm接触区、固定位置及ADS恒截面表示。 |
| [`config/pixel_geometry.json`](../config/pixel_geometry.json) | 原51×50实验的默认50 μm几何、SiC/M1材料及Pad/端口参数。 |
| [`config/pixel_geometry_100um_25x25.json`](../config/pixel_geometry_100um_25x25.json) | 已停用，保留历史直接馈电几何用于回归测试。 |
| [`config/pixel_geometry_100um_51x50.json`](../config/pixel_geometry_100um_51x50.json) | 100 μm、51×50 随机起点的栅格、直接连接 Pad 和材料配置。 |
| [`config/pixel_geometry_2026_12_17_SiC.json`](../config/pixel_geometry_2026_12_17_SiC.json) | `2026.12.17_SiC` 衬底（50 μm SiC + 0.168 μm SiN）与 3 μm `met_1` 的 51×50、50 μm 像素配置及工艺约束说明。 |
| [`config/pixel_geometry_2026_12_17_SiC_100um_51x50.json`](../config/pixel_geometry_2026_12_17_SiC_100um_51x50.json) | `2026.12.17_SiC` 衬底与 3 μm `met_1` 的 51×50、100 μm 直接连接 Pad 配置及工艺约束说明。 |
| [`config/pixel_geometry_2026_12_17_SiC_41x40.json`](../config/pixel_geometry_2026_12_17_SiC_41x40.json) | `2026.12.17_SiC` 衬底与 3 μm `met_1` 的 41×40、50 μm 像素配置及工艺约束说明。 |
| [`config/pixel_geometry_31x30.json`](../config/pixel_geometry_31x30.json) | 已停用，保留旧版参数用于回归测试。 |
| [`config/pixel_geometry_41x40.json`](../config/pixel_geometry_41x40.json) | 41 行 × 40 列独立实验的几何与路径标识。 |

## optimization · 优化与评分

| 文件 | 作用 |
|---|---|
| [`optimization/physics_maps.py`](../optimization/physics_maps.py) | 双端支路电流、像素导体损耗、耦合距离与空白探索图。 |
| [`optimization/physics_moves.py`](../optimization/physics_moves.py) | 瓶颈加宽与长度补偿、单缝挖槽插指咬合（`interdigitate`）、近中距耦合补格、远端并行耦合臂（`parallel`）与尖端相对生长、绕线截短及随机重构候选。 |
| [`optimization/auto_dbs.py`](../optimization/auto_dbs.py) | 分频带积分、有效反射、真实回峰和波纹评分、阶段引导与独立采样。 |
| [`optimization/branch_moves.py`](../optimization/branch_moves.py) | 基于 Zhang-Suen 中心骨架与短毛刺过滤识别末端支路，映射回金属宽度生成整支伸缩、折返、分叉与沿主干换接候选。 |
| [`optimization/growth.py`](../optimization/growth.py) | 六种风格双端二维基元随机生长（短支节、宽带、块状、折叠、团块、混合）、双端面积均衡及全行列连续长条软抑制。 |
| [`optimization/structure_coarse.py`](../optimization/structure_coarse.py) | 组合支路级与耦合区级粗搜候选，保留分块补位及 ≤48 格低秩优先排序，并计算局部邻域调谐范围。 |
| [`optimization/tree_growth.py`](../optimization/tree_growth.py) | 耦合优先双端树状起点生成（长短混合、叉指交错、折返嵌套与自由生长六种风格），满足镜像、直通、禁孤岛与禁对角约束。 |
| [`optimization/macro_dbs.py`](../optimization/macro_dbs.py) | 全图空白区定位、端口支节生长、拆旧建新、基于独立 PNGF 网络状态的分支分级竞争晋级与局部邻域调谐。 |
| [`optimization/start_competition.py`](../optimization/start_competition.py) | 独立 PNGF 私有网络封装 `LocalNetwork`、多风格起点三轮减半筛选、兼顾改善速度与结构差异的晋级选优及进度透传。 |
| [`optimization/active_dbs.py`](../optimization/active_dbs.py) | 精修平台判断、短分支调度、局部拆除重建、退让控制与差异档案。 |
| [`optimization/adaptive.py`](../optimization/adaptive.py) | 带通协同调度、统一约束、分阶段择优、群体及专项版管理、NSGA-II 选择、补频复评和提交。 |
| [`optimization/bv_disconnected_seeds.py`](../optimization/bv_disconnected_seeds.py) | 沿用已建表的分散BV位置，补充各尺寸不直通随机图；检查真实接触区拓扑、复用缓存并导出完整几何与索引。 |
| [`optimization/bv_random_seed.py`](../optimization/bv_random_seed.py) | 各尺寸1/2/4个分散BV的随机连通M1起点、间距筛选、精确接触/孔口CSV及总览图；仅生成几何。 |
| [`optimization/bv_topology.py`](../optimization/bv_topology.py) | 精确接触区桥接、端口直通和BV接地连接检查，区分接地金属与浮置岛。 |
| [`optimization/cooperative.py`](../optimization/cooperative.py) | 带通低侧四区、超标面积与带宽积分、专项种群选育、精英迁移和补频重排。 |
| [`optimization/corner_moves.py`](../optimization/corner_moves.py) | 四角轮换、四窗口评分与保护、替换电流的低秩预览和提交。 |
| [`optimization/corner_pairs.py`](../optimization/corner_pairs.py) | 为指定起点预筛谐振器和补偿像素组合，按角区排序并按版图与档位读取。 |
| [`optimization/filter_target.py`](../optimization/filter_target.py) | 可序列化的低通/带通/高通/多通带指标、分离通带并集、交替频带/过渡带校验、带通与多通带内部自动加密正频率采样建议和监测点；0 GHz仅为目标边界。 |
| [`optimization/genetic.py`](../optimization/genetic.py) | 检测关键频点停滞，保留多样性种群，提供片区交叉、平移和连通支路变异。 |
| [`optimization/lc_moves.py`](../optimization/lc_moves.py) | 在像素搜索中安排单臂、单齿和成组齿的可逆变化。 |
| [`optimization/map_elites.py`](../optimization/map_elites.py) | 金属密度/上下跨度分箱、类别精英保留、均匀抽亲本及多尺度重画/槽线/支路/平移/交换。 |
| [`optimization/mom_pixel_updates.py`](../optimization/mom_pixel_updates.py) | 缓存观测矩阵与逆矩阵的乘积、共享混合增删预览、`fork` 共享只读频率表与线程池派生隔离私有网络状态、DBS 可选频点并行，全图试算按频点有序并行，多频点低秩预览和接受，自适应与重启扰动流程保持原状态类型原子恢复掩码并使旧预览失效。 |
| [`optimization/mom_search.py`](../optimization/mom_search.py) | 校验 DBS 起点并分派四种 DBS（原版、两阶段、重启扰动、多尺度）、自适应多目标和旧版搜索、遗传/NSGA-II/MAP-Elites、回退和实时阈值，校验种群继承配置、分派独立论文式GA并为普通像素选择候选进程池或频点线程池，共享评分、单项指标保护、可选 4 GHz 保护与通带优先、历史最佳。 |
| [`optimization/multiscale.py`](../optimization/multiscale.py) | 双端随机生长、多起点、分块调度、混合评分、频点探测与扩展、阶段统计。 |
| [`optimization/multiscale_moves.py`](../optimization/multiscale_moves.py) | 对称分块、联合候选、灵敏度更新与自适应扰动。 |
| [`optimization/nsga2.py`](../optimization/nsga2.py) | 复用遗传变异，实现非支配分层、拥挤度生存选择、锦标赛亲本和有限Pareto集合。 |
| [`optimization/objective.py`](../optimization/objective.py) | 综合通阻带电气评分及可选评分模式名称。 |
| [`optimization/online_learning.py`](../optimization/online_learning.py) | 曲线诊断、通带门槛、自动保护、频率建议、区域信用与折扣 UCB 变异选择。 |
| [`optimization/paper_ga.py`](../optimization/paper_ga.py) | 独立论文式代际遗传，历史种群差异选取与局部变异、按图抽取金属概率、随机首图拓扑检查及供 DBS 选用的对称抽样、锦标赛最优双亲、行切交叉、全图独立递减变异、精英整代保留、代内预取、按序提交、按代终止、实际试算缓存及协作停止。 |
| [`optimization/paper_processes.py`](../optimization/paper_processes.py) | 普通像素代际遗传的子进程启动、PNGF 只读加载、整图求解和进程回收。 |
| [`optimization/pixel_topology.py`](../optimization/pixel_topology.py) | 按滤波器类型和 BV 结构解析本轮直通选项；检查端口接触，统计或禁止单格和多格浮置岛，识别两种对角接触，清理自动生成图案中的对角接触和浮置分量。 |
| [`optimization/pngf_core.py`](../optimization/pngf_core.py) | 通用 PNGF 投影、响应和低秩更新代数。 |
| [`optimization/pngf_dbs.py`](../optimization/pngf_dbs.py) | 通用分组二值搜索代数原型。 |
| [`optimization/pngf_dbs_search.py`](../optimization/pngf_dbs_search.py) | 空白与极简掩码生成（含自定义偶数行）、全图 MoM 四种 DBS 的共用扫描、多风格起点分级筛选与 `dbs_screen` 进度、私有网络独立重启、重启恢复与多尺度调度、四种对称策略与解除判断、无放回扫描、批内择优、定期补频、镜像分组、严格最佳保护与局部极小跳出、收敛与频点线程管理。 |
| [`optimization/random_seed.py`](../optimization/random_seed.py) | 生成指定连通、指定不连通或不限直通的全图随机起点，保留浮置金属并导出拓扑摘要。 |
| [`optimization/regional_moves.py`](../optimization/regional_moves.py) | 构造共享边的成组候选，并在 5×5 区域间轮流选取。 |
| [`optimization/restart_moves.py`](../optimization/restart_moves.py) | Qt无关的混合翻转、小步翻转、片区平移与局部重生成。 |
| [`optimization/spatial_dbs.py`](../optimization/spatial_dbs.py) | 端口边界、移动分块、连续路径、双端联合候选与试算覆盖统计。 |

## simulation · 电磁求解与验证

| 文件 | 作用 |
|---|---|
| [`simulation/branch_trial_41x40.py`](../simulation/branch_trial_41x40.py) | 复用固定位置单BV PNGF，按同一目标筛选主路和支路模板并输出对照图、原始复数样点与代表版图。 |
| [`simulation/bv_cached_assembly.py`](../simulation/bv_cached_assembly.py) | 校验平面缓存身份后复用未变支路矩阵，重新积分所有新接触/支路/BV耦合，减少重复背景计算。 |
| [`simulation/bv_global_pngf.py`](../simulation/bv_global_pngf.py) | 固定单BV全域候选面片的独立缓存、物理指纹、频变BV阻抗和查表接口。 |
| [`simulation/bv_peec.py`](../simulation/bv_peec.py) | 非理想BV支路原型：跑道体积分电感、频变阻抗、精确接触权重和电势耦合、直流短路拒绝及直接/局部Schur求解；不含完整三维场或全图PNGF。 |
| [`simulation/bv_search_model.py`](../simulation/bv_search_model.py) | 不依赖Qt的BV模型适配：固定区、接地拓扑、随机起点与原有搜索入口复用。 |
| [`simulation/compact_idc_trial_41x40.py`](../simulation/compact_idc_trial_41x40.py) | 扫描紧凑叉指的互电容和对地电容，细调重叠长度，直接求解 4 GHz 支路阻抗与整图 S 参数，并做面片细化检查。 |
| [`simulation/corner_bank.py`](../simulation/corner_bank.py) | 六孔全域建表、起点与变体的直接复核和桌面种子生成。 |
| [`simulation/corner_lc_balance_41x40.py`](../simulation/corner_lc_balance_41x40.py) | 按同组关键频点对比 4 GHz 抑制、通带约束和预留面积，输出曲线、表格及掩码。 |
| [`simulation/corner_lc_pair_41x40.py`](../simulation/corner_lc_pair_41x40.py) | 生成左右镜像双支路和折线主路，用对称面奇偶模分解保留两侧耦合并降低内存占用。 |
| [`simulation/corner_lc_trial_41x40.py`](../simulation/corner_lc_trial_41x40.py) | 求解左上角独立支路的单端口阻抗，保存预留掩码、版图、坐标和谐振估计。 |
| [`simulation/corner_lc_twoport_41x40.py`](../simulation/corner_lc_twoport_41x40.py) | 组装单支路与无支路直通线，统一求解和导出单、双支路的双端口响应。 |
| [`simulation/corner_search_model.py`](../simulation/corner_search_model.py) | 四角物理模型、固定支路 DBS 兼容、接点约束、基础表与扩展表校验、优化器与检查点适配。 |
| [`simulation/corner_split.py`](../simulation/corner_split.py) | 生成、直接复核和读取右上叉指扩展表。 |
| [`simulation/four_corner_trial.py`](../simulation/four_corner_trial.py) | 四角整图 PEEC 建表、分组叉指约束、双侧阻带筛选和数值复核，按归档的目标窗口标出版图及曲线。 |
| [`simulation/grounded_lc_trial_41x40.py`](../simulation/grounded_lc_trial_41x40.py) | 对照纯像素 LC、理想端口 RLC 和像素绕线/BV 加集总 C，复算 3–5 GHz 谷底与全带指标。 |
| [`simulation/hybrid_check.py`](../simulation/hybrid_check.py) | 重新求解最佳版的活动子矩阵，使用未消元的 PEEC 矩阵核查关键点、补点并绘制比较图。 |
| [`simulation/hybrid_layout_41x40.py`](../simulation/hybrid_layout_41x40.py) | 从新旧目录定位并拼接历史像素主体与双 4 GHz 支路，检查金属重叠、间距、接点、直流隔离和两孔版网格对应关系。 |
| [`simulation/hybrid_pngf.py`](../simulation/hybrid_pngf.py) | 混合全域网格、四 BV 与六 BV 共用的逐频消元建表、双支路直接解核对。 |
| [`simulation/hybrid_search_model.py`](../simulation/hybrid_search_model.py) | 固定和可调双支路的读表、约束检查、起点生成、提案与提交。 |
| [`simulation/hybrid_trial_41x40.py`](../simulation/hybrid_trial_41x40.py) | 直接求解历史原版、接线对照、四孔与两孔组合，导出几何、双端口数据和对比图。 |
| [`simulation/mom_comparison.py`](../simulation/mom_comparison.py) | 生成规则或随机版图，直接扫频，导出 ADS 坐标和 Touchstone，做细网格检查。 |
| [`simulation/mom_device.py`](../simulation/mom_device.py) | 组装准静态 MoM 阻抗，提供单层及双层接地介质实深度镜像电位积分、可选并行对称分块和电流条带几何，生成、保存、校验和评估局部 PNGF 表。 |
| [`simulation/mom_global_pngf.py`](../simulation/mom_global_pngf.py) | 按单/双层介质v2版本、衬底、像素尺寸及行列数隔离PNGF，支持并行组装共享项/指纹，供子进程定位同一缓存，按频率加入金属平板阻抗并提供Schur活动块。 |
| [`simulation/multi_bv_pngf.py`](../simulation/multi_bv_pngf.py) | 指定位置多 BV 的准静态电势/互感耦合矩阵、全域缓存与 PixelNetwork 接口。六孔试验单独复用组装器和并行积分。 |
| [`simulation/panel_integrals.py`](../simulation/panel_integrals.py) | v2矩形双面积库仑积分、远场二阶矩、带材料信息的DC电阻及有限厚度频率相关平板阻抗。 |
| [`simulation/plot_mom_comparison.py`](../simulation/plot_mom_comparison.py) | 绘制对照版图、全像素网格、端口参考边和 S 参数。 |
| [`simulation/positioned_bv_model.py`](../simulation/positioned_bv_model.py) | 指定位置多BV的Qt无关搜索适配、接触区拓扑/固定像素、按直通策略生成随机图及旧单BV桌面兼容。 |
| [`simulation/prepare_bv_library.py`](../simulation/prepare_bv_library.py) | 顺序子进程建立36张起点对应缓存、直接/低秩/真实随机图核查、可重用队列和逐图ready记录，不启动优化。 |
| [`simulation/prepare_bv_sir.py`](../simulation/prepare_bv_sir.py) | 读取本地PDK的BV映射/材料证据，输出草图、待补参数及M1坐标；可显式计算不含BV的对照，保留未实现实际BV/PNGF的状态。 |
| [`simulation/run_bv_sir.py`](../simulation/run_bv_sir.py) | 独立实际尺寸试验入口，导出孔口/M1坐标、网格与接地对照、曲线/CSV/Touchstone、来源指纹和验证限制，不启动优化。 |
| [`simulation/series_spiral_trial_41x40.py`](../simulation/series_spiral_trial_41x40.py) | 用相同单BV缓存和原馈电对照比较五种串联绕线，导出各版S参数及几何。 |
| [`simulation/spiral_shunt_trial_41x40.py`](../simulation/spiral_shunt_trial_41x40.py) | 复算连续主路并联全像素螺旋 LC，扫匝距和叉指电容并保存对照。 |
| [`simulation/spiral_size_trial_41x40.py`](../simulation/spiral_size_trial_41x40.py) | 固定螺旋匝间净距，扫描方形螺旋外边长与叉指尺寸，保存理论 LC 估值、两端口 S 参数和代表支路的输入阻抗。 |
| [`simulation/stacked_lc_trial_41x40.py`](../simulation/stacked_lc_trial_41x40.py) | 对比 3 μm 净距下各尺寸的支路谐振、整图传输和通带，导出坐标、曲线及样点。 |
| [`simulation/tunable_pngf.py`](../simulation/tunable_pngf.py) | 扩展固定支路缓存，按需施加零电流约束并核查未消元解。 |
| [`simulation/validate_model.py`](../simulation/validate_model.py) | 显式多网格真实频点复算、单层金属几何导出、无源/互易检查及单/双层介质只读ADS导出输入差异核查；不启动优化。 |

## picture · 基线绘图

| 文件 | 作用 |
|---|---|
| [`picture/plot_actual_copper.py`](../picture/plot_actual_copper.py) | 从已保存像素数据重画当前基线金属图。 |

## tests · 测试与基准

| 文件 | 作用 |
|---|---|
| [`tests/benchmark_mom_pngf.py`](../tests/benchmark_mom_pngf.py) | 在实际 50×51 版图上运行多频翻转基准，比对完整求解与低秩试算。 |
| [`tests/benchmark_paper_processes.py`](../tests/benchmark_paper_processes.py) | 独立测量论文式 GA 的 24 张初始候选，首代繁殖前主动停止，记录多进程吞吐量、内存和数值一致性。 |
| [`tests/pngf_fixture.py`](../tests/pngf_fixture.py) | 供通用 PNGF/DBS 单元测试使用的独立标量算例。 |
| [`tests/test_score_v2.py`](../tests/test_score_v2.py) | 分带积分、正反向有效反射、真实峰值和达标排名。 |
| [`tests/test_macro_ladder.py`](../tests/test_macro_ladder.py) | 评分版本、五级调谐、差异保留和隔离网络复算。 |
| [`tests/test_physics_maps.py`](../tests/test_physics_maps.py) | 电流投影、功率闭合和几何引导。 |
| [`tests/test_physics_moves.py`](../tests/test_physics_moves.py) | 验证物理引导联合动作、单格缝挖槽插指、远端并行耦合臂与尖端共存、家族配额与硬约束。 |
| [`tests/test_auto_dbs.py`](../tests/test_auto_dbs.py) | 自动评分、窗口调度、分支续调、时限、起点预调、重启以及隔离 PNGF 密扫和归档。 |
| [`tests/test_branch_moves.py`](../tests/test_branch_moves.py) | 验证中心骨架短毛刺过滤、宽支路截面操作、沿主干换接、对称/锁定与长度上限。 |
| [`tests/test_growth.py`](../tests/test_growth.py) | 验证双端随机生长六种风格轮换、掩码唯一性、端口与对称约束、非均匀线宽块比例及直通防整行填满。 |
| [`tests/test_structure_coarse.py`](../tests/test_structure_coarse.py) | 验证支路/耦合两级粗搜开关、空间探索衔接及树状起点分级筛选配额。 |
| [`tests/test_tree_growth.py`](../tests/test_tree_growth.py) | 验证树状起点六种风格、跨中线耦合臂、端口宽度、直通与对称约束及小尺寸回退。 |
| [`tests/test_tree_ui.py`](../tests/test_tree_ui.py) | 验证树状起点与结构粗搜控件配置、首图生成、切换、不支持回退记录及归档说明。 |
| [`tests/test_macro_dbs.py`](../tests/test_macro_dbs.py) | 粗搜恢复、平台触发、宏观生长和局部调谐、预算停止与 PNGF 复算。 |
| [`tests/test_start_competition.py`](../tests/test_start_competition.py) | 验证 `PixelNetwork.fork` 私有状态隔离与直接复算一致性、三轮筛选步数分配及进度事件。 |
| [`tests/test_active_dbs.py`](../tests/test_active_dbs.py) | 主动切换、分支隔离、形状生成、预算、停止和档案复算。 |
| [`tests/test_adaptive_library.py`](../tests/test_adaptive_library.py) | 保护优先级、谐振器合法取值、真实小型试算、归档回溯、自动入口检查。 |
| [`tests/test_ads_runtime_client.py`](../tests/test_ads_runtime_client.py) | 验证ADS原生任务失败及pending不能被外层成功响应误报为完成。 |
| [`tests/test_basics.py`](../tests/test_basics.py) | 验证像素操作和滤波指标评分。 |
| [`tests/test_bounded_exploration.py`](../tests/test_bounded_exploration.py) | 七类算法有限退让与严格最佳隔离、超限拒绝、非法余量、低侧监测及Pareto分轴测试。 |
| [`tests/test_bv_global.py`](../tests/test_bv_global.py) | BV全域缓存对照直接解、连续翻转、指纹隔离、拓扑与真实搜索保存检查。 |
| [`tests/test_bv_peec.py`](../tests/test_bv_peec.py) | 验证实际跑道/接触尺寸、不重叠并集、频变R/L及积分缩放、短路/普通入口拒绝、直接/Schur一致性、无源互易和研究结果来源。 |
| [`tests/test_bv_random_seed.py`](../tests/test_bv_random_seed.py) | 验证在用尺寸三种数量的BV间距、象限/接地连接、可复现性、导出和现有求解器拒绝误用。 |
| [`tests/test_bv_sir.py`](../tests/test_bv_sir.py) | 验证41×40主路连通/耦合间隙/BV短路拒绝、PDK证据提取及缺尺寸保留、草图阻止普通求解、无BV对照的真实样点/无源性/互易性及不覆盖结果。 |
| [`tests/test_cooperative.py`](../tests/test_cooperative.py) | 频宽积分、反弹优先级、种群共享试算、迁移、补频、存档和界面回读测试。 |
| [`tests/test_corner_bank.py`](../tests/test_corner_bank.py) | 检查绕线替换、配对、四窗口轮换与保护、去齿档位、几何和真实表重载。 |
| [`tests/test_corner_lc_pair.py`](../tests/test_corner_lc_pair.py) | 验证镜像版图接线与折线面积，并在小版图上核对奇偶模和双 BV 完整矩阵结果。 |
| [`tests/test_desktop_bv_models.py`](../tests/test_desktop_bv_models.py) | 普通/BV自动切换及标题孔数、缺失元数据/缓存拒绝、背面地拓扑、随机策略、真实worker与结果/检查点回读。 |
| [`tests/test_desktop_cleanup.py`](../tests/test_desktop_cleanup.py) | 验证四尺寸控件布局、路径缩写与复制、数字框可见位数、上轮最优载入和基线回退、左右分栏、试算平均用时、跨结构切换与目标导入。 |
| [`tests/test_desktop_qt.py`](../tests/test_desktop_qt.py) | 验证多尺度 DBS 转贪心首图、历史约束继承、专用表缺失拦截、Qt 运行控制、目标继承、带通补点导入与历史切换、所选掩码预览、指标行高、样点和悬停行为，运行真实 5×5 MoM 后台任务。 |
| [`tests/test_desktop_session.py`](../tests/test_desktop_session.py) | 验证树形归档、暂停/停止保留、导出时停止/异常、未完成回看、旧删除边界兼容、批量排名及结果隔离。 |
| [`tests/test_discard_stop.py`](../tests/test_discard_stop.py) | 验证不保存请求、初始化前/真实试算后/导图及归档时停止、仅删除本轮、删除失败明报及旧路径索引清理。 |
| [`tests/test_custom_size.py`](../tests/test_custom_size.py) | 隔离测试自定义尺寸、建表与校验、预览、手动启动、指纹拒绝和版图库回读。 |
| [`tests/test_experiment_profiles.py`](../tests/test_experiment_profiles.py) | 验证旧版 SiC 与新版 `2026.12.17_SiC` 各尺寸物理参数/独立结果目录与缓存隔离、界面衬底切换、直接Pad共边接触及无零面积面片、种子拓扑、worker路由与准备流程。 |
| [`tests/test_filter_target.py`](../tests/test_filter_target.py) | 验证三类指标、可选直通约束、随机起点及真实小 MoM 运行的树形保存与回看。 |
| [`tests/test_fine_screen.py`](../tests/test_fine_screen.py) | 核对反射改善、阻带护栏、点间泄漏识别及连通支路变异。 |
| [`tests/test_four_corner_lc.py`](../tests/test_four_corner_lc.py) | 核对四组约束与直接求解、分块电位积分和四角连通性。 |
| [`tests/test_geometry_versions.py`](../tests/test_geometry_versions.py) | 验证50 μm尺寸/端口、拒绝旧尺寸输入、按保存几何回看历史曲线。 |
| [`tests/test_hybrid_pngf.py`](../tests/test_hybrid_pngf.py) | 双支路硬约束、预留区、翻转与逆向恢复、桌面起点及模型路由测试。 |
| [`tests/test_hybrid_trial_41x40.py`](../tests/test_hybrid_trial_41x40.py) | 对比零电流约束与直接子矩阵求解，验证拼接几何和采样频率。 |
| [`tests/test_initial_target.py`](../tests/test_initial_target.py) | 验证结果/独立检查点/复制网格的目标继承、缺失和推断值忽略、冲突/部分字段拒绝、旧路径和采样边界。 |
| [`tests/test_launcher.py`](../tests/test_launcher.py) | 验证启动入口单次调用、日志输出、依赖导入失败的回溯与明确通知。 |
| [`tests/test_library_maintenance.py`](../tests/test_library_maintenance.py) | 目录和文件改名、历史来源解析、目标去重及重复整理测试。 |
| [`tests/test_diagonal_policy.py`](../tests/test_diagonal_policy.py) | 检查所有 2×2 图案、BV 与普通版、候选过滤、对称起点和窗口回读。 |
| [`tests/test_island_policy.py`](../tests/test_island_policy.py) | 普通与 BV 孤岛判定、随机首图、候选预检和桌面归档回读。 |
| [`tests/test_library_view.py`](../tests/test_library_view.py) | 右键菜单、取消与后台删除、选中邻项、保留展开与衬底筛选、运行中保护、手动与自动入口切换、未指定目标的随机起点分组与无曲线显示、目标与尺寸分组、时间倒序、来源定位、频带边界、多通带、缺样、目录跳转、悬停读数与清除、指标切换及 ADS 叠加隔离测试。 |
| [`tests/test_map_elites.py`](../tests/test_map_elites.py) | 验证类别保留、多尺度操作/固定区域/可复现性、真实MoM档案与带通拓扑、预算及停止保留。 |
| [`tests/test_model_validation.py`](../tests/test_model_validation.py) | 检查ADS不一致识别、真实小模型多网格输出、数据来源及拒绝覆盖已有输出。 |
| [`tests/test_mom_device.py`](../tests/test_mom_device.py) | 验证单层与双层接地介质格林函数谱域/平板电容极限、直通与断开拓扑、表身份隔离及掩码范围。 |
| [`tests/test_mom_global_pngf.py`](../tests/test_mom_global_pngf.py) | 验证按频点设置并行数与线程池释放、全图表重载、模型指纹、连续翻转和实际矩阵直接重解。 |
| [`tests/test_mom_search.py`](../tests/test_mom_search.py) | 验证拓扑筛选、禁忌跳出局部最优、退火复现、多起点选优及 5×5 PNGF 对照。 |
| [`tests/test_multi_bv_pngf.py`](../tests/test_multi_bv_pngf.py) | 验证单BV与旧模型一致、2/4BV连续更新/互感、无源互易、位置指纹、缓存复用及核查流程。 |
| [`tests/test_multiband_target.py`](../tests/test_multiband_target.py) | 验证分离通带/阻带/过渡带评分、DC边界与正频率采样、停滞监测、旧六字段目标兼容、逐通带报告、GUI配置/标区及实际小型PNGF搜索保存。 |
| [`tests/test_nsga2.py`](../tests/test_nsga2.py) | 验证多目标选择、回退重试/接力、实时阈值与真实MoM Pareto保存/带通约束。 |
| [`tests/test_online_learning.py`](../tests/test_online_learning.py) | 通带优先级、两侧滚降与反弹、区域收益与锁定区、补频及停止、归档和界面回放。 |
| [`tests/test_panel_integrals.py`](../tests/test_panel_integrals.py) | 独立积分、自项/分割/尺度、能量与金属DC/高频极限检查。 |
| [`tests/test_paper_ga.py`](../tests/test_paper_ga.py) | 验证历史种群继承、去重补缺、无版图起步与概率范围、按代终止、旧预算忽略、多进程与串行跨代一致性、界面预设与自定义切换、论文式选择/交叉/变异、代际与精英/预算/停止、可复现性、真实PNGF保存和Qt手动启动。 |
| [`tests/test_pngf.py`](../tests/test_pngf.py) | 验证通用 PNGF 和低秩更新与直接求解一致。 |
| [`tests/test_pngf_dbs.py`](../tests/test_pngf_dbs.py) | 验证 DBS 搜索和已选图案的直接重解。 |
| [`tests/test_multiscale.py`](../tests/test_multiscale.py) | 双端生长及筛选、多尺度预算、联合跳出、重启回退、补频、归档及复数 S 复算。 |
| [`tests/test_multiscale_moves.py`](../tests/test_multiscale_moves.py) | 对称、锁定、双格去重、反馈与随机重复性。 |
| [`tests/test_multiscale_ui.py`](../tests/test_multiscale_ui.py) | 第四入口、参数往返、进度、模型限制和中英文归档字段。 |
| [`tests/test_pngf_dbs_search.py`](../tests/test_pngf_dbs_search.py) | DBS 阶段切换与原版隔离、重启扰动跳出单像素死胡同与最佳保护、空白和极简模板归档、随机尺寸切换与结果目录检查、DBS 复数精度、对称、拓扑、收敛、保护、固定 BV、停止、回看与离屏工作线程测试。 |
| [`tests/test_presets.py`](../tests/test_presets.py) | 验证三类纯目标往返、旧算法字段隔离、去重不覆盖、非法导入与库迁移/备份。 |
| [`tests/test_restart_search.py`](../tests/test_restart_search.py) | 验证递增强度、预算、停机与保护、遗传回退、真实 PNGF 恢复及运行记录回看。 |
| [`tests/test_run_settings.py`](../tests/test_run_settings.py) | 验证各类型直通覆盖、起点冲突、候选桥接筛选、完整配置及运行中修改记录、正常/停止时刷新说明。 |
| [`tests/test_run_storage.py`](../tests/test_run_storage.py) | 验证过渡带命名、统一树形迁移与旧路径映射、随机来源目录中的上轮最佳识别、随机编号复用、缺失来源标记、真实初始快照优先、预算/实算区分、历史迁移/源引用/旧路径、根目录边界与失败保全。 |
| [`tests/test_scalar_pngf.py`](../tests/test_scalar_pngf.py) | 验证标量算例中的 PNGF 响应和约束。 |
| [`tests/test_scoring_modes.py`](../tests/test_scoring_modes.py) | 单项评分方向、忽略其他指标、实际接受、遗传停滞、孤岛罚分、旧低频设置失效及保存/小型PNGF测试。 |
| [`tests/test_separate_stopbands.py`](../tests/test_separate_stopbands.py) | 各段阻带等权、最差值及频率、NSGA-II分轴、过渡带排除与单阻带兼容测试。 |
| [`tests/test_single_metric_guards.py`](../tests/test_single_metric_guards.py) | 验证单项保护开关、其他指标底线、全部搜索策略共用保护、未达标起点及说明保存。 |
| [`tests/test_sparameter_report.py`](../tests/test_sparameter_report.py) | 验证S矩阵方向、实际极值频率、三类目标/缺失频带、完整复数CSV及报告一致性。 |
| [`tests/test_spatial_dbs.py`](../tests/test_spatial_dbs.py) | 分离和共用端口、锁定镜像、局部降级、热度、退让限制、S22 与隔离 PNGF 回读。 |
| [`tests/test_stopband_modes.py`](../tests/test_stopband_modes.py) | 阻带S21/S11方向、全阻带与过渡带排除、停滞、七类算法保护开关、反射底线及目录/说明保存。 |
| [`tests/test_tunable_lc.py`](../tests/test_tunable_lc.py) | 检查消元方向、联合搜索次序、实际模型的提案、提交、反向恢复和检查点。 |
