# test1 · 像素化微带滤波器逆向设计

用二维金属网格设计 SiC 基板（含单层 SiC 与 `2026.12.17_SiC` 双层 `SiC + SiN` 衬底）上的单层金属微带滤波器。桌面端负责衬底与尺寸选择、起点、目标、实时对比和结果回溯。自研准静态 MoM/PEEC 与 PNGF 用于快速筛选，**尚未完成 ADS 全波校准**。

**接手顺序**　先读 [AGENTS.md](AGENTS.md)，再按下表找入口。修改前查看 `git status --short`，保留工作区已有改动。逐文件职责见 [当前代码清单](docs/code_index.md)。

[快速启动](#快速启动) · [算法选择与参数](docs/algorithms.md) · [逐文件清单](docs/code_index.md) · [验证与维护](#验证与维护)

## 快速启动

在工程根目录用 PowerShell 运行。当前机器使用 Python 3.13.9。其他环境安装 [桌面依赖](requirements-desktop.txt)，其中包含 [计算依赖](requirements.txt)。本地解释器和预计算表不随 Git 分发。

```powershell
$py = '.\tools\python313\tools\python.exe'
# 手动优化：顶部「自定义尺寸…」输入行、列及像素边长，应用后点击「开始」
& $py -B -m desktop.launcher
# 版图库，按目标、尺寸和时间查看最优版及随机起点
& $py -B -m desktop.library
# 手动优化窗口，省略 --geometry 使用默认 SiC（51×50、50 μm），也可在窗口顶部切换衬底和尺寸
& $py -B -m desktop.launcher --geometry config/pixel_geometry_41x40.json
# 直接以新版 2026.12.17_SiC（SiC + SiN / met_1 3 μm）打开手动优化窗口
& $py -B -m desktop.launcher --geometry config/pixel_geometry_2026_12_17_SiC.json
# 预选自适应多尺度 DBS，默认全随机，可在窗口更换起点
& $py -B -m desktop.app --algorithm dbs_multiscale
```

上述入口等待点击「开始」。维护和测试时不要附加 `--start`。启动错误查看 `output/startup/`。既有窗口不会热加载代码，保留正在运行的窗口，需要验证新版时另开。

## 算法速查

| 需要 | 手动窗口选项 | 参数值 |
|---|---|---|
| 对称或单格局部搜索 | 论文 PNGF · DBS | `dbs` |
| 对称搜索后解除镜像 | 先对称后单像素 | `dbs_two_stage` |
| 单格收敛后扰动重启 | 重启扰动跳出 | `dbs_restart` |
| 多起点、粗细搜索、联合翻转和补频 | 自适应多尺度 DBS | `dbs_multiscale` |

四种 DBS 共用起点旁的「对称策略」，默认**完全自由**。全随机起点逐格抽样，换种子可生成新起点。要恢复原有行为请选择「自动判断」。另有「先对称后自由」和「强制对称」，详见[策略与兼容条件](docs/algorithms.md#dbs-对称策略)。

**多尺度仅支持普通像素版图和综合评分。** [主动探索](docs/algorithms.md#主动探索)默认开启，可在「目标与算法参数」中关闭短分支与宏观调谐。同一窗口可调整起点数、双格候选、补频和重启。「严格使用起点」默认开启，指定版图、空白和极简起点直接搜索。全随机仍按起点数筛选。自动多目标、GA、禁忌、退火和 MAP-Elites 等独立入口见[完整算法指南](docs/algorithms.md)。

## 当前代码清单

[按目录查看所有代码、测试与配置文件的职责](docs/code_index.md)。新增、删除、移动文件或改变职责时同步更新索引及这里的入口和命令。

| 要做的事 | 先读这些文件 |
|---|---|
| 版图库、起点、回看和 ADS 曲线 | [library.py](desktop/library.py) · [archive.py](desktop/archive.py) · [profiles.py](desktop/profiles.py) · [random_start.py](desktop/random_start.py) · [plots.py](desktop/plots.py) |
| 运行控制、起点约束、目标和参数 | [app.py](desktop/app.py) · [initial_target.py](desktop/initial_target.py) · [target_editor.py](desktop/target_editor.py) · [presets.py](desktop/presets.py) |
| 模型识别、后台任务、暂停和停止 | [model_selection.py](desktop/model_selection.py) · [worker.py](desktop/worker.py) · [session.py](desktop/session.py) |
| 几何、馈点、基线绘图 | [pixel_design.py](geometry/pixel_design.py) · [mom_layout.py](geometry/mom_layout.py) · [plot_actual_copper.py](picture/plot_actual_copper.py) |
| 频带、评分、连通约束 | [filter_target.py](optimization/filter_target.py) · [objective.py](optimization/objective.py) · [pixel_topology.py](optimization/pixel_topology.py) |
| 多尺度策略与翻转 | [multiscale.py](optimization/multiscale.py) · [growth.py](optimization/growth.py) · [tree_growth.py](optimization/tree_growth.py) · [branch_moves.py](optimization/branch_moves.py) · [structure_coarse.py](optimization/structure_coarse.py) · [start_competition.py](optimization/start_competition.py) · [multiscale_moves.py](optimization/multiscale_moves.py) · [spatial_dbs.py](optimization/spatial_dbs.py) · [active_dbs.py](optimization/active_dbs.py) · [macro_dbs.py](optimization/macro_dbs.py) · [auto_dbs.py](optimization/auto_dbs.py) · [physics_maps.py](optimization/physics_maps.py) · [physics_moves.py](optimization/physics_moves.py) |
| 搜索分派与引擎 | [mom_search.py](optimization/mom_search.py) · [pngf_dbs_search.py](optimization/pngf_dbs_search.py) · [paper_ga.py](optimization/paper_ga.py) |
| 物理表、低秩更新、直接复算 | [mom_global_pngf.py](simulation/mom_global_pngf.py) · [mom_pixel_updates.py](optimization/mom_pixel_updates.py) · [validate_model.py](simulation/validate_model.py) |
| 固定 BV、双支路、四角 | [positioned_bv_model.py](simulation/positioned_bv_model.py) · [hybrid_search_model.py](simulation/hybrid_search_model.py) · [corner_search_model.py](simulation/corner_search_model.py) |
| 文件导出、命名及历史路径 | [result_files.py](desktop/result_files.py) · [run_storage.py](desktop/run_storage.py) · [organize_tree.py](desktop/organize_tree.py) |

自定义尺寸入口见 [custom_size.py](desktop/custom_size.py)、[profiles.py](desktop/profiles.py) 和 [worker.py](desktop/worker.py)。复用 [prepare_experiment.py](desktop/prepare_experiment.py) 的三频点校验。回归见 [test_custom_size.py](tests/test_custom_size.py)。

调用顺序为 `MainWindow → SearchWorker → run_task → search_mom / model.search → search → assess`。Qt 交互放在 `desktop/`。计算、评分和优化保持独立于 Qt。改变搜索模式时同时检查配置、界面联动、模型限制、结果命名和回看。

## 当前状态与限制

**协作讨论**　见 [Codex 与 Antigravity 记录](Codex_Antigravity.md)。60 张普通纯像素双端起点均有竖直空带，其中 13 张没有相隔 1～3 个空格的双端正对像素。已在 `physics_moves.py` 接入跨 1～3 格缝隙同时挖槽插指（`interdigitate`）及远端并排平行耦合段（`parallel`，与尖端相对 `remote` 并存互补）。对上述 60 张双端起点实测几何合法命中率分别为 `interdigitate` 47/60（即凡存在 1～3 格正对缝的 47 张均命中，正对边增量中位数 +4）、`parallel` 60/60（正对边增量中位数 +12）。生产规模等预算整轮优化收益与起点形式优劣仍待对照验证。

**自适应 DBS 评分与结构探索**　非 legacy 策略使用 `dbs-v2`。通带、阻带分段积分，保留最差点。超额耗散计入有效反射，真实 S 参数负责达标与回峰检测。各阶段考虑 S21 波动。已有归档保留原分数，旧版与新版分数不可直接比较。打开主动和空间探索可启用电流引导的五级调谐：宏观种子剔除 `< max(6, N/300)` 格的边缘微修，优先续调最多 2 个上轮异构 `survivor`，并将远端平行臂/远端对伸/挖槽插指与旧末端支路整段切除配对（`parallel_trim`、`remote_trim`、`interdigitate_trim`）；L2 及以上调谐穿插 `branch_moves` 整支删改并开放全图旧边界；平台期若未直接刷新历史最佳，允许「当前接受版（工作版图）」在 25%～30% 退让限度内迁入有实质改善的异构新拓扑继续粗细搜索（`macro_hop`，「历史最佳」严格保底不动）。主窗口右上角原「上一接受版」已改为带下拉切换的「潜力 / 探索版图」视图，默认实时跟随后台正在调谐/筛选的分支，也可手动切看其他存活分支或历史多样性档案。详见[算法说明](docs/algorithms.md#全自动与预设)。

**验证范围**　普通纯像素、树状/支路/耦合粗搜、宏观去微修与成对拆旧重构、工作版图平台跳出及桌面「潜力 / 探索版图」面板相关 **107 项测试全部通过**。针对此前 14,496 步后卡死在局部极小值的 `c46f771e`（`51×50 · 50 μm`、13–14 GHz 带通）真实 PNGF 复核：13 频点 920 步实验中首轮 8 个宏观分支全部为 `≥ 9` 格结构动作（含 `parallel_trim +70/-7`、`remote_trim +67/-7` 等），L2 支路级调谐在 24 步内切除 21 格旧支路（`+10/-21`），8 个分支实时推送至潜力面板且复数 S 与直接求解偏差 `0.0`；7 频点 240 步快速完整宏观轮次实验在 180 步宏观调谐内直接刷新最佳并重塑 `+27/-15` 格（直接复算最大复数 S 偏差 `3.20e-10`）。此外已在 `51×50 · 50 μm` 的 `2026.12.17_SiC`（3 μm 厚金）与原版 `SiC`（0.4 μm 薄金属）真实 PNGF 表上完成 12–13 GHz 带通（13 频点、160 次总预算、种子 42/77）三组隔离等预算对照（`tree+struct` 在 4 组中 3 组取得最低总分和最高通带最差 `S21`）。尚未进行长预算生产级整轮对照或 ADS 全波校准。下一步在完整频点与长预算下核验 `tree+struct` 配合新版宏观破局与 `macro_hop` 的收敛轨迹、耗散变化与达标率。

**全自动多尺度 DBS**　新开手动优化窗口，选择「自适应多尺度 DBS → 空白 · 双端随机生长」。在「目标与算法参数」选择全自动、快速验证、均衡优化、深度探索、精细收敛或原有手动策略。新窗口默认全自动、自动种子、通带 S22 和不限无改善重启次数。要复现时关闭自动种子，填入归档种子。要控制成本，设置安全上限或搜索时限；二者都为 0 且不限重启时可能持续运行到手动停止。历史配置缺少策略字段时沿用旧算法。详见[策略与预算](docs/algorithms.md#全自动与预设)。

**双端随机生长与分级筛选**　在手动优化的「自适应多尺度 DBS」起点菜单中选择。首图和筛选候选按 `稀疏短支节 / 宽带 / 块状 / 折叠 / 不规则团块 / 混合` 六种结构风格混合二维基元双端均衡生长，并施加连续长条软抑制；全自动及预设策略下采用三轮减半分级筛选（如 `auto` 为 `6×30 → 3×150 → 2×500` 步），界面实时显示轮次、候选序号、结构风格、本轮步数与改善百分比。普通「全随机」仍按原方式逐格抽样。起点数为 1 可直接使用首图。尚未比较完整优化后的达标率，下一步按相同预算对比全随机与多风格双端随机。

**循环粗搜与宏观调谐**　自适应多尺度 DBS 在补入新频点、成功重启和宏观改善后重建分块队列。开启「主动探索」和「空间探索」可按平台期切换至[宏观调谐](docs/algorithms.md#全自动与预设)，从端口主体向空白区域伸出支节，或同时拆除旧金属。保留孤岛、对角、锁定、直通与对称限制。既有运行不会自动切换。下一步按相同预算和采样进行多种子对照，尚未验证整轮优化收益。

**换算法续用版图**　手动优化结束并保存最佳版图后，切换到「仅贪心」等算法会选中上轮最优，保留当前目标与几何约束。若要另选起点，可在切换后重新选图。起点与约束冲突时，页面提示原因并禁用开始按钮。自适应多尺度 DBS 仍限普通平面像素。下一步在实际使用中核对旧归档和特殊结构的兼容性。

**主动探索**　单像素仍有小幅改善时也会定期切换到结构探索。支持分块回升、长路径、绕行重建、分支退让和最多 8 张差异版图。已有运行不自动切换。下一步用相同 51×50 起点、试算上限和采样做多种子对照，比较覆盖、耗时和电气达标率。尚未完成生产规模对比或全波校准。

**自适应多尺度 DBS**　手动窗口「目标与算法参数」新增严格使用起点、空间探索、通带 S22 和重启最大退让。前两项默认开启，S22 默认关闭，重启退让默认 5%。对称、直通、允许孤岛、禁止对角接触仍独立设置。未在生产规模比较达标率和耗时。下一步固定相同首图、种子、频点及试算上限，对比开关空间探索时的覆盖和电气指标。

**四种 DBS 的对称策略已接入手动窗口和归档回看。** 新建任务默认完全自由。尚未比较各策略的达标率与耗时，下一步用相同起点、采样、目标和试算上限做多种子对照。

**自定义尺寸**　先选衬底，再点主窗口或版图库全随机新建窗口中的「自定义尺寸…」。输入 Y 行数、X 列数和整数 μm 边长，核对设计区宽高、馈电和预计表大小。应用仅登记配置，选择目标、算法和起点后点击「开始」。新尺寸按普通无 BV、无固定支路处理，优先使用兼容历史最佳，缺省基线按直通要求生成直线或留缝。可另选全随机等起点。偶数行使用单像素 DBS，基线取靠近中心的一行。下表为内置尺寸。

自定义网格至少 2 行、4 列，像素 1–999 μm，设计区居中，含焊盘不得超出衬底。馈宽等于一个像素，小于 100 μm 时用 50 μm 馈线和 100 μm 焊盘，达到 100 μm 时直接接同宽焊盘。匹配内置尺寸时复用原配置。新配置保存在 `config/custom/`，基线和 PNGF 在 `output/` 中以 custom 标志隔离，结果沿用对应衬底的归档树。尺寸检查不包含制造设计规则检查。

| 衬底 | 行×列 | 像素边长 | 设计区宽×高 | 普通版起点与结果根目录 |
|---|---|---:|---:|---|
| `SiC`（原版） | [51×50](config/pixel_geometry.json) | 50 μm | 2.50×2.55 mm | `optimization_results/` |
| `SiC`（原版） | [41×40](config/pixel_geometry_41x40.json) | 50 μm | 2.00×2.05 mm | `optimization_results_41x40/`（新轮归入 `optimization_results/`） |
| `SiC`（原版） | [51×50](config/pixel_geometry_100um_51x50.json) | 100 μm | 5.00×5.10 mm | `optimization_results_100um_51x50/`（新轮归入 `optimization_results/`） |
| `2026.12.17_SiC`（双层介质） | [51×50](config/pixel_geometry_2026_12_17_SiC.json) | 50 μm | 2.50×2.55 mm | `optimization_results_2026_12_17_SiC/` |
| `2026.12.17_SiC`（双层介质） | [41×40](config/pixel_geometry_2026_12_17_SiC_41x40.json) | 50 μm | 2.00×2.05 mm | `optimization_results_2026_12_17_SiC/` |
| `2026.12.17_SiC`（双层介质） | [51×50](config/pixel_geometry_2026_12_17_SiC_100um_51x50.json) | 100 μm | 5.00×5.10 mm | `optimization_results_2026_12_17_SiC/` |

- 配置单位为 mm，行号随 y 增大。原版 `SiC`：单层 SiC 厚 100 μm（$\varepsilon_r = 9.7$，$\tan\delta = 0.001$，背面理想地），M1 厚 0.4 μm（$\sigma = 4.1\times 10^7\text{ S/m}$）。新版 `2026.12.17_SiC`（对应 ADS `SiC_IPD.subst`）：背面理想地之上依次为 50 μm SiC（$\varepsilon_r = 9.8$，$\tan\delta = 0.00028$）与 0.168 μm SiN（$\varepsilon_r = 6.45$，无损），顶层单层金属 `met_1` 厚 3 μm（$\sigma = 4.1\times 10^7\text{ S/m}$，配置元数据记录电镀各边外扩 1 μm、最小尺寸 3×3 μm、最小间距 7 μm、参考方块阻 0.007 Ω，准静态筛选保持名义固定像素网格，暂不涉及 BV/LC）。两种衬底端口均在 100×100 μm Pad 中心，参考阻抗 50 Ω；50 μm 版加一格连接块，100 μm 版直连 Pad。
- 带 BV 的起点与旧档目录追加 `_BV`。41×40 双支路和四角分别追加 `_LC`、`_LC4`。固定结构需保留模型元数据。旧 31×30、25×25 配置用于回归，桌面已停用。
- 默认目标为低通。0.5–8 GHz 要求 S11 ≤ −15 dB、S21 ≥ −1.5 dB。8–10 GHz 之间不评分。10–20 GHz 要求 S21 ≤ −20 dB，达标后继续压低阻带最高 S21。支持带通、高通、多通带及单项保护。实际目标以本轮 `manifest.json` 为准。
- 默认采样含 0.5 GHz 和 1–20 GHz 整数点，按目标及算法补点：带通与多通带自动补齐通带四分位点（25%、50%、75%），带通同时补齐通带内 0.5 GHz 半整数网格点（保证窄/宽通带内部均有采样梯度，导入旧结果或目标预设时自动补齐）。只评价实际求解频点，0 GHz 不求解。比较不同结果时核对频点、模型指纹、端口参考面及去嵌入设置。
- 共边判连通。低通默认必须直通，无 BV 带通默认禁止直通，以当前显式策略和模型约束为准。主窗口「直通约束」旁的「允许孤岛」默认勾选，沿用原评分规则。取消后禁止单格和多格浮置金属，允许两端分别接入的断开结构。固定 BV 按接触区检查接地支路，背面地不算两口间的 M1 通路。

## 本地 PNGF 实现思路和下一步

自动策略沿用匹配的 PNGF 表。以当前频率网格对每段超标平方作归一化梯形积分，积分均值占 60%，最大值占 40%。非达标最佳使用固定综合权重，搜索引导按阶段调权。端口反射功率加上超过门限余量的耗散，再转 dB 评分。实际达标和达标后排名不变。宏观阶段按通带频率间隔加权投影两端激励下的活动支路电流和欧姆损耗，不为绘制热图求逆。只标记不同端口分量间的耦合缝；近中距耦合同时安排缝隙补格与跨 1～3 格缝隙原子挖槽插指（要求保持断开并严格增加单格正对边数），远端探索先排除不可达区域，再按深度和访问次数同时生成尖端相对与 6～12 格并排平行耦合臂。当前版图偏离历史最佳时，共有支路电流仅作为选点参考。验证功率时另计固定金属和介质损耗，排除参考负载。

根据历史最佳与当前工作版图的电气表现调整搜索方向：非 legacy 宏观阶段剔除 `< max(6, N/300)` 格的微小修补，首轮 8 个分支优先续调最多 2 个上轮保留的异构 `survivor`，其余由新耦合与旧末端支路整段切除的成对算子（`parallel_trim`、`interdigitate_trim`、`remote_trim`）及纯耦合/多格拓宽拆旧/搭桥截短/扇区重构补齐；L2（半径 10）及以上开放全图旧金属边界并在每轮单像素扫描前穿插 `branch_moves`（整支截短、延长、折返、分叉、平移），同时在 L2 预留最多 2 个异构席位、L3 预留 1 个异构席位并按累计改善率 `total_gain` 评估潜力。只有严格刷新固定排名才能更新历史最佳；若平台/停滞轮次未直接刷新历史最佳，满足保护条件且取得正向调谐收益的异构新拓扑可在 25%（平台）～30%（停滞/逃逸）退让内切换为当前工作版图（`macro_hop`，旧盆地记入 `seen_basins` 防止折返，且仅在改动或降分显著时重开粗搜）。补频前回到历史最佳，直接解额外频点，四分点单独报告，中点择优入表，补频重置分数基线但保留跨轮异构 `contenders` 掩码且不重复触发早期 `probe`。仅在同一采样网格比较分值。独立检查针对检查时的版图，不能保证最终版图连续频带达标。下一步在同一 51×50 模型做长预算多种子、等预算与等耗时对照，另查损耗及全波一致性。

双端随机生长只生成掩码，复用相同尺寸和馈电的 PNGF 表。首图与多起点候选按六种几何风格混合短支节、2～4 格宽带、矩形块、L/U 折叠、邻域团块和分叉生长，并对新增像素触及的全部行列施加长直条软抑制。起点分级筛选、宏观分支局部调谐与独立重启统一通过 `PixelNetwork.fork` / `LocalNetwork` 建立共享只读 `FrequencyTable` 与频点线程池的独立网络状态（差异 ≤48 格走低秩派生并复制底层数组防止别名，差异 >48 格并行求逆一次，基准矩阵使用复对称求解以控制混合更新误差），后续局部翻转均在私有状态上做单步低秩预览与提交，避免相对于主版图反复求解上千条累计支路差异；轮次间仅保留布尔掩码，同一时刻最多驻留一个临时求解器。通过初筛后不再约束两侧面积，沿用多尺度优化流程。

原有手动策略下，宏观调谐使用独立网络，短分支使用主网络预览。单、双格阶段每 2000 次实算改善不足 0.5% 时切换，10000 次改善不足 1% 时加深重构。第 400 次先探测。候选先保护旧主体与新增支节深处，再开放局部耦合边缘，按分支自身评分调谐，仍计入全局预算。设为零退让时严格拦截差解。仅严格刷新历史最佳才提交。大尺寸远目标分段接近，单条路径最多 64 格，镜像另计。详见[专项测试](tests/test_macro_dbs.py)。

切换算法时通过归档的最佳检查点重新预览掩码，清除随机或模板起点选择。自动优化打开历史轮次时按指定版图启动，不沿用原算法的起点模式。从历史结果新开普通像素或 BV 优化窗口时，若有有效目标及配置，读取直通、孤岛、对角接触设置。后续手动换图不重复导入这些开关。界面和后台共用 `desktop.session.validate_start` 校验指定掩码与 DBS 模板，随机起点仍由各自的生成流程检查。PNGF 表和求解方式不变。

主动探索默认在精修累计接受 20 步、累计 40 次精修实算或最近 50 个接受步改善不足 3% 时插入。以历史最佳和多样性档案为候选来源，串行预览各分支相对当前主版的累计差异。临时版图不提交到主网络，仅在分支结束时提交严格刷新最佳的候选。短分支默认 5% 退让可逐轮放宽到 30%。几何约束、显式保护和总预算不变。补频后清空旧网格上的分支档案。

多尺度扫描在原有细网格表上增加移动分块、边界增删、连续路径和双端联合候选。按两端实际试算次数调整顺序，端口已连通时探索共同边界。每个候选先检查几何，再调用原 PNGF 预览。重启可有限退让，历史最佳单独保存。可选 S22 与 S11 共用上限并参与补频。每格试算次数随轮次汇总，不奖励填满空白区域。[算法、约束与归档说明](docs/algorithms.md#空间探索)。

桌面端将对称策略和实际初始翻转方式分别写入运行配置。全随机首图、多起点筛选和分块沿用初始翻转方式。共用扫描器在镜像精修收敛时判断是否解除镜像，强制模式将联合翻转与重启扰动扩展为完整镜像组，跳过受锁定影响的候选。未改变 PNGF 建表或评分模型。

**禁止对角接触**　主窗口「允许孤岛」旁的独立选项，默认关闭。勾选后逐个检查 2×2 窗口，仅禁止恰好两个对角为金属、另外两格为空的图案。保留 L 形和实心块。随机生成时先消除角点冲突，再检查孤岛、直通与固定区。导入图只检查，搜索候选在 PNGF 求解前过滤，不需要重建表。仅检查像素掩码，不覆盖实际金属偏置、最小距离或完整工艺规则。

**孤岛约束**　`SearchConfig.allow_islands` 独立于直通策略。取消勾选后，按共边识别未接到任一端口或 BV 的分量。导入图含孤岛时拒绝开始，随机起点先清除浮置分量再检查端口、直通和锁定要求，普通搜索候选在 PNGF 求解前淘汰。运行记录与最佳检查点保存策略，历史配置缺省为允许。该选项不改变物理表。

**手动建表路径**　普通版点击开始时若默认目录没有表，后台先在临时目录建表。自定义版也可先点计算起点 S 参数单独建表。用直线基线在 0.5、8、20 GHz 比较直接 MoM 和 PNGF，并对改变活动支路的单格翻转比较低秩预览与重算。最大复数 S 差均不超过 1e-8 才写入 `validation.json`、发布并进入后续计算。已有表通过 Store 检查模型指纹和数组，专用 --table 与固定结构保留原缓存要求。建表中停止须等矩阵组装结束。表容量随像素数近似平方增长，估算不含求解工作内存。

1. 几何、衬底叠层、材料、馈电和固定结构决定表的身份。单层介质走原 `VERSION` 接地平板镜像级数；双层接地介质（如 `2026.12.17_SiC` 的 50 μm SiC + 0.168 μm SiN）走独立的 `TWO_LAYER_VERSION`（解析提取顶层半空间薄层反射级数，并对剩余接地反射项施加严格 $k \to 0$ 屏蔽约束的实深度离散镜像展开，复用矩形双面积库仑积分；电感项按总非磁性介质厚度取理想地镜像）。普通版用 `Store`，固定 BV 和谐振结构走专用适配器。先核对衬底、尺寸、模型、孔位和验证标记，不能只按文件名复用。新增起点应同时准备并验证匹配的表。
2. `PixelNetwork` 按频点维护当前状态，预览局部翻转。DBS 先检查拓扑，再计算复数 S 和排名。普通扫描只提交通过保护且严格改善的试算。拒绝不改当前逆矩阵，接受后刷新观测乘积并按周期重分解。
3. 四种 DBS 共用合法性检查、无放回扫描、试算预算、检查点和线程池。普通翻转要求严格改善，重启可暂时退让。新模式在同一张细网格表上组合多格，复用 MixedState 处理同时增加和移除的支路。普通版支持指定、全随机、空白和极简留缝起点。固定 BV 与谐振结构继续使用支持它们的原有模式。
4. 多尺度初筛后由粗到细，单格停滞后试双格，再在通阻带内探测中点。补频只重算当前最佳，保存每帧的频点集合。未达标时采用 60% 均方和 40% 最差点超标平方，允许孤岛时保留浮岛惩罚。失败试算参与灵敏度统计，下一次扰动兼顾高权重格与金属边缘。各阶段共用预算，详见[参数、停止和复用规则](docs/algorithms.md)。
5. 隔离小网格用独立新建的 PixelNetwork 复算最终复数 S 参数并回读检查点。下一步固定模型、目标、起点和预算，对比多种随机种子的最终密集扫频结果、时间及峰值内存。新增策略沿用本地代码，无新增外部源码或许可证。

版图库、优化主窗口顶部与随机起点弹窗均支持按衬底（`SiC` / `2026.12.17_SiC`）筛选或切换。`2026.12.17_SiC` 的三种像素尺寸已全部完成单张随机起点生成及全域 PNGF 建表与三频点直接 MoM / 低秩翻转验证；当前限制在于准静态 PNGF 阶段仍采用名义固定网格与单侧有限厚度平板表面阻抗（未在快速网格中显式计入 `met_1` 3 μm 侧壁边缘电容、电镀 +1 μm 外扩或对角 7 μm 间距拦截，且尚未与 ADS 全波结果校准）。下一步可在 `2026.12.17_SiC` 上运行候选搜索，再导出版图考虑电镀偏置/DRC 在 ADS `SiC_IPD.subst` 下做全波对照。参考 [Sun 等的 PNGF 论文](https://doi.org/10.1038/s41467-026-69477-y) 和 [BV 模型说明](docs/BV_PEEC_model.md)。

## 数据和恢复边界

- 普通入口优先载入同尺寸近期可用的最优版，无可用记录时回退到基线。历史起点可带入目标。[目标库](design_targets/) 仅保存和导入设计目标。随机库版图不指定目标。
- 原版 `SiC` 各尺寸和结构统一保存到 `optimization_results/目标_规格说明/行×列 · 像素边长/日期时间/算法与实算规模/起点来源及编号/`；新版 `2026.12.17_SiC` 的三种尺寸统一独立保存到 `optimization_results_2026_12_17_SiC/` 下的同构树形目录及按尺寸分组的 `随机初始版图/`，不与旧版混放。目录名写明过渡带宽度和非默认门限。版图库只标注同名目标之间不同的参数，例如两侧过渡带各 0.5 GHz 或各 1 GHz。先查 `manifest.json`、`summary.json`、`目标与参数说明.md`，再看 `起始版图及S参数/`、`中间过程/`、`最优版图及S参数/best.npz` 与逐频点 CSV。候选试算数和接受步数分开记录。
- 停止保存保留已有最佳并标未完成。停止放弃只清理本轮。复用最佳或 GA 种群会创建新一轮，不能精确恢复随机数和求解器状态。版图库右键删除会在后台移到回收站，保留筛选与展开位置，优先选中同组相邻记录。删除来源会影响回溯。
- 旧窗口仍按原目录写入。结束后用 `& $py -B -m desktop.organize_tree` 预览可迁移的旧档，加 `--apply` 才执行。跳过运行中记录及随机起点。迁移前在 `output/tree_migration_*/` 保存路径表与元数据，迁移后核对最佳文件哈希。项目通过 `历史路径映射.json` 解析旧路径，外部工具须改用新路径。
- `output/` 同时存放 PNGF、基线、实验、ADS 回执及日志。保留 `tools/`、有效物理表、`optimization_results*/`、历史路径映射和起点库。清理时按用途识别文件，不能整目录清空。普通表缺失时先看 `& $py -B -m simulation.mom_global_pngf --help`。

## 验证与维护

全自动策略、多风格双端生长、三轮起点分级筛选、私有网络隔离、宏观调谐、旧 DBS、多尺度、几何约束、运行存储、桌面与会话等回归测试均已通过（其中多尺度/生长/筛选/自动与宏观调谐及桌面界面相关专项与回归共 79 项全部通过）。在 51×50、100 μm SiC 网格上连续抽样 120 张六风格双端起点均通过端口断开、无孤岛及无对角接触校验，水平/垂直最长连续金属由原版的 45～48 格压降至常规 12～29 格（个别宽带高密样本最高 34 格）；在 51×50、29 频点、2 线程下（后台存在并发满载任务竞争时）实测跨 693 格差异候选的 `PixelNetwork.fork` + 80 次单像素局部调谐（含 12 次接受）总耗时约 83.4 秒，调谐后复数 S 参数与独立重建 `PixelNetwork` 直接求解的最大绝对差为 `3.60e-13`，基准矩阵 `np.linalg.inv` 较原 `scipy.linalg.solve(..., assume_a='sym')` 单次求逆提速约 2.5 倍（矩阵差 `2.1e-17`）。5×5 临时 PNGF 验证双端预调、三轮减半筛选、连续重启、分轮补频、独立检查和归档回读。未发起新的正式生产优化，正在运行的既有进程未受干预，尚未验证生产尺寸整轮优化后的达标率及 ADS 全波一致性。

双端随机生长在 51×50、100 μm SiC 网格上抽查种子 42–61，均通过两端断开、禁止孤岛及禁止对角检查。较小侧占总金属的 44.94%～49.92%。种子 42 两侧为 486 和 482 格，匹配原有 PNGF 表指纹。5×5 隔离建表验证四起点筛选与五次试算的预算和归档。运行专项检查可用 `& $py -B -m unittest tests.test_multiscale.DualGrowthTests tests.test_multiscale_ui -q`。

本轮宏观调谐、主动探索、多尺度、空间候选、DBS、几何约束与多尺度界面共 58 项回归通过。51×50 隔离复算使用 0c7664ea 的最佳掩码、匹配的 PNGF 指纹及归档 32 个频点。单个拆旧建新候选经过 100 次实算，左上角（行 36–50、列 0–19）金属由 23 增至 70 格，总分从 833.86 降至 317.17，仍高于主版 96.26，主版未变。调谐后复数 S 与直接求解最大绝对差约 1.06e-11。这是单分支验证，未启动生产优化或全波校准。

桌面、目标导入、版图库、多尺度界面及孤岛和对角约束共 42 项回归通过。5×5 隔离测试从空白起点运行多尺度 DBS，再切到仅贪心，逐格核对首图和上轮最佳。另从已有的 51×50 普通像素和双 BV 最佳版图分别直接启动贪心，各完成 1 次 PNGF 试算。仅验证启动与交接，未做正式优化或全波验证。

[主动探索测试](tests/test_active_dbs.py) 验证持续小幅改善时主动切换、临时退让后刷新最佳、停机隔离、强制镜像、锁定与端口限制。9×9、80 μm 临时模型验证试算、归档及最佳和档案中全部版图的复数 S 复算，绝对误差容限 1e-8。合成评分验证搜索机制，不能据此推断实际滤波性能。

**多尺度空间探索**　算法与运行管理等 91 项、桌面与目标预设等 48 项回归通过。[专项测试](tests/test_spatial_dbs.py) 用种子 42 复现 51×50 的 6 格和 80 格双端起点。相同的 12 次合成评分试算中，触及左侧前 4 列的候选由 1 次增至 7 次。这只验证候选分布。另在 5×5 临时建表并进行 PNGF 试算，检查两端试算、归档覆盖计数、通带 S22 和最佳图复算，复数 S 绝对误差容限 1e-8。独立抽查 84 组几何与约束组合，1,100 个空间候选均通过对应拓扑检查。未启动正式优化或全波仿真。

**对称策略**　DBS、多尺度、界面、运行存储、孤岛与对角接触共 58 项相关测试通过。另在 51×50 禁止直通的普通像素网格上，四种 DBS 各用 10 个种子抽样，每种得到 10 张不同的非对称首图，重复同一种子可复现。仅验证首图生成，未进行该尺寸的正式优化或全波验证。

```powershell
$env:QT_QPA_PLATFORM = 'offscreen'
& $py -B -m unittest tests.test_desktop_qt.DesktopQtTests.test_multiscale_to_greedy_uses_saved_best tests.test_initial_target -q
& $py -B -m unittest tests.test_island_policy tests.test_diagonal_policy -q
# 普通纯像素 DBS 专项
& $py -B -m unittest tests.test_score_v2 tests.test_physics_maps tests.test_physics_moves tests.test_macro_ladder tests.test_growth tests.test_start_competition tests.test_auto_dbs tests.test_macro_dbs tests.test_multiscale tests.test_multiscale_moves tests.test_spatial_dbs tests.test_active_dbs tests.test_pngf_dbs_search.DBSTests.test_complex_previews_and_repeated_refresh -q
& $py -B -m unittest tests.test_growth tests.test_start_competition tests.test_auto_dbs tests.test_macro_dbs tests.test_multiscale tests.test_multiscale_moves tests.test_multiscale_ui tests.test_spatial_dbs tests.test_active_dbs -q
& $py -B -m unittest tests.test_custom_size tests.test_experiment_profiles -q
& $py -B -m unittest tests.test_pngf_dbs_search tests.test_library_view tests.test_run_storage -q
& $py -B -m unittest discover -s tests -q
Remove-Item Env:QT_QPA_PLATFORM
```

**2026-12-26 禁止对角接触**　已接入手动与自动优化、归档及回看。[对角接触测试](tests/test_diagonal_policy.py) 等 22 项回归通过。另验证 40 张 51×50 对称随机起点和 6 种算法的 5×5 隔离试算，未启动正式优化。下一步在同模型及预算下比较约束前后的合法候选比例和性能。

**2026-12-26 允许孤岛**　手动与自动窗口均提供开关，运行中锁定。新增 [孤岛策略测试](tests/test_island_policy.py)。两组相关回归分别通过 65 项与 17 项，含重复的 4 项专项测试。用 51×50 网格验证了无孤岛的对称随机起点，5×5 隔离试算覆盖多尺度 DBS、自适应多目标、论文式 GA、直接遗传、NSGA-II 和 MAP-Elites。禁用时以上六种算法的已接受快照及最佳版图均为零浮置岛。未做生产规模优化，下一步比较相同起点和预算下的可行候选比例与通带表现。

**2026-12-26 多尺度 DBS**　四种 DBS 共用扫描引擎。新增普通像素多尺度入口、三项独立参数、阶段记录与补频重算。全量回归 332 项通过。7×6 带通窗口联调实算 450 次，完成补频、重启和版图库回读，已收敛但采样未达标。人工构造的双格陷阱可由联合翻转改善，详见[实施与测试记录](docs/superpowers/plans/2026-12-26-multiscale-dbs.md)。尚未执行生产尺寸对照实验，未验证带通达标率或 ADS 一致性。

[自定义尺寸、双层衬底和版图库维护记录](docs/maintenance_2026-12-24_to_26.md) · [整理前完整记录](docs/README_history_2026-12-24.md) · [更早的 README](docs/README_history_2026-12-01.md) · [早期实验](docs/experiment_history_2026-11-17.md) · [退役代码](docs/archive/)
