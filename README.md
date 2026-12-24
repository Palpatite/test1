# test1 · 像素化微带滤波器逆向设计

用二维金属网格设计 SiC 基板上的 M1 滤波器。桌面端负责起点、目标、实时对比和结果回溯。自研准静态 MoM/PEEC 与 PNGF 用于快速筛选，**尚未完成 ADS 全波校准**。

**接手顺序**　先读 [AGENTS.md](AGENTS.md)，再按下表找入口。修改前查看 `git status --short`，保留工作区已有改动。逐文件职责见 [当前代码清单](docs/code_index.md)。

## 快速启动

在工程根目录用 PowerShell 运行。当前机器使用 Python 3.13.9。其他环境安装 [桌面依赖](requirements-desktop.txt)，其中包含 [计算依赖](requirements.txt)。本地解释器和预计算表不随 Git 分发。

```powershell
$py = '.\tools\python313\tools\python.exe'
# 版图库，按目标、尺寸和时间查看最优版及随机起点
& $py -B -m desktop.library
# 手动优化窗口，省略 --geometry 使用默认 51×50、50 μm
& $py -B -m desktop.launcher --geometry config/pixel_geometry_41x40.json
# 直接打开两阶段 DBS，原版用 --algorithm dbs
& $py -B -m desktop.app --algorithm dbs_two_stage
```

上述入口等待点击「开始」。维护和测试时不要附加 `--start`。启动错误查看 `output/startup/`。既有窗口不会热加载代码，保留正在运行的窗口，需要验证新版时另开。

## 当前代码清单

[按目录查看所有代码、测试与配置文件的职责](docs/code_index.md)。新增、删除、移动文件或改变职责时同步更新索引及这里的入口和命令。

| 要做的事 | 先读这些文件 |
|---|---|
| 版图库、起点、回看和 ADS 曲线 | [library.py](desktop/library.py) · [archive.py](desktop/archive.py) · [profiles.py](desktop/profiles.py) · [random_start.py](desktop/random_start.py) · [plots.py](desktop/plots.py) |
| 运行控制、目标和参数 | [app.py](desktop/app.py) · [target_editor.py](desktop/target_editor.py) · [presets.py](desktop/presets.py) |
| 模型识别、后台任务、暂停和停止 | [model_selection.py](desktop/model_selection.py) · [worker.py](desktop/worker.py) · [session.py](desktop/session.py) |
| 几何、馈点、基线绘图 | [pixel_design.py](geometry/pixel_design.py) · [mom_layout.py](geometry/mom_layout.py) · [plot_actual_copper.py](picture/plot_actual_copper.py) |
| 频带、评分、连通约束 | [filter_target.py](optimization/filter_target.py) · [objective.py](optimization/objective.py) · [pixel_topology.py](optimization/pixel_topology.py) |
| 搜索分派及两种论文算法 | [mom_search.py](optimization/mom_search.py) · [pngf_dbs_search.py](optimization/pngf_dbs_search.py) · [paper_ga.py](optimization/paper_ga.py) |
| 物理表、低秩更新、直接复算 | [mom_global_pngf.py](simulation/mom_global_pngf.py) · [mom_pixel_updates.py](optimization/mom_pixel_updates.py) · [validate_model.py](simulation/validate_model.py) |
| 固定 BV、双支路、四角 | [positioned_bv_model.py](simulation/positioned_bv_model.py) · [hybrid_search_model.py](simulation/hybrid_search_model.py) · [corner_search_model.py](simulation/corner_search_model.py) |
| 文件导出、命名及历史路径 | [result_files.py](desktop/result_files.py) · [run_storage.py](desktop/run_storage.py) · [organize_tree.py](desktop/organize_tree.py) |

调用顺序为 `MainWindow → SearchWorker → run_task → search_mom / model.search → search → assess`。Qt 交互放在 `desktop/`。计算、评分和优化保持独立于 Qt。改变搜索模式时同时检查配置、界面联动、模型限制、结果命名和回看。

## 当前状态与限制

| 行×列 | 像素边长 | 设计区宽×高 | 普通版起点与旧档目录 |
|---|---:|---:|---|
| [51×50](config/pixel_geometry.json) | 50 μm | 2.50×2.55 mm | `optimization_results/` |
| [41×40](config/pixel_geometry_41x40.json) | 50 μm | 2.00×2.05 mm | `optimization_results_41x40/` |
| [51×50](config/pixel_geometry_100um_51x50.json) | 100 μm | 5.00×5.10 mm | `optimization_results_100um_51x50/` |

- 配置单位为 mm，行号随 y 增大。SiC 厚 100 μm，介电常数 9.7，损耗角正切 0.001，背面为理想地。M1 厚 0.4 μm，电导率 4.1×10⁷ S/m。端口在 100×100 μm Pad 中心，参考阻抗 50 Ω。50 μm 版加一格连接块，100 μm 版直连 Pad。
- 带 BV 的起点与旧档目录追加 `_BV`。41×40 双支路和四角分别追加 `_LC`、`_LC4`。固定结构需保留模型元数据。旧 31×30、25×25 配置用于回归，桌面已停用。
- 默认目标为低通。0.5–8 GHz 要求 S11 ≤ −15 dB、S21 ≥ −1.5 dB。8–10 GHz 之间不评分。10–20 GHz 要求 S21 ≤ −20 dB，达标后继续压低阻带最高 S21。支持带通、高通、多通带及单项保护。实际目标以本轮 `manifest.json` 为准。
- 默认采样含 0.5 GHz 和 1–20 GHz 整数点，按目标及算法补点。只评价实际求解频点，0 GHz 不求解。比较不同结果时核对频点、模型指纹、端口参考面及去嵌入设置。
- 共边判连通。低通默认必须直通，无 BV 带通默认禁止直通，以当前显式策略和模型约束为准。允许浮岛并计惩罚。固定 BV 按接触区检查接地支路，背面地不算两口间的 M1 通路。

## 本地 PNGF 实现思路和下一步

1. 几何、材料、馈电和固定结构决定表的身份。普通版用 `Store`，固定 BV 和谐振结构走专用适配器。先核对尺寸、模型、孔位和验证标记，不能只按文件名复用。新增起点应同时准备并验证匹配的表。
2. `PixelNetwork` 按频点维护当前状态，预览局部翻转。DBS 先检查拓扑，再计算复数 S 和排名。只有通过保护且严格改善才提交。拒绝不改当前逆矩阵，接受后刷新观测乘积并按周期重分解。
3. 原版 `dbs` 每次接受后重新无放回随机扫描，同一版图完整扫描无改善即停止。对称起点与固定结构兼容时自动上下成组。项目扩展 `dbs_two_stage` 在对称收敛后继续单像素 DBS，共用预算与保护底线。不满足对称条件时直接单像素。上限 0 表示不限。
4. 两种 DBS 都支持指定、全随机、空白和极简起点，固定谐振结构使用指定版图。空白保留两端接触格，极简沿中心行等长延伸并留两格，含 BV 时另接支线。种子影响扫描顺序及随机抽样。论文式 GA 使用种群和代数，保留其他手动算法及自适应入口。

版图库按记录中的衬底材料筛选，当前只有 SiC。新衬底需单独配置材料、建表和验证。筛选结论限于当前模型和采样。下一步可固定起点、种子和目标比较两种 DBS，再对候选做独立细网格与 ADS 对照。参考 [Sun 等的 PNGF 论文](https://doi.org/10.1038/s41467-026-69477-y) 和 [BV 模型说明](docs/BV_PEEC_model.md)。

## 数据和恢复边界

- 普通入口优先载入同尺寸近期可用的最优版，无可用记录时回退到基线。历史起点可带入目标。[目标库](design_targets/) 仅保存和导入设计目标。随机库版图不指定目标。
- 各尺寸和结构统一保存到 `optimization_results/目标_规格说明/行×列 · 像素边长/日期时间/算法与实算规模/起点来源及编号/`。目录名写明过渡带宽度和非默认门限。版图库只标注同名目标之间不同的参数，例如两侧过渡带各 0.5 GHz 或各 1 GHz。先查 `manifest.json`、`summary.json`、`目标与参数说明.md`，再看 `起始版图及S参数/`、`中间过程/`、`最优版图及S参数/best.npz` 与逐频点 CSV。候选试算数和接受步数分开记录。
- 停止保存保留已有最佳并标未完成。停止放弃只清理本轮。复用最佳或 GA 种群会创建新一轮，不能精确恢复随机数和求解器状态。版图库右键删除会在后台移到回收站，保留筛选与展开位置，优先选中同组相邻记录。删除来源会影响回溯。
- 旧窗口仍按原目录写入。结束后用 `& $py -B -m desktop.organize_tree` 预览可迁移的旧档，加 `--apply` 才执行。跳过运行中记录及随机起点。迁移前在 `output/tree_migration_*/` 保存路径表与元数据，迁移后核对最佳文件哈希。项目通过 `历史路径映射.json` 解析旧路径，外部工具须改用新路径。
- `output/` 同时存放 PNGF、基线、实验、ADS 回执及日志。保留 `tools/`、有效物理表、`optimization_results*/`、历史路径映射和起点库。清理时按用途识别文件，不能整目录清空。普通表缺失时先看 `& $py -B -m simulation.mom_global_pngf --help`。

## 验证与维护

```powershell
$env:QT_QPA_PLATFORM = 'offscreen'
& $py -B -m unittest tests.test_pngf_dbs_search tests.test_library_view tests.test_run_storage -q
& $py -B -m unittest discover -s tests -q
Remove-Item Env:QT_QPA_PLATFORM
```

**2026-12-24 整理**　版图库和随机起点共用在用尺寸清单，预设与随机起点共用拓扑构造。移出可重建的项目字节码、无诊断内容的旧启动日志、历史建表队列日志及一次性修改脚本。恢复清单位于 `output/maintenance_archive_20261224/inventory.csv`，备份按相对路径追加 `.bak`。

**2026-12-24 版图库**　已将 51 轮的目标编号换成规格说明，逐一核对最优文件与旧路径。读回 51 轮和 56 张随机起点，双支路和四角模型缓存检查通过。版图库、存储、停止与放弃、桌面会话、目标、BV 和 DBS 等 11 个模块共 88 项回归通过，索引提速后复测 25 项通过。改名后 33 项相关测试通过。未启动正式优化。下一步在旧版 51×50 任务结束后复查待迁移清单。

[整理前完整记录](docs/README_history_2026-12-24.md) · [更早的 README](docs/README_history_2026-12-01.md) · [早期实验](docs/experiment_history_2026-11-17.md) · [退役代码](docs/archive/)
