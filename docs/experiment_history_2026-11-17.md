# test1：微带低通滤波器设计基线

## 当前进度（2026-11-15）

**当前阶段：已有实际尺寸初步三维 Yee 模型、端口候选与 58 列通过数值残差筛选的代数响应；完整格林函数、物理归一化及端口和边界验证尚未完成。** 已有 SiC 探索性仿真；当前像素图并非优化结果，后续以目录记录为准。

### 已完成并验证

1. 确定首版设计目标：0.5–5.8 GHz 通带 S11 ≤ −15 dB、S21 ≥ −1.5 dB；8–12 GHz 暂定 S21 ≤ −20 dB。是否可在当前尺寸下满足尚未验证。
2. 定义 50 列 × 51 行、每格 80 μm 的像素阵列；两端各连接一个 80 × 80 μm 方块，再各接一个居中的 100 × 100 μm 馈电块。配置、像素坐标和图像已保存；当前优化区矩阵为 15 行 × 50 列金属直通线，共 750 个金属像素，不包含区外馈电块。
3. 实现像素矩阵导出、像素组翻转、S 参数频点评分及当前版图绘制。评分函数和翻转函数已做基础测试，但它们还没有组成自动优化闭环。
4. 搭建工程内 Python 3.13 和 openEMS 0.37.0 环境，成功运行 openEMS 自带平行板波导示例。这验证了示例能运行，不能证明本工程微带结构或端口设置正确。
5. 实现独立的阶梯阻抗传输线基线并运行；它是无损准 TEM 近似，不是当前像素版图的全波仿真结果。
6. 已按 SiC（εr=9.7、厚 100 μm）、80 μm 连接块和 100 μm 馈电块运行一次探索性双端口 FDTD：时域能量达到 −50 dB 阈值，28221 步、约 287.5 秒。介质无损、金属为零厚度 PEC、底面为假设的理想地；M1 厚度和损耗正切尚未用于该求解。
7. 实现 `optimization/pngf_core.py`：对调用方提供的线性系统预计算优化区与观测响应，求解二进制约束，并支持 Woodbury 行更新。随机复数小矩阵测试覆盖双激励、空/满金属、单/多位置翻转，与同一线性系统的直接约束求解一致；这不是 SiC 电磁验证。作者公开源码已下载到 `tools/author_pngf/`，尚未编译或运行。
8. 新增自主二维标量波验证：12 × 10 网格、16 个可切换零场自由度、两个激励，执行 20 次随机翻转；PNGF 与全域直接求解的观测量最大绝对差约 6.96×10⁻¹⁶，低秩更新与重新求解差约 1.39×10⁻¹⁶，5 项测试通过。此结果不是 Maxwell 电磁仿真、S 参数或速度指标。
9. 参考作者 PNGF + DBS 流程，自行实现候选组随机无放回尝试、改善则接受、接受后重新抽样、一轮无改善停止；二维标量小模型与直接求解及全部单次翻转结果对照通过。7 项测试通过；这不是滤波器优化结果。
10. 新增三维矢量 curl-curl 玩具模型：4 × 4 × 3 周期网格、144 个场自由度、两个激励和 4 个可约束切向分量。四种掩码下，PNGF 与同一矩阵直接求解的观测量最大绝对差约 1.46×10⁻¹⁵，低秩更新最大绝对差约 5.70×10⁻¹⁵；目前 8 项测试通过。这只验证所构造离散系统的代数一致性，不验证实际三维电磁物理或端口。
11. 已建立真实 50 × 51 像素区的平面 Yee 边映射：每像素 3 × 3 单元时共 46203 个切向自由度，每像素关联 24 条边；相邻像素共享边按任一像素为金属的规则保持约束。实际初始图案对应 13695 条激活边；10 项测试通过。这是几何映射，尚不是数值格林函数。
12. 实现磁盘分批预计算基础模块：对调用方提供的线性求解器按列批量计算投影矩阵，写入磁盘并以模型指纹检查断点续算。小规模复数系统的中断恢复与直接求逆结果一致；共 11 项测试通过。它尚未连接实际 Maxwell 求解器。
13. 安装工程内 CuPy 和 CUDA 运行库，并在 RTX 3050 上以批大小 2 求解 32 阶合成复数矩阵；分批结果与 CPU 直接计算最大绝对差约 1.39×10⁻¹⁷。此测试不包含真实 Maxwell 矩阵或真实 PNGF，不证明可用当前显存求解器件。
14. 使用 SciPy 稀疏矩阵建立三维矩形网格的顶点—边、边—面有向关联矩阵；测试离散 curl(grad)=0 及设计平面共享边编号一致。共 13 项测试通过。关联矩阵只是 Yee 拓扑，尚无材料/网格度量、吸收边界或 Maxwell 求解，不能作为实际格林函数。
15. 构建均匀矩形 Yee 网格下的 SI 单位封闭 PEC 腔体 curl-curl 稀疏算子，包含 z 向分层介电值与切向 PEC 消元；均匀腔的离散模态与解析离散本征值对照通过，全部 15 项测试通过。创建一个 SiC/空气封闭腔试算：像素尺寸 80 μm、SiC 厚 100 μm、εr=9.7、5.8 GHz，4 × 4 像素、每像素一个 Yee 面；分批求出 40 × 40 的腔体响应矩阵，单像素 PEC 约束的 PNGF 与该腔体直接求解最大绝对差约 1.58×10⁻¹⁴。文件在 `output/sic_cavity_pilot/`。这只是小腔体试算，PEC 外壁、无限宽分层、无馈线、端口或 PML，与真实器件环境不同，**不是实际模型的格林函数**。
16. 已建立非均匀网格、逐单元介电材料和局部 PEC 金属片的稀疏 Yee 算子；与均匀分层算子及局部 PEC 消元测试一致。当前 14 × 10 mm 基板、像素 3 × 3 细分、2 mm 暂定空气余量和每侧 1 mm/至少 8 网格单元吸收区的计划网格为 204 × 194 × 26，PEC 消元前 3187200 个三维边自由度；此计划的网格与开放边界尚未收敛验证。
17. 按包含馈电块边界的非均匀网格建立设计面映射：47106 条候选边，其中 8 条暂定与固定馈线共享，需保持 PEC，故候选变化自由度暂估 47098；complex128 单个稠密矩阵（未扣固定边）约 33.07 GiB。原 46203 是不包含馈电尺寸细分的均匀网格估算，不能用于当前非均匀计划。当前全部 19 项测试通过；尚未建立目标器件的三维响应或格林函数。
18. 新增非均匀 Yee 稀疏算子与当前器件输入准备：按网格生成有限 14 × 10 mm、100 μm 厚 SiC 材料体素，以及假设理想地板、两个 80 μm 连接块和两个 100 μm 馈电块的固定 PEC 矩形；记录两端口候选位置和输入指纹。测试确认有限 SiC 与周边空气分布，并且非均匀算子在均匀分层条件下与既有腔体算子一致；20 项测试通过。输出为 `output/device_model_inputs/`，仅为材料和几何输入，不是实际 Green 矩阵。
19. 增加频域坐标拉伸产生的各向异性吸收层候选系数，及非均匀 Yee 算子相应对角材料权重。在单一 10 GHz、理想侧壁均匀波导测试中，短吸收层模型与更长数值参考的场向量相对差约 5.19×10⁻⁵；相同短域 PEC 末端约为 34.4（该频点/结构的谐振敏感性使差异很大）。这只是对该案例的相对比较，参考模型自身有限，尚不能证明实际 SiC 器件 PML 或多频收敛。当前共 23 项测试通过，实际格林函数尚未生成。
20. 新增无显式全域矩阵的 Yee 算子作用，实现与稀疏装配算子的小网格对照，包含非均匀网格、各向异性吸收层系数和内部 PEC 片。额外在 RTX 3050 上对小型网格比较 GPU 算子与 CPU 稀疏矩阵，场向量作用的相对差约 1.82×10⁻¹⁶。它尚未求解当前器件，也没有端口或实际 Green 矩阵。
21. 新增 CPU/GPU GMRES 和可选 Jacobi 预条件器；104 个自由度的小型 GPU 模型相对残差约 3.85×10⁻¹⁰、与 CPU 稀疏直接解的相对差约 6.37×10⁻¹⁰；25 项测试通过。该结果不证明百万自由度实际模型能在当前内存或可接受时间内收敛。
22. 新增集总端口候选加载与电压波归一化的代数实现；初步检查匹配和互易性。在当前器件初步网格中，两端端口路径各包含 4 条 z 向 Yee 边，固定 PEC 消元后暂定 2924460 个自由度；设计面到三维自由度的索引已关联，47098 个可变、8 个馈线共边固定。索引和端口物理模型仍需校准。
23. 在 5.8 GHz、4 × 4 像素、无损 SiC 和 PEC 外壁的小型双端口腔中，将端口加载、Green 预计算和单像素约束连接：PNGF 与相同系统直接求解的复数 S 矩阵最大绝对差约 1.68×10⁻¹³，互易误差约 1.48×10⁻¹⁷，幺正性误差约 6.00×10⁻¹⁵。该数值案例边界与真实器件不同，且尚未与 openEMS 端口校准，不能当作实际器件 S 参数或格林函数。目前全部 29 项测试通过。
24. 已在 GPU 上对当前实际尺寸初步网格执行一次无显式矩阵算子作用（2924460 个 PEC 消元后自由度，5.8 GHz），输出有限；这不是线性求解或格林函数。随后对第一个设计自由度施加单位代数激励，GMRES + Jacobi 在 32 次迭代后的真实相对残差约 0.673，增加到 256 次、restart=16 后仍约 0.664，未达到 1e-4；没有保存无效的 Green 列。诊断为 `output/device_model_inputs/column_probe_status.json`。下一步需改进预条件和求解方法，继续核查端口与 PML；当前不能启动完整列队并声称可靠结果。
25. 增加 BiCGSTAB 及真实残差复核，小模型与直接求解一致；在当前实际网格的同一列上使用 Jacobi、256 次迭代，真实相对残差约 0.636，仍未达到 1e-4，未保存 Green 列。诊断文件 `output/device_model_inputs/column_probe_bicgstab_256.json`。这说明仅换迭代算法尚未解决条件问题，需开发更强预条件器并检查电磁离散和边界。
26. 新增 PEC 约束下的梯度子空间校正，标量内部方程以固定步数加权 Jacobi 近似；梯度的伴随关系、curl(grad)=0 及小模型解与直接求解的比较通过，共 31 项测试通过。当前实际网格首列试算：64 步、restart 8 的真实相对残差约 0.002352；256 步、restart 16 约 0.0004919，均未达到 1e-4，未保存 Green 列。继续尝试更长迭代；该预条件器尚不保证其他源或频点收敛。
27. 当前完整网格在 5.8 GHz、暂定 PML 和候选 50 Ω 端口下，以单位代数右端对第一个设计边计算出一列 47098 元素的响应：GPU 梯度预条件 GMRES，restart 32、最大 1024 步，实际残差 9.57×10⁻⁵，耗时约 401 秒。结果在 `output/device_model_inputs/green_column_probe_gradient-gmres_1024.npy`，状态在 `column_probe_gradient-gmres_1024.json`。它是初步代数 Green 列，不是归一化物理格林函数、完整矩阵或经过端口/PML/网格验证的器件结果。
28. 计算相邻第二列：真实相对残差约 9.59×10⁻⁵，耗时约 404 秒，结果与元数据以 `green_column_00001_gradient-gmres_1024.npy`、`column_00001_gradient-gmres_1024.json` 保存。对唯一一组交叉项，两个方向相对差约 3.02×10⁻¹⁰（绝对差约 1.50×10⁻¹²），记录在 `green_reciprocity_0_1.json`。这只是一个互易项，不能证明整矩阵或实际物理模型的准确性；首列计算早于源码指纹记录。全部 32 项测试通过。
29. 对当前实际直通条形金属、候选 PML 与集总端口，尝试 Port 1 激励的 FDFD 解，以便对照先前 openEMS。1024 步梯度预条件 GMRES 后真实相对残差约 0.01996，未达到 10⁻⁴，因而没有输出 S 参数或声称完成对照。诊断位于 `output/device_model_inputs/straight_port_validation.json`；当前需要改进针对端口源的预条件/求解方法。
30. 建立梯度校正的分层图预条件候选：采用分块常数插值、转置限制和 Galerkin 粗算子，小模型检验粗细层代数一致和残差改善。实际直通线端口源在 256 步、restart=16 下真实残差约 0.03804，1024 步约 0.02533，均未达 10⁻⁴，因而仍未获得可比较的实际端口 S 参数。
31. 使用多层预条件在相同 5.8 GHz 初步设备模型上重算第 0 列：达到真实残差约 9.71×10⁻⁵，耗时约 249 秒；与之前梯度-Jacobi 方法计算的同一列相对 L2 差约 5.71×10⁻⁷（最大绝对差约 3.79×10⁻¹⁰）。两者共用同一暂定离散算子，不能作为独立物理验证；不同列、频率及端口源的收敛表现仍未保证。所有 34 项测试通过。
32. 检验两种额外预条件：固定 PEC 边连通分量构造浮置导体等势模式，及分别对三个 Yee 电场分量进行辅助图校正；小模型直接求解对照通过。实际直通线端口源同为 256 步、restart=16 时：原多层梯度校正残差 0.03804；增加导体模式为 0.05879，增加分量校正为 0.1416，均未达到 10⁻⁴ 且未改善当前案例。分别记录在 `straight_port_validation_multigrid_conductors_256.json` 与 `straight_port_validation_multigrid_vector_256.json`；这些实验方案不能宣称解决端口源收敛。全部 36 项测试通过。
33. 进一步将浮置导体粗空间校正改为先于梯度校正进行，256 步、restart=16 的端口源真实残差约 0.05829，仍未改善基准的 0.03804；没有输出 S 参数。小模型 PEC 约束和粗空间解检查通过，全部 36 项测试通过。不同校正顺序不会消除当前求解器不收敛问题。
34. 实现有限历史方向的 GCR，并在小模型与直接求解对照；实际端口源 history=8、256 步残差约 0.03192，未达 10⁻⁴。随后以多层标量方程将浮置导体电势模式向介质内延伸，小模型中检查了该模式的内部散度残差降低；实际端口源 8 次延伸、256 步残差约 0.05191，亦未达阈值且未优于原多层梯度基准 0.03804。未输出 S 参数，全部 36 项测试通过。

**GPU 与分块**：检测到 NVIDIA RTX 3050 Laptop GPU，显存 4 GiB；当前非均匀网格 47098 个可变自由度的完整稠密复数矩阵单个约占 16.5 GiB（complex64）或 33.1 GiB（complex128），不含因子和工作区。用户允许分批排队：预计算可按激励列分批求解和落盘，但分批不消除完整矩阵存储、反演或更新的资源成本，须评估内存、磁盘和数值精度。CuPy 和 CUDA 线性代数依赖已在工程内安装，GPU 小矩阵求解与分批计算通过；稠密 GPU 适配器仅用于小模型，矩阵无关的 Yee 算子已用于实际尺寸试算，尚无完整实际 PNGF。

当前仿真文件位于 `output/sic_openems/`：`s_parameters.csv` 为复数和 dB 数据，`s_parameters.png` 为曲线，`run.log` 为日志，`model.xml` 为模型，`run_summary.json` 和 `geometry_config.json` 为参数及计时。采样点 0.5 GHz：S11≈−9.72 dB、S21≈−0.54 dB；5.777 GHz：S11≈−0.50 dB、S21≈−9.59 dB；8.017 GHz：S21≈−8.85 dB；12 GHz：S21≈−0.60 dB。结果尚未经过网格、端口、边界或 ADS 验证；单端口激励下频点功率和最大约 1.0124，偏离无源功率约束，需排查数值与端口问题，不能用于性能定论。

结果曲线由 `simulation/plot_s_parameters.py` 根据当前 CSV 生成；图中的虚线为目标阈值，不代表已达标。旧 `output/first_openems/` 等历史输出的清理命令被自动安全审核拦截，文件仍在，不应当作当前结果。

### 尚未完成

- SiC/M1 模型已有探索性仿真；目标滤波器的可信全波 S 参数、网格及边界收敛、端口验证与 ADS 对照尚未完成。
- 80 μm 连接块与 100 μm 馈电块的端口建模与匹配验证；50 Ω 仅为参考阻抗。
- PNGF 和 DBS 还未接入实际尺寸模型；SiC 小腔 Maxwell 原型、实际尺寸自由度映射和部分矩阵列已经实现，但完整端口响应预计算、滤波器自动优化闭环和结果尚未实现，尚无实际优化迭代速度实测。

### 后续步骤

1. **微带直通线仿真**：搭建基板、地板、两端馈线和端口，输出复数 S 参数及耗时；首先评估短窄馈线是否适合端口激励与提取。
2. **交叉验证**：比较相同材料、几何和端口参考面的脚本与 ADS 直通线结果；开展网格和边界收敛检查，记录差异。
3. **接入像素版图**：将现有矩阵转换为金属几何，并验证直通线及少量人工修改的像素结构；确认金属连接、输出坐标和 S 参数。
4. **建立优化闭环**：连接目标函数与求解器，先对分组像素做少量 DBS 翻转，记录每次候选、耗时和最优结果；再视成本细化到单像素。
5. **探索论文加速方法**：先在小规模问题验证 PNGF 与低秩更新，并与完整求解结果比较；测量内存后再判断扩展到当前 2550 像素的可行性。
6. **最终独立验证**：密集扫频、网格收敛并在 ADS 中复画，输出图案、坐标和两套 S 参数比较，依据最差频点判断是否达标。

工程进展、验证结果和下一步在每次相关工作后同步更新本节；README 不会自动监视文件或仿真状态。

## PNGF 适配方案与关键问题（部分实现）

openEMS 与 ADS 对某个结构对照通过，只说明该结构在所比较条件下的结果可接受；一次普通仿真的 S 参数不是 PNGF，也不能直接复用于任意像素图案。PNGF 需要预计算固定环境对优化区等效电流的响应，以及由优化区到端口的响应。对每个优化频率都需要相应的数据；一次预计算阶段可能包含多个激励或求解。

**固定内容与复用范围**：基板、地板、优化区外的固定馈线、端口、参考面、边界、离散网格及频点是预计算定义的一部分；像素区内的金属图案可在预设范围内改变。固定环境或相关离散设置改变时，应重新检查预计算是否有效，通常需要重建。

### 预计算路线

- **自主实现、参考作者流程**：从离散 Maxwell 方程构建固定环境与激励、提取优化区及端口响应，再用现有矩阵核心求解；openEMS 用于独立验证。现已完成封闭小型 Maxwell 模型的代数验证，以及实际尺寸模型的部分筛选响应；实际完整 PNGF 尚未完成。
- **预计算路线待验证**：研究自主 FDFD 矩阵求解或 FDTD 激励与采样；后者需要确认 openEMS 是否能取得所需自由度响应，不能假定一次 S 参数计算即可提供 PNGF。

### 必须解决的问题

1. **模型一致性**：统一基板、地板、固定馈线、激励、参考阻抗和参考面；分别做网格及边界收敛。FDFD 与 FDTD 离散方式不同，即使都正确也不必逐位相同。
2. **响应数据与双端口**：定义像素与电磁自由度的对应关系，获取优化区内部及端口相关响应；验证两个端口激励下的 S 参数及参考面处理。
3. **PNGF 正确性**：先不使用低秩更新，对直通线、增加或移除金属块等多个小图案分别与完整全波计算比较 S 参数幅度与相位。同一离散系统可检查数值误差；不同求解器应检查各自收敛并分析差异。
4. **低秩更新正确性**：同一翻转图案分别通过低秩更新和重新求解 PNGF 方程计算，比较结果；定期与完整全波求解交叉验证，再连接 DBS 和目标函数。
5. **时间与内存**：从小模型、少量频点开始，分别记录预计算耗时、矩阵存储、峰值内存、每次候选评估和接受后的更新时间。一个像素包含多个电磁自由度；完整 50 × 51 阵列是否可运行、速度如何，尚未实测。
6. **模型适用边界**：初期模型的 PEC、金属厚度、介质与导体损耗、端口定义和辐射边界应明确记录；之后再与 ADS 使用一致参数比较，不把理想模型的结果当成加工实测。

实施顺序：自主构建小规模 Maxwell 模型与双端口电磁数据 → 验证 PNGF 和低秩更新 → 接入 DBS → 测量资源后逐步扩展到当前阵列，并对候选进行 openEMS/ADS 对照。实际像素全波优化尚未实现。

## 本地 PNGF 实现思路

本节在每次实现方式、数据流或验证结果变化时同步维护；README 本身不会自动监控工程。实现参考 `tools/author_pngf/pngf-opt/README.md` 的流程，工程的 Python 代码自行编写；作者仓库采用 AGPL-3.0，若后续复制或改编源码须遵守其许可。

1. **固定环境输入**：离散系统 A 描述固定环境，B 把优化区等效源放入系统，激励 b 表示输入，观测算子 O 提取所需输出。当前由测试模型自行构造，不是 SiC 电磁矩阵。
2. **预计算**：对多个右端联合求解 A，构造优化区之间的响应 G、优化区的入射响应、优化区到观测量的响应和固定环境观测量；实现位于 `optimization/pngf_core.py`，不显式计算 A 的完整逆。
3. **候选图案**：二进制掩码选中零场约束自由度，求解降阶方程得到等效源和观测量；当前二维验证中，一个标量节点对应一个可切换约束，并非真实 Yee 像素到多个切向分量的映射。
4. **局部更新**：只更新改变的约束行，使用 Woodbury 公式更新已有逆；当前实现为稠密矩阵，尚未针对内存或病态矩阵进行工程级优化。
5. **独立直接求解检查**：`simulation/scalar_pngf_demo.py` 自建二维标量 Helmholtz 有限差分矩阵、固定零外边界与阻尼；直接求解通过移除固定节点实现，与 PNGF 结果和更新结果比较。输出 `output/pngf_scalar_verification.json`，测试命令 `python -m unittest discover -s tests -v`。
6. **后续实现边界**：需构建三维矢量 Maxwell/Yee 离散、SiC 与空气及理想地、吸收边界、M1 像素到切向电场自由度映射、两端激励与 S 参数归一化；然后做直接求解和网格收敛、再对照 openEMS/ADS。材料损耗与有限导电率需要另行建模。标量观测值不是 S 参数，人工二维结果不能用于滤波器性能判断。
7. **DBS 实现**：`optimization/pngf_dbs.py` 对非重叠自由度分组随机抽样翻转，目标改善才接受；每次接受后重新随机抽样，全部组均不能改善则停止。测试以二维标量模型为目标，并验证最终所有单次翻转均不改善。当前每个候选均构造更新后的稠密逆，未实现作者只对候选目标进行快速评估的 R/S 缓存技巧，不具备论文报告的速度或线性复杂度；共享 Yee 边的像素映射仍待实现。
8. **三维矢量算子验证**：`simulation/vector_maxwell_demo.py` 用三维周期前向差分构造矢量 curl-curl 和复介电项；二维分层介电值仅为无量纲玩具设置。两个可切换位置各约束两个切向分量，对比完整自由节点求解、PNGF 和低秩更新。它使用同位网格、周期边界和人为阻尼，没有 Yee 交错网格、SiC 实际尺度、PEC 地板、PML、物理端口或 S 参数；不能作为器件仿真。输出 `output/pngf_vector_verification.json`。
9. **实际像素共享边**：`geometry/yee_pixel_map.py` 根据当前 50 列 × 51 行配置生成像素到切向 Ex/Ey 边编号的映射；共享边按相邻像素状态逻辑或决定约束，输出 `output/yee_mapping/` 的映射、初始状态和稠密存储估算。默认每个像素各方向细分 3 格，仍需建立三维 Yee 算子、PML、等效源归一化及端口响应，才能构成真实格林函数。
10. **分批与恢复**：`optimization/batched_green.py` 接收外部线性求解函数和选取自由度，分批构造单位激励，将投影矩阵写入 `.npy` 内存映射文件，每批写入后更新断点；调用方必须提供覆盖模型、频率、边界、材料及源归一化的可靠指纹。模型不符拒绝恢复。当前仅在小矩阵上验证，还不包含端口响应、物理归一化、矩阵压缩或真实器件求解；磁盘需容纳完整矩阵。
11. **GPU 小规模验证**：`optimization/gpu_dense.py` 提供小稠密矩阵的 CuPy 求解适配器，`simulation/gpu_batch_check.py` 对照 CPU；当前每批重复分解，且完整 A 必须在显存中，不是适合真实三维稀疏系统的求解器。真实模型仍须实现稀疏或矩阵自由求解、端口响应及资源控制。
12. **三维 Yee 拓扑**：`simulation/yee_topology.py` 构造稀疏有向梯度和环量关联矩阵，`tests/test_yee_topology.py` 检查 curl(grad)=0、面边数和与平面像素编号的一致性。该模块尚未加入实际网格边长、材料加权、频率、PEC、PML、源和端口；后续需先构造并验证完整 Maxwell 系统，再接入分批计算。
13. **物理尺度 PEC 腔试算**：`simulation/yee_cavity.py` 为均匀网格构造含尺度、z 向分层相对介电常数、频率和全外表面 PEC 切向约束的稀疏 curl-curl 系统。`simulation/sic_cavity_pilot.py` 在小模型上通过稀疏 LU 分批计算选定边的响应并与 PEC 约束后的直接求解比较。此实现没有开放边界、真实 14 × 10 mm 板的横向有限边缘、M1 馈电块、集总端口、材料损耗或经过校准的物理激励；Green 条目是单位代数右端对应的响应，并非实际端口或实际器件格林函数。
14. **有限板与实际网格准备**：`simulation/yee_rectilinear.py` 实现非均匀三维网格、逐单元介电值和水平 PEC 片的稀疏构造，外边界目前仍为 PEC；与旧均匀腔及局部 PEC 消元对照通过。`geometry/device_mesh_plan.py` 生成含基板边缘、像素边界及馈电块的初步坐标与规模估计；`geometry/device_edge_map.py` 映射非均匀设计面并标记固定馈线共边。由于 100 μm 焊盘引入额外网格线，每像素自由度数量可不同。当前网格间距、2 mm 空气余量、外边界均未收敛验证；尚无 PML、真实端口或目标器件 Green 矩阵。
15. **当前器件输入**：`simulation/device_model_inputs.py` 使用当前配置及非均匀网格，输出有限 SiC/空气材料体素、五个固定 PEC 片、端口候选坐标和 SHA-256 指纹。当前未把完整网格装配成矩阵；2 mm 空气和 PEC 外壁仅为占位。指纹不含频率及最终端口/边界等未定义内容，不能直接作为完整仿真或分批 Green 断点的最终指纹。
16. **开放边界探索**：`simulation/pml_material.py` 采用坐标拉伸构造对角等效介电与磁导参数，使用 e^(+iωt) 约定；`simulation/yee_rectilinear.py` 支持逐方向材料权重。`simulation/pml_waveguide_check.py` 对单一均匀波导案例比较长域参考、短域吸收层与短域 PEC；结果在 `output/pml_waveguide_check.json`。参考坐标拉伸 PML 理论：[Oskooi & Johnson, JCP (2011)](https://math.mit.edu/~stevenj/papers/OskooiJo11.pdf)。目标器件试算已接入候选 PML，但未进行厚度、网格、频率或 SiC 边缘收敛。
17. **无显式矩阵与迭代求解**：`simulation/yee_matrix_free.py` 以数组差分计算 Yee curl-curl 作用及对角线并施加 PEC 自由度限制，可使用 NumPy 或 CuPy；`simulation/iterative_solver.py` 提供 GMRES、BiCGSTAB、可选 Jacobi 预条件与独立残差检查。`simulation/gpu_yee_check.py` 在小网格上与 CPU 稀疏直接解比较。实际网格的单列求解已尝试，简单 Jacobi 未收敛，还需更强预条件、端口加载和真实模型验证。
18. **端口与实际自由度映射**：`simulation/lumped_ports.py` 将 z 向端口路径表示成线积分自由度，提供候选集总端口秩一加载、入射电压源与 S 参数计算；采用 e^(+iωt) 和 50 Ω 参考约定。`simulation/device_port_plan.py` 为实际初步网格映射端口，`geometry/device_design_dof.py` 将设计面自由度映射到三维 PEC 消元系统，并检查固定馈线共边。`simulation/sic_port_pilot.py` 在封闭小腔验证双端口 PNGF 对直接求解、互易和无损幺正性；尚未校准 openEMS 的端口定义、开放边界、真实频段或实际完整网格，不能将小腔的 S 参数当作器件结果。
19. **实际尺寸列求解尝试**：`simulation/device_gpu_operator_probe.py` 仅验证当前网格的矩阵作用与索引一致；`simulation/device_gpu_column_probe.py` 用有限迭代预算尝试第一个单位代数源，只有独立真实残差达标才保存列。Jacobi + 短重启 GMRES 在 32/256 步明显停滞；分批排队不能修复不收敛。需开发适合强非均匀、低频 Maxwell 系统的预条件/求解器，在小模型对直接求解、残差、互易性及候选结构验证后重试。端口、PML、损耗和物理归一化仍待验证。
20. **梯度空间预条件探索**：`simulation/gradient_preconditioner.py` 对不接触 PEC 约束的节点构造离散梯度和转置，通过固定迭代次数近似求解加权标量图问题，再修正 Yee 向量残差。对带 PML 与端口的完整系统只是近似；前两列达到设定代数残差阈值，但计算代价大，不证明可扩展到全部列或物理结果可信。
21. **实际尺寸列试算和互易性**：`simulation/device_gpu_column_probe.py` 在 5.8 GHz 对指定设计边执行 GPU 单列求解；仅在真实残差通过时保存，记录模型输入与源码指纹（首列旧记录无源码指纹）。`simulation/check_green_reciprocity.py` 比较相邻两列的互易条目。首两列约各耗 400 秒，粗略按此速度串行计算 47098 列约需 218 天/频点，实际时间会随列和硬件变化；仍需显著加速、检查磁盘空间和求解器鲁棒性，才能开展完整矩阵队列。PML、端口和全波精度尚未收敛验证。
22. **直通线端口源验证**：`simulation/device_port_validation.py` 把当前直通条形图案加入固定金属，使用候选集总端口和 GPU 迭代求解；仅在真实残差达标时才计算与 openEMS 复数 S 参数的差异。首次端口源 1024 步未收敛，未比较；局部 Green 列的收敛不能代替端口源求解与物理交叉验证。
23. **分层标量预条件探索**：`simulation/scalar_multigrid.py` 以分块常数延拓及其转置形成 Galerkin 粗图，使用固定次数加权 Jacobi 的 V-cycle；梯度预条件器可选择此方案。当前只验证了小图的粗细层代数一致和少量真实端口源迭代，不保证强非均匀网格、大规模 Maxwell 系统或其他频点收敛。
24. **导体模式及分量校正探索**：`simulation/conductor_modes.py` 从 PEC 固定边连通图构造浮置导体等势梯度模式，可选在梯度预条件之前或之后校正；`simulation/vector_preconditioner.py` 使用三个电场分量的正定近似图 V-cycle。两者不是成熟的 Maxwell 辅助空间求解器，在当前端口源试验中均未改善收敛；下一步应检查离散系统低频病态、端口源建模及更稳健的 H(curl) 预条件，不能将其作为实际 Green 全矩阵计算的依据。
25. **历史方向与导体延伸**：`simulation/iterative_solver.py` 提供保留有限方向的 GCR，并周期性复核真实残差；`simulation/conductor_modes.py` 可使用梯度多层求解器对导体模式做近似调和延伸。小模型检查通过，但实际端口源的有限预算试验仍未收敛，不应把它们视为经过验证的高效求解方案。
26. **实际网格导体调和诊断**：`simulation/device_harmonic_diagnostics.py` 对当前直通图案、5.8 GHz 候选模型的两个浮置 PEC 分量分别求标量调和延伸；8 次 V-cycle 后相对标量残差为 0.00203 和 0.01390，32 次后为 0.000613 和 0.00351。数据保存在 `output/device_model_inputs/harmonic_diagnostics.json`。结合此前 8 次延伸仍不能使端口源收敛的结果，单纯增加延伸次数未显示足够依据；此诊断只衡量预条件子问题，不能证明电磁解或 Green 函数正确。下一步需检查端口源迭代残差的场分量，寻找欠校正的模式，并继续研究适合该网格的 Maxwell 预条件。
27. **端口源残差定位**：`simulation/device_residual_diagnostics.py` 对当前直通模型在 5.8 GHz 运行最多 256 次 GPU GMRES，独立计算真实残差。该次残差为 0.03804，未达到 0.0001 的目标；残差平方中 x、y、z 方向分别占 4.96%、8.36%、86.68%，SiC 厚度范围及界面占 96.53%。这些是未加权代数残差的平方占比，不是场能量；数据见 `output/device_model_inputs/straight_port_residual_diagnostics.json`，不应当作 S 参数或已收敛结果。后续重点检查薄介质内 z 向离散、端口建模及适合各向异性网格的预条件。运行：`& '.\tools\python313\tools\python.exe' simulation\device_residual_diagnostics.py`；运行前需满足脚本内存保护条件。
28. **z 分量预条件试验**：`simulation/vector_preconditioner.py` 支持只对指定电场分量应用正定图近似 V-cycle；用 `& '.\tools\python313\tools\python.exe' simulation\device_port_validation.py --z-correction --maxiter 256 --restart 16` 在实际直通候选模型试验，真实残差 0.07754，劣于相同预算下不加该校正的 0.03804，均未收敛；记录为 `output/device_model_inputs/straight_port_validation_multigrid_z_256.json`。残差集中在 z 分量并不意味着简单的单分量正定图校正有效；后续应检查全耦合的 Maxwell 预条件与坐标尺度，不使用该试验作为生产求解器。
29. **较长迭代试验**：实际直通线 Port 1、5.8 GHz，GPU 多层梯度预条件 GMRES，restart=32、最多 2048 步，约 549 秒后真实残差为 0.01916，仍未达到 0.0001，故未输出 S 参数；结果记录在 `output/device_model_inputs/straight_port_validation_multigrid_2048.json`。此前 restart=16、1024 步残差为 0.02533，但重启长度也不同，不能把差异只归因于迭代次数。继续增加预算并未解决端口激励求解，完整 Green 函数队列仍不具备充分的验证基础。
30. **对称缩放试验**：`simulation/iterative_solver.py` 增加可选对角幅值对称缩放，并同步变换原预条件；最终仍在未缩放的原方程上复核真实残差。小模型与稀疏直接解对照及全部 36 项测试通过；实际模型用 `& '.\tools\python313\tools\python.exe' simulation\device_port_validation.py --symmetric-scaling --maxiter 256 --restart 16` 试验，原方程真实残差 0.04295，略高于未缩放的 0.03804，未收敛，不输出 S 参数。结果在 `output/device_model_inputs/straight_port_validation_multigrid_scaled_256.json`；该次缩放不构成求解性能改进。
31. **固定背景端口激励**：`simulation/device_gpu_column_probe.py` 支持 `--port 1` 或 `--port 2`，以候选集总端口为源，在无优化区金属的固定背景求设计区入射响应和两个端口电压；只有真实残差达标且响应有限才保存数据。运行 `& '.\tools\python313\tools\python.exe' simulation\device_gpu_column_probe.py --port 1 --solver multigrid-gmres --maxiter 512 --restart 32` 后真实残差 0.1251，未达 0.0001，仅保存 `output/device_model_inputs/port_1_background_multigrid-gmres_512.json` 诊断。此背景与带直通图案的系统不同；未经校准的结果不代表完整实际 PNGF 或可信 S 参数。
32. **指纹不一致须重新验证**：上次固定背景端口试验算子源码指纹为 `837721638ff4b3e7ae41f15cbe141e2846a3771b27c510381861d9577c72e097`，与历史两列记录的 `fb54b77028603e994c313fb9738073bcdeb6c33bc9f3d5325c745d05dd9275db` 不同，几何输入指纹相同。差异来源尚未查明，不可将不同指纹的列或端口响应拼接使用；须检查源码变化并在一致源码和输入下重算或复验。首个旧列另缺源码指纹。
    已测试三份算子源码各自采用原始、LF 或 CRLF 换行的所有组合，均无法复现历史指纹，因此不能仅用常见换行差异解释；目前缺少历史源码快照，尚不能判断是否存在实质算子变化。
33. **第 0 列重新计算**：以当前源码指纹 `837721...`、原固定背景及 5.8 GHz、GPU 多层 GMRES 重算第 0 列，最大 1056 步、restart=32，真实残差 9.7135×10⁻⁵，约 273 秒，保存为 `green_column_00000_multigrid-gmres_1056.npy` 及同名 JSON。与历史 `green_column_00000_multigrid-gmres_1024.npy` 的 47098 个投影元素逐项完全相同（最大差 0），比较记录 `output/device_model_inputs/column_00000_fingerprint_comparison.json`。这仅验证该列的投影结果在两次运行中一致，不证明整个算子等价、其他列一致或物理模型正确；源码指纹不同时仍不得直接混合数据。
34. **同源互易检查**：在当前相同源码和固定背景下重算第 1 列（`green_column_00001_multigrid-gmres_1056.npy`），5.8 GHz、GPU 多层 GMRES，真实残差 9.7801×10⁻⁵、耗时约 288 秒。`simulation/check_green_reciprocity.py --current` 先检查当前第 0、1 列的输入、算子指纹、PML、端口阻抗、源序号和真实残差，再比较一对交叉项；该项绝对差 7.52×10⁻¹²、相对差 1.51×10⁻⁹，结果保存在 `output/device_model_inputs/green_reciprocity_current_0_1.json`。有指纹缺失、参数不一致或残差未达标时拒绝比较；全部 37 项测试通过。仅这一对条目不能代表整矩阵或物理验证。
35. **梯度子问题迭代预算试验**：`simulation/gradient_preconditioner.py` 支持为每次预条件指定多重网格 V-cycle 次数，默认仍为 1；使用 `& '.\tools\python313\tools\python.exe' simulation\device_port_validation.py --inner-cycles 3 --maxiter 256 --restart 16` 测试 3 次 V-cycle，真实残差 0.03589、耗时约 126 秒，较单次循环约 0.03804、79 秒仅略降且仍未收敛；未输出 S 参数。结果为 `output/device_model_inputs/straight_port_validation_multigrid_cycles3_256.json`。小模型与直接解对照和 37 项测试通过；此更改是求解策略，不修改 Maxwell 算子。
36. **互易提取端口耦合**：参考作者 `tools/author_pngf/acmefdfd/main.cpp` 的设计区与观测映射，利用当前复对称离散算子和转置互易性，从单位设计边源求解时记录两个候选端口的路径电压，并换算为对应的候选单位入射端口源在该设计边上的响应。`simulation/port_reciprocity.py` 实现换算；`simulation/device_gpu_column_probe.py --record-port-response` 仅在设计边源真实残差达标时记录对应数值。它不改变算子，不等于已经求得所有设计边的入射响应；提取值仍需误差评估及端口物理校准。作者例子使用 MUMPS 的增广部分因子化，README 给出峰值约 50 GB，与本机资源及当前逐列迭代方案不同。
37. **实际背景单边端口耦合试算**：`& '.\tools\python313\tools\python.exe' simulation\device_gpu_column_probe.py --column 0 --solver multigrid-gmres --maxiter 1056 --restart 32 --record-port-response` 在 5.8 GHz 固定背景以单位设计边右端试算，真实整体残差 9.7135×10⁻⁵、耗时约 264 秒；通过互易换算得到 Port 1 的候选入射响应为 1.0588×10⁻⁷ + j9.7376×10⁻⁷，Port 2 为 −1.3696×10⁻⁹ − j6.2327×10⁻¹⁰，完整数值和指纹位于 `output/device_model_inputs/column_00000_multigrid-gmres_1056_ports.json`。这些仅是一个设计边的候选响应，不是完整端口入射向量或 S 参数；整体残差不保证单个微弱观测量的相对误差，须收紧容差和独立校准。38 项测试通过。
38. **求解容差试验**：`simulation/device_gpu_column_probe.py` 支持 `--rtol`，非默认容差写入独立文件名和元数据，真实残差仍须通过该容差门槛。第 0 列、3×10⁻⁵ 目标、2048 步、restart 32 试验耗时约 540 秒，真实残差 3.619×10⁻⁵，未达门槛，仅保存诊断。随后增加到最多 2560 步，耗时约 640 秒，真实残差 2.952×10⁻⁵，结果保存为 `output/device_model_inputs/column_00000_multigrid-gmres_2560_ports_rtol3e-05.json`。与前次残差 9.714×10⁻⁵ 的两个端口复数响应比较，以较严结果幅值为分母，Port 1 相对差约 65.2%、Port 2 约 76.5%；两者幅值分别增加约 2.86、4.06 倍，比较记录 `output/device_model_inputs/column_00000_port_tolerance_comparison.json`。**端口耦合对当前迭代误差高度敏感，尚未数值收敛，前述单边端口响应不能用于 PNGF 优化；更严格残差也不保证精确。** 后续需改善求解器并继续收敛验证，比较不替代端口物理校准。
39. **整列容差敏感性检查**：`simulation/column_tolerance_analysis.py` 核对两次同源计算的元数据，将较严结果作为数值参考，按相对于整列最大幅值的区间统计复数差异；运行 `& '.\tools\python313\tools\python.exe' simulation\column_tolerance_analysis.py`，结果保存为 `output/device_model_inputs/column_00000_tolerance_analysis.json`。在该单列 47098 项中，整体相对 L2 差为 8.41×10⁻⁷；以较严结果最大幅值的 1% 为界，42 个较强项的相对差中位数为 1.34×10⁻⁷；而低于最大幅值 10⁻⁶ 的 45876 个弱项，相对差中位数为 2.36。全列范数接近并不保证逐项弱耦合可信；较严结果并非真值，该比较不构成误差上界。全部 39 项测试通过。
40. **单源续算基础**：`simulation/checkpointed_gmres.py` 在重启块之间原子保存完整场迭代状态，恢复时核对模型标识，独立复算原方程残差。`simulation/device_gpu_column_probe.py` 的 `--checkpoint 路径 --chunk-iterations 32` 已接入该模块；检查点记录几何配置、实际网格与材料、自由边和端口索引、算子源码、频率、PML、源及迭代设置的指纹。未收敛的检查点只用于续算，不是 Green 列。小模型恢复及来源不匹配拒绝已验证；实际尺寸第 0 列的 GPU 试验先用预算 64 步得到残差 0.002792，随后从检查点追加预算 96 步，累计预算 160 步、真实残差 0.001178，目标为 10⁻⁵，仍未收敛。检查点 `output/device_model_inputs/column0_resume_test.npz` 保存的是 2924460 元素的近似全场；未生成新的 Green 列。此试验验证了实际尺寸的载入及继续迭代，但不是最终精度或物理验证。
41. **实际尺寸高精度续算**：从上面的累计预算 160 步继续，追加 2048 步（restart 16、每 128 步保存检查点），耗时约 508 秒，累计预算 2208 步，真实残差 5.010×10⁻⁵，未达 10⁻⁵；结果记录已另存为 `output/device_model_inputs/column_00000_multigrid-gmres_2048_ports_checkpoint_restart16_rtol1e-05.json`，未输出新列或端口值。完整近似场和残差已在 `column0_resume_test.npz` 更新，可在指纹一致时继续求解；此前端口弱耦合仍未收敛。
42. **继续收敛和观测量诊断**：再追加预算 2176 步，耗时约 539 秒，累计预算 4384 步，真实残差 2.101×10⁻⁵，仍未达到 10⁻⁵；状态在 `column_00000_multigrid-gmres_2176_ports_checkpoint_rtol1e-05.json`，检查点保留。仅为诊断，从未达目标的检查点读取端口观测，与之前残差 2.952×10⁻⁵ 的独立 GMRES 计算比较：以检查点观测幅值为分母，Port 1 和 Port 2 复数差分别约 19.3% 和 88.3%，记录于 `column0_unconverged_checkpoint_observation_comparison.json`。**检查点观测不是已验收的响应，比较也不是误差上界**；结果再次表明端口耦合尚不稳定，仍需改善求解并继续收敛和物理校准。
43. **续算重启长度试验**：`simulation/device_gpu_column_probe.py` 支持对已有检查点显式指定 `--allow-restart-change`，只有 GMRES 重启长度允许改变，仍须核对模型、算子、源、材料和自由度等其他指纹，且在检查点记录更改前后的重启长度和累计预算；恢复后重新计算真实残差。此操作不改变物理方程，需检查对收敛速度的影响。后续检查点输出文件名也包含重启长度，避免不同设置的结果相互覆盖。
44. **更严格残差下的端口敏感性**：从 4384 步检查点复制状态，将重启长度由 16 改为 32，追加预算 1408 步（累计 5792），约 377 秒后真实残差 1.0854×10⁻⁵，满足当前实现的 `1.1 × 10⁻⁵` 容差验收规则，但仍略高于名义目标 10⁻⁵。结果和列分别保存为 `column_00000_multigrid-gmres_2048_ports_checkpoint_restart32_rtol1e-05.json` 和 `green_column_00000_multigrid-gmres_2048_ports_checkpoint_restart32_rtol1e-05_diagnostic.npy`。与残差 2.952×10⁻⁵ 的相同模型计算相比，以本次响应幅值为分母，Port 1、Port 2 复数差分别约 56.1%、99.1%，Port 2 幅值变化约 80 倍；比较见 `column0_port_tolerance_1e-5_comparison.json`。**更严格的整体残差仍未使端口弱耦合稳定，以上端口值不应用于优化。** 验收状态仅表示代数残差达当前脚本规则，不证明端口或实际物理正确。
45. **端口观测轨迹**：`simulation/device_gpu_column_probe.py` 支持与检查点及 `--record-port-response` 配合使用 `--port-trace 路径`，在每个检查点记录真实残差和两个候选端口的复数观测；轨迹路径必须不存在。每条记录均为未验证的诊断值，不因整体残差变化而自动视为端口收敛或物理校准通过。
46. **更严格续算的端口轨迹**：从累计预算 5792 步的检查点，目标 3×10⁻⁶，追加预算 2048 步、restart 32，约 548 秒后累计 7840 步，真实残差 9.009×10⁻⁶，未达目标。`output/device_model_inputs/column0_port_trace_rtol3e-6.jsonl` 保存 17 个未验证观测点；以最后观测幅值为分母，起止复数差 Port 1 为 33.5%、Port 2 为 49.1%，最后相邻两个检查点差分别为 1.90%、2.74%，汇总在 `column0_port_trace_rtol3e-6_summary.json`。这些趋势不是误差上界；即便相邻变化减小也不能证明端口收敛。检查点可继续求解，不能作为最终 Green 函数或 S 参数。
47. **后续求解器调查**：[PETSc 官方 KSP 文档](https://petsc.org/release/manual/ksp/)将 Hypre AMS 列为 curl-curl 方程的辅助空间预条件候选；[Hypre 官方 AMS 文档](https://hypre.readthedocs.io/en/stable/solvers-ams.html)说明其针对正定或半正定的边元系统，需离散梯度等数据。[MFEM/Palace 算法材料](https://mfem.org/pdf/workshop23/04_Grimberg_Palace.pdf)指出复对称不定的驱动问题可研究正定辅助矩阵的 AMS 预条件。当前 FDFD/PML 系统为复系数候选模型，不能假定直接套用或保证有效；本次环境查询未发现可直接调用的 PETSc/Hypre 命令，WSL 列举未成功，尚未安装或验证该路线。需先评估矩阵格式、PEC 导体、GPU/CPU 内存及小模型直接解，再决定是否用于实际网格。
48. **restart 40 续算试验**：从累计 7840 步检查点复制状态，将 restart 从 32 改为 40，再追加预算 2000 步、耗时约 558 秒；累计 9840 步时真实残差 7.778×10⁻⁶，未达到 3×10⁻⁶ 目标。轨迹 `column0_port_trace_restart40.jsonl` 包含 18 个未收敛观测；以最后值幅度为分母，起止端口复数差分别为 33.1% 和 31.8%，最后相邻点差约 1.21% 和 1.12%，汇总见 `column0_port_trace_restart40_summary.json`。本轮没有产生验收 Green 列；两端口观测仍不能用于优化。检查点 `column0_restart40_test.npz` 可继续，原 restart 32 检查点保留。
49. **CPU 多重网格依赖探索**：工程内 Python 新增 `pyamg==5.4.1` Windows wheel（`--no-deps`，未更改其他依赖），用于研究代数多重网格；它不等同 Hypre AMS，也没有证明能处理本工程的 Maxwell 预条件。尚需评估离散、耦合和内存。当前包查询未找到可用的 `hypre` Python 分发，未安装 Hypre。
50. **真实尺寸子域的标量求解器试验**：`simulation/pyamg_scalar_pilot.py` 从当前网格提取设计区下方 SiC 薄层，构建质量权重对应的标量图问题，比较现有多重网格和 PyAMG 的单次 V-cycle；执行 `& '.\tools\python313\tools\python.exe' simulation\pyamg_scalar_pilot.py`。本机实测子域网格 151×157×5 节点、69285 个自由节点，局部偶极右端单次 V-cycle 后现有多重网格真实残差 0.0798、PyAMG 为 0.0238；单次耗时均约 0.012 秒，构造耗时分别约 0.0024 秒和 0.159 秒。结果在 `output/device_model_inputs/pyamg_scalar_pilot.json`，全部 41 项测试通过。此试验采用人为固定边界及局部源，不包含完整器件的 PML、端口或导体几何，不能视为 Maxwell 仿真或 Green 函数；CPU 与 GPU 间传输及实际尺寸的内存成本尚未测量。
51. **PyAMG 梯度校正候选**：`simulation/pyamg_gradient.py` 按当前 PEC 约束及电边质量权重建立标量图，使用 CPU PyAMG V-cycle；`simulation/gradient_preconditioner.py` 支持 `inner_method='pyamg'`，复数右端分别求解实部和虚部。GPU 主算子调用该选项时会传输标量向量到 CPU 并传回，不是 GPU 原生 AMG，也不是 Hypre AMS。标量矩阵与离散梯度及小模型直接解对照通过，GPU 小模型真实残差约 1.25×10⁻¹⁴，全部 42 项测试通过。实际直通模型 Port 1 同为 64 步、restart 16：PyAMG 真实残差 0.05397、耗时约 44.4 秒；原 GPU 多层法残差 0.05374、约 20.6 秒，均未收敛。PyAMG 的标量图有 940375 自由节点、6405143 个非零元；结果位于 `straight_port_validation_pyamg_64.json` 和 `straight_port_validation_multigrid_64.json`。该短试验没有显示改善，不能作为已验证加速方案；在 GPU 模型初始化后至少 3 GiB 可用主存才允许构建 PyAMG。
52. **节点矢量辅助校正候选**：`simulation/nodal_auxiliary.py` 将节点三分量插值到自由 Yee 边，并用正定 curl/质量近似和固定次数的阻尼迭代生成附加校正；约束边通过自由边映射消元。它只是实验性辅助空间近似，不是 Hypre AMS；插值伴随、正定近似及小模型直接解测试通过，全部 43 项测试通过。实际直通模型 Port 1 的 64 步、restart 16 短试验，真实残差 0.04827、耗时约 36.9 秒；基准为 0.05374、20.6 秒。256 步时分别为 0.03168、124 秒及基准 0.03804、约 70 秒，均未收敛。结果 `straight_port_validation_multigrid_nodal_64.json`、`straight_port_validation_multigrid_nodal_256.json`。该方案降低同迭代预算残差但增加耗时，尚未证明加速到目标，也不能作为已验证求解器。
53. **直通线端口断点续算**：`simulation/device_port_validation.py` 支持 `--checkpoint`、`--chunk-iterations` 及独立 `--port-trace`；记录完整未收敛场、模型/源/材料/PML/网格/金属/端口及求解设置指纹，并在每个块检查原方程残差。实际尺寸、节点辅助校正、restart 16 试验先运行 64 步得到残差 0.04827，再成功从同一指纹检查点追加 128 步，累计预算 192 步、残差 0.03537，未达 10⁻⁴；检查点 `output/device_model_inputs/straight_port1_nodal_resume.npz` 含 2909870 个近似场自由度。轨迹 `straight_port1_nodal_trace_part1.jsonl` 和 `straight_port1_nodal_trace_part2.jsonl` 保存未校准路径电压，不是验收 S 参数；只有整体残差通过后才输出候选 S 参数及对照。实际端口、边界及物理精度仍待校准；全部 43 项测试通过。
54. **直通线端口继续求解**：从累计预算 192 步的节点辅助检查点追加 1024 步，耗时约 485 秒，累计预算 1216 步、真实残差 0.02196，仍远高于 10⁻⁴；未输出 S 参数。状态为 `output/device_model_inputs/straight_port_validation_multigrid_nodal_checkpoint_restart16_1024.json`，中间路径电压仅作为 `straight_port1_nodal_trace_part3.jsonl` 诊断数据，不能作为已验证响应。检查点保留以备续算；简单增加迭代仍未解决端口源收敛。
55. **直通线连接检查**：`simulation/straight_connectivity.py` 对当前保存的直通图案、PEC 金属边和端口路径检查离散连通性。结果 `output/device_model_inputs/straight_connectivity.json` 显示两顶层馈点属于同一金属连通分量，两地板端点也连通，两端口路径各含 4 条自由边，消元后 2909870 个自由边与直通端口求解一致。当前保存图案为 15 行、宽 1.2 mm，而 `geometry/pixel_design.py` 用当前 80 μm 馈线参数重新生成时将得到 1 行、宽 0.08 mm；没有改动已有图案。全套 44 项测试通过。这是拓扑检查，不能替代电磁求解、端口校准或证明求解收敛问题的原因。
56. **FDTD/FDFD 模型输入审计**：`simulation/cross_solver_model_audit.py` 对比保存的 openEMS XML 与当前 FDFD 模型的基板、像素中心金属、端口坐标和阻抗、网格和 PML 内界面；运行 `& '.\tools\python313\tools\python.exe' simulation\cross_solver_model_audit.py`。检查结果：基板范围、εr=9.7、2550 个像素中心金属状态及端口端点/50 Ω 名义阻抗一致；openEMS 网格线数为 115×91×55、SiC 厚度分 8 格，当前 FDFD 为 205×195×27、SiC 厚度分 4 格。根据 openEMS 日志中的 PML 网格索引，其 PML 内界距离基板边界约 3.43 mm（x、y）和 3.36 mm（z），FDFD 为 1 mm；边界实现也不同。结果在 `output/device_model_inputs/cross_solver_model_audit.json`。该审计不证明两套端口离散、归一化、边界或 S 参数等价；应做各自网格及 PML 收敛后再判断差异。
57. **端口负载离散差异**：当前 FDFD 使用一个跨全部端口路径边的秩一电导；[openEMS 官方源码当前分支的电阻构造](https://github.com/thliebig/openEMS/blob/master/FDTD/operator.cpp)按网格边的面积/长度分配局部电导，且运行日志中扩展 RLC 活动单元为 0，需结合版本确认实际路径。因此两者不能仅凭相同 50 Ω 和端点就认定等价。`simulation/distributed_ports.py` 增加恒定横向对偶面积假设下的分段电阻候选：各段串联总阻值为 50 Ω；它不是已验证的 openEMS 等效实现，激励、离散和 S 参数归一化仍需校准。原负载结果保留并明确标注，不与新算子混合。
58. **分段端口实际模型探索**：`simulation/device_port_validation.py --port-model distributed` 可在直通模型试用分段负载，沿用一个候选均匀场源；该模式禁止输出 S 参数或与 openEMS 直接数值对照，也禁止恢复旧负载的检查点。5.8 GHz、64 步、restart 16 试验的真实残差 0.08206，未收敛，结果在 `output/device_model_inputs/straight_port_validation_multigrid_distributed_restart16_64.json`；不能仅凭此与秩一模型的残差比较判断物理正确性。46 项测试通过。须先检查分段电阻与激励的物理等效、残差和端口电流定义。
59. **小型 SiC 腔端口候选对比**：`simulation/port_model_pilot.py` 在同一封闭 PEC 小腔、相同候选源下，用稀疏直接求解分别比较秩一负载和分段电阻负载的完整场、路径电压及纯电阻支路电流差异。1797 个自由度的示例中，两解真实残差均约 4×10⁻¹⁵，完整场相对差 2.55%；以分段候选为分母，两端路径电压复数相对差分别约 6.32×10⁻⁷、2.45×10⁻⁵，结果在 `output/device_model_inputs/port_model_pilot.json`。这些数值只反映该特定封闭腔，不证明实际模型差异大小。该实验不计算 S 参数，纯电阻电流不等同 openEMS 磁场探针的总端口电流，也不是实际器件或 openEMS 校准。读取本机 `tools/python313/tools/Lib/site-packages/openEMS/ports.py` 可知 openEMS 使用独立电压探针和中间截面电流探针计算入射/反射波；当前分段候选尚未实现与之等效的总电流测量及归一化。
60. **候选磁场环流观测**：`simulation/port_field_current.py` 根据现有 Yee 算子和 `exp(+iωt)` 约定，从电场恢复端口各段对应对偶面的有向磁场环流。`simulation/port_model_pilot.py` 将它与候选电阻、位移和源项的离散安培平衡检查，小腔秩一和分段负载的最大绝对差分别为 2.08×10⁻¹⁷ A、5.56×10⁻¹⁷ A；测试另以显式拓扑 curl 对照，47 项测试通过。这是同一离散系统的代数一致性，不是独立物理验证。小腔环流采样位于 z=0.0125、0.0375、0.0625、0.0875 mm，openEMS 中间电流探针位于 z=0.05 mm，尚需核对插值与截面；观测的方向、激励及端口归一化也未校准，不能视为已验证的端口电流或 S 参数。
61. **同网格小腔 FDTD 双端口对照**：`simulation/port_fdtd_pilot.py` 为 4×4 像素、PEC 外壁的 SiC 小腔建立相同输入网格的 openEMS 与分段负载 FDFD 候选模型，分别激励两个端口，并在 2、5.8、10 GHz 比较复数 S 矩阵。最近一次最大逐项复数绝对差分别约 5.00×10⁻⁵、3.25×10⁻⁵、1.66×10⁻⁴；FDFD 两右端整体直接求解残差约 2.3～2.8×10⁻¹⁴。openEMS 两次日志均报告达到 −50 dB 终止门槛；FDTD 双端口功率和最大约 1.00012、FDFD 最大约 1.00000001，10 GHz 的互易绝对差分别约 3.97×10⁻⁵ 和 4.81×10⁻⁵。数据在 `output/port_fdtd_pilot/comparison_bi.json`，运行日志在 `run_bi.log`；PowerShell 将 openEMS 的时间步长警告转为 NativeCommandError，因此日志重定向命令可能返回非零，但两次求解及 JSON 已完成，不能据此忽略其他错误。中间截面电流采用相邻两段平均，此单一封闭小腔的三个频点支持继续检查端口约定，**不能证明实际尺寸、PML、其他网格或完整 Green 函数正确**；仍需网格、终止与边界收敛及实际模型端口求解。
62. **分段端口 PNGF 小腔验证**：`simulation/distributed_pngf_pilot.py` 将分段负载及磁场环流端口观测接入小腔 PNGF，比较空、单像素、相邻像素、整行和全金属图案下双端口降阶与同一完整离散系统的直接求解。5.8 GHz、72 个设计自由度的五种图案中，复数 S 矩阵逐项最大绝对差为 2.70×10⁻¹³，结果在 `output/device_model_inputs/distributed_pngf_pilot.json`；这是同一离散系统的代数比较。该小腔的直通图案曾在三个频点与 openEMS 比较，但其他图案尚未分别进行独立电磁对照；本试验不证明实际尺寸器件、PML 或完整实际 Green 函数正确。
63. **实际模型分段端口单列计算**：`simulation/device_gpu_column_probe.py --port-model distributed` 使用候选分段电阻负载；结果、检查点与原秩一负载分别保存并核对算子指纹。`--record-port-response` 另记录候选端口电压、互易响应和分段磁场环流。5.8 GHz 第 0 个设计边源的首轮 1280 步真实残差为 1.135×10⁻⁴，未达到 10⁻⁴；继续累计至 1408 步时为 9.9742×10⁻⁵，记录在 `output/device_model_inputs/column_00000_multigrid-gmres_512_distributed_ports_checkpoint_restart32.json`。这只是单位代数边源的候选列，不是完整 PNGF。
64. **严格残差与端口敏感性**：`simulation/checkpointed_gmres.py` 原先允许 1.1 倍容差，现已改成不超过指定容差并增加测试。分段端口累计 2176 步时残差 5.4092×10⁻⁵，高于 5×10⁻⁵，历史错误成功标记已更正，其列仅保留为 `_diagnostic.npy`。两个候选端口响应相较 1408 步分别变化约 48%、32%（以 2176 步的幅值为分母）。旧秩一端口两份 10⁻⁵ 结果的残差均为 1.0854×10⁻⁵，也已纠正状态及诊断文件名；第 44 项保留当时的验收规则作为历史记录。
65. **分段端口更严格续算**：累计 2304 步的整体真实残差为 4.9985×10⁻⁵，严格满足 5×10⁻⁵；结果为 `output/device_model_inputs/green_column_00000_multigrid-gmres_512_distributed_ports_checkpoint_restart32_rtol5e-05.npy`，观测和状态见 `output/device_model_inputs/column_00000_multigrid-gmres_512_distributed_ports_checkpoint_restart32_rtol5e-05.json`。49 项测试通过。弱端口响应仍未证实稳定，实际器件的 PML、材料和端口也尚未完成物理校准；不可将此列作为已验证的实际 PNGF。
66. **统一残差验收**：`simulation/iterative_solver.py` 的 GMRES、BiCGSTAB、GCR 也改为严格要求真实相对残差不大于指定容差，不再允许 10% 余量；`tests/test_iterative_solver.py` 对 GMRES 增加了求解器错误报告成功时的边界测试。既有计算仍以各自记录的实际残差判断，而非仅依赖历史成功标记。
67. **端口观测量漂移诊断**：`simulation/port_trace_analysis.py` 读取同模型、同源、迭代预算递增的端口轨迹，报告最近指定窗口内两个复数响应相对最新值的最大绝对和相对变化，并用指定幅值下限保护接近零的分母。运行例如 `& '.\tools\python313\tools\python.exe' simulation\port_trace_analysis.py output\device_model_inputs\column0_distributed_2e-5_trace.jsonl --window 5`。窗口漂移不是误差上界，也不验证端口或物理模型；完整实际 PNGF 仍需更多列及独立验证。
68. **2×10⁻⁵ 目标续算**：从累计 2304 步检查点追加 2048 步，累计 4352 步时真实残差约 2.314×10⁻⁵，未达到目标，未输出新的收敛列；轨迹位于 `output/device_model_inputs/column0_distributed_2e-5_trace.jsonl`。在累计 3328 至 3840 步的五点窗口，两端口相对最新复响应的最大漂移分别约 9.5%、46.9%，不能将这些响应视为收敛。52 项测试通过，继续从检查点计算。
69. **严格目标达成但端口响应仍不稳定**：继续 768 步后累计预算 5120，真实整体相对残差 1.974957×10⁻⁵，满足 2×10⁻⁵；状态为 `output/device_model_inputs/column_00000_multigrid-gmres_1024_distributed_ports_checkpoint_restart32_rtol2e-05.json`，候选列为 `output/device_model_inputs/green_column_00000_multigrid-gmres_1024_distributed_ports_checkpoint_restart32_rtol2e-05.npy`。累计 4608–5120 步的五点窗口中，两个候选端口复响应相对最新值的最大漂移约 6.10%、41.97%，结果为 `output/device_model_inputs/column0_distributed_2e-5_window5.json`。与 5×10⁻⁵ 列比较，47098 维设计区投影的相对 L2 差约 2.60×10⁻⁷，但该总体指标不能保证小分量或端口响应准确。下一步优先改善及验证弱端口观测收敛、实际模型端口和 PML，而非把本列当成完整格林函数。
70. **互易性输入门槛修正**：`simulation/check_green_reciprocity.py` 的来源验证也统一采用严格残差门槛，不再接收超过设定容差 10% 内的列；`tests/test_green_reciprocity.py` 增加该边界情况。此检查只验证输入来源与单个互易项，不证明端口或实际物理精度。
71. **设计区逐项差异**：`simulation/check_green_reciprocity.py` 的同列比较增加非零参考条目的逐项相对差分位数、超过 10% 和 100% 的比例，零参考项单独计数；`tests/test_green_reciprocity.py` 覆盖强弱条目混合场景。比较第 69 项两次结果，以 2×10⁻⁵ 结果为参考，逐项相对差的中位数、90% 分位数和 99% 分位数约为 76.1%、316%、648%；约 89.9% 条目变化超过 10%，约 39.1% 超过 100%，结果在 `output/device_model_inputs/column0_distributed_elementwise_comparison.json`。相对差在极小条目上可能很大，不等价于绝对误差或可观测 S 参数误差；这些数字明确说明整体 L2 差小不能证明各互作用项已收敛。53 项测试通过。
72. **更严格续算**：从累计 5120 步继续 2048 步，累计 7168 步时真实整体残差约 1.492×10⁻⁵，未达到 1×10⁻⁵，因此没有输出新的达标列。状态记录于 `output/device_model_inputs/column_00000_multigrid-gmres_2048_distributed_ports_checkpoint_restart32_rtol1e-05.json`，迭代轨迹为 `output/device_model_inputs/column0_distributed_1e-5_trace.jsonl`；检查点可继续使用。在 6016–6528 步的五点窗口，两端口候选响应相对最新值的最大漂移约为 5.2%、29.9%，不能据此认定端口响应稳定。
73. **8192 步检查点诊断**：继续 1024 步后累计 8192 步，真实残差 1.3580×10⁻⁵，仍未达 1×10⁻⁵；状态在 `output/device_model_inputs/column_00000_multigrid-gmres_1024_distributed_ports_checkpoint_restart32_rtol1e-05.json`，未输出达标列。检查点提取的设计区响应与 5120 步结果比较，以检查点为逐项参考：整体 L2 差约 8.34×10⁻⁸，但非零条目的相对差中位数约 49.6%，约 79.4% 的条目相差超过 10%；记录 `output/device_model_inputs/column0_distributed_checkpoint_8192_comparison.json`。7680–8192 步窗口中两个端口响应漂移分别约 4.35% 和 17.96%，详见 `output/device_model_inputs/column0_distributed_checkpoint_8192_window5.json`。这些均是尚未达目标的检查点诊断，不是误差上界或物理验证；下一步继续收敛并改善求解效率，同时校验实际端口、网格和 PML。
74. **端口磁场轨迹**：`simulation/device_gpu_column_probe.py --port-trace` 在每个检查点除原候选电压互易响应外，还保存由未加载 Yee 算子计算的各端口各段候选磁场环流，并检查有限性；因此后续可分别检查电压和磁场观测的迭代漂移。历史轨迹没有该新增字段。环流方向、插值和实际端口的物理准确度仍需验证。
75. **磁场漂移分析**：`simulation/port_trace_analysis.py --observable middle_circulation` 对每端口中间段候选磁场环流计算窗口漂移，段数为偶数时平均中间两段；这沿用小腔试验的候选插值，不自动证明与实际器件 openEMS 截面一致。`tests/test_port_trace_analysis.py` 覆盖中间段平均及无效输入。默认仍分析电压互易响应，旧轨迹只支持默认模式。
76. **对称性加速候选**：`geometry/yee_reflection.py` 构造镜像后的有向 Yee 边置换，并支持在设计自由度上反射 Green 列；x 向镜像反转 x 边符号，y 向镜像反转 y 边符号。`tests/test_yee_reflection.py` 在对称小腔上检查算子交换、镜像列与直接逆矩阵一致，并拒绝不对称自由边或设计集。索引对称不代表实际材料、PML 和端口算子也对称；实际模型未经算子检查前不得复用镜像列。
77. **实际网格镜像检查入口**：`simulation/device_reflection_probe.py` 在实际暂定 5.8 GHz 分段负载算子上检查 x、y 镜像与算子作用对同一随机向量是否交换，记录来源指纹及设计区候选轨道；在检查通过后才保存候选映射。运行 `& '.\tools\python313\tools\python.exe' simulation\device_reflection_probe.py`，需独占足够显存，已有输出时拒绝覆盖。单随机向量检查不证明整个矩阵严格对称，也不验证端口输出的镜像变换或物理正确性，不能据此直接启动完整预计算。
78. **实际模型的候选对称性与续算**：RTX 3050 上的含分段负载算子随机向量检查得到 x、y 镜像相对差分别为 2.88×10⁻¹⁴、5.52×10⁻¹⁷，47098 条设计边形成 11851 个候选镜像轨道；记录 `output/device_model_inputs/device_reflection_probe.json`，候选映射为 `output/device_model_inputs/device_reflection_candidate.npz`。单次随机检查只支持进一步验证，物理边界、端口输出和镜像列精度尚未证明。第 0 列续算至累计 9728 步，真实整体残差 1.1755×10⁻⁵，未达到 10⁻⁵；9216–9728 步窗口的两端口候选磁场环流漂移约 7.22%、20.49%，电压互易响应漂移约 7.25%、20.55%，分别记录于 `column0_distributed_magnetic_9728_window5.json` 和 `column0_distributed_response_9728_window5.json`。56 项测试通过。
79. **镜像列的独立比较**：`simulation/compare_reflected_columns.py` 核对两列收敛状态、模型和镜像探测指纹以及映射文件的 SHA-256 后，比较直接计算列与带方向符号的镜像列，以及 x 镜像时互换的候选端口响应；结果包括弱条目逐项差。`tests/test_compare_reflected_columns.py` 覆盖符号、端口交换及来源不一致拒绝。比较仍属于同一离散算子的数值检验，不是物理验证，也不保证所有列及频点适用。
80. **实际 x 镜像列验证**：第 0 列镜像对应第 149 列；第 149 列独立求解 1536 步，整体真实残差 9.0654×10⁻⁵，数据在 `column_00149_multigrid-gmres_1536_distributed_ports_checkpoint_restart32.json` 及对应 Green 列。与第 0 列以 x 镜像构造的结果相比，整体相对 L2 差为 2.49×10⁻⁷，但逐项相对差中位数为 8.45%，约 45.6% 条目超过 10%；两端口互易响应在换端及方向变换后相差约 6.18%、12.09%。比较结果 `output/device_model_inputs/reflection_x_column0_149_comparison.json`。两列均仅达到约 10⁻⁴ 的整体残差，弱条目与端口响应还不够稳定，故当前只能说该测试支持镜像映射方向及整体结构，不能证明镜像复用得到高精度弱耦合，更不能当作实际物理验证。57 项测试通过。
81. **完整场镜像续算入口**：`simulation/reflect_device_checkpoint.py --source <原检查点.npz> --axis x --output <新检查点.npz>` 校验当前几何、材料网格、源、端口和算子指纹及镜像映射 SHA-256，将完整近似场按带符号的 Yee 置换变为镜像源的初值；输出检查点和来源 JSON 必须不存在。它不会把原源的残差当成镜像源残差，需运行 `device_gpu_column_probe.py` 对新源独立复算真实残差后再考虑接受。镜像初值不是独立全波验证，弱响应收敛及物理精度仍须检查。
82. **完整场镜像残差复核**：将第 0 列 9728 步近似场沿 x 镜像得到第 149 列初值后，重新应用实际分段端口算子，目标列整体真实残差为 1.1754979149917×10⁻⁵，与原检查点的 1.1754979149905×10⁻⁵ 一致；1.2×10⁻⁵ 门槛下新增迭代为 0，状态在 `output/device_model_inputs/column_00149_multigrid-gmres_128_distributed_ports_checkpoint_restart32_rtol1.2e-05.json`，来源在 `column149_reflected_from0_initial.npz.json`。与第 149 列先前 9.0654×10⁻⁵ 的独立迭代结果相比，以较严镜像结果为参考，逐项相对差中位数约 105%，两端口响应相差约 99.9%、82.1%；详见 `column149_reflected_vs_direct_diagnostic.json`。这说明同一近似场可以通过镜像避免重复迭代，但现有不同精度的弱响应差异很大；它不是镜像精度的误差上界，也不是独立物理验证。
83. **按需重建镜像列**：`optimization/reflected_green.py` 将两个带符号的镜像置换组合，计算每个源的最小编号代表元，并从该代表列按需重建同组列，无需为重建而分配完整稠密矩阵。`tests/test_reflected_green.py` 通过带符号对称的复矩阵对照全部列，并拒绝非法镜像；对当前实际索引，第 0 列重建的第 149 列与第 82 项从完整场镜像提取的列逐项完全一致，代表元数量为 11851。调用者仍须先核对实际算子、列指纹和弱响应精度；本函数不提供这些物理与数值保证，也尚未接入实际优化。59 项测试通过。
84. **相近残差的独立镜像列比较**：第 149 列从自身检查点追加 896 步，累计 2432 步后真实整体残差为 4.7374×10⁻⁵；与第 0 列残差 4.9985×10⁻⁵ 的结果进行 x 镜像比较，整体 L2 相对差 1.02×10⁻⁷，逐项相对差中位数约 4.91%，约 29.3% 的条目超过 10%；两端口响应差约 5.52%、4.19%。结果 `output/device_model_inputs/reflection_x_column0_149_rtol5e-05_comparison.json`。相比第 80 项，此案例的多数差值有所减小，但不能据此认为每个弱互作用项、端口及实际物理模型已经收敛。
85. **重复列重建效率**：`optimization/reflected_green.py` 的 `ReflectedGreen` 对象在初始化时一次性核验并复制置换、计算代表元；之后可重复查询 `representative(target)` 并调用 `column(target, representative_column)`，避免每列重新排序和验证。原 `reconstruct_column(...)` 便捷函数仍可用。此对象只做代数重建，不检查输入代表列的来源或物理精度。
86. **只提取当前金属边的 PNGF 子矩阵**：`optimization/active_pngf.py` 从调用者提供的列读取函数按需提取当前激活边的 Green 子矩阵，求解激活边电流并恢复端口观测；空图案直接返回固定背景观测，不需要构造完整设计区稠密矩阵。`tests/test_active_pngf.py` 对空、单边、多边、全边及多激励与现有完整矩阵算法对照，也检查镜像列供给。该实现的内存仍随激活边数平方增长，尚未实现高效逐次低秩更新；它只验证代数，不保证实际 Green 列、入射场和端口响应已可用。
87. **SiC 小腔的激活子矩阵对照**：`simulation/distributed_pngf_pilot.py` 也运行激活子矩阵求解，并对比同一小腔完整离散系统的直接端口观测；5 个像素图案的观测最大绝对差为 2.534×10⁻¹³，结果位于 `output/device_model_inputs/distributed_pngf_pilot.json`。该比较不依赖先构造求解用完整 PNGF 系统矩阵，但实验仍事先构造小腔完整 Green 矩阵来供应列。不能将此小腔代数测试扩展为实际器件物理验证。61 项测试通过。
88. **只读取所需镜像条目**：`ReflectedGreen.entries(target, representative_column, rows)` 可直接读取指定行、施加镜像符号，不构造完整目标列；`evaluate_active(..., get_entries=...)` 可利用此接口仅组装激活边交互子矩阵。测试覆盖重复及乱序行、镜像条目和尺寸错误；代表列来源及完整列有限性仍由调用方负责。实际优化仍需经过数值与物理校准的列、入射场及端口数据。
89. **第 0 列进一步续算**：从累计 9728 步继续 1920 步，累计 11648 步的整体真实残差约 1.022×10⁻⁵，尚高于 1×10⁻⁵；结果状态在 `output/device_model_inputs/column_00000_multigrid-gmres_1920_distributed_ports_checkpoint_restart32_rtol1e-05.json`，轨迹在 `column0_distributed_1e-5_next_trace.jsonl`。没有输出达标列，将继续从检查点计算。
90. **按条目读取的小腔对照**：`simulation/distributed_pngf_pilot.py` 同时验证仅按需读取激活行条目的方式，5 种小腔图案与相同离散系统直接求解的端口观测最大绝对差为 2.534×10⁻¹³，数据仍在 `output/device_model_inputs/distributed_pngf_pilot.json`。该试验的列数据来自预先生成的小腔完整矩阵，仅验证所选条目计算的代数等价性。
91. **第 0 列达到 10⁻⁵ 整体残差但弱响应仍不稳定**：从 11648 步继续 384 步，累计 12032 步时真实整体残差 9.9583×10⁻⁶；状态 `output/device_model_inputs/column_00000_multigrid-gmres_768_distributed_ports_checkpoint_restart32_rtol1e-05.json`，候选列为对应 `green_column_...npy`。11648–12032 步的四点窗口内，两个端口电压互易响应最大漂移分别约 4.32%、8.05%，中间段候选磁场环流漂移约 4.32%、8.02%，结果分别记录于 `column0_distributed_response_12032_window4.json`、`column0_distributed_magnetic_12032_window4.json`。与 2×10⁻⁵ 结果相比，逐项相对差中位数约 75.5%，约 83.5% 的非零条目超过 10%，两个端口响应差约 61.8%、95.6%，详见 `column0_distributed_1e-5_vs_2e-5.json`。整体残差虽达标，弱 Green 项与端口响应仍未证明收敛；PML、端口和实际物理模型也未验证，不能将该列用于实际优化结论。
92. **较长重启长度试验**：将第 0 列 12032 步检查点分别复制为长度 32 和 48 的独立对照分支；长度 48、每 96 步保存一次，追加 384 步后真实残差 5.254×10⁻⁶，尚未达到 5×10⁻⁶；用时约 116 秒。该次 RTX 3050 的显存占用观察值约 3904 MiB，余量约 72 MiB，属于显存非常紧张的运行条件；结果在 `output/device_model_inputs/column_00000_multigrid-gmres_384_distributed_ports_checkpoint_restart48_rtol5e-06.json`。应与同起点、相同迭代预算的长度 32 分支实测比较后，才能判断加速效果；单次整体残差下降也不证明端口或弱项收敛。
93. **同起点重启长度比较**：长度 32 在相同 384 步预算、相同每 96 步检查点下，残差 9.722×10⁻⁶，用时约 107 秒；长度 48 的残差为其约 54.0%，用时约 116 秒。两个分支最终候选端口响应以长度 48 值为参考，相差约 97.6%、76.9%，详见 `output/device_model_inputs/column0_restart_benchmark_comparison.json`。这表明长度 48 在此单源、单频试验中使整体残差下降更快，但显存余量极小，且尚不能证明端口响应或其他列、频率收敛。
94. **跨 GMRES 块回收修正方向的试验入口**：`simulation/recycled_correction.py` 在内存中保留有限个修正方向及其算子像，按当前残差做正交化和最小残差投影；`simulation/device_gpu_column_probe.py --outer-history 4 --checkpoint <路径>` 可启用，输出文件名与普通求解区分。历史方向不写入检查点，重启程序后清空，检查点仍只代表近似场；`tests/test_recycled_correction.py` 检查复矩阵下残差不增、正交性及与直接解的对照。此方法尚需实际尺寸同起点比较；它不改变算子或端口，不能保证加速、物理正确或弱响应收敛。默认 `--outer-history 0` 保持原算法。
95. **长度 48 后续停滞**：从第 92 项结束点继续 960 步后，累计预算 13376、真实整体残差约 5.039×10⁻⁶，未达到 2×10⁻⁶；从 5.254×10⁻⁶ 仅小幅下降，用时约 284 秒，状态为 `output/device_model_inputs/column_00000_multigrid-gmres_960_distributed_ports_checkpoint_restart48_rtol2e-06.json`。该单源结果表明长度 48 的初期改善并未消除后续停滞。63 项测试通过。
96. **历史方向的实际同起点对照**：从第 91 项 12032 步检查点使用 restart 32、96 步分块、额外保留 4 个历史方向，384 步后真实残差 6.063×10⁻⁶，用时约 107.31 秒；普通 restart 32 的同预算残差 9.722×10⁻⁶、用时约 107.33 秒。该实验中新方案的残差为普通方案的 62.4%；一次运行中途观察显存约 3332 MiB，但这不是峰值保证。两分支端口响应以回收方案为参考相差约 76.3%、69.3%，比较记录 `output/device_model_inputs/column0_restart32_recycle_benchmark_comparison.json`。这只说明单源、单频和该迭代阶段的整体残差表现，仍须检查更长时间收敛、其他列及端口，不能作为物理验证。
97. **求解器变体来源记录**：后续 `simulation/device_gpu_column_probe.py` 结果、检查点和轨迹将附求解器源码 SHA-256 与历史容量，独立于固定背景算子指纹；更新求解器不会自动改变物理算子指纹或禁止用旧近似场续算。历史方向仍不跨程序恢复。回收修正增加非有限算子像的拒绝检查；正在运行的旧进程使用启动时载入的代码，历史结果没有新增字段。
98. **回收方案进一步续算**：从第 96 项的检查点重启程序（历史方向重新积累）并追加 960 步，累计预算 13376，真实整体残差 3.865×10⁻⁶，尚未达到 2×10⁻⁶，用时约 264 秒，状态为 `output/device_model_inputs/column_00000_multigrid-gmres_960_distributed_ports_checkpoint_restart32_outer4_rtol2e-06.json`。同累计预算的长度 48 分支为 5.039×10⁻⁶，但两条分支在追加 960 步时的起始近似场和残差不同，不能视为严格同起点加速比。回收方案在 12992–13376 步的五点窗口，两端口候选电压互易响应分别漂移约 52.3%、50.0%，候选中间段磁场环流约 52.3%、50.1%，记录 `column0_recycled_13376_response_window5.json`、`column0_recycled_13376_magnetic_window5.json`。尽管整体残差下降，弱端口观测仍明显不稳定，实际 PNGF 尚未可靠确定。64 项测试通过。
99. **实际直通线分段端口续算入口**：`simulation/device_port_validation.py` 的分段端口模式支持独立检查点和 `--outer-history`，并在轨迹中记录候选磁场环流；分段算子源码及模式纳入指纹，禁止混用历史秩一端口检查点。示例：`python simulation/device_port_validation.py --port-model distributed --checkpoint output/device_model_inputs/straight_distributed_resume.npz --restart 32 --chunk-iterations 96 --outer-history 4 --maxiter 384 --port-trace output/device_model_inputs/straight_distributed_trace.jsonl`。历史方向不跨程序保存；分段模式仍不输出 S 参数，不把残差达标称为实际端口物理校准或 openEMS 对照。`tests/test_port_validation_fingerprint.py` 检查不同负载的指纹隔离。
100. **直通线端口波轨迹诊断**：`simulation/straight_port_trace_analysis.py <轨迹.jsonl> --window 5 --output <新结果.json>` 使用端口路径电压和各段候选磁场环流，按段中心位置线性插值到中间截面，并计算候选反射波比及窗口复数绝对漂移；`tests/test_straight_port_trace_analysis.py` 检查非均匀段插值、零入射和指纹。此输出是迭代诊断，不是验收的 S 参数或实际器件物理校准；仍需整体残差、端口、网格与边界收敛和独立对照。
101. **第 0 列更严格残差的观测诊断**：回收方案从 13376 预算继续 1920，累计 15296 时整体真实残差 2.7105×10⁻⁶，未达 1×10⁻⁶，状态 `output/device_model_inputs/column_00000_multigrid-gmres_1920_distributed_ports_checkpoint_restart32_outer4_rtol1e-06.json`。14912–15296 的五点窗口中，两端口电压互易响应最大漂移约 68.5%、66.4%，中间段磁场环流漂移约 68.5%、66.3%，分别见 `column0_recycled_15296_response_window5.json`、`column0_recycled_15296_magnetic_window5.json`。整体残差继续变小仍不能保证端口弱观测稳定。67 项测试通过；实际直通线端口源已安排独立分支试算。
102. **实际直通线分段端口首轮**：5.8 GHz、Port 1 激励，分段负载及 4 个历史方向，384 步整体真实残差 0.02257，未达 10⁻⁴；检查点 `output/device_model_inputs/straight_distributed_resume.npz` 可续算，状态 `straight_port_validation_multigrid_distributed_restart32_checkpoint_restart32_outer4_384.json`。96–384 步窗口的候选波及漂移仅供诊断，详见 `straight_distributed_first_wave_window4.json`；此时端口源未收敛，不输出验收 S 参数，也不能与 openEMS 比较得出物理结论。下一步续算并检查端口波、网格和边界。
103. **直通线端口源续算诊断**：从 384 步检查点追加 768 步，累计 1152、真实整体残差 0.01663，仍远高于 10⁻⁴；状态 `output/device_model_inputs/straight_port_validation_multigrid_distributed_restart32_checkpoint_restart32_outer4_768.json`，五点候选波窗口诊断 `straight_distributed_1152_wave_window5.json`。768–1152 步 Port 1 候选波的最大复数绝对漂移约 0.0583；端口源尚未收敛，当前候选波不是可信 S 参数，不能用于实际器件对照或优化。当前应改善端口激励求解器，再进行网格、边界、端口和独立全波比较。
104. **当前 FDTD/FDFD 网格差异**：直接检查 `output/sic_openems/model.xml` 与 `output/device_model_inputs/geometry_materials.npz`：FDTD 的 x/y/z 网格线数量为 115/91/55，范围分别为 −8～22、−13～13、−8～8.1 mm；FDFD 为 205/195/27，范围分别为 −2～16、−7～7、−2～2.1 mm。SiC 厚度方向分别为 8 段和 4 段，PML 实现及位置也不同。因此即使端口源收敛，两者当前直接差异也混合了网格和边界设置影响；不能单凭一次对比判断格林函数正确，需要分别做收敛检查或建立更一致的配置。
105. **相同输入网格的实际 openEMS 对照入口**：`simulation/openems_same_mesh.py --validate-only` 检查当前几何、像素图案及端口建立后 openEMS 网格是否仍与 FDFD 输入坐标一致；不带该选项时输出到全新 `output/sic_openems_same_mesh/`，不覆盖已有结果。使用相同网格及 8 层 PML 对应边界位置，并不意味着 FDTD 与 FDFD 的 PML 离散和端口完全相同；结果仍需终止、网格及边界收敛，当前端口源 FDFD 也尚未收敛。
106. **直通线端口源出现停滞**：追加 1920 步、累计 3072 步后，真实整体残差为 0.01565065，仍远高于 10⁻⁴；2112 步时约 0.01580293、2496 步约 0.01565121，后期下降已明显停滞。状态 `output/device_model_inputs/straight_port_validation_multigrid_distributed_restart32_checkpoint_restart32_outer4_1920.json`，最后五点的候选波轨迹汇总为 `straight_distributed_3072_wave_window5.json`。候选波短窗口变化小不代表正确：整体方程仍未收敛，不能以此通过端口或物理验证。下一步应改进预条件或求解策略；相同输入网格的 openEMS 试验独立运行。
107. **同输入网格 openEMS 正在运行**：`simulation/openems_same_mesh.py --validate-only` 验证端口建立后 205×195×27 条输入网格线保持一致。随后实际启动 Port 1 时域仿真，最近检查时 Python 进程 PID 32664 仍在运行，日志 `output/sic_openems_same_mesh_run.log`；此 PID 是当次进程状态，不是持续有效的标识。应检查进程是否仍存在及日志终止状态，不能仅凭本记录重启；输出完成前不存在可信 S 参数，且同网格不等于 PML 与端口离散完全一致。67 项测试通过。
108. **直通线残差定位入口**：`simulation/straight_residual_probe.py --checkpoint <直通线分段端口检查点.npz> --output <新结果.json>` 重新构造暂定算子并核对完整系统指纹，独立计算真实残差，统计各电场分量、x 方向区域、信号金属所在平面切向边和端口边的残差平方范数占比。该诊断只用于定位离散方程的残差，不能把它当成场误差分布或物理验证。
109. **3072 步直通线残差定位**：独立重算得到相同整体残差 0.01565065；残差平方范数中 Ex、Ey、Ez 份额分别约 3.13%、20.06%、76.80%，沿 x 处于优化区跨度内的份额约 90.67%，两个端口边合计约 0.056%，详见 `output/device_model_inputs/straight_distributed_3072_residual_probe.json`。这些只描述当前离散残差的位置和分量，不等于真实场误差的分布；可据此考虑针对 Ez 和区域传播的预条件试验，但不能保证改进。
110. **直通线 z 分量校正试验入口**：`simulation/device_port_validation.py` 允许在分段端口模式下试验已有 `--z-correction`。若从未使用 z 校正的已存在检查点继续，需显式 `--allow-z-change --z-correction`，且其余系统、端口及求解器指纹仍需匹配；状态记录变更前后设置。此校正仅改变预条件器，不改变物理算子；旧秩一负载案例中它曾表现更差，不能因 Ez 残差占比较高就假定本模型会改善。
111. **Ez 校正的直通线同起点比较**：两个分支均从第 106 项的 3072 步检查点追加 288 步、restart 32 和 4 个历史方向。普通分支真实残差 0.01565053、约 98.8 秒；Ez 校正分支为 0.01548898、约 139.5 秒，结果在 `output/device_model_inputs/straight_distributed_z_benchmark.json`。这是各一次试验，期间 openEMS FDTD 也在运行，耗时仅作参考；两者均远高于 10⁻⁴。针对 Ez 的简单辅助图校正仅小幅降低残差并增加运行时间，尚不能解决端口源停滞，也不能证明物理正确性。67 项测试通过。
112. **预条件方向的单步诊断**：`simulation/straight_residual_probe.py` 支持 `--preconditioner-probe`，对当前残差计算普通预条件方向、Ez 校正方向及二者张成空间的最佳复数线性组合，并报告单步最小残差比例与小型 Gram 矩阵条件数；`tests/test_straight_residual_projection.py` 对复数直接最小二乘检查。它是单点代数诊断，不预测长迭代收敛速度，也不改变求解检查点或验证物理模型。
113. **3072 步预条件方向诊断结果**：从同一停滞残差计算一次普通预条件方向、Ez 校正方向及两者组合；最佳单步投影后的残差范数分别为原来的 0.9999999998、0.9956920、0.9956895。数据 `output/device_model_inputs/straight_distributed_3072_preconditioner_probe.json`。这表明该状态下单次普通预条件方向对残差几乎无效，Ez 校正方向可小幅改善；不代表 GMRES 后续组合方向无效，也不预测其他频率、源或预条件器的表现。68 项测试通过。
114. **加权梯度残差诊断**：`simulation/straight_residual_probe.py --gradient-decomposition --scalar-cycles 8` 使用现有标量多重网格近似分解残差的加权梯度部分和剩余部分，并记录剩余离散散度相对范数，衡量分解的近似程度。两部分在普通范数下不保证正交，比例不必相加为一；该诊断不等于物理场误差的分解。
115. **停滞残差的加权分解**：对第 106 项残差进行 64 次标量多重网格循环后，剩余离散散度范数为原值约 0.45%，加权梯度部分范数为原残差约 2.18%，其余部分范数约为原残差的 100.02%；数据在 `output/device_model_inputs/straight_distributed_3072_gradient64_probe.json`。8 循环版本的剩余散度约 18.0%，分解精度较低。此结果支持后续研究针对非梯度部分的全耦合 Maxwell 预条件，而非仅加大现有标量梯度校正；由于是加权分解，两部分普通范数不保证正交，也不能推断物理误差或单凭该结果保证特定算法有效。
116. **从其他迭代分支提取初始方向**：`simulation/device_port_validation.py` 可重复指定 `--seed-checkpoint <同方程检查点>`，将各分支场与当前初值之差作为回收方向；要求目标检查点已存在、方向数不超过 `--outer-history`，并核验系统哈希、频点、端口、阻抗及分段模式。`simulation/checkpointed_gmres.py` 在实际算子下对方向作残差最小化和正交化，线性相关方向跳过；记录结果时需重新计算真实残差。历史方向仍只驻留进程内。`tests/test_recycled_correction.py` 覆盖可直接消除残差的种子及重复方向；这一加速候选不改变方程，也不保证端口或物理模型正确。
117. **实际端口源的种子方向试验**：从 3072 步直通线检查点出发，利用第 111 项普通及 Ez 校正分支形成两条种子方向；投影后真实残差从 0.01565065 降至 0.01548878，再追加 288 步降至 0.01542962，仍远高于 10⁻⁴。状态 `output/device_model_inputs/straight_port_validation_multigrid_distributed_restart32_checkpoint_restart32_outer4_seed2_288.json`，轨迹 `straight_distributed_seed_test_trace.jsonl`。种子来自先前两次各 288 步的求解，不能把这些成本忽略，也不能把本试验当成与零成本初值的公平加速；该方案尚未解决停滞或完成物理验证。69 项测试通过。
118. **种子来源可追溯性**：后续种子模式在装入前后校验各检查点的 SHA-256，若文件装入期间变化则拒绝；运行状态保存路径、文件哈希和来源累计预算。第 117 项是此改进以前的记录，只包含种子路径。
119. **种子哈希入口实际检查**：使用 3072 步直通线场和第 111 项 Ez 分支作为单个种子，执行 32 步短试验，状态 `output/device_model_inputs/straight_port_validation_multigrid_distributed_restart32_checkpoint_restart32_outer4_seed1_32.json` 成功记录种子 SHA-256 及来源预算；残差约 0.01546，未达到 10⁻⁴。该试验验证来源记录和执行链路，不证明求解或物理收敛。
120. **节点矢量校正方向诊断**：`simulation/straight_residual_probe.py --nodal-probe` 从实际直通线检查点计算原多重网格预条件和已有节点矢量辅助校正的算子像，并分别报告单方向及组合方向的最优单步残差比例。此检查只衡量当前残差的一步投影，不能断言完整 GMRES 的长期表现，也不验证物理准确性。
121. **节点矢量方向试算**：对第 106 项的停滞残差，普通方向、节点矢量辅助方向及两者组合的最佳单步残差分别约为原来的 1.0000000、0.9996732、0.9983204，结果 `output/device_model_inputs/straight_distributed_3072_nodal_probe.json`。这些是单步投影结果；不能由此保证或排除长期迭代性能，也不表明实际端口已收敛。当前 Ez 辅助方向的单步结果约 0.995692（第 113 项），两者单步定义相同，但不能据此断言完整求解速度排序。
122. **镜像输入逐项核查**：`simulation/symmetry_material_audit.py --output <新结果.json>` 检查全部 PML 介电/磁张量单元、网格间距、PEC 自由边及设计边映射，并检查 x 镜像交换端口、y 镜像保持端口及 z 向边符号；输出前核对已有映射文件的哈希。该核查补充随机向量试验，但只针对当前暂定离散环境，不证明实际物理精度或单列数值收敛。
123. **当前镜像输入核查结果**：x 方向最大网格间距相对差约 4.79×10⁻¹⁵、y 方向为零；介电与逆磁张量在 x、y 反射下逐项差均为零，两个端口及方向映射通过检查。结果 `output/device_model_inputs/symmetry_material_audit.json`；它支持当前理想单层模型的镜像代数，但不保证端口弱响应收敛或验证实际物理环境。70 项测试通过。
124. **补充残差方向诊断**：`simulation/straight_residual_probe.py --preconditioner-probe` 除现有梯度和 Ez 校正外，还比较直接残差方向、Jacobi 方向及它们的组合在当前方程上的最优单步投影；方向好坏不等同于长期迭代性能。
125. **块间残差校正试验入口**：`simulation/residual_augmentation.py` 依次对原残差、Jacobi 和 Ez 辅助方向进行复数最小残差线搜索；`simulation/device_port_validation.py --checkpoint <路径> --residual-augmentation` 可在每个 GMRES 块之间启用，并独立复核实际残差，不接受使其增加的校正。`tests/test_residual_augmentation.py` 检查复矩阵上的残差不增及与直接解一致。此实验方法增加算子及预条件调用，尚需实际同起点、同预算对照，默认不开启；不能将其当作已验证的求解器或物理模型。
126. **块间残差校正实际对照**：从第 106 项的 3072 步检查点追加相同的 288 步，普通分支真实残差为 0.01565053、约 98.8 秒；启用块间残差校正为 0.01533526、约 101.7 秒，结果 `output/device_model_inputs/straight_distributed_augmentation_benchmark.json`。两者仍远高于 10⁻⁴；单次试验期间 FDTD 同时运行，耗时仅供参考。该候选只带来小幅改善，未解决端口源停滞或完成物理验证。72 项测试通过。
127. **同网格 openEMS 终止审核及绘图**：`simulation/openems_termination_audit.py <日志> --output <新结果.json>` 区分时步上限、能量门槛和未确认终止；`tests/test_openems_termination_audit.py` 覆盖这些情况。`simulation/plot_same_mesh_diagnostic.py` 在已核查为时步截断的同网格数据上绘制 S 参数幅值，并在图中明确标注末态能量和未达到的目标；图像放在 `output/sic_openems_same_mesh/`，不是通过物理验证的结果。
128. **同网格 openEMS 完成但未达到能量门槛**：该进程在 100000 步上限结束，日志明确报告未达到 −50 dB；末态能量为 −41.18 dB，总耗时约 2426 秒。终止审核 `output/sic_openems_same_mesh/termination_audit.json`，时域截断候选曲线 `output/sic_openems_same_mesh/s_parameters_time_truncated.png`，复数数据 `output/sic_openems_same_mesh/s_parameters.csv`。功率和最大约 1.00015 不能替代时域、网格、PML 和端口收敛验证；不能将此结果用于判定 FDFD 或实际 PNGF 正确。下一步应提高时间步预算并比较不同终止截断、排查慢衰减，同时改善 FDFD 端口源求解。
129. **同次 FDTD 端口时域截断诊断**：`simulation/openems_time_truncation.py --output <新结果.json>` 使用 openEMS 的时域离散傅里叶实现，对同一次仿真的 50%、75%、90%、100% 时长分别提取复数候选端口波；首先核对全时长复数数据与原 CSV 一致。`tests/test_openems_time_truncation.py` 检查端口波比及零入射拒绝。这只是同一有限时长数据的内部诊断，不能代替更长时域仿真，也不证明网格、PML 或端口收敛。
130. **时域截断实测**：全时长从原始探针重算的复数波与 CSV 最大差 4.04×10⁻¹⁶；90% 与 100% 时长截断在 0.5–12 GHz 已采样频点上，S11、S21 复数差最大分别约 8.81×10⁻⁵、1.43×10⁻⁴；75% 与 100% 的最大差约 0.00102、0.000842。结果及输入探针哈希位于 `output/sic_openems_same_mesh/time_truncation_diagnostic.json`。这些量只比较一次有限运行的嵌套截断，既不是后续时间尾部误差上界，也不能覆盖原始 −50 dB 门槛未达、网格及边界未收敛。74 项测试通过。
131. **更长时域试验入口**：`simulation/openems_same_mesh.py` 支持 `--max-steps` 和 `--threads`，例如 `--max-steps 300000 --threads 8 --output output/sic_openems_same_mesh_long`。该程序从头运行，使用新目录，禁止覆盖现有结果；并非从此前 100000 步恢复。应在完成后审核日志中的实际终止原因，并比较复数端口数据；即便达到能量门槛，也仍需网格、边界和端口验证。
132. **更长时域作业已启动**：使用上述 300000 步上限、8 线程及新目录启动，启动后检查时 Python 进程 PID 18796 正在运行并已进入 FDTD 步进，日志 `output/sic_openems_same_mesh_long_run.log`；PID 仅反映当次状态。应先检查现有进程和日志，不能因未看到结果文件而重复启动。该次从零开始，最终是否达到 −50 dB 尚未知。
133. **截断灵敏度图**：`simulation/plot_time_truncation.py` 根据第 130 项数据绘制不同时长相对完整记录的最大复数差，图 `output/sic_openems_same_mesh/time_truncation_sensitivity.png` 明确标注同一次运行内比较，不将其作为尾部误差上界。
134. **长时域模型一致性检查**：正在运行的长时域作业与 100000 步作业的 `model.xml` SHA-256 均为 `947110f72905fa59c6de074216ec1040ea81d32ea6b1e17ba2b23c3e9699bd11`，说明已写出的连续结构及网格文件逐字节一致；该检查不证明时域波形、求解器运行设置或最终结果一致。长作业仍需按日志核对终止状态及后续响应。
135. **长时域早期日志对照**：截至当次检查，共 17 个相同时间步的日志能量可比较，范围 730–12410 步，日志显示精度下的最大相对差为零；记录 `output/sic_openems_same_mesh_long/early_energy_log_comparison.json`。日志能量经过舍入，该检查不能证明场、端口波或最终结果逐项一致，也不表示时域收敛。

镜像列比较运行方式：`python simulation/compare_reflected_columns.py --source-column <原列.npy> --mirror-column <直接求解的镜像列.npy> --source-status <原列.json> --mirror-status <镜像列.json> --probe output/device_model_inputs/device_reflection_probe.json --mapping output/device_model_inputs/device_reflection_candidate.npz --axis x --output <新的结果.json>`。输入应使用相同模型的已达各自残差门槛的列；输出路径不能已存在。

ADS 对照不是实现 PNGF 的强制前置条件：可以先并行适配 PNGF，并在小模型上与相同离散系统的直接求解核对，再对优化出的候选使用 ADS 独立验证。若延后 ADS 对照，模型或端口不一致可能到优化之后才暴露；早期直通线对照是降低返工的可选检查。

## 当前版图与材料参数

以下是当前配置与保存的初始像素矩阵，不代表已经完成电磁建模或验证。长度单位均为 mm；x 为传输方向，y 为横向。

| 项目 | 当前设定 | 说明 |
|---|---|---|
| 介质板材 | SiC | 简化模型；上方为空气，不考虑 SiN 或其他信号金属层 |
| 相对介电常数 | 9.7 | 根据提供的工艺库截图 |
| 介质厚度 | 0.1 mm（100 μm） | 根据工艺库截图 |
| 介质板平面尺寸 | 14 × 10 mm | x：0～14，y：−5～5 |
| 介质损耗角正切 | 截图标示 0.001 | 已记录为参考值；当前仿真脚本仍使用无损介质，尚未实现该损耗 |
| 底层地板 | 假设完整理想地板 | 尺寸 14 × 10 mm；这是仿真假设，需核对实际工艺背面边界 |
| 信号金属层 | M1，厚 0.0004 mm（0.4 μm） | 截图所示厚度已记录；导电率未知，仿真脚本仍使用零厚度 PEC |
| 像素尺寸 | 0.08 × 0.08 mm（80 × 80 μm） | 顶层金属设计单元，不等同于电磁仿真网格 |
| 像素阵列 | x 方向 50 列，y 方向 51 行，共 2550 格 | 像素区 x：5～9，y：−2.04～2.04；尺寸 4 × 4.08 mm |
| 当前金属图案 | 750 个金属像素，15 行 × 50 列 | 顶层直通线，占 x：5～9、y：−0.60～0.60 mm；尚未优化 |
| 输入和输出连接块 | 各 0.08 × 0.08 mm | 连接像素区左右中心；输入 x：4.92～5，输出 x：9～9.08，y：−0.04～0.04 |
| 馈电块 | 两端各 0.1 × 0.1 mm | 均以 y = 0 为中心；输入 x：4.82～4.92，输出 x：9.08～9.18，y：−0.05～0.05 |
| 端口位置 | Port 1 示意为 (4.87, 0)，Port 2 示意为 (9.13, 0) | 馈电块中心；图中为平面示意，集总端口设置仍待仿真验证 |
| 端口参考阻抗 | 50 Ω | 不是馈线特性阻抗的测量或计算结果 |
| 空气区、边界及网格 | 已建立初步候选网格和 PML | 尚需验证空气余量、PML、网格及频率收敛 |

简化叠层从上到下为：空气、M1 像素金属与馈线、0.1 mm SiC、假设的理想底部地板；不包含 SiN、M0、M2、M3 或过孔。当前平面图为 `picture/actual_copper.png`，矩阵和坐标分别保存在 `output/pixel_baseline/grid.json`、`output/pixel_baseline/pixels.csv`。底部理想地板是仿真假设，不表示工艺背面金属已确认。

在 VS Code 选择 Python 3.10 或更高版本，然后在工程根目录的终端运行 `python baseline/main.py`。该基线无需第三方包。输出位于 `output/`：各段起点、长度、宽度与估算阻抗；0.05–12 GHz 的 S 参数；优化参数与评分。

## 代码文件清单

以下列出工程自行编写的全部代码；`tools/` 中的第三方程序和示例不计入清单。新增、删除、移动或修改文件职责时，应同步更新本表和相关运行命令；维护规则见 `AGENTS.md`。

| 文件 | 分类 | 作用 |
|---|---|---|
| `baseline/main.py` | 传输线基线 | 用无损准 TEM 级联模型搜索七段阶梯阻抗线，输出尺寸和响应；不进行全波仿真。 |
| `geometry/pixel_design.py` | 像素几何 | 读取几何配置、生成初始直通线矩阵、提供像素组翻转并导出坐标。 |
| `geometry/yee_pixel_map.py` | 像素几何 | 建立当前版图的像素与共享切向 Yee 边映射及稠密矩阵内存估算。 |
| `geometry/device_mesh_plan.py` | 像素几何 | 依据当前尺寸生成非均匀网格计划和三维规模估算。 |
| `geometry/device_edge_map.py` | 像素几何 | 为非均匀设计面生成像素—边映射，并标记固定馈线共边。 |
| `geometry/device_design_dof.py` | 像素几何 | 将设计面边映射到三维 PEC 消元自由度，验证固定馈线共边。 |
| `simulation/first_openems.py` | 全波仿真 | 将保存的像素矩阵建立为理想金属片，尝试双集总端口 FDTD 并导出 S 参数；结果需收敛及交叉验证。 |
| `simulation/openems_same_mesh.py` | 全波仿真 | 在 FDFD 相同输入网格上建立独立 openEMS 直通线或无优化区金属背景试验，支持恢复后处理。 |
| `simulation/compare_same_mesh_times.py` | 仿真结果分析 | 比较同输入模型不同仿真时长的复数 S 参数并绘图。 |
| `simulation/openems_termination_audit.py` | 结果诊断 | 根据日志区分能量门槛与最大时步终止。 |
| `simulation/plot_same_mesh_diagnostic.py` | 结果诊断 | 绘制并标记同网格未收敛的 FDTD 曲线。 |
| `simulation/openems_time_truncation.py` | 结果诊断 | 比较同次 openEMS 端口波在不同时长截断下的变化。 |
| `simulation/plot_time_truncation.py` | 结果诊断 | 绘制有限运行中不同时长截断的响应差异。 |
| `simulation/scalar_pngf_demo.py` | 自主方法验证 | 自建二维标量波方程，对 20 次变化比较 PNGF、低秩更新和直接求解；不是全波电磁模型。 |
| `simulation/vector_maxwell_demo.py` | 自主方法验证 | 构造周期同位三维矢量 curl-curl 玩具系统，对照 PNGF 和直接求解；不是 SiC 器件求解器。 |
| `simulation/gpu_batch_check.py` | GPU 验证 | 在小型合成复数矩阵上检查 GPU 分批预计算与 CPU 的一致性。 |
| `simulation/yee_topology.py` | 全波基础 | 构造三维 Yee 网格顶点—边与边—面稀疏关联矩阵；尚非电磁求解器。 |
| `simulation/yee_cavity.py` | 全波基础 | 构造均匀网格、z 向分层及 PEC 外壁的三维 Yee 频域稀疏算子。 |
| `simulation/yee_rectilinear.py` | 全波基础 | 构造非均匀网格、逐单元介电值与水平 PEC 片的 Yee 算子；外壁仍为 PEC。 |
| `simulation/device_model_inputs.py` | 全波基础 | 依据当前尺寸生成有限 SiC/空气体素、固定金属片及候选端口数据，尚不求解。 |
| `simulation/pml_material.py` | 全波基础 | 构造实验性的坐标拉伸吸收层对角等效材料参数。 |
| `simulation/pml_waveguide_check.py` | 全波基础验证 | 比较波导短域吸收层、短域 PEC 和长域数值参考。 |
| `simulation/yee_matrix_free.py` | 全波基础 | 用 NumPy/CuPy 数组实现 Yee 系统的无显式矩阵作用，尚不是线性求解器。 |
| `simulation/gpu_yee_check.py` | GPU 验证 | 在小网格对比 GPU 无矩阵作用和 GMRES 解与 CPU 稀疏装配结果。 |
| `simulation/iterative_solver.py` | 全波基础 | CPU/GPU GMRES、BiCGSTAB、有限历史 GCR 和真实残差检查；实际端口源尚未收敛。 |
| `simulation/checkpointed_gmres.py` | 全波基础 | 分块 GMRES 与原子检查点存取，检查点是未必收敛的续算状态。 |
| `simulation/recycled_correction.py` | 全波基础 | 实验性复用有限修正方向与算子像，减少重启后丢失的信息。 |
| `simulation/residual_augmentation.py` | 全波基础 | 实验性在求解块之间应用残差最小化校正。 |
| `simulation/straight_port_trace_analysis.py` | 结果诊断 | 从直通线检查点估计候选端口波及其窗口漂移。 |
| `simulation/straight_residual_probe.py` | 结果诊断 | 核对系统指纹并定位直通线端口源残差的分量与区域。 |
| `geometry/yee_reflection.py` | 几何映射 | 建立有向 Yee 边镜像置换和候选 Green 列镜像。 |
| `optimization/reflected_green.py` | 优化基础 | 按设计边镜像代表列重建候选 Green 列。 |
| `optimization/active_pngf.py` | 优化基础 | 按需提取激活边子矩阵并求解 PNGF 观测。 |
| `simulation/device_reflection_probe.py` | 实际模型验证 | 对暂定实际算子执行有向镜像随机向量检查并保存候选映射。 |
| `simulation/symmetry_material_audit.py` | 实际模型验证 | 逐项检查当前 PML 张量、网格和端口的镜像一致性。 |
| `simulation/reflect_device_checkpoint.py` | 实际模型验证 | 核对来源并将完整近似场反射为镜像源的待验证初值。 |
| `simulation/compare_reflected_columns.py` | 结果诊断 | 核对指纹并比较直接求解和镜像重构的列与端口响应。 |
| `simulation/port_trace_analysis.py` | 结果诊断 | 检查同源端口轨迹并量化窗口内复响应漂移。 |
| `simulation/lumped_ports.py` | 全波基础 | 候选 z 向集总端口加载、激励及电压波归一化；尚未与独立端口模型校准。 |
| `simulation/distributed_ports.py` | 全波基础 | 生成恒定横向对偶面积假设下的分段电阻候选负载，尚未校准 openEMS。 |
| `simulation/port_model_pilot.py` | 求解诊断 | 在小型 SiC PEC 腔中用直接求解比较两种候选端口负载。 |
| `simulation/port_field_current.py` | 全波基础 | 从未加载 Yee 算子恢复候选对偶面磁场环流，方向和物理端口尚未校准。 |
| `simulation/reciprocal_observation.py` | 全波基础 | 对复对称系统的同源观测计算一阶互易残差修正；剩余误差未知。 |
| `simulation/single_pixel_direct_check.py` | 实际模型验证 | 比较实际网格单像素 Green 预测与约束后的三维直接迭代解，支持选择源并输出设计场及候选端口变化量误差。 |
| `simulation/port_fdtd_pilot.py` | 求解诊断 | 在独立目录比较相同输入网格的小 SiC 腔 FDTD 与 FDFD 候选端口观测。 |
| `simulation/distributed_pngf_pilot.py` | 求解诊断 | 在小 SiC PEC 腔中对照分段端口 PNGF 与不同像素图案的直接求解。 |
| `simulation/port_reciprocity.py` | 全波基础 | 在复对称算子及相同端口定义下，将单位设计边源的端口电压换算为候选端口激励的设计边响应。 |
| `simulation/column_tolerance_analysis.py` | 实际模型验证 | 按响应强度分组比较同源 Green 列的不同求解容差，统计复数差异。 |
| `simulation/pyamg_scalar_pilot.py` | 求解诊断 | 比较真实网格 SiC 薄层子域标量图问题上的多重网格，非完整电磁求解。 |
| `simulation/pyamg_gradient.py` | 全波基础 | 构建 PEC 约束标量图并调用 CPU PyAMG；GPU 路径需要主机与设备传输。 |
| `simulation/nodal_auxiliary.py` | 全波基础 | 节点矢量到 Yee 边的实验性插值与正定辅助校正，不是完整 AMS。 |
| `simulation/straight_connectivity.py` | 实际模型验证 | 检查保存的直通图案、馈点及地板的 Yee 连接拓扑。 |
| `simulation/cross_solver_model_audit.py` | 实际模型验证 | 比较保存的 openEMS XML 与当前 FDFD 关键几何、网格及端口配置。 |
| `simulation/device_port_plan.py` | 全波基础 | 将目标器件馈电位置映射到初步三维 Yee 网格，仅生成索引。 |
| `simulation/sic_port_pilot.py` | 全波基础验证 | 在封闭的小型 SiC 双端口腔中对比 PNGF 与直接求解，并检查互易和幺正性。 |
| `simulation/device_gpu_operator_probe.py` | 实际模型验证 | 对当前尺寸的暂定 GPU 算子执行一次矩阵向量作用并检查资源和有限性。 |
| `simulation/device_gpu_column_probe.py` | 实际模型验证 | 求指定设计边候选 Green 列或固定背景端口激励响应，可记录互易端口耦合，严格检查残差。 |
| `simulation/design_residual_probe.py` | 求解诊断 | 重新计算第 11700 设计边检查点残差及分布，并测试馈线邻域局部校正方向。 |
| `simulation/local_block_correction.py` | 求解诊断 | 以原算子的限制子块近似求解局部残差，并在完整原方程上优化校正系数。 |
| `simulation/yee_local_sparse.py` | 全波基础 | 利用 Yee 面权重和原算子对角线装配指定自由度的精确稀疏主子块。 |
| `simulation/green_column_catalog.py` | 实际模型验证 | 以真实残差、有限值、数组存在性和完整共同来源指纹筛选当前可用 Green 列，并写出 PNGF 输入目录。 |
| `simulation/extract_green_submatrix.py` | 实际模型验证 | 从同一来源的目录化 Green 列抽取指定设计自由度子矩阵，并给出转置互易诊断。 |
| `simulation/queue_green_screening.py` | 实际模型验证 | 在一张 GPU 上串行求解缺失的 Green 列，每列独立验收并刷新目录；可选择内存不足时等待重试。 |
| `simulation/check_green_reciprocity.py` | 实际模型验证 | 检查列的来源及对应互易项，`--current` 强制核对当前列的指纹、参数和残差；不证明整个矩阵或物理精度。 |
| `simulation/device_port_validation.py` | 实际模型验证 | 对实际直通图案求端口响应并与 openEMS 参考比较；支持未收敛场断点续算及诊断轨迹。 |
| `simulation/device_harmonic_diagnostics.py` | 求解诊断 | 测量当前实际网格上浮置导体模式的标量调和延伸残差，排查预条件器。 |
| `simulation/device_residual_diagnostics.py` | 求解诊断 | 分析直通线端口未收敛时真实残差的方向及高度分布，不输出电磁结果。 |
| `simulation/gradient_preconditioner.py` | 全波基础 | 用 PEC 兼容梯度子空间及标量迭代提供实验性预条件；实际模型仍在验证。 |
| `simulation/scalar_multigrid.py` | 全波基础 | 以聚合 Galerkin 粗图和 V-cycle 近似求解梯度子空间标量问题。 |
| `simulation/conductor_modes.py` | 全波基础 | 构造固定 PEC 连通分量的实验性浮置导体粗空间校正。 |
| `simulation/vector_preconditioner.py` | 全波基础 | 构造三个 Yee 电场分量的实验性辅助图校正。 |
| `simulation/mixed_krylov.py` | 求解器实验 | 以单精度保存 Krylov 基向量、双精度执行算子及真实残差检查的 GMRES 块。 |
| `simulation/gpu_vector_check.py` | GPU 验证 | 检查小规模 GPU 分量辅助预条件解与 CPU 直接解。 |
| `simulation/sic_cavity_pilot.py` | 全波基础验证 | 在小型 SiC/空气封闭 PEC 腔中分批预计算并验证设计边响应，不是实际器件模型。 |
| `simulation/plot_s_parameters.py` | 结果可视化 | 读取当前 SiC 仿真 CSV，绘制 S11、S21 及目标阈值，保存到仿真输出目录。 |
| `optimization/objective.py` | 优化与评分 | 检查频段覆盖并根据 S 参数计算指标惩罚与最差值；尚未连接求解器。 |
| `optimization/pngf_core.py` | PNGF 矩阵核心 | 针对外部提供的线性系统预计算响应、计算二进制约束和 Woodbury 更新；不生成电磁模型或 S 参数。 |
| `optimization/pngf_dbs.py` | 优化搜索 | 对非重叠自由度组实施 DBS，使用 PNGF 低秩更新，尚未接入真实电磁模型。 |
| `optimization/batched_green.py` | 分批预计算 | 对外部提供的线性求解函数逐批构造投影矩阵并写盘，支持断点及模型指纹校验。 |
| `optimization/gpu_dense.py` | GPU 求解接口 | 小规模稠密矩阵的 CuPy 求解适配器，完整矩阵需放入显存，不适用于完整三维 Maxwell 问题。 |
| `picture/plot_actual_copper.py` | 可视化 | 读取已保存的像素矩阵，绘制实际金属分布、完整网格及输入输出馈线和端口示意。 |
| `tests/test_basics.py` | 测试 | 验证初始阵列、像素组翻转和目标函数的基本行为。 |
| `tests/test_pngf.py` | 测试 | 将随机复数系统上的 PNGF 与完整约束系统直接求解和低秩更新比较。 |
| `tests/test_scalar_pngf.py` | 测试 | 验证二维标量模型的空、满和交替约束与直接求解一致。 |
| `tests/test_vector_pngf.py` | 测试 | 验证矢量玩具模型的约束和 PNGF 输出与直接求解一致。 |
| `tests/test_yee_pixel_map.py` | 测试 | 验证共享边映射及相邻像素状态的逻辑或。 |
| `tests/test_batched_green.py` | 测试 | 验证分批结果、异常中断续算和模型指纹检查。 |
| `tests/test_yee_topology.py` | 测试 | 检查三维有向关联、curl(grad)=0 和设计平面编号。 |
| `tests/test_yee_cavity.py` | 测试 | 检查均匀 PEC 腔离散本征频率与分层矩阵基本性质。 |
| `tests/test_yee_rectilinear.py` | 测试 | 检查非均匀算子退化到均匀腔及内部金属片消元。 |
| `tests/test_device_mesh_plan.py` | 测试 | 检查当前像素、基板和馈电块的网格对齐。 |
| `tests/test_device_edge_map.py` | 测试 | 检查非均匀像素共享边覆盖和固定馈线共边。 |
| `tests/test_device_model_inputs.py` | 测试 | 检查有限 SiC 材料分布、固定金属片和馈点坐标。 |
| `tests/test_pml_material.py` | 测试 | 检查坐标拉伸恒等情形与张量基本关系。 |
| `tests/test_pml_waveguide.py` | 测试 | 在单一波导案例中检查吸收层相对短 PEC 域改善。 |
| `tests/test_yee_matrix_free.py` | 测试 | 对含非均匀网格、吸收层与 PEC 片的小模型比较矩阵作用与稀疏装配。 |
| `tests/test_iterative_solver.py` | 测试 | 检查 CPU 无矩阵 GMRES 与小规模稀疏直接求解一致。 |
| `tests/test_lumped_ports.py` | 测试 | 检查端口边索引、代数匹配和互易性。 |
| `tests/test_distributed_ports.py` | 测试 | 检查分段电阻串联阻值、均匀场等效条件及一般场下的差异。 |
| `tests/test_port_field_current.py` | 测试 | 检查磁场环流、显式 curl 及离散安培平衡一致性。 |
| `tests/test_reciprocal_observation.py` | 测试 | 用可直接求解的复对称系统验证观测修正和二次余项恒等式。 |
| `tests/test_single_pixel_direct_check.py` | 测试 | 检查零场约束投影算子与小型直接约化系统的一致性。 |
| `tests/test_distributed_pngf_pilot.py` | 测试 | 检查双端口 S 参数按各自入射波归一化及零入射保护。 |
| `tests/test_device_port_plan.py` | 测试 | 检查目标模型的端口路径索引和长度。 |
| `tests/test_device_design_dof.py` | 测试 | 检查设计区域自由度与 PEC 消元及馈线共享边一致。 |
| `tests/test_gradient_preconditioner.py` | 测试 | 检查离散梯度伴随、PEC 和小系统预条件求解。 |
| `tests/test_green_reciprocity.py` | 测试 | 检查互易项比较采用转置而非共轭转置。 |
| `tests/test_port_reciprocity.py` | 测试 | 用复对称端口加载小系统直接求解核对互易提取和候选源系数。 |
| `tests/test_column_tolerance_analysis.py` | 测试 | 检查容差分析的幅度分组、零值和复数差异。 |
| `tests/test_green_column_catalog.py` | 测试 | 检查 Green 列目录的残差分级、重复源优选和混合来源拒绝。 |
| `tests/test_local_block_correction.py` | 测试 | 检查局部子块校正与直接解及完整残差不增。 |
| `tests/test_yee_local_sparse.py` | 测试 | 将稀疏主子块作用与矩阵自由 Yee 算子限制作用比较。 |
| `tests/test_extract_green_submatrix.py` | 测试 | 检查 Green 子矩阵的列/行提取、转置互易约定和无效源拒绝。 |
| `tests/test_queue_green_screening.py` | 测试 | 检查代表 Green 列队列的顺序、已验收跳过和无效源拒绝。 |
| `tests/test_checkpointed_gmres.py` | 测试 | 检查求解中断恢复、来源不匹配拒绝、对称缩放及与直接解的一致性。 |
| `tests/test_recycled_correction.py` | 测试 | 检查复数残差投影和回收求解对直接解的一致性。 |
| `tests/test_residual_augmentation.py` | 测试 | 检查块间校正的残差下降与直接解一致性。 |
| `tests/test_port_validation_fingerprint.py` | 测试 | 检查直通线秩一与分段端口检查点的指纹隔离。 |
| `tests/test_straight_port_trace_analysis.py` | 测试 | 检查候选波计算、端口插值与来源校验。 |
| `tests/test_straight_residual_projection.py` | 测试 | 检查残差方向投影与复数最小二乘一致。 |
| `tests/test_openems_termination_audit.py` | 测试 | 检查时步上限、门槛及未确认终止分类。 |
| `tests/test_openems_time_truncation.py` | 测试 | 检查端口时域波分解及零入射拒绝。 |
| `tests/test_yee_reflection.py` | 测试 | 检查小模型镜像交换性、列复用与非对称索引拒绝。 |
| `tests/test_symmetry_material_audit.py` | 测试 | 检查材料张量镜像误差和无效值拒绝。 |
| `tests/test_reflected_green.py` | 测试 | 检查带符号镜像列的按需重建与非法映射拒绝。 |
| `tests/test_active_pngf.py` | 测试 | 验证激活子矩阵算法与完整 PNGF 的结果一致。 |
| `tests/test_compare_reflected_columns.py` | 测试 | 检查镜像列、端口交换和来源校验。 |
| `tests/test_port_trace_analysis.py` | 测试 | 检查端口响应漂移计算及模型、顺序校验。 |
| `tests/test_pyamg_scalar_pilot.py` | 测试 | 检查 SiC 子域标量图的稀疏矩阵与算子一致及正性。 |
| `tests/test_pyamg_gradient.py` | 测试 | 检查 PyAMG 标量矩阵与离散梯度一致及预条件求解与直接解一致。 |
| `tests/test_nodal_auxiliary.py` | 测试 | 检查节点插值伴随、正定近似和小模型直接解。 |
| `tests/test_straight_connectivity.py` | 测试 | 检查接触和分离的金属片的离散连通性。 |
| `tests/test_cross_solver_model_audit.py` | 测试 | 用保存的几何 XML 检查像素状态变化可被审计发现。 |
| `tests/test_scalar_multigrid.py` | 测试 | 检查固定节点下的 Galerkin 粗细层关系和 V-cycle 残差改善。 |
| `tests/test_conductor_modes.py` | 测试 | 检查浮置 PEC 模式的零切向约束与小系统粗空间校正。 |
| `tests/test_vector_preconditioner.py` | 测试 | 检查小系统中的分量辅助预条件解与稀疏直接解。 |
| `tests/test_mixed_krylov.py` | 测试 | 对照小复矩阵直接解及混合存储求解的真实残差。 |
| `tests/test_pngf_dbs.py` | 测试 | 验证 DBS 单调改善、局部停止条件和独立直接求解一致性。 |

`config/` 保存配置，`output/` 保存生成数据，`picture/` 保存当前图像，`tools/` 保存独立运行环境。README 是随工程修改同步维护的清单，不会自行监控文件变化。

目标：0.5–5.8 GHz 的 S11 ≤ −15 dB、S21 ≥ −1.5 dB；8–12 GHz 暂定 S21 ≤ −20 dB。两端参考阻抗 50 Ω。`baseline/main.py` 是独立的旧 RO4350B 七段阶梯阻抗演示，并未适配 SiC；输出不代表当前设计。随机种子固定；输出是否达标须查看结果，优化不保证达标。

旧传输线基线采用无损准 TEM 近似和理想传输线级联：忽略金属厚度、介质和导体损耗、阶跃不连续性、辐射及耦合，不能作为当前 SiC 设计的全波结果或加工尺寸。

下一阶段：继续验证实际尺寸模型的端口、边界和数值收敛，再扩展 PNGF 预计算；小腔已实现全波离散试验和 PNGF 低秩更新，但实际器件完整 PNGF 和优化尚未完成。

像素化版本的几何定义保存在 `config/pixel_geometry.json`：像素 80 μm × 80 μm（0.08 mm），传输方向 50 列、横向 51 行，共 2550 个像素，优化区 4 × 4.08 mm；基板和完整地板 14 × 10 mm。两端各有一个 80 μm 方形连接块和一个 100 μm 方形馈电块，端口暂定于馈电块中心。50 Ω 是端口参考阻抗，并非馈电结构的已验证特性阻抗。该馈电结构已有探索性全波试算，但尚未完成数值收敛、端口校准和制造可行性验证。配置不会自动改变已有像素矩阵；该文件仅定义几何，不改变现有阶梯阻抗脚本的结果。

运行 `python geometry/pixel_design.py` 会按当前 80 μm 馈线宽度重新生成 **1 行**中心直通线，并覆盖现有 **15 行**直通线矩阵；绘图及现有仿真不需要重新生成矩阵，若要保持当前版图请勿运行该生成命令。CSV 的行号沿 y 正方向增长；均为毫米。当前像素图和绘图脚本保存在 `picture/`；运行 `python picture/plot_actual_copper.py` 可基于保存的矩阵重新生成图片，需要 matplotlib。运行 `python -m unittest discover -s tests` 检查工程测试。探索性电磁仿真已建立，但尚未接入实际 PNGF 自动优化，不能据此声称滤波器达标。

工程内 `tools/python313/tools/python.exe` 与 `tools/openems-package/openEMS` 构成独立的 openEMS 0.37.0 环境。运行前在 PowerShell 设置 `$env:CSXCAD_INSTALL_PATH = (Resolve-Path '.\tools\openems-package\openEMS').Path`，再调用该 Python。官方平行板示例已运行成功，输出在 `output/Parallel_Plate_WG`；这只验证求解器可运行，不是滤波器仿真。下一步建立带端口的微带直通线，与 ADS 对比并做网格收敛。



136. **长时域结果恢复**：openEMS 在 163520 步报告达到 −50 dB 门槛，末次记录为 −50.13 dB。求解生成了端口文件，但相对路径导致后处理失败；`simulation/openems_same_mesh.py` 已改用绝对输出路径，并支持 `--postprocess-only` 从原始端口文件恢复数据，无需重新仿真。达到时间门槛不代表网格、边界及端口模型已验证。

137. **长时域结果对照**：端口结果已恢复，实际停止原因记录于 `output/sic_openems_same_mesh_long/termination_audit.json`。两次模型 XML 的 SHA-256 一致；在 0.5–12 GHz 采样频点上，长短时域 S11 和 S21 最大复数差分别为 6.0431×10⁻⁵ 和 5.1685×10⁻⁵。`simulation/compare_same_mesh_times.py` 保存对照图和差异数据。这不证明端口、边界和网格物理正确，实际 PNGF 仍未确定。

138. **实际端口源续算**：从第 126 项块间残差校正试验的检查点复制至 `output/device_model_inputs/straight_distributed_augmentation_long.npz`，以 restart 32、外层方向 4、块间校正、追加最多 4096 步作为独立分支运行；端口轨迹为 `output/device_model_inputs/straight_distributed_augmentation_long_trace.jsonl`。启动后 PID 26232 活跃，GPU 利用率 94%；PID 仅代表当次检查。需要检查实际进程及结束结果，核查真实残差和响应，不能将检查点当作已收敛结果。

139. **实际端口源续算结果**：第 138 项追加 4096 步后达到预算上限，累计 7456 步，真实相对残差为 0.0151553，仍未达到 10⁻⁴ 门槛；起始残差为 0.0153353。运行耗时约 1117 秒，状态文件 `output/device_model_inputs/straight_port_validation_multigrid_distributed_restart32_checkpoint_restart32_outer4_aug_4096.json`，检查点和端口轨迹保留供诊断。仅增加该方案的迭代预算无法在本次试验中解决停滞，下一步应改进求解器，而不能将这些端口响应或实际格林函数视为已验证。

140. **重启长度试验入口**：`simulation/device_port_validation.py --allow-restart-change` 允许从相同物理算子与源的已有检查点切换 GMRES 重启长度，并将前后长度及原有累计预算写入状态；其余指纹仍需一致。该选项只用于求解器实验，不能改变模型或证明收敛。已从第 139 项末态复制分支执行 restart 40、追加最多 320 步；启动后 PID 14280 活跃，GPU 占用约 3574 MiB。结果尚待核验，并需同起点比较 restart 32；74 项既有测试通过，尚未证明实际求解收敛。

141. **重启长度对照进行中**：restart 40 分支从累计 7456 步继续 320 步后仍未收敛，状态文件记录真实相对残差约 0.01513、耗时 96.7 秒。已从同一检查点另起 restart 32、320 步的对照分支；两个试验的块长度分别为 120 与 128，块间方向回收和校正次数可能不同，比较反映整个配置而非单独重启长度。最终结论须等待对照完成。

142. **重启长度对照结果**：同一初始场的真实相对残差为 0.01515535，追加 320 步后 restart 40 配置为 0.01513033（约 96.7 秒），restart 32 配置为 0.01513860（约 92.9 秒）。两者均远高于 10⁻⁴，且块长度不同；本次只看到较小改善，不足以解决实际端口源停滞。两个分支的轨迹分别保存在 `output/device_model_inputs/straight_distributed_restart40_trace.jsonl` 和 `straight_distributed_restart32_control_trace.jsonl`。

143. **续算末态残差定位**：对第 139 项 7456 步场使用 `simulation/straight_residual_probe.py --preconditioner-probe` 独立重算，得到相同的真实相对残差 0.01515535。残差平方范数中 Ex、Ey、Ez 分别约占 3.04%、13.79%、83.17%，按 x 位置划分优化区范围约占 91.43%；这些是离散残差分布，不是物理场误差分布。基础、Ez、Jacobi 和原残差方向联合做一次最优投影后，范数仍为原来的 0.99986277，结果 `output/device_model_inputs/straight_distributed_7456_residual_probe.json`；该单步诊断不能断言完整迭代算法的长期表现，但提示现有校正方向不足。下一步应研究全耦合 Maxwell 预条件或不同求解方法。

144. **复移位辅助算子试验入口**：参考[时谐 Maxwell 方程系数扰动和吸收预条件研究](https://arxiv.org/abs/2504.13814)，`simulation/straight_residual_probe.py --shifted-probe` 用带人为虚部质量项的辅助算子近似求解残差，再用原始未改动的加载算子评价该方向的一步最优残差；移位不表示器件材料损耗，也不改变物理方程。该入口只测试方向，尚不构成可用预条件器，结果须结合辅助求解残差与完整迭代验证。

145. **复移位方向实测**：对第 139 项末态，虚部系数 1、内层 64 步、restart 16 的试验，辅助方程真实相对残差仍为 0.999951，未收敛；将所得方向代回原算子作最优单步投影，残差比例为 0.999951。数据在 `output/device_model_inputs/straight_distributed_7456_shifted_probe.json`。此特定近似内层求解没有提供有效方向，不排除其他移位或更强的内层预条件；不能将其作为生产方法。74 项既有测试通过。

146. **复移位辅助求解对照入口**：`simulation/straight_residual_probe.py --shifted-probe --shifted-unpreconditioned` 对相同辅助方程关闭梯度预条件，以检查第 145 项的停滞是否与预条件配置有关；仍用原方程评估方向，不改变器件模型。该对照需要实测，不能预先断言有效。

147. **复移位无预条件对照**：同一检查点、移位系数和 64 步预算下，关闭梯度预条件后辅助方程相对残差为 0.975516，仍未收敛；所得方向对原方程做一次最优投影后，残差比例为 0.971815，较第 145 项的 0.999951 有明显改善。结果 `output/device_model_inputs/straight_distributed_7456_shifted_unpreconditioned.json`。这是在当前残差上的单步诊断，并非整体求解加速或可靠端口结果；下一步需在原方程外层迭代中按成本对照验证。74 项既有测试通过。

148. **复移位块间校正试验**：`simulation/residual_augmentation.py` 新增无预条件的复移位辅助 GMRES 方向，在原始算子上沿该方向进行最小残差校正；`simulation/device_port_validation.py --shifted-augmentation` 在外层检查点块之间调用，独立重算真实残差并拒绝使残差变大的校正。辅助求解默认每次最多 64 步，需将额外代价纳入对照；这一实验不改变实际方程，也未证明实际器件收敛。小复矩阵测试核对残差下降和与直接解一致性。

149. **复移位外层试验运行中**：从第 139 项末态复制检查点 `output/device_model_inputs/straight_distributed_shifted_control.npz`，按 restart 32、外层块 128、最多追加 320 步运行复移位校正，端口轨迹保存为 `straight_distributed_shifted_control_trace.jsonl`。启动后 PID 33652 活跃；需核验实际进程和最终结果，再与第 142 项同起点外层预算对照，并计入内层额外工作。75 项测试通过。

150. **复移位外层试验结果**：从相同初态、相同外层 320 步和块长度出发，复移位校正后的真实相对残差为 0.01455321，用时约 106.6 秒；第 142 项现有块间校正为 0.01513860、约 92.9 秒。复移位方案额外执行了三个至多 64 步的内层辅助求解；本次只表明在这个检查点及预算下改善更明显，耗时受运行环境影响，不证明长期收敛或物理端口准确性。最终结果仍远高于 10⁻⁴，PNGF 尚未确定。

151. **复移位长续算运行中**：从第 150 项末态复制检查点 `output/device_model_inputs/straight_distributed_shifted_long.npz`，以外层 restart 32、块长度 128、最多追加 4096 步继续；每块额外使用至多 64 步辅助求解。端口轨迹为 `straight_distributed_shifted_long_trace.jsonl`，启动检查 PID 36752 活跃。需核验进程、真实残差、端口漂移和耗时；运行中或末态未达门槛都不代表实际 PNGF 已确定。

152. **复移位长续算结果**：追加 4096 外层步后累计 11872 步，真实相对残差从 0.01455321 降至 0.01420442，远高于 10⁻⁴，耗时约 1261 秒；每个外层块还最多消耗 64 步辅助求解。同轮首末候选端口路径电压复数差除以末态幅值，Port 1 约 1.74%，Port 2 约 89.2%，说明弱端口响应仍明显变化；这些是未校准的诊断量，不是可信 S 参数。结果与检查点保存在 `output/device_model_inputs/straight_port_validation_multigrid_distributed_restart32_checkpoint_restart32_outer4_shiftaug_4096.json` 和 `straight_distributed_shifted_long.npz`。单纯续算该方法改善不足，需进一步改进全耦合求解。

153. **固定背景格林列校正入口**：`simulation/device_gpu_column_probe.py --shifted-augmentation` 将第 148 项复移位块间校正接入设计边源列的检查点续算；算子、网格、源和端口指纹仍按既有规则核验，求解器源码哈希包含新增校正模块，带校正结果文件名包含 `shiftaug`。使用复制检查点与新轨迹试验，只有真实残差及弱响应稳定性共同核验后才能评价，仍不代表完整实际 PNGF。

154. **固定背景第 0 列试验运行中**：从 `column0_restart32_recycled_benchmark.npz`（累计 15296 步、残差约 2.71×10⁻⁶）复制到 `column0_shifted_trial.npz`，使用分段端口、restart 32、外层块 128、追加最多 320 步和目标残差 10⁻⁸ 续算，并记录 `column0_shifted_trial_trace.jsonl`。启动后 PID 23208 活跃；每块有最多 64 步额外辅助迭代。75 项测试通过；需观察实际退出状态与端口响应，不能据此宣布整矩阵可用。

155. **固定背景第 0 列试验结果**：追加 320 外层步后，真实相对残差由 2.71052×10⁻⁶ 降至 2.52752×10⁻⁶，未达到 10⁻⁸，耗时约 104.4 秒；两个候选端口响应首末复数差相对末态幅值分别约 3.01%、2.81%。这表明本次虽然降低了残差，弱端口结果仍不稳定，不能将该列视为经过验证的实际格林函数；完整矩阵尚未求出。

156. **固定背景第 0 列长续算**：从第 155 项末态复制 `column0_shifted_long.npz`，以相同复移位校正追加最多 4096 外层步，目标残差 10⁻⁷，端口轨迹保存为 `column0_shifted_long_trace.jsonl`；每块额外有至多 64 步辅助计算。启动检查 PID 35652 活跃，需以实际进程和结果确认状态，并检查弱响应稳定性。即使某列达到残差门槛，也不能由此证明完整 PNGF 或物理模型已验证。

157. **固定背景第 0 列长续算结果**：追加 4096 外层步后累计 19712 步，真实相对残差从 2.52752×10⁻⁶ 降至 2.41349×10⁻⁶，未达到 10⁻⁷，耗时约 1327 秒并另有每块最多 64 步辅助求解。两个候选端口响应首末复数差相对末态幅值约为 8.14% 和 7.64%，尚不稳定；检查点及轨迹仅供诊断。此方案在这一单列上继续缓慢下降，不能将该列或完整 PNGF 声称已验证。

158. **辅助求解预算诊断入口**：`simulation/straight_residual_probe.py --shifted-steps` 可设置复移位辅助方程的迭代预算，固定 restart 16；通过同一检查点比较辅助残差和原方程投影效果，考察更充分的辅助求解是否值得额外成本。该诊断不修改原方程，也不能替代整体收敛验证。

159. **辅助求解预算实测**：第 147 项同一检查点和移位参数下，无预条件辅助方程追加至 512 步后仍未收敛，相对残差 0.957897；对应原算子单方向最优投影残差比例 0.955251，64 步结果为 0.971815。8 倍预算使单步投影有所改善，但辅助求解仍严重停滞，不能据此推断整体效率或物理准确性；结果 `output/device_model_inputs/straight_distributed_7456_shifted_unpreconditioned_512.json`。75 项测试通过。

160. **固定背景无预条件对照入口**：`simulation/device_gpu_column_probe.py --unpreconditioned` 在已有相同物理算子及源的检查点上关闭外层梯度预条件，输出状态及文件名标识该选项；原始 Maxwell 方程、残差检查和检查点模型指纹保持不变。这是实验选项，须以相同起点、预算及响应变化比较，不能预先认定优于已有方法。

161. **固定背景无预条件对照结果**：与第 155 项相同第 0 列检查点、320 外层步比较，无预条件、无复移位校正的真实相对残差由 2.71052×10⁻⁶ 降至 2.51559×10⁻⁶，耗时约 41.9 秒；复移位方案为 2.52752×10⁻⁶、约 104.4 秒。无预条件分支两个候选端口响应首末复数差相对末态幅值为 3.70%、3.48%；两者都未达 10⁻⁸。结果说明在这一个起点和预算下无预条件配置值得进一步比较，不证明长期收敛、端口校准或完整 PNGF 正确。75 项既有测试通过。

162. **无预条件重启长度对照**：从第 161 项相同检查点，restart 40、块长度 120、320 步的真实相对残差为 2.51306×10⁻⁶，耗时约 41.8 秒，候选端口首末差相对末态幅值为 4.02%、3.78%。第 161 项 restart 32、块长度 128 得到 2.51559×10⁻⁶；本对照中两种配置均未收敛，且块长度也不同，不应把微小残差差异归因于重启长度。轨迹 `output/device_model_inputs/column0_unpreconditioned_restart40_trace.jsonl`。

163. **固定背景无预条件长续算**：从第 161 项末态复制 `output/device_model_inputs/column0_unpreconditioned_long.npz`，按 restart 32、块长度 128、最多追加 4096 步、目标相对残差 10⁻⁷ 运行；轨迹 `column0_unpreconditioned_long_trace.jsonl` 用于检查候选端口漂移。启动检查 PID 22108 活跃；需核验实际进程及退出状态，未验证的单列不能视为完整 PNGF。

164. **无预条件长续算结果**：追加 4096 步后，累计 19712 外层步，真实相对残差从 2.51559×10⁻⁶ 降至 2.41557×10⁻⁶，未达 10⁻⁷，耗时约 412.5 秒；两个候选端口响应首末复数差相对末态幅值约 17.89%、17.05%，仍明显变化。与第 157 项复移位分支最终残差接近，但两条分支起点不同，不能凭末态残差或耗时宣称严格加速比。该列及完整实际 PNGF 均未通过验证。

165. **BiCGSTAB 校正试验入口**：`simulation/residual_augmentation.py` 提供使用原始算子的无预条件 BiCGSTAB 辅助方向，对方向进行真实残差最小化；出现求解分解失败或无有效方向时返回零校正。`simulation/device_gpu_column_probe.py --bicgstab-augmentation` 在检查点块之间调用，不能与复移位校正同时开启；每块最多新增 64 次 BiCGSTAB 迭代，应计入额外算子成本。小复矩阵测试核对残差下降及与直接解一致；实际模型效果待验证。

166. **GPU 接口修复**：首次实际 BiCGSTAB 校正试验因当前 CuPy 未提供 `bicgstab` 而退出，未产生完成结果；现改为工程内 CPU/GPU 通用迭代实现，仍对原方程进行最小残差校正和检查。原中断轨迹与检查点保留，新试验应从原始检查点复制并使用新文件名。

167. **BiCGSTAB GPU 内存限制**：修复接口后第二次实际试验触发 CuPy 显存不足，申请约 1.50 GB 时已分配约 2.35 GB；进程退出，未得到可比较的完整结果。中间检查点与轨迹为 `column0_bicgstab_trial_v2.npz`、`column0_bicgstab_trial_v2_trace.jsonl`，不可视为最终结果。76 项 CPU 测试通过；下一步需处理 GPU 内存池及临时向量占用并重新检验，而不是认定方法有效。

168. **GPU 块间内存管理**：`simulation/checkpointed_gmres.py` 在使用完增量和校正临时量后释放引用，并在每次 GPU GMRES 块前清理 CuPy 内存池中未使用的缓存块；活动向量不释放，方程及真实残差判据不变。这是应对第 167 项显存分配失败的尝试，实际效果仍需 GPU 复测。

169. **BiCGSTAB GPU 复测结果**：内存管理调整后，同一第 0 列起点和 320 外层步的试验正常执行并达到预算上限，真实相对残差为 2.51041×10⁻⁶，未达到 10⁻⁸，耗时约 57.1 秒；候选端口响应首末差相对末态幅值约 3.96%、3.74%。第 161 项无校正为 2.51559×10⁻⁶、约 41.9 秒；此试验未显示足以解决收敛问题的改善。76 项测试通过，单列与完整 PNGF 仍未验证。

170. **BiCGSTAB 辅助预算试验**：`simulation/device_gpu_column_probe.py --bicgstab-steps` 设置每个块间最多 BiCGSTAB 步数，并在状态及结果文件名中记录预算；默认仍为 64。该预算之外的外层迭代和额外算子调用均需计入比较，继续使用原方程真实残差判断。

171. **BiCGSTAB 512 步辅助试验运行中**：从与第 169 项相同的第 0 列检查点复制分支 `column0_bicgstab512_trial.npz`，外层最多追加 320 步、每块辅助预算最多 512 步；端口轨迹 `column0_bicgstab512_trial_trace.jsonl`。检查时 PID 15516 活跃，累计外层预算 15424、真实相对残差约 2.54889×10⁻⁶；这是中间状态，须等待退出后比较端口漂移和实际耗时。

172. **BiCGSTAB 512 步辅助试验结果**：外层 320 步后真实相对残差为 2.48365×10⁻⁶，未达 10⁻⁸，耗时约 189.6 秒；两个候选端口响应首末复数差相对末态幅值约 9.49%、9.21%。与第 169 项每块 64 步的 2.51041×10⁻⁶、约 57.1 秒相比，本次残差略低但耗时和端口变化更大，不能认为已收敛或适合批量预计算。

173. **无预条件 restart 48 实测**：从第 161 项相同起点，restart 48、块长度 96、288 步后真实相对残差为 2.51573×10⁻⁶，耗时约 40.2 秒；候选端口首末差相对末态幅值为 3.70%、3.48%。该结果与第 161 项 restart 32、320 步接近，但预算与块长度不同；均未达到 10⁻⁸，不支持此子空间设置已经解决收敛问题。

174. **格林列历史方向复用**：`simulation/device_gpu_column_probe.py --seed-checkpoint` 可在同一固定背景、源、网格及端口指纹匹配时，引入其他检查点相对当前场的差作为回收方向，并记录文件哈希及来源预算；用原始算子做最小残差投影，相关方向可被跳过。历史方向的生成成本须计入，不允许将此投影当作独立零成本加速；实际列收敛和端口稳定性仍需实测。

175. **格林列双方向试验**：从 15296 步原检查点引入第 157、164 项末态作为种子，原方程投影后真实相对残差从 2.71052×10⁻⁶ 降至 2.38789×10⁻⁶，再追加 320 步降至 2.37082×10⁻⁶，未达 10⁻⁸。种子来自各 19712 步的先前分支，其生成成本不可忽略，不能将本次 39.9 秒当作从零求解耗时；尚需检查端口漂移并改进收敛。76 项测试通过。

176. **格林列扩展历史方向试验**：以第 175 项末态为起点，再引入四个同一源和算子的历史分支，原方程投影后真实相对残差为 2.35213×10⁻⁶，追加 320 步后为 2.33107×10⁻⁶，仍未达 10⁻⁸。检查点 `column0_extended_seed_trial.npz`，各种子文件哈希及累计预算保存在状态文件中；历史分支计算成本很高，不能据此宣称整体提速或响应收敛。

177. **格林列弱响应跨分支检查**：比较同一固定背景与源的第 161 项无预条件短试验末态和第 176 项多方向末态，两端候选响应复数差相对后者幅值约为 25.34%、23.23%，而真实相对残差分别为 2.51559×10⁻⁶、2.33107×10⁻⁶。该差异不是误差上界，但明确显示仅依靠当前整体残差无法证明弱端口响应稳定；这些值不可作为已验证 Green 数据。下一步应研究能直接约束目标观测误差的求解策略，并继续校验物理端口。

178. **额外历史方向检查**：第 176 项末态引入四个其他相同模型/源检查点后，原方程投影残差为 1.93778×10⁻⁶，追加 320 步降至 1.80366×10⁻⁶；仍未达 10⁻⁸。与第 176 项末态比较，两个候选端口响应复数差相对本次末态幅值约 89.75%、92.09%，虽然残差有所下降，弱响应反而显示巨大分歧；这进一步排除将本次近似列直接用作已验证数据。历史分支的生成成本和当前端口物理近似均须考虑。

179. **固定背景端口源无预条件试验运行中**：为后续与设计边源的候选互易响应交叉检查，使用 `simulation/device_gpu_column_probe.py --port 1 --port-model distributed --unpreconditioned` 从零求固定背景 Port 1，restart 32、块长 128、最多 4096 步，目标相对残差 10⁻⁵；检查点 `background_port1_unpreconditioned.npz`。启动检查 PID 8568 活跃；未达真实残差门槛时不会保存可接受响应，且端口物理校准和完整矩阵仍待验证。

180. **固定背景端口源试验结果**：第 179 项在 4096 步预算结束，真实相对残差 0.0559079，未达 10⁻⁵；耗时约 410 秒。未生成可接受端口激励响应，因此尚不能进行有效互易校验；检查点仅供续算和诊断。

181. **固定背景端口源复移位短续算**：第 180 项检查点复制为 `background_port1_shifted_trial.npz`，引入复移位块间校正并追加 512 步后，真实相对残差从 0.0559079 降至 0.0547249，耗时约 76.8 秒；仍远高于 10⁻⁵。额外辅助求解成本包含在该耗时中；因为没有同起点同预算对照，不能声称该方案的加速比，结果不能用于互易验证。

182. **固定背景端口源同起点对照**：不带复移位校正、其余同起点及 512 步预算的分支达到 0.05454345，耗时约 55.0 秒；第 181 项为 0.05472486、约 76.8 秒。两者均未收敛，在这个单次对照下复移位未表现出优势；检查点 `background_port1_control_trial.npz` 仅供诊断。

183. **固定背景端口源历史方向试验**：从第 180 项末态引入第 181、182 项两个历史分支方向，追加 512 步后真实相对残差 0.0519079，未达 10⁻⁵；记录在 `background_port1_seed_trial.npz`。虽低于上述单分支末态，但两个种子的生成成本须另计，当前结果仍不能用于有效互易验证。

184. **固定背景端口源长续算**：从第 183 项末态复制 `background_port1_seed_long.npz`，按 restart 32、块长 128、最多追加 4096 步继续，目标真实相对残差 10⁻⁵。启动检查 PID 31764 活跃；回收方向不会跨进程保存，实际结束原因和结果需核验，运行中数据不得用于互易验证。

185. **固定背景端口源长续算结果**：第 184 项追加 4096 步后累计 8704 步，真实相对残差从 0.0519079 降至 0.0487608，仍远高于 10⁻⁵；耗时约 412.9 秒。此分支没有完成端口源求解，不能用于格林列的有效互易校验。

186. **固定背景端口源扩展方向试验**：从第 185 项末态引入三个同源历史分支后追加 512 步，真实相对残差为 0.0475500，未达到 10⁻⁵，检查点 `background_port1_extended_seed_trial.npz`。历史分支生成成本不可忽略；该结果仍不可用于互易验证。

187. **混合精度 Krylov 存储实验**：`simulation/mixed_krylov.py` 将 Krylov 基向量保存为 complex64，算子应用、正交化、解及真实残差计算使用 complex128；两次正交减少单精度存储误差。`simulation/device_gpu_column_probe.py --unpreconditioned --mixed-storage` 在检查点求解中使用该实验方法，允许在显存内尝试较大搜索空间。单精度基可能限制精度，预测残差不能代替真实残差；尚需实际 GPU 内存、收敛及端口稳定性验证。

188. **混合存储实际 GPU 首试**：从第 161 项相同初态使用 restart 64、64 外层步，无方向回收，实际运行完成，真实相对残差从 2.71052×10⁻⁶ 降至 2.58030×10⁻⁶，未达 10⁻⁸；耗时约 40.9 秒，两端候选响应首末复数差相对末态幅值约 0.81%、0.76%。此短试验验证实际网格运行路径，并非证明该法比既有方法快，也未证明响应收敛；78 项测试通过。

189. **混合存储与双精度短对照**：同一起点、均 64 步且不使用方向回收，双精度 restart 32 最终真实相对残差 2.58973×10⁻⁶、约 12.4 秒，两端候选响应首末变化约 0.58%、0.55%；第 188 项混合存储 restart 64 为 2.58030×10⁻⁶、约 40.9 秒。搜索空间和实现同时不同，本试验不能隔离精度因素；两者均未收敛，未显示混合方案在此预算下有明显整体优势。

190. **混合存储 96 方向试验**：在第 188 项相同初态使用 restart 96、96 步、无方向回收，实际 GPU 运行结束，真实相对残差为 2.56154×10⁻⁶，未达 10⁻⁸；耗时约 85.0 秒，两个候选响应首末变化约 1.27%、1.20%。此结果证明该配置可运行但未解决收敛，不能直接用于完整 PNGF。

191. **混合存储 128 方向显存试验**：同起点使用 restart 128 时触发 CuPy 显存不足（已分配约 3.71 GB，另申请约 17.2 MB 失败），未完成迭代；留下的初始检查点和轨迹不能作为结果。当前机器上的这项 128 方向配置不可直接使用，需要减少常驻内存或改变基向量存储方式；96 方向能运行但仍未收敛。

192. **主机内存 Krylov 基实验**：`simulation/mixed_krylov.py` 支持将 complex64 基向量保存在主机内存，逐个传入 GPU 进行双精度算子与正交运算；`simulation/device_gpu_column_probe.py --mixed-storage --unpreconditioned --host-basis` 启用，建立模型后先检查预计基向量内存及 1 GiB 余量。此方法降低显存、增加主机内存及传输开销，仍须以原方程双精度真实残差判断，不保证收敛或更快。

193. **主机内存路径实际检查**：启动时空闲内存不足，32 方向被 1 GiB 保留余量检查拒绝，未开始求解；16 方向在实际 GPU 模型上运行完成，16 步后真实相对残差从 2.71052×10⁻⁶ 降至 2.64524×10⁻⁶，未达 10⁻⁸，耗时约 11.7 秒。该检查仅说明小规模主机/GPU 数据路径可执行；当前可用内存不足以据此执行 128 方向。78 项测试通过。

194. **磁盘映射基实验入口**：`simulation/device_gpu_column_probe.py --mixed-storage --unpreconditioned --host-basis --disk-basis` 将 Krylov 基向量放入 `output/` 内自动删除的临时映射文件，逐个传入 GPU；开算前检查至少 1 GiB 可用内存以及基文件大小加 1 GiB 的磁盘余量。此方法增加磁盘及传输开销，操作系统缓存仍会占用内存，真实残差判据不变；实际 128 方向性能与稳定性尚待检查。

195. **磁盘映射 128 方向试验运行中**：从第 188 项相同起点复制检查点 `column0_disk128_trial.npz`，使用 128 方向、128 步的磁盘映射混合存储求解；启动检查 PID 22852 活跃，端口轨迹 `column0_disk128_trial_trace.jsonl`。需等待完成并核验真实残差、耗时、临时文件处理与端口漂移；78 项测试通过。

196. **磁盘映射 128 方向试验结果**：实际 GPU 试验完成 128 步，真实相对残差从 2.71052×10⁻⁶ 降至 2.54843×10⁻⁶，未达 10⁻⁸；耗时约 472.3 秒，两个候选端口响应首末变化约 1.72%、1.62%。磁盘映射使 128 方向得以运行，但传输和磁盘开销很大；这不是完整收敛或生产效率证明。

197. **复移位尺度更正**：核查 `yee_matrix_free.py` 后发现第 144–155、157、181 项实验的辅助项误用了未乘波数平方的质量对角。5.8 GHz 下无量纲等效移位约 6.77×10⁻⁵，而非所记录的 1；这些历史残差和响应是原始代码实际结果，但不能代表系数 1 的复移位实验。已将辅助项改为波数平方乘质量对角，原 Maxwell 物理算子保持不变；修正后的效果需重新实测。

198. **正确尺度复移位单步复测**：在第 147 项同一检查点、无预条件和 64 步预算下，修正尺度后的辅助方程相对残差为 0.975475，未收敛；原方程最优投影残差比例为 0.971818，原先错误尺度下为 0.971815。两种本次单步结果很接近，但不能推断所有参数或后续迭代都相同；修正前的外层对照不等同于正确尺度的外层试验。78 项测试通过。

199. **工程筛选残差准则**：按当前任务要求，固定背景设计区 Green 列不再强求任意的 10⁻⁸ 总残差。第一阶段采用真实相对残差不高于 5×10⁻⁴ 的“screening”门槛；不高于 10⁻⁴ 的列标为“refined”。这只是后续 PNGF 主耦合筛选的数值门槛，不能替代弱耦合逐项误差、端口归一化、PML、网格或材料模型验证；弱端口观测仍不得当作可信 S 参数。

200. **当前实际模型 Green 列样本**：以当前同一固定背景、5.8 GHz、SiC/PEC、分段端口及相同输入/算子指纹，当前目录收录三条可追溯列：第 0 列（x=5.013 mm、y=−2.040 mm 的 Ex 边）真实残差 1.80366×10⁻⁶；第 149 列（其 x 镜像位置）为 1.17550×10⁻⁵；二者均为 refined。第 11774 列（x=6.987 mm、y=0 的 Ex 边）独立 GPU 求解 223.0 s 后为 4.91592×10⁻⁴，归为 screening。完整清单见 `output/device_model_inputs/green_column_catalog.json`；它们不是完整 47098×47098 Green 矩阵，也未使端口候选响应成为已校准量。

201. **可用列目录**：`simulation/green_column_catalog.py` 只收录同时具备 Green 数组、通过真实残差门槛、有限值和完全相同物理/算子来源指纹的列；同一源有多个候选时只保留残差更小者，并拒绝混合模型。运行 `& '.\tools\python313\tools\python.exe' simulation\green_column_catalog.py` 写入 `output/device_model_inputs/green_column_catalog.json`。此目录是后续按需 PNGF 的输入清单，不会宣称已经求得完整格林函数或完成物理校准。

202. **当前 Green 子矩阵提取**：`simulation/extract_green_submatrix.py` 从目录中加载指定完整列，构造 `G[i,j]=g_j[i]` 并比较 `G` 与 `G.T`（不是共轭转置）。运行 `& '.\tools\python313\tools\python.exe' simulation\extract_green_submatrix.py 0 149 11774` 写入压缩矩阵和 JSON 诊断。该矩阵是当前同一实际离散模型的有限设计自由度 Green 子矩阵，可用于验证 PNGF 子矩阵代数与选择下一批列；不等价于全 47098×47098 Green 矩阵，且含 screening 级列时不能用于精密端口性能结论。

203. **三列实际 Green 子矩阵结果**：已由目录中第 0、149、11774 列生成 `output/device_model_inputs/green_submatrix_screening.npz` 及同名 JSON。矩阵为 3×3；以转置而非共轭转置检查，偏斜 Frobenius 范数为 6.36068×10⁻¹¹、相对值为 5.55253×10⁻¹⁰。该结果支持这三条同源设计区交叉项在当前离散算子和当前数值精度下相互一致；第 11774 列仍仅为 screening，且端口/PML/材料物理校准未完成，故不能外推为完整格林函数、最终器件性能或 ADS 一致性。

204. **代表 Green 列串行队列**：`config/green_screening_source_plan.json` 固定当前 3×3 的九个 Ex 边空间代表点（含已验收的 0、149、11774）。`simulation/queue_green_screening.py` 在单 GPU 上逐列运行 1024 步上限、5×10⁻⁴ 筛选门槛的独立求解；每次完成后刷新目录，并将返回码、耗时、末尾输出及是否验收写入 `output/device_model_inputs/green_screening_queue.jsonl`。运行 `& '.\tools\python313\tools\python.exe' simulation\queue_green_screening.py --dry-run` 只显示缺失项；去掉 `--dry-run` 才会排队求解。该队列不会接受超门槛列，也不会将九个代表点误称为完整矩阵。

205. **3×3 覆盖队列已启动**：2026-11-16 已以隐藏的单 GPU 后台队列启动第 74、11700、11849、23400、23474、23549 列；第 0、149、11774 列由目录自动跳过。启动层首次因脚本路径含空格而未进入求解，随后以带引号参数重新启动并确认队列及第 74 列子进程均存活。应以后续队列日志、每列状态文件和目录中的实际残差判断结果，不能以启动状态宣称列已完成。

206. **队列第 74 列结果**：第 74 列独立 GPU 求解完成，真实相对残差为 4.93101×10⁻⁴，低于 5×10⁻⁴ screening 门槛，耗时约 122.0 s，已由自动目录刷新验收。其队列记录包含命令、返回码、末尾求解输出和验收标志；端口候选响应仍只作未校准诊断。第 11700 列已由同一队列接续运行，结果必须等待实际状态文件和目录确认。

207. **第 11700 列与四列子矩阵**：第 11700 列达到 1024 步预算上限，真实相对残差 0.1113，未通过 5×10⁻⁴ 筛选，未纳入目录；队列继续计算第 11849 列。基于现有 0、74、149、11774 列提取的 4×4 子矩阵保存在 `output/device_model_inputs/green_submatrix_four.npz`，转置偏斜相对 Frobenius 范数为 7.32241×10⁻⁹。该整体指标受强对角项影响，不能证明弱交叉项准确；完整矩阵及端口物理校准仍待完成。

208. **第 11849 列试算**：达到 1024 步预算上限，真实相对残差 0.1114，未通过筛选，未纳入目录；队列已接续第 23400 列。第 11700 和 11849 列均处于左右馈线连接附近，两者在该求解器配置下残差相近；这提示相关位置需要改进求解策略，但仅凭两次结果不能确定停滞原因。

209. **第 23400 列与五列子矩阵**：第 23400 列真实相对残差 4.87183×10⁻⁴，进入 screening 目录；队列接续第 23474 列。已提取 `output/device_model_inputs/green_submatrix_five.npz`，其整体相对转置偏斜为 7.42396×10⁻⁹；此量受对角项支配，不能保证弱耦合或端口准确。

210. **第 23474 列与六列子矩阵**：第 23474 列真实相对残差 4.68905×10⁻⁴，通过 screening，队列已接续第 23549 列。六列子矩阵 `output/device_model_inputs/green_submatrix_six.npz` 的整体相对转置偏斜为 7.68931×10⁻⁹；它只用于已计算的设计自由度，弱项与端口准确性仍需独立判断。

211. **代表列首批完成及馈线附近重试**：第 23549 列真实残差 4.80978×10⁻⁴，首批九个代表源有七个通过、11700 和 11849 两个未通过。七列子矩阵保存为 `output/device_model_inputs/green_submatrix_seven.npz`；整体相对转置偏斜 8.18895×10⁻⁹ 不能保证弱项误差。为改善第 11700 列，已启动无预条件、restart 32、2048 步预算的 GPU 重试，检查点 `column11700_unpreconditioned_retry.npz`；启动时进程存活，结果须等真实残差与状态文件核验。

212. **馈线附近无预条件重试结果**：第 11700 列无预条件 GMRES 达到 2048 步预算后真实相对残差为 0.472064，耗时约 204.9 秒，未通过筛选；此前梯度多重网格预条件 1024 步残差为 0.1113。两次预算不同，不能据此比较全部配置，但无预条件重试未解决该源的停滞，检查点仅可作后续初值，不是可用 Green 列。

213. **馈线附近多重网格长预算试验**：已启动第 11700 列梯度多重网格预条件、restart 32、4096 步预算的检查点求解，检查点 `column11700_preconditioned_retry.npz`；启动时进程存活。完成前不得将检查点视为达标列，须核查真实残差和状态文件。

214. **馈线附近长预算结果**：第 11700 列达到 4096 步预算后真实相对残差 0.11126619，耗时约 1099 秒，未通过筛选。256 步时为 0.11131569，后续下降极小；在此配置下简单增加迭代预算没有解决停滞。检查点保留作为诊断初值；后续应检查馈线附近残差与算子并尝试不同求解策略，不将该列纳入目录。

215. **设计边残差诊断入口**：`simulation/design_residual_probe.py` 重建固定背景算子、核对网格和算子指纹，针对第 11700 列检查点重算原方程残差，并统计分量、x 区域与端口边的残差平方占比。该分布用于定位数值残差，不能视作物理场误差分布。

216. **第 11700 列残差定位结果**：独立重算真实残差 0.11126619045，与检查点一致。残差平方范数按 Ex、Ey、Ez 分别占 28.13%、17.77%、54.10%；按 x 坐标分区，优化区左侧占 59.73%、优化区跨度占 40.27%、右侧约 0.000106%；候选端口边占 0.721%。数据保存于 `output/device_model_inputs/column11700_residual_localization.json`。这是离散残差而非场误差，提示下一步优先研究左侧馈线及其邻近耦合自由度的预条件或局部校正。

217. **馈线附近复移位方向诊断**：残差诊断入口增加基于正确波数平方质量项的复移位辅助方向，并在未改变的原算子上最小化残差；单步结果写入 `column11700_shifted_direction.json`，不能单独证明长期收敛。

218. **馈线附近复移位实测与续算**：第 11700 列 4096 步检查点上，单次复移位方向经原方程最小残差投影后，残差范数为原来的 0.825321。已复制检查点至 `column11700_shifted_retry.npz`，启动无预条件 GMRES 加复移位块间校正、追加 1024 步的 GPU 试验；须核查最终真实残差和计算成本，单步改善不保证整体收敛。

219. **馈线附近复移位续算结果**：追加 1024 外层步、耗时约 144.2 秒后，真实相对残差由 0.111266 降至 0.0791720，仍未达到 5×10⁻⁴；检查点累计 5120 步。此试验相较起点有改善，但无法证明生产效率或端口准确，未生成验收列。

220. **馈线附近复移位长续算**：由第 219 项检查点复制 `column11700_shifted_long.npz`，启动追加 4096 外层步的相同 GPU 方案。需根据检查点和最终状态判断实际改善，启动不代表通过残差门槛。

221. **馈线附近复移位长续算结果**：追加 4096 外层步后累计 9216 步，真实残差由 0.0791720 降至 0.0716825，耗时约 566 秒，未达到 5×10⁻⁴。该方法仍在下降但效率不足以实用地求完该列；检查点保留，不进入可用列目录。下一步应试验不同预条件或针对馈线局部的块校正，而非继续无界增加同一方案步数。

222. **馈线附近 BiCGSTAB 校正试验**：从第 221 项检查点复制 `column11700_bicg_trial.npz`，启动无预条件 GMRES 与 BiCGSTAB 块间校正、追加 512 外层步的 GPU 试验；需核查最终真实残差与额外计算成本。该求解器试验不改变固定背景算子。

223. **馈线附近 BiCGSTAB 校正结果**：追加 512 外层步后，真实相对残差由 0.0716825 降至 0.0454130，耗时约 79.6 秒，仍未达 5×10⁻⁴；每块还有辅助 BiCGSTAB 计算。此试验显示当前起点有所改善，但不能仅根据短试验外推完整收敛或物理准确性。

224. **BiCGSTAB 校正长续算**：由第 223 项检查点复制 `column11700_bicg_long.npz`，启动相同方法追加 4096 外层步。需核验进程及最终真实残差；检查点并非验收列。

225. **BiCGSTAB 校正长续算结果**：追加 4096 外层步后累计 13824 步，真实残差由 0.0454130 降至 0.0419150，耗时约 612.8 秒，未通过 5×10⁻⁴ 筛选。长续算改善逐渐变慢；检查点保留供不同方法对照，不能当作验收 Green 列。

226. **馈线源历史方向复用试验**：从第 225 项检查点复制 `column11700_recycled_trial.npz`，引入第 214、221 项同源检查点方向，并启动 512 步回收 GMRES 试验。原方程及源指纹须一致；历史方向生成成本不可忽略，试验结果需要核查真实残差，不能视为独立零成本加速。

227. **馈线源历史方向复用结果**：追加 512 步后真实残差从 0.0419150 降至 0.0382539，耗时约 54.6 秒，仍未达到 5×10⁻⁴。历史方向生成成本应计入，且本试验不证明完整求解效率或物理模型准确。

228. **历史方向与 BiCGSTAB 联合试验**：从第 227 项检查点复制 `column11700_recycled_bicg_trial.npz`，引入第 221、225 项同源方向并启用 BiCGSTAB 块间校正，追加 512 步；应同时考虑历史方向生成和块间辅助计算成本，结果须以真实残差核验。

229. **联合试验结果**：追加 512 步后真实残差由 0.0382539 降至 0.0381917，耗时约 80.6 秒，未通过筛选；该组合在此起点仅有微小改善，不能作为可用 Green 列。

230. **馈线源较大搜索空间试验**：从第 229 项检查点复制 `column11700_restart64_trial.npz`，使用混合存储、restart 64、追加 256 步，无预条件，真实残差仍用原始双精度算子计算。此试验改变搜索空间和存储精度，须核验 GPU 内存、耗时及最终残差，不代表收敛保证。

231. **restart 64 试验结果**：追加 256 步后真实残差从 0.0381917 降至 0.0381651，耗时约 148.3 秒，未通过筛选；本配置对该起点改善有限，不能据此证明搜索空间扩大能解决馈线源停滞。

232. **局部耦合校正基础**：`simulation/local_block_correction.py` 用原矩阵作用限制到指定自由度，近似求解局部残差，再在完整原方程上选择最小残差系数；不改变电磁算子。小复矩阵测试对照直接求解及局部校正后完整残差不增；实际馈线邻域效果仍需验证。

233. **实际馈线局部校正试验**：`simulation/design_residual_probe.py` 读取第 231 项检查点，在左侧馈线附近 x=[优化区左边界−1, 左边界+0.5] mm、y=[−0.6, 0.6] mm、z=[−0.2, 基板厚度+0.3] mm 提取自由度，并测试局部近似解对完整原方程残差的一步影响。实际效果以 `column11700_local_direction.json` 为准，不改变物理背景。

234. **局部校正实测**：该邻域有 16327 个自由度，局部 GMRES 达到 128 步上限（info=128）；在完整原方程做最优单方向校正后，残差为原来的 0.9999901，改善很小。此结果不排除其他邻域、局部求解器或预条件，但当前配置不适合作为有效加速；检查点残差仍为 0.0381651。

235. **局部对角预条件试验**：局部子块求解支持可选原算子对角预条件；实际馈线邻域以 256 步预算复测，结果写入 `column11700_local_jacobi_direction.json`。此设置仅改变辅助求解，不改变原 Maxwell 方程。

236. **局部对角预条件结果**：局部 GMRES 达到 256 步上限，完整原方程一步校正后的残差是原来的 0.9997221；较第 234 项方向改善更大，但仍不足以有效解决停滞。局部求解未收敛，不能视为生产预条件器。

237. **局部求解长预算检查**：同一馈线局部块改用对角预条件、restart 64 和最多 2048 步，检查更充分的局部求解是否能改善完整方程残差；结果写入 `column11700_local_jacobi_long.json`，不得以启动状态判定效果。

238. **局部求解长预算结果**：局部 GMRES 达到 2048 步上限，完整原方程单方向校正后的残差为原来的 0.9998639；比第 236 项的 0.9997221 还略差，局部求解依旧未收敛。两个试验的重启长度和预算均不同，不能单独归因；当前局部迭代配置没有提供有效校正。

239. **局部精确稀疏主子块**：`simulation/yee_local_sparse.py` 仅遍历涉及所选自由度的 Yee 面，并用原算子对角线装配限制主子块；小模型需对照无矩阵算子，实际馈线块分解成本及效果尚待测量。

240. **实际馈线块直接解试验**：`simulation/design_residual_probe.py` 装配实际馈线自由度的稀疏主子块，以随机向量比对完整原算子后尝试稀疏 LU，并测量局部求解残差和对全局残差的单步改善；结果保存为 `column11700_local_direct.json`，尚需实测资源和数值效果。

241. **实际馈线块直接解结果**：16327 自由度、184793 非零项的局部块与完整算子随机向量作用相对差 1.73×10⁻¹⁶；LU 局部解残差 1.29×10⁻¹¹，装配、检查及求解约 7.66 秒。最优单步全局残差变为原来的 0.987355，优于先前未收敛的局部迭代方向，但下降仍有限；尚需在外层迭代中验证成本和长期收敛。

242. **局部 LU 外层试验**：`simulation/design_residual_probe.py` 在核验局部块后缓存一次 LU 分解，将局部解作为 GMRES 块间的完整方程最小残差校正，最多追加 512 外层步；结果 `column11700_local_outer.json`、检查点 `column11700_local_outer.npz`。局部求解在 CPU、全局算子在 GPU，需计入装配、分解和传输开销；未收敛检查点不得视为验收列。

243. **局部 LU 外层试验结果**：追加 512 步后真实残差从 0.0381651 降至 0.0361498，仍未达到 5×10⁻⁴。局部块装配、核验和 LU 首次求解约 7.71 秒，外层尚包含 CPU/GPU 传输及其余迭代开销；该短试验说明校正可降低残差，但不足以证明完整收敛或生产效率。

244. **局部范围覆盖审计**：`simulation/design_residual_probe.py` 当前输出原馈线范围与更宽范围的自由度数及残差平方覆盖率到 `column11700_local_coverage.json`，用于评估局部分解范围和成本；此模式不运行 LU 外层试验。

245. **局部范围覆盖实测**：原 16327 自由度邻域覆盖残差平方范数 33.75%；更宽邻域有 83947 自由度，覆盖 50.84%。扩大范围增加约 5.14 倍自由度，却仍遗漏约 49.16% 的残差平方；该覆盖比例不是对校正效果或 LU 内存的预测。

246. **诊断模式明确化**：`simulation/design_residual_probe.py` 默认执行覆盖审计，指定 `--local-outer` 才执行局部 LU 外层试验；两种模式均拒绝覆盖各自已有输出。重复试验前需选择或归档输出，避免误覆盖现有结果。

247. **中等扩大馈线块试验**：`simulation/design_residual_probe.py --local-outer --medium` 使用 x=[左边界−1.5, 左边界+0.7] mm、y=±0.8 mm、z=[−0.3, 基板厚度+0.4] mm 的块，独立输出 `column11700_local_medium.json/.npz`；实际内存、分解和收敛效果需要实测。

248. **中等扩大馈线块结果**：33388 自由度、386266 非零项；与原算子作用相对差 1.81×10⁻¹⁶，局部 LU 解残差 1.31×10⁻¹¹，装配、检查与首次求解约 35.5 秒。单步完整残差为原来的 0.979652；追加 512 外层步后由 0.0381651 降至 0.0350293，仍未达 5×10⁻⁴。与第 243 项同起点的小块结果 0.0361498 比有改善，但分解成本增加，尚未证明大规模生产效率。

249. **对称缩放外层试验**：检查点 GMRES 新增可选对角对称缩放，恢复物理解并用原方程检查真实残差；`design_residual_probe.py --local-outer --medium --scaled-outer` 与第 248 项相同起点和局部块比较，结果独立保存。缩放改变迭代坐标而非物理算子，效果须实测。

250. **对称缩放外层结果**：同起点追加 512 步后，原方程真实残差由 0.0381651 变为 0.0386170；未缩放对照为 0.0350293。缩放 GMRES 优化的是缩放残差，真实残差不保证单调；该配置在此试验中不优于未缩放配置，未达筛选门槛。

251. **中等局部块续算**：`simulation/design_residual_probe.py --local-outer --medium --continue-medium` 从第 248 项检查点继续最多 2048 步，重新装配和分解同一局部块，输出 `column11700_local_medium_long.json/.npz`，不覆盖前次结果；最终需核查真实残差。

252. **中等局部块续算结果**：追加 2048 步后累计 17664 步，真实残差由 0.0350293 降至 0.0328935，未达 5×10⁻⁴；同一局部块重新装配、核验和分解约 38.8 秒。残差仍下降缓慢，不能将检查点作为验收 Green 列。

253. **局部 LU 与 BiCGSTAB 联合校正**：`simulation/design_residual_probe.py --local-outer --medium --continue-medium --combined` 从第 252 项检查点出发，顺序应用局部 LU 与 BiCGSTAB 校正，追加 512 外层步；仅当完整原方程残差不增加时接受块间校正。输出独立保存，须核查结果及辅助计算成本。

254. **联合校正结果**：追加 512 步后真实残差由 0.0328935 降至 0.0322905，未达筛选门槛；局部块装配、核验及首次求解约 39.7 秒。此起点的单次局部方向对完整残差几乎无改善，联合方法仍不能视为完整收敛。

255. **联合校正与历史方向回收试验**：`design_residual_probe.py --local-outer --medium --continue-medium --combined --recycle` 从第 254 项检查点出发，验证三个历史同源检查点指纹后构造方向，回收容量 4，追加 512 步；历史求解成本须计入。输出 `column11700_local_recycle.json/.npz`，未完成前不得视作验收列。

256. **联合校正与历史回收结果**：追加 512 外层步后真实相对残差从 0.0322905 降至 0.0231295，未达 5×10⁻⁴；局部块装配、核验及首次解约 38.2 秒，历史方向生成成本另计。该结果提示多方向复用在此起点有效，但仍非验收 Green 列。

257. **扩展同源方向试验**：从第 256 项检查点复制 `column11700_recycle_expanded.npz`，引入四条同源历史检查点方向，使用无预条件 GMRES、方向回收和 BiCGSTAB 块间校正，追加最多 1024 步。历史方向的生成成本需计入；进程启动不代表收敛，最终以真实残差为准。

258. **重启长度切换及运行核查**：第 257 项首次启动因检查点记录 restart 64 而试验指定 32 被指纹校验拒绝，未进入求解；显式使用 `--allow-restart-change` 后启动成功并记录切换。累计 18816 步检查点真实残差为 0.0207757，进程仍在运行，最终结果待核验。

259. **扩展同源方向试验结果**：追加 1024 外层步后累计 19712 步，真实残差从 0.0231295 降至 0.0201713，耗时约 160.8 秒，未达到 5×10⁻⁴。历史方向生成及辅助求解成本须计入，检查点不能作为验收 Green 列。

260. **第二组同源回收方向试验**：从第 259 项检查点复制 `column11700_recycle_second.npz`，选择另外四个历史检查点并结合 BiCGSTAB 块间校正，追加最多 1024 步。来源须经指纹验证，历史生成成本应计入；启动不等于收敛。

261. **第二组同源方向结果**：追加 1024 外层步后，真实残差从 0.0201713 降至 0.0190528，耗时约 158.3 秒，仍未达到 5×10⁻⁴；历史方向生成成本另计，未产生验收列。

262. **第三组同源方向试验**：从第 261 项检查点复制 `column11700_recycle_third.npz`，引入四个其他同源历史场方向并结合 BiCGSTAB 块间校正，最多追加 1024 步；历史方向成本须计入，须以最终真实残差验收。

263. **第三组同源方向结果**：追加 1024 步后真实残差由 0.0190528 降至 0.0185904，耗时约 158.6 秒，未达 5×10⁻⁴；结果未纳入可用列目录。此组方向的边际改善减小，不能由残差趋势证明可靠 Green 响应。

264. **复移位与历史回收对照**：从第 263 项检查点复制 `column11700_shifted_recycle_trial.npz`，引入四条其他同源历史场并启用复移位块间校正，追加最多 1024 步。物理算子不变；需检查真实残差，并计入种子及辅助求解成本。

265. **复移位与历史回收结果**：追加 1024 步后真实残差由 0.0185904 降至 0.0185379，耗时约 146.6 秒，未通过筛选；此配置在当前起点改善极小，历史方向成本另计。

266. **七列弱交叉项互易审计与更正**：`simulation/extract_green_submatrix.py` 增加每对非对角项的复数绝对差和相对于该对最大幅度的差异，避免对角项支配整体范数。当前七列 21 对交叉项的相对差约 8.3%–166.8%，绝对差约 5.6×10⁻¹²–4.5×10⁻¹⁰；对应对角幅度约 0.018–0.112。先前第 203 项用整体范数称交叉项相互一致不充分，应更正为整体矩阵范数近似转置对称；弱交叉耦合尚不可靠，不能据此保证优化结果。

267. **六方向回收试验**：从第 265 项检查点复制 `column11700_recycle_six.npz`，引入六条同源历史场方向，回收容量 6、BiCGSTAB 块间校正，最多追加 512 步。需核对 GPU 资源、来源与真实残差，历史方向生成成本另计；整体残差改善不保证弱交叉项精度。

268. **六方向回收结果**：追加 512 步后真实残差从 0.0185379 降至 0.0183903，耗时约 81.8 秒，未通过筛选；历史方向生成成本另计，不能证明弱项精度。

269. **相邻设计边互易试验**：在相同分段端口固定背景下独立求解第 1 列（与第 0 列相邻），目标残差 5×10⁻⁴、最多 1024 步；通过后将核对 G[0,1] 与 G[1,0] 的复数差异。该对照检验一个近邻耦合项，不能替代远距离弱项或物理校准。

270. **相邻设计边互易结果**：第 1 列独立求解真实残差 4.67668×10⁻⁴，耗时约 104.7 秒，已进入 screening 目录；第 0、1 列互易项绝对差 6.83705×10⁻¹⁰，相对于该对最大幅值 0.00498021 的差异为 1.37285×10⁻⁷，记录在 `green_neighbour_0_1.json`。这支持该单个近邻强耦合的离散互易一致性，不推及弱远程项、其他位置或物理准确度。

271. **中心 Ey 设计边试算**：在相同分段端口固定背景下独立求解第 35252 列（中心附近 Ey 边，x=7.0 mm、y≈−0.00667 mm），目标残差 5×10⁻⁴、最多 1024 步，以增加正交方向的设计区响应样本；运行状态不等于收敛，结果待核验。

272. **中心正交边互易结果**：第 35252 列真实残差 4.94649×10⁻⁴、耗时约 87.6 秒，通过 screening；与附近 Ex 第 11774 列的互易项绝对差为 7.99537×10⁻¹¹，相对该对最大幅度 1.09905×10⁻⁴ 的差为 7.27480×10⁻⁷，数据在 `green_center_ex_ey.json`。仅证明这个局部正交耦合对的数值一致性，不推及远距离弱项或端口物理校准。

273. **边缘 Ey 设计边试算**：相同分段端口固定背景下独立求解第 23550 列，目标真实残差 5×10⁻⁴、最多 1024 步；完成后核对其与附近 Ex 边的互易项。启动不代表验收或物理验证。

274. **边缘正交边互易结果**：第 23550 列真实残差 4.70593×10⁻⁴、耗时约 110.3 秒，通过 screening；与第 0 列的互易项绝对差为 5.04951×10⁻¹⁰，相对该对最大幅度 0.00547862 的差为 9.21676×10⁻⁸，数据在 `green_corner_ex_ey.json`。这仅支持该局部正交耦合对的离散一致性，不能推及远距离弱项或物理校准。

275. **邻近耦合扩展队列**：`config/green_adjacent_source_plan.json` 指定第 150、23551 列，使用 `queue_green_screening.py --plan config/green_adjacent_source_plan.json` 在 GPU 串行求解；完成后需按目录中的实际通过情况核验相邻项。该计划仅扩展局部样本，非完整 Green 矩阵。

276. **第 150 列结果**：第 150 列通过筛选，真实残差 4.85581×10⁻⁴；与第 0 列的相邻互易项绝对差 6.83903×10⁻¹⁰，相对于该对最大幅度 0.00492646 的差为 1.38822×10⁻⁷，数据 `green_neighbour_0_150.json`。队列随后处理第 23551 列；该结果仅证明单对邻近项的离散一致性。

277. **第 23551 列结果**：真实残差 4.89533×10⁻⁴，通过筛选；与相邻 Ey 第 23550 列的互易项绝对差为 3.35069×10⁻¹¹，相对该对最大幅度 0.0140586 的差为 2.38337×10⁻⁹，数据 `green_neighbour_23550_23551.json`。该对照只覆盖一个局部强耦合项，不代表远距离弱项或物理验证。

278. **全模型预计算规模核算**：当前目录有 12 条独立源列、每列 47098 个设计响应；候选 x/y 镜像映射对应 11851 个源轨道，这 12 列覆盖其中 8 个，尚有 11843 个轨道未有独立样本。以 10 条非检查点独立试算耗时中位数约 105.4 秒粗乘，理想串行下仅一次求解约 14.45 天/频点；这个估计不包括失败重算、难源停滞、端口、其他频点、弱项精度和物理验证，且镜像复用的实际准确性仍需验证。它不是已排队任务或完成时间承诺；仅 5.8 GHz 的候选背景结果不能直接用于全部目标频段。

279. **固定背景端口源回收试验**：从 `background_port1_extended_seed_trial.npz` 复制 `background_port1_recycle_bicg.npz`，引入四条同源检查点方向，使用回收 GMRES 与 BiCGSTAB 块间校正追加最多 1024 步，试验门槛 5×10⁻⁴。起点真实残差为 0.0475500；历史方向及辅助求解成本须计入，端口归一化和物理校准仍待验证。

280. **端口源试验结果与精度原则**：追加 1024 步后累计 10240 步，真实相对残差由 0.0475500 降至 0.0466662，本轮耗时约 159.5 秒，未达到本次试验的 5×10⁻⁴ 筛选门槛；检查点仅供研究与续算，不能当作已验收的端口响应。按用户要求不为极小残差无限续算：后续应根据目标响应的稳定性、与独立求解或全波结果的误差以及计算成本共同确定工程容差；当前 4.67% 方程残差本身既不能证明结果可用，也不必单凭未达到试验门槛认定所有响应不可用。端口归一化与物理校准仍待完成。

281. **端口源迭代稳定性检查**：对核验过算子、网格、频率及源指纹的检查点比较，以较新检查点对应向量范数归一化，9216 步至 10240 步全场、设计边、Port 1 边和 Port 2 边的相对 L2 变化分别为 1.62%、1.13%、1.16% 和 52.74%；8704 步至 9216 步依次为 7.37%、6.63%、6.37% 和 4.33%。结果保存于 `output/device_model_inputs/background_port1_iterate_stability.json`。这些是电场向量的变化，不是 S 参数误差；Port 2 弱场的相对变化需结合绝对量判断。检查点存在历史依赖，因此稳定性对比不能替代独立解或物理校准，当前不能认定端口结果可靠。

282. **端口场绝对量检查**：在候选 1 V 入射归一化下，9216 至 10240 步的 Port 1 线积分复数值绝对变化约 0.0138 V；Port 2 由约 (2.49+1.81j)×10⁻⁷ V 变为 (1.33+1.75j)×10⁻⁷ V，绝对变化约 1.16×10⁻⁷ V。背景模型的设计区未加载直通金属，而已有 openEMS 同网格结果含直通金属，两者不能直接对比端口响应；端口模型本身也未校准。上述数值只是候选归一化下的迭代诊断，不能当成物理准确度或 S 参数验收。

283. **已有镜像源对照**：对目录中 5 对独立求得、经指纹和映射检查的 x/y 镜像源进行了同算子比较，结果保存于 `output/device_model_inputs/reflection_existing_pairs_audit.json`。全列相对 L2 差约 2.09×10⁻⁷ 至 2.45×10⁻⁶；但逐项相对差超过 10% 的比例约 72%–95%，端口弱响应的相对差也可很大，受很小分母及求解误差影响。整体范数主要反映强项，不能证明弱耦合或端口响应准确，也不能据此保证全部镜像轨道或物理模型有效。后续应以具体目标响应的绝对误差和器件级验证决定是否可用对称复用，而不盲目追求每个微弱条目的小相对误差。

284. **内部位置样本串行队列**：`config/green_interior_source_plan.json` 指定第 3000、3001、26000、26001 个设计边源，通过 `simulation/queue_green_screening.py` 在 GPU 上串行试算；每源最多 1024 步，试验筛选残差为 5×10⁻⁴。队列进程已启动，日志位于 `output/device_model_inputs/green_interior_queue_stdout.log`、`green_interior_queue_stderr.log` 和通用队列记录；各列是否通过须在运行结束后核对，筛选通过并不代表弱项或物理端口已验证。

285. **内部第 3000 列试算结果**：真实相对残差 4.96234×10⁻⁴，求解耗时约 140.5 秒，已进入筛选目录；队列继续计算第 3001 列。该列是暂定算子的单位代数源响应，物理归一化和弱响应精度仍未验证。

286. **内部第 3001 列与相邻互易检查**：第 3001 列真实相对残差 4.93288×10⁻⁴，进入筛选目录，队列总耗时约 154.2 秒。与第 3000 列的互易项绝对差 2.38310×10⁻¹⁰，相对于该对最大幅值约 0.03426 的差为 6.95617×10⁻⁹；数据在 `output/device_model_inputs/green_neighbour_3000_3001.json`。仅验证同一暂定算子下这一对响应的数值一致性，不代表物理端口或弱响应精度；队列继续处理剩余源。

287. **内部第 26000 列试算结果**：真实相对残差 4.82516×10⁻⁴，已进入筛选目录，队列总耗时约 187.3 秒；第 26001 列正在计算。该结果是暂定离散模型的代数响应，不代表器件级物理验证。

288. **内部队列完成与互易检查**：第 26001 列真实相对残差 4.82084×10⁻⁴，已进入筛选目录，队列总耗时约 178.5 秒；本队列四列均通过筛选，目录现共 16 列。第 26000 与 26001 列互易项绝对差 8.09260×10⁻¹²，相对差 3.98351×10⁻¹⁰，数据在 `output/device_model_inputs/green_neighbour_26000_26001.json`。这个对照只覆盖同一暂定算子的一对响应，不能证明全矩阵或端口的物理精度。

289. **16 列交叉耦合审计**：提取 `output/device_model_inputs/green_submatrix_sixteen.npz` 和同名 JSON，检查 120 对非对角互易项。整体转置偏斜相对范数约 1.99×10⁻⁸，但逐对相对差的中位数约 65.4%，绝对差中位数约 1.30×10⁻¹⁰。按代数量级分组作为诊断示例：107 对幅值小于 10⁻⁶ 的弱项相对差中位数约 72.6%；11 对幅值至少 10⁻³ 的强项最大相对差约 1.39×10⁻⁷。这里的分组阈值不是工程验收标准，绝对误差能否忽略仍取决于像素约束求解的条件数及最终端口响应；不可仅凭整体矩阵范数或弱项相对差判断优化精度。

290. **弱项差异的约束传播试验**：使用现有 16 列与 Port 1 背景检查点，对 4、8、16 条设计边施加人为代数约束，分别以 G 和 G 的转置计算候选端口校正，结果在 `output/device_model_inputs/green_submatrix_constraint_sensitivity.json`。三个子矩阵条件数依次约 1.73、9.12、1.33×10⁵；16 边案例中两种矩阵给出的两个端口校正绝对差约 1.95×10⁻¹¹ 和 7.96×10⁻¹²，相对各自校正量约 0.0061% 和 0.0063%。这只衡量转置反对称差异对特定人为边约束的影响，不能覆盖共同误差、弱端口耦合误差或完整像素版图；Port 1 背景残差仍约 4.67%，端口未校准，故不是 S 参数误差或准确度验收。较大条件数提醒后续图案应检查误差放大。

291. **固定背景独立 FDTD 对照**：`simulation/openems_same_mesh.py` 新增 `--background`，保留固定金属、基板和端口，移除优化区所有像素金属，并在清单中标记背景模式及像素数据哈希；恢复后处理时检查模式与几何。`--background --validate-only` 确认 205×195×27 条输入网格线；88 项现有 unittest 通过。已启动最多 300000 步、8 线程的独立 openEMS 试算，输出 `output/sic_openems_background/`，运行日志 `output/sic_openems_background_run.log`。进程在启动后经核查存活；结果、实际终止原因及参考面、端口、PML 和时间收敛均待核查。同网格不代表两种求解器端口和 PML 完全相同，FDFD 背景端口源也尚未收敛，因此不能预先认定对照通过。

292. **固定背景 FDTD 结果与初步对照**：openEMS 于 52560 步报告能量 −50.01 dB，达到设定时间终止门槛，耗时约 1348.5 秒；终止审计见 `output/sic_openems_background/termination_audit.json`，端口数据在同目录 `s_parameters.csv`。距离 5.8 GHz 最近的 5.77706 GHz 样点，FDTD 的 |S11| 约 0 dB、|S21| 约 −113.48 dB；5.8 GHz FDFD 未收敛检查点的候选值分别约 −12.60 dB、−133.15 dB，详见 `provisional_fdfd_comparison.json`。频点不完全相同，FDFD 残差仍约 4.67%，端口和 PML 也不同；反射幅度有明显差异，尚不能归因于某一因素或认定任何一方的物理精度，更不能认定 PNGF 通过验证。FDTD 已达到时间能量门槛，但网格、边界、端口和时窗敏感性仍需核查。

293. **5.8 GHz 精确频点与时窗敏感性**：利用原始端口时域记录在 5.8 GHz 直接计算 DFT，FDTD |S11| 约 0.000035 dB、|S21| 约 −113.40 dB，修正第 292 项只能使用邻近频点的限制；FDFD 候选值分别约 −12.60、−133.15 dB，输入反射差异仍明显。以同一轨迹 90% 时长与全时长比较，S11 和 S21 复数绝对变化分别约 1.82×10⁻⁷ 和 2.76×10⁻⁷；对于约 2.14×10⁻⁶ 幅值的弱 S21，后者不可忽视。结果见 `output/sic_openems_background/time_truncation_diagnostic.json` 与 `provisional_fdfd_comparison.json`；嵌套时窗并非独立长时仿真，不能证明网格、PML 和端口收敛。

294. **候选反射的求解路径敏感性**：核对 7 个固定背景 Port 1 检查点的网格、端口、算子与频点指纹后，候选 |S11| 范围为 −17.16 至 −12.60 dB，真实残差范围约 4.67%–5.59%；记录见 `output/device_model_inputs/background_port1_candidate_history.json`。这些检查点有共同历史，不能视为完全独立的解，也不能证明误差上界；但候选反射随求解路径变化数 dB，说明当前差异不能可靠归因于端口定义，必须同时处理端口源求解与建模校准。

295. **端口几何与观测方式核对**：检查 openEMS 模型 XML 与 FDFD 输入，两个端口的竖直路径坐标分别为 (4.87, 0, 0–0.1) mm 和 (9.13, 0, 0–0.1) mm，名义阻抗均为 50 Ω；FDTD 使用带 caps 的集总元件，电流由中间高度的磁场环路探针取得，FDFD 以分段电场线积分和候选入射源归一化构造响应。数据见 `output/sic_openems_background/port_definition_geometry_audit.json`。路径和名义阻抗一致不能证明离散端口负载、激励、相位约定或物理精度等价。

296. **FDFD 两种候选端口观测**：从三个已有 Port 1 场检查点重建未加载算子的磁场环流，并插值到中间截面，与直接电压归一化方式比较。最新检查点中，两种候选 |S11| 分别约 −12.52 dB 和 −12.60 dB，差约 0.08 dB；结果在 `output/device_model_inputs/background_port1_magnetic_wave_audit.json`。两者使用同一未收敛场和同一离散算子，因此不是独立物理验证；该检查表明在此检查点，仅切换这两种候选观测方式不能消除与 openEMS 约 0 dB 的差异，不能排除求解误差或端口负载、边界等模型差异。

297. **端口源二次型平衡诊断**：对三个固定背景检查点重新作用完整候选算子，核对残差并计算场与残差的复数内积；最新检查点的真实相对残差为 4.6666%，但场-残差内积的虚部约为场-源项内积虚部的 38.10%，另两个检查点约 38.43%、38.33%，记录在 `output/device_model_inputs/background_port1_quadratic_balance.json`。这是同一离散方程的代数平衡缺口，不等于辐射功率或物理误差上界；它表明当前整体残差百分比不能单独保证涉及场二次型的能量平衡可靠，现阶段不宜用该近似场判定反射差异的原因。

298. **端口观测互易残差估计**：利用当前算子的复对称互易关系，以同一未收敛近似场作伴随近似，计算端口 1 候选反射的残差一阶修正（转置内积，不取共轭）；记录在 `output/device_model_inputs/background_port1_reciprocal_correction.json`。最新检查点的候选 S11 由约 0.2300−0.0452j 加上约 0.3829−0.2150j 的估计修正，得到约 0.6129−0.2602j，幅值约 −3.53 dB。该修正相对原观测量很大，支持整体残差可能显著影响端口；剩余二次误差未知，且端口/PML 未校准，修正值不是验收的 S 参数，靠近 openEMS 的幅度也不能证明修正后更准确。

299. **同源检查点子空间组合**：校验七个 Port 1 检查点的网格、算子、频点和源指纹，以其场差为方向最小化原方程残差，并重新作用完整算子验算。真实残差从 4.6666% 降至 4.6191%，候选 |S11| 约 −12.94 dB；数据与仅供研究的场向量分别为 `output/device_model_inputs/background_port1_affine_subspace.json` 和 `background_port1_affine_subspace_vector.npy`。此法未计历史解生成成本，改善很小且未证明端口准确，不能将诊断向量作为验收解；不为极小残差反复追加同类试验。

300. **互易观测诊断可复用实现**：`simulation/reciprocal_observation.py` 将第 298 项同源观测的一阶残差修正整理为函数；前提是复对称算子、右端与观测向量一致，使用不取共轭的转置内积。`tests/test_reciprocal_observation.py` 用可直接求解的复对称小系统验证修正和二次余项恒等式，并检查非法输入，2 项测试通过。未知的二次余项使该修正不是误差界，也不能替代实际模型的端口校准。

301. **多检查点互易修正敏感性**：对第 294 项七个同源检查点重新计算原方程残差，并使用第 300 项函数修正候选 Port 1 自观测；修正前 |S11| 约 −17.16 至 −12.60 dB，修正后约 −5.91 至 −3.53 dB，复数值见 `output/device_model_inputs/background_port1_reciprocal_history.json`。这表明修正对检查点选择仍敏感，不能把较稳定的幅值范围或接近 openEMS 的结果当作收敛、准确度保证或物理验证；剩余二次误差未知，检查点历史也有重叠。

302. **空间覆盖扩展队列**：`config/green_spatial_source_plan.json` 指定 8 个分别属于此前未覆盖候选镜像轨道的设计边源，涵盖两个面内方向；使用 `simulation/queue_green_screening.py` 单 GPU 串行试算，单列迭代上限 1024、试验筛选残差 5×10⁻⁴。日志在 `output/device_model_inputs/green_spatial_queue_stdout.log` 和 `green_spatial_queue_stderr.log`；进程启动并不代表任何列通过。候选镜像轨道仅用于位置覆盖规划，不意味着已验证镜像复用；端口和完整矩阵仍待验证。

303. **空间覆盖第 1500 列**：真实相对残差 4.77987×10⁻⁴，通过本次数值筛选，队列耗时约 135.3 秒；目前目录共 17 列。队列继续运行第 4500 列，验收以最终记录为准；此结果仍是暂定模型的代数响应。

304. **空间覆盖第 4500 列**：真实相对残差 4.79923×10⁻⁴，通过数值筛选，队列耗时约 150.4 秒；目录现有 18 列，队列接续第 7500 列。物理端口与弱耦合仍待验证。

305. **空间覆盖第 7500 列**：真实相对残差 4.79749×10⁻⁴，通过数值筛选，队列耗时约 158.1 秒；目录现有 19 列，队列接续第 10500 列。这仅是暂定固定背景的部分响应。

306. **空间覆盖第 10500 列**：达到 1024 步预算后真实相对残差约 0.004289，高于本轮 5×10⁻⁴ 筛选门槛，未进入目录；队列总耗时约 275.0 秒，继续第 25000 列。按当前工程精度策略暂不对该列反复续算，实际可用性需结合目标响应误差进一步判断；日志中进程返回码 0 不代表该列通过验收。

307. **空间覆盖第 25000 列**：真实相对残差 4.73095×10⁻⁴，通过数值筛选，队列耗时约 167.2 秒；当前目录共 20 列，队列继续第 28000 列。这些均为暂定模型的部分代数响应。

308. **空间覆盖第 28000 列**：真实相对残差 4.98311×10⁻⁴，通过数值筛选，队列耗时约 174.9 秒；当前目录共 21 列，队列继续第 31000 列。通过残差筛选不代表端口与弱项已经校准。

309. **空间覆盖第 31000 列**：真实相对残差 4.97983×10⁻⁴，通过数值筛选，队列耗时约 174.4 秒；当前目录共 22 列，队列继续最后的第 34000 列。该列未经过物理端口校准。

310. **空间覆盖队列完成**：第 34000 列真实相对残差 4.93124×10⁻⁴，队列耗时约 183.2 秒。本批八列中七列通过数值筛选，第 10500 列未通过；目录现有 23 列。结果仍不构成完整 Green 矩阵，弱耦合、实际端口与物理模型尚待验证。

311. **已计算列低秩可行性初查**：将目前 23 条已筛选列组成 47098×23 样本矩阵进行奇异值分解；保留样本 Frobenius 范数平方的 90%、99%、99.9% 分别需 13、17、22 个奇异方向，结果保存在 `output/device_model_inputs/green_screening_sample_svd.json`。该空间样本未显示出可大幅压缩所有响应的全局低秩结构，强局部响应对该指标影响较大；这不是完整矩阵的秩估计，也不能保证任意版图或端口响应的压缩误差。后续若研究加速，应区分近场和远场，而不能仅依据少量列假定整个矩阵低秩。

312. **远场分块低秩初查**：以源 x<5.7 mm、观测 x>8.3 mm 选出 11 条已计算列与 8290 个观测边，样本块保存 90%、99%、99.9% Frobenius 范数平方分别需要 3、5、6 个奇异方向；块内最大绝对值约 4.89×10⁻¹⁰，结果见 `output/device_model_inputs/green_far_block_sample_svd.json`。这些远场条目很弱，与此前互易绝对差处于相近量级，可能受求解误差显著影响；不能据此证明物理远场低秩或直接用于压缩。需先核查对应条目的独立解误差及对最终观测的影响。

313. **远场同源检查点稳定性**：对第 0 个源、x>8.3 mm 的 8290 个观测边，核验算子和端口指纹并比较四个已保存解。以真实残差 1.80366×10⁻⁶ 的结果作比较基准，残差约 9.96×10⁻⁶、1.97×10⁻⁵、5.00×10⁻⁵ 的结果在该远场子向量上的相对 L2 差分别约 93.1%、94.5%、107.5%；基准远场 L2 范数约 2.06×10⁻⁹。结果在 `output/device_model_inputs/green_far_source0_convergence_audit.json`。这些结果共享部分历史，基准也不是精确解，但差异已经说明第 312 项远场块的数值稳定性未得到证明，不应直接用于物理低秩压缩。

314. **远距离耦合双向残差修正诊断**：读取第 0、149 列的完整场检查点，核验固定背景指纹并各自重算原方程残差；二者对应的远距离互易项原始绝对差约 9.87×10⁻¹²，以对方的近似场作伴随方向计算残差修正后，两个数值在约 1.54×10⁻²⁴ 范围内相同；第 0 列方向的修正幅值约 1.93×10⁻¹²。数据在 `output/device_model_inputs/green_far_pair_0_149_residual_correction.json`。修正后双向相等是复对称算子下的代数恒等式，并非独立收敛证据；剩余双线性误差未知，不能把该值当作经过验证的远场耦合。

315. **区域内部空间采样队列**：`config/green_quadrant_source_plan.json` 记录优化区左下象限 4×2 位置、每处 Ex 和 Ey 共 16 个源及坐标，候选镜像轨道与现有样本不重复；通过 `simulation/queue_green_screening.py` 单 GPU 串行运行，每列最多 1024 步，筛选门槛 5×10⁻⁴。日志为 `output/device_model_inputs/green_quadrant_queue_stdout.log` 和 `green_quadrant_queue_stderr.log`；启动后逐项检查结果，未通过者不纳入目录。候选镜像轨道仅用于规划样本分布，不表明镜像重建或物理端口已验证。

316. **区域采样第 3009 列**：真实相对残差 4.94980×10⁻⁴，通过数值筛选，队列耗时约 157.8 秒；目录现有 24 列，队列继续第 3028 列。该列未经过物理端口校准。

317. **区域采样第 3028 列**：真实相对残差 4.79712×10⁻⁴，通过数值筛选，队列耗时约 174.9 秒；目录现有 25 列，队列继续第 3046 列。这是同一暂定模型的部分代数响应。

318. **区域采样第 3046 列**：真实相对残差 4.96972×10⁻⁴，通过数值筛选，队列耗时约 167.0 秒；目录现有 26 列，队列继续第 3065 列。此项不代表物理端口或弱耦合已验证。

319. **区域采样第 3065 列**：真实相对残差 4.95662×10⁻⁴，通过数值筛选，队列耗时约 166.2 秒；目录现有 27 列，队列继续第 8709 列。完整矩阵和物理验证仍待完成。

320. **区域采样第 8709 列**：真实相对残差 4.86820×10⁻⁴，通过数值筛选，队列耗时约 183.0 秒；目录现有 28 列，队列继续第 8728 列。端口校准和远场精度仍待验证。

321. **区域采样队列完成**：第 315 项计划的 16 列均已完成并通过数值筛选，真实相对残差范围为 4.75885×10⁻⁴ 至 4.96972×10⁻⁴；当前目录共有 39 列。各源、耗时及验收状态见 `output/device_model_inputs/green_quadrant_queue_stdout.log`，残差见 `green_column_catalog.json`。队列和 GPU 进程已结束；这些样本仍不足以构成完整矩阵，也不代表远场弱耦合或端口已经完成物理验证。

322. **区域内正交方向互易检查**：对该批 8 组邻近 Ex/Ey 源的交叉响应核验模型指纹并比较互易项，最大相对差约 1.13×10⁻⁸，最大绝对差约 4.16×10⁻¹⁰；详细数据见 `output/device_model_inputs/green_quadrant_cross_polarization_reciprocity.json`。此对照只支持这些同算子局部强响应的数值一致性，不扩展为远场弱项或物理端口准确度。

323. **单个实际像素的完整自由度试算**：根据当前像素到 Yee 边映射，左下角像素（行 0、列 0，零起始）对应 24 个可变切向边，其中 5 列已在筛选目录中；`config/green_single_pixel_source_plan.json` 记录全部 24 边及缺失的 19 个源。已用 `simulation/queue_green_screening.py` 启动单 GPU 串行试算，日志为 `output/device_model_inputs/green_single_pixel_queue_stdout.log` 与 `green_single_pixel_queue_stderr.log`。需逐项核验残差，若有列未通过则像素数据仍不完整；即使全部通过，也只是建立单像素同一离散模型的后续对照条件，不代表完整矩阵或端口物理校准完成。

324. **单像素第 2 个设计边源**：真实相对残差 4.71484×10⁻⁴，通过数值筛选，队列耗时约 125.2 秒；该像素 24 个边中已有 6 列通过筛选，队列继续第 151 列。端口和弱耦合的物理准确性仍待验证。

325. **单像素第 151 个设计边源**：真实相对残差 4.86366×10⁻⁴，通过数值筛选，队列耗时约 116.5 秒；该像素 24 条边中已有 7 列通过筛选，队列继续第 152 列。这仍是同一暂定模型的筛选结果。

326. **单像素第 152 个设计边源**：真实相对残差 4.90066×10⁻⁴，通过数值筛选，队列耗时约 116.0 秒；该像素 24 条边中已有 8 列通过筛选，队列继续第 300 列。完整像素与物理端口仍待验证。

327. **单像素第 300 个设计边源**：真实相对残差 4.62178×10⁻⁴，通过数值筛选，队列耗时约 119.9 秒；该像素 24 条边中已有 9 列通过筛选，队列继续第 301 列。完整像素与物理端口仍待验证。

328. **单像素第 301 个设计边源**：真实相对残差 4.63440×10⁻⁴，通过数值筛选，队列耗时约 117.3 秒；该像素 24 条边中已有 10 列通过筛选，队列继续第 302 列。完整像素与物理端口仍待验证。

329. **单像素第 302 个设计边源**：真实相对残差 4.67586×10⁻⁴，通过数值筛选，队列耗时约 118.3 秒；该像素 24 条边中已有 11 列通过筛选，队列继续第 450 列。完整像素与物理端口仍待验证。

330. **单像素队列内存不足与恢复**：第 450 列真实相对残差 4.77464×10⁻⁴，通过数值筛选。此后部分源因 Windows 可用物理内存低于 2 GiB 在求解前退出，未产生验收结果；当前原队列仍有最后一列运行。`simulation/queue_green_screening.py` 新增 `--wait-for-memory`：识别明确的该内存不足错误后，每隔 30 秒重试同一源，逐次保留日志，不对其他错误无限重试；相关现有队列测试 2 项通过。原队列结束后应利用计划和该选项仅补算目录缺失的源，避免同时启动多个 GPU 求解。

331. **单像素缺失源补算**：原队列已结束，其中 9 个源因内存不足未进入求解；其余 10 个新源通过筛选。已用 `--wait-for-memory` 启动仅含缺失源的串行补算，独立日志为 `output/device_model_inputs/green_single_pixel_retry_stdout.log` 和 `green_single_pixel_retry_stderr.log`；第 451 列已通过，当前像素 24 条边中已有 16 列通过筛选。补算尚在运行，内存等待不改变残差或物理验收条件。

332. **单像素第 452 列补算**：真实相对残差 4.82475×10⁻⁴，通过筛选；该像素 24 条边中已有 17 列通过筛选，补算继续运行。物理端口和完整像素验证仍待完成。

333. **单像素第 23552 列补算**：真实相对残差 4.63353×10⁻⁴，通过筛选；该像素 24 条边中已有 18 列通过筛选，补算继续第 23553 列。数值筛选不等于物理验证。

334. **单像素第 23553 列补算**：真实相对残差 4.76790×10⁻⁴，通过筛选；该像素 24 条边中已有 19 列通过筛选，补算继续第 23701 列。数值筛选不等于物理验证。

335. **单像素第 23701 列补算**：真实相对残差 4.72263×10⁻⁴，通过筛选；该像素 24 条边中已有 20 列通过筛选，补算继续第 23702 列。数值筛选不等于物理验证。

336. **单像素第 23702 列补算**：真实相对残差 4.90207×10⁻⁴，通过筛选；该像素 24 条边中已有 21 列通过筛选，补算继续第 23703 列。数值筛选不等于物理验证。

337. **单像素第 23703 列补算**：真实相对残差 4.64321×10⁻⁴，通过筛选；该像素 24 条边中已有 22 列通过筛选，补算继续第 23704 列。数值筛选不等于物理验证。

338. **单像素第 23704 列补算**：真实相对残差 4.77904×10⁻⁴，通过筛选；该像素 24 条边中已有 23 列通过筛选，补算继续最后的第 23852 列。数值筛选不等于物理验证。

339. **单像素子矩阵数据齐备**：最后的第 23852 列真实相对残差 4.75206×10⁻⁴，通过筛选；该像素 24 条边的响应列均已齐备，目录总计 58 列。已提取 `output/device_model_inputs/green_single_pixel_00.npz` 与对应 JSON：24×24 子矩阵的相对转置偏斜约 3.55×10⁻⁸，2 范数条件数约 3.65×10⁵。该条件数提示约束求解可能放大误差；全局偏斜受强项主导，数据齐备不等于端口响应、单像素开关与直接求解或物理模型已验证，后续须继续实际模型对照。

340. **单像素实际网格直接对照**：`simulation/single_pixel_direct_check.py` 使用第 3009 个设计边的单位代数源与已计算的 24 条像素边列，计算加金属约束后的 Green 子矩阵预测，并独立对同一个三维离散算子施加零场约束求解；核对几何、算子和端口指纹。`tests/test_single_pixel_direct_check.py` 的小矩阵约束对照通过。实际网格求解已启动，日志为 `output/device_model_inputs/single_pixel_direct_check_stdout.log` 和 `_stderr.log`；必须先检查求解残差及输出才能判断预测差异。此案例不使用已校准物理端口，也不等于 ADS 验证或完整 Green 矩阵。

341. **直接对照残差与工程容差试算**：首轮直接约束解达到 1024 步后真实相对残差约 0.001196，未达到该轮 5×10⁻⁴ 门槛，未输出对照误差；结果见 `output/device_model_inputs/single_pixel_direct_check.json`。按用户要求避免过度追求极小残差，脚本新增 `--rtol` 和独立 `--output`，已启动 0.002（0.2%）门槛的对照试算，结果保存在独立文件，不覆盖首轮；小矩阵约束测试仍通过。宽松门槛仅用于评估此案例响应量级，须报告实际残差、输出误差及高条件数限制，不能自动认定工程验收。

342. **单像素直接对照结果**：0.2% 门槛的三维约束求解完成，真实相对残差 0.001927；设计区全向量与 24 边 Green 预测的相对 L2 差约 1.133×10⁻⁶，最大绝对差约 6.49×10⁻⁹，结果见 `output/device_model_inputs/single_pixel_direct_check_rtol002.json`。在该单位代数源下，预测的像素引起变化范数仅为背景设计场范数约 1.62×10⁻⁵，因此整体场相对误差受未变化部分主导；用两者量级估算，差异约为预测像素变化范数的 7%，不能将整体相对误差直接当成像素效应或端口的精度。子矩阵条件数约 3.65×10⁵、参考直接解仍有 0.193% 残差；该单一案例支持进一步验证，不构成物理 S 参数或完整格林函数验收。

343. **第二个激励的单像素对照**：脚本新增 `--source` 参数及相对于预测和直接像素变化量的误差指标，小矩阵约束测试通过。已启动第 1500 个设计边单位源、0.2% 残差门槛的独立对照，结果待核查；与首例同属暂定离散算子，非物理端口校准。

344. **第二个激励对照结果**：第 1500 边单位源的直接约束解真实相对残差约 0.001932；Green 预测与该直接解的差，相对于预测像素变化量 L2 范数约 0.0623%，结果见 `output/device_model_inputs/single_pixel_direct_check_source1500.json`。该比较中两个变化量使用同一筛选背景列，故共同背景误差可能抵消；参考直接解也不是精确解。此结果支持这一特定近距代数源和单像素案例的同算子一致性，不证明其他激励、物理端口或完整 Green 函数准确。

345. **单像素候选端口观测对照**：`simulation/single_pixel_direct_check.py` 增加单位设计边源下两个候选端口的背景、像素预测和直接解电压及相对像素变化的差异；以源 1500、0.2% 目标残差启动独立重算，输出 `output/device_model_inputs/single_pixel_direct_check_source1500_ports.json`，实际结果待核查。端口值仍未校准，且单位设计边源不等价于实际物理端口激励；小型约束算子测试通过。

346. **单像素候选端口对照结果**：第 345 项在用户要求停止运行前已结束；两个端口候选电压的预测与直接解绝对差约 7.90×10⁻¹¹ 和 5.55×10⁻¹²，相对预测像素变化量分别约 562% 和 95.8%。端口量很弱，比例对分母及共同背景误差敏感；此结果说明该案例端口观测一致性尚未得到证明，不是已校准 S 参数。当前无本工程 GPU 计算进程，按用户要求停止后续运行。
