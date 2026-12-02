# 严格等价的原生迁移：第一阶段

本轮以66441b7为冻结基线，在`codex/native-exact-migration`分支实施。用户要求是功能、过程、结果一致；**不使用allclose放宽验收，不把已知PiPlus漂移的旧cpp/cpp_core并入本轮**。

这不是“完整工作流已改成C++/Rust”。完整迁移路线见[设计](superpowers/specs/2026-12-01-native-exact-migration-design.md)和[实施计划](superpowers/plans/2026-12-01-native-exact-migration.md)。本轮完成严格对照工具和第一个C++组件：QP约束CSC打包。

## 改了什么、没有改什么

`scripts/native_exact/constraints.cpp`接收已经由原版准备好的边界、不等式、松弛mask与SOC分组，按原顺序写入CSC的indptr/indices/data和右端b。覆盖有限上/下界、硬/软不等式、松弛变量非负行、多SOC、重复dof、空约束。只做复制、取负和常数填充，没有浮点归约。

仍由原版执行：紧界修正、JᵀJ、Jᵀr、阻尼和松弛成本、P上三角提取、Clarabel默认设置及每次新建求解器、内部求解、dq裁剪、运动学、碰撞、warm start、双向遍历、DP和LQR。Clarabel本身已经是Rust实现，本轮没有重写它。

`reference.py`对原common文件校验SHA-256，直接提取原CSC代码作为参考；`__init__.py`只替换明确的AST语句段。原common/retarget/source_self_contact三个pin文件不改。拒绝与旧加速注入混用。

C++编译禁用fast-math和FMA合并，发布源码而非跨主机二进制。原生入口前强制输入缓冲区C连续且对齐；特殊二维边界与超出int32 CSC容量的情况退回原段，保留原版的广播/异常行为，不擅自“修正”原算法。

## 等价验证口径

- 存储边界：dtype、shape、原始字节；CSC的行列结构、非零值和锥顺序；区分+0/-0，覆盖NaN/Inf打包。
- 每QP：J/r/边界等输入、实际提交的P/q/A/b/锥/设置、状态/迭代次数、完整x/s/z、目标值和原始/对偶残差、最终clip后的dq。
- 每帧：qpos_init、前两帧状态、接触锚点的输入/输出、迭代参数、返回qpos和cost。
- 轨迹：按事件顺序比较；全部12个NPZ字段shape/dtype/值一致，数值字段原始字节一致。比较的是数组内容，不要求ZIP时间戳一致。
- trace不记录求解耗时字段；未插入Clarabel内部逐迭代回调。相同求解器代码、设置、输入及最终内部状态/迭代次数均作对照。
- 等价结论限于同机固定依赖与线程数下的已测输入，不宣称Mac/Ubuntu跨架构位相同，也不宣称所有机器人/配置已验证。

### 验证方式

`--mode original`调用未替换的原函数；`reference`调用提取的原打包段；`shadow`在每QP同时计算两份打包结果，严格比较通过后才调用求解器；`cpp`只调用新打包组件。

120帧双向短段：240次frame调用、268次QP求解，original/reference/shadow/cpp的1552条trace事件及全部输出一致。

完整3945帧G1双向：7890次frame调用、7918次QP求解，original/shadow/cpp的47452条trace事件及全部输出一致。边界修复后另做完整shadow复验；最终验收与性能数据记录在`native_exact_4060_results.json`。

测试包含72组随机CSC形式、空矩阵/无限界、软硬混合、重复和越界SOC id、负零和非有限值、完整小QP、不可行与无效输入、未对齐缓冲区、二维边界以及容量回退。两项独立审查发现的问题均先复现失败再修复。

## 性能口径

RTX4060机器，固定1个CPU线程；同一G1、同一完整3945帧LAFAN输入、同一已准备好的只读source cache。计时不包含一次性人体特征缓存生成、C++编译或渲染；`main_seconds`包含消费者加载/绑定、正反向重映射、DP/LQR和输出保存，`process_seconds`另外包含解释器启动/导入。不能与上一轮“三条轨迹批次约188秒”直接比较。

trace/shadow用来验证，不用来报加速。性能运行关闭两者，但两端均保留相同轻量计时包装。前期开发轮保留，主表使用边界修复后的相同代码版本配对轮次；报告包含source hash。

参考实现的一次完整细分测量：逐帧函数75.54秒；QP总13.18秒，其中CSC约2.86秒、求解器构造2.28秒、内部求解4.94秒。嵌套时间不可直接相加；逐帧函数减去QP约62秒，是QP调用之外的计算（运动学、残差/Jacobian/约束构造和状态更新等），不能全部归为某一个子函数。

首个组件仅减少CSC构造开销。即使该组件快数倍，也不能声称整个重映射快数倍；最终三轮中位数见JSON及本报告的最终结果。

## 最终结果

边界修复后的同版本配对轮次2/3/4，三轮中位数如下。原版main三次为79.384/79.393/78.968秒，C++版为76.751/76.536/76.555秒。

| 指标 | 原版 | C++打包版 |
|---|---:|---:|
| 完整消费者main | 79.384 s | 76.555 s |
| 含进程启动/导入的wall | 80.525 s | 77.720 s |
| 双向逐帧函数合计 | 75.945 s | 73.143 s |
| QP函数合计 | 13.078 s | 10.785 s |
| 求解器构造 | 2.282 s | 2.272 s |
| 求解器内部solve | 4.888 s | 4.894 s |

完整消费者耗时减少**3.56%（1.037×）**。CSC打包的原参考单次profile为2.859秒，C++三轮中位数0.542秒，约5.27×；因参考阶段计时只有一轮，此组件倍数仅作阶段定位，不替代三轮整体对照。求解器内部solve时间基本不变，收益来自组装开销。

20个已运行case（包括短段、trace、shadow、开发计时及最终计时）均与对应原版输出一致。完整最终shadow的47452条事件一致；主表三个C++轮次及最终shadow的源码SHA-256与提交源码一致。本地/Ubuntu均62项测试，49通过、13项旧可选原生扩展测试跳过，新组件测试实际编译运行。

短段cProfile进一步发现高频调用：`point_rotation_jacobians`265702次、`point_jacobian`154214次、`normal_jacobian`111488次；帧函数自身Python时间也较大。该剖析有额外开销，不能将短段时间直接外推完整轨迹，不能将嵌套累计时间相加。它支持下一步优先检查运动学/Jacobian调用与残差行组装，而不是继续把大部分时间归到Clarabel内部。

## 使用及回退

该模块默认关闭，普通批量入口不受影响。先在目标主机编译：

```bash
python scripts/native_exact/build.py
python -m unittest discover -s tests -p test_native_exact.py
```

通过实验入口沿用原参数：

```bash
python scripts/benchmarks/native_exact_trajectory.py \
  --mode shadow --trace trace.jsonl --report report.json -- \
  --config ROBOT_CONFIG --data INPUT --slots SLOTS --out result.npz \
  --source-feature-cache CACHE.npycache --stream-chunk-frames 300
```

首次使用先shadow；性能测试用cpp且不传trace。回退直接用原入口或`--mode original`。不同模式使用独立进程，禁止在同一进程切换后端。

`scripts/benchmarks/native_exact_4060.py`记录本机实验流程，依赖上一轮batch实验保存的配置/输入路径；可用UMR_BENCH_ROOT/UMR_EXACT_WORK调整根目录。每个case目录只创建一次，避免覆盖证据。

## 下一阶段

依据本轮profile，优先细分QP调用之外的约62秒，并逐块迁移运动学调用和残差/Jacobian组装。逐帧循环最后迁移。任何需要替换原NumPy/BLAS归约的部分，先证明相同归约顺序及位一致；不能用“数学公式相同”代替验证，也不将更大的容差作为修复。

PiPlus、不同机器人、HOI/HSI完整动作和更广泛数据集尚未做本轮端到端验证。原PiPlus完整轨迹不可行与旧加速漂移问题保持原状。通过当前G1实验不意味着全工作流迁移已验收，也不启用默认后端。

完整工作流的最后阶段还包括输入解析/模型加载、GPU人体前向、特征预处理、批量调度与导出。它们也必须按相同参数、dtype、算子/坐标顺序与文件字段逐层对照；不能只把帧循环原生化就称“全工作流C++/Rust”。本轮未开始这些迁移。
