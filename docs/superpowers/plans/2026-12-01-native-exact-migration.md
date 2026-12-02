# Native Exact Migration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox syntax.

**Goal:** 在严格功能/过程/结果等价门槛下，完成首个C++迁移组件和可复核实验。
**Architecture:** 冻结Python参考、hash固定的局部替换、逐调用shadow/trace、独立性能对照。首轮仅迁移QP约束CSC打包；其他计算保持原调用。
**Tech Stack:** Python/NumPy/SciPy/MuJoCo/Clarabel0.11.1、C++17/ctypes、Ubuntu4060。
**Spec:** docs/superpowers/specs/2026-12-01-native-exact-migration-design.md

## Global Constraints

- 基线66441b7；不改目标函数、约束、求解精度、warm start、DP/LQR。
- 不允许allclose替代位一致；保留失败语义。
- 不叠加已有cpp/cpp_core；原始pin文件不改。
- shadow与性能运行隔离；新组件默认关闭。

## Review Focus

- 空约束/无限边界及±0：CSC结构和b字节一致。
- 软硬约束混合：松弛变量排列、成本与非负行顺序一致。
- SOC重复/越界/空dof：保留原过滤及行/锥顺序。
- 不可行与无效输入：不将异常吞掉或返回另一解。
- 连续QP及正反向完整轨迹：不泄漏求解状态，不混用后端。

### Task 1: 冻结参考与对比工具
**Files:** scripts/native_exact/reference.py, audit.py; tests/test_native_exact.py。
**Interfaces:** reference_pack(lower,upper,ineq_A,ineq_b,soft_rows,l2_groups) -> A,b,cones；strict comparison同时检查dtype、shape、原始字节。
- [x] 写原始函数提取及严格比较测试（±0、dtype差异必须失败），观察RED。
- [x] 固定common文件hash，直接提取指定AST段，保留原异常/运算。
- [x] 运行参考构造及错误输入测试，预期PASS。

### Task 2: C++ CSC组装与可选注入
**Files:** scripts/native_exact/constraints.cpp, build.py, constraints.py, __init__.py; tests/test_native_exact.py。
**Interfaces:** assemble(...) ->同一A,b,cones；install(common, mode='cpp'|'shadow')仅替换CSC段；编译产物带源/二进制hash。
- [x] 写随机、零大小、软约束、重复SOC和非有限边界测试，未编译时明确失败/可选跳过。
- [x] C++两遍扫描按列填入同一行序；检查长度/索引溢出，Python验证shape后调用。
- [x] shadow每次与原段严格对比，差异立即抛错且不进入求解器。
- [x] 对比相同QP的构造输入、求解状态/迭代/x及裁剪结果；保留原异常。

### Task 3: 真实轨迹trace、剖析与性能
**Files:** scripts/benchmarks/native_exact_trajectory.py, docs/native_exact_migration.md, 对应JSON。
**Interfaces:** 独立进程入口，选择reference/cpp/shadow；记录阶段时间、每QP输入输出hash、每帧warm-start输入/输出hash和最终NPZ。
- [x] 4060独立实验目录，从现有同一完整3945帧G1输入准备并保留一次source cache，确保各次输入完全相同。
- [x] 先短段shadow与错误路径，后完整轨迹shadow；记录首次偏差，不放宽阈值。
- [x] 独立reference/cpp trace逐事件对比，预期全等；完整输出所有字段全等。
- [x] 关闭trace/shadow做至少3轮配对性能实验；分开报告打包、构造、solve及整体，不把单组件收益当整体。
- [x] 覆盖未通过就保持实验状态，不开启默认；记录未验证的PiPlus/其他输入。

### Task 4: 审查与交付
- [x] 一次独立代码审查；重要缺陷先写失败测试再修复。
- [x] 本地与Ubuntu运行完整测试；核对原pin文件不变。
- [x] 提交实验实现与计划/报告；后续组件必须依据本轮profile单独计划，不声称全迁移完成。

## 执行结果与范围

第一里程碑完成：计划中的参考工具、CSC组件、G1全轨迹严格对照、3轮同版本性能测试和独立审查。详见`docs/native_exact_migration.md`。并不表示设计里的完整工作流迁移已完成；后续运动学/残差/帧循环及PiPlus端到端验证仍需单独实施。

边界修复采用原参考回退（二维边界/int32容量）与对齐拷贝，未改变正常计算路径。实际trace不包含Clarabel内部每次迭代回调，但逐QP输入/设置、状态/迭代次数、x/s/z、目标和残差全等，求解器代码不变。干净计时仍有两端相同的轻量计时包装。
