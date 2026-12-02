# PiPlus 完整轨迹验证：未通过（2026-11-30）

**不能将此前 G1 的一致性和加速比直接用于 PiPlus。** 本次对完整输入发起验证，原版及两个加速后端均中途失败；同时发现加速版相对原版有不可忽略的轨迹偏差。这是失败报告，不是全轨迹验证通过记录。

## 输入和固定条件

- 原分支 `feat/piplus-local-region-umr` 基准 `042e5949`，加速集成 `862aa97`。
- 按用户要求，输入使用现有 LAFAN1 `dance1_subject2` 的 SMPL-X 转换结果：3945 帧、30 FPS。没有改用其他动作、截断输入、分段重置或跳过失败帧。
- 机器人为仓库自带 PiPlus 22DOF / 40V 0908，nq=29、nv=28。机器人、T-pose、局部分界 profile、关节限位、手臂每步限制、3 次逐帧迭代/首帧60次、自碰撞硬约束、6 mm 表面地面约束及平滑配置，均使用原分支设置。
- 人体模板与原 SOMA uniform 示例不同，因此重新训练 PiPlus 与该 SMPL-X 模板的 4096 点映射：500 epochs、seed=0、CUDA。三个后端复用完全相同的产物，未复用 G1 slots。
- 实际捕获 4096 个点、选中 456 个点；局部分界限制 2368 点，最大绑定误差 `3.802903952514175e-9 m`。原 SOMA 示例的2411点数量不能套用到本 SMPL-X 模板。三个后端保存的绑定数组逐项一致，源边界标签恢复数为0。
- Ubuntu/i9-12900K/RTX4060，MuJoCo3.3.7、Clarabel0.11.1，OMP/OpenBLAS/MKL线程上限4。

## 完整运行结果

首先执行真实 `scripts/local_regions/retarget.py --backend native` 完整入口；随后让审计基准也经由该入口加载校准和绑定 hooks，分别运行 native、cpp、cpp_core。

| 后端 | 已完成帧 | 失败源帧（零起始） | 已成功 QP 次数 | 结果 |
|---|---:|---:|---:|---|
| native | 2080 | 2080 | 6297 | PrimalInfeasible |
| cpp | 2080 | 2080 | 6297 | PrimalInfeasible |
| cpp_core | 2080 | 2080 | 6297 | CoreFailed；失败输入与cpp相同 |

失败发生在源时间69.333秒、第2081帧的第1次线性化。`cpp_core` ABI目前把非成功状态合并为CoreFailed，不把这个字符串当作独立的不可行分类证据；其失败矩阵/输入与cpp一致，cpp用原wheel返回PrimalInfeasible。

全部输入帧都已进入人体准备流程；两个加速后端分别通过3945帧源距离逐元素核对，以及6298个QP（含失败QP）的同输入 CSC 数据/索引、q、b、锥结构核对。**这里的同输入核对是各自状态下加速装配对原装配的检查，不表示native与cpp在不同轨迹状态下得到的QP仍相同。**

## 失败项一：原版约束不可行

保存失败状态及P/q/A/b后独立重放，原Clarabel仍返回PrimalInfeasible。该问题有28个变量、179个线性约束（44个步长/关节边界、77个地面、58个自碰撞），另有23维SOC约束。

失败状态双脚碰撞几何最深有约15.42 mm重叠，原配置只容许1 mm。仅保留线性约束时可行，但满足它们所需的最小关节增量二范数大于原SOC步长上限：

| 检查 | 结果 |
|---|---:|
| 原SOC半径 | 0.4 |
| Clarabel最小范数诊断 | 0.6888233074 |
| 独立SLSQP最小范数诊断 | 0.6888233049 |
| 两种诊断最大线性约束违反 | ≤3e-12 |

保留原SOC并移除自碰撞约束的**诊断问题**可行，进一步指向碰撞解脱需求与步长上限冲突。这些诊断没有用于生成轨迹，没有放宽实际重定向的约束或修改求解精度。

## 失败项二：加速轨迹与原版不一致

`cpp` 与 `cpp_core` 的2080帧float64姿态、6297个步长和失败输入逐元素一致。但相对native：

- 最大关节差：`0.0814495416 rad`，约 **4.6667°**，出现在帧2009的`r_calf_joint`。
- 最大根位置分量差：`0.0023841972 m`；最大四元数分量差：`0.0044428102`。
- 首帧姿态差约`1.24e-14`，帧430首次超过`1e-6`，后续存在明显放大。

原/加速绑定相同、源距离相同、同输入装配相同，且Rust ABI与cpp轨迹完全一致，已排除这些环节引入额外差异。剩余重点是QP前的几何/雅可比/残差批处理及接触敏感性；具体哪个数值变换首先触发接触分支变化，尚未完成逐核定位。不能将最终4.67°差异视为可接受的舍入误差。

## 已完成前缀的质量检查

以下仅为失败前2080帧的未滤波float64姿态，**不是完整输出或最终LQR结果**：

| 指标 | native | cpp_core |
|---|---:|---:|
| 关节限位最大违反 | 0 | 0 |
| 表面采样点最低高度 | 5.989883 mm | 5.989884 mm |
| 低于地面0的帧数 | 0 | 0 |
| 对6mm余量的最大违反 | 约0.010117 mm | 约0.010116 mm |
| 自碰撞距离低于-1mm的帧数（1µm容差） | 24 | 24 |
| 最深自碰撞 | 15.42156 mm | 15.41993 mm |

视频仅回放这个前缀，明确标注FAILED和未做LQR；没有补帧或伪造完整结果。未完成全轨迹预热，因此不提供全轨迹速度、平均帧耗时或PiPlus加速比。

## 工程修复和复现

本轮只修复SMPL-X审计元数据`source_joint_names=None`的兼容问题，使`--soma-assets`对SMPL-X输入可省略，并给基准增加真实局部分界入口和失败输入保存。未修改三个受SHA保护的原算法文件，也未修改本次发现偏差的加速内核。

准备配置时使用原`piplus_40v_0908_settings.json`，继承`humanoid_retarget_defaults.json`，设置本机SMPL-X路径、现有SMPL-X动作目录和`dance1_subject2`，start=0/end=-1/stride=1/max_frames=0，为数据集、训练和输出指定独立目录。随后按原build/train→capture→prepare流程生成与该输入匹配的产物。

```bash
python scripts/benchmark_acceleration.py --backend native \
  --local-region-prepared PREPARED --out output/piplus_native_audit \
  --audit --repeats 1 -- --config CONFIG
```

另外在独立目录对cpp、cpp_core运行同命令。`--audit`在RuntimeError时保存`failed_P.npz`、`failed_A.npz`、`failure.npz`和`failure.json`，随后原样抛错；没有恢复/跳帧策略。`completed_frames`是已完成求解调用数，本报告start=0/stride=1/单向模式才能直接对应下一源帧；其他采样/双向场景不能这样推算。

25项单元测试通过不改变本次端到端验证失败的结论。[机器可读摘要](piplus_acceleration_validation.json)。下一步应分别处理原版碰撞可行性和加速数值一致性，然后重新从第0帧验证完整输入。
