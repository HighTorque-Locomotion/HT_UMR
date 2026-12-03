# PiPlus 40V 0908 平地双脚支撑修正

当人体双脚在平地上保持静止，旧版 PiPlus 22DOF 重定向仍可能出现几毫米的悬脚和水平滑动。SOMA uniform BVH 和 SMPL-X 的受控测试都复现了这个现象。本功能在两个输入分支共用的局部分界入口读取已绑定的人体脚底点，对最终轨迹做一次可选的运动学修正。适合保留原动作并生成一个双脚支撑更稳的候选版本。默认关闭。

## 如何使用

先用这条动作原有的配置和**对应输入格式自己的** prepared 标定跑通 PiPlus 重定向。校准、机器人型号和目录结构见 [PiPlus 22DOF 指南](../README.md#piplus-22dof)。在同一条命令上加一个新的输出路径即可。下面以 SOMA 为例，环境变量指向用户已有的配置、标定和 SOMA 资产。

```bash
python scripts/local_regions/retarget.py \
  --config "$CONFIG" --prepared "$PREPARED" \
  --soma-assets "$UMR_SOMA_ASSETS_PATH" \
  --audit-dir output/clip/audit_with_support \
  --flat-support-output output/clip/motion_flat_support.npz
```

对 SMPL-X NPZ，指定 SMPL-X 配置与标定，省略上述命令中的整行 `--soma-assets`。每次使用新的审计目录和候选文件名。基线仍写入配置里的 `retarget.out`，按原入口行为写入，请给要保留的历史轨迹另选输出目录。候选输出与基线须为不同路径。只有完整求解和修正成功才发布候选文件。

候选 NPZ 沿用基线的 `fps`、`frame_ids`、关节顺序和来源信息，额外保存逐帧 `flat_support_weight`。权重为 0 的帧与**同一次求解的基线**逐值一致，介于 0 与 1 的帧为进出支撑时的渐变。全零表示没有找到合格的双脚窗口。用下面的命令核对，再用原有的 MuJoCo 播放器回放两个文件。

```bash
python - output/clip/motion.npz output/clip/motion_flat_support.npz <<'PY'
import sys
import numpy as np
with np.load(sys.argv[1]) as a, np.load(sys.argv[2]) as b:
    w = b["flat_support_weight"]
    assert np.array_equal(a["frame_ids"], b["frame_ids"])
    assert np.array_equal(a["qpos"][w == 0], b["qpos"][w == 0])
    edges = np.flatnonzero(np.diff(np.r_[False, w > 0, False])).reshape(-1, 2)
    print("修正区间 [起始输出帧, 结束输出帧)", edges.tolist())
PY
python scripts/visualize_robot_retarget_result.py \
  --result output/clip/motion_flat_support.npz --play
```

## 什么时候介入

- 在各自 Y-up 人体模板的左右脚分区内，各取模板高度最低四分之一的绑定点。逐帧跟踪**同一批**表面点，使用重定向后的世界坐标和机器人尺度（米）。双脚都必须满足条件。
- 两脚各自的采样点中位高度距地面小于 18 mm，脚底高差小于 14 mm，每个点相邻帧速度小于 35 mm/s。窗口至少持续 0.30 s。若任何点在窗口内的三轴位置极差向量长度超过 4 mm，跳过整段。这一项用来识别慢转脚。
- 对合格区间，用中间帧的足底位置、朝向与模型标记点间距确定水平锚点。只优化基座平移与十二个腿关节，按模型关节限位求解，并按八个足底碰撞胶囊的最低点补足地面间隙。首尾过渡约 0.18 s。基座朝向、手臂和头部沿用原轨迹。
- 适用前提是输入采用正确的尺度、朝向和地面基准，而且支撑平面是世界坐标的 z=0。源预处理若把平台或物体顶面重新对齐到零高度，检测器无法分辨它与地面。单脚支撑、斜坡、缺场景资产、腾空及滚足阶段须结合具体场景评估。检测依赖几何和阈值，没有力传感器接触真值。

## 实测与复现（2026-12-03）

使用原生后端、22DOF 0908、防反屈模型与对应的局部分界配置。受控动作在两个骨架上分别生成，每条 228 帧、30 Hz。依次做双脚固定并动手臂、左脚绕脚尖转动约 46°、右脚滚足约 28°、双脚依次上下一级 14 cm 的人体尺度台阶、回到平地静止。两套生成输入都能用以下命令复现。SOMA 参考 BVH 仅提供骨架及其第一帧姿态。

```bash
python scripts/local_regions/generate_flat_support_fixtures.py \
  --smplx-model "$SMPLX_MODELS/SMPLX_NEUTRAL.npz" \
  --soma-reference "$BONES_ROOT/motions_uniform/bvh/reach_jump_R_002__A274_M.bvh" \
  --output output/support_fixtures
python -m unittest discover -s tests -p test_flat_support.py
```

将两份配置的 `motion.data` 分别指向生成的 `generated.npz` 与 `motions_uniform/bvh/generated.bvh`，使用各自标定，设置 stride 为 1 并保留完整动作。SOMA 运行沿用原数据布局所需的 shapes 和 soma_assets。额外抽测的四条 BONES-SEED 动作使用 120 Hz 源、stride 4，两条真实 CR7 使用原 30 Hz。

以下高度是满权重帧（权重 > 0.99）中，两脚鞋底视觉网格近底面顶点到地面绝对距离的均值。水平速度是连续满权重帧之间的脚底几何中心水平速度 P95。两项都在机器人尺度统计。

| 样本 | 足底高度误差，基线 → 修正 (mm) | 水平速度 P95，基线 → 修正 (mm/s) |
|---|---:|---:|
| SMPL-X 合成序列 | 6.49 → 0.11 | 2.66 → 0.0009 |
| SOMA 合成序列 | 6.09 → 0.10 | 1.53 → 0.0020 |
| SMPL-X 固定双脚手势对照，150 帧 | 6.23 → 0.45 | 7.51 → 0.015 |
| BONES-SEED 舞蹈转向 A321，首尾触发 | 6.09 → 0.15 | 8.18 → 0.048 |
| BONES-SEED hiphop upstairs/downstairs A317，首尾触发 | 6.61 → 0.29 | 4.90 → 0.036 |

两种合成输入的第 37–195 帧（从零计数）包含主动转脚、滚足和上下台阶，全部 29 维 qpos 保持同次基线。真实上下楼 `stairs_climbing_down_loop_R_002__A300`、`stairs_climbing_up_start_R_001__A300_M` 以及 CR7 level1、level2 全程未触发。这解释了适用边界：CR7 观察到的足部问题还需要检测单脚支撑或倾斜接触，当前功能不能据此宣称已修复它们。

9 条轨迹均通过完整性与零权重帧一致性检查。按仓库审计器对全部帧评估，未新增告警，最大地面穿透、自碰撞和关节步长相对基线的增量分别小于 0.001 mm、0.001 mm、0.001°。真实样本里的既有自碰撞或关节突变仍可保留。独立进程复跑，SMPL-X 合成输入基线 qpos 完全一致；SOMA 合成输入两次都关闭功能时，最大关节差约 0.124°，和开关各跑一次时的约 0.123° 相近。因此应以一次命令输出的两个 NPZ 做逐帧差分。

[逐动作指标、触发帧区间及输入、配置、标定和输出哈希](dataset_quality/piplus_flat_support_20261203.json)

这次验证覆盖 30 Hz 原生求解与运动学回放。后处理没有重新求解全身自碰撞、物体交互或动力学约束。用于训练前，请对选定的最终 NPZ 在目标频率和场景下执行[数据集质检](dataset_quality/STANDARD.md)，复核切换帧和碰撞，再决定是否替换对应基线。
