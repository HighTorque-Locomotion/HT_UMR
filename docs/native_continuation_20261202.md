# 完整原生工作流：本轮改动与验证

本轮在 `codex/native-exact-migration` 上继续补齐已有 C++/Rust 工作流，不是新增 Python 运行时封装。旧 Python 入口保留为离线对照工具。原生执行入口是 `umr-native`；其工作进程也是同一个 ELF 程序。

## 本轮实现

- **旧加速路径原生化**：新增 `retarget-accelerated --root ROOT --backend native|cpp|cpp_core -- ...`。默认 wrapper backend 与旧入口一样为 `cpp`；常规 `retarget` 保持原始未加速算法的数值顺序。旧 C++ geometry/Jacobian 和锁定版本 Rust core 直接链接，不再通过 Python 调度。维数/锥型不满足旧 core 条件时仍在原生通用求解器中完成，不回退 Python。
- **保持真实旧过程**：保留 lazy Jacobian 与 ensure 批量预填充的不同浮点运算顺序，以及旧目标范数的归约顺序；重复 backend 参数逐次立即校验，保留原版错误顺序。
- **BONES-SEED 批量流程**：完整预加载形状模板，先完成对应关系准备，再发现动作；保留 uniform/proportional/legacy 发现规则、actor 校验、串行首失败即停。模型设备覆盖只传给子进程。
- **读取/保存语义**：补齐大整数 pickle、NumPy 标量/数组到字符串转换、二维/嵌套对象 metadata、float16、不同字节序以及指数对齐。动作 metadata 与 cache names 使用各自原转换规则。
- **公共入口**：补齐 help、AdaPT 可选 dataset/slots 默认路径和 build 参数顺序。帮助选项和退出语义已验证；不声称排版文字逐字相同。
- **计时可信度**：新增 clean 模式，关闭阶段 profile、AST 计时插桩与 `/proc` 采样；每轮计时前移除本轮输出，运行后验证确实生成且精确匹配，避免读取旧结果。

## 数值与流程验收

| 输入 | 长度 | 对照结果 |
|---|---:|---|
| G1 完整轨迹 | 3945 帧 | native / cpp / cpp_core 各自对相应历史实现，12 字段 exact |
| PiPlus soccer 完整轨迹 | 5771 帧 | 同上；capture 的 13 数组、两份审计 JSON 与既有 golden 一致 |
| 普通批量 | 1/2/4 worker，混合 12/7/9/5 帧 | 所有输出 12 字段 exact、复用不改文件、缓存清理通过 |
| BONES-SEED | 10 模板、6 预加载场景、真实 build | CPU MHR 设备覆盖；CUDA 训练产物精确；首失败不启动下一模板 |
| Prepare-only | NPZ/NPY 两格式 | 各 21 个缓存字段 exact，无 retarget 输出 |
| metadata / 字符串 | 52 / 173 例 | exact；包含全部 float16 位模式与混合指数宽度 |
| CLI / cache / AdaPT | help32、legacy22、cache11、AdaPT6 | 各自约定的退出/选项/产物检查通过 |

`exact` 指字段名、dtype、shape、数值字节与语义 metadata 一致，不要求 ZIP 时间戳或等价 pickle 编码相同。

**历史 backend 彼此不相同。** G1 原 cpp/cpp_core 相对原 native 有 3 个 qpos 元素不同，最大约 `4.66e-10`；PiPlus 有 8661 个不同，最大约 `2.39e-4`。本轮兼容入口保留各自历史结果，不能把它们混为“都等于未加速原版”。默认 native 路径对应未加速原版。

证据：[完整轨迹与跨 backend 差异](native_full_evidence/2026-12-02-legacy-backends/)、[批量](native_full_evidence/20261202_boneseed_batch_regression/)、[metadata/CLI](native_full_evidence/metadata_cli_continuation/)、[指数与新发布检查](native_full_evidence/20261202_metadata_publication_fix/)。

## 无 Python 部署

最新 bundle8 在隔离文件系统中运行；Python、venv、原 Python scripts 不可访问，仅提供 native bundle、资产及宿主驱动。完整缓存 G1 的 12 字段一致；原始输入开始的冷流程完成 dataset 构建、CUDA 训练、slots 和重映射，6 项产物一致。12 项 CTest 通过。旧 Rust core 的动态库也包含在 native 依赖闭包内。

[部署证据与二进制/trace SHA256](native_full_evidence/deployment_continuation/)记录各版本，不能将先前 bundle6/7 的结果偷偷标成 bundle8。静态审查未发现默认运行路径调用 Python；任意用户自定义可执行文件/库覆盖不属于此保证。

## 性能与尚未关闭的验收边界

此前完整暖批量 consumer 矩阵，各工况五组交替对照，约 4.5 倍加速，详见[带观测的旧版本报告](native_full_evidence/batch_warm_full_5pairs/)。该计时启用了 profile 与采样，且使用本轮兼容性修复之前的二进制。`f53b92b` 的 clean 单任务单 worker 已完成五组，中位数 82.990→18.528 秒，4.479 倍；四任务单 worker 已完成的组单独保留。按用户要求加快交付，停止了其余重复长测，没有声称 clean 完整矩阵或原始输入全流程计时已完成。详见 [clean 结果与范围](native_full_evidence/batch_clean_partial/)。后续三项流程补漏不在该计时二进制中。

默认 SOMA GPU 的原始 `index_add`/CSR 操作自身存在跨次变化；NVIDIA EGL 像素也存在原版自变化。这些不能凭 CPU exact 或 GLFW/Viser 成功判为全部严格相等，也没有擅自切换确定性模式、容差或目标函数。配置/错误输入的无限组合不由现有有限测试完全证明；feature contract 分开记录实现、参数解析、执行案例和待验证项。

## 收尾流程补漏（计时之后）

- standalone dataset 的合法无后缀/大写后缀/空格路径，按原 NumPy 行为补 `.npz`；4 个真实差分案例全部产物精确。
- HSI/HiPHI 非 shared 模式先准备不兼容 slots，再判断复用结果；8 个真实流程案例通过，成功分支 build/train 各一次的局部计数对照通过。
- batch 普通/persistent worker 消费 compact/tail 设置，失败诊断在临时目录删除前输出；40 个本地原版差分与4个真实失败集成案例通过。

[dataset](native_full_evidence/dataset_cli/output_paths.json)、[HSI](native_full_evidence/20261202_hsi_reuse_preparation/scope.json)、[batch](native_full_evidence/2026-12-02-batch-failure-logging/report.json)。这三项修复完成后目标机重新构建并验收；bundle8 是前一版的隔离部署证据，不将其 hash 冒充最后修复后的二进制。
