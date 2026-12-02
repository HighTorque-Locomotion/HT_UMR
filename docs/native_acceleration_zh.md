# 可选 C++ 加速

> PiPlus 22DOF 在本机使用固定资产和映射验证。各动作的最终偏差、端到端速度，以及与另一套标定的差别见[合并评估](dataset_quality/CPP_REVIEW_20261201.md)。

基于 `feat/piplus-local-region-umr` 的 `042e59490e91f4690912951c7757a991c27d7472` 迁入此前完整 G1 轨迹验证通过的工程优化。原有重定向脚本、目标函数、约束、精度设置、顺序 warm start 和轨迹滤波保持原样。局部分界入口默认仍为 `native`。

## 后端

| 后端 | 实现 |
|---|---|
| `native` | 原 Python / MuJoCo / Clarabel 路径 |
| `cpp` | C++ 批量 MuJoCo 雅可比、几何缓存、表面残差、地面约束、float32 源自接触距离；无 slack QP 直接 CSC 装配；原 Clarabel wheel 求解 |
| `cpp_core` | `cpp` 加同版本 Clarabel 0.11.1 Rust C ABI，减少 Python 对象转换；每个 QP 仍创建新求解器 |

这不是 GPU 加速，也不把逐帧问题改成整段轨迹联合优化。未纳入 Warp、求解器复用、修改求解器停止准则、编译器快速数学优化，以及引入额外误差的 hybrid 实验。

有 slack 时使用原始矩阵装配。`cpp_core` 的求解器选择独立于装配：总变量数（包含 slack）不超过 35、默认设置且仅非负锥/SOC 时使用 Rust ABI；其他情况使用原 wheel。因此 PiPlus 的 28 个速度变量加少量 slack 也可能走 Rust，测试包含 28+3 变量软约束的逐元素相等检查。

## 构建与使用

先按仓库原文档安装运行依赖。在实际运行重定向的同一个 Python 环境中执行：

```bash
python scripts/umr_acceleration/build_cpp.py
```

需要 C++17 编译器。构建直接使用当前 Python 的 MuJoCo 头文件和动态库。`build.json` 和平台二进制只保存在本机；升级 MuJoCo 或移动环境后请重新构建。

可选 Rust 后端需要 Cargo/rustc 在 PATH 中：

```bash
python -m pip install -r scripts/umr_acceleration/requirements-core.txt
python scripts/umr_acceleration/build_core.py
```

Cargo.lock 固定依赖；Rust 后端要求 Python Clarabel 同为 0.11.1，不改上游求解算法。先完成 C++ 构建再使用 `cpp_core`。

常规表面重定向把原脚本参数放在 `--` 之后：

```bash
python scripts/retarget_accelerated.py --backend cpp -- --config CONFIG --slots SLOTS [原脚本其余参数]
```

局部分界流程只需在已有命令上加 `--backend cpp` 或 `--backend cpp_core`：

```bash
python scripts/local_regions/retarget.py --backend cpp \
  --config CONFIG --prepared PREPARED --audit-dir AUDIT_DIR --soma-assets SOMA_ASSETS
```

占位路径需替换为现有流程使用的文件/目录；预处理、校准和资源要求与原分支一致。此入口的默认后端是 `native`；新 `retarget_accelerated.py` 的默认后端是 `cpp`。

加速安装仅替换单帧求解函数及辅助内核，不替换 `main` 或局部分界绑定函数。三个上游脚本的 SHA 校验失败时会明确报错，应先重新验证再更新 pins。模板可在开始求解前校准；开始建立几何缓存后不得再原地修改模板。后端安装作用于进程，比较不同后端请使用独立进程。

## 验证与计时

```bash
python -m unittest discover -s tests -v
python scripts/benchmark_acceleration.py --backend cpp_core \
  --out output/bench_core --repeats 3 -- --config CONFIG --slots SLOTS [原脚本其余参数]
```

输出目录必须不存在。完整预热后，每次从相同初始姿态、接触缓存开始；预热归初始化，计时包含原重定向和轨迹滤波，不含渲染与文件保存。源数据、模型和映射准备属于初始化。构建是离线动作，时间记录在构建 manifest 中，不混入纯重映射。

`--audit` 额外逐次检查 CSC 数据/索引、q、b、锥结构和源距离，并保存滤波前 float64 姿态及 QP 步长；有审计开销的结果不可作为纯速度结果。普通输出 `qpos` 沿用原实现 float32 格式；`frame_indices` 保存实际源帧号，包含 start/stride。

当前数值验证平台为 Ubuntu x86_64、MuJoCo 3.3.7、Clarabel 0.11.1。构建脚本包含 macOS 路径，但尚未在 macOS 上完成同等数值验证。未构建可选后端时，其相关测试会跳过；完整验证必须先构建。

G1 及 PiPlus 单元测试的既有记录见[集成验证](native_acceleration_validation.md)。使用 2368 个受限点的 PiPlus 长舞蹈原始审计保存在[历史报告](piplus_acceleration_validation.md)。
