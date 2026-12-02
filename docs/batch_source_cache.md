# 批量导出优化：按块读取人体特征缓存

本轮针对 `humanoid_retarget_pipeline_batch.py` 的 GPU 人体预处理 → CPU 重映射传递路径。既有实现已经共享对应关系，并保留 GPU 预处理进程；但每条 CPU 任务会把未压缩 NPZ 的所有数组一次性读入内存，然后再按块求解。

新增可选 NPY 目录缓存，以只读内存映射打开数组。现有分块索引只复制当前需要的帧；数据类型、数值、关节求解、前后向轨迹选择、滤波和最终导出 NPZ 格式保持不变。原 NPZ 是未压缩格式，本次不把收益描述成“去掉压缩”。

## 使用

在现有 batch config 的 `retarget` 下启用：

```json
{
  "retarget": {
    "decoupled_source_preprocess": true,
    "source_feature_cache_format": "npy",
    "stream_chunk_frames": 300
  }
}
```

或通过 CLI 覆盖缓存格式（仍需配置 decoupled preprocessing）：

```bash
python scripts/humanoid_retarget_pipeline_batch.py \
  --config ROBOT_CONFIG --batch-config BATCH_CONFIG \
  --retarget-gpus 0 --source-feature-cache-format npy
```

默认仍为 `npz`，未满足 decoupled 模式要求时显式报错，不静默忽略选项。普通 batch 入口仍不注入 PiPlus 的局部分界 hooks；这个改动不构成 PiPlus 流程集成或其数值问题修复。

## 实现与生命周期

- `source_feature_storage.py`：旧 NPZ 读写，以及 NPY 数组/manifest 目录的原子发布、只读 mmap 和清理。
- 写入先在相邻临时路径完成，全部成功后发布；失败时清理临时文件，不留下看似成功的缓存。
- NPY 目标目录拒绝覆盖。批量调度使用运行 UUID 加任务序号创建唯一缓存路径，避免相互覆盖。
- 消费子进程退出成功后清理缓存；失败缓存保留在配置的持久缓存根目录中供诊断。若使用默认临时缓存根目录，整个批次退出时仍按原行为清理。
- 保留原模板、输入路径、帧号、比例和slot一致性检查，拒绝object/pickle缓存。
- 写缓存时同dtype数组不再额外复制一次；输出同名冲突在调度前明确报错，避免不同输入并发写入同一结果。
- 消费子进程标准输出读取完成后显式关闭管道。

## 本地 I/O 测试：不是完整重映射性能

macOS ARM64；合成1200帧×4096点的位置、法向、旋转float32数组，总有效载荷约281MiB，按300帧分块。两种格式各运行3次、交替顺序，每次在新进程中测量，文件系统缓存未清空。计入所有块的哈希计算，以确认确实读取数据；哈希完全相同。

| 指标，中位数 | NPZ | NPY mmap |
|---|---:|---:|
| 打开/加载缓存 | 45.95 ms | 5.51 ms |
| 打开＋读取全部块＋哈希 | 176.78 ms | 152.52 ms |
| 打开后的进程峰值RSS | 320.53 MiB | 37.50 MiB |
| 全部块读完后的进程峰值RSS | 447.28 MiB | 445.56 MiB |

明确限制：mmap避免立即分配整段数据，但映射页被访问后也会驻留；**不能声称整个作业峰值内存下降八倍**。以上不是冷盘测试、GPU测试或批量吞吐加速比。4060服务器SSH当前超时，未在该机器完成新批量负载测试。

```bash
python scripts/benchmark_source_feature_storage.py --out output/cache_io_new
```

输出目录必须不存在。[原始测量](batch_source_cache_measurements.json)。

## 正确性检查

专项测试覆盖逐元素/dtype一致、只读映射、分块顺序、空数组、旧NPZ兼容、对象数组拒绝、写入失败清理、目录覆盖拒绝、manifest路径检查、真实重映射缓存消费者、输出名冲突，以及成功/失败子进程的缓存清理行为。

本地测试套件共36项，23项通过、13项因未构建可选C++/Rust后端而跳过；没有失败。此次不修改这些原生内核。

实际G1、LAFAN1 dance1_subject2的12帧跨块双向求解回归：修改前实现、新NPZ、新NPY三个导出的全部数组逐元素一致，只有输出派生的robot_xml路径不同。完整3945帧亦完成同样三组验证，300帧分块、前后向共7890次逐帧求解；最终姿态和其余导出数组逐元素一致，最大qpos差为0（仍排除独立输出派生的XML路径）。[完整轨迹核对记录](batch_source_cache_full_validation.json)。这些是缓存消费者的实际完整导出验证；单GPU多进程批量吞吐仍待4060恢复连接后测试。
