# 批量导出流水线：实现、口径与边界

本轮基于 `92a1432`，在 `codex/piplus-cpp-acceleration` 上优化批次调度和数据搬运。**不改目标函数、约束、求解精度、逐帧 warm start、双向 DP、LQR，也不增加新的 C++/CUDA 数值内核。** 测试使用 native 后端，避免把已有 C++/PiPlus 数值差异混入本轮对照。

## 实现

| 方向 | 代码与行为 | 默认/边界 |
|---|---|---|
| 批量读取 | `source_feature_storage.chunk_view` 对连续正向/反向块返回切片视图，非连续索引保留原高级索引 | 帧序不变；下游需要连续内存时仍可能复制 |
| 内存到存储 | `ChunkStore` 按整段形状预分配 NPY mmap，逐块写入，移除特征列表及最终 concatenate | 仅可选 NPY 模式；先求全段地面偏移，再应用原 dtype/公式，全部完成才原子发布；不是边预处理边求解 |
| 多任务调度 | `batch_dispatch` 对预处理、就绪队列、CPU 消费共同限制在途任务；预处理完成后非阻塞入队 | CPU 消费完成才归还额度；CPU 内逐帧仍顺序；不是跨帧优化 |
| 进程复用 | `batch_cpu_worker` 在同一解释器串行调用独立的 retarget main | `persistent_workers=false` 默认；开启要求 GPU 预处理/CPU 求解解耦；每任务重新构造求解状态，不新增模型/slots 共享缓存 |
| 批量保存 | 最终压缩 NPZ 同目录临时写入后原子替换；可选 stored NPZ；批次摘要原子替换；增量 JSONL 完成记录 | 默认仍压缩 NPZ；字段不变；保留原 NumPy `.npz` 后缀规则与已有文件权限；不是 fsync 持久性保证 |
| 故障处理 | 任务唯一缓存名含 run UUID/index；失败回收最终缓存及任务 staging；损坏 feeder 隔离；控制线程异常也关闭消费者 | 数学不可行不自动重试；CPU 进程崩溃后下一条任务重建进程；feeder 不自动重建，若全部损坏则剩余任务显式失败 |
| 可观测性 | `UMR_BATCH_PROFILE=1`，每任务 JSON 阶段计时、排队/CPU 子任务 wall time、缓存字节、source/consumer profile | 计时默认关闭；嵌套阶段不能相加当作批次耗时；GPU 前向与 D2H 合并计时 |

`cache_budget_bytes` / `cache_reservation_bytes` 是**缓存额度准入**：同时在途任务数还受 `floor(budget / reservation)` 限制；每份缓存生成完成后验证实际文件大小不超过预留。它不是硬 RAM 上限，也不是生成过程中的磁盘配额，不能阻止预处理临时超出 reservation。选择 reservation 时应给最长动作留余量；本次完整动作缓存约 647 MiB，实验使用每任务 1 GiB、总 4 GiB。

## 使用

合入已有 batch JSON（不要覆盖机器人/动作/求解器配置）：

```json
{
  "batch": {
    "workers": 4,
    "retarget_cpu_threads": 1,
    "persistent_workers": true,
    "max_inflight_tasks": 5,
    "cache_budget_bytes": 4294967296,
    "cache_reservation_bytes": 1073741824
  },
  "retarget": {
    "decoupled_source_preprocess": true,
    "source_feature_workers_per_gpu": 1,
    "source_feature_cache_format": "npy",
    "stream_chunk_frames": 300,
    "output_compression": "compressed"
  }
}
```

使用现有入口并指定 `--retarget-gpus 0`。关闭复用：`persistent_workers=false`；恢复旧缓存生产：`source_feature_cache_format=npz`。无压缩导出：`output_compression=stored`，改变文件大小，不改变数组。

默认 NPZ 路径仍可用。`max_inflight_tasks` 默认 CPU worker 数加 feeder 数；字节额度默认关闭。配置 4 个 worker，但只有 3 条动作时，实际最多启动 3 个 CPU worker。

完成事件文件为每次运行独立的 `batch_events.<uuid>.jsonl`，不是已实现的新断点续跑协议。既有 `skip_existing` 检查保持不变，尚未新增输入/模型内容 hash 身份验证。一次中断会等待当前计算和线程退出；强制杀掉整个父进程仍可能留下临时文件。

## 4060 对照实验

Ubuntu RTX 4060 8 GiB、i9-12900K、31 GiB RAM、本地 WD Blue SN5000 NVMe。连接现为 `192.168.150.63`。实验目录 `/home/sunteng/HPXLoco_ht/batch_pipeline_20261201/`，与生产输出隔离。

固定输入是完整 LAFAN `dance1_subject2` 转换后的 SMPL-X 3945 帧、G1，同一映射/机器人配置。吞吐测试复制为三个独立任务：**三份同一动作，不是三个不同动作**。共 11835 个源帧，每条双向各求解一次；1 个 GPU feeder、每 CPU worker 1 线程、source chunk 300、SMPL-X batch 120。复用已有 correspondence；包含输入加载、预处理、求解、滤波、保存、子进程启动及批次关闭；不包含渲染，不是纯 QP 耗时。

不清空系统 page cache；实验串行运行。采样间隔 1 秒，批次 wall time 有约 1 秒采样结束误差；PSS 是进程树采样峰值，不是整个运行的精确峰值，也不包括全部内核 page cache。不能将 RSS 总和当独占物理内存。

### 首轮探索（最终重复结果见随附 JSON）

| 版本 | CPU worker 配置 | 批次秒 | 进程树采样峰值 PSS GiB |
|---|---:|---:|---:|
| 基线 NPZ | 2 | 189.04 | 5.31 |
| 基线 NPY | 2 | 188.38 | 5.01 |
| 分块 NPY + 切片 | 2 | 189.39 | 4.36 |
| 分块 NPY + 常驻 CPU | 2 | 188.56 | 4.33 |
| 基线 NPY | 4（实际3） | 156.35 | 4.99 |
| 分块 NPY + 常驻 CPU | 4（实际3） | 157.34 | 4.45 |

首轮没有证据支持“新代码使长轨迹批次更快”。4-worker 对 2-worker 的约 17% wall-time 下降，原版同样能取得，属于并发配置收益。分块版相对旧 NPY 的峰值 PSS 下降约 13%，相对默认 NPZ 下降约 18%；这些是首轮采样值，重复实验用于检查波动。

单条长动作的候选 profile：CPU main 约 80–81 秒，其中双向逐帧 solve 约 76–78 秒；机器人 binding 约 0.92 秒、LQR 约 0.32 秒、最终压缩写出约 0.015 秒、缓存打开约 0.0017 秒（mmap 打开不等于读取所有页）。source main 约 24–25 秒，source prepare 约 23–24 秒，其中人体前向及 D2H 约 1.9–2.0 秒、缓存 chunk 写入和发布合计约 0.36 秒。其余 source prepare 不能据此归因于磁盘或 GPU，需要进一步拆分人体表面/接触特征处理。

状态隔离测试是单个 CPU worker 顺序运行 A（开头120帧）→B（第200–336帧，137帧）→A（120帧），新进程参考 23.21 秒，常驻版 19.21 秒，输出一致。该短批次单轮约 17% wall-time 收益主要与减少重复启动吻合，但不是全面因果分解；不能外推为长轨迹加速，也没有验证不同机器人/所有配置之间的复用。

### 三轮重复结果

固定2个CPU worker，旧 NPY 批次耗时 188.38 / 188.43 / 189.42 秒，中位数 **188.43秒**；新版 188.56 / 188.59 / 188.59 秒，中位数 **188.59秒**。约0.08%的差别小于采样结束误差，不声称加速。峰值PSS的中位数 **5.012→4.335 GiB，降低13.5%**。各轮峰值分别为旧版5.012/5.016/5.003 GiB、新版4.335/4.384/4.331 GiB。

首个常驻轮次之后只修正了调度/中断/导出兼容性问题，数值与缓存算法不变；报告保留版本hash，**最后一轮六个相关脚本的SHA-256与最终提交内容一致**。12个成功批次（含短状态测试）、36份输出逐一比较全部12个字段，shape/dtype/值全部一致，qpos最大绝对差为0。开发中有一次初始化代码错误导致批次未启动，修复后重跑；该失败记录保留在JSON中，未混入速度统计。

本地及4060均运行54项测试：41通过、13项因可选原生扩展缺失而跳过。新模块和benchmark脚本的Ruff检查通过；未宣称整个历史仓库lint清零。

## 验证与未实现项

- 正反向连续切片、非连续索引和末尾不足块保持数组值/帧序。
- 合成确定性人体几何下，真实 producer 的 NPZ/分块 NPY 所有缓存字段逐元素一致，包含全段地面归一化和最后一块。
- 真实完整3945帧 G1输出及 A→B→A 对照；最终统计与精确比较结果写入 `batch_pipeline_4060_results.json`。
- 故障测试覆盖原子写盘异常保留旧文件、生产中断不发布、任务 staging 精确清理、跨运行缓存命名、损坏 executor 隔离、控制线程异常关闭消费者、清理/日志写入失败不丢任务额度。
- 本轮不更改已知 PiPlus 完整输入不可行、C++/native 漂移问题，也不将这些 G1结果作为 PiPlus 验证。
- 独立保存进程未实现：当前每条仅约 0.015 秒，增加队列/搬运缺少收益依据。共享内存、pinned memory/异步 CUDA 拷贝未实现：尚未隔离其潜在收益，不能用最终保存时间论证 D2H 无瓶颈。
- 未实现硬 resident-memory 配额、新的模型/slots 常驻缓存、输入 hash 断点续跑、完整冷盘/磁盘带宽/GPU峰值剖析；未做 1/2/4/8×线程×GPU 的全面扫描。

## 复现

`scripts/benchmarks/batch_pipeline_4060.py` 是本机实验驱动（额外依赖 psutil），支持 `UMR_BENCH_ROOT`、`UMR_BENCH_WORK`。工作目录内准备 `baseline/`（92a1432）和 `candidate/`（本次代码），保留本机 `UMR/smpl`、SMPL-X输入、G1资产和原映射/config路径。SMPL-X模型不随仓库分发。

例如：

```bash
python scripts/benchmarks/batch_pipeline_4060.py baseline_npy_1
python scripts/benchmarks/batch_pipeline_4060.py candidate_persistent_npy_1
python scripts/benchmarks/batch_pipeline_4060.py baseline_w4_npy_1
python scripts/benchmarks/batch_pipeline_4060.py candidate_w4_persistent_npy_1
```

每个 variant 名只能使用一次，避免覆盖已有证据。`runs/<variant>/` 保存配置、完整日志、源代码 hash（后续重复轮）、资源采样和输出。比较脚本 `scripts/benchmarks/compare_batch_pipeline.py` 检查字段、shape/dtype和逐元素一致性，并生成精简 JSON。
