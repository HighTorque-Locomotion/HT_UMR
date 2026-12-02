# 四版本统一口径评测结果

完整 LAFAN1 dance1_subject2，3945 帧，同一 G1、同一 Ubuntu/i9-12900K/RTX 4060。单 worker、单计算线程，双向逐帧 warm start + 原 LQR；每个版本完整预热一次，再交错测量五轮。

| 实现 | 初始化含完整预热（秒，单次） | 纯重映射中位数（秒） | 五次范围（秒） | 平均每输出帧（ms） | 相对 Python |
|---|---:|---:|---:|---:|---:|
| 原始 Python | 107.869 | 78.935 | 78.699–80.054 | 20.009 | 1.00× |
| Python + cpp | 47.440 | 25.695 | 25.614–25.992 | 6.513 | 3.07× |
| Python + cpp_core | 47.181 | 25.476 | 25.247–25.706 | 6.458 | 3.10× |
| 全 C++/Rust | 33.606 | 17.308 | 16.570–17.445 | 4.387 | 4.56× |

全原生相对旧 cpp_core 为 **1.47 倍速度，耗时减少 32.1%**。cpp_core 相对 cpp 的中位耗时仅减少 0.85%，两组范围有重叠，不把它表述为显著提升。

纯重映射包含正反向求解、方向选择及滤波，不包含数据读取、源特征预处理、保存和渲染。平均每帧以 3945 个输出帧为分母，不以双向帧调用数为分母。初始化包含首次加载、源预处理和一次完整预热（运行时 JIT 如有发生也在其中），不含保存和离线编译；未清除 OS/磁盘缓存，因此不是系统冷启动统计。

一致性：全部 20 次测量均完整成功，各版本重复结果逐字节稳定。全原生每次的 12 个字段均与 Python 精确一致。旧 cpp 与 cpp_core 相互 12 字段一致，但相对原版都有 3 个 float32 qpos 元素不同，最大绝对差 4.656612873077393e-10，其他字段一致；未采用数值容差掩盖差异。

这次是双向工作量，不能直接与历史单向的 Python 39.52 秒、cpp_core 12.43 秒拼成一个比较表，也不能与缓存批量导出的请求总耗时混用。结论限定于此轨迹、G1 和配置，未推广到其他机器人或多 worker。

[逐次原始记录](native_full_evidence/unified_backends/report.json) · [统计与验收](native_full_evidence/unified_backends/summary.json) · [输入及版本哈希](native_full_evidence/unified_backends/provenance.json) · [运行后校验](native_full_evidence/unified_backends/postrun.json)

## Detailed protocol and reproduction

## Protocol

This benchmark compares the frozen original Python implementation, the historical Python+C++ `cpp` backend, Python+C++/Rust `cpp_core`, and the current fully native C++/Rust implementation. It does not mix these measurements with previous cached batch wall timings or the earlier sequential-only benchmark.

- Host: the same Ubuntu i9-12900K / RTX 4060 machine.
- Input: complete LAFAN1 `dance1_subject2`, 3945 output frames, G1 nq=36/nv=35.
- Same config, correspondence slots, source motion and robot XML. Current configuration uses **bidirectional** sequential passes, original selection and LQR filtering; it is not the earlier forward-only experiment.
- One worker; OMP/OpenBLAS/MKL/NumExpr/BLIS/vecLib thread limits all 1.
- Source features prepared fully before each pure timing interval, no external feature cache, no streamed source generation inside the interval.
- Each persistent runtime performs one complete warmup, followed by five rounds in rotating backend order. Only one request runs at a time.
- Pure time starts before the forward trajectory solve and ends after backward solve/selection and LQR, before output payload construction. Source reading/preparation, result saving, rendering and offline compilation are excluded. Original diagnostics within that block are retained.
- Initialization is externally observed process launch to readiness plus first request through completion of the full warmup; it includes preprocessing and runtime initialization and excludes the first output save. IPC adds a small overhead. It is a single observation, not a repeated cold-start statistic. OS/disk caches are not flushed.
- Every request rebuilds the original initial state. Detailed frame/QP profiling and resource sampling are disabled.
- Output comparison occurs after timing. Uninstrumented Python provides an independent golden output. The instrumented Python must match all numerical fields of that golden exactly; its different output basename produces a different `robot_xml` path, for which the two generated XML file hashes must match. The four implementations use the same output basename: full native must match all 12 fields of instrumented Python exactly. Old kernels are separately checked for repeatability and their differences from original are reported without tolerance-based acceptance.

## Reproduction

Build the offline `umr-test-unified-retarget` target. Its generated translation unit inserts two clock reads into a copy of the production source; it does not alter production `retarget.cpp` or its algorithm. Use `scripts/benchmarks/native_workflow/measure_unified_backends.py` with the frozen root, explicit built historical acceleration package, matching config and slots. Actual absolute arguments and file hashes are archived with the report.

The first preflight attempt used the original full entrypoint with a batch-only cache argument; its parser rejection prompted using full source preparation for every implementation. Further preflight checks identified the output-dependent XML metadata path and that the frozen source copy lacks built legacy libraries; the final invocation explicitly selects the already validated historical library package and checks the known path difference by XML content hash. These preflight attempts are excluded from measurements.
