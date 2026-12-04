# 完整工作流资源诊断

同 8 条完整轨迹、38,793 帧、同 G1，source batch/max=120。三工况独立顺序执行，每工况一次完整 rounds=0 工作负载，全部输出一致性验收通过。这是单次资源诊断，不是正式速度样本。

| 工况 | 采样峰值 PSS（字节） | 采样峰值 RSS（字节） | 采样峰值显存（MiB） | 样本数 |
|---|---:|---:|---:|---:|
| independent_process8 | 27483084800 | 29741174784 | 3508 | 154 |
| independent_thread8 | 18111016960 | 18127523840 | 2088 | 260 |
| raw_gpu8 | 14633713664 | 14722121728 | 1270 | 245 |

PSS 按比例分摊共享物理页，比直接汇总 RSS 更适合比较多进程内存；RSS 可能重复计入共享页。表中使用完整进程采样的 PSS 峰值。每 0.5 秒采样，短暂峰值可能遗漏，是观测峰值而非绝对峰值。

统计包含 offline benchmark helper 和 native 子孙进程，不包含采样器自身，不能描述为纯 native 算子内存。显存按被跟踪进程的 nvidia-smi 记录汇总。CPU 工况保留 CUDA 源模型，也会占用显存。

三工况均完整源处理及导出。process8/thread8 为 8 条独立完整 pipeline；raw_gpu8 为 staged 架构、4 个 source 线程、8 个 solver 线程和单 GPU coordinator。源阶段并发数、对象生命周期和共享方式不同，不能将 GPU 工况较低内存全部归因于 GPU 算子。

CPU affinity 为 0,2,4,6,8,10,12,14，内部 BLAS/OpenMP 线程为 1，OPENBLAS_CORETYPE=Haswell。资源采样与正式 timing_v1 分开。

summary.json 是汇总，workload.json 核对轨迹；各工况 resources.json 保留采样，benchmark/report.json 保留输出及哈希校验。本地只归档 JSON、日志和文本，无 NPZ/缓存。归档没有重新运行测试。
