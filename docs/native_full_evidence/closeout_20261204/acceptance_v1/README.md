# build4 三阶段正确性验收

本目录仅归档远端 acceptance_v1 的 JSON/文本；未下载 NPZ、模型或源缓存，未重新执行测试。报告中的 seconds 是运行诊断，不是正式性能样本，不用于加速比。正式 timing_v1 另行报告。

`orchestration.json` 显示 acceptance 模式三个阶段均退出 0，complete=true，工件 SHA256 前后不变。native CLI SHA256 为 `64a7ad35705f25ab52aa3962e424b930e247a78d24493a3d5746ce93a0ed5d45`。

## 失败恢复与持久 worker

`worker_recovery/report.json`：同一 worker PID 先接收非法参数任务，再连续两次执行相同的 4 帧有效任务。返回码、持久 PID、每次独立 profile、输出文件集合和四帧输出一致性检查全部通过；最终进程退出 0。有效任务 source requested/max=120，但实际仅 4 帧。此项是小输入协议恢复检查，不是完整轨迹验收。

## 多任务归属与独立完整 pipeline

`repeated_ownership/report.json`：process_2 和 thread_2 各运行一次全部 8 条完整轨迹，共 38,793 帧。静态分配为每 worker 4 个任务，顺序执行自己分到的完整 pipeline。两种工况的归属清单、独立执行身份、输出集合与全部 8 条轨迹的 12 个结果字段均一致；source batch 审计通过，CUDA source requested/max=120、base=32，无 OOM 降级。accepted=true、unchanged=true。

使用 rounds=0，只有完整工况正确性 warmup；没有正式耗时重复轮次。

## 32 条完整轨迹 CPU/GPU 求解回归

`gpu_full32/report.json`：32 条完整轨迹，总计 193,271 帧；CPU thread8 与 GPU thread8 / batch8 / 1 stream 各一次完整 warmup。两者所有 32 条轨迹的 12 个输出字段和输出集合均与既定 oracle 一致，所有任务退出 0，工件/资产哈希不变。

GPU 实际执行核验通过：387,438 requests，231,767 batches，161,174,208 slots；最大单批 requests=8；唯一 stream 的 requests/batches 分别为 387,438 / 231,767。不能将最大批量 8 解释为每批均为 8。

此阶段使用已准备的完整 source snapshots：边界是缓存读取至结果发布，排除 source feature 构建；证明 32 轨迹求解/聚合及输出正确性，不能说成 32 轨迹 raw source 完整导出验收，也不与上一项计算速度比。

远端完整证据保留于 `/home/sunteng/HPXLoco_ht/native_full_20261201/closeout_20261204/acceptance_v1`。本轮归档期间未运行远端数值负载、构建或资源采样。
