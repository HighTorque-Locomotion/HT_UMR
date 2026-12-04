# Raw 全流程 CPU/GPU 三轮正式评测

相同 8 条完整轨迹、38,793 帧、同 G1。CPU thread8 与 GPU8 各先完整 warmup，再轮换顺序执行三轮正式测试；warmup 排除。

| 工况 | 三轮耗时中位数（秒） | 对 CPU 同轮配对比中位数 |
|---|---:|---:|
| CPU thread8 | 115.983687966 | 1× |
| GPU8 | 117.430702881 | 0.9830711604× |

此工况 GPU 未获得加速。三轮 CPU/GPU 配对比分别为 0.9669141217、1.0064158180、0.9830711604；不能把单轮略快解释为稳定提升。速度比按同轮相除后取中位数，并非两组耗时中位数直接相除。

这是 staged 生产架构的 raw 完整导出：包含源特征构建、重映射、保存和进程生命周期，不是 cached driver 的纯求解表；CPU/GPU 均保留 4 个 source workers，原 source batch/max=120。与 independent pipeline 表的进程/线程组织不同，应分别展示。

六次正式执行及两个完整 warmup 均退出 0：8 条轨迹各 12 个输出字段 exact，输出集合、source worker/executor、实际 source batch 审计全部通过。输入、二进制和动态依赖前后哈希不变（unchanged=true）。不含渲染；离线比较不计入导出耗时，资源采样也未混入该正式评测。

上级 `orchestration.json` 已归档：four_backends、independent_cpu、cached_cpu_gpu、raw_cpu_gpu 四阶段全部 passed/exit0，complete=true；总工件哈希前后一致。

本目录只拉取 JSON/run.log，未下载 NPZ/缓存，未新启动远端数值负载。原始样本、工况参数和详细核验见 report.json。
