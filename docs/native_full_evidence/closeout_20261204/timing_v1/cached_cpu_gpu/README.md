# 缓存源特征 CPU/GPU 三轮评测

同 8 条完整轨迹、38,793 帧和 G1。CPU thread8 对 GPU thread8 / batch8 / 1 stream；三轮轮换顺序，每轮每工况启动 driver 并预热，warmup 排除。六次正式执行全部 exact，运行工件和资产哈希不变。

| 后端 | pure 中位数（秒） | cached export wall 中位数（秒） |
|---|---:|---:|
| CPU thread8 | 29.132049193 | 31.445880255 |
| GPU batch8 / stream1 | 42.137886824 | 44.471670613 |

本工况 GPU 更慢。同轮 CPU/GPU 配对比中位数为 pure 0.6957903212×、wall 0.7109825506×。不能与 independent CPU 的 raw 完整导出表混算。

pure 边界为 driver solve batch 至最终 filter 完成；wall 为读取已准备 source snapshots 至结果发布。均不包含 raw source feature 构建；初始化和预热另记。输出对比位于计时之后，不含渲染。

| GPU 正式轮次 | requests | batches | slots | 最大单批 requests |
|---|---:|---:|---:|---:|
| 1 | 77810 | 46087 | 32368960 | 8 |
| 2 | 77810 | 46673 | 32368960 | 8 |
| 3 | 77810 | 46550 | 32368960 | 8 |

三轮均只有一个 stream，per_stream_requests/batches 等于对应总数。最大批量达到 8 不等于每批均为 8；计数本身不证明具体变慢原因。

仅归档 JSON、日志和文本，未下载 NPZ/缓存，未启动远端测试。原始配对样本、硬件配置、初始化记录及哈希见 report.json。
