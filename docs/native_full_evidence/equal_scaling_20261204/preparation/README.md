# 等负载输入与原 Python 基准准备

READY：8 份 dance1_subject2 / clip_a 完整 3945 帧副本，共 31560 帧。motion 和 BVH 均由 copy2 生成独立物理文件，内容哈希分别与冻结原件相同。转换 BVH 不属于后续计时。

8 个 golden 均实际运行冻结原版公共 retarget Python 命令生成，准备阶段最多双并发；未运行 native 生成 golden，未编译或执行正式 native 计时。全部 9 个非路径/序列标识字段与冻结原 golden 精确一致；每份保留原版真实 source_data、source_sequence_key、robot_xml，8 份生成 XML 内容哈希相同。每份输出有完整 12 字段、3945 帧。

每份配置仅改变 motion.data、motion.seq_key、retarget.out；共享 robot_config 与旧 work8 相同，batch_base 仅改变 batch.motion_folder。模型、slots、原 source batch120/CUDA 和数值参数不变。旧输入与配置哈希前后不变。

source_manifest.replica_protocol 含 original_motion、original_bvh、base_config、base_batch、preparation_script、reference_execution 六个 path/sha256 对象。golden_commands.json 记录 8 条真实命令、退出码、输出哈希、字段比较和路径元数据。最终协议校验完成；无 source_feature_cache/source_snapshot 缓存路线标记。

运行中收到补充 schema 要求后更新了准备脚本；本次 8 个数值任务由起始版本执行，结束后显式调用最终脚本 finalize 补齐 BVH 副本、严格配置断言与 provenance。未重新生成或修改数值输出。现版本从头运行会自动执行相同 finalize；preparation_script 哈希标识最终可复现版本。

远端 work：/home/sunteng/HPXLoco_ht/native_full_20261201/equal_scaling_20261204。
本地只归档 JSON/说明，不复制大型 motion/BVH/golden。准备耗时不是正式速度评测。
