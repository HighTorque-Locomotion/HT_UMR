# 原 Python 工作流与当前 native 的补充核查

> 本文保留 2026-12-03 的缺陷复现状态。四项实现问题现已修复，最新验收见[2026-12-04 收尾报告](native_delivery_closeout_20261204.md)。

核查对象：原 Python 冻结提交 `66441b7`，当前 native 分支 `codex/independent-pipeline-workers` 的 `7cdc118`。目标机当前生产二进制 SHA256：`44965794c32bf67c3c9eded83a55bcd27fae4e852a4fa7a066a39a946a73acb6`。本次不修改生产算法；补测试、记录实际缺陷。用户已明确暂缓 YAML 边界兼容。

## 已确认需要修复的功能缺失

### 1. 通用 SMPL/SMPL-X 动作集合输入未接入

原版支持一个 Pickle/Joblib 文件包含多条动作，并按名称或序号选择；也支持外层 zlib 压缩。native 通用入口把这些文件送入 NPZ 读取器，既不能打开，也没有读取集合内部轨迹的分支。

实际复现三种格式（Joblib、外层 zlib Joblib、普通 Pickle），分别按名称/序号选择第二条动作，共六例。原版全部成功，native 全部失败；公开 `retarget` 命令也返回 `Invalid NPZ archive`。影响通用重映射、源模板/对应关系数据构建和主流水线中此类输入。Character/HSI 等独立文件读取入口不能被一概说成不支持 Pickle。

证据：[复现报告](native_full_evidence/compatibility_audit_20261203/joblib_collection/report.json)。原版实际导入文件 hash 已与冻结提交核对一致。

### 2. 最近点批量查询失败后的逐点回退缺失

原版查询附近三角面时，批量查询发生异常后改为逐点查询。native 直接抛出异常。受控测试分别注入批量查询错误、候选缓冲区内存分配失败，没有耗尽整机内存。

完整 PiPlus 区域准备中，原版每次测试触发 14 次批量失败，随后逐点查询 2368 次并成功；13 个数组及审计 JSON 与正常执行一致。native 首次异常即退出，未生成结果。正常路径的结果一致不能覆盖这个故障分支。

### 3. 最近点查询的候选内存保护缺失

这与异常回退不同。冻结原版运行环境中 Trimesh 5.2.2 的 16 GiB 策略既控制附近面查询分块，也在累计候选内存估算超限时明确拒绝；并不是超限后仍能无限分块完成任务。native 缺少相应保护。

测试用临时缩小到 32 KiB 的原版阈值验证拒绝分支，结合 native 源码确认差异；没有申请真实 16 GiB 内存，也不声称完成真实上限压力测试。

上述两项证据：[故障对照说明](native_full_evidence/proximity_failure_audit_20261203/README.md)、[完整报告](native_full_evidence/proximity_failure_audit_20261203/results_v2/report.json)、[审计 JSON 对照](native_full_evidence/proximity_failure_audit_20261203/results_v2/audit_json_comparison.json)。

## SOMA 显卡计算差异的量化

输入为现有 37 帧合成 BVH，配真实 MHR 模型、非零人物体型参数；不是生产长动作。源人体计算两端各运行 5 次，完整 G1 重映射两端各运行 3 次，均使用新的进程。保持原计算精度和算子，没有打开确定性模式、替换求解器或修改算法。各组内部比较全部两两组合，跨实现也比较全部组合。

| 指标 | 原 Python 自身重复最大差异 | 新旧实现最大差异 |
| --- | ---: | ---: |
| 人体运动表面点坐标分量 | 0.001431 毫米 | 0.001609 毫米 |
| 最终机器人关节角 | 0.021932 度 | 0.022097 度 |
| 最终机器人根位置距离 | 0.003304 毫米 | 0.005449 毫米 |
| 所有机器人部件坐标原点位置距离 | 0.058222 毫米 | 0.063973 毫米 |

针对重映射动作数据，本轮工程判断是：这组输入的差异可以忽略，不应继续把逐位不相同本身列为功能缺失。这不是统计等价证明，也不是对所有任务统一设定的误差阈值。新旧差异与原版重复波动同量级，但不是每一项都小于有限样本中原版的最大值，不能写成“严格落在原版误差上限内”。这是数值和运动学位置检查，不是动力学跟踪或真机验证，也不把 37 帧结果当作所有生产长动作的保证。

GPU 计算不天然比 CPU 精度低；这里要区分浮点类型和并行累加顺序。相同单精度计算的不同累加顺序可以产生末位变化，后续离散选择和迭代还可能放大差异，因此同时检查源数据和最终机器人输出。

16 个进程全部退出 0；本次比较的源数组及 qpos、smpl_scale、ground_z 数值有限。本轮是误差量化，不是全部 12 字段逐位一致验收。native 在结果保存后的退出阶段出现 Warp CUDA error 4 清理日志；本次没有观察到输出丢失或运行失败。该[退出清理日志](native_full_evidence/compatibility_audit_20261203/soma_gpu/workflow_native_0.log)单独保留，不据此认定数值失败，也没有隐藏它。

证据：[数值报告](native_full_evidence/compatibility_audit_20261203/soma_gpu/report.json)、[机器人部件位置](native_full_evidence/compatibility_audit_20261203/soma_gpu/robot_geometry.json)、[来源 hash](native_full_evidence/compatibility_audit_20261203/soma_gpu/provenance.json)。实际 oracle 源码 hash 与冻结提交一致。未找到真实更长 BONES-SEED 动作，因此没有复制短动作伪装长动作。

## PiPlus 人物体型局部区域测试

已补齐区域捕获和准备的成功对照。使用 A021 的非零人物体型参数，重新构建 4096 点数据集并训练 500 轮，得到共同训练的 SOMA→PiPlus 对应关系。源人体计算固定 CPU，两端使用同一训练产物、PiPlus 局部区域配置和输入。

捕获的 16 个数组和 mapping JSON 一致；准备的 13 个数组和 region audit JSON 一致；输入及二进制 hash 前后不变。证据：[真实训练对应关系的成功对照](native_full_evidence/independent_pipelines_20261203/boneseed_piplus_identity/trained_with_wrap/report.json)。

该配置需要 SOMA 与 SMPL-X 的身体分区映射资产；通过原版已有的 `UMR_SOMA_SMPLX_ASSETS_PATH` 提供同一资产后成功，未修改身体分区规则、局部区域配置或删除手臂约束。缺少资产时，两端都退回最近关节分区并报缺少 leftArm 区域。原环境失败证据另行保留，没有把两端同失败当作成功。临时拼接槽位只用于早期定位，主验收使用实际训练槽位。

随后完成现有完整 37 帧重映射，两端最终动作的 12 个输出字段一致；两个 JSON 审计报告也一致。但额外保存的 `mapping.npz` 中，native 将 `source_joint_names` 写成空值，原版保存 78 个 SOMA 关节名称，其余 mapping 数组一致。这是**已确认的审计数据保存缺陷**，不影响本例最终动作，但不能声称全部审计文件一致。整体工件验收报告保持 `accepted=false`，分别记录 `retarget_outputs_exact=true`、`audit_metadata_exact=false`。

证据：[37 帧动作与审计文件对照](native_full_evidence/independent_pipelines_20261203/boneseed_piplus_identity/retarget37/report.json)。此名称字段缺失的优先级低于打不开动作文件、查询失败即退出和内存保护缺失，但仍需要修复。未将 37 帧样例扩大为所有生产长动作的验证。

## 核查范围与排除的误报

除现有 22 项主入口映射，检查了物体资产准备命令、工作进程入口和关键数据加载分支。SOMA 支持的模型精细度经实际依赖源码确认均为 mid/low/xlo，native 对其他名称的拒绝不属于漏实现。可视化的后端和动态拼接参数名有实际处理分支，不能凭字符串搜索未命中认定缺失。原 Python 自身未消费的参数不算 native 单独漏迁移。

本报告纠正了旧审查仅凭入口和源码存在而未发现压缩动作集合分支缺失的问题。旧审查文件保留为历史记录，不能再据其空缺失清单宣称功能完全等价。
