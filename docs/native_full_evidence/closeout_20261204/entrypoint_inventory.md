# Native 入口覆盖清单（2026-12-04）

只读核对 `native/feature_contract.json`、当前源文件和证据，未修改契约文件，未运行性能任务。机器可读明细见 `entrypoint_inventory.json`。这是最终 motion 边界修改和安装包冻结前的快照，不是整仓发布验收。

22 个主要入口均有 native owner，所列 37 条历史证据引用均存在；另列出 12 个准备、转换、缓存和 worker 命令。五个 segment/composite 条目是库内实现，不要求各自新增独立可执行程序。未发现新的整条入口缺失。CLI 可选组合未逐项归档不等于功能未实现；历史证据只支持其明确输入和工况。

## 本轮影响与重跑边界

- `motion.cpp`：新增 Pickle/Joblib 集合、键类型和数值/容器边界。直接影响通用动作选择，以及从 motion 取模板的 correspondence dataset、普通/AdaPT/NR pipeline。最终边界对照及代表性原 NPZ/BVH 回归仍应绑定最终构建。
- `source_setup.cpp`：帧计数、缺省 translation 的原版切片行为、typed sequence-key 缓存元数据。影响 source cache、capture、直接 retarget、source worker，以及调用它们的普通、AdaPT、HSI/HiPHI/NR 和 batch 链路。用共用路径的有代表性回归覆盖，不需笛卡尔积重跑所有选项。
- `retarget.cpp`：SOMA joint names 审计序列化及输出 sequence-key 类型。build2 的 37 帧 SOMA PiPlus 和完整 5771 帧 SMPL-X PiPlus 已通过 12 输出字段、13 mapping 字段及两份 JSON 对照；后续 motion 修改后的最终构建仍需对齐。求解器目标、约束和精度没有因此改动。
- `proximity.cpp`：prepare-regions 与 SOMA tetra 表面投影共用。build2 正常 10 用例、实际 PiPlus prepare 正常/两类故障、缩预算/尾块及 mock 已通过；证据见 `proximity_v1`。SOMA tetra 正常链路可借当前 SOMA source 回归确认，不可只凭 region 故障测试宣称整个 SOMA 链路验收。
- `joblib_compression.cpp`：共用解压组件的 zlib 头识别。应跑新增集合 codec/嵌套压缩及原压缩读入回归，不据此无差别重复训练和求解数学测试。
- 安装脚本及隔离 runner 有变化：最新 ELF、CUBIN、资源与包哈希和无 Python 运行证据需要最终安装包验证；老 bundle 验收不能替代新包。

## 保留历史验收

训练核心、segment/character 求解核心、独立 character pipeline、racket composite、AdaPT viewer、GLFW/Viser、物体准备、LAFAN 转换及 worker 调度协议本轮未改。保留各自明确范围内的历史证据；经过上述共用动作路径的组合流程仅补集成回归。旧 cpp/cpp_core/native 各自对对应历史后端一致的结论保留，不能改成三者互相逐位一致。

独立 pipeline 历史完整轨迹与 recovery 证据保留；最终共用源代码变化后需代表性结果/失败后复用验证。旧性能数字不作为本轮新性能结论。

## 未完成验收与保留限制

1. 新集合解析的最终边界、源准备/cache 与最终 ELF 集成验收，在该快照时尚未收齐；实现已在工作树，不能继续沿用旧契约的“loader 未实现”。
2. 最新包的完整资源闭包、相对路径 CUBIN 与隔离验收待最终 freeze；不能用历史包替代。
3. YAML 按用户决定延后。
4. SOMA GPU 保留已量化小差异结论：37 帧 synthetic A021 非零 identity，source 双方各 5 次、workflow 双方各 3 次；无 dtype 或确定性覆盖。详情保留原 `compatibility_audit_20261203/soma_gpu/report.json`，不声明普遍逐位一致，也不把它写成整条功能缺失。
5. LAFAN CUDA 原版本身的 device-mixing 失败，以及 NVIDIA EGL 像素自变化仍按既有证据保留，不能用 CPU/GLFW 结果覆盖。

本轮没有找到新的重大整条实现缺失；明确未收齐的是当前变更范围的最终验收。JSON 中保留每个 owner、历史证据路径/哈希、影响判断及辅助命令位置，便于 root 最终整合。
