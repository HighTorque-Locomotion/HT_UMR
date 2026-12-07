# PiPlus 40V 0908 的 Rust 加速与轨迹一致性

## 单独切换 Rust Clarabel

2026-12-07 在 i7-14700 / RTX 5060 Ti 上复跑 LAFAN1 的 `dance1_subject2`，完整 3,945 帧，PiPlus 22DOF、相同机器人 XML、4,096 个槽位与 2,393 个局部受限点。默认 Python 调用 Clarabel wheel；这里固定旧 C++ 几何加速，单独比较 `cpp` 与 `cpp_core` 的求解器入口。两个后端的加速源码和局部分区入口与 main 的 `54b3939` 一致。

每个样本启动一个新进程，从发起 CLI 到退出计时，含导入、加载、源特征准备、求解和落盘。固定四个计算线程，每个后端做一次完整预热，然后交错执行五轮。编译和渲染在计时范围外。旧基线是同机同输入保存的 12 月 2 日完整输出。

| 后端 | 五轮端到端秒数 | 中位数 |
|---|---|---:|
| cpp | 60.406 / 60.085 / 59.887 / 60.386 / 59.956 | 60.085 s |
| cpp_core | 59.530 / 59.293 / 59.610 / 60.094 / 59.646 | 59.610 s |

本样本的中位耗时比为 **1.008×**。不将单一样本的小差异外推到整个 BONES-SEED。额外的非计时复跑观察到 Rust 求解器分派 11,892 次，回退到 wheel 0 次。所有计时运行的 12 个输出字段与旧 `cpp` 参考按元素精确一致。与同输入原 Python 路径的历史输出相比，最终最大关节差 0.00004440°，最大根平移差 0.00002980 mm。两组时间范围有重叠。此样本不足以支持将 cpp_core 设为默认后端。已有的穿透和关节跳变质量标记仍适用。[逐次计时、文件哈希和编译器版本](piplus_rust_end_to_end.json) · [原质量检查](dataset_quality/CPP_REVIEW_20261201.md)

复跑使用同一条命令，分别将 BACKEND 设为 cpp 和 cpp_core，并给每次运行指定新的输出 NPZ 和审计目录。

```sh
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 MUJOCO_GL=egl \
python scripts/local_regions/retarget.py --backend "$BACKEND" --config "$CONFIG" --prepared "$PREPARED" --audit-dir "$AUDIT"
```

## 独立 umr-native 的本机复验

同一台 i7-14700 / RTX 5060 Ti，同一 PiPlus 长舞蹈、资产和映射，从进程启动到保存并退出。Python 与原生使用本机 MuJoCo 3.13.0 和 PyTorch/ATen 2.7.1+cu128。C++/Rust 源码取自 ecc04e3。为链接本机 ATen 2.7，构建时将 CUDA 缓存释放和 Warp 的 CUDA 流句柄读取适配到旧版 API。本动作走 SMPL-X。首次用 ATen 2.14 对比 Python 2.7 的结果仅作环境排查，其时间未纳入下表。

| 后端 | 完整帧数 | 端到端秒 | 最大 RSS（GiB） |
|---|---:|---:|---:|
| 原 Python | 3,945 | 130.519 | 4.41 |
| 独立 C++/Rust | 3,945 | 40.602 | 5.23 |

耗时比 3.21×，每后端 1 次。最大关节差 **0.766211°**，位于 frame_id **3258** 的 **l_elbow_joint**。关节 RMS 0.039672°，根平移最大差 0.118414 mm，根姿态最大差 0.132342°。

完整性和字段比较发现 qpos 差异，未通过 exact 门槛；按协议停止后续计时。单次耗时仅供诊断。此次 PR 只交付验证数据、说明和评审模板，保持默认后端。

同机用 main 的 54b3939 重新编译独立原生入口并运行同一完整动作。它与 ecc04e3 的 12 个字段逐元素相同。该样本上观察到的 Python 与全原生差异在这两条新增诊断提交之前已存在。

对最终 NPZ 的全帧几何质检，两条路径均有自碰撞超过 5 mm、关节突变和结束帧仍有速度的标记。模型测得的最大自穿透为 Python 8.887 mm、独立原生 8.874 mm；相同的质量标签与 qpos 的逐帧数值验收分别记录。
