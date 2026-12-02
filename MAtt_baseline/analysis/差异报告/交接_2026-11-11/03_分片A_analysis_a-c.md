# 分片 A 核对：`MAtt_baseline/analysis/analyze_[a-c]*.py`（33 个）

> 历史归档，日期及工作状态仅供追溯。当前任务与可引用结果见[材料索引](../00_材料索引.md)。

**分片清单**：`ls MAtt_baseline/analysis/analyze_[a-c]*.py` = **33 个文件**（`analyze_accuracy_determinants.py` … `analyze_csp_subspace.py`），与 `00_事实基线.md` 的 213 个 `.py` 清单一致，逐个登记、无遗漏、无重复。

**核对方式**：读文件头 docstring 与 `BASE=`/`OUT=`/数据路径常量；grep `json.load`/`np.load`/`torch.load`/`json.dump`/`write_text` 与 `results/` 引用；对脚本声明的**每个**目录与 ckpt 做 `test -e` 实测；对 33 个文件跑 `ast.parse` + 本地 import 解析（**全部 0 语法错误、0 缺失兄弟模块**）；未运行任何脚本（遵守只读纪律）。

**口径分层（本分片 33 个脚本）**

| 数据/权重口径 | 脚本数 | 说明 |
|---|---|---|
| pkl `preprocessed_data_bci2a_raw_ica.pkl`（250 Hz，9×576） | 19 | 经典读出与 2026-10 前深度侧口径 |
| `verify70_*`/`nbncw_s42`/`profile_final` ckpt（250 Hz，`split=samepool`，无 `resample_hz`） | 11 | 2026-10-30 之前的深度侧口径 |
| `sep62_full_*` ckpt（`resample_hz=62.5`、`conv2_separable=True`） | 4 | 2026-10-30 口径 |
| 官方 `BCIC_S0X` + 逐被试 EA（128 Hz、跨 session） | 3 | 2026-11-02 冻结口径 |

**状态统计**：现行 **12** / 一次性 **20** / 失效 **1** / 不确定 **0**。

---

## 逐脚本

### MAtt_baseline/analysis/analyze_accuracy_determinants.py
- 功能：在切空间（22 通道、任务窗 0.5–3.5 s、253 维）逐人被试内 5 折折外算「类间类心平均两两距离 d_b / 类内 RMS w / Fisher=d_b/w / 最近错误类心 margin」四个量，再与逐人深度精度求 Spearman 与 r²，回答 38.5pp 极差来自类间信号弱还是类内噪声大。
- 输入：`saved_data/preprocessed_data_bci2a_raw_ica.pkl`；`results/individual_diff/subject_table.json`（逐人精度）；兄弟模块 `analyze_spd_separability.tangent`。
- 输出：`results/accuracy_determinants/`（存在；`accuracy_determinants.json` 在）
- 状态：现行
- 证据：`analyze_accuracy_determinants.py:40,41,49,112-113`；`results/accuracy_determinants/` 2 文件；`results/individual_diff/subject_table.json` 存在（2026-09-24）

### MAtt_baseline/analysis/analyze_anatomical_basis.py
- 功能：把各被试 CSP 子空间投影到 scalp 图 Laplacian 最低频 m 个模式上，测跨被试两两重叠并与**同维随机基**对照，判「共享结构是空间平滑的（固定解剖基可用）」还是「被试差异与平滑性无关（该方向判死）」。
- 输入：pkl（经 `analyze_csp_subspace` 的 `csp`/`load_preprocessed_dataset`）；`mAtt.mAtt.BCI2A_CHANNELS` 与 mne `standard_1020` 电极坐标。
- 输出：`results/anatomical_basis/`（存在；仅 `anatomical_basis.log`，脚本只 print 不落 json）
- 状态：一次性（结论已出：解剖基 ≈ 随机同维基 ⇒ 共享空间方向族判死）
- 证据：`analyze_anatomical_basis.py:19-21,41,60-66`；`results/anatomical_basis/anatomical_basis.log`（2026-10-15 20:53）

### MAtt_baseline/analysis/analyze_axis_transfer.py
- 功能：把表示按轴拆开分别测「被试内 5 折可分性」与「9×9 跨被试迁移」——①轴向消融 full/diag/off-diag/spec；②逐频带（5–32 Hz，0.5 Hz 步、2 Hz 宽）迁移曲线；③逐频带 CSP 子空间重叠 vs 随机基线 vs 被试内上限；④频率轴一致性 + 按 IAF 平移对齐能否恢复迁移。
- 输入：pkl（250 Hz）；`analyze_spd_separability` 的 `MI_W0/MI_W1/trial_cov/tangent`。
- 输出：`results/axis_transfer/`（存在；2 个 log，无 json——只 print）
- 状态：一次性（路线 A「可迁移结构在哪条轴」判死证据）
- 证据：`analyze_axis_transfer.py:31,36,141,184-258`；`results/axis_transfer/axis_transfer.log`（2026-10-15 20:58）

### MAtt_baseline/analysis/analyze_band_csp_transfer.py
- 功能：用**共享** CSP（LOSO 9 折）检验跨被试真迁移，比较 8-30 宽带与 13 个单通带（含两段相加的挖空带）以及多频带拼接 FBCSP；判「频带结构化共享空间前端」这条架构路线是否可行。
- 输入：pkl（250 Hz）；被试内 CSP 用测试被试自己的 5 折 CV 作上限参照。
- 输出：`results/band_csp_transfer/`（存在；2 个 log，无 json）
- 状态：一次性（结论已出：宽带 41.5% 高于任何单频带 ⇒ FBCSP 无立足点）
- 证据：`analyze_band_csp_transfer.py:25,29,101,115-144`；`results/band_csp_transfer/band_csp_transfer.log`（2026-10-15 21:01）

### MAtt_baseline/analysis/analyze_bci_crosssession_fusion.py
- 功能：把 BCI pkl 口径统一到**跨 session**（session1 全测试）后重算单切图 LE253 + RBF-SVM 核（γ 在 val 上选）、用 `sep62_full_s42` ckpt 做深度推理，再在 val 上搜一维融合权重、test 只读一次；产出核 60.49 / 深度 64.20 / 融合 66.36（w=0.56）。
- 输入：pkl（250 Hz，载入后 `resample_poly(…,1,4)` 到 62.5 Hz 喂深度）；`results/sep62_full_s42/sep62f42_cross_mix_best_acc.pt`（存在）。
- 输出：`results/bci_crosssession_fusion/`（存在；`bci_crosssession_fusion.json` + `.log`）
- 状态：现行
- 证据：`analyze_bci_crosssession_fusion.py:36,38,95,133-168`；json 内 `kernel.test=0.6049`、`deep.test=0.6420`、`fusion.w_deep=0.56, test=0.66358`

### MAtt_baseline/analysis/analyze_bci_crosssession_grid.py
- 功能：补齐「深度 1 支 / 3 支 × 多切图核 K=1/4/8」6 个融合格子（同一切分、同一 ckpt 集），并在 val 上选最优配置（选中 deep3_K4：val 72.53 / test **66.13**）。
- 输入：pkl；`results/sep62_full_{s42,s2024,s7}/sep62f*_cross_mix_best_acc.pt`（3 个均存在）。
- 输出：`results/bci_crosssession_grid/`（存在；json + log）
- 状态：现行
- 证据：`analyze_bci_crosssession_grid.py:25,30,100,173-175`；json `deep1_K1.test=0.66358`、`deep3_K4.test=0.66127`、`selected_by_val`

### MAtt_baseline/analysis/analyze_bci_crosssession_multichart.py
- 功能：跨 session 下首次测多切图核（K=1/4/8，参考点取训练折随机试次 → 253/1012/2024 维）并与 3 支 `sep62` 深度族等权概率融合，val 选 K 与权重：核 K4 61.42 / 深度族 66.01 / 融合 66.13。
- 输入：pkl；同上一组 3 个 `sep62_full_*` ckpt。
- 输出：`results/bci_crosssession_multichart/`（存在；json + `.log` + `_family.log`）
- 状态：现行
- 证据：`analyze_bci_crosssession_multichart.py:33,35,158-160,189-205`；json `arms.K4.test=0.6142`、`deep.test=0.66011`、`fusion.test=0.66127`

### MAtt_baseline/analysis/analyze_bci_deidentity_kernel.py
- 功能：把去身份三件套（逐人均值对齐 / 对角白化 / 逐人协方差白化）接上 LDA 与 RBF-SVM 两种读出，直接测「共享核 73.5 的增益来自身份还是结构」；按人拟合 ⇒ 诊断口径，不是主协议读数。
- 输入：pkl；`split_train_valid_test`（九人混合 70/15/15，test 778）。
- 输出：`results/bci_deidentity_kernel/`（存在；json + log）
- 状态：现行（诊断模式，不可当主协议读数引用）
- 证据：`analyze_bci_deidentity_kernel.py:30,31,110,121`；json `baseline_svm.test=0.7237 → mean_align_svm 0.6465 → diag_white_svm 0.6144`

### MAtt_baseline/analysis/analyze_bci_official_family9.py
- 功能：把官方口径已有预测 npz（d12 / d14 / d18pred × 3 seed）按族等权组合并配经典读出，比较 d12(3 支) / d12+d18(6 支) / d12+d14(6 支) / all9(9 支) 四套的 val/test 与低四、高五，检验「加 d14 能否再降方差」。
- 输入：`results/mixopt_d12/pred_{42,2024,7}.npz`、`results/mixopt_d14/pred_{42,2024,7}.npz`、`results/mixopt_d18pred/pred_{42,2024,7}.npz`（9 个 npz 全部实测存在）。
- 输出：`results/bci_official_family9/`（存在；仅 json，**无 stdout 日志**）
- 状态：现行
- 证据：`analyze_bci_official_family9.py:16,18-20,32,37,66`；json `sets` 四套（d12+d18 fused 0.6462 / d12+d14 fused 0.6481）

### MAtt_baseline/analysis/analyze_bci_official_kernel_fusion.py
- 功能：在官方 `BCIC_S0X` + 逐被试 EA 的跨 session 切分上复现 seed42 验证折（388 样本），算多切图核 K=1/4/8 并与论文 §5.2 的 6 支深度族 + 经典（w=0.70）基线融合；基线复算 = **64.93**。
- 输入：`saved_data/matt_official_data/data/BCICIV_2a_mat`（存在）；6 个 `pred_*.npz`（存在）；`preprocess/alignment.py` 的 EA 函数。
- 输出：`results/bci_official_kernel_fusion/`（存在；json + log）
- 状态：现行
- 证据：`analyze_bci_official_kernel_fusion.py:29,31-34,71,108,189`；json `base_w070.pooled=0.64931`（=64.93）、`kernels.K1.fuse.pooled=0.6254`

### MAtt_baseline/analysis/analyze_benchmark_matrix.py
- 功能：用**同一个**零训练读出（LE 253 + 闭式 LW-LDA）跑遍 S1 被试内 5 折 / S2 逐人 70/15/15 / S3 共享混合（主协议）/ S4 跨 session / S5 LOSO 五个口径 × {4 类, 2 类左/右}，每格同时报 acc / chance / excess / Cohen kappa / 逐人分布。
- 输入：pkl；`analyze_lda_head_62.raw_cov_vec`。
- 输出：`results/benchmark_matrix/`（存在；json + log）
- 状态：现行（⚠ 内含 S5_LOSO 格子，LOSO 已于 2026-09-19 退出报数口径，引用需声明）
- 证据：`analyze_benchmark_matrix.py:36,37,86-157,161`；json 的 `grid.*.protocols` 含 `S5_LOSO`

### MAtt_baseline/analysis/analyze_between_class_decomposition.py
- 功能：把 d_b 拆成「每类偏移幅度 A / 四类偏移方向一致性 coh / 去掉共线后的形状残差 S」，判「类间信号强」是幅度放大还是真正的空间形状特异性，并与 d_b、Fisher、逐人精度并列。
- 输入：pkl；`results/individual_diff/subject_table.json`；`analyze_spd_separability.tangent`。
- 输出：`results/accuracy_determinants/`（存在；写 `between_class_decomposition.json`，**与上一条 analyze_accuracy_determinants 共用同一目录**）
- 状态：现行
- 证据：`analyze_between_class_decomposition.py:34,35,43,102`；`results/accuracy_determinants/between_class_decomposition.json`

### MAtt_baseline/analysis/analyze_causal_deep_reader.py
- 功能：X-1 读出器 2——冻结 `verify70` 3 seed ckpt，在**信号空间**施加 `Z(a)=Z+(√a−1)(Z_band−μ)` 后前向；`--x3` 时改跑 X-3 特异性四臂（μ/β × 对侧/同侧 ROI）。
- 输入：pkl；`results/verify_samepool_70_15_15`、`verify70_seed2024`、`verify70_seed7` 的 `*_cross_mix_best_acc.pt`（3 个均存在）；`analyze_causal_erd_injection` 常量。
- 输出：`results/causal_erd_injection/`（存在；`causal_erd_deep.json` 与 `causal_erd_deep_x3.json`，各带 log）
- 状态：一次性
- 证据：`analyze_causal_deep_reader.py:37,39-41,131,150-151`；两 json 均在（2026-10-16 / 10-18）

### MAtt_baseline/analysis/analyze_causal_deoracle.py
- 功能：X-3 去 oracle（de-label）检验——把「对侧按标签选半球」换成固定双侧 ROI_SYM(14 通道)，把「测试折均值模板」换成训练折 pooled / 逐人模板，8 臂 × a∈{0,0.25}，冻结 3 seed 主协议测试折（778），判唯一超 5pp 地板的读数能否去标签化。
- 输入：pkl；`results/causal_erd_injection/causal_erd_deep_x3.json`（存在，作基线对照）；3 个 `verify70` ckpt。
- 输出：`results/causal_deoracle/`（存在；json + log）
- 状态：一次性
- 证据：`analyze_causal_deoracle.py:39,105,150`；json `baseline.seed42.overall=0.5398`

### MAtt_baseline/analysis/analyze_causal_erd_injection.py
- 功能：因果性分析步骤 1–3（读出器 1 = 切空间 + 收缩 LDA）：三条实现自检恒等式 / X-0 逐试次 μ ERD 可靠性（单试次 SE=1.59 dB、ρ≈0.19）/ §3.4 剂量准入 + X-1 主臂剂量-响应 + oracle 类间分离度 D(a)/D(1)。
- 输入：pkl（250 Hz，纯 CPU）；无 ckpt。
- 输出：`results/causal_erd_injection/`（存在；`causal_erd_injection.json` 52 KB + 同目录 log）
- 状态：一次性
- 证据：`analyze_causal_erd_injection.py:80,81,158,231,519`；`results/causal_erd_injection/causal_erd_injection.json`（2026-10-16 13:20）

### MAtt_baseline/analysis/analyze_causal_figs.py
- 功能：只读 `causal_erd_injection.json` 画两套图（`fig_dose_response.png` 4 面板剂量-响应 / `fig_diagnostics.png` 3 面板准入自检），不重算任何读数。
- 输入：`results/causal_erd_injection/causal_erd_injection.json`（存在）。
- 输出：`results/causal_erd_injection/`（存在；两张 png 均在）
- 状态：一次性（配套绘图）
- 证据：`analyze_causal_figs.py:17,18,23,87,133`；`fig_dose_response.png` 234 KB / `fig_diagnostics.png` 102 KB

### MAtt_baseline/analysis/analyze_causal_oracle_subset.py
- 功能：子集干预（对侧/同侧 ROI）下的 oracle 类间分离度 D(a)/D(1)（分母固定 a=1）——子集干预在协方差层不能写成 `M+(a−1)Ñ`，必须重建信号再进切空间，故需另算。
- 输入：pkl；`analyze_causal_erd_injection` 的 `cov_task/tangent/centered`、`analyze_causal_deep_reader` 的 ROI 常量。
- 输出：`results/causal_erd_injection/`（存在；`causal_erd_oracle_subset.json` + log）
- 状态：一次性
- 证据：`analyze_causal_oracle_subset.py:25,26,64`；两文件在（2026-10-18 00:34）

### MAtt_baseline/analysis/analyze_causal_x2.py
- 功能：X-2 试次级配对——逐试次 μ ERD 与「该试次是否被判对」（3 个 `verify70` ckpt 多数投票）的回归，按测量误差修正 `β_corrected=β̂/ρ`；三种设计 A（测试折内被试内去均值）/ B（全 576 试次）/ C（劈半防循环）。
- 输入：pkl；3 个 `verify70` ckpt；`utils.functions.load_matt_model`。
- 输出：`results/causal_erd_injection/`（存在；`causal_erd_x2.json` + log）
- 状态：一次性
- 证据：`analyze_causal_x2.py:47,48,50-52,211,253`；json/log 在（2026-10-18 00:31）

### MAtt_baseline/analysis/analyze_causal_x2_decompose.py
- 功能：把 X-2 的预测子拆成被试均值 `dbar_s` 与被试内偏差两正交分量同时回归，得到 **β_B** 与 **β_W** 的并排分解 + 逐人汇总效应，回答「ρ=−0.950 到底是什么」。
- 输入：pkl；`analyze_causal_x2` 的 `per_trial_erd/predict_ok/RUNS`；3 个 `verify70` ckpt。
- 输出：`results/causal_erd_injection/`（存在；`causal_erd_x2_decompose.json`，**无同名 .log**）
- 状态：一次性
- 证据：`analyze_causal_x2_decompose.py:24,25,72`；json 在（2026-10-18 14:49）

### MAtt_baseline/analysis/analyze_causal_x3_backend.py
- 功能：取冻结模型自己的后端出口特征（切空间 180 维），做三件事分开「表示层可分性被改」与「只是决策边界被推过」：①oracle D(a)/D(1)；②逐档重训 LDA 5 折；③冻结点(a=1)的 LDA 去测各档。
- 输入：pkl；3 个 `verify70` ckpt；ROI/带宽常量来自同族模块。
- 输出：`results/causal_erd_injection/`（存在；`causal_erd_x3_backend.json` + log）
- 状态：一次性
- 证据：`analyze_causal_x3_backend.py:37,38,108`；json/log 在（2026-10-18 00:29）

### MAtt_baseline/analysis/analyze_causal_x3_classes.py
- 功能：只重算关键 (臂, a) 组合的逐类正确率与混淆矩阵（3 seed 平均），用于判「侧向不对称」还是「任务窗功率」驱动 X-3 的精度移动。
- 输入：pkl；3 个 `verify70` ckpt；`analyze_causal_deep_reader` 的 `mix_epochs/chan_sets/BETA`。
- 输出：`results/causal_erd_injection/`（存在；`causal_erd_x3_classes.json`，**无同名 .log**）
- 状态：一次性
- 证据：`analyze_causal_x3_classes.py:25,26,69`；json 在（2026-10-18 00:26）

### MAtt_baseline/analysis/analyze_causal_x3_dose.py
- 功能：对每臂每档算 `δ_s(a)=‖居中切空间(干预后)−居中切空间(a=1)‖` 并与 `D(a)/D(1)` 并列，判子集干预的分离度变化是「剂量更大」还是「方向不同」。
- 输入：`results/causal_erd_injection/causal_erd_oracle_subset.json`（存在）；pkl。
- 输出：`results/causal_erd_injection/`（存在；`causal_erd_x3_dose.json`，**无同名 .log**）
- 状态：一次性
- 证据：`analyze_causal_x3_dose.py:21,22,28,55`；json 在（2026-10-18 14:48）

### MAtt_baseline/analysis/analyze_ceiling_decomposition.py
- 功能：三问——①摄入修复(nbncw)后模型是否已贴其表示的共享读出上限（逐人重拟合差距还剩多少）；②把后端 180 ⊕ 原始协方差 253 ⊕ μ/β 带功率 44 全融合后共享**线性**读出上限；③同表示的共享 **MLP**（非线性）上限。
- 输入：pkl；`verify_samepool_70_15_15` 与 `nbncw_s42` 的 `*_cross_mix_best_acc.pt`（均存在）；`subject_table.json`。
- 输出：`results/ceiling_decomposition/`（存在；json + log）
- 状态：一次性（结论已出：表示已贴上限）
- 证据：`analyze_ceiling_decomposition.py:31,36-37,117,177`；json `baseline.L3.shared.overall=0.54499`、`L0.shared=0.62853`

### MAtt_baseline/analysis/analyze_classic_bands.py
- 功能：官方 `BCIC_S0X` + 逐被试 EA 的跨 session 主协议下，零训练 LE+LDA 在一圈带通（4-40 / 8-40 / 8-30 / …）上的 pooled / 低四 / 高五 / 逐人与最优带，看经典读出 58.76 能否再推高。
- 输入：`saved_data/matt_official_data/data/BCICIV_2a_mat`（存在）；`preprocess/alignment.py`。
- 输出：`results/classic_bands/`（存在；json + log）
- 状态：现行（2026-11-02 冻结口径）
- 证据：`analyze_classic_bands.py:21,22,97`；json `bands['4-40'].pooled=0.5706`、`bands['8-40'].pooled=0.58758`（=材料中的 57.06 / 58.76）

### MAtt_baseline/analysis/analyze_confusion_4class.py
- 功能：主协议固定测试折（778 试次）上，对经典 LE+LDA 与 3 seed 深度（62.5 Hz + 深度可分离）出混淆矩阵、逐类 precision/recall/F1、macro-F1、逐人×逐类 recall、逐人 Wilson 95% CI。
- 输入：pkl（250 Hz 取经典特征 + `resample_poly` 到 62.5 Hz 喂深度）；3 个 `sep62_full_*` ckpt（存在）。
- 输出：`results/confusion_4class/`（存在；json + log）
- 状态：现行
- 证据：`analyze_confusion_4class.py:33,34,114,126`；json `readouts.classic_LE_LDA.acc=0.62853`、`n_test=778`

### MAtt_baseline/analysis/analyze_contrastive_plus.py
- 功能：SupCon 编码器加强扫描（tau / d / z / epoch 组合）+ RBF-SVM 核读出 + KMeans 无监督簇对齐，评估「身份纯度低而类别可分高」的表示能到哪。
- 输入：pkl；`analyze_mirror_commonality`/`analyze_erd_decomposition`/`analyze_multichart_ceiling` 的常量与 `cov_tn/fit_lda`。
- 输出：`results/contrastive_repr/`（存在；`contrastive_repr_plus.json` + `contrastive_plus.log`）
- 状态：一次性（会训练：AdamW 120–200 epoch，GPU 若可用）
- 证据：`analyze_contrastive_plus.py:18,43,46,106,119`；json/log 在（`supcon_enc.pt` 同目录）

### MAtt_baseline/analysis/analyze_contrastive_repr.py
- 功能：四臂对比表示——A 时间子窗 / B 加噪 / C SupCon / D 跨被试类中心对齐，冻结编码器 + 闭式 LW-LDA 读出 + kNN 身份纯度，判「压身份能否不掉类别精度」。
- 输入：pkl；同族兄弟模块常量。
- 输出：`results/contrastive_repr/`（存在；`contrastive_repr.json` + log + `supcon_enc.pt`）
- 状态：一次性（会训练）
- 证据：`analyze_contrastive_repr.py:34,91-99,175-191,225`；json 在

### MAtt_baseline/analysis/analyze_conv1_mechanism.py
- 功能：对 conv1 权重做 SVD，把尾部（被删）奇异向量分解为镜像对称/反对称 + 中线/外侧通道质量；用 μ/β 带功率 `{anti8, symmid14}` 探针验证「handvsrest 住 symmid、LvsR 住 anti」；再用 RBF-SVM 做恢复测试，判被删方向是真删还是共享线性读出表达不出。
- 输入：`results/verify_samepool_70_15_15/verify70_cross_mix_best_acc.pt`（存在）；pkl；`subject_table.json`。
- 输出：`results/conv1_mechanism/`（存在；json + log）
- 状态：一次性
- 证据：`analyze_conv1_mechanism.py:37,81,128,197`；json/log 在

### MAtt_baseline/analysis/analyze_conv2_separability_decomp.py
- 功能：用旧 250 Hz 全连接 ckpt 只改「每窗估计点数」（375 点 vs 4 倍平均池化到 94 点），再加 62.5 Hz 可分离臂，把 conv2 出口逐人探针下降拆成「估计点数代价」与「可分离表达力代价」。
- 输入：pkl；3 个 `verify70` ckpt（存在）；`results/pipeline_attribution_62.5hz/pipeline_attribution.json`（存在，C 臂参照）。
- 输出：`results/conv2_separability_decomp/`（存在；`decomp.json`，**无同名 .log**）
- 状态：一次性
- 证据：`analyze_conv2_separability_decomp.py:20,27,33-35,80,109,123`

### MAtt_baseline/analysis/analyze_conv2_spectrum.py
- 功能：读 3 seed 的 conv2 权重（176 个 12 抽头核/seed），做 256 点 DFT 后在 8–30 Hz 算带内起伏 `cv` 与 μ/β 选择 `sel`，与 1000 个 iid 随机核、理想 3 Hz 选择器对照，把「conv2 是宽带塑形而非选频」从 L4 升到 L2（直接测量）。
- 输入：`results/verify_samepool_70_15_15/verify70_cross_mix_best_acc.pt`、`verify70_seed2024/v70s2024_*`、`verify70_seed7/v70s7_*`（3 个均存在）。
- 输出：`results/conv2_spectrum/`（存在；json + log）
- 状态：一次性
- 证据：`analyze_conv2_spectrum.py:29,30-34,65,105`；json 学到核 `cv_inband_mean` 0.476/0.497/0.512 vs 随机 0.5268，`sel` 0.318/0.332/0.355 vs 随机 0.3637，理想 3 Hz 选择器 0.9263/0.6235

### MAtt_baseline/analysis/analyze_cross_pipeline.py
- 功能：把每个被试的测试集样本同时送「本人被试内 ckpt」与「共享跨被试 ckpt」，在 `channel_weight→conv1→In1→conv2→In2→E2R→SPDNorm→注意力→…` 每一层采特征，算四层面（逐层范数比/质心偏移/MMD/方差比/流形测地距离、逐被试、逐类、管道传播 + conv2 时序滞后），写 `pipeline_detail.json` 与图。
- 输入：⚠ `results/cross_pipeline/` 下的 `profile10_cross_repeat1_sub0_epochs4_lr0.0005_wd0.5_best_loss.pt` 与 `profile10_repeat1_sub{sid}_…pt` —— **该目录不存在，全仓库也搜不到任何 `profile10_*` 文件**；数据 pkl 存在。
- 输出：`results/cross_pipeline/`（**不存在**）
- 状态：失效（作为脚本无法复跑）；但**作为库仍现行**——`train_pair_with_recording.py:29-33` 从它 import `FeatureRecorder / batch_to_vectors / LAYER_ORDER / LAYER_DISP / WIN_SAMPLES / STEP_SAMPLES / DEVICE / le_mean`，这些符号都在（`LAYER_DISP` 定义在 :69）。
- 证据：`analyze_cross_pipeline.py:34,290,300-313,483`；`ls MAtt_baseline/results | grep profile` → 只有 `profile_final`/`profile_ms`；`find MAtt_baseline/results -maxdepth 1 -name 'profile10*'` → 空

### MAtt_baseline/analysis/analyze_csp_baseline.py
- 功能：主协议同折（train 3628 / test 778）下测 CSP（one-vs-rest，每类取两端各 `per_class` 个滤波器）+ 收缩 LDA 的经典基线，报 acc / kappa / 逐人 / 低四 / 高五，用于把「表征选择」的优势相对 CSP+LDA 量化。
- 输入：pkl（250 Hz）；CSP 只在训练折拟合。
- 输出：`results/csp_baseline/`（存在；json + log）
- 状态：现行
- 证据：`analyze_csp_baseline.py:31,32,121`；json `arms.CSP_pc1.acc=0.5090`、`pc2=0.5334`、`pc3=0.5077`

### MAtt_baseline/analysis/analyze_csp_subspace.py
- 功能：①各被试 CSP(k=8) 空间子空间两两重叠 `tr(PiPj)/k`（1=同一子空间、随机期望 k/d），配「随机 k 维子空间」与「被试内 test-retest」两条基线；②逐人模型 conv1 的 22×22 权重做滤波器级最佳 |cos|（S3 vs S9）+ 3000 次随机滤波器组基线。
- 输入：pkl；`results/profile_final/final_within_S3_best_acc.pt`、`final_within_S9_best_acc.pt`（两个均存在，属 2026-09 早期被试内配置，非现行 3-seed 主协议产物）。
- 输出：`results/csp_subspace/`（存在；仅 `csp_subspace.log`，脚本只 print）
- 状态：一次性（结论已出：跨被试 0.399 vs 随机 0.364 ⇒ 近乎正交）
- 证据：`analyze_csp_subspace.py:25,99-103`；`results/csp_subspace/csp_subspace.log`（2026-10-15 20:52）

---

## 本分片发现的问题

只列可复现的事实，按严重程度排列。

1. **`analyze_cross_pipeline.py` 的独立入口已死（唯一「失效」条目）。** 它把 `OUT_DIR` 设在 `results/cross_pipeline/`，而它自己要加载的两个 ckpt 就放在同一目录（`profile10_cross_repeat1_sub0_*.pt`、`profile10_repeat1_sub{sid}_*.pt`）。实测：该目录**不存在**，且 `find MAtt_baseline/results -maxdepth 1 -name 'profile10*'` 返回空 ⇒ `python analysis/analyze_cross_pipeline.py` 会在 `:290` 直接抛 `FileNotFoundError`。复现：`ls MAtt_baseline/results/cross_pipeline` → No such file or directory。**注意它不是可删文件**：`train_pair_with_recording.py:29` 以库方式依赖它的 `FeatureRecorder` 等 9 个符号。另有 2 个脚本也 import 它：`analyze_pair_subjects.py:20`、`analyze_train_test_layers.py:27`。
2. **两个 log 是旧版脚本的残留，现有代码无法产出它们。** `results/axis_transfer/axis_transfer_absridge.log`、`results/band_csp_transfer/band_csp_transfer_absridge.log` 的 mtime 都是 **2026-09-13**，而全仓库 `.py` 里 `grep -rn "absridge\|abs_ridge" --include=*.py` **0 命中**；两个脚本现在只有「相对 ridge」口径（`analyze_axis_transfer.py:98-102`、`analyze_band_csp_transfer.py:80` 的注释写明 2026-09-24 改为相对 ridge）。⇒ 这两个日志对应的命令行已不存在，读它们时必须知道它们不是当前口径。
3. **一个目录承载两个分析（与「一分析一目录」的字面约定不符，2 处）。** `results/accuracy_determinants/` 同时存 `accuracy_determinants.json`（`analyze_accuracy_determinants.py:41`）与 `between_class_decomposition.json`（`analyze_between_class_decomposition.py:35`）；`results/contrastive_repr/` 同时存 `contrastive_repr.json`（`analyze_contrastive_repr.py:34`）与 `contrastive_repr_plus.json`（`analyze_contrastive_plus.py:18`）。
4. **5 个产物 json 没有对应的 stdout 日志，重跑即丢打印证据。** `bci_official_family9/`（整个目录仅 1 个 json）、`causal_erd_injection/causal_erd_x2_decompose.json`、`…/causal_erd_x3_classes.json`、`…/causal_erd_x3_dose.json`、`conv2_separability_decomp/decomp.json` 均无同名 `.log`。这些脚本都有大量 `print`，按 `AGENTS.md` 的「重跑必须自己带 `> results/<名>/<名>.log`」约定，现存打印内容已不可回放。
5. **口径分布：本分片 11 个脚本锚定 250 Hz 旧口径 ckpt，只有 3 个走 2026-11-02 冻结口径。** 依赖 `verify_samepool_70_15_15`/`verify70_seed2024`/`verify70_seed7`/`nbncw_s42`（`pair_training.json` 内 `split=samepool`、**无 `resample_hz`**）的：`analyze_causal_deep_reader`、`analyze_causal_x2`、`analyze_causal_x2_decompose`、`analyze_causal_x3_backend`、`analyze_causal_x3_classes`、`analyze_causal_deoracle`（后四条经 `import RUNS` 间接依赖）、`analyze_conv1_mechanism`、`analyze_conv2_spectrum`、`analyze_conv2_separability_decomp`、`analyze_ceiling_decomposition`，另 `analyze_csp_subspace` 用 `profile_final` 早期被试内 ckpt。依赖 `sep62_full_*`（`resample_hz=62.5`、`conv2_separable=True`）的 4 个：`bci_crosssession_fusion`/`grid`/`multichart`、`confusion_4class`。用官方 `BCIC_S0X` 的 3 个：`classic_bands`、`bci_official_kernel_fusion`、`bci_official_family9`（读官方口径 npz）。所有 ckpt 文件本身**都存在**，即「过时」是口径过时、不是断链。
6. **`analyze_conv2_spectrum.py:4` 引用的论文章节号已不存在。** 它写「论文初稿 §8.1 表 12 与 §11 第 8 条」；现行论文 `论文/论文初稿_个体差异研究与分类算法设计.md` 的顶层标题只有 §1–§8 共八章（`grep -nE '^## ' ` 结果：1 引言 / 2 理论基础与模型 / 3 数据与方法 / 4 个体差异研究 / 5 分类算法设计 / 6 讨论 / 7 局限与不可外推 / 8 结论 / 参考文献 / 附录 A / 附录 B），无 §11。同文件 `:61` 的英文串也仍写 `paper §8.1`。其余引用论文的脚本（`bci_crosssession_multichart.py:7,158`、`bci_official_family9.py:6`、`bci_official_kernel_fusion.py:2,13,32,121`）引的 `§5.2` 与表 12 在现行论文中仍对得上。
7. **`analyze_bci_deidentity_kernel.py` 的 docstring 说核读出「与 svm_readout 同款」，但 γ 取值不同，导致它复现的核基线是 72.37 而不是 73.5。** 该脚本固定 `gamma=3.0/(2*median_d2)`（`:110`）；`results/svm_readout/svm_readout.json` 里 `chosen.gm=2.0`（在 val 网格上选到，test 0.73522）。同一 LE253+RBF-SVM 读出因此出现 72.37（本脚本 `baseline_svm.test`）与 73.52（`svm_readout`）两个数，差 1.14pp。引用该 json 的 `baseline_svm` 时不要与「核 73.5」混为一谈。
8. **`analyze_benchmark_matrix.py` 的产物含 S5 LOSO 读数，而 LOSO 已于 2026-09-19 退出报数口径。** json 的 `grid.<tname>.protocols` 里有 `S5_LOSO`（脚本 `:145-157` 计算并打印）。这不是缺陷（该脚本定位就是「同一读出跑遍所有口径」），但拿这份 json 的 S5 格去报数会与口径纪律冲突。
9. **两个 `analyze_contrastive_*` 是会训练的脚本，但用 `analyze_` 前缀而非 `exp_`。** `analyze_contrastive_repr.py:91-99`（`AdamW`、120 epoch、`cuda if available`）、`analyze_contrastive_plus.py:43-46`（200 epoch）会训练 CNN 编码器并把权重落成 `results/contrastive_repr/supcon_enc.pt`。`AGENTS.md` 把「`exp_` 前缀 = 会训练的一次性实验」写成约定，同时又有 `analyze_domain_aug`/`analyze_holdout_probe` 这类先例 ⇒ 命名约定本身不严，非功能失效。
10. **`results/bci_crosssession_multichart/` 多出一个 `bci_crosssession_multichart_family.log`，无法从代码判定其对应命令。** 脚本自身不写日志（只有 `bash` 重定向），该文件是另一次运行的 stdout，其变体参数（K 集合/权重网格）在代码里没有对应开关。
