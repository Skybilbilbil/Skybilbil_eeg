# 分片 B 核对：`MAtt_baseline/analysis/analyze_[d-o]*.py`（31 个）

> 历史归档，日期及工作状态仅供追溯。当前任务与可引用结果见[材料索引](../00_材料索引.md)。

核对日期 2026-11-11。只读核对，未修改任何代码/数据/论文，未跑训练。
清单来源：`ls MAtt_baseline/analysis/analyze_[d-o]*.py`（31 个，含 analyze_deidentity.py … analyze_official_classic.py）。
口径依据：`01_核对规范.md` §已知的口径演变 + `00_事实基线.md` + `AGENTS.md`。
路径实测：`saved_data/*.pkl`、`saved_data/matt_official_data/data/BCICIV_2a_mat/BCIC_S0X_{T,E}.mat`、`~/mne_data/MNE-bnci-data` 均存在；`results/` 下本片 31 个输出目录全部存在。

---

### MAtt_baseline/analysis/analyze_deidentity.py
- 功能：去身份（黎曼均值对齐 + 切空间散布白化）与相位连通性 PLV 两条「其它信息源」能否当共享特征；给出各臂线性/SVM 读出的 test 精度并与 LE 线性 62.9 / 核 73.5 对照
- 输入：`saved_data/preprocessed_data_bci2a_raw_ica.pkl`（经 analyze_mirror_commonality.PKL）、非 EA GDF 缓存、analyze_erd_decomposition / analyze_multichart_ceiling 的导出函数
- 输出：results/deidentity/（存在，deidentity.json + deidentity.log；json 键 = note / arms / ref_lda / ref_svm）
- 状态：一次性
- 证据：`analyze_deidentity.py:2-17`（docstring 明确「诊断模式，不是主协议读数」）、`:35` OUT、`:30-33` 四个 import

### MAtt_baseline/analysis/analyze_domain_aug.py
- 功能：路线 B 域增广/合成虚拟被试（base / mix_eeg 同类跨被试 mixup / mix_cov 协方差域内插）在留一被试 3 折 {S08,S03,S09} 下训练并比较，判据「任一臂稳定超 base >3pp」
- 输入：`saved_data/preprocessed_data_bci2a_raw_ica.pkl`、`utils.functions.build_matt_model`（**会训练**，GPU ~5 min/模型）
- 输出：results/domain_aug/（存在，partial_bs64it150_{3,8,9}.json 断点 + 11 个 log + legacy_partial_*.json；无单一汇总 json）
- 状态：一次性
- 证据：`analyze_domain_aug.py:11-23`（三臂定义与断点续跑）、`:41` HOLDOUTS、`:207` 断点写盘路径

### MAtt_baseline/analysis/analyze_ea_ablation.py
- 功能：EA / 非 EA（`X_raw = P^{-1} X_EA`）在读出层的配对消融：TS 253d+LDA 与 CSP 8d+LDA 两个读出器 × 三协议（逐人 5 折 / 跨 session / 9×9 LOSO），报逐人配对差 + bootstrap CI + MDE80
- 输入：`preprocessed_data_bci2a_raw_ica.pkl`（含 `subject_metadata[i]['ea_matrix']`）、analyze_individual_diff 与 analyze_spd_separability 的导出函数
- 输出：results/ea_ablation/（存在，ea_ablation.json + ea_ablation.log）
- 状态：一次性
- 证据：`analyze_ea_ablation.py:2-15`（三协议、判据「配对差 ≥5pp 才算可测」）、`:33` OUT

### MAtt_baseline/analysis/analyze_ea_identity.py
- 功能：EA 与被试身份可分性的「只差一个 P」因果消融 + 估计器几何归因：六臂（EA / invEA / globalEA / EA_trnorm / invEA_trnorm / ctrlSharedDir）身份分类 5 折 plus MDM 自然分类器不变性检验
- 输入：`preprocessed_data_bci2a_raw_ica.pkl`（含 ea_matrix）、`preprocess/moabb_bci2a.py`；矩阵求逆还原电极空间
- 输出：results/ea_identity/（存在，ea_identity.json + ea_identity.log）
- 状态：一次性
- 证据：`analyze_ea_identity.py:2-45`（要推翻的 caveat 与六臂表）、`:64` OUT、`:57-60` 两处 sys.path

### MAtt_baseline/analysis/analyze_ea_model_eval.py
- 功能：EA / 非 EA 在**模型层**的配对评估——读两臂 3 seed 的 best_acc / best_loss ckpt，在 samepool 70/15/15（rs=42）同一 778 试次上逐人配对（非 EA 臂测试输入需 `P^{-1}` 逆变换）
- 输入：`results/ea_model_ablation/{ea,raw}_{42,2024,7}/{arm}_{seed}_cross_mix_{kind}.pt` ⚠ **`ea_7` 与 `raw_7` 两个目录不存在**（只有 `ea_7.log`）；`preprocessed_data_bci2a_raw_ica.pkl`
- 输出：results/ea_model_ablation/（存在，ea_model_ablation.json + .log；但 json 的 `runs` 只含 ea_42 / ea_2024 / raw_42 / raw_2024 四项，`paired.*.n_seeds` 全为 2）
- 状态：一次性
- 证据：`analyze_ea_model_eval.py:26` SEEDS=[42,2024,7]、`:82-86` 缺 ckpt 时 `print('missing'); continue`（静默降级）、`:79` meta 仍写死 `'seeds': SEEDS` 三元素

### MAtt_baseline/analysis/analyze_erd_class_diff.py
- 功能：把已确定的量 Q（手类任务期 μ ERD 深度）拆成「类共同分量」与「类差分分量」：逐通道 E_L/E_R、E_diff=E_L−E_R、D=‖E_diff‖、劈半噪声地板、留一模板余弦 align、`acc_mu_topog`（22 维 μ 功率 LDA 5 折）
- 输入：非 EA GDF（`preprocess/moabb_bci2a.load_subject_mi_trials`，缓存 `~/mne_data/MNE-bnci-data`）、`results/individual_diff/subject_table.json`、`results/erd_decomposition/erd_decomposition.json`
- 输出：results/erd_class_diff/（存在，erd_class_diff.json + .log）
- 状态：现行
- 证据：`analyze_erd_class_diff.py:16-28`（三个读数定义）、`:47-52` OUT/TBL/REF/PERF

### MAtt_baseline/analysis/analyze_erd_coupling_by_reader.py
- 功能：把 ρ(μ ERD 深度, 逐人精度) 按**读出层**重算——deep70（3-seed 均值与单 seed）、Nyström、多切图、LE+LDA、SVM、逐人 LDA/SVM 各算一次 Spearman，判「耦合是测量量的性质还是共享读出的性质」
- 输入：`results/erd_decomposition/erd_decomposition.json::per_subject[*].brain_hand`、`results/verify70_persubject/verify70_persubject.json` 及各读出目录的 per_subject 字段
- 输出：results/erd_coupling_by_reader/（存在，json + .log）
- 状态：现行
- 证据：`analyze_erd_coupling_by_reader.py:31-57`（load / add / V / avg 全流程）、`:22` OUT

### MAtt_baseline/analysis/analyze_erd_decomposition.py
- 功能：ERD 分解主脚本——经典 Pfurtscheller 口径（10log10(mean_i A / mean_i R)，Welch 带积分）下的逐 trial 基线归一化 + 不确定性 + 左/右手 × 对侧/同侧中央 ROI 分解，并分别量化「全脑 μ 无净下降」的三个成因 M1 偏侧化抵消 / M2 空间稀释 / M3 类别抵消
- 输入：非 EA GDF（`moabb_bci2a.load_subject_mi_trials`，`~/mne_data/MNE-bnci-data`）、`results/individual_diff/subject_table.json` 的 IAF；**注意本脚本刻意不用 EA 数据**（EA 白化后通道号≠电极）
- 输出：results/erd_decomposition/（存在，erd_decomposition.json + .log）
- 状态：现行
- 证据：`analyze_erd_decomposition.py:26-46`（数据来源、频带、窗、以及「不要用 sosfiltfilt」的实测理由）、`:57-63` BASE/ROOT/OUT

### MAtt_baseline/analysis/analyze_erd_trace.py
- 功能：从 Q 向下追溯三问：L1 恒等式拆分 Q=T−B（任务期功率 vs 静息期功率，含偏相关）、L2 量得准不准（四个带臂 IAF±1.5 / 固定 8-13 / IAF±3 / 宽带 8-30 + 跨被试劈半信度与 Spearman-Brown）、L3 是「总被抑制」还是「少数试次拉出来」（frac(d>0)、d_z）
- 输入：非 EA GDF、`subject_table.json`、`results/erd_decomposition/erd_decomposition.json`（作为 iaf15 臂的逐位一致检查点）
- 输出：results/erd_trace/（存在，erd_trace.json + .log）
- 状态：现行
- 证据：`analyze_erd_trace.py:24-30`（L1/L2/L3 与检查点要求）、`:48-57` OUT/TBL/REF/ARMS

### MAtt_baseline/analysis/analyze_erd_window_sensitivity.py
- 功能：轴 2（手类 μ ERD 深度）的时间窗敏感性：Q1 基线污染（REST=(0,250) 贴着 cue，切成前/后 0.5 s 比较、两种基线各算一次 ERD）、Q2 任务窗稀释（6 个任务窗重算 ERD 各自与 deep70_acc 做 Spearman）
- 输入：非 EA GDF（`moabb_bci2a` 的 `load_subject_mi_trials` / `VALID_SUBJECTS`）、`subject_table.json`
- 输出：results/erd_window_sensitivity/（存在，json + .log）
- 状态：现行
- 证据：`analyze_erd_window_sensitivity.py:28`（从 analyze_erd_decomposition 导入 band_pow/CH/LAT/BCI2A_CHANNELS/FS，五个符号均存在）、`:33-38` OUT/TASKW 六窗

### MAtt_baseline/analysis/analyze_error_decomposition.py
- 功能：逐人 × 逐类误差分解——3 seed 基线在主协议测试折（778 试次）上的逐人×逐类精度、逐人手二类精度、低四/高五分组的行归一化混淆矩阵，并与 mirror_commonality 的 mu_A_full / mu_ERD_anti 共享 LDA 手二类逐人数并排
- 输入：3 个基线 run 的 ckpt（`verify70_cross_mix_best_acc.pt` / `v70s2024_*` / `v70s7_*`，均实测存在）、`preprocessed_data_bci2a_raw_ica.pkl`、`results/mirror_commonality/mirror_commonality.json`
- 输出：results/error_decomposition/（存在，json + .log）
- 状态：现行
- 证据：`analyze_error_decomposition.py:30-35`（DATA_PATH/OUT/MIRROR/RUNS）、`:56` ckpt 路径构造

### MAtt_baseline/analysis/analyze_exit2_classdiff.py
- 功能：出口 2 的形式化检验——把「类差分方向可共享」写成对度量 `S_w + ρ·S_var` 的约束（ρ∈{0,0.1,0.3,1,3,10,30}），白化后跑标准收缩 LDA，并同时满足三条事先登记判据（Δ 余弦一致性是否升 / test pooled 是否 >62.9 / 分组是否响应）
- 输入：`preprocessed_data_bci2a_raw_ica.pkl`、`analyze_lda_head_62.raw_cov_vec`（固定协方差流，无参数）
- 输出：results/exit2_classdiff/（存在，json + .log）
- 状态：一次性
- 证据：`analyze_exit2_classdiff.py:9-25`（形式化与三条判据）、`:42-48` OUT/DATA/RHOS

### MAtt_baseline/analysis/analyze_fewshot_calibration.py
- 功能：出口 1 的量化——少标签逐人校准在最优特征（rcs 433 维）上值多少：k∈{0,5,10,20}/类从**目标被试自己的训练折**抽校准试次（复制 R=20 倍加权）重拟合 shrinkage LDA，每 (被试,k) 重复 20 次
- 输入：`results/rcs_{42,2024,7}/rcs{seed}_cross_mix_best_acc.pt`（实测存在）、`preprocessed_data_bci2a_raw_ica.pkl`
- 输出：results/fewshot_calib/（存在，fewshot_calib.json + .log）
- 状态：一次性
- 证据：`analyze_fewshot_calibration.py:10-15`（无泄漏设计）、`:32-41` OUT/RUNS/KS/R、`:59` ckpt 路径

### MAtt_baseline/analysis/analyze_filterbank_ceiling.py
- 功能：滤波器组协方差能否抬高 62.9 的天花板——A0 宽带 253（=62.9 锚点）/ A1 ⊕μ / A2 ⊕β / A3 ⊕μ⊕β（759）/ A4 静息相对化 / A5 A3⊕相对化（1012）/ A6 窗敏感性，全部共享 shrinkage LDA 同一切分
- 输入：`preprocessed_data_bci2a_raw_ica.pkl`（经 analyze_mirror_commonality 的 PKL/SUBJ/LOW/HIGH）
- 输出：results/filterbank_ceiling/（存在，json + .log）
- 状态：一次性
- 证据：`analyze_filterbank_ceiling.py:9-17`（七臂定义）、`:30-33` import 与 OUT

### MAtt_baseline/analysis/analyze_hand_shared_trace.py
- 功能：手二类 × **共享**读出的四级探针——L0 入口协方差 253 / L1 conv1 出口协方差 253 / L2 conv2 出口 8×8（36）/ L3 后端 180，各跑共享 LDA 与被试内 LDA，定位低四的手类信息死在管线哪一级
- 输入：`results/verify_samepool_70_15_15/verify70_cross_mix_best_acc.pt`（默认单 seed；可由 `sys.argv[1:3]` 改指别的 run）、`preprocessed_data_bci2a_raw_ica.pkl`
- 输出：results/hand_shared_trace/（存在，hand_shared_trace.json + .log，另有 conv1id_hand_shared_trace.log 属另一 run）
- 状态：现行
- 证据：`analyze_hand_shared_trace.py:11-17`（四级定义）、`:35-38` OUT/RUNS/argv、`:89` ckpt

### MAtt_baseline/analysis/analyze_holdout_probe.py
- 功能：留一被试机制探针——训练 8 人测试第 9 人（HOLDOUTS = [8,3]），对比 ① InstanceNorm ② BatchNorm 不重算 ③ BatchNorm 用目标被试无标签试次重算；判据「③ 高出 ② >2pp 才说明零标签适配在真有域差时有效」
- 输入：`preprocessed_data_bci2a_raw_ica.pkl`、`utils.functions.build_matt_model`（**会训练**）
- 输出：不写 json（只 print）；日志落 results/holdout_probe/（存在，holdout_probe.log / _multi / _s9seed / _top3 四个 log）
- 状态：一次性
- 证据：`analyze_holdout_probe.py:24-38`（BASE/HOLDOUTS/超参）、`:131-145` 汇总只 print；脚本内无 `json.dump`/`write_text`

### MAtt_baseline/analysis/analyze_improve_ablation.py
- 功能：`le_win0`（任务相对静息）在主协议 3-seed 上的配对验证——与现有 EA 3-seed 基线同切分、同一 778 测试试次，逐人配对差 + t/CI/MDE80，并区分 best_acc / best_loss
- 输入：`results/improve_ablation/lewin0_{42,2024,7}/lewin0_{seed}_cross_mix_best_{kind}.pt`（实测存在）、三个基线 run 的 ckpt、pkl
- 输出：results/improve_ablation/（存在，improve_ablation.json + .log + 三个 lewin0_* 子目录与 log）
- 状态：一次性
- 证据：`analyze_improve_ablation.py:2-6`（配对设计）、`:22-30` OUT/BASE_RUNS/LEW_RUNS

### MAtt_baseline/analysis/analyze_improve_sweep.py
- 功能：改进项批量验证的配对评估——10 个 arm（le_diff1 / le_diff2 / attn_ref / attn_diff / attn_prior / conv2_ms / nsf10 / nsf15 / chgauss / ortho）各读 ckpt，在全 778 试次上与基线配对，输出总体/低四/高五/逐人差
- 输入：`results/improve_sweep/<arm>_<seed>/*_cross_mix_best_{acc,loss}.pt`（实测 attn_ref_42 等存在）、三个基线 run 的 ckpt、pkl
- 输出：results/improve_sweep/（存在，improve_sweep.json 与 _1seed/_3seed 两份汇总 json + 各 arm log 与子目录，共 171 文件）
- 状态：一次性
- 证据：`analyze_improve_sweep.py:21-44`（OUT/SEEDS/ARM_ARGS 十个 arm 的结构参数必须与训练一致）

### MAtt_baseline/analysis/analyze_individual_diff.py
- 功能：个体差异材料的主脚本——A/B 生理指标走非 EA 电极空间、C 判别指标走 EA 后 pkl（与模型输入一致）、D 身份可分性两边都算，产出逐被试的 `subject_table`
- 输入：非 EA GDF（`moabb_bci2a.load_subject_mi_trials`）、`preprocessed_data_bci2a_raw_ica.pkl`、`analyze_spd_separability.tangent`（全仓库唯一 tangent 实现）
- 输出：results/individual_diff/（存在，subject_table.json / subject_table.csv / raw_curves.json / subject_table_absridge.{json,csv} / individual_diff.log；⚠ docstring 声称的 `features.npz` 已不在目录内）
- 状态：现行
- 证据：`analyze_individual_diff.py:4-13`（四条口径前提）、`:24-42` BASE/FS/REST/TASK/PKL/OUT/KEYS；被 analyze_ea_ablation / analyze_mirror_commonality / analyze_multichart_ceiling 等 import

### MAtt_baseline/analysis/analyze_kernel_ceiling.py
- 功能：核读出的上界收敛——三问：① 73.5 是否 C/γ 网格上边界伪影 ② 共享参数族（度量/类内白化/逐维 z-score/多尺度混合核/局部尺度核/拉普拉斯核/多切图+核）还能否推高 ③ 与逐人（诊断上界）差多远；含 McNemar
- 输入：`preprocessed_data_bci2a_raw_ica.pkl`、analyze_mirror_commonality（PKL/SUBJ/LOW/HIGH）、analyze_erd_decomposition、analyze_multichart_ceiling（cov_tn/chart_feats/grp/fit_lda/eval_split）
- 输出：results/kernel_ceiling/（存在，json + .log）
- 状态：一次性
- 证据：`analyze_kernel_ceiling.py:19-21`（口径：逐人臂用 subject_id 仅作诊断上界）、`:37-44` 四个 import 与 OUT

### MAtt_baseline/analysis/analyze_lda_head_62.py
- 功能：E-1，新口径（62.5 Hz + conv2 深度可分离）下重测闭式共享 LW-LDA 头五臂：A 433=F62(180)⊕R62(253) / B 433=F62⊕R250 / C 253=R62 / D 180=F62 / E 253=R250（锚点自检复现 62.9）
- 输入：`results/sep62_full_{42,2024,7}/sep62f{seed}_cross_mix_best_acc.pt`（实测存在）、`preprocessed_data_bci2a_raw_ica.pkl`、`results/sep62_full_summary/sep62_full_summary.json`（存在）
- 输出：results/lda_head_62/（存在，json + .log）
- 状态：一次性
- 证据：`analyze_lda_head_62.py:13-20`（五臂）、`:38-48` DATA_PATH/OUT/BASELINE/RUNS/WIN=94/DOWN=4、`:156` ckpt

### MAtt_baseline/analysis/analyze_literature_pipeline.py
- 功能：文献做法补测两项——① 多频带协方差的「黎曼（此实现为 log-欧氏）均值融合」② 协方差 OAS 收缩；与拼接 / 默认 trace 归一对照，SVM γ 网格含 {1,2,3}（参照行 gm3=72.1、固定 gm2=73.5）
- 输入：`preprocessed_data_bci2a_raw_ica.pkl`、analyze_mirror_commonality、analyze_erd_decomposition、analyze_multichart_ceiling（grp/fit_lda/logm_pd/expm_sym）
- 输出：results/literature_pipeline/（存在，json + .log）
- 状态：一次性
- 证据：`analyze_literature_pipeline.py:10-17`（数学定义与口径）、`:31-40` 三个 import、OUT、BANDS

### MAtt_baseline/analysis/analyze_low_erd_frozen_probe.py
- 功能：低四人 {S02,S04,S05,S06} 的冻结编码器少样本探针——shots/类 ∈ {2,5,10,20}、REPEATS=20，三种头（RidgeClassifier α=10 / shrinkage LDA / MLP），3 seed
- 输入：`results/verify_samepool_70_15_15 / verify70_seed2024 / verify70_seed7` 的 `*_cross_mix_best_acc.pt`、`preprocessed_data_bci2a_raw_ica.pkl`
- 输出：results/low_erd_frozen_probe/（存在，low_erd_frozen_probe.json + .log）
- 状态：一次性
- 证据：`analyze_low_erd_frozen_probe.py:11-25`（**本文件无模块 docstring、无编码头**，全靠常量读懂）、`:89` ckpt、`:150` 落盘

### MAtt_baseline/analysis/analyze_mirror_commonality.py
- 功能：镜像对称/反对称分解——把特征分到「左右同源对的反对称分量」（8 维，编码偏侧化）与「对称分量+中线」（14 维）；三问：反对称携带多少类信息、E_diff 反对称部分跨被试是否更对齐、哪种特征让**共享**读出逐人精度最高；臂 = {μ,β} × {A 任务窗, ERD=A−R} × {full22, anti8, symmid14}
- 输入：非 EA pkl（`PKL`）、`results/individual_diff/subject_table.json`、`analyze_erd_decomposition`（pow_band 与 ED.band_pow 的 Welch 口径逐字相同）
- 输出：results/mirror_commonality/（存在，json + .log）
- 状态：现行
- 证据：`analyze_mirror_commonality.py:42-52`（pow_band / PKL / TBL）、`:56-57` SUBJ 与 `LOW, HIGH = [1,3,4,5], [0,2,6,7,8]`（**这两个常量被 7 个兄弟脚本 import**）

### MAtt_baseline/analysis/analyze_model_sensitivity.py
- 功能：模型层「试次间差异 vs 个体间差异」——复现主协议切分后对 3 seed 权重各跑一次前向得逐人精度（换人落差），再在同一批留出试次里按人抽样 m∈{8,12,16,24,32,48,64,80} 个 bootstrap 出 σ_trial(m)（换试次波动），两者放同一把尺子比
- 输入：三个基线 run 的 `*_cross_mix_best_acc.pt`（实测存在）、`preprocessed_data_bci2a_raw_ica.pkl`
- 输出：results/model_sensitivity/（存在，json + .log）
- 状态：现行
- 证据：`analyze_model_sensitivity.py:26-34`（OUT/WIN/STEP/RUNS/MS/REPS）、`:54` ckpt

### MAtt_baseline/analysis/analyze_modification_effects.py
- 功能：降采样 / 降参数对**训练过程**的影响（零训练，只读已保存的 pair_training.json）：学习曲线速度与达阈值迭代、参数范数演化（Conv1核/Conv2核/通道加权/分类器 W 的 11 个快照）、表示与注意力（silhouette、注意力对角线集中度）、梯度范数首末变化；对比旧口径 verify70 ×3 与新口径 sep62_full ×3
- 输入：6 份 `results/*/pair_training.json`（verify_samepool_70_15_15、verify70_seed2024、verify70_seed7、sep62_full_s42/s2024/s7，均存在）
- 输出：results/conv2_cost/process_analysis/（存在，process_analysis.json + figs/）
- 状态：一次性
- 证据：`analyze_modification_effects.py:25-42`（OUT/OLD/NEW/GROUPS）；`:28` 硬编码 `/mnt/c/Windows/Fonts/simhei.ttf`（仅字体，缺失即跳过）

### MAtt_baseline/analysis/analyze_multichart_ceiling.py
- 功能：多切图（landmark）零训练阶梯——A L0_identity（须复现 62.9）/ B chart_pooled / C class4_concat / D8·D16 km 切图 / E8 rand8 同维对照 / M MDRM_AIRM / Fd dist13⊕B / Fr rbf13⊕B / X mix13（切图注意力零训练形态）；σ/τ/K 在 val 选，test 报一次，关键读数配 McNemar
- 输入：`preprocessed_data_bci2a_raw_ica.pkl`、`results/verify70_persubject/verify70_persubject.json`、`analyze_mirror_commonality`、`analyze_erd_decomposition`、`utils.functions.load_matt_model`（X 臂读 rcs42 ckpt）
- 输出：results/multichart_ceiling/（存在，json + .log）
- 状态：现行
- 证据：`analyze_multichart_ceiling.py:18-27`（阶梯与口径）、`:47-52` OUT/TASK/DIM/SUBS/VERIFY70、`:337` rcs ckpt；导出 cov_tn/chart_feats/grp/fit_lda/eval_split/mcnemar/logm_pd/expm_sym

### MAtt_baseline/analysis/analyze_narrowband_ab.py
- 功能：窄带并联前端 A/B 结果分析——逐 seed 总体最终/峰值精度、逐被试精度、iaf−base 配对差（低四人/高五人/逐人）、3 seed 汇总 t 值，判「低四人是否被单独抬起」
- 输入：`/mnt/d/EEG_Analysis/Riemannian_Trajectories/MAtt_baseline/results/narrowband_main/{base,iaf}.json` ⚠ **不存在**（`/mnt/d/EEG_Analysis` 现只剩 `study_C`；同名数据在 `MAtt_baseline/results/narrowband_main/` 下，base.json 与 iaf.json 均存在）
- 输出：不写 json（只 print）；历史日志在 results/narrowband_main/ab_analysis.log
- 状态：失效
- 证据：`analyze_narrowband_ab.py:4-6`（硬编码 `/mnt/d` 绝对路径）、全文无 `Path(__file__)`；`ls /mnt/d/EEG_Analysis` → `study_C`

### MAtt_baseline/analysis/analyze_nonlinear_readout.py
- 功能：非线性读出对照扫描三问——① randK 家族在 K=48/64 是否继续升 ② 通用非线性（单切图 RBF-SVM、度-2 单项式随机 4096 子集、幂函数族 C^p）能否也到 ~68 以判「多切图=普通非线性」 ③ 共享 MLP 能否超线性 68.6，并给 LDA 系数按切图分块的「注意力剖面」+ 前 5/末 1 切图逐一消融（全体/低四/高五 + McNemar）
- 输入：`preprocessed_data_bci2a_raw_ica.pkl`、analyze_mirror_commonality、analyze_erd_decomposition、analyze_multichart_ceiling（DIM/chart_feats/cov_tn/eval_split/fit_lda/grp/mcnemar）
- 输出：results/nonlinear_readout/（存在，json + .log）
- 状态：现行
- 证据：`analyze_nonlinear_readout.py:4-14`（三问与口径）、`:25-33` 四个 import 与 OUT

### MAtt_baseline/analysis/analyze_nystrom_head.py
- 功能：共享特征来源盘点（二）——Nyström 核层：`Z(x)=κ(x,A)κ(A,A)^{-1/2}`（训练折真实锚点，D=|A| 维显式特征）+ 闭式 LW-LDA，问 M 要多大才贴 SVM 73.5、类平衡锚点/多锚点拼接有无增益
- 输入：`preprocessed_data_bci2a_raw_ica.pkl`、analyze_mirror_commonality、analyze_erd_decomposition、analyze_multichart_ceiling（cov_tn/grp/fit_lda）
- 输出：results/nystrom_head/（存在，json + .log）
- 状态：一次性
- 证据：`analyze_nystrom_head.py:5-12`（数学与口径：γ=2/(2·med²)、M 与 seed 只在 val 选）、`:25-32` 四个 import 与 OUT

### MAtt_baseline/analysis/analyze_official_classic.py
- 功能：官方数据上的同源经典基线（零训练）——raw（作者数据 4–40 Hz）与 bp8-40（额外带通）两臂，窗取官方模型同款输入窗 `x[:,:,:,124:562]`，口径 = ceiling_decomposition 的 L0（任务窗协方差→迹归一→LE 253 维→共享 LW-LDA）；先在 pkl 上自检复现 62.9
- 输入：`saved_data/matt_official_data/data/BCICIV_2a_mat/BCIC_S0X_{T,E}.mat`（18 个文件实测存在，128 Hz）、`preprocess/alignment.py`（`compute_ea_matrix_from_numpy` / `apply_ea_to_numpy`，逐个被试 EA）、`preprocessed_data_bci2a_raw_ica.pkl`（自检臂）
- 输出：results/official_classic/（存在，json + .log；json 键 = title / date / protocol / selfcheck_pkl / official_ea_128hz / official_crosssession_T_to_E）
- 状态：现行
- 证据：`analyze_official_classic.py:7-15`（口径与两臂）、`:32-38` PKL/DATA/OUT/SUBS/TASK_PKL/WIN_OFF

---

## 本分片发现的问题

以下均为**实测可复现的事实**，不含改进建议。

**1. `results/ea_model_ablation/` 缺 seed 7 两臂，而脚本与 json 都自称 3 seed。**
- 实测目录只有 `ea_42 / ea_2024 / raw_42 / raw_2024` 四个子目录（另有孤立的 `ea_7.log`，无对应目录），**`ea_7` 与 `raw_7` 不存在**。
- `analyze_ea_model_eval.py:26` SEEDS=[42,2024,7]、`:79` 把 `'seeds': SEEDS` 原样写进 meta；而 `:82-86` 对缺失 ckpt 只 `print('missing'); continue`，故 `:123` 落盘的 `ea_model_ablation.json` 内 `runs` 仅 4 项、`paired.*.n_seeds` 全为 **2**（与 meta 的 3 元素 seeds 自相矛盾）。
- 后果：任何材料若把这份 json 当「3 seed EA/非 EA 配对消融」引用，即为超报。

**2. `analyze_narrowband_ab.py` 硬编码 2026-10-24 迁移前的旧盘路径，目标已不存在。**
- `analyze_narrowband_ab.py:4` 指向 `/mnt/d/EEG_Analysis/Riemannian_Trajectories/MAtt_baseline/results/narrowband_main`；实测 `/mnt/d/EEG_Analysis` 下只剩 `study_C`，该 `narrowband_main` 子路径不存在 ⇒ 脚本第 5 行 `json.load` 必抛 FileNotFoundError。
- 同一份数据在仓库内存在：`MAtt_baseline/results/narrowband_main/` 有 `base.json` 与 `iaf.json`。
- 该脚本是全库唯一命中「硬编码 `/mnt/d`」的 py（与 `00_事实基线.md` 断链初筛最后一行一致）。

**3. `analyze_individual_diff.py` 的 docstring 仍声明产出 `features.npz`，实际不产出。**
- `analyze_individual_diff.py:12`：「产出 results/individual_diff/: subject_table.csv/.json + features.npz」。
- 实测 `results/individual_diff/` 内为 `subject_table.json` / `subject_table.csv` / `subject_table_absridge.{json,csv}` / `raw_curves.json` / `individual_diff.log` / `_render` / `figs` / 两份 docx，**无 `features.npz`**（与 `AGENTS.md`「2026-10-03 删掉 `features.npz`」一致）。

**4. `analyze_low_erd_frozen_probe.py` 无模块 docstring、无编码头，功能只能从常量反推。**
- `analyze_low_erd_frozen_probe.py:1-2` 直接 `import sys, json`；对比本片其余 30 个脚本均有中文模块 docstring。输入/输出路径也未定义为 `OUT` 常量（落盘在 `:150` 用运行时拼的 `outdir`）。

**5. 七个脚本通过 `analyze_mirror_commonality` 串在同一条隐式依赖链上。**
- `analyze_deidentity / analyze_filterbank_ceiling / analyze_kernel_ceiling / analyze_literature_pipeline / analyze_multichart_ceiling / analyze_nonlinear_readout / analyze_nystrom_head` 全部 `from analyze_mirror_commonality import PKL, SUBJ, LOW, HIGH`。
- `analyze_mirror_commonality` 自身又 `import analyze_erd_decomposition as ED`（`analyze_mirror_commonality.py:37`），而 `analyze_erd_decomposition` 依赖 `preprocess/moabb_bci2a.py` 与 `~/mne_data/MNE-bnci-data` 的 GDF 缓存。
- 即：`LOW/HIGH` 这行（`analyze_mirror_commonality.py:57`）或 ERD 模块的任一接口变化，会同时打断 7 个脚本；全部分片内脚本靠 `sys.path.insert(BASE/'analysis')` 扁平导入成立。

**6. `analyze_modification_effects.py` 硬编码 Windows 字体路径。**
- `analyze_modification_effects.py:28`：`for _f in ('/mnt/c/Windows/Fonts/simhei.ttf',)`。字体缺失时静默跳过（只影响 matplotlib 中文显示，不影响 json 读数）；属「硬编码 `/mnt/` 系路径」的第二处，但不在 `00_事实基线.md` 的断链初筛列表里（该初筛只扫 `results/<名字>`）。

**7. 两个 `analyze_` 前缀脚本实际会训练，与 AGENTS.md 的 `exp_` 约定不一致。**
- `analyze_domain_aug.py`（三臂 × 3 折留出被试，GPU ~5 min/模型）与 `analyze_holdout_probe.py`（8 训 1 测 × 3 设置 × 2 折）都调用 `build_matt_model` + 优化器并写 `pair_training` 式产物。
- `AGENTS.md`「目录角色」一节的判据写的是「`exp_` 前缀即『会训练的一次性实验』」；这两个文件前缀为 `analyze_`，但 `analysis/` 目录说明里又把它们列为「已判死的一次性训练实验」，两处表述互相不完全覆盖。
