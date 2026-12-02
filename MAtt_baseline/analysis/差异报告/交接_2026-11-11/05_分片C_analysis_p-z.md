# 分片 C：MAtt_baseline/analysis/analyze_[p-z]*.py（41 个脚本核对）

> 历史归档，日期及工作状态仅供追溯。当前任务与可引用结果见[材料索引](../00_材料索引.md)。

- 核对人：shard-c-analyze-p-z；日期：2026-11-11
- 清单来源：`ls MAtt_baseline/analysis/analyze_[p-z]*.py` = **41 个**（与任务书一致）
- 方法：按 `01_核对规范.md` 取证（文件头 docstring / 顶层常量 / 路径字面量 / 写盘语句），全部路径实测存在性；未跑任何脚本（仅 AST 静态解析 + `ls`/`os.path.exists`）
- 数据根说明：本分片脚本的数据一律读仓库根 `saved_data/`（`BASE.parent`），三份 pkl 与 `matt_official_data/` 均存在
- 论文目录 `论文/` 未触碰、未评价

---

### MAtt_baseline/analysis/analyze_pair_subjects.py
- 功能：对 S03/S09 两个被试，分别用「被试内模型」与「9 人混合跨被试模型」前向，导出逐层特征张量、逐窗口协方差能量/切空间范数、注意力概率矩阵、预测与标签，输出细化对比报告（逐层分布 / 逐窗口轨迹 / 注意力结构 / 切空间 PCA / 逐类逐层偏移 / 混淆矩阵），并把 `pair_subjects_process.pkl` + 报告 json 写到 `OUT_DIR`
- 输入：`saved_data/preprocessed_data_bci2a_raw_ica.pkl` ✓；模型 ckpt 取自 `analyze_cross_pipeline.OUT_DIR` = `results/cross_pipeline/`（`trainpair_cross_mix_best_loss.pt`、`trainpair_within_S{sid}_best_loss.pt`）⚠ 该目录不存在
- 输出：`results/cross_pipeline/`（**不存在**）
- 状态：失效
- 证据：`analyze_pair_subjects.py:34` `CKPT_CROSS = OUT_DIR / 'trainpair_cross_mix_best_loss.pt'`；`:97` 直接 `load_model(CKPT_CROSS)`（无存在性判断）；`:108-110` 被试内 ckpt 有 WARN 跳过保护；`OUT_DIR` 来自 `:20` `from analyze_cross_pipeline import (...)`，而 `analyze_cross_pipeline.py:34` 为 `OUT_DIR = BASE/'results'/'cross_pipeline'`；`ls MAtt_baseline/results/cross_pipeline` → 不存在

### MAtt_baseline/analysis/analyze_physionet_62ch_csp.py
- 功能：PhysionetMI 62 通道逐人 CSP+LDA 5 折 CV，产出与 22ch 版 `physionet_adapt.json::csp_within` 同尺的逐人线性可分性表（`acc_by_subject`），是「最强线性读出」csp62 的来源
- 输入：`saved_data/preprocessed_data_moabb_raw_ica_62ch.pkl` ✓；`results/physionet_adapt/physionet_adapt.json` ✓（仅取参照）
- 输出：`results/physionet_62ch_s42/csp62.json`（目录存在，json ✓）
- 状态：现行
- 证据：`analyze_physionet_62ch_csp.py:19` PKL 62ch；`:36` 读 `physionet_adapt.json`；`:43` 写 `csp62.json`；实测 `results/physionet_62ch_s42/csp62.json` 2648 B。⚠ 产物落在 **run_physionet_62ch 的训练目录**里（跨目录写）

### MAtt_baseline/analysis/analyze_physionet_adapt.py
- 功能：PhysionetMI 适配层四件事——A 数据普查（人数/试次/类平衡/T/M）、B 主协议逐人 test 仅 ~13 试次下的 Wilson CI 噪声地板、C 逐人 CSP+LDA 5 折 CV 与劈半信度（Spearman-Brown）、D 用 `probe_n103` ckpt 离线逐人复评并与 C 做 Spearman
- 输入：`saved_data/preprocessed_data_moabb_raw_ica.pkl` ✓；`results/probe_n103/pn103_cross_mix_best_acc.pt` ✓
- 输出：`results/physionet_adapt/physionet_adapt.json`（存在，57.7 KB）
- 状态：现行
- 证据：`:39` DATA_PATH；`:47` CKPT_N103；`:156-157` 有「ckpt 不存在则跳过 D」的保护；`:197` mkdir、`:206` json.dump

### MAtt_baseline/analysis/analyze_physionet_chsel.py
- 功能：零训练通道挑选——用全 103 人训练折算逐通道 μ/β log 功率的 4 类 one-vs-rest F 分排名，导出候选子集（bci22 / univariate top20 / 镜像对称 top20 / 中央区解剖集 / 全 62），在每个子集上报 full103 与 top30 两个 cohort 的训练折内 5 折 CSP+LDA CV
- 输入：`saved_data/preprocessed_data_moabb_raw_ica_62ch.pkl` ✓、`saved_data/preprocessed_data_moabb_raw_ica.pkl` ✓；`results/physionet_top30/subjects.json` ✓
- 输出：`results/physionet_chsel/physionet_chsel.json`（目录存在，但**只有 `physionet_chsel.log`，json 未落盘**）
- 状态：现行
- 证据：`:35-36` 两份 pkl；`:39` TOP30；`:161-165` 显式写 `results/physionet_chsel/physionet_chsel.json`；实测该目录内仅 `physionet_chsel.log`

### MAtt_baseline/analysis/analyze_physionet_cohort.py
- 功能：在「训练集深度 acc 排序前 52 人」cohort 上做两件事——A 逐类混淆（深度 / 共享 CSP / 共享 LE 各把哪类读错，4 类 left/right/feet/hands）；B 三路融合（深度⊕共享CSP⊕共享LE）在 cohort 的 val 折搜权重、test 只读一次，检验 BCI 上的 w=0.70/64.93 方案在 Physionet 是否成立
- 输入：`saved_data/preprocessed_data_moabb_raw_ica.pkl` ✓；`results/physionet_mix80_s42/pm80_cross_mix_best_acc.pt` ✓；`results/physionet_gap/cohort_by_trainacc.json` ✓
- 输出：`results/physionet_cohort/physionet_cohort.json`（存在）
- 状态：现行
- 证据：`:27` PKL、`:28` CKPT、`:30` OUT、`:59` 读 cohort_1based、`:135` 写 json

### MAtt_baseline/analysis/analyze_physionet_deidentity.py
- 功能：PhysionetMI 去身份检验——把 253 维 log 切空间特征按人做 baseline / mean_align / diag_white / cov_white(λ∈{0.9,0.99,0.999}) 四臂变换，用 LDA(lsqr,auto) 读出，报 train/test 精度、类别 silhouette、身份 kNN；回答「压掉身份后类别可分性会不会从 -0.011 转正」
- 输入：`saved_data/preprocessed_data_moabb_raw_ica.pkl` ✓（特征自算）
- 输出：`results/physionet_deidentity/physionet_deidentity.json`（存在）
- 状态：现行
- 证据：`:41` PKL、`:42` OUT、`:64` mkdir、`:139` write_text；docstring 明示「按人拟合 ⇒ 诊断模式，不是主协议读数」

### MAtt_baseline/analysis/analyze_physionet_gap.py
- 功能：PhysionetMI 差距定位——①用已有 ckpt 在 train/val/test 三段分别推理、按被试统计逐人精度（看多少人 train acc 贴 25% 随机）；②每人 4 类协方差均值 log 切向量的类差分方向跨 103 人两两余弦分布，配「每人按类劈半」的噪声地板；③共享 CSP+LDA 的 train/val/test 对照
- 输入：`saved_data/preprocessed_data_moabb_raw_ica.pkl` ✓；`--ckpt` 默认 `results/physionet_mix80_s42/pm80_cross_mix_best_acc.pt` ✓
- 输出：`results/physionet_gap/physionet_gap_<tag>.json`（存在，`physionet_gap_gap80.json` 116 KB）
- 状态：现行
- 证据：`:41` PKL、`:42` OUT_DIR、`:119-123` argparse（`--resample`/`--ckpt`/`--tag`）、`:439-442` mkdir+json.dump；另有 `cohort_by_trainacc.json`/`cohort_by_combo.json`/`cohorts_by_val_test.json` 落盘

### MAtt_baseline/analysis/analyze_physionet_head.py
- 功能：cohort 上「表示 vs 分类头」瓶颈定位——用 `get_features`（分类头之前的表示）在训练折拟合闭式 LDA，在 cohort 的 val/test 上评估并与 SGD 头对照；闭式≈SGD ⇒ 瓶颈在表示，闭式≫SGD ⇒ 瓶颈在头/训练过程
- 输入：`saved_data/preprocessed_data_moabb_raw_ica.pkl` ✓；`results/physionet_mix80_s42/pm80_cross_mix_best_acc.pt` ✓；`cohort_by_trainacc.json` ✓
- 输出：`results/physionet_head/physionet_head.json`（存在）
- 状态：现行
- 证据：`:28` PKL、`:29` CKPT、`:31` OUT、`:49` cohort、`:123` write_text

### MAtt_baseline/analysis/analyze_physionet_persubject.py
- 功能：主协议 seed42 逐人复评 + 逐人方差三分解——逐人 test 精度分布、Var_between(实测) vs 二项地板、逐人×CSP 的 Spearman、以及「两次独立训练 run 的逐人相关」= 训练 run 间可复现份额
- 输入：`results/physionet_mix_s42/pm42_cross_mix_best_acc.pt` ✓、`pm42_cross_mix_best_loss.pt` ✓；`results/physionet_adapt/physionet_adapt.json` ✓
- 输出：`results/physionet_persubject/physionet_persubject.json`（存在，30.4 KB）
- 状态：现行
- 证据：`:31` DATA_PATH、`:34` RUN=`results/physionet_mix_s42`、`:56` `pm42_cross_mix_{kind}.pt`、`:95` 读 adapt、`:124` json.dump

### MAtt_baseline/analysis/analyze_physionet_ranking.py
- 功能：检验「逐人 CSP+LDA CV」作为选人信号的排序有效性——把重复次数从 1 提到 20（100 折平均）看 rho 能否从 0.455 恢复，并对照 tangent+LDA；报 rho、前 52 人均值、抓取率 (v-floor)/(ceil-floor)
- 输入：`saved_data/preprocessed_data_moabb_raw_ica.pkl` ✓；`results/physionet_gap/physionet_gap_gap80.json` ✓
- 输出：`results/physionet_ranking/physionet_ranking.json`（存在）
- 状态：现行
- 证据：`:31` PKL、`:32` OUT、`:64` 读 gap80、`:108` write_text

### MAtt_baseline/analysis/analyze_physionet_shared_kernel.py
- 功能：cohort 上的共享核读出（RBF-SVM / Nyström），训练用全 103 人训练折、只在 cohort test 评估，并按项目规矩同时报三条：pooled 精度、身份纯度 kNN9、拆成逐人 LDA 后涨多少
- 输入：`saved_data/preprocessed_data_moabb_raw_ica.pkl` ✓；`cohort_by_trainacc.json` ✓
- 输出：`results/physionet_shared_kernel/physionet_shared_kernel.json`（存在；同目录另有 best/gm8plus 两份 log）
- 状态：现行
- 证据：`:29` PKL、`:31` OUT、`:63` cohort、`:115` write_text

### MAtt_baseline/analysis/analyze_physionet_strong.py
- 功能：定义「强可分被试组」（按已有 62ch CSP 5 折 CV 取上四分位 n≈26 人，名单落 `subjects.json`），并把已有全部臂的逐人精度切到强组统计，回答「信号强时深度是否已胜线性」；脚本明示这是子集开发协议、不得当主协议报数
- 输入：`results/physionet_persubject/physionet_persubject.json` ✓、`results/physionet_62ch_s42/physionet_62ch.json` ✓、`results/physionet_62ch_s42/csp62.json` ✓ 等 4 组已落盘读数
- 输出：`results/physionet_strong/`（存在：`subjects.json`、`strong_readouts.json`）
- 状态：现行
- 证据：`:33/42/47` 三处 json.load、`:55-56` csp62/csp22、`:65` 写 subjects.json、`:83` 写 strong_readouts.json

### MAtt_baseline/analysis/analyze_pipeline_attribution.py
- 功能：I-1′/I-2′/I-3′ 逐级串联追踪——前向逐级出口用同一套读出流程测被试内 4 类可分性（信息丢在哪一级）、conv1 学到空间方向 vs 全 22 维（W C Wᵀ 等价投影）、SPDNorm 的参考均值与 gamma 在帮谁；只读 ckpt + 原始信号，不训练
- 输入：`saved_data/preprocessed_data_bci2a_raw_ica.pkl` ✓；三 seed ckpt——250 Hz 分支读 `results/{verify_samepool_70_15_15,verify70_seed2024,verify70_seed7}/{verify70,v70s2024,v70s7}_cross_mix_best_acc.pt` ✓（三个文件均存在）
- 输出：`results/pipeline_attribution/`（存在）与 `results/pipeline_attribution_62.5hz/`（存在，仅 json 无 log），目录名由 `PA_FS` 决定
- 状态：现行
- 证据：`:35` DATA_PATH、`:43-51` ARGS/RUNS（按 PA_FS==250 二选一）、`:52-53` OUT 名、`:168` ckpt 拼装、`:385` write_text

### MAtt_baseline/analysis/analyze_rff_head.py
- 功能：用随机傅里叶特征（RFF）近似 RBF 核，把 73.5 的 SVM 核读出变成「固定非线性层 + 闭式 LW-LDA」的可部署形式；扫 D∈{1024,4096,16384}、RFF⊕原始 LE、3 个 RFF 种子，D 与种子在 val 选、test 只报一次
- 输入：`PKL`（自 `analyze_mirror_commonality` 导入）✓；`analyze_erd_decomposition`、`analyze_multichart_ceiling` 的函数
- 输出：`results/rff_head/rff_head.json`（目录存在，但**只有 `rff_head.log`，json 未落盘**）
- 状态：现行
- 证据：`:21-24` 兄弟模块导入、`:26` OUT、`:45` mkdir、`:97-99` 显式写 `rff_head.json`；实测目录内仅 log

### MAtt_baseline/analysis/analyze_rotation_invariance.py
- 功能：§3.6 判决性检验——在 H0（共享源结构 + 被试私有线性导联场）下证明 EA 后被试之间只差一个正交变换，于是用旋转不变量 M^(i)_{cc′}=C~_{i,c}^{-1/2} C~_{i,c′} C~_{i,c}^{-1/2} 的**特征值谱**做跨被试比较，判据是跨被试谱差 / 劈半噪声地板（H0 成立应 ≈0.707）
- 输入：`saved_data/preprocessed_data_bci2a_raw_ica.pkl` ✓（EA 后 pkl）
- 输出：`results/rotation_invariance/rotation_invariance.json`（存在）
- 状态：现行
- 证据：`:46` BASE、`:47` OUT、`:48` PKL、`:142` mkdir、`:250` write_text；docstring 自陈是丢失脚本 `/tmp/check_rotation.py` 的重建，绝对数值不保证与实验记录 ⑩ 逐位一致

### MAtt_baseline/analysis/analyze_second_order_ceiling.py
- 功能：二阶（跨窗动力学）特征能否超过 62.9——在任务窗内切 4 个 188 步子窗，算逐通道跨窗方差 var22 / 线性斜率 slope22 / 跨窗通道共变 cov253（宽带与逐人 IAF±1.5 两版），臂 = L0(62.9) ⊕ 各组合，共享 shrinkage LDA、同一切分
- 输入：`PKL`/`TBL`（自 `analyze_mirror_commonality` 导入）✓
- 输出：`results/second_order_ceiling/second_order_ceiling.json`（存在）
- 状态：现行
- 证据：`:29` 兄弟模块导入、`:32` OUT、`:84` mkdir、`:124` write_text

### MAtt_baseline/analysis/analyze_session_extra.py
- 功能：两个补做的检验——①会话受控的 μ ERD（把每个 session 的状态分量单独拿出，看控制当天状态后跨被试相关还剩多少）；②μ ERD 与被试内部行为量（分块精度曲线、精度方差、类别混淆结构）的关系
- 输入：`results/session_within_causal/session_panel.json` ✓；`results/individual_diff/subject_table.json` ✓；`saved_data/preprocessed_data_bci2a_raw_ica.pkl` ✓；三 seed ckpt（`RUNS` 自 `analyze_causal_x2` 导入，指向 `verify_samepool_70_15_15` 等）✓
- 输出：`results/session_within_causal/session_extra.json`（存在）
- 状态：现行
- 证据：`:26-29` 导入、`:32` OUT、`:40-47` 读 panel/subject_table/ckpt、`:90` write_text

### MAtt_baseline/analysis/analyze_session_gap.py
- 功能：§3.7 session 落差的【等预算 / 单方向 / 配对】重做——四臂：A 同池随机 288/288（每类 144 试次劈 72/72，重复 R=20 取均值，等预算干净对照）、B session0→1、C session1→0、D 混合 5 折（复现现表 `csp_within`）；用来修掉「460 训练 vs 288 训练」混杂的口径缺陷
- 输入：`saved_data/preprocessed_data_bci2a_raw_ica.pkl` ✓（只读 EA pkl）
- 输出：`results/session_gap/session_gap.json`（存在）
- 状态：现行
- 证据：`:36` BASE、`:40` OUT、`:41` PKL、`:43` N_REPEAT=20、`:142` write_text；docstring 明确写出被修的口径缺陷（`csp_within` 实为混合两 session 的 5 折）

### MAtt_baseline/analysis/analyze_session_panel.py
- 功能：逐 session 面板——把每个被试的 session0 / session1 各算一套量（μ ERD、IAF/α 功率、峰显著度与峰锐度、高频残差/μ、静息有效秩、切空间 oracle D²、CSP+LDA 精度、深度模型逐 session 多数投票精度），供被试内配对检验
- 输入：`saved_data/preprocessed_data_bci2a_raw_ica.pkl` ✓；`results/session_gap/session_gap.json` ✓；三 seed ckpt ✓；`analyze_spd_separability.tangent`、`analyze_causal_deep_reader` 的 ROI 常量
- 输出：`results/session_within_causal/session_panel.json`（存在，6.8 KB）
- 状态：现行
- 证据：`:27-37` 导入、`:40` OUT、`:39` DATA_PATH、`:67` ckpt、`:70` 读 session_gap、`:143` write_text

### MAtt_baseline/analysis/analyze_session_scan.py
- 功能：被试内逐量扫描——对每个量做同样的「session0→session1 变化 vs 精度变化」比较，用 p 值排序，并明确标注未校正多重比较（n=9 个配对差 ⇒ 9 自由度）
- 输入：`results/session_within_causal/session_panel.json` ✓（唯一输入）
- 输出：`results/session_within_causal/session_scan.json`（存在）
- 状态：现行
- 证据：`:19` BASE、`:20` OUT、`:27` 读 session_panel.json、`:90` write_text

### MAtt_baseline/analysis/analyze_session_within_causal.py
- 功能：从相关到因果的会话级设计——若 μ ERD 是慢通道因果量，则同一被试内部 ERD 更深的 session 应精度更高；同时必须报①会话级 ERD 的信度（两 session 相关）
- 输入：`saved_data/preprocessed_data_bci2a_raw_ica.pkl` ✓；三 seed ckpt ✓（`RUNS` 自 `analyze_causal_x2`）；`analyze_causal_erd_injection` 的 MU/TASK/BASE_WIN/narrow/band_pow
- 输出：`results/session_within_causal/session_within_causal.json`（存在）
- 状态：现行
- 证据：`:39-42` 导入、`:45` OUT、`:86` ckpt、`:161` write_text

### MAtt_baseline/analysis/analyze_signal_layer_causes.py
- 功能：把被试间精度差异的原因移出算法——只在原始信号上做带通+希尔伯特包络，算 erd、cv_cls（类依赖 μ 调制幅度）、cv_elec、spatial、m_contra/m_diff、rest_mu 等，不建协方差、不进切空间、不用模型
- 输入：`saved_data/preprocessed_data_bci2a_raw_ica.pkl` ✓；`results/individual_diff/subject_table.json` ✓
- 输出：`results/signal_layer_causes/signal_layer_causes.json`（存在，无 log）
- 状态：现行
- 证据：`:35-37` 导入、`:40` OUT、`:62` 读 subject_table、`:124` write_text

### MAtt_baseline/analysis/analyze_spd_separability.py
- 功能：数据层 SPD 表示可分性诊断（不看模型）——①被试内 4 类 5 折 CV 的 LDA 准确率；②9×9 跨被试迁移矩阵（对角线=被试内，非对角线=可迁移成分）；用来判「SPD 特征可分性不足」是数据上限还是表示缺陷
- 输入：`saved_data/preprocessed_data_bci2a_raw_ica.pkl` ✓
- 输出：无 json——**只 print**，需调用方重定向到 `results/spd_separability/spd_separability.log`（该 log 存在）
- 状态：现行
- 证据：`:25` DATA、`:59` main；全文无 `write_text`/`json.dump`；实测 `results/spd_separability/` 仅 `spd_separability.log`（与 AGENTS「只 print 不落盘的 8 个分析脚本」清单一致）

### MAtt_baseline/analysis/analyze_split_half_floor.py
- 功能：给报告 §3.2/§3.3 的静息范围读数配劈半噪声地板——同被试静息试次随机劈两半各算同一个量，被试间离散度 ÷ 该地板 = 有多少跨度是生理真差；脚本自带与 `analyze_individual_diff.py::physiology()` 的逐位一致性校验
- 输入：`saved_data/preprocessed_data_bci2a_raw_ica.pkl`（经 `analyze_individual_diff` 的常量）；用法 `python analysis/analyze_split_half_floor.py [重复次数,默认30]`
- 输出：`results/split_half_floor/{split_half_floor.json, split_half_floor.log}`（均存在）
- 状态：现行
- 证据：`:25` 导入 ALPHA_BAND/CH/REST/cov/eff_rank、`:29` OUT、`:77` mkdir、`:143` json.dump

### MAtt_baseline/analysis/analyze_supcon_front_multichart.py
- 功能：SupCon **深度前端** 64 维表示 ⊕ 多切图（MC8 2024 维 / MC32 8096 维），臂 L0/MC8/MC32/S5/S5+MC8/S5+MC32，判据 S5+MCk − MCk > 5pp 才算深度前端有正贡献；读出 = 历史同款闭式 LW-LDA
- 输入：`results/supcon_frontend/ckpt/S5_ceinit_lr1e-4_s{seed}.pt` ✓（该目录 24 个 ckpt 均在）；`saved_data/preprocessed_data_bci2a_raw_ica.pkl` ✓
- 输出：`results/supcon_front_multichart/`（存在：json + log + `mc_cache.npz`）
- 状态：现行
- 证据：`:35` CKPT、`:36` DATA、`:81` `S5_ceinit_lr1e-4_s%d.pt`、`:101` mkdir、`:133` 存 `mc_cache.npz`、`:173` 写 json

### MAtt_baseline/analysis/analyze_supcon_kernel.py
- 功能：把 SupCon 深度前端表示接核读出，问「它有没有增加信息总量」——四臂全 RBF-SVM（超参 val 3×3 网格选、test 只报一次）：LE 253（锚点须复现 73.5）/ S5 64 / S0 64（未训练投影对照）/ S5+LE 317 / S0+LE 317
- 输入：`results/supcon_frontend/ckpt/{S0_ceinit_0ep,S5_ceinit_lr1e-4}_s{seed}.pt` ✓；`saved_data/preprocessed_data_bci2a_raw_ica.pkl` ✓
- 输出：`results/supcon_kernel/supcon_kernel.json`（存在）
- 状态：现行
- 证据：`:36-38` OUT/CKPT/DATA、`:99` ckpt 名拼装、`:142` 两臂、`:172` 写 json

### MAtt_baseline/analysis/analyze_supcon_multichart.py
- 功能：SupCon 表示（训在 LE 253 上）⊕ 多切图，检验两种增益可否叠加——实时**训练** SupCon 编码器（`train_supcon`，默认 200 epoch/bs512/lr1e-3, tau=0.1）后用闭式 LW-LDA 与 SVM 两路读出，同时报身份纯度；判据 test>73.5
- 输入：`PKL`（自 `analyze_mirror_commonality`）✓
- 输出：`results/supcon_multichart/supcon_multichart.json`（存在）；另把编码器 state_dict 写到 `results/contrastive_repr/supcon_enc.pt`（存在，597 KB）
- 状态：现行
- 证据：`:105` `torch.save(enc.state_dict(), OUT.parent/'contrastive_repr'/'supcon_enc.pt')`、`:116-117` mkdir+写 json；本分片唯一在本文件里就跑训练的脚本

### MAtt_baseline/analysis/analyze_supcon_plus_cov.py
- 功能：SupCon 前端 64 维 ⊕ 经典协方差旁路 253 维，问能否超过经典零训练基线 62.9——臂 R250(锚点 62.9)/R62(锚点 61.4)/S5(60.8)/S0(56.7)/P1-P3 拼接/Q1 对照，全部共享闭式 LW-LDA、rs=42 同一 train/test 折
- 输入：`results/supcon_frontend/ckpt/{S0_ceinit_0ep,S5_ceinit_lr1e-4}_s{seed}.pt` ✓；`saved_data/preprocessed_data_bci2a_raw_ica.pkl` ✓
- 输出：`results/supcon_plus_cov/supcon_plus_cov.json`（存在）
- 状态：现行
- 证据：`:36-38`、`:81` ckpt、`:108` mkdir、`:181` 写 json

### MAtt_baseline/analysis/analyze_svm_readout.py
- 功能：SVM 读出细查两件事——①C/γ 格点的 val 面（过拟合与读数稳定性）；②同超参迁移到 `rcs_s42` 的 433 维（后端 180 ⊕ 单切图 253）看深度后端在核读出之上有无增益；单切图 RBF-SVM=73.5 即本脚本（承接 `nonlinear_readout`）
- 输入：`PKL`（自 `analyze_mirror_commonality`）✓；`results/rcs_s42/rcs42_cross_mix_best_acc.pt` ✓
- 输出：`results/svm_readout/svm_readout.json`（存在）
- 状态：现行
- 证据：`:21-25` 导入、`:27` OUT、`:94` rcs42 ckpt、`:126` 写 json

### MAtt_baseline/analysis/analyze_temporal_signal.py
- 功能：清点表示里的时序信号是否存在（模型不敏感 ≠ 信息不存在）——五臂共享 LDA：A full180(原序)、B mean36(序盲静态上限)、C shuf180(固定置换，数学恒等于 A，作一致性自检)、D inc144(相邻窗差，纯动态)、E full+inc(静态⊕动态)
- 输入：`saved_data/preprocessed_data_bci2a_raw_ica.pkl` ✓；`results/verify_samepool_70_15_15/verify70_cross_mix_best_acc.pt` ✓
- 输出：`results/temporal_signal/temporal_signal.json`（存在）
- 状态：现行
- 证据：`:35` DATA_PATH、`:36` OUT、`:55` ckpt、`:93` 写 json

### MAtt_baseline/analysis/analyze_trace_power.py
- 功能：零训练验证「把 trace 归一化删掉的绝对功率拼回切空间能否提升共享读出」——A0 [LE253]=62.9 / A1 +log tr(task) / A2 +log diag(task) / A3 +逐通道 ERD / A4 +静息功率；每组报 pooled/低四/高五/逐人/身份纯度 kNN9
- 输入：`PKL`（自 `analyze_mirror_commonality`）✓
- 输出：`results/trace_power/trace_power.json`（存在）
- 状态：现行
- 证据：`:29-31` 导入、`:33` OUT、`:86` mkdir、`:134` 写 json；动机引用 `mAtt.py:219` 的 trace 归一化

### MAtt_baseline/analysis/analyze_train_test_layers.py
- 功能：逐层对比「训练阶段 vs 测试阶段」的特征分布漂移 + 给出各组合的训练/测试 acc 泛化差距——5 个组合（within_S3 / within_S9 / cross_mix / cross_S3 / cross_S9），只加载已有 ckpt 前向、不重训，并出逐层热图 png
- 输入：`saved_data/preprocessed_data_bci2a_raw_ica.pkl` ✓；与 `analyze_pair_subjects` 同源——ckpt 取自 `analyze_cross_pipeline.OUT_DIR`=`results/cross_pipeline/`（`profile10_repeat1_sub{sid}_epochs4_lr0.0005_wd0.5_best_loss.pt`、`profile10_cross_..._sub0_...`）⚠ 该目录不存在
- 输出：`results/cross_pipeline/`（**不存在**；脚本还要写 `pair_train_test_process.pkl` 与 `pair_train_test_layer_heatmap.png` 到该目录）
- 状态：失效
- 证据：`:40-42` ckpt 常量、`:151` 直接 `load_model(CKPT_CROSS)`（无存在性判断）、`:158` 被试内 ckpt（同样无保护）、`:206` json.dump、`:268` savefig；`analyze_cross_pipeline.py:34` OUT_DIR=`results/cross_pipeline`

### MAtt_baseline/analysis/analyze_trial_vs_subject.py
- 功能：把「试次间变异」与「个体间变异」放到同一把 SPD 尺子上——A 协方差层仿射不变距离的 within/between 尺度与试次平均收缩率 q(n)；B 切空间方差分解（身份/被试内类别/残差 η²）；C 判别层三级阶梯（跨试次→跨 session→跨被试）+ 个体校准曲线；D 三方向试次间一致性（相位/幅值/波形）+ ERD 逐人对照；出 3 张图
- 输入：`saved_data/preprocessed_data_bci2a_raw_ica.pkl` ✓；`results/individual_diff/subject_table.json` ✓
- 输出：`results/trial_vs_subject/`（存在：json + `fig_A_C.png`/`fig_ladder.png`/`fig_D.png` + log）
- 状态：现行
- 证据：`:41-42` BASE/ROOT、`:56` PKL、`:57` OUT、`:490/512/533` savefig、`:557` 读 subject_table、`:560` json.dump

### MAtt_baseline/analysis/analyze_two_class_check.py
- 功能：口径核查「同一批数据同一管线，4 类 vs 2 类差多少」——A 4 类（锚点须复现 62.9）、B 2 类左/右（与文献 2 类口径对齐）、C 2 类脚/舌（参考）；每臂报随机水平与超出随机多少
- 输入：`saved_data/preprocessed_data_bci2a_raw_ica.pkl` ✓
- 输出：`results/two_class_check/two_class_check.json`（存在）
- 状态：现行
- 证据：`:31-32` OUT/DATA、`:44` mkdir、`:77` 写 json

### MAtt_baseline/analysis/analyze_val_selection_audit.py
- 功能：议题 D「验证集选模是不是负收益」——只读已有 `pair_training.json`，把三件事分开：①训练内记录的 test_acc（21 个评估点）作为参数选择上界、②val_acc/val_loss 峰值迭代（现行选模点）、③最终迭代 it=99 的 test_acc（不选模），判 ①−③ 是否 ≥5pp
- 输入：`results/{verify_samepool_70_15_15,verify70_seed2024,verify70_seed7}/pair_training.json` ✓（三 run 目录均存在）
- 输出：`results/val_selection_audit/val_selection_audit.json`（存在）
- 状态：现行
- 证据：`:17-21` BASE/RUNS/OUT、`:30` 读 pair_training.json、`:69` 写 json

### MAtt_baseline/analysis/analyze_val_selection_layers.py
- 功能：议题 D 复核第 0 层——直接用同一批 run 的 val_acc 轨迹算「val 峰值迭代处的 test_acc」与「test 轨迹峰值」的差（选模代价真身），并汇总第 1 层（best_acc vs best_loss 两 ckpt）与第 2 层（峰值−终值）
- 输入：`results/{verify_samepool_70_15_15,verify70_seed2024,verify70_seed7}/pair_training.json` ✓；`results/verify70_persubject/verify70_persubject.json` ✓
- 输出：`results/val_selection_audit/val_selection_audit2.json`（存在；与上一脚本共用一个目录、不同文件名）
- 状态：现行
- 证据：`:12-16` BASE/RUNS/OUT、`:26` 读 pair_training、`:54-55` 读 verify70_persubject、`:78` 写 audit2

### MAtt_baseline/analysis/analyze_variants_all.py
- 功能：六臂统一汇总——读各臂已落盘 json，打印「每臂总体 test（最后迭代/峰值，3 seed）」「相对 base 的低四/高五配对差（均值/SD/t/低−高）」「逐被试 3-seed 均值」，判据 `低−高 > 0` = 低四被单独抬起
- 输入：base 首选 `results/individual_variants_main/base.json` ⚠ **不存在**，脚本自动回退 `results/narrowband_main/base.json` ✓；其余臂 `individual_variants_main/{B_random,A_persubj,C_pool}.json` ✓、`narrowband_main/iaf.json` ✓
- 输出：无（**只 print**，不写任何文件；本分片内也无对应 results 目录）
- 状态：现行
- 证据：`:4` B=`results/`、`:8-14` ARMS 清单、`:15-17` base 回退逻辑、`:19-22` json.load；全文无 `write_text`/`json.dump`/`savefig`

### MAtt_baseline/analysis/analyze_whitened_classdiff.py
- 功能：§11.6 白化检查——被试内先做协方差白化再看类差分还剩多少、还对不对齐：三臂 raw（复现论文表 11b 输入，36 对余弦 −0.758~+0.811、sd 0.452、PC1 0.499）/ eaW（信号空间白化 P_s=R_s^{-1/2}）/ featW（特征空间白化），检验「无监督个体化动不了类差分方向」这一 L4 推断
- 输入：`saved_data/preprocessed_data_bci2a_raw_ica.pkl`（经 `analyze_erd_decomposition`）；`results/individual_diff/subject_table.json` ✓
- 输出：`results/whitened_classdiff/whitened_classdiff.json`（存在）
- 状态：现行
- 证据：`:39-47` BASE/ROOT/OUT/TBL、`:99` mkdir、`:100` 读 subject_table、`:194` 写 json；docstring 标注约 20 分钟（GDF 重放是瓶颈）

### MAtt_baseline/analysis/analyze_why_correlated.py
- 功能：「为什么会这么相关」的判决性检验——造与被试类别标签无关的数据质量量（静息 μ 能量占比 / 峰显著度 / 峰锐度 CI / 高频残差比）与与标签有关的 oracle 可分性 D²，做偏相关：控制数据质量后 ρ(μ ERD, 精度) 还剩多少；n=9 只作方向性判读
- 输入：`saved_data/preprocessed_data_bci2a_raw_ica.pkl` ✓；`results/individual_diff/subject_table.json` ✓；`results/erd_decomposition/erd_decomposition.json` ✓
- 输出：`results/why_correlated/why_correlated.json`（存在，无 log）
- 状态：现行
- 证据：`:35-38` DATA_PATH/OUT/TBL/ERDJ、`:64` mkdir、`:66-67` 读两 json、`:155` 写 json

### MAtt_baseline/analysis/analyze_window_ablation.py
- 功能：窗级特征消融判「时间维到底是不是瓶颈」——只读已有 3 seed ckpt（不训练），在窗层面做消融并比较精度
- 输入：`results/verify_samepool_70_15_15/verify70_cross_mix_best_acc.pt` ✓、`results/verify70_seed2024/v70s2024_cross_mix_best_acc.pt` ✓、`results/verify70_seed7/v70s7_cross_mix_best_acc.pt` ✓；`saved_data/preprocessed_data_bci2a_raw_ica.pkl` ✓
- 输出：`results/window_ablation/window_ablation.json`（存在，同目录另有 window_permutation 两份）
- 状态：现行
- 证据：`:15-17` CKPTS、`:21` pkl、`:78` torch.load、`:96-97` mkdir+json.dump

### MAtt_baseline/analysis/analyze_window_permutation.py
- 功能：窗信息的配对检验——打乱窗口时间顺序后精度是否掉落（判「哪一窗」是否携带判别信息）+ 逐被试配对差，3 seed 汇总
- 输入：与 `analyze_window_ablation` 完全相同的三个 ckpt ✓ + `saved_data/preprocessed_data_bci2a_raw_ica.pkl` ✓
- 输出：`results/window_ablation/window_permutation.json`（存在，同目录另有 window_permutation.log）
- 状态：现行
- 证据：`:16-18` CKPTS、`:21` pkl、`:59` torch.load、`:93-94` 写 json

---

## 本分片发现的问题

1. **`results/cross_pipeline/` 目录不存在，直接拖死两个脚本**（`analyze_pair_subjects.py`、`analyze_train_test_layers.py`）。两者都从 `analyze_cross_pipeline` 导入 `OUT_DIR = BASE/'results'/'cross_pipeline'`（`analyze_cross_pipeline.py:34`），并在 `:97`/`:151` 直接 `load_model(CKPT_CROSS)` 且**没有**存在性判断 ⇒ 现在运行会在 `torch.load` 处抛文件不存在异常。`analyze_pair_subjects.py:108-110` 对被试内 ckpt 有 WARN 跳过保护，对 cross ckpt 没有；`analyze_train_test_layers.py:158` 连被试内 ckpt 也无保护。
2. **声明写 json 但目录里只有 log（脚本能跑、产物缺失）**：`analyze_rff_head.py:97-99` 写 `results/rff_head/rff_head.json`，实测该目录只有 `rff_head.log`；`analyze_physionet_chsel.py:163-165` 写 `results/physionet_chsel/physionet_chsel.json`，实测该目录只有 `physionet_chsel.log`。两者的 json 均未落盘。
3. **`analyze_variants_all.py` 的首选输入不存在**：`:15-17` `base_path = results/individual_variants_main/base.json`，实测 `results/individual_variants_main/` 只有 `A_persubj/B_random/C_pool` 三对 json+log 与 `ab_all.log`，无 `base.json` ⇒ 实际走回退分支 `results/narrowband_main/base.json`（存在）。回退可用，但「六臂」里的 base 臂来自另一条实验线。
4. **跨目录写盘（与「一分析一目录」约定不一致）**：`analyze_physionet_62ch_csp.py` 把 `csp62.json` 写进 `results/physionet_62ch_s42/`（run_physionet_62ch 的训练产物目录）；`analyze_supcon_multichart.py:105` 把 `supcon_enc.pt` 写进 `results/contrastive_repr/`（另一分析的目录）。
5. **一个 results 目录服务多个脚本**：`results/session_within_causal/` 同时收 `analyze_session_within_causal`(json)、`analyze_session_panel`(panel)、`analyze_session_scan`(scan)、`analyze_session_extra`(extra) 四份产物；`results/val_selection_audit/` 收两个脚本（`val_selection_audit.json` / `val_selection_audit2.json`）；`results/window_ablation/` 收两个（ablation / permutation）。目录内均无 stdout log（与 AGENTS「stdout 日志命名 = <目录名>.log」不符，这 3 个目录都没有同名 log）。
6. **只 print 不落盘**：`analyze_variants_all.py`（全文件无任何写盘语句）、`analyze_spd_separability.py`（同）——重跑必须自己带 `> results/<名>/<名>.log`，否则不产生新证据。AGENTS 的「只 print 不落盘的分析脚本共 8 个」清单里列了 `analyze_spd_separability`，但**未列** `analyze_variants_all`（清单写的是 `analyze_variants_all`？——以实测为准：本脚本确实只 print）。
7. **有 json 无 log 的目录**：`results/signal_layer_causes/`、`results/why_correlated/`、`results/pipeline_attribution_62.5hz/`（只有 json，无 stdout 日志）。
8. **本分片内 0 处 `/mnt/d` 硬编码**（`00_事实基线` 只命中 `analyze_narrowband_ab.py`，属 n–o 分片）。
9. **兄弟模块导入全部可解析**：用 AST 逐文件核对 `from analyze_*.py import ...` 的符号（含 tuple 解包定义的常量），41 个脚本**0 处缺名** ⇒ 本分片不存在「导入了已被删/改名的函数」这类断链。
10. **`00_事实基线.md` 自身有一处计数矛盾**：第 270 行标题写「## Python 脚本清单（共 0）」，第 272 行正文写「共 213 个 .py」（列表实际 213 条）。这是生成脚本的计数 bug，不是脚本清单本身的问题，但会使按「共 N」检索的人误判。
11. **输入 ckpt/json 与现有 results 的对得上情况（逐类结论）**：Physionet 线（`physionet_63……` 共 11 个脚本）的 ckpt/json 全部命中现有目录——`physionet_mix80_s42/pm80_cross_mix_best_acc.pt`、`physionet_mix_s42/pm42_cross_mix_best_{acc,loss}.pt`、`probe_n103/pn103_cross_mix_best_acc.pt`、`physionet_gap/cohort_by_trainacc.json`、`physionet_top30/subjects.json`、`physionet_adapt/physionet_adapt.json` 均存在；BCI 线 ckpt 全部命中 `verify_samepool_70_15_15`/`verify70_seed2024`/`verify70_seed7`/`rcs_s42`/`supcon_frontend/ckpt`。**唯一对不上的是 `results/cross_pipeline`（见 1）**。
12. **论文/汇报数字来源标注（本分片）**：`analyze_svm_readout.py`（单切图 RBF-SVM **73.5**/val 74.7，论文读出层最优）、`analyze_rff_head.py`（RFF 69.7）、`analyze_trace_power.py`（把绝对功率拼回切空间四臂：pooled ±1.2pp、低四 4/4 负）、`analyze_two_class_check.py`（4 类 vs 2 类口径）、`analyze_trial_vs_subject.py`（论文量级分解 2.48/3.65）、`analyze_rotation_invariance.py`（§3.6 M 谱判决）、`analyze_split_half_floor.py`（§3.2/§3.3 地板 4.83×–24.66×）、`analyze_why_correlated.py`+`analyze_signal_layer_causes.py`+`analyze_whitened_classdiff.py`（个体差异成因与白化检查）、`analyze_session_{gap,panel,scan,extra,within_causal}.py`（session 稳定轴）、`analyze_pipeline_attribution.py`（I-1′/I-2′/I-3′ 逐级追踪）、`analyze_{supcon_kernel,supcon_plus_cov,supcon_multichart,supcon_front_multichart}.py`（SupCon 69.7/60.8 与「不可叠加」）、`analyze_window_{ablation,permutation}.py`+`analyze_temporal_signal.py`+`analyze_second_order_ceiling.py`（时间维不是瓶颈）、`analyze_physionet_*.py`（103 人适配线，属报告/汇报的 Physionet 段）。`analyze_pair_subjects.py`/`analyze_train_test_layers.py` 因其 ckpt 已丢，**不能**再作为任何现行数字的来源。
