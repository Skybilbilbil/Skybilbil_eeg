# 分片 D 核对：`MAtt_baseline/analysis/exp_*.py`（48 个）

> 历史归档，日期及工作状态仅供追溯。当前任务与可引用结果见[材料索引](../00_材料索引.md)。

> 核对方法照 `01_核对规范.md`：读文件头 docstring + 顶层常量，grep `OUT=/od=/results/`、`json.dump`、`torch.save`、`argparse`、`def main`，再用 `ls` 实测输入/输出路径。
> 只读代码与数据，未修改任何文件、未跑训练。关键读数取自 `results/<目录>/*.json` 的现有值，**未重算**。
> `exp_` 前缀 = 会训练的一次性实验（按 `AGENTS.md` 的目录角色定义），故多数状态为「一次性」；产物缺失或路径对不上者标「失效」。

---

### MAtt_baseline/analysis/exp_arch_sweep.py
- 功能：固定模型代码、只改构造参数，每臂训练一次，扫「E2R 窗数 4/6/8」与「注意力输出维 d_attn_out」（跨 session、官方 BCIC_S0X + 逐被试 EA、MixOptimizer、60 epoch、seed 42），落 pooled/低四/高五/逐人 + 参数量。读数：4 窗 d=8 56.13、d=10 58.33、d=14 59.34（低四/高五随之 44.9/65.1、48.6/66.1、48.1/68.3）
- 输入：`saved_data/matt_official_data/data/BCICIV_2a_mat`（存在）；`preprocess/alignment.py`、`utils/functions.build_matt_model`
- 输出：results/arch_sweep/（存在：`arch_sweep_d.json` + `arch_sweep.log`/`arch_sweep_d.log`）
- 状态：一次性
- 证据：`exp_arch_sweep.py:33` OUT、`:123-129` main/写 json；`results/arch_sweep/arch_sweep_d.json` 读数

### MAtt_baseline/analysis/exp_attn_score.py
- 功能：只换流形注意力的打分函数三臂——orig `1/(1+log(1+d²))` / 负距离 `-d²` / 温度 `-d²/20`，检验"原文打分把注意力冻成均匀分布"。读数：orig 60.22（基线，取自 exp_multiscale_e2r）、负距离 50.66、温度 59.61；`attn_entropy` 负距离 0.304 / 温度 0.980（均匀=1）⇒ 原文打分确实接近均匀
- 输入：官方 `BCICIV_2a_mat`（存在）
- 输出：results/attn_score/（存在：`attn_score.json`、`attn_score.log`）
- 状态：一次性
- 证据：`exp_attn_score.py:34` OUT、`:156-162`；`attn_score.json` 三臂读数

### MAtt_baseline/analysis/exp_aug_main.py
- 功能：4 臂数据增强（E1 时间平移±0.1 s / E2 按试次 std 10% 加噪 / E3 通道 dropout 10% / E4 三者联合），官方+EA、128 Hz、1 seed；判据「低四上升且高五不降」
- 输入：官方 `BCICIV_2a_mat`（存在）
- 输出：results/aug_main/（**不存在**；脚本内无任何写文件语句，仅 print）
- 状态：失效（无落盘产物，读数只存在于当时 stdout）
- 证据：`exp_aug_main.py:97` def main；全文件无 `json.dump`/`savefig`/`OUT`；`ls results | grep aug` 无命中

### MAtt_baseline/analysis/exp_baseline_ref.py
- 功能：4 臂预处理对照——B0 无校正 / B1 cue 前 1 s 基线校正 / B2 CAR 重参考 / B3 两者叠加，官方+EA、128 Hz
- 输入：官方 `BCICIV_2a_mat`（存在）
- 输出：results/baseline_ref/（**不存在**；无写文件语句）
- 状态：失效
- 证据：`exp_baseline_ref.py:84` def main；无 `OUT`/`json.dump`

### MAtt_baseline/analysis/exp_conv2_cost.py
- 功能：conv2 算力对照四臂（base 250 Hz 全连接 / ds125 2 倍抽取 / sep 深度可分离 / sep125 两者同改），argparse 选臂与 seed，配对同切分同 seed。读数：`ds62` 58.65（低四 39.9 / 高五 73.5）、`sep62` 57.67（39.6/72.2）、`sep125` 56.34（38.2/70.7）
- 输入：`saved_data/preprocessed_data_bci2a_raw_ica.pkl`（存在，250 Hz pkl）
- 输出：results/conv2_cost/（存在：`conv2_cost.json`、`conv2_cost_round1.json`、多份 log、`process_analysis/`）
- 状态：一次性
- 证据：`exp_conv2_cost.py:39` BASE、`:63` pkl、`:225-228` 落盘；`conv2_cost.json` summary

### MAtt_baseline/analysis/exp_crosssession_ensemble_val.py
- 功能：为纠正"在测试集上扫融合权重"，改用 T 内部 15% 验证集选 `w` 与 PCA 维数，E 只读一次（跨 session）
- 输入：官方 `BCICIV_2a_mat`；`results/crosssession_hybrid/net_s42.pt`（存在）
- 输出：results/crosssession_hybrid/（存在：`crosssession_ensemble_val.json`）
- 状态：一次性
- 证据：`exp_crosssession_ensemble_val.py:25` OUT、`:99` torch.load、`:142` 写 json

### MAtt_baseline/analysis/exp_crosssession_hybrid.py
- 功能：跨 session 下"深度后端 ⊕ 经典协方差旁路"的混合读出（闭式 LW-LDA，零额外训练），只训一次前端。读数：LE(8-40) 58.76（41.6/72.5）、后端 684 维 55.59（45.5/63.7）、直接拼接 58.60（47.2/67.7）
- 输入：官方 `BCICIV_2a_mat`（存在）
- 输出：results/crosssession_hybrid/（存在：`crosssession_hybrid.json`、`net_s42.pt`）
- 状态：一次性（其 `net_s42.pt` 被 4 个后续脚本复用）
- 证据：`exp_crosssession_hybrid.py:27` OUT、`:125` torch.save、`:148` 写 json

### MAtt_baseline/analysis/exp_crosssession_hybrid2.py
- 功能：不重训，只用已存 `net_s42.pt` 做三种秒级组合搜索——后端 PCA 降维再拼 LE（k=10/20/50）、后端 LDA 分数拼 LE、softmax 概率集成扫 w。读数：LE+pca50 60.88、概率集成 w=0.5 → 62.27（46.2/75.1）——该 w 在 test 上扫出，docstring 自认不可信
- 输入：`results/crosssession_hybrid/net_s42.pt`（存在）+ 官方 mat
- 输出：results/crosssession_hybrid/（存在：`crosssession_hybrid2.json`）
- 状态：一次性
- 证据：`exp_crosssession_hybrid2.py:28` OUT、`:94` torch.load、`:150-152`；`crosssession_hybrid2.json`

### MAtt_baseline/analysis/exp_crosssession_improve.py
- 功能：跨 session 单次训练后评估 6 个读出变体——V0 基线 / V1 时间平移 TTA / V2 加噪 TTA / V3 用 E 统计量逐通道 z-score / V4 V3+TTA / V5 EA 后 z-score+TTA
- 输入：官方 `BCICIV_2a_mat`（存在）
- 输出：results/crosssession_improve/（**不存在**；脚本 `:33` 定义 OUT、`:154` 会写 json，但目录与 json 都没有）
- 状态：失效
- 证据：`exp_crosssession_improve.py:33`、`:113-156`；`ls results | grep crosssession` 只有 `crosssession_hybrid`/`crosssession_ladder`

### MAtt_baseline/analysis/exp_crosssession_tta_ens.py
- 功能：在"验证集选权重"的集成之上再加 TTA（时间平移平均）
- 输入：`results/crosssession_hybrid/net_s42.pt`（存在）
- 输出：results/crosssession_hybrid/（存在，但**本脚本不写文件**，只 print 每个 w 的 test 读数）
- 状态：失效（无落盘产物）
- 证据：`exp_crosssession_tta_ens.py:20` 定义 OUT 但全文件无 `json.dump`；`:92` torch.load、`:127/131` print

### MAtt_baseline/analysis/exp_cs_sched.py
- 功能：跨 session 下补主入口训练配置，三臂 A0 基线（100 ep 无调度）/ A1 CosineAnnealing+梯度裁剪 100 ep / A2 同配置 300 ep，看能否追上"真共享 62.9"
- 输入：官方 `BCICIV_2a_mat`（存在）
- 输出：results/cs_sched/（**不存在**；无写文件语句）
- 状态：失效
- 证据：`exp_cs_sched.py:84` def main、`:90` print；无 `OUT`/`json.dump`

### MAtt_baseline/analysis/exp_distill_classic_teacher.py
- 功能：零训练教师蒸馏——逐人经典 LE+LDA 当教师（T 上 5 折得到交叉预测概率，避免教师过拟合），学生损失 `CE + λ·KL`，扫 λ。读数：λ=0 57.48（47.8/65.2）、λ=0.3 58.33（47.0/67.4）、λ=1.0 57.52（45.8/66.9）
- 输入：官方 `BCICIV_2a_mat` + 经典 LDA（存在）
- 输出：results/distill_classic_teacher/（存在：`distill_classic_teacher.json`，无 .log）
- 状态：一次性
- 证据：`exp_distill_classic_teacher.py:30` OUT、`:98-154`；json 三档 λ 读数

### MAtt_baseline/analysis/exp_distill_frontend.py
- 功能：训练 9 个逐人模型当教师，再用 `CE + λ·MSE(学生后端特征, 对应人教师特征)` 蒸馏一个共享前端，攻击"前端差 5.4pp"
- 输入：官方 `BCICIV_2a_mat`（存在）
- 输出：results/distill_frontend/（**不存在**；脚本 `:25` 定义 OUT，但全文件无 `json.dump`/`torch.save`，即使重跑也不会产生产物）
- 状态：失效
- 证据：`exp_distill_frontend.py:25` OUT；grep 无写文件语句；`ls results | grep distill` 只有 `distill_classic_teacher`/`distill_plus_ensemble`

### MAtt_baseline/analysis/exp_distill_plus_ensemble.py
- 功能：训练 9 教师 → 蒸馏学生（λ=0.1，MixOptimizer）→ 学生概率 ⊕ 经典 LDA 后验（验证集选 w），检验"蒸馏 + 集成"能否叠加；落 `student_distill_s42.pt`
- 输入：官方 `BCICIV_2a_mat`（存在）
- 输出：results/distill_plus_ensemble/（存在：`distill_plus_ensemble.json`、`student_distill_s42.pt`）
- 状态：一次性
- 证据：`exp_distill_plus_ensemble.py:27` OUT、`:161` torch.save、`:198` 写 json

### MAtt_baseline/analysis/exp_distill_plus_ensemble_eval.py
- 功能：加载已训蒸馏学生做与经典的集成（秒级，不重训）
- 输入：`results/distill_plus_ensemble/student_distill_s42.pt`（存在）+ 官方 mat
- 输出：results/distill_plus_ensemble/（存在；**与本目录上游脚本写同名 json**）
- 状态：一次性（⚠ 与 exp_distill_plus_ensemble.py 共用同一输出文件，后跑者覆盖前者）
- 证据：`exp_distill_plus_ensemble_eval.py:20` OUT、`:89` torch.load、`:123` 写 `distill_plus_ensemble.json`

### MAtt_baseline/analysis/exp_eegnet_baseline.py
- 功能：EEGNet-8,2（Lawhern 原版，适配 22 通道）在主协议 70/15/15、62.5 Hz、3 seed 下训练，作对照表的"现代 CNN 基线"一格；`LAWHERN` 开关时输出目录加 `_lawhern` 后缀。docstring 记主协议读数 EEGNet 64.14 > MAtt 58.82
- 输入：`saved_data` pkl（经 `utils.dataset.load_preprocessed_dataset`，存在）
- 输出：results/eegnet_baseline/、results/eegnet_baseline_250hz/、results/eegnet_baseline_lawhern/（三者均存在，各含 `eegnet_baseline.json`）
- 状态：一次性
- 证据：`exp_eegnet_baseline.py:39-48` OUT 构造（含 `_lawhern` 后缀逻辑）、`:124` main、`:179` 写 json

### MAtt_baseline/analysis/exp_eegnet_persubject.py
- 功能：EEGNet 的被试内读数（每人一个模型，70/15/15，250 Hz），补"MAtt 原生场景"那一格；对照 LE253+LDA 逐人 70/15/15 = 70.1、被试内 5 折 72.4
- 输入：`saved_data` pkl；`analysis/exp_eegnet_baseline.py` 里的 `EEGNet` 类（同目录 import，存在）
- 输出：results/eegnet_persubject/、results/eegnet_persubject_lawhern/（均存在，各含 `eegnet_persubject.json`）
- 状态：一次性
- 证据：`exp_eegnet_persubject.py:10-14` import、`:34` OUT、`:77` main、`:100` 写 json

### MAtt_baseline/analysis/exp_erp_window_mode.py
- 功能：在同一实现上只改窗参数，隔离"上游均分 E2R（不重叠）vs 本地滑动窗（50% 重叠）"。读数：滑动 192/96 = 57.48（47.8/65.2）、均分 3 段 187/187 = 52.28（43.3/59.4）、均分 4 段 140/140 = 53.16（44.5/60.1）⇒ 均分 E2R 明显更差
- 输入：官方 `BCICIV_2a_mat`（存在）
- 输出：results/erp_window_mode/（存在：`erp_window_mode.json`，无 .log）
- 状态：一次性
- 证据：`exp_erp_window_mode.py:25` OUT、`:94-102`

### MAtt_baseline/analysis/exp_fixed_conv2.py
- 功能：把可学 conv2(1×12) 换成固定 FIR 带通梯子——base 可学 / fixed12 / fixed24 / fixed96（按人 IAF，接近 1/Δf 要求），检验"conv2 是否等价于一个设计好的带通"
- 输入：`saved_data/preprocessed_data_bci2a_raw_ica.pkl`（存在，250 Hz）
- 输出：results/fixed_conv2_<tag>/（tag=main 存在：`base.json`、`fixed12.json`、`fixed24.json`、`fixed96.json` + 各 log）
- 状态：一次性
- 证据：`exp_fixed_conv2.py:20` BASE、`:196-197` `od=fixed_conv2_{tag}` + json.dump；`results/fixed_conv2_main/` 四臂 json 齐全

### MAtt_baseline/analysis/exp_fixed_conv2_quick.py
- 功能：300 s 硬预算串行调度器，按顺序以 `--iters 25 --seeds 42,2024 --tag quick` 调 exp_fixed_conv2.py 跑 4 臂
- 输入：不直接读数据，靠 subprocess 调 `analysis/exp_fixed_conv2.py`
- 输出：按设计应写 results/fixed_conv2_quick/（**不存在**）；实际 `quick.log` 落在 results/fixed_conv2_main/quick.log
- 状态：失效（输出目录名与产物落点不符，quick 臂无 arm json）
- 证据：`exp_fixed_conv2_quick.py:5-9` BASE/ARMS/SEEDS/ITERS/BUDGET、`:20-21` 调 tag quick；`ls results/fixed_conv2_main` 有 `quick.log`、`results/fixed_conv2_quick` 不存在

### MAtt_baseline/analysis/exp_fusion_weight.py
- 功能：把「6 支深度族（d12/d18 × seed 42/2024/7）⊕ 经典 LE+LDA」的融合权重放回 T 内部验证集（seed42 两次运行共享的 389 样本）网格搜索，E 只前向一次。读数：`w=0.70` → **64.93（低四 51.4 / 高五 75.8）**；两族等权 0.5 → 63.00；0.3 → 60.80；验证集曲线峰值亦在 0.70（71.6%）
- 输入：`results/mixopt_d12/pred_42.npz`、`results/mixopt_d18pred/pred_42.npz`（均存在）
- 输出：results/fusion_weight/（存在：`fusion_weight.json`、`fusion_weight.log`）
- 状态：现行（论文 64.93 主协议读数的落盘来源）
- 证据：`exp_fusion_weight.py:21` OUT、`:42-43` np.load、`:83` 写 json；`fusion_weight.json` 的 `w_selected_by_val=0.7`

### MAtt_baseline/analysis/exp_geometric_loss.py
- 功能：分类头前 684 维向量加类中心（几何度量）损失 `L=CE+alpha·c_loss`，c_loss 自适应缩放到 CE 同量级，alpha=0.5。读数 60.49（低四 50.3 / 高五 68.6）vs 基线 60.22（49.1/69.1）
- 输入：官方 `BCICIV_2a_mat`（存在）
- 输出：results/geometric_loss/（存在：`geometric_loss.json`、`geometric_loss.log`、`geometric_loss_v2.log`）
- 状态：一次性
- 证据：`exp_geometric_loss.py:38` OUT、`:138-143`；json 两臂读数

### MAtt_baseline/analysis/exp_individual_variants.py
- 功能：三变体单变量对照（与 base 臂同切分/seed/迭代）——`B_center` 按人协方差中心化 / `C_pool` 整段单窗池化 / `A_persubj` 按人空间投影，pkl 250 Hz
- 输入：`saved_data/preprocessed_data_bci2a_raw_ica.pkl`（存在）
- 输出：results/individual_variants_<tag>/（main 存在，但只有 `A_persubj`/`B_random`/`C_pool` 三个 arm json + `ab_all.log`）
- 状态：一次性（⚠ 臂名与 argparse 选项不完全对应：脚本可选 `base|B_center|C_pool|A_persubj`，盘上是 `B_random`，且缺 `base`/`B_center`）
- 证据：`exp_individual_variants.py:155-223` argparse 与 `:223` json.dump；`ls results/individual_variants_main`

### MAtt_baseline/analysis/exp_leave_one_out.py
- 功能：不训练，直接用已落盘的 `pred_*.npz` 逐一/逐 seed 剔除 6 支深度模型，固定 `w=0.70`，测"模型集合"的抽样波动。读数：全部 6 支 64.93（51.4/75.8）、剔除单支 64.51–65.05、去掉全部 s7 64.04、只用 s42 两支 64.39
- 输入：`results/mixopt_d12`/`mixopt_d14`/`mixopt_d18pred` 的 `pred_*.npz`（存在）
- 输出：results/leave_one_out/（存在：`leave_one_out.json`、`leave_one_out.log`）
- 状态：一次性
- 证据：`exp_leave_one_out.py:15` OUT、`:36-43`、`:86` 写 json

### MAtt_baseline/analysis/exp_mixopt_3seed.py
- 功能：MixOptimizer + 经典集成的 3 seed 定稿读数（跨 session 主协议）。读数：单支 59.61/57.79/60.65（均值 59.35、sd 1.18）、集成 63.43/63.12/63.31（均值 63.28、sd 0.13）、经典 58.76（41.6/72.5）
- 输入：官方 `BCICIV_2a_mat`（存在）
- 输出：results/mixopt_3seed/（存在：`mixopt_3seed.json`，无 .log、无 npz）
- 状态：现行（改进线定稿读数来源）
- 证据：`exp_mixopt_3seed.py:22` OUT、`:78-159`；`mixopt_3seed.json` 的 `alone_mean/ens_mean`

### MAtt_baseline/analysis/exp_mixopt_chain.py
- 功能：用论文 §3.3 规定的 MixOptimizer 重跑整条链——共享基线 → 概率集成 → 零训练经典教师蒸馏+集成。读数：基线 59.03、集成 63.81（w=0.6）、叠加蒸馏后 62.96（反降 ⇒ 蒸馏被移除）
- 输入：官方 `BCICIV_2a_mat`（存在）
- 输出：results/mixopt_chain/（存在：`mixopt_chain.json`，无 .log、无 ckpt）
- 状态：现行
- 证据：`exp_mixopt_chain.py:28` OUT、`:130-185`；`mixopt_chain.json` 两臂读数

### MAtt_baseline/analysis/exp_mixopt_d12.py
- 功能：由 exp_mixopt_3seed.py 派生，`d_attn_out=12`，跑 seed 42/2024/7，落 `pred_<seed>.npz`（含 `p_deep`/`p_cls`）供多路集成与融合权重使用。读数：单路 d12_s42 59.84（48.5/68.9），经典 58.76（41.6/72.5）
- 输入：官方 `BCICIV_2a_mat`（存在）
- 输出：results/mixopt_d12/（存在：`mixopt_d12.json`、`mixopt_d12.log`、`pred_42.npz`/`pred_2024.npz`/`pred_7.npz`）
- 状态：现行（64.93 的输入之一）
- 证据：`exp_mixopt_d12.py:24` OUT、`:150` np.savez、`:163` 写 json

### MAtt_baseline/analysis/exp_mixopt_d14.py
- 功能：同 d12 版，只改 `d_attn_out=14`，跑 42/2024/7 并落预测。读数：单路 d14_s42 59.99（50.3/67.7）
- 输入：官方 `BCICIV_2a_mat`（存在）
- 输出：results/mixopt_d14/（存在：json + `pred_42/2024/7.npz` + log）
- 状态：现行（多路集成的第三维）
- 证据：`exp_mixopt_d14.py:24`、`:150`、`:163`

### MAtt_baseline/analysis/exp_mixopt_d18new.py
- 功能：派生 d=18 版，用于跑**全新 seed 123/456/789**（供 exp_seed_robustness.py 的外部验证臂），落 `pred_<seed>.npz`
- 输入：官方 `BCICIV_2a_mat`（存在）
- 输出：results/mixopt_d18new/（存在：json + `pred_123.npz`/`pred_456.npz`/`pred_789.npz` + log）
- 状态：现行（seed 外部验证的输入）
- 证据：`exp_mixopt_d18new.py:24`、`:150`、`:163`；`ls results/mixopt_d18new` 只有 123/456/789 三个 npz

### MAtt_baseline/analysis/exp_mixopt_d18pred.py
- 功能：d=18 的 seed 42/2024/7 版（64.93 主证据的 d18 半边）。读数：单路 d18_s42 59.61（50.2/67.2）
- 输入：官方 `BCICIV_2a_mat`（存在）
- 输出：results/mixopt_d18pred/（存在：json + `pred_42/2024/7.npz` + 两份 log）
- 状态：现行
- 证据：`exp_mixopt_d18pred.py:24`、`:150`、`:163`

### MAtt_baseline/analysis/exp_multipath_ensemble.py
- 功能：不训练，把多支共享深度模型的 softmax 概率等权平均（同一维度不同 seed、不同维度），再与经典按固定比例融合，扫不同模型数量；`n_deep=9`（d12/d14/d18 × seed 42/2024/7）
- 输入：`results/mixopt_d12`/`mixopt_d14`/`mixopt_d18pred` 的 `pred_*.npz`（存在）
- 输出：results/multipath_ensemble/（存在：`multipath_ensemble.json`、`multipath_ensemble_9.log`）
- 状态：一次性
- 证据：`exp_multipath_ensemble.py:18` OUT、`:45-53` 载入三目录、`:105` 写 json；json `n_deep=9`

### MAtt_baseline/analysis/exp_multiscale_e2r.py
- 功能：把 E2R 单一窗长换成"多尺度并联"（多组 (win,step) 各出一段 SPD 序列后沿窗维拼接），检验多尺度是否优于单尺度。日志读数：单尺度 192/96 = 60.22（49.1/69.1）、双尺度 192/96+288/144 = 58.41（47.2/67.4）
- 输入：官方 `BCICIV_2a_mat`（存在）
- 输出：results/multiscale_e2r/（目录存在但**只有 .log，无 .json**）
- 状态：失效（脚本 `:137` 写 `multiscale_e2r.json`，实际未生成 ⇒ 运行在第三条臂中途中断）
- 证据：`exp_multiscale_e2r.py:32` OUT、`:130-140`；`results/multiscale_e2r/multiscale_e2r.log` 末尾停在第三个"使用 GPU"后无结果行

### MAtt_baseline/analysis/exp_narrowband_frontend.py
- 功能：窄带并联前端 A/B——base（conv1 22→8 → conv2 1×12 → E2R）vs iaf（并联一路固定 FIR96 带通，带宽 ±1.5 Hz，中心按训练折静息段估的 IAF，再走独立可学 conv1/conv2 后通道维拼接 8+4=12）。argparse 选 `--arm`/`--seeds`/`--iters`/`--tag`
- 输入：`saved_data/preprocessed_data_bci2a_raw_ica.pkl`（存在，250 Hz）
- 输出：results/narrowband_<tag>/（tag=main 存在：`base.json`、`iaf.json` + `base.log`/`iaf.log`/`ab_analysis.log`/`ARM.log`）
- 状态：一次性
- 证据：`exp_narrowband_frontend.py:113-178` argparse 与 `od=BASE/'results'/f'narrowband_{a.tag}'`、`json.dump`

### MAtt_baseline/analysis/exp_official_3seed.py
- 功能：把官方数据 + EA 的最优配置做实——3 seed（42/2024/7），主协议随机 70/15/15、128 Hz，只改切分与初始化随机性，print 逐 seed 与均值±sd
- 输入：官方 `BCICIV_2a_mat`（存在）
- 输出：results/official_3seed/（**不存在**；无写文件语句）
- 状态：失效（无落盘产物）
- 证据：`exp_official_3seed.py:71` def main；全文件无 `OUT`/`json.dump`

### MAtt_baseline/analysis/exp_official_crosssession.py
- 功能：跨 session + 共享的正确版本——九人合并、**T 训练 → E 测试**（不混 session），官方数据 + EA、128 Hz。docstring 对照：同模型随机切分 64.40、官方代码逐人 T→E 72.1
- 输入：官方 `BCICIV_2a_mat`（存在）
- 输出：results/official_crosssession/（存在：`official_crosssession.json`，无 .log）
- 状态：现行（"跨 session 主协议"口径的来源脚本）
- 证据：`exp_official_crosssession.py:26` OUT、`:81-107`

### MAtt_baseline/analysis/exp_official_frontend_loss.py
- 功能：官方数据跨 session 下做前端各级的读出定位——把各级特征分别接线性 LDA 与 SupCon(64d)+闭式 LW-LDA，比较池化精度与低四/高五，判定"前端丢在哪一级"；同时落 `official_s42_ce.pt`
- 输入：官方 `BCICIV_2a_mat`（存在）
- 输出：results/official_frontend_loss/（目录存在但**只有 `official_frontend_loss.log`，无 .json、无 .pt**）
- 状态：失效（脚本 `:233` 写 `official_frontend_loss.json`，实际未生成）
- 证据：`exp_official_frontend_loss.py:29` OUT、`:150` torch.save、`:233` 写 json；`ls results/official_frontend_loss` 只有 log

### MAtt_baseline/analysis/exp_official_newcfg.py
- 功能：用 2026-10 之后的新模型配置（128→64 Hz 抽取、深度可分离 conv2、`d_attn_in/out=8`）重训官方跨 session 深度族，落 `pred_<seed>.npz` 并给族与经典融合读数。读数：classic 58.76（41.6/72.5）、family 61.65（49.0/71.8）、fusion 59.45（42.2/73.3）
- 输入：官方 `BCICIV_2a_mat`（存在）
- 输出：results/official_newcfg/（存在：`official_newcfg.json`、`pred_42/2024/7.npz`、两份 log）
- 状态：一次性
- 证据：`exp_official_newcfg.py:38` OUT、`:158` np.savez、`:187` 写 json

### MAtt_baseline/analysis/exp_official_persubj.py
- 功能：补 64.40（随机切分口径）的逐人分布（判"低四人是否被单独抬起"需要），seed=42，把逐人 test 预测并入 `official_best.json`
- 输入：官方 `BCICIV_2a_mat`（存在）；已有 `results/official_best/official_best.json`（存在，先读后更新）
- 输出：results/official_best/（存在：`official_best.json`）
- 状态：一次性（⚠ 产物目录名与脚本名不对应：脚本 `official_persubj`，落点是 `official_best`）
- 证据：`exp_official_persubj.py:22` OUT、`:93` 读 json、`:98` 写 json；`results/official_best/` 不是 `official_persubj`

### MAtt_baseline/analysis/exp_perperson_split.py
- 功能：检验"逐人时长跨 session 与随机切分的落差是否显著小于共享时（6.1pp）"，逐人随机切分 70/15/15，取 S01/S03/S06 三人
- 输入：官方 `BCICIV_2a_mat`（存在）
- 输出：results/perperson_split/（**不存在**；无写文件语句）
- 状态：失效（无落盘产物）
- 证据：`exp_perperson_split.py:75` def main；无 `OUT`/`json.dump`

### MAtt_baseline/analysis/exp_persubject_portfolio.py
- 功能：逐人组合权重（Portfolio）——每人 T 内 85/15，共享深度模型 + 经典 LE+LDA 各自在 85% 上训，在 15% 上搜 `w`（arm A 全局 w / arm B 逐人 w_s），E 只前向。读数：深度单独 58.99（50.5/65.8）、经典单独 57.02（38.9/71.5）、全局 w 62.65（48.1/74.3）、逐人 w_s 61.73（47.6/73.1）⇒ 逐人不优于全局
- 输入：官方 `BCICIV_2a_mat`（存在）
- 输出：results/persubject_portfolio/（存在：`persubject_portfolio.json`、`persubject_portfolio.log`）
- 状态：一次性
- 证据：`exp_persubject_portfolio.py:43` OUT、`:142-241`

### MAtt_baseline/analysis/exp_seed_robustness.py
- 功能：不训练，用全新 seed 123/456/789 的 d18 做外部验证（`w` 固定 0.70 不再调）：单路 61.77/63.62/61.88、全新 3 支集成 64.39（50.9/75.2）vs 原 6 支 64.93（51.4/75.8）
- 输入：`results/{mixopt_d12,mixopt_d18pred,mixopt_d18new}/pred_*.npz`（均存在）
- 输出：results/seed_robustness/（存在：`seed_robustness.json`、`seed_robustness.log`）
- 状态：一次性
- 证据：`exp_seed_robustness.py:16` OUT、`:39-44` 遍历 npz、`:81` 写 json

### MAtt_baseline/analysis/exp_shared_vs_within.py
- 功能：共享 vs 被试内 2×2 交叉分解（前端共享/逐人 × 头共享/逐人，读出统一用闭式 LW-LDA，特征=后端 684 维）。读数：A 共享前端+共享头 55.59（45.5/63.7）、B 共享前端+逐人头 61.57（51.6/69.5）、C 逐人前端+共享头 60.34（50.0/68.6）、D 逐人前端+逐人头 62.81（52.9/70.8）
- 输入：`results/crosssession_hybrid/net_s42.pt`（存在）；官方 `BCICIV_2a_mat`
- 输出：results/shared_vs_within/（存在：`shared_vs_within.json`，无 .log）
- 状态：一次性
- 证据：`exp_shared_vs_within.py:34` OUT、`:118` torch.load、`:162` 写 json

### MAtt_baseline/analysis/exp_stiefel_experts.py
- 功能：SCAP 式 Stiefel 专家池——把注意力 q/k/v 的单个 Stiefel 双线性映射换成 K=4 个专家的样本自适应凸组合（门控只用输入 SPD 的前 8 个特征值对数），并报告门控熵与专家占比。读数：60.30（48.8/69.5）vs 基线 60.22（49.1/69.1）；`gate_entropy` 0.678、第三层 `expert_shares` 约 [0.002, 0.993, 0.003, 0.002]（塌缩到单专家）
- 输入：官方 `BCICIV_2a_mat`（存在）
- 输出：results/stiefel_experts/（存在：`stiefel_experts.json`、`stiefel_experts.log`）
- 状态：一次性
- 证据：`exp_stiefel_experts.py:42` OUT、`:161-166`；json 内 `gate_entropy`/`expert_shares`

### MAtt_baseline/analysis/exp_stiefel_optimizer.py
- 功能：同一数据、同一超参，只换优化器——A 普通 AdamW（此前所有实验脚本的写法）vs B Adam+MixOptimizer（论文 §3.3 的 Stiefel 约束），并查训练后 q/k/v 权重正交性 `||W^T W - I||`。读数：AdamW 57.48（47.8/65.2，orth_err 0.0551）→ MixOptimizer **59.61（50.2/67.2，orth_err 0.0525）**，+2.13pp
- 输入：官方 `BCICIV_2a_mat`（存在）；`mAtt/optimizer.MixOptimizer`
- 输出：results/stiefel_optimizer/（存在：`stiefel_optimizer.json`，无 .log）
- 状态：现行（改进线最关键的一条证据）
- 证据：`exp_stiefel_optimizer.py:32` OUT、`:123-129`；`stiefel_optimizer.json` 两臂读数

### MAtt_baseline/analysis/exp_supcon_frontend.py
- 功能：把 SupCon 接到 mAtt 前端——前端（62.5 Hz、win94/step47、conv2 深度可分离）冻结，180 维上接投影头 180→128→64 做 SupCon，投影头丢弃后用闭式 LW-LDA 读出并评估，4 臂×3 seed（S1 τ0.1 单视图 / S2 +加噪第二视图 / S3 τ0.2 / S4 τ0.1 lr1e-3），并给身份纯度 kNN(9)
- 输入：官方 `BCICIV_2a_mat`（存在）
- 输出：results/supcon_frontend/（存在：`supcon_frontend.json`、`supcon_frontend.log`、`ckpt/` 子目录）
- 状态：一次性
- 证据：`exp_supcon_frontend.py:42` OUT、`:194-273` main/写 json、`:235` torch.save

### MAtt_baseline/analysis/exp_triple_ensemble.py
- 功能：不训练，三路集成 `d12_s42 ⊕ d18_s42 ⊕ 经典 LE+LDA`，权重只在 T 的 389 样本验证集上搜，E 仅前向，并给两路对照。读数：单路 d12 59.84（48.5/68.9）、d18 59.61（50.2/67.2）、cls 58.76（41.6/72.5）、两路 d12+cls 63.62（47.5/76.5，w=0.5）
- 输入：`results/mixopt_d12/pred_42.npz`、`results/mixopt_d18pred/pred_42.npz`（均存在）
- 输出：results/triple_ensemble/（存在：`triple_ensemble.json`，无 .log）
- 状态：一次性
- 证据：`exp_triple_ensemble.py:19-21` OUT/D12/D18、`:38-94`；json 内各路读数

### MAtt_baseline/analysis/exp_tta.py
- 功能：TTA（测试时增强）——训练一个模型，测试时对输入做 5 档（±2 点）或 9 档（±4 点）时间平移后 softmax 平均；官方+EA、128 Hz，判据"比单次高 >5pp 才算"
- 输入：官方 `BCICIV_2a_mat`（存在）
- 输出：results/tta/（**不存在**；无写文件语句）
- 状态：失效（无落盘产物）
- 证据：`exp_tta.py:85` def main；全文件无 `OUT`/`json.dump`

### MAtt_baseline/analysis/exp_upstream_design.py
- 功能：直接跑**上游原始实现**（3 段均分 E2R + BatchNorm + 无通道加权 + 无 SPDNorm，即 `mAtt_bci(epochs=3)`）在跨 session 共享口径下，与本地实现（4 窗滑动 + InstanceNorm + 通道先验 + SPDNorm）对照；含对 ReEig 前向的局部 monkey-patch
- 输入：`reproduce/official_matt_src/mAtt/`（存在：mAtt.py/optimizer.py/spd.py/utils.py）；官方 `BCICIV_2a_mat`（存在）
- 输出：results/upstream_design/（**不存在**；脚本 `:128` 会写 `upstream_design.json`）
- 状态：失效
- 证据：`exp_upstream_design.py:37` OUT、`:62-128`；`ls results | grep upstream` 无命中

---

## 本分片发现的问题

以下均为**可复现的事实**（路径/命名/数字对不上），不含改进建议。

### 1. 三个脚本的输出目录根本不存在
| 脚本 | 脚本内 OUT | 实测 |
|---|---|---|
| `exp_crosssession_improve.py:33` | `results/crosssession_improve` | 不存在 |
| `exp_distill_frontend.py:25` | `results/distill_frontend` | 不存在，且该文件**没有任何写文件语句**（连重跑都不会产生产物） |
| `exp_upstream_design.py:37` | `results/upstream_design` | 不存在 |

### 2. 两个目录只有 .log 没有 .json（运行中途中断）
- `results/multiscale_e2r/`：只有 `multiscale_e2r.log`；`exp_multiscale_e2r.py:137` 应写 `multiscale_e2r.json`。日志末尾停在第三个 `使用 GPU` 后无任何结果行。
- `results/official_frontend_loss/`：只有 `official_frontend_loss.log`；`exp_official_frontend_loss.py:233` 应写 `official_frontend_loss.json`，`:150` 应存 `official_s42_ce.pt`，两者都没有。

### 3. 七个脚本完全不落盘（读数只存在于当时的 stdout）
`exp_aug_main.py`、`exp_baseline_ref.py`、`exp_crosssession_tta_ens.py`、`exp_cs_sched.py`、`exp_official_3seed.py`、`exp_perperson_split.py`、`exp_tta.py`
——这些脚本既无 `OUT` 目录也无一处置 `json.dump`，`results/` 下没有对应目录，其结论不可复算。（对照：`AGENTS.md` 记载"只 print 不落盘的分析脚本共 8 个"，该清单**未包含**这 7 个 `exp_` 脚本。）

### 4. 输出目录名与脚本名/臂名对不上
- `exp_fixed_conv2_quick.py`：按 `:196` 的 `od=f"fixed_conv2_{tag}"` + `:21` 的 `--tag quick`，应写 `results/fixed_conv2_quick/`——该目录不存在；实际产物是 `results/fixed_conv2_main/quick.log`（目录里另有 `analysis.log`）。
- `exp_individual_variants.py`：argparse 臂为 `base|B_center|C_pool|A_persubj`（`:155-160`），盘上 `results/individual_variants_main/` 是 `A_persubj.json`、`B_random.json`、`C_pool.json` + `ab_all.log` ⇒ 多出脚本未定义的 `B_random`，缺 `base` 与 `B_center`。
- `exp_official_persubj.py`：产物落在 `results/official_best/official_best.json`（`:22`），目录名与脚本名不一致；该文件同时被"随机切分 64.40 口径"使用，与跨 session 口径混在同一目录。

### 5. 文档/注释与代码或产物不符
- `exp_mixopt_d18new.py` docstring 写「只跑 seed 42 并落盘预测」，实际产物是 `pred_123.npz`/`pred_456.npz`/`pred_789.npz`（全新 seed，供 `exp_seed_robustness.py`），且没有 `pred_42.npz`。
- `exp_mixopt_d18new.py` 与 `exp_mixopt_d18pred.py` 的 docstring **逐字相同**，仅 `OUT` 目录与 seed 列表不同，读代码无法区分两者用途。
- `exp_arch_sweep.py` 目录里有 `arch_sweep_d.json` 与两份日志（`arch_sweep.log`、`arch_sweep_d.log`），没有 `arch_sweep.json`；脚本 `:129` 只写 `_d` 后缀那一份。

### 6. 两个脚本写同一个输出文件
`exp_distill_plus_ensemble.py:198` 与 `exp_distill_plus_ensemble_eval.py:123` 都写 `results/distill_plus_ensemble/distill_plus_ensemble.json`，后跑者覆盖前者，无法从文件判断当前内容来自"训练版"还是"评估版"。

### 7. 八处硬编码绝对路径（与其余脚本的 `parents[2]` 写法不一致）
`BASE = Path('/home/lenovo/EEG_Analysis/Riemannian_Trajectories')` 出现在：`exp_aug_main.py:21`、`exp_baseline_ref.py:21`、`exp_cs_sched.py:19`、`exp_official_3seed.py`、`exp_official_crosssession.py`、`exp_official_persubj.py`、`exp_perperson_split.py`、`exp_tta.py`。
当前该路径存在（2026-10-24 已迁到 WSL 原生盘），故**不导致失效**；但仓库一旦移位这 8 个脚本即全部断链。

### 8. 口径相关（不是错误，是可比性事实）
- `exp_conv2_cost.py`、`exp_fixed_conv2.py`、`exp_individual_variants.py`、`exp_narrowband_frontend.py` 读的是 `saved_data/preprocessed_data_bci2a_raw_ica.pkl`（250 Hz 本项目 pkl），与 2026-11-02 冻结的「官方 `BCIC_S0X` 128 Hz + 逐被试 EA」现行口径**不同源**；它们的读数不可与 58.5/64.93 那一族直接并列。
- `exp_official_crosssession.py`、`exp_official_3seed.py`、`exp_official_persubj.py`、`exp_perperson_split.py` 的 docstring 仍以 `64.40`（随机切分）为主对照；而 2026-11-02 之后主协议改为跨 session（T→E），该口径现仅作辅助/演进记录。
