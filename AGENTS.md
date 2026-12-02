# AGENTS.md

## 论文目录首要硬规则：两份论文各以当前保存的 Word 为唯一主稿

**处理论文前必读 [论文编辑规则](论文/论文编辑规则.md)。只能基于用户当前已保存的 Word 局部修改并原处保存；禁止整稿重生成覆盖。** 脑电分析专稿和大创项目完整结题稿各自维护，当前文件和修订历史见[版本管理](论文/版本管理.md)，提交附件与硬件证据见[结题材料索引](论文/大创结题/材料索引.md)。

EEG 运动想象(MI)解码研究代码:SPD 流形上的注意力模型(基线为 NeurIPS 2022 MAtt)+ 自研预处理管线。这是研究代码,不是软件工程项目——无 CI、无 lint/format 配置、无测试框架、根目录无依赖清单。改动请最小化、聚焦研究需求。

本项目开展开放式探索，研究问题和模型假设可以随证据调整。独立会话从[项目知识与材料索引](MAtt_baseline/analysis/差异报告/00_材料索引.md)进入，根据任务回查代码、协议和证据。

## 知识与上下文维护

1. **任务开始前检查关系。** 先读当前项目指引和 README，从知识索引选择与任务相关的入口，检索[实验记录](实验记录.md)对应条目。涉及模型、测量或研究判断时，先核对相关设计、协议、反证和实际实现，再说明新想法是在复用、扩展、重测还是挑战已有工作，指出依赖、潜在冲突和最小验证。常规任务按需做简短检查。对同一问题的不同结论，先区分口径、版本和证据层级；已有明确约束的变更遵循其授权规则。
2. **按问题确认依据。** 代码与冻结配置回答实际执行方式，[研究协议](MAtt_baseline/analysis/差异报告/研究协议_身份无关共享模型.md)回答可比较性，[实验记录](实验记录.md)与原始产物回答执行及结果，[论文版本管理](论文/版本管理.md)定位当前稿与历史稿。遇到不一致时核对日期、模型成员、数据与窗口、T/E 及标签用途、选模选权和对照。标明尚缺证据的判断，在依据明确的范围内推进。
3. **探索结束后更新有长期价值的认识。** 更新最贴近主题的已有文档，注明【事实】【已验证】【假设】【想法】【已失效】及适用范围，链接原始证据或已有条目。用[设计与理论依据](MAtt_baseline/analysis/差异报告/设计与理论依据.md)维护核心概念与模块依赖，用[关键决策与反证](MAtt_baseline/analysis/差异报告/关键决策与反证.md)追溯会影响后续判断的选择与改判。实验和可复现的变更仍及时登记在实验记录，包含配置、结果、限制和产物路径。完成重要研究成果、跨模块整合或涉及评估口径和研究主线的修订时，在交付前把新增依据、关键取舍及受影响的入口落到已有文档。核对这些结论能否追溯到原始材料或冻结产物。文字与排版微调、重复读数和临时尝试按需维护。
4. **改判时保留沿革。** 原处更新现行判断，同时保留旧判断的简明出处、改判日期与理由、接替结论及受影响的模块、实验口径、读数或文稿。对受影响的入口更新指向。阴性结果注明已检验的实现、样本与条件，尚未检验的解释或做法仍按假设或想法登记。原始实验记录及冻结产物继续作为旧结论的追溯依据。
5. **按需维护。** 同一主张在最合适的文件维护一次，其余位置用链接说明依赖或差别。汇编、历史快照和论文版本使用各自的日期与口径。收尾核对新链接、证据范围和受影响入口。方向、假设和想法随证据演化，无需维护固定路线图、需求清单或最终目标。

## 快速定位(新 agent 从这里开始)

- **通用训练入口** `MAtt_baseline/train_pair_with_recording.py`（默认历史 pkl 配置）。官方数据实验按[研究协议](MAtt_baseline/analysis/差异报告/研究协议_身份无关共享模型.md)和对应实验记录使用专项脚本。结果根为 `MAtt_baseline/results/`。

| 要做什么 | 去哪 |
| --- | --- |
| **研究上下文入口** | [项目知识与材料索引](MAtt_baseline/analysis/差异报告/00_材料索引.md)按问题指向现行设计、证据与历史。 |
| **口径定义（任何读数/对比前必读）** | `MAtt_baseline/analysis/差异报告/研究协议_身份无关共享模型.md`：三个概念（被试内 / **身份无关共享** / 跨被试）的严格区分、主协议完整参数、可报数与**不报数**清单、**六条对比纪律**、预处理标准、指标约定、七条禁止项 |
| 通用训练及历史 pkl 对照 | `MAtt_baseline/train_pair_with_recording.py` |
| 纯被试内 BCI-2a 单被试 | `MAtt_baseline/run_matt_physionetmi.py`(改 `CONFIG['dataset']='bci2a'`;无模型开关) |
| 90 seen / 13 unseen 历史脚本（留出被试口径已退出） | `MAtt_baseline/run_matt_cross_subject.py` |
| 模型本体 + 前后端边界 | `MAtt_baseline/mAtt/mAtt.py`(`mAtt_bci`、`BACKEND_PREFIXES`) |
| 模型统一构建入口 | `MAtt_baseline/utils/functions.py::build_matt_model` |
| 项目 pkl 加载 | `MAtt_baseline/utils/dataset.py::load_preprocessed_dataset` |
| 逐层诊断、离线评估、实现自检 | `MAtt_baseline/analysis/`(`analyze_*.py` 诊断 + `eval70_persubject.py` + `verify_erd_pipeline.py`,见 `实验记录.md`) |
| 检验算法实现与上下游假设 | [算法检验方法](MAtt_baseline/analysis/算法检验方法.md) |
| **脑电专稿、完整结题稿及附件** | 先读[论文编辑规则](论文/论文编辑规则.md)，从[版本管理](论文/版本管理.md)定位各自的 Word。照片、实物介绍、验收模板和硬件 CAD 见[结题材料索引](论文/大创结题/材料索引.md)。 |
| 个体差异报告 docx + 8 图重生成 | 跑 `python analysis/差异报告/make_individual_diff_report.py` → `results/individual_diff/`(**docx 被 Word 打开时会 PermissionError,先关 Word**;文字材料已于 2026-10-15 随「文字材料不进 git」退出索引,文件仍在工作区) |
| 个体差异的**关键数字与结论**（不想读 737 行报告时从这里进） | `MAtt_baseline/analysis/差异报告/个体差异关键数据与结论.md`（每行带落盘 json 路径；要机制链看同目录 `个体差异问题解读.md`） |
| 差异读数的**可信度判据**（真差 / 估计噪声 / 采集状态三分解、劈半地板、噪声预算、哪个数字能当场复算、口径冲突） | `MAtt_baseline/analysis/差异报告/差异测量的数据底座与噪声预算.md`（与另三份差异文档同级；**不放仓库根**，见下「文件归位规则」） |
| **试次间差异 vs 个体间差异的量级分解**（试次与个体放在同一把 SPD 尺子上、零训练） | 跑 `python analysis/analyze_trial_vs_subject.py` → `results/trial_vs_subject/`；材料 `MAtt_baseline/analysis/差异报告/试次间差异与个体差异的量级对比.md` |
| 重新生成 pkl(预处理) | `preprocess/main_physionetmi.py`(Physionet103)/ `preprocess/main_bci2a.py`(BCI9),配置在文件顶部;预处理模块都在 `preprocess/` |
| 历史结论数字 / 逐实验曲线 | `实验记录.md`;曲线 = `results/tune_*/pair_training.json` |

- 通用训练入口在 `MAtt_baseline/`。诊断、评估、算法检验方法与已登记研究实验在 `analysis/`，差异研究材料及其生成器在 `analysis/差异报告/`。研究脚本按文件路径调用，并沿用对应实验记录中的工作目录。已有实验的用途、状态和产物见实验记录。
- **已删除的废弃分支**(2026-09-16):早期 MAtt profile/可视化脚本、根目录 LSTM 簇、`visualization/` 与 `.trae/`；历史结论保留在 `实验记录.md`，不要按旧路径恢复或扩展。
- **四条硬约束**:①数据 = 4 份 pkl(经典读出,`load_preprocessed_dataset` 唯一加载口)+ 作者官方数据(深度侧现行,见冻结声明);②复现必须带 `--seed 42`;③**所有文字材料(报告 docx / 分析 md / 讲义)一律不进 git** —— `saved_data/`、`results/` 本就被 gitignore,`.gitignore` 用 `*.docx` 兜底;2026-10-05 加的「docx 例外块」(逐级 `!` 取消排除)已于 2026-10-15 撤销,当时那两份 docx 已 `git rm --cached` 移出索引(**文件仍在工作区**)。新增文字材料只落盘,不 `git add`;④跑脚本先 `conda activate eeg_analysis`。

- **产物落盘约定**:**一个分析/训练 = `MAtt_baseline/results/<名字>/` 一个目录**,它的 json、stdout 日志、图、checkpoint 全放里面,**`results/` 根下不留任何散落文件**(2026-09-20 取消 `results/logs/`,25 个日志并入各自目录;2026-09-21 取消 `results/checkpoint/`,4 个后端权重各归其 run 目录;2026-10-04 取消最后一个例外 —— `verify70_persubject.json` 归入 `results/verify70_persubject/`,写入方 `eval70_persubject.py` 与读取方 `analyze_individual_diff.py` 的路径已同步;同一日把自检日志 `verify_erd_pipeline.log` 从 `erd_decomposition/` 里搬进它自己的目录 `results/verify_erd_pipeline/`)。**新增分析请自己建目录并把日志写进去**,不要用 `results/logs/`、`results/checkpoint/` 这种按类型分箱的旧写法;**也不要在模块级 `os.makedirs` 输出目录**(被当库 import 时会凭空造空目录,`analyze_cross_pipeline.py` 已改为在 `__main__` 里建)。
  - **stdout 日志命名 = `<目录名>.log`**(2026-11-11 复核:现存 260 个目录,根下 0 散落文件、0 空目录;训练类目录 `tune_*`/`profile_*`/`verify70_*` 等本就不落 stdout 日志,只有 json+ckpt+png。已知命名偏差 2 处:`bench_budget_check/bench_train_budget.log` 按脚本名;`fixed_conv2_main`/`individual_variants_main`/`narrowband_main` 多臂实验按臂名落多个 log)。**只 print 不落盘的分析脚本共 8 个**(`analyze_spd_separability` / `analyze_csp_subspace` / `analyze_anatomical_basis` / `analyze_axis_transfer` / `analyze_band_csp_transfer` / `analyze_holdout_probe` / `analyze_narrowband_ab` / `analyze_variants_all`)⇒ **重跑必须自己带 `> results/<名>/<名>.log`,忘了就等于把证据删了**；精确命令清单见 `MAtt_baseline/analysis/差异报告/差异测量的数据底座与噪声预算.md` §7。

- **文件归位规则（看"谁读它 / 它要不要进版本库"，不按文档类型建桶）**：①**大体积、可重算的运行产物** → `MAtt_baseline/results/<分析名>/` 或 `saved_data/`（两者均被 gitignore，故**绝不能把需要版本化的文字放进去**）；②**与某段代码或某个研究问题绑定的文字与小结果**（报告正文、算法讲解、口径说明、汇总小 json）→ **与读写它的脚本 / 它的同类文档同目录**，先例：`MAtt_baseline/analysis/差异报告/`（四份差异材料 + 读它们的 `make_individual_diff_report.py` 同在一个目录，2026-10-05 归拢）、`reproduce/exp_compare_summary.json`（被 `exp_compare.py` 就地写）；③**仓库根只放每个 agent 动手前都必须读的三份项目级文件**：`README.md` 门面 / `AGENTS.md` 约束 / `实验记录.md` 结论事实源 —— **除此之外一律不进根**；**唯一例外 = `论文/` 目录**（2026-11-03 用户指定论文目录置于根，便于在 Windows 资源管理器直接打开。完整结题稿及相关材料集中在 `论文/大创结题/`）。
  - ⛔ **判据是"谁必须读它"，不是"它的话题覆盖面有多宽"**（2026-10-04 定的这条是为了堵一个已发生的具体错误）：曾把一份只服务差异分析一条线的 `跨被试与跨试次差异分析材料.md` 放进根目录，理由是它"跨多条分析线"——**话题跨切面 ≠ 读者跨切面**。后果：没有任何脚本或流程有义务同步它，2026-10-03 删掉 `features.npz` 之后它的"证据分级"表立刻变成错的且没人发现。文件已拆掉重复内容后移入 `MAtt_baseline/analysis/`。**同一次会话里刚撤销过按类型建的 `docs/` 桶，却用了"话题覆盖面"这个同样没有内容判据的标准，是同一个错误的两种形态。**
  - **不要新建 `docs/` 之类的按类型桶**（2026-09-20 试过并回退：它既割断了文字与其生成脚本的绑定，也没有内容判据）。**判据是"谁写的 / 谁读它"，不是"它是什么类型的文件"** —— 按这条，上游 MAtt 的三件归属文件（`LICENSE`、上游 `README`、`mAtt_env.yml`）于 2026-10-05 收进 **`MAtt_baseline/upstream_mAtt/`**：它们不是本项目的东西，混在 `MAtt_baseline/` 顶层会让人分不清"哪一层是上游基线、哪一层是我们的代码"，且上游 `README.md` 与仓库根 `README.md` 同名不同内容（已改名 `README_upstream_MAtt.md`）。`mAtt_env.yml` **不要用**（上游 macOS 遗留），环境见下。这个子目录**不是类型桶**：它的判据是来源（provenance），桶内三份文件唯一的共同点是"都不是本项目写的"。

## 用户规则(所有 agent 必须遵守)

- **先思考后编码**:动手前明确陈述假设;不确定就主动提问;存在多种理解时列出来,不默默选一个;发现更简单方案直接指出、必要时提出反对;遇到困惑停下来说明并提问。

- **简单至上**:只写能解决问题的最少代码;不为一次性使用建抽象,不加"灵活性/可配置性";不处理不可能发生的异常;代码超出必要长度就重写简化。

- **外科手术式修改**:只动必须动的地方;不顺手"改进"相邻代码/注释/格式,不重构未损坏的部分;保持与现有代码风格一致;无关死代码可口头提及但不删除(除非用户要求);因改动产生的未使用导入/变量/函数必须清理。

- **目标驱动执行**:模糊任务先转化为可验证的成功标准(先写复现/无效输入测试,再让它通过);多步骤任务先给简短计划,每步带验证检查点。

- **算法与数学优先**:回复用中文;讲算法先讲底层数学原理(公式推导、复杂度、收敛性、几何解释),代码只是验证数学思想的工具;写代码前先确保用户理解核心数学逻辑,代码必须严格对应数学步骤并在关键处注释说明对应哪个公式。

- **文字材料不进版本库**:所有报告/分析/讲义类文字材料(docx、md)一律不 `git add`;要把已跟踪的移出索引时用 `git rm --cached`(保留工作区文件),不要用 `git rm`。

- **完成后清理**:操作完成后清理无用的临时文件。

## 环境与数据速查(完整版见 `实验记录.md`)

- **WSL2 是唯一运行时。** 仓库位于 WSL 原生盘 `/home/lenovo/EEG_Analysis/Riemannian_Trajectories`（ext4；2026-10-24 从 `/mnt/d/EEG_Analysis` 的 drvfs 目录整仓迁入，D 盘旧目录暂作归档）。所有研究脚本在 WSL 里跑。
- **研究环境** = `/home/lenovo/miniconda3/envs/eeg_analysis`(Python 3.10.14,torch 2.6.0+cu124)。校验命令模板:`wsl -e bash -lc 'cd /home/lenovo/EEG_Analysis/Riemannian_Trajectories && source ~/miniconda3/etc/profile.d/conda.sh && conda activate eeg_analysis && <cmd>'`。**不要**用 `MAtt_baseline/upstream_mAtt/mAtt_env.yml` 建环境(上游 macOS 遗留)。
- **GPU = RTX 4060 Laptop 8GB。** 若 `torch.cuda.is_available()=False`,绝大多数情况是 DSH 文件沙箱拒绝以 O_RDWR 打开 `/dev/dxg`(**不是驱动坏了**,Windows 侧 `nvidia-smi.exe -L` 正常)。判别:`python -c "import os; os.open('/dev/dxg', os.O_RDONLY)"` 成功、`os.O_RDWR` 返回 EACCES 即为沙箱。**该命令单独提权重试,不要默认退回 CPU**(CPU 慢 2-3 倍,且 CPU/GPU 单折可差 10pp)。
- **数据**:`saved_data/*.pkl` 4 份(经 `load_preprocessed_dataset` 加载;dict `aligned_{left,right,feet,hands}_epochs_list` + `subject_metadata`,(n_trials,22ch,T),类序 left=0/right=1/feet=2/tongue=3)**+ 作者发布的 `saved_data/matt_official_data/`(`BCIC_S0X_{T,E}.mat`,22×562 @128Hz)**。
- **⛔ 现行共享配置**：官方 `BCIC_S0X`、逐被试转导 EA（全部 576 试次）、128 Hz、全长窗，主协议为九人身份无关共享 T→E。深度侧不得改用本项目 250 Hz pkl 或重扫预处理。v26 展示版共享模型见[实验记录](实验记录.md#2026-11-30-展示版共享模型与全链路接口校验)。v21 的历史共享方案见 `模型改进线_状态与成果.md` 的「现有模型与改进基线」。早期共享单模型及同 session 70/15/15 的读数见实验记录和研究协议。

## 既有研究问题与适用范围

- 两个既有研究问题并列开展。个体差异测量可以独立产生结论，并为算法改进提供候选依据。
- **①研究EEG个体差异**。用户确认先研究 MAtt 所设计的特征为何在被试内可分、在九人共享条件下可能变弱，定位具体特征及环节。以个体化差异研究报告为测量入口，分别验证人际差异、单试次类别判别信息及跨日稳定性、模型实际利用程度。四分类是主任务，类别对用于辅助定位混淆。详见个体差异问题解读.md §12.3。
- **②据差异测量改进分类算法**。参考已有研究中有证据支持的特征改动，在统一算法框架下利用个人材料为九人定制模型。每项改动须写清所用测量、影响的特征及预期改善的分类错误，以及隔离材料作用的对照。先核对论文完整共享方案、诊断所用单支权重及现有强逐人基线。提案需写明本次实际改动的模型、适配前后的同模型比较及可复用的现有性能参照。改动共享方案的输出时，以完整共享预测的增量为判据。
- **材料贡献的归因要求**。用户明确要求以其既有个体差异分析为算法依据。每项改动须对应具体已有结论及结果文件，并通过同预算的去除、错配或替代控制检验该材料的作用。通用技巧或其他信息源的增益单独登记，不能作为既有数据分析价值的证据。
- [前期研究交接](MAtt_baseline/analysis/差异报告/主线交接_个体差异到模型改进.md)保存前期问题、实验分区和历史产物。研究约束查现行协议，历史材料中的候选方向按后续证据判断。
- **范围约束**。覆盖全部九人，不以筛人替代算法改进；不新增LOSO；旧阴性方向的作用域依原实验登记。数据相关因素与模型误差的贡献由对照检验，群体排序一致不构成算法改进不可能的证明。
- **快速验证预算（2026-11-20用户明确）**：新方案默认只跑seed42获取大致结果，不为每项尝试增加多seed或集成；已有多seed产物可复用。沿用T训练、T内验证选模/选权、E测试，不把新增数据集或多seed复验设为继续改进的前置条件。共享、个人适配和逐人—共享混合分别登记。
- 注意: `实验记录.md` 是**按时间累积的流水账**,大量条目带 "⛔ 作废 / 已退出报数 / 不重测" 标记 —— 只按关键词检索 + 看状态标记,不要顺时间线读并据此行动。

## 证据入口

- 共享展示版从[实验记录及冻结产物](实验记录.md#2026-11-30-展示版共享模型与全链路接口校验)进入。历史 v21 融合、逐人模型、共享起点的个人适配和逐人—共享混合各按其模型与评估口径查阅。
- 数学教材、个体差异数据、适配总账、因果性分析、汇报和历史快照见[项目知识与材料索引](MAtt_baseline/analysis/差异报告/00_材料索引.md)。
