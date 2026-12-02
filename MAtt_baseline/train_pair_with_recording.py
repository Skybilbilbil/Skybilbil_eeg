# -*- coding: utf-8 -*-
"""
唯一通用训练入口：S03 / S09 被试内 + 9 人混合（合并后的通用入口）
==================================================
重新训练三个模型（参数与 profile_10 完全一致），在训练过程中系统性采集：
  ① 训练曲线    : 每迭代 train/val loss、train/val acc、每迭代 test acc、每类 test acc
  ② 参数演化    : 各模块可学习参数范数 + SPDNorm 的 gamma/beta 随训练变化
  ③ 特征演化    : 每快照点验证集逐层特征（范数/SPD log-欧氏均值矩阵）
  ④ 注意力演化  : 注意力概率矩阵对角线集中度 + 均值矩阵
  ⑤ 可分性演化  : 切空间特征 silhouette（类间可分性）
  ⑥ 梯度诊断    : 每迭代各层梯度范数
  ⑦ 测试过程    : 每快照点 test acc / 每类 acc / 混淆矩阵

全部保存到 results/<out_dir>/pair_training_*（默认 out_dir=train_pair），不覆盖原 checkpoint。
"""

import sys, json, time, pickle
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

from mAtt.optimizer import MixOptimizer
from mAtt.mAtt import BACKEND_PREFIXES, BCI2A_CHANNELS
from utils.functions import build_matt_model
from analysis.analyze_cross_pipeline import (
    FeatureRecorder, batch_to_vectors, LAYER_ORDER, LAYER_DISP,
    WIN_SAMPLES, STEP_SAMPLES, DEVICE,
    load_preprocessed_dataset, split_train_valid_test, le_mean,
)

print(f'Device: {DEVICE}')

# ============ 命令行参数：空间滤波器个数 / 输出目录 ============
import argparse
_parser = argparse.ArgumentParser()
_parser.add_argument('--n_spatial_filters', type=int, default=22,
                     help='conv1 输出空间滤波器个数（22=基线，10/15=压缩版）')
_parser.add_argument('--d_attn_in', type=int, default=8,
                     help='conv2 输出通道数 = 注意力入口 SPD 维（8=基线；16/22=放宽共享降秩，'
                          'd_attn_out 不变故切空间/分类头维度不变）')
_parser.add_argument('--out_dir', type=str, default='train_pair', help='输出目录名（results/ 下）')
_parser.add_argument('--tag', type=str, default='trainpair', help='checkpoint 文件名前缀')
_parser.add_argument('--channel_gaussian', action='store_true',
                     help='通道加权改用固定 2D 高斯掩膜（C3/Cz/C4 中心，不参与训练）')
_parser.add_argument('--ortho_lambda', type=float, default=0.0,
                     help='Conv1 正交性正则系数 λ（0=关闭），L_reg=λ/2·mean(||WWᵀ-I||²)')
_parser.add_argument('--wd', type=float, default=0.02,
                     help='weight_decay（对 Adam 直接加进梯度；默认=0.02。0.5 已被证实为跨被试准确率塌缩主因）')
_parser.add_argument('--seed', type=int, default=None,
                     help='随机种子（固定 run 可复现；None=不固定，用于多种子统计）')
_parser.add_argument('--sample_ratio', type=float, default=1.0,
                     help='每被试保留比例(分层抽样,默认 1.0)。用于小样本对比,'
                          '如 0.5=每类只留一半试次;train/val/test 同步缩小')
_parser.add_argument('--no_conv2_separable', dest='conv2_separable', action='store_false',
                     help='回退到全连接 conv2。2026-10-30 起默认=深度可分离(dw 1×12 + pw 1×1):'
                          '参数 -78%%、乘加 -79%%、3 seed 实测 -0.77pp(不显著)')
_parser.add_argument('--resample_hz', type=float, default=62.5,
                     help='重采样后采样率(须整除原 fs)。2026-10-30 起默认 62.5Hz:'
                          '12 抽头=192ms、时间-带宽积 4.2,且前端算力降到 8.6%%。'
                          '传 250 即关闭重采样(复现旧结果必须显式传 250)')
_parser.add_argument('--conv2_multiscale', action='store_true',
                     help='将 Conv2 替换为多尺度并联时间滤波器组(1×8/1×16/1×32/空洞1×16)')
_parser.add_argument('--conv2_ms_per_branch', type=int, default=None,
                     help='多尺度每分支输出通道数（None=均分到 d_attn_in；4=扩容后投影回）')
_parser.add_argument('--conv2_ms_specs', type=str, default=None,
                     help='多尺度核长组合 e.g. "8_1,16_1,24_1,24_2"（核长_空洞，逗号分隔）')
_parser.add_argument('--attn_change', type=str, default=None,
                     help='变化感知模式: None=原始匹配 | ref=显式静息参考(A) | diff=时间差分打分(B)')
_parser.add_argument('--attn_prior', type=str, default=None,
                     help='协议先验(逗号分隔,长度=窗口数): 在softmax前对key窗加偏置,'
                          '提升想象段注意力。e.g. "0,0,0.6,0.6,0.6,0.6,0.6,0.6" (win0静息低, win2-7想象高)')
_parser.add_argument('--manifold_change', type=str, default=None,
                     help='SPD 流形"相对变化"特征: None=恒等(绝对SPD) | le_win0=相对窗0静息 | '
                          'le_diff1=一阶时间差分 | le_diff2=二阶时间差分')
_parser.add_argument('--channel_prior_eps', type=float, default=0.0,
                     help='通道权重"先验锚定微调": >0 时每个优化步后把 scale 钳制到 '
                          '先验±eps·先验 的邻域内（仅非 channel_gaussian 模式生效），'
                          '验证"生理先验 + 受限学习"能否保住通道结构')

_parser.add_argument('--dataset', type=str, default='bci2a', choices=['bci2a', 'physionetmi'],
                     help='数据集: bci2a=BCI-IV-2a(9人,250Hz) | physionetmi=PhysionetMI'
                          '(103人,160Hz)。决定 pkl 路径与窗口采样数换算')
_parser.add_argument('--split', type=str, default='samepool',
                     choices=['samepool', 'cross_session'],
                     help='主协议 samepool(默认)=全部公开 trial 按类别分层随机 70/15/15 切分；'
                          '模型不接收 subject_id。cross_session 仅保留为 session 偏移诊断。')
_parser.add_argument('--data_path', type=str, default=None,
                     help='覆盖 pkl 路径(默认按 --dataset 选 saved_data 里那两份)。'
                          '用于评测「换一份预处理后的数据」的对照')
_parser.add_argument('--input_align', type=str, default='ea', choices=['ea', 'raw'],
                     help='输入对齐开关: ea=现行 pkl(逐被试 EA) | raw=用 P^{-1} 还原的非 EA 输入。'
                          '两臂只差一个对齐算子, 用于 EA 对非 EA 的配对消融。')
_parser.add_argument('--mirror_aug', action='store_true',
                     help='镜像翻转增广(仅 bci2a/samepool):训练折逐试次复制一份,左右半球'
                          '同源通道互换+左手<->右手标签互换(脚/舌标签与中线通道不动)。'
                          '把共享的镜像解剖结构作为等变约束写进训练;验证/测试不动。')
_parser.add_argument('--proto_align', type=int, default=0,
                     help='原型对齐(I-5,整改方案§4.2):训练折逐试次整段协方差做 LE 度量 '
                          'K-means 得 K 个 SPD 原型;train/val/test 每试次按最近原型路由,'
                          'X <- P_k^{-1/2} X(逐试次、标签自由、不接收 subject_id)。'
                          '与 --mirror_aug 互斥。0=关闭。')
_parser.add_argument('--conv1_identity', action='store_true',
                     help='conv1 冻结为恒等(权重=单位阵、偏置=0、不训练):不学空间混合,'
                          '下游在电极原空间读。动机=conv1 机制分析:学到的共享空间滤波把'
                          '镜像对称+中线子空间压进病态尾部(cond≈1e3),删掉低四人'
                          '「手 vs 非手」边界的唯一载体(results/conv1_mechanism/)。')
_parser.add_argument('--channel_weight_identity', action='store_true',
                     help='解剖先验通道加权冻结为全 1(fixed_mask 与 scale 全置 1、不训练):'
                          '不删通道、不畸变增益。动机=机制修正:P1/Pz/P2/POz 被先验硬删+增益'
                          '压到 0.3-0.64,恒等对照测得 channel_weight 对低四「手-非手」共享'
                          '可读性 −5.6pp(results/hand_shared_trace/)。')
_parser.add_argument('--raw_cov_stream', action='store_true',
                     help='并联原始任务窗协方差切向量流(22×22 trace 归一 log 上三角展开,'
                          '253 维,固定无参数,不经通道先验/conv/IN):经典 Riemannian 表示与'
                          '深度流在分类头前拼接。动机=results/ceiling_decomposition/:'
                          '任务窗协方差共享 LDA 62.9(低四 49.1)≫ 模型 54–57。')
_parser.add_argument('--n_charts', type=int, default=0,
                     help='可学习多切图流参考点数 K(0=关闭;与 --raw_cov_stream 互斥):'
                          'K 个可学习 SPD 参考点 R_k=W_k W_kᵀ+1e-4·I 的 log 切图坐标'
                          '(每点 253 维)拼进分类头前特征。训练前用训练折协方差 Cholesky '
                          '初始化(仅训练折、seed 抽样);默认可学习,--chart_freeze 冻结为固定臂。'
                          '零训练对照=results/multichart_ceiling/ rand8 家族 64.8。')
_parser.add_argument('--chart_freeze', action='store_true',
                     help='(需 --n_charts>0)固定切图臂:chart_ref 冻结为初始训练折协方差,'
                          '不参与训练;默认(不加本开关)为可学习臂。')
_parser.add_argument('--init_from', type=str, default=None,
                     help='训练前加载完整模型 state_dict(配合 --head_only 实现'
                          '「冻结已训练后端、只重训头」;须与来源 ckpt 架构一致)。')
_parser.add_argument('--head_only', action='store_true',
                     help='冻结除 linear 外全部参数,只训分类头(配合 --raw_cov_stream 用于'
                          '「SGD 头 vs 闭式 LDA 头」对照:同特征上 SGD+CE+选模能到多少)。')
_parser.add_argument('--dropout', type=float, default=0.3,
                     help='dropout 概率(默认 0.3;head_only 对照可设 0)。')
_parser.add_argument('--save_backend', type=str, default=None,
                     help='训练完成后把"后端统一模型"权重(=E2R之后 att2/ract2/tangent/flat/'
                          'dropout/linear/spdnorm/manifold_change 可学习层)单独保存到该路径,'
                          '供以后只改 conv 前端时复用;后端不依赖前端具体实现,只依赖'
                          'c2_out(d_attn_in)/d_attn_out/M 维度')
_parser.add_argument('--load_backend', type=str, default=None,
                     help='构建模型后只加载后端权重(前端 conv/IN/channel_weight 保持随机),'
                          '用于"换前端张量、复用后端"场景。'
                          '注意: 加载的后端必须与当前 d_attn_in/d_attn_out/M 维度一致')
_parser.add_argument('--freeze_backend', action='store_true',
                     help='与 --load_backend 并用:加载后端后冻结全部后端参数'
                          '(requires_grad=False),训练时只更新前端的 conv/IN/channel_weight,'
                          '实现"改进 conv 前端时后端完全不动、无需重训"。')
_parser.add_argument('--iterations', type=int, default=100,
                     help='训练迭代数(默认 100 -> 全量一次约 3.5min;'
                          '历史全部结论是 150,复现历史数字请显式传 --iterations 150)')
_parser.add_argument('--batch_size', type=int, default=128,
                     help='batch size(默认 128:实测吞吐最优,每 epoch 1.43s vs bs64 的 2.13s,'
                          '显存 3.3GB;bs256 每 epoch 反而回落到 1.56s 且占 6.6GB。'
                          '复现历史数字请显式传 --batch_size 64)')
_parser.add_argument('--snap_every', type=int, default=10,
                     help='每 N 迭代拍一次诊断快照(特征/silhouette/注意力);频率越高曲线越密但越慢')
_parser.add_argument('--sil_max', type=int, default=2000,
                     help='silhouette 子采样上限样本数(N²d 复杂度,103人验证集>2000 时分层抽样到该值)')
_parser.add_argument('--grad_probe', action='store_true',
                     help='开启跨被试梯度冲突探针:每个快照点用固定探针批算各被试梯度'
                          '两两 cos 与对齐比 |mean g|/mean|g|,并额外算 subject-silhouette')
_parser.add_argument('--probe_per_subject', type=int, default=48,
                     help='梯度探针每被试抽取的试次数(探针批全程固定,不参与训练)')
_parser.add_argument('--skip_within', action='store_true',
                     help='跳过 S03/S09 被试内两个模型(纯 cross_mix 诊断用,省 2/3 时间)')
_parser.add_argument('--norm', type=str, default='in', choices=['in', 'bn'],
                     help='归一化层: in=InstanceNorm(历史默认,无 running stats) | '
                          'bn=BatchNorm(有 running stats,可用于目标批统计量重算)')
_parser.add_argument('--bn_recalib', action='store_true',
                     help='(需 --norm bn)逐被试重算 BN running stats(用目标被试的无标签'
                          '试次,不改任何权重),再在该被试上评估 —— 即"BN trick"的可部署版本')
_parser.add_argument('--max_subjects', type=int, default=0,
                     help='只用前 N 个被试(0=全部),用于 N-标度律实验')
_parser.add_argument('--subjects', type=str, default='',
                     help='仅用指定被试进行 cross_mix 子集实验(逗号分隔,1-based);'
                          '在全体数据固定 70/15/15 切分后筛选,空=全部')
_args = _parser.parse_args()
N_SPATIAL_FILTERS = _args.n_spatial_filters
TAG = _args.tag
CHANNEL_GAUSSIAN = _args.channel_gaussian
ORTHO_LAMBDA = _args.ortho_lambda
WD = _args.wd
CONV2_MULTISCALE = _args.conv2_multiscale
CONV2_MS_PER_BRANCH = _args.conv2_ms_per_branch
CONV2_MS_SPECS = (tuple((int(k), int(d)) for k, d in
                        (s.split('_') for s in _args.conv2_ms_specs.split(',')))
                  if _args.conv2_ms_specs else None)
ATTN_CHANGE = _args.attn_change
ATTN_PRIOR = (tuple(float(v) for v in _args.attn_prior.split(','))
              if _args.attn_prior else None)
if ATTN_PRIOR is not None and len(ATTN_PRIOR) < 8:
    print(f'[WARN] attn_prior 长度 {len(ATTN_PRIOR)} < 窗口数, 末窗可能缺值')
MANIFOLD_CHANGE = _args.manifold_change
CHANNEL_PRIOR_EPS = _args.channel_prior_eps
DATASET_NAME = _args.dataset
SAVE_BACKEND_PATH = _args.save_backend
LOAD_BACKEND_PATH = _args.load_backend
FREEZE_BACKEND = _args.freeze_backend
ITERATIONS = _args.iterations
SAMPLE_RATIO = _args.sample_ratio
BS = _args.batch_size
SNAP_EVERY = _args.snap_every
SIL_MAX = _args.sil_max
GRAD_PROBE = _args.grad_probe
PROBE_PER_SUBJECT = _args.probe_per_subject
SKIP_WITHIN = _args.skip_within
SPLIT = _args.split
INPUT_ALIGN = _args.input_align
MIRROR_AUG = _args.mirror_aug
PROTO_ALIGN = _args.proto_align
CONV1_IDENTITY = _args.conv1_identity
CHANNEL_WEIGHT_IDENTITY = _args.channel_weight_identity
RAW_COV_STREAM = _args.raw_cov_stream
N_CHARTS = _args.n_charts
CHART_FREEZE = _args.chart_freeze
if N_CHARTS > 0 and RAW_COV_STREAM:
    raise SystemExit('[错误] --n_charts 与 --raw_cov_stream 互斥')
if CHART_FREEZE and N_CHARTS <= 0:
    raise SystemExit('[错误] --chart_freeze 需搭配 --n_charts>0')
HEAD_ONLY = _args.head_only
INIT_FROM_PATH = _args.init_from
if MIRROR_AUG and PROTO_ALIGN:
    raise SystemExit('[错误] --mirror_aug 与 --proto_align 互斥(单变量纪律)')
MAX_SUBJECTS = _args.max_subjects
SUBJECT_IDS = ([int(x) - 1 for x in _args.subjects.split(',') if x.strip()]
               if _args.subjects.strip() else [])
if SUBJECT_IDS and MAX_SUBJECTS > 0:
    raise SystemExit('[错误] --subjects 与 --max_subjects 不能同时使用')
if SUBJECT_IDS:
    SUBJECT_IDS = sorted(set(SUBJECT_IDS))
NORM_TYPE = _args.norm
BN_RECALIB = _args.bn_recalib
if FREEZE_BACKEND and not LOAD_BACKEND_PATH:
    print('[WARN] --freeze_backend 未搭配 --load_backend,无后端可冻结,已忽略')

OUT_DIR = BASE / 'results' / _args.out_dir
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEED = _args.seed
if SEED is not None:
    import random
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
print(f'[配置] n_spatial_filters={N_SPATIAL_FILTERS} channel_gaussian={CHANNEL_GAUSSIAN} '
      f'ortho_lambda={ORTHO_LAMBDA} conv2_multiscale={CONV2_MULTISCALE} '
      f'per_branch={CONV2_MS_PER_BRANCH} specs={CONV2_MS_SPECS}, '
      f'输出目录: {OUT_DIR}')

# 数据集相关：pkl 路径 / 采样率 / 窗口采样数（bci2a=250Hz, physionetmi=160Hz，
# 窗长秒数与 bci2a 一致 1.5s/0.75s，只换算采样点）
if DATASET_NAME == 'physionetmi':
    DATA_PATH = str(BASE.parent / 'saved_data' / 'preprocessed_data_moabb_raw_ica.pkl')
    FS = 160
else:
    DATA_PATH = str(BASE.parent / 'saved_data' / 'preprocessed_data_bci2a_raw_ica.pkl')
    FS = 250
if _args.data_path:
    DATA_PATH = _args.data_path
# --resample_hz: 降到原 fs 的 1/k（载入后整数抽取，pkl 不动）。窗长按秒不变，
# 故 WIN/STEP 随之变小，M 仍为 5。默认 None = 保持原采样率。
FS_BASE = FS
if _args.resample_hz:
    FS = float(_args.resample_hz)
    ratio = FS_BASE / FS
    if not (0 < FS <= FS_BASE) or abs(ratio - round(ratio)) > 1e-9:
        raise SystemExit(f'[错误] --resample_hz 必须能整除 {FS_BASE}（如 125 / 62.5）')
WIN_SAMPLES = int(round(1.5 * FS))    # 窗长 1.5s
STEP_SAMPLES = int(round(0.75 * FS))  # 步长 0.75s（50% 重叠）
if SPLIT == 'cross_session' and DATASET_NAME != 'bci2a':
    raise SystemExit('[错误] --split cross_session 只支持 bci2a (physionetmi 无 session 结构)')
print(f'[数据集] {DATASET_NAME}: fs={FS}Hz, win={WIN_SAMPLES}点({WIN_SAMPLES/FS:.2f}s), '
      f'step={STEP_SAMPLES}点({STEP_SAMPLES/FS:.2f}s)')
print(f'[切分口径] --split {SPLIT}: ' + (
    'session0 训练/验证 + session1 标签隔离测试（诊断口径；当前 EA 为转导式）'
    if SPLIT == 'cross_session' else
    '全部公开 trial 按类别分层随机 70/15/15（主协议）'))
N_CLASSES = 4
D_ATTN_IN, D_ATTN_OUT = _args.d_attn_in, 8
PAIR_SUBJECTS = [3, 9]

ITERATIONS = _args.iterations
LR = 5e-4
GRAD_CLIP = 1.0
LOCAL_RADIUS = 6      # 全连接注意力（实际 M=5 时覆盖全部窗口）；保留原注意力机制的完整交互
DROP_PROB = _args.dropout   # dropout（验证过的折中值：0.5 偏重，0.3 平衡效果与正则）
TEST_EVERY = 5

# 参数分组（用于参数演化）
PARAM_GROUPS = [
    ('channel_weight.scale', '通道加权scale'),
    ('conv1.weight', 'Conv1核'),
    ('In1.', 'InstNorm1'),
    ('conv2.weight', 'Conv2核'),
    ('conv2.bias', 'Conv2偏置'),
    ('In2.', 'InstNorm2'),
    ('spdnorm.gamma', 'SPDNorm.gamma'),
    ('spdnorm.beta', 'SPDNorm.beta'),
    ('att2.', '注意力模块'),
    ('linear.weight', '分类器W'),
    ('linear.bias', '分类器b'),
]


def _session_index(y):
    """单被试内的 session 标签: 类内前半 = session 0train, 后半 = session 1test。

    依据 moabb_loader_bci2a.py:87-97 —— 两个 session 的 raw 用 sorted(sessions)
    顺序拼接(0train → 1test)后再按时间顺序 epoch, 所以类内试次顺序 = session 顺序。
    每 session 每类 72 试次, 故类内 144 个试次前 72/后 72 即两个 session。

    ⚠ 只对【单个被试】的标签数组成立。跨被试拼接的 y_all 上, 同一类别的索引
    会横跨全部被试, np.unique(y) 分不出被试边界 → session 标签全错。
    所以 y_all 必须逐被试调用本函数后再拼接(见 load_data)。
    """
    sess = np.zeros(len(y), dtype=np.int64)
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        if len(idx) % 2:
            raise ValueError(f'类别 {c} 有 {len(idx)} 个试次(奇数), 无法按 session 对半分')
        sess[idx[len(idx) // 2:]] = 1
    return sess


def split_by_session(X, y, sess, valid_ratio=0.25, random_state=42, others=None):
    """跨 session 切分: session1 全部作测试, session0 内再切 train/valid。

    sess 由调用方给出(必须逐被试算 _session_index 再拼接, 见 load_data)。
    返回格式与 split_train_valid_test 完全一致(6 + 3*len(others) 项),
    以便 main() 里两条路径共用同一套解包代码。
    """
    from sklearn.model_selection import train_test_split
    assert len(sess) == len(y), 'session 标签长度与标签数组不一致'
    m0, m1 = np.where(sess == 0)[0], np.where(sess == 1)[0]
    parts = [X] + (list(others) if others else [])
    o = train_test_split(*[p[m0] for p in parts], y[m0],
                         test_size=valid_ratio, stratify=y[m0],
                         random_state=random_state)
    # o: X_tr, X_va, o1_tr, o1_va, ..., y_tr, y_va
    ret = [o[0], o[-2], o[1], o[-1], X[m1], y[m1]]
    for i, (ot, ov) in enumerate(zip(o[2:-2:2], o[3:-2:2])):
        ret += [ot, ov, others[i][m1]]
    return ret


def load_data():
    subject_data, metadata = load_preprocessed_dataset(DATA_PATH,
                                                       sample_ratio=SAMPLE_RATIO)
    if INPUT_ALIGN == 'raw':
        if not metadata:
            raise SystemExit('[错误] --input_align raw 需要 subject_metadata.ea_matrix')
        raw = []
        for i, (X, y) in enumerate(subject_data):
            P = np.asarray(metadata[i]['ea_matrix'], dtype=np.float64)
            Xr = np.einsum('ij,njt->nit', np.linalg.inv(P),
                           np.asarray(X, dtype=np.float64))
            raw.append((Xr.astype(np.float32), y))
        subject_data = raw
        print('[input_align] raw: X <- P^{-1} X（逐被试逆 EA，同一切分）')
    if MAX_SUBJECTS > 0:
        subject_data = subject_data[:MAX_SUBJECTS]
    if _args.resample_hz:
        from scipy.signal import resample_poly
        down = int(round(FS_BASE / FS))
        subject_data = [(resample_poly(np.asarray(X, dtype=np.float32), 1, down,
                                       axis=-1).astype(np.float32), y)
                        for X, y in subject_data]
        print(f'[重采样] {FS_BASE} -> {FS:g} Hz（1/{down} 抽取，Kaiser 抗混叠）')
    T = subject_data[0][0].shape[-1]
    M = (T - WIN_SAMPLES) // STEP_SAMPLES + 1
    splits = {}
    for sid in PAIR_SUBJECTS:
        if sid > len(subject_data):      # --max_subjects 截断后跳过不存在的被试
            continue
        if SUBJECT_IDS and (sid - 1) not in SUBJECT_IDS:
            continue
        X, y = subject_data[sid - 1]
        if SPLIT == 'cross_session':
            # 跨 session: session0 训/验、session1 测(不再丢弃一半数据)
            X_tr, y_tr, X_va, y_va, X_te, y_te = split_by_session(X, y, _session_index(y))
        else:
            X_tr, y_tr, X_va, y_va, X_te, y_te = split_train_valid_test(
                X, y, train_ratio=0.70, valid_ratio=0.15, random_state=42)
        splits[sid] = (X_tr, y_tr, X_va, y_va, X_te, y_te)
    X_all = np.concatenate([subject_data[s - 1][0] for s in range(1, len(subject_data) + 1)], axis=0)
    y_all = np.concatenate([subject_data[s - 1][1] for s in range(1, len(subject_data) + 1)], axis=0)
    sub_all = np.concatenate([np.full(len(subject_data[s - 1][1]), s - 1, dtype=np.int64)
                              for s in range(1, len(subject_data) + 1)], axis=0)
    # samepool 是主协议：全池拼接后按类别分层随机 70/15/15；原 A0T/A0E
    # 不再决定边界。cross_session 仅保留为 session 偏移诊断。
    # others=sub_all 仅随 X/y 同步切分，供梯度分组和逐被试诊断使用。
    if SPLIT == 'cross_session':
        # session 标签必须逐被试算再拼接: y_all 上同类索引横跨全部被试
        sess_all = np.concatenate([_session_index(subject_data[s - 1][1])
                                   for s in range(1, len(subject_data) + 1)])
        cross = split_by_session(X_all, y_all, sess_all, others=[sub_all])
        n_sub_te = len(np.unique(cross[8]))
        if n_sub_te != len(subject_data):
            raise RuntimeError(
                f'测试集只覆盖 {n_sub_te}/{len(subject_data)} 个被试 — session 切分有误')
    else:
        cross = split_train_valid_test(X_all, y_all, train_ratio=0.70,
                                       valid_ratio=0.15, random_state=42,
                                       others=[sub_all])
    if SUBJECT_IDS:
        if SPLIT != 'samepool':
            raise SystemExit('[错误] --subjects 子集筛选目前只支持 --split samepool')
        keep = set(SUBJECT_IDS)
        tr = np.isin(cross[6], list(keep))
        va = np.isin(cross[7], list(keep))
        te = np.isin(cross[8], list(keep))
        cross = [cross[0][tr], cross[1][tr], cross[2][va], cross[3][va],
                 cross[4][te], cross[5][te], cross[6][tr], cross[7][va], cross[8][te]]
    if PROTO_ALIGN:
        if DATASET_NAME != 'bci2a' or SPLIT != 'samepool':
            raise SystemExit('[错误] --proto_align 目前只支持 bci2a + samepool')

        def trial_le(Xb):
            """逐试次整段协方差的 log 嵌入 (n,484):K-means 与 LE 距离的公共底座。"""
            Xc = np.asarray(Xb, dtype=np.float64)
            Xc = Xc - Xc.mean(axis=-1, keepdims=True)
            C = np.einsum('nct,ndt->ncd', Xc, Xc) / Xc.shape[-1]
            w, V = np.linalg.eigh(C)
            L = np.einsum('nij,nj,nkj->nik', V, np.log(np.maximum(w, 1e-12)), V)
            return L.reshape(len(L), -1)

        from sklearn.cluster import KMeans
        Ltr = trial_le(cross[0])
        km = KMeans(n_clusters=PROTO_ALIGN, n_init=10, random_state=0).fit(Ltr)
        centers = km.cluster_centers_                       # (K,484) = LE 重心
        u, U = np.linalg.eigh(centers.reshape(-1, 22, 22))  # 对称,可批量对角化
        Wp = np.einsum('nij,nj,nkj->nik', U, 1.0 / np.sqrt(np.maximum(u, 1e-12)), U)
        tr = np.einsum('nii->n', np.einsum('nij,nj,nkj->nik', U, u, U))
        Wp = Wp * np.sqrt(np.maximum(tr, 1e-12) / 22.0)[:, None, None]  # 恢复整体尺度
        print('[proto_align] K=%d, 训练折簇大小 %s' % (
            PROTO_ALIGN, np.bincount(km.labels_).tolist()), flush=True)
        ytr = np.asarray(cross[1])
        for k in range(PROTO_ALIGN):
            mk = km.labels_ == k
            print('  簇%d: 逐类占比 %s' % (
                k, np.round(np.bincount(ytr[mk], minlength=4) / max(mk.sum(), 1), 3).tolist()),
                flush=True)

        def route_whiten(Xb):
            L = trial_le(Xb)
            kk = np.argmin(((L[:, None, :] - centers[None]) ** 2).sum(-1), axis=1)
            Xa = np.einsum('nij,njt->nit', Wp[kk], np.asarray(Xb, dtype=np.float64))
            return Xa.astype(np.float32), kk

        for pos in (0, 2, 4):                               # train/valid/test 的 X
            cross[pos], _ = route_whiten(cross[pos])
        print('[proto_align] train/valid/test 已按最近原型路由白化', flush=True)
    if MIRROR_AUG:
        if DATASET_NAME != 'bci2a' or SPLIT != 'samepool':
            raise SystemExit('[错误] --mirror_aug 目前只支持 bci2a + samepool')
        pairs = [('FC3', 'FC4'), ('FC1', 'FC2'), ('C5', 'C6'), ('C3', 'C4'),
                 ('C1', 'C2'), ('CP3', 'CP4'), ('CP1', 'CP2'), ('P1', 'P2')]
        ch = {n: i for i, n in enumerate(BCI2A_CHANNELS)}
        perm = np.arange(len(BCI2A_CHANNELS))
        for a, b in pairs:
            perm[ch[a]], perm[ch[b]] = ch[b], ch[a]
        fmap = np.array([1, 0, 2, 3])       # left<->right; feet/tongue 不变
        n0 = len(cross[1])
        cross = [np.concatenate([cross[0], np.asarray(cross[0])[:, perm]], 0),
                 np.concatenate([cross[1], fmap[np.asarray(cross[1])]], 0),
                 cross[2], cross[3], cross[4], cross[5],
                 np.concatenate([cross[6], cross[6]], 0), cross[7], cross[8]]
        print('[mirror_aug] 训练折加倍: %d -> %d 试次(左右通道互换+手类标签互换)'
              % (n0, len(cross[1])), flush=True)
    print(f'[cross_mix 切分/{SPLIT}] train {len(cross[1])} / valid {len(cross[3])} / '
          f'test {len(cross[5])} 试次, 测试集覆盖 {len(np.unique(cross[8]))} 个被试'
          + (', 全部来自 session1' if SPLIT == 'cross_session' else ', 全部公开 trial 随机分层'))
    return subject_data, T, M, splits, cross


def make_loaders(X_tr, y_tr, X_va, y_va, X_te, y_te, bs=BS,
                 s_tr=None, s_va=None, s_te=None):
    def tl(X, y, shuffle, s=None):
        if s is not None:
            ds = torch.utils.data.TensorDataset(
                torch.Tensor(X).unsqueeze(1), torch.Tensor(y).long(), torch.Tensor(s).long())
        else:
            ds = torch.utils.data.TensorDataset(
                torch.Tensor(X).unsqueeze(1), torch.Tensor(y).long())
        # pin_memory：GPU 训练时锁页缓冲，配合 non_blocking 异步传输提速；
        # 数据已驻留内存(TensorDataset)，num_workers 仅选 2 避免多余进程开销。
        return torch.utils.data.DataLoader(
            ds, batch_size=bs, shuffle=shuffle,
            pin_memory=True,
            num_workers=0 if DEVICE.type == 'cpu' else 2,
            persistent_workers=True if DEVICE.type == 'cuda' else False)
    return (tl(X_tr, y_tr, True, s_tr), tl(X_va, y_va, False, s_va),
            tl(X_te, y_te, False, s_te))


def _match_param(key, name):
    """参数分组匹配。普通前缀 startswith；conv2 需跨多尺度分支聚合
    （conv2.weight/conv2.bias 会漏掉 conv2.convs.N.weight/bias → 改成通配 *）。"""
    if key in ('conv2.weight', 'conv2.bias'):
        suffix = key.split('.')[-1]                    # weight / bias
        # 可分离版的键是 conv2.dw_weight / pw_weight（不以 '.weight' 结尾），
        # 故这里匹配后缀而不带前导点；全连接版 conv2.weight 仍命中 name == key。
        return (name == key) or (name.startswith('conv2.') and name.endswith(suffix))
    return name.startswith(key)


def param_snapshot(net):
    """记录各模块参数范数 + SPDNorm 仿射"""
    snap = {}
    for key, disp in PARAM_GROUPS:
        if key == 'channel_weight.scale':
            # scale 可能是 Parameter（可学习）或 buffer（高斯固定），统一直接读取
            s = net.channel_weight.scale.detach()
            snap[disp] = float(s.norm().item()) if s.numel() > 0 else 0.0
            continue
        tot = 0.0
        for name, p in net.named_parameters():
            if _match_param(key, name):
                tot += float(p.detach().norm().item() ** 2)
        snap[disp] = float(np.sqrt(tot)) if tot > 0 else 0.0
    spd = net.spdnorm
    snap['SPDNorm_gamma'] = float(spd.gamma.item())
    snap['SPDNorm_beta'] = float(spd.beta.item())
    snap['channel_scale'] = [float(v) for v in net.channel_weight.scale.detach().cpu().tolist()]
    return snap


def grad_snapshot(net):
    """记录各模块梯度范数"""
    snap = {}
    for key, disp in PARAM_GROUPS:
        tot = 0.0
        for name, p in net.named_parameters():
            if _match_param(key, name) and p.grad is not None:
                tot += float(p.grad.norm().item() ** 2)
        snap[disp] = float(np.sqrt(tot)) if tot > 0 else 0.0
    return snap


def _build_probe_batches(tr_ld, per_subject, n_subjects):
    """固定一批"梯度探针"试次：每个被试 per_subject 个，全程不变。

    只多走一遍训练 loader（不参与训练、不改梯度），使不同迭代的 cos 可比。
    loader 必须携带被试归属（第 3 列），否则返回 None。
    """
    buckets = {}
    for batch in tr_ld:
        if len(batch) <= 2:
            return None
        x, y, s = batch[0], batch[1].numpy(), batch[2].numpy()
        for i in range(len(y)):
            b = buckets.setdefault(int(s[i]), [[], []])
            if len(b[0]) < per_subject:
                b[0].append(x[i:i + 1])
                b[1].append(int(y[i]))
        if len(buckets) >= n_subjects and all(len(v[0]) >= per_subject
                                             for v in buckets.values()):
            break
    return {sid: (torch.cat(xs).to(DEVICE), torch.tensor(ys, device=DEVICE))
            for sid, (xs, ys) in buckets.items()}


# 梯度冲突探针的参数分组：前端 conv1/conv2 与"共享后端"分开看
_PROBE_GROUPS = {
    'conv1': lambda n: n.startswith('conv1'),
    'conv2': lambda n: n.startswith('conv2'),
    'backend': lambda n: n.startswith(BACKEND_PREFIXES),
    'all': lambda n: True,
}


def grad_conflict_probe(net, probe):
    """量化跨被试梯度冲突（"期望梯度是否被互斥方向抵消"的直接测量）。

    对被试 s 在固定探针批上算 g_s = ∇_θ L_s，定义
      非对角 cos 均值 μ_cos：≈0 = 方向近似正交(纯冲突)，=1 = 完全同向；
      对齐比 |mean_s g_s| / mean_s |g_s|：K 个正交梯度时 ≈1/√K，完全同向 =1。
    在 eval 模式取梯度（关 dropout），测期望梯度方向而非单步噪声；
    用 autograd.grad 而非 backward，不污染 .grad，训练不受影响。
    """
    was_training = net.training
    net.eval()
    named = [(n, p) for n, p in net.named_parameters() if p.requires_grad]
    params = [p for _, p in named]
    # 每个参数张量在展平梯度里的列区间：只做一次 backward 再按分组切列
    # （若每个分组各 backward 一次，计算图在第一次后即被释放会直接报错）
    sizes = [p.numel() for p in params]
    offs = np.concatenate([[0], np.cumsum(sizes)])

    vecs = []
    for sid in sorted(probe):
        xb, yb = probe[sid]
        loss = nn.CrossEntropyLoss()(net(xb), yb)
        grads = torch.autograd.grad(loss, params, allow_unused=True)
        vecs.append(torch.cat([
            (g if g is not None else torch.zeros_like(p)).reshape(-1)
            for g, p in zip(grads, params)]).detach())
    G_all = torch.stack(vecs)                                  # (K, P_total)

    out = {}
    for gname, pred in _PROBE_GROUPS.items():
        sel = [i for i, (n, _) in enumerate(named) if pred(n)]
        if not sel:
            continue
        cols = torch.as_tensor(
            np.concatenate([np.arange(int(offs[i]), int(offs[i + 1])) for i in sel]),
            device=G_all.device)
        G = G_all.index_select(1, cols)
        Gn = G / (G.norm(dim=1, keepdim=True) + 1e-12)
        C = Gn @ Gn.T
        k = C.shape[0]
        C0 = C.clone()
        C0.fill_diagonal_(0.0)
        off_diag = C0[C0 != 0]
        row_mean = C0.sum(1) / max(k - 1, 1)
        g = {
            'subjects': sorted(probe),
            'mean_cos': float(C0.sum() / max(k * (k - 1), 1)),
            'std_cos': float(off_diag.std()) if k > 1 else 0.0,
            'min_cos': float(off_diag.min()) if k > 1 else 0.0,
            'max_cos': float(off_diag.max()) if k > 1 else 0.0,
            'align_ratio': float(G.mean(0).norm() / (G.norm(dim=1).mean() + 1e-12)),
            'grad_norm_mean': float(G.norm(dim=1).mean()),
            'cos_row_mean': row_mean.cpu().numpy().tolist(),
        }
        if k <= 24:            # 103 人时不落全矩阵,避免 JSON 爆炸
            g['cos_matrix'] = C.cpu().numpy().tolist()
        out[gname] = g
    net.zero_grad(set_to_none=True)
    if was_training:
        net.train()
    return out


def feature_snapshot(net, loader, M):
    """验证集逐层特征统计 + 注意力 + 切空间 silhouette"""
    recorder = FeatureRecorder(net)
    raw = {}
    att_probs = []
    feats_tan = []
    labels = []
    sub_ids = []
    net.eval()
    with torch.no_grad():
        for batch in loader:
            xb = batch[0].to(DEVICE)
            recorder.clear()
            net(xb)
            labels.append(batch[1].numpy())
            if len(batch) > 2:
                sub_ids.append(batch[2].numpy())
            for name, _, _ in LAYER_ORDER:
                if name in recorder.features:
                    raw.setdefault(name, []).append(recorder.features[name].float())
            spd_norm = recorder.features.get('spdnorm')
            if spd_norm is not None:
                att_probs.append(net.att2.attention_prob(spd_norm.to(DEVICE)).cpu().numpy())
            tan = recorder.features.get('tangent.vec')
            if tan is not None:
                b = tan.shape[0] // M
                feats_tan.append(tan.reshape(b, M * tan.shape[1]).numpy())
    labels = np.concatenate(labels)
    subs = np.concatenate(sub_ids) if sub_ids else None
    recorder.remove()
    att_mean = np.mean(np.concatenate(att_probs), axis=0) if att_probs else None

    stats = {}
    for name, _, _ in LAYER_ORDER:
        if name not in raw:
            continue
        t = torch.cat(raw[name], dim=0).float()
        vecs, mats = batch_to_vectors(name, t, M)
        stats[name] = {
            'norm_mean': float(np.linalg.norm(vecs, axis=1).mean()),
            'centroid_norm': float(np.linalg.norm(vecs.mean(0))),
        }
        if mats is not None:
            stats[name]['logeu_mean'] = le_mean(mats)

    sil = None
    sil_sub = None
    if feats_tan and len(np.unique(labels)) >= 2:
        from sklearn.metrics import silhouette_score
        try:
            # silhouette 是 O(N²·d):全量混合验证集 N≈9270、d≈1265 时单次 ~1.1e11 flop,
            # 是快照最大开销。>2000 样本时按类分层子采样到 2000,估算值误差 <1pp,
            # 不影响"分离度≈0 / 高于被试内"这类量级判断。
            feats_t = np.concatenate(feats_tan)
            idx = None
            if len(feats_t) > SIL_MAX:
                uniq, counts = np.unique(labels, return_counts=True)
                rng = np.random.RandomState(42)
                idx = np.concatenate([
                    rng.choice(np.where(labels == u)[0], size=min(c, SIL_MAX // len(uniq)),
                               replace=False) for u, c in zip(uniq, counts)
                ])
                feats_t, labels_s = feats_t[idx], labels[idx]
            else:
                labels_s = labels
            sil = float(silhouette_score(feats_t, labels_s))
            # 同一份特征换被试标签:s_sub 远高于 s_class 即说明特征主要编码
            # "身份"而非"类别"(身份记忆假说的直接量纲)
            if subs is not None and len(np.unique(subs)) >= 2:
                sil_sub = float(silhouette_score(
                    feats_t, subs if idx is None else subs[idx]))
        except Exception:
            sil = None
    return stats, att_mean, sil, sil_sub


def accuracy(net, loader):
    net.eval()
    correct = total = 0
    with torch.no_grad():
        for batch in loader:
            xb, yb = batch[0].to(DEVICE), batch[1].to(DEVICE)
            out = net(xb)
            correct += (out.argmax(1) == yb).sum().item()
            total += len(yb)
    return correct / max(total, 1)


def accuracy_per_subject_recalib(net, loader):
    """BN trick 的逐被试版本(零标签适配)。

    对测试集里的每个被试:把 BN 的 running stats 重置回训练态,再用**该被试自己的
    试次**(不需要标签)在 train() 模式下前向一遍,让 BN 统计量适配到他身上,然后评估。
    全程不改任何权重;结束后恢复全局统计量。这正是文献里"在目标数据上重算归一化
    统计量"的可部署形式 —— 部署时拿到新被试的一批试次即可,无需重训。
    """
    if not any(isinstance(m, nn.BatchNorm2d) for m in net.modules()):
        return float('nan')
    groups = {}
    for batch in loader:
        xb, yb, sb = batch[0], batch[1], batch[2]
        for s in torch.unique(sb):
            m = (sb == s)
            groups.setdefault(int(s), []).append(
                (xb[m].to(DEVICE), yb[m].to(DEVICE)))
    bns = [m for m in net.modules() if isinstance(m, nn.BatchNorm2d)]
    saved = [(b.running_mean.clone(), b.running_var.clone(),
              b.num_batches_tracked.clone()) for b in bns]
    correct = total = 0
    try:
        for s, chunks in groups.items():
            for b, (rm, rv, nt) in zip(bns, saved):
                b.running_mean.copy_(rm); b.running_var.copy_(rv)
                b.num_batches_tracked.copy_(nt)
            net.train()                       # 让 BN 用该被试的数据更新 running stats
            with torch.no_grad():
                for xb, yb in chunks:
                    net(xb)
            net.eval()
            with torch.no_grad():
                for xb, yb in chunks:
                    correct += (net(xb).argmax(1) == yb).sum().item()
                    total += len(yb)
    finally:
        for b, (rm, rv, nt) in zip(bns, saved):
            b.running_mean.copy_(rm); b.running_var.copy_(rv)
            b.num_batches_tracked.copy_(nt)
        net.eval()
    return correct / max(total, 1)


def per_class_acc_conf(net, loader, n_classes=N_CLASSES):
    net.eval()
    conf = np.zeros((n_classes, n_classes), dtype=int)
    with torch.no_grad():
        for batch in loader:
            xb, yb = batch[0].to(DEVICE), batch[1].to(DEVICE)
            pred = net(xb).argmax(1).cpu().numpy()
            for i, j in zip(yb.cpu().numpy(), pred):
                conf[i, j] += 1
    acc = conf.diagonal() / conf.sum(axis=1).clip(1)
    return acc.tolist(), conf.tolist()


def conv1_ortho_penalty(net, lam):
    """Conv1 滤波器正交性正则：L_reg = λ/2 · ||W Wᵀ − I||_F²

    W 为 (n_sp, 22)（每个空间滤波器是一个 22 维通道向量），WWᵀ 是 n_sp×n_sp，
    强制滤波器两两正交且单位范数（满秩、不缩水）。注意：正交约束是 WWᵀ=I 而非
    WᵀW=I —— 后者是 22×22 且秩 ≤ n_sp < 22，数学上无法等于单位阵。
    用 Frobenius 范数平方（各元素平方和，与用户公式一致）；λ=0.02 时初始
    惩罚约 0.13（≈ CE 的 10%），足以抵抗跨被试的滤波器塌缩又不压制分类。
    """
    if lam <= 0:
        return 0.0
    w = net.conv1.weight
    w = w.view(w.shape[0], -1)               # (n_sp, 22)
    g = w @ w.t()                            # (n_sp, n_sp)
    eye = torch.eye(g.shape[0], device=g.device)
    return 0.5 * lam * ((g - eye) ** 2).sum()


def _infer_windows(net, tr_ld):
    """推断真实窗口数 m（卷积会改变时序长度，硬编码 M 可能与实际不符）

    取一个 mini-batch 前向到 att2，经 shape 返回获取实际窗口数。
    仅用于记录/切片语义（feature_snapshot），与 LazyLinear 的分类器输入维解耦。
    """
    net.eval()
    with torch.no_grad():
        for batch in tr_ld:
            probe_b = batch[0].to(DEVICE)
            break
        x = net.channel_weight(probe_b) if net.channel_weight is not None else probe_b
        x = net.conv1(x)
        x = net.In1(x)
        x = net.conv2(x)
        x = net.In2(x)
        spd = net.ract1(x); spd = net.spdnorm(spd)
        _, shape = net.att2(spd)
        return int(shape[1])


# '后端统一模型'：E2R 之后所有可学习层（注意力+切空间+分类头+流形对齐）。
# 边界前缀集合由 mAtt.py 的 BACKEND_PREFIXES 统一定义（勿在此重复维护，
# 否则改一处会与模型层失联）。
# 前端(conv1/In1/conv2/In2/channel_weight)换成任何同输出通道数实现后，
# 此后端权重可直接复用 —— 后端输入是 SPD 协方差，不关心前端卷积如何产生。


def extract_backend_state(net):
    """从模型 state_dict 抽出后端权重（后端前缀下所有 tensor，含 Buffer——
    如 tangent 的索引掩码 spdnorm 的 running stats，这些 eval 时必须一致）。"""
    backend = {}
    for k, v in net.state_dict().items():
        if k.startswith(BACKEND_PREFIXES) and hasattr(v, 'dtype'):
            backend[k] = v
    return backend


def load_backend_state(net, path, freeze=False):
    """把后端权重加载进模型（strict=False 只匹配存在的键）；返回加载失败报告。

    freeze=True 时在加载后把全部后端参数 requires_grad=False
    （优化器已用 filter(requires_grad) 构建,冻结参数不进优化器,
    训练只更新前端 conv/IN/channel_weight → “换前端、后端不动”）。
    """
    try:
        ckpt = torch.load(path, map_location=DEVICE, weights_only=True)
    except Exception:
        # filters: 老式 pickle（含 Buffer/UninitializedParameter）回退明文加载
        ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    if not isinstance(ckpt, dict) or not any(k.startswith(BACKEND_PREFIXES) for k in ckpt):
        raise ValueError(f'{path} 不是后端权重文件（应含 att2.*/linear.* 等键）')
    missing, unexpected = net.load_state_dict(ckpt, strict=False)
    miss_bk = [k for k in missing if k.startswith(BACKEND_PREFIXES)]
    if miss_bk:
        print(f'[WARN] load_backend: 后端键缺失/维度不符 {len(miss_bk)} 个: {miss_bk[:5]}...')
    if unexpected:
        print(f'[WARN] load_backend: 多余键 {len(unexpected)} 个（忽略）')
    if freeze:
        n_frozen = 0
        for k, p in net.named_parameters():
            if k.startswith(BACKEND_PREFIXES):
                p.requires_grad = False
                n_frozen += 1
        print(f'[load_backend] 冻结后端参数 {n_frozen} 个（只训练前端 conv/IN/channel_weight）')
    print(f'[load_backend] {path} → 加载后端权重（前端保持随机）')
    return miss_bk, unexpected


def train_with_record(tag, net, tr_ld, va_ld, te_ld, M, ckpt_prefix,
                      ortho_lambda=ORTHO_LAMBDA, channel_prior=None,
                      channel_prior_eps=0.0, save_backend_on_best=False, probe=None):
    """训练一个模型并全程记录过程数据。save_backend_on_best=True 时在最优
    val_acc 处把后端统一模型权重存到 SAVE_BACKEND_PATH（仅主模型用）。"""
    if channel_prior_eps > 0 and channel_prior is not None:
        print(f'   [通道先验锚定] eps={channel_prior_eps}, '
              f'scale 每步钳制在 先验±{channel_prior_eps}·先验')
    print(f'\n===== 训练 {tag} =====')
    t0 = time.time()
    m_real = _infer_windows(net, tr_ld)
    if m_real and m_real != M:
        print(f'   [窗口数修正] M={M} → 实际 m={m_real}（卷积后时序长度变化导致）')
        M = m_real
    CE = nn.CrossEntropyLoss()
    base_opt = torch.optim.Adam(filter(lambda p: p.requires_grad, net.parameters()), lr=LR, weight_decay=WD)
    opt = MixOptimizer(base_opt)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(base_opt, T_max=ITERATIONS)

    rec = {'n_windows': M,
           'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': [],
           'test_acc': [], 'lr': [], 'grad': [], 'params': [], 'features': [],
           'attn_conc': [], 'silhouette': [], 'test_iter': [], 'snap_iter': [],
           'per_class_test': [], 'confusion': [],
           'silhouette_subject': [], 'grad_conflict': [], 'test_acc_recalib': []}
    best_loss, best_acc = float('inf'), 0.0

    for ite in range(ITERATIONS):
        net.train()
        loss_sum = acc_tr = n_tr = nb = 0
        for batch in tr_ld:
            xb, yb = batch[0].to(DEVICE), batch[1].to(DEVICE)
            n_tr += len(yb)
            out = net(xb)
            loss = CE(out, yb) + conv1_ortho_penalty(net, ortho_lambda)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), GRAD_CLIP)
            opt.step()
            if channel_prior_eps > 0 and channel_prior is not None:
                # 通道权重先验锚定：Δ=scale−prior 被钳制在 ±eps·prior 邻域，
                # 允许受限学习（而不被互斥投票推离生理先验/推向原点）
                with torch.no_grad():
                    s = net.channel_weight.scale
                    p = channel_prior.to(s.device)
                    s.copy_(p + torch.clamp(s - p, -channel_prior_eps * p,
                                            channel_prior_eps * p))
            loss_sum += loss.item()
            acc_tr += (out.argmax(1) == yb).sum().item()
            nb += 1
        rec['grad'].append(grad_snapshot(net))

        net.eval()
        vloss = vacc = vn = 0.0
        with torch.no_grad():
            for batch in va_ld:
                xb, yb = batch[0].to(DEVICE), batch[1].to(DEVICE)
                vn += len(yb)
                out = net(xb)
                vloss += CE(out, yb).item()
                vacc += (out.argmax(1) == yb).sum().item()
        rec['train_loss'].append(loss_sum / max(nb, 1))
        rec['val_loss'].append(vloss / max(vn, 1))
        rec['train_acc'].append(acc_tr / max(n_tr, 1))
        rec['val_acc'].append(vacc / max(vn, 1))
        rec['lr'].append(base_opt.param_groups[0]['lr'])
        sched.step()

        # 快照：特征/参数/注意力/可分性 + test 过程
        if ite % SNAP_EVERY == 0 or ite == ITERATIONS - 1:
            rec['snap_iter'].append(ite)
            stats, att_mean, sil, sil_sub = feature_snapshot(net, va_ld, M)
            rec['features'].append(stats)
            rec['params'].append(param_snapshot(net))
            if att_mean is not None:
                rec['attn_conc'].append(float(np.trace(att_mean) / att_mean.sum()))
                rec['attn_mat'] = rec.get('attn_mat', []) + [att_mean]
            else:
                rec['attn_conc'].append(float('nan'))
            rec['silhouette'].append(sil)
            rec['silhouette_subject'].append(sil_sub)
            if probe is not None:
                gc = grad_conflict_probe(net, probe)
                rec['grad_conflict'].append(gc)
                print('   [梯度冲突] ' + ' | '.join(
                    f'{k}: cos={v["mean_cos"]:+.3f} align={v["align_ratio"]:.3f}'
                    for k, v in gc.items() if k != 'all'))
        if ite % TEST_EVERY == 0 or ite == ITERATIONS - 1:
            rec['test_iter'].append(ite)
            rec['test_acc'].append(accuracy(net, te_ld))
            if BN_RECALIB:
                rec['test_acc_recalib'].append(
                    accuracy_per_subject_recalib(net, te_ld))
            pca, conf = per_class_acc_conf(net, te_ld)
            rec['per_class_test'].append(pca)
            rec['confusion'].append(conf)

        # 保存最优
        if rec['val_loss'][-1] < best_loss:
            best_loss = rec['val_loss'][-1]
            torch.save(net.state_dict(), OUT_DIR / f'{ckpt_prefix}_best_loss.pt')
        if rec['val_acc'][-1] > best_acc:
            best_acc = rec['val_acc'][-1]
            torch.save(net.state_dict(), OUT_DIR / f'{ckpt_prefix}_best_acc.pt')
            if SAVE_BACKEND_PATH and save_backend_on_best:
                bk_path = Path(SAVE_BACKEND_PATH)
                bk_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(extract_backend_state(net), bk_path)
                print(f'   [save_backend] 已保存后端统一模型 → {bk_path}')

        if ite % 10 == 0 or ite == ITERATIONS - 1:
            print(f'  ite {ite:02d}: trL={rec["train_loss"][-1]:.3f} vaL={rec["val_loss"][-1]:.3f} '
                  f'trA={rec["train_acc"][-1]*100:.1f}% vaA={rec["val_acc"][-1]*100:.1f}%')

    print(f'  [{tag}] 完成, 耗时 {time.time()-t0:.0f}s, best_val_loss={best_loss:.3f} best_val_acc={best_acc*100:.1f}%')
    return rec


def init_chart_refs(net, X_tr, seed):
    """n_charts>0 时用训练折(仅训练折、无标签、无 subject_id)协方差初始化 chart_ref。

    W_k = chol(C_k) ⇒ R_k = W_k W_kᵀ + 1e-4·I ≈ C_k,即参考点初始 = 训练折随机抽的
    试次任务窗协方差(取窗/中心化/迹归一与模型 _chart_vecs 同构造)。抽样用本次
    run seed 的独立 numpy rng —— 固定臂与可学习臂同 seed 得同一组参考点,配对可比。
    可学习臂 requires_grad 保持 True,由 train_with_record 里
    filter(requires_grad) 自动纳入现有 Adam(同 lr/wd,不另建组);固定臂冻结。"""
    seg = np.asarray(X_tr, dtype=np.float64)[:, :, net.ract1.win:]
    seg = seg - seg.mean(-1, keepdims=True)
    C = np.einsum('nct,ndt->ncd', seg, seg) / seg.shape[-1]
    C = C * (C.shape[1] / np.trace(C, axis1=1, axis2=2)[:, None, None])
    idx = np.random.default_rng(seed).choice(len(C), net.n_charts, replace=False)
    W = torch.linalg.cholesky(torch.from_numpy(C[idx].copy()))
    with torch.no_grad():
        net.chart_ref.copy_(W.to(net.chart_ref.device).to(net.chart_ref.dtype))
    net.chart_ref.requires_grad_(not CHART_FREEZE)
    print(f'[chart_ref] K={net.n_charts}, 训练折试次 {np.asarray(idx).tolist()} '
          f'(seed={seed}), 臂={"固定(chart_freeze)" if CHART_FREEZE else "可学习"}',
          flush=True)


def main():
    print('=' * 70)
    print(f'训练过程全记录（{DATASET_NAME}）：S03/S09 被试内 + 全量混合跨被试')
    print('=' * 70)
    subject_data, T, M, splits, cross_split = load_data()
    print(f'T={T}, n_windows M={M}, 混合被试数={len(subject_data)}')

    results = {'config': {'subjects': PAIR_SUBJECTS, 'subject_ids': SUBJECT_IDS,
                          'iterations': ITERATIONS,
                          'lr': LR, 'wd': WD, 'input_windows_before_conv2': M,
                          'split': SPLIT, 'input_align': INPUT_ALIGN,
                          'mirror_aug': MIRROR_AUG, 'proto_align': PROTO_ALIGN,
                          'conv1_identity': CONV1_IDENTITY,
                          'channel_weight_identity': CHANNEL_WEIGHT_IDENTITY,
                          'raw_cov_stream': RAW_COV_STREAM,
                          'n_charts': N_CHARTS, 'chart_freeze': CHART_FREEZE,
                          'fs': FS, 'win_samples': WIN_SAMPLES, 'step_samples': STEP_SAMPLES,
                          'resample_hz': _args.resample_hz,
                          'conv2_separable': _args.conv2_separable,
                          'n_spatial_filters': N_SPATIAL_FILTERS},
                          'models': {}}

    def _make_net():
        """统一经 build_matt_model 构建；模型只接收 EEG，不接收被试身份。"""
        net = build_matt_model(WIN_SAMPLES, STEP_SAMPLES, {
            'n_classes': N_CLASSES,
            'd_attn_in': D_ATTN_IN,
            'd_attn_out': D_ATTN_OUT,
            'local_radius': LOCAL_RADIUS,
            'anchor_stride': None,
            'n_heads': 1,
            'n_windows': None,
            'conv2_separable': _args.conv2_separable,
            'conv2_multiscale': CONV2_MULTISCALE,
            'conv2_ms_per_branch': CONV2_MS_PER_BRANCH,
            'conv2_ms_specs': CONV2_MS_SPECS,
            'n_spatial_filters': N_SPATIAL_FILTERS,
            'channel_gaussian': CHANNEL_GAUSSIAN,
            'gaussian_sigma': 0.62,
            'attn_change': ATTN_CHANGE,
            'attn_prior': ATTN_PRIOR,
            'manifold_change': MANIFOLD_CHANGE,
            'dropout': DROP_PROB,
            'norm_type': NORM_TYPE,
            'raw_cov_stream': RAW_COV_STREAM,
            'n_charts': N_CHARTS,
        })
        if CONV1_IDENTITY:
            with torch.no_grad():
                net.conv1.weight.zero_()
                for k in range(net.conv1.weight.shape[0]):
                    net.conv1.weight[k, 0, k, 0] = 1.0
                net.conv1.bias.zero_()
            net.conv1.weight.requires_grad_(False)
            net.conv1.bias.requires_grad_(False)
        if CHANNEL_WEIGHT_IDENTITY:
            with torch.no_grad():
                net.channel_weight.fixed_mask.fill_(1.0)
                net.channel_weight.scale.fill_(1.0)
            net.channel_weight.scale.requires_grad_(False)
        return net

    # 被试内（--skip_within 时跳过，纯 cross_mix 诊断用）
    for sid in ([] if SKIP_WITHIN else PAIR_SUBJECTS):
        X_tr, y_tr, X_va, y_va, X_te, y_te = splits[sid]
        tr_ld, va_ld, te_ld = make_loaders(X_tr, y_tr, X_va, y_va, X_te, y_te)
        net = _make_net()
        if N_CHARTS > 0:
            init_chart_refs(net, X_tr, SEED)
        if LOAD_BACKEND_PATH:
            load_backend_state(net, LOAD_BACKEND_PATH, freeze=FREEZE_BACKEND)
        _prior = (net.channel_weight.scale.detach().clone() if
                  (CHANNEL_PRIOR_EPS > 0 and not CHANNEL_GAUSSIAN) else None)
        rec = train_with_record(f'S{sid:02d} 被试内', net, tr_ld, va_ld, te_ld, M,
                                f'{TAG}_within_S{sid}',
                                channel_prior=_prior, channel_prior_eps=CHANNEL_PRIOR_EPS)
        results['models'][f'within_S{sid}'] = {'tag': f'S{sid} 被试内', **rec}
        del net

    # 9人混合
    # cross_split 含 trial 所属被试索引（6 元 + 3 份索引），仅供梯度分组与
    # 逐被试诊断；模型前向、梯度更新与损失均不接收该索引。
    X_tr, y_tr, X_va, y_va, X_te, y_te, s_tr, s_va, s_te = cross_split
    tr_ld, va_ld, te_ld = make_loaders(X_tr, y_tr, X_va, y_va, X_te, y_te,
                                       s_tr=s_tr, s_va=s_va, s_te=s_te)
    net = _make_net()
    if N_CHARTS > 0:
        init_chart_refs(net, X_tr, SEED)     # 仅训练折;构建后、训练前
    if INIT_FROM_PATH:
        net.load_state_dict(torch.load(INIT_FROM_PATH, map_location='cpu'))
        print('[init_from] 已加载 %s' % INIT_FROM_PATH)
    if HEAD_ONLY:
        with torch.no_grad():   # LazyLinear 需先 forward 一次物化参数(输入须非退化)
            _ = net(torch.randn(2, 1, 22, 1126,
                                device=next(net.parameters()).device) * 1e-5)
        for p in net.parameters():
            p.requires_grad_(False)
        for p in net.linear.parameters():
            p.requires_grad_(True)
        print('[head_only] 已冻结除 linear 外全部参数')
    if LOAD_BACKEND_PATH:
        load_backend_state(net, LOAD_BACKEND_PATH, freeze=FREEZE_BACKEND)
    _prior = (net.channel_weight.scale.detach().clone() if
              (CHANNEL_PRIOR_EPS > 0 and not CHANNEL_GAUSSIAN) else None)
    _probe = None
    if GRAD_PROBE:
        _probe = _build_probe_batches(tr_ld, PROBE_PER_SUBJECT, len(subject_data))
        print(f'   [梯度探针] 固定 {len(_probe) if _probe else 0} 个被试的探针批, '
              f'每被试 {PROBE_PER_SUBJECT} 试次')
    rec = train_with_record('全量混合跨被试', net, tr_ld, va_ld, te_ld, M,
                            f'{TAG}_cross_mix',
                            channel_prior=_prior, channel_prior_eps=CHANNEL_PRIOR_EPS,
                            save_backend_on_best=bool(SAVE_BACKEND_PATH),
                            probe=_probe)


    results['models']['cross_mix'] = {'tag': '全量混合跨被试', **rec}

    # 保存
    pkl_path = OUT_DIR / 'pair_training_process.pkl'
    with open(pkl_path, 'wb') as f:
        pickle.dump(results, f)
    json_path = OUT_DIR / 'pair_training.json'
    # 特征快照含 numpy 矩阵，转轻量版
    slim = json_slim(results)
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(slim, f, indent=2, ensure_ascii=False, default=float)
    print(f'\n[OK] 完整训练过程数据: {pkl_path} ({pkl_path.stat().st_size/1e6:.1f} MB)')
    print(f'[OK] 结构化数据: {json_path}')
    make_plots(results)
    format_report(results)


def json_slim(results):
    slim = {'config': results['config'], 'models': {}}
    for k, r in results['models'].items():
        sr = {kk: vv for kk, vv in r.items() if kk not in ('features', 'attn_mat')}
        # 保留每层范数轨迹（去掉大矩阵）
        if 'features' in r:
            sr['features_norm_traj'] = [
                {name: st['norm_mean'] for name, st in fs.items()} for fs in r['features']]
        slim['models'][k] = sr
    return slim


def make_plots(results):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False

    model_keys = list(results['models'].keys())
    iters = list(range(ITERATIONS))

    # 图1: 训练曲线（loss + acc + test acc）
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))
    for k in model_keys:
        r = results['models'][k]
        axes[0].plot(iters, r['train_loss'], label=f'{r["tag"]} train')
        axes[0].plot(iters, r['val_loss'], '--', label=f'{r["tag"]} val')
    axes[0].set_title('训练/验证 loss 曲线'); axes[0].set_xlabel('iteration'); axes[0].legend(fontsize=7)
    axes[0].grid(alpha=0.3)
    for k in model_keys:
        r = results['models'][k]
        axes[1].plot(iters, np.array(r['train_acc']) * 100, label=f'{r["tag"]} train')
        axes[1].plot(iters, np.array(r['val_acc']) * 100, '--', label=f'{r["tag"]} val')
        if r.get('test_acc'):
            axes[1].plot(r['test_iter'], np.array(r['test_acc']) * 100, 'o-',
                         label=f'{r["tag"]} test', alpha=0.8)
    axes[1].set_title('准确率曲线'); axes[1].set_xlabel('iteration'); axes[1].legend(fontsize=7)
    axes[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT_DIR / 'pair_training_curves.png', dpi=130)
    plt.close(fig)

    # 图2: 参数演化
    fig, axes = plt.subplots(len(model_keys), 1, figsize=(13, 3.2 * len(model_keys)), squeeze=False)
    disp_keys = [d for _, d in PARAM_GROUPS if 'gamma' not in d and 'beta' not in d]
    for ai, k in enumerate(model_keys):
        r = results['models'][k]
        snaps = r['params']
        xi = r['snap_iter']
        for dk in disp_keys:
            vals = [s[dk] for s in snaps]
            axes[ai][0].plot(xi, vals, label=dk, lw=1.2)
        axes[ai][0].set_title(f'{r["tag"]} · 模块参数范数演化'); axes[ai][0].set_xlabel('iteration')
        axes[ai][0].legend(fontsize=6); axes[ai][0].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT_DIR / 'pair_training_param_evo.png', dpi=130)
    plt.close(fig)

    # 图3: 特征演化（关键层 norm）
    key_layers = ['conv1', 'conv2', 'spdnorm', 'tangent.vec', 'linear']
    disp = {n: LAYER_DISP[n] for n, _, _ in LAYER_ORDER}
    fig, axes = plt.subplots(len(model_keys), 1, figsize=(13, 3.2 * len(model_keys)), squeeze=False)
    for ai, k in enumerate(model_keys):
        r = results['models'][k]
        xi = r['snap_iter']
        for name in key_layers:
            vals = [fs.get(name, {}).get('norm_mean', np.nan) for fs in r['features']]
            axes[ai][0].plot(xi, vals, label=disp.get(name, name), lw=1.2)
        axes[ai][0].set_title(f'{r["tag"]} · 验证集逐层特征范数演化'); axes[ai][0].set_xlabel('iteration')
        axes[ai][0].legend(fontsize=6); axes[ai][0].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT_DIR / 'pair_training_feature_evo.png', dpi=130)
    plt.close(fig)

    # 图4: 注意力集中度 + silhouette + 梯度
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    for k in model_keys:
        r = results['models'][k]
        axes[0].plot(r['snap_iter'], r['attn_conc'], 'o-', label=r['tag'])
        axes[1].plot(r['snap_iter'], r['silhouette'], 's-', label=r['tag'])
        gavg = [np.mean(list(g.values())) if g else np.nan for g in r['grad']]
        axes[2].plot(iters, gavg, label=r['tag'])
    axes[0].set_title('注意力对角线集中度演化'); axes[0].set_xlabel('iteration'); axes[0].legend(fontsize=7)
    axes[1].set_title('切空间特征 silhouette 演化'); axes[1].set_xlabel('iteration'); axes[1].legend(fontsize=7)
    axes[2].set_title('平均梯度范数（对数）'); axes[2].set_xlabel('iteration'); axes[2].set_yscale('log')
    axes[2].legend(fontsize=7)
    for a in axes: a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT_DIR / 'pair_training_attn_sil_grad.png', dpi=130)
    plt.close(fig)
    print('[OK] 图已保存: pair_training_curves/param_evo/feature_evo/attn_sil_grad.png')


def format_report(results):
    L = []
    L.append('=' * 80)
    L.append(f'训练过程全记录报告（S03/S09 被试内 + 全量混合跨被试）')
    L.append('=' * 80)
    for k, r in results['models'].items():
        L.append(f'\n{"-"*80}\n[{k}] {r["tag"]}')
        L.append(f'初始/最终 train_loss: {r["train_loss"][0]:.3f} → {r["train_loss"][-1]:.3f}')
        L.append(f'初始/最终 val_loss  : {r["val_loss"][0]:.3f} → {r["val_loss"][-1]:.3f}')
        L.append(f'初始/最终 train_acc  : {r["train_acc"][0]*100:.1f}% → {r["train_acc"][-1]*100:.1f}%')
        L.append(f'初始/最终 val_acc    : {r["val_acc"][0]*100:.1f}% → {r["val_acc"][-1]*100:.1f}%')
        if r.get('test_acc'):
            L.append(f'test_acc 轨迹: ' + ', '.join(
                f'it{ti} {ta*100:.1f}%' for ti, ta in zip(r['test_iter'], r['test_acc'])))
        if r.get('silhouette'):
            L.append(f'silhouette 轨迹: ' + ', '.join(
                f'it{si} {s:.3f}' if s is not None else 'it{si} -'
                for si, s in zip(r['snap_iter'], r['silhouette'])))
        if r.get('attn_conc'):
            L.append(f'注意力对角线集中度轨迹: ' + ', '.join(
                f'it{si} {a:.3f}' for si, a in zip(r['snap_iter'], r['attn_conc'])))
        if r.get('params'):
            first = r['params'][0]; last = r['params'][-1]
            L.append('模块参数范数 (初始→最终):')
            for dk in first:
                if isinstance(first[dk], (int, float)):
                    L.append(f'  {dk:<22s} {first[dk]:.4f} → {last[dk]:.4f}')
    txt_path = OUT_DIR / 'pair_training_report.txt'
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(L))
    print(f'[OK] 文字报告: {txt_path}')
    print('\n' + '\n'.join(L))


if __name__ == '__main__':
    main()
