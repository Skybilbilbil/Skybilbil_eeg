"""把四类协方差类别结构的共性与个人差异补到可解释的传感器频带功率上。

口径（全部预先固定，不含数据选窗/选频）：
  数据 = 作者官方 BCIC_S0X_{T,E}.mat，128 Hz、22 通道、562 点，取已有窗 124:562（438 点）；
  不做额外 EA（EA 是 22×22 白化，白化后通道编号不再是电极，C3/C4 只在电极空间可解释）。
  频带 = μ 8–13 Hz、β 13–30 Hz（按字面含两端；13 Hz 一个 bin 同时落在两带，已在 protocol 记录）。
  谱 = Welch(fs=128, nperseg=128, noverlap=64)，带功率 = PSD 在带内梯形积分，再取自然对数。
  拓扑 = 逐试次先减去该试次 22 通道平均（相对功率，等价于对数域的共平均参考；去掉整段功率电平），
         再按人、按会话取四类类均值，最后减去四类共同均值（四张类差拓扑之和为 0）。
  模板只用 T 训练折估计。本人及八位他人的模板分别对目标人 E 类差求余弦。
  读数先平均同名四类余弦；other8 再平均八位他人的余弦，pooled8 则先平均八人的拓扑再求余弦。

统计边界：非 ERD（无静息基线，只有类间对比）；非皮层定位（电极空间、未去容积传导）；
E 历史上被反复查看，本分析为描述性/探索性，不构成独立复验；T 与 E 为不同日不同次记录；
无分类器训练、无 E 侧选参；余弦受估计噪声衰减（另报劈半可靠度作地板）。

只写 results/sensor_band_contrasts/。
"""
import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt, welch
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from mAtt.mAtt import BCI2A_CHANNELS  # noqa: E402

DATA = ROOT / 'saved_data' / 'matt_official_data' / 'data' / 'BCICIV_2a_mat'
OUT = BASE / 'results' / 'sensor_band_contrasts'
FOLD_EVIDENCE = BASE / 'results' / 'mixopt_d12' / 'pred_42.npz'
CLASSES = ('left_hand', 'right_hand', 'feet', 'tongue')
BANDS = (('mu', 8.0, 13.0), ('beta', 13.0, 30.0))
WINDOW = (124, 562)
FS, NPERSEG, NOVERLAP = 128.0, 128, 64
FOLD_SEED, N_VALIDATION = 42, 388
HALF_SPLITS = 20
# 仅作导联顺序的阴性对照：比赛文档里另一种 22 导联写法（FC5/FC6/CP5/CP6 版本）。
ALT_LAYOUT = ['Fz', 'FC3', 'FC1', 'FC5', 'FC2', 'FC4', 'FC6', 'C5', 'C3', 'C1', 'Cz',
              'C2', 'C4', 'C6', 'CP3', 'CP1', 'CP5', 'CP2', 'CP4', 'CP6', 'P1', 'P2']


def write_json(path, value):
    assert not path.exists(), f'{path} 已存在，拒绝覆盖'
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n',
                    encoding='utf-8')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_session(subject, part):
    source = loadmat(str(DATA / f'BCIC_S{subject:02d}_{part}.mat'))
    key, label = ('x_train', 'y_train') if part == 'T' else ('x_test', 'y_test')
    values = np.asarray(source[key], dtype=np.float64)[:, :, WINDOW[0]:WINDOW[1]]
    labels = np.asarray(source[label]).reshape(-1).astype(np.int64)
    assert values.shape == (288, 22, WINDOW[1] - WINDOW[0]) and labels.shape == (288,)
    return values, labels


def spectra(values):
    frequency, power = welch(values, fs=FS, nperseg=NPERSEG, noverlap=NOVERLAP, axis=-1)
    assert frequency[1] - frequency[0] == 1.0
    return frequency, power


def band_log_power(frequency, power, low, high):
    mask = (frequency >= low) & (frequency <= high)
    assert mask.sum() >= 5
    return np.log(np.maximum(np.trapezoid(power[..., mask], frequency[mask], axis=-1), 1e-20))


def relative(log_power):
    """减去本试次 22 通道均值：只留跨通道相对形状，去掉整段功率电平。"""
    centered = log_power - log_power.mean(axis=-1, keepdims=True)
    np.testing.assert_allclose(centered.sum(axis=-1), 0.0, atol=1e-9)
    return centered


def class_contrast(features, labels, index):
    """四类类均值再减去四类共同均值；四张类差拓扑之和为 0。"""
    means = np.stack([features[index][labels[index] == c].mean(axis=0) for c in range(4)])
    contrast = means - means.mean(axis=0)
    np.testing.assert_allclose(contrast.sum(axis=0), 0.0, atol=1e-10)
    assert np.all(np.linalg.norm(contrast, axis=-1) > 0)
    return contrast


def cosine(a, b):
    return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b)))


def split_half_reliability(features, labels, index, rng):
    """同一会话内把每类试次随机劈半，比较两半的类差拓扑；余弦的上限受此衰减。"""
    scores = []
    for _ in range(HALF_SPLITS):
        halves = []
        for c in range(4):
            perm = rng.permutation(index[labels[index] == c])
            cut = len(perm) // 2
            halves.append((perm[:cut], perm[cut:]))
        pair = [class_contrast(features, labels, np.concatenate([h[i] for h in halves]))
                for i in (0, 1)]
        scores.append(np.mean([cosine(pair[0][c], pair[1][c]) for c in range(4)]))
    return float(np.mean(scores))


def signflip_p(deltas):
    """九人配对差的精确符号翻转检验（2^9 个排列，双侧）。"""
    observed = abs(float(np.sum(deltas)))
    null = np.array([abs(float(np.dot(signs, deltas)))
                     for signs in itertools.product((-1, 1), repeat=len(deltas))])
    return float((null >= observed - 1e-12).mean())


def montage_fit(names, correlation, positions):
    """标号正确性：电极间空间距离与 1-相关系数的秩相关；标号错则衰减结构对不上。"""
    coordinates = np.stack([positions[name] for name in names])
    distance = np.linalg.norm(coordinates[:, None] - coordinates[None], axis=-1)
    upper = np.triu_indices(len(names), 1)
    return float(spearmanr(distance[upper], (1.0 - correlation)[upper]).statistic)


def channel_order_check():
    import mne
    positions = mne.channels.make_standard_montage('standard_1020').get_positions()['ch_pos']
    values, labels = load_session(1, 'T')
    sos = butter(4, [8.0 / (FS / 2), 30.0 / (FS / 2)], btype='band', output='sos')
    filtered = sosfiltfilt(sos, values, axis=-1)
    correlation = np.mean([np.corrcoef(trial) for trial in filtered], axis=0)
    shuffled = list(np.asarray(BCI2A_CHANNELS)[np.random.default_rng(FOLD_SEED).permutation(22)])
    result = {'source': 'S01 T, 288 试次任务窗 8-30 Hz, 逐试次 22x22 相关矩阵均值',
              'statistic': '电极三维距离与 1-相关系数的 Spearman rho（标号正确应显著为正）',
              'repo_order_rho': montage_fit(BCI2A_CHANNELS, correlation, positions),
              'alt_layout_rho': montage_fit(ALT_LAYOUT, correlation, positions),
              'random_label_rho': montage_fit(shuffled, correlation, positions)}
    assert result['repo_order_rho'] > 0.8 and result['alt_layout_rho'] < 0.6, result
    assert result['repo_order_rho'] > result['random_label_rho'], result
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, required=True, choices=[FOLD_SEED])
    parser.parse_args()
    assert not (OUT / 'results.json').exists(), '已有结果，不覆盖'
    # ---- 折定义：复用 seed42 的 388 条验证 / 2204 条训练，与既有 mixopt_d12 产物逐项对齐。
    order = np.random.default_rng(FOLD_SEED).permutation(9 * 288)
    validation, training = order[:N_VALIDATION], order[N_VALIDATION:]
    subject_of = np.repeat(np.arange(9), 288)
    assert len(training) == 2204 and len(set(validation) & set(training)) == 0
    labels_T = np.concatenate([load_session(s, 'T')[1] for s in range(1, 10)])
    evidence = np.load(FOLD_EVIDENCE)['yva']
    np.testing.assert_array_equal(evidence, labels_T[validation])
    validation_per_subject = np.bincount(subject_of[validation], minlength=9).tolist()
    assert validation_per_subject == [40, 49, 37, 46, 48, 39, 43, 45, 41]

    features, absolute, labels, train_local, class_counts = {}, {}, {}, {}, {}
    for index, subject in enumerate(range(1, 10)):
        values_T, labels_T_i = load_session(subject, 'T')
        values_E, labels_E_i = load_session(subject, 'E')
        assert values_T.shape[1:] == values_E.shape[1:]
        np.testing.assert_array_equal(np.bincount(labels_E_i, minlength=4), [72] * 4)
        local = training[subject_of[training] == index] - 288 * index
        assert len(local) == 288 - validation_per_subject[index]
        counts = np.bincount(labels_T_i[local], minlength=4).tolist()
        assert min(counts) >= 50, counts
        labels[f'T{subject}'], labels[f'E{subject}'] = labels_T_i, labels_E_i
        train_local[subject] = local
        class_counts[f'S{subject:02d}'] = {'T_training_fold': counts,
                                           'T_full': np.bincount(labels_T_i, minlength=4).tolist(),
                                           'E': np.bincount(labels_E_i, minlength=4).tolist()}
        for part, values in (('T', values_T), ('E', values_E)):
            frequency, power = spectra(values)
            for name, low, high in BANDS:
                log_power = band_log_power(frequency, power, low, high)
                features[(name, part, subject)] = relative(log_power)
                absolute[(name, part, subject)] = log_power

    # ---- 四类类差拓扑：本人 T 训练折 / 本人在 E / 八人 T 模板。
    maps = {}
    for name, _, _ in BANDS:
        for subject in range(1, 10):
            maps[('T', subject, name)] = class_contrast(features[(name, 'T', subject)],
                                                       labels[f'T{subject}'], train_local[subject])
            maps[('E', subject, name)] = class_contrast(features[(name, 'E', subject)],
                                                       labels[f'E{subject}'], np.arange(288))

    bands_result, pair_scores, arrays = {}, {}, {}
    for name, low, high in BANDS:
        similarity = np.zeros((9, 9))
        for target in range(9):
            for template in range(9):
                similarity[target, template] = np.mean(
                    [cosine(maps[('T', template + 1, name)][c], maps[('E', target + 1, name)][c])
                     for c in range(4)])
        own = np.diag(similarity)
        other = (similarity.sum(axis=1) - own) / 8.0
        delta = own - other
        # 先合并拓扑再求余弦，与先逐人求余弦再平均是不同指标。
        pooled = np.array([[cosine(np.mean([maps[('T', j, name)][c] for j in range(1, 10) if j != s], axis=0),
                                   maps[('E', s, name)][c]) for c in range(4)] for s in range(1, 10)])
        per_subject = {}
        for target in range(9):
            donors = np.delete(similarity[target], target)
            per_subject[f'S{target + 1:02d}'] = {
                'own_cosine_per_class': [cosine(maps[('T', target + 1, name)][c], maps[('E', target + 1, name)][c])
                                         for c in range(4)],
                'own_cosine': float(own[target]),
                'own_sd_over_classes': float(np.std([cosine(maps[('T', target + 1, name)][c],
                                                            maps[('E', target + 1, name)][c])
                                                     for c in range(4)], ddof=1)),
                'other8_cosine_per_class': [float(np.mean([cosine(maps[('T', j + 1, name)][c],
                                                                  maps[('E', target + 1, name)][c])
                                                           for j in range(9) if j != target]))
                                            for c in range(4)],
                'other8_cosine': float(other[target]),
                'own_minus_other8': float(delta[target]),
                'donor_sd': float(np.std(donors, ddof=1)),
                'donor_min': float(donors.min()), 'donor_max': float(donors.max()),
                'own_rank_among_templates': int(1 + np.sum(similarity[target] > own[target] + 1e-12)),
                'best_template_subject': f'S{int(np.argmax(similarity[target])) + 1:02d}',
            }
        per_class = {}
        for c, class_name in enumerate(CLASSES):
            own_class = np.array([cosine(maps[('T', s + 1, name)][c], maps[('E', s + 1, name)][c])
                                  for s in range(9)])
            other_class = np.array([np.mean([cosine(maps[('T', j + 1, name)][c], maps[('E', s + 1, name)][c])
                                             for j in range(9) if j != s]) for s in range(9)])
            per_class[class_name] = {'own_mean_cosine': float(own_class.mean()),
                                     'own_positive_subjects': int((own_class > 0).sum()),
                                     'other8_mean_cosine': float(other_class.mean()),
                                     'other8_positive_subjects': int((other_class > 0).sum()),
                                     'own_minus_other8_mean': float((own_class - other_class).mean()),
                                     'delta_positive_subjects': int((own_class > other_class).sum()),
                                     'own_sd_across_subjects': float(own_class.std(ddof=1))}
        # 次要件：六个无序类别对的对比方向，仅作与协方差线类别对读数的对应参考。
        for a, b in itertools.combinations(range(4), 2):
            own_pair = np.array([cosine(maps[('T', s + 1, name)][b] - maps[('T', s + 1, name)][a],
                                        maps[('E', s + 1, name)][b] - maps[('E', s + 1, name)][a])
                                 for s in range(9)])
            other_pair = np.array([cosine(maps[('T', j + 1, name)][b] - maps[('T', j + 1, name)][a],
                                          maps[('E', s + 1, name)][b] - maps[('E', s + 1, name)][a])
                                   for s in range(9) for j in range(9) if j != s])
            pair_scores[f'{name}:{CLASSES[a]}_vs_{CLASSES[b]}'] = {
                'own_mean_cosine': float(own_pair.mean()),
                'own_positive_subjects': int((own_pair > 0).sum()),
                'other8_mean_cosine': float(other_pair.mean()),
                'delta_positive_subjects': int((own_pair > other_pair.reshape(9, 8).mean(1)).sum())}
        reliability = {
            part: float(np.mean([split_half_reliability(
                features[(name, part, subject)], labels[f'{part}{subject}'],
                train_local[subject] if part == 'T' else np.arange(288),
                np.random.default_rng(FOLD_SEED + 42042 + 10 * subject + 5 * (part == 'E')))
                for subject in range(1, 10)]))
            for part in ('T', 'E')}
        # 敏感性：同一流程但不去逐试次通道均值（绝对对数带功率）。整段功率电平的类间偏移
        # 会以近似均匀向量的形式进入类差拓扑，因此只报三个汇总数，作为"为什么必须做这一步"的对照。
        absolute_maps = {('E', s): class_contrast(absolute[(name, 'E', s)], labels[f'E{s}'], np.arange(288))
                         for s in range(1, 10)}
        absolute_maps.update({('T', s): class_contrast(absolute[(name, 'T', s)], labels[f'T{s}'],
                                                      train_local[s]) for s in range(1, 10)})
        absolute_own = np.array([np.mean([cosine(absolute_maps[('T', s)][c], absolute_maps[('E', s)][c])
                                         for c in range(4)]) for s in range(1, 10)])
        absolute_other = np.array([np.mean([np.mean([cosine(absolute_maps[('T', j)][c],
                                                          absolute_maps[('E', s)][c]) for c in range(4)])
                                            for j in range(1, 10) if j != s]) for s in range(1, 10)])
        bands_result[name] = {
            'sensitivity_without_channel_centering': {
                'own_mean_cosine': float(absolute_own.mean()),
                'other8_mean_cosine': float(absolute_other.mean()),
                'own_minus_other8_mean': float((absolute_own - absolute_other).mean()),
                'own_positive_subjects': int((absolute_own > 0).sum()),
                'delta_positive_subjects': int((absolute_own > absolute_other).sum()),
                'note': 'absolute log band power without the per-trial channel mean; the class-level global power offset '
                        'enters the contrast as a near-uniform vector'},
            'summary': {
                'own_mean_cosine': float(own.mean()), 'own_sd_across_subjects': float(own.std(ddof=1)),
                'own_positive_subjects': int((own > 0).sum()),
                'other8_mean_cosine': float(other.mean()),
                'other8_sd_across_subjects': float(other.std(ddof=1)),
                'other8_positive_subjects': int((other > 0).sum()),
                'own_minus_other8_mean': float(delta.mean()),
                'own_minus_other8_sd_across_subjects': float(delta.std(ddof=1)),
                'delta_positive_subjects': int((delta > 0).sum()),
                'delta_signflip_two_sided_p_exploratory': signflip_p(delta),
                'donor_spread_mean_sd': float(np.mean([per_subject[k]['donor_sd'] for k in per_subject])),
                'split_half_reliability': reliability,
                'class_map_norm_mean': float(np.mean([np.linalg.norm(maps[('T', s, name)]) for s in range(1, 10)])),
            },
            'per_class': per_class,
            'per_subject': per_subject,
            'similarity_E_rows_T_columns': similarity.tolist(),
            'pooled8_before_cosine': {'mean_cosine': float(pooled.mean()),
                                      'positive_people': int((pooled.mean(1) > 0).sum()),
                                      'per_class_cosine': dict(zip(CLASSES, pooled.mean(0).tolist())),
                                      'per_subject_class_cosine': pooled.tolist()},
        }
        for part in ('T', 'E'):
            for subject in range(1, 10):
                arrays[f'{name}_{part}_S{subject:02d}'] = maps[(part, subject, name)]
        print(name, 'own %.3f other8 %.3f delta %.3f own>0 %d/9 delta>0 %d/9 signflip p %.4f'
              % (own.mean(), other.mean(), delta.mean(), int((own > 0).sum()),
                 int((delta > 0).sum()), signflip_p(delta)), flush=True)
        print('   per-class own/other', {k: (round(v['own_mean_cosine'], 3), round(v['other8_mean_cosine'], 3))
                                         for k, v in per_class.items()}, flush=True)
        print('   split-half', {k: round(v, 3) for k, v in reliability.items()}, flush=True)

    # ---- 预先固定的 C3/C4 左右手偏侧例子（导联顺序、符号、结果、类平衡四项核对）。
    c3, c4 = BCI2A_CHANNELS.index('C3'), BCI2A_CHANNELS.index('C4')
    assert (c3, c4) == (7, 11)
    lateral = {'channels': {'C3_index': c3, 'C4_index': c4},
               'definition_primary': 'Δ = [logP(C4)-logP(C3)](右手) - [logP(C4)-logP(C3)](左手)，'
                                     'logP 为逐试次去 22 通道均值后的对数带功率；右手应在 C3 相对更低 ⇒ Δ>0',
               'definition_note': '逐试次去通道均值对任意两电极之差是恒等变换（同一个常数同时加在 C3/C4 上），'
                                  '故绝对对数带功率版本必须给出逐位相同的 Δ；脚本内断言此不变性而不是并列报告两个读数',
               'sign_reference': '与既有 analyze_erd_decomposition 的对侧-同侧 ERD 差（contra-ipsi=-0.56 dB，'
                                 '9 人中 6 人同号，Wilcoxon 单侧 p=.037）方向一致：Δ 应>0',
               'bands': {}}
    for name, low, high in BANDS:
        lateral['bands'][name] = {}
        for part, index_of in (('T', lambda s: train_local[s]), ('E', lambda s: np.arange(288))):
            rows, invariance = {}, 0.0
            for subject in range(1, 10):
                index = index_of(subject)
                y = labels[f'{part}{subject}'][index]
                theta = features[(name, part, subject)][index]
                raw_theta = absolute[(name, part, subject)][index]
                lateral_index = theta[:, c4] - theta[:, c3]
                raw_index = raw_theta[:, c4] - raw_theta[:, c3]
                invariance = max(invariance, float(np.abs(lateral_index - raw_index).max()))
                rows[f'S{subject:02d}'] = {
                    'c4_minus_c3_left': float(lateral_index[y == 0].mean()),
                    'c4_minus_c3_right': float(lateral_index[y == 1].mean()),
                    'delta_right_minus_left': float(lateral_index[y == 1].mean() - lateral_index[y == 0].mean()),
                    'n_left': int((y == 0).sum()), 'n_right': int((y == 1).sum())}
            values = np.array([rows[k]['delta_right_minus_left'] for k in rows])
            assert invariance < 1e-12, invariance
            lateral['bands'][name][part] = {
                'per_subject': rows, 'mean_delta': float(values.mean()),
                'sd_across_subjects': float(values.std(ddof=1)),
                'positive_subjects': int((values > 0).sum()),
                'signflip_two_sided_p_exploratory': signflip_p(values),
                'channel_mean_invariance_max_abs': invariance}
            print('lateralization', name, part, 'mean delta %.4f pos %d/9 p %.4f'
                  % (values.mean(), int((values > 0).sum()), signflip_p(values)), flush=True)

    result = {
        'seed': FOLD_SEED,
        'extra_network_training': 0, 'extra_ea': False, 'classifier': None,
        'protocol': {
            'data': 'author official BCIC_S0X_{T,E}.mat, 128 Hz, 22 channels, 562 points; existing window 124:562 (438 points); no extra EA',
            'bands': 'mu 8-13 Hz and beta 13-30 Hz fixed, inclusive both ends; the 13 Hz bin falls in both bands by the literal definition',
            'spectrum': 'Welch fs=128 nperseg=128 (1 Hz, Hann) noverlap=64; band power = trapezoidal integral of PSD',
            'topography': 'per trial subtract the 22-channel mean of log band power (log-domain common average, removes the session power level); per subject/session/class mean; then subtract the four-class mean so that the four class-contrast maps sum to zero',
            'template': 'Each T individual supplies four class contrast maps, based only on T training-fold trials.',
            'readout': 'Each row of the E-target-by-T-donor matrix gives four-class mean signed cosine, own is the diagonal, other8 averages the eight off-diagonal cosine entries; pooled8 separately averages other eight maps before taking the cosine.',
            'fold': 'seed42 default_rng(42).permutation(2592); first 388 validation held out; templates use the remaining 2204 T trials',
            'dispersion': 'per person SD over the four class cosines and SD over the eight donor templates; across-person SD and exact 9-subject sign-flip p are descriptive',
            'lateralization': 'fixed C3/C4 example; channels resolved from the repo single channel-order source BCI2A_CHANNELS and verified against scalp-distance decay of the channel correlation structure',
            'scope': 'zero-training descriptive sensor-space measurement; uses E labels only to form E class means; E has been inspected repeatedly in earlier work so this is exploratory, not an independent confirmation'},
        'boundaries': [
            '非 ERD：只有任务窗内的类间对比，没有 cue 前静息基线，不构成事件相关去同步的绝对读数。',
            '非皮层定位：22 导联电极空间，容积传导与个体头型未去除；C3/C4 是电极而非源，不能读成左右运动皮层的定位结论。',
            '无额外 EA：数据保持作者原始电极空间；因此与 EA 之后的深度/经典读数不可逐项对齐。',
            'E 复用：E 在历史分析中已被多次查看，本文只作描述性/探索性证据，不是独立留出复验。',
            '跨日：T 与 E 为不同日记录，电极阻抗、佩戴与状态差异会同时进入余弦，无法与生理差异分离。',
            '口径：13 Hz 一个 bin 同时属于 μ 与 β；Welch nperseg=128 在 438 点窗上只有 5 段，频带积分与劈半可靠度受此分辨率限制。',
            '余弦是相似性而非可分性：own 高于 other8 说明该类差拓扑带个人成分，不说明共享模型能否读出、也不说明类别可分性。',
            '劈半余弦描述较小的同日试次数下的重测程度，不是用全部试次估计跨日相似性的上限。'],
        'fold': {'total': 9 * 288, 'n_validation': int(len(validation)), 'n_training': int(len(training)),
                 'validation_per_subject': validation_per_subject,
                 'reused_artifact': str(FOLD_EVIDENCE.relative_to(ROOT)),
                 'reused_artifact_yva_matches': True},
        'class_counts': class_counts,
        'class_balance': {'E_per_class_per_subject': 72,
                          'T_full_per_class_per_subject': 72,
                          'T_training_fold_min_per_subject_per_class': int(min(
                              min(row['T_training_fold']) for row in class_counts.values())),
                          'T_training_fold_per_subject': {k: sum(v['T_training_fold'])
                                                          for k, v in class_counts.items()}},
        'channel_order_check': channel_order_check(),
        'lateralization': lateral,
        'bands': bands_result,
        'class_pairs_secondary': pair_scores,
        'source_sha256': {},
    }
    files = [*sorted(DATA.glob('BCIC_S0[1-9]_[TE].mat')), FOLD_EVIDENCE, Path(__file__)]
    result['source_sha256'] = {str(p.resolve().relative_to(ROOT)): sha256(p) for p in files}
    assert len(result['source_sha256']) == 20
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / 'class_maps.npz', validation=validation, training=training,
             labels_T=labels_T, **arrays)
    write_json(OUT / 'results.json', result)
    assert all(sha256(ROOT / p) == h for p, h in result['source_sha256'].items())
    print('channel order', result['channel_order_check'])
    print('wrote', OUT / 'results.json', 'with', len(result['source_sha256']), 'hashes; no training, no EA')


if __name__ == '__main__':
    main()
