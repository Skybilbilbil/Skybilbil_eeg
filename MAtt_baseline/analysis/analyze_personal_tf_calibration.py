"""九人T日内的个人频率、类别时频结构及材料先验核对。

Thomas等的时频Fisher准则用于诊断，未复现其完整分类系统。
原始T事件用于ERD时间轴，官方T的438点用于等维功率探针。
仅有seed42的五次分层分半，没有神经网络训练或E读取。
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt, welch
from scipy.stats import f_oneway, spearmanr
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from exp_individual_csp_init import ROOT, SUBJECTS, load_training, write_json
from exp_report_mu_prior import RAW

OUT = ROOT / 'MAtt_baseline/results/personal_tf_calibration'
CENTERS = np.arange(6., 39.)
WIDTH = 3.
SPLITS = 5
NATIVE_STARTS = np.arange(5) * 125
OFFICIAL_STARTS = np.rint(np.linspace(0, 438 - 128, 5)).astype(int)


def native_T(subject, expected_labels):
    """原始run连续滤波后按事件裁剪，保持与官方T相同的288试次顺序。"""
    rest_raw, rest_filtered, task, labels = [], [], [], []
    runs = np.atleast_1d(loadmat(RAW / f'A{subject:02d}T.mat', squeeze_me=True,
                               struct_as_record=False)['data'])
    coefficients = butter(4, (4, 40), fs=250, btype='bandpass', output='sos')
    for run in runs:
        targets = np.asarray(run.y).reshape(-1)
        if not len(targets):
            continue
        assert int(run.fs) == 250
        raw = np.asarray(run.X[:, :22], dtype=np.float64).T
        filtered = sosfiltfilt(coefficients, raw, axis=-1)
        for start, label in zip(np.asarray(run.trial).reshape(-1), targets):
            cue = int(start) - 1 + 500
            rest_raw.append(raw[:, cue - 250:cue])
            rest_filtered.append(filtered[:, cue - 250:cue])
            task.append(filtered[:, cue + 125:cue + 875])
            labels.append(int(label) - 1)
    np.testing.assert_array_equal(labels, expected_labels)
    return np.stack(rest_raw), np.stack(rest_filtered), np.stack(task)


def alpha_peak(rest_psd, frequencies, indices):
    spectrum = rest_psd[indices].mean((0, 1))
    candidates = np.flatnonzero((frequencies >= 8) & (frequencies <= 13))
    index = candidates[np.argmax(spectrum[candidates])]
    peak = float(frequencies[index])
    if index not in (candidates[0], candidates[-1]):
        left, center, right = np.log(spectrum[index - 1:index + 2])
        shift = .5 * (left - right) / (left - 2 * center + right)
        peak += float(np.clip(shift, -.5, .5) * np.diff(frequencies)[0])
    return peak


def window_psd(values, fs, starts):
    windows = np.stack([values[..., start:start + fs] for start in starts], axis=2)
    frequencies, spectrum = welch(windows, fs=fs, nperseg=fs, noverlap=0,
                                   nfft=4 * fs, axis=-1)
    # .25Hz为零填充后的积分格点，1秒Hann窗的实际分辨能力另行解释。
    return frequencies, spectrum


def band_power(spectrum, frequencies, centers):
    """在连续带边界线性插值PSD，再作梯形积分，避免布尔选bin的频带合并。"""
    result = []
    for center in np.atleast_1d(centers):
        low, high = center - WIDTH / 2, center + WIDTH / 2
        interior = (frequencies > low) & (frequencies < high)
        endpoints = []
        for edge in (low, high):
            left = int(np.searchsorted(frequencies, edge, side='right') - 1)
            fraction = (edge - frequencies[left]) / (frequencies[left + 1] - frequencies[left])
            endpoints.append((1 - fraction) * spectrum[..., left:left + 1]
                             + fraction * spectrum[..., left + 1:left + 2])
        power = np.concatenate((endpoints[0], spectrum[..., interior], endpoints[1]), axis=-1)
        grid = np.r_[low, frequencies[interior], high]
        result.append(np.trapezoid(power, grid, axis=-1))
    # 输入为trial×channel×time×frequency，输出trial×band×channel×time。
    return np.stack(result, axis=1)


def class_maps(features, labels):
    classes = np.unique(labels)
    means = np.stack([features[labels == c].mean(0) for c in classes])
    centered = means - features.mean(0)
    counts = np.array([(labels == c).sum() for c in classes])
    between = (centered ** 2 * counts.reshape((-1,) + (1,) * (features.ndim - 1))).sum(0)
    within = sum(((features[labels == c] - mean) ** 2).sum(0)
                 for c, mean in zip(classes, means))
    denominator = np.maximum(within / (len(labels) - len(classes)), 1e-20)
    fisher = between / (len(classes) - 1) / denominator
    contrast = (means - means.mean(0)) / np.sqrt(denominator)
    return fisher, contrast


def cosine(a, b):
    return float(np.dot(a.ravel(), b.ravel()) / (np.linalg.norm(a) * np.linalg.norm(b)))


def halves(training, labels, rng):
    first, second = [], []
    for label in range(4):
        index = rng.permutation(training[labels[training] == label])
        cut = 31 + label % 2
        first.extend(index[:cut])
        second.extend(index[cut:])
    return np.array(first), np.array(second)


def probe(features, labels, training, validation):
    values = features.reshape(len(features), -1)
    mean, scale = values[training].mean(0), values[training].std(0) + 1e-6
    standardized = (values - mean) / scale
    classifier = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto')
    classifier.fit(standardized[training], labels[training])
    return classifier.predict_proba(standardized[validation])


def self_checks():
    rng = np.random.default_rng(42)
    values = rng.normal(size=(40, 3, 2))
    labels = np.repeat(np.arange(4), 10)
    actual, _ = class_maps(values, labels)
    expected = f_oneway(*(values[labels == c] for c in range(4)), axis=0).statistic
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    time = np.arange(250) / 250
    frequencies, spectrum = welch(np.sin(2 * np.pi * 10 * time)[None, None, None],
                                   fs=250, nperseg=250, nfft=1000)
    original = band_power(spectrum, frequencies, [10.])
    revised = band_power(.36 * spectrum, frequencies, [10.])
    np.testing.assert_allclose(10 * np.log10(revised / original), 20 * np.log10(.6), atol=1e-12)
    assert abs(float(original.item()) - .5) < .03
    return {'F_matches_scipy_ANOVA': True, 'band_power_scaling_and_ERD': True}


def main(seed):
    OUT.mkdir(parents=True, exist_ok=True)
    checks = self_checks()
    protocol = {
        'seed': seed, 'subjects': SUBJECTS, 'split_repeats': SPLITS,
        'source': 'Thomas2008 time-frequency Fisher criterion; report IAF and class-conditioned ERD',
        'reference': 'https://personal.ntu.edu.sg/ctguan/Publications/C_2008_Kavitha_IEEE_EMBC.pdf',
        'native': 'T only; raw BNCI250Hz, cue=trial_start+2s; rest[-1,0), task[.5,3.5); continuous4-40Hz Butter4, no ICA',
        'official': 'T only; frozen128Hz author438, no extraEA, training252/validation36',
        'centers_hz': CENTERS.tolist(), 'bandwidth_hz': WIDTH,
        'PSD': '1s Hann windows, .25Hz zero-padded integration grid, interpolated continuous band edges',
        'native_window_starts_cue_s': (.5 + NATIVE_STARTS / 250).tolist(),
        'official_window_starts_input_s': (OFFICIAL_STARTS / 128).tolist(),
        'IAF': 'same252 unfiltered pre-cue T trials, all22 mean PSD,8-13Hz, parabolic peak, no historical full-data IAF',
        'selection': 'task band selected solely by mean training F across22 channels and5 windows',
        'probe': 'equal110-dimensional log-power shrinkageLDA, Ttrain fit/Tval evaluation; original seed42 T-selected epoch is optimistic validation reference',
        'scope': 'within-T calibration evidence and validation probes, no E access or new neural training',
        'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    write_json(OUT / 'protocol.json', protocol)
    previous = json.loads((ROOT / 'MAtt_baseline/results/report_mu_prior/measurement.json').read_text())
    records, native_figures, patterns = {}, [], []
    for subject in SUBJECTS:
        values, labels, training, validation = load_training(subject)
        raw_rest, filtered_rest, native_task = native_T(subject, labels)
        rest_f, rest_psd = welch(raw_rest, fs=250, nperseg=250, noverlap=0, nfft=2048)
        peak = alpha_peak(rest_psd, rest_f, training)
        assert abs(peak - previous[f'S{subject:02d}']['alpha_peak_hz']) < 1e-9
        native_f, native_psd = window_psd(native_task, 250, NATIVE_STARTS)
        official_f, official_psd = window_psd(values, 128, OFFICIAL_STARTS)
        native_power = band_power(native_psd, native_f, CENTERS)
        official_power = band_power(official_psd, official_f, CENTERS)
        _, filtered_rest_psd = welch(filtered_rest, fs=250, nperseg=250, noverlap=0, nfft=1000)
        rest_power = band_power(filtered_rest_psd[:, :, None], native_f, CENTERS)
        native_log, official_log = np.log(native_power), np.log(official_power)
        native_F, _ = class_maps(native_log[training], labels[training])
        official_F, _ = class_maps(official_log[training], labels[training])
        native_ERD = np.stack([10 * np.log10(native_power[training[labels[training] == c]].mean(0)
                                            / rest_power[training[labels[training] == c]].mean(0))
                              for c in range(4)])
        best = int(official_F.mean((1, 2)).argmax())
        repeated, profiles_A, profiles_B = [], [], []
        rng = np.random.default_rng(seed + subject)
        for repeat in range(SPLITS):
            first, second = halves(training, labels, rng)
            first_peak, second_peak = (alpha_peak(rest_psd, rest_f, index) for index in (first, second))
            Fa, ca = class_maps(official_log[first], labels[first])
            Fb, cb = class_maps(official_log[second], labels[second])
            na = rng.permutation(labels[first])
            nb = rng.permutation(labels[second])
            _, null_a = class_maps(official_log[first], na)
            _, null_b = class_maps(official_log[second], nb)
            erd = []
            for index in (first, second):
                # 与报告一致先平均功率，再求任务/静息比，随后去掉四类共同部分。
                profile = np.stack([10 * np.log10(native_power[index[labels[index] == c]].mean(0)
                                                  / rest_power[index[labels[index] == c]].mean(0))
                                    for c in range(4)])
                erd.append(profile - profile.mean(0))
            profiles_A.append(ca)
            profiles_B.append(cb)
            selected = int(Fa.mean((1, 2)).argmax())
            person_log = np.log(band_power(official_psd[second], official_f, [first_peak]))
            fixed_log = np.log(band_power(official_psd[second], official_f, [10.]))
            person_F, _ = class_maps(person_log, labels[second])
            fixed_F, _ = class_maps(fixed_log, labels[second])
            hand_first, hand_second = first[labels[first] < 2], second[labels[second] < 2]
            _, hand_a = class_maps(official_log[hand_first], labels[hand_first])
            _, hand_b = class_maps(official_log[hand_second], labels[hand_second])
            repeated.append({'repeat': repeat, 'IAF_first': first_peak, 'IAF_second': second_peak,
                             'band_rank_rho': float(spearmanr(Fa.mean((1, 2)), Fb.mean((1, 2))).statistic),
                             'class_map_cosine': cosine(ca, cb), 'hand_map_cosine': cosine(hand_a, hand_b),
                             'permuted_class_map_cosine': cosine(null_a, null_b),
                             'ERD_class_contrast_cosine': cosine(*erd),
                             'selected_first_hz': float(CENTERS[selected]),
                             'selected_second_hz': float(CENTERS[Fb.mean((1, 2)).argmax()]),
                             'held_half_F_selected': float(Fb[selected].mean()),
                             'held_half_F_personal_IAF': float(person_F.mean()),
                             'held_half_F_fixed10': float(fixed_F.mean())})
        probabilities = {}
        for name, center in [('personal_IAF', peak), ('fixed10', 10.), ('task_selected', CENTERS[best])]:
            features = np.log(band_power(official_psd, official_f, [center]))
            probabilities[name] = probe(features, labels, training, validation)
        reference = ROOT / f'MAtt_baseline/results/individual_csp_init/S{subject:02d}_original_s42_validation.npy'
        probabilities['original_MAtt'] = np.load(reference)
        np.savez_compressed(OUT / f'S{subject:02d}_calibration.npz',
                            labels=labels, training=training, validation=validation,
                            native_F=native_F, official_F=official_F, native_class_ERD=native_ERD,
                            class_patterns_A=np.stack(profiles_A), class_patterns_B=np.stack(profiles_B),
                            **probabilities)
        record = {'IAF_hz': peak, 'task_selected_hz': float(CENTERS[best]),
                  'native_best_hz': float(CENTERS[native_F.mean((1, 2)).argmax()]),
                  'IAF_percentile_among_band_F': float((official_F.mean((1, 2)) <= np.interp(peak, CENTERS, official_F.mean((1, 2)))).mean()),
                  'repeats': repeated,
                  'T_validation_accuracy': {name: float((p.argmax(1) == labels[validation]).mean())
                                             for name, p in probabilities.items()}}
        records[f'S{subject:02d}'] = record
        native_figures.append(native_F.mean(1))
        patterns.append((profiles_A, profiles_B))
        print(f'S{subject:02d}', 'IAF', round(peak, 2), 'task_band', CENTERS[best],
              'map_cos', round(np.mean([row['class_map_cosine'] for row in repeated]), 3),
              record['T_validation_accuracy'], flush=True)
    matching = np.array([[np.mean([cosine(patterns[i][0][k], patterns[j][1][k]) for k in range(SPLITS)])
                          for j in range(9)] for i in range(9)])
    matched = np.diag(matching)
    mismatched = (matching.sum(1) - matched) / 8
    # 九人对应关系整体置换，保留交叉匹配矩阵的依赖结构。
    assignments = np.array(list(itertools.permutations(range(9))), dtype=np.int8)
    null = matching[np.arange(9)[None], assignments].mean(1)
    pvalue = float((null >= matched.mean() - 1e-12).mean())
    write_json(OUT / 'calibration_summary.json', {
        'scope': protocol['scope'], 'subjects': records, 'self_checks': checks,
        'profile_matching_matrix': matching.tolist(),
        'own_profile_cosine': float(matched.mean()), 'other_profile_cosine': float(mismatched.mean()),
        'own_profile_assignment_permutation_p_exploratory': pvalue,
        'assignment_permutations': len(assignments),
        'validation_accuracy': {name: float(np.mean([r['T_validation_accuracy'][name] for r in records.values()]))
                                for name in probabilities},
    })
    figure, axes = plt.subplots(3, 3, figsize=(11, 9), sharex=True, sharey=True)
    upper = max(np.log1p(f).max() for f in native_figures)
    for subject, axis, values in zip(SUBJECTS, axes.flat, native_figures):
        drawn = axis.imshow(np.log1p(values), aspect='auto', origin='lower',
                            extent=(.75, 3.25, 5.5, 38.5), vmin=0, vmax=upper, cmap='viridis')
        axis.axhline(records[f'S{subject:02d}']['IAF_hz'], color='white', linestyle='--', linewidth=1)
        axis.set_title(f'S{subject:02d}')
    for axis in axes[-1]:
        axis.set_xlabel('Window centre after cue (s)')
    for axis in axes[:, 0]:
        axis.set_ylabel('Band centre (Hz)')
    figure.colorbar(drawn, ax=axes, label='log(1 + mean channel F)', fraction=.025, pad=.03)
    figure.suptitle('T-training class discriminability; dashed line = resting IAF')
    figure.savefig(OUT / 'native_T_fisher_maps.png', dpi=180, bbox_inches='tight')
    plt.close(figure)
    print('Complete, T data only', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, choices=(42,), required=True)
    main(parser.parse_args().seed)
