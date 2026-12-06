import numpy as np
import pytest

from telemetry_ad.thresholding import (SD_LIM, buffer_and_group, dynamic_threshold,
                                       find_epsilon, group_sequences, pad_mask, prune,
                                       static_threshold)


def test_group_sequences_basic():
    mask = np.array([0, 1, 1, 0, 0, 1, 0, 1, 1, 1], dtype=bool)
    assert group_sequences(mask) == [(1, 2), (5, 5), (7, 9)]
    assert group_sequences(mask, min_len=2) == [(1, 2), (7, 9)]
    assert group_sequences(np.zeros(5, bool)) == []
    assert group_sequences(np.ones(3, bool)) == [(0, 2)]


def test_pad_mask_and_buffer_merge():
    mask = np.zeros(50, bool)
    mask[[10, 14]] = True
    assert buffer_and_group(mask, 2) == [(8, 16)]
    assert buffer_and_group(mask, 1) == [(9, 11), (13, 15)]
    assert buffer_and_group(mask, 0) == [(10, 10), (14, 14)]
    edge = np.zeros(5, bool)
    edge[0] = True
    assert pad_mask(edge, 3).tolist() == [True, True, True, True, False]


def test_find_epsilon_separates_spike_from_noise():
    rng = np.random.default_rng(0)
    e = np.abs(rng.normal(0, 0.05, 2000))
    e[1000:1020] = 1.0
    eps = find_epsilon(e, buffer=10)
    assert e[:1000].max() < eps < 1.0


def test_find_epsilon_defaults_to_sd_limit_when_no_candidate_qualifies():
    # Six well separated spikes -> every z yields > 5 runs -> fallback.
    e = np.full(3000, 0.1)
    for c in (100, 600, 1100, 1600, 2100, 2600):
        e[c:c + 3] = 5.0
    eps = find_epsilon(e, buffer=0)
    assert eps == pytest.approx(e.mean() + SD_LIM * e.std())


def test_find_epsilon_constant_errors_is_inf():
    assert find_epsilon(np.full(100, 0.3)) == float("inf")


def test_prune_drops_run_close_to_noise_floor():
    e = np.full(100, 0.10)
    e[10:13] = 1.0     # clearly anomalous
    e[50:52] = 0.105   # only 5% above the floor -> pruned
    e[80:82] = 0.30
    seqs = [(10, 12), (50, 51), (80, 81)]
    # sorted maxes 1.0, 0.30, 0.105, floor 0.10: drops 70%, 65%, 4.8%
    assert prune(e, seqs, non_anom_max=0.10, p=0.13) == [(10, 12), (80, 81)]


def test_prune_keeps_small_run_above_a_later_big_drop():
    # 1.0 -> 0.95 is only a 5% drop, but 0.95 -> 0.1 is large, so both stay.
    e = np.full(60, 0.1)
    e[5:7], e[30:32] = 1.0, 0.95
    assert prune(e, [(5, 6), (30, 31)], non_anom_max=0.1) == [(5, 6), (30, 31)]


def test_prune_removes_everything_when_no_clear_gap():
    e = np.full(50, 1.0)
    e[5:7] = 1.05
    assert prune(e, [(5, 6)], non_anom_max=1.0, p=0.13) == []


def _signal(n, seed):
    rng = np.random.default_rng(seed)
    return np.sin(np.arange(n) / 30.0) + 0.02 * rng.normal(size=n)


def test_dynamic_threshold_finds_injected_anomaly_only():
    rng = np.random.default_rng(1)
    errors = rng.normal(0, 0.05, 6000)
    errors[4000:4050] += 2.0
    det = dynamic_threshold(errors, _signal(6000, 1), buffer=50)
    assert len(det.sequences) == 1
    s, e = det.sequences[0]
    assert s <= 4050 and e >= 4000
    assert np.isfinite(det.threshold[4000:4050]).all()


def test_dynamic_threshold_short_series_shrinks_window():
    rng = np.random.default_rng(3)
    errors = rng.normal(0, 0.05, 1500)   # shorter than the 2100-step history
    errors[900:930] += 2.0
    det = dynamic_threshold(errors, _signal(1500, 3), buffer=20)
    assert len(det.sequences) == 1 and det.sequences[0][0] <= 930 <= det.sequences[0][1] + 30


def test_dynamic_threshold_quiet_series_flags_nothing():
    rng = np.random.default_rng(2)
    errors = rng.normal(0, 0.001, 3000)  # below the absolute 0.05 error guard
    assert dynamic_threshold(errors, _signal(3000, 2)).sequences == []


@pytest.mark.parametrize("k", [3.0, 4.0])
def test_static_threshold_flags_spike(k):
    errors = np.zeros(1000)
    errors[500:520] = 5.0
    det = static_threshold(errors, span=5, k=k, buffer=0)
    assert len(det.sequences) == 1 and det.sequences[0][0] >= 500
