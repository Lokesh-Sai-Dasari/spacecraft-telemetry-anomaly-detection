import pytest

from telemetry_ad.evaluation import EventCounts, overlaps, score_channel, score_many


def test_overlap_inclusive_ends():
    assert overlaps((0, 10), (10, 20))
    assert not overlaps((0, 9), (10, 20))
    assert overlaps((5, 6), (0, 100))


def test_one_detection_covering_label_is_one_tp():
    c = score_channel(predicted=[(90, 210)], labeled=[(100, 200)])
    assert (c.tp, c.fp, c.fn) == (1, 0, 0)


def test_many_detections_inside_one_label_count_once_and_are_not_fp():
    c = score_channel(predicted=[(100, 110), (150, 160), (190, 195)], labeled=[(100, 200)])
    assert (c.tp, c.fp, c.fn) == (1, 0, 0)


def test_one_detection_spanning_two_labels_gives_two_tp():
    c = score_channel(predicted=[(0, 1000)], labeled=[(100, 200), (500, 600)])
    assert (c.tp, c.fp, c.fn) == (2, 0, 0)


def test_misses_and_false_alarms():
    c = score_channel(predicted=[(0, 10), (300, 320)], labeled=[(100, 200), (310, 400)])
    assert (c.tp, c.fp, c.fn) == (1, 1, 1)


def test_no_predictions():
    c = score_channel([], [(1, 2), (5, 6)])
    assert (c.tp, c.fp, c.fn) == (0, 0, 2)
    assert c.precision == 0 and c.recall == 0 and c.f_beta(0.5) == 0


def test_metrics_and_aggregation():
    total = score_many({
        "A": ([(0, 5), (50, 60)], [(0, 3)]),        # tp1 fp1
        "B": ([(10, 20)], [(15, 16), (100, 120)]),  # tp1 fn1
    })
    assert (total.tp, total.fp, total.fn) == (2, 1, 1)
    assert total.precision == pytest.approx(2 / 3)
    assert total.recall == pytest.approx(2 / 3)
    p, r = 2 / 3, 2 / 3
    assert total.f_beta(0.5) == pytest.approx(1.25 * p * r / (0.25 * p + r))


def test_f05_weights_precision():
    high_p = EventCounts(tp=8, fp=0, fn=8)   # P=1.0, R=0.5
    high_r = EventCounts(tp=8, fp=8, fn=0)   # P=0.5, R=1.0
    assert high_p.f_beta(0.5) > high_r.f_beta(0.5)
