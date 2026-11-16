"""미래 정보 누출 방지: 이력 피처, 사용자 샘플링, 날짜 분할."""
import numpy as np
import pandas as pd
import pytest

from prepare_data import split_day, uid_bucket
from train_features import check_no_leak, history_features


@pytest.fixture
def log():
    # 사용자 1: 노출 3번 (두 번째에 클릭), 사용자 2: 노출 2번
    return pd.DataFrame({
        "uid":       [1, 2, 1, 1, 2],
        "campaign":  [10, 10, 20, 10, 20],
        "timestamp": [100, 150, 400, 1000, 3700],
        "click":     [0, 1, 1, 0, 0],
        "cost":      [1.0, 2.0, 3.0, 4.0, 5.0],
    })


def test_history_features_use_only_the_past(log):
    h = history_features(log)
    assert h.n_prev.tolist() == [0, 0, 1, 2, 1]
    assert h.n_prev_campaign.tolist() == [0, 0, 0, 1, 0]
    assert h.since_prev.tolist() == [-1, -1, 300, 600, 3550]
    assert h.since_first.tolist() == [0, 0, 300, 900, 3550]
    # 자기 자신의 클릭은 세지 않는다: 사용자 1 의 클릭(2번째 노출)은 3번째 노출부터 보인다
    assert h.n_prev_clicks.tolist() == [0, 0, 0, 1, 1]
    check_no_leak(log, h)


def test_history_features_do_not_change_when_future_rows_are_added(log):
    # 미래 행을 붙여도 기존 행의 피처가 그대로여야 과거 정보만 쓴 것이다
    future = pd.DataFrame({"uid": [1, 2], "campaign": [10, 10], "timestamp": [5000, 6000],
                           "click": [1, 1], "cost": [1.0, 1.0]})
    before = history_features(log)
    after = history_features(pd.concat([log, future], ignore_index=True)).iloc[:len(log)]
    pd.testing.assert_frame_equal(before, after)


def test_history_features_require_time_order(log):
    with pytest.raises(AssertionError):
        history_features(log.iloc[::-1].reset_index(drop=True))


def test_check_no_leak_catches_own_click(log):
    h = history_features(log)
    h["n_prev_clicks"] = log.groupby("uid").click.cumsum()   # 자기 클릭까지 센 잘못된 버전
    with pytest.raises(AssertionError):
        check_no_leak(log, h)


def test_uid_bucket_is_deterministic_and_uniform():
    uid = pd.Series(np.arange(200_000))
    b = uid_bucket(uid)
    np.testing.assert_array_equal(b, uid_bucket(uid))
    assert b.min() == 0 and b.max() == 99
    assert (b < 40).mean() == pytest.approx(0.4, abs=0.01)


def test_split_day_is_a_day_boundary():
    days = pd.Series(np.repeat(np.arange(10), 100))     # 하루 100행씩 10일
    assert split_day(days, 0.7) == 7                    # 0~6일 = 70%, 7일부터 시뮬레이션
