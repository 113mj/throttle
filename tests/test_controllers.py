"""컨트롤러: PID 방향과 범위, 하루 넘김, 페이싱 비율, 성과 피드백 비율, 작은 폐루프."""
import numpy as np
import pytest

from controllers import PID, TAU_RANGE, FeedbackPID, FixedThreshold, Pacing, Step

DAY = 86400


def step(spent, target, k=0, remaining=0.5, target_next=0.01, score=None, cost=None):
    return Step(k=k, spent_frac=spent, target_frac=target, target_next=target_next,
                remaining=remaining, score=np.ones(1) if score is None else score,
                cost=np.ones(1) if cost is None else cost)


def test_pid_lowers_threshold_when_underspending():
    c = PID(tau0=1.0)
    c.start_day()
    c.update(step(spent=0.2, target=0.3))
    assert c.threshold < 1.0


def test_pid_raises_threshold_when_overspending():
    c = PID(tau0=1.0)
    c.start_day()
    c.update(step(spent=0.4, target=0.3))
    assert c.threshold > 1.0


def test_pid_threshold_is_clipped():
    c = PID(tau0=1.0, kp=1e4)
    c.start_day()
    c.update(step(spent=1.0, target=0.0))
    assert c.threshold == pytest.approx(TAU_RANGE)
    c.update(step(spent=0.0, target=1.0))
    assert c.threshold == pytest.approx(1 / TAU_RANGE)


def test_pid_carries_mean_log_threshold_to_next_day():
    c = PID(tau0=1.0)
    c.start_day()
    c.update(step(spent=0.4, target=0.3))
    c.update(step(spent=0.5, target=0.3))
    expected = float(np.exp(np.mean(c.day_log_taus)))
    c.end_day()
    c.start_day()
    assert c.threshold == pytest.approx(expected)
    assert c.integral == 0.0


def test_pacing_rate_matches_plan():
    c = Pacing(tau=1.0)
    # 남은 예산 0.6, 남은 목표 비율 0.4 중 다음 구간 0.02 -> 계획 소진 0.03, 후보 비용 0.3 -> 10%
    c.update(step(spent=0.4, target=0.6, remaining=0.6, target_next=0.02,
                  score=np.array([2.0, 2.0, 0.5]), cost=np.array([0.1, 0.2, 5.0])))
    assert c.rate == pytest.approx(0.1)


def test_feedback_floor_blocks_low_scores_even_if_pid_threshold_is_low():
    c = FeedbackPID(tau0=1e-3, floor=1.0, mode="none")
    assert c.decide(np.array([0.5, 2.0])).tolist() == [False, True]


def delayed_stream(now, true_scale=1.0, n=200_000, seed=0):
    """최근 4일 노출. 지연은 0~2일 균등 -> F(t) = min(t / 2일, 1)."""
    rng = np.random.default_rng(seed)
    ts = now - rng.uniform(0, 4 * DAY, n)
    p = np.full(n, 0.05)
    label = (rng.random(n) < p * true_scale).astype(int)
    conv_ts = np.where(label == 1, ts + rng.uniform(0, 2 * DAY, n), np.inf)
    return {"ts": ts, "p": p, "label": label, "conv_ts": conv_ts}


def cdf(t):
    return np.clip(t / (2 * DAY), 0, 1)


def run_day(c, shown, now):
    c.start_day()
    c.observe(shown)
    c.end_day(now)
    return c.ratio


@pytest.mark.parametrize("scale", [1.0, 0.5])
def test_delay_feedback_measures_true_conversion_rate(scale):
    now = 10 * DAY
    c = FeedbackPID(tau0=1.0, floor=0.0, mode="delay", delay_cdf=cdf)
    assert run_day(c, delayed_stream(now, scale), now) == pytest.approx(scale, rel=0.05)


def test_naive_feedback_mistakes_delay_for_a_drop():
    # 지연을 무시하면 아직 안 들어온 전환을 "전환 감소"로 읽는다 (실험 7 의 오경보)
    now = 10 * DAY
    c = FeedbackPID(tau0=1.0, floor=0.0, mode="naive")
    assert run_day(c, delayed_stream(now), now) < 0.8


def test_baseline_removes_constant_bias():
    # 모델이 평소에도 2배 과대평가하면 비율이 0.5 로 나온다. 기준값으로 나누면 1 로 돌아온다
    now = 10 * DAY
    biased = delayed_stream(now, true_scale=0.5)
    plain = FeedbackPID(tau0=1.0, floor=0.0, mode="delay", delay_cdf=cdf)
    assert run_day(plain, biased, now) == pytest.approx(0.5, rel=0.05)

    c = FeedbackPID(tau0=1.0, floor=0.0, mode="delay", delay_cdf=cdf, baseline_days=1)
    assert run_day(c, biased, now) == 1.0                 # 기준 기간에는 보정하지 않는다
    c.hist = {k: [] for k in c.hist}
    assert run_day(c, delayed_stream(now + DAY, 0.5, seed=1), now + DAY) == pytest.approx(1.0, rel=0.05)


def replay(controller, inflate=1.0, steps=96, n=2000, budget=100.0, seed=0):
    """하루 재생 축소판: 균일한 목표 곡선, 비용 0.01, 점수는 로그정규. 구간별 누적 소진을 돌려준다."""
    rng = np.random.default_rng(seed)
    spent, curve = 0.0, []
    controller.start_day()
    for k in range(steps):
        score = rng.lognormal(0, 1, n) * inflate
        cost = np.full(n, 0.01)
        show = controller.decide(score)
        spent += min(cost[show].sum(), budget - spent)
        target = (k + 1) / steps
        controller.update(Step(k, spent / budget, target, 1 / steps, budget - spent, score, cost))
        curve.append(spent / budget)
    return np.array(curve)


def test_pid_recovers_from_inflated_scores_over_days():
    # 실험 2 의 축소판: 점수가 4.5배 부풀면 고정 임계값은 매일 아침에 예산을 다 쓴다.
    # PID 는 첫날 일부 앞서 쓰지만, 하루 평균 임계값을 다음 날로 넘기며 목표 곡선으로 돌아온다
    target = np.arange(1, 97) / 96
    tau = 5.1        # 부풀지 않은 점수에서 하루 예산을 맞추는 임계값 (상위 약 5.2%)
    fixed = replay(FixedThreshold(tau), inflate=4.5)
    assert np.argmax(fixed >= 0.999) < 24                # 6시 전에 예산 소진

    pid = PID(tau)
    gaps = []
    for day in range(4):
        curve = replay(pid, inflate=4.5, seed=day)
        gaps.append(np.abs(curve - target).mean())
        pid.end_day()
    assert gaps[0] < np.abs(fixed - target).mean()
    assert gaps[-1] < 0.03
    assert pid.threshold > 3 * tau                       # 임계값을 스스로 올렸다
