"""Human-movement validation metrics for musculoskeletal forward simulations.

Provides Fitts' Law and finger-touch FFitts' Law regressions, banded 3D trajectory
Dynamic Time Warping (DTW), kinematic smoothness and submovement metrics, paired and
global muscle co-contraction indices, eye-head-hand coordination timing, and a
composite policy human-likeness acceptance check.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class FittsTrial:
    """Single target-acquisition rollout record for speed-accuracy regression."""

    amplitude_m: float
    target_width_m: float
    movement_time_s: float
    success: bool = True
    endpoint_error_m: float = 0.0

    def __post_init__(self) -> None:
        for name in ("amplitude_m", "target_width_m", "movement_time_s"):
            val = float(getattr(self, name))
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        err = float(self.endpoint_error_m)
        if not math.isfinite(err) or err < 0.0:
            raise ValueError("endpoint_error_m must be finite and non-negative")


@dataclass(frozen=True)
class FittsLawFit:
    """Ordinary least-squares Fitts' / FFitts' Law regression summary."""

    intercept_s: float
    slope_s_per_bit: float
    throughput_bps: float
    r_squared: float
    error_rate: float
    n_conditions: int
    adheres: bool


def _ols_fitts(
    ids: np.ndarray,
    mts: np.ndarray,
    error_rate: float,
    min_r_squared: float,
) -> FittsLawFit:
    if len(ids) < 2 or float(np.ptp(ids)) <= 1e-9:
        raise ValueError(
            "At least two distinct Index of Difficulty conditions required"
        )
    mean_x = float(np.mean(ids))
    mean_y = float(np.mean(mts))
    dx = ids - mean_x
    dy = mts - mean_y
    slope = float(np.dot(dx, dy) / np.dot(dx, dx))
    intercept = mean_y - slope * mean_x
    pred = intercept + slope * ids
    ss_res = float(np.sum((mts - pred) ** 2))
    ss_tot = float(np.sum(dy**2))
    r2 = 1.0 if ss_tot <= 1e-12 else max(0.0, 1.0 - ss_res / ss_tot)
    throughput = float(1.0 / slope) if slope > 1e-9 else 0.0
    adheres = bool(slope > 0.0 and r2 >= min_r_squared)
    return FittsLawFit(
        intercept_s=intercept,
        slope_s_per_bit=slope,
        throughput_bps=throughput,
        r_squared=r2,
        error_rate=error_rate,
        n_conditions=int(len(ids)),
        adheres=adheres,
    )


def fit_fitts_law(
    trials: Sequence[FittsTrial],
    *,
    min_r_squared: float = 0.75,
    group_by_condition: bool = True,
) -> FittsLawFit:
    """Fit Shannon Fitts' Law ``MT = a + b * log2(D / W + 1)`` across trials."""
    if len(trials) < 2:
        raise ValueError("At least two trials are required to fit Fitts' Law")
    err_rate = 1.0 - float(np.mean([1.0 if t.success else 0.0 for t in trials]))

    if group_by_condition:
        buckets: dict[tuple[float, float], list[float]] = {}
        for tr in trials:
            key = (round(tr.amplitude_m, 6), round(tr.target_width_m, 6))
            buckets.setdefault(key, []).append(tr.movement_time_s)
        ids_list = [math.log2(d / w + 1.0) for (d, w) in buckets]
        mts_list = [float(np.mean(vals)) for vals in buckets.values()]
        ids = np.asarray(ids_list, dtype=np.float64)
        mts = np.asarray(mts_list, dtype=np.float64)
    else:
        ids = np.array(
            [math.log2(t.amplitude_m / t.target_width_m + 1.0) for t in trials],
            dtype=np.float64,
        )
        mts = np.array([t.movement_time_s for t in trials], dtype=np.float64)

    return _ols_fitts(ids, mts, err_rate, min_r_squared)


def fit_ffitts_law(
    trials: Sequence[FittsTrial],
    *,
    finger_sigma_a_m: float = 0.0014,
    min_r_squared: float = 0.75,
) -> FittsLawFit:
    """Fit Bi, Li and Zhai (2013) finger-touch FFitts' Law using endpoint spread.

    Groups trials by ``(amplitude_m, target_width_m)``, estimates effective width
    ``W_e = sqrt(2 * pi * e * max(eps, sigma^2 - sigma_a^2))`` from endpoint errors,
    and regresses condition mean ``MT`` against ``log2(D / W_e + 1)``.
    """
    sig_a = float(finger_sigma_a_m)
    if not math.isfinite(sig_a) or sig_a < 0.0:
        raise ValueError("finger_sigma_a_m must be finite and non-negative")
    if len(trials) < 4:
        raise ValueError("At least four trials across two conditions are required")

    err_rate = 1.0 - float(np.mean([1.0 if t.success else 0.0 for t in trials]))
    buckets: dict[tuple[float, float], list[FittsTrial]] = {}
    for tr in trials:
        key = (round(tr.amplitude_m, 6), round(tr.target_width_m, 6))
        buckets.setdefault(key, []).append(tr)

    factor = math.sqrt(2.0 * math.pi * math.e)  # ~4.1327
    ids_list: list[float] = []
    mts_list: list[float] = []
    for (d, w), group in buckets.items():
        errs = np.array([g.endpoint_error_m for g in group], dtype=np.float64)
        sigma_sq = float(np.mean(errs**2)) if len(errs) > 0 else (w / factor) ** 2
        net_var = max(1e-8, sigma_sq - sig_a**2)
        w_eff = factor * math.sqrt(net_var)
        ids_list.append(math.log2(d / w_eff + 1.0))
        mts_list.append(float(np.mean([g.movement_time_s for g in group])))

    return _ols_fitts(
        np.asarray(ids_list, dtype=np.float64),
        np.asarray(mts_list, dtype=np.float64),
        err_rate,
        min_r_squared,
    )


def trajectory_dtw_distance(
    sim_xyz: np.ndarray,
    ref_xyz: np.ndarray,
    *,
    window_ratio: float = 0.25,
    align_endpoints: bool = True,
    normalize_by_displacement: bool = True,
) -> float:
    """Compute Sakoe-Chiba banded 3D Dynamic Time Warping mean step distance.

    Args:
        sim_xyz: Simulated end-effector trajectory ``(N, D)``.
        ref_xyz: Reference human trajectory ``(M, D)``.
        window_ratio: Sakoe-Chiba warping band fraction in ``(0, 1]``.
        align_endpoints: Translate both trajectories to start at the origin.
        normalize_by_displacement: Divide distance by reference net displacement.

    Returns:
        Normalized (or metric [m]) mean per-step DTW path discrepancy.
    """
    a = np.asarray(sim_xyz, dtype=np.float64)
    b = np.asarray(ref_xyz, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError("sim_xyz and ref_xyz must be 2D arrays with matching columns")
    if len(a) < 2 or len(b) < 2 or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("trajectories must be finite with at least two samples")
    if not 0.0 < window_ratio <= 1.0:
        raise ValueError("window_ratio must lie in (0, 1]")

    if align_endpoints:
        a = a - a[0:1]
        b = b - b[0:1]

    scale = 1.0
    if normalize_by_displacement:
        disp = float(np.linalg.norm(b[-1] - b[0]))
        path_len = float(np.sum(np.linalg.norm(np.diff(b, axis=0), axis=1)))
        scale = max(disp, 0.25 * path_len, 1e-6)

    n, m = len(a), len(b)
    band = max(abs(n - m), int(math.ceil(window_ratio * max(n, m))))
    dp = np.full((n + 1, m + 1), np.inf, dtype=np.float64)
    steps = np.zeros((n + 1, m + 1), dtype=np.int64)
    dp[0, 0] = 0.0

    for i in range(1, n + 1):
        center = int(round((i * m) / float(n)))
        j_lo = max(1, center - band)
        j_hi = min(m, center + band)
        if i == n:
            j_hi = m
        for j in range(j_lo, j_hi + 1):
            cost = float(np.linalg.norm(a[i - 1] - b[j - 1]))
            prev_vals = (dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
            prev_steps = (steps[i - 1, j], steps[i, j - 1], steps[i - 1, j - 1])
            best_k = int(np.argmin(prev_vals))
            dp[i, j] = cost + prev_vals[best_k]
            steps[i, j] = prev_steps[best_k] + 1

    mean_dist = float(dp[n, m] / max(int(steps[n, m]), 1))
    return mean_dist / scale


@dataclass(frozen=True)
class KinematicSmoothness:
    """Bell-shaped velocity and dimensionless jerk descriptors of a reaching movement."""

    dimensionless_squared_jerk: float
    time_to_peak_speed_fraction: float
    peak_to_mean_speed_ratio: float
    submovement_peaks: int


def evaluate_kinematic_smoothness(
    positions: np.ndarray,
    dt: float,
    *,
    peak_prominence_fraction: float = 0.15,
) -> KinematicSmoothness:
    """Compute dimensionless squared jerk, speed symmetry, and submovement peak count."""
    pts = np.asarray(positions, dtype=np.float64)
    step = float(dt)
    if pts.ndim != 2 or len(pts) < 5 or not np.isfinite(pts).all():
        raise ValueError("positions must be finite 2D with at least 5 samples")
    if not math.isfinite(step) or step <= 0.0:
        raise ValueError("dt must be finite and positive")

    vel = np.gradient(pts, step, axis=0)
    acc = np.gradient(vel, step, axis=0)
    jerk = np.gradient(acc, step, axis=0)

    speed = np.linalg.norm(vel, axis=1)
    peak_idx = int(np.argmax(speed))
    peak_speed = float(speed[peak_idx])
    mean_speed = max(float(np.mean(speed)), 1e-9)
    duration = step * (len(pts) - 1)
    amplitude = max(float(np.linalg.norm(pts[-1] - pts[0])), 1e-6)

    jerk_sq_integral = float(np.sum(np.sum(jerk**2, axis=1)) * step)
    dsj = 0.5 * jerk_sq_integral * (duration**5) / (amplitude**2)

    # Count local speed maxima exceeding peak_prominence_fraction * peak_speed
    min_height = peak_prominence_fraction * max(peak_speed, 1e-9)
    peaks = 0
    for k in range(1, len(speed) - 1):
        if (
            speed[k] >= min_height
            and speed[k] > speed[k - 1]
            and speed[k] >= speed[k + 1]
        ):
            peaks += 1
    peaks = max(peaks, 1 if peak_speed > 1e-9 else 0)

    return KinematicSmoothness(
        dimensionless_squared_jerk=float(dsj),
        time_to_peak_speed_fraction=float(peak_idx / max(len(speed) - 1, 1)),
        peak_to_mean_speed_ratio=float(peak_speed / mean_speed),
        submovement_peaks=int(peaks),
    )


def co_contraction_index(
    activations: np.ndarray,
    pairs: Sequence[tuple[int, int]] | None = None,
) -> float:
    """Compute Rudolph (2000) muscle co-contraction index in ``[0, 2]``.

    When ``pairs`` is provided, averages paired agonist-antagonist co-contraction
    ``2 * (min(a1, a2) / (a1 + a2 + eps)) * (a1 + a2)`` (which simplifies to
    ``2 * min(a1, a2)`` for non-negative activations). When ``pairs`` is ``None``,
    returns twice the per-step 25th-percentile activation across all muscles to
    detect global non-selective stiffening.
    """
    act = np.asarray(activations, dtype=np.float64)
    if act.ndim != 2 or act.shape[0] < 1 or act.shape[1] < 2:
        raise ValueError("activations must be 2D (T, n_muscles>=2)")
    if not np.isfinite(act).all():
        raise ValueError("activations must be finite")
    clamped = np.clip(act, 0.0, 1.0)

    if pairs:
        vals: list[float] = []
        for idx_a, idx_b in pairs:
            if not (0 <= idx_a < clamped.shape[1] and 0 <= idx_b < clamped.shape[1]):
                raise ValueError("muscle pair index out of bounds")
            a1 = clamped[:, idx_a]
            a2 = clamped[:, idx_b]
            denom = np.maximum(a1 + a2, 1e-9)
            cci_t = (np.minimum(a1, a2) / denom) * (a1 + a2) * 2.0
            vals.append(float(np.mean(cci_t)))
        return float(np.mean(vals))

    return float(2.0 * np.mean(np.percentile(clamped, 25.0, axis=1)))


@dataclass(frozen=True)
class CoordinationMetrics:
    """Temporal and spatial coupling between gaze, head rotation, and hand motion."""

    eye_to_head_latency_s: float
    gaze_to_hand_latency_s: float
    head_contribution_ratio: float


def _onset_time(signal: np.ndarray, dt: float, threshold_frac: float = 0.10) -> float:
    speed = np.abs(np.gradient(signal, dt))
    peak = float(np.max(speed))
    if peak <= 1e-9:
        return 0.0
    hits = np.flatnonzero(speed >= threshold_frac * peak)
    return float(hits[0] * dt) if len(hits) > 0 else 0.0


def evaluate_eye_head_hand_coordination(
    gaze_angle_rad: np.ndarray,
    head_angle_rad: np.ndarray,
    hand_disp_m: np.ndarray,
    dt: float,
) -> CoordinationMetrics:
    """Measure eye-to-head and gaze-to-hand onset latencies and head contribution."""
    gaze = np.asarray(gaze_angle_rad, dtype=np.float64).ravel()
    head = np.asarray(head_angle_rad, dtype=np.float64).ravel()
    hand = np.asarray(hand_disp_m, dtype=np.float64).ravel()
    step = float(dt)
    if not (len(gaze) == len(head) == len(hand) and len(gaze) >= 4):
        raise ValueError("gaze, head, and hand series must have equal length >= 4")
    if not (
        math.isfinite(step)
        and step > 0.0
        and np.isfinite(gaze).all()
        and np.isfinite(head).all()
        and np.isfinite(hand).all()
    ):
        raise ValueError("coordination inputs and dt must be finite")

    t_gaze = _onset_time(gaze, step)
    t_head = _onset_time(head, step)
    t_hand = _onset_time(hand, step)

    delta_gaze = float(gaze[-1] - gaze[0])
    delta_head = float(head[-1] - head[0])
    if abs(delta_gaze) <= 1e-6:
        ratio = 0.0
    else:
        ratio = float(np.clip(delta_head / delta_gaze, -1.0, 2.0))

    return CoordinationMetrics(
        eye_to_head_latency_s=t_head - t_gaze,
        gaze_to_hand_latency_s=t_hand - t_gaze,
        head_contribution_ratio=ratio,
    )


@dataclass(frozen=True)
class HumanLikenessThresholds:
    """Acceptance thresholds guarding trained policies against Sim2Human artifacts."""

    min_fitts_r_squared: float = 0.75
    max_normalized_dtw: float = 0.35
    max_co_contraction: float = 0.45
    max_submovement_peaks: int = 3


@dataclass(frozen=True)
class HumanLikenessReport:
    """Composite validation verdict and per-criterion diagnostics."""

    passed: bool
    fitts: FittsLawFit
    mean_normalized_dtw: float
    mean_co_contraction: float
    mean_submovement_peaks: float
    checks: dict[str, bool]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_policy_human_likeness(
    trials: Sequence[FittsTrial],
    sim_trajectories: Sequence[np.ndarray],
    ref_trajectories: Sequence[np.ndarray],
    muscle_activations: Sequence[np.ndarray],
    *,
    dt: float = 0.02,
    antagonist_pairs: Sequence[tuple[int, int]] | None = None,
    thresholds: HumanLikenessThresholds = HumanLikenessThresholds(),
) -> HumanLikenessReport:
    """Evaluate a policy rollout suite against Fitts' Law, DTW, CCI, and smoothness."""
    if len(sim_trajectories) != len(ref_trajectories) or not sim_trajectories:
        raise ValueError(
            "sim_trajectories and ref_trajectories must be non-empty pairs"
        )
    if not muscle_activations:
        raise ValueError("muscle_activations must contain at least one rollout")

    fitts = fit_fitts_law(trials, min_r_squared=thresholds.min_fitts_r_squared)
    dtws = [
        trajectory_dtw_distance(sim, ref)
        for sim, ref in zip(sim_trajectories, ref_trajectories)
    ]
    smooth_peaks = [
        evaluate_kinematic_smoothness(sim, dt).submovement_peaks
        for sim in sim_trajectories
    ]
    ccis = [
        co_contraction_index(act, pairs=antagonist_pairs) for act in muscle_activations
    ]

    mean_dtw = float(np.mean(dtws))
    mean_cci = float(np.mean(ccis))
    mean_peaks = float(np.mean(smooth_peaks))

    checks = {
        "fitts_law_adherence": fitts.adheres,
        "trajectory_dtw_within_limit": mean_dtw <= thresholds.max_normalized_dtw,
        "co_contraction_within_limit": mean_cci <= thresholds.max_co_contraction,
        "submovements_within_limit": mean_peaks
        <= float(thresholds.max_submovement_peaks),
    }
    return HumanLikenessReport(
        passed=all(checks.values()),
        fitts=fitts,
        mean_normalized_dtw=mean_dtw,
        mean_co_contraction=mean_cci,
        mean_submovement_peaks=mean_peaks,
        checks=checks,
    )
