"""Tests for action masking, temporal motor chunking, and behavioral validation."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
import pytest
from gymnasium import spaces

from myoInteract.behavioral_validation import (
    FittsTrial,
    HumanLikenessThresholds,
    co_contraction_index,
    evaluate_eye_head_hand_coordination,
    evaluate_kinematic_smoothness,
    evaluate_policy_human_likeness,
    fit_ffitts_law,
    fit_fitts_law,
    trajectory_dtw_distance,
)
from myoInteract.motor_control import (
    ActionMaskConfig,
    ActionMaskEnvWrapper,
    MotorChunkingConfig,
    MotorChunkingEnvWrapper,
    MuscleActionMasker,
    interpolate_action_chunk,
    mask_from_patterns,
)


class _ToyMuscleEnv(gym.Env):
    def __init__(self, n_act: int = 6) -> None:
        super().__init__()
        self.action_space = spaces.Box(0.0, 1.0, shape=(n_act,), dtype=np.float32)
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(n_act,), dtype=np.float32)
        self.applied_actions: list[np.ndarray] = []
        self.step_count = 0

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self.applied_actions.clear()
        self.step_count = 0
        return np.zeros(self.action_space.shape, dtype=np.float32), {}

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = np.asarray(action, dtype=np.float32).copy()
        self.applied_actions.append(act)
        self.step_count += 1
        phase_changed = self.step_count == 2
        return act, float(np.sum(act)), False, False, {"phase_changed": phase_changed}


def test_action_masking_numpy_torch_and_env_wrapper() -> None:
    names = ("DELT1", "BIClong", "TRIlong", "FDS2", "FDP2", "EPL")
    mask = mask_from_patterns(
        names,
        active_patterns=[r"^(DELT|BIC|TRI|FD|EP)"],
        masked_patterns=[r"^(FDS|FDP|EPL)"],
    )
    assert mask.tolist() == [True, True, True, False, False, False]

    # Reduced policy space (expose_active_only=True)
    reduced_masker = MuscleActionMasker(
        mask, ActionMaskConfig(expose_active_only=True, default_fill=0.05)
    )
    assert reduced_masker.policy_dim == 3
    full = reduced_masker.apply(np.array([0.8, 0.4, 0.2], dtype=np.float32))
    np.testing.assert_allclose(full, [0.8, 0.4, 0.2, 0.05, 0.05, 0.05], atol=1e-6)

    # Progressive stage unmasking (expose_active_only=False)
    stage_masker = MuscleActionMasker(
        mask,
        ActionMaskConfig(expose_active_only=False, default_fill=0.1, unmask_blend=0.0),
    )
    act_in = np.full((2, 6), 0.9, dtype=np.float32)
    np.testing.assert_allclose(stage_masker.apply(act_in)[:, 3:], 0.1, atol=1e-6)
    stage_masker.set_unmask_blend(0.5)
    np.testing.assert_allclose(stage_masker.apply(act_in)[:, 3:], 0.5, atol=1e-6)

    # Optional PyTorch batch path when torch is installed
    try:
        import torch
    except ImportError:
        torch = None  # type: ignore[assignment]
    if torch is not None:
        t_in = torch.tensor([[0.7, 0.5, 0.3]], dtype=torch.float32)
        t_out = reduced_masker.apply(t_in)
        assert isinstance(t_out, torch.Tensor)
        np.testing.assert_allclose(
            t_out.numpy(), [[0.7, 0.5, 0.3, 0.05, 0.05, 0.05]], atol=1e-6
        )

    env = ActionMaskEnvWrapper(_ToyMuscleEnv(6), reduced_masker)
    assert env.action_space.shape == (3,)
    env.reset()
    obs, _, _, _, _ = env.step(np.array([0.6, 0.3, 0.1], dtype=np.float32))
    np.testing.assert_allclose(obs, [0.6, 0.3, 0.1, 0.05, 0.05, 0.05], atol=1e-6)


def test_motor_chunking_min_jerk_and_early_interrupt() -> None:
    cfg = MotorChunkingConfig(chunk_horizon=5, waypoints=1, mode="min_jerk")
    chunk = interpolate_action_chunk(
        np.array([1.0, 0.5], dtype=np.float32),
        action_dim=2,
        config=cfg,
        prev_action=np.array([0.0, 0.0], dtype=np.float32),
    )
    assert chunk.shape == (5, 2)
    # Monotonically increasing minimum-jerk transition reaching exact target at step H
    assert np.all(np.diff(chunk[:, 0]) > 0.0)
    np.testing.assert_allclose(chunk[-1], [1.0, 0.5], atol=1e-6)

    # Early replanning interrupt on phase transition at step 2 of 4
    base_env = _ToyMuscleEnv(4)
    wrapped = MotorChunkingEnvWrapper(
        base_env,
        MotorChunkingConfig(
            chunk_horizon=4, execution_horizon=4, waypoints=1, mode="linear"
        ),
        interrupt_on=lambda info: bool(info.get("phase_changed", False)),
    )
    wrapped.reset()
    _, _, _, _, info = wrapped.step(np.ones(4, dtype=np.float32))
    assert info["chunk_steps_executed"] == 2
    assert info["chunk_interrupted"] is True
    assert len(base_env.applied_actions) == 2


def test_fitts_ffitts_dtw_smoothness_cci_coordination_and_report() -> None:
    # Synthetic minimum-jerk reaching trajectories following Fitts' Law
    rng = np.random.default_rng(12)
    trials: list[FittsTrial] = []
    for amp, width in ((0.12, 0.04), (0.20, 0.03), (0.30, 0.02), (0.36, 0.015)):
        shannon_id = np.log2(amp / width + 1.0)
        for _ in range(5):
            mt = 0.15 + 0.12 * float(shannon_id) + float(rng.normal(0.0, 0.004))
            err = abs(float(rng.normal(0.0, 0.22 * width)))
            trials.append(
                FittsTrial(
                    amplitude_m=amp,
                    target_width_m=width,
                    movement_time_s=mt,
                    success=err <= 0.5 * width,
                    endpoint_error_m=err,
                )
            )

    fitts = fit_fitts_law(trials)
    assert fitts.adheres
    assert fitts.r_squared > 0.95
    assert fitts.throughput_bps == pytest.approx(1.0 / 0.12, rel=0.1)

    ffitts = fit_ffitts_law(trials, finger_sigma_a_m=0.001)
    assert ffitts.r_squared > 0.85
    assert ffitts.slope_s_per_bit > 0.0

    # Minimum-jerk 3D reach profile (single bell-shaped velocity peak at t = 0.5 * T)
    dt = 0.01
    tau = np.linspace(0.0, 1.0, 51)
    s = tau**3 * (10.0 - 15.0 * tau + 6.0 * tau**2)
    ref_xyz = s[:, None] * np.array([[0.25, 0.10, 0.05]])
    sim_xyz = ref_xyz + 0.003 * np.sin(2.0 * np.pi * tau)[:, None]

    smooth = evaluate_kinematic_smoothness(ref_xyz, dt)
    assert smooth.submovement_peaks == 1
    assert smooth.time_to_peak_speed_fraction == pytest.approx(0.5, abs=0.04)
    assert smooth.peak_to_mean_speed_ratio == pytest.approx(1.875, rel=0.05)

    dtw_good = trajectory_dtw_distance(sim_xyz, ref_xyz)
    dtw_bad = trajectory_dtw_distance(-ref_xyz, ref_xyz)
    assert dtw_good < 0.05
    assert dtw_bad > 0.8

    # Reciprocal activation vs pathological co-contraction
    low_cci_act = np.column_stack((s, 1.0 - s)) * 0.4
    high_cci_act = np.full((51, 2), 0.85)
    assert co_contraction_index(low_cci_act, pairs=[(0, 1)]) < 0.25
    assert co_contraction_index(high_cci_act, pairs=[(0, 1)]) > 1.5

    # Eye leads head (~40 ms), gaze leads hand (~80 ms)
    t_coord = np.arange(0.0, 0.5, 0.01)
    gaze = np.clip((t_coord - 0.05) / 0.10, 0.0, 1.0) * 0.6
    head = np.clip((t_coord - 0.09) / 0.18, 0.0, 1.0) * 0.36
    hand = np.clip((t_coord - 0.13) / 0.25, 0.0, 1.0) * 0.25
    coord = evaluate_eye_head_hand_coordination(gaze, head, hand, 0.01)
    assert coord.eye_to_head_latency_s == pytest.approx(0.04, abs=0.015)
    assert coord.gaze_to_hand_latency_s == pytest.approx(0.08, abs=0.015)
    assert coord.head_contribution_ratio == pytest.approx(0.60, abs=1e-6)

    report = evaluate_policy_human_likeness(
        trials,
        [sim_xyz],
        [ref_xyz],
        [low_cci_act],
        dt=dt,
        antagonist_pairs=[(0, 1)],
        thresholds=HumanLikenessThresholds(),
    )
    assert report.passed
    assert all(report.checks.values())
