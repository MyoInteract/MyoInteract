"""Anatomical muscle action masking and temporal motor chunking wrappers."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

ChunkMode = Literal["hold", "linear", "min_jerk"]


def _is_torch_tensor(x: Any) -> bool:
    return hasattr(x, "detach") and hasattr(x, "device") and hasattr(x, "dtype")


def actuator_names(model: mujoco.MjModel) -> tuple[str, ...]:
    """Return ordered actuator names ``(nu,)`` from a compiled ``MjModel``."""
    names: list[str] = []
    for idx in range(model.nu):
        raw = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, idx)
        names.append(raw if raw is not None else f"actuator_{idx}")
    return tuple(names)


def mask_from_patterns(
    names: Sequence[str],
    *,
    active_patterns: Sequence[str] | None = None,
    masked_patterns: Sequence[str] | None = None,
) -> np.ndarray:
    """Build a boolean active-actuator mask from regex patterns over actuator names.

    Args:
        names: Ordered sequence of actuator names.
        active_patterns: Optional allow-list regexes (defaults to all actuators active).
        masked_patterns: Optional deny-list regexes overriding ``active_patterns``.

    Returns:
        Boolean array of shape ``(len(names),)`` where ``True`` marks active control.
    """
    n = len(names)
    if n == 0:
        raise ValueError("names must contain at least one actuator")
    if active_patterns is None:
        mask = np.ones(n, dtype=bool)
    else:
        compiled_allow = [re.compile(p) for p in active_patterns]
        mask = np.array(
            [
                any(rx.search(name) is not None for rx in compiled_allow)
                for name in names
            ],
            dtype=bool,
        )
    if masked_patterns:
        compiled_deny = [re.compile(p) for p in masked_patterns]
        deny = np.array(
            [
                any(rx.search(name) is not None for rx in compiled_deny)
                for name in names
            ],
            dtype=bool,
        )
        mask = mask & (~deny)
    return mask


@dataclass(frozen=True)
class ActionMaskConfig:
    """Configuration for anatomical or curriculum-stage actuator masking.

    Args:
        expose_active_only: Expose a reduced ``(n_active,)`` policy action space
            instead of the full ``(nu,)`` space.
        default_fill: Baseline excitation written to masked actuators.
        unmask_blend: Continuous blend factor in ``[0, 1]`` for masked actuators
            when ``expose_active_only=False`` (``0.0`` clamps to ``default_fill``,
            ``1.0`` passes policy actions through unchanged).
    """

    expose_active_only: bool = False
    default_fill: float = 0.0
    unmask_blend: float = 0.0

    def __post_init__(self) -> None:
        if isinstance(self.default_fill, bool) or not math.isfinite(
            float(self.default_fill)
        ):
            raise ValueError("default_fill must be finite")
        blend = float(self.unmask_blend)
        if not math.isfinite(blend) or not 0.0 <= blend <= 1.0:
            raise ValueError("unmask_blend must lie in [0, 1]")
        if self.expose_active_only and blend > 0.0:
            raise ValueError("unmask_blend > 0 requires expose_active_only=False")


class MuscleActionMasker:
    """Backend-agnostic (NumPy and PyTorch) actuator masker and stage blender."""

    def __init__(
        self,
        active_mask: Sequence[bool] | np.ndarray,
        config: ActionMaskConfig = ActionMaskConfig(),
        *,
        fill_values: Sequence[float] | np.ndarray | None = None,
    ) -> None:
        mask = np.asarray(active_mask, dtype=bool)
        if mask.ndim != 1 or mask.size == 0:
            raise ValueError("active_mask must be a non-empty 1D boolean array")
        if config.expose_active_only and not np.any(mask):
            raise ValueError(
                "expose_active_only=True requires at least one active actuator"
            )
        self.active_mask = mask.copy()
        self.active_indices = np.flatnonzero(self.active_mask)
        self.config = config
        self.unmask_blend = float(config.unmask_blend)

        if fill_values is None:
            self.fill_values = np.full(
                mask.size, float(config.default_fill), dtype=np.float32
            )
        else:
            fv = np.asarray(fill_values, dtype=np.float32)
            if fv.shape != mask.shape or not np.isfinite(fv).all():
                raise ValueError(
                    "fill_values must be finite and match active_mask shape"
                )
            self.fill_values = fv.copy()

    @property
    def total_dim(self) -> int:
        return int(self.active_mask.size)

    @property
    def policy_dim(self) -> int:
        if self.config.expose_active_only:
            return int(self.active_indices.size)
        return int(self.active_mask.size)

    def set_unmask_blend(self, blend: float) -> None:
        """Update progressive stage unmasking weight in ``[0, 1]``."""
        val = float(blend)
        if not math.isfinite(val) or not 0.0 <= val <= 1.0:
            raise ValueError("blend must lie in [0, 1]")
        if self.config.expose_active_only and val > 0.0:
            raise ValueError("set_unmask_blend > 0 requires expose_active_only=False")
        self.unmask_blend = val

    def apply(self, policy_action: Any) -> Any:
        """Map policy actions ``(..., policy_dim)`` to full actuator controls ``(..., nu)``."""
        if _is_torch_tensor(policy_action):
            import torch  # noqa: PLC0415

            act = policy_action
            if act.shape[-1] != self.policy_dim:
                raise ValueError(
                    f"Expected trailing action dim {self.policy_dim}, got {act.shape[-1]}"
                )
            fill = torch.as_tensor(self.fill_values, dtype=act.dtype, device=act.device)
            lead = act.shape[:-1]
            if self.config.expose_active_only:
                out = fill.expand(*lead, self.total_dim).clone()
                idx = torch.as_tensor(
                    self.active_indices, dtype=torch.long, device=act.device
                )
                out.index_copy_(act.ndim - 1, idx, act)
                return out
            mask_t = torch.as_tensor(
                self.active_mask, dtype=torch.bool, device=act.device
            )
            blended_inactive = (
                1.0 - self.unmask_blend
            ) * fill + self.unmask_blend * act
            return torch.where(mask_t, act, blended_inactive)

        arr = np.asarray(policy_action, dtype=np.float32)
        if arr.shape[-1:] != (self.policy_dim,):
            raise ValueError(
                f"Expected trailing action dim {self.policy_dim}, got {arr.shape}"
            )
        lead = arr.shape[:-1]
        if self.config.expose_active_only:
            out_np = np.broadcast_to(self.fill_values, (*lead, self.total_dim)).copy()
            out_np[..., self.active_indices] = arr
            return out_np
        inactive = (
            1.0 - self.unmask_blend
        ) * self.fill_values + self.unmask_blend * arr
        return np.where(self.active_mask, arr, inactive).astype(np.float32)


class ActionMaskEnvWrapper(gym.ActionWrapper):
    """Gymnasium action wrapper applying :class:`MuscleActionMasker`."""

    def __init__(self, env: gym.Env, masker: MuscleActionMasker) -> None:
        super().__init__(env)
        if (
            not isinstance(env.action_space, spaces.Box)
            or len(env.action_space.shape) != 1
        ):
            raise TypeError("ActionMaskEnvWrapper requires a 1D Box action_space")
        if env.action_space.shape[0] != masker.total_dim:
            raise ValueError("masker.total_dim must match env.action_space dimension")
        self.masker = masker
        if masker.config.expose_active_only:
            idx = masker.active_indices
            self.action_space = spaces.Box(
                low=env.action_space.low[idx].astype(np.float32),
                high=env.action_space.high[idx].astype(np.float32),
                dtype=np.float32,
            )
        else:
            self.action_space = env.action_space

    def action(self, action: np.ndarray) -> np.ndarray:
        return np.asarray(self.masker.apply(action), dtype=self.env.action_space.dtype)


@dataclass(frozen=True)
class MotorChunkingConfig:
    """Configuration for multi-step macro-action chunking and trajectory blending.

    Args:
        chunk_horizon: Number of control steps predicted per policy query ``H >= 1``.
        execution_horizon: Number of steps executed before replanning (defaults to ``H``).
        waypoints: Number of action waypoints emitted by the policy per chunk
            (``1`` for target-endpoint macro-actions, or ``chunk_horizon`` for dense chunks).
        mode: Interpolation kernel (``"hold"``, ``"linear"``, or ``"min_jerk"``).
        discount: Per-step reward discount accumulated within each macro-step.
    """

    chunk_horizon: int = 4
    execution_horizon: int | None = None
    waypoints: int = 1
    mode: ChunkMode = "min_jerk"
    discount: float = 1.0

    def __post_init__(self) -> None:
        if isinstance(self.chunk_horizon, bool) or self.chunk_horizon < 1:
            raise ValueError("chunk_horizon must be an integer >= 1")
        exec_h = (
            self.chunk_horizon
            if self.execution_horizon is None
            else self.execution_horizon
        )
        if isinstance(exec_h, bool) or not 1 <= exec_h <= self.chunk_horizon:
            raise ValueError("execution_horizon must lie in [1, chunk_horizon]")
        object.__setattr__(self, "execution_horizon", exec_h)
        if isinstance(self.waypoints, bool) or self.waypoints not in {
            1,
            self.chunk_horizon,
        }:
            raise ValueError("waypoints must be 1 or equal to chunk_horizon")
        if self.mode not in {"hold", "linear", "min_jerk"}:
            raise ValueError(f"Unknown chunk interpolation mode {self.mode!r}")
        disc = float(self.discount)
        if not math.isfinite(disc) or not 0.0 < disc <= 1.0:
            raise ValueError("discount must lie in (0, 1]")


def interpolate_action_chunk(
    macro_action: np.ndarray,
    *,
    action_dim: int,
    config: MotorChunkingConfig,
    prev_action: np.ndarray | None = None,
) -> np.ndarray:
    """Expand a policy macro-action into ``(chunk_horizon, action_dim)`` step controls."""
    h = config.chunk_horizon
    w = config.waypoints
    raw = np.asarray(macro_action, dtype=np.float32)
    if raw.shape == (w, action_dim):
        wp = raw
    elif raw.shape == (w * action_dim,):
        wp = raw.reshape(w, action_dim)
    else:
        raise ValueError(
            f"Expected macro_action shape ({w}, {action_dim}) or ({w * action_dim},), "
            f"got {raw.shape}"
        )

    if w == h and config.mode == "hold":
        return wp.copy()

    start = wp[0] if prev_action is None else np.asarray(prev_action, dtype=np.float32)
    if start.shape != (action_dim,):
        raise ValueError("prev_action must have shape (action_dim,)")

    if w == 1:
        target = wp[0]
        if config.mode == "hold":
            return np.broadcast_to(target, (h, action_dim)).copy()
        taus = np.arange(1, h + 1, dtype=np.float32) / float(h)
        if config.mode == "min_jerk":
            weights = taus**3 * (10.0 - 15.0 * taus + 6.0 * taus**2)
        else:
            weights = taus
        return start[None, :] + weights[:, None] * (target - start)[None, :]

    # Dense waypoints (w == h) with smooth step-to-step blending from prev_action
    if config.mode == "min_jerk":
        taus = np.arange(1, h + 1, dtype=np.float32) / float(h)
        s = (taus**3 * (10.0 - 15.0 * taus + 6.0 * taus**2))[:, None]
        # Blend initial transient smoothly into the dense waypoint trajectory
        return (1.0 - s) * start[None, :] + s * wp
    return wp.copy()


class MotorChunkingEnvWrapper(gym.Wrapper):
    """Execute ``execution_horizon`` interpolated sub-actions per policy step."""

    def __init__(
        self,
        env: gym.Env,
        config: MotorChunkingConfig = MotorChunkingConfig(),
        *,
        interrupt_on: Callable[[Mapping[str, Any]], bool] | None = None,
    ) -> None:
        super().__init__(env)
        if (
            not isinstance(env.action_space, spaces.Box)
            or len(env.action_space.shape) != 1
        ):
            raise TypeError("MotorChunkingEnvWrapper requires a 1D Box action_space")
        self.config = config
        self.interrupt_on = interrupt_on
        self._act_dim = int(env.action_space.shape[0])
        self._low = env.action_space.low.astype(np.float32)
        self._high = env.action_space.high.astype(np.float32)
        self._prev_action: np.ndarray | None = None

        tiled_low = np.tile(self._low, config.waypoints)
        tiled_high = np.tile(self._high, config.waypoints)
        self.action_space = spaces.Box(
            low=tiled_low,
            high=tiled_high,
            dtype=np.float32,
        )

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Any, dict[str, Any]]:
        self._prev_action = None
        return self.env.reset(seed=seed, options=options)

    def step(self, action: np.ndarray) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        chunk = interpolate_action_chunk(
            action,
            action_dim=self._act_dim,
            config=self.config,
            prev_action=self._prev_action,
        )
        exec_h = int(self.config.execution_horizon or self.config.chunk_horizon)
        total_reward = 0.0
        discount = 1.0
        executed = 0
        interrupted = False
        obs: Any = None
        terminated = False
        truncated = False
        info: dict[str, Any] = {}

        for sub_idx in range(exec_h):
            sub_act = np.clip(chunk[sub_idx], self._low, self._high).astype(
                self.env.action_space.dtype
            )
            obs, rwd, terminated, truncated, info = self.env.step(sub_act)
            self._prev_action = sub_act.astype(np.float32, copy=True)
            total_reward += discount * float(rwd)
            discount *= float(self.config.discount)
            executed += 1
            if terminated or truncated:
                break
            if self.interrupt_on is not None and self.interrupt_on(info):
                interrupted = True
                break

        out_info = dict(info)
        out_info["chunk_steps_executed"] = executed
        out_info["chunk_interrupted"] = interrupted
        return obs, total_reward, terminated, truncated, out_info
