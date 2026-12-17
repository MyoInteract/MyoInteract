"""Regression tests for myo_sim 1.0.0rc2 compatibility in myoInteract."""

from __future__ import annotations

from myoInteract.myointeract_configs import PointingTarget

import mujoco
import numpy as np
import pytest

from myoInteract.body_models import _load_myoarm_r_based_spec
from myoInteract.myointeract_utils import (
    TORSO_CONTACT_SENSOR_NAMES,
    add_sphere_to_spec,
    add_torso_contact_sensor_to_spec,
)


@pytest.mark.parametrize("variant", ["full", "nohand", "reach", "pointing"])
def test_myoarm_variants_compile_align_and_rollout_without_nans(variant: str) -> None:
    spec = _load_myoarm_r_based_spec(variant)
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)

    # Shoulder marker aligns to the canonical myoInteract shoulder origin.
    sm_pos = data.site_xpos[model.site("R.Shoulder_marker").id]
    np.testing.assert_allclose(sm_pos, [-0.0068, -0.1747, 1.0257], atol=1e-3)

    # Fixed eye marker remains non-colliding on MuJoCo 4.
    eye_id = model.geom("fixed-eye").id
    assert int(model.geom_contype[eye_id]) == 0
    assert int(model.geom_conaffinity[eye_id]) == 0

    # Non-zero muscles in every variant.
    assert model.nu > 0
    if variant == "nohand":
        assert model.nu in (26, 43)

    # CPU smoke rollout: 100 steps zero ctrl + 100 steps random ctrl, 0 NaNs.
    rng = np.random.default_rng(42)
    for step in range(200):
        if step >= 100:
            data.ctrl[:] = rng.uniform(0.0, 0.5, size=model.nu)
        mujoco.mj_step(model, data)
    assert np.all(np.isfinite(data.qpos))
    assert np.all(np.isfinite(data.qvel))
    assert np.all(np.isfinite(data.act))


def test_torso_contact_sensors_and_non_colliding_target_on_myoarm_rc2() -> None:
    spec = _load_myoarm_r_based_spec("nohand")
    add_torso_contact_sensor_to_spec(spec)
    add_sphere_to_spec(
        spec,
        PointingTarget(
            position=[[0.35, -0.1, -0.1], [0.35, -0.1, -0.1]],
            size=[0.05, 0.05],
        ),
        target_id=0,
        target_coordinates_origin=[-0.0068, -0.1747, 1.0257],
        seed=0,
    )
    model = spec.compile()
    sensor_names = {model.sensor(i).name for i in range(model.nsensor)}
    assert set(TORSO_CONTACT_SENSOR_NAMES) <= sensor_names

    target_gid = model.geom("geom_target_0").id
    assert int(model.geom_contype[target_gid]) == 0
    assert int(model.geom_conaffinity[target_gid]) == 0

    data = mujoco.MjData(model)
    mujoco.mj_step(model, data, nstep=100)
    assert np.all(np.isfinite(data.qpos))
    assert np.all(np.isfinite(data.sensordata))
