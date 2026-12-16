"""Pareto front analysis and ergonomic layout inspection for MyoInteract Studio.

Provides backend-agnostic multi-objective dominance filtering, 2D normalized
hypervolume calculation, utopia-distance knee selection, human-factors posture
and muscular-effort risk classification, and target-layout conversion for
Studio's interactive Pareto design cockpit.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

OBJECTIVE_SPECS: dict[str, dict[str, str]] = {
    "throughput_bps": {
        "label": "Throughput",
        "direction": "max",
        "unit": "bits/s",
    },
    "success_rate": {
        "label": "Success rate",
        "direction": "max",
        "unit": "ratio",
    },
    "completion_time_s": {
        "label": "Completion time",
        "direction": "min",
        "unit": "s",
    },
    "muscular_effort": {
        "label": "Muscular effort",
        "direction": "min",
        "unit": "act",
    },
    "fatigue_mf": {
        "label": "Final muscle fatigue (MF)",
        "direction": "min",
        "unit": "MF",
    },
    "neck_flexion_deg": {
        "label": "Neck flexion",
        "direction": "min",
        "unit": "deg",
    },
    "reach_violation_rate": {
        "label": "Reach-envelope violation",
        "direction": "min",
        "unit": "ratio",
    },
}

SAMPLE_PARETO_STUDY: dict[str, Any] = {
    "name": "Reachable Panel Layout Study",
    "objectives": [
        "throughput_bps",
        "muscular_effort",
        "neck_flexion_deg",
        "reach_violation_rate",
        "completion_time_s",
    ],
    "candidates": [
        {
            "id": "near-low-tilt",
            "name": "Near Comfort Console",
            "context": "static",
            "parameters": {
                "distance_m": 0.34,
                "lateral_m": 0.02,
                "elevation_m": -0.20,
                "tilt_deg": 65.0,
                "target_size_m": 0.032,
                "target_type": "Button",
            },
            "objectives": {
                "throughput_bps": 4.85,
                "success_rate": 0.98,
                "completion_time_s": 0.72,
                "muscular_effort": 0.11,
                "fatigue_mf": 0.04,
                "neck_flexion_deg": 14.5,
                "reach_violation_rate": 0.0,
            },
        },
        {
            "id": "mid-eye-level",
            "name": "Eye-Line Floating Panel",
            "context": "static",
            "parameters": {
                "distance_m": 0.42,
                "lateral_m": 0.0,
                "elevation_m": -0.06,
                "tilt_deg": 85.0,
                "target_size_m": 0.028,
                "target_type": "Sphere",
            },
            "objectives": {
                "throughput_bps": 5.30,
                "success_rate": 0.99,
                "completion_time_s": 0.66,
                "muscular_effort": 0.17,
                "fatigue_mf": 0.08,
                "neck_flexion_deg": 7.0,
                "reach_violation_rate": 0.0,
            },
        },
        {
            "id": "far-wide-grid",
            "name": "Extended Arm-Reach Grid",
            "context": "static",
            "parameters": {
                "distance_m": 0.56,
                "lateral_m": 0.14,
                "elevation_m": -0.08,
                "tilt_deg": 90.0,
                "target_size_m": 0.022,
                "target_type": "Button",
            },
            "objectives": {
                "throughput_bps": 3.90,
                "success_rate": 0.89,
                "completion_time_s": 0.96,
                "muscular_effort": 0.34,
                "fatigue_mf": 0.19,
                "neck_flexion_deg": 11.0,
                "reach_violation_rate": 0.18,
            },
        },
        {
            "id": "lap-steep-slate",
            "name": "Low Lap Slate",
            "context": "static",
            "parameters": {
                "distance_m": 0.30,
                "lateral_m": -0.02,
                "elevation_m": -0.34,
                "tilt_deg": 35.0,
                "target_size_m": 0.036,
                "target_type": "Button",
            },
            "objectives": {
                "throughput_bps": 4.40,
                "success_rate": 0.96,
                "completion_time_s": 0.78,
                "muscular_effort": 0.09,
                "fatigue_mf": 0.03,
                "neck_flexion_deg": 32.5,
                "reach_violation_rate": 0.0,
            },
        },
        {
            "id": "transit-anchored-near",
            "name": "Anchored Mid-Height Console",
            "context": "smooth_transit",
            "parameters": {
                "distance_m": 0.36,
                "lateral_m": 0.04,
                "elevation_m": -0.18,
                "tilt_deg": 70.0,
                "target_size_m": 0.036,
                "target_type": "Button",
            },
            "objectives": {
                "throughput_bps": 4.55,
                "success_rate": 0.96,
                "completion_time_s": 0.77,
                "muscular_effort": 0.13,
                "fatigue_mf": 0.06,
                "neck_flexion_deg": 15.0,
                "reach_violation_rate": 0.0,
            },
        },
        {
            "id": "transit-high-panel",
            "name": "Elevated Forward Display",
            "context": "smooth_transit",
            "parameters": {
                "distance_m": 0.44,
                "lateral_m": 0.0,
                "elevation_m": -0.07,
                "tilt_deg": 84.0,
                "target_size_m": 0.030,
                "target_type": "Sphere",
            },
            "objectives": {
                "throughput_bps": 4.92,
                "success_rate": 0.95,
                "completion_time_s": 0.71,
                "muscular_effort": 0.21,
                "fatigue_mf": 0.11,
                "neck_flexion_deg": 8.5,
                "reach_violation_rate": 0.02,
            },
        },
        {
            "id": "turbulent-stabilized-close",
            "name": "Close Stabilized Key Cluster",
            "context": "turbulent_ride",
            "parameters": {
                "distance_m": 0.33,
                "lateral_m": 0.03,
                "elevation_m": -0.21,
                "tilt_deg": 68.0,
                "target_size_m": 0.044,
                "target_type": "Button",
            },
            "objectives": {
                "throughput_bps": 4.05,
                "success_rate": 0.94,
                "completion_time_s": 0.84,
                "muscular_effort": 0.15,
                "fatigue_mf": 0.07,
                "neck_flexion_deg": 16.0,
                "reach_violation_rate": 0.0,
            },
        },
        {
            "id": "turbulent-far-small",
            "name": "Distant Compact Targets",
            "context": "turbulent_ride",
            "parameters": {
                "distance_m": 0.52,
                "lateral_m": 0.10,
                "elevation_m": -0.10,
                "tilt_deg": 88.0,
                "target_size_m": 0.020,
                "target_type": "Sphere",
            },
            "objectives": {
                "throughput_bps": 2.45,
                "success_rate": 0.71,
                "completion_time_s": 1.32,
                "muscular_effort": 0.38,
                "fatigue_mf": 0.24,
                "neck_flexion_deg": 12.0,
                "reach_violation_rate": 0.22,
            },
        },
    ],
}


class ParetoError(ValueError):
    """Invalid Pareto study payload or objective specification."""


def _num(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ParetoError(f"{label} must be a finite number")
    out = float(value)
    if not math.isfinite(out):
        raise ParetoError(f"{label} must be a finite number")
    return out


def _minimize_value(metric: str, raw: float) -> float:
    direction = OBJECTIVE_SPECS.get(metric, {}).get("direction", "min")
    return -raw if direction == "max" else raw


def ergonomic_assessment(objectives: Mapping[str, Any]) -> dict[str, str]:
    """Classify cervical posture, muscular effort, and reach envelope risk."""
    neck = float(objectives.get("neck_flexion_deg", 0.0))
    effort = float(objectives.get("muscular_effort", 0.0))
    reach = float(objectives.get("reach_violation_rate", 0.0))

    if neck <= 20.0:
        neck_band = "comfortable"
    elif neck <= 30.0:
        neck_band = "caution"
    else:
        neck_band = "high_strain"

    if effort <= 0.15:
        effort_band = "low"
    elif effort <= 0.30:
        effort_band = "moderate"
    else:
        effort_band = "high"

    if reach <= 0.0:
        reach_band = "compliant"
    elif reach <= 0.05:
        reach_band = "marginal"
    else:
        reach_band = "violation"

    overall = "recommended"
    if neck_band == "high_strain" or effort_band == "high" or reach_band == "violation":
        overall = "high_risk"
    elif (
        neck_band == "caution" or effort_band == "moderate" or reach_band == "marginal"
    ):
        overall = "acceptable"

    return {
        "neck_band": neck_band,
        "effort_band": effort_band,
        "reach_band": reach_band,
        "overall": overall,
    }


def extract_pareto_ids(
    candidates: Sequence[Mapping[str, Any]],
    objective_names: Sequence[str],
) -> list[str]:
    """Return IDs of candidates that are non-dominated across ``objective_names``."""
    if not objective_names:
        raise ParetoError("At least one objective is required")
    vectors: list[tuple[str, list[float]]] = []
    for idx, cand in enumerate(candidates):
        cid = str(cand.get("id", f"cand_{idx}"))
        objs = cand.get("objectives")
        if not isinstance(objs, Mapping):
            raise ParetoError(f"Candidate {cid!r} missing objectives mapping")
        vec = [
            _minimize_value(m, _num(objs[m], f"{cid}.objectives.{m}"))
            for m in objective_names
            if m in objs
        ]
        if len(vec) != len(objective_names):
            missing = [m for m in objective_names if m not in objs]
            raise ParetoError(f"Candidate {cid!r} missing objectives {missing}")
        vectors.append((cid, vec))

    front: list[str] = []
    for i, (cid_i, v_i) in enumerate(vectors):
        dominated = False
        for j, (_, v_j) in enumerate(vectors):
            if i == j:
                continue
            if all(b <= a + 1e-12 for a, b in zip(v_i, v_j)) and any(
                b < a - 1e-12 for a, b in zip(v_i, v_j)
            ):
                dominated = True
                break
        if not dominated:
            front.append(cid_i)
    return front


def hypervolume_2d(
    candidates: Sequence[Mapping[str, Any]],
    x_objective: str,
    y_objective: str,
) -> float:
    """Compute exact normalized 2D hypervolume in ``[0, 1]^2``."""
    if not candidates:
        return 0.0
    pts = [
        (
            _minimize_value(x_objective, float(c["objectives"][x_objective])),
            _minimize_value(y_objective, float(c["objectives"][y_objective])),
        )
        for c in candidates
    ]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x_lo, x_hi = min(xs), max(xs)
    y_lo, y_hi = min(ys), max(ys)
    x_span = x_hi - x_lo if x_hi - x_lo > 1e-12 else 1.0
    y_span = y_hi - y_lo if y_hi - y_lo > 1e-12 else 1.0

    norm_pts = sorted(
        (((x - x_lo) / x_span, (y - y_lo) / y_span) for x, y in pts),
        key=lambda p: (p[0], p[1]),
    )
    ref_x, ref_y = 1.05, 1.05
    hv = 0.0
    best_y = ref_y
    for nx, ny in norm_pts:
        if ny < best_y:
            hv += max(0.0, ref_x - nx) * (best_y - ny)
            best_y = ny
    return round(hv / (1.05 * 1.05), 6)


def analyze_pareto_study(
    study: Mapping[str, Any],
    *,
    x_objective: str | None = None,
    y_objective: str | None = None,
    context: str | None = None,
) -> dict[str, Any]:
    """Analyze a multi-objective ergonomic study and return frontier metadata."""
    if not isinstance(study, Mapping):
        raise ParetoError("study must be a JSON object")
    raw_candidates = study.get("candidates")
    if not isinstance(raw_candidates, Sequence) or not raw_candidates:
        raise ParetoError("study.candidates must be a non-empty list")

    validated: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    contexts_order: list[str] = []
    for idx, item in enumerate(raw_candidates):
        if not isinstance(item, Mapping):
            raise ParetoError(f"candidates[{idx}] must be an object")
        cid = str(item.get("id") or f"design_{idx + 1}").strip()
        if not cid or cid in seen_ids:
            raise ParetoError(f"Duplicate or empty candidate id {cid!r}")
        seen_ids.add(cid)
        ctx = str(item.get("context") or "default").strip() or "default"
        if ctx not in contexts_order:
            contexts_order.append(ctx)
        objs_raw = item.get("objectives")
        if not isinstance(objs_raw, Mapping) or not objs_raw:
            raise ParetoError(f"Candidate {cid!r} must include non-empty objectives")
        objs = {str(k): _num(v, f"{cid}.objectives.{k}") for k, v in objs_raw.items()}
        params_raw = item.get("parameters")
        params = (
            {str(k): v for k, v in params_raw.items()}
            if isinstance(params_raw, Mapping)
            else {}
        )
        validated.append(
            {
                "id": cid,
                "name": str(item.get("name") or cid),
                "context": ctx,
                "parameters": params,
                "objectives": objs,
                "ergonomics": ergonomic_assessment(objs),
            }
        )

    declared_objs = study.get("objectives")
    if isinstance(declared_objs, Sequence) and not isinstance(declared_objs, str):
        obj_names = [str(o) for o in declared_objs if str(o)]
    else:
        obj_names = list(validated[0]["objectives"].keys())
    if len(obj_names) < 2:
        raise ParetoError("At least two objectives are required for Pareto analysis")
    for cand in validated:
        for m in obj_names:
            if m not in cand["objectives"]:
                raise ParetoError(f"Candidate {cand['id']!r} missing objective {m!r}")

    filtered = (
        [c for c in validated if c["context"] == context]
        if context and context != "all"
        else validated
    )
    if not filtered:
        raise ParetoError(f"No candidates match context {context!r}")

    x_obj = x_objective or (
        "muscular_effort" if "muscular_effort" in obj_names else obj_names[0]
    )
    y_obj = y_objective or (
        "throughput_bps"
        if "throughput_bps" in obj_names and x_obj != "throughput_bps"
        else next(m for m in obj_names if m != x_obj)
    )
    if x_obj not in obj_names or y_obj not in obj_names:
        raise ParetoError(f"Requested plot axes ({x_obj!r}, {y_obj!r}) not in study")

    pareto_nd = set(extract_pareto_ids(filtered, obj_names))
    pareto_2d = set(extract_pareto_ids(filtered, [x_obj, y_obj]))

    # Utopia-distance knee point among N-D Pareto-optimal designs
    mins = {
        m: min(_minimize_value(m, c["objectives"][m]) for c in filtered)
        for m in obj_names
    }
    spans = {
        m: max(
            1e-12,
            max(_minimize_value(m, c["objectives"][m]) for c in filtered) - mins[m],
        )
        for m in obj_names
    }
    knee_id = filtered[0]["id"]
    best_dist = float("inf")
    for cand in filtered:
        is_nd = cand["id"] in pareto_nd
        cand["pareto_nd"] = is_nd
        cand["pareto_2d"] = cand["id"] in pareto_2d
        dist = math.sqrt(
            sum(
                ((_minimize_value(m, cand["objectives"][m]) - mins[m]) / spans[m]) ** 2
                for m in obj_names
            )
        )
        cand["utopia_distance"] = round(dist, 6)
        if is_nd and dist < best_dist:
            best_dist = dist
            knee_id = cand["id"]

    front_2d_sorted = [
        c["id"]
        for c in sorted(
            (c for c in filtered if c["pareto_2d"]),
            key=lambda c: (c["objectives"][x_obj], c["objectives"][y_obj]),
        )
    ]

    return {
        "name": str(study.get("name") or "Pareto Study"),
        "objectives": obj_names,
        "objective_specs": {
            m: OBJECTIVE_SPECS.get(m, {"label": m, "direction": "min", "unit": ""})
            for m in obj_names
        },
        "contexts": contexts_order,
        "active_context": context or "all",
        "x_objective": x_obj,
        "y_objective": y_obj,
        "pareto_nd_ids": [c["id"] for c in filtered if c["pareto_nd"]],
        "front_2d_ids": front_2d_sorted,
        "knee_id": knee_id,
        "hypervolume_2d": hypervolume_2d(filtered, x_obj, y_obj),
        "candidates": filtered,
    }


def candidate_to_studio_targets(candidate: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Convert a Pareto candidate's layout parameters into Studio target descriptors."""
    params = candidate.get("parameters")
    if not isinstance(params, Mapping):
        raise ParetoError("Candidate missing parameters mapping")
    dist = max(0.12, min(0.65, float(params.get("distance_m", 0.35))))
    lat = max(-0.35, min(0.35, float(params.get("lateral_m", 0.0))))
    elev = max(-0.45, min(0.35, float(params.get("elevation_m", -0.20))))
    tilt = max(0.0, min(180.0, float(params.get("tilt_deg", 75.0))))
    size = max(0.008, min(0.12, float(params.get("target_size_m", 0.03))))
    ttype = (
        "Button" if str(params.get("target_type", "Button")) == "Button" else "Sphere"
    )
    half = round(0.5 * size, 4)
    return [
        {
            "type": ttype,
            "x": [round(dist - 0.015, 4), round(dist + 0.015, 4)],
            "y": [round(lat - 0.02, 4), round(lat + 0.02, 4)],
            "z": [round(elev, 4), round(elev, 4)],
            "size": [max(0.008, round(half, 4)), round(size, 4)],
            "bw": [round(size, 4), round(size, 4)],
            "bh": [round(size, 4), round(size, 4)],
            "dwell": 0.25,
            "force": 1.0,
            "angle": round(tilt, 2),
            "color": "#d9432a",
        }
    ]
