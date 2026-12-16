"""Tests for Studio Pareto front analysis, API routes, and JS/Python parity."""

from __future__ import annotations

import json
import shutil
import socket
import subprocess
from pathlib import Path

import pytest

from myoInteract.studio.pareto import (
    SAMPLE_PARETO_STUDY,
    ParetoError,
    analyze_pareto_study,
    candidate_to_studio_targets,
    ergonomic_assessment,
    extract_pareto_ids,
    hypervolume_2d,
)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_pareto_dominance_hypervolume_and_ergonomic_bands() -> None:
    analysis = analyze_pareto_study(
        SAMPLE_PARETO_STUDY,
        x_objective="muscular_effort",
        y_objective="throughput_bps",
        context="static",
    )
    assert analysis["active_context"] == "static"
    assert len(analysis["candidates"]) == 4
    assert "far-wide-grid" not in analysis["pareto_nd_ids"]
    assert "near-low-tilt" in analysis["pareto_nd_ids"]
    assert "mid-eye-level" in analysis["pareto_nd_ids"]
    assert analysis["knee_id"] in {"near-low-tilt", "mid-eye-level"}
    assert 0.3 < analysis["hypervolume_2d"] <= 1.0

    low_strain = ergonomic_assessment(
        {
            "neck_flexion_deg": 14.0,
            "muscular_effort": 0.11,
            "reach_violation_rate": 0.0,
        }
    )
    assert low_strain["overall"] == "recommended"

    high_strain = ergonomic_assessment(
        {
            "neck_flexion_deg": 33.0,
            "muscular_effort": 0.12,
            "reach_violation_rate": 0.0,
        }
    )
    assert high_strain["neck_band"] == "high_strain"
    assert high_strain["overall"] == "high_risk"

    targets = candidate_to_studio_targets(SAMPLE_PARETO_STUDY["candidates"][0])
    assert len(targets) == 1
    assert targets[0]["type"] == "Button"
    assert targets[0]["x"][0] < targets[0]["x"][1]

    with pytest.raises(ParetoError, match="non-empty"):
        analyze_pareto_study({"candidates": []})
    with pytest.raises(ParetoError, match="At least one objective"):
        extract_pareto_ids([], [])
    assert hypervolume_2d([], "muscular_effort", "throughput_bps") == 0.0


def test_pareto_http_endpoints_and_static_site_bundle(tmp_path: Path) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from myoInteract.studio.build_site import build_site
    from myoInteract.studio.server import create_app

    client = TestClient(
        create_app(tmp_path, allow_origins=[], viewer_port=_free_port())
    )
    sample = client.get("/api/pareto/sample")
    assert sample.status_code == 200
    assert sample.json()["name"] == SAMPLE_PARETO_STUDY["name"]

    analyzed = client.post(
        "/api/pareto/analyze",
        json={
            "study": SAMPLE_PARETO_STUDY,
            "x_objective": "neck_flexion_deg",
            "y_objective": "throughput_bps",
            "context": "turbulent_ride",
        },
    )
    assert analyzed.status_code == 200
    body = analyzed.json()
    assert body["pareto_nd_ids"] == [
        "turbulent-stabilized-close",
        "turbulent-far-small",
    ]

    bad = client.post("/api/pareto/analyze", json={"study": {"candidates": []}})
    assert bad.status_code == 422

    site_dir = tmp_path / "site"
    build_site(site_dir, ["MyoArm_nohand"])
    assert (site_dir / "static" / "pareto.js").is_file()
    assert 'id="pareto-dialog"' in (site_dir / "index.html").read_text(encoding="utf-8")


def test_pareto_javascript_matches_python_and_escapes_svg() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for pareto.js parity checks")
    root = Path(__file__).resolve().parents[1]
    pareto_url = (root / "myoInteract" / "studio" / "static" / "pareto.js").as_uri()
    script = f"""
import * as P from {json.dumps(pareto_url)};
const contexts = ["all", "static", "smooth_transit", "turbulent_ride"];
const out = {{}};
for (const ctx of contexts) {{
  out[ctx] = P.analyzeParetoStudy(P.SAMPLE_PARETO_STUDY, {{
    xObjective: "muscular_effort",
    yObjective: "throughput_bps",
    context: ctx,
  }});
}}
const hostile = structuredClone(P.SAMPLE_PARETO_STUDY);
hostile.candidates[0].name = '"><img src=x onerror="alert(1)">';
const svg = P.renderParetoSvg(P.analyzeParetoStudy(hostile));
const targets = P.candidateToStudioTargets(P.SAMPLE_PARETO_STUDY.candidates[0]);
console.log(JSON.stringify({{ out, svg, targets }}));
"""
    proc = subprocess.run(
        [node, "--input-type=module", "-e", script],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    )
    js = json.loads(proc.stdout)
    for ctx in ("all", "static", "smooth_transit", "turbulent_ride"):
        py_res = analyze_pareto_study(
            SAMPLE_PARETO_STUDY,
            x_objective="muscular_effort",
            y_objective="throughput_bps",
            context=ctx,
        )
        js_res = js["out"][ctx]
        assert js_res["pareto_nd_ids"] == py_res["pareto_nd_ids"]
        assert js_res["front_2d_ids"] == py_res["front_2d_ids"]
        assert js_res["knee_id"] == py_res["knee_id"]
        assert js_res["hypervolume_2d"] == pytest.approx(py_res["hypervolume_2d"])

    assert "<img" not in js["svg"]
    assert "&lt;img src=x" in js["svg"]
    assert js["targets"] == candidate_to_studio_targets(
        SAMPLE_PARETO_STUDY["candidates"][0]
    )
