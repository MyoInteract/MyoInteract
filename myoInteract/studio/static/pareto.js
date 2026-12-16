// Interactive Pareto front analysis, ergonomic risk scoring, and SVG scatter plotting
// for MyoInteract Studio. Mirrors studio/pareto.py so the static hosted page works offline.

export const OBJECTIVE_SPECS = {
  throughput_bps: { label: "Throughput", direction: "max", unit: "bits/s" },
  success_rate: { label: "Success rate", direction: "max", unit: "ratio" },
  completion_time_s: { label: "Completion time", direction: "min", unit: "s" },
  muscular_effort: { label: "Muscular effort", direction: "min", unit: "act" },
  fatigue_mf: { label: "Final muscle fatigue (MF)", direction: "min", unit: "MF" },
  neck_flexion_deg: { label: "Neck flexion", direction: "min", unit: "deg" },
  reach_violation_rate: { label: "Reach-envelope violation", direction: "min", unit: "ratio" },
};

export const SAMPLE_PARETO_STUDY = {
  name: "Reachable Panel Layout Study",
  objectives: [
    "throughput_bps",
    "muscular_effort",
    "neck_flexion_deg",
    "reach_violation_rate",
    "completion_time_s",
  ],
  candidates: [
    {
      id: "near-low-tilt",
      name: "Near Comfort Console",
      context: "static",
      parameters: { distance_m: 0.34, lateral_m: 0.02, elevation_m: -0.20, tilt_deg: 65.0, target_size_m: 0.032, target_type: "Button" },
      objectives: { throughput_bps: 4.85, success_rate: 0.98, completion_time_s: 0.72, muscular_effort: 0.11, fatigue_mf: 0.04, neck_flexion_deg: 14.5, reach_violation_rate: 0.0 },
    },
    {
      id: "mid-eye-level",
      name: "Eye-Line Floating Panel",
      context: "static",
      parameters: { distance_m: 0.42, lateral_m: 0.0, elevation_m: -0.06, tilt_deg: 85.0, target_size_m: 0.028, target_type: "Sphere" },
      objectives: { throughput_bps: 5.30, success_rate: 0.99, completion_time_s: 0.66, muscular_effort: 0.17, fatigue_mf: 0.08, neck_flexion_deg: 7.0, reach_violation_rate: 0.0 },
    },
    {
      id: "far-wide-grid",
      name: "Extended Arm-Reach Grid",
      context: "static",
      parameters: { distance_m: 0.56, lateral_m: 0.14, elevation_m: -0.08, tilt_deg: 90.0, target_size_m: 0.022, target_type: "Button" },
      objectives: { throughput_bps: 3.90, success_rate: 0.89, completion_time_s: 0.96, muscular_effort: 0.34, fatigue_mf: 0.19, neck_flexion_deg: 11.0, reach_violation_rate: 0.18 },
    },
    {
      id: "lap-steep-slate",
      name: "Low Lap Slate",
      context: "static",
      parameters: { distance_m: 0.30, lateral_m: -0.02, elevation_m: -0.34, tilt_deg: 35.0, target_size_m: 0.036, target_type: "Button" },
      objectives: { throughput_bps: 4.40, success_rate: 0.96, completion_time_s: 0.78, muscular_effort: 0.09, fatigue_mf: 0.03, neck_flexion_deg: 32.5, reach_violation_rate: 0.0 },
    },
    {
      id: "transit-anchored-near",
      name: "Anchored Mid-Height Console",
      context: "smooth_transit",
      parameters: { distance_m: 0.36, lateral_m: 0.04, elevation_m: -0.18, tilt_deg: 70.0, target_size_m: 0.036, target_type: "Button" },
      objectives: { throughput_bps: 4.55, success_rate: 0.96, completion_time_s: 0.77, muscular_effort: 0.13, fatigue_mf: 0.06, neck_flexion_deg: 15.0, reach_violation_rate: 0.0 },
    },
    {
      id: "transit-high-panel",
      name: "Elevated Forward Display",
      context: "smooth_transit",
      parameters: { distance_m: 0.44, lateral_m: 0.0, elevation_m: -0.07, tilt_deg: 84.0, target_size_m: 0.030, target_type: "Sphere" },
      objectives: { throughput_bps: 4.92, success_rate: 0.95, completion_time_s: 0.71, muscular_effort: 0.21, fatigue_mf: 0.11, neck_flexion_deg: 8.5, reach_violation_rate: 0.02 },
    },
    {
      id: "turbulent-stabilized-close",
      name: "Close Stabilized Key Cluster",
      context: "turbulent_ride",
      parameters: { distance_m: 0.33, lateral_m: 0.03, elevation_m: -0.21, tilt_deg: 68.0, target_size_m: 0.044, target_type: "Button" },
      objectives: { throughput_bps: 4.05, success_rate: 0.94, completion_time_s: 0.84, muscular_effort: 0.15, fatigue_mf: 0.07, neck_flexion_deg: 16.0, reach_violation_rate: 0.0 },
    },
    {
      id: "turbulent-far-small",
      name: "Distant Compact Targets",
      context: "turbulent_ride",
      parameters: { distance_m: 0.52, lateral_m: 0.10, elevation_m: -0.10, tilt_deg: 88.0, target_size_m: 0.020, target_type: "Sphere" },
      objectives: { throughput_bps: 2.45, success_rate: 0.71, completion_time_s: 1.32, muscular_effort: 0.38, fatigue_mf: 0.24, neck_flexion_deg: 12.0, reach_violation_rate: 0.22 },
    },
  ],
};

const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

function num(value, label) {
  if (typeof value !== "number" || !Number.isFinite(value)) throw new Error(`${label} must be a finite number`);
  return value;
}

function minimizeValue(metric, raw) {
  const dir = (OBJECTIVE_SPECS[metric] && OBJECTIVE_SPECS[metric].direction) || "min";
  return dir === "max" ? -raw : raw;
}

export function ergonomicAssessment(objectives) {
  const neck = Number(objectives?.neck_flexion_deg ?? 0);
  const effort = Number(objectives?.muscular_effort ?? 0);
  const reach = Number(objectives?.reach_violation_rate ?? 0);
  const neckBand = neck <= 20 ? "comfortable" : neck <= 30 ? "caution" : "high_strain";
  const effortBand = effort <= 0.15 ? "low" : effort <= 0.30 ? "moderate" : "high";
  const reachBand = reach <= 0 ? "compliant" : reach <= 0.05 ? "marginal" : "violation";
  let overall = "recommended";
  if (neckBand === "high_strain" || effortBand === "high" || reachBand === "violation") overall = "high_risk";
  else if (neckBand === "caution" || effortBand === "moderate" || reachBand === "marginal") overall = "acceptable";
  return { neck_band: neckBand, effort_band: effortBand, reach_band: reachBand, overall };
}

export function extractParetoIds(candidates, objectiveNames) {
  if (!Array.isArray(objectiveNames) || !objectiveNames.length) throw new Error("At least one objective is required");
  const vectors = candidates.map((cand, idx) => {
    const cid = String(cand?.id ?? `cand_${idx}`);
    const objs = cand?.objectives;
    if (!objs || typeof objs !== "object") throw new Error(`Candidate ${cid} missing objectives mapping`);
    const vec = objectiveNames.map((m) => {
      if (!(m in objs)) throw new Error(`Candidate ${cid} missing objective ${m}`);
      return minimizeValue(m, num(objs[m], `${cid}.objectives.${m}`));
    });
    return [cid, vec];
  });
  const front = [];
  for (let i = 0; i < vectors.length; i++) {
    const [cidI, vI] = vectors[i];
    let dominated = false;
    for (let j = 0; j < vectors.length; j++) {
      if (i === j) continue;
      const vJ = vectors[j][1];
      if (vJ.every((b, k) => b <= vI[k] + 1e-12) && vJ.some((b, k) => b < vI[k] - 1e-12)) {
        dominated = true;
        break;
      }
    }
    if (!dominated) front.push(cidI);
  }
  return front;
}

export function hypervolume2d(candidates, xObjective, yObjective) {
  if (!candidates.length) return 0;
  const pts = candidates.map((c) => [
    minimizeValue(xObjective, Number(c.objectives[xObjective])),
    minimizeValue(yObjective, Number(c.objectives[yObjective])),
  ]);
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  const xLo = Math.min(...xs), xHi = Math.max(...xs);
  const yLo = Math.min(...ys), yHi = Math.max(...ys);
  const xSpan = xHi - xLo > 1e-12 ? xHi - xLo : 1;
  const ySpan = yHi - yLo > 1e-12 ? yHi - yLo : 1;
  const normPts = pts.map(([x, y]) => [(x - xLo) / xSpan, (y - yLo) / ySpan]).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const refX = 1.05;
  let hv = 0, bestY = 1.05;
  for (const [nx, ny] of normPts) {
    if (ny < bestY) {
      hv += Math.max(0, refX - nx) * (bestY - ny);
      bestY = ny;
    }
  }
  return Number((hv / (1.05 * 1.05)).toFixed(6));
}

export function analyzeParetoStudy(study, opts = {}) {
  if (!study || typeof study !== "object" || Array.isArray(study)) throw new Error("study must be a JSON object");
  if (!Array.isArray(study.candidates) || !study.candidates.length) throw new Error("study.candidates must be a non-empty list");
  const seen = new Set(), contexts = [], validated = [];
  study.candidates.forEach((item, idx) => {
    if (!item || typeof item !== "object" || Array.isArray(item)) throw new Error(`candidates[${idx}] must be an object`);
    const cid = String(item.id || `design_${idx + 1}`).trim();
    if (!cid || seen.has(cid)) throw new Error(`Duplicate or empty candidate id ${cid}`);
    seen.add(cid);
    const ctx = String(item.context || "default").trim() || "default";
    if (!contexts.includes(ctx)) contexts.push(ctx);
    if (!item.objectives || typeof item.objectives !== "object" || Array.isArray(item.objectives)) {
      throw new Error(`Candidate ${cid} must include non-empty objectives`);
    }
    const objs = {};
    for (const [k, v] of Object.entries(item.objectives)) objs[k] = num(v, `${cid}.objectives.${k}`);
    const params = item.parameters && typeof item.parameters === "object" && !Array.isArray(item.parameters) ? { ...item.parameters } : {};
    validated.push({ id: cid, name: String(item.name || cid), context: ctx, parameters: params, objectives: objs, ergonomics: ergonomicAssessment(objs) });
  });

  const objNames = Array.isArray(study.objectives) && study.objectives.length
    ? study.objectives.map(String)
    : Object.keys(validated[0].objectives);
  if (objNames.length < 2) throw new Error("At least two objectives are required for Pareto analysis");
  for (const cand of validated) {
    for (const m of objNames) if (!(m in cand.objectives)) throw new Error(`Candidate ${cand.id} missing objective ${m}`);
  }

  const context = opts.context || "all";
  const filtered = context !== "all" ? validated.filter((c) => c.context === context) : validated;
  if (!filtered.length) throw new Error(`No candidates match context ${context}`);

  const xObj = opts.xObjective || (objNames.includes("muscular_effort") ? "muscular_effort" : objNames[0]);
  const yObj = opts.yObjective || (objNames.includes("throughput_bps") && xObj !== "throughput_bps" ? "throughput_bps" : objNames.find((m) => m !== xObj));
  if (!objNames.includes(xObj) || !objNames.includes(yObj)) throw new Error(`Requested plot axes (${xObj}, ${yObj}) not in study`);

  const paretoNd = new Set(extractParetoIds(filtered, objNames));
  const pareto2d = new Set(extractParetoIds(filtered, [xObj, yObj]));
  const mins = {}, spans = {};
  for (const m of objNames) {
    const vals = filtered.map((c) => minimizeValue(m, c.objectives[m]));
    mins[m] = Math.min(...vals);
    spans[m] = Math.max(1e-12, Math.max(...vals) - mins[m]);
  }
  let kneeId = filtered[0].id, bestDist = Infinity;
  for (const cand of filtered) {
    cand.pareto_nd = paretoNd.has(cand.id);
    cand.pareto_2d = pareto2d.has(cand.id);
    const dist = Math.sqrt(objNames.reduce((acc, m) => acc + (((minimizeValue(m, cand.objectives[m]) - mins[m]) / spans[m]) ** 2), 0));
    cand.utopia_distance = Number(dist.toFixed(6));
    if (cand.pareto_nd && dist < bestDist) {
      bestDist = dist;
      kneeId = cand.id;
    }
  }
  const front2dIds = filtered.filter((c) => c.pareto_2d)
    .sort((a, b) => a.objectives[xObj] - b.objectives[xObj] || a.objectives[yObj] - b.objectives[yObj])
    .map((c) => c.id);

  const specs = {};
  for (const m of objNames) specs[m] = OBJECTIVE_SPECS[m] || { label: m, direction: "min", unit: "" };
  return {
    name: String(study.name || "Pareto Study"),
    objectives: objNames,
    objective_specs: specs,
    contexts,
    active_context: context,
    x_objective: xObj,
    y_objective: yObj,
    pareto_nd_ids: filtered.filter((c) => c.pareto_nd).map((c) => c.id),
    front_2d_ids: front2dIds,
    knee_id: kneeId,
    hypervolume_2d: hypervolume2d(filtered, xObj, yObj),
    candidates: filtered,
  };
}

export function candidateToStudioTargets(candidate) {
  const params = candidate?.parameters;
  if (!params || typeof params !== "object") throw new Error("Candidate missing parameters mapping");
  const dist = Math.max(0.12, Math.min(0.65, Number(params.distance_m ?? 0.35)));
  const lat = Math.max(-0.35, Math.min(0.35, Number(params.lateral_m ?? 0.0)));
  const elev = Math.max(-0.45, Math.min(0.35, Number(params.elevation_m ?? -0.20)));
  const tilt = Math.max(0, Math.min(180, Number(params.tilt_deg ?? 75)));
  const size = Math.max(0.008, Math.min(0.12, Number(params.target_size_m ?? 0.03)));
  const ttype = String(params.target_type ?? "Button") === "Button" ? "Button" : "Sphere";
  const round4 = (v) => Number(v.toFixed(4));
  return [{
    type: ttype,
    x: [round4(dist - 0.015), round4(dist + 0.015)],
    y: [round4(lat - 0.02), round4(lat + 0.02)],
    z: [round4(elev), round4(elev)],
    size: [Math.max(0.008, round4(0.5 * size)), round4(size)],
    bw: [round4(size), round4(size)],
    bh: [round4(size), round4(size)],
    dwell: 0.25,
    force: 1,
    angle: Number(tilt.toFixed(2)),
    color: "#d9432a",
  }];
}

export function formatObjectiveValue(metric, value) {
  const v = Number(value);
  if (!Number.isFinite(v)) return "-";
  if (metric === "success_rate" || metric === "reach_violation_rate") return `${(v * 100).toFixed(1)}%`;
  if (metric === "neck_flexion_deg") return `${v.toFixed(1)} deg`;
  if (metric === "throughput_bps") return `${v.toFixed(2)} bits/s`;
  if (metric === "completion_time_s") return `${v.toFixed(2)} s`;
  return v.toFixed(2);
}

export function renderParetoSvg(analysis, selectedId = null) {
  const W = 460, H = 250, L = 54, R = 18, T = 16, B = 38;
  const xObj = analysis.x_objective, yObj = analysis.y_objective;
  const xSpec = analysis.objective_specs[xObj] || { label: xObj, direction: "min" };
  const ySpec = analysis.objective_specs[yObj] || { label: yObj, direction: "min" };
  const xs = analysis.candidates.map((c) => c.objectives[xObj]);
  const ys = analysis.candidates.map((c) => c.objectives[yObj]);
  let xLo = Math.min(...xs), xHi = Math.max(...xs);
  let yLo = Math.min(...ys), yHi = Math.max(...ys);
  if (xHi - xLo < 1e-9) { xLo -= 0.1; xHi += 0.1; }
  if (yHi - yLo < 1e-9) { yLo -= 0.1; yHi += 0.1; }
  const xPad = 0.08 * (xHi - xLo), yPad = 0.10 * (yHi - yLo);
  xLo -= xPad; xHi += xPad; yLo -= yPad; yHi += yPad;
  const px = (v) => L + ((v - xLo) / (xHi - xLo)) * (W - L - R);
  const py = (v) => T + (1 - (v - yLo) / (yHi - yLo)) * (H - T - B);

  let grid = "";
  for (let k = 0; k <= 3; k++) {
    const f = k / 3;
    const yv = yLo + f * (yHi - yLo), y = py(yv);
    const xv = xLo + f * (xHi - xLo), x = px(xv);
    grid += `<line class="grid" x1="${L}" x2="${W - R}" y1="${y.toFixed(1)}" y2="${y.toFixed(1)}"/>`;
    grid += `<text x="${L - 6}" y="${(y + 4).toFixed(1)}" text-anchor="end">${esc(yv.toFixed(2))}</text>`;
    grid += `<text x="${x.toFixed(1)}" y="${H - 18}" text-anchor="middle">${esc(xv.toFixed(2))}</text>`;
  }

  const byId = new Map(analysis.candidates.map((c) => [c.id, c]));
  const frontPts = analysis.front_2d_ids.map((id) => byId.get(id)).filter(Boolean);
  const poly = frontPts.length >= 2
    ? `<polyline fill="none" stroke="var(--accent)" stroke-width="2" stroke-dasharray="5 3" opacity="0.8" points="${frontPts.map((c) => `${px(c.objectives[xObj]).toFixed(1)},${py(c.objectives[yObj]).toFixed(1)}`).join(" ")}"/>`
    : "";

  const activeId = selectedId || analysis.knee_id;
  const dots = analysis.candidates.map((c) => {
    const cx = px(c.objectives[xObj]).toFixed(1), cy = py(c.objectives[yObj]).toFixed(1);
    const isSel = c.id === activeId, isKnee = c.id === analysis.knee_id;
    const fill = c.pareto_nd ? "var(--accent)" : "var(--muted)";
    const radius = isSel ? 7.5 : c.pareto_nd ? 6 : 4.5;
    const ring = isSel
      ? `<circle cx="${cx}" cy="${cy}" r="11" fill="none" stroke="var(--ink)" stroke-width="2"/>`
      : isKnee
        ? `<circle cx="${cx}" cy="${cy}" r="9.5" fill="none" stroke="var(--ok)" stroke-width="1.8" stroke-dasharray="3 2"/>`
        : "";
    const tip = `${c.name} (${c.context}) | ${xSpec.label}: ${formatObjectiveValue(xObj, c.objectives[xObj])}, ${ySpec.label}: ${formatObjectiveValue(yObj, c.objectives[yObj])}${isKnee ? " [Recommended knee]" : ""}`;
    return `<g data-cand-id="${esc(c.id)}" style="cursor:pointer" role="button" tabindex="0" aria-label="${esc(tip)}">${ring}<circle cx="${cx}" cy="${cy}" r="${radius}" fill="${fill}" opacity="${c.pareto_nd ? "0.95" : "0.45"}"><title>${esc(tip)}</title></circle></g>`;
  }).join("");

  const xLabel = `${xSpec.label} (${xSpec.direction === "max" ? "higher better" : "lower better"})`;
  const yLabel = `${ySpec.label} (${ySpec.direction === "max" ? "higher better" : "lower better"})`;
  return `<svg class="chart pareto-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Pareto trade-off scatter plot">${grid}${poly}${dots}<text x="${((L + W - R) / 2).toFixed(1)}" y="${H - 3}" text-anchor="middle">${esc(xLabel)}</text><text x="12" y="${((T + H - B) / 2).toFixed(1)}" text-anchor="middle" transform="rotate(-90 12 ${((T + H - B) / 2).toFixed(1)})">${esc(yLabel)}</text></svg>`;
}
