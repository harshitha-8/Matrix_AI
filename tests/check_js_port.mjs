// Compare the browser port (docs/app/sim.js) with the Python results.
// Run: node tests/check_js_port.mjs   (needs results/*.json from the Python experiments)
import { createRequire } from "module";
import { readFileSync } from "fs";
const require = createRequire(import.meta.url);
const S = require("../docs/app/sim.js");
const load = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url), "utf8").replace(/\bNaN\b/g, "null"));
const py1 = load("../results/results.json");
const py2 = load("../results/collective_results.json");
let worst = 0; const rows = [];
const check = (name, js, py, tol) => { const d = Math.abs(js - py); worst = Math.max(worst, d / tol); rows.push(`${d <= tol ? "ok  " : "FAIL"} ${name.padEnd(48)} js=${js.toFixed(3)} py=${py.toFixed(3)}`); };

for (const name of Object.keys(S.AGENTS)) {
  const o = [], g = [];
  for (let s = 0; s < 1000; s++) { const ep = S.generateEpisode(50000 + s); const tr = S.runEpisode(S.AGENTS[name](), ep); o.push(S.outcomeOnly(ep, tr).score); g.push(S.groundedScore(ep, tr).score); }
  check(`episodes ${name} outcome-only`, S.mean(o), py1.main[name].outcome_score[0], 0.03);
  check(`episodes ${name} grounded`, S.mean(g), py1.main[name].grounded_score[0], 0.04);
}
for (const [param, xs] of [["diversity", ["0.0", "0.4", "1.0"]], ["social_accuracy", ["0.0", "0.9", "1.0"]], ["base_meta_sensitivity", ["0.0", "3.0"]]]) {
  for (const x of xs) {
    const reps = [0, 1, 2, 3, 4].map((s) => S.crowdReport(S.simulateCrowd({ [param]: +x, seed: 100 + s })));
    const py = py2[param][x];
    for (const k of ["majority", "confidence_weighted", "surprisingly_popular", "consensus_errors"]) check(`crowd ${param}=${x} ${k}`, S.mean(reps.map((r) => r[k])), py[k][0], 0.03);
    check(`crowd ${param}=${x} n_eff`, S.mean(reps.map((r) => r.n_eff)), py.n_eff[0], Math.max(0.6, 0.08 * py.n_eff[0]));
  }
}
console.log(rows.join("\n"));
console.log(worst <= 1 ? "\nAll checks within tolerance." : "\nSome checks failed.");
process.exit(worst <= 1 ? 0 : 1);
