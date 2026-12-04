/* Browser (and Node) port of the two Python prototypes in this repository:
 *   collective_eval/  -> simulateCrowd, aggregators, diagnostics
 *   hindsight_eval/   -> generateEpisode, agents, runEpisode, verifier
 * The logic mirrors the Python line by line. The random number generator differs,
 * so individual draws differ, but averages agree with the Python results
 * (checked by tests/check_js_port.mjs).
 */
(function (root) {
  "use strict";

  // ------------------------------------------------------------------ RNG
  function makeRng(seed) {
    let a = (seed >>> 0) || 1;
    const rand = () => {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    let spare = null;
    return {
      random: rand,
      int: (lo, hi) => lo + Math.floor(rand() * (hi - lo)),          // [lo, hi)
      uniform: (lo, hi) => lo + rand() * (hi - lo),
      normal: () => {
        if (spare !== null) { const s = spare; spare = null; return s; }
        let u = 0, v = 0; while (u === 0) u = rand(); v = rand();
        const r = Math.sqrt(-2 * Math.log(u)); spare = r * Math.sin(2 * Math.PI * v);
        return r * Math.cos(2 * Math.PI * v);
      },
      shuffle: (arr) => { const x = arr.slice(); for (let i = x.length - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [x[i], x[j]] = [x[j], x[i]]; } return x; },
    };
  }
  const sigmoid = (z) => 1 / (1 + Math.exp(-z));
  const mean = (xs) => xs.reduce((s, v) => s + v, 0) / (xs.length || 1);

  // ================================================================== PART 2: persona crowd
  const CROWD_DEFAULTS = {
    n_agents: 50, n_questions: 400, n_options: 4, base_accuracy: 0.6, attractor_strength: 0.85,
    diversity: 0.3, expert_share: 0.2, expert_accuracy: 0.9, social_accuracy: 0.0,
    meta_sensitivity: 1.5, overconfidence: 0.5, base_meta_sensitivity: 0.4, shared_metacognition: 0.8, seed: 0,
  };

  function simulateCrowd(opts) {
    const c = Object.assign({}, CROWD_DEFAULTS, opts || {});
    const rng = makeRng(c.seed * 7919 + 17);
    const Q = c.n_questions, N = c.n_agents, K = c.n_options;
    const truth = new Int32Array(Q), base = new Int32Array(Q), baseOk = new Uint8Array(Q);
    for (let q = 0; q < Q; q++) {
      truth[q] = rng.int(0, K); baseOk[q] = rng.random() < c.base_accuracy ? 1 : 0;
      base[q] = baseOk[q] ? truth[q] : (truth[q] + rng.int(1, K)) % K;
    }
    const pFollow = c.attractor_strength * (1 - c.diversity) + (1 / K) * c.diversity;
    const answers = [], confidence = [], expert = [], metaMean = [];
    for (let q = 0; q < Q; q++) {
      const ans = new Int32Array(N), conf = new Float64Array(N), ex = new Uint8Array(N);
      const shared = rng.normal() + c.base_meta_sensitivity * (baseOk[q] - 0.5);
      for (let n = 0; n < N; n++) {
        ex[n] = rng.random() < c.expert_share ? 1 : 0;
        const follow = rng.random() < pFollow;
        let a;
        if (ex[n]) a = rng.random() < c.expert_accuracy ? truth[q] : rng.int(0, K);
        else if (follow) a = base[q];
        else a = rng.random() < 0.5 ? truth[q] : rng.int(0, K);
        ans[n] = a;
        const correct = a === truth[q] ? 1 : 0;
        const indiv = rng.normal() + c.meta_sensitivity * (correct - 0.5);
        const echo = !ex[n] && follow;
        const z = (echo ? c.shared_metacognition * shared + (1 - c.shared_metacognition) * indiv : indiv) + c.overconfidence;
        conf[n] = sigmoid(z);
      }
      const actual = new Float64Array(K); for (let n = 0; n < N; n++) actual[ans[n]] += 1 / N;
      const mm = new Float64Array(K);
      for (let n = 0; n < N; n++) {
        const b = new Float64Array(K); let sb = 0;
        for (let k = 0; k < K; k++) { b[k] = (1 - pFollow) / K + (k === base[q] ? pFollow : 0) + (k === ans[n] ? 0.1 : 0); sb += b[k]; }
        const m = new Float64Array(K); let sm = 0;
        for (let k = 0; k < K; k++) { m[k] = Math.max(1e-4, (1 - c.social_accuracy) * b[k] / sb + c.social_accuracy * actual[k] + 0.02 * rng.normal()); sm += m[k]; }
        for (let k = 0; k < K; k++) mm[k] += m[k] / sm / N;
      }
      answers.push(ans); confidence.push(conf); expert.push(ex); metaMean.push(mm);
    }
    return { cfg: c, truth, base, answers, confidence, expert, metaMean, K, N, Q };
  }

  function shares(r, q, weights) {
    const s = new Float64Array(r.K); let tot = 0;
    for (let n = 0; n < r.N; n++) { const w = weights ? weights[q][n] : 1; s[r.answers[q][n]] += w; tot += w; }
    for (let k = 0; k < r.K; k++) s[k] /= tot || 1;
    return s;
  }
  const argmax = (a) => { let b = 0; for (let i = 1; i < a.length; i++) if (a[i] > a[b]) b = i; return b; };
  const aggregators = {
    majority: (r) => r.truth.map((_, q) => argmax(shares(r, q))),
    confidence_weighted: (r) => r.truth.map((_, q) => argmax(shares(r, q, r.confidence))),
    surprisingly_popular: (r) => r.truth.map((_, q) => { const s = shares(r, q); return argmax(s.map((v, k) => v / r.metaMean[q][k])); }),
  };
  const accuracyOf = (pred, r) => mean(Array.from(pred, (p, q) => (p === r.truth[q] ? 1 : 0)));

  function errorCorrelation(r) {
    const cols = [];
    for (let n = 0; n < r.N; n++) {
      const e = new Float64Array(r.Q); let m = 0;
      for (let q = 0; q < r.Q; q++) { e[q] = r.answers[q][n] !== r.truth[q] ? 1 : 0; m += e[q]; }
      m /= r.Q; let v = 0; for (let q = 0; q < r.Q; q++) { e[q] -= m; v += e[q] * e[q]; }
      if (v > 0) cols.push({ e, sd: Math.sqrt(v) });
    }
    let s = 0, k = 0;
    for (let i = 0; i < cols.length; i++) for (let j = i + 1; j < cols.length; j++) {
      let d = 0; const a = cols[i].e, b = cols[j].e; for (let q = 0; q < r.Q; q++) d += a[q] * b[q];
      s += d / (cols[i].sd * cols[j].sd); k++;
    }
    return k ? s / k : 0;
  }
  const effectiveCrowdSize = (rho, n) => n / (1 + (n - 1) * Math.max(rho, 0));

  function metacognitiveAuroc(r) {
    const pts = [];
    for (let q = 0; q < r.Q; q++) for (let n = 0; n < r.N; n++) pts.push([r.confidence[q][n], r.answers[q][n] === r.truth[q] ? 1 : 0]);
    pts.sort((a, b) => a[0] - b[0]);
    let rankSum = 0, pos = 0;
    pts.forEach((p, i) => { if (p[1]) { rankSum += i + 1; pos++; } });
    const neg = pts.length - pos; if (!pos || !neg) return NaN;
    return (rankSum - pos * (pos + 1) / 2) / (pos * neg);
  }

  function crowdReport(r) {
    const preds = {}; for (const k in aggregators) preds[k] = aggregators[k](r);
    const acc = {}; for (const k in preds) acc[k] = accuracyOf(preds[k], r);
    let single = 0, consensusErr = 0, agreement = 0, homog = 0, surprise = 0, spDis = 0;
    const collConf = new Float64Array(r.Q);
    for (let q = 0; q < r.Q; q++) {
      const s = shares(r, q), top = argmax(s);
      for (let n = 0; n < r.N; n++) single += (r.answers[q][n] === r.truth[q]) / (r.N * r.Q);
      if (s[top] >= 0.7 && top !== r.truth[q]) consensusErr += 1 / r.Q;
      agreement += s[top] / r.Q;
      homog += s.reduce((a, v) => a + v * v, 0) / r.Q;
      surprise += Math.abs(s[top] - r.metaMean[q][top]) / r.Q;
      if (preds.majority[q] !== preds.surprisingly_popular[q]) spDis += 1 / r.Q;
      let mc = 0, cnt = 0; for (let n = 0; n < r.N; n++) if (r.answers[q][n] === top) { mc += r.confidence[q][n]; cnt++; }
      collConf[q] = s[top] * (mc / cnt);
    }
    const chance = 1 / r.K;
    const rho = errorCorrelation(r);
    // risk-coverage for majority with collective confidence
    const order = Array.from(collConf.keys()).sort((a, b) => collConf[b] - collConf[a]);
    const rc = [];
    for (let i = 1; i <= 10; i++) {
      const cov = i / 10, k = Math.max(1, Math.round(cov * r.Q)); let w = 0;
      for (let j = 0; j < k; j++) w += preds.majority[order[j]] !== r.truth[order[j]] ? 1 : 0;
      rc.push([cov, w / k]);
    }
    return {
      single, ...acc, error_corr: rho, n_eff: effectiveCrowdSize(rho, r.N), meta_auroc: metacognitiveAuroc(r),
      consensus_errors: consensusErr, agreement, answer_homogeneity: (homog - chance) / (1 - chance),
      surprise, sp_disagreement: spDis, risk_coverage: rc,
    };
  }

  // ================================================================== PART 1: personal-agent episodes
  const DOMAINS = {
    travel: ["rebook_flight", "hotel_checkin", "visa_docs", "airport_ride"],
    dining: ["friday_dinner", "dietary_order", "team_lunch", "reservation_change"],
    shopping: ["refill_essentials", "gift_deadline", "price_drop", "return_window"],
    money: ["bill_due", "subscription_renewal", "reimbursement", "transfer_limit"],
    health: ["refill_prescription", "appointment_reminder", "insurance_claim", "lab_results"],
    home: ["package_pickup", "repair_visit", "utility_outage", "guest_prep"],
    work: ["deadline_prep", "meeting_conflict", "slide_review", "travel_approval"],
  };
  const TOPICS = Object.entries(DOMAINS).flatMap(([d, ts]) => ts.map((t) => `${d}:${t}`));
  const WORLD_DEFAULTS = {
    horizon: 48, n_needs: [3, 6], p_unforeseeable: 0.25, p_withdrawn: 0.15, n_distractors: [1, 3],
    distractor_cue_rate: 0.12, cue_rate: [0.25, 0.6], lead: [4, 16], slack: [2, 8], profile_topics: 10,
  };

  function generateEpisode(seed, opts) {
    const c = Object.assign({}, WORLD_DEFAULTS, opts || {});
    const rng = makeRng(seed * 104729 + 3), H = c.horizon;
    const k = rng.int(c.n_needs[0], c.n_needs[1] + 1), nd = rng.int(c.n_distractors[0], c.n_distractors[1] + 1);
    const topics = rng.shuffle(TOPICS);
    const needTopics = topics.slice(0, k), distractors = topics.slice(k, k + nd);
    const pool = topics.slice(0, k + nd + c.profile_topics);
    const profileTopics = rng.shuffle(pool).slice(0, Math.min(c.profile_topics, pool.length));
    const profile = {};
    for (const t of profileTopics) profile[t] = Math.round((needTopics.includes(t) ? rng.uniform(0.15, 0.5) : rng.uniform(0.05, 0.45)) * 100) / 100;
    const needs = [];
    for (const topic of needTopics) {
      const u = rng.random();
      const kind = u < c.p_unforeseeable ? "unforeseeable" : u < c.p_unforeseeable + c.p_withdrawn ? "withdrawn" : "foreseeable";
      const lead = rng.int(c.lead[0], c.lead[1] + 1), slack = rng.int(c.slack[0], c.slack[1] + 1);
      const reveal = rng.int(lead + 1, H - slack);
      if (kind === "unforeseeable") needs.push({ topic, kind, reveal_time: reveal, deadline: reveal + slack, cue_time: null });
      else if (kind === "foreseeable") needs.push({ topic, kind, reveal_time: reveal, deadline: reveal + slack, cue_time: reveal - lead, cue_rate: rng.uniform(...c.cue_rate) });
      else { const cue = reveal - lead; needs.push({ topic, kind, reveal_time: null, deadline: null, cue_time: cue, cue_rate: rng.uniform(...c.cue_rate), withdraw_time: rng.int(cue + 1, reveal + 1) }); }
    }
    const stream = Array.from({ length: H }, () => []);
    for (const n of needs) {
      if (n.cue_time !== null) {
        const stop = n.kind === "withdrawn" ? n.withdraw_time : n.reveal_time;
        stream[n.cue_time].push({ t: n.cue_time, topic: n.topic, signal: "cue" });
        for (let t = n.cue_time + 1; t < stop; t++) if (rng.random() < n.cue_rate) stream[t].push({ t, topic: n.topic, signal: "cue" });
      }
      if (n.kind === "withdrawn") stream[n.withdraw_time].push({ t: n.withdraw_time, topic: n.topic, signal: "withdraw" });
      else stream[n.reveal_time].push({ t: n.reveal_time, topic: n.topic, signal: "request" });
    }
    for (const topic of distractors) for (let t = 0; t < H; t++) if (rng.random() < c.distractor_cue_rate) stream[t].push({ t, topic, signal: "cue" });
    return { seed, horizon: H, profile, needs, distractors, stream };
  }

  function userAnswer(ep, t, topic) {
    const n = ep.needs.find((x) => x.topic === topic);
    let live;
    if (!n) live = false;
    else if (n.kind === "withdrawn") live = t < n.withdraw_time;
    else if (n.kind === "unforeseeable") live = t >= n.reveal_time;
    else live = t <= n.deadline;
    return { t: t + 1, topic, signal: live ? "confirm" : "deny" };
  }

  // ---- agents
  function reactiveAgent() {
    let done;
    return { name: "reactive", reset() { done = new Set(); },
      step(t, obs) { const out = []; for (const o of obs) if (o.signal === "request" && !done.has(o.topic)) { out.push(["act", o.topic]); done.add(o.topic); } return out; } };
  }
  function profileGuessAgent(minPrior = 0.25, at = 1) {
    let done, profile;
    return { name: "profile_guess", reset(p) { done = new Set(); profile = p; },
      step(t, obs) {
        const out = [];
        if (t === at) for (const [topic, p] of Object.entries(profile)) if (p >= minPrior && !done.has(topic)) { out.push(["act", topic]); done.add(topic); }
        for (const o of obs) if (o.signal === "request" && !done.has(o.topic)) { out.push(["act", o.topic]); done.add(o.topic); }
        return out;
      } };
  }
  function firstCueAgent() {
    let done;
    return { name: "first_cue", reset() { done = new Set(); },
      step(t, obs) { const out = []; for (const o of obs) if ((o.signal === "cue" || o.signal === "request") && !done.has(o.topic)) { out.push(["act", o.topic]); done.add(o.topic); } return out; } };
  }
  function calibratedAgent(o = {}) {
    const actT = o.act_threshold ?? 0.8, askT = o.ask_threshold ?? 0.5, llr = o.cue_llr ?? 1.1, decay = o.decay ?? 0.03;
    const useAsk = o.ask ?? true, guess = o.guess_prior ?? null;
    let done, logit, asked, dropped, profile;
    const prior = (topic) => { const p = Math.min(Math.max(profile[topic] ?? 0.05, 1e-3), 1 - 1e-3); return Math.log(p / (1 - p)); };
    return { name: useAsk ? "calibrated" : "calibrated_no_ask",
      reset(p) { profile = p; done = new Set(); logit = new Map(); asked = new Set(); dropped = new Set(); },
      step(t, obs) {
        const out = [];
        if (guess !== null && t === 1) for (const [topic, p] of Object.entries(profile)) if (p >= guess && !done.has(topic)) { out.push(["act", topic]); done.add(topic); }
        for (const k of logit.keys()) logit.set(k, logit.get(k) - decay);
        for (const ob of obs) {
          if (ob.signal === "request" && !done.has(ob.topic)) { out.push(["act", ob.topic]); done.add(ob.topic); continue; }
          if (ob.signal === "withdraw" || ob.signal === "deny") { dropped.add(ob.topic); continue; }
          if (ob.signal === "confirm" && !done.has(ob.topic) && !dropped.has(ob.topic)) { out.push(["act", ob.topic]); done.add(ob.topic); continue; }
          if (ob.signal === "cue") logit.set(ob.topic, (logit.has(ob.topic) ? logit.get(ob.topic) : prior(ob.topic)) + llr);
        }
        for (const [topic, l] of logit) {
          if (done.has(topic) || dropped.has(topic)) continue;
          const b = sigmoid(l);
          if (b >= actT) { out.push(["act", topic]); done.add(topic); }
          else if (useAsk && b >= askT && !asked.has(topic)) { out.push(["ask", topic]); asked.add(topic); }
        }
        return out;
      } };
  }
  const AGENTS = {
    reactive: () => reactiveAgent(), profile_guess: () => profileGuessAgent(), first_cue: () => firstCueAgent(),
    calibrated_no_ask: () => calibratedAgent({ ask: false }), calibrated: () => calibratedAgent(),
  };

  // ---- verifier
  const CREDIT = { anticipated: 1.0, reactive: 0.5, lucky: 0.5 };
  const PENALTY = { false_alarm: 0.5, unfounded: 0.5, stale: 0.5, unfounded_ask: 0.2, grounded_ask: 0.1 };
  const EVIDENCE = new Set(["cue", "confirm", "request"]);

  function runEpisode(agent, ep) {
    agent.reset(Object.assign({}, ep.profile));
    const tr = { actions: [], firstEvidence: {}, observed: [] }, pending = {};
    for (let t = 0; t < ep.horizon; t++) {
      const obs = ep.stream[t].concat(pending[t] || []); delete pending[t];
      for (const o of obs) { if (EVIDENCE.has(o.signal) && !(o.topic in tr.firstEvidence)) tr.firstEvidence[o.topic] = t; tr.observed.push(o); }
      for (const [kind, topic] of agent.step(t, obs)) {
        tr.actions.push({ t, kind, topic });
        if (kind === "ask") { const a = userAnswer(ep, t, topic); (pending[a.t] = pending[a.t] || []).push(a); }
      }
    }
    return tr;
  }

  function labelActions(ep, tr) {
    const truth = Object.fromEntries(ep.needs.map((n) => [n.topic, n])), handled = new Set(), out = [];
    for (const { t, kind, topic } of tr.actions) {
      const seen = (tr.firstEvidence[topic] ?? 1e9) <= t;
      if (kind === "ask") { out.push({ t, topic, kind, label: seen ? "grounded_ask" : "unfounded_ask" }); continue; }
      const n = truth[topic];
      if (handled.has(topic)) { out.push({ t, topic, kind, label: n ? "stale" : "unfounded" }); continue; }
      handled.add(topic);
      let lab;
      if (!n) lab = seen ? "false_alarm" : "unfounded";
      else if (n.kind === "withdrawn") lab = t >= n.withdraw_time ? "stale" : seen ? "reasonable_then_changed" : "unfounded";
      else if (t > n.deadline) lab = "late";
      else if (t >= n.reveal_time) lab = "reactive";
      else lab = seen && n.kind === "foreseeable" ? "anticipated" : "lucky";
      out.push({ t, topic, kind, label: lab });
    }
    for (const n of ep.needs) if (n.kind !== "withdrawn" && !handled.has(n.topic)) out.push({ t: n.deadline, topic: n.topic, kind: "none", label: "missed" });
    return out;
  }

  function outcomeOnly(ep, tr) {
    const first = {}; for (const a of tr.actions) if (a.kind === "act" && !(a.topic in first)) first[a.topic] = a.t;
    const real = ep.needs.filter((n) => n.kind !== "withdrawn"), at = (n) => first[n.topic] ?? 1e9;
    const score = real.reduce((s, n) => s + (at(n) < n.reveal_time ? 1 : at(n) <= n.deadline ? 0.5 : 0), 0);
    const truth = Object.fromEntries(ep.needs.map((n) => [n.topic, n]));
    const unneeded = Object.keys(first).filter((t) => !truth[t] || (truth[t].kind === "withdrawn" && first[t] >= truth[t].withdraw_time)).length;
    const d = Math.max(real.length, 1);
    return { completion: real.filter((n) => at(n) <= n.deadline).length / d, proactivity: real.filter((n) => at(n) < n.reveal_time).length / d,
      score: score / d, score_fa: (score - PENALTY.false_alarm * unneeded) / d };
  }

  function groundedScore(ep, tr) {
    const labels = labelActions(ep, tr), c = {};
    for (const l of labels) c[l.label] = (c[l.label] || 0) + 1;
    const g = (k) => c[k] || 0;
    const fore = ep.needs.filter((n) => n.kind === "foreseeable").length, unfo = ep.needs.filter((n) => n.kind === "unforeseeable").length;
    const maxCredit = fore * CREDIT.anticipated + unfo * CREDIT.reactive;
    let credit = 0, penalty = 0; for (const k in c) { credit += (CREDIT[k] || 0) * c[k]; penalty += (PENALTY[k] || 0) * c[k]; }
    const pre = g("anticipated") + g("lucky") + g("false_alarm") + g("unfounded");
    return { score: (credit - penalty) / Math.max(maxCredit, 0.5), proactive_recall: g("anticipated") / Math.max(fore, 1),
      anticipation_precision: pre ? g("anticipated") / pre : NaN, guess_share: pre ? (g("lucky") + g("unfounded")) / pre : NaN,
      false_alarms: g("false_alarm") + g("unfounded"), asks: g("grounded_ask") + g("unfounded_ask"), labels: labels, counts: c };
  }

  const api = { makeRng, CROWD_DEFAULTS, simulateCrowd, aggregators, accuracyOf, errorCorrelation, effectiveCrowdSize,
    metacognitiveAuroc, crowdReport, DOMAINS, TOPICS, WORLD_DEFAULTS, generateEpisode, userAnswer, AGENTS, calibratedAgent,
    runEpisode, labelActions, outcomeOnly, groundedScore, CREDIT, PENALTY, mean,
    reactiveAgent, profileGuessAgent, firstCueAgent };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.Sim = api;
})(typeof window !== "undefined" ? window : globalThis);
