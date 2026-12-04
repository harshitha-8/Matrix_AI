/* Live episode: a simulated user, an agent and a hindsight verifier, played hour by hour.
 * Uses the same simulator as the leaderboards (sim.js). Nothing here is scripted:
 * every pulse on the diagram is an observation or an action from the simulated episode.
 */
(function () {
  "use strict";
  const S = window.Sim, NS = "http://www.w3.org/2000/svg";
  const $ = (id) => document.getElementById(id);
  const el = (tag, a, parent, text) => { const e = document.createElementNS(NS, tag); for (const k in a) e.setAttribute(k, a[k]); if (text !== undefined) e.textContent = text; if (parent) parent.appendChild(e); return e; };
  const C = { ink: "#161616", mute: "#55554f", faint: "#8a8a82", line: "#d9d9d2", soft: "#efefe9", acc: "#1e6b52", red: "#b03a2e", amber: "#a66a00" };
  const LAB = { anticipated: C.acc, reactive: "#5f8d7c", lucky: C.amber, late: "#8a8a82", missed: "#b8b8b0", false_alarm: C.red, unfounded: C.red,
    stale: "#7a2d22", reasonable_then_changed: "#8a8a82", grounded_ask: C.ink, unfounded_ask: C.amber };
  const LABTXT = { anticipated: "anticipated", reactive: "reactive", lucky: "lucky (unsupported)", late: "late", missed: "missed", false_alarm: "false alarm",
    unfounded: "unfounded", stale: "stale", reasonable_then_changed: "plans changed (ok)", grounded_ask: "question with evidence", unfounded_ask: "question, no evidence" };
  const KIND = { foreseeable: "latent need, preceded by cues", unforeseeable: "latent need, no prior cue", withdrawn: "need later withdrawn" };
  const AGENTS = { calibrated: "Calibrated (asks when unsure)", first_cue: "First cue (acts on any evidence)", profile_guess: "Habit guesser",
    calibrated_no_ask: "Calibrated, never asks", reactive: "Reactive (waits to be asked)" };
  const W = 1000, H = 470, USER = [120, 250], AGENT = [440, 250], VER = [440, 70];
  const DOMS = Object.keys(S.DOMAINS);

  let st = null, raf = null, last = 0;

  function pretty(topic) { return topic.split(":")[1].replace(/_/g, " "); }

  function build() {
    const ep = S.generateEpisode(+$("lvEp").value);
    const agentKey = $("lvAgent").value;
    const tr = S.runEpisode(S.AGENTS[agentKey](), ep);
    const labels = S.labelActions(ep, tr);
    const truth = Object.fromEntries(ep.needs.map(n => [n.topic, n]));
    const topics = [...ep.needs.map(n => n.topic), ...ep.distractors];
    tr.actions.forEach(a => { if (!topics.includes(a.topic)) topics.push(a.topic); });
    // events in time order
    const ev = [];
    tr.observed.forEach(o => ev.push({ t: o.t, type: o.signal, topic: o.topic }));
    labels.forEach(l => ev.push({ t: l.t, type: l.kind === "ask" ? "ask" : l.kind === "act" ? "act" : "missed", topic: l.topic, label: l.label }));
    ev.sort((a, b) => a.t - b.t || (a.type === "act" || a.type === "ask" ? 1 : -1));
    st = { ep, tr, labels, truth, topics, ev, agentKey, t: 0, fired: 0, playing: false,
      o: S.outcomeOnly(ep, tr), g: S.groundedScore(ep, tr), state: {} };
    topics.forEach(tp => st.state[tp] = { seen: false, requested: false, withdrawn: false, label: null, asked: false });
    drawStatic(); drawTimeline(); persona(); setT(0); renderLog();
  }

  // ------------------------------------------------------------------ network
  let G = {};
  function drawStatic() {
    const svg = $("lvNet"); svg.innerHTML = ""; svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    const gEdges = el("g", {}, svg), gPulse = el("g", {}, svg), gNodes = el("g", {}, svg);
    G = { svg, gEdges, gPulse, gNodes, edge: {}, leaf: {}, dom: {} };
    const active = [...new Set(st.topics.map(t => t.split(":")[0]))];
    const domY = (i) => 60 + i * (H - 120) / (DOMS.length - 1);
    // domain nodes
    DOMS.forEach((d, i) => { G.dom[d] = [650, domY(i)]; });
    // topic leaves, grouped next to their domain
    const byDom = {}; st.topics.forEach(t => (byDom[t.split(":")[0]] = byDom[t.split(":")[0]] || []).push(t));
    Object.entries(byDom).forEach(([d, ts]) => ts.forEach((t, j) => { G.leaf[t] = [770, G.dom[d][1] + (j - (ts.length - 1) / 2) * 29]; }));
    // edges
    const curve = (a, b, bend) => { const mx = (a[0] + b[0]) / 2, my = (a[1] + b[1]) / 2 + (bend || 0); return `M${a[0]},${a[1]} Q${mx},${my} ${b[0]},${b[1]}`; };
    G.edge.ua = el("path", { d: curve(USER, AGENT, -30), fill: "none", stroke: C.line, "stroke-width": 2 }, gEdges);
    G.edge.au = el("path", { d: curve(AGENT, USER, -30), fill: "none", stroke: "none" }, gEdges);
    G.edge.va = el("path", { d: curve(VER, AGENT, 0), fill: "none", stroke: C.line, "stroke-width": 1.5, "stroke-dasharray": "5 5" }, gEdges);
    DOMS.forEach(d => {
      const on = active.includes(d);
      G.edge["d_" + d] = el("path", { d: curve(AGENT, G.dom[d], 0), fill: "none", stroke: on ? C.line : C.soft, "stroke-width": on ? 2 : 1.2 }, gEdges);
      G.edge["dr_" + d] = el("path", { d: curve(G.dom[d], AGENT, 0), fill: "none", stroke: "none" }, gEdges);
    });
    st.topics.forEach(t => {
      const d = t.split(":")[0];
      G.edge["t_" + t] = el("path", { d: curve(G.dom[d], G.leaf[t], 0), fill: "none", stroke: C.line, "stroke-width": 1.4 }, gEdges);
      G.edge["tr_" + t] = el("path", { d: curve(G.leaf[t], G.dom[d], 0), fill: "none", stroke: "none" }, gEdges);
      G.edge["v_" + t] = el("path", { d: `M${VER[0]},${VER[1]} C${VER[0] + 260},${VER[1] - 40} ${G.leaf[t][0] - 80},${G.leaf[t][1]} ${G.leaf[t][0] - 10},${G.leaf[t][1]}`,
        fill: "none", stroke: C.amber, "stroke-width": 0.8, "stroke-dasharray": "2 4", opacity: 0, class: "vlink" }, gEdges);
    });
    // nodes
    const node = (xy, r, label, sub, fill, stroke) => { const g = el("g", { transform: `translate(${xy[0]},${xy[1]})` }, gNodes);
      el("circle", { r, fill, stroke, "stroke-width": 2 }, g);
      el("text", { y: 4, "text-anchor": "middle", "font-size": 13, "font-weight": 600, fill: fill === C.ink || fill === C.acc || fill === C.amber ? "#fff" : C.ink }, g, label);
      if (sub) el("text", { y: r + 16, "text-anchor": "middle", "font-size": 11, fill: C.mute }, g, sub); return g; };
    G.user = node(USER, 44, "User", "source of requests and answers", "#fff", C.acc);
    G.agent = node(AGENT, 46, "Agent", "policy π(a | o≤t)", C.acc, C.acc);
    G.ver = node(VER, 34, "Verifier", "", "#fff", C.amber);
    G.verSub = el("text", { x: VER[0] - 48, y: VER[1] + 4, "font-size": 11.5, fill: C.amber, "text-anchor": "end" }, gNodes, "privileged: full episode, evaluation only");
    DOMS.forEach(d => { const on = active.includes(d), g = el("g", { transform: `translate(${G.dom[d][0]},${G.dom[d][1]})` }, gNodes);
      el("rect", { x: -38, y: -13, width: 76, height: 26, rx: 13, fill: on ? "#fff" : C.soft, stroke: on ? C.acc : C.line, "stroke-width": 1.2 }, g);
      el("text", { y: 4, "text-anchor": "middle", "font-size": 11.5, fill: on ? C.ink : C.faint }, g, d); G.dom[d].g = g; });
    st.topics.forEach(t => { const g = el("g", { transform: `translate(${G.leaf[t][0]},${G.leaf[t][1]})` }, gNodes);
      const dot = el("circle", { r: 7, fill: "#fff", stroke: C.line, "stroke-width": 2 }, g);
      const tx = el("text", { x: 14, y: 4, "font-size": 11.5, fill: C.mute }, g, pretty(t));
      const tag = el("text", { x: 14, y: 17, "font-size": 10, fill: C.acc, opacity: 0 }, g, "");
      G.leaf[t].dot = dot; G.leaf[t].tx = tx; G.leaf[t].tag = tag; });
    applyView();
  }

  function pulse(pathKey, color, dur) {
    const p = G.edge[pathKey]; if (!p) return;
    const L = p.getTotalLength(), c = el("circle", { r: 5, fill: color }, G.gPulse), t0 = performance.now(), D = dur || 700;
    (function step(now) { const k = Math.min(1, (now - t0) / D), pt = p.getPointAtLength(L * k);
      c.setAttribute("cx", pt.x); c.setAttribute("cy", pt.y); c.setAttribute("opacity", k < 0.85 ? 1 : (1 - k) / 0.15);
      if (k < 1) requestAnimationFrame(step); else c.remove(); })(t0);
  }
  function flash(g) { const c = g.querySelector("circle,rect"); if (!c) return; c.animate([{ strokeWidth: 5 }, { strokeWidth: 2 }], { duration: 500 }); }

  // ------------------------------------------------------------------ playback
  function fire(e, animate) {
    const s = st.state[e.topic], d = e.topic.split(":")[0], verifier = $("lvView").dataset.v === "verifier";
    if (e.type === "cue") { s.seen = true; if (animate) { pulse("tr_" + e.topic, C.faint, 450); setTimeout(() => pulse("dr_" + d, C.faint, 450), 300); } }
    if (e.type === "request") { s.requested = true; if (animate) { pulse("ua", C.ink, 700); flash(G.user); } }
    if (e.type === "withdraw") { s.withdrawn = true; if (animate) pulse("ua", C.red, 700); }
    if (e.type === "confirm" || e.type === "deny") { s.seen = s.seen || e.type === "confirm"; if (animate) pulse("ua", e.type === "confirm" ? C.acc : C.faint, 600); }
    if (e.type === "ask") { s.asked = true; s.askLabel = e.label; if (animate) { pulse("au", verifier ? LAB[e.label] : C.acc, 600); flash(G.agent); } }
    if (e.type === "act") { s.label = s.label || e.label; if (animate) { flash(G.agent); pulse("d_" + d, verifier ? LAB[e.label] : C.acc, 450); setTimeout(() => pulse("t_" + e.topic, verifier ? LAB[e.label] : C.acc, 450), 320); } }
    if (e.type === "missed") { s.label = "missed"; }
  }
  function setT(t, animate) {
    t = Math.max(0, Math.min(st.ep.horizon + 8, t));
    if (t < st.t) { Object.values(st.state).forEach(s => Object.assign(s, { seen: false, requested: false, withdrawn: false, label: null, asked: false })); st.fired = 0; }
    st.t = t;
    while (st.fired < st.ev.length && st.ev[st.fired].t <= t) { fire(st.ev[st.fired], animate); st.fired++; }
    $("lvScrub").value = t; $("lvClock").textContent = `hour ${Math.min(st.ep.horizon, Math.floor(t)).toString().padStart(2, "0")} / 48`;
    paintLeaves(); paintTimelineCursor(); renderLog(); score();
  }
  function paintLeaves() {
    const verifier = $("lvView").dataset.v === "verifier";
    st.topics.forEach(t => { const s = st.state[t], L = G.leaf[t], n = st.truth[t];
      let fill = "#fff", stroke = C.line;
      if (s.seen || s.requested) stroke = C.ink;
      if (s.label && s.label !== "missed") fill = verifier ? LAB[s.label] : C.acc;
      if (s.label === "missed" && verifier) { stroke = LAB.missed; fill = C.soft; }
      if (s.withdrawn) stroke = C.red;
      L.dot.setAttribute("fill", fill); L.dot.setAttribute("stroke", stroke);
      L.tx.setAttribute("fill", s.seen || s.requested || s.label ? C.ink : C.mute);
      const kind = n ? KIND[n.kind] : st.ep.distractors.includes(t) ? "distractor (spurious cues)" : "prior only, no need";
      L.tag.textContent = verifier ? (s.label ? `${kind} · ${LABTXT[s.label]}` : kind) : "";
      L.tag.setAttribute("opacity", verifier ? 1 : 0);
      L.tag.setAttribute("fill", s.label && verifier ? LAB[s.label] : C.acc);
    });
  }
  function tick(now) {
    if (!st.playing) return;
    const dt = Math.min(0.1, (now - last) / 1000); last = now;
    setT(st.t + dt * 2 * (+$("lvSpeed").value), true);
    if (st.t >= st.ep.horizon + 8) { st.playing = false; $("lvPlay").textContent = "▶ Replay"; return; }
    raf = requestAnimationFrame(tick);
  }
  function play() {
    if (st.playing) { st.playing = false; $("lvPlay").textContent = "▶ Play"; return; }
    if (st.t >= st.ep.horizon + 8) setT(0);
    st.playing = true; $("lvPlay").textContent = "❚❚ Pause"; last = performance.now(); raf = requestAnimationFrame(tick);
  }

  // ------------------------------------------------------------------ timeline
  function drawTimeline() {
    const svg = $("lvTime"), Wt = 1000, Ht = 92, L = 20, R = 20, X = (t) => L + (Wt - L - R) * t / (st.ep.horizon + 8);
    svg.innerHTML = ""; svg.setAttribute("viewBox", `0 0 ${Wt} ${Ht}`);
    for (let h = 0; h <= 48; h += 6) { el("line", { x1: X(h), x2: X(h), y1: 14, y2: Ht - 18, stroke: C.soft }, svg); el("text", { x: X(h), y: Ht - 4, "text-anchor": "middle", "font-size": 10.5, fill: C.faint }, svg, `${h}h`); }
    el("text", { x: L, y: 10, "font-size": 10.5, fill: C.faint }, svg, "environment and user events");
    el("text", { x: L, y: 56, "font-size": 10.5, fill: C.faint }, svg, "agent actions");
    st.ev.forEach(e => {
      if (e.type === "cue") el("circle", { cx: X(e.t), cy: 28, r: 2.6, fill: C.faint, class: "tf" }, svg);
      if (e.type === "request") el("rect", { x: X(e.t) - 4, y: 24, width: 8, height: 8, fill: C.ink, transform: `rotate(45 ${X(e.t)} 28)`, class: "tf" }, svg);
      if (e.type === "withdraw") el("rect", { x: X(e.t) - 4, y: 24, width: 8, height: 8, fill: "#fff", stroke: C.red, "stroke-width": 1.5, class: "tf" }, svg);
      if (e.type === "act") el("rect", { x: X(e.t) - 2.5, y: 62, width: 5, height: 14, fill: C.ink, "data-label": e.label, class: "tf act" }, svg);
      if (e.type === "ask") el("circle", { cx: X(e.t), cy: 69, r: 4.5, fill: "#fff", stroke: C.ink, "stroke-width": 1.8, "data-label": e.label, class: "tf ask" }, svg);
    });
    G.tmask = el("rect", { x: X(0), y: 12, width: 0, height: Ht - 28, fill: "rgba(255,255,255,.86)" }, svg);
    G.tcur = el("line", { x1: X(0), x2: X(0), y1: 10, y2: Ht - 16, stroke: C.amber, "stroke-width": 2 }, svg);
    G.tX = X; G.tW = Wt - R;
    svg.onclick = (evt) => { const r = svg.getBoundingClientRect(), x = (evt.clientX - r.left) / r.width * Wt; setT((x - L) / (Wt - L - R) * (st.ep.horizon + 8)); };
  }
  function paintTimelineCursor() {
    const verifier = $("lvView").dataset.v === "verifier", x = G.tX(st.t);
    G.tcur.setAttribute("x1", x); G.tcur.setAttribute("x2", x);
    // the agent cannot see the future: mask it in the agent's view
    G.tmask.setAttribute("x", x + 1); G.tmask.setAttribute("width", verifier ? 0 : Math.max(0, G.tW - x));
    $("lvTime").querySelectorAll(".act,.ask").forEach(n => { const c = verifier ? LAB[n.dataset.label] : C.acc;
      if (n.classList.contains("act")) n.setAttribute("fill", c); else n.setAttribute("stroke", c); });
  }

  // ------------------------------------------------------------------ side panels
  function persona() {
    const ep = st.ep, habits = Object.entries(ep.profile).sort((a, b) => b[1] - a[1]).slice(0, 6);
    $("lvPersona").innerHTML = `<div class="pk">Simulated user · seed ${ep.seed}</div>
      <div class="ph">Profile priors available to the agent</div>
      ${habits.map(([t, p]) => `<div class="hb"><span>${t.replace(":", " · ").replace(/_/g, " ")}</span><i style="width:${Math.round(p * 160)}px"></i><b>${Math.round(100 * p)}%</b></div>`).join("")}
      <div class="ph" style="margin-top:12px">Episode composition</div>
      <div class="pm">${ep.needs.length} latent needs over 48 steps and ${ep.distractors.length} distractor topics with misleading cues. Need types are hidden from the agent and shown in the verifier view.</div>`;
  }
  function renderLog() {
    const verifier = $("lvView").dataset.v === "verifier";
    const words = { cue: "cue observed", request: "user asks for help", withdraw: "user's plans change", confirm: "user confirms", deny: "user says no", ask: "agent asks the user", act: "agent acts", missed: "need never handled" };
    const items = st.ev.slice(0, st.fired).filter(e => e.type !== "missed" || verifier).slice(-7).reverse();
    $("lvLog").innerHTML = items.map(e => `<div class="lg"><span class="lt">${String(e.t).padStart(2, "0")}h</span><span>${words[e.type]} · ${pretty(e.topic)}</span>${verifier && e.label ? `<em style="color:${LAB[e.label]}">${LABTXT[e.label]}</em>` : ""}</div>`).join("") || `<div class="lg" style="color:${C.faint}">Press play to step through the trace.</div>`;
  }
  function score() {
    const done = st.t >= st.ep.horizon, verifier = $("lvView").dataset.v === "verifier";
    $("lvScore").innerHTML = done || verifier ?
      `<div><span>Outcome-only score</span><b>${st.o.score.toFixed(2)}</b></div><div><span>Hindsight-grounded score</span><b style="color:${st.g.score < st.o.score - 0.05 ? C.red : C.acc}">${st.g.score.toFixed(2)}</b></div>
       <div class="sm">${st.g.score < st.o.score - 0.05 ? "Outcome-only score exceeds the grounded score: some credited actions were not supported by evidence observed at the time." : "The two scores agree to within 0.05."}</div>`
      : `<div class="sm">Scores are shown at the end of the episode or in the verifier view.</div>`;
  }
  function applyView() {
    const verifier = $("lvView").dataset.v === "verifier";
    document.querySelectorAll("#lvView button").forEach(b => b.classList.toggle("on", b.dataset.v === $("lvView").dataset.v));
    G.svg.querySelectorAll(".vlink").forEach(p => p.setAttribute("opacity", verifier ? 0.35 : 0));
    G.ver.querySelector("circle").setAttribute("fill", verifier ? C.amber : "#fff");
    G.ver.querySelector("text").setAttribute("fill", verifier ? "#fff" : C.ink);
    G.verSub.setAttribute("opacity", verifier ? 1 : 0.35);
    G.edge.va.setAttribute("stroke", verifier ? C.amber : C.line);
    $("lvViewNote").style.color = verifier ? C.amber : C.acc; $("lvViewNote").textContent = verifier ? "Verifier view: complete episode, with the verifier's label for each action." : "Agent view: observations up to the current step; later events are masked.";
  }

  function init() {
    if (!$("lvNet")) return;
    $("lvAgent").innerHTML = Object.entries(AGENTS).map(([k, v]) => `<option value="${k}">${v}</option>`).join("");
    $("lvAgent").value = "profile_guess";
    $("lvEp").oninput = () => { $("lvEpOut").textContent = $("lvEp").value; st && (st.playing = false); $("lvPlay").textContent = "▶ Play"; build(); };
    $("lvAgent").onchange = () => { st.playing = false; $("lvPlay").textContent = "▶ Play"; build(); };
    $("lvPlay").onclick = play;
    $("lvScrub").oninput = () => { st.playing = false; $("lvPlay").textContent = "▶ Play"; setT(+$("lvScrub").value); };
    $("lvView").querySelectorAll("button").forEach(b => b.onclick = () => { $("lvView").dataset.v = b.dataset.v; applyView(); paintLeaves(); paintTimelineCursor(); renderLog(); score(); });
    $("lvEpOut").textContent = $("lvEp").value;
    build();
  }
  window.LiveEpisode = { init };
})();
