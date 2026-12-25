/* ==========================================================================
   第 8 章：模型学习与规划 — v2.1 分步引导与离线 KaTeX 交互动画课
   严格对齐 Slides v2.1 Academic Blue 视觉语言与全课统一数学记号
   涵盖：6×9 近道迷宫 Dyna-Q / Dyna-Q+ · MCTS 四阶段逐步展开 · 定理 8.1 与 08T03 交换奖励反例
   ========================================================================== */
(function () {
  "use strict";

  /* ==================== 通用确定性随机数与 UI 同步工具 ==================== */
  function clampVal(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  function richLines(parent, S, {
    x, y, w, lineH = 26, lines = [], fontSize = 13.0, weight = 700,
    color = S.P.ink, align = "left", lineHeight = 1.32
  }) {
    const g = S.el("g");
    lines.forEach((ln, idx) => {
      const isObj = typeof ln === "object" && ln !== null;
      S.richText(g, {
        x, y: y + idx * lineH, w, h: lineH + 4,
        text: isObj ? ln.text : ln,
        fontSize: isObj && ln.fontSize ? ln.fontSize : fontSize,
        weight: isObj && ln.weight ? ln.weight : weight,
        color: isObj && ln.color ? ln.color : color,
        align: isObj && ln.align ? ln.align : align,
        lineHeight
      });
    });
    parent.appendChild(g);
    return g;
  }

  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) >>> 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function syncDockSlider(sliderIdx, value, formatted) {
    try {
      if (typeof document === "undefined") return;
      const dock = document.getElementById("rlm-dock");
      if (!dock || !dock.querySelectorAll) return;
      const ranges = dock.querySelectorAll('input[type="range"]');
      const inp = ranges[sliderIdx];
      if (!inp) return;
      inp.value = String(value);
      const wrap = inp.parentElement;
      const valEl = wrap && wrap.querySelector ? wrap.querySelector(".rlm-ctrl-val") : null;
      if (valEl) valEl.textContent = formatted !== undefined ? formatted : String(value);
    } catch (_) {}
  }

  function syncDockToggle(groupIdx, optionIdx) {
    try {
      if (typeof document === "undefined") return;
      const dock = document.getElementById("rlm-dock");
      if (!dock || !dock.querySelectorAll) return;
      const groups = dock.querySelectorAll(".rlm-seg-group");
      const seg = groups[groupIdx];
      if (!seg || !seg.querySelectorAll) return;
      const btns = seg.querySelectorAll(".rlm-seg-btn");
      btns.forEach((b, i) => {
        if (b.classList) b.classList.toggle("active", i === optionIdx);
      });
    } catch (_) {}
  }

  function mathPill(parent, S, {
    x, y, w = 180, h = 28, text, tex,
    color = S.P.brand, bg = S.P.pale, border,
    fontSize = 13, weight = 700, anchor = "middle", dashed = false, opacity = 1
  }) {
    const rx0 = anchor === "start" ? x : anchor === "end" ? x - w : x - w / 2;
    const ry0 = y - h / 2;
    const g = S.el("g", { opacity });
    g.appendChild(S.el("rect", {
      x: rx0, y: ry0, width: w, height: h, rx: h / 2,
      fill: bg, stroke: border || color, "stroke-opacity": 0.45,
      "stroke-width": 1.3, "stroke-dasharray": dashed ? "5 3" : undefined
    }));
    const fo = S.el("foreignObject", {
      x: rx0 + 5, y: ry0, width: Math.max(12, w - 10), height: h
    });
    const div = document.createElementNS
      ? document.createElementNS("http://www.w3.org/1999/xhtml", "div")
      : document.createElement("div");
    div.setAttribute("class", "rlm-fo-math");
    div.setAttribute(
      "style",
      `width:100%;height:100%;display:flex;align-items:center;justify-content:center;` +
      `font-size:${fontSize}px;font-weight:${weight};color:${color};white-space:nowrap;overflow:visible;`
    );
    div.innerHTML = tex !== undefined ? S.renderTeX(tex, false) : S.renderInlineTeX(text || "");
    fo.appendChild(div);
    g.appendChild(fo);
    parent.appendChild(g);
    return g;
  }

  function drawSpotlightFrame(parent, S, { x, y, w, h, color, rx = 12, opacity = 0.72 }) {
    parent.appendChild(S.el("rect", {
      x, y, width: w, height: h, rx,
      fill: "none", stroke: color, "stroke-width": 2.2,
      "stroke-dasharray": "7 5", opacity
    }));
  }

  /* ==========================================================================
     节拍 1 仿真引擎：6×9 近道迷宫（Sutton & Barto 经典布局）
     START = (5, 3)，GOAL = (0, 8)，障碍行 r = 3：
       封堵态：c = 1..8 为墙（仅左侧 (3,0) 通行，最短 16 步）
       开启态：(3,8) 打通（右侧直上近道仅 10 步）
     ========================================================================== */
  const MAZE_R = 6;
  const MAZE_C = 9;
  const MAZE_N = MAZE_R * MAZE_C;
  const MAZE_START = 5 * MAZE_C + 3; // (5, 3)
  const MAZE_GOAL = 0 * MAZE_C + 8;  // (0, 8)
  const GATE_CELL = 3 * MAZE_C + 8;  // (3, 8) 可点击近道闸门
  const DR = [-1, 0, 1, 0];
  const DC = [0, 1, 0, -1];
  const ACT_ARROW = ["↑", "→", "↓", "←"];
  const DYNA_T_TOTAL = 4000;
  const DYNA_T_CHG = 1000;

  const SHORTCUT_ROUTE = [
    [5, 3], [5, 4], [5, 5], [5, 6], [5, 7], [5, 8],
    [4, 8], [3, 8], [2, 8], [1, 8], [0, 8]
  ];
  const LONG_ROUTE = [
    [5, 3], [5, 2], [5, 1], [5, 0], [4, 0], [3, 0], [2, 0], [1, 0], [0, 0],
    [0, 1], [0, 2], [0, 3], [0, 4], [0, 5], [0, 6], [0, 7], [0, 8]
  ];

  const DYNA_CACHE = new Map();

  function getMazeWalls(shortcutOpen) {
    const w = new Set();
    const maxC = shortcutOpen ? 7 : 8;
    for (let c = 1; c <= maxC; c++) w.add(3 * MAZE_C + c);
    return w;
  }

  function stepMazeEnv(s, a, walls) {
    const r = Math.floor(s / MAZE_C);
    const c = s % MAZE_C;
    const nr = Math.max(0, Math.min(MAZE_R - 1, r + DR[a]));
    const nc = Math.max(0, Math.min(MAZE_C - 1, c + DC[a]));
    let ns = nr * MAZE_C + nc;
    if (walls.has(ns)) ns = s;
    const done = ns === MAZE_GOAL;
    return { ns, rew: done ? 1 : 0, done };
  }

  function pickGreedy(qRow, rng) {
    let best = -Infinity;
    for (let a = 0; a < 4; a++) if (qRow[a] > best) best = qRow[a];
    const ties = [];
    for (let a = 0; a < 4; a++) if (qRow[a] >= best - 1e-12) ties.push(a);
    return ties[Math.floor(rng() * ties.length)];
  }

  function runSingleShortcutMaze(nPlan, kappa, shortcutOpen, seed) {
    const ALPHA = 0.7;
    const GAMMA = 0.95;
    const EPS = 0.02;

    const rng = mulberry32(seed);
    const Q = Array.from({ length: MAZE_N }, () => [0, 0, 0, 0]);
    const mNext = Array.from({ length: MAZE_N }, () => [0, 0, 0, 0]);
    const mRew = Array.from({ length: MAZE_N }, () => [0, 0, 0, 0]);
    const lastV = Array.from({ length: MAZE_N }, () => [0, 0, 0, 0]);
    const vis = new Uint8Array(MAZE_N);
    const visList = [];
    const seen = Array.from({ length: MAZE_N }, () => [0, 0, 0, 0]);
    const pairList = [];

    const wallsBefore = getMazeWalls(false);
    const wallsAfter = getMazeWalls(shortcutOpen);

    let s = MAZE_START;
    let cumRew = 0;
    let discAt = null;
    let epLen = 0;
    const lateEpLens = [];
    const curve = [[0, 0]];

    for (let step = 1; step <= DYNA_T_TOTAL; step++) {
      const walls = step > DYNA_T_CHG ? wallsAfter : wallsBefore;
      if (!vis[s]) {
        vis[s] = 1;
        visList.push(s);
        for (let a0 = 0; a0 < 4; a0++) {
          mNext[s][a0] = s;
          mRew[s][a0] = 0;
          lastV[s][a0] = 0;
        }
      }

      const a = rng() < EPS ? Math.floor(rng() * 4) : pickGreedy(Q[s], rng);
      const res = stepMazeEnv(s, a, walls);
      epLen += 1;

      if (step > DYNA_T_CHG && shortcutOpen && discAt === null && res.ns === GATE_CELL) {
        discAt = step;
      }

      // 1. 直接强化学习更新
      const mxN = res.done ? 0 : Math.max(Q[res.ns][0], Q[res.ns][1], Q[res.ns][2], Q[res.ns][3]);
      Q[s][a] += ALPHA * (res.rew + GAMMA * mxN - Q[s][a]);

      // 2. 更新内部确定性模型与时间戳
      mNext[s][a] = res.ns;
      mRew[s][a] = res.rew;
      lastV[s][a] = step;
      if (!seen[s][a]) {
        seen[s][a] = 1;
        pairList.push([s, a]);
      }

      // 3. n 步内部模型规划回放
      for (let k = 0; k < nPlan; k++) {
        let ps, pa;
        if (kappa > 0) {
          ps = visList[Math.floor(rng() * visList.length)];
          pa = Math.floor(rng() * 4);
        } else {
          const pr = pairList[Math.floor(rng() * pairList.length)];
          ps = pr[0];
          pa = pr[1];
        }
        const pns = mNext[ps][pa];
        const tau = Math.max(0, step - lastV[ps][pa]);
        const bonus = kappa > 0 ? kappa * Math.sqrt(tau) : 0;
        const pMax = pns === MAZE_GOAL ? 0 : Math.max(Q[pns][0], Q[pns][1], Q[pns][2], Q[pns][3]);
        Q[ps][pa] += ALPHA * (mRew[ps][pa] + bonus + GAMMA * pMax - Q[ps][pa]);
      }

      cumRew += res.rew;
      if (res.done) {
        if (step > DYNA_T_TOTAL - 1000) lateEpLens.push(epLen);
        epLen = 0;
        s = MAZE_START;
      } else {
        s = res.ns;
      }

      if (step % 50 === 0) curve.push([step, cumRew]);
    }

    const avgLateLen = lateEpLens.length
      ? lateEpLens.reduce((a, b) => a + b, 0) / lateEpLens.length
      : (epLen || 45);

    const vTable = new Float64Array(MAZE_N);
    const piTable = new Int8Array(MAZE_N).fill(-1);
    const staleMap = new Float64Array(MAZE_N);
    for (let st = 0; st < MAZE_N; st++) {
      let mx = 0, ba = -1, maxDt = 0;
      for (let a = 0; a < 4; a++) {
        if (Q[st][a] > mx) { mx = Q[st][a]; ba = a; }
        const dt = DYNA_T_TOTAL - lastV[st][a];
        if (dt > maxDt) maxDt = dt;
      }
      vTable[st] = mx;
      piTable[st] = mx > 0.02 ? ba : -1;
      staleMap[st] = Math.sqrt(maxDt);
    }

    return { curve, finalRew: cumRew, discAt, avgLateLen, vTable, piTable, staleMap };
  }

  function simulateShortcutComparison(nPlan, kappa, shortcutOpen) {
    const key = `${nPlan}_${kappa.toFixed(4)}_${shortcutOpen ? 1 : 0}`;
    if (DYNA_CACHE.has(key)) return DYNA_CACHE.get(key);

    const SEEDS = 5;
    const runsNoPlan = [];
    const runsDynaQ = [];
    const runsDynaPlus = [];

    for (let sd = 0; sd < SEEDS; sd++) {
      const s0 = 8101 + sd * 131;
      runsNoPlan.push(runSingleShortcutMaze(0, 0, shortcutOpen, s0));
      runsDynaQ.push(runSingleShortcutMaze(nPlan, 0, shortcutOpen, s0));
      runsDynaPlus.push(runSingleShortcutMaze(nPlan, kappa, shortcutOpen, s0));
    }

    const avgCurve = (runs) => {
      const len = runs[0].curve.length;
      const out = [];
      for (let i = 0; i < len; i++) {
        let sum = 0;
        for (let r = 0; r < runs.length; r++) sum += runs[r].curve[i][1];
        out.push([runs[0].curve[i][0], sum / runs.length]);
      }
      return out;
    };
    const avgOf = (runs, fn) => runs.reduce((acc, r) => acc + fn(r), 0) / runs.length;
    const avgDisc = (runs) => {
      const hits = runs.filter(r => r.discAt !== null).map(r => r.discAt);
      if (!hits.length) return null;
      return Math.round(hits.reduce((a, b) => a + b, 0) / hits.length);
    };

    const res = {
      noPlan: {
        points: avgCurve(runsNoPlan),
        finalRew: avgOf(runsNoPlan, r => r.finalRew),
        avgSteps: avgOf(runsNoPlan, r => r.avgLateLen)
      },
      dynaQ: {
        points: avgCurve(runsDynaQ),
        finalRew: avgOf(runsDynaQ, r => r.finalRew),
        avgSteps: avgOf(runsDynaQ, r => r.avgLateLen),
        discAt: avgDisc(runsDynaQ),
        hitRate: runsDynaQ.filter(r => r.discAt !== null).length / SEEDS,
        vTable: runsDynaQ[0].vTable,
        piTable: runsDynaQ[0].piTable
      },
      dynaPlus: {
        points: avgCurve(runsDynaPlus),
        finalRew: avgOf(runsDynaPlus, r => r.finalRew),
        avgSteps: avgOf(runsDynaPlus, r => r.avgLateLen),
        discAt: avgDisc(runsDynaPlus),
        hitRate: runsDynaPlus.filter(r => r.discAt !== null).length / SEEDS,
        vTable: runsDynaPlus[0].vTable,
        piTable: runsDynaPlus[0].piTable,
        staleMap: runsDynaPlus[0].staleMap
      }
    };

    DYNA_CACHE.set(key, res);
    return res;
  }

  /* 节拍 1 实时缓动智能体状态（展示单步真实移动 + n 步琥珀色内部规划回放） */
  function createBeat1Sim(p) {
    const rng = mulberry32(8801);
    const Q = Array.from({ length: MAZE_N }, () => [0, 0, 0, 0]);
    const visited = new Set([MAZE_START]);
    const modelPairs = [];
    const seenPair = new Set();

    // 预热基础价值梯度（沿左侧 16 步旧路），使首帧热力图与箭头立即可读
    const seedPath = LONG_ROUTE;
    for (let i = 0; i < seedPath.length - 1; i++) {
      const [r0, c0] = seedPath[i];
      const [r1, c1] = seedPath[i + 1];
      const s = r0 * MAZE_C + c0;
      const ns = r1 * MAZE_C + c1;
      let a = 0;
      for (let k = 0; k < 4; k++) if (r0 + DR[k] === r1 && c0 + DC[k] === c1) a = k;
      const distToGoal = seedPath.length - 1 - i;
      Q[s][a] = Math.pow(0.92, distToGoal - 1) * 0.85;
      visited.add(s);
      const pk = `${s}_${a}`;
      if (!seenPair.has(pk)) {
        seenPair.add(pk);
        modelPairs.push([s, a, ns, ns === MAZE_GOAL ? 1 : 0]);
      }
    }

    return {
      rng,
      Q,
      visited,
      modelPairs,
      seenPair,
      realSteps: 14,
      planUpdates: 14 * Math.max(0, p.nPlan),
      routeIdx: 3,
      prevPos: LONG_ROUTE[2],
      currPos: LONG_ROUTE[3],
      moveT: 1.0,
      stepTimer: 0,
      flashes: [], // { r, c, alpha, age, order }
      curveCursor: 0.72,
      gateFlash: 0,
      lastRouteMode: p.shortcut === "open" ? "shortcut" : "long"
    };
  }

  function advanceBeat1OneStep(sim, p) {
    const isOpen = p.shortcut === "open";
    const activeRoute = (isOpen && p.kappa > 0) ? SHORTCUT_ROUTE : LONG_ROUTE;
    const routeMode = (isOpen && p.kappa > 0) ? "shortcut" : "long";
    if (sim.lastRouteMode !== routeMode) {
      sim.routeIdx = 0;
      sim.lastRouteMode = routeMode;
    }

    const curIdx = sim.routeIdx % (activeRoute.length - 1);
    const nxtIdx = (curIdx + 1) % activeRoute.length;
    sim.prevPos = activeRoute[curIdx];
    sim.currPos = activeRoute[nxtIdx];
    sim.routeIdx = nxtIdx === activeRoute.length - 1 ? 0 : nxtIdx;
    sim.moveT = 0;
    sim.realSteps += 1;

    // 同步推进 n 步内部规划回放闪烁
    const nPlan = Math.max(0, p.nPlan);
    sim.planUpdates += nPlan;

    // 如果进入近道模式，平滑更新近道格子上的 Q 值
    const sFrom = sim.prevPos[0] * MAZE_C + sim.prevPos[1];
    const sTo = sim.currPos[0] * MAZE_C + sim.currPos[1];
    let act = 0;
    for (let k = 0; k < 4; k++) {
      if (sim.prevPos[0] + DR[k] === sim.currPos[0] && sim.prevPos[1] + DC[k] === sim.currPos[1]) act = k;
    }
    const maxN = sTo === MAZE_GOAL ? 0 : Math.max(...sim.Q[sTo]);
    const rew = sTo === MAZE_GOAL ? 1 : 0;
    sim.Q[sFrom][act] += 0.55 * (rew + 0.95 * maxN - sim.Q[sFrom][act]);
    sim.visited.add(sFrom);
    sim.visited.add(sTo);

    // 挑选最多 7 个可见琥珀色内部规划回放格
    const visArr = Array.from(sim.visited).filter(st => st !== MAZE_GOAL);
    const flashCount = Math.min(7, nPlan);
    sim.flashes = [];
    for (let k = 0; k < flashCount; k++) {
      let pickS;
      if (isOpen && p.kappa > 0 && k < 3) {
        const scCell = SHORTCUT_ROUTE[Math.min(SHORTCUT_ROUTE.length - 2, 5 + (sim.realSteps + k) % 5)];
        pickS = scCell[0] * MAZE_C + scCell[1];
      } else {
        pickS = visArr[Math.floor(sim.rng() * visArr.length)];
      }
      const rr = Math.floor(pickS / MAZE_C);
      const cc = pickS % MAZE_C;
      // 同时在选中的已访格上执行一次真实 Bellman 规划更新
      const walls = getMazeWalls(isOpen);
      let bestA = 0, bestQ = -1;
      for (let a0 = 0; a0 < 4; a0++) {
        const res = stepMazeEnv(pickS, a0, walls);
        const qCand = res.rew + 0.95 * (res.done ? 0 : Math.max(...sim.Q[res.ns]));
        if (qCand > bestQ) { bestQ = qCand; bestA = a0; }
      }
      sim.Q[pickS][bestA] += 0.35 * (bestQ - sim.Q[pickS][bestA]);
      sim.flashes.push({
        r: rr,
        c: cc,
        delay: k * 0.085,
        life: 0,
        order: k + 1
      });
    }
  }

  /* ==========================================================================
     节拍 2 仿真引擎：蒙特卡洛树搜索（MCTS）四阶段活树推演
     ========================================================================== */
  const MCTS_LAYOUT = {
    r:    { x: 468, y: 244, depth: 0, tex: "s_0",     edgeTex: "",    mean: 0.62, children: ["r0", "r1", "r2"] },
    r0:   { x: 188, y: 368, depth: 1, tex: "s_1",     edgeTex: "a_1", mean: 0.42, children: ["r00", "r01"] },
    r1:   { x: 468, y: 368, depth: 1, tex: "s_2",     edgeTex: "a_2", mean: 0.78, children: ["r10", "r11"] },
    r2:   { x: 748, y: 368, depth: 1, tex: "s_3",     edgeTex: "a_3", mean: 0.54, children: ["r20", "r21"] },
    r00:  { x: 118, y: 492, depth: 2, tex: "s_{11}",  edgeTex: "b_1", mean: 0.36, children: ["r000", "r001"] },
    r01:  { x: 258, y: 492, depth: 2, tex: "s_{12}",  edgeTex: "b_2", mean: 0.48, children: ["r010", "r011"] },
    r10:  { x: 398, y: 492, depth: 2, tex: "s_{21}",  edgeTex: "b_1", mean: 0.87, children: ["r100", "r101"] },
    r11:  { x: 538, y: 492, depth: 2, tex: "s_{22}",  edgeTex: "b_2", mean: 0.59, children: ["r110", "r111"] },
    r20:  { x: 678, y: 492, depth: 2, tex: "s_{31}",  edgeTex: "b_1", mean: 0.58, children: ["r200", "r201"] },
    r21:  { x: 818, y: 492, depth: 2, tex: "s_{32}",  edgeTex: "b_2", mean: 0.47, children: ["r210", "r211"] },
    r000: { x: 84,  y: 612, depth: 3, tex: "l_1",     edgeTex: "c_1", mean: 0.32, children: [] },
    r001: { x: 152, y: 612, depth: 3, tex: "l_2",     edgeTex: "c_2", mean: 0.41, children: [] },
    r010: { x: 224, y: 612, depth: 3, tex: "l_3",     edgeTex: "c_1", mean: 0.46, children: [] },
    r011: { x: 292, y: 612, depth: 3, tex: "l_4",     edgeTex: "c_2", mean: 0.50, children: [] },
    r100: { x: 364, y: 612, depth: 3, tex: "l_5",     edgeTex: "c_1", mean: 0.91, children: [] },
    r101: { x: 432, y: 612, depth: 3, tex: "l_6",     edgeTex: "c_2", mean: 0.82, children: [] },
    r110: { x: 504, y: 612, depth: 3, tex: "l_7",     edgeTex: "c_1", mean: 0.62, children: [] },
    r111: { x: 572, y: 612, depth: 3, tex: "l_8",     edgeTex: "c_2", mean: 0.54, children: [] },
    r200: { x: 644, y: 612, depth: 3, tex: "l_9",     edgeTex: "c_1", mean: 0.61, children: [] },
    r201: { x: 712, y: 612, depth: 3, tex: "l_{10}",  edgeTex: "c_2", mean: 0.52, children: [] },
    r210: { x: 784, y: 612, depth: 3, tex: "l_{11}",  edgeTex: "c_1", mean: 0.49, children: [] },
    r211: { x: 852, y: 612, depth: 3, tex: "l_{12}",  edgeTex: "c_2", mean: 0.44, children: [] }
  };

  // 前 6 轮的精心校准推演分，使早期 a_3 略占优势、随后 UCB1 选中 a_2 并经扩展回传完成最优臂重排
  const SCRIPTED_ROLLOUTS = {
    r0: [0.41],
    r1: [0.60],
    r2: [0.69],
    r20: [0.55],
    r10: [0.89],
    r100: [0.92]
  };

  function createMctsState(warmupIters, cVal) {
    const sim = {
      rng: mulberry32(82026),
      nodes: {
        r: { id: "r", parent: null, N: 0, Q: 0, expanded: [] }
      },
      totalIters: 0,
      usedScript: {},
      phase: 3,         // 0=选择, 1=扩展, 2=模拟, 3=回传
      phaseT: 1.0,
      autoTimer: 0,
      pending: null,    // 当前正在展示四阶段演化的单轮记录
      lastCompleted: null,
      autoRun: true,
      guidedMode: null
    };
    const wCount = warmupIters || 0;
    for (let i = 0; i < wCount; i++) {
      commitMctsIteration(sim, cVal || 1.1);
    }
    return sim;
  }

  function ucbBreakdown(parentN, childNode, cVal) {
    if (!childNode || childNode.N === 0) {
      return { q: 0, bonus: Infinity, ucb: Infinity, n: 0 };
    }
    const lnN = Math.log(Math.max(1, parentN));
    const bonus = cVal * Math.sqrt(lnN / childNode.N);
    return { q: childNode.Q, bonus, ucb: childNode.Q + bonus, n: childNode.N };
  }

  function sampleRolloutScore(sim, nodeId) {
    const spec = MCTS_LAYOUT[nodeId];
    const scripted = SCRIPTED_ROLLOUTS[nodeId];
    const used = sim.usedScript[nodeId] || 0;
    if (scripted && used < scripted.length) {
      sim.usedScript[nodeId] = used + 1;
      return scripted[used];
    }
    const noise = (sim.rng() + sim.rng() - 1) * 0.14;
    return Math.max(0.08, Math.min(0.98, spec.mean + noise));
  }

  /* 规划下一轮 MCTS 迭代（不立即修改统计量，直到进入回传阶段或立即提交） */
  function planNextMctsIteration(sim, cVal) {
    const path = ["r"];
    const selSteps = [];
    let curId = "r";

    // Phase 1: 选择 — 只要所有子节点都已扩展且存在子节点，按最大 UCB1 向下走
    while (true) {
      const spec = MCTS_LAYOUT[curId];
      const node = sim.nodes[curId];
      if (!spec.children.length) break;
      const unexpanded = spec.children.filter(cid => !sim.nodes[cid]);
      if (unexpanded.length > 0) break;

      let bestId = spec.children[0];
      let bestUcb = -Infinity;
      for (const cid of spec.children) {
        const u = ucbBreakdown(Math.max(1, node.N), sim.nodes[cid], cVal).ucb;
        if (u > bestUcb) {
          bestUcb = u;
          bestId = cid;
        }
      }
      selSteps.push({ from: curId, to: bestId, ucb: bestUcb });
      path.push(bestId);
      curId = bestId;
    }

    // Phase 2: 扩展 — 若当前节点存在未展开子节点，新建第一个未展开子节点
    const curSpec = MCTS_LAYOUT[curId];
    const unexpanded = curSpec.children.filter(cid => !sim.nodes[cid]);
    let expandedId = null;
    if (unexpanded.length > 0) {
      expandedId = unexpanded[0];
      path.push(expandedId);
    }

    const leafId = expandedId || curId;

    // Phase 3: 模拟 — 从 leafId 执行随机推演并得到终局回报 z
    const z = sampleRolloutScore(sim, leafId);
    const leafSpec = MCTS_LAYOUT[leafId];
    const rolloutPts = [
      [leafSpec.x, leafSpec.y + 18],
      [leafSpec.x + (sim.rng() - 0.5) * 40, Math.min(648, leafSpec.y + 44)],
      [leafSpec.x + (sim.rng() - 0.5) * 32, Math.min(678, leafSpec.y + 76)]
    ];

    // 预计算每个沿途节点更新前后的 (N, Q) 供动画展示
    const updates = path.map(nid => {
      const ex = sim.nodes[nid];
      const oldN = ex ? ex.N : 0;
      const oldQ = ex ? ex.Q : 0;
      const newN = oldN + 1;
      const newQ = oldQ + (z - oldQ) / newN;
      return { id: nid, oldN, oldQ, newN, newQ };
    });

    return {
      iterNum: sim.totalIters + 1,
      path,
      selSteps,
      parentOfExpanded: expandedId ? curId : null,
      expandedId,
      leafId,
      z,
      rolloutPts,
      updates,
      appliedExpand: false,
      appliedBackprop: false
    };
  }

  function applyExpandOnly(sim, plan) {
    if (!plan || plan.appliedExpand) return;
    if (plan.expandedId && !sim.nodes[plan.expandedId]) {
      const pId = plan.parentOfExpanded;
      sim.nodes[plan.expandedId] = {
        id: plan.expandedId, parent: pId, N: 0, Q: 0, expanded: []
      };
      if (sim.nodes[pId] && sim.nodes[pId].expanded.indexOf(plan.expandedId) === -1) {
        sim.nodes[pId].expanded.push(plan.expandedId);
      }
    }
    plan.appliedExpand = true;
  }

  function applyBackpropOnly(sim, plan) {
    if (!plan || plan.appliedBackprop) return;
    applyExpandOnly(sim, plan);
    for (const u of plan.updates) {
      const nd = sim.nodes[u.id];
      if (nd) {
        nd.N = u.newN;
        nd.Q = u.newQ;
      }
    }
    sim.totalIters += 1;
    plan.appliedBackprop = true;
    sim.lastCompleted = plan;
  }

  function commitMctsIteration(sim, cVal) {
    if (sim.pending && !sim.pending.appliedBackprop) {
      applyBackpropOnly(sim, sim.pending);
    }
    const plan = planNextMctsIteration(sim, cVal);
    applyBackpropOnly(sim, plan);
    sim.pending = plan;
    sim.phase = 3;
    sim.phaseT = 1.0;
    return plan;
  }

  /* ==========================================================================
     注册第 8 章 v2.1 交互式动画课
     ========================================================================== */
  window.RLMorph.register({
    id: "ch08",
    num: 8,
    title: "模型学习与规划",
    subtitle: "交互式 6×9 近道迷宫中的 Dyna-Q 以算换样与 Dyna-Q+ 时间探索加成、蒙特卡洛树搜索（MCTS）四阶段逐步展开，以及定理 8.1 模型误差二次放大与 08T03 交换奖励反例。",
    takeaway: "内部规划通过每步多轮模拟更新以算换样，加速价值回传；当非平稳环境开启新近道时，Dyna-Q 易滞留旧路，Dyna-Q+ 借助时间探索加成主动复查发现捷径；蒙特卡洛树搜索以选择、扩展、模拟与回传四阶段动态聚焦高潜力分支；定理 8.1 揭示转移概率误差在长折扣视野下按二次倍放大，且 08T03 交换奖励反例证明模型贪心策略的真实迁移损失必须包含策略特定误差或前最大状态-动作误差。",
    tags: ["Dyna-Q / Dyna-Q+", "近道迷宫", "MCTS 四阶段", "定理 8.1", "08T03 反例"],
    footer: "第 8 章 · 模型学习与规划（对齐课程教材第 8 章 Dyna-Q+、MCTS、定理 8.1 与 08T03 反例）",

    beats: [
      /* ======================================================================
         节拍 1：概念 — Dyna-Q 以算换样与近道开启迷宫中的 Dyna-Q+
         ====================================================================== */
      {
        tag: "概念",
        shortTitle: "Dyna-Q 与近道迷宫",
        title: "Dyna-Q 以算换样与近道开启迷宫中的 Dyna-Q+",
        core: "每走 $1$ 步真实交互追加 $n$ 步内部模型规划（$\\mathrm{UTD}=1+n$）；近道开启后，Dyna-Q+ 借 $r+\\kappa\\sqrt{\\tau}$ 主动发现捷径",
        caption: "在 $6\\times 9$ 近道迷宫中观察真实交互、$n$ 步内部规划回放与环境突变后 Dyna-Q 与 Dyna-Q+ 的实时分化。",
        duration: 29.0,
        steps: [
          {
            short: "真实交互与内部模型回放（以算换样）",
            focus: "real_plan",
            duration: 7.0,
            caption: "【步骤 1 · 以算换样】青色圆点每执行 $1$ 步真实环境转移，系统随即在已访状态中抽取 $n=5$ 次琥珀色内部模型回放更新，令每真实步总更新比达到 $\\mathrm{UTD}=1+n=6$。",
            onEnter(sim, p) {
              p.nPlan = 5;
              p.shortcut = "closed";
              syncDockSlider(0, 5, "n = 5");
              syncDockToggle(0, 1);
              if (!sim) return;
              sim.curveCursor = 0.24;
              sim.lastRouteMode = "long";
              advanceBeat1OneStep(sim, p);
            }
          },
          {
            short: "规划步数 $n$ 加速价值回传",
            focus: "plan_speed",
            duration: 7.0,
            caption: "【步骤 2 · 规划加速】对比右侧学习曲线：无规划（$n=0$）只能靠真实足迹逐格回传奖励，而 $n=15$ 的内部规划把终点价值迅速扩散至整个迷宫，大幅缩短到达终点的回合步数。",
            onEnter(sim, p) {
              p.nPlan = 15;
              p.shortcut = "closed";
              syncDockSlider(0, 15, "n = 15");
              syncDockToggle(0, 1);
              if (!sim) return;
              sim.curveCursor = 0.56;
              advanceBeat1OneStep(sim, p);
            }
          },
          {
            short: "环境变化开启近道：Dyna-Q 滞后 vs Dyna-Q+ 发现",
            focus: "shortcut",
            duration: 7.5,
            caption: "【步骤 3 · 近道开启】第 $t=1000$ 步右侧闸门 $(3,8)$ 突然打通，最短路径由 $16$ 步减为 $10$ 步。标准 Dyna-Q 因沿旧路贪心而滞留左侧；Dyna-Q+ 为久未访问的状态-动作对加上 $\\kappa\\sqrt{\\tau}$，主动复查并切入高斜率近道。",
            onEnter(sim, p) {
              p.nPlan = 15;
              p.kappa = 0.0010;
              p.shortcut = "open";
              syncDockSlider(0, 15, "n = 15");
              syncDockSlider(1, 0.0010, "0.0010");
              syncDockToggle(0, 0);
              if (!sim) return;
              sim.curveCursor = 1.0;
              sim.gateFlash = 1.0;
              sim.routeIdx = 3;
              advanceBeat1OneStep(sim, p);
            }
          },
          {
            short: "自由点击开关近道与调节规划步数 $n$",
            focus: "free",
            duration: 7.5,
            caption: "【步骤 4 · 自由探索】直接点击迷宫右侧高亮格 $(3,8)$ 实时开关近道闸门，或拖动下方规划步数 $n$ 与探索系数 $\\kappa$，观察内部回放脉冲与右侧三条累计奖励曲线的同步演化。",
            onEnter(sim, p) {
              if (!sim) return;
              sim.curveCursor = 1.0;
              p.shortcut = "open";
              syncDockToggle(0, 0);
            }
          }
        ],
        controls: [
          { id: "nPlan", type: "slider", label: "规划步数 $n$", min: 0, max: 30, step: 5, default: 5, format: v => "n = " + v },
          { id: "kappa", type: "slider", label: "探索系数 $\\kappa$", min: 0.0000, max: 0.0020, step: 0.0002, default: 0.0010, format: v => v.toFixed(4) },
          {
            id: "shortcut",
            type: "toggle",
            label: "右侧近道 $(3,8)$",
            options: [
              { value: "open", label: "近道开启" },
              { value: "closed", label: "近道封堵" }
            ],
            default: "open"
          },
          {
            id: "stepBtn",
            type: "button",
            label: "单步交互 + $n$ 步规划",
            tone: "teal",
            onClick(p, sim) {
              if (sim) advanceBeat1OneStep(sim, p);
            }
          },
          {
            id: "resetBtn",
            type: "button",
            label: "↺ 重置",
            onClick(_p, _sim, actions) { actions.reset(); }
          }
        ],
        sim: {
          init(p) {
            return createBeat1Sim(p);
          },
          onParamChange(sim, id, p) {
            if (!sim) return;
            if (id === "shortcut") sim.gateFlash = 1.0;
            advanceBeat1OneStep(sim, p);
          },
          step(sim, dt, p, stepCtx) {
            if (!sim) return;
            const sc = stepCtx || {};
            // 柔和移动插值（约 2.5 倍慢速，清晰可读）
            sim.moveT = Math.min(1, sim.moveT + dt * 1.45);
            sim.gateFlash = Math.max(0, sim.gateFlash - dt * 0.7);
            sim.stepTimer += dt;
            for (const fl of sim.flashes) fl.life += dt;

            if (sim.stepTimer >= 1.15) {
              sim.stepTimer = 0;
              advanceBeat1OneStep(sim, p);
            }

            // 曲线推进游标与步骤节奏平滑同步
            const targetCur = sc.stepFocus === "real_plan"
              ? 0.16 + 0.14 * (sc.stepT || 0)
              : sc.stepFocus === "plan_speed"
                ? 0.30 + 0.30 * (sc.stepT || 0)
                : sc.stepFocus === "shortcut"
                  ? 0.36 + 0.64 * Math.min(1, (sc.stepT || 0) * 1.15)
                  : 1.0;
            sim.curveCursor += (targetCur - sim.curveCursor) * Math.min(1, dt * 3.5);
          }
        },
        render(g, _t, p, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const sim = ctx.sim || createBeat1Sim(p);
          const isOpen = p.shortcut === "open";
          const comp = simulateShortcutComparison(p.nPlan, p.kappa, isOpen);
          const stepFocus = ctx.stepFocus || "free";
          const hKey = ctx.hoverKey || null;
          const walls = getMazeWalls(isOpen);

          /* ---------- 左侧开放舞台：6×9 交互式近道迷宫 (x: 52..810, y: 156..756) ---------- */
          S.richText(g, {
            x: 52, y: 158, w: 430, h: 32,
            text: "$6\\times 9$ 近道迷宫：真实交互与内部规划回放",
            fontSize: 17.5, weight: 800, color: P.navy, align: "left", lineHeight: 1.2
          });

          const statusText = isOpen
            ? "右侧 $(3,8)$ 已通 · 点击格可封堵"
            : "右侧 $(3,8)$ 封堵 · 点击格开近道";
          mathPill(g, S, {
            x: 804, y: 172, w: 266, h: 27, anchor: "end",
            text: statusText,
            color: isOpen ? P.green : P.gold,
            bg: isOpen ? P.greenPale : P.goldPale,
            fontSize: 12.6
          });

          // 步骤聚焦提示条
          const focusBanner = stepFocus === "real_plan"
            ? `观察焦点：每 $1$ 步真实移动触发 $${p.nPlan}$ 步琥珀色模型回放，更新比 $\\mathrm{UTD}=1+${p.nPlan}=${1 + p.nPlan}$`
            : stepFocus === "plan_speed"
              ? `观察焦点：增大规划步数 $n=${p.nPlan}$ 令终点价值迅速回传，大幅超越无规划 $n=0$`
              : stepFocus === "shortcut"
                ? "观察焦点：$(3,8)$ 开启后，红虚线 Dyna-Q 滞留 $16$ 步旧路，青实线 Dyna-Q+ 发现 $10$ 步近道"
                : "点击迷宫高亮闸门 $(3,8)$ 直接开关近道，并调节规划步数 $n$ 与探索系数 $\\kappa$";
          const bannerCol = stepFocus === "shortcut" ? P.teal : (stepFocus === "real_plan" ? P.gold : P.brand);
          const bannerBg = stepFocus === "shortcut" ? P.tealPale : (stepFocus === "real_plan" ? P.goldPale : P.pale);
          S.richText(g, {
            x: 52, y: 196, w: 752, h: 34,
            text: focusBanner, fontSize: 13.5, weight: 700, color: bannerCol,
            align: "center", lineHeight: 1.35, bg: bannerBg, border: bannerCol, rx: 8, pad: 5
          });

          // 绘制 6×9 网格（居中于左栏开放舞台）
          const gx = 92;
          const gy = 246;
          const cs = 74;
          const vDisplay = (isOpen && p.kappa > 0) ? comp.dynaPlus.vTable : comp.dynaQ.vTable;
          const piDisplay = (isOpen && p.kappa > 0) ? comp.dynaPlus.piTable : comp.dynaQ.piTable;
          const maxStale = Math.max(1, ...comp.dynaPlus.staleMap);

          // 网格轻柔外框
          g.appendChild(S.el("rect", {
            x: gx - 4, y: gy - 4, width: MAZE_C * cs + 8, height: MAZE_R * cs + 8,
            rx: 10, fill: "#F8FAFC", stroke: "#CBD5E1", "stroke-width": 1.5
          }));

          for (let r = 0; r < MAZE_R; r++) {
            for (let c = 0; c < MAZE_C; c++) {
              const st = r * MAZE_C + c;
              const cx = gx + c * cs;
              const cy = gy + r * cs;
              const isWall = walls.has(st);
              const isGate = st === GATE_CELL;

              let fill = P.white;
              if (isWall) {
                fill = isGate ? "#475569" : "#334155";
              } else if (st === MAZE_START) {
                fill = P.pale;
              } else if (st === MAZE_GOAL) {
                fill = P.goldPale;
              } else {
                const vNorm = S.clamp(vDisplay[st], 0, 1);
                if (vNorm > 0.03) {
                  fill = `rgba(30,64,175,${(0.06 + vNorm * 0.28).toFixed(2)})`;
                }
                // 在近道开启且 κ > 0 时，靠近右侧久未访问区显现淡琥珀色探索引力
                if (isOpen && p.kappa > 0 && c >= 6 && r >= 2) {
                  const staleRatio = S.clamp(comp.dynaPlus.staleMap[st] / maxStale, 0, 1);
                  fill = `rgba(217,119,6,${(0.08 + staleRatio * 0.22).toFixed(2)})`;
                }
              }

              const cellGroup = S.el("g");
              cellGroup.appendChild(S.el("rect", {
                x: cx, y: cy, width: cs, height: cs,
                fill,
                stroke: isGate ? (isOpen ? P.green : P.goldLight) : "#CBD5E1",
                "stroke-width": isGate ? 3.2 : 1.1,
                "stroke-dasharray": isGate ? "6 3" : undefined
              }));

              if (st === MAZE_START) {
                S.mathLabel(cellGroup, {
                  x: cx + cs / 2, y: cy + cs / 2 - 4, tex: "S",
                  size: 20, color: P.brand, w: 40, h: 28
                });
                S.richText(cellGroup, {
                  x: cx + 4, y: cy + cs - 22, w: cs - 8, h: 18,
                  text: "起点", fontSize: 11, weight: 700, color: P.brand, align: "center", lineHeight: 1.2
                });
              } else if (st === MAZE_GOAL) {
                S.mathLabel(cellGroup, {
                  x: cx + cs / 2, y: cy + cs / 2 - 4, tex: "G",
                  size: 20, color: P.gold, w: 40, h: 28
                });
                S.richText(cellGroup, {
                  x: cx + 4, y: cy + cs - 22, w: cs - 8, h: 18,
                  text: "$r=+1$", fontSize: 11, weight: 700, color: P.gold, align: "center", lineHeight: 1.2
                });
              } else if (isGate) {
                // 可点击近道开关格 (3, 8)
                const pulseAlpha = 0.16 + 0.14 * Math.sin((ctx.time || 0) * 3.0);
                cellGroup.appendChild(S.el("rect", {
                  x: cx + 4, y: cy + 4, width: cs - 8, height: cs - 8, rx: 6,
                  fill: isOpen ? P.greenLight : P.goldLight,
                  "fill-opacity": (pulseAlpha + sim.gateFlash * 0.25).toFixed(2)
                }));
                richLines(cellGroup, S, {
                  x: cx + 2, y: cy + 16, w: cs - 4, lineH: 20,
                  lines: isOpen ? ["近道开", "点此封堵"] : ["近道墙", "点此开启"],
                  fontSize: 11.8, weight: 800, color: isOpen ? P.green : P.white,
                  align: "center", lineHeight: 1.2
                });
                S.clickable(cellGroup, () => {
                  p.shortcut = p.shortcut === "open" ? "closed" : "open";
                  syncDockToggle(0, p.shortcut === "open" ? 0 : 1);
                  sim.gateFlash = 1.0;
                  advanceBeat1OneStep(sim, p);
                  if (ctx.rerender) ctx.rerender();
                });
              } else if (!isWall) {
                // 柔和显示贪心策略方向小箭头
                const act = piDisplay[st];
                if (act >= 0 && vDisplay[st] > 0.08) {
                  cellGroup.appendChild(S.el("text", {
                    x: cx + cs / 2, y: cy + cs * 0.56,
                    fill: P.brand, "font-size": 17, "font-weight": 700,
                    "text-anchor": "middle", opacity: 0.42
                  }, ACT_ARROW[act]));
                }
              }

              g.appendChild(cellGroup);
            }
          }

          // 叠加旧路（红虚线，16 步）与近道（青实线，10 步）路径对照
          const drawGridRoute = (coords, color, dashed, offX, offY, opacity) => {
            const d = coords.map((rc, i) => {
              const px = gx + (rc[1] + 0.5) * cs + offX;
              const py = gy + (rc[0] + 0.5) * cs + offY;
              return `${i === 0 ? "M" : "L"} ${px.toFixed(1)} ${py.toFixed(1)}`;
            }).join(" ");
            g.appendChild(S.el("path", {
              d, fill: "none", stroke: color, "stroke-width": dashed ? 3.2 : 4.0,
              "stroke-dasharray": dashed ? "8 6" : undefined,
              "stroke-linecap": "round", "stroke-linejoin": "round", opacity
            }));
          };

          if (isOpen) {
            drawGridRoute(LONG_ROUTE, P.red, true, -4, 4, stepFocus === "shortcut" ? 0.85 : 0.62);
            if (p.kappa > 0) {
              drawGridRoute(SHORTCUT_ROUTE, P.teal, false, 4, -4, 0.92);
            }
          } else {
            drawGridRoute(LONG_ROUTE, P.brand, true, 0, 0, 0.55);
          }

          // 内部规划琥珀色回放脉冲（显示每 1 真实步后执行的 n 步内部模型更新）
          const flashList = ctx.isThumbnail
            ? [
                { r: 1, c: 8, delay: 0, life: 0.32, order: 1 },
                { r: 2, c: 8, delay: 0, life: 0.35, order: 2 },
                { r: 4, c: 8, delay: 0, life: 0.38, order: 3 },
                { r: 5, c: 6, delay: 0, life: 0.40, order: 4 },
                { r: 0, c: 6, delay: 0, life: 0.42, order: 5 }
              ]
            : sim.flashes;
          const highlightPlan = hKey === "utd" || hKey === "bonus" || stepFocus === "real_plan";
          for (const fl of flashList) {
            const tRel = fl.life - fl.delay;
            if (tRel < 0 || tRel > 0.95) continue;
            const env = Math.sin(Math.PI * S.clamp(tRel / 0.95, 0, 1));
            const fx = gx + (fl.c + 0.5) * cs;
            const fy = gy + (fl.r + 0.5) * cs;
            g.appendChild(S.el("rect", {
              x: gx + fl.c * cs + 5, y: gy + fl.r * cs + 5,
              width: cs - 10, height: cs - 10, rx: 7,
              fill: P.goldLight,
              "fill-opacity": ((highlightPlan ? 0.36 : 0.24) * env).toFixed(2),
              stroke: P.gold, "stroke-width": 2.1,
              "stroke-opacity": (0.85 * env).toFixed(2)
            }));
            g.appendChild(S.el("circle", {
              cx: fx, cy: fy, r: 9,
              fill: P.gold, opacity: (0.9 * env).toFixed(2)
            }));
            g.appendChild(S.el("text", {
              x: fx, y: fy + 4, fill: P.white, "font-size": 11, "font-weight": 800,
              "text-anchor": "middle", opacity: (0.95 * env).toFixed(2)
            }, String(fl.order)));
          }

          // 缓动智能体圆点（青色，代表真实环境交互）
          const mv = ctx.isThumbnail ? 0.65 : S.easeInOut(sim.moveT);
          const agR = S.lerp(sim.prevPos[0], sim.currPos[0], mv);
          const agC = S.lerp(sim.prevPos[1], sim.currPos[1], mv);
          const ax = gx + (agC + 0.5) * cs;
          const ay = gy + (agR + 0.5) * cs;
          g.appendChild(S.el("circle", { cx: ax, cy: ay, r: 22, fill: "url(#glow-teal)" }));
          g.appendChild(S.el("circle", {
            cx: ax, cy: ay, r: 13.5, fill: P.teal, stroke: P.white, "stroke-width": 3,
            filter: "url(#rlm-shadow)"
          }));

          // 迷宫底部紧凑图例与实时 UTD 计数带 (y: 702..754)
          g.appendChild(S.el("rect", {
            x: 92, y: 702, width: 666, height: 50, rx: 9,
            fill: "#F8FAFC", stroke: "#E2E8F0", "stroke-width": 1.2
          }));
          // 青色智能体图例 + 琥珀色规划更新图例 + UTD 读数
          g.appendChild(S.el("circle", { cx: 112, cy: 727, r: 6.5, fill: P.teal }));
          S.richText(g, {
            x: 124, y: 715, w: 148, h: 24,
            text: `真实步 $t=${sim.realSteps}$`, fontSize: 13.2, weight: 700, color: P.teal
          });
          g.appendChild(S.el("rect", { x: 280, y: 720, width: 13, height: 13, rx: 3, fill: P.goldLight, stroke: P.gold, "stroke-width": 1.4 }));
          S.richText(g, {
            x: 300, y: 715, w: 196, h: 24,
            text: `内部回放 $${sim.planUpdates}$ 次`, fontSize: 13.2, weight: 700, color: P.gold
          });
          mathPill(g, S, {
            x: 746, y: 727, w: 214, h: 28, anchor: "end",
            tex: `\\mathrm{UTD} = 1 + n = ${1 + p.nPlan}`,
            color: P.brand, bg: P.pale, fontSize: 13.2
          });

          // 优雅竖向分隔线
          g.appendChild(S.el("line", {
            x1: 828, y1: 162, x2: 828, y2: 752, stroke: "#E2E8F0", "stroke-width": 1.3
          }));

          /* ---------- 右侧开放舞台：累计奖励曲线与每回合步数对比 (x: 850..1552) ---------- */
          S.richText(g, {
            x: 850, y: 158, w: 460, h: 32,
            text: "累计奖励曲线：无规划 vs Dyna-Q vs Dyna-Q+",
            fontSize: 17.5, weight: 800, color: P.navy, align: "left", lineHeight: 1.2
          });
          mathPill(g, S, {
            x: 1552, y: 172, w: 210, h: 27, anchor: "end",
            tex: `n=${p.nPlan},\\; \\kappa=${p.kappa.toFixed(4)}`,
            color: P.teal, bg: P.tealPale, fontSize: 12.6
          });

          // 绘制干净的纯 KaTeX 学术蓝折线图 (x: 850..1552, y: 196..522)
          const px0 = 918, py0 = 236, pw = 614, ph = 236;
          const yMaxPlot = Math.max(
            120,
            Math.ceil(Math.max(comp.dynaPlus.finalRew, comp.dynaQ.finalRew, 180) * 1.16 / 50) * 50
          );
          const sxPlot = v => px0 + (v / DYNA_T_TOTAL) * pw;
          const syPlot = v => py0 + ph - S.clamp(v / yMaxPlot, 0, 1) * ph;

          g.appendChild(S.el("rect", {
            x: 850, y: 196, width: 702, height: 326, rx: 10,
            fill: P.white, stroke: "#E2E8F0", "stroke-width": 1.3
          }));

          // 顶部单行无遮挡水平图例（100% KaTeX）
          const legItems = [
            { x: 966, color: P.teal, dashed: false, text: "Dyna-Q+（$\\kappa\\sqrt{\\tau}$）" },
            { x: 1172, color: P.red, dashed: true, text: `Dyna-Q（$n=${p.nPlan}$）` },
            { x: 1368, color: P.subtle, dashed: true, text: "无规划（$n=0$）" }
          ];
          legItems.forEach(it => {
            g.appendChild(S.el("line", {
              x1: it.x, y1: 214, x2: it.x + 24, y2: 214,
              stroke: it.color, "stroke-width": 3, "stroke-dasharray": it.dashed ? "5 3" : undefined
            }));
            S.richText(g, {
              x: it.x + 30, y: 203, w: 170, h: 24,
              text: it.text, fontSize: 12.4, weight: 700, color: P.ink
            });
          });

          // 水平网格与 Y 轴刻度
          for (let i = 0; i <= 4; i++) {
            const yv = (yMaxPlot * i) / 4;
            const yy = syPlot(yv);
            g.appendChild(S.el("line", {
              x1: px0, y1: yy, x2: px0 + pw, y2: yy,
              stroke: i === 0 ? P.slate : "#EDF2F7", "stroke-width": i === 0 ? 1.6 : 1
            }));
            g.appendChild(S.el("text", {
              x: px0 - 10, y: yy + 4.5, fill: P.subtle, "font-size": 12.5,
              "font-weight": 600, "text-anchor": "end", "font-family": "ui-monospace, Menlo, monospace"
            }, String(Math.round(yv))));
          }
          // X 轴刻度
          [0, 1000, 2000, 3000, 4000].forEach(xv => {
            const xx = sxPlot(xv);
            g.appendChild(S.el("line", {
              x1: xx, y1: py0, x2: xx, y2: py0 + ph, stroke: "#F1F5F9", "stroke-width": 1
            }));
            g.appendChild(S.el("text", {
              x: xx, y: py0 + ph + 18, fill: P.subtle, "font-size": 12.5,
              "font-weight": 600, "text-anchor": "middle", "font-family": "ui-monospace, Menlo, monospace"
            }, String(xv)));
          });
          // 坐标轴线
          g.appendChild(S.el("line", { x1: px0, y1: py0, x2: px0, y2: py0 + ph, stroke: P.slate, "stroke-width": 1.6 }));
          S.richText(g, {
            x: px0 + pw / 2 - 110, y: py0 + ph + 24, w: 220, h: 24,
            text: "真实环境交互步数 $t$", fontSize: 13, weight: 700, color: P.muted, align: "center"
          });
          S.richText(g, {
            x: 856, y: 202, w: 120, h: 24,
            text: "累计奖励", fontSize: 12.5, weight: 700, color: P.muted, align: "left"
          });

          // 环境突变竖线 t = 1000
          const chgX = sxPlot(DYNA_T_CHG);
          if (isOpen) {
            g.appendChild(S.el("rect", {
              x: chgX, y: py0, width: px0 + pw - chgX, height: ph,
              fill: P.teal, "fill-opacity": 0.035
            }));
          }
          g.appendChild(S.el("line", {
            x1: chgX, y1: py0, x2: chgX, y2: py0 + ph,
            stroke: isOpen ? P.gold : "#CBD5E1", "stroke-width": 1.8, "stroke-dasharray": "6 4"
          }));
          S.richText(g, {
            x: chgX + 6, y: py0 + 4, w: 176, h: 24,
            text: isOpen ? "$t=1000$ 开启近道" : "$t=1000$ 保持封堵",
            fontSize: 12.2, weight: 700, color: isOpen ? P.gold : P.subtle
          });

          // 三条实测曲线（按 sim.curveCursor 平滑展开）
          const cursorFrac = ctx.isThumbnail ? 1.0 : S.clamp(sim.curveCursor, 0.08, 1.0);
          const drawSeries = (pts, color, width, dashed, opacity) => {
            const maxI = Math.max(1, Math.floor((pts.length - 1) * cursorFrac));
            const sub = pts.slice(0, maxI + 1);
            const d = sub.map((pt, idx) => `${idx === 0 ? "M" : "L"} ${sxPlot(pt[0]).toFixed(1)} ${syPlot(pt[1]).toFixed(1)}`).join(" ");
            g.appendChild(S.el("path", {
              d, fill: "none", stroke: color, "stroke-width": width,
              "stroke-dasharray": dashed ? "7 5" : undefined,
              "stroke-linecap": "round", "stroke-linejoin": "round", opacity
            }));
            const last = sub[sub.length - 1];
            g.appendChild(S.el("circle", {
              cx: sxPlot(last[0]), cy: syPlot(last[1]), r: 4.5, fill: color, opacity
            }));
          };

          drawSeries(comp.noPlan.points, P.subtle, 2.4, true, 0.85);
          drawSeries(comp.dynaQ.points, P.red, 3.0, true, 0.92);
          drawSeries(comp.dynaPlus.points, P.teal, 3.6, false, 1.0);

          if (stepFocus === "shortcut") {
            drawSpotlightFrame(g, S, { x: chgX - 4, y: py0 - 4, w: px0 + pw - chgX + 8, h: ph + 8, color: P.teal, rx: 8 });
          }

          /* ---------- 右下：每回合步数与累计回报对照条 (y: 540..752) ---------- */
          g.appendChild(S.el("rect", {
            x: 850, y: 538, width: 702, height: 214, rx: 10,
            fill: "#F8FAFC", stroke: "#E2E8F0", "stroke-width": 1.3
          }));
          S.richText(g, {
            x: 868, y: 550, w: 666, h: 26,
            text: isOpen
              ? "末期单回合平均步数与累计奖励对比（旧路 $16$ 步 vs 近道 $10$ 步）"
              : "当前近道封堵：增加规划步数 $n$ 显著缩短收敛期回合步数（最优 $16$ 步）",
            fontSize: 14.2, weight: 800, color: P.navy
          });

          const rows = [
            {
              label: "Dyna-Q+",
              rew: comp.dynaPlus.finalRew,
              steps: comp.dynaPlus.avgSteps,
              color: P.teal,
              note: isOpen && comp.dynaPlus.discAt
                ? `第 $${comp.dynaPlus.discAt}$ 步发现近道`
                : (p.kappa === 0 ? "$\\kappa=0$ 退化为 Dyna-Q" : "稳态沿当前最短路")
            },
            {
              label: `Dyna-Q ($n=${p.nPlan}$)`,
              rew: comp.dynaQ.finalRew,
              steps: comp.dynaQ.avgSteps,
              color: P.red,
              note: p.nPlan === 0
                ? "当前 $n=0$，退化为纯无规划学习"
                : (isOpen
                    ? `发现率 $${Math.round(comp.dynaQ.hitRate * 100)}\\%$，易滞留旧路`
                    : "快速收敛至 $16$ 步旧路")
            },
            {
              label: "无规划 ($n=0$)",
              rew: comp.noPlan.finalRew,
              steps: comp.noPlan.avgSteps,
              color: P.subtle,
              note: "无模型回放，价值传播缓慢"
            }
          ];

          const maxRewBar = Math.max(120, comp.dynaPlus.finalRew, comp.dynaQ.finalRew) * 1.08;
          rows.forEach((rw, idx) => {
            const ry = 590 + idx * 50;
            S.richText(g, {
              x: 868, y: ry + 2, w: 148, h: 26,
              text: rw.label, fontSize: 13.5, weight: 800, color: rw.color
            });
            // 累计奖励进度条
            const bx = 1022, bw = 224;
            g.appendChild(S.el("rect", { x: bx, y: ry + 5, width: bw, height: 18, rx: 5, fill: "#E2E8F0" }));
            g.appendChild(S.el("rect", {
              x: bx, y: ry + 5, width: Math.max(4, (rw.rew / maxRewBar) * bw), height: 18, rx: 5, fill: rw.color
            }));
            S.richText(g, {
              x: bx + bw + 10, y: ry + 2, w: 286, h: 26,
              text: `回报 $${rw.rew.toFixed(0)}$ · 约 $${rw.steps.toFixed(1)}$ 步/回合`,
              fontSize: 13.0, weight: 700, color: P.ink
            });
            S.richText(g, {
              x: 1022, y: ry + 26, w: 506, h: 20,
              text: rw.note, fontSize: 12.0, weight: 600, color: P.muted
            });
          });

          /* ---------- 底部联动公式带 (y: 774..834, 100% KaTeX) ---------- */
          S.linkedEq(g, {
            x: 52, y: 774, w: 1500, h: 60, fontSize: 17.5, ctx,
            tokens: [
              { tex: "Q(s,a) \\leftarrow Q(s,a) + \\alpha\\Bigl[", color: P.navy, w: 286 },
              { tex: "r + \\kappa\\sqrt{\\tau(s,a)}", key: "bonus", color: P.gold, bg: P.goldPale, w: 178 },
              { tex: "+ \\gamma\\max_{a'} Q(s',a') - Q(s,a)\\Bigr]", color: P.navy, w: 320 },
              { tex: "\\qquad", w: 24 },
              { tex: `\\mathrm{UTD} = 1 + n = ${1 + p.nPlan}`, key: "utd", color: P.brand, bg: P.pale, w: 178 }
            ]
          });
        }
      },

      /* ======================================================================
         节拍 2：算法 — 蒙特卡洛树搜索（MCTS）四阶段逐步展开
         ====================================================================== */
      {
        tag: "算法",
        shortTitle: "MCTS 四阶段展开",
        title: "蒙特卡洛树搜索（MCTS）四阶段逐步展开与 $\\mathrm{UCB1}$",
        core: "每轮迭代依次执行选择、扩展、模拟与回传，将有限计算集中投入高潜力分支并动态重排最优根动作",
        caption: "观察搜索树从根节点 $s_0$ 逐轮生长，以品牌蓝（选择）、青绿（扩展）、琥珀（模拟）与翠绿（回传）区分四个阶段。",
        duration: 28.5,
        steps: [
          {
            short: "阶段 1 选择：按 UCB1 向下遍历",
            focus: "select",
            duration: 7.0,
            caption: "【阶段 1 · 选择】树已预展开 $4$ 轮：尽管分支 $a_3$ 当前均值略高，但 $a_2$ 访问更少、探索加成 $c\\sqrt{\\ln N / N(s_0,a)}$ 更高，按 $\\mathrm{UCB1}$ 选中蓝路径 $s_0 \\to s_2$。",
            onEnter(sim, p) {
              const fresh = createMctsState(4, p.c);
              Object.assign(sim, fresh);
              sim.guidedMode = "select";
              sim.autoRun = false;
              sim.pending = planNextMctsIteration(sim, p.c);
              sim.phase = 0;
              sim.phaseT = 0;
            }
          },
          {
            short: "阶段 2–3 扩展新节点并随机推演",
            focus: "expand_sim",
            duration: 7.0,
            caption: "【阶段 2–3 · 扩展与模拟】在 $s_2$ 下方新建青绿色叶节点 $s_{21}$，随后从 $s_{21}$ 沿琥珀色虚线执行随机模拟推演至终局，获得高分回报 $z=0.89$。",
            onEnter(sim, p) {
              const fresh = createMctsState(4, p.c);
              Object.assign(sim, fresh);
              sim.guidedMode = "expand_sim";
              sim.autoRun = false;
              sim.pending = planNextMctsIteration(sim, p.c);
              applyExpandOnly(sim, sim.pending);
              sim.phase = 1;
              sim.phaseT = 0;
            }
          },
          {
            short: "阶段 4 回传统计量并重排最优臂",
            focus: "backprop",
            duration: 7.0,
            caption: "【阶段 4 · 回传】沿绿色箭头自底向上依次更新 $N\\leftarrow N+1$ 与 $Q\\leftarrow Q+(z-Q)/N$；分支 $a_2$ 的均值跃升至首位，完成根动作最优排序翻转。",
            onEnter(sim, p) {
              const fresh = createMctsState(4, p.c);
              Object.assign(sim, fresh);
              sim.guidedMode = "backprop";
              sim.autoRun = false;
              const plan = planNextMctsIteration(sim, p.c);
              applyBackpropOnly(sim, plan);
              sim.pending = plan;
              sim.phase = 3;
              sim.phaseT = 0;
            }
          },
          {
            short: "自由调节探索系数 $c$ 与手动展开树",
            focus: "free",
            duration: 7.5,
            caption: "【自由探索】拖动探索系数 $c$ 观察右侧利用项 $Q$ 与探索项 $c\\sqrt{\\ln N/n}$ 的比重变化，点击“单轮展开”“展开 10 轮”或“重置搜索树”观察非对称树生长。",
            onEnter(sim) {
              if (!sim) return;
              sim.guidedMode = null;
              sim.autoRun = true;
              sim.autoTimer = 0;
            }
          }
        ],
        controls: [
          { id: "c", type: "slider", label: "探索系数 $c$", min: 0.20, max: 2.50, step: 0.10, default: 1.10, format: v => v.toFixed(2) },
          {
            id: "oneIter",
            type: "button",
            label: "单轮展开",
            tone: "teal",
            onClick(p, sim) {
              if (!sim) return;
              sim.guidedMode = null;
              sim.autoRun = false;
              commitMctsIteration(sim, p.c);
            }
          },
          {
            id: "tenIters",
            type: "button",
            label: "展开 10 轮",
            tone: "brand",
            onClick(p, sim) {
              if (!sim) return;
              sim.guidedMode = null;
              sim.autoRun = false;
              for (let k = 0; k < 10; k++) commitMctsIteration(sim, p.c);
            }
          },
          {
            id: "resetTree",
            type: "button",
            label: "重置搜索树",
            onClick(p, sim) {
              if (!sim) return;
              const fresh = createMctsState(0, p.c);
              Object.assign(sim, fresh);
              sim.guidedMode = null;
              sim.autoRun = false;
            }
          }
        ],
        sim: {
          init(p) {
            return createMctsState(5, p.c);
          },
          onParamChange(_sim, _id, _p) {},
          step(sim, dt, p, stepCtx) {
            if (!sim) return;
            const sc = stepCtx || {};
            if (sim.guidedMode === "select") {
              sim.phase = 0;
              sim.phaseT = Math.min(1, (sc.stepT || 0) * 1.4);
              return;
            }
            if (sim.guidedMode === "expand_sim") {
              const st = sc.stepT || 0;
              if (st < 0.42) {
                sim.phase = 1;
                sim.phaseT = st / 0.42;
              } else {
                sim.phase = 2;
                sim.phaseT = (st - 0.42) / 0.58;
              }
              return;
            }
            if (sim.guidedMode === "backprop") {
              sim.phase = 3;
              sim.phaseT = Math.min(1, (sc.stepT || 0) * 1.5);
              return;
            }

            // 自由模式：平静地每约 4.6 秒完成一轮完整的四阶段展开（受节点数上限节制，保持画面整洁）
            if (!sim.autoRun) {
              sim.phaseT = Math.min(1, sim.phaseT + dt * 0.8);
              return;
            }
            if (sim.totalIters >= 32) {
              sim.phaseT = 1.0;
              return;
            }
            sim.autoTimer += dt;
            const phaseDur = 1.15;
            if (!sim.pending || (sim.pending.appliedBackprop && sim.autoTimer >= phaseDur)) {
              sim.pending = planNextMctsIteration(sim, p.c);
              sim.phase = 0;
              sim.phaseT = 0;
              sim.autoTimer = 0;
            } else {
              const pIdx = Math.min(3, Math.floor(sim.autoTimer / phaseDur));
              sim.phase = pIdx;
              sim.phaseT = (sim.autoTimer - pIdx * phaseDur) / phaseDur;
              if (pIdx >= 1 && !sim.pending.appliedExpand) applyExpandOnly(sim, sim.pending);
              if (pIdx >= 3 && !sim.pending.appliedBackprop) {
                applyBackpropOnly(sim, sim.pending);
                sim.autoTimer = 0;
              }
            }
          }
        },
        render(g, _t, p, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const sim = ctx.sim || createMctsState(7, p.c);
          const plan = sim.pending || sim.lastCompleted;
          const phase = ctx.isThumbnail ? 3 : sim.phase;
          const hKey = ctx.hoverKey || null;

          const PHASE_META = [
            { name: "① 选择", color: P.brand, bg: P.pale },
            { name: "② 扩展", color: P.teal, bg: P.tealPale },
            { name: "③ 模拟", color: P.gold, bg: P.goldPale },
            { name: "④ 回传", color: P.green, bg: P.greenPale }
          ];

          /* ---------- 左侧开放舞台：活搜索树逐轮展开 (x: 52..888, y: 156..756) ---------- */
          S.richText(g, {
            x: 52, y: 158, w: 460, h: 32,
            text: "蒙特卡洛搜索树 $\\mathcal{T}$ 动态展开视图",
            fontSize: 17.5, weight: 800, color: P.navy, align: "left", lineHeight: 1.2
          });
          mathPill(g, S, {
            x: 882, y: 172, w: 220, h: 27, anchor: "end",
            text: `已完成 $${sim.totalIters}$ 轮 · 节点 $${Object.keys(sim.nodes).length}$`,
            color: PHASE_META[phase].color, bg: PHASE_META[phase].bg, fontSize: 12.6
          });

          // 柔和开放树舞台底板
          g.appendChild(S.el("rect", {
            x: 52, y: 196, width: 830, height: 556, rx: 12,
            fill: "#FAFCFF", stroke: "#E2E8F0", "stroke-width": 1.3
          }));

          // 深度虚线参考带
          const depthLabels = [
            { y: 244, tex: "d=0" },
            { y: 368, tex: "d=1" },
            { y: 492, tex: "d=2" },
            { y: 612, tex: "d=3" }
          ];
          depthLabels.forEach(dl => {
            g.appendChild(S.el("line", {
              x1: 96, y1: dl.y, x2: 868, y2: dl.y,
              stroke: "#EEF2F7", "stroke-width": 1, "stroke-dasharray": "4 5"
            }));
            S.mathLabel(g, {
              x: 74, y: dl.y, tex: dl.tex, size: 11.8, color: P.subtle, w: 38, h: 20
            });
          });

          const pathEdgeSet = new Set();
          if (plan) {
            for (let i = 0; i < plan.path.length - 1; i++) {
              pathEdgeSet.add(`${plan.path[i]}->${plan.path[i + 1]}`);
            }
          }

          // 1) 绘制树边（线宽随访问次数自然加粗，体现选择性聚焦）
          const allNodeIds = Object.keys(sim.nodes);
          for (const nid of allNodeIds) {
            const nd = sim.nodes[nid];
            if (!nd.parent) continue;
            const pSpec = MCTS_LAYOUT[nd.parent];
            const cSpec = MCTS_LAYOUT[nid];
            const eKey = `${nd.parent}->${nid}`;
            const onPath = pathEdgeSet.has(eKey);
            const isNewEdge = plan && plan.expandedId === nid && phase >= 1;

            let strokeCol = "#94A3B8";
            let sw = 1.6 + Math.min(4.2, Math.sqrt(nd.N) * 0.9);
            if (onPath) {
              if (phase === 0) strokeCol = P.brand;
              else if (phase === 1) strokeCol = isNewEdge ? P.teal : P.brand;
              else if (phase === 2) strokeCol = isNewEdge ? P.teal : P.brand;
              else strokeCol = P.green;
              sw = Math.max(sw, 3.6);
            }

            g.appendChild(S.el("line", {
              x1: pSpec.x, y1: pSpec.y, x2: cSpec.x, y2: cSpec.y,
              stroke: strokeCol, "stroke-width": sw, "stroke-linecap": "round",
              opacity: onPath ? 0.96 : 0.72
            }));

            // 回传阶段：沿路径向上绘制翠绿色回传指示箭头
            if (onPath && phase === 3) {
              const frac = ctx.isThumbnail ? 0.55 : S.clamp(sim.phaseT, 0.15, 0.92);
              const bx = S.lerp(cSpec.x, pSpec.x, frac);
              const by = S.lerp(cSpec.y, pSpec.y, frac);
              g.appendChild(S.el("circle", {
                cx: bx, cy: by, r: 5.5, fill: P.green, stroke: P.white, "stroke-width": 1.6
              }));
            }

            // 根动作分支标签 a_1, a_2, a_3
            if (cSpec.depth === 1) {
              const mx = S.lerp(pSpec.x, cSpec.x, 0.45);
              const my = S.lerp(pSpec.y, cSpec.y, 0.45) - 10;
              S.mathLabel(g, {
                x: mx, y: my, tex: cSpec.edgeTex, size: 13.5,
                color: onPath ? strokeCol : P.slate, w: 36, h: 22,
                bg: P.white, border: onPath ? strokeCol : "#CBD5E1", rx: 5
              });
            }
          }

          // 选择阶段尚未建边时，也用淡蓝虚线预告即将选择的边
          if (plan && phase === 0 && plan.expandedId && !sim.nodes[plan.expandedId]) {
            const pSpec = MCTS_LAYOUT[plan.parentOfExpanded];
            const cSpec = MCTS_LAYOUT[plan.expandedId];
            g.appendChild(S.el("line", {
              x1: pSpec.x, y1: pSpec.y, x2: cSpec.x, y2: cSpec.y,
              stroke: P.teal, "stroke-width": 2.2, "stroke-dasharray": "6 5", opacity: 0.6
            }));
          }

          // 2) 绘制模拟阶段琥珀色随机推演虚线轨迹与终局分数 z
          if (plan && phase >= 2 && plan.rolloutPts) {
            const pts = plan.rolloutPts;
            const dRoll = `M ${pts[0][0].toFixed(1)} ${pts[0][1].toFixed(1)} Q ${(pts[0][0] + 22).toFixed(1)} ${((pts[0][1] + pts[1][1]) / 2).toFixed(1)} ${pts[1][0].toFixed(1)} ${pts[1][1].toFixed(1)} T ${pts[2][0].toFixed(1)} ${pts[2][1].toFixed(1)}`;
            g.appendChild(S.el("path", {
              d: dRoll, fill: "none", stroke: P.goldLight,
              "stroke-width": phase === 2 ? 3.2 : 2.2,
              "stroke-dasharray": "6 5", "stroke-linecap": "round",
              opacity: phase === 2 ? 0.98 : 0.55
            }));
            const endPt = pts[2];
            mathPill(g, S, {
              x: S.clamp(endPt[0], 130, 810), y: Math.min(698, endPt[1] + 15),
              w: 112, h: 26, anchor: "middle",
              tex: `z = ${plan.z.toFixed(2)}`,
              color: P.gold, bg: P.goldPale, fontSize: 13.0
            });
          }

          // 3) 绘制已展开的所有树节点
          for (const nid of allNodeIds) {
            const nd = sim.nodes[nid];
            const spec = MCTS_LAYOUT[nid];
            const onPath = plan && plan.path.indexOf(nid) >= 0;
            const isExpandedNow = plan && plan.expandedId === nid && phase >= 1;
            const rNode = spec.depth === 0 ? 29 : spec.depth === 1 ? 26 : spec.depth === 2 ? 22 : 18;

            let fill = P.white;
            let stroke = "#64748B";
            let sw = 2.0;

            if (isExpandedNow && phase === 1) {
              fill = P.tealPale; stroke = P.teal; sw = 3.2;
            } else if (onPath) {
              if (phase === 0) { fill = P.pale; stroke = P.brand; sw = 3.2; }
              else if (phase === 2) { fill = P.goldPale; stroke = P.gold; sw = 2.8; }
              else if (phase === 3) { fill = P.greenPale; stroke = P.green; sw = 3.2; }
              else { fill = P.pale; stroke = P.brand; sw = 2.8; }
            } else if (nd.N > 0 && spec.depth === 1) {
              fill = "#F8FAFC"; stroke = P.brandLight; sw = 2.2;
            }

            if (onPath && (phase === 1 && isExpandedNow || phase === 3)) {
              g.appendChild(S.el("circle", {
                cx: spec.x, cy: spec.y, r: rNode + 9,
                fill: phase === 3 ? P.greenLight : P.tealLight, "fill-opacity": 0.18
              }));
            }

            g.appendChild(S.el("circle", {
              cx: spec.x, cy: spec.y, r: rNode,
              fill, stroke, "stroke-width": sw, filter: onPath ? "url(#rlm-shadow)" : undefined
            }));

            // 节点内简洁读数：Q 值（或状态符号）与访问次数 N
            if (nd.N > 0) {
              g.appendChild(S.el("text", {
                x: spec.x, y: spec.y - 1, fill: P.navy,
                "font-size": spec.depth >= 3 ? 11.5 : 13.5, "font-weight": 800,
                "text-anchor": "middle", "font-family": "ui-monospace, Menlo, monospace"
              }, nd.Q.toFixed(2)));
              g.appendChild(S.el("text", {
                x: spec.x, y: spec.y + (spec.depth >= 3 ? 11 : 14), fill: P.muted,
                "font-size": spec.depth >= 3 ? 10 : 11.5, "font-weight": 700,
                "text-anchor": "middle", "font-family": "ui-monospace, Menlo, monospace"
              }, `N=${nd.N}`));
            } else {
              S.mathLabel(g, {
                x: spec.x, y: spec.y, tex: spec.tex,
                size: spec.depth >= 3 ? 12 : 14, color: stroke, w: 42, h: 22
              });
            }

            // 回传阶段显示 +1 更新徽章
            if (onPath && phase === 3 && spec.depth <= 2) {
              g.appendChild(S.el("rect", {
                x: spec.x + rNode - 4, y: spec.y - rNode - 6, width: 32, height: 18, rx: 9,
                fill: P.green
              }));
              g.appendChild(S.el("text", {
                x: spec.x + rNode + 12, y: spec.y - rNode + 7, fill: P.white,
                "font-size": 10.8, "font-weight": 800, "text-anchor": "middle",
                "font-family": "ui-monospace, Menlo, monospace"
              }, "+1"));
            }
          }

          // 若整棵树刚重置为仅根节点，给出友好点击提示
          if (sim.totalIters === 0 && !sim.pending) {
            S.richText(g, {
              x: 200, y: 400, w: 530, h: 48,
              text: "当前仅含根节点 $s_0$。点击下方“单轮展开”或“展开 10 轮”逐步生长搜索树。",
              fontSize: 14.5, weight: 700, color: P.slate, align: "center",
              bg: P.pale, border: P.brand, rx: 10, pad: 10
            });
          }

          // 树底部色标说明 (y: 716..748)
          const legendX = [74, 240, 412, 594];
          const legendDesc = ["① 选择（UCB1）", "② 扩展（新叶）", "③ 模拟（推演 $z$）", "④ 回传（$N,Q$）"];
          PHASE_META.forEach((pm, idx) => {
            g.appendChild(S.el("circle", { cx: legendX[idx], cy: 734, r: 5.5, fill: pm.color }));
            S.richText(g, {
              x: legendX[idx] + 10, y: 722, w: 150, h: 24,
              text: legendDesc[idx], fontSize: 12.2, weight: idx === phase ? 800 : 600,
              color: idx === phase ? pm.color : P.muted
            });
          });

          /* ---------- 右侧开放舞台：四阶段条 + UCB1 分解条 + 实时回传追踪 (x: 906..1552) ---------- */
          S.richText(g, {
            x: 906, y: 158, w: 420, h: 32,
            text: "根节点子动作 $\\mathrm{UCB1}$ 分解与回传追踪",
            fontSize: 17.5, weight: 800, color: P.navy, align: "left", lineHeight: 1.2
          });
          mathPill(g, S, {
            x: 1552, y: 172, w: 128, h: 27, anchor: "end",
            tex: `c = ${p.c.toFixed(2)}`, color: P.brand, bg: P.pale, fontSize: 12.8
          });

          // 4 阶段指示条 (y: 196..234)
          PHASE_META.forEach((pm, idx) => {
            const bx = 906 + idx * 163;
            const active = idx === phase;
            g.appendChild(S.el("rect", {
              x: bx, y: 198, width: 155, height: 34, rx: 8,
              fill: active ? pm.color : pm.bg,
              stroke: pm.color, "stroke-width": active ? 2 : 1.1, "stroke-opacity": active ? 1 : 0.4
            }));
            g.appendChild(S.el("text", {
              x: bx + 77.5, y: 220, fill: active ? P.white : pm.color,
              "font-size": 14, "font-weight": 800, "text-anchor": "middle"
            }, pm.name));
          });

          // 根子动作 UCB1 堆叠分解条（利用 Q + 探索加成 c√(ln N / n)）(y: 250..508)
          g.appendChild(S.el("rect", {
            x: 906, y: 250, width: 646, height: 256, rx: 10,
            fill: P.white, stroke: "#E2E8F0", "stroke-width": 1.3
          }));
          S.richText(g, {
            x: 924, y: 262, w: 380, h: 26,
            text: "利用项 $Q(s_0,a)$ 与探索加成 $c\\sqrt{\\frac{\\ln N}{N(s_0,a)}}$",
            fontSize: 13.8, weight: 800, color: P.navy
          });
          // 图例小块
          g.appendChild(S.el("rect", { x: 1326, y: 268, width: 14, height: 12, rx: 3, fill: P.brand }));
          S.richText(g, { x: 1344, y: 262, w: 66, h: 24, text: "利用 $Q$", fontSize: 12, weight: 700, color: P.brand });
          g.appendChild(S.el("rect", { x: 1418, y: 268, width: 14, height: 12, rx: 3, fill: P.goldLight }));
          S.richText(g, { x: 1436, y: 262, w: 102, h: 24, text: "探索加成", fontSize: 12, weight: 700, color: P.gold });

          const rootN = Math.max(1, sim.nodes.r ? sim.nodes.r.N : 0);
          const rootChildren = ["r0", "r1", "r2"];
          const ucbRows = rootChildren.map((cid, idx) => {
            const nd = sim.nodes[cid];
            const bd = ucbBreakdown(rootN, nd, p.c);
            return { cid, idx, actTex: `a_${idx + 1}`, nd, ...bd };
          });
          let bestUcbVal = -Infinity, bestUcbCid = null;
          let bestVisitN = -1, bestVisitCid = null;
          ucbRows.forEach(r => {
            if (r.ucb > bestUcbVal) { bestUcbVal = r.ucb; bestUcbCid = r.cid; }
            if (r.n > bestVisitN) { bestVisitN = r.n; bestVisitCid = r.cid; }
          });

          const finiteUcbs = ucbRows.filter(r => isFinite(r.ucb)).map(r => r.ucb);
          const barScaleMax = Math.max(2.2, ...finiteUcbs, 1.0) * 1.08;

          ucbRows.forEach((rw, idx) => {
            const ry = 304 + idx * 66;
            const isMaxUcb = rw.cid === bestUcbCid;
            const isMostVis = rw.cid === bestVisitCid && rw.n > 0;

            if (isMaxUcb && phase === 0) {
              g.appendChild(S.el("rect", {
                x: 918, y: ry - 6, width: 622, height: 56, rx: 8,
                fill: P.pale, "fill-opacity": 0.65, stroke: P.brand, "stroke-width": 1.4
              }));
            }

            S.mathLabel(g, {
              x: 946, y: ry + 14, tex: rw.actTex, size: 16.5,
              color: isMaxUcb ? P.brand : P.navy, w: 46, h: 28
            });
            S.richText(g, {
              x: 922, y: ry + 30, w: 66, h: 20,
              text: `$N=${rw.n}$`, fontSize: 12.2, weight: 700, color: P.muted, align: "center"
            });

            const bx = 992, bw = 328, bh = 22;
            g.appendChild(S.el("rect", { x: bx, y: ry + 4, width: bw, height: bh, rx: 6, fill: "#F1F5F9" }));

            if (rw.n === 0) {
              g.appendChild(S.el("rect", {
                x: bx, y: ry + 4, width: bw, height: bh, rx: 6,
                fill: P.goldPale, stroke: P.goldLight, "stroke-width": 1.3, "stroke-dasharray": "5 4"
              }));
              S.richText(g, {
                x: bx, y: ry + 4, w: bw, h: 22,
                text: "尚未访问：$\\mathrm{UCB1} = +\\infty$（优先展开）",
                fontSize: 12.2, weight: 700, color: P.gold, align: "center"
              });
            } else {
              const qW = S.clamp(rw.q / barScaleMax, 0, 1) * bw;
              const bW = S.clamp(rw.bonus / barScaleMax, 0, 1 - rw.q / barScaleMax) * bw;
              g.appendChild(S.el("rect", {
                x: bx, y: ry + 4, width: Math.max(2, qW), height: bh, rx: 5,
                fill: hKey === "exploit" ? P.brand : P.brandLight,
                opacity: hKey === "explore" ? 0.45 : 1
              }));
              g.appendChild(S.el("rect", {
                x: bx + qW, y: ry + 4, width: Math.max(2, bW), height: bh, rx: 4,
                fill: P.goldLight, opacity: hKey === "exploit" ? 0.4 : 0.92
              }));
            }

            // 右侧数值读数
            const valText = rw.n === 0
              ? "$+\\infty$"
              : `$${rw.q.toFixed(2)} + ${rw.bonus.toFixed(2)} = ${rw.ucb.toFixed(2)}$`;
            S.richText(g, {
              x: bx + bw + 12, y: ry + 2, w: 204, h: 24,
              text: valText, fontSize: 13.0, weight: 800, color: isMaxUcb ? P.brand : P.ink
            });
            const badgeStr = isMostVis
              ? "当前最高访问（推荐动作）"
              : (isMaxUcb ? "本轮 UCB1 最大" : `均值 $Q=${rw.q.toFixed(2)}$`);
            S.richText(g, {
              x: bx + bw + 12, y: ry + 26, w: 204, h: 20,
              text: badgeStr, fontSize: 11.6, weight: 700,
              color: isMostVis ? P.green : (isMaxUcb ? P.brand : P.subtle)
            });
          });

          /* ---------- 右下：当前迭代四阶段数值追踪卡 (y: 522..752) ---------- */
          g.appendChild(S.el("rect", {
            x: 906, y: 522, width: 646, height: 230, rx: 10,
            fill: "#F8FAFC", stroke: "#E2E8F0", "stroke-width": 1.3
          }));
          g.appendChild(S.el("rect", {
            x: 906, y: 522, width: 6, height: 230, rx: 3, fill: PHASE_META[phase].color
          }));

          if (plan) {
            const pathTex = plan.path.map(id => MCTS_LAYOUT[id].tex).join(" \\to ");
            const rootUpd = plan.updates[1] || plan.updates[0];
            const bestArmIdx = bestVisitCid ? rootChildren.indexOf(bestVisitCid) + 1 : 1;

            S.richText(g, {
              x: 926, y: 536, w: 612, h: 28,
              text: `第 $${plan.iterNum}$ 轮追踪 · ${PHASE_META[phase].name}`,
              fontSize: 15.2, weight: 800, color: PHASE_META[phase].color
            });

            S.richText(g, {
              x: 926, y: 570, w: 612, h: 32,
              text: `搜索路径：$${pathTex}$`,
              fontSize: 14.0, weight: 700, color: P.navy
            });

            const detailLines = phase === 0
              ? `根处按 $\\mathrm{UCB1}(s_0,a) = Q(s_0,a) + c\\sqrt{\\ln N / N(s_0,a)}$ 选择分支，向下推进至未完全展开节点。`
              : phase === 1
                ? `扩展新叶节点 $${MCTS_LAYOUT[plan.leafId].tex}$ 加入树 $\\mathcal{T}$，每轮仅新增一个节点以控制树规模。`
                : phase === 2
                  ? `从 $${MCTS_LAYOUT[plan.leafId].tex}$ 沿默认策略随机推演至终局，采样回报 $z = ${plan.z.toFixed(2)}$。`
                  : `沿路径自底向上回传 $z = ${plan.z.toFixed(2)}$：节点 $${MCTS_LAYOUT[rootUpd.id].tex}$ 由 $(N=${rootUpd.oldN}, Q=${rootUpd.oldQ.toFixed(2)})$ 更新为 $(N=${rootUpd.newN}, Q=${rootUpd.newQ.toFixed(2)})$。`;

            S.richText(g, {
              x: 926, y: 608, w: 610, h: 72,
              text: detailLines, fontSize: 13.8, weight: 600, color: P.slate, lineHeight: 1.55
            });

            // 决策结论条
            S.richText(g, {
              x: 926, y: 696, w: 610, h: 42,
              text: sim.totalIters > 0
                ? `决策时输出：$\\arg\\max_a N(s_0,a) = a_${bestArmIdx}$（访问 $${bestVisitN}$ 次），搜索预算自然倾斜向高价值子树。`
                : "点击“单轮展开”或“展开 10 轮”观察非对称树搜索如何自动聚焦高价值分支。",
              fontSize: 13.4, weight: 700, color: P.navy,
              bg: P.white, border: "#CBD5E1", rx: 8, pad: 8
            });
          } else {
            S.richText(g, {
              x: 926, y: 564, w: 610, h: 120,
              text: "搜索树已重置为空树（仅含根节点 $s_0$）。点击下方按钮逐步执行选择、扩展、模拟与回传四个阶段。",
              fontSize: 14.5, weight: 700, color: P.slate, lineHeight: 1.6
            });
          }

          /* ---------- 底部联动公式带 (y: 774..834, 100% KaTeX) ---------- */
          S.linkedEq(g, {
            x: 52, y: 774, w: 1500, h: 60, fontSize: 17.5, ctx,
            tokens: [
              { tex: "\\mathrm{UCB}(s,a) =", color: P.navy, w: 156 },
              { tex: "Q(s,a)", key: "exploit", color: P.brand, bg: P.pale, w: 94 },
              { tex: "+", color: P.navy, w: 28 },
              { tex: "c\\sqrt{\\frac{\\ln N(s)}{N(s,a)}}", key: "explore", color: P.gold, bg: P.goldPale, w: 156 },
              { tex: ",\\qquad", color: P.navy, w: 46 },
              { tex: "N \\leftarrow N + 1,\\; Q \\leftarrow Q + \\frac{z - Q}{N}", key: "backprop", color: P.green, bg: P.greenPale, w: 326 }
            ]
          });
        }
      },

      /* ======================================================================
         节拍 3：证明 — 定理 8.1 模型误差二次放大与 08T03 交换奖励反例
         ====================================================================== */
      {
        tag: "证明",
        shortTitle: "定理 8.1 与 08T03 反例",
        title: "定理 8.1 模型误差二次放大与 $\\mathrm{08T03}$ 交换奖励反例",
        core: "转移误差 $\\varepsilon_p$ 按 $(1-\\gamma)^{-2}$ 二次放大；$\\mathrm{08T03}$ 交换奖励反例证明仅凭后最大误差 $\\Delta_{\\mathrm{model}}(\\hat{v}^\\star)=0$ 无法界定策略迁移损失",
        caption: "左侧拖动折扣率 $\\gamma$ 手柄直观感受 $(1-\\gamma)^{-2}$ 放大效应与三项三角分解；右侧交互检验 $\\mathrm{08T03}$ 两态交换奖励反例。",
        duration: 29.0,
        steps: [
          {
            short: "一步模型误差经 $(1-\\gamma)^{-1}$ 与 $(1-\\gamma)^{-2}$ 放大",
            focus: "amp",
            duration: 7.0,
            caption: "【步骤 1 · 视野二次放大】拖动或观察折扣率 $\\gamma \\in [0.50, 0.96]$ 抬升：单步奖励误差按 $(1-\\gamma)^{-1}$ 线性放大，而转移概率误差 $\\varepsilon_p$ 叠加价值上界 $R_{\\max}/(1-\\gamma)$ 后按 $(1-\\gamma)^{-2}$ 二次放大。",
            onEnter(sim, p) {
              p.counterMode = "swap";
              syncDockToggle(0, 0);
              if (!sim) return;
              sim.autoSweep = true;
              sim.userDragged = false;
              sim.gamma = 0.62;
              p.gamma = 0.62;
              syncDockSlider(0, 0.62, "0.62");
            }
          },
          {
            short: "策略迁移误差的三项分解结构",
            focus: "tri",
            duration: 7.0,
            caption: "【步骤 2 · 三项分解】由三角不等式先得值误差 $\\|v^\\star - \\hat{v}^\\star\\|_\\infty \\le \\Delta_{\\mathrm{model}}(\\hat{v}^\\star)/(1-\\gamma)$；再拆出策略迁移第二段 $\\|\\hat{v}^\\star - v_{\\hat{\\pi}^\\star}\\|_\\infty \\le \\Delta_{\\mathrm{model}}^{\\hat{\\pi}^\\star}(\\hat{v}^\\star)/(1-\\gamma)$，可见必须保留执行策略处的误差项。",
            onEnter(sim, p) {
              if (!sim) return;
              sim.autoSweep = false;
              sim.gamma = 0.86;
              p.gamma = 0.86;
              syncDockSlider(0, 0.86, "0.86");
            }
          },
          {
            short: "08T03 交换奖励反例：为何 $\\Delta_{\\mathrm{model}}(\\hat{v}^\\star)$ 不足以界定损失",
            focus: "counter",
            duration: 7.5,
            caption: "【步骤 3 · 08T03 反例】真实奖励 $(1,0)$ 在模型 $\\widehat{\\mathcal{M}}$ 中互换为 $(0,1)$：两态最优值严格相等 $\\hat{v}^\\star(s_1)=\\hat{v}^\\star(s_2)=v^\\star$，后最大误差 $\\Delta_{\\mathrm{model}}(\\hat{v}^\\star)=0$，但模型贪心策略 $\\hat{\\pi}^\\star$ 恒选零奖励动作并造成损失 $1/(1-\\gamma) > 0$（$\\gamma=0.1$ 时精确为 $10/9$）。",
            onEnter(sim, p) {
              p.counterMode = "swap";
              syncDockToggle(0, 0);
              if (!sim) return;
              sim.autoSweep = false;
              sim.gamma = 0.90;
              p.gamma = 0.90;
              syncDockSlider(0, 0.90, "0.90");
            }
          },
          {
            short: "自由拖动折扣率 $\\gamma$ 与模型误差检验",
            focus: "free",
            duration: 7.5,
            caption: "【步骤 4 · 自由检验】在左图曲线上直接左右拖动红色 $\\gamma$ 手柄，或点击右侧模型框切换“交换奖励 / 奖励对齐”，同步验证二次放大倍数与策略迁移误差界。",
            onEnter(sim) {
              if (!sim) return;
              sim.autoSweep = false;
            }
          }
        ],
        controls: [
          { id: "gamma", type: "slider", label: "折扣率 $\\gamma$", min: 0.50, max: 0.96, step: 0.02, default: 0.86, format: v => v.toFixed(2) },
          { id: "epsP", type: "slider", label: "转移误差 $\\varepsilon_p$", min: 0.00, max: 0.20, step: 0.02, default: 0.06, format: v => v.toFixed(2) },
          {
            id: "counterMode",
            type: "toggle",
            label: "08T03 模型设定",
            options: [
              { value: "swap", label: "交换奖励（08T03 反例）" },
              { value: "aligned", label: "奖励对齐（无错配）" }
            ],
            default: "swap"
          }
        ],
        sim: {
          init(p) {
            return {
              gamma: p.gamma,
              autoSweep: false,
              userDragged: false
            };
          },
          onParamChange(sim, id, p) {
            if (!sim) return;
            if (id === "gamma") {
              sim.gamma = p.gamma;
              sim.autoSweep = false;
            }
          },
          step(sim, _dt, p, stepCtx) {
            if (!sim) return;
            const sc = stepCtx || {};
            if (sim.autoSweep && !sim.userDragged && sc.stepFocus === "amp") {
              const u = clampVal((sc.stepT || 0) / 0.82, 0, 1);
              const ease = u < 0.5 ? 2 * u * u : 1 - Math.pow(-2 * u + 2, 2) / 2;
              const gVal = Math.round((0.60 + 0.30 * ease) * 100) / 100;
              sim.gamma = gVal;
              p.gamma = gVal;
              syncDockSlider(0, gVal, gVal.toFixed(2));
            }
          }
        },
        render(g, _t, p, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const sim = ctx.sim || { gamma: p.gamma };
          const gamma = S.clamp(sim.gamma !== undefined ? sim.gamma : p.gamma, 0.50, 0.96);
          const epsP = p.epsP;
          const isSwap = p.counterMode === "swap";
          const stepFocus = ctx.stepFocus || "free";
          const hKey = ctx.hoverKey || null;

          const inv1g = 1 / (1 - gamma);
          const inv1g2 = inv1g * inv1g;

          /* ---------- 左半舞台：放大曲线 + 几何三项三角分解 (x: 52..786) ---------- */
          S.richText(g, {
            x: 52, y: 158, w: 460, h: 32,
            text: "视野误差放大倍数 $(1-\\gamma)^{-2}$ 与三项分解",
            fontSize: 17.5, weight: 800, color: P.navy, align: "left", lineHeight: 1.2
          });
          mathPill(g, S, {
            x: 786, y: 172, w: 236, h: 27, anchor: "end",
            text: "拖动曲线上红色 $\\gamma$ 手柄",
            color: P.red, bg: P.redPale, fontSize: 12.6
          });

          // 左上：干净的 (1-γ)^(-2) vs (1-γ)^(-1) 放大曲线图 (x: 52..786, y: 196..498)
          const gx0 = 118, gy0 = 216, gw = 640, gh = 228;
          const gMin = 0.50, gMax = 0.96, yMax = 680;
          const sxG = gv => gx0 + ((gv - gMin) / (gMax - gMin)) * gw;
          const syY = yv => gy0 + gh - S.clamp(yv / yMax, 0, 1) * gh;

          g.appendChild(S.el("rect", {
            x: 52, y: 196, width: 734, height: 304, rx: 10,
            fill: P.white, stroke: "#E2E8F0", "stroke-width": 1.3
          }));

          // 网格线与刻度
          [0, 150, 300, 450, 600].forEach(yv => {
            const yy = syY(yv);
            g.appendChild(S.el("line", {
              x1: gx0, y1: yy, x2: gx0 + gw, y2: yy,
              stroke: yv === 0 ? P.slate : "#EDF2F7", "stroke-width": yv === 0 ? 1.5 : 1
            }));
            g.appendChild(S.el("text", {
              x: gx0 - 10, y: yy + 4.5, fill: P.subtle, "font-size": 12,
              "font-weight": 600, "text-anchor": "end", "font-family": "ui-monospace, Menlo, monospace"
            }, `${yv}×`));
          });
          [0.50, 0.60, 0.70, 0.80, 0.90, 0.96].forEach(gv => {
            const xx = sxG(gv);
            g.appendChild(S.el("line", {
              x1: xx, y1: gy0, x2: xx, y2: gy0 + gh, stroke: "#F1F5F9", "stroke-width": 1
            }));
            g.appendChild(S.el("text", {
              x: xx, y: gy0 + gh + 18, fill: P.subtle, "font-size": 12,
              "font-weight": 600, "text-anchor": "middle", "font-family": "ui-monospace, Menlo, monospace"
            }, gv.toFixed(2)));
          });
          g.appendChild(S.el("line", { x1: gx0, y1: gy0, x2: gx0, y2: gy0 + gh, stroke: P.slate, "stroke-width": 1.5 }));
          S.mathLabel(g, { x: gx0 + gw / 2, y: gy0 + gh + 36, tex: "\\gamma", size: 15, color: P.navy, w: 40, h: 24 });

          // 构造两条曲线与中间二次放大带阴影
          const ptsQuad = [];
          const ptsLin = [];
          const N_SAMPLES = 92;
          for (let i = 0; i <= N_SAMPLES; i++) {
            const gv = gMin + (gMax - gMin) * (i / N_SAMPLES);
            const l = 1 / (1 - gv);
            ptsQuad.push([sxG(gv), syY(l * l)]);
            ptsLin.push([sxG(gv), syY(l)]);
          }
          const areaD =
            ptsQuad.map((pt, i) => `${i === 0 ? "M" : "L"} ${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`).join(" ") +
            " " +
            ptsLin.slice().reverse().map(pt => `L ${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`).join(" ") +
            " Z";
          g.appendChild(S.el("path", {
            d: areaD, fill: P.redLight, "fill-opacity": hKey === "quad" ? 0.16 : 0.08
          }));
          g.appendChild(S.el("path", {
            d: ptsLin.map((pt, i) => `${i === 0 ? "M" : "L"} ${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`).join(" "),
            fill: "none", stroke: P.brand, "stroke-width": 2.6, "stroke-dasharray": "6 4"
          }));
          g.appendChild(S.el("path", {
            d: ptsQuad.map((pt, i) => `${i === 0 ? "M" : "L"} ${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`).join(" "),
            fill: "none", stroke: P.red, "stroke-width": 3.4, "stroke-linecap": "round"
          }));

          // 曲线图例
          g.appendChild(S.el("line", { x1: gx0 + 18, y1: gy0 + 18, x2: gx0 + 44, y2: gy0 + 18, stroke: P.red, "stroke-width": 3.2 }));
          S.richText(g, {
            x: gx0 + 50, y: gy0 + 6, w: 260, h: 24,
            text: "二次放大 $(1-\\gamma)^{-2}$（转移误差 $\\varepsilon_p$）",
            fontSize: 12.6, weight: 700, color: P.red
          });
          g.appendChild(S.el("line", { x1: gx0 + 18, y1: gy0 + 42, x2: gx0 + 44, y2: gy0 + 42, stroke: P.brand, "stroke-width": 2.6, "stroke-dasharray": "5 3" }));
          S.richText(g, {
            x: gx0 + 50, y: gy0 + 30, w: 260, h: 24,
            text: "线性放大 $(1-\\gamma)^{-1}$（奖励误差 $\\varepsilon_r$）",
            fontSize: 12.6, weight: 700, color: P.brand
          });

          // 当前 γ 竖线 + 双交点 + 可拖动红色手柄
          const curX = sxG(gamma);
          const curYLin = syY(inv1g);
          const curYQuad = syY(inv1g2);

          g.appendChild(S.el("line", {
            x1: curX, y1: gy0, x2: curX, y2: gy0 + gh,
            stroke: P.red, "stroke-width": 1.6, "stroke-dasharray": "5 4", opacity: 0.72
          }));
          g.appendChild(S.el("circle", { cx: curX, cy: curYLin, r: 5.5, fill: P.brand, stroke: P.white, "stroke-width": 2 }));

          // 实时读数卡片（左上留白处不挡曲线）
          const simTransferBound = 2 * inv1g * (gamma * epsP * inv1g);
          g.appendChild(S.el("rect", {
            x: gx0 + 16, y: gy0 + 62, width: 312, height: 86, rx: 8,
            fill: "#F8FAFC", stroke: "#CBD5E1", "stroke-width": 1.1
          }));
          richLines(g, S, {
            x: gx0 + 26, y: gy0 + 68, w: 294, lineH: 25,
            lines: [
              `当前 $\\gamma = ${gamma.toFixed(2)}$，转移误差 $\\varepsilon_p = ${epsP.toFixed(2)}$`,
              `$(1-\\gamma)^{-1} = ${inv1g.toFixed(1)}\\times$ · $(1-\\gamma)^{-2} = ${inv1g2.toFixed(1)}\\times$`,
              `纯转移迁移界 $\\frac{2\\gamma\\varepsilon_p}{(1-\\gamma)^2} = ${simTransferBound.toFixed(2)}$`
            ],
            fontSize: 12.6, weight: 700, color: P.navy
          });

          S.draggable(g, {
            id: "ch08-b3-gamma",
            x: curX, y: curYQuad, r: 10.5,
            color: P.red, pulse: !ctx.isThumbnail && (stepFocus === "free" || stepFocus === "amp"),
            ctx,
            onDrag(svgX) {
              const rawG = gMin + ((svgX - gx0) / gw) * (gMax - gMin);
              const val = Math.round(S.clamp(rawG, gMin, gMax) * 100) / 100;
              sim.gamma = val;
              p.gamma = val;
              sim.userDragged = true;
              sim.autoSweep = false;
              syncDockSlider(0, val, val.toFixed(2));
            }
          });
          // 智能避让的 γ 数值胶囊（在顶部高值处自动放于左侧，永不越界裁切）
          const pillX = curX > gx0 + gw - 76 ? curX - 66 : curX;
          const pillY = curYQuad < gy0 + 40 ? curYQuad + 24 : curYQuad - 26;
          mathPill(g, S, {
            x: S.clamp(pillX, gx0 + 52, gx0 + gw - 52),
            y: S.clamp(pillY, gy0 + 16, gy0 + gh - 16),
            w: 98, h: 24, anchor: "middle",
            tex: `\\gamma = ${gamma.toFixed(2)}`, color: P.red, bg: P.redPale, fontSize: 12.2
          });

          if (stepFocus === "amp") {
            drawSpotlightFrame(g, S, { x: 48, y: 192, w: 742, h: 312, color: P.red, rx: 12 });
          }

          /* ---------- 左下：值误差与策略迁移误差的几何三角分解 (x: 52..786, y: 514..752) ---------- */
          g.appendChild(S.el("rect", {
            x: 52, y: 514, width: 734, height: 238, rx: 10,
            fill: "#FAFCFF", stroke: "#E2E8F0", "stroke-width": 1.3
          }));
          S.richText(g, {
            x: 70, y: 524, w: 696, h: 26,
            text: "定理 8.1 几何拆解：$\\ell_\\infty$ 空间三段三角不等式与策略迁移双段桥",
            fontSize: 14.2, weight: 800, color: P.navy
          });

          // 四个几何点：v*, T* v̂*, T̂* v̂* (= v̂*), v_{π̂*}
          const ptVstar = { x: 130, y: 626 };
          const ptTv = { x: 320, y: 576 };
          const ptVhat = { x: 488, y: 626 };
          const ptVpi = { x: 696, y: 662 };

          // 1) v* -> T* v̂* (γ-收缩)
          S.arrow(g, {
            x1: ptVstar.x + 26, y1: ptVstar.y - 8, x2: ptTv.x - 34, y2: ptTv.y + 8,
            color: P.teal, width: 2.6, marker: "arr-teal"
          });
          S.mathLabel(g, { x: 212, y: 582, tex: "\\gamma\\|v^\\star - \\hat{v}^\\star\\|_\\infty", size: 12.6, color: P.teal, w: 148, h: 24 });

          // 2) T* v̂* -> T̂* v̂* (= v̂*) (后最大模型误差 Δ_model)
          S.arrow(g, {
            x1: ptTv.x + 36, y1: ptTv.y + 8, x2: ptVhat.x - 26, y2: ptVhat.y - 8,
            color: hKey === "postmax" ? P.red : P.brand, width: 2.8, marker: hKey === "postmax" ? "arr-red" : "arr-brand"
          });
          S.mathLabel(g, { x: 424, y: 578, tex: "\\Delta_{\\mathrm{model}}(\\hat{v}^\\star)", size: 12.8, color: P.brand, w: 120, h: 24 });

          // 3) v* -> v̂* (值误差总段)
          S.arrow(g, {
            x1: ptVstar.x + 28, y1: ptVstar.y + 4, x2: ptVhat.x - 28, y2: ptVhat.y + 4,
            color: P.brand, width: 2.8, marker: "arr-brand", dashed: true
          });
          S.mathLabel(g, {
            x: 310, y: 654, tex: "\\|v^\\star - \\hat{v}^\\star\\|_\\infty \\le \\frac{\\Delta_{\\mathrm{model}}(\\hat{v}^\\star)}{1-\\gamma}",
            size: 13.0, color: P.brand, w: 236, h: 32
          });

          // 4) v̂* -> v_{π̂*} (策略迁移第二段，必须含 Δ_model^{π̂*})
          S.arrow(g, {
            x1: ptVhat.x + 28, y1: ptVhat.y + 6, x2: ptVpi.x - 30, y2: ptVpi.y - 4,
            color: P.gold, width: 3.2, marker: "arr-gold"
          });
          S.mathLabel(g, {
            x: 604, y: 616, tex: "\\frac{\\Delta_{\\mathrm{model}}^{\\hat{\\pi}^\\star}(\\hat{v}^\\star)}{1-\\gamma}",
            size: 13.4, color: P.gold, w: 130, h: 34
          });

          // 总策略迁移损失弧线：v* -> v_{π̂*}
          S.curveArrow(g, {
            x1: ptVstar.x + 14, y1: ptVstar.y + 26, qx: 410, qy: 746, x2: ptVpi.x - 16, y2: ptVpi.y + 24,
            color: P.red, width: 2.6, marker: "arr-red", dashed: true
          });
          S.mathLabel(g, {
            x: 422, y: 728, tex: "\\text{策略迁移总损失 } \\|v^\\star - v_{\\hat{\\pi}^\\star}\\|_\\infty",
            size: 13.2, color: P.red, w: 262, h: 26, bg: P.redPale, border: P.red, rx: 6
          });

          // 绘制 4 个几何向量节点（全 KaTeX）
          const drawMathNode = (pt, tex, fill, stroke, r = 24) => {
            g.appendChild(S.el("circle", { cx: pt.x, cy: pt.y, r, fill, stroke, "stroke-width": 2.4 }));
            S.mathLabel(g, { x: pt.x, y: pt.y, tex, size: 15.5, color: P.navy, w: 60, h: 26 });
          };
          drawMathNode(ptVstar, "v^\\star", P.tealPale, P.teal, 24);
          drawMathNode(ptTv, "\\mathcal{T}^\\star\\hat{v}^\\star", P.white, P.teal, 26);
          drawMathNode(ptVhat, "\\hat{v}^\\star", P.pale, P.brand, 24);
          drawMathNode(ptVpi, "v_{\\hat{\\pi}^\\star}", P.goldPale, P.gold, 26);

          if (stepFocus === "tri") {
            drawSpotlightFrame(g, S, { x: 48, y: 510, w: 742, h: 246, color: P.brand, rx: 12 });
          }

          // 竖向分隔线
          g.appendChild(S.el("line", {
            x1: 804, y1: 162, x2: 804, y2: 752, stroke: "#E2E8F0", "stroke-width": 1.3
          }));

          /* ---------- 右半舞台：2-态 08T03 交换奖励反例 (x: 822..1552) ---------- */
          S.richText(g, {
            x: 822, y: 158, w: 468, h: 32,
            text: "两态 $\\mathrm{08T03}$ 交换奖励反例（点击右侧模型切换）",
            fontSize: 17.5, weight: 800, color: P.navy, align: "left", lineHeight: 1.2
          });
          mathPill(g, S, {
            x: 1552, y: 172, w: 196, h: 27, anchor: "end",
            text: isSwap ? "反例开启：$(1,0)\\leftrightarrow(0,1)$" : "奖励对齐：无错配",
            color: isSwap ? P.red : P.teal,
            bg: isSwap ? P.redPale : P.tealPale,
            fontSize: 12.6
          });

          // 两个并排 2-态 MDP 状态转移面板（左：真实 M，右：可点击模型 M̂）
          const drawTwoStateMdp = (bx, isModel) => {
            const wBox = 354, hBox = 232;
            const accent = isModel ? (isSwap ? P.red : P.teal) : P.teal;
            const headBg = isModel ? (isSwap ? P.redPale : P.tealPale) : P.tealPale;
            const rA1 = isModel ? (isSwap ? 0 : 1) : 1;
            const rA2 = isModel ? (isSwap ? 1 : 0) : 0;
            const bestAct = rA1 >= rA2 ? 1 : 2;

            const boxG = S.el("g");
            boxG.appendChild(S.el("rect", {
              x: bx, y: 196, width: wBox, height: hBox, rx: 10,
              fill: P.white, stroke: accent, "stroke-width": 1.8
            }));
            boxG.appendChild(S.el("rect", {
              x: bx + 1, y: 197, width: wBox - 2, height: 36, rx: 9,
              fill: headBg
            }));
            S.richText(boxG, {
              x: bx + 10, y: 204, w: wBox - 20, h: 26,
              text: isModel
                ? (isSwap ? "学得模型 $\\widehat{\\mathcal{M}}$：$\\hat{r}=(0,1)$（点击切换）" : "学得模型 $\\widehat{\\mathcal{M}}$：$\\hat{r}=(1,0)$（点击切换）")
                : "真实环境 $\\mathcal{M}$：$r=(1,0)$",
              fontSize: 13.4, weight: 800, color: accent, align: "center"
            });

            // 两个状态节点 s_1（左）与 s_2（右）
            const s1 = { x: bx + 92, y: 318 };
            const s2 = { x: bx + 262, y: 318 };

            // 自环：s_1 --a_1--> s_1 与 s_2 --a_2--> s_2
            S.curveArrow(boxG, {
              x1: s1.x - 16, y1: s1.y - 20, qx: s1.x - 66, qy: s1.y - 68, x2: s1.x + 12, y2: s1.y - 24,
              color: bestAct === 1 ? accent : "#94A3B8", width: bestAct === 1 ? 3.0 : 1.7,
              marker: bestAct === 1 ? (accent === P.red ? "arr-red" : "arr-teal") : "arr-muted"
            });
            S.curveArrow(boxG, {
              x1: s2.x - 12, y1: s2.y - 24, qx: s2.x + 66, qy: s2.y - 68, x2: s2.x + 16, y2: s2.y - 20,
              color: bestAct === 2 ? accent : "#94A3B8", width: bestAct === 2 ? 3.0 : 1.7,
              marker: bestAct === 2 ? (accent === P.red ? "arr-red" : "arr-teal") : "arr-muted"
            });

            // 跨态转移：s_2 --a_1--> s_1（上方弧）与 s_1 --a_2--> s_2（下方弧）
            S.curveArrow(boxG, {
              x1: s2.x - 24, y1: s2.y - 12, qx: (s1.x + s2.x) / 2, qy: s1.y - 54, x2: s1.x + 28, y2: s1.y - 12,
              color: bestAct === 1 ? accent : "#94A3B8", width: bestAct === 1 ? 2.8 : 1.6,
              marker: bestAct === 1 ? (accent === P.red ? "arr-red" : "arr-teal") : "arr-muted"
            });
            S.curveArrow(boxG, {
              x1: s1.x + 24, y1: s1.y + 12, qx: (s1.x + s2.x) / 2, qy: s1.y + 54, x2: s2.x - 28, y2: s2.y + 12,
              color: bestAct === 2 ? accent : "#94A3B8", width: bestAct === 2 ? 2.8 : 1.6,
              marker: bestAct === 2 ? (accent === P.red ? "arr-red" : "arr-teal") : "arr-muted"
            });

            // 奖励标注（全 KaTeX）
            S.mathLabel(boxG, {
              x: (s1.x + s2.x) / 2, y: s1.y - 46,
              tex: `a_1:\\; ${isModel ? "\\hat{r}" : "r"}=${rA1}`,
              size: 13.0, color: bestAct === 1 ? accent : P.muted, w: 96, h: 24,
              bg: bestAct === 1 ? headBg : P.white, border: bestAct === 1 ? accent : "#CBD5E1", rx: 5
            });
            S.mathLabel(boxG, {
              x: (s1.x + s2.x) / 2, y: s1.y + 46,
              tex: `a_2:\\; ${isModel ? "\\hat{r}" : "r"}=${rA2}`,
              size: 13.0, color: bestAct === 2 ? accent : P.muted, w: 96, h: 24,
              bg: bestAct === 2 ? headBg : P.white, border: bestAct === 2 ? accent : "#CBD5E1", rx: 5
            });

            // 绘制 s_1, s_2 状态圆
            [
              { pt: s1, tex: "s_1", hi: bestAct === 1 },
              { pt: s2, tex: "s_2", hi: bestAct === 2 }
            ].forEach(st => {
              boxG.appendChild(S.el("circle", {
                cx: st.pt.x, cy: st.pt.y, r: 24,
                fill: st.hi ? headBg : "#F8FAFC",
                stroke: st.hi ? accent : P.slate, "stroke-width": st.hi ? 2.8 : 1.8
              }));
              S.mathLabel(boxG, { x: st.pt.x, y: st.pt.y, tex: st.tex, size: 15.5, color: P.navy, w: 40, h: 24 });
            });

            // 底部最优值与贪心动作读数
            const valSym = isModel ? "\\hat{v}^\\star" : "v^\\star";
            const piSym = isModel ? "\\hat{\\pi}^\\star" : "\\pi^\\star";
            S.richText(boxG, {
              x: bx + 8, y: 392, w: wBox - 16, h: 28,
              text: `$${valSym}(s_1)=${valSym}(s_2)=${inv1g.toFixed(2)}$ · $${piSym}=a_${bestAct}$`,
              fontSize: 13.0, weight: 800, color: accent, align: "center"
            });

            if (isModel) {
              S.clickable(boxG, () => {
                p.counterMode = p.counterMode === "swap" ? "aligned" : "swap";
                syncDockToggle(0, p.counterMode === "swap" ? 0 : 1);
                if (ctx.rerender) ctx.rerender();
              });
            }
            g.appendChild(boxG);
          };

          drawTwoStateMdp(822, false);
          drawTwoStateMdp(1198, true);

          // 代数核验条 (y: 442..562)
          const postMaxErr = 0;
          const polSpecErr = isSwap ? 1.0 : 0.0;
          const trueLoss = isSwap ? inv1g : 0.0;
          const tightBound = (postMaxErr + polSpecErr) * inv1g;

          g.appendChild(S.el("rect", {
            x: 822, y: 444, width: 730, height: 122, rx: 10,
            fill: isSwap ? P.redPale : P.tealPale,
            stroke: isSwap ? P.red : P.teal, "stroke-width": 1.4, "stroke-opacity": 0.55
          }));
          richLines(g, S, {
            x: 840, y: 454, w: 696, lineH: 34,
            lines: isSwap
              ? [
                  `1. 两态最优值相等：$\\hat{v}^\\star(s_1)=\\hat{v}^\\star(s_2)=v^\\star=${inv1g.toFixed(2)}$，后最大误差 $\\Delta_{\\mathrm{model}}(\\hat{v}^\\star)=0$。`,
                  `2. 模型贪心 $\\hat{\\pi}^\\star$ 恒选 $a_2$（真实奖励 $0$），真实损失 $\\|v^\\star - v_{\\hat{\\pi}^\\star}\\|_\\infty = \\frac{1}{1-\\gamma} = ${trueLoss.toFixed(2)} > 0$。`,
                  `3. 形式化见证 $\\mathrm{08T03}$（$\\gamma=0.1$）给出损失 $10/9 \\approx 1.111$，须纳入 $\\varepsilon_r$ 与 $\\Delta_{\\mathrm{model}}^{\\hat{\\pi}^\\star}$。`
                ]
              : [
                  `1. 奖励与转移完全对齐：$\\hat{r}=(1,0)=r$，两态最优值 $\\hat{v}^\\star(s_1)=\\hat{v}^\\star(s_2)=v^\\star=${inv1g.toFixed(2)}$。`,
                  `2. 后最大误差 $\\Delta_{\\mathrm{model}}(\\hat{v}^\\star)=0$，且策略特定误差 $\\Delta_{\\mathrm{model}}^{\\hat{\\pi}^\\star}(\\hat{v}^\\star)=\\varepsilon_r=0$。`,
                  `3. 此时 $\\hat{\\pi}^\\star = a_1 = \\pi^\\star$，真实策略迁移损失 $\\|v^\\star - v_{\\hat{\\pi}^\\star}\\|_\\infty = 0.00$。`
                ],
            fontSize: 12.8, weight: 700, color: P.ink
          });

          // 3 条直观定量判据条 (y: 578..752)
          g.appendChild(S.el("rect", {
            x: 822, y: 578, width: 730, height: 174, rx: 10,
            fill: P.white, stroke: "#E2E8F0", "stroke-width": 1.3
          }));
          S.richText(g, {
            x: 840, y: 590, w: 694, h: 24,
            text: `定量判据对比（当前 $\\gamma=${gamma.toFixed(2)}$，转移误差 $\\varepsilon_p=0$，奖励误差 $\\varepsilon_r=${polSpecErr.toFixed(1)}$）`,
            fontSize: 13.6, weight: 800, color: P.navy
          });

          const barScale = Math.max(2.0, inv1g * 1.12);
          const judgeBars = [
            {
              label: "误用后最大界 $\\frac{\\Delta_{\\mathrm{model}}(\\hat{v}^\\star)}{1-\\gamma}$",
              val: postMaxErr,
              color: P.red,
              disp: isSwap ? "$0.00$（严重失效）" : "$0.00$"
            },
            {
              label: "真实迁移损失 $\\|v^\\star - v_{\\hat{\\pi}^\\star}\\|_\\infty$",
              val: trueLoss,
              color: P.gold,
              disp: isSwap ? `$${trueLoss.toFixed(2)}$（$=\\frac{1}{1-\\gamma}$）` : "$0.00$"
            },
            {
              label: "完整策略特定界 $\\frac{\\Delta_{\\mathrm{model}}+\\Delta_{\\mathrm{model}}^{\\hat{\\pi}^\\star}}{1-\\gamma}$",
              val: tightBound,
              color: P.teal,
              disp: isSwap ? `$${tightBound.toFixed(2)}$（紧确成立）` : "$0.00$（紧确成立）"
            }
          ];

          judgeBars.forEach((jb, idx) => {
            const by = 626 + idx * 40;
            S.richText(g, {
              x: 840, y: by - 2, w: 246, h: 28,
              text: jb.label, fontSize: 12.6, weight: 700, color: P.navy, align: "left"
            });
            const bx = 1096, bw = 270;
            g.appendChild(S.el("rect", { x: bx, y: by + 2, width: bw, height: 18, rx: 5, fill: "#F1F5F9" }));
            g.appendChild(S.el("rect", {
              x: bx, y: by + 2, width: Math.max(4, (jb.val / barScale) * bw), height: 18, rx: 5, fill: jb.color
            }));
            S.richText(g, {
              x: bx + bw + 12, y: by - 1, w: 168, h: 26,
              text: jb.disp, fontSize: 12.6, weight: 800, color: jb.color
            });
          });

          if (stepFocus === "counter") {
            drawSpotlightFrame(g, S, { x: 818, y: 192, w: 738, h: 564, color: P.red, rx: 12 });
          }

          /* ---------- 底部联动公式带 (y: 774..834, 100% KaTeX) ---------- */
          S.linkedEq(g, {
            x: 52, y: 774, w: 1500, h: 60, fontSize: 17.0, ctx,
            tokens: [
              { tex: "\\|v^\\star - v_{\\hat{\\pi}^\\star}\\|_\\infty \\le", color: P.navy, w: 174 },
              { tex: "\\frac{\\Delta_{\\mathrm{model}}(\\hat{v}^\\star)}{1-\\gamma}", key: "postmax", color: P.brand, bg: P.pale, w: 146 },
              { tex: "+", color: P.navy, w: 26 },
              { tex: "\\frac{\\Delta_{\\mathrm{model}}^{\\hat{\\pi}^\\star}(\\hat{v}^\\star)}{1-\\gamma}", key: "polerr", color: P.gold, bg: P.goldPale, w: 156 },
              { tex: "\\le", color: P.navy, w: 30 },
              { tex: "\\frac{2}{1-\\gamma}\\!\\left(\\varepsilon_r + \\frac{\\gamma R_{\\max}}{1-\\gamma}\\varepsilon_p\\right)", key: "quad", color: P.red, bg: P.redPale, w: 292 }
            ]
          });
        }
      },

      /* ======================================================================
         节拍 4：自测 — 第 8 章随堂数学自测（全 KaTeX）
         ====================================================================== */
      {
        tag: "自测",
        shortTitle: "随堂数学自测",
        title: "第 8 章随堂数学自测",
        core: "检验 Dyna-Q+ 近道非对称性、视野二次放大倍数比例与 $\\mathrm{08T03}$ 前最大/后最大迁移界区别",
        caption: "完成本组 3 道随堂数学自测题，巩固 Dyna-Q+、仿真引理视野放大倍率与定理 8.1 策略迁移界。",
        duration: 4,
        render(g, _t, _p, S) {
          S.card(g, {
            x: 64, y: 168, w: 1472, h: 648,
            badge: "自测", title: "第 8 章核心结论速查（请完成卡片内 3 道随堂题）",
            accent: S.P.purple, headerFill: S.P.purplePale
          });
        },
        questions: [
          {
            type: "choice",
            prompt: "1. 在环境非平稳突变中，为何标准 Dyna-Q 在“新近道开启”场景下明显劣于“旧路阻塞”场景？",
            options: [
              "旧路阻塞直接位于当前贪心路径上，智能体立刻碰壁并刷新模型；而新近道位于旧墙处、不在当前路径上，标准 Dyna-Q 缺乏探索激励不会复访该处，模型始终停留在过时记录",
              "因为标准 Dyna-Q 在规划阶段不能更新已经访问过的状态",
              "因为旧路阻塞不会改变最优价值函数 $v^\\star$，而新近道会令 Bellman 算子失去收缩性",
              "因为标准 Dyna-Q 在近道开启后会自动把规划步数 $n$ 归零"
            ],
            answer: 0,
            explain: "环境变坏（阻塞）会被当前策略主动撞见并纠错；环境变好（近道）藏在旧策略不经过的位置，必须靠 Dyna-Q+ 的时间探索加成 $\\kappa\\sqrt{\\tau}$ 等机制持续诱发重探才能更新模型。"
          },
          {
            type: "number",
            prompt: "2. 当折扣率 $\\gamma = 0.9$ 时，策略迁移损失中的二次视野因子 $\\frac{2}{(1 - \\gamma)^2}$ 是单步价值线性视野因子 $\\frac{1}{1 - \\gamma}$ 的多少倍？（计算 $\\frac{2}{(1 - \\gamma)^2} \\div \\frac{1}{1 - \\gamma}$）",
            answer: 20,
            tol: 0.05,
            explain: "当 $\\gamma = 0.9$ 时，$\\frac{1}{1 - \\gamma} = 10$，而 $\\frac{2}{(1 - \\gamma)^2} = 200$，二者之比为 $\\frac{2}{1 - \\gamma} = 20$ 倍。这正是单步转移概率误差 $\\varepsilon_p$ 在长折扣视野下按 $(1 - \\gamma)^{-2}$ 剧烈放大的数学来源。"
          },
          {
            type: "choice",
            prompt: "3. 在 $\\mathrm{08T03}$ 交换奖励反例（真实奖励 $(1, 0)$，模型互换为 $(0, 1)$，$\\gamma = 0.1$）中，为何后最大误差 $\\Delta_{\\mathrm{model}}(\\hat{v}^\\star)$ 无法界定模型贪心策略的真实次优损失 $\\|v^\\star - v_{\\hat{\\pi}^\\star}\\|_\\infty$？",
            options: [
              "因为取 $\\max_a$ 会抹去动作标签，导致 $\\mathcal{T}^\\star\\hat{v}^\\star = \\widehat{\\mathcal{T}}^\\star\\hat{v}^\\star$ 且 $\\Delta_{\\mathrm{model}}(\\hat{v}^\\star) = 0$，但模型贪心策略 $\\hat{\\pi}^\\star$ 恒选真实零奖励动作并造成 $\\frac{10}{9} > 0$ 的次优损失；必须使用策略特定误差 $\\Delta_{\\mathrm{model}}^{\\hat{\\pi}^\\star}(\\hat{v}^\\star)$ 或前最大误差 $\\Delta_{\\mathrm{model}}^Q(\\hat{v}^\\star)$",
              "因为该反例中折扣率 $\\gamma = 0.1$ 太小，不满足 Bellman 算子收缩条件",
              "因为该反例的规划残差 $\\Delta_{\\mathrm{plan}}(\\hat{v}^\\star)$ 不等于零",
              "因为模型最优价值 $\\hat{v}^\\star$ 与真实最优价值 $v^\\star$ 之间存在无穷大差距"
            ],
            answer: 0,
            explain: "该反例中 $\\hat{v}^\\star = v^\\star = \\frac{10}{9}$ 且 $\\Delta_{\\mathrm{model}}(\\hat{v}^\\star) = 0$，但动作标签错配使 $\\hat{\\pi}^\\star$ 选中真实奖励为 $0$ 的动作，真实损失 $\\|v^\\star - v_{\\hat{\\pi}^\\star}\\|_\\infty = \\frac{10}{9}$。唯有保留策略特定项 $\\|\\mathcal{T}_{\\hat{\\pi}^\\star}\\hat{v}^\\star - \\widehat{\\mathcal{T}}_{\\hat{\\pi}^\\star}\\hat{v}^\\star\\|_\\infty$（受前最大状态-动作误差 $\\Delta_{\\mathrm{model}}^Q$ 控制）才能严格封闭迁移损失界。"
          }
        ]
      }
    ]
  });
})();
