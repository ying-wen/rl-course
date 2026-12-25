/* ==========================================================================
   第 3 章：马尔可夫决策过程与 Bellman 方程 (v2.1 分步引导与离线 KaTeX 版)
   4 节拍交互式矢量动画 · 严格对齐 Slides v2.1 Academic Blue 视觉语言
   与例 3.1 泥地主例精确数学推导
   ========================================================================== */
(function () {
  "use strict";

  const GRID_TEX = [
    ["\\mathrm{S1}", "\\mathrm{S2}", "\\mathrm{G}"],
    ["\\mathrm{S3}", "\\text{墙}", "\\mathrm{S4}"],
    ["\\mathrm{S5}", "\\mathrm{S6}", "\\mathrm{S7}"]
  ];
  const ACTIONS = [
    { id: "U", sym: "↑", tex: "\\uparrow", name: "向上", dr: -1, dc: 0, angle: -Math.PI / 2 },
    { id: "D", sym: "↓", tex: "\\downarrow", name: "向下", dr: 1, dc: 0, angle: Math.PI / 2 },
    { id: "L", sym: "←", tex: "\\leftarrow", name: "向左", dr: 0, dc: -1, angle: Math.PI },
    { id: "R", sym: "→", tex: "\\rightarrow", name: "向右", dr: 0, dc: 1, angle: 0 }
  ];
  const DRY_PATH = [
    [2, 2], [2, 1], [2, 0], [1, 0], [0, 0], [0, 1], [0, 2]
  ];
  const MUD_SLIP_CYCLES = [0.30, 0.60, 0.80, 0.90];

  /* Deterministic fast PRNG (Mulberry32) for reproducible rollouts */
  function nextRand(sim) {
    sim.rng = (sim.rng + 0x6D2B79F5) >>> 0;
    let t = Math.imul(sim.rng ^ (sim.rng >>> 15), 1 | sim.rng);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  /* Compact rounded pill with inline $...$ KaTeX support */
  function mathPill(parent, S, { x, y, text, color, bg, fontSize = 13, anchor = "start", w, h = 28, strokeOpacity = 0.42 }) {
    const str = String(text || "");
    let wBox = w;
    if (!wBox) {
      const clean = str.replace(/\\[a-zA-Z]+/g, "x").replace(/[{}^_$]/g, "");
      let est = 0;
      for (let i = 0; i < clean.length; i++) {
        est += clean.charCodeAt(i) > 255 ? fontSize * 1.05 : fontSize * 0.66;
      }
      wBox = Math.max(66, est + 26);
    }
    const rx = anchor === "middle" ? x - wBox / 2 : anchor === "end" ? x - wBox : x;
    const g = S.el("g");
    g.appendChild(S.el("rect", {
      x: rx, y: y - h / 2, width: wBox, height: h, rx: h / 2,
      fill: bg, stroke: color, "stroke-opacity": strokeOpacity, "stroke-width": 1.25
    }));
    S.richText(g, {
      x: rx + 6, y: y - h / 2 + 2, w: wBox - 12, h: h - 4,
      text: str, fontSize, weight: 700, color, align: "center", lineHeight: 1.2
    });
    parent.appendChild(g);
    return g;
  }

  /* Sync HTML dock widgets when user manipulates Beat 1 tiles directly */
  function syncBeat1Dock(params) {
    try {
      if (typeof document === "undefined") return;
      const dock = document.getElementById("rlm-dock");
      if (!dock) return;
      const ranges = dock.querySelectorAll('input[type="range"]');
      if (ranges && ranges[0]) {
        ranges[0].value = String(params.pSlip);
        const s0 = ranges[0].parentElement && ranges[0].parentElement.querySelector(".rlm-ctrl-val");
        if (s0) s0.textContent = Number(params.pSlip).toFixed(2);
      }
      if (ranges && ranges[1]) {
        ranges[1].value = String(params.gamma);
        const s1 = ranges[1].parentElement && ranges[1].parentElement.querySelector(".rlm-ctrl-val");
        if (s1) s1.textContent = Number(params.gamma).toFixed(2);
      }
      const segBtns = dock.querySelectorAll(".rlm-seg-btn");
      if (segBtns && segBtns.length >= 2) {
        segBtns[0].classList.toggle("active", params.route === "mud");
        segBtns[1].classList.toggle("active", params.route === "dry");
      }
    } catch (_) {}
  }

  /* ========================================================================
     BEAT 1 SIMULATION: 3x3 Mud Grid Stochastic Sampling + Histogram
     ======================================================================== */
  const HIST_BINS = 20;

  function makeBeat1State(params, preseedCount) {
    const sim = {
      rng: 301337,
      mode: "free", // "guided" | "sample" | "compare" | "free"
      guidedTime: 0,
      guidedRecorded: false,
      sampleAccum: 0,
      cell: [2, 2],
      prevCell: [2, 2],
      interp: 1,
      tStep: 0,
      slipsInEp: 0,
      dryIdx: 0,
      bins: new Array(HIST_BINS).fill(0),
      countN: 0,
      sumG: 0,
      meanHistory: [],
      lastCompleted: null,
      lastEvent: null,
      flying: null,
      lastBinIdx: -1,
      goalFlash: 0,
      slipFlash: 0,
      resetPause: 0
    };
    if (preseedCount > 0) {
      runBeat1Batch(sim, preseedCount, params, false);
      sim.cell = params.route === "mud" ? [1, 2] : [2, 1];
      sim.prevCell = [2, 2];
      sim.interp = 0.55;
      sim.tStep = 1;
      sim.dryIdx = params.route === "mud" ? 0 : 1;
    }
    return sim;
  }

  function clearBeat1Samples(sim) {
    sim.cell = [2, 2];
    sim.prevCell = [2, 2];
    sim.interp = 1;
    sim.tStep = 0;
    sim.slipsInEp = 0;
    sim.dryIdx = 0;
    sim.bins = new Array(HIST_BINS).fill(0);
    sim.countN = 0;
    sim.sumG = 0;
    sim.meanHistory = [];
    sim.lastCompleted = null;
    sim.lastEvent = null;
    sim.flying = null;
    sim.lastBinIdx = -1;
    sim.goalFlash = 0;
    sim.slipFlash = 0;
    sim.resetPause = 0;
    sim.sampleAccum = 0;
    sim.guidedTime = 0;
    sim.guidedRecorded = false;
  }

  function recordBeat1Return(sim, T, slips, gamma, spawnParticle) {
    const G = Math.pow(gamma, Math.max(0, T - 1));
    const binIdx = Math.min(HIST_BINS - 1, Math.max(0, Math.floor(G * HIST_BINS)));
    sim.bins[binIdx] += 1;
    sim.countN += 1;
    sim.sumG += G;
    sim.lastBinIdx = binIdx;
    sim.lastCompleted = { T, slips, G };
    const mean = sim.sumG / sim.countN;
    if (sim.meanHistory.length < 240) {
      sim.meanHistory.push([sim.countN, mean]);
    } else {
      const stride = Math.max(2, Math.floor(sim.countN / 120));
      if (sim.countN % stride === 0) {
        sim.meanHistory.push([sim.countN, mean]);
        if (sim.meanHistory.length > 260) {
          const thinned = [sim.meanHistory[0]];
          for (let i = 1; i < sim.meanHistory.length - 1; i += 2) {
            thinned.push(sim.meanHistory[i]);
          }
          thinned.push(sim.meanHistory[sim.meanHistory.length - 1]);
          sim.meanHistory = thinned;
        }
      } else {
        sim.meanHistory[sim.meanHistory.length - 1] = [sim.countN, mean];
      }
    }
    if (spawnParticle) {
      sim.flying = { active: true, t: 0, G, binIdx };
    }
    return G;
  }

  function advanceBeat1Step(sim, params) {
    const isMud = params.route === "mud";
    const pSlip = params.pSlip;
    const gamma = params.gamma;

    if (sim.cell[0] === 0 && sim.cell[1] === 2) {
      sim.prevCell = [2, 2];
      sim.cell = [2, 2];
      sim.interp = 1;
      sim.tStep = 0;
      sim.slipsInEp = 0;
      sim.dryIdx = 0;
      sim.resetPause = 0;
      return;
    }

    if (isMud) {
      if (sim.cell[0] === 2 && sim.cell[1] === 2) {
        sim.prevCell = [2, 2];
        sim.cell = [1, 2];
        sim.interp = 0;
        sim.tStep = 1;
        sim.slipsInEp = 0;
        sim.lastEvent = { type: "move", age: 0, text: "$\\mathrm{S7} \\to \\mathrm{S4}$ ($R_1=0$)" };
      } else {
        const u = nextRand(sim);
        sim.tStep += 1;
        if (u < pSlip && sim.slipsInEp < 240) {
          sim.prevCell = [1, 2];
          sim.cell = [1, 2];
          sim.interp = 0;
          sim.slipsInEp += 1;
          sim.slipFlash = 1;
          sim.lastEvent = {
            type: "slip", age: 0, roll: u,
            text: `$u=${u.toFixed(2)} < ${pSlip.toFixed(2)}$ 打滑 ($R=0$)`
          };
        } else {
          sim.prevCell = [1, 2];
          sim.cell = [0, 2];
          sim.interp = 0;
          sim.goalFlash = 1;
          const G = recordBeat1Return(sim, sim.tStep, sim.slipsInEp, gamma, true);
          sim.resetPause = 0.85;
          sim.lastEvent = {
            type: "goal", age: 0, roll: u, G, T: sim.tStep,
            text: `$u=${u.toFixed(2)} \\ge ${pSlip.toFixed(2)}$ 抵达 $\\mathrm{G}$ ($R=+1$)`
          };
        }
      }
    } else {
      const nextIdx = Math.min(DRY_PATH.length - 1, sim.dryIdx + 1);
      sim.prevCell = DRY_PATH[sim.dryIdx];
      sim.cell = DRY_PATH[nextIdx];
      sim.dryIdx = nextIdx;
      sim.interp = 0;
      sim.tStep += 1;
      if (nextIdx === DRY_PATH.length - 1) {
        sim.goalFlash = 1;
        const G = recordBeat1Return(sim, sim.tStep, 0, gamma, true);
        sim.resetPause = 0.85;
        sim.lastEvent = {
          type: "goal", age: 0, G, T: sim.tStep,
          text: "沿干路抵达 $\\mathrm{G}$ ($R=+1$)"
        };
      } else {
        sim.lastEvent = { type: "move", age: 0, text: `干路第 $${sim.tStep}$ 步 ($R=0$)` };
      }
    }
  }

  function runBeat1Batch(sim, count, params, spawnParticle) {
    const isMud = params.route === "mud";
    const pSlip = params.pSlip;
    const gamma = params.gamma;
    for (let i = 0; i < count; i++) {
      if (isMud) {
        let slips = 0;
        while (slips < 400 && nextRand(sim) < pSlip) slips++;
        recordBeat1Return(sim, slips + 2, slips, gamma, spawnParticle && i === count - 1);
      } else {
        recordBeat1Return(sim, 6, 0, gamma, spawnParticle && i === count - 1);
      }
    }
  }

  /* ========================================================================
     BEAT 2 SIMULATION: Editable 3x3 Grid Synchronous Bellman Backup
     ======================================================================== */
  const BEAT2_MUD_SLIP = 0.90;

  function defaultTerrain() {
    return [
      ["empty", "empty", "goal"],
      ["empty", "wall", "mud"],
      ["empty", "empty", "start"]
    ];
  }

  function cloneGrid(mat) {
    return mat.map(row => row.slice());
  }

  function zeroGrid() {
    return [
      [0, 0, 0],
      [0, 0, 0],
      [0, 0, 0]
    ];
  }

  function isWalkable(terrain, r, c) {
    if (r < 0 || r > 2 || c < 0 || c > 2) return false;
    return terrain[r][c] !== "wall";
  }

  function actionBackupDetail(terrain, V, r, c, act, gamma) {
    const type = terrain[r][c];
    const nr = r + act.dr;
    const nc = c + act.dc;
    const hitWall = !isWalkable(terrain, nr, nc);
    const tr = hitWall ? r : nr;
    const tc = hitWall ? c : nc;
    const isGoal = terrain[tr][tc] === "goal";
    const rew = isGoal ? 1 : 0;
    const vNext = isGoal ? 0 : V[tr][tc];
    const vSelf = V[r][c];

    if (type === "mud" && !hitWall) {
      const pMove = 1 - BEAT2_MUD_SLIP;
      const pStay = BEAT2_MUD_SLIP;
      const qVal = pMove * (rew + gamma * vNext) + pStay * (0 + gamma * vSelf);
      return {
        act, hitWall, target: [tr, tc], isGoal, rew,
        pMove, pStay, vNext, vSelf, qVal, isMud: true
      };
    }
    const qVal = rew + gamma * vNext;
    return {
      act, hitWall, target: [tr, tc], isGoal, rew,
      pMove: 1, pStay: 0, vNext, vSelf, qVal, isMud: false
    };
  }

  function computeBellmanStep(terrain, V, gamma, opMode) {
    const Vnext = zeroGrid();
    const bestAct = [
      [null, null, null],
      [null, null, null],
      [null, null, null]
    ];
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) {
        const t = terrain[r][c];
        if (t === "wall" || t === "goal") {
          Vnext[r][c] = 0;
          continue;
        }
        const details = ACTIONS.map(a => actionBackupDetail(terrain, V, r, c, a, gamma));
        if (opMode === "opt") {
          let best = details[0];
          for (let i = 1; i < details.length; i++) {
            if (details[i].qVal > best.qVal + 1e-12) best = details[i];
          }
          Vnext[r][c] = best.qVal;
          bestAct[r][c] = best.qVal > 1e-9 ? best.act : null;
        } else {
          let sum = 0;
          for (let i = 0; i < details.length; i++) sum += 0.25 * details[i].qVal;
          Vnext[r][c] = sum;
          bestAct[r][c] = null;
        }
      }
    }
    return { Vnext, bestAct };
  }

  function solveGridFixedPoint(terrain, gamma, opMode) {
    let V = zeroGrid();
    let bestAct = null;
    for (let it = 0; it < 450; it++) {
      const res = computeBellmanStep(terrain, V, gamma, opMode);
      let diff = 0;
      for (let r = 0; r < 3; r++) {
        for (let c = 0; c < 3; c++) {
          diff = Math.max(diff, Math.abs(res.Vnext[r][c] - V[r][c]));
        }
      }
      V = res.Vnext;
      bestAct = res.bestAct;
      if (diff < 1e-10) break;
    }
    return { vTarget: V, optAct: bestAct };
  }

  function gridInfNorm(A, B, terrain) {
    let m = 0;
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) {
        if (terrain[r][c] === "wall" || terrain[r][c] === "goal") continue;
        m = Math.max(m, Math.abs(A[r][c] - B[r][c]));
      }
    }
    return m;
  }

  function shortestAngleLerp(a, b, t) {
    let d = b - a;
    while (d > Math.PI) d -= Math.PI * 2;
    while (d < -Math.PI) d += Math.PI * 2;
    return a + d * t;
  }

  function makeBeat2State(params, preSweeps) {
    const terrain = defaultTerrain();
    const V = zeroGrid();
    const { vTarget } = solveGridFixedPoint(terrain, params.gamma, params.opMode);
    const err0 = gridInfNorm(V, vTarget, terrain);
    const sim = {
      terrain,
      V,
      Vprev: zeroGrid(),
      vTarget,
      bestAct: [[null, null, null], [null, null, null], [null, null, null]],
      arrowAngle: [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
      arrowHas: [[false, false, false], [false, false, false], [false, false, false]],
      focusCell: [2, 2],
      k: 0,
      err0,
      errHistory: [err0],
      morph: 1,
      timer: 0,
      pulse: 1
    };
    if (preSweeps > 0) {
      for (let i = 0; i < preSweeps; i++) {
        runOneBellmanBackup(sim, params);
      }
      for (let r = 0; r < 3; r++) {
        for (let c = 0; c < 3; c++) {
          if (sim.bestAct[r][c]) sim.arrowAngle[r][c] = sim.bestAct[r][c].angle;
        }
      }
      sim.morph = 1;
      sim.pulse = 1;
    }
    return sim;
  }

  function zeroBeat2Values(sim, params) {
    sim.V = zeroGrid();
    sim.Vprev = zeroGrid();
    const { vTarget } = solveGridFixedPoint(sim.terrain, params.gamma, params.opMode);
    sim.vTarget = vTarget;
    sim.bestAct = [[null, null, null], [null, null, null], [null, null, null]];
    sim.arrowHas = [[false, false, false], [false, false, false], [false, false, false]];
    sim.k = 0;
    sim.err0 = gridInfNorm(sim.V, sim.vTarget, sim.terrain);
    sim.errHistory = [sim.err0];
    sim.morph = 1;
    sim.timer = 0.55;
    sim.pulse = 1;
  }

  function recomputeBeat2TargetKeepV(sim, params) {
    const { vTarget } = solveGridFixedPoint(sim.terrain, params.gamma, params.opMode);
    sim.vTarget = vTarget;
    sim.Vprev = cloneGrid(sim.V);
    sim.k = 0;
    sim.err0 = gridInfNorm(sim.V, sim.vTarget, sim.terrain);
    sim.errHistory = [sim.err0];
    sim.morph = 1;
    sim.timer = 0.45;
  }

  function runOneBellmanBackup(sim, params) {
    sim.Vprev = cloneGrid(sim.V);
    const res = computeBellmanStep(sim.terrain, sim.V, params.gamma, params.opMode);
    sim.V = res.Vnext;
    sim.bestAct = res.bestAct;
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) {
        if (res.bestAct[r][c] && !sim.arrowHas[r][c]) {
          sim.arrowAngle[r][c] = res.bestAct[r][c].angle;
          sim.arrowHas[r][c] = true;
        } else if (!res.bestAct[r][c]) {
          sim.arrowHas[r][c] = false;
        }
      }
    }
    sim.k += 1;
    const err = gridInfNorm(sim.V, sim.vTarget, sim.terrain);
    sim.errHistory.push(err);
    if (sim.errHistory.length > 60) {
      sim.errHistory = sim.errHistory.slice(0, 60);
    }
    sim.morph = 0;
    sim.pulse = 0;
  }

  /* ========================================================================
     BEAT 3 MATH: Example 3.1 Exact 2D Linear Bellman Operator T_pi
     V'(S4) = (1 - p_slip) + gamma * p_slip * V(S4)
     V'(S7) = gamma * V(S4)
     ======================================================================== */
  const B3_MAX_K = 5;
  const B3_DOMAIN = 1.15;

  function applyTpi2D(pt, gamma, pSlip) {
    return [
      (1 - pSlip) + gamma * pSlip * pt[0],
      gamma * pt[0]
    ];
  }

  function fixedPoint2D(gamma, pSlip) {
    const v4 = (1 - pSlip) / (1 - gamma * pSlip);
    return [v4, gamma * v4];
  }

  function infNorm2D(a, b) {
    return Math.max(Math.abs(a[0] - b[0]), Math.abs(a[1] - b[1]));
  }

  function makeBeat3State() {
    return {
      u0: [0.16, 0.96],
      v0: [1.02, 0.14],
      kFloat: 0,
      holdTimer: 0
    };
  }

  /* ========================================================================
     REGISTER CHAPTER 3
     ======================================================================== */
  window.RLMorph.register({
    id: "ch03",
    num: 3,
    title: "马尔可夫决策过程与 Bellman 方程",
    subtitle: "3×3 泥地 MDP 单局采样与期望回报、同步 Bellman 更新传播与二维无穷范数 Banach 压缩证明",
    takeaway: "有限 MDP 用一步联合概率刻画动作引发的状态变化与延迟奖励；同步 Bellman 更新从终点格逐轮向全图回传价值并更新贪心策略；当折扣率小于 1 时，Bellman 算子在无穷范数下将任意两价值向量间的距离按折扣率严格压缩至唯一不动点。",
    tags: ["有限 MDP", "泥地主例", "折扣回报", "Bellman 更新", "Banach 压缩映射"],
    beats: [
      /* ====================================================================
         Beat 1 (概念): 3×3 泥地 MDP：单局采样与期望回报
         ==================================================================== */
      {
        tag: "概念",
        title: "3×3 泥地 MDP：单局采样与期望回报",
        shortTitle: "泥地采样与期望回报",
        core: "从 $\\mathrm{S7}$ 出发按一步联合概率随机转移，每局折扣回报 $G_0 = \\gamma^{T-1}$ 汇入经验分布，样本均值 $\\bar{G}_N$ 收敛至解析期望 $q(\\mathrm{S7}, a)$",
        caption: "例 3.1 泥地网格：依次观察单局逐步折扣累计、多局经验直方图与样本均值收敛，以及两条路线的期望对比和翻转阈值。",
        steps: [
          {
            short: "单局采样过程",
            focus: "single",
            duration: 7.5,
            caption: "观察单局完整轨迹：$t=1$ 从 $\\mathrm{S7}$ 向上进入泥地 $\\mathrm{S4}$（$R_1=0$）；$t=2$ 抽样 $u < p_{\\mathrm{slip}}$ 原地打滑（$R_2=0$）；$t=3$ 抽样 $u \\ge p_{\\mathrm{slip}}$ 抵达终点 $\\mathrm{G}$（$R_3=+1$），本局回报为 $G_0 = \\sum_{t=1}^{3} \\gamma^{t-1} R_t = \\gamma^2$。",
            onEnter(sim, params) {
              clearBeat1Samples(sim);
              params.route = "mud";
              syncBeat1Dock(params);
              sim.mode = "guided";
              sim.guidedTime = 0;
              sim.guidedRecorded = false;
              sim.cell = [2, 2];
              sim.prevCell = [2, 2];
              sim.interp = 1;
            }
          },
          {
            short: "累积样本直方图",
            focus: "hist",
            duration: 7.5,
            caption: "重复独立采样多局并收集每局回报 $G_0 = \\gamma^{T-1}$：右上方直方图逐渐勾勒出折扣回报的经验分布，右下方样本均值 $\\bar{G}_N$ 随局数 $N$ 趋近解析期望 $q(\\mathrm{S7}, \\uparrow) = \\frac{\\gamma(1-p_{\\mathrm{slip}})}{1-\\gamma p_{\\mathrm{slip}}}$。",
            onEnter(sim, params) {
              sim.mode = "sample";
              sim.sampleAccum = 0;
              if (sim.countN < 3) {
                runBeat1Batch(sim, 3 - sim.countN, params, true);
              }
              sim.cell = [2, 2];
              sim.prevCell = [2, 2];
              sim.interp = 0.2;
              sim.tStep = 0;
              sim.slipsInEp = 0;
              sim.dryIdx = 0;
              sim.resetPause = 0;
            }
          },
          {
            short: "路线对比与阈值翻转",
            focus: "compare",
            duration: 7.0,
            caption: "对比 $\\mathrm{S7}$ 的两条路线：$\\gamma=0.90, p_{\\mathrm{slip}}=0.90$ 时，向上穿泥地期望 $q(\\mathrm{S7},\\uparrow)=\\frac{9}{19}\\approx 0.474$，向左绕干路确定 $6$ 步回报 $q(\\mathrm{S7},\\leftarrow)=0.9^5\\approx 0.590$；当 $p_{\\mathrm{slip}}$ 跨过阈值 $p_{\\mathrm{slip}}^\\star = \\frac{1-\\gamma^4}{1-\\gamma^5} \\approx 0.840$ 时最优路线翻转。",
            onEnter(sim, params) {
              sim.mode = "compare";
              if (sim.countN < 30) {
                runBeat1Batch(sim, 30 - sim.countN, params, false);
              }
            }
          },
          {
            short: "自由调节参数",
            focus: "free",
            duration: 7.0,
            caption: "自由探索模式：点击网格中 $\\mathrm{S7}$ 切换路线、点击 $\\mathrm{S4}$ 轮换打滑率，或拖动 $p_{\\mathrm{slip}}$ 与 $\\gamma$ 滑块并点击“走一步”“运行 50 局”，随时检验经验均值与解析期望的一致性。",
            onEnter(sim) {
              sim.mode = "free";
            }
          }
        ],
        controls: [
          {
            id: "pSlip",
            type: "slider",
            label: "泥地打滑 $p_{\\mathrm{slip}}$",
            min: 0.20, max: 0.95, step: 0.05, default: 0.90,
            format: v => v.toFixed(2)
          },
          {
            id: "gamma",
            type: "slider",
            label: "折扣率 $\\gamma$",
            min: 0.50, max: 0.95, step: 0.05, default: 0.90,
            format: v => v.toFixed(2)
          },
          {
            id: "route",
            type: "toggle",
            label: "$\\mathrm{S7}$ 路线",
            options: [
              { value: "mud", label: "向上穿泥地 ($\\uparrow$)" },
              { value: "dry", label: "向左绕干路 ($\\leftarrow$)" }
            ],
            default: "mud"
          },
          {
            id: "step1",
            type: "button",
            label: "走一步",
            onClick: (p, sim, h) => h.step(1)
          },
          {
            id: "batch50",
            type: "button",
            label: "运行 50 局",
            tone: "teal",
            onClick: (p, sim, h) => h.step(50)
          },
          {
            id: "reset",
            type: "button",
            label: "重置样本",
            tone: "gold",
            onClick: (p, sim, h) => {
              if (sim) clearBeat1Samples(sim);
              h.rerender();
            }
          }
        ],
        sim: {
          init(params) {
            return makeBeat1State(params, 24);
          },
          step(sim, dt, params, stepInfo) {
            if (!sim) return;
            const focus = (stepInfo && stepInfo.stepFocus) || sim.mode || "free";
            if (sim.lastEvent) sim.lastEvent.age += dt;
            if (sim.goalFlash > 0) sim.goalFlash = Math.max(0, sim.goalFlash - dt * 1.15);
            if (sim.slipFlash > 0) sim.slipFlash = Math.max(0, sim.slipFlash - dt * 1.25);
            if (sim.flying && sim.flying.active) {
              sim.flying.t += dt * 1.25;
              if (sim.flying.t >= 1) sim.flying.active = false;
            }

            // Step 1: Calm, deterministic single-episode walkthrough (S7 -> S4 -> slip -> G)
            if (focus === "single" && sim.mode === "guided") {
              const prevT = sim.guidedTime;
              sim.guidedTime = Math.min(7.5, sim.guidedTime + dt);
              const gt = sim.guidedTime;
              const pSlip = params.pSlip;
              const uSlip = Math.min(0.42, Math.max(0.05, pSlip * 0.45));
              const uGoal = Math.max(0.96, (1 + pSlip) * 0.5);

              if (gt < 1.0) {
                sim.prevCell = [2, 2];
                sim.cell = [2, 2];
                sim.interp = 1;
                sim.tStep = 0;
                sim.slipsInEp = 0;
              } else if (gt < 2.3) {
                sim.prevCell = [2, 2];
                sim.cell = [1, 2];
                sim.interp = Math.min(1, (gt - 1.0) / 1.05);
                sim.tStep = 1;
                sim.slipsInEp = 0;
                if (prevT < 1.0) {
                  sim.lastEvent = { type: "move", age: 0, text: "$t=1:\\; \\mathrm{S7}\\to\\mathrm{S4}$ ($R_1=0$)" };
                }
              } else if (gt < 4.1) {
                sim.prevCell = [1, 2];
                sim.cell = [1, 2];
                sim.interp = Math.min(1, (gt - 2.3) / 1.35);
                sim.tStep = 2;
                sim.slipsInEp = 1;
                if (prevT < 2.3) {
                  sim.slipFlash = 1;
                  sim.lastEvent = {
                    type: "slip", age: 0,
                    text: `$t=2:\\; u=${uSlip.toFixed(2)} < ${pSlip.toFixed(2)}$ 打滑 ($R_2=0$)`
                  };
                }
              } else if (gt < 5.7) {
                sim.prevCell = [1, 2];
                sim.cell = [0, 2];
                sim.interp = Math.min(1, (gt - 4.1) / 1.25);
                sim.tStep = 3;
                sim.slipsInEp = 1;
                if (prevT < 4.1) {
                  sim.goalFlash = 1;
                  sim.lastEvent = {
                    type: "goal", age: 0,
                    text: `$t=3:\\; u=${uGoal.toFixed(2)} \\ge ${pSlip.toFixed(2)}$ 抵达 $\\mathrm{G}$ ($R_3=+1$)`
                  };
                }
              } else {
                sim.prevCell = [0, 2];
                sim.cell = [0, 2];
                sim.interp = 1;
                sim.tStep = 3;
                sim.slipsInEp = 1;
                if (!sim.guidedRecorded) {
                  sim.guidedRecorded = true;
                  recordBeat1Return(sim, 3, 1, params.gamma, true);
                }
              }
              return;
            }

            // Step 2: Calm episode stream into histogram (~1 sample every 0.45s) alongside slow grid walk
            if (focus === "hist") {
              sim.sampleAccum += dt;
              if (sim.sampleAccum >= 0.45) {
                sim.sampleAccum -= 0.45;
                runBeat1Batch(sim, 1, params, true);
              }
            }

            // Calm, deliberate grid walk (~0.9s per step)
            if (sim.resetPause > 0) {
              sim.resetPause -= dt;
              if (sim.resetPause <= 0) {
                advanceBeat1Step(sim, params);
              }
              return;
            }
            const stepRate = 1.1; // ~0.91s per step
            sim.interp += dt * stepRate;
            if (sim.interp >= 1) {
              sim.interp = 1;
              advanceBeat1Step(sim, params);
            }
          },
          stepOnce(sim, params) {
            if (!sim) return;
            sim.mode = "free";
            sim.resetPause = 0;
            advanceBeat1Step(sim, params);
            sim.interp = 1;
            if (sim.flying) sim.flying.active = false;
          },
          runBatch(sim, n, params) {
            if (!sim) return;
            if (sim.mode === "guided") sim.mode = "sample";
            runBeat1Batch(sim, n, params, true);
          },
          onParamChange(sim) {
            if (!sim) return;
            const prevMode = sim.mode;
            clearBeat1Samples(sim);
            if (prevMode === "guided") {
              sim.mode = "guided";
            }
          }
        },
        render(g, progress, params, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const sim = ctx.sim || makeBeat1State(params, 24);
          const hKey = ctx.hoverKey || null;
          const stepFocus = ctx.isThumbnail ? "free" : (ctx.stepFocus || "free");
          const gamma = params.gamma;
          const pSlip = params.pSlip;
          const isMud = params.route === "mud";
          const isSingle = stepFocus === "single";
          const isCompare = stepFocus === "compare";
          const isFree = stepFocus === "free";

          // Exact analytical Example 3.1 quantities for current (gamma, pSlip)
          const vS4 = (1 - pSlip) / (1 - gamma * pSlip);
          const qUp = gamma * vS4;
          const qLeft = Math.pow(gamma, 5);
          const targetQ = isMud ? qUp : qLeft;
          const mudWins = qUp > qLeft;
          const pCross = (1 - Math.pow(gamma, 4)) / (1 - Math.pow(gamma, 5));
          const empMean = sim.countN > 0 ? sim.sumG / sim.countN : null;

          const vStatic = [
            [gamma, 1.0, 0.0],
            [Math.pow(gamma, 2), null, vS4],
            [Math.pow(gamma, 3), Math.pow(gamma, 4), targetQ]
          ];

          /* ---------- LEFT STAGE (x: 52..624): Clean 3x3 Mud Grid ---------- */
          S.richText(g, {
            x: 56, y: 156, w: 430, h: 32,
            text: `例 3.1 泥地网格（$\\gamma = ${gamma.toFixed(2)}$）`,
            fontSize: 18, weight: 800, color: P.navy
          });

          if (isFree) {
            mathPill(g, S, {
              x: 56, y: 202, w: 362, h: 25,
              text: "点击 $\\mathrm{S7}$ 切换路线 · 点击 $\\mathrm{S4}$ 轮换 $p_{\\mathrm{slip}}$",
              color: P.brand, bg: P.pale, fontSize: 12.6
            });
          } else {
            const stepHint = isSingle
              ? "步骤 ① 聚焦单局轨迹：观察每步时刻 $t$ 与折算奖励 $\\gamma^{t-1} R_t$"
              : stepFocus === "hist"
                ? "步骤 ② 持续重复采样：每局回报 $G_0$ 落入右侧直方图"
                : "步骤 ③ 对比两条路线：青色穿泥地 vs 紫色绕干路";
            S.richText(g, {
              x: 56, y: 189, w: 560, h: 26,
              text: stepHint, fontSize: 13.5, weight: 600, color: P.brand
            });
          }

          const gx = 74, gy = 224, cs = 148, pad = 6;
          const cellCenter = (r, c) => [gx + (c + 0.5) * cs, gy + (r + 0.5) * cs];

          g.appendChild(S.el("rect", {
            x: gx - 8, y: gy - 8, width: cs * 3 + 16, height: cs * 3 + 16, rx: 14,
            fill: "#F8FAFC", stroke: "#E2E8F0", "stroke-width": 1.2
          }));

          // Draw 3x3 tiles
          for (let r = 0; r < 3; r++) {
            for (let c = 0; c < 3; c++) {
              const cx = gx + c * cs + pad / 2;
              const cy = gy + r * cs + pad / 2;
              const w = cs - pad, h = cs - pad;
              const [mx, my] = cellCenter(r, c);
              const isWall = r === 1 && c === 1;
              const isGoal = r === 0 && c === 2;
              const isMudCell = r === 1 && c === 2;
              const isStart = r === 2 && c === 2;
              const onSingleCol = c === 2;
              const tileOpacity = isSingle && !onSingleCol && !isWall ? 0.45 : 1;
              const tileG = S.el("g", { opacity: tileOpacity });

              let fill = P.white;
              let stroke = "#CBD5E1";
              let sw = 1.5;
              if (isWall) {
                fill = "#1E293B";
                stroke = "#0F172A";
              } else if (isGoal) {
                fill = P.goldPale;
                stroke = P.goldLight;
                sw = 2.4;
              } else if (isMudCell) {
                fill = "#FEF3C7";
                stroke = hKey === "mud" ? P.red : P.gold;
                sw = hKey === "mud" ? 3.2 : 2.3;
              } else {
                const v = vStatic[r][c] || 0;
                const a = (0.04 + S.clamp(v, 0, 1) * 0.18).toFixed(2);
                fill = `rgba(30,64,175,${a})`;
                if (isStart) {
                  stroke = P.brand;
                  sw = 2.4;
                }
              }

              tileG.appendChild(S.el("rect", {
                x: cx, y: cy, width: w, height: h, rx: 11,
                fill, stroke, "stroke-width": sw
              }));

              if (isWall) {
                for (let k = -2; k <= 4; k++) {
                  const x1 = cx + Math.max(0, k * 28);
                  const y1 = cy + Math.max(0, -k * 28);
                  const x2 = cx + Math.min(w, k * 28 + h);
                  const y2 = cy + Math.min(h, h - k * 28);
                  if (x1 < cx + w && y1 < cy + h && x2 > cx && y2 > cy) {
                    tileG.appendChild(S.el("line", {
                      x1, y1, x2, y2, stroke: "#334155", "stroke-width": 1.5, opacity: 0.6
                    }));
                  }
                }
                tileG.appendChild(S.el("text", {
                  x: mx, y: my + 7, fill: "#CBD5E1",
                  "font-size": 19, "font-weight": 800, "text-anchor": "middle"
                }, "墙"));
              } else if (isGoal) {
                tileG.appendChild(S.el("circle", {
                  cx: mx, cy: my, r: 46 + sim.goalFlash * 14,
                  fill: "url(#glow-gold)", opacity: 0.72 + sim.goalFlash * 0.25
                }));
                S.richText(tileG, {
                  x: cx + 10, y: cy + 8, w: w - 20, h: 24,
                  text: "$\\mathrm{G}$ 终点", fontSize: 13.8, weight: 800, color: P.gold
                });
                S.tex(tileG, {
                  x: cx + 6, y: my - 18, w: w - 12, h: 36,
                  tex: "R = +1", fontSize: 21, color: P.gold
                });
                tileG.appendChild(S.el("text", {
                  x: mx, y: cy + h - 13, fill: P.muted,
                  "font-size": 12.2, "font-weight": 600, "text-anchor": "middle"
                }, "终止状态"));
              } else if (isMudCell) {
                if (sim.slipFlash > 0.05) {
                  tileG.appendChild(S.el("circle", {
                    cx: mx, cy: my, r: 24 + (1 - sim.slipFlash) * 32,
                    fill: "none", stroke: P.redLight, "stroke-width": 2.8,
                    opacity: sim.slipFlash * 0.85
                  }));
                }
                S.richText(tileG, {
                  x: cx + 10, y: cy + 8, w: w - 20, h: 24,
                  text: "$\\mathrm{S4}$ 泥地", fontSize: 13.8, weight: 800, color: P.gold
                });
                S.tex(tileG, {
                  x: cx + 6, y: my - 16, w: w - 12, h: 32,
                  tex: `v = ${vS4.toFixed(3)}`, fontSize: 16.5, color: P.navy
                });
                S.richText(tileG, {
                  x: cx + 6, y: cy + h - 29, w: w - 12, h: 24,
                  text: isFree ? `$p_{\\mathrm{slip}}=${pSlip.toFixed(2)}$ (可点)` : `$p_{\\mathrm{slip}}=${pSlip.toFixed(2)}$`,
                  fontSize: 12.2, weight: 700, color: P.gold, align: "center"
                });
                S.clickable(tileG, () => {
                  const curIdx = MUD_SLIP_CYCLES.findIndex(v => Math.abs(v - params.pSlip) < 0.04);
                  params.pSlip = MUD_SLIP_CYCLES[(curIdx + 1) % MUD_SLIP_CYCLES.length];
                  clearBeat1Samples(sim);
                  syncBeat1Dock(params);
                  if (ctx.rerender) ctx.rerender();
                });
                S.hoverable(tileG, "mud", ctx);
              } else {
                S.richText(tileG, {
                  x: cx + 10, y: cy + 8, w: w - 20, h: 24,
                  text: isStart ? "$\\mathrm{S7}$ 起点" : `$${GRID_TEX[r][c]}$`,
                  fontSize: 13.8, weight: 800, color: isStart ? P.brand : P.slate
                });
                S.tex(tileG, {
                  x: cx + 6, y: my - 16, w: w - 12, h: 32,
                  tex: vStatic[r][c].toFixed(3), fontSize: 17, color: P.navy
                });
                if (isStart) {
                  S.richText(tileG, {
                    x: cx + 4, y: cy + h - 29, w: w - 8, h: 24,
                    text: isMud ? "当前 $\\uparrow$ 穿泥地" : "当前 $\\leftarrow$ 绕干路",
                    fontSize: 12, weight: 700, color: P.brand, align: "center"
                  });
                  S.clickable(tileG, () => {
                    params.route = params.route === "mud" ? "dry" : "mud";
                    clearBeat1Samples(sim);
                    syncBeat1Dock(params);
                    if (ctx.rerender) ctx.rerender();
                  });
                }
              }
              g.appendChild(tileG);
            }
          }

          // Route paths: in Step 3 show BOTH routes clearly; otherwise show active route
          const mudPts = [cellCenter(2, 2), cellCenter(1, 2), cellCenter(0, 2)];
          const dryPts = DRY_PATH.map(([rr, cc]) => cellCenter(rr, cc));
          const toPathD = pts => pts.map((pt, i) => `${i === 0 ? "M" : "L"} ${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`).join(" ");

          if (isCompare) {
            g.appendChild(S.el("path", {
              d: toPathD(dryPts), fill: "none", stroke: P.purple,
              "stroke-width": 4.2, "stroke-dasharray": "9 6",
              "stroke-linecap": "round", "stroke-linejoin": "round",
              opacity: 0.72, "pointer-events": "none"
            }));
            g.appendChild(S.el("path", {
              d: toPathD(mudPts), fill: "none", stroke: P.teal,
              "stroke-width": 4.2, "stroke-dasharray": "9 6",
              "stroke-linecap": "round", "stroke-linejoin": "round",
              opacity: 0.78, "pointer-events": "none"
            }));
          } else {
            g.appendChild(S.el("path", {
              d: toPathD(isMud ? mudPts : dryPts), fill: "none",
              stroke: isMud ? P.teal : P.purple,
              "stroke-width": hKey === "path" ? 5.5 : 3.4,
              "stroke-dasharray": "9 6",
              "stroke-linecap": "round", "stroke-linejoin": "round",
              opacity: hKey === "path" ? 0.85 : 0.45,
              "pointer-events": "none"
            }));
          }

          // Self-loop arrow right outside S4 showing p_slip
          const [s4x, s4y] = cellCenter(1, 2);
          const loopX = gx + 3 * cs - 2;
          const mudHot = hKey === "mud" || sim.slipFlash > 0.15;
          g.appendChild(S.el("path", {
            d: `M ${loopX} ${s4y - 26} C ${loopX + 62} ${s4y - 42}, ${loopX + 62} ${s4y + 42}, ${loopX} ${s4y + 26}`,
            fill: "none",
            stroke: mudHot ? P.red : P.gold,
            "stroke-width": mudHot ? 3.4 : 2.3,
            "marker-end": mudHot ? "url(#arr-red)" : "url(#arr-gold)"
          }));
          S.mathLabel(g, {
            x: loopX + 46, y: s4y - 42, w: 120, h: 26,
            tex: `p_{\\mathrm{slip}}=${pSlip.toFixed(2)}`, size: 12.8,
            color: mudHot ? P.red : P.gold
          });
          S.richText(g, {
            x: loopX - 2, y: s4y + 38, w: 108, h: 24,
            text: "打滑 $R=0$", fontSize: 12, weight: 700, color: P.muted, align: "center"
          });

          // Smoothly interpolated living agent token (with calm rebound arc on slip)
          const pA = cellCenter(sim.prevCell[0], sim.prevCell[1]);
          const pB = cellCenter(sim.cell[0], sim.cell[1]);
          let ax = S.lerp(pA[0], pB[0], S.easeInOut(sim.interp));
          let ay = S.lerp(pA[1], pB[1], S.easeInOut(sim.interp));
          if (sim.prevCell[0] === 1 && sim.prevCell[1] === 2 && sim.cell[0] === 1 && sim.cell[1] === 2 && sim.interp < 1) {
            const bounce = Math.sin(sim.interp * Math.PI);
            ay -= bounce * 34;
            ax += Math.sin(sim.interp * Math.PI * 2) * 6;
          }
          g.appendChild(S.el("circle", {
            cx: ax, cy: ay, r: 28, fill: "url(#glow-teal)", "pointer-events": "none"
          }));
          g.appendChild(S.el("circle", {
            cx: ax, cy: ay, r: 15, fill: P.teal, stroke: P.white, "stroke-width": 3,
            filter: "url(#rlm-shadow)", "pointer-events": "none"
          }));
          g.appendChild(S.el("circle", {
            cx: ax, cy: ay, r: 4.2, fill: P.white, "pointer-events": "none"
          }));

          // Floating micro feedback on slip or goal (KaTeX)
          if (sim.lastEvent && sim.lastEvent.age < 1.55 && sim.lastEvent.type !== "move") {
            const evOp = S.clamp(1 - sim.lastEvent.age / 1.55, 0, 1);
            const evCol = sim.lastEvent.type === "goal" ? P.green : P.red;
            const evY = (sim.lastEvent.type === "goal" ? cellCenter(0, 2)[1] - 58 : s4y - 60) - sim.lastEvent.age * 10;
            S.richText(g, {
              x: s4x - 135, y: evY, w: 270, h: 28,
              text: sim.lastEvent.text, fontSize: 13, weight: 800,
              color: evCol, align: "center", opacity: evOp,
              bg: P.white, border: evCol, rx: 7, pad: 2
            });
          }

          // Below-grid panel (y: 684..758): Step 1 shows 3-step trajectory trace; Steps 2-4 show concise summary
          if (isSingle && sim.mode === "guided") {
            const gt = sim.guidedTime;
            const g2 = (gamma * gamma).toFixed(3);
            const stepCards = [
              { active: gt >= 1.0, done: gt >= 2.3, t: "$t=1$", desc: "$\\mathrm{S7}\\to\\mathrm{S4}$", rew: "$\\gamma^0 R_1 = 0$", col: P.brand, bg: P.pale },
              { active: gt >= 2.3, done: gt >= 4.1, t: "$t=2$ 打滑", desc: "$u < p_{\\mathrm{slip}}$", rew: "$\\gamma^1 R_2 = 0$", col: P.gold, bg: P.goldPale },
              { active: gt >= 4.1, done: gt >= 5.7, t: "$t=3$ 抵达", desc: "$\\mathrm{S4}\\to\\mathrm{G}$", rew: `$\\gamma^2 R_3 = ${g2}$`, col: P.teal, bg: P.tealPale },
              { active: gt >= 5.7, done: true, t: "单局回报", desc: "$G_0 = \\sum \\gamma^{t-1} R_t$", rew: `$G_0 = ${g2}$`, col: P.green, bg: P.greenPale }
            ];
            stepCards.forEach((sc, idx) => {
              const bx = 56 + idx * 144, bw = 136, by = 684, bh = 74;
              const cg = S.el("g", { opacity: sc.active ? 1 : 0.30 });
              cg.appendChild(S.el("rect", {
                x: bx, y: by, width: bw, height: bh, rx: 9,
                fill: sc.active ? sc.bg : "#F8FAFC",
                stroke: sc.active ? sc.col : "#CBD5E1",
                "stroke-width": sc.active && !sc.done ? 2.4 : 1.3
              }));
              S.richText(cg, {
                x: bx + 6, y: by + 5, w: bw - 12, h: 22,
                text: sc.t, fontSize: 12.5, weight: 800, color: sc.col, align: "center"
              });
              S.richText(cg, {
                x: bx + 6, y: by + 26, w: bw - 12, h: 21,
                text: sc.desc, fontSize: 11.8, weight: 600, color: P.slate, align: "center"
              });
              S.richText(cg, {
                x: bx + 6, y: by + 48, w: bw - 12, h: 22,
                text: sc.rew, fontSize: 12.2, weight: 800, color: P.navy, align: "center"
              });
              g.appendChild(cg);
            });
          } else {
            g.appendChild(S.el("rect", {
              x: 56, y: 688, width: 566, height: 68, rx: 10,
              fill: "#F8FAFC", stroke: "#E2E8F0", "stroke-width": 1.2
            }));
            const epText = sim.lastCompleted
              ? `上局步数 $T=${sim.lastCompleted.T}$（打滑 $${sim.lastCompleted.slips}$ 次）$\\Rightarrow G_0 = ${gamma.toFixed(2)}^{${sim.lastCompleted.T - 1}} = ${sim.lastCompleted.G.toFixed(3)}$`
              : `当前步数 $t=${sim.tStep}$（已打滑 $${sim.slipsInEp}$ 次），抵达 $\\mathrm{G}$ 后结算 $G_0$`;
            S.richText(g, {
              x: 72, y: 696, w: 536, h: 26,
              text: epText, fontSize: 13.8, weight: 700, color: P.navy
            });
            const optText = mudWins
              ? `当前解析最优：向上穿泥地（$${qUp.toFixed(3)} > ${qLeft.toFixed(3)}$，翻转阈值 $p_{\\mathrm{slip}}^\\star \\approx ${pCross.toFixed(3)}$）`
              : `当前解析最优：向左绕干路（$${qLeft.toFixed(3)} \\ge ${qUp.toFixed(3)}$，翻转阈值 $p_{\\mathrm{slip}}^\\star \\approx ${pCross.toFixed(3)}$）`;
            S.richText(g, {
              x: 72, y: 724, w: 536, h: 26,
              text: optText, fontSize: 13.2, weight: 700, color: mudWins ? P.teal : P.brand
            });
          }

          /* ---------- VERTICAL DIVIDER ---------- */
          g.appendChild(S.el("line", {
            x1: 644, y1: 158, x2: 644, y2: 758, stroke: P.rule, "stroke-width": 1.2
          }));

          /* ---------- RIGHT STAGE (x: 668..1548): Histogram + Convergence / Comparison ---------- */
          const rightDimmed = isSingle && sim.countN <= 1;
          const rightG = S.el("g", { opacity: rightDimmed ? 0.26 : 1 });

          // --- Top Right: Empirical Discounted Return Histogram ---
          const hx = 724, hy = 212, hw = 812, hh = 190;
          const hsx = v => hx + S.clamp(v, 0, 1) * hw;

          S.richText(rightG, {
            x: 672, y: 156, w: 540, h: 32,
            text: "样本折扣回报 $G_0 = \\gamma^{T-1}$ 经验直方图",
            fontSize: 17.5, weight: 800, color: P.navy
          });
          mathPill(rightG, S, {
            x: 1536, y: 171, anchor: "end", w: 154, h: 26,
            text: `已采样 $N = ${sim.countN}$ 局`,
            color: P.teal, bg: P.tealPale, fontSize: 13
          });

          const maxBinCount = Math.max(1, ...sim.bins);
          const maxProp = sim.countN > 0 ? Math.min(1, Math.max(0.25, (maxBinCount / sim.countN) * 1.18)) : 0.5;
          for (let i = 0; i <= 4; i++) {
            const frac = i / 4;
            const yy = hy + hh - frac * hh;
            rightG.appendChild(S.el("line", { x1: hx, y1: yy, x2: hx + hw, y2: yy, stroke: "#F1F5F9", "stroke-width": 1 }));
            rightG.appendChild(S.el("text", {
              x: hx - 8, y: yy + 4, fill: P.subtle, "font-size": 12, "text-anchor": "end"
            }, Math.round(frac * maxProp * 100) + "%"));
          }
          for (let i = 0; i <= 5; i++) {
            const v = i * 0.2;
            const xx = hsx(v);
            rightG.appendChild(S.el("line", { x1: xx, y1: hy + hh, x2: xx, y2: hy + hh + 5, stroke: P.slate, "stroke-width": 1.2 }));
            rightG.appendChild(S.el("text", {
              x: xx, y: hy + hh + 19, fill: P.subtle, "font-size": 12.2, "text-anchor": "middle"
            }, v.toFixed(1)));
          }
          rightG.appendChild(S.el("line", { x1: hx, y1: hy, x2: hx, y2: hy + hh, stroke: P.slate, "stroke-width": 1.5 }));
          rightG.appendChild(S.el("line", { x1: hx, y1: hy + hh, x2: hx + hw, y2: hy + hh, stroke: P.slate, "stroke-width": 1.5 }));
          rightG.appendChild(S.el("text", {
            x: hx - 42, y: hy - 8, fill: P.muted, "font-size": 12.5, "font-weight": 600
          }, "频率占比"));
          S.richText(rightG, {
            x: hx + hw / 2 - 120, y: hy + hh + 22, w: 240, h: 24,
            text: "单局折扣回报 $G_0$", fontSize: 13, weight: 600, color: P.muted, align: "center"
          });

          // Histogram bars
          const bw = hw / HIST_BINS;
          if (sim.countN > 0) {
            for (let b = 0; b < HIST_BINS; b++) {
              const cnt = sim.bins[b];
              if (cnt <= 0) continue;
              const prop = cnt / sim.countN;
              const bh = S.clamp((prop / maxProp) * hh, 3, hh);
              const bx = hx + b * bw + 2.5;
              const isRecent = b === sim.lastBinIdx;
              rightG.appendChild(S.el("rect", {
                x: bx, y: hy + hh - bh, width: Math.max(4, bw - 5), height: bh, rx: 4,
                fill: isMud ? (isRecent ? P.teal : P.brandLight) : P.purple,
                "fill-opacity": hKey === "path" ? 0.90 : (isRecent ? 0.86 : 0.62),
                stroke: isRecent ? P.navy : "none", "stroke-width": isRecent ? 1.2 : 0
              }));
            }
          } else {
            S.richText(rightG, {
              x: hx + 80, y: hy + hh / 2 - 14, w: hw - 160, h: 28,
              text: "等待采样完成：每局回报 $G_0 = \\gamma^{T-1}$ 将逐一落入此处",
              fontSize: 14, weight: 600, color: P.subtle, align: "center"
            });
          }

          // Analytical vertical lines q(S7, up) and q(S7, left) with KaTeX collision-free labels
          const xUp = hsx(qUp);
          const xLeft = hsx(qLeft);
          const closeLines = Math.abs(xUp - xLeft) < 178;
          const upOnLeft = xUp <= xLeft;

          rightG.appendChild(S.el("line", {
            x1: xUp, y1: hy - 2, x2: xUp, y2: hy + hh,
            stroke: P.brand, "stroke-width": (hKey === "qUp" || isCompare) ? 3.0 : 2.2, "stroke-dasharray": "7 4"
          }));
          S.mathLabel(rightG, {
            x: closeLines ? (upOnLeft ? xUp - 6 : xUp + 6) : xUp + 6,
            y: hy + 16, w: 175, h: 26,
            tex: `q(\\mathrm{S7},\\uparrow)=${qUp.toFixed(3)}`,
            size: 12.6, color: P.brand,
            anchor: closeLines && upOnLeft ? "end" : "start"
          });

          rightG.appendChild(S.el("line", {
            x1: xLeft, y1: hy - 2, x2: xLeft, y2: hy + hh,
            stroke: P.purple, "stroke-width": (hKey === "qLeft" || isCompare) ? 3.0 : 2.1, "stroke-dasharray": "5 4"
          }));
          S.mathLabel(rightG, {
            x: closeLines ? (upOnLeft ? xLeft + 6 : xLeft - 6) : xLeft + 6,
            y: closeLines ? hy + 16 : hy + 40, w: 175, h: 26,
            tex: `q(\\mathrm{S7},\\leftarrow)=${qLeft.toFixed(3)}`,
            size: 12.6, color: P.purple,
            anchor: closeLines && !upOnLeft ? "end" : "start"
          });

          // Empirical sample mean marker
          if (empMean !== null) {
            const xMean = hsx(empMean);
            rightG.appendChild(S.el("line", {
              x1: xMean, y1: hy, x2: xMean, y2: hy + hh,
              stroke: P.teal, "stroke-width": 2.4
            }));
            rightG.appendChild(S.el("path", {
              d: `M ${xMean - 6} ${hy - 7} L ${xMean + 6} ${hy - 7} L ${xMean} ${hy + 2} Z`,
              fill: P.teal
            }));
            S.mathLabel(rightG, {
              x: S.clamp(xMean, hx + 86, hx + hw - 86), y: hy - 18, w: 185, h: 26,
              tex: `\\bar{G}_N = ${empMean.toFixed(3)}`, size: 12.8, color: P.teal
            });
          }

          // --- Bottom Right (y: 468..758): Step 3 shows Route Crossover Plot; Steps 1/2/4 show Sample Mean Convergence ---
          const cx0 = 724, cy0 = 516, cw = 812, ch = 186;

          if (isCompare) {
            // STEP 3 SPOTLIGHT: Route Expectation vs p_slip & Exact Crossover Threshold
            S.richText(rightG, {
              x: 672, y: 466, w: 540, h: 32,
              text: "两条路线期望回报对比与翻转阈值 $p_{\\mathrm{slip}}^\\star$",
              fontSize: 17.5, weight: 800, color: P.navy
            });
            mathPill(rightG, S, {
              x: 1536, y: 480, anchor: "end", w: 280, h: 26,
              text: `翻转阈值 $p_{\\mathrm{slip}}^\\star = \\frac{1-\\gamma^4}{1-\\gamma^5} \\approx ${pCross.toFixed(3)}$`,
              color: P.red, bg: P.redPale, fontSize: 12.6
            });

            const pMin = 0.20, pMax = 1.00;
            const psx = pv => cx0 + ((S.clamp(pv, pMin, pMax) - pMin) / (pMax - pMin)) * cw;
            const psy = val => cy0 + ch - S.clamp(val, 0, 1) * ch;

            // Shaded winning regions left/right of pCross
            const xCross = psx(pCross);
            rightG.appendChild(S.el("rect", {
              x: cx0, y: cy0, width: Math.max(0, xCross - cx0), height: ch,
              fill: P.tealLight, "fill-opacity": 0.07
            }));
            rightG.appendChild(S.el("rect", {
              x: xCross, y: cy0, width: Math.max(0, cx0 + cw - xCross), height: ch,
              fill: P.purple, "fill-opacity": 0.06
            }));

            for (let i = 0; i <= 4; i++) {
              const v = i * 0.25;
              const yy = psy(v);
              rightG.appendChild(S.el("line", { x1: cx0, y1: yy, x2: cx0 + cw, y2: yy, stroke: "#F1F5F9", "stroke-width": 1 }));
              rightG.appendChild(S.el("text", { x: cx0 - 8, y: yy + 4, fill: P.subtle, "font-size": 12, "text-anchor": "end" }, v.toFixed(2)));
            }
            [0.2, 0.4, 0.6, 0.8, 1.0].forEach(pv => {
              const xx = psx(pv);
              rightG.appendChild(S.el("line", { x1: xx, y1: cy0 + ch, x2: xx, y2: cy0 + ch + 5, stroke: P.slate, "stroke-width": 1.2 }));
              rightG.appendChild(S.el("text", { x: xx, y: cy0 + ch + 19, fill: P.subtle, "font-size": 12.2, "text-anchor": "middle" }, pv.toFixed(1)));
            });
            rightG.appendChild(S.el("line", { x1: cx0, y1: cy0, x2: cx0, y2: cy0 + ch, stroke: P.slate, "stroke-width": 1.5 }));
            rightG.appendChild(S.el("line", { x1: cx0, y1: cy0 + ch, x2: cx0 + cw, y2: cy0 + ch, stroke: P.slate, "stroke-width": 1.5 }));

            S.mathLabel(rightG, {
              x: cx0 - 8, y: cy0 - 12, w: 120, h: 24, tex: "q(\\mathrm{S7}, a)", size: 13, color: P.muted, anchor: "end"
            });
            S.richText(rightG, {
              x: cx0 + cw / 2 - 120, y: cy0 + ch + 22, w: 240, h: 24,
              text: "泥地打滑概率 $p_{\\mathrm{slip}}$", fontSize: 13, weight: 600, color: P.muted, align: "center"
            });

            // Horizontal purple line: q(S7, left) = gamma^5
            const yDry = psy(qLeft);
            rightG.appendChild(S.el("line", {
              x1: cx0, y1: yDry, x2: cx0 + cw, y2: yDry,
              stroke: P.purple, "stroke-width": 2.8, "stroke-dasharray": "7 4"
            }));
            S.richText(rightG, {
              x: cx0 + 12, y: Math.max(cy0 + 4, yDry - 26), w: 270, h: 24,
              text: `向左绕干路：$q(\\mathrm{S7},\\leftarrow) = \\gamma^5 = ${qLeft.toFixed(3)}$`,
              fontSize: 12.8, weight: 700, color: P.purple
            });

            // Teal/Blue curve: q(S7, up) = gamma(1-p)/(1-gamma p)
            const curvePts = [];
            for (let i = 0; i <= 80; i++) {
              const pv = pMin + (i / 80) * (pMax - pMin);
              const qv = (gamma * (1 - pv)) / (1 - gamma * pv);
              curvePts.push([psx(pv), psy(qv)]);
            }
            rightG.appendChild(S.el("path", {
              d: curvePts.map((pt, i) => `${i === 0 ? "M" : "L"} ${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`).join(" "),
              fill: "none", stroke: P.brand, "stroke-width": 3.2, "stroke-linecap": "round"
            }));
            S.richText(rightG, {
              x: cx0 + 12, y: cy0 + 8, w: 300, h: 26,
              text: "向上穿泥地：$q(\\mathrm{S7},\\uparrow) = \\frac{\\gamma(1-p_{\\mathrm{slip}})}{1-\\gamma p_{\\mathrm{slip}}}$",
              fontSize: 12.8, weight: 700, color: P.brand
            });

            // Crossover threshold marker
            rightG.appendChild(S.el("line", {
              x1: xCross, y1: cy0, x2: xCross, y2: cy0 + ch,
              stroke: P.red, "stroke-width": 2.2, "stroke-dasharray": "5 4"
            }));
            rightG.appendChild(S.el("circle", {
              cx: xCross, cy: yDry, r: 7, fill: P.red, stroke: P.white, "stroke-width": 2.2
            }));
            S.mathLabel(rightG, {
              x: S.clamp(xCross - 10, cx0 + 120, cx0 + cw - 120), y: cy0 + ch - 18, w: 180, h: 26,
              tex: `p_{\\mathrm{slip}}^\\star \\approx ${pCross.toFixed(3)}`,
              size: 13, color: P.red, anchor: "end", bg: P.redPale, border: P.red
            });

            // Current pSlip marker on both curves
            const xCur = psx(pSlip);
            rightG.appendChild(S.el("line", {
              x1: xCur, y1: cy0, x2: xCur, y2: cy0 + ch,
              stroke: P.teal, "stroke-width": 1.8, "stroke-dasharray": "3 3"
            }));
            rightG.appendChild(S.el("circle", {
              cx: xCur, cy: psy(qUp), r: 6, fill: P.brand, stroke: P.white, "stroke-width": 2
            }));
            rightG.appendChild(S.el("circle", {
              cx: xCur, cy: yDry, r: 6, fill: P.purple, stroke: P.white, "stroke-width": 2
            }));
            S.richText(rightG, {
              x: cx0 + 12, y: cy0 + ch - 30, w: 230, h: 24,
              text: "左区：向上穿泥地更优", fontSize: 12.5, weight: 700, color: P.teal
            });
            S.richText(rightG, {
              x: cx0 + cw - 150, y: cy0 + 8, w: 144, h: 24,
              text: "右区：绕干路更优", fontSize: 12.5, weight: 700, color: P.purple, align: "right"
            });
          } else {
            // STEPS 1, 2, 4: Running Sample Mean Convergence Curve
            S.richText(rightG, {
              x: 672, y: 466, w: 500, h: 32,
              text: "样本均值 $\\bar{G}_N$ 随局数 $N$ 收敛至解析期望",
              fontSize: 17.5, weight: 800, color: P.navy
            });

            const errDiff = empMean !== null ? Math.abs(empMean - targetQ) : null;
            mathPill(rightG, S, {
              x: 1536, y: 480, anchor: "end", w: empMean !== null ? 336 : 178, h: 26,
              text: empMean !== null
                ? `$\\bar{G}_N = ${empMean.toFixed(3)} \\;\\vert\\; $真值 $${targetQ.toFixed(3)}$（误差 $${errDiff.toFixed(3)}$）`
                : `解析真值 $${targetQ.toFixed(3)}$`,
              color: P.brand, bg: P.pale, fontSize: 12.5
            });

            const maxN = Math.max(20, sim.countN);
            const csx = n => cx0 + (S.clamp(n, 0, maxN) / maxN) * cw;
            const csy = v => cy0 + ch - S.clamp(v, 0, 1) * ch;

            for (let i = 0; i <= 4; i++) {
              const v = i * 0.25;
              const yy = csy(v);
              rightG.appendChild(S.el("line", { x1: cx0, y1: yy, x2: cx0 + cw, y2: yy, stroke: "#F1F5F9", "stroke-width": 1 }));
              rightG.appendChild(S.el("text", { x: cx0 - 8, y: yy + 4, fill: P.subtle, "font-size": 12, "text-anchor": "end" }, v.toFixed(2)));
            }
            for (let i = 0; i <= 4; i++) {
              const nVal = Math.round((i / 4) * maxN);
              const xx = csx(nVal);
              rightG.appendChild(S.el("line", { x1: xx, y1: cy0 + ch, x2: xx, y2: cy0 + ch + 5, stroke: P.slate, "stroke-width": 1.2 }));
              rightG.appendChild(S.el("text", { x: xx, y: cy0 + ch + 19, fill: P.subtle, "font-size": 12.2, "text-anchor": "middle" }, String(nVal)));
            }
            rightG.appendChild(S.el("line", { x1: cx0, y1: cy0, x2: cx0, y2: cy0 + ch, stroke: P.slate, "stroke-width": 1.5 }));
            rightG.appendChild(S.el("line", { x1: cx0, y1: cy0 + ch, x2: cx0 + cw, y2: cy0 + ch, stroke: P.slate, "stroke-width": 1.5 }));

            S.mathLabel(rightG, {
              x: cx0 - 10, y: cy0 - 12, w: 72, h: 24, tex: "\\bar{G}_N", size: 13.5, color: P.muted, anchor: "end"
            });
            S.richText(rightG, {
              x: cx0 + cw / 2 - 120, y: cy0 + ch + 22, w: 240, h: 24,
              text: "已完成采样局数 $N$", fontSize: 13, weight: 600, color: P.muted, align: "center"
            });

            const bandTop = csy(Math.min(1, targetQ + 0.03));
            const bandBot = csy(Math.max(0, targetQ - 0.03));
            rightG.appendChild(S.el("rect", {
              x: cx0, y: bandTop, width: cw, height: Math.max(2, bandBot - bandTop),
              fill: isMud ? P.brandLight : P.purple, "fill-opacity": 0.09
            }));

            const altQ = isMud ? qLeft : qUp;
            const yAlt = csy(altQ);
            const yTgt = csy(targetQ);
            rightG.appendChild(S.el("line", {
              x1: cx0, y1: yAlt, x2: cx0 + cw, y2: yAlt,
              stroke: isMud ? P.purple : P.brand, "stroke-width": 1.5, "stroke-dasharray": "4 4", opacity: 0.55
            }));
            rightG.appendChild(S.el("line", {
              x1: cx0, y1: yTgt, x2: cx0 + cw, y2: yTgt,
              stroke: isMud ? P.brand : P.purple, "stroke-width": 2.3, "stroke-dasharray": "7 4"
            }));

            const yClose = Math.abs(yTgt - yAlt) < 28;
            const tgtLabelY = yClose ? (yTgt <= yAlt ? yTgt - 24 : yTgt + 4) : yTgt - 24;
            const altLabelY = yClose ? (yAlt < yTgt ? yAlt - 24 : yAlt + 4) : yAlt - 24;
            S.richText(rightG, {
              x: cx0 + cw - 280, y: S.clamp(tgtLabelY, cy0 + 2, cy0 + ch - 26), w: 274, h: 24,
              text: isMud ? `当前真值 $q(\\mathrm{S7},\\uparrow)=${qUp.toFixed(3)}$` : `当前真值 $q(\\mathrm{S7},\\leftarrow)=${qLeft.toFixed(3)}$`,
              fontSize: 12.5, weight: 800, color: isMud ? P.brand : P.purple, align: "right"
            });
            S.richText(rightG, {
              x: cx0 + 8, y: S.clamp(altLabelY, cy0 + 2, cy0 + ch - 26), w: 260, h: 24,
              text: isMud ? `对比绕干路 $q(\\mathrm{S7},\\leftarrow)=${qLeft.toFixed(3)}$` : `对比穿泥地 $q(\\mathrm{S7},\\uparrow)=${qUp.toFixed(3)}$`,
              fontSize: 12.2, weight: 700, color: isMud ? P.purple : P.brand, opacity: 0.82
            });

            if (sim.meanHistory.length >= 2) {
              const dCurve = sim.meanHistory
                .map((pt, i) => `${i === 0 ? "M" : "L"} ${csx(pt[0]).toFixed(1)} ${csy(pt[1]).toFixed(1)}`)
                .join(" ");
              rightG.appendChild(S.el("path", {
                d: dCurve, fill: "none", stroke: P.teal, "stroke-width": 2.8,
                "stroke-linecap": "round", "stroke-linejoin": "round"
              }));
              const last = sim.meanHistory[sim.meanHistory.length - 1];
              rightG.appendChild(S.el("circle", {
                cx: csx(last[0]), cy: csy(last[1]), r: 5.5,
                fill: P.teal, stroke: P.white, "stroke-width": 2
              }));
            } else if (sim.meanHistory.length === 1) {
              const pt = sim.meanHistory[0];
              rightG.appendChild(S.el("circle", {
                cx: csx(pt[0]), cy: csy(pt[1]), r: 5.5,
                fill: P.teal, stroke: P.white, "stroke-width": 2
              }));
            }
          }

          g.appendChild(rightG);

          if (rightDimmed) {
            mathPill(g, S, {
              x: 1120, y: 454, anchor: "middle", w: 320, h: 34,
              text: "步骤 ② 将展示多局回报分布与均值收敛",
              color: P.slate, bg: "#F8FAFC", fontSize: 13.5, strokeOpacity: 0.5
            });
          }

          // Flying return particle arcing from Goal G into Histogram bin
          if (sim.flying && sim.flying.active && !ctx.isThumbnail) {
            const [gpx, gpy] = cellCenter(0, 2);
            const tx = hx + (sim.flying.binIdx + 0.5) * bw;
            const ty = hy + hh - 24;
            const u = S.easeInOut(sim.flying.t);
            const qx = (gpx + tx) * 0.5;
            const qy = Math.min(gpy, ty) - 90;
            const px = (1 - u) * (1 - u) * gpx + 2 * (1 - u) * u * qx + u * u * tx;
            const py = (1 - u) * (1 - u) * gpy + 2 * (1 - u) * u * qy + u * u * ty;
            g.appendChild(S.el("circle", { cx: px, cy: py, r: 15, fill: "url(#glow-gold)", "pointer-events": "none" }));
            g.appendChild(S.el("circle", {
              cx: px, cy: py, r: 6.2, fill: P.goldLight, stroke: P.white, "stroke-width": 2, "pointer-events": "none"
            }));
          }

          /* ---------- BOTTOM LINKED EQUATION STRIP (KaTeX) ---------- */
          S.linkedEq(g, {
            x: 56, y: 774, w: 1492, h: 60, fontSize: 16, ctx,
            tokens: [
              { text: "样本回报", w: 86 },
              { tex: "G_0 = \\gamma^{T-1}", key: "path", color: P.teal, bg: P.tealPale, w: 132 },
              { text: "泥地打滑", w: 84 },
              { tex: `p_{\\mathrm{slip}} = ${pSlip.toFixed(2)}`, key: "mud", color: P.gold, bg: P.goldPale, w: 142 },
              { tex: "\\Rightarrow", w: 36 },
              { tex: `q(\\mathrm{S7},\\uparrow) = \\frac{\\gamma(1-p_{\\mathrm{slip}})}{1-\\gamma p_{\\mathrm{slip}}} = ${qUp.toFixed(3)}`, key: "qUp", color: P.brand, bg: P.pale, w: 374 },
              { text: "对比", w: 50 },
              { tex: `q(\\mathrm{S7},\\leftarrow) = \\gamma^5 = ${qLeft.toFixed(3)}`, key: "qLeft", color: P.purple, bg: P.purplePale, w: 248 }
            ]
          });
        }
      },

      /* ====================================================================
         Beat 2 (算法): Bellman 算子逐轮更新与价值传播
         ==================================================================== */
      {
        tag: "算法",
        title: "Bellman 算子逐轮更新与价值传播",
        shortTitle: "Bellman 更新与价值回传",
        core: "同步施加 $V_{k+1} = \\mathcal{T} V_k$ 时，价值从终点 $\\mathrm{G}$ 逐轮向外回传；第 $6$ 轮干路价值抵达 $\\mathrm{S7}$ 后，贪心箭头由 $\\uparrow$ 翻转至 $\\leftarrow$",
        caption: "分步演示单格一步 Bellman 更新计算、价值自终点逐轮回传与贪心箭头翻转、误差指数收敛验证及自由编辑网格。",
        steps: [
          {
            short: "单格一步更新",
            focus: "single_cell",
            duration: 7.5,
            caption: "聚焦单个状态 $\\mathrm{S4}$：在 $k=1$ 时汇总四个方向的一步期望 $p(s',r\\mid s,a)[r + \\gamma V_0(s')]$。向上有 $0.10$ 概率进入终点 $\\mathrm{G}$ 得 $R=+1$，其余方向为 $0$，聚合得 $V_1(\\mathrm{S4}) = 0.100$。",
            onEnter(sim, params) {
              sim.terrain = defaultTerrain();
              zeroBeat2Values(sim, params);
              sim.focusCell = [1, 2]; // S4
              runOneBellmanBackup(sim, params);
              for (let r = 0; r < 3; r++) {
                for (let c = 0; c < 3; c++) {
                  if (sim.bestAct[r][c]) sim.arrowAngle[r][c] = sim.bestAct[r][c].angle;
                }
              }
              sim.morph = 1;
              sim.pulse = 0;
              sim.timer = 0;
            }
          },
          {
            short: "价值自终点逐轮回传",
            focus: "propagate",
            duration: 7.5,
            caption: "从 $V_0 = 0$ 起同步执行逐轮更新 $k = 0 \\to 1 \\to 2 \\to \\cdots$（每轮约 $1.1$ 秒）：非零价值自终点 $\\mathrm{G}$ 逐层向外回传；第 $6$ 轮干路价值抵达 $\\mathrm{S7}$ 后，起点贪心箭头由 $\\uparrow$ 翻转至 $\\leftarrow$。",
            onEnter(sim, params) {
              sim.terrain = defaultTerrain();
              zeroBeat2Values(sim, params);
              sim.focusCell = [2, 2]; // S7
              sim.timer = 0.55; // k=1 at 0.50s, then every 1.05s -> k=6 flip at 5.75s
            }
          },
          {
            short: "误差指数收敛验证",
            focus: "converge",
            duration: 7.0,
            caption: "聚焦右下方收敛曲线：随着更新轮次 $k$ 增加，全局无穷范数误差 $\\|V_k - v^\\star\\|_\\infty$ 始终位于理论指数包络 $\\gamma^k \\|V_0 - v^\\star\\|_\\infty$ 下方并迅速衰减。",
            onEnter(sim, params) {
              while (sim.k < 6) {
                runOneBellmanBackup(sim, params);
              }
              for (let r = 0; r < 3; r++) {
                for (let c = 0; c < 3; c++) {
                  if (sim.bestAct[r][c]) sim.arrowAngle[r][c] = sim.bestAct[r][c].angle;
                }
              }
              sim.morph = 1;
              sim.timer = 0.2;
            }
          },
          {
            short: "自由编辑网格",
            focus: "free",
            duration: 7.0,
            caption: "自由编辑模式：点击网格中任意普通格在空地、泥地与墙之间切换，悬停任意格查看其一步更新分解；也可切换 $\\mathcal{T}^\\star$ 与 $\\mathcal{T}_\\pi$ 或调节折扣率 $\\gamma$。",
            onEnter(sim) {
              sim.timer = 0;
            }
          }
        ],
        controls: [
          {
            id: "opMode",
            type: "toggle",
            label: "Bellman 算子",
            options: [
              { value: "opt", label: "最优更新 $\\mathcal{T}^\\star$" },
              { value: "eval", label: "期望更新 $\\mathcal{T}_\\pi$ (均匀)" }
            ],
            default: "opt"
          },
          {
            id: "gamma",
            type: "slider",
            label: "折扣率 $\\gamma$",
            min: 0.50, max: 0.95, step: 0.05, default: 0.90,
            format: v => v.toFixed(2)
          },
          {
            id: "step1",
            type: "button",
            label: "单次更新",
            onClick: (p, sim, h) => h.step(1)
          },
          {
            id: "batch15",
            type: "button",
            label: "运行 15 轮",
            tone: "teal",
            onClick: (p, sim, h) => h.step(15)
          },
          {
            id: "reset",
            type: "button",
            label: "清零 $V_0$",
            tone: "gold",
            onClick: (p, sim, h) => {
              if (sim) zeroBeat2Values(sim, p);
              h.rerender();
            }
          }
        ],
        sim: {
          init(params) {
            return makeBeat2State(params, 6);
          },
          step(sim, dt, params, stepInfo) {
            if (!sim) return;
            const focus = (stepInfo && stepInfo.stepFocus) || "free";
            sim.morph = Math.min(1, sim.morph + dt * 1.45);
            sim.pulse = Math.min(1, sim.pulse + dt * 0.95);

            for (let r = 0; r < 3; r++) {
              for (let c = 0; c < 3; c++) {
                const ba = sim.bestAct[r][c];
                if (ba && sim.arrowHas[r][c]) {
                  sim.arrowAngle[r][c] = shortestAngleLerp(sim.arrowAngle[r][c], ba.angle, Math.min(1, dt * 7.5));
                }
              }
            }

            // Step 1 stays paused on the single-cell backup demonstration
            if (focus === "single_cell") return;

            const maxAutoK = focus === "propagate" ? 6 : focus === "converge" ? 15 : 18;
            const interval = focus === "propagate" ? 1.05 : 1.08;
            if (sim.k < maxAutoK) {
              sim.timer += dt;
              if (sim.timer >= interval) {
                sim.timer -= interval;
                runOneBellmanBackup(sim, params);
              }
            }
          },
          stepOnce(sim, params) {
            if (!sim) return;
            runOneBellmanBackup(sim, params);
            for (let r = 0; r < 3; r++) {
              for (let c = 0; c < 3; c++) {
                if (sim.bestAct[r][c]) sim.arrowAngle[r][c] = sim.bestAct[r][c].angle;
              }
            }
            sim.morph = 0.2;
          },
          runBatch(sim, n, params) {
            if (!sim) return;
            for (let i = 0; i < n; i++) runOneBellmanBackup(sim, params);
            for (let r = 0; r < 3; r++) {
              for (let c = 0; c < 3; c++) {
                if (sim.bestAct[r][c]) sim.arrowAngle[r][c] = sim.bestAct[r][c].angle;
              }
            }
            sim.morph = 1;
          },
          onParamChange(sim, key, params) {
            if (!sim) return;
            zeroBeat2Values(sim, params);
          }
        },
        render(g, progress, params, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const sim = ctx.sim || makeBeat2State(params, 6);
          const tNow = ctx.time || 0;
          const hKey = ctx.hoverKey || null;
          const stepFocus = ctx.isThumbnail ? "free" : (ctx.stepFocus || "free");
          const gamma = params.gamma;
          const isOpt = params.opMode === "opt";
          const mEase = S.easeOut(sim.morph);
          const isSingleCell = stepFocus === "single_cell";
          const isPropagate = stepFocus === "propagate";
          const isConverge = stepFocus === "converge";
          const isFree = stepFocus === "free";

          let [fr, fc] = sim.focusCell;
          if (!isWalkable(sim.terrain, fr, fc) || sim.terrain[fr][fc] === "goal") {
            fr = 2; fc = 2;
            sim.focusCell = [2, 2];
          }
          const focusTex = GRID_TEX[fr][fc];
          const goalReachable = sim.vTarget[0][1] > 1e-6 || sim.vTarget[1][2] > 1e-6;
          const isNeighborOfFocus = (r, c) => (Math.abs(r - fr) + Math.abs(c - fc) <= 1);

          /* ---------- LEFT STAGE (x: 52..624): Editable 3x3 Bellman Grid ---------- */
          S.richText(g, {
            x: 56, y: 156, w: 380, h: 32,
            text: `3×3 网格 · 同步更新轮次 $k = ${sim.k}$`,
            fontSize: 18, weight: 800, color: P.navy
          });
          mathPill(g, S, {
            x: 620, y: 171, anchor: "end", w: 176, h: 26,
            text: isOpt ? "$\\mathcal{T}^\\star$ 最优更新" : "$\\mathcal{T}_\\pi$ 均匀策略评估",
            color: isOpt ? P.teal : P.brand, bg: isOpt ? P.tealPale : P.pale, fontSize: 12.6
          });

          if (isFree) {
            mathPill(g, S, {
              x: 56, y: 202, w: 422, h: 25,
              text: "悬停选定聚焦状态 $s$ · 点击普通格切换 空地 / 泥地 / 墙",
              color: P.brand, bg: P.pale, fontSize: 12.5
            });
          } else {
            const leftPrompt = isSingleCell
              ? `步骤 ① 聚焦单格 $${focusTex}$：邻格价值与奖励汇聚为一次一步更新`
              : isPropagate
                ? (isOpt && sim.k >= 6 && sim.bestAct[2][2] && sim.bestAct[2][2].id === "L"
                    ? "第 $6$ 轮干路抵达 $\\mathrm{S7}$：贪心箭头已由 $\\uparrow$ 翻转至 $\\leftarrow$"
                    : "步骤 ② 同步逐轮回传：观察非零价值自终点 $\\mathrm{G}$ 逐层推进")
                : "步骤 ③ 关注右侧收敛曲线与理论指数包络";
            S.richText(g, {
              x: 56, y: 189, w: 564, h: 26,
              text: leftPrompt, fontSize: 13.4, weight: 700,
              color: (isPropagate && sim.k >= 6 && isOpt) ? P.teal : P.brand
            });
          }

          const gx = 74, gy = 224, cs = 148, pad = 6;
          const cellCenter = (r, c) => [gx + (c + 0.5) * cs, gy + (r + 0.5) * cs];

          g.appendChild(S.el("rect", {
            x: gx - 8, y: gy - 8, width: cs * 3 + 16, height: cs * 3 + 16, rx: 14,
            fill: "#F8FAFC", stroke: "#E2E8F0", "stroke-width": 1.2
          }));

          for (let r = 0; r < 3; r++) {
            for (let c = 0; c < 3; c++) {
              const cx = gx + c * cs + pad / 2;
              const cy = gy + r * cs + pad / 2;
              const w = cs - pad, h = cs - pad;
              const mx = cx + w / 2, my = cy + h / 2;
              const type = sim.terrain[r][c];
              const isFocus = r === fr && c === fc;
              const vDisp = S.lerp(sim.Vprev[r][c], sim.V[r][c], mEase);
              const delta = Math.abs(sim.V[r][c] - sim.Vprev[r][c]);
              const tileOp = isSingleCell && !isNeighborOfFocus(r, c) ? 0.36 : 1;
              const tileG = S.el("g", { opacity: tileOp });

              let fill = P.white;
              let stroke = "#CBD5E1";
              let sw = 1.5;
              if (type === "wall") {
                fill = "#1E293B";
                stroke = "#0F172A";
              } else if (type === "goal") {
                fill = P.goldPale;
                stroke = P.goldLight;
                sw = 2.4;
              } else {
                const norm = S.clamp(vDisp, 0, 1);
                if (type === "mud") {
                  const a = (0.14 + norm * 0.34).toFixed(2);
                  fill = `rgba(217,119,6,${a})`;
                  stroke = P.gold;
                  sw = 2.2;
                } else {
                  const a = (0.04 + norm * 0.44).toFixed(2);
                  fill = isOpt ? `rgba(15,118,110,${a})` : `rgba(30,64,175,${a})`;
                  stroke = type === "start" ? P.brand : "#94A3B8";
                  sw = type === "start" ? 2.2 : 1.5;
                }
              }

              tileG.appendChild(S.el("rect", {
                x: cx, y: cy, width: w, height: h, rx: 11,
                fill, stroke: isFocus ? P.gold : stroke,
                "stroke-width": isFocus ? 3.4 : sw
              }));

              // Calm highlight ring on cells whose value updated this sweep
              if (type !== "wall" && type !== "goal" && delta > 0.008 && sim.pulse < 0.96) {
                tileG.appendChild(S.el("rect", {
                  x: cx - 2, y: cy - 2, width: w + 4, height: h + 4, rx: 13,
                  fill: "none", stroke: isOpt ? P.tealLight : P.brandLight,
                  "stroke-width": 3, opacity: (1 - sim.pulse) * 0.85,
                  "pointer-events": "none"
                }));
              }

              if (type === "wall") {
                for (let k = -2; k <= 4; k++) {
                  const x1 = cx + Math.max(0, k * 28);
                  const y1 = cy + Math.max(0, -k * 28);
                  const x2 = cx + Math.min(w, k * 28 + h);
                  const y2 = cy + Math.min(h, h - k * 28);
                  if (x1 < cx + w && y1 < cy + h && x2 > cx && y2 > cy) {
                    tileG.appendChild(S.el("line", {
                      x1, y1, x2, y2, stroke: "#334155", "stroke-width": 1.5, opacity: 0.6
                    }));
                  }
                }
                tileG.appendChild(S.el("text", {
                  x: mx, y: my + 6, fill: "#CBD5E1", "font-size": 19, "font-weight": 800, "text-anchor": "middle"
                }, "墙"));
                if (isFree) {
                  tileG.appendChild(S.el("text", {
                    x: mx, y: cy + h - 13, fill: "#94A3B8", "font-size": 11.5, "font-weight": 600, "text-anchor": "middle"
                  }, "点击切为空地"));
                }
              } else if (type === "goal") {
                tileG.appendChild(S.el("circle", { cx: mx, cy: my, r: 44, fill: "url(#glow-gold)", "pointer-events": "none" }));
                S.richText(tileG, {
                  x: cx + 10, y: cy + 8, w: w - 20, h: 24,
                  text: "$\\mathrm{G}$ 终点", fontSize: 13.5, weight: 800, color: P.gold
                });
                S.tex(tileG, {
                  x: cx + 6, y: my - 18, w: w - 12, h: 36,
                  tex: "R = +1", fontSize: 21, color: P.gold
                });
                S.richText(tileG, {
                  x: cx + 6, y: cy + h - 28, w: w - 12, h: 22,
                  text: "终止 $V(\\mathrm{G})=0$", fontSize: 11.8, weight: 600, color: P.muted, align: "center"
                });
              } else {
                const darkText = vDisp < 0.68 || type === "mud";
                const cellHead = type === "start"
                  ? "$\\mathrm{S7}$ 起点"
                  : (type === "mud" ? `$${GRID_TEX[r][c]}$ 泥地` : `$${GRID_TEX[r][c]}$`);
                S.richText(tileG, {
                  x: cx + 10, y: cy + 7, w: w - 20, h: 24,
                  text: cellHead, fontSize: 13.5, weight: 800,
                  color: type === "mud" ? P.gold : (isFocus ? P.gold : (darkText ? P.slate : "#E0F2FE"))
                });

                S.tex(tileG, {
                  x: cx + 6, y: my - 18, w: w - 12, h: 34,
                  tex: vDisp.toFixed(3), fontSize: 19.5, color: darkText ? P.navy : P.white
                });

                const arX = cx + w - 24, arY = cy + h - 23;
                if (isOpt && sim.arrowHas[r][c]) {
                  const deg = (sim.arrowAngle[r][c] * 180) / Math.PI;
                  const ag = S.el("g", { transform: `translate(${arX.toFixed(1)}, ${arY.toFixed(1)}) rotate(${deg.toFixed(1)})` });
                  ag.appendChild(S.el("circle", { cx: 0, cy: 0, r: 14, fill: P.white, "fill-opacity": 0.92, stroke: P.teal, "stroke-width": 1.6 }));
                  ag.appendChild(S.el("path", {
                    d: "M -6.5 0 L 5.5 0 M 1 -4.8 L 6.5 0 L 1 4.8",
                    fill: "none", stroke: P.teal, "stroke-width": 2.3, "stroke-linecap": "round", "stroke-linejoin": "round"
                  }));
                  tileG.appendChild(ag);
                } else if (!isOpt) {
                  const cg = S.el("g", { transform: `translate(${arX.toFixed(1)}, ${arY.toFixed(1)})` });
                  cg.appendChild(S.el("circle", { cx: 0, cy: 0, r: 13.5, fill: P.white, "fill-opacity": 0.88, stroke: P.brandLight, "stroke-width": 1.3 }));
                  cg.appendChild(S.el("path", {
                    d: "M -6.5 0 L 6.5 0 M 0 -6.5 L 0 6.5",
                    fill: "none", stroke: P.brand, "stroke-width": 1.8, "stroke-linecap": "round"
                  }));
                  tileG.appendChild(cg);
                }

                S.richText(tileG, {
                  x: cx + 10, y: cy + h - 27, w: w - 48, h: 22,
                  text: `真值 $${sim.vTarget[r][c].toFixed(2)}$`,
                  fontSize: 11.4, weight: 600, color: darkText ? P.subtle : "#E0F2FE"
                });

                if (typeof tileG.addEventListener === "function") {
                  tileG.addEventListener("pointerenter", () => {
                    if (sim.focusCell[0] !== r || sim.focusCell[1] !== c) {
                      sim.focusCell = [r, c];
                      if (ctx.rerender) ctx.rerender();
                    }
                  });
                }
              }

              if (type !== "goal") {
                S.clickable(tileG, () => {
                  if (type === "start") {
                    sim.focusCell = [r, c];
                  } else {
                    const order = ["empty", "mud", "wall"];
                    const nextType = order[(order.indexOf(type) + 1) % order.length];
                    sim.terrain[r][c] = nextType;
                    if (nextType === "wall") {
                      sim.V[r][c] = 0;
                      sim.Vprev[r][c] = 0;
                      if (sim.focusCell[0] === r && sim.focusCell[1] === c) sim.focusCell = [2, 2];
                    } else {
                      sim.focusCell = [r, c];
                    }
                    recomputeBeat2TargetKeepV(sim, params);
                  }
                  if (ctx.rerender) ctx.rerender();
                });
              }

              if (isFocus) {
                tileG.appendChild(S.el("rect", {
                  x: cx - 3, y: cy - 3, width: w + 6, height: h + 6, rx: 13,
                  fill: "none", stroke: P.goldLight, "stroke-width": 1.8, "stroke-dasharray": "6 4",
                  "pointer-events": "none"
                }));
              }
              g.appendChild(tileG);
            }
          }

          // Step 1 visual cue: directional backup arrows flowing from adjacent walkable cells into focus cell
          if (isSingleCell) {
            const [fx, fy] = cellCenter(fr, fc);
            ACTIONS.forEach(a => {
              const nr = fr + a.dr, nc = fc + a.dc;
              if (!isWalkable(sim.terrain, nr, nc)) return;
              const [nx, ny] = cellCenter(nr, nc);
              const isGoalNbr = sim.terrain[nr][nc] === "goal";
              const x1 = S.lerp(nx, fx, 0.34), y1 = S.lerp(ny, fy, 0.34);
              const x2 = S.lerp(nx, fx, 0.72), y2 = S.lerp(ny, fy, 0.72);
              S.arrow(g, {
                x1, y1, x2, y2,
                color: isGoalNbr ? P.gold : P.teal,
                width: isGoalNbr ? 3.8 : 2.5,
                marker: isGoalNbr ? "arr-gold" : "arr-teal"
              });
            });
          }

          // Footer legend & restore-default button below grid (y: 696..748)
          const legItems = [
            { col: P.teal, bg: P.tealPale, lbl: "空地（确定）" },
            { col: P.gold, bg: "#FEF3C7", lbl: "泥地 ($p_{\\mathrm{slip}}=0.90$)" },
            { col: "#1E293B", bg: "#E2E8F0", lbl: "墙（反弹）" }
          ];
          const legXs = [58, 178, 344];
          legItems.forEach((it, idx) => {
            const lx = legXs[idx];
            g.appendChild(S.el("rect", {
              x: lx, y: 710, width: 14, height: 14, rx: 4, fill: it.bg, stroke: it.col, "stroke-width": 1.5
            }));
            S.richText(g, {
              x: lx + 20, y: 705, w: 145, h: 24,
              text: it.lbl, fontSize: 12.6, weight: 700, color: P.slate
            });
          });
          const restoreBtn = mathPill(g, S, {
            x: 622, y: 717, anchor: "end", w: 136, h: 26,
            text: "还原例 3.1 地图", color: P.brand, bg: P.pale, fontSize: 12.4
          });
          S.clickable(restoreBtn, () => {
            sim.terrain = defaultTerrain();
            sim.focusCell = [2, 2];
            zeroBeat2Values(sim, params);
            if (ctx.rerender) ctx.rerender();
          });

          if (!goalReachable) {
            mathPill(g, S, {
              x: 338, y: 748, anchor: "middle", w: 380, h: 24,
              text: "提示：终点 $\\mathrm{G}$ 已被墙完全隔断，所有状态真值均为 $0$",
              color: P.red, bg: P.redPale, fontSize: 12
            });
          }

          /* ---------- VERTICAL DIVIDER ---------- */
          g.appendChild(S.el("line", {
            x1: 644, y1: 158, x2: 644, y2: 758, stroke: P.rule, "stroke-width": 1.2
          }));

          /* ---------- TOP RIGHT (y: 156..452): Single-Cell Backup Breakdown ---------- */
          const topRightG = S.el("g", { opacity: isConverge ? 0.44 : 1 });

          const baseV = sim.k > 0 ? sim.Vprev : sim.V;
          const details = ACTIONS.map(a => actionBackupDetail(sim.terrain, baseV, fr, fc, a, gamma));
          let bestIdx = 0;
          for (let i = 1; i < details.length; i++) {
            if (details[i].qVal > details[bestIdx].qVal + 1e-12) bestIdx = i;
          }
          const focusNextVal = isOpt
            ? details[bestIdx].qVal
            : details.reduce((acc, d) => acc + 0.25 * d.qVal, 0);

          S.richText(topRightG, {
            x: 672, y: 156, w: 540, h: 32,
            text: `单格一步 Bellman 更新拆解 · 状态 $${focusTex}$`,
            fontSize: 17.5, weight: 800, color: P.navy
          });
          mathPill(topRightG, S, {
            x: 1542, y: 171, anchor: "end", w: 236, h: 26,
            text: sim.terrain[fr][fc] === "mud" ? "泥地格：含 $p_{\\mathrm{slip}}=0.90$ 自环" : "普通格：确定转移至邻格",
            color: sim.terrain[fr][fc] === "mud" ? P.gold : P.slate,
            bg: sim.terrain[fr][fc] === "mud" ? P.goldPale : "#F1F5F9",
            fontSize: 12.4
          });

          const aggX = 1236, aggY = 324;
          const outX = 1442, outY = 324;
          const rowYs = [224, 290, 356, 422];

          details.forEach((d, idx) => {
            const ry = rowYs[idx];
            const isWin = isOpt ? (idx === bestIdx && d.qVal > 1e-9) : true;
            const streamCol = isWin ? (isOpt ? P.teal : P.brand) : "#CBD5E1";
            const bx = 672, bw = 406, bh = 52;

            // Curved Bezier connecting branch to aggregator
            const x1 = bx + bw, y1 = ry;
            const x2 = aggX - 42, y2 = aggY;
            const cp1x = x1 + 60, cp2x = x2 - 60;
            const activeW = isWin ? (2.4 + S.clamp(d.qVal, 0, 1) * 3.4) : 1.5;
            const hot = (hKey === "boot" && isWin) || (hKey === "rew" && d.rew > 0);
            topRightG.appendChild(S.el("path", {
              d: `M ${x1} ${y1} C ${cp1x} ${y1}, ${cp2x} ${y2}, ${x2} ${y2}`,
              fill: "none",
              stroke: hot ? P.goldLight : streamCol,
              "stroke-width": hot ? activeW + 1.6 : activeW,
              "stroke-dasharray": isWin ? undefined : "5 4",
              opacity: isWin ? 0.90 : 0.62
            }));

            // Calm moving indicator dot along winning branch(es)
            if (isWin && d.qVal > 1e-6) {
              const u = ((tNow * 0.45 + idx * 0.25) % 1);
              const inv = 1 - u;
              const px = inv * inv * inv * x1 + 3 * inv * inv * u * cp1x + 3 * inv * u * u * cp2x + u * u * u * x2;
              const py = inv * inv * inv * y1 + 3 * inv * inv * u * y1 + 3 * inv * u * u * y2 + u * u * u * y2;
              topRightG.appendChild(S.el("circle", { cx: px, cy: py, r: 4.4, fill: isOpt ? P.teal : P.brandLight }));
            }

            topRightG.appendChild(S.el("rect", {
              x: bx, y: ry - bh / 2, width: bw, height: bh, rx: 10,
              fill: isWin ? (isOpt ? P.tealPale : P.pale) : "#F8FAFC",
              stroke: hot ? P.gold : (isWin ? streamCol : "#E2E8F0"),
              "stroke-width": isWin ? 1.8 : 1.1
            }));

            topRightG.appendChild(S.el("circle", {
              cx: bx + 24, cy: ry, r: 15,
              fill: isWin ? (isOpt ? P.teal : P.brand) : "#94A3B8"
            }));
            S.tex(topRightG, {
              x: bx + 8, y: ry - 13, w: 32, h: 26,
              tex: d.act.tex, fontSize: 15.5, color: P.white
            });

            const tgtRich = d.hitWall
              ? `$\\to ${focusTex}$（撞墙反弹）`
              : (d.isGoal ? "$\\to \\mathrm{G}$（$R=+1$ 终止）" : `$\\to ${GRID_TEX[d.target[0]][d.target[1]]}$`);
            const formulaTex = d.isMud
              ? `0.1(${d.rew}+${gamma.toFixed(2)}\\cdot ${d.vNext.toFixed(2)}) + 0.9\\cdot ${gamma.toFixed(2)}\\cdot ${d.vSelf.toFixed(2)}`
              : `${d.rew} + ${gamma.toFixed(2)} \\times ${d.vNext.toFixed(3)}`;

            S.richText(topRightG, {
              x: bx + 46, y: ry - 23, w: 266, h: 22,
              text: tgtRich, fontSize: 12.8, weight: 800, color: P.navy
            });
            S.tex(topRightG, {
              x: bx + 46, y: ry, w: 274, h: 24,
              tex: formulaTex, fontSize: 12.2, color: P.muted, align: "left"
            });

            S.tex(topRightG, {
              x: bx + bw - 82, y: ry - 14, w: 72, h: 28,
              tex: d.qVal.toFixed(3), fontSize: 15.5,
              color: isWin ? (isOpt ? P.teal : P.brand) : P.subtle, align: "right"
            });
          });

          // Aggregator Node (max_a or sum 1/4)
          const aggHot = hKey === "agg";
          topRightG.appendChild(S.el("circle", {
            cx: aggX, cy: aggY, r: 44,
            fill: isOpt ? "url(#glow-teal)" : "url(#glow-brand)", opacity: aggHot ? 1 : 0.65
          }));
          topRightG.appendChild(S.el("circle", {
            cx: aggX, cy: aggY, r: 38,
            fill: P.white, stroke: aggHot ? P.gold : (isOpt ? P.teal : P.brand),
            "stroke-width": aggHot ? 3.4 : 2.5, filter: "url(#rlm-shadow)"
          }));
          S.tex(topRightG, {
            x: aggX - 34, y: aggY - 22, w: 68, h: 28,
            tex: isOpt ? "\\max_a" : "\\sum \\tfrac{1}{4}",
            fontSize: 16, color: isOpt ? P.teal : P.brand
          });
          topRightG.appendChild(S.el("text", {
            x: aggX, y: aggY + 20, fill: P.muted,
            "font-size": 12, "font-weight": 700, "text-anchor": "middle"
          }, isOpt ? "取最优" : "求期望"));

          S.arrow(topRightG, {
            x1: aggX + 40, y1: aggY, x2: outX - 66, y2: outY,
            color: isOpt ? P.teal : P.brand, width: 3.0, marker: isOpt ? "arr-teal" : "arr-brand"
          });

          // Output V_{k}(s) Card
          const outHot = hKey === "out";
          const outK = Math.max(1, sim.k);
          topRightG.appendChild(S.el("rect", {
            x: outX - 62, y: outY - 56, width: 162, height: 112, rx: 13,
            fill: outHot ? P.tealPale : P.white,
            stroke: outHot ? P.teal : (isOpt ? P.teal : P.brand),
            "stroke-width": outHot ? 3.2 : 2.2, filter: "url(#rlm-shadow)"
          }));
          S.richText(topRightG, {
            x: outX - 58, y: outY - 48, w: 154, h: 24,
            text: `$V_{${outK}}(${focusTex})$ 更新值`,
            fontSize: 12.6, weight: 700, color: P.muted, align: "center"
          });
          S.tex(topRightG, {
            x: outX - 56, y: outY - 19, w: 150, h: 38,
            tex: focusNextVal.toFixed(3), fontSize: 25, color: P.navy
          });
          const deltaFocus = focusNextVal - baseV[fr][fc];
          S.richText(topRightG, {
            x: outX - 58, y: outY + 24, w: 154, h: 24,
            text: `$${deltaFocus >= 0 ? "+" : ""}${deltaFocus.toFixed(3)}$ · 真值 $${sim.vTarget[fr][fc].toFixed(2)}$`,
            fontSize: 12, weight: 700, color: deltaFocus >= 0 ? P.green : P.red, align: "center"
          });

          g.appendChild(topRightG);

          /* ---------- BOTTOM RIGHT (y: 472..758): Exponential Convergence Plot ---------- */
          const botOpacity = isSingleCell ? 0.24 : (isPropagate ? 0.45 : 1);
          const botRightG = S.el("g", { opacity: botOpacity });

          const px = 728, py = 522, pw = 812, ph = 176;
          const curErr = sim.errHistory[sim.errHistory.length - 1] || 0;
          const curBound = Math.pow(gamma, sim.k) * sim.err0;
          const envHot = hKey === "env" || isConverge;
          const vRefTex = isOpt ? "v^\\star" : "v_\\pi";

          S.richText(botRightG, {
            x: 672, y: 468, w: 540, h: 32,
            text: `无穷范数收敛验证：$\\|V_k - ${vRefTex}\\|_\\infty \\le \\gamma^k \\|V_0 - ${vRefTex}\\|_\\infty$`,
            fontSize: 16.5, weight: 800, color: P.navy
          });
          mathPill(botRightG, S, {
            x: 1542, y: 482, anchor: "end", w: 296, h: 26,
            text: `实测 $${curErr.toFixed(4)} \\le$ 理论包络 $${curBound.toFixed(4)}$`,
            color: P.purple, bg: P.purplePale, fontSize: 12.4
          });

          const maxKPlot = Math.max(15, sim.k + 2);
          const yMaxErr = Math.max(0.25, sim.err0 * 1.12);
          const esx = kk => px + (S.clamp(kk, 0, maxKPlot) / maxKPlot) * pw;
          const esy = ev => py + ph - (S.clamp(ev, 0, yMaxErr) / yMaxErr) * ph;

          for (let i = 0; i <= 4; i++) {
            const ev = (i / 4) * yMaxErr;
            const yy = esy(ev);
            botRightG.appendChild(S.el("line", { x1: px, y1: yy, x2: px + pw, y2: yy, stroke: "#F1F5F9", "stroke-width": 1 }));
            botRightG.appendChild(S.el("text", { x: px - 8, y: yy + 4, fill: P.subtle, "font-size": 12, "text-anchor": "end" }, ev.toFixed(2)));
          }
          for (let i = 0; i <= 5; i++) {
            const kv = Math.round((i / 5) * maxKPlot);
            const xx = esx(kv);
            botRightG.appendChild(S.el("line", { x1: xx, y1: py + ph, x2: xx, y2: py + ph + 5, stroke: P.slate, "stroke-width": 1.2 }));
            botRightG.appendChild(S.el("text", { x: xx, y: py + ph + 19, fill: P.subtle, "font-size": 12, "text-anchor": "middle" }, String(kv)));
          }
          botRightG.appendChild(S.el("line", { x1: px, y1: py, x2: px, y2: py + ph, stroke: P.slate, "stroke-width": 1.5 }));
          botRightG.appendChild(S.el("line", { x1: px, y1: py + ph, x2: px + pw, y2: py + ph, stroke: P.slate, "stroke-width": 1.5 }));

          S.mathLabel(botRightG, {
            x: px + 4, y: py - 12, w: 140, h: 24,
            tex: `\\|V_k - ${vRefTex}\\|_\\infty`, size: 12.6, color: P.muted, anchor: "start"
          });
          S.richText(botRightG, {
            x: px + pw / 2 - 130, y: py + ph + 22, w: 260, h: 24,
            text: "同步 Bellman 更新轮次 $k$", fontSize: 13, weight: 600, color: P.muted, align: "center"
          });

          // Theoretical envelope corridor
          const envPts = [];
          for (let s = 0; s <= 40; s++) {
            const kv = (s / 40) * maxKPlot;
            envPts.push([esx(kv), esy(Math.pow(gamma, kv) * sim.err0)]);
          }
          const envAreaD = `M ${esx(0).toFixed(1)} ${(py + ph).toFixed(1)} `
            + envPts.map(pt => `L ${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`).join(" ")
            + ` L ${esx(maxKPlot).toFixed(1)} ${(py + ph).toFixed(1)} Z`;
          botRightG.appendChild(S.el("path", {
            d: envAreaD, fill: P.goldLight, "fill-opacity": envHot ? 0.18 : 0.09
          }));
          botRightG.appendChild(S.el("path", {
            d: envPts.map((pt, i) => `${i === 0 ? "M" : "L"} ${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`).join(" "),
            fill: "none", stroke: P.gold, "stroke-width": envHot ? 3.0 : 2.1, "stroke-dasharray": "7 5"
          }));

          // Empirical error curve
          if (sim.errHistory.length >= 2) {
            const errD = sim.errHistory
              .map((ev, idx) => `${idx === 0 ? "M" : "L"} ${esx(idx).toFixed(1)} ${esy(ev).toFixed(1)}`)
              .join(" ");
            botRightG.appendChild(S.el("path", {
              d: errD, fill: "none", stroke: P.brand, "stroke-width": 3,
              "stroke-linecap": "round", "stroke-linejoin": "round"
            }));
          }
          sim.errHistory.forEach((ev, idx) => {
            if (idx === sim.errHistory.length - 1 || idx <= 12 || idx % 3 === 0) {
              const isLast = idx === sim.errHistory.length - 1;
              botRightG.appendChild(S.el("circle", {
                cx: esx(idx), cy: esy(ev), r: isLast ? 5.6 : 3.2,
                fill: isLast ? P.teal : P.brand,
                stroke: P.white, "stroke-width": isLast ? 2 : 1
              }));
            }
          });

          // KaTeX legend top-right of plot
          botRightG.appendChild(S.el("line", { x1: px + pw - 270, y1: py + 14, x2: px + pw - 242, y2: py + 14, stroke: P.gold, "stroke-width": 2.4, "stroke-dasharray": "6 4" }));
          S.richText(botRightG, {
            x: px + pw - 236, y: py + 2, w: 234, h: 24,
            text: `理论包络 $\\gamma^k \\|V_0 - ${vRefTex}\\|_\\infty$`,
            fontSize: 12.2, weight: 700, color: P.gold
          });
          botRightG.appendChild(S.el("line", { x1: px + pw - 270, y1: py + 38, x2: px + pw - 242, y2: py + 38, stroke: P.brand, "stroke-width": 3 }));
          S.richText(botRightG, {
            x: px + pw - 236, y: py + 26, w: 234, h: 24,
            text: `实测误差 $\\|V_k - ${vRefTex}\\|_\\infty$`,
            fontSize: 12.2, weight: 700, color: P.brand
          });

          g.appendChild(botRightG);

          /* ---------- BOTTOM LINKED EQUATION STRIP (KaTeX) ---------- */
          S.linkedEq(g, {
            x: 56, y: 774, w: 1492, h: 60, fontSize: 16.5, ctx,
            tokens: [
              { tex: "V_{k+1}(s)", key: "out", color: P.teal, bg: P.tealPale, w: 118 },
              { tex: "=", w: 30 },
              { tex: isOpt ? "\\max_a" : "\\sum_a \\pi(a\\mid s)", key: "agg", color: P.brand, bg: P.pale, w: isOpt ? 82 : 142 },
              { tex: "\\sum_{s',r} p(s',r\\mid s,a)\\big[", w: 222 },
              { tex: "r", key: "rew", color: P.gold, bg: P.goldPale, w: 46 },
              { tex: "+", w: 30 },
              { tex: "\\gamma V_k(s')", key: "boot", color: P.brand, bg: P.pale, w: 112 },
              { tex: "\\big]", w: 32 },
              { text: "｜", color: P.subtle, w: 32 },
              { tex: `\\|V_k - ${vRefTex}\\|_\\infty \\le \\gamma^k \\|V_0 - ${vRefTex}\\|_\\infty`, key: "env", color: P.purple, bg: P.purplePale, w: 356 }
            ]
          });
        }
      },

      /* ====================================================================
         Beat 3 (证明): Banach 压缩定理：二维价值空间中的无穷范数收缩
         ==================================================================== */
      {
        tag: "证明",
        title: "Banach 压缩定理：二维价值空间中的无穷范数收缩",
        shortTitle: "Banach 无穷范数压缩证明",
        core: "在 $(V(\\mathrm{S4}), V(\\mathrm{S7}))$ 平面中，算子 $\\mathcal{T}_\\pi$ 将以 $U_k$ 为中心的 $\\ell_\\infty$ 正方形按因子 $\\gamma$ 严格收缩，使任意初值 $U_0, V_0$ 共同收向唯一不动点 $v_\\pi^\\star$",
        caption: "分步几何证明：先认识 $\\ell_\\infty$ 正方形距离，再观察单步映射如何收缩至 $\\gamma d_0$ 框内，随后迭代收向唯一不动点并自由拖动验证。",
        steps: [
          {
            short: "设定两个初值点与距离",
            focus: "init_box",
            duration: 7.0,
            caption: "在二维价值平面 $(V(\\mathrm{S4}), V(\\mathrm{S7}))$ 中任取两个初值点 $U_0$ 与 $V_0$。以 $U_0$ 为中心、半边长为 $d_0 = \\|U_0 - V_0\\|_\\infty = \\max(|\\Delta V(\\mathrm{S4})|, |\\Delta V(\\mathrm{S7})|)$ 的蓝色虚线正方形，其边界恰好穿过 $V_0$。",
            onEnter(sim) {
              sim.u0 = [0.16, 0.96];
              sim.v0 = [1.02, 0.14];
              sim.kFloat = 0;
              sim.holdTimer = 0;
            }
          },
          {
            short: "施加一次算子映射",
            focus: "one_step",
            duration: 7.5,
            caption: "施加一次算子映射：$U_0 \\mapsto U_1 = \\mathcal{T}_\\pi U_0$、$V_0 \\mapsto V_1 = \\mathcal{T}_\\pi V_0$。以 $U_1$ 为中心、半边长缩为 $\\gamma d_0$ 的青色正方形必然包住 $V_1$，直观验证单步压缩不等式 $d_1 \\le \\gamma d_0$。",
            onEnter(sim) {
              sim.kFloat = 0;
              sim.holdTimer = 0;
            }
          },
          {
            short: "逐次迭代收向唯一不动点",
            focus: "iterate",
            duration: 7.5,
            caption: "逐次施加算子 $k = 1 \\to 2 \\to 3 \\to 4 \\to 5$：嵌套的 $\\ell_\\infty$ 正方形按因子 $\\gamma$ 逐层收缩，两条轨迹同步汇入唯一不动点 $v_\\pi^\\star$，右侧阶梯图逐轮确认 $d_k \\le \\gamma^k d_0$。",
            onEnter(sim) {
              sim.kFloat = 1;
              sim.holdTimer = 0;
            }
          },
          {
            short: "拖动初值验证任意点收敛",
            focus: "free",
            duration: 7.0,
            caption: "自由验证模式：拖动平面中的蓝色手柄 $U_0$ 与琥珀手柄 $V_0$ 至任意位置，并调节下方 $\\gamma$ 与 $p_{\\mathrm{slip}}$ 滑块，检验任意初值对均满足 $d_{k+1}/d_k \\le \\gamma$ 且收敛至同一不动点 $v_\\pi^\\star$。",
            onEnter(sim) {
              sim.kFloat = 0;
              sim.holdTimer = 0;
            }
          }
        ],
        controls: [
          {
            id: "gamma",
            type: "slider",
            label: "折扣率 $\\gamma$",
            min: 0.35, max: 0.92, step: 0.01, default: 0.75,
            format: v => v.toFixed(2)
          },
          {
            id: "pSlip",
            type: "slider",
            label: "泥地打滑 $p_{\\mathrm{slip}}$",
            min: 0.20, max: 0.90, step: 0.05, default: 0.70,
            format: v => v.toFixed(2)
          },
          {
            id: "step1",
            type: "button",
            label: "迭代 $+1$",
            onClick: (p, sim, h) => h.step(1)
          },
          {
            id: "resetK",
            type: "button",
            label: "回到 $k=0$",
            tone: "teal",
            onClick: (p, sim, h) => {
              if (sim) { sim.kFloat = 0; sim.holdTimer = 0; }
              h.rerender();
            }
          },
          {
            id: "resetPts",
            type: "button",
            label: "复位 $U_0, V_0$",
            tone: "gold",
            onClick: (p, sim, h) => {
              if (sim) {
                sim.u0 = [0.16, 0.96];
                sim.v0 = [1.02, 0.14];
                sim.kFloat = 0;
                sim.holdTimer = 0;
              }
              h.rerender();
            }
          }
        ],
        sim: {
          init() {
            const s = makeBeat3State();
            s.kFloat = 0.75; // Nice mid-contraction frame for shelf thumbnail
            return s;
          },
          step(sim, dt, params, stepInfo) {
            if (!sim) return;
            const focus = (stepInfo && stepInfo.stepFocus) || "free";

            if (focus === "init_box") {
              sim.kFloat = 0;
              return;
            }
            if (focus === "one_step") {
              // Smoothly morph 0 -> 1 over ~4.0 seconds, then hold calmly at k = 1
              sim.kFloat = Math.min(1, sim.kFloat + dt * 0.25);
              return;
            }
            if (focus === "iterate") {
              // Calmly iterate k = 1 -> 5 over ~6.2 seconds (~1.55s per step)
              sim.kFloat = Math.min(B3_MAX_K, sim.kFloat + dt * 0.64);
              return;
            }
            // Free exploration: calm slow loop (~2.8s per iteration step)
            if (sim.kFloat < B3_MAX_K) {
              sim.kFloat = Math.min(B3_MAX_K, sim.kFloat + dt * 0.34);
            } else {
              sim.holdTimer += dt;
              if (sim.holdTimer >= 2.2) {
                sim.kFloat = 0;
                sim.holdTimer = 0;
              }
            }
          },
          stepOnce(sim) {
            if (!sim) return;
            sim.holdTimer = 0;
            const cur = Math.floor(sim.kFloat + 1e-6);
            sim.kFloat = (cur + 1) % (B3_MAX_K + 1);
          }
        },
        render(g, progress, params, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const sim = ctx.sim || makeBeat3State();
          const hKey = ctx.hoverKey || null;
          const stepFocus = ctx.isThumbnail ? "free" : (ctx.stepFocus || "free");
          const gamma = params.gamma;
          const pSlip = params.pSlip;

          const isInitBox = stepFocus === "init_box";
          const isOneStep = stepFocus === "one_step";
          const isIterate = stepFocus === "iterate";
          const isFree = stepFocus === "free";

          // Exact trajectories U_0..U_5, V_0..V_5 and fixed point v_pi*
          const vStar = fixedPoint2D(gamma, pSlip);
          const trajU = [sim.u0.slice()];
          const trajV = [sim.v0.slice()];
          for (let j = 1; j <= B3_MAX_K; j++) {
            trajU.push(applyTpi2D(trajU[j - 1], gamma, pSlip));
            trajV.push(applyTpi2D(trajV[j - 1], gamma, pSlip));
          }
          const dists = [];
          for (let j = 0; j <= B3_MAX_K; j++) {
            dists.push(infNorm2D(trajU[j], trajV[j]));
          }

          const kIdx = Math.min(B3_MAX_K - 1, Math.floor(sim.kFloat));
          const rawFrac = sim.kFloat >= B3_MAX_K ? 1 : (sim.kFloat - kIdx);
          const f = S.easeInOut(rawFrac);

          const Uk = trajU[kIdx], Vk = trajV[kIdx];
          const Un = trajU[kIdx + 1], Vn = trajV[kIdx + 1];
          const Umorph = [S.lerp(Uk[0], Un[0], f), S.lerp(Uk[1], Un[1], f)];
          const Vmorph = [S.lerp(Vk[0], Vn[0], f), S.lerp(Vk[1], Vn[1], f)];
          const dCur = dists[kIdx];
          const dNext = dists[kIdx + 1];
          const gammaBound = gamma * dCur;
          const ratio = dCur > 1e-7 ? dNext / dCur : 0;

          /* ---------- LEFT STAGE (x: 56..668): Pure 1:1 2D Value Plane ---------- */
          const px = 132, py = 212, size = 496;
          const sx = vx => px + (vx / B3_DOMAIN) * size;
          const sy = vy => py + size - (vy / B3_DOMAIN) * size;
          const sLen = r => (r / B3_DOMAIN) * size;

          S.richText(g, {
            x: 56, y: 154, w: 620, h: 30,
            text: isFree
              ? "二维价值平面 $(V(\\mathrm{S4}), V(\\mathrm{S7}))$ · 拖动 $U_0, V_0$ 检验收缩"
              : "二维价值平面 $(V(\\mathrm{S4}), V(\\mathrm{S7})) \\in [0, 1.15]^2$",
            fontSize: 17.5, weight: 800, color: P.navy
          });

          const clipId = "ch03-b3-plane-clip";
          const cpEl = S.el("clipPath", { id: clipId });
          cpEl.appendChild(S.el("rect", { x: px, y: py, width: size, height: size }));
          g.appendChild(cpEl);

          g.appendChild(S.el("rect", {
            x: px, y: py, width: size, height: size,
            fill: "#FAFBFD", stroke: "#CBD5E1", "stroke-width": 1.4
          }));

          const ticks = [0, 0.25, 0.5, 0.75, 1.0];
          ticks.forEach(tv => {
            const gx = sx(tv), gy = sy(tv);
            g.appendChild(S.el("line", { x1: gx, y1: py, x2: gx, y2: py + size, stroke: "#EEF2F7", "stroke-width": 1 }));
            g.appendChild(S.el("line", { x1: px, y1: gy, x2: px + size, y2: gy, stroke: "#EEF2F7", "stroke-width": 1 }));
            g.appendChild(S.el("text", { x: gx, y: py + size + 18, fill: P.subtle, "font-size": 12, "text-anchor": "middle" }, tv.toFixed(2)));
            g.appendChild(S.el("text", { x: px - 9, y: gy + 4, fill: P.subtle, "font-size": 12, "text-anchor": "end" }, tv.toFixed(2)));
          });

          g.appendChild(S.el("line", { x1: px, y1: py, x2: px, y2: py + size, stroke: P.slate, "stroke-width": 1.6 }));
          g.appendChild(S.el("line", { x1: px, y1: py + size, x2: px + size, y2: py + size, stroke: P.slate, "stroke-width": 1.6 }));

          // Clean horizontal KaTeX axis labels (no tilted text!)
          S.richText(g, {
            x: px - 68, y: py - 27, w: 230, h: 26,
            text: "起点价值 $V(\\mathrm{S7})$", fontSize: 13.5, weight: 700, color: P.navy
          });
          S.richText(g, {
            x: px + size / 2 - 120, y: py + size + 24, w: 240, h: 26,
            text: "泥地价值 $V(\\mathrm{S4})$", fontSize: 13.5, weight: 700, color: P.navy, align: "center"
          });

          // Subtle Bellman update vector field in Steps 2-4
          if (!isInitBox) {
            S.vectorField(g, {
              x: px, y: py, w: size, h: size,
              xMin: 0, xMax: B3_DOMAIN, yMin: 0, yMax: B3_DOMAIN,
              cols: 8, rows: 8, maxLen: 18,
              fn: (vx, vy) => {
                const nxt = applyTpi2D([vx, vy], gamma, pSlip);
                return [nxt[0] - vx, nxt[1] - vy];
              },
              colorFn: () => "#CBD5E1"
            });
          }

          // Clipped L_inf square layer
          const boxLayer = S.el("g", { "clip-path": `url(#${clipId})` });

          if (!isInitBox) {
            // Invariant image line V'(S7) = gamma * V(S4)
            boxLayer.appendChild(S.el("line", {
              x1: sx(0), y1: sy(0), x2: sx(B3_DOMAIN), y2: sy(gamma * B3_DOMAIN),
              stroke: "#94A3B8", "stroke-width": 1.2, "stroke-dasharray": "4 5", opacity: 0.6
            }));
          }

          // Nested ghost squares in Steps 3-4 showing progressive contraction from k=0..kIdx-1
          if (isIterate || isFree) {
            for (let j = 0; j < kIdx; j++) {
              const rPx = sLen(dists[j]);
              if (rPx > 2) {
                boxLayer.appendChild(S.el("rect", {
                  x: sx(trajU[j][0]) - rPx, y: sy(trajU[j][1]) - rPx,
                  width: rPx * 2, height: rPx * 2,
                  fill: "none", stroke: P.brandLight, "stroke-width": 1.1,
                  "stroke-dasharray": "5 5", opacity: 0.28
                }));
              }
            }
          }

          // 1. Current L_inf Square centered at U_k with half-side d_k
          const curRadPx = sLen(dCur);
          const curHot = hKey === "curBox" || isInitBox;
          if (curRadPx > 1) {
            boxLayer.appendChild(S.el("rect", {
              x: sx(Uk[0]) - curRadPx, y: sy(Uk[1]) - curRadPx,
              width: curRadPx * 2, height: curRadPx * 2,
              fill: P.brandLight, "fill-opacity": curHot ? 0.12 : 0.06,
              stroke: P.brand, "stroke-width": curHot ? 2.8 : 2.0, "stroke-dasharray": "8 5"
            }));
          }

          // In Step 1, show orthogonal projections |Delta V(S4)| and |Delta V(S7)| so L_inf norm is crystal clear!
          if (isInitBox) {
            const ux = sx(sim.u0[0]), uy = sy(sim.u0[1]);
            const vx = sx(sim.v0[0]), vy = sy(sim.v0[1]);
            const dxVal = Math.abs(sim.u0[0] - sim.v0[0]);
            const dyVal = Math.abs(sim.u0[1] - sim.v0[1]);
            const xDom = dxVal >= dyVal;
            boxLayer.appendChild(S.el("line", {
              x1: ux, y1: uy, x2: vx, y2: uy,
              stroke: xDom ? P.brand : P.subtle, "stroke-width": xDom ? 2.6 : 1.6, "stroke-dasharray": "4 3"
            }));
            boxLayer.appendChild(S.el("line", {
              x1: vx, y1: uy, x2: vx, y2: vy,
              stroke: !xDom ? P.brand : P.subtle, "stroke-width": !xDom ? 2.6 : 1.6, "stroke-dasharray": "4 3"
            }));
            S.mathLabel(g, {
              x: (ux + vx) / 2, y: uy - 16, w: 196, h: 24,
              tex: `|\\Delta V(\\mathrm{S4})| = ${dxVal.toFixed(2)}`,
              size: 12.6, color: xDom ? P.brand : P.muted, bg: P.white
            });
            S.mathLabel(g, {
              x: vx - 8, y: (uy + vy) / 2, w: 186, h: 24,
              tex: `|\\Delta V(\\mathrm{S7})| = ${dyVal.toFixed(2)}`,
              size: 12.6, color: !xDom ? P.brand : P.muted, anchor: "end", bg: P.white
            });
          }

          // 2 & 3. Live morphing box & contracted teal upper-bound box B_inf(U_{k+1}, gamma * d_k) (Steps 2-4)
          if (!isInitBox) {
            const morphRadPx = sLen(S.lerp(dCur, gammaBound, f));
            if (morphRadPx > 1 && f > 0.02 && f < 0.98) {
              boxLayer.appendChild(S.el("rect", {
                x: sx(Umorph[0]) - morphRadPx, y: sy(Umorph[1]) - morphRadPx,
                width: morphRadPx * 2, height: morphRadPx * 2,
                fill: P.tealLight, "fill-opacity": 0.11,
                stroke: P.tealLight, "stroke-width": 1.6, opacity: 0.85
              }));
            }

            const nextBoundPx = sLen(gammaBound);
            const nextHot = hKey === "nextBox" || hKey === "ratio" || isOneStep;
            if (nextBoundPx > 1 && (f > 0.15 || isIterate || isFree)) {
              const boxOp = isOneStep ? S.clamp((f - 0.15) / 0.55, 0, 1) : 1;
              boxLayer.appendChild(S.el("rect", {
                x: sx(Un[0]) - nextBoundPx, y: sy(Un[1]) - nextBoundPx,
                width: nextBoundPx * 2, height: nextBoundPx * 2,
                fill: P.teal, "fill-opacity": (nextHot ? 0.15 : 0.08) * boxOp,
                stroke: P.teal, "stroke-width": nextHot ? 2.8 : 2.2, opacity: boxOp
              }));
            }
          }
          g.appendChild(boxLayer);

          // Unique Fixed Point v_pi* (Steps 2-4)
          const fsx = sx(vStar[0]), fsy = sy(vStar[1]);
          if (!isInitBox) {
            const fixHot = hKey === "fixed" || isIterate;
            g.appendChild(S.el("circle", {
              cx: fsx, cy: fsy, r: fixHot ? 40 : 28, fill: "url(#glow-teal)"
            }));
            g.appendChild(S.el("line", { x1: fsx - 11, y1: fsy, x2: fsx + 11, y2: fsy, stroke: P.teal, "stroke-width": 2 }));
            g.appendChild(S.el("line", { x1: fsx, y1: fsy - 11, x2: fsx, y2: fsy + 11, stroke: P.teal, "stroke-width": 2 }));
            g.appendChild(S.el("circle", {
              cx: fsx, cy: fsy, r: fixHot ? 8 : 6.5, fill: P.teal, stroke: P.white, "stroke-width": 2.2
            }));
            S.mathLabel(g, {
              x: fsx + 12, y: fsy - 14, w: 56, h: 26,
              tex: "v_\\pi^\\star", size: 15, color: P.teal, anchor: "start"
            });
          }

          // Trajectories & step mapping arrows
          if (isOneStep) {
            // Draw single-step arrows U_0 -> U_1 and V_0 -> V_1 cleanly
            S.arrow(g, {
              x1: sx(trajU[0][0]), y1: sy(trajU[0][1]),
              x2: sx(trajU[1][0]), y2: sy(trajU[1][1]),
              color: P.brand, width: 2.8, marker: "arr-brand", progress: Math.max(0.06, f)
            });
            S.arrow(g, {
              x1: sx(trajV[0][0]), y1: sy(trajV[0][1]),
              x2: sx(trajV[1][0]), y2: sy(trajV[1][1]),
              color: P.gold, width: 2.8, marker: "arr-gold", progress: Math.max(0.06, f)
            });
            if (f > 0.72) {
              const ptOp = S.clamp((f - 0.72) / 0.28, 0, 1);
              g.appendChild(S.el("circle", { cx: sx(trajU[1][0]), cy: sy(trajU[1][1]), r: 6.5, fill: P.brand, stroke: P.white, "stroke-width": 2, opacity: ptOp }));
              g.appendChild(S.el("circle", { cx: sx(trajV[1][0]), cy: sy(trajV[1][1]), r: 6.5, fill: P.gold, stroke: P.white, "stroke-width": 2, opacity: ptOp }));
              S.mathLabel(g, { x: sx(trajU[1][0]) - 10, y: sy(trajU[1][1]) - 12, w: 46, h: 24, tex: "U_1", size: 13.5, color: P.brand, anchor: "end", opacity: ptOp });
              S.mathLabel(g, { x: sx(trajV[1][0]) + 10, y: sy(trajV[1][1]) + 14, w: 46, h: 24, tex: "V_1", size: 13.5, color: P.gold, anchor: "start", opacity: ptOp });
            }
          } else if (isIterate || isFree) {
            const maxVisibleJ = isIterate ? Math.min(B3_MAX_K, Math.ceil(sim.kFloat)) : B3_MAX_K;
            const drawTraj = (arr, color, prefix) => {
              const pts = arr.slice(0, maxVisibleJ + 1);
              if (pts.length >= 2) {
                const pathD = pts.map((pt, i) => `${i === 0 ? "M" : "L"} ${sx(pt[0]).toFixed(1)} ${sy(pt[1]).toFixed(1)}`).join(" ");
                g.appendChild(S.el("path", { d: pathD, fill: "none", stroke: color, "stroke-width": 2.3, opacity: 0.72 }));
              }
              for (let j = 1; j <= maxVisibleJ; j++) {
                const cx = sx(arr[j][0]), cy = sy(arr[j][1]);
                const isFocusPt = j === kIdx || j === kIdx + 1;
                g.appendChild(S.el("circle", {
                  cx, cy, r: isFocusPt ? 5.6 : 3.6,
                  fill: color, stroke: P.white, "stroke-width": isFocusPt ? 2 : 1.2
                }));
                if (j === kIdx + 1 && j <= 3 && Math.hypot(cx - fsx, cy - fsy) > 48) {
                  S.mathLabel(g, {
                    x: cx + (prefix === "U" ? -10 : 10),
                    y: cy + (prefix === "U" ? -12 : 14),
                    w: 44, h: 24, tex: `${prefix}_${j}`, size: 12.6, color,
                    anchor: prefix === "U" ? "end" : "start"
                  });
                }
              }
            };
            drawTraj(trajU, P.brand, "U");
            drawTraj(trajV, P.gold, "V");
          }

          // Live morphing beads U(t) and V(t) (Steps 2-4)
          if (!isInitBox) {
            g.appendChild(S.el("line", {
              x1: sx(Umorph[0]), y1: sy(Umorph[1]),
              x2: sx(Vmorph[0]), y2: sy(Vmorph[1]),
              stroke: P.slate, "stroke-width": 1.5, "stroke-dasharray": "4 3", opacity: 0.65
            }));
            g.appendChild(S.el("circle", {
              cx: sx(Umorph[0]), cy: sy(Umorph[1]), r: 7,
              fill: P.brandLight, stroke: P.white, "stroke-width": 2.2
            }));
            g.appendChild(S.el("circle", {
              cx: sx(Vmorph[0]), cy: sy(Vmorph[1]), r: 7,
              fill: P.goldLight, stroke: P.white, "stroke-width": 2.2
            }));
          }

          // Draggable initial handles U0 and V0 (always interactive, pulsing cue highlighted in Step 4)
          const clampDomain = (svgX, svgY) => [
            S.clamp(((svgX - px) / size) * B3_DOMAIN, 0.03, B3_DOMAIN - 0.03),
            S.clamp(((py + size - svgY) / size) * B3_DOMAIN, 0.03, B3_DOMAIN - 0.03)
          ];
          S.draggable(g, {
            id: "u0-handle",
            x: sx(sim.u0[0]), y: sy(sim.u0[1]),
            r: 12, color: P.brand,
            label: isFree ? "$U_0$（拖动）" : "$U_0$",
            sub: `$(${sim.u0[0].toFixed(2)},\\, ${sim.u0[1].toFixed(2)})$`,
            pulse: isFree, ctx,
            onDrag: (mx, my) => { sim.u0 = clampDomain(mx, my); }
          });
          S.draggable(g, {
            id: "v0-handle",
            x: sx(sim.v0[0]), y: sy(sim.v0[1]),
            r: 12, color: P.gold,
            label: isFree ? "$V_0$（拖动）" : "$V_0$",
            sub: `$(${sim.v0[0].toFixed(2)},\\, ${sim.v0[1].toFixed(2)})$`,
            pulse: isFree, ctx,
            onDrag: (mx, my) => { sim.v0 = clampDomain(mx, my); }
          });

          /* ---------- VERTICAL DIVIDER ---------- */
          g.appendChild(S.el("line", {
            x1: 682, y1: 158, x2: 682, y2: 758, stroke: P.rule, "stroke-width": 1.2
          }));

          /* ---------- RIGHT STAGE (x: 710..1548): Decluttered Proof Inspector ---------- */
          const rx = 710, rw = 838;

          // --- Row 1 (y: 156..244): Compact Operator & Fixed Point Strip ---
          g.appendChild(S.el("rect", {
            x: rx, y: 156, width: 516, height: 88, rx: 10,
            fill: P.mathWhisper, stroke: P.brand, "stroke-opacity": 0.30, "stroke-width": 1.2
          }));
          S.tex(g, {
            x: rx + 14, y: 162, w: 492, h: 36,
            tex: `(\\mathcal{T}_\\pi V)(\\mathrm{S4}) = ${(1 - pSlip).toFixed(2)} + ${(gamma * pSlip).toFixed(2)}\\,V(\\mathrm{S4})`,
            fontSize: 15, color: P.navy, align: "left"
          });
          S.tex(g, {
            x: rx + 14, y: 202, w: 492, h: 34,
            tex: `(\\mathcal{T}_\\pi V)(\\mathrm{S7}) = ${gamma.toFixed(2)}\\,V(\\mathrm{S4}), \\quad \\|J_{\\mathcal{T}_\\pi}\\|_\\infty = ${gamma.toFixed(2)}`,
            fontSize: 15, color: P.teal, align: "left"
          });

          const fixCardOp = isInitBox ? 0.35 : 1;
          const fixCardG = S.el("g", { opacity: fixCardOp });
          fixCardG.appendChild(S.el("rect", {
            x: rx + 532, y: 156, width: 306, height: 88, rx: 10,
            fill: P.tealPale, stroke: P.teal, "stroke-opacity": 0.42, "stroke-width": 1.3
          }));
          S.richText(fixCardG, {
            x: rx + 546, y: 164, w: 278, h: 26,
            text: "唯一不动点 $v_\\pi^\\star = \\mathcal{T}_\\pi v_\\pi^\\star$",
            fontSize: 13.8, weight: 800, color: P.teal
          });
          S.tex(fixCardG, {
            x: rx + 546, y: 196, w: 280, h: 38,
            tex: `v_\\pi^\\star = (${vStar[0].toFixed(3)},\\; ${vStar[1].toFixed(3)})`,
            fontSize: 16.5, color: P.navy, align: "left"
          });
          g.appendChild(fixCardG);

          // --- Row 2 (y: 266..452): Single-Step Contraction Ratio Inspector ---
          const showStepIdx = isInitBox ? 0 : kIdx;
          const dLeft = dists[showStepIdx];
          const dRight = dists[showStepIdx + 1];
          const stepRatio = dLeft > 1e-7 ? dRight / dLeft : 0;

          S.richText(g, {
            x: rx, y: 264, w: 520, h: 30,
            text: "单步无穷范数收缩检验（Banach 不等式）",
            fontSize: 17, weight: 800, color: P.navy
          });
          mathPill(g, S, {
            x: rx + rw, y: 278, anchor: "end", w: 184, h: 26,
            text: isInitBox ? "当前初值 $k = 0$" : `当前映射 $k = ${showStepIdx} \\to ${showStepIdx + 1}$`,
            color: P.brand, bg: P.pale, fontSize: 12.6
          });

          // Card 1: d_k (always bright even in Step 1!)
          g.appendChild(S.el("rect", {
            x: rx, y: 300, width: 408, height: 60, rx: 10,
            fill: P.pale, stroke: P.brand, "stroke-opacity": curHot ? 0.95 : 0.35, "stroke-width": curHot ? 2.4 : 1.2
          }));
          S.tex(g, {
            x: rx + 14, y: 308, w: 380, h: 44,
            tex: `d_{${showStepIdx}} = \\|U_{${showStepIdx}} - V_{${showStepIdx}}\\|_\\infty = ${dLeft.toFixed(4)}`,
            fontSize: 16.5, color: P.navy, align: "left"
          });

          // Card 2: d_{k+1} & Ratio Bar (dimmed in Step 1, spotlighted in Steps 2-4)
          const step2G = S.el("g", { opacity: isInitBox ? 0.22 : 1 });
          const nextHot = hKey === "nextBox" || hKey === "ratio" || isOneStep;
          step2G.appendChild(S.el("rect", {
            x: rx + 430, y: 300, width: 408, height: 60, rx: 10,
            fill: P.tealPale, stroke: P.teal, "stroke-opacity": nextHot ? 0.95 : 0.35, "stroke-width": nextHot ? 2.4 : 1.2
          }));
          S.tex(step2G, {
            x: rx + 444, y: 308, w: 380, h: 44,
            tex: `d_{${showStepIdx + 1}} = \\|\\mathcal{T}_\\pi U_{${showStepIdx}} - \\mathcal{T}_\\pi V_{${showStepIdx}}\\|_\\infty = ${dRight.toFixed(4)}`,
            fontSize: 16, color: P.navy, align: "left"
          });

          // Contraction Ratio Bar
          const my = 394, mh = 24;
          S.richText(step2G, {
            x: rx, y: 368, w: 540, h: 24,
            text: "单步收缩比 $d_{k+1}/d_k$（青色区为合法压缩区 $[0, \\gamma]$）",
            fontSize: 13.2, weight: 700, color: P.slate
          });
          mathPill(step2G, S, {
            x: rx + rw, y: 379, anchor: "end", w: 286, h: 24,
            text: dLeft > 1e-7
              ? `验证：$d_{${showStepIdx + 1}}/d_{${showStepIdx}} = ${stepRatio.toFixed(3)} \\le \\gamma = ${gamma.toFixed(2)}$`
              : "两点已重合：距离恒为 $0$",
            color: P.green, bg: P.greenPale, fontSize: 12.2
          });

          step2G.appendChild(S.el("rect", {
            x: rx, y: my, width: rw, height: mh, rx: 7,
            fill: "#F1F5F9", stroke: "#CBD5E1", "stroke-width": 1.1
          }));
          step2G.appendChild(S.el("rect", {
            x: rx, y: my, width: rw * gamma, height: mh, rx: 7,
            fill: "#CCFBF1", "fill-opacity": hKey === "ratio" ? 0.95 : 0.72
          }));
          const ratioFillW = Math.max(3, rw * S.clamp(stepRatio, 0, 1));
          step2G.appendChild(S.el("rect", {
            x: rx, y: my + 4, width: ratioFillW, height: mh - 8, rx: 5, fill: P.teal
          }));
          const gxLine = rx + rw * gamma;
          step2G.appendChild(S.el("line", {
            x1: gxLine, y1: my - 5, x2: gxLine, y2: my + mh + 5,
            stroke: P.red, "stroke-width": hKey === "ratio" ? 3.2 : 2.4
          }));
          S.mathLabel(step2G, {
            x: S.clamp(gxLine, rx + 96, rx + rw - 96), y: my + mh + 18, w: 160, h: 24,
            tex: `\\gamma = ${gamma.toFixed(2)}`, size: 13, color: P.red
          });
          step2G.appendChild(S.el("text", { x: rx, y: my + mh + 20, fill: P.subtle, "font-size": 12 }, "0.00"));
          step2G.appendChild(S.el("text", { x: rx + rw, y: my + mh + 20, fill: P.subtle, "font-size": 12, "text-anchor": "end" }, "1.00"));
          g.appendChild(step2G);

          // --- Row 3 (y: 468..754): Multi-Step Shrinkage Ladder (k = 0..5) ---
          const ladOpacity = isInitBox ? 0.18 : (isOneStep ? 0.30 : 1);
          const ladG = S.el("g", { opacity: ladOpacity });

          S.richText(ladG, {
            x: rx, y: 468, w: 660, h: 30,
            text: "逐次迭代压缩阶梯：实测 $d_k$（深色）与理论包络 $\\gamma^k d_0$（浅蓝）",
            fontSize: 16.5, weight: 800, color: P.navy
          });

          const d0Ref = Math.max(0.15, dists[0]);
          const ladBarX = rx + 76, ladBarW = 532;
          for (let j = 0; j <= B3_MAX_K; j++) {
            const ly = 522 + j * 42;
            const boundJ = Math.pow(gamma, j) * dists[0];
            const fracBound = S.clamp(boundJ / d0Ref, 0, 1);
            const fracAct = S.clamp(dists[j] / d0Ref, 0, 1);
            const isActive = !isInitBox && (j === kIdx || j === kIdx + 1);

            S.mathLabel(ladG, {
              x: rx + 62, y: ly, w: 64, h: 26,
              tex: `k=${j}`, size: 13.5, color: isActive ? P.brand : P.slate, anchor: "end"
            });

            ladG.appendChild(S.el("rect", {
              x: ladBarX, y: ly - 10, width: ladBarW, height: 20, rx: 5, fill: "#F1F5F9"
            }));
            ladG.appendChild(S.el("rect", {
              x: ladBarX, y: ly - 10, width: Math.max(3, ladBarW * fracBound), height: 20, rx: 5,
              fill: "#BFDBFE", stroke: isActive ? P.brandLight : "none", "stroke-width": 1
            }));
            ladG.appendChild(S.el("rect", {
              x: ladBarX, y: ly - 7, width: Math.max(2, ladBarW * fracAct), height: 14, rx: 4,
              fill: j === kIdx + 1 && !isInitBox ? P.teal : (j === kIdx && !isInitBox ? P.brand : "#64748B")
            }));

            S.tex(ladG, {
              x: ladBarX + ladBarW + 14, y: ly - 14, w: 216, h: 28,
              tex: `${dists[j].toFixed(3)} \\le ${boundJ.toFixed(3)}`,
              fontSize: 13.5, color: isActive ? P.navy : P.muted, align: "right"
            });
          }
          g.appendChild(ladG);

          /* ---------- BOTTOM LINKED EQUATION STRIP (KaTeX) ---------- */
          S.linkedEq(g, {
            x: 56, y: 774, w: 1492, h: 60, fontSize: 16.5, ctx,
            tokens: [
              { text: "Banach 压缩定理：", w: 158 },
              { tex: "\\|\\mathcal{T}_\\pi U - \\mathcal{T}_\\pi V\\|_\\infty", key: "nextBox", color: P.teal, bg: P.tealPale, w: 238 },
              { tex: "\\le", w: 36 },
              { tex: "\\gamma", key: "ratio", color: P.red, bg: P.redPale, w: 46 },
              { tex: "\\cdot", w: 26 },
              { tex: "\\|U - V\\|_\\infty", key: "curBox", color: P.brand, bg: P.pale, w: 146 },
              { tex: "\\Rightarrow", w: 40 },
              { text: "唯一不动点", w: 96 },
              { tex: `v_\\pi^\\star = (${vStar[0].toFixed(3)},\\; ${vStar[1].toFixed(3)})`, key: "fixed", color: P.gold, bg: P.goldPale, w: 256 }
            ]
          });
        }
      },

      /* ====================================================================
         Beat 4 (自测): 第 3 章三道随堂自测题
         ==================================================================== */
      {
        tag: "自测",
        title: "第 3 章随堂自测：折扣翻转、压缩率与价值关系",
        shortTitle: "第 3 章随堂自测",
        core: "检验折扣临界阈值求解、Banach 压缩误差上界计算以及 $v_\\pi$ 与 $q_\\pi$ 之间的精确恒等式",
        caption: "请完成下方三道第 3 章随堂自测题，巩固有限 MDP、折扣回报与 Bellman 压缩算子的核心数学关系。",
        duration: 4,
        render(g, progress, params, S) {
          const P = S.P;
          const cols = [
            {
              x: 42, title: "一、泥地 MDP 与回报采样", accent: P.brand,
              lines: [
                "五元组 $(\\mathcal{S}, \\mathcal{A}, p, d_0, \\gamma)$",
                "后继状态 $s'$ 与奖励 $r$ 由一步联合概率 $p(s',r\\mid s,a)$ 决定",
                "单局样本回报均值 $\\bar{G}_N$ 收敛至 $q(\\mathrm{S7}, a)$"
              ]
            },
            {
              x: 558, title: "二、Bellman 算子逐轮更新", accent: P.teal,
              lines: [
                "同步迭代 $V_{k+1} = \\mathcal{T} V_k$",
                "非零价值由终点 $\\mathrm{G}$ 逐轮向全图回传",
                "最优更新 $\\mathcal{T}^\\star$ 与期望更新 $\\mathcal{T}_\\pi$ 对照"
              ]
            },
            {
              x: 1074, title: "三、无穷范数 Banach 压缩", accent: P.gold,
              lines: [
                "$\\|\\mathcal{T}_\\pi U - \\mathcal{T}_\\pi V\\|_\\infty \\le \\gamma \\|U - V\\|_\\infty$",
                "$\\gamma < 1$ 保证唯一不动点 $v^\\star$（或 $v_\\pi$）",
                "误差指数衰减 $\\|V_k - v^\\star\\|_\\infty \\le \\gamma^k \\|V_0 - v^\\star\\|_\\infty$"
              ]
            }
          ];
          cols.forEach(c => {
            S.card(g, { x: c.x, y: 170, w: 484, h: 640, title: c.title, accent: c.accent, fill: P.pale });
            c.lines.forEach((ln, li) => {
              S.richText(g, {
                x: c.x + 24, y: 248 + li * 62, w: 436, h: 48,
                text: ln, fontSize: 16.5, weight: 600, color: P.ink, lineHeight: 1.45
              });
            });
          });
        },
        questions: [
          {
            type: "number",
            prompt: "某决策任务中，选近处动作 $1$ 步即得 $+2$ 并终止；选远处动作前 $4$ 步得 $0$，第 $5$ 步得 $+10$ 并终止。使两动作起点价值恰好相等的临界折扣率 $\\gamma^\\star = (2/10)^{1/4}$ 约等于多少？（保留三位小数）",
            answer: 0.669,
            tol: 0.01,
            explain: "由 $2 = 10\\gamma^4$ 得 $\\gamma^4 = 0.2$，解得 $\\gamma^\\star = 0.2^{1/4} \\approx 0.6687 \\approx 0.669$。当 $\\gamma > 0.669$ 时远端奖励更优。"
          },
          {
            type: "number",
            prompt: "设有限 MDP 的折扣率 $\\gamma = 0.8$，初始价值向量满足 $\\|V_0 - v^\\star\\|_\\infty = 10$。连续施加 $k = 2$ 次 Bellman 最优算子 $\\mathcal{T}^\\star$ 后，Banach 压缩定理保证的误差上界 $\\gamma^2 \\|V_0 - v^\\star\\|_\\infty$ 为多少？",
            answer: 6.4,
            tol: 0.05,
            explain: "由 $\\|(\\mathcal{T}^\\star)^2 V_0 - v^\\star\\|_\\infty \\le \\gamma^2 \\|V_0 - v^\\star\\|_\\infty$，代入得 $0.8^2 \\times 10 = 0.64 \\times 10 = 6.4$。"
          },
          {
            type: "choice",
            prompt: "关于固定平稳策略 $\\pi$ 下的状态价值 $v_\\pi(s)$ 与状态-动作价值 $q_\\pi(s, a)$，以下哪一项恒等式严格成立？",
            options: [
              "$v_\\pi(s) = \\max_a q_\\pi(s, a)$",
              "$v_\\pi(s) = \\sum_a \\pi(a \\mid s)\\, q_\\pi(s, a)$",
              "$q_\\pi(s, a) = \\sum_{s'} P(s' \\mid s, a)\\, v_\\pi(s')$（不含即时奖励）",
              "$v_\\pi(s)$ 只取决于一步联合概率 $p$，与策略 $\\pi$ 无关"
            ],
            answer: 1,
            explain: "状态价值是该状态下按策略 $\\pi$ 选动作的状态-动作价值加权平均：$v_\\pi(s) = \\sum_a \\pi(a\\mid s)\\, q_\\pi(s,a)$。取 $\\max_a$ 对应的是最优价值 $v^\\star(s)$ 而非一般策略 $v_\\pi(s)$。"
          }
        ]
      }
    ]
  });
})();
