/* ==========================================================================
   第 4 章：动态规划与广义策略迭代 (v2.1 分步引导与离线 KaTeX 版)
   4 节拍交互式矢量动画 · 严格对齐 Slides v2.1 Academic Blue 视觉语言
   ========================================================================== */
(function () {
  "use strict";

  const DIRS = [
    { id: "U", dr: -1, dc: 0, sym: "↑", tex: "\\uparrow", name: "向上", angle: -Math.PI / 2 },
    { id: "D", dr: 1, dc: 0, sym: "↓", tex: "\\downarrow", name: "向下", angle: Math.PI / 2 },
    { id: "L", dr: 0, dc: -1, sym: "←", tex: "\\leftarrow", name: "向左", angle: Math.PI },
    { id: "R", dr: 0, dc: 1, sym: "→", tex: "\\rightarrow", name: "向右", angle: 0 }
  ];
  const PERP_DIRS = [
    [2, 3],
    [2, 3],
    [0, 1],
    [0, 1]
  ];

  function cloneMat(mat) {
    return mat.map(row => row.slice());
  }

  function makeZeroGrid() {
    return Array.from({ length: 4 }, () => new Array(4).fill(0));
  }

  function wrapAngle(a) {
    let x = a;
    while (x > Math.PI) x -= 2 * Math.PI;
    while (x < -Math.PI) x += 2 * Math.PI;
    return x;
  }

  function lerpAngle(a, b, t) {
    return a + wrapAngle(b - a) * t;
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

  /* Crisp vector arrow centered at (cx, cy) with length & rotation */
  function drawDirArrow(parent, S, { cx, cy, angle, len = 18, color, width = 2.6, opacity = 1 }) {
    if (len <= 1 || opacity <= 0.02) return;
    const cos = Math.cos(angle), sin = Math.sin(angle);
    const x1 = cx - cos * (len * 0.42);
    const y1 = cy - sin * (len * 0.42);
    const x2 = cx + cos * (len * 0.58);
    const y2 = cy + sin * (len * 0.58);
    const head = Math.min(7.5, Math.max(4.5, len * 0.34));
    const h1x = x2 - head * Math.cos(angle - 0.54);
    const h1y = y2 - head * Math.sin(angle - 0.54);
    const h2x = x2 - head * Math.cos(angle + 0.54);
    const h2y = y2 - head * Math.sin(angle + 0.54);
    const g = S.el("g", { opacity });
    g.appendChild(S.el("line", {
      x1: x1.toFixed(1), y1: y1.toFixed(1), x2: x2.toFixed(1), y2: y2.toFixed(1),
      stroke: color, "stroke-width": width, "stroke-linecap": "round"
    }));
    g.appendChild(S.el("path", {
      d: `M ${h1x.toFixed(1)} ${h1y.toFixed(1)} L ${x2.toFixed(1)} ${y2.toFixed(1)} L ${h2x.toFixed(1)} ${h2y.toFixed(1)}`,
      fill: "none", stroke: color, "stroke-width": width, "stroke-linecap": "round", "stroke-linejoin": "round"
    }));
    parent.appendChild(g);
  }

  /* ========================================================================
     BEAT 1 SIMULATION: Editable 4x4 GridWorld Policy Evaluation & Improvement
     Terminal corners at (0,0) and (3,3), normal step r = -1, high-cost r = -3
     ======================================================================== */
  function isB1Term(r, c) {
    return (r === 0 && c === 0) || (r === 3 && c === 3);
  }

  function defaultB1Terrain() {
    const t = Array.from({ length: 4 }, () => new Array(4).fill("normal"));
    t[0][0] = "term";
    t[3][3] = "term";
    return t;
  }

  function makeUniformPolicy() {
    return Array.from({ length: 4 }, () =>
      Array.from({ length: 4 }, () => [0.25, 0.25, 0.25, 0.25])
    );
  }

  function clonePolicy(pi) {
    return pi.map(row => row.map(cell => cell.slice()));
  }

  function b1StepTransition(terrain, r, c, aIdx) {
    if (isB1Term(r, c)) return { nr: r, nc: c, rew: 0, bounced: false };
    const d = DIRS[aIdx];
    let nr = r + d.dr;
    let nc = c + d.dc;
    let bounced = false;
    if (nr < 0 || nr >= 4 || nc < 0 || nc >= 4 || terrain[nr][nc] === "wall") {
      nr = r;
      nc = c;
      bounced = true;
    }
    let rew = -1.0;
    if (!bounced && terrain[nr][nc] === "cost") rew = -3.0;
    else if (bounced && terrain[r][c] === "cost") rew = -3.0;
    return { nr, nc, rew, bounced };
  }

  function b1CellQValues(terrain, V, r, c, gamma) {
    const qs = [];
    for (let a = 0; a < 4; a++) {
      const tr = b1StepTransition(terrain, r, c, a);
      const vNext = isB1Term(tr.nr, tr.nc) ? 0 : V[tr.nr][tr.nc];
      qs.push({
        a,
        dir: DIRS[a],
        nr: tr.nr,
        nc: tr.nc,
        rew: tr.rew,
        vNext,
        bounced: tr.bounced,
        q: tr.rew + gamma * vNext
      });
    }
    return qs;
  }

  function b1GreedyWeights(qs) {
    let bestQ = -1e9;
    for (let a = 0; a < 4; a++) {
      if (qs[a].q > bestQ) bestQ = qs[a].q;
    }
    const winners = [];
    for (let a = 0; a < 4; a++) {
      if (Math.abs(qs[a].q - bestQ) <= 1e-6) winners.push(a);
    }
    const w = [0, 0, 0, 0];
    winners.forEach(a => { w[a] = 1 / winners.length; });
    return { weights: w, winners, bestQ };
  }

  function b1PrimaryAngle(weights) {
    let bestA = 0, bestW = -1;
    for (let a = 0; a < 4; a++) {
      if (weights[a] > bestW) { bestW = weights[a]; bestA = a; }
    }
    return DIRS[bestA].angle;
  }

  function resetB1Values(sim) {
    sim.V = makeZeroGrid();
    sim.prevV = makeZeroGrid();
    sim.dispV = makeZeroGrid();
    sim.pi = makeUniformPolicy();
    sim.dispPi = makeUniformPolicy();
    sim.primaryAngle = Array.from({ length: 4 }, () => new Array(4).fill(0));
    sim.evalSweep = 0;
    sim.impCount = 0;
    sim.impBlend = 0;
    sim.lastDelta = 0;
    sim.valMorph = 1;
    sim.impFlash = 0;
    sim.flippedCells = new Set();
    sim.timer = 0;
    sim.improvedInStep3 = false;
    sim.step3EvalDone = 0;
  }

  function runB1EvalSweep(sim, gamma) {
    sim.prevV = cloneMat(sim.V);
    const nextV = makeZeroGrid();
    let maxDiff = 0;
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 4; c++) {
        if (isB1Term(r, c) || sim.terrain[r][c] === "wall") continue;
        const qs = b1CellQValues(sim.terrain, sim.V, r, c, gamma);
        let acc = 0;
        for (let a = 0; a < 4; a++) acc += sim.pi[r][c][a] * qs[a].q;
        nextV[r][c] = acc;
        maxDiff = Math.max(maxDiff, Math.abs(acc - sim.V[r][c]));
      }
    }
    sim.V = nextV;
    sim.evalSweep += 1;
    sim.lastDelta = maxDiff;
    sim.valMorph = 0;
    return maxDiff;
  }

  function runB1GreedyImprove(sim, gamma) {
    const newPi = clonePolicy(sim.pi);
    const flipped = new Set();
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 4; c++) {
        if (isB1Term(r, c) || sim.terrain[r][c] === "wall") continue;
        const qs = b1CellQValues(sim.terrain, sim.V, r, c, gamma);
        const { weights } = b1GreedyWeights(qs);
        let changed = false;
        for (let a = 0; a < 4; a++) {
          if (Math.abs(weights[a] - sim.pi[r][c][a]) > 1e-3) changed = true;
        }
        if (changed) flipped.add(`${r},${c}`);
        newPi[r][c] = weights;
      }
    }
    sim.pi = newPi;
    sim.impCount += 1;
    sim.impFlash = 1.0;
    sim.flippedCells = flipped;
    return flipped.size;
  }

  function makeBeat1State(params, preseed) {
    const sim = {
      terrain: defaultB1Terrain(),
      focusCell: [0, 2],
      V: makeZeroGrid(),
      prevV: makeZeroGrid(),
      dispV: makeZeroGrid(),
      pi: makeUniformPolicy(),
      dispPi: makeUniformPolicy(),
      primaryAngle: Array.from({ length: 4 }, () => new Array(4).fill(0)),
      evalSweep: 0,
      impCount: 0,
      impBlend: 0,
      lastDelta: 0,
      valMorph: 1,
      impFlash: 0,
      flippedCells: new Set(),
      timer: 0,
      improvedInStep3: false,
      step3EvalDone: 0
    };
    if (preseed) {
      const g = params ? params.gamma : 0.90;
      for (let k = 0; k < 26; k++) runB1EvalSweep(sim, g);
      runB1GreedyImprove(sim, g);
      sim.dispV = cloneMat(sim.V);
      sim.dispPi = clonePolicy(sim.pi);
      sim.impBlend = 1;
      for (let r = 0; r < 4; r++) {
        for (let c = 0; c < 4; c++) {
          sim.primaryAngle[r][c] = b1PrimaryAngle(sim.pi[r][c]);
        }
      }
      sim.valMorph = 1;
      sim.impFlash = 0.25;
    }
    return sim;
  }

  function ensureFocusValid(sim) {
    const [r, c] = sim.focusCell;
    if (isB1Term(r, c) || sim.terrain[r][c] === "wall") {
      for (let rr = 0; rr < 4; rr++) {
        for (let cc = 0; cc < 4; cc++) {
          if (!isB1Term(rr, cc) && sim.terrain[rr][cc] !== "wall") {
            sim.focusCell = [rr, cc];
            return;
          }
        }
      }
    }
  }

  /* ========================================================================
     BEAT 2 SIMULATION: Synchronous 4x4 Stochastic GridWorld (PI vs VI)
     Goal (0,0) +10, Walls (1,1) & (2,2), Hazard (0,2) -2, Normal -0.1
     80% intended, 10% perp-left, 10% perp-right -> 13 non-terminal states
     1 VI optimal sweep = 13 * 4 = 52 action-backups
     1 PI greedy pass   = 13 * 4 = 52 action-backups
     1 PI inner eval    = 13 * 1 = 13 action-backups
     ======================================================================== */
  const B2_WALLS = new Set(["1,1", "2,2"]);
  const B2_GOAL = "0,0";
  const B2_HAZARD = "0,2";
  const B2_MAX_BUDGET = 920;

  function isB2Wall(r, c) {
    return r < 0 || r >= 4 || c < 0 || c >= 4 || B2_WALLS.has(`${r},${c}`);
  }
  function isB2Goal(r, c) {
    return `${r},${c}` === B2_GOAL;
  }

  function b2QVal(V, r, c, a, gamma) {
    const cands = [
      [a, 0.80],
      [PERP_DIRS[a][0], 0.10],
      [PERP_DIRS[a][1], 0.10]
    ];
    let sum = 0;
    for (let i = 0; i < cands.length; i++) {
      const dir = cands[i][0];
      const prob = cands[i][1];
      let nr = r + DIRS[dir].dr;
      let nc = c + DIRS[dir].dc;
      if (isB2Wall(nr, nc)) { nr = r; nc = c; }
      let rew = -0.1;
      if (isB2Goal(nr, nc)) rew = 10.0;
      else if (`${nr},${nc}` === B2_HAZARD) rew = -2.0;
      sum += prob * (rew + gamma * (isB2Goal(nr, nc) ? 0 : V[nr][nc]));
    }
    return sum;
  }

  function b2InfErr(V, Vstar) {
    let m = 0;
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 4; c++) {
        if (isB2Wall(r, c) || isB2Goal(r, c)) continue;
        m = Math.max(m, Math.abs(V[r][c] - Vstar[r][c]));
      }
    }
    return m;
  }

  function b2GreedyPolicy(V, gamma) {
    const pol = Array.from({ length: 4 }, () => new Array(4).fill(0));
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 4; c++) {
        if (isB2Wall(r, c) || isB2Goal(r, c)) continue;
        let ba = 0, bq = -1e9;
        for (let a = 0; a < 4; a++) {
          const q = b2QVal(V, r, c, a, gamma);
          if (q > bq + 1e-9) { bq = q; ba = a; }
        }
        pol[r][c] = ba;
      }
    }
    return pol;
  }

  const B2_CACHE = {};

  function computeB2Traces(gamma, evalM) {
    const key = `${gamma.toFixed(2)}_${evalM}`;
    if (B2_CACHE[key]) return B2_CACHE[key];

    // Exact v* via 500 VI iterations
    let Vstar = makeZeroGrid();
    for (let it = 0; it < 500; it++) {
      const nV = makeZeroGrid();
      for (let r = 0; r < 4; r++) {
        for (let c = 0; c < 4; c++) {
          if (isB2Wall(r, c) || isB2Goal(r, c)) continue;
          let b = -1e9;
          for (let a = 0; a < 4; a++) b = Math.max(b, b2QVal(Vstar, r, c, a, gamma));
          nV[r][c] = b;
        }
      }
      Vstar = nV;
    }

    // Trace builder for Modified PI(m): m=1 is exact VI!
    function buildMPI(mDepth) {
      let V = makeZeroGrid();
      let pi = Array.from({ length: 4 }, () => new Array(4).fill(1)); // initial all-down
      let backups = 0;
      let outer = 0;
      let convBackups = null;
      let convOuter = null;
      const snaps = [{
        backups: 0,
        outer: 0,
        inner: 0,
        innerMax: mDepth,
        phase: "init",
        V: cloneMat(V),
        pi: cloneMat(pi),
        changed: new Set(),
        err: b2InfErr(V, Vstar)
      }];

      while (backups < B2_MAX_BUDGET) {
        // Greedy improvement + optimal 1-step backup (52 action-backups)
        const nV = makeZeroGrid();
        const nPi = cloneMat(pi);
        const changed = new Set();
        for (let r = 0; r < 4; r++) {
          for (let c = 0; c < 4; c++) {
            if (isB2Wall(r, c) || isB2Goal(r, c)) continue;
            let ba = 0, bq = -1e9;
            for (let a = 0; a < 4; a++) {
              const q = b2QVal(V, r, c, a, gamma);
              if (q > bq + 1e-9) { bq = q; ba = a; }
            }
            if (ba !== pi[r][c]) changed.add(`${r},${c}`);
            nPi[r][c] = ba;
            nV[r][c] = bq;
          }
        }
        V = nV;
        pi = nPi;
        outer += 1;
        backups += 52;
        const eJump = b2InfErr(V, Vstar);
        if (convBackups === null && eJump < 0.05) {
          convBackups = backups;
          convOuter = outer;
        }
        snaps.push({
          backups,
          outer,
          inner: 1,
          innerMax: mDepth,
          phase: "jump",
          V: cloneMat(V),
          pi: cloneMat(pi),
          changed,
          err: eJump
        });
        if (backups >= B2_MAX_BUDGET) break;

        // m - 1 cheap inner evaluation sweeps (13 action-backups each)
        for (let s = 2; s <= mDepth && backups < B2_MAX_BUDGET; s++) {
          const eV = makeZeroGrid();
          let delta = 0;
          for (let r = 0; r < 4; r++) {
            for (let c = 0; c < 4; c++) {
              if (isB2Wall(r, c) || isB2Goal(r, c)) continue;
              eV[r][c] = b2QVal(V, r, c, pi[r][c], gamma);
              delta = Math.max(delta, Math.abs(eV[r][c] - V[r][c]));
            }
          }
          V = eV;
          backups += 13;
          const eIn = b2InfErr(V, Vstar);
          if (convBackups === null && eIn < 0.05) {
            convBackups = backups;
            convOuter = outer;
          }
          snaps.push({
            backups,
            outer,
            inner: s,
            innerMax: mDepth,
            phase: "eval",
            V: cloneMat(V),
            pi: cloneMat(pi),
            changed: new Set(),
            err: eIn
          });
          if (delta < 1e-4) break;
        }
      }
      return { snaps, convBackups, convOuter };
    }

    const piTrace = buildMPI(evalM);
    const viTrace = buildMPI(1);
    const refDeep = buildMPI(12);
    const out = { Vstar, piTrace, viTrace, refDeep };
    B2_CACHE[key] = out;
    return out;
  }

  function snapAtBudget(snaps, budget) {
    let idx = 0;
    for (let i = 0; i < snaps.length; i++) {
      if (snaps[i].backups <= budget + 1e-6) idx = i;
      else break;
    }
    return { snap: snaps[idx], idx };
  }

  function makeBeat2State(preseed) {
    return {
      budget: preseed ? 540 : 0,
      targetBudget: preseed ? 540 : 0,
      jumpHold: 0,
      lastPiOuter: 0,
      piAngles: Array.from({ length: 4 }, () => new Array(4).fill(DIRS[1].angle)),
      viAngles: Array.from({ length: 4 }, () => new Array(4).fill(DIRS[1].angle))
    };
  }

  /* ========================================================================
     BEAT 3 SIMULATION: Policy Improvement Theorem & 2D GPI Plane Convergence
     Manifolds meeting uniquely at (u*, w*) = (0.85, 0.85)
     ======================================================================== */
  const GPI_STAR = [0.85, 0.85];

  function evalManifoldU(w) {
    const d = GPI_STAR[1] - w;
    return GPI_STAR[0] - 0.56 * d - 0.12 * d * Math.abs(d);
  }

  function impManifoldW(u) {
    const d = GPI_STAR[0] - u;
    return GPI_STAR[1] - 0.52 * d - 0.14 * d * Math.abs(d);
  }

  function computeGPITrajectory(initPt, evalDepth, gamma) {
    // Evaluation depth m determines contraction toward evaluation manifold V = v_pi
    const alpha = 1 - Math.pow(gamma, evalDepth * 0.95);
    const pts = [{ u: initPt[0], w: initPt[1], kind: "init", round: 0 }];
    let u = initPt[0];
    let w = initPt[1];
    for (let r = 1; r <= 6; r++) {
      // Horizontal step: Policy Evaluation toward V = v_pi
      const uTarget = evalManifoldU(w);
      const uNext = u + alpha * (uTarget - u);
      pts.push({ u: uNext, w, kind: "eval", round: r });
      u = uNext;
      // Vertical step: Greedy Policy Improvement onto pi = G(V)
      const wNext = impManifoldW(u);
      pts.push({ u, w: wNext, kind: "imp", round: r });
      w = wNext;
    }
    return { pts, alpha };
  }

  // Exact 2-state numerical telescoping chain E_k = (T_{pi'}^k v_pi)(s1)
  function computeTelescopingChain(gamma) {
    // Baseline policy pi: s1 -> (r=0, s2); s2 -> (r=2.0, 0.5*s2 + 0.5*s1)
    const vPi2 = 2.0 / (1 - gamma * (0.5 + 0.5 * gamma));
    const vPi1 = gamma * vPi2;
    // Improved policy pi': s1 -> (r=1.0, s2); s2 -> (r=2.5, 0.6*s2 + 0.4*s1)
    const seq = [[vPi1, vPi2]];
    for (let k = 1; k <= 8; k++) {
      const prev = seq[k - 1];
      seq.push([
        1.0 + gamma * prev[1],
        2.5 + gamma * (0.4 * prev[0] + 0.6 * prev[1])
      ]);
    }
    // Exact v_{pi'} fixed point
    let vp = [vPi1, vPi2];
    for (let it = 0; it < 300; it++) {
      vp = [
        1.0 + gamma * vp[1],
        2.5 + gamma * (0.4 * vp[0] + 0.6 * vp[1])
      ];
    }
    return { vPi: [vPi1, vPi2], seq, vPiNew: vp };
  }

  function makeBeat3State() {
    return {
      initPt: [0.15, 0.16],
      segFloat: 0,
      teleFloat: 0
    };
  }

  /* ========================================================================
     REGISTER CHAPTER 4
     ======================================================================== */
  window.RLMorph.register({
    id: "ch04",
    num: 4,
    title: "动态规划与广义策略迭代",
    subtitle: "4×4 网格策略评估与贪心提升交替、策略迭代与价值迭代计算开销对照、策略提升定理与广义策略迭代几何收敛",
    takeaway: "动态规划假设已知完整一步联合概率模型，利用全宽期望更新评估当前策略并按状态-动作价值做贪心提升；策略迭代与价值迭代同属广义策略迭代家族，按总更新次数比较可见二者在评估深度与策略切换频率上的权衡；策略提升定理通过逐期伸缩不等式链保证全局单调提升，牵引价值与策略交错收向唯一最优交点。",
    tags: ["动态规划", "策略评估与提升", "策略迭代 PI", "价值迭代 VI", "策略提升定理", "广义策略迭代"],
    beats: [
      /* ====================================================================
         Beat 1 (概念): 策略评估与策略提升的交替耦合
         ==================================================================== */
      {
        tag: "概念",
        title: "策略评估与策略提升的交替耦合",
        shortTitle: "策略评估与贪心提升",
        core: "先通过全宽期望更新 $V_{k+1} = \\mathcal{T}_\\pi V_k$ 逼近 $v_\\pi$，再依据单格状态-动作价值 $q_\\pi(s,a)$ 贪心旋转策略箭头 $\\pi'(s) = \\arg\\max_a q_\\pi(s,a)$",
        caption: "分步演示 4×4 网格上均匀随机策略的迭代评估、多轮更新逼近、贪心提升旋转箭头，以及自由点击编辑网格与状态考察。",
        steps: [
          {
            short: "均匀随机策略的初始评估",
            focus: "init_eval",
            duration: 7.0,
            caption: "起点设为均匀随机策略 $\\pi_0(a\\mid s)=0.25$ 与零初值 $V_0=0$。前两轮期望更新 $V_1, V_2$ 令所有非终态均先扣减步长代价 $r=-1$，随后靠近终态角点 $(0,0)$ 与 $(3,3)$ 的格子率先分化。",
            onEnter(sim, params) {
              sim.terrain = defaultB1Terrain();
              sim.focusCell = [0, 2];
              resetB1Values(sim);
              sim.timer = 1.0; // sweep k=1 fires shortly after entry
            }
          },
          {
            short: "多轮期望更新逼近 $v_\\pi$",
            focus: "eval_converge",
            duration: 7.5,
            caption: "持续施加迭代策略评估 $V_{k+1} = \\mathcal{T}_{\\pi_0} V_k$：价值热力图逐渐向真实 $v_{\\pi_0}$ 收敛；右侧考察格 $s=(0,2)$ 的四方向柱图拉开差距，向左动作的 $q_{\\pi_0}(s,\\leftarrow)$ 明显高于当前平均估值 $v_{\\pi_0}(s)$。",
            onEnter(sim, params) {
              sim.terrain = defaultB1Terrain();
              sim.focusCell = [0, 2];
              resetB1Values(sim);
              for (let k = 0; k < 2; k++) runB1EvalSweep(sim, params.gamma);
              sim.dispV = cloneMat(sim.V);
              sim.valMorph = 1;
              sim.timer = 0.25;
            }
          },
          {
            short: "基于 $v_\\pi$ 执行一次贪心提升",
            focus: "improve",
            duration: 7.5,
            caption: "在逼近 $v_{\\pi_0}$ 后执行一次贪心提升 $\\pi'(s) = \\arg\\max_a q_{\\pi_0}(s,a)$：由于 $q_{\\pi_0}(s,a^\\star) > v_{\\pi_0}(s)$，各格策略箭头干净旋转指向更近的终态，随后继续评估时状态价值立刻整体抬升。",
            onEnter(sim, params) {
              sim.terrain = defaultB1Terrain();
              sim.focusCell = [0, 2];
              resetB1Values(sim);
              for (let k = 0; k < 24; k++) runB1EvalSweep(sim, params.gamma);
              sim.dispV = cloneMat(sim.V);
              sim.valMorph = 1;
              sim.timer = 0;
              sim.improvedInStep3 = false;
              sim.step3EvalDone = 0;
            }
          },
          {
            short: "自由点击格子与单步切换",
            focus: "free",
            duration: 7.0,
            caption: "自由探索模式：点击任意非终态格切换考察状态 $s$，或切至“改地形”点击增删障碍墙与高代价格（$r=-3$）；再点击“评估一步”与“贪心提升”观察箭头如何重新绕行。",
            onEnter(sim, params) {
              if (sim.evalSweep < 10) {
                for (let k = 0; k < 18; k++) runB1EvalSweep(sim, params.gamma);
                sim.dispV = cloneMat(sim.V);
              }
              if (sim.impCount === 0) {
                runB1GreedyImprove(sim, params.gamma);
              }
              sim.timer = 0;
            }
          }
        ],
        controls: [
          {
            id: "gamma",
            type: "slider",
            label: "折扣率 $\\gamma$",
            min: 0.70, max: 0.98, step: 0.02, default: 0.90,
            format: v => v.toFixed(2)
          },
          {
            id: "clickMode",
            type: "toggle",
            label: "点击格点",
            options: [
              { value: "inspect", label: "选中考察格 $s$" },
              { value: "edit", label: "改地形（墙 / 高代价）" }
            ],
            default: "inspect"
          },
          {
            id: "evalOnce",
            type: "button",
            label: "评估一步 ($\\mathcal{T}_\\pi$)",
            onClick: (p, sim, h) => {
              if (sim) runB1EvalSweep(sim, p.gamma);
              h.rerender();
            }
          },
          {
            id: "improveOnce",
            type: "button",
            label: "贪心提升 ($\\mathcal{G}$)",
            tone: "teal",
            onClick: (p, sim, h) => {
              if (sim) runB1GreedyImprove(sim, p.gamma);
              h.rerender();
            }
          },
          {
            id: "resetGrid",
            type: "button",
            label: "重置网格",
            tone: "gold",
            onClick: (p, sim, h) => {
              if (sim) {
                sim.terrain = defaultB1Terrain();
                sim.focusCell = [0, 2];
                resetB1Values(sim);
              }
              h.rerender();
            }
          }
        ],
        sim: {
          init(params) {
            return makeBeat1State(params, true);
          },
          onParamChange(sim, key, params) {
            if (!sim) return;
            if (key === "gamma") {
              // Keep current policy & re-evaluate gently from current V on next sweep
              sim.valMorph = 1;
            }
          },
          step(sim, dt, params, stepInfo) {
            if (!sim) return;
            const focus = (stepInfo && stepInfo.stepFocus) || "free";
            const g = params.gamma;

            // Smooth value & policy visual interpolation (calm pacing)
            sim.valMorph = Math.min(1, sim.valMorph + dt * 1.9);
            const alphaV = 1 - Math.exp(-5.2 * dt);
            const alphaPi = 1 - Math.exp(-3.2 * dt);
            if (sim.impCount > 0) {
              sim.impBlend = Math.min(1, sim.impBlend + dt * 0.72);
            } else {
              sim.impBlend = Math.max(0, sim.impBlend - dt * 1.5);
            }
            for (let r = 0; r < 4; r++) {
              for (let c = 0; c < 4; c++) {
                sim.dispV[r][c] += (sim.V[r][c] - sim.dispV[r][c]) * alphaV;
                for (let a = 0; a < 4; a++) {
                  sim.dispPi[r][c][a] += (sim.pi[r][c][a] - sim.dispPi[r][c][a]) * alphaPi;
                }
                const tgtAng = b1PrimaryAngle(sim.pi[r][c]);
                sim.primaryAngle[r][c] = lerpAngle(sim.primaryAngle[r][c], tgtAng, alphaPi);
              }
            }
            if (sim.impFlash > 0) sim.impFlash = Math.max(0, sim.impFlash - dt * 0.55);

            sim.timer += dt;
            if (focus === "init_eval") {
              // Calmly execute k=1 at ~1.7s and k=2 at ~4.3s
              if (sim.evalSweep === 0 && sim.timer >= 1.7) {
                runB1EvalSweep(sim, g);
              } else if (sim.evalSweep === 1 && sim.timer >= 4.3) {
                runB1EvalSweep(sim, g);
              }
            } else if (focus === "eval_converge") {
              // Calm cadence from k=2 up to k=24 (~0.32s per sweep)
              if (sim.evalSweep < 24 && sim.timer >= 0.30) {
                sim.timer = 0;
                runB1EvalSweep(sim, g);
              }
            } else if (focus === "improve") {
              // Wait 1.2s so learner inspects converged v_pi, then fire greedy pass!
              if (!sim.improvedInStep3 && sim.timer >= 1.2) {
                sim.improvedInStep3 = true;
                runB1GreedyImprove(sim, g);
              } else if (sim.improvedInStep3 && sim.step3EvalDone < 4 && sim.timer >= 3.4 + sim.step3EvalDone * 0.95) {
                sim.step3EvalDone += 1;
                runB1EvalSweep(sim, g);
              }
            }
          }
        },
        render(g, progress, params, S, ctx) {
          const P = S.P;
          const sim = ctx.sim;
          const gamma = params.gamma;
          const stepFocus = ctx.stepFocus || "free";
          const hKey = ctx.hoverKey;
          ensureFocusValid(sim);
          const [fr, fc] = sim.focusCell;

          const isInitEval = stepFocus === "init_eval";
          const isEvalConv = stepFocus === "eval_converge";
          const isImprove = stepFocus === "improve";
          const isFree = stepFocus === "free";

          // Value scale for soft heatmap shading
          let minV = -1.0;
          for (let r = 0; r < 4; r++) {
            for (let c = 0; c < 4; c++) {
              if (!isB1Term(r, c) && sim.terrain[r][c] !== "wall") {
                minV = Math.min(minV, sim.dispV[r][c]);
              }
            }
          }
          const spanV = Math.max(1.5, -minV);

          /* ---------- LEFT STAGE (x: 48..640): Clean Editable 4x4 GridWorld ---------- */
          S.richText(g, {
            x: 52, y: 152, w: 420, h: 30,
            text: `4×4 网格世界（$\\gamma = ${gamma.toFixed(2)}$）`,
            fontSize: 18, weight: 800, color: P.navy
          });
          mathPill(g, S, {
            x: 632, y: 166, anchor: "end", w: 204, h: 26,
            text: sim.impCount === 0
              ? `均匀策略 $\\pi_0$ · 评估第 $${sim.evalSweep}$ 轮`
              : `已提升 $${sim.impCount}$ 次 · 评估第 $${sim.evalSweep}$ 轮`,
            color: sim.impCount > 0 ? P.teal : P.brand,
            bg: sim.impCount > 0 ? P.tealPale : P.pale,
            fontSize: 12.4
          });

          const leftHint = isInitEval
            ? "步骤 ① 观察零初值 $V_0=0$ 经前两轮期望更新如何自终态分化"
            : isEvalConv
              ? "步骤 ② 持续迭代 $V_{k+1}=\\mathcal{T}_{\\pi_0} V_k$，热力值平稳逼近 $v_{\\pi_0}$"
              : isImprove
                ? "步骤 ③ 贪心提升 $\\pi'(s)=\\arg\\max_a q_{\\pi_0}(s,a)$：策略箭头干净旋转"
                : params.clickMode === "edit"
                  ? "点击任意非终态格循环切换：普通 ($-1$) → 高代价 ($-3$) → 障碍墙"
                  : "点击任意非终态格切换考察状态 $s$（或在下方切换“改地形”）";
          S.richText(g, {
            x: 52, y: 185, w: 590, h: 25,
            text: leftHint, fontSize: 13.2, weight: 600,
            color: isImprove ? P.teal : P.brand
          });

          const gx = 74, gy = 222, cs = 126, pad = 7;
          // Outer soft frame
          g.appendChild(S.el("rect", {
            x: gx - 10, y: gy - 10, width: cs * 4 + 20, height: cs * 4 + 20, rx: 14,
            fill: "#F8FAFC",
            stroke: hKey === "eval" ? P.brand : "#E2E8F0",
            "stroke-width": hKey === "eval" ? 2.2 : 1.3
          }));

          for (let r = 0; r < 4; r++) {
            for (let c = 0; c < 4; c++) {
              const cx = gx + c * cs + pad / 2;
              const cy = gy + r * cs + pad / 2;
              const tw = cs - pad, th = cs - pad;
              const mx = cx + tw / 2, my = cy + th / 2;
              const type = sim.terrain[r][c];
              const isFocus = r === fr && c === fc;
              const isFlipped = sim.flippedCells.has(`${r},${c}`) && sim.impFlash > 0.04;

              const tileG = S.el("g");
              let fill = P.white;
              let stroke = "#CBD5E1";
              let sw = 1.4;

              if (type === "term") {
                fill = P.goldPale;
                stroke = P.goldLight;
                sw = 2.2;
              } else if (type === "wall") {
                fill = "#1E293B";
                stroke = "#0F172A";
                sw = 1.6;
              } else {
                const v = sim.dispV[r][c];
                const depth = S.clamp(-v / spanV, 0, 1);
                if (type === "cost") {
                  const a = (0.14 + depth * 0.24).toFixed(2);
                  fill = `rgba(185,28,28,${a})`;
                  stroke = P.redLight;
                  sw = 1.8;
                } else {
                  // Higher (less negative) value -> fresher teal/blue tint; deeper negative -> deeper academic blue
                  const a = (0.04 + (1 - depth) * 0.16).toFixed(2);
                  fill = sim.impCount > 0
                    ? `rgba(15,118,110,${a})`
                    : `rgba(30,64,175,${(0.05 + depth * 0.20).toFixed(2)})`;
                }
              }

              if (isFocus) {
                stroke = P.gold;
                sw = 3.0;
              } else if (isFlipped && hKey !== "eval") {
                stroke = P.teal;
                sw = 2.2;
              }

              tileG.appendChild(S.el("rect", {
                x: cx, y: cy, width: tw, height: th, rx: 10,
                fill, stroke, "stroke-width": sw
              }));

              // Subtle focus halo
              if (isFocus) {
                tileG.appendChild(S.el("rect", {
                  x: cx - 3, y: cy - 3, width: tw + 6, height: th + 6, rx: 12,
                  fill: "none", stroke: P.goldLight, "stroke-width": 1.6, "stroke-opacity": 0.55
                }));
              }

              if (type === "wall") {
                for (let k = -2; k <= 4; k++) {
                  const x1 = cx + Math.max(0, k * 24);
                  const y1 = cy + Math.max(0, -k * 24);
                  const x2 = cx + Math.min(tw, k * 24 + th);
                  const y2 = cy + Math.min(th, th - k * 24);
                  if (x1 < cx + tw && y1 < cy + th && x2 > cx && y2 > cy) {
                    tileG.appendChild(S.el("line", {
                      x1, y1, x2, y2, stroke: "#334155", "stroke-width": 1.4, opacity: 0.6
                    }));
                  }
                }
                tileG.appendChild(S.el("text", {
                  x: mx, y: my + 6, fill: "#CBD5E1",
                  "font-size": 17, "font-weight": 800, "text-anchor": "middle"
                }, "墙"));
              } else if (type === "term") {
                S.richText(tileG, {
                  x: cx + 8, y: cy + 7, w: tw - 16, h: 22,
                  text: "$\\mathrm{T}$ 终态", fontSize: 12.5, weight: 800, color: P.gold
                });
                S.tex(tileG, {
                  x: cx + 6, y: my - 12, w: tw - 12, h: 32,
                  tex: "V = 0", fontSize: 18, color: P.gold
                });
                tileG.appendChild(S.el("text", {
                  x: mx, y: cy + th - 12, fill: P.muted,
                  "font-size": 11.5, "font-weight": 600, "text-anchor": "middle"
                }, `(${r},${c})`));
              } else {
                // Cell coordinate tag top-left
                tileG.appendChild(S.el("text", {
                  x: cx + 8, y: cy + 17, fill: isFocus ? P.gold : P.subtle,
                  "font-size": 11.5, "font-weight": 700
                }, isFocus ? `s (${r},${c})` : `(${r},${c})`));

                // Cost badge top-right
                if (type === "cost") {
                  tileG.appendChild(S.el("rect", {
                    x: cx + tw - 40, y: cy + 5, width: 34, height: 17, rx: 4,
                    fill: P.redPale, stroke: P.red, "stroke-opacity": 0.45, "stroke-width": 1
                  }));
                  tileG.appendChild(S.el("text", {
                    x: cx + tw - 23, y: cy + 17, fill: P.red,
                    "font-size": 11, "font-weight": 800, "text-anchor": "middle"
                  }, "-3"));
                }

                // Current V(s) value display
                const valNum = sim.dispV[r][c];
                tileG.appendChild(S.el("text", {
                  x: mx, y: cy + 47, fill: P.navy,
                  "font-size": 17.5, "font-weight": 800, "text-anchor": "middle",
                  "font-family": "ui-monospace, Menlo, Consolas, monospace"
                }, valNum.toFixed(2)));

                // Mini policy compass rose at lower half of tile
                const roseY = cy + 84;
                const wArr = sim.dispPi[r][c];
                const rawW = sim.pi[r][c];
                const isGreedyHot = hKey === "greedy" || isFlipped;
                const winDirs = [];
                for (let a = 0; a < 4; a++) {
                  if (rawW[a] > 0.26) winDirs.push(a);
                }
                tileG.appendChild(S.el("circle", {
                  cx: mx, cy: roseY, r: 2.6,
                  fill: sim.impCount > 0 ? P.teal : P.brand, opacity: 0.78
                }));
                if (sim.impCount > 0 && winDirs.length === 1) {
                  // Fade out non-optimal uniform arms while smoothly rotating single greedy arrow
                  const remOp = Math.max(0, 1 - sim.impBlend);
                  if (remOp > 0.04) {
                    for (let a = 0; a < 4; a++) {
                      const d = DIRS[a];
                      drawDirArrow(tileG, S, {
                        cx: mx + d.dc * 7, cy: roseY + d.dr * 7,
                        angle: d.angle, len: 12 * remOp,
                        color: P.brandLight, width: 1.5, opacity: remOp * 0.55
                      });
                    }
                  }
                  const rotAng = ctx.isThumbnail ? DIRS[winDirs[0]].angle : sim.primaryAngle[r][c];
                  const lenRot = 16 + sim.impBlend * 8;
                  drawDirArrow(tileG, S, {
                    cx: mx + Math.cos(rotAng) * 5, cy: roseY + Math.sin(rotAng) * 5,
                    angle: rotAng, len: lenRot,
                    color: isGreedyHot ? P.teal : P.teal,
                    width: isGreedyHot ? 3.2 : 2.8,
                    opacity: S.clamp(0.35 + sim.impBlend * 0.65, 0.35, 1)
                  });
                } else {
                  // Uniform 4-way cross or symmetric tied greedy arrows
                  for (let a = 0; a < 4; a++) {
                    const wt = wArr[a];
                    if (wt < 0.03) continue;
                    const len = 9 + wt * 14;
                    const d = DIRS[a];
                    const ox = mx + d.dc * (len * 0.55);
                    const oy = roseY + d.dr * (len * 0.55);
                    const arrowCol = sim.impCount > 0 ? P.teal : P.brandLight;
                    drawDirArrow(tileG, S, {
                      cx: ox, cy: oy, angle: d.angle, len,
                      color: arrowCol,
                      width: wt > 0.35 ? (isGreedyHot ? 3.1 : 2.6) : 1.7,
                      opacity: S.clamp(0.30 + wt * 1.15, 0.30, 1)
                    });
                  }
                }
              }

              // Direct click interaction on all non-terminal cells
              if (type !== "term") {
                S.clickable(tileG, () => {
                  if (params.clickMode === "edit") {
                    const order = ["normal", "cost", "wall"];
                    const curIdx = order.indexOf(sim.terrain[r][c]);
                    sim.terrain[r][c] = order[(curIdx + 1) % order.length];
                    if (sim.terrain[r][c] === "wall") {
                      sim.V[r][c] = 0;
                      sim.dispV[r][c] = 0;
                    }
                    ensureFocusValid(sim);
                  } else if (type !== "wall") {
                    sim.focusCell = [r, c];
                  }
                  ctx.rerender();
                });
              }

              g.appendChild(tileG);
            }
          }

          // Compact legend strip under grid
          S.richText(g, {
            x: 70, y: 740, w: 530, h: 24,
            text: "终态 $(0,0), (3,3)$ 恒有 $V=0$；普通步长 $r=-1$，高代价格 $r=-3$，撞墙原地反弹",
            fontSize: 12.6, weight: 600, color: P.muted
          });

          /* ---------- VERTICAL DIVIDER ---------- */
          g.appendChild(S.el("line", {
            x1: 658, y1: 158, x2: 658, y2: 758, stroke: P.rule, "stroke-width": 1.2
          }));

          /* ---------- RIGHT STAGE (x: 686..1552): Focused Single-Cell q_pi(s,a) Panel ---------- */
          const rx = 686, rw = 866;
          const qs = b1CellQValues(sim.terrain, sim.V, fr, fc, gamma);
          const { winners, bestQ } = b1GreedyWeights(qs);
          let curVpi = 0;
          for (let a = 0; a < 4; a++) curVpi += sim.pi[fr][fc][a] * qs[a].q;
          // Compare q(s, a) against current policy's 1-step expectation (T_pi V)(s) -> converges to v_pi(s)
          const baselineV = curVpi;
          const advantage = bestQ - baselineV;
          const isConvV = sim.evalSweep >= 14 && sim.lastDelta < 0.12;
          const baseTex = isConvV ? `v_\\pi(s) = ${baselineV.toFixed(2)}` : `(\\mathcal{T}_\\pi V)(s) = ${baselineV.toFixed(2)}`;

          S.richText(g, {
            x: rx, y: 152, w: 500, h: 30,
            text: `考察格 $s = (${fr}, ${fc})$ 的四方向状态-动作价值 $q_\\pi(s, a)$`,
            fontSize: 18, weight: 800, color: P.navy
          });
          mathPill(g, S, {
            x: rx + rw, y: 166, anchor: "end", w: 238, h: 26,
            text: sim.evalSweep === 0
              ? "零初值 $V_0=0$：等待首轮评估"
              : advantage > 1e-3
                ? `提升空间 $\\Delta = +${advantage.toFixed(2)} > 0$`
                : (sim.impCount > 0 ? "当前策略已对准贪心最优" : "四方向估值尚无分化"),
            color: sim.evalSweep === 0 ? P.brand : (advantage > 1e-3 ? P.teal : P.green),
            bg: sim.evalSweep === 0 ? P.pale : (advantage > 1e-3 ? P.tealPale : P.greenPale),
            fontSize: 12.4
          });

          // Terrain quick-edit chips for inspected cell s
          S.richText(g, {
            x: rx, y: 188, w: 180, h: 24,
            text: "当前格地形（可点选）：", fontSize: 12.8, weight: 600, color: P.muted
          });
          const chipSpecs = [
            { kind: "normal", label: "普通 ($r=-1$)", col: P.brand, bg: P.pale },
            { kind: "cost", label: "高代价 ($r=-3$)", col: P.red, bg: P.redPale },
            { kind: "wall", label: "设为墙", col: P.slate, bg: "#F1F5F9" }
          ];
          chipSpecs.forEach((ch, idx) => {
            const active = sim.terrain[fr][fc] === ch.kind;
            const cx0 = rx + 162 + idx * 124;
            const cg = S.el("g");
            cg.appendChild(S.el("rect", {
              x: cx0, y: 185, width: 114, height: 26, rx: 13,
              fill: active ? ch.col : ch.bg,
              stroke: ch.col, "stroke-opacity": active ? 1 : 0.45, "stroke-width": 1.2
            }));
            S.richText(cg, {
              x: cx0 + 4, y: 187, w: 106, h: 22,
              text: ch.label, fontSize: 11.8, weight: 700,
              color: active ? P.white : ch.col, align: "center", lineHeight: 1.2
            });
            S.clickable(cg, () => {
              sim.terrain[fr][fc] = ch.kind;
              if (ch.kind === "wall") {
                sim.V[fr][fc] = 0;
                sim.dispV[fr][fc] = 0;
              }
              ensureFocusValid(sim);
              ctx.rerender();
            });
            g.appendChild(cg);
          });

          // Main 4-Direction Horizontal Comparison Chart Card (y: 224..534)
          const bx = rx, by = 224, bw = rw, bh = 310;
          g.appendChild(S.el("rect", {
            x: bx, y: by, width: bw, height: bh, rx: 12,
            fill: P.white,
            stroke: hKey === "qval" ? P.teal : "#CBD5E1",
            "stroke-width": hKey === "qval" ? 2.2 : 1.3
          }));

          // Dynamic scale [lo, hi] where rightward = higher (less negative = better)
          const allVals = qs.map(x => x.q).concat([baselineV, 0]);
          const minQ = Math.min(...allVals);
          const loVal = Math.min(-3.0, Math.floor(minQ * 1.18 - 0.5));
          const hiVal = 0.0;
          const barLeft = bx + 136;
          const barW = bw - 310;
          const valToX = v => barLeft + S.clamp((v - loVal) / (hiVal - loVal || 1), 0, 1) * barW;

          // Subtle vertical gridlines & axis ticks
          const tickCount = 4;
          for (let i = 0; i <= tickCount; i++) {
            const tv = S.lerp(loVal, hiVal, i / tickCount);
            const tx = valToX(tv);
            g.appendChild(S.el("line", {
              x1: tx, y1: by + 40, x2: tx, y2: by + bh - 34,
              stroke: "#E2E8F0", "stroke-width": 1
            }));
            g.appendChild(S.el("text", {
              x: tx, y: by + bh - 14, fill: P.subtle,
              "font-size": 12, "text-anchor": "middle", "font-family": "ui-monospace, Menlo, monospace"
            }, tv.toFixed(1)));
          }
          S.richText(g, {
            x: barLeft, y: by + 12, w: barW, h: 24,
            text: "柱条越向右代表状态-动作价值 $q_\\pi(s,a)$ 越高（代价越小）",
            fontSize: 12.6, weight: 700, color: P.muted, align: "center"
          });

          // Draw 4 direction rows
          const rowTop = by + 50;
          const rowStep = 55;
          qs.forEach((item, idx) => {
            const ry = rowTop + idx * rowStep;
            const isWin = winners.includes(item.a);
            const barEnd = valToX(item.q);
            const baseX = valToX(baselineV);
            const wCur = sim.pi[fr][fc][item.a];

            // Direction label with KaTeX arrow
            S.richText(g, {
              x: bx + 16, y: ry + 4, w: 112, h: 32,
              text: `$${item.dir.tex}$ ${item.dir.name}`,
              fontSize: 15, weight: isWin ? 800 : 600,
              color: isWin ? P.teal : P.slate, align: "right"
            });

            // Background track
            g.appendChild(S.el("rect", {
              x: barLeft, y: ry + 4, width: barW, height: 28, rx: 6, fill: "#F1F5F9"
            }));

            // Filled bar from left edge up to q(s, a)
            const fillW = Math.max(4, barEnd - barLeft);
            g.appendChild(S.el("rect", {
              x: barLeft, y: ry + 4, width: fillW, height: 28, rx: 6,
              fill: isWin ? P.teal : "#93C5FD",
              opacity: isWin ? 0.92 : 0.72
            }));

            // Highlight strictly positive advantage overhang beyond V(s)
            if (isWin && barEnd > baseX + 2) {
              g.appendChild(S.el("rect", {
                x: baseX, y: ry + 2, width: barEnd - baseX, height: 32, rx: 5,
                fill: P.tealLight, "fill-opacity": 0.42,
                stroke: P.teal, "stroke-width": 1.8
              }));
            }

            // Exact numeric value & policy weight on right
            g.appendChild(S.el("text", {
              x: barLeft + barW + 12, y: ry + 23,
              fill: isWin ? P.teal : P.navy,
              "font-size": 14.5, "font-weight": 800,
              "font-family": "ui-monospace, Menlo, monospace"
            }, item.q.toFixed(2)));

            const tagStr = isWin
              ? (sim.impCount > 0 ? "$\\arg\\max$" : "最优候选")
              : `$\\pi=${wCur.toFixed(2)}$`;
            S.richText(g, {
              x: barLeft + barW + 76, y: ry + 7, w: 88, h: 24,
              text: tagStr, fontSize: 12.2, weight: 700,
              color: isWin ? P.teal : P.subtle, align: "left"
            });
          });

          // Vertical dashed reference line for current V(s)
          const refX = valToX(baselineV);
          g.appendChild(S.el("line", {
            x1: refX, y1: by + 36, x2: refX, y2: by + bh - 34,
            stroke: P.gold, "stroke-width": 2.4, "stroke-dasharray": "6 4"
          }));
          S.mathLabel(g, {
            x: S.clamp(refX, barLeft + 92, barLeft + barW - 92),
            y: by + bh - 44, w: 204, h: 24,
            tex: baseTex,
            size: 12.4, color: P.gold, bg: P.goldPale, border: P.gold
          });

          // Lower-Right Explanation Box (y: 552..754): Why greedy arrow flips!
          const bestItem = qs[winners[0]];
          const winTex = winners.map(a => DIRS[a].tex).join(",\\,");

          g.appendChild(S.el("rect", {
            x: rx, y: 552, width: rw, height: 102, rx: 11,
            fill: P.mathWhisper, stroke: P.brand, "stroke-opacity": 0.30, "stroke-width": 1.3
          }));
          S.richText(g, {
            x: rx + 18, y: 562, w: rw - 36, h: 24,
            text: `最优方向 $${winTex}$ 的一步 Bellman 展开（${bestItem.bounced ? "撞墙原地" : `进入 $(${bestItem.nr},${bestItem.nc})$`}）：`,
            fontSize: 13.8, weight: 800, color: P.brand
          });
          S.tex(g, {
            x: rx + 18, y: 590, w: rw - 36, h: 32,
            tex: `q_\\pi(s, ${bestItem.dir.tex}) = r + \\gamma V(s') = (${bestItem.rew.toFixed(1)}) + ${gamma.toFixed(2)} \\times (${bestItem.vNext.toFixed(2)}) = ${bestItem.q.toFixed(2)}`,
            fontSize: 16, color: P.navy, align: "left"
          });
          S.richText(g, {
            x: rx + 18, y: 625, w: rw - 36, h: 24,
            text: sim.evalSweep === 0
              ? "零初值下四方向一步代价均为 $-1.00$；进入下一轮评估后，临近终态的方向将率先拉开差距。"
              : advantage > 1e-3
                ? `因 $q_\\pi(s, ${bestItem.dir.tex}) = ${bestItem.q.toFixed(2)} > ${isConvV ? "v_\\pi(s)" : "(\\mathcal{T}_\\pi V)(s)"} = ${baselineV.toFixed(2)}$，把策略箭头转向 $${bestItem.dir.tex}$ 严格提升期望回报。`
                : `当前策略权重已对准最大状态-动作价值 $q_\\pi(s, ${bestItem.dir.tex}) = ${bestItem.q.toFixed(2)}$，本轮评估残差 $\\delta = ${sim.lastDelta.toFixed(3)}$。`,
            fontSize: 13.4, weight: 600, color: P.teal
          });

          // Two concise telemetry pills at bottom right (y: 670..752)
          const cards = [
            {
              x: rx, w: 422, accent: P.brand, bg: P.pale,
              head: "迭代策略评估 $V_{k+1} = \\mathcal{T}_\\pi V_k$",
              body: `当前已完成 $${sim.evalSweep}$ 轮同步期望更新，最近更新幅度 $\\|V_k - V_{k-1}\\|_\\infty = ${sim.lastDelta.toFixed(3)}$。`
            },
            {
              x: rx + 444, w: 422, accent: P.teal, bg: P.tealPale,
              head: "贪心策略提升 $\\pi'(s) = \\arg\\max_a q_\\pi(s,a)$",
              body: sim.impCount > 0
                ? `已执行 $${sim.impCount}$ 次全图贪心提升，共翻转 $${sim.flippedCells.size}$ 格箭头朝向更优后继。`
                : "尚处于均匀随机策略 $\\pi_0$；点击“贪心提升”即可令所有格点箭头同步旋转。"
            }
          ];
          cards.forEach(cd => {
            g.appendChild(S.el("rect", {
              x: cd.x, y: 670, width: cd.w, height: 84, rx: 10,
              fill: cd.bg, stroke: cd.accent, "stroke-opacity": 0.35, "stroke-width": 1.2
            }));
            S.richText(g, {
              x: cd.x + 14, y: 679, w: cd.w - 28, h: 24,
              text: cd.head, fontSize: 13.8, weight: 800, color: cd.accent
            });
            S.richText(g, {
              x: cd.x + 14, y: 707, w: cd.w - 28, h: 42,
              text: cd.body, fontSize: 12.8, weight: 500, color: P.slate, lineHeight: 1.4
            });
          });

          /* ---------- BOTTOM LINKED EQUATION STRIP (KaTeX) ---------- */
          S.linkedEq(g, {
            x: 52, y: 774, w: 1496, h: 60, fontSize: 16, ctx,
            tokens: [
              { text: "评估：", w: 66 },
              { tex: "V_{k+1}(s) = (\\mathcal{T}_\\pi V_k)(s) = \\sum_a \\pi(a\\mid s)\\,q_\\pi(s,a)", key: "eval", color: P.brand, bg: P.pale, w: 468 },
              { tex: "\\longrightarrow", w: 44 },
              { text: "比较：", w: 66 },
              { tex: "q_\\pi(s,a) = r + \\gamma V(s')", key: "qval", color: P.gold, bg: P.goldPale, w: 236 },
              { tex: "\\longrightarrow", w: 44 },
              { text: "提升：", w: 66 },
              { tex: "\\pi'(s) = \\arg\\max_a q_\\pi(s,a)", key: "greedy", color: P.teal, bg: P.tealPale, w: 288 }
            ]
          });
        }
      },

      /* ====================================================================
         Beat 2 (算法): 策略迭代（PI）与价值迭代（VI）收敛对比
         ==================================================================== */
      {
        tag: "算法",
        title: "策略迭代（PI）与价值迭代（VI）收敛对比",
        shortTitle: "PI 与 VI 计算开销对比",
        core: "同一折扣率 $\\gamma$ 下，策略迭代仅需 $4$–$5$ 轮外层政策跳变即达最优，但每轮包含 $m$ 步内层评估；按总 Bellman 更新次数度量才能看清真实计算代价",
        caption: "分步对比 4×4 随机网格上的策略迭代与价值迭代，同步观察外层跳变、总更新次数收敛曲线以及折扣率与截断步数的影响。",
        steps: [
          {
            short: "第 1 轮对比：VI 单步截断 vs PI 充分评估",
            focus: "round1",
            duration: 7.5,
            caption: "同样从零初值 $V_0=0$ 出发：第 $1$ 轮 VI 执行 $1$ 次最优更新（$52$ 次状态-动作更新）便立即进入第 $2$ 轮；PI 先确定首轮贪心策略，再连续做 $m-1$ 轮低开销单动作评估（每轮仅 $13$ 次更新）把当前策略估深。",
            onEnter(sim) {
              sim.budget = 0;
              sim.targetBudget = 160;
              sim.jumpHold = 0;
              sim.lastPiOuter = 0;
              sim.piAngles = Array.from({ length: 4 }, () => new Array(4).fill(DIRS[1].angle));
              sim.viAngles = Array.from({ length: 4 }, () => new Array(4).fill(DIRS[1].angle));
            }
          },
          {
            short: "策略迭代的阶梯式政策跳变",
            focus: "staircase",
            duration: 7.5,
            caption: "随着累计更新推进，PI 呈现清晰的阶梯式跃迁：每完成一轮内层评估便触发一次全图贪心跳变，仅经 $4$–$5$ 轮外层策略切换，左侧网格箭头便完整收敛至最优策略 $\\pi^\\star$。",
            onEnter(sim) {
              sim.budget = 140;
              sim.targetBudget = 580;
              sim.jumpHold = 0;
              sim.lastPiOuter = 1;
            }
          },
          {
            short: "按总更新次数比较计算开销",
            focus: "compute",
            duration: 7.5,
            caption: "聚焦右侧收敛曲线：若只数外层轮次，PI 看似远快于 VI；但横轴统一换算为总 Bellman 状态-动作更新次数后，可见适度截断（如 $m=3$–$6$）最省算力，而过深评估（虚线 $m=12$）反而浪费早期算力。",
            onEnter(sim) {
              sim.budget = 560;
              sim.targetBudget = 860;
              sim.jumpHold = 0;
            }
          },
          {
            short: "自由调节折扣率 $\\gamma$ 与截断步数 $m$",
            focus: "free",
            duration: 7.0,
            caption: "自由探索模式：拖动截断步数 $m$ 与折扣率 $\\gamma$（也可直接点击右侧曲线任意位置定位更新进度）。当 $m=1$ 时 PI 曲线与 VI 完全重合；增大 $m$ 可直观权衡外层跳变次数与总更新开销。",
            onEnter(sim) {
              if (sim.budget < 600) sim.budget = 720;
              sim.targetBudget = sim.budget;
              sim.jumpHold = 0;
            }
          }
        ],
        controls: [
          {
            id: "gamma",
            type: "slider",
            label: "折扣率 $\\gamma$",
            min: 0.75, max: 0.95, step: 0.05, default: 0.90,
            format: v => v.toFixed(2)
          },
          {
            id: "evalM",
            type: "slider",
            label: "PI 截断步数 $m$",
            min: 1, max: 12, step: 1, default: 6,
            format: v => v + " 步"
          },
          {
            id: "advance",
            type: "button",
            label: "推进 $52$ 次更新",
            onClick: (p, sim, h) => {
              if (sim) {
                sim.budget = Math.min(B2_MAX_BUDGET, sim.budget + 52);
                sim.targetBudget = sim.budget;
              }
              h.rerender();
            }
          },
          {
            id: "finishAll",
            type: "button",
            label: "直达收敛",
            tone: "teal",
            onClick: (p, sim, h) => {
              if (sim) {
                sim.budget = 860;
                sim.targetBudget = 860;
              }
              h.rerender();
            }
          },
          {
            id: "resetB2",
            type: "button",
            label: "归零重演",
            tone: "gold",
            onClick: (p, sim, h) => {
              if (sim) {
                sim.budget = 0;
                sim.targetBudget = 0;
                sim.lastPiOuter = 0;
              }
              h.rerender();
            }
          }
        ],
        sim: {
          init() {
            return makeBeat2State(true);
          },
          onParamChange(sim) {
            if (!sim) return;
            sim.jumpHold = 0;
          },
          step(sim, dt, params, stepInfo) {
            if (!sim) return;
            const focus = (stepInfo && stepInfo.stepFocus) || "free";
            const traces = computeB2Traces(params.gamma, params.evalM);

            if (sim.jumpHold > 0) {
              sim.jumpHold = Math.max(0, sim.jumpHold - dt);
            } else if (focus === "round1") {
              sim.budget = Math.min(180, sim.budget + dt * 24);
            } else if (focus === "staircase") {
              sim.budget = Math.min(600, sim.budget + dt * 64);
            } else if (focus === "compute") {
              sim.budget = Math.min(860, sim.budget + dt * 76);
            }

            const piCur = snapAtBudget(traces.piTrace.snaps, sim.budget).snap;
            const viCur = snapAtBudget(traces.viTrace.snaps, sim.budget).snap;

            if (piCur.outer > sim.lastPiOuter && focus !== "free") {
              sim.lastPiOuter = piCur.outer;
              sim.jumpHold = 0.42; // brief calm pause to let learner see policy jump
            } else {
              sim.lastPiOuter = piCur.outer;
            }

            // Smooth arrow rotation on both grids
            const aRate = 1 - Math.exp(-6.5 * dt);
            for (let r = 0; r < 4; r++) {
              for (let c = 0; c < 4; c++) {
                if (isB2Wall(r, c) || isB2Goal(r, c)) continue;
                sim.piAngles[r][c] = lerpAngle(sim.piAngles[r][c], DIRS[piCur.pi[r][c]].angle, aRate);
                sim.viAngles[r][c] = lerpAngle(sim.viAngles[r][c], DIRS[viCur.pi[r][c]].angle, aRate);
              }
            }
          }
        },
        render(g, progress, params, S, ctx) {
          const P = S.P;
          const sim = ctx.sim;
          const gamma = params.gamma;
          const evalM = params.evalM;
          const stepFocus = ctx.stepFocus || "free";
          const hKey = ctx.hoverKey;

          const traces = computeB2Traces(gamma, evalM);
          const piState = snapAtBudget(traces.piTrace.snaps, sim.budget).snap;
          const viState = snapAtBudget(traces.viTrace.snaps, sim.budget).snap;

          const isRound1 = stepFocus === "round1";
          const isStair = stepFocus === "staircase";
          const isCompute = stepFocus === "compute";

          // Helper to draw a compact, crisp 4x4 grid (PI or VI)
          const drawMiniGrid = ({ x, y, cs, title, pillTxt, accent, state, angles, isPI }) => {
            S.richText(g, {
              x, y: y - 54, w: cs * 4, h: 26,
              text: title, fontSize: 16.5, weight: 800, color: accent
            });
            mathPill(g, S, {
              x, y: y - 16, w: cs * 4, h: 24,
              text: pillTxt, color: accent, bg: isPI ? P.pale : P.tealPale, fontSize: 12.2
            });

            g.appendChild(S.el("rect", {
              x: x - 6, y: y - 6, width: cs * 4 + 12, height: cs * 4 + 12, rx: 12,
              fill: "#F8FAFC",
              stroke: (isPI && hKey === "pi") || (!isPI && hKey === "vi") ? accent : "#E2E8F0",
              "stroke-width": (isPI && hKey === "pi") || (!isPI && hKey === "vi") ? 2.4 : 1.2
            }));

            const pad = 5;
            for (let r = 0; r < 4; r++) {
              for (let c = 0; c < 4; c++) {
                const cx = x + c * cs + pad / 2;
                const cy = y + r * cs + pad / 2;
                const tw = cs - pad, th = cs - pad;
                const mx = cx + tw / 2, my = cy + th / 2;
                const wall = isB2Wall(r, c);
                const goal = isB2Goal(r, c);
                const haz = `${r},${c}` === B2_HAZARD;
                const jumped = state.changed && state.changed.has(`${r},${c}`) && state.phase === "jump";

                let fill = P.white;
                let stroke = "#CBD5E1";
                let sw = 1.2;

                if (wall) {
                  fill = "#1E293B";
                  stroke = "#0F172A";
                } else if (goal) {
                  fill = P.goldPale;
                  stroke = P.goldLight;
                  sw = 2.0;
                } else {
                  const v = state.V[r][c];
                  const norm = S.clamp(v / 10.0, 0, 1);
                  if (haz) {
                    fill = P.redPale;
                    stroke = P.redLight;
                    sw = 1.5;
                  } else {
                    const a = (0.04 + norm * 0.28).toFixed(2);
                    fill = isPI ? `rgba(30,64,175,${a})` : `rgba(15,118,110,${a})`;
                  }
                }
                if (jumped) {
                  stroke = P.gold;
                  sw = 2.4;
                }

                g.appendChild(S.el("rect", {
                  x: cx, y: cy, width: tw, height: th, rx: 8,
                  fill, stroke, "stroke-width": sw
                }));

                if (wall) {
                  g.appendChild(S.el("text", {
                    x: mx, y: my + 5, fill: "#CBD5E1",
                    "font-size": 14, "font-weight": 800, "text-anchor": "middle"
                  }, "墙"));
                } else if (goal) {
                  S.tex(g, {
                    x: cx + 4, y: cy + 8, w: tw - 8, h: 24,
                    tex: "\\mathrm{G}", fontSize: 15, color: P.gold
                  });
                  g.appendChild(S.el("text", {
                    x: mx, y: cy + th - 14, fill: P.gold,
                    "font-size": 13, "font-weight": 800, "text-anchor": "middle",
                    "font-family": "ui-monospace, Menlo, monospace"
                  }, "+10"));
                } else {
                  if (haz) {
                    g.appendChild(S.el("text", {
                      x: cx + tw - 6, y: cy + 14, fill: P.red,
                      "font-size": 10.5, "font-weight": 800, "text-anchor": "end"
                    }, "-2"));
                  }
                  g.appendChild(S.el("text", {
                    x: mx, y: cy + 31, fill: P.navy,
                    "font-size": 13.8, "font-weight": 800, "text-anchor": "middle",
                    "font-family": "ui-monospace, Menlo, monospace"
                  }, state.V[r][c].toFixed(1)));

                  const ang = ctx.isThumbnail ? DIRS[state.pi[r][c]].angle : angles[r][c];
                  drawDirArrow(g, S, {
                    cx: mx, cy: cy + 56, angle: ang, len: 16,
                    color: jumped ? P.gold : accent, width: jumped ? 2.8 : 2.3
                  });
                }
              }
            }

            // Readout cards beneath each grid (y: 590..744)
            const cardY = y + cs * 4 + 20;
            g.appendChild(S.el("rect", {
              x, y: cardY, width: cs * 4, height: 138, rx: 10,
              fill: isPI ? P.pale : P.tealPale,
              stroke: accent, "stroke-opacity": 0.35, "stroke-width": 1.2
            }));
            const phaseLabel = isPI
              ? (state.phase === "jump"
                ? `触发贪心策略跳变（翻转 $${state.changed.size}$ 格）`
                : state.phase === "eval"
                  ? `内层评估第 $${state.inner} / ${state.innerMax}$ 步（单动作）`
                  : "准备从初始全向下策略出发")
              : (state.outer > 0
                ? `刚完成第 $${state.outer}$ 轮全图最优更新`
                : "准备从零初值执行单步最优更新");
            S.richText(g, {
              x: x + 14, y: cardY + 12, w: cs * 4 - 28, h: 24,
              text: phaseLabel, fontSize: 12.8, weight: 800, color: accent
            });
            S.tex(g, {
              x: x + 14, y: cardY + 42, w: cs * 4 - 28, h: 32,
              tex: `\\|V - v^\\star\\|_\\infty = ${state.err.toFixed(3)}`,
              fontSize: 16.5, color: state.err < 0.05 ? P.green : P.navy, align: "left"
            });
            S.richText(g, {
              x: x + 14, y: cardY + 79, w: cs * 4 - 28, h: 24,
              text: isPI
                ? `外层策略轮次：$${state.outer}$ 轮`
                : `同步最优扫描：$${state.outer}$ 轮`,
              fontSize: 12.8, weight: 600, color: P.slate
            });
            S.richText(g, {
              x: x + 14, y: cardY + 104, w: cs * 4 - 28, h: 24,
              text: `累计状态-动作更新：$${state.backups}$ 次`,
              fontSize: 12.8, weight: 600, color: P.slate
            });
          };

          /* ---------- LEFT HALF (x: 52..798): Side-by-Side 4x4 PI vs VI ---------- */
          S.richText(g, {
            x: 56, y: 152, w: 740, h: 25,
            text: `随机网格（$80\\%$ 沿目标方向，$20\\%$ 侧滑；$\\gamma = ${gamma.toFixed(2)}$）：左 PI 深度评估再跳变，右 VI 单步推进`,
            fontSize: 13.4, weight: 700, color: P.slate
          });

          drawMiniGrid({
            x: 58, y: 242, cs: 84,
            title: `策略迭代 PI（$m = ${evalM}$）`,
            pillTxt: `外层第 $${piState.outer}$ 轮 · 更新 $${piState.backups}$ 次`,
            accent: P.brand, state: piState, angles: sim.piAngles, isPI: true
          });

          drawMiniGrid({
            x: 432, y: 242, cs: 84,
            title: "价值迭代 VI（$m = 1$）",
            pillTxt: `扫描第 $${viState.outer}$ 轮 · 更新 $${viState.backups}$ 次`,
            accent: P.teal, state: viState, angles: sim.viAngles, isPI: false
          });

          /* ---------- VERTICAL DIVIDER ---------- */
          g.appendChild(S.el("line", {
            x1: 800, y1: 158, x2: 800, y2: 758, stroke: P.rule, "stroke-width": 1.2
          }));

          /* ---------- RIGHT HALF (x: 826..1554): Live Convergence Plot vs Total Backups ---------- */
          const rx = 826, rw = 728;
          S.richText(g, {
            x: rx, y: 152, w: 480, h: 28,
            text: "无穷范数误差 $\\|V - v^\\star\\|_\\infty$ 与总更新计算量对照",
            fontSize: 17.5, weight: 800, color: P.navy
          });
          mathPill(g, S, {
            x: rx + rw, y: 165, anchor: "end", w: 224, h: 26,
            text: `当前预算进度：$${Math.round(sim.budget)}$ 次更新`,
            color: P.gold, bg: P.goldPale, fontSize: 12.2
          });

          // Custom clean vector plot
          const plotX = rx, plotY = 192, plotW = rw, plotH = 382;
          const padL = 68, padR = 26, padT = 42, padB = 54;
          const px = plotX + padL, py = plotY + padT;
          const pw = plotW - padL - padR, ph = plotH - padT - padB;
          const maxErr = Math.max(10.5, traces.viTrace.snaps[0].err * 1.08);
          const sx = b => px + S.clamp(b / B2_MAX_BUDGET, 0, 1) * pw;
          const sy = e => py + ph - S.clamp(e / maxErr, 0, 1) * ph;

          const plotG = S.el("g");
          plotG.appendChild(S.el("rect", {
            x: plotX, y: plotY, width: plotW, height: plotH, rx: 12,
            fill: P.white,
            stroke: isCompute || hKey === "cost" ? P.gold : "#CBD5E1",
            "stroke-width": isCompute || hKey === "cost" ? 2.1 : 1.3
          }));

          // Y-axis header label (horizontal, crisp KaTeX)
          S.mathLabel(plotG, {
            x: px - 6, y: plotY + 21, w: 132, h: 26,
            tex: "\\|V - v^\\star\\|_\\infty", size: 14, color: P.slate, anchor: "start"
          });

          // Grid lines & Y ticks
          const yStep = 2;
          for (let v = 0; v <= Math.floor(maxErr); v += yStep) {
            const yy = sy(v);
            plotG.appendChild(S.el("line", {
              x1: px, y1: yy, x2: px + pw, y2: yy, stroke: "#E2E8F0", "stroke-width": 1
            }));
            plotG.appendChild(S.el("text", {
              x: px - 10, y: yy + 4.5, fill: P.subtle,
              "font-size": 12, "text-anchor": "end", "font-family": "ui-monospace, Menlo, monospace"
            }, String(v)));
          }
          // X ticks (total Bellman action-backups)
          for (let b = 0; b <= 900; b += 150) {
            const xx = sx(b);
            plotG.appendChild(S.el("line", {
              x1: xx, y1: py, x2: xx, y2: py + ph, stroke: "#F1F5F9", "stroke-width": 1
            }));
            plotG.appendChild(S.el("text", {
              x: xx, y: py + ph + 18, fill: P.subtle,
              "font-size": 12, "text-anchor": "middle", "font-family": "ui-monospace, Menlo, monospace"
            }, String(b)));
          }

          // Axes lines
          plotG.appendChild(S.el("line", { x1: px, y1: py, x2: px, y2: py + ph, stroke: P.slate, "stroke-width": 1.6 }));
          plotG.appendChild(S.el("line", { x1: px, y1: py + ph, x2: px + pw, y2: py + ph, stroke: P.slate, "stroke-width": 1.6 }));
          S.richText(plotG, {
            x: px, y: plotY + plotH - 28, w: pw, h: 24,
            text: "累计 Bellman 状态-动作更新次数（点击曲线区域可定位进度）",
            fontSize: 12.8, weight: 600, color: P.muted, align: "center"
          });

          // Helper to build curve up to current budget (plus faint full preview)
          const drawTraceCurve = (snaps, color, width, dashed, showJumpDots, previewOpacity) => {
            const fullD = snaps.map((pt, i) => `${i === 0 ? "M" : "L"} ${sx(pt.backups).toFixed(1)} ${sy(pt.err).toFixed(1)}`).join(" ");
            if (previewOpacity > 0) {
              plotG.appendChild(S.el("path", {
                d: fullD, fill: "none", stroke: color, "stroke-width": width * 0.72,
                "stroke-dasharray": dashed ? "6 4" : undefined, opacity: previewOpacity
              }));
            }
            const vis = snaps.filter(pt => pt.backups <= sim.budget + 1e-6);
            if (vis.length >= 2) {
              const d = vis.map((pt, i) => `${i === 0 ? "M" : "L"} ${sx(pt.backups).toFixed(1)} ${sy(pt.err).toFixed(1)}`).join(" ");
              plotG.appendChild(S.el("path", {
                d, fill: "none", stroke: color, "stroke-width": width,
                "stroke-dasharray": dashed ? "6 4" : undefined,
                "stroke-linecap": "round", "stroke-linejoin": "round"
              }));
            }
            if (showJumpDots) {
              vis.forEach(pt => {
                if (pt.phase === "jump") {
                  plotG.appendChild(S.el("circle", {
                    cx: sx(pt.backups), cy: sy(pt.err), r: isStair ? 5.2 : 4.2,
                    fill: P.gold, stroke: P.white, "stroke-width": 1.6
                  }));
                }
              });
            }
          };

          // Faint reference curve for deep PI (m=12) when m != 12 during compute/free steps
          if ((isCompute || stepFocus === "free") && evalM !== 12) {
            drawTraceCurve(traces.refDeep.snaps, P.muted, 1.9, true, false, 0.42);
          }

          // Primary VI and PI curves
          drawTraceCurve(traces.viTrace.snaps, P.teal, hKey === "vi" ? 4.0 : 3.0, false, false, 0.16);
          drawTraceCurve(traces.piTrace.snaps, P.brand, hKey === "pi" ? 4.0 : 3.2, false, true, 0.16);

          // Live playhead vertical line
          const curX = sx(sim.budget);
          plotG.appendChild(S.el("line", {
            x1: curX, y1: py, x2: curX, y2: py + ph,
            stroke: P.gold, "stroke-width": 1.8, "stroke-dasharray": "5 4", opacity: 0.85
          }));
          // Live dots on PI and VI curves
          plotG.appendChild(S.el("circle", {
            cx: sx(viState.backups), cy: sy(viState.err), r: 6.2,
            fill: P.teal, stroke: P.white, "stroke-width": 2.2
          }));
          plotG.appendChild(S.el("circle", {
            cx: sx(piState.backups), cy: sy(piState.err), r: 6.2,
            fill: P.brand, stroke: P.white, "stroke-width": 2.2
          }));

          // Clean stacked legend in top-right of plot
          const legX = px + pw - 244;
          const legends = [
            { col: P.brand, dash: false, dot: P.gold, txt: `PI（$m=${evalM}$，金点为策略跳变）` },
            { col: P.teal, dash: false, dot: null, txt: "VI（$m=1$，单步最优更新）" }
          ];
          if ((isCompute || stepFocus === "free") && evalM !== 12) {
            legends.push({ col: P.muted, dash: true, dot: null, txt: "过深评估参考（$m=12$）" });
          }
          legends.forEach((lg, idx) => {
            const ly = py + 12 + idx * 24;
            plotG.appendChild(S.el("line", {
              x1: legX, y1: ly, x2: legX + 24, y2: ly,
              stroke: lg.col, "stroke-width": 3, "stroke-dasharray": lg.dash ? "5 3" : undefined
            }));
            if (lg.dot) {
              plotG.appendChild(S.el("circle", { cx: legX + 12, cy: ly, r: 3.6, fill: lg.dot, stroke: P.white, "stroke-width": 1 }));
            }
            S.richText(plotG, {
              x: legX + 30, y: ly - 11, w: 222, h: 22,
              text: lg.txt, fontSize: 12.2, weight: 700, color: P.ink
            });
          });

          // Clickable scrub hit zone over the plot area
          const scrubRect = S.el("rect", {
            x: px, y: py, width: pw, height: ph, fill: "transparent"
          });
          S.clickable(scrubRect, ev => {
            try {
              const svgRoot = g.ownerSVGElement;
              if (svgRoot && svgRoot.getScreenCTM) {
                const pt = svgRoot.createSVGPoint();
                pt.x = ev.clientX;
                pt.y = ev.clientY;
                const local = pt.matrixTransform(svgRoot.getScreenCTM().inverse());
                const frac = S.clamp((local.x - px) / pw, 0, 1);
                sim.budget = Math.round(frac * B2_MAX_BUDGET);
                sim.targetBudget = sim.budget;
                ctx.rerender();
              }
            } catch (_) {}
          });
          plotG.appendChild(scrubRect);
          g.appendChild(plotG);

          /* ---------- BOTTOM-RIGHT CONTRAST CARDS (y: 590..754): Outer Rounds vs Total Backups ---------- */
          const piConvO = traces.piTrace.convOuter !== null ? `${traces.piTrace.convOuter} 轮` : ">10 轮";
          const viConvO = traces.viTrace.convOuter !== null ? `${traces.viTrace.convOuter} 轮` : ">17 轮";
          const piConvB = traces.piTrace.convBackups !== null ? `${traces.piTrace.convBackups} 次` : `>${B2_MAX_BUDGET}`;
          const viConvB = traces.viTrace.convBackups !== null ? `${traces.viTrace.convBackups} 次` : `>${B2_MAX_BUDGET}`;

          const contrastCards = [
            {
              x: rx, w: 354, accent: P.brand, bg: P.pale,
              title: "视角一：外层策略切换轮次（误差 $<0.05$）",
              big: `PI ${piConvO}  vs  VI ${viConvO}`,
              desc: isRound1
                ? "第 $1$ 轮 VI 立即切入下一扫，PI 先用低代价内循环把首策略估准。"
                : "PI 每次外层跳变都能把策略整体推进一大步，外层轮次极少。"
            },
            {
              x: rx + 374, w: 354, accent: P.gold, bg: P.goldPale,
              title: "视角二：总状态-动作更新量（真实算力）",
              big: `PI ${piConvB}  vs  VI ${viConvB}`,
              desc: evalM === 1
                ? "当前 $m=1$，截断策略迭代在数学上与价值迭代完全等价。"
                : `每轮评估单动作仅 $13$ 次更新、全动作贪心 $52$ 次；调节 $m$ 可权衡总算力。`
            }
          ];
          contrastCards.forEach(cc => {
            g.appendChild(S.el("rect", {
              x: cc.x, y: 592, width: cc.w, height: 158, rx: 11,
              fill: cc.bg, stroke: cc.accent, "stroke-opacity": 0.40, "stroke-width": 1.3
            }));
            S.richText(g, {
              x: cc.x + 16, y: 604, w: cc.w - 32, h: 24,
              text: cc.title, fontSize: 13.2, weight: 800, color: cc.accent
            });
            g.appendChild(S.el("text", {
              x: cc.x + 16, y: 662, fill: P.navy,
              "font-size": 21, "font-weight": 800,
              "font-family": "ui-monospace, Menlo, 'PingFang SC', monospace"
            }, cc.big));
            S.richText(g, {
              x: cc.x + 16, y: 682, w: cc.w - 32, h: 56,
              text: cc.desc, fontSize: 12.8, weight: 500, color: P.slate, lineHeight: 1.48
            });
          });

          /* ---------- BOTTOM LINKED EQUATION STRIP (KaTeX) ---------- */
          S.linkedEq(g, {
            x: 52, y: 774, w: 1496, h: 60, fontSize: 15.8, ctx,
            tokens: [
              { text: "广义策略迭代：", w: 132 },
              { tex: "V_{k+1} = \\mathcal{T}_{\\pi_k}^{m-1}(\\mathcal{T}^\\star V_k)", key: "pi", color: P.brand, bg: P.pale, w: 286 },
              { text: "特例", w: 48 },
              { tex: "m = 1 \\Rightarrow V_{k+1} = \\mathcal{T}^\\star V_k \\;(\\mathrm{VI})", key: "vi", color: P.teal, bg: P.tealPale, w: 326 },
              { text: "开销：", w: 62 },
              { tex: "\\text{每外层 } |\\mathcal{S}||\\mathcal{A}| + (m-1)|\\mathcal{S}|", key: "cost", color: P.gold, bg: P.goldPale, w: 316 }
            ]
          });
        }
      },

      /* ====================================================================
         Beat 3 (证明): 策略提升定理与广义策略迭代（GPI）几何收敛
         ==================================================================== */
      {
        tag: "证明",
        title: "策略提升定理与广义策略迭代（GPI）几何收敛",
        shortTitle: "策略提升定理与 GPI 几何",
        core: "全局一步偏离条件 $q_\\pi(s,\\pi'(s)) \\ge v_\\pi(s)$ 经伸缩不等式链递推保证 $v_{\\pi'} \\ge v_\\pi$，与评估流形 $V=v_\\pi$ 交错收向唯一交点 $(v^\\star, \\pi^\\star)$",
        caption: "左侧在二维 $(V, \\pi)$ 几何平面拖动初值并观察水平评估与垂直贪心提升的交错轨迹，右侧同步逐步展开策略提升定理的伸缩不等式链。",
        steps: [
          {
            short: "一步偏离条件：$q_\\pi(s,\\pi'(s)) \\ge v_\\pi(s)$",
            focus: "one_step",
            duration: 7.0,
            caption: "起点 $(V_0, \\pi_0)$ 先沿水平方向做策略评估逼近 $V = v_{\\pi_0}$，再沿垂直方向跳至贪心流形 $\\pi_1 = \\mathcal{G}(V_1)$；在每处状态均有一步偏离不劣条件 $q_\\pi(s, \\pi'(s)) \\ge v_\\pi(s)$。",
            onEnter(sim) {
              sim.initPt = [0.15, 0.16];
              sim.segFloat = 0.05;
              sim.teleFloat = 0.2;
            }
          },
          {
            short: "递推展开伸缩不等式链",
            focus: "telescope",
            duration: 7.5,
            caption: "将期望内部后继的 $v_\\pi(S_{t+1})$ 反复替换为更大的 $q_\\pi(S_{t+1}, \\pi'(S_{t+1}))$，得到逐期递增的伸缩不等式链；因 $\\gamma < 1$ 且价值有界，尾项 $\\gamma^k v_\\pi(S_{t+k}) \\to 0$，极限即得 $v_{\\pi'}(s) \\ge v_\\pi(s)$。",
            onEnter(sim) {
              sim.segFloat = 2.0;
              sim.teleFloat = 0.5;
            }
          },
          {
            short: "评估与提升交错收向唯一交点",
            focus: "zigzag",
            duration: 7.5,
            caption: "把策略评估（水平逼近 $V=v_\\pi$）与贪心提升（垂直跳向 $\\pi=\\mathcal{G}(V)$）反复交替：两者彼此牵引却都受单调性与唯一不动点约束，交错折线稳定收向唯一交点 $(v^\\star, \\pi^\\star)$。",
            onEnter(sim) {
              sim.segFloat = 1.6;
              sim.teleFloat = 4.2;
            }
          },
          {
            short: "拖动初始点与评估深度 $m$ 观察轨迹",
            focus: "free",
            duration: 7.0,
            caption: "直接拖动左侧平面上的初值手柄 $(V_0, \\pi_0)$ 至任意位置，并调节评估深度 $m$：无论从哪一象限出发、评估截断为 $1$ 步还是 $10$ 步，交错轨迹终将汇入同一交点 $(v^\\star, \\pi^\\star)$。",
            onEnter(sim) {
              sim.segFloat = 12;
              sim.teleFloat = 8;
            }
          }
        ],
        controls: [
          {
            id: "evalDepth",
            type: "slider",
            label: "评估深度 $m$",
            min: 1, max: 10, step: 1, default: 6,
            format: v => v + " 步"
          },
          {
            id: "gamma",
            type: "slider",
            label: "折扣率 $\\gamma$",
            min: 0.70, max: 0.95, step: 0.05, default: 0.90,
            format: v => v.toFixed(2)
          },
          {
            id: "replayZig",
            type: "button",
            label: "重播交错轨迹",
            tone: "teal",
            onClick: (p, sim, h) => {
              if (sim) {
                sim.segFloat = 0;
                sim.teleFloat = 0;
              }
              h.rerender();
            }
          },
          {
            id: "resetInit",
            type: "button",
            label: "重置初值 $(V_0, \\pi_0)$",
            tone: "gold",
            onClick: (p, sim, h) => {
              if (sim) {
                sim.initPt = [0.15, 0.16];
                sim.segFloat = 12;
                sim.teleFloat = 8;
              }
              h.rerender();
            }
          }
        ],
        sim: {
          init() {
            const st = makeBeat3State();
            st.segFloat = 12;
            st.teleFloat = 8;
            return st;
          },
          step(sim, dt, params, stepInfo) {
            if (!sim) return;
            const focus = (stepInfo && stepInfo.stepFocus) || "free";
            if (focus === "one_step") {
              sim.segFloat = Math.min(2.0, sim.segFloat + dt * 0.42);
              sim.teleFloat = Math.min(1.8, sim.teleFloat + dt * 0.34);
            } else if (focus === "telescope") {
              sim.segFloat = Math.min(3.0, sim.segFloat + dt * 0.20);
              sim.teleFloat = Math.min(8.0, sim.teleFloat + dt * 1.15);
            } else if (focus === "zigzag") {
              sim.segFloat = Math.min(12.0, sim.segFloat + dt * 1.45);
              sim.teleFloat = Math.min(8.0, sim.teleFloat + dt * 0.70);
            } else {
              // Free exploration: if user clicked replay, smoothly animate full zigzag
              if (sim.segFloat < 12.0) {
                sim.segFloat = Math.min(12.0, sim.segFloat + dt * 1.65);
              }
              if (sim.teleFloat < 8.0) {
                sim.teleFloat = Math.min(8.0, sim.teleFloat + dt * 1.4);
              }
            }
          }
        },
        render(g, progress, params, S, ctx) {
          const P = S.P;
          const sim = ctx.sim;
          const evalDepth = params.evalDepth;
          const gamma = params.gamma;
          const stepFocus = ctx.stepFocus || "free";
          const hKey = ctx.hoverKey;

          const isOneStep = stepFocus === "one_step";
          const isTele = stepFocus === "telescope";
          const isZig = stepFocus === "zigzag";
          const isFree = stepFocus === "free";

          const gpi = computeGPITrajectory(sim.initPt, evalDepth, gamma);
          const tele = computeTelescopingChain(gamma);

          /* ---------- LEFT STAGE (x: 48..744): 2D (V, pi) GPI Geometry Plane ---------- */
          S.richText(g, {
            x: 52, y: 152, w: 460, h: 30,
            text: "广义策略迭代（GPI）二维 $(V, \\pi)$ 几何平面",
            fontSize: 18, weight: 800, color: P.navy
          });
          mathPill(g, S, {
            x: 734, y: 166, anchor: "end", w: 222, h: 26,
            text: evalDepth >= 8
              ? `深评估 $m=${evalDepth}$（近似 PI）`
              : evalDepth <= 2
                ? `浅截断 $m=${evalDepth}$（近似 VI）`
                : `截断深度 $m=${evalDepth}$（一般 GPI）`,
            color: P.brand, bg: P.pale, fontSize: 12.2
          });

          const leftSub = isOneStep
            ? "步骤 ① 水平评估逼近 $V=v_\\pi$，随后垂直跳至贪心策略 $\\pi'$"
            : isTele
              ? "步骤 ② 垂直跃迁由右侧伸缩不等式链保证价值严格不降"
              : isZig
                ? "步骤 ③ 评估与提升反复交错，稳定收向唯一交点 $(v^\\star, \\pi^\\star)$"
                : "拖动蓝金手柄 $(V_0, \\pi_0)$ 并调节评估深度 $m$，实时重算交错折线";
          S.richText(g, {
            x: 52, y: 185, w: 682, h: 24,
            text: leftSub, fontSize: 13.2, weight: 600, color: isFree ? P.teal : P.brand
          });

          const px = 112, py = 222, pw = 610, ph = 496;
          const sx = u => px + S.clamp(u, 0, 1) * pw;
          const sy = w => py + ph - S.clamp(w, 0, 1) * ph;

          // Subtle canvas card
          g.appendChild(S.el("rect", {
            x: px, y: py, width: pw, height: ph, rx: 12,
            fill: "#F8FAFC", stroke: "#CBD5E1", "stroke-width": 1.3
          }));

          // Subtle background gridlines
          for (let i = 1; i <= 4; i++) {
            const gxL = px + (pw * i) / 5;
            const gyL = py + (ph * i) / 5;
            g.appendChild(S.el("line", { x1: gxL, y1: py, x2: gxL, y2: py + ph, stroke: "#E2E8F0", "stroke-width": 1 }));
            g.appendChild(S.el("line", { x1: px, y1: gyL, x2: px + pw, y2: gyL, stroke: "#E2E8F0", "stroke-width": 1 }));
          }

          // Axes arrows
          S.arrow(g, { x1: px, y1: py + ph, x2: px + pw + 8, y2: py + ph, color: P.slate, width: 1.8, marker: "arr-ink" });
          S.arrow(g, { x1: px, y1: py + ph, x2: px, y2: py - 8, color: P.slate, width: 1.8, marker: "arr-ink" });

          S.richText(g, {
            x: px + 20, y: py + ph + 12, w: pw - 20, h: 26,
            text: "价值函数空间 $V$（水平移动：策略评估 $V \\to v_\\pi$）",
            fontSize: 13.5, weight: 700, color: P.brand, align: "center"
          });
          S.richText(g, {
            x: 46, y: py - 2, w: 70, h: 22,
            text: "策略空间",
            fontSize: 13.0, weight: 700, color: P.teal, align: "center"
          });
          S.mathLabel(g, {
            x: 81, y: py + 31, w: 48, h: 26,
            tex: "\\pi", size: 16, color: P.teal, anchor: "middle"
          });

          // Build smooth Evaluation Manifold V = v_pi (Blue) & Greedy Manifold pi = G(V) (Teal)
          let evalPath = "";
          let impPath = "";
          for (let i = 0; i <= 60; i++) {
            const t = 0.04 + (i / 60) * 0.92;
            const ue = evalManifoldU(t);
            evalPath += `${i === 0 ? "M" : "L"} ${sx(ue).toFixed(1)} ${sy(t).toFixed(1)} `;
            const wi = impManifoldW(t);
            impPath += `${i === 0 ? "M" : "L"} ${sx(t).toFixed(1)} ${sy(wi).toFixed(1)} `;
          }
          g.appendChild(S.el("path", {
            d: evalPath, fill: "none", stroke: P.brand,
            "stroke-width": hKey === "eval" ? 4.4 : 3.2,
            "stroke-linecap": "round", opacity: 0.92
          }));
          g.appendChild(S.el("path", {
            d: impPath, fill: "none", stroke: P.teal,
            "stroke-width": hKey === "imp" ? 4.4 : 3.2,
            "stroke-linecap": "round", opacity: 0.92
          }));

          // Clean non-overlapping manifold labels
          mathPill(g, S, {
            x: sx(0.62), y: sy(0.14), anchor: "middle", w: 162, h: 26,
            text: "评估流形 $V = v_\\pi$", color: P.brand, bg: P.pale, fontSize: 12.6
          });
          mathPill(g, S, {
            x: sx(0.24), y: sy(0.76), anchor: "middle", w: 174, h: 26,
            text: "贪心流形 $\\pi = \\mathcal{G}(V)$", color: P.teal, bg: P.tealPale, fontSize: 12.6
          });

          // Draw animated zigzag segments (horizontal eval -> vertical greedy)
          const totalSegs = gpi.pts.length - 1;
          const activeSegs = S.clamp(sim.segFloat, 0, totalSegs);
          let curHead = gpi.pts[0];
          let currentSegKind = "init";
          let currentRound = 0;

          for (let i = 0; i < totalSegs; i++) {
            const segP = S.clamp(activeSegs - i, 0, 1);
            if (segP <= 0.005) break;
            const p0 = gpi.pts[i];
            const p1 = gpi.pts[i + 1];
            const isEvalSeg = p1.kind === "eval";
            const x1 = sx(p0.u), y1 = sy(p0.w);
            const x2 = sx(p1.u), y2 = sy(p1.w);
            const segLen = Math.hypot(x2 - x1, y2 - y1);

            if (segLen > 2.5) {
              S.arrow(g, {
                x1, y1, x2, y2,
                color: isEvalSeg ? P.brand : P.teal,
                width: i < 2 ? 3.1 : 2.4,
                marker: isEvalSeg ? "arr-brand" : "arr-teal",
                progress: segP
              });
            }

            if (segP >= 0.99 && i < 6 && segLen > 12) {
              g.appendChild(S.el("circle", {
                cx: x2, cy: y2, r: 4.0,
                fill: isEvalSeg ? P.brand : P.teal, stroke: P.white, "stroke-width": 1.5
              }));
            }

            // Label first E and first I cleanly
            if (i === 0 && segP > 0.6 && segLen > 32) {
              S.mathLabel(g, {
                x: (x1 + x2) / 2, y: y1 + 18, w: 112, h: 24,
                tex: "\\mathrm{E}:\\; \\mathcal{T}_{\\pi_0}^m", size: 12.5, color: P.brand
              });
            }
            if (i === 1 && segP > 0.6 && segLen > 32) {
              S.mathLabel(g, {
                x: x1 + (p1.u < 0.72 ? 48 : -48), y: (y1 + y2) / 2, w: 96, h: 24,
                tex: "\\mathrm{I}:\\; \\mathcal{G}(V_1)", size: 12.5, color: P.teal
              });
            }

            curHead = {
              u: S.lerp(p0.u, p1.u, segP),
              w: S.lerp(p0.w, p1.w, segP)
            };
            currentSegKind = p1.kind;
            currentRound = p1.round;
          }

          // Glowing optimal fixed point (v*, pi*)
          const fx = sx(GPI_STAR[0]), fy = sy(GPI_STAR[1]);
          g.appendChild(S.el("circle", {
            cx: fx, cy: fy, r: hKey === "star" ? 28 : 22, fill: "url(#glow-gold)"
          }));
          g.appendChild(S.el("circle", {
            cx: fx, cy: fy, r: 8.5, fill: P.gold, stroke: P.white, "stroke-width": 2.6
          }));
          S.mathLabel(g, {
            x: fx - 12, y: fy - 24, w: 122, h: 28,
            tex: "(v^\\star,\\, \\pi^\\star)", size: 15.5, color: P.gold, anchor: "end",
            bg: P.goldPale, border: P.gold
          });

          // Moving tip beacon along zigzag
          if (!ctx.isThumbnail && activeSegs > 0.05 && activeSegs < totalSegs - 0.1) {
            g.appendChild(S.el("circle", {
              cx: sx(curHead.u), cy: sy(curHead.w), r: 6.2,
              fill: currentSegKind === "eval" ? P.brandLight : P.tealLight,
              stroke: P.white, "stroke-width": 2.2
            }));
          }

          // Draggable initial point (V0, pi0)
          S.draggable(g, {
            id: "gpi-init",
            x: sx(sim.initPt[0]),
            y: sy(sim.initPt[1]),
            r: 11.5,
            color: P.brand,
            label: isFree ? "$(V_0, \\pi_0)$（拖动）" : "$(V_0, \\pi_0)$",
            pulse: isFree,
            ctx,
            onDrag(mx, my) {
              sim.initPt = [
                S.clamp((mx - px) / pw, 0.07, 0.93),
                S.clamp((py + ph - my) / ph, 0.07, 0.93)
              ];
              sim.segFloat = 12;
            }
          });

          /* ---------- VERTICAL DIVIDER ---------- */
          g.appendChild(S.el("line", {
            x1: 752, y1: 158, x2: 752, y2: 758, stroke: P.rule, "stroke-width": 1.2
          }));

          /* ---------- RIGHT STAGE (x: 778..1554): Synchronized Telescoping Derivation ---------- */
          const rx = 778, rw = 776;
          const activeTeleK = Math.min(8, Math.max(0, Math.round(sim.teleFloat)));

          S.richText(g, {
            x: rx, y: 152, w: 480, h: 30,
            text: "策略提升定理：逐步伸缩不等式推导链",
            fontSize: 18, weight: 800, color: P.navy
          });
          mathPill(g, S, {
            x: rx + rw, y: 166, anchor: "end", w: 236, h: 26,
            text: isOneStep
              ? "当前聚焦：一步偏离条件"
              : isTele
                ? `展开进度：$k = ${activeTeleK}$ 步（$\\gamma=${gamma.toFixed(2)}$）`
                : `当前第 $${Math.max(1, currentRound)}$ 轮交错提升`,
            color: isTele ? P.teal : P.gold,
            bg: isTele ? P.tealPale : P.goldPale,
            fontSize: 12.2
          });

          // Determine which derivation card is spotlighted (synced to step & zigzag)
          let activeCardIdx = 4;
          if (isOneStep) {
            activeCardIdx = sim.segFloat < 1.1 ? 0 : 1;
          } else if (isTele) {
            if (sim.teleFloat < 1.6) activeCardIdx = 1;
            else if (sim.teleFloat < 3.2) activeCardIdx = 2;
            else if (sim.teleFloat < 5.6) activeCardIdx = 3;
            else activeCardIdx = 4;
          } else if (isZig) {
            activeCardIdx = currentSegKind === "imp" ? 1 : 4;
          } else {
            activeCardIdx = 4;
          }

          const proofCards = [
            {
              tag: "前提",
              accent: P.brand,
              bg: P.pale,
              tex: "q_\\pi(s,\\, \\pi'(s)) \\ge v_\\pi(s), \\quad \\forall s \\in \\mathcal{S}"
            },
            {
              tag: "1 步",
              accent: P.teal,
              bg: P.tealPale,
              tex: "v_\\pi(s) \\le q_\\pi(s,\\, \\pi'(s)) = \\mathbb{E}_{\\pi'}\\big[R_{t+1} + \\gamma v_\\pi(S_{t+1}) \\mid S_t = s\\big]"
            },
            {
              tag: "2 步",
              accent: P.teal,
              bg: P.tealPale,
              tex: "\\le \\mathbb{E}_{\\pi'}\\big[R_{t+1} + \\gamma q_\\pi(S_{t+1},\\pi'(S_{t+1}))\\big] = \\mathbb{E}_{\\pi'}\\big[R_{t+1} + \\gamma R_{t+2} + \\gamma^2 v_\\pi(S_{t+2})\\big]"
            },
            {
              tag: "k 步",
              accent: P.brand,
              bg: P.mathWhisper,
              tex: "\\le \\mathbb{E}_{\\pi'}\\!\\left[\\sum_{j=0}^{k-1} \\gamma^j R_{t+j+1} + \\gamma^k v_\\pi(S_{t+k}) \\;\\middle|\\; S_t = s\\right]"
            },
            {
              tag: "极限",
              accent: P.green,
              bg: P.greenPale,
              tex: "\\xrightarrow{\\;k \\to \\infty,\\; \\gamma^k \\to 0\\;} \\mathbb{E}_{\\pi'}\\!\\left[\\sum_{j=0}^{\\infty} \\gamma^j R_{t+j+1} \\;\\middle|\\; S_t = s\\right] = v_{\\pi'}(s) \\;\\Rightarrow\\; v_{\\pi'} \\ge v_\\pi"
            }
          ];

          proofCards.forEach((pc, idx) => {
            const cy = 196 + idx * 72;
            const ch = 64;
            const isSpotlight = idx === activeCardIdx;
            const isReached = isFree || isZig || idx <= activeCardIdx;
            const cardOp = isReached ? 1 : 0.34;

            const cg = S.el("g", { opacity: cardOp });
            cg.appendChild(S.el("rect", {
              x: rx, y: cy, width: rw, height: ch, rx: 10,
              fill: isSpotlight ? pc.bg : P.white,
              stroke: isSpotlight ? pc.accent : "#CBD5E1",
              "stroke-width": isSpotlight ? 2.2 : 1.15
            }));
            cg.appendChild(S.el("rect", {
              x: rx + 10, y: cy + 19, width: 52, height: 26, rx: 6,
              fill: isSpotlight ? pc.accent : "#E2E8F0"
            }));
            cg.appendChild(S.el("text", {
              x: rx + 36, y: cy + 37,
              fill: isSpotlight ? P.white : P.slate,
              "font-size": 12.8, "font-weight": 800, "text-anchor": "middle"
            }, pc.tag));

            S.tex(cg, {
              x: rx + 72, y: cy + 4, w: rw - 84, h: ch - 8,
              tex: pc.tex, fontSize: idx === 2 ? 13.8 : 14.8,
              color: P.navy, align: "left"
            });
            g.appendChild(cg);
          });

          /* ---------- LOWER-RIGHT SYNCHRONIZED NUMERICAL MONOTONICITY METER (y: 564..754) ---------- */
          const mx0 = rx, my0 = 564, mw = rw, mh = 190;
          g.appendChild(S.el("rect", {
            x: mx0, y: my0, width: mw, height: mh, rx: 12,
            fill: P.white, stroke: "#CBD5E1", "stroke-width": 1.25
          }));
          S.richText(g, {
            x: mx0 + 16, y: my0 + 10, w: 500, h: 24,
            text: `二态算例实时验证：$E_k(s_1) = (\\mathcal{T}_{\\pi'}^k v_\\pi)(s_1)$ 单调攀升（$\\gamma = ${gamma.toFixed(2)}$）`,
            fontSize: 13.5, weight: 800, color: P.navy
          });
          S.mathLabel(g, {
            x: mx0 + mw - 14, y: my0 + 22, w: 224, h: 24,
            tex: `E_{${activeTeleK}} = ${tele.seq[activeTeleK][0].toFixed(2)} \\le v_{\\pi'} = ${tele.vPiNew[0].toFixed(2)}`,
            size: 12.6, color: P.teal, anchor: "end"
          });

          // Mini monotonicity spark plot inside lower-right card
          const spx = mx0 + 62, spy = my0 + 42, spw = mw - 92, sph = 86;
          const yMinT = tele.vPi[0] - (tele.vPiNew[0] - tele.vPi[0]) * 0.14;
          const yMaxT = tele.vPiNew[0] + (tele.vPiNew[0] - tele.vPi[0]) * 0.14;
          const tsx = k => spx + (k / 8) * spw;
          const tsy = v => spy + sph - S.clamp((v - yMinT) / (yMaxT - yMinT || 1), 0, 1) * sph;

          // Reference horizontal lines v_pi and v_{pi'}
          g.appendChild(S.el("line", {
            x1: spx, y1: tsy(tele.vPi[0]), x2: spx + spw, y2: tsy(tele.vPi[0]),
            stroke: P.brand, "stroke-width": 1.4, "stroke-dasharray": "5 4"
          }));
          S.mathLabel(g, {
            x: spx - 8, y: tsy(tele.vPi[0]), w: 52, h: 22,
            tex: "v_\\pi", size: 12.6, color: P.brand, anchor: "end"
          });

          g.appendChild(S.el("line", {
            x1: spx, y1: tsy(tele.vPiNew[0]), x2: spx + spw, y2: tsy(tele.vPiNew[0]),
            stroke: P.green, "stroke-width": 1.4, "stroke-dasharray": "5 4"
          }));
          S.mathLabel(g, {
            x: spx - 8, y: tsy(tele.vPiNew[0]), w: 52, h: 22,
            tex: "v_{\\pi'}", size: 12.6, color: P.green, anchor: "end"
          });

          // Monotonic curve & step dots
          let dT = "";
          for (let k = 0; k <= 8; k++) {
            dT += `${k === 0 ? "M" : "L"} ${tsx(k).toFixed(1)} ${tsy(tele.seq[k][0]).toFixed(1)} `;
          }
          g.appendChild(S.el("path", {
            d: dT, fill: "none", stroke: "#CBD5E1", "stroke-width": 2.2
          }));

          let dAct = "";
          for (let k = 0; k <= activeTeleK; k++) {
            dAct += `${k === 0 ? "M" : "L"} ${tsx(k).toFixed(1)} ${tsy(tele.seq[k][0]).toFixed(1)} `;
          }
          if (activeTeleK >= 1) {
            g.appendChild(S.el("path", {
              d: dAct, fill: "none", stroke: P.teal, "stroke-width": 3.0, "stroke-linecap": "round"
            }));
          }
          for (let k = 0; k <= 8; k++) {
            const reached = k <= activeTeleK;
            g.appendChild(S.el("circle", {
              cx: tsx(k), cy: tsy(tele.seq[k][0]),
              r: k === activeTeleK ? 6.0 : 3.8,
              fill: k === activeTeleK ? P.gold : (reached ? P.teal : "#CBD5E1"),
              stroke: P.white, "stroke-width": 1.6
            }));
            g.appendChild(S.el("text", {
              x: tsx(k), y: spy + sph + 16, fill: k === activeTeleK ? P.navy : P.subtle,
              "font-size": 11.5, "font-weight": k === activeTeleK ? 800 : 600,
              "text-anchor": "middle", "font-family": "ui-monospace, Menlo, monospace"
            }, `k=${k}`));
          }

          // Strict improvement corollary ribbon
          g.appendChild(S.el("rect", {
            x: mx0 + 14, y: my0 + mh - 36, width: mw - 28, height: 28, rx: 6,
            fill: P.goldPale, stroke: P.gold, "stroke-opacity": 0.35, "stroke-width": 1
          }));
          S.richText(g, {
            x: mx0 + 22, y: my0 + mh - 33, w: mw - 44, h: 22,
            text: "严格提升推论：全态满足 $\\ge$ 且至少一态 $s_0$ 满足 $q_\\pi(s_0,\\pi'(s_0)) > v_\\pi(s_0)$，必得 $v_{\\pi'}(s_0) > v_\\pi(s_0)$。",
            fontSize: 12.4, weight: 700, color: P.gold
          });

          /* ---------- BOTTOM LINKED EQUATION STRIP (KaTeX) ---------- */
          S.linkedEq(g, {
            x: 52, y: 774, w: 1496, h: 60, fontSize: 16, ctx,
            tokens: [
              { text: "策略提升定理：", w: 132 },
              { tex: "v_\\pi(s) \\le q_\\pi(s,\\,\\pi'(s))", key: "imp", color: P.teal, bg: P.tealPale, w: 238 },
              { tex: "\\le \\cdots \\le", w: 86 },
              { tex: "v_{\\pi'}(s)", key: "eval", color: P.brand, bg: P.pale, w: 94 },
              { tex: "\\Longrightarrow", w: 46 },
              { text: "GPI 交错收敛：", w: 130 },
              { tex: "(V_k,\\, \\pi_k) \\longrightarrow (v^\\star,\\, \\pi^\\star)", key: "star", color: P.gold, bg: P.goldPale, w: 286 }
            ]
          });
        }
      },

      /* ====================================================================
         Beat 4 (自测): 第 4 章三道随堂自测题
         ==================================================================== */
      {
        tag: "自测",
        title: "第 4 章随堂自测：PI/VI、策略提升与误差衰减",
        shortTitle: "第 4 章随堂自测",
        core: "检验广义策略迭代中 PI 与 VI 的本质差异、策略严格提升的充分条件以及价值迭代的几何收敛速度",
        caption: "请完成下方三道第 4 章随堂自测题，巩固动态规划、GPI 与策略提升定理的核心结论。",
        duration: 4,
        render(g, progress, params, S) {
          const P = S.P;
          const cols = [
            {
              x: 42, title: "一、策略评估与贪心提升", accent: P.brand,
              lines: [
                "迭代策略评估：$V_{k+1} = \\mathcal{T}_\\pi V_k \\to v_\\pi$",
                "按状态-动作价值做贪心提升：$\\pi'(s) = \\arg\\max_a q_\\pi(s,a)$",
                "当 $q_\\pi(s,a^\\star) > v_\\pi(s)$ 时策略箭头发生有效翻转"
              ]
            },
            {
              x: 558, title: "二、PI 与 VI 计算开销对照", accent: P.teal,
              lines: [
                "PI 外层策略轮次极少，每轮包含 $m$ 步内层评估",
                "VI 为截断步数 $m=1$ 的特例，每轮仅做一次最优更新 $\\mathcal{T}^\\star$",
                "按总 Bellman 状态-动作更新次数比较可见截断深度的权衡"
              ]
            },
            {
              x: 1074, title: "三、策略提升定理与 GPI", accent: P.gold,
              lines: [
                "须对全部状态满足 $q_\\pi(s,\\pi'(s)) \\ge v_\\pi(s)$",
                "伸缩不等式链与 $\\gamma^k \\to 0$ 证得 $v_{\\pi'} \\ge v_\\pi$",
                "评估流形 $V=v_\\pi$ 与贪心流形 $\\pi=\\mathcal{G}(V)$ 交于唯一不动点 $(v^\\star, \\pi^\\star)$"
              ]
            }
          ];
          cols.forEach(c => {
            S.card(g, { x: c.x, y: 170, w: 484, h: 640, title: c.title, accent: c.accent, fill: P.pale });
            c.lines.forEach((ln, li) => {
              S.richText(g, {
                x: c.x + 24, y: 248 + li * 66, w: 436, h: 52,
                text: ln, fontSize: 16, weight: 600, color: P.ink, lineHeight: 1.48
              });
            });
          });
        },
        questions: [
          {
            type: "choice",
            prompt: "在广义策略迭代（GPI）框架下，策略迭代（PI）与价值迭代（VI）的核心差别在于哪一项？",
            options: [
              "PI 不需要已知一步联合概率 $p$，而 VI 必须已知 $p$",
              "PI 每轮先对当前策略做充分评估逼近 $v_\\pi$ 再做贪心提升，而 VI 每轮仅做一次最优更新 $\\mathcal{T}^\\star$ 即隐式推进提升",
              "VI 只能用于 $\\gamma = 1$ 的无折扣任务，PI 只能用于 $\\gamma < 1$",
              "PI 无法收敛到最优策略 $\\pi^\\star$，只有 VI 可以收敛"
            ],
            answer: 1,
            explain: "两者同属已知模型 $p$ 的动态规划方法；PI 的评估步充分逼近 $v_\\pi$，VI 则把评估截断为单步最优更新 $\\mathcal{T}^\\star$（即截断步数 $m=1$ 的特例），从而免去内层多轮迭代求解。"
          },
          {
            type: "choice",
            prompt: "依据策略提升定理，若确定性新策略 $\\pi'$ 对所有状态 $s \\in \\mathcal{S}$ 均满足 $q_\\pi(s, \\pi'(s)) \\ge v_\\pi(s)$，则满足以下哪一条件时可保证新策略严格更优（存在 $s_0$ 使 $v_{\\pi'}(s_0) > v_\\pi(s_0)$）？",
            options: [
              "所有状态全部取等号 $q_\\pi(s, \\pi'(s)) = v_\\pi(s)$",
              "至少存在一个状态 $s_0$ 满足严格不等式 $q_\\pi(s_0, \\pi'(s_0)) > v_\\pi(s_0)$",
              "只需要半数状态满足 $q_\\pi \\ge v_\\pi$，其余状态可任意退化",
              "折扣率 $\\gamma$ 必须严格等于 $0$"
            ],
            answer: 1,
            explain: "只要全部状态满足 $\\ge$ 且至少一处 $s_0$ 严格 $>$，伸缩不等式链首项即严格放大，由此推出 $v_{\\pi'}(s_0) \\ge q_\\pi(s_0, \\pi'(s_0)) > v_\\pi(s_0)$。"
          },
          {
            type: "number",
            prompt: "设某有限 MDP 的折扣率 $\\gamma = 0.5$，价值迭代初始估计误差 $\\|V_0 - v^\\star\\|_\\infty = 8$。经过 $k = 3$ 轮同步最优更新 $\\mathcal{T}^\\star$ 后，理论保证的最大价值误差上界 $\\gamma^3 \\|V_0 - v^\\star\\|_\\infty$ 等于多少？",
            answer: 1,
            tol: 0.02,
            explain: "每轮同步最优更新 $\\mathcal{T}^\\star$ 将无穷范数误差压缩 $\\gamma$ 倍，$k = 3$ 轮后的理论上界为 $0.5^3 \\times 8 = 0.125 \\times 8 = 1.0$。"
          }
        ]
      }
    ]
  });
})();
