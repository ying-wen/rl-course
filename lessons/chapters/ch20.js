/* ==========================================================================
   第 20 章：选项与时间抽象 (v2.1 分步引导与离线 KaTeX 版)
   4 节拍交互式矢量动画 · 严格对齐 Slides v2.1 Academic Blue 视觉语言
   统一数学记号：选项三元组 <I, π, β>、SMDP、选项中断与选项内学习、审慎代价、Fiedler 向量
   ========================================================================== */
(function () {
  "use strict";

  /* ---------- 通用数值与 UI 同步辅助函数 ---------- */
  function clampVal(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  function fmtSigned(v, digits) {
    const d = digits === undefined ? 2 : digits;
    const clean = Math.abs(v) < 0.5 * Math.pow(10, -d) ? 0 : v;
    return (clean >= 0 ? "+" : "-") + Math.abs(clean).toFixed(d);
  }

  function syncDockSlider(sliderIdx, value, formatted) {
    try {
      if (typeof document === "undefined" || !document.getElementById) return;
      const dock = document.getElementById("rlm-dock");
      if (!dock || !dock.querySelectorAll) return;
      const inputs = dock.querySelectorAll('input[type="range"]');
      const inp = inputs && inputs[sliderIdx];
      if (!inp) return;
      inp.value = String(value);
      const parent = inp.parentElement;
      const valEl = parent && parent.querySelector ? parent.querySelector(".rlm-ctrl-val") : null;
      if (valEl) valEl.textContent = formatted !== undefined ? formatted : Number(value).toFixed(2);
    } catch (_) {}
  }

  function syncDockToggle(groupIdx, optionIdx) {
    try {
      if (typeof document === "undefined" || !document.getElementById) return;
      const dock = document.getElementById("rlm-dock");
      if (!dock || !dock.querySelectorAll) return;
      const groups = dock.querySelectorAll(".rlm-seg-group");
      const seg = groups && groups[groupIdx];
      if (!seg || !seg.querySelectorAll) return;
      const btns = seg.querySelectorAll(".rlm-seg-btn");
      if (btns && btns.forEach) {
        btns.forEach((b, i) => {
          if (b.classList) b.classList.toggle("active", i === optionIdx);
        });
      }
    } catch (_) {}
  }

  /* 带离线 KaTeX 支持的圆角状态胶囊 */
  function mathPill(parent, S, {
    x, y, text, tex, color, bg, fontSize = 13, anchor = "start",
    w, h = 28, strokeOpacity = 0.45, dashed = false, opacity = 1
  }) {
    const src = tex !== undefined ? tex : String(text || "");
    let wBox = w;
    if (!wBox) {
      const clean = src.replace(/\\[a-zA-Z]+/g, "x").replace(/[{}^_$]/g, "");
      let est = 0;
      for (let i = 0; i < clean.length; i++) {
        est += clean.charCodeAt(i) > 255 ? fontSize * 1.05 : fontSize * 0.64;
      }
      wBox = Math.max(64, est + 26);
    }
    const rx = anchor === "middle" ? x - wBox / 2 : anchor === "end" ? x - wBox : x;
    const g = S.el("g", { opacity });
    g.appendChild(S.el("rect", {
      x: rx, y: y - h / 2, width: wBox, height: h, rx: h / 2,
      fill: bg, stroke: color, "stroke-opacity": strokeOpacity, "stroke-width": 1.3,
      "stroke-dasharray": dashed ? "5 3" : undefined
    }));
    if (tex !== undefined) {
      S.tex(g, {
        x: rx + 4, y: y - h / 2 + 1, w: Math.max(18, wBox - 8), h: h - 2,
        tex, fontSize, color, align: "center"
      });
    } else {
      S.richText(g, {
        x: rx + 6, y: y - fontSize * 0.72, w: Math.max(18, wBox - 12), h: h - 2,
        text: src, fontSize, weight: 700, color, align: "center", lineHeight: 1.2
      });
    }
    parent.appendChild(g);
    return g;
  }

  /* ========================================================================
     核心数学引擎 1：经典 11×11 四室迷宫（104 个可通行格）精确同步值迭代与选项持时
     ======================================================================== */
  const FR_SIZE = 11;
  const FR_DOORS = {
    N: [2, 5],
    W: [5, 2],
    E: [5, 8],
    S: [8, 5]
  };
  const FR_START = [0, 0];
  const FR_GOALS = {
    se: { pos: [7, 8], room: "se", name: "右下室", tex: "G_{\\mathrm{SE}}" },
    ne: { pos: [2, 8], room: "ne", name: "右上室", tex: "G_{\\mathrm{NE}}" },
    sw: { pos: [8, 2], room: "sw", name: "左下室", tex: "G_{\\mathrm{SW}}" }
  };

  function isFRWall(r, c) {
    if (r < 0 || r >= FR_SIZE || c < 0 || c >= FR_SIZE) return true;
    return (r === 5 && c !== 2 && c !== 8) || (c === 5 && r !== 2 && r !== 8);
  }

  function isFRDoor(r, c) {
    return (r === 2 && c === 5) || (r === 5 && c === 2) || (r === 5 && c === 8) || (r === 8 && c === 5);
  }

  function getRoomOfCell(r, c) {
    if (r < 5 && c < 5) return "nw";
    if (r < 5 && c > 5) return "ne";
    if (r > 5 && c < 5) return "sw";
    if (r > 5 && c > 5) return "se";
    return "door";
  }

  /* 为每个房间与相邻门洞构建 8 项门洞选项的启动集与精确最短距离 */
  function getHallwayOptionsForCell(r, c) {
    const opts = [];
    // NW 室及北/西门洞 -> 北门 (2,5)、西门 (5,2)
    if ((r < 5 && c < 5) || (r === 2 && c === 5) || (r === 5 && c === 2)) {
      if (!(r === 2 && c === 5)) opts.push({ door: FR_DOORS.N, dist: Math.abs(r - 2) + Math.abs(c - 5), room: "nw" });
      if (!(r === 5 && c === 2)) opts.push({ door: FR_DOORS.W, dist: Math.abs(r - 5) + Math.abs(c - 2), room: "nw" });
    }
    // NE 室及北/东门洞 -> 北门 (2,5)、东门 (5,8)
    if ((r < 5 && c > 5) || (r === 2 && c === 5) || (r === 5 && c === 8)) {
      if (!(r === 2 && c === 5)) opts.push({ door: FR_DOORS.N, dist: Math.abs(r - 2) + Math.abs(c - 5), room: "ne" });
      if (!(r === 5 && c === 8)) opts.push({ door: FR_DOORS.E, dist: Math.abs(r - 5) + Math.abs(c - 8), room: "ne" });
    }
    // SW 室及西/南门洞 -> 西门 (5,2)、南门 (8,5)
    if ((r > 5 && c < 5) || (r === 5 && c === 2) || (r === 8 && c === 5)) {
      if (!(r === 5 && c === 2)) opts.push({ door: FR_DOORS.W, dist: Math.abs(r - 5) + Math.abs(c - 2), room: "sw" });
      if (!(r === 8 && c === 5)) opts.push({ door: FR_DOORS.S, dist: Math.abs(r - 8) + Math.abs(c - 5), room: "sw" });
    }
    // SE 室及东/南门洞 -> 东门 (5,8)、南门 (8,5)
    if ((r > 5 && c > 5) || (r === 5 && c === 8) || (r === 8 && c === 5)) {
      if (!(r === 5 && c === 8)) opts.push({ door: FR_DOORS.E, dist: Math.abs(r - 5) + Math.abs(c - 8), room: "se" });
      if (!(r === 8 && c === 5)) opts.push({ door: FR_DOORS.S, dist: Math.abs(r - 8) + Math.abs(c - 5), room: "se" });
    }
    return opts;
  }

  function nChooseK(n, k) {
    if (k < 0 || k > n) return 0;
    let res = 1;
    const kk = Math.min(k, n - k);
    for (let i = 1; i <= kk; i++) res = (res * (n - kk + i)) / i;
    return res;
  }

  const FR_CACHE = new Map();
  function solveFourRooms(goalKey, gamma) {
    const gk = FR_GOALS[goalKey] ? goalKey : "se";
    const cacheKey = `${gk}_${gamma.toFixed(2)}`;
    if (FR_CACHE.has(cacheKey)) return FR_CACHE.get(cacheKey);

    const gPos = FR_GOALS[gk].pos;
    const maxSweeps = 18;
    const dirs = [[-1, 0], [1, 0], [0, -1], [0, 1]];

    function runVI(withOptions) {
      let V = Array.from({ length: FR_SIZE }, () => new Array(FR_SIZE).fill(0));
      V[gPos[0]][gPos[1]] = 1.0;
      const snapshots = [];
      const coverage = [];
      let sweepsToStart = maxSweeps;
      let sweepsFull = maxSweeps;
      let foundStart = false;
      let foundFull = false;

      for (let sw = 1; sw <= maxSweeps; sw++) {
        const nextV = Array.from({ length: FR_SIZE }, () => new Array(FR_SIZE).fill(0));
        nextV[gPos[0]][gPos[1]] = 1.0;
        let covered = 0;

        for (let r = 0; r < FR_SIZE; r++) {
          for (let c = 0; c < FR_SIZE; c++) {
            if (isFRWall(r, c)) continue;
            if (r === gPos[0] && c === gPos[1]) {
              covered++;
              continue;
            }
            let best = 0;
            // 原始单步动作
            for (let d = 0; d < 4; d++) {
              const nr = r + dirs[d][0], nc = c + dirs[d][1];
              const rr = isFRWall(nr, nc) ? r : nr;
              const cc = isFRWall(nr, nc) ? c : nc;
              const cand = gamma * V[rr][cc];
              if (cand > best) best = cand;
            }
            // 8 项门洞宏选项（跨整间房一步直达门洞，折扣为 γ^dist）
            if (withOptions) {
              const opts = getHallwayOptionsForCell(r, c);
              for (let oi = 0; oi < opts.length; oi++) {
                const o = opts[oi];
                const cand = Math.pow(gamma, o.dist) * V[o.door[0]][o.door[1]];
                if (cand > best) best = cand;
              }
            }
            nextV[r][c] = best;
            if (best > 1e-6) covered++;
          }
        }
        V = nextV;
        snapshots.push(V);
        coverage.push(covered);
        if (!foundStart && V[FR_START[0]][FR_START[1]] > 1e-6) {
          sweepsToStart = sw;
          foundStart = true;
        }
        if (!foundFull && covered >= 104) {
          sweepsFull = sw;
          foundFull = true;
        }
      }
      return { snapshots, coverage, sweepsToStart, sweepsFull };
    }

    const prim = runVI(false);
    const opt = runVI(true);

    // 选项 ω_1（左上室起点 (1,1) 赴东门洞 (2,5)，最短步距 d=5，步进成功率 p=0.80）的精确持时分布
    const dMin = 5;
    const pSucc = 0.80;
    const stepCost = -0.05;
    const distBars = [];
    let tailProb = 1.0;
    for (let k = dMin; k <= 10; k++) {
      const pr = nChooseK(k - 1, dMin - 1) * Math.pow(pSucc, dMin) * Math.pow(1 - pSucc, k - dMin);
      distBars.push({ k, label: `${k}`, prob: pr, disc: Math.pow(gamma, k), isTail: false });
      tailProb -= pr;
    }
    distBars.push({ k: 11, label: "\\ge 11", prob: Math.max(0, tailProb), disc: Math.pow(gamma, 11.5), isTail: true });

    const expTau = dMin / pSucc; // 6.25 步
    const effDisc = Math.pow((pSucc * gamma) / (1 - (1 - pSucc) * gamma), dMin);
    const naiveDisc = Math.pow(gamma, expTau);
    const expRew = stepCost * ((1 - effDisc) / (1 - gamma));

    const res = {
      prim, opt, gPos, goalMeta: FR_GOALS[gk],
      distBars, expTau, effDisc, naiveDisc, expRew, dMin, pSucc
    };
    if (FR_CACHE.size > 80) FR_CACHE.clear();
    FR_CACHE.set(cacheKey, res);
    return res;
  }

  /* ========================================================================
     核心数学引擎 2（节拍 2）：选项中断路径与离策略选项内并发更新（§20.2–20.3）
     ======================================================================== */
  function ch20Poly(pts) {
    if (!pts || !pts.length) return "";
    return pts.map((pt, i) => `${i === 0 ? "M" : "L"} ${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`).join(" ");
  }

  // 四室迷宫内严格无墙路径：起点 (1,1) -> 中途点 s_mid=(2,2) -> 目标 G=(8,2)
  const B2_PREFIX = [[1, 1], [2, 1], [2, 2]];
  // 强制执行 ω1（去北门 D_N=(2,5)）至终止，再折返经西门 D_W=(5,2) 到 G=(8,2)：共 14 步
  const B2_FORCED_TAIL = [
    [2, 2], [2, 3], [2, 4], [2, 5],
    [2, 4], [3, 4], [4, 4], [4, 3], [4, 2],
    [5, 2], [6, 2], [7, 2], [8, 2]
  ];
  // 在 s_mid=(2,2) 中断改选 ω2（去西门 D_W=(5,2)）到 G=(8,2)：共 8 步，节省 6 步
  const B2_INT_TAIL = [
    [2, 2], [3, 2], [4, 2], [5, 2], [6, 2], [7, 2], [8, 2]
  ];
  const B2_FORCED_FULL = B2_PREFIX.slice(0, -1).concat(B2_FORCED_TAIL); // 15 点 = 14 步
  const B2_INT_FULL = B2_PREFIX.slice(0, -1).concat(B2_INT_TAIL);       // 9 点 = 8 步
  const B2_GAMMA = 0.90;
  const B2_BASE_UW1 = 10.0 * Math.pow(B2_GAMMA, 12); // ≈ 2.8243（剩余 12 步）

  const B2_ACTIONS = [
    { id: "E", label: "向东", arrow: "→", tex: "a_{\\mathrm{E}}" },
    { id: "N", label: "向北", arrow: "↑", tex: "a_{\\mathrm{N}}" },
    { id: "S", label: "向南", arrow: "↓", tex: "a_{\\mathrm{S}}" },
    { id: "W", label: "向西", arrow: "←", tex: "a_{\\mathrm{W}}" }
  ];

  const B2_OPTIONS = [
    { id: "w1", tex: "\\omega_1", name: "去北门", probs: { E: 0.70, N: 0.30, S: 0, W: 0 }, target: 3.10 },
    { id: "w2", tex: "\\omega_2", name: "走廊东行", probs: { E: 1.00, N: 0, S: 0, W: 0 }, target: 3.65 },
    { id: "w3", tex: "\\omega_3", name: "巡检东北", probs: { E: 0.40, N: 0.60, S: 0, W: 0 }, target: 2.75 },
    { id: "w4", tex: "\\omega_4", name: "去西门", probs: { E: 0, N: 0, S: 0.75, W: 0.25 }, target: 5.30 },
    { id: "w5", tex: "\\omega_5", name: "返向西北", probs: { E: 0, N: 0.35, S: 0, W: 0.65 }, target: 2.20 }
  ];

  function makeB2IntraSim() {
    const q = [2.40, 2.80, 2.05, 4.45, 1.80];
    const sim = {
      steps: 4,
      smdpUpdates: 1,
      intraUpdates: 10,
      histSmdp: [0, 0, 0, 1],
      histIntra: [3, 6, 8, 10],
      qVals: q,
      lastAct: "E",
      lastCount: 3,
      pulse: 0
    };
    return sim;
  }

  function applyB2IntraStep(sim, actId) {
    let count = 0;
    for (let i = 0; i < B2_OPTIONS.length; i++) {
      const p = B2_OPTIONS[i].probs[actId] || 0;
      if (p > 0) {
        count += 1;
        sim.qVals[i] = sim.qVals[i] + 0.25 * (B2_OPTIONS[i].target - sim.qVals[i]);
      }
    }
    sim.steps += 1;
    if (sim.steps % 4 === 0) sim.smdpUpdates += 1;
    sim.intraUpdates += count;
    sim.histSmdp.push(sim.smdpUpdates);
    sim.histIntra.push(sim.intraUpdates);
    if (sim.histSmdp.length > 28) {
      sim.histSmdp.shift();
      sim.histIntra.shift();
    }
    sim.lastAct = actId;
    sim.lastCount = count;
    sim.pulse = 1.0;
    return count;
  }

  /* ========================================================================
     核心数学引擎 3（节拍 3）：Option-Critic 审慎代价与图拉普拉斯 Fiedler 向量
     ======================================================================== */
  // 6 状态走廊：s1..s5 为内部状态（微弱切换噪声优势），s6 为关键门洞（高优势）
  const B3_NEG_ADV = [0.024, 0.042, 0.030, 0.056, 0.036, 0.178];
  const B3_C_STAR = 0.178;
  const B3_C_INT_MAX = 0.056;

  function sigmoidVal(z) {
    const cz = clampVal(z, -24, 24);
    return 1.0 / (1.0 + Math.exp(-cz));
  }

  function simulateOptionCritic(cDelib) {
    const betas = [];
    const drives = [];
    for (let i = 0; i < B3_NEG_ADV.length; i++) {
      const gc = B3_NEG_ADV[i] - cDelib;
      let theta = 0.0;
      for (let it = 0; it < 160; it++) {
        const b = sigmoidVal(theta);
        theta += 4.2 * b * (1.0 - b) * gc;
      }
      betas.push(sigmoidVal(theta));
      drives.push(gc);
    }
    let sumInt = 0;
    for (let i = 0; i < 5; i++) sumInt += betas[i];
    const meanIntBeta = sumInt / 5.0;

    // 期望宏持时 E[K]（截断至 24 步以防僵化区发散）
    let surv = 1.0;
    let expK = 0.0;
    for (let t = 1; t <= 24; t++) {
      expK += surv;
      const idx = Math.min(5, t - 1);
      surv *= (1.0 - betas[idx]);
    }
    return { betas, drives, meanIntBeta, doorBeta: betas[5], expK };
  }

  const B3_OC_CURVE = (function () {
    const arr = [];
    for (let i = 0; i <= 100; i++) {
      const c = (0.25 * i) / 100;
      const r = simulateOptionCritic(c);
      arr.push({ c, meanIntBeta: r.meanIntBeta, doorBeta: r.doorBeta, expK: r.expK });
    }
    return arr;
  })();

  /* 经典 Jacobi 对称矩阵特征分解（6×6 图拉普拉斯精确到 1e-12） */
  function jacobiSymmetricEigen(mat) {
    const n = mat.length;
    const A = mat.map(row => row.slice());
    const V = Array.from({ length: n }, (_, i) =>
      Array.from({ length: n }, (__, j) => (i === j ? 1.0 : 0.0))
    );

    for (let sweep = 0; sweep < 60; sweep++) {
      let maxOff = 0;
      let p = 0;
      let q = 1;
      for (let i = 0; i < n; i++) {
        for (let j = i + 1; j < n; j++) {
          const av = Math.abs(A[i][j]);
          if (av > maxOff) {
            maxOff = av;
            p = i;
            q = j;
          }
        }
      }
      if (maxOff < 1e-12) break;

      const app = A[p][p];
      const aqq = A[q][q];
      const apq = A[p][q];
      const tau = (aqq - app) / (2 * apq);
      const t = tau >= 0
        ? 1.0 / (tau + Math.sqrt(1 + tau * tau))
        : -1.0 / (-tau + Math.sqrt(1 + tau * tau));
      const c = 1.0 / Math.sqrt(1 + t * t);
      const s = t * c;

      for (let k = 0; k < n; k++) {
        if (k === p || k === q) continue;
        const akp = A[k][p];
        const akq = A[k][q];
        A[k][p] = A[p][k] = c * akp - s * akq;
        A[k][q] = A[q][k] = s * akp + c * akq;
      }
      A[p][p] = c * c * app - 2 * s * c * apq + s * s * aqq;
      A[q][q] = s * s * app + 2 * s * c * apq + c * c * aqq;
      A[p][q] = A[q][p] = 0;

      for (let k = 0; k < n; k++) {
        const vkp = V[k][p];
        const vkq = V[k][q];
        V[k][p] = c * vkp - s * vkq;
        V[k][q] = s * vkp + c * vkq;
      }
    }

    const pairs = [];
    for (let i = 0; i < n; i++) {
      const vec = [];
      for (let k = 0; k < n; k++) vec.push(V[k][i]);
      pairs.push({ val: Math.max(0, A[i][i]), vec });
    }
    pairs.sort((a, b) => a.val - b.val);
    return pairs;
  }

  function solveTwoRoomFiedler(wBridge, extraBridge) {
    const edges = [
      { u: 0, v: 1, w: 1.0, kind: "int" },
      { u: 0, v: 2, w: 1.0, kind: "int" },
      { u: 1, v: 2, w: 1.0, kind: "int" },
      { u: 3, v: 4, w: 1.0, kind: "int" },
      { u: 3, v: 5, w: 1.0, kind: "int" },
      { u: 4, v: 5, w: 1.0, kind: "int" },
      { u: 2, v: 3, w: clampVal(wBridge, 0.2, 2.0), kind: "main" }
    ];
    if (extraBridge === "medium" || extraBridge === "wide") {
      edges.push({ u: 1, v: 4, w: 1.0, kind: "aux2" });
    }
    if (extraBridge === "wide") {
      edges.push({ u: 0, v: 5, w: 1.0, kind: "aux3" });
    }

    const L = Array.from({ length: 6 }, () => Array(6).fill(0));
    edges.forEach(e => {
      L[e.u][e.u] += e.w;
      L[e.v][e.v] += e.w;
      L[e.u][e.v] -= e.w;
      L[e.v][e.u] -= e.w;
    });

    const pairs = jacobiSymmetricEigen(L);
    const fiedler = pairs[1];
    const v2 = fiedler.vec.slice();
    // 固定符号约定：使右房均值（节点 4,5,6）为正，或第 4 节点为正
    const rightSum = v2[3] + v2[4] + v2[5];
    if (rightSum < -1e-6 || (Math.abs(rightSum) <= 1e-6 && v2[3] < 0)) {
      for (let i = 0; i < 6; i++) v2[i] = -v2[i];
    }

    const lam2 = fiedler.val;
    let mainEnergy = 0;
    let cutEnergy = 0;
    const edgeEnergies = edges.map(e => {
      const diff = v2[e.v] - v2[e.u];
      const en = e.w * diff * diff;
      const crosses = v2[e.u] * v2[e.v] < -1e-8;
      if (e.kind === "main") mainEnergy = en;
      if (crosses) cutEnergy += en;
      return { ...e, diff, energy: en, crosses };
    });
    const mainShare = lam2 > 1e-9 ? mainEnergy / lam2 : 0;
    const cutShare = lam2 > 1e-9 ? cutEnergy / lam2 : 0;
    const rInt34 = v2[3] - v2[2];

    return {
      lam2,
      evals: pairs.map(p => p.val),
      v2,
      edgeEnergies,
      mainEnergy,
      mainShare,
      cutShare,
      rInt34
    };
  }

  /* ========================================================================
     注册第 20 章交互动画课 (v2.1)
     ======================================================================== */
  window.RLMorph.register({
    id: "ch20",
    num: 20,
    title: "选项与时间抽象",
    subtitle: "以四室迷宫剖析选项三元组与半马尔可夫宏边规划，演示选项中断改进与离策略选项内单步并发更新，并解析 Option-Critic 审慎代价塌缩相变与图拉普拉斯 Fiedler 特征选项发现。",
    takeaway: "马尔可夫选项三元组封装随机持时子任务并诱导出半马尔可夫决策过程（SMDP）；可中断执行在不改写固有终止函数的前提下单调提升策略价值，离策略选项内学习则让一条原始转移同步更新全部一致选项；Option-Critic 需引入正审慎代价防止零代价单步塌缩，而图拉普拉斯第二小特征向量（Fiedler 向量）无需外部奖励即可自动定位门洞瓶颈并构造特征选项。",
    tags: ["选项三元组", "SMDP", "选项中断", "选项内学习", "Option-Critic", "Fiedler 向量"],
    footer: "第 20 章 · 选项与时间抽象（Slides v2.1 Academic Blue 统一记号）",

    beats: [
      /* ====================================================================
         节拍 1（概念）：四室迷宫中的选项三元组 <I, π, β> 与半马尔可夫宏边
         ==================================================================== */
      {
        tag: "概念",
        shortTitle: "四室选项三元组与 SMDP",
        title: "四室迷宫中的选项三元组 $\\langle \\mathcal{I}, \\pi, \\beta \\rangle$ 与半马尔可夫宏边",
        core: "选项 $\\omega = \\langle \\mathcal{I}, \\pi, \\beta \\rangle$ 封装跨门洞宏边，经随机持时 $\\tau$ 与多步折扣 $\\gamma^\\tau$ 压缩规划深度",
        caption: "依次观察选项三元组在四室迷宫中的几何含义、原始单步动作在门洞处的缓慢值扩散、门洞宏边跨室跃迁与随机持时折扣分布，最后自由切换粒度与目标房间。",
        footer: "第 20 章 · 20.1–20.2 Sutton, Precup & Singh（1999）经典 104 格四室迷宫与诱导 SMDP 方程",
        steps: [
          {
            short: "选项三元组 $\\langle \\mathcal{I}, \\pi, \\beta \\rangle$ 的几何结构",
            focus: "triple",
            duration: 7.0,
            caption: "在 $11\\times 11$ 四室迷宫（$104$ 个可通行格）中，左上室构成门洞选项 $\\omega_1$ 的启动集 $\\mathcal{I}_\\omega$，蓝色箭头为内部策略 $\\pi_\\omega$，琥珀色门洞处满足 $\\beta_\\omega(s_{\\mathrm{door}})=1$ 并交回高层控制。",
            onEnter(sim, params) {
              sim.curFocus = "triple";
              sim.stepClock = 0;
              sim.userOverride = false;
              params.mode = "option";
              params.goalRoom = "se";
              params.sweep = 4;
              syncDockToggle(0, 1);
              syncDockToggle(1, 0);
              syncDockSlider(1, 4, "k = 4");
            }
          },
          {
            short: "原始单步动作在瓶颈门洞处的缓慢值扩散",
            focus: "primitive",
            duration: 7.0,
            caption: "切换至「原始单步动作」：同步值迭代每轮仅把价值前沿向外推进 $1$ 格，在窄门洞处被迫逐格穿越，需要 $15$ 轮才能把右下室目标信号传至左上角起点 $s_0$。",
            onEnter(sim, params) {
              sim.curFocus = "primitive";
              sim.stepClock = 0;
              sim.userOverride = false;
              params.mode = "primitive";
              params.sweep = 2;
              syncDockToggle(0, 0);
              syncDockSlider(1, 2, "k = 2");
            }
          },
          {
            short: "门洞宏边跨室跃迁与随机持时折扣 $\\mathbb{E}[\\gamma^\\tau]$",
            focus: "options",
            duration: 7.2,
            caption: "启用「门洞选项宏边 $\\omega_1, \\omega_2$」：价值触及目标室门洞后，弯曲宏边单轮即可跨整间房直达相邻门洞，仅 $4$ 轮便覆盖起点 $s_0$；右侧同时给出随机持时分布 $\\Pr(\\tau=k)$ 与严格 Jensen 效应 $\\mathbb{E}[\\gamma^\\tau] > \\gamma^{\\mathbb{E}[\\tau]}$。",
            onEnter(sim, params) {
              sim.curFocus = "options";
              sim.stepClock = 0;
              sim.userOverride = false;
              params.mode = "option";
              params.sweep = 1;
              syncDockToggle(0, 1);
              syncDockSlider(1, 1, "k = 1");
            }
          },
          {
            short: "自由切换动作粒度、目标房间与迭代轮数",
            focus: "free",
            duration: 7.0,
            caption: "自由探索模式：直接点击迷宫中的目标房间（右上、右下、左下）或模式胶囊切换原始动作与宏选项，并拖动折扣率 $\\gamma$ 与迭代轮数 $k$ 实时对比规划深度。",
            onEnter(sim, params) {
              sim.curFocus = "free";
              sim.stepClock = 0;
              sim.userOverride = true;
              params.mode = "option";
              params.sweep = 4;
              syncDockToggle(0, 1);
              syncDockSlider(1, 4, "k = 4");
            }
          }
        ],
        controls: [
          {
            id: "mode",
            type: "toggle",
            label: "行动粒度",
            options: [
              { value: "primitive", label: "原始单步动作" },
              { value: "option", label: "门洞选项宏边 $\\omega_1, \\omega_2$" }
            ],
            default: "option"
          },
          {
            id: "goalRoom",
            type: "toggle",
            label: "目标房间",
            options: [
              { value: "se", label: "右下室 $G_{\\mathrm{SE}}$" },
              { value: "ne", label: "右上室 $G_{\\mathrm{NE}}$" },
              { value: "sw", label: "左下室 $G_{\\mathrm{SW}}$" }
            ],
            default: "se"
          },
          {
            id: "gamma",
            type: "slider",
            label: "折扣率 $\\gamma$",
            min: 0.70, max: 0.98, step: 0.02, default: 0.90,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "sweep",
            type: "slider",
            label: "值迭代轮数 $k$",
            min: 1, max: 18, step: 1, default: 4,
            format: v => "k = " + v
          }
        ],
        sim: {
          init() {
            return {
              stepClock: 0,
              pulseT: 0,
              curFocus: "triple",
              userOverride: false
            };
          },
          step(sim, dt, params, stepInfo) {
            if (!sim) return;
            const safeDt = Math.min(0.06, Math.max(0.001, dt));
            const focus = (stepInfo && stepInfo.stepFocus) || sim.curFocus || "free";
            sim.stepClock += safeDt;
            sim.pulseT = (sim.pulseT + safeDt * 0.42) % 1;

            if (!sim.userOverride) {
              if (focus === "primitive") {
                const want = clampVal(2 + Math.floor(sim.stepClock * 2.1), 2, 15);
                if (params.sweep !== want) {
                  params.sweep = want;
                  syncDockSlider(1, want, "k = " + want);
                }
              } else if (focus === "options") {
                const want = clampVal(1 + Math.floor(sim.stepClock * 0.85), 1, 5);
                if (params.sweep !== want) {
                  params.sweep = want;
                  syncDockSlider(1, want, "k = " + want);
                }
              }
            }
          },
          onParamChange(sim, key) {
            if (!sim) return;
            if (key === "mode" || key === "goalRoom" || key === "sweep") {
              sim.userOverride = true;
            }
          }
        },
        render(g, progress, params, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const isThumb = !!ctx.isThumbnail;
          const sim = ctx.sim || { stepClock: 4, pulseT: 0.45, curFocus: "free", userOverride: true };
          const stepFocus = isThumb ? "free" : (ctx.stepFocus || sim.curFocus || "free");
          const hKey = ctx.hoverKey || null;

          const isOpt = isThumb ? true : (params.mode === "option");
          const goalKey = params.goalRoom || "se";
          const gamma = clampVal(params.gamma, 0.70, 0.98);
          const sweep = isThumb ? 4 : clampVal(Math.round(params.sweep), 1, 18);

          const fr = solveFourRooms(goalKey, gamma);
          const activeRun = isOpt ? fr.opt : fr.prim;
          const V = activeRun.snapshots[sweep - 1];
          const covNow = activeRun.coverage[sweep - 1];
          const vStart = V[FR_START[0]][FR_START[1]];

          const isTriple = stepFocus === "triple";
          const isPrimStep = stepFocus === "primitive";
          const isOptStep = stepFocus === "options";

          const rightOp = isTriple ? 0.62 : 1.0;

          /* ---------- 左侧开放舞台：11×11 四室迷宫 + 宏边弧线 + 三元组解剖 ---------- */
          S.richText(g, {
            x: 52, y: 154, w: 460, h: 32,
            text: "经典四室迷宫（$104$ 格 · 点击房间切换目标）",
            fontSize: 18, weight: 800, color: P.navy
          });

          // 可点击模式切换胶囊（直接同步底部 Dock）
          const modePill = mathPill(g, S, {
            x: 768, y: 170, w: 238, h: 28, anchor: "end",
            text: isOpt ? "当前：门洞选项宏边（点击切换）" : "当前：原始单步动作（点击切换）",
            color: isOpt ? P.teal : P.gold,
            bg: isOpt ? P.tealPale : P.goldPale,
            fontSize: 12.2
          });
          S.clickable(modePill, () => {
            params.mode = isOpt ? "primitive" : "option";
            sim.userOverride = true;
            syncDockToggle(0, params.mode === "option" ? 1 : 0);
            if (ctx.rerender) ctx.rerender();
          });

          // 11×11 网格几何：gx=62, gy=198, cs=44 => 484×484 (x: 62..546, y: 198..682)
          const gx = 62, gy = 198, cs = 44;
          const cellC = (r, c) => [gx + (c + 0.5) * cs, gy + (r + 0.5) * cs];

          g.appendChild(S.el("rect", {
            x: gx - 6, y: gy - 6, width: cs * FR_SIZE + 12, height: cs * FR_SIZE + 12, rx: 12,
            fill: "#F8FAFC", stroke: "#CBD5E1", "stroke-width": 1.3
          }));

          const vMax = Math.max(1e-4, 1.0);
          for (let r = 0; r < FR_SIZE; r++) {
            for (let c = 0; c < FR_SIZE; c++) {
              const x0 = gx + c * cs, y0 = gy + r * cs;
              const wall = isFRWall(r, c);
              const door = isFRDoor(r, c);
              const isGoal = r === fr.gPos[0] && c === fr.gPos[1];
              const isStart = r === FR_START[0] && c === FR_START[1];
              const inNW = r < 5 && c < 5;
              const val = V[r][c];
              const room = getRoomOfCell(r, c);

              let fill = P.white;
              let stroke = "#CBD5E1";
              let sw = 1.0;

              if (wall) {
                fill = "#1E293B";
                stroke = "#0F172A";
              } else if (isGoal) {
                fill = "#FEF3C7";
                stroke = P.gold;
                sw = 2.4;
              } else if (val > 1e-6) {
                const norm = clampVal(Math.pow(val / vMax, 0.55), 0.12, 1.0);
                fill = isOpt
                  ? `rgba(15,118,110,${(0.10 + norm * 0.42).toFixed(2)})`
                  : `rgba(30,64,175,${(0.10 + norm * 0.44).toFixed(2)})`;
              } else if (inNW && isOpt) {
                fill = hKey === "opt" || isTriple ? "#DBEAFE" : "#EFF6FF";
              }

              if (door) {
                stroke = P.gold;
                sw = 2.1;
                if (val <= 1e-6) fill = P.goldPale;
              }

              const tile = S.el("rect", {
                x: x0 + 0.8, y: y0 + 0.8, width: cs - 1.6, height: cs - 1.6, rx: 4,
                fill, stroke, "stroke-width": sw
              });
              if (!wall && (room === "ne" || room === "se" || room === "sw")) {
                S.clickable(tile, () => {
                  params.goalRoom = room;
                  sim.userOverride = true;
                  const idxMap = { se: 0, ne: 1, sw: 2 };
                  syncDockToggle(1, idxMap[room] || 0);
                  if (ctx.rerender) ctx.rerender();
                });
              }
              g.appendChild(tile);

              // 在左上室绘制选项内部策略方向微箭（向目标门洞收敛）
              if (inNW && isOpt && !isStart && (isTriple || isOptStep || hKey === "opt" || val <= 1e-6)) {
                const targetToEast = goalKey !== "sw";
                let sym = "";
                if (targetToEast) {
                  sym = r < 2 ? "↓" : r > 2 ? "↑" : "→";
                } else {
                  sym = c < 2 ? "→" : c > 2 ? "←" : "↓";
                }
                g.appendChild(S.el("text", {
                  x: x0 + cs / 2, y: y0 + cs / 2 + 5,
                  fill: P.brandLight, "font-size": 15, "font-weight": 800,
                  "text-anchor": "middle", opacity: isTriple ? 0.82 : 0.45
                }, sym));
              }

              if (isGoal) {
                S.mathLabel(g, {
                  x: x0 + cs / 2, y: y0 + cs / 2, tex: "G",
                  size: 16, color: P.gold, anchor: "middle", w: 32, h: 24
                });
              } else if (isStart) {
                g.appendChild(S.el("circle", {
                  cx: x0 + cs / 2, cy: y0 + cs / 2, r: 14,
                  fill: vStart > 1e-6 ? P.teal : P.brand, stroke: P.white, "stroke-width": 2
                }));
                S.mathLabel(g, {
                  x: x0 + cs / 2, y: y0 + cs / 2, tex: "s_0",
                  size: 12.5, color: P.white, anchor: "middle", w: 30, h: 20
                });
              } else if (door) {
                S.mathLabel(g, {
                  x: x0 + cs / 2, y: y0 + cs / 2, tex: "\\beta=1",
                  size: 10.2, color: P.gold, anchor: "middle", w: 42, h: 18
                });
              }
            }
          }

          // 绘制跨室弯曲宏边（选项模式：直连起点 -> 门洞 -> 下一门洞 -> 目标室）
          if (isOpt) {
            const pS = cellC(FR_START[0], FR_START[1]);
            const pDN = cellC(FR_DOORS.N[0], FR_DOORS.N[1]);
            const pDW = cellC(FR_DOORS.W[0], FR_DOORS.W[1]);
            const pDE = cellC(FR_DOORS.E[0], FR_DOORS.E[1]);
            const pG = cellC(fr.gPos[0], fr.gPos[1]);

            const arcs = [];
            if (goalKey === "se") {
              arcs.push({ from: pS, to: pDN, q: [gx + 3.0 * cs, gy + 0.35 * cs], lbl: "\\omega_1", col: P.teal });
              arcs.push({ from: pDN, to: pDE, q: [gx + 8.3 * cs, gy + 2.3 * cs], lbl: "\\omega_2", col: P.brand });
              arcs.push({ from: pDE, to: pG, q: [gx + 9.4 * cs, gy + 6.4 * cs], lbl: "", col: P.gold });
            } else if (goalKey === "ne") {
              arcs.push({ from: pS, to: pDN, q: [gx + 3.0 * cs, gy + 0.35 * cs], lbl: "\\omega_1", col: P.teal });
              arcs.push({ from: pDN, to: pG, q: [gx + 7.0 * cs, gy + 1.0 * cs], lbl: "", col: P.gold });
            } else {
              arcs.push({ from: pS, to: pDW, q: [gx + 0.35 * cs, gy + 3.1 * cs], lbl: "\\omega_2", col: P.teal });
              arcs.push({ from: pDW, to: pG, q: [gx + 1.1 * cs, gy + 7.1 * cs], lbl: "", col: P.gold });
            }

            arcs.forEach((arc, ai) => {
              const marker = arc.col === P.teal ? "arr-teal" : (arc.col === P.brand ? "arr-brand" : "arr-gold");
              g.appendChild(S.el("path", {
                d: `M ${arc.from[0].toFixed(1)} ${arc.from[1].toFixed(1)} Q ${arc.q[0].toFixed(1)} ${arc.q[1].toFixed(1)} ${arc.to[0].toFixed(1)} ${arc.to[1].toFixed(1)}`,
                fill: "none", stroke: arc.col, "stroke-width": 3.4,
                "stroke-dasharray": ai === arcs.length - 1 ? "5 4" : undefined,
                "marker-end": `url(#${marker})`
              }));
              const u = (sim.pulseT + ai * 0.25) % 1;
              const pxA = (1 - u) * (1 - u) * arc.from[0] + 2 * (1 - u) * u * arc.q[0] + u * u * arc.to[0];
              const pyA = (1 - u) * (1 - u) * arc.from[1] + 2 * (1 - u) * u * arc.q[1] + u * u * arc.to[1];
              g.appendChild(S.el("circle", {
                cx: pxA, cy: pyA, r: 5.5, fill: arc.col, stroke: P.white, "stroke-width": 2
              }));
              if (arc.lbl) {
                const mx = 0.25 * arc.from[0] + 0.5 * arc.q[0] + 0.25 * arc.to[0];
                const my = 0.25 * arc.from[1] + 0.5 * arc.q[1] + 0.25 * arc.to[1];
                mathPill(g, S, {
                  x: mx, y: my - 12, w: 46, h: 22, anchor: "middle",
                  tex: arc.lbl, color: arc.col, bg: P.white, fontSize: 12.6
                });
              }
            });
          }

          // 网格右侧：三元组解剖卡 <I, π, β> + 可点击目标室快捷切换 (x: 564..768, y: 196..684)
          const tripleCards = [
            {
              y: 196, sym: "\\mathcal{I}_\\omega \\subseteq \\mathcal{S}", name: "启动集",
              desc: "左上室内任意格均可启动门洞选项", col: P.brand, bg: P.pale, hot: isTriple || hKey === "opt"
            },
            {
              y: 318, sym: "\\pi_\\omega(a\\mid s)", name: "内部策略",
              desc: "执行期间逐格导向目标门洞的局部策略", col: P.teal, bg: P.tealPale, hot: isTriple || hKey === "rew"
            },
            {
              y: 440, sym: "\\beta_\\omega(s_{\\mathrm{door}})=1", name: "终止函数",
              desc: "抵达门洞即刻终止并交回高层控制", col: P.gold, bg: P.goldPale, hot: isTriple || hKey === "disc"
            }
          ];
          tripleCards.forEach(tc => {
            g.appendChild(S.el("rect", {
              x: 564, y: tc.y, width: 204, height: 108, rx: 10,
              fill: tc.hot ? tc.bg : P.white,
              stroke: tc.col, "stroke-opacity": tc.hot ? 0.92 : 0.35, "stroke-width": tc.hot ? 2.0 : 1.2
            }));
            S.tex(g, {
              x: 572, y: tc.y + 8, w: 188, h: 28,
              tex: tc.sym, fontSize: 14.2, color: tc.col, align: "center"
            });
            S.richText(g, {
              x: 574, y: tc.y + 38, w: 184, h: 22,
              text: tc.name, fontSize: 13.5, weight: 800, color: P.navy, align: "center"
            });
            S.richText(g, {
              x: 574, y: tc.y + 62, w: 184, h: 40,
              text: tc.desc, fontSize: 12.2, weight: 600, color: P.muted, align: "center", lineHeight: 1.32
            });
          });

          // 目标房间快捷点击盒 (x: 564..768, y: 564..684)
          g.appendChild(S.el("rect", {
            x: 564, y: 564, width: 204, height: 120, rx: 10,
            fill: "#F8FAFC", stroke: "#CBD5E1", "stroke-width": 1.2
          }));
          S.richText(g, {
            x: 574, y: 572, w: 184, h: 22,
            text: "点击切换目标房间", fontSize: 12.8, weight: 700, color: P.slate, align: "center"
          });
          const roomBtns = [
            { key: "se", idx: 0, lbl: "右下室 $G_{\\mathrm{SE}}$", y: 600 },
            { key: "ne", idx: 1, lbl: "右上室 $G_{\\mathrm{NE}}$", y: 628 },
            { key: "sw", idx: 2, lbl: "左下室 $G_{\\mathrm{SW}}$", y: 656 }
          ];
          roomBtns.forEach(rb => {
            const act = goalKey === rb.key;
            const bgBtn = mathPill(g, S, {
              x: 666, y: rb.y + 11, w: 176, h: 23, anchor: "middle",
              text: rb.lbl,
              color: act ? P.white : P.navy,
              bg: act ? P.gold : P.white,
              fontSize: 12.0, strokeOpacity: act ? 1 : 0.35
            });
            S.clickable(bgBtn, () => {
              params.goalRoom = rb.key;
              sim.userOverride = true;
              syncDockToggle(1, rb.idx);
              if (ctx.rerender) ctx.rerender();
            });
          });

          // 网格下方状态总结条 (x: 56..768, y: 696..752)
          g.appendChild(S.el("rect", {
            x: 56, y: 698, width: 712, height: 54, rx: 10,
            fill: isOpt ? P.tealPale : P.pale,
            stroke: isOpt ? P.teal : P.brand, "stroke-opacity": 0.40, "stroke-width": 1.3
          }));
          S.richText(g, {
            x: 72, y: 712, w: 680, h: 28,
            text: `第 $k=${sweep}$ 轮值迭代：已覆盖 $${covNow}/104$ 格 · 起点价值 $V_${sweep}(s_0)=${vStart.toFixed(3)}$（目标 ${fr.goalMeta.name} $${fr.goalMeta.tex}$）`,
            fontSize: 14.2, weight: 700, color: P.navy, align: "center"
          });

          /* ---------- 中间轻量分隔线 ---------- */
          g.appendChild(S.el("line", {
            x1: 786, y1: 158, x2: 786, y2: 752, stroke: "#E2E8F0", "stroke-width": 1.2
          }));

          /* ---------- 右侧开放舞台：SMDP 随机持时分布 + 规划轮数对比 ---------- */
          const rg = S.el("g", { opacity: rightOp });
          g.appendChild(rg);

          // 上半部：SMDP 随机持时分布 Pr(τ=k) 与有效多步折扣 E[γ^τ] (x: 804..1548, y: 154..468)
          S.richText(rg, {
            x: 804, y: 154, w: 460, h: 32,
            text: "SMDP 多步备份：随机持时 $\\tau$ 与有效折扣 $\\mathbb{E}[\\gamma^\\tau]$",
            fontSize: 18, weight: 800, color: P.navy
          });
          mathPill(rg, S, {
            x: 1548, y: 170, w: 230, h: 28, anchor: "end",
            text: `单步成功概率 $p = ${fr.pSucc.toFixed(2)}$`,
            color: P.brand, bg: P.pale, fontSize: 12.4
          });

          const distHot = hKey === "disc" || hKey === "rew" || isOptStep;
          rg.appendChild(S.el("rect", {
            x: 804, y: 196, width: 744, height: 274, rx: 12,
            fill: P.white, stroke: distHot ? P.teal : "#CBD5E1",
            "stroke-width": distHot ? 1.8 : 1.2
          }));

          // 左侧柱图：Pr(τ=k) (x: 856..1250, y: 222..416)
          const bx0 = 860, by0 = 224, bw0 = 386, bh0 = 188;
          const pMax = 0.42;
          [0, 0.14, 0.28, 0.42].forEach(lv => {
            const yy = by0 + bh0 - (lv / pMax) * bh0;
            rg.appendChild(S.el("line", {
              x1: bx0, y1: yy, x2: bx0 + bw0, y2: yy,
              stroke: lv === 0 ? P.slate : "#E2E8F0", "stroke-width": lv === 0 ? 1.5 : 1
            }));
            S.mathLabel(rg, {
              x: bx0 - 8, y: yy, tex: lv.toFixed(2),
              size: 11.4, color: P.subtle, anchor: "end", w: 40, h: 18
            });
          });
          rg.appendChild(S.el("line", {
            x1: bx0, y1: by0, x2: bx0, y2: by0 + bh0, stroke: P.slate, "stroke-width": 1.5
          }));

          const slotW = bw0 / fr.distBars.length;
          fr.distBars.forEach((db, idx) => {
            const bw = 34;
            const bx = bx0 + idx * slotW + (slotW - bw) / 2;
            const bh = clampVal(db.prob / pMax, 0, 1) * bh0;
            const by = by0 + bh0 - bh;
            const col = db.isTail ? P.gold : P.teal;
            rg.appendChild(S.el("rect", {
              x: bx, y: by, width: bw, height: Math.max(2, bh), rx: 5,
              fill: col, opacity: 0.45 + 0.55 * db.disc
            }));
            S.mathLabel(rg, {
              x: bx + bw / 2, y: Math.max(by0 + 8, by - 11),
              tex: db.prob.toFixed(2), size: 11.0, color: col, anchor: "middle", w: 42, h: 18
            });
            S.mathLabel(rg, {
              x: bx + bw / 2, y: by0 + bh0 + 16,
              tex: db.label, size: 11.8, color: P.ink, anchor: "middle", w: 44, h: 20
            });
          });
          S.richText(rg, {
            x: bx0 + 70, y: 440, w: 250, h: 22,
            text: "选项持时步数 $\\tau$（从左上室至门洞）",
            fontSize: 12.5, weight: 700, color: P.slate, align: "center"
          });

          // 期望持时 E[τ] 垂线
          const meanFrac = clampVal((fr.expTau - fr.dMin + 0.5) / fr.distBars.length, 0.05, 0.92);
          const meanX = bx0 + meanFrac * bw0;
          rg.appendChild(S.el("line", {
            x1: meanX, y1: by0 + 4, x2: meanX, y2: by0 + bh0,
            stroke: P.brand, "stroke-width": 1.8, "stroke-dasharray": "5 4"
          }));
          mathPill(rg, S, {
            x: meanX + 4, y: by0 + 16, w: 108, h: 22, anchor: "start",
            tex: `\\mathbb{E}[\\tau]=${fr.expTau.toFixed(2)}`,
            color: P.brand, bg: P.pale, fontSize: 11.6
          });

          // 右侧 3 项 SMDP 关键数值读数卡 (x: 1266..1534, y: 212..456)
          const smdpStats = [
            {
              y: 212, title: "累计选项奖励 $R_\\omega$", val: fr.expRew.toFixed(3),
              sub: "单步成本 $-0.05$ 折扣累加", col: P.brand, bg: P.pale, hot: hKey === "rew"
            },
            {
              y: 294, title: "精确有效折扣 $\\mathbb{E}[\\gamma^\\tau]$", val: fr.effDisc.toFixed(4),
              sub: `严格大于 $\\gamma^{\\mathbb{E}[\\tau]}=${fr.naiveDisc.toFixed(4)}$`, col: P.teal, bg: P.tealPale, hot: hKey === "disc"
            },
            {
              y: 376, title: "单宏步等效视野压缩", val: `${fr.expTau.toFixed(1)}\\times`,
              sub: `以 $1$ 次高层决策覆盖 $${fr.expTau.toFixed(2)}$ 步`, col: P.gold, bg: P.goldPale, hot: hKey === "vstar"
            }
          ];
          smdpStats.forEach(st => {
            rg.appendChild(S.el("rect", {
              x: 1266, y: st.y, width: 268, height: 72, rx: 9,
              fill: st.bg, stroke: st.col,
              "stroke-opacity": st.hot ? 0.95 : 0.35, "stroke-width": st.hot ? 2.0 : 1.2
            }));
            S.richText(rg, {
              x: 1276, y: st.y + 6, w: 158, h: 22,
              text: st.title, fontSize: 12.2, weight: 700, color: P.navy
            });
            S.tex(rg, {
              x: 1438, y: st.y + 5, w: 90, h: 26,
              tex: st.val, fontSize: 16.2, color: st.col, align: "right"
            });
            S.richText(rg, {
              x: 1276, y: st.y + 40, w: 248, h: 24,
              text: st.sub, fontSize: 11.8, weight: 600, color: P.slate
            });
          });

          // 下半部：规划轮数对比（原始动作 vs 门洞选项）与实时覆盖率曲线 (x: 804..1548, y: 486..752)
          S.richText(rg, {
            x: 804, y: 484, w: 470, h: 30,
            text: "值迭代规划深度对比：原始单步 vs 门洞选项宏边",
            fontSize: 17.5, weight: 800, color: P.navy
          });
          mathPill(rg, S, {
            x: 1548, y: 498, w: 226, h: 26, anchor: "end",
            text: `达起点：$${fr.prim.sweepsToStart}$ 轮 vs $${fr.opt.sweepsToStart}$ 轮`,
            color: P.teal, bg: P.tealPale, fontSize: 12.2
          });

          const cmpHot = isPrimStep || isOptStep || hKey === "vstar";
          rg.appendChild(S.el("rect", {
            x: 804, y: 520, width: 744, height: 232, rx: 12,
            fill: P.white, stroke: cmpHot ? P.brand : "#CBD5E1",
            "stroke-width": cmpHot ? 1.6 : 1.2
          }));

          // 顶部 2 条水平轮数对比柱 (y: 534..606)
          const barLeft = 972, barMaxW = 450;
          const barRows = [
            {
              y: 540, label: "原始单步动作（达起点）",
              val: fr.prim.sweepsToStart, col: P.red, bg: P.redPale,
              disp: `${fr.prim.sweepsToStart}\\text{ 轮}`
            },
            {
              y: 576, label: "门洞选项宏边（达起点）",
              val: fr.opt.sweepsToStart, col: P.teal, bg: P.tealPale,
              disp: `${fr.opt.sweepsToStart}\\text{ 轮}`
            }
          ];
          barRows.forEach(br => {
            S.richText(rg, {
              x: 816, y: br.y + 2, w: 150, h: 24,
              text: br.label, fontSize: 12.6, weight: 700, color: P.ink, align: "right"
            });
            rg.appendChild(S.el("rect", {
              x: barLeft, y: br.y, width: barMaxW, height: 24, rx: 6, fill: "#F1F5F9"
            }));
            rg.appendChild(S.el("rect", {
              x: barLeft, y: br.y, width: Math.max(8, (br.val / 18) * barMaxW), height: 24, rx: 6,
              fill: br.col, opacity: 0.90
            }));
            S.tex(rg, {
              x: barLeft + barMaxW + 8, y: br.y, w: 102, h: 24,
              tex: br.disp, fontSize: 14.5, color: br.col, align: "left"
            });
          });

          // 下方实时覆盖格数曲线（轮数 k=1..18，横轴 862..1516，纵轴 620..718）
          const cx0 = 862, cy0 = 620, cw0 = 654, ch0 = 96;
          const sxC = k => cx0 + ((k - 1) / 17) * cw0;
          const syC = v => cy0 + ch0 - clampVal(v / 104, 0, 1) * ch0;

          [0, 52, 104].forEach(lv => {
            const yy = syC(lv);
            rg.appendChild(S.el("line", {
              x1: cx0, y1: yy, x2: cx0 + cw0, y2: yy,
              stroke: lv === 0 ? P.slate : "#E2E8F0", "stroke-width": lv === 0 ? 1.4 : 1
            }));
            S.mathLabel(rg, {
              x: cx0 - 8, y: yy, tex: `${lv}`,
              size: 11.2, color: P.subtle, anchor: "end", w: 34, h: 18
            });
          });
          rg.appendChild(S.el("line", {
            x1: cx0, y1: cy0, x2: cx0, y2: cy0 + ch0, stroke: P.slate, "stroke-width": 1.4
          }));
          [1, 4, 8, 12, 16, 18].forEach(kv => {
            S.mathLabel(rg, {
              x: sxC(kv), y: cy0 + ch0 + 15, tex: `${kv}`,
              size: 11.2, color: P.subtle, anchor: "middle", w: 28, h: 18
            });
          });

          const drawCovPath = (covArr, col, dashed) => {
            const d = covArr.map((v, i) => `${i === 0 ? "M" : "L"} ${sxC(i + 1).toFixed(1)} ${syC(v).toFixed(1)}`).join(" ");
            rg.appendChild(S.el("path", {
              d, fill: "none", stroke: col, "stroke-width": 2.8,
              "stroke-dasharray": dashed ? "6 4" : undefined, "stroke-linecap": "round"
            }));
          };
          drawCovPath(fr.prim.coverage, P.red, true);
          drawCovPath(fr.opt.coverage, P.teal, false);

          // 当前轮数 k 竖直指示线
          const kx = sxC(sweep);
          rg.appendChild(S.el("line", {
            x1: kx, y1: cy0, x2: kx, y2: cy0 + ch0,
            stroke: P.brand, "stroke-width": 2.0, "stroke-dasharray": "4 3"
          }));
          rg.appendChild(S.el("circle", {
            cx: kx, cy: syC(fr.opt.coverage[sweep - 1]), r: 4.5, fill: P.teal, stroke: P.white, "stroke-width": 1.6
          }));
          rg.appendChild(S.el("circle", {
            cx: kx, cy: syC(fr.prim.coverage[sweep - 1]), r: 4.5, fill: P.red, stroke: P.white, "stroke-width": 1.6
          }));
          S.richText(rg, {
            x: cx0 + cw0 - 250, y: cy0 + ch0 - 24, w: 244, h: 20,
            text: "青实线：含选项覆盖格数 · 红虚线：原始动作",
            fontSize: 11.4, weight: 700, color: P.muted, align: "right"
          });

          /* ---------- 底部联动 KaTeX 公式条 (y: 774..834) ---------- */
          S.linkedEq(g, {
            x: 52, y: 774, w: 1496, h: 60, fontSize: 16.5, ctx,
            tokens: [
              { tex: "V^*(s)", key: "vstar", color: P.navy, bg: P.white, w: 86 },
              { tex: "=", w: 28 },
              { tex: "\\max_{\\omega \\in \\mathcal{O}(s)}", key: "opt", color: P.brand, bg: P.pale, w: 128 },
              { tex: "\\Big[", w: 24 },
              { tex: "R_\\omega(s)", key: "rew", color: P.brand, bg: P.pale, w: 100 },
              { tex: "+", w: 28 },
              { tex: "\\sum_{s'} \\mathbb{E}\\big[\\gamma^\\tau \\mathbb{I}_{S_\\tau=s'}\\big]\\,V^*(s')", key: "disc", color: P.teal, bg: P.tealPale, w: 320 },
              { tex: "\\Big]", w: 24 },
              { text: "·", w: 28 },
              { tex: `\\mathbb{E}[\\gamma^\\tau] = ${fr.effDisc.toFixed(3)} > \\gamma^{\\mathbb{E}[\\tau]}`, key: "disc", color: P.gold, bg: P.goldPale, w: 278 }
            ]
          });
        }
      },

      /* ====================================================================
         节拍 2（算法）：选项中断改进与离策略选项内学习（§20.2–20.3）
         ==================================================================== */
      {
        tag: "算法",
        shortTitle: "选项中断与选项内学习",
        title: "选项中断改进与离策略选项内学习（§20.2–20.3）",
        core: "主动中断在 $Q(s,\\omega_2) > U(s,\\omega_1)$ 时改道省步；选项内学习借单步转移并发更新多选项",
        caption: "左侧在四室迷宫对比「强制执行至终止」与「允许随时中断」的路径与步数；右侧点击原始动作并采样单步转移，观察离策略选项内学习如何同步广播更新全部一致选项。",
        footer: "第 20 章 · 选项中断改进定理（定理 20.4）与离策略选项内并发学习（§20.2–20.3）",
        steps: [
          {
            short: "强制执行至终止的绕路代价",
            focus: "commit",
            duration: 6.8,
            caption: "在标准「调用—交回」规则下，从 $(1,1)$ 启动选项 $\\omega_1$（去北门 $D_{\\mathrm{N}}$）后，即便途经 $s_{\\mathrm{mid}}=(2,2)$ 时已发现去西门 $D_{\\mathrm{W}}$ 的 $\\omega_2$ 离左下目标更近，也必须先硬走到 $D_{\\mathrm{N}}$ 终止再折返，全程耗费 $14$ 步。",
            onEnter(sim, params) {
              params.execMode = "commit";
              params.advShift = 2.49;
              params.actionPick = "E";
              syncDockToggle(0, 0);
              syncDockToggle(1, 0);
              syncDockSlider(0, 2.49, "+2.49");
            }
          },
          {
            short: "开启随时中断：满足条件即改道",
            focus: "interrupt",
            duration: 7.2,
            caption: "切换为「允许随时中断」后，高层在不改写 $\\omega_1$ 固有终止函数 $\\beta_{\\omega_1}$ 的前提下，于 $s_{\\mathrm{mid}}$ 比较 $Q(s,\\omega_2)$ 与继续到达价值 $U(s,\\omega_1)$。当 $Q(s,\\omega_2)>U(s,\\omega_1)$ 时立即中断改走 $\\omega_2$，总步数由 $14$ 步降至 $8$ 步（省 $6$ 步）。",
            onEnter(sim, params) {
              params.execMode = "interrupt";
              params.advShift = 2.49;
              params.actionPick = "E";
              syncDockToggle(0, 1);
              syncDockToggle(1, 0);
              syncDockSlider(0, 2.49, "+2.49");
            }
          },
          {
            short: "离策略选项内：一步广播多选项",
            focus: "intra",
            duration: 7.2,
            caption: "传统 SMDP 更新必须等到选项终止才更新当前那 $1$ 个选项；离策略选项内学习只需观测 $1$ 条原始转移 $(S_t,A_t,R_{t+1},S_{t+1})$，即可同步广播更新所有满足 $\\pi_\\omega(A_t\\mid S_t)>0$ 的一致选项（例如向东一次更新 $3$ 个选项）。",
            onEnter(sim, params) {
              params.execMode = "interrupt";
              params.advShift = 2.49;
              params.actionPick = "E";
              if (sim) applyB2IntraStep(sim, "E");
              syncDockToggle(0, 1);
              syncDockToggle(1, 0);
            }
          },
          {
            short: "点击动作与单步采样体验倍率",
            focus: "free",
            duration: 7.4,
            caption: "直接点击左侧中点格或优势滑块测试「不中断边界」（$Q\\le U$），并点击右侧四个原始动作或「执行单步广播更新」按钮，实时对比选项内更新与 SMDP 终止更新的累计倍率。",
            onEnter(sim, params) {
              params.actionPick = "N";
              if (sim) applyB2IntraStep(sim, "N");
              syncDockToggle(1, 1);
            }
          }
        ],
        controls: [
          {
            id: "execMode", type: "toggle", label: "执行调度", default: "interrupt",
            options: [
              { value: "commit", label: "强制执行至终止" },
              { value: "interrupt", label: "允许随时中断" }
            ]
          },
          {
            id: "actionPick", type: "toggle", label: "原始动作 $A_t$", default: "E",
            options: [
              { value: "E", label: "东 →" },
              { value: "N", label: "北 ↑" },
              { value: "S", label: "南 ↓" },
              { value: "W", label: "西 ←" }
            ]
          },
          {
            id: "advShift", type: "slider", label: "优势差 $Q(\\omega_2)-U(\\omega_1)$",
            min: -1.40, max: 2.60, step: 0.05, default: 2.49,
            format: v => fmtSigned(v, 2)
          },
          {
            id: "triggerStep", type: "button", label: "采样一步转移", variant: "teal",
            onClick(params, sim, ctx) {
              if (sim) applyB2IntraStep(sim, params.actionPick || "E");
              ctx.rerender();
            }
          },
          {
            id: "resetIntra", type: "button", label: "重置计数", variant: "gold",
            onClick(params, sim, ctx) {
              if (sim) {
                const fresh = makeB2IntraSim();
                Object.assign(sim, fresh);
              }
              ctx.rerender();
            }
          }
        ],
        sim: {
          init() { return makeB2IntraSim(); },
          step(sim, dt) {
            if (sim.pulse > 0) sim.pulse = Math.max(0, sim.pulse - dt * 1.4);
          }
        },
        render(g, progress, params, S, ctx) {
          const P = S.P;
          const sim = ctx.sim || makeB2IntraSim();
          const allowInt = params.execMode === "interrupt";
          const advShift = clampVal(params.advShift, -1.40, 2.60);
          const uW1 = B2_BASE_UW1;
          const qW2 = uW1 + advShift;
          const willInterrupt = allowInt && qW2 > uW1 + 1e-6;
          const actId = params.actionPick || "E";
          const focus = ctx.stepFocus || "free";

          /* ---------- 左侧：四室迷宫选项中断对比 ---------- */
          const lx = 42, ly = 154, lw = 748, lh = 600;
          S.card(g, {
            x: lx, y: ly, w: lw, h: lh,
            badge: "中断", title: "四室迷宫双门洞：强制执行 vs 随时中断",
            accent: P.brand, headerFill: "#F8FAFC"
          });

          const cell = 33;
          const gx = lx + 28, gy = ly + 72;
          const cCenter = (r, c) => [gx + (c + 0.5) * cell, gy + (r + 0.5) * cell];

          for (let r = 0; r < FR_SIZE; r++) {
            for (let c = 0; c < FR_SIZE; c++) {
              const x0 = gx + c * cell;
              const y0 = gy + r * cell;
              const wall = isFRWall(r, c);
              const door = isFRDoor(r, c);
              let fill = "#FFFFFF";
              if (wall) fill = "#334155";
              else if (door) fill = P.goldPale;
              else if (r === 1 && c === 1) fill = P.pale;
              else if (r === 8 && c === 2) fill = P.greenPale;
              else if (r === 2 && c === 2) fill = P.purplePale;
              g.appendChild(S.el("rect", {
                x: x0, y: y0, width: cell, height: cell,
                fill, stroke: wall ? "#1E293B" : "#CBD5E1", "stroke-width": 0.9
              }));
            }
          }

          // 绘制两种路径
          const forcedPts = B2_FORCED_FULL.map(([r, c]) => cCenter(r, c));
          const intPts = B2_INT_FULL.map(([r, c]) => cCenter(r, c));

          // 强制路径（红虚线/实线）
          g.appendChild(S.el("path", {
            d: ch20Poly(forcedPts), fill: "none", stroke: P.red,
            "stroke-width": willInterrupt ? 2.6 : 4.6,
            "stroke-dasharray": willInterrupt ? "6 4" : undefined,
            "stroke-linecap": "round", "stroke-linejoin": "round",
            opacity: willInterrupt ? 0.48 : 0.94
          }));
          // 中断路径（青实线/虚线）
          g.appendChild(S.el("path", {
            d: ch20Poly(intPts), fill: "none", stroke: P.teal,
            "stroke-width": willInterrupt ? 4.8 : 2.2,
            "stroke-dasharray": willInterrupt ? undefined : "5 4",
            "stroke-linecap": "round", "stroke-linejoin": "round",
            opacity: willInterrupt ? 0.96 : 0.42
          }));

          // 关键点标记：起点 S0、中点 s_mid、北门 D_N、西门 D_W、目标 G
          const drawTagDot = (r, c, txt, bg, col) => {
            const [cx, cy] = cCenter(r, c);
            g.appendChild(S.el("circle", { cx, cy, r: 12, fill: bg, stroke: col, "stroke-width": 2 }));
            g.appendChild(S.el("text", { x: cx, y: cy + 4, fill: col, "font-size": 11.5, "font-weight": 800, "text-anchor": "middle" }, txt));
          };
          drawTagDot(1, 1, "起", P.pale, P.brand);
          drawTagDot(2, 5, "北", P.goldPale, P.gold);
          drawTagDot(5, 2, "西", P.goldPale, P.teal);
          drawTagDot(8, 2, "终", P.greenPale, P.green);

          // 可点击中点 s_mid = (2,2) 切换中断模式
          const [mx0, my0] = cCenter(2, 2);
          const midG = S.el("g");
          midG.appendChild(S.el("circle", {
            cx: mx0, cy: my0, r: 14, fill: P.purplePale, stroke: P.purple, "stroke-width": 2.6
          }));
          midG.appendChild(S.el("text", { x: mx0, y: my0 + 4, fill: P.purple, "font-size": 11, "font-weight": 800, "text-anchor": "middle" }, "判"));
          S.clickable(midG, () => {
            params.execMode = allowInt ? "commit" : "interrupt";
            syncDockToggle(0, params.execMode === "interrupt" ? 1 : 0);
            ctx.rerender();
          });
          g.appendChild(midG);

          // 沿当前激活路径平滑运动的智能体圆点
          const activePts = willInterrupt ? intPts : forcedPts;
          const cycleSec = willInterrupt ? 4.0 : 6.4;
          const uAnim = ctx.isThumbnail ? 0.55 : (((ctx.time || 0) % cycleSec) / cycleSec);
          const fIdx = uAnim * (activePts.length - 1);
          const i0 = Math.min(activePts.length - 2, Math.floor(fIdx));
          const frac = fIdx - i0;
          const ax = activePts[i0][0] + (activePts[i0 + 1][0] - activePts[i0][0]) * frac;
          const ay = activePts[i0][1] + (activePts[i0 + 1][1] - activePts[i0][1]) * frac;
          g.appendChild(S.el("circle", { cx: ax, cy: ay, r: 8.5, fill: willInterrupt ? P.teal : P.red, stroke: "#fff", "stroke-width": 2.4 }));

          // 迷宫下方点击提示
          S.richText(g, {
            x: gx, y: gy + FR_SIZE * cell + 8, w: FR_SIZE * cell, h: 24,
            text: "点击紫色「判」格 $s_{\\mathrm{mid}}=(2,2)$ 可直接切换中断调度",
            fontSize: 12.2, weight: 600, color: P.purple, align: "center"
          });

          // 迷宫右侧：中断判据条形对比 + 步数卡
          const ix = gx + FR_SIZE * cell + 20;
          const iw = lx + lw - ix - 20;

          // 模式状态徽章
          const badgeG = S.el("g");
          badgeG.appendChild(S.el("rect", {
            x: ix, y: ly + 72, width: iw, height: 64, rx: 10,
            fill: willInterrupt ? P.tealPale : P.redPale,
            stroke: willInterrupt ? P.teal : P.red, "stroke-width": 1.5
          }));
          badgeG.appendChild(S.el("text", {
            x: ix + iw / 2, y: ly + 98, fill: willInterrupt ? P.teal : P.red,
            "font-size": 15, "font-weight": 800, "text-anchor": "middle"
          }, willInterrupt ? "已触发主动中断改道" : allowInt ? "允许中断但继续原选项" : "强制执行至北门终止"));
          badgeG.appendChild(S.el("text", {
            x: ix + iw / 2, y: ly + 121, fill: P.slate,
            "font-size": 12.2, "font-weight": 600, "text-anchor": "middle"
          }, willInterrupt ? "固有终止函数不变，改走西门" : allowInt ? "因替代价值未严格占优" : "忽略途中更优西门选项"));
          S.clickable(badgeG, () => {
            params.execMode = allowInt ? "commit" : "interrupt";
            syncDockToggle(0, params.execMode === "interrupt" ? 1 : 0);
            ctx.rerender();
          });
          g.appendChild(badgeG);

          // 价值对比柱状图 U(s, ω1) vs Q(s, ω2)
          const by0 = ly + 154;
          g.appendChild(S.el("rect", { x: ix, y: by0, width: iw, height: 158, rx: 10, fill: "#FFFFFF", stroke: "#CBD5E1", "stroke-width": 1.1 }));
          S.richText(g, {
            x: ix + 12, y: by0 + 10, w: iw - 24, h: 24,
            text: "中点到达价值对照（$\\gamma=0.90$）", fontSize: 13.2, weight: 700, color: P.navy
          });
          const vMax = 6.0;
          const bwMax = iw - 122;
          const rows = [
            { tex: "U(s,\\omega_1)", val: uW1, col: P.red, y: by0 + 48 },
            { tex: "Q(s,\\omega_2)", val: Math.max(0.2, qW2), col: P.teal, y: by0 + 92 }
          ];
          rows.forEach(rw => {
            S.tex(g, { x: ix + 10, y: rw.y - 2, w: 72, h: 26, tex: rw.tex, fontSize: 13, color: rw.col, align: "left" });
            g.appendChild(S.el("rect", { x: ix + 84, y: rw.y + 3, width: bwMax, height: 18, rx: 5, fill: "#F1F5F9" }));
            g.appendChild(S.el("rect", { x: ix + 84, y: rw.y + 3, width: Math.max(4, bwMax * clampVal(rw.val / vMax, 0, 1)), height: 18, rx: 5, fill: rw.col }));
            g.appendChild(S.el("text", { x: ix + iw - 10, y: rw.y + 17, fill: P.navy, "font-size": 12.5, "font-weight": 800, "text-anchor": "end", "font-family": "ui-monospace, Menlo, monospace" }, rw.val.toFixed(2)));
          });
          S.richText(g, {
            x: ix + 12, y: by0 + 128, w: iw - 24, h: 22,
            text: qW2 > uW1
              ? `净差 $${fmtSigned(advShift, 2)} > 0$：满足中断条件`
              : `净差 $${fmtSigned(advShift, 2)} \\le 0$：保持 $\\omega_1$`,
            fontSize: 12.4, weight: 700, color: qW2 > uW1 ? P.teal : P.muted, align: "center"
          });

          // 步数对比卡
          const sy0 = ly + 330;
          const stepCards = [
            { label: "强制执行步数", val: "14 步", col: P.red, bg: P.redPale },
            { label: "当前实际步数", val: willInterrupt ? "8 步" : "14 步", col: willInterrupt ? P.teal : P.red, bg: willInterrupt ? P.tealPale : P.redPale }
          ];
          stepCards.forEach((sc, i) => {
            const cw = (iw - 10) / 2;
            const cx = ix + i * (cw + 10);
            g.appendChild(S.el("rect", { x: cx, y: sy0, width: cw, height: 84, rx: 9, fill: sc.bg, stroke: sc.col, "stroke-opacity": 0.4, "stroke-width": 1.2 }));
            g.appendChild(S.el("text", { x: cx + cw / 2, y: sy0 + 28, fill: P.slate, "font-size": 12.2, "font-weight": 700, "text-anchor": "middle" }, sc.label));
            g.appendChild(S.el("text", { x: cx + cw / 2, y: sy0 + 62, fill: sc.col, "font-size": 24, "font-weight": 800, "text-anchor": "middle" }, sc.val));
          });
          mathPill(g, S, {
            x: ix + iw / 2, y: sy0 + 106,
            text: willInterrupt ? "节省 6 步（−42.9%）" : "节省 0 步（无改道）",
            color: willInterrupt ? P.green : P.muted, bg: willInterrupt ? P.greenPale : "#F1F5F9",
            fontSize: 12.8, h: 28, w: iw - 12, anchor: "middle"
          });

          // 底部可拖动优势滑轨（ch20-b2-adv）
          const ay0 = ly + 476;
          g.appendChild(S.el("rect", { x: lx + 28, y: ay0, width: lw - 56, height: 100, rx: 10, fill: "#F8FAFC", stroke: "#CBD5E1", "stroke-width": 1.1 }));
          S.richText(g, {
            x: lx + 44, y: ay0 + 10, w: lw - 88, h: 24,
            text: "拖动调节替代选项净优势 $\\Delta = Q(s,\\omega_2) - U(s,\\omega_1)$（观察 $0$ 阈值两侧的中断开关）",
            fontSize: 13.2, weight: 700, color: P.navy
          });
          const trX1 = lx + 96, trX2 = lx + lw - 96, trY = ay0 + 62;
          const sAdv = v => trX1 + ((v + 1.40) / 4.00) * (trX2 - trX1);
          const zX = sAdv(0);
          g.appendChild(S.el("rect", { x: trX1, y: trY - 5, width: trX2 - trX1, height: 10, rx: 5, fill: "#E2E8F0" }));
          g.appendChild(S.el("rect", { x: zX, y: trY - 5, width: trX2 - zX, height: 10, rx: 5, fill: P.tealPale, stroke: P.tealLight, "stroke-width": 0.8 }));
          g.appendChild(S.el("line", { x1: zX, y1: trY - 16, x2: zX, y2: trY + 16, stroke: P.navy, "stroke-width": 1.8, "stroke-dasharray": "4 2" }));
          g.appendChild(S.el("text", { x: zX, y: trY + 29, fill: P.navy, "font-size": 11.5, "font-weight": 700, "text-anchor": "middle" }, "0 阈值"));
          g.appendChild(S.el("text", { x: trX1, y: trY + 29, fill: P.subtle, "font-size": 11.5, "text-anchor": "middle" }, "-1.40"));
          g.appendChild(S.el("text", { x: trX2, y: trY + 29, fill: P.subtle, "font-size": 11.5, "text-anchor": "middle" }, "+2.60"));

          S.draggable(g, {
            id: "ch20-b2-adv",
            x: sAdv(advShift),
            y: trY,
            r: 11.5,
            color: advShift > 0 ? P.teal : P.red,
            label: fmtSigned(advShift, 2),
            pulse: focus === "interrupt",
            ctx,
            onDrag(mx) {
              const raw = -1.40 + ((mx - trX1) / (trX2 - trX1)) * 4.00;
              const snapped = clampVal(Math.round(raw * 20) / 20, -1.40, 2.60);
              if (Math.abs(snapped - params.advShift) > 1e-4) {
                params.advShift = snapped;
                syncDockSlider(0, snapped, fmtSigned(snapped, 2));
                ctx.rerender();
              }
            }
          });

          /* ---------- 右侧：离策略选项内学习单步广播 ---------- */
          const rx = 810, ry = 154, rw = 748, rh = 600;
          S.card(g, {
            x: rx, y: ry, w: rw, h: rh,
            badge: "广播", title: "离策略选项内学习：单步原始转移并发更新多选项",
            accent: P.teal, headerFill: "#F8FAFC"
          });

          // 顶部：单条观测转移框 + 4 个可点击动作按钮 + 单步采样按钮
          const tx = rx + 24, ty = ry + 68, tw = rw - 48, th = 104;
          g.appendChild(S.el("rect", { x: tx, y: ty, width: tw, height: th, rx: 10, fill: P.mathWhisper, stroke: P.brand, "stroke-opacity": 0.4, "stroke-width": 1.3 }));
          S.richText(g, {
            x: tx + 16, y: ty + 10, w: 380, h: 28,
            text: "仅观测 $1$ 条原始转移 $(S_t,\\, A_t,\\, R_{t+1},\\, S_{t+1})$",
            fontSize: 15, weight: 800, color: P.navy
          });

          B2_ACTIONS.forEach((act, i) => {
            const bx = tx + 16 + i * 104;
            const by = ty + 48;
            const isSel = act.id === actId;
            const ag = S.el("g");
            ag.appendChild(S.el("rect", {
              x: bx, y: by, width: 94, height: 40, rx: 8,
              fill: isSel ? P.brand : "#FFFFFF",
              stroke: isSel ? P.brand : "#CBD5E1", "stroke-width": 1.5
            }));
            ag.appendChild(S.el("text", {
              x: bx + 47, y: by + 25, fill: isSel ? "#FFFFFF" : P.ink,
              "font-size": 14, "font-weight": 800, "text-anchor": "middle"
            }, `${act.label} ${act.arrow}`));
            S.clickable(ag, () => {
              params.actionPick = act.id;
              syncDockToggle(1, i);
              ctx.rerender();
            });
            g.appendChild(ag);
          });

          // 大号点击采样按钮
          const btnG = S.el("g");
          btnG.appendChild(S.el("rect", {
            x: tx + tw - 216, y: ty + 24, width: 196, height: 56, rx: 10,
            fill: P.teal, stroke: "#0D5E57", "stroke-width": 1.5, filter: "url(#rlm-shadow)"
          }));
          btnG.appendChild(S.el("text", {
            x: tx + tw - 118, y: ty + 48, fill: "#FFFFFF", "font-size": 14.5, "font-weight": 800, "text-anchor": "middle"
          }, "执行单步广播更新"));
          const activeCount = B2_OPTIONS.filter(o => (o.probs[actId] || 0) > 0).length;
          btnG.appendChild(S.el("text", {
            x: tx + tw - 118, y: ty + 68, fill: "#CCFBF1", "font-size": 12, "font-weight": 700, "text-anchor": "middle"
          }, `本步同步更新 ${activeCount} 个选项`));
          S.clickable(btnG, () => {
            applyB2IntraStep(sim, actId);
            ctx.rerender();
          });
          g.appendChild(btnG);

          // 中间：扇出箭头 + 5 个候选选项卡片
          const srcX = rx + rw / 2;
          const srcY = ty + th + 2;
          const cardY = ry + 236;
          const cardW = 128;
          const cardH = 148;
          const gap = 14;
          const startX = rx + (rw - (5 * cardW + 4 * gap)) / 2;

          B2_OPTIONS.forEach((opt, i) => {
            const prob = opt.probs[actId] || 0;
            const hit = prob > 0;
            const cx = startX + i * (cardW + gap);
            const midX = cx + cardW / 2;

            // 扇出贝塞尔连线
            const qy = (srcY + cardY) * 0.5;
            g.appendChild(S.el("path", {
              d: `M ${srcX} ${srcY} Q ${srcX} ${qy} ${midX} ${cardY - 4}`,
              fill: "none",
              stroke: hit ? P.teal : "#CBD5E1",
              "stroke-width": hit ? (2.8 + 1.8 * sim.pulse) : 1.6,
              "stroke-dasharray": hit ? undefined : "5 4",
              "marker-end": hit ? "url(#arr-teal)" : "url(#arr-muted)"
            }));

            // 选项卡片
            g.appendChild(S.el("rect", {
              x: cx, y: cardY, width: cardW, height: cardH, rx: 10,
              fill: hit ? P.tealPale : "#F8FAFC",
              stroke: hit ? P.teal : "#CBD5E1",
              "stroke-width": hit ? 2.2 : 1.1,
              opacity: hit ? 1 : 0.65
            }));
            S.tex(g, { x: cx + 4, y: cardY + 10, w: cardW - 8, h: 28, tex: opt.tex, fontSize: 18, color: hit ? P.teal : P.muted });
            g.appendChild(S.el("text", { x: midX, y: cardY + 56, fill: P.navy, "font-size": 13.2, "font-weight": 800, "text-anchor": "middle" }, opt.name));
            S.richText(g, {
              x: cx + 4, y: cardY + 68, w: cardW - 8, h: 24,
              text: `$\\pi_\\omega(A_t\\mid S_t)=${prob.toFixed(2)}$`,
              fontSize: 11.4, weight: 700, color: hit ? P.brand : P.subtle, align: "center"
            });
            g.appendChild(S.el("rect", {
              x: cx + 14, y: cardY + 98, width: cardW - 28, height: 22, rx: 11,
              fill: hit ? P.green : "#E2E8F0"
            }));
            g.appendChild(S.el("text", {
              x: midX, y: cardY + 113, fill: hit ? "#FFFFFF" : P.subtle,
              "font-size": 11.5, "font-weight": 800, "text-anchor": "middle"
            }, hit ? "同步更新 ✓" : "未触发"));
            g.appendChild(S.el("text", {
              x: midX, y: cardY + 138, fill: P.slate,
              "font-size": 11.5, "font-weight": 700, "text-anchor": "middle", "font-family": "ui-monospace, Menlo, monospace"
            }, `Q = ${sim.qVals[i].toFixed(2)}`));
          });

          // 底部：累计更新次数折线对比 + 倍率徽章
          const cy0 = ry + 406;
          g.appendChild(S.el("rect", { x: tx, y: cy0, width: tw, height: 170, rx: 10, fill: "#FFFFFF", stroke: "#CBD5E1", "stroke-width": 1.2 }));

          const spX = tx + 52, spY = cy0 + 40, spW = 390, spH = 104;
          const nPts = Math.max(2, sim.histIntra.length);
          const maxU = Math.max(12, sim.intraUpdates * 1.15);
          const ssx = i => spX + (i / (nPts - 1)) * spW;
          const ssy = v => spY + spH - (v / maxU) * spH;

          g.appendChild(S.el("rect", { x: spX, y: spY, width: spW, height: spH, fill: "#FAFCFF", stroke: "#E2E8F0", "stroke-width": 1 }));
          [0, Math.round(maxU / 2), Math.round(maxU)].forEach(yv => {
            const yy = ssy(yv);
            g.appendChild(S.el("line", { x1: spX, y1: yy, x2: spX + spW, y2: yy, stroke: "#E2E8F0", "stroke-width": 1 }));
            g.appendChild(S.el("text", { x: spX - 6, y: yy + 4, fill: P.subtle, "font-size": 11, "text-anchor": "end" }, String(yv)));
          });
          if (sim.histIntra.length >= 2) {
            g.appendChild(S.el("path", {
              d: ch20Poly(sim.histIntra.map((v, i) => [ssx(i), ssy(v)])),
              fill: "none", stroke: P.teal, "stroke-width": 3.0
            }));
            g.appendChild(S.el("path", {
              d: ch20Poly(sim.histSmdp.map((v, i) => [ssx(i), ssy(v)])),
              fill: "none", stroke: P.red, "stroke-width": 2.4, "stroke-dasharray": "5 3"
            }));
          }
          g.appendChild(S.el("text", { x: tx + 16, y: cy0 + 25, fill: P.navy, "font-size": 13.5, "font-weight": 800 }, `累计更新次数曲线（已采样 ${sim.steps} 条原始转移）`));
          g.appendChild(S.el("text", { x: spX + 8, y: spY + 16, fill: P.teal, "font-size": 11.8, "font-weight": 700 }, "实线：选项内并发"));
          g.appendChild(S.el("text", { x: spX + 122, y: spY + 16, fill: P.red, "font-size": 11.8, "font-weight": 700 }, "虚线：SMDP 仅终止更新（每 4 步）"));

          // 右侧数字统计卡
          const mx = tx + 464, mw = tw - 480;
          const ratio = sim.smdpUpdates > 0 ? (sim.intraUpdates / sim.smdpUpdates) : sim.intraUpdates;
          g.appendChild(S.el("rect", { x: mx, y: cy0 + 18, width: mw, height: 134, rx: 10, fill: P.tealPale, stroke: P.teal, "stroke-opacity": 0.4, "stroke-width": 1.3 }));
          g.appendChild(S.el("text", { x: mx + mw / 2, y: cy0 + 44, fill: P.slate, "font-size": 12.8, "font-weight": 700, "text-anchor": "middle" }, "样本更新倍率"));
          g.appendChild(S.el("text", { x: mx + mw / 2, y: cy0 + 88, fill: P.teal, "font-size": 34, "font-weight": 800, "text-anchor": "middle" }, `${ratio.toFixed(1)}×`));
          g.appendChild(S.el("text", { x: mx + mw / 2, y: cy0 + 116, fill: P.ink, "font-size": 12.2, "font-weight": 700, "text-anchor": "middle" }, `选项内 ${sim.intraUpdates} 次 vs SMDP ${sim.smdpUpdates} 次`));
          g.appendChild(S.el("text", { x: mx + mw / 2, y: cy0 + 137, fill: P.muted, "font-size": 11.4, "font-weight": 600, "text-anchor": "middle" }, "相同交互步数，零额外采样"));

          /* ---------- 底部联动公式带 ---------- */
          S.linkedEq(g, {
            x: 42, y: 770, w: 1516, h: 64, ctx, fontSize: 17, accent: P.brand,
            tokens: [
              { tex: "Q(s,\\omega_2) > U(s,\\omega_1) \\Rightarrow \\text{主动中断}", key: "int", color: P.brand, bg: P.pale, w: 344 },
              { text: "·", w: 22, color: P.muted },
              { tex: "U(s',\\omega) = (1-\\beta_\\omega)Q_\\Omega(s',\\omega) + \\beta_\\omega V_\\Omega(s')", key: "uval", color: P.purple, bg: P.purplePale, w: 428 },
              { text: "·", w: 22, color: P.muted },
              { tex: "\\pi_\\omega(A_t\\mid S_t)>0 \\Rightarrow \\text{并发更新 } Q_\\Omega(S_t,\\omega)", key: "intra", color: P.teal, bg: P.tealPale, w: 392 }
            ]
          });
        }
      },

      /* ====================================================================
         节拍 3（证明）：Option-Critic 退化塌缩与图拉普拉斯特征选项（§20.4–20.5）
         ==================================================================== */
      {
        tag: "证明",
        shortTitle: "Option-Critic 与 Fiedler",
        title: "Option-Critic 退化塌缩与图拉普拉斯特征选项（§20.4–20.5）",
        core: "零审慎代价 $c_{\\mathrm{delib}}=0$ 使 $\\beta_\\omega\\to 1$ 塌缩为单步；Fiedler 向量 $\\mathbf{v}_2$ 零交叉定位门洞",
        caption: "左侧拖动审慎代价 $c_{\\mathrm{delib}}$ 手柄观察终止概率 $\\beta_\\omega(s)$ 与宏持时 $\\bar{K}$ 的三区相变；右侧实时求解 $6$ 节点两房图拉普拉斯 $L=D-W$ 的精确 Fiedler 向量 $\\mathbf{v}_2$。",
        footer: "第 20 章 · Option-Critic 审慎代价相变（命题 20.3）与图拉普拉斯特征选项（§20.4–20.5）",
        steps: [
          {
            short: "零代价塌缩：$c_{\\mathrm{delib}}=0$",
            focus: "collapse",
            duration: 6.8,
            caption: "当审慎代价 $c_{\\mathrm{delib}}=0$ 且高层采用贪心重选 $V_\\Omega=\\max_{o'}Q_\\Omega$ 时，终止梯度驱动系数 $g_0 = V_\\Omega - Q_\\Omega \\ge 0$ 处处非负。所有走廊内部状态的终止概率 $\\beta_\\omega(s)$ 被推向 $1$，选项退化塌缩为 $\\bar{K}\\approx 1$ 步原始动作。",
            onEnter(sim, params) {
              params.cDelib = 0.00;
              params.wBridge = 1.0;
              params.extraBridge = "narrow";
              syncDockSlider(0, 0.00, "0.000");
              syncDockSlider(1, 1.0, "1.0");
              syncDockToggle(0, 0);
            }
          },
          {
            short: "审慎代价相变：恢复多步宏选项",
            focus: "commit",
            duration: 7.2,
            caption: "引入适中审慎代价 $c_{\\mathrm{delib}}=0.08$ 后，内部微弱噪声优势（$V_\\Omega-Q_\\Omega < 0.08$）的驱动系数翻负，压低内部 $\\beta_\\omega \\to 0$；唯有关键门洞 $s_6$（优势 $0.178 > 0.08$）保持 $\\beta_\\omega \\to 1$，从而恢复清晰的多步宏持时。",
            onEnter(sim, params) {
              params.cDelib = 0.08;
              params.wBridge = 1.0;
              params.extraBridge = "narrow";
              syncDockSlider(0, 0.08, "0.080");
              syncDockSlider(1, 1.0, "1.0");
              syncDockToggle(0, 0);
            }
          },
          {
            short: "图拉普拉斯与 Fiedler 向量零交叉",
            focus: "fiedler",
            duration: 7.2,
            caption: "右侧取教材 §20.5.1 经典 $6$ 节点两房一门图，经 Jacobi 特征分解得精确第二小特征值 $\\lambda_2 = \\frac{5-\\sqrt{17}}{2} \\approx 0.4384$。Fiedler 向量 $\\mathbf{v}_2$ 在左房为负、右房为正，仅唯一桥边 $(3,4)$ 即独占约 $62.1\\%$ 的平滑能量。",
            onEnter(sim, params) {
              params.cDelib = 0.08;
              params.wBridge = 1.0;
              params.extraBridge = "narrow";
              syncDockSlider(0, 0.08, "0.080");
              syncDockSlider(1, 1.0, "1.0");
              syncDockToggle(0, 0);
            }
          },
          {
            short: "加宽门洞观察 $\\lambda_2$ 与瓶颈变化",
            focus: "widen",
            duration: 7.4,
            caption: "点击右侧两房之间的虚线辅助桥边 $(2,5)$ 或 $(1,6)$，或拖动主桥边权重 $w_{34}$ 手柄，观察门洞加宽后代数连通度 $\\lambda_2$ 迅速升高、单桥边能量占比显著稀释、拓扑瓶颈随之消失。",
            onEnter(sim, params) {
              params.cDelib = 0.10;
              params.wBridge = 1.4;
              params.extraBridge = "medium";
              syncDockSlider(0, 0.10, "0.100");
              syncDockSlider(1, 1.4, "1.4");
              syncDockToggle(0, 1);
            }
          }
        ],
        controls: [
          { id: "cDelib", type: "slider", label: "审慎代价 $c_{\\mathrm{delib}}$", min: 0.00, max: 0.25, step: 0.005, default: 0.08, format: v => Number(v).toFixed(3) },
          { id: "wBridge", type: "slider", label: "主桥权重 $w_{34}$", min: 0.2, max: 2.0, step: 0.1, default: 1.0, format: v => Number(v).toFixed(1) },
          {
            id: "extraBridge", type: "toggle", label: "门洞宽度", default: "narrow",
            options: [
              { value: "narrow", label: "单门窄桥" },
              { value: "medium", label: "双门加宽" },
              { value: "wide", label: "三门连通" }
            ]
          },
          {
            id: "snapZeroC", type: "button", label: "零代价塌缩", variant: "gold",
            onClick(params, sim, ctx) {
              params.cDelib = 0.00;
              syncDockSlider(0, 0.00, "0.000");
              ctx.rerender();
            }
          },
          {
            id: "snapMidC", type: "button", label: "恢复承诺区", variant: "teal",
            onClick(params, sim, ctx) {
              params.cDelib = 0.08;
              syncDockSlider(0, 0.08, "0.080");
              ctx.rerender();
            }
          }
        ],
        sim: {
          init() { return {}; }
        },
        render(g, progress, params, S, ctx) {
          const P = S.P;
          const cDelib = clampVal(params.cDelib, 0.0, 0.25);
          const wBridge = clampVal(params.wBridge, 0.2, 2.0);
          const extraBridge = params.extraBridge || "narrow";
          const focus = ctx.stepFocus || "commit";

          const oc = simulateOptionCritic(cDelib);
          const spec = solveTwoRoomFiedler(wBridge, extraBridge);

          let phaseName, phaseCol, phaseBg;
          if (cDelib < 0.024) {
            phaseName = "单步塌缩区"; phaseCol = P.red; phaseBg = P.redPale;
          } else if (cDelib < B3_C_INT_MAX) {
            phaseName = "部分抖振过渡区"; phaseCol = P.gold; phaseBg = P.goldPale;
          } else if (cDelib <= B3_C_STAR) {
            phaseName = "有效承诺区"; phaseCol = P.green; phaseBg = P.greenPale;
          } else {
            phaseName = "过度僵化区"; phaseCol = P.purple; phaseBg = P.purplePale;
          }

          /* ---------- 左侧：Option-Critic 退化塌缩与相变 ---------- */
          const lx = 42, ly = 154, lw = 748, lh = 600;
          S.card(g, {
            x: lx, y: ly, w: lw, h: lh,
            badge: "相变", title: "Option-Critic 终止概率演化与审慎代价相变",
            accent: P.gold, headerFill: "#F8FAFC"
          });

          // 上子图：6 状态终止概率 β_ω(s_1..s_6)
          const b1x = lx + 62, b1y = ly + 72, b1w = lw - 92, b1h = 186;
          const syb = v => b1y + b1h - v * b1h;
          g.appendChild(S.el("rect", { x: b1x, y: b1y, width: b1w, height: b1h, fill: "#FAFCFF", stroke: "#CBD5E1", "stroke-width": 1.1 }));
          [0, 0.5, 1.0].forEach(yv => {
            const yy = syb(yv);
            g.appendChild(S.el("line", { x1: b1x, y1: yy, x2: b1x + b1w, y2: yy, stroke: "#E2E8F0", "stroke-width": 1 }));
            g.appendChild(S.el("text", { x: b1x - 8, y: yy + 4, fill: P.subtle, "font-size": 12, "text-anchor": "end" }, yv.toFixed(1)));
          });

          const slotW = b1w / 6;
          for (let i = 0; i < 6; i++) {
            const bv = oc.betas[i];
            const isDoor = i === 5;
            const barW = slotW * 0.54;
            const bx = b1x + i * slotW + (slotW - barW) / 2;
            const bh = Math.max(3, bv * b1h);
            const barCol = isDoor
              ? (bv > 0.5 ? P.teal : P.purple)
              : (bv > 0.5 ? P.red : P.brand);
            if (isDoor) {
              g.appendChild(S.el("rect", { x: b1x + i * slotW + 4, y: b1y + 2, width: slotW - 8, height: b1h - 4, fill: P.goldPale, opacity: 0.6 }));
            }
            g.appendChild(S.el("rect", { x: bx, y: b1y + b1h - bh, width: barW, height: bh, rx: 6, fill: barCol }));
            g.appendChild(S.el("text", { x: bx + barW / 2, y: b1y + b1h - bh - 7, fill: barCol, "font-size": 12.2, "font-weight": 800, "text-anchor": "middle" }, bv.toFixed(2)));
            S.tex(g, { x: bx - 10, y: b1y + b1h + 4, w: barW + 20, h: 24, tex: isDoor ? "s_6\\text{(门)}" : `s_${i + 1}`, fontSize: 12.8, color: isDoor ? P.gold : P.slate });
            g.appendChild(S.el("text", { x: bx + barW / 2, y: b1y + b1h + 38, fill: P.subtle, "font-size": 10.6, "text-anchor": "middle" }, `优势 ${B3_NEG_ADV[i].toFixed(3)}`));
          }
          S.mathLabel(g, { x: b1x - 36, y: b1y + b1h / 2, tex: "\\beta_\\omega", size: 15, color: P.navy, w: 48, h: 26 });

          // 下子图：相变曲线 c_delib -> meanIntBeta（红） & expK（青）
          const p2x = b1x, p2y = b1y + b1h + 74, p2w = b1w, p2h = 166;
          const sc = c => p2x + (c / 0.25) * p2w;
          const syB = v => p2y + p2h - clampVal(v, 0, 1.05) / 1.05 * p2h;
          const syK = k => p2y + p2h - clampVal(k, 0, 24) / 24 * p2h;

          g.appendChild(S.el("rect", { x: p2x, y: p2y, width: p2w, height: p2h, fill: "#FFFFFF", stroke: "#CBD5E1", "stroke-width": 1.1 }));
          // 三区底色
          g.appendChild(S.el("rect", { x: sc(0), y: p2y, width: sc(B3_C_INT_MAX) - sc(0), height: p2h, fill: P.redPale, opacity: 0.72 }));
          g.appendChild(S.el("rect", { x: sc(B3_C_INT_MAX), y: p2y, width: sc(B3_C_STAR) - sc(B3_C_INT_MAX), height: p2h, fill: P.greenPale, opacity: 0.72 }));
          g.appendChild(S.el("rect", { x: sc(B3_C_STAR), y: p2y, width: sc(0.25) - sc(B3_C_STAR), height: p2h, fill: P.purplePale, opacity: 0.72 }));

          g.appendChild(S.el("text", { x: (sc(0) + sc(B3_C_INT_MAX)) / 2, y: p2y + 16, fill: P.red, "font-size": 11.5, "font-weight": 800, "text-anchor": "middle" }, "塌缩 / 抖振"));
          g.appendChild(S.el("text", { x: (sc(B3_C_INT_MAX) + sc(B3_C_STAR)) / 2, y: p2y + 16, fill: P.green, "font-size": 11.5, "font-weight": 800, "text-anchor": "middle" }, "有效承诺区（理想）"));
          g.appendChild(S.el("text", { x: (sc(B3_C_STAR) + sc(0.25)) / 2, y: p2y + 16, fill: P.purple, "font-size": 11.5, "font-weight": 800, "text-anchor": "middle" }, "过度僵化"));

          [0, 0.5, 1.0].forEach(yv => {
            g.appendChild(S.el("text", { x: p2x - 8, y: syB(yv) + 4, fill: P.red, "font-size": 11.5, "text-anchor": "end" }, yv.toFixed(1)));
          });
          [0, 0.05, 0.10, 0.15, 0.20, 0.25].forEach(cv => {
            g.appendChild(S.el("text", { x: sc(cv), y: p2y + p2h + 16, fill: P.subtle, "font-size": 11.5, "text-anchor": "middle" }, cv.toFixed(2)));
          });

          g.appendChild(S.el("path", { d: ch20Poly(B3_OC_CURVE.map(pt => [sc(pt.c), syB(pt.meanIntBeta)])), fill: "none", stroke: P.red, "stroke-width": 2.9 }));
          g.appendChild(S.el("path", { d: ch20Poly(B3_OC_CURVE.map(pt => [sc(pt.c), syK(pt.expK)])), fill: "none", stroke: P.teal, "stroke-width": 2.7, "stroke-dasharray": "6 3" }));

          const curCx = sc(cDelib);
          g.appendChild(S.el("line", { x1: curCx, y1: p2y, x2: curCx, y2: p2y + p2h, stroke: P.navy, "stroke-width": 1.6, "stroke-dasharray": "4 3" }));
          g.appendChild(S.el("circle", { cx: curCx, cy: syK(oc.expK), r: 4.8, fill: P.teal, stroke: "#fff", "stroke-width": 1.6 }));

          S.richText(g, {
            x: p2x, y: b1y + b1h + 48, w: p2w, h: 22,
            text: "拖动审慎代价 $c_{\\mathrm{delib}}$：红实线为内部均值 $\\bar{\\beta}_{\\mathrm{int}}$，青虚线为期望宏持时 $\\bar{K}$",
            fontSize: 12.6, weight: 700, color: P.navy
          });

          // 可拖动手柄 1：c_delib
          S.draggable(g, {
            id: "ch20-b3-cdelib",
            x: curCx,
            y: syB(oc.meanIntBeta),
            r: 12,
            color: phaseCol,
            label: cDelib.toFixed(3),
            pulse: focus === "collapse" || focus === "commit",
            ctx,
            onDrag(mx) {
              const raw = ((mx - p2x) / p2w) * 0.25;
              const snapped = clampVal(Math.round(raw * 200) / 200, 0, 0.25);
              if (Math.abs(snapped - params.cDelib) > 1e-5) {
                params.cDelib = snapped;
                syncDockSlider(0, snapped, snapped.toFixed(3));
                ctx.rerender();
              }
            }
          });

          // 底部 KPI 条
          const okpis = [
            { title: "内部平均终止率", val: oc.meanIntBeta.toFixed(2), col: P.red, bg: P.redPale },
            { title: "门洞终止率", val: oc.doorBeta.toFixed(2), col: P.teal, bg: P.tealPale },
            { title: "期望宏持时", val: oc.expK >= 22 ? "> 20 步" : `${oc.expK.toFixed(1)} 步`, col: P.brand, bg: P.pale },
            { title: "当前所处相区", val: phaseName, col: phaseCol, bg: phaseBg }
          ];
          okpis.forEach((kp, i) => {
            const kw = (lw - 82) / 4;
            const kx = lx + 26 + i * (kw + 10);
            const ky = ly + 526;
            g.appendChild(S.el("rect", { x: kx, y: ky, width: kw, height: 56, rx: 8, fill: kp.bg, stroke: kp.col, "stroke-opacity": 0.38, "stroke-width": 1.2 }));
            g.appendChild(S.el("text", { x: kx + kw / 2, y: ky + 21, fill: P.slate, "font-size": 11.4, "font-weight": 700, "text-anchor": "middle" }, kp.title));
            g.appendChild(S.el("text", { x: kx + kw / 2, y: ky + 45, fill: kp.col, "font-size": 15.8, "font-weight": 800, "text-anchor": "middle" }, kp.val));
          });

          /* ---------- 右侧：图拉普拉斯 L = D - W 与精确 Fiedler 向量 ---------- */
          const rx = 810, ry = 154, rw = 748, rh = 600;
          S.card(g, {
            x: rx, y: ry, w: rw, h: rh,
            badge: "图谱", title: "图拉普拉斯精确 Fiedler 向量与门洞瓶颈定位",
            accent: P.brand, headerFill: "#F8FAFC"
          });

          // 6 节点两房图坐标（左房 1,2,3；右房 4,5,6）
          const gx0 = rx + 26, gy0 = ry + 66, gw0 = rw - 52, gh0 = 264;
          g.appendChild(S.el("rect", { x: gx0, y: gy0, width: gw0, height: gh0, rx: 10, fill: "#FAFCFF", stroke: "#CBD5E1", "stroke-width": 1.1 }));
          // 两间房淡底框
          g.appendChild(S.el("rect", { x: gx0 + 28, y: gy0 + 22, width: 256, height: gh0 - 44, rx: 14, fill: "#EFF6FF", stroke: "#93C5FD", "stroke-width": 1.2, "stroke-dasharray": "5 4" }));
          g.appendChild(S.el("rect", { x: gx0 + gw0 - 284, y: gy0 + 22, width: 256, height: gh0 - 44, rx: 14, fill: "#FEF2F2", stroke: "#FCA5A5", "stroke-width": 1.2, "stroke-dasharray": "5 4" }));
          g.appendChild(S.el("text", { x: gx0 + 44, y: gy0 + 44, fill: P.brand, "font-size": 12.5, "font-weight": 800 }, "左房 {1, 2, 3}"));
          g.appendChild(S.el("text", { x: gx0 + gw0 - 44, y: gy0 + 44, fill: P.red, "font-size": 12.5, "font-weight": 800, "text-anchor": "end" }, "右房 {4, 5, 6}"));

          const pos = [
            [gx0 + 96, gy0 + 78],          // 节点 1 (idx 0)
            [gx0 + 96, gy0 + 196],         // 节点 2 (idx 1)
            [gx0 + 242, gy0 + 137],        // 节点 3 (idx 2, 左门)
            [gx0 + gw0 - 242, gy0 + 137],  // 节点 4 (idx 3, 右门)
            [gx0 + gw0 - 96, gy0 + 196],   // 节点 5 (idx 4)
            [gx0 + gw0 - 96, gy0 + 78]     // 节点 6 (idx 5)
          ];

          // 零交叉竖直切割虚线
          const midCutX = gx0 + gw0 / 2;
          g.appendChild(S.el("line", { x1: midCutX, y1: gy0 + 16, x2: midCutX, y2: gy0 + gh0 - 16, stroke: P.gold, "stroke-width": 2.2, "stroke-dasharray": "7 4" }));

          // 绘制可点击的辅助虚线桥边占位（未开启时）
          const drawGhostBridge = (u, v, targetMode, lbl) => {
            const eg = S.el("g");
            eg.appendChild(S.el("line", {
              x1: pos[u][0], y1: pos[u][1], x2: pos[v][0], y2: pos[v][1],
              stroke: "#CBD5E1", "stroke-width": 3.0, "stroke-dasharray": "6 6"
            }));
            eg.appendChild(S.el("line", {
              x1: pos[u][0], y1: pos[u][1], x2: pos[v][0], y2: pos[v][1],
              stroke: "transparent", "stroke-width": 18
            }));
            eg.appendChild(S.el("rect", { x: midCutX - 48, y: (pos[u][1] + pos[v][1]) / 2 - 11, width: 96, height: 22, rx: 11, fill: "#FFFFFF", stroke: "#CBD5E1", "stroke-width": 1 }));
            eg.appendChild(S.el("text", { x: midCutX, y: (pos[u][1] + pos[v][1]) / 2 + 4, fill: P.subtle, "font-size": 10.8, "font-weight": 700, "text-anchor": "middle" }, lbl));
            S.clickable(eg, () => {
              params.extraBridge = targetMode;
              syncDockToggle(0, targetMode === "narrow" ? 0 : targetMode === "medium" ? 1 : 2);
              ctx.rerender();
            });
            g.appendChild(eg);
          };
          if (extraBridge === "narrow") {
            drawGhostBridge(1, 4, "medium", "+ 点击加桥 (2,5)");
            drawGhostBridge(0, 5, "wide", "+ 点击加桥 (1,6)");
          } else if (extraBridge === "medium") {
            drawGhostBridge(0, 5, "wide", "+ 点击加桥 (1,6)");
          }

          // 绘制所有激活边
          spec.edgeEnergies.forEach(e => {
            const isBridge = e.kind !== "int";
            const eg = S.el("g");
            eg.appendChild(S.el("line", {
              x1: pos[e.u][0], y1: pos[e.u][1], x2: pos[e.v][0], y2: pos[e.v][1],
              stroke: e.crosses ? (e.kind === "main" ? P.red : P.gold) : "#64748B",
              "stroke-width": e.kind === "main" ? (2.5 + e.w * 2.2) : isBridge ? 3.8 : 2.2,
              opacity: e.crosses ? 0.96 : 0.72
            }));
            if (e.kind === "main") {
              eg.appendChild(S.el("rect", {
                x: midCutX - 58, y: pos[2][1] - 13, width: 116, height: 26, rx: 13,
                fill: e.crosses ? P.red : P.gold
              }));
              eg.appendChild(S.el("text", {
                x: midCutX, y: pos[2][1] + 4, fill: "#FFFFFF", "font-size": 11.4, "font-weight": 800, "text-anchor": "middle"
              }, `主桥 能量 ${(spec.mainShare * 100).toFixed(1)}%`));
            } else if (isBridge) {
              eg.appendChild(S.el("line", {
                x1: pos[e.u][0], y1: pos[e.u][1], x2: pos[e.v][0], y2: pos[e.v][1],
                stroke: "transparent", "stroke-width": 16
              }));
              eg.appendChild(S.el("rect", { x: midCutX - 38, y: pos[e.u][1] - 10, width: 76, height: 20, rx: 10, fill: P.goldPale, stroke: P.gold, "stroke-width": 1 }));
              eg.appendChild(S.el("text", { x: midCutX, y: pos[e.u][1] + 4, fill: P.gold, "font-size": 10.6, "font-weight": 800, "text-anchor": "middle" }, "点击移除"));
              S.clickable(eg, () => {
                const next = e.kind === "aux3" ? "medium" : "narrow";
                params.extraBridge = next;
                syncDockToggle(0, next === "narrow" ? 0 : 1);
                ctx.rerender();
              });
            }
            g.appendChild(eg);
          });

          // 绘制 6 个节点，按 Fiedler 值 v2(i) 着色（负=学术蓝，正=深红）
          for (let i = 0; i < 6; i++) {
            const [nx, ny] = pos[i];
            const val = spec.v2[i];
            const intensity = clampVal(Math.abs(val) / 0.55, 0.18, 1);
            const fill = val < 0
              ? `rgba(30, 64, 175, ${(0.22 + 0.68 * intensity).toFixed(2)})`
              : `rgba(185, 28, 28, ${(0.22 + 0.68 * intensity).toFixed(2)})`;
            const stroke = val < 0 ? "#1E3A8A" : "#7F1D1D";
            g.appendChild(S.el("circle", { cx: nx, cy: ny, r: 27, fill, stroke, "stroke-width": 2.4, filter: "url(#rlm-shadow)" }));
            g.appendChild(S.el("text", { x: nx, y: ny - 2, fill: "#FFFFFF", "font-size": 15.5, "font-weight": 800, "text-anchor": "middle" }, String(i + 1)));
            g.appendChild(S.el("text", { x: nx, y: ny + 14, fill: "#F8FAFC", "font-size": 10.8, "font-weight": 700, "text-anchor": "middle", "font-family": "ui-monospace, Menlo, monospace" }, fmtSigned(val, 2)));
          }

          g.appendChild(S.el("text", { x: midCutX, y: gy0 + gh0 - 8, fill: P.gold, "font-size": 11.4, "font-weight": 800, "text-anchor": "middle" }, "零交叉割线（门洞瓶颈）"));

          // 中间：可拖动主桥权重滑轨（ch20-b3-wbridge）
          const wy0 = ry + 344;
          g.appendChild(S.el("rect", { x: gx0, y: wy0, width: gw0, height: 68, rx: 9, fill: "#F8FAFC", stroke: "#CBD5E1", "stroke-width": 1.1 }));
          S.richText(g, {
            x: gx0 + 14, y: wy0 + 10, w: 300, h: 24,
            text: `主桥权重 $w_{34}=${wBridge.toFixed(1)}$（代数连通度 $\\lambda_2=${spec.lam2.toFixed(4)}$）`,
            fontSize: 12.8, weight: 700, color: P.navy
          });
          S.richText(g, {
            x: gx0 + gw0 - 240, y: wy0 + 10, w: 226, h: 24,
            text: `势差内在奖励 $r_{\\mathrm{int}}(3,4)=${fmtSigned(spec.rInt34, 3)}$`,
            fontSize: 12.4, weight: 700, color: P.teal, align: "right"
          });
          const wx1 = gx0 + 54, wx2 = gx0 + gw0 - 54, wty = wy0 + 46;
          const sw = w => wx1 + ((w - 0.2) / 1.8) * (wx2 - wx1);
          g.appendChild(S.el("rect", { x: wx1, y: wty - 4, width: wx2 - wx1, height: 8, rx: 4, fill: "#E2E8F0" }));
          g.appendChild(S.el("rect", { x: wx1, y: wty - 4, width: Math.max(0, sw(wBridge) - wx1), height: 8, rx: 4, fill: P.brand }));
          S.draggable(g, {
            id: "ch20-b3-wbridge",
            x: sw(wBridge),
            y: wty,
            r: 10.5,
            color: P.brand,
            label: wBridge.toFixed(1),
            pulse: focus === "widen",
            ctx,
            onDrag(mx) {
              const raw = 0.2 + ((mx - wx1) / (wx2 - wx1)) * 1.8;
              const snapped = clampVal(Math.round(raw * 10) / 10, 0.2, 2.0);
              if (Math.abs(snapped - params.wBridge) > 1e-4) {
                params.wBridge = snapped;
                syncDockSlider(1, snapped, snapped.toFixed(1));
                ctx.rerender();
              }
            }
          });

          // 底部：Fiedler 向量 6 分量柱状图 + 特征值摘要
          const fy0 = ry + 424;
          g.appendChild(S.el("rect", { x: gx0, y: fy0, width: 432, height: 158, rx: 9, fill: "#FFFFFF", stroke: "#CBD5E1", "stroke-width": 1.1 }));
          S.richText(g, {
            x: gx0 + 14, y: fy0 + 8, w: 404, h: 22,
            text: "Fiedler 向量各分量 $\\mathbf{v}_2(1)\\dots\\mathbf{v}_2(6)$（正负跳变即门洞）",
            fontSize: 12.4, weight: 700, color: P.navy
          });
          const fzY = fy0 + 92;
          g.appendChild(S.el("line", { x1: gx0 + 20, y1: fzY, x2: gx0 + 412, y2: fzY, stroke: "#64748B", "stroke-width": 1.2 }));
          for (let i = 0; i < 6; i++) {
            const val = spec.v2[i];
            const bx = gx0 + 34 + i * 62;
            const bh = clampVal(Math.abs(val) / 0.62, 0.04, 1) * 46;
            const by = val >= 0 ? fzY - bh : fzY;
            g.appendChild(S.el("rect", { x: bx, y: by, width: 34, height: bh, rx: 4, fill: val >= 0 ? P.red : P.brand }));
            g.appendChild(S.el("text", { x: bx + 17, y: val >= 0 ? by - 5 : by + bh + 12, fill: val >= 0 ? P.red : P.brand, "font-size": 10.6, "font-weight": 800, "text-anchor": "middle" }, fmtSigned(val, 2)));
            g.appendChild(S.el("text", { x: bx + 17, y: fy0 + 149, fill: P.subtle, "font-size": 11, "font-weight": 700, "text-anchor": "middle" }, `节点 ${i + 1}`));
          }

          // 右下角特征谱与能量摘要盒
          const ex0 = gx0 + 448, ew0 = gw0 - 448;
          g.appendChild(S.el("rect", { x: ex0, y: fy0, width: ew0, height: 158, rx: 9, fill: P.goldPale, stroke: P.gold, "stroke-opacity": 0.4, "stroke-width": 1.2 }));
          g.appendChild(S.el("text", { x: ex0 + 14, y: fy0 + 24, fill: P.navy, "font-size": 13, "font-weight": 800 }, "图拉普拉斯谱检验"));
          S.richText(g, {
            x: ex0 + 14, y: fy0 + 36, w: ew0 - 28, h: 24,
            text: `$\\lambda_1 = 0.00,\\; \\lambda_2 = ${spec.lam2.toFixed(4)}$`,
            fontSize: 12.8, weight: 700, color: P.brand
          });
          S.richText(g, {
            x: ex0 + 14, y: fy0 + 64, w: ew0 - 28, h: 24,
            text: `主桥能量占比：$${(spec.mainShare * 100).toFixed(1)}\\%$`,
            fontSize: 12.8, weight: 700, color: P.red
          });
          S.richText(g, {
            x: ex0 + 14, y: fy0 + 92, w: ew0 - 28, h: 24,
            text: `全割边能量占比：$${(spec.cutShare * 100).toFixed(1)}\\%$`,
            fontSize: 12.6, weight: 600, color: P.gold
          });
          S.richText(g, {
            x: ex0 + 14, y: fy0 + 120, w: ew0 - 28, h: 28,
            text: extraBridge === "narrow" && Math.abs(wBridge - 1.0) < 0.05
              ? "解析对照：$\\frac{5-\\sqrt{17}}{2} \\approx 0.4384$"
              : `全谱：$${spec.evals.slice(1, 4).map(v => v.toFixed(2)).join(", ")}\\dots$`,
            fontSize: 11.8, weight: 600, color: P.slate
          });

          /* ---------- 底部联动公式带 ---------- */
          S.linkedEq(g, {
            x: 42, y: 770, w: 1516, h: 64, ctx, fontSize: 17, accent: P.gold,
            tokens: [
              { tex: "g_c = (V_\\Omega - Q_\\Omega) - c_{\\mathrm{delib}}", key: "gc", color: P.gold, bg: P.goldPale, w: 300 },
              { text: "·", w: 22, color: P.muted },
              { tex: "L = D - W", key: "lap", color: P.brand, bg: P.pale, w: 146 },
              { text: "·", w: 22, color: P.muted },
              { tex: "\\lambda_2 = \\mathbf{v}_2^\\top L\\mathbf{v}_2 = \\sum_{(i,j)} w_{ij}(v_i-v_j)^2", key: "dir", color: P.red, bg: P.redPale, w: 430 },
              { text: "·", w: 22, color: P.muted },
              { tex: "r_{\\mathrm{int}}(s,s') = v_2(s') - v_2(s)", key: "rint", color: P.teal, bg: P.tealPale, w: 274 }
            ]
          });
        }
      },

      /* ====================================================================
         节拍 4（自测）：第 20 章随堂数学自测（3 题，严格围绕选项与时间抽象）
         ==================================================================== */
      {
        tag: "自测",
        shortTitle: "随堂数学自测",
        title: "第 20 章随堂数学自测：SMDP、中断学习与特征选项",
        core: "检验选项三元组、主动中断与选项内学习、$c_{\\mathrm{delib}}=0$ 塌缩与 Fiedler 向量",
        caption: "完成本组 $3$ 道随堂数学自测题，巩固选项与时间抽象全章的核心定义、学习机制与谱发现结论。",
        duration: 4,
        render(g, progress, params, S) {
          const P = S.P;
          const cols = [
            {
              x: 56, title: "一、选项三元组与 SMDP", accent: P.brand, bg: P.pale,
              lines: [
                "马尔可夫选项 $\\omega = \\langle \\mathcal{I}, \\pi, \\beta \\rangle$ 由启动集、内部策略与终止函数组成",
                "选项执行具有随机持时 $\\tau \\ge 1$，在原 MDP 上诱导出半马尔可夫决策过程（SMDP）",
                "多步有效折扣 $\\mathbb{E}[\\gamma^\\tau]$ 显著压缩跨门洞规划深度"
              ]
            },
            {
              x: 558, title: "二、选项中断与选项内学习", accent: P.teal, bg: P.tealPale,
              lines: [
                "主动中断在 $Q(s,\\omega_2) > U(s,\\omega_1)$ 时改道，单调不降策略价值且不改写固有 $\\beta_{\\omega_1}$",
                "SMDP 仅在选项终止时更新当前选项；选项内学习在每个原始步均可更新",
                "离策略选项内学习用单条转移 $(S_t,A_t,R_{t+1},S_{t+1})$ 同步更新所有 $\\pi_\\omega(A_t\\mid S_t)>0$ 的选项"
              ]
            },
            {
              x: 1060, title: "三、Option-Critic 与特征选项", accent: P.gold, bg: P.goldPale,
              lines: [
                "$c_{\\mathrm{delib}}=0$ 时终止梯度驱动 $V_\\Omega-Q_\\Omega \\ge 0$ 易驱使 $\\beta_\\omega \\to 1$（单步塌缩）",
                "适中审慎代价 $0 < c_{\\mathrm{delib}} < c_{\\mathrm{delib}}^\\star$ 形成承诺死区，恢复多步宏选项",
                "图拉普拉斯 $L=D-W$ 的 Fiedler 向量 $\\mathbf{v}_2$ 无需外部奖励即可零交叉定位门洞瓶颈"
              ]
            }
          ];
          cols.forEach(c => {
            g.appendChild(S.el("rect", {
              x: c.x, y: 170, width: 484, height: 644, rx: 12,
              fill: c.bg, stroke: c.accent, "stroke-opacity": 0.35, "stroke-width": 1.4
            }));
            g.appendChild(S.el("rect", { x: c.x, y: 170, width: 484, height: 8, rx: 4, fill: c.accent }));
            S.richText(g, {
              x: c.x + 22, y: 194, w: 440, h: 34,
              text: c.title, fontSize: 19, weight: 800, color: P.navy
            });
            c.lines.forEach((ln, li) => {
              S.richText(g, {
                x: c.x + 24, y: 256 + li * 88, w: 436, h: 74,
                text: ln, fontSize: 15.2, weight: 600, color: P.ink, lineHeight: 1.48
              });
            });
          });
        },
        questions: [
          {
            type: "choice",
            prompt: "1. 在时间抽象（Options）框架中，一个马尔可夫选项由哪三个要素组成，并在四室迷宫中诱导出何种过程？",
            options: [
              "启动集 $\\mathcal{I}$、内部策略 $\\pi$ 与终止函数 $\\beta$（三元组 $\\langle \\mathcal{I}, \\pi, \\beta \\rangle$），在原 MDP 上诱导出半马尔可夫决策过程（SMDP）",
              "观测函数 $O$、隐藏状态空间 $\\mathcal{S}$ 与信念分布 $b$，诱导出部分可观测马尔可夫决策过程（POMDP）",
              "累积量 $c$、延续函数 $\\Gamma(s)$ 与行为策略 $b(a\\mid s)$，诱导出离线策略评估过程",
              "平均奖励率 $r(\\pi)$、差分价值 $h(s)$ 与锚点状态 $s_0$，诱导出单步遍历链"
            ],
            answer: 0,
            explain: "马尔可夫选项三元组 $\\omega = \\langle \\mathcal{I}, \\pi, \\beta \\rangle$ 分别定义何时允许启动（$\\mathcal{I}$）、执行期间如何选取原始动作（$\\pi$）与到达新状态后以何概率交回高层控制（$\\beta$），其随机持时 $\\tau \\ge 1$ 严格诱导出半马尔可夫决策过程（SMDP）。"
          },
          {
            type: "choice",
            prompt: "2. 关于选项中断机制与离策略选项内学习（Intra-Option Learning），下列哪一项表述完全准确？",
            options: [
              "主动中断必须永久改写选项自身的固有终止函数 $\\beta_\\omega$，且选项内学习只能更新当前正在执行的唯一选项",
              "主动中断是高层调度规则：在 $Q(s,\\omega_2)>U(s,\\omega_1)$ 时提前切换而不修改固有 $\\beta_\\omega$；离策略选项内学习可用单条原始转移 $(S_t,A_t,R_{t+1},S_{t+1})$ 同步更新所有满足 $\\pi_\\omega(A_t\\mid S_t)>0$ 的一致选项",
              "选项内学习必须等待选项自然终止后才能利用整条轨迹做一次更新",
              "允许中途中断会导致折扣价值函数 $v_{\\mu'}(s)$ 在某些状态严格低于原策略 $v_\\mu(s)$"
            ],
            answer: 1,
            explain: "由选项中断改进定理，$Q(s,\\omega_2)>U(s,\\omega_1)$ 时主动中断在保持固有 $\\beta_\\omega$ 不变的前提下逐点提升价值；离策略选项内学习则打破「终止后才更新」的限制，将一步原始转移同时广播给全部一致选项。"
          },
          {
            type: "choice",
            prompt: "3. 在 Option-Critic 与无监督特征选项发现中，为何需要正审慎代价 $c_{\\mathrm{delib}}>0$，以及图拉普拉斯 $L=D-W$ 的 Fiedler 向量 $\\mathbf{v}_2$ 起什么作用？",
            options: [
              "当 $c_{\\mathrm{delib}}=0$ 时终止梯度易驱使 $\\beta_\\omega(s)\\to 1$ 导致选项塌缩为单步原始动作，正 $c_{\\mathrm{delib}}$ 提供承诺死区维持多步宏持时；Fiedler 向量 $\\mathbf{v}_2$（第二小特征向量）极小化平滑能量，无需外部奖励即可在零交叉处自动定位门洞瓶颈",
              "当 $c_{\\mathrm{delib}}=0$ 时 $\\beta_\\omega(s)\\to 0$ 永不终止；Fiedler 向量是 $L=D-W$ 对应最小特征值 $\\lambda_1=0$ 的全常数向量",
              "审慎代价 $c_{\\mathrm{delib}}$ 越大选项持时越短；Fiedler 向量必须依赖外部稀疏奖励才能计算",
              "Option-Critic 与图拉普拉斯均要求状态图不包含任何桥边或门洞"
            ],
            answer: 0,
            explain: "零代价下 $g_0=V_\\Omega-Q_\\Omega\\ge 0$ 缺乏压低 $\\beta_\\omega$ 的负向驱动力，易引发单步塌缩；适中 $c_{\\mathrm{delib}}>0$ 过滤微弱优势噪声以维持宏选项。图拉普拉斯的平凡向量 $\\mathbf{v}_1$ 恒定无信息，第二小特征向量 $\\mathbf{v}_2$（Fiedler 向量）将最小非平凡势差集中到连通最窄的门洞桥边上。"
          }
        ]
      }
    ]
  });
})();
