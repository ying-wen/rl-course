/* ==========================================================================
   第 19 章：通用价值函数 GVF 与 Horde 预测知识网络 (v2.1 分步引导与离线 KaTeX 版)
   4 节拍交互式矢量动画 · 严格对齐 Slides v2.1 Academic Blue 视觉语言
   核心主题：GVF 三元组 <π, c, γ(s)> · Horde 并行离策略 · 多步压缩 · φ-闭合与 19T08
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
      wBox = Math.max(68, est + 26);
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

  /* 精确 3x3 线性方程组求解 (A x = b) */
  function solve3x3(A, b) {
    const M = [
      [A[0][0], A[0][1], A[0][2], b[0]],
      [A[1][0], A[1][1], A[1][2], b[1]],
      [A[2][0], A[2][1], A[2][2], b[2]]
    ];
    for (let i = 0; i < 3; i++) {
      let piv = i;
      for (let r = i + 1; r < 3; r++) {
        if (Math.abs(M[r][i]) > Math.abs(M[piv][i])) piv = r;
      }
      if (piv !== i) {
        const tmp = M[i];
        M[i] = M[piv];
        M[piv] = tmp;
      }
      const d = Math.abs(M[i][i]) < 1e-9 ? 1e-9 : M[i][i];
      for (let c = i; c < 4; c++) M[i][c] /= d;
      for (let r = 0; r < 3; r++) {
        if (r === i) continue;
        const f = M[r][i];
        for (let c = i; c < 4; c++) M[r][c] -= f * M[i][c];
      }
    }
    return [M[0][3], M[1][3], M[2][3]];
  }

  /* 确定性轻量伪随机数生成器 (Mulberry32) */
  function makeRng(seed) {
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) >>> 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  /* ========================================================================
     核心数学引擎 1：节拍 1 一维走廊传感器流与三路 Horde GVF 守护进程
     走廊状态 s_0 (充电桩) .. s_6 (障碍墙)，热源靠近 s_4, s_5
     ======================================================================== */
  const CORRIDOR_N = 7;
  const TEMP_PROFILE = [0.16, 0.24, 0.36, 0.56, 0.86, 0.94, 0.72]; // 归一化传感温度
  // 行为策略巡航路径（循环轨迹，展示单条共享行为流同时覆盖充电桩、热区与障碍墙）
  const PATROL_PATH = [1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1, 0];

  function buildBeat1Demons() {
    // 1. 障碍碰撞预测：π_fwd (右行至 s_6)，c_1 = I(bump at s_6)，γ_1 = 0.80 (撞墙当步结束)
    const vBump = [];
    const gBump = [];
    const cBump = [];
    for (let s = 0; s < CORRIDOR_N; s++) {
      gBump.push(s === 6 ? 0.0 : 0.80);
      cBump.push(s === 6 ? 1.0 : 0.0);
      vBump.push(s === 6 ? 1.0 : Math.pow(0.80, 6 - s));
    }

    // 2. 充电桩步数预期：π_chg (左行回 s_0)，c_2 = 1，γ_2(s_0)=0 其余为 1（事件终止型）
    const vCharge = [];
    const gCharge = [];
    const cCharge = [];
    for (let s = 0; s < CORRIDOR_N; s++) {
      gCharge.push(s === 0 ? 0.0 : 1.0);
      cCharge.push(s === 0 ? 0.0 : 1.0);
      vCharge.push(s); // s_k 需 k 步到达 s_0；s_0 已在充电桩为 0
    }

    // 3. 温度阈值告警：π_cool (左移降温，s_0 维持)，c_3 = temp_t，γ_3 = 0.90
    // 精确解：v(0) = temp[0] / (1 - 0.90), v(s) = temp[s] + 0.90 * v(s-1)
    const vTemp = new Array(CORRIDOR_N).fill(0);
    const gTemp = new Array(CORRIDOR_N).fill(0.90);
    const cTemp = TEMP_PROFILE.slice();
    vTemp[0] = cTemp[0] / (1 - 0.90);
    for (let s = 1; s < CORRIDOR_N; s++) {
      vTemp[s] = cTemp[s] + 0.90 * vTemp[s - 1];
    }
    // 归一化显示刻度（最大约 4.65）
    const vTempMax = Math.max(...vTemp);

    return {
      bump: {
        id: "bump",
        idx: 0,
        name: "障碍碰撞预测",
        shortLabel: "碰撞预警",
        piTex: "\\pi_{\\mathrm{fwd}}\\text{（持续右行）}",
        cTex: "c_1 = \\mathbb{I}(\\text{碰撞})",
        gTex: "\\gamma_1(s) = 0.80\\;(\\text{触墙归 }0)",
        vTex: "v^{(1)}",
        deltaTex: "\\delta_t^{(1)}",
        values: vBump,
        gammas: gBump,
        cumuls: cBump,
        maxVal: 1.0,
        unit: "",
        nextOf: s => Math.min(6, s + 1),
        semDesc: "越逼近右侧障碍墙，折扣碰撞期望指数升高"
      },
      charge: {
        id: "charge",
        idx: 1,
        name: "充电桩步数预期",
        shortLabel: "充电步数",
        piTex: "\\pi_{\\mathrm{chg}}\\text{（折返充电）}",
        cTex: "c_2 = 1\\;(\\text{未到桩每步计 }1)",
        gTex: "\\gamma_2(s_0)=0,\\;\\gamma_2(s)=1\\;(s\\neq s_0)",
        vTex: "v^{(2)}",
        deltaTex: "\\delta_t^{(2)}",
        values: vCharge,
        gammas: gCharge,
        cumuls: cCharge,
        maxVal: 6.0,
        unit: " 步",
        nextOf: s => Math.max(0, s - 1),
        semDesc: "事件终止型 GVF：在桩外不折扣，抵桩即停表"
      },
      temp: {
        id: "temp",
        idx: 2,
        name: "温度阈值告警",
        shortLabel: "温度告警",
        piTex: "\\pi_{\\mathrm{cool}}\\text{（向低温区撤离）}",
        cTex: "c_3 = \\mathrm{temp}_t\\;(\\text{热敏读数})",
        gTex: "\\gamma_3(s) \\equiv 0.90",
        vTex: "v^{(3)}",
        deltaTex: "\\delta_t^{(3)}",
        values: vTemp,
        gammas: gTemp,
        cumuls: cTemp,
        maxVal: vTempMax,
        unit: "",
        nextOf: s => Math.max(0, s - 1),
        semDesc: "热敏传感累积量经折扣汇总，提前预警过热负荷"
      }
    };
  }

  const BEAT1_DEMONS = buildBeat1Demons();
  const DEMON_ORDER = ["bump", "charge", "temp"];

  /* 计算节拍 1 当前转移的实时 TD 误差分解（展示在线估值逼近真值的单步增量） */
  function computeBeat1StepTD(demon, sCurr, sNext, estBias) {
    const vExactCurr = demon.values[sCurr];
    const vExactNext = demon.values[sNext];
    // 轻微在线估计偏差，使单步 TD 误差清晰可见且非恒零
    const vHatCurr = Math.max(0, vExactCurr + estBias * demon.maxVal);
    const vHatNext = Math.max(0, vExactNext + estBias * 0.45 * demon.maxVal);

    let cNext;
    let gNext;
    if (demon.id === "bump") {
      cNext = sNext === 6 ? 1.0 : 0.0;
      gNext = sNext === 6 ? 0.0 : 0.80;
    } else if (demon.id === "charge") {
      cNext = sCurr === 0 ? 0.0 : 1.0;
      gNext = sNext === 0 ? 0.0 : 1.0;
    } else {
      cNext = TEMP_PROFILE[sNext];
      gNext = 0.90;
    }
    const target = cNext + gNext * vHatNext;
    const delta = target - vHatCurr;
    return { vHatCurr, vHatNext, cNext, gNext, target, delta, vExactCurr };
  }

  /* ========================================================================
     核心数学引擎 2：节拍 2 三态链多步压缩与离策略 Horde 并行步进
     链：s_1 -> s_2 -> s_3 -> s_1，γ(s_1)=1.0, γ(s_2)=1.0, γ(s_3)=γ_exit < 1
     M = Γ P 满足 ||M^1||_∞ = ||M^2||_∞ = 1.00，||M^k||_∞ = γ_exit^{floor(k/3)}
     ======================================================================== */
  const HORDE_B_FWD = 0.65; // 共享行为策略 b(fwd) = 0.65, b(stay) = 0.35

  function computeChainContraction(gExit) {
    const ge = clampVal(gExit, 0.0, 0.95);
    const rho = Math.pow(ge, 1 / 3);
    const norms = [];
    for (let k = 1; k <= 8; k++) {
      const pwr = Math.floor(k / 3);
      const val = pwr === 0 ? 1.0 : Math.pow(ge, pwr);
      norms.push({ k, val, rhoPow: Math.pow(rho, k) });
    }
    const denom = Math.max(0.02, 1 - ge);
    const vExact = [
      3 / denom,
      (2 + ge) / denom,
      (1 + 2 * ge) / denom
    ];
    return { ge, rho, norms, vExact };
  }

  function computeHordeTargets(gExit) {
    const ge = clampVal(gExit, 0.0, 0.95);
    // 3 个离策略守护进程，各自独立目标策略 π^(i)、累积量 c^(i) 与延续函数 γ^(i)(s)
    // 每个状态动作：fwd (0 -> 1 -> 2 -> 0) 与 stay (s -> s)
    const specs = [
      {
        id: "d1",
        name: "守护 1（链步进）",
        shortTex: "\\pi^{(1)}",
        piFwd: 1.00,
        cumul: [1.0, 1.0, 1.0],
        gammas: [1.0, 1.0, ge],
        colorKey: "brand"
      },
      {
        id: "d2",
        name: "守护 2（达 $s_3$ 预警）",
        shortTex: "\\pi^{(2)}",
        piFwd: 0.72,
        cumul: [0.0, 0.0, 1.0],
        gammas: [0.75, 0.75, 0.75],
        colorKey: "teal"
      },
      {
        id: "d3",
        name: "守护 3（驻留偏置）",
        shortTex: "\\pi^{(3)}",
        piFwd: 0.40,
        cumul: [0.6, 0.4, 0.8],
        gammas: [0.60, 0.60, 0.60],
        colorKey: "gold"
      }
    ];

    return specs.map(sp => {
      const pf = sp.piFwd;
      const ps = 1 - pf;
      // 构造 (I - M) v = c，其中 M[i, j] = γ_i * P_π(j | i)
      const A = [
        [1 - sp.gammas[0] * ps, -sp.gammas[0] * pf, 0],
        [0, 1 - sp.gammas[1] * ps, -sp.gammas[1] * pf],
        [-sp.gammas[2] * pf, 0, 1 - sp.gammas[2] * ps]
      ];
      const vStar = solve3x3(A, sp.cumul);
      return Object.assign({}, sp, { vStar });
    });
  }

  function createHordeSim(params) {
    const gExit = params ? clampVal(params.gExit, 0, 0.95) : 0.40;
    const targets = computeHordeTargets(gExit);
    const vHat = [
      [0, 0, 0],
      [0, 0, 0],
      [0, 0, 0]
    ];
    const err0 = targets.map((tg, i) =>
      Math.max(
        Math.abs(vHat[i][0] - tg.vStar[0]),
        Math.abs(vHat[i][1] - tg.vStar[1]),
        Math.abs(vHat[i][2] - tg.vStar[2])
      )
    );
    return {
      rng: makeRng(19042026),
      stepCount: 0,
      state: 0,
      lastTransition: { s: 0, act: "fwd", sp: 1, rhos: [1 / HORDE_B_FWD, 0.72 / HORDE_B_FWD, 0.40 / HORDE_B_FWD], deltas: [0, 0, 0] },
      vHat,
      errHist: [
        [[0, err0[0]]],
        [[0, err0[1]]],
        [[0, err0[2]]]
      ],
      stepClock: 0,
      autoAccum: 0,
      userOverride: false,
      lastFocus: "fail1"
    };
  }

  function stepHordeOnce(sim, params) {
    const gExit = clampVal(params.gExit, 0, 0.95);
    const alpha = clampVal(params.alpha, 0.04, 0.25);
    const targets = computeHordeTargets(gExit);
    const s = sim.state;
    const u = sim.rng();
    const isFwd = u < HORDE_B_FWD;
    const act = isFwd ? "fwd" : "stay";
    const sp = isFwd ? (s + 1) % 3 : s;
    const bProb = isFwd ? HORDE_B_FWD : (1 - HORDE_B_FWD);

    const rhos = [];
    const deltas = [];
    for (let i = 0; i < 3; i++) {
      const tg = targets[i];
      const piProb = isFwd ? tg.piFwd : (1 - tg.piFwd);
      const rho = piProb / bProb;
      const c = tg.cumul[s];
      const gm = tg.gammas[s];
      const delta = c + gm * sim.vHat[i][sp] - sim.vHat[i][s];
      // 稳定离策略步进（抑制单步极端过冲）
      const effStep = Math.min(0.65, alpha * rho);
      sim.vHat[i][s] += effStep * delta;
      rhos.push(rho);
      deltas.push(delta);
    }

    sim.stepCount += 1;
    sim.state = sp;
    sim.lastTransition = { s, act, sp, rhos, deltas };

    for (let i = 0; i < 3; i++) {
      const tg = targets[i];
      const err = Math.max(
        Math.abs(sim.vHat[i][0] - tg.vStar[0]),
        Math.abs(sim.vHat[i][1] - tg.vStar[1]),
        Math.abs(sim.vHat[i][2] - tg.vStar[2])
      );
      sim.errHist[i].push([sim.stepCount, err]);
      if (sim.errHist[i].length > 90) {
        sim.errHist[i].shift();
      }
    }
  }

  /* ========================================================================
     核心数学引擎 3：节拍 3 φ-闭合状态抽象与 19T08 共线冗余反例
     ======================================================================== */
  function computeAbstractionMath(mode) {
    const isClosed = mode !== "broken";
    // 微状态 s1, s2 -> 抽象态 zA；s3, s4 -> 抽象态 zB (终点 γ=0, c=2.0)
    const v3 = 2.00;
    const v4 = 2.00;
    const vZB = 2.00;

    if (isClosed) {
      // s1: c=1.0, 0.60->s3, 0.20->s4 (sum to zB = 0.80), γ=0.80 => P^Γ(zB|s1)=0.64
      // s2: c=1.0, 0.30->s3, 0.50->s4 (sum to zB = 0.80), γ=0.80 => P^Γ(zB|s2)=0.64
      const v1 = 1.00 + 0.64 * vZB; // 2.28
      const v2 = 1.00 + 0.64 * vZB; // 2.28
      const vZA = 2.28;
      return {
        isClosed: true,
        c1: 1.00, c2: 1.00,
        p1to3: 0.60, p1to4: 0.20, p1SumB: 0.80, pg1B: 0.64, pg1A: 0.00,
        p2to3: 0.30, p2to4: 0.50, p2SumB: 0.80, pg2B: 0.64, pg2A: 0.00,
        v1, v2, v3, v4, vZA, vZB,
        epsLocal: 0.000,
        epsGlobal: 0.000
      };
    } else {
      // 破缺抽象：s2 累积量升至 1.60，且仅 0.40 去 zB，0.40 自环留在 zA（γ=0.80）
      // s1: v1 = 1.00 + 0.64 * 2.00 = 2.28
      // s2: v2 = 1.60 + 0.32 * 2.00 + 0.32 * v2 => 0.68 v2 = 2.24 => v2 = 3.2941
      // 聚合 zA (等权平均): c_bar = 1.30, pgA = 0.16, pgB = 0.48 => vZA = (1.30 + 0.96)/0.84 = 2.6905
      const v1 = 1.00 + 0.64 * vZB;
      const v2 = (1.60 + 0.32 * vZB) / (1 - 0.32);
      const vZA = (1.30 + 0.48 * vZB) / (1 - 0.16);
      const epsLocal = Math.abs(1.60 - 1.00) + Math.abs(0.64 - 0.32) * vZB;
      const epsGlobal = Math.max(Math.abs(vZA - v1), Math.abs(vZA - v2));
      return {
        isClosed: false,
        c1: 1.00, c2: 1.60,
        p1to3: 0.60, p1to4: 0.20, p1SumB: 0.80, pg1B: 0.64, pg1A: 0.00,
        p2to3: 0.20, p2to4: 0.20, p2SumB: 0.40, pg2B: 0.32, pg2A: 0.32,
        v1, v2, v3, v4, vZA, vZB,
        epsLocal,
        epsGlobal
      };
    }
  }

  function compute19T08Math(thetaDeg) {
    const th = clampVal(thetaDeg, 0, 90);
    const rad = (th * Math.PI) / 180;
    const cosT = Math.cos(rad);
    const sinT = Math.sin(rad);
    const isCollinear = th < 0.5;
    // 2x2 降维测量矩阵 G(θ) = [[1, 0], [cos θ, sin θ]]（配合归一化 1^T p = 1）
    // 奇异值：sqrt(1 + cos θ) 与 sqrt(1 - cos θ)，精确条件数 κ(G) = cot(θ/2)
    const rank = isCollinear ? 1 : 2;
    const kappa = isCollinear ? Infinity : (1 / Math.tan(rad / 2));
    // 两套分布 p=(1/3, 2/3, 0) 与 p'=(1/3, 0, 2/3) 在 v_3(θ) 上的测量差
    const sepY3 = (2 / 3) * sinT;
    // 新任务奖励在 s_2 上的混叠最坏误差（共线时不可识别为 2/3，线性无关时偏置归零）
    const aliasErr = isCollinear ? (2 / 3) : 0.0;
    // TD 测量噪声 σ_TD = 0.03 经逆矩阵放大后的估计不确定度半径
    const noiseAmp = isCollinear ? Infinity : Math.min(9.99, 0.03 * kappa);
    return { th, rad, cosT, sinT, isCollinear, rank, kappa, sepY3, aliasErr, noiseAmp };
  }

  /* ========================================================================
     注册第 19 章交互动画课 (v2.1)
     ======================================================================== */
  window.RLMorph.register({
    id: "ch19",
    num: 19,
    title: "通用价值函数 GVF 与 Horde 预测知识网络",
    subtitle: "从单一稀疏奖励到并行 Horde 预测知识网络，揭示状态依赖延续函数的多步压缩机制、φ-闭合状态抽象证明与 19T08 共线冗余反例。",
    takeaway: "通用价值函数以目标策略、广义累积量与状态依赖延续三元组统一表达任意多步条件预测；Horde 架构利用单条行为经验流离策略并行更新多个预测头。即使非终态局部不折扣，只要多步谱半径严格小于 1 仍保证广义 Bellman 方程存在唯一解；自主构建预测库须保持特征抽象的 φ-闭合与测量矩阵线性无关，避免 19T08 共线冗余陷阱。",
    tags: ["GVF 三元组", "Horde 并行网络", "状态依赖延续", "多步压缩", "φ-闭合与 19T08"],
    footer: "第 19 章 · 通用价值函数 GVF 与 Horde 预测知识网络（对齐课程教材第 19 章记号与定理）",

    beats: [
      /* ====================================================================
         节拍 1（概念）：从单一稀疏奖励到并行 Horde 通用价值函数网络
         ==================================================================== */
      {
        tag: "概念",
        shortTitle: "GVF 与 Horde 预测网",
        title: "从单一稀疏奖励到并行 Horde 通用价值函数网络",
        core: "单条行为经验流并行驱动多路 $\\mathrm{GVF}=\\langle\\pi, c, \\gamma(s)\\rangle$，将稀疏奖励转化为稠密预测知识",
        caption: "依次观察稀疏主奖励的静默区间、单条走廊经验流同步驱动三路 GVF 守护进程、以及选定守护进程的三元组与实时 TD 误差分解。",
        steps: [
          {
            short: "稀疏主奖励与稠密传感流对照",
            focus: "sparse",
            duration: 7.0,
            caption: "机器人沿走廊巡航：主奖励 $R_{t+1}$ 仅在抵达充电桩 $s_0$ 时给出 $+1$，其余步全为 $0$；而同一条经验流 $(S_t, A_t, O_{t+1})$ 每步都携带碰撞距离、回桩步数与温度读数。",
            onEnter(sim, params) {
              sim.stepClock = 0;
              sim.userOverride = false;
              sim.lastFocus = "sparse";
              params.demon = "bump";
              syncDockToggle(0, 0);
            }
          },
          {
            short: "单条经验流并行驱动三路 Horde",
            focus: "parallel",
            duration: 7.2,
            caption: "Horde 将同一条行为经验流并发广播给三路 GVF 守护进程：障碍碰撞预警、充电桩步数预期与温度阈值告警同步更新各自表头，无需为每个问题单独跑环境。",
            onEnter(sim) {
              sim.stepClock = 0;
              sim.userOverride = false;
              sim.lastFocus = "parallel";
            }
          },
          {
            short: "解构三元组 $\\langle\\pi, c, \\gamma(s)\\rangle$ 与实时 $\\delta_t$",
            focus: "tuple",
            duration: 7.0,
            caption: "切换至「充电桩步数预期」：聚焦右侧延续曲线 $\\gamma_2(s)$，在桩外保持 $1$、抵桩 $s_0$ 瞬间归 $0$ 停表；每一步转移都产生非零 TD 误差 $\\delta_t^{(2)}$ 持续校准预测。",
            onEnter(sim, params) {
              sim.stepClock = 0;
              sim.userOverride = false;
              sim.lastFocus = "tuple";
              params.demon = "charge";
              syncDockToggle(0, 1);
            }
          },
          {
            short: "自由拖动机器人与切换守护进程",
            focus: "free",
            duration: 6.8,
            caption: "自由探索模式：沿走廊直接拖动机器人手柄或点击任意格子，并点击左侧三张 Horde 守护进程卡片，观察三元组、$\\gamma(s)$ 曲线与 $\\delta_t^{(i)}$ 实时联动。",
            onEnter(sim) {
              sim.stepClock = 0;
              sim.userOverride = true;
              sim.lastFocus = "free";
            }
          }
        ],
        controls: [
          {
            id: "demon",
            type: "toggle",
            label: "选定守护进程",
            options: [
              { value: "bump", label: "① 碰撞预警" },
              { value: "charge", label: "② 充电步数" },
              { value: "temp", label: "③ 温度告警" }
            ],
            default: "bump"
          },
          {
            id: "pos",
            type: "slider",
            label: "走廊状态 $S_t$",
            min: 0, max: 6, step: 1, default: 3,
            format: v => "s" + Math.round(v)
          },
          {
            id: "stepStream",
            type: "button",
            label: "推进一步经验流",
            tone: "teal",
            onClick: (p, sim, h) => {
              if (sim) {
                sim.userOverride = true;
                sim.patrolIdx = (sim.patrolIdx + 1) % PATROL_PATH.length;
                const nextS = PATROL_PATH[sim.patrolIdx];
                sim.prevPos = sim.curPos;
                sim.curPos = nextS;
                sim.dispPos = nextS;
                sim.estBias *= 0.86;
                if (Math.abs(sim.estBias) < 0.035) sim.estBias = -0.14;
                p.pos = nextS;
                syncDockSlider(0, nextS, "s" + nextS);
              }
              h.rerender();
            }
          }
        ],
        sim: {
          init(params) {
            const p0 = params ? clampVal(Math.round(params.pos), 0, 6) : 3;
            return {
              patrolIdx: 2,
              prevPos: Math.max(0, p0 - 1),
              curPos: p0,
              dispPos: p0,
              stepClock: 0,
              moveAccum: 0,
              pulsePhase: 0,
              estBias: -0.14,
              userOverride: false,
              lastFocus: "sparse"
            };
          },
          step(sim, dt, params, stepInfo) {
            if (!sim) return;
            const safeDt = Math.min(0.06, Math.max(0.001, dt));
            const focus = (stepInfo && stepInfo.stepFocus) || sim.lastFocus || "free";
            sim.stepClock += safeDt;
            sim.pulsePhase = (sim.pulsePhase + safeDt * 0.42) % 1;

            if (!sim.userOverride) {
              sim.moveAccum += safeDt;
              const cadence = focus === "sparse" ? 1.05 : 1.15;
              if (sim.moveAccum >= cadence) {
                sim.moveAccum -= cadence;
                sim.patrolIdx = (sim.patrolIdx + 1) % PATROL_PATH.length;
                sim.prevPos = sim.curPos;
                sim.curPos = PATROL_PATH[sim.patrolIdx];
                params.pos = sim.curPos;
                syncDockSlider(0, sim.curPos, "s" + sim.curPos);
                sim.estBias = -0.12 - 0.05 * Math.sin(sim.patrolIdx * 0.9);
              }
              if (focus === "parallel") {
                const cyc = Math.floor(sim.stepClock / 2.35) % 3;
                const want = DEMON_ORDER[cyc];
                if (params.demon !== want) {
                  params.demon = want;
                  syncDockToggle(0, cyc);
                }
              }
            }
            sim.dispPos += (sim.curPos - sim.dispPos) * Math.min(1, safeDt * 6.5);
          },
          onParamChange(sim, key, params) {
            if (!sim) return;
            if (key === "pos") {
              sim.userOverride = true;
              const nextS = clampVal(Math.round(params.pos), 0, 6);
              sim.prevPos = sim.curPos;
              sim.curPos = nextS;
              sim.dispPos = nextS;
            } else if (key === "demon") {
              sim.userOverride = true;
            }
          }
        },
        render(g, progress, params, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const isThumb = !!ctx.isThumbnail;
          const sim = ctx.sim || { prevPos: 2, curPos: 3, dispPos: 3, pulsePhase: 0.4, estBias: -0.14 };
          const stepFocus = isThumb ? "free" : (ctx.stepFocus || "free");
          const hKey = ctx.hoverKey || null;

          const curS = clampVal(Math.round(params.pos), 0, 6);
          const dispS = isThumb ? 3.0 : clampVal(sim.dispPos, 0, 6);
          const activeKey = BEAT1_DEMONS[params.demon] ? params.demon : "bump";
          const activeDemon = BEAT1_DEMONS[activeKey];

          const isSparse = stepFocus === "sparse";
          const isParallel = stepFocus === "parallel";
          const isTuple = stepFocus === "tuple";

          const leftOp = isTuple ? 0.56 : 1.0;
          const rightOp = isSparse ? 0.48 : (isParallel ? 0.68 : 1.0);

          const DEMON_COLORS = {
            bump:   { col: P.red,   bg: P.redPale,  arr: "arr-red" },
            charge: { col: P.teal,  bg: P.tealPale, arr: "arr-teal" },
            temp:   { col: P.gold,  bg: P.goldPale, arr: "arr-gold" }
          };
          const actStyle = DEMON_COLORS[activeKey];

          /* ---------- 左侧舞台：一维走廊传感流 + 三路可点击 Horde 守护进程 ---------- */
          const lg = S.el("g", { opacity: leftOp });
          g.appendChild(lg);

          S.richText(lg, {
            x: 56, y: 154, w: 460, h: 32,
            text: "共享行为经验流：一维机器人走廊 $(S_t, A_t, O_{t+1})$",
            fontSize: 18, weight: 800, color: P.navy
          });
          mathPill(lg, S, {
            x: 822, y: 170, w: 236, h: 28, anchor: "end",
            text: "拖动机器人或点击格子移动",
            color: P.brand, bg: P.pale, fontSize: 12.5
          });

          // 走廊外框容器 (x: 56..822, y: 196..412)
          lg.appendChild(S.el("rect", {
            x: 56, y: 196, width: 766, height: 216, rx: 12,
            fill: P.white, stroke: isSparse ? P.brand : "#CBD5E1",
            "stroke-width": isSparse ? 1.8 : 1.25
          }));

          // 7 格一维走廊 (x: 82..796, 每格 102px)
          const corX = 82, corY = 216, cellW = 102, cellH = 110;
          for (let s = 0; s < CORRIDOR_N; s++) {
            const cx = corX + s * cellW;
            const isCur = s === curS;
            const isChg = s === 0;
            const isWall = s === 6;
            const heat = TEMP_PROFILE[s];

            let fill = P.white;
            let stroke = "#CBD5E1";
            if (isChg) {
              fill = P.tealPale;
              stroke = P.teal;
            } else if (isWall) {
              fill = P.redPale;
              stroke = P.red;
            } else if (heat > 0.5) {
              const a = (0.06 + (heat - 0.45) * 0.28).toFixed(2);
              fill = `rgba(217,119,6,${a})`;
              stroke = "#E2E8F0";
            }
            if (isCur) stroke = P.brand;

            const tile = S.el("g");
            tile.appendChild(S.el("rect", {
              x: cx + 3, y: corY, width: cellW - 6, height: cellH, rx: 9,
              fill, stroke, "stroke-width": isCur ? 2.6 : 1.25
            }));

            // 状态符号 s_k
            S.mathLabel(tile, {
              x: cx + cellW / 2, y: corY + 18, tex: `s_${s}`,
              size: 14, color: isCur ? P.brand : P.navy, anchor: "middle", w: 48, h: 22
            });

            // 地标标签或温度指示
            if (isChg) {
              tile.appendChild(S.el("text", {
                x: cx + cellW / 2, y: corY + 96, fill: P.teal,
                "font-size": 12.2, "font-weight": 800, "text-anchor": "middle"
              }, "充电桩 (+1)"));
            } else if (isWall) {
              tile.appendChild(S.el("text", {
                x: cx + cellW / 2, y: corY + 96, fill: P.red,
                "font-size": 12.2, "font-weight": 800, "text-anchor": "middle"
              }, "障碍墙"));
            } else {
              const deg = Math.round(20 + heat * 60);
              tile.appendChild(S.el("text", {
                x: cx + cellW / 2, y: corY + 96, fill: heat > 0.7 ? P.gold : P.subtle,
                "font-size": 11.8, "font-weight": 700, "text-anchor": "middle"
              }, `${deg}°C`));
            }

            S.clickable(tile, () => {
              sim.userOverride = true;
              sim.prevPos = curS;
              sim.curPos = s;
              sim.dispPos = s;
              params.pos = s;
              syncDockSlider(0, s, "s" + s);
              if (ctx.rerender) ctx.rerender();
            });
            lg.appendChild(tile);
          }

          // 走廊中心轨道细线
          const railY = corY + 56;
          lg.appendChild(S.el("line", {
            x1: corX + cellW / 2, y1: railY, x2: corX + 6.5 * cellW, y2: railY,
            stroke: "#CBD5E1", "stroke-width": 3, "stroke-linecap": "round"
          }));

          // 平滑滑行的机器人图标与直接可拖动手柄
          const robX = corX + (dispS + 0.5) * cellW;
          const robG = S.el("g");
          // 传感探测扇区（柔和半透明）
          robG.appendChild(S.el("circle", {
            cx: robX, cy: railY, r: 22, fill: "url(#glow-brand)", opacity: 0.7
          }));
          lg.appendChild(robG);

          S.draggable(lg, {
            id: "ch19-b1-robot",
            x: robX, y: railY, r: 14,
            color: P.navy,
            pulse: !isThumb && (stepFocus === "free" || isSparse),
            ctx,
            onDrag(svgX) {
              const frac = clampVal((svgX - (corX + cellW / 2)) / (6 * cellW), 0, 1);
              const snapped = Math.round(frac * 6);
              sim.userOverride = true;
              sim.prevPos = sim.curPos;
              sim.curPos = snapped;
              sim.dispPos = snapped;
              params.pos = snapped;
              syncDockSlider(0, snapped, "s" + snapped);
            }
          });

          // 稀疏主奖励 vs 稠密传感观测对照条 (y: 342..398)
          const atCharger = curS === 0;
          lg.appendChild(S.el("rect", {
            x: 82, y: 342, width: 282, height: 52, rx: 9,
            fill: atCharger ? P.greenPale : "#F8FAFC",
            stroke: atCharger ? P.green : "#CBD5E1", "stroke-width": atCharger ? 1.8 : 1.15
          }));
          S.richText(lg, {
            x: 94, y: 349, w: 258, h: 38,
            text: atCharger
              ? "稀疏主奖励：$R_{t+1} = +1.00$（仅在桩触发）"
              : "稀疏主奖励：$R_{t+1} = 0.00$（无梯度信号）",
            fontSize: 13.2, weight: 700, color: atCharger ? P.green : P.muted, lineHeight: 1.35
          });

          lg.appendChild(S.el("rect", {
            x: 380, y: 342, width: 416, height: 52, rx: 9,
            fill: P.pale, stroke: P.brand, "stroke-opacity": 0.4, "stroke-width": 1.2
          }));
          const degNow = Math.round(20 + TEMP_PROFILE[curS] * 60);
          S.richText(lg, {
            x: 392, y: 349, w: 392, h: 38,
            text: `同流稠密观测 $O_{t+1}$：距墙 $${6 - curS}$ 格 · 距桩 $${curS}$ 格 · 温度 $${degNow}^\\circ\\mathrm{C}$`,
            fontSize: 13.2, weight: 700, color: P.brand, lineHeight: 1.35
          });

          // 单流分流母线：从当前机器人位置垂直下送至左侧主干，同时横向汇入三张 Horde 守护进程卡
          const srcX = clampVal(robX, 110, 760);
          const srcY = 412;
          const busX = 63;
          const busTopY = 428;
          const cardX = 80;
          const cardW = 742;
          const cardBaseY = 446;
          const cardH = 92;
          const cardGap = 14;
          const busBotY = cardBaseY + 2 * (cardH + cardGap) + cardH / 2;

          // 主分流折线：机器人正下方 -> 左侧总线 -> 三张守护卡中心
          lg.appendChild(S.el("path", {
            d: `M ${srcX.toFixed(1)} ${srcY} L ${srcX.toFixed(1)} ${busTopY} L ${busX} ${busTopY} L ${busX} ${busBotY}`,
            fill: "none", stroke: P.brand, "stroke-width": 2.4, "stroke-linecap": "round", "stroke-linejoin": "round", opacity: 0.72
          }));
          if (!isThumb) {
            const pDown = sim.pulsePhase;
            const pySpine = S.lerp(busTopY, busBotY, pDown);
            lg.appendChild(S.el("circle", {
              cx: busX, cy: pySpine, r: 4.5, fill: P.brand, stroke: P.white, "stroke-width": 1.4
            }));
          }

          DEMON_ORDER.forEach((dk, idx) => {
            const dm = BEAT1_DEMONS[dk];
            const sty = DEMON_COLORS[dk];
            const isSel = dk === activeKey;
            const cy = cardBaseY + idx * (cardH + cardGap);
            const midY = cy + cardH / 2;

            // 横向支线从总线送入每张守护卡
            lg.appendChild(S.el("line", {
              x1: busX, y1: midY, x2: cardX - 2, y2: midY,
              stroke: sty.col, "stroke-width": isSel ? 2.8 : 1.8
            }));
            lg.appendChild(S.el("circle", {
              cx: busX, cy: midY, r: isSel ? 4.2 : 3.2, fill: sty.col
            }));

            // 可点击 Horde 守护进程卡片
            const val = dm.values[curS];
            const frac = clampVal(val / dm.maxVal, 0, 1);
            const cardG = S.el("g");
            cardG.appendChild(S.el("rect", {
              x: cardX, y: cy, width: cardW, height: cardH, rx: 11,
              fill: isSel ? sty.bg : P.white,
              stroke: isSel ? sty.col : "#CBD5E1",
              "stroke-width": isSel ? 2.4 : 1.25
            }));
            cardG.appendChild(S.el("rect", {
              x: cardX, y: cy, width: 7, height: cardH, rx: 3, fill: sty.col
            }));

            // 标题与三元组摘要
            S.richText(cardG, {
              x: cardX + 22, y: cy + 10, w: 296, h: 26,
              text: `守护 ${idx + 1} · ${dm.name}`,
              fontSize: 15.8, weight: 800, color: sty.col
            });
            S.tex(cardG, {
              x: cardX + 22, y: cy + 38, w: 410, h: 24,
              tex: `${dm.cTex},\\quad ${dm.gTex}`,
              fontSize: 12.6, color: P.slate, align: "left"
            });
            S.richText(cardG, {
              x: cardX + 22, y: cy + 64, w: 410, h: 22,
              text: dm.semDesc, fontSize: 12.2, weight: 600, color: P.muted
            });

            // 右侧实时预测仪表条与精确数值读数
            const barX = 524, barY = cy + 50, barW = 276, barH = 18;
            S.tex(cardG, {
              x: 522, y: cy + 12, w: 280, h: 30,
              tex: `${dm.vTex}(s_${curS}) = ${val.toFixed(2)}${dm.unit ? "\\text{" + dm.unit + "}" : ""}`,
              fontSize: 16.5, color: P.navy, align: "right"
            });
            cardG.appendChild(S.el("rect", {
              x: barX, y: barY, width: barW, height: barH, rx: 6,
              fill: "rgba(255,255,255,0.85)", stroke: "#CBD5E1", "stroke-width": 1
            }));
            cardG.appendChild(S.el("rect", {
              x: barX, y: barY, width: Math.max(4, barW * frac), height: barH, rx: 6,
              fill: sty.col
            }));

            S.clickable(cardG, () => {
              sim.userOverride = true;
              params.demon = dk;
              syncDockToggle(0, idx);
              if (ctx.rerender) ctx.rerender();
            });
            lg.appendChild(cardG);
          });

          /* ---------- 中间轻量分隔线 ---------- */
          g.appendChild(S.el("line", {
            x1: 838, y1: 160, x2: 838, y2: 752, stroke: "#E2E8F0", "stroke-width": 1.2
          }));

          /* ---------- 右侧舞台：选定 GVF 三元组解构 + γ(s) 曲线 + 实时 TD 误差 ---------- */
          const rg = S.el("g", { opacity: rightOp });
          g.appendChild(rg);

          S.richText(rg, {
            x: 858, y: 154, w: 440, h: 32,
            text: `GVF 三元组解构：${activeDemon.name}`,
            fontSize: 18, weight: 800, color: P.navy
          });
          mathPill(rg, S, {
            x: 1548, y: 170, w: 210, h: 28, anchor: "end",
            tex: `\\langle\\pi^{(${activeDemon.idx + 1})},\\;c^{(${activeDemon.idx + 1})},\\;\\gamma^{(${activeDemon.idx + 1})}(s)\\rangle`,
            color: actStyle.col, bg: actStyle.bg, fontSize: 13.2
          });

          // 卡片 A：三元组三要素实时面板 (x: 858..1548, y: 196..348)
          const tupleHot = hKey === "pi" || hKey === "cumul" || hKey === "gamma";
          rg.appendChild(S.el("rect", {
            x: 858, y: 196, width: 690, height: 152, rx: 12,
            fill: P.white, stroke: tupleHot ? actStyle.col : "#CBD5E1",
            "stroke-width": tupleHot ? 1.8 : 1.25
          }));

          const sNextTarget = activeDemon.nextOf(curS);
          const tdInfo = computeBeat1StepTD(activeDemon, curS, sNextTarget, sim.estBias);

          const tupleRows = [
            {
              key: "pi", y: 210, tag: "目标策略", col: P.brand, bg: P.pale,
              tex: activeDemon.piTex,
              rightTex: "\\text{同流离策略并行}"
            },
            {
              key: "cumul", y: 256, tag: "累积量信号", col: P.gold, bg: P.goldPale,
              tex: activeDemon.cTex,
              rightTex: `c_{t+1} = ${tdInfo.cNext.toFixed(2)}`
            },
            {
              key: "gamma", y: 302, tag: "延续函数", col: P.teal, bg: P.tealPale,
              tex: activeDemon.gTex,
              rightTex: `\\gamma(s_${sNextTarget}) = ${tdInfo.gNext.toFixed(2)}`
            }
          ];

          tupleRows.forEach(tr => {
            const hit = hKey === tr.key;
            rg.appendChild(S.el("rect", {
              x: 874, y: tr.y, width: 658, height: 36, rx: 8,
              fill: hit ? tr.bg : "#F8FAFC",
              stroke: hit ? tr.col : "#E2E8F0", "stroke-width": hit ? 1.8 : 1
            }));
            mathPill(rg, S, {
              x: 882, y: tr.y + 18, w: 94, h: 24, anchor: "start",
              text: tr.tag, color: tr.col, bg: tr.bg, fontSize: 12
            });
            S.tex(rg, {
              x: 984, y: tr.y + 4, w: 350, h: 28,
              tex: tr.tex, fontSize: 13.6, color: P.navy, align: "left"
            });
            S.tex(rg, {
              x: 1344, y: tr.y + 4, w: 178, h: 28,
              tex: tr.rightTex, fontSize: 13.2, color: tr.col, align: "right"
            });
          });

          // 卡片 B：延续曲线 γ(s) 与 GVF 预测轮廓 v(s) (x: 858..1548, y: 364..574)
          const gHot = hKey === "gamma" || isTuple;
          rg.appendChild(S.el("rect", {
            x: 858, y: 364, width: 690, height: 210, rx: 12,
            fill: P.white, stroke: gHot ? P.teal : "#CBD5E1",
            "stroke-width": gHot ? 1.8 : 1.25
          }));
          S.richText(rg, {
            x: 876, y: 374, w: 400, h: 24,
            text: "状态依赖延续曲线 $\\gamma(s)$（虚线）与预测值 $v(s)/v_{\\max}$（实线）",
            fontSize: 13.2, weight: 700, color: P.navy
          });

          const px = 924, py = 412, pw = 592, ph = 122;
          const sx = s => px + (s / 6) * pw;
          const sy = val => py + ph - clampVal(val, 0, 1.05) * (ph / 1.05);

          // 水平网格线
          [0, 0.5, 1.0].forEach(lv => {
            const yy = sy(lv);
            rg.appendChild(S.el("line", {
              x1: px, y1: yy, x2: px + pw, y2: yy,
              stroke: lv === 0 ? P.slate : "#E2E8F0", "stroke-width": lv === 0 ? 1.5 : 1
            }));
            S.mathLabel(rg, {
              x: px - 10, y: yy, tex: lv.toFixed(1),
              size: 11.8, color: P.subtle, anchor: "end", w: 40, h: 20
            });
          });

          // 垂直状态刻度
          for (let s = 0; s < CORRIDOR_N; s++) {
            const xx = sx(s);
            rg.appendChild(S.el("line", {
              x1: xx, y1: py, x2: xx, y2: py + ph,
              stroke: s === curS ? actStyle.col : "#F1F5F9",
              "stroke-width": s === curS ? 2.0 : 1,
              "stroke-dasharray": s === curS ? "4 3" : undefined
            }));
            S.mathLabel(rg, {
              x: xx, y: py + ph + 16, tex: `s_${s}`,
              size: 12.2, color: s === curS ? actStyle.col : P.muted, anchor: "middle", w: 36, h: 20
            });
          }

          // 绘制 γ(s) 虚线折线
          const gPath = activeDemon.gammas
            .map((gv, s) => `${s === 0 ? "M" : "L"} ${sx(s).toFixed(1)} ${sy(gv).toFixed(1)}`)
            .join(" ");
          rg.appendChild(S.el("path", {
            d: gPath, fill: "none", stroke: P.teal, "stroke-width": 2.6, "stroke-dasharray": "7 4"
          }));
          activeDemon.gammas.forEach((gv, s) => {
            rg.appendChild(S.el("circle", {
              cx: sx(s), cy: sy(gv), r: gv === 0 ? 6 : 4,
              fill: gv === 0 ? P.red : P.teal, stroke: P.white, "stroke-width": 1.6
            }));
          });

          // 绘制归一化 v(s) 实线折线
          const vPath = activeDemon.values
            .map((vv, s) => `${s === 0 ? "M" : "L"} ${sx(s).toFixed(1)} ${sy(vv / activeDemon.maxVal).toFixed(1)}`)
            .join(" ");
          rg.appendChild(S.el("path", {
            d: vPath, fill: "none", stroke: actStyle.col, "stroke-width": 3.0, "stroke-linecap": "round"
          }));
          // 当前位置高亮点
          rg.appendChild(S.el("circle", {
            cx: sx(curS), cy: sy(activeDemon.values[curS] / activeDemon.maxVal), r: 6.5,
            fill: actStyle.col, stroke: P.white, "stroke-width": 2.2
          }));

          // 停表注释（仅在 γ=0 处提示）
          if (activeKey === "charge") {
            mathPill(rg, S, {
              x: sx(0) + 12, y: sy(0.08) - 16, w: 158, h: 24, anchor: "start",
              text: "抵桩停表 $\\gamma_2(s_0)=0$", color: P.red, bg: P.redPale, fontSize: 11.8
            });
          } else if (activeKey === "bump") {
            mathPill(rg, S, {
              x: sx(6) - 12, y: sy(0.08) - 16, w: 156, h: 24, anchor: "end",
              text: "触墙终止 $\\gamma_1(s_6)=0$", color: P.red, bg: P.redPale, fontSize: 11.8
            });
          }

          // 卡片 C：实时单步 TD 误差代入验算 (x: 858..1548, y: 590..752)
          const dHot = hKey === "delta" || hKey === "val";
          rg.appendChild(S.el("rect", {
            x: 858, y: 590, width: 690, height: 162, rx: 12,
            fill: P.mathWhisper, stroke: dHot ? P.brand : "#CBD5E1",
            "stroke-width": dHot ? 2.0 : 1.25
          }));
          S.richText(rg, {
            x: 876, y: 602, w: 650, h: 26,
            text: `实时单步 $\\mathrm{TD}$ 误差代入（转移 $s_${curS} \\to s_${sNextTarget}$）`,
            fontSize: 14.5, weight: 800, color: P.navy
          });
          S.tex(rg, {
            x: 872, y: 636, w: 662, h: 40,
            tex: `${activeDemon.deltaTex} = \\underbrace{${tdInfo.cNext.toFixed(2)}}_{c_{t+1}} + \\underbrace{${tdInfo.gNext.toFixed(2)}}_{\\gamma_{t+1}} \\cdot \\underbrace{${tdInfo.vHatNext.toFixed(2)}}_{\\hat{v}(s_${sNextTarget})} - \\underbrace{${tdInfo.vHatCurr.toFixed(2)}}_{\\hat{v}(s_${curS})} = ${fmtSigned(tdInfo.delta, 2)}`,
            fontSize: 16.5, color: P.navy, align: "center"
          });
          S.richText(rg, {
            x: 876, y: 702, w: 652, h: 40,
            text: atCharger
              ? "此刻主奖励与三路守护进程同时有信号；其余绝大多数走廊步中主奖励恒为 $0$，而三路 $\\delta_t^{(i)}$ 持续提供密集梯度。"
              : "此刻主奖励 $R_{t+1}=0$，但当前守护进程每步生成有效自举目标，使智能体持续积累可检验预测知识。",
            fontSize: 13.0, weight: 600, color: P.slate, lineHeight: 1.4
          });

          /* ---------- 底部联动 KaTeX 公式条 (y: 772..832) ---------- */
          S.linkedEq(g, {
            x: 56, y: 772, w: 1492, h: 60, fontSize: 16.2, ctx,
            tokens: [
              { tex: "\\delta_t^{(i)}", key: "delta", color: P.brand, bg: P.pale, w: 74 },
              { tex: "=", w: 28 },
              { tex: "c_{t+1}^{(i)}", key: "cumul", color: P.gold, bg: P.goldPale, w: 78 },
              { tex: "+", w: 28 },
              { tex: "\\gamma^{(i)}(S_{t+1})", key: "gamma", color: P.teal, bg: P.tealPale, w: 126 },
              { tex: "v^{(i)}(S_{t+1}) - v^{(i)}(S_t)", key: "val", color: P.navy, bg: P.white, w: 248 },
              { tex: ",\\quad q^{(i)} = \\langle \\pi^{(i)},\\; c^{(i)},\\; \\gamma^{(i)}(s) \\rangle", key: "pi", color: actStyle.col, bg: actStyle.bg, w: 344 }
            ]
          });
        }
      },

      /* ====================================================================
         节拍 2（算法）：广义 Bellman 算子多步压缩与离策略 Horde 并行步进
         ==================================================================== */
      {
        tag: "算法",
        shortTitle: "多步压缩与离策略 Horde",
        title: "广义 $\\mathrm{Bellman}$ 算子多步压缩与离策略 Horde 并行步进",
        core: "局部 $\\gamma(s)=1$ 时单步范数虽为 $1$，只要 $\\rho(\\Gamma P)<1$ 则多步范数严格压缩并驱动 Horde 并行收敛",
        caption: "拖动三态链上的出口延续手柄 $\\gamma_{\\mathrm{exit}}$，观察 $k=1,2$ 不压缩但 $k \\ge 3$ 阶跃下降，并在右侧同步观察单条行为流如何驱动三路离策略 Horde 并行收敛。",
        steps: [
          {
            short: "局部 $\\gamma(s)=1$ 令单步范数不压缩",
            focus: "fail1",
            duration: 7.0,
            caption: "在三态链上置 $\\gamma(s_1)=1.0,\\;\\gamma(s_2)=1.0,\\;\\gamma(s_3)=0.0$：矩阵 $\\Gamma P$ 前两行之和均为 $1$，故 $k=1,2$ 时无穷范数 $\\|(\\Gamma P)^k\\|_\\infty = 1.00$，单步算子并不压缩。",
            onEnter(sim, params) {
              sim.stepClock = 0;
              sim.userOverride = false;
              sim.lastFocus = "fail1";
              params.gExit = 0.00;
              syncDockSlider(0, 0.00, "0.00");
            }
          },
          {
            short: "$k \\ge 3$ 多步阶跃压缩与谱半径 $\\rho < 1$",
            focus: "drop3",
            duration: 7.2,
            caption: "平滑调节 $\\gamma_{\\mathrm{exit}} \\in [0, 0.55]$：一旦步数达到 $k=3$，所有路径均经过出口 $s_3$，范数瞬间跌至 $\\|(\\Gamma P)^3\\|_\\infty = \\gamma_{\\mathrm{exit}} < 1$，并沿谱半径包络 $\\rho^k = \\gamma_{\\mathrm{exit}}^{k/3}$ 几何衰减。",
            onEnter(sim, params) {
              sim.stepClock = 0;
              sim.userOverride = false;
              sim.lastFocus = "drop3";
              params.gExit = 0.45;
              syncDockSlider(0, 0.45, "0.45");
            }
          },
          {
            short: "离策略 Horde 单流并行步进收敛",
            focus: "horde",
            duration: 7.2,
            caption: "聚焦右侧离策略 Horde 步进器：单一行为策略 $b$ 不断产出转移，三路目标策略各按重要性比 $\\rho_t^{(i)} = \\pi^{(i)}/b$ 独立纠偏，三条收敛误差曲线同步逼近精确不动点。",
            onEnter(sim) {
              sim.stepClock = 0;
              sim.userOverride = false;
              sim.lastFocus = "horde";
            }
          },
          {
            short: "自由拖动 $\\gamma_{\\mathrm{exit}}$ 与步进实验",
            focus: "free",
            duration: 6.8,
            caption: "自由探索模式：直接拖动三态链上的 $\\gamma_{\\mathrm{exit}}$ 手柄改变谱半径（试拉近 $0.95$ 观察收缩变慢），并点击下方步进按钮观测三路离策略误差实时演化。",
            onEnter(sim) {
              sim.stepClock = 0;
              sim.userOverride = true;
              sim.lastFocus = "free";
            }
          }
        ],
        controls: [
          {
            id: "gExit",
            type: "slider",
            label: "出口延续 $\\gamma_{\\mathrm{exit}}$",
            min: 0.00, max: 0.95, step: 0.05, default: 0.40,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "alpha",
            type: "slider",
            label: "步长 $\\alpha$",
            min: 0.04, max: 0.25, step: 0.01, default: 0.12,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "stepOne",
            type: "button",
            label: "单步步进",
            tone: "teal",
            onClick: (p, sim, h) => {
              if (sim) sim.userOverride = true;
              h.step(1);
            }
          },
          {
            id: "stepBatch",
            type: "button",
            label: "快进 20 步",
            tone: "gold",
            onClick: (p, sim, h) => {
              if (sim) sim.userOverride = true;
              h.step(20);
            }
          },
          {
            id: "resetHorde",
            type: "button",
            label: "重置 Horde",
            onClick: (p, sim, h) => {
              h.reset();
            }
          }
        ],
        sim: {
          init(params) {
            return createHordeSim(params);
          },
          stepOnce(sim, params) {
            if (!sim) return;
            stepHordeOnce(sim, params);
          },
          runBatch(sim, n, params) {
            if (!sim) return;
            for (let k = 0; k < n; k++) stepHordeOnce(sim, params);
          },
          step(sim, dt, params, stepInfo) {
            if (!sim) return;
            const safeDt = Math.min(0.06, Math.max(0.001, dt));
            const focus = (stepInfo && stepInfo.stepFocus) || sim.lastFocus || "free";
            sim.stepClock += safeDt;

            if (!sim.userOverride && focus === "drop3") {
              const u = clampVal(sim.stepClock / 3.4, 0, 1);
              const ease = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
              const val = Math.round((0.00 + 0.55 * ease) * 20) / 20;
              if (Math.abs(params.gExit - val) > 0.009) {
                params.gExit = val;
                syncDockSlider(0, val, val.toFixed(2));
              }
            }

            // 平静推进右侧 Horde 离策略步进器（step 3 稍快便于直观看到收敛）
            const rate = focus === "horde" ? 0.24 : 0.45;
            sim.autoAccum += safeDt;
            if (sim.autoAccum >= rate && sim.stepCount < 85) {
              sim.autoAccum -= rate;
              stepHordeOnce(sim, params);
            }
          },
          onParamChange(sim, key) {
            if (!sim) return;
            if (key === "gExit") {
              sim.userOverride = true;
            }
          }
        },
        render(g, progress, params, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const isThumb = !!ctx.isThumbnail;
          let sim = ctx.sim;
          if (!sim || isThumb) {
            sim = createHordeSim(params);
            for (let k = 0; k < 42; k++) stepHordeOnce(sim, params);
          }
          const stepFocus = isThumb ? "free" : (ctx.stepFocus || "free");
          const hKey = ctx.hoverKey || null;

          const gExit = clampVal(params.gExit, 0.00, 0.95);
          const chain = computeChainContraction(gExit);
          const targets = computeHordeTargets(gExit);

          const isFail1 = stepFocus === "fail1";
          const isDrop3 = stepFocus === "drop3";
          const isHorde = stepFocus === "horde";

          const leftOp = isHorde ? 0.52 : 1.0;
          const rightOp = (isFail1 || isDrop3) ? 0.54 : 1.0;

          /* ---------- 左侧舞台：三态链 + 可拖动 γ_exit 手柄 + ||(ΓP)^k||_∞ 阶跃柱图 ---------- */
          const lg = S.el("g", { opacity: leftOp });
          g.appendChild(lg);

          S.richText(lg, {
            x: 56, y: 154, w: 460, h: 32,
            text: "三态状态依赖链：$\\gamma(s_1)=\\gamma(s_2)=1,\\;\\gamma(s_3)=\\gamma_{\\mathrm{exit}}$",
            fontSize: 17.6, weight: 800, color: P.navy
          });
          mathPill(lg, S, {
            x: 814, y: 170, w: 222, h: 28, anchor: "end",
            tex: `\\rho(\\Gamma P) = ${chain.rho.toFixed(3)} < 1`,
            color: gExit === 0 ? P.teal : P.brand,
            bg: gExit === 0 ? P.tealPale : P.pale, fontSize: 13
          });

          // 上半区：三态链结构与直接可拖动 γ_exit 滑轨 (x: 56..814, y: 196..414)
          const specHot = hKey === "spec" || isFail1 || isDrop3;
          lg.appendChild(S.el("rect", {
            x: 56, y: 196, width: 758, height: 218, rx: 12,
            fill: P.white, stroke: specHot ? P.brand : "#CBD5E1",
            "stroke-width": specHot ? 1.8 : 1.25
          }));

          const nx = [180, 435, 690];
          const ny = 266;
          // 转移边 s1 -> s2 -> s3
          S.arrow(lg, { x1: nx[0] + 42, y1: ny, x2: nx[1] - 42, y2: ny, color: P.brand, width: 2.8, marker: "arr-brand" });
          S.mathLabel(lg, { x: (nx[0] + nx[1]) / 2, y: ny - 20, tex: "\\gamma(s_1)=1.0", size: 13.5, color: P.red, w: 120, h: 24 });

          S.arrow(lg, { x1: nx[1] + 42, y1: ny, x2: nx[2] - 42, y2: ny, color: P.brand, width: 2.8, marker: "arr-brand" });
          S.mathLabel(lg, { x: (nx[1] + nx[2]) / 2, y: ny - 20, tex: "\\gamma(s_2)=1.0", size: 13.5, color: P.red, w: 120, h: 24 });

          // 出口回边 s3 -> s1（γ_exit = 0 时标示为事件终止）
          const isZero = gExit <= 0.005;
          lg.appendChild(S.el("path", {
            d: `M ${nx[2] - 12} ${ny + 36} Q ${nx[1]} ${ny + 82} ${nx[0] + 12} ${ny + 36}`,
            fill: "none",
            stroke: isZero ? P.teal : P.gold,
            "stroke-width": isZero ? 2.2 : 3.0,
            "stroke-dasharray": isZero ? "6 5" : undefined,
            "marker-end": isZero ? "url(#arr-teal)" : "url(#arr-gold)"
          }));
          mathPill(lg, S, {
            x: nx[1], y: ny + 68, w: 230, h: 25, anchor: "middle",
            text: isZero
              ? "出口终止：$\\gamma_{\\mathrm{exit}}=0.00$（$3$ 步幂零）"
              : `回边延续：$\\gamma_{\\mathrm{exit}} = ${gExit.toFixed(2)}$`,
            color: isZero ? P.teal : P.gold,
            bg: isZero ? P.tealPale : P.goldPale, fontSize: 12.2
          });

          // 三个状态节点
          const stateMeta = [
            { x: nx[0], tex: "s_1", v: chain.vExact[0], col: P.brand, bg: P.pale },
            { x: nx[1], tex: "s_2", v: chain.vExact[1], col: P.brand, bg: P.pale },
            { x: nx[2], tex: "s_3", v: chain.vExact[2], col: isZero ? P.teal : P.gold, bg: isZero ? P.tealPale : P.goldPale }
          ];
          stateMeta.forEach((sm, idx) => {
            const isActiveState = sim.state === idx;
            lg.appendChild(S.el("circle", {
              cx: sm.x, cy: ny, r: 36,
              fill: sm.bg, stroke: isActiveState ? P.navy : sm.col,
              "stroke-width": isActiveState ? 3.2 : 2.2
            }));
            S.tex(lg, { x: sm.x - 30, y: ny - 25, w: 60, h: 24, tex: sm.tex, fontSize: 17, color: P.navy, align: "center" });
            S.tex(lg, { x: sm.x - 36, y: ny + 1, w: 72, h: 22, tex: `v^*=${sm.v.toFixed(1)}`, fontSize: 12, color: sm.col, align: "center" });
          });

          // 直接可拖动 γ_exit 滑轨 (y = 382)
          const trkX = 166, trkW = 520, trkY = 382;
          S.richText(lg, {
            x: 72, y: 370, w: 92, h: 24,
            text: "拖动 $\\gamma_{\\mathrm{exit}}$", fontSize: 13, weight: 800, color: P.gold
          });
          lg.appendChild(S.el("line", {
            x1: trkX, y1: trkY, x2: trkX + trkW, y2: trkY,
            stroke: "#E2E8F0", "stroke-width": 7, "stroke-linecap": "round"
          }));
          const gFrac = clampVal(gExit / 0.95, 0, 1);
          lg.appendChild(S.el("line", {
            x1: trkX, y1: trkY, x2: trkX + gFrac * trkW, y2: trkY,
            stroke: isZero ? P.teal : P.gold, "stroke-width": 7, "stroke-linecap": "round"
          }));
          S.mathLabel(lg, { x: trkX + trkW + 14, y: trkY, tex: gExit.toFixed(2), size: 14, color: P.navy, anchor: "start", w: 54, h: 22 });

          S.draggable(lg, {
            id: "ch19-b2-gexit",
            x: trkX + gFrac * trkW, y: trkY, r: 12,
            color: isZero ? P.teal : P.gold,
            pulse: !isThumb && (stepFocus === "free" || isDrop3),
            ctx,
            onDrag(svgX) {
              const frac = clampVal((svgX - trkX) / trkW, 0, 1);
              const snapped = Math.round((frac * 0.95) * 20) / 20;
              params.gExit = snapped;
              sim.userOverride = true;
              syncDockSlider(0, snapped, snapped.toFixed(2));
            }
          });

          // 下半区：||(ΓP)^k||_∞ 多步阶跃柱状图 + 谱半径包络 ρ^k (x: 56..814, y: 430..752)
          const mHot = hKey === "mstep" || isFail1 || isDrop3;
          lg.appendChild(S.el("rect", {
            x: 56, y: 430, width: 758, height: 322, rx: 12,
            fill: P.white, stroke: mHot ? P.teal : "#CBD5E1",
            "stroke-width": mHot ? 1.8 : 1.25
          }));
          S.richText(lg, {
            x: 74, y: 442, w: 500, h: 26,
            text: "多步无穷范数 $\\|(\\Gamma P)^k\\|_\\infty$（柱）与谱半径包络 $\\rho^k$（虚线）",
            fontSize: 14.5, weight: 800, color: P.navy
          });
          mathPill(lg, S, {
            x: 798, y: 454, w: 176, h: 24, anchor: "end",
            tex: `\\|(\\Gamma P)^3\\|_\\infty = ${gExit.toFixed(2)}`,
            color: P.teal, bg: P.tealPale, fontSize: 12.4
          });

          const bx0 = 114, by0 = 492, bwTot = 674, bhTot = 198;
          const byScale = v => by0 + bhTot - clampVal(v, 0, 1.1) * (bhTot / 1.1);

          // 网格线与 1.00 非压缩警戒线
          [0, 0.25, 0.5, 0.75, 1.0].forEach(lv => {
            const yy = byScale(lv);
            lg.appendChild(S.el("line", {
              x1: bx0, y1: yy, x2: bx0 + bwTot, y2: yy,
              stroke: lv === 1.0 ? P.red : (lv === 0 ? P.slate : "#E2E8F0"),
              "stroke-width": lv === 1.0 ? 1.7 : (lv === 0 ? 1.6 : 1),
              "stroke-dasharray": lv === 1.0 ? "6 4" : undefined
            }));
            S.mathLabel(lg, {
              x: bx0 - 8, y: yy, tex: lv.toFixed(2),
              size: 11.8, color: lv === 1.0 ? P.red : P.subtle, anchor: "end", w: 46, h: 20
            });
          });
          lg.appendChild(S.el("line", {
            x1: bx0, y1: by0, x2: bx0, y2: by0 + bhTot, stroke: P.slate, "stroke-width": 1.6
          }));

          const slotW = bwTot / 8;
          const envPts = [];
          chain.norms.forEach((item, idx) => {
            const bw = 48;
            const cx = bx0 + idx * slotW + slotW / 2;
            const bx = cx - bw / 2;
            const topY = byScale(item.val);
            const hBar = Math.max(3, by0 + bhTot - topY);
            const isStuck = item.k <= 2;
            const col = isStuck ? P.red : (item.k <= 5 ? P.teal : P.brand);

            lg.appendChild(S.el("rect", {
              x: bx, y: topY, width: bw, height: hBar, rx: 6,
              fill: col, opacity: isStuck ? 0.82 : 0.90
            }));
            S.mathLabel(lg, {
              x: cx, y: Math.max(by0 - 10, topY - 12),
              tex: item.val.toFixed(2), size: 12, color: col, anchor: "middle", w: 50, h: 20
            });
            S.mathLabel(lg, {
              x: cx, y: by0 + bhTot + 18,
              tex: `k=${item.k}`, size: 12.6, color: isStuck ? P.red : P.navy, anchor: "middle", w: 44, h: 22
            });
            envPts.push([cx, byScale(item.rhoPow)]);
          });

          // 谱半径包络虚线 ρ^k
          const envD = envPts.map((pt, i) => `${i === 0 ? "M" : "L"} ${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`).join(" ");
          lg.appendChild(S.el("path", {
            d: envD, fill: "none", stroke: P.gold, "stroke-width": 2.6, "stroke-dasharray": "6 4"
          }));
          envPts.forEach(pt => {
            lg.appendChild(S.el("circle", { cx: pt[0], cy: pt[1], r: 3.6, fill: P.gold, stroke: P.white, "stroke-width": 1.2 }));
          });

          // 底部直观注解
          S.richText(lg, {
            x: 74, y: 718, w: 722, h: 26,
            text: "$k=1,2$ 保持 $1.00$（单步不压缩）；自 $k=3$ 起严格低于 $1$，由 $\\mathrm{Banach}$ 多步定理保唯一不动点。",
            fontSize: 13.0, weight: 700, color: P.slate
          });

          /* ---------- 中间轻量分隔线 ---------- */
          g.appendChild(S.el("line", {
            x1: 830, y1: 160, x2: 830, y2: 752, stroke: "#E2E8F0", "stroke-width": 1.2
          }));

          /* ---------- 右侧舞台：离策略 Horde 并行步进器与收敛误差曲线 ---------- */
          const rg = S.el("g", { opacity: rightOp });
          g.appendChild(rg);

          S.richText(rg, {
            x: 848, y: 154, w: 450, h: 32,
            text: "离策略 Horde 并行步进器（单行为流 $b$ 喂三路目标）",
            fontSize: 17.6, weight: 800, color: P.navy
          });
          mathPill(rg, S, {
            x: 1548, y: 170, w: 186, h: 28, anchor: "end",
            text: `共享流步数 $t = ${sim.stepCount}$`,
            color: P.teal, bg: P.tealPale, fontSize: 13
          });

          // 右上区：当前共享转移与三路重要性比 ρ_t^(i) 卡片 (x: 848..1548, y: 196..386)
          const isHot = hKey === "is" || isHorde;
          rg.appendChild(S.el("rect", {
            x: 848, y: 196, width: 700, height: 190, rx: 12,
            fill: P.white, stroke: isHot ? P.teal : "#CBD5E1",
            "stroke-width": isHot ? 1.8 : 1.25
          }));

          const lt = sim.lastTransition;
          const actLabel = lt.act === "fwd" ? "\\text{前进}\\;(b=0.65)" : "\\text{驻留}\\;(b=0.35)";
          S.richText(rg, {
            x: 866, y: 206, w: 664, h: 28,
            text: `当前共享样本：$(s_${lt.s + 1},\\; ${actLabel}) \\to s_${lt.sp + 1}$，三路守护进程同步按 $\\rho_t^{(i)} = \\pi^{(i)}/b$ 离策略回写`,
            fontSize: 13.4, weight: 700, color: P.navy
          });

          const H_COLS = [P.brand, P.teal, P.gold];
          const H_BGS = [P.pale, P.tealPale, P.goldPale];

          targets.forEach((tg, i) => {
            const cx = 864 + i * 226;
            const cw = 216;
            const rhoVal = lt.rhos[i];
            const errNow = Math.max(
              Math.abs(sim.vHat[i][0] - tg.vStar[0]),
              Math.abs(sim.vHat[i][1] - tg.vStar[1]),
              Math.abs(sim.vHat[i][2] - tg.vStar[2])
            );

            rg.appendChild(S.el("rect", {
              x: cx, y: 242, width: cw, height: 130, rx: 10,
              fill: H_BGS[i], stroke: H_COLS[i],
              "stroke-opacity": rhoVal > 0.01 ? 0.7 : 0.25, "stroke-width": rhoVal > 0.01 ? 1.8 : 1.1
            }));
            S.richText(rg, {
              x: cx + 10, y: 249, w: cw - 20, h: 24,
              text: tg.name, fontSize: 13.2, weight: 800, color: H_COLS[i], align: "center"
            });
            S.tex(rg, {
              x: cx + 8, y: 274, w: cw - 16, h: 28,
              tex: `\\rho_t^{(${i + 1})} = ${rhoVal.toFixed(2)}`,
              fontSize: 15.2, color: rhoVal === 0 ? P.subtle : P.navy, align: "center"
            });
            // 重要性比可视化短条
            const rBarW = cw - 30;
            rg.appendChild(S.el("rect", {
              x: cx + 15, y: 306, width: rBarW, height: 9, rx: 4, fill: "rgba(255,255,255,0.85)"
            }));
            rg.appendChild(S.el("rect", {
              x: cx + 15, y: 306, width: Math.max(2, rBarW * clampVal(rhoVal / 2.0, 0, 1)), height: 9, rx: 4,
              fill: rhoVal === 0 ? "#CBD5E1" : H_COLS[i]
            }));
            S.tex(rg, {
              x: cx + 8, y: 321, w: cw - 16, h: 22,
              tex: `\\hat{v}(s_1)=${sim.vHat[i][0].toFixed(2)}\\;/\\;${tg.vStar[0].toFixed(2)}`,
              fontSize: 12.2, color: P.slate, align: "center"
            });
            S.tex(rg, {
              x: cx + 8, y: 344, w: cw - 16, h: 22,
              tex: `\\text{误差}\\;${errNow.toFixed(2)}`,
              fontSize: 12.2, color: errNow < 0.35 ? P.green : H_COLS[i], align: "center"
            });
          });

          // 右下区：三路并行收敛误差轨迹图 ||v_hat^(i) - v*^(i)||_∞ (x: 848..1548, y: 404..752)
          const tdHot = hKey === "td" || isHorde;
          rg.appendChild(S.el("rect", {
            x: 848, y: 404, width: 700, height: 348, rx: 12,
            fill: P.white, stroke: tdHot ? P.brand : "#CBD5E1",
            "stroke-width": tdHot ? 1.8 : 1.25
          }));
          S.richText(rg, {
            x: 866, y: 416, w: 460, h: 26,
            text: "三路离策略误差收敛曲线 $\\|\\hat{v}_t^{(i)} - v^{*(i)}\\|_\\infty$",
            fontSize: 14.8, weight: 800, color: P.navy
          });

          const ex = 918, ey = 460, ew = 602, eh = 224;
          const xMax = Math.max(30, sim.stepCount + 2);
          let yMax = 1.5;
          for (let i = 0; i < 3; i++) {
            for (const pt of sim.errHist[i]) {
              if (pt[1] > yMax) yMax = pt[1];
            }
          }
          yMax = Math.max(1.5, Math.ceil(yMax * 1.15 * 2) / 2);

          const esx = t => ex + clampVal(t / xMax, 0, 1) * ew;
          const esy = v => ey + eh - clampVal(v / yMax, 0, 1) * eh;

          // 水平网格与刻度
          for (let k = 0; k <= 4; k++) {
            const val = (yMax * k) / 4;
            const yy = esy(val);
            rg.appendChild(S.el("line", {
              x1: ex, y1: yy, x2: ex + ew, y2: yy,
              stroke: k === 0 ? P.slate : "#E2E8F0", "stroke-width": k === 0 ? 1.6 : 1
            }));
            S.mathLabel(rg, {
              x: ex - 10, y: yy, tex: val.toFixed(1),
              size: 11.8, color: P.subtle, anchor: "end", w: 48, h: 20
            });
          }
          rg.appendChild(S.el("line", {
            x1: ex, y1: ey, x2: ex, y2: ey + eh, stroke: P.slate, "stroke-width": 1.6
          }));

          // 横轴刻度
          for (let k = 0; k <= 4; k++) {
            const tv = Math.round((xMax * k) / 4);
            const xx = esx(tv);
            S.mathLabel(rg, {
              x: xx, y: ey + eh + 18, tex: String(tv),
              size: 11.8, color: P.subtle, anchor: "middle", w: 38, h: 20
            });
          }
          S.richText(rg, {
            x: ex + ew / 2 - 110, y: 716, w: 220, h: 24,
            text: "共享经验流步数 $t$", fontSize: 13, weight: 700, color: P.slate, align: "center"
          });

          // 绘制三条误差轨迹
          const LEG_TEX = ["\\text{守护 }1\\;(\\pi^{(1)})", "\\text{守护 }2\\;(\\pi^{(2)})", "\\text{守护 }3\\;(\\pi^{(3)})"];
          for (let i = 0; i < 3; i++) {
            const pts = sim.errHist[i];
            if (pts.length >= 2) {
              const d = pts.map((pt, idx) => `${idx === 0 ? "M" : "L"} ${esx(pt[0]).toFixed(1)} ${esy(pt[1]).toFixed(1)}`).join(" ");
              rg.appendChild(S.el("path", {
                d, fill: "none", stroke: H_COLS[i], "stroke-width": 2.9,
                "stroke-linecap": "round", "stroke-linejoin": "round"
              }));
            }
            const last = pts[pts.length - 1];
            rg.appendChild(S.el("circle", {
              cx: esx(last[0]), cy: esy(last[1]), r: 4.8,
              fill: H_COLS[i], stroke: P.white, "stroke-width": 1.6
            }));

            // 图例放右上角（留充足空间）
            const ly = ey + 14 + i * 24;
            rg.appendChild(S.el("line", {
              x1: ex + ew - 144, y1: ly, x2: ex + ew - 120, y2: ly,
              stroke: H_COLS[i], "stroke-width": 3.2
            }));
            S.tex(rg, {
              x: ex + ew - 116, y: ly - 11, w: 114, h: 22,
              tex: LEG_TEX[i], fontSize: 12.2, color: P.ink, align: "left"
            });
          }

          /* ---------- 底部联动 KaTeX 公式条 (y: 772..832) ---------- */
          S.linkedEq(g, {
            x: 56, y: 772, w: 1492, h: 60, fontSize: 16.0, ctx,
            tokens: [
              { tex: "\\|(\\Gamma_\\pi P_\\pi)^m\\|_\\infty < 1", key: "mstep", color: P.teal, bg: P.tealPale, w: 226 },
              { tex: "\\iff", w: 42 },
              { tex: "\\rho(\\Gamma_\\pi P_\\pi) < 1", key: "spec", color: P.brand, bg: P.pale, w: 176 },
              { tex: ",\\qquad", w: 40 },
              { tex: "\\rho_t^{(i)} = \\frac{\\pi^{(i)}(A_t\\mid S_t)}{b(A_t\\mid S_t)}", key: "is", color: P.gold, bg: P.goldPale, w: 230 },
              { tex: ",\\quad", w: 28 },
              { tex: "\\Delta \\hat{v}^{(i)}(S_t) = \\alpha\\,\\rho_t^{(i)}\\,\\delta_t^{(i)}", key: "td", color: P.navy, bg: P.white, w: 266 }
            ]
          });
        }
      },

      /* ====================================================================
         节拍 3（证明）：状态抽象 φ-闭合压缩证明与 19T08 共线冗余反例
         ==================================================================== */
      {
        tag: "证明",
        shortTitle: "φ-闭合与 19T08 反例",
        title: "状态抽象 $\\varphi$-闭合压缩证明与 $\\mathrm{19T08}$ 共线冗余反例",
        core: "$\\varphi$-闭合使抽象算子与原算子交换且零误差压缩；$\\mathrm{19T08}$ 揭示共线冗余不增秩、不消混叠",
        caption: "左侧切换「φ-闭合」与「破缺抽象」检验交换律与误差泄露；右侧拖动新提问向量 $v_3(\\theta)$ 夹角手柄，亲眼验证 19T08 共线冗余为何无法区分两套分布。",
        steps: [
          {
            short: "$\\varphi$-闭合抽象与零误差交换律",
            focus: "closed",
            duration: 7.0,
            caption: "当微状态 $s_1, s_2 \\in \\varphi^{-1}(z_A)$ 具有相同累积量与相同的聚合延续转移概率（$0.64=0.64$），提升算子与广义 $\\mathrm{Bellman}$ 算子严格交换，抽象不动点误差精确为 $0$。",
            onEnter(sim, params) {
              sim.stepClock = 0;
              sim.userOverride = false;
              sim.lastFocus = "closed";
              params.absMode = "closed";
              syncDockToggle(0, 0);
            }
          },
          {
            short: "闭合破缺导致自举误差泄露",
            focus: "broken",
            duration: 7.0,
            caption: "一旦 $s_1$ 与 $s_2$ 的累积量或延续转移出现分歧，抽象闭合条件被打破；局部差异经广义 $\\mathrm{Bellman}$ 递推放大，强制合并出的单值 $v_\\varphi^*(z_A)$ 产生显著表示偏差。",
            onEnter(sim, params) {
              sim.stepClock = 0;
              sim.userOverride = false;
              sim.lastFocus = "broken";
              params.absMode = "broken";
              syncDockToggle(0, 1);
            }
          },
          {
            short: "$\\mathrm{19T08}$ 反例：共线冗余与旋转破盲",
            focus: "t08",
            duration: 7.4,
            caption: "聚焦右侧 $\\mathrm{19T08}$ 空间：夹角 $\\theta = 0^\\circ$ 时，新增提问与 $v_1$ 共线，两条等值线重合于 $p_1=\\tfrac{1}{3}$，无法区分 $p$ 与 $p'$（误差 $\\tfrac{2}{3}$）；随 $\\theta$ 旋转张开，等值线分离、满秩破盲且条件数 $\\kappa(G)$ 急剧下降。",
            onEnter(sim, params) {
              sim.stepClock = 0;
              sim.userOverride = false;
              sim.lastFocus = "t08";
              sim.dispTheta = 0;
              params.theta = 0;
              syncDockSlider(0, 0, "0°");
            }
          },
          {
            short: "自由切换闭合与拖动向量夹角 $\\theta$",
            focus: "free",
            duration: 6.8,
            caption: "自由探索模式：点击左侧闭合/破缺状态卡片，并沿右侧四分之一圆弧直接拖动 $v_3(\\theta)$ 夹角手柄，对比 $\\theta=0^\\circ$、小夹角病态与 $\\theta=90^\\circ$ 正交满秩。",
            onEnter(sim, params) {
              sim.stepClock = 0;
              sim.userOverride = true;
              sim.lastFocus = "free";
              sim.dispTheta = params.theta;
            }
          }
        ],
        controls: [
          {
            id: "absMode",
            type: "toggle",
            label: "抽象条件",
            options: [
              { value: "closed", label: "$\\varphi$-闭合抽象" },
              { value: "broken", label: "破缺抽象" }
            ],
            default: "closed"
          },
          {
            id: "theta",
            type: "slider",
            label: "新提问夹角 $\\theta$",
            min: 0, max: 90, step: 2, default: 0,
            format: v => Math.round(v) + "°"
          },
          {
            id: "presetCol",
            type: "button",
            label: "$\\theta = 0^\\circ$（共线）",
            tone: "gold",
            onClick: (p, sim, h) => {
              p.theta = 0;
              if (sim) { sim.dispTheta = 0; sim.userOverride = true; }
              syncDockSlider(0, 0, "0°");
              h.rerender();
            }
          },
          {
            id: "presetOrth",
            type: "button",
            label: "$\\theta = 90^\\circ$（正交）",
            tone: "teal",
            onClick: (p, sim, h) => {
              p.theta = 90;
              if (sim) { sim.dispTheta = 90; sim.userOverride = true; }
              syncDockSlider(0, 90, "90°");
              h.rerender();
            }
          }
        ],
        sim: {
          init(params) {
            const th0 = params ? clampVal(params.theta, 0, 90) : 0;
            return {
              stepClock: 0,
              dispTheta: th0,
              userOverride: false,
              lastFocus: "closed"
            };
          },
          step(sim, dt, params, stepInfo) {
            if (!sim) return;
            const safeDt = Math.min(0.06, Math.max(0.001, dt));
            const focus = (stepInfo && stepInfo.stepFocus) || sim.lastFocus || "free";
            sim.stepClock += safeDt;

            if (!sim.userOverride && focus === "t08") {
              // 前 2.5s 停驻 θ=0° 展示 19T08 共线折叠，2.5..5.8s 平滑旋开至 64°
              let tgt = 0;
              if (sim.stepClock < 2.5) {
                tgt = 0;
              } else {
                const u = clampVal((sim.stepClock - 2.5) / 3.3, 0, 1);
                const ease = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
                tgt = 64 * ease;
              }
              sim.dispTheta = tgt;
              const snapped = Math.round(tgt / 2) * 2;
              if (Math.abs(params.theta - snapped) >= 2) {
                params.theta = snapped;
                syncDockSlider(0, snapped, snapped + "°");
              }
            } else {
              sim.dispTheta += (params.theta - sim.dispTheta) * Math.min(1, safeDt * 7.5);
            }
          },
          onParamChange(sim, key, params) {
            if (!sim) return;
            if (key === "theta") {
              sim.userOverride = true;
              sim.dispTheta = params.theta;
            } else if (key === "absMode") {
              sim.userOverride = true;
            }
          }
        },
        render(g, progress, params, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const isThumb = !!ctx.isThumbnail;
          const sim = ctx.sim || { dispTheta: params.theta, stepClock: 3, userOverride: true };
          const stepFocus = isThumb ? "free" : (ctx.stepFocus || "free");
          const hKey = ctx.hoverKey || null;

          const abs = computeAbstractionMath(params.absMode || "closed");
          const thVal = isThumb ? 36 : clampVal(sim.dispTheta, 0, 90);
          const t08 = compute19T08Math(thVal);

          const isClosedStep = stepFocus === "closed";
          const isBrokenStep = stepFocus === "broken";
          const isT08Step = stepFocus === "t08";

          const leftOp = isT08Step ? 0.48 : 1.0;
          const rightOp = (isClosedStep || isBrokenStep) ? 0.50 : 1.0;

          /* ---------- 左侧舞台：4 态 → 2 态 φ-闭合抽象交互图 ---------- */
          const lg = S.el("g", { opacity: leftOp });
          g.appendChild(lg);

          S.richText(lg, {
            x: 56, y: 154, w: 420, h: 32,
            text: "状态抽象 $\\varphi$-闭合性与 $\\mathrm{Bellman}$ 交换图",
            fontSize: 17.8, weight: 800, color: P.navy
          });

          // 顶部可点击切换胶囊（φ-闭合 vs 破缺抽象）
          const tabW = 128, tabH = 28;
          const closedTab = S.el("g");
          closedTab.appendChild(S.el("rect", {
            x: 526, y: 156, width: tabW, height: tabH, rx: 14,
            fill: abs.isClosed ? P.teal : "#F1F5F9", stroke: abs.isClosed ? P.teal : "#CBD5E1", "stroke-width": 1.2
          }));
          S.richText(closedTab, {
            x: 530, y: 160, w: tabW - 8, h: 20,
            text: "$\\varphi$-闭合", fontSize: 12.5, weight: 700,
            color: abs.isClosed ? P.white : P.slate, align: "center"
          });
          S.clickable(closedTab, () => {
            sim.userOverride = true;
            params.absMode = "closed";
            syncDockToggle(0, 0);
            if (ctx.rerender) ctx.rerender();
          });
          lg.appendChild(closedTab);

          const brokenTab = S.el("g");
          brokenTab.appendChild(S.el("rect", {
            x: 662, y: 156, width: tabW, height: tabH, rx: 14,
            fill: !abs.isClosed ? P.red : "#F1F5F9", stroke: !abs.isClosed ? P.red : "#CBD5E1", "stroke-width": 1.2
          }));
          S.richText(brokenTab, {
            x: 666, y: 160, w: tabW - 8, h: 20,
            text: "破缺抽象", fontSize: 12.5, weight: 700,
            color: !abs.isClosed ? P.white : P.slate, align: "center"
          });
          S.clickable(brokenTab, () => {
            sim.userOverride = true;
            params.absMode = "broken";
            syncDockToggle(0, 1);
            if (ctx.rerender) ctx.rerender();
          });
          lg.appendChild(brokenTab);

          // 左侧主图示卡片 (x: 56..790, y: 196..548)
          const comHot = hKey === "commute" || isClosedStep || isBrokenStep;
          lg.appendChild(S.el("rect", {
            x: 56, y: 196, width: 734, height: 352, rx: 12,
            fill: P.white,
            stroke: comHot ? (abs.isClosed ? P.teal : P.red) : "#CBD5E1",
            "stroke-width": comHot ? 1.8 : 1.25
          }));

          // 微状态等价类分组框 φ^-1(z_A) = {s1, s2} 与 φ^-1(z_B) = {s3, s4}
          lg.appendChild(S.el("rect", {
            x: 82, y: 214, width: 326, height: 156, rx: 12,
            fill: abs.isClosed ? P.pale : P.redPale,
            stroke: abs.isClosed ? P.brand : P.red,
            "stroke-dasharray": "6 4", "stroke-width": 1.6
          }));
          S.richText(lg, {
            x: 94, y: 220, w: 300, h: 22,
            text: "原状态等价类 $\\varphi^{-1}(z_A) = \\{s_1, s_2\\}$",
            fontSize: 13.0, weight: 800, color: abs.isClosed ? P.brand : P.red
          });

          lg.appendChild(S.el("rect", {
            x: 82, y: 394, width: 326, height: 138, rx: 12,
            fill: P.tealPale, stroke: P.teal,
            "stroke-dasharray": "6 4", "stroke-width": 1.5
          }));
          S.richText(lg, {
            x: 94, y: 400, w: 300, h: 22,
            text: "终点等价类 $\\varphi^{-1}(z_B) = \\{s_3, s_4\\}\\;(\\gamma=0)$",
            fontSize: 13.0, weight: 800, color: P.teal
          });

          // 四个原始微状态节点
          const mNodes = [
            { x: 162, y: 294, tex: "s_1", sub: `c=${abs.c1.toFixed(1)},\\;v^*=${abs.v1.toFixed(2)}`, col: P.brand },
            { x: 322, y: 294, tex: "s_2", sub: `c=${abs.c2.toFixed(1)},\\;v^*=${abs.v2.toFixed(2)}`, col: abs.isClosed ? P.brand : P.red },
            { x: 162, y: 472, tex: "s_3", sub: "c=2.0,\\;v^*=2.00", col: P.teal },
            { x: 322, y: 472, tex: "s_4", sub: "c=2.0,\\;v^*=2.00", col: P.teal }
          ];

          // 微转移边（s1, s2 -> s3, s4，凸显细粒度转移概率不同但聚合至 z_B 一致）
          S.arrow(lg, { x1: 158, y1: 330, x2: 158, y2: 434, color: P.brand, width: 2.2, marker: "arr-brand" });
          S.arrow(lg, { x1: 186, y1: 324, x2: 298, y2: 440, color: "#94A3B8", width: 1.5, dashed: true, marker: "arr-muted" });
          S.arrow(lg, { x1: 300, y1: 324, x2: 186, y2: 440, color: "#94A3B8", width: 1.5, dashed: true, marker: "arr-muted" });
          S.arrow(lg, { x1: 326, y1: 330, x2: 326, y2: 434, color: abs.isClosed ? P.brand : P.red, width: 2.2, marker: abs.isClosed ? "arr-brand" : "arr-red" });

          // 破缺模式下 s2 额外自环
          if (!abs.isClosed) {
            lg.appendChild(S.el("path", {
              d: "M 352 274 C 392 250, 392 330, 352 314",
              fill: "none", stroke: P.red, "stroke-width": 2.4, "marker-end": "url(#arr-red)"
            }));
          }

          // 聚合概率标签（位于两个等价类之间间隙 y=382）
          mathPill(lg, S, {
            x: 162, y: 382, w: 122, h: 22, anchor: "middle",
            tex: `\\bar{P}^\\Gamma(z_B|s_1)=${abs.pg1B.toFixed(2)}`,
            color: P.brand, bg: P.white, fontSize: 11.4
          });
          mathPill(lg, S, {
            x: 322, y: 382, w: 124, h: 22, anchor: "middle",
            tex: `\\bar{P}^\\Gamma(z_B|s_2)=${abs.pg2B.toFixed(2)}`,
            color: abs.isClosed ? P.brand : P.red, bg: P.white, fontSize: 11.4
          });

          mNodes.forEach(mn => {
            lg.appendChild(S.el("circle", {
              cx: mn.x, cy: mn.y, r: 30,
              fill: P.white, stroke: mn.col, "stroke-width": 2.2
            }));
            S.tex(lg, { x: mn.x - 24, y: mn.y - 14, w: 48, h: 26, tex: mn.tex, fontSize: 16.5, color: P.navy, align: "center" });
            S.tex(lg, { x: mn.x - 74, y: mn.y + 32, w: 148, h: 20, tex: mn.sub, fontSize: 11.4, color: mn.col, align: "center" });
          });

          // 折叠映射箭头 φ：等价类 -> 抽象状态 z_A, z_B
          const zX = 636, zAy = 296, zBy = 468;
          S.arrow(lg, { x1: 416, y1: zAy, x2: zX - 88, y2: zAy, color: P.brand, width: 2.8, marker: "arr-brand" });
          S.mathLabel(lg, { x: 482, y: zAy - 18, tex: "\\varphi", size: 16, color: P.brand, w: 44, h: 22 });

          S.arrow(lg, { x1: 416, y1: zBy, x2: zX - 88, y2: zBy, color: P.teal, width: 2.8, marker: "arr-teal" });
          S.mathLabel(lg, { x: 482, y: zBy - 18, tex: "\\varphi", size: 16, color: P.teal, w: 44, h: 22 });

          // 抽象状态节点 z_A 与 z_B 及抽象 Bellman 算子箭头 T_φ
          lg.appendChild(S.el("rect", {
            x: zX - 82, y: zAy - 38, width: 164, height: 76, rx: 12,
            fill: abs.isClosed ? P.pale : P.redPale,
            stroke: abs.isClosed ? P.brand : P.red, "stroke-width": 2.4
          }));
          S.tex(lg, { x: zX - 76, y: zAy - 32, w: 152, h: 28, tex: "z_A = \\varphi(s_1,s_2)", fontSize: 14.5, color: P.navy, align: "center" });
          S.tex(lg, {
            x: zX - 76, y: zAy + 2, w: 152, h: 26,
            tex: `v_\\varphi^*(z_A) = ${abs.vZA.toFixed(2)}`,
            fontSize: 14.2, color: abs.isClosed ? P.teal : P.red, align: "center"
          });

          lg.appendChild(S.el("rect", {
            x: zX - 82, y: zBy - 36, width: 164, height: 72, rx: 12,
            fill: P.tealPale, stroke: P.teal, "stroke-width": 2.4
          }));
          S.tex(lg, { x: zX - 76, y: zBy - 30, w: 152, h: 26, tex: "z_B = \\varphi(s_3,s_4)", fontSize: 14.5, color: P.navy, align: "center" });
          S.tex(lg, { x: zX - 76, y: zBy + 2, w: 152, h: 26, tex: "v_\\varphi^*(z_B) = 2.00", fontSize: 14.2, color: P.teal, align: "center" });

          S.arrow(lg, { x1: zX, y1: zAy + 40, x2: zX, y2: zBy - 38, color: P.teal, width: 3.0, marker: "arr-teal" });
          mathPill(lg, S, {
            x: zX + 12, y: (zAy + zBy) / 2, w: 112, h: 24, anchor: "start",
            tex: "T_\\varphi\\text{ 压缩}", color: P.teal, bg: P.tealPale, fontSize: 12.2
          });

          // 左下区：证明要点与数值误差对比盒 (x: 56..790, y: 564..752)
          lg.appendChild(S.el("rect", {
            x: 56, y: 564, width: 734, height: 188, rx: 12,
            fill: abs.isClosed ? P.tealPale : P.redPale,
            stroke: abs.isClosed ? P.teal : P.red,
            "stroke-opacity": 0.45, "stroke-width": 1.4
          }));
          S.richText(lg, {
            x: 76, y: 576, w: 694, h: 28,
            text: abs.isClosed
              ? "证明结论（$\\varphi$-闭合成立）：细粒度去向虽异，但聚合转移与累积量一致，故 $T_\\pi(\\Phi v_\\varphi) = \\Phi(T_\\varphi v_\\varphi)$"
              : "破缺后果（$\\varphi$-闭合失效）：$s_1$ 与 $s_2$ 局部差异经自举递推放大，强行合并产生不可消除的表示误差",
            fontSize: 13.8, weight: 800, color: abs.isClosed ? P.teal : P.red
          });

          // 三数值小卡：v*(s1)、v*(s2)、抽象提升误差
          const aCards = [
            { x: 76, label: "原解 $v^*(s_1)$", val: abs.v1.toFixed(2), col: P.brand },
            { x: 314, label: "原解 $v^*(s_2)$", val: abs.v2.toFixed(2), col: abs.isClosed ? P.brand : P.red },
            { x: 552, label: "提升误差 $\\|\\Phi v_\\varphi^* - v^*\\|_\\infty$", val: abs.epsGlobal.toFixed(3), col: abs.isClosed ? P.green : P.red }
          ];
          aCards.forEach(ac => {
            lg.appendChild(S.el("rect", {
              x: ac.x, y: 614, width: 218, height: 74, rx: 9,
              fill: P.white, stroke: ac.col, "stroke-opacity": 0.45, "stroke-width": 1.3
            }));
            S.richText(lg, {
              x: ac.x + 6, y: 622, w: 206, h: 22,
              text: ac.label, fontSize: 12.2, weight: 700, color: P.slate, align: "center"
            });
            S.tex(lg, {
              x: ac.x + 6, y: 646, w: 206, h: 34,
              tex: ac.val, fontSize: 20, color: ac.col, align: "center"
            });
          });

          S.richText(lg, {
            x: 76, y: 700, w: 694, h: 42,
            text: abs.isClosed
              ? "由 $\\rho(P_\\varphi^\\Gamma) \\le \\rho(P^\\Gamma) < 1$，抽象算子 $T_\\varphi$ 满足多步压缩，其唯一不动点提升 $\\Phi v_\\varphi^*$ 恰为原空间精确解。"
              : `局部一步裂距 $\\varepsilon_\\varphi = ${abs.epsLocal.toFixed(2)} > 0$，导致抽象估计 $v_\\varphi^*(z_A)=${abs.vZA.toFixed(2)}$ 同时偏离 $s_1$ 与 $s_2$。`,
            fontSize: 12.8, weight: 600, color: P.ink, lineHeight: 1.4
          });

          /* ---------- 中间轻量分隔线 ---------- */
          g.appendChild(S.el("line", {
            x1: 804, y1: 160, x2: 804, y2: 752, stroke: "#E2E8F0", "stroke-width": 1.2
          }));

          /* ---------- 右侧舞台：19T08 共线冗余反例（2D 降维单纯形与可旋转向量 v_3(θ)） ---------- */
          const rg = S.el("g", { opacity: rightOp });
          g.appendChild(rg);

          S.richText(rg, {
            x: 822, y: 154, w: 460, h: 32,
            text: "$\\mathrm{19T08}$ 共线冗余反例：提问数量 $\\neq$ 测量秩",
            fontSize: 17.8, weight: 800, color: P.navy
          });
          mathPill(rg, S, {
            x: 1548, y: 170, w: 214, h: 28, anchor: "end",
            text: t08.isCollinear ? "共线秩亏：拖动圆弧手柄旋转" : `已张开 $\\theta = ${Math.round(t08.th)}^\\circ$ · 满秩破盲`,
            color: t08.isCollinear ? P.red : P.teal,
            bg: t08.isCollinear ? P.redPale : P.tealPale, fontSize: 12.4
          });

          // 右上区：2D 单纯形坐标与旋转向量几何图 (x: 822..1548, y: 196..548)
          const rCardHot = hKey === "matrix" || hKey === "cond" || hKey === "sep" || isT08Step;
          rg.appendChild(S.el("rect", {
            x: 822, y: 196, width: 726, height: 352, rx: 12,
            fill: P.white,
            stroke: rCardHot ? (t08.isCollinear ? P.red : P.brand) : "#CBD5E1",
            "stroke-width": rCardHot ? 1.8 : 1.25
          }));

          // 左侧子区：2D 单纯形 (p_1, p_2) 坐标 (ox=894, oy=504, scale=260)
          const ox = 894, oy = 504, sc = 256;
          const sxp = u => ox + u * sc;
          const syp = v => oy - v * sc;

          // 单纯形三角形 e3=(0,0), e1=(1,0), e2=(0,1)
          rg.appendChild(S.el("polygon", {
            points: `${sxp(0)},${syp(0)} ${sxp(1)},${syp(0)} ${sxp(0)},${syp(1)}`,
            fill: "#F8FAFC", stroke: P.slate, "stroke-width": 1.6
          }));
          // 坐标轴与顶点标注
          S.mathLabel(rg, { x: sxp(1) + 6, y: syp(0) + 18, tex: "p_1", size: 13.5, color: P.slate, anchor: "middle", w: 36, h: 20 });
          S.mathLabel(rg, { x: sxp(0) - 20, y: syp(1) - 6, tex: "p_2", size: 13.5, color: P.slate, anchor: "middle", w: 36, h: 20 });
          S.mathLabel(rg, { x: sxp(0) - 18, y: syp(0) + 18, tex: "e_3", size: 12.2, color: P.subtle, anchor: "middle", w: 34, h: 20 });
          S.mathLabel(rg, { x: sxp(1) - 16, y: syp(0) + 18, tex: "e_1", size: 12.2, color: P.subtle, anchor: "end", w: 34, h: 20 });
          S.mathLabel(rg, { x: sxp(0) + 16, y: syp(1) - 10, tex: "e_2", size: 12.2, color: P.subtle, anchor: "start", w: 34, h: 20 });

          // 两套真实分布点 p = (1/3, 2/3, 0) 与 p' = (1/3, 0, 2/3)
          const pAx = sxp(1 / 3), pAy = syp(2 / 3);
          const pBx = sxp(1 / 3), pBy = syp(0);

          // 基准提问 v_1 = (1, 0) 的等值线 p_1 = 1/3（同时穿过 p 与 p'）
          rg.appendChild(S.el("line", {
            x1: pAx, y1: syp(0.84), x2: pBx, y2: syp(-0.06),
            stroke: P.red, "stroke-width": 2.4, "stroke-dasharray": "7 4", opacity: 0.85
          }));
          S.mathLabel(rg, {
            x: pAx + 6, y: syp(0.84), tex: "p_1 = \\tfrac{1}{3}",
            size: 12.6, color: P.red, anchor: "start", w: 72, h: 22
          });

          // 新提问 v_3(θ) = (cos θ, sin θ) 穿过 p 与 p' 的两条平行等值线（精确参数裁剪保持严格正交）
          // 切方向 (-sin θ, cos θ)
          const drawLevelLine = (u0, v0, col) => {
            const dx = -t08.sinT;
            const dy = t08.cosT;
            let tLo = -2.0;
            let tHi = 2.0;
            const clipAxis = (p0, d, lo, hi) => {
              if (Math.abs(d) < 1e-8) return;
              let a = (lo - p0) / d;
              let b = (hi - p0) / d;
              if (a > b) {
                const tmp = a;
                a = b;
                b = tmp;
              }
              tLo = Math.max(tLo, a);
              tHi = Math.min(tHi, b);
            };
            clipAxis(u0, dx, -0.04, 1.02);
            clipAxis(v0, dy, -0.04, 0.92);
            if (tHi <= tLo) return;
            const x1 = sxp(u0 + dx * tLo);
            const y1 = syp(v0 + dy * tLo);
            const x2 = sxp(u0 + dx * tHi);
            const y2 = syp(v0 + dy * tHi);
            rg.appendChild(S.el("line", {
              x1, y1, x2, y2,
              stroke: col, "stroke-width": t08.isCollinear ? 1.6 : 2.3,
              "stroke-dasharray": "5 4", opacity: t08.isCollinear ? 0.35 : 0.9
            }));
          };
          drawLevelLine(1 / 3, 2 / 3, P.brand);
          drawLevelLine(1 / 3, 0, P.gold);

          // 若非共线，在 p 周围绘制条件数噪声放大带（直观展示小 θ 的高 κ 拉伸）
          if (!t08.isCollinear) {
            const halfW = 0.035;
            const halfH = Math.min(0.24, 0.035 / Math.max(0.15, t08.sinT));
            const cx1 = sxp(1 / 3 - halfW), cy1 = syp(2 / 3 + halfH);
            const cx2 = sxp(1 / 3 + halfW), cy2 = syp(2 / 3 - halfH);
            rg.appendChild(S.el("rect", {
              x: cx1, y: cy1, width: cx2 - cx1, height: Math.max(6, cy2 - cy1), rx: 4,
              fill: P.tealLight, "fill-opacity": 0.18, stroke: P.teal, "stroke-width": 1.2
            }));
          }

          // 共线时高亮 p 与 p' 之间的盲区距离 2/3
          if (t08.isCollinear) {
            S.arrow(rg, { x1: pAx - 16, y1: pAy + 14, x2: pBx - 16, y2: pBy - 14, color: P.red, width: 2.2, marker: "arr-red" });
            mathPill(rg, S, {
              x: pAx + 12, y: (pAy + pBy) / 2, w: 126, h: 26, anchor: "start",
              text: "盲区误差 $\\tfrac{2}{3}$", color: P.red, bg: P.redPale, fontSize: 12.4
            });
          } else {
            mathPill(rg, S, {
              x: pAx + 16, y: (pAy + pBy) / 2, w: 146, h: 26, anchor: "start",
              tex: `|\\Delta y_3| = ${t08.sepY3.toFixed(2)} > 0`,
              color: P.teal, bg: P.tealPale, fontSize: 12.2
            });
          }

          // 绘制点 p 与 p'
          rg.appendChild(S.el("circle", { cx: pAx, cy: pAy, r: 7.5, fill: P.brand, stroke: P.white, "stroke-width": 2 }));
          S.mathLabel(rg, { x: pAx + 14, y: pAy - 14, tex: "p=(\\tfrac{1}{3},\\tfrac{2}{3},0)", size: 12.2, color: P.brand, anchor: "start", w: 118, h: 22 });

          rg.appendChild(S.el("circle", { cx: pBx, cy: pBy, r: 7.5, fill: P.gold, stroke: P.white, "stroke-width": 2 }));
          S.mathLabel(rg, { x: pBx + 14, y: pBy - 14, tex: "p'=(\\tfrac{1}{3},0,\\tfrac{2}{3})", size: 12.2, color: P.gold, anchor: "start", w: 118, h: 22 });

          // 右侧子区：2D 提问向量罗盘（固定 v_1、共线 v_2 与可拖动旋转向量 v_3(θ)）
          const cx0 = 1280, cy0 = 468, radLen = 178;
          S.richText(rg, {
            x: 1228, y: 210, w: 300, h: 24,
            text: "提问行向量空间（拖动 $v_3(\\theta)$ 句柄）",
            fontSize: 13.6, weight: 800, color: P.navy
          });

          // 四分之一引导弧 (0° .. 90°)
          rg.appendChild(S.el("path", {
            d: `M ${(cx0 + radLen).toFixed(1)} ${cy0} A ${radLen} ${radLen} 0 0 0 ${cx0} ${(cy0 - radLen).toFixed(1)}`,
            fill: "none", stroke: "#CBD5E1", "stroke-width": 2.2, "stroke-dasharray": "6 4"
          }));
          // 夹角扇形填充
          if (t08.th > 1) {
            const arcR = 54;
            const ax1 = cx0 + arcR, ay1 = cy0;
            const ax2 = cx0 + arcR * t08.cosT, ay2 = cy0 - arcR * t08.sinT;
            rg.appendChild(S.el("path", {
              d: `M ${cx0} ${cy0} L ${ax1.toFixed(1)} ${ay1.toFixed(1)} A ${arcR} ${arcR} 0 0 0 ${ax2.toFixed(1)} ${ay2.toFixed(1)} Z`,
              fill: P.tealLight, "fill-opacity": 0.22
            }));
          }

          // 原点与坐标参考线
          rg.appendChild(S.el("line", { x1: cx0, y1: cy0, x2: cx0, y2: cy0 - radLen - 14, stroke: "#E2E8F0", "stroke-width": 1.4 }));
          rg.appendChild(S.el("line", { x1: cx0, y1: cy0, x2: cx0 + radLen + 14, y2: cy0, stroke: "#E2E8F0", "stroke-width": 1.4 }));

          // 固定向量 v_1 = (1, 0) 与共线冗余向量 v_2 = 0.65 v_1
          S.arrow(rg, { x1: cx0, y1: cy0, x2: cx0 + radLen * 0.92, y2: cy0, color: P.brand, width: 3.2, marker: "arr-brand" });
          S.mathLabel(rg, { x: cx0 + radLen * 0.56, y: cy0 + 22, tex: "v_1 = (1,0),\\; v_2 = \\alpha v_1", size: 12.6, color: P.brand, anchor: "middle", w: 170, h: 22 });

          // 可旋转向量 v_3(θ) = (cos θ, sin θ)
          const tipX = cx0 + radLen * t08.cosT;
          const tipY = cy0 - radLen * t08.sinT;
          const v3Col = t08.isCollinear ? P.red : P.teal;
          S.arrow(rg, {
            x1: cx0, y1: cy0, x2: tipX - 10 * t08.cosT, y2: tipY + 10 * t08.sinT,
            color: v3Col, width: 3.4, marker: t08.isCollinear ? "arr-red" : "arr-teal"
          });

          // 夹角标注与手柄
          S.mathLabel(rg, {
            x: clampVal(tipX - 28, cx0 + 28, 1480),
            y: clampVal(tipY - 26, 252, cy0 - 24),
            tex: `v_3(${Math.round(t08.th)}^\\circ)`,
            size: 13.5, color: v3Col, anchor: "middle", w: 94, h: 24
          });

          S.draggable(rg, {
            id: "ch19-b3-theta",
            x: tipX, y: tipY, r: 12,
            color: v3Col,
            pulse: !isThumb && (stepFocus === "free" || isT08Step),
            ctx,
            onDrag(svgX, svgY) {
              const dx = Math.max(0.001, svgX - cx0);
              const dy = Math.max(0, cy0 - svgY);
              const deg = clampVal((Math.atan2(dy, dx) * 180) / Math.PI, 0, 90);
              const snapped = Math.round(deg / 2) * 2;
              params.theta = snapped;
              sim.dispTheta = snapped;
              sim.userOverride = true;
              syncDockSlider(0, snapped, snapped + "°");
            }
          });

          // 右下区：19T08 测量矩阵诊断三卡与结论盒 (x: 822..1548, y: 564..752)
          rg.appendChild(S.el("rect", {
            x: 822, y: 564, width: 726, height: 188, rx: 12,
            fill: t08.isCollinear ? P.redPale : P.pale,
            stroke: t08.isCollinear ? P.red : P.brand,
            "stroke-opacity": 0.45, "stroke-width": 1.4
          }));

          const diagCards = [
            {
              x: 840, title: "行空间秩 $\\operatorname{rank}(G)$",
              valTex: t08.isCollinear ? "1\\;(\\text{秩亏})" : "2\\;(\\text{满秩})",
              col: t08.isCollinear ? P.red : P.green,
              hot: hKey === "matrix"
            },
            {
              x: 1076, title: "条件数 $\\kappa(G)=\\cot(\\theta/2)$",
              valTex: t08.isCollinear ? "\\infty" : t08.kappa.toFixed(2),
              col: t08.isCollinear ? P.red : (t08.kappa > 4 ? P.gold : P.teal),
              hot: hKey === "cond"
            },
            {
              x: 1312, title: "新任务 $s_2$ 混叠误差",
              valTex: t08.isCollinear ? "\\tfrac{2}{3} \\approx 0.667" : "0.000",
              col: t08.isCollinear ? P.red : P.green,
              hot: hKey === "sep"
            }
          ];
          diagCards.forEach(dc => {
            rg.appendChild(S.el("rect", {
              x: dc.x, y: 578, width: 220, height: 84, rx: 10,
              fill: P.white, stroke: dc.col,
              "stroke-opacity": dc.hot ? 0.95 : 0.42, "stroke-width": dc.hot ? 2.2 : 1.3
            }));
            S.richText(rg, {
              x: dc.x + 6, y: 586, w: 208, h: 24,
              text: dc.title, fontSize: 12.4, weight: 700, color: P.slate, align: "center"
            });
            S.tex(rg, {
              x: dc.x + 6, y: 614, w: 208, h: 38,
              tex: dc.valTex, fontSize: 19, color: dc.col, align: "center"
            });
          });

          S.richText(rg, {
            x: 840, y: 676, w: 692, h: 66,
            text: t08.isCollinear
              ? "$\\mathrm{19T08}$ 警示：即使堆砌 $K=1000$ 个与 $v_1$ 共线的 GVF（$v_3 = \\alpha v_1$），测量矩阵秩仍为 $1$，对正交方向 $(0, 1, -1)$ 完全盲视，无法区分 $p$ 与 $p'$。"
              : `当前 $\\theta = ${Math.round(t08.th)}^\\circ$：线性无关新问题消除混叠误差；且 $\\theta$ 越接近 $90^\\circ$，条件数 $\\kappa(G)$ 越接近 $1.00$，单步 TD 噪声放大越小（当前噪声半径 $\\approx ${t08.noiseAmp.toFixed(3)}$）。`,
            fontSize: 13.0, weight: 700, color: P.ink, lineHeight: 1.45
          });

          /* ---------- 底部联动 KaTeX 公式条 (y: 772..832) ---------- */
          S.linkedEq(g, {
            x: 56, y: 772, w: 1492, h: 60, fontSize: 15.8, ctx,
            tokens: [
              { tex: "T_\\pi(\\Phi v_\\varphi) = \\Phi(T_\\varphi v_\\varphi)", key: "commute", color: P.brand, bg: P.pale, w: 256 },
              { tex: ",\\qquad", w: 36 },
              { tex: "G(\\theta)p = y", key: "matrix", color: P.navy, bg: P.white, w: 136 },
              { tex: ",\\quad", w: 26 },
              { tex: "\\kappa(G) = \\cot\\!\\left(\\tfrac{\\theta}{2}\\right)", key: "cond", color: P.gold, bg: P.goldPale, w: 196 },
              { tex: ",\\quad", w: 26 },
              { tex: "|y_3(p) - y_3(p')| = \\tfrac{2}{3}\\sin\\theta", key: "sep", color: P.teal, bg: P.tealPale, w: 254 }
            ]
          });
        }
      },

      /* ====================================================================
         节拍 4（自测）：第 19 章随堂数学自测（完整离线 KaTeX 排版）
         ==================================================================== */
      {
        tag: "自测",
        shortTitle: "第 19 章随堂自测",
        title: "第 19 章随堂数学自测：GVF 三元组、多步压缩与 $\\mathrm{19T08}$",
        core: "检验 $\\mathrm{GVF}$ 精确数值计算、状态依赖延续的多步谱半径判据与 $\\mathrm{19T08}$ 共线冗余的几何本质",
        caption: "请完成下方 $3$ 道随堂数学自测题，巩固状态依赖广义 Bellman 求解、多步压缩判据与 19T08 测量秩约束。",
        duration: 4,
        render(g, progress, params, S) {
          const P = S.P;
          const cols = [
            {
              x: 56, title: "一、GVF 三元组与 Horde 并行预测", accent: P.brand, bg: P.pale,
              lines: [
                "三元组 $q = \\langle \\pi, c, \\gamma(s) \\rangle$ 统一编码策略、任意累积量与事件停表延续",
                "Horde 利用单条行为经验流并发训练多路离策略预测头，每步常数预算",
                "单步 TD 误差 $\\delta_t^{(i)} = c_{t+1}^{(i)} + \\gamma_{t+1}^{(i)} v^{(i)}(S_{t+1}) - v^{(i)}(S_t)$ 提供稠密监督"
              ]
            },
            {
              x: 558, title: "二、多步压缩与离策略并行收敛", accent: P.teal, bg: P.tealPale,
              lines: [
                "局部 $\\gamma(s)=1$ 可使 $\\|\\Gamma P\\|_\\infty = 1$，但只要 $\\rho(\\Gamma P) < 1$ 仍多步严格压缩",
                "三态链 $s_1 \\to s_2 \\to s_3$ 在 $k=3$ 首次跌至 $\\|(\\Gamma P)^3\\|_\\infty = \\gamma_{\\mathrm{exit}} < 1$",
                "离策略多头按重要性比 $\\rho_t^{(i)} = \\pi^{(i)}/b$ 纠偏，高偏离下须用 GQ / TDRC 稳态"
              ]
            },
            {
              x: 1060, title: "三、$\\varphi$-闭合抽象与 $\\mathrm{19T08}$ 秩约束", accent: P.gold, bg: P.goldPale,
              lines: [
                "微状态聚合转移与累积量一致时满足 $T_\\pi(\\Phi v_\\varphi)=\\Phi(T_\\varphi v_\\varphi)$，零误差压缩",
                "抽象闭合破缺时，局部裂距经广义 Bellman 递推放大形成持久表示偏差",
                "$\\mathrm{19T08}$ 表明堆砌共线 GVF 不增秩（$\\kappa=\\infty$），自主选题须扩大行空间秩"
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
              text: c.title, fontSize: 18.5, weight: 800, color: P.navy
            });
            c.lines.forEach((ln, li) => {
              S.richText(g, {
                x: c.x + 24, y: 254 + li * 82, w: 436, h: 68,
                text: ln, fontSize: 15.5, weight: 600, color: P.ink, lineHeight: 1.45
              });
            });
          });
        },
        questions: [
          {
            type: "number",
            prompt: "1. 考虑 3 态确定链 $s_1 \\to s_2 \\to s_3 \\to s_1$，每步累积量恒为 $c = 1$，状态依赖延续取 $\\gamma(s_1) = 1,\\; \\gamma(s_2) = 1,\\; \\gamma(s_3) = 0.5$。由广义 $\\mathrm{Bellman}$ 方程 $v = c + \\Gamma P v$，求状态 $s_1$ 的精确通用价值 $v(s_1)$。",
            answer: 6,
            tol: 0.02,
            explain: "依次代入三态方程：$v(s_1) = 1 + 1 \\cdot v(s_2) = 2 + 1 \\cdot v(s_3) = 3 + 0.5\\,v(s_1)$，解得 $0.5\\,v(s_1) = 3 \\implies v(s_1) = 6$。尽管 $\\|\\Gamma P\\|_\\infty = 1$，三步矩阵满足 $\\|(\\Gamma P)^3\\|_\\infty = 0.5 < 1$，故唯一有限解存在。"
          },
          {
            type: "choice",
            prompt: "2. 某有限状态 GVF 在若干非终态处取 $\\gamma(s) = 1$，导致单步无穷范数 $\\|\\Gamma P\\|_\\infty = 1$。关于其广义 $\\mathrm{Bellman}$ 方程解唯一性的正确判断是？",
            options: [
              "只要存在 $m \\ge 1$ 使 $\\|(\\Gamma P)^m\\|_\\infty < 1$（等价于谱半径 $\\rho(\\Gamma P) < 1$），方程仍存在唯一有界解且 $m$ 步算子严格压缩",
              "只要存在任一状态满足 $\\gamma(s) = 1$，方程必然失去唯一解且任意迭代必定发散",
              "必须将全部状态的延续改为同一常数 $\\gamma < 1$，否则无法使用离策略重要性采样",
              "单步范数等于 $1$ 时只需把步长 $\\alpha$ 调大至大于 $1$ 即可恢复单步压缩"
            ],
            answer: 0,
            explain: "由定理 19.1（Banach 多步不动点定理），有限状态空间中 $\\rho(\\Gamma P) < 1$ 等价于存在有限步数 $m$ 使 $\\|(\\Gamma P)^m\\|_\\infty < 1$，从而保证广义 Bellman 方程有唯一有界解 $v = (I - \\Gamma P)^{-1}c$。"
          },
          {
            type: "choice",
            prompt: "3. 在 $\\mathrm{19T08}$ 三态共线冗余提问反例中，考察分布 $p = (\\tfrac{1}{3}, \\tfrac{2}{3}, 0)^\\top$ 与 $p' = (\\tfrac{1}{3}, 0, \\tfrac{2}{3})^\\top$。若在有限槽位内塞满 $1000$ 个只查询 $p_1$ 的共线 GVF，结果如何？",
            options: [
              "提问数量超过状态维度后自动满秩，可将新任务在 $s_2$ 上的预测误差降至 $0$",
              "测量矩阵仍秩亏（$\\operatorname{rank}(G)=1,\\;\\kappa(G)=\\infty$），$p$ 与 $p'$ 依然完全混叠，新任务在 $s_2$ 上仍留有高达 $\\tfrac{2}{3}$ 的预测误差",
              "多头离策略重要性比会自动消除共线性，使条件数收敛至 $\\kappa(G)=1$",
              "堆叠共线提问等价于扩大状态抽象的 $\\varphi$-闭合性，可消除全部表示偏差"
            ],
            answer: 1,
            explain: "所有共线提问在 $p$ 与 $p'$ 上均返回 $\\tfrac{1}{3}$，对正交方向 $(0, 1, -1)$ 完全盲视；预测库的信息质量取决于线性无关行空间秩与条件数 $\\kappa(G)$，而非简单堆砌提问数量。"
          }
        ]
      }
    ]
  });
})();
