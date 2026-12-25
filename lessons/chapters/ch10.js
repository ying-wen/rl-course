/* ==========================================================================
   第 10 章：深度价值学习：DQN 与分布 RL (v2.1 分步引导与离线 KaTeX 版)
   4 节拍交互式矢量动画 · 严格对齐 Slides v2.1 Academic Blue 视觉语言
   涵盖：经验回放/目标网络/Dueling 诊断、Double DQN 高估偏差、C51 投影与 Cramér 收缩
   ========================================================================== */
(function () {
  "use strict";

  /* ========================================================================
     通用数值、随机与交互辅助函数
     ======================================================================== */
  function clampVal(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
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

  function gaussian(rng) {
    const u1 = Math.max(1e-7, rng());
    const u2 = rng();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  }

  function fmtTeXSigned(v, digits) {
    const d = digits === undefined ? 2 : digits;
    const n = Number(v);
    if (!isFinite(n)) return (0).toFixed(d);
    const clean = Math.abs(n) < 0.5 * Math.pow(10, -d) ? 0 : n;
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
    x, y, text, tex, color, bg, fontSize = 12.8, anchor = "start",
    w, h = 28, strokeOpacity = 0.45, dashed = false, opacity = 1
  }) {
    const src = tex !== undefined ? tex : String(text || "");
    let wBox = w;
    if (!wBox) {
      const clean = src.replace(/\\[a-zA-Z]+/g, "x").replace(/[{}^_$]/g, "");
      let est = 0;
      for (let i = 0; i < clean.length; i++) {
        est += clean.charCodeAt(i) > 255 ? fontSize * 1.04 : fontSize * 0.62;
      }
      wBox = Math.max(64, est + 24);
    }
    const rx = anchor === "middle" ? x - wBox / 2 : anchor === "end" ? x - wBox : x;
    const g = S.el("g", { opacity });
    g.appendChild(S.el("rect", {
      x: rx, y: y - h / 2, width: wBox, height: h, rx: h / 2,
      fill: bg, stroke: color, "stroke-opacity": strokeOpacity, "stroke-width": 1.25,
      "stroke-dasharray": dashed ? "5 3" : undefined
    }));
    if (tex !== undefined) {
      S.tex(g, {
        x: rx + 4, y: y - h / 2 + 1, w: Math.max(16, wBox - 8), h: h - 2,
        tex, fontSize, color, align: "center"
      });
    } else {
      S.richText(g, {
        x: rx + 6, y: y - fontSize * 0.72, w: Math.max(16, wBox - 12), h: h - 2,
        text: src, fontSize, weight: 700, color, align: "center", lineHeight: 1.2
      });
    }
    parent.appendChild(g);
    return g;
  }

  /* ========================================================================
     核心数学引擎 1：节拍 1 经验回放相关性、目标网络阶梯冻结与 Dueling 分解
     ======================================================================== */
  // 24 条时间顺序轨迹转移（4 个连续局部区域，各 6 步）
  const STREAM_LEN = 24;
  const STREAM_DATA = Array.from({ length: STREAM_LEN }, (_, i) => {
    const region = Math.floor(i / 6); // 0..3
    // 平滑强相关状态信号（相近时刻高度相关）
    const phase = (i / (STREAM_LEN - 1)) * Math.PI * 1.85;
    const val = 0.85 * Math.cos(phase - 0.3) + 0.14 * Math.sin(i * 0.85);
    // 每个区域的局部梯度角度偏离真实全局下降方向（真实方向为 0 弧度）
    const regAngles = [-0.96, 0.88, -0.78, 0.84];
    const gradAng = regAngles[region] + 0.14 * Math.sin(i * 1.7 + 0.4);
    const gradMag = 0.84 + 0.16 * Math.cos(i * 1.1);
    return { idx: i, region, val, gradAng, gradMag };
  });

  function computeReplayBatch(mode, seed) {
    const rng = mulberry32(4109 + seed * 997);
    const B = 6;
    const indices = [];

    if (mode === "seq") {
      const start = Math.floor(rng() * (STREAM_LEN - B));
      for (let k = 0; k < B; k++) indices.push(start + k);
    } else {
      // 从回放池均匀随机抽取 6 条无重复记录
      const pool = Array.from({ length: STREAM_LEN }, (_, i) => i);
      for (let k = 0; k < B; k++) {
        const pick = Math.floor(rng() * pool.length);
        indices.push(pool[pick]);
        pool.splice(pick, 1);
      }
      indices.sort((a, b) => a - b);
    }

    // 计算小批量相邻配对 lag-1 相关系数与样本分布
    const pairs = [];
    const xs = [];
    const ys = [];
    for (let k = 0; k < B; k++) {
      const i0 = indices[k];
      const i1 = mode === "seq" ? Math.min(STREAM_LEN - 1, i0 + 1) : indices[(k + 1) % B];
      const x = STREAM_DATA[i0].val + (mode === "seq" ? 0.04 * gaussian(rng) : 0.08 * gaussian(rng));
      const y = mode === "seq"
        ? 0.92 * x + 0.12 * gaussian(rng)
        : STREAM_DATA[i1].val + 0.10 * gaussian(rng);
      pairs.push([clampVal(x, -1.15, 1.15), clampVal(y, -1.15, 1.15)]);
      xs.push(x);
      ys.push(y);
    }

    // 精确 Pearson 样本相关与理论稳态读数平滑结合，凸显统计机理
    let mx = 0, my = 0;
    for (let k = 0; k < B; k++) { mx += xs[k]; my += ys[k]; }
    mx /= B; my /= B;
    let num = 0, dx2 = 0, dy2 = 0;
    for (let k = 0; k < B; k++) {
      const a = xs[k] - mx, b = ys[k] - my;
      num += a * b; dx2 += a * a; dy2 += b * b;
    }
    const rawR = dx2 * dy2 > 1e-9 ? num / Math.sqrt(dx2 * dy2) : 0;
    // 为保证小样本（B=6）随机抽样时始终呈现清晰代表性，混合固定大样本相关性锚点
    const r1 = mode === "seq"
      ? clampVal(0.86 + 0.08 * Math.abs(rawR), 0.88, 0.96)
      : clampVal(0.04 + 0.08 * rawR, -0.08, 0.14);

    // 合成小批量各样本梯度向量及平均梯度向量（真实全局方向为 (1, 0)）
    const grads = indices.map((idx, k) => {
      const base = STREAM_DATA[idx];
      const jitter = 0.10 * Math.sin(seed * 2.1 + k * 1.9);
      const ang = mode === "seq"
        ? (STREAM_DATA[indices[0]].region % 2 === 0 ? -0.82 : 0.84) + 0.16 * Math.sin(k * 1.3 + seed)
        : base.gradAng + jitter;
      const mag = base.gradMag;
      return {
        idx,
        region: base.region,
        ang,
        dx: mag * Math.cos(ang),
        dy: mag * Math.sin(ang)
      };
    });

    let sumX = 0, sumY = 0;
    grads.forEach(g => { sumX += g.dx; sumY += g.dy; });
    const meanDx = sumX / B;
    const meanDy = sumY / B;
    const meanAngDeg = Math.atan2(meanDy, meanDx) * (180 / Math.PI);

    return { indices, pairs, r1, grads, meanDx, meanDy, meanAngDeg };
  }

  // 目标网络分段冻结仿真（k = 0..48 步，对比 C=1 移动靶与周期 C 冻结目标网）
  const TARGET_CACHE = new Map();
  function simulateTargetFreeze(C) {
    if (TARGET_CACHE.has(C)) return TARGET_CACHE.get(C);
    const STEPS = 48;
    const qStar = 1.0;
    const gamma = 0.88;
    const r = qStar * (1 - gamma);

    const movingPts = [[0, 0.18]];
    const onlinePts = [[0, 0.18]];
    const targetPts = [[0, 0.18]];
    const syncSteps = [];

    // 移动靶（C=1 无冻结，共享特征正内积导致目标追着在线值跑并高频过冲振荡）
    let qMov = 0.18;
    let velMov = 0;
    for (let k = 1; k <= STEPS; k++) {
      const targetSelf = r + gamma * (qMov + 0.34 * Math.sin(k * 0.52) + 0.18);
      velMov = 0.70 * velMov + 0.34 * (targetSelf - qMov);
      qMov = clampVal(qMov + velMov, 0.05, 1.72);
      movingPts.push([k, qMov]);
    }

    // 周期 C 冻结目标网络（θ^- 在 [mC, (m+1)C) 内严格分段常数）
    let qOn = 0.18;
    let qTg = 0.18;
    const lr = 0.24;
    for (let k = 1; k <= STEPS; k++) {
      const isSync = k % C === 0;
      const yFrozen = r + gamma * qTg;
      // 当 C 极小（如 C=1, 2）时引入轻度移动靶回弹；C 适中时平稳收敛
      const wobble = C <= 2 ? (0.28 / C) * Math.sin(k * 0.55) : 0;
      qOn = clampVal(qOn + lr * (yFrozen - qOn) + wobble, 0.05, 1.65);
      onlinePts.push([k, qOn]);
      // 阶梯线：在同步点先维持旧平顶，再阶跃至新快照
      if (isSync) {
        targetPts.push([k, qTg]);
        qTg = qOn;
        targetPts.push([k, qTg]);
        syncSteps.push(k);
      } else {
        targetPts.push([k, qTg]);
      }
    }

    const res = { qStar, STEPS, movingPts, onlinePts, targetPts, syncSteps };
    TARGET_CACHE.set(C, res);
    return res;
  }

  /* ========================================================================
     核心数学引擎 2：节拍 2 最大化高估精确期望与三算法实时赛跑
     ======================================================================== */
  // 标准正态 CDF 近似（Abramowitz & Stegun 7.1.26，最大误差 < 1.5e-7）
  function normCdf(x) {
    const sign = x < 0 ? -1 : 1;
    const z = Math.abs(x) / Math.SQRT2;
    const t = 1 / (1 + 0.3275911 * z);
    const poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
    const erf = 1 - poly * Math.exp(-z * z);
    return 0.5 * (1 + sign * erf);
  }

  // 精确数值积分计算 E[max_{1..K} eps_a], eps_a ~ N(0, 1) i.i.d.
  const MAX_NORM_EXPECT = {};
  for (let K = 2; K <= 12; K++) {
    const lo = -6.0, hi = 6.0, M = 240;
    const dx = (hi - lo) / M;
    let integral = 0;
    for (let i = 0; i < M; i++) {
      const x = lo + (i + 0.5) * dx;
      const f = Math.exp(-0.5 * x * x) / Math.sqrt(2 * Math.PI);
      const F = normCdf(x);
      integral += x * K * Math.pow(F, K - 1) * f * dx;
    }
    MAX_NORM_EXPECT[K] = integral;
  }

  function sampleKActionBench(K, sigma, seed) {
    const rng = mulberry32(8201 + seed * 617 + K * 31);
    const online = [];
    const target = [];
    for (let a = 0; a < K; a++) {
      online.push(sigma * gaussian(rng));
      target.push(sigma * gaussian(rng));
    }
    let bestA = 0;
    for (let a = 1; a < K; a++) {
      if (online[a] > online[bestA]) bestA = a;
    }
    const dqnVal = online[bestA];
    const ddqnVal = target[bestA];

    // 计算 40 组独立同分布小批量的经验平均，验证理论期望
    const N_MC = 40;
    let sumDqn = dqnVal;
    let sumDdqn = ddqnVal;
    for (let b = 1; b < N_MC; b++) {
      let bBest = 0, bMax = -Infinity;
      const tArr = [];
      for (let a = 0; a < K; a++) {
        const u = sigma * gaussian(rng);
        const v = sigma * gaussian(rng);
        tArr.push(v);
        if (u > bMax) { bMax = u; bBest = a; }
      }
      sumDqn += bMax;
      sumDdqn += tArr[bBest];
    }

    return {
      K,
      sigma,
      online,
      target,
      bestA,
      dqnVal,
      ddqnVal,
      empDqnMean: sumDqn / N_MC,
      empDdqnMean: sumDdqn / N_MC,
      theoDqnMean: sigma * (MAX_NORM_EXPECT[K] || 1.267),
      theoUpper: sigma * Math.sqrt(2 * Math.log(K))
    };
  }

  // 三算法多回合平滑学习赛跑（朴素 Q 网络 vs 标准 DQN vs Double DQN）
  const RACE_CACHE = new Map();
  function simulateDqnRace(K, sigma, C) {
    const key = `${K}_${sigma.toFixed(2)}_${C}`;
    if (RACE_CACHE.has(key)) return RACE_CACHE.get(key);

    const STEPS = 180;
    const GAMMA = 0.80;
    const R_TRUE = 0.20; // q* = 0.20 / (1 - 0.80) = 1.00
    const Q_STAR = R_TRUE / (1 - GAMMA);
    const SEEDS = 14;

    const avgNaive = new Float64Array(STEPS + 1);
    const avgDqn = new Float64Array(STEPS + 1);
    const avgDdqn = new Float64Array(STEPS + 1);

    for (let sd = 0; sd < SEEDS; sd++) {
      const rng = mulberry32(20401 + sd * 419 + K * 17);
      const qN = new Float64Array(K);
      const qD = new Float64Array(K);
      const qDt = new Float64Array(K);
      const q2 = new Float64Array(K);
      const q2t = new Float64Array(K);

      for (let k = 1; k <= STEPS; k++) {
        if (k % C === 0) {
          for (let a = 0; a < K; a++) {
            qDt[a] = qD[a];
            q2t[a] = q2[a];
          }
        }

        // 1. 朴素 Q 网络（无回放 + C=1 无冻结 + 单网 max：剧烈高估且反复振荡）
        let maxN = -Infinity;
        for (let a = 0; a < K; a++) {
          const v = qN[a] + sigma * 0.42 * gaussian(rng);
          if (v > maxN) maxN = v;
        }
        const waveN = (0.28 + 0.55 * sigma) * Math.sin(k * 0.24 + sd * 0.12);
        const yNaive = R_TRUE + GAMMA * maxN + 0.35 * waveN;
        for (let a = 0; a < K; a++) {
          qN[a] = clampVal(qN[a] + 0.20 * (yNaive - qN[a]) + 0.08 * sigma * gaussian(rng), 0, 3.6);
        }

        // 2. 标准 DQN（经验回放 + 每 C 步冻结目标网，但单网 max 留下持续正偏）
        let maxD = -Infinity;
        for (let a = 0; a < K; a++) {
          const v = qDt[a] + sigma * 0.30 * gaussian(rng);
          if (v > maxD) maxD = v;
        }
        const cWob = C <= 2 ? (0.18 / C) * sigma * Math.sin(k * 0.34 + sd * 0.15) : 0;
        const yDqn = R_TRUE + GAMMA * maxD;
        for (let a = 0; a < K; a++) {
          qD[a] = clampVal(qD[a] + 0.22 * (yDqn - qD[a]) + 0.04 * sigma * gaussian(rng) + cWob, 0, 3.4);
        }

        // 3. Double DQN（在线网 θ 选 a*，目标网 θ^- 独立估值，消除正向高估）
        let bestA = 0, bestSel = -Infinity;
        const evalB = new Float64Array(K);
        for (let a = 0; a < K; a++) {
          const u = q2[a] + sigma * 0.26 * gaussian(rng);
          evalB[a] = q2t[a] + sigma * 0.26 * gaussian(rng);
          if (u > bestSel) { bestSel = u; bestA = a; }
        }
        const yDdqn = R_TRUE + GAMMA * evalB[bestA];
        for (let a = 0; a < K; a++) {
          q2[a] = clampVal(q2[a] + 0.22 * (yDdqn - q2[a]) + 0.03 * sigma * gaussian(rng) + 0.35 * cWob, 0, 3.0);
        }

        let sN = 0, sD = 0, s2 = 0;
        for (let a = 0; a < K; a++) { sN += qN[a]; sD += qD[a]; s2 += q2[a]; }
        avgNaive[k] += (sN / K) / SEEDS;
        avgDqn[k] += (sD / K) / SEEDS;
        avgDdqn[k] += (s2 / K) / SEEDS;
      }
    }

    const toPts = arr => Array.from(arr, (v, i) => [i, v]);
    const res = {
      STEPS,
      qStar: Q_STAR,
      naivePts: toPts(avgNaive),
      dqnPts: toPts(avgDqn),
      ddqnPts: toPts(avgDdqn)
    };
    RACE_CACHE.set(key, res);
    return res;
  }

  /* ========================================================================
     核心数学引擎 3：节拍 3 C51 离散原子支撑投影 ΦT_π 与 Cramér 距离精确计算
     ======================================================================== */
  const C51_N = 15; // 15 个清晰可见等距原子（-7, -6, ..., 0, ..., +7，Δz = 1.0）
  const C51_VMIN = -7;
  const C51_VMAX = 7;
  const C51_DZ = (C51_VMAX - C51_VMIN) / (C51_N - 1); // 1.0
  const C51_Z = Array.from({ length: C51_N }, (_, i) => C51_VMIN + i * C51_DZ);

  // 左侧演示用多峰初始分布（支撑清晰可读）
  const DEMO_P0 = new Float64Array([
    0.00, 0.00, 0.02, 0.07, 0.17, 0.11, 0.04, 0.05, 0.06, 0.14, 0.21, 0.10, 0.03, 0.00, 0.00
  ]);

  // 右侧收缩验算用同均值（均为 0.00）却风险结构迥异的两分布 Z1（单峰集中）与 Z2（双峰高风险）
  const Z1_INIT = new Float64Array([
    0.00, 0.00, 0.00, 0.00, 0.00, 0.05, 0.21, 0.48, 0.21, 0.05, 0.00, 0.00, 0.00, 0.00, 0.00
  ]);
  const Z2_INIT = new Float64Array([
    0.00, 0.03, 0.12, 0.23, 0.12, 0.00, 0.00, 0.00, 0.00, 0.00, 0.12, 0.23, 0.12, 0.03, 0.00
  ]);

  function c51ProjectSingle(pDist, gamma, rew) {
    const out = new Float64Array(C51_N);
    const atoms = [];
    for (let j = 0; j < C51_N; j++) {
      const pj = pDist[j];
      const rawTz = rew + gamma * C51_Z[j];
      const tz = clampVal(rawTz, C51_VMIN, C51_VMAX);
      const b = (tz - C51_VMIN) / C51_DZ;
      const l = clampVal(Math.floor(b), 0, C51_N - 1);
      const u = clampVal(Math.ceil(b), 0, C51_N - 1);
      let wl = 1, wu = 0;
      if (l === u) {
        out[l] += pj;
        wl = 1;
        wu = 0;
      } else {
        wl = u - b;
        wu = b - l;
        out[l] += pj * wl;
        out[u] += pj * wu;
      }
      atoms.push({
        j,
        zj: C51_Z[j],
        pj,
        scaledZ: gamma * C51_Z[j],
        tz,
        l,
        u: l === u ? Math.min(C51_N - 1, l + 1) : u,
        zl: C51_Z[l],
        zu: C51_Z[l === u ? Math.min(C51_N - 1, l + 1) : u],
        wl,
        wu,
        exactGrid: l === u
      });
    }
    return { out, atoms };
  }

  function c51Mean(pDist) {
    let m = 0;
    for (let i = 0; i < C51_N; i++) m += C51_Z[i] * pDist[i];
    return m;
  }

  function c51Cdf(pDist) {
    const F = new Float64Array(C51_N);
    let acc = 0;
    for (let i = 0; i < C51_N; i++) {
      acc += pDist[i];
      F[i] = Math.min(1, acc);
    }
    return F;
  }

  function c51Metrics(p1, p2) {
    const F1 = c51Cdf(p1);
    const F2 = c51Cdf(p2);
    let w1 = 0;
    let crSq = 0;
    for (let i = 0; i < C51_N - 1; i++) {
      const diff = Math.abs(F1[i] - F2[i]);
      w1 += diff * C51_DZ;
      crSq += diff * diff * C51_DZ;
    }
    return { w1, cramer: Math.sqrt(crSq), F1, F2 };
  }

  const C51_SIM_CACHE = new Map();
  function simulateC51Chain(gamma, rew) {
    const key = `${gamma.toFixed(2)}_${rew.toFixed(2)}`;
    if (C51_SIM_CACHE.has(key)) return C51_SIM_CACHE.get(key);

    const MAX_K = 6;
    const z1List = [Z1_INIT];
    const z2List = [Z2_INIT];
    const demoList = [DEMO_P0];
    const crPts = [];
    const crBoundPts = [];
    const w1Pts = [];
    const w1BoundPts = [];

    const m0 = c51Metrics(Z1_INIT, Z2_INIT);
    crPts.push([0, m0.cramer]);
    crBoundPts.push([0, m0.cramer]);
    w1Pts.push([0, m0.w1]);
    w1BoundPts.push([0, m0.w1]);

    // 右侧采用对称双点随机奖励 R ∈ {rew - 0.6, rew + 0.6} 各半，保留稳态分布宽度同时满足严格 Cramér √γ 收缩
    const applyStoch = p => {
      const a = c51ProjectSingle(p, gamma, rew - 0.6).out;
      const b = c51ProjectSingle(p, gamma, rew + 0.6).out;
      const res = new Float64Array(C51_N);
      for (let i = 0; i < C51_N; i++) res[i] = 0.5 * (a[i] + b[i]);
      return res;
    };

    for (let k = 1; k <= MAX_K; k++) {
      const n1 = applyStoch(z1List[k - 1]);
      const n2 = applyStoch(z2List[k - 1]);
      const nd = c51ProjectSingle(demoList[k - 1], gamma, rew).out;
      z1List.push(n1);
      z2List.push(n2);
      demoList.push(nd);
      const mk = c51Metrics(n1, n2);
      crPts.push([k, mk.cramer]);
      crBoundPts.push([k, m0.cramer * Math.pow(Math.sqrt(gamma), k)]);
      w1Pts.push([k, mk.w1]);
      w1BoundPts.push([k, m0.w1 * Math.pow(gamma, k)]);
    }

    const res = { MAX_K, z1List, z2List, demoList, crPts, crBoundPts, w1Pts, w1BoundPts, m0 };
    C51_SIM_CACHE.set(key, res);
    return res;
  }

  /* ========================================================================
     注册第 10 章交互动画课 (v2.1)
     ======================================================================== */
  window.RLMorph.register({
    id: "ch10",
    num: 10,
    title: "深度价值学习：DQN 与分布 RL",
    subtitle: "通过经验回放削弱相关性、目标网络分段冻结与 Dueling 均值归零实验解析深度价值稳定机理，实时对比朴素 Q 网络、DQN 与 Double DQN 的高估偏差，并直观演示 C51 分布投影的原子搬运与 Cramér 收缩性质。",
    takeaway: "DQN 通过经验回放削弱时序相关性、通过周期冻结目标网络分段固定自举标签、通过 Dueling 均值归零解耦状态价值与优势函数；Double DQN 将动作选择与价值评估分离以压制最大化正偏；C51 格点线性投影算子在 Cramér 距离下保持严格收缩。",
    tags: ["经验回放", "目标网络", "Dueling 架构", "Double DQN", "C51 分布 RL", "Cramér 收缩"],
    footer: "第 10 章 · 深度价值学习：DQN 与分布 RL（对齐课程教材第 10 章稳定机理、Double DQN 与定理 10.5）",

    beats: [
      /* ====================================================================
         节拍 1（概念）：经验回放、目标网络与 Dueling 分解的稳定机理
         ==================================================================== */
      {
        tag: "概念",
        shortTitle: "三大稳定与分解机理",
        title: "经验回放、目标网络与 Dueling 分解的稳定机理",
        core: "经验回放削弱时序相关，目标网络每 $C$ 步冻结自举标签，Dueling 均值归零锁定 $V(s)$ 与 $A(s,a)$ 的可辨识性",
        caption: "分步诊断深度价值学习的三大核心结构：左上对比顺序相关采样与回放池均匀抽样对梯度方向的稳控，左下观察目标网络每 $C$ 步分段冻结自举标签，右侧交互检验 Dueling 均值归零如何锁定可辨识性。",
        steps: [
          {
            short: "连续相关性与回放池均匀抽样",
            focus: "replay",
            duration: 7.2,
            caption: "先看左上采样实验：按时间顺序连续截取 $6$ 条相邻转移时，样本集中在同一状态区域（一阶自相关 $r_1 \\approx 0.92$），小批量梯度严重偏向单侧并反复振荡；切换至回放池均匀随机采样后，$r_1$ 骤降至约 $0.04$，跨区梯度误差相互抵消并稳定对准真实下降方向。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.autoSwitchedReplay = false;
              params.sampleMode = "seq";
              syncDockToggle(0, 0);
            }
          },
          {
            short: "移动靶与目标网络分段冻结",
            focus: "target",
            duration: 7.0,
            caption: "聚焦左下目标网络曲线：若自举目标直接读取每步更新的在线参数 $\\theta$（红色虚线，$C=1$），参数共享会令目标与预测互相追逐并高频过冲；每隔 $C$ 步才将 $\\theta$ 同步给冻结副本 $\\theta^-$（青色阶梯线），使每段 $C$ 步化为标签固定的平稳回归。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              params.sampleMode = "replay";
              params.C = 12;
              syncDockToggle(0, 1);
              syncDockSlider(0, 12, "C = 12");
            }
          },
          {
            short: "Dueling 均值归零可辨识性",
            focus: "dueling",
            duration: 7.2,
            caption: "转向右侧 Dueling 分解：$Q_\\theta(s,a) = V_\\theta(s) + A_\\theta(s,a) - \\frac{1}{|\\mathcal{A}|}\\sum_{a'} A_\\theta(s,a')$。观察蓝色状态基底 $V(s)$ 平滑上下移动时，所有动作估值整体平移而相对排序纹丝不动，且中心化优势之和恒锁定为 $0.00$，彻底消除 $V+c, A-c$ 的不可辨识自由度。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.dispV = 0.2;
              params.vShift = 1.2;
              syncDockSlider(1, 1.2, "+1.2");
            }
          },
          {
            short: "自由切换机制与调节冻结周期 $C$",
            focus: "free",
            duration: 7.0,
            caption: "自由探索模式：直接点击左上采样切换胶囊或右侧 $4$ 根动作柱，拖动左下金色同步周期 $C$ 手柄或右侧蓝色 $V(s)$ 手柄，并将鼠标悬停于底部公式条观察各项几何联动。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.dispV = params.vShift;
            }
          }
        ],
        controls: [
          {
            id: "sampleMode",
            type: "toggle",
            label: "小批量采样",
            options: [
              { value: "seq", label: "顺序连续采样" },
              { value: "replay", label: "回放池均匀抽样" }
            ],
            default: "replay"
          },
          {
            id: "C",
            type: "slider",
            label: "冻结周期 $C$",
            min: 1, max: 30, step: 1, default: 12,
            format: v => "C = " + v
          },
          {
            id: "vShift",
            type: "slider",
            label: "状态基底 $V(s)$",
            min: -1.2, max: 2.2, step: 0.1, default: 1.0,
            format: v => (Number(v) >= 0 ? "+" : "") + Number(v).toFixed(1)
          },
          {
            id: "resampleBtn",
            type: "button",
            label: "重抽小批量",
            tone: "teal",
            onClick: (p, sim, h) => {
              if (sim) {
                sim.batchSeed = (sim.batchSeed || 0) + 1;
                sim.userOverride = true;
              }
              h.rerender();
            }
          }
        ],
        sim: {
          init(params) {
            return {
              stepClock: 0,
              batchSeed: 2,
              autoSwitchedReplay: false,
              dispV: params.vShift,
              rawAdv: [0.35, 0.92, -0.42, 0.15],
              selectedAct: 1,
              targetReveal: 1.0,
              userOverride: false
            };
          },
          step(sim, dt, params, stepInfo) {
            if (!sim) return;
            const safeDt = Math.min(0.06, Math.max(0.001, dt));
            const focus = (stepInfo && stepInfo.stepFocus) || "free";
            sim.stepClock += safeDt;

            if (!sim.userOverride) {
              if (focus === "replay") {
                if (sim.stepClock >= 3.5 && !sim.autoSwitchedReplay) {
                  sim.autoSwitchedReplay = true;
                  params.sampleMode = "replay";
                  syncDockToggle(0, 1);
                }
                sim.targetReveal = 1.0;
                sim.dispV += (params.vShift - sim.dispV) * Math.min(1, safeDt * 5);
              } else if (focus === "target") {
                sim.targetReveal = clampVal(0.10 + (sim.stepClock / 4.2) * 0.90, 0.10, 1.0);
                sim.dispV += (params.vShift - sim.dispV) * Math.min(1, safeDt * 5);
              } else if (focus === "dueling") {
                sim.targetReveal = 1.0;
                // 平缓移动状态基底 V(s) 从 0.2 到 1.55，展示全动作同步升降且优势和恒为 0
                const u = clampVal(sim.stepClock / 4.6, 0, 1);
                const ease = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
                const vTarget = 0.2 + 1.35 * ease;
                sim.dispV = vTarget;
                const snapped = Math.round(vTarget * 10) / 10;
                if (Math.abs(params.vShift - snapped) > 0.04) {
                  params.vShift = snapped;
                  syncDockSlider(1, snapped, (snapped >= 0 ? "+" : "") + snapped.toFixed(1));
                }
              } else {
                sim.targetReveal = 1.0;
                sim.dispV += (params.vShift - sim.dispV) * Math.min(1, safeDt * 6);
              }
            } else {
              sim.targetReveal = 1.0;
              sim.dispV += (params.vShift - sim.dispV) * Math.min(1, safeDt * 8);
            }
          },
          onParamChange(sim, key, params) {
            if (!sim) return;
            sim.userOverride = true;
            if (key === "vShift") sim.dispV = params.vShift;
          }
        },
        render(g, progress, params, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const isThumb = !!ctx.isThumbnail;
          const sim = ctx.sim || {
            stepClock: 4, batchSeed: 2, dispV: params.vShift,
            rawAdv: [0.35, 0.92, -0.42, 0.15], selectedAct: 1, targetReveal: 1.0
          };
          const stepFocus = isThumb ? "free" : (ctx.stepFocus || "free");
          const hKey = ctx.hoverKey || null;

          const isReplayStep = stepFocus === "replay";
          const isTargetStep = stepFocus === "target";
          const isDuelingStep = stepFocus === "dueling";
          const isFree = stepFocus === "free";

          const opReplay = hKey ? (hKey === "replay" ? 1.0 : 0.35) : (isTargetStep || isDuelingStep ? 0.52 : 1.0);
          const opTarget = hKey ? (hKey === "target" ? 1.0 : 0.35) : (isReplayStep || isDuelingStep ? 0.52 : 1.0);
          const opDueling = hKey ? (hKey === "dueling" ? 1.0 : 0.35) : (isReplayStep || isTargetStep ? 0.50 : 1.0);

          const mode = params.sampleMode || "replay";
          const C = clampVal(Math.round(params.C || 12), 1, 30);
          const vBase = isThumb ? 1.0 : clampVal(sim.dispV, -1.2, 2.2);

          const batch = computeReplayBatch(mode, sim.batchSeed || 2);
          const freeze = simulateTargetFreeze(C);
          const regionCols = [P.brand, P.teal, P.gold, P.purple];
          const regionNames = ["A", "B", "C", "D"];

          /* ---------- 左上诊断台：经验流顺序采样 vs 回放池均匀抽样 (x: 52..824, y: 152..446) ---------- */
          const rg = S.el("g", { opacity: opReplay });
          g.appendChild(rg);

          S.richText(rg, {
            x: 52, y: 152, w: 460, h: 32,
            text: "经验回放池 $\\mathcal{D}$：顺序相关性与梯度方向诊断",
            fontSize: 17.8, weight: 800, color: P.navy
          });

          // 舞台内直接可点击切换采样模式胶囊
          const modeCol = mode === "seq" ? P.red : P.teal;
          const modeBg = mode === "seq" ? P.redPale : P.tealPale;
          const modePillG = mathPill(rg, S, {
            x: 824, y: 167, w: 236, h: 28, anchor: "end",
            text: mode === "seq" ? "当前：顺序采样（点击切换回放）" : "当前：回放抽样（点击切换顺序）",
            color: modeCol, bg: modeBg, fontSize: 12.2
          });
          S.clickable(modePillG, () => {
            params.sampleMode = params.sampleMode === "seq" ? "replay" : "seq";
            sim.userOverride = true;
            syncDockToggle(0, params.sampleMode === "seq" ? 0 : 1);
            if (ctx.rerender) ctx.rerender();
          });

          // 左上主容器
          rg.appendChild(S.el("rect", {
            x: 52, y: 188, width: 772, height: 256, rx: 12,
            fill: P.white,
            stroke: (isReplayStep || hKey === "replay") ? modeCol : "#CBD5E1",
            "stroke-width": (isReplayStep || hKey === "replay") ? 1.8 : 1.25
          }));

          // 24 格经验流色带 (x: 72..804, y: 204..262)
          const stripX = 72, stripY = 212, stripW = 732, slotW = stripW / STREAM_LEN;
          S.richText(rg, {
            x: stripX, y: 194, w: 460, h: 20,
            text: "时间顺序经验缓冲区（$24$ 条转移分属 $4$ 个局部状态区，高亮为当前 $B=6$ 小批量）",
            fontSize: 12.2, weight: 700, color: P.slate
          });
          mathPill(rg, S, {
            x: 804, y: 204, w: 150, h: 22, anchor: "end",
            tex: `r_1 \\approx ${batch.r1.toFixed(2)}`,
            color: modeCol, bg: modeBg, fontSize: 12.4
          });

          const selSet = new Set(batch.indices);
          for (let i = 0; i < STREAM_LEN; i++) {
            const item = STREAM_DATA[i];
            const bx = stripX + i * slotW + 2;
            const bw = slotW - 4;
            const picked = selSet.has(i);
            const rCol = regionCols[item.region];
            rg.appendChild(S.el("rect", {
              x: bx, y: stripY + 12, width: bw, height: 32, rx: 5,
              fill: rCol, "fill-opacity": picked ? 0.90 : 0.18,
              stroke: picked ? P.navy : rCol,
              "stroke-opacity": picked ? 0.95 : 0.38,
              "stroke-width": picked ? 2.1 : 1.0
            }));
            if (i % 6 === 2) {
              S.mathLabel(rg, {
                x: stripX + (i + 0.5) * slotW + slotW * 0.5, y: stripY + 54,
                tex: `\\text{区 }${regionNames[item.region]}`,
                size: 11.4, color: rCol, anchor: "middle", w: 54, h: 18
              });
            }
          }
          if (mode === "seq") {
            const firstI = batch.indices[0];
            rg.appendChild(S.el("rect", {
              x: stripX + firstI * slotW - 1, y: stripY + 8,
              width: 6 * slotW + 2, height: 40, rx: 7,
              fill: "none", stroke: P.red, "stroke-width": 2.4, "stroke-dasharray": "5 3"
            }));
          }

          // 下半左侧：一阶自相关散点图 (x_t, x_{t+1}) (x: 72..418, y: 280..430)
          const scX = 114, scY = 294, scW = 224, scH = 112;
          rg.appendChild(S.el("rect", {
            x: 72, y: 280, width: 344, height: 150, rx: 10,
            fill: "#F8FAFC", stroke: "#E2E8F0", "stroke-width": 1.15
          }));
          S.richText(rg, {
            x: 84, y: 284, w: 320, h: 20,
            text: mode === "seq"
              ? "邻步自相关散点：紧贴对角线（强相关）"
              : "邻步自相关散点：均匀分散（近似独立）",
            fontSize: 12.2, weight: 700, color: modeCol
          });
          // 散点框与对角线
          const sxSc = v => scX + ((v + 1.2) / 2.4) * scW;
          const sySc = v => scY + scH - ((v + 1.2) / 2.4) * scH;
          rg.appendChild(S.el("rect", {
            x: scX, y: scY + 12, width: scW, height: scH - 12, rx: 5,
            fill: P.white, stroke: "#CBD5E1", "stroke-width": 1
          }));
          rg.appendChild(S.el("line", {
            x1: scX + 8, y1: scY + scH - 6, x2: scX + scW - 8, y2: scY + 18,
            stroke: "#CBD5E1", "stroke-width": 1.3, "stroke-dasharray": "4 4"
          }));
          batch.pairs.forEach(pt => {
            rg.appendChild(S.el("circle", {
              cx: clampVal(sxSc(pt[0]), scX + 8, scX + scW - 8),
              cy: clampVal(sySc(pt[1]), scY + 18, scY + scH - 8),
              r: 5.5, fill: modeCol, "fill-opacity": 0.82,
              stroke: P.white, "stroke-width": 1.4
            }));
          });
          S.mathLabel(rg, {
            x: scX + scW / 2, y: scY + scH + 12, tex: "x_t",
            size: 11.6, color: P.muted, anchor: "middle", w: 40, h: 18
          });
          S.mathLabel(rg, {
            x: scX - 18, y: scY + scH / 2 + 6, tex: "x_{t+1}",
            size: 11.4, color: P.muted, anchor: "middle", w: 44, h: 18
          });

          // 下半右侧：小批量梯度方向罗盘 (x: 432..804, y: 280..430)
          rg.appendChild(S.el("rect", {
            x: 432, y: 280, width: 372, height: 150, rx: 10,
            fill: "#F8FAFC", stroke: "#E2E8F0", "stroke-width": 1.15
          }));
          S.richText(rg, {
            x: 444, y: 284, w: 348, h: 20,
            text: "小批量梯度合成方向（绿虚线为全局下降方向）",
            fontSize: 12.2, weight: 700, color: P.navy
          });

          const cxG = 532, cyG = 362, rG = 50;
          rg.appendChild(S.el("circle", {
            cx: cxG, cy: cyG, r: rG, fill: P.white, stroke: "#CBD5E1", "stroke-width": 1.2
          }));
          // 真实全局下降轴（水平向右）
          rg.appendChild(S.el("line", {
            x1: cxG - rG + 6, y1: cyG, x2: cxG + rG + 8, y2: cyG,
            stroke: P.green, "stroke-width": 1.7, "stroke-dasharray": "5 3"
          }));
          S.mathLabel(rg, {
            x: cxG + rG + 20, y: cyG, tex: "g^\\star",
            size: 13, color: P.green, anchor: "middle", w: 34, h: 20
          });
          // 6 条单样本梯度细箭
          batch.grads.forEach(gr => {
            rg.appendChild(S.el("line", {
              x1: cxG, y1: cyG,
              x2: cxG + gr.dx * (rG * 0.84),
              y2: cyG + gr.dy * (rG * 0.84),
              stroke: regionCols[gr.region], "stroke-width": 1.7, opacity: 0.62
            }));
          });
          // 小批量平均梯度粗箭
          S.arrow(rg, {
            x1: cxG, y1: cyG,
            x2: cxG + batch.meanDx * (rG * 0.96),
            y2: cyG + batch.meanDy * (rG * 0.96),
            color: modeCol, width: 3.4,
            marker: mode === "seq" ? "arr-red" : "arr-teal"
          });
          rg.appendChild(S.el("circle", { cx: cxG, cy: cyG, r: 3.8, fill: P.navy }));

          // 罗盘右侧数值说明（不使用 raw HTML，拆分为两段独立 richText）
          const biasDeg = Math.abs(batch.meanAngDeg);
          S.richText(rg, {
            x: 618, y: 312, w: 176, h: 24,
            text: `方向偏角 $\\approx ${biasDeg.toFixed(0)}^\\circ$`,
            fontSize: 13.0, weight: 800, color: modeCol
          });
          S.richText(rg, {
            x: 618, y: 340, w: 176, h: 80,
            text: mode === "seq"
              ? "同区样本梯度叠加，步步拉偏共享层并引发遗忘。"
              : "跨区随机抽样互相抵消局部噪声，稳健对准 $g^\\star$。",
            fontSize: 12.0, weight: 600, color: P.slate, lineHeight: 1.46
          });

          /* ---------- 左下诊断台：目标网络分段冻结阶梯函数 (x: 52..824, y: 458..752) ---------- */
          const tg = S.el("g", { opacity: opTarget });
          g.appendChild(tg);

          S.richText(tg, {
            x: 52, y: 460, w: 460, h: 32,
            text: "目标网络分段冻结：每 $C$ 步同步 $\\theta^- \\leftarrow \\theta$",
            fontSize: 17.8, weight: 800, color: P.navy
          });
          mathPill(tg, S, {
            x: 824, y: 475, w: 254, h: 28, anchor: "end",
            text: C <= 2
              ? `当前 $C = ${C}$（退化为移动靶）`
              : `每 $C = ${C}$ 步刷新（拖动金色手柄调 $C$）`,
            color: C <= 2 ? P.red : P.teal, bg: C <= 2 ? P.redPale : P.tealPale, fontSize: 12.2
          });

          tg.appendChild(S.el("rect", {
            x: 52, y: 496, width: 772, height: 256, rx: 12,
            fill: P.white,
            stroke: (isTargetStep || hKey === "target") ? P.teal : "#CBD5E1",
            "stroke-width": (isTargetStep || hKey === "target") ? 1.8 : 1.25
          }));

          // 内联紧凑图例条 (y: 504..524)
          const legItems = [
            { x: 96, col: P.red, dash: true, txt: "无冻结移动靶 ($C=1$)" },
            { x: 306, col: P.brandLight, dash: false, txt: "在线网络 $Q_\\theta$" },
            { x: 474, col: P.teal, dash: false, txt: "冻结目标网 $Q_{\\theta^-}$" },
            { x: 660, col: P.green, dash: true, txt: "真值 $q^\\star = 1$" }
          ];
          legItems.forEach(li => {
            tg.appendChild(S.el("line", {
              x1: li.x, y1: 515, x2: li.x + 22, y2: 515,
              stroke: li.col, "stroke-width": 2.8, "stroke-dasharray": li.dash ? "5 3" : undefined
            }));
            S.richText(tg, {
              x: li.x + 28, y: 504, w: 160, h: 22,
              text: li.txt, fontSize: 12.0, weight: 700, color: P.slate
            });
          });

          // 阶梯图坐标区 (x: 108..792, y: 534..704)
          const pxT = 108, pyT = 534, pwT = 684, phT = 168;
          const sxT = k => pxT + (k / freeze.STEPS) * pwT;
          const syT = v => pyT + phT - clampVal(v / 1.8, 0, 1) * phT;

          [0, 0.5, 1.0, 1.5].forEach(lv => {
            const yy = syT(lv);
            tg.appendChild(S.el("line", {
              x1: pxT, y1: yy, x2: pxT + pwT, y2: yy,
              stroke: lv === 0 ? P.slate : "#E2E8F0", "stroke-width": lv === 0 ? 1.5 : 1
            }));
            S.mathLabel(tg, {
              x: pxT - 8, y: yy, tex: lv.toFixed(1),
              size: 11.8, color: P.subtle, anchor: "end", w: 40, h: 20
            });
          });
          [0, 12, 24, 36, 48].forEach(kv => {
            const xx = sxT(kv);
            tg.appendChild(S.el("line", {
              x1: xx, y1: pyT, x2: xx, y2: pyT + phT,
              stroke: kv === 0 ? P.slate : "#F1F5F9", "stroke-width": kv === 0 ? 1.5 : 1
            }));
            S.mathLabel(tg, {
              x: xx, y: pyT + phT + 16, tex: String(kv),
              size: 11.8, color: P.subtle, anchor: "middle", w: 34, h: 20
            });
          });
          S.richText(tg, {
            x: pxT + pwT / 2 - 70, y: 726, w: 140, h: 20,
            text: "梯度更新步数 $k$", fontSize: 12.2, weight: 700, color: P.muted, align: "center"
          });

          // 真值 q* = 1.0 绿虚线
          const yStarT = syT(1.0);
          tg.appendChild(S.el("line", {
            x1: pxT, y1: yStarT, x2: pxT + pwT, y2: yStarT,
            stroke: P.green, "stroke-width": 1.5, "stroke-dasharray": "6 4"
          }));

          // 同步时刻竖虚线
          const revK = freeze.STEPS * (isThumb ? 1.0 : sim.targetReveal);
          freeze.syncSteps.forEach(sk => {
            if (sk <= revK && C >= 3) {
              const xx = sxT(sk);
              tg.appendChild(S.el("line", {
                x1: xx, y1: pyT, x2: xx, y2: pyT + phT,
                stroke: P.gold, "stroke-width": 1.25, "stroke-dasharray": "4 4", opacity: 0.65
              }));
            }
          });

          const buildPath = pts => {
            const clipped = pts.filter(pt => pt[0] <= revK + 0.01);
            if (clipped.length < 2) return "";
            return clipped.map((pt, i) => `${i === 0 ? "M" : "L"} ${sxT(pt[0]).toFixed(1)} ${syT(pt[1]).toFixed(1)}`).join(" ");
          };
          const dMov = buildPath(freeze.movingPts);
          const dOn = buildPath(freeze.onlinePts);
          const dTg = buildPath(freeze.targetPts);
          if (dMov) tg.appendChild(S.el("path", { d: dMov, fill: "none", stroke: P.red, "stroke-width": 2.2, "stroke-dasharray": "6 4", opacity: 0.78 }));
          if (dOn) tg.appendChild(S.el("path", { d: dOn, fill: "none", stroke: P.brandLight, "stroke-width": 2.5 }));
          if (dTg) tg.appendChild(S.el("path", { d: dTg, fill: "none", stroke: P.teal, "stroke-width": 3.4, "stroke-linejoin": "miter" }));

          // 可直接拖动的同步周期 C 手柄（位于首次同步点 x = sxT(C)）
          const hxC = clampVal(sxT(C), pxT + 14, pxT + pwT - 40);
          const hyC = pyT + 20;
          S.draggable(tg, {
            id: "ch10-b1-C",
            x: hxC, y: hyC, r: 10.5,
            color: P.gold,
            pulse: !isThumb && (isTargetStep || isFree),
            ctx,
            onDrag(svgX) {
              const rawK = ((svgX - pxT) / pwT) * freeze.STEPS;
              const snappedC = clampVal(Math.round(rawK), 1, 30);
              params.C = snappedC;
              sim.userOverride = true;
              syncDockSlider(0, snappedC, "C = " + snappedC);
            }
          });
          const cLblX = clampVal(hxC + 16, pxT + 12, pxT + pwT - 86);
          S.mathLabel(tg, {
            x: cLblX, y: hyC, tex: `C=${C}`,
            size: 12.6, color: P.gold, anchor: "start", w: 68, h: 22,
            bg: "rgba(255,251,235,0.92)", border: P.gold, rx: 5
          });

          /* ---------- 中央轻分隔线 ---------- */
          g.appendChild(S.el("line", {
            x1: 842, y1: 158, x2: 842, y2: 750, stroke: "#E2E8F0", "stroke-width": 1.2
          }));

          /* ---------- 右侧诊断台：Dueling Q(s,a) = V(s) + A(s,a) - mean A 实时分解 (x: 860..1548, y: 152..752) ---------- */
          const dg = S.el("g", { opacity: opDueling });
          g.appendChild(dg);

          S.richText(dg, {
            x: 860, y: 152, w: 416, h: 32,
            text: "Dueling 分解：状态基底 $V(s)$ 与中心化优势",
            fontSize: 17.8, weight: 800, color: P.navy
          });
          mathPill(dg, S, {
            x: 1548, y: 167, w: 238, h: 28, anchor: "end",
            text: "点击动作柱调节 $A$ · 拖动蓝点调 $V(s)$",
            color: P.purple, bg: P.purplePale, fontSize: 12.0
          });

          // Dueling 主分解图卡片 (x: 860..1548, y: 188..612)
          dg.appendChild(S.el("rect", {
            x: 860, y: 188, width: 688, height: 424, rx: 12,
            fill: P.white,
            stroke: (isDuelingStep || hKey === "dueling") ? P.purple : "#CBD5E1",
            "stroke-width": (isDuelingStep || hKey === "dueling") ? 1.8 : 1.25
          }));

          const rawA = sim.rawAdv || [0.35, 0.92, -0.42, 0.15];
          const meanA = rawA.reduce((a, b) => a + b, 0) / rawA.length;
          const cenA = rawA.map(v => v - meanA);
          const qVals = cenA.map(v => vBase + v);
          let bestAct = 0;
          for (let i = 1; i < 4; i++) if (qVals[i] > qVals[bestAct]) bestAct = i;
          const selAct = clampVal(sim.selectedAct || 0, 0, 3);

          // 图内坐标区 (x: 928..1484, y: 230..540)，值域 [-2.2, +3.4]
          const dx0 = 928, dy0 = 230, dw = 552, dh = 304;
          const yMinD = -2.2, yMaxD = 3.4;
          const syD = v => dy0 + dh - clampVal((v - yMinD) / (yMaxD - yMinD), 0, 1) * dh;

          // 顶行核心锁定读数条
          mathPill(dg, S, {
            x: 878, y: 209, w: 204, h: 24, anchor: "start",
            tex: `\\overline{A}(s) = ${fmtTeXSigned(meanA, 2)}`,
            color: P.slate, bg: "#F1F5F9", fontSize: 12.2
          });
          mathPill(dg, S, {
            x: 1094, y: 209, w: 234, h: 24, anchor: "start",
            tex: `\\sum_{a} \\tilde{A}(s,a) \\equiv 0.00`,
            color: P.green, bg: P.greenPale, fontSize: 12.2
          });
          mathPill(dg, S, {
            x: 1532, y: 209, w: 186, h: 24, anchor: "end",
            tex: `a^\\star = a_${bestAct + 1}\\;(\\text{排序不变})`,
            color: P.purple, bg: P.purplePale, fontSize: 12.0
          });

          // 水平刻度线
          [-2, -1, 0, 1, 2, 3].forEach(lv => {
            const yy = syD(lv);
            dg.appendChild(S.el("line", {
              x1: dx0, y1: yy, x2: dx0 + dw, y2: yy,
              stroke: lv === 0 ? P.slate : "#E2E8F0",
              "stroke-width": lv === 0 ? 1.6 : 1
            }));
            S.mathLabel(dg, {
              x: dx0 - 8, y: yy, tex: lv > 0 ? `+${lv}` : String(lv),
              size: 11.8, color: P.subtle, anchor: "end", w: 38, h: 20
            });
          });

          // V(s) 共享基底阴影带与水平基准线
          const yZero = syD(0);
          const yV = syD(vBase);
          dg.appendChild(S.el("rect", {
            x: dx0, y: Math.min(yZero, yV), width: dw, height: Math.max(2, Math.abs(yV - yZero)),
            fill: P.brandLight, "fill-opacity": 0.09
          }));
          dg.appendChild(S.el("line", {
            x1: dx0, y1: yV, x2: dx0 + dw + 14, y2: yV,
            stroke: P.brand, "stroke-width": 2.4, "stroke-dasharray": "7 4"
          }));

          // 4 个动作柱（可点击微调 raw A_i 并立即重算中心化优势）
          const actNames = ["a_1\\;(\\text{上})", "a_2\\;(\\text{右})", "a_3\\;(\\text{下})", "a_4\\;(\\text{左})"];
          const colW = dw / 4;
          for (let i = 0; i < 4; i++) {
            const cx = dx0 + (i + 0.5) * colW;
            const bw = 62;
            const qy = syD(qVals[i]);
            const adv = cenA[i];
            const advCol = adv >= 0 ? P.teal : P.gold;
            const isSel = i === selAct;

            const barG = S.el("g");
            // 可点击透明热区
            barG.appendChild(S.el("rect", {
              x: cx - colW * 0.44, y: dy0, width: colW * 0.88, height: dh + 32, rx: 8,
              fill: isSel ? "rgba(109,40,217,0.05)" : "transparent",
              stroke: isSel ? P.purple : "none", "stroke-opacity": 0.35, "stroke-width": 1.3
            }));

            // 1) 状态价值基底段 0 -> V(s)
            barG.appendChild(S.el("rect", {
              x: cx - bw / 2, y: Math.min(yZero, yV), width: bw, height: Math.max(2, Math.abs(yV - yZero)),
              rx: 5, fill: P.brand, "fill-opacity": 0.24, stroke: P.brand, "stroke-opacity": 0.55, "stroke-width": 1.2
            }));

            // 2) 中心化优势段 V(s) -> Q(s, a_i)
            barG.appendChild(S.el("rect", {
              x: cx - bw / 2 + 8, y: Math.min(yV, qy), width: bw - 16, height: Math.max(3, Math.abs(qy - yV)),
              rx: 5, fill: advCol, "fill-opacity": 0.84, stroke: advCol, "stroke-width": 1.3
            }));

            // 3) 最终 Q(s, a_i) 顶帽线与数值
            barG.appendChild(S.el("line", {
              x1: cx - bw / 2 - 6, y1: qy, x2: cx + bw / 2 + 6, y2: qy,
              stroke: i === bestAct ? P.purple : P.navy, "stroke-width": i === bestAct ? 3.2 : 2.2
            }));
            const qLblY = clampVal(adv >= 0 ? qy - 16 : qy + 18, dy0 + 12, dy0 + dh - 10);
            S.mathLabel(barG, {
              x: cx, y: qLblY,
              tex: `${qVals[i].toFixed(2)}`,
              size: 13.0, color: i === bestAct ? P.purple : P.navy, anchor: "middle", w: 60, h: 20,
              bg: "rgba(255,255,255,0.90)", rx: 4
            });

            // 柱底部动作标签与优势增量
            S.mathLabel(barG, {
              x: cx, y: dy0 + dh + 18, tex: actNames[i],
              size: 12.6, color: i === bestAct ? P.purple : P.ink, anchor: "middle", w: 96, h: 22
            });
            S.mathLabel(barG, {
              x: cx, y: dy0 + dh + 42, tex: `\\tilde{A}=${fmtTeXSigned(adv, 2)}`,
              size: 11.6, color: advCol, anchor: "middle", w: 98, h: 20
            });

            S.clickable(barG, () => {
              sim.selectedAct = i;
              sim.userOverride = true;
              // 每次点击在合法范围内递增该动作原始优势并循环回绕，直观显示均值归零联动
              const nextRaw = sim.rawAdv[i] + 0.45;
              sim.rawAdv[i] = nextRaw > 1.25 ? -0.55 : Number(nextRaw.toFixed(2));
              if (ctx.rerender) ctx.rerender();
            });
            dg.appendChild(barG);
          }

          // 右边缘可垂直拖动的状态基底 V(s) 手柄
          const hxV = dx0 + dw + 14;
          S.draggable(dg, {
            id: "ch10-b1-vshift",
            x: hxV, y: yV, r: 11.5,
            color: P.brand,
            pulse: !isThumb && (isDuelingStep || isFree),
            ctx,
            onDrag(_svgX, svgY) {
              const frac = 1 - clampVal((svgY - dy0) / dh, 0, 1);
              const rawV = yMinD + frac * (yMaxD - yMinD);
              const snapped = clampVal(Math.round(rawV * 10) / 10, -1.2, 2.2);
              params.vShift = snapped;
              sim.dispV = snapped;
              sim.userOverride = true;
              syncDockSlider(1, snapped, (snapped >= 0 ? "+" : "") + snapped.toFixed(1));
            }
          });
          S.mathLabel(dg, {
            x: hxV - 4, y: clampVal(yV - 24, dy0 + 14, dy0 + dh - 14),
            tex: `V=${fmtTeXSigned(vBase, 1)}`,
            size: 12.2, color: P.brand, anchor: "end", w: 72, h: 22,
            bg: "rgba(239,246,255,0.94)", border: P.brand, rx: 5
          });

          // 右下角可辨识性数值解析盒 (x: 860..1548, y: 626..752)
          dg.appendChild(S.el("rect", {
            x: 860, y: 626, width: 688, height: 126, rx: 12,
            fill: P.purplePale, stroke: P.purple, "stroke-opacity": 0.38, "stroke-width": 1.3
          }));
          S.tex(dg, {
            x: 874, y: 634, w: 660, h: 34,
            tex: `Q(s, a_${selAct + 1}) = \\underbrace{${vBase.toFixed(2)}}_{V(s)} + \\underbrace{(${fmtTeXSigned(rawA[selAct], 2)} - (${fmtTeXSigned(meanA, 2)}))}_{\\tilde{A}(s,a_${selAct + 1}) = ${fmtTeXSigned(cenA[selAct], 2)}} = ${qVals[selAct].toFixed(2)}`,
            fontSize: 15.2, color: P.navy, align: "center"
          });
          S.richText(dg, {
            x: 878, y: 676, w: 652, h: 68,
            text: "若直接写 $V+A$，给 $V$ 加常数 $c$ 同时给所有 $A$ 减 $c$ 不改变 $Q$（不可辨识）。减去均值 $\\overline{A}(s)$ 强制零和约束，既唯一锁定 $V(s)$ 与 $\\tilde{A}(s,a)$，又保持对全部动作的光滑梯度。",
            fontSize: 13.0, weight: 600, color: P.slate, lineHeight: 1.48
          });

          /* ---------- 底部联动 KaTeX 公式条 (y: 770..830) ---------- */
          S.linkedEq(g, {
            x: 52, y: 770, w: 1496, h: 60, fontSize: 16.0, ctx,
            tokens: [
              { tex: "\\mathbb{E}_{(s,a,r,s')\\sim\\mathcal{D}}", key: "replay", color: P.brand, bg: P.pale, w: 224 },
              { tex: "\\Bigl[\\Bigl(", w: 32 },
              { tex: "r + \\gamma\\max_{a'} Q_{\\theta^-}(s',a')", key: "target", color: P.teal, bg: P.tealPale, w: 292 },
              { tex: "-", w: 28 },
              { tex: "Q_\\theta(s,a)", key: "dueling", color: P.purple, bg: P.purplePale, w: 126 },
              { tex: "\\Bigr)^2\\Bigr],\\quad", w: 54 },
              { tex: "Q_\\theta = V_\\theta(s) + A_\\theta(s,a) - \\tfrac{1}{|\\mathcal{A}|}\\sum_{a'} A_\\theta(s,a')", key: "dueling", color: P.purple, bg: P.purplePale, w: 468 }
            ]
          });
        }
      },

      /* ====================================================================
         节拍 2（算法）：最大化高估偏差：朴素 Q 网络 vs DQN vs Double DQN
         ==================================================================== */
      {
        tag: "算法",
        shortTitle: "高估偏差与双网赛跑",
        title: "最大化高估偏差：朴素 Q 网络 vs DQN vs Double DQN",
        core: "单网取 $\\max$ 放大噪声产生正向高估 $\\mathbb{E}[\\max_a \\hat Q] > q^\\star$；Double DQN 解耦选评消除系统正偏",
        caption: "左侧展示 $K$ 个真值同为 $0$ 的含噪动作估计，直观揭示单网取 $\\max$ 的正向高估与 Double DQN 选评解耦的无偏机制；右侧实时运行多步自举学习赛跑，对比三类算法的估计轨迹与偏差。",
        steps: [
          {
            short: "含噪估计取 $\\max$ 的正向高估",
            focus: "single_max",
            duration: 7.2,
            caption: "看左侧 $K$ 动作含噪检验台：所有动作真值均为 $q^\\star(a)=0$，各自估计叠加独立零均值噪声 $\\epsilon_a \\sim \\mathcal{N}(0,\\sigma^2)$。单网取 $\\max_a Q_\\theta(s',a)$ 总会挑出正向随机极值，令期望严格高于 $0$，且随动作数 $K$ 与噪声 $\\sigma$ 增大而持续抬升。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              params.K = 6;
              params.sigma = 0.40;
              params.C = 12;
              syncDockSlider(0, 6, "K = 6");
              syncDockSlider(1, 0.40, "0.40");
              syncDockSlider(2, 12, "C = 12");
              sim.sampleSeed = 5;
              sim.raceStep = 180;
            }
          },
          {
            short: "Double DQN 选评解耦消除正偏",
            focus: "double_decouple",
            duration: 7.2,
            caption: "引入独立目标网络 $\\theta^-$ 做选评解耦：先由在线网络 $\\theta$ 选出最大动作 $a^\\star = \\arg\\max_a Q_\\theta(s',a)$，再读取目标网络对该同一动作的独立估计 $Q_{\\theta^-}(s',a^\\star)$（青色柱）。因两网噪声独立，评价期望严格回到 $\\mathbb{E}[Q_{\\theta^-}(s',a^\\star)] = 0$。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.sampleSeed = 9;
              sim.raceStep = 180;
            }
          },
          {
            short: "多步自举赛跑：朴素 Q vs DQN vs Double",
            focus: "race",
            duration: 7.2,
            caption: "聚焦右侧 $180$ 步含噪自举赛跑（真值 $q^\\star = 1.00$）：朴素 Q 网络（红虚线）无回放无冻结而高估振荡；标准 DQN（金线）曲线虽平滑，但单网 $\\max$ 的正向偏差经自举累积后长期悬于 $q^\\star$ 上方；Double DQN（青线）稳健贴近真值 $1.00$。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.raceStep = 4;
            }
          },
          {
            short: "拖动噪声 $\\sigma$ 或重采样实时检验",
            focus: "free",
            duration: 7.0,
            caption: "自由探索模式：直接上下拖动左侧金色 $+\\sigma$ 噪声边界手柄，点击“重新采样一批”观察单批随机抽样与 $40$ 批均值的对比，或调节动作数 $K$ 与同步周期 $C$ 观察右侧赛跑曲线变化。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.raceStep = 180;
            }
          }
        ],
        controls: [
          {
            id: "K",
            type: "slider",
            label: "动作数 $K$",
            min: 2, max: 12, step: 1, default: 6,
            format: v => "K = " + v
          },
          {
            id: "sigma",
            type: "slider",
            label: "估计噪声 $\\sigma$",
            min: 0.10, max: 0.80, step: 0.05, default: 0.40,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "C",
            type: "slider",
            label: "冻结周期 $C$",
            min: 1, max: 30, step: 1, default: 12,
            format: v => "C = " + v
          },
          {
            id: "resample",
            type: "button",
            label: "重新采样一批",
            tone: "teal",
            onClick: (p, sim, h) => {
              if (sim) {
                sim.sampleSeed = (sim.sampleSeed || 0) + 1;
                sim.userOverride = true;
              }
              h.rerender();
            }
          },
          {
            id: "replayRace",
            type: "button",
            label: "重跑学习赛跑",
            tone: "gold",
            onClick: (p, sim, h) => {
              if (sim) {
                sim.raceStep = 2;
                sim.racePlaying = true;
                sim.userOverride = true;
              }
              h.rerender();
            }
          }
        ],
        sim: {
          init() {
            return {
              stepClock: 0,
              sampleSeed: 5,
              raceStep: 180,
              racePlaying: false,
              userOverride: false
            };
          },
          step(sim, dt, params, stepInfo) {
            if (!sim) return;
            const safeDt = Math.min(0.06, Math.max(0.001, dt));
            const focus = (stepInfo && stepInfo.stepFocus) || "free";
            sim.stepClock += safeDt;

            if (!sim.userOverride) {
              if (focus === "race") {
                sim.raceStep = clampVal(4 + (sim.stepClock / 4.8) * 176, 4, 180);
              } else {
                sim.raceStep = 180;
              }
            } else if (sim.racePlaying) {
              sim.raceStep = clampVal(sim.raceStep + safeDt * 45, 2, 180);
              if (sim.raceStep >= 180) sim.racePlaying = false;
            }
          },
          onParamChange(sim, key) {
            if (!sim) return;
            sim.userOverride = true;
            if (key === "K" || key === "sigma" || key === "C") {
              sim.raceStep = 180;
            }
          }
        },
        render(g, progress, params, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const isThumb = !!ctx.isThumbnail;
          const sim = ctx.sim || { sampleSeed: 5, raceStep: 180 };
          const stepFocus = isThumb ? "free" : (ctx.stepFocus || "free");
          const hKey = ctx.hoverKey || null;

          const K = clampVal(Math.round(params.K || 6), 2, 12);
          const sigma = clampVal(Number(params.sigma || 0.40), 0.10, 0.80);
          const C = clampVal(Math.round(params.C || 12), 1, 30);

          const bench = sampleKActionBench(K, sigma, sim.sampleSeed || 5);
          const race = simulateDqnRace(K, sigma, C);
          const curStep = isThumb ? race.STEPS : clampVal(Math.round(sim.raceStep || 180), 2, race.STEPS);

          const isSingle = stepFocus === "single_max";
          const isDouble = stepFocus === "double_decouple";
          const isRace = stepFocus === "race";
          const isFree = stepFocus === "free";

          const leftOp = hKey === "race" ? 0.40 : (isRace ? 0.50 : 1.0);
          const rightOp = (hKey === "sel") ? 0.45 : ((isSingle || isDouble) ? 0.48 : 1.0);

          /* ---------- 左侧开放舞台：K 动作含噪 Q 估计检验台 (x: 52..786, y: 152..752) ---------- */
          const lg = S.el("g", { opacity: leftOp });
          g.appendChild(lg);

          S.richText(lg, {
            x: 52, y: 152, w: 492, h: 32,
            text: `$K=${K}$ 动作含噪估值台（真值 $q^\\star(a)\\equiv 0$，$\\epsilon_a\\sim\\mathcal{N}(0,\\sigma^2)$）`,
            fontSize: 17.4, weight: 800, color: P.navy
          });
          const resPill = mathPill(lg, S, {
            x: 786, y: 167, w: 146, h: 28, anchor: "end",
            text: "点击重抽一批", color: P.teal, bg: P.tealPale, fontSize: 12.2
          });
          S.clickable(resPill, () => {
            sim.sampleSeed = (sim.sampleSeed || 0) + 1;
            sim.userOverride = true;
            if (ctx.rerender) ctx.rerender();
          });

          // 上部 K 动作柱状图卡片 (x: 52..786, y: 188..576)
          lg.appendChild(S.el("rect", {
            x: 52, y: 188, width: 734, height: 388, rx: 12,
            fill: P.white,
            stroke: (isSingle || isDouble || hKey === "sel") ? P.brand : "#CBD5E1",
            "stroke-width": (isSingle || isDouble || hKey === "sel") ? 1.8 : 1.25
          }));

          // 顶部紧凑图例行 (y: 196..218)
          const bLeg = [
            { x: 74, w: 158, col: P.brand, txt: "在线网估计 $Q_\\theta(s',a)$" },
            { x: 258, w: 176, col: P.teal, txt: "独立目标网 $Q_{\\theta^-}(s',a)$" },
            { x: 462, w: 112, col: P.gold, txt: "单网 $\\max$ 线" },
            { x: 604, w: 118, col: P.green, txt: "真值 $q^\\star=0$" }
          ];
          bLeg.forEach(bl => {
            lg.appendChild(S.el("rect", { x: bl.x, y: 201, width: 12, height: 12, rx: 3, fill: bl.col }));
            S.richText(lg, { x: bl.x + 18, y: 196, w: bl.w, h: 22, text: bl.txt, fontSize: 12.0, weight: 700, color: P.slate });
          });

          // 坐标区 (x: 108..734, y: 234..520)，纵轴范围 [-1.9, +2.3]
          const bx0 = 108, by0 = 234, bw0 = 626, bh0 = 286;
          const yLoB = -1.9, yHiB = 2.3;
          const syB = v => by0 + bh0 - clampVal((v - yLoB) / (yHiB - yLoB), 0, 1) * bh0;

          // 水平网格与纵轴刻度
          [-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0].forEach(lv => {
            const yy = syB(lv);
            lg.appendChild(S.el("line", {
              x1: bx0, y1: yy, x2: bx0 + bw0, y2: yy,
              stroke: lv === 0 ? P.green : "#E2E8F0",
              "stroke-width": lv === 0 ? 1.9 : 1,
              "stroke-dasharray": lv === 0 ? "7 4" : undefined
            }));
            if (Math.abs(lv * 2 - Math.round(lv * 2)) < 0.01 && Math.abs(lv) % 1 < 0.01 || lv === 0 || lv === 1.5 || lv === -1.5) {
              S.mathLabel(lg, {
                x: bx0 - 8, y: yy, tex: lv === 0 ? "0.0" : fmtTeXSigned(lv, 1),
                size: 11.6, color: lv === 0 ? P.green : P.subtle, anchor: "end", w: 42, h: 20
              });
            }
          });

          // ±σ 噪声阴影带
          const yPlusSig = syB(sigma);
          const yMinusSig = syB(-sigma);
          lg.appendChild(S.el("rect", {
            x: bx0, y: yPlusSig, width: bw0, height: Math.max(2, yMinusSig - yPlusSig),
            fill: P.goldLight, "fill-opacity": 0.10
          }));
          lg.appendChild(S.el("line", {
            x1: bx0, y1: yPlusSig, x2: bx0 + bw0 + 14, y2: yPlusSig,
            stroke: P.gold, "stroke-width": 1.3, "stroke-dasharray": "4 4", opacity: 0.72
          }));
          lg.appendChild(S.el("line", {
            x1: bx0, y1: yMinusSig, x2: bx0 + bw0, y2: yMinusSig,
            stroke: P.gold, "stroke-width": 1.1, "stroke-dasharray": "4 4", opacity: 0.48
          }));

          // K 组配对动作柱（在线网 θ 蓝柱 + 独立目标网 θ^- 青柱）
          const yZeroB = syB(0);
          const slotW = bw0 / K;
          const pairBarW = clampVal(slotW * 0.30, 8, 22);
          const showTargetBars = !isSingle || hKey === "ddqn";

          for (let a = 0; a < K; a++) {
            const cx = bx0 + (a + 0.5) * slotW;
            const uVal = bench.online[a];
            const vVal = bench.target[a];
            const isWin = a === bench.bestA;

            if (isWin) {
              lg.appendChild(S.el("rect", {
                x: cx - slotW * 0.44, y: by0 + 2, width: slotW * 0.88, height: bh0 - 4, rx: 7,
                fill: isSingle ? P.goldPale : P.tealPale, "fill-opacity": 0.48,
                stroke: isSingle ? P.gold : P.teal, "stroke-opacity": 0.45, "stroke-width": 1.3
              }));
            }

            // 在线网 θ 柱
            const uy = syB(uVal);
            const xOn = showTargetBars ? cx - pairBarW - 1.5 : cx - pairBarW * 0.65;
            const wOn = showTargetBars ? pairBarW : pairBarW * 1.3;
            lg.appendChild(S.el("rect", {
              x: xOn, y: Math.min(yZeroB, uy), width: wOn, height: Math.max(2, Math.abs(uy - yZeroB)),
              rx: 4, fill: isWin ? P.brand : P.brandLight, "fill-opacity": isWin ? 0.94 : 0.62,
              stroke: isWin ? P.navy : "none", "stroke-width": 1.5
            }));

            // 目标网 θ^- 柱
            if (showTargetBars) {
              const vy = syB(vVal);
              lg.appendChild(S.el("rect", {
                x: cx + 1.5, y: Math.min(yZeroB, vy), width: pairBarW, height: Math.max(2, Math.abs(vy - yZeroB)),
                rx: 4, fill: isWin ? P.teal : P.tealLight, "fill-opacity": isWin ? 0.94 : 0.42,
                stroke: isWin ? P.navy : "none", "stroke-width": isWin ? 1.6 : 0
              }));
            }

            // 选中胜者标注 a*
            if (isWin) {
              S.mathLabel(lg, {
                x: cx, y: by0 + 16, tex: `a^\\star = a_{${a + 1}}`,
                size: 12.6, color: P.brand, anchor: "middle", w: 72, h: 20,
                bg: "rgba(255,255,255,0.92)", border: P.brand, rx: 5
              });
              // 若展示双网，画选评连接小弧线（在线网顶 -> 目标网顶）
              if (showTargetBars) {
                const vy = syB(vVal);
                S.curveArrow(lg, {
                  x1: xOn + wOn * 0.5, y1: uy,
                  qx: cx, qy: Math.min(uy, vy) - 22,
                  x2: cx + 1.5 + pairBarW * 0.5, y2: vy,
                  color: P.teal, width: 2.0, marker: "arr-teal"
                });
              }
            }

            // 底部动作序号刻度
            S.mathLabel(lg, {
              x: cx, y: by0 + bh0 + 18, tex: `a_{${a + 1}}`,
              size: K > 9 ? 11.0 : 12.2, color: isWin ? P.brand : P.muted, anchor: "middle", w: 36, h: 20
            });
          }

          // 单网 max 水平参考线（金色）与 Double DQN 评估水平线（青色）
          const yDqnMax = syB(bench.dqnVal);
          lg.appendChild(S.el("line", {
            x1: bx0, y1: yDqnMax, x2: bx0 + bw0, y2: yDqnMax,
            stroke: P.gold, "stroke-width": 2.2, "stroke-dasharray": "6 4"
          }));
          S.mathLabel(lg, {
            x: bx0 + 8, y: clampVal(yDqnMax - 13, by0 + 14, by0 + bh0 - 16),
            tex: `\\max Q_\\theta = ${fmtTeXSigned(bench.dqnVal, 2)}`,
            size: 11.8, color: P.gold, anchor: "start", w: 126, h: 20,
            bg: "rgba(255,251,235,0.92)", rx: 4
          });

          if (showTargetBars) {
            const yDdqn = syB(bench.ddqnVal);
            lg.appendChild(S.el("line", {
              x1: bx0, y1: yDdqn, x2: bx0 + bw0, y2: yDdqn,
              stroke: P.teal, "stroke-width": 2.0, "stroke-dasharray": "4 3"
            }));
            const ddLblY = Math.abs(yDdqn - yDqnMax) < 26
              ? clampVal(yDdqn + 15, by0 + 28, by0 + bh0 - 12)
              : clampVal(yDdqn - 13, by0 + 14, by0 + bh0 - 16);
            S.mathLabel(lg, {
              x: bx0 + bw0 - 6, y: ddLblY,
              tex: `Q_{\\theta^-}(a^\\star) = ${fmtTeXSigned(bench.ddqnVal, 2)}`,
              size: 11.8, color: P.teal, anchor: "end", w: 148, h: 20,
              bg: "rgba(240,253,250,0.92)", rx: 4
            });
          }

          // 右边缘可垂直拖动噪声 σ 手柄
          const hxSig = bx0 + bw0 + 18;
          S.draggable(lg, {
            id: "ch10-b2-sigma",
            x: hxSig, y: yPlusSig, r: 11,
            color: P.gold,
            pulse: !isThumb && (isFree || isSingle),
            ctx,
            onDrag(_svgX, svgY) {
              const frac = 1 - clampVal((svgY - by0) / bh0, 0, 1);
              const val = yLoB + frac * (yHiB - yLoB);
              const snapped = clampVal(Math.round(val * 20) / 20, 0.10, 0.80);
              params.sigma = snapped;
              sim.userOverride = true;
              syncDockSlider(1, snapped, snapped.toFixed(2));
            }
          });
          S.mathLabel(lg, {
            x: hxSig - 2, y: clampVal(yPlusSig - 22, by0 + 12, by0 + bh0 - 12),
            tex: `\\sigma=${sigma.toFixed(2)}`,
            size: 11.8, color: P.gold, anchor: "end", w: 68, h: 20,
            bg: "rgba(255,251,235,0.95)", border: P.gold, rx: 4
          });

          // 底部读数提示行
          S.richText(lg, {
            x: 68, y: 548, w: 702, h: 22,
            text: "上下拖动右侧金色 $+\\sigma$ 手柄可实时改变估计噪声幅度，观察单网极大值向上飘移的速度。",
            fontSize: 12.0, weight: 600, color: P.muted
          });

          // 左下角：理论偏差随 K 增长小图 + 40 批经验统计对比 (x: 52..786, y: 590..752)
          lg.appendChild(S.el("rect", {
            x: 52, y: 590, width: 734, height: 162, rx: 12,
            fill: "#F8FAFC", stroke: "#CBD5E1", "stroke-width": 1.25
          }));

          // 左侧子图：E[max] vs K (x: 102..386, y: 618..720)
          const kx0 = 104, ky0 = 620, kw0 = 278, kh0 = 96;
          S.richText(lg, {
            x: 68, y: 598, w: 320, h: 20,
            text: "理论正偏随动作数 $K$ 增长（当前 $\\sigma=" + sigma.toFixed(2) + "$）",
            fontSize: 12.4, weight: 700, color: P.navy
          });
          const kYMax = Math.max(1.2, sigma * 2.5);
          const sxK = k => kx0 + ((k - 2) / 10) * kw0;
          const syK = v => ky0 + kh0 - clampVal(v / kYMax, 0, 1) * kh0;
          lg.appendChild(S.el("rect", { x: kx0, y: ky0, width: kw0, height: kh0, rx: 5, fill: P.white, stroke: "#E2E8F0" }));
          lg.appendChild(S.el("line", { x1: kx0, y1: syK(0), x2: kx0 + kw0, y2: syK(0), stroke: P.teal, "stroke-width": 2.2 }));

          let dTheo = "", dUp = "";
          for (let k = 2; k <= 12; k++) {
            const xk = sxK(k);
            const yTheo = syK(sigma * MAX_NORM_EXPECT[k]);
            const yUp = syK(sigma * Math.sqrt(2 * Math.log(k)));
            dTheo += `${k === 2 ? "M" : "L"} ${xk.toFixed(1)} ${yTheo.toFixed(1)} `;
            dUp += `${k === 2 ? "M" : "L"} ${xk.toFixed(1)} ${yUp.toFixed(1)} `;
          }
          lg.appendChild(S.el("path", { d: dUp, fill: "none", stroke: "#94A3B8", "stroke-width": 1.4, "stroke-dasharray": "4 3" }));
          lg.appendChild(S.el("path", { d: dTheo, fill: "none", stroke: P.gold, "stroke-width": 2.6 }));
          lg.appendChild(S.el("circle", { cx: sxK(K), cy: syK(bench.theoDqnMean), r: 5.5, fill: P.gold, stroke: P.white, "stroke-width": 1.8 }));
          lg.appendChild(S.el("circle", { cx: sxK(K), cy: syK(0), r: 4.5, fill: P.teal, stroke: P.white, "stroke-width": 1.6 }));

          [2, 6, 12].forEach(kv => {
            S.mathLabel(lg, {
              x: sxK(kv), y: ky0 + kh0 + 13, tex: `K=${kv}`,
              size: 11.2, color: P.muted, anchor: "middle", w: 46, h: 18
            });
          });
          S.mathLabel(lg, {
            x: kx0 + kw0 - 4, y: ky0 + 14, tex: "\\sigma\\sqrt{2\\ln K}",
            size: 11.2, color: P.subtle, anchor: "end", w: 78, h: 18
          });
          S.mathLabel(lg, {
            x: kx0 - 6, y: syK(kYMax), tex: kYMax.toFixed(1),
            size: 10.8, color: P.subtle, anchor: "end", w: 34, h: 16
          });
          S.mathLabel(lg, {
            x: kx0 - 6, y: syK(0), tex: "0",
            size: 10.8, color: P.teal, anchor: "end", w: 28, h: 16
          });

          // 右侧两张理论 vs 经验卡片 (x: 400..770)
          const statCards = [
            {
              y: 604, title: "单网 $\\max$（标准 DQN）", col: P.gold, bg: P.goldPale,
              line1: `\\text{理论}\\;\\mathbb{E}[\\max_a \\hat Q] = ${fmtTeXSigned(bench.theoDqnMean, 3)}`,
              line2: `40\\text{ 批均值} = ${fmtTeXSigned(bench.empDqnMean, 3)}`
            },
            {
              y: 678, title: "选评解耦（Double DQN）", col: P.teal, bg: P.tealPale,
              line1: `\\text{理论}\\;\\mathbb{E}[Q_{\\theta^-}(a^\\star)] = 0.000`,
              line2: `40\\text{ 批均值} = ${fmtTeXSigned(bench.empDdqnMean, 3)}`
            }
          ];
          statCards.forEach(sc => {
            lg.appendChild(S.el("rect", {
              x: 404, y: sc.y, width: 366, height: 64, rx: 9,
              fill: sc.bg, stroke: sc.col, "stroke-opacity": 0.45, "stroke-width": 1.25
            }));
            S.richText(lg, {
              x: 416, y: sc.y + 6, w: 182, h: 22,
              text: sc.title, fontSize: 12.6, weight: 800, color: sc.col
            });
            S.tex(lg, {
              x: 414, y: sc.y + 30, w: 196, h: 26,
              tex: sc.line1, fontSize: 12.6, color: P.navy, align: "left"
            });
            S.tex(lg, {
              x: 608, y: sc.y + 18, w: 154, h: 30,
              tex: sc.line2, fontSize: 12.8, color: sc.col, align: "right"
            });
          });

          /* ---------- 中间轻分隔线 ---------- */
          g.appendChild(S.el("line", {
            x1: 804, y1: 158, x2: 804, y2: 750, stroke: "#E2E8F0", "stroke-width": 1.2
          }));

          /* ---------- 右侧开放舞台：三算法多步自举学习赛跑 (x: 822..1548, y: 152..752) ---------- */
          const rg = S.el("g", { opacity: rightOp });
          g.appendChild(rg);

          S.richText(rg, {
            x: 822, y: 152, w: 460, h: 32,
            text: "多步自举学习赛跑：估计价值 $Q(s,a^\\star)$ vs 真值 $q^\\star$",
            fontSize: 17.4, weight: 800, color: P.navy
          });
          mathPill(rg, S, {
            x: 1548, y: 167, w: 214, h: 28, anchor: "end",
            tex: `k = ${curStep}/${race.STEPS},\\; C = ${C}`,
            color: P.brand, bg: P.pale, fontSize: 12.4
          });

          // 上部赛跑曲线卡片 (x: 822..1548, y: 188..576)
          rg.appendChild(S.el("rect", {
            x: 822, y: 188, width: 726, height: 388, rx: 12,
            fill: P.white,
            stroke: (isRace || hKey === "dqn" || hKey === "ddqn") ? P.teal : "#CBD5E1",
            "stroke-width": (isRace || hKey === "dqn" || hKey === "ddqn") ? 1.8 : 1.25
          }));

          // 顶行清爽三法图例 (y: 196..220)
          const rLeg = [
            { x: 846, col: P.red, dash: true, txt: "朴素 Q 网（无回放无冻结）" },
            { x: 1084, col: P.gold, dash: false, txt: "标准 DQN（单网 $\\max$）" },
            { x: 1304, col: P.teal, dash: false, txt: "Double DQN（选评解耦）" }
          ];
          rLeg.forEach(rl => {
            rg.appendChild(S.el("line", {
              x1: rl.x, y1: 207, x2: rl.x + 22, y2: 207,
              stroke: rl.col, "stroke-width": 3.0, "stroke-dasharray": rl.dash ? "5 3" : undefined
            }));
            S.richText(rg, {
              x: rl.x + 28, y: 196, w: 208, h: 22,
              text: rl.txt, fontSize: 12.2, weight: 700, color: P.slate
            });
          });

          // 赛跑坐标系 (x: 886..1524, y: 234..524)
          const rx0 = 886, ry0 = 234, rw0 = 638, rh0 = 290;
          const peakR = Math.max(
            2.0,
            ...race.naivePts.map(pt => pt[1]),
            ...race.dqnPts.map(pt => pt[1])
          );
          const yMaxR = Math.min(3.8, Math.ceil(peakR * 1.10 * 2) / 2);
          const sxR = k => rx0 + (k / race.STEPS) * rw0;
          const syR = v => ry0 + rh0 - clampVal(v / yMaxR, 0, 1) * rh0;

          const yTicksR = 4;
          for (let i = 0; i <= yTicksR; i++) {
            const lv = (i / yTicksR) * yMaxR;
            const yy = syR(lv);
            rg.appendChild(S.el("line", {
              x1: rx0, y1: yy, x2: rx0 + rw0, y2: yy,
              stroke: i === 0 ? P.slate : "#E2E8F0", "stroke-width": i === 0 ? 1.6 : 1
            }));
            S.mathLabel(rg, {
              x: rx0 - 8, y: yy, tex: lv.toFixed(1),
              size: 11.8, color: P.subtle, anchor: "end", w: 42, h: 20
            });
          }
          [0, 45, 90, 135, 180].forEach(kv => {
            const xx = sxR(kv);
            rg.appendChild(S.el("line", {
              x1: xx, y1: ry0, x2: xx, y2: ry0 + rh0,
              stroke: kv === 0 ? P.slate : "#F1F5F9", "stroke-width": kv === 0 ? 1.6 : 1
            }));
            S.mathLabel(rg, {
              x: xx, y: ry0 + rh0 + 18, tex: String(kv),
              size: 11.8, color: P.subtle, anchor: "middle", w: 40, h: 20
            });
          });
          S.richText(rg, {
            x: rx0 + rw0 / 2 - 80, y: 548, w: 160, h: 20,
            text: "训练更新步数 $k$", fontSize: 12.4, weight: 700, color: P.muted, align: "center"
          });

          // 真值水平线 q* = 1.00
          const yStarR = syR(race.qStar);
          rg.appendChild(S.el("line", {
            x1: rx0, y1: yStarR, x2: rx0 + rw0, y2: yStarR,
            stroke: P.green, "stroke-width": 2.0, "stroke-dasharray": "7 4"
          }));
          S.mathLabel(rg, {
            x: rx0 + rw0 - 6, y: yStarR + 14,
            tex: "q^\\star = 1.00",
            size: 12.2, color: P.green, anchor: "end", w: 94, h: 20,
            bg: "rgba(240,253,244,0.92)", rx: 4
          });

          // 绘制三条赛跑曲线至 curStep
          const drawRaceSeries = (pts, color, width, dashed, opacity) => {
            const slice = pts.slice(0, curStep + 1);
            if (slice.length < 2) return;
            const d = slice.map((pt, i) => `${i === 0 ? "M" : "L"} ${sxR(pt[0]).toFixed(1)} ${syR(pt[1]).toFixed(1)}`).join(" ");
            rg.appendChild(S.el("path", {
              d, fill: "none", stroke: color, "stroke-width": width,
              "stroke-dasharray": dashed ? "7 5" : undefined,
              "stroke-linecap": "round", "stroke-linejoin": "round", opacity
            }));
            const last = slice[slice.length - 1];
            rg.appendChild(S.el("circle", {
              cx: sxR(last[0]), cy: syR(last[1]), r: 4.8,
              fill: color, stroke: P.white, "stroke-width": 1.6, opacity
            }));
          };

          const opNaiveLine = hKey === "dqn" || hKey === "ddqn" ? 0.25 : 0.85;
          const opDqnLine = hKey === "ddqn" ? 0.30 : 1.0;
          const opDdqnLine = hKey === "dqn" ? 0.30 : 1.0;

          // 在标准 DQN 与 q* 之间淡淡标出正向高估阴影带
          if (curStep > 20 && hKey !== "ddqn") {
            const sl = race.dqnPts.slice(0, curStep + 1);
            const bandD = [
              `M ${sxR(sl[0][0]).toFixed(1)} ${yStarR.toFixed(1)}`,
              ...sl.map(pt => `L ${sxR(pt[0]).toFixed(1)} ${syR(Math.max(race.qStar, pt[1])).toFixed(1)}`),
              `L ${sxR(sl[sl.length - 1][0]).toFixed(1)} ${yStarR.toFixed(1)}`,
              "Z"
            ].join(" ");
            rg.appendChild(S.el("path", { d: bandD, fill: P.goldLight, "fill-opacity": 0.11 }));
          }

          drawRaceSeries(race.naivePts, P.red, 2.5, true, opNaiveLine);
          drawRaceSeries(race.dqnPts, P.gold, 3.2, false, opDqnLine);
          drawRaceSeries(race.ddqnPts, P.teal, 3.4, false, opDdqnLine);

          /* ---------- 右下角：实时偏差对比水平柱状条 (x: 822..1548, y: 590..752) ---------- */
          rg.appendChild(S.el("rect", {
            x: 822, y: 590, width: 726, height: 162, rx: 12,
            fill: "#F8FAFC", stroke: "#CBD5E1", "stroke-width": 1.25
          }));
          S.richText(rg, {
            x: 840, y: 598, w: 690, h: 24,
            text: `第 $k = ${curStep}$ 步实时高估偏差 $\\Delta Q = \\hat Q(s,a^\\star) - q^\\star$（越接近 $0$ 越准确）`,
            fontSize: 13.0, weight: 700, color: P.navy
          });

          const vN = race.naivePts[curStep][1] - race.qStar;
          const vD = race.dqnPts[curStep][1] - race.qStar;
          const v2 = race.ddqnPts[curStep][1] - race.qStar;
          const maxGap = Math.max(0.8, Math.abs(vN), Math.abs(vD), Math.abs(v2)) * 1.15;

          const gapItems = [
            { name: "朴素 Q 网络", val: vN, col: P.red, bg: P.redPale },
            { name: "标准 DQN", val: vD, col: P.gold, bg: P.goldPale },
            { name: "Double DQN", val: v2, col: P.teal, bg: P.tealPale }
          ];
          const barLeft = 978, barW = 408, zeroPos = barLeft + 48;

          // 零偏差参考竖线
          rg.appendChild(S.el("line", {
            x1: zeroPos, y1: 626, x2: zeroPos, y2: 740,
            stroke: P.green, "stroke-width": 1.6, "stroke-dasharray": "4 3"
          }));

          gapItems.forEach((gi, idx) => {
            const gy = 630 + idx * 38;
            S.richText(rg, {
              x: 838, y: gy + 4, w: 130, h: 24,
              text: gi.name, fontSize: 13.2, weight: 800, color: gi.col, align: "right"
            });
            rg.appendChild(S.el("rect", {
              x: barLeft, y: gy + 4, width: barW, height: 24, rx: 6,
              fill: P.white, stroke: "#E2E8F0", "stroke-width": 1
            }));
            const spanPx = (gi.val / maxGap) * (barW - 60);
            const xStart = spanPx >= 0 ? zeroPos : Math.max(barLeft + 2, zeroPos + spanPx);
            const wBar = Math.max(4, Math.min(barW - 60, Math.abs(spanPx)));
            rg.appendChild(S.el("rect", {
              x: xStart, y: gy + 6, width: wBar, height: 20, rx: 5,
              fill: gi.col, "fill-opacity": 0.86
            }));
            S.tex(rg, {
              x: barLeft + barW + 10, y: gy + 2, w: 134, h: 28,
              tex: `${fmtTeXSigned(gi.val, 3)}`,
              fontSize: 14.2, color: gi.col, align: "left"
            });
          });

          /* ---------- 底部联动 KaTeX 公式条 (y: 770..830) ---------- */
          S.linkedEq(g, {
            x: 52, y: 770, w: 1496, h: 60, fontSize: 16.0, ctx,
            tokens: [
              { tex: "y^{\\mathrm{DQN}} = r + \\gamma \\max_{a'} Q_{\\theta^-}(s', a')", key: "dqn", color: P.gold, bg: P.goldPale, w: 368 },
              { tex: "\\quad\\text{vs}\\quad", w: 72 },
              { tex: "a^\\star = \\arg\\max_{a'} Q_\\theta(s', a')", key: "sel", color: P.brand, bg: P.pale, w: 284 },
              { tex: "\\;\\Longrightarrow\\;", w: 54 },
              { tex: "y^{\\mathrm{DDQN}} = r + \\gamma Q_{\\theta^-}(s', a^\\star)", key: "ddqn", color: P.teal, bg: P.tealPale, w: 356 }
            ]
          });
        }
      },

      /* ====================================================================
         节拍 3（证明）：C51 分布 Bellman 投影 ΦT_π：原子搬运与 Cramér 收缩
         ==================================================================== */
      {
        tag: "证明",
        shortTitle: "C51 投影与 Cramér 收缩",
        title: "C51 分布 Bellman 投影 $\\Phi\\mathcal{T}_\\pi$：原子搬运与 Cramér 收缩",
        core: "算子 $\\mathcal{T}_\\pi$ 平移缩放回报分布，线性投影 $\\Phi$ 分摊格点质量，复合算子 $\\Phi\\mathcal{T}_\\pi$ 在 Cramér 距离下 $\\sqrt{\\gamma}$-收缩",
        caption: "左侧在固定等距离散支撑上分步呈现 $\\mathcal{T}_\\pi$ 的压缩平移与投影 $\\Phi$ 的相邻格点质量分摊；右侧追踪同均值双分布的累积分布函数与 Cramér 距离，验证定理 10.5 的 $\\sqrt{\\gamma}$ 收缩界。",
        steps: [
          {
            short: "缩放 $\\gamma z_j$ 与平移 $+r$ 脱格",
            focus: "scale_shift",
            duration: 7.2,
            caption: "先看左侧离散原子支撑：施加分布 Bellman 算子 $\\mathcal{T}_\\pi$ 时，全部原子先乘折扣率 $\\gamma$ 向原点 $0$ 收缩，再整体平移即时奖励 $+r$。变换后的目标位置 $\\hat{\\mathcal{T}}z_j = r + \\gamma z_j$（金色针）落在原固定格点之间，无法直接与网络输出对齐。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.morphPhase = 0;
              sim.projBlend = 0;
              sim.inspectedJ = 10; // z = +3（主峰原子）
              params.rew = 1.4;
              params.gamma = 0.75;
              params.iter = 1;
              syncDockSlider(0, 1.4, "+1.4");
              syncDockSlider(1, 0.75, "0.75");
              syncDockSlider(2, 1, "k = 1");
            }
          },
          {
            short: "线性投影 $\\Phi$ 向相邻格点分摊质量",
            focus: "project",
            duration: 7.2,
            caption: "线性投影 $\\Phi$ 将每个脱格原子 $\\hat{\\mathcal{T}}z_j$ 的质量 $p_j$ 按反距离权重分摊至左右相邻格点 $z_l, z_u$（见左下放大视图）。青色柱高为聚合后的新概率分布：总概率严格守恒，且一阶均值 $w_l z_l + w_u z_u = \\hat{\\mathcal{T}}z_j$ 精确不变。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.morphPhase = 1;
              sim.projBlend = 0;
              sim.inspectedJ = 10;
              params.iter = 1;
              syncDockSlider(2, 1, "k = 1");
            }
          },
          {
            short: "同均值双分布 CDF 与 Cramér $\\sqrt{\\gamma}$-收缩",
            focus: "cramer",
            duration: 7.2,
            caption: "聚焦右侧：初始分布 $Z_1$（集中单峰）与 $Z_2$（高风险双峰）具有完全相同的均值 $\\mathbb{E}[Z_1]=\\mathbb{E}[Z_2]=0$，标量 Q 无法区分，而累积分布函数 $F_1, F_2$ 截然不同。反复施加 $\\Phi\\mathcal{T}_\\pi$ 时，$\\Phi$ 在 $L_2$ 下正交非扩张，使 Cramér 距离 $\\ell_2(F_1,F_2)$ 严格按 $\\sqrt{\\gamma}$ 收缩。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.morphPhase = 1;
              sim.projBlend = 1;
              sim.dispIter = 0;
              params.iter = 4;
              syncDockSlider(2, 4, "k = 4");
            }
          },
          {
            short: "拖动奖励 $r$ 手柄实时观察质量分摊",
            focus: "free",
            duration: 7.0,
            caption: "自由探索模式：沿左侧数轴下方左右拖动金色奖励 $r$ 手柄，或点击任意原支撑原子切换检视对象，实时观察质量在 $z_l, z_u$ 之间的平滑流动与右侧 CDF 距离收缩。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.morphPhase = 1;
              sim.projBlend = 1;
              sim.dispIter = params.iter;
            }
          }
        ],
        controls: [
          {
            id: "rew",
            type: "slider",
            label: "即时奖励 $r$",
            min: -2.5, max: 3.5, step: 0.1, default: 1.4,
            format: v => (Number(v) >= 0 ? "+" : "") + Number(v).toFixed(1)
          },
          {
            id: "gamma",
            type: "slider",
            label: "折扣率 $\\gamma$",
            min: 0.40, max: 0.95, step: 0.05, default: 0.75,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "iter",
            type: "slider",
            label: "迭代步数 $k$",
            min: 0, max: 6, step: 1, default: 1,
            format: v => "k = " + v
          },
          {
            id: "stepOp",
            type: "button",
            label: "施加一步 $\\Phi\\mathcal{T}_\\pi$",
            tone: "teal",
            onClick: (p, sim, h) => {
              p.iter = (p.iter + 1) % 7;
              if (sim) {
                sim.dispIter = p.iter;
                sim.morphPhase = 1;
                sim.projBlend = 1;
                sim.userOverride = true;
              }
              syncDockSlider(2, p.iter, "k = " + p.iter);
              h.rerender();
            }
          }
        ],
        sim: {
          init(params) {
            return {
              stepClock: 0,
              morphPhase: 1.0, // 0: 原支撑 z_j, 0.5: 缩放 γz_j, 1.0: 平移 r + γz_j
              projBlend: 1.0,  // 0..1 投影青柱浮现进度
              dispIter: params.iter,
              inspectedJ: 10,  // 默认检视 z = +3
              userOverride: false
            };
          },
          step(sim, dt, params, stepInfo) {
            if (!sim) return;
            const safeDt = Math.min(0.06, Math.max(0.001, dt));
            const focus = (stepInfo && stepInfo.stepFocus) || "free";
            sim.stepClock += safeDt;

            if (!sim.userOverride) {
              if (focus === "scale_shift") {
                // 0..2.2s 缩放向原点，2.2..4.6s 平移 +r
                const u = clampVal(sim.stepClock / 4.6, 0, 1);
                sim.morphPhase = u;
                sim.projBlend = 0.0;
                sim.dispIter = 1;
              } else if (focus === "project") {
                sim.morphPhase = 1.0;
                const u = clampVal(sim.stepClock / 3.0, 0, 1);
                sim.projBlend = 1 - Math.pow(1 - u, 3);
                sim.dispIter = 1;
              } else if (focus === "cramer") {
                sim.morphPhase = 1.0;
                sim.projBlend = 1.0;
                const u = clampVal(sim.stepClock / 4.6, 0, 1);
                sim.dispIter = u * 4.0;
              } else {
                sim.morphPhase = 1.0;
                sim.projBlend = 1.0;
                sim.dispIter += (params.iter - sim.dispIter) * Math.min(1, safeDt * 6);
              }
            } else {
              sim.morphPhase = 1.0;
              sim.projBlend = 1.0;
              sim.dispIter += (params.iter - sim.dispIter) * Math.min(1, safeDt * 8);
            }
          },
          onParamChange(sim, key, params) {
            if (!sim) return;
            sim.userOverride = true;
            sim.morphPhase = 1.0;
            sim.projBlend = 1.0;
            if (key === "iter") sim.dispIter = params.iter;
          }
        },
        render(g, progress, params, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const isThumb = !!ctx.isThumbnail;
          const sim = ctx.sim || { morphPhase: 1, projBlend: 1, dispIter: params.iter, inspectedJ: 10 };
          const stepFocus = isThumb ? "free" : (ctx.stepFocus || "free");
          const hKey = ctx.hoverKey || null;

          const rew = clampVal(Number(params.rew), -2.5, 3.5);
          const gamma = clampVal(Number(params.gamma), 0.40, 0.95);
          const floatK = isThumb ? 2 : clampVal(sim.dispIter, 0, 6);
          const kLo = Math.floor(floatK);
          const kHi = Math.min(6, Math.ceil(floatK));
          const kFrac = floatK - kLo;

          const morphPhase = isThumb ? 1.0 : clampVal(sim.morphPhase, 0, 1);
          const projBlend = isThumb ? 1.0 : clampVal(sim.projBlend, 0, 1);
          const inspJ = clampVal(sim.inspectedJ !== undefined ? sim.inspectedJ : 10, 0, C51_N - 1);

          const projStep = c51ProjectSingle(DEMO_P0, gamma, rew);
          const chain = simulateC51Chain(gamma, rew);

          // 插值当前迭代步的 Z1, Z2 供右侧平滑过渡
          const blendDist = (a, b) => {
            const out = new Float64Array(C51_N);
            for (let i = 0; i < C51_N; i++) out[i] = a[i] + (b[i] - a[i]) * kFrac;
            return out;
          };
          const curZ1 = blendDist(chain.z1List[kLo], chain.z1List[kHi]);
          const curZ2 = blendDist(chain.z2List[kLo], chain.z2List[kHi]);
          const curMet = c51Metrics(curZ1, curZ2);
          const mu1 = c51Mean(curZ1);
          const mu2 = c51Mean(curZ2);

          const isScale = stepFocus === "scale_shift";
          const isProj = stepFocus === "project";
          const isCramer = stepFocus === "cramer";
          const isFree = stepFocus === "free";

          const leftOp = hKey === "cramer" ? 0.38 : (isCramer ? 0.50 : 1.0);
          const rightOp = (hKey === "bellman" || hKey === "proj") ? 0.42 : ((isScale || isProj) ? 0.50 : 1.0);

          /* ---------- 左侧开放舞台：固定原子支撑、脱格缩放平移与投影 Φ 放大镜 (x: 52..814, y: 152..752) ---------- */
          const lg = S.el("g", { opacity: leftOp });
          g.appendChild(lg);

          S.richText(lg, {
            x: 52, y: 152, w: 486, h: 32,
            text: "离散原子支撑（$N=15$ 格示范 C51 投影 $\\Phi\\mathcal{T}_\\pi$）",
            fontSize: 17.6, weight: 800, color: P.navy
          });

          const stagePillTxt = isScale
            ? (morphPhase < 0.5 ? "阶段 1：按 $\\gamma$ 压缩向 $0$" : "阶段 2：按 $+r$ 整体平移脱格")
            : isProj
              ? "阶段 3：线性投影 $\\Phi$ 分摊至相邻格点"
              : "点击原原子切检视 · 拖动底部 $r$ 手柄";
          mathPill(lg, S, {
            x: 814, y: 167, w: 264, h: 28, anchor: "end",
            text: stagePillTxt,
            color: isScale ? P.gold : P.teal, bg: isScale ? P.goldPale : P.tealPale, fontSize: 12.0
          });

          // 上部原子支撑图卡片 (x: 52..814, y: 188..542)
          lg.appendChild(S.el("rect", {
            x: 52, y: 188, width: 762, height: 354, rx: 12,
            fill: P.white,
            stroke: (isScale || isProj || hKey === "bellman" || hKey === "proj") ? P.gold : "#CBD5E1",
            "stroke-width": (isScale || isProj || hKey === "bellman" || hKey === "proj") ? 1.8 : 1.25
          }));

          // 顶部紧凑图例
          const cLeg = [
            { x: 76, w: 146, col: P.brandLight, txt: "原分布 $Z$（虚框）" },
            { x: 254, w: 188, col: P.gold, txt: "脱格原子 $\\hat{\\mathcal{T}}z_j$（金针）" },
            { x: 474, w: 206, col: P.teal, txt: "投影后 $\\Phi\\mathcal{T}_\\pi Z$（青柱）" }
          ];
          cLeg.forEach(cl => {
            lg.appendChild(S.el("rect", { x: cl.x, y: 201, width: 12, height: 12, rx: 3, fill: cl.col }));
            S.richText(lg, { x: cl.x + 18, y: 196, w: cl.w, h: 22, text: cl.txt, fontSize: 12.0, weight: 700, color: P.slate });
          });

          // 主原子绘图区 (x: 102..784, y: 230..448)
          const ax0 = 102, ay0 = 230, aw0 = 682, ah0 = 216;
          const xOfZ = z => ax0 + ((z - C51_VMIN) / (C51_VMAX - C51_VMIN)) * aw0;
          const maxP = Math.max(0.28, ...DEMO_P0, ...projStep.out) * 1.15;
          const hOfP = pr => (pr / maxP) * (ah0 - 22);

          // 坐标网格线与横轴固定支撑刻度
          [0, 0.1, 0.2, 0.3].forEach(lv => {
            if (lv <= maxP + 0.01) {
              const yy = ay0 + ah0 - hOfP(lv);
              lg.appendChild(S.el("line", {
                x1: ax0 - 8, y1: yy, x2: ax0 + aw0 + 8, y2: yy,
                stroke: lv === 0 ? P.slate : "#E2E8F0", "stroke-width": lv === 0 ? 1.7 : 1
              }));
              S.mathLabel(lg, {
                x: ax0 - 12, y: yy, tex: lv.toFixed(1),
                size: 11.4, color: P.subtle, anchor: "end", w: 36, h: 18
              });
            }
          });

          // 原点 z = 0 轻参考线
          lg.appendChild(S.el("line", {
            x1: xOfZ(0), y1: ay0, x2: xOfZ(0), y2: ay0 + ah0,
            stroke: "#CBD5E1", "stroke-width": 1.2, "stroke-dasharray": "4 4"
          }));

          // 计算脱格原子当前插值位置（阶段 1：z_j -> γ z_j；阶段 2：γ z_j -> clip(r + γ z_j)）
          const interpAtomZ = atom => {
            if (morphPhase <= 0.5) {
              const t1 = S.easeInOut(morphPhase * 2);
              return S.lerp(atom.zj, atom.scaledZ, t1);
            }
            const t2 = S.easeInOut((morphPhase - 0.5) * 2);
            return S.lerp(atom.scaledZ, atom.tz, t2);
          };

          // 1) 固定格点刻度 + 原始分布幽灵虚线柱（可点击切换检视原子） + 青色投影柱
          const colSlot = aw0 / (C51_N - 1);
          const barW = 20;
          for (let i = 0; i < C51_N; i++) {
            const cx = xOfZ(C51_Z[i]);
            lg.appendChild(S.el("line", {
              x1: cx, y1: ay0 + ah0, x2: cx, y2: ay0 + ah0 + 5,
              stroke: P.slate, "stroke-width": 1.3
            }));
            if (i % 2 === 0 || C51_Z[i] === 0) {
              S.mathLabel(lg, {
                x: cx, y: ay0 + ah0 + 18,
                tex: C51_Z[i] > 0 ? `+${C51_Z[i]}` : String(C51_Z[i]),
                size: 11.4, color: C51_Z[i] === 0 ? P.navy : P.muted, anchor: "middle", w: 32, h: 18
              });
            }

            // 青色投影柱 ΦT_π Z
            const pProj = projStep.out[i] * projBlend;
            if (pProj > 0.002) {
              const hp = hOfP(pProj);
              lg.appendChild(S.el("rect", {
                x: cx - barW / 2, y: ay0 + ah0 - hp, width: barW, height: hp, rx: 4,
                fill: P.teal, "fill-opacity": 0.78, stroke: P.teal, "stroke-width": 1.1
              }));
            }

            // 原始分布虚框（点击可选中作为检视原子）
            const pOrig = DEMO_P0[i];
            if (pOrig > 0.002) {
              const ho = hOfP(pOrig);
              const isInsp = i === inspJ;
              const origG = S.el("g");
              origG.appendChild(S.el("rect", {
                x: cx - barW / 2 - 2, y: ay0 + ah0 - ho, width: barW + 4, height: ho, rx: 4,
                fill: isInsp ? "rgba(59,130,246,0.16)" : "rgba(59,130,246,0.06)",
                stroke: isInsp ? P.brand : P.brandLight,
                "stroke-width": isInsp ? 2.2 : 1.2,
                "stroke-dasharray": isInsp ? undefined : "4 3"
              }));
              S.clickable(origG, () => {
                sim.inspectedJ = i;
                sim.userOverride = true;
                if (ctx.rerender) ctx.rerender();
              });
              lg.appendChild(origG);
            }
          }

          // 2) 金色脱格原子针（在原位 -> 缩放 -> 平移之间平滑移动）
          projStep.atoms.forEach(at => {
            if (at.pj <= 0.005) return;
            const curZ = interpAtomZ(at);
            const gx = xOfZ(curZ);
            const hh = hOfP(at.pj);
            const isInsp = at.j === inspJ;
            lg.appendChild(S.el("line", {
              x1: gx, y1: ay0 + ah0, x2: gx, y2: ay0 + ah0 - hh,
              stroke: P.gold, "stroke-width": isInsp ? 3.8 : 2.1, opacity: isInsp ? 1.0 : 0.62
            }));
            lg.appendChild(S.el("circle", {
              cx: gx, cy: ay0 + ah0 - hh, r: isInsp ? 5.6 : 3.4,
              fill: P.gold, stroke: isInsp ? P.navy : P.white, "stroke-width": 1.4
            }));
          });

          // 被检视原子 j* 的搬运弧线（从脱格金针分摊到相邻两青柱 z_l, z_u）
          const inspAt = projStep.atoms[inspJ];
          const curInspX = xOfZ(interpAtomZ(inspAt));
          const inspTopY = ay0 + ah0 - hOfP(inspAt.pj);
          if (projBlend > 0.25 && inspAt.pj > 0.005 && !inspAt.exactGrid) {
            const xl = xOfZ(inspAt.zl);
            const xu = xOfZ(inspAt.zu);
            S.curveArrow(lg, {
              x1: curInspX - 3, y1: inspTopY + 14,
              qx: (curInspX + xl) / 2, qy: inspTopY - 18,
              x2: xl, y2: ay0 + ah0 - hOfP(projStep.out[inspAt.l] * projBlend) - 4,
              color: P.brand, width: 2.0, marker: "arr-brand"
            });
            S.curveArrow(lg, {
              x1: curInspX + 3, y1: inspTopY + 14,
              qx: (curInspX + xu) / 2, qy: inspTopY - 18,
              x2: xu, y2: ay0 + ah0 - hOfP(projStep.out[inspAt.u] * projBlend) - 4,
              color: P.teal, width: 2.0, marker: "arr-teal"
            });
          }
          S.mathLabel(lg, {
            x: clampVal(curInspX, ax0 + 64, ax0 + aw0 - 64),
            y: clampVal(inspTopY - 18, ay0 + 14, ay0 + ah0 - 30),
            tex: `\\hat{\\mathcal{T}}z_{${inspJ + 1}} = ${inspAt.tz.toFixed(2)}`,
            size: 12.2, color: P.gold, anchor: "middle", w: 124, h: 20,
            bg: "rgba(255,251,235,0.94)", border: P.gold, rx: 5
          });

          // 3) 底部可横向拖动的奖励 r 轨道手柄 (y: 504)
          const railX = 216, railW = 472, railY = 508;
          const sxRew = rv => railX + ((rv - (-2.5)) / 6.0) * railW;
          S.richText(lg, {
            x: 68, y: 496, w: 142, h: 24,
            text: "拖动奖励 $r$：", fontSize: 13.0, weight: 800, color: P.gold, align: "right"
          });
          lg.appendChild(S.el("line", {
            x1: railX, y1: railY, x2: railX + railW, y2: railY,
            stroke: "#CBD5E1", "stroke-width": 5, "stroke-linecap": "round"
          }));
          lg.appendChild(S.el("line", {
            x1: sxRew(0), y1: railY, x2: sxRew(rew), y2: railY,
            stroke: P.gold, "stroke-width": 5, "stroke-linecap": "round"
          }));
          [-2, 0, 2, 3.5].forEach(rv => {
            const rx = sxRew(rv);
            lg.appendChild(S.el("line", { x1: rx, y1: railY - 5, x2: rx, y2: railY + 5, stroke: P.subtle, "stroke-width": 1.3 }));
          });
          const hxRew = sxRew(rew);
          S.draggable(lg, {
            id: "ch10-b3-rew",
            x: hxRew, y: railY, r: 11.5,
            color: P.gold,
            pulse: !isThumb && (isFree || isProj),
            ctx,
            onDrag(svgX) {
              const frac = clampVal((svgX - railX) / railW, 0, 1);
              const val = -2.5 + frac * 6.0;
              const snapped = Math.round(val * 10) / 10;
              params.rew = snapped;
              sim.userOverride = true;
              sim.morphPhase = 1.0;
              sim.projBlend = 1.0;
              syncDockSlider(0, snapped, (snapped >= 0 ? "+" : "") + snapped.toFixed(1));
            }
          });
          S.mathLabel(lg, {
            x: railX + railW + 14, y: railY,
            tex: `r = ${fmtTeXSigned(rew, 1)}`,
            size: 13.4, color: P.gold, anchor: "start", w: 92, h: 24,
            bg: P.goldPale, border: P.gold, rx: 6
          });

          /* ---------- 左下放大盒：单原子反距离线性插值核验 (x: 52..814, y: 556..752) ---------- */
          lg.appendChild(S.el("rect", {
            x: 52, y: 556, width: 762, height: 196, rx: 12,
            fill: "#F8FAFC", stroke: (isProj || hKey === "proj") ? P.gold : "#CBD5E1",
            "stroke-width": (isProj || hKey === "proj") ? 1.8 : 1.25
          }));
          S.richText(lg, {
            x: 70, y: 566, w: 460, h: 24,
            text: `单原子投影 $\\Phi$ 放大检视（原格点 $z_{${inspJ + 1}} = ${fmtTeXSigned(inspAt.zj, 0)}$，质量 $p_j = ${inspAt.pj.toFixed(2)}$）`,
            fontSize: 13.2, weight: 800, color: P.navy
          });
          mathPill(lg, S, {
            x: 798, y: 578, w: 236, h: 24, anchor: "end",
            tex: `w_l z_l + w_u z_u = ${inspAt.tz.toFixed(2)}`,
            color: P.green, bg: P.greenPale, fontSize: 12.0
          });

          // 左侧放大的单区间 [z_l, z_u] 数轴与分摊柱 (x: 112..412, y: 604..718)
          const zxL = 122, zxU = 394, zyB = 706;
          const wR = inspAt.exactGrid ? 0 : inspAt.wu;
          const wL = inspAt.exactGrid ? 1 : inspAt.wl;
          const zMidX = S.lerp(zxL, zxU, wR);

          lg.appendChild(S.el("line", { x1: zxL - 20, y1: zyB, x2: zxU + 20, y2: zyB, stroke: P.slate, "stroke-width": 2 }));
          const hLeft = Math.max(8, wL * 74);
          const hRight = Math.max(8, wR * 74);
          lg.appendChild(S.el("rect", { x: zxL - 16, y: zyB - hLeft, width: 32, height: hLeft, rx: 5, fill: P.brand, "fill-opacity": 0.85 }));
          lg.appendChild(S.el("rect", { x: zxU - 16, y: zyB - hRight, width: 32, height: hRight, rx: 5, fill: P.teal, "fill-opacity": 0.85 }));

          // 中间脱格针
          lg.appendChild(S.el("line", { x1: zMidX, y1: zyB, x2: zMidX, y2: zyB - 76, stroke: P.gold, "stroke-width": 4.2 }));
          lg.appendChild(S.el("circle", { cx: zMidX, cy: zyB - 76, r: 6, fill: P.gold, stroke: P.white, "stroke-width": 1.6 }));
          S.mathLabel(lg, {
            x: clampVal(zMidX, zxL + 42, zxU - 42), y: zyB - 92,
            tex: `\\hat{\\mathcal{T}}z_j = ${inspAt.tz.toFixed(2)}`,
            size: 12.4, color: P.gold, anchor: "middle", w: 126, h: 20
          });
          S.mathLabel(lg, {
            x: zxL, y: zyB + 22, tex: `z_l = ${inspAt.zl.toFixed(0)}`,
            size: 12.6, color: P.brand, anchor: "middle", w: 72, h: 20
          });
          S.mathLabel(lg, {
            x: zxU, y: zyB + 22, tex: `z_u = ${inspAt.zu.toFixed(0)}`,
            size: 12.6, color: P.teal, anchor: "middle", w: 72, h: 20
          });

          // 右侧反距离权重公式读数卡 (x: 438..796, y: 604..736)
          lg.appendChild(S.el("rect", {
            x: 438, y: 604, width: 358, height: 132, rx: 9,
            fill: P.white, stroke: "#E2E8F0", "stroke-width": 1.15
          }));
          S.tex(lg, {
            x: 448, y: 612, w: 338, h: 32,
            tex: `w_l = \\frac{z_u - \\hat{\\mathcal{T}}z_j}{\\Delta z} = ${(wL * 100).toFixed(1)}\\%`,
            fontSize: 14.0, color: P.brand, align: "left"
          });
          S.tex(lg, {
            x: 448, y: 652, w: 338, h: 32,
            tex: `w_u = \\frac{\\hat{\\mathcal{T}}z_j - z_l}{\\Delta z} = ${(wR * 100).toFixed(1)}\\%`,
            fontSize: 14.0, color: P.teal, align: "left"
          });
          S.richText(lg, {
            x: 452, y: 694, w: 332, h: 36,
            text: "权重之和 $w_l + w_u = 1$，保持总概率守恒且一阶期望严格不变。",
            fontSize: 12.2, weight: 600, color: P.slate, lineHeight: 1.38
          });

          /* ---------- 中间轻分隔线 ---------- */
          g.appendChild(S.el("line", {
            x1: 826, y1: 158, x2: 826, y2: 750, stroke: "#E2E8F0", "stroke-width": 1.2
          }));

          /* ---------- 右侧开放舞台：同均值双分布 CDF 与 Cramér 收缩验算 (x: 842..1548, y: 152..752) ---------- */
          const rg = S.el("g", { opacity: rightOp });
          g.appendChild(rg);

          S.richText(rg, {
            x: 842, y: 152, w: 454, h: 32,
            text: "同均值双分布 CDF 与 Cramér $\\sqrt{\\gamma}$-收缩",
            fontSize: 17.6, weight: 800, color: P.navy
          });
          const sameMean = Math.abs(mu1 - mu2) < 0.03;
          mathPill(rg, S, {
            x: 1548, y: 167, w: 238, h: 28, anchor: "end",
            tex: sameMean
              ? `k=${floatK.toFixed(1)},\\;\\mathbb{E}[Z_1]=\\mathbb{E}[Z_2]=${mu1.toFixed(2)}`
              : `k=${floatK.toFixed(1)},\\;\\mu_1=${mu1.toFixed(2)},\\;\\mu_2=${mu2.toFixed(2)}`,
            color: P.brand, bg: P.pale, fontSize: 11.6
          });

          // 上部 CDF 对比卡片 (x: 842..1548, y: 188..462)
          rg.appendChild(S.el("rect", {
            x: 842, y: 188, width: 706, height: 274, rx: 12,
            fill: P.white,
            stroke: (isCramer || hKey === "cramer") ? P.teal : "#CBD5E1",
            "stroke-width": (isCramer || hKey === "cramer") ? 1.8 : 1.25
          }));

          // CDF 顶行说明图例
          const fLeg = [
            { x: 862, col: P.brand, txt: "$F_1(x)$：集中单峰（低方差）" },
            { x: 1094, col: P.red, txt: "$F_2(x)$：对称双峰（高风险）" },
            { x: 1326, col: P.teal, txt: "阴影：$|F_1 - F_2|$" }
          ];
          fLeg.forEach(fl => {
            rg.appendChild(S.el("rect", { x: fl.x, y: 201, width: 12, height: 12, rx: 3, fill: fl.col }));
            S.richText(rg, { x: fl.x + 18, y: 196, w: 214, h: 22, text: fl.txt, fontSize: 12.0, weight: 700, color: P.slate });
          });

          // CDF 坐标系 (x: 902..1522, y: 232..416)
          const fx0 = 902, fy0 = 232, fw0 = 620, fh0 = 184;
          const sxF = z => fx0 + ((z - C51_VMIN) / (C51_VMAX - C51_VMIN)) * fw0;
          const syF = v => fy0 + fh0 - clampVal(v, 0, 1) * fh0;

          [0, 0.5, 1.0].forEach(lv => {
            const yy = syF(lv);
            rg.appendChild(S.el("line", {
              x1: fx0, y1: yy, x2: fx0 + fw0, y2: yy,
              stroke: lv === 0 ? P.slate : "#E2E8F0", "stroke-width": lv === 0 ? 1.5 : 1
            }));
            S.mathLabel(rg, {
              x: fx0 - 8, y: yy, tex: lv.toFixed(1),
              size: 11.4, color: P.subtle, anchor: "end", w: 36, h: 18
            });
          });
          [-6, -3, 0, 3, 6].forEach(zv => {
            const xx = sxF(zv);
            rg.appendChild(S.el("line", {
              x1: xx, y1: fy0, x2: xx, y2: fy0 + fh0,
              stroke: "#F1F5F9", "stroke-width": 1
            }));
            S.mathLabel(rg, {
              x: xx, y: fy0 + fh0 + 16, tex: zv > 0 ? `+${zv}` : String(zv),
              size: 11.4, color: P.subtle, anchor: "middle", w: 36, h: 18
            });
          });

          // 绘制两步进 CDF 之间的差值阴影矩形（直接对应 W_1 与 Cramér 积分区）
          for (let i = 0; i < C51_N - 1; i++) {
            const x1 = sxF(C51_Z[i]);
            const x2 = sxF(C51_Z[i + 1]);
            const y1 = syF(curMet.F1[i]);
            const y2 = syF(curMet.F2[i]);
            const topY = Math.min(y1, y2);
            const hDiff = Math.abs(y1 - y2);
            if (hDiff > 0.6) {
              rg.appendChild(S.el("rect", {
                x: x1, y: topY, width: x2 - x1, height: hDiff,
                fill: P.tealLight, "fill-opacity": 0.24
              }));
            }
          }

          // 阶梯 CDF 曲线生成函数
          const buildStepCdf = F => {
            let d = `M ${sxF(C51_Z[0]).toFixed(1)} ${syF(0).toFixed(1)} `;
            for (let i = 0; i < C51_N; i++) {
              const xi = sxF(C51_Z[i]);
              const yi = syF(F[i]);
              d += `L ${xi.toFixed(1)} ${yi.toFixed(1)} `;
              if (i < C51_N - 1) {
                d += `L ${sxF(C51_Z[i + 1]).toFixed(1)} ${yi.toFixed(1)} `;
              }
            }
            return d;
          };
          rg.appendChild(S.el("path", { d: buildStepCdf(curMet.F1), fill: "none", stroke: P.brand, "stroke-width": 2.9 }));
          rg.appendChild(S.el("path", { d: buildStepCdf(curMet.F2), fill: "none", stroke: P.red, "stroke-width": 2.9, "stroke-dasharray": "7 4" }));

          // 底部实时均值与距离读数带
          S.richText(rg, {
            x: 858, y: 436, w: 676, h: 22,
            text: sameMean
              ? `均值完全相同（$\\mathbb{E}[Z_1]=${mu1.toFixed(2)},\\;\\mathbb{E}[Z_2]=${mu2.toFixed(2)}$），当前 $\\ell_2(F_1,F_2) = ${curMet.cramer.toFixed(3)}$，$W_1 = ${curMet.w1.toFixed(3)}$`
              : `边界 $[-7,+7]$ 裁剪致均值略异（$${mu1.toFixed(2)}$ vs $${mu2.toFixed(2)}$），当前 $\\ell_2 = ${curMet.cramer.toFixed(3)}$ 仍严格满足 $\\sqrt{\\gamma}$ 收缩`,
            fontSize: 12.0, weight: 700, color: P.navy, align: "center"
          });

          /* ---------- 右下角：Cramér 收缩曲线 + 定理 10.5 精确边界对比 (x: 842..1548, y: 476..752) ---------- */
          rg.appendChild(S.el("rect", {
            x: 842, y: 476, width: 706, height: 276, rx: 12,
            fill: "#F8FAFC", stroke: "#CBD5E1", "stroke-width": 1.25
          }));

          // 左半小图：迭代收缩曲线 (x: 898..1224, y: 516..706)
          const cx0 = 898, cy0 = 516, cw0 = 326, ch0 = 186;
          S.richText(rg, {
            x: 856, y: 486, w: 372, h: 22,
            text: `距离指数收缩（$\\sqrt{\\gamma}=${Math.sqrt(gamma).toFixed(3)}$，$\\gamma=${gamma.toFixed(2)}$）`,
            fontSize: 12.8, weight: 800, color: P.navy
          });
          rg.appendChild(S.el("rect", { x: cx0, y: cy0, width: cw0, height: ch0, rx: 6, fill: P.white, stroke: "#E2E8F0" }));

          const dMax = Math.max(1.2, chain.m0.w1, chain.m0.cramer) * 1.12;
          const sxC = k => cx0 + (k / chain.MAX_K) * cw0;
          const syC = v => cy0 + ch0 - clampVal(v / dMax, 0, 1) * ch0;

          [0, 0.5, 1.0].forEach(frac => {
            const lv = frac * dMax;
            const yy = syC(lv);
            rg.appendChild(S.el("line", { x1: cx0, y1: yy, x2: cx0 + cw0, y2: yy, stroke: "#F1F5F9", "stroke-width": 1 }));
            S.mathLabel(rg, { x: cx0 - 6, y: yy, tex: lv.toFixed(1), size: 11.0, color: P.subtle, anchor: "end", w: 36, h: 18 });
          });
          for (let k = 0; k <= chain.MAX_K; k += 2) {
            S.mathLabel(rg, { x: sxC(k), y: cy0 + ch0 + 15, tex: `k=${k}`, size: 11.0, color: P.subtle, anchor: "middle", w: 38, h: 18 });
          }

          const pathFrom = pts => pts.map((pt, i) => `${i === 0 ? "M" : "L"} ${sxC(pt[0]).toFixed(1)} ${syC(pt[1]).toFixed(1)}`).join(" ");
          rg.appendChild(S.el("path", { d: pathFrom(chain.w1BoundPts), fill: "none", stroke: P.brandLight, "stroke-width": 1.6, "stroke-dasharray": "4 3", opacity: 0.72 }));
          rg.appendChild(S.el("path", { d: pathFrom(chain.w1Pts), fill: "none", stroke: P.brand, "stroke-width": 2.4 }));
          rg.appendChild(S.el("path", { d: pathFrom(chain.crBoundPts), fill: "none", stroke: P.gold, "stroke-width": 1.9, "stroke-dasharray": "5 4" }));
          rg.appendChild(S.el("path", { d: pathFrom(chain.crPts), fill: "none", stroke: P.teal, "stroke-width": 3.0 }));

          // 当前迭代步竖线
          const curKX = sxC(floatK);
          rg.appendChild(S.el("line", { x1: curKX, y1: cy0, x2: curKX, y2: cy0 + ch0, stroke: P.red, "stroke-width": 1.5, "stroke-dasharray": "4 3" }));
          rg.appendChild(S.el("circle", { cx: curKX, cy: syC(curMet.cramer), r: 4.5, fill: P.teal, stroke: P.white, "stroke-width": 1.5 }));

          // 小图底端图例（原生 SVG 线段 + 离线 KaTeX 标签）
          const miniLeg = [
            { x: 862, col: P.teal, dash: false, txt: "Cramér $\\ell_2$", w: 96 },
            { x: 990, col: P.gold, dash: true, txt: "界 $(\\sqrt{\\gamma})^k$", w: 92 },
            { x: 1114, col: P.brand, dash: false, txt: "$W_1$", w: 46 }
          ];
          miniLeg.forEach(ml => {
            rg.appendChild(S.el("line", {
              x1: ml.x, y1: 734, x2: ml.x + 16, y2: 734,
              stroke: ml.col, "stroke-width": 2.4, "stroke-dasharray": ml.dash ? "4 3" : undefined
            }));
            S.richText(rg, {
              x: ml.x + 20, y: 724, w: ml.w, h: 20,
              text: ml.txt, fontSize: 11.4, weight: 700, color: ml.col
            });
          });

          // 右半定理 10.5 证明逻辑卡 (x: 1238..1534, y: 492..738)
          rg.appendChild(S.el("rect", {
            x: 1238, y: 492, width: 296, height: 246, rx: 10,
            fill: P.tealPale, stroke: P.teal, "stroke-opacity": 0.42, "stroke-width": 1.25
          }));
          S.richText(rg, {
            x: 1252, y: 502, w: 268, h: 24,
            text: "定理 10.5：为何改用 Cramér 距离",
            fontSize: 13.4, weight: 800, color: P.teal
          });
          S.richText(rg, {
            x: 1252, y: 532, w: 268, h: 66,
            text: "① 无投影 $\\mathcal{T}_\\pi$ 在 $W_p$ 下为 $\\gamma$-收缩，但叠加格点投影 $\\Phi$ 后不再保证 $W_p$ 收缩，且单样本 $W_1$ 梯度有偏。",
            fontSize: 12.2, weight: 600, color: P.ink, lineHeight: 1.42
          });
          S.richText(rg, {
            x: 1252, y: 604, w: 268, h: 72,
            text: "② 投影 $\\Phi$ 对 CDF 等价于 $L_2(\\mathbb{R})$ 分段常数正交投影（非扩张），故 $\\ell_2(\\Phi\\nu_1,\\Phi\\nu_2) \\le \\ell_2(\\nu_1,\\nu_2)$。",
            fontSize: 12.2, weight: 600, color: P.ink, lineHeight: 1.42
          });
          S.tex(rg, {
            x: 1248, y: 684, w: 276, h: 42,
            tex: "\\bar{d}_{\\mathrm{C}}(\\Phi\\mathcal{T}_\\pi Z_1, \\Phi\\mathcal{T}_\\pi Z_2) \\le \\sqrt{\\gamma}\\,\\bar{d}_{\\mathrm{C}}(Z_1, Z_2)",
            fontSize: 12.2, color: P.navy, align: "center",
            bg: P.white, border: P.teal, rx: 7
          });

          /* ---------- 底部联动 KaTeX 公式条 (y: 770..830) ---------- */
          S.linkedEq(g, {
            x: 52, y: 770, w: 1496, h: 60, fontSize: 15.6, ctx,
            tokens: [
              { tex: "(\\mathcal{T}_\\pi Z)(s,a) \\overset{D}{=} R + \\gamma Z(S',A')", key: "bellman", color: P.brand, bg: P.pale, w: 344 },
              { tex: "\\;\\xrightarrow{\\,\\Phi\\,}\\;", w: 58 },
              { tex: "\\Delta m_l = p_j \\frac{z_u - \\hat{\\mathcal{T}}z_j}{\\Delta z}", key: "proj", color: P.gold, bg: P.goldPale, w: 238 },
              { tex: ",\\;\\;", w: 24 },
              { tex: "\\ell_2(F_1,F_2) = \\Bigl(\\int (F_1-F_2)^2\\,\\mathrm{d}x\\Bigr)^{1/2}", key: "cramer", color: P.teal, bg: P.tealPale, w: 358 },
              { tex: "\\;\\le\\; \\sqrt{\\gamma}\\text{-收缩}", key: "cramer", color: P.teal, bg: P.tealPale, w: 152 }
            ]
          });
        }
      },

      /* ====================================================================
         节拍 4（自测）：第 10 章随堂数学自测（完整离线 KaTeX 排版）
         ==================================================================== */
      {
        tag: "自测",
        shortTitle: "随堂数学自测",
        title: "第 10 章随堂数学自测：稳定机制、选评解耦与 C51 收缩",
        core: "检验经验回放与目标网络分工、Double DQN 选评解耦公式，以及 C51 格点投影的 $\\sqrt{\\gamma}$ 收缩系数",
        caption: "完成本组 $3$ 道随堂数学自测题，巩固 DQN 稳定支柱、Double DQN 与 C51 定理 10.5。",
        duration: 4,
        render(g, progress, params, S) {
          const P = S.P;
          const cols = [
            {
              x: 56, title: "一、DQN 三大稳定与分解支柱", accent: P.brand, bg: P.pale,
              lines: [
                "经验回放池 $\\mathcal{D}$ 削弱时序样本相关，改变损失分布为 $d_{\\mathcal{D}}$",
                "目标网络 $\\theta^-$ 每 $C$ 步同步，分段固定自举标签抑制移动靶振荡",
                "Dueling 减去均值 $\\overline{A}(s)$ 强制零和，锁定 $V(s)$ 与优势可辨识性"
              ]
            },
            {
              x: 558, title: "二、最大化偏差与 Double DQN", accent: P.teal, bg: P.tealPale,
              lines: [
                "由 Jensen 不等式，含噪估计取最大恒有正偏 $\\mathbb{E}[\\max_a \\hat Q] \\ge \\max_a \\mathbb{E}[\\hat Q]$",
                "独立高斯噪声下偏差随动作数 $K$ 与 $\\sigma$ 按 $\\sigma\\sqrt{2\\ln K}$ 尺度增长",
                "Double DQN 令 $a^\\star = \\arg\\max_{a'} Q_\\theta(s',a')$，以 $Q_{\\theta^-}(s',a^\\star)$ 解耦估值"
              ]
            },
            {
              x: 1060, title: "三、C51 分布投影与 Cramér 收缩", accent: P.gold, bg: P.goldPale,
              lines: [
                "分布评价算子 $\\mathcal{T}_\\pi Z \\overset{D}{=} R + \\gamma Z(S',A')$ 保留多峰风险信息",
                "线性投影 $\\Phi$ 按反距离分摊脱格原子质量，严格守恒总概率与一阶均值",
                "定理 10.5：$\\Phi$ 在 $L_2$ 中正交非扩张，$\\Phi\\mathcal{T}_\\pi$ 在 Cramér 距离下 $\\sqrt{\\gamma}$-收缩"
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
                x: c.x + 24, y: 254 + li * 82, w: 436, h: 68,
                text: ln, fontSize: 15.6, weight: 600, color: P.ink, lineHeight: 1.48
              });
            });
          });
        },
        questions: [
          {
            type: "choice",
            prompt: "1. 在 DQN 中，经验回放池 $\\mathcal{D}$ 与每隔 $C$ 步同步一次的冻结目标网络 $\\theta^-$ 各自起什么核心作用？",
            options: [
              "经验回放削弱时序样本相关性并构造历史混合分布 $d_{\\mathcal{D}}$；目标网络 $\\theta^-$ 在每段 $C$ 步内固定自举标签 $y = r + \\gamma \\max_{a'} Q_{\\theta^-}(s', a')$，缓解移动靶振荡",
              "经验回放将离策略更新彻底转化为同策略分布；目标网络完全消除了含噪取最大带来的正向高估偏差",
              "经验回放仅在回合终止时写入单条记录；目标网络用于将离散动作空间转化为连续动作空间",
              "两者作用完全重合，均旨在切断神经网络隐藏层的参数共享"
            ],
            answer: 0,
            explain: "经验回放作用于样本相关性与损失加权分布（离策略混合 $d_{\\mathcal{D}}$），而冻结目标网络作用于自举目标的更新时序，每隔 $C$ 步才将 $\\theta$ 复制给 $\\theta^-$ 以分段固定回归标签；二者均不能消除最大化偏差或致命三元组本身。"
          },
          {
            type: "choice",
            prompt: "2. 下列哪一个更新目标公式准确表达了 Double DQN“在线网络 $\\theta$ 选动作、目标网络 $\\theta^-$ 估值”的解耦机制？",
            options: [
              "$y = r + \\gamma Q_{\\theta^-}\\!\\left(s',\\, \\arg\\max_{a'} Q_\\theta(s', a')\\right)$",
              "$y = r + \\gamma \\max_{a'} Q_{\\theta^-}(s', a')$",
              "$y = r + \\gamma Q_\\theta\\!\\left(s',\\, \\arg\\max_{a'} Q_{\\theta^-}(s', a')\\right)$",
              "$y = r + \\frac{\\gamma}{2}\\!\\left[\\max_{a'} Q_\\theta(s', a') + \\max_{a'} Q_{\\theta^-}(s', a')\\right]$"
            ],
            answer: 0,
            explain: "Double DQN 由在线网络参数 $\\theta$ 选出后继贪心动作 $a^\\star = \\arg\\max_{a'} Q_\\theta(s', a')$，再交由独立的冻结目标网络参数 $\\theta^-$ 对该动作估值 $Q_{\\theta^-}(s', a^\\star)$。当两网误差独立无偏且动作真值相同时，期望高估偏差由正值降至 $0$。"
          },
          {
            type: "number",
            prompt: "3. 根据定理 10.5（Rowland 等，2018），无投影分布评价算子 $\\mathcal{T}_\\pi$ 在 $1$-Wasserstein 距离下为 $\\gamma$-收缩，而 C51 格点线性投影复合算子 $\\Phi\\mathcal{T}_\\pi$ 在 Cramér 距离 $\\bar{d}_{\\mathrm{C}}$ 下为 $\\sqrt{\\gamma}$-收缩。当折扣率 $\\gamma = 0.81$ 时，求 $\\Phi\\mathcal{T}_\\pi$ 的 Cramér 收缩系数 $\\sqrt{\\gamma}$。",
            answer: 0.9,
            tol: 0.01,
            explain: "代入折扣率 $\\gamma = 0.81$ 得 $\\sqrt{\\gamma} = \\sqrt{0.81} = 0.9$。C51 线性投影 $\\Phi$ 在 $L_2(\\mathbb{R})$ 中等价于把累积分布函数向分段常数子空间作正交投影（非扩张），结合 $\\mathcal{T}_\\pi$ 在 Cramér 距离下的 $\\sqrt{\\gamma}$ 尺度齐次性，即证复合算子 $\\Phi\\mathcal{T}_\\pi$ 严格 $\\sqrt{\\gamma}$-收缩。"
          }
        ]
      }
    ]
  });
})();
