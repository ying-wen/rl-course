/* ==========================================================================
   第 11 章：策略梯度与行动者–评论者 (v2.1 分步引导与离线 KaTeX 版)
   5 节拍交互式矢量动画 · 严格对齐 Slides v2.1 Academic Blue 视觉语言
   统一数学记号：得分函数 ∇_θ log π_θ(a|s)、状态基线 b(s)、PPO 裁剪目标 L^CLIP(θ)、
   策略梯度定理、广义优势估计 GAE(λ)、TD3 截断双 Q 与 SAC 最大熵
   ========================================================================== */
(function () {
  "use strict";

  /* ---------- 通用数值与 UI 同步辅助函数 ---------- */
  function clampVal(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  function fmtSigned(v, digits) {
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
    x, y, text, tex, color, bg, border, fontSize = 13, anchor = "start",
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
      fill: bg, stroke: border || color, "stroke-opacity": strokeOpacity, "stroke-width": 1.3,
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
     核心数学引擎 1：节拍 1 二维得分函数梯度云与状态基线精确统计
     采用对偶成对抽样（24 个二维高斯策略得分向量 s^(m) = (a^(m)-θ)/σ^2），
     严格满足经验得分零均值 (1/M) ∑ s^(m) ≡ (0, 0)，从而对任意状态基线 b，
     经验梯度均值 μ = (1/M) ∑ (G^(m) - b) s^(m) 绝对零偏不变。
     ======================================================================== */
  const HALF_SCORES = [
    [1.34, 0.28, 0.24],
    [1.06, 0.92, -0.32],
    [0.54, 1.28, 0.18],
    [-0.16, 1.32, -0.22],
    [-0.86, 1.02, 0.28],
    [-1.28, 0.42, -0.18],
    [0.78, 0.16, -0.25],
    [0.58, 0.62, 0.34],
    [0.18, 0.80, -0.14],
    [-0.36, 0.74, 0.22],
    [-0.72, 0.46, -0.28],
    [1.18, -0.36, 0.16]
  ];

  const PG_SAMPLES = (function buildSamples() {
    const arr = [];
    HALF_SCORES.forEach(([sx, sy, noise]) => {
      const s2 = sx * sx + sy * sy;
      // 回报函数 G(a) 处处为正（无基线时全体同号），且轻微异方差使 b* 与 V_π(s) 接近但略有区分
      const gPos = 5.40 + 2.05 * sx + 1.12 * sy + 0.36 * (s2 - 1.15) + noise;
      const gNeg = 5.40 - 2.05 * sx - 1.12 * sy + 0.36 * (s2 - 1.15) - 0.85 * noise;
      arr.push({ sx, sy, s2, G: gPos });
      arr.push({ sx: -sx, sy: -sy, s2, G: gNeg });
    });
    return arr;
  })();

  function computeBeat1Stats(b) {
    const M = PG_SAMPLES.length;
    let mx = 0, my = 0;
    let meanG = 0;
    let sumS2 = 0;
    let sumGS2 = 0;
    const vecs = PG_SAMPLES.map(sp => {
      const adv = sp.G - b;
      const gx = adv * sp.sx;
      const gy = adv * sp.sy;
      mx += gx;
      my += gy;
      meanG += sp.G;
      sumS2 += sp.s2;
      sumGS2 += sp.G * sp.s2;
      return { gx, gy, adv, sx: sp.sx, sy: sp.sy, G: sp.G };
    });
    mx /= M;
    my /= M;
    meanG /= M;
    const meanS2 = sumS2 / M;
    const bStar = sumGS2 / sumS2;

    let cxx = 0, cyy = 0, cxy = 0;
    vecs.forEach(v => {
      const dx = v.gx - mx;
      const dy = v.gy - my;
      cxx += dx * dx;
      cyy += dy * dy;
      cxy += dx * dy;
    });
    cxx /= M;
    cyy /= M;
    cxy /= M;
    const totalVar = cxx + cyy;

    // 精确 2×2 协方差矩阵特征分解（用于绘制 1.35σ 置信椭圆）
    const tr = cxx + cyy;
    const diff = cxx - cyy;
    const disc = Math.sqrt(Math.max(0, diff * diff + 4 * cxy * cxy));
    const eig1 = Math.max(1e-4, 0.5 * (tr + disc));
    const eig2 = Math.max(1e-4, 0.5 * (tr - disc));
    const angleRad = 0.5 * Math.atan2(2 * cxy, diff);

    return {
      vecs, mx, my, meanG, meanS2, bStar,
      cxx, cyy, cxy, totalVar,
      rx1: Math.sqrt(eig1), rx2: Math.sqrt(eig2),
      angleDeg: (angleRad * 180) / Math.PI
    };
  }

  const B1_ZERO = computeBeat1Stats(0);
  const B1_STAR = computeBeat1Stats(B1_ZERO.bStar);
  const B1_VPI = B1_ZERO.meanG;
  const B1_BSTAR = B1_ZERO.bStar;

  /* ========================================================================
     核心数学引擎 2：节拍 2 PPO 裁剪目标与 1D 高斯策略分布漂移（精确 KL）
     旧策略 π_old = N(0, 1)，新策略 π_θ = N(μ_θ, 1)，采样动作 a_t = 1.5：
     概率比 r_t(θ) = N(1.5; μ_θ, 1) / N(1.5; 0, 1) = exp(1.5 μ_θ - 0.5 μ_θ^2)
     反解主支 μ_θ(r) = 1.5 - sqrt(2.25 - 2 ln r)，前向 KL 严格为 D_KL = 0.5 μ_θ^2
     ======================================================================== */
  const PPO_ACTION_A = 1.5;
  const PPO_ADV_MAG = 1.20;

  function gaussPdf(a, mu) {
    const z = a - mu;
    return Math.exp(-0.5 * z * z) / Math.sqrt(2 * Math.PI);
  }

  function ppoMuFromRatio(r) {
    const safeR = clampVal(r, 0.12, 2.95);
    const disc = Math.max(0, PPO_ACTION_A * PPO_ACTION_A - 2 * Math.log(safeR));
    return PPO_ACTION_A - Math.sqrt(disc);
  }

  function ppoKlFromRatio(r) {
    const mu = ppoMuFromRatio(r);
    return 0.5 * mu * mu;
  }

  function computeBeat2State(r, eps, advSign) {
    const A = advSign === "neg" ? -PPO_ADV_MAG : PPO_ADV_MAG;
    const lo = 1 - eps;
    const hi = 1 + eps;
    const rClip = clampVal(r, lo, hi);
    const lCpi = r * A;
    const lClippedArg = rClip * A;
    const lClip = Math.min(lCpi, lClippedArg);

    const isClipped = (A > 0 && r > hi + 1e-6) || (A < 0 && r < lo - 1e-6);
    const isRecovery = (A > 0 && r < lo - 1e-6) || (A < 0 && r > hi + 1e-6);
    const grad = isClipped ? 0 : A;
    const mu = ppoMuFromRatio(r);
    const kl = 0.5 * mu * mu;
    const klWallHi = ppoKlFromRatio(hi);
    const klWallLo = ppoKlFromRatio(lo);

    return {
      A, lo, hi, r, rClip, lCpi, lClippedArg, lClip,
      isClipped, isRecovery, grad, mu, kl, klWallHi, klWallLo
    };
  }

  /* ========================================================================
     核心数学引擎 3：节拍 3 GAE(λ) 指数加权 TD 残差与偏差–方差精确权衡
     遵循教材第 11.3.4 节评论者误差传播命题（有限 H=10 步混合折扣模型）：
     Bias(λ) = e_V · γ(1-λ) ∑_{j=1}^{H-1} (γλρ)^{j-1}
     Var(λ)  = σ_δ^2 ∑_{l=0}^{H-1} (γλ)^{2l}
     MSE(λ)  = Bias(λ)^2 + Var(λ)
     ======================================================================== */
  const GAE_H = 10;
  const GAE_RHO = 0.50;
  const GAE_SIGMA2 = 0.18;

  function computeGaePoint(lam, gamma, eV) {
    const gl = gamma * lam;
    let biasSum = 0;
    let varSum = 0;
    for (let j = 1; j < GAE_H; j++) {
      biasSum += Math.pow(gl * GAE_RHO, j - 1);
    }
    for (let l = 0; l < GAE_H; l++) {
      varSum += Math.pow(gl, 2 * l);
    }
    const bias = eV * gamma * (1 - lam) * biasSum;
    const bias2 = bias * bias;
    const variance = GAE_SIGMA2 * varSum;
    const mse = bias2 + variance;
    const effHorizon = 1 / Math.max(0.02, 1 - gl);
    return { lam, gl, bias, bias2, variance, mse, effHorizon };
  }

  function findOptimalGaeLam(gamma, eV) {
    let bestLam = 0;
    let bestMse = Infinity;
    for (let i = 0; i <= 200; i++) {
      const l = i / 200;
      const pt = computeGaePoint(l, gamma, eV);
      if (pt.mse < bestMse) {
        bestMse = pt.mse;
        bestLam = l;
      }
    }
    return { bestLam, bestMse };
  }


  /* ========================================================================
     独立封装的节拍 4（原第 12 章节拍 2）：TD3 截断双 Q 与 SAC 双峰逃逸
     使用子 IIFE 严格隔离所有辅助函数与常量，杜绝标识符冲突
     ======================================================================== */
  const CH11_BEAT4_TD3_SAC = (function () {
    function clampVal(v, lo, hi) {
      return Math.max(lo, Math.min(hi, v));
    }

    function lerpVal(a, b, t) {
      return a + (b - a) * clampVal(t, 0, 1);
    }

    function easeOutCubic(t) {
      const x = clampVal(t, 0, 1);
      return 1 - Math.pow(1 - x, 3);
    }

    function easeInOutCubic(t) {
      const x = clampVal(t, 0, 1);
      return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2;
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

    /* 带离线 KaTeX 支持的圆角胶囊 */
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
       数学引擎 2（节拍 2）：含噪双评论者地形、目标策略平滑与 DDPG/TD3/SAC 竞赛
       ======================================================================== */
    function qTrueB2(a) {
      return (
        1.60 * Math.exp(-Math.pow(a + 1.00, 2) / 0.28) +
        2.32 * Math.exp(-Math.pow(a - 1.05, 2) / 0.30) -
        0.06 * a * a
      );
    }

    function dqTrueB2(a) {
      return (
        1.60 * Math.exp(-Math.pow(a + 1.00, 2) / 0.28) * (-2 * (a + 1.00) / 0.28) +
        2.32 * Math.exp(-Math.pow(a - 1.05, 2) / 0.30) * (-2 * (a - 1.05) / 0.30) -
        0.12 * a
      );
    }

    function evalCriticPoint(a, sigma, phase) {
      const qt = qTrueB2(a);
      // 两个独立含噪评论者：各自在局部/全局峰邻域存在错峰虚假尖峰，使单 Q 必有正向高估而 min(Q1, Q2) 削去全部孤立尖峰
      const s1a = 1.05 + 0.10 * Math.sin(phase);
      const s1b = -0.68 + 0.08 * Math.cos(phase * 0.8);
      const s2a = 0.52 + 0.09 * Math.cos(phase * 0.9);
      const s2b = -1.28 + 0.08 * Math.sin(phase * 0.7);
      const spike1 = 1.35 * Math.exp(-Math.pow((a - s1a) / 0.072, 2)) + 1.05 * Math.exp(-Math.pow((a - s1b) / 0.068, 2));
      const spike2 = 1.20 * Math.exp(-Math.pow((a - s2a) / 0.072, 2)) + 1.15 * Math.exp(-Math.pow((a - s2b) / 0.068, 2));
      const osc1 = 0.42 * Math.sin(3.6 * a + phase) + 0.24 * Math.cos(7.4 * a - 0.35 * phase);
      const osc2 = -0.44 * Math.sin(3.6 * a + phase) - 0.22 * Math.cos(7.1 * a + 0.55 * phase);
      const q1 = qt + sigma * (osc1 + spike1);
      const q2 = qt + sigma * (osc2 + spike2 - 0.18 * Math.exp(-Math.pow((a - s1a) / 0.14, 2)));
      const qMin = Math.min(q1, q2);
      return { qt, q1, q2, qMin };
    }

    // 计算完整地形网格（含目标策略平滑 𝔼[min(Q_1, Q_2)(s', a' + clip(ε,-c,c))]）
    function computeTerrainB2(sigma, smoothC, phase) {
      const N = 150;
      const as = new Array(N + 1);
      const qt = new Array(N + 1);
      const q1 = new Array(N + 1);
      const q2 = new Array(N + 1);
      const qMin = new Array(N + 1);
      const qSmooth = new Array(N + 1);

      let maxTrue = -Infinity, maxQ1 = -Infinity, maxMin = -Infinity, maxSmooth = -Infinity;
      for (let i = 0; i <= N; i++) {
        const a = -2.0 + (4.0 * i) / N;
        const pt = evalCriticPoint(a, sigma, phase);
        as[i] = a;
        qt[i] = pt.qt;
        q1[i] = pt.q1;
        q2[i] = pt.q2;
        qMin[i] = pt.qMin;
        if (pt.qt > maxTrue) maxTrue = pt.qt;
        if (pt.q1 > maxQ1) maxQ1 = pt.q1;
        if (pt.qMin > maxMin) maxMin = pt.qMin;
      }

      // 截断高斯核平滑（9 点正态加权平均，范围 [-smoothC, +smoothC]）
      const K_OFF = [-1.0, -0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75, 1.0];
      const K_W = K_OFF.map(u => Math.exp(-0.5 * Math.pow(u * 1.65, 2)));
      const K_SUM = K_W.reduce((s, w) => s + w, 0);

      for (let i = 0; i <= N; i++) {
        if (smoothC <= 0.005) {
          qSmooth[i] = qMin[i];
        } else {
          let acc = 0;
          for (let m = 0; m < K_OFF.length; m++) {
            const aOff = clampVal(as[i] + K_OFF[m] * smoothC, -2.0, 2.0);
            const idxF = ((aOff + 2.0) / 4.0) * N;
            const lo = clampVal(Math.floor(idxF), 0, N);
            const hi = clampVal(lo + 1, 0, N);
            const frac = idxF - lo;
            const val = qMin[lo] * (1 - frac) + qMin[hi] * frac;
            acc += K_W[m] * val;
          }
          qSmooth[i] = acc / K_SUM;
        }
        if (qSmooth[i] > maxSmooth) maxSmooth = qSmooth[i];
      }

      return {
        as, qt, q1, q2, qMin, qSmooth,
        maxTrue,
        singleBias: maxQ1 - maxTrue,
        doubleBias: maxMin - maxTrue,
        smoothBias: maxSmooth - maxTrue
      };
    }

    // 确定性伪随机序列（保障跨帧与跨参数平滑一致）
    const B2_NOISE_SEQ = (function () {
      let seed = 12042026;
      const rand = () => {
        seed = (seed * 1664525 + 1013904223) >>> 0;
        return (seed + 0.5) / 4294967296;
      };
      const arr = [];
      for (let i = 0; i < 120; i++) {
        const u1 = Math.max(1e-6, rand());
        const u2 = rand();
        arr.push(Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2));
      }
      return arr;
    })();

    // DDPG vs TD3 vs SAC 在双峰欺骗地形上的 80 轮实时优化竞赛
    function simulateRaceB2(sigma, smoothC, alpha) {
      const MAX_IT = 80;
      const hist = { ddpg: [], td3: [], sac: [] };

      // 统一初始动作 a0 = -1.35（位于局部左峰盆地）
      let aDdpg = -1.35, biasDdpg = 0.08 * sigma;
      let aTd3 = -1.35, biasTd3 = 0.0;
      let muSac = -0.82; // 2 * tanh(-0.82) ≈ -1.35
      let biasSac = 0.0;
      let sigExplore = 0.10 + 1.18 * alpha; // 初始重参数化探索宽度

      // 数值斜率辅助
      const numGrad = (fn, x) => (fn(clampVal(x + 0.025, -1.96, 1.96)) - fn(clampVal(x - 0.025, -1.96, 1.96))) / 0.05;

      for (let k = 0; k <= MAX_IT; k++) {
        const eps = B2_NOISE_SEQ[k % B2_NOISE_SEQ.length];
        const aSacMean = 2.0 * Math.tanh(muSac);

        // 根据当前曲率自适应调节策略标准差（在陡峭全局峰处按 Laplace 精度 √(α / κ_Q) 收窄，在探索期保持宽采样）
        const onGlobalPeak = aSacMean > 0.65;
        const laplaceSig = Math.sqrt(Math.max(0.01, alpha) / 14.5);
        const targetSig = onGlobalPeak ? laplaceSig : (0.09 + 1.16 * alpha);
        sigExplore += (targetSig - sigExplore) * (onGlobalPeak ? 0.18 : 0.08);

        // SAC 期望回报（通过 7 点重参数化采样 a = 2 tanh(μ + σ_π ξ) 积分）
        const xiNodes = [-1.50, -1.00, -0.50, 0.0, 0.50, 1.00, 1.50];
        const xiW = [0.06, 0.13, 0.20, 0.22, 0.20, 0.13, 0.06];
        let sacExpRet = 0;
        for (let m = 0; m < xiNodes.length; m++) {
          const am = 2.0 * Math.tanh(muSac + sigExplore * xiNodes[m]);
          sacExpRet += xiW[m] * qTrueB2(am);
        }

        hist.ddpg.push({ k, a: aDdpg, ret: qTrueB2(aDdpg), bias: biasDdpg });
        hist.td3.push({ k, a: aTd3, ret: qTrueB2(aTd3), bias: biasTd3 });
        hist.sac.push({ k, a: aSacMean, ret: sacExpRet, bias: biasSac, spread: clampVal(sigExplore * 0.95, 0.12, 0.85) });

        if (k === MAX_IT) break;

        // 1. DDPG 更新：单评论者正向自举放大 + 沿含噪斜率爬坡（易被窄尖峰拉偏并困于左峰）
        const ddpgCritic = a => evalCriticPoint(a, sigma, 0.22 * k).q1;
        const gDdpg = clampVal(numGrad(ddpgCritic, aDdpg), -3.2, 3.2);
        const spikePull = sigma * 0.24 * eps;
        aDdpg = clampVal(aDdpg + 0.046 * gDdpg + spikePull, -1.88, -0.35);
        biasDdpg = 0.905 * biasDdpg + 0.36 * sigma + 0.085 * sigma * Math.abs(eps);

        // 2. TD3 更新：截断双 Q + 目标平滑抑制高估，每 d=2 步延迟更新行动者
        const smoothScale = clampVal(1 - smoothC / 0.42, 0.18, 1.0);
        if (k % 2 === 0) {
          const td3Critic = a => {
            const pt = evalCriticPoint(a, sigma * smoothScale * 0.52, 0.15 * k);
            return pt.qMin;
          };
          const gTd3 = clampVal(numGrad(td3Critic, aTd3), -2.5, 2.5);
          aTd3 = clampVal(aTd3 + 0.058 * gTd3, -1.88, -0.20);
        }
        const td3TargetBias = -sigma * (0.14 + 0.10 * (smoothC / 0.35)) + 0.025 * sigma * eps;
        biasTd3 = 0.84 * biasTd3 + 0.16 * td3TargetBias;

        // 3. SAC 更新：双软评论者取小 + 重参数化多点探索 + 最大熵跨谷迁移
        const probeSig = Math.max(sigExplore, 0.09 + 1.15 * alpha * (onGlobalPeak ? 0.38 : 1.0));
        const probeNodes = [-1.85, -1.25, -0.65, 0.0, 0.65, 1.25, 1.85];
        let wSum = 0;
        let uNum = 0;
        let maxScore = -Infinity;
        const scores = new Array(probeNodes.length);
        const uVals = new Array(probeNodes.length);
        const tauEff = Math.max(0.09, alpha * 0.82);
        for (let m = 0; m < probeNodes.length; m++) {
          const jitter = 0.10 * eps;
          const um = muSac + probeSig * (probeNodes[m] + jitter);
          const am = 2.0 * Math.tanh(um);
          const qEst = evalCriticPoint(am, sigma * 0.32, 0.12 * k).qMin;
          const sc = qEst / tauEff;
          scores[m] = sc;
          uVals[m] = um;
          if (sc > maxScore) maxScore = sc;
        }
        for (let m = 0; m < probeNodes.length; m++) {
          const wm = Math.exp(scores[m] - maxScore);
          wSum += wm;
          uNum += wm * uVals[m];
        }
        const targetMu = clampVal(uNum / (wSum || 1), -1.45, 1.45);
        const sacRate = 0.09 + 0.055 * clampVal(alpha, 0, 0.8);
        muSac = clampVal(muSac + sacRate * (targetMu - muSac) + 0.028 * dqTrueB2(aSacMean), -1.45, 1.45);
        const sacTargetBias = -sigma * 0.12 + 0.022 * sigma * eps;
        biasSac = 0.84 * biasSac + 0.16 * sacTargetBias;
      }

      return hist;
    }

    return {
        tag: "算法",
        shortTitle: "TD3 与 SAC 双峰逃逸",
        title: "连续控制与最大熵：$\\mathrm{TD3}$ 截断双 $Q$ 与 $\\mathrm{SAC}$ 双峰逃逸",
        core: "$\\mathrm{TD3}$ 以 $\\min(Q_{\\phi_1},Q_{\\phi_2})$ 与目标平滑抑高估；$\\mathrm{SAC}$ 借熵项与重参数化跨谷寻优",
        caption: "左侧观察含噪双评论者、截断下包络与目标策略平滑如何削去虚假尖峰；右侧追踪 DDPG、TD3 与 SAC 在双峰任务上的实时回报与高估误差演进。",
        footer: "第 11 章 · 连续控制与最大熵：DDPG / TD3 截断双评论者与 SAC 双峰逃逸（§11.6–11.9）",
        steps: [
          {
            short: "单评论者噪声与虚假尖峰高估",
            focus: "single",
            duration: 6.8,
            caption: "当评论者 $Q_{\\phi_1}(s, a)$（蓝虚线）含逼近噪声与窄伪峰时，确定性策略梯度专挑正向高估尖峰爬坡；在自举循环中，DDPG（红线）的评论者高估误差持续累积放大。",
            onEnter(sim, params) {
              if (!sim) return;
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.iterFloat = 10;
              params.sigma = 0.30;
              params.smoothC = 0.20;
              params.alpha = 0.32;
              syncDockSlider(0, 0.30, "0.30");
              syncDockSlider(1, 0.20, "0.20");
              syncDockSlider(2, 0.32, "0.32");
            }
          },
          {
            short: "$\\mathrm{TD3}$ 截断双 $Q$ 与目标平滑",
            focus: "td3",
            duration: 7.2,
            caption: "TD3 引入独立双评论者取小 $\\min(Q_{\\phi_1}, Q_{\\phi_2})$（青实线）削去孤立正向尖峰，再叠加目标策略平滑 $\\tilde{a}' = \\mu_{\\theta'}(s') + \\mathrm{clip}(\\epsilon, -c, c)$ 与延迟行动者更新（每 $d=2$ 步更新一次），将高估误差稳压在零附近。",
            onEnter(sim) {
              if (!sim) return;
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.iterFloat = 34;
            }
          },
          {
            short: "$\\mathrm{SAC}$ 最大熵与重参数化跨谷逃逸",
            focus: "sac",
            duration: 7.5,
            caption: "TD3 虽消除高估仍滞留左峰盆地；SAC 结合双评论者取小、最大熵奖励与重参数化采样 $a = \\tanh(\\mu + \\sigma \\odot \\xi)$，持续跨越低谷探测到右侧全局高峰并实现回报反超。",
            onEnter(sim) {
              if (!sim) return;
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.iterFloat = 26;
            }
          },
          {
            short: "调噪声 $\\sigma$、平滑半径 $c$ 与温度 $\\alpha$",
            focus: "free",
            duration: 7.0,
            caption: "自由实验模式：调节下方噪声 $\\sigma$、平滑截断 $c$ 与 SAC 温度 $\\alpha$（试将 $\\alpha$ 降至 $0.10$ 以下观察 SAC 退回局部左峰），或点击步进与重置观察实时竞赛过程。",
            onEnter(sim) {
              if (!sim) return;
              sim.userOverride = false;
              sim.stepClock = 0;
              if (sim.iterFloat < 65) sim.iterFloat = 78;
            }
          }
        ],
        controls: [
          {
            id: "sigma",
            type: "slider",
            label: "估计噪声 $\\sigma$",
            min: 0.05, max: 0.55, step: 0.05, default: 0.30,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "smoothC",
            type: "slider",
            label: "平滑半径 $c$",
            min: 0.00, max: 0.35, step: 0.05, default: 0.20,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "alpha",
            type: "slider",
            label: "$\\mathrm{SAC}$ 温度 $\\alpha$",
            min: 0.05, max: 0.80, step: 0.05, default: 0.32,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "step10",
            type: "button",
            label: "推进 $10$ 轮",
            tone: "teal",
            onClick(_p, sim, h) {
              if (sim) {
                sim.userOverride = true;
                sim.iterFloat = Math.min(80, sim.iterFloat + 10);
              }
              if (h && h.rerender) h.rerender();
            }
          },
          {
            id: "resetRace",
            type: "button",
            label: "重置竞赛",
            tone: "gold",
            onClick(_p, sim, h) {
              if (sim) {
                sim.userOverride = true;
                sim.iterFloat = 0;
              }
              if (h && h.rerender) h.rerender();
            }
          }
        ],
        sim: {
          init() {
            return {
              iterFloat: 12,
              phase: 0.35,
              stepClock: 0,
              userOverride: false
            };
          },
          step(sim, dt, _params, stepInfo) {
            if (!sim) return;
            const safeDt = clampVal(dt, 0.001, 0.06);
            const focus = (stepInfo && stepInfo.stepFocus) || "free";
            sim.stepClock += safeDt;
            sim.phase += safeDt * 0.45; // 轻缓噪声相位演进

            if (!sim.userOverride) {
              if (focus === "single") {
                sim.iterFloat = clampVal(10 + sim.stepClock * 5.2, 0, 42);
              } else if (focus === "td3") {
                sim.iterFloat = clampVal(34 + sim.stepClock * 4.5, 0, 62);
              } else if (focus === "sac") {
                sim.iterFloat = clampVal(24 + sim.stepClock * 8.2, 0, 80);
              } else {
                sim.iterFloat = Math.min(80, sim.iterFloat + safeDt * 7.5);
              }
            } else {
              sim.iterFloat = Math.min(80, sim.iterFloat + safeDt * 6.5);
            }
          },
          onParamChange(sim) {
            if (!sim) return;
            sim.userOverride = true;
            if (sim.iterFloat < 24) sim.iterFloat = 45;
          }
        },
        render(g, progress, params, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const isThumb = !!ctx.isThumbnail;
          const sim = ctx.sim || { iterFloat: 76, phase: 0.5, stepClock: 4 };
          const stepFocus = isThumb ? "free" : (ctx.stepFocus || "free");
          const hKey = ctx.hoverKey || null;

          const sigma = clampVal(params.sigma, 0.05, 0.55);
          const smoothC = clampVal(params.smoothC, 0.00, 0.35);
          const alpha = clampVal(params.alpha, 0.05, 0.80);
          const curIter = isThumb ? 78 : clampVal(Math.round(sim.iterFloat), 0, 80);
          const phase = isThumb ? 0.40 : sim.phase;

          const terrain = computeTerrainB2(sigma, smoothC, phase);
          const race = simulateRaceB2(sigma, smoothC, alpha);
          const curD = race.ddpg[curIter];
          const curT = race.td3[curIter];
          const curS = race.sac[curIter];

          const isSingle = stepFocus === "single";
          const isTd3 = stepFocus === "td3";
          const isSac = stepFocus === "sac";

          const clipHot = hKey === "clipq" || isTd3;
          const smoothHot = hKey === "smooth" || isTd3;
          const sacHot = hKey === "sac" || isSac;

          /* ---------- 左侧开放舞台：含噪双评论者地形 + 截断下包络 + 目标平滑 ---------- */
          S.richText(g, {
            x: 54, y: 155, w: 500, h: 34,
            text: "含噪双评论者地形与目标平滑机制",
            fontSize: 18.5, weight: 800, color: P.navy
          });
          mathPill(g, S, {
            x: 812, y: 172, w: 230, h: 28, anchor: "end",
            text: `平滑窗口 $\\pm c = \\pm ${smoothC.toFixed(2)}$`,
            color: P.purple, bg: P.purplePale, fontSize: 12.4
          });

          const tx = 108, ty = 210, tw = 688, th = 374;
          const yLo = -0.55, yHi = 3.25;
          const sxA = a => tx + ((a + 2.0) / 4.0) * tw;
          const syQ = v => ty + th - ((clampVal(v, yLo, yHi) - yLo) / (yHi - yLo)) * th;

          g.appendChild(S.el("rect", {
            x: 54, y: 196, width: 758, height: 446, rx: 12,
            fill: P.white, stroke: (clipHot || smoothHot) ? P.teal : "#CBD5E1",
            "stroke-width": (clipHot || smoothHot) ? 1.8 : 1.25
          }));

          // 势垒低谷带
          g.appendChild(S.el("rect", {
            x: sxA(-0.38), y: ty + 4, width: sxA(0.32) - sxA(-0.38), height: th - 4,
            fill: P.goldPale, "fill-opacity": 0.62
          }));
          S.richText(g, {
            x: sxA(-0.03) - 56, y: ty + 10, w: 112, h: 22,
            text: "低谷势垒区", fontSize: 12.0, weight: 700, color: P.gold, align: "center"
          });

          // 网格线与刻度
          [0, 0.8, 1.6, 2.4, 3.0].forEach(yv => {
            const yy = syQ(yv);
            g.appendChild(S.el("line", {
              x1: tx, y1: yy, x2: tx + tw, y2: yy,
              stroke: yv === 0 ? "#CBD5E1" : "#E2E8F0", "stroke-width": 1
            }));
            S.mathLabel(g, {
              x: tx - 8, y: yy, tex: yv.toFixed(1),
              size: 11.8, color: P.subtle, anchor: "end", w: 42, h: 18
            });
          });
          [-2, -1, 0, 1, 2].forEach(av => {
            const xx = sxA(av);
            g.appendChild(S.el("line", {
              x1: xx, y1: ty, x2: xx, y2: ty + th,
              stroke: "#F1F5F9", "stroke-width": 1
            }));
            S.mathLabel(g, {
              x: xx, y: ty + th + 16, tex: av.toFixed(1),
              size: 11.8, color: P.slate, anchor: "middle", w: 38, h: 18
            });
          });
          g.appendChild(S.el("line", { x1: tx, y1: ty + th, x2: tx + tw, y2: ty + th, stroke: P.slate, "stroke-width": 1.5 }));
          g.appendChild(S.el("line", { x1: tx, y1: ty, x2: tx, y2: ty + th, stroke: P.slate, "stroke-width": 1.4 }));
          S.richText(g, {
            x: tx + tw / 2 - 140, y: 612, w: 280, h: 22,
            text: "连续动作 $a \\in [-2, +2]$（均由 $a_0 = -1.35$ 出发）",
            fontSize: 12.6, weight: 600, color: P.muted, align: "center"
          });

          const buildCurve = arr => terrain.as.map((a, i) =>
            `${i === 0 ? "M" : "L"} ${sxA(a).toFixed(1)} ${syQ(arr[i]).toFixed(1)}`
          ).join(" ");

          // 1. 真实价值曲线 Q*(s, a)
          g.appendChild(S.el("path", {
            d: buildCurve(terrain.qt), fill: "none", stroke: "#64748B",
            "stroke-width": 2.0, "stroke-dasharray": "6 4", opacity: 0.85
          }));

          // 2. Q_phi1 (蓝虚线) 与 Q_phi2 (金虚线)
          g.appendChild(S.el("path", {
            d: buildCurve(terrain.q1), fill: "none", stroke: P.brandLight,
            "stroke-width": isSingle ? 2.8 : 1.7, "stroke-dasharray": "5 3",
            opacity: isSingle ? 0.95 : 0.70
          }));
          g.appendChild(S.el("path", {
            d: buildCurve(terrain.q2), fill: "none", stroke: P.goldLight,
            "stroke-width": isSingle ? 1.1 : 1.7, "stroke-dasharray": "5 3",
            opacity: isSingle ? 0.30 : 0.72
          }));

          // 3. 截断双 Q 下包络 min(Q_phi1, Q_phi2) (青实线)
          if (!isSingle) {
            g.appendChild(S.el("path", {
              d: buildCurve(terrain.qMin), fill: "none", stroke: P.teal,
              "stroke-width": clipHot ? 3.5 : 2.6, opacity: 0.95
            }));
          }

          // 4. 目标策略平滑后曲线（紫实线）及 TD3 当前点平滑核区间
          if (!isSingle && smoothC > 0.01) {
            g.appendChild(S.el("path", {
              d: buildCurve(terrain.qSmooth), fill: "none", stroke: P.purple,
              "stroke-width": smoothHot ? 3.2 : 2.2, opacity: 0.90
            }));
            // 在 TD3 当前位置展示平滑采样窗口 [a - c, a + c]
            const xSwL = sxA(clampVal(curT.a - smoothC, -2, 2));
            const xSwR = sxA(clampVal(curT.a + smoothC, -2, 2));
            g.appendChild(S.el("rect", {
              x: xSwL, y: ty + 32, width: Math.max(4, xSwR - xSwL), height: th - 32,
              fill: P.purple, "fill-opacity": smoothHot ? 0.14 : 0.07,
              stroke: P.purple, "stroke-opacity": 0.45, "stroke-dasharray": "4 3"
            }));
          }

          // 5. 三个算法的实时粒子（DDPG 红 / TD3 金 / SAC 青+探索光环）
          const xD = sxA(curD.a), yD = syQ(qTrueB2(curD.a));
          const xT = sxA(curT.a), yT = syQ(qTrueB2(curT.a));
          const xS = sxA(curS.a), yS = syQ(qTrueB2(curS.a));

          // SAC 重参数化探索分布宽度
          const haloRx = Math.max(16, (curS.spread / 4.0) * tw);
          g.appendChild(S.el("ellipse", {
            cx: xS, cy: yS, rx: haloRx, ry: 20,
            fill: P.tealLight, "fill-opacity": sacHot ? 0.28 : 0.18,
            stroke: P.teal, "stroke-width": 1.5, "stroke-dasharray": "5 3"
          }));

          // 粒子圆点
          g.appendChild(S.el("circle", { cx: xD, cy: yD, r: 7.5, fill: P.red, stroke: P.white, "stroke-width": 2.2 }));
          g.appendChild(S.el("circle", { cx: xT, cy: yT, r: 7.5, fill: P.gold, stroke: P.white, "stroke-width": 2.2 }));
          g.appendChild(S.el("circle", { cx: xS, cy: yS, r: 8.5, fill: P.teal, stroke: P.white, "stroke-width": 2.4 }));

          // 清晰分离的粒子标签
          S.mathLabel(g, {
            x: clampVal(xS, tx + 42, tx + tw - 42), y: Math.max(ty + 24, yS - 26),
            tex: "\\mathrm{SAC}", size: 12.6, color: P.teal, anchor: "middle", w: 60, h: 20,
            bg: "rgba(255,255,255,0.92)", border: P.teal, rx: 5
          });
          S.mathLabel(g, {
            x: clampVal(xT - 28, tx + 38, tx + tw - 38), y: Math.min(ty + th - 16, yT + 24),
            tex: "\\mathrm{TD3}", size: 11.8, color: P.gold, anchor: "middle", w: 54, h: 19,
            bg: "rgba(255,255,255,0.92)", border: P.gold, rx: 5
          });
          S.mathLabel(g, {
            x: clampVal(xD + 30, tx + 42, tx + tw - 42), y: Math.max(ty + 46, yD - 22),
            tex: "\\mathrm{DDPG}", size: 11.6, color: P.red, anchor: "middle", w: 64, h: 19,
            bg: "rgba(255,255,255,0.92)", border: P.red, rx: 5
          });

          // 左上简洁图例卡
          g.appendChild(S.el("rect", {
            x: tx + 10, y: ty + 8, width: 214, height: 92, rx: 8,
            fill: "rgba(255,255,255,0.94)", stroke: "#CBD5E1", "stroke-width": 1.1
          }));
          const legItems = [
            { y: ty + 23, col: P.brandLight, dash: "4 2", tex: "Q_{\\phi_1}(s,a)" },
            { y: ty + 43, col: P.goldLight, dash: "4 2", tex: "Q_{\\phi_2}(s,a)" },
            { y: ty + 63, col: P.teal, dash: null, tex: "\\min(Q_{\\phi_1}, Q_{\\phi_2})" },
            { y: ty + 83, col: P.purple, dash: null, tex: "\\text{目标平滑}\\;(\\pm c)" }
          ];
          legItems.forEach(li => {
            g.appendChild(S.el("line", {
              x1: tx + 20, y1: li.y, x2: tx + 46, y2: li.y,
              stroke: li.col, "stroke-width": 2.6, "stroke-dasharray": li.dash || undefined
            }));
            S.tex(g, {
              x: tx + 52, y: li.y - 10, w: 164, h: 20,
              tex: li.tex, fontSize: 12.0, color: P.navy, align: "left"
            });
          });

          // --- 左下：三种目标峰值高估偏差对照三卡 (y: 656 .. 754) ---
          const biasCards = [
            {
              x: 54, w: 242, title: "单 $Q$ 峰值偏差",
              val: terrain.singleBias, col: P.red, bg: P.redPale,
              sub: "乐观尖峰放大"
            },
            {
              x: 312, w: 242, title: "截断双 $Q$ 偏差",
              val: terrain.doubleBias, col: P.teal, bg: P.tealPale,
              sub: "下包络削去伪峰"
            },
            {
              x: 570, w: 242, title: "目标平滑后偏差",
              val: terrain.smoothBias, col: P.purple, bg: P.purplePale,
              sub: "邻域平均抑窄峰"
            }
          ];
          biasCards.forEach(bc => {
            g.appendChild(S.el("rect", {
              x: bc.x, y: 656, width: bc.w, height: 98, rx: 10,
              fill: bc.bg, stroke: bc.col, "stroke-opacity": 0.45, "stroke-width": 1.3
            }));
            S.richText(g, {
              x: bc.x + 8, y: 664, w: bc.w - 16, h: 22,
              text: bc.title, fontSize: 12.8, weight: 700, color: bc.col, align: "center"
            });
            S.tex(g, {
              x: bc.x + 8, y: 688, w: bc.w - 16, h: 34,
              tex: fmtSigned(bc.val, 3), fontSize: 21, color: P.navy, align: "center"
            });
            S.richText(g, {
              x: bc.x + 8, y: 726, w: bc.w - 16, h: 20,
              text: bc.sub, fontSize: 11.6, weight: 600, color: P.muted, align: "center"
            });
          });

          /* ---------- 中间轻量分隔线 ---------- */
          g.appendChild(S.el("line", {
            x1: 828, y1: 162, x2: 828, y2: 750, stroke: "#E2E8F0", "stroke-width": 1.2
          }));

          /* ---------- 右侧开放舞台：DDPG vs TD3 vs SAC 实时优化竞赛曲线 ---------- */
          S.richText(g, {
            x: 846, y: 155, w: 460, h: 34,
            text: "实时优化竞赛：$\\mathrm{DDPG}$ vs $\\mathrm{TD3}$ vs $\\mathrm{SAC}$",
            fontSize: 18.2, weight: 800, color: P.navy
          });
          mathPill(g, S, {
            x: 1548, y: 172, w: 184, h: 28, anchor: "end",
            text: `迭代轮次 $k = ${curIter} / 80$`,
            color: P.brand, bg: P.pale, fontSize: 12.6
          });

          // --- 右上：真实回报曲线 (y: 196 .. 436) ---
          g.appendChild(S.el("rect", {
            x: 846, y: 196, width: 702, height: 242, rx: 12,
            fill: P.white, stroke: sacHot ? P.teal : "#CBD5E1",
            "stroke-width": sacHot ? 1.8 : 1.25
          }));
          S.richText(g, {
            x: 864, y: 205, w: 340, h: 24,
            text: "真实环境回报 $J(\\pi_k)$（左峰 $1.54$ · 全局峰 $2.25$）",
            fontSize: 13.4, weight: 700, color: P.navy
          });

          const rX = 910, rY = 236, rW = 616, rH = 166;
          const sxK = k => rX + (k / 80) * rW;
          const syR = v => rY + rH - ((clampVal(v, 0.8, 2.45) - 0.8) / 1.65) * rH;

          [1.0, 1.5, 2.0, 2.4].forEach(rv => {
            const yy = syR(rv);
            g.appendChild(S.el("line", { x1: rX, y1: yy, x2: rX + rW, y2: yy, stroke: "#E2E8F0", "stroke-width": 1 }));
            S.mathLabel(g, { x: rX - 8, y: yy, tex: rv.toFixed(1), size: 11.4, color: P.subtle, anchor: "end", w: 40, h: 18 });
          });
          // 全局峰与局部峰参考虚线
          const yGlobRef = syR(2.25);
          const yLocRef = syR(1.54);
          g.appendChild(S.el("line", { x1: rX, y1: yGlobRef, x2: rX + rW, y2: yGlobRef, stroke: P.teal, "stroke-width": 1.3, "stroke-dasharray": "5 4", opacity: 0.7 }));
          g.appendChild(S.el("line", { x1: rX, y1: yLocRef, x2: rX + rW, y2: yLocRef, stroke: P.gold, "stroke-width": 1.3, "stroke-dasharray": "5 4", opacity: 0.7 }));
          S.mathLabel(g, { x: rX + rW - 4, y: yGlobRef - 10, tex: "\\text{全局右峰}\\;2.25", size: 11.0, color: P.teal, anchor: "end", w: 100, h: 18 });
          S.mathLabel(g, { x: rX + rW - 4, y: yLocRef + 11, tex: "\\text{局部左峰}\\;1.54", size: 11.0, color: P.gold, anchor: "end", w: 100, h: 18 });

          g.appendChild(S.el("line", { x1: rX, y1: rY + rH, x2: rX + rW, y2: rY + rH, stroke: P.slate, "stroke-width": 1.4 }));
          g.appendChild(S.el("line", { x1: rX, y1: rY, x2: rX, y2: rY + rH, stroke: P.slate, "stroke-width": 1.4 }));

          const drawRaceSeries = (arr, col, width, syFn, keyFn) => {
            const slice = arr.slice(0, curIter + 1);
            if (slice.length >= 2) {
              const d = slice.map((pt, i) =>
                `${i === 0 ? "M" : "L"} ${sxK(pt.k).toFixed(1)} ${syFn(keyFn(pt)).toFixed(1)}`
              ).join(" ");
              g.appendChild(S.el("path", { d, fill: "none", stroke: col, "stroke-width": width, "stroke-linecap": "round" }));
            }
            const last = slice[slice.length - 1];
            g.appendChild(S.el("circle", { cx: sxK(last.k), cy: syFn(keyFn(last)), r: 4.6, fill: col, stroke: P.white, "stroke-width": 1.5 }));
          };

          drawRaceSeries(race.ddpg, P.red, 2.5, syR, pt => pt.ret);
          drawRaceSeries(race.td3, P.gold, 2.7, syR, pt => pt.ret);
          drawRaceSeries(race.sac, P.teal, 3.2, syR, pt => pt.ret);

          // 顶部横排图例（置于卡片右上角空白处）
          const topLegs = [
            { x: 1214, col: P.red, tex: "\\mathrm{DDPG}" },
            { x: 1326, col: P.gold, tex: "\\mathrm{TD3}" },
            { x: 1430, col: P.teal, tex: "\\mathrm{SAC}" }
          ];
          topLegs.forEach(tl => {
            g.appendChild(S.el("line", { x1: tl.x, y1: 217, x2: tl.x + 22, y2: 217, stroke: tl.col, "stroke-width": 3.2 }));
            S.tex(g, { x: tl.x + 26, y: 206, w: 68, h: 22, tex: tl.tex, fontSize: 12.4, color: tl.col, align: "left" });
          });

          // --- 右中：评论者高估误差曲线 Q_hat - Q* (y: 452 .. 648) ---
          g.appendChild(S.el("rect", {
            x: 846, y: 452, width: 702, height: 196, rx: 12,
            fill: P.white, stroke: clipHot ? P.gold : "#CBD5E1",
            "stroke-width": clipHot ? 1.8 : 1.25
          }));
          S.richText(g, {
            x: 864, y: 461, w: 470, h: 24,
            text: "评论者高估误差 $\\widehat{Q} - Q^\\star$（正值即自举虚高）",
            fontSize: 13.4, weight: 700, color: P.navy
          });

          const bX = 910, bY = 490, bW = 616, bH = 124;
          const syB = v => bY + bH - ((clampVal(v, -0.35, 2.05) + 0.35) / 2.40) * bH;

          [0.0, 0.8, 1.6].forEach(bv => {
            const yy = syB(bv);
            g.appendChild(S.el("line", {
              x1: bX, y1: yy, x2: bX + bW, y2: yy,
              stroke: bv === 0 ? P.slate : "#E2E8F0",
              "stroke-width": bv === 0 ? 1.4 : 1,
              "stroke-dasharray": bv === 0 ? "5 3" : undefined
            }));
            S.mathLabel(g, { x: bX - 8, y: yy, tex: fmtSigned(bv, 1), size: 11.4, color: P.subtle, anchor: "end", w: 42, h: 18 });
          });
          [0, 20, 40, 60, 80].forEach(kv => {
            S.mathLabel(g, { x: sxK(kv), y: bY + bH + 15, tex: String(kv), size: 11.4, color: P.subtle, anchor: "middle", w: 32, h: 18 });
          });
          g.appendChild(S.el("line", { x1: bX, y1: bY, x2: bX, y2: bY + bH, stroke: P.slate, "stroke-width": 1.4 }));
          g.appendChild(S.el("line", { x1: bX, y1: bY + bH, x2: bX + bW, y2: bY + bH, stroke: P.slate, "stroke-width": 1.4 }));

          drawRaceSeries(race.ddpg, P.red, 2.7, syB, pt => pt.bias);
          drawRaceSeries(race.td3, P.gold, 2.6, syB, pt => pt.bias);
          drawRaceSeries(race.sac, P.teal, 2.4, syB, pt => pt.bias);

          // --- 右下：三算法实时遥测对照条 (y: 662 .. 754) ---
          const sacEscaped = curS.a > 0.15;
          const cardsR = [
            {
              x: 846, w: 224, name: "$\\mathrm{DDPG}$", col: P.red, bg: P.redPale,
              line1: `回报 $${curD.ret.toFixed(2)}$ · 偏差 $${fmtSigned(curD.bias, 2)}$`,
              line2: "单 $Q$ 高估累积、困于左峰"
            },
            {
              x: 1085, w: 224, name: "$\\mathrm{TD3}$", col: P.gold, bg: P.goldPale,
              line1: `回报 $${curT.ret.toFixed(2)}$ · 偏差 $${fmtSigned(curT.bias, 2)}$`,
              line2: "双 $Q$+延迟 $d=2$ 稳住估值"
            },
            {
              x: 1324, w: 224, name: "$\\mathrm{SAC}$", col: P.teal, bg: P.tealPale,
              line1: `回报 $${curS.ret.toFixed(2)}$ · 偏差 $${fmtSigned(curS.bias, 2)}$`,
              line2: sacEscaped ? "熵探索跨谷锁定全局右峰" : "$\\alpha$ 偏低：仍滞留左峰盆地"
            }
          ];
          cardsR.forEach(c => {
            g.appendChild(S.el("rect", {
              x: c.x, y: 662, width: c.w, height: 92, rx: 10,
              fill: c.bg, stroke: c.col, "stroke-opacity": 0.45, "stroke-width": 1.3
            }));
            S.richText(g, { x: c.x + 10, y: 670, w: c.w - 20, h: 22, text: c.name, fontSize: 13.6, weight: 800, color: c.col, align: "center" });
            S.richText(g, { x: c.x + 8, y: 696, w: c.w - 16, h: 24, text: c.line1, fontSize: 12.2, weight: 700, color: P.navy, align: "center" });
            S.richText(g, { x: c.x + 8, y: 724, w: c.w - 16, h: 22, text: c.line2, fontSize: 11.4, weight: 600, color: P.slate, align: "center" });
          });

          /* ---------- 底部交互式悬停联动 KaTeX 公式条 (y: 772 .. 832) ---------- */
          S.linkedEq(g, {
            x: 54, y: 772, w: 1494, h: 60, fontSize: 15.2, ctx,
            tokens: [
              { tex: "y^{\\mathrm{TD3}} = r + \\gamma \\min_{i=1,2} Q_{\\phi'_i}(s', \\tilde{a}')", key: "clipq", color: P.teal, bg: P.tealPale, w: 382 },
              { tex: ",", w: 22 },
              { tex: "\\tilde{a}' = \\mu_{\\theta'}(s') + \\mathrm{clip}(\\epsilon,-c,c)", key: "smooth", color: P.purple, bg: P.purplePale, w: 368 },
              { tex: "\\mid", w: 30, color: P.muted },
              { tex: "a = \\tanh(\\mu + \\sigma \\odot \\xi),\\; -\\alpha\\ln\\pi_\\theta(a'\\mid s')", key: "sac", color: P.brand, bg: P.pale, w: 468 }
            ]
          });
        }
      };
  })();

  /* ========================================================================
     注册第 11 章交互动画课 (v2.1)
     ======================================================================== */
  window.RLMorph.register({
    id: "ch11",
    num: 11,
    title: "策略梯度与行动者–评论者",
    subtitle: "以二维得分函数梯度云演示状态基线的零偏降方差几何，剖析 PPO 裁剪悲观下界、策略梯度定理与广义优势估计，并延伸至连续控制中的 TD3 截断双 Q 与 SAC 最大熵双峰逃逸。",
    takeaway: "得分函数零均值性质保证任意状态基线不引入策略梯度偏差并压缩方差；PPO 以悲观下界裁剪截断有利越界梯度并抑制分布漂移；策略梯度定理消去未知环境转移概率，广义优势估计（GAE）连续桥接单步自举与整回合回报；在连续动作空间中，TD3 借截断双 Q 与目标平滑压制高估，SAC 借最大熵项与重参数化跨谷寻优。",
    tags: ["策略梯度", "PPO 裁剪", "GAE", "TD3 截断双 Q", "SAC 最大熵"],
    footer: "第 11 章 · 策略梯度与行动者–评论者（Slides v2.1 Academic Blue 统一记号）",

    beats: [
      /* ====================================================================
         节拍 1（概念）：得分函数梯度与状态基线 b(s) 的零偏降方差几何
         ==================================================================== */
      {
        tag: "概念",
        shortTitle: "得分函数与基线",
        title: "得分函数梯度与状态基线 $b(s)$ 的零偏降方差几何",
        core: "减去仅依赖状态的基线 $b(s)$ 保持梯度期望零偏，同时将随机梯度方差压缩至 $b^\\star$ 谷底",
        caption: "依次观察无基线高方差梯度云、状态基线保持均值恒定的零偏机制、最优基线谷底收缩，最后拖动基线 $b$ 手柄自由验证。",
        steps: [
          {
            short: "无基线 REINFORCE 的高方差梯度云",
            focus: "nobase",
            duration: 7.0,
            caption: "当不设基线（$b = 0$）时，所有样本回报 $G^{(m)} > 0$，各方向采样向量 $G^{(m)}\\mathbf{s}^{(m)}$ 向外大幅发散，形成宽阔的高方差椭圆，单次样本常与金色真实均值 $\\boldsymbol{\\mu}$ 严重偏离甚至反号。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.lastFocus = "nobase";
              sim.dispB = 0.0;
              params.b = 0.0;
              syncDockSlider(0, 0.0, "0.00");
            }
          },
          {
            short: "引入状态基线 $b(s)$ 保持期望零偏",
            focus: "zerobias",
            duration: 7.2,
            caption: "将基线 $b$ 从 $0$ 缓步推至 $3.2$：低于基线的动作转为负权反向拉回，二维散点云迅速内收，而金色均值箭头 $\\boldsymbol{\\mu}$ 纹丝不动——因为 $\\mathbb{E}[b(s)\\nabla_{\\boldsymbol\\theta}\\log\\pi_{\\boldsymbol\\theta}] = b(s)\\nabla_{\\boldsymbol\\theta} 1 = \\mathbf{0}$。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.lastFocus = "zerobias";
              sim.dispB = 0.0;
              params.b = 3.2;
              syncDockSlider(0, 3.2, "3.20");
            }
          },
          {
            short: "最小方差基线 $b^\\star \\approx V_\\pi(s)$",
            focus: "optimal",
            duration: 7.0,
            caption: "滑入方差抛物线谷底 $b^\\star = \\mathbb{E}[G\\|\\mathbf{s}\\|^2]/\\mathbb{E}[\\|\\mathbf{s}\\|^2] \\approx V_\\pi(s)$：梯度云紧束在真实均值 $\\boldsymbol{\\mu}$ 周围，总方差相对 $b=0$ 骤降逾 $90\\%$，且均值依然零偏。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.lastFocus = "optimal";
              sim.dispB = 2.6;
              const optB = Number(B1_BSTAR.toFixed(2));
              params.b = optB;
              syncDockSlider(0, optB, optB.toFixed(2));
            }
          },
          {
            short: "拖动基线 $b$ 验证零偏与方差谷底",
            focus: "free",
            duration: 7.0,
            caption: "自由探索模式：直接拖动左侧基线轨道或右侧抛物线上的金色手柄，也可点击「自动跳至最优基线 $b^\\star$」，亲眼验证任意 $b$ 下期望均值绝对不动而方差沿二次曲线变化。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.lastFocus = "free";
              sim.dispB = params.b;
            }
          }
        ],
        controls: [
          {
            id: "b",
            type: "slider",
            label: "状态基线 $b(s)$",
            min: -2.0, max: 11.0, step: 0.1, default: 0.0,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "zeroB",
            type: "button",
            label: "归零对比 ($b = 0$)",
            onClick: (p, sim, h) => {
              p.b = 0.0;
              if (sim) { sim.dispB = 0.0; sim.userOverride = true; }
              syncDockSlider(0, 0.0, "0.00");
              h.rerender();
            }
          },
          {
            id: "optB",
            type: "button",
            label: "自动跳至最优基线 $b^\\star$",
            tone: "teal",
            onClick: (p, sim, h) => {
              const v = Number(B1_BSTAR.toFixed(2));
              p.b = v;
              if (sim) { sim.dispB = v; sim.userOverride = true; }
              syncDockSlider(0, v, v.toFixed(2));
              h.rerender();
            }
          },
          {
            id: "vpiB",
            type: "button",
            label: "设为状态价值 $V_\\pi(s)$",
            tone: "gold",
            onClick: (p, sim, h) => {
              const v = Number(B1_VPI.toFixed(2));
              p.b = v;
              if (sim) { sim.dispB = v; sim.userOverride = true; }
              syncDockSlider(0, v, v.toFixed(2));
              h.rerender();
            }
          }
        ],
        sim: {
          init(params) {
            return {
              dispB: params.b,
              stepClock: 0,
              lastFocus: "nobase",
              userOverride: false
            };
          },
          step(sim, dt, params, stepInfo) {
            if (!sim) return;
            const safeDt = Math.min(0.06, Math.max(0.001, dt));
            const focus = (stepInfo && stepInfo.stepFocus) || sim.lastFocus || "free";
            sim.stepClock += safeDt;

            if (!sim.userOverride) {
              if (focus === "nobase") {
                sim.dispB = 0.0;
              } else if (focus === "zerobias") {
                const u = clampVal((sim.stepClock - 0.5) / 4.2, 0, 1);
                const ease = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
                const tgt = 3.2 * ease;
                sim.dispB = tgt;
                const sn = Math.round(tgt * 10) / 10;
                if (Math.abs(params.b - sn) >= 0.1) {
                  params.b = sn;
                  syncDockSlider(0, sn, sn.toFixed(2));
                }
              } else if (focus === "optimal") {
                const u = clampVal((sim.stepClock - 0.3) / 3.4, 0, 1);
                const ease = 1 - Math.pow(1 - u, 3);
                const tgt = 2.6 + (B1_BSTAR - 2.6) * ease;
                sim.dispB = tgt;
                const sn = Math.round(tgt * 10) / 10;
                if (Math.abs(params.b - sn) >= 0.1) {
                  params.b = sn;
                  syncDockSlider(0, sn, sn.toFixed(2));
                }
              } else {
                sim.dispB += (params.b - sim.dispB) * Math.min(1, safeDt * 7.0);
              }
            } else {
              sim.dispB += (params.b - sim.dispB) * Math.min(1, safeDt * 9.0);
            }
          },
          onParamChange(sim, key, params) {
            if (!sim) return;
            if (key === "b") {
              sim.userOverride = true;
              sim.dispB = params.b;
            }
          }
        },
        render(g, progress, params, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const isThumb = !!ctx.isThumbnail;
          const sim = ctx.sim || { dispB: params.b, stepClock: 4, userOverride: true };
          const stepFocus = isThumb ? "free" : (ctx.stepFocus || "free");
          const hKey = ctx.hoverKey || null;

          const b = isThumb ? B1_BSTAR : clampVal(sim.dispB, -2.0, 11.0);
          const st = computeBeat1Stats(b);
          const dropPct = (1 - st.totalVar / B1_ZERO.totalVar) * 100;
          const nearOpt = Math.abs(b - B1_BSTAR) <= 0.55;

          const isNoBase = stepFocus === "nobase";
          const isZeroBias = stepFocus === "zerobias";
          const isOptimal = stepFocus === "optimal";
          const isFree = stepFocus === "free";

          const leftOp = 1.0;
          const rightOp = isNoBase ? 0.58 : 1.0;

          /* ---------- 左侧开放舞台：二维得分函数梯度云 + 基线直接拖动手柄 ---------- */
          const lg = S.el("g", { opacity: leftOp });
          g.appendChild(lg);

          S.richText(lg, {
            x: 56, y: 156, w: 460, h: 34,
            text: "二维得分函数梯度云 $(G^{(m)} - b)\\,\\nabla_{\\boldsymbol\\theta}\\log\\pi_{\\boldsymbol\\theta}$",
            fontSize: 18, weight: 800, color: P.navy
          });

          // 可点击阶段内胶囊：自动跳至最优基线 b*
          const jumpPill = mathPill(lg, S, {
            x: 790, y: 173, w: 224, h: 28, anchor: "end",
            text: "自动跳至最优基线 $b^\\star$",
            color: P.teal, bg: P.tealPale, fontSize: 12.6
          });
          S.clickable(jumpPill, () => {
            const v = Number(B1_BSTAR.toFixed(2));
            params.b = v;
            sim.dispB = v;
            sim.userOverride = true;
            syncDockSlider(0, v, v.toFixed(2));
            if (ctx.rerender) ctx.rerender();
          });

          // 2D 梯度散点与向量云画布 (x: 56..790, y: 200..616)
          const vx = 56, vy = 200, vw = 734, vh = 416;
          const xMin = -10.8, xMax = 12.8, yMin = -8.4, yMax = 8.8;
          const sx = v => vx + ((v - xMin) / (xMax - xMin)) * vw;
          const sy = v => vy + vh - ((v - yMin) / (yMax - yMin)) * vh;
          const ox = sx(0), oy = sy(0);
          const scaleX = vw / (xMax - xMin);
          const scaleY = vh / (yMax - yMin);

          const cloudHot = hKey === "score" || hKey === "base" || isNoBase || isZeroBias;
          lg.appendChild(S.el("rect", {
            x: vx, y: vy, width: vw, height: vh, rx: 12,
            fill: P.white, stroke: cloudHot ? P.brand : "#CBD5E1",
            "stroke-opacity": cloudHot ? 0.65 : 0.9, "stroke-width": cloudHot ? 1.6 : 1.25
          }));

          // 为二维云创建安全裁切区（保证极端 b=-2 或 b=11 下向量与椭圆不越框）
          const clipId = "ch11-b1-cloud-clip";
          const cp = S.el("clipPath", { id: clipId });
          cp.appendChild(S.el("rect", { x: vx + 2, y: vy + 2, width: vw - 4, height: vh - 4, rx: 10 }));
          lg.appendChild(cp);

          const cloudG = S.el("g", { "clip-path": `url(#${clipId})` });
          lg.appendChild(cloudG);

          // 柔和坐标网格
          [-8, -4, 0, 4, 8, 12].forEach(gx => {
            const xx = sx(gx);
            cloudG.appendChild(S.el("line", {
              x1: xx, y1: vy, x2: xx, y2: vy + vh,
              stroke: gx === 0 ? "#94A3B8" : "#F1F5F9",
              "stroke-width": gx === 0 ? 1.5 : 1,
              "stroke-dasharray": gx === 0 ? "5 4" : undefined
            }));
          });
          [-6, -3, 0, 3, 6].forEach(gy => {
            const yy = sy(gy);
            cloudG.appendChild(S.el("line", {
              x1: vx, y1: yy, x2: vx + vw, y2: yy,
              stroke: gy === 0 ? "#94A3B8" : "#F1F5F9",
              "stroke-width": gy === 0 ? 1.5 : 1,
              "stroke-dasharray": gy === 0 ? "5 4" : undefined
            }));
          });

          // 1.35σ 二维方差椭圆（中心锁定于真实均值 μ，随 b -> b* 剧烈收缩）
          const muPx = sx(st.mx);
          const muPy = sy(st.my);
          const ellColor = nearOpt ? P.teal : (st.totalVar > 22 ? P.red : P.brand);
          const ellFill = nearOpt ? P.tealLight : (st.totalVar > 22 ? P.redLight : P.brandLight);
          const ellRx = Math.max(8, st.rx1 * 1.45 * scaleX);
          const ellRy = Math.max(8, st.rx2 * 1.45 * scaleY);
          const ellHot = hKey === "var" || isOptimal || isNoBase;
          cloudG.appendChild(S.el("ellipse", {
            cx: muPx, cy: muPy, rx: ellRx, ry: ellRy,
            transform: `rotate(${(-st.angleDeg).toFixed(2)} ${muPx.toFixed(1)} ${muPy.toFixed(1)})`,
            fill: ellFill, "fill-opacity": ellHot ? 0.16 : 0.10,
            stroke: ellColor, "stroke-opacity": ellHot ? 0.85 : 0.55,
            "stroke-width": ellHot ? 2.4 : 1.7, "stroke-dasharray": "7 5"
          }));

          // 24 个采样梯度箭头（从原点辐射至 (gx, gy)）+ 端点散点
          const scoreDim = hKey === "mean" ? 0.28 : 1.0;
          st.vecs.forEach(v => {
            const tx = sx(v.gx);
            const ty = sy(v.gy);
            const isPosAdv = v.adv >= 0;
            const col = isPosAdv ? P.brandLight : P.teal;
            cloudG.appendChild(S.el("line", {
              x1: ox, y1: oy, x2: tx, y2: ty,
              stroke: col, "stroke-width": 1.7, opacity: (0.48 * scoreDim).toFixed(2),
              "stroke-linecap": "round"
            }));
            cloudG.appendChild(S.el("circle", {
              cx: tx, cy: ty, r: 4.3,
              fill: col, stroke: P.white, "stroke-width": 1.1,
              opacity: (0.90 * scoreDim).toFixed(2)
            }));
          });

          // 原点标记
          cloudG.appendChild(S.el("circle", {
            cx: ox, cy: oy, r: 4.5, fill: P.slate, stroke: P.white, "stroke-width": 1.5
          }));

          // 严格零偏不变的金色经验均值向量 μ = (1/M) ∑ g^(m)(b)
          const meanHot = hKey === "mean" || isZeroBias || isOptimal;
          cloudG.appendChild(S.el("line", {
            x1: ox, y1: oy, x2: muPx, y2: muPy,
            stroke: P.gold, "stroke-width": meanHot ? 5.2 : 4.2,
            "stroke-linecap": "round", "marker-end": "url(#arr-gold)"
          }));
          cloudG.appendChild(S.el("circle", {
            cx: muPx, cy: muPy, r: meanHot ? 8.5 : 7,
            fill: P.gold, stroke: P.white, "stroke-width": 2.4
          }));

          // 均值固定十字准星（突出“完全纹丝不动”的视觉锚点）
          cloudG.appendChild(S.el("circle", {
            cx: muPx, cy: muPy, r: 16, fill: "none",
            stroke: P.gold, "stroke-opacity": 0.45, "stroke-width": 1.4, "stroke-dasharray": "4 3"
          }));

          // 坐标轴与均值 KaTeX 标注（放在画布内安全位置）
          S.mathLabel(lg, {
            x: vx + vw - 12, y: oy - 16, tex: "\\partial_{\\theta_1} J",
            size: 13.5, color: P.slate, anchor: "end", w: 68, h: 24
          });
          S.mathLabel(lg, {
            x: ox + 10, y: vy + 20, tex: "\\partial_{\\theta_2} J",
            size: 13.5, color: P.slate, anchor: "start", w: 68, h: 24
          });

          // 均值固定读数徽章（位于右上安全区，绝不与原点或坐标轴冲突）
          lg.appendChild(S.el("rect", {
            x: vx + vw - 266, y: vy + 12, width: 254, height: 50, rx: 9,
            fill: P.goldPale, stroke: P.gold, "stroke-opacity": 0.72, "stroke-width": 1.5
          }));
          S.richText(lg, {
            x: vx + vw - 258, y: vy + 16, w: 238, h: 20,
            text: "金色均值向量（对任意 $b$ 恒定）",
            fontSize: 12.2, weight: 800, color: P.gold, align: "center"
          });
          S.tex(lg, {
            x: vx + vw - 258, y: vy + 36, w: 238, h: 22,
            tex: `\\bar{\\mathbf{g}}(b) \\equiv (${st.mx.toFixed(2)},\\;${st.my.toFixed(2)})`,
            fontSize: 13.4, color: P.navy, align: "center"
          });

          // 左上角简洁图例（两色点 + 椭圆）
          lg.appendChild(S.el("rect", {
            x: vx + 12, y: vy + 12, width: 222, height: 54, rx: 8,
            fill: "rgba(255,255,255,0.92)", stroke: "#E2E8F0", "stroke-width": 1.1
          }));
          lg.appendChild(S.el("circle", { cx: vx + 26, cy: vy + 28, r: 4.5, fill: P.brandLight }));
          S.richText(lg, {
            x: vx + 38, y: vy + 18, w: 190, h: 20,
            text: "正优势样本 $G^{(m)} \\ge b$", fontSize: 12.2, weight: 600, color: P.ink
          });
          lg.appendChild(S.el("circle", { cx: vx + 26, cy: vy + 50, r: 4.5, fill: P.teal }));
          S.richText(lg, {
            x: vx + 38, y: vy + 40, w: 190, h: 20,
            text: "负优势样本 $G^{(m)} < b$", fontSize: 12.2, weight: 600, color: P.ink
          });

          // 左侧下方：直接可拖动基线轨道卡片 (x: 56..790, y: 632..750)
          const trCardY = 632, trCardH = 118;
          const trX = 110, trW = 626, trY = 696;
          const bMin = -2.0, bMax = 11.0;
          const sb = v => trX + ((clampVal(v, bMin, bMax) - bMin) / (bMax - bMin)) * trW;

          lg.appendChild(S.el("rect", {
            x: vx, y: trCardY, width: vw, height: trCardH, rx: 12,
            fill: "#F8FAFC", stroke: isFree ? P.brand : "#CBD5E1",
            "stroke-width": isFree ? 1.6 : 1.25
          }));
          S.richText(lg, {
            x: vx + 18, y: trCardY + 12, w: 460, h: 24,
            text: "直接拖动状态基线 $b(s)$ 观察梯度云收缩与均值锁死",
            fontSize: 14, weight: 700, color: P.navy
          });
          mathPill(lg, S, {
            x: vx + vw - 16, y: trCardY + 24, w: 158, h: 24, anchor: "end",
            tex: `b = ${b.toFixed(2)}`, color: P.brand, bg: P.pale, fontSize: 13
          });

          // 轨道底条
          lg.appendChild(S.el("line", {
            x1: trX, y1: trY, x2: trX + trW, y2: trY,
            stroke: "#CBD5E1", "stroke-width": 7, "stroke-linecap": "round"
          }));
          // 当前 b 位置激活条（从 0 到 b）
          lg.appendChild(S.el("line", {
            x1: sb(0), y1: trY, x2: sb(b), y2: trY,
            stroke: nearOpt ? P.teal : P.brand, "stroke-width": 7, "stroke-linecap": "round"
          }));

          // 关键刻度锚点：b=0, V_π(s), b*
          [
            { v: 0, tex: "0", col: P.muted, dy: 24 },
            { v: B1_VPI, tex: "V_\\pi", col: P.gold, dy: -22 },
            { v: B1_BSTAR, tex: "b^\\star", col: P.teal, dy: 24 },
            { v: 10, tex: "10", col: P.subtle, dy: 24 }
          ].forEach(tk => {
            const tx = sb(tk.v);
            lg.appendChild(S.el("line", {
              x1: tx, y1: trY - 8, x2: tx, y2: trY + 8,
              stroke: tk.col, "stroke-width": 2
            }));
            S.mathLabel(lg, {
              x: tx, y: trY + tk.dy, tex: tk.tex,
              size: 12.2, color: tk.col, anchor: "middle", w: 54, h: 20
            });
          });

          // 左侧轨道可拖动手柄
          S.draggable(lg, {
            id: "ch11-b1-track",
            x: sb(b), y: trY, r: 12,
            color: nearOpt ? P.teal : P.brand,
            pulse: !isThumb && (isFree || isZeroBias),
            ctx,
            onDrag(svgX) {
              const raw = bMin + clampVal((svgX - trX) / trW, 0, 1) * (bMax - bMin);
              const sn = Math.round(raw * 10) / 10;
              params.b = sn;
              sim.dispB = sn;
              sim.userOverride = true;
              syncDockSlider(0, sn, sn.toFixed(2));
            }
          });

          /* ---------- 中间轻量分隔线 ---------- */
          g.appendChild(S.el("line", {
            x1: 808, y1: 160, x2: 808, y2: 750, stroke: "#E2E8F0", "stroke-width": 1.2
          }));

          /* ---------- 右侧开放舞台：精确方差抛物线 + 零偏证明与实时指标 ---------- */
          const rg = S.el("g", { opacity: rightOp });
          g.appendChild(rg);

          const rx = 828, rw = 720;
          S.richText(rg, {
            x: rx, y: 156, w: 460, h: 34,
            text: "总方差抛物线 $\\mathrm{Var}\\big[(G - b)\\nabla_{\\boldsymbol\\theta}\\log\\pi_{\\boldsymbol\\theta}\\big]$",
            fontSize: 18, weight: 800, color: P.navy
          });
          mathPill(rg, S, {
            x: rx + rw, y: 173, w: 230, h: 28, anchor: "end",
            text: isFree ? "沿抛物线拖动金色手柄调 $b$" : "二次函数在 $b^\\star$ 处达唯一谷底",
            color: P.gold, bg: P.goldPale, fontSize: 12.4
          });

          // 抛物线画布 (x: 828..1548, y: 200..526)
          const pHot = hKey === "var" || isOptimal;
          rg.appendChild(S.el("rect", {
            x: rx, y: 200, width: rw, height: 326, rx: 12,
            fill: P.white, stroke: pHot ? P.teal : "#CBD5E1",
            "stroke-width": pHot ? 1.7 : 1.25
          }));

          const px = 898, py = 236, pw = 610, ph = 234;
          const vMaxY = 92;
          const psx = v => px + ((clampVal(v, bMin, bMax) - bMin) / (bMax - bMin)) * pw;
          const psy = v => py + ph - (clampVal(v, 0, vMaxY) / vMaxY) * ph;

          S.richText(rg, {
            x: rx + 12, y: 208, w: 160, h: 22,
            text: "梯度方差 $\\mathrm{Var}(b)$", fontSize: 12.8, weight: 700, color: P.slate
          });
          S.richText(rg, {
            x: px + pw / 2 - 110, y: 496, w: 220, h: 22,
            text: "状态基线值 $b(s)$", fontSize: 13, weight: 700, color: P.slate, align: "center"
          });

          // 纵横网格与刻度
          [0, 20, 40, 60, 80].forEach(yv => {
            const yy = psy(yv);
            rg.appendChild(S.el("line", {
              x1: px, y1: yy, x2: px + pw, y2: yy,
              stroke: yv === 0 ? P.slate : "#E2E8F0", "stroke-width": yv === 0 ? 1.5 : 1
            }));
            S.mathLabel(rg, {
              x: px - 8, y: yy, tex: String(yv),
              size: 12, color: P.subtle, anchor: "end", w: 42, h: 20
            });
          });
          [-2, 0, 2, 4, 6, 8, 10].forEach(xv => {
            const xx = psx(xv);
            rg.appendChild(S.el("line", {
              x1: xx, y1: py, x2: xx, y2: py + ph,
              stroke: xv === 0 ? "#CBD5E1" : "#F1F5F9", "stroke-width": 1
            }));
            S.mathLabel(rg, {
              x: xx, y: py + ph + 16, tex: String(xv),
              size: 12, color: P.subtle, anchor: "middle", w: 34, h: 20
            });
          });
          rg.appendChild(S.el("line", {
            x1: px, y1: py, x2: px, y2: py + ph, stroke: P.slate, "stroke-width": 1.5
          }));

          // b = 0 与 b = b* 参考虚线
          const xZero = psx(0);
          const xStar = psx(B1_BSTAR);
          const yZero = psy(B1_ZERO.totalVar);
          const yStar = psy(B1_STAR.totalVar);

          rg.appendChild(S.el("line", {
            x1: xZero, y1: py, x2: xZero, y2: py + ph,
            stroke: P.muted, "stroke-width": 1.4, "stroke-dasharray": "5 4"
          }));
          S.mathLabel(rg, {
            x: xZero + 6, y: py + 12, tex: "b=0",
            size: 12, color: P.muted, anchor: "start", w: 48, h: 20
          });

          rg.appendChild(S.el("line", {
            x1: xStar, y1: py, x2: xStar, y2: py + ph,
            stroke: P.teal, "stroke-width": 1.7, "stroke-dasharray": "6 4"
          }));
          S.mathLabel(rg, {
            x: xStar + 6, y: py + 12, tex: `b^\\star=${B1_BSTAR.toFixed(2)}`,
            size: 12.2, color: P.teal, anchor: "start", w: 96, h: 20
          });

          // 抛物线路径
          const pPts = [];
          const N_P = 80;
          for (let i = 0; i <= N_P; i++) {
            const bv = bMin + (bMax - bMin) * (i / N_P);
            const vv = B1_STAR.totalVar + B1_ZERO.meanS2 * (bv - B1_BSTAR) * (bv - B1_BSTAR);
            pPts.push([psx(bv), psy(vv)]);
          }
          const pD = pPts.map((pt, i) => `${i === 0 ? "M" : "L"} ${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`).join(" ");
          rg.appendChild(S.el("path", {
            d: pD, fill: "none", stroke: P.brand, "stroke-width": 3.4, "stroke-linecap": "round"
          }));

          // 最低点与无基线点锚标
          rg.appendChild(S.el("circle", { cx: xZero, cy: yZero, r: 5, fill: P.red, stroke: P.white, "stroke-width": 1.5 }));
          rg.appendChild(S.el("circle", { cx: xStar, cy: yStar, r: 5.5, fill: P.teal, stroke: P.white, "stroke-width": 1.6 }));

          // 当前点竖线与可拖动手柄
          const curPx = psx(b);
          const curPy = psy(st.totalVar);
          rg.appendChild(S.el("line", {
            x1: curPx, y1: curPy, x2: curPx, y2: py + ph,
            stroke: P.gold, "stroke-width": 1.6, "stroke-dasharray": "5 4"
          }));

          // 智能防裁切浮动读数盒
          const fW = 196, fH = 50;
          let fx = b < 5.0 ? curPx + 18 : curPx - fW - 18;
          let fy = curPy - fH - 14;
          if (fy < py + 24) fy = curPy + 18;
          fx = clampVal(fx, px + 8, px + pw - fW - 8);
          fy = clampVal(fy, py + 26, py + ph - fH - 8);

          rg.appendChild(S.el("rect", {
            x: fx, y: fy, width: fW, height: fH, rx: 9,
            fill: "rgba(255,255,255,0.96)", stroke: P.gold, "stroke-width": 1.4,
            filter: "url(#rlm-shadow)"
          }));
          S.tex(rg, {
            x: fx + 6, y: fy + 3, w: fW - 12, h: 22,
            tex: `b = ${b.toFixed(2)},\\;\\mathrm{Var} = ${st.totalVar.toFixed(2)}`,
            fontSize: 12.8, color: P.navy, align: "center"
          });
          S.richText(rg, {
            x: fx + 6, y: fy + 25, w: fW - 12, h: 20,
            text: dropPct >= 0 ? `较无基线降幅 $${dropPct.toFixed(1)}\\%$` : `较无基线升高 $${Math.abs(dropPct).toFixed(1)}\\%$`,
            fontSize: 12, weight: 700, color: dropPct >= 0 ? P.teal : P.red, align: "center"
          });

          S.draggable(rg, {
            id: "ch11-b1-parabola",
            x: curPx, y: curPy, r: 11.5,
            color: P.gold,
            pulse: !isThumb && (isFree || isOptimal),
            ctx,
            onDrag(svgX) {
              const raw = bMin + clampVal((svgX - px) / pw, 0, 1) * (bMax - bMin);
              const sn = Math.round(raw * 10) / 10;
              params.b = sn;
              sim.dispB = sn;
              sim.userOverride = true;
              syncDockSlider(0, sn, sn.toFixed(2));
            }
          });

          // 右侧中下：三栏实时指标卡 (y: 540..626)
          const metrics = [
            {
              x: rx, w: 230, title: "期望偏差（恒为零）",
              tex: "\\|\\mathbb{E}[\\hat{\\mathbf{g}}] - \\boldsymbol{\\mu}\\| = 0.000",
              col: P.green, bg: P.greenPale
            },
            {
              x: rx + 245, w: 230, title: "当前梯度总方差",
              tex: `\\mathrm{Var}(b) = ${st.totalVar.toFixed(2)}`,
              col: nearOpt ? P.teal : (st.totalVar > 22 ? P.red : P.brand),
              bg: nearOpt ? P.tealPale : (st.totalVar > 22 ? P.redPale : P.pale)
            },
            {
              x: rx + 490, w: 230, title: "相对 $b=0$ 方差降幅",
              tex: `${dropPct >= 0 ? "-" : "+"}${Math.abs(dropPct).toFixed(1)}\\%`,
              col: dropPct >= 0 ? P.teal : P.red,
              bg: dropPct >= 0 ? P.tealPale : P.redPale
            }
          ];
          metrics.forEach(mc => {
            rg.appendChild(S.el("rect", {
              x: mc.x, y: 540, width: mc.w, height: 84, rx: 10,
              fill: mc.bg, stroke: mc.col, "stroke-opacity": 0.42, "stroke-width": 1.3
            }));
            S.richText(rg, {
              x: mc.x + 8, y: 548, w: mc.w - 16, h: 22,
              text: mc.title, fontSize: 12.6, weight: 700, color: P.slate, align: "center"
            });
            S.tex(rg, {
              x: mc.x + 6, y: 574, w: mc.w - 12, h: 40,
              tex: mc.tex, fontSize: 15.2, color: mc.col, align: "center"
            });
          });

          // 右下角：零偏证明与最优基线闭式解卡 (y: 638..750)
          const zbHot = isZeroBias || hKey === "base";
          rg.appendChild(S.el("rect", {
            x: rx, y: 638, width: rw, height: 112, rx: 12,
            fill: P.mathWhisper, stroke: zbHot ? P.brand : "#CBD5E1",
            "stroke-width": zbHot ? 1.8 : 1.25
          }));
          S.tex(rg, {
            x: rx + 12, y: 646, w: rw - 24, h: 36,
            tex: "\\mathbb{E}_{a\\sim\\pi_{\\boldsymbol\\theta}}\\big[b(s)\\,\\nabla_{\\boldsymbol\\theta}\\log\\pi_{\\boldsymbol\\theta}(a\\mid s)\\big] = b(s)\\,\\nabla_{\\boldsymbol\\theta}\\sum_a \\pi_{\\boldsymbol\\theta}(a\\mid s) = \\mathbf{0}",
            fontSize: 15.2, color: P.navy, align: "center"
          });
          S.richText(rg, {
            x: rx + 18, y: 686, w: rw - 36, h: 56,
            text: `最小方差闭式解 $b^\\star(s) = \\frac{\\mathbb{E}[G\\|\\mathbf{s}\\|^2]}{\\mathbb{E}[\\|\\mathbf{s}\\|^2]} = ${B1_BSTAR.toFixed(2)}$（实务以状态价值 $V_\\pi(s) = ${B1_VPI.toFixed(2)}$ 近似）；红线约束：$b$ 不可依赖当前动作 $a$，否则破坏无偏性。`,
            fontSize: 13.2, weight: 600, color: P.slate, lineHeight: 1.45
          });

          /* ---------- 底部联动 KaTeX 公式条 (y: 770..830) ---------- */
          S.linkedEq(g, {
            x: 56, y: 770, w: 1492, h: 60, fontSize: 16.5, ctx,
            tokens: [
              { tex: "\\nabla_{\\boldsymbol\\theta} J(\\boldsymbol\\theta)", key: "mean", color: P.gold, bg: P.goldPale, w: 146 },
              { tex: "=", w: 30 },
              { tex: "\\mathbb{E}\\Big[", w: 54 },
              { tex: "\\big(G_t - b(s)\\big)", key: "base", color: P.teal, bg: P.tealPale, w: 144 },
              { tex: "\\nabla_{\\boldsymbol\\theta}\\log\\pi_{\\boldsymbol\\theta}(a\\mid s)", key: "score", color: P.brand, bg: P.pale, w: 204 },
              { tex: "\\Big],\\quad", w: 56 },
              { tex: "\\mathrm{Var}(b) = \\mathrm{Var}(b^\\star) + \\mathbb{E}[\\|\\mathbf{s}\\|^2](b - b^\\star)^2", key: "var", color: P.red, bg: P.redPale, w: 396 }
            ]
          });
        }
      },

      /* ====================================================================
         节拍 2（算法）：PPO 裁剪替代目标 L^CLIP(θ) 的实时几何与悲观下界
         ==================================================================== */
      {
        tag: "算法",
        shortTitle: "PPO 裁剪下界",
        title: "PPO 裁剪替代目标 $L^{\\mathrm{CLIP}}(\\theta)$ 的实时几何与悲观下界",
        core: "以 $\\min$ 对概率比 $r_t(\\theta)$ 构造悲观下界，在有利越界区截断梯度并抑制 $D_{\\mathrm{KL}}$ 漂移",
        caption: "依次观察正优势上界截断、负优势下界防塌缩、不利偏离侧保留纠偏斜率，最后直接拖动概率比 $r_t(\\theta)$ 并切换优势符号。",
        steps: [
          {
            short: "正优势 $\\hat{A} > 0$：越过 $1+\\varepsilon$ 切断梯度",
            focus: "pos_clip",
            duration: 7.0,
            caption: "当 $\\hat{A}_t > 0$ 时，策略应提高动作概率使 $r_t(\\theta)$ 增大。一旦越过上界 $1+\\varepsilon$，裁剪分支封顶进入红色平坦区，梯度 $\\partial L^{\\mathrm{CLIP}}/\\partial r_t$ 骤降为 $0$，防止右侧分布 $D_{\\mathrm{KL}}$ 失控。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.lastFocus = "pos_clip";
              params.advSign = "pos";
              params.rCur = 1.00;
              sim.dispR = 1.00;
              syncDockToggle(0, 0);
              syncDockSlider(0, 1.00, "1.00");
            }
          },
          {
            short: "负优势 $\\hat{A} < 0$：低于 $1-\\varepsilon$ 防止塌缩",
            focus: "neg_clip",
            duration: 7.0,
            caption: "切换至负优势 $\\hat{A}_t < 0$：更新推动 $r_t(\\theta)$ 减小以抑制劣动作。当 $r_t < 1-\\varepsilon$ 时，$\\min$ 自动选中常数 $(1-\\varepsilon)\\hat{A}_t$，切断梯度阻止动作概率被单步压至接近零。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.lastFocus = "neg_clip";
              params.advSign = "neg";
              params.rCur = 1.00;
              sim.dispR = 1.00;
              syncDockToggle(0, 1);
              syncDockSlider(0, 1.00, "1.00");
            }
          },
          {
            short: "悲观下界 $\\min$：不利偏离保留纠偏斜率",
            focus: "pessimistic",
            duration: 7.0,
            caption: "为何必须取 $\\min$？当 $\\hat{A}_t < 0$ 却发生不利漂移 $r_t > 1+\\varepsilon$ 时，$\\min$ 刻意保留未裁剪负斜率 $\\hat{A}_t$ 而非削平，持续把错误增大的坏动作概率强力拉回 $r_t = 1$。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.lastFocus = "pessimistic";
              params.advSign = "neg";
              params.rCur = 1.02;
              sim.dispR = 1.02;
              syncDockToggle(0, 1);
              syncDockSlider(0, 1.02, "1.02");
            }
          },
          {
            short: "拖动 $r_t(\\theta)$ 与切换优势符号探索",
            focus: "free",
            duration: 7.0,
            caption: "自由探索模式：沿左侧蓝红曲线拖动 $r_t(\\theta)$ 手柄，点击上方胶囊切换正/负优势或调节裁剪半径 $\\varepsilon$，同步观察右侧策略分布移动与前向 $D_{\\mathrm{KL}}$ 曲线。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.lastFocus = "free";
              sim.dispR = params.rCur;
            }
          }
        ],
        controls: [
          {
            id: "advSign",
            type: "toggle",
            label: "优势符号",
            default: "pos",
            options: [
              { value: "pos", label: "正优势 $\\hat{A} > 0$" },
              { value: "neg", label: "负优势 $\\hat{A} < 0$" }
            ]
          },
          {
            id: "rCur",
            type: "slider",
            label: "概率比 $r_t(\\theta)$",
            min: 0.30, max: 1.85, step: 0.01, default: 1.35,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "eps",
            type: "slider",
            label: "裁剪半径 $\\varepsilon$",
            min: 0.05, max: 0.40, step: 0.01, default: 0.20,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "resetR",
            type: "button",
            label: "复位 $r_t = 1.00$",
            onClick: (p, sim, h) => {
              p.rCur = 1.00;
              if (sim) { sim.dispR = 1.00; sim.userOverride = true; }
              syncDockSlider(0, 1.00, "1.00");
              h.rerender();
            }
          }
        ],
        sim: {
          init(params) {
            return {
              dispR: params.rCur,
              stepClock: 0,
              lastFocus: "pos_clip",
              userOverride: false
            };
          },
          step(sim, dt, params, stepInfo) {
            if (!sim) return;
            const safeDt = Math.min(0.06, Math.max(0.001, dt));
            const focus = (stepInfo && stepInfo.stepFocus) || sim.lastFocus || "free";
            sim.stepClock += safeDt;

            if (!sim.userOverride) {
              if (focus === "pos_clip") {
                const u = clampVal((sim.stepClock - 0.5) / 4.0, 0, 1);
                const ease = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
                const tgt = 1.00 + 0.56 * ease;
                sim.dispR = tgt;
                const sn = Math.round(tgt * 100) / 100;
                if (Math.abs(params.rCur - sn) >= 0.01) {
                  params.rCur = sn;
                  syncDockSlider(0, sn, sn.toFixed(2));
                }
              } else if (focus === "neg_clip") {
                const u = clampVal((sim.stepClock - 0.5) / 4.0, 0, 1);
                const ease = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
                const tgt = 1.00 - 0.48 * ease;
                sim.dispR = tgt;
                const sn = Math.round(tgt * 100) / 100;
                if (Math.abs(params.rCur - sn) >= 0.01) {
                  params.rCur = sn;
                  syncDockSlider(0, sn, sn.toFixed(2));
                }
              } else if (focus === "pessimistic") {
                const u = clampVal((sim.stepClock - 0.4) / 3.8, 0, 1);
                const ease = 1 - Math.pow(1 - u, 3);
                const tgt = 1.02 + 0.52 * ease;
                sim.dispR = tgt;
                const sn = Math.round(tgt * 100) / 100;
                if (Math.abs(params.rCur - sn) >= 0.01) {
                  params.rCur = sn;
                  syncDockSlider(0, sn, sn.toFixed(2));
                }
              } else {
                sim.dispR += (params.rCur - sim.dispR) * Math.min(1, safeDt * 8.0);
              }
            } else {
              sim.dispR += (params.rCur - sim.dispR) * Math.min(1, safeDt * 10.0);
            }
          },
          onParamChange(sim, key, params) {
            if (!sim) return;
            if (key === "rCur" || key === "advSign") {
              sim.userOverride = true;
              if (key === "rCur") sim.dispR = params.rCur;
            }
          }
        },
        render(g, progress, params, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const isThumb = !!ctx.isThumbnail;
          const sim = ctx.sim || { dispR: params.rCur, stepClock: 4, userOverride: true };
          const stepFocus = isThumb ? "free" : (ctx.stepFocus || "free");
          const hKey = ctx.hoverKey || null;

          const advSign = params.advSign === "neg" ? "neg" : "pos";
          const eps = clampVal(params.eps, 0.05, 0.40);
          const rCur = isThumb ? 1.42 : clampVal(sim.dispR, 0.30, 1.85);
          const st = computeBeat2State(rCur, eps, advSign);

          const isPosStep = stepFocus === "pos_clip";
          const isNegStep = stepFocus === "neg_clip";
          const isPessStep = stepFocus === "pessimistic";
          const isFree = stepFocus === "free";

          /* ---------- 左侧开放舞台：PPO L^CLIP(r) 交互曲线 + 悲观下界三区诊断 ---------- */
          S.richText(g, {
            x: 56, y: 156, w: 468, h: 34,
            text: "PPO 裁剪目标 $L^{\\mathrm{CLIP}}(r)$ 与悲观包络",
            fontSize: 18.2, weight: 800, color: P.navy
          });

          // 舞台内可点击切换胶囊：正优势 vs 负优势
          const posPill = mathPill(g, S, {
            x: 570, y: 173, w: 136, h: 28, anchor: "start",
            text: "正优势 $\\hat{A} > 0$",
            color: advSign === "pos" ? P.white : P.brand,
            bg: advSign === "pos" ? P.brand : P.pale,
            border: P.brand, fontSize: 12.6
          });
          S.clickable(posPill, () => {
            params.advSign = "pos";
            sim.userOverride = true;
            syncDockToggle(0, 0);
            if (ctx.rerender) ctx.rerender();
          });

          const negPill = mathPill(g, S, {
            x: 716, y: 173, w: 136, h: 28, anchor: "start",
            text: "负优势 $\\hat{A} < 0$",
            color: advSign === "neg" ? P.white : P.red,
            bg: advSign === "neg" ? P.red : P.redPale,
            border: P.red, fontSize: 12.6
          });
          S.clickable(negPill, () => {
            params.advSign = "neg";
            sim.userOverride = true;
            syncDockToggle(0, 1);
            if (ctx.rerender) ctx.rerender();
          });

          // 主坐标图框架 (x: 56..858, y: 200..626)
          const cardX = 56, cardY = 200, cardW = 802, cardH = 426;
          g.appendChild(S.el("rect", {
            x: cardX, y: cardY, width: cardW, height: cardH, rx: 12,
            fill: P.white, stroke: hKey === "lclip" ? P.brand : "#CBD5E1",
            "stroke-width": hKey === "lclip" ? 1.8 : 1.25
          }));

          const px = 126, py = 244, pw = 698, ph = 314;
          const rMin = 0.25, rMax = 1.95;
          const yMin = -2.5, yMax = 2.5;
          const sx = r => px + ((clampVal(r, rMin, rMax) - rMin) / (rMax - rMin)) * pw;
          const sy = v => py + ph - ((clampVal(v, yMin, yMax) - yMin) / (yMax - yMin)) * ph;

          const xLo = sx(st.lo);
          const xHi = sx(st.hi);
          const xOne = sx(1.0);

          // 信任域阴影 [1-ε, 1+ε]
          g.appendChild(S.el("rect", {
            x: xLo, y: py, width: Math.max(2, xHi - xLo), height: ph,
            fill: P.pale, "fill-opacity": 0.85
          }));

          // 红色零梯度裁剪区阴影
          const zX = st.A > 0 ? xHi : px;
          const zW = st.A > 0 ? (px + pw - xHi) : (xLo - px);
          g.appendChild(S.el("rect", {
            x: zX, y: py, width: Math.max(0, zW), height: ph,
            fill: P.redPale, "fill-opacity": (hKey === "clip" || isPosStep || isNegStep) ? 0.96 : 0.72
          }));

          // 反向纠偏区微弱琥珀阴影
          const recX = st.A > 0 ? px : xHi;
          const recW = st.A > 0 ? (xLo - px) : (px + pw - xHi);
          g.appendChild(S.el("rect", {
            x: recX, y: py, width: Math.max(0, recW), height: ph,
            fill: P.goldPale, "fill-opacity": isPessStep ? 0.85 : 0.42
          }));

          // 顶部区域小徽章
          if (zW > 130) {
            mathPill(g, S, {
              x: zX + zW / 2, y: py + 18, w: Math.min(zW - 14, 196), h: 24, anchor: "middle",
              text: st.A > 0 ? "零梯度平台 ($r > 1+\\varepsilon$)" : "零梯度平台 ($r < 1-\\varepsilon$)",
              color: P.red, bg: P.white, fontSize: 11.8
            });
          }
          if (recW > 140) {
            mathPill(g, S, {
              x: recX + recW / 2, y: py + 18, w: Math.min(recW - 14, 178), h: 24, anchor: "middle",
              text: "不利偏离（保留斜率）",
              color: P.gold, bg: P.white, fontSize: 11.6
            });
          }

          // 横纵网格与 KaTeX 刻度
          [-2, -1, 0, 1, 2].forEach(yv => {
            const yy = sy(yv);
            g.appendChild(S.el("line", {
              x1: px, y1: yy, x2: px + pw, y2: yy,
              stroke: yv === 0 ? P.slate : "#E2E8F0", "stroke-width": yv === 0 ? 1.5 : 1
            }));
            S.mathLabel(g, {
              x: px - 8, y: yy, tex: yv.toFixed(1),
              size: 12, color: P.subtle, anchor: "end", w: 46, h: 20
            });
          });
          [0.4, 0.7, 1.0, 1.3, 1.6, 1.9].forEach(rv => {
            const xx = sx(rv);
            g.appendChild(S.el("line", {
              x1: xx, y1: py, x2: xx, y2: py + ph,
              stroke: rv === 1.0 ? "#94A3B8" : "#F1F5F9",
              "stroke-width": rv === 1.0 ? 1.4 : 1,
              "stroke-dasharray": rv === 1.0 ? "4 4" : undefined
            }));
            S.mathLabel(g, {
              x: xx, y: py + ph + 16, tex: rv.toFixed(1),
              size: 12, color: rv === 1.0 ? P.navy : P.subtle, anchor: "middle", w: 40, h: 20
            });
          });

          // 信任域边界线 1-ε 与 1+ε
          [
            { v: st.lo, tex: "1-\\varepsilon" },
            { v: st.hi, tex: "1+\\varepsilon" }
          ].forEach(bd => {
            const bx = sx(bd.v);
            g.appendChild(S.el("line", {
              x1: bx, y1: py, x2: bx, y2: py + ph,
              stroke: P.brandLight, "stroke-width": 1.8, "stroke-dasharray": "6 4"
            }));
            S.mathLabel(g, {
              x: bx, y: py + ph - 12, tex: bd.tex,
              size: 12, color: P.brand, anchor: "middle", w: 58, h: 20, bg: "rgba(255,255,255,0.82)"
            });
          });

          // 坐标轴标题
          S.richText(g, {
            x: cardX + 12, y: 210, w: 200, h: 22,
            text: "替代目标值 $L(r)$", fontSize: 13, weight: 700, color: P.slate
          });
          S.richText(g, {
            x: px + pw / 2 - 180, y: 590, w: 360, h: 24,
            text: "重要性概率比 $r_t(\\theta) = \\frac{\\pi_\\theta(a_t\\mid s_t)}{\\pi_{\\theta_{\\mathrm{old}}}(a_t\\mid s_t)}$",
            fontSize: 13.4, weight: 700, color: P.slate, align: "center"
          });

          // 绘制三条曲线：① 未裁剪 r·Â，② 裁剪分支 clip(r)·Â，③ 悲观下界 min(...)
          const N_R = 110;
          const cpiPts = [];
          const clipArgPts = [];
          const envPts = [];
          for (let i = 0; i <= N_R; i++) {
            const rv = rMin + (rMax - rMin) * (i / N_R);
            const y1 = rv * st.A;
            const y2 = clampVal(rv, st.lo, st.hi) * st.A;
            const ym = Math.min(y1, y2);
            cpiPts.push(`${i === 0 ? "M" : "L"} ${sx(rv).toFixed(1)} ${sy(y1).toFixed(1)}`);
            clipArgPts.push(`${i === 0 ? "M" : "L"} ${sx(rv).toFixed(1)} ${sy(y2).toFixed(1)}`);
            envPts.push(`${i === 0 ? "M" : "L"} ${sx(rv).toFixed(1)} ${sy(ym).toFixed(1)}`);
          }

          // 未裁剪线 L^CPI
          g.appendChild(S.el("path", {
            d: cpiPts.join(" "), fill: "none",
            stroke: hKey === "cpi" ? P.navy : "#94A3B8",
            "stroke-width": hKey === "cpi" ? 3.2 : 2.2, "stroke-dasharray": "7 5"
          }));

          // 裁剪分支（仅在未被 min 选中一侧虚线显现，揭示 min 构造机制）
          g.appendChild(S.el("path", {
            d: clipArgPts.join(" "), fill: "none",
            stroke: P.tealLight, "stroke-width": 2.0, "stroke-dasharray": "4 4", opacity: 0.72
          }));

          // 主悲观下界包络 L^CLIP
          g.appendChild(S.el("path", {
            d: envPts.join(" "), fill: "none",
            stroke: P.brand, "stroke-width": 4.2, "stroke-linecap": "round", "stroke-linejoin": "round"
          }));

          // 红色醒目加粗零梯度平坦段
          const flatA = st.A > 0 ? st.hi : rMin;
          const flatB = st.A > 0 ? rMax : st.lo;
          const flatY = sy(Math.min(flatA * st.A, clampVal(flatA, st.lo, st.hi) * st.A));
          g.appendChild(S.el("line", {
            x1: sx(flatA), y1: flatY, x2: sx(flatB), y2: flatY,
            stroke: P.red, "stroke-width": 5.0, "stroke-linecap": "round"
          }));

          // 当前探针位置与局部梯度切线箭头
          const hx = sx(rCur);
          const hy = sy(st.lClip);
          const hyCpi = sy(st.lCpi);

          if (st.isClipped) {
            // 展示未裁剪乐观虚高量与悲观下界之间的差距虚线
            g.appendChild(S.el("line", {
              x1: hx, y1: hyCpi, x2: hx, y2: hy,
              stroke: P.red, "stroke-width": 2.0, "stroke-dasharray": "4 3"
            }));
            g.appendChild(S.el("circle", { cx: hx, cy: hyCpi, r: 4.5, fill: "#94A3B8" }));
          }

          g.appendChild(S.el("line", {
            x1: hx, y1: hy, x2: hx, y2: py + ph,
            stroke: st.isClipped ? P.red : P.teal, "stroke-width": 1.5, "stroke-dasharray": "5 4", opacity: 0.7
          }));

          // 实时局部梯度指示：斜率箭头 vs 水平零梯度杠
          if (st.grad === 0) {
            g.appendChild(S.el("line", {
              x1: Math.max(px + 6, hx - 40), y1: hy, x2: Math.min(px + pw - 6, hx + 40), y2: hy,
              stroke: P.red, "stroke-width": 3.0, "stroke-linecap": "round"
            }));
          } else {
            const dr = 0.14;
            const r1 = clampVal(rCur - dr, rMin, rMax);
            const r2 = clampVal(rCur + dr, rMin, rMax);
            const yA = st.lClip + st.grad * (r1 - rCur);
            const yB = st.lClip + st.grad * (r2 - rCur);
            S.arrow(g, {
              x1: sx(r1), y1: sy(yA), x2: sx(r2), y2: sy(yB),
              color: st.isRecovery ? P.gold : P.teal, width: 3.0,
              marker: st.isRecovery ? "arr-gold" : "arr-teal"
            });
          }

          // 防裁切实时读数浮卡
          const b2W = 216, b2H = 52;
          let b2X = rCur < 1.15 ? hx + 20 : hx - b2W - 20;
          let b2Y = hy < py + ph * 0.5 ? hy + 20 : hy - b2H - 20;
          b2X = clampVal(b2X, px + 8, px + pw - b2W - 8);
          b2Y = clampVal(b2Y, py + 36, py + ph - b2H - 26);

          g.appendChild(S.el("rect", {
            x: b2X, y: b2Y, width: b2W, height: b2H, rx: 9,
            fill: "rgba(255,255,255,0.96)",
            stroke: st.isClipped ? P.red : (st.isRecovery ? P.gold : P.teal),
            "stroke-width": 1.5, filter: "url(#rlm-shadow)"
          }));
          S.tex(g, {
            x: b2X + 6, y: b2Y + 3, w: b2W - 12, h: 22,
            tex: `r_t = ${rCur.toFixed(2)},\\; L^{\\mathrm{CLIP}} = ${fmtSigned(st.lClip, 2)}`,
            fontSize: 12.8, color: P.navy, align: "center"
          });
          S.tex(g, {
            x: b2X + 6, y: b2Y + 26, w: b2W - 12, h: 22,
            tex: st.grad === 0
              ? "\\frac{\\partial L^{\\mathrm{CLIP}}}{\\partial r_t} = 0\\;(\\text{已截断})"
              : `\\frac{\\partial L^{\\mathrm{CLIP}}}{\\partial r_t} = ${fmtSigned(st.grad, 2)}`,
            fontSize: 12.2, color: st.isClipped ? P.red : (st.isRecovery ? P.gold : P.teal), align: "center"
          });

          // 曲线上直接可拖动手柄（控制概率比 r_t）
          S.draggable(g, {
            id: "ch11-b2-ratio",
            x: hx, y: hy, r: 12,
            color: st.isClipped ? P.red : (st.isRecovery ? P.gold : P.teal),
            pulse: !isThumb && (isFree || isPosStep || isNegStep || isPessStep),
            ctx,
            onDrag(svgX) {
              const raw = rMin + clampVal((svgX - px) / pw, 0, 1) * (rMax - rMin);
              const sn = clampVal(Math.round(raw * 100) / 100, 0.30, 1.85);
              params.rCur = sn;
              sim.dispR = sn;
              sim.userOverride = true;
              syncDockSlider(0, sn, sn.toFixed(2));
            }
          });

          // 左侧下方：三区域实时门控状态条 (x: 56..858, y: 640..750)
          const zones = [
            {
              x: 56, w: 258, active: !st.isClipped && !st.isRecovery,
              title: "信任域内正常更新",
              desc: "斜率 $\\frac{\\partial L}{\\partial r_t} = \\hat{A}_t$，与未裁剪目标一致。",
              col: P.teal, bg: P.tealPale
            },
            {
              x: 328, w: 258, active: st.isClipped,
              title: "有利越界：梯度截断",
              desc: "达封顶平台，斜率骤降为 $0$，停止继续推拉。",
              col: P.red, bg: P.redPale
            },
            {
              x: 600, w: 258, active: st.isRecovery,
              title: "不利偏离：反向纠偏",
              desc: "$\\min$ 保留未裁剪斜率，加速将比率拉回 $1$。",
              col: P.gold, bg: P.goldPale
            }
          ];
          zones.forEach(z => {
            g.appendChild(S.el("rect", {
              x: z.x, y: 640, width: z.w, height: 110, rx: 10,
              fill: z.active ? z.bg : "#F8FAFC",
              stroke: z.active ? z.col : "#CBD5E1",
              "stroke-width": z.active ? 2.2 : 1.15,
              opacity: z.active ? 1 : 0.68
            }));
            S.richText(g, {
              x: z.x + 12, y: 650, w: z.w - 24, h: 24,
              text: z.title, fontSize: 14, weight: 800, color: z.active ? z.col : P.slate
            });
            S.richText(g, {
              x: z.x + 12, y: 680, w: z.w - 24, h: 60,
              text: z.desc, fontSize: 12.8, weight: 600, color: P.ink, lineHeight: 1.45
            });
          });

          /* ---------- 中间轻量分隔线 ---------- */
          g.appendChild(S.el("line", {
            x1: 876, y1: 160, x2: 876, y2: 750, stroke: "#E2E8F0", "stroke-width": 1.2
          }));

          /* ---------- 右侧开放舞台：1D 策略分布漂移预览 + 精确 KL 曲线 ---------- */
          const rx = 894, rw = 654;
          S.richText(g, {
            x: rx, y: 156, w: 430, h: 34,
            text: "策略分布漂移 $\\pi_{\\theta_{\\mathrm{old}}} \\to \\pi_\\theta$ 与 $D_{\\mathrm{KL}}$ 增长",
            fontSize: 18, weight: 800, color: P.navy
          });
          const klSafe = st.r >= st.lo - 1e-6 && st.r <= st.hi + 1e-6;
          mathPill(g, S, {
            x: rx + rw, y: 173, w: 196, h: 28, anchor: "end",
            tex: `D_{\\mathrm{KL}} = ${st.kl.toFixed(4)}`,
            color: klSafe ? P.teal : P.red, bg: klSafe ? P.tealPale : P.redPale, fontSize: 12.8
          });

          // 上图：1D 高斯策略密度曲线对比 (y: 200..438)
          g.appendChild(S.el("rect", {
            x: rx, y: 200, width: rw, height: 238, rx: 12,
            fill: P.white, stroke: hKey === "ratio" ? P.teal : "#CBD5E1",
            "stroke-width": hKey === "ratio" ? 1.8 : 1.25
          }));
          S.richText(g, {
            x: rx + 16, y: 210, w: 380, h: 24,
            text: "单状态策略密度：$\\pi_{\\theta_{\\mathrm{old}}} = \\mathcal{N}(0, 1)$ 与 $\\pi_\\theta = \\mathcal{N}(\\mu_\\theta, 1)$",
            fontSize: 13.2, weight: 700, color: P.navy
          });
          S.mathLabel(g, {
            x: rx + rw - 14, y: 222, tex: `\\mu_\\theta = ${fmtSigned(st.mu, 2)}`,
            size: 12.6, color: klSafe ? P.brand : P.red, anchor: "end", w: 118, h: 22
          });

          const dpx = rx + 42, dpy = 246, dpw = rw - 66, dph = 152;
          const aMin = -3.2, aMax = 3.6;
          const asx = a => dpx + ((a - aMin) / (aMax - aMin)) * dpw;
          const asy = d => dpy + dph - (clampVal(d, 0, 0.44) / 0.44) * dph;

          // 基线
          g.appendChild(S.el("line", {
            x1: dpx, y1: dpy + dph, x2: dpx + dpw, y2: dpy + dph, stroke: P.slate, "stroke-width": 1.4
          }));
          [-2, 0, 1.5, 3].forEach(av => {
            const ax = asx(av);
            g.appendChild(S.el("line", {
              x1: ax, y1: dpy + dph, x2: ax, y2: dpy + dph + 5, stroke: P.slate, "stroke-width": 1.2
            }));
            S.mathLabel(g, {
              x: ax, y: dpy + dph + 17, tex: av === 1.5 ? "a_t" : String(av),
              size: 12, color: av === 1.5 ? P.teal : P.subtle, anchor: "middle", w: 34, h: 20
            });
          });

          // 构建旧策略与新策略密度曲线
          const oldArea = [`M ${asx(aMin).toFixed(1)} ${(dpy + dph).toFixed(1)}`];
          const oldLine = [];
          const newArea = [`M ${asx(aMin).toFixed(1)} ${(dpy + dph).toFixed(1)}`];
          const newLine = [];
          const N_G = 80;
          for (let i = 0; i <= N_G; i++) {
            const a = aMin + (aMax - aMin) * (i / N_G);
            const xx = asx(a).toFixed(1);
            const yO = asy(gaussPdf(a, 0)).toFixed(1);
            const yN = asy(gaussPdf(a, st.mu)).toFixed(1);
            oldArea.push(`L ${xx} ${yO}`);
            oldLine.push(`${i === 0 ? "M" : "L"} ${xx} ${yO}`);
            newArea.push(`L ${xx} ${yN}`);
            newLine.push(`${i === 0 ? "M" : "L"} ${xx} ${yN}`);
          }
          oldArea.push(`L ${asx(aMax).toFixed(1)} ${(dpy + dph).toFixed(1)} Z`);
          newArea.push(`L ${asx(aMax).toFixed(1)} ${(dpy + dph).toFixed(1)} Z`);

          const newCol = klSafe ? P.brand : P.red;
          const newFill = klSafe ? P.brandLight : P.redLight;
          g.appendChild(S.el("path", { d: oldArea.join(" "), fill: "#94A3B8", "fill-opacity": 0.14 }));
          g.appendChild(S.el("path", { d: newArea.join(" "), fill: newFill, "fill-opacity": 0.18 }));
          g.appendChild(S.el("path", {
            d: oldLine.join(" "), fill: "none", stroke: "#64748B",
            "stroke-width": 2.2, "stroke-dasharray": "6 4"
          }));
          g.appendChild(S.el("path", {
            d: newLine.join(" "), fill: "none", stroke: newCol, "stroke-width": 3.0
          }));

          // 采样动作 a_t = 1.5 处的概率比可视化竖棒
          const atX = asx(PPO_ACTION_A);
          const pOldA = gaussPdf(PPO_ACTION_A, 0);
          const pNewA = gaussPdf(PPO_ACTION_A, st.mu);
          g.appendChild(S.el("line", {
            x1: atX, y1: dpy + 12, x2: atX, y2: dpy + dph,
            stroke: P.teal, "stroke-width": 1.6, "stroke-dasharray": "4 3"
          }));
          g.appendChild(S.el("circle", { cx: atX, cy: asy(pOldA), r: 4.8, fill: "#64748B", stroke: P.white, "stroke-width": 1.5 }));
          g.appendChild(S.el("circle", { cx: atX, cy: asy(pNewA), r: 5.5, fill: newCol, stroke: P.white, "stroke-width": 1.7 }));
          S.mathLabel(g, {
            x: atX + 10, y: Math.min(dpy + dph - 26, Math.max(dpy + 26, asy(pNewA) - 8)),
            tex: `r_t = ${rCur.toFixed(2)}`, size: 12.6, color: newCol, anchor: "start", w: 94, h: 22,
            bg: "rgba(255,255,255,0.92)", border: newCol
          });

          // 中图：精确前向 KL 散度随 r_t(θ) 的陡增曲线 (y: 452..646)
          g.appendChild(S.el("rect", {
            x: rx, y: 452, width: rw, height: 194, rx: 12,
            fill: P.white, stroke: "#CBD5E1", "stroke-width": 1.25
          }));
          S.richText(g, {
            x: rx + 16, y: 460, w: 460, h: 22,
            text: "前向散度 $D_{\\mathrm{KL}}(\\pi_{\\theta_{\\mathrm{old}}} \\Vert \\pi_\\theta) = \\frac{1}{2}\\mu_\\theta^2$ 随 $r_t$ 增长",
            fontSize: 13.2, weight: 700, color: P.navy
          });

          const kpx = rx + 62, kpy = 492, kpw = rw - 88, kph = 114;
          const klMaxY = 0.24;
          const ksx = r => kpx + ((clampVal(r, rMin, rMax) - rMin) / (rMax - rMin)) * kpw;
          const ksy = k => kpy + kph - (clampVal(k, 0, klMaxY) / klMaxY) * kph;

          // 信任域竖带 [1-ε, 1+ε]
          g.appendChild(S.el("rect", {
            x: ksx(st.lo), y: kpy, width: Math.max(2, ksx(st.hi) - ksx(st.lo)), height: kph,
            fill: P.pale, "fill-opacity": 0.9
          }));

          [0, 0.10, 0.20].forEach(kv => {
            const yy = ksy(kv);
            g.appendChild(S.el("line", {
              x1: kpx, y1: yy, x2: kpx + kpw, y2: yy,
              stroke: kv === 0 ? P.slate : "#E2E8F0", "stroke-width": kv === 0 ? 1.4 : 1
            }));
            S.mathLabel(g, {
              x: kpx - 8, y: yy, tex: kv.toFixed(2),
              size: 11.4, color: P.subtle, anchor: "end", w: 44, h: 18
            });
          });
          [0.4, 0.8, 1.0, 1.2, 1.6, 1.9].forEach(rv => {
            S.mathLabel(g, {
              x: ksx(rv), y: kpy + kph + 15, tex: rv.toFixed(1),
              size: 11.4, color: rv === 1.0 ? P.navy : P.subtle, anchor: "middle", w: 34, h: 18
            });
          });

          // 绘制 KL 曲线
          const klPts = [];
          for (let i = 0; i <= 90; i++) {
            const rv = rMin + (rMax - rMin) * (i / 90);
            klPts.push(`${i === 0 ? "M" : "L"} ${ksx(rv).toFixed(1)} ${ksy(ppoKlFromRatio(rv)).toFixed(1)}`);
          }
          g.appendChild(S.el("path", {
            d: klPts.join(" "), fill: "none", stroke: P.purple, "stroke-width": 2.8, "stroke-linecap": "round"
          }));

          // 当前 KL 点与参考线
          const curKx = ksx(rCur);
          const curKy = ksy(st.kl);
          g.appendChild(S.el("line", {
            x1: curKx, y1: curKy, x2: curKx, y2: kpy + kph,
            stroke: newCol, "stroke-width": 1.4, "stroke-dasharray": "4 3"
          }));
          g.appendChild(S.el("circle", {
            cx: curKx, cy: curKy, r: 6.5, fill: newCol, stroke: P.white, "stroke-width": 2
          }));
          S.mathLabel(g, {
            x: rCur < 1.2 ? curKx + 12 : curKx - 12,
            y: Math.max(kpy + 14, curKy - 12),
            tex: `${st.kl.toFixed(3)}`,
            size: 12, color: newCol, anchor: rCur < 1.2 ? "start" : "end", w: 58, h: 20
          });

          // 右下角：无约束漂移崩溃 vs PPO 悲观下界摘要卡 (y: 660..750)
          g.appendChild(S.el("rect", {
            x: rx, y: 660, width: rw, height: 90, rx: 12,
            fill: P.mathWhisper, stroke: P.brand, "stroke-opacity": 0.36, "stroke-width": 1.3
          }));
          S.richText(g, {
            x: rx + 18, y: 670, w: rw - 36, h: 72,
            text: "无裁剪优化 $L^{\\mathrm{CPI}} = r_t\\hat{A}_t$ 会把概率比推离信任域，令 $D_{\\mathrm{KL}}$ 剧增并污染下一轮同策略采样；PPO 无需计算二阶 Fisher 逆矩阵，仅靠一阶悲观下界即截断过激推拉。",
            fontSize: 13.2, weight: 600, color: P.ink, lineHeight: 1.48
          });

          /* ---------- 底部联动 KaTeX 公式条 (y: 770..830) ---------- */
          S.linkedEq(g, {
            x: 56, y: 770, w: 1492, h: 60, fontSize: 15.8, ctx,
            tokens: [
              { tex: "L^{\\mathrm{CLIP}}(\\theta)", key: "lclip", color: P.brand, bg: P.pale, w: 118 },
              { tex: "= \\mathbb{E}_t\\!\\Big[\\min\\big(", w: 112 },
              { tex: "r_t(\\theta)\\hat{A}_t", key: "cpi", color: P.slate, bg: "#F8FAFC", w: 102 },
              { tex: ",\\;", w: 22 },
              { tex: "\\mathrm{clip}(r_t(\\theta),1-\\varepsilon,1+\\varepsilon)\\hat{A}_t", key: "clip", color: P.red, bg: P.redPale, w: 298 },
              { tex: "\\big)\\Big],\\quad", w: 68 },
              { tex: "r_t(\\theta)=\\frac{\\pi_\\theta(a_t\\mid s_t)}{\\pi_{\\theta_{\\mathrm{old}}}(a_t\\mid s_t)}", key: "ratio", color: P.teal, bg: P.tealPale, w: 204 }
            ]
          });
        }
      },

      /* ====================================================================
         节拍 3（证明）：策略梯度定理消去环境转移与 GAE(λ) 偏差–方差桥
         ==================================================================== */
      {
        tag: "证明",
        shortTitle: "策略梯度定理与 GAE",
        title: "策略梯度定理消去环境转移与 $\\mathrm{GAE}(\\lambda)$ 偏差–方差桥",
        core: "对数导数消去未知转移概率 $\\nabla_{\\boldsymbol\\theta}p=0$；$\\mathrm{GAE}(\\lambda)$ 以 $(\\gamma\\lambda)^l$ 权衡偏差与方差",
        caption: "左侧通过轨迹概率展开与两步联色推导看清环境转移如何自然消去；右侧拖动 $\\lambda$ 手柄，观察 TD 残差指数衰减权重与均方误差谷底。",
        steps: [
          {
            short: "对数导数消去未知转移概率 $\\nabla_{\\boldsymbol\\theta} p = 0$",
            focus: "cancel",
            duration: 7.0,
            caption: "将整条轨迹概率 $P_{\\boldsymbol\\theta}(\\tau)$ 取对数后，连乘化为求和；由于起点分布 $d_0$ 与环境转移概率 $p(s'\\mid s,a)$ 不含参数 $\\boldsymbol\\theta$，求导后悉数清零，仅余策略得分之和 $\\sum_t \\nabla_{\\boldsymbol\\theta}\\log\\pi_{\\boldsymbol\\theta}(A_t\\mid S_t)$。",
            onEnter(sim) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.lastFocus = "cancel";
            }
          },
          {
            short: "归并占有分布 $d_{\\pi_{\\boldsymbol\\theta}}$ 得无模型策略梯度",
            focus: "pgthm",
            duration: 7.0,
            caption: "由对数导数恒等式 $\\nabla_{\\boldsymbol\\theta}\\pi_{\\boldsymbol\\theta} = \\pi_{\\boldsymbol\\theta}\\nabla_{\\boldsymbol\\theta}\\log\\pi_{\\boldsymbol\\theta}$ 并将未来状态分布变化汇入折扣占有分布 $d_{\\pi_{\\boldsymbol\\theta}}(s)$，即得无模型策略梯度定理，进而引入优势函数 $A_{\\pi_{\\boldsymbol\\theta}}(s,a)$。",
            onEnter(sim) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.lastFocus = "pgthm";
            }
          },
          {
            short: "$\\mathrm{GAE}(\\lambda)$ 指数权与偏差–方差权衡",
            focus: "gae_bridge",
            duration: 7.2,
            caption: "聚焦右侧 $\\mathrm{GAE}(\\lambda) = \\sum_{l\\ge 0}(\\gamma\\lambda)^l \\delta_{t+l}^V$：当评论者存在误差 $e_V \\neq 0$ 时，$\\lambda$ 从 $0$ 滑向 $1$ 使偏差平方单调归零而方差上升，总均方误差在中间 $\\lambda^\\star$ 形成清晰谷底。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.lastFocus = "gae_bridge";
              sim.dispLam = 0.04;
              params.lam = 0.76;
              syncDockSlider(0, 0.76, "0.76");
            }
          },
          {
            short: "拖动 $\\lambda$ 与评论者误差 $e_V$ 寻找最优谷底",
            focus: "free",
            duration: 7.0,
            caption: "自由探索模式：直接沿右下蓝色均方误差曲线拖动 $\\lambda$ 手柄，或调节评论者误差 $e_V$ 与折扣率 $\\gamma$，实时观察指数权重柱状图与最优 $\\lambda^\\star$ 的左右迁移。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.lastFocus = "free";
              sim.dispLam = params.lam;
            }
          }
        ],
        controls: [
          {
            id: "lam",
            type: "slider",
            label: "GAE 参数 $\\lambda$",
            min: 0.00, max: 1.00, step: 0.02, default: 0.76,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "eV",
            type: "slider",
            label: "评论者误差 $e_V$",
            min: 0.20, max: 1.50, step: 0.05, default: 1.00,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "gamma",
            type: "slider",
            label: "折扣率 $\\gamma$",
            min: 0.70, max: 0.96, step: 0.01, default: 0.90,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "optLam",
            type: "button",
            label: "跳至最优 $\\lambda^\\star$",
            tone: "teal",
            onClick: (p, sim, h) => {
              const { bestLam } = findOptimalGaeLam(p.gamma, p.eV);
              const sn = Math.round(bestLam * 50) / 50;
              p.lam = sn;
              if (sim) { sim.dispLam = sn; sim.userOverride = true; }
              syncDockSlider(0, sn, sn.toFixed(2));
              h.rerender();
            }
          }
        ],
        sim: {
          init(params) {
            return {
              dispLam: params.lam,
              stepClock: 0,
              lastFocus: "cancel",
              userOverride: false
            };
          },
          step(sim, dt, params, stepInfo) {
            if (!sim) return;
            const safeDt = Math.min(0.06, Math.max(0.001, dt));
            const focus = (stepInfo && stepInfo.stepFocus) || sim.lastFocus || "free";
            sim.stepClock += safeDt;

            if (!sim.userOverride) {
              if (focus === "gae_bridge") {
                const { bestLam } = findOptimalGaeLam(params.gamma, params.eV);
                // 0..3.0s 从 λ=0.04 平滑扫过至 λ=0.96；3.0..5.6s 回到最优 λ*
                let tgt = bestLam;
                if (sim.stepClock < 3.0) {
                  const u = clampVal(sim.stepClock / 3.0, 0, 1);
                  const ease = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
                  tgt = 0.04 + 0.92 * ease;
                } else {
                  const u = clampVal((sim.stepClock - 3.0) / 2.4, 0, 1);
                  const ease = 1 - Math.pow(1 - u, 3);
                  tgt = 0.96 + (bestLam - 0.96) * ease;
                }
                sim.dispLam = tgt;
                const sn = Math.round(tgt * 50) / 50;
                if (Math.abs(params.lam - sn) >= 0.02) {
                  params.lam = sn;
                  syncDockSlider(0, sn, sn.toFixed(2));
                }
              } else {
                sim.dispLam += (params.lam - sim.dispLam) * Math.min(1, safeDt * 7.0);
              }
            } else {
              sim.dispLam += (params.lam - sim.dispLam) * Math.min(1, safeDt * 9.0);
            }
          },
          onParamChange(sim, key, params) {
            if (!sim) return;
            if (key === "lam") {
              sim.userOverride = true;
              sim.dispLam = params.lam;
            }
          }
        },
        render(g, progress, params, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const isThumb = !!ctx.isThumbnail;
          const sim = ctx.sim || { dispLam: params.lam, stepClock: 4, userOverride: true };
          const stepFocus = isThumb ? "free" : (ctx.stepFocus || "free");
          const hKey = ctx.hoverKey || null;

          const lam = isThumb ? 0.74 : clampVal(sim.dispLam, 0, 1);
          const gamma = clampVal(params.gamma, 0.70, 0.96);
          const eV = clampVal(params.eV, 0.20, 1.50);
          const curGae = computeGaePoint(lam, gamma, eV);
          const opt = findOptimalGaeLam(gamma, eV);

          const isCancel = stepFocus === "cancel";
          const isPgThm = stepFocus === "pgthm";
          const isGaeBridge = stepFocus === "gae_bridge";
          const isFree = stepFocus === "free";

          const leftOp = isGaeBridge ? 0.50 : 1.0;
          const rightOp = (isCancel || isPgThm) ? 0.54 : 1.0;

          /* ---------- 左侧开放舞台：轨迹信用归因条 + 两步联色策略梯度定理推导 ---------- */
          const lg = S.el("g", { opacity: leftOp });
          g.appendChild(lg);

          const lx = 56, lw = 720;
          S.richText(lg, {
            x: lx, y: 156, w: 500, h: 34,
            text: "策略梯度定理：为何未知环境转移 $p(s'\\mid s,a)$ 完全消去",
            fontSize: 18, weight: 800, color: P.navy
          });
          mathPill(lg, S, {
            x: lx + lw, y: 173, w: 180, h: 28, anchor: "end",
            text: isCancel ? "步骤 ① 转移项求导归零" : "无模型策略梯度基石",
            color: P.gold, bg: P.goldPale, fontSize: 12.4
          });

          // 顶带：轨迹信用链与动力学消去可视化 (y: 200..356)
          const stripHot = isCancel || hKey === "score";
          lg.appendChild(S.el("rect", {
            x: lx, y: 200, width: lw, height: 156, rx: 12,
            fill: P.white, stroke: stripHot ? P.red : "#CBD5E1",
            "stroke-width": stripHot ? 1.7 : 1.25
          }));
          S.richText(lg, {
            x: lx + 16, y: 210, w: lw - 32, h: 24,
            text: "轨迹因子分解 $P_{\\boldsymbol\\theta}(\\tau) = d_0(S_0)\\prod_t \\pi_{\\boldsymbol\\theta}(A_t\\mid S_t)\\,p(S_{t+1}\\mid S_t, A_t)$（取对数后求 $\\nabla_{\\boldsymbol\\theta}$）",
            fontSize: 13.2, weight: 700, color: P.navy
          });

          // 轨迹链节点（S0 -> A0 -> S1 -> A1 -> S2）与下方消去/保留胶囊
          const chainY = 266;
          const nodes = [
            { x: lx + 64, tex: "S_0", kind: "env", factorTex: "d_0(S_0)", alive: false },
            { x: lx + 206, tex: "A_0", kind: "pol", factorTex: "\\pi_{\\boldsymbol\\theta}(A_0\\mid S_0)", alive: true },
            { x: lx + 356, tex: "S_1", kind: "env", factorTex: "p(S_1\\mid S_0,A_0)", alive: false },
            { x: lx + 506, tex: "A_1", kind: "pol", factorTex: "\\pi_{\\boldsymbol\\theta}(A_1\\mid S_1)", alive: true },
            { x: lx + 654, tex: "S_2", kind: "env", factorTex: "p(S_2\\mid S_1,A_1)", alive: false }
          ];
          for (let i = 0; i < nodes.length - 1; i++) {
            const n1 = nodes[i], n2 = nodes[i + 1];
            const toPol = n2.alive;
            S.arrow(lg, {
              x1: n1.x + 24, y1: chainY, x2: n2.x - 24, y2: chainY,
              color: toPol ? P.brand : "#94A3B8", width: toPol ? 2.4 : 1.8,
              marker: toPol ? "arr-brand" : "arr-muted", dashed: !toPol
            });
          }
          nodes.forEach(nd => {
            const fill = nd.alive ? P.pale : "#F8FAFC";
            const stroke = nd.alive ? P.brand : "#CBD5E1";
            lg.appendChild(S.el("circle", {
              cx: nd.x, cy: chainY, r: 22, fill, stroke, "stroke-width": nd.alive ? 2.2 : 1.4
            }));
            S.mathLabel(lg, {
              x: nd.x, y: chainY, tex: nd.tex,
              size: 14.5, color: nd.alive ? P.brand : P.slate, anchor: "middle", w: 40, h: 24
            });

            // 下方对应因子盒：环境因子带红色删除线与 =0 徽标；策略因子高亮保留为得分
            const boxW = nd.alive ? 136 : 118;
            const bx = nd.x - boxW / 2;
            const by = 298;
            lg.appendChild(S.el("rect", {
              x: bx, y: by, width: boxW, height: 42, rx: 8,
              fill: nd.alive ? P.tealPale : P.redPale,
              stroke: nd.alive ? P.teal : P.red,
              "stroke-opacity": nd.alive ? 0.72 : 0.45,
              "stroke-width": nd.alive ? 1.5 : 1.2,
              "stroke-dasharray": nd.alive ? undefined : "4 3"
            }));
            S.tex(lg, {
              x: bx + 4, y: by + 2, w: boxW - 8, h: 20,
              tex: nd.factorTex,
              fontSize: 11.2, color: nd.alive ? P.navy : P.muted, align: "center"
            });
            if (!nd.alive) {
              // 醒目对角删除线（视觉表现求导清零）
              lg.appendChild(S.el("line", {
                x1: bx + 14, y1: by + 18, x2: bx + boxW - 14, y2: by + 5,
                stroke: P.red, "stroke-width": 1.8, opacity: 0.85
              }));
              S.tex(lg, {
                x: bx + 4, y: by + 21, w: boxW - 8, h: 19,
                tex: "\\nabla_{\\boldsymbol\\theta}\\log = 0", fontSize: 11.2, color: P.red, align: "center"
              });
            } else {
              S.tex(lg, {
                x: bx + 4, y: by + 21, w: boxW - 8, h: 19,
                tex: "\\nabla_{\\boldsymbol\\theta}\\log\\pi_{\\boldsymbol\\theta}", fontSize: 11.4, color: P.teal, align: "center"
              });
            }
          });

          // 两步联色代数推导卡片 (y: 372..646)
          const step1Hot = isCancel || hKey === "score";
          const step2Hot = isPgThm || hKey === "pg";

          // 推导步 1：对数导数消去转移概率
          lg.appendChild(S.el("rect", {
            x: lx, y: 372, width: lw, height: 126, rx: 12,
            fill: step1Hot ? P.redPale : "#F8FAFC",
            stroke: step1Hot ? P.red : "#CBD5E1", "stroke-width": step1Hot ? 1.8 : 1.2
          }));
          mathPill(lg, S, {
            x: lx + 16, y: 394, w: 230, h: 24, anchor: "start",
            text: "推导一步 · 对数导数消去环境项",
            color: P.red, bg: P.white, fontSize: 12.2
          });
          S.tex(lg, {
            x: lx + 14, y: 414, w: lw - 28, h: 42,
            tex: "\\nabla_{\\boldsymbol\\theta}\\log P_{\\boldsymbol\\theta}(\\tau) = \\color{#B91C1C}{\\underbrace{\\nabla_{\\boldsymbol\\theta}\\log d_0}_{\\mathbf{0}}} + \\sum_{t=0}^{T-1}\\!\\Big(\\color{#0F766E}{\\nabla_{\\boldsymbol\\theta}\\log\\pi_{\\boldsymbol\\theta}(A_t\\mid S_t)} + \\color{#B91C1C}{\\underbrace{\\nabla_{\\boldsymbol\\theta}\\log p(S_{t+1}\\mid S_t,A_t)}_{\\mathbf{0}}}\\Big)",
            fontSize: 14.5, color: P.navy, align: "center"
          });
          S.richText(lg, {
            x: lx + 18, y: 462, w: lw - 36, h: 28,
            text: "结合 $\\nabla_{\\boldsymbol\\theta}P_{\\boldsymbol\\theta} = P_{\\boldsymbol\\theta}\\nabla_{\\boldsymbol\\theta}\\log P_{\\boldsymbol\\theta}$ 与因果性，未知动力学 $p(s'\\mid s,a)$ 彻底退出梯度表达式。",
            fontSize: 12.8, weight: 600, color: P.slate
          });

          // 连接箭头
          S.arrow(lg, {
            x1: lx + lw / 2, y1: 500, x2: lx + lw / 2, y2: 516,
            color: P.brand, width: 2.2, marker: "arr-brand"
          });

          // 推导步 2：归并折扣占有分布得无模型闭式定理
          lg.appendChild(S.el("rect", {
            x: lx, y: 520, width: lw, height: 132, rx: 12,
            fill: step2Hot ? P.pale : "#F8FAFC",
            stroke: step2Hot ? P.brand : "#CBD5E1", "stroke-width": step2Hot ? 2.0 : 1.2
          }));
          mathPill(lg, S, {
            x: lx + 16, y: 542, w: 266, h: 24, anchor: "start",
            text: "推导二步 · 汇入占有分布得策略梯度定理",
            color: P.brand, bg: P.white, fontSize: 12.2
          });
          S.tex(lg, {
            x: lx + 14, y: 560, w: lw - 28, h: 48,
            tex: "\\nabla_{\\boldsymbol\\theta} J(\\boldsymbol\\theta) = \\frac{1}{1-\\gamma}\\,\\mathbb{E}_{s\\sim d_{\\pi_{\\boldsymbol\\theta}},\\;a\\sim\\pi_{\\boldsymbol\\theta}}\\!\\Big[\\color{#0F766E}{\\nabla_{\\boldsymbol\\theta}\\log\\pi_{\\boldsymbol\\theta}(a\\mid s)}\\;\\color{#B45309}{q_{\\pi_{\\boldsymbol\\theta}}(s,a)}\\Big]",
            fontSize: 16.5, color: P.navy, align: "center"
          });
          S.richText(lg, {
            x: lx + 18, y: 614, w: lw - 36, h: 30,
            text: "未来状态访问分布变化已隐式折叠进占用度量 $d_{\\pi_{\\boldsymbol\\theta}}$ 与 $q_{\\pi_{\\boldsymbol\\theta}}$ 中，无需显式对 $\\nabla_{\\boldsymbol\\theta} d_{\\pi_{\\boldsymbol\\theta}}$ 求导。",
            fontSize: 12.8, weight: 600, color: P.slate
          });

          // 左侧底部：衔接优势函数与右侧 GAE 的桥梁卡 (y: 664..750)
          lg.appendChild(S.el("rect", {
            x: lx, y: 664, width: lw, height: 86, rx: 12,
            fill: P.goldPale, stroke: P.gold, "stroke-opacity": 0.45, "stroke-width": 1.3
          }));
          S.richText(lg, {
            x: lx + 18, y: 674, w: lw - 36, h: 68,
            text: "减去零偏状态基线 $v_{\\pi_{\\boldsymbol\\theta}}(s)$ 后，上式中的 $q_{\\pi_{\\boldsymbol\\theta}}(s,a)$ 等价替换为优势函数 $A_{\\pi_{\\boldsymbol\\theta}}(s,a) = q_{\\pi_{\\boldsymbol\\theta}}(s,a) - v_{\\pi_{\\boldsymbol\\theta}}(s)$。在线采样中如何高精度估计 $A$？右侧 $\\mathrm{GAE}(\\lambda)$ 给出连续解。",
            fontSize: 13.2, weight: 600, color: P.ink, lineHeight: 1.48
          });

          /* ---------- 中间轻量分隔线 ---------- */
          g.appendChild(S.el("line", {
            x1: 794, y1: 160, x2: 794, y2: 750, stroke: "#E2E8F0", "stroke-width": 1.2
          }));

          /* ---------- 右侧开放舞台：GAE(λ) 指数权重柱图 + 偏差²/方差/MSE 实时权衡曲线 ---------- */
          const rg = S.el("g", { opacity: rightOp });
          g.appendChild(rg);

          const rx = 812, rw = 736;
          S.richText(rg, {
            x: rx, y: 156, w: 460, h: 34,
            text: "$\\mathrm{GAE}(\\lambda)$ 指数加权残差与偏差–方差桥",
            fontSize: 18, weight: 800, color: P.navy
          });
          mathPill(rg, S, {
            x: rx + rw, y: 173, w: 236, h: 28, anchor: "end",
            tex: `\\gamma\\lambda = ${curGae.gl.toFixed(3)},\\;\\text{视野}\\approx ${curGae.effHorizon.toFixed(1)}`,
            color: P.teal, bg: P.tealPale, fontSize: 12.4
          });

          // 上图：指数衰减权重柱状图 (γλ)^l, l = 0..9 (y: 200..420)
          const wHot = hKey === "weights" || isGaeBridge;
          rg.appendChild(S.el("rect", {
            x: rx, y: 200, width: rw, height: 220, rx: 12,
            fill: P.white, stroke: wHot ? P.purple : "#CBD5E1",
            "stroke-width": wHot ? 1.7 : 1.25
          }));
          S.richText(rg, {
            x: rx + 16, y: 209, w: 470, h: 24,
            text: "各未来步 TD 残差权重 $w_l = (\\gamma\\lambda)^l$（$\\delta_{t+l}^V = r_{t+l} + \\gamma V(s_{t+l+1}) - V(s_{t+l})$）",
            fontSize: 12.8, weight: 700, color: P.navy
          });

          const bx0 = rx + 58, by0 = 244, bw0 = rw - 82, bh0 = 136;
          [0, 0.5, 1.0].forEach(lv => {
            const yy = by0 + bh0 - lv * bh0;
            rg.appendChild(S.el("line", {
              x1: bx0, y1: yy, x2: bx0 + bw0, y2: yy,
              stroke: lv === 0 ? P.slate : "#E2E8F0", "stroke-width": lv === 0 ? 1.4 : 1
            }));
            S.mathLabel(rg, {
              x: bx0 - 8, y: yy, tex: lv.toFixed(1),
              size: 11.4, color: P.subtle, anchor: "end", w: 38, h: 18
            });
          });

          const slotW = bw0 / GAE_H;
          for (let l = 0; l < GAE_H; l++) {
            const wVal = Math.pow(curGae.gl, l);
            const barH = Math.max(2, wVal * bh0);
            const barW = Math.min(44, slotW - 14);
            const barX = bx0 + l * slotW + (slotW - barW) / 2;
            const barY = by0 + bh0 - barH;
            const col = l === 0 ? P.brand : (l <= 3 ? P.teal : P.purple);
            rg.appendChild(S.el("rect", {
              x: barX, y: barY, width: barW, height: barH, rx: 5,
              fill: col, opacity: l === 0 ? 0.94 : 0.78
            }));
            if (wVal >= 0.08 || l === 0) {
              S.mathLabel(rg, {
                x: barX + barW / 2, y: Math.max(by0 - 10, barY - 11),
                tex: wVal.toFixed(2), size: 11.2, color: col, anchor: "middle", w: 46, h: 18
              });
            }
            S.mathLabel(rg, {
              x: barX + barW / 2, y: by0 + bh0 + 16,
              tex: `l=${l}`, size: 11.6, color: P.slate, anchor: "middle", w: 42, h: 18
            });
          }

          // 下图：Bias²、Variance 与 Total MSE 实时权衡曲线 + 可拖动 λ 手柄 (y: 436..750)
          const mHot = hKey === "gae" || isGaeBridge || isFree;
          rg.appendChild(S.el("rect", {
            x: rx, y: 436, width: rw, height: 314, rx: 12,
            fill: P.white, stroke: mHot ? P.brand : "#CBD5E1",
            "stroke-width": mHot ? 1.7 : 1.25
          }));
          S.richText(rg, {
            x: rx + 16, y: 446, w: 410, h: 24,
            text: `评论者误差 $e_V = ${eV.toFixed(2)}$ 时的偏差–方差与总 $\\mathrm{MSE}(\\lambda)$`,
            fontSize: 13.4, weight: 700, color: P.navy
          });
          mathPill(rg, S, {
            x: rx + rw - 14, y: 458, w: 196, h: 24, anchor: "end",
            tex: `\\lambda^\\star = ${opt.bestLam.toFixed(2)}\\;(\\mathrm{MSE}=${opt.bestMse.toFixed(2)})`,
            color: P.teal, bg: P.tealPale, fontSize: 11.8
          });

          const mpx = rx + 62, mpy = 486, mpw = rw - 92, mph = 198;
          // 动态合理上界（保证 eV=1.5 或 γ=0.96 时曲线不顶穿）
          const maxBias0 = computeGaePoint(0, gamma, eV).mse;
          const maxVar1 = computeGaePoint(1, gamma, eV).mse;
          const yTop = Math.max(1.2, Math.ceil(Math.max(maxBias0, maxVar1) * 5) / 5);
          const msx = l => mpx + clampVal(l, 0, 1) * mpw;
          const msy = v => mpy + mph - (clampVal(v, 0, yTop) / yTop) * mph;

          // 网格线
          [0, 0.25, 0.5, 0.75, 1.0].forEach(fr => {
            const yv = fr * yTop;
            const yy = msy(yv);
            rg.appendChild(S.el("line", {
              x1: mpx, y1: yy, x2: mpx + mpw, y2: yy,
              stroke: fr === 0 ? P.slate : "#E2E8F0", "stroke-width": fr === 0 ? 1.5 : 1
            }));
            S.mathLabel(rg, {
              x: mpx - 8, y: yy, tex: yv.toFixed(2),
              size: 11.4, color: P.subtle, anchor: "end", w: 44, h: 18
            });
          });
          [0, 0.2, 0.4, 0.6, 0.8, 1.0].forEach(lv => {
            const xx = msx(lv);
            rg.appendChild(S.el("line", {
              x1: xx, y1: mpy, x2: xx, y2: mpy + mph,
              stroke: lv === 0 ? P.slate : "#F1F5F9", "stroke-width": lv === 0 ? 1.5 : 1
            }));
            S.mathLabel(rg, {
              x: xx, y: mpy + mph + 16, tex: lv.toFixed(1),
              size: 11.6, color: P.subtle, anchor: "middle", w: 36, h: 18
            });
          });
          S.richText(rg, {
            x: mpx + mpw / 2 - 140, y: 716, w: 280, h: 22,
            text: "沿曲线拖动 $\\lambda \\in [0, 1]$（左 $\\mathrm{TD}(0)$ · 右 $\\mathrm{MC}$）",
            fontSize: 12.6, weight: 700, color: P.slate, align: "center"
          });

          // 构建三条曲线：Bias²（金虚线）、Var（红虚线）、MSE（深蓝实线）
          const b2Pts = [], vPts = [], mPts = [];
          const N_M = 80;
          for (let i = 0; i <= N_M; i++) {
            const l = i / N_M;
            const pt = computeGaePoint(l, gamma, eV);
            const xx = msx(l).toFixed(1);
            b2Pts.push(`${i === 0 ? "M" : "L"} ${xx} ${msy(pt.bias2).toFixed(1)}`);
            vPts.push(`${i === 0 ? "M" : "L"} ${xx} ${msy(pt.variance).toFixed(1)}`);
            mPts.push(`${i === 0 ? "M" : "L"} ${xx} ${msy(pt.mse).toFixed(1)}`);
          }
          rg.appendChild(S.el("path", {
            d: b2Pts.join(" "), fill: "none", stroke: P.gold, "stroke-width": 2.4, "stroke-dasharray": "7 5"
          }));
          rg.appendChild(S.el("path", {
            d: vPts.join(" "), fill: "none", stroke: P.red, "stroke-width": 2.4, "stroke-dasharray": "4 4"
          }));
          rg.appendChild(S.el("path", {
            d: mPts.join(" "), fill: "none", stroke: P.brand, "stroke-width": 3.6, "stroke-linecap": "round"
          }));

          // 最优 λ* 谷底竖线与菱形标记
          const optX = msx(opt.bestLam);
          const optY = msy(opt.bestMse);
          rg.appendChild(S.el("line", {
            x1: optX, y1: optY, x2: optX, y2: mpy + mph,
            stroke: P.teal, "stroke-width": 1.5, "stroke-dasharray": "5 4"
          }));
          rg.appendChild(S.el("polygon", {
            points: `${optX.toFixed(1)},${(optY - 7).toFixed(1)} ${(optX + 7).toFixed(1)},${optY.toFixed(1)} ${optX.toFixed(1)},${(optY + 7).toFixed(1)} ${(optX - 7).toFixed(1)},${optY.toFixed(1)}`,
            fill: P.teal, stroke: P.white, "stroke-width": 1.6
          }));

          // 图例条（位于顶部空旷区）
          const legY = mpy + 12;
          [
            { x: mpx + 14, col: P.brand, dash: null, tex: "\\mathrm{MSE}" },
            { x: mpx + 108, col: P.gold, dash: "6 4", tex: "\\mathrm{Bias}^2" },
            { x: mpx + 206, col: P.red, dash: "4 3", tex: "\\mathrm{Var}" }
          ].forEach(lgIt => {
            rg.appendChild(S.el("line", {
              x1: lgIt.x, y1: legY, x2: lgIt.x + 22, y2: legY,
              stroke: lgIt.col, "stroke-width": 2.8, "stroke-dasharray": lgIt.dash || undefined
            }));
            S.mathLabel(rg, {
              x: lgIt.x + 28, y: legY, tex: lgIt.tex,
              size: 12, color: lgIt.col, anchor: "start", w: 60, h: 18
            });
          });

          // 当前 λ 竖线与三个分支读数点
          const lHx = msx(lam);
          const lHy = msy(curGae.mse);
          rg.appendChild(S.el("line", {
            x1: lHx, y1: lHy, x2: lHx, y2: mpy + mph,
            stroke: P.brand, "stroke-width": 1.5, "stroke-dasharray": "4 3", opacity: 0.75
          }));
          rg.appendChild(S.el("circle", { cx: lHx, cy: msy(curGae.bias2), r: 4.5, fill: P.gold, stroke: P.white, "stroke-width": 1.4 }));
          rg.appendChild(S.el("circle", { cx: lHx, cy: msy(curGae.variance), r: 4.5, fill: P.red, stroke: P.white, "stroke-width": 1.4 }));

          // 智能防裁切浮动读数盒
          const gbW = 224, gbH = 48;
          let gbX = lam < 0.56 ? lHx + 18 : lHx - gbW - 18;
          let gbY = lHy - gbH - 14;
          if (gbY < mpy + 26) gbY = lHy + 18;
          gbX = clampVal(gbX, mpx + 8, mpx + mpw - gbW - 8);
          gbY = clampVal(gbY, mpy + 28, mpy + mph - gbH - 8);

          rg.appendChild(S.el("rect", {
            x: gbX, y: gbY, width: gbW, height: gbH, rx: 9,
            fill: "rgba(255,255,255,0.96)", stroke: P.brand, "stroke-width": 1.4,
            filter: "url(#rlm-shadow)"
          }));
          S.tex(rg, {
            x: gbX + 6, y: gbY + 2, w: gbW - 12, h: 22,
            tex: `\\lambda=${lam.toFixed(2)},\\;\\mathrm{MSE}=${curGae.mse.toFixed(3)}`,
            fontSize: 12.6, color: P.brand, align: "center"
          });
          S.tex(rg, {
            x: gbX + 6, y: gbY + 24, w: gbW - 12, h: 20,
            tex: `\\mathrm{Bias}^2=${curGae.bias2.toFixed(2)},\\;\\mathrm{Var}=${curGae.variance.toFixed(2)}`,
            fontSize: 11.8, color: P.slate, align: "center"
          });

          // 可拖动 λ 手柄（直接拖动控制上方指数权重与下方偏差–方差曲线）
          S.draggable(rg, {
            id: "ch11-b3-lam",
            x: lHx, y: lHy, r: 11.5,
            color: P.brand,
            pulse: !isThumb && (isFree || isGaeBridge),
            ctx,
            onDrag(svgX) {
              const raw = clampVal((svgX - mpx) / mpw, 0, 1);
              const sn = Math.round(raw * 50) / 50;
              params.lam = sn;
              sim.dispLam = sn;
              sim.userOverride = true;
              syncDockSlider(0, sn, sn.toFixed(2));
            }
          });

          /* ---------- 底部联动 KaTeX 公式条 (y: 770..830) ---------- */
          S.linkedEq(g, {
            x: 56, y: 770, w: 1492, h: 60, fontSize: 15.8, ctx,
            tokens: [
              { tex: "\\nabla_{\\boldsymbol\\theta} J(\\boldsymbol\\theta)", key: "pg", color: P.brand, bg: P.pale, w: 136 },
              { tex: "= \\frac{1}{1-\\gamma}\\mathbb{E}_{d_\\pi,\\pi}\\!\\Big[", w: 146 },
              { tex: "\\nabla_{\\boldsymbol\\theta}\\log\\pi_{\\boldsymbol\\theta}(a\\mid s)", key: "score", color: P.teal, bg: P.tealPale, w: 186 },
              { tex: "\\cdot", w: 22 },
              { tex: "\\hat{A}_t^{\\mathrm{GAE}(\\gamma,\\lambda)}", key: "gae", color: P.gold, bg: P.goldPale, w: 116 },
              { tex: "\\Big],\\quad", w: 54 },
              { tex: "\\hat{A}_t^{\\mathrm{GAE}} = \\sum_{l=0}^{\\infty}(\\gamma\\lambda)^l\\delta_{t+l}^V", key: "weights", color: P.purple, bg: P.purplePale, w: 256 }
            ]
          });
        }
      },


      CH11_BEAT4_TD3_SAC,

      /* ====================================================================
         节拍 5（自测）：第 11 章随堂数学自测（完整离线 KaTeX 排版，4 题）
         ==================================================================== */
      {
        tag: "自测",
        shortTitle: "随堂数学自测",
        title: "第 11 章随堂数学自测：基线、PPO 裁剪与 TD3 / SAC",
        core: "检验状态基线零偏条件、PPO 裁剪行为、数值计算及 TD3 截断双 $Q$ 机制",
        caption: "完成本组 $4$ 道随堂数学自测题，巩固状态基线零偏定理、PPO 悲观下界门控机制及连续控制 TD3 抑高估原理。",
        duration: 4,
        render(g, progress, params, S) {
          const P = S.P;
          const cards = [
            {
              x: 56, y: 170, w: 726, h: 304, title: "一、得分函数与状态基线", accent: P.brand, bg: P.pale,
              lines: [
                "零偏恒等式：$\\mathbb{E}_{a\\sim\\pi}[b(s)\\nabla_{\\boldsymbol\\theta}\\log\\pi_{\\boldsymbol\\theta}(a\\mid s)] = \\mathbf{0}$",
                "总方差沿二次抛物线在 $b^\\star(s) = \\frac{\\mathbb{E}[G\\|\\mathbf{s}\\|^2]}{\\mathbb{E}[\\|\\mathbf{s}\\|^2]} \\approx V_\\pi(s)$ 处最小",
                "基线只能依赖状态 $s$；若依赖动作 $a$ 则破坏无偏性"
              ]
            },
            {
              x: 818, y: 170, w: 726, h: 304, title: "二、PPO 裁剪与悲观下界", accent: P.teal, bg: P.tealPale,
              lines: [
                "$L^{\\mathrm{CLIP}}(\\theta) = \\mathbb{E}_t\\big[\\min\\big(r_t\\hat{A}_t,\\;\\mathrm{clip}(r_t, 1-\\varepsilon, 1+\\varepsilon)\\hat{A}_t\\big)\\big]$",
                "有利越界（$\\hat{A}>0$ 且 $r>1+\\varepsilon$，或 $\\hat{A}<0$ 且 $r<1-\\varepsilon$）截断梯度为 $0$",
                "不利偏离侧由 $\\min$ 保留未裁剪斜率，强力纠偏并抑制 $D_{\\mathrm{KL}}$ 漂移"
              ]
            },
            {
              x: 56, y: 500, w: 726, h: 304, title: "三、策略梯度定理与 $\\mathrm{GAE}(\\lambda)$", accent: P.gold, bg: P.goldPale,
              lines: [
                "$\\nabla_{\\boldsymbol\\theta} p(s'\\mid s,a) = 0$ 使未知环境转移在梯度中完全消去",
                "$\\hat{A}_t^{\\mathrm{GAE}(\\gamma,\\lambda)} = \\sum_{l=0}^{\\infty}(\\gamma\\lambda)^l\\delta_{t+l}^V$ 连续桥接单步 TD 与 MC",
                "评论者误差 $e_V$ 越大，最优 $\\lambda^\\star$ 越靠近 $1$ 以减少自举偏差"
              ]
            },
            {
              x: 818, y: 500, w: 726, h: 304, title: "四、连续控制：$\\mathrm{TD3}$ 与 $\\mathrm{SAC}$", accent: P.purple, bg: P.purplePale,
              lines: [
                "$\\mathrm{TD3}$ 借截断双评论者 $\\min(Q_{\\phi'_1},Q_{\\phi'_2})$ 与目标平滑 $\\tilde{a}'=\\mu_{\\theta'}(s')+\\mathrm{clip}(\\epsilon,-c,c)$ 抑制高估",
                "延迟行动者更新等待评论者趋稳后再改写确定性策略 $\\mu_\\theta$",
                "$\\mathrm{SAC}$ 引入最大熵项 $-\\alpha\\ln\\pi_\\theta(a'\\mid s')$ 与重参数化采样，跨越双峰低谷"
              ]
            }
          ];
          cards.forEach(c => {
            g.appendChild(S.el("rect", {
              x: c.x, y: c.y, width: c.w, height: c.h, rx: 12,
              fill: c.bg, stroke: c.accent, "stroke-opacity": 0.35, "stroke-width": 1.4
            }));
            g.appendChild(S.el("rect", { x: c.x, y: c.y, width: c.w, height: 8, rx: 4, fill: c.accent }));
            S.richText(g, {
              x: c.x + 22, y: c.y + 22, w: c.w - 44, h: 32,
              text: c.title, fontSize: 18.5, weight: 800, color: P.navy
            });
            c.lines.forEach((ln, li) => {
              S.richText(g, {
                x: c.x + 24, y: c.y + 72 + li * 70, w: c.w - 48, h: 62,
                text: ln, fontSize: 15.2, weight: 600, color: P.ink, lineHeight: 1.44
              });
            });
          });
        },
        questions: [
          {
            type: "choice",
            prompt: "1. 在策略梯度估计器 $\\mathbb{E}\\big[\\nabla_{\\boldsymbol\\theta}\\log\\pi_{\\boldsymbol\\theta}(a\\mid s)\\,(G_t - b(s))\\big]$ 中，为什么基线 $b(s)$ 可以依赖当前状态 $s$，但不能依赖当前动作 $a$？",
            options: [
              "仅当 $b(s)$ 与当前动作 $a$ 无关时才可提出对 $a$ 的求和号，使 $\\sum_a \\pi_{\\boldsymbol\\theta}(a\\mid s)\\nabla_{\\boldsymbol\\theta}\\log\\pi_{\\boldsymbol\\theta}(a\\mid s) = \\nabla_{\\boldsymbol\\theta} 1 = \\mathbf{0}$ 严格保持零偏",
              "因为依赖动作 $a$ 会使策略网络参数 $\\boldsymbol\\theta$ 无法进行反向传播",
              "因为依赖动作 $a$ 会破坏折扣率 $\\gamma \\in [0, 1)$ 的有界性条件",
              "因为状态基线在所有策略下都能让梯度估计方差严格降为 $0$"
            ],
            answer: 0,
            explain: "当基线仅依赖状态 $s$ 时，$\\mathbb{E}_{a\\sim\\pi}[b(s)\\nabla_{\\boldsymbol\\theta}\\log\\pi_{\\boldsymbol\\theta}(a\\mid s)] = b(s)\\nabla_{\\boldsymbol\\theta}\\sum_a \\pi_{\\boldsymbol\\theta}(a\\mid s) = \\mathbf{0}$，梯度期望严格不变；若 $b(s,a)$ 依赖动作 $a$，则无法提出求和号，一般会引入非零偏差。"
          },
          {
            type: "choice",
            prompt: "2. 在 PPO 裁剪替代目标 $L^{\\mathrm{CLIP}}(\\theta)$ 中，当某样本优势 $\\hat{A}_t < 0$ 且当前概率比 $r_t(\\theta) < 1 - \\varepsilon$ 时，目标函数与局部梯度 $\\frac{\\partial L^{\\mathrm{CLIP}}}{\\partial r_t}$ 的表现如何？",
            options: [
              "$\\min$ 保留未裁剪项 $r_t\\hat{A}_t$ 与斜率 $\\hat{A}_t$，继续把该动作概率大幅压向 $0$",
              "$\\min$ 选中裁剪常数 $(1 - \\varepsilon)\\hat{A}_t$，进入零梯度平坦区（$\\frac{\\partial L^{\\mathrm{CLIP}}}{\\partial r_t} = 0$），阻止单次更新把该动作概率压得过低",
              "目标值趋于正无穷并引发梯度爆炸",
              "自动切换为正梯度以立即抬高该动作的概率"
            ],
            answer: 1,
            explain: "当 $\\hat{A}_t < 0$ 且 $r_t < 1 - \\varepsilon$ 时，因乘以负数不等号翻转，有 $r_t\\hat{A}_t > (1 - \\varepsilon)\\hat{A}_t$；故 $\\min$ 选中与 $\\theta$ 无关的常数 $(1 - \\varepsilon)\\hat{A}_t$，局部梯度 $\\frac{\\partial L^{\\mathrm{CLIP}}}{\\partial r_t} = 0$，避免策略步幅过大。"
          },
          {
            type: "number",
            prompt: "3. 设 PPO 裁剪半径 $\\varepsilon = 0.20$，某样本优势估计 $\\hat{A}_t = 1.50$，当前概率比 $r_t(\\theta) = 1.45$。计算该样本的 $L^{\\mathrm{CLIP}} = \\min\\big(r_t\\hat{A}_t,\\; \\mathrm{clip}(r_t, 1 - \\varepsilon, 1 + \\varepsilon)\\hat{A}_t\\big)$ 精确数值。",
            answer: 1.80,
            tol: 0.02,
            explain: "未裁剪项 $r_t\\hat{A}_t = 1.45 \\times 1.50 = 2.175$；裁剪后比率 $\\mathrm{clip}(1.45, 0.80, 1.20) = 1.20$，对应裁剪项 $1.20 \\times 1.50 = 1.80$；取两者较小值（悲观下界）得 $L^{\\mathrm{CLIP}} = 1.80$。"
          },
          {
            type: "choice",
            prompt: "4. $\\mathrm{TD3}$ 算法引入截断双评论者 $\\min_{i=1,2} Q_{\\phi'_i}(s', \\tilde{a}')$ 与目标策略平滑 $\\tilde{a}' = \\mu_{\\theta'}(s') + \\mathrm{clip}(\\epsilon, -c, c)$ 的核心作用分别是什么？",
            options: [
              "增大动作采样方差以替代最大熵奖励项，使确定性策略自动跨越多峰势垒",
              "分别用悲观下界抵消连续最大化导致的系统性正向高估偏差，并用邻域噪声平均抹平评论者误差中的狭窄伪峰",
              "取消经验回放缓冲区并使目标网络不再需要折扣率 $\\gamma$",
              "将状态基线从策略梯度中移除以加速单评论者振荡"
            ],
            answer: 1,
            explain: "由连续域 Jensen 不等式 $\\mathbb{E}[\\max_a \\widehat{Q}(s,a)] \\ge \\max_a \\mathbb{E}[\\widehat{Q}(s,a)]$，单评论者目标易将偶然正向噪声经自举放大；双网取小抑制孤立高估，目标平滑对邻域取平均削平窄伪峰，延迟更新待评论者趋稳后再改策略。"
          }
        ]
      }
    ]
  });
})();
