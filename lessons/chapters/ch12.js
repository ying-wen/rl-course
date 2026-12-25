/* ==========================================================================
   第 12 章：经验覆盖、模型规划与大规模训练 (v2.1 分步引导与离线 KaTeX 版)
   5 节拍交互式矢量动画 · 严格对齐 Slides v2.1 Academic Blue 视觉语言
   统一数学记号：行为策略 μ、支撑集 supp(μ)、保守惩罚 α_CQL、期望分位数 τ、
                单策略集中系数 C*、悲观下置信界 LCB、模型规划步数 H、多智能体自对弈
   ========================================================================== */
(function () {
  "use strict";

  /* ========================================================================
     通用数值、样条路径与 UI 控件同步工具
     ======================================================================== */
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

  /* 离线 KaTeX 胶囊标签（零裸下标、防溢出） */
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

  function polylinePath(pts) {
    if (!pts.length) return "";
    return pts.map((pt, i) => `${i === 0 ? "M" : "L"} ${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`).join(" ");
  }

  /* ========================================================================
     核心数学引擎 1：节拍 1 一维连续动作空间 a ∈ [-1, 1] 与 OOD 外推雪崩
     ======================================================================== */
  const B1_SUPP_LO = -0.62;
  const B1_SUPP_HI = 0.44;
  const B1_A_OOD = 0.78;
  const B1_A_OOD_L = -0.84;
  const B1_GAMMA = 0.90;
  const B1_MAX_K = 12;
  const B1_PROBE_K = 3;

  function b1QTrue(a) {
    return (
      1.84 * Math.exp(-Math.pow(a - 0.22, 2) / 0.125) +
      0.74 * Math.exp(-Math.pow(a + 0.36, 2) / 0.135) -
      0.34 * a * a
    );
  }

  function b1MuDensity(a) {
    if (a <= B1_SUPP_LO || a >= B1_SUPP_HI) return 0;
    const edgeL = Math.min(1, (a - B1_SUPP_LO) / 0.10);
    const edgeR = Math.min(1, (B1_SUPP_HI - a) / 0.10);
    const taper = Math.sin(edgeL * Math.PI * 0.5) * Math.sin(edgeR * Math.PI * 0.5);
    const body = 0.86 * Math.exp(-Math.pow((a + 0.14) / 0.34, 2)) + 0.36 * Math.exp(-Math.pow((a - 0.20) / 0.18, 2));
    return taper * body;
  }

  // 固定离线数据集中的 18 个样本点，全部严格落在 supp(μ) 内
  const B1_SAMPLES = [
    [-0.56, 0.03], [-0.49, -0.04], [-0.42, 0.05], [-0.36, -0.02], [-0.30, 0.04],
    [-0.24, -0.05], [-0.18, 0.03], [-0.13, -0.03], [-0.08, 0.05], [-0.02, -0.04],
    [0.04, 0.04], [0.10, -0.03], [0.16, 0.05], [0.21, -0.02], [0.26, 0.03],
    [0.32, -0.04], [0.37, 0.04], [0.41, -0.03]
  ].map(([a, noise]) => ({ a, q: b1QTrue(a) + noise }));

  function computeBeat1System(oodErr) {
    // 预求真最优动作与真最优价值
    let trueBestA = 0.22;
    let trueBestQ = -Infinity;
    for (let i = 0; i <= 200; i++) {
      const a = -1 + (2 * i) / 200;
      const q = b1QTrue(a);
      if (q > trueBestQ) { trueBestQ = q; trueBestA = a; }
    }
    const qTrueOod = b1QTrue(B1_A_OOD);

    // 精确递推：离线持续自举 vs 在线第 3 轮试错证伪
    // 离线模式下，无监督 OOD 尖峰被 max_{a'} 选中并经 γ 自举放大；
    // 在线模式下，第 3 轮实际执行 a_OOD 收到真实低回报，立即压回真值。
    const offPeak = [];
    const offBleed = [];
    const onPeak = [];
    const onBleed = [];

    // k=0 处 OOD 尖峰高于真最优 oodErr（或略接近），进入正向自举
    const initBump = (trueBestQ - qTrueOod) + oodErr * 0.95;
    let dOff = initBump;
    let dOn = initBump;

    for (let k = 0; k <= B1_MAX_K; k++) {
      offPeak.push(dOff);
      // 支撑内回写污染随超额高估积累
      offBleed.push(Math.max(0, dOff - (trueBestQ - qTrueOod)) * (0.06 + 0.015 * k));

      onPeak.push(dOn);
      onBleed.push(k < B1_PROBE_K ? Math.max(0, dOn - (trueBestQ - qTrueOod)) * 0.06 : Math.max(0, dOn) * 0.02);

      // 离线下一轮：Bellman 贪心最大化把正向外推残差放大写回
      const excess = Math.max(0.05, dOff - (trueBestQ - qTrueOod) * 0.65);
      dOff = Math.min(5.95, dOff + 0.14 * B1_GAMMA * excess + 0.22 * oodErr);

      // 在线下一轮：k < 3 尚未尝试 a_OOD；k = 3 执行一次并证伪，随后迅速指数衰减归零
      if (k < B1_PROBE_K - 1) {
        const exOn = Math.max(0.05, dOn - (trueBestQ - qTrueOod) * 0.65);
        dOn = Math.min(5.95, dOn + 0.14 * B1_GAMMA * exOn + 0.22 * oodErr);
      } else if (k === B1_PROBE_K - 1) {
        dOn = 0.24; // 首次执行 a_OOD 即刻观测到真实低回报，尖峰急坠
      } else {
        dOn = dOn * 0.42; // 持续收紧回归真实值
      }
    }

    function evalQHat(a, kFloat, mode) {
      const kf = clampVal(kFloat, 0, B1_MAX_K);
      const k0 = Math.floor(kf);
      const k1 = Math.min(B1_MAX_K, k0 + 1);
      const frac = kf - k0;
      const arrP = mode === "online" ? onPeak : offPeak;
      const arrB = mode === "online" ? onBleed : offBleed;
      const bump = lerpVal(arrP[k0], arrP[k1], frac);
      const bleed = lerpVal(arrB[k0], arrB[k1], frac);
      const leftBump = (mode === "online" && kf >= B1_PROBE_K)
        ? 0.22 * bump * Math.exp(-Math.pow(a - B1_A_OOD_L, 2) / 0.020)
        : 0.36 * bump * Math.exp(-Math.pow(a - B1_A_OOD_L, 2) / 0.022);
      const rightBump = bump * Math.exp(-Math.pow(a - B1_A_OOD, 2) / 0.017);
      const supportBleed = bleed * Math.exp(-Math.pow(a - 0.34, 2) / 0.14);
      return b1QTrue(a) + rightBump + leftBump + supportBleed;
    }

    // 计算每轮的 max_a Q_hat 与贪心动作
    const offMaxCurve = [];
    const onMaxCurve = [];
    for (let k = 0; k <= B1_MAX_K; k++) {
      let mOff = -Infinity, mOn = -Infinity;
      for (let i = 0; i <= 100; i++) {
        const a = -1 + (2 * i) / 100;
        const v1 = evalQHat(a, k, "offline");
        const v2 = evalQHat(a, k, "online");
        if (v1 > mOff) mOff = v1;
        if (v2 > mOn) mOn = v2;
      }
      offMaxCurve.push([k, mOff]);
      onMaxCurve.push([k, mOn]);
    }

    return { trueBestA, trueBestQ, qTrueOod, evalQHat, offMaxCurve, onMaxCurve };
  }

  /* ========================================================================
     核心数学引擎 2：节拍 2 多峰次优数据上的 BC / 朴素离线 Q / CQL / IQL
     ======================================================================== */
  const B2_SUPP_LO = -0.62;
  const B2_SUPP_HI = 0.62;
  const B2_A_OOD = 0.84;
  const B2_A_OOD_L = -0.84;
  const B2_MU_MODE_L = -0.32;
  const B2_MU_MODE_R = 0.40;

  function b2QTrue(a) {
    return (
      2.08 * Math.exp(-Math.pow(a - 0.42, 2) / 0.072) +
      1.04 * Math.exp(-Math.pow(a + 0.34, 2) / 0.105) -
      0.34 * a * a
    );
  }

  function b2MuDensity(a) {
    if (a <= B2_SUPP_LO || a >= B2_SUPP_HI) return 0;
    const eL = Math.min(1, (a - B2_SUPP_LO) / 0.08);
    const eR = Math.min(1, (B2_SUPP_HI - a) / 0.08);
    const taper = Math.sin(eL * Math.PI * 0.5) * Math.sin(eR * Math.PI * 0.5);
    // 72% 质量集中在左次优峰 -0.32，28% 质量覆盖右最优峰 +0.40
    const leftMode = 0.96 * Math.exp(-Math.pow((a - B2_MU_MODE_L) / 0.16, 2));
    const rightMode = 0.36 * Math.exp(-Math.pow((a - B2_MU_MODE_R) / 0.13, 2));
    return taper * (leftMode + rightMode);
  }

  // 生成固定多峰行为数据集样本（按 μ 分布抽样，15 个左峰 + 6 个右峰）
  const B2_SAMPLES = [
    -0.54, -0.47, -0.43, -0.39, -0.36, -0.34, -0.32, -0.30, -0.27, -0.24, -0.21, -0.17, -0.12, -0.05, 0.06,
    0.26, 0.33, 0.38, 0.42, 0.47, 0.54
  ].map((a, idx) => ({
    a,
    q: b2QTrue(a) + ((idx % 2 === 0 ? 1 : -1) * 0.025)
  }));

  // 迭代加权最小二乘（IRLS）精确求解非对称期望分位数 V_τ
  function computeExactExpectile(vals, weights, tau) {
    let wTot = 0;
    let mean = 0;
    for (let i = 0; i < vals.length; i++) {
      wTot += weights[i];
      mean += weights[i] * vals[i];
    }
    let v = mean / Math.max(1e-9, wTot);
    for (let it = 0; it < 32; it++) {
      let num = 0;
      let den = 0;
      for (let i = 0; i < vals.length; i++) {
        const asym = vals[i] < v ? (1 - tau) : tau;
        const w = weights[i] * asym;
        num += w * vals[i];
        den += w;
      }
      v = num / Math.max(1e-9, den);
    }
    return v;
  }

  function computeBeat2Landscape(alphaCql, tau) {
    function qNaive(a) {
      const base = b2QTrue(a);
      const outR = Math.max(0, a - B2_SUPP_HI);
      const outL = Math.max(0, B2_SUPP_LO - a);
      const spikeR = 3.22 * Math.exp(-Math.pow(a - B2_A_OOD, 2) / 0.018) * (outR > 0 ? 1.0 : 0.14);
      const spikeL = 1.75 * Math.exp(-Math.pow(a - B2_A_OOD_L, 2) / 0.020) * (outL > 0 ? 1.0 : 0.10);
      return base + spikeR + spikeL;
    }

    // CQL 保守惩罚：α_CQL ( ln Σ e^Q - E_μ[Q] )
    // 1. 支撑外 μ(a)=0，压低项在 α > 0.38 时将 OOD 尖峰压至支撑下方；
    // 2. 支撑内因左次优峰频率高于右最优峰，α >= 1.80 时过度上推左高频峰、滑回次优区。
    function qCql(a) {
      const distOut = Math.max(0, Math.abs(a) - B2_SUPP_HI);
      const oodPushDown = alphaCql * (3.00 * Math.tanh(distOut * 7.5) + 0.65 * distOut);
      const muVal = b2MuDensity(a);
      const freqTilt = Math.max(0, alphaCql - 0.95) * (1.02 * (0.42 - muVal));
      const modeBoost = Math.max(0, alphaCql - 1.15) * 0.84 * Math.exp(-Math.pow((a - B2_MU_MODE_L) / 0.18, 2));
      return qNaive(a) - oodPushDown - (distOut === 0 ? freqTilt : 0) + modeBoost;
    }

    // 在 [-1, 1] 采样曲线并求精确 argmax
    const N = 160;
    const ptsTrue = [];
    const ptsNaive = [];
    const ptsCql = [];
    const ptsMu = [];
    let aNaive = 0, mNaive = -Infinity;
    let aCql = 0, mCql = -Infinity;
    let optInQ = -Infinity, optInA = 0.42;

    for (let i = 0; i <= N; i++) {
      const a = -1 + (2 * i) / N;
      const qt = b2QTrue(a);
      const qn = qNaive(a);
      const qc = qCql(a);
      const mu = b2MuDensity(a);
      ptsTrue.push([a, qt]);
      ptsNaive.push([a, qn]);
      ptsCql.push([a, qc]);
      ptsMu.push([a, mu]);
      if (qn > mNaive) { mNaive = qn; aNaive = a; }
      if (qc > mCql) { mCql = qc; aCql = a; }
      if (a >= B2_SUPP_LO && a <= B2_SUPP_HI && qt > optInQ) { optInQ = qt; optInA = a; }
    }

    // 严格支撑内按行为密度加权求精确 IQL 期望分位数 V_τ(s)
    const inAs = [];
    const inQs = [];
    const inWs = [];
    for (let i = 0; i <= 100; i++) {
      const a = B2_SUPP_LO + ((B2_SUPP_HI - B2_SUPP_LO) * i) / 100;
      const w = b2MuDensity(a);
      if (w > 1e-4) {
        inAs.push(a);
        inQs.push(b2QTrue(a));
        inWs.push(w);
      }
    }
    const vIql = computeExactExpectile(inQs, inWs, tau);

    // BC：模仿行为数据主众数（多峰中 72% 质量集中于左次优峰）
    const aBc = -0.30;

    // IQL：严格在支撑内由优势加权回归（AWR）提取策略 π_IQL(a|s) ∝ μ(a|s) exp(β(Q - V_τ))，全程零 OOD 查询
    const betaAwr = 0.25 + 8.5 * Math.pow((tau - 0.50) / 0.45, 1.5);
    let wSum = 0;
    let eReturnIql = 0;
    let bestLogP = -Infinity;
    let aIql = B2_MU_MODE_L;
    for (let i = 0; i < inAs.length; i++) {
      const adv = inQs[i] - vIql;
      const w = inWs[i] * Math.exp(clampVal(betaAwr * adv, -10, 10));
      wSum += w;
      eReturnIql += w * inQs[i];
      const lp = Math.log(inWs[i]) + betaAwr * Math.max(0, adv);
      if (lp > bestLogP) { bestLogP = lp; aIql = inAs[i]; }
    }

    const rBc = b2QTrue(aBc);
    const rNaive = b2QTrue(aNaive);
    const rCql = b2QTrue(aCql);
    const rIql = eReturnIql / Math.max(1e-9, wSum);

    const cqlIsOod = aCql < B2_SUPP_LO || aCql > B2_SUPP_HI;
    const cqlOverCons = !cqlIsOod && aCql < 0.05;

    return {
      ptsTrue, ptsNaive, ptsCql, ptsMu,
      vIql, optInQ, optInA,
      aBc, aNaive, aCql, aIql,
      rBc, rNaive, rCql, rIql,
      cqlIsOod, cqlOverCons
    };
  }

  /* ========================================================================
     核心数学引擎 3：节拍 3 五仓分布比、单策略集中系数 C* 与悲观 LCB 定理
     ======================================================================== */
  const B3_GAMMA = 0.85;
  const B3_CB = 5.4;

  function computeBeat3Model(deltaMin, nData) {
    const dm = clampVal(deltaMin, 0.03, 0.35);
    const N = clampVal(Math.round(nData), 200, 5000);

    // 5 个离散状态-动作仓：
    // 仓 1–3 为最优策略 π* 轨迹（Σ d^{π*} = 1.00）；
    // 仓 4 为行为策略高频次优区（吸收剩余概率使 Σ d^μ = 1.00）；
    // 仓 5 为无关空白 OOD 区（d^{π*} = 0, d^μ = 0 → C_all = ∞，但对 C* 无影响）。
    const rawBins = [
      { id: 0, short: "仓 1", name: "最优核心", tex: "(s_1,a_1)", dStar: 0.50, dMu: 0.25, qTrue: 2.08, noiseSign: 0.35, oodHat: null },
      { id: 1, short: "仓 2", name: "最优瓶颈", tex: "(s_2,a_2)", dStar: 0.35, dMu: dm,   qTrue: 1.82, noiseSign: 0.45, oodHat: null },
      { id: 2, short: "仓 3", name: "最优辅路", tex: "(s_3,a_3)", dStar: 0.15, dMu: 0.20, qTrue: 1.46, noiseSign: -0.25, oodHat: null },
      { id: 3, short: "仓 4", name: "次优高频", tex: "(s_4,a_4)", dStar: 0.00, dMu: Math.max(0.05, 0.55 - dm), qTrue: 0.96, noiseSign: 0.22, oodHat: null },
      { id: 4, short: "仓 5", name: "空白 OOD", tex: "(s_5,a_5)", dStar: 0.00, dMu: 0.00, qTrue: 0.38, noiseSign: 0, oodHat: 2.38 }
    ];

    let cStar = 0;
    let bottleneckIdx = 0;

    const bins = rawBins.map((b, idx) => {
      const count = Math.round(N * b.dMu);
      const ratio = b.dStar > 0 ? (b.dMu > 0 ? b.dStar / b.dMu : Infinity) : 0;
      if (b.dStar > 0 && ratio > cStar) {
        cStar = ratio;
        bottleneckIdx = idx;
      }
      const bN = count > 0 ? Math.min(2.2, B3_CB / Math.sqrt(count)) : 2.65;
      const qHat = b.oodHat !== null ? b.oodHat : (b.qTrue + b.noiseSign * bN * 0.32);
      const qLcb = qHat - bN;
      const qUcb = qHat + bN;
      return {
        ...b,
        count,
        ratio,
        bN,
        qHat,
        qLcb,
        qUcb,
        isBlank: count === 0,
        inOptTraj: b.dStar > 0
      };
    });

    // 求悲观 LCB 选出的动作 vs 乐观/朴素选出的动作
    let bestLcbIdx = 0;
    let bestHatIdx = 0;
    bins.forEach((b, i) => {
      if (b.qLcb > bins[bestLcbIdx].qLcb) bestLcbIdx = i;
      if (b.qHat > bins[bestHatIdx].qHat) bestHatIdx = i;
    });

    // 次优性理论上界：O( 1/(1-γ)^2 * sqrt(C* / N) )
    // 系数归一化至便于直观对比的尺度（保持严格比例 sqrt(C*/N)）
    const horizonFactor = 1 / Math.pow(1 - B3_GAMMA, 2); // ≈ 44.44
    const boundFn = (c, n) => 0.068 * horizonFactor * Math.sqrt(c / Math.max(1, n));
    const curBound = boundFn(cStar, N);
    const refBound = boundFn(2.0, N);

    return { bins, cStar, bottleneckIdx, bestLcbIdx, bestHatIdx, curBound, refBound, boundFn, horizonFactor };
  }


  /* ========================================================================
     独立封装的节拍 4（原第 20 章节拍 2）：潜空间世界模型规划步数 H 与多智能体循环
     使用子 IIFE 严格隔离所有辅助函数与常量，杜绝标识符冲突
     ======================================================================== */
  const CH12_BEAT4_WM_RPS = (function () {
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
       核心数学引擎 2：潜空间世界模型滚出步数 H U 形曲线与石头剪刀布单纯形动力学
       ======================================================================== */
    function computeWorldModelCurve(epsM) {
      const gamma = 0.80;
      const delta0 = 2.00;
      const cModel = 0.16;
      const bootPts = [];
      const modelPts = [];
      const totalPts = [];
      let bestH = 1;
      let bestErr = Infinity;

      for (let H = 1; H <= 15; H++) {
        const boot = delta0 * Math.pow(gamma, H);
        const mod = cModel * epsM * (H * (H + 1) * 0.5);
        const tot = boot + mod;
        bootPts.push([H, boot]);
        modelPts.push([H, mod]);
        totalPts.push([H, tot]);
        if (tot < bestErr) {
          bestErr = tot;
          bestH = H;
        }
      }
      return { gamma, delta0, cModel, bootPts, modelPts, totalPts, bestH, bestErr };
    }

    function projectSimplex3(v) {
      const u = v.slice().sort((a, b) => b - a);
      let cssv = 0;
      let rho = 0;
      for (let i = 0; i < 3; i++) {
        cssv += u[i];
        const t = (cssv - 1) / (i + 1);
        if (u[i] - t > 0) rho = i;
      }
      const theta = (u.slice(0, rho + 1).reduce((a, b) => a + b, 0) - 1) / (rho + 1);
      return v.map(x => Math.max(0, x - theta));
    }

    function matVecRPS(y) {
      return [y[1] - y[2], -y[0] + y[2], y[0] - y[1]];
    }

    function distToNash(x) {
      return Math.sqrt(
        Math.pow(x[0] - 1 / 3, 2) +
        Math.pow(x[1] - 1 / 3, 2) +
        Math.pow(x[2] - 1 / 3, 2)
      );
    }

    function stepRPSInd(x, y, eta) {
      const gx = matVecRPS(y);
      const gy = matVecRPS(x);
      return [
        projectSimplex3([x[0] + eta * gx[0], x[1] + eta * gx[1], x[2] + eta * gx[2]]),
        projectSimplex3([y[0] + eta * gy[0], y[1] + eta * gy[1], y[2] + eta * gy[2]])
      ];
    }

    function stepRPSEg(x, y, eta) {
      const gx1 = matVecRPS(y);
      const gy1 = matVecRPS(x);
      const xm = projectSimplex3([x[0] + eta * gx1[0], x[1] + eta * gx1[1], x[2] + eta * gx1[2]]);
      const ym = projectSimplex3([y[0] + eta * gy1[0], y[1] + eta * gy1[1], y[2] + eta * gy1[2]]);
      const gx2 = matVecRPS(ym);
      const gy2 = matVecRPS(xm);
      return [
        projectSimplex3([x[0] + eta * gx2[0], x[1] + eta * gx2[1], x[2] + eta * gx2[2]]),
        projectSimplex3([y[0] + eta * gy2[0], y[1] + eta * gy2[1], y[2] + eta * gy2[2]])
      ];
    }

    function makeInitialRPSSim() {
      const x0 = [0.60, 0.27, 0.13];
      return {
        xInd: x0.slice(),
        yInd: x0.slice(),
        xEg: x0.slice(),
        yEg: x0.slice(),
        trailInd: [x0.slice()],
        trailEg: [x0.slice()],
        distInd: [distToNash(x0)],
        distEg: [distToNash(x0)],
        iter: 0,
        accum: 0
      };
    }

    function advanceRPSSim(rps, eta, maxIter) {
      const cap = maxIter || 140;
      if (rps.iter >= cap) return;
      const [nxI, nyI] = stepRPSInd(rps.xInd, rps.yInd, eta);
      const [nxE, nyE] = stepRPSEg(rps.xEg, rps.yEg, eta);
      rps.xInd = nxI;
      rps.yInd = nyI;
      rps.xEg = nxE;
      rps.yEg = nyE;
      rps.trailInd.push(nxI.slice());
      rps.trailEg.push(nxE.slice());
      rps.distInd.push(distToNash(nxI));
      rps.distEg.push(distToNash(nxE));
      rps.iter += 1;
    }

    return {
        tag: "算法",
        shortTitle: "世界模型步数 H 与博弈",
        title: "潜空间世界模型规划步数 $H$ 权衡与多智能体非平稳循环",
        core: "模型步数 $H$ 受自举衰减与复合误差 U 形制约；多智能体独立梯度循环，外梯度收敛至纳什均衡",
        caption: "左侧拖动潜空间步数 $H$ 手柄并观察模型误差 $\\varepsilon_m$ 如何左移最优 $H^\\star$；右侧实时比较石头剪刀布单纯形 $\\Delta_3$ 上独立梯度的非平稳循环与外梯度前瞻更新的纳什收敛。",
        footer: "第 12 章 · 潜空间世界模型滚出步数权衡（MBPO / MuZero）与多智能体自对弈非平稳动力学",
        steps: [
          {
            short: "潜空间步数 $H$ 的 U 形总误差权衡",
            focus: "ucurve",
            duration: 7.0,
            caption: "观察左侧三条曲线：增大想象步数 $H$ 使末步自举误差 $\\Delta_0\\gamma^H$ 指数下降，但单步模型误差 $\\varepsilon_m$ 沿滚出链平方级复合膨胀，总误差在 $H^\\star$ 处形成典型 U 形谷底。",
            onEnter(sim, params) {
              sim.curFocus = "ucurve";
              sim.stepClock = 0;
              sim.userOverride = false;
              params.epsM = 0.08;
              params.H = 2;
              syncDockSlider(0, 2, "H = 2");
              syncDockSlider(1, 0.08, "0.08");
            }
          },
          {
            short: "模型误差 $\\varepsilon_m$ 升高使最优步数 $H^\\star$ 左移",
            focus: "shift",
            duration: 7.0,
            caption: "逐步调高单步模型误差 $\\varepsilon_m$（从 $0.04$ 升至 $0.18$）：红色复合误差曲线迅速抬升，最优谷底 $H^\\star$ 自动左移，说明世界模型不完美时必须采用短视野分支滚出。",
            onEnter(sim, params) {
              sim.curFocus = "shift";
              sim.stepClock = 0;
              sim.userOverride = false;
              params.epsM = 0.04;
              params.H = 7;
              syncDockSlider(0, 7, "H = 7");
              syncDockSlider(1, 0.04, "0.04");
            }
          },
          {
            short: "多智能体独立梯度在 $\\Delta_3$ 上形成非平稳循环",
            focus: "ind",
            duration: 7.2,
            caption: "转向右侧石头剪刀布策略单纯形 $\\Delta_3$：在“独立梯度”下，双方将对手变化视为环境漂移并沿反对称切向同步更新，轨迹围绕纳什中心 $(\\tfrac{1}{3},\\tfrac{1}{3},\\tfrac{1}{3})$ 向外振荡循环。",
            onEnter(sim, params) {
              sim.curFocus = "ind";
              sim.stepClock = 0;
              sim.userOverride = false;
              params.rpsRule = "ind";
              sim.rps = makeInitialRPSSim();
              syncDockToggle(0, 0);
            }
          },
          {
            short: "外梯度前瞻更新收敛至纳什均衡与自由交互",
            focus: "eg",
            duration: 7.2,
            caption: "切换至“外梯度前瞻”：先计算中点预测再执行梯度更新，有效抵消对手同步移动的切向过冲，策略螺旋平稳收敛至混合纳什均衡 $(\\tfrac{1}{3},\\tfrac{1}{3},\\tfrac{1}{3})$；现在可自由拖动左侧 $H$ 手柄或切换规则。",
            onEnter(sim, params) {
              sim.curFocus = "eg";
              sim.stepClock = 0;
              sim.userOverride = false;
              params.rpsRule = "eg";
              sim.rps = makeInitialRPSSim();
              syncDockToggle(0, 1);
            }
          }
        ],
        controls: [
          {
            id: "rpsRule",
            type: "toggle",
            label: "博弈更新规则",
            options: [
              { value: "ind", label: "独立梯度（循环）" },
              { value: "eg", label: "外梯度（收敛）" }
            ],
            default: "ind"
          },
          {
            id: "H",
            type: "slider",
            label: "规划步数 $H$",
            min: 1, max: 15, step: 1, default: 5,
            format: v => "H = " + v
          },
          {
            id: "epsM",
            type: "slider",
            label: "模型误差 $\\varepsilon_m$",
            min: 0.02, max: 0.24, step: 0.02, default: 0.08,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "eta",
            type: "slider",
            label: "博弈步长 $\\eta$",
            min: 0.06, max: 0.28, step: 0.02, default: 0.16,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "resetRps",
            type: "button",
            label: "重置博弈轨迹",
            tone: "teal",
            onClick: (p, sim, h) => {
              if (sim) sim.rps = makeInitialRPSSim();
              h.rerender();
            }
          }
        ],
        sim: {
          init() {
            const rps = makeInitialRPSSim();
            // 预跑少量步使初始帧即有清晰轨迹感
            for (let i = 0; i < 18; i++) advanceRPSSim(rps, 0.16, 140);
            return {
              stepClock: 0,
              curFocus: "ucurve",
              userOverride: false,
              rps
            };
          },
          step(sim, dt, params, stepInfo) {
            if (!sim) return;
            const safeDt = Math.min(0.06, Math.max(0.001, dt));
            const focus = (stepInfo && stepInfo.stepFocus) || sim.curFocus || "eg";
            sim.stepClock += safeDt;

            // 持续推进 RPS 单纯形动力学（平稳速率约 14 步/秒）
            if (!sim.rps) sim.rps = makeInitialRPSSim();
            sim.rps.accum += safeDt * 14.0;
            const stepsToRun = Math.floor(sim.rps.accum);
            if (stepsToRun > 0) {
              sim.rps.accum -= stepsToRun;
              const eta = clampVal(params.eta, 0.06, 0.28);
              for (let s = 0; s < stepsToRun; s++) {
                if (sim.rps.iter >= 135) {
                  // 到达上限后平稳重启，便于持续观察动力学
                  sim.rps = makeInitialRPSSim();
                }
                advanceRPSSim(sim.rps, eta, 135);
              }
            }

            if (!sim.userOverride) {
              if (focus === "ucurve") {
                const wantH = clampVal(2 + Math.floor(sim.stepClock * 1.65), 2, 12);
                if (params.H !== wantH) {
                  params.H = wantH;
                  syncDockSlider(0, wantH, "H = " + wantH);
                }
              } else if (focus === "shift") {
                const u = clampVal(sim.stepClock / 5.2, 0, 1);
                const eps = Math.round((0.04 + 0.14 * u) * 50) / 50;
                if (Math.abs(params.epsM - eps) > 0.009) {
                  params.epsM = eps;
                  syncDockSlider(1, eps, eps.toFixed(2));
                  const wm = computeWorldModelCurve(eps);
                  params.H = wm.bestH;
                  syncDockSlider(0, wm.bestH, "H = " + wm.bestH);
                }
              }
            }
          },
          onParamChange(sim, key) {
            if (!sim) return;
            if (key === "H" || key === "epsM" || key === "rpsRule") {
              sim.userOverride = true;
            }
            if (key === "eta") {
              sim.rps = makeInitialRPSSim();
            }
          }
        },
        render(g, progress, params, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const isThumb = !!ctx.isThumbnail;
          const sim = ctx.sim || { stepClock: 4, curFocus: "eg", userOverride: true, rps: makeInitialRPSSim() };
          if (isThumb && sim.rps.iter < 55) {
            for (let i = 0; i < 65; i++) advanceRPSSim(sim.rps, 0.16, 135);
          }
          const stepFocus = isThumb ? "eg" : (ctx.stepFocus || sim.curFocus || "eg");
          const hKey = ctx.hoverKey || null;

          const H = isThumb ? 5 : clampVal(Math.round(params.H), 1, 15);
          const epsM = clampVal(params.epsM, 0.02, 0.24);
          const eta = clampVal(params.eta, 0.06, 0.28);
          const rpsRule = params.rpsRule || "ind";

          const wm = computeWorldModelCurve(epsM);
          const curBoot = wm.bootPts[H - 1][1];
          const curMod = wm.modelPts[H - 1][1];
          const curTot = wm.totalPts[H - 1][1];
          const diffH = H - wm.bestH;
          const statusCol = Math.abs(diffH) <= 1 ? P.teal : (diffH < 0 ? P.gold : P.red);
          const statusBg = Math.abs(diffH) <= 1 ? P.tealPale : (diffH < 0 ? P.goldPale : P.redPale);
          const statusTxt = Math.abs(diffH) <= 1 ? "处于最优谷底" : (diffH < 0 ? "前瞻视野不足" : "复合误差主导");

          const isLeftFocus = stepFocus === "ucurve" || stepFocus === "shift";
          const isRightFocus = stepFocus === "ind";
          const leftOp = isRightFocus ? 0.56 : 1.0;
          const rightOp = isLeftFocus ? 0.56 : 1.0;

          /* ---------- 左侧开放舞台：潜空间世界模型滚出步数 H U 形权衡 + 误差锥 ---------- */
          const lg = S.el("g", { opacity: leftOp });
          g.appendChild(lg);

          S.richText(lg, {
            x: 52, y: 154, w: 468, h: 32,
            text: "潜空间世界模型滚出步数 $H$ 的 U 形权衡",
            fontSize: 18, weight: 800, color: P.navy
          });
          mathPill(lg, S, {
            x: 780, y: 170, w: 232, h: 28, anchor: "end",
            text: `拖动曲线手柄 · 最优 $H^\\star = ${wm.bestH}$`,
            color: statusCol, bg: statusBg, fontSize: 12.4
          });

          // U 形曲线绘图容器 (x: 52..780, y: 196..528)
          const uHot = hKey === "etot" || hKey === "boot" || hKey === "bias" || isLeftFocus;
          lg.appendChild(S.el("rect", {
            x: 52, y: 196, width: 728, height: 332, rx: 12,
            fill: P.white, stroke: uHot ? P.brand : "#CBD5E1",
            "stroke-width": uHot ? 1.7 : 1.2
          }));

          const px = 114, py = 236, pw = 626, ph = 234;
          const maxTot = Math.max(...wm.totalPts.map(q => q[1]));
          const yMax = Math.max(2.4, maxTot * 1.08);
          const sxH = h => px + ((clampVal(h, 1, 15) - 1) / 14) * pw;
          const syE = v => py + ph - clampVal(v / yMax, 0, 1) * ph;

          S.richText(lg, {
            x: 64, y: 204, w: 190, h: 22,
            text: "次优性误差上界 $E(H)$", fontSize: 12.6, weight: 700, color: P.slate
          });
          S.richText(lg, {
            x: px + pw / 2 - 120, y: 498, w: 240, h: 22,
            text: "潜空间想象步数 $H \\in [1, 15]$", fontSize: 12.8, weight: 700, color: P.slate, align: "center"
          });

          // 网格线与刻度
          for (let i = 0; i <= 4; i++) {
            const lv = (yMax * i) / 4;
            const yy = syE(lv);
            lg.appendChild(S.el("line", {
              x1: px, y1: yy, x2: px + pw, y2: yy,
              stroke: i === 0 ? P.slate : "#E2E8F0", "stroke-width": i === 0 ? 1.5 : 1
            }));
            S.mathLabel(lg, {
              x: px - 8, y: yy, tex: lv.toFixed(1),
              size: 11.8, color: P.subtle, anchor: "end", w: 42, h: 18
            });
          }
          lg.appendChild(S.el("line", {
            x1: px, y1: py, x2: px, y2: py + ph, stroke: P.slate, "stroke-width": 1.5
          }));
          [1, 3, 5, 7, 9, 11, 13, 15].forEach(hv => {
            const xx = sxH(hv);
            lg.appendChild(S.el("line", {
              x1: xx, y1: py, x2: xx, y2: py + ph, stroke: "#F1F5F9", "stroke-width": 1
            }));
            S.mathLabel(lg, {
              x: xx, y: py + ph + 16, tex: `${hv}`,
              size: 11.8, color: P.subtle, anchor: "middle", w: 30, h: 18
            });
          });

          // 最优 H* 垂直标线
          const bestX = sxH(wm.bestH);
          const bestY = syE(wm.bestErr);
          lg.appendChild(S.el("line", {
            x1: bestX, y1: py, x2: bestX, y2: py + ph,
            stroke: P.green, "stroke-width": 2.0, "stroke-dasharray": "6 4"
          }));
          mathPill(lg, S, {
            x: clampVal(bestX, px + 62, px + pw - 62), y: py + 14, w: 112, h: 22, anchor: "middle",
            tex: `H^\\star = ${wm.bestH}`, color: P.green, bg: P.greenPale, fontSize: 12.2
          });

          // 绘制三条曲线
          const buildPath = pts => pts.map((q, i) => `${i === 0 ? "M" : "L"} ${sxH(q[0]).toFixed(1)} ${syE(q[1]).toFixed(1)}`).join(" ");
          lg.appendChild(S.el("path", {
            d: buildPath(wm.bootPts), fill: "none", stroke: P.teal,
            "stroke-width": hKey === "boot" ? 3.8 : 2.6, "stroke-dasharray": "7 5", "stroke-linecap": "round"
          }));
          lg.appendChild(S.el("path", {
            d: buildPath(wm.modelPts), fill: "none", stroke: P.red,
            "stroke-width": hKey === "bias" ? 3.8 : 2.6, "stroke-dasharray": "7 5", "stroke-linecap": "round"
          }));
          lg.appendChild(S.el("path", {
            d: buildPath(wm.totalPts), fill: "none", stroke: P.navy,
            "stroke-width": hKey === "etot" ? 4.4 : 3.6, "stroke-linecap": "round", "stroke-linejoin": "round"
          }));

          // 最优谷底圆点
          lg.appendChild(S.el("circle", {
            cx: bestX, cy: bestY, r: 5.5, fill: P.green, stroke: P.white, "stroke-width": 2
          }));

          // 右上简洁图例 (x: 560..768, y: 204..226)
          S.richText(lg, {
            x: 340, y: 204, w: 424, h: 22,
            text: "深蓝实线：总误差 · 青虚线：自举 $\\Delta_0\\gamma^H$ · 红虚线：复合误差",
            fontSize: 11.8, weight: 700, color: P.muted, align: "right"
          });

          // 当前 H 投影线与浮动读数卡
          const hx = sxH(H);
          const hy = syE(curTot);
          lg.appendChild(S.el("line", {
            x1: hx, y1: hy, x2: hx, y2: py + ph,
            stroke: P.brand, "stroke-width": 1.6, "stroke-dasharray": "4 3", opacity: 0.8
          }));

          const fW = 196, fH = 50;
          let fx = H <= 8 ? hx + 18 : hx - fW - 18;
          let fy = hy > py + 84 ? hy - fH - 14 : hy + 18;
          fx = clampVal(fx, px + 8, px + pw - fW - 8);
          fy = clampVal(fy, py + 32, py + ph - fH - 8);
          lg.appendChild(S.el("rect", {
            x: fx, y: fy, width: fW, height: fH, rx: 9,
            fill: "rgba(255,255,255,0.96)", stroke: statusCol, "stroke-width": 1.5,
            filter: "url(#rlm-shadow)"
          }));
          S.tex(lg, {
            x: fx + 6, y: fy + 3, w: fW - 12, h: 22,
            tex: `H=${H},\\; E(H)=${curTot.toFixed(2)}`,
            fontSize: 13.4, color: P.navy, align: "center"
          });
          S.richText(lg, {
            x: fx + 6, y: fy + 26, w: fW - 12, h: 20,
            text: statusTxt, fontSize: 11.8, weight: 800, color: statusCol, align: "center"
          });

          // 直接可拖动步数 H 手柄
          S.draggable(lg, {
            id: "ch12-b4-H",
            x: hx, y: hy, r: 12,
            color: P.brand,
            pulse: !isThumb,
            ctx,
            onDrag(svgX) {
              const frac = clampVal((svgX - px) / pw, 0, 1);
              const nextH = clampVal(Math.round(1 + frac * 14), 1, 15);
              params.H = nextH;
              sim.userOverride = true;
              syncDockSlider(0, nextH, "H = " + nextH);
            }
          });

          // 左下：潜空间想象链与随 H 扩散的模型误差锥 (x: 52..780, y: 544..752)
          lg.appendChild(S.el("rect", {
            x: 52, y: 544, width: 728, height: 208, rx: 12,
            fill: "#F8FAFC", stroke: "#CBD5E1", "stroke-width": 1.25
          }));
          S.richText(lg, {
            x: 70, y: 554, w: 460, h: 26,
            text: `潜空间想象滚出链（$\\varepsilon_m = ${epsM.toFixed(2)}$，误差锥按 $O(\\varepsilon_m H^2)$ 扩张）`,
            fontSize: 13.8, weight: 800, color: P.navy
          });
          mathPill(lg, S, {
            x: 764, y: 567, w: 146, h: 24, anchor: "end",
            tex: `\\text{步数 } H = ${H}`, color: statusCol, bg: statusBg, fontSize: 12.2
          });

          // 想象链节点与误差锥
          const shown = Math.min(H, 6);
          const xStart = 104, xEnd = 724, yChain = 632;
          const coneHalf = clampVal(8 + curMod * 16, 10, 44);
          lg.appendChild(S.el("polygon", {
            points: `${xStart},${yChain} ${xEnd},${(yChain - coneHalf).toFixed(1)} ${xEnd},${(yChain + coneHalf).toFixed(1)}`,
            fill: P.red, "fill-opacity": 0.12, stroke: P.red, "stroke-opacity": 0.42, "stroke-dasharray": "5 4"
          }));
          for (let k = 0; k <= shown; k++) {
            const xk = shown > 0 ? S.lerp(xStart, xEnd, k / shown) : xStart;
            if (k < shown) {
              const xn = S.lerp(xStart, xEnd, (k + 1) / shown);
              S.arrow(lg, { x1: xk + 22, y1: yChain, x2: xn - 22, y2: yChain, color: P.brand, width: 2.2, marker: "arr-brand" });
            }
            const isEnd = k === shown;
            lg.appendChild(S.el("circle", {
              cx: xk, cy: yChain, r: 21,
              fill: k === 0 ? P.pale : (isEnd ? statusBg : P.white),
              stroke: k === 0 ? P.brand : (isEnd ? statusCol : P.subtle),
              "stroke-width": k === 0 || isEnd ? 2.4 : 1.5
            }));
            const lblTex = k === 0 ? "z_0" : (isEnd && H > 6 ? `\\hat{z}_{${H}}` : `\\hat{z}_${k}`);
            S.mathLabel(lg, {
              x: xk, y: yChain, tex: lblTex,
              size: 13.5, color: k === 0 ? P.brand : (isEnd ? statusCol : P.navy),
              anchor: "middle", w: 38, h: 24
            });
          }

          // 底部 3 项误差数值拆解小卡 (y: 690..742)
          const errCards = [
            { x: 70, w: 224, lbl: "自举截断项 $\\Delta_0\\gamma^H$", val: curBoot.toFixed(3), col: P.teal, bg: P.tealPale },
            { x: 304, w: 224, lbl: "复合模型偏差 $O(\\varepsilon_m H^2)$", val: curMod.toFixed(3), col: P.red, bg: P.redPale },
            { x: 538, w: 224, lbl: "总次优性界 $E(H)$", val: curTot.toFixed(3), col: P.navy, bg: P.pale }
          ];
          errCards.forEach(ec => {
            lg.appendChild(S.el("rect", {
              x: ec.x, y: 690, width: ec.w, height: 50, rx: 8,
              fill: ec.bg, stroke: ec.col, "stroke-opacity": 0.35, "stroke-width": 1.2
            }));
            S.richText(lg, {
              x: ec.x + 8, y: 694, w: ec.w - 16, h: 20,
              text: ec.lbl, fontSize: 11.4, weight: 700, color: P.slate, align: "center"
            });
            S.tex(lg, {
              x: ec.x + 8, y: 714, w: ec.w - 16, h: 24,
              tex: ec.val, fontSize: 15.2, color: ec.col, align: "center"
            });
          });

          /* ---------- 中间轻量分隔线 ---------- */
          g.appendChild(S.el("line", {
            x1: 798, y1: 158, x2: 798, y2: 752, stroke: "#E2E8F0", "stroke-width": 1.2
          }));

          /* ---------- 右侧开放舞台：双人零和石头剪刀布单纯形 Δ_3 实时动力学 ---------- */
          const rg = S.el("g", { opacity: rightOp });
          g.appendChild(rg);

          S.richText(rg, {
            x: 816, y: 154, w: 410, h: 32,
            text: "石头剪刀布策略单纯形 $\\Delta_3$ 实时动力学",
            fontSize: 18, weight: 800, color: P.navy
          });

          // 右上可点击规则切换胶囊（独立梯度 vs 外梯度前瞻）
          const rpsHot = hKey === "rps" || !isLeftFocus;
          const indBtn = mathPill(rg, S, {
            x: 1326, y: 170, w: 108, h: 27, anchor: "start",
            text: "独立梯度",
            color: rpsRule === "ind" ? P.white : P.red,
            bg: rpsRule === "ind" ? P.red : P.redPale,
            fontSize: 12.2, strokeOpacity: rpsRule === "ind" ? 1 : 0.45
          });
          S.clickable(indBtn, () => {
            params.rpsRule = "ind";
            sim.userOverride = true;
            syncDockToggle(0, 0);
            if (ctx.rerender) ctx.rerender();
          });
          const egBtn = mathPill(rg, S, {
            x: 1442, y: 170, w: 106, h: 27, anchor: "start",
            text: "外梯度前瞻",
            color: rpsRule === "eg" ? P.white : P.teal,
            bg: rpsRule === "eg" ? P.teal : P.tealPale,
            fontSize: 12.2, strokeOpacity: rpsRule === "eg" ? 1 : 0.45
          });
          S.clickable(egBtn, () => {
            params.rpsRule = "eg";
            sim.userOverride = true;
            syncDockToggle(0, 1);
            if (ctx.rerender) ctx.rerender();
          });

          // 单纯形主画布卡片 (x: 816..1548, y: 196..584)
          rg.appendChild(S.el("rect", {
            x: 816, y: 196, width: 732, height: 388, rx: 12,
            fill: P.white, stroke: rpsHot ? (rpsRule === "ind" ? P.red : P.teal) : "#CBD5E1",
            "stroke-opacity": rpsHot ? 0.65 : 0.85, "stroke-width": rpsHot ? 1.6 : 1.2
          }));

          // 等边三角形单纯形坐标 (重心在 (1182, 434))
          const V0 = { x: 1182, y: 244 }; // 石头 R
          const V1 = { x: 966, y: 544 };  // 剪刀 S
          const V2 = { x: 1398, y: 544 }; // 布 P
          const toXY = v => ({
            x: v[0] * V0.x + v[1] * V1.x + v[2] * V2.x,
            y: v[0] * V0.y + v[1] * V1.y + v[2] * V2.y
          });

          rg.appendChild(S.el("polygon", {
            points: `${V0.x},${V0.y} ${V1.x},${V1.y} ${V2.x},${V2.y}`,
            fill: "#F8FAFC", stroke: P.navy, "stroke-width": 2.2
          }));

          // 三条柔和等距同心辅助线与旋转矢量场微箭（揭示反对称循环流向）
          const pNash = toXY([1 / 3, 1 / 3, 1 / 3]);
          [0.35, 0.70].forEach(rad => {
            const pts = [0, 1, 2].map(i => {
              const v = [1 / 3, 1 / 3, 1 / 3];
              v[i] = 1 / 3 + (2 / 3) * rad;
              v[(i + 1) % 3] = 1 / 3 - (1 / 3) * rad;
              v[(i + 2) % 3] = 1 / 3 - (1 / 3) * rad;
              return toXY(v);
            });
            rg.appendChild(S.el("polygon", {
              points: pts.map(q => `${q.x.toFixed(1)},${q.y.toFixed(1)}`).join(" "),
              fill: "none", stroke: "#E2E8F0", "stroke-width": 1.0, "stroke-dasharray": "4 4"
            }));
          });

          // 旋转流场微箭（采自单步梯度方向）
          const sampleBary = [
            [0.64, 0.22, 0.14], [0.22, 0.64, 0.14], [0.14, 0.22, 0.64],
            [0.48, 0.40, 0.12], [0.12, 0.48, 0.40], [0.40, 0.12, 0.48],
            [0.48, 0.28, 0.24], [0.24, 0.48, 0.28], [0.28, 0.24, 0.48]
          ];
          sampleBary.forEach(bv => {
            const p0 = toXY(bv);
            const gDir = matVecRPS(bv);
            const nextV = projectSimplex3([bv[0] + 0.14 * gDir[0], bv[1] + 0.14 * gDir[1], bv[2] + 0.14 * gDir[2]]);
            const p1 = toXY(nextV);
            const dx = p1.x - p0.x, dy = p1.y - p0.y;
            const len = Math.hypot(dx, dy);
            if (len > 2) {
              const sc = Math.min(18, len) / len;
              const ex = p0.x + dx * sc, ey = p0.y + dy * sc;
              rg.appendChild(S.el("line", {
                x1: p0.x.toFixed(1), y1: p0.y.toFixed(1), x2: ex.toFixed(1), y2: ey.toFixed(1),
                stroke: "#94A3B8", "stroke-width": 1.4, opacity: 0.65, "marker-end": "url(#arr-muted)"
              }));
            }
          });

          // 顶点 KaTeX 标注
          S.richText(rg, {
            x: V0.x - 105, y: V0.y - 34, w: 210, h: 24,
            text: "石头 $\\mathrm{R}=(1,0,0)$", fontSize: 13.5, weight: 800, color: P.navy, align: "center"
          });
          S.richText(rg, {
            x: V1.x - 62, y: V1.y + 8, w: 180, h: 24,
            text: "剪刀 $\\mathrm{S}=(0,1,0)$", fontSize: 13.2, weight: 800, color: P.navy, align: "left"
          });
          S.richText(rg, {
            x: V2.x - 118, y: V2.y + 8, w: 180, h: 24,
            text: "布 $\\mathrm{P}=(0,0,1)$", fontSize: 13.2, weight: 800, color: P.navy, align: "right"
          });

          // 绘制实时轨迹（高亮当前选中规则，另一条以淡虚线作参照）
          const drawTrail = (pts, col, active) => {
            if (!pts || pts.length < 2) return;
            const d = pts.map((v, i) => {
              const q = toXY(v);
              return `${i === 0 ? "M" : "L"} ${q.x.toFixed(1)} ${q.y.toFixed(1)}`;
            }).join(" ");
            rg.appendChild(S.el("path", {
              d, fill: "none", stroke: col,
              "stroke-width": active ? 3.2 : 1.7,
              "stroke-dasharray": active ? undefined : "5 4",
              opacity: active ? 0.95 : 0.34, "stroke-linecap": "round"
            }));
            const last = toXY(pts[pts.length - 1]);
            rg.appendChild(S.el("circle", {
              cx: last.x, cy: last.y, r: active ? 7.5 : 4.5,
              fill: col, stroke: P.white, "stroke-width": active ? 2.4 : 1.4,
              opacity: active ? 1 : 0.45
            }));
          };

          drawTrail(sim.rps.trailInd, P.red, rpsRule === "ind");
          drawTrail(sim.rps.trailEg, P.teal, rpsRule === "eg");

          // 起点与纳什均衡中心标记
          const p0Sim = toXY(sim.rps.trailInd[0]);
          rg.appendChild(S.el("circle", { cx: p0Sim.x, cy: p0Sim.y, r: 5.5, fill: P.slate, stroke: P.white, "stroke-width": 1.8 }));
          S.mathLabel(rg, {
            x: p0Sim.x + 26, y: p0Sim.y - 6, tex: "x_0",
            size: 13.0, color: P.slate, anchor: "middle", w: 36, h: 20
          });

          rg.appendChild(S.el("circle", { cx: pNash.x, cy: pNash.y, r: 7.5, fill: P.gold, stroke: P.white, "stroke-width": 2.2 }));
          mathPill(rg, S, {
            x: pNash.x + 12, y: pNash.y + 24, w: 146, h: 24, anchor: "start",
            tex: "x^\\star = (\\tfrac{1}{3},\\tfrac{1}{3},\\tfrac{1}{3})",
            color: P.gold, bg: P.goldPale, fontSize: 11.8
          });

          // 单纯形左上角小信息牌（当前迭代与步长）
          S.richText(rg, {
            x: 830, y: 208, w: 180, h: 24,
            text: `迭代步数 $k = ${sim.rps.iter}$`,
            fontSize: 12.6, weight: 700, color: P.slate
          });
          S.richText(rg, {
            x: 830, y: 234, w: 180, h: 24,
            text: `博弈步长 $\\eta = ${eta.toFixed(2)}$`,
            fontSize: 12.6, weight: 700, color: P.slate
          });

          // 右下：距纳什均衡距离实时曲线 + 非平稳诊断 (x: 816..1548, y: 598..752)
          rg.appendChild(S.el("rect", {
            x: 816, y: 598, width: 732, height: 154, rx: 12,
            fill: "#F8FAFC", stroke: "#CBD5E1", "stroke-width": 1.25
          }));

          // 左侧距纳什距离小折线图 (x: 862..1234, y: 626..726)
          const dx0 = 864, dy0 = 626, dw0 = 370, dh0 = 96;
          const sxD = k => dx0 + (k / 135) * dw0;
          const syD = v => dy0 + dh0 - clampVal(v / 0.85, 0, 1) * dh0;
          S.richText(rg, {
            x: 830, y: 604, w: 390, h: 20,
            text: "距纳什均衡距离 $\\|x_k - x^\\star\\|_2$（红：独立梯度 · 青：外梯度）",
            fontSize: 12.2, weight: 700, color: P.navy
          });
          [0, 0.4, 0.8].forEach(lv => {
            const yy = syD(lv);
            rg.appendChild(S.el("line", {
              x1: dx0, y1: yy, x2: dx0 + dw0, y2: yy,
              stroke: lv === 0 ? P.slate : "#E2E8F0", "stroke-width": lv === 0 ? 1.4 : 1
            }));
            S.mathLabel(rg, {
              x: dx0 - 6, y: yy, tex: lv.toFixed(1),
              size: 11.0, color: P.subtle, anchor: "end", w: 34, h: 16
            });
          });
          rg.appendChild(S.el("line", {
            x1: dx0, y1: dy0, x2: dx0, y2: dy0 + dh0, stroke: P.slate, "stroke-width": 1.4
          }));

          const drawDist = (arr, col, active) => {
            if (arr.length < 2) return;
            const d = arr.map((v, i) => `${i === 0 ? "M" : "L"} ${sxD(i).toFixed(1)} ${syD(v).toFixed(1)}`).join(" ");
            rg.appendChild(S.el("path", {
              d, fill: "none", stroke: col,
              "stroke-width": active ? 2.8 : 1.7,
              "stroke-dasharray": active ? undefined : "5 4",
              opacity: active ? 1 : 0.45
            }));
          };
          drawDist(sim.rps.distInd, P.red, rpsRule === "ind");
          drawDist(sim.rps.distEg, P.teal, rpsRule === "eg");

          // 右侧非平稳诊断数值卡 (x: 1254..1534, y: 612..740)
          const curDInd = sim.rps.distInd[sim.rps.distInd.length - 1];
          const curDEg = sim.rps.distEg[sim.rps.distEg.length - 1];
          rg.appendChild(S.el("rect", {
            x: 1254, y: 612, width: 280, height: 126, rx: 10,
            fill: rpsRule === "ind" ? P.redPale : P.tealPale,
            stroke: rpsRule === "ind" ? P.red : P.teal, "stroke-opacity": 0.42, "stroke-width": 1.3
          }));
          S.tex(rg, {
            x: 1262, y: 618, w: 264, h: 24,
            tex: `d_{\\mathrm{ind}} = ${curDInd.toFixed(3)},\\; d_{\\mathrm{eg}} = ${curDEg.toFixed(3)}`,
            fontSize: 13.4, color: P.navy, align: "center"
          });
          S.richText(rg, {
            x: 1266, y: 648, w: 256, h: 84,
            text: rpsRule === "ind"
              ? "反对称收益 $A^\\top = -A$ 使同步一阶梯度沿切向持续外推，对手同步演进破坏平稳性，形成极限环。"
              : "外梯度先计算前瞻中点 $(\\tilde{x}_k, \\tilde{y}_k)$，在预测对手动作处更新梯度，引入阻尼稳定收敛至纳什中心。",
            fontSize: 12.2, weight: 600, color: P.slate, lineHeight: 1.42
          });

          /* ---------- 底部联动 KaTeX 公式条 (y: 774..834) ---------- */
          S.linkedEq(g, {
            x: 52, y: 774, w: 1496, h: 60, fontSize: 16.0, ctx,
            tokens: [
              { tex: "E(H)", key: "etot", color: P.navy, bg: P.white, w: 74 },
              { tex: "\\le", w: 26 },
              { tex: "\\Delta_0\\,\\gamma^H", key: "boot", color: P.teal, bg: P.tealPale, w: 94 },
              { tex: "+", w: 24 },
              { tex: "C\\,\\varepsilon_m\\,\\tfrac{H(H+1)}{2}", key: "bias", color: P.red, bg: P.redPale, w: 164 },
              { text: "·", w: 30 },
              { tex: "x_{k+1} = \\Pi_{\\Delta_3}\\!\\big(x_k + \\eta A \\tilde{y}_k\\big)", key: "rps", color: P.brand, bg: P.pale, w: 298 },
              { text: "·", w: 30 },
              { tex: `H^\\star = ${wm.bestH},\\; x^\\star = (\\tfrac{1}{3},\\tfrac{1}{3},\\tfrac{1}{3})`, key: "rps", color: P.gold, bg: P.goldPale, w: 250 }
            ]
          });
        }
      };
  })();

  /* ========================================================================
     注册第 12 章交互动画课 (v2.1)
     ======================================================================== */
  window.RLMorph.register({
    id: "ch12",
    num: 12,
    title: "经验覆盖、模型规划与大规模训练",
    subtitle: "剖析离线分布偏移与分布外外推雪崩，对照行为克隆与 CQL/IQL 算法并证明单策略覆盖集中系数与悲观下置信界，再结合潜空间模型规划步数权衡与多智能体自对弈非平稳循环。",
    takeaway: "离线强化学习因缺乏在线试错证伪，标准贪心自举会把分布外高估逐轮放大；CQL/IQL 分别借保守惩罚与样本内期望分位数回归抑制外推，悲观下置信界仅依赖最优轨迹的单策略覆盖集中系数；在模型规划与大规模训练中，须在自举误差衰减与复合模型误差膨胀间选取最优规划步数，并在多智能体自对弈中以外梯度前瞻更新化解非平稳循环。",
    tags: ["经验覆盖", "离线学习", "CQL / IQL", "模型规划", "自对弈"],
    footer: "第 12 章 · 经验覆盖、模型规划与大规模训练（Slides v2.1 Academic Blue 统一记号）",

    beats: [
      /* ====================================================================
         节拍 1（概念）：离线分布偏移与分布外（OOD）动作最大化外推雪崩
         ==================================================================== */
      {
        tag: "概念",
        shortTitle: "OOD 外推雪崩",
        title: "离线分布偏移与分布外（$\\mathrm{OOD}$）动作最大化外推雪崩",
        core: "离线数据冻结时，$\\max_{a'}\\hat{Q}_k$ 锁定无样本 $\\mathrm{OOD}$ 虚高峰并经自举循环放大为外推雪崩",
        caption: "依次观察静态数据支撑与初始拟合、离线自举外推雪崩、一次在线试错证伪，最后切换交互模式或拖动右侧轮次 $k$ 手柄自由检验。",
        steps: [
          {
            short: "静态支撑 $\\mathrm{supp}(\\mu)$ 与初始拟合",
            focus: "support",
            duration: 6.8,
            caption: "绿色阴影为冻结离线数据集的动作支撑 $\\mathrm{supp}(\\mu) = [-0.62, 0.44]$ 与采样点；学习器 $\\hat{Q}_0$ 在支撑内准确贴合真实价值 $Q^\\star$，但在右侧无样本 $\\mathrm{OOD}$ 盲区 $a_{\\mathrm{OOD}}=0.78$ 处出现偶然正向外推。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.currentFocus = "support";
              sim.dispIter = 0;
              params.mode = "offline";
              params.iter = 0;
              syncDockSlider(0, 0, "0");
              syncDockToggle(0, 0);
            }
          },
          {
            short: "离线持续自举触发外推雪崩",
            focus: "avalanche",
            duration: 7.4,
            caption: "进入离线自举：目标 $Y_k = r + \\gamma \\max_{a'}\\hat{Q}_k(s',a')$ 专挑无数据的 $\\mathrm{OOD}$ 尖峰回写给支撑内状态，形成正反馈循环；右侧曲线显示 $\\max_a\\hat{Q}_k$ 随轮次 $k$ 持续背离真最优 $Q^\\star$。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.currentFocus = "avalanche";
              sim.dispIter = 0;
              params.mode = "offline";
              params.iter = 10;
              syncDockToggle(0, 0);
            }
          },
          {
            short: "模拟一次在线试错立即证伪",
            focus: "falsify",
            duration: 7.2,
            caption: "切换至“在线证伪”：在第 $k=3$ 轮一旦实地执行一次 $a_{\\mathrm{OOD}}$，环境立刻返回极低真实回报 $Q^\\star(a_{\\mathrm{OOD}})$，将虚高峰压回真值，贪心动作随即安全落回支撑内最优 $a^\\star$。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.currentFocus = "falsify";
              sim.dispIter = 0;
              params.mode = "online";
              params.iter = 9;
              syncDockToggle(0, 1);
            }
          },
          {
            short: "自由切换证伪模式与拖动轮次 $k$",
            focus: "free",
            duration: 7.0,
            caption: "自由探索模式：直接点击舞台上方“离线持续自举 / 模拟一次在线证伪”按钮，或在右侧演化曲线上拖动轮次 $k$ 手柄，对比两种机制的截然不同结局。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.currentFocus = "free";
              params.mode = "offline";
              params.iter = 8;
              sim.dispIter = 8;
              syncDockSlider(0, 8, "8");
              syncDockToggle(0, 0);
            }
          }
        ],
        controls: [
          {
            id: "iter",
            type: "slider",
            label: "自举轮次 $k$",
            min: 0, max: 12, step: 1, default: 8,
            format: v => String(Math.round(v))
          },
          {
            id: "oodErr",
            type: "slider",
            label: "初始外推偏差 $\\epsilon_0$",
            min: 0.10, max: 0.65, step: 0.05, default: 0.30,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "mode",
            type: "toggle",
            label: "纠偏机制",
            options: [
              { value: "offline", label: "离线持续自举" },
              { value: "online", label: "模拟一次在线证伪" }
            ],
            default: "offline"
          }
        ],
        sim: {
          init(params) {
            return {
              dispIter: params.iter,
              stepClock: 0,
              currentFocus: "support",
              userOverride: false
            };
          },
          step(sim, dt, params, stepInfo) {
            if (!sim) return;
            const safeDt = Math.min(0.06, Math.max(0.001, dt));
            const focus = (stepInfo && stepInfo.stepFocus) || sim.currentFocus || "free";
            sim.stepClock += safeDt;

            if (!sim.userOverride) {
              if (focus === "support") {
                const u = easeInOutCubic(sim.stepClock / 4.2);
                sim.dispIter = u * 1.0;
                const snapped = Math.round(sim.dispIter);
                if (params.iter !== snapped) {
                  params.iter = snapped;
                  syncDockSlider(0, snapped, String(snapped));
                }
              } else if (focus === "avalanche") {
                const u = easeInOutCubic(sim.stepClock / 5.2);
                sim.dispIter = u * 10.0;
                const snapped = Math.round(sim.dispIter);
                if (params.iter !== snapped) {
                  params.iter = snapped;
                  syncDockSlider(0, snapped, String(snapped));
                }
              } else if (focus === "falsify") {
                const u = easeOutCubic(sim.stepClock / 5.0);
                sim.dispIter = u * 9.0;
                const snapped = Math.round(sim.dispIter);
                if (params.iter !== snapped) {
                  params.iter = snapped;
                  syncDockSlider(0, snapped, String(snapped));
                }
              } else {
                sim.dispIter += (params.iter - sim.dispIter) * Math.min(1, safeDt * 6.0);
              }
            } else {
              sim.dispIter += (params.iter - sim.dispIter) * Math.min(1, safeDt * 7.5);
            }
          },
          onParamChange(sim, key, params) {
            if (!sim) return;
            if (key === "iter" || key === "mode") {
              sim.userOverride = true;
              if (key === "iter") sim.dispIter = params.iter;
            }
          }
        },
        render(g, progress, params, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const isThumb = !!ctx.isThumbnail;
          const sim = ctx.sim || { dispIter: params.iter, stepClock: 4, userOverride: true };
          const stepFocus = isThumb ? "free" : (ctx.stepFocus || "free");
          const hKey = ctx.hoverKey || null;

          const mode = isThumb ? "offline" : (params.mode || "offline");
          const isOnline = mode === "online";
          const kVal = isThumb ? 9.0 : clampVal(sim.dispIter, 0, B1_MAX_K);
          const kRound = Math.round(kVal);
          const oodErr = clampVal(params.oodErr, 0.10, 0.65);

          const sys = computeBeat1System(oodErr);

          // 采样一维动作曲线并确定当前贪心动作
          const ptsTrue = [];
          const ptsHat = [];
          const ptsMu = [];
          let bestHatA = 0;
          let bestHatQ = -Infinity;
          const N_PTS = 140;
          for (let i = 0; i <= N_PTS; i++) {
            const a = -1 + (2 * i) / N_PTS;
            const qt = b1QTrue(a);
            const qh = sys.evalQHat(a, kVal, mode);
            const mu = b1MuDensity(a);
            ptsTrue.push([a, qt]);
            ptsHat.push([a, qh]);
            ptsMu.push([a, mu]);
            if (qh > bestHatQ) { bestHatQ = qh; bestHatA = a; }
          }
          const isOodSelected = bestHatA < B1_SUPP_LO || bestHatA > B1_SUPP_HI;
          const qTrueAtHat = b1QTrue(bestHatA);
          const overGap = bestHatQ - qTrueAtHat;
          const falsifiedNow = isOnline && kVal >= B1_PROBE_K - 0.15;

          const leftOp = 1.0;
          const rightOp = stepFocus === "support" ? 0.54 : 1.0;

          /* ---------- 左侧开放舞台：一维连续动作空间 a ∈ [-1, 1] ---------- */
          const lg = S.el("g", { opacity: leftOp });
          g.appendChild(lg);

          S.richText(lg, {
            x: 56, y: 156, w: 390, h: 34,
            text: "一维连续动作空间 $a \\in [-1, 1]$ 估值地形",
            fontSize: 18.2, weight: 800, color: P.navy
          });

          // 舞台直接可点击模式切换按钮（离线持续自举 vs 模拟一次在线证伪）
          const togBtns = [
            { id: "offline", x: 506, w: 162, lbl: "离线持续自举", col: P.red, bg: P.redPale },
            { id: "online", x: 678, w: 182, lbl: "模拟一次在线证伪", col: P.green, bg: P.greenPale }
          ];
          togBtns.forEach((tb, idx) => {
            const active = mode === tb.id;
            const bgBtn = S.el("g");
            bgBtn.appendChild(S.el("rect", {
              x: tb.x, y: 157, width: tb.w, height: 32, rx: 16,
              fill: active ? tb.col : P.white,
              stroke: tb.col, "stroke-width": active ? 2.0 : 1.3,
              "stroke-opacity": active ? 1 : 0.55
            }));
            S.richText(bgBtn, {
              x: tb.x + 6, y: 163, w: tb.w - 12, h: 22,
              text: tb.lbl, fontSize: 13.0, weight: 700,
              color: active ? P.white : tb.col, align: "center"
            });
            S.clickable(bgBtn, () => {
              params.mode = tb.id;
              sim.userOverride = true;
              if (tb.id === "online" && params.iter < B1_PROBE_K + 2) {
                params.iter = 7;
                sim.dispIter = 7;
                syncDockSlider(0, 7, "7");
              } else if (tb.id === "offline" && params.iter < 4) {
                params.iter = 8;
                sim.dispIter = 8;
                syncDockSlider(0, 8, "8");
              }
              syncDockToggle(0, idx);
              if (ctx.rerender) ctx.rerender();
            });
            lg.appendChild(bgBtn);
          });

          // 主绘图容器 (x: 56..860, y: 202..618)
          const plotBorder = hKey === "oodmax" ? P.red : (hKey === "supp" ? P.green : "#CBD5E1");
          lg.appendChild(S.el("rect", {
            x: 56, y: 202, width: 804, height: 416, rx: 12,
            fill: P.white, stroke: plotBorder,
            "stroke-width": (hKey === "oodmax" || hKey === "supp") ? 1.8 : 1.25
          }));

          const px = 114, py = 240, pw = 720, ph = 324;
          const yMin = -0.6, yMax = 6.0;
          const sx = a => px + ((clampVal(a, -1, 1) + 1) / 2) * pw;
          const sy = v => py + ph - ((clampVal(v, yMin, yMax) - yMin) / (yMax - yMin)) * ph;

          const xSuppL = sx(B1_SUPP_LO);
          const xSuppR = sx(B1_SUPP_HI);

          // 支撑带（淡绿）与左右 OOD 盲区（淡红）
          lg.appendChild(S.el("rect", {
            x: px, y: py, width: xSuppL - px, height: ph,
            fill: P.redPale, "fill-opacity": hKey === "oodmax" ? 0.85 : 0.56
          }));
          lg.appendChild(S.el("rect", {
            x: xSuppL, y: py, width: xSuppR - xSuppL, height: ph,
            fill: P.greenPale, "fill-opacity": hKey === "supp" ? 0.95 : 0.72
          }));
          lg.appendChild(S.el("rect", {
            x: xSuppR, y: py, width: px + pw - xSuppR, height: ph,
            fill: P.redPale, "fill-opacity": hKey === "oodmax" ? 0.85 : 0.56
          }));

          [xSuppL, xSuppR].forEach(bx => {
            lg.appendChild(S.el("line", {
              x1: bx, y1: py, x2: bx, y2: py + ph,
              stroke: P.green, "stroke-width": 1.7, "stroke-dasharray": "6 4", opacity: 0.75
            }));
          });

          // 区域顶部 KaTeX 标识
          S.richText(lg, {
            x: px + 4, y: py + 6, w: xSuppL - px - 8, h: 24,
            text: "$\\mathrm{OOD}$ 盲区", fontSize: 12.6, weight: 700, color: P.red, align: "center"
          });
          S.richText(lg, {
            x: xSuppL + 4, y: py + 6, w: xSuppR - xSuppL - 8, h: 24,
            text: "静态数据支撑 $\\mathrm{supp}(\\mu)$", fontSize: 13.2, weight: 800, color: P.green, align: "center"
          });
          S.richText(lg, {
            x: xSuppR + 4, y: py + 6, w: px + pw - xSuppR - 8, h: 24,
            text: "$\\mathrm{OOD}$ 无样本区", fontSize: 12.6, weight: 700, color: P.red, align: "center"
          });

          // 网格线与坐标轴刻度
          [0, 1, 2, 3, 4, 5, 6].forEach(yv => {
            const yy = sy(yv);
            lg.appendChild(S.el("line", {
              x1: px, y1: yy, x2: px + pw, y2: yy,
              stroke: yv === 0 ? P.slate : "#E2E8F0", "stroke-width": yv === 0 ? 1.5 : 1
            }));
            S.mathLabel(lg, {
              x: px - 10, y: yy, tex: yv.toFixed(0),
              size: 12.2, color: P.subtle, anchor: "end", w: 36, h: 20
            });
          });
          [-1, -0.5, 0, 0.5, 1].forEach(av => {
            const xx = sx(av);
            lg.appendChild(S.el("line", {
              x1: xx, y1: py, x2: xx, y2: py + ph,
              stroke: "#E2E8F0", "stroke-width": 0.9, opacity: 0.6
            }));
            S.mathLabel(lg, {
              x: xx, y: py + ph + 16, tex: av.toFixed(1),
              size: 12.2, color: P.slate, anchor: "middle", w: 46, h: 20
            });
          });
          lg.appendChild(S.el("line", {
            x1: px, y1: py, x2: px, y2: py + ph, stroke: P.slate, "stroke-width": 1.6
          }));
          lg.appendChild(S.el("line", {
            x1: px, y1: py + ph, x2: px + pw, y2: py + ph, stroke: P.slate, "stroke-width": 1.6
          }));
          S.richText(lg, {
            x: px + pw / 2 - 120, y: py + ph + 28, w: 240, h: 24,
            text: "连续动作 $a \\in [-1, 1]$", fontSize: 13.2, weight: 700, color: P.slate, align: "center"
          });
          S.mathLabel(lg, {
            x: 84, y: py + 12, tex: "Q(s,a)", size: 13.0, color: P.slate, anchor: "middle", w: 68, h: 22
          });

          // 绿色行为密度 μ(a|s) 基底阴影
          const muBaseY = sy(0);
          const muIn = ptsMu.filter(pt => pt[0] >= B1_SUPP_LO && pt[0] <= B1_SUPP_HI);
          if (muIn.length >= 2) {
            const muD = `M ${sx(muIn[0][0]).toFixed(1)} ${muBaseY.toFixed(1)} ` +
              muIn.map(pt => `L ${sx(pt[0]).toFixed(1)} ${sy(pt[1] * 1.15).toFixed(1)}`).join(" ") +
              ` L ${sx(muIn[muIn.length - 1][0]).toFixed(1)} ${muBaseY.toFixed(1)} Z`;
            lg.appendChild(S.el("path", {
              d: muD, fill: P.greenLight, "fill-opacity": hKey === "supp" ? 0.34 : 0.20,
              stroke: P.green, "stroke-width": 1.3, "stroke-opacity": 0.55
            }));
            S.mathLabel(lg, {
              x: sx(-0.14), y: muBaseY - 14, tex: "\\mu(a\\mid s)",
              size: 12.6, color: P.green, anchor: "middle", w: 86, h: 22
            });
          }

          // 18 个绿色静态数据集样本点
          B1_SAMPLES.forEach(sp => {
            lg.appendChild(S.el("circle", {
              cx: sx(sp.a), cy: sy(sp.q), r: 3.6,
              fill: P.green, stroke: P.white, "stroke-width": 1.1, opacity: 0.88
            }));
          });

          // 真实价值曲线 Q*(s, a)（深灰虚线）
          const truePath = polylinePath(ptsTrue.map(pt => [sx(pt[0]), sy(pt[1])]));
          lg.appendChild(S.el("path", {
            d: truePath, fill: "none", stroke: P.slate,
            "stroke-width": 2.8, "stroke-dasharray": "7 5"
          }));

          // 神经网络估计曲线 Q_hat_k(s, a)（深红实线，在线证伪收敛后转学术蓝）
          const hatColor = falsifiedNow ? P.brand : P.red;
          const hatPath = polylinePath(ptsHat.map(pt => [sx(pt[0]), sy(pt[1])]));
          lg.appendChild(S.el("path", {
            d: hatPath, fill: "none", stroke: hatColor,
            "stroke-width": hKey === "oodmax" ? 4.4 : 3.6,
            "stroke-linecap": "round", "stroke-linejoin": "round"
          }));

          // 标注真最优点 a*
          const axStar = sx(sys.trueBestA), ayStar = sy(sys.trueBestQ);
          lg.appendChild(S.el("circle", {
            cx: axStar, cy: ayStar, r: 6.5, fill: P.slate, stroke: P.white, "stroke-width": 2
          }));
          S.mathLabel(lg, {
            x: axStar - 10, y: ayStar - 16,
            tex: `a^\\star=${sys.trueBestA.toFixed(2)}`,
            size: 12.5, color: P.slate, anchor: "end", w: 96, h: 22
          });

          // 标注当前贪心最大化点 a_hat_k
          const gxHat = sx(bestHatA), gyHat = sy(bestHatQ);
          lg.appendChild(S.el("line", {
            x1: gxHat, y1: gyHat, x2: gxHat, y2: sy(qTrueAtHat),
            stroke: isOodSelected ? P.red : P.green,
            "stroke-width": 1.8, "stroke-dasharray": "4 3", opacity: 0.85
          }));
          lg.appendChild(S.el("circle", {
            cx: gxHat, cy: gyHat, r: 8.5,
            fill: isOodSelected ? P.red : P.green, stroke: P.white, "stroke-width": 2.4
          }));

          // 智能不碰撞贪心点浮标
          const tagX = gxHat > px + pw - 160 ? gxHat - 14 : gxHat + 14;
          const tagAnchor = gxHat > px + pw - 160 ? "end" : "start";
          const tagY = clampVal(gyHat - 14, py + 42, py + ph - 38);
          S.mathLabel(lg, {
            x: tagX, y: tagY,
            tex: isOodSelected
              ? `a_{\\mathrm{OOD}}=${bestHatA.toFixed(2)},\\;\\hat{Q}=${bestHatQ.toFixed(2)}`
              : `\\hat{a}_k=${bestHatA.toFixed(2)},\\;\\hat{Q}=${bestHatQ.toFixed(2)}`,
            size: 12.6, color: isOodSelected ? P.red : P.green,
            anchor: tagAnchor, w: 186, h: 24,
            bg: "rgba(255,255,255,0.92)", border: isOodSelected ? P.red : P.green, rx: 6
          });

          // 动态机制箭头：离线模式下画“自举回写弧”，在线证伪模式下画“实地证伪下压箭”
          if (!isOnline && isOodSelected && kVal >= 0.4) {
            const xPeak = sx(B1_A_OOD);
            const yPeak = sy(sys.evalQHat(B1_A_OOD, kVal, "offline"));
            const xTarget = sx(0.32);
            const yTarget = sy(sys.evalQHat(0.32, kVal, "offline")) - 12;
            const qyArc = Math.max(py + 36, Math.min(yPeak, yTarget) - 42);
            lg.appendChild(S.el("path", {
              d: `M ${(xPeak - 10).toFixed(1)} ${yPeak.toFixed(1)} Q ${((xPeak + xTarget) * 0.5).toFixed(1)} ${qyArc.toFixed(1)} ${xTarget.toFixed(1)} ${yTarget.toFixed(1)}`,
              fill: "none", stroke: P.red, "stroke-width": hKey === "target" ? 3.2 : 2.3,
              "stroke-dasharray": "6 4", "marker-end": "url(#arr-red)"
            }));
            mathPill(lg, S, {
              x: (xPeak + xTarget) * 0.5, y: clampVal(qyArc + 8, py + 46, py + ph - 40),
              w: 196, h: 24, anchor: "middle",
              tex: "Y = r + \\gamma \\max_{a'}\\hat{Q}_k \\text{ 回写}",
              color: P.red, bg: "rgba(254,242,242,0.95)", fontSize: 11.8
            });
          } else if (falsifiedNow) {
            const xOod = sx(B1_A_OOD);
            const yBefore = sy(sys.evalQHat(B1_A_OOD, 2, "online"));
            const yReal = sy(sys.qTrueOod);
            lg.appendChild(S.el("line", {
              x1: xOod, y1: yBefore + 8, x2: xOod, y2: yReal - 10,
              stroke: P.green, "stroke-width": 2.8, "marker-end": "url(#arr-green)"
            }));
            lg.appendChild(S.el("circle", {
              cx: xOod, cy: yReal, r: 7.5, fill: P.green, stroke: P.white, "stroke-width": 2.2
            }));
            mathPill(lg, S, {
              x: xOod - 12, y: (yBefore + yReal) * 0.5,
              w: 172, h: 26, anchor: "end",
              text: "在线执行一次：低回报证伪",
              color: P.green, bg: "rgba(240,253,244,0.96)", fontSize: 12.2
            });
          }

          // 左上角简洁图例盒（此处为负动作高纵轴空白区，零碰撞）
          lg.appendChild(S.el("rect", {
            x: px + 10, y: py + 36, width: 222, height: 82, rx: 8,
            fill: "rgba(255,255,255,0.94)", stroke: "#CBD5E1", "stroke-width": 1.1
          }));
          lg.appendChild(S.el("line", {
            x1: px + 20, y1: py + 54, x2: px + 46, y2: py + 54,
            stroke: P.slate, "stroke-width": 2.6, "stroke-dasharray": "6 4"
          }));
          S.richText(lg, {
            x: px + 54, y: py + 44, w: 170, h: 22,
            text: "真实价值 $Q^\\star(s,a)$", fontSize: 12.4, weight: 700, color: P.slate
          });
          lg.appendChild(S.el("line", {
            x1: px + 20, y1: py + 78, x2: px + 46, y2: py + 78,
            stroke: hatColor, "stroke-width": 3.4
          }));
          S.richText(lg, {
            x: px + 54, y: py + 68, w: 172, h: 22,
            text: `网络估值 $\\hat{Q}_{${kRound}}(s,a)$`, fontSize: 12.4, weight: 700, color: hatColor
          });
          lg.appendChild(S.el("circle", {
            cx: px + 33, cy: py + 101, r: 4.0, fill: P.green, stroke: P.white, "stroke-width": 1
          }));
          S.richText(lg, {
            x: px + 54, y: py + 91, w: 170, h: 22,
            text: "离线数据样本 $\\mathcal{D}$", fontSize: 12.4, weight: 700, color: P.green
          });

          // 左侧下方三列实时数值诊断卡 (x: 56..860, y: 632..752)
          const diagCards = [
            {
              x: 56, w: 258,
              title: "当前贪心选择 $\\hat{a}_k$",
              tex: `\\hat{a}_{${kRound}} = ${bestHatA.toFixed(2)}`,
              sub: isOodSelected ? "落入无样本 $\\mathrm{OOD}$ 盲区" : "安全留在支撑 $\\mathrm{supp}(\\mu)$ 内",
              col: isOodSelected ? P.red : P.green, bg: isOodSelected ? P.redPale : P.greenPale
            },
            {
              x: 329, w: 258,
              title: "估值 vs 真实回报",
              tex: `\\hat{Q}=${bestHatQ.toFixed(2)}\\;\\big|\\;Q^\\star=${qTrueAtHat.toFixed(2)}`,
              sub: isOodSelected ? "虚高估值掩盖极低真实收益" : "估值与真实回报高度一致",
              col: isOodSelected ? P.red : P.brand, bg: isOodSelected ? P.redPale : P.pale
            },
            {
              x: 602, w: 258,
              title: "外推高估误差 $\\Delta_k$",
              tex: `\\Delta_{${kRound}} = ${fmtSigned(overGap, 2)}`,
              sub: falsifiedNow ? "在线试错后误差已消除" : (overGap > 0.8 ? "正反馈持续放大雪崩" : "初始外推偏差正在累积"),
              col: overGap > 0.6 ? P.gold : P.teal, bg: overGap > 0.6 ? P.goldPale : P.tealPale
            }
          ];
          diagCards.forEach(dc => {
            lg.appendChild(S.el("rect", {
              x: dc.x, y: 632, width: dc.w, height: 120, rx: 11,
              fill: dc.bg, stroke: dc.col, "stroke-opacity": 0.42, "stroke-width": 1.35
            }));
            S.richText(lg, {
              x: dc.x + 10, y: 642, w: dc.w - 20, h: 24,
              text: dc.title, fontSize: 13.0, weight: 700, color: dc.col, align: "center"
            });
            S.tex(lg, {
              x: dc.x + 8, y: 668, w: dc.w - 16, h: 36,
              tex: dc.tex, fontSize: 16.5, color: P.navy, align: "center"
            });
            S.richText(lg, {
              x: dc.x + 10, y: 714, w: dc.w - 20, h: 26,
              text: dc.sub, fontSize: 12.2, weight: 600, color: P.slate, align: "center"
            });
          });

          /* ---------- 中间轻量分隔线 ---------- */
          g.appendChild(S.el("line", {
            x1: 874, y1: 160, x2: 874, y2: 752, stroke: "#E2E8F0", "stroke-width": 1.2
          }));

          /* ---------- 右侧开放舞台：OOD 演化发散曲线 + 实时偏差仪表 ---------- */
          const rg = S.el("g", { opacity: rightOp });
          g.appendChild(rg);

          S.richText(rg, {
            x: 892, y: 156, w: 410, h: 34,
            text: "自举演化：$\\max_a \\hat{Q}_k$ 与真实最优 $Q^\\star$ 对照",
            fontSize: 18.0, weight: 800, color: P.navy
          });
          mathPill(rg, S, {
            x: 1546, y: 173, w: 204, h: 28, anchor: "end",
            text: `当前轮次 $k = ${kRound} / ${B1_MAX_K}$`,
            color: isOnline ? P.green : P.red, bg: isOnline ? P.greenPale : P.redPale, fontSize: 12.8
          });

          // 右上发散曲线容器 (x: 892..1546, y: 202..526)
          const divHot = hKey === "gap" || stepFocus === "avalanche" || stepFocus === "falsify";
          rg.appendChild(S.el("rect", {
            x: 892, y: 202, width: 654, height: 324, rx: 12,
            fill: P.white, stroke: divHot ? (isOnline ? P.green : P.red) : "#CBD5E1",
            "stroke-width": divHot ? 1.8 : 1.25
          }));

          const rpx = 954, rpy = 236, rpw = 556, rph = 232;
          const rsx = k => rpx + (clampVal(k, 0, B1_MAX_K) / B1_MAX_K) * rpw;
          const rsy = v => rpy + rph - (clampVal(v, 0, 6.2) / 6.2) * rph;

          [0, 1, 2, 3, 4, 5, 6].forEach(yv => {
            const yy = rsy(yv);
            rg.appendChild(S.el("line", {
              x1: rpx, y1: yy, x2: rpx + rpw, y2: yy,
              stroke: yv === 0 ? P.slate : "#E2E8F0", "stroke-width": yv === 0 ? 1.5 : 1
            }));
            S.mathLabel(rg, {
              x: rpx - 8, y: yy, tex: String(yv),
              size: 12.0, color: P.subtle, anchor: "end", w: 32, h: 20
            });
          });
          [0, 3, 6, 9, 12].forEach(kv => {
            const xx = rsx(kv);
            rg.appendChild(S.el("line", {
              x1: xx, y1: rpy, x2: xx, y2: rpy + rph,
              stroke: kv === 0 ? P.slate : "#F1F5F9", "stroke-width": kv === 0 ? 1.5 : 1
            }));
            S.mathLabel(rg, {
              x: xx, y: rpy + rph + 16, tex: String(kv),
              size: 12.0, color: P.slate, anchor: "middle", w: 34, h: 20
            });
          });
          S.richText(rg, {
            x: rpx + rpw / 2 - 120, y: rpy + rph + 28, w: 240, h: 22,
            text: "Bellman 自举轮次 $k$（可拖动圆点）",
            fontSize: 12.8, weight: 700, color: P.slate, align: "center"
          });

          // 真实最优参考虚线 y = Q*(a*)
          const yTrueRef = rsy(sys.trueBestQ);
          rg.appendChild(S.el("line", {
            x1: rpx, y1: yTrueRef, x2: rpx + rpw, y2: yTrueRef,
            stroke: P.slate, "stroke-width": 2.0, "stroke-dasharray": "7 4"
          }));
          S.mathLabel(rg, {
            x: rpx + rpw - 4, y: yTrueRef + 14,
            tex: `Q^\\star(s,a^\\star) = ${sys.trueBestQ.toFixed(2)}`,
            size: 12.2, color: P.slate, anchor: "end", w: 148, h: 20
          });

          // 在线证伪触发垂线 k = 3
          if (isOnline) {
            const xProbe = rsx(B1_PROBE_K);
            rg.appendChild(S.el("line", {
              x1: xProbe, y1: rpy, x2: xProbe, y2: rpy + rph,
              stroke: P.green, "stroke-width": 1.6, "stroke-dasharray": "5 4", opacity: 0.75
            }));
            mathPill(rg, S, {
              x: xProbe + 6, y: rpy + 18, w: 146, h: 22, anchor: "start",
              text: "$k=3$ 在线执行证伪", color: P.green, bg: P.greenPale, fontSize: 11.6
            });
          }

          // 绘制离线发散曲线（红色）与在线证伪曲线（绿色）
          const offCurveD = polylinePath(sys.offMaxCurve.map(pt => [rsx(pt[0]), rsy(pt[1])]));
          const onCurveD = polylinePath(sys.onMaxCurve.map(pt => [rsx(pt[0]), rsy(pt[1])]));

          rg.appendChild(S.el("path", {
            d: offCurveD, fill: "none", stroke: P.red,
            "stroke-width": isOnline ? 2.0 : 3.6,
            "stroke-dasharray": isOnline ? "6 4" : undefined,
            opacity: isOnline ? 0.45 : 1.0, "stroke-linecap": "round"
          }));
          rg.appendChild(S.el("path", {
            d: onCurveD, fill: "none", stroke: P.green,
            "stroke-width": isOnline ? 3.6 : 2.0,
            "stroke-dasharray": isOnline ? undefined : "6 4",
            opacity: isOnline ? 1.0 : 0.48, "stroke-linecap": "round"
          }));

          // 右上角曲线图例
          S.mathLabel(rg, {
            x: rpx + rpw - 6, y: rpy + 16, tex: "\\text{离线自举（发散）}",
            size: 12.0, color: P.red, anchor: "end", w: 136, h: 20
          });
          S.mathLabel(rg, {
            x: rpx + rpw - 6, y: rpy + 36, tex: "\\text{在线证伪（收敛）}",
            size: 12.0, color: P.green, anchor: "end", w: 136, h: 20
          });

          // 当前轮次 k 垂线与直接可拖动手柄
          const curCurve = isOnline ? sys.onMaxCurve : sys.offMaxCurve;
          const k0 = Math.floor(kVal);
          const k1 = Math.min(B1_MAX_K, k0 + 1);
          const curMaxQ = lerpVal(curCurve[k0][1], curCurve[k1][1], kVal - k0);
          const dhx = rsx(kVal);
          const dhy = rsy(curMaxQ);

          rg.appendChild(S.el("line", {
            x1: dhx, y1: dhy, x2: dhx, y2: rpy + rph,
            stroke: isOnline ? P.green : P.red, "stroke-width": 1.5, "stroke-dasharray": "4 4", opacity: 0.7
          }));

          // 防溢出浮动读数盒
          const fbx = clampVal(dhx > rpx + rpw * 0.56 ? dhx - 178 : dhx + 18, rpx + 8, rpx + rpw - 172);
          const fby = clampVal(dhy > rpy + 80 ? dhy - 56 : dhy + 16, rpy + 42, rpy + rph - 52);
          rg.appendChild(S.el("rect", {
            x: fbx, y: fby, width: 162, height: 46, rx: 8,
            fill: "rgba(255,255,255,0.96)", stroke: isOnline ? P.green : P.red, "stroke-width": 1.4,
            filter: "url(#rlm-shadow)"
          }));
          S.tex(rg, {
            x: fbx + 4, y: fby + 2, w: 154, h: 21,
            tex: `k=${kRound},\\;\\max\\hat{Q}=${curMaxQ.toFixed(2)}`,
            fontSize: 12.4, color: isOnline ? P.green : P.red, align: "center"
          });
          S.tex(rg, {
            x: fbx + 4, y: fby + 23, w: 154, h: 20,
            tex: `\\max\\hat{Q}-Q^\\star=${fmtSigned(curMaxQ - sys.trueBestQ, 2)}`,
            fontSize: 11.6, color: P.slate, align: "center"
          });

          S.draggable(rg, {
            id: "ch12-b1-iter",
            x: dhx, y: dhy, r: 11.5,
            color: isOnline ? P.green : P.red,
            pulse: !isThumb && (stepFocus === "free" || stepFocus === "avalanche"),
            ctx,
            onDrag(svgX) {
              const rawK = clampVal(((svgX - rpx) / rpw) * B1_MAX_K, 0, B1_MAX_K);
              const snapped = Math.round(rawK);
              params.iter = snapped;
              sim.dispIter = snapped;
              sim.userOverride = true;
              syncDockSlider(0, snapped, String(snapped));
            }
          });

          // 右下方实时外推偏差仪表 + 机理要点盒 (x: 892..1546, y: 540..752)
          rg.appendChild(S.el("rect", {
            x: 892, y: 540, width: 654, height: 212, rx: 12,
            fill: "#F8FAFC", stroke: "#CBD5E1", "stroke-width": 1.25
          }));
          S.richText(rg, {
            x: 912, y: 552, w: 400, h: 26,
            text: "实时外推高估量表（$|\\hat{Q}_k(\\hat{a}_k) - Q^\\star(\\hat{a}_k)|$）",
            fontSize: 14.2, weight: 800, color: P.navy
          });
          const severity = clampVal(Math.abs(overGap) / 5.5, 0, 1);
          const gaugeCol = severity < 0.14 ? P.green : (severity < 0.42 ? P.gold : P.red);
          mathPill(rg, S, {
            x: 1528, y: 564, w: 162, h: 24, anchor: "end",
            text: severity < 0.14 ? "状态：安全可信" : (severity < 0.42 ? "状态：外推偏高" : "状态：雪崩失控"),
            color: gaugeCol, bg: severity < 0.14 ? P.greenPale : (severity < 0.42 ? P.goldPale : P.redPale),
            fontSize: 12.2
          });

          // 水平进度仪表槽
          const gx0 = 912, gy0 = 588, gw0 = 614, gh0 = 20;
          rg.appendChild(S.el("rect", {
            x: gx0, y: gy0, width: gw0, height: gh0, rx: 10,
            fill: "#E2E8F0"
          }));
          rg.appendChild(S.el("rect", {
            x: gx0, y: gy0, width: Math.max(12, gw0 * severity), height: gh0, rx: 10,
            fill: gaugeCol
          }));
          S.mathLabel(rg, {
            x: gx0 + gw0 - 2, y: gy0 + 32,
            tex: `\\text{当前偏差 } \\Delta_${kRound} = ${Math.abs(overGap).toFixed(2)}`,
            size: 12.5, color: gaugeCol, anchor: "end", w: 170, h: 20
          });
          S.mathLabel(rg, {
            x: gx0, y: gy0 + 32,
            tex: "0.00\\;(\\text{无偏})", size: 12.0, color: P.subtle, anchor: "start", w: 96, h: 20
          });

          // 机理精炼对比（两行纯净 KaTeX 文本，留足呼吸感）
          S.richText(rg, {
            x: 912, y: 642, w: 616, h: 48,
            text: "• 离线冻结数据集 $\\mathcal{D}$：回归损失仅约束支撑内动作，无样本处的 $\\max_{a'}\\hat{Q}_k$ 无法被环境反驳，误差沿自举逐轮滚大。",
            fontSize: 13.4, weight: 600, color: P.ink, lineHeight: 1.44
          });
          S.richText(rg, {
            x: 912, y: 696, w: 616, h: 48,
            text: "• 在线试错纠偏：只需执行一次高估动作 $a_{\\mathrm{OOD}}$ 并观察低回报，TD 误差即刻变负，迅速击碎虚假尖峰并恢复最优策略。",
            fontSize: 13.4, weight: 600, color: P.teal, lineHeight: 1.44
          });

          /* ---------- 底部联动 KaTeX 公式条 (y: 774..834) ---------- */
          S.linkedEq(g, {
            x: 56, y: 774, w: 1488, h: 60, fontSize: 16.4, ctx,
            tokens: [
              { tex: "Y_k = r + \\gamma", key: "target", color: P.brand, bg: P.pale, w: 168 },
              { tex: "\\max_{a' \\in \\mathcal{A}} \\hat{Q}_k(s', a')", key: "oodmax", color: P.red, bg: P.redPale, w: 214 },
              { tex: "\\quad\\Longrightarrow\\quad", w: 82 },
              { tex: "\\Delta_k = \\hat{Q}_k(\\hat{a}_k) - Q^\\star(\\hat{a}_k)", key: "gap", color: P.gold, bg: P.goldPale, w: 288 },
              { tex: "\\quad", w: 28 },
              { tex: "\\hat{a}_k \\notin \\mathrm{supp}(\\mu)", key: "supp", color: P.green, bg: P.greenPale, w: 196 }
            ]
          });
        }
      },

      /* ====================================================================
         节拍 2（算法）：行为克隆、朴素离线 Q、CQL 保守惩罚与 IQL 隐式分位数对照
         ==================================================================== */
      {
        tag: "算法",
        shortTitle: "BC / CQL / IQL 对照",
        title: "离线策略改进对照：$\\mathrm{BC}$、朴素离线 $Q$、$\\mathrm{CQL}$ 保守惩罚与 $\\mathrm{IQL}$ 隐式分位数",
        core: "$\\mathrm{CQL}$ 以 $\\alpha_{\\mathrm{CQL}}$ 主动压低 $\\mathrm{OOD}$ 估值，$\\mathrm{IQL}$ 借非对称分位数 $\\tau$ 在样本内逼近上界实现零 $\\mathrm{OOD}$ 查询",
        caption: "在同一多峰次优离线数据上，依次剖析 BC 与朴素离线 Q 的困境、CQL 保守压低与 IQL 样本内期望分位数回归，并可拖动 $\\alpha_{\\mathrm{CQL}}$ 与 $\\tau$ 手柄实时对照。",
        steps: [
          {
            short: "$\\mathrm{BC}$ 与朴素离线 $Q$ 的两难困境",
            focus: "bc_naive",
            duration: 6.8,
            caption: "静态行为数据 72% 集中在左侧次优峰 $a\\approx -0.32$，28% 覆盖右侧高回报峰 $a\\approx 0.42$。$\\mathrm{BC}$ 只能停留在左众数无法拼接优段；朴素离线 $Q$ 虽试图超越 $\\mu$，却跳入右侧 $\\mathrm{OOD}$ 虚高陷阱导致真实回报崩塌。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.currentFocus = "bc_naive";
              sim.dispAlpha = 0.05;
              sim.dispTau = 0.55;
              params.alpha = 0.05;
              params.tau = 0.55;
              params.focusAlg = "naive";
              syncDockSlider(0, 0.05, "0.05");
              syncDockSlider(1, 0.55, "0.55");
              syncDockToggle(0, 2);
            }
          },
          {
            short: "$\\mathrm{CQL}$ 保守惩罚主动压低 $\\mathrm{OOD}$",
            focus: "cql",
            duration: 7.2,
            caption: "增大 $\\mathrm{CQL}$ 保守权重 $\\alpha_{\\mathrm{CQL}}$：$0.05 \\to 1.00$。正则项 $\\alpha_{\\mathrm{CQL}}(\\ln\\sum_a e^Q - \\mathbb{E}_\\mu[Q])$ 把无样本 $\\mathrm{OOD}$ 尖峰压到支撑下方，使贪心动作精准锁定支撑内高回报峰 $a^\\star \\approx 0.42$。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.currentFocus = "cql";
              sim.dispAlpha = 0.05;
              sim.dispTau = 0.80;
              params.alpha = 1.00;
              params.tau = 0.80;
              params.focusAlg = "cql";
              syncDockSlider(1, 0.80, "0.80");
              syncDockToggle(0, 3);
            }
          },
          {
            short: "$\\mathrm{IQL}$ 非对称期望分位数零 $\\mathrm{OOD}$ 查询",
            focus: "iql",
            duration: 7.4,
            caption: "聚焦右侧非对称损失 $L_2^\\tau(u) = |\\tau - \\mathbb{I}(u<0)|u^2$：将 $\\tau$ 从 $0.50$（均值）调高至 $0.90$，右翼权重抬升把 $V_\\tau(s)$ 严格拉向支撑内上包络，全程 $0$ 次 $\\mathrm{OOD}$ 查询即提取出高回报策略。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.currentFocus = "iql";
              sim.dispAlpha = 1.00;
              sim.dispTau = 0.50;
              params.alpha = 1.00;
              params.tau = 0.90;
              params.focusAlg = "iql";
              syncDockSlider(0, 1.00, "1.00");
              syncDockToggle(0, 4);
            }
          },
          {
            short: "自由点击算法卡片与拖动 $\\alpha_{\\mathrm{CQL}}, \\tau$",
            focus: "free",
            duration: 7.0,
            caption: "自由探索模式：点击上方四张算法卡片切换焦点，向左下轨道拖动 $\\alpha_{\\mathrm{CQL}}$ 检验欠保守与过保守权衡，或在右上损失曲线上直接上下拖动 $\\tau$ 手柄。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.currentFocus = "free";
              params.alpha = 1.00;
              params.tau = 0.85;
              params.focusAlg = "all";
              sim.dispAlpha = 1.00;
              sim.dispTau = 0.85;
              syncDockSlider(0, 1.00, "1.00");
              syncDockSlider(1, 0.85, "0.85");
              syncDockToggle(0, 0);
            }
          }
        ],
        controls: [
          {
            id: "alpha",
            type: "slider",
            label: "$\\mathrm{CQL}$ 保守权重 $\\alpha_{\\mathrm{CQL}}$",
            min: 0.00, max: 2.50, step: 0.05, default: 1.00,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "tau",
            type: "slider",
            label: "$\\mathrm{IQL}$ 分位数 $\\tau$",
            min: 0.50, max: 0.95, step: 0.05, default: 0.85,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "focusAlg",
            type: "toggle",
            label: "聚焦算法",
            options: [
              { value: "all", label: "全部对照" },
              { value: "bc", label: "$\\mathrm{BC}$" },
              { value: "naive", label: "朴素 $Q$" },
              { value: "cql", label: "$\\mathrm{CQL}$" },
              { value: "iql", label: "$\\mathrm{IQL}$" }
            ],
            default: "all"
          }
        ],
        sim: {
          init(params) {
            return {
              dispAlpha: params.alpha,
              dispTau: params.tau,
              stepClock: 0,
              currentFocus: "bc_naive",
              userOverride: false
            };
          },
          step(sim, dt, params, stepInfo) {
            if (!sim) return;
            const safeDt = Math.min(0.06, Math.max(0.001, dt));
            const focus = (stepInfo && stepInfo.stepFocus) || sim.currentFocus || "free";
            sim.stepClock += safeDt;

            if (!sim.userOverride) {
              if (focus === "cql") {
                const u = easeInOutCubic(sim.stepClock / 4.8);
                sim.dispAlpha = lerpVal(0.05, 1.05, u);
                const sn = Math.round(sim.dispAlpha * 20) / 20;
                if (Math.abs(params.alpha - sn) > 0.01) {
                  params.alpha = sn;
                  syncDockSlider(0, sn, sn.toFixed(2));
                }
              } else if (focus === "iql") {
                const u = easeInOutCubic(sim.stepClock / 4.8);
                sim.dispTau = lerpVal(0.50, 0.90, u);
                const sn = Math.round(sim.dispTau * 20) / 20;
                if (Math.abs(params.tau - sn) > 0.01) {
                  params.tau = sn;
                  syncDockSlider(1, sn, sn.toFixed(2));
                }
              } else {
                sim.dispAlpha += (params.alpha - sim.dispAlpha) * Math.min(1, safeDt * 6.0);
                sim.dispTau += (params.tau - sim.dispTau) * Math.min(1, safeDt * 6.0);
              }
            } else {
              sim.dispAlpha += (params.alpha - sim.dispAlpha) * Math.min(1, safeDt * 7.5);
              sim.dispTau += (params.tau - sim.dispTau) * Math.min(1, safeDt * 7.5);
            }
          },
          onParamChange(sim, key, params) {
            if (!sim) return;
            sim.userOverride = true;
            if (key === "alpha") sim.dispAlpha = params.alpha;
            if (key === "tau") sim.dispTau = params.tau;
          }
        },
        render(g, progress, params, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const isThumb = !!ctx.isThumbnail;
          const sim = ctx.sim || { dispAlpha: params.alpha, dispTau: params.tau, stepClock: 4, userOverride: true };
          const stepFocus = isThumb ? "free" : (ctx.stepFocus || "free");
          const hKey = ctx.hoverKey || null;

          const alpha = isThumb ? 1.00 : clampVal(sim.dispAlpha, 0, 2.50);
          const tau = isThumb ? 0.85 : clampVal(sim.dispTau, 0.50, 0.95);
          const focusAlg = isThumb ? "all" : (params.focusAlg || "all");

          const L = computeBeat2Landscape(alpha, tau);

          const isHL = alg => {
            if (hKey === "cql") return alg === "cql";
            if (hKey === "iql" || hKey === "expectile") return alg === "iql";
            return focusAlg === "all" || focusAlg === alg;
          };

          /* ---------- 左侧开放舞台：四算法聚焦卡 + 一维多峰地形 + CQL 权重轨道 ---------- */
          S.richText(g, {
            x: 56, y: 156, w: 500, h: 32,
            text: "同一多峰静态数据 $\\mathcal{D}$ 上的四种离线策略地形",
            fontSize: 18.0, weight: 800, color: P.navy
          });
          mathPill(g, S, {
            x: 860, y: 171, w: 236, h: 26, anchor: "end",
            text: `支撑内最优 $Q^\\star_{\\mathrm{in}} = ${L.optInQ.toFixed(2)}$`,
            color: P.teal, bg: P.tealPale, fontSize: 12.6
          });

          // 4 张可点击算法聚焦卡片 (y: 196..252)
          const algCards = [
            { id: "bc", optIdx: 1, title: "行为克隆 $\\mathrm{BC}$", sub: `滞留左峰 $a=${L.aBc.toFixed(2)}$`, col: P.gold, bg: P.goldPale },
            { id: "naive", optIdx: 2, title: "朴素离线 $Q$", sub: `跳入 $\\mathrm{OOD}$ $a=${L.aNaive.toFixed(2)}$`, col: P.red, bg: P.redPale },
            { id: "cql", optIdx: 3, title: "$\\mathrm{CQL}$ 保守惩罚", sub: `$\\alpha=${alpha.toFixed(2)}\\to a=${L.aCql.toFixed(2)}$`, col: P.brand, bg: P.pale },
            { id: "iql", optIdx: 4, title: "$\\mathrm{IQL}$ 隐式分位数", sub: `$\\tau=${tau.toFixed(2)}\\to a=${L.aIql.toFixed(2)}$`, col: P.teal, bg: P.tealPale }
          ];
          algCards.forEach((ac, idx) => {
            const cx = 56 + idx * 204;
            const cw = 192;
            const active = focusAlg === ac.id;
            const dim = focusAlg !== "all" && !active;
            const cg = S.el("g", { opacity: dim ? 0.48 : 1.0 });
            cg.appendChild(S.el("rect", {
              x: cx, y: 196, width: cw, height: 54, rx: 10,
              fill: active ? ac.bg : P.white,
              stroke: ac.col, "stroke-width": active ? 2.2 : 1.2,
              "stroke-opacity": active ? 1 : 0.45
            }));
            S.richText(cg, {
              x: cx + 6, y: 202, w: cw - 12, h: 22,
              text: ac.title, fontSize: 13.0, weight: 800, color: ac.col, align: "center"
            });
            S.richText(cg, {
              x: cx + 6, y: 225, w: cw - 12, h: 20,
              text: ac.sub, fontSize: 11.8, weight: 600, color: P.slate, align: "center"
            });
            S.clickable(cg, () => {
              const nextAlg = focusAlg === ac.id ? "all" : ac.id;
              params.focusAlg = nextAlg;
              sim.userOverride = true;
              syncDockToggle(0, nextAlg === "all" ? 0 : ac.optIdx);
              if (ctx.rerender) ctx.rerender();
            });
            g.appendChild(cg);
          });

          // 1D 连续动作地形主图 (x: 56..860, y: 262..644)
          g.appendChild(S.el("rect", {
            x: 56, y: 262, width: 804, height: 382, rx: 12,
            fill: P.white, stroke: "#CBD5E1", "stroke-width": 1.25
          }));

          const px = 112, py = 294, pw = 724, ph = 298;
          const yMin = -1.2, yMax = 3.6;
          const sx = a => px + ((clampVal(a, -1, 1) + 1) / 2) * pw;
          const sy = v => py + ph - ((clampVal(v, yMin, yMax) - yMin) / (yMax - yMin)) * ph;

          const xSL = sx(B2_SUPP_LO), xSR = sx(B2_SUPP_HI);
          g.appendChild(S.el("rect", { x: px, y: py, width: xSL - px, height: ph, fill: P.redPale, "fill-opacity": 0.48 }));
          g.appendChild(S.el("rect", { x: xSL, y: py, width: xSR - xSL, height: ph, fill: P.greenPale, "fill-opacity": 0.56 }));
          g.appendChild(S.el("rect", { x: xSR, y: py, width: px + pw - xSR, height: ph, fill: P.redPale, "fill-opacity": 0.48 }));
          [xSL, xSR].forEach(bx => {
            g.appendChild(S.el("line", {
              x1: bx, y1: py, x2: bx, y2: py + ph,
              stroke: P.green, "stroke-width": 1.6, "stroke-dasharray": "6 4", opacity: 0.72
            }));
          });

          S.richText(g, {
            x: px + 4, y: py + 5, w: xSL - px - 8, h: 22,
            text: "$\\mathrm{OOD}$", fontSize: 12.2, weight: 700, color: P.red, align: "center"
          });
          S.richText(g, {
            x: xSL + 6, y: py + 5, w: xSR - xSL - 12, h: 22,
            text: "多峰行为支撑 $\\mathrm{supp}(\\mu) = [-0.62, 0.62]$",
            fontSize: 12.8, weight: 800, color: P.green, align: "center"
          });
          S.richText(g, {
            x: xSR + 4, y: py + 5, w: px + pw - xSR - 8, h: 22,
            text: "$\\mathrm{OOD}$", fontSize: 12.2, weight: 700, color: P.red, align: "center"
          });

          // 网格线与刻度
          [-1, 0, 1, 2, 3].forEach(yv => {
            const yy = sy(yv);
            g.appendChild(S.el("line", {
              x1: px, y1: yy, x2: px + pw, y2: yy,
              stroke: yv === 0 ? P.slate : "#E2E8F0", "stroke-width": yv === 0 ? 1.5 : 1
            }));
            S.mathLabel(g, {
              x: px - 8, y: yy, tex: yv.toFixed(0),
              size: 12.0, color: P.subtle, anchor: "end", w: 36, h: 20
            });
          });
          [-1, -0.5, 0, 0.5, 1].forEach(av => {
            S.mathLabel(g, {
              x: sx(av), y: py + ph + 15, tex: av.toFixed(1),
              size: 12.0, color: P.slate, anchor: "middle", w: 42, h: 20
            });
          });
          g.appendChild(S.el("line", { x1: px, y1: py, x2: px, y2: py + ph, stroke: P.slate, "stroke-width": 1.6 }));
          g.appendChild(S.el("line", { x1: px, y1: py + ph, x2: px + pw, y2: py + ph, stroke: P.slate, "stroke-width": 1.6 }));
          S.richText(g, {
            x: px + pw / 2 - 140, y: py + ph + 26, w: 280, h: 22,
            text: "连续动作 $a \\in [-1, 1]$（圆点标示真实回报 $Q^\\star$）",
            fontSize: 12.5, weight: 700, color: P.slate, align: "center"
          });

          // 多峰行为密度阴影 μ(a|s)（左高右低）与样本点
          const baseY = sy(0);
          const muIn = L.ptsMu.filter(pt => pt[0] >= B2_SUPP_LO && pt[0] <= B2_SUPP_HI);
          if (muIn.length >= 2) {
            const muD = `M ${sx(muIn[0][0]).toFixed(1)} ${baseY.toFixed(1)} ` +
              muIn.map(pt => `L ${sx(pt[0]).toFixed(1)} ${sy(pt[1] * 0.88).toFixed(1)}`).join(" ") +
              ` L ${sx(muIn[muIn.length - 1][0]).toFixed(1)} ${baseY.toFixed(1)} Z`;
            g.appendChild(S.el("path", {
              d: muD, fill: P.greenLight, "fill-opacity": 0.22,
              stroke: P.green, "stroke-width": 1.2, "stroke-opacity": 0.55
            }));
          }
          B2_SAMPLES.forEach(sp => {
            g.appendChild(S.el("circle", {
              cx: sx(sp.a), cy: sy(sp.q), r: 3.1,
              fill: P.green, stroke: P.white, "stroke-width": 0.9, opacity: 0.72
            }));
          });

          // 曲线绘制：真实 Q*、朴素 Q、CQL Q、IQL V_τ
          g.appendChild(S.el("path", {
            d: polylinePath(L.ptsTrue.map(pt => [sx(pt[0]), sy(pt[1])])),
            fill: "none", stroke: P.slate, "stroke-width": 2.4, "stroke-dasharray": "7 4"
          }));

          const naiveOp = isHL("naive") ? 0.95 : 0.24;
          g.appendChild(S.el("path", {
            d: polylinePath(L.ptsNaive.map(pt => [sx(pt[0]), sy(pt[1])])),
            fill: "none", stroke: P.redLight,
            "stroke-width": isHL("naive") ? 2.8 : 1.8, "stroke-dasharray": "5 4",
            opacity: naiveOp
          }));

          const cqlOp = isHL("cql") ? 1.0 : 0.25;
          g.appendChild(S.el("path", {
            d: polylinePath(L.ptsCql.map(pt => [sx(pt[0]), sy(pt[1])])),
            fill: "none", stroke: P.brand,
            "stroke-width": isHL("cql") ? 3.8 : 2.2,
            opacity: cqlOp, "stroke-linecap": "round"
          }));

          // 若 CQL 正在压低 OOD，画向下的蓝色保守惩罚箭头
          if (alpha > 0.12 && isHL("cql")) {
            const xO = sx(B2_A_OOD);
            const yTopO = sy(L.ptsNaive[Math.round(((B2_A_OOD + 1) / 2) * 160)][1]);
            const yBotO = sy(L.ptsCql[Math.round(((B2_A_OOD + 1) / 2) * 160)][1]);
            if (yBotO - yTopO > 22) {
              g.appendChild(S.el("line", {
                x1: xO, y1: yTopO + 6, x2: xO, y2: yBotO - 8,
                stroke: P.brand, "stroke-width": 2.6, "marker-end": "url(#arr-brand)"
              }));
              S.mathLabel(g, {
                x: xO - 10, y: (yTopO + yBotO) * 0.5,
                tex: `-\\alpha_{\\mathrm{CQL}}`, size: 12.6, color: P.brand, anchor: "end", w: 68, h: 20,
                bg: "rgba(255,255,255,0.9)", rx: 4
              });
            }
          }

          // IQL 水平期望分位数线 V_τ(s)：严格仅画在 [xSL, xSR] 支撑内部
          const iqlOp = isHL("iql") ? 1.0 : 0.26;
          const yIql = sy(L.vIql);
          g.appendChild(S.el("line", {
            x1: xSL + 2, y1: yIql, x2: xSR - 2, y2: yIql,
            stroke: P.teal, "stroke-width": isHL("iql") ? 3.4 : 2.2, opacity: iqlOp
          }));
          if (iqlOp > 0.5) {
            S.mathLabel(g, {
              x: xSL + 8, y: clampVal(yIql - 13, py + 34, py + ph - 26),
              tex: `V_{\\tau}=${L.vIql.toFixed(2)}\\;(\\text{零}\\,\\mathrm{OOD})`,
              size: 12.2, color: P.teal, anchor: "start", w: 158, h: 22,
              bg: "rgba(240,253,250,0.94)", border: P.teal, rx: 5
            });
          }

          // 四种策略在真实 Q* 曲线上的最终落点（错开标签防重叠）
          const markers = [
            { id: "bc",    lbl: "\\mathrm{BC}",  a: L.aBc,    q: L.rBc,          col: P.gold,  dy: 22,  dx: 0 },
            { id: "naive", lbl: "\\text{朴素}",  a: L.aNaive, q: L.rNaive,       col: P.red,   dy: 20,  dx: 0 },
            { id: "cql",   lbl: "\\mathrm{CQL}", a: L.aCql,   q: L.rCql,         col: P.brand, dy: -22, dx: -22 },
            { id: "iql",   lbl: "\\mathrm{IQL}", a: L.aIql,   q: b2QTrue(L.aIql), col: P.teal,  dy: -22, dx: 24 }
          ];
          markers.forEach(mk => {
            const op = isHL(mk.id) ? 1.0 : 0.22;
            const mx = sx(mk.a), my = sy(mk.q);
            g.appendChild(S.el("line", {
              x1: mx, y1: py + ph, x2: mx, y2: my,
              stroke: mk.col, "stroke-width": 1.6, "stroke-dasharray": "4 3", opacity: op * 0.85
            }));
            g.appendChild(S.el("circle", {
              cx: mx, cy: my, r: isHL(mk.id) ? 7.5 : 5.5,
              fill: mk.col, stroke: P.white, "stroke-width": 2.2, opacity: op
            }));
            if (op > 0.5) {
              S.mathLabel(g, {
                x: clampVal(mx + mk.dx, px + 36, px + pw - 36),
                y: clampVal(my + mk.dy, py + 34, py + ph - 14),
                tex: mk.lbl, size: 12.0, color: mk.col, anchor: "middle", w: 54, h: 20,
                bg: "rgba(255,255,255,0.92)", rx: 4
              });
            }
          });

          // 左下角 CQL 保守权重 α_CQL 交互式三区间滑轨 (x: 56..860, y: 658..752)
          const railBoxHot = hKey === "cql" || stepFocus === "cql";
          g.appendChild(S.el("rect", {
            x: 56, y: 658, width: 804, height: 94, rx: 12,
            fill: "#F8FAFC", stroke: railBoxHot ? P.brand : "#CBD5E1",
            "stroke-width": railBoxHot ? 1.8 : 1.25
          }));
          S.richText(g, {
            x: 74, y: 666, w: 460, h: 24,
            text: "直接拖动 $\\mathrm{CQL}$ 保守权重 $\\alpha_{\\mathrm{CQL}} \\in [0, 2.50]$ 观察三段权衡",
            fontSize: 13.4, weight: 800, color: P.navy
          });
          const cqlStatusTxt = L.cqlIsOod
            ? "欠保守：$\\mathrm{OOD}$ 尖峰仍占优"
            : L.cqlOverCons
              ? "过保守：滑回高频次优左峰"
              : "适度保守：精准锁定支撑内最优";
          const cqlStatusCol = L.cqlIsOod ? P.red : (L.cqlOverCons ? P.gold : P.brand);
          const cqlStatusBg = L.cqlIsOod ? P.redPale : (L.cqlOverCons ? P.goldPale : P.pale);
          mathPill(g, S, {
            x: 842, y: 678, w: 230, h: 24, anchor: "end",
            text: cqlStatusTxt, color: cqlStatusCol, bg: cqlStatusBg, fontSize: 12.0
          });

          const rX = 96, rW = 720, rY = 714;
          const rSx = v => rX + (clampVal(v, 0, 2.5) / 2.5) * rW;
          // 三段色带：欠保守 [0, 0.38]，黄金区间 [0.38, 1.80]，过保守 [1.80, 2.50]
          g.appendChild(S.el("rect", { x: rX, y: rY - 6, width: rSx(0.38) - rX, height: 12, rx: 6, fill: P.redPale, stroke: P.red, "stroke-opacity": 0.4 }));
          g.appendChild(S.el("rect", { x: rSx(0.38), y: rY - 6, width: rSx(1.80) - rSx(0.38), height: 12, rx: 3, fill: P.pale, stroke: P.brand, "stroke-opacity": 0.45 }));
          g.appendChild(S.el("rect", { x: rSx(1.80), y: rY - 6, width: rX + rW - rSx(1.80), height: 12, rx: 6, fill: P.goldPale, stroke: P.gold, "stroke-opacity": 0.45 }));

          S.richText(g, { x: rX, y: rY + 12, w: rSx(0.38) - rX + 20, h: 20, text: "欠保守", fontSize: 11.5, weight: 700, color: P.red, align: "center" });
          S.richText(g, { x: rSx(0.38), y: rY + 12, w: rSx(1.80) - rSx(0.38), h: 20, text: "黄金保守区（压制 $\\mathrm{OOD}$ 且保住右峰）", fontSize: 11.8, weight: 700, color: P.brand, align: "center" });
          S.richText(g, { x: rSx(1.80), y: rY + 12, w: rX + rW - rSx(1.80), h: 20, text: "过保守", fontSize: 11.5, weight: 700, color: P.gold, align: "center" });

          const axH = rSx(alpha);
          S.draggable(g, {
            id: "ch12-b2-alpha",
            x: axH, y: rY, r: 11,
            color: cqlStatusCol,
            pulse: !isThumb && (stepFocus === "cql" || stepFocus === "free"),
            ctx,
            onDrag(svgX) {
              const raw = clampVal(((svgX - rX) / rW) * 2.50, 0, 2.50);
              const sn = Math.round(raw * 20) / 20;
              params.alpha = sn;
              sim.dispAlpha = sn;
              sim.userOverride = true;
              syncDockSlider(0, sn, sn.toFixed(2));
            }
          });
          S.mathLabel(g, {
            x: clampVal(axH, rX + 46, rX + rW - 46), y: rY - 20,
            tex: `\\alpha_{\\mathrm{CQL}} = ${alpha.toFixed(2)}`,
            size: 12.2, color: cqlStatusCol, anchor: "middle", w: 108, h: 20
          });

          /* ---------- 中间轻量分隔线 ---------- */
          g.appendChild(S.el("line", {
            x1: 874, y1: 160, x2: 874, y2: 752, stroke: "#E2E8F0", "stroke-width": 1.2
          }));

          /* ---------- 右侧开放舞台：IQL 非对称期望分位数损失 + 四算法表现对比 ---------- */
          const rgOp = stepFocus === "bc_naive" ? 0.65 : 1.0;
          const rg = S.el("g", { opacity: rgOp });
          g.appendChild(rg);

          // 右上：IQL 非对称期望分位数损失曲线 L_2^τ(u) (x: 892..1546, y: 156..464)
          S.richText(rg, {
            x: 892, y: 156, w: 430, h: 32,
            text: "$\\mathrm{IQL}$ 非对称期望分位数损失 $L_2^\\tau(u)$",
            fontSize: 18.0, weight: 800, color: P.navy
          });
          mathPill(rg, S, {
            x: 1546, y: 171, w: 214, h: 26, anchor: "end",
            text: `上下拖动绿点调节 $\\tau = ${tau.toFixed(2)}$`,
            color: P.teal, bg: P.tealPale, fontSize: 12.4
          });

          const expHot = hKey === "iql" || hKey === "expectile" || stepFocus === "iql";
          rg.appendChild(S.el("rect", {
            x: 892, y: 196, width: 654, height: 266, rx: 12,
            fill: P.white, stroke: expHot ? P.teal : "#CBD5E1",
            "stroke-width": expHot ? 1.8 : 1.25
          }));

          const epx = 950, epy = 222, epw = 564, eph = 192;
          const esx = u => epx + ((clampVal(u, -1.5, 1.5) + 1.5) / 3.0) * epw;
          const esy = v => epy + eph - (clampVal(v, 0, 2.2) / 2.2) * eph;

          [0, 0.5, 1.0, 1.5, 2.0].forEach(yv => {
            const yy = esy(yv);
            rg.appendChild(S.el("line", {
              x1: epx, y1: yy, x2: epx + epw, y2: yy,
              stroke: yv === 0 ? P.slate : "#E2E8F0", "stroke-width": yv === 0 ? 1.5 : 1
            }));
            S.mathLabel(rg, {
              x: epx - 8, y: yy, tex: yv.toFixed(1),
              size: 11.6, color: P.subtle, anchor: "end", w: 36, h: 18
            });
          });
          [-1.5, -1.0, -0.5, 0, 0.5, 1.0, 1.5].forEach(uv => {
            const xx = esx(uv);
            rg.appendChild(S.el("line", {
              x1: xx, y1: epy, x2: xx, y2: epy + eph,
              stroke: uv === 0 ? P.slate : "#F1F5F9", "stroke-width": uv === 0 ? 1.5 : 1
            }));
            if (Math.abs(uv) !== 0.5) {
              S.mathLabel(rg, {
                x: xx, y: epy + eph + 14, tex: uv.toFixed(1),
                size: 11.6, color: P.slate, anchor: "middle", w: 40, h: 18
              });
            }
          });
          S.richText(rg, {
            x: epx + epw / 2 - 140, y: epy + eph + 24, w: 280, h: 20,
            text: "残差 $u = Q(s,a) - V_\\tau(s)$",
            fontSize: 12.2, weight: 700, color: P.slate, align: "center"
          });

          // 对称二次损失参考线 τ = 0.50（灰虚线）
          const symPts = [];
          const negPts = [];
          const posPts = [];
          for (let i = 0; i <= 90; i++) {
            const u = -1.5 + (3.0 * i) / 90;
            symPts.push([esx(u), esy(0.5 * u * u)]);
            if (u <= 0) negPts.push([esx(u), esy((1 - tau) * u * u)]);
            if (u >= 0) posPts.push([esx(u), esy(tau * u * u)]);
          }
          rg.appendChild(S.el("path", {
            d: polylinePath(symPts), fill: "none", stroke: "#94A3B8",
            "stroke-width": 1.9, "stroke-dasharray": "6 4"
          }));
          // 左侧 u < 0（轻权 1 - τ，暖金）
          rg.appendChild(S.el("path", {
            d: polylinePath(negPts), fill: "none", stroke: P.gold,
            "stroke-width": 3.4, "stroke-linecap": "round"
          }));
          // 右侧 u >= 0（重权 τ，深青）
          rg.appendChild(S.el("path", {
            d: polylinePath(posPts), fill: "none", stroke: P.teal,
            "stroke-width": 3.8, "stroke-linecap": "round"
          }));

          // 左右两翼权重标注（置于宽敞区域零碰撞）
          S.mathLabel(rg, {
            x: esx(-0.92), y: epy + 22,
            tex: `u<0:\\;(1-\\tau)=${(1 - tau).toFixed(2)}`,
            size: 12.2, color: P.gold, anchor: "middle", w: 162, h: 22,
            bg: P.goldPale, border: P.gold, rx: 6
          });
          S.mathLabel(rg, {
            x: esx(0.82), y: epy + 22,
            tex: `u\\ge 0:\\;\\tau=${tau.toFixed(2)}`,
            size: 12.2, color: P.teal, anchor: "middle", w: 138, h: 22,
            bg: P.tealPale, border: P.teal, rx: 6
          });
          S.mathLabel(rg, {
            x: esx(-1.12), y: esy(0.5 * 1.12 * 1.12) - 16,
            tex: "\\tau=0.50", size: 11.4, color: P.subtle, anchor: "middle", w: 66, h: 18
          });

          // 可直接上下拖动的 τ 手柄，位于右翼 u = +1.0 处（纵坐标恰好等于 τ * 1^2 = τ）
          const thx = esx(1.0);
          const thy = esy(tau);
          rg.appendChild(S.el("line", {
            x1: thx, y1: esy(0.50), x2: thx, y2: esy(0.95),
            stroke: P.teal, "stroke-width": 2.0, "stroke-dasharray": "3 3", opacity: 0.45
          }));
          S.draggable(rg, {
            id: "ch12-b2-tau",
            x: thx, y: thy, r: 11,
            color: P.teal,
            pulse: !isThumb && (stepFocus === "iql" || stepFocus === "free"),
            ctx,
            onDrag(_svgX, svgY) {
              const yVal = ((epy + eph - svgY) / eph) * 2.2;
              const rawTau = clampVal(yVal, 0.50, 0.95);
              const sn = Math.round(rawTau * 20) / 20;
              params.tau = sn;
              sim.dispTau = sn;
              sim.userOverride = true;
              syncDockSlider(1, sn, sn.toFixed(2));
            }
          });
          S.mathLabel(rg, {
            x: thx + 18, y: clampVal(thy, epy + 52, epy + eph - 18),
            tex: `\\tau=${tau.toFixed(2)}`,
            size: 12.2, color: P.teal, anchor: "start", w: 72, h: 22,
            bg: "rgba(255,255,255,0.95)", border: P.teal, rx: 5
          });

          // 右下：四种算法真实回报与 OOD 查询次数对照 (x: 892..1546, y: 478..752)
          rg.appendChild(S.el("rect", {
            x: 892, y: 478, width: 654, height: 274, rx: 12,
            fill: P.white, stroke: "#CBD5E1", "stroke-width": 1.25
          }));
          S.richText(rg, {
            x: 912, y: 490, w: 420, h: 26,
            text: "真实回报 $Q^\\star(s, a_{\\mathrm{alg}})$ 与 $\\mathrm{OOD}$ 查询次数对照",
            fontSize: 15.0, weight: 800, color: P.navy
          });
          S.mathLabel(rg, {
            x: 1528, y: 503, tex: `\\text{上限 } Q^\\star_{\\mathrm{in}}=${L.optInQ.toFixed(2)}`,
            size: 12.4, color: P.slate, anchor: "end", w: 136, h: 22
          });

          const barRows = [
            { id: "bc",    label: "行为克隆 $\\mathrm{BC}$",      val: L.rBc,    col: P.gold,  oodTxt: "0 次 $\\mathrm{OOD}$", oodCol: P.green, oodBg: P.greenPale },
            { id: "naive", label: "朴素离线 $Q$",                  val: L.rNaive, col: P.red,   oodTxt: "高频 $\\mathrm{OOD}$ 崩溃", oodCol: P.red, oodBg: P.redPale },
            { id: "cql",   label: `$\\mathrm{CQL}\\;(\\alpha=${alpha.toFixed(2)})$`, val: L.rCql, col: P.brand, oodTxt: L.cqlIsOod ? "压制不足" : "主动压低 $\\mathrm{OOD}$", oodCol: L.cqlIsOod ? P.red : P.brand, oodBg: L.cqlIsOod ? P.redPale : P.pale },
            { id: "iql",   label: `$\\mathrm{IQL}\\;(\\tau=${tau.toFixed(2)})$`,     val: L.rIql, col: P.teal,  oodTxt: "0 次 $\\mathrm{OOD}$ 查询", oodCol: P.teal, oodBg: P.tealPale }
          ];

          const bLeft = 1044, bW = 286;
          const bMax = 2.25;
          const xOptRef = bLeft + (L.optInQ / bMax) * bW;
          rg.appendChild(S.el("line", {
            x1: xOptRef, y1: 526, x2: xOptRef, y2: 734,
            stroke: P.slate, "stroke-width": 1.6, "stroke-dasharray": "5 4", opacity: 0.72
          }));

          barRows.forEach((row, idx) => {
            const ry = 548 + idx * 52;
            const op = isHL(row.id) ? 1.0 : 0.35;
            const rowG = S.el("g", { opacity: op });
            S.richText(rowG, {
              x: 904, y: ry - 11, w: 132, h: 24,
              text: row.label, fontSize: 13.0, weight: 700, color: row.col, align: "right"
            });
            rowG.appendChild(S.el("rect", {
              x: bLeft, y: ry - 12, width: bW, height: 24, rx: 6, fill: "#F1F5F9"
            }));
            const bw = Math.max(4, (clampVal(row.val, 0, bMax) / bMax) * bW);
            rowG.appendChild(S.el("rect", {
              x: bLeft, y: ry - 12, width: bw, height: 24, rx: 6, fill: row.col
            }));
            S.mathLabel(rowG, {
              x: bLeft + bW + 10, y: ry,
              tex: row.val.toFixed(2), size: 13.4, color: row.col, anchor: "start", w: 48, h: 22
            });
            mathPill(rowG, S, {
              x: 1530, y: ry, w: 134, h: 24, anchor: "end",
              text: row.oodTxt, color: row.oodCol, bg: row.oodBg, fontSize: 11.4
            });
            rg.appendChild(rowG);
          });

          /* ---------- 底部联动 KaTeX 公式条 (y: 774..834) ---------- */
          S.linkedEq(g, {
            x: 56, y: 774, w: 1488, h: 60, fontSize: 15.8, ctx,
            tokens: [
              { tex: "\\mathrm{CQL}:\\;\\alpha_{\\mathrm{CQL}}\\!\\left(\\ln\\sum_a e^{Q} - \\mathbb{E}_{\\mu}[Q]\\right)", key: "cql", color: P.brand, bg: P.pale, w: 382 },
              { tex: "\\quad\\big|\\quad", w: 54 },
              { tex: "\\mathrm{IQL}:\\;L_2^\\tau(u) = \\big|\\tau - \\mathbb{I}(u < 0)\\big|\\,u^2", key: "iql", color: P.teal, bg: P.tealPale, w: 342 },
              { tex: "\\quad", w: 24 },
              { tex: "u = Q(s,a) - V_\\tau(s)", key: "expectile", color: P.gold, bg: P.goldPale, w: 208 }
            ]
          });
        }
      },

      /* ====================================================================
         节拍 3（证明）：单策略集中系数 C* 与悲观下置信界（LCB）次优性定理
         ==================================================================== */
      {
        tag: "证明",
        shortTitle: "单策略覆盖与悲观界",
        title: "单策略集中系数 $C^\\star$ 与悲观下置信界（$\\mathrm{LCB}$）次优性定理",
        core: "悲观下界 $\\hat{Q}-b_N$ 消去 $\\hat{\\pi}$ 侧误差，次优性界仅依最优轨迹单策略集中系数 $C^\\star$ 按 $O(\\sqrt{C^\\star/N})$ 收敛",
        caption: "依次对照全策略与单策略集中系数、观察悲观不确定性惩罚如何屏蔽空白区，并拖动瓶颈覆盖 $\\delta_{\\min}$ 与样本规模 $N$ 验算次优性收敛界。",
        steps: [
          {
            short: "全策略 $C_{\\mathrm{all}}=\\infty$ 与单策略 $C^\\star<\\infty$",
            focus: "coverage",
            duration: 6.8,
            caption: "观察左侧 5 个状态-动作仓：仓 5 为无样本空白区（$d^\\mu=0$），导致全策略集中系数 $C_{\\mathrm{all}}=\\infty$；但最优策略从不访问仓 5（$d^{\\pi^\\star}=0$），故单策略集中系数 $C^\\star$ 仅由仓 1–3 决定且严格有限。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.currentFocus = "coverage";
              sim.dispDelta = 0.14;
              sim.dispN = 1200;
              sim.lcbReveal = 0.25;
              sim.selectedBin = 4;
              params.deltaMin = 0.14;
              params.nData = 1200;
              params.viewMode = "all";
              syncDockSlider(0, 0.14, "0.14");
              syncDockSlider(1, 1200, "1200");
              syncDockToggle(0, 1);
            }
          },
          {
            short: "悲观下置信界 $\\hat{Q} - b_N$ 屏蔽空白区",
            focus: "lcb",
            duration: 7.2,
            caption: "聚焦右上悲观构造：朴素点估计 $\\hat{Q}$ 在空白仓 5 处虚高达 $2.38$；减去不确定性惩罚 $b_N \\propto \\sqrt{1/N(s,a)}$ 后，无样本仓 5 被大幅拉低至负值，悲观策略自动锁定有数据覆盖的最优仓 1。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.currentFocus = "lcb";
              sim.dispDelta = 0.14;
              sim.dispN = 1200;
              sim.lcbReveal = 0.0;
              sim.selectedBin = 4;
              params.deltaMin = 0.14;
              params.nData = 1200;
              params.viewMode = "single";
              syncDockToggle(0, 0);
            }
          },
          {
            short: "样本量 $N$ 增大驱动次优性界归零",
            focus: "scaling",
            duration: 7.4,
            caption: "因悲观下界满足 $\\hat{Q}_{\\mathrm{LCB}}\\le Q^\\star$，含学得策略分布 $d^{\\hat{\\pi}}$ 的误差项非正消去，次优性界仅余沿 $d^{\\pi^\\star}$ 积分的不确定度，随 $N$ 增大以 $O(\\frac{1}{(1-\\gamma)^2}\\sqrt{C^\\star/N})$ 平稳收敛至 $0$。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.currentFocus = "scaling";
              sim.dispDelta = 0.14;
              sim.dispN = 400;
              sim.lcbReveal = 1.0;
              sim.selectedBin = 1;
              params.deltaMin = 0.14;
              params.nData = 3600;
              params.viewMode = "single";
              syncDockToggle(0, 0);
            }
          },
          {
            short: "自由拖动瓶颈覆盖 $\\delta_{\\min}$ 与样本规模 $N$",
            focus: "free",
            duration: 7.0,
            caption: "自由探索模式：在左侧仓 2 柱顶上下拖动 $\\delta_{\\min}$ 手柄改变单策略集中系数 $C^\\star$，点击任意仓查看明细，或在右下收敛曲线上拖动样本量 $N$ 手柄实时联动。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.currentFocus = "free";
              params.deltaMin = 0.14;
              params.nData = 1200;
              params.viewMode = "single";
              sim.dispDelta = 0.14;
              sim.dispN = 1200;
              sim.lcbReveal = 1.0;
              sim.selectedBin = 1;
              syncDockSlider(0, 0.14, "0.14");
              syncDockSlider(1, 1200, "1200");
              syncDockToggle(0, 0);
            }
          }
        ],
        controls: [
          {
            id: "deltaMin",
            type: "slider",
            label: "瓶颈覆盖 $\\delta_{\\min}$",
            min: 0.03, max: 0.35, step: 0.01, default: 0.14,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "nData",
            type: "slider",
            label: "样本规模 $N$",
            min: 200, max: 5000, step: 200, default: 1200,
            format: v => String(Math.round(v))
          },
          {
            id: "viewMode",
            type: "toggle",
            label: "对比视角",
            options: [
              { value: "single", label: "单策略悲观 $\\mathrm{LCB}$" },
              { value: "all", label: "对照朴素 / 全策略" }
            ],
            default: "single"
          }
        ],
        sim: {
          init(params) {
            return {
              dispDelta: params.deltaMin,
              dispN: params.nData,
              lcbReveal: 1.0,
              selectedBin: 1,
              stepClock: 0,
              currentFocus: "coverage",
              userOverride: false
            };
          },
          step(sim, dt, params, stepInfo) {
            if (!sim) return;
            const safeDt = Math.min(0.06, Math.max(0.001, dt));
            const focus = (stepInfo && stepInfo.stepFocus) || sim.currentFocus || "free";
            sim.stepClock += safeDt;

            if (!sim.userOverride) {
              if (focus === "coverage") {
                // 温和展示瓶颈覆盖变化对 C* 的影响
                const u = clampVal(sim.stepClock / 5.4, 0, 1);
                const wave = 0.14 - 0.06 * Math.sin(u * Math.PI);
                sim.dispDelta = clampVal(wave, 0.03, 0.35);
                sim.lcbReveal = 0.30;
              } else if (focus === "lcb") {
                sim.lcbReveal = easeOutCubic(sim.stepClock / 3.8);
                sim.dispDelta += (params.deltaMin - sim.dispDelta) * Math.min(1, safeDt * 5.0);
              } else if (focus === "scaling") {
                sim.lcbReveal = 1.0;
                const u = easeInOutCubic(sim.stepClock / 5.0);
                sim.dispN = lerpVal(400, 3600, u);
                const sn = Math.round(sim.dispN / 200) * 200;
                if (params.nData !== sn) {
                  params.nData = sn;
                  syncDockSlider(1, sn, String(sn));
                }
              } else {
                sim.lcbReveal = Math.min(1, sim.lcbReveal + safeDt * 2.0);
                sim.dispDelta += (params.deltaMin - sim.dispDelta) * Math.min(1, safeDt * 6.0);
                sim.dispN += (params.nData - sim.dispN) * Math.min(1, safeDt * 6.0);
              }
            } else {
              sim.lcbReveal = 1.0;
              sim.dispDelta += (params.deltaMin - sim.dispDelta) * Math.min(1, safeDt * 8.0);
              sim.dispN += (params.nData - sim.dispN) * Math.min(1, safeDt * 8.0);
            }
          },
          onParamChange(sim, key, params) {
            if (!sim) return;
            sim.userOverride = true;
            sim.lcbReveal = 1.0;
            if (key === "deltaMin") sim.dispDelta = params.deltaMin;
            if (key === "nData") sim.dispN = params.nData;
          }
        },
        render(g, progress, params, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const isThumb = !!ctx.isThumbnail;
          const sim = ctx.sim || { dispDelta: params.deltaMin, dispN: params.nData, lcbReveal: 1, selectedBin: 1 };
          const stepFocus = isThumb ? "free" : (ctx.stepFocus || "free");
          const hKey = ctx.hoverKey || null;

          const deltaMin = isThumb ? 0.14 : clampVal(sim.dispDelta, 0.03, 0.35);
          const nData = isThumb ? 1200 : clampVal(sim.dispN, 200, 5000);
          const lcbFrac = isThumb ? 1.0 : clampVal(sim.lcbReveal, 0, 1);
          const showAllWarn = !isThumb && params.viewMode === "all";
          const selBin = clampVal(sim.selectedBin !== undefined ? sim.selectedBin : 1, 0, 4);

          const M = computeBeat3Model(deltaMin, nData);

          const leftOp = stepFocus === "lcb" ? 0.56 : 1.0;
          const rightTopOp = stepFocus === "coverage" ? 0.54 : 1.0;
          const rightBotOp = (stepFocus === "coverage" || stepFocus === "lcb") ? 0.58 : 1.0;

          /* ---------- 左侧开放舞台：五仓分布比与单策略集中系数 C* ---------- */
          const lg = S.el("g", { opacity: leftOp });
          g.appendChild(lg);

          S.richText(lg, {
            x: 56, y: 156, w: 430, h: 32,
            text: "行为分布 $d^\\mu$ 与最优占用 $d^{\\pi^\\star}$ 逐仓密度比",
            fontSize: 18.0, weight: 800, color: P.navy
          });
          mathPill(lg, S, {
            x: 834, y: 171, w: 232, h: 28, anchor: "end",
            tex: `C^\\star = ${M.cStar.toFixed(2)} < \\infty\\;\\big|\\;C_{\\mathrm{all}} = \\infty`,
            color: P.gold, bg: P.goldPale, fontSize: 12.6
          });

          // 5 仓柱状对比图容器 (x: 56..834, y: 202..556)
          const cstarHot = hKey === "cstar" || stepFocus === "coverage";
          lg.appendChild(S.el("rect", {
            x: 56, y: 202, width: 778, height: 354, rx: 12,
            fill: P.white, stroke: cstarHot ? P.gold : "#CBD5E1",
            "stroke-width": cstarHot ? 1.8 : 1.25
          }));

          const bx0 = 114, by0 = 248, bw0 = 696, bh0 = 244;
          const yMaxD = 0.60;
          const bSy = v => by0 + bh0 - (clampVal(v, 0, yMaxD) / yMaxD) * bh0;

          // 图例放在顶部宽敞处
          lg.appendChild(S.el("rect", { x: 122, y: 212, width: 14, height: 14, rx: 3, fill: P.teal }));
          S.richText(lg, { x: 142, y: 210, w: 150, h: 20, text: "行为分布 $d^\\mu(s,a)$", fontSize: 12.4, weight: 700, color: P.teal });
          lg.appendChild(S.el("rect", { x: 304, y: 212, width: 14, height: 14, rx: 3, fill: P.gold }));
          S.richText(lg, { x: 324, y: 210, w: 154, h: 20, text: "最优占用 $d^{\\pi^\\star}(s,a)$", fontSize: 12.4, weight: 700, color: P.gold });
          S.richText(lg, {
            x: 500, y: 210, w: 320, h: 20,
            text: "点击任意仓检验明细 · 拖动仓 2 绿柄改 $\\delta_{\\min}$",
            fontSize: 12.0, weight: 600, color: P.muted, align: "right"
          });

          // 横向参考线
          [0, 0.15, 0.30, 0.45, 0.60].forEach(lv => {
            const yy = bSy(lv);
            lg.appendChild(S.el("line", {
              x1: bx0, y1: yy, x2: bx0 + bw0, y2: yy,
              stroke: lv === 0 ? P.slate : "#E2E8F0", "stroke-width": lv === 0 ? 1.5 : 1
            }));
            S.mathLabel(lg, {
              x: bx0 - 8, y: yy, tex: lv.toFixed(2),
              size: 11.8, color: P.subtle, anchor: "end", w: 42, h: 18
            });
          });
          lg.appendChild(S.el("line", { x1: bx0, y1: by0, x2: bx0, y2: by0 + bh0, stroke: P.slate, "stroke-width": 1.6 }));

          const slotW = bw0 / 5;
          let dragDeltaPos = null;

          M.bins.forEach((b, idx) => {
            const sxC = bx0 + idx * slotW + slotW * 0.5;
            const isSel = idx === selBin;
            const isBottle = idx === M.bottleneckIdx;

            const binG = S.el("g");
            // 柔和仓位背景（点击热区）
            binG.appendChild(S.el("rect", {
              x: bx0 + idx * slotW + 6, y: by0 + 2, width: slotW - 12, height: bh0 + 48, rx: 9,
              fill: b.isBlank ? P.redPale : (isSel ? "#F8FAFC" : "rgba(248,250,252,0.45)"),
              stroke: isSel ? (b.isBlank ? P.red : P.brand) : (b.isBlank ? P.red : "#E2E8F0"),
              "stroke-opacity": isSel ? 0.9 : (b.isBlank ? 0.5 : 0.7),
              "stroke-width": isSel ? 1.8 : 1.0,
              "stroke-dasharray": b.isBlank ? "5 3" : undefined
            }));

            const barW = 34;
            const xMu = sxC - barW - 4;
            const xSt = sxC + 4;

            // 行为分布 d^μ 柱
            const hMu = (b.dMu / yMaxD) * bh0;
            const yMu = by0 + bh0 - hMu;
            if (b.isBlank) {
              binG.appendChild(S.el("rect", {
                x: xMu, y: by0 + bh0 - 26, width: barW * 2 + 8, height: 24, rx: 5,
                fill: P.white, stroke: P.red, "stroke-width": 1.2, "stroke-dasharray": "4 3"
              }));
              S.mathLabel(binG, {
                x: sxC, y: by0 + bh0 - 14, tex: "d^\\mu = 0",
                size: 11.4, color: P.red, anchor: "middle", w: 72, h: 18
              });
            } else {
              binG.appendChild(S.el("rect", {
                x: xMu, y: yMu, width: barW, height: Math.max(3, hMu), rx: 5,
                fill: idx === 1 ? P.teal : P.tealLight,
                stroke: idx === 1 ? P.navy : "none", "stroke-width": idx === 1 ? 1.2 : 0
              }));
              if (idx === 1) {
                dragDeltaPos = { x: xMu + barW / 2, y: yMu };
              }
            }

            // 最优占用 d^{π*} 柱
            const hSt = (b.dStar / yMaxD) * bh0;
            const ySt = by0 + bh0 - hSt;
            if (b.dStar > 0) {
              binG.appendChild(S.el("rect", {
                x: xSt, y: ySt, width: barW, height: Math.max(3, hSt), rx: 5,
                fill: P.gold
              }));
            }

            // 仓顶比值徽章
            const badgeTopY = by0 + 18;
            if (b.isBlank) {
              mathPill(binG, S, {
                x: sxC, y: badgeTopY, w: 112, h: 24, anchor: "middle",
                tex: "d^{\\pi^\\star}=0", color: P.red, bg: P.white, fontSize: 11.6
              });
              S.richText(binG, {
                x: sxC - 56, y: badgeTopY + 18, w: 112, h: 20,
                text: "令 $C_{\\mathrm{all}}=\\infty$",
                fontSize: 11.2, weight: 700, color: P.red, align: "center", lineHeight: 1.2
              });
              S.richText(binG, {
                x: sxC - 56, y: badgeTopY + 38, w: 112, h: 20,
                text: "不进入 $C^\\star$",
                fontSize: 11.2, weight: 700, color: P.teal, align: "center", lineHeight: 1.2
              });
            } else if (b.inOptTraj) {
              mathPill(binG, S, {
                x: sxC, y: badgeTopY, w: 114, h: 24, anchor: "middle",
                tex: `\\tfrac{d^{\\pi^\\star}}{d^\\mu}=${b.ratio.toFixed(2)}`,
                color: isBottle ? P.gold : P.brand,
                bg: isBottle ? P.goldPale : P.pale, fontSize: 11.6
              });
            } else {
              mathPill(binG, S, {
                x: sxC, y: badgeTopY, w: 96, h: 24, anchor: "middle",
                tex: "d^{\\pi^\\star}=0", color: P.subtle, bg: "#F1F5F9", fontSize: 11.4
              });
            }

            // 底部仓位标题与符号
            S.richText(binG, {
              x: sxC - 60, y: by0 + bh0 + 6, w: 120, h: 20,
              text: `${b.short} · ${b.name}`, fontSize: 12.2, weight: 800,
              color: b.isBlank ? P.red : (isBottle ? P.gold : P.navy), align: "center"
            });
            S.mathLabel(binG, {
              x: sxC, y: by0 + bh0 + 36,
              tex: `${b.tex}\\;N=${b.count}`, size: 11.0, color: P.muted, anchor: "middle", w: 122, h: 18
            });

            S.clickable(binG, () => {
              sim.selectedBin = idx;
              sim.userOverride = true;
              if (ctx.rerender) ctx.rerender();
            });
            lg.appendChild(binG);
          });

          // 在仓 2 的 d^μ 柱顶放置直接可拖动手柄调节 δ_min
          if (dragDeltaPos) {
            S.draggable(lg, {
              id: "ch12-b3-delta",
              x: dragDeltaPos.x, y: dragDeltaPos.y, r: 10.5,
              color: P.teal,
              pulse: !isThumb && (stepFocus === "coverage" || stepFocus === "free"),
              ctx,
              onDrag(_svgX, svgY) {
                const rawD = clampVal(((by0 + bh0 - svgY) / bh0) * yMaxD, 0.03, 0.35);
                const sn = Math.round(rawD * 100) / 100;
                params.deltaMin = sn;
                sim.dispDelta = sn;
                sim.selectedBin = 1;
                sim.userOverride = true;
                syncDockSlider(0, sn, sn.toFixed(2));
              }
            });
            S.mathLabel(lg, {
              x: dragDeltaPos.x, y: clampVal(dragDeltaPos.y - 20, by0 + 46, by0 + bh0 - 20),
              tex: `\\delta_{\\min}=${deltaMin.toFixed(2)}`,
              size: 11.6, color: P.teal, anchor: "middle", w: 94, h: 20,
              bg: "rgba(255,255,255,0.95)", border: P.teal, rx: 4
            });
          }

          // 左下方两张对比定理卡 + 选中仓明细条 (x: 56..834, y: 570..752)
          const allBox = S.el("rect", {
            x: 56, y: 570, width: 380, height: 116, rx: 11,
            fill: showAllWarn ? P.redPale : "#F8FAFC",
            stroke: P.red, "stroke-opacity": showAllWarn ? 0.9 : 0.38, "stroke-width": showAllWarn ? 2.0 : 1.25
          });
          lg.appendChild(allBox);
          S.richText(lg, {
            x: 72, y: 580, w: 348, h: 24,
            text: "全策略覆盖（传统非悲观 $\\mathrm{FQI}$ 要求）",
            fontSize: 13.4, weight: 800, color: P.red
          });
          S.tex(lg, {
            x: 72, y: 605, w: 348, h: 32,
            tex: "C_{\\mathrm{all}} = \\sup_{\\pi}\\sup_{s,a}\\frac{d^\\pi(s,a)}{d^\\mu(s,a)} = \\infty",
            fontSize: 14.5, color: P.navy, align: "left"
          });
          S.richText(lg, {
            x: 72, y: 642, w: 348, h: 38,
            text: "任一无关空白仓（仓 5 处 $d^\\mu=0$）即令全策略界失效。",
            fontSize: 12.2, weight: 600, color: P.slate, lineHeight: 1.35
          });

          lg.appendChild(S.el("rect", {
            x: 452, y: 570, width: 382, height: 116, rx: 11,
            fill: !showAllWarn ? P.tealPale : "#F8FAFC",
            stroke: P.teal, "stroke-opacity": !showAllWarn ? 0.9 : 0.42, "stroke-width": !showAllWarn ? 2.0 : 1.25
          }));
          S.richText(lg, {
            x: 468, y: 580, w: 350, h: 24,
            text: "单策略覆盖（悲观 $\\mathrm{LCB}$ 所需条件）",
            fontSize: 13.4, weight: 800, color: P.teal
          });
          S.tex(lg, {
            x: 468, y: 605, w: 350, h: 32,
            tex: `C^\\star = \\sup_{s,a}\\frac{d^{\\pi^\\star}(s,a)}{d^\\mu(s,a)} = ${M.cStar.toFixed(2)} < \\infty`,
            fontSize: 14.5, color: P.navy, align: "left"
          });
          S.richText(lg, {
            x: 468, y: 642, w: 350, h: 38,
            text: "仅要求数据覆盖最优轨迹（仓 1–3），无关空白区自动隔离。",
            fontSize: 12.2, weight: 600, color: P.slate, lineHeight: 1.35
          });

          // 选中仓位明细条 (y: 698..752)
          const sb = M.bins[selBin];
          lg.appendChild(S.el("rect", {
            x: 56, y: 698, width: 778, height: 54, rx: 10,
            fill: P.pale, stroke: P.brand, "stroke-opacity": 0.36, "stroke-width": 1.2
          }));
          S.richText(lg, {
            x: 72, y: 711, w: 746, h: 28,
            text: sb.isBlank
              ? `当前检视 ${sb.short}（${sb.name}）：$N=0$，点估计虚高 $\\hat{Q}=${sb.qHat.toFixed(2)}$，不确定惩罚 $b_N=${sb.bN.toFixed(2)}$ 将 $\\hat{Q}_{\\mathrm{LCB}}$ 压至 $${sb.qLcb.toFixed(2)}$。`
              : `当前检视 ${sb.short}（${sb.name}）：$d^{\\pi^\\star}=${sb.dStar.toFixed(2)},\\; d^\\mu=${sb.dMu.toFixed(2)},\\; N=${sb.count}$，不确定度 $b_N=${sb.bN.toFixed(2)}$，$\\hat{Q}_{\\mathrm{LCB}}=${sb.qLcb.toFixed(2)}$。`,
            fontSize: 13.0, weight: 700, color: P.navy
          });

          /* ---------- 中间轻量分隔线 ---------- */
          g.appendChild(S.el("line", {
            x1: 848, y1: 160, x2: 848, y2: 752, stroke: "#E2E8F0", "stroke-width": 1.2
          }));

          /* ---------- 右侧开放舞台：悲观 LCB 构造图 + 次优性缩放收敛曲线 ---------- */
          // 右上：五仓悲观下置信界构造 (x: 866..1546, y: 156..492)
          const rtg = S.el("g", { opacity: rightTopOp });
          g.appendChild(rtg);

          S.richText(rtg, {
            x: 866, y: 156, w: 430, h: 32,
            text: "悲观下置信界构造：$\\hat{Q}_{\\mathrm{LCB}} = \\hat{Q} - b_N$",
            fontSize: 18.0, weight: 800, color: P.navy
          });
          mathPill(rtg, S, {
            x: 1546, y: 171, w: 222, h: 26, anchor: "end",
            text: showAllWarn
              ? `朴素选出：${M.bins[M.bestHatIdx].short}（误入 $\\mathrm{OOD}$）`
              : `悲观选出：${M.bins[M.bestLcbIdx].short}（真最优）`,
            color: showAllWarn ? P.red : P.brand,
            bg: showAllWarn ? P.redPale : P.pale, fontSize: 12.2
          });

          const lcbHot = hKey === "lcb" || stepFocus === "lcb";
          rtg.appendChild(S.el("rect", {
            x: 866, y: 202, width: 680, height: 290, rx: 12,
            fill: P.white, stroke: lcbHot ? P.brand : "#CBD5E1",
            "stroke-width": lcbHot ? 1.8 : 1.25
          }));

          const lpx = 924, lpy = 236, lpw = 602, lph = 212;
          const lyMin = -0.6, lyMax = 2.8;
          const lSy = v => lpy + lph - ((clampVal(v, lyMin, lyMax) - lyMin) / (lyMax - lyMin)) * lph;

          // 顶行图例
          rtg.appendChild(S.el("circle", { cx: 938, cy: 218, r: 5, fill: P.white, stroke: P.red, "stroke-width": 2 }));
          S.richText(rtg, { x: 948, y: 208, w: 120, h: 20, text: "点估计 $\\hat{Q}$", fontSize: 12.0, weight: 700, color: P.red });
          rtg.appendChild(S.el("line", { x1: 1066, y1: 218, x2: 1084, y2: 218, stroke: P.slate, "stroke-width": 2.6 }));
          S.richText(rtg, { x: 1090, y: 208, w: 112, h: 20, text: "真实 $Q^\\star$", fontSize: 12.0, weight: 700, color: P.slate });
          rtg.appendChild(S.el("rect", { x: 1196, y: 213, width: 10, height: 10, rx: 2, fill: P.brand }));
          S.richText(rtg, { x: 1212, y: 208, w: 170, h: 20, text: "悲观下界 $\\hat{Q}_{\\mathrm{LCB}}$", fontSize: 12.0, weight: 700, color: P.brand });
          S.richText(rtg, { x: 1380, y: 208, w: 156, h: 20, text: "$b_N \\propto \\sqrt{1/N_i}$", fontSize: 12.0, weight: 700, color: P.teal, align: "right" });

          [0, 0.8, 1.6, 2.4].forEach(yv => {
            const yy = lSy(yv);
            rtg.appendChild(S.el("line", {
              x1: lpx, y1: yy, x2: lpx + lpw, y2: yy,
              stroke: yv === 0 ? P.slate : "#E2E8F0", "stroke-width": yv === 0 ? 1.5 : 1
            }));
            S.mathLabel(rtg, {
              x: lpx - 8, y: yy, tex: yv.toFixed(1),
              size: 11.4, color: P.subtle, anchor: "end", w: 36, h: 18
            });
          });
          rtg.appendChild(S.el("line", { x1: lpx, y1: lpy, x2: lpx, y2: lpy + lph, stroke: P.slate, "stroke-width": 1.5 }));

          const lSlot = lpw / 5;
          M.bins.forEach((b, idx) => {
            const cx = lpx + idx * lSlot + lSlot * 0.5;
            const yHat = lSy(b.qHat);
            const yTrue = lSy(b.qTrue);
            const curLcbVal = b.qHat - b.bN * lcbFrac;
            const yLcb = lSy(curLcbVal);
            const isWin = idx === M.bestLcbIdx && !showAllWarn;
            const isTrap = idx === M.bestHatIdx && showAllWarn;

            if (b.isBlank) {
              rtg.appendChild(S.el("rect", {
                x: lpx + idx * lSlot + 8, y: lpy + 2, width: lSlot - 16, height: lph - 4, rx: 7,
                fill: P.redPale, "fill-opacity": 0.58
              }));
            } else if (isWin) {
              rtg.appendChild(S.el("rect", {
                x: lpx + idx * lSlot + 8, y: lpy + 2, width: lSlot - 16, height: lph - 4, rx: 7,
                fill: P.pale, "fill-opacity": 0.65
              }));
            }

            // 向下扣减不确定性箭头 -b_N
            if (yLcb - yHat > 8) {
              rtg.appendChild(S.el("line", {
                x1: cx, y1: yHat + 6, x2: cx, y2: yLcb - 8,
                stroke: b.isBlank ? P.red : P.brandLight,
                "stroke-width": b.isBlank ? 2.8 : 2.2,
                "marker-end": b.isBlank ? "url(#arr-red)" : "url(#arr-brand)"
              }));
            }

            // 真实 Q* 水平短标线
            rtg.appendChild(S.el("line", {
              x1: cx - 22, y1: yTrue, x2: cx + 22, y2: yTrue,
              stroke: P.slate, "stroke-width": 2.6, "stroke-linecap": "round"
            }));

            // 点估计空心圆 Q_hat
            rtg.appendChild(S.el("circle", {
              cx, cy: yHat, r: 5.8,
              fill: P.white, stroke: b.isBlank ? P.red : P.gold,
              "stroke-width": isTrap ? 3.0 : 2.1
            }));

            // 悲观下界 Q_LCB 实心方块
            const sq = isWin ? 13 : 10;
            rtg.appendChild(S.el("rect", {
              x: cx - sq / 2, y: yLcb - sq / 2, width: sq, height: sq, rx: 2.5,
              fill: b.isBlank ? P.red : P.brand, stroke: P.white, "stroke-width": 1.6
            }));

            // 关键值标签
            if (b.isBlank) {
              S.mathLabel(rtg, {
                x: cx, y: Math.max(lpy + 12, yHat - 13), tex: "\\hat{Q}=2.38",
                size: 11.2, color: P.red, anchor: "middle", w: 76, h: 18
              });
              if (lcbFrac > 0.6) {
                S.mathLabel(rtg, {
                  x: cx, y: Math.min(lpy + lph - 10, yLcb + 15), tex: "-b_N\\text{ 压低}",
                  size: 11.2, color: P.red, anchor: "middle", w: 80, h: 18
                });
              }
            } else if (isWin && lcbFrac > 0.5) {
              S.mathLabel(rtg, {
                x: cx, y: Math.max(lpy + 12, yHat - 14), tex: "\\arg\\max\\,\\mathrm{LCB}",
                size: 11.2, color: P.brand, anchor: "middle", w: 96, h: 18
              });
            }

            // 横轴仓位标签
            S.richText(rtg, {
              x: cx - 44, y: lpy + lph + 8, w: 88, h: 22,
              text: b.short, fontSize: 12.2, weight: 700,
              color: b.isBlank ? P.red : (isWin ? P.brand : P.slate), align: "center"
            });
          });

          // 右下：次优性定理样本缩放曲线 O(1/(1-γ)^2 * sqrt(C*/N)) (x: 866..1546, y: 506..752)
          const rbg = S.el("g", { opacity: rightBotOp });
          g.appendChild(rbg);

          const boundHot = hKey === "bound" || stepFocus === "scaling";
          rbg.appendChild(S.el("rect", {
            x: 866, y: 506, width: 680, height: 246, rx: 12,
            fill: P.white, stroke: boundHot ? P.teal : "#CBD5E1",
            "stroke-width": boundHot ? 1.8 : 1.25
          }));

          S.richText(rbg, {
            x: 884, y: 516, w: 430, h: 24,
            text: "次优性界随样本规模 $N$ 收敛（可沿曲线拖动 $N$）",
            fontSize: 14.2, weight: 800, color: P.navy
          });
          S.mathLabel(rbg, {
            x: 1530, y: 528,
            tex: `\\text{当前上界 }\\approx ${M.curBound.toFixed(3)}`,
            size: 12.6, color: P.brand, anchor: "end", w: 158, h: 22
          });

          // 左侧放收敛曲线 (x: 924..1278, y: 552..710)，右侧放精炼 3 步证明逻辑盒 (x: 1298..1532)
          const cpx = 924, cpy = 552, cpw = 348, cph = 152;
          const nLo = 200, nHi = 5000;
          const yMaxB = 0.72;
          const csx = n => cpx + ((clampVal(n, nLo, nHi) - nLo) / (nHi - nLo)) * cpw;
          const csy = v => cpy + cph - (clampVal(v, 0, yMaxB) / yMaxB) * cph;

          [0, 0.2, 0.4, 0.6].forEach(yv => {
            const yy = csy(yv);
            rbg.appendChild(S.el("line", {
              x1: cpx, y1: yy, x2: cpx + cpw, y2: yy,
              stroke: yv === 0 ? P.slate : "#E2E8F0", "stroke-width": yv === 0 ? 1.4 : 1
            }));
            S.mathLabel(rbg, {
              x: cpx - 6, y: yy, tex: yv.toFixed(1),
              size: 11.2, color: P.subtle, anchor: "end", w: 34, h: 18
            });
          });
          [200, 1800, 3400, 5000].forEach(nv => {
            const xx = csx(nv);
            rbg.appendChild(S.el("line", {
              x1: xx, y1: cpy, x2: xx, y2: cpy + cph, stroke: "#F1F5F9", "stroke-width": 1
            }));
            S.mathLabel(rbg, {
              x: xx, y: cpy + cph + 14, tex: String(nv),
              size: 11.0, color: P.slate, anchor: "middle", w: 46, h: 18
            });
          });
          rbg.appendChild(S.el("line", { x1: cpx, y1: cpy, x2: cpx, y2: cpy + cph, stroke: P.slate, "stroke-width": 1.4 }));
          S.richText(rbg, {
            x: cpx + cpw / 2 - 80, y: cpy + cph + 24, w: 160, h: 18,
            text: "离线样本规模 $N$", fontSize: 11.8, weight: 700, color: P.slate, align: "center"
          });

          const refPts = [];
          const curPts = [];
          for (let i = 0; i <= 48; i++) {
            const nn = lerpVal(nLo, nHi, i / 48);
            refPts.push([csx(nn), csy(M.boundFn(2.0, nn))]);
            curPts.push([csx(nn), csy(M.boundFn(M.cStar, nn))]);
          }
          rbg.appendChild(S.el("path", {
            d: polylinePath(refPts), fill: "none", stroke: P.teal,
            "stroke-width": 2.0, "stroke-dasharray": "5 4"
          }));
          rbg.appendChild(S.el("path", {
            d: polylinePath(curPts), fill: "none", stroke: P.brand,
            "stroke-width": 3.4, "stroke-linecap": "round"
          }));
          S.mathLabel(rbg, {
            x: cpx + cpw - 4, y: cpy + 14, tex: `C^\\star=${M.cStar.toFixed(1)}`,
            size: 11.4, color: P.brand, anchor: "end", w: 72, h: 18
          });
          S.mathLabel(rbg, {
            x: cpx + cpw - 4, y: cpy + 32, tex: "\\text{基准 }C^\\star=2.0",
            size: 11.0, color: P.teal, anchor: "end", w: 88, h: 18
          });

          // 样本量 N 可拖动手柄
          const nhx = csx(nData);
          const nhy = csy(M.curBound);
          rbg.appendChild(S.el("line", {
            x1: nhx, y1: nhy, x2: nhx, y2: cpy + cph,
            stroke: P.brand, "stroke-width": 1.4, "stroke-dasharray": "4 3", opacity: 0.7
          }));
          S.draggable(rbg, {
            id: "ch12-b3-ndata",
            x: nhx, y: nhy, r: 10,
            color: P.brand,
            pulse: !isThumb && (stepFocus === "scaling" || stepFocus === "free"),
            ctx,
            onDrag(svgX) {
              const rawN = lerpVal(nLo, nHi, clampVal((svgX - cpx) / cpw, 0, 1));
              const sn = clampVal(Math.round(rawN / 200) * 200, nLo, nHi);
              params.nData = sn;
              sim.dispN = sn;
              sim.userOverride = true;
              syncDockSlider(1, sn, String(sn));
            }
          });

          // 右侧精炼证明逻辑盒 (x: 1290..1532, y: 550..736)
          rbg.appendChild(S.el("rect", {
            x: 1290, y: 550, width: 242, height: 186, rx: 10,
            fill: P.goldPale, stroke: P.gold, "stroke-opacity": 0.42, "stroke-width": 1.2
          }));
          S.richText(rbg, {
            x: 1302, y: 558, w: 218, h: 22,
            text: "为何仅需单策略 $C^\\star$？",
            fontSize: 13.0, weight: 800, color: P.gold
          });
          S.richText(rbg, {
            x: 1302, y: 584, w: 218, h: 40,
            text: "① 悲观构造保证高概率下处处 $\\hat{Q}_{\\mathrm{LCB}} \\le Q^\\star$。",
            fontSize: 11.8, weight: 600, color: P.ink, lineHeight: 1.4
          });
          S.richText(rbg, {
            x: 1302, y: 628, w: 218, h: 52,
            text: "② 因 $\\hat{\\pi}$ 最大化 $\\hat{Q}_{\\mathrm{LCB}}$，次优分解中含 $d^{\\hat{\\pi}}$ 的项 $\\le 0$ 直接消去。",
            fontSize: 11.8, weight: 600, color: P.brand, lineHeight: 1.4
          });
          S.richText(rbg, {
            x: 1302, y: 684, w: 218, h: 48,
            text: "③ 仅余沿 $d^{\\pi^\\star}$ 期望的不确定度 $2\\mathbb{E}_{d^{\\pi^\\star}}[b_N]$。",
            fontSize: 11.8, weight: 700, color: P.teal, lineHeight: 1.4
          });

          /* ---------- 底部联动 KaTeX 公式条 (y: 774..834) ---------- */
          S.linkedEq(g, {
            x: 56, y: 774, w: 1488, h: 60, fontSize: 15.8, ctx,
            tokens: [
              { tex: "C^\\star = \\sup_{s,a}\\frac{d^{\\pi^\\star}(s,a)}{d^\\mu(s,a)}", key: "cstar", color: P.gold, bg: P.goldPale, w: 254 },
              { tex: "\\;\\Rightarrow\\;", w: 46 },
              { tex: "\\hat{Q}_{\\mathrm{LCB}} = \\hat{Q} - b_N", key: "lcb", color: P.brand, bg: P.pale, w: 192 },
              { tex: "\\;\\Rightarrow\\;", w: 46 },
              { tex: "J(\\pi^\\star) - J(\\hat{\\pi}_{\\mathrm{LCB}}) \\le O\\!\\left(\\frac{1}{(1-\\gamma)^2}\\sqrt{\\frac{C^\\star}{N}}\\right)", key: "bound", color: P.teal, bg: P.tealPale, w: 422 }
            ]
          });
        }
      },

      CH12_BEAT4_WM_RPS,

      /* ====================================================================
         节拍 5（自测）：第 12 章随堂数学自测与四象限 KaTeX 知识总结（4 题）
         ==================================================================== */
      {
        tag: "自测",
        shortTitle: "随堂数学自测",
        title: "第 12 章随堂数学自测：离线覆盖、模型规划与自对弈",
        core: "检验离线 $\\mathrm{OOD}$ 外推、$\\mathrm{CQL/IQL}$、模型规划步数 $H$ 与多智能体循环机制",
        caption: "完成本组 $4$ 道随堂自测题，巩固离线分布偏移、单策略覆盖界、世界模型滚出步数权衡与多智能体自对弈收敛条件。",
        duration: 4,
        render(g, progress, params, S) {
          const P = S.P;
          const cards = [
            {
              x: 56, y: 170, w: 726, h: 304, title: "一、离线分布偏移与 $\\mathrm{OOD}$ 雪崩", accent: P.red, bg: P.redPale,
              lines: [
                "静态数据集 $\\mathcal{D}$ 冻结后，回归损失仅约束支撑集 $\\mathrm{supp}(\\mu)$ 内的状态-动作价值",
                "目标 $Y = r + \\gamma\\max_{a'}\\hat{Q}_k(s',a')$ 专挑无样本处偶然高估的 $a_{\\mathrm{OOD}}$ 并循环写回",
                "缺少在线试错证伪通道时，正向外推误差经自举逐轮放大"
              ]
            },
            {
              x: 818, y: 170, w: 726, h: 304, title: "二、$\\mathrm{CQL}$ 保守惩罚与 $\\mathrm{IQL}$ 隐式分位数", accent: P.teal, bg: P.tealPale,
              lines: [
                "$\\mathrm{BC}$ 局限于行为众数难以拼接优段；朴素离线 $Q$ 因外推尖峰导致部署崩塌",
                "$\\mathrm{CQL}$ 加正则 $\\alpha_{\\mathrm{CQL}}(\\ln\\sum_a e^Q - \\mathbb{E}_\\mu[Q])$ 主动压低 $\\mathrm{OOD}$ 估值",
                "$\\mathrm{IQL}$ 借 $L_2^\\tau(u)=|\\tau-\\mathbb{I}(u<0)|u^2$ 严格在样本内估上包络 $V_\\tau$，零 $\\mathrm{OOD}$ 查询"
              ]
            },
            {
              x: 56, y: 500, w: 726, h: 304, title: "三、单策略覆盖 $C^\\star$ 与悲观 $\\mathrm{LCB}$ 界", accent: P.gold, bg: P.goldPale,
              lines: [
                "全策略覆盖 $C_{\\mathrm{all}}$ 遇任意空白仓即发散；$C^\\star = \\sup d^{\\pi^\\star}/d^\\mu$ 仅查最优轨迹",
                "悲观下界 $\\hat{Q}_{\\mathrm{LCB}}=\\hat{Q}-b_N$ 压低无样本区，消去含 $d^{\\hat{\\pi}}$ 的误差项",
                "次优性界满足 $J(\\pi^\\star)-J(\\hat{\\pi}_{\\mathrm{LCB}}) \\le O\\big(\\frac{1}{(1-\\gamma)^2}\\sqrt{C^\\star/N}\\big)$"
              ]
            },
            {
              x: 818, y: 500, w: 726, h: 304, title: "四、模型规划步数 $H$ 与多智能体自对弈", accent: P.brand, bg: P.pale,
              lines: [
                "总误差 $E(H) \\le \\Delta_0\\gamma^H + C\\varepsilon_m H(H+1)/2$ 呈 U 形，误差 $\\varepsilon_m$ 增大时 $H^\\star$ 左移",
                "零和自对弈中独立梯度因对手同步演化产生非平稳外旋循环",
                "外梯度前瞻更新 $\\Pi_{\\Delta_3}(x_k + \\eta A\\tilde{y}_k)$ 消除相位滞后并收敛至纳什均衡"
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
            prompt: "1. 为何将标准在线 $Q$-learning 直接用于固定离线数据集 $\\mathcal{D}$ 时，容易引发价值高估与策略崩溃？",
            options: [
              "因为自举目标中的 $\\max_{a'}\\hat{Q}_k(s',a')$ 会选中无样本支撑外（$\\mathrm{OOD}$）被偶然高估的动作，且离线设定无法实地执行该动作以低回报证伪，导致正向外推误差经自举循环放大",
              "因为离线数据集上的折扣率 $\\gamma$ 无法定义，Bellman 算子不再具有压缩性",
              "因为静态行为策略 $\\mu(a\\mid s)$ 的概率密度在连续动作空间中恒等于零",
              "因为离线学习禁止使用经验回放小批量梯度下降"
            ],
            answer: 0,
            explain: "在线强化学习若高估某 $\\mathrm{OOD}$ 动作，执行一次即可观测到低回报并迅速纠偏；离线设定下数据集冻结、零环境查询，$\\max_{a'}$ 的选择偏倚把无监督 $\\mathrm{OOD}$ 虚高值不断回写进支撑内状态，引发外推雪崩。"
          },
          {
            type: "choice",
            prompt: "2. 对比保守 $Q$ 学习（$\\mathrm{CQL}$）与隐式 $Q$ 学习（$\\mathrm{IQL}$）避免 $\\mathrm{OOD}$ 外推崩溃的核心机制，下列哪一项表述最准确？",
            options: [
              "$\\mathrm{CQL}$ 依赖保守惩罚 $\\alpha_{\\mathrm{CQL}}(\\ln\\sum_a e^{Q}-\\mathbb{E}_{\\mu}[Q])$ 显式压低 $\\mathrm{OOD}$ 估值；$\\mathrm{IQL}$ 通过非对称期望分位数损失 $L_2^\\tau(u)=|\\tau-\\mathbb{I}(u<0)|u^2$ 仅在数据样本内逼近上包络 $V_\\tau$，全程不查询 $\\mathrm{OOD}$ 动作",
              "$\\mathrm{CQL}$ 完全不更新状态-动作价值函数，仅做行为克隆；$\\mathrm{IQL}$ 需要反复向环境在线采样未见动作",
              "当 $\\mathrm{IQL}$ 取 $\\tau = 0.50$ 时逼近支撑内最大值，取 $\\tau \\to 1^-$ 时退化为行为策略均值",
              "无论 $\\alpha_{\\mathrm{CQL}}$ 增大到多大，$\\mathrm{CQL}$ 都不会影响支撑内已见动作之间的相对排序"
            ],
            answer: 0,
            explain: "$\\mathrm{CQL}$ 在目标中显式惩罚高估的支撑外动作（但 $\\alpha_{\\mathrm{CQL}}$ 过大时会过度推高高频次优动作）；$\\mathrm{IQL}$ 在 $\\tau \\in (0.5, 1)$ 时对正残差赋重权 $\\tau$，使 $V_\\tau(s)$ 严格在支撑内逼近 $\\max_{a\\in\\mathrm{supp}(\\mu)}Q(s,a)$，全程实现零 $\\mathrm{OOD}$ 查询。"
          },
          {
            type: "choice",
            prompt: "3. 在潜空间世界模型规划（如 MBPO 与 MuZero）中，当单步世界模型近似误差 $\\varepsilon_m$ 增大时，最优想象滚出步数 $H^\\star$ 及总误差曲线如何变化？",
            options: [
              "最优步数 $H^\\star$ 右移增大，因为更长的想象链可完全抵消模型偏差",
              "复合模型误差随步数 $H$ 加速膨胀，导致总误差 U 形谷底的最优步数 $H^\\star$ 向左移动，此时应采用更短的想象视野",
              "总误差仅取决于折扣率 $\\gamma^H$，与单步模型误差 $\\varepsilon_m$ 无关",
              "增大 $H$ 会使折扣率 $\\gamma$ 变为负值从而破坏 Bellman 方程"
            ],
            answer: 1,
            explain: "世界模型规划误差满足 U 形权衡 $E(H) \\le \\Delta_0\\gamma^H + C\\varepsilon_m H(H+1)/2$：末步自举误差随 $H$ 指数衰减，而模型复合偏差随 $H$ 加速增长；当 $\\varepsilon_m$ 增大时，复合偏差更早超过自举收益，故最优步数 $H^\\star$ 必须左移。"
          },
          {
            type: "choice",
            prompt: "4. 在对称双人零和“石头剪刀布”自对弈博弈中，为何朴素独立梯度上升往往无法收敛到混合纳什均衡 $x^\\star = (\\tfrac{1}{3}, \\tfrac{1}{3}, \\tfrac{1}{3})$，而外梯度（extragradient）可以收敛？",
            options: [
              "因为对手策略同步更新导致各自面临的环境非平稳且零和梯度场呈旋转结构，独立梯度使用过期梯度产生外旋循环；外梯度先试探一步计算前瞻点处的梯度再更新，有效抵消旋转相位滞后并向 $x^\\star$ 收缩",
              "因为石头剪刀布博弈在混合策略单纯形 $\\Delta_3$ 上不存在任何纳什均衡",
              "因为独立梯度把所有动作概率强制设为 $0$，而外梯度只允许纯策略",
              "因为外梯度将双人零和博弈改写成了单人静态行为克隆问题"
            ],
            answer: 0,
            explain: "零和收益矩阵 $A$ 反对称，梯度场与到纳什均衡的半径正交，同步前向欧拉步（独立梯度）会不断向单纯形边界外旋循环；外梯度先迈出半步 $\\tilde{y}_k$ 获取前瞻梯度 $A\\tilde{y}_k$ 再回原点更新，近似隐式中点法，使到 $x^\\star$ 的距离单调收缩。"
          }
        ]
      }
    ]
  });
})();
