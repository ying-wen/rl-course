/* ==========================================================================
   第 15 章：持续学习器与全程回报 (v2.1 分步引导与离线 KaTeX 版)
   4 节拍交互式矢量动画 · 严格对齐 Slides v2.1 Academic Blue 视觉语言
   统一数学记号：受限学习器类 L(κ)、全程在线回报 J_T(L)、随机游走追踪与
                稳态卡尔曼最优步长 α*、在线计算价值 VOC(k) 与最优停时 k*
   ========================================================================== */
(function () {
  "use strict";

  /* ========================================================================
     通用数值、确定性伪随机数与 UI 控件同步辅助函数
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

  function fmtSigned(v, digits) {
    const d = digits === undefined ? 2 : digits;
    const n = Number(v);
    if (!isFinite(n)) return (0).toFixed(d);
    const clean = Math.abs(n) < 0.5 * Math.pow(10, -d) ? 0 : n;
    return (clean >= 0 ? "+" : "-") + Math.abs(clean).toFixed(d);
  }

  function polylinePath(pts) {
    if (!pts || !pts.length) return "";
    return pts.map((pt, i) => `${i === 0 ? "M" : "L"} ${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`).join(" ");
  }

  /* Mulberry32 确定性 PRNG 与 Box-Muller 高斯采样器 */
  function mulberry32(seed) {
    let a = (seed >>> 0) || 1;
    return function () {
      a |= 0;
      a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function makeGaussian(rng) {
    let spare = null;
    return function () {
      if (spare !== null) {
        const v = spare;
        spare = null;
        return v;
      }
      const u1 = Math.max(1e-9, rng());
      const u2 = rng();
      const mag = Math.sqrt(-2.0 * Math.log(u1));
      spare = mag * Math.sin(2.0 * Math.PI * u2);
      return mag * Math.cos(2.0 * Math.PI * u2);
    };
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
     核心数学引擎 1（节拍 1）：受限学习器类 L(κ) 与单一不重置经验流全程回报
     ======================================================================== */
  const B1_MAX_T = 200;
  const B1_SHIFTS = [65, 135];

  function b1PlateauRate(kappa) {
    return 0.72 + 0.78 * (kappa / (kappa + 0.25));
  }

  function b1AdaptTau(kappa) {
    return 5.5 + 10.5 * (1.0 - kappa);
  }

  function b1OracleRate(t) {
    if (t <= B1_SHIFTS[0]) return 1.60 - 0.14 * Math.exp(-(t - 1) / 2.2);
    if (t <= B1_SHIFTS[1]) return 1.60 - 0.18 * Math.exp(-(t - B1_SHIFTS[0] - 1) / 2.4);
    return 1.60 - 0.18 * Math.exp(-(t - B1_SHIFTS[1] - 1) / 2.4);
  }

  function b1FixedRate(t) {
    if (t <= B1_SHIFTS[0]) return 0.98;
    if (t <= B1_SHIFTS[1]) return 0.46;
    return 0.40;
  }

  function b1LearnerRate(t, kappa) {
    const rMax = b1PlateauRate(kappa);
    const tau = b1AdaptTau(kappa);
    if (t <= B1_SHIFTS[0]) {
      return rMax - (rMax - 0.20) * Math.exp(-(t - 1) / tau);
    }
    if (t <= B1_SHIFTS[1]) {
      return rMax - (rMax - 0.40) * Math.exp(-(t - B1_SHIFTS[0] - 1) / (0.85 * tau));
    }
    return rMax - (rMax - 0.36) * Math.exp(-(t - B1_SHIFTS[1] - 1) / (0.85 * tau));
  }

  function computeBeat1Stream(kappa, T) {
    const tInt = clampVal(Math.round(T), 20, B1_MAX_T);
    const rOra = [];
    const rLrn = [];
    const rFix = [];
    const jOra = [];
    const jLrn = [];
    const jFix = [];
    let sOra = 0;
    let sLrn = 0;
    let sFix = 0;
    let crossT = null;

    for (let t = 1; t <= B1_MAX_T; t++) {
      const vo = b1OracleRate(t);
      const vl = b1LearnerRate(t, kappa);
      const vf = b1FixedRate(t);
      sOra += vo;
      sLrn += vl;
      sFix += vf;
      const ao = sOra / t;
      const al = sLrn / t;
      const af = sFix / t;
      rOra.push([t, vo]);
      rLrn.push([t, vl]);
      rFix.push([t, vf]);
      jOra.push([t, ao]);
      jLrn.push([t, al]);
      jFix.push([t, af]);
      if (crossT === null && t > 3 && al >= af) {
        crossT = t;
      }
    }

    const avgOra = jOra[tInt - 1][1];
    const avgLrn = jLrn[tInt - 1][1];
    const avgFix = jFix[tInt - 1][1];
    const sumLrn = avgLrn * tInt;
    const sumOra = avgOra * tInt;
    const sumFix = avgFix * tInt;

    // 冻结测试对照窗口：仅抽检期末最后 20%（至少 8 步），略去前期探索与切换损耗
    const winLen = Math.max(8, Math.round(0.20 * tInt));
    const winStart = tInt - winLen + 1;
    let fzLrn = 0;
    let fzFix = 0;
    for (let t = winStart; t <= tInt; t++) {
      fzLrn += rLrn[t - 1][1];
      fzFix += rFix[t - 1][1];
    }
    fzLrn /= winLen;
    fzFix /= winLen;

    // 探索与适应累计代价（相对先知）
    const regretOra = sumOra - sumLrn;
    const frozenBias = fzLrn - avgLrn;
    const rMax = b1PlateauRate(kappa);
    const tau = b1AdaptTau(kappa);

    // 预算前沿曲线 κ -> (rMax, J_bar_T)
    const frontier = [];
    for (let i = 0; i <= 34; i++) {
      const k = 0.15 + (0.85 * i) / 34;
      let acc = 0;
      for (let t = 1; t <= tInt; t++) acc += b1LearnerRate(t, k);
      frontier.push({ k, rMax: b1PlateauRate(k), avgJ: acc / tInt });
    }

    return {
      tInt, rOra, rLrn, rFix, jOra, jLrn, jFix, crossT,
      avgOra, avgLrn, avgFix, sumOra, sumLrn, sumFix,
      winStart, winLen, fzLrn, fzFix, frozenBias, regretOra,
      rMax, tau, frontier
    };
  }

  /* ========================================================================
     核心数学引擎 2（节拍 2）：非平稳追踪实时随机仿真与命题 15.2 精确解析界
     ======================================================================== */
  const B2_MAX_T = 200;
  const B2_OBS_SIGMA = 0.80;
  const B2_OBS_R = B2_OBS_SIGMA * B2_OBS_SIGMA; // 0.64

  function b2OptimalAlpha(delta) {
    const q = delta * delta;
    if (q <= 1e-12) return 0;
    return (Math.sqrt(q * q + 4 * q * B2_OBS_R) - q) / (2 * B2_OBS_R);
  }

  function b2SteadyMSE(alpha, delta) {
    const a = clampVal(alpha, 0.01, 1.95);
    const q = delta * delta;
    return (a * a * B2_OBS_R + q) / (a * (2 - a));
  }

  function generateBeat2Track(delta, alpha, driftType, seed) {
    const rng = mulberry32(seed * 7919 + 104729);
    const randn = makeGaussian(rng);
    const q = delta * delta;
    const r = B2_OBS_R;

    const theta = [];
    const obs = [];
    const estDec = [];
    const estConst = [];
    const cumMseDec = [];
    const cumMseConst = [];
    const theoDec = [];
    const theoConst = [];

    let th = 0;
    let hd = 0;
    let hc = 0;
    let sqSumDec = 0;
    let sqSumConst = 0;

    // 理论单步与累计平均 MSE 递推（随机游走精确闭式）
    let pConst = 0;
    let theoSumDec = 0;
    let theoSumConst = 0;
    let flipT = null;
    let empFlipT = null;

    for (let t = 1; t <= B2_MAX_T; t++) {
      if (driftType === "jump") {
        const base = t < 65 ? 0 : t < 135 ? 6.2 * delta : -5.0 * delta;
        th = base + 0.18 * delta * randn();
      } else if (t > 1) {
        th = th + delta * randn();
      }
      const y = th + B2_OBS_SIGMA * randn();
      const prevHd = t === 1 ? y : hd;
      const prevHc = t === 1 ? y : hc;

      // 预测误差（用已有估计预测本步真实值）
      const eDec = prevHd - th;
      const eConst = prevHc - th;
      sqSumDec += eDec * eDec;
      sqSumConst += eConst * eConst;

      // 退火步长 1/t 与常数步长 α 更新
      hd = t === 1 ? y : hd + (1 / t) * (y - hd);
      hc = t === 1 ? y : hc + alpha * (y - hc);

      theta.push(th);
      obs.push(y);
      estDec.push(hd);
      estConst.push(hc);
      const emd = sqSumDec / t;
      const emc = sqSumConst / t;
      cumMseDec.push(emd);
      cumMseConst.push(emc);

      if (t === 1) {
        pConst = r + q;
      } else {
        pConst = (1 - alpha) * (1 - alpha) * pConst + alpha * alpha * r + q;
      }
      const pDec = r / t + (q * (t + 1) * (2 * t + 1)) / (6 * t);
      theoSumDec += pDec;
      theoSumConst += pConst;
      const td = theoSumDec / t;
      const tc = theoSumConst / t;
      theoDec.push(td);
      theoConst.push(tc);

      if (flipT === null && t > 2 && q > 1e-10 && tc < td) {
        flipT = t;
      }
      if (empFlipT === null && t > 5 && emc < emd) {
        empFlipT = t;
      }
    }

    return {
      theta, obs, estDec, estConst,
      cumMseDec, cumMseConst, theoDec, theoConst,
      flipT: driftType === "rw" ? flipT : empFlipT
    };
  }

  function ensureBeat2Sim(sim, params) {
    const key = `${params.delta.toFixed(3)}|${params.alpha.toFixed(3)}|${params.driftType}|${sim.seed}`;
    if (sim.cacheKey !== key || !sim.track) {
      sim.track = generateBeat2Track(params.delta, params.alpha, params.driftType, sim.seed);
      sim.cacheKey = key;
    }
    return sim.track;
  }

  /* ========================================================================
     核心数学引擎 3（节拍 3）：在线算力分配（VOC）与思考–行动双时钟
     ======================================================================== */
  const B3_VMAX = 6.40;
  const B3_K0 = 4.20;
  const B3_KMAX = 20.0;
  const B3_TWIN = 12.0;

  function evalVOC(k, rEnv, tauThink, driftLam) {
    const kk = Math.max(0, k);
    const gain = B3_VMAX * (1 - Math.exp(-kk / B3_K0));
    const stale = Math.exp(-driftLam * kk * tauThink);
    const dV = gain * stale;
    const cost = rEnv * kk * tauThink;
    const voc = dV - cost;
    const dGain = (B3_VMAX / B3_K0) * Math.exp(-kk / B3_K0);
    const dVPrime = dGain * stale - driftLam * tauThink * dV;
    const costPrime = rEnv * tauThink;
    const vocPrime = dVPrime - costPrime;
    return { k: kk, gain, stale, dV, cost, voc, dVPrime, costPrime, vocPrime };
  }

  function solveBeat3VOC(rEnv, tauThink, driftLam) {
    let bestK = 0;
    let bestVoc = evalVOC(0, rEnv, tauThink, driftLam).voc;
    const N = 240;
    const curve = [];
    for (let i = 0; i <= N; i++) {
      const k = (B3_KMAX * i) / N;
      const ev = evalVOC(k, rEnv, tauThink, driftLam);
      curve.push(ev);
      if (ev.voc > bestVoc) {
        bestVoc = ev.voc;
        bestK = k;
      }
    }
    // 二分精化最优停时 k*
    if (bestK > 0 && bestK < B3_KMAX) {
      let lo = Math.max(0, bestK - B3_KMAX / N);
      let hi = Math.min(B3_KMAX, bestK + B3_KMAX / N);
      for (let it = 0; it < 28; it++) {
        const mid = 0.5 * (lo + hi);
        if (evalVOC(mid, rEnv, tauThink, driftLam).vocPrime > 0) lo = mid;
        else hi = mid;
      }
      bestK = 0.5 * (lo + hi);
    }
    const optEv = evalVOC(bestK, rEnv, tauThink, driftLam);

    // 寻找 VOC 由正转负的盈亏平衡点 k_zero
    let kZero = null;
    for (let i = 1; i < curve.length; i++) {
      if (curve[i - 1].k >= bestK && curve[i - 1].voc >= 0 && curve[i].voc < 0) {
        let lo = curve[i - 1].k;
        let hi = curve[i].k;
        for (let it = 0; it < 24; it++) {
          const mid = 0.5 * (lo + hi);
          if (evalVOC(mid, rEnv, tauThink, driftLam).voc >= 0) lo = mid;
          else hi = mid;
        }
        kZero = 0.5 * (lo + hi);
        break;
      }
    }
    return { curve, bestK, optEv, kZero };
  }

  const B3_EX15_11 = [
    { k: 0, rem: 10, rate: 1.00, total: 10.00, voc: 0.00 },
    { k: 1, rem: 9, rate: 1.30, total: 11.70, voc: 1.70 },
    { k: 2, rem: 8, rate: 1.38, total: 11.04, voc: 1.04 },
    { k: 3, rem: 7, rate: 1.40, total: 9.80, voc: -0.20 }
  ];

  /* ========================================================================
     注册第 15 章交互动画课 (v2.1)
     ======================================================================== */
  window.RLMorph.register({
    id: "ch15",
    num: 15,
    title: "持续学习器与全程回报",
    subtitle: "刻画受限资源预算下的持续学习器类与单一经验流全程回报，通过实时随机追踪演示衰减步长与常步长之间的视界反转，并用在线计算价值（VOC）权衡思考时钟与行动时钟。",
    takeaway: "持续学习器在单一不重置的经验流上运行，受限于存储与单步算力预算；全程在线回报将每一次探索与更新步等权计入总成绩，不存在免费重置或离线预热；在非平稳环境中，衰减步长追踪误差线性发散，而常步长保持有界稳态误差，导致不同评价视界下学习器排序发生反转；在线计算价值（VOC）要求仅在思考带来的边际决策收益超过延迟机会成本时继续规划。",
    tags: ["持续学习器", "全程回报", "预算约束", "非平稳追踪", "视界反转", "在线算力分配"],
    footer: "第 15 章 · 持续学习器与全程回报（Slides v2.1 Academic Blue 统一记号）",
    beats: [
      /* ====================================================================
         节拍 1（概念）：受限预算类 L(κ) 与全程在线回报 J_T(L)
         ==================================================================== */
      {
        tag: "概念",
        shortTitle: "预算类与全程回报",
        title: "受限预算类 $\\mathfrak{L}(\\kappa)$ 与全程在线回报 $J_T(L)$",
        core: "单一不重置经验流上，全程回报 $J_T(L)$ 将每一步探索与试错全部计入受限学习器总成绩",
        caption: "左侧观察单一不重置时间轴上的瞬时奖励率与累计平均全程回报；右侧调节资源预算 $\\kappa$ 与评价视界 $T$，对比全程在线评价与期末冻结测试之间的偏差。",
        steps: [
          {
            short: "单一经验流与预算类 $\\mathfrak{L}(\\kappa)$",
            focus: "stream",
            duration: 6.8,
            caption: "持续强化学习在唯一一条不重置的时间轴 $t=1,\\dots,T$ 上运行。受限学习器 $L\\in\\mathfrak{L}(\\kappa)$ 受四维资源预算 $\\kappa=(B_{\\mathrm{mem}},C_{\\mathrm{act}},C_{\\mathrm{upd}},\\Delta t_{\\max})$ 约束，在环境规律两次突变（$t=65, 135$）后必须在线重新适应，而无界先知则构成理论上限。",
            onEnter(sim, params) {
              if (sim) sim.userOverride = false;
              params.kappa = 0.55;
              params.T = 140;
              params.evalMode = "lifetime";
              syncDockSlider(0, 0.55, "0.55");
              syncDockSlider(1, 140, "140");
              syncDockToggle(0, 0);
            }
          },
          {
            short: "全程在线回报 vs 冻结测试盲区",
            focus: "frozen",
            duration: 7.2,
            caption: "若改用传统「冻结测试」仅抽检期末 $20\\%$ 稳态窗口，会完全掩盖前期探索与切换适应期的低谷损耗，给出虚高分数；而全程在线回报 $J_T(L)=\\frac{1}{T}\\sum_{t=1}^T R_t$ 对生命期内每一步等权计分，没有免费预热。",
            onEnter(sim, params) {
              if (sim) sim.userOverride = false;
              params.kappa = 0.55;
              params.T = 130;
              params.evalMode = "frozen";
              syncDockSlider(0, 0.55, "0.55");
              syncDockSlider(1, 130, "130");
              syncDockToggle(0, 1);
            }
          },
          {
            short: "探索代价与短视界排序反转",
            focus: "flip",
            duration: 7.2,
            caption: "当评价视界缩短至 $T=30$ 时，主动探索的持续学习器前期投入的试错代价尚未来得及收回，反而落后于零探索的固定策略 $\\pi_{\\mathrm{fix}}$；同一对学习器在不同视界 $T$ 下排序相反，这正是持续学习中的视界反转。",
            onEnter(sim, params) {
              if (sim) sim.userOverride = false;
              params.kappa = 0.55;
              params.T = 30;
              params.evalMode = "lifetime";
              syncDockSlider(0, 0.55, "0.55");
              syncDockSlider(1, 30, "30");
              syncDockToggle(0, 0);
            }
          },
          {
            short: "拖动容量 $\\kappa$ 与视界 $T$ 探索",
            focus: "free",
            duration: 7.4,
            caption: "直接拖动左下角视界手柄 $T$ 或右侧预算前沿手柄 $\\kappa$，观察四维资源上限如何沿凹前沿抬升稳态奖励率并缩短适应时间常数，从而决定跨过交点的时机。",
            onEnter(sim, params) {
              if (sim && sim.userOverride) return;
              params.kappa = 0.70;
              params.T = 165;
              params.evalMode = "lifetime";
              syncDockSlider(0, 0.70, "0.70");
              syncDockSlider(1, 165, "165");
              syncDockToggle(0, 0);
            }
          }
        ],
        controls: [
          { id: "kappa", type: "slider", label: "资源预算 $\\kappa$", min: 0.15, max: 1.00, step: 0.05, default: 0.55, format: v => Number(v).toFixed(2) },
          { id: "T", type: "slider", label: "评价视界 $T$", min: 20, max: 200, step: 5, default: 140, format: v => String(Math.round(v)) },
          {
            id: "evalMode", type: "toggle", label: "评价口径", default: "lifetime",
            options: [
              { value: "lifetime", label: "全程在线" },
              { value: "frozen", label: "冻结测试对照" }
            ]
          },
          {
            id: "presetFlip", type: "button", label: "跳转短视界反转", variant: "gold",
            onClick(params, sim, ctx) {
              if (sim) sim.userOverride = true;
              params.T = 30;
              params.kappa = 0.55;
              params.evalMode = "lifetime";
              syncDockSlider(0, 0.55, "0.55");
              syncDockSlider(1, 30, "30");
              syncDockToggle(0, 0);
              ctx.rerender();
            }
          }
        ],
        sim: {
          init() { return { userOverride: false }; }
        },
        render(g, progress, params, S, ctx) {
          const P = S.P;
          const sim = ctx.sim;
          const hover = ctx.hoverKey;
          const focus = ctx.stepFocus || "free";
          const kappa = clampVal(params.kappa, 0.15, 1.0);
          const T = clampVal(Math.round(params.T), 20, B1_MAX_T);
          const isFrozen = params.evalMode === "frozen";
          const reveal = ctx.isThumbnail ? 1 : easeOutCubic(clampVal(ctx.stepT * 1.45, 0.25, 1));
          const data = computeBeat1Stream(kappa, T);

          /* ---------- 左侧主卡片：单一经验流双轨图 ---------- */
          const lx = 42, ly = 154, lw = 788, lh = 600;
          S.card(g, {
            x: lx, y: ly, w: lw, h: lh,
            badge: "单流", title: "单一不重置经验流：瞬时奖励与累计平均回报",
            accent: P.brand, headerFill: "#F8FAFC"
          });

          // 上子图：瞬时奖励率 r_t
          const p1x = lx + 64, p1y = ly + 72, p1w = lw - 92, p1h = 220;
          const sx = t => p1x + ((t - 1) / (B1_MAX_T - 1)) * p1w;
          const sy1 = v => p1y + p1h - (v / 1.80) * p1h;

          g.appendChild(S.el("rect", { x: p1x, y: p1y, width: p1w, height: p1h, fill: "#FAFCFF", stroke: "#CBD5E1", "stroke-width": 1.1 }));

          // 阶段背景条与切换竖线
          const regBounds = [[1, 65, "阶段一"], [65, 135, "阶段二（规律切换）"], [135, 200, "阶段三（规律切换）"]];
          regBounds.forEach(([a, b, lbl], idx) => {
            if (idx % 2 === 1) {
              g.appendChild(S.el("rect", { x: sx(a), y: p1y, width: sx(b) - sx(a), height: p1h, fill: "#EFF6FF", opacity: 0.45 }));
            }
            g.appendChild(S.el("text", {
              x: (sx(a) + sx(b)) / 2, y: p1y + 18, fill: P.subtle, "font-size": 12.5, "font-weight": 700, "text-anchor": "middle"
            }, lbl));
          });

          // 冻结测试高亮窗口或探索代价阴影
          if (isFrozen) {
            const fx1 = sx(data.winStart);
            const fx2 = sx(T);
            g.appendChild(S.el("rect", {
              x: fx1, y: p1y, width: Math.max(4, fx2 - fx1), height: p1h,
              fill: P.goldLight, "fill-opacity": 0.22, stroke: P.gold, "stroke-width": 1.4, "stroke-dasharray": "5 3"
            }));
            g.appendChild(S.el("text", {
              x: (fx1 + fx2) / 2, y: p1y + p1h - 10, fill: P.gold, "font-size": 12, "font-weight": 800, "text-anchor": "middle"
            }, "仅抽检此处"));
          } else {
            // 填充前期探索损耗区（学习器 < 固定策略）
            const shadePts = [];
            for (let t = 1; t <= Math.min(T, 65); t++) {
              const vl = data.rLrn[t - 1][1];
              const vf = data.rFix[t - 1][1];
              if (vl <= vf) shadePts.push([t, vl, vf]);
            }
            if (shadePts.length >= 2) {
              const top = shadePts.map(p => [sx(p[0]), sy1(p[2])]);
              const bot = shadePts.slice().reverse().map(p => [sx(p[0]), sy1(p[1])]);
              g.appendChild(S.el("path", {
                d: polylinePath(top.concat(bot)) + " Z",
                fill: P.redLight, "fill-opacity": focus === "flip" ? 0.26 : 0.14
              }));
            }
          }

          // 网格线与刻度
          [0, 0.6, 1.2, 1.8].forEach(yv => {
            const yy = sy1(yv);
            g.appendChild(S.el("line", { x1: p1x, y1: yy, x2: p1x + p1w, y2: yy, stroke: "#E2E8F0", "stroke-width": 1 }));
            g.appendChild(S.el("text", { x: p1x - 8, y: yy + 4, fill: P.subtle, "font-size": 12.5, "text-anchor": "end" }, yv.toFixed(1)));
          });
          B1_SHIFTS.forEach(ts => {
            const xx = sx(ts);
            g.appendChild(S.el("line", { x1: xx, y1: p1y, x2: xx, y2: p1y + p1h, stroke: P.red, "stroke-width": 1.3, "stroke-dasharray": "5 4", opacity: 0.7 }));
          });

          // 截断线后的淡灰遮罩
          if (T < B1_MAX_T) {
            g.appendChild(S.el("rect", {
              x: sx(T), y: p1y, width: p1x + p1w - sx(T), height: p1h,
              fill: "#FFFFFF", "fill-opacity": 0.62
            }));
          }

          // 三条曲线
          const maxDraw = Math.max(2, Math.round(B1_MAX_T * (focus === "stream" ? reveal : 1)));
          const drawSeries = (arr, syFn, color, width, dash, op) => {
            const pts = arr.slice(0, maxDraw).map(pt => [sx(pt[0]), syFn(pt[1])]);
            g.appendChild(S.el("path", {
              d: polylinePath(pts), fill: "none", stroke: color, "stroke-width": width,
              "stroke-dasharray": dash || undefined, "stroke-linecap": "round", opacity: op === undefined ? 1 : op
            }));
          };
          drawSeries(data.rOra, sy1, P.gold, 2.3, "7 4", 0.9);
          drawSeries(data.rFix, sy1, P.teal, 2.2, "3 4", 0.85);
          drawSeries(data.rLrn, sy1, P.brand, 3.0, null, 1);

          // 纵轴与图例
          S.mathLabel(g, { x: p1x - 36, y: p1y + p1h / 2, tex: "R_t", size: 15, color: P.slate, w: 50, h: 28 });
          const legItems = [
            { color: P.gold, dash: "6 3", text: "无界先知" },
            { color: P.brand, dash: null, text: "受限学习器" },
            { color: P.teal, dash: "3 3", text: "固定策略" }
          ];
          legItems.forEach((it, i) => {
            const lx0 = p1x + p1w - 292 + i * 96;
            const ly0 = p1y + p1h - 14;
            g.appendChild(S.el("line", { x1: lx0, y1: ly0 - 4, x2: lx0 + 20, y2: ly0 - 4, stroke: it.color, "stroke-width": 2.6, "stroke-dasharray": it.dash || undefined }));
            g.appendChild(S.el("text", { x: lx0 + 25, y: ly0, fill: P.slate, "font-size": 12, "font-weight": 700 }, it.text));
          });

          // 下子图：累计平均全程回报 J_T(L) / T
          const p2x = p1x, p2y = p1y + p1h + 44, p2w = p1w, p2h = 224;
          const sy2 = v => p2y + p2h - (v / 1.80) * p2h;
          g.appendChild(S.el("rect", { x: p2x, y: p2y, width: p2w, height: p2h, fill: "#FFFFFF", stroke: "#CBD5E1", "stroke-width": 1.1 }));

          [0, 0.6, 1.2, 1.8].forEach(yv => {
            const yy = sy2(yv);
            g.appendChild(S.el("line", { x1: p2x, y1: yy, x2: p2x + p2w, y2: yy, stroke: "#E2E8F0", "stroke-width": 1 }));
            g.appendChild(S.el("text", { x: p2x - 8, y: yy + 4, fill: P.subtle, "font-size": 12.5, "text-anchor": "end" }, yv.toFixed(1)));
          });
          [1, 40, 80, 120, 160, 200].forEach(tv => {
            const xx = sx(tv);
            g.appendChild(S.el("line", { x1: xx, y1: p2y, x2: xx, y2: p2y + p2h, stroke: "#F1F5F9", "stroke-width": 1 }));
            g.appendChild(S.el("text", { x: xx, y: p2y + p2h + 18, fill: P.subtle, "font-size": 12.5, "text-anchor": "middle" }, String(tv)));
          });
          B1_SHIFTS.forEach(ts => {
            g.appendChild(S.el("line", { x1: sx(ts), y1: p2y, x2: sx(ts), y2: p2y + p2h, stroke: P.red, "stroke-width": 1.1, "stroke-dasharray": "4 4", opacity: 0.45 }));
          });

          // 累计平均曲线
          drawSeries(data.jOra, sy2, P.gold, 2.2, "7 4", 0.9);
          drawSeries(data.jFix, sy2, P.teal, 2.3, "3 4", 0.9);
          drawSeries(data.jLrn, sy2, P.brand, 3.2, null, hover === "jt" ? 1 : 0.98);

          // 冻结测试水平虚线对照
          if (isFrozen) {
            const fzY = sy2(data.fzLrn);
            g.appendChild(S.el("line", { x1: p2x, y1: fzY, x2: sx(T), y2: fzY, stroke: P.gold, "stroke-width": 2.0, "stroke-dasharray": "6 3" }));
            mathPill(g, S, {
              x: p2x + 12, y: fzY - 16,
              text: `冻结测试均率 ${data.fzLrn.toFixed(2)}`,
              color: P.gold, bg: P.goldPale, fontSize: 12, h: 24
            });
          }

          // 标注视界反转交点
          if (data.crossT !== null && data.crossT <= B1_MAX_T) {
            const cx = sx(data.crossT);
            const cy = sy2(data.jLrn[data.crossT - 1][1]);
            g.appendChild(S.el("circle", { cx, cy, r: 6, fill: P.purple, stroke: "#fff", "stroke-width": 2 }));
            mathPill(g, S, {
              x: clampVal(cx + 8, p2x + 8, p2x + p2w - 150),
              y: cy + 26,
              text: `反转交点 $T=${data.crossT}$`,
              color: P.purple, bg: P.purplePale, fontSize: 12, h: 24, w: 132
            });
          }

          // 评价截止竖线 t = T 贯通上下两图
          const tx = sx(T);
          g.appendChild(S.el("line", { x1: tx, y1: p1y, x2: tx, y2: p1y + p1h, stroke: P.navy, "stroke-width": 1.8, "stroke-dasharray": "4 3", opacity: 0.75 }));
          g.appendChild(S.el("line", { x1: tx, y1: p2y, x2: tx, y2: p2y + p2h, stroke: P.navy, "stroke-width": 2.0 }));

          // 当前截止点标注
          g.appendChild(S.el("circle", { cx: tx, cy: sy2(data.avgOra), r: 4.5, fill: P.gold, stroke: "#fff", "stroke-width": 1.5 }));
          g.appendChild(S.el("circle", { cx: tx, cy: sy2(data.avgFix), r: 4.5, fill: P.teal, stroke: "#fff", "stroke-width": 1.5 }));

          S.mathLabel(g, { x: p2x - 36, y: p2y + p2h / 2, tex: "\\bar{J}_T", size: 15, color: P.brand, w: 50, h: 28 });
          S.richText(g, {
            x: p2x + p2w / 2 - 120, y: p2y + p2h + 20, w: 240, h: 22,
            text: "原始时间步 $t$（无回合重置）", fontSize: 12.8, weight: 600, color: P.muted, align: "center"
          });
          S.richText(g, {
            x: p2x + 6, y: p1y + p1h + 14, w: 380, h: 24,
            text: "累计平均全程回报 $J_T(L) = \\frac{1}{T}\\sum_{t=1}^{T} R_t$", fontSize: 13.8, weight: 700, color: P.navy
          });

          // 可拖动手柄 1：视界 T
          S.draggable(g, {
            id: "ch15-b1-T",
            x: tx,
            y: sy2(data.avgLrn),
            r: 12,
            color: P.brand,
            label: `T=${T}`,
            sub: data.avgLrn.toFixed(2),
            pulse: focus === "flip" || focus === "free",
            ctx,
            onDrag(mx) {
              if (sim) sim.userOverride = true;
              const rawT = 1 + ((mx - p2x) / p2w) * (B1_MAX_T - 1);
              const snapped = clampVal(Math.round(rawT / 5) * 5, 20, B1_MAX_T);
              if (snapped !== params.T) {
                params.T = snapped;
                syncDockSlider(1, snapped, String(snapped));
                ctx.rerender();
              }
            }
          });

          /* ---------- 右侧卡片：预算前沿与 KPI ---------- */
          const rx = 850, ry = 154, rw = 708, rh = 600;
          S.card(g, {
            x: rx, y: ry, w: rw, h: rh,
            badge: "预算", title: "四维资源约束与容量–回报前沿",
            accent: P.teal, headerFill: "#F8FAFC"
          });

          // 四维预算条 + 学习器内部状态
          const budgets = [
            { tex: "B_{\\mathrm{mem}}", name: "存储上限", val: `${Math.round(16 + kappa * 240)} KB`, frac: kappa, col: P.brand },
            { tex: "C_{\\mathrm{act}}", name: "行动算力", val: `${(0.4 + kappa * 3.6).toFixed(1)} MF`, frac: Math.min(1, kappa * 0.96), col: P.teal },
            { tex: "C_{\\mathrm{upd}}", name: "更新算力", val: `${(0.6 + kappa * 5.4).toFixed(1)} MF`, frac: Math.min(1, kappa * 1.04), col: P.purple },
            { tex: "\\Delta t_{\\max}", name: "实时期限", val: `${Math.round(8 + kappa * 42)} ms`, frac: 0.25 + 0.75 * kappa, col: P.gold }
          ];
          budgets.forEach((b, i) => {
            const colIdx = i % 2;
            const rowIdx = Math.floor(i / 2);
            const bx = rx + 20 + colIdx * 340;
            const by = ry + 64 + rowIdx * 52;
            const bw = 326;
            g.appendChild(S.el("rect", { x: bx, y: by, width: bw, height: 42, rx: 8, fill: "#F8FAFC", stroke: "#E2E8F0", "stroke-width": 1.1 }));
            S.tex(g, { x: bx + 8, y: by + 4, w: 62, h: 32, tex: b.tex, fontSize: 13.5, color: b.col, align: "left" });
            g.appendChild(S.el("text", { x: bx + 72, y: by + 20, fill: P.slate, "font-size": 12.5, "font-weight": 700 }, b.name));
            g.appendChild(S.el("rect", { x: bx + 146, y: by + 13, width: 108, height: 12, rx: 6, fill: "#E2E8F0" }));
            g.appendChild(S.el("rect", { x: bx + 146, y: by + 13, width: Math.max(8, 108 * b.frac), height: 12, rx: 6, fill: b.col }));
            g.appendChild(S.el("text", { x: bx + bw - 10, y: by + 24, fill: P.navy, "font-size": 12, "font-weight": 700, "text-anchor": "end", "font-family": "ui-monospace, Menlo, monospace" }, b.val));
          });

          // 内部状态 M_t 提示带
          S.richText(g, {
            x: rx + 20, y: ry + 174, w: rw - 40, h: 28,
            text: "内部状态 $M_t=(Z_t, W_t, \\mathcal{B}_t, \\mathcal{K}_t)$ 受 $\\log_2|\\mathcal{M}|\\le B_{\\mathrm{mem}}$ 限制；当前适应时间常数 $\\tau(\\kappa)=" + data.tau.toFixed(1) + "$ 步",
            fontSize: 12.8, weight: 600, color: P.slate, align: "center",
            bg: P.mathWhisper, border: "#BFDBFE", rx: 7, pad: 4
          });

          // 容量–回报凹前沿图
          const fx = rx + 64, fy = ry + 220, fw = rw - 92, fh = 198;
          const sk = k => fx + ((k - 0.15) / 0.85) * fw;
          const syf = v => fy + fh - ((v - 0.5) / 1.15) * fh;

          g.appendChild(S.el("rect", { x: fx, y: fy, width: fw, height: fh, fill: "#FFFFFF", stroke: "#CBD5E1", "stroke-width": 1.1 }));
          [0.6, 0.9, 1.2, 1.5].forEach(yv => {
            const yy = syf(yv);
            g.appendChild(S.el("line", { x1: fx, y1: yy, x2: fx + fw, y2: yy, stroke: "#E2E8F0", "stroke-width": 1 }));
            g.appendChild(S.el("text", { x: fx - 8, y: yy + 4, fill: P.subtle, "font-size": 12, "text-anchor": "end" }, yv.toFixed(1)));
          });
          [0.2, 0.4, 0.6, 0.8, 1.0].forEach(kv => {
            const xx = sk(kv);
            g.appendChild(S.el("text", { x: xx, y: fy + fh + 17, fill: P.subtle, "font-size": 12, "text-anchor": "middle" }, kv.toFixed(1)));
          });

          // 先知参考线 & 固定策略当前视界参考线
          g.appendChild(S.el("line", { x1: fx, y1: syf(data.avgOra), x2: fx + fw, y2: syf(data.avgOra), stroke: P.gold, "stroke-width": 1.7, "stroke-dasharray": "6 4" }));
          g.appendChild(S.el("line", { x1: fx, y1: syf(clampVal(data.avgFix, 0.52, 1.62)), x2: fx + fw, y2: syf(clampVal(data.avgFix, 0.52, 1.62)), stroke: P.teal, "stroke-width": 1.6, "stroke-dasharray": "3 3" }));

          // 稳态上限曲线 r_max(κ) 与当前视界实际均率 J_bar_T(L_κ)
          const rMaxPts = data.frontier.map(pt => [sk(pt.k), syf(clampVal(pt.rMax, 0.52, 1.62))]);
          const jBarPts = data.frontier.map(pt => [sk(pt.k), syf(clampVal(pt.avgJ, 0.52, 1.62))]);
          g.appendChild(S.el("path", { d: polylinePath(rMaxPts), fill: "none", stroke: P.tealLight, "stroke-width": 2.1, "stroke-dasharray": "5 3" }));
          g.appendChild(S.el("path", { d: polylinePath(jBarPts), fill: "none", stroke: P.brand, "stroke-width": 3.0 }));

          S.mathLabel(g, { x: fx + 84, y: fy + 18, tex: "r_{\\max}(\\kappa)", size: 13, color: P.teal, w: 96, h: 24 });
          S.mathLabel(g, { x: fx + 210, y: fy + 18, tex: "\\bar{J}_T(L_\\kappa)", size: 13, color: P.brand, w: 96, h: 24 });
          S.mathLabel(g, { x: fx + fw / 2, y: fy + fh + 32, tex: "\\kappa", size: 15, color: P.slate, w: 40, h: 22 });

          // 可拖动手柄 2：容量 κ
          const curKx = sk(kappa);
          const curKy = syf(clampVal(data.avgLrn, 0.52, 1.62));
          g.appendChild(S.el("line", { x1: curKx, y1: fy, x2: curKx, y2: fy + fh, stroke: P.teal, "stroke-width": 1.3, "stroke-dasharray": "4 3", opacity: 0.6 }));
          S.draggable(g, {
            id: "ch15-b1-kappa",
            x: curKx,
            y: curKy,
            r: 12,
            color: P.teal,
            label: `k=${kappa.toFixed(2)}`.replace("k=", "κ="),
            sub: data.avgLrn.toFixed(2),
            pulse: focus === "free",
            ctx,
            onDrag(mx) {
              if (sim) sim.userOverride = true;
              const rawK = 0.15 + ((mx - fx) / fw) * 0.85;
              const snapped = clampVal(Math.round(rawK * 20) / 20, 0.15, 1.0);
              if (Math.abs(snapped - params.kappa) > 1e-4) {
                params.kappa = snapped;
                syncDockSlider(0, snapped, snapped.toFixed(2));
                ctx.rerender();
              }
            }
          });

          // 底部 3 张 KPI 指标卡
          const lrnWins = data.avgLrn >= data.avgFix;
          const kpis = [
            {
              title: "受限学习器均率",
              val: data.avgLrn.toFixed(3),
              sub: `累计总和 ${data.sumLrn.toFixed(1)}`,
              col: P.brand, bg: P.pale
            },
            {
              title: "相对先知总遗憾",
              val: data.regretOra.toFixed(1),
              sub: `固定策略均率 ${data.avgFix.toFixed(3)}`,
              col: lrnWins ? P.teal : P.red, bg: lrnWins ? P.tealPale : P.redPale
            },
            {
              title: isFrozen ? "冻结测试虚高差" : "当前视界胜出者",
              val: isFrozen ? fmtSigned(data.frozenBias, 3) : (lrnWins ? "持续学习器" : "固定策略"),
              sub: isFrozen ? `末段均率 ${data.fzLrn.toFixed(3)}` : (data.crossT ? `交点在 T=${data.crossT}` : "尚未反超"),
              col: isFrozen ? P.gold : (lrnWins ? P.green : P.red),
              bg: isFrozen ? P.goldPale : (lrnWins ? P.greenPale : P.redPale)
            }
          ];
          kpis.forEach((kp, i) => {
            const kw = 212;
            const kx = rx + 20 + i * (kw + 16);
            const ky = ry + 472;
            g.appendChild(S.el("rect", { x: kx, y: ky, width: kw, height: 108, rx: 10, fill: kp.bg, stroke: kp.col, "stroke-opacity": 0.35, "stroke-width": 1.3 }));
            g.appendChild(S.el("text", { x: kx + kw / 2, y: ky + 28, fill: P.slate, "font-size": 13.5, "font-weight": 700, "text-anchor": "middle" }, kp.title));
            g.appendChild(S.el("text", { x: kx + kw / 2, y: ky + 66, fill: kp.col, "font-size": 24, "font-weight": 800, "text-anchor": "middle" }, kp.val));
            g.appendChild(S.el("text", { x: kx + kw / 2, y: ky + 92, fill: P.muted, "font-size": 12.2, "font-weight": 600, "text-anchor": "middle" }, kp.sub));
          });

          /* ---------- 底部联动公式带 ---------- */
          S.linkedEq(g, {
            x: 42, y: 770, w: 1516, h: 64, ctx, fontSize: 18, accent: P.brand,
            tokens: [
              { tex: "J_T(L) = \\frac{1}{T}\\sum_{t=1}^{T} R_t", key: "jt", color: P.brand, bg: P.pale, w: 268 },
              { text: "·", w: 26, color: P.muted },
              { tex: "L = (\\nu_M, b, U) \\in \\mathfrak{L}(\\kappa)", key: "cap", color: P.teal, bg: P.tealPale, w: 278 },
              { text: "·", w: 26, color: P.muted },
              { tex: `\\kappa = ${kappa.toFixed(2)},\\; T = ${T}`, key: "cur", color: P.navy, bg: "#FFFFFF", w: 206 },
              { text: "·", w: 26, color: P.muted },
              { tex: `\\mathrm{Regret}_T = ${data.regretOra.toFixed(1)}`, key: "reg", color: P.gold, bg: P.goldPale, w: 214 }
            ]
          });
        }
      },

      /* ====================================================================
         节拍 2（算法）：非平稳追踪与视界反转：衰减步长 1/t vs 常步长 α
         ==================================================================== */
      {
        tag: "算法",
        shortTitle: "非平稳追踪与视界反转",
        title: "非平稳追踪与视界反转：衰减步长 $1/t$ vs 常步长 $\\alpha$",
        core: "平稳世界中 $\\alpha_t=1/t$ 渐近最优；目标一旦漂移，其误差线性发散而被常步长 $\\alpha$ 反转",
        caption: "左侧实时演进真实随机游走或突变目标，比较衰减步长与常步长的轨迹及累计均方误差；右侧拖动常步长 $\\alpha$ 与漂移强度 $\\delta$ 定位最优步长 $\\alpha^\\star$ 与视界反转点。",
        steps: [
          {
            short: "平稳世界：衰减步长 $1/t$ 占优",
            focus: "stat",
            duration: 6.8,
            caption: "当漂移强度 $\\delta=0$（目标 $\\theta_t$ 静止不变）时，经典样本平均 $\\alpha_t=1/t$ 的均方误差按 $r/t \\to 0$ 渐近收敛，而常步长 $\\alpha$ 永远保留噪声方差底板 $\\frac{\\alpha r}{2-\\alpha}$，因此 $1/t$ 在平稳世界中始终占优。",
            onEnter(sim, params) {
              params.delta = 0.00;
              params.alpha = 0.24;
              params.driftType = "rw";
              if (sim) {
                sim.cursor = 24;
                sim.cacheKey = "";
              }
              syncDockSlider(0, 0.00, "0.00");
              syncDockSlider(1, 0.24, "0.24");
              syncDockToggle(0, 0);
            }
          },
          {
            short: "引入漂移：$1/t$ 滞后线性发散",
            focus: "drift",
            duration: 7.2,
            caption: "一旦目标按高斯随机游走 $\\theta_{t+1}=\\theta_t+\\xi_t$（$\\delta=0.18$）持续漂移，衰减步长 $\\alpha_t=1/t$ 对新观测的权重迅速枯竭，只能停在陈旧历史均值附近，其追踪均方误差按 $\\frac{1}{3}qt$ 线性发散。",
            onEnter(sim, params) {
              params.delta = 0.18;
              params.alpha = 0.22;
              params.driftType = "rw";
              if (sim) {
                sim.cursor = 30;
                sim.cacheKey = "";
              }
              syncDockSlider(0, 0.18, "0.18");
              syncDockSlider(1, 0.22, "0.22");
              syncDockToggle(0, 0);
            }
          },
          {
            short: "视界反转与稳态最优步长 $\\alpha^\\star$",
            focus: "ucurve",
            duration: 7.2,
            caption: "由命题 15.2，常步长的稳态误差 $P(\\alpha)=\\frac{\\alpha^2 r+q}{\\alpha(2-\\alpha)}$ 呈严格 U 形，在标量卡尔曼增益 $\\alpha^\\star=\\frac{\\sqrt{q^2+4qr}-q}{2r}$ 处取最小；累计误差曲线在临界视界 $T_{\\mathrm{flip}}$ 处发生精确反转。",
            onEnter(sim, params) {
              const d = 0.26;
              const optA = clampVal(Math.round(b2OptimalAlpha(d) * 50) / 50, 0.04, 0.85);
              params.delta = d;
              params.alpha = optA;
              params.driftType = "rw";
              if (sim) {
                sim.cursor = B2_MAX_T;
                sim.cacheKey = "";
              }
              syncDockSlider(0, d, d.toFixed(2));
              syncDockSlider(1, optA, optA.toFixed(2));
              syncDockToggle(0, 0);
            }
          },
          {
            short: "突变切换与自由拖拽实验",
            focus: "jump",
            duration: 7.4,
            caption: "切换至「突变切换」模式，观察环境在 $t=65$ 与 $t=135$ 两次跃变时，常步长 $\\alpha$ 如何迅速完成跟踪而 $1/t$ 长期被旧记忆拖累；拖动右侧 $\\alpha$ 与 $\\delta$ 手柄或重抽随机轨道继续验证。",
            onEnter(sim, params) {
              params.delta = 0.28;
              params.alpha = 0.30;
              params.driftType = "jump";
              if (sim) {
                sim.cursor = 40;
                sim.cacheKey = "";
              }
              syncDockSlider(0, 0.28, "0.28");
              syncDockSlider(1, 0.30, "0.30");
              syncDockToggle(0, 1);
            }
          }
        ],
        controls: [
          { id: "delta", type: "slider", label: "漂移强度 $\\delta$", min: 0.00, max: 0.45, step: 0.01, default: 0.18, format: v => Number(v).toFixed(2) },
          { id: "alpha", type: "slider", label: "常步长 $\\alpha$", min: 0.04, max: 0.84, step: 0.02, default: 0.22, format: v => Number(v).toFixed(2) },
          {
            id: "driftType", type: "toggle", label: "非平稳形态", default: "rw",
            options: [
              { value: "rw", label: "随机游走" },
              { value: "jump", label: "突变切换" }
            ]
          },
          {
            id: "snapOptAlpha", type: "button", label: "最优 $\\alpha^\\star$", variant: "teal",
            onClick(params, sim, ctx) {
              const optA = clampVal(Math.round(b2OptimalAlpha(params.delta) * 50) / 50, 0.04, 0.84);
              params.alpha = optA;
              if (sim) sim.cacheKey = "";
              syncDockSlider(1, optA, optA.toFixed(2));
              ctx.rerender();
            }
          },
          {
            id: "reseedSim", type: "button", label: "重抽轨道", variant: "gold",
            onClick(params, sim, ctx) {
              if (sim) {
                sim.seed = (sim.seed % 997) + 1;
                sim.cursor = 18;
                sim.cacheKey = "";
              }
              ctx.rerender();
            }
          }
        ],
        sim: {
          init(params) {
            const s = { seed: 7, cursor: 60, cacheKey: "", track: null };
            ensureBeat2Sim(s, params);
            return s;
          },
          step(sim, dt, params) {
            ensureBeat2Sim(sim, params);
            const speed = 34; // 约 5.5 秒走完 200 步
            sim.cursor = clampVal(sim.cursor + dt * speed, 2, B2_MAX_T);
          }
        },
        render(g, progress, params, S, ctx) {
          const P = S.P;
          const sim = ctx.sim || { seed: 7, cursor: B2_MAX_T, cacheKey: "", track: null };
          const track = ensureBeat2Sim(sim, params);
          const curT = ctx.isThumbnail ? B2_MAX_T : clampVal(Math.round(sim.cursor), 2, B2_MAX_T);
          const delta = clampVal(params.delta, 0, 0.45);
          const alpha = clampVal(params.alpha, 0.04, 0.84);
          const isRW = params.driftType === "rw";
          const focus = ctx.stepFocus || "drift";

          const optAlpha = b2OptimalAlpha(delta);
          const curSteady = b2SteadyMSE(alpha, delta);
          const optSteady = delta > 1e-6 ? b2SteadyMSE(optAlpha, delta) : 0;

          /* ---------- 左侧：实时追踪轨迹 + 累计 MSE 反转 ---------- */
          const lx = 42, ly = 154, lw = 824, lh = 600;
          S.card(g, {
            x: lx, y: ly, w: lw, h: lh,
            badge: "仿真", title: isRW ? "实时随机游走追踪与累计均方误差" : "突变切换环境追踪与累计均方误差",
            accent: P.teal, headerFill: "#F8FAFC"
          });

          const px = lx + 62, p1y = ly + 68, pw = lw - 88, p1h = 248;
          const sx = t => px + ((t - 1) / (B2_MAX_T - 1)) * pw;

          // 动态 y 范围保证清晰且稳定
          let yLo = -2.2, yHi = 2.2;
          for (let i = 0; i < B2_MAX_T; i++) {
            if (track.theta[i] < yLo + 0.6) yLo = track.theta[i] - 0.9;
            if (track.theta[i] > yHi - 0.6) yHi = track.theta[i] + 0.9;
            if (track.estConst[i] < yLo + 0.3) yLo = track.estConst[i] - 0.6;
            if (track.estConst[i] > yHi - 0.3) yHi = track.estConst[i] + 0.6;
          }
          const ySpan = Math.max(2.4, yHi - yLo);
          const sy1 = v => p1y + p1h - ((clampVal(v, yLo, yHi) - yLo) / ySpan) * p1h;

          g.appendChild(S.el("rect", { x: px, y: p1y, width: pw, height: p1h, fill: "#FAFCFF", stroke: "#CBD5E1", "stroke-width": 1.1 }));

          for (let i = 0; i <= 4; i++) {
            const yv = lerpVal(yLo, yHi, i / 4);
            const yy = sy1(yv);
            g.appendChild(S.el("line", { x1: px, y1: yy, x2: px + pw, y2: yy, stroke: "#E2E8F0", "stroke-width": 1 }));
            g.appendChild(S.el("text", { x: px - 8, y: yy + 4, fill: P.subtle, "font-size": 12, "text-anchor": "end" }, yv.toFixed(1)));
          }

          if (!isRW) {
            [65, 135].forEach(ts => {
              g.appendChild(S.el("line", { x1: sx(ts), y1: p1y, x2: sx(ts), y2: p1y + p1h, stroke: P.gold, "stroke-width": 1.4, "stroke-dasharray": "5 3" }));
            });
          }

          // 带噪观测散点（步长 2 抽稀保持清晰）
          for (let i = 0; i < curT; i += 2) {
            g.appendChild(S.el("circle", {
              cx: sx(i + 1), cy: sy1(track.obs[i]), r: 2.3,
              fill: "#94A3B8", "fill-opacity": 0.48
            }));
          }

          const buildPts = (arr, n, syFn) => {
            const out = [];
            for (let i = 0; i < n; i++) out.push([sx(i + 1), syFn(arr[i])]);
            return out;
          };

          g.appendChild(S.el("path", { d: polylinePath(buildPts(track.theta, curT, sy1)), fill: "none", stroke: P.navy, "stroke-width": 2.4, "stroke-dasharray": "6 3" }));
          g.appendChild(S.el("path", { d: polylinePath(buildPts(track.estDec, curT, sy1)), fill: "none", stroke: P.red, "stroke-width": 2.8 }));
          g.appendChild(S.el("path", { d: polylinePath(buildPts(track.estConst, curT, sy1)), fill: "none", stroke: P.teal, "stroke-width": 3.0 }));

          // 末端指示点
          g.appendChild(S.el("circle", { cx: sx(curT), cy: sy1(track.theta[curT - 1]), r: 4.5, fill: P.navy }));
          g.appendChild(S.el("circle", { cx: sx(curT), cy: sy1(track.estDec[curT - 1]), r: 4.5, fill: P.red }));
          g.appendChild(S.el("circle", { cx: sx(curT), cy: sy1(track.estConst[curT - 1]), r: 5, fill: P.teal, stroke: "#fff", "stroke-width": 1.6 }));

          // 播放头指示
          g.appendChild(S.el("line", { x1: sx(curT), y1: p1y, x2: sx(curT), y2: p1y + p1h, stroke: P.brand, "stroke-width": 1.2, opacity: 0.45 }));

          // 图例
          const lgs = [
            { col: P.navy, dash: "5 2", txt: "真实目标" },
            { col: P.red, dash: null, txt: "衰减步长 1/t" },
            { col: P.teal, dash: null, txt: `常步长 ${alpha.toFixed(2)}` }
          ];
          lgs.forEach((it, i) => {
            const bx = px + 14 + i * 136;
            const by = p1y + 18;
            g.appendChild(S.el("line", { x1: bx, y1: by - 4, x2: bx + 22, y2: by - 4, stroke: it.col, "stroke-width": 2.6, "stroke-dasharray": it.dash || undefined }));
            g.appendChild(S.el("text", { x: bx + 28, y: by, fill: P.ink, "font-size": 12.2, "font-weight": 700 }, it.txt));
          });
          S.mathLabel(g, { x: px - 36, y: p1y + p1h / 2, tex: "\\theta_t", size: 15, color: P.navy, w: 48, h: 28 });

          // 下子图：累计平均均方误差（理论期望 vs 经验）
          const p2y = p1y + p1h + 44, p2h = 204;
          const arrDec = isRW ? track.theoDec : track.cumMseDec;
          const arrConst = isRW ? track.theoConst : track.cumMseConst;
          let mMax = 0.85;
          for (let i = 0; i < B2_MAX_T; i++) {
            mMax = Math.max(mMax, arrDec[i], arrConst[i]);
          }
          mMax = Math.min(mMax * 1.12, Math.max(1.2, mMax * 1.1));
          const sy2 = v => p2y + p2h - (clampVal(v, 0, mMax) / mMax) * p2h;

          g.appendChild(S.el("rect", { x: px, y: p2y, width: pw, height: p2h, fill: "#FFFFFF", stroke: "#CBD5E1", "stroke-width": 1.1 }));
          for (let i = 0; i <= 3; i++) {
            const yv = (mMax * i) / 3;
            const yy = sy2(yv);
            g.appendChild(S.el("line", { x1: px, y1: yy, x2: px + pw, y2: yy, stroke: "#E2E8F0", "stroke-width": 1 }));
            g.appendChild(S.el("text", { x: px - 8, y: yy + 4, fill: P.subtle, "font-size": 12, "text-anchor": "end" }, yv.toFixed(2)));
          }
          [1, 50, 100, 150, 200].forEach(tv => {
            g.appendChild(S.el("text", { x: sx(tv), y: p2y + p2h + 18, fill: P.subtle, "font-size": 12, "text-anchor": "middle" }, String(tv)));
          });

          // 完整淡色参考轨（虚线）+ 当前已演进实线
          g.appendChild(S.el("path", { d: polylinePath(buildPts(arrDec, B2_MAX_T, sy2)), fill: "none", stroke: P.redLight, "stroke-width": 1.3, "stroke-dasharray": "3 3", opacity: 0.45 }));
          g.appendChild(S.el("path", { d: polylinePath(buildPts(arrConst, B2_MAX_T, sy2)), fill: "none", stroke: P.tealLight, "stroke-width": 1.3, "stroke-dasharray": "3 3", opacity: 0.45 }));
          g.appendChild(S.el("path", { d: polylinePath(buildPts(arrDec, curT, sy2)), fill: "none", stroke: P.red, "stroke-width": 2.9 }));
          g.appendChild(S.el("path", { d: polylinePath(buildPts(arrConst, curT, sy2)), fill: "none", stroke: P.teal, "stroke-width": 3.0 }));

          if (track.flipT !== null && track.flipT <= B2_MAX_T) {
            const fx0 = sx(track.flipT);
            const fy0 = sy2(arrConst[track.flipT - 1]);
            g.appendChild(S.el("line", { x1: fx0, y1: p2y, x2: fx0, y2: p2y + p2h, stroke: P.purple, "stroke-width": 1.6, "stroke-dasharray": "5 3" }));
            g.appendChild(S.el("circle", { cx: fx0, cy: fy0, r: 5.5, fill: P.purple, stroke: "#fff", "stroke-width": 1.8 }));
            mathPill(g, S, {
              x: clampVal(fx0 + 10, px + 8, px + pw - 165),
              y: p2y + 22,
              text: `视界反转 $T=${track.flipT}$`,
              color: P.purple, bg: P.purplePale, fontSize: 12, h: 24, w: 146
            });
          } else {
            mathPill(g, S, {
              x: px + pw - 170, y: p2y + 22,
              text: "平稳域：永不反转",
              color: P.brand, bg: P.pale, fontSize: 12, h: 24, w: 154
            });
          }

          S.richText(g, {
            x: px + 4, y: p1y + p1h + 15, w: 500, h: 24,
            text: isRW
              ? "累计平均均方误差 $\\frac{1}{T}\\sum_{t=1}^T P_t$（命题 15.2 精确解析递推）"
              : "累计经验均方误差 $\\frac{1}{T}\\sum_{t=1}^T (\\hat{\\theta}_t - \\theta_t)^2$",
            fontSize: 13.5, weight: 700, color: P.navy
          });
          S.richText(g, {
            x: px + pw - 110, y: p1y + p1h + 15, w: 110, h: 22,
            text: `步数 $t=${curT}$`, fontSize: 13, weight: 700, color: P.brand, align: "right"
          });
          S.mathLabel(g, { x: px - 36, y: p2y + p2h / 2, tex: "\\overline{\\mathrm{MSE}}", size: 12.5, color: P.slate, w: 62, h: 26 });

          /* ---------- 右侧：U 形稳态误差曲线 + 漂移滑槽 + KPI ---------- */
          const rx = 886, ry = 154, rw = 672, rh = 600;
          S.card(g, {
            x: rx, y: ry, w: rw, h: rh,
            badge: "解析", title: "稳态均方误差 U 形曲线与最优常步长",
            accent: P.brand, headerFill: "#F8FAFC"
          });

          const ux = rx + 62, uy = ry + 68, uw = rw - 90, uh = 236;
          const sa = a => ux + ((a - 0.04) / 0.80) * uw;
          let uMax = Math.max(0.75, b2SteadyMSE(0.84, delta) * 1.18, b2SteadyMSE(0.08, delta) * 1.05);
          uMax = Math.min(2.6, uMax);
          const syu = v => uy + uh - (clampVal(v, 0, uMax) / uMax) * uh;

          g.appendChild(S.el("rect", { x: ux, y: uy, width: uw, height: uh, fill: "#FFFFFF", stroke: "#CBD5E1", "stroke-width": 1.1 }));
          for (let i = 0; i <= 3; i++) {
            const yv = (uMax * i) / 3;
            const yy = syu(yv);
            g.appendChild(S.el("line", { x1: ux, y1: yy, x2: ux + uw, y2: yy, stroke: "#E2E8F0", "stroke-width": 1 }));
            g.appendChild(S.el("text", { x: ux - 8, y: yy + 4, fill: P.subtle, "font-size": 12, "text-anchor": "end" }, yv.toFixed(2)));
          }
          [0.1, 0.3, 0.5, 0.7].forEach(av => {
            g.appendChild(S.el("text", { x: sa(av), y: uy + uh + 17, fill: P.subtle, "font-size": 12, "text-anchor": "middle" }, av.toFixed(1)));
          });

          const uPts = [];
          for (let i = 0; i <= 100; i++) {
            const av = 0.04 + (0.80 * i) / 100;
            uPts.push([sa(av), syu(b2SteadyMSE(av, delta))]);
          }
          g.appendChild(S.el("path", { d: polylinePath(uPts), fill: "none", stroke: P.brand, "stroke-width": 3.0 }));

          if (optAlpha >= 0.04 && optAlpha <= 0.84) {
            const ox = sa(optAlpha);
            const oy = syu(optSteady);
            g.appendChild(S.el("line", { x1: ox, y1: uy, x2: ox, y2: uy + uh, stroke: P.gold, "stroke-width": 1.8, "stroke-dasharray": "5 3" }));
            g.appendChild(S.el("circle", { cx: ox, cy: oy, r: 5.5, fill: P.gold, stroke: "#fff", "stroke-width": 1.8 }));
            mathPill(g, S, {
              x: clampVal(ox, ux + 74, ux + uw - 74),
              y: uy + 18,
              text: `$\\alpha^\\star=${optAlpha.toFixed(3)}$`,
              color: P.gold, bg: P.goldPale, fontSize: 12, h: 24, w: 122, anchor: "middle"
            });
          } else {
            mathPill(g, S, {
              x: ux + 86, y: uy + 18,
              text: "$\\alpha^\\star \\to 0$（平稳）",
              color: P.gold, bg: P.goldPale, fontSize: 12, h: 24, w: 140, anchor: "middle"
            });
          }

          S.mathLabel(g, { x: ux - 36, y: uy + uh / 2, tex: "P(\\alpha)", size: 14, color: P.brand, w: 56, h: 26 });
          S.mathLabel(g, { x: ux + uw / 2, y: uy + uh + 32, tex: "\\alpha", size: 15, color: P.slate, w: 40, h: 22 });

          // 可拖动手柄 1：常步长 α
          S.draggable(g, {
            id: "ch15-b2-alpha",
            x: sa(alpha),
            y: syu(curSteady),
            r: 12,
            color: P.teal,
            label: `α=${alpha.toFixed(2)}`,
            sub: curSteady.toFixed(2),
            pulse: focus === "ucurve",
            ctx,
            onDrag(mx) {
              const rawA = 0.04 + ((mx - ux) / uw) * 0.80;
              const snapped = clampVal(Math.round(rawA * 50) / 50, 0.04, 0.84);
              if (Math.abs(snapped - params.alpha) > 1e-4) {
                params.alpha = snapped;
                sim.cacheKey = "";
                syncDockSlider(1, snapped, snapped.toFixed(2));
                ctx.rerender();
              }
            }
          });

          // 中间交互式漂移强度滑轨（可拖动手柄 2：δ）
          const dx0 = rx + 28, dy0 = ry + 356, dw0 = rw - 56, dh0 = 86;
          g.appendChild(S.el("rect", { x: dx0, y: dy0, width: dw0, height: dh0, rx: 10, fill: "#F8FAFC", stroke: "#CBD5E1", "stroke-width": 1.1 }));
          S.richText(g, {
            x: dx0 + 14, y: dy0 + 10, w: dw0 - 28, h: 22,
            text: `拖动调节漂移强度 $\\delta = \\sqrt{q}$：当前 $\\delta=${delta.toFixed(2)}$（观测噪声 $\\sigma_r=${B2_OBS_SIGMA.toFixed(2)}$）`,
            fontSize: 13.2, weight: 700, color: P.navy
          });
          const tx1 = dx0 + 52, tx2 = dx0 + dw0 - 52, ty1 = dy0 + 56;
          const sd = d => tx1 + (d / 0.45) * (tx2 - tx1);
          g.appendChild(S.el("rect", { x: tx1, y: ty1 - 5, width: tx2 - tx1, height: 10, rx: 5, fill: "#E2E8F0" }));
          g.appendChild(S.el("rect", { x: tx1, y: ty1 - 5, width: Math.max(0, sd(delta) - tx1), height: 10, rx: 5, fill: delta < 0.02 ? P.brand : P.redLight }));
          g.appendChild(S.el("text", { x: tx1, y: ty1 + 22, fill: P.subtle, "font-size": 11.5, "text-anchor": "middle" }, "0.00 平稳"));
          g.appendChild(S.el("text", { x: sd(0.22), y: ty1 + 22, fill: P.subtle, "font-size": 11.5, "text-anchor": "middle" }, "0.22 中漂移"));
          g.appendChild(S.el("text", { x: tx2, y: ty1 + 22, fill: P.subtle, "font-size": 11.5, "text-anchor": "middle" }, "0.45 剧烈漂移"));

          S.draggable(g, {
            id: "ch15-b2-delta",
            x: sd(delta),
            y: ty1,
            r: 11,
            color: delta < 0.02 ? P.brand : P.red,
            label: `δ=${delta.toFixed(2)}`,
            pulse: focus === "stat" || focus === "drift",
            ctx,
            onDrag(mx) {
              const rawD = ((mx - tx1) / (tx2 - tx1)) * 0.45;
              const snapped = clampVal(Math.round(rawD * 100) / 100, 0, 0.45);
              if (Math.abs(snapped - params.delta) > 1e-4) {
                params.delta = snapped;
                sim.cacheKey = "";
                syncDockSlider(0, snapped, snapped.toFixed(2));
                ctx.rerender();
              }
            }
          });

          // 底部 2x2 指标卡
          const curDecMse = arrDec[curT - 1];
          const curConMse = arrConst[curT - 1];
          const constWins = curConMse < curDecMse;
          const cards = [
            { title: "衰减步长 1/t 累计误差", val: curDecMse.toFixed(3), col: P.red, bg: P.redPale },
            { title: "常步长累计误差", val: curConMse.toFixed(3), col: P.teal, bg: P.tealPale },
            { title: "卡尔曼最优步长", val: delta > 1e-6 ? optAlpha.toFixed(3) : "0.000", col: P.gold, bg: P.goldPale },
            { title: "当前视界胜出者", val: constWins ? "常步长胜出" : "衰减步长胜出", col: constWins ? P.green : P.brand, bg: constWins ? P.greenPale : P.pale }
          ];
          cards.forEach((c, i) => {
            const ci = i % 2;
            const ri = Math.floor(i / 2);
            const cw = 304, ch = 58;
            const cx = rx + 24 + ci * (cw + 16);
            const cy = ry + 458 + ri * (ch + 12);
            g.appendChild(S.el("rect", { x: cx, y: cy, width: cw, height: ch, rx: 9, fill: c.bg, stroke: c.col, "stroke-opacity": 0.35, "stroke-width": 1.2 }));
            g.appendChild(S.el("text", { x: cx + 14, y: cy + 34, fill: P.slate, "font-size": 13.5, "font-weight": 700 }, c.title));
            g.appendChild(S.el("text", { x: cx + cw - 14, y: cy + 36, fill: c.col, "font-size": 19, "font-weight": 800, "text-anchor": "end" }, c.val));
          });

          /* ---------- 底部联动公式带 ---------- */
          S.linkedEq(g, {
            x: 42, y: 770, w: 1516, h: 64, ctx, fontSize: 17.5, accent: P.teal,
            tokens: [
              { tex: "P(\\alpha) = \\frac{\\alpha^2 r + q}{\\alpha(2-\\alpha)}", key: "palpha", color: P.brand, bg: P.pale, w: 230 },
              { text: "·", w: 24, color: P.muted },
              { tex: "\\alpha^\\star = \\frac{\\sqrt{q^2+4qr}-q}{2r}", key: "astar", color: P.gold, bg: P.goldPale, w: 256 },
              { text: "·", w: 24, color: P.muted },
              { tex: "P_t^{\\mathrm{dec}} = \\frac{r}{t} + \\frac{q(t+1)(2t+1)}{6t}", key: "pdec", color: P.red, bg: P.redPale, w: 300 },
              { text: "·", w: 24, color: P.muted },
              { tex: track.flipT ? `T_{\\mathrm{flip}} = ${track.flipT}` : "T_{\\mathrm{flip}} = \\infty", key: "flip", color: P.purple, bg: P.purplePale, w: 158 }
            ]
          });
        }
      },

      /* ====================================================================
         节拍 3（证明）：在线算力分配（VOC）：思考时钟与行动时钟的权衡
         ==================================================================== */
      {
        tag: "证明",
        shortTitle: "在线算力分配（VOC）",
        title: "在线算力分配（$\\mathrm{VOC}$）：思考时钟与行动时钟的权衡",
        core: "规划提质 $\\Delta V_{\\mathrm{plan}}(k)$ 边际递减，而延迟成本 $r_{\\mathrm{env}} k \\tau_{\\mathrm{think}}$ 持续攀升，在 $k^\\star$ 处取最优",
        caption: "左侧直接拖动思考步数手柄 $k$ 沿倒 U 形 $\\mathrm{VOC}(k)$ 曲线滑动，核验边际收益等于边际延迟代价的一阶停时条件；右侧观察思考时钟与行动时钟的双钟切分及例 15.11 手算。",
        steps: [
          {
            short: "收益递减与机会成本的倒 U 形",
            focus: "shape",
            duration: 6.8,
            caption: "多思考 $k$ 步带来凹增的决策质量收益 $\\Delta V_{\\mathrm{plan}}(k)$（同时随世界漂移率 $\\lambda_{\\mathrm{drift}}$ 略微陈旧），但每一步都在消耗真实墙钟机会成本 $r_{\\mathrm{env}} k \\tau_{\\mathrm{think}}$，两者之差 $\\mathrm{VOC}(k)$ 呈典型倒 U 形。",
            onEnter(sim, params) {
              params.rEnv = 0.80;
              params.tauThink = 0.35;
              params.driftLam = 0.04;
              params.kThink = 3.0;
              syncDockSlider(0, 3.0, "3.0");
              syncDockSlider(1, 0.80, "0.80");
              syncDockSlider(2, 0.35, "0.35");
              syncDockSlider(3, 0.04, "0.04");
            }
          },
          {
            short: "一阶最优停时条件 $k^\\star$",
            focus: "opt",
            duration: 7.2,
            caption: "观察下方边际导数子图：当 $\\mathrm{VOC}'(k) > 0$ 时继续思考净增回报；当边际规划提质 $\\Delta V_{\\mathrm{plan}}'(k)$ 恰好跌破边际时间成本 $r_{\\mathrm{env}}\\tau_{\\mathrm{think}}$ 时，即抵达唯一最优停时 $k^\\star$，此时应立即停止思考并执行动作。",
            onEnter(sim, params) {
              params.rEnv = 0.80;
              params.tauThink = 0.35;
              params.driftLam = 0.04;
              const sol = solveBeat3VOC(0.80, 0.35, 0.04);
              const ks = clampVal(Math.round(sol.bestK * 5) / 5, 0, B3_KMAX);
              params.kThink = ks;
              syncDockSlider(0, ks, ks.toFixed(1));
              syncDockSlider(1, 0.80, "0.80");
              syncDockSlider(2, 0.35, "0.35");
              syncDockSlider(3, 0.04, "0.04");
            }
          },
          {
            short: "快节奏与漂移环境压缩 $k^\\star$",
            focus: "fast",
            duration: 7.2,
            caption: "当环境机会率 $r_{\\mathrm{env}}$ 升高、单步耗时 $\\tau_{\\mathrm{think}}$ 变慢或世界漂移率 $\\lambda_{\\mathrm{drift}}$ 加剧时，最优停时 $k^\\star$ 急剧左移；若继续沿用 $k=12$ 步慢思考，净计算价值将跌入红色负区，反而不如凭习惯立即行动。",
            onEnter(sim, params) {
              params.rEnv = 1.35;
              params.tauThink = 0.55;
              params.driftLam = 0.10;
              params.kThink = 11.0;
              syncDockSlider(0, 11.0, "11.0");
              syncDockSlider(1, 1.35, "1.35");
              syncDockSlider(2, 0.55, "0.55");
              syncDockSlider(3, 0.10, "0.10");
            }
          },
          {
            short: "拖动思考步数 $k$ 自由实验",
            focus: "free",
            duration: 7.4,
            caption: "拖动手柄 $k$ 跨越 $k^\\star$ 与盈亏平衡点，同时对比右侧教材例 15.11 的离散 $10$ 步仓库转角手算：$k=1$ 时总回报从 $10.00$ 升至 $11.70$（$\\mathrm{VOC}=+1.70$），$k=3$ 时反跌至 $9.80$。",
            onEnter(sim, params) {
              params.rEnv = 0.70;
              params.tauThink = 0.30;
              params.driftLam = 0.03;
              params.kThink = 8.0;
              syncDockSlider(0, 8.0, "8.0");
              syncDockSlider(1, 0.70, "0.70");
              syncDockSlider(2, 0.30, "0.30");
              syncDockSlider(3, 0.03, "0.03");
            }
          }
        ],
        controls: [
          { id: "kThink", type: "slider", label: "思考步数 $k$", min: 0.0, max: 20.0, step: 0.2, default: 6.0, format: v => Number(v).toFixed(1) },
          { id: "rEnv", type: "slider", label: "机会率 $r_{\\mathrm{env}}$", min: 0.20, max: 1.80, step: 0.05, default: 0.80, format: v => Number(v).toFixed(2) },
          { id: "tauThink", type: "slider", label: "单步耗时 $\\tau_{\\mathrm{think}}$", min: 0.15, max: 0.85, step: 0.05, default: 0.35, format: v => Number(v).toFixed(2) },
          { id: "driftLam", type: "slider", label: "漂移率 $\\lambda_{\\mathrm{drift}}$", min: 0.00, max: 0.16, step: 0.01, default: 0.04, format: v => Number(v).toFixed(2) },
          {
            id: "snapOptK", type: "button", label: "跳转最优 $k^\\star$", variant: "teal",
            onClick(params, sim, ctx) {
              const sol = solveBeat3VOC(params.rEnv, params.tauThink, params.driftLam);
              const ks = clampVal(Math.round(sol.bestK * 5) / 5, 0, B3_KMAX);
              params.kThink = ks;
              syncDockSlider(0, ks, ks.toFixed(1));
              ctx.rerender();
            }
          }
        ],
        sim: {
          init() { return { selectedEx: 1 }; }
        },
        render(g, progress, params, S, ctx) {
          const P = S.P;
          const sim = ctx.sim || { selectedEx: 1 };
          const kThink = clampVal(params.kThink, 0, B3_KMAX);
          const rEnv = clampVal(params.rEnv, 0.2, 1.8);
          const tauThink = clampVal(params.tauThink, 0.15, 0.85);
          const driftLam = clampVal(params.driftLam, 0, 0.16);

          const sol = solveBeat3VOC(rEnv, tauThink, driftLam);
          const cur = evalVOC(kThink, rEnv, tauThink, driftLam);
          const focus = ctx.stepFocus || "free";

          /* ---------- 左侧：VOC(k) 主图 + 边际导数子图 ---------- */
          const lx = 42, ly = 154, lw = 824, lh = 600;
          S.card(g, {
            x: lx, y: ly, w: lw, h: lh,
            badge: "权衡", title: "在线计算价值倒 U 形曲线与一阶最优停时",
            accent: P.gold, headerFill: "#F8FAFC"
          });

          const px = lx + 64, p1y = ly + 68, pw = lw - 92, p1h = 286;
          const sk = k => px + (k / B3_KMAX) * pw;
          const yLo = -4.0, yHi = 7.2;
          const sy1 = v => p1y + p1h - ((clampVal(v, yLo, yHi) - yLo) / (yHi - yLo)) * p1h;

          g.appendChild(S.el("rect", { x: px, y: p1y, width: pw, height: p1h, fill: "#FAFCFF", stroke: "#CBD5E1", "stroke-width": 1.1 }));

          // 零线与正负区域轻着色
          const yZero = sy1(0);
          const posPts = [];
          const negPts = [];
          sol.curve.forEach(ev => {
            if (ev.voc >= 0) posPts.push([sk(ev.k), sy1(ev.voc)]);
            else negPts.push([sk(ev.k), sy1(ev.voc)]);
          });
          if (posPts.length >= 2) {
            const poly = [[posPts[0][0], yZero]].concat(posPts, [[posPts[posPts.length - 1][0], yZero]]);
            g.appendChild(S.el("path", { d: polylinePath(poly) + " Z", fill: P.greenLight, "fill-opacity": 0.13 }));
          }
          if (negPts.length >= 2) {
            const poly = [[negPts[0][0], yZero]].concat(negPts, [[negPts[negPts.length - 1][0], yZero]]);
            g.appendChild(S.el("path", { d: polylinePath(poly) + " Z", fill: P.redLight, "fill-opacity": 0.14 }));
          }

          [-4, -2, 0, 2, 4, 6].forEach(yv => {
            const yy = sy1(yv);
            g.appendChild(S.el("line", { x1: px, y1: yy, x2: px + pw, y2: yy, stroke: yv === 0 ? "#64748B" : "#E2E8F0", "stroke-width": yv === 0 ? 1.4 : 1 }));
            g.appendChild(S.el("text", { x: px - 8, y: yy + 4, fill: P.subtle, "font-size": 12, "text-anchor": "end" }, yv.toFixed(0)));
          });

          const dvPts = sol.curve.map(ev => [sk(ev.k), sy1(ev.dV)]);
          const costPts = sol.curve.map(ev => [sk(ev.k), sy1(ev.cost)]);
          const vocPts = sol.curve.map(ev => [sk(ev.k), sy1(ev.voc)]);

          g.appendChild(S.el("path", { d: polylinePath(dvPts), fill: "none", stroke: P.teal, "stroke-width": 2.4, "stroke-dasharray": "6 3" }));
          g.appendChild(S.el("path", { d: polylinePath(costPts), fill: "none", stroke: P.red, "stroke-width": 2.2, "stroke-dasharray": "4 4" }));
          g.appendChild(S.el("path", { d: polylinePath(vocPts), fill: "none", stroke: P.brand, "stroke-width": 3.4 }));

          // 最优停时 k* 竖线
          const kxStar = sk(sol.bestK);
          g.appendChild(S.el("line", { x1: kxStar, y1: p1y, x2: kxStar, y2: p1y + p1h, stroke: P.gold, "stroke-width": 1.9, "stroke-dasharray": "6 3" }));
          g.appendChild(S.el("circle", { cx: kxStar, cy: sy1(sol.optEv.voc), r: 5.5, fill: P.gold, stroke: "#fff", "stroke-width": 1.8 }));
          mathPill(g, S, {
            x: clampVal(kxStar, px + 76, px + pw - 76),
            y: p1y + 18,
            text: `最优 $k^\\star=${sol.bestK.toFixed(1)}$`,
            color: P.gold, bg: P.goldPale, fontSize: 12.2, h: 24, w: 126, anchor: "middle"
          });

          // 盈亏平衡点 k_zero
          if (sol.kZero !== null) {
            const kzx = sk(sol.kZero);
            g.appendChild(S.el("circle", { cx: kzx, cy: yZero, r: 4.5, fill: P.red, stroke: "#fff", "stroke-width": 1.5 }));
            g.appendChild(S.el("text", { x: clampVal(kzx, px + 44, px + pw - 44), y: yZero - 10, fill: P.red, "font-size": 11.8, "font-weight": 700, "text-anchor": "middle" }, `盈亏点 ${sol.kZero.toFixed(1)}`));
          }

          // 当前点切线短段（直观看斜率）
          const dk = 2.0;
          const tK1 = clampVal(kThink - dk, 0, B3_KMAX);
          const tK2 = clampVal(kThink + dk, 0, B3_KMAX);
          g.appendChild(S.el("line", {
            x1: sk(tK1), y1: sy1(cur.voc + cur.vocPrime * (tK1 - kThink)),
            x2: sk(tK2), y2: sy1(cur.voc + cur.vocPrime * (tK2 - kThink)),
            stroke: P.navy, "stroke-width": 2.0, opacity: 0.65
          }));

          // 图例
          const lgs = [
            { col: P.teal, dash: "6 3", txt: "规划提质" },
            { col: P.red, dash: "4 3", txt: "延迟机会成本" },
            { col: P.brand, dash: null, txt: "净计算价值 VOC" }
          ];
          lgs.forEach((it, i) => {
            const bx = px + pw - 344 + i * 114;
            const by = p1y + p1h - 14;
            g.appendChild(S.el("line", { x1: bx, y1: by - 4, x2: bx + 20, y2: by - 4, stroke: it.col, "stroke-width": 2.6, "stroke-dasharray": it.dash || undefined }));
            g.appendChild(S.el("text", { x: bx + 25, y: by, fill: P.ink, "font-size": 12, "font-weight": 700 }, it.txt));
          });

          // 可拖动手柄：思考步数 k
          const curKx = sk(kThink);
          const curKy = sy1(cur.voc);
          g.appendChild(S.el("line", { x1: curKx, y1: p1y, x2: curKx, y2: p1y + p1h, stroke: P.brand, "stroke-width": 1.3, "stroke-dasharray": "3 3", opacity: 0.6 }));
          S.draggable(g, {
            id: "ch15-b3-k",
            x: curKx,
            y: curKy,
            r: 12.5,
            color: cur.voc >= 0 ? P.brand : P.red,
            label: `k=${kThink.toFixed(1)}`,
            sub: fmtSigned(cur.voc, 2),
            pulse: focus === "opt" || focus === "free",
            ctx,
            onDrag(mx) {
              const rawK = ((mx - px) / pw) * B3_KMAX;
              const snapped = clampVal(Math.round(rawK * 5) / 5, 0, B3_KMAX);
              if (Math.abs(snapped - params.kThink) > 1e-4) {
                params.kThink = snapped;
                syncDockSlider(0, snapped, snapped.toFixed(1));
                ctx.rerender();
              }
            }
          });

          // 下子图：边际收益 vs 边际延迟成本
          const p2y = p1y + p1h + 44, p2h = 166;
          const mLo = -0.5, mHi = 1.75;
          const sy2 = v => p2y + p2h - ((clampVal(v, mLo, mHi) - mLo) / (mHi - mLo)) * p2h;
          g.appendChild(S.el("rect", { x: px, y: p2y, width: pw, height: p2h, fill: "#FFFFFF", stroke: "#CBD5E1", "stroke-width": 1.1 }));
          [0, 0.5, 1.0, 1.5].forEach(yv => {
            const yy = sy2(yv);
            g.appendChild(S.el("line", { x1: px, y1: yy, x2: px + pw, y2: yy, stroke: yv === 0 ? "#94A3B8" : "#E2E8F0", "stroke-width": 1 }));
            g.appendChild(S.el("text", { x: px - 8, y: yy + 4, fill: P.subtle, "font-size": 12, "text-anchor": "end" }, yv.toFixed(1)));
          });
          [0, 5, 10, 15, 20].forEach(kv => {
            g.appendChild(S.el("text", { x: sk(kv), y: p2y + p2h + 17, fill: P.subtle, "font-size": 12, "text-anchor": "middle" }, String(kv)));
          });

          const mgPts = sol.curve.map(ev => [sk(ev.k), sy2(ev.dVPrime)]);
          const mcY = sy2(rEnv * tauThink);
          g.appendChild(S.el("path", { d: polylinePath(mgPts), fill: "none", stroke: P.teal, "stroke-width": 2.6 }));
          g.appendChild(S.el("line", { x1: px, y1: mcY, x2: px + pw, y2: mcY, stroke: P.red, "stroke-width": 2.2, "stroke-dasharray": "5 3" }));
          g.appendChild(S.el("line", { x1: kxStar, y1: p2y, x2: kxStar, y2: p2y + p2h, stroke: P.gold, "stroke-width": 1.6, "stroke-dasharray": "5 3" }));
          g.appendChild(S.el("line", { x1: curKx, y1: p2y, x2: curKx, y2: p2y + p2h, stroke: P.brand, "stroke-width": 1.2, opacity: 0.5 }));

          S.richText(g, {
            x: px + 4, y: p1y + p1h + 15, w: 620, h: 24,
            text: "一阶边际对照：边际收益 $\\Delta V_{\\mathrm{plan}}'(k)$（青）vs 边际成本 $r_{\\mathrm{env}}\\tau_{\\mathrm{think}}$（红）",
            fontSize: 13.4, weight: 700, color: P.navy
          });
          S.richText(g, {
            x: px + pw / 2 - 110, y: p2y + p2h + 19, w: 220, h: 22,
            text: "内部思考步数 $k$", fontSize: 12.8, weight: 600, color: P.muted, align: "center"
          });

          /* ---------- 右侧：双时钟 + 证明判据 + 例 15.11 ---------- */
          const rx = 886, ry = 154, rw = 672, rh = 600;
          S.card(g, {
            x: rx, y: ry, w: rw, h: rh,
            badge: "双钟", title: "思考时钟与行动时钟切分及停时判据",
            accent: P.brand, headerFill: "#F8FAFC"
          });

          // 1. 双时钟共享墙钟窗口 T_win = 12s
          const thinkSec = kThink * tauThink;
          const actSec = Math.max(0, B3_TWIN - thinkSec);
          const overDeadline = thinkSec > B3_TWIN;
          const bx = rx + 24, by = ry + 70, bw = rw - 48, bh = 148;
          g.appendChild(S.el("rect", { x: bx, y: by, width: bw, height: bh, rx: 10, fill: "#F8FAFC", stroke: "#CBD5E1", "stroke-width": 1.1 }));
          S.richText(g, {
            x: bx + 16, y: by + 12, w: bw - 32, h: 24,
            text: `共享物理墙钟窗口 $T_{\\mathrm{win}}=${B3_TWIN.toFixed(0)}\\,\\mathrm{s}$：思考耗时 $${thinkSec.toFixed(2)}\\,\\mathrm{s}$，剩余行动 $${actSec.toFixed(2)}\\,\\mathrm{s}$`,
            fontSize: 13.8, weight: 700, color: P.navy
          });

          const barX = bx + 18, barY = by + 50, barW = bw - 36, barH = 38;
          const thinkFrac = clampVal(thinkSec / B3_TWIN, 0, 1);
          g.appendChild(S.el("rect", { x: barX, y: barY, width: barW, height: barH, rx: 8, fill: P.tealPale, stroke: P.teal, "stroke-width": 1.3 }));
          if (thinkFrac > 0.005) {
            g.appendChild(S.el("rect", {
              x: barX, y: barY, width: barW * thinkFrac, height: barH, rx: 8,
              fill: overDeadline ? P.red : P.goldLight, "fill-opacity": 0.88
            }));
          }
          if (thinkFrac > 0.16) {
            g.appendChild(S.el("text", { x: barX + (barW * thinkFrac) / 2, y: barY + 24, fill: "#fff", "font-size": 13, "font-weight": 800, "text-anchor": "middle" }, "思考时钟"));
          }
          if (1 - thinkFrac > 0.18) {
            g.appendChild(S.el("text", { x: barX + barW * thinkFrac + (barW * (1 - thinkFrac)) / 2, y: barY + 24, fill: P.teal, "font-size": 13, "font-weight": 800, "text-anchor": "middle" }, "行动时钟（执行新策略）"));
          }

          // 思考期间世界漂移衰减提示
          const stalePct = ((1 - cur.stale) * 100).toFixed(1);
          S.richText(g, {
            x: bx + 18, y: by + 102, w: bw - 36, h: 34,
            text: overDeadline
              ? "已超出硬实时窗口 $\\Delta t_{\\max}$：决策尚未产出，行动机会已完全耗尽。"
              : `思考期间世界同步演化，方案因陈旧衰减 $${stalePct}\\%$（保留因子 $e^{-\\lambda k\\tau}=${cur.stale.toFixed(2)}$）。`,
            fontSize: 12.8, weight: 600, color: overDeadline ? P.red : P.slate
          });

          // 2. 当前决策区间与一阶最优证明框
          let verdict, vCol, vBg;
          if (sol.bestK < 0.15) {
            verdict = "习惯即时响应（应取 k = 0）";
            vCol = P.teal; vBg = P.tealPale;
          } else if (cur.voc < 0) {
            verdict = "过度思考失血（VOC < 0，应立即行动）";
            vCol = P.red; vBg = P.redPale;
          } else if (Math.abs(kThink - sol.bestK) <= 0.45) {
            verdict = "恰在最优停时（边际收益平衡）";
            vCol = P.green; vBg = P.greenPale;
          } else if (kThink < sol.bestK) {
            verdict = "规划不足区间（可继续思考）";
            vCol = P.brand; vBg = P.pale;
          } else {
            verdict = "超过最优停时（应提前截断）";
            vCol = P.gold; vBg = P.goldPale;
          }

          const py0 = ry + 236;
          g.appendChild(S.el("rect", { x: bx, y: py0, width: bw, height: 158, rx: 10, fill: vBg, stroke: vCol, "stroke-opacity": 0.42, "stroke-width": 1.3 }));
          g.appendChild(S.el("text", { x: bx + 18, y: py0 + 28, fill: vCol, "font-size": 15.5, "font-weight": 800 }, `当前判定：${verdict}`));
          S.richText(g, {
            x: bx + 18, y: py0 + 44, w: bw - 36, h: 32,
            text: `一阶条件：$\\mathrm{VOC}'(k^\\star) = \\Delta V_{\\mathrm{plan}}'(k^\\star) - r_{\\mathrm{env}}\\tau_{\\mathrm{think}} = 0$`,
            fontSize: 13.8, weight: 600, color: P.navy
          });
          S.richText(g, {
            x: bx + 18, y: py0 + 80, w: bw - 36, h: 32,
            text: `平稳闭式特例（$\\lambda_{\\mathrm{drift}}=0$）：$k^\\star = \\max\\!\\left(0,\\; k_0\\ln\\frac{V_{\\max}}{k_0 r_{\\mathrm{env}}\\tau_{\\mathrm{think}}}\\right)$`,
            fontSize: 13.6, weight: 600, color: P.slate
          });
          S.richText(g, {
            x: bx + 18, y: py0 + 116, w: bw - 36, h: 30,
            text: `当前斜率 $\\mathrm{VOC}'(${kThink.toFixed(1)}) = ${fmtSigned(cur.vocPrime, 3)}$，规划提质 $${cur.dV.toFixed(2)}$，延迟成本 $${cur.cost.toFixed(2)}$`,
            fontSize: 13.2, weight: 700, color: P.ink
          });

          // 3. 教材例 15.11 离散 10 步手算对照表（可点击高亮）
          const ey0 = ry + 412;
          g.appendChild(S.el("rect", { x: bx, y: ey0, width: bw, height: 168, rx: 10, fill: "#FFFFFF", stroke: "#CBD5E1", "stroke-width": 1.2 }));
          S.richText(g, {
            x: bx + 16, y: ey0 + 10, w: bw - 32, h: 24,
            text: "教材例 15.11：剩余 $10$ 步仓库转角手算（每规划 $1$ 步消耗 $1$ 个真实步，点击切换）",
            fontSize: 13, weight: 700, color: P.navy
          });

          const colW = (bw - 44) / 4;
          B3_EX15_11.forEach((row, idx) => {
            const cx = bx + 14 + idx * (colW + 5.3);
            const cy = ey0 + 44;
            const isSel = sim.selectedEx === idx;
            const isBest = row.k === 1;
            const cardG = S.el("g");
            cardG.appendChild(S.el("rect", {
              x: cx, y: cy, width: colW, height: 108, rx: 8,
              fill: isSel ? (isBest ? P.greenPale : row.voc < 0 ? P.redPale : P.pale) : "#F8FAFC",
              stroke: isSel ? (isBest ? P.green : row.voc < 0 ? P.red : P.brand) : "#CBD5E1",
              "stroke-width": isSel ? 2.0 : 1.1
            }));
            cardG.appendChild(S.el("text", { x: cx + colW / 2, y: cy + 24, fill: P.navy, "font-size": 14, "font-weight": 800, "text-anchor": "middle" }, `规划 ${row.k} 步${isBest ? "（最优）" : ""}`));
            cardG.appendChild(S.el("text", { x: cx + colW / 2, y: cy + 48, fill: P.muted, "font-size": 11.8, "font-weight": 600, "text-anchor": "middle" }, `剩 ${row.rem} 步 × ${row.rate.toFixed(2)}`));
            cardG.appendChild(S.el("text", { x: cx + colW / 2, y: cy + 74, fill: P.ink, "font-size": 16, "font-weight": 800, "text-anchor": "middle" }, `总回报 ${row.total.toFixed(2)}`));
            cardG.appendChild(S.el("text", {
              x: cx + colW / 2, y: cy + 96,
              fill: row.voc > 0 ? P.green : row.voc < 0 ? P.red : P.slate,
              "font-size": 12.2, "font-weight": 700, "text-anchor": "middle"
            }, `VOC ${fmtSigned(row.voc, 2)}`));
            S.clickable(cardG, () => {
              sim.selectedEx = idx;
              ctx.rerender();
            });
            g.appendChild(cardG);
          });

          /* ---------- 底部联动公式带 ---------- */
          S.linkedEq(g, {
            x: 42, y: 770, w: 1516, h: 64, ctx, fontSize: 17.5, accent: P.gold,
            tokens: [
              { tex: "\\mathrm{VOC}(k) = \\Delta V_{\\mathrm{plan}}(k) - r_{\\mathrm{env}} \\cdot k\\,\\tau_{\\mathrm{think}}", key: "voc", color: P.brand, bg: P.pale, w: 460 },
              { text: "·", w: 24, color: P.muted },
              { tex: `k = ${kThink.toFixed(1)},\\; \\mathrm{VOC} = ${fmtSigned(cur.voc, 2)}`, key: "cur", color: cur.voc >= 0 ? P.teal : P.red, bg: cur.voc >= 0 ? P.tealPale : P.redPale, w: 274 },
              { text: "·", w: 24, color: P.muted },
              { tex: `k^\\star = ${sol.bestK.toFixed(1)},\\; \\mathrm{VOC}(k^\\star) = ${fmtSigned(sol.optEv.voc, 2)}`, key: "opt", color: P.gold, bg: P.goldPale, w: 320 }
            ]
          });
        }
      },

      /* ====================================================================
         节拍 4（自测）：第 15 章随堂数学自测（3 题，严格对齐 textbook/15.md）
         ==================================================================== */
      {
        tag: "自测",
        shortTitle: "随堂数学自测",
        title: "第 15 章随堂数学自测：全程回报、非平稳追踪与 VOC",
        core: "检验全程在线回报与冻结测试差异、随机游走追踪步长定理及 VOC 停时手算",
        caption: "完成本组 $3$ 道随堂数学自测题，巩固受限学习器类、非平稳追踪与在线计算价值的核心结论。",
        duration: 4,
        render(g, progress, params, S) {
          const P = S.P;
          const cols = [
            {
              x: 56, title: "一、受限预算类与全程回报", accent: P.brand, bg: P.pale,
              lines: [
                "受限学习器类 $\\mathfrak{L}(\\kappa)$ 同时约束存储 $B_{\\mathrm{mem}}$、单步算力 $C_{\\mathrm{act}}, C_{\\mathrm{upd}}$ 与期限 $\\Delta t_{\\max}$",
                "全程在线回报 $J_T(L)$ 在单一不重置流上等权计入全部探索与适应步，无免费预热",
                "同一对学习器在不同评价视界 $T$ 下排序可能发生视界反转"
              ]
            },
            {
              x: 558, title: "二、非平稳追踪与最优步长", accent: P.teal, bg: P.tealPale,
              lines: [
                "平稳世界（$q=0$）中衰减步长 $\\alpha_t=1/t$ 使误差按 $r/t \\to 0$ 收敛",
                "随机游走（$q>0$）下，$1/t$ 误差满足 $P_t=\\frac{r}{t}+\\frac{q(t+1)(2t+1)}{6t}\\sim\\frac{1}{3}qt$ 线性发散",
                "常步长保持有界稳态误差 $P(\\alpha)=\\frac{\\alpha^2 r+q}{\\alpha(2-\\alpha)}$，最优 $\\alpha^\\star=\\frac{\\sqrt{q^2+4qr}-q}{2r}$"
              ]
            },
            {
              x: 1060, title: "三、在线算力分配（VOC）", accent: P.gold, bg: P.goldPale,
              lines: [
                "$\\mathrm{VOC}(k)=\\Delta V_{\\mathrm{plan}}(k)-r_{\\mathrm{env}} k\\tau_{\\mathrm{think}}$ 权衡规划提质与墙钟延迟代价",
                "在边际提质等于边际成本处取得唯一最优停时 $k^\\star$，越过即应立即执行",
                "快节奏（$r_{\\mathrm{env}}$ 大）或剧烈漂移环境会显著压缩最优思考步数 $k^\\star$"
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
            prompt: "1. 在单一不重置经验流上评价受限学习器 $L\\in\\mathfrak{L}(\\kappa)$ 时，为何传统「期末冻结测试」不能替代全程在线回报 $J_T(L)$？",
            options: [
              "因为冻结测试仅测量学习完成后的稳态表现，漏掉了前期探索试错与环境切换适应期间的真实低奖励步；而 $J_T(L)$ 对全生命期每一步等权计分",
              "因为冻结测试无法在有限时间步 $T$ 内计算算术平均值",
              "因为全程在线回报要求在每次拿到奖励后立刻清空学习器记忆并重置环境",
              "因为冻结测试总是严格低于全程在线回报"
            ],
            answer: 0,
            explain: "持续强化学习不存在免费的离线训练期或环境重置。全程在线回报将探索、询问、适应与利用期间的全部实际奖励计入总和，从而真实反映「边学边部署」的效率与代价。"
          },
          {
            type: "choice",
            prompt: "2. 设真实目标服从一维高斯随机游走 $\\theta_{t+1}=\\theta_t+\\xi_t$（漂移方差 $q>0$），观测噪声方差 $r>0$。当 $t\\to\\infty$ 时，衰减步长 $\\alpha_t=1/(t+1)$ 与常步长 $\\alpha\\in(0,2)$ 的追踪均方误差有何本质区别？",
            options: [
              "衰减步长依然以 $O(1/t)$ 收敛至 $0$，而常步长必定发散至 $+\\infty$",
              "衰减步长因步长趋零丧失追踪能力，均方误差按 $\\sim \\tfrac{1}{3}qt$ 线性发散；常步长则收敛至有界稳态误差 $P(\\alpha)=\\frac{\\alpha^2 r+q}{\\alpha(2-\\alpha)}$，并在 $\\alpha^\\star=\\frac{\\sqrt{q^2+4qr}-q}{2r}$ 处取最小",
              "两者在所有 $t$ 上具有完全相同的均方误差",
              "只有当 $\\alpha=2$ 时常步长才能追踪随机游走目标"
            ],
            answer: 1,
            explain: "由命题 15.2，衰减步长给出精确误差 $P_t=\\frac{r}{t}+\\frac{q(t+1)(2t+1)}{6t}$，只要 $q>0$ 即随 $t$ 线性发散；常步长指数遗忘陈旧观测，误差保持有界且在标量卡尔曼最优增益 $\\alpha^\\star$ 处取得唯一极小值。"
          },
          {
            type: "number",
            prompt: "3. 考虑教材例 15.11：机器人位于仓库转角，剩余总步数为 $10$，每多做 $1$ 步内部规划消耗 $1$ 个真实环境步。立即执行（$k=0$）时剩余 $10$ 步均率为 $1.00$；规划 $1$ 步（$k=1$）后剩余 $9$ 步均率抬升至 $1.30$。请计算规划 $1$ 步的净计算价值 $\\mathrm{VOC}(1) = (10-1)\\times 1.30 - 10\\times 1.00$。",
            answer: 1.70,
            tol: 0.02,
            explain: "立即执行总回报为 $10\\times 1.00 = 10.00$；规划 $1$ 步后剩余 $9$ 步的总回报为 $9\\times 1.30 = 11.70$；两者之差即为 $\\mathrm{VOC}(1) = 11.70 - 10.00 = 1.70$。"
          }
        ]
      }
    ]
  });
})();
