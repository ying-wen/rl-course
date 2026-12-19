/* ==========================================================================
   第 23 章：在线元学习与自适应更新规则 (v2.1 分步引导与离线 KaTeX 版)
   4 节拍交互式矢量动画 · 严格对齐 Slides v2.1 Academic Blue 视觉语言
   统一数学记号：IDBD 对数步长 β_{t,i} 与 α_{t,i}=e^{β_{t,i}}、灵敏度迹 h_{t,i}、
   免视界动态遗憾界 7√(3T+1)√(1+2P_T)、K 步截断反传短视偏置 Bias_K = O(γ_meta^K)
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

  function makeRng(seed) {
    let s = (seed * 2654435761) >>> 0;
    return function () {
      s = (s + 0x6D2B79F5) >>> 0;
      let t = Math.imul(s ^ (s >>> 15), 1 | s);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function gaussian(rng) {
    const u1 = Math.max(1e-7, rng());
    const u2 = rng();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  }

  /* 带离线 KaTeX 支持的圆角状态胶囊 */
  function mathPill(parent, S, {
    x, y, text, tex, color, bg, fontSize = 12.6, anchor = "start",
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
        x: rx + 6, y: y - fontSize * 0.74, w: Math.max(18, wBox - 12), h: h - 2,
        text: src, fontSize, weight: 700, color, align: "center", lineHeight: 1.2
      });
    }
    parent.appendChild(g);
    return g;
  }

  /* ========================================================================
     核心数学引擎 1：节拍 1 一维二次损失碗 L(w) = 1/2 (w - w*)^2 与 IDBD 轨迹
     w* = 0, x_t ≡ 1, 下降梯度方向 g_t = δ_t x_t = w* - w_t = -w_t
     灵敏度迹递推：h_{t+1} = [1 - α_t]_+ h_t + α_t g_t
     元参数更新：β_{t+1} = β_t + θ g_t h_t, α_t = e^{β_t}
     ======================================================================== */
  const B1_W0 = -1.75;
  const B1_BETA_MIN = -2.60;
  const B1_BETA_MAX = 0.60;
  const B1_T_MAX = 40;

  function computeBowlSteps(beta0, theta) {
    const b0 = clampVal(beta0, B1_BETA_MIN, B1_BETA_MAX);
    const a0 = Math.exp(b0);
    const th = clampVal(theta, 0.06, 0.34);
    const pts = [];
    let w = B1_W0;
    let h = 0.0;
    // 在固定初始步长 α_0 诊断体制下走 4 步，清晰展示同向追赶 vs 过冲振荡与符号乘积 g_t h_t
    for (let k = 0; k <= 4; k++) {
      const g = -w;
      const prod = g * h;
      const dBeta = th * prod;
      const loss = 0.5 * w * w;
      pts.push({ k, w, loss, g, h, prod, dBeta });
      const wNext = w + a0 * g;
      const decay = Math.max(0, 1 - a0);
      const hNext = decay * h + a0 * g;
      w = wNext;
      h = hNext;
    }
    return {
      beta0: b0,
      alpha0: a0,
      decay: Math.max(0, 1 - a0),
      pts,
      step1: pts[1] // k=1 时 h_1 = a0 * g_0 > 0, g_1 = (1-a0) g_0, 故 g_1 h_1 = a0(1-a0) g_0^2 精确翻转符号
    };
  }

  function simulateIdbdAlphaCurve(beta0, theta) {
    const rng = makeRng(19);
    const th = clampVal(theta, 0.06, 0.34);
    let w = -1.6;
    let beta = clampVal(beta0, B1_BETA_MIN, B1_BETA_MAX);
    let h = 0.0;
    let wStar = 0.0;
    const out = [[0, Math.exp(beta)]];
    for (let t = 1; t <= B1_T_MAX; t++) {
      if (t % 6 === 0) wStar = (t / 6) % 2 === 1 ? 1.5 : -0.4;
      const y = wStar + 0.35 * gaussian(rng);
      const g = y - w;
      const dm = clampVal(th * g * h, -0.55, 0.55);
      beta = clampVal(beta + dm, -3.2, 0.60);
      const a = Math.exp(beta);
      w = w + a * g;
      h = Math.max(0, 1 - a) * h + a * g;
      out.push([t, a]);
    }
    return out;
  }

  /* ========================================================================
     核心数学引擎 2：节拍 2 六维非平稳特征翻转基准（Sutton 1992 范式）
     6 维标准正态输入：前 2 维活跃特征（w_1*, w_2* 每 20 步或手动翻转符号 ±1），
     后 4 维无关噪声特征（w_3* = w_4* = w_5* = w_6* ≡ 0）
     实时对照：IDBD vs 固定步长 SGD vs Adam
     ======================================================================== */
  const B2_WINDOW = 220;
  const B2_BETA_INIT = -2.5; // α_0 ≈ 0.082，便于直观观察活跃维向上抬升、噪声维向下归零

  function createBeat2Sim(params) {
    const rng = makeRng(42);
    const alphas0 = [0, 1, 2, 3, 4, 5].map(() => Math.exp(B2_BETA_INIT));
    const sim = {
      t: 0,
      rng,
      wStar: [1.0, -1.0, 0.0, 0.0, 0.0, 0.0],
      wIdbd: [0, 0, 0, 0, 0, 0],
      beta: [B2_BETA_INIT, B2_BETA_INIT, B2_BETA_INIT, B2_BETA_INIT, B2_BETA_INIT, B2_BETA_INIT],
      alphas: alphas0.slice(),
      hTrace: [0, 0, 0, 0, 0, 0],
      wSgd: [0, 0, 0, 0, 0, 0],
      wAdam: [0, 0, 0, 0, 0, 0],
      mAdam: [0, 0, 0, 0, 0, 0],
      vAdam: [0, 0, 0, 0, 0, 0],
      emaIdbd: 2.0,
      emaSgd: 2.0,
      emaAdam: 2.0,
      sumIdbd: 0,
      sumSgd: 0,
      sumAdam: 0,
      statCount: 0,
      flips: [],
      lastFlipT: -99,
      hist: [],
      stepAcc: 0,
      stepClock: 0,
      userOverride: false
    };
    sim.hist.push({
      t: 0,
      errI: 2.0,
      errS: 2.0,
      errA: 2.0,
      aAct: alphas0[0],
      aNoi: alphas0[2]
    });
    // 预推进 8 步使初始曲线具可读形态
    for (let k = 0; k < 8; k++) advanceBeat2Once(sim, params);
    return sim;
  }

  function advanceBeat2Once(sim, params, forceFlip) {
    const theta = clampVal(params.theta || 0.10, 0.02, 0.16);
    const sgdAlpha = clampVal(params.sgdAlpha || 0.06, 0.02, 0.16);

    sim.t += 1;
    if (forceFlip || (sim.t % 20 === 0)) {
      sim.wStar[0] = -sim.wStar[0];
      sim.wStar[1] = -sim.wStar[1];
      sim.flips.push({ t: sim.t, manual: !!forceFlip });
      sim.lastFlipT = sim.t;
      if (sim.flips.length > 40) sim.flips.shift();
    }

    const x = [0, 1, 2, 3, 4, 5].map(() => gaussian(sim.rng));
    const yTrue = sim.wStar[0] * x[0] + sim.wStar[1] * x[1];
    const y = yTrue + 0.15 * gaussian(sim.rng);

    // 1. IDBD 更新（含轻度单步总有效步幅保护，确保任意滑块组合数值稳健）
    let predI = 0;
    for (let i = 0; i < 6; i++) predI += sim.wIdbd[i] * x[i];
    const dI = y - predI;
    for (let i = 0; i < 6; i++) {
      const dm = clampVal(theta * dI * x[i] * sim.hTrace[i], -0.22, 0.22);
      sim.beta[i] = clampVal(sim.beta[i] + dm, -5.6, -0.95);
      sim.alphas[i] = Math.exp(sim.beta[i]);
    }
    let totStep = 0;
    for (let i = 0; i < 6; i++) totStep += sim.alphas[i] * x[i] * x[i];
    const scale = totStep > 1.0 ? 1.0 / totStep : 1.0;
    for (let i = 0; i < 6; i++) {
      const aEff = sim.alphas[i] * scale;
      sim.wIdbd[i] += aEff * dI * x[i];
      const decay = Math.max(0, 1 - aEff * x[i] * x[i]);
      sim.hTrace[i] = decay * sim.hTrace[i] + aEff * dI * x[i];
    }

    // 2. 固定步长 SGD 更新
    let predS = 0;
    for (let i = 0; i < 6; i++) predS += sim.wSgd[i] * x[i];
    const dS = y - predS;
    for (let i = 0; i < 6; i++) {
      sim.wSgd[i] += sgdAlpha * dS * x[i];
    }

    // 3. Adam 更新（二阶矩 v_t 对突变滞后且在噪音维混叠）
    let predA = 0;
    for (let i = 0; i < 6; i++) predA += sim.wAdam[i] * x[i];
    const dA = y - predA;
    const b1 = 0.9, b2 = 0.995, adamLr = 0.04, eps = 1e-4;
    const c1 = 1 - Math.pow(b1, sim.t);
    const c2 = 1 - Math.pow(b2, sim.t);
    for (let i = 0; i < 6; i++) {
      const g = -dA * x[i];
      sim.mAdam[i] = b1 * sim.mAdam[i] + (1 - b1) * g;
      sim.vAdam[i] = b2 * sim.vAdam[i] + (1 - b2) * g * g;
      const mHat = sim.mAdam[i] / c1;
      const vHat = sim.vAdam[i] / c2;
      sim.wAdam[i] -= adamLr * mHat / (Math.sqrt(vHat) + eps);
    }

    // 期望预测均方误差 E[(ŷ - y_true)^2] = ||w - w*||_2^2（因 x ~ N(0, I)）
    let errI = 0, errS = 0, errA = 0;
    for (let i = 0; i < 6; i++) {
      const di = sim.wIdbd[i] - sim.wStar[i];
      const ds = sim.wSgd[i] - sim.wStar[i];
      const da = sim.wAdam[i] - sim.wStar[i];
      errI += di * di;
      errS += ds * ds;
      errA += da * da;
    }
    errI = Math.min(6.0, errI);
    errS = Math.min(6.0, errS);
    errA = Math.min(6.0, errA);

    sim.emaIdbd = 0.86 * sim.emaIdbd + 0.14 * errI;
    sim.emaSgd = 0.86 * sim.emaSgd + 0.14 * errS;
    sim.emaAdam = 0.86 * sim.emaAdam + 0.14 * errA;

    if (sim.t > 40) {
      sim.sumIdbd += errI;
      sim.sumSgd += errS;
      sim.sumAdam += errA;
      sim.statCount += 1;
    }

    const aAct = 0.5 * (sim.alphas[0] + sim.alphas[1]);
    const aNoi = 0.25 * (sim.alphas[2] + sim.alphas[3] + sim.alphas[4] + sim.alphas[5]);
    sim.hist.push({
      t: sim.t,
      errI: sim.emaIdbd,
      errS: sim.emaSgd,
      errA: sim.emaAdam,
      aAct,
      aNoi
    });
    if (sim.hist.length > B2_WINDOW + 1) sim.hist.shift();
  }

  /* ========================================================================
     核心数学引擎 3：节拍 3 免视界动态遗憾界与 K 步截断短视偏置精确计算
     左：R_T({u_t}) ≤ 7 √(3T + 1) √(1 + 2 P_T)（RL/AdaptiveRate.lean horizon_free）
     右：Wu et al. (ICLR 2018) / 教材定理 23.1 各向异性带噪二次模型精确解析导数
         L(w) = 1/2 (λ_1 w_1^2 + λ_2 w_2^2), λ_1=1.0, λ_2=0.11, σ_1^2=2.0, σ_2^2=0,
         w_{1,0}=0, w_{2,0}=5.2, γ_meta=0.84, α = e^β = 0.30
     ======================================================================== */
  const B3_T_REF = 100;

  function dynamicRegretBound(T, pt) {
    return 7 * Math.sqrt(3 * T + 1) * Math.sqrt(1 + 2 * Math.max(0, pt));
  }

  function computeShortHorizonModel() {
    const l1 = 1.0, l2 = 0.11, w10 = 0.0, w20 = 5.2, s1 = 2.0, s2 = 0.0;
    const gamma = 0.84, alpha = 0.30;
    function fPrime(lam, w0, sig2, k, a) {
      const rho = 1 - a * lam;
      const t1 = -k * lam * lam * Math.pow(rho, 2 * k - 1) * w0 * w0;
      const denom = Math.pow(2 - a * lam, 2);
      const t2 = (sig2 / denom) * (1 - Math.pow(rho, 2 * k) + k * a * lam * (2 - a * lam) * Math.pow(rho, 2 * k - 1));
      return t1 + t2;
    }
    let gInf = 0;
    const contribs = [];
    const gK = [];
    for (let k = 1; k <= 260; k++) {
      const dBeta = alpha * (fPrime(l1, w10, s1, k, alpha) + fPrime(l2, w20, s2, k, alpha));
      const c = Math.pow(gamma, k - 1) * dBeta;
      gInf += c;
      if (k <= 20) {
        contribs.push(c);
        gK.push(gInf);
      }
    }
    return { gamma, alpha, gInf, contribs, gK };
  }

  const B3_SHB = computeShortHorizonModel();

  /* ========================================================================
     注册第 23 章交互动画课 (v2.1)
     ======================================================================== */
  window.RLMorph.register({
    id: "ch23",
    num: 23,
    title: "在线元学习与自适应更新规则",
    subtitle: "在非平稳持续交互流中在线调节逐坐标对数步长，直觉理解梯度符号相关性、特征翻转追踪分化、免视界动态遗憾界与截断短视偏置。",
    takeaway: "非平稳环境下固定步长与经典二阶矩归一化均会陷入追踪失配；增量对数步长元学习依据连续梯度与历史更新迹的符号相关性实时升降步长，在特征翻转流中自动分离活跃维与噪声维，其理论边界由免视界动态遗憾上界与截断反传短视偏置共同刻画。",
    tags: ["在线元学习", "自适应步长", "特征翻转追踪", "动态遗憾界", "截断短视偏置"],
    footer: "第 23 章 · 在线元学习与自适应更新规则（对齐教材第 23 章与 AdaptiveRate 形式化定理）",

    beats: [
      /* ====================================================================
         节拍 1（概念）：在线元步长调节几何：梯度同向加速与反向减速
         ==================================================================== */
      {
        tag: "概念",
        shortTitle: "元步长调节几何",
        title: "在线元步长调节几何：梯度同向加速与反向减速",
        core: "令 $\\alpha_t=e^{\\beta_t}$；连续梯度同号时 $g_t h_t>0$ 增大 $\\beta_t$，反向过冲时 $g_t h_t<0$ 收缩 $\\beta_t$",
        caption: "依次观察二次损失碗上步长偏小引发同向追赶、步长偏大引发过冲振荡、大小初值沿 $\\alpha_t=e^{\\beta_t}$ 双向汇入稳定带，最后直接拖动 $\\beta_0$ 手柄观察元梯度符号瞬时翻转。",
        steps: [
          {
            short: "同向追赶：步长偏小时 $g_t h_t > 0$ 抬升 $\\alpha_t$",
            focus: "small",
            duration: 7.0,
            caption: "先看左侧一维二次损失碗 $L(w)=\\tfrac{1}{2}(w-w^\\star)^2$：当初值 $\\beta_0=-1.75$（$\\alpha_0\\approx 0.17$）偏小时，连续迭代沿左侧碗壁同向缓慢爬行，当前下降方向 $g_1$ 与历史迹 $h_1$ 严格同号（$g_1 h_1>0$），$\\mathrm{IDBD}$ 据此增大 $\\beta_t$ 以指数加速。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              params.regime = "small";
              params.beta0 = -1.75;
              sim.dispBeta0 = -1.75;
              syncDockToggle(0, 0);
              syncDockSlider(0, -1.75, "-1.75");
            }
          },
          {
            short: "过冲振荡：步长偏大时 $g_t h_t < 0$ 收缩 $\\alpha_t$",
            focus: "large",
            duration: 7.2,
            caption: "切换至大步长体制 $\\beta_0=+0.48$（$\\alpha_0\\approx 1.62 > 1$）：首步即跨过谷底 $w^\\star=0$ 落在对侧碗壁，次步方向 $g_1$ 与历史迹 $h_1$ 严格反向（$g_1 h_1<0$），$\\mathrm{IDBD}$ 立即扣减 $\\beta_t$ 令步长指数收缩止抖。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              params.regime = "large";
              params.beta0 = 0.48;
              sim.dispBeta0 = 0.48;
              syncDockToggle(0, 1);
              syncDockSlider(0, 0.48, "+0.48");
            }
          },
          {
            short: "双向收敛：大小初值同向汇入稳定最优带",
            focus: "converge",
            duration: 7.0,
            caption: "转向右侧有效步长演化曲线：无论从极小初值 $\\alpha_0=0.12$ 还是过冲初值 $\\alpha_0=1.62$ 出发，$\\alpha_t=e^{\\beta_t}$ 都在跨步符号相关性驱动下自动汇入绿色最优步长带，同时下方递归迹 $h_t$ 的衰减系数 $[1-\\alpha_t x_t^2]_+$ 在过冲区自动归零。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              params.regime = "small";
              params.beta0 = -2.10;
              sim.dispBeta0 = -2.10;
              syncDockToggle(0, 0);
              syncDockSlider(0, -2.10, "-2.10");
            }
          },
          {
            short: "拖动 $\\beta_0$ 手柄实时检验元梯度符号翻转",
            focus: "free",
            duration: 6.8,
            caption: "自由验证模式：左右拖动左下角的 $\\beta_0$ 手柄穿越临界点 $\\beta_0=0$（$\\alpha_0=1.00$），即时观察损失碗轨迹由单调爬行切换为锯齿过冲，以及乘积 $g_1 h_1$ 与 $\\Delta\\beta_1$ 的瞬时反号。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.dispBeta0 = params.beta0;
            }
          }
        ],
        controls: [
          {
            id: "regime",
            type: "toggle",
            label: "步长体制",
            options: [
              { value: "small", label: "同向追赶（偏小）" },
              { value: "large", label: "过冲振荡（偏大）" }
            ],
            default: "small"
          },
          {
            id: "beta0",
            type: "slider",
            label: "初始对数步长 $\\beta_0$",
            min: -2.60, max: 0.60, step: 0.05, default: -1.75,
            format: v => fmtSigned(Number(v), 2)
          },
          {
            id: "theta",
            type: "slider",
            label: "元步长 $\\theta$",
            min: 0.06, max: 0.34, step: 0.02, default: 0.18,
            format: v => Number(v).toFixed(2)
          }
        ],
        sim: {
          init(params) {
            return {
              dispBeta0: params.beta0,
              stepClock: 0,
              animT: 0,
              userOverride: false
            };
          },
          step(sim, dt, params, stepInfo) {
            if (!sim) return;
            const safeDt = Math.min(0.06, Math.max(0.001, dt));
            const focus = (stepInfo && stepInfo.stepFocus) || "free";
            sim.stepClock += safeDt;
            sim.animT = (sim.animT + safeDt * 0.25) % 1;

            if (!sim.userOverride) {
              if (focus === "converge") {
                const u = clampVal((sim.stepClock - 0.5) / 5.4, 0, 1);
                const ease = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
                const tgt = -2.10 + (0.45 - (-2.10)) * ease;
                sim.dispBeta0 = tgt;
                const snapped = Math.round(tgt * 20) / 20;
                if (Math.abs(params.beta0 - snapped) >= 0.05) {
                  params.beta0 = snapped;
                  params.regime = snapped < 0 ? "small" : "large";
                  syncDockSlider(0, snapped, fmtSigned(snapped, 2));
                  syncDockToggle(0, snapped < 0 ? 0 : 1);
                }
              } else {
                sim.dispBeta0 += (params.beta0 - sim.dispBeta0) * Math.min(1, safeDt * 7.0);
              }
            } else {
              sim.dispBeta0 += (params.beta0 - sim.dispBeta0) * Math.min(1, safeDt * 9.0);
            }
          },
          onParamChange(sim, key, params) {
            if (!sim) return;
            sim.userOverride = true;
            if (key === "regime") {
              const targetB = params.regime === "large" ? 0.48 : -1.75;
              params.beta0 = targetB;
              sim.dispBeta0 = targetB;
              syncDockSlider(0, targetB, fmtSigned(targetB, 2));
            } else if (key === "beta0") {
              sim.dispBeta0 = params.beta0;
              const reg = params.beta0 < 0 ? "small" : "large";
              if (params.regime !== reg) {
                params.regime = reg;
                syncDockToggle(0, reg === "small" ? 0 : 1);
              }
            }
          }
        },
        render(g, progress, params, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const isThumb = !!ctx.isThumbnail;
          const sim = ctx.sim || { dispBeta0: params.beta0, stepClock: 3, animT: 0.4, userOverride: true };
          const stepFocus = isThumb ? "free" : (ctx.stepFocus || "free");
          const hKey = ctx.hoverKey || null;

          const b0 = isThumb ? -1.45 : clampVal(sim.dispBeta0, B1_BETA_MIN, B1_BETA_MAX);
          const th = clampVal(params.theta || 0.18, 0.06, 0.34);
          const bowl = computeBowlSteps(b0, th);
          const isOvershoot = bowl.alpha0 > 1.005;
          const isExact = Math.abs(bowl.alpha0 - 1.0) <= 0.005;
          const regCol = isOvershoot ? P.red : (isExact ? P.brand : P.teal);
          const regBg = isOvershoot ? P.redPale : (isExact ? P.pale : P.tealPale);

          const isSmallStep = stepFocus === "small";
          const isLargeStep = stepFocus === "large";
          const isConvStep = stepFocus === "converge";
          const leftOp = isConvStep ? 0.50 : 1.0;
          const rightOp = (isSmallStep || isLargeStep) ? 0.50 : 1.0;

          /* ---------- 左侧开放舞台：一维二次损失碗 + 体制切换 + β_0 拖动手柄 ---------- */
          const lg = S.el("g", { opacity: leftOp });
          g.appendChild(lg);

          S.richText(lg, {
            x: 56, y: 156, w: 430, h: 32,
            text: "一维二次损失碗 $L(w) = \\tfrac{1}{2}(w - w^\\star)^2$",
            fontSize: 18.0, weight: 800, color: P.navy
          });

          // 画布直接可点击体制切换胶囊
          const tSmall = S.el("g");
          tSmall.appendChild(S.el("rect", {
            x: 506, y: 157, width: 140, height: 28, rx: 14,
            fill: !isOvershoot ? P.teal : P.white,
            stroke: P.teal, "stroke-width": 1.4
          }));
          S.richText(tSmall, {
            x: 510, y: 162, w: 132, h: 20,
            text: "同向追赶（偏小）", fontSize: 12.2, weight: 700,
            color: !isOvershoot ? P.white : P.teal, align: "center"
          });
          S.clickable(tSmall, () => {
            params.regime = "small";
            params.beta0 = -1.75;
            sim.dispBeta0 = -1.75;
            sim.userOverride = true;
            syncDockToggle(0, 0);
            syncDockSlider(0, -1.75, "-1.75");
            if (ctx.rerender) ctx.rerender();
          });
          lg.appendChild(tSmall);

          const tLarge = S.el("g");
          tLarge.appendChild(S.el("rect", {
            x: 654, y: 157, width: 144, height: 28, rx: 14,
            fill: isOvershoot ? P.red : P.white,
            stroke: P.red, "stroke-width": 1.4
          }));
          S.richText(tLarge, {
            x: 658, y: 162, w: 136, h: 20,
            text: "过冲振荡（偏大）", fontSize: 12.2, weight: 700,
            color: isOvershoot ? P.white : P.red, align: "center"
          });
          S.clickable(tLarge, () => {
            params.regime = "large";
            params.beta0 = 0.48;
            sim.dispBeta0 = 0.48;
            sim.userOverride = true;
            syncDockToggle(0, 1);
            syncDockSlider(0, 0.48, "+0.48");
            if (ctx.rerender) ctx.rerender();
          });
          lg.appendChild(tLarge);

          // 上部：二次损失碗坐标舞台 (x: 56..798, y: 198..542)
          const bowlHot = hKey === "grad" || hKey === "beta" || isSmallStep || isLargeStep;
          lg.appendChild(S.el("rect", {
            x: 56, y: 198, width: 742, height: 344, rx: 12,
            fill: P.white, stroke: bowlHot ? regCol : "#CBD5E1",
            "stroke-opacity": bowlHot ? 0.85 : 0.9, "stroke-width": bowlHot ? 1.8 : 1.2
          }));

          const bx = 112, by = 228, bw = 636, bh = 210;
          const wMin = -2.1, wMax = 2.1, lMax = 2.25;
          const sxW = w => bx + ((clampVal(w, wMin, wMax) - wMin) / (wMax - wMin)) * bw;
          const syL = lv => by + bh - (clampVal(lv, 0, lMax) / lMax) * bh;

          // 网格与零点最优线 w* = 0
          [0, 1.0, 2.0].forEach(lv => {
            const yy = syL(lv);
            lg.appendChild(S.el("line", {
              x1: bx, y1: yy, x2: bx + bw, y2: yy,
              stroke: lv === 0 ? P.slate : "#E2E8F0", "stroke-width": lv === 0 ? 1.6 : 1
            }));
            S.mathLabel(lg, { x: bx - 10, y: yy, tex: lv.toFixed(1), size: 11.6, color: P.subtle, anchor: "end", w: 36, h: 20 });
          });
          [-2, -1, 0, 1, 2].forEach(wv => {
            const xx = sxW(wv);
            lg.appendChild(S.el("line", {
              x1: xx, y1: by, x2: xx, y2: by + bh,
              stroke: wv === 0 ? P.brand : "#F1F5F9",
              "stroke-width": wv === 0 ? 1.6 : 1,
              "stroke-dasharray": wv === 0 ? "6 4" : undefined
            }));
            S.mathLabel(lg, {
              x: xx, y: by + bh + 15,
              tex: wv === 0 ? "w^\\star = 0" : String(wv),
              size: 11.8, color: wv === 0 ? P.brand : P.subtle, w: 58, h: 20
            });
          });
          S.mathLabel(lg, { x: bx - 22, y: by - 4, tex: "L(w)", size: 12.2, color: P.slate, w: 46, h: 20 });

          // 抛物线 L(w) = 1/2 w^2
          const paraPts = [];
          for (let i = 0; i <= 80; i++) {
            const wv = wMin + ((wMax - wMin) * i) / 80;
            paraPts.push([sxW(wv), syL(0.5 * wv * wv)]);
          }
          const paraD = paraPts.map((pt, idx) => `${idx === 0 ? "M" : "L"} ${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`).join(" ");
          lg.appendChild(S.el("path", { d: paraD, fill: "none", stroke: "#94A3B8", "stroke-width": 2.4 }));
          lg.appendChild(S.el("circle", { cx: sxW(0), cy: syL(0), r: 5.5, fill: P.brand, stroke: P.white, "stroke-width": 1.8 }));

          // 连续迭代步箭头 w_0 -> w_1 -> w_2 -> w_3 -> w_4
          const revealN = isThumb ? 4 : clampVal(Math.floor(1 + (sim.stepClock / 0.85)), 2, 4);
          for (let k = 0; k < revealN; k++) {
            const pA = bowl.pts[k];
            const pB = bowl.pts[k + 1];
            const x1 = sxW(pA.w), y1 = syL(pA.loss);
            const x2 = sxW(pB.w), y2 = syL(pB.loss);
            const mx = (x1 + x2) / 2;
            const arcLift = isOvershoot ? (k % 2 === 0 ? -36 : -24) : -22;
            const my = Math.min(y1, y2) + arcLift;
            lg.appendChild(S.el("path", {
              d: `M ${x1.toFixed(1)} ${y1.toFixed(1)} Q ${mx.toFixed(1)} ${Math.max(by + 8, my).toFixed(1)} ${x2.toFixed(1)} ${y2.toFixed(1)}`,
              fill: "none",
              stroke: k === 0 ? P.brand : regCol,
              "stroke-width": k <= 1 ? 2.8 : 2.1,
              opacity: k <= 1 ? 0.95 : 0.65,
              "marker-end": k === 0 ? "url(#arr-brand)" : (isOvershoot ? "url(#arr-red)" : "url(#arr-teal)")
            }));
          }

          // 迭代点标记 w_0, w_1, w_2
          bowl.pts.slice(0, revealN + 1).forEach((pt, idx) => {
            const cx = sxW(pt.w), cy = syL(pt.loss);
            const rNode = idx <= 1 ? 6.5 : 5.0;
            lg.appendChild(S.el("circle", {
              cx, cy, r: rNode,
              fill: idx === 0 ? P.navy : (idx === 1 ? regCol : P.white),
              stroke: idx === 0 ? P.white : regCol,
              "stroke-width": 2.2
            }));
            if (idx <= 2) {
              const dy = idx === 0 ? -18 : (idx === 1 ? (isOvershoot ? -18 : 18) : -16);
              S.mathLabel(lg, {
                x: clampVal(cx, bx + 26, bx + bw - 26),
                y: clampVal(cy + dy, by + 12, by + bh - 12),
                tex: `w_${idx}`, size: 12.6,
                color: idx === 0 ? P.navy : regCol, w: 36, h: 20
              });
            }
          });

          // 碗内右上角浮窗：即时体制判定与符号乘积
          const badgeTxt = isOvershoot
            ? "反向过冲：$g_1 h_1 < 0 \\Rightarrow \\beta_t \\downarrow$"
            : (isExact ? "精确命中谷底：$g_1 h_1 = 0$" : "同向追赶：$g_1 h_1 > 0 \\Rightarrow \\beta_t \\uparrow$");
          mathPill(lg, S, {
            x: 782, y: 222, w: 282, h: 30, anchor: "end",
            text: badgeTxt, color: regCol, bg: regBg, fontSize: 12.6
          });

          // 碗底向量同向/反向直觉带 (y: 466..530)
          lg.appendChild(S.el("rect", {
            x: 74, y: 466, width: 706, height: 64, rx: 10,
            fill: regBg, stroke: regCol, "stroke-opacity": 0.45, "stroke-width": 1.3
          }));
          const s1 = bowl.step1;
          const vBaseX = 382;
          // h_1 向量（恒向右，因首步向右推进）
          const hLen = clampVal(Math.abs(s1.h) * 32, 16, 76);
          S.richText(lg, { x: 86, y: 472, w: 196, h: 22, text: "历史更新迹 $h_1$（上步位移）", fontSize: 12.2, weight: 700, color: P.gold });
          S.arrow(lg, {
            x1: vBaseX, y1: 484, x2: vBaseX + hLen, y2: 484,
            color: P.gold, width: 3.2, marker: "arr-gold"
          });
          S.mathLabel(lg, {
            x: vBaseX + hLen + 8, y: 484,
            tex: `h_1 = ${fmtSigned(s1.h, 2)}`, size: 12.0, color: P.gold, anchor: "start", w: 94, h: 20
          });

          // g_1 向量（偏小时向右同号，偏大时向左反号）
          const gLen = clampVal(Math.abs(s1.g) * 42, 10, 76);
          const gSign = s1.g >= 0 ? 1 : -1;
          S.richText(lg, { x: 86, y: 500, w: 196, h: 22, text: "当前梯度方向 $g_1 = \\delta_1 x_1$", fontSize: 12.2, weight: 700, color: regCol });
          if (Math.abs(s1.g) > 0.02) {
            S.arrow(lg, {
              x1: vBaseX, y1: 512, x2: vBaseX + gSign * gLen, y2: 512,
              color: regCol, width: 3.2, marker: isOvershoot ? "arr-red" : "arr-teal"
            });
          } else {
            lg.appendChild(S.el("circle", { cx: vBaseX, cy: 512, r: 4.5, fill: P.brand }));
          }
          S.mathLabel(lg, {
            x: gSign >= 0 ? vBaseX + gLen + 8 : vBaseX + 10, y: 512,
            tex: `g_1 = ${fmtSigned(s1.g, 2)}`, size: 12.0, color: regCol, anchor: "start", w: 94, h: 20
          });

          // 右端乘积结论卡
          S.tex(lg, {
            x: 576, y: 474, w: 192, h: 48,
            tex: `g_1 h_1 = ${fmtSigned(s1.prod, 2)}`,
            fontSize: 15.6, color: regCol, align: "center",
            bg: P.white, border: regCol, rx: 8
          });

          // 下部：可拖动对数步长 β_0 控制轨 (x: 56..798, y: 556..752)
          const trHot = hKey === "alpha" || stepFocus === "free";
          lg.appendChild(S.el("rect", {
            x: 56, y: 556, width: 742, height: 196, rx: 12,
            fill: "#F8FAFC", stroke: trHot ? P.brand : "#CBD5E1",
            "stroke-width": trHot ? 1.8 : 1.2
          }));
          S.richText(lg, {
            x: 74, y: 566, w: 460, h: 24,
            text: "拖动初始对数步长 $\\beta_0$ 手柄，穿越 $\\beta_0 = 0\\,(\\alpha_0 = 1)$ 临界线",
            fontSize: 13.8, weight: 800, color: P.navy
          });
          mathPill(lg, S, {
            x: 782, y: 578, w: 222, h: 26, anchor: "end",
            tex: `\\Delta\\beta_1 = \\theta g_1 h_1 = ${fmtSigned(s1.dBeta, 3)}`,
            color: regCol, bg: P.white, fontSize: 12.2
          });

          const tx0 = 96, tx1 = 758, ty = 644;
          const sxB = bv => tx0 + ((clampVal(bv, B1_BETA_MIN, B1_BETA_MAX) - B1_BETA_MIN) / (B1_BETA_MAX - B1_BETA_MIN)) * (tx1 - tx0);
          const xZeroB = sxB(0);

          // 左侧同向欠冲区与右侧过冲振荡区底带
          lg.appendChild(S.el("rect", {
            x: tx0, y: ty - 26, width: xZeroB - tx0, height: 52, rx: 8,
            fill: P.tealPale, stroke: P.teal, "stroke-opacity": 0.30
          }));
          lg.appendChild(S.el("rect", {
            x: xZeroB, y: ty - 26, width: tx1 - xZeroB, height: 52, rx: 8,
            fill: P.redPale, stroke: P.red, "stroke-opacity": 0.35
          }));
          S.richText(lg, {
            x: tx0 + 12, y: ty - 22, w: xZeroB - tx0 - 24, h: 20,
            text: "同向欠冲区：$0 < \\alpha_0 < 1\\; (g_1 h_1 > 0 \\Rightarrow \\alpha \\uparrow)$",
            fontSize: 11.8, weight: 700, color: P.teal
          });
          S.richText(lg, {
            x: xZeroB + 6, y: ty - 22, w: tx1 - xZeroB - 10, h: 20,
            text: "过冲区：$\\alpha_0 > 1\\; (\\alpha \\downarrow)$",
            fontSize: 11.6, weight: 700, color: P.red, align: "center"
          });

          // 轨道与刻度
          lg.appendChild(S.el("line", { x1: tx0, y1: ty + 8, x2: tx1, y2: ty + 8, stroke: P.slate, "stroke-width": 4, "stroke-linecap": "round", opacity: 0.45 }));
          lg.appendChild(S.el("line", { x1: xZeroB, y1: ty - 30, x2: xZeroB, y2: ty + 30, stroke: P.navy, "stroke-width": 2.0, "stroke-dasharray": "5 3" }));

          [-2.5, -1.5, -0.5, 0.0, 0.5].forEach(bv => {
            const xx = sxB(bv);
            lg.appendChild(S.el("line", { x1: xx, y1: ty + 2, x2: xx, y2: ty + 15, stroke: P.slate, "stroke-width": 1.5 }));
            S.mathLabel(lg, {
              x: xx, y: ty + 32,
              tex: bv === 0 ? "\\beta_0=0\\,(\\alpha_0=1)" : fmtSigned(bv, 1),
              size: 11.4, color: bv === 0 ? P.navy : P.muted, w: bv === 0 ? 116 : 46, h: 20
            });
          });

          const hxB = sxB(b0);
          S.draggable(lg, {
            id: "ch23-b1-beta0",
            x: hxB, y: ty + 8, r: 12,
            color: regCol,
            pulse: !isThumb && (stepFocus === "free" || isSmallStep || isLargeStep),
            ctx,
            onDrag(svgX) {
              const frac = clampVal((svgX - tx0) / (tx1 - tx0), 0, 1);
              const raw = B1_BETA_MIN + frac * (B1_BETA_MAX - B1_BETA_MIN);
              const snapped = Math.round(raw * 20) / 20;
              params.beta0 = snapped;
              params.regime = snapped < 0 ? "small" : "large";
              sim.dispBeta0 = snapped;
              sim.userOverride = true;
              syncDockSlider(0, snapped, fmtSigned(snapped, 2));
              syncDockToggle(0, snapped < 0 ? 0 : 1);
            }
          });

          // 底部读数条
          S.tex(lg, {
            x: 74, y: 702, w: 706, h: 38,
            tex: `\\beta_0 = ${fmtSigned(b0, 2)}\\quad\\Longrightarrow\\quad \\alpha_0 = e^{\\beta_0} = ${bowl.alpha0.toFixed(2)}\\quad\\Longrightarrow\\quad \\alpha_1 = e^{\\beta_0 + \\theta g_1 h_1} = ${Math.exp(b0 + s1.dBeta).toFixed(2)}`,
            fontSize: 14.2, color: P.navy, align: "center",
            bg: P.white, border: "#CBD5E1", rx: 8
          });

          /* ---------- 中间轻量分隔线 ---------- */
          g.appendChild(S.el("line", {
            x1: 816, y1: 160, x2: 816, y2: 752, stroke: "#E2E8F0", "stroke-width": 1.2
          }));

          /* ---------- 右侧开放舞台：α_t 双向汇入轨迹 + 实时灵敏度迹 h_t 衰减条 ---------- */
          const rg = S.el("g", { opacity: rightOp });
          g.appendChild(rg);

          S.richText(rg, {
            x: 836, y: 156, w: 460, h: 32,
            text: "有效步长 $\\alpha_t = e^{\\beta_t}$ 双向收敛与灵敏度迹 $h_t$",
            fontSize: 18.0, weight: 800, color: P.navy
          });

          const curveSmall = simulateIdbdAlphaCurve(-2.12, th);
          const curveLarge = simulateIdbdAlphaCurve(0.48, th);
          const curveUser = simulateIdbdAlphaCurve(b0, th);
          const endUser = curveUser[curveUser.length - 1][1];

          mathPill(rg, S, {
            x: 1548, y: 172, w: 204, h: 28, anchor: "end",
            tex: `\\alpha_{40} = ${endUser.toFixed(2)} \\in [0.62, 0.95]`,
            color: P.green, bg: P.greenPale, fontSize: 12.2
          });

          // 上部：α_t = e^{β_t} 双向收敛曲线图 (x: 836..1548, y: 198..480)
          const convHot = hKey === "alpha" || isConvStep;
          rg.appendChild(S.el("rect", {
            x: 836, y: 198, width: 712, height: 282, rx: 12,
            fill: P.white, stroke: convHot ? P.brand : "#CBD5E1",
            "stroke-opacity": convHot ? 0.85 : 0.9, "stroke-width": convHot ? 1.8 : 1.2
          }));
          S.richText(rg, {
            x: 854, y: 207, w: 410, h: 24,
            text: "偏小初值与过冲初值同时汇入绿色最优步长带",
            fontSize: 13.5, weight: 700, color: P.navy
          });

          const rx = 898, ry = 242, rw = 616, rh = 192;
          const sxT = tv => rx + (clampVal(tv, 0, B1_T_MAX) / B1_T_MAX) * rw;
          const syA = av => ry + rh - (clampVal(av, 0, 1.85) / 1.85) * rh;

          // 最优步长绿带 [0.62, 0.95]
          rg.appendChild(S.el("rect", {
            x: rx, y: syA(0.95), width: rw, height: syA(0.62) - syA(0.95),
            fill: P.greenLight, "fill-opacity": 0.16
          }));
          S.richText(rg, {
            x: rx + rw - 134, y: syA(0.84) - 8, w: 128, h: 20,
            text: "稳定最优带", fontSize: 11.6, weight: 700, color: P.green, align: "right"
          });

          // 过冲警戒线 α = 1.0
          const yOne = syA(1.0);
          rg.appendChild(S.el("line", {
            x1: rx, y1: yOne, x2: rx + rw, y2: yOne,
            stroke: P.red, "stroke-width": 1.3, "stroke-dasharray": "5 4", opacity: 0.65
          }));
          S.mathLabel(rg, { x: rx + 6, y: yOne - 11, tex: "\\alpha = 1.0\\;\\text{（过冲界）}", size: 11.2, color: P.red, anchor: "start", w: 114, h: 18 });

          // 网格刻度
          [0, 0.5, 1.0, 1.5].forEach(av => {
            const yy = syA(av);
            rg.appendChild(S.el("line", {
              x1: rx, y1: yy, x2: rx + rw, y2: yy,
              stroke: av === 0 ? P.slate : "#E2E8F0", "stroke-width": av === 0 ? 1.5 : 1
            }));
            S.mathLabel(rg, { x: rx - 8, y: yy, tex: av.toFixed(1), size: 11.6, color: P.subtle, anchor: "end", w: 36, h: 20 });
          });
          [0, 10, 20, 30, 40].forEach(tv => {
            const xx = sxT(tv);
            rg.appendChild(S.el("line", {
              x1: xx, y1: ry, x2: xx, y2: ry + rh,
              stroke: tv === 0 ? P.slate : "#F1F5F9", "stroke-width": tv === 0 ? 1.5 : 1
            }));
            S.mathLabel(rg, { x: xx, y: ry + rh + 14, tex: String(tv), size: 11.6, color: P.subtle, w: 32, h: 20 });
          });
          S.richText(rg, { x: rx + rw / 2 - 90, y: 454, w: 180, h: 20, text: "在线交互步数 $t$", fontSize: 12.2, weight: 700, color: P.slate, align: "center" });

          const mkCurve = arr => arr.map((pt, i) => `${i === 0 ? "M" : "L"} ${sxT(pt[0]).toFixed(1)} ${syA(pt[1]).toFixed(1)}`).join(" ");
          rg.appendChild(S.el("path", { d: mkCurve(curveSmall), fill: "none", stroke: P.teal, "stroke-width": 2.2, "stroke-dasharray": "6 4" }));
          rg.appendChild(S.el("path", { d: mkCurve(curveLarge), fill: "none", stroke: P.red, "stroke-width": 2.2, "stroke-dasharray": "6 4" }));
          rg.appendChild(S.el("path", { d: mkCurve(curveUser), fill: "none", stroke: P.brand, "stroke-width": 3.4, "stroke-linecap": "round" }));

          // 运动光点沿当前用户曲线滑行
          const idxDot = isThumb ? B1_T_MAX : Math.min(B1_T_MAX, Math.max(1, Math.round(sim.animT * B1_T_MAX)));
          rg.appendChild(S.el("circle", {
            cx: sxT(curveUser[idxDot][0]), cy: syA(curveUser[idxDot][1]),
            r: 5.5, fill: P.brand, stroke: P.white, "stroke-width": 2
          }));

          // 顶部右侧精简图例
          const legR = [
            { x: 1266, col: P.teal, dash: true, txt: "小初值" },
            { x: 1350, col: P.red, dash: true, txt: "大初值" },
            { x: 1434, col: P.brand, dash: false, txt: "当前 $\\beta_0$" }
          ];
          legR.forEach(li => {
            rg.appendChild(S.el("line", {
              x1: li.x, y1: 217, x2: li.x + 20, y2: 217,
              stroke: li.col, "stroke-width": li.dash ? 2.2 : 3.2, "stroke-dasharray": li.dash ? "4 3" : undefined
            }));
            S.richText(rg, { x: li.x + 24, y: 207, w: 68, h: 20, text: li.txt, fontSize: 11.6, weight: 700, color: li.col });
          });

          // 下部：灵敏度迹 h_t 衰减系数条与跨步符号乘积分解 (x: 836..1548, y: 496..752)
          const traceHot = hKey === "trace" || isConvStep;
          rg.appendChild(S.el("rect", {
            x: 836, y: 496, width: 712, height: 256, rx: 12,
            fill: "#F8FAFC", stroke: traceHot ? P.purple : "#CBD5E1",
            "stroke-width": traceHot ? 1.8 : 1.2
          }));
          S.richText(rg, {
            x: 854, y: 506, w: 430, h: 24,
            text: "灵敏度迹衰减门控 $[1 - \\alpha_0 x^2]_+$ 与跨步乘积 $g_t h_t$",
            fontSize: 13.6, weight: 800, color: P.navy
          });

          // 衰减系数横条
          const barX = 856, barY = 540, barW = 480, barH = 22;
          rg.appendChild(S.el("rect", { x: barX, y: barY, width: barW, height: barH, rx: 6, fill: "#E2E8F0" }));
          const decFillW = Math.max(4, barW * bowl.decay);
          rg.appendChild(S.el("rect", {
            x: barX, y: barY, width: decFillW, height: barH, rx: 6,
            fill: bowl.decay > 0.01 ? P.purple : P.red
          }));
          S.tex(rg, {
            x: barX + barW + 10, y: barY - 2, w: 184, h: 26,
            tex: `[1 - \\alpha_0]_+ = ${bowl.decay.toFixed(2)}`,
            fontSize: 13.2, color: bowl.decay > 0.01 ? P.purple : P.red, align: "left"
          });
          S.richText(rg, {
            x: 856, y: 568, w: 676, h: 22,
            text: bowl.decay > 0.01
              ? "记忆衰减因子为正：迹 $h_t$ 指数累积既往同向位移，持续放大加速信号。"
              : "正部截断归零：$\\alpha_0 \\ge 1$ 时清零旧迹防止反号震荡，仅保留上步位移 $\\alpha_0 g_{t-1}$。",
            fontSize: 12.2, weight: 600, color: P.slate
          });

          // 4 步符号乘积水平对称柱状图 (t = 1, 2, 3, 4)
          const zeroBarX = 1230;
          rg.appendChild(S.el("line", { x1: zeroBarX, y1: 598, x2: zeroBarX, y2: 736, stroke: P.slate, "stroke-width": 1.4 }));
          S.richText(rg, { x: zeroBarX - 180, y: 596, w: 170, h: 20, text: "$g_t h_t < 0$（收缩 $\\beta_t$）", fontSize: 11.4, weight: 700, color: P.red, align: "right" });
          S.richText(rg, { x: zeroBarX + 10, y: 596, w: 170, h: 20, text: "$g_t h_t > 0$（抬升 $\\beta_t$）", fontSize: 11.4, weight: 700, color: P.teal, align: "left" });

          const maxProd = Math.max(0.8, ...bowl.pts.slice(1).map(pt => Math.abs(pt.prod)));
          bowl.pts.slice(1).forEach((pt, idx) => {
            const cy = 626 + idx * 29;
            const col = pt.prod >= 0 ? P.teal : P.red;
            const frac = clampVal(Math.abs(pt.prod) / maxProd, 0, 1);
            const len = Math.max(3, frac * 195);
            const rxBar = pt.prod >= 0 ? zeroBarX : zeroBarX - len;

            S.tex(rg, { x: 854, y: cy - 11, w: 54, h: 22, tex: `t = ${pt.k}`, fontSize: 12.4, color: P.navy, align: "left" });
            rg.appendChild(S.el("rect", {
              x: rxBar, y: cy - 8, width: len, height: 16, rx: 4,
              fill: col, "fill-opacity": 0.28, stroke: col, "stroke-width": 1.6
            }));
            S.tex(rg, {
              x: pt.prod >= 0 ? rxBar + len + 6 : rxBar - 78, y: cy - 11, w: 72, h: 22,
              tex: fmtSigned(pt.prod, 2), fontSize: 12.2, color: col,
              align: pt.prod >= 0 ? "left" : "right"
            });
          });

          /* ---------- 底部联动 KaTeX 公式条 (y: 772..832) ---------- */
          S.linkedEq(g, {
            x: 56, y: 772, w: 1492, h: 60, fontSize: 15.8, ctx,
            tokens: [
              { tex: "\\beta_{t+1} = \\beta_t + \\theta\\,g_t h_t", key: "beta", color: P.brand, bg: P.pale, w: 268 },
              { text: "·", w: 24 },
              { tex: "\\alpha_t = e^{\\beta_t} > 0", key: "alpha", color: P.teal, bg: P.tealPale, w: 168 },
              { text: "·", w: 24 },
              { tex: "g_t = \\delta_t x_t", key: "grad", color: P.gold, bg: P.goldPale, w: 142 },
              { text: "·", w: 24 },
              { tex: "h_{t+1} = [1 - \\alpha_t x_t^2]_+ h_t + \\alpha_t g_t", key: "trace", color: P.purple, bg: P.purplePale, w: 356 }
            ]
          });
        }
      },

      /* ====================================================================
         节拍 2（算法）：IDBD vs 固定步长 SGD vs Adam 非平稳特征翻转追踪仿真
         ==================================================================== */
      {
        tag: "算法",
        shortTitle: "特征翻转追踪仿真",
        title: "$\\mathrm{IDBD}$ vs 固定步长 $\\mathrm{SGD}$ vs $\\mathrm{Adam}$ 非平稳特征翻转追踪",
        core: "活跃特征周期翻转时，$\\mathrm{IDBD}$ 自动抬升活跃维 $\\alpha_{t,i}$ 并压低噪声维至近零，超越固定 $\\mathrm{SGD}$ 与 $\\mathrm{Adam}$",
        caption: "在 $6$ 维特征翻转流（$2$ 维活跃目标每 $20$ 步翻转 $\\pm 1$，$4$ 维纯噪声恒为 $0$）上实时对比 $\\mathrm{IDBD}$、固定步长 $\\mathrm{SGD}$ 与 $\\mathrm{Adam}$，可随时点击手动翻转目标特征。",
        steps: [
          {
            short: "六维特征流：两维周期翻转，四维纯噪声",
            focus: "setup",
            duration: 6.8,
            caption: "左图展示经典 $\\mathrm{Sutton\\,(1992)}$ 非平稳特征翻转基准：全部 $6$ 维标准正态输入从相同初值 $\\alpha_{0,i}\\approx 0.08$ 起步，唯有 $x_1, x_2$ 的真实权重每 $20$ 步在 $+1$ 与 $-1$ 间翻转，其余 $x_3\\text{–}x_6$ 权重恒为零。",
            onEnter(sim, params) {
              Object.assign(sim, createBeat2Sim(params));
              sim.stepClock = 0;
              sim.userOverride = false;
            }
          },
          {
            short: "$\\mathrm{IDBD}$ 步长分化：活跃维抬升、噪声维归零",
            focus: "separate",
            duration: 7.2,
            caption: "聚焦左侧步长柱与分化曲线：活跃特征 $x_1, x_2$ 在每次翻转后经历连续同号追赶（$\\delta_t x_{t,i} h_{t,i} > 0$），步长自动抬升至 $0.25$ 以上；噪声特征 $x_3\\text{–}x_6$ 的随机梯度频繁反号，步长持续压缩趋近于零。",
            onEnter(sim, params) {
              sim.stepClock = 0;
              sim.userOverride = false;
              while (sim.t < 95) advanceBeat2Once(sim, params);
            }
          },
          {
            short: "对比 $\\mathrm{SGD}$ 折中困境与 $\\mathrm{Adam}$ 二阶矩滞后",
            focus: "compare",
            duration: 7.2,
            caption: "转向右侧实时均方预测误差：固定 $\\mathrm{SGD}$ 必须在慢追踪与高噪底间折中；$\\mathrm{Adam}$ 受高斯四阶矩项 $\\mathbb{E}[(\\delta_t x_{t,i})^2]=\\mathbb{E}[\\delta_t^2]+2e_i^2$ 影响，在翻转瞬间反而压低活跃维步长并滞后于突发切换，唯独 $\\mathrm{IDBD}$ 快速落回低谷。",
            onEnter(sim, params) {
              sim.stepClock = 0;
              sim.userOverride = false;
              while (sim.t < 175) advanceBeat2Once(sim, params);
            }
          },
          {
            short: "手动翻转目标特征并调节 $\\theta$ 与 $\\alpha_{\\mathrm{SGD}}$",
            focus: "free",
            duration: 6.8,
            caption: "自由实验模式：点击画布或控制栏中的「立即翻转目标特征」按钮制造突发突变，观察 $\\mathrm{IDBD}$ 借高活跃步长迅速恢复追踪，并拖动 $\\theta$ 与 $\\alpha_{\\mathrm{SGD}}$ 检验误差对比。",
            onEnter(sim) {
              sim.stepClock = 0;
              sim.userOverride = true;
            }
          }
        ],
        controls: [
          {
            id: "theta",
            type: "slider",
            label: "$\\mathrm{IDBD}$ 元步长 $\\theta$",
            min: 0.02, max: 0.16, step: 0.01, default: 0.10,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "sgdAlpha",
            type: "slider",
            label: "固定 $\\mathrm{SGD}$ 步长 $\\alpha$",
            min: 0.02, max: 0.16, step: 0.01, default: 0.06,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "flipNow",
            type: "button",
            label: "立即翻转目标特征",
            tone: "gold",
            onClick: (p, sim, h) => {
              if (sim) {
                sim.userOverride = true;
                advanceBeat2Once(sim, p, true);
                for (let k = 0; k < 3; k++) advanceBeat2Once(sim, p, false);
              }
              h.rerender();
            }
          },
          {
            id: "resetSim",
            type: "button",
            label: "重置仿真",
            onClick: (p, sim, h) => {
              if (sim) {
                Object.assign(sim, createBeat2Sim(p));
                sim.userOverride = true;
              }
              h.rerender();
            }
          }
        ],
        sim: {
          init(params) {
            return createBeat2Sim(params);
          },
          step(sim, dt, params) {
            if (!sim) return;
            const safeDt = Math.min(0.06, Math.max(0.001, dt));
            sim.stepClock += safeDt;
            sim.stepAcc += safeDt;
            // 平静流式节奏：约每 0.11s 推进 1 步，自然展示多次 20 步周期翻转
            const interval = 0.11;
            const maxAutoT = 260;
            while (sim.stepAcc >= interval && (sim.userOverride || sim.t < maxAutoT)) {
              sim.stepAcc -= interval;
              advanceBeat2Once(sim, params, false);
            }
          },
          onParamChange(sim, key, params) {
            if (!sim) return;
            if (key === "theta" || key === "sgdAlpha") {
              const curT = clampVal(sim.t, 60, 220);
              Object.assign(sim, createBeat2Sim(params));
              while (sim.t < curT) advanceBeat2Once(sim, params, false);
              sim.userOverride = true;
            }
          }
        },
        render(g, progress, params, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const isThumb = !!ctx.isThumbnail;
          let sim = ctx.sim;
          if (!sim || !sim.hist || isThumb) {
            sim = createBeat2Sim(params);
            while (sim.t < 200) advanceBeat2Once(sim, params, false);
          }
          const stepFocus = isThumb ? "free" : (ctx.stepFocus || "free");
          const hKey = ctx.hoverKey || null;

          const sgdAlpha = clampVal(params.sgdAlpha || 0.06, 0.02, 0.16);
          const avgAct = 0.5 * (sim.alphas[0] + sim.alphas[1]);
          const avgNoi = 0.25 * (sim.alphas[2] + sim.alphas[3] + sim.alphas[4] + sim.alphas[5]);
          const sepRatio = avgAct / Math.max(1e-4, avgNoi);

          const cnt = Math.max(1, sim.statCount);
          const avgErrI = sim.statCount > 0 ? sim.sumIdbd / cnt : sim.emaIdbd;
          const avgErrS = sim.statCount > 0 ? sim.sumSgd / cnt : sim.emaSgd;
          const avgErrA = sim.statCount > 0 ? sim.sumAdam / cnt : sim.emaAdam;

          const isSetup = stepFocus === "setup";
          const isSep = stepFocus === "separate";
          const isComp = stepFocus === "compare";
          const leftOp = isComp ? 0.52 : 1.0;
          const rightOp = (isSetup || isSep) ? 0.52 : 1.0;

          /* ---------- 左侧开放舞台：6 维学习步长分化柱 + 活跃/噪声步长分离轨迹 ---------- */
          const lg = S.el("g", { opacity: leftOp });
          g.appendChild(lg);

          S.richText(lg, {
            x: 56, y: 156, w: 506, h: 32,
            text: "六维特征翻转基准（$2$ 活跃翻转维 $+\\,4$ 无关噪声维）",
            fontSize: 17.6, weight: 800, color: P.navy
          });

          // 画布直接可点击「立即翻转目标特征」按钮
          const flipBtn = S.el("g");
          const justFlipped = (sim.t - sim.lastFlipT) <= 3;
          flipBtn.appendChild(S.el("rect", {
            x: 598, y: 156, width: 178, height: 30, rx: 15,
            fill: justFlipped ? P.gold : P.goldPale,
            stroke: P.gold, "stroke-width": 1.6
          }));
          S.richText(flipBtn, {
            x: 604, y: 162, w: 166, h: 20,
            text: "立即翻转目标特征", fontSize: 12.6, weight: 800,
            color: justFlipped ? P.white : P.gold, align: "center"
          });
          S.clickable(flipBtn, () => {
            sim.userOverride = true;
            advanceBeat2Once(sim, params, true);
            for (let k = 0; k < 3; k++) advanceBeat2Once(sim, params, false);
            if (ctx.rerender) ctx.rerender();
          });
          lg.appendChild(flipBtn);

          // 上部：6 维实时步长 α_{t,i} 柱状分化图 (x: 56..776, y: 198..500)
          const barHot = hKey === "idbd" || hKey === "exp" || isSep || isSetup;
          lg.appendChild(S.el("rect", {
            x: 56, y: 198, width: 720, height: 302, rx: 12,
            fill: P.white, stroke: barHot ? P.brand : "#CBD5E1",
            "stroke-opacity": barHot ? 0.80 : 0.9, "stroke-width": barHot ? 1.8 : 1.2
          }));

          const bx = 114, by = 258, bw = 636, bh = 198;
          const aMax = 0.44;
          const syBar = av => by + bh - (clampVal(av, 0, aMax) / aMax) * bh;

          // 分区底色：前 2 维活跃区 vs 后 4 维噪声区
          const slotW = bw / 6;
          const sepX = bx + slotW * 2;
          lg.appendChild(S.el("rect", { x: bx, y: by, width: slotW * 2, height: bh, fill: P.pale, opacity: 0.55 }));
          lg.appendChild(S.el("rect", { x: sepX, y: by, width: slotW * 4, height: bh, fill: "#F8FAFC", opacity: 0.80 }));
          lg.appendChild(S.el("line", { x1: sepX, y1: by - 10, x2: sepX, y2: by + bh, stroke: "#94A3B8", "stroke-width": 1.4, "stroke-dasharray": "5 4" }));

          S.richText(lg, {
            x: bx, y: 205, w: slotW * 2, h: 22,
            text: "活跃翻转特征（$w_i^\\star = \\pm 1$）", fontSize: 12.6, weight: 800, color: P.brand, align: "center"
          });
          S.richText(lg, {
            x: sepX, y: 205, w: slotW * 4, h: 22,
            text: "无关噪声特征（$w_j^\\star \\equiv 0$，步长自动衰减）", fontSize: 12.6, weight: 800, color: P.muted, align: "center"
          });

          // 水平网格与刻度
          [0, 0.1, 0.2, 0.3, 0.4].forEach(lv => {
            const yy = syBar(lv);
            lg.appendChild(S.el("line", {
              x1: bx, y1: yy, x2: bx + bw, y2: yy,
              stroke: lv === 0 ? P.slate : "#E2E8F0", "stroke-width": lv === 0 ? 1.5 : 1
            }));
            S.mathLabel(lg, { x: bx - 8, y: yy, tex: lv.toFixed(1), size: 11.4, color: P.subtle, anchor: "end", w: 38, h: 20 });
          });

          // 固定 SGD 步长参考横线
          const ySgd = syBar(sgdAlpha);
          lg.appendChild(S.el("line", {
            x1: bx, y1: ySgd, x2: bx + bw, y2: ySgd,
            stroke: P.red, "stroke-width": 1.8, "stroke-dasharray": "6 4"
          }));
          S.mathLabel(lg, {
            x: bx + bw - 4, y: ySgd - 12,
            tex: `\\alpha_{\\mathrm{SGD}} = ${sgdAlpha.toFixed(2)}`,
            size: 11.4, color: P.red, anchor: "end", w: 108, h: 18
          });

          // 绘制 6 根逐维学习步长柱
          for (let i = 0; i < 6; i++) {
            const isAct = i < 2;
            const col = i === 0 ? P.brand : (i === 1 ? P.teal : "#64748B");
            const val = sim.alphas[i];
            const barW = slotW * 0.46;
            const rx = bx + i * slotW + (slotW - barW) / 2;
            const yTop = syBar(val);
            const hBar = Math.max(3, by + bh - yTop);

            lg.appendChild(S.el("rect", {
              x: rx, y: yTop, width: barW, height: hBar, rx: 6,
              fill: col, "fill-opacity": isAct ? 0.34 : 0.20,
              stroke: col, "stroke-width": isAct ? 2.2 : 1.5
            }));
            // 顶部数值读数
            S.mathLabel(lg, {
              x: rx + barW / 2, y: Math.max(by + 12, yTop - 13),
              tex: val.toFixed(3), size: 11.4, color: col, w: 56, h: 18
            });
            // 底部特征标号
            S.mathLabel(lg, {
              x: rx + barW / 2, y: by + bh + 16,
              tex: `x_${i + 1}`, size: 12.8, color: isAct ? P.navy : P.muted, w: 36, h: 20
            });
            // 顶部实时目标权重符号指示胶囊（仅在 y=236 行）
            const wTxt = isAct ? (sim.wStar[i] > 0 ? "+1" : "-1") : "0";
            const wCol = isAct ? (sim.wStar[i] > 0 ? P.brand : P.gold) : P.subtle;
            const wBg = isAct ? (sim.wStar[i] > 0 ? P.pale : P.goldPale) : "#F1F5F9";
            mathPill(lg, S, {
              x: rx + barW / 2, y: 237, w: 54, h: 20, anchor: "middle",
              tex: `w^\\star\\!=${wTxt}`, color: wCol, bg: wBg, fontSize: 10.6, strokeOpacity: 0.4
            });
          }
          S.mathLabel(lg, { x: 82, y: 244, tex: "\\alpha_{t,i}", size: 12.4, color: P.slate, w: 46, h: 20 });

          // 下部：活跃维与噪声维平均步长演化曲线 (x: 56..776, y: 516..752)
          lg.appendChild(S.el("rect", {
            x: 56, y: 516, width: 720, height: 236, rx: 12,
            fill: P.white, stroke: isSep ? P.teal : "#CBD5E1",
            "stroke-width": isSep ? 1.8 : 1.2
          }));
          S.richText(lg, {
            x: 74, y: 525, w: 360, h: 22,
            text: "步长自动分化轨迹：活跃均值 $\\bar\\alpha_{1,2}$ vs 噪声均值 $\\bar\\alpha_{3\\text{–}6}$",
            fontSize: 13.0, weight: 700, color: P.navy
          });
          mathPill(lg, S, {
            x: 762, y: 536, w: 170, h: 24, anchor: "end",
            text: `分化比 $= ${sepRatio.toFixed(1)}\\times$`,
            color: P.brand, bg: P.pale, fontSize: 12.0
          });

          const tStart = sim.hist[0].t;
          const tEnd = Math.max(tStart + 60, sim.hist[sim.hist.length - 1].t);
          const aPx = 114, aPy = 560, aPw = 636, aPh = 148;
          const sxH = tv => aPx + ((clampVal(tv, tStart, tEnd) - tStart) / Math.max(1, tEnd - tStart)) * aPw;
          const syH = av => aPy + aPh - (clampVal(av, 0, aMax) / aMax) * aPh;

          [0, 0.2, 0.4].forEach(lv => {
            const yy = syH(lv);
            lg.appendChild(S.el("line", {
              x1: aPx, y1: yy, x2: aPx + aPw, y2: yy,
              stroke: lv === 0 ? P.slate : "#E2E8F0", "stroke-width": lv === 0 ? 1.5 : 1
            }));
            S.mathLabel(lg, { x: aPx - 8, y: yy, tex: lv.toFixed(1), size: 11.2, color: P.subtle, anchor: "end", w: 36, h: 18 });
          });

          // 绘制步长轨迹
          const dAct = sim.hist.map((pt, i) => `${i === 0 ? "M" : "L"} ${sxH(pt.t).toFixed(1)} ${syH(pt.aAct).toFixed(1)}`).join(" ");
          const dNoi = sim.hist.map((pt, i) => `${i === 0 ? "M" : "L"} ${sxH(pt.t).toFixed(1)} ${syH(pt.aNoi).toFixed(1)}`).join(" ");
          lg.appendChild(S.el("path", { d: dAct, fill: "none", stroke: P.brand, "stroke-width": 3.0 }));
          lg.appendChild(S.el("path", { d: dNoi, fill: "none", stroke: P.subtle, "stroke-width": 2.4, "stroke-dasharray": "6 4" }));
          const lastPt = sim.hist[sim.hist.length - 1];
          lg.appendChild(S.el("circle", { cx: sxH(lastPt.t), cy: syH(lastPt.aAct), r: 4.5, fill: P.brand, stroke: P.white, "stroke-width": 1.5 }));
          lg.appendChild(S.el("circle", { cx: sxH(lastPt.t), cy: syH(lastPt.aNoi), r: 4.0, fill: P.subtle, stroke: P.white, "stroke-width": 1.4 }));

          // 时间轴标签
          [tStart, Math.round((tStart + tEnd) / 2), tEnd].forEach(tv => {
            S.mathLabel(lg, { x: sxH(tv), y: aPy + aPh + 14, tex: String(tv), size: 11.2, color: P.subtle, w: 40, h: 18 });
          });
          S.richText(lg, { x: aPx + aPw / 2 - 70, y: 726, w: 140, h: 20, text: "在线步数 $t$", fontSize: 12.0, weight: 700, color: P.slate, align: "center" });

          /* ---------- 中间轻量分隔线 ---------- */
          g.appendChild(S.el("line", {
            x1: 791, y1: 160, x2: 791, y2: 752, stroke: "#E2E8F0", "stroke-width": 1.2
          }));

          /* ---------- 右侧开放舞台：实时平方预测误差曲线 + 三算法机理诊断卡 ---------- */
          const rg = S.el("g", { opacity: rightOp });
          g.appendChild(rg);

          S.richText(rg, {
            x: 808, y: 156, w: 460, h: 32,
            text: "实时平方预测误差对比（每 $20$ 步翻转目标符号）",
            fontSize: 17.6, weight: 800, color: P.navy
          });
          mathPill(rg, S, {
            x: 1548, y: 172, w: 206, h: 28, anchor: "end",
            text: `步数 $t = ${sim.t}$ · 翻转 $${sim.flips.length}$ 次`,
            color: P.teal, bg: P.tealPale, fontSize: 12.2
          });

          // 上部：实时平方误差曲线图 (x: 808..1548, y: 198..532)
          const errHot = hKey === "inner" || hKey === "adam" || isComp;
          rg.appendChild(S.el("rect", {
            x: 808, y: 198, width: 740, height: 334, rx: 12,
            fill: P.white, stroke: errHot ? P.brand : "#CBD5E1",
            "stroke-opacity": errHot ? 0.80 : 0.9, "stroke-width": errHot ? 1.8 : 1.2
          }));

          const ex = 870, ey = 246, ew = 650, eh = 236;
          const eMax = 4.6;
          const sxE = tv => ex + ((clampVal(tv, tStart, tEnd) - tStart) / Math.max(1, tEnd - tStart)) * ew;
          const syE = ev => ey + eh - (clampVal(ev, 0, eMax) / eMax) * eh;

          S.richText(rg, {
            x: 824, y: 208, w: 300, h: 22,
            text: "平滑平方预测误差 $\\mathbb{E}[(\\hat y_t - y_t^\\star)^2]$",
            fontSize: 13.4, weight: 700, color: P.navy
          });

          // 顶部右对齐图例
          const eLeg = [
            { x: 1180, col: P.brand, w: 3.2, dash: false, txt: "$\\mathrm{IDBD}$" },
            { x: 1296, col: P.red,   w: 2.4, dash: true,  txt: "固定 $\\mathrm{SGD}$" },
            { x: 1434, col: P.gold,  w: 2.6, dash: false, txt: "$\\mathrm{Adam}$" }
          ];
          eLeg.forEach(item => {
            rg.appendChild(S.el("line", {
              x1: item.x, y1: 218, x2: item.x + 22, y2: 218,
              stroke: item.col, "stroke-width": item.w, "stroke-dasharray": item.dash ? "5 3" : undefined
            }));
            S.richText(rg, { x: item.x + 26, y: 208, w: 86, h: 22, text: item.txt, fontSize: 12.2, weight: 700, color: item.col });
          });

          // 网格线
          [0, 1, 2, 3, 4].forEach(lv => {
            const yy = syE(lv);
            rg.appendChild(S.el("line", {
              x1: ex, y1: yy, x2: ex + ew, y2: yy,
              stroke: lv === 0 ? P.slate : "#E2E8F0", "stroke-width": lv === 0 ? 1.5 : 1
            }));
            S.mathLabel(rg, { x: ex - 8, y: yy, tex: lv.toFixed(1), size: 11.4, color: P.subtle, anchor: "end", w: 36, h: 20 });
          });

          // 竖直翻转标记线
          sim.flips.forEach(fl => {
            if (fl.t >= tStart && fl.t <= tEnd) {
              const fx = sxE(fl.t);
              rg.appendChild(S.el("line", {
                x1: fx, y1: ey, x2: fx, y2: ey + eh,
                stroke: fl.manual ? P.gold : "#FCA5A5",
                "stroke-width": fl.manual ? 2.0 : 1.2,
                "stroke-dasharray": "4 4"
              }));
            }
          });

          const dErrS = sim.hist.map((pt, i) => `${i === 0 ? "M" : "L"} ${sxE(pt.t).toFixed(1)} ${syE(pt.errS).toFixed(1)}`).join(" ");
          const dErrA = sim.hist.map((pt, i) => `${i === 0 ? "M" : "L"} ${sxE(pt.t).toFixed(1)} ${syE(pt.errA).toFixed(1)}`).join(" ");
          const dErrI = sim.hist.map((pt, i) => `${i === 0 ? "M" : "L"} ${sxE(pt.t).toFixed(1)} ${syE(pt.errI).toFixed(1)}`).join(" ");

          rg.appendChild(S.el("path", { d: dErrS, fill: "none", stroke: P.red,   "stroke-width": 2.4, "stroke-dasharray": "6 4" }));
          rg.appendChild(S.el("path", { d: dErrA, fill: "none", stroke: P.gold,  "stroke-width": 2.6 }));
          rg.appendChild(S.el("path", { d: dErrI, fill: "none", stroke: P.brand, "stroke-width": 3.4, "stroke-linecap": "round" }));

          rg.appendChild(S.el("circle", { cx: sxE(lastPt.t), cy: syE(lastPt.errS), r: 4.2, fill: P.red,   stroke: P.white, "stroke-width": 1.5 }));
          rg.appendChild(S.el("circle", { cx: sxE(lastPt.t), cy: syE(lastPt.errA), r: 4.4, fill: P.gold,  stroke: P.white, "stroke-width": 1.5 }));
          rg.appendChild(S.el("circle", { cx: sxE(lastPt.t), cy: syE(lastPt.errI), r: 5.0, fill: P.brand, stroke: P.white, "stroke-width": 1.8 }));

          [tStart, Math.round((tStart + tEnd) / 2), tEnd].forEach(tv => {
            S.mathLabel(rg, { x: sxE(tv), y: ey + eh + 15, tex: String(tv), size: 11.4, color: P.subtle, w: 40, h: 20 });
          });
          S.richText(rg, { x: ex + ew / 2 - 140, y: 504, w: 280, h: 20, text: "在线交互步数 $t$（虚竖线标示目标翻转）", fontSize: 12.2, weight: 700, color: P.slate, align: "center" });

          // 下部：三算法机理诊断对比卡 (x: 808..1548, y: 548..752)
          const diagCards = [
            {
              x: 808, title: "$\\mathrm{IDBD}$ 自适应分化", accent: P.brand, bg: P.pale,
              hot: isSep || isComp || hKey === "idbd",
              valTex: `\\mathrm{MSE} = ${avgErrI.toFixed(2)}`,
              desc: "活跃维拉升快追翻转，噪声维压低抑噪，双向最优"
            },
            {
              x: 1060, title: "固定步长 $\\mathrm{SGD}$", accent: P.red, bg: P.redPale,
              hot: isComp,
              valTex: `\\mathrm{MSE} = ${avgErrS.toFixed(2)}`,
              desc: "全维共享单一 $\\alpha$：小步长滞后，大步长放大噪声"
            },
            {
              x: 1312, title: "$\\mathrm{Adam}$ 矩归一化", accent: P.gold, bg: P.goldPale,
              hot: isComp || hKey === "adam",
              valTex: `\\mathrm{MSE} = ${avgErrA.toFixed(2)}`,
              desc: "二阶矩 $v_t$ 滞后突变且四阶矩项 $+2e_i^2$ 反压活跃维"
            }
          ];
          diagCards.forEach(cd => {
            rg.appendChild(S.el("rect", {
              x: cd.x, y: 548, width: 236, height: 204, rx: 12,
              fill: cd.bg, stroke: cd.accent,
              "stroke-opacity": cd.hot ? 0.92 : 0.38, "stroke-width": cd.hot ? 2.1 : 1.3
            }));
            S.richText(rg, {
              x: cd.x + 10, y: 562, w: 216, h: 26,
              text: cd.title, fontSize: 14.8, weight: 800, color: cd.accent, align: "center"
            });
            S.tex(rg, {
              x: cd.x + 12, y: 604, w: 212, h: 42,
              tex: cd.valTex, fontSize: 17.5, color: P.navy, align: "center",
              bg: P.white, border: cd.accent, rx: 8
            });
            S.richText(rg, {
              x: cd.x + 14, y: 662, w: 208, h: 76,
              text: cd.desc, fontSize: 12.6, weight: 600, color: P.slate, align: "center", lineHeight: 1.48
            });
          });

          /* ---------- 底部联动 KaTeX 公式条 (y: 772..832) ---------- */
          S.linkedEq(g, {
            x: 56, y: 772, w: 1492, h: 60, fontSize: 15.2, ctx,
            tokens: [
              { tex: "\\beta_{t+1,i} = \\beta_{t,i} + \\theta\\,\\delta_t x_{t,i} h_{t,i}", key: "idbd", color: P.brand, bg: P.pale, w: 306 },
              { text: "·", w: 22 },
              { tex: "\\alpha_{t+1,i} = e^{\\beta_{t+1,i}}", key: "exp", color: P.teal, bg: P.tealPale, w: 158 },
              { text: "·", w: 22 },
              { tex: "w_{t+1,i} = w_{t,i} + \\alpha_{t+1,i}\\delta_t x_{t,i}", key: "inner", color: P.navy, bg: "#F1F5F9", w: 282 },
              { text: "·", w: 22 },
              { tex: "\\mathbb{E}[(\\delta_t x_{t,i})^2\\mid \\mathbf{e}] = \\mathbb{E}[\\delta_t^2\\mid \\mathbf{e}] + 2e_i^2", key: "adam", color: P.gold, bg: P.goldPale, w: 356 }
            ]
          });
        }
      },

      /* ====================================================================
         节拍 3（证明）：免视界动态遗憾界与 K 步截断短视偏置证明
         ==================================================================== */
      {
        tag: "证明",
        shortTitle: "动态遗憾与短视偏置",
        title: "免视界动态遗憾界与 $K$ 步截断短视偏置证明",
        core: "倍增专家聚合达免视界界 $R_T\\le 7\\sqrt{3T+1}\\sqrt{1+2P_T}$；$K$ 步截断丢弃远期尾和诱发短视偏置",
        caption: "左侧可视化免视界动态遗憾上界随路径总变差 $P_T$ 的平方根律及三种非平稳渐近体制；右侧以各向异性带噪二次模型精确展示 $K$ 步截断反传如何丢弃远期负尾和并翻转元梯度符号。",
        steps: [
          {
            short: "免视界动态遗憾界随路径总变差 $P_T$ 平方根增长",
            focus: "regret",
            duration: 7.0,
            caption: "先看左上免视界动态遗憾上界 $R_T(\\{u_t\\}) \\le 7\\sqrt{3T+1}\\sqrt{1+2P_T}$：借助 $4^k$ 倍增重启阶段（$3\\,\\mathrm{start}(k)+1=4^k\\le 3T+1$）与几何步长专家指数加权，算法无需预知视界 $T$ 或漂移量 $P_T$ 即达最优平方根依赖。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              params.pt = 4;
              sim.dispPt = 4;
              params.ktrunc = 2;
              sim.dispK = 2;
              syncDockSlider(0, 4, "4");
              syncDockSlider(1, 2, "2");
            }
          },
          {
            short: "对比平稳 $O(\\sqrt{T})$、漂移 $O(T^{3/4})$ 与线性 $\\Theta(T)$",
            focus: "scaling",
            duration: 7.0,
            caption: "聚焦左下平均动态遗憾 $R_T/T$ 随视界 $T$ 的渐近分离：平稳目标 $P_T=0$ 按 $O(T^{-1/2})\\to 0$，亚线性漂移 $P_T=T^{1/2}$ 仍以 $O(T^{-1/4})\\to 0$ 实现无遗憾追踪，而线性剧烈漂移 $P_T=\\Theta(T)$ 则面临不可消除的常数下限。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              params.pt = 10;
              sim.dispPt = 10;
              syncDockSlider(0, 10, "10");
            }
          },
          {
            short: "$K$ 步截断丢弃远期负尾和，诱发短视符号反转",
            focus: "bias",
            duration: 7.2,
            caption: "转向右侧精确解析模型（教材定理 23.1）：真实全视界元梯度 $\\nabla_\\beta J_\\infty = -0.72$ 要求放大步长加速缓维消偏；但极短截断窗 $K=1\\text{–}5$ 仅保留前两步陡维噪声正项而丢弃后续全部负尾和，竟令 $\\nabla_\\beta J_K > 0$ 反号压低步长。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              params.ktrunc = 2;
              sim.dispK = 2;
              syncDockSlider(1, 2, "2");
            }
          },
          {
            short: "拖动 $P_T$ 与 $K$ 手柄自由检验界与偏置",
            focus: "free",
            duration: 6.8,
            caption: "自由验证模式：拖动左侧蓝色 $P_T$ 手柄在平稳、亚线性漂移与线性漂移间滑动，或拖动右侧金色 $K$ 手柄跨过符号翻转点 $K\\approx 6$，观察截断偏置 $\\mathrm{Bias}_K = O(\\gamma_{\\mathrm{meta}}^K)$ 随视界拉长呈几何衰减。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.dispPt = params.pt;
              sim.dispK = params.ktrunc;
            }
          }
        ],
        controls: [
          {
            id: "pt",
            type: "slider",
            label: "路径总变差 $P_T$",
            min: 0, max: 40, step: 1, default: 10,
            format: v => String(Math.round(v))
          },
          {
            id: "ktrunc",
            type: "slider",
            label: "截断步数 $K$",
            min: 1, max: 20, step: 1, default: 2,
            format: v => String(Math.round(v))
          },
          {
            id: "presetStat",
            type: "button",
            label: "平稳 $P_T=0$",
            tone: "teal",
            onClick: (p, sim, h) => {
              p.pt = 0;
              if (sim) { sim.dispPt = 0; sim.userOverride = true; }
              syncDockSlider(0, 0, "0");
              h.rerender();
            }
          },
          {
            id: "toggleK",
            type: "button",
            label: "切换 $K=2 / 16$",
            tone: "gold",
            onClick: (p, sim, h) => {
              const nxt = Math.round(p.ktrunc) <= 6 ? 16 : 2;
              p.ktrunc = nxt;
              if (sim) { sim.dispK = nxt; sim.userOverride = true; }
              syncDockSlider(1, nxt, String(nxt));
              h.rerender();
            }
          }
        ],
        sim: {
          init(params) {
            return {
              dispPt: params.pt,
              dispK: params.ktrunc,
              stepClock: 0,
              userOverride: false
            };
          },
          step(sim, dt, params, stepInfo) {
            if (!sim) return;
            const safeDt = Math.min(0.06, Math.max(0.001, dt));
            const focus = (stepInfo && stepInfo.stepFocus) || "free";
            sim.stepClock += safeDt;

            if (!sim.userOverride) {
              if (focus === "regret") {
                const u = clampVal((sim.stepClock - 0.5) / 5.4, 0, 1);
                const ease = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
                const tgt = 0 + 36 * ease;
                sim.dispPt = tgt;
                const snapped = Math.round(tgt);
                if (params.pt !== snapped) {
                  params.pt = snapped;
                  syncDockSlider(0, snapped, String(snapped));
                }
              } else if (focus === "bias") {
                const u = clampVal((sim.stepClock - 0.8) / 5.2, 0, 1);
                const ease = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
                const tgt = 1 + 17 * ease;
                sim.dispK = tgt;
                const snapped = clampVal(Math.round(tgt), 1, 20);
                if (params.ktrunc !== snapped) {
                  params.ktrunc = snapped;
                  syncDockSlider(1, snapped, String(snapped));
                }
              } else {
                sim.dispPt += (params.pt - sim.dispPt) * Math.min(1, safeDt * 7.0);
                sim.dispK += (params.ktrunc - sim.dispK) * Math.min(1, safeDt * 7.0);
              }
            } else {
              sim.dispPt += (params.pt - sim.dispPt) * Math.min(1, safeDt * 9.0);
              sim.dispK += (params.ktrunc - sim.dispK) * Math.min(1, safeDt * 9.0);
            }
          },
          onParamChange(sim, key, params) {
            if (!sim) return;
            sim.userOverride = true;
            if (key === "pt") sim.dispPt = params.pt;
            if (key === "ktrunc") sim.dispK = params.ktrunc;
          }
        },
        render(g, progress, params, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const isThumb = !!ctx.isThumbnail;
          const sim = ctx.sim || { dispPt: params.pt, dispK: params.ktrunc, stepClock: 3, userOverride: true };
          const stepFocus = isThumb ? "free" : (ctx.stepFocus || "free");
          const hKey = ctx.hoverKey || null;

          const ptVal = isThumb ? 10 : clampVal(sim.dispPt, 0, 40);
          const kVal = isThumb ? 2 : clampVal(Math.round(sim.dispK), 1, 20);
          const curRegret = dynamicRegretBound(B3_T_REF, ptVal);

          const gKCur = B3_SHB.gK[kVal - 1];
          const gInf = B3_SHB.gInf;
          const biasCur = gKCur - gInf;
          const isSignFlipped = gKCur > 0;

          const isRegretStep = stepFocus === "regret";
          const isScaleStep = stepFocus === "scaling";
          const isBiasStep = stepFocus === "bias";
          const leftOp = isBiasStep ? 0.50 : 1.0;
          const rightOp = (isRegretStep || isScaleStep) ? 0.50 : 1.0;

          /* ---------- 左侧开放舞台：免视界动态遗憾界（上：对 P_T；下：R_T/T 渐近体制） ---------- */
          const lg = S.el("g", { opacity: leftOp });
          g.appendChild(lg);

          S.richText(lg, {
            x: 56, y: 156, w: 500, h: 32,
            text: "免视界动态遗憾几何（$T = 100$，倍增阶段 $4^k$）",
            fontSize: 17.8, weight: 800, color: P.navy
          });
          mathPill(lg, S, {
            x: 790, y: 172, w: 224, h: 28, anchor: "end",
            tex: `R_{100} \\le ${curRegret.toFixed(0)}\\; (P_T=${ptVal.toFixed(0)})`,
            color: P.brand, bg: P.pale, fontSize: 12.2
          });

          // 上部：R_T <= 7 sqrt(3T+1) sqrt(1+2P_T) 随 P_T 变化曲线 (x: 56..790, y: 198..484)
          const regHot = hKey === "regret" || hKey === "path" || isRegretStep;
          lg.appendChild(S.el("rect", {
            x: 56, y: 198, width: 734, height: 286, rx: 12,
            fill: P.white, stroke: regHot ? P.brand : "#CBD5E1",
            "stroke-opacity": regHot ? 0.85 : 0.9, "stroke-width": regHot ? 1.8 : 1.2
          }));
          S.richText(lg, {
            x: 74, y: 207, w: 460, h: 22,
            text: "动态遗憾上界随比较序列路径长度 $P_T = \\sum_{t=2}^T \\|u_t - u_{t-1}\\|$ 变化",
            fontSize: 13.2, weight: 700, color: P.navy
          });

          const lx = 122, ly = 242, lw = 636, lh = 192;
          const yMaxR = 1200;
          const sxP = pv => lx + (clampVal(pv, 0, 40) / 40) * lw;
          const syR = rv => ly + lh - (clampVal(rv, 0, yMaxR) / yMaxR) * lh;

          // 网格
          [0, 300, 600, 900, 1200].forEach(lv => {
            const yy = syR(lv);
            lg.appendChild(S.el("line", {
              x1: lx, y1: yy, x2: lx + lw, y2: yy,
              stroke: lv === 0 ? P.slate : "#E2E8F0", "stroke-width": lv === 0 ? 1.5 : 1
            }));
            S.mathLabel(lg, { x: lx - 8, y: yy, tex: String(lv), size: 11.4, color: P.subtle, anchor: "end", w: 44, h: 18 });
          });
          [0, 10, 20, 30, 40].forEach(pv => {
            const xx = sxP(pv);
            lg.appendChild(S.el("line", {
              x1: xx, y1: ly, x2: xx, y2: ly + lh,
              stroke: pv === 0 ? P.slate : "#F1F5F9", "stroke-width": pv === 0 ? 1.5 : 1
            }));
            S.mathLabel(lg, { x: xx, y: ly + lh + 14, tex: String(pv), size: 11.4, color: P.subtle, w: 36, h: 18 });
          });
          S.richText(lg, { x: lx + lw / 2 - 110, y: 456, w: 220, h: 20, text: "路径总变差 $P_T \\in [0, 40]$", fontSize: 12.2, weight: 700, color: P.slate, align: "center" });

          // 三大体制里程碑竖虚线：P_T = 0 (平稳), P_T = √T = 10 (亚线性漂移), P_T = 0.4T = 40 (线性漂移)
          const marks = [
            { pv: 0,  col: P.teal,  lbl: "平稳\\;O(\\sqrt{T})", lxOff: 6, anchor: "start", yOff: 16 },
            { pv: 10, col: P.brand, lbl: "P_T=\\sqrt{T}\\;O(T^{3/4})", lxOff: 6, anchor: "start", yOff: 16 },
            { pv: 40, col: P.red,   lbl: "P_T=\\Theta(T)", lxOff: -6, anchor: "end", yOff: 16 }
          ];
          marks.forEach(mk => {
            const xx = sxP(mk.pv);
            lg.appendChild(S.el("line", {
              x1: xx, y1: ly, x2: xx, y2: ly + lh,
              stroke: mk.col, "stroke-width": 1.4, "stroke-dasharray": "5 4", opacity: 0.72
            }));
            S.mathLabel(lg, {
              x: xx + mk.lxOff, y: ly + mk.yOff,
              tex: mk.lbl, size: 11.2, color: mk.col, anchor: mk.anchor, w: 146, h: 20
            });
          });

          // 上界曲线 7 sqrt(301) sqrt(1 + 2 P_T)
          const ptsBound = [];
          for (let i = 0; i <= 80; i++) {
            const pv = (40 * i) / 80;
            ptsBound.push([sxP(pv), syR(dynamicRegretBound(B3_T_REF, pv))]);
          }
          const boundD = ptsBound.map((pt, i) => `${i === 0 ? "M" : "L"} ${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`).join(" ");
          const areaD = boundD + ` L ${sxP(40).toFixed(1)} ${syR(0).toFixed(1)} L ${sxP(0).toFixed(1)} ${syR(0).toFixed(1)} Z`;
          lg.appendChild(S.el("path", { d: areaD, fill: P.brandLight, "fill-opacity": 0.10 }));
          lg.appendChild(S.el("path", { d: boundD, fill: "none", stroke: P.brand, "stroke-width": 3.2 }));

          // 当前 P_T 竖线、读数浮窗与直接可拖动手柄
          const hxP = sxP(ptVal);
          const hyP = syR(curRegret);
          lg.appendChild(S.el("line", { x1: hxP, y1: hyP, x2: hxP, y2: ly + lh, stroke: P.brand, "stroke-width": 1.5, "stroke-dasharray": "4 3" }));

          const pBoxW = 198, pBoxH = 52;
          const pBoxX = clampVal(ptVal > 22 ? hxP - pBoxW - 18 : hxP + 18, lx + 12, lx + lw - pBoxW - 8);
          const pBoxY = clampVal(hyP + 16, ly + 34, ly + lh - pBoxH - 8);
          lg.appendChild(S.el("rect", {
            x: pBoxX, y: pBoxY, width: pBoxW, height: pBoxH, rx: 9,
            fill: "rgba(255,255,255,0.96)", stroke: P.brand, "stroke-width": 1.4,
            filter: "url(#rlm-shadow)"
          }));
          S.tex(lg, {
            x: pBoxX + 6, y: pBoxY + 4, w: pBoxW - 12, h: 22,
            tex: `P_T = ${ptVal.toFixed(0)},\\; R_{100} \\le ${curRegret.toFixed(1)}`,
            fontSize: 12.2, color: P.brand, align: "center"
          });
          S.tex(lg, {
            x: pBoxX + 6, y: pBoxY + 26, w: pBoxW - 12, h: 22,
            tex: `\\text{单步均值 } R_{100}/100 = ${(curRegret / 100).toFixed(2)}`,
            fontSize: 11.8, color: P.slate, align: "center"
          });

          S.draggable(lg, {
            id: "ch23-b3-pt",
            x: hxP, y: hyP, r: 11.5,
            color: P.brand,
            pulse: !isThumb && (stepFocus === "free" || isRegretStep),
            ctx,
            onDrag(svgX) {
              const frac = clampVal((svgX - lx) / lw, 0, 1);
              const snapped = Math.round(frac * 40);
              params.pt = snapped;
              sim.dispPt = snapped;
              sim.userOverride = true;
              syncDockSlider(0, snapped, String(snapped));
            }
          });

          // 下部：平均动态遗憾 R_T / T 随交互视界 T 的渐近标度分离 (x: 56..790, y: 500..752)
          lg.appendChild(S.el("rect", {
            x: 56, y: 500, width: 734, height: 252, rx: 12,
            fill: P.white, stroke: isScaleStep ? P.teal : "#CBD5E1",
            "stroke-width": isScaleStep ? 1.8 : 1.2
          }));
          S.richText(lg, {
            x: 74, y: 509, w: 380, h: 22,
            text: "单步平均遗憾 $R_T / T$ 随视界 $T$ 的三类渐近体制",
            fontSize: 13.4, weight: 700, color: P.navy
          });
          mathPill(lg, S, {
            x: 776, y: 520, w: 220, h: 24, anchor: "end",
            tex: "\\text{倍增阶段}\\;1,4,16,64\\,(4^k)",
            color: P.slate, bg: "#F1F5F9", fontSize: 11.4
          });

          const qx = 122, qy = 546, qw = 636, qh = 160;
          const tMinS = 10, tMaxS = 400, rMaxAvg = 15;
          const sxTs = tv => qx + ((clampVal(tv, tMinS, tMaxS) - tMinS) / (tMaxS - tMinS)) * qw;
          const syAvg = av => qy + qh - (clampVal(av, 0, rMaxAvg) / rMaxAvg) * qh;

          [0, 5, 10, 15].forEach(lv => {
            const yy = syAvg(lv);
            lg.appendChild(S.el("line", {
              x1: qx, y1: yy, x2: qx + qw, y2: yy,
              stroke: lv === 0 ? P.slate : "#E2E8F0", "stroke-width": lv === 0 ? 1.5 : 1
            }));
            S.mathLabel(lg, { x: qx - 8, y: yy, tex: String(lv), size: 11.2, color: P.subtle, anchor: "end", w: 36, h: 18 });
          });
          [10, 100, 200, 300, 400].forEach(tv => {
            const xx = sxTs(tv);
            lg.appendChild(S.el("line", {
              x1: xx, y1: qy, x2: xx, y2: qy + qh,
              stroke: tv === 10 ? P.slate : "#F1F5F9", "stroke-width": tv === 10 ? 1.5 : 1
            }));
            S.mathLabel(lg, { x: xx, y: qy + qh + 14, tex: String(tv), size: 11.2, color: P.subtle, w: 36, h: 18 });
          });

          const ptsStat = [], ptsDrift = [], ptsLin = [], ptsCurS = [];
          const alphaExp = ptVal <= 0.1 ? 0 : (ptVal <= 10 ? 0.5 * (ptVal / 10) : 0.5 + 0.5 * ((ptVal - 10) / 30));
          for (let i = 0; i <= 78; i++) {
            const tv = tMinS + ((tMaxS - tMinS) * i) / 78;
            ptsStat.push([sxTs(tv), syAvg(dynamicRegretBound(tv, 0) / tv)]);
            ptsDrift.push([sxTs(tv), syAvg(dynamicRegretBound(tv, Math.sqrt(tv)) / tv)]);
            ptsLin.push([sxTs(tv), syAvg(dynamicRegretBound(tv, 0.4 * tv) / tv)]);
            const ptScaled = ptVal * Math.pow(tv / B3_T_REF, Math.max(0, alphaExp));
            ptsCurS.push([sxTs(tv), syAvg(dynamicRegretBound(tv, ptScaled) / tv)]);
          }
          const mkP = arr => arr.map((pt, i) => `${i === 0 ? "M" : "L"} ${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`).join(" ");
          lg.appendChild(S.el("path", { d: mkP(ptsLin),   fill: "none", stroke: P.red,   "stroke-width": 2.3, "stroke-dasharray": "6 4" }));
          lg.appendChild(S.el("path", { d: mkP(ptsDrift), fill: "none", stroke: P.brand, "stroke-width": 2.4 }));
          lg.appendChild(S.el("path", { d: mkP(ptsStat),  fill: "none", stroke: P.teal,  "stroke-width": 2.5 }));
          lg.appendChild(S.el("path", { d: mkP(ptsCurS),  fill: "none", stroke: P.gold,  "stroke-width": 3.0, opacity: 0.92 }));

          // 曲线末端标签
          S.mathLabel(lg, { x: qx + qw - 6, y: syAvg(10.9) - 12, tex: "P_T=0.4T\\;(\\text{不归零})", size: 11.2, color: P.red, anchor: "end", w: 136, h: 18 });
          S.mathLabel(lg, { x: qx + qw - 6, y: syAvg(3.9) - 12, tex: "P_T=T^{1/2}\\;O(T^{-1/4})", size: 11.2, color: P.brand, anchor: "end", w: 146, h: 18 });
          S.mathLabel(lg, { x: qx + qw - 6, y: syAvg(0.6) - 10, tex: "P_T=0\\;O(T^{-1/2})\\to 0", size: 11.2, color: P.teal, anchor: "end", w: 148, h: 18 });
          S.richText(lg, { x: qx + qw / 2 - 120, y: 726, w: 240, h: 20, text: "交互视界 $T$（算法免预知 $T$ 与 $P_T$）", fontSize: 12.0, weight: 700, color: P.slate, align: "center" });

          /* ---------- 中间轻量分隔线 ---------- */
          g.appendChild(S.el("line", {
            x1: 806, y1: 160, x2: 806, y2: 752, stroke: "#E2E8F0", "stroke-width": 1.2
          }));

          /* ---------- 右侧开放舞台：K 步截断反传短视偏置（上：∇_β J_K vs ∇_β J_∞；下：逐阶贡献截断条） ---------- */
          const rg = S.el("g", { opacity: rightOp });
          g.appendChild(rg);

          S.richText(rg, {
            x: 822, y: 156, w: 468, h: 32,
            text: "$K$ 步截断反传（$\\mathrm{TBPTT}$）短视偏置证明",
            fontSize: 17.8, weight: 800, color: P.navy
          });
          mathPill(rg, S, {
            x: 1548, y: 172, w: 222, h: 28, anchor: "end",
            text: isSignFlipped ? `短视符号反转（$K=${kVal}$）` : `方向一致（$K=${kVal}$）`,
            color: isSignFlipped ? P.red : P.teal,
            bg: isSignFlipped ? P.redPale : P.tealPale,
            fontSize: 12.2
          });

          // 上部：∇_β J_K vs 真实 ∇_β J_∞ 曲线图 (x: 822..1548, y: 198..484)
          const biasHot = hKey === "bias" || isBiasStep;
          rg.appendChild(S.el("rect", {
            x: 822, y: 198, width: 726, height: 286, rx: 12,
            fill: P.white, stroke: biasHot ? (isSignFlipped ? P.red : P.gold) : "#CBD5E1",
            "stroke-opacity": biasHot ? 0.85 : 0.9, "stroke-width": biasHot ? 1.8 : 1.2
          }));
          S.richText(rg, {
            x: 840, y: 207, w: 490, h: 22,
            text: "截断元梯度 $\\nabla_\\beta J_K$ 对比全视界真梯度 $\\nabla_\\beta J_\\infty$（$\\gamma_{\\mathrm{meta}}=0.84$）",
            fontSize: 13.2, weight: 700, color: P.navy
          });

          const kx = 886, ky = 242, kw = 632, kh = 192;
          const gMin = -0.88, gMax = 0.24;
          const sxK = kv => kx + ((clampVal(kv, 1, 20) - 1) / 19) * kw;
          const syG = gv => ky + kh - ((clampVal(gv, gMin, gMax) - gMin) / (gMax - gMin)) * kh;
          const yZeroG = syG(0);
          const yInfG = syG(gInf);

          // 危险区：y > 0（截断元梯度为正，与真实负梯度反号）
          rg.appendChild(S.el("rect", {
            x: kx, y: ky, width: kw, height: Math.max(4, yZeroG - ky),
            fill: P.redPale, opacity: 0.78
          }));
          S.richText(rg, {
            x: kx + kw - 252, y: ky + 6, w: 244, h: 20,
            text: "短视符号反转区：$\\nabla_\\beta J_K > 0$（错压步长）",
            fontSize: 11.4, weight: 700, color: P.red, align: "right"
          });

          // 网格刻度
          [-0.8, -0.4, 0.0, 0.2].forEach(lv => {
            const yy = syG(lv);
            rg.appendChild(S.el("line", {
              x1: kx, y1: yy, x2: kx + kw, y2: yy,
              stroke: lv === 0 ? P.slate : "#E2E8F0", "stroke-width": lv === 0 ? 1.6 : 1
            }));
            S.mathLabel(rg, { x: kx - 8, y: yy, tex: fmtSigned(lv, 1), size: 11.4, color: P.subtle, anchor: "end", w: 46, h: 18 });
          });
          [1, 5, 10, 15, 20].forEach(kv => {
            const xx = sxK(kv);
            rg.appendChild(S.el("line", {
              x1: xx, y1: ky, x2: xx, y2: ky + kh,
              stroke: kv === 1 ? P.slate : "#F1F5F9", "stroke-width": kv === 1 ? 1.5 : 1
            }));
            S.mathLabel(rg, { x: xx, y: ky + kh + 14, tex: String(kv), size: 11.4, color: P.subtle, w: 32, h: 18 });
          });
          S.richText(rg, { x: kx + kw / 2 - 100, y: 456, w: 200, h: 20, text: "反传截断步数 $K \\in [1, 20]$", fontSize: 12.2, weight: 700, color: P.slate, align: "center" });

          // 真实无穷视界元梯度水平虚线 ∇_β J_∞
          rg.appendChild(S.el("line", {
            x1: kx, y1: yInfG, x2: kx + kw, y2: yInfG,
            stroke: P.teal, "stroke-width": 2.2, "stroke-dasharray": "7 5"
          }));
          S.mathLabel(rg, {
            x: kx + 8, y: yInfG - 13,
            tex: `\\nabla_\\beta J_\\infty = ${gInf.toFixed(2)}\\;(\\text{真梯度：应放大 }\\alpha)`,
            size: 11.6, color: P.teal, anchor: "start", w: 230, h: 20
          });

          // 截断元梯度曲线 ∇_β J_K
          const gKPath = B3_SHB.gK.map((val, idx) => `${idx === 0 ? "M" : "L"} ${sxK(idx + 1).toFixed(1)} ${syG(val).toFixed(1)}`).join(" ");
          rg.appendChild(S.el("path", { d: gKPath, fill: "none", stroke: P.gold, "stroke-width": 3.2 }));

          // 当前 K 处的偏差竖向括弧 Bias_K = ∇_β J_K - ∇_β J_∞
          const hxK = sxK(kVal);
          const hyK = syG(gKCur);
          rg.appendChild(S.el("line", {
            x1: hxK, y1: hyK, x2: hxK, y2: yInfG,
            stroke: isSignFlipped ? P.red : P.gold, "stroke-width": 2.6, "stroke-dasharray": "5 3"
          }));
          const kBoxW = 204, kBoxH = 52;
          const kBoxX = clampVal(kVal > 11 ? hxK - kBoxW - 18 : hxK + 18, kx + 10, kx + kw - kBoxW - 8);
          const kBoxY = clampVal((hyK + yInfG) / 2 - 26, ky + 32, ky + kh - kBoxH - 8);
          rg.appendChild(S.el("rect", {
            x: kBoxX, y: kBoxY, width: kBoxW, height: kBoxH, rx: 9,
            fill: "rgba(255,255,255,0.96)", stroke: isSignFlipped ? P.red : P.gold, "stroke-width": 1.4,
            filter: "url(#rlm-shadow)"
          }));
          S.tex(rg, {
            x: kBoxX + 6, y: kBoxY + 4, w: kBoxW - 12, h: 22,
            tex: `K=${kVal}:\\; \\nabla_\\beta J_K = ${fmtSigned(gKCur, 2)}`,
            fontSize: 12.2, color: isSignFlipped ? P.red : P.gold, align: "center"
          });
          S.tex(rg, {
            x: kBoxX + 6, y: kBoxY + 26, w: kBoxW - 12, h: 22,
            tex: `\\mathrm{Bias}_K = ${fmtSigned(biasCur, 2)}`,
            fontSize: 12.0, color: P.navy, align: "center"
          });

          S.draggable(rg, {
            id: "ch23-b3-k",
            x: hxK, y: hyK, r: 11.5,
            color: isSignFlipped ? P.red : P.gold,
            pulse: !isThumb && (stepFocus === "free" || isBiasStep),
            ctx,
            onDrag(svgX) {
              const frac = clampVal((svgX - kx) / kw, 0, 1);
              const snapped = clampVal(Math.round(1 + frac * 19), 1, 20);
              params.ktrunc = snapped;
              sim.dispK = snapped;
              sim.userOverride = true;
              syncDockSlider(1, snapped, String(snapped));
            }
          });

          // 下部：逐阶折扣贡献条 k = 1..20（直观展现截断丢弃的远期负尾和） (x: 822..1548, y: 500..752)
          rg.appendChild(S.el("rect", {
            x: 822, y: 500, width: 726, height: 252, rx: 12,
            fill: "#F8FAFC", stroke: isBiasStep ? P.gold : "#CBD5E1",
            "stroke-width": isBiasStep ? 1.8 : 1.2
          }));
          S.richText(rg, {
            x: 840, y: 509, w: 460, h: 22,
            text: "逐阶元梯度贡献 $\\gamma_{\\mathrm{meta}}^{k-1}\\nabla_\\beta\\ell_k$（截断线右侧被丢弃）",
            fontSize: 13.2, weight: 700, color: P.navy
          });
          mathPill(rg, S, {
            x: 1534, y: 520, w: 180, h: 24, anchor: "end",
            tex: "\\mathrm{Bias}_K = O(\\gamma_{\\mathrm{meta}}^K)",
            color: P.gold, bg: P.goldPale, fontSize: 11.8
          });

          const cx0 = 860, cy0 = 556, cw = 664, ch = 114;
          const cMin = -0.105, cMax = 0.115;
          const syC = cv => cy0 + ch - ((clampVal(cv, cMin, cMax) - cMin) / (cMax - cMin)) * ch;
          const yZeroC = syC(0);
          rg.appendChild(S.el("line", { x1: cx0, y1: yZeroC, x2: cx0 + cw, y2: yZeroC, stroke: P.slate, "stroke-width": 1.4 }));

          const barSlot = cw / 20;
          B3_SHB.contribs.forEach((val, idx) => {
            const stepNum = idx + 1;
            const kept = stepNum <= kVal;
            const col = val >= 0 ? P.red : P.teal;
            const bxC = cx0 + idx * barSlot + 4;
            const bwC = barSlot - 8;
            const yVal = syC(val);
            const rY = Math.min(yVal, yZeroC);
            const rH = Math.max(2, Math.abs(yVal - yZeroC));

            rg.appendChild(S.el("rect", {
              x: bxC, y: rY, width: bwC, height: rH, rx: 3,
              fill: col, "fill-opacity": kept ? 0.55 : 0.12,
              stroke: col, "stroke-opacity": kept ? 0.95 : 0.35,
              "stroke-width": kept ? 1.5 : 1.0,
              "stroke-dasharray": kept ? undefined : "3 2"
            }));
            if (stepNum === 1 || stepNum % 5 === 0) {
              S.mathLabel(rg, { x: bxC + bwC / 2, y: cy0 + ch + 13, tex: String(stepNum), size: 10.8, color: P.subtle, w: 26, h: 16 });
            }
          });

          // 截断红虚线位于 k = K 右沿
          const cutX = cx0 + kVal * barSlot;
          rg.appendChild(S.el("line", {
            x1: cutX, y1: cy0 - 4, x2: cutX, y2: cy0 + ch + 4,
            stroke: P.red, "stroke-width": 2.4, "stroke-dasharray": "5 3"
          }));
          S.mathLabel(rg, {
            x: clampVal(cutX, cx0 + 48, cx0 + cw - 52), y: cy0 - 12,
            tex: `\\text{截断}\\;K=${kVal}`, size: 11.2, color: P.red, w: 94, h: 20,
            bg: "rgba(255,255,255,0.95)", border: P.red, rx: 5
          });

          // 底部机制说明条
          S.richText(rg, {
            x: 840, y: 700, w: 690, h: 44,
            text: isSignFlipped
              ? "当前 $K$ 过短：截断和只看见前 $2$ 步陡维噪声正项（红柱），丢失后续缓维减偏负尾和（青柱），令更新 $-\\nabla_\\beta J_K$ 反向压低步长。"
              : "拉长截断窗 $K$ 后：纳入足够多的缓维远期减偏负项（青柱），截断梯度符号恢复正确，并随 $O(\\gamma_{\\mathrm{meta}}^K)$ 逼近全视界真梯度。",
            fontSize: 12.6, weight: 600, color: isSignFlipped ? P.red : P.teal, lineHeight: 1.4
          });

          /* ---------- 底部联动 KaTeX 公式条 (y: 772..832) ---------- */
          S.linkedEq(g, {
            x: 56, y: 772, w: 1492, h: 60, fontSize: 15.0, ctx,
            tokens: [
              { tex: "R_T(\\{u_t\\}) \\le 7\\sqrt{3T+1}\\sqrt{1+2P_T}", key: "regret", color: P.brand, bg: P.pale, w: 344 },
              { text: "·", w: 22 },
              { tex: "P_T = \\sum_{t=2}^T \\|u_t - u_{t-1}\\|", key: "path", color: P.teal, bg: P.tealPale, w: 238 },
              { text: "·", w: 22 },
              { tex: "\\mathrm{Bias}_K = \\nabla_\\beta J_K - \\nabla_\\beta J_\\infty = -\\sum_{k>K}\\gamma_{\\mathrm{meta}}^{k-1}\\nabla_\\beta\\ell_k", key: "bias", color: P.gold, bg: P.goldPale, w: 468 }
            ]
          });
        }
      },

      /* ====================================================================
         节拍 4（自测）：第 23 章随堂数学自测（完整离线 KaTeX 排版）
         ==================================================================== */
      {
        tag: "自测",
        shortTitle: "随堂数学自测",
        title: "第 23 章随堂数学自测：$\\mathrm{IDBD}$、动态遗憾与短视偏置",
        core: "检验 $\\mathrm{IDBD}$ 符号相关性直觉、$K$ 步截断短视偏置根源及免视界动态遗憾精确计算",
        caption: "完成本组 $3$ 道随堂数学自测题，巩固在线元步长符号相关性、$K$ 步截断反传短视偏置与免视界动态遗憾上界计算。",
        duration: 4,
        render(g, progress, params, S) {
          const P = S.P;
          const cols = [
            {
              x: 56, title: "一、$\\mathrm{IDBD}$ 逐坐标在线元步长", accent: P.brand, bg: P.pale,
              lines: [
                "对数步长：$\\alpha_{t,i} = e^{\\beta_{t,i}} > 0$，保证正值与乘性放缩",
                "元更新规则：$\\beta_{t+1,i} = \\beta_{t,i} + \\theta\\,\\delta_t x_{t,i} h_{t,i}$",
                "连续同号（$g_t h_t > 0$）抬升步长，过冲反号（$g_t h_t < 0$）收缩步长"
              ]
            },
            {
              x: 558, title: "二、特征翻转追踪与 $\\mathrm{Adam}$ 失配", accent: P.teal, bg: P.tealPale,
              lines: [
                "活跃翻转维经同号相关性拉高 $\\alpha_{t,i}$，无关噪声维自动压近零",
                "高斯四阶矩恒等式：$\\mathbb{E}[(\\delta_t x_{t,i})^2\\mid \\mathbf{e}] = \\mathbb{E}[\\delta_t^2\\mid \\mathbf{e}] + 2e_i^2$",
                "$\\mathrm{Adam}$ 二阶矩 $v_t$ 既滞后突发翻转，又在翻转瞬间反压活跃维步长"
              ]
            },
            {
              x: 1060, title: "三、免视界动态遗憾与短视偏置", accent: P.gold, bg: P.goldPale,
              lines: [
                "免视界界：$R_T(\\{u_t\\}) \\le 7\\sqrt{3T+1}\\sqrt{1+2P_T}$（$4^k$ 倍增重启）",
                "平稳 $P_T=0$ 达 $O(\\sqrt{T})$，亚线性漂移 $P_T=T^{1/2}$ 达 $O(T^{3/4})$",
                "$K$ 步截断丢弃远期尾和，产生 $\\mathrm{Bias}_K = O(\\gamma_{\\mathrm{meta}}^K)$ 短视偏置"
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
              text: c.title, fontSize: 18.6, weight: 800, color: P.navy
            });
            c.lines.forEach((ln, li) => {
              S.richText(g, {
                x: c.x + 24, y: 254 + li * 82, w: 436, h: 68,
                text: ln, fontSize: 15.4, weight: 600, color: P.ink, lineHeight: 1.46
              });
            });
          });
        },
        questions: [
          {
            type: "choice",
            prompt: "1. 在 $\\mathrm{IDBD}$ 更新规则 $\\beta_{t+1,i} = \\beta_{t,i} + \\theta\\,\\delta_t x_{t,i} h_{t,i}$（$\\alpha_{t,i}=e^{\\beta_{t,i}}$）中，若某活跃特征在目标突变后连续多步满足 $g_{t,i}\\cdot h_{t,i} = \\delta_t x_{t,i} h_{t,i} > 0$，其几何含义与调节方向是什么？",
            options: [
              "说明当前步长过大引发跨谷底过冲振荡，应减小 $\\beta_{t,i}$ 并收缩 $\\alpha_{t,i}$",
              "说明当前步长偏小、连续多步朝同一方向追赶目标仍未到达，应增大 $\\beta_{t,i}$ 并指数放大 $\\alpha_{t,i}$",
              "说明该特征是纯噪声无关维，应立即将其步长固定为常数 $1/t$",
              "说明梯度二阶矩 $v_{t,i}$ 归零，必须切换为固定步长 $\\mathrm{SGD}$"
            ],
            answer: 1,
            explain: "历史迹 $h_{t,i}$ 累积近期位移方向。当新一步修正方向 $g_{t,i}=\\delta_t x_{t,i}$ 与 $h_{t,i}$ 持续同号时，表明步子偏小、多次迭代仍沿同一方向追赶，因此正乘积 $\\delta_t x_{t,i} h_{t,i} > 0$ 抬升 $\\beta_{t,i}$ 并指数级放大 $\\alpha_{t,i}$；反之过冲反号则收缩步长。"
          },
          {
            type: "choice",
            prompt: "2. 在在线双层元学习中采用 $K$ 步截断反传（$\\mathrm{TBPTT}$）估计折扣长视界元梯度 $\\nabla_\\beta J_\\infty$ 时，为何极短的截断窗 $K$（例如 $K=1, 2$）容易诱发短视偏置甚至令元梯度反号？",
            options: [
              "因为截断丢弃了第 $K$ 步之后的远期折扣梯度尾和 $-\\sum_{k=K+1}^{\\infty}\\gamma_{\\mathrm{meta}}^{k-1}\\nabla_\\beta\\ell_k$，在各向异性带噪目标上只看见前 $K$ 步的陡维噪声项而忽略缓维长期减偏收益",
              "因为 $K$ 步截断会强制将所有有效步长 $\\alpha_t = e^{\\beta_t}$ 设为负值",
              "因为 $K$ 步截断自动把外层元步长 $\\theta$ 放大为无穷大",
              "因为只有当 $P_T = 0$ 时才存在 $K$ 步截断反传"
            ],
            answer: 0,
            explain: "由教材定理 23.1，截断偏置精确等于被丢弃远期尾和的负值 $\\mathrm{Bias}_K = -\\sum_{k>K}\\gamma_{\\mathrm{meta}}^{k-1}\\nabla_\\beta\\ell_k = O(\\gamma_{\\mathrm{meta}}^K)$。当 $K$ 过小时，陡维短期噪声正导数盖过尚未显现的缓维远期减偏负项，使截断梯度偏向贪婪压低步长，甚至与全视界真梯度完全反号。"
          },
          {
            type: "number",
            prompt: "3. 在免视界动态遗憾上界 $R_T(\\{u_t\\}) \\le 7\\sqrt{3T+1}\\sqrt{1+2P_T}$ 中，设交互视界 $T = 33$ 且比较序列路径总变差 $P_T = \\sum_{t=2}^T \\|u_t - u_{t-1}\\| = 4$，请计算右侧上界的精确数值。",
            answer: 210,
            tol: 1,
            explain: "代入 $T = 33$ 得 $\\sqrt{3\\times 33 + 1} = \\sqrt{100} = 10$；代入 $P_T = 4$ 得 $\\sqrt{1 + 2\\times 4} = \\sqrt{9} = 3$；因此动态遗憾上界为 $7 \\times 10 \\times 3 = 210$。"
          }
        ]
      }
    ]
  });
})();
