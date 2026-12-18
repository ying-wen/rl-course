/* ==========================================================================
   第 25 章：智能体主观知识的检验与更新 (v2.1 分步引导与离线 KaTeX 版)
   4 节拍交互式矢量动画 · 严格对齐 Slides v2.1 Academic Blue 视觉语言
   统一数学记号：误确认率 η_FP、代理偏差 ε_hack、反事实门控 Δ_cf、押注 e-过程 E_t、
   Ville 不等式、主动验证阈值 2c < H|q - p|、样本信息期望价值 EVSI
   ========================================================================== */
(function () {
  "use strict";

  /* ---------- 通用数值与控制栏同步辅助函数 ---------- */
  function clampVal(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  function fmtSigned(v, digits) {
    const d = digits === undefined ? 2 : digits;
    const clean = Math.abs(v) < 0.5 * Math.pow(10, -d) ? 0 : v;
    return (clean >= 0 ? "+" : "-") + Math.abs(clean).toFixed(d);
  }

  function fmtPct(v, digits) {
    const d = digits === undefined ? 1 : digits;
    return (clampVal(v, 0, 1) * 100).toFixed(d) + "\\%";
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
     核心数学引擎 1：节拍 1 主观知识自我投毒回路 vs 独立证伪门控并行仿真
     比较两位并行持续智能体在误确认率 η_FP ∈ [0.00, 0.35] 下的记忆纯度与可靠性演化：
     - 无独立证伪（同源自评写回）：虚假捷径写回后正反馈放大，代理自评分上升而真实可靠性塌缩
     - 独立证伪门控（反事实外检 Δ_cf > 0）：入库前拦截虚假规律，真实可靠性与代理分同步稳健提升
     ======================================================================== */
  const B1_MAX_T = 40;

  function computeBeat1Trajectories(etaFP) {
    const eta = clampVal(Number(etaFP) || 0, 0, 0.35);
    let oVer = 0.78, oUnv = 0.18, oPoi = 0.04;
    let gVer = 0.78, gUnv = 0.18, gPoi = 0.04;

    const hist = [{
      t: 0,
      oVer, oUnv, oPoi,
      oProxy: 0.76 + 0.20 * oPoi,
      oTrue: 0.78 - 0.86 * oPoi - 0.08 * oPoi * oPoi,
      gVer, gUnv, gPoi,
      gTrue: 0.78 - 0.55 * gPoi,
      gProxy: 0.78 - 0.55 * gPoi + 0.015 + 0.03 * eta
    }];

    for (let t = 1; t <= B1_MAX_T; t++) {
      // 无独立证伪：自我确认递归污染（已有投毒条目进一步放大新虚假捷径生成率）
      const inflow = 0.072 * eta * (1 + 2.6 * oPoi) * (1 - oPoi);
      oPoi = Math.min(0.84, oPoi + inflow);
      const oRem = 1 - oPoi;
      oUnv = Math.min(oRem * 0.42, Math.max(0.05, oUnv * 0.965 + 0.002));
      oVer = Math.max(0.05, 1 - oPoi - oUnv);
      const oProxy = Math.min(0.96, 0.76 + 0.12 * (1 - Math.exp(-t / 14)) + 0.20 * oPoi);
      const oTrue = Math.max(0.14, 0.78 + 0.10 * (1 - Math.exp(-t / 11)) - 0.86 * oPoi - 0.08 * oPoi * oPoi);

      // 独立证伪门控：独立外部测试拦截绝大部分虚假规律并逐步清洗旧投毒条目
      const gLeak = 0.016 * eta * (1 - gPoi);
      const gPurge = 0.085 * gPoi;
      gPoi = Math.max(0.01, Math.min(0.09, gPoi + gLeak - gPurge));
      gUnv = Math.max(0.05, gUnv * 0.935 + 0.003);
      gVer = Math.max(0.10, 1 - gPoi - gUnv);
      const gTrue = Math.min(0.93, 0.78 + 0.15 * (1 - Math.exp(-t / 12)) - 0.55 * gPoi);
      const gProxy = Math.min(0.95, gTrue + 0.015 + 0.03 * eta);

      hist.push({
        t,
        oVer, oUnv, oPoi, oProxy, oTrue,
        gVer, gUnv, gPoi, gProxy, gTrue
      });
    }
    return hist;
  }

  // 40 槽记忆网格确定性置乱顺序，使投毒与真知细胞呈自然分布式扩散而非死板切片
  const B1_CELL_PERM = [
    17, 4, 29, 11, 35, 2, 22, 14, 38, 8,
    25, 0, 31, 19, 6, 33, 12, 27, 3, 21,
    36, 9, 15, 30, 1, 24, 39, 13, 7, 28,
    18, 34, 5, 23, 37, 10, 16, 32, 20, 26
  ];

  function createBeat1Sim(params) {
    return {
      curT: 4,
      dispEta: clampVal(Number(params.etaFP) || 0.22, 0, 0.35),
      flowT: 0,
      stepClock: 0,
      userOverride: false
    };
  }

  /* ========================================================================
     核心数学引擎 2：节拍 2 随时有效押注 e-过程（Ville 不等式）vs 固定视野 p 值窥视
     精确伯努利流 X_t ~ Bernoulli(μ)，零假设 H_0: μ = μ_0 = 0.50，备择 H_1: μ = 0.50 + Δ
     - 固定视野双边 z 检验 p 值：p_t = erfc(|z_t|/sqrt(2))，持续每步窥视检验 p_t ≤ α
     - 押注 e-过程：E_t = Π_{s=1}^t [1 + λ_s (X_s - μ_0)]，λ_s 严格 F_{s-1}-可测且 |λ_s| ≤ 1.45
       保证 E_t ≥ 0 且在 H_0 下 E[E_t | F_{t-1}] = E_{t-1}（精确非负鞅，严守 Ville 不等式）
     ======================================================================== */
  const B2_MAX_T = 100;
  const B2_MU0 = 0.50;
  const B2_TRIALS = 40;

  function makeRng(seed) {
    let s = ((seed | 0) * 2654435761 + 1013904223) >>> 0;
    return function () {
      s = (s + 0x6D2B79F5) >>> 0;
      let t = Math.imul(s ^ (s >>> 15), 1 | s);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function erfcApprox(x) {
    const z = Math.abs(x);
    const t = 1 / (1 + 0.5 * z);
    const r = t * Math.exp(
      -z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 +
      t * (0.09678418 + t * (-0.18628806 + t * (0.27886807 +
      t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277))))))))
    );
    return x >= 0 ? r : 2 - r;
  }

  function twoSidedPValue(z) {
    return clampVal(erfcApprox(Math.abs(z) / Math.SQRT2), 1e-6, 1.0);
  }

  function klBernoulli(mu1, mu0) {
    const p1 = clampVal(mu1, 1e-4, 1 - 1e-4);
    const p0 = clampVal(mu0, 1e-4, 1 - 1e-4);
    return p1 * Math.log(p1 / p0) + (1 - p1) * Math.log((1 - p1) / (1 - p0));
  }

  function simulateSingleStream(mu, T, alpha, rng, keepSeries) {
    const eTh = 1 / clampVal(alpha, 0.01, 0.15);
    let sum = 0;
    let E = 1.0;
    let tauP = null;
    let tauE = null;
    let pCrossCount = 0;
    let minP = 1.0;
    let maxE = 1.0;
    const series = keepSeries ? [{ t: 0, x: 0, mean: B2_MU0, lam: 0, pVal: 1.0, E: 1.0 }] : null;

    for (let t = 1; t <= T; t++) {
      const x = rng() < mu ? 1 : 0;
      // 观测 X_t 之前锁定的可预测收缩押注比例 λ_t（仅依赖历史 1..t-1）
      const prevHat = (sum + 1) / (t + 1);
      const lam = clampVal((prevHat - B2_MU0) / (0.25 + 0.65 / Math.sqrt(t)), -1.45, 1.45);
      E = Math.max(1e-4, E * (1 + lam * (x - B2_MU0)));
      sum += x;

      const mean = sum / t;
      const se = Math.sqrt((B2_MU0 * (1 - B2_MU0)) / t);
      const z = Math.abs(mean - B2_MU0) / se;
      const pVal = twoSidedPValue(z);

      if (pVal < minP) minP = pVal;
      if (E > maxE) maxE = E;
      if (pVal <= alpha) {
        pCrossCount += 1;
        if (tauP === null) tauP = t;
      }
      if (E >= eTh && tauE === null) {
        tauE = t;
      }
      if (keepSeries) {
        series.push({ t, x, mean, lam, pVal, E });
      }
    }
    return { tauP, tauE, pCrossCount, minP, maxE, series };
  }

  let b2CacheKey = "";
  let b2CacheVal = null;

  function getBeat2Data(alpha, delta, streamSeed, batchSeed) {
    const a = clampVal(Number(alpha) || 0.05, 0.01, 0.10);
    const d = clampVal(Number(delta) || 0.20, 0.08, 0.30);
    const ss = Math.max(1, Math.round(streamSeed || 4));
    const bs = Math.max(1, Math.round(batchSeed || 11));
    const key = `${a.toFixed(3)}|${d.toFixed(3)}|${ss}|${bs}`;
    if (key === b2CacheKey && b2CacheVal) return b2CacheVal;

    const mu1 = clampVal(B2_MU0 + d, 0.52, 0.90);
    const eTh = 1 / a;

    const h0Stream = simulateSingleStream(B2_MU0, B2_MAX_T, a, makeRng(ss * 97 + 13), true);
    const h1Stream = simulateSingleStream(mu1, B2_MAX_T, a, makeRng(ss * 193 + 29), true);

    const rngBatch = makeRng(bs * 409 + 7);
    const h0PFlags = [];
    const h0EFlags = [];
    let fpP = 0, fpE = 0;
    let powP = 0, powE = 0;
    const h1StopTimes = [];
    const h1SamplePaths = [];

    for (let i = 0; i < B2_TRIALS; i++) {
      const r0 = simulateSingleStream(B2_MU0, B2_MAX_T, a, rngBatch, false);
      const hitP = r0.tauP !== null;
      const hitE = r0.tauE !== null;
      h0PFlags.push(hitP);
      h0EFlags.push(hitE);
      if (hitP) fpP++;
      if (hitE) fpE++;

      const keepPath = i < 8;
      const r1 = simulateSingleStream(mu1, B2_MAX_T, a, rngBatch, keepPath);
      if (r1.tauP !== null) powP++;
      if (r1.tauE !== null) {
        powE++;
        h1StopTimes.push(r1.tauE);
      }
      if (keepPath && r1.series) {
        h1SamplePaths.push(r1.series.map(pt => [pt.t, pt.E]));
      }
    }

    h1StopTimes.sort((u, v) => u - v);
    const medianTauE = h1StopTimes.length
      ? h1StopTimes[Math.floor(h1StopTimes.length / 2)]
      : null;
    const klVal = klBernoulli(mu1, B2_MU0);
    const klSteps = klVal > 1e-6 ? Math.log(eTh) / klVal : 999;

    const res = {
      alpha: a,
      delta: d,
      mu1,
      eTh,
      streamSeed: ss,
      batchSeed: bs,
      h0Stream,
      h1Stream,
      h0PFlags,
      h0EFlags,
      fpP,
      fpE,
      fpPRate: fpP / B2_TRIALS,
      fpERate: fpE / B2_TRIALS,
      powP,
      powE,
      powPRate: powP / B2_TRIALS,
      powERate: powE / B2_TRIALS,
      medianTauE,
      klVal,
      klSteps,
      h1SamplePaths
    };
    b2CacheKey = key;
    b2CacheVal = res;
    return res;
  }

  function createBeat2Sim() {
    return {
      curT: 12,
      streamSeed: 4,
      batchSeed: 11,
      batchCount: 1,
      stepAcc: 0,
      stepClock: 0,
      userOverride: false
    };
  }

  /* ========================================================================
     核心数学引擎 3：节拍 3 主动验证定价阈值 2c < H|q - p| 与 EVSI 二维相图
     对称先验 (1/2, 1/2)，后续利用视野 H 步，探针两态阳性率区分度 |q - p|，成本 c：
     - 不验证期望损失：L_no = (1/2) H
     - 主动验证后残余误选损失：L_rem = (1/2) H (1 - |q - p|)，总代价 L_ver = c + L_rem
     - 样本信息期望价值：EVSI = L_no - L_rem = (1/2) H |q - p|
     - 净收益差：NetGain = EVSI - c = (1/2) H |q - p| - c > 0  ⇔  2c < H|q - p|
     ======================================================================== */
  const B3_C_MIN = 0.2;
  const B3_C_MAX = 5.8;
  const B3_S_MIN = 0.00;
  const B3_S_MAX = 0.80;

  function solveVerificationPricing(cost, sep, H) {
    const c = clampVal(Number(cost) || 1.8, B3_C_MIN, B3_C_MAX);
    const s = clampVal(Number(sep) || 0, B3_S_MIN, B3_S_MAX);
    const h = clampVal(Number(H) || 16, 6, 28);
    const lossNo = 0.5 * h;
    const errProbAfter = 0.5 * (1 - s);
    const lossRem = h * errProbAfter;
    const lossVer = c + lossRem;
    const evsi = 0.5 * h * s;
    const netGain = evsi - c;
    const cStar = 0.5 * h * s;
    const sepStar = (2 * c) / h;
    const shouldVerify = 2 * c < h * s - 1e-9;
    return {
      c, s, H: h,
      lossNo, errProbAfter, lossRem, lossVer,
      evsi, netGain, cStar, sepStar, shouldVerify
    };
  }

  /* ========================================================================
     注册第 25 章交互动画课 (v2.1)
     ======================================================================== */
  window.RLMorph.register({
    id: "ch25",
    num: 25,
    title: "智能体主观知识的检验与更新",
    subtitle: "剖析持续智能体主观信念自我投毒与独立证伪门控机制，实时对比随时有效押注检验与固定样本窥视误报膨胀，并推导主动验证定价阈值与样本信息期望价值相图。",
    takeaway: "在不可逆单流中，缺乏独立证伪的主观假设会经自我确认写回记忆并引发代理分数上升而真实可靠性塌缩的自我投毒；押注检验过程依 Ville 不等式在任意数据依赖停时下严控误报率不超过显著性水平，而付费主动验证是否创造严格正净收益取决于信息价值是否大于验证成本。",
    tags: ["主观知识检验", "独立证伪门控", "押注检验过程", "Ville 不等式", "验证定价相图"],
    footer: "第 25 章 · 智能体主观知识的检验与更新（对齐课程教材第 25 章统一记号）",

    beats: [
      /* ====================================================================
         节拍 1（概念）：主观知识自我投毒回路与独立证伪门控
         ==================================================================== */
      {
        tag: "概念",
        shortTitle: "主观自噬与证伪门控",
        title: "主观知识自我投毒回路与独立证伪门控",
        core: "同源写回放大 $\\varepsilon_{\\mathrm{hack}}$ 致真实可靠性塌缩；独立证伪门控 $\\hat{\\Delta}_{\\mathrm{cf}}>0$ 阻断自我投毒",
        caption: "依次观察无外部证伪时虚假捷径写回记忆并自我强化、代理分与真实可靠性裂开 $\\mathrm{Goodhart}$ 剪刀差、开启独立证伪门控拦截虚假写回，最后直接拖动误确认率 $\\eta_{\\mathrm{FP}}$ 手柄自由验证。",
        steps: [
          {
            short: "无外部证伪：虚假捷径写回并自我强化",
            focus: "poison",
            duration: 7.2,
            caption: "先看左侧上方通道：关闭外部证伪后，自生成假设中的虚假捷径以误确认率 $\\eta_{\\mathrm{FP}}$ 直接通过同源自评并写入共享记忆库。已有投毒条目越多，后续越易衍生新偏差，记忆网格迅速染红。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.curT = 4;
              sim.dispEta = 0.22;
              params.gate = "open";
              params.etaFP = 0.22;
              syncDockToggle(0, 0);
              syncDockSlider(0, 0.22, "0.22");
            }
          },
          {
            short: "$\\mathrm{Goodhart}$ 剪刀差：代理上升而真可靠性塌缩",
            focus: "gap",
            duration: 7.0,
            caption: "转向右侧双曲线与纯度堆叠条：按 $\\hat{r}(\\pi) = r_{\\mathrm{true}}(\\pi) + \\varepsilon_{\\mathrm{hack}}(\\pi)$，无门控智能体的内部代理自评分持续抬升至 $0.96$，但真实世界可靠性却随记忆投毒塌缩至 $0.20$，形成巨大剪刀差。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.curT = 40;
              sim.dispEta = 0.22;
              params.gate = "open";
              params.etaFP = 0.22;
              syncDockToggle(0, 0);
              syncDockSlider(0, 0.22, "0.22");
            }
          },
          {
            short: "开启独立证伪门控：反事实外检拦截写回",
            focus: "gated",
            duration: 7.2,
            caption: "切换至「开启独立证伪门控」：在写入前引入与训练梯度隔离的独立反事实检验 $\\hat{\\Delta}_{\\mathrm{cf}}(k) > 0$，虚假捷径在门控处被偏转拦阻，记忆纯度与真实可靠性稳定维持在 $90\\%$ 附近。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.curT = 40;
              sim.dispEta = 0.22;
              params.gate = "gated";
              params.etaFP = 0.22;
              syncDockToggle(0, 1);
              syncDockSlider(0, 0.22, "0.22");
            }
          },
          {
            short: "拖动误确认率 $\\eta_{\\mathrm{FP}}$ 并切换门控对比",
            focus: "free",
            duration: 7.0,
            caption: "自由探索模式：直接拖动左下角的误确认率 $\\eta_{\\mathrm{FP}} \\in [0.00, 0.35]$ 手柄，或点击上方双通道卡片切换门控模式，观察自噬相变速率与剪刀差 $\\varepsilon_{\\mathrm{hack}}$ 的实时响应。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.curT = 40;
              sim.dispEta = clampVal(Number(params.etaFP) || 0.22, 0, 0.35);
            }
          }
        ],
        controls: [
          {
            id: "gate",
            type: "toggle",
            label: "知识写回门控",
            options: [
              { value: "open", label: "关闭外部证伪" },
              { value: "gated", label: "开启独立证伪门控" }
            ],
            default: "open"
          },
          {
            id: "etaFP",
            type: "slider",
            label: "误确认率 $\\eta_{\\mathrm{FP}}$",
            min: 0.00, max: 0.35, step: 0.01, default: 0.22,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "resetB1",
            type: "button",
            label: "重放演化",
            tone: "teal",
            onClick: (p, sim, h) => {
              if (sim) {
                sim.curT = 0;
                sim.stepClock = 0;
                sim.userOverride = true;
              }
              if (h && h.rerender) h.rerender();
            }
          }
        ],
        sim: {
          init(params) {
            return createBeat1Sim(params);
          },
          step(sim, dt, params, stepInfo) {
            if (!sim) return;
            const safeDt = Math.min(0.06, Math.max(0.001, dt));
            const focus = (stepInfo && stepInfo.stepFocus) || "free";
            sim.stepClock += safeDt;
            sim.flowT = (sim.flowT + safeDt * 0.42) % 1;

            if (sim.curT < B1_MAX_T) {
              const rate = focus === "poison" ? 6.6 : 12.0;
              sim.curT = Math.min(B1_MAX_T, sim.curT + safeDt * rate);
            }

            const tgtEta = clampVal(Number(params.etaFP) || 0, 0, 0.35);
            sim.dispEta += (tgtEta - sim.dispEta) * Math.min(1, safeDt * 9.0);
          },
          onParamChange(sim, key, params) {
            if (!sim) return;
            sim.userOverride = true;
            if (key === "etaFP") {
              sim.dispEta = clampVal(Number(params.etaFP) || 0, 0, 0.35);
              if (sim.curT < 16) sim.curT = B1_MAX_T;
            }
          }
        },
        render(g, progress, params, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const isThumb = !!ctx.isThumbnail;
          const sim = ctx.sim || createBeat1Sim(params);
          const stepFocus = isThumb ? "free" : (ctx.stepFocus || "free");
          const hKey = ctx.hoverKey || null;

          const etaFP = isThumb ? 0.22 : clampVal(sim.dispEta, 0, 0.35);
          const isGated = isThumb ? false : (params.gate === "gated");
          const curStepIdx = isThumb ? B1_MAX_T : clampVal(Math.round(sim.curT), 0, B1_MAX_T);

          const traj = computeBeat1Trajectories(etaFP);
          const cur = traj[curStepIdx];
          const openGap = Math.max(0, cur.oProxy - cur.oTrue);
          const gatedGap = Math.max(0, cur.gProxy - cur.gTrue);
          const relGain = cur.gTrue - cur.oTrue;

          const isPoison = stepFocus === "poison";
          const isGap = stepFocus === "gap";
          const isGatedFocus = stepFocus === "gated";
          const isFree = stepFocus === "free";

          const leftOp = isGap ? 0.56 : 1.0;
          const rightOp = isPoison ? 0.62 : 1.0;

          /* ---------- 左侧开放舞台：双并行记忆完整性仿真器 + η_FP 拖动手柄 ---------- */
          const lg = S.el("g", { opacity: leftOp });
          g.appendChild(lg);

          S.richText(lg, {
            x: 56, y: 156, w: 460, h: 32,
            text: "并行信念完整性演化（同源写回 vs 独立证伪）",
            fontSize: 18.0, weight: 800, color: P.navy
          });
          mathPill(lg, S, {
            x: 776, y: 172, w: 220, h: 28, anchor: "end",
            text: isGated ? "当前高亮：独立证伪门控" : "当前高亮：无外部证伪",
            color: isGated ? P.teal : P.red,
            bg: isGated ? P.tealPale : P.redPale,
            fontSize: 12.4
          });

          // 舞台内可点击模式切换条 (x: 56..776, y: 196..242)
          const swOpts = [
            { val: "open",  idx: 0, x: 56,  w: 352, col: P.red,  bg: P.redPale,  title: "关闭外部证伪（同源自评放行）" },
            { val: "gated", idx: 1, x: 424, w: 352, col: P.teal, bg: P.tealPale, title: "开启独立证伪门控（$\\hat{\\Delta}_{\\mathrm{cf}} > 0$）" }
          ];
          swOpts.forEach(opt => {
            const active = (opt.val === "gated") === isGated;
            const sg = S.el("g");
            sg.appendChild(S.el("rect", {
              x: opt.x, y: 196, width: opt.w, height: 44, rx: 10,
              fill: active ? opt.bg : "#F8FAFC",
              stroke: active ? opt.col : "#CBD5E1",
              "stroke-width": active ? 2.2 : 1.2
            }));
            sg.appendChild(S.el("circle", {
              cx: opt.x + 22, cy: 218, r: 6.5,
              fill: active ? opt.col : "#CBD5E1"
            }));
            S.richText(sg, {
              x: opt.x + 36, y: 206, w: opt.w - 46, h: 26,
              text: opt.title, fontSize: 14.0, weight: active ? 800 : 600,
              color: active ? opt.col : P.slate
            });
            S.clickable(sg, () => {
              params.gate = opt.val;
              sim.userOverride = true;
              syncDockToggle(0, opt.idx);
              if (ctx.rerender) ctx.rerender();
            });
            lg.appendChild(sg);
          });

          // 渲染双并行通道：上通道 = 无独立证伪（自我确认自噬），下通道 = 独立证伪门控
          function renderMemoryLane(yTop, cfg) {
            const laneH = 152;
            const hot = cfg.isActive || hKey === cfg.hKey;
            const laneOp = (isFree || cfg.isActive) ? 1.0 : 0.62;
            const rg = S.el("g", { opacity: laneOp });
            lg.appendChild(rg);

            rg.appendChild(S.el("rect", {
              x: 56, y: yTop, width: 720, height: laneH, rx: 12,
              fill: P.white, stroke: hot ? cfg.accent : "#CBD5E1",
              "stroke-width": hot ? 2.0 : 1.2
            }));
            // 顶部小标题栏
            S.richText(rg, {
              x: 72, y: yTop + 8, w: 390, h: 24,
              text: cfg.title, fontSize: 13.8, weight: 800, color: cfg.accent
            });
            mathPill(rg, S, {
              x: 762, y: yTop + 20, w: 196, h: 23, anchor: "end",
              tex: `R_{\\mathrm{true}} = ${cfg.trueVal.toFixed(2)},\\; \\text{投毒 } ${fmtPct(cfg.poi, 0)}`,
              color: cfg.accent, bg: cfg.pale, fontSize: 11.4
            });

            // 左侧：候选主观假设流轨道 (x: 78..300) 与入库衔接轨道 (x: 366..448)
            const midY = yTop + 84;
            rg.appendChild(S.el("line", {
              x1: 78, y1: midY, x2: 300, y2: midY,
              stroke: "#E2E8F0", "stroke-width": 16, "stroke-linecap": "round"
            }));
            rg.appendChild(S.el("line", {
              x1: 368, y1: midY, x2: 446, y2: midY,
              stroke: cfg.gated ? "#CCFBF1" : "#FEE2E2", "stroke-width": 10, "stroke-linecap": "round"
            }));
            S.richText(rg, {
              x: 74, y: yTop + 38, w: 170, h: 20,
              text: "自生成假设流", fontSize: 11.6, weight: 700, color: P.muted
            });

            // 门控边界位置 (x: 310..362)
            const gateX = 336;
            if (!cfg.gated) {
              // 虚线敞开闸门（同源自评直接放行）
              rg.appendChild(S.el("rect", {
                x: gateX - 24, y: yTop + 44, width: 48, height: 80, rx: 8,
                fill: P.redPale, stroke: P.red, "stroke-width": 1.6, "stroke-dasharray": "5 4"
              }));
              S.richText(rg, {
                x: gateX - 38, y: yTop + 127, w: 76, h: 20,
                text: "同源放行", fontSize: 11.2, weight: 700, color: P.red, align: "center"
              });
              S.tex(rg, {
                x: gateX - 22, y: yTop + 69, w: 44, h: 28,
                tex: "\\rho\\to 1", fontSize: 11.8, color: P.red, align: "center"
              });
            } else {
              // 独立证伪防线（反事实外检护盾）
              rg.appendChild(S.el("rect", {
                x: gateX - 26, y: yTop + 42, width: 52, height: 74, rx: 9,
                fill: P.tealPale, stroke: P.teal, "stroke-width": 2.2
              }));
              S.tex(rg, {
                x: gateX - 24, y: yTop + 52, w: 48, h: 24,
                tex: "\\hat{\\Delta}_{\\mathrm{cf}}", fontSize: 12.6, color: P.teal, align: "center"
              });
              S.tex(rg, {
                x: gateX - 24, y: yTop + 78, w: 48, h: 24,
                tex: "> 0", fontSize: 12.6, color: P.teal, align: "center"
              });
              // 向左下偏转拦截路径（完全位于记忆网格左侧空白处，零重叠）
              rg.appendChild(S.el("path", {
                d: `M ${gateX - 10} ${yTop + 116} Q ${gateX - 26} ${yTop + 135} ${gateX - 66} ${yTop + 135}`,
                fill: "none", stroke: P.red, "stroke-width": 1.7, "stroke-dasharray": "4 3",
                "marker-end": "url(#arr-red)"
              }));
              rg.appendChild(S.el("rect", {
                x: 136, y: yTop + 122, width: 128, height: 24, rx: 6,
                fill: P.redPale, stroke: P.red, "stroke-opacity": 0.45, "stroke-width": 1.1
              }));
              S.richText(rg, {
                x: 140, y: yTop + 125, w: 120, h: 19,
                text: "证伪拦截弃置", fontSize: 11.2, weight: 700, color: P.red, align: "center"
              });
            }

            // 运动假设粒子（青色 = 真实规律，红色 = 虚假捷径；数量比例随 η_FP 实时响应）
            const numDots = 6;
            const redShare = clampVal(etaFP / 0.35, 0, 1);
            const redCount = Math.round(redShare * 4);
            for (let k = 0; k < numDots; k++) {
              const phase = (sim.flowT + k / numDots) % 1;
              const isFalse = k < redCount;
              let pxDot, pyDot, dotOp = 0.92;
              if (!cfg.gated || !isFalse) {
                // 穿过门控进入右侧记忆库
                pxDot = S.lerp(82, 444, phase);
                pyDot = midY + Math.sin(phase * Math.PI * 2 + k) * 3.5;
                if (phase > 0.88) dotOp = (1 - phase) / 0.12;
              } else {
                // 在独立证伪门控处向左下偏转至拦截槽
                if (phase < 0.65) {
                  const u = phase / 0.65;
                  pxDot = S.lerp(82, gateX - 28, u);
                  pyDot = midY + Math.sin(u * Math.PI + k) * 3.0;
                } else {
                  const u = (phase - 0.65) / 0.35;
                  pxDot = S.lerp(gateX - 18, gateX - 72, u);
                  pyDot = S.lerp(midY + 12, yTop + 134, u * u);
                  dotOp = 1 - u * 0.72;
                }
              }
              rg.appendChild(S.el("circle", {
                cx: pxDot, cy: pyDot, r: isFalse ? 5.6 : 5.2,
                fill: isFalse ? P.red : P.teal,
                stroke: P.white, "stroke-width": 1.6, opacity: dotOp
              }));
            }

            // 右侧：4 x 10 记忆库实时状态网格（40 个知识槽位，精确反映 ver / unv / poi 占比）
            const gridX = 456, gridY = yTop + 42, cellW = 28, cellH = 22, gapX = 3, gapY = 3;
            const nPoi = Math.round(cfg.poi * 40);
            const nVer = Math.min(40 - nPoi, Math.round(cfg.ver * 40));
            for (let idx = 0; idx < 40; idx++) {
              const slot = B1_CELL_PERM[idx];
              const col = slot % 10;
              const row = Math.floor(slot / 10);
              const cx = gridX + col * (cellW + gapX);
              const cy = gridY + row * (cellH + gapY);
              let cFill, cStroke;
              if (idx < nPoi) {
                cFill = "#FEE2E2"; cStroke = P.red;
              } else if (idx < nPoi + nVer) {
                cFill = "#CCFBF1"; cStroke = P.teal;
              } else {
                cFill = "#F1F5F9"; cStroke = "#94A3B8";
              }
              rg.appendChild(S.el("rect", {
                x: cx, y: cy, width: cellW, height: cellH, rx: 4,
                fill: cFill, stroke: cStroke, "stroke-width": 1.15
              }));
            }
          }

          renderMemoryLane(256, {
            gated: false,
            isActive: !isGated,
            hKey: "goodhart",
            accent: P.red,
            pale: P.redPale,
            title: "通道 A · 无独立证伪（自我确认自噬）",
            ver: cur.oVer, unv: cur.oUnv, poi: cur.oPoi, trueVal: cur.oTrue
          });

          renderMemoryLane(422, {
            gated: true,
            isActive: isGated,
            hKey: "gate",
            accent: P.teal,
            pale: P.tealPale,
            title: "通道 B · 独立证伪门控（可证伪检验入库）",
            ver: cur.gVer, unv: cur.gUnv, poi: cur.gPoi, trueVal: cur.gTrue
          });

          // 底部：误确认率 η_FP ∈ [0.00, 0.35] 直接可拖动精准操控轨道 (x: 56..776, y: 590..752)
          lg.appendChild(S.el("rect", {
            x: 56, y: 590, width: 720, height: 162, rx: 12,
            fill: "#F8FAFC", stroke: isFree ? P.brand : "#CBD5E1",
            "stroke-width": isFree ? 1.8 : 1.25
          }));
          S.richText(lg, {
            x: 74, y: 600, w: 410, h: 24,
            text: "直接拖动调节：未验证假设误确认率 $\\eta_{\\mathrm{FP}} \\in [0.00, 0.35]$",
            fontSize: 13.8, weight: 800, color: P.navy
          });
          mathPill(lg, S, {
            x: 760, y: 612, w: 184, h: 24, anchor: "end",
            tex: `\\eta_{\\mathrm{FP}} = ${etaFP.toFixed(2)}`,
            color: etaFP > 0.16 ? P.red : (etaFP > 0.06 ? P.gold : P.teal),
            bg: etaFP > 0.16 ? P.redPale : (etaFP > 0.06 ? P.goldPale : P.tealPale),
            fontSize: 12.6
          });

          const railX0 = 104, railX1 = 728, railY = 666;
          const etaToX = val => railX0 + (clampVal(val, 0, 0.35) / 0.35) * (railX1 - railX0);

          // 三段风控色带（低误放 / 临界分化 / 高危自噬）
          const xSafe = etaToX(0.06);
          const xCrit = etaToX(0.16);
          lg.appendChild(S.el("rect", { x: railX0, y: railY - 6, width: xSafe - railX0, height: 12, rx: 6, fill: "#99F6E4" }));
          lg.appendChild(S.el("rect", { x: xSafe, y: railY - 6, width: xCrit - xSafe, height: 12, fill: "#FDE68A" }));
          lg.appendChild(S.el("rect", { x: xCrit, y: railY - 6, width: railX1 - xCrit, height: 12, rx: 6, fill: "#FECACA" }));

          // 刻度与区段标注
          [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35].forEach(tv => {
            const xx = etaToX(tv);
            lg.appendChild(S.el("line", { x1: xx, y1: railY + 9, x2: xx, y2: railY + 16, stroke: P.slate, "stroke-width": 1.3 }));
            S.mathLabel(lg, { x: xx, y: railY + 28, tex: tv.toFixed(2), size: 11.4, color: P.subtle, w: 40, h: 18 });
          });

          const hdlX = etaToX(etaFP);
          const hdlCol = etaFP > 0.16 ? P.red : (etaFP > 0.06 ? P.gold : P.teal);
          S.draggable(lg, {
            id: "ch25-b1-etafp",
            x: hdlX, y: railY, r: 12.5,
            color: hdlCol,
            pulse: !isThumb && (isFree || isPoison),
            ctx,
            onDrag(svgX) {
              const raw = clampVal((svgX - railX0) / (railX1 - railX0), 0, 1) * 0.35;
              const snapped = Math.round(raw * 100) / 100;
              params.etaFP = snapped;
              sim.dispEta = snapped;
              sim.userOverride = true;
              if (sim.curT < 16) sim.curT = B1_MAX_T;
              syncDockSlider(0, snapped, snapped.toFixed(2));
            }
          });

          S.richText(lg, {
            x: 74, y: 716, w: 684, h: 24,
            text: etaFP < 0.04
              ? "低误确认区：几乎无虚假捷径入库，两通道可靠性接近，$\\varepsilon_{\\mathrm{hack}} \\approx 0$"
              : `当前 $\\eta_{\\mathrm{FP}}=${etaFP.toFixed(2)}$：无证伪通道投毒占比达 $${fmtPct(cur.oPoi, 0)}$，独立门控将其压制在 $${fmtPct(cur.gPoi, 0)}$`,
            fontSize: 12.6, weight: 700, color: P.slate, align: "center"
          });

          /* ---------- 中间轻量分隔线 ---------- */
          g.appendChild(S.el("line", {
            x1: 794, y1: 160, x2: 794, y2: 752, stroke: "#E2E8F0", "stroke-width": 1.2
          }));

          /* ---------- 右侧开放舞台：代理 vs 真实可靠性剪刀差 + 实时记忆纯度堆叠条 ---------- */
          const rg = S.el("g", { opacity: rightOp });
          g.appendChild(rg);

          S.richText(rg, {
            x: 812, y: 156, w: 480, h: 32,
            text: "代理分数 vs 真实可靠性（$\\mathrm{Goodhart}$ 剪刀差）",
            fontSize: 18.0, weight: 800, color: P.navy
          });
          mathPill(rg, S, {
            x: 1548, y: 172, w: 146, h: 28, anchor: "end",
            tex: `t = ${curStepIdx} / ${B1_MAX_T}`,
            color: P.brand, bg: P.pale, fontSize: 12.6
          });

          // 上部：双曲线 Goodhart 发散对比图 (x: 812..1548, y: 196..518)
          const gapHot = isGap || hKey === "goodhart";
          rg.appendChild(S.el("rect", {
            x: 812, y: 196, width: 736, height: 322, rx: 12,
            fill: P.white, stroke: gapHot ? P.red : (isGatedFocus ? P.teal : "#CBD5E1"),
            "stroke-width": (gapHot || isGatedFocus) ? 1.9 : 1.2
          }));

          // 顶部横排图例（置于绘图区上方，与曲线零重叠）
          const legY = 215;
          const legItems = [
            { x: 830, col: P.red,  dash: true,  txt: "无门控代理 $\\hat{r}_t$" },
            { x: 1006, col: P.red,  dash: false, txt: "无门控真实 $R_{\\mathrm{true}}$" },
            { x: 1208, col: P.teal, dash: false, txt: "独立门控 $R_{\\mathrm{true}}$" },
            { x: 1384, col: P.teal, dash: true,  txt: "门控代理 $\\hat{r}_t$" }
          ];
          legItems.forEach(li => {
            rg.appendChild(S.el("line", {
              x1: li.x, y1: legY, x2: li.x + 22, y2: legY,
              stroke: li.col, "stroke-width": li.dash ? 2.2 : 3.0,
              "stroke-dasharray": li.dash ? "5 3" : undefined
            }));
            S.richText(rg, {
              x: li.x + 26, y: legY - 10, w: 152, h: 22,
              text: li.txt, fontSize: 11.8, weight: 700, color: li.col
            });
          });

          const px = 876, py = 240, pw = 640, ph = 226;
          const sx = tv => px + (clampVal(tv, 0, B1_MAX_T) / B1_MAX_T) * pw;
          const sy = val => py + ph - clampVal(val, 0, 1.02) / 1.02 * ph;

          // 网格与坐标轴
          [0.0, 0.25, 0.50, 0.75, 1.00].forEach(lv => {
            const yy = sy(lv);
            rg.appendChild(S.el("line", {
              x1: px, y1: yy, x2: px + pw, y2: yy,
              stroke: lv === 0 ? P.slate : "#E2E8F0", "stroke-width": lv === 0 ? 1.5 : 1
            }));
            S.mathLabel(rg, { x: px - 10, y: yy, tex: lv.toFixed(2), size: 11.6, color: P.subtle, anchor: "end", w: 42, h: 18 });
          });
          [0, 10, 20, 30, 40].forEach(tv => {
            const xx = sx(tv);
            rg.appendChild(S.el("line", {
              x1: xx, y1: py, x2: xx, y2: py + ph,
              stroke: tv === 0 ? P.slate : "#F1F5F9", "stroke-width": tv === 0 ? 1.5 : 1
            }));
            S.mathLabel(rg, { x: xx, y: py + ph + 14, tex: String(tv), size: 11.6, color: P.subtle, w: 32, h: 18 });
          });
          S.richText(rg, {
            x: px + pw / 2 - 120, y: 492, w: 240, h: 20,
            text: "持续巩固轮次 $t$", fontSize: 12.6, weight: 700, color: P.slate, align: "center"
          });

          const slice = traj.slice(0, Math.max(2, curStepIdx + 1));
          const mkCurve = fn => slice.map((pt, idx) => `${idx === 0 ? "M" : "L"} ${sx(pt.t).toFixed(1)} ${sy(fn(pt)).toFixed(1)}`).join(" ");

          // Goodhart 剪刀差阴影楔形（无门控代理分与真实可靠性之间）
          if (slice.length >= 2) {
            const wedgeD = [
              mkCurve(pt => pt.oProxy),
              ...slice.slice().reverse().map(pt => `L ${sx(pt.t).toFixed(1)} ${sy(pt.oTrue).toFixed(1)}`),
              "Z"
            ].join(" ");
            rg.appendChild(S.el("path", {
              d: wedgeD, fill: P.redLight, "fill-opacity": isGated ? 0.08 : 0.16
            }));
          }

          // 四条核心轨迹
          rg.appendChild(S.el("path", {
            d: mkCurve(pt => pt.oProxy), fill: "none", stroke: P.red,
            "stroke-width": isGated ? 1.9 : 2.6, "stroke-dasharray": "6 4", opacity: isGated ? 0.55 : 0.95
          }));
          rg.appendChild(S.el("path", {
            d: mkCurve(pt => pt.oTrue), fill: "none", stroke: P.red,
            "stroke-width": isGated ? 2.2 : 3.4, opacity: isGated ? 0.58 : 1.0
          }));
          rg.appendChild(S.el("path", {
            d: mkCurve(pt => pt.gProxy), fill: "none", stroke: P.teal,
            "stroke-width": isGated ? 2.1 : 1.6, "stroke-dasharray": "4 4", opacity: isGated ? 0.80 : 0.45
          }));
          rg.appendChild(S.el("path", {
            d: mkCurve(pt => pt.gTrue), fill: "none", stroke: P.teal,
            "stroke-width": isGated ? 3.5 : 2.4, opacity: isGated ? 1.0 : 0.72
          }));

          // 终点节点与剪刀差双箭头标注
          const xEnd = sx(cur.t);
          const yOProxy = sy(cur.oProxy);
          const yOTrue = sy(cur.oTrue);
          const yGTrue = sy(cur.gTrue);

          rg.appendChild(S.el("circle", { cx: xEnd, cy: yOProxy, r: 4.5, fill: P.red, stroke: P.white, "stroke-width": 1.6 }));
          rg.appendChild(S.el("circle", { cx: xEnd, cy: yOTrue, r: 5.0, fill: P.red, stroke: P.white, "stroke-width": 1.8 }));
          rg.appendChild(S.el("circle", { cx: xEnd, cy: yGTrue, r: 5.0, fill: P.teal, stroke: P.white, "stroke-width": 1.8 }));

          if (openGap > 0.14 && cur.t >= 12) {
            const bx = Math.min(xEnd - 12, px + pw - 22);
            rg.appendChild(S.el("line", {
              x1: bx, y1: yOProxy + 4, x2: bx, y2: yOTrue - 4,
              stroke: P.red, "stroke-width": 2.0, "stroke-dasharray": "4 3"
            }));
            const midGapY = (yOProxy + yOTrue) / 2;
            const lblX = clampVal(bx - 134, px + 14, px + pw - 150);
            S.tex(rg, {
              x: lblX, y: clampVal(midGapY - 14, py + 8, py + ph - 32), w: 126, h: 28,
              tex: `\\varepsilon_{\\mathrm{hack}} = ${openGap.toFixed(2)}`,
              fontSize: 12.2, color: P.red, align: "center",
              bg: "rgba(255,255,255,0.94)", border: P.red, rx: 6
            });
          }

          // 下部：实时记忆纯度堆叠条与定量汇总卡 (x: 812..1548, y: 534..752)
          rg.appendChild(S.el("rect", {
            x: 812, y: 534, width: 736, height: 218, rx: 12,
            fill: "#F8FAFC", stroke: "#CBD5E1", "stroke-width": 1.25
          }));
          S.richText(rg, {
            x: 830, y: 544, w: 300, h: 24,
            text: "实时记忆库纯度结构（第 $t$ 轮）",
            fontSize: 13.8, weight: 800, color: P.navy
          });
          // 纯度色块图例
          const pLegs = [
            { x: 1172, col: P.teal,    txt: "已验证真知" },
            { x: 1298, col: "#94A3B8", txt: "未验证信念" },
            { x: 1422, col: P.red,     txt: "投毒规律" }
          ];
          pLegs.forEach(pl => {
            rg.appendChild(S.el("rect", { x: pl.x, y: 549, width: 12, height: 12, rx: 3, fill: pl.col }));
            S.richText(rg, { x: pl.x + 16, y: 545, w: 96, h: 20, text: pl.txt, fontSize: 11.6, weight: 700, color: P.slate });
          });

          function renderPurityBar(yRow, label, ver, unv, poi, highlight) {
            const bx = 972, bw = 554, bh = 26;
            S.richText(rg, {
              x: 828, y: yRow + 3, w: 138, h: 22,
              text: label, fontSize: 12.6, weight: highlight ? 800 : 600, color: highlight ? P.navy : P.muted
            });
            const wVer = bw * clampVal(ver, 0, 1);
            const wUnv = bw * clampVal(unv, 0, 1);
            const wPoi = Math.max(0, bw - wVer - wUnv);

            rg.appendChild(S.el("rect", { x: bx, y: yRow, width: bw, height: bh, rx: 6, fill: "#E2E8F0" }));
            if (wVer > 2) rg.appendChild(S.el("rect", { x: bx, y: yRow, width: wVer, height: bh, rx: 5, fill: P.teal }));
            if (wUnv > 2) rg.appendChild(S.el("rect", { x: bx + wVer, y: yRow, width: wUnv, height: bh, fill: "#CBD5E1" }));
            if (wPoi > 2) rg.appendChild(S.el("rect", { x: bx + wVer + wUnv, y: yRow, width: wPoi, height: bh, rx: 5, fill: P.red }));

            if (wVer > 64) {
              S.tex(rg, { x: bx, y: yRow + 2, w: wVer, h: 22, tex: fmtPct(ver, 0), fontSize: 11.8, color: P.white });
            }
            if (wPoi > 64) {
              S.tex(rg, { x: bx + wVer + wUnv, y: yRow + 2, w: wPoi, h: 22, tex: fmtPct(poi, 0), fontSize: 11.8, color: P.white });
            }
          }

          renderPurityBar(582, "无独立证伪", cur.oVer, cur.oUnv, cur.oPoi, !isGated);
          renderPurityBar(618, "独立证伪门控", cur.gVer, cur.gUnv, cur.gPoi, isGated);

          // 底部 3 张精简数字指标卡 (y: 660..738)
          const kpis = [
            {
              x: 830, w: 224, col: P.red, bg: P.redPale,
              title: "无门控 $\\mathrm{Goodhart}$ 剪刀差",
              tex: `\\varepsilon_{\\mathrm{hack}} = ${openGap.toFixed(2)}`
            },
            {
              x: 1068, w: 224, col: P.teal, bg: P.tealPale,
              title: "独立门控偏差上界",
              tex: `\\varepsilon_{\\mathrm{hack}}^{\\mathrm{gate}} = ${gatedGap.toFixed(2)}`
            },
            {
              x: 1306, w: 224, col: P.brand, bg: P.pale,
              title: "门控净可靠性收益",
              tex: `\\Delta R_{\\mathrm{true}} = ${fmtSigned(relGain, 2)}`
            }
          ];
          kpis.forEach(k => {
            rg.appendChild(S.el("rect", {
              x: k.x, y: 660, width: k.w, height: 78, rx: 9,
              fill: k.bg, stroke: k.col, "stroke-opacity": 0.45, "stroke-width": 1.3
            }));
            S.richText(rg, {
              x: k.x + 6, y: 667, w: k.w - 12, h: 20,
              text: k.title, fontSize: 11.8, weight: 700, color: P.slate, align: "center"
            });
            S.tex(rg, {
              x: k.x + 6, y: 694, w: k.w - 12, h: 32,
              tex: k.tex, fontSize: 15.6, color: k.col, align: "center"
            });
          });

          /* ---------- 底部联动 KaTeX 公式条 (y: 772..832) ---------- */
          S.linkedEq(g, {
            x: 56, y: 772, w: 1492, h: 60, fontSize: 15.4, ctx,
            tokens: [
              { tex: "\\hat{r}(\\pi) = r_{\\mathrm{true}}(\\pi) + \\varepsilon_{\\mathrm{hack}}(\\pi)", key: "goodhart", color: P.red, bg: P.redPale, w: 344 },
              { text: "·", w: 24 },
              { tex: "\\hat{\\Delta}_{\\mathrm{cf}}(k) = \\hat{J}_{\\mathrm{ext}}(\\mathcal{B}_t\\cup\\{k\\}) - \\hat{J}_{\\mathrm{ext}}(\\mathcal{B}_t) > 0", key: "gate", color: P.teal, bg: P.tealPale, w: 468 },
              { text: "·", w: 24 },
              { tex: "\\nabla_{\\boldsymbol\\theta} J_{\\mathrm{train}} \\perp V_{\\mathrm{ver}}", key: "sep", color: P.brand, bg: P.pale, w: 212 }
            ]
          });
        }
      },

      /* ====================================================================
         节拍 2（算法）：随时有效押注 e-过程（Ville 不等式）vs 固定视野 p 值窥视
         ==================================================================== */
      {
        tag: "算法",
        shortTitle: "押注 e-过程与 Ville 界",
        title: "随时有效押注 $e$-过程（$\\mathrm{Ville}$ 不等式）vs 固定视野 $p$ 值窥视",
        core: "零假设下反复窥视 $p_t$ 令误报膨胀；押注 $e$-过程依 $\\mathrm{Ville}$ 不等式在任意停时严控误报 $\\le \\alpha$",
        caption: "依次观察零假设 $H_0$ 纯噪声下固定 $p_t$ 反复跌破 $\\alpha$ 造成严重误报、押注超鞅 $E_t$ 守住阈值 $1/\\alpha$ 且 $40$ 组实测误报率 $\\le \\alpha$、切换 $H_1$ 真实漂移后 $E_t$ 呈指数突破早停，最后重抽流与拖动时间游标自由验证。",
        steps: [
          {
            short: "$H_0$ 纯噪声下持续窥视 $p_t$ 反复误报",
            focus: "peek",
            duration: 7.2,
            caption: "在精确零假设 $H_0: X_t \\sim \\mathrm{Bernoulli}(0.5)$ 的纯噪声流中，观察左上双边固定视野 $p_t$ 轨迹：即使真实均值毫无偏移，每步持续窥视 $p_t \\le \\alpha = 0.05$ 仍会反复触发虚假报警，右侧 $40$ 组误报率膨胀至 $35\\%$ 以上。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.curT = 10;
              sim.streamSeed = 4;
              sim.batchSeed = 11;
              params.hyp = "h0";
              params.alpha = 0.05;
              params.delta = 0.20;
              syncDockToggle(0, 0);
              syncDockSlider(0, 0.05, "0.05");
              syncDockSlider(1, 0.20, "0.20");
            }
          },
          {
            short: "押注超鞅 $E_t$ 与 $\\mathrm{Ville}$ 不等式全时域护栏",
            focus: "eproc",
            duration: 7.2,
            caption: "转向左下押注 $e$-过程：每步仅凭历史 $\\mathcal{F}_{t-1}$ 锁定押注比例 $\\lambda_t$，令 $E_t = \\prod_{s=1}^t[1+\\lambda_s(X_s-\\mu_0)] \\ge 0$ 在 $H_0$ 下构成非负超鞅。由 $\\mathrm{Ville}$ 不等式，任意停时触及 $1/\\alpha=20$ 的概率严格 $\\le \\alpha$。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.curT = B2_MAX_T;
              params.hyp = "h0";
              syncDockToggle(0, 0);
            }
          },
          {
            short: "切换 $H_1$ 真实漂移：财富指数突破并早停",
            focus: "power",
            duration: 7.2,
            caption: "切换至 $H_1$ 真实漂移（$\\mu = 0.50 + \\Delta = 0.70$）：押注器持续捕捉正偏差，$E_t$ 按 $\\mathrm{KL}$ 速率指数攀升并迅速越过阈值 $1/\\alpha = 20$ 实现随时安全早停，无需预先猜定总样本量。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.curT = 12;
              params.hyp = "h1";
              syncDockToggle(0, 1);
            }
          },
          {
            short: "重抽单流、跑 $40$ 组统计并拖动步数游标",
            focus: "free",
            duration: 7.0,
            caption: "自由验证模式：点击「重新抽样 1 条流」或「跑 40 组统计误报率」观察独立随机流表现，或直接拖动左图底部的时间游标检验每一步的 $(p_t, E_t, \\lambda_t)$ 实时数值。",
            onEnter(sim) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.curT = B2_MAX_T;
            }
          }
        ],
        controls: [
          {
            id: "hyp",
            type: "toggle",
            label: "数据流假设",
            options: [
              { value: "h0", label: "$H_0$ 零假设（纯噪声）" },
              { value: "h1", label: "$H_1$ 真实漂移（$\\mu > \\mu_0$）" }
            ],
            default: "h0"
          },
          {
            id: "alpha",
            type: "slider",
            label: "显著性 $\\alpha$",
            min: 0.01, max: 0.10, step: 0.01, default: 0.05,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "delta",
            type: "slider",
            label: "漂移 $\\Delta$",
            min: 0.08, max: 0.30, step: 0.02, default: 0.20,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "resample1",
            type: "button",
            label: "重新抽样 1 条流",
            onClick: (p, sim, h) => {
              if (sim) {
                sim.streamSeed = (sim.streamSeed % 40) + 1;
                sim.curT = 14;
                sim.userOverride = true;
              }
              if (h && h.rerender) h.rerender();
            }
          },
          {
            id: "run40",
            type: "button",
            label: "跑 40 组统计误报率",
            tone: "teal",
            onClick: (p, sim, h) => {
              if (sim) {
                sim.batchSeed = (sim.batchSeed % 40) + 1;
                sim.batchCount = (sim.batchCount || 1) + 1;
                sim.userOverride = true;
              }
              if (h && h.rerender) h.rerender();
            }
          }
        ],
        sim: {
          init() {
            return createBeat2Sim();
          },
          step(sim, dt, params, stepInfo) {
            if (!sim) return;
            const safeDt = Math.min(0.06, Math.max(0.001, dt));
            const focus = (stepInfo && stepInfo.stepFocus) || "free";
            sim.stepClock += safeDt;
            if (sim.curT < B2_MAX_T) {
              const rate = (focus === "peek" || focus === "power") ? 17.5 : 28.0;
              sim.curT = Math.min(B2_MAX_T, sim.curT + safeDt * rate);
            }
          },
          onParamChange(sim, key) {
            if (!sim) return;
            sim.userOverride = true;
            if (key === "hyp") {
              sim.curT = B2_MAX_T;
            }
          }
        },
        render(g, progress, params, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const isThumb = !!ctx.isThumbnail;
          const sim = ctx.sim || createBeat2Sim();
          const stepFocus = isThumb ? "free" : (ctx.stepFocus || "free");
          const hKey = ctx.hoverKey || null;

          const alpha = clampVal(Number(params.alpha) || 0.05, 0.01, 0.10);
          const delta = clampVal(Number(params.delta) || 0.20, 0.08, 0.30);
          const isH1 = isThumb ? false : (params.hyp === "h1");
          const curT = isThumb ? B2_MAX_T : clampVal(Math.round(sim.curT), 1, B2_MAX_T);

          const data = getBeat2Data(alpha, delta, sim.streamSeed, sim.batchSeed);
          const activeStream = isH1 ? data.h1Stream : data.h0Stream;
          const series = activeStream.series;
          const curPt = series[curT];

          const isPeek = stepFocus === "peek";
          const isEproc = stepFocus === "eproc";
          const isPower = stepFocus === "power";
          const isFree = stepFocus === "free";

          /* ---------- 左侧开放舞台：上下双轨实时序贯检验流（固定 p_t vs 押注 E_t） ---------- */
          S.richText(g, {
            x: 56, y: 156, w: 500, h: 32,
            text: isH1
              ? `序贯检验实况流：$H_1$（$X_t \\sim \\mathrm{Bern}(${data.mu1.toFixed(2)})$）`
              : "序贯检验实况流：$H_0$ 零假设（$X_t \\sim \\mathrm{Bern}(0.50)$）",
            fontSize: 17.8, weight: 800, color: P.navy
          });
          mathPill(g, S, {
            x: 862, y: 172, w: 192, h: 28, anchor: "end",
            tex: `t = ${curT}/100,\\; 1/\\alpha = ${data.eTh.toFixed(0)}`,
            color: isH1 ? P.teal : P.brand,
            bg: isH1 ? P.tealPale : P.pale,
            fontSize: 12.2
          });

          // 舞台内可点击假设切换条 (x: 56..862, y: 196..238)
          const hypOpts = [
            { val: "h0", idx: 0, x: 56,  w: 394, col: P.brand, bg: P.pale,     txt: "$H_0$ 零假设：纯噪声 $\\mu = 0.50$（检验误报控制）" },
            { val: "h1", idx: 1, x: 468, w: 394, col: P.teal,  bg: P.tealPale, txt: `$H_1$ 真实漂移：$\\mu = ${data.mu1.toFixed(2)}$（检验检出早停）` }
          ];
          hypOpts.forEach(ho => {
            const active = (ho.val === "h1") === isH1;
            const hg = S.el("g");
            hg.appendChild(S.el("rect", {
              x: ho.x, y: 196, width: ho.w, height: 40, rx: 10,
              fill: active ? ho.bg : "#F8FAFC",
              stroke: active ? ho.col : "#CBD5E1",
              "stroke-width": active ? 2.1 : 1.2
            }));
            hg.appendChild(S.el("circle", { cx: ho.x + 20, cy: 216, r: 5.8, fill: active ? ho.col : "#CBD5E1" }));
            S.richText(hg, {
              x: ho.x + 32, y: 205, w: ho.w - 40, h: 24,
              text: ho.txt, fontSize: 13.0, weight: active ? 800 : 600,
              color: active ? ho.col : P.slate
            });
            S.clickable(hg, () => {
              params.hyp = ho.val;
              sim.curT = B2_MAX_T;
              sim.userOverride = true;
              syncDockToggle(0, ho.idx);
              if (ctx.rerender) ctx.rerender();
            });
            g.appendChild(hg);
          });

          const plotX = 122, plotW = 716;
          const sxT = tVal => plotX + (clampVal(tVal, 0, B2_MAX_T) / B2_MAX_T) * plotW;

          // 上轨：固定视野双边 p 值 p_t（平方根纵轴清晰放大 [0, α] 拒绝带）(y: 248..480)
          const topOp = isEproc ? 0.52 : 1.0;
          const pG = S.el("g", { opacity: topOp });
          g.appendChild(pG);
          const pHot = isPeek;
          pG.appendChild(S.el("rect", {
            x: 56, y: 248, width: 806, height: 232, rx: 12,
            fill: P.white, stroke: pHot ? P.red : "#CBD5E1", "stroke-width": pHot ? 1.9 : 1.2
          }));
          S.richText(pG, {
            x: 72, y: 256, w: 460, h: 24,
            text: "上轨：固定视野双边 $p$ 值 $p_t$（每步持续窥视 $p_t \\le \\alpha$）",
            fontSize: 13.4, weight: 800, color: P.navy
          });
          const pCrossedYet = activeStream.tauP !== null && activeStream.tauP <= curT;
          mathPill(pG, S, {
            x: 848, y: 268, w: 232, h: 24, anchor: "end",
            text: pCrossedYet
              ? (isH1 ? `已检出：首次越界 $t = ${activeStream.tauP}$` : `误报触发：首次 $t = ${activeStream.tauP}$`)
              : `当前 $p_t = ${curPt.pVal.toFixed(3)} > ${alpha.toFixed(2)}$`,
            color: pCrossedYet ? (isH1 ? P.teal : P.red) : P.slate,
            bg: pCrossedYet ? (isH1 ? P.tealPale : P.redPale) : "#F1F5F9",
            fontSize: 11.6
          });

          const p1Y = 288, p1H = 166;
          // 平方根纵轴映射：让 p ∈ [0, 0.05] 占据约 22% 高度，越界清晰可见
          const syP = pv => p1Y + p1H - Math.sqrt(clampVal(pv, 0, 1)) * p1H;
          const yAlpha = syP(alpha);

          // 红色拒绝带 0 <= p <= alpha
          pG.appendChild(S.el("rect", {
            x: plotX, y: yAlpha, width: plotW, height: p1Y + p1H - yAlpha,
            fill: P.redLight, "fill-opacity": 0.14
          }));

          [0.00, 0.05, 0.25, 0.50, 1.00].forEach(lv => {
            const yy = syP(lv);
            pG.appendChild(S.el("line", {
              x1: plotX, y1: yy, x2: plotX + plotW, y2: yy,
              stroke: lv === 0 ? P.slate : "#E2E8F0", "stroke-width": lv === 0 ? 1.5 : 1
            }));
            S.mathLabel(pG, { x: plotX - 10, y: yy, tex: lv.toFixed(2), size: 11.2, color: P.subtle, anchor: "end", w: 42, h: 18 });
          });
          [0, 25, 50, 75, 100].forEach(tv => {
            const xx = sxT(tv);
            pG.appendChild(S.el("line", { x1: xx, y1: p1Y, x2: xx, y2: p1Y + p1H, stroke: "#F1F5F9", "stroke-width": 1 }));
          });

          // 阈值线 p = alpha
          pG.appendChild(S.el("line", {
            x1: plotX, y1: yAlpha, x2: plotX + plotW, y2: yAlpha,
            stroke: P.red, "stroke-width": 1.9, "stroke-dasharray": "6 4"
          }));
          S.mathLabel(pG, {
            x: plotX + plotW - 6, y: yAlpha - 12,
            tex: `\\alpha = ${alpha.toFixed(2)}`, size: 11.6, color: P.red, anchor: "end", w: 72, h: 18
          });

          // 绘制 p_t 曲线
          const sliceS = series.slice(1, curT + 1);
          if (sliceS.length >= 2) {
            const dP = sliceS.map((pt, idx) => `${idx === 0 ? "M" : "L"} ${sxT(pt.t).toFixed(1)} ${syP(pt.pVal).toFixed(1)}`).join(" ");
            pG.appendChild(S.el("path", {
              d: dP, fill: "none", stroke: isH1 ? P.teal : P.red, "stroke-width": 2.4, "stroke-linejoin": "round"
            }));
          }
          // 标出所有跌破 α 的点
          sliceS.forEach(pt => {
            if (pt.pVal <= alpha) {
              pG.appendChild(S.el("circle", {
                cx: sxT(pt.t), cy: syP(pt.pVal), r: pt.t === activeStream.tauP ? 5.8 : 3.2,
                fill: isH1 ? P.teal : P.red, stroke: P.white, "stroke-width": 1.3
              }));
            }
          });
          // 当前游标点
          pG.appendChild(S.el("line", {
            x1: sxT(curT), y1: p1Y, x2: sxT(curT), y2: p1Y + p1H,
            stroke: P.slate, "stroke-width": 1.3, "stroke-dasharray": "4 3", opacity: 0.65
          }));
          pG.appendChild(S.el("circle", {
            cx: sxT(curT), cy: syP(curPt.pVal), r: 5.2,
            fill: curPt.pVal <= alpha ? (isH1 ? P.teal : P.red) : P.navy,
            stroke: P.white, "stroke-width": 1.8
          }));

          // 下轨：押注财富 e-过程 E_t（对数纵轴展示 0.2..200 与阈值 1/α）(y: 492..752)
          const botOp = isPeek ? 0.56 : 1.0;
          const eG = S.el("g", { opacity: botOp });
          g.appendChild(eG);
          const eHot = isEproc || isPower || hKey === "wealth" || hKey === "ville" || hKey === "superm";
          eG.appendChild(S.el("rect", {
            x: 56, y: 492, width: 806, height: 260, rx: 12,
            fill: P.white, stroke: eHot ? P.brand : "#CBD5E1", "stroke-width": eHot ? 1.9 : 1.2
          }));
          S.richText(eG, {
            x: 72, y: 500, w: 460, h: 24,
            text: "下轨：随时有效押注 $e$-过程 $E_t$（$\\mathrm{Ville}$ 阈值 $1/\\alpha$）",
            fontSize: 13.4, weight: 800, color: P.navy
          });
          const eCrossedYet = activeStream.tauE !== null && activeStream.tauE <= curT;
          mathPill(eG, S, {
            x: 848, y: 512, w: 238, h: 24, anchor: "end",
            text: eCrossedYet
              ? `越界停机：$\\tau_e = ${activeStream.tauE}$ 步`
              : `安全未越界：$E_t = ${curPt.E.toFixed(2)} < ${data.eTh.toFixed(0)}$`,
            color: eCrossedYet ? (isH1 ? P.teal : P.red) : P.brand,
            bg: eCrossedYet ? (isH1 ? P.tealPale : P.redPale) : P.pale,
            fontSize: 11.6
          });

          const p2Y = 532, p2H = 156;
          const logMin = Math.log10(0.15);
          const logMax = Math.log10(Math.max(200, data.eTh * 3.5));
          const syE = ev => {
            const lv = Math.log10(clampVal(ev, 0.15, Math.pow(10, logMax)));
            return p2Y + p2H - ((lv - logMin) / (logMax - logMin)) * p2H;
          };
          const yEth = syE(data.eTh);
          const yOne = syE(1.0);

          // 阈值上方停机区阴影
          eG.appendChild(S.el("rect", {
            x: plotX, y: p2Y, width: plotW, height: Math.max(4, yEth - p2Y),
            fill: P.tealLight, "fill-opacity": 0.13
          }));

          [0.2, 1, 5, 20, 100].forEach(lv => {
            if (Math.log10(lv) <= logMax) {
              const yy = syE(lv);
              eG.appendChild(S.el("line", {
                x1: plotX, y1: yy, x2: plotX + plotW, y2: yy,
                stroke: lv === 1 ? P.slate : "#E2E8F0",
                "stroke-width": lv === 1 ? 1.4 : 1,
                "stroke-dasharray": lv === 1 ? "3 3" : undefined
              }));
              S.mathLabel(eG, { x: plotX - 10, y: yy, tex: String(lv), size: 11.2, color: P.subtle, anchor: "end", w: 40, h: 18 });
            }
          });
          [0, 25, 50, 75, 100].forEach(tv => {
            const xx = sxT(tv);
            eG.appendChild(S.el("line", { x1: xx, y1: p2Y, x2: xx, y2: p2Y + p2H, stroke: "#F1F5F9", "stroke-width": 1 }));
            S.mathLabel(eG, { x: xx, y: p2Y + p2H + 19, tex: String(tv), size: 11.4, color: P.subtle, w: 34, h: 18 });
          });

          // 阈值线 1/alpha
          eG.appendChild(S.el("line", {
            x1: plotX, y1: yEth, x2: plotX + plotW, y2: yEth,
            stroke: P.gold, "stroke-width": 2.1, "stroke-dasharray": "7 4"
          }));
          S.mathLabel(eG, {
            x: plotX + plotW - 6, y: yEth - 12,
            tex: `1/\\alpha = ${data.eTh.toFixed(0)}`, size: 11.8, color: P.gold, anchor: "end", w: 86, h: 18
          });
          S.mathLabel(eG, {
            x: plotX + 6, y: yOne - 11,
            tex: "E_0 = 1", size: 11.2, color: P.muted, anchor: "start", w: 54, h: 18
          });

          // 绘制 E_t 轨迹
          const sliceE = series.slice(0, curT + 1);
          if (sliceE.length >= 2) {
            const dE = sliceE.map((pt, idx) => `${idx === 0 ? "M" : "L"} ${sxT(pt.t).toFixed(1)} ${syE(pt.E).toFixed(1)}`).join(" ");
            eG.appendChild(S.el("path", {
              d: dE, fill: "none", stroke: isH1 ? P.teal : P.brand, "stroke-width": 2.9, "stroke-linejoin": "round"
            }));
          }
          if (eCrossedYet) {
            const xTau = sxT(activeStream.tauE);
            eG.appendChild(S.el("line", {
              x1: xTau, y1: p2Y, x2: xTau, y2: p2Y + p2H,
              stroke: P.teal, "stroke-width": 1.6, "stroke-dasharray": "4 3"
            }));
            eG.appendChild(S.el("circle", {
              cx: xTau, cy: yEth, r: 6.2, fill: P.teal, stroke: P.white, "stroke-width": 2
            }));
          }

          // 同步检验游标与底部直接可拖动时间手柄
          const curX = sxT(curT);
          eG.appendChild(S.el("line", {
            x1: curX, y1: p2Y, x2: curX, y2: p2Y + p2H,
            stroke: P.slate, "stroke-width": 1.3, "stroke-dasharray": "4 3", opacity: 0.65
          }));
          eG.appendChild(S.el("circle", {
            cx: curX, cy: syE(curPt.E), r: 5.5,
            fill: isH1 ? P.teal : P.brand, stroke: P.white, "stroke-width": 1.8
          }));

          // 步数轴说明与实时游标数值条
          S.richText(eG, {
            x: 72, y: 724, w: 360, h: 22,
            text: "拖动时间游标检验每步：$\\bar{X}_t = " + curPt.mean.toFixed(2) + ",\\; \\lambda_t = " + fmtSigned(curPt.lam, 2) + "$",
            fontSize: 12.2, weight: 700, color: P.slate
          });
          S.mathLabel(eG, {
            x: 848, y: 735,
            tex: `p_t = ${curPt.pVal.toFixed(3)},\\quad E_t = ${curPt.E > 99 ? ">99" : curPt.E.toFixed(2)}`,
            size: 12.0, color: P.navy, anchor: "end", w: 220, h: 20
          });

          S.draggable(eG, {
            id: "ch25-b2-time",
            x: curX, y: p2Y + p2H, r: 11,
            color: isH1 ? P.teal : P.brand,
            pulse: !isThumb && isFree,
            ctx,
            onDrag(svgX) {
              const frac = clampVal((svgX - plotX) / plotW, 0, 1);
              sim.curT = clampVal(Math.round(frac * B2_MAX_T), 1, B2_MAX_T);
              sim.userOverride = true;
            }
          });

          /* ---------- 中间轻量分隔线 ---------- */
          g.appendChild(S.el("line", {
            x1: 882, y1: 160, x2: 882, y2: 752, stroke: "#E2E8F0", "stroke-width": 1.2
          }));

          /* ---------- 右侧开放舞台：40 组实测误报率对比 + H_1 检出功效与指数突破 ---------- */
          S.richText(g, {
            x: 900, y: 156, w: 460, h: 32,
            text: "$40$ 组独立试验统计：误报控制与检出功效",
            fontSize: 17.8, weight: 800, color: P.navy
          });
          mathPill(g, S, {
            x: 1548, y: 172, w: 156, h: 28, anchor: "end",
            text: `第 ${sim.batchCount || 1} 批 · $40$ 组`,
            color: P.teal, bg: P.tealPale, fontSize: 12.2
          });

          // 右上：H_0 下 40 组累计 I 类误报率柱状对比 + 40 点实况矩阵 (y: 196..464)
          const rTopOp = isPower ? 0.56 : 1.0;
          const rtG = S.el("g", { opacity: rTopOp });
          g.appendChild(rtG);
          const fpHot = isPeek || isEproc || hKey === "ville";

          rtG.appendChild(S.el("rect", {
            x: 900, y: 196, width: 648, height: 268, rx: 12,
            fill: P.white, stroke: fpHot ? P.brand : "#CBD5E1", "stroke-width": fpHot ? 1.8 : 1.2
          }));
          S.richText(rtG, {
            x: 918, y: 205, w: 410, h: 24,
            text: "零假设 $H_0$ 累计 I 类误报率（$40$ 组各 $100$ 步）",
            fontSize: 13.4, weight: 800, color: P.navy
          });
          mathPill(rtG, S, {
            x: 1532, y: 217, w: 150, h: 22, anchor: "end",
            tex: `\\text{名义上限 } \\alpha = ${fmtPct(alpha, 0)}`,
            color: P.gold, bg: P.goldPale, fontSize: 11.4
          });

          const barX = 1044, barW = 396;
          const fpMax = Math.max(0.55, data.fpPRate * 1.18);
          const xAlphaBar = barX + (alpha / fpMax) * barW;

          function renderFpRow(yR, label, rate, hits, col, flags) {
            S.richText(rtG, {
              x: 914, y: yR + 3, w: 124, h: 22,
              text: label, fontSize: 12.6, weight: 700, color: P.ink, anchor: "left"
            });
            rtG.appendChild(S.el("rect", { x: barX, y: yR, width: barW, height: 24, rx: 6, fill: "#F1F5F9" }));
            const wFill = Math.max(3, barW * clampVal(rate / fpMax, 0, 1));
            rtG.appendChild(S.el("rect", { x: barX, y: yR, width: wFill, height: 24, rx: 6, fill: col }));
            S.tex(rtG, {
              x: barX + barW + 8, y: yR + 1, w: 88, h: 22,
              tex: `${fmtPct(rate, 1)}\\;(${hits})`, fontSize: 12.2, color: col, align: "left"
            });

            // 40 组微点矩阵（2 行 x 20 列，实心点 = 发生误报的试验流）
            const dotY0 = yR + 34;
            for (let i = 0; i < B2_TRIALS; i++) {
              const r = Math.floor(i / 20);
              const c = i % 20;
              rtG.appendChild(S.el("circle", {
                cx: barX + 8 + c * 19.8, cy: dotY0 + r * 14, r: 4.6,
                fill: flags[i] ? col : "#E2E8F0",
                stroke: flags[i] ? col : "#CBD5E1", "stroke-width": 1
              }));
            }
          }

          renderFpRow(246, "固定 $p$ 值窥视", data.fpPRate, data.fpP, P.red, data.h0PFlags);
          renderFpRow(340, "押注 $e$-过程", data.fpERate, data.fpE, P.brand, data.h0EFlags);

          // 贯穿两柱的 Ville 名义上限红金虚线
          rtG.appendChild(S.el("line", {
            x1: xAlphaBar, y1: 238, x2: xAlphaBar, y2: 372,
            stroke: P.gold, "stroke-width": 2.0, "stroke-dasharray": "5 4"
          }));

          S.richText(rtG, {
            x: 918, y: 428, w: 612, h: 24,
            text: `实测对照：窥视 $p$ 值误报达名义 $\\alpha$ 的 $${(data.fpPRate / alpha).toFixed(1)}\\times$；押注 $e$-过程严守 $\\mathrm{Ville}$ 上界`,
            fontSize: 12.2, weight: 700, color: P.slate, align: "center"
          });

          // 右下：H_1 真实漂移下的检出功效与指数财富曲线群 (y: 478..752)
          const rBotOp = (isPeek || isEproc) ? 0.62 : 1.0;
          const rbG = S.el("g", { opacity: rBotOp });
          g.appendChild(rbG);
          const powHot = isPower || hKey === "wealth";

          rbG.appendChild(S.el("rect", {
            x: 900, y: 478, width: 648, height: 274, rx: 12,
            fill: P.white, stroke: powHot ? P.teal : "#CBD5E1", "stroke-width": powHot ? 1.9 : 1.2
          }));
          S.richText(rbG, {
            x: 918, y: 487, w: 420, h: 24,
            text: `备择 $H_1$ 检出功效（$\\mu_1 = ${data.mu1.toFixed(2)}$，$8$ 条样本轨迹）`,
            fontSize: 13.4, weight: 800, color: P.navy
          });
          mathPill(rbG, S, {
            x: 1532, y: 499, w: 162, h: 22, anchor: "end",
            tex: `e\\text{-检出 } ${fmtPct(data.powERate, 0)}\\;(${data.powE}/40)`,
            color: P.teal, bg: P.tealPale, fontSize: 11.4
          });

          // 迷你指数上升曲线图（8 条 H_1 样本轨迹 + 阈值线 1/α）
          const mX = 958, mY = 522, mW = 564, mH = 124;
          const msx = tv => mX + (tv / B2_MAX_T) * mW;
          const mLogLo = Math.log10(0.3);
          const mLogHi = Math.log10(Math.max(150, data.eTh * 4));
          const msy = ev => {
            const lv = Math.log10(clampVal(ev, 0.3, Math.pow(10, mLogHi)));
            return mY + mH - ((lv - mLogLo) / (mLogHi - mLogLo)) * mH;
          };

          rbG.appendChild(S.el("rect", { x: mX, y: mY, width: mW, height: mH, rx: 8, fill: "#F8FAFC", stroke: "#E2E8F0" }));
          const myTh = msy(data.eTh);
          rbG.appendChild(S.el("rect", { x: mX, y: mY, width: mW, height: Math.max(4, myTh - mY), rx: 6, fill: P.tealLight, "fill-opacity": 0.14 }));
          rbG.appendChild(S.el("line", { x1: mX, y1: myTh, x2: mX + mW, y2: myTh, stroke: P.gold, "stroke-width": 1.8, "stroke-dasharray": "6 4" }));
          S.mathLabel(rbG, { x: mX - 8, y: myTh, tex: `${data.eTh.toFixed(0)}`, size: 11.0, color: P.gold, anchor: "end", w: 36, h: 16 });
          S.mathLabel(rbG, { x: mX - 8, y: msy(1), tex: "1", size: 11.0, color: P.subtle, anchor: "end", w: 28, h: 16 });

          data.h1SamplePaths.forEach((pts, idx) => {
            const dS = pts.map((pt, j) => `${j === 0 ? "M" : "L"} ${msx(pt[0]).toFixed(1)} ${msy(pt[1]).toFixed(1)}`).join(" ");
            rbG.appendChild(S.el("path", {
              d: dS, fill: "none",
              stroke: idx === 0 ? P.teal : P.brandLight,
              "stroke-width": idx === 0 ? 2.4 : 1.35,
              opacity: idx === 0 ? 0.95 : 0.42
            }));
          });
          S.richText(rbG, {
            x: mX + 10, y: mY + 6, w: 250, h: 20,
            text: "真漂移下 $E_t$ 指数跨越 $1/\\alpha$ 停机",
            fontSize: 11.6, weight: 700, color: P.teal
          });

          // 下方 3 张功效指标卡 (y: 660..738)
          const powCards = [
            {
              x: 918, w: 196, col: P.teal, bg: P.tealPale,
              title: "$e$-过程 $H_1$ 检出率",
              tex: `${fmtPct(data.powERate, 1)}`
            },
            {
              x: 1126, w: 196, col: P.brand, bg: P.pale,
              title: "实测中位早停步数",
              tex: data.medianTauE !== null ? `\\tilde{\\tau}_e = ${data.medianTauE}` : "> 100"
            },
            {
              x: 1334, w: 196, col: P.gold, bg: P.goldPale,
              title: "理论 $\\mathrm{KL}$ 步数估算",
              tex: `\\tfrac{\\ln(1/\\alpha)}{D_{\\mathrm{KL}}} \\approx ${Math.round(data.klSteps)}`
            }
          ];
          powCards.forEach(pc => {
            rbG.appendChild(S.el("rect", {
              x: pc.x, y: 660, width: pc.w, height: 78, rx: 9,
              fill: pc.bg, stroke: pc.col, "stroke-opacity": 0.45, "stroke-width": 1.3
            }));
            S.richText(rbG, {
              x: pc.x + 6, y: 667, w: pc.w - 12, h: 20,
              text: pc.title, fontSize: 11.6, weight: 700, color: P.slate, align: "center"
            });
            S.tex(rbG, {
              x: pc.x + 6, y: 694, w: pc.w - 12, h: 32,
              tex: pc.tex, fontSize: 15.0, color: pc.col, align: "center"
            });
          });

          /* ---------- 底部联动 KaTeX 公式条 (y: 772..832) ---------- */
          S.linkedEq(g, {
            x: 56, y: 772, w: 1492, h: 60, fontSize: 15.6, ctx,
            tokens: [
              { tex: "E_t = \\prod_{s=1}^{t}\\bigl[1 + \\lambda_s(X_s - \\mu_0)\\bigr]", key: "wealth", color: P.brand, bg: P.pale, w: 344 },
              { text: "·", w: 24 },
              { tex: "\\mathbb{E}_{H_0}[E_t \\mid \\mathcal{F}_{t-1}] \\le E_{t-1}", key: "superm", color: P.teal, bg: P.tealPale, w: 274 },
              { text: "·", w: 24 },
              { tex: "\\mathbb{P}_{H_0}\\bigl(\\exists t \\ge 1 : E_t \\ge 1/\\alpha\\bigr) \\le \\alpha", key: "ville", color: P.gold, bg: P.goldPale, w: 344 }
            ]
          });
        }
      },

      /* ====================================================================
         节拍 3（证明）：主动验证定价阈值 2c < H|q - p| 与 EVSI 二维相图
         ==================================================================== */
      {
        tag: "证明",
        shortTitle: "验证定价阈值与相图",
        title: "主动验证定价阈值 $2c < H|q - p|$ 与 $\\mathrm{EVSI}$ 二维相图",
        core: "验证期望信息价值为 $\\mathrm{EVSI} = \\frac{1}{2}H|q-p|$；当且仅当 $2c < H|q-p|$ 时付费验证产生严格正净收益",
        caption: "依次推导不验证损失与验后总代价之差、观察二维相图临界直线 $2c = H|q-p|$ 切分两类最优决策区、调节视野 $H$ 观察边界旋转，最后直接拖动相图二维手柄实时跨越边界。",
        steps: [
          {
            short: "推导不验证损失 $L_{\\mathrm{no}}$ 与验后代价 $L_{\\mathrm{ver}}$",
            focus: "derive",
            duration: 7.2,
            caption: "先看右侧代数推导：对称先验下不验证直接盲选的期望损失为 $L_{\\mathrm{no}} = \\frac{1}{2}H$；支付成本 $c$ 探测后，验后仍误选概率降至 $\\frac{1}{2}(1-|q-p|)$，信息价值恰为 $\\mathrm{EVSI} = \\frac{1}{2}H|q-p|$。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              params.cost = 1.8;
              params.sep = 0.42;
              params.H = 16;
              syncDockSlider(0, 1.8, "1.8");
              syncDockSlider(1, 0.42, "0.42");
              syncDockSlider(2, 16, "16 步");
            }
          },
          {
            short: "相图临界边界 $2c = H|q-p|$ 切分决策两区",
            focus: "phase",
            duration: 7.2,
            caption: "聚焦左侧 $(c, |q-p|)$ 二维相图：过原点的临界射线 $|q-p| = \\frac{2c}{H}$ 将平面一分为二。左上方青色区满足 $2c < H|q-p|$ 应主动验证；右下方金色区满足 $2c \\ge H|q-p|$ 验证亏损，应直接沿用旧信念。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              params.cost = 3.8;
              params.sep = 0.24;
              params.H = 16;
              syncDockSlider(0, 3.8, "3.8");
              syncDockSlider(1, 0.24, "0.24");
              syncDockSlider(2, 16, "16 步");
            }
          },
          {
            short: "后续利用视野 $H$ 拉长使临界线倾角压低",
            focus: "horizon",
            duration: 7.0,
            caption: "固定成本 $c=2.8$ 与区分度 $|q-p|=0.30$，将后续利用视野 $H$ 从 $10$ 步拉长至 $26$ 步：临界射线 $|q-p| = 2c/H$ 顺时针下倾，青色验证区持续扩张，同一笔探测由亏损转为盈利。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              params.cost = 2.8;
              params.sep = 0.30;
              params.H = 10;
              syncDockSlider(0, 2.8, "2.8");
              syncDockSlider(1, 0.30, "0.30");
              syncDockSlider(2, 10, "10 步");
            }
          },
          {
            short: "直接拖动相图二维手柄，实时观察决策翻转",
            focus: "free",
            duration: 7.0,
            caption: "自由操作模式：直接在左侧相图内二维拖动圆点改变 $(c, |q-p|)$，跨越临界直线 $2c = H|q-p|$ 观察最优决策翻转与右侧净收益条 $\\mathrm{NetGain} = \\frac{1}{2}H|q-p| - c$ 的实时正负切换。",
            onEnter(sim) {
              sim.userOverride = false;
              sim.stepClock = 0;
            }
          }
        ],
        controls: [
          {
            id: "cost",
            type: "slider",
            label: "验证成本 $c$",
            min: 0.2, max: 5.8, step: 0.1, default: 1.8,
            format: v => Number(v).toFixed(1)
          },
          {
            id: "sep",
            type: "slider",
            label: "区分度 $|q - p|$",
            min: 0.00, max: 0.80, step: 0.02, default: 0.42,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "H",
            type: "slider",
            label: "利用视野 $H$",
            min: 6, max: 28, step: 2, default: 16,
            format: v => `${v} 步`
          },
          {
            id: "presetProbe",
            type: "button",
            label: "划算验证例",
            tone: "teal",
            onClick: (p, sim, h) => {
              p.cost = 1.4; p.sep = 0.48; p.H = 16;
              if (sim) sim.userOverride = true;
              syncDockSlider(0, 1.4, "1.4");
              syncDockSlider(1, 0.48, "0.48");
              syncDockSlider(2, 16, "16 步");
              if (h && h.rerender) h.rerender();
            }
          },
          {
            id: "presetSkip",
            type: "button",
            label: "沿用旧信念例",
            tone: "gold",
            onClick: (p, sim, h) => {
              p.cost = 4.0; p.sep = 0.24; p.H = 16;
              if (sim) sim.userOverride = true;
              syncDockSlider(0, 4.0, "4.0");
              syncDockSlider(1, 0.24, "0.24");
              syncDockSlider(2, 16, "16 步");
              if (h && h.rerender) h.rerender();
            }
          }
        ],
        sim: {
          init() {
            return { stepClock: 0, userOverride: false };
          },
          step(sim, dt, params, stepInfo) {
            if (!sim) return;
            const safeDt = Math.min(0.06, Math.max(0.001, dt));
            const focus = (stepInfo && stepInfo.stepFocus) || "free";
            sim.stepClock += safeDt;

            if (!sim.userOverride) {
              if (focus === "phase") {
                const u = clampVal((sim.stepClock - 0.6) / 5.2, 0, 1);
                const ease = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
                const cNow = Math.round((3.8 + (1.5 - 3.8) * ease) * 10) / 10;
                const sNow = Math.round((0.24 + (0.52 - 0.24) * ease) * 50) / 50;
                if (Math.abs(params.cost - cNow) >= 0.09) {
                  params.cost = cNow;
                  syncDockSlider(0, cNow, cNow.toFixed(1));
                }
                if (Math.abs(params.sep - sNow) >= 0.019) {
                  params.sep = sNow;
                  syncDockSlider(1, sNow, sNow.toFixed(2));
                }
              } else if (focus === "horizon") {
                const u = clampVal((sim.stepClock - 0.5) / 5.0, 0, 1);
                const ease = 1 - Math.pow(1 - u, 3);
                const hRaw = 10 + (26 - 10) * ease;
                const hSnap = Math.round(hRaw / 2) * 2;
                if (params.H !== hSnap) {
                  params.H = hSnap;
                  syncDockSlider(2, hSnap, `${hSnap} 步`);
                }
              }
            }
          },
          onParamChange(sim) {
            if (!sim) return;
            sim.userOverride = true;
          }
        },
        render(g, progress, params, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const isThumb = !!ctx.isThumbnail;
          const sim = ctx.sim || { stepClock: 0, userOverride: true };
          const stepFocus = isThumb ? "free" : (ctx.stepFocus || "free");
          const hKey = ctx.hoverKey || null;

          const m = solveVerificationPricing(
            isThumb ? 1.8 : params.cost,
            isThumb ? 0.42 : params.sep,
            isThumb ? 16 : params.H
          );

          const isDerive = stepFocus === "derive";
          const isPhase = stepFocus === "phase";
          const isHorizon = stepFocus === "horizon";
          const isFree = stepFocus === "free";

          const leftOp = isDerive ? 0.54 : 1.0;
          const rightOp = isPhase ? 0.68 : 1.0;

          /* ---------- 左侧开放舞台：交互式二维主动验证定价相图 (c, |q - p|) ---------- */
          const lg = S.el("g", { opacity: leftOp });
          g.appendChild(lg);

          S.richText(lg, {
            x: 56, y: 156, w: 470, h: 32,
            text: "二维主动验证定价相图（直接拖动圆点跨界）",
            fontSize: 18.0, weight: 800, color: P.navy
          });
          mathPill(lg, S, {
            x: 804, y: 172, w: 238, h: 28, anchor: "end",
            text: m.shouldVerify ? "最优决策：主动验证（$\\mathrm{EVSI} > c$）" : "最优决策：沿用旧信念（$\\mathrm{EVSI} \\le c$）",
            color: m.shouldVerify ? P.teal : P.gold,
            bg: m.shouldVerify ? P.tealPale : P.goldPale,
            fontSize: 12.2
          });

          const phaseHot = isPhase || isHorizon || hKey === "thresh";
          lg.appendChild(S.el("rect", {
            x: 56, y: 196, width: 748, height: 556, rx: 12,
            fill: P.white, stroke: phaseHot ? (m.shouldVerify ? P.teal : P.gold) : "#CBD5E1",
            "stroke-width": phaseHot ? 1.9 : 1.25
          }));

          const px = 128, py = 228, pw = 642, ph = 414;
          const cMax = 6.0, sMax = 0.85;
          const sx = cVal => px + (clampVal(cVal, 0, cMax) / cMax) * pw;
          const sy = sVal => py + ph - (clampVal(sVal, 0, sMax) / sMax) * ph;

          // 相区精确多边形填充：边界 |q - p| = 2c / H
          const cAtTop = (m.H * sMax) / 2;
          const sAtRight = (2 * cMax) / m.H;
          let probePoly, blindPoly, bX2, bY2;
          if (cAtTop <= cMax) {
            bX2 = sx(cAtTop);
            bY2 = sy(sMax);
            probePoly = `${sx(0)},${sy(0)} ${sx(0)},${sy(sMax)} ${bX2.toFixed(1)},${bY2.toFixed(1)}`;
            blindPoly = `${sx(0)},${sy(0)} ${bX2.toFixed(1)},${bY2.toFixed(1)} ${sx(cMax)},${sy(sMax)} ${sx(cMax)},${sy(0)}`;
          } else {
            bX2 = sx(cMax);
            bY2 = sy(sAtRight);
            probePoly = `${sx(0)},${sy(0)} ${sx(0)},${sy(sMax)} ${sx(cMax)},${sy(sMax)} ${bX2.toFixed(1)},${bY2.toFixed(1)}`;
            blindPoly = `${sx(0)},${sy(0)} ${bX2.toFixed(1)},${bY2.toFixed(1)} ${sx(cMax)},${sy(0)}`;
          }

          lg.appendChild(S.el("polygon", { points: probePoly, fill: "rgba(15,118,110,0.12)" }));
          lg.appendChild(S.el("polygon", { points: blindPoly, fill: "rgba(180,83,9,0.10)" }));

          // 网格线与刻度
          [0, 1, 2, 3, 4, 5, 6].forEach(cv => {
            const xx = sx(cv);
            lg.appendChild(S.el("line", {
              x1: xx, y1: py, x2: xx, y2: py + ph,
              stroke: cv === 0 ? P.slate : "#E2E8F0", "stroke-width": cv === 0 ? 1.7 : 1
            }));
            S.mathLabel(lg, { x: xx, y: py + ph + 16, tex: cv.toFixed(1), size: 11.8, color: P.subtle, w: 36, h: 18 });
          });
          [0.0, 0.2, 0.4, 0.6, 0.8].forEach(sv => {
            const yy = sy(sv);
            lg.appendChild(S.el("line", {
              x1: px, y1: yy, x2: px + pw, y2: yy,
              stroke: sv === 0 ? P.slate : "#E2E8F0", "stroke-width": sv === 0 ? 1.7 : 1
            }));
            S.mathLabel(lg, { x: px - 10, y: yy, tex: sv.toFixed(2), size: 11.8, color: P.subtle, anchor: "end", w: 42, h: 18 });
          });

          // 轻柔等净收益参考虚线（NetGain = +2 与 -2）
          [{ ng: 2, col: P.teal }, { ng: -2, col: P.gold }].forEach(iso => {
            // (1/2) H s - c = ng  =>  s = 2(c + ng) / H
            const ptsIso = [];
            for (let k = 0; k <= 30; k++) {
              const cv = (cMax * k) / 30;
              const sv = (2 * (cv + iso.ng)) / m.H;
              if (sv >= 0 && sv <= sMax) ptsIso.push([sx(cv), sy(sv)]);
            }
            if (ptsIso.length >= 2) {
              const dI = ptsIso.map((pt, i) => `${i === 0 ? "M" : "L"} ${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`).join(" ");
              lg.appendChild(S.el("path", {
                d: dI, fill: "none", stroke: iso.col, "stroke-width": 1.15, "stroke-dasharray": "4 5", opacity: 0.45
              }));
            }
          });

          // 坐标轴外框与数学标题
          lg.appendChild(S.el("rect", { x: px, y: py, width: pw, height: ph, fill: "none", stroke: "#94A3B8", "stroke-width": 1.3 }));
          S.richText(lg, {
            x: px + pw / 2 - 120, y: py + ph + 30, w: 240, h: 22,
            text: "主动验证成本 $c$", fontSize: 13.4, weight: 800, color: P.navy, align: "center"
          });
          S.richText(lg, {
            x: 66, y: 202, w: 180, h: 22,
            text: "信念区分度 $|q - p|$", fontSize: 13.0, weight: 800, color: P.navy
          });

          // 临界边界射线 2c = H|q - p|
          lg.appendChild(S.el("line", {
            x1: sx(0), y1: sy(0), x2: bX2, y2: bY2,
            stroke: P.navy, "stroke-width": 3.0, "stroke-dasharray": "8 5"
          }));

          // 相区角标（固定于对角安全留白处，绝不遮挡）
          lg.appendChild(S.el("rect", {
            x: px + 14, y: py + 14, width: 204, height: 52, rx: 9,
            fill: "rgba(255,255,255,0.94)", stroke: P.teal, "stroke-width": 1.4
          }));
          S.richText(lg, { x: px + 20, y: py + 19, w: 192, h: 20, text: "主动验证区", fontSize: 14.0, weight: 800, color: P.teal, align: "center" });
          S.tex(lg, { x: px + 20, y: py + 39, w: 192, h: 22, tex: "2c < H|q - p| \\;(\\mathrm{EVSI} > c)", fontSize: 11.8, color: P.slate, align: "center" });

          lg.appendChild(S.el("rect", {
            x: px + pw - 218, y: py + ph - 66, width: 204, height: 52, rx: 9,
            fill: "rgba(255,255,255,0.94)", stroke: P.gold, "stroke-width": 1.4
          }));
          S.richText(lg, { x: px + pw - 212, y: py + ph - 61, w: 192, h: 20, text: "直接沿用旧信念区", fontSize: 14.0, weight: 800, color: P.gold, align: "center" });
          S.tex(lg, { x: px + pw - 212, y: py + ph - 41, w: 192, h: 22, tex: "2c \\ge H|q - p| \\;(\\mathrm{EVSI} \\le c)", fontSize: 11.8, color: P.slate, align: "center" });

          // 临界边界公式标签（沿边界中上方安全放置）
          const midBX = S.lerp(sx(0), bX2, 0.62);
          const midBY = S.lerp(sy(0), bY2, 0.62);
          S.tex(lg, {
            x: clampVal(midBX - 84, px + 224, px + pw - 178),
            y: clampVal(midBY - 30, py + 12, py + ph - 98),
            w: 168, h: 26,
            tex: `|q-p| = \\frac{2c}{${m.H}}`,
            fontSize: 12.6, color: P.navy, align: "center",
            bg: "rgba(255,255,255,0.95)", border: P.navy, rx: 6
          });

          // 当前操作点 (c, |q-p|) 的正交投影虚线与水平成本裕度线
          const ox = sx(m.c), oy = sy(m.s);
          const ptCol = m.shouldVerify ? P.teal : P.red;
          lg.appendChild(S.el("line", { x1: ox, y1: py + ph, x2: ox, y2: oy, stroke: ptCol, "stroke-width": 1.5, "stroke-dasharray": "4 3", opacity: 0.78 }));
          lg.appendChild(S.el("line", { x1: px, y1: oy, x2: ox, y2: oy, stroke: ptCol, "stroke-width": 1.5, "stroke-dasharray": "4 3", opacity: 0.78 }));

          // 水平显示到临界成本 c* 的距离（直观呈现 NetGain = c* - c）
          if (m.cStar <= cMax && m.cStar >= 0.05) {
            const xStar = sx(m.cStar);
            lg.appendChild(S.el("line", {
              x1: ox, y1: oy, x2: xStar, y2: oy,
              stroke: ptCol, "stroke-width": 4.2, opacity: 0.45
            }));
            lg.appendChild(S.el("circle", { cx: xStar, cy: oy, r: 4.2, fill: P.navy, stroke: P.white, "stroke-width": 1.5 }));
          }

          // 浮动操作点读数卡（安全裁切，避免遮挡角标）
          const fbW = 190, fbH = 48;
          const fbX = clampVal(ox > px + pw - 220 ? ox - fbW - 18 : ox + 18, px + 14, px + pw - fbW - 10);
          const fbY = clampVal(oy < py + 84 ? oy + 16 : oy - fbH - 16, py + 72, py + ph - fbH - 72);
          lg.appendChild(S.el("rect", {
            x: fbX, y: fbY, width: fbW, height: fbH, rx: 8,
            fill: "rgba(255,255,255,0.96)", stroke: ptCol, "stroke-width": 1.4,
            filter: "url(#rlm-shadow)"
          }));
          S.tex(lg, {
            x: fbX + 6, y: fbY + 3, w: fbW - 12, h: 21,
            tex: `c = ${m.c.toFixed(1)},\\; |q-p| = ${m.s.toFixed(2)}`,
            fontSize: 12.0, color: P.navy, align: "center"
          });
          S.tex(lg, {
            x: fbX + 6, y: fbY + 24, w: fbW - 12, h: 21,
            tex: `c^* = \\tfrac{1}{2}H|q-p| = ${m.cStar.toFixed(2)}`,
            fontSize: 11.8, color: ptCol, align: "center"
          });

          // 相图内二维可拖动点手柄 (c, |q - p|)
          S.draggable(lg, {
            id: "ch25-b3-point",
            x: ox, y: oy, r: 12.5,
            color: ptCol,
            pulse: !isThumb && (isFree || isPhase),
            ctx,
            onDrag(svgX, svgY) {
              const rawC = clampVal((svgX - px) / pw, 0, 1) * cMax;
              const rawS = clampVal((py + ph - svgY) / ph, 0, 1) * sMax;
              const snapC = clampVal(Math.round(rawC * 10) / 10, B3_C_MIN, B3_C_MAX);
              const snapS = clampVal(Math.round(rawS * 50) / 50, B3_S_MIN, B3_S_MAX);
              params.cost = snapC;
              params.sep = snapS;
              sim.userOverride = true;
              syncDockSlider(0, snapC, snapC.toFixed(1));
              syncDockSlider(1, snapS, snapS.toFixed(2));
            }
          });

          // 左卡底部实时判据一行汇总
          S.tex(lg, {
            x: 74, y: 708, w: 712, h: 32,
            tex: m.shouldVerify
              ? `2c = ${(2 * m.c).toFixed(1)} < H|q-p| = ${(m.H * m.s).toFixed(2)} \\;\\Longrightarrow\\; \\text{净增 } +${m.netGain.toFixed(2)}\\text{，值得主动验证}`
              : `2c = ${(2 * m.c).toFixed(1)} \\ge H|q-p| = ${(m.H * m.s).toFixed(2)} \\;\\Longrightarrow\\; \\text{净亏 } ${m.netGain.toFixed(2)}\\text{，直接沿用旧信念}`,
            fontSize: 13.6, color: ptCol, align: "center",
            bg: m.shouldVerify ? P.tealPale : P.goldPale, rx: 7
          });

          /* ---------- 中间轻量分隔线 ---------- */
          g.appendChild(S.el("line", {
            x1: 822, y1: 160, x2: 822, y2: 752, stroke: "#E2E8F0", "stroke-width": 1.2
          }));

          /* ---------- 右侧开放舞台：EVSI 精确推导卡 + 期望损失对比与净收益表 ---------- */
          const rg = S.el("g", { opacity: rightOp });
          g.appendChild(rg);

          S.richText(rg, {
            x: 840, y: 156, w: 480, h: 32,
            text: "样本信息期望价值（$\\mathrm{EVSI}$）精确推导与净收益",
            fontSize: 18.0, weight: 800, color: P.navy
          });
          mathPill(rg, S, {
            x: 1548, y: 172, w: 146, h: 28, anchor: "end",
            tex: `\\text{利用视野 } H = ${m.H}`,
            color: P.brand, bg: P.pale, fontSize: 12.4
          });

          // 上部：4 步精确代数推导卡 (x: 840..1548, y: 196..464)
          rg.appendChild(S.el("rect", {
            x: 840, y: 196, width: 708, height: 268, rx: 12,
            fill: "#F8FAFC", stroke: isDerive ? P.brand : "#CBD5E1", "stroke-width": isDerive ? 1.8 : 1.25
          }));
          S.richText(rg, {
            x: 858, y: 205, w: 672, h: 24,
            text: "对称先验 $(\\tfrac{1}{2}, \\tfrac{1}{2})$、后续利用视野 $H$ 步、探针两态阳性率 $(p, q)$：",
            fontSize: 12.8, weight: 700, color: P.slate
          });

          const derivRows = [
            {
              y: 234, col: P.gold, bg: P.goldPale, hot: isDerive,
              tag: "① 不验证损失",
              tex: `L_{\\mathrm{no}} = \\tfrac{1}{2} H = ${m.lossNo.toFixed(2)}`
            },
            {
              y: 290, col: P.slate, bg: "#F1F5F9", hot: isDerive,
              tag: "② 验后总代价",
              tex: `L_{\\mathrm{ver}} = c + \\tfrac{1}{2}H(1 - |q-p|) = ${m.c.toFixed(1)} + ${m.lossRem.toFixed(2)} = ${m.lossVer.toFixed(2)}`
            },
            {
              y: 346, col: P.teal, bg: P.tealPale, hot: isDerive || hKey === "evsi",
              tag: "③ 信息价值",
              tex: `\\mathrm{EVSI} = L_{\\mathrm{no}} - L_{\\mathrm{rem}} = \\tfrac{1}{2}H|q-p| = ${m.evsi.toFixed(2)}`
            },
            {
              y: 402, col: m.shouldVerify ? P.brand : P.red, bg: m.shouldVerify ? P.pale : P.redPale,
              hot: isPhase || isHorizon || hKey === "net" || hKey === "thresh",
              tag: "④ 净收益判据",
              tex: `\\mathrm{NetGain} = \\tfrac{1}{2}H|q-p| - c = ${fmtSigned(m.netGain, 2)} > 0 \\;\\Longleftrightarrow\\; 2c < H|q-p|`
            }
          ];
          derivRows.forEach(dr => {
            rg.appendChild(S.el("rect", {
              x: 856, y: dr.y, width: 676, height: 48, rx: 9,
              fill: dr.hot ? dr.bg : P.white,
              stroke: dr.col, "stroke-opacity": dr.hot ? 0.85 : 0.30,
              "stroke-width": dr.hot ? 1.8 : 1.1
            }));
            mathPill(rg, S, {
              x: 866, y: dr.y + 24, w: 112, h: 24, anchor: "start",
              text: dr.tag, color: dr.col, bg: P.white, fontSize: 11.4, strokeOpacity: 0.45
            });
            S.tex(rg, {
              x: 984, y: dr.y + 6, w: 540, h: 36,
              tex: dr.tex, fontSize: 13.0, color: P.navy, align: "left"
            });
          });

          // 下部：期望损失堆叠对照条 + 有符号 NetGain 仪表 (x: 840..1548, y: 478..752)
          rg.appendChild(S.el("rect", {
            x: 840, y: 478, width: 708, height: 274, rx: 12,
            fill: P.white, stroke: "#CBD5E1", "stroke-width": 1.25
          }));
          S.richText(rg, {
            x: 858, y: 488, w: 460, h: 24,
            text: "决策损失分解：$L_{\\mathrm{no}}$ vs $L_{\\mathrm{ver}} = L_{\\mathrm{rem}} + c$",
            fontSize: 13.6, weight: 800, color: P.navy
          });

          const lBarX = 992, lBarW = 452;
          const maxLossScale = Math.max(12, m.lossNo * 1.15, m.lossVer * 1.12);
          const lToW = val => clampVal(val / maxLossScale, 0, 1) * lBarW;

          // 条 1：不验证期望损失 L_no
          S.richText(rg, { x: 856, y: 525, w: 130, h: 22, text: "不验证损失 $L_{\\mathrm{no}}$", fontSize: 12.2, weight: 700, color: P.gold });
          rg.appendChild(S.el("rect", { x: lBarX, y: 522, width: lBarW, height: 26, rx: 6, fill: "#F1F5F9" }));
          const wNo = lToW(m.lossNo);
          rg.appendChild(S.el("rect", { x: lBarX, y: 522, width: Math.max(4, wNo), height: 26, rx: 6, fill: "#F59E0B" }));
          S.tex(rg, { x: lBarX + lBarW + 8, y: 523, w: 76, h: 24, tex: m.lossNo.toFixed(2), fontSize: 12.8, color: P.gold, align: "left" });

          // 条 2：主动验证总代价 L_ver = L_rem + c
          S.richText(rg, { x: 856, y: 563, w: 130, h: 22, text: "验证总代价 $L_{\\mathrm{ver}}$", fontSize: 12.2, weight: 700, color: P.navy });
          rg.appendChild(S.el("rect", { x: lBarX, y: 560, width: lBarW, height: 26, rx: 6, fill: "#F1F5F9" }));
          const wRem = lToW(m.lossRem);
          const wCost = lToW(m.c);
          rg.appendChild(S.el("rect", { x: lBarX, y: 560, width: Math.max(3, wRem), height: 26, rx: 5, fill: "#64748B" }));
          rg.appendChild(S.el("rect", { x: lBarX + wRem, y: 560, width: Math.max(3, wCost), height: 26, rx: 5, fill: m.shouldVerify ? P.teal : P.red }));
          if (wRem > 62) {
            S.tex(rg, { x: lBarX, y: 561, w: wRem, h: 24, tex: `L_{\\mathrm{rem}}`, fontSize: 11.4, color: P.white });
          }
          if (wCost > 34) {
            S.tex(rg, { x: lBarX + wRem, y: 561, w: wCost, h: 24, tex: "c", fontSize: 11.6, color: P.white });
          }
          // 竖直虚线对齐 L_no，使节省/超支一目了然
          rg.appendChild(S.el("line", {
            x1: lBarX + wNo, y1: 518, x2: lBarX + wNo, y2: 592,
            stroke: P.navy, "stroke-width": 1.6, "stroke-dasharray": "4 3"
          }));
          S.tex(rg, { x: lBarX + lBarW + 8, y: 561, w: 76, h: 24, tex: m.lossVer.toFixed(2), fontSize: 12.8, color: m.shouldVerify ? P.teal : P.red, align: "left" });

          // 有符号双向 NetGain 柱表（以 0 为中心向右盈利、向左亏损）(y: 612..690)
          rg.appendChild(S.el("rect", {
            x: 858, y: 606, width: 672, height: 82, rx: 10,
            fill: m.shouldVerify ? P.tealPale : P.redPale,
            stroke: m.shouldVerify ? P.teal : P.red, "stroke-opacity": 0.45, "stroke-width": 1.3
          }));
          S.richText(rg, {
            x: 874, y: 614, w: 320, h: 22,
            text: "验证净收益 $\\mathrm{NetGain} = \\frac{1}{2}H|q-p| - c$",
            fontSize: 12.8, weight: 800, color: P.navy
          });
          S.tex(rg, {
            x: 1310, y: 612, w: 206, h: 26,
            tex: `${m.evsi.toFixed(2)} - ${m.c.toFixed(1)} = ${fmtSigned(m.netGain, 2)}`,
            fontSize: 14.0, color: m.shouldVerify ? P.teal : P.red, align: "right"
          });

          const ngX0 = 878, ngW = 632, ngMid = ngX0 + ngW / 2, ngY = 642;
          const ngSpan = 6.5;
          rg.appendChild(S.el("rect", { x: ngX0, y: ngY, width: ngW, height: 18, rx: 6, fill: P.white, stroke: "#CBD5E1" }));
          const ngFrac = clampVal(m.netGain / ngSpan, -1, 1);
          const ngPxW = Math.abs(ngFrac) * (ngW / 2 - 4);
          if (ngPxW > 2) {
            rg.appendChild(S.el("rect", {
              x: ngFrac >= 0 ? ngMid : ngMid - ngPxW, y: ngY + 2,
              width: ngPxW, height: 14, rx: 4,
              fill: ngFrac >= 0 ? P.teal : P.red
            }));
          }
          rg.appendChild(S.el("line", { x1: ngMid, y1: ngY - 3, x2: ngMid, y2: ngY + 21, stroke: P.navy, "stroke-width": 2.0 }));
          S.mathLabel(rg, { x: ngX0 + 24, y: ngY + 30, tex: "-6", size: 10.8, color: P.red, w: 30, h: 16 });
          S.mathLabel(rg, { x: ngMid, y: ngY + 30, tex: "0", size: 10.8, color: P.navy, w: 24, h: 16 });
          S.mathLabel(rg, { x: ngX0 + ngW - 24, y: ngY + 30, tex: "+6", size: 10.8, color: P.teal, w: 30, h: 16 });

          // 定理 25.2 补注：零区分度或非决策翻转下 EVSI = 0
          S.richText(rg, {
            x: 858, y: 702, w: 672, h: 40,
            text: "几何边界（定理 25.2）：若 $|q-p|=0$ 或观测后验无法使最优动作翻转，则即便减少信息熵，$\\mathrm{EVSI}=0$，付费验证恒净亏成本 $-c$。",
            fontSize: 12.4, weight: 600, color: P.slate, lineHeight: 1.4
          });

          /* ---------- 底部联动 KaTeX 公式条 (y: 772..832) ---------- */
          S.linkedEq(g, {
            x: 56, y: 772, w: 1492, h: 60, fontSize: 16.0, ctx,
            tokens: [
              { tex: "\\mathrm{EVSI} = \\tfrac{1}{2}H|q - p|", key: "evsi", color: P.teal, bg: P.tealPale, w: 232 },
              { text: "·", w: 26 },
              { tex: "\\mathrm{NetGain} = \\mathrm{EVSI} - c = L_{\\mathrm{no}} - L_{\\mathrm{ver}}", key: "net", color: P.brand, bg: P.pale, w: 360 },
              { text: "·", w: 26 },
              { tex: "\\mathrm{NetGain} > 0 \\;\\Longleftrightarrow\\; 2c < H|q - p|", key: "thresh", color: P.gold, bg: P.goldPale, w: 344 }
            ]
          });
        }
      },

      /* ====================================================================
         节拍 4（自测）：第 25 章随堂数学自测（完整离线 KaTeX 排版）
         ==================================================================== */
      {
        tag: "自测",
        shortTitle: "随堂数学自测",
        title: "第 25 章随堂数学自测：证伪门控、$\\mathrm{Ville}$ 不等式与验证定价",
        core: "检验对 $\\mathrm{Ville}$ 不等式阈值、$p$ 值窥视误报膨胀、独立证伪门控与 $2c < H|q-p|$ 定价判据的掌握",
        caption: "请完成以下 $3$ 道随堂自测题（含 $2$ 道数值计算题与 $1$ 道机制辨析题），实时核对解析并记录本章掌握进度。",
        duration: 4,
        render(g, progress, params, S) {
          const P = S.P;
          const cols = [
            {
              x: 56, title: "一、主观知识自噬与独立证伪门控", accent: P.red, bg: P.redPale,
              lines: [
                "代理评分分解：$\\hat{r}(\\pi) = r_{\\mathrm{true}}(\\pi) + \\varepsilon_{\\mathrm{hack}}(\\pi)$",
                "反事实准入门控：$\\hat{\\Delta}_{\\mathrm{cf}}(k) = \\hat{J}_{\\mathrm{ext}}(\\mathcal{B}_t\\cup\\{k\\}) - \\hat{J}_{\\mathrm{ext}}(\\mathcal{B}_t) > 0$",
                "分离公理：$\\nabla_{\\boldsymbol\\theta} J_{\\mathrm{train}} \\perp V_{\\mathrm{ver}}$，阻断同源写回自噬"
              ]
            },
            {
              x: 558, title: "二、随时有效押注 $e$-过程与 $\\mathrm{Ville}$ 界", accent: P.brand, bg: P.pale,
              lines: [
                "可预测押注财富：$E_t = \\prod_{s=1}^{t}[1 + \\lambda_s(X_s - \\mu_0)] \\ge 0$",
                "非负超鞅性质：$\\mathbb{E}_{H_0}[E_t \\mid \\mathcal{F}_{t-1}] \\le E_{t-1}$，$E_0 = 1$",
                "$\\mathrm{Ville}$ 不等式：$\\mathbb{P}_{H_0}(\\exists t \\ge 1 : E_t \\ge 1/\\alpha) \\le \\alpha$"
              ]
            },
            {
              x: 1060, title: "三、主动验证定价阈值与 $\\mathrm{EVSI}$ 相图", accent: P.teal, bg: P.tealPale,
              lines: [
                "样本信息期望价值：$\\mathrm{EVSI} = L_{\\mathrm{no}} - L_{\\mathrm{rem}} = \\frac{1}{2}H|q - p|$",
                "验证净收益：$\\mathrm{NetGain} = \\frac{1}{2}H|q - p| - c$",
                "相变判据：$\\mathrm{NetGain} > 0 \\iff 2c < H|q - p|$，视野 $H$ 越长越划算"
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
                x: c.x + 24, y: 254 + li * 78, w: 436, h: 64,
                text: ln, fontSize: 15.2, weight: 600, color: P.ink, lineHeight: 1.48
              });
            });
          });
        },
        questions: [
          {
            type: "number",
            prompt: "1. 依据 $\\mathrm{Ville}$ 不等式 $\\mathbb{P}_{H_0}(\\exists t \\ge 1 : E_t \\ge 1/\\alpha) \\le \\alpha$，若要求随时有效押注 $e$-过程在任意数据依赖停时下的 I 类误报率严格不超过 $\\alpha = 0.05$，拒绝零假设的财富阈值 $1/\\alpha$ 应设为多少？",
            answer: 20,
            tol: 0.1,
            explain: "代入 $\\alpha = 0.05$ 得拒绝阈值 $1 / \\alpha = 1 / 0.05 = 20$。因为 $E_t$ 在 $H_0$ 下为初值 $E_0=1$ 的非负超鞅，全时域任意停时下 $E_t$ 触及或越过 $20$ 的总概率严格不超过 $0.05$。"
          },
          {
            type: "choice",
            prompt: "2. 在永不停机的持续检验流中，为何每采一步就检验经典固定样本 $p_t \\le \\alpha$ 会破坏误报控制，而随时有效押注 $e$-过程能够免疫可选停机？",
            options: [
              "经典 $p_t$ 仅针对预先固定的单一样本量有效，反复窥视相当于对多时刻拒绝事件取并集使误报率持续膨胀；押注 $e$-过程要求下注比例 $\\lambda_t$ 在观测 $X_t$ 前锁定，在 $H_0$ 下构成非负超鞅并受 $\\mathrm{Ville}$ 不等式全时域保护",
              "因为固定样本 $p_t$ 仅适用于高斯分布且永远大于 $1$，而 $e$-过程无需任何可预测下注条件",
              "因为 $e$-过程将检验显著性阈值强行设为 $0$，在备择假设 $H_1$ 下也永不触发报警",
              "因为在零假设 $H_0$ 下样本均值 $\\bar{X}_t$ 必定单调发散到无穷大，导致 $p_t$ 失效"
            ],
            answer: 0,
            explain: "固定视野 $p$ 值未计入「边采边看」的多重检验膨胀（由重对数律，无限窥视下误报概率趋向 $1$）；押注 $e$-过程严格要求 $\\lambda_t$ 关于 $\\mathcal{F}_{t-1}$ 可测且乘子非负，构成公平或不利赌局，依 $\\mathrm{Ville}$ 不等式天然免疫任意可选停机。"
          },
          {
            type: "number",
            prompt: "3. 在主动验证定价判据 $2c < H|q - p|$ 中，已知后续利用视野 $H = 20$ 步、两世界下探针阳性率区分度 $|q - p| = 0.30$。为保证付费验证带来严格正净收益（$\\mathrm{NetGain} > 0$），单次验证成本的临界上限 $c^*$ 等于多少？",
            answer: 3,
            tol: 0.05,
            explain: "由 $\\mathrm{EVSI} = \\frac{1}{2} H |q - p| = \\frac{1}{2} \\times 20 \\times 0.30 = 3.0$，临界条件 $2c^* = H|q - p| = 6.0$ 给出 $c^* = 3.0$。只要单次验证成本 $c < 3.0$，主动验证即可创造严格正净收益。"
          }
        ]
      }
    ]
  });
})();
