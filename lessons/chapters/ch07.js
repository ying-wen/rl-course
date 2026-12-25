/* ==========================================================================
   第 7 章：多步学习与资格迹 (v2.1 分步引导与离线 KaTeX 版)
   4 节拍交互式矢量动画 · 严格对齐 Slides v2.1 Academic Blue 视觉语言
   统一数学记号：折扣率 γ、迹衰减 λ、资格迹 z_t(s)、泥地四步轨迹
   ========================================================================== */
(function () {
  "use strict";

  const GAMMA_MUD = 0.90;

  /* ---------- 通用数值与 UI 同步辅助函数 ---------- */
  function clampVal(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  function fmtSigned(v, digits) {
    const d = digits === undefined ? 3 : digits;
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
     核心数学引擎 1：节拍 1 λ-回报几何权重、冻结泥地验算与算子收缩系数
     ======================================================================== */
  function computeBeat1Math(lam, gamma) {
    const cLam = ((1 - lam) * gamma) / (1 - gamma * lam);
    const weights = [];
    let rem = 1;
    for (let n = 1; n <= 8; n++) {
      const w = (1 - lam) * Math.pow(lam, n - 1);
      weights.push({ n, labelTex: `n=${n}`, w, isTail: false });
      rem -= w;
    }
    const tailW = Math.max(0, rem);
    weights.push({ n: 9, labelTex: "n\\ge 9", w: tailW, isTail: true });

    // 四步泥地冻结价值表验算：S7 -> S4 -> S4 -> S4 -> G，冻结 V(S4)=0.50, V(G)=0
    const g1 = 0.5 * gamma;
    const g2 = 0.5 * Math.pow(gamma, 2);
    const g3 = 0.5 * Math.pow(gamma, 3);
    const gMc = Math.pow(gamma, 3);
    const gLam = (1 - lam) * (g1 + lam * g2 + lam * lam * g3) + Math.pow(lam, 3) * gMc;
    const effHorizon = lam >= 0.995 ? Infinity : 1 / (1 - lam);

    return { cLam, weights, g1, g2, g3, gMc, gLam, effHorizon };
  }

  /* ========================================================================
     核心数学引擎 2：节拍 2 泥地四步轨迹三种资格迹精确递推
     轨迹：S_0=S7 -> S_1=S4 -> S_2=S4 -> S_3=S4 -> S_4=G，R=(0,0,0,+1)
     零初值表 V(S7)=0, V(S4)=0, V(G)=0
     ======================================================================== */
  const MUD_STEPS = [
    { t: 0, s: "S7", sp: "S4", fromCell: [2, 2], toCell: [1, 2], r: 0, isSlip: false, isGoal: false },
    { t: 1, s: "S4", sp: "S4", fromCell: [1, 2], toCell: [1, 2], r: 0, isSlip: true,  isGoal: false },
    { t: 2, s: "S4", sp: "S4", fromCell: [1, 2], toCell: [1, 2], r: 0, isSlip: true,  isGoal: false },
    { t: 3, s: "S4", sp: "G",  fromCell: [1, 2], toCell: [0, 2], r: 1, isSlip: false, isGoal: true  }
  ];

  function computeMudTraces(lam, alpha, gamma) {
    const gm = gamma === undefined ? GAMMA_MUD : gamma;
    const gl = gm * lam;
    const st = {
      acc:   { zS7: 0, zS4: 0, vS7: 0, vS4: 0 },
      rep:   { zS7: 0, zS4: 0, vS7: 0, vS4: 0 },
      dutch: { zS7: 0, zS4: 0, vS7: 0, vS4: 0 }
    };
    const history = [];

    for (let i = 0; i < MUD_STEPS.length; i++) {
      const m = MUD_STEPS[i];
      const rec = { t: m.t, s: m.s, sp: m.sp, r: m.r, isSlip: m.isSlip, isGoal: m.isGoal };

      // 1. 累积迹：z_t(s) = γλ z_{t-1}(s) + I[s = S_t]
      {
        const x = st.acc;
        x.zS7 = x.zS7 * gl + (m.s === "S7" ? 1 : 0);
        x.zS4 = x.zS4 * gl + (m.s === "S4" ? 1 : 0);
        const vCurr = m.s === "S7" ? x.vS7 : x.vS4;
        const vNext = m.sp === "G" ? 0 : (m.sp === "S7" ? x.vS7 : x.vS4);
        const delta = m.r + gm * vNext - vCurr;
        const dS7 = alpha * delta * x.zS7;
        const dS4 = alpha * delta * x.zS4;
        x.vS7 += dS7;
        x.vS4 += dS4;
        rec.acc = { zS7: x.zS7, zS4: x.zS4, delta, dS7, dS4, vS7: x.vS7, vS4: x.vS4 };
      }

      // 2. 替代迹：z_t(S_t) = 1；非访问态按 γλ 衰减
      {
        const x = st.rep;
        x.zS7 = m.s === "S7" ? 1 : x.zS7 * gl;
        x.zS4 = m.s === "S4" ? 1 : x.zS4 * gl;
        const vCurr = m.s === "S7" ? x.vS7 : x.vS4;
        const vNext = m.sp === "G" ? 0 : (m.sp === "S7" ? x.vS7 : x.vS4);
        const delta = m.r + gm * vNext - vCurr;
        const dS7 = alpha * delta * x.zS7;
        const dS4 = alpha * delta * x.zS4;
        x.vS7 += dS7;
        x.vS4 += dS4;
        rec.rep = { zS7: x.zS7, zS4: x.zS4, delta, dS7, dS4, vS7: x.vS7, vS4: x.vS4 };
      }

      // 3. 荷兰迹（表格独热特征）：z_t(S_t) = (1 - α) γλ z_{t-1}(S_t) + 1
      {
        const x = st.dutch;
        x.zS7 = m.s === "S7" ? (1 - alpha) * gl * x.zS7 + 1 : x.zS7 * gl;
        x.zS4 = m.s === "S4" ? (1 - alpha) * gl * x.zS4 + 1 : x.zS4 * gl;
        const vCurr = m.s === "S7" ? x.vS7 : x.vS4;
        const vNext = m.sp === "G" ? 0 : (m.sp === "S7" ? x.vS7 : x.vS4);
        const delta = m.r + gm * vNext - vCurr;
        const dS7 = alpha * delta * x.zS7;
        const dS4 = alpha * delta * x.zS4;
        x.vS7 += dS7;
        x.vS4 += dS4;
        rec.dutch = { zS7: x.zS7, zS4: x.zS4, delta, dS7, dS4, vS7: x.vS7, vS4: x.vS4 };
      }

      history.push(rec);
    }
    return history;
  }

  /* ========================================================================
     核心数学引擎 3：节拍 3 上三角求和矩阵与逐状态严格恒等验算
     冻结价值表：V(S7)=0.25, V(S4)=0.50, V(G)=0
     同一四步泥地轨迹：S0=S7, S1=S4, S2=S4, S3=S4 -> G
     ======================================================================== */
  const FROZEN_V = { S7: 0.25, S4: 0.50, G: 0.00 };
  const TRI_STATES = ["S7", "S4", "S4", "S4"];
  const TRI_NEXTS = ["S4", "S4", "S4", "G"];
  const TRI_REWS = [0, 0, 0, 1];

  function computeUpperTriMath(gamma, lam) {
    const gl = gamma * lam;
    const deltas = [];
    for (let k = 0; k < 4; k++) {
      const vCurr = FROZEN_V[TRI_STATES[k]];
      const vNext = FROZEN_V[TRI_NEXTS[k]];
      deltas.push(TRI_REWS[k] + gamma * vNext - vCurr);
    }

    const cells = Array.from({ length: 4 }, () => new Array(4).fill(null));
    const rowSums = [0, 0, 0, 0];
    const colSums = [0, 0, 0, 0];
    const zS7 = [0, 0, 0, 0];
    const zS4 = [0, 0, 0, 0];

    for (let t = 0; t < 4; t++) {
      for (let k = t; k < 4; k++) {
        const weight = Math.pow(gl, k - t);
        const val = weight * deltas[k];
        cells[t][k] = { t, k, power: k - t, weight, delta: deltas[k], val, state: TRI_STATES[t] };
        rowSums[t] += val;
        colSums[k] += val;
        if (TRI_STATES[t] === "S7") zS7[k] += weight;
        else zS4[k] += weight;
      }
    }

    const rowGrand = rowSums.reduce((a, b) => a + b, 0);
    const colGrand = colSums.reduce((a, b) => a + b, 0);

    // 逐状态核验：S7 (t=0) 与 S4 (t=1,2,3)
    const s7Fwd = rowSums[0];
    const s4Fwd = rowSums[1] + rowSums[2] + rowSums[3];
    let s7Bwd = 0;
    let s4Bwd = 0;
    for (let k = 0; k < 4; k++) {
      s7Bwd += deltas[k] * zS7[k];
      s4Bwd += deltas[k] * zS4[k];
    }

    return { gl, deltas, cells, rowSums, colSums, rowGrand, colGrand, zS7, zS4, s7Fwd, s7Bwd, s4Fwd, s4Bwd };
  }

  /* ========================================================================
     注册第 7 章交互动画课 (v2.1)
     ======================================================================== */
  window.RLMorph.register({
    id: "ch07",
    num: 7,
    title: "多步学习与资格迹",
    subtitle: "以几何权重 λ-回报连续桥接 TD(0) 与 MC，在四步泥地轨迹上实时对比累积迹、替代迹与荷兰迹，并以上三角求和换序证明前向与后向视角的严格等价。",
    takeaway: "λ-回报按几何分布加权融合所有多步回报，其算子收缩系数随 λ 增大严格小于折扣率 γ 且保持唯一不动点不变；资格迹将非因果的前向多步展开换序为单步在线后向信用广播，在冻结价值表下与前向 λ-回报严格相等。",
    tags: ["多步 TD", "λ-回报", "资格迹", "荷兰迹", "求和换序"],
    footer: "第 7 章 · 多步学习与资格迹（对齐课程教材第 7 章泥地四步轨迹与前后向等价定理）",

    beats: [
      /* ====================================================================
         节拍 1（概念）：从 TD(0) 到 MC 的连续谱：λ-回报与收缩系数 c_λ
         ==================================================================== */
      {
        tag: "概念",
        shortTitle: "λ-回报与收缩系数",
        title: "从 $\\mathrm{TD}(0)$ 到 $\\mathrm{MC}$ 的连续谱：$\\lambda$-回报与收缩系数 $c_\\lambda$",
        core: "$\\lambda \\in [0, 1]$ 以几何权重 $w_n = (1-\\lambda)\\lambda^{n-1}$ 连续插值单步 $\\mathrm{TD}(0)$ 与整回合 $\\mathrm{MC}$，且 $\\lambda$-Bellman 算子收缩系数 $c_\\lambda = \\frac{(1-\\lambda)\\gamma}{1-\\gamma\\lambda} \\le \\gamma$",
        caption: "依次观察 $\\lambda=0$ 与 $\\lambda=1$ 两极对照、几何权重分布加总恒为 $1$、收缩系数曲线 $c_\\lambda \\le \\gamma$，最后在右侧曲线上直接拖动 $\\lambda$ 手柄自由探索。",
        steps: [
          {
            short: "两极对照：$\\lambda=0$（$\\mathrm{TD}(0)$）与 $\\lambda=1$（$\\mathrm{MC}$）",
            focus: "poles",
            duration: 7.2,
            caption: "先看连续谱两极：当 $\\lambda = 0$ 时全部权重集中在 $n=1$（$w_1=1$），退化为单步 $\\mathrm{TD}(0)$，收缩系数 $c_0 = \\gamma$；平滑移至 $\\lambda = 1$ 时权重全部汇聚到回合末端（$n \\ge 9$ 尾部），退化为无自举偏差的 $\\mathrm{MC}$，收缩系数 $c_1 = 0$。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.dispLam = 0.00;
              params.lam = 0.00;
              syncDockSlider(0, 0.00, "0.00");
            }
          },
          {
            short: "中间插值：几何权重分布加总恒为 $1$",
            focus: "interp",
            duration: 7.0,
            caption: "取中间值 $\\lambda = 0.80$：各 $n$ 步回报按几何级数 $w_n = (1-\\lambda)\\lambda^{n-1}$ 递减分配，下方归一化色带加总恒等于 $1.000$；在冻结泥地四步示例中，$G_0^\\lambda$ 平滑落在单步 $G_{0:1}$ 与整回合 $G_0$ 之间。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.dispLam = 0.45;
              params.lam = 0.80;
              syncDockSlider(0, 0.80, "0.80");
            }
          },
          {
            short: "$\\lambda$-Bellman 算子收缩加速 $c_\\lambda \\le \\gamma$",
            focus: "contract",
            duration: 7.0,
            caption: "聚焦右侧收缩曲线：$c_\\lambda = \\frac{(1-\\lambda)\\gamma}{1-\\gamma\\lambda}$ 严格位于单步 $\\mathrm{TD}(0)$ 水平线 $\\gamma$ 下方。例如 $\\gamma=0.90, \\lambda=0.80$ 时 $c_\\lambda = \\frac{9}{14} \\approx 0.643 < 0.90$，加快收敛而不改变不动点 $v_\\pi$。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.dispLam = 0.16;
              params.lam = 0.80;
              syncDockSlider(0, 0.80, "0.80");
            }
          },
          {
            short: "自由拖动 $\\lambda$ 与折扣率 $\\gamma$",
            focus: "free",
            duration: 7.0,
            caption: "自由探索模式：直接沿右侧金色曲线左右拖动 $\\lambda$ 手柄，或调节下方 $\\lambda$ 与折扣率 $\\gamma$ 滑块，实时联动观察左侧几何权重柱状图、泥地数值验算与收缩系数变化。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.dispLam = params.lam;
            }
          }
        ],
        controls: [
          {
            id: "lam",
            type: "slider",
            label: "迹衰减 $\\lambda$",
            min: 0.00, max: 1.00, step: 0.02, default: 0.80,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "gamma",
            type: "slider",
            label: "折扣率 $\\gamma$",
            min: 0.50, max: 0.99, step: 0.01, default: 0.90,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "presetTd",
            type: "button",
            label: "$\\lambda = 0$（$\\mathrm{TD}(0)$）",
            onClick: (p, sim, h) => {
              p.lam = 0.00;
              if (sim) { sim.dispLam = 0.00; sim.userOverride = true; }
              syncDockSlider(0, 0.00, "0.00");
              h.rerender();
            }
          },
          {
            id: "presetMid",
            type: "button",
            label: "$\\lambda = 0.80$",
            tone: "teal",
            onClick: (p, sim, h) => {
              p.lam = 0.80;
              if (sim) { sim.dispLam = 0.80; sim.userOverride = true; }
              syncDockSlider(0, 0.80, "0.80");
              h.rerender();
            }
          },
          {
            id: "presetMc",
            type: "button",
            label: "$\\lambda = 1$（$\\mathrm{MC}$）",
            tone: "gold",
            onClick: (p, sim, h) => {
              p.lam = 1.00;
              if (sim) { sim.dispLam = 1.00; sim.userOverride = true; }
              syncDockSlider(0, 1.00, "1.00");
              h.rerender();
            }
          }
        ],
        sim: {
          init(params) {
            return {
              dispLam: params.lam,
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
              if (focus === "poles") {
                // 0..2.3s 停驻 TD(0) λ=0；2.3..4.7s 平滑慢移至 λ=1；4.7..7.2s 停驻 MC λ=1
                let tgt = 0.00;
                if (sim.stepClock < 2.3) {
                  tgt = 0.00;
                } else if (sim.stepClock < 4.7) {
                  const u = clampVal((sim.stepClock - 2.3) / 2.4, 0, 1);
                  tgt = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
                } else {
                  tgt = 1.00;
                }
                sim.dispLam = tgt;
                const snapped = Math.round(tgt * 50) / 50;
                if (Math.abs(params.lam - snapped) > 0.009) {
                  params.lam = snapped;
                  syncDockSlider(0, snapped, snapped.toFixed(2));
                }
              } else if (focus === "interp") {
                const u = clampVal(sim.stepClock / 2.8, 0, 1);
                const ease = 1 - Math.pow(1 - u, 3);
                sim.dispLam = 0.45 + (0.80 - 0.45) * ease;
              } else if (focus === "contract") {
                const u = clampVal(sim.stepClock / 3.4, 0, 1);
                const ease = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
                sim.dispLam = 0.16 + (0.80 - 0.16) * ease;
              } else {
                sim.dispLam += (params.lam - sim.dispLam) * Math.min(1, safeDt * 5.0);
              }
            } else {
              sim.dispLam += (params.lam - sim.dispLam) * Math.min(1, safeDt * 7.0);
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

          const lam = isThumb ? 0.80 : clampVal(sim.dispLam, 0, 1);
          const gamma = clampVal(params.gamma, 0.50, 0.99);
          const m = computeBeat1Math(lam, gamma);

          const isPoles = stepFocus === "poles";
          const isInterp = stepFocus === "interp";
          const isContract = stepFocus === "contract";
          const isFree = stepFocus === "free";

          const leftOpacity = isContract ? 0.50 : 1.0;
          const rightOpacity = isInterp ? 0.52 : 1.0;

          /* ---------- 左侧开放舞台：几何权重分布 + 归一化色带 + 泥地四步验算 ---------- */
          const lg = S.el("g", { opacity: leftOpacity });
          g.appendChild(lg);

          S.richText(lg, {
            x: 56, y: 156, w: 468, h: 34,
            text: "几何权重分布 $w_n = (1-\\lambda)\\lambda^{n-1}$",
            fontSize: 18.5, weight: 800, color: P.navy
          });

          const poleLabel = lam <= 0.01
            ? "当前 $\\lambda = 0.00$ · 退化为单步 $\\mathrm{TD}(0)$"
            : lam >= 0.99
              ? "当前 $\\lambda = 1.00$ · 退化为整回合 $\\mathrm{MC}$"
              : `当前 $\\lambda = ${lam.toFixed(2)}$ · 有效视野 $\\approx ${m.effHorizon.toFixed(1)}$ 步`;
          const poleCol = lam <= 0.01 ? P.brand : (lam >= 0.99 ? P.gold : P.teal);
          const poleBg = lam <= 0.01 ? P.pale : (lam >= 0.99 ? P.goldPale : P.tealPale);
          mathPill(lg, S, {
            x: 800, y: 173, w: 306, h: 28, anchor: "end",
            text: poleLabel, color: poleCol, bg: poleBg, fontSize: 12.8
          });

          // 柱状图绘图区 (x: 112..786, y: 224..482)
          const chartX = 112, chartY = 224, chartW = 674, chartH = 258;
          const weightHot = hKey === "weights" || isInterp || isPoles;
          const tailHot = hKey === "tail" || (isPoles && lam > 0.7);

          // 柔和坐标背景与横向网格线
          lg.appendChild(S.el("rect", {
            x: 56, y: 200, width: 744, height: 318, rx: 12,
            fill: P.white, stroke: weightHot ? P.teal : "#CBD5E1",
            "stroke-opacity": weightHot ? 0.55 : 0.85, "stroke-width": weightHot ? 1.6 : 1.2
          }));

          [0, 0.25, 0.5, 0.75, 1.0].forEach(lv => {
            const yy = chartY + chartH - lv * chartH;
            lg.appendChild(S.el("line", {
              x1: chartX, y1: yy, x2: chartX + chartW, y2: yy,
              stroke: lv === 0 ? P.slate : "#E2E8F0", "stroke-width": lv === 0 ? 1.6 : 1
            }));
            S.mathLabel(lg, {
              x: chartX - 10, y: yy, tex: lv.toFixed(2),
              size: 12.2, color: P.subtle, anchor: "end", w: 46, h: 22
            });
          });
          lg.appendChild(S.el("line", {
            x1: chartX, y1: chartY, x2: chartX, y2: chartY + chartH,
            stroke: P.slate, "stroke-width": 1.6
          }));

          const slotW = chartW / m.weights.length;
          m.weights.forEach((item, idx) => {
            const bw = 44;
            const bx = chartX + idx * slotW + (slotW - bw) / 2;
            const bh = item.w * chartH;
            const by = chartY + chartH - bh;
            const col = item.isTail ? P.gold : (idx === 0 ? P.brand : P.teal);
            const dimTail = hKey === "weights" && item.isTail;
            const dimBody = hKey === "tail" && !item.isTail;
            const barOp = (dimTail || dimBody) ? 0.28 : 1;

            lg.appendChild(S.el("rect", {
              x: bx, y: by, width: bw, height: Math.max(2, bh), rx: 6,
              fill: col, opacity: barOp,
              stroke: (item.isTail && tailHot) || (idx === 0 && lam <= 0.02) ? P.navy : "none",
              "stroke-width": 1.5
            }));

            // 数值读数位于柱顶上方且安全留在 [chartY - 12, chartY + chartH - 16] 内
            const lblY = Math.max(chartY - 12, by - 13);
            S.mathLabel(lg, {
              x: bx + bw / 2, y: lblY,
              tex: item.w.toFixed(2),
              size: 12, color: col, anchor: "middle", w: 54, h: 20, opacity: barOp
            });

            // 底部横轴 KaTeX 刻度
            S.mathLabel(lg, {
              x: bx + bw / 2, y: chartY + chartH + 18,
              tex: item.labelTex,
              size: 12.8, color: item.isTail ? P.gold : (idx === 0 ? P.brand : P.ink),
              anchor: "middle", w: 60, h: 22
            });
          });

          // 归一化总和色带 (y: 532..588)
          const ribX = 58, ribY = 560, ribW = 740, ribH = 24;
          S.richText(lg, {
            x: ribX, y: 530, w: 560, h: 26,
            text: "归一化权重色带（各段宽度对应 $w_n$，总长恒为 $1$）",
            fontSize: 13.8, weight: 700, color: P.slate
          });
          mathPill(lg, S, {
            x: ribX + ribW, y: 542, w: 148, h: 24, anchor: "end",
            tex: "\\sum w_n = 1.000", color: P.teal, bg: P.tealPale, fontSize: 12.6
          });

          lg.appendChild(S.el("rect", {
            x: ribX, y: ribY, width: ribW, height: ribH, rx: 7,
            fill: "#F1F5F9", stroke: "#CBD5E1", "stroke-width": 1.1
          }));
          let accX = ribX;
          m.weights.forEach((item, idx) => {
            const segW = item.w * ribW;
            if (segW > 0.6) {
              const col = item.isTail ? P.gold : (idx === 0 ? P.brand : (idx % 2 === 1 ? P.teal : P.tealLight));
              lg.appendChild(S.el("rect", {
                x: accX, y: ribY, width: segW, height: ribH,
                rx: idx === 0 || item.isTail ? 5 : 0,
                fill: col, stroke: P.white, "stroke-width": 1
              }));
              if (segW >= 54) {
                S.mathLabel(lg, {
                  x: accX + segW / 2, y: ribY + ribH / 2,
                  tex: item.labelTex, size: 11.5, color: P.white, anchor: "middle", w: 48, h: 20
                });
              }
            }
            accX += segW;
          });

          // 四步泥地冻结价值表数值验算 (y: 604..754)
          lg.appendChild(S.el("rect", {
            x: 56, y: 604, width: 744, height: 150, rx: 12,
            fill: "#F8FAFC", stroke: "#CBD5E1", "stroke-width": 1.25
          }));
          S.richText(lg, {
            x: 74, y: 616, w: 710, h: 28,
            text: `四步泥地冻结表验算（$\\mathrm{S7}\\to\\mathrm{S4}\\to\\mathrm{S4}\\to\\mathrm{S4}\\to\\mathrm{G}$，冻结 $V(\\mathrm{S4})=0.50$，$\\gamma=${gamma.toFixed(2)}$）`,
            fontSize: 13.8, weight: 700, color: P.navy
          });

          const mudCards = [
            {
              x: 74, title: "单步 $\\mathrm{TD}(0)$", formula: "G_{0:1} = 0.5\\gamma",
              val: m.g1, color: P.brand, bg: P.pale, hot: lam <= 0.02
            },
            {
              x: 314, title: "当前 $\\lambda$-回报", formula: "G_0^\\lambda",
              val: m.gLam, color: P.teal, bg: P.tealPale, hot: hKey === "glam" || (lam > 0.02 && lam < 0.98)
            },
            {
              x: 554, title: "整回合 $\\mathrm{MC}$", formula: "G_0 = \\gamma^3",
              val: m.gMc, color: P.gold, bg: P.goldPale, hot: lam >= 0.98 || hKey === "tail"
            }
          ];
          mudCards.forEach(mc => {
            lg.appendChild(S.el("rect", {
              x: mc.x, y: 652, width: 228, height: 86, rx: 10,
              fill: mc.bg, stroke: mc.color,
              "stroke-opacity": mc.hot ? 0.95 : 0.35, "stroke-width": mc.hot ? 2.2 : 1.2
            }));
            S.richText(lg, {
              x: mc.x + 12, y: 660, w: 204, h: 24,
              text: mc.title, fontSize: 13.2, weight: 700, color: mc.color, align: "center"
            });
            S.tex(lg, {
              x: mc.x + 10, y: 688, w: 208, h: 40,
              tex: `${mc.formula} = ${mc.val.toFixed(3)}`,
              fontSize: 16.5, color: P.navy, align: "center"
            });
          });

          /* ---------- 中间轻量分隔线 ---------- */
          g.appendChild(S.el("line", {
            x1: 818, y1: 160, x2: 818, y2: 752, stroke: "#E2E8F0", "stroke-width": 1.2
          }));

          /* ---------- 右侧开放舞台：收缩曲线 c_λ 与直接可拖动手柄 ---------- */
          const rg = S.el("g", { opacity: rightOpacity });
          g.appendChild(rg);

          S.richText(rg, {
            x: 840, y: 156, w: 420, h: 34,
            text: "算子收缩加速曲线 $c_\\lambda \\le \\gamma$",
            fontSize: 18.5, weight: 800, color: P.navy
          });

          const rightPillTxt = isFree
            ? "沿曲线左右拖动蓝色手柄调节 $\\lambda$"
            : isContract
              ? "步骤 ③ 观察 $c_\\lambda$ 始终低于水平虚线 $\\gamma$"
              : "拖动曲线手柄可随时接管 $\\lambda$";
          mathPill(rg, S, {
            x: 1548, y: 173, w: 288, h: 28, anchor: "end",
            text: rightPillTxt, color: P.brand, bg: P.pale, fontSize: 12.6
          });

          // 坐标卡片容器 (x: 840..1548, y: 200..586)
          const clamHot = hKey === "clam" || isContract;
          rg.appendChild(S.el("rect", {
            x: 840, y: 200, width: 708, height: 386, rx: 12,
            fill: P.white, stroke: clamHot ? P.gold : "#CBD5E1",
            "stroke-opacity": clamHot ? 0.85 : 0.9, "stroke-width": clamHot ? 1.8 : 1.2
          }));

          // 内绘图区（右侧留足 56px 缓冲，λ=1 时手柄脉冲环绝不裁切）
          const px = 914, py = 248, pw = 578, ph = 274;
          const sx = v => px + clampVal(v, 0, 1) * pw;
          const sy = v => py + ph - clampVal(v, 0, 1) * ph;

          S.richText(rg, {
            x: 854, y: 212, w: 150, h: 24,
            text: "收缩系数 $c_\\lambda$", fontSize: 13.2, weight: 700, color: P.slate
          });
          S.richText(rg, {
            x: px + pw / 2 - 110, y: 554, w: 220, h: 24,
            text: "迹衰减参数 $\\lambda \\in [0, 1]$", fontSize: 13.5, weight: 700, color: P.slate, align: "center"
          });

          // 网格线与刻度
          [0, 0.25, 0.5, 0.75, 1.0].forEach(lv => {
            const yy = sy(lv);
            rg.appendChild(S.el("line", {
              x1: px, y1: yy, x2: px + pw, y2: yy,
              stroke: lv === 0 ? P.slate : "#E2E8F0", "stroke-width": lv === 0 ? 1.6 : 1
            }));
            S.mathLabel(rg, {
              x: px - 10, y: yy, tex: lv.toFixed(2),
              size: 12.2, color: P.subtle, anchor: "end", w: 46, h: 22
            });
          });
          [0, 0.2, 0.4, 0.6, 0.8, 1.0].forEach(lv => {
            const xx = sx(lv);
            rg.appendChild(S.el("line", {
              x1: xx, y1: py, x2: xx, y2: py + ph,
              stroke: lv === 0 ? P.slate : "#F1F5F9", "stroke-width": lv === 0 ? 1.6 : 1
            }));
            S.mathLabel(rg, {
              x: xx, y: py + ph + 18, tex: lv.toFixed(1),
              size: 12.2, color: P.subtle, anchor: "middle", w: 40, h: 22
            });
          });

          // 生成收缩曲线采样点与收缩增益阴影带（介于 y=γ 与 y=c_λ 之间）
          const curvePts = [];
          const N_SAMPLES = 60;
          for (let i = 0; i <= N_SAMPLES; i++) {
            const l = i / N_SAMPLES;
            const c = ((1 - l) * gamma) / (1 - gamma * l);
            curvePts.push([sx(l), sy(c)]);
          }
          const yGamma = sy(gamma);
          const shadeD = [
            `M ${sx(0).toFixed(1)} ${yGamma.toFixed(1)}`,
            `L ${sx(1).toFixed(1)} ${yGamma.toFixed(1)}`,
            ...curvePts.slice().reverse().map(pt => `L ${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`),
            "Z"
          ].join(" ");
          rg.appendChild(S.el("path", {
            d: shadeD, fill: P.tealLight, "fill-opacity": clamHot ? 0.14 : 0.08
          }));

          // 单步 TD(0) 水平参考线 y = γ
          rg.appendChild(S.el("line", {
            x1: px, y1: yGamma, x2: px + pw, y2: yGamma,
            stroke: P.muted, "stroke-width": 2.1, "stroke-dasharray": "7 5"
          }));
          // 标注置于右上方（因曲线向右迅速下落，右上方始终空旷无碰撞）
          const gammaLblY = yGamma > py + 24 ? yGamma - 15 : yGamma + 16;
          S.mathLabel(rg, {
            x: px + pw - 6, y: gammaLblY,
            tex: `\\mathrm{TD}(0):\\;\\gamma = ${gamma.toFixed(2)}`,
            size: 13.2, color: P.slate, anchor: "end", w: 168, h: 24
          });

          // 绘制主曲线 c_λ
          const curveD = curvePts.map((pt, i) => `${i === 0 ? "M" : "L"} ${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`).join(" ");
          rg.appendChild(S.el("path", {
            d: curveD, fill: "none", stroke: P.gold,
            "stroke-width": clamHot ? 4.2 : 3.4, "stroke-linecap": "round", "stroke-linejoin": "round"
          }));

          // 两极锚点：λ=0 (TD(0)) 与 λ=1 (MC)
          rg.appendChild(S.el("circle", { cx: sx(0), cy: sy(gamma), r: 5, fill: P.brand, stroke: P.white, "stroke-width": 1.6 }));
          rg.appendChild(S.el("circle", { cx: sx(1), cy: sy(0), r: 5, fill: P.gold, stroke: P.white, "stroke-width": 1.6 }));

          // 当前点垂线与水平投影线
          const hx = sx(lam);
          const hy = sy(m.cLam);
          rg.appendChild(S.el("line", {
            x1: hx, y1: hy, x2: hx, y2: py + ph,
            stroke: P.brand, "stroke-width": 1.6, "stroke-dasharray": "5 4", opacity: 0.75
          }));
          rg.appendChild(S.el("line", {
            x1: px, y1: hy, x2: hx, y2: hy,
            stroke: P.gold, "stroke-width": 1.5, "stroke-dasharray": "5 4", opacity: 0.65
          }));

          // 加速余量垂直双头示意段（γ 到 c_λ）
          if (hy - yGamma > 18) {
            rg.appendChild(S.el("line", {
              x1: hx, y1: yGamma + 4, x2: hx, y2: hy - 14,
              stroke: P.teal, "stroke-width": 2.4
            }));
          }

          // 智能防裁切浮动读数卡（零溢出，λ=0 与 λ=1 处均完整留在绘图区内部）
          const badgeW = 192, badgeH = 50;
          let bx, by;
          if (lam <= 0.46) {
            bx = hx + 20;
            by = m.cLam > 0.56 ? hy + 20 : hy - badgeH - 18;
          } else {
            bx = hx - badgeW - 20;
            by = hy + 14;
          }
          bx = clampVal(bx, px + 8, px + pw - badgeW - 8);
          by = clampVal(by, py + 12, py + ph - badgeH - 10);
          // 避免与上方 y=γ 虚线重叠（若 γ 偏低且标注在上方）
          if (Math.abs(by + badgeH / 2 - yGamma) < 28 && by < yGamma) {
            by = clampVal(yGamma - badgeH - 12, py + 6, py + ph - badgeH - 10);
          }

          rg.appendChild(S.el("rect", {
            x: bx, y: by, width: badgeW, height: badgeH, rx: 9,
            fill: "rgba(255,255,255,0.96)", stroke: P.brand, "stroke-width": 1.5,
            filter: "url(#rlm-shadow)"
          }));
          S.tex(rg, {
            x: bx + 6, y: by + 3, w: badgeW - 12, h: 22,
            tex: `\\lambda = ${lam.toFixed(2)},\\; c_\\lambda = ${m.cLam.toFixed(3)}`,
            fontSize: 13.5, color: P.brand, align: "center"
          });
          S.tex(rg, {
            x: bx + 6, y: by + 25, w: badgeW - 12, h: 21,
            tex: `\\gamma - c_\\lambda = ${(gamma - m.cLam).toFixed(3)}`,
            fontSize: 12.2, color: P.teal, align: "center"
          });

          // 直接可拖动手柄（沿 c_λ 曲线滑动，不传默认未裁切 label/sub）
          S.draggable(rg, {
            id: "ch07-b1-lam",
            x: hx, y: hy, r: 12,
            color: P.brand,
            pulse: !isThumb && (isFree || isContract),
            ctx,
            onDrag(svgX) {
              const raw = clampVal((svgX - px) / pw, 0, 1);
              const snapped = Math.round(raw * 50) / 50;
              params.lam = snapped;
              sim.dispLam = snapped;
              sim.userOverride = true;
              syncDockSlider(0, snapped, snapped.toFixed(2));
            }
          });

          // 右下角算子收缩定理摘要盒 (x: 840..1548, y: 604..754)
          rg.appendChild(S.el("rect", {
            x: 840, y: 604, width: 708, height: 150, rx: 12,
            fill: P.goldPale, stroke: P.gold, "stroke-opacity": 0.42, "stroke-width": 1.3
          }));
          S.tex(rg, {
            x: 856, y: 614, w: 676, h: 36,
            tex: "\\|\\mathcal{T}_\\pi^\\lambda U - \\mathcal{T}_\\pi^\\lambda V\\|_\\infty \\le c_\\lambda \\|U - V\\|_\\infty, \\quad \\mathcal{T}_\\pi^\\lambda v_\\pi = v_\\pi",
            fontSize: 16.5, color: P.navy, align: "center"
          });
          S.tex(rg, {
            x: 856, y: 656, w: 676, h: 42,
            tex: `c_\\lambda = \\frac{(1 - ${lam.toFixed(2)}) \\times ${gamma.toFixed(2)}}{1 - ${gamma.toFixed(2)} \\times ${lam.toFixed(2)}} = ${m.cLam.toFixed(4)} \\le \\gamma = ${gamma.toFixed(2)}`,
            fontSize: 16.2, color: P.gold, align: "center"
          });
          S.richText(rg, {
            x: 860, y: 708, w: 668, h: 36,
            text: "角色区分：$\\gamma$ 定义任务本身与真值 $v_\\pi$；$\\lambda$ 仅调节自举深度与收缩速度，不改变不动点 $v_\\pi$。",
            fontSize: 13.6, weight: 600, color: P.slate, align: "center", lineHeight: 1.35
          });

          /* ---------- 底部联动 KaTeX 公式条 (y: 772..832) ---------- */
          S.linkedEq(g, {
            x: 56, y: 772, w: 1492, h: 60, fontSize: 16.5, ctx,
            tokens: [
              { tex: "G_t^\\lambda", key: "glam", color: P.teal, bg: P.tealPale, w: 72 },
              { tex: "=", w: 30 },
              { tex: "(1-\\lambda)\\sum_{n=1}^{T-t-1}\\lambda^{n-1} G_{t:t+n}", key: "weights", color: P.brand, bg: P.pale, w: 316 },
              { tex: "+", w: 30 },
              { tex: "\\lambda^{T-t-1} G_t", key: "tail", color: P.gold, bg: P.goldPale, w: 130 },
              { text: "·", w: 34 },
              { tex: `c_\\lambda = \\frac{(1-\\lambda)\\gamma}{1-\\gamma\\lambda} = ${m.cLam.toFixed(3)}`, key: "clam", color: P.gold, bg: P.goldPale, w: 290 }
            ]
          });
        }
      },

      /* ====================================================================
         节拍 2（算法）：泥地四步轨迹上的资格迹衰减与三类迹对比
         ==================================================================== */
      {
        tag: "算法",
        shortTitle: "泥地资格迹对比",
        title: "泥地四步轨迹上的资格迹衰减与三类迹对比",
        core: "沿 $\\mathrm{S7}\\to\\mathrm{S4}\\to\\mathrm{S4}\\to\\mathrm{S4}\\to\\mathrm{G}$ 追踪资格迹 $z_t(s)$ 按 $\\gamma\\lambda$ 衰减，对比累积迹、替代迹与荷兰迹，并演示终点 $\\delta_3$ 借资格迹一步回传",
        caption: "在规范 $3\\times 3$ 泥地网格中依次观察状态点亮与 $\\gamma\\lambda$ 衰减、重复打滑引发累积迹叠加超 $1$、终点奖励误差一步回传历史状态，并自由切换三类迹与 $\\lambda$。",
        steps: [
          {
            short: "访问状态点亮资格迹并按 $\\gamma\\lambda$ 衰减",
            focus: "decay",
            duration: 7.0,
            caption: "先看前两步（$t=0 \\to 1$）：$t=0$ 离开 $\\mathrm{S7}$ 时点亮 $z_0(\\mathrm{S7})=1$；$t=1$ 进入泥地 $\\mathrm{S4}$ 后，$z_1(\\mathrm{S7})$ 乘以 $\\gamma\\lambda$ 衰减，同时新访问状态 $z_1(\\mathrm{S4})$ 点亮为 $1$。",
            onEnter(sim, params) {
              sim.stepClock = 0;
              sim.userOverride = false;
              sim.moveT = 0;
              sim.pulseT = 0;
              params.trace = "acc";
              params.step = 0;
              syncDockToggle(0, 0);
              syncDockSlider(0, 0, "t = 0");
            }
          },
          {
            short: "重复打滑引发累积迹叠加超过 $1$",
            focus: "slip",
            duration: 7.0,
            caption: "在泥地 $\\mathrm{S4}$ 连续打滑（$t=1 \\to 2 \\to 3$）：右侧柱图对比显示，累积迹持续累加越过 $z=1.0$ 参考线（$\\lambda=0.8$ 时达 $2.238$），替代迹恒截顶于 $1.000$，荷兰迹按 $(1-\\alpha)\\gamma\\lambda z + 1$ 折中增长。",
            onEnter(sim, params) {
              sim.stepClock = 0;
              sim.userOverride = false;
              sim.moveT = 0;
              sim.pulseT = 0;
              params.trace = "acc";
              params.step = 1;
              syncDockToggle(0, 0);
              syncDockSlider(0, 1, "t = 1");
            }
          },
          {
            short: "终点误差 $\\delta_t$ 借资格迹一步回传全部历史",
            focus: "broadcast",
            duration: 7.2,
            caption: "在 $t=3$ 脱困抵达终点 $\\mathrm{G}$（$R_4=+1$）产生 $\\delta_3 = +1.00$：无需等待回合结束，该误差沿资格迹在单步内同时向 $\\mathrm{S4}$ 与三步前的 $\\mathrm{S7}$ 按比例 $\\alpha\\delta_3 z_3(s)$ 广播更新。",
            onEnter(sim, params) {
              sim.stepClock = 0;
              sim.userOverride = false;
              sim.moveT = 0.2;
              sim.pulseT = 0;
              params.step = 3;
              syncDockSlider(0, 3, "t = 3");
            }
          },
          {
            short: "自由切换三类资格迹与调节 $\\lambda$",
            focus: "free",
            duration: 7.0,
            caption: "自由探索模式：点击下方或右侧切换累积迹、替代迹与荷兰迹，拖动时刻 $t$、$\\lambda$ 与步长 $\\alpha$（试将 $\\lambda$ 拉到 $0$ 观察为何 $\\mathrm{S7}$ 不再获得回传更新）。",
            onEnter(sim) {
              sim.stepClock = 0;
              sim.userOverride = true;
              sim.moveT = 1;
            }
          }
        ],
        controls: [
          {
            id: "trace",
            type: "toggle",
            label: "资格迹类型",
            options: [
              { value: "acc", label: "累积迹" },
              { value: "rep", label: "替代迹" },
              { value: "dutch", label: "荷兰迹" }
            ],
            default: "acc"
          },
          {
            id: "step",
            type: "slider",
            label: "时刻 $t$",
            min: 0, max: 3, step: 1, default: 3,
            format: v => "t = " + v
          },
          {
            id: "lam",
            type: "slider",
            label: "迹衰减 $\\lambda$",
            min: 0.00, max: 1.00, step: 0.05, default: 0.80,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "alpha",
            type: "slider",
            label: "步长 $\\alpha$",
            min: 0.05, max: 0.50, step: 0.05, default: 0.20,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "nextStep",
            type: "button",
            label: "前进一步",
            tone: "teal",
            onClick: (p, sim, h) => {
              p.step = (p.step + 1) % 4;
              if (sim) { sim.userOverride = true; sim.moveT = 0; }
              syncDockSlider(0, p.step, "t = " + p.step);
              h.rerender();
            }
          }
        ],
        sim: {
          init() {
            return {
              stepClock: 0,
              moveT: 1,
              pulseT: 0,
              userOverride: false
            };
          },
          step(sim, dt, params, stepInfo) {
            if (!sim) return;
            const safeDt = Math.min(0.06, Math.max(0.001, dt));
            const focus = (stepInfo && stepInfo.stepFocus) || "free";
            sim.stepClock += safeDt;
            sim.moveT = Math.min(1, sim.moveT + safeDt * 0.85);
            // 平静慢速回传光点周期（约 2.7 秒一遍）
            sim.pulseT = (sim.pulseT + safeDt * 0.37) % 1;

            if (!sim.userOverride) {
              if (focus === "decay") {
                const want = sim.stepClock < 3.2 ? 0 : 1;
                if (params.step !== want) {
                  params.step = want;
                  sim.moveT = 0;
                  syncDockSlider(0, want, "t = " + want);
                }
              } else if (focus === "slip") {
                const want = sim.stepClock < 1.8 ? 1 : (sim.stepClock < 4.2 ? 2 : 3);
                if (params.step !== want) {
                  params.step = want;
                  sim.moveT = 0;
                  syncDockSlider(0, want, "t = " + want);
                }
              } else if (focus === "broadcast") {
                if (params.step !== 3) {
                  params.step = 3;
                  sim.moveT = 0;
                  syncDockSlider(0, 3, "t = 3");
                }
              }
            }
          },
          onParamChange(sim, key) {
            if (!sim) return;
            if (key === "step") {
              sim.userOverride = true;
              sim.moveT = 0;
            } else if (key === "trace") {
              sim.userOverride = true;
            }
          }
        },
        render(g, progress, params, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const isThumb = !!ctx.isThumbnail;
          const sim = ctx.sim || { stepClock: 3, moveT: 1, pulseT: 0.45, userOverride: true };
          const stepFocus = isThumb ? "free" : (ctx.stepFocus || "free");
          const hKey = ctx.hoverKey || null;

          const curStep = clampVal(Math.round(params.step), 0, 3);
          const traceKey = params.trace || "acc";
          const hist = computeMudTraces(params.lam, params.alpha, GAMMA_MUD);
          const rec = hist[curStep];
          const activeDat = rec[traceKey];
          const easeMove = S.easeInOut(sim.moveT);

          const TRACE_META = {
            acc:   { name: "累积迹", color: P.red,   bg: P.redPale,  idx: 0 },
            rep:   { name: "替代迹", color: P.teal,  bg: P.tealPale, idx: 1 },
            dutch: { name: "荷兰迹", color: P.brand, bg: P.pale,     idx: 2 }
          };
          const activeMeta = TRACE_META[traceKey] || TRACE_META.acc;

          const isDecay = stepFocus === "decay";
          const isSlip = stepFocus === "slip";
          const isBroadcast = stepFocus === "broadcast";

          const leftOp = isSlip ? 0.80 : 1.0;
          const rightOp = isDecay ? 0.62 : 1.0;

          /* ---------- 左侧开放舞台：规范 3×3 泥地网格 + 实时资格迹热度 + 终点回传 ---------- */
          const lg = S.el("g", { opacity: leftOp });
          g.appendChild(lg);

          S.richText(lg, {
            x: 56, y: 156, w: 460, h: 34,
            text: `规范 $3\\times 3$ 泥地网格（$\\gamma = ${GAMMA_MUD.toFixed(2)},\\; \\gamma\\lambda = ${(GAMMA_MUD * params.lam).toFixed(2)}$）`,
            fontSize: 18, weight: 800, color: P.navy
          });
          mathPill(lg, S, {
            x: 716, y: 173, w: 176, h: 28, anchor: "end",
            text: `当前：${activeMeta.name} · $t=${curStep}$`,
            color: activeMeta.color, bg: activeMeta.bg, fontSize: 12.8
          });

          const gx = 72, gy = 206, cs = 142, pad = 6;
          const cellCenter = (r, c) => [gx + (c + 0.5) * cs, gy + (r + 0.5) * cs];
          const GRID_TEX = [
            ["\\mathrm{S1}", "\\mathrm{S2}", "\\mathrm{G}"],
            ["\\mathrm{S3}", "",             "\\mathrm{S4}"],
            ["\\mathrm{S5}", "\\mathrm{S6}", "\\mathrm{S7}"]
          ];
          const zMaxScale = Math.max(1.2, hist[3].acc.zS4);

          lg.appendChild(S.el("rect", {
            x: gx - 8, y: gy - 8, width: cs * 3 + 16, height: cs * 3 + 16, rx: 14,
            fill: "#F8FAFC", stroke: "#E2E8F0", "stroke-width": 1.2
          }));

          for (let r = 0; r < 3; r++) {
            for (let c = 0; c < 3; c++) {
              const cx = gx + c * cs + pad / 2;
              const cy = gy + r * cs + pad / 2;
              const w = cs - pad, h = cs - pad;
              const [mx, my] = cellCenter(r, c);
              const isWall = r === 1 && c === 1;
              const isGoal = r === 0 && c === 2;
              const isS4 = r === 1 && c === 2;
              const isS7 = r === 2 && c === 2;
              const isActiveCol = c === 2;

              const tileG = S.el("g", { opacity: isActiveCol || isWall ? 1 : 0.44 });
              let fill = P.white, stroke = "#CBD5E1", sw = 1.4;

              if (isWall) {
                fill = "#1E293B";
                stroke = "#0F172A";
              } else if (isGoal) {
                fill = curStep === 3 ? "#FEF3C7" : P.goldPale;
                stroke = curStep === 3 ? P.gold : P.goldLight;
                sw = curStep === 3 ? 2.8 : 2.0;
              } else if (isS4) {
                const glowAlpha = clampVal(activeDat.zS4 / zMaxScale, 0, 1);
                fill = traceKey === "acc"
                  ? `rgba(239,68,68,${(0.06 + glowAlpha * 0.20).toFixed(2)})`
                  : traceKey === "rep"
                    ? `rgba(20,184,166,${(0.06 + glowAlpha * 0.22).toFixed(2)})`
                    : `rgba(59,130,246,${(0.06 + glowAlpha * 0.22).toFixed(2)})`;
                stroke = activeDat.zS4 > 0.001 ? activeMeta.color : P.gold;
                sw = activeDat.zS4 > 0.001 ? 2.6 : 1.8;
              } else if (isS7) {
                const glowAlpha = clampVal(activeDat.zS7, 0, 1);
                fill = `rgba(30,64,175,${(0.05 + glowAlpha * 0.22).toFixed(2)})`;
                stroke = activeDat.zS7 > 0.001 ? P.brand : "#94A3B8";
                sw = activeDat.zS7 > 0.001 ? 2.5 : 1.5;
              }

              tileG.appendChild(S.el("rect", {
                x: cx, y: cy, width: w, height: h, rx: 11,
                fill, stroke, "stroke-width": sw
              }));

              if (isWall) {
                tileG.appendChild(S.el("text", {
                  x: mx, y: my + 7, fill: "#CBD5E1",
                  "font-size": 19, "font-weight": 800, "text-anchor": "middle"
                }, "墙"));
              } else if (isGoal) {
                if (curStep === 3) {
                  tileG.appendChild(S.el("circle", {
                    cx: mx, cy: my, r: 44 + 8 * Math.sin(sim.pulseT * Math.PI * 2),
                    fill: "url(#glow-gold)", opacity: 0.9
                  }));
                }
                S.richText(tileG, {
                  x: cx + 10, y: cy + 8, w: w - 20, h: 24,
                  text: "$\\mathrm{G}$ 终点", fontSize: 13.5, weight: 800, color: P.gold
                });
                S.tex(tileG, {
                  x: cx + 6, y: my - 14, w: w - 12, h: 30,
                  tex: "R_4 = +1", fontSize: 18, color: P.gold, align: "center"
                });
                if (curStep === 3) {
                  S.tex(tileG, {
                    x: cx + 6, y: cy + h - 32, w: w - 12, h: 24,
                    tex: `\\delta_3 = ${fmtSigned(activeDat.delta, 2)}`,
                    fontSize: 13.5, color: P.red, align: "center"
                  });
                }
              } else if (isS4 || isS7) {
                const zVal = isS4 ? activeDat.zS4 : activeDat.zS7;
                const vVal = isS4 ? activeDat.vS4 : activeDat.vS7;
                const barCol = isS4 ? activeMeta.color : P.brand;
                const glowId = isS4
                  ? (traceKey === "acc" ? "url(#glow-red)" : traceKey === "rep" ? "url(#glow-teal)" : "url(#glow-brand)")
                  : "url(#glow-brand)";

                if (zVal > 0.01) {
                  tileG.appendChild(S.el("circle", {
                    cx: mx, cy: my, r: 30 + 24 * clampVal(zVal / zMaxScale, 0, 1),
                    fill: glowId, opacity: 0.55 + 0.35 * clampVal(zVal / zMaxScale, 0, 1)
                  }));
                }

                // 顶部状态名 + 标签
                S.richText(tileG, {
                  x: cx + 10, y: cy + 7, w: w - 20, h: 22,
                  text: isS4 ? "$\\mathrm{S4}$ 泥地" : "$\\mathrm{S7}$ 起点",
                  fontSize: 13.2, weight: 800, color: isS4 ? P.gold : P.brand
                });

                // 嵌入格内的实时发光资格迹热力条
                const barX = cx + 12, barY = cy + 44, barW = w - 24, barH = 14;
                tileG.appendChild(S.el("rect", {
                  x: barX, y: barY, width: barW, height: barH, rx: 5,
                  fill: "rgba(255,255,255,0.86)", stroke: "#CBD5E1", "stroke-width": 1
                }));
                const fillFrac = clampVal(zVal / zMaxScale, 0, 1);
                if (fillFrac > 0.005) {
                  tileG.appendChild(S.el("rect", {
                    x: barX, y: barY, width: Math.max(4, barW * fillFrac), height: barH, rx: 5,
                    fill: barCol
                  }));
                }
                // 1.0 刻度线
                const oneX = barX + (1.0 / zMaxScale) * barW;
                tileG.appendChild(S.el("line", {
                  x1: oneX, y1: barY - 3, x2: oneX, y2: barY + barH + 3,
                  stroke: P.slate, "stroke-width": 1.3, "stroke-dasharray": "2 2"
                }));

                // 精确 KaTeX 读数 z_t(s) 与 V(s)
                S.tex(tileG, {
                  x: cx + 6, y: cy + 66, w: w - 12, h: 26,
                  tex: `z_{${curStep}} = ${zVal.toFixed(3)}`,
                  fontSize: 14.5, color: zVal > 1.001 ? P.red : barCol, align: "center"
                });
                const updated = curStep === 3 && vVal > 0.0005;
                S.tex(tileG, {
                  x: cx + 6, y: cy + 96, w: w - 12, h: 26,
                  tex: `V = ${vVal.toFixed(3)}`,
                  fontSize: 13.8, color: updated ? P.green : P.muted, align: "center",
                  bg: updated ? P.greenPale : undefined,
                  border: updated ? P.green : undefined, rx: 6
                });
              } else {
                S.mathLabel(tileG, {
                  x: cx + 10, y: cy + 18, tex: GRID_TEX[r][c],
                  size: 13, color: P.subtle, anchor: "start", w: 46, h: 22
                });
              }
              lg.appendChild(tileG);
            }
          }

          // 当前步前向运动箭头或打滑自环
          const stepInfo = MUD_STEPS[curStep];
          const [s7x, s7y] = cellCenter(2, 2);
          const [s4x, s4y] = cellCenter(1, 2);
          const [gxC, gyC] = cellCenter(0, 2);

          if (curStep === 0) {
            S.arrow(lg, {
              x1: s7x, y1: s7y - 34, x2: s4x, y2: s4y + 42,
              color: P.brand, width: 3.0, marker: "arr-brand", progress: Math.max(0.25, easeMove)
            });
          } else if (curStep === 1 || curStep === 2) {
            // 泥地 S4 原地打滑柔和弧线
            const sx0 = gx + 3 * cs - 2, sy0 = s4y - 26;
            const sx1 = gx + 3 * cs - 2, sy1 = s4y + 26;
            lg.appendChild(S.el("path", {
              d: `M ${sx0} ${sy0} C ${sx0 + 54} ${sy0 - 24}, ${sx1 + 54} ${sy1 + 24}, ${sx1} ${sy1}`,
              fill: "none", stroke: activeMeta.color, "stroke-width": 2.8,
              "stroke-dasharray": "6 4", "marker-end": traceKey === "acc" ? "url(#arr-red)" : (traceKey === "rep" ? "url(#arr-teal)" : "url(#arr-brand)")
            }));
            mathPill(lg, S, {
              x: sx0 + 56, y: s4y, w: 122, h: 28, anchor: "start",
              text: `第 ${curStep} 次打滑`, color: activeMeta.color, bg: activeMeta.bg, fontSize: 12.6
            });
          } else if (curStep === 3) {
            S.arrow(lg, {
              x1: s4x, y1: s4y - 42, x2: gxC, y2: gyC + 38,
              color: P.gold, width: 3.2, marker: "arr-gold"
            });
          }

          // 智能体平滑位置圆点
          const [frX, frY] = cellCenter(stepInfo.fromCell[0], stepInfo.fromCell[1]);
          const [toX, toY] = cellCenter(stepInfo.toCell[0], stepInfo.toCell[1]);
          let agX = S.lerp(frX, toX, easeMove);
          let agY = S.lerp(frY, toY, easeMove);
          if (stepInfo.isSlip) {
            // 温和的打滑微偏移回弹，不遮挡内部文字
            const bump = Math.sin(easeMove * Math.PI);
            agX = s4x + 42 + bump * 14;
            agY = s4y - 36;
          } else if (curStep === 3) {
            agX = gxC + 40;
            agY = gyC - 34;
          } else {
            agX = S.lerp(s7x + 40, s4x + 40, easeMove);
            agY = S.lerp(s7y - 38, s4y - 38, easeMove);
          }
          lg.appendChild(S.el("circle", {
            cx: agX, cy: agY, r: 10.5, fill: P.navy, stroke: P.white, "stroke-width": 2.6,
            filter: "url(#rlm-shadow)"
          }));
          lg.appendChild(S.el("circle", { cx: agX, cy: agY, r: 3.8, fill: P.goldLight }));

          // t=3 时右侧空廊道（x: 500..726）绘制 TD 误差 δ_3 借资格迹一步回传到 S4 与 S7 的动态弧流
          if (curStep === 3) {
            const deltaHot = hKey === "delta" || isBroadcast;
            const gRightX = gx + 3 * cs - 2;
            const s4RightX = gx + 3 * cs - 2;
            const s7RightX = gx + 3 * cs - 2;
            const pt = sim.pulseT;

            // 回传弧 1：G -> S4 (粗细正比于 z_3(S4))
            const w4 = clampVal(2.0 + activeDat.zS4 * 1.4, 2.2, 5.4);
            const q4x = gRightX + 42, q4y = (gyC + s4y) / 2;
            lg.appendChild(S.el("path", {
              d: `M ${gRightX} ${gyC + 10} Q ${q4x} ${q4y} ${s4RightX + 2} ${s4y - 10}`,
              fill: "none", stroke: activeMeta.color, "stroke-width": deltaHot ? w4 + 0.8 : w4,
              "stroke-dasharray": "7 5",
              "marker-end": traceKey === "acc" ? "url(#arr-red)" : (traceKey === "rep" ? "url(#arr-teal)" : "url(#arr-brand)")
            }));
            // 沿二次贝塞尔曲线流动的光点 (G -> S4)
            const u4 = pt;
            const p4x = (1 - u4) * (1 - u4) * gRightX + 2 * (1 - u4) * u4 * q4x + u4 * u4 * (s4RightX + 2);
            const p4y = (1 - u4) * (1 - u4) * (gyC + 10) + 2 * (1 - u4) * u4 * q4y + u4 * u4 * (s4y - 10);
            lg.appendChild(S.el("circle", {
              cx: p4x, cy: p4y, r: 6.2, fill: activeMeta.color, stroke: P.white, "stroke-width": 2
            }));

            // ΔV(S4) 读数标签（清晰位于两条弧线右侧，零交叉）
            const boxX = gRightX + 64, boxW = 160;
            lg.appendChild(S.el("line", {
              x1: gRightX + 22, y1: q4y, x2: boxX, y2: q4y,
              stroke: activeMeta.color, "stroke-width": 1.2, "stroke-dasharray": "3 3", opacity: 0.7
            }));
            lg.appendChild(S.el("rect", {
              x: boxX, y: q4y - 24, width: boxW, height: 48, rx: 8,
              fill: activeMeta.bg, stroke: activeMeta.color, "stroke-width": 1.4
            }));
            S.tex(lg, {
              x: boxX + 4, y: q4y - 21, w: boxW - 8, h: 22,
              tex: `\\Delta V(\\mathrm{S4}) = +${activeDat.dS4.toFixed(3)}`,
              fontSize: 12.6, color: activeMeta.color, align: "center"
            });
            S.tex(lg, {
              x: boxX + 4, y: q4y + 1, w: boxW - 8, h: 20,
              tex: `\\propto z_3 = ${activeDat.zS4.toFixed(2)}`,
              fontSize: 11.6, color: P.slate, align: "center"
            });

            // 回传弧 2：G -> S7 (粗细与不透明度正比于 z_3(S7))
            const hasS7Trace = activeDat.zS7 > 0.001;
            const w7 = hasS7Trace ? clampVal(1.8 + activeDat.zS7 * 3.4, 2.0, 4.4) : 1.4;
            const q7x = gRightX + 98, q7y = (gyC + s7y) / 2 + 12;
            lg.appendChild(S.el("path", {
              d: `M ${gRightX} ${gyC + 20} Q ${q7x} ${q7y} ${s7RightX + 2} ${s7y}`,
              fill: "none", stroke: hasS7Trace ? P.brand : "#CBD5E1",
              "stroke-width": deltaHot && hasS7Trace ? w7 + 0.8 : w7,
              "stroke-dasharray": hasS7Trace ? "7 5" : "4 5",
              "marker-end": hasS7Trace ? "url(#arr-brand)" : "url(#arr-muted)"
            }));
            if (hasS7Trace) {
              const u7 = (pt + 0.18) % 1;
              const p7x = (1 - u7) * (1 - u7) * gRightX + 2 * (1 - u7) * u7 * q7x + u7 * u7 * (s7RightX + 2);
              const p7y = (1 - u7) * (1 - u7) * (gyC + 20) + 2 * (1 - u7) * u7 * q7y + u7 * u7 * s7y;
              lg.appendChild(S.el("circle", {
                cx: p7x, cy: p7y, r: 5.8, fill: P.brand, stroke: P.white, "stroke-width": 2
              }));
            }

            lg.appendChild(S.el("line", {
              x1: gRightX + 34, y1: s7y - 22, x2: boxX, y2: s7y - 22,
              stroke: hasS7Trace ? P.brand : "#CBD5E1", "stroke-width": 1.2, "stroke-dasharray": "3 3", opacity: 0.7
            }));
            lg.appendChild(S.el("rect", {
              x: boxX, y: s7y - 46, width: boxW, height: 48, rx: 8,
              fill: hasS7Trace ? P.pale : "#F8FAFC",
              stroke: hasS7Trace ? P.brand : "#CBD5E1", "stroke-width": 1.4
            }));
            S.tex(lg, {
              x: boxX + 4, y: s7y - 43, w: boxW - 8, h: 22,
              tex: `\\Delta V(\\mathrm{S7}) = +${activeDat.dS7.toFixed(3)}`,
              fontSize: 12.6, color: hasS7Trace ? P.brand : P.subtle, align: "center"
            });
            if (hasS7Trace) {
              S.tex(lg, {
                x: boxX + 4, y: s7y - 21, w: boxW - 8, h: 20,
                tex: `\\propto z_3 = ${activeDat.zS7.toFixed(3)}`,
                fontSize: 11.6, color: P.slate, align: "center"
              });
            } else {
              S.richText(lg, {
                x: boxX + 4, y: s7y - 20, w: boxW - 8, h: 20,
                text: "$\\lambda = 0$ 无回传",
                fontSize: 11.6, weight: 700, color: P.subtle, align: "center"
              });
            }
          } else {
            // t < 3 时右侧空廊道给出简洁提示卡（无流程图，留白舒展）
            lg.appendChild(S.el("rect", {
              x: gx + 3 * cs + 22, y: gy + 10, width: 196, height: 112, rx: 10,
              fill: "#F8FAFC", stroke: "#E2E8F0", "stroke-width": 1.2
            }));
            S.richText(lg, {
              x: gx + 3 * cs + 34, y: gy + 22, w: 172, h: 90,
              text: `当前 $R_{${curStep + 1}} = 0$，故 $\\delta_{${curStep}} = 0$，各状态仅更新资格迹并等待后续非零误差。`,
              fontSize: 13.2, weight: 600, color: P.slate, lineHeight: 1.45
            });
          }

          // 左下方 4 步可点击时间轴芯片 (x: 56..724, y: 654..750)
          S.richText(lg, {
            x: 56, y: 650, w: 420, h: 24,
            text: "四步轨迹时间轴（点击任一步切换观察时刻）",
            fontSize: 13.5, weight: 700, color: P.slate
          });
          const chipW = 158, chipGap = 11;
          MUD_STEPS.forEach((ms, idx) => {
            const cx = 56 + idx * (chipW + chipGap);
            const isNow = idx === curStep;
            const isPast = idx < curStep;
            const chipG = S.el("g");
            chipG.appendChild(S.el("rect", {
              x: cx, y: 678, width: chipW, height: 72, rx: 10,
              fill: isNow ? (ms.isGoal ? P.goldPale : P.pale) : (isPast ? "#F8FAFC" : P.white),
              stroke: isNow ? (ms.isGoal ? P.gold : P.brand) : "#CBD5E1",
              "stroke-width": isNow ? 2.2 : 1.2
            }));
            S.tex(chipG, {
              x: cx + 6, y: 684, w: chipW - 12, h: 26,
              tex: `t=${idx}:\\;\\mathrm{${ms.s}}\\to\\mathrm{${ms.sp}}`,
              fontSize: 13.5, color: isNow ? (ms.isGoal ? P.gold : P.brand) : P.navy, align: "center"
            });
            S.richText(chipG, {
              x: cx + 6, y: 716, w: chipW - 12, h: 24,
              text: ms.isGoal ? "$R_4 = +1$（回传）" : (ms.isSlip ? `打滑 · $R_${idx + 1}=0$` : "$R_1 = 0$"),
              fontSize: 12.2, weight: 700, color: ms.isGoal ? P.gold : P.muted, align: "center"
            });
            S.clickable(chipG, () => {
              params.step = idx;
              sim.userOverride = true;
              sim.moveT = 0;
              syncDockSlider(0, idx, "t = " + idx);
              if (ctx.rerender) ctx.rerender();
            });
            lg.appendChild(chipG);
          });

          /* ---------- 中间轻量分隔线 ---------- */
          g.appendChild(S.el("line", {
            x1: 738, y1: 160, x2: 738, y2: 752, stroke: "#E2E8F0", "stroke-width": 1.2
          }));

          /* ---------- 右侧开放舞台：三类资格迹高度并列对照柱图 + 规则对比卡 ---------- */
          const rg = S.el("g", { opacity: rightOp });
          g.appendChild(rg);

          S.richText(rg, {
            x: 756, y: 156, w: 460, h: 34,
            text: "三类资格迹高度对比：$z_t(\\mathrm{S4})$ 演化",
            fontSize: 18.5, weight: 800, color: P.navy
          });

          // 右上可点击图例胶囊（切换当前高亮迹类型）
          const legItems = [
            { key: "acc",   label: "累积迹", col: P.red,   bg: P.redPale },
            { key: "rep",   label: "替代迹", col: P.teal,  bg: P.tealPale },
            { key: "dutch", label: "荷兰迹", col: P.brand, bg: P.pale }
          ];
          legItems.forEach((li, i) => {
            const active = traceKey === li.key;
            const lx = 1280 + i * 92;
            const pillG = mathPill(rg, S, {
              x: lx, y: 173, w: 84, h: 27, anchor: "start",
              text: li.label,
              color: active ? P.white : li.col,
              bg: active ? li.col : li.bg,
              fontSize: 12.6, strokeOpacity: active ? 1 : 0.45
            });
            S.clickable(pillG, () => {
              params.trace = li.key;
              sim.userOverride = true;
              syncDockToggle(0, i);
              if (ctx.rerender) ctx.rerender();
            });
          });

          // 柱图面板 (x: 756..1550, y: 200..514)
          const traceHot = hKey === "trace" || isSlip;
          rg.appendChild(S.el("rect", {
            x: 756, y: 200, width: 794, height: 314, rx: 12,
            fill: P.white, stroke: traceHot ? activeMeta.color : "#CBD5E1",
            "stroke-opacity": traceHot ? 0.65 : 0.85, "stroke-width": traceHot ? 1.8 : 1.2
          }));

          const cx0 = 824, cy0 = 232, cw0 = 700, ch0 = 232;
          const yMaxChart = 3.0;
          const syC = v => cy0 + ch0 - clampVal(v / yMaxChart, 0, 1) * ch0;

          // Y 轴刻度与网格线（固定 [0, 3.0] 刻度，拖动 λ 时柱高直观伸缩不跳轴）
          const yStep = 0.5;
          for (let lv = 0; lv <= yMaxChart + 1e-6; lv += yStep) {
            const yy = syC(lv);
            rg.appendChild(S.el("line", {
              x1: cx0, y1: yy, x2: cx0 + cw0, y2: yy,
              stroke: lv === 0 ? P.slate : "#E2E8F0", "stroke-width": lv === 0 ? 1.6 : 1
            }));
            S.mathLabel(rg, {
              x: cx0 - 10, y: yy, tex: lv.toFixed(1),
              size: 12.2, color: P.subtle, anchor: "end", w: 42, h: 20
            });
          }
          rg.appendChild(S.el("line", {
            x1: cx0, y1: cy0, x2: cx0, y2: cy0 + ch0,
            stroke: P.slate, "stroke-width": 1.6
          }));

          // z = 1.0 截顶参考虚线（标注放在最左侧 t=0 上方空白区，零碰撞）
          const yOne = syC(1.0);
          rg.appendChild(S.el("line", {
            x1: cx0, y1: yOne, x2: cx0 + cw0, y2: yOne,
            stroke: P.gold, "stroke-width": 2.0, "stroke-dasharray": "6 4"
          }));
          mathPill(rg, S, {
            x: cx0 + 10, y: yOne - 17, w: 128, h: 22, anchor: "start",
            text: "$z = 1.0$ 参考线", color: P.gold, bg: P.goldPale, fontSize: 11.8
          });

          // 4 组并列三迹高度柱 (t = 0, 1, 2, 3)
          const groupW = cw0 / 4;
          const barW = 34, barGap = 10;
          const stepAxisTex = [
            "t=0\\;(\\mathrm{S7})",
            "t=1\\;(\\mathrm{S4})",
            "t=2\\;(\\mathrm{S4})",
            "t=3\\;(\\mathrm{S4}\\to\\mathrm{G})"
          ];

          hist.forEach((hRec, idx) => {
            const gxStart = cx0 + idx * groupW;
            const gCenter = gxStart + groupW / 2;
            const isNow = idx === curStep;
            const isFuture = idx > curStep;

            if (isNow) {
              rg.appendChild(S.el("rect", {
                x: gxStart + 10, y: cy0 + 2, width: groupW - 20, height: ch0 - 2, rx: 8,
                fill: "#F1F5F9", stroke: "#CBD5E1", "stroke-width": 1.1
              }));
            }

            const vals = [
              { key: "acc",   val: hRec.acc.zS4,   col: P.red },
              { key: "rep",   val: hRec.rep.zS4,   col: P.teal },
              { key: "dutch", val: hRec.dutch.zS4, col: P.brand }
            ];
            const totalBarsW = 3 * barW + 2 * barGap;
            const bStart = gCenter - totalBarsW / 2;

            vals.forEach((vObj, bi) => {
              const bx = bStart + bi * (barW + barGap);
              const bh = (vObj.val / yMaxChart) * ch0;
              const by = cy0 + ch0 - bh;
              const isSelTrace = traceKey === vObj.key;
              const op = isFuture ? 0.18 : (isSelTrace ? 1.0 : 0.65);

              rg.appendChild(S.el("rect", {
                x: bx, y: by, width: barW, height: Math.max(2, bh), rx: 5,
                fill: vObj.col, opacity: op,
                stroke: isNow && isSelTrace ? P.navy : "none", "stroke-width": 1.6
              }));

              if (!isFuture && vObj.val > 0.005) {
                S.mathLabel(rg, {
                  x: bx + barW / 2, y: Math.max(cy0 + 10, by - 12),
                  tex: vObj.val.toFixed(2),
                  size: 11.4, color: vObj.col, anchor: "middle", w: 46, h: 18,
                  opacity: isSelTrace ? 1 : 0.78
                });
              }
            });

            S.mathLabel(rg, {
              x: gCenter, y: cy0 + ch0 + 20,
              tex: stepAxisTex[idx],
              size: 12.6, color: isNow ? P.navy : P.muted, anchor: "middle", w: 146, h: 24
            });
          });

          // S7 资格迹衰减一行摘要条 (x: 756..1550, y: 526..568)
          rg.appendChild(S.el("rect", {
            x: 756, y: 526, width: 794, height: 42, rx: 9,
            fill: P.pale, stroke: P.brand, "stroke-opacity": 0.30, "stroke-width": 1.2
          }));
          S.richText(rg, {
            x: 772, y: 536, w: 762, h: 26,
            text: `$\\mathrm{S7}$ 仅在 $t=0$ 访问一次，三类迹衰减完全相同：$z_0=${hist[0].acc.zS7.toFixed(2)} \\to z_1=${hist[1].acc.zS7.toFixed(2)} \\to z_2=${hist[2].acc.zS7.toFixed(2)} \\to z_3=${hist[3].acc.zS7.toFixed(3)}$`,
            fontSize: 13.5, weight: 700, color: P.navy, align: "center"
          });

          // 三类迹精确公式与单步更新对照卡 (x: 756..1550, y: 582..752)
          const traceCards = [
            {
              key: "acc", idx: 0, name: "累积迹", col: P.red, bg: P.redPale,
              eq: "z_t(S_t) = \\gamma\\lambda z_{t-1}(S_t) + 1",
              note: "重复打滑叠加超 $1$，大步长易过冲"
            },
            {
              key: "rep", idx: 1, name: "替代迹", col: P.teal, bg: P.tealPale,
              eq: "z_t(S_t) = 1",
              note: "每次访问截顶为 $1$，防止单态过冲"
            },
            {
              key: "dutch", idx: 2, name: "荷兰迹", col: P.brand, bg: P.pale,
              eq: "z_t(S_t) = (1-\\alpha)\\gamma\\lambda z_{t-1} + 1",
              note: "真在线 $\\mathrm{TD}(\\lambda)$ 精确折中迹"
            }
          ];
          const tcW = 256, tcGap = 13;
          traceCards.forEach((tc, i) => {
            const tx = 756 + i * (tcW + tcGap);
            const active = traceKey === tc.key;
            const d = rec[tc.key];
            const cardG = S.el("g");
            cardG.appendChild(S.el("rect", {
              x: tx, y: 582, width: tcW, height: 170, rx: 11,
              fill: active ? tc.bg : P.white,
              stroke: active ? tc.col : "#CBD5E1", "stroke-width": active ? 2.2 : 1.2
            }));
            S.richText(cardG, {
              x: tx + 14, y: 592, w: 120, h: 24,
              text: tc.name, fontSize: 14.5, weight: 800, color: tc.col
            });
            mathPill(cardG, S, {
              x: tx + tcW - 12, y: 604, w: 102, h: 22, anchor: "end",
              tex: `z_${curStep} = ${d.zS4.toFixed(3)}`, color: tc.col, bg: P.white, fontSize: 11.8
            });
            S.tex(cardG, {
              x: tx + 8, y: 624, w: tcW - 16, h: 32,
              tex: tc.eq, fontSize: 12.6, color: P.navy, align: "center",
              bg: "rgba(255,255,255,0.82)", border: "#E2E8F0", rx: 6
            });
            S.tex(cardG, {
              x: tx + 8, y: 666, w: tcW - 16, h: 34,
              tex: `V(\\mathrm{S4})=${d.vS4.toFixed(3)},\\;V(\\mathrm{S7})=${d.vS7.toFixed(3)}`,
              fontSize: 12.2, color: curStep === 3 ? P.green : P.slate, align: "center"
            });
            S.richText(cardG, {
              x: tx + 12, y: 710, w: tcW - 24, h: 34,
              text: tc.note, fontSize: 12.4, weight: 600, color: P.muted, align: "center", lineHeight: 1.3
            });
            S.clickable(cardG, () => {
              params.trace = tc.key;
              sim.userOverride = true;
              syncDockToggle(0, tc.idx);
              if (ctx.rerender) ctx.rerender();
            });
            rg.appendChild(cardG);
          });

          /* ---------- 底部联动 KaTeX 公式条 (y: 772..832) ---------- */
          S.linkedEq(g, {
            x: 56, y: 772, w: 1492, h: 60, fontSize: 16.5, ctx,
            tokens: [
              { text: "后向在线更新：", w: 124 },
              { tex: "V(s) \\leftarrow V(s) +", w: 164 },
              { tex: `\\alpha`, key: "alpha", color: P.slate, bg: "#F1F5F9", w: 46 },
              { tex: "\\cdot", w: 24 },
              { tex: `\\delta_${curStep} = ${fmtSigned(activeDat.delta, 2)}`, key: "delta", color: P.gold, bg: P.goldPale, w: 146 },
              { tex: "\\cdot", w: 24 },
              { tex: `z_${curStep}(s)`, key: "trace", color: activeMeta.color, bg: activeMeta.bg, w: 86 },
              { text: "·", w: 30 },
              { tex: "\\delta_t = R_{t+1} + \\gamma V(S_{t+1}) - V(S_t)", key: "delta", color: P.gold, bg: P.goldPale, w: 304 }
            ]
          });
        }
      },

      /* ====================================================================
         节拍 3（证明）：前向 λ-回报与后向资格迹的严格等价：上三角求和换序
         ==================================================================== */
      {
        tag: "证明",
        shortTitle: "前后向求和换序",
        title: "前向 $\\lambda$-回报与后向资格迹的严格等价：上三角求和换序",
        core: "冻结价值表下，上三角矩阵 $(t, k)$ 按行求和为非因果前向 $\\lambda$-回报，交换求和次序按列求和即为在线后向资格迹，总和与逐状态更新严格恒等",
        caption: "依次将前向 $\\lambda$-回报展开为上三角 TD 误差阵列、按行求和对比按列换序求和，并在右侧实时核验行总和与列总和以及各状态更新量的严格恒等。",
        steps: [
          {
            short: "将前向 $\\lambda$-回报误差展开为 TD 误差级数",
            focus: "expand",
            duration: 7.0,
            caption: "利用望远镜恒等式，每一时刻的前向误差 $G_t^\\lambda - V(S_t)$ 均可精确展开为未来 TD 误差的加权级数 $\\sum_{k \\ge t} (\\gamma\\lambda)^{k-t}\\delta_k$，填入 $0 \\le t \\le k \\le 3$ 的上三角矩阵（$k < t$ 处恒为 $0$）。",
            onEnter(sim, params) {
              sim.stepClock = 0;
              sim.userOverride = false;
              sim.activeIdx = 0;
              sim.revealCount = 1;
              params.view = "row";
              syncDockToggle(0, 0);
            }
          },
          {
            short: "按行求和：前向视角等待未来步",
            focus: "row",
            duration: 7.0,
            caption: "按蓝色行 $t = 0, 1, 2, 3$ 水平求和：计算第 $t$ 行的 $G_t^\\lambda - V(S_t)$ 必须集齐当前及之后全部 TD 误差 $\\delta_t, \\dots, \\delta_3$，因此前向视角必须等待未来步，属于非因果视角。",
            onEnter(sim, params) {
              sim.stepClock = 0;
              sim.userOverride = false;
              sim.activeIdx = 0;
              sim.revealCount = 10;
              params.view = "row";
              syncDockToggle(0, 0);
            }
          },
          {
            short: "按列换序求和：后向视角在线维护资格迹",
            focus: "col",
            duration: 7.2,
            caption: "保持矩阵中全部 $10$ 个元素完全不动，仅交换求和次序改为按青色列 $k = 0, 1, 2, 3$ 纵向累加：第 $k$ 列的公共因子 $\\delta_k$ 乘以纵列衰减权之和正是当前资格迹 $z_k(s)$，当步在线可算且与前向总和严格相等。",
            onEnter(sim, params) {
              sim.stepClock = 0;
              sim.userOverride = false;
              sim.activeIdx = 0;
              sim.revealCount = 10;
              params.view = "col";
              syncDockToggle(0, 1);
            }
          },
          {
            short: "自由切换行列高亮与调节 $\\gamma, \\lambda$",
            focus: "free",
            duration: 7.0,
            caption: "自由探索模式：直接点击矩阵中任意行标 $t$、列标 $k$ 或单元格切换行列聚焦，并任意拖动折扣率 $\\gamma$ 与 $\\lambda$ 滑块，右侧实时证明前向行总和与后向列总和在所有参数下恒等。",
            onEnter(sim) {
              sim.stepClock = 0;
              sim.userOverride = true;
              sim.revealCount = 10;
            }
          }
        ],
        controls: [
          {
            id: "view",
            type: "toggle",
            label: "求和视角",
            options: [
              { value: "row", label: "按行（前向）" },
              { value: "col", label: "按列（后向）" }
            ],
            default: "row"
          },
          {
            id: "gamma",
            type: "slider",
            label: "折扣率 $\\gamma$",
            min: 0.50, max: 0.98, step: 0.02, default: 0.90,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "lam",
            type: "slider",
            label: "迹衰减 $\\lambda$",
            min: 0.10, max: 0.95, step: 0.05, default: 0.80,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "swapBtn",
            type: "button",
            label: "一键换序（行 $\\leftrightarrow$ 列）",
            tone: "teal",
            onClick: (p, sim, h) => {
              p.view = p.view === "row" ? "col" : "row";
              if (sim) { sim.userOverride = true; sim.revealCount = 10; }
              syncDockToggle(0, p.view === "row" ? 0 : 1);
              h.rerender();
            }
          }
        ],
        sim: {
          init() {
            return {
              stepClock: 0,
              activeIdx: 0,
              revealCount: 10,
              userOverride: false
            };
          },
          step(sim, dt, params, stepInfo) {
            if (!sim) return;
            const safeDt = Math.min(0.06, Math.max(0.001, dt));
            const focus = (stepInfo && stepInfo.stepFocus) || "free";
            sim.stepClock += safeDt;

            if (!sim.userOverride) {
              if (focus === "expand") {
                // 平静逐格展开上三角 10 个元素（约 4.6 秒展全）
                sim.revealCount = clampVal(1 + Math.floor(sim.stepClock / 0.48), 1, 10);
                sim.activeIdx = clampVal(Math.floor(sim.stepClock / 1.6), 0, 3);
              } else if (focus === "row") {
                sim.revealCount = 10;
                if (params.view !== "row") {
                  params.view = "row";
                  syncDockToggle(0, 0);
                }
                sim.activeIdx = clampVal(Math.floor(sim.stepClock / 1.65), 0, 3);
              } else if (focus === "col") {
                sim.revealCount = 10;
                if (params.view !== "col") {
                  params.view = "col";
                  syncDockToggle(0, 1);
                }
                sim.activeIdx = clampVal(Math.floor(sim.stepClock / 1.70), 0, 3);
              }
            } else {
              sim.revealCount = 10;
            }
          },
          onParamChange(sim, key) {
            if (!sim) return;
            if (key === "view") {
              sim.userOverride = true;
              sim.revealCount = 10;
            }
          }
        },
        render(g, progress, params, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const isThumb = !!ctx.isThumbnail;
          const sim = ctx.sim || { stepClock: 4, activeIdx: 2, revealCount: 10, userOverride: true };
          const stepFocus = isThumb ? "free" : (ctx.stepFocus || "free");
          const hKey = ctx.hoverKey || null;

          const gamma = clampVal(params.gamma, 0.50, 0.98);
          const lam = clampVal(params.lam, 0.10, 0.95);
          const tri = computeUpperTriMath(gamma, lam);

          const isExpand = stepFocus === "expand";
          const isColView = hKey === "col" || (hKey !== "row" && params.view === "col");
          const activeIdx = clampVal(sim.activeIdx, 0, 3);
          const revealCount = isExpand ? sim.revealCount : 10;

          const accentCol = isColView ? P.teal : P.brand;
          const accentBg = isColView ? P.tealPale : P.pale;
          const activeCellFill = isColView ? "#CCFBF1" : "#DBEAFE";

          /* ---------- 左侧开放舞台：交互式 4×4 上三角求和矩阵 (x: 52..910) ---------- */
          S.richText(g, {
            x: 56, y: 156, w: 540, h: 34,
            text: isColView
              ? "上三角求和矩阵 $(t, k)$：按列换序求和（后向视角）"
              : "上三角求和矩阵 $(t, k)$：按行求和（前向视角）",
            fontSize: 18.2, weight: 800, color: P.navy
          });
          mathPill(g, S, {
            x: 904, y: 173, w: 244, h: 28, anchor: "end",
            text: isExpand ? "步骤 ① 展开 $10$ 项加权误差" : "点击行标、列标或单元格聚焦",
            color: accentCol, bg: accentBg, fontSize: 12.4
          });

          // 视角切换公式横幅 (x: 56..904, y: 200..250)
          g.appendChild(S.el("rect", {
            x: 56, y: 200, width: 848, height: 50, rx: 10,
            fill: accentBg, stroke: accentCol, "stroke-opacity": 0.42, "stroke-width": 1.3
          }));
          S.tex(g, {
            x: 64, y: 204, w: 832, h: 42,
            tex: isColView
              ? "\\sum_{k=0}^{3}\\delta_k \\sum_{t=0}^{k} (\\gamma\\lambda)^{k-t}\\mathbb{I}[S_t = s] = \\sum_{k=0}^{3} \\delta_k\\,z_k(s)"
              : "G_t^\\lambda - V(S_t) = \\sum_{k=t}^{3} (\\gamma\\lambda)^{k-t}\\,\\delta_k \\quad (0 \\le t \\le k \\le 3)",
            fontSize: 16.2, color: P.navy, align: "center"
          });

          // 4×4 上三角矩阵坐标
          const gx = 180, gy = 318, cw = 136, ch = 84;
          const STATE_TEX = ["\\mathrm{S7}", "\\mathrm{S4}", "\\mathrm{S4}", "\\mathrm{S4}"];

          // 列标题（k = 0..3，可点击切到后向列视图并聚焦第 k 列）
          for (let k = 0; k < 4; k++) {
            const cx = gx + k * cw;
            const hl = !isExpand && isColView && k === activeIdx;
            const colHdrG = S.el("g");
            colHdrG.appendChild(S.el("rect", {
              x: cx + 4, y: 262, width: cw - 8, height: 48, rx: 8,
              fill: hl ? P.tealPale : "#F8FAFC",
              stroke: hl ? P.teal : "#CBD5E1", "stroke-width": hl ? 2.0 : 1.1
            }));
            S.tex(colHdrG, {
              x: cx + 6, y: 265, w: cw - 12, h: 20,
              tex: `k = ${k}`, fontSize: 13.5, color: hl ? P.teal : P.navy, align: "center"
            });
            S.tex(colHdrG, {
              x: cx + 6, y: 285, w: cw - 12, h: 20,
              tex: `\\delta_${k} = ${fmtSigned(tri.deltas[k], 2)}`,
              fontSize: 12.2, color: hl ? P.teal : P.muted, align: "center"
            });
            S.clickable(colHdrG, () => {
              params.view = "col";
              sim.activeIdx = k;
              sim.userOverride = true;
              sim.revealCount = 10;
              syncDockToggle(0, 1);
              if (ctx.rerender) ctx.rerender();
            });
            g.appendChild(colHdrG);
          }

          // 行标题（t = 0..3，可点击切到前向行视图并聚焦第 t 行）
          for (let t = 0; t < 4; t++) {
            const ry = gy + t * ch;
            const hl = !isExpand && !isColView && t === activeIdx;
            const rowHdrG = S.el("g");
            rowHdrG.appendChild(S.el("rect", {
              x: 56, y: ry + 8, width: 114, height: ch - 16, rx: 8,
              fill: hl ? P.pale : "#F8FAFC",
              stroke: hl ? P.brand : "#CBD5E1", "stroke-width": hl ? 2.0 : 1.1
            }));
            S.tex(rowHdrG, {
              x: 60, y: ry + 14, w: 106, h: 26,
              tex: `t = ${t}`, fontSize: 14, color: hl ? P.brand : P.navy, align: "center"
            });
            S.tex(rowHdrG, {
              x: 60, y: ry + 42, w: 106, h: 24,
              tex: `S_${t} = ${STATE_TEX[t]}`,
              fontSize: 12.6, color: hl ? P.brand : P.muted, align: "center"
            });
            S.clickable(rowHdrG, () => {
              params.view = "row";
              sim.activeIdx = t;
              sim.userOverride = true;
              sim.revealCount = 10;
              syncDockToggle(0, 0);
              if (ctx.rerender) ctx.rerender();
            });
            g.appendChild(rowHdrG);
          }

          // 绘制 16 个单元格（上三角 10 个有效项 + 下三角 6 个零项）
          let upperOrder = 0;
          for (let t = 0; t < 4; t++) {
            for (let k = 0; k < 4; k++) {
              const cx = gx + k * cw;
              const cy = gy + t * ch;
              if (k < t) {
                g.appendChild(S.el("rect", {
                  x: cx + 2, y: cy + 2, width: cw - 4, height: ch - 4, rx: 7,
                  fill: "#F8FAFC", stroke: "#E2E8F0", "stroke-width": 1
                }));
                S.tex(g, {
                  x: cx + 8, y: cy + 24, w: cw - 16, h: 24,
                  tex: "0", fontSize: 15, color: "#CBD5E1", align: "center"
                });
                S.tex(g, {
                  x: cx + 8, y: cy + 48, w: cw - 16, h: 20,
                  tex: "k < t", fontSize: 11.2, color: "#CBD5E1", align: "center"
                });
                continue;
              }

              upperOrder++;
              const visible = upperOrder <= revealCount;
              const cell = tri.cells[t][k];
              const isLit = !isExpand && (isColView ? k === activeIdx : t === activeIdx);
              const isDone = !isExpand && (isColView ? k < activeIdx : t < activeIdx);
              const triHot = hKey === "tri";

              let fill = P.white;
              if (!visible) fill = "#F8FAFC";
              else if (isLit) fill = activeCellFill;
              else if (isDone) fill = accentBg;
              else if (triHot) fill = P.goldPale;

              const cellG = S.el("g", { opacity: visible ? 1 : 0.20 });
              cellG.appendChild(S.el("rect", {
                x: cx + 2, y: cy + 2, width: cw - 4, height: ch - 4, rx: 7,
                fill, stroke: isLit ? accentCol : (triHot ? P.gold : "#94A3B8"),
                "stroke-width": isLit ? 2.2 : 1.15
              }));

              const termTex = cell.power === 0
                ? `\\delta_${k}`
                : cell.power === 1
                  ? `(\\gamma\\lambda)\\delta_${k}`
                  : `(\\gamma\\lambda)^{${cell.power}}\\delta_${k}`;
              S.tex(cellG, {
                x: cx + 6, y: cy + 10, w: cw - 12, h: 26,
                tex: termTex, fontSize: 13.4, color: isLit ? accentCol : P.muted, align: "center"
              });
              S.tex(cellG, {
                x: cx + 6, y: cy + 42, w: cw - 12, h: 28,
                tex: fmtSigned(cell.val, 4),
                fontSize: 15.8, color: isLit ? accentCol : P.navy, align: "center"
              });

              S.clickable(cellG, () => {
                sim.userOverride = true;
                sim.revealCount = 10;
                if (isColView) {
                  if (sim.activeIdx === k) {
                    params.view = "row";
                    sim.activeIdx = t;
                    syncDockToggle(0, 0);
                  } else {
                    sim.activeIdx = k;
                  }
                } else {
                  if (sim.activeIdx === t) {
                    params.view = "col";
                    sim.activeIdx = k;
                    syncDockToggle(0, 1);
                  } else {
                    sim.activeIdx = t;
                  }
                }
                if (ctx.rerender) ctx.rerender();
              });
              g.appendChild(cellG);
            }
          }

          // 当前高亮行或列的醒目外框（几何直观展示横向按行 vs 纵向按列）
          if (!isExpand) {
            if (!isColView) {
              g.appendChild(S.el("rect", {
                x: gx + activeIdx * cw + 1, y: gy + activeIdx * ch + 1,
                width: (4 - activeIdx) * cw - 2, height: ch - 2, rx: 9,
                fill: "none", stroke: P.brand, "stroke-width": 3.2
              }));
            } else {
              g.appendChild(S.el("rect", {
                x: gx + activeIdx * cw + 1, y: gy + 1,
                width: cw - 2, height: (activeIdx + 1) * ch - 2, rx: 9,
                fill: "none", stroke: P.teal, "stroke-width": 3.2
              }));
            }
          }

          // 右侧每行之和 R_t（前向视角）
          const rowSumX = gx + 4 * cw + 14;
          for (let t = 0; t < 4; t++) {
            const ry = gy + t * ch;
            const hl = !isExpand && !isColView && t === activeIdx;
            const rowSumOp = isExpand ? 0.45 : (isColView ? 0.55 : 1.0);
            const rsg = S.el("g", { opacity: rowSumOp });
            rsg.appendChild(S.el("rect", {
              x: rowSumX, y: ry + 14, width: 164, height: ch - 28, rx: 8,
              fill: hl ? P.pale : "#F8FAFC",
              stroke: hl ? P.brand : "#CBD5E1", "stroke-width": hl ? 2.0 : 1.1
            }));
            S.tex(rsg, {
              x: rowSumX + 6, y: ry + 17, w: 152, h: 22,
              tex: `G_${t}^\\lambda - V(S_${t})`,
              fontSize: 11.8, color: hl ? P.brand : P.muted, align: "center"
            });
            S.tex(rsg, {
              x: rowSumX + 6, y: ry + 39, w: 152, h: 24,
              tex: `= ${fmtSigned(tri.rowSums[t], 4)}`,
              fontSize: 13.8, color: hl ? P.brand : P.navy, align: "center"
            });
            g.appendChild(rsg);
          }

          // 下方每列之和 C_k（后向视角）
          const colSumY = gy + 4 * ch + 14;
          for (let k = 0; k < 4; k++) {
            const cx = gx + k * cw;
            const hl = !isExpand && isColView && k === activeIdx;
            const colSumOp = isExpand ? 0.45 : (isColView ? 1.0 : 0.55);
            const csg = S.el("g", { opacity: colSumOp });
            csg.appendChild(S.el("rect", {
              x: cx + 4, y: colSumY, width: cw - 8, height: 50, rx: 8,
              fill: hl ? P.tealPale : "#F8FAFC",
              stroke: hl ? P.teal : "#CBD5E1", "stroke-width": hl ? 2.0 : 1.1
            }));
            S.tex(csg, {
              x: cx + 6, y: colSumY + 3, w: cw - 12, h: 20,
              tex: `\\delta_${k}\\sum_s z_${k}(s)`,
              fontSize: 11.4, color: hl ? P.teal : P.muted, align: "center"
            });
            S.tex(csg, {
              x: cx + 6, y: colSumY + 24, w: cw - 12, h: 22,
              tex: `= ${fmtSigned(tri.colSums[k], 4)}`,
              fontSize: 13.4, color: hl ? P.teal : P.navy, align: "center"
            });
            g.appendChild(csg);
          }

          // 左下方冻结价值表说明
          S.richText(g, {
            x: 56, y: 728, w: 848, h: 24,
            text: `泥地四步冻结表：$V(\\mathrm{S7})=0.25,\\; V(\\mathrm{S4})=0.50,\\; V(\\mathrm{G})=0$；当前单步衰减因子 $\\gamma\\lambda = ${tri.gl.toFixed(3)}$`,
            fontSize: 13.2, weight: 600, color: P.muted
          });

          /* ---------- 中间轻量分隔线 ---------- */
          g.appendChild(S.el("line", {
            x1: 920, y1: 160, x2: 920, y2: 752, stroke: "#E2E8F0", "stroke-width": 1.2
          }));

          /* ---------- 右侧开放舞台：实时数值严格恒等验算 (x: 936..1552) ---------- */
          const rx = 938, rw = 612;
          const rightOp = isExpand ? 0.60 : 1.0;
          const rg = S.el("g", { opacity: rightOp });
          g.appendChild(rg);

          S.richText(rg, {
            x: rx, y: 156, w: 500, h: 34,
            text: "实时精确数值核验：按行总和 $\\equiv$ 按列总和",
            fontSize: 18.2, weight: 800, color: P.navy
          });

          // 盒 1：全局总和严格恒等卡 (y: 200..378)
          rg.appendChild(S.el("rect", {
            x: rx, y: 200, width: rw, height: 178, rx: 12,
            fill: P.white, stroke: "#CBD5E1", "stroke-width": 1.3
          }));
          S.richText(rg, {
            x: rx + 18, y: 212, w: rw - 36, h: 24,
            text: "全回合总更新量核验（对任意 $\\gamma, \\lambda$ 零误差相等）",
            fontSize: 14, weight: 700, color: P.navy
          });

          // 左侧行总和子卡
          rg.appendChild(S.el("rect", {
            x: rx + 18, y: 246, width: 256, height: 84, rx: 10,
            fill: P.pale, stroke: P.brand, "stroke-width": !isColView ? 2.2 : 1.2
          }));
          S.richText(rg, {
            x: rx + 24, y: 254, w: 244, h: 24,
            text: "前向按行总和 $\\sum_{t=0}^{3} R_t$",
            fontSize: 13.2, weight: 700, color: P.brand, align: "center"
          });
          S.tex(rg, {
            x: rx + 24, y: 282, w: 244, h: 40,
            tex: fmtSigned(tri.rowGrand, 4),
            fontSize: 22, color: P.brand, align: "center"
          });

          // 中央恒等号徽章
          rg.appendChild(S.el("circle", {
            cx: rx + rw / 2, cy: 288, r: 21,
            fill: P.greenPale, stroke: P.green, "stroke-width": 2
          }));
          S.tex(rg, {
            x: rx + rw / 2 - 18, y: 270, w: 36, h: 36,
            tex: "\\equiv", fontSize: 22, color: P.green, align: "center"
          });

          // 右侧列总和子卡
          rg.appendChild(S.el("rect", {
            x: rx + rw - 274, y: 246, width: 256, height: 84, rx: 10,
            fill: P.tealPale, stroke: P.teal, "stroke-width": isColView ? 2.2 : 1.2
          }));
          S.richText(rg, {
            x: rx + rw - 268, y: 254, w: 244, h: 24,
            text: "后向按列总和 $\\sum_{k=0}^{3} C_k$",
            fontSize: 13.2, weight: 700, color: P.teal, align: "center"
          });
          S.tex(rg, {
            x: rx + rw - 268, y: 282, w: 244, h: 40,
            tex: fmtSigned(tri.colGrand, 4),
            fontSize: 22, color: P.teal, align: "center"
          });

          const diffGrand = Math.abs(tri.rowGrand - tri.colGrand);
          S.richText(rg, {
            x: rx + 18, y: 342, w: rw - 36, h: 26,
            text: `数值差 $\\left|\\sum_t R_t - \\sum_k C_k\\right| = ${diffGrand.toFixed(4)}$（完全恒等）`,
            fontSize: 13.5, weight: 700, color: P.green, align: "center"
          });

          // 盒 2：逐状态指示函数核验 S7 与 S4 (y: 394..612)
          rg.appendChild(S.el("rect", {
            x: rx, y: 394, width: rw, height: 218, rx: 12,
            fill: P.white, stroke: "#CBD5E1", "stroke-width": 1.3
          }));
          S.richText(rg, {
            x: rx + 18, y: 406, w: rw - 36, h: 28,
            text: "逐状态精确等价：$\\sum_{t:S_t=s}(G_t^\\lambda - V(s)) \\equiv \\sum_{k=0}^{3}\\delta_k z_k(s)$",
            fontSize: 14.2, weight: 700, color: P.navy
          });

          const stateRows = [
            {
              y: 448, stateTex: "\\mathrm{S7}", rowsDesc: "行 $t=0$",
              fwd: tri.s7Fwd, bwd: tri.s7Bwd,
              zTex: `z_k(\\mathrm{S7}) = (1,\\;${tri.zS7[1].toFixed(2)},\\;${tri.zS7[2].toFixed(2)},\\;${tri.zS7[3].toFixed(2)})`
            },
            {
              y: 528, stateTex: "\\mathrm{S4}", rowsDesc: "行 $t=1,2,3$",
              fwd: tri.s4Fwd, bwd: tri.s4Bwd,
              zTex: `z_k(\\mathrm{S4}) = (0,\\;1,\\;${tri.zS4[2].toFixed(2)},\\;${tri.zS4[3].toFixed(2)})`
            }
          ];
          stateRows.forEach(sr => {
            rg.appendChild(S.el("rect", {
              x: rx + 18, y: sr.y, width: rw - 36, height: 70, rx: 9,
              fill: "#F8FAFC", stroke: "#E2E8F0", "stroke-width": 1.15
            }));
            S.richText(rg, {
              x: rx + 30, y: sr.y + 8, w: 170, h: 24,
              text: `状态 $${sr.stateTex}$（${sr.rowsDesc}）`,
              fontSize: 13.4, weight: 800, color: P.navy
            });
            S.richText(rg, {
              x: rx + 216, y: sr.y + 8, w: 362, h: 28,
              text: `前向 $${fmtSigned(sr.fwd, 4)}$ $\\equiv$ 后向 $${fmtSigned(sr.bwd, 4)}$`,
              fontSize: 14, weight: 700, color: P.green, align: "right"
            });
            S.tex(rg, {
              x: rx + 30, y: sr.y + 38, w: rw - 60, h: 26,
              tex: sr.zTex, fontSize: 13.2, color: P.teal, align: "left"
            });
          });

          // 盒 3：当前聚焦解读 + 离线冻结前提提示 (y: 628..752)
          rg.appendChild(S.el("rect", {
            x: rx, y: 628, width: rw, height: 124, rx: 12,
            fill: P.goldPale, stroke: P.gold, "stroke-opacity": 0.42, "stroke-width": 1.3
          }));
          const activeExplain = isColView
            ? `当前聚焦第 $k=${activeIdx}$ 列：当步误差 $\\delta_${activeIdx} = ${fmtSigned(tri.deltas[activeIdx], 3)}$ 立刻乘以 $t\\le ${activeIdx}$ 的衰减权之和，实时在线维护 $z_${activeIdx}(s)$，无需等待未来。`
            : `当前聚焦第 $t=${activeIdx}$ 行：计算前向目标 $G_${activeIdx}^\\lambda - V(S_${activeIdx}) = ${fmtSigned(tri.rowSums[activeIdx], 4)}$ 需等待未来 ${3 - activeIdx} 步全部 TD 误差，无法当步完成。`;
          S.richText(rg, {
            x: rx + 18, y: 638, w: rw - 36, h: 52,
            text: activeExplain,
            fontSize: 13.4, weight: 700, color: P.navy, lineHeight: 1.45
          });
          S.richText(rg, {
            x: rx + 18, y: 696, w: rw - 36, h: 48,
            text: "严格前提：回合内价值表 $V$ 保持冻结（离线统一写入）；若每步在线改表，则需采用荷兰迹（真在线 $\\mathrm{TD}(\\lambda)$）保持严格等价。",
            fontSize: 12.8, weight: 600, color: P.slate, lineHeight: 1.4
          });

          /* ---------- 底部联动 KaTeX 公式条 (y: 772..832) ---------- */
          S.linkedEq(g, {
            x: 56, y: 772, w: 1492, h: 60, fontSize: 16.2, ctx,
            tokens: [
              { tex: "\\sum_{t=0}^{T-1}(G_t^\\lambda - V(S_t))\\mathbb{I}[S_t=s]", key: "row", color: P.brand, bg: P.pale, w: 344 },
              { tex: "=", w: 34 },
              { tex: "\\sum_{t=0}^{T-1}\\sum_{k=t}^{T-1}(\\gamma\\lambda)^{k-t}\\delta_k\\mathbb{I}[S_t=s]", key: "tri", color: P.gold, bg: P.goldPale, w: 376 },
              { tex: "=", w: 34 },
              { tex: "\\sum_{k=0}^{T-1}\\delta_k\\,z_k(s)", key: "col", color: P.teal, bg: P.tealPale, w: 204 }
            ]
          });
        }
      },

      /* ====================================================================
         节拍 4（自测）：第 7 章随堂数学自测（完整离线 KaTeX 排版）
         ==================================================================== */
      {
        tag: "自测",
        shortTitle: "随堂数学自测",
        title: "第 7 章随堂数学自测：收缩系数、$\\lambda$ 角色与前后向等价",
        core: "检验 $\\lambda$-Bellman 算子收缩系数 $c_\\lambda$ 精确计算、$\\lambda$ 与 $\\gamma$ 的本质区分以及前向与后向严格等价的条件",
        caption: "完成本组 $3$ 道随堂数学自测题，巩固 $c_\\lambda$ 数值计算与前向/后向资格迹的等价条件。",
        duration: 4,
        render(g, progress, params, S) {
          const P = S.P;
          const cols = [
            {
              x: 56, title: "一、$\\lambda$-回报与算子收缩", accent: P.brand, bg: P.pale,
              lines: [
                "几何权重 $w_n = (1-\\lambda)\\lambda^{n-1}$，全步权重加总恒为 $1$",
                "收缩系数 $c_\\lambda = \\frac{(1-\\lambda)\\gamma}{1-\\gamma\\lambda} \\le \\gamma$，不动点恒为 $v_\\pi$",
                "$\\gamma$ 定义 MDP 真值，而 $\\lambda$ 仅调节偏差-方差与收敛速度"
              ]
            },
            {
              x: 558, title: "二、三类资格迹对比", accent: P.teal, bg: P.tealPale,
              lines: [
                "累积迹：$z_t(S_t) = \\gamma\\lambda z_{t-1}(S_t) + 1$，重复访问可超 $1$",
                "替代迹：$z_t(S_t) = 1$，每次访问重置截顶以防过冲",
                "荷兰迹：$z_t(S_t) = (1-\\alpha)\\gamma\\lambda z_{t-1}(S_t) + 1$，真在线折中"
              ]
            },
            {
              x: 1060, title: "三、前后向求和换序等价", accent: P.gold, bg: P.goldPale,
              lines: [
                "上三角阵列 $(t, k)$ 按行求和对应非因果前向 $\\lambda$-回报",
                "交换次序按列求和即得在线因果后向资格迹 $\\sum_k \\delta_k z_k(s)$",
                "严格等价要求回合内价值表冻结；在线改表需用荷兰迹"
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
                x: c.x + 24, y: 254 + li * 74, w: 436, h: 60,
                text: ln, fontSize: 15.8, weight: 600, color: P.ink, lineHeight: 1.45
              });
            });
          });
        },
        questions: [
          {
            type: "number",
            prompt: "1. 给定折扣率 $\\gamma = 0.9$、迹衰减参数 $\\lambda = 0.8$，计算 $\\lambda$-Bellman 算子的无穷范数收缩系数 $c_\\lambda = \\frac{(1 - \\lambda)\\gamma}{1 - \\gamma\\lambda}$（可填小数 $0.643$ 或分数 $9/14$）。",
            answer: 9 / 14,
            tol: 0.005,
            explain: "代入公式 $c_\\lambda = \\frac{(1 - 0.8) \\times 0.9}{1 - 0.9 \\times 0.8} = \\frac{0.18}{0.28} = \\frac{9}{14} \\approx 0.6429$。它明显小于单步 $\\mathrm{TD}(0)$ 的 $\\gamma = 0.9$，说明 $\\lambda$-回报通过前瞻多步加速了算子收缩。"
          },
          {
            type: "choice",
            prompt: "2. 折扣率 $\\gamma$ 与资格迹参数 $\\lambda$ 在强化学习中的根本区别是什么？",
            options: [
              "$\\gamma$ 是 MDP 问题定义的一部分，决定了真实价值 $v_\\pi$ 与有效时间视野；$\\lambda$ 是算法超参数，仅调节自举偏差与方差的权衡，不改变不动点 $v_\\pi$",
              "$\\lambda$ 决定真实最优策略，而 $\\gamma$ 仅用于控制资格迹衰减速度",
              "二者完全等价，因为资格迹公式中只出现乘积 $\\gamma\\lambda$",
              "只有 $\\lambda \\in [0, 1)$ 时价值函数才存在不动点，$\\gamma$ 可以任意大于 $1$"
            ],
            answer: 0,
            explain: "$\\gamma$ 定义了回报 $G_t$ 与目标真值 $v_\\pi$；无论 $\\lambda$ 取 $[0, 1]$ 中何值，$\\lambda$-Bellman 算子的唯一不动点始终是同一个 $v_\\pi$，$\\lambda$ 只控制偏差-方差权衡与在线信用传播长度。"
          },
          {
            type: "choice",
            prompt: "3. 经典后向累积资格迹 $\\mathrm{TD}(\\lambda)$ 与前向 $\\lambda$-回报的总更新量在什么条件下严格相等？",
            options: [
              "在回合过程中保持价值表 $V$ 冻结，将全部更新量累加并于回合结束后离线一次性写入时严格相等",
              "在每一步在线立即修改价值表 $V$ 时也始终与前向 $\\lambda$-回报严格相等",
              "仅当所有状态互不重复访问且步长 $\\alpha = 1$ 时才相等",
              "仅当折扣率 $\\gamma = 0$ 时二者才相等"
            ],
            answer: 0,
            explain: "由上三角矩阵 $(t, k)$ 求和换序可知，前向与后向严格相等要求每一步 TD 误差 $\\delta_k$ 基于同一张冻结价值表计算（离线更新）；若每步在线改表，严格等价需采用真在线 $\\mathrm{TD}(\\lambda)$ 与荷兰迹。"
          }
        ]
      }
    ]
  });
})();
