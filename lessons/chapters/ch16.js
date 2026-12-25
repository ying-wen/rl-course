/* ==========================================================================
   第 16 章：平均奖励、差分 TD 与 Howard 策略迭代 (v2.1 分步引导与离线 KaTeX 版)
   4 节拍交互式矢量动画 · 严格对齐 Slides v2.1 Academic Blue 视觉语言
   统一数学记号：平均奖励率 r(π)、差分价值 h_π(s)、商空间平移 h+c1、RVI 锚定、Howard 策略迭代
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
    x, y, text, tex, color, bg, fontSize = 12.8, anchor = "start",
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
     核心数学引擎 1：节拍 1 三态无终点循环流、Laurent 展开与商空间平移检验
     转移矩阵：P_π 循环矩阵（前移 p=0.75，原地停留 1-p=0.25，非周期单链）
     单步奖励：r_π = (4.5, 0, 0)^T，稳态分布 d_π = (1/3, 1/3, 1/3)^T
     精确解析解：r(π) = 1.50，规范零均值差分价值 h_π = (+2.00, -2.00, 0.00)^T
     ======================================================================== */
  const B1_P_FWD = 0.75;
  const B1_P_STAY = 0.25;
  const B1_REW = [4.5, 0.0, 0.0];
  const B1_RATE = 1.5;
  const B1_H_CANON = [2.0, -2.0, 0.0];

  function solveThreeStateCycle(gamma, cShift) {
    const gm = clampVal(gamma, 0.50, 0.99);
    const a = 1 - B1_P_STAY * gm;
    const b = -B1_P_FWD * gm;
    const denom = a * a * a + b * b * b; // = (1 - gm)(a^2 - ab + b^2)
    const v1 = (B1_REW[0] * a * a) / denom;
    const v2 = (B1_REW[0] * b * b) / denom;
    const v3 = (-B1_REW[0] * a * b) / denom;
    const asymptote = B1_RATE / (1 - gm);
    const centered = [v1 - asymptote, v2 - asymptote, v3 - asymptote];
    const gap12 = v1 - v2;

    const c = cShift || 0;
    const hShifted = B1_H_CANON.map(val => val + c);
    // 实时校验 Poisson 方程残差：res_i = r_i - r(π) + (P_π h)_i - h_i
    const residuals = [0, 1, 2].map(i => {
      const next = (i + 1) % 3;
      const ph = B1_P_STAY * hShifted[i] + B1_P_FWD * hShifted[next];
      return B1_REW[i] - B1_RATE + ph - hShifted[i];
    });
    const maxRes = Math.max(...residuals.map(Math.abs));

    return {
      gamma: gm,
      rate: B1_RATE,
      asymptote,
      v: [v1, v2, v3],
      centered,
      gap12,
      hCanon: B1_H_CANON,
      hShifted,
      residuals,
      maxRes
    };
  }

  /* ========================================================================
     核心数学引擎 2：节拍 2 四态持续服务环实时仿真（无锚定 VI vs RVI vs 差分 TD）
     4 态非周期单链循环：s_0 -> s_1 -> s_2 -> s_3 -> s_0 (p_fwd=0.75, p_stay=0.25)
     单步奖励：r_π = (4.4, 2.6, 0.8, 0.2)^T -> r(π) = 2.00
     精确零均值差分价值：h_π^0 = (+2.40, -0.80, -1.60, 0.00)^T
     ======================================================================== */
  const B2_P_FWD = 0.75;
  const B2_P_STAY = 0.25;
  const B2_REW = [4.4, 2.6, 0.8, 0.2];
  const B2_TRUE_RATE = 2.0;
  const B2_H_CANON = [2.4, -0.8, -1.6, 0.0];
  const B2_MAX_STEPS = 100;

  function nextRand(sim) {
    // 确定性 LCG 伪随机流，保证每帧可复现与平滑播放
    sim.rng = (sim.rng * 1664525 + 1013904223) >>> 0;
    return sim.rng / 4294967296;
  }

  function createBeat2Sim(params) {
    const anchor = clampVal(Math.round(params.anchor || 0), 0, 3);
    const sim = {
      t: 0,
      curState: 0,
      prevState: 0,
      lastNext: 1,
      lastRew: B2_REW[0],
      lastDelta: 0,
      rng: 2463534242,
      anchor,
      uUnanchored: [0, 0, 0, 0],
      hRvi: [0, 0, 0, 0],
      rviRateEst: 0,
      hDtd: [0, 0, 0, 0],
      rBar: 0,
      hist: [],
      stepClock: 0,
      stepAcc: 0,
      tokenT: 1,
      userOverride: false
    };
    sim.hist.push({
      t: 0,
      rBar: 0,
      rviRate: 0,
      unMean: 0,
      rviMean: 0,
      dtdMean: 0
    });
    // 预推进 4 步使初始曲线即具可读几何形态
    for (let k = 0; k < 4; k++) {
      advanceBeat2Once(sim, params);
    }
    return sim;
  }

  function reanchorRvi(sim, newAnchor) {
    const anc = clampVal(Math.round(newAnchor || 0), 0, 3);
    sim.anchor = anc;
    const ref = sim.hRvi[anc];
    for (let i = 0; i < 4; i++) sim.hRvi[i] -= ref;
  }

  function advanceBeat2Once(sim, params) {
    if (sim.t >= B2_MAX_STEPS) return;
    const alpha = clampVal(params.alpha || 0.20, 0.05, 0.40);
    const beta = clampVal(params.beta || 0.08, 0.02, 0.20);
    const anc = clampVal(Math.round(params.anchor || 0), 0, 3);
    if (sim.anchor !== anc) reanchorRvi(sim, anc);

    sim.t += 1;
    const s = sim.curState;
    const uRand = nextRand(sim);
    const sp = uRand < B2_P_FWD ? (s + 1) % 4 : s;
    const rew = B2_REW[s];

    // 1. 差分 TD（奖励中心化同步更新 h_hat 与 R_bar）
    const delta = rew - sim.rBar + sim.hDtd[sp] - sim.hDtd[s];
    sim.hDtd[s] += alpha * delta;
    sim.rBar += beta * delta;

    // 2. 无锚定 VI 与 RVI（按阻尼 0.25 同步推进，使每 4 步等价一次完整全表扫描）
    const eta = 0.25;
    const nextUn = [0, 0, 0, 0];
    const tRvi = [0, 0, 0, 0];
    for (let i = 0; i < 4; i++) {
      const nxt = (i + 1) % 4;
      const bellUn = B2_REW[i] + B2_P_STAY * sim.uUnanchored[i] + B2_P_FWD * sim.uUnanchored[nxt];
      nextUn[i] = (1 - eta) * sim.uUnanchored[i] + eta * bellUn;
      tRvi[i] = B2_REW[i] + B2_P_STAY * sim.hRvi[i] + B2_P_FWD * sim.hRvi[nxt];
    }
    sim.uUnanchored = nextUn;
    const rviAnchorScalar = tRvi[anc];
    const gRvi = [0, 1, 2, 3].map(i => (1 - eta) * sim.hRvi[i] + eta * tRvi[i]);
    const gRef = gRvi[anc];
    for (let i = 0; i < 4; i++) sim.hRvi[i] = gRvi[i] - gRef;
    sim.rviRateEst = rviAnchorScalar;

    sim.prevState = s;
    sim.lastNext = sp;
    sim.lastRew = rew;
    sim.lastDelta = delta;
    sim.curState = sp;
    sim.tokenT = 0;

    const meanOf = arr => (arr[0] + arr[1] + arr[2] + arr[3]) / 4;
    sim.hist.push({
      t: sim.t,
      rBar: sim.rBar,
      rviRate: sim.rviRateEst,
      unMean: meanOf(sim.uUnanchored),
      rviMean: meanOf(sim.hRvi),
      dtdMean: meanOf(sim.hDtd)
    });
  }

  /* ========================================================================
     核心数学引擎 3：节拍 3 Howard 策略迭代精确求解与平局保原反例
     3 态单链 MDP：s_0（瞬态），{s_1, s_2}（常返类，共享常返锚点 h(s_2) = 0）
     s_0 动作：a_1 (-> s_2, r=1.0)，a_2 (-> s_1, r=1.5)，a_3 (0.8->s_1, 0.2->s_2, r=1.7)
     s_1 动作：b_1 (-> s_2, r=0.0)，b_2 (-> s_2, r=4.0)
     s_2 动作：c_1 (-> s_1, r=2.0)
     ======================================================================== */
  const B3_S0_ACTIONS = {
    a1: { id: "a1", tex: "a_1", p1: 0.0, p2: 1.0, r: 1.0 },
    a2: { id: "a2", tex: "a_2", p1: 1.0, p2: 0.0, r: 1.5 },
    a3: { id: "a3", tex: "a_3", p1: 0.8, p2: 0.2, r: 1.7 }
  };
  const B3_S1_ACTIONS = {
    b1: { id: "b1", tex: "b_1", r: 0.0 },
    b2: { id: "b2", tex: "b_2", r: 4.0 }
  };

  function evalHowardPolicy(aKey, bKey) {
    const act0 = B3_S0_ACTIONS[aKey];
    const act1 = B3_S1_ACTIONS[bKey];
    const gain = (act1.r + 2.0) / 2.0; // s_1 -> s_2 -> s_1 确定环，稳态 d=(0, 0.5, 0.5)
    const h2 = 0.0; // 共享常返锚点
    const h1 = act1.r - gain + h2;
    const h0 = act0.r - gain + act0.p1 * h1 + act0.p2 * h2;
    // 一步前瞻 Q_π(s, a) = r(s, a) + E[h_π(s')]
    const q0 = {
      a1: B3_S0_ACTIONS.a1.r + h2,
      a2: B3_S0_ACTIONS.a2.r + h1,
      a3: B3_S0_ACTIONS.a3.r + 0.8 * h1 + 0.2 * h2
    };
    const q1 = {
      b1: B3_S1_ACTIONS.b1.r + h2,
      b2: B3_S1_ACTIONS.b2.r + h2
    };
    const q0Max = Math.max(q0.a1, q0.a2, q0.a3);
    const q1Max = Math.max(q1.b1, q1.b2);
    const adv0 = q0Max - (gain + h0);
    const adv1 = q1Max - (gain + h1);
    return {
      aKey, bKey,
      nameTex: `(${act0.tex},\\,${act1.tex},\\,c_1)`,
      gain,
      h: [h0, h1, h2],
      q0, q1, adv0, adv1
    };
  }

  function buildHowardTrace(keepTie) {
    const seq = [];
    let a = "a1", b = "b1";
    for (let k = 0; k <= 4; k++) {
      const ev = evalHowardPolicy(a, b);
      let status = "init";
      let badgeTex = "\\text{初始策略}";
      let deltaR = 0;
      let deltaH0 = 0;
      if (k > 0) {
        const prev = seq[k - 1];
        deltaR = ev.gain - prev.gain;
        deltaH0 = ev.h[0] - prev.h[0];
        if (deltaR > 1e-9) {
          status = "gain";
          badgeTex = `r \\uparrow (+${deltaR.toFixed(1)})`;
        } else if (deltaH0 > 1e-9) {
          status = "bias";
          badgeTex = `h(s_0) \\uparrow (+${deltaH0.toFixed(1)})`;
        } else if (ev.aKey === prev.aKey && ev.bKey === prev.bKey) {
          status = "halt";
          badgeTex = "\\text{停机}\\;(\\pi^*)";
        } else {
          status = "cycle";
          badgeTex = "\\text{平局振荡}\\;\\circlearrowleft";
        }
      }
      seq.push(Object.assign({ k, status, badgeTex, deltaR, deltaH0 }, ev));

      // 策略改进步
      const eps = 1e-9;
      // s_1 改进
      const q1Max = Math.max(ev.q1.b1, ev.q1.b2);
      let nextB = b;
      if (ev.q1[b] < q1Max - eps) {
        nextB = ev.q1.b2 >= ev.q1.b1 ? "b2" : "b1";
      }
      // s_0 改进（对比平局保原 vs 取消平局保原）
      const q0Max = Math.max(ev.q0.a1, ev.q0.a2, ev.q0.a3);
      let nextA = a;
      if (ev.q0[a] < q0Max - eps) {
        // 严格改进：按顺序取第一个极大动作
        if (ev.q0.a1 >= q0Max - eps) nextA = "a1";
        else if (ev.q0.a2 >= q0Max - eps) nextA = "a2";
        else nextA = "a3";
      } else if (!keepTie) {
        // 未遵守平局保原：若存在另一平局动作则切换之，触发死循环反例
        const tied = ["a1", "a2", "a3"].filter(id => id !== a && Math.abs(ev.q0[id] - q0Max) < eps);
        if (tied.length > 0) nextA = tied[0];
      }
      a = nextA;
      b = nextB;
    }
    return seq;
  }

  const B3_ALL_POLICIES = [
    Object.assign({ labelTex: "\\pi_0", role: "path" }, evalHowardPolicy("a1", "b1")),
    Object.assign({ labelTex: "\\pi_{(a_2,b_1)}", role: "other" }, evalHowardPolicy("a2", "b1")),
    Object.assign({ labelTex: "\\pi_{(a_3,b_1)}", role: "other" }, evalHowardPolicy("a3", "b1")),
    Object.assign({ labelTex: "\\pi_1", role: "path" }, evalHowardPolicy("a1", "b2")),
    Object.assign({ labelTex: "\\pi_2", role: "opt" }, evalHowardPolicy("a2", "b2")),
    Object.assign({ labelTex: "\\pi_2'", role: "tie" }, evalHowardPolicy("a3", "b2"))
  ];

  /* ========================================================================
     注册第 16 章交互动画课 (v2.1)
     ======================================================================== */
  window.RLMorph.register({
    id: "ch16",
    num: 16,
    title: "平均奖励、差分 TD 与 Howard 策略迭代",
    subtitle: "从无终点经验流的平均奖励率与差分价值出发，可视化折扣发散与商空间平移不变性，实时对比相对价值迭代锚定与差分 TD，并验证 Howard 策略迭代的词典序有限终止。",
    takeaway: "无终点持续任务中折扣价值随折扣率趋近于一而发散，改用平均奖励率与差分价值可在商空间保持有限并对全局常数平移不变；相对价值迭代锚定与差分 TD 同步抑制常数漂移并追踪长期平均奖励率，Howard 策略迭代依托平局保留原动作实现严格词典序有限步终止。",
    tags: ["平均奖励率", "差分价值", "奖励中心化", "相对价值迭代", "Howard 策略迭代"],
    footer: "第 16 章 · 平均奖励、差分 TD 与 Howard 策略迭代（对齐课程教材第 16 章统一记号）",

    beats: [
      /* ====================================================================
         节拍 1（概念）：无终点经验流：折扣发散与差分价值的平移不变性
         ==================================================================== */
      {
        tag: "概念",
        shortTitle: "无终点与差分价值",
        title: "无终点经验流：折扣发散与差分价值的平移不变性",
        core: "$\\gamma\\to 1^-$ 时折扣价值按 $r(\\pi)/(1-\\gamma)$ 发散，而差分价值 $h_\\pi$ 在商空间 $\\mathbb{R}^{|\\mathcal{S}|}/\\mathrm{span}\\{\\mathbf{1}\\}$ 平移不变",
        caption: "依次观察折扣价值随 $\\gamma\\to 1^-$ 沿渐近线发散、扣除公共底座后相对落差稳定收敛至 $h_\\pi$、商空间平移 $h_\\pi+c\\mathbf{1}$ 保持泊松残差恒为零，最后直接拖动 $\\gamma$ 与 $c$ 手柄自由验证。",
        steps: [
          {
            short: "无终点下折扣价值随 $\\gamma\\to 1^-$ 发散",
            focus: "diverge",
            duration: 7.2,
            caption: "先看左侧三态无终点循环流（前移概率 $0.75$，仅 $s_1$ 产出即时奖励 $4.5$，长期平均奖励率 $r(\\pi)=1.50$）。当折扣率 $\\gamma$ 从 $0.55$ 逼近 $0.99$ 时，三个状态的折扣价值 $v_\\gamma(s)$ 共同沿着公共渐近线 $\\frac{r(\\pi)}{1-\\gamma}$ 急剧膨胀至 $150$ 以上。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.dispGamma = 0.56;
              sim.dispShift = 0.0;
              params.gamma = 0.56;
              params.shift = 0.0;
              syncDockSlider(0, 0.56, "0.56");
              syncDockSlider(1, 0.0, "+0.0");
            }
          },
          {
            short: "扣除公共底座 $\\frac{r(\\pi)}{1-\\gamma}$ 得有限差分值 $h_\\pi$",
            focus: "finite",
            duration: 7.0,
            caption: "聚焦左下角去底座标尺：虽然 $v_\\gamma(s_1)$ 与 $v_\\gamma(s_2)$ 都在 $\\gamma\\to 1^-$ 时发散，但两者竖直差值 $v_\\gamma(s_1)-v_\\gamma(s_2)$ 始终有界并收敛到精确差分落差 $h_\\pi(s_1)-h_\\pi(s_2)=4.00$，扣除公共底座即显现规范零均值差分价值 $(+2, -2, 0)$。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.dispGamma = 0.72;
              sim.dispShift = 0.0;
              params.gamma = 0.96;
              params.shift = 0.0;
              syncDockSlider(0, 0.96, "0.96");
              syncDockSlider(1, 0.0, "+0.0");
            }
          },
          {
            short: "泊松方程解在商空间允许任意平移 $h+c\\mathbf{1}$",
            focus: "quotient",
            duration: 7.2,
            caption: "转向右侧商空间 $\\mathbb{R}^{|\\mathcal{S}|}/\\mathrm{span}\\{\\mathbf{1}\\}$：因转移矩阵行和为 $1$ 有 $(I-P_\\pi)\\mathbf{1}=\\mathbf{0}$，将三根状态柱整体上下平移 $c$ 时，任意状态差 $h(s_1)-h(s_2)\\equiv 4.00$ 与泊松方程残差 $\\equiv 0.000$ 均严格不变。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.dispGamma = 0.95;
              params.gamma = 0.95;
              syncDockSlider(0, 0.95, "0.95");
            }
          },
          {
            short: "拖动 $\\gamma$ 与常数平移 $c$ 自由验证",
            focus: "free",
            duration: 7.0,
            caption: "自由验证模式：直接拖动左下曲线上的蓝色 $\\gamma$ 手柄观察折扣发散与有限落差，或上下拖动右侧金色 $c$ 手柄在商空间等价类上滑动并观察泊松残差始终归零。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.dispGamma = params.gamma;
              sim.dispShift = params.shift;
            }
          }
        ],
        controls: [
          {
            id: "gamma",
            type: "slider",
            label: "折扣率 $\\gamma$",
            min: 0.50, max: 0.99, step: 0.01, default: 0.90,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "shift",
            type: "slider",
            label: "常数平移 $c$",
            min: -3.0, max: 3.0, step: 0.1, default: 0.0,
            format: v => fmtSigned(Number(v), 1)
          },
          {
            id: "zeroMean",
            type: "button",
            label: "零均值锚 $c=0$",
            tone: "teal",
            onClick: (p, sim, h) => {
              p.shift = 0.0;
              if (sim) { sim.dispShift = 0.0; sim.userOverride = true; }
              syncDockSlider(1, 0.0, "+0.0");
              h.rerender();
            }
          },
          {
            id: "anchorS2",
            type: "button",
            label: "参照锚 $h(s_2)=0$",
            tone: "gold",
            onClick: (p, sim, h) => {
              p.shift = 2.0;
              if (sim) { sim.dispShift = 2.0; sim.userOverride = true; }
              syncDockSlider(1, 2.0, "+2.0");
              h.rerender();
            }
          }
        ],
        sim: {
          init(params) {
            return {
              dispGamma: params.gamma,
              dispShift: params.shift,
              stepClock: 0,
              orbitT: 0,
              userOverride: false
            };
          },
          step(sim, dt, params, stepInfo) {
            if (!sim) return;
            const safeDt = Math.min(0.06, Math.max(0.001, dt));
            const focus = (stepInfo && stepInfo.stepFocus) || "free";
            sim.stepClock += safeDt;
            sim.orbitT = (sim.orbitT + safeDt * 0.24) % 1;

            if (!sim.userOverride) {
              if (focus === "diverge") {
                const u = clampVal((sim.stepClock - 0.6) / 5.4, 0, 1);
                const ease = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
                const tgt = 0.56 + (0.98 - 0.56) * ease;
                sim.dispGamma = tgt;
                const snapped = Math.round(tgt * 100) / 100;
                if (Math.abs(params.gamma - snapped) >= 0.01) {
                  params.gamma = snapped;
                  syncDockSlider(0, snapped, snapped.toFixed(2));
                }
              } else if (focus === "finite") {
                const u = clampVal(sim.stepClock / 3.6, 0, 1);
                const ease = 1 - Math.pow(1 - u, 3);
                const tgt = 0.72 + (0.97 - 0.72) * ease;
                sim.dispGamma = tgt;
                const snapped = Math.round(tgt * 100) / 100;
                if (Math.abs(params.gamma - snapped) >= 0.01) {
                  params.gamma = snapped;
                  syncDockSlider(0, snapped, snapped.toFixed(2));
                }
              } else if (focus === "quotient") {
                const tgt = 2.1 * Math.sin(sim.stepClock * 0.92);
                sim.dispShift = tgt;
                const snapped = Math.round(tgt * 10) / 10;
                if (Math.abs(params.shift - snapped) >= 0.1) {
                  params.shift = snapped;
                  syncDockSlider(1, snapped, fmtSigned(snapped, 1));
                }
              } else {
                sim.dispGamma += (params.gamma - sim.dispGamma) * Math.min(1, safeDt * 6.0);
                sim.dispShift += (params.shift - sim.dispShift) * Math.min(1, safeDt * 6.0);
              }
            } else {
              sim.dispGamma += (params.gamma - sim.dispGamma) * Math.min(1, safeDt * 8.0);
              sim.dispShift += (params.shift - sim.dispShift) * Math.min(1, safeDt * 8.0);
            }
          },
          onParamChange(sim, key, params) {
            if (!sim) return;
            sim.userOverride = true;
            if (key === "gamma") sim.dispGamma = params.gamma;
            if (key === "shift") sim.dispShift = params.shift;
          }
        },
        render(g, progress, params, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const isThumb = !!ctx.isThumbnail;
          const sim = ctx.sim || { dispGamma: params.gamma, dispShift: params.shift, orbitT: 0.25, userOverride: true };
          const stepFocus = isThumb ? "free" : (ctx.stepFocus || "free");
          const hKey = ctx.hoverKey || null;

          const gm = isThumb ? 0.94 : clampVal(sim.dispGamma, 0.50, 0.99);
          const cShift = isThumb ? 1.2 : clampVal(sim.dispShift, -3.0, 3.0);
          const m = solveThreeStateCycle(gm, cShift);

          const isDiverge = stepFocus === "diverge";
          const isFinite = stepFocus === "finite";
          const isQuotient = stepFocus === "quotient";
          const isFree = stepFocus === "free";

          const leftOp = isQuotient ? 0.48 : 1.0;
          const rightOp = (isDiverge || isFinite) ? 0.48 : 1.0;

          /* ---------- 左侧开放舞台：三态持续循环流 + Laurent 展开 + 有限落差尺 ---------- */
          const lg = S.el("g", { opacity: leftOp });
          g.appendChild(lg);

          S.richText(lg, {
            x: 56, y: 156, w: 468, h: 32,
            text: "三态无终点循环流与 $\\mathrm{Laurent}$ 展开",
            fontSize: 18.2, weight: 800, color: P.navy
          });
          mathPill(lg, S, {
            x: 798, y: 172, w: 280, h: 28, anchor: "end",
            text: `渐近底座 $\\frac{r(\\pi)}{1-\\gamma} = ${m.asymptote.toFixed(1)}$`,
            color: P.red, bg: P.redPale, fontSize: 12.6
          });

          // 上部：三态持续循环流示意图 (x: 56..798, y: 198..336)
          lg.appendChild(S.el("rect", {
            x: 56, y: 198, width: 742, height: 138, rx: 12,
            fill: "#F8FAFC", stroke: "#CBD5E1", "stroke-width": 1.2
          }));

          const nodes = [
            { id: 0, x: 172, y: 282, tex: "s_1", col: P.brand, bg: P.pale, rTex: "R = 4.5" },
            { id: 1, x: 427, y: 282, tex: "s_2", col: P.teal,  bg: P.tealPale, rTex: "R = 0" },
            { id: 2, x: 682, y: 282, tex: "s_3", col: P.gold,  bg: P.goldPale, rTex: "R = 0" }
          ];

          // 前向转移箭头：s1 -> s2, s2 -> s3, 以及顶部返回弧 s3 -> s1
          S.arrow(lg, { x1: 224, y1: 282, x2: 375, y2: 282, color: P.brand, width: 2.6, marker: "arr-brand" });
          S.mathLabel(lg, { x: 299, y: 264, tex: "0.75,\\;R=4.5", size: 12.2, color: P.brand, w: 112, h: 22 });

          S.arrow(lg, { x1: 479, y1: 282, x2: 630, y2: 282, color: P.teal, width: 2.6, marker: "arr-teal" });
          S.mathLabel(lg, { x: 554, y: 264, tex: "0.75,\\;R=0", size: 12.2, color: P.teal, w: 96, h: 22 });

          // 返回顶部柔和贝塞尔弧 s3 -> s1（中点 y=230，文字置于弧上方 y=211 零重叠）
          lg.appendChild(S.el("path", {
            d: "M 668 249 Q 427 211 186 249",
            fill: "none", stroke: P.gold, "stroke-width": 2.4, "marker-end": "url(#arr-gold)"
          }));
          S.mathLabel(lg, { x: 427, y: 211, tex: "0.75,\\;R=0\\;\\text{（无终止闭环，每态自环 }0.25\\text{）}", size: 11.8, color: P.slate, w: 320, h: 20 });

          // 循环流平稳运动粒子
          const seg = sim.orbitT * 3;
          let tkX, tkY;
          if (seg < 1) {
            tkX = S.lerp(224, 375, seg);
            tkY = 282;
          } else if (seg < 2) {
            tkX = S.lerp(479, 630, seg - 1);
            tkY = 282;
          } else {
            const u = seg - 2;
            tkX = (1 - u) * (1 - u) * 668 + 2 * (1 - u) * u * 427 + u * u * 186;
            tkY = (1 - u) * (1 - u) * 249 + 2 * (1 - u) * u * 211 + u * u * 249;
          }
          lg.appendChild(S.el("circle", { cx: tkX, cy: tkY, r: 5.5, fill: P.navy, stroke: P.white, "stroke-width": 1.8 }));

          nodes.forEach((nd, i) => {
            lg.appendChild(S.el("rect", {
              x: nd.x - 50, y: nd.y - 31, width: 100, height: 62, rx: 11,
              fill: nd.bg, stroke: nd.col, "stroke-width": 2.2
            }));
            S.tex(lg, { x: nd.x - 44, y: nd.y - 29, w: 88, h: 26, tex: nd.tex, fontSize: 16.5, color: nd.col });
            S.tex(lg, {
              x: nd.x - 46, y: nd.y + 1, w: 92, h: 24,
              tex: `h_\\pi = ${fmtSigned(m.hCanon[i], 1)}`, fontSize: 12.2, color: P.navy
            });
          });

          // 中部：Laurent 展开曲线图 (x: 56..798, y: 348..630)
          const asymHot = hKey === "asym" || hKey === "vgamma" || isDiverge;
          lg.appendChild(S.el("rect", {
            x: 56, y: 348, width: 742, height: 282, rx: 12,
            fill: P.white, stroke: asymHot ? P.red : "#CBD5E1",
            "stroke-opacity": asymHot ? 0.65 : 0.9, "stroke-width": asymHot ? 1.8 : 1.2
          }));

          const px = 122, py = 382, pw = 626, ph = 200;
          const yMax = 160;
          const sx = gVal => px + ((clampVal(gVal, 0.50, 0.99) - 0.50) / 0.49) * pw;
          const sy = vVal => py + ph - (clampVal(vVal, 0, yMax) / yMax) * ph;

          S.richText(lg, {
            x: 72, y: 355, w: 320, h: 24,
            text: "折扣价值 $v_\\gamma(s)$ 沿公共渐近线发散",
            fontSize: 13.4, weight: 700, color: P.navy
          });
          S.richText(lg, {
            x: px + pw / 2 - 120, y: 604, w: 240, h: 22,
            text: "折扣率 $\\gamma \\in [0.50, 0.99]$",
            fontSize: 13, weight: 700, color: P.slate, align: "center"
          });

          // 网格与刻度
          [0, 40, 80, 120, 160].forEach(lv => {
            const yy = sy(lv);
            lg.appendChild(S.el("line", {
              x1: px, y1: yy, x2: px + pw, y2: yy,
              stroke: lv === 0 ? P.slate : "#E2E8F0", "stroke-width": lv === 0 ? 1.6 : 1
            }));
            S.mathLabel(lg, { x: px - 10, y: yy, tex: String(lv), size: 11.8, color: P.subtle, anchor: "end", w: 42, h: 20 });
          });
          [0.50, 0.60, 0.70, 0.80, 0.90, 0.99].forEach(lv => {
            const xx = sx(lv);
            lg.appendChild(S.el("line", {
              x1: xx, y1: py, x2: xx, y2: py + ph,
              stroke: lv === 0.50 ? P.slate : "#F1F5F9", "stroke-width": lv === 0.50 ? 1.6 : 1
            }));
            S.mathLabel(lg, { x: xx, y: py + ph + 14, tex: lv.toFixed(2), size: 11.8, color: P.subtle, anchor: "middle", w: 42, h: 20 });
          });

          // 曲线采样：渐近线 r/(1-γ) 及 v_γ(s_1), v_γ(s_2)
          const ptsAsym = [], ptsV1 = [], ptsV2 = [];
          const NSAMP = 70;
          for (let i = 0; i <= NSAMP; i++) {
            const gv = 0.50 + (0.49 * i) / NSAMP;
            const res = solveThreeStateCycle(gv, 0);
            ptsAsym.push([sx(gv), sy(res.asymptote)]);
            ptsV1.push([sx(gv), sy(res.v[0])]);
            ptsV2.push([sx(gv), sy(res.v[1])]);
          }
          const mkPath = pts => pts.map((pt, idx) => `${idx === 0 ? "M" : "L"} ${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`).join(" ");

          // 填充 v1 与 v2 之间狭窄的有限差值带
          const bandD = [
            mkPath(ptsV1),
            ...ptsV2.slice().reverse().map(pt => `L ${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`),
            "Z"
          ].join(" ");
          lg.appendChild(S.el("path", { d: bandD, fill: P.tealLight, "fill-opacity": 0.20 }));

          lg.appendChild(S.el("path", { d: mkPath(ptsV1), fill: "none", stroke: P.brand, "stroke-width": 2.8 }));
          lg.appendChild(S.el("path", { d: mkPath(ptsV2), fill: "none", stroke: P.teal, "stroke-width": 2.4 }));
          lg.appendChild(S.el("path", {
            d: mkPath(ptsAsym), fill: "none", stroke: P.red, "stroke-width": 2.4, "stroke-dasharray": "6 4"
          }));

          // 简洁左上图例
          const legItems = [
            { y: py + 14, col: P.brand, dashed: false, tex: "v_\\gamma(s_1)" },
            { y: py + 36, col: P.red,   dashed: true,  tex: "r(\\pi)/(1-\\gamma)" },
            { y: py + 58, col: P.teal,  dashed: false, tex: "v_\\gamma(s_2)" }
          ];
          legItems.forEach(li => {
            lg.appendChild(S.el("line", {
              x1: px + 14, y1: li.y, x2: px + 38, y2: li.y,
              stroke: li.col, "stroke-width": 2.6, "stroke-dasharray": li.dashed ? "5 3" : undefined
            }));
            S.mathLabel(lg, { x: px + 44, y: li.y, tex: li.tex, size: 12.2, color: li.col, anchor: "start", w: 120, h: 22 });
          });

          // 当前 γ 竖线与可拖动手柄
          const gx = sx(gm);
          const gyAsym = sy(m.asymptote);
          lg.appendChild(S.el("line", {
            x1: gx, y1: py, x2: gx, y2: py + ph,
            stroke: P.brand, "stroke-width": 1.6, "stroke-dasharray": "5 4", opacity: 0.72
          }));

          // 浮动读数卡（安全裁切留在绘图区内且远离左上图例）
          const fbW = 196, fbH = 54;
          const fbX = clampVal(gm > 0.78 ? gx - fbW - 18 : gx + 18, px + 174, px + pw - fbW - 8);
          const fbY = clampVal(gyAsym - 14, py + 8, py + ph - fbH - 8);
          lg.appendChild(S.el("rect", {
            x: fbX, y: fbY, width: fbW, height: fbH, rx: 9,
            fill: "rgba(255,255,255,0.96)", stroke: P.brand, "stroke-width": 1.4,
            filter: "url(#rlm-shadow)"
          }));
          S.tex(lg, {
            x: fbX + 6, y: fbY + 4, w: fbW - 12, h: 22,
            tex: `\\gamma = ${gm.toFixed(2)},\\; v_\\gamma(s_1) = ${m.v[0].toFixed(1)}`,
            fontSize: 12.6, color: P.brand, align: "center"
          });
          S.tex(lg, {
            x: fbX + 6, y: fbY + 28, w: fbW - 12, h: 22,
            tex: `v_\\gamma(s_1) - v_\\gamma(s_2) = ${m.gap12.toFixed(2)}`,
            fontSize: 12.2, color: P.teal, align: "center"
          });

          S.draggable(lg, {
            id: "ch16-b1-gamma",
            x: gx, y: gyAsym, r: 11.5,
            color: P.brand,
            pulse: !isThumb && (isFree || isDiverge || isFinite),
            ctx,
            onDrag(svgX) {
              const raw = 0.50 + clampVal((svgX - px) / pw, 0, 1) * 0.49;
              const snapped = Math.round(raw * 100) / 100;
              params.gamma = snapped;
              sim.dispGamma = snapped;
              sim.userOverride = true;
              syncDockSlider(0, snapped, snapped.toFixed(2));
            }
          });

          // 下部：扣除公共底座后的有限差分标尺 (x: 56..798, y: 642..752)
          const hpiHot = hKey === "hpi" || isFinite;
          lg.appendChild(S.el("rect", {
            x: 56, y: 642, width: 742, height: 110, rx: 12,
            fill: hpiHot ? P.tealPale : "#F8FAFC",
            stroke: hpiHot ? P.teal : "#CBD5E1", "stroke-width": hpiHot ? 1.8 : 1.2
          }));
          S.richText(lg, {
            x: 74, y: 650, w: 460, h: 24,
            text: "去底座有限标尺：$v_\\gamma(s) - \\frac{r(\\pi)}{1-\\gamma} \\xrightarrow{\\gamma\\to 1^-} h_\\pi(s)$",
            fontSize: 13.6, weight: 700, color: P.navy
          });
          mathPill(lg, S, {
            x: 782, y: 662, w: 224, h: 24, anchor: "end",
            tex: `\\Delta v_\\gamma = ${m.gap12.toFixed(3)} \\to 4.000`,
            color: P.teal, bg: P.white, fontSize: 12.2
          });

          const rx0 = 112, rx1 = 742, ry = 708;
          const rMap = val => rx0 + ((clampVal(val, -2.6, 2.6) + 2.6) / 5.2) * (rx1 - rx0);
          lg.appendChild(S.el("line", { x1: rx0, y1: ry, x2: rx1, y2: ry, stroke: P.slate, "stroke-width": 2 }));
          [-2, -1, 0, 1, 2].forEach(tv => {
            const tx = rMap(tv);
            lg.appendChild(S.el("line", { x1: tx, y1: ry - 7, x2: tx, y2: ry + 7, stroke: P.slate, "stroke-width": 1.4 }));
            S.mathLabel(lg, { x: tx, y: ry + 22, tex: fmtSigned(tv, 0), size: 11.8, color: P.muted, w: 38, h: 20 });
          });

          // 精确极限虚线标记 h_π = (-2, 0, +2) 以及当前中心化折扣值实心圆
          const rStates = [
            { idx: 1, col: P.teal,  tex: "s_2" },
            { idx: 2, col: P.gold,  tex: "s_3" },
            { idx: 0, col: P.brand, tex: "s_1" }
          ];
          // 差值双箭头连接 s_2 到 s_1
          const xS2 = rMap(m.centered[1]);
          const xS1 = rMap(m.centered[0]);
          lg.appendChild(S.el("line", {
            x1: xS2, y1: ry, x2: xS1, y2: ry, stroke: P.teal, "stroke-width": 5, opacity: 0.35
          }));
          rStates.forEach(rs => {
            const cxNow = rMap(m.centered[rs.idx]);
            const cxLim = rMap(m.hCanon[rs.idx]);
            lg.appendChild(S.el("circle", {
              cx: cxLim, cy: ry, r: 9, fill: "none", stroke: rs.col, "stroke-width": 1.5, "stroke-dasharray": "3 2"
            }));
            lg.appendChild(S.el("circle", {
              cx: cxNow, cy: ry, r: 7, fill: rs.col, stroke: P.white, "stroke-width": 2
            }));
            S.mathLabel(lg, {
              x: cxNow, y: ry - 18,
              tex: `${rs.tex}:\\,${fmtSigned(m.centered[rs.idx], 2)}`,
              size: 11.8, color: rs.col, w: 86, h: 20
            });
          });

          /* ---------- 中间轻量分隔线 ---------- */
          g.appendChild(S.el("line", {
            x1: 816, y1: 160, x2: 816, y2: 752, stroke: "#E2E8F0", "stroke-width": 1.2
          }));

          /* ---------- 右侧开放舞台：商空间平移不变性与泊松残差实时校验 ---------- */
          const rg = S.el("g", { opacity: rightOp });
          g.appendChild(rg);

          S.richText(rg, {
            x: 836, y: 156, w: 460, h: 32,
            text: "商空间平移不变性：$\\mathbb{R}^{|\\mathcal{S}|}/\\mathrm{span}\\{\\mathbf{1}\\}$",
            fontSize: 18.2, weight: 800, color: P.navy
          });
          mathPill(rg, S, {
            x: 1548, y: 172, w: 230, h: 28, anchor: "end",
            text: `当前常数平移 $c = ${fmtSigned(cShift, 1)}$`,
            color: P.gold, bg: P.goldPale, fontSize: 12.6
          });

          // 上部：三状态柱状图 + 右侧 1D 常数平移滑轨 (x: 836..1548, y: 198..506)
          const shiftHot = hKey === "shift" || isQuotient;
          rg.appendChild(S.el("rect", {
            x: 836, y: 198, width: 712, height: 308, rx: 12,
            fill: P.white, stroke: shiftHot ? P.gold : "#CBD5E1",
            "stroke-opacity": shiftHot ? 0.85 : 0.9, "stroke-width": shiftHot ? 1.8 : 1.2
          }));

          const barChartX = 900, barChartY = 232, barChartW = 408, barChartH = 236;
          const yMinB = -5.5, yMaxB = 5.5;
          const yBar = val => barChartY + barChartH - ((clampVal(val, yMinB, yMaxB) - yMinB) / (yMaxB - yMinB)) * barChartH;
          const yZero = yBar(0);
          const yRefC = yBar(cShift);

          S.richText(rg, {
            x: 856, y: 206, w: 430, h: 24,
            text: "平移等价类 $h(s) = h_\\pi(s) + c$（柱间落差恒不变）",
            fontSize: 13.4, weight: 700, color: P.navy
          });

          // 水平参考网格
          [-4, -2, 0, 2, 4].forEach(lv => {
            const yy = yBar(lv);
            rg.appendChild(S.el("line", {
              x1: barChartX, y1: yy, x2: barChartX + barChartW, y2: yy,
              stroke: lv === 0 ? P.slate : "#E2E8F0", "stroke-width": lv === 0 ? 1.6 : 1
            }));
            S.mathLabel(rg, { x: barChartX - 8, y: yy, tex: fmtSigned(lv, 0), size: 11.6, color: P.subtle, anchor: "end", w: 42, h: 20 });
          });

          // 可随 c 上下刚性滑动的水平基准面 y = c（标注置于右端空隙，零重叠）
          rg.appendChild(S.el("line", {
            x1: barChartX, y1: yRefC, x2: barChartX + barChartW, y2: yRefC,
            stroke: P.gold, "stroke-width": 2.0, "stroke-dasharray": "6 4"
          }));
          S.mathLabel(rg, {
            x: barChartX + barChartW + 4, y: yRefC,
            tex: "c", size: 12.6, color: P.gold, anchor: "start", w: 22, h: 20
          });

          // 绘制 3 根状态柱（随 c 同步上下平移）
          const barCols = [P.brand, P.teal, P.gold];
          const barTexs = ["s_1", "s_2", "s_3"];
          const slotW = barChartW / 3;
          const topYs = [];
          for (let i = 0; i < 3; i++) {
            const val = m.hShifted[i];
            const bw = slotW * 0.36;
            const bx = barChartX + i * slotW + (slotW - bw) / 2;
            const yTop = yBar(val);
            topYs.push(yTop);
            const rectY = Math.min(yTop, yZero);
            const rectH = Math.max(3, Math.abs(yTop - yZero));

            rg.appendChild(S.el("rect", {
              x: bx, y: rectY, width: bw, height: rectH, rx: 6,
              fill: barCols[i], "fill-opacity": 0.24, stroke: barCols[i], "stroke-width": 2.2
            }));
            // 顶部圆点标示精确高度
            rg.appendChild(S.el("circle", {
              cx: bx + bw / 2, cy: yTop, r: 5.5, fill: barCols[i], stroke: P.white, "stroke-width": 1.8
            }));
            const valLblY = val >= 0 ? Math.max(barChartY + 8, yTop - 16) : Math.min(barChartY + barChartH - 8, yTop + 17);
            S.mathLabel(rg, {
              x: bx + bw / 2, y: valLblY,
              tex: fmtSigned(val, 2), size: 12.2, color: barCols[i], w: 66, h: 20
            });
            S.mathLabel(rg, {
              x: bx + bw / 2, y: barChartY + barChartH + 17,
              tex: `h(${barTexs[i]})`, size: 12.8, color: P.navy, w: 58, h: 22
            });
          }

          // 刚性差值标尺：位于 s_1 与 s_2 柱间中央空隙，长度恒为 4.00
          const brkX = barChartX + slotW;
          rg.appendChild(S.el("line", {
            x1: brkX, y1: topYs[0], x2: brkX, y2: topYs[1],
            stroke: P.teal, "stroke-width": 2.6
          }));
          rg.appendChild(S.el("line", { x1: brkX - 6, y1: topYs[0], x2: brkX + 6, y2: topYs[0], stroke: P.teal, "stroke-width": 2.2 }));
          rg.appendChild(S.el("line", { x1: brkX - 6, y1: topYs[1], x2: brkX + 6, y2: topYs[1], stroke: P.teal, "stroke-width": 2.2 }));
          S.mathLabel(rg, {
            x: brkX, y: (topYs[0] + topYs[1]) / 2,
            tex: "\\Delta = 4.00", size: 11.4, color: P.teal, anchor: "middle", w: 74, h: 22,
            bg: "rgba(255,255,255,0.95)", border: P.teal, rx: 5
          });

          // 右侧 1D 商空间平移轴 span{1} 与直接可拖动 c 手柄 (x: 1352..1536)
          const trackX = 1434, trackY0 = 248, trackY1 = 466;
          const cToY = cv => trackY1 - ((clampVal(cv, -3.0, 3.0) + 3.0) / 6.0) * (trackY1 - trackY0);

          rg.appendChild(S.el("rect", {
            x: 1344, y: 214, width: 188, height: 278, rx: 10,
            fill: P.goldPale, stroke: P.gold, "stroke-opacity": 0.35, "stroke-width": 1.2
          }));
          S.richText(rg, {
            x: 1350, y: 219, w: 176, h: 24,
            text: "平移轨 $h_\\pi + c\\mathbf{1}$",
            fontSize: 12.8, weight: 800, color: P.gold, align: "center"
          });

          rg.appendChild(S.el("line", {
            x1: trackX, y1: trackY0, x2: trackX, y2: trackY1,
            stroke: P.gold, "stroke-width": 4, "stroke-linecap": "round", opacity: 0.45
          }));
          // 特殊零点刻度：c = +2 (h(s_2)=0), c = 0 (零均值), c = -2 (h(s_1)=0)
          [
            { cv: 2.0,  lbl: "h(s_2)=0", col: P.teal },
            { cv: 0.0,  lbl: "c=0",      col: P.brand },
            { cv: -2.0, lbl: "h(s_1)=0", col: P.muted }
          ].forEach(mk => {
            const yy = cToY(mk.cv);
            rg.appendChild(S.el("line", { x1: trackX - 10, y1: yy, x2: trackX + 10, y2: yy, stroke: mk.col, "stroke-width": 1.8 }));
            S.mathLabel(rg, { x: trackX + 14, y: yy, tex: mk.lbl, size: 11.2, color: mk.col, anchor: "start", w: 72, h: 20 });
          });

          const handleY = cToY(cShift);
          S.mathLabel(rg, {
            x: trackX - 16, y: handleY,
            tex: fmtSigned(cShift, 1), size: 12.2, color: P.gold, anchor: "end", w: 54, h: 22
          });

          S.draggable(rg, {
            id: "ch16-b1-shift",
            x: trackX, y: handleY, r: 12,
            color: P.gold,
            pulse: !isThumb && (isFree || isQuotient),
            ctx,
            onDrag(_svgX, svgY) {
              const frac = clampVal((trackY1 - svgY) / (trackY1 - trackY0), 0, 1);
              const raw = -3.0 + frac * 6.0;
              const snapped = Math.round(raw * 10) / 10;
              params.shift = snapped;
              sim.dispShift = snapped;
              sim.userOverride = true;
              syncDockSlider(1, snapped, fmtSigned(snapped, 1));
            }
          });

          // 下部：实时 Poisson 方程残差检验卡 (x: 836..1548, y: 522..752)
          rg.appendChild(S.el("rect", {
            x: 836, y: 522, width: 712, height: 230, rx: 12,
            fill: "#F8FAFC", stroke: "#CBD5E1", "stroke-width": 1.25
          }));
          S.richText(rg, {
            x: 856, y: 534, w: 672, h: 28,
            text: "实时泊松方程残差验算（将 $h = h_\\pi + c\\mathbf{1}$ 直接代回左端）",
            fontSize: 14.2, weight: 800, color: P.navy
          });
          S.tex(rg, {
            x: 856, y: 566, w: 672, h: 38,
            tex: `r_\\pi - r(\\pi)\\mathbf{1} + P_\\pi(h_\\pi + c\\mathbf{1}) - (h_\\pi + c\\mathbf{1}) \\equiv \\mathbf{0} \\qquad (\\text{因 } P_\\pi\\mathbf{1} = \\mathbf{1})`,
            fontSize: 14.8, color: P.brand, align: "center",
            bg: P.pale, border: P.brand, rx: 8
          });

          const statCards = [
            {
              x: 856, title: "泊松最大残差",
              valTex: `\\|e\\|_\\infty = ${m.maxRes.toFixed(3)}`,
              sub: "对任意 $c$ 严格为零", color: P.green, bg: P.greenPale
            },
            {
              x: 1086, title: "状态相对落差",
              valTex: `h(s_1) - h(s_2) = ${(m.hShifted[0] - m.hShifted[1]).toFixed(2)}`,
              sub: "贪心动作排序不变", color: P.teal, bg: P.tealPale
            },
            {
              x: 1316, title: "当前常数偏移",
              valTex: `c = ${fmtSigned(cShift, 1)}`,
              sub: "沿 $\\mathrm{span}\\{\\mathbf{1}\\}$ 滑动", color: P.gold, bg: P.goldPale
            }
          ];
          statCards.forEach(sc => {
            rg.appendChild(S.el("rect", {
              x: sc.x, y: 618, width: 214, height: 118, rx: 10,
              fill: sc.bg, stroke: sc.color, "stroke-opacity": 0.45, "stroke-width": 1.4
            }));
            S.richText(rg, {
              x: sc.x + 8, y: 626, w: 198, h: 22,
              text: sc.title, fontSize: 13.0, weight: 700, color: P.slate, align: "center"
            });
            S.tex(rg, {
              x: sc.x + 6, y: 656, w: 202, h: 34,
              tex: sc.valTex, fontSize: 15.2, color: sc.color, align: "center"
            });
            S.richText(rg, {
              x: sc.x + 8, y: 700, w: 198, h: 24,
              text: sc.sub, fontSize: 12.2, weight: 600, color: P.muted, align: "center"
            });
          });

          /* ---------- 底部联动 KaTeX 公式条 (y: 772..832) ---------- */
          S.linkedEq(g, {
            x: 56, y: 772, w: 1492, h: 60, fontSize: 16.2, ctx,
            tokens: [
              { tex: "v_\\gamma(s)", key: "vgamma", color: P.brand, bg: P.pale, w: 84 },
              { tex: "=", w: 28 },
              { tex: "\\frac{r(\\pi)}{1-\\gamma}", key: "asym", color: P.red, bg: P.redPale, w: 88 },
              { tex: "+", w: 28 },
              { tex: "h_\\pi(s)", key: "hpi", color: P.teal, bg: P.tealPale, w: 74 },
              { tex: "+\\, o(1)", w: 74 },
              { text: "·", w: 30 },
              { tex: "(I - P_\\pi)(h_\\pi + c\\mathbf{1}) = r_\\pi - r(\\pi)\\mathbf{1}", key: "shift", color: P.gold, bg: P.goldPale, w: 370 }
            ]
          });
        }
      },

      /* ====================================================================
         节拍 2（算法）：差分 TD 与相对价值迭代（RVI）锚定：消除常数漂移
         ==================================================================== */
      {
        tag: "算法",
        shortTitle: "差分 TD 与 RVI 锚定",
        title: "差分 $\\mathrm{TD}$ 与相对价值迭代（$\\mathrm{RVI}$）锚定：消除常数漂移",
        core: "无锚定迭代沿 $\\mathbf{1}$ 线性漂移；$\\mathrm{RVI}$ 钉死锚点 $h(s_0)=0$，差分 $\\mathrm{TD}$ 借 $\\bar{R}_t$ 奖励中心化同步稳住漂移",
        caption: "在四态持续服务环上实时对比三种更新：无锚定价值迭代沿常数方向线性漂移，$\\mathrm{RVI}$ 钉死选定参照状态 $s_0$ 消除漂移，差分 $\\mathrm{TD}$ 借奖励中心化与路径守恒律同步追踪 $r(\\pi)$。",
        steps: [
          {
            short: "无锚定更新沿常数方向 $+\\mathbf{1}$ 无界漂移",
            focus: "drift",
            duration: 7.0,
            caption: "先看右下角均值漂移曲线（红线）：撤去折扣 $\\gamma$ 后算子不再压缩常数方向，无锚定迭代每步叠加真实平均奖励 $r(\\pi)=2.00$，状态平均值 $\\frac{1}{4}\\sum_s u_k(s)$ 随时间线性增长而无法收敛。",
            onEnter(sim, params) {
              Object.assign(sim, createBeat2Sim(params));
              sim.stepClock = 0;
              sim.userOverride = false;
            }
          },
          {
            short: "$\\mathrm{RVI}$ 锚定钉死参照态 $h(s_0)=0$",
            focus: "rvi",
            duration: 7.0,
            caption: "引入相对价值迭代（$\\mathrm{RVI}$）：每轮更新减去参照状态的一步更新值 $(\\mathcal{T}h_k)(s_0)$，将锚点牢牢钉在 $0$。既把均值分量锁在有界区间（蓝线），又使 $(\\mathcal{T}h_k)(s_0)$ 平滑逼近真实平均率 $r(\\pi)=2.00$。",
            onEnter(sim, params) {
              sim.stepClock = 0;
              sim.userOverride = false;
              while (sim.t < 24) advanceBeat2Once(sim, params);
            }
          },
          {
            short: "差分 $\\mathrm{TD}$ 奖励中心化同步追踪 $r(\\pi)$ 与守恒界",
            focus: "dtd",
            duration: 7.2,
            caption: "撤去环境模型进入单流无模型学习：差分 $\\mathrm{TD}$ 用同一误差 $\\delta_t = R_{t+1}-\\bar{R}_t+\\hat{h}(S_{t+1})-\\hat{h}(S_t)$ 同步更新 $\\hat{h}$ 与 $\\bar{R}_t$。全局步长下满足路径守恒律 $\\bar{R}_t - \\frac{\\beta}{\\alpha}\\sum_s \\hat{h}_t(s) \\equiv 0$，自然夹住漂移。",
            onEnter(sim, params) {
              sim.stepClock = 0;
              sim.userOverride = false;
              while (sim.t < 48) advanceBeat2Once(sim, params);
            }
          },
          {
            short: "点击环上节点切换锚点 $s_0$ 并调节 $\\alpha, \\beta$",
            focus: "free",
            duration: 7.0,
            caption: "自由实验模式：直接点击左侧四态环上的任意状态切换 $\\mathrm{RVI}$ 锚点 $s_0$，或调节价值步长 $\\alpha$ 与率步长 $\\beta$，观察 $\\bar{R}_t$ 收敛速度与守恒均值如何随 $\\alpha/\\beta$ 联动。",
            onEnter(sim) {
              sim.stepClock = 0;
              sim.userOverride = true;
            }
          }
        ],
        controls: [
          {
            id: "alpha",
            type: "slider",
            label: "价值步长 $\\alpha$",
            min: 0.05, max: 0.40, step: 0.05, default: 0.20,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "beta",
            type: "slider",
            label: "率步长 $\\beta$",
            min: 0.02, max: 0.20, step: 0.02, default: 0.08,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "anchor",
            type: "toggle",
            label: "锚点 $s_0$",
            options: [
              { value: 0, label: "$s_0$" },
              { value: 1, label: "$s_1$" },
              { value: 2, label: "$s_2$" },
              { value: 3, label: "$s_3$" }
            ],
            default: 0
          },
          {
            id: "step10",
            type: "button",
            label: "推进 10 步",
            tone: "teal",
            onClick: (p, sim, h) => {
              if (sim) {
                sim.userOverride = true;
                for (let k = 0; k < 10; k++) advanceBeat2Once(sim, p);
              }
              h.rerender();
            }
          },
          {
            id: "resetFlow",
            type: "button",
            label: "重置流",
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
            sim.tokenT = Math.min(1, sim.tokenT + safeDt * 3.8);
            sim.stepAcc += safeDt;
            // 平静流速：约每 0.22 秒推进 1 步（全程约 20 秒平稳走到 90+ 步）
            const interval = 0.22;
            while (sim.stepAcc >= interval && sim.t < B2_MAX_STEPS) {
              sim.stepAcc -= interval;
              advanceBeat2Once(sim, params);
            }
          },
          onParamChange(sim, key, params) {
            if (!sim) return;
            if (key === "anchor") {
              reanchorRvi(sim, params.anchor);
              sim.userOverride = true;
            } else if (key === "alpha" || key === "beta") {
              Object.assign(sim, createBeat2Sim(params));
              for (let k = 0; k < 36; k++) advanceBeat2Once(sim, params);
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
            for (let k = 0; k < 58; k++) advanceBeat2Once(sim, params);
          }
          const stepFocus = isThumb ? "free" : (ctx.stepFocus || "free");
          const hKey = ctx.hoverKey || null;

          const anc = clampVal(Math.round(params.anchor || 0), 0, 3);
          const alpha = clampVal(params.alpha || 0.20, 0.05, 0.40);
          const beta = clampVal(params.beta || 0.08, 0.02, 0.20);
          const latest = sim.hist[sim.hist.length - 1];
          const sumDtd = sim.hDtd[0] + sim.hDtd[1] + sim.hDtd[2] + sim.hDtd[3];
          const invariant = sim.rBar - (beta / alpha) * sumDtd;

          const isDrift = stepFocus === "drift";
          const isRvi = stepFocus === "rvi";
          const isDtd = stepFocus === "dtd";

          const leftOp = isDrift ? 0.72 : 1.0;

          /* ---------- 左侧开放舞台：四态持续服务环 + 点击切换锚点 + 三法实时状态卡 ---------- */
          const lg = S.el("g", { opacity: leftOp });
          g.appendChild(lg);

          S.richText(lg, {
            x: 56, y: 156, w: 510, h: 32,
            text: "四态持续服务环（点击任一节点切换 $\\mathrm{RVI}$ 锚点）",
            fontSize: 17.8, weight: 800, color: P.navy
          });
          mathPill(lg, S, {
            x: 752, y: 172, w: 162, h: 28, anchor: "end",
            tex: `t = ${sim.t} / ${B2_MAX_STEPS}`,
            color: P.teal, bg: P.tealPale, fontSize: 12.8
          });

          // 环容器 (x: 56..752, y: 198..548)
          lg.appendChild(S.el("rect", {
            x: 56, y: 198, width: 696, height: 350, rx: 12,
            fill: "#F8FAFC", stroke: (isRvi || hKey === "rvi") ? P.brand : "#CBD5E1",
            "stroke-width": (isRvi || hKey === "rvi") ? 1.8 : 1.2
          }));
          S.richText(lg, {
            x: 70, y: 206, w: 210, h: 22,
            text: "前移 $0.75$ · 停留 $0.25$",
            fontSize: 11.8, weight: 700, color: P.muted
          });

          // 四个状态卡片位置（上、右、下、左）
          const cx0 = 404, cy0 = 373;
          const ringPos = [
            { x: cx0,       y: cy0 - 118, tex: "s_0" },
            { x: cx0 + 236, y: cy0,       tex: "s_1" },
            { x: cx0,       y: cy0 + 118, tex: "s_2" },
            { x: cx0 - 236, y: cy0,       tex: "s_3" }
          ];

          // 顺时针转移弧线 s_i -> s_{i+1}（起止点齐平节点边框）
          const arcDefs = [
            { x1: cx0 + 76, y1: cy0 - 112, qx: cx0 + 216, qy: cy0 - 102, x2: cx0 + 236, y2: cy0 - 45 },
            { x1: cx0 + 236, y1: cy0 + 45, qx: cx0 + 216, qy: cy0 + 102, x2: cx0 + 76,  y2: cy0 + 112 },
            { x1: cx0 - 76,  y1: cy0 + 112, qx: cx0 - 216, qy: cy0 + 102, x2: cx0 - 236, y2: cy0 + 45 },
            { x1: cx0 - 236, y1: cy0 - 45,  qx: cx0 - 216, qy: cy0 - 102, x2: cx0 - 76,  y2: cy0 - 112 }
          ];
          arcDefs.forEach((a, idx) => {
            const isActiveEdge = sim.prevState === idx && sim.lastNext === (idx + 1) % 4;
            lg.appendChild(S.el("path", {
              d: `M ${a.x1} ${a.y1} Q ${a.qx} ${a.qy} ${a.x2} ${a.y2}`,
              fill: "none",
              stroke: isActiveEdge ? P.teal : "#94A3B8",
              "stroke-width": isActiveEdge ? 3.2 : 2.0,
              "marker-end": isActiveEdge ? "url(#arr-teal)" : "url(#arr-muted)"
            }));
          });

          // 运动采样光点（沿当前转移边移动）
          if (sim.prevState !== sim.lastNext) {
            const a = arcDefs[sim.prevState];
            const u = S.easeInOut(sim.tokenT);
            const ptX = (1 - u) * (1 - u) * a.x1 + 2 * (1 - u) * u * a.qx + u * u * a.x2;
            const ptY = (1 - u) * (1 - u) * a.y1 + 2 * (1 - u) * u * a.qy + u * u * a.y2;
            lg.appendChild(S.el("circle", {
              cx: ptX, cy: ptY, r: 6.5, fill: P.teal, stroke: P.white, "stroke-width": 2
            }));
          }

          // 中央实时采样与守恒律枢纽卡
          const hubW = 248, hubH = 114;
          lg.appendChild(S.el("rect", {
            x: cx0 - hubW / 2, y: cy0 - hubH / 2, width: hubW, height: hubH, rx: 11,
            fill: P.white, stroke: (isDtd || hKey === "delta") ? P.teal : "#CBD5E1",
            "stroke-width": (isDtd || hKey === "delta") ? 2.0 : 1.3,
            filter: "url(#rlm-shadow)"
          }));
          S.tex(lg, {
            x: cx0 - hubW / 2 + 8, y: cy0 - hubH / 2 + 7, w: hubW - 16, h: 24,
            tex: `S_t = s_${sim.prevState} \\to s_${sim.lastNext},\\; R = ${sim.lastRew.toFixed(1)}`,
            fontSize: 12.6, color: P.navy, align: "center"
          });
          S.tex(lg, {
            x: cx0 - hubW / 2 + 8, y: cy0 - 15, w: hubW - 16, h: 28,
            tex: `\\delta_t = ${fmtSigned(sim.lastDelta, 2)}`,
            fontSize: 15.8, color: P.teal, align: "center"
          });
          S.tex(lg, {
            x: cx0 - hubW / 2 + 8, y: cy0 + 21, w: hubW - 16, h: 26,
            tex: `\\bar{R}_t - \\tfrac{\\beta}{\\alpha}\\textstyle\\sum \\hat{h} = ${invariant.toFixed(3)}`,
            fontSize: 12.2, color: P.gold, align: "center",
            bg: P.goldPale, rx: 6
          });

          // 绘制 4 个可点击状态节点卡
          const nw = 148, nh = 84;
          ringPos.forEach((rp, idx) => {
            const isAnc = idx === anc;
            const isCur = idx === sim.curState;
            const ng = S.el("g");
            ng.appendChild(S.el("rect", {
              x: rp.x - nw / 2, y: rp.y - nh / 2, width: nw, height: nh, rx: 11,
              fill: isAnc ? P.pale : (isCur ? P.tealPale : P.white),
              stroke: isAnc ? P.brand : (isCur ? P.teal : "#94A3B8"),
              "stroke-width": isAnc ? 2.8 : (isCur ? 2.4 : 1.5)
            }));
            // 顶部状态标号与单步奖励
            S.tex(ng, {
              x: rp.x - nw / 2 + 8, y: rp.y - nh / 2 + 5, w: 48, h: 24,
              tex: rp.tex, fontSize: 15.5, color: isAnc ? P.brand : P.navy, align: "left"
            });
            S.tex(ng, {
              x: rp.x - 14, y: rp.y - nh / 2 + 6, w: 80, h: 22,
              tex: `r = ${B2_REW[idx].toFixed(1)}`, fontSize: 12.2, color: P.muted, align: "right"
            });
            // RVI 读数与差分 TD 读数
            S.tex(ng, {
              x: rp.x - nw / 2 + 8, y: rp.y - 8, w: nw - 16, h: 22,
              tex: `h_{\\mathrm{RVI}} = ${fmtSigned(sim.hRvi[idx], 2)}`,
              fontSize: 12.2, color: P.brand, align: "center"
            });
            S.tex(ng, {
              x: rp.x - nw / 2 + 8, y: rp.y + 15, w: nw - 16, h: 22,
              tex: `\\hat{h}_{\\mathrm{TD}} = ${fmtSigned(sim.hDtd[idx], 2)}`,
              fontSize: 12.2, color: P.teal, align: "center"
            });
            if (isAnc) {
              mathPill(ng, S, {
                x: rp.x, y: rp.y - nh / 2 - 2, w: 88, h: 20, anchor: "middle",
                text: "锚点 $= 0$", color: P.white, bg: P.brand, fontSize: 11.0, strokeOpacity: 0
              });
            }
            S.clickable(ng, () => {
              params.anchor = idx;
              reanchorRvi(sim, idx);
              sim.userOverride = true;
              syncDockToggle(0, idx);
              if (ctx.rerender) ctx.rerender();
            });
            lg.appendChild(ng);
          });

          // 下部：三种算法实时状态对照条 (x: 56..752, y: 564..752)
          const cardsB2 = [
            {
              x: 56, title: "无锚定迭代", accent: P.red, bg: P.redPale,
              hot: isDrift,
              valTex: `\\bar{u}_t = ${fmtSigned(latest.unMean, 1)}`,
              desc: "均值沿 $+\\mathbf{1}$ 线性发散，无稳定不动点"
            },
            {
              x: 292, title: "$\\mathrm{RVI}$ 锚定", accent: P.brand, bg: P.pale,
              hot: isRvi || hKey === "rvi",
              valTex: `(\\mathcal{T}h)(s_${anc}) = ${latest.rviRate.toFixed(2)}`,
              desc: `强锁 $h(s_${anc}) \\equiv 0$，均值恒有界`
            },
            {
              x: 528, title: "差分 $\\mathrm{TD}$ 中心化", accent: P.teal, bg: P.tealPale,
              hot: isDtd || hKey === "rbar" || hKey === "delta",
              valTex: `\\bar{R}_t = ${latest.rBar.toFixed(2)}`,
              desc: `单流无模型追踪 $r(\\pi)=2.00$`
            }
          ];
          cardsB2.forEach(cd => {
            lg.appendChild(S.el("rect", {
              x: cd.x, y: 564, width: 224, height: 188, rx: 12,
              fill: cd.bg, stroke: cd.accent,
              "stroke-opacity": cd.hot ? 0.95 : 0.38, "stroke-width": cd.hot ? 2.2 : 1.3
            }));
            S.richText(lg, {
              x: cd.x + 12, y: 578, w: 200, h: 26,
              text: cd.title, fontSize: 15.2, weight: 800, color: cd.accent, align: "center"
            });
            S.tex(lg, {
              x: cd.x + 8, y: 620, w: 208, h: 42,
              tex: cd.valTex, fontSize: 17.5, color: P.navy, align: "center",
              bg: P.white, border: cd.accent, rx: 8
            });
            S.richText(lg, {
              x: cd.x + 14, y: 678, w: 196, h: 58,
              text: cd.desc, fontSize: 12.8, weight: 600, color: P.slate, align: "center", lineHeight: 1.45
            });
          });

          /* ---------- 中间轻量分隔线 ---------- */
          g.appendChild(S.el("line", {
            x1: 770, y1: 160, x2: 770, y2: 752, stroke: "#E2E8F0", "stroke-width": 1.2
          }));

          /* ---------- 右侧开放舞台：双同步实时追踪曲线（上：率估计；下：常数漂移） ---------- */
          S.richText(g, {
            x: 788, y: 156, w: 460, h: 32,
            text: "双同步实时追踪：率收敛与常数漂移抑制",
            fontSize: 18.0, weight: 800, color: P.navy
          });
          mathPill(g, S, {
            x: 1548, y: 172, w: 226, h: 28, anchor: "end",
            tex: `\\text{真实平均率 } r(\\pi) = ${B2_TRUE_RATE.toFixed(2)}`,
            color: P.gold, bg: P.goldPale, fontSize: 12.6
          });

          // 上图：平均奖励率估计 R_bar_t 与 RVI 锚点增量 -> r(π) (y: 198..466)
          const topPlotOp = isDrift ? 0.50 : 1.0;
          const tg = S.el("g", { opacity: topPlotOp });
          g.appendChild(tg);
          const rbarHot = hKey === "rbar" || isDtd || isRvi;

          tg.appendChild(S.el("rect", {
            x: 788, y: 198, width: 760, height: 268, rx: 12,
            fill: P.white, stroke: rbarHot ? P.teal : "#CBD5E1",
            "stroke-opacity": rbarHot ? 0.80 : 0.9, "stroke-width": rbarHot ? 1.8 : 1.2
          }));
          S.richText(tg, {
            x: 806, y: 207, w: 440, h: 24,
            text: "平均奖励率追踪：$\\bar{R}_t$（差分 $\\mathrm{TD}$）与 $(\\mathcal{T}h_k)(s_0)$（$\\mathrm{RVI}$）",
            fontSize: 13.6, weight: 700, color: P.navy
          });

          const p1x = 854, p1y = 242, p1w = 664, p1h = 180;
          const sxT = tv => p1x + (clampVal(tv, 0, B2_MAX_STEPS) / B2_MAX_STEPS) * p1w;
          const syR = rv => p1y + p1h - (clampVal(rv, 0, 3.0) / 3.0) * p1h;

          [0, 1.0, 2.0, 3.0].forEach(lv => {
            const yy = syR(lv);
            tg.appendChild(S.el("line", {
              x1: p1x, y1: yy, x2: p1x + p1w, y2: yy,
              stroke: lv === 0 ? P.slate : "#E2E8F0", "stroke-width": lv === 0 ? 1.5 : 1
            }));
            S.mathLabel(tg, { x: p1x - 10, y: yy, tex: lv.toFixed(1), size: 11.6, color: P.subtle, anchor: "end", w: 38, h: 20 });
          });
          [0, 25, 50, 75, 100].forEach(lv => {
            const xx = sxT(lv);
            tg.appendChild(S.el("line", {
              x1: xx, y1: p1y, x2: xx, y2: p1y + p1h,
              stroke: lv === 0 ? P.slate : "#F1F5F9", "stroke-width": lv === 0 ? 1.5 : 1
            }));
            S.mathLabel(tg, { x: xx, y: p1y + p1h + 14, tex: String(lv), size: 11.6, color: P.subtle, w: 36, h: 20 });
          });

          // 真实平均奖励率水平虚线 r(π) = 2.00
          const yTrueR = syR(B2_TRUE_RATE);
          tg.appendChild(S.el("line", {
            x1: p1x, y1: yTrueR, x2: p1x + p1w, y2: yTrueR,
            stroke: P.gold, "stroke-width": 2.0, "stroke-dasharray": "7 5"
          }));
          S.mathLabel(tg, {
            x: p1x + p1w - 4, y: yTrueR - 13,
            tex: "r(\\pi) = 2.00", size: 12.2, color: P.gold, anchor: "end", w: 96, h: 20
          });

          const dRbar = sim.hist.map((pt, i) => `${i === 0 ? "M" : "L"} ${sxT(pt.t).toFixed(1)} ${syR(pt.rBar).toFixed(1)}`).join(" ");
          const dRviR = sim.hist.map((pt, i) => `${i === 0 ? "M" : "L"} ${sxT(pt.t).toFixed(1)} ${syR(pt.rviRate).toFixed(1)}`).join(" ");
          tg.appendChild(S.el("path", { d: dRviR, fill: "none", stroke: P.brand, "stroke-width": 2.4, "stroke-dasharray": "6 4" }));
          tg.appendChild(S.el("path", { d: dRbar, fill: "none", stroke: P.teal, "stroke-width": 3.0, "stroke-linecap": "round" }));
          tg.appendChild(S.el("circle", { cx: sxT(latest.t), cy: syR(latest.rBar), r: 4.8, fill: P.teal, stroke: P.white, "stroke-width": 1.6 }));
          tg.appendChild(S.el("circle", { cx: sxT(latest.t), cy: syR(latest.rviRate), r: 4.2, fill: P.brand, stroke: P.white, "stroke-width": 1.4 }));

          // 上图右上图例（位于 y=210 标题右侧空位）
          tg.appendChild(S.el("line", { x1: 1264, y1: 218, x2: 1288, y2: 218, stroke: P.teal, "stroke-width": 3 }));
          S.mathLabel(tg, { x: 1294, y: 218, tex: "\\bar{R}_t", size: 12.2, color: P.teal, anchor: "start", w: 46, h: 20 });
          tg.appendChild(S.el("line", { x1: 1362, y1: 218, x2: 1386, y2: 218, stroke: P.brand, "stroke-width": 2.4, "stroke-dasharray": "5 3" }));
          S.mathLabel(tg, { x: 1392, y: 218, tex: "(\\mathcal{T}h)(s_0)", size: 12.2, color: P.brand, anchor: "start", w: 94, h: 20 });

          // 下图：常数分量均值漂移对比 1/4 Σ h_k(s) (y: 484..752)
          const botPlotOp = (isRvi || isDtd) ? 0.78 : 1.0;
          const bg2 = S.el("g", { opacity: botPlotOp });
          g.appendChild(bg2);
          const driftHot = isDrift || hKey === "rvi";

          bg2.appendChild(S.el("rect", {
            x: 788, y: 484, width: 760, height: 268, rx: 12,
            fill: P.white, stroke: driftHot ? P.red : "#CBD5E1",
            "stroke-opacity": driftHot ? 0.75 : 0.9, "stroke-width": driftHot ? 1.8 : 1.2
          }));
          S.richText(bg2, {
            x: 806, y: 493, w: 360, h: 24,
            text: "常数分量均值 $\\frac{1}{4}\\sum_s h_k(s)$",
            fontSize: 13.6, weight: 700, color: P.navy
          });

          const p2x = 854, p2y = 528, p2w = 664, p2h = 166;
          const yMinM = -4, yMaxM = 52;
          const syM = mv => p2y + p2h - ((clampVal(mv, yMinM, yMaxM) - yMinM) / (yMaxM - yMinM)) * p2h;

          [0, 15, 30, 45].forEach(lv => {
            const yy = syM(lv);
            bg2.appendChild(S.el("line", {
              x1: p2x, y1: yy, x2: p2x + p2w, y2: yy,
              stroke: lv === 0 ? P.slate : "#E2E8F0", "stroke-width": lv === 0 ? 1.5 : 1
            }));
            S.mathLabel(bg2, { x: p2x - 10, y: yy, tex: String(lv), size: 11.6, color: P.subtle, anchor: "end", w: 38, h: 20 });
          });
          [0, 25, 50, 75, 100].forEach(lv => {
            const xx = sxT(lv);
            bg2.appendChild(S.el("line", {
              x1: xx, y1: p2y, x2: xx, y2: p2y + p2h,
              stroke: lv === 0 ? P.slate : "#F1F5F9", "stroke-width": lv === 0 ? 1.5 : 1
            }));
            S.mathLabel(bg2, { x: xx, y: p2y + p2h + 13, tex: String(lv), size: 11.6, color: P.subtle, w: 36, h: 20 });
          });

          // 有界安全带高亮 [-3, +4]
          bg2.appendChild(S.el("rect", {
            x: p2x, y: syM(4.0), width: p2w, height: Math.max(4, syM(-3.0) - syM(4.0)),
            fill: P.tealLight, "fill-opacity": 0.12
          }));

          const dUnM  = sim.hist.map((pt, i) => `${i === 0 ? "M" : "L"} ${sxT(pt.t).toFixed(1)} ${syM(pt.unMean).toFixed(1)}`).join(" ");
          const dRviM = sim.hist.map((pt, i) => `${i === 0 ? "M" : "L"} ${sxT(pt.t).toFixed(1)} ${syM(pt.rviMean).toFixed(1)}`).join(" ");
          const dDtdM = sim.hist.map((pt, i) => `${i === 0 ? "M" : "L"} ${sxT(pt.t).toFixed(1)} ${syM(pt.dtdMean).toFixed(1)}`).join(" ");

          bg2.appendChild(S.el("path", { d: dUnM,  fill: "none", stroke: P.red,   "stroke-width": 3.0 }));
          bg2.appendChild(S.el("path", { d: dRviM, fill: "none", stroke: P.brand, "stroke-width": 2.6 }));
          bg2.appendChild(S.el("path", { d: dDtdM, fill: "none", stroke: P.teal,  "stroke-width": 2.6, "stroke-dasharray": "6 4" }));

          bg2.appendChild(S.el("circle", { cx: sxT(latest.t), cy: syM(latest.unMean),  r: 4.5, fill: P.red,   stroke: P.white, "stroke-width": 1.6 }));
          bg2.appendChild(S.el("circle", { cx: sxT(latest.t), cy: syM(latest.rviMean), r: 4.2, fill: P.brand, stroke: P.white, "stroke-width": 1.5 }));
          bg2.appendChild(S.el("circle", { cx: sxT(latest.t), cy: syM(latest.dtdMean), r: 4.2, fill: P.teal,  stroke: P.white, "stroke-width": 1.5 }));

          // 下图顶部图例
          const l2 = [
            { x: 1196, col: P.red,   dash: false, txt: "无锚定" },
            { x: 1308, col: P.brand, dash: false, txt: "$\\mathrm{RVI}$" },
            { x: 1404, col: P.teal,  dash: true,  txt: "差分 $\\mathrm{TD}$" }
          ];
          l2.forEach(item => {
            bg2.appendChild(S.el("line", {
              x1: item.x, y1: 504, x2: item.x + 22, y2: 504,
              stroke: item.col, "stroke-width": 2.8, "stroke-dasharray": item.dash ? "5 3" : undefined
            }));
            S.richText(bg2, {
              x: item.x + 26, y: 494, w: 84, h: 22,
              text: item.txt, fontSize: 12.0, weight: 700, color: item.col
            });
          });

          S.richText(bg2, {
            x: p2x + p2w / 2 - 120, y: 726, w: 240, h: 20,
            text: "流式交互时间步 $t$", fontSize: 12.6, weight: 700, color: P.slate, align: "center"
          });

          /* ---------- 底部联动 KaTeX 公式条 (y: 772..832) ---------- */
          S.linkedEq(g, {
            x: 56, y: 772, w: 1492, h: 60, fontSize: 15.8, ctx,
            tokens: [
              { tex: "h_{k+1}(s) = (\\mathcal{T}h_k)(s) - (\\mathcal{T}h_k)(s_0)", key: "rvi", color: P.brand, bg: P.pale, w: 356 },
              { text: "·", w: 26 },
              { tex: "\\delta_t = R_{t+1} - \\bar{R}_t + \\hat{h}(S_{t+1}) - \\hat{h}(S_t)", key: "delta", color: P.teal, bg: P.tealPale, w: 368 },
              { text: "·", w: 26 },
              { tex: "\\bar{R}_{t+1} = \\bar{R}_t + \\beta\\delta_t", key: "rbar", color: P.gold, bg: P.goldPale, w: 204 }
            ]
          });
        }
      },

      /* ====================================================================
         节拍 3（证明）：Howard 策略迭代有限步终止：词典序单调与平局保原
         ==================================================================== */
      {
        tag: "证明",
        shortTitle: "Howard 策略迭代证明",
        title: "Howard 策略迭代有限步终止：词典序单调与平局保原",
        core: "每轮非停机更新使 $(r(\\pi_k), h_{\\pi_k})$ 严格词典序递增；平局保留原动作锁住常返类并阻止有限策略集循环",
        caption: "依次观察阶段①常返态改进抬升增益 $r(\\pi)$、阶段②仅瞬态改进时同率抬升偏置 $h(s_0)$、取消平局保原导致的策略死循环反例，最后自由切换轮次 $k$ 与平局规则。",
        steps: [
          {
            short: "阶段 ①：常返态改进使增益 $r(\\pi)$ 严格增大",
            focus: "stage1",
            duration: 7.0,
            caption: "从初始策略 $\\pi_0 = (a_1, b_1, c_1)$ 出发，$r(\\pi_0)=1.00$。常返态 $s_1$ 改选 $b_2$ 产生正优势 $A_{\\pi_0}(s_1)=+4.00$，由平均奖励性能差异引理立得 $r(\\pi_1)-r(\\pi_0)=d_{\\pi_1}^\\top A_{\\pi_0}=+2.00>0$，词典序首位严格向右跃升。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              params.tie = "keep";
              params.iter = 0;
              syncDockToggle(0, 0);
              syncDockSlider(0, 0, "k = 0");
            }
          },
          {
            short: "阶段 ②：仅瞬态改进时同率且偏置 $h(s_0)$ 严格上升",
            focus: "stage2",
            duration: 7.2,
            caption: "到达 $\\pi_1 = (a_1, b_2, c_1)$ 后常返类已无严格改进，平局保留原动作锁死常返类及 $r(\\pi_2)=r(\\pi_1)=3.00$。瞬态 $s_0$ 切换至 $a_2$ 得 $A_{\\pi_1}(s_0)=+1.50$，经基本矩阵推得 $\\Delta h(s_0)=+1.50>0$，词典序次位竖直攀升。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              params.tie = "keep";
              params.iter = 1;
              syncDockToggle(0, 0);
              syncDockSlider(0, 1, "k = 1");
            }
          },
          {
            short: "反例对比：取消平局保原引发同值振荡循环",
            focus: "tiebreak",
            duration: 7.2,
            caption: "在最优策略 $\\pi_2 = (a_2, b_2, c_1)$ 处，瞬态 $s_0$ 的 $a_2$ 与 $a_3$ 给出完全相等的前瞻值 $2.50$。若取消“平局保原”规则，迭代将在等值策略 $\\pi_2 \\leftrightarrow \\pi_2'$ 之间往复切换而永不停机。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              params.tie = "flip";
              params.iter = 2;
              syncDockToggle(0, 1);
              syncDockSlider(0, 2, "k = 2");
            }
          },
          {
            short: "恢复平局保原并自由检验有限步终止",
            focus: "free",
            duration: 7.0,
            caption: "恢复“平局保原”后，二元组 $(r(\\pi_k), h_{\\pi_k})$ 每轮严格按词典序递增，有限确定策略集 $|\\Pi|=6$ 杜绝回访，必在 $k=2$ 有限步停机于最优率 $r_*=3.00$。可点击图中策略节点或切换平局规则验证。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              params.tie = "keep";
              params.iter = 2;
              syncDockToggle(0, 0);
              syncDockSlider(0, 2, "k = 2");
            }
          }
        ],
        controls: [
          {
            id: "iter",
            type: "slider",
            label: "迭代轮次 $k$",
            min: 0, max: 4, step: 1, default: 2,
            format: v => "k = " + v
          },
          {
            id: "tie",
            type: "toggle",
            label: "平局规则",
            options: [
              { value: "keep", label: "平局保原" },
              { value: "flip", label: "取消保原（循环反例）" }
            ],
            default: "keep"
          },
          {
            id: "nextIter",
            type: "button",
            label: "推进一轮",
            tone: "gold",
            onClick: (p, sim, h) => {
              p.iter = (Math.round(p.iter) + 1) % 5;
              if (sim) sim.userOverride = true;
              syncDockSlider(0, p.iter, "k = " + p.iter);
              h.rerender();
            }
          }
        ],
        sim: {
          init() {
            return {
              stepClock: 0,
              oscPhase: 0,
              userOverride: false
            };
          },
          step(sim, dt, params, stepInfo) {
            if (!sim) return;
            const safeDt = Math.min(0.06, Math.max(0.001, dt));
            const focus = (stepInfo && stepInfo.stepFocus) || "free";
            sim.stepClock += safeDt;
            sim.oscPhase = (sim.oscPhase + safeDt * 0.55) % 1;

            if (!sim.userOverride) {
              if (focus === "stage1") {
                const want = sim.stepClock < 2.8 ? 0 : 1;
                if (params.iter !== want) {
                  params.iter = want;
                  syncDockSlider(0, want, "k = " + want);
                }
              } else if (focus === "stage2") {
                const want = sim.stepClock < 2.8 ? 1 : 2;
                if (params.iter !== want) {
                  params.iter = want;
                  syncDockSlider(0, want, "k = " + want);
                }
              } else if (focus === "tiebreak") {
                const want = sim.stepClock < 2.0 ? 2 : (sim.stepClock < 4.4 ? 3 : 4);
                if (params.iter !== want) {
                  params.iter = want;
                  syncDockSlider(0, want, "k = " + want);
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
          const sim = ctx.sim || { stepClock: 4, oscPhase: 0.35, userOverride: true };
          const stepFocus = isThumb ? "free" : (ctx.stepFocus || "free");
          const hKey = ctx.hoverKey || null;

          const curK = isThumb ? 2 : clampVal(Math.round(params.iter), 0, 4);
          const keepTie = isThumb ? true : (params.tie !== "flip");
          const trace = buildHowardTrace(keepTie);
          const curRec = trace[curK];

          const isStage1 = stepFocus === "stage1";
          const isStage2 = stepFocus === "stage2";
          const isTieBreak = stepFocus === "tiebreak";

          /* ---------- 左侧开放舞台：3 态单链图 + 2D 词典序策略空间攀升阶梯 ---------- */
          S.richText(g, {
            x: 56, y: 156, w: 468, h: 32,
            text: "词典序策略空间 $(r(\\pi),\\, h_\\pi(s_0))$ 攀升阶梯",
            fontSize: 18.0, weight: 800, color: P.navy
          });
          mathPill(g, S, {
            x: 798, y: 172, w: 232, h: 28, anchor: "end",
            text: keepTie ? "平局保原 · 有限步必停" : "取消保原 · 等值策略循环",
            color: keepTie ? P.green : P.red,
            bg: keepTie ? P.greenPale : P.redPale,
            fontSize: 12.6
          });

          // 上部：3 态单链 MDP 当前策略连线示意 (x: 56..798, y: 198..344)
          g.appendChild(S.el("rect", {
            x: 56, y: 198, width: 742, height: 146, rx: 12,
            fill: "#F8FAFC", stroke: "#CBD5E1", "stroke-width": 1.2
          }));

          // 瞬态区与常返区虚线底框
          g.appendChild(S.el("rect", {
            x: 74, y: 206, width: 156, height: 130, rx: 10,
            fill: P.goldPale, stroke: P.gold, "stroke-dasharray": "5 4", "stroke-width": 1.2
          }));
          S.richText(g, { x: 80, y: 209, w: 144, h: 20, text: "瞬态类 $\\mathcal{T}=\\{s_0\\}$", fontSize: 12.0, weight: 700, color: P.gold, align: "center" });

          g.appendChild(S.el("rect", {
            x: 342, y: 206, width: 438, height: 130, rx: 10,
            fill: P.white, stroke: P.teal, "stroke-dasharray": "6 4", "stroke-width": 1.3
          }));
          S.richText(g, { x: 356, y: 209, w: 410, h: 20, text: "常返类 $\\mathcal{R}=\\{s_1, s_2\\}$（共享常返锚点 $h(s_2)=0$）", fontSize: 12.0, weight: 700, color: P.teal, align: "center" });

          const m0 = { x: 152, y: 282 };
          const m1 = { x: 438, y: 278 };
          const m2 = { x: 694, y: 278 };

          // s0 -> s1 (a2), s0 -> s2 (a1), 以及混合动作 a3
          const isA1 = curRec.aKey === "a1";
          const isA2 = curRec.aKey === "a2";
          const isA3 = curRec.aKey === "a3";
          const isB2 = curRec.bKey === "b2";

          // a2: s0 -> s1
          S.arrow(g, {
            x1: m0.x + 36, y1: m0.y - 6, x2: m1.x - 40, y2: m1.y - 4,
            color: isA2 ? P.gold : (isA3 ? P.red : "#CBD5E1"),
            width: (isA2 || isA3) ? 3.0 : 1.5,
            dashed: isA3,
            marker: isA2 ? "arr-gold" : (isA3 ? "arr-red" : "arr-muted")
          });
          S.mathLabel(g, {
            x: 294, y: 256,
            tex: isA3 ? "a_3:\\,0.8\\to s_1\\,(r=1.7)" : "a_2:\\,r=1.5",
            size: 11.6, color: isA2 ? P.gold : (isA3 ? P.red : P.subtle), w: 140, h: 20
          });

          // a1: s0 -> s2 下方弧线（安全绕过 s_1 底部）
          g.appendChild(S.el("path", {
            d: `M ${m0.x + 34} ${m0.y + 16} Q 424 352 ${m2.x - 38} ${m2.y + 18}`,
            fill: "none",
            stroke: isA1 ? P.slate : (isA3 ? P.red : "#CBD5E1"),
            "stroke-width": isA1 ? 2.6 : (isA3 ? 1.8 : 1.2),
            "stroke-dasharray": isA3 ? "5 4" : undefined,
            "marker-end": isA1 ? "url(#arr-ink)" : (isA3 ? "url(#arr-red)" : "url(#arr-muted)")
          }));
          S.mathLabel(g, {
            x: 294, y: 326,
            tex: isA3 ? "0.2\\to s_2" : "a_1:\\,r=1.0",
            size: 11.4, color: isA1 ? P.slate : (isA3 ? P.red : P.subtle), w: 86, h: 20
          });

          // 常返环 s1 <-> s2（上下弧线与文字零重叠）
          g.appendChild(S.el("path", {
            d: `M ${m1.x + 36} ${m1.y - 12} Q 566 246 ${m2.x - 36} ${m2.y - 12}`,
            fill: "none", stroke: isB2 ? P.brand : P.slate, "stroke-width": 2.8,
            "marker-end": isB2 ? "url(#arr-brand)" : "url(#arr-ink)"
          }));
          S.mathLabel(g, {
            x: 566, y: 239,
            tex: isB2 ? "b_2:\\,r=4.0" : "b_1:\\,r=0.0",
            size: 12.0, color: isB2 ? P.brand : P.slate, w: 94, h: 18
          });
          g.appendChild(S.el("path", {
            d: `M ${m2.x - 36} ${m2.y + 12} Q 566 310 ${m1.x + 36} ${m1.y + 12}`,
            fill: "none", stroke: P.teal, "stroke-width": 2.4, "marker-end": "url(#arr-teal)"
          }));
          S.mathLabel(g, { x: 566, y: 319, tex: "c_1:\\,r=2.0", size: 11.8, color: P.teal, w: 86, h: 18 });

          // 3 个状态圆节点
          [
            { pt: m0, tex: "s_0", hVal: curRec.h[0], col: P.gold,  bg: P.white },
            { pt: m1, tex: "s_1", hVal: curRec.h[1], col: P.brand, bg: P.pale },
            { pt: m2, tex: "s_2", hVal: curRec.h[2], col: P.teal,  bg: P.tealPale }
          ].forEach(sn => {
            g.appendChild(S.el("circle", {
              cx: sn.pt.x, cy: sn.pt.y, r: 34, fill: sn.bg, stroke: sn.col, "stroke-width": 2.4
            }));
            S.tex(g, { x: sn.pt.x - 28, y: sn.pt.y - 26, w: 56, h: 22, tex: sn.tex, fontSize: 15.2, color: sn.col });
            S.tex(g, {
              x: sn.pt.x - 30, y: sn.pt.y + 2, w: 60, h: 22,
              tex: fmtSigned(sn.hVal, 1), fontSize: 12.0, color: P.navy
            });
          });

          // 下部：2D 词典序策略空间平面 (r(π), h_π(s_0)) (x: 56..798, y: 358..752)
          const lexHot = hKey === "lex" || isStage1 || isStage2 || isTieBreak;
          g.appendChild(S.el("rect", {
            x: 56, y: 358, width: 742, height: 394, rx: 12,
            fill: P.white, stroke: lexHot ? (keepTie ? P.brand : P.red) : "#CBD5E1",
            "stroke-opacity": lexHot ? 0.80 : 0.9, "stroke-width": lexHot ? 1.8 : 1.2
          }));

          const lx = 132, ly = 398, lw = 626, lh = 294;
          const sxR = rVal => lx + ((clampVal(rVal, 0.4, 3.6) - 0.4) / 3.2) * lw;
          const syH = hVal => ly + lh - ((clampVal(hVal, -2.5, 0.6) + 2.5) / 3.1) * lh;

          S.richText(g, {
            x: 74, y: 366, w: 410, h: 24,
            text: "全部 $6$ 个确定性策略在 $(r(\\pi),\\, h_\\pi(s_0))$ 平面的分布",
            fontSize: 13.5, weight: 700, color: P.navy
          });
          S.richText(g, {
            x: lx + lw / 2 - 130, y: 724, w: 260, h: 22,
            text: "长期平均奖励率（增益）$r(\\pi)$",
            fontSize: 13.0, weight: 700, color: P.slate, align: "center"
          });
          S.mathLabel(g, { x: 96, y: 408, tex: "h_\\pi(s_0)", size: 12.6, color: P.slate, w: 68, h: 22 });

          // 两条增益纵带（次优 r=1.0 与最优 r*=3.0）
          g.appendChild(S.el("rect", { x: sxR(1.0) - 52, y: ly, width: 104, height: lh, rx: 8, fill: "#F1F5F9", opacity: 0.72 }));
          g.appendChild(S.el("rect", { x: sxR(3.0) - 66, y: ly, width: 132, height: lh, rx: 8, fill: P.tealPale, opacity: 0.68 }));
          S.mathLabel(g, { x: sxR(1.0), y: ly + 15, tex: "r = 1.0\\;\\text{（次优列）}", size: 11.8, color: P.muted, w: 112, h: 20 });
          S.mathLabel(g, { x: sxR(3.0), y: ly + 15, tex: "r_* = 3.0\\;\\text{（最优列）}", size: 11.8, color: P.teal, w: 120, h: 20 });

          // 网格与坐标轴
          [-2.0, -1.0, 0.0].forEach(lv => {
            const yy = syH(lv);
            g.appendChild(S.el("line", { x1: lx, y1: yy, x2: lx + lw, y2: yy, stroke: lv === 0 ? "#CBD5E1" : "#E2E8F0", "stroke-width": 1 }));
            S.mathLabel(g, { x: lx - 10, y: yy, tex: fmtSigned(lv, 1), size: 11.8, color: P.subtle, anchor: "end", w: 46, h: 20 });
          });
          [1.0, 2.0, 3.0].forEach(lv => {
            const xx = sxR(lv);
            g.appendChild(S.el("line", { x1: xx, y1: ly, x2: xx, y2: ly + lh, stroke: "#E2E8F0", "stroke-width": 1, "stroke-dasharray": "4 4" }));
            S.mathLabel(g, { x: xx, y: ly + lh + 16, tex: lv.toFixed(1), size: 12.0, color: P.subtle, w: 42, h: 20 });
          });
          g.appendChild(S.el("line", { x1: lx, y1: ly, x2: lx, y2: ly + lh, stroke: P.slate, "stroke-width": 1.6 }));
          g.appendChild(S.el("line", { x1: lx, y1: ly + lh, x2: lx + lw, y2: ly + lh, stroke: P.slate, "stroke-width": 1.6 }));

          // 绘制 2 个未被访问的次优策略灰点（微小水平错位以防与 π_0 圆点贴碰）
          B3_ALL_POLICIES.filter(po => po.role === "other").forEach((po, oi) => {
            const pxP = sxR(po.gain) + (oi === 0 ? -18 : -28);
            const pyP = syH(po.h[0]);
            g.appendChild(S.el("circle", { cx: pxP, cy: pyP, r: 5.5, fill: "#CBD5E1", stroke: P.white, "stroke-width": 1.5 }));
          });

          // 关键路径三点坐标：π_0 (1.0, 0.0), π_1 (3.0, -2.0), π_2 (3.0, -0.5)
          const p0 = { x: sxR(1.0), y: syH(0.0) };
          const p1 = { x: sxR(3.0), y: syH(-2.0) };
          const p2 = { x: sxR(3.0), y: syH(-0.5) };

          // 阶段 ① 箭头：π_0 -> π_1（增益严格向右跃升 Δr = +2.0）
          const showS1 = curK >= 1;
          const s1Col = (isStage1 || hKey === "pdl") ? P.brand : (showS1 ? P.brand : "#CBD5E1");
          S.arrow(g, {
            x1: p0.x + 14, y1: p0.y + 8, x2: p1.x - 16, y2: p1.y - 8,
            color: s1Col, width: showS1 ? 3.4 : 1.6,
            dashed: !showS1, marker: showS1 ? "arr-brand" : "arr-muted"
          });
          if (showS1) {
            mathPill(g, S, {
              x: (p0.x + p1.x) / 2 - 6, y: (p0.y + p1.y) / 2 - 22, w: 186, h: 26, anchor: "middle",
              text: "阶段 ①：$\\Delta r = +2.0 > 0$",
              color: P.brand, bg: P.pale, fontSize: 12.0
            });
          }

          // 阶段 ② 箭头：π_1 -> π_2（同率下竖直向上跃升 Δh(s_0) = +1.5）
          const showS2 = curK >= 2;
          const s2Col = (isStage2 || hKey === "trans") ? P.gold : (showS2 ? P.gold : "#CBD5E1");
          S.arrow(g, {
            x1: p1.x, y1: p1.y - 16, x2: p2.x, y2: p2.y + 18,
            color: s2Col, width: showS2 ? 3.4 : 1.6,
            dashed: !showS2, marker: showS2 ? "arr-gold" : "arr-muted"
          });
          if (showS2) {
            mathPill(g, S, {
              x: p1.x - 18, y: (p1.y + p2.y) / 2, w: 182, h: 26, anchor: "end",
              text: "阶段 ②：$\\Delta h(s_0) = +1.5$",
              color: P.gold, bg: P.goldPale, fontSize: 12.0
            });
          }

          // 若取消平局保原且 k >= 2：在 π_2 与 π_2' 之间绘制红色往复死循环弧
          if (!keepTie && curK >= 2) {
            const p2Tie = { x: p2.x + 76, y: p2.y };
            g.appendChild(S.el("path", {
              d: `M ${p2.x + 12} ${p2.y - 10} Q ${p2.x + 38} ${p2.y - 38} ${p2Tie.x - 12} ${p2Tie.y - 10}`,
              fill: "none", stroke: P.red, "stroke-width": 2.6, "marker-end": "url(#arr-red)"
            }));
            g.appendChild(S.el("path", {
              d: `M ${p2Tie.x - 12} ${p2Tie.y + 10} Q ${p2.x + 38} ${p2.y + 38} ${p2.x + 12} ${p2.y + 10}`,
              fill: "none", stroke: P.red, "stroke-width": 2.6, "marker-end": "url(#arr-red)"
            }));
            // 往复振荡光点
            const uOsc = sim.oscPhase;
            const onTop = uOsc < 0.5;
            const u2 = onTop ? uOsc * 2 : (uOsc - 0.5) * 2;
            const oxA = onTop ? p2.x + 12 : p2Tie.x - 12;
            const oyA = onTop ? p2.y - 10 : p2Tie.y + 10;
            const oqx = p2.x + 38;
            const oqy = onTop ? p2.y - 38 : p2.y + 38;
            const oxB = onTop ? p2Tie.x - 12 : p2.x + 12;
            const oyB = onTop ? p2Tie.y - 10 : p2.y + 10;
            const bxO = (1 - u2) * (1 - u2) * oxA + 2 * (1 - u2) * u2 * oqx + u2 * u2 * oxB;
            const byO = (1 - u2) * (1 - u2) * oyA + 2 * (1 - u2) * u2 * oqy + u2 * u2 * oyB;
            g.appendChild(S.el("circle", { cx: bxO, cy: byO, r: 5.5, fill: P.red, stroke: P.white, "stroke-width": 1.8 }));

            // 并排绘制平局策略 π_2'
            const isOdd = curK % 2 === 1;
            g.appendChild(S.el("circle", {
              cx: p2Tie.x, cy: p2Tie.y, r: isOdd ? 13 : 10,
              fill: P.redPale, stroke: P.red, "stroke-width": isOdd ? 3.0 : 2.0
            }));
            S.mathLabel(g, { x: p2Tie.x, y: p2Tie.y - 24, tex: "\\pi_2'", size: 13.0, color: P.red, w: 48, h: 20 });
            mathPill(g, S, {
              x: p2.x + 38, y: p2.y + 46, w: 170, h: 24, anchor: "middle",
              text: "等值循环 $\\pi_2 \\leftrightarrow \\pi_2'$",
              color: P.red, bg: P.redPale, fontSize: 11.6
            });
          } else if (keepTie && curK >= 2) {
            // 平局保原：在 π_2 上绘制绿色停机光环
            g.appendChild(S.el("circle", {
              cx: p2.x, cy: p2.y, r: 22, fill: "none", stroke: P.green, "stroke-width": 2.2, "stroke-dasharray": "5 3"
            }));
            mathPill(g, S, {
              x: p2.x, y: p2.y - 42, w: 164, h: 24, anchor: "middle",
              text: "停机：$\\pi_3 = \\pi_2 = \\pi^*$",
              color: P.green, bg: P.greenPale, fontSize: 11.8
            });
          }

          // 绘制可点击的 3 个主路径节点（π_0, π_1, π_2）
          const pathNodes = [
            { k: 0, pt: p0, tex: "\\pi_0\\,(1.0,\\,0.0)", col: P.slate, bg: "#F1F5F9", lx: p0.x, ly: p0.y - 26, anchor: "middle" },
            { k: 1, pt: p1, tex: "\\pi_1\\,(3.0,\\,-2.0)", col: P.brand, bg: P.pale, lx: p1.x, ly: p1.y + 26, anchor: "middle" },
            { k: 2, pt: p2, tex: "\\pi_2\\,(3.0,\\,-0.5)", col: keepTie ? P.teal : P.red, bg: keepTie ? P.tealPale : P.redPale, lx: p2.x - 18, ly: p2.y - 10, anchor: "end" }
          ];
          pathNodes.forEach(pn => {
            const isNow = (curK === pn.k) || (pn.k === 2 && curK >= 2 && (keepTie || curK % 2 === 0));
            const visited = curK >= pn.k;
            const ng = S.el("g", { opacity: visited ? 1 : 0.45 });
            ng.appendChild(S.el("circle", {
              cx: pn.pt.x, cy: pn.pt.y, r: isNow ? 13 : 10,
              fill: isNow ? pn.col : pn.bg, stroke: pn.col, "stroke-width": isNow ? 3 : 2.2
            }));
            if (isNow) {
              ng.appendChild(S.el("circle", { cx: pn.pt.x, cy: pn.pt.y, r: 4.2, fill: P.white }));
            }
            S.mathLabel(ng, {
              x: pn.lx, y: pn.ly, tex: pn.tex,
              size: 12.2, color: pn.col, anchor: pn.anchor, w: 136, h: 22
            });
            S.clickable(ng, () => {
              params.iter = pn.k;
              sim.userOverride = true;
              syncDockSlider(0, pn.k, "k = " + pn.k);
              if (ctx.rerender) ctx.rerender();
            });
            g.appendChild(ng);
          });

          /* ---------- 中间轻量分隔线 ---------- */
          g.appendChild(S.el("line", {
            x1: 816, y1: 160, x2: 816, y2: 752, stroke: "#E2E8F0", "stroke-width": 1.2
          }));

          /* ---------- 右侧开放舞台：精确 Poisson 验算表 + 望远镜/基本矩阵证明卡 ---------- */
          S.richText(g, {
            x: 836, y: 156, w: 460, h: 32,
            text: "精确 $\\mathrm{Poisson}$ 方程验算表与单调性证明",
            fontSize: 18.0, weight: 800, color: P.navy
          });
          mathPill(g, S, {
            x: 1548, y: 172, w: 150, h: 28, anchor: "end",
            tex: `\\text{当前轮次 } k = ${curK}`,
            color: P.brand, bg: P.pale, fontSize: 12.6
          });

          // 上部：精确迭代演进表 (x: 836..1548, y: 198..476)
          g.appendChild(S.el("rect", {
            x: 836, y: 198, width: 712, height: 278, rx: 12,
            fill: P.white, stroke: "#CBD5E1", "stroke-width": 1.3
          }));

          // 表头行
          g.appendChild(S.el("rect", { x: 837, y: 199, width: 710, height: 38, rx: 11, fill: "#F1F5F9" }));
          const cols = [
            { x: 846, w: 54,  txt: "$k$" },
            { x: 904, w: 146, txt: "策略 $\\pi_k$" },
            { x: 1054, w: 92, txt: "$r(\\pi_k)$" },
            { x: 1150, w: 224, txt: "$h_{\\pi_k}(s_0, s_1, s_2)$" },
            { x: 1378, w: 162, txt: "词典序状态" }
          ];
          cols.forEach(c => {
            S.richText(g, { x: c.x, y: 207, w: c.w, h: 24, text: c.txt, fontSize: 13.0, weight: 800, color: P.navy, align: "center" });
          });

          // 渲染 k = 0..4 五行（点击任意行可跳转到该轮次）
          trace.forEach((row, idx) => {
            const ry = 242 + idx * 45;
            const isNow = idx === curK;
            const isPast = idx < curK;
            const rowBg = isNow
              ? (row.status === "cycle" ? P.redPale : (row.status === "halt" ? P.greenPale : P.pale))
              : (idx % 2 === 1 ? "#F8FAFC" : P.white);
            const rowStroke = isNow
              ? (row.status === "cycle" ? P.red : (row.status === "halt" ? P.green : P.brand))
              : "none";

            const rgRow = S.el("g", { opacity: idx <= curK ? 1 : 0.42 });
            rgRow.appendChild(S.el("rect", {
              x: 844, y: ry, width: 696, height: 40, rx: 8,
              fill: rowBg, stroke: rowStroke, "stroke-width": isNow ? 1.8 : 0
            }));
            S.tex(rgRow, { x: 846, y: ry + 7, w: 54, h: 26, tex: `k=${row.k}`, fontSize: 13.0, color: isNow ? P.navy : P.muted });
            S.tex(rgRow, { x: 904, y: ry + 7, w: 146, h: 26, tex: row.nameTex, fontSize: 13.2, color: P.navy });
            S.tex(rgRow, {
              x: 1054, y: ry + 7, w: 92, h: 26,
              tex: row.gain.toFixed(2), fontSize: 14.0,
              color: row.status === "gain" ? P.brand : P.navy
            });
            S.tex(rgRow, {
              x: 1150, y: ry + 7, w: 224, h: 26,
              tex: `(${fmtSigned(row.h[0], 1)},\\; ${fmtSigned(row.h[1], 1)},\\; 0.0)`,
              fontSize: 13.0, color: row.status === "bias" ? P.gold : P.slate
            });

            const bCol = row.status === "gain" ? P.brand
              : row.status === "bias" ? P.gold
              : row.status === "halt" ? P.green
              : row.status === "cycle" ? P.red : P.slate;
            const bBg = row.status === "gain" ? P.pale
              : row.status === "bias" ? P.goldPale
              : row.status === "halt" ? P.greenPale
              : row.status === "cycle" ? P.redPale : "#F1F5F9";
            mathPill(rgRow, S, {
              x: 1459, y: ry + 20, w: 150, h: 26, anchor: "middle",
              tex: row.badgeTex, color: bCol, bg: bBg, fontSize: 11.8
            });

            S.clickable(rgRow, () => {
              params.iter = idx;
              sim.userOverride = true;
              syncDockSlider(0, idx, "k = " + idx);
              if (ctx.rerender) ctx.rerender();
            });
            g.appendChild(rgRow);
          });

          // 下部：Poisson 望远镜求和与两阶段严格单调证明卡 (x: 836..1548, y: 492..752)
          g.appendChild(S.el("rect", {
            x: 836, y: 492, width: 712, height: 260, rx: 12,
            fill: "#F8FAFC", stroke: "#CBD5E1", "stroke-width": 1.25
          }));

          const proofStages = [
            {
              y: 504, h: 74, col: P.brand, bg: P.pale,
              hot: isStage1 || hKey === "pdl" || curK === 1,
              title: "阶段 ① · 常返态改进（性能差异引理）",
              eqTex: "r(\\pi_1) - r(\\pi_0) = d_{\\pi_1}^\\top A_{\\pi_0} = 0.5 \\times (+4.0) = +2.0 > 0"
            },
            {
              y: 586, h: 76, col: P.gold, bg: P.goldPale,
              hot: isStage2 || hKey === "trans" || (curK === 2 && keepTie),
              title: "阶段 ② · 仅瞬态改进（平局保原锁常返 + 基本矩阵 $N_{\\mathcal{T}} \\ge 0$）",
              eqTex: "A_{\\pi_1,\\mathcal{R}} = \\mathbf{0} \\Rightarrow \\Delta h_{\\mathcal{R}} = \\mathbf{0},\\quad \\Delta h_{\\mathcal{T}} = N_{\\mathcal{T}} A_{\\pi_1,\\mathcal{T}} = +1.5 > 0"
            },
            {
              y: 670, h: 72, col: keepTie ? P.green : P.red, bg: keepTie ? P.greenPale : P.redPale,
              hot: isTieBreak || (!keepTie && curK >= 2) || (keepTie && curK >= 2),
              title: keepTie
                ? "有限步终止 · $|\\Pi| = 6 < \\infty$ 且词典序严增禁止回访"
                : "反例警示 · 取消平局保原在 $s_0$（$Q(a_2)=Q(a_3)=2.5$）触发死循环",
              eqTex: keepTie
                ? "(r(\\pi_2), h_{\\pi_2}) \\succ_{\\mathrm{lex}} (r(\\pi_1), h_{\\pi_1}) \\succ_{\\mathrm{lex}} (r(\\pi_0), h_{\\pi_0}) \\Rightarrow r(\\pi^*) = r_* = 3.0"
                : "\\pi_2 \\to \\pi_2' \\to \\pi_2 \\cdots\\; \\text{同率同偏置往复切换，破坏词典序终止}"
            }
          ];

          proofStages.forEach(ps => {
            g.appendChild(S.el("rect", {
              x: 852, y: ps.y, width: 680, height: ps.h, rx: 10,
              fill: ps.hot ? ps.bg : P.white,
              stroke: ps.col, "stroke-opacity": ps.hot ? 0.90 : 0.30,
              "stroke-width": ps.hot ? 2.0 : 1.1
            }));
            S.richText(g, {
              x: 868, y: ps.y + 7, w: 648, h: 24,
              text: ps.title, fontSize: 13.0, weight: 800, color: ps.col
            });
            S.tex(g, {
              x: 866, y: ps.y + 33, w: 652, h: 32,
              tex: ps.eqTex, fontSize: 13.6, color: P.navy, align: "left"
            });
          });

          /* ---------- 底部联动 KaTeX 公式条 (y: 772..832) ---------- */
          S.linkedEq(g, {
            x: 56, y: 772, w: 1492, h: 60, fontSize: 15.8, ctx,
            tokens: [
              { tex: "(r(\\pi_{k+1}),\\, h_{\\pi_{k+1}}) \\succ_{\\mathrm{lex}} (r(\\pi_k),\\, h_{\\pi_k})", key: "lex", color: P.navy, bg: "#F1F5F9", w: 368 },
              { text: "·", w: 28 },
              { tex: "r(\\pi') - r(\\pi) = d_{\\pi'}^\\top A_\\pi", key: "pdl", color: P.brand, bg: P.pale, w: 238 },
              { text: "·", w: 28 },
              { tex: "\\Delta h_{\\mathcal{T}} = N_{\\mathcal{T}} A_{\\pi,\\mathcal{T}} \\ge \\mathbf{0}", key: "trans", color: P.gold, bg: P.goldPale, w: 248 }
            ]
          });
        }
      },

      /* ====================================================================
         节拍 4（自测）：第 16 章随堂数学自测（完整离线 KaTeX 排版）
         ==================================================================== */
      {
        tag: "自测",
        shortTitle: "随堂数学自测",
        title: "第 16 章随堂数学自测：商空间、锚定机制与词典序终止",
        core: "检验商空间平移不变性、差分 $\\mathrm{TD}$ 路径守恒律、$\\mathrm{Howard}$ 平局保原与平均奖励率精确计算",
        caption: "完成本组 $3$ 道随堂数学自测题，巩固商空间差分价值、$\\mathrm{Howard}$ 平局保原机制与按原始步计时的长期平均奖励率计算。",
        duration: 4,
        render(g, progress, params, S) {
          const P = S.P;
          const cols = [
            {
              x: 56, title: "一、平均奖励率与商空间差分价值", accent: P.brand, bg: P.pale,
              lines: [
                "$\\mathrm{Laurent}$ 展开：$v_\\gamma(s) = \\frac{r(\\pi)}{1-\\gamma} + h_\\pi(s) + o(1)$",
                "泊松方程：$(I - P_\\pi) h_\\pi + r(\\pi)\\mathbf{1} = r_\\pi$",
                "因 $(I - P_\\pi)\\mathbf{1} = \\mathbf{0}$，任意平移 $h_\\pi + c\\mathbf{1}$ 仍为精确解"
              ]
            },
            {
              x: 558, title: "二、$\\mathrm{RVI}$ 锚定与差分 $\\mathrm{TD}$", accent: P.teal, bg: P.tealPale,
              lines: [
                "$\\mathrm{RVI}$ 锚定：$h_{k+1}(s) = (\\mathcal{T}h_k)(s) - (\\mathcal{T}h_k)(s_0)$ 钉死零点",
                "差分 $\\mathrm{TD}$：$\\delta_t = R_{t+1} - \\bar{R}_t + \\hat{h}(S_{t+1}) - \\hat{h}(S_t)$",
                "路径守恒律：$\\bar{R}_t - \\frac{\\beta}{\\alpha}\\mathbf{1}^\\top\\hat{h}_t \\equiv \\text{常数}$，抑制常数漂移"
              ]
            },
            {
              x: 1060, title: "三、$\\mathrm{Howard}$ 策略迭代有限终止", accent: P.gold, bg: P.goldPale,
              lines: [
                "阶段 ①：常返态改进借 $r(\\pi') - r(\\pi) = d_{\\pi'}^\\top A_\\pi > 0$ 抬升增益",
                "阶段 ②：仅瞬态改进借平局保原与 $\\Delta h_{\\mathcal{T}} = N_{\\mathcal{T}} A_{\\pi,\\mathcal{T}} \\ge \\mathbf{0}$ 抬升偏置",
                "有限单链策略集满足严格词典序递增，必在有限步收敛至 $r_*$"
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
              text: c.title, fontSize: 18.8, weight: 800, color: P.navy
            });
            c.lines.forEach((ln, li) => {
              S.richText(g, {
                x: c.x + 24, y: 254 + li * 76, w: 436, h: 62,
                text: ln, fontSize: 15.6, weight: 600, color: P.ink, lineHeight: 1.45
              });
            });
          });
        },
        questions: [
          {
            type: "choice",
            prompt: "1. 在有限单链平均奖励泊松方程 $(I - P_\\pi) h + r(\\pi)\\mathbf{1} = r_\\pi$ 中，为何差分价值 $h_\\pi$ 仅在商空间 $\\mathbb{R}^{|\\mathcal{S}|}/\\mathrm{span}\\{\\mathbf{1}\\}$ 下（即相差公共常数向量 $c\\mathbf{1}$ 意义下）唯一？",
            options: [
              "因为转移矩阵每行概率之和为 $1$，满足 $(I - P_\\pi)\\mathbf{1} = \\mathbf{0}$，故对任意实数 $c$，$h_\\pi + c\\mathbf{1}$ 满足完全相同的方程",
              "因为单步期望奖励向量 $r_\\pi$ 必须处处为零均值，否则方程无解",
              "因为单链马尔可夫决策过程存在多个互不相同的平均奖励率 $r(\\pi)$",
              "因为折扣率 $\\gamma$ 必须严格等于 $0$ 才能使泊松方程存在有限解"
            ],
            answer: 0,
            explain: "由转移矩阵行和为 $1$ 知 $P_\\pi\\mathbf{1}=\\mathbf{1}$，常数向量 $\\mathbf{1}$ 位于奇异矩阵 $I-P_\\pi$ 的一维零空间内。因此所有解构成等价类 $\\{h_\\pi + c\\mathbf{1} : c\\in\\mathbb{R}\\}$，须附加锚点 $h(s_0)=0$ 或零均值条件 $d_\\pi^\\top h = 0$ 方可唯一确定。"
          },
          {
            type: "choice",
            prompt: "2. 在 $\\mathrm{Howard}$ 平均奖励策略迭代的贪心改进步中，为何必须遵守“平局时保留原策略动作 $\\pi_k(s)$”规则？",
            options: [
              "为了将每轮线性方程求解复杂度由 $O(|\\mathcal{S}|^3)$ 降至 $O(|\\mathcal{S}|)$",
              "当某轮仅瞬态发生改进时锁死常返类动作与偏置，借基本矩阵 $N_{\\mathcal{T}} \\ge 0$ 保证瞬态偏置严格上升，并阻止在同值平局策略间陷入无限循环",
              "为了将平均奖励控制问题等价改写为折扣率 $\\gamma = 0.9$ 的折扣问题",
              "为了免去求解平稳分布或转移矩阵的需要"
            ],
            answer: 1,
            explain: "遵循“平局保原”时，一旦常返类无严格正优势，常返策略与常返偏置完全锁死，仅剩瞬态块满足 $(I - P_{\\mathcal{T}})\\Delta h_{\\mathcal{T}} = A_{\\pi,\\mathcal{T}} \\ge \\mathbf{0}$ 且非零，故 $\\Delta h_{\\mathcal{T}} = N_{\\mathcal{T}} A_{\\pi,\\mathcal{T}}$ 严格上升；反之在等值平局处随意切换动作将破坏严格词典序并导致死循环。"
          },
          {
            type: "number",
            prompt: "3. 在无终点仓库配送任务中，机器人每次返回到站点后以等概率遭遇左路或右路：左路耗 $3$ 原始步得奖励 $4$，右路耗 $5$ 原始步得奖励 $1$。按原始步计时的长期平均奖励率 $r(\\pi) = \\mathbb{E}[G]/\\mathbb{E}[K]$ 为多少？（支持填小数 $0.625$ 或分数 $5/8$）",
            answer: 5 / 8,
            tol: 0.005,
            explain: "由更新奖励定理，单周期期望回报 $\\mathbb{E}[G] = (4 + 1)/2 = 2.5$，单周期期望原始步数 $\\mathbb{E}[K] = (3 + 5)/2 = 4$，故真实按步平均奖励率 $r(\\pi) = 2.5 / 4 = 5/8 = 0.625$（注意切勿误算为按趟等权平均 $(4/3 + 1/5)/2 = 23/30 \\approx 0.767$）。"
          }
        ]
      }
    ]
  });
})();
