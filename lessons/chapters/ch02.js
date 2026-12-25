/* ==========================================================================
   第 2 章：多臂赌博机与探索利用权衡 (v2.1 分步引导与离线 KaTeX 版)
   4 节拍交互式矢量动画 · 严格对齐 Slides v2.1 Academic Blue 视觉语言
   ========================================================================== */
(function () {
  "use strict";

  const ARM_MEANS = [0.22, 0.46, 0.36, 0.84, 0.56];
  const K_ARMS = ARM_MEANS.length;
  const OPT_ARM = 3; // 臂 4 (索引 3): q*(4) = 0.84
  const OPT_MEAN = ARM_MEANS[OPT_ARM];
  const ARM_GAPS = ARM_MEANS.map(m => OPT_MEAN - m);

  /* Deterministic Mulberry32 PRNG */
  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a |= 0;
      a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function randNormal(rng) {
    const u1 = Math.max(1e-9, rng());
    const u2 = rng();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  }

  function klBernoulli(p, q) {
    const pp = Math.max(1e-6, Math.min(1 - 1e-6, p));
    const qq = Math.max(1e-6, Math.min(1 - 1e-6, q));
    return pp * Math.log(pp / qq) + (1 - pp) * Math.log((1 - pp) / (1 - qq));
  }

  function easeInOut(t) {
    const x = Math.max(0, Math.min(1, t));
    return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2;
  }

  const LAI_ROBBINS_C = (function () {
    let sum = 0;
    for (let a = 0; a < K_ARMS; a++) {
      if (a === OPT_ARM) continue;
      sum += ARM_GAPS[a] / klBernoulli(ARM_MEANS[a], OPT_MEAN);
    }
    return sum;
  })();

  /* Sync HTML dock controls safely when guided steps or canvas actions mutate params */
  function syncDockToggle(groupIdx, optionIdx) {
    try {
      if (typeof document === "undefined") return;
      const dock = document.getElementById("rlm-dock");
      if (!dock || !dock.querySelectorAll) return;
      const groups = dock.querySelectorAll(".rlm-seg-group");
      const seg = groups[groupIdx];
      if (!seg || !seg.querySelectorAll) return;
      const btns = seg.querySelectorAll(".rlm-seg-btn");
      btns.forEach((b, i) => {
        if (b.classList) b.classList.toggle("active", i === optionIdx);
      });
    } catch (_) {}
  }

  function syncDockSlider(sliderIdx, value, formatted) {
    try {
      if (typeof document === "undefined") return;
      const dock = document.getElementById("rlm-dock");
      if (!dock || !dock.querySelectorAll) return;
      const inputs = dock.querySelectorAll('input[type="range"]');
      const inp = inputs[sliderIdx];
      if (!inp) return;
      inp.value = String(value);
      const parent = inp.parentElement;
      const valEl = parent && parent.querySelector ? parent.querySelector(".rlm-ctrl-val") : null;
      if (valEl) valEl.textContent = formatted !== undefined ? formatted : String(value);
    } catch (_) {}
  }

  /* Compact rounded pill with inline $...$ KaTeX support */
  function mathPill(parent, S, {
    x, y, text, color, bg, fontSize = 12.8, anchor = "start", w, h = 27, strokeOpacity = 0.42
  }) {
    const str = String(text || "");
    let wBox = w;
    if (!wBox) {
      const clean = str.replace(/\\[a-zA-Z]+/g, "x").replace(/[{}^_$]/g, "");
      let est = 0;
      for (let i = 0; i < clean.length; i++) {
        est += clean.charCodeAt(i) > 255 ? fontSize * 1.04 : fontSize * 0.65;
      }
      wBox = Math.max(66, est + 26);
    }
    const rx = anchor === "middle" ? x - wBox / 2 : anchor === "end" ? x - wBox : x;
    const g = S.el("g");
    g.appendChild(S.el("rect", {
      x: rx, y: y - h / 2, width: wBox, height: h, rx: h / 2,
      fill: bg, stroke: color, "stroke-opacity": strokeOpacity, "stroke-width": 1.25
    }));
    S.richText(g, {
      x: rx + 6, y: y - h / 2 + 2, w: wBox - 12, h: h - 4,
      text: str, fontSize, weight: 700, color, align: "center", lineHeight: 1.22
    });
    parent.appendChild(g);
    return g;
  }

  /* ========================================================================
     BEAT 1 SIMULATION: Interactive 5-Arm Stochastic Bandit Bench
     ======================================================================== */
  function createBeat1Sim(seed) {
    return {
      rng: mulberry32(seed || 202601),
      N: [0, 0, 0, 0, 0],
      Q: [0, 0, 0, 0, 0],
      dispQ: [0, 0, 0, 0, 0],
      samples: [[], [], [], [], []], // { val, jitter, age }
      totalPulls: 0,
      cumRegret: 0,
      regretHist: [[0, 0]],
      lastPull: null, // { arm, r, prevQ, newQ, n, delta, age }
      armFlash: [0, 0, 0, 0, 0],
      stepTimer: 0,
      scriptIdx: 0,
      mode: "free"
    };
  }

  function resetBeat1Sim(sim, seed) {
    const fresh = createBeat1Sim(seed || 202601);
    Object.assign(sim, fresh);
  }

  function pullBeat1Arm(sim, arm, sigma, forcedReward, immediate) {
    const a = Math.max(0, Math.min(K_ARMS - 1, arm));
    const prevN = sim.N[a];
    const prevQ = prevN > 0 ? sim.Q[a] : 0;
    let r;
    if (typeof forcedReward === "number") {
      r = forcedReward;
    } else {
      r = ARM_MEANS[a] + sigma * randNormal(sim.rng);
    }
    r = Math.max(0.03, Math.min(1.17, r));
    const newN = prevN + 1;
    const newQ = prevN === 0 ? r : prevQ + (r - prevQ) / newN;

    sim.N[a] = newN;
    sim.Q[a] = newQ;
    if (immediate || prevN === 0) {
      sim.dispQ[a] = newQ;
    }

    // Deterministic gentle bee-swarm horizontal jitter
    const slot = (newN - 1) % 7;
    const jitterPattern = [0, -14, 14, -26, 26, -8, 8];
    const jitter = jitterPattern[slot] + (sim.rng() - 0.5) * 6;
    sim.samples[a].push({ val: r, jitter, age: immediate ? 1.5 : 0 });
    if (sim.samples[a].length > 32) {
      sim.samples[a].shift();
    }

    sim.totalPulls += 1;
    sim.cumRegret += ARM_GAPS[a];
    sim.regretHist.push([sim.totalPulls, sim.cumRegret]);
    if (sim.regretHist.length > 160) {
      sim.regretHist.shift();
    }

    sim.lastPull = {
      arm: a,
      r,
      prevQ,
      newQ,
      n: newN,
      delta: r - prevQ,
      isFirst: prevN === 0,
      age: immediate ? 1.5 : 0
    };
    sim.armFlash[a] = immediate ? 0 : 1.0;
    return r;
  }

  function pickExploratoryArm(sim) {
    for (let a = 0; a < K_ARMS; a++) {
      if (sim.N[a] === 0) return a;
    }
    const t = Math.max(2, sim.totalPulls + 1);
    let bestArm = 0;
    let bestScore = -1e9;
    for (let a = 0; a < K_ARMS; a++) {
      const score = sim.Q[a] + 0.88 * Math.sqrt(Math.log(t) / sim.N[a]);
      if (score > bestScore) {
        bestScore = score;
        bestArm = a;
      }
    }
    return bestArm;
  }

  function seedBeat1Thumbnail(sim, sigma) {
    resetBeat1Sim(sim, 202619);
    const plan = [
      [0, 0.18], [1, 0.52], [2, 0.31], [3, 0.78], [4, 0.61],
      [3, 0.89], [4, 0.54], [3, 0.82], [1, 0.44], [3, 0.91],
      [4, 0.58], [3, 0.79], [2, 0.39], [3, 0.86], [0, 0.25],
      [3, 0.83], [4, 0.51], [3, 0.88]
    ];
    plan.forEach(([a, rv]) => pullBeat1Arm(sim, a, sigma, rv, true));
    sim.mode = "free";
  }

  function seedBeat1TrapBase(sim) {
    resetBeat1Sim(sim, 202622);
    // Initial 5 pulls: Arm 2 gets lucky (0.86), true optimal Arm 4 gets unlucky (0.44)
    pullBeat1Arm(sim, 0, 0.22, 0.24, true);
    pullBeat1Arm(sim, 1, 0.22, 0.86, true);
    pullBeat1Arm(sim, 2, 0.22, 0.37, true);
    pullBeat1Arm(sim, 3, 0.22, 0.44, true);
    pullBeat1Arm(sim, 4, 0.22, 0.51, true);
  }

  const B1_SINGLE_SCRIPT = [
    [0, 0.31],
    [2, 0.44],
    [4, 0.66],
    [3, 0.79],
    [1, 0.54]
  ];
  const B1_TRAP_PULLS = [0.51, 0.42, 0.56, 0.47, 0.49];
  const B1_EXPLORE_SCRIPT = [
    [3, 0.88],
    [4, 0.58],
    [3, 0.81],
    [3, 0.92],
    [3, 0.79],
    [3, 0.86],
    [3, 0.84],
    [3, 0.89]
  ];

  /* ========================================================================
     BEAT 2 SIMULATION: Shared-Seed 3-Algorithm Arena (eps-greedy, UCB1, TS)
     ======================================================================== */
  const B2_MAX_T = 460;
  const B2_SEED = 476;
  const B2_TAU0_SQ = 0.40 * 0.40;
  const B2_SIG_SQ = 0.50 * 0.50;

  // Shared deterministic Bernoulli reward matrix so all 3 algorithms face identical realizations
  const B2_REWARDS = (function () {
    const rngR = mulberry32(B2_SEED * 7919);
    const tbl = new Array(B2_MAX_T + 1);
    for (let t = 1; t <= B2_MAX_T; t++) {
      tbl[t] = ARM_MEANS.map(p => (rngR() < p ? 1 : 0));
    }
    return tbl;
  })();

  function createBeat2Sim() {
    return {
      t: 0,
      rngE: mulberry32(B2_SEED * 6151 + 17),
      rngT: mulberry32(B2_SEED * 4993 + 31),
      nE: [0, 0, 0, 0, 0], qE: [0, 0, 0, 0, 0], regE: 0, histE: [[0, 0]], lastActE: -1,
      nU: [0, 0, 0, 0, 0], qU: [0, 0, 0, 0, 0], regU: 0, histU: [[0, 0]], lastActU: -1,
      ucbScores: [1.1, 1.1, 1.1, 1.1, 1.1],
      ucbBonuses: [0.6, 0.6, 0.6, 0.6, 0.6],
      nT: [0, 0, 0, 0, 0], sumT: [0, 0, 0, 0, 0], regT: 0, histT: [[0, 0]], lastActT: -1,
      postMean: [0.5, 0.5, 0.5, 0.5, 0.5],
      postStd: [0.4, 0.4, 0.4, 0.4, 0.4],
      tsSamples: [0.5, 0.5, 0.5, 0.5, 0.5],
      histLR: [[0, 0]],
      stepAccum: 0,
      flashAge: 1,
      mode: "ucb"
    };
  }

  function resetBeat2Sim(sim) {
    const fresh = createBeat2Sim();
    Object.assign(sim, fresh);
  }

  function stepBeat2Once(sim, params) {
    if (sim.t >= B2_MAX_T) return;
    sim.t += 1;
    const t = sim.t;
    const rew = B2_REWARDS[t];
    const eps = params.eps;
    const c = params.c;

    // 1) epsilon-greedy
    let aE = 0;
    if (t <= K_ARMS) {
      aE = t - 1;
    } else if (sim.rngE() < eps) {
      aE = Math.floor(sim.rngE() * K_ARMS);
    } else {
      let best = -1e9;
      for (let a = 0; a < K_ARMS; a++) {
        if (sim.qE[a] > best) { best = sim.qE[a]; aE = a; }
      }
    }
    sim.nE[aE] += 1;
    sim.qE[aE] += (rew[aE] - sim.qE[aE]) / sim.nE[aE];
    sim.regE += ARM_GAPS[aE];
    sim.lastActE = aE;

    // 2) UCB1
    let aU = 0;
    if (t <= K_ARMS) {
      aU = t - 1;
    } else {
      let best = -1e9;
      for (let a = 0; a < K_ARMS; a++) {
        const bonus = c * Math.sqrt(Math.log(t) / sim.nU[a]);
        const score = sim.qU[a] + bonus;
        if (score > best) { best = score; aU = a; }
      }
    }
    sim.nU[aU] += 1;
    sim.qU[aU] += (rew[aU] - sim.qU[aU]) / sim.nU[aU];
    sim.regU += ARM_GAPS[aU];
    sim.lastActU = aU;
    for (let a = 0; a < K_ARMS; a++) {
      const n = sim.nU[a];
      const bonus = n > 0 ? c * Math.sqrt(Math.log(Math.max(2, t)) / n) : 0.8;
      sim.ucbBonuses[a] = bonus;
      sim.ucbScores[a] = sim.qU[a] + bonus;
    }

    // 3) Gaussian Thompson Sampling (sub-Gaussian likelihood sigma_r = 0.5)
    let aT = 0;
    let bestTh = -1e9;
    for (let a = 0; a < K_ARMS; a++) {
      const prec = 1 / B2_TAU0_SQ + sim.nT[a] / B2_SIG_SQ;
      const postVar = 1 / prec;
      const postMean = postVar * (0.5 / B2_TAU0_SQ + sim.sumT[a] / B2_SIG_SQ);
      const postStd = Math.sqrt(postVar);
      const th = postMean + postStd * randNormal(sim.rngT);
      sim.tsSamples[a] = th;
      if (th > bestTh) { bestTh = th; aT = a; }
    }
    sim.nT[aT] += 1;
    sim.sumT[aT] += rew[aT];
    sim.regT += ARM_GAPS[aT];
    sim.lastActT = aT;
    for (let a = 0; a < K_ARMS; a++) {
      const prec = 1 / B2_TAU0_SQ + sim.nT[a] / B2_SIG_SQ;
      const postVar = 1 / prec;
      sim.postMean[a] = postVar * (0.5 / B2_TAU0_SQ + sim.sumT[a] / B2_SIG_SQ);
      sim.postStd[a] = Math.sqrt(postVar);
    }

    sim.histE.push([t, sim.regE]);
    sim.histU.push([t, sim.regU]);
    sim.histT.push([t, sim.regT]);
    sim.histLR.push([t, LAI_ROBBINS_C * Math.log(Math.max(1, t))]);
    sim.flashAge = 0;
  }

  function advanceBeat2To(sim, targetT, params) {
    const tgt = Math.max(0, Math.min(B2_MAX_T, Math.round(targetT)));
    if (sim.t > tgt) {
      resetBeat2Sim(sim);
    }
    while (sim.t < tgt) {
      stepBeat2Once(sim, params);
    }
  }

  /* ========================================================================
     BEAT 3 SIMULATION: Hoeffding Concentration & Suboptimal Arm Elimination
     ======================================================================== */
  function createBeat3Sim() {
    return {
      nFloat: 12,
      userDragged: false,
      dragHold: 0
    };
  }

  function computeBeat3Stats(n, t, gap) {
    const qOpt = 0.85;
    const qSub = Math.max(0.15, qOpt - gap);
    const lnT = Math.log(Math.max(2, t));
    const radius = Math.sqrt((2 * lnT) / Math.max(1, n));
    const tailGap = Math.exp(-2 * n * gap * gap);
    const tailUcb = Math.pow(t, -4);
    const nCritRaw = (2 * lnT) / (gap * gap);
    const nCrit = Math.ceil(nCritRaw);
    const nUcbRaw = (8 * lnT) / (gap * gap);
    const nUcb = Math.ceil(nUcbRaw);
    const pi2Over3 = (Math.PI * Math.PI) / 3;
    const expectedBound = nUcbRaw + 1 + pi2Over3;
    const nMax = Math.max(240, Math.min(1400, Math.ceil((nUcb * 1.22) / 20) * 20));
    return {
      qOpt, qSub, lnT, radius, tailGap, tailUcb,
      nCritRaw, nCrit, nUcbRaw, nUcb, pi2Over3, expectedBound, nMax
    };
  }

  function formatSciTex(v) {
    if (v >= 0.001) return v.toFixed(4);
    if (v <= 1e-30) return "< 10^{-30}";
    const exp = Math.floor(Math.log10(v));
    const mant = v / Math.pow(10, exp);
    return `${mant.toFixed(2)} \\times 10^{${exp}}`;
  }

  /* ========================================================================
     REGISTER CHAPTER 02
     ======================================================================== */
  window.RLMorph.register({
    id: "ch02",
    num: 2,
    title: "多臂赌博机与探索利用权衡",
    subtitle: "五臂随机赌博机交互采样、ε-贪心 / UCB1 / Thompson Sampling 同屏对比与 Hoeffding 集中界证明",
    takeaway: "多臂赌博机剥离状态转移，聚焦探索与利用的根本权衡；固定探索率导致线性累积遗憾，而置信上界（UCB1）与后验采样（Thompson Sampling）通过随样本收敛的自适应探索，达到与 Lai–Robbins 信息论下界同阶的对数遗憾。",
    tags: ["多臂赌博机", "样本均值", "UCB1", "Thompson Sampling", "Hoeffding 界", "Lai–Robbins 下界"],
    beats: [
      /* ====================================================================
         Beat 1 (概念): K-臂赌博机：真实期望 q*(a) 与样本均值估计 Q_t(a)
         ==================================================================== */
      {
        tag: "概念",
        title: "$K$-臂赌博机：真实期望 $q^\\star(a)$ 与样本均值估计 $Q_t(a)$",
        shortTitle: "真实期望与样本估计",
        core: "真实期望 $q^\\star(a)$ 隐藏在随机奖励噪声之后；增量更新 $Q_{n+1} = Q_n + \\frac{1}{n}(R_n - Q_n)$ 逐步收敛，而过早贪心易错失最优臂",
        caption: "点击左侧五条赌博机臂直接拉动采样，观察带噪样本点如何推动样本均值估计 $Q_t(a)$ 演进，以及过早贪心与持续探索对累积遗憾 $L_t$ 的影响。",
        steps: [
          {
            short: "初始未知与单次拉臂采样",
            focus: "single",
            duration: 7.0,
            caption: "每条臂背后都有未知的真实期望 $q^\\star(a)$，但单次拉动只返回带噪声的奖励 $R_t$；样本点沿标尺轻落并按 $Q_{n+1} = Q_n + \\frac{1}{n}(R_n - Q_n)$ 推动均值估计。",
            onEnter(sim, params) {
              params.showTrue = "show";
              params.sigma = 0.22;
              syncDockToggle(0, 0);
              syncDockSlider(0, 0.22, "0.22");
              resetBeat1Sim(sim, 202601);
              sim.mode = "single";
              sim.stepTimer = 0.35;
              sim.scriptIdx = 0;
              pullBeat1Arm(sim, B1_SINGLE_SCRIPT[0][0], params.sigma, B1_SINGLE_SCRIPT[0][1], false);
              sim.scriptIdx = 1;
            }
          },
          {
            short: "贪心陷阱：过早锁定次优臂",
            focus: "trap",
            duration: 7.5,
            caption: "若次优臂 $2$ 首次偶然抽得高奖励（$0.86$），而真实最优臂 $4$ 首次偶然偏低（$0.44$），纯贪心策略会持续锁定臂 $2$，不再试探臂 $4$，导致累积遗憾 $L_t$ 线性攀升。",
            onEnter(sim, params) {
              params.showTrue = "show";
              params.sigma = 0.22;
              syncDockToggle(0, 0);
              syncDockSlider(0, 0.22, "0.22");
              seedBeat1TrapBase(sim);
              sim.mode = "trap";
              sim.stepTimer = 0.35;
              sim.scriptIdx = 0;
            }
          },
          {
            short: "持续探索揭示真实最优臂",
            focus: "explore",
            duration: 7.5,
            caption: "打破纯贪心并持续探索被低估的臂 $4$ 后，新样本围绕 $q^\\star(4) = 0.84$ 汇集，推动 $Q_t(4)$ 反超臂 $2$，最优臂得以识别，累积遗憾曲线迅速趋平。",
            onEnter(sim, params) {
              params.showTrue = "show";
              params.sigma = 0.22;
              syncDockToggle(0, 0);
              syncDockSlider(0, 0.22, "0.22");
              seedBeat1TrapBase(sim);
              pullBeat1Arm(sim, 1, 0.22, 0.50, true);
              pullBeat1Arm(sim, 1, 0.22, 0.45, true);
              sim.mode = "explore";
              sim.stepTimer = 0.25;
              sim.scriptIdx = 0;
            }
          },
          {
            short: "自由点击拉臂与调节噪声",
            focus: "free",
            duration: 7.0,
            caption: "现在可直接点击左侧任意一条臂手动拉动采样，切换隐藏真值体验智能体视角，或调节奖励噪声 $\\sigma$ 观察样本方差如何影响均值收敛速度。",
            onEnter(sim) {
              sim.mode = "free";
              if (sim.totalPulls < 6) {
                seedBeat1Thumbnail(sim, 0.22);
              }
            }
          }
        ],
        controls: [
          {
            id: "showTrue",
            type: "toggle",
            label: "真实期望 $q^\\star(a)$",
            options: [
              { value: "show", label: "显示真值" },
              { value: "hide", label: "隐藏真值" }
            ],
            default: "show"
          },
          {
            id: "sigma",
            type: "slider",
            label: "奖励噪声 $\\sigma$",
            min: 0.05, max: 0.40, step: 0.01, default: 0.22,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "pullOne",
            type: "button",
            label: "探索拉臂 +1",
            tone: "teal",
            onClick: (p, sim, h) => {
              if (!sim) return;
              sim.mode = "free";
              pullBeat1Arm(sim, pickExploratoryArm(sim), p.sigma, null, false);
              h.rerender();
            }
          },
          {
            id: "pullBatch",
            type: "button",
            label: "批量采样 +20",
            onClick: (p, sim, h) => {
              if (!sim) return;
              sim.mode = "free";
              for (let k = 0; k < 20; k++) {
                pullBeat1Arm(sim, pickExploratoryArm(sim), p.sigma, null, k < 19);
              }
              h.rerender();
            }
          },
          {
            id: "reset",
            type: "button",
            label: "重置台面",
            tone: "gold",
            onClick: (p, sim, h) => {
              if (!sim) return;
              resetBeat1Sim(sim, 202631 + Math.floor(sim.totalPulls * 7));
              sim.mode = "free";
              h.rerender();
            }
          }
        ],
        sim: {
          init(params) {
            const sim = createBeat1Sim(202619);
            seedBeat1Thumbnail(sim, params.sigma || 0.22);
            return sim;
          },
          step(sim, dt, params, stepInfo) {
            if (!sim) return;
            const safeDt = Math.min(0.05, Math.max(0.001, dt));
            const focus = (stepInfo && stepInfo.stepFocus) || sim.mode || "free";

            // Smooth calm animation of sample dots, mean markers, and flashes
            const blend = 1 - Math.exp(-safeDt * 4.2);
            for (let a = 0; a < K_ARMS; a++) {
              sim.dispQ[a] += (sim.Q[a] - sim.dispQ[a]) * blend;
              if (sim.armFlash[a] > 0) {
                sim.armFlash[a] = Math.max(0, sim.armFlash[a] - safeDt * 0.95);
              }
              const arr = sim.samples[a];
              for (let i = 0; i < arr.length; i++) {
                if (arr[i].age < 2) arr[i].age += safeDt;
              }
            }
            if (sim.lastPull && sim.lastPull.age < 3) {
              sim.lastPull.age += safeDt;
            }

            if (focus === "single" && sim.mode === "single") {
              sim.stepTimer += safeDt;
              if (sim.scriptIdx < B1_SINGLE_SCRIPT.length && sim.stepTimer >= 1.38) {
                sim.stepTimer = 0;
                const [a, rv] = B1_SINGLE_SCRIPT[sim.scriptIdx++];
                pullBeat1Arm(sim, a, params.sigma, rv, false);
              }
            } else if (focus === "trap" && sim.mode === "trap") {
              sim.stepTimer += safeDt;
              if (sim.scriptIdx < B1_TRAP_PULLS.length && sim.stepTimer >= 1.28) {
                sim.stepTimer = 0;
                const rv = B1_TRAP_PULLS[sim.scriptIdx++];
                pullBeat1Arm(sim, 1, params.sigma, rv, false);
              }
            } else if (focus === "explore" && sim.mode === "explore") {
              sim.stepTimer += safeDt;
              if (sim.scriptIdx < B1_EXPLORE_SCRIPT.length && sim.stepTimer >= 0.85) {
                sim.stepTimer = 0;
                const [a, rv] = B1_EXPLORE_SCRIPT[sim.scriptIdx++];
                pullBeat1Arm(sim, a, params.sigma, rv, false);
              }
            }
          },
          stepOnce(sim, params) {
            if (!sim) return;
            sim.mode = "free";
            pullBeat1Arm(sim, pickExploratoryArm(sim), params.sigma, null, false);
          }
        },
        render(g, progress, params, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const sim = ctx.sim || (function () {
            const s = createBeat1Sim(202619);
            seedBeat1Thumbnail(s, params.sigma || 0.22);
            return s;
          })();
          const hKey = ctx.hoverKey || null;
          const stepFocus = ctx.isThumbnail ? "free" : (ctx.stepFocus || "free");
          const showTrue = params.showTrue === "show";
          const sigma = params.sigma;

          // Determine current greedy arm
          let greedyArm = -1;
          let bestQ = -1e9;
          for (let a = 0; a < K_ARMS; a++) {
            if (sim.N[a] > 0 && sim.Q[a] > bestQ) {
              bestQ = sim.Q[a];
              greedyArm = a;
            }
          }

          /* ---------- LEFT STAGE (x: 52..868): Interactive 5-Arm Bandit Bench ---------- */
          S.richText(g, {
            x: 54, y: 154, w: 500, h: 30,
            text: `五臂随机赌博机实验台（当前噪声 $\\sigma = ${sigma.toFixed(2)}$）`,
            fontSize: 17.5, weight: 800, color: P.navy
          });
          mathPill(g, S, {
            x: 862, y: 169, anchor: "end", w: 236, h: 27,
            text: stepFocus === "trap"
              ? "纯贪心陷阱：持续锁定臂 $2$"
              : stepFocus === "explore"
                ? "探索重启：臂 $4$ 均值反超"
                : "直接点击任意臂拉动采样",
            color: stepFocus === "trap" ? P.red : stepFocus === "explore" ? P.teal : P.brand,
            bg: stepFocus === "trap" ? P.redPale : stepFocus === "explore" ? P.tealPale : P.pale,
            fontSize: 12.6
          });

          const px = 114, py = 208, pw = 746, ph = 424;
          const yMin = 0.0, yMax = 1.20;
          const sy = v => py + ph - ((S.clamp(v, yMin, yMax) - yMin) / (yMax - yMin)) * ph;

          // Subtle light stage backdrop
          g.appendChild(S.el("rect", {
            x: px - 58, y: py - 8, width: pw + 66, height: ph + 136, rx: 12,
            fill: "#FAFBFD", stroke: "#E2E8F0", "stroke-width": 1.1
          }));

          // Horizontal gridlines & numeric y ticks
          [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2].forEach(yv => {
            const yy = sy(yv);
            g.appendChild(S.el("line", {
              x1: px, y1: yy, x2: px + pw, y2: yy,
              stroke: yv === 0 ? P.slate : "#E5E7EB",
              "stroke-width": yv === 0 ? 1.5 : 1,
              "stroke-dasharray": yv === 0 ? undefined : "4 4"
            }));
            g.appendChild(S.el("text", {
              x: px - 10, y: yy + 4.5, fill: P.subtle, "font-size": 12.5, "text-anchor": "end"
            }, yv.toFixed(1)));
          });
          g.appendChild(S.el("line", { x1: px, y1: py, x2: px, y2: py + ph, stroke: P.slate, "stroke-width": 1.5 }));
          g.appendChild(S.el("text", {
            x: px - 42, y: py + ph / 2, fill: P.muted, "font-size": 13.5, "font-weight": 700,
            "text-anchor": "middle", transform: `rotate(-90 ${px - 42} ${py + ph / 2})`
          }, "单次奖励与样本均值"));

          // 5 Interactive Arm Columns
          const colW = pw / K_ARMS;
          for (let a = 0; a < K_ARMS; a++) {
            const cx = px + colW * (a + 0.5);
            const armLeft = px + colW * a + 8;
            const armW = colW - 16;
            const isOpt = a === OPT_ARM;
            const isGreedy = a === greedyArm;
            const isLast = sim.lastPull && sim.lastPull.arm === a;
            const flash = sim.armFlash[a];
            const trapWarn = stepFocus === "trap" && a === 1;
            const trapHide = stepFocus === "trap" && a === OPT_ARM;
            const exploreWin = stepFocus === "explore" && a === OPT_ARM;

            const armG = S.el("g");

            // Soft column highlight / hit area
            let colFill = "transparent";
            let colStroke = "transparent";
            if (trapWarn) { colFill = P.redPale; colStroke = P.redLight; }
            else if (exploreWin) { colFill = P.tealPale; colStroke = P.tealLight; }
            else if (isLast && flash > 0.05) { colFill = P.pale; colStroke = P.brandLight; }
            else if (isGreedy) { colFill = "#F8FAFC"; colStroke = "#CBD5E1"; }

            armG.appendChild(S.el("rect", {
              x: armLeft, y: py + 2, width: armW, height: ph + 114, rx: 10,
              fill: colFill, "fill-opacity": colFill === "transparent" ? 0 : 0.65,
              stroke: colStroke, "stroke-width": (trapWarn || exploreWin) ? 1.8 : 1.1,
              "stroke-dasharray": trapHide ? "5 4" : undefined
            }));
            if (trapHide) {
              armG.appendChild(S.el("rect", {
                x: armLeft, y: py + 2, width: armW, height: ph + 114, rx: 10,
                fill: P.goldPale, "fill-opacity": 0.42,
                stroke: P.gold, "stroke-width": 1.6, "stroke-dasharray": "6 4"
              }));
            }

            // Central vertical scale rail
            armG.appendChild(S.el("line", {
              x1: cx, y1: py + 8, x2: cx, y2: py + ph - 2,
              stroke: "#CBD5E1", "stroke-width": 2.2, "stroke-linecap": "round"
            }));

            // Optional true distribution Gaussian silhouette + true mean q*(a) diamond
            if (showTrue) {
              const mu = ARM_MEANS[a];
              const envPts = [];
              const nSeg = 26;
              for (let i = 0; i <= nSeg; i++) {
                const yv = yMin + (i / nSeg) * (yMax - yMin);
                const z = (yv - mu) / Math.max(0.05, sigma);
                const dens = Math.exp(-0.5 * z * z);
                const dx = dens * 32;
                envPts.push([cx + dx, sy(yv)]);
              }
              const pathD = envPts.map((pt, idx) => `${idx === 0 ? "M" : "L"} ${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`).join(" ")
                + ` L ${cx.toFixed(1)} ${sy(yMax).toFixed(1)} L ${cx.toFixed(1)} ${sy(yMin).toFixed(1)} Z`;
              armG.appendChild(S.el("path", {
                d: pathD,
                fill: isOpt ? P.goldLight : "#94A3B8",
                "fill-opacity": isOpt ? 0.16 : 0.10,
                stroke: isOpt ? P.gold : "#94A3B8",
                "stroke-opacity": isOpt ? 0.45 : 0.25,
                "stroke-width": 1.1
              }));

              const ty = sy(mu);
              armG.appendChild(S.el("line", {
                x1: cx - 40, y1: ty, x2: cx + 40, y2: ty,
                stroke: isOpt ? P.gold : P.goldLight, "stroke-width": isOpt ? 2.4 : 1.7,
                "stroke-dasharray": "5 3"
              }));
              armG.appendChild(S.el("polygon", {
                points: `${cx},${ty - 6.5} ${cx + 6.5},${ty} ${cx},${ty + 6.5} ${cx - 6.5},${ty}`,
                fill: isOpt ? P.gold : P.goldLight, stroke: P.white, "stroke-width": 1.5
              }));
              S.mathLabel(armG, {
                x: cx + 8, y: ty - 14, w: 94, h: 22,
                tex: `${mu.toFixed(2)}`, size: 12.2,
                color: isOpt ? P.gold : "#A16207", anchor: "start"
              });
            } else {
              // Blind agent perspective badge at top of rail
              mathPill(armG, S, {
                x: cx, y: py + 22, anchor: "middle", w: 68, h: 22,
                text: "$q^\\star = \\,?$", color: P.muted, bg: "#F1F5F9", fontSize: 11.5
              });
            }

            // Sample dots dropping gently onto vertical rail
            const samps = sim.samples[a];
            for (let i = 0; i < samps.length; i++) {
              const sp = samps[i];
              const dropFrac = S.easeOut(S.clamp(sp.age / 0.85, 0, 1));
              const targetY = sy(sp.val);
              const startY = py + 12;
              const dotY = S.lerp(startY, targetY, dropFrac);
              const isFresh = i === samps.length - 1 && isLast && sp.age < 1.3;
              armG.appendChild(S.el("circle", {
                cx: cx + sp.jitter, cy: dotY,
                r: isFresh ? 6.2 : 4.2,
                fill: isFresh ? P.teal : P.brandLight,
                "fill-opacity": isFresh ? 0.96 : 0.44,
                stroke: isFresh ? P.white : P.brand,
                "stroke-width": isFresh ? 2.0 : 0.8
              }));
            }

            // Prediction error vector (R_n - Q_n) on most recently pulled arm
            if (isLast && sim.lastPull && !sim.lastPull.isFirst && sim.lastPull.age < 2.2) {
              const lp = sim.lastPull;
              const yPrev = sy(lp.prevQ);
              const yRew = sy(lp.r);
              if (Math.abs(yRew - yPrev) > 8) {
                const op = S.clamp(1 - Math.max(0, lp.age - 1.2) / 1.0, 0.25, 0.92);
                const errHot = hKey === "err";
                armG.appendChild(S.el("line", {
                  x1: cx - 28, y1: yPrev, x2: cx - 28, y2: yRew,
                  stroke: lp.delta >= 0 ? P.teal : P.red,
                  "stroke-width": errHot ? 3.2 : 2.1,
                  "stroke-dasharray": "3 2",
                  "marker-end": lp.delta >= 0 ? "url(#arr-teal)" : "url(#arr-red)",
                  opacity: op
                }));
              }
            }

            // Live sample estimate Q_t(a) bar & marker
            if (sim.N[a] > 0) {
              const qy = sy(sim.dispQ[a]);
              const estHot = hKey === "est";
              armG.appendChild(S.el("line", {
                x1: cx - 36, y1: qy, x2: cx + 36, y2: qy,
                stroke: isGreedy ? P.teal : P.brand,
                "stroke-width": estHot ? 4.2 : 3.2, "stroke-linecap": "round"
              }));
              armG.appendChild(S.el("circle", {
                cx, cy: qy, r: estHot ? 8.5 : 7.0,
                fill: isGreedy ? P.teal : P.brand, stroke: P.white, "stroke-width": 2.2
              }));
              S.mathLabel(armG, {
                x: cx - 22, y: qy, w: 48, h: 24,
                tex: sim.Q[a].toFixed(2), size: 12.6,
                color: isGreedy ? P.teal : P.navy, anchor: "end",
                bg: "rgba(255,255,255,0.92)", rx: 4
              });
            }

            // Bottom interactive button for clicking the arm
            const btnY = py + ph + 16;
            const btnH = 88;
            armG.appendChild(S.el("rect", {
              x: armLeft + 4, y: btnY, width: armW - 8, height: btnH, rx: 9,
              fill: isLast && flash > 0.1 ? P.pale : P.white,
              stroke: isGreedy ? P.teal : (isOpt && showTrue ? P.gold : "#CBD5E1"),
              "stroke-width": isGreedy ? 2.2 : 1.4
            }));

            // Arm title & status badge
            S.richText(armG, {
              x: armLeft + 6, y: btnY + 6, w: armW - 12, h: 24,
              text: isOpt && showTrue ? `臂 $${a + 1}$ ($a^\\star$)` : `臂 $${a + 1}$`,
              fontSize: 14, weight: 800, color: isOpt && showTrue ? P.gold : P.navy, align: "center"
            });
            S.richText(armG, {
              x: armLeft + 6, y: btnY + 32, w: armW - 12, h: 24,
              text: sim.N[a] > 0 ? `$Q_t=${sim.Q[a].toFixed(2)}$` : "$Q_t=\\text{--}$",
              fontSize: 12.5, weight: 700, color: isGreedy ? P.teal : P.brand, align: "center"
            });
            S.richText(armG, {
              x: armLeft + 6, y: btnY + 56, w: armW - 12, h: 22,
              text: isGreedy
                ? `$N=${sim.N[a]}$ · 贪心`
                : `$N=${sim.N[a]}$ · 点击拉动`,
              fontSize: 11.4, weight: 600, color: isGreedy ? P.teal : P.subtle, align: "center"
            });

            // Click handler on entire arm column
            const armIdx = a;
            S.clickable(armG, () => {
              sim.mode = "free";
              pullBeat1Arm(sim, armIdx, params.sigma, null, false);
              if (ctx.rerender) ctx.rerender();
            });
            g.appendChild(armG);
          }

          // Clean compact legend under bench
          g.appendChild(S.el("circle", { cx: 74, cy: 754, r: 4.5, fill: P.brandLight }));
          g.appendChild(S.el("text", { x: 86, y: 758, fill: P.muted, "font-size": 12.6, "font-weight": 600 }, "单次带噪样本"));
          g.appendChild(S.el("circle", { cx: 214, cy: 754, r: 5.8, fill: P.brand, stroke: P.white, "stroke-width": 1.6 }));
          S.richText(g, { x: 226, y: 743, w: 136, h: 24, text: "样本均值 $Q_t(a)$", fontSize: 12.6, weight: 600, color: P.muted });
          if (showTrue) {
            g.appendChild(S.el("polygon", { points: "384,748 390,754 384,760 378,754", fill: P.gold }));
            S.richText(g, { x: 398, y: 743, w: 184, h: 24, text: "真实期望 $q^\\star(a)$ 与噪声分布", fontSize: 12.6, weight: 700, color: P.gold });
          } else {
            S.richText(g, { x: 382, y: 743, w: 228, h: 24, text: "真值已隐藏：智能体仅观测 $R_t$", fontSize: 12.6, weight: 600, color: P.slate });
          }

          /* ---------- VERTICAL DIVIDER ---------- */
          g.appendChild(S.el("line", {
            x1: 886, y1: 158, x2: 886, y2: 758, stroke: P.rule, "stroke-width": 1.2
          }));

          /* ---------- RIGHT STAGE (x: 912..1552): Incremental Update + Cumulative Regret ---------- */
          const rx = 912, rw = 640;

          // --- Top Right (y: 154..418): Incremental Sample-Average Update ---
          S.richText(g, {
            x: rx, y: 154, w: 420, h: 30,
            text: "增量样本均值更新读数",
            fontSize: 17.5, weight: 800, color: P.navy
          });
          mathPill(g, S, {
            x: rx + rw, y: 169, anchor: "end", w: 170, h: 26,
            text: `总拉动次数 $t = ${sim.totalPulls}$`,
            color: P.brand, bg: P.pale, fontSize: 12.6
          });

          // Math whisper box with canonical incremental update formula
          g.appendChild(S.el("rect", {
            x: rx, y: 194, width: rw, height: 64, rx: 10,
            fill: P.mathWhisper, stroke: P.brand, "stroke-opacity": 0.30, "stroke-width": 1.25
          }));
          S.tex(g, {
            x: rx + 12, y: 200, w: rw - 24, h: 52,
            tex: "Q_{n+1} = Q_n + \\frac{1}{n}\\,(R_n - Q_n), \\qquad Q_t(a) = \\frac{1}{N_t(a)}\\sum_{i=1}^{N_t(a)} R_i",
            fontSize: 16.5, color: P.navy
          });

          // Live numerical breakdown for the latest pull
          g.appendChild(S.el("rect", {
            x: rx, y: 270, width: rw, height: 148, rx: 10,
            fill: P.white, stroke: "#CBD5E1", "stroke-width": 1.2
          }));
          if (sim.lastPull) {
            const lp = sim.lastPull;
            S.richText(g, {
              x: rx + 16, y: 280, w: 340, h: 26,
              text: `最近一次拉动：臂 $${lp.arm + 1}$（第 $n = ${lp.n}$ 次）`,
              fontSize: 14.2, weight: 800, color: P.navy
            });
            mathPill(g, S, {
              x: rx + rw - 16, y: 292, anchor: "end", w: 184, h: 24,
              text: `单步遗憾 $\\Delta_{${lp.arm + 1}} = ${ARM_GAPS[lp.arm].toFixed(2)}$`,
              color: lp.arm === OPT_ARM ? P.green : P.gold,
              bg: lp.arm === OPT_ARM ? P.greenPale : P.goldPale,
              fontSize: 12.2
            });

            const substTex = lp.isFirst
              ? `Q_2 = R_1 = ${lp.r.toFixed(2)} \\quad (\\text{首次采样直接初始化})`
              : `${lp.newQ.toFixed(3)} = ${lp.prevQ.toFixed(3)} + \\frac{1}{${lp.n}}\\,(${lp.r.toFixed(2)} - ${lp.prevQ.toFixed(3)})`;
            S.tex(g, {
              x: rx + 16, y: 312, w: rw - 32, h: 42,
              tex: substTex, fontSize: 15.5, color: P.brand, align: "left"
            });

            // Visual horizontal step-size shift bar (Q_n -> Q_{n+1} -> R_n)
            const barX = rx + 24, barW = rw - 48, barY = 382;
            const bx = v => barX + S.clamp(v / 1.2, 0, 1) * barW;
            g.appendChild(S.el("line", { x1: barX, y1: barY, x2: barX + barW, y2: barY, stroke: "#CBD5E1", "stroke-width": 3, "stroke-linecap": "round" }));
            const xPrev = bx(lp.isFirst ? 0 : lp.prevQ);
            const xNew = bx(lp.newQ);
            const xRew = bx(lp.r);
            g.appendChild(S.el("line", {
              x1: xPrev, y1: barY, x2: xRew, y2: barY,
              stroke: lp.delta >= 0 ? P.tealLight : P.redLight, "stroke-width": 3, "stroke-dasharray": "4 3"
            }));
            g.appendChild(S.el("line", {
              x1: xPrev, y1: barY, x2: xNew, y2: barY,
              stroke: P.brand, "stroke-width": 5, "stroke-linecap": "round"
            }));
            if (!lp.isFirst) {
              g.appendChild(S.el("circle", { cx: xPrev, cy: barY, r: 5, fill: P.white, stroke: P.slate, "stroke-width": 2 }));
              const prevLblX = Math.abs(xNew - xPrev) < 42 ? (xPrev <= xNew ? xPrev - 22 : xPrev + 22) : xPrev;
              S.mathLabel(g, { x: prevLblX, y: barY + 18, w: 54, h: 20, tex: "Q_n", size: 11.5, color: P.slate });
            }
            g.appendChild(S.el("circle", { cx: xRew, cy: barY, r: 5.5, fill: P.teal, stroke: P.white, "stroke-width": 1.6 }));
            S.mathLabel(g, { x: xRew, y: barY - 17, w: 58, h: 20, tex: "R_n", size: 11.8, color: P.teal });
            g.appendChild(S.el("circle", { cx: xNew, cy: barY, r: 6.5, fill: P.brand, stroke: P.white, "stroke-width": 2 }));
            const newLblX = (!lp.isFirst && Math.abs(xNew - xPrev) < 42) ? (xNew >= xPrev ? xNew + 22 : xNew - 22) : xNew;
            S.mathLabel(g, { x: newLblX, y: barY + 18, w: 64, h: 20, tex: "Q_{n+1}", size: 11.8, color: P.brand });
          } else {
            S.richText(g, {
              x: rx + 20, y: 326, w: rw - 40, h: 36,
              text: "点击左侧任意赌博机臂，实时观察样本均值增量更新过程。",
              fontSize: 14.5, weight: 600, color: P.muted, align: "center"
            });
          }

          // --- Bottom Right (y: 438..754): Live Cumulative Regret Plot ---
          S.richText(g, {
            x: rx, y: 440, w: 380, h: 30,
            text: "累积遗憾演进 $L_t = \\sum_{s=1}^t \\Delta_{A_s}$",
            fontSize: 17, weight: 800, color: P.navy
          });
          mathPill(g, S, {
            x: rx + rw, y: 454, anchor: "end", w: 176, h: 26,
            text: `当前 $L_t = ${sim.cumRegret.toFixed(2)}$`,
            color: hKey === "regret" ? P.red : P.gold,
            bg: hKey === "regret" ? P.redPale : P.goldPale,
            fontSize: 12.8
          });

          const rpx = rx + 52, rpy = 486, rpw = rw - 68, rph = 186;
          const maxT = Math.max(12, sim.totalPulls);
          const maxR = Math.max(3.0, sim.cumRegret * 1.18);
          const rsx = v => rpx + (v / maxT) * rpw;
          const rsy = v => rpy + rph - (S.clamp(v, 0, maxR) / maxR) * rph;

          g.appendChild(S.el("rect", {
            x: rx, y: rpy - 10, width: rw, height: rph + 52, rx: 10,
            fill: "#F8FAFC", stroke: hKey === "regret" ? P.red : "#E2E8F0",
            "stroke-width": hKey === "regret" ? 1.8 : 1.1
          }));

          for (let i = 0; i <= 3; i++) {
            const frac = i / 3;
            const yv = frac * maxR;
            const yy = rsy(yv);
            g.appendChild(S.el("line", { x1: rpx, y1: yy, x2: rpx + rpw, y2: yy, stroke: "#E2E8F0", "stroke-width": 1 }));
            g.appendChild(S.el("text", { x: rpx - 8, y: yy + 4, fill: P.subtle, "font-size": 11.8, "text-anchor": "end" }, yv.toFixed(1)));
          }
          g.appendChild(S.el("line", { x1: rpx, y1: rpy, x2: rpx, y2: rpy + rph, stroke: P.slate, "stroke-width": 1.4 }));
          g.appendChild(S.el("line", { x1: rpx, y1: rpy + rph, x2: rpx + rpw, y2: rpy + rph, stroke: P.slate, "stroke-width": 1.4 }));
          g.appendChild(S.el("text", { x: rpx + rpw, y: rpy + rph + 18, fill: P.subtle, "font-size": 11.8, "text-anchor": "end" }, String(maxT)));
          g.appendChild(S.el("text", { x: rpx, y: rpy + rph + 18, fill: P.subtle, "font-size": 11.8 }, "0"));
          g.appendChild(S.el("text", { x: rpx + rpw / 2, y: rpy + rph + 28, fill: P.muted, "font-size": 12.2, "font-weight": 600, "text-anchor": "middle" }, "累计拉臂次数"));

          // Optional linear trap reference slope (Arm 2 delta = 0.38 per pull)
          if (stepFocus === "trap" || stepFocus === "explore") {
            const refEndY = Math.min(maxR, 0.38 * maxT);
            const refEndT = Math.min(maxT, maxR / 0.38);
            g.appendChild(S.el("line", {
              x1: rsx(0), y1: rsy(0), x2: rsx(refEndT), y2: rsy(refEndY),
              stroke: P.redLight, "stroke-width": 1.6, "stroke-dasharray": "5 4", opacity: 0.65
            }));
            S.richText(g, {
              x: rpx + 10, y: rpy + 4, w: 220, h: 22,
              text: "虚线：锁定次优臂 $2$ 的线性斜率", fontSize: 11.5, weight: 600, color: P.red
            });
          }

          if (sim.regretHist.length >= 2) {
            const dStr = sim.regretHist.map((pt, idx) => `${idx === 0 ? "M" : "L"} ${rsx(pt[0]).toFixed(1)} ${rsy(pt[1]).toFixed(1)}`).join(" ");
            g.appendChild(S.el("path", {
              d: dStr, fill: "none",
              stroke: stepFocus === "trap" ? P.red : P.brand,
              "stroke-width": 3, "stroke-linecap": "round", "stroke-linejoin": "round"
            }));
            const lastPt = sim.regretHist[sim.regretHist.length - 1];
            g.appendChild(S.el("circle", {
              cx: rsx(lastPt[0]), cy: rsy(lastPt[1]), r: 4.8,
              fill: stepFocus === "trap" ? P.red : P.brand, stroke: P.white, "stroke-width": 1.6
            }));
          }

          // Compact status summary strip below regret plot
          const optFound = greedyArm === OPT_ARM;
          const sumBg = greedyArm < 0 ? "#F8FAFC" : (optFound ? P.greenPale : P.goldPale);
          const sumCol = greedyArm < 0 ? P.muted : (optFound ? P.green : P.gold);
          g.appendChild(S.el("rect", {
            x: rx, y: 718, width: rw, height: 38, rx: 9,
            fill: sumBg, stroke: sumCol, "stroke-opacity": 0.35, "stroke-width": 1.15
          }));
          const sumTxt = greedyArm < 0
            ? "尚未采样：点击任意臂开始收集样本估计"
            : optFound
              ? `当前贪心最优：臂 $${greedyArm + 1}$ 已准确识别真实最优臂 $a^\\star = 4$（$Q_t = ${sim.Q[greedyArm].toFixed(2)}$）`
              : `当前贪心最优：臂 $${greedyArm + 1}$（$Q_t = ${sim.Q[greedyArm].toFixed(2)}$），尚未锁定真实最优臂 $a^\\star = 4$`;
          S.richText(g, {
            x: rx + 14, y: 725, w: rw - 28, h: 24,
            text: sumTxt, fontSize: 13.2, weight: 700, color: sumCol
          });

          /* ---------- BOTTOM LINKED EQUATION STRIP ---------- */
          S.linkedEq(g, {
            x: 54, y: 774, w: 1496, h: 60, fontSize: 16.5, ctx,
            tokens: [
              { text: "增量更新：", w: 102 },
              { tex: "Q_{n+1}", key: "est", color: P.brand, bg: P.pale, w: 86 },
              { tex: "=", w: 28 },
              { tex: "Q_n", key: "prev", color: P.slate, bg: "#F1F5F9", w: 58 },
              { tex: "+", w: 28 },
              { tex: "\\frac{1}{n}", key: "step", color: P.gold, bg: P.goldPale, w: 48 },
              { tex: "(R_n - Q_n)", key: "err", color: P.teal, bg: P.tealPale, w: 132 },
              { text: "·  累积遗憾：", w: 126 },
              { tex: "L_t = \\sum_{s=1}^{t} \\Delta_{A_s} = " + sim.cumRegret.toFixed(2), key: "regret", color: P.red, bg: P.redPale, w: 268 }
            ]
          });
        }
      },

      /* ====================================================================
         Beat 2 (算法): ε-贪心、UCB1 与 Thompson Sampling 同屏对比
         ==================================================================== */
      {
        tag: "算法",
        title: "$\\varepsilon$-贪心、UCB1 与 Thompson Sampling 同屏对比",
        shortTitle: "三类算法同屏对比",
        core: "在相同随机种子下同屏对照三类策略：固定 $\\varepsilon$-贪心呈线性遗憾，UCB1 与 Thompson Sampling 紧贴 Lai–Robbins 对数下界",
        caption: "左侧实时展示 UCB1 置信上界或 Thompson Sampling 后验高斯分布的动态收窄；右侧同步绘制三类算法的累积遗憾曲线与 Lai–Robbins 渐近下界。",
        steps: [
          {
            short: "置信上界如何驱动乐观探索",
            focus: "ucb",
            duration: 7.0,
            caption: "UCB1 选取使 $Q_t(a) + c\\sqrt{\\frac{\\ln t}{N_t(a)}}$ 最大的臂：拉动次数少的臂置信区间更宽，自然获得乐观试探机会；随样本增加，次优臂上界收缩并退出竞争。",
            onEnter(sim, params) {
              params.view = "ucb";
              params.eps = 0.18;
              params.c = 1.1;
              syncDockToggle(0, 0);
              syncDockSlider(0, 0.18, "0.18");
              syncDockSlider(1, 1.1, "1.1");
              resetBeat2Sim(sim);
              advanceBeat2To(sim, 8, params);
              sim.mode = "ucb";
              sim.stepAccum = 0;
            }
          },
          {
            short: "后验采样如何按概率分配探索",
            focus: "ts",
            duration: 7.0,
            caption: "Thompson Sampling 为每条臂维护后验高斯分布 $\\mathcal{N}(\\mu_a, \\tau_a^2)$，每轮采样 $\\tilde{\\theta}_a$ 并选最大值：不确定臂因尾部宽阔而获得探索概率，样本增多后自动收窄至最优臂。",
            onEnter(sim, params) {
              params.view = "ts";
              syncDockToggle(0, 1);
              resetBeat2Sim(sim);
              advanceBeat2To(sim, 10, params);
              sim.mode = "ts";
              sim.stepAccum = 0;
            }
          },
          {
            short: "累积遗憾对比：线性 vs 对数增长",
            focus: "regret",
            duration: 7.5,
            caption: "快进至 $t = 450$ 轮可见：固定 $\\varepsilon$-贪心因持续随机探索产生线性遗憾，而 UCB1 与 Thompson Sampling 的遗憾增速随 $\\ln t$ 放缓，贴近 Lai–Robbins 对数下界。",
            onEnter(sim, params) {
              params.view = "ucb";
              syncDockToggle(0, 0);
              resetBeat2Sim(sim);
              advanceBeat2To(sim, 25, params);
              sim.mode = "regret";
              sim.stepAccum = 0;
            }
          },
          {
            short: "自由调节探索系数与快进对比",
            focus: "free",
            duration: 7.0,
            caption: "可自由切换左侧 UCB1 与后验高斯视图，拖动探索率 $\\varepsilon$ 与置信系数 $c$，或点击推演与快进按钮验证参数偏小过早锁定、偏大过度探索的现象。",
            onEnter(sim, params) {
              sim.mode = "free";
              if (sim.t < 120) {
                advanceBeat2To(sim, 240, params);
              }
            }
          }
        ],
        controls: [
          {
            id: "view",
            type: "toggle",
            label: "左侧视角",
            options: [
              { value: "ucb", label: "UCB1 置信上界" },
              { value: "ts", label: "TS 后验高斯" }
            ],
            default: "ucb"
          },
          {
            id: "eps",
            type: "slider",
            label: "探索率 $\\varepsilon$",
            min: 0.02, max: 0.30, step: 0.02, default: 0.18,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "c",
            type: "slider",
            label: "UCB 系数 $c$",
            min: 0.3, max: 2.2, step: 0.1, default: 1.1,
            format: v => Number(v).toFixed(1)
          },
          {
            id: "step1",
            type: "button",
            label: "推演 +1 轮",
            onClick: (p, sim, h) => {
              if (!sim) return;
              sim.mode = "free";
              stepBeat2Once(sim, p);
              h.rerender();
            }
          },
          {
            id: "step50",
            type: "button",
            label: "快进 +50 轮",
            tone: "teal",
            onClick: (p, sim, h) => {
              if (!sim) return;
              sim.mode = "free";
              advanceBeat2To(sim, sim.t + 50, p);
              h.rerender();
            }
          },
          {
            id: "reset",
            type: "button",
            label: "重置仿真",
            tone: "gold",
            onClick: (p, sim, h) => {
              if (!sim) return;
              resetBeat2Sim(sim);
              advanceBeat2To(sim, 6, p);
              sim.mode = "free";
              h.rerender();
            }
          }
        ],
        sim: {
          init(params) {
            const sim = createBeat2Sim();
            advanceBeat2To(sim, 220, params);
            return sim;
          },
          step(sim, dt, params, stepInfo) {
            if (!sim) return;
            const safeDt = Math.min(0.05, Math.max(0.001, dt));
            const focus = (stepInfo && stepInfo.stepFocus) || sim.mode || "free";
            if (sim.flashAge < 2) sim.flashAge += safeDt;

            if (focus === "ucb" || focus === "ts") {
              // Calm step pace (~2.6 pulls/s) so each interval/Gaussian update is legible
              sim.stepAccum += safeDt * 2.6;
              while (sim.stepAccum >= 1 && sim.t < 42) {
                sim.stepAccum -= 1;
                stepBeat2Once(sim, params);
              }
            } else if (focus === "regret") {
              // Smooth sweep across horizon up to t = 450 over ~7s
              sim.stepAccum += safeDt * 62;
              while (sim.stepAccum >= 1 && sim.t < 450) {
                sim.stepAccum -= 1;
                stepBeat2Once(sim, params);
              }
            }
          },
          stepOnce(sim, params) {
            if (!sim) return;
            stepBeat2Once(sim, params);
          },
          onParamChange(sim, id, params) {
            if (!sim) return;
            if (id === "eps" || id === "c") {
              const prevT = Math.max(10, sim.t);
              resetBeat2Sim(sim);
              advanceBeat2To(sim, prevT, params);
            }
          }
        },
        render(g, progress, params, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const sim = ctx.sim || (function () {
            const s = createBeat2Sim();
            advanceBeat2To(s, 220, params);
            return s;
          })();
          const hKey = ctx.hoverKey || null;
          const stepFocus = ctx.isThumbnail ? "free" : (ctx.stepFocus || "free");
          const isTS = params.view === "ts";

          /* ---------- LEFT STAGE (x: 52..792): Live 5-Arm UCB1 OR TS Posterior View ---------- */
          S.richText(g, {
            x: 54, y: 154, w: 480, h: 30,
            text: isTS
              ? `Thompson Sampling 后验高斯分布（$t = ${sim.t}$）`
              : `UCB1 动态置信上界（$t = ${sim.t},\\; c = ${params.c.toFixed(1)}$）`,
            fontSize: 17.2, weight: 800, color: P.navy
          });
          mathPill(g, S, {
            x: 788, y: 169, anchor: "end", w: 204, h: 26,
            text: isTS
              ? `最新采样选中：臂 $${sim.lastActT >= 0 ? sim.lastActT + 1 : 1}$`
              : `当前上界最高：臂 $${sim.lastActU >= 0 ? sim.lastActU + 1 : 1}$`,
            color: isTS ? P.teal : P.brand,
            bg: isTS ? P.tealPale : P.pale,
            fontSize: 12.4
          });

          const leftDim = stepFocus === "regret" && !hKey;
          const leftG = S.el("g", { opacity: leftDim ? 0.55 : 1 });

          if (!isTS) {
            /* --- UCB1 Vertical Confidence Interval Bench --- */
            const ux = 108, uy = 208, uw = 674, uh = 418;
            const yMin = 0, yMax = 1.60;
            const sy = v => uy + uh - ((S.clamp(v, yMin, yMax) - yMin) / (yMax - yMin)) * uh;

            leftG.appendChild(S.el("rect", {
              x: 54, y: uy - 8, width: 736, height: uh + 106, rx: 12,
              fill: "#FAFBFD", stroke: hKey === "ucb" ? P.brand : "#E2E8F0",
              "stroke-width": hKey === "ucb" ? 2.0 : 1.1
            }));

            [0.0, 0.4, 0.8, 1.2, 1.6].forEach(yv => {
              const yy = sy(yv);
              leftG.appendChild(S.el("line", {
                x1: ux, y1: yy, x2: ux + uw, y2: yy,
                stroke: yv === 0 ? P.slate : "#E5E7EB", "stroke-width": yv === 0 ? 1.5 : 1,
                "stroke-dasharray": yv === 0 ? undefined : "4 4"
              }));
              leftG.appendChild(S.el("text", {
                x: ux - 10, y: yy + 4.5, fill: P.subtle, "font-size": 12.2, "text-anchor": "end"
              }, yv.toFixed(1)));
            });
            leftG.appendChild(S.el("line", { x1: ux, y1: uy, x2: ux, y2: uy + uh, stroke: P.slate, "stroke-width": 1.5 }));

            // Optimal true mean reference line across all arms
            const optY = sy(OPT_MEAN);
            leftG.appendChild(S.el("line", {
              x1: ux, y1: optY, x2: ux + uw, y2: optY,
              stroke: P.gold, "stroke-width": 1.4, "stroke-dasharray": "6 4", opacity: 0.72
            }));
            S.mathLabel(leftG, {
              x: ux + uw - 4, y: optY - 12, w: 124, h: 22,
              tex: `q^\\star(a^\\star) = ${OPT_MEAN.toFixed(2)}`, size: 12, color: P.gold, anchor: "end"
            });

            const colW = uw / K_ARMS;
            for (let a = 0; a < K_ARMS; a++) {
              const cx = ux + colW * (a + 0.5);
              const qHat = sim.qU[a];
              const bonus = sim.ucbBonuses[a];
              const ucbVal = qHat + bonus;
              const loVal = Math.max(0.02, qHat - bonus * 0.55);
              const hiVal = Math.min(yMax - 0.02, ucbVal);
              const isWin = a === sim.lastActU;
              const isOpt = a === OPT_ARM;

              if (isWin) {
                leftG.appendChild(S.el("rect", {
                  x: cx - 50, y: uy + 4, width: 100, height: uh - 8, rx: 9,
                  fill: P.pale, "fill-opacity": 0.75
                }));
              }

              // Shaded confidence band
              leftG.appendChild(S.el("rect", {
                x: cx - 15, y: sy(hiVal), width: 30, height: Math.max(4, sy(loVal) - sy(hiVal)), rx: 6,
                fill: isWin ? P.teal : P.brand, "fill-opacity": isWin ? 0.22 : 0.14
              }));
              leftG.appendChild(S.el("line", {
                x1: cx, y1: sy(hiVal), x2: cx, y2: sy(loVal),
                stroke: isWin ? P.teal : P.brand, "stroke-width": 3.2
              }));
              // Upper confidence cap
              leftG.appendChild(S.el("line", {
                x1: cx - 22, y1: sy(hiVal), x2: cx + 22, y2: sy(hiVal),
                stroke: isWin ? P.teal : P.brand, "stroke-width": 3.4, "stroke-linecap": "round"
              }));
              leftG.appendChild(S.el("line", {
                x1: cx - 14, y1: sy(loVal), x2: cx + 14, y2: sy(loVal),
                stroke: P.slate, "stroke-width": 1.8
              }));

              // True mean gold diamond
              const ty = sy(ARM_MEANS[a]);
              leftG.appendChild(S.el("polygon", {
                points: `${cx - 24},${ty - 5.5} ${cx - 18.5},${ty} ${cx - 24},${ty + 5.5} ${cx - 29.5},${ty}`,
                fill: isOpt ? P.gold : P.goldLight, stroke: P.white, "stroke-width": 1.2
              }));

              // Empirical mean Q_t(a) circle
              leftG.appendChild(S.el("circle", {
                cx, cy: sy(qHat), r: 7.2,
                fill: P.brand, stroke: P.white, "stroke-width": 2.1
              }));

              // Upper bound numeric tag
              S.mathLabel(leftG, {
                x: cx, y: Math.max(uy + 14, sy(hiVal) - 14), w: 96, h: 22,
                tex: ucbVal.toFixed(2), size: 12.2, color: isWin ? P.teal : P.slate
              });

              // Arm label + pull share bar below axis
              S.richText(leftG, {
                x: cx - 50, y: uy + uh + 8, w: 100, h: 24,
                text: isOpt ? `臂 $${a + 1}$ ($a^\\star$)` : `臂 $${a + 1}$`,
                fontSize: 13.5, weight: 800, color: isOpt ? P.gold : P.navy, align: "center"
              });
              const bw = 96;
              const frac = sim.t > 0 ? sim.nU[a] / sim.t : 0;
              leftG.appendChild(S.el("rect", { x: cx - bw / 2, y: uy + uh + 36, width: bw, height: 11, rx: 4, fill: "#E2E8F0" }));
              leftG.appendChild(S.el("rect", {
                x: cx - bw / 2, y: uy + uh + 36, width: Math.max(3, bw * frac), height: 11, rx: 4,
                fill: isOpt ? P.gold : P.brand
              }));
              S.mathLabel(leftG, {
                x: cx, y: uy + uh + 64, w: 110, h: 22,
                tex: `N=${sim.nU[a]}`, size: 12.2, color: P.slate
              });
            }
          } else {
            /* --- Thompson Sampling Horizontal Posterior Gaussian Bell Curves --- */
            const tx = 148, ty0 = 212, tw = 616, rowH = 92;
            const xMin = 0.0, xMax = 1.25;
            const sx = v => tx + ((S.clamp(v, xMin, xMax) - xMin) / (xMax - xMin)) * tw;

            leftG.appendChild(S.el("rect", {
              x: 54, y: 200, width: 736, height: 524, rx: 12,
              fill: "#FAFBFD", stroke: hKey === "ts" ? P.teal : "#E2E8F0",
              "stroke-width": hKey === "ts" ? 2.0 : 1.1
            }));

            // Shared vertical gridlines for reward axis theta
            [0.0, 0.25, 0.50, 0.75, 1.00, 1.25].forEach(xv => {
              const xx = sx(xv);
              leftG.appendChild(S.el("line", {
                x1: xx, y1: ty0 + 4, x2: xx, y2: ty0 + K_ARMS * rowH + 6,
                stroke: "#E5E7EB", "stroke-width": 1, "stroke-dasharray": "4 4"
              }));
              leftG.appendChild(S.el("text", {
                x: xx, y: ty0 + K_ARMS * rowH + 24, fill: P.subtle, "font-size": 12.2, "text-anchor": "middle"
              }, xv.toFixed(2)));
            });
            S.richText(leftG, {
              x: tx + tw / 2 - 130, y: ty0 + K_ARMS * rowH + 28, w: 260, h: 24,
              text: "后验均值估计 $\\theta_a$ 与采样点 $\\tilde{\\theta}_a$",
              fontSize: 12.5, weight: 700, color: P.muted, align: "center"
            });

            // Winning sample dashed guide line
            if (sim.lastActT >= 0) {
              const winTh = sim.tsSamples[sim.lastActT];
              const wx = sx(winTh);
              leftG.appendChild(S.el("line", {
                x1: wx, y1: ty0 + 4, x2: wx, y2: ty0 + K_ARMS * rowH + 6,
                stroke: P.teal, "stroke-width": 1.8, "stroke-dasharray": "5 4", opacity: 0.7
              }));
            }

            const armColors = [P.slate, P.brand, "#4F46E5", P.teal, P.gold];
            for (let a = 0; a < K_ARMS; a++) {
              const baseY = ty0 + (a + 1) * rowH - 14;
              const mu = sim.postMean[a];
              const sd = Math.max(0.035, sim.postStd[a]);
              const isWin = a === sim.lastActT;
              const isOpt = a === OPT_ARM;
              const col = isOpt ? P.teal : armColors[a];

              // Row highlight for winning sampled arm
              if (isWin) {
                leftG.appendChild(S.el("rect", {
                  x: 62, y: baseY - 68, width: 720, height: 80, rx: 9,
                  fill: P.tealPale, "fill-opacity": 0.65
                }));
              }

              // Baseline
              leftG.appendChild(S.el("line", {
                x1: tx, y1: baseY, x2: tx + tw, y2: baseY, stroke: "#CBD5E1", "stroke-width": 1.2
              }));

              // Smooth Gaussian posterior curve (peak capped softly while sharpening with N)
              const peakH = Math.min(60, 22 + 8.5 / sd * 0.25);
              const nPts = 64;
              const pts = [];
              for (let i = 0; i <= nPts; i++) {
                const xv = xMin + (i / nPts) * (xMax - xMin);
                const z = (xv - mu) / sd;
                const hVal = peakH * Math.exp(-0.5 * z * z);
                pts.push([sx(xv), baseY - hVal]);
              }
              const dArea = `M ${tx.toFixed(1)} ${baseY.toFixed(1)} `
                + pts.map(pt => `L ${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`).join(" ")
                + ` L ${(tx + tw).toFixed(1)} ${baseY.toFixed(1)} Z`;
              const dStroke = pts.map((pt, i) => `${i === 0 ? "M" : "L"} ${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`).join(" ");

              leftG.appendChild(S.el("path", { d: dArea, fill: col, "fill-opacity": isWin ? 0.26 : 0.14 }));
              leftG.appendChild(S.el("path", { d: dStroke, fill: "none", stroke: col, "stroke-width": isWin ? 2.8 : 2.1 }));

              // True mean gold tick
              const gxTrue = sx(ARM_MEANS[a]);
              leftG.appendChild(S.el("line", {
                x1: gxTrue, y1: baseY - 46, x2: gxTrue, y2: baseY,
                stroke: P.gold, "stroke-width": 1.5, "stroke-dasharray": "4 3", opacity: 0.78
              }));

              // Sampled point tilde{theta}_a
              const th = sim.tsSamples[a];
              const thX = sx(th);
              leftG.appendChild(S.el("circle", {
                cx: thX, cy: baseY, r: isWin ? 7.2 : 5.2,
                fill: isWin ? P.teal : P.white, stroke: isWin ? P.white : col, "stroke-width": 2.2
              }));
              if (isWin) {
                S.mathLabel(leftG, {
                  x: S.clamp(thX, tx + 44, tx + tw - 44), y: baseY - peakH - 10, w: 112, h: 22,
                  tex: `\\tilde{\\theta}_{${a + 1}} = ${th.toFixed(2)}`, size: 12.2, color: P.teal, bg: P.white, rx: 4
                });
              }

              // Left arm label
              S.richText(leftG, {
                x: 64, y: baseY - 52, w: 78, h: 24,
                text: isOpt ? `臂 $${a + 1}$ ($a^\\star$)` : `臂 $${a + 1}$`,
                fontSize: 13.5, weight: 800, color: isOpt ? P.gold : P.navy
              });
              S.mathLabel(leftG, {
                x: 64, y: baseY - 16, w: 80, h: 22,
                tex: `N=${sim.nT[a]}`, size: 12, color: P.slate, anchor: "start"
              });
            }
          }
          g.appendChild(leftG);

          // Compact decision summary strip under left panel
          g.appendChild(S.el("rect", {
            x: 54, y: 730, width: 736, height: 32, rx: 8,
            fill: "#F8FAFC", stroke: "#E2E8F0", "stroke-width": 1.1
          }));
          const leftFooter = isTS
            ? `高斯后验：$a_t = \\arg\\max_a \\tilde{\\theta}_a$（最优臂 $4$ 已被采样 $${sim.nT[OPT_ARM]}$ 次，占比 $${sim.t ? Math.round(sim.nT[OPT_ARM] / sim.t * 100) : 0}\\%$）`
            : `乐观上界：$A_t = \\arg\\max_a [Q_t(a) + c\\sqrt{\\ln t / N_t(a)}]$（最优臂 $4$ 已拉动 $${sim.nU[OPT_ARM]}$ 次，占比 $${sim.t ? Math.round(sim.nU[OPT_ARM] / sim.t * 100) : 0}\\%$）`;
          S.richText(g, {
            x: 68, y: 734, w: 710, h: 24,
            text: leftFooter, fontSize: 12.8, weight: 700, color: P.slate
          });

          /* ---------- VERTICAL DIVIDER ---------- */
          g.appendChild(S.el("line", {
            x1: 814, y1: 158, x2: 814, y2: 758, stroke: P.rule, "stroke-width": 1.2
          }));

          /* ---------- RIGHT STAGE (x: 838..1552): Simultaneous Regret Comparison ---------- */
          const rx = 838, rw = 714;
          S.richText(g, {
            x: rx, y: 154, w: 480, h: 30,
            text: "同随机种子累积遗憾对比 $L_t = \\sum_{s=1}^t \\Delta_{A_s}$",
            fontSize: 17.5, weight: 800, color: P.navy
          });
          mathPill(g, S, {
            x: rx + rw, y: 169, anchor: "end", w: 182, h: 26,
            text: `已推演 $t = ${sim.t} / ${B2_MAX_T}$`,
            color: P.teal, bg: P.tealPale, fontSize: 12.6
          });

          // Custom frameless high-precision SVG regret plot
          const cpx = rx + 54, cpy = 206, cpw = rw - 72, cph = 330;
          const xMaxPlot = Math.max(45, sim.t);
          const curLR = LAI_ROBBINS_C * Math.log(Math.max(1, sim.t));
          const yMaxPlot = Math.max(18, sim.regE, sim.regU, sim.regT, curLR) * 1.14;
          const csx = v => cpx + (v / xMaxPlot) * cpw;
          const csy = v => cpy + cph - (S.clamp(v, 0, yMaxPlot) / yMaxPlot) * cph;

          g.appendChild(S.el("rect", {
            x: rx, y: cpy - 8, width: rw, height: cph + 50, rx: 12,
            fill: P.white, stroke: stepFocus === "regret" ? P.brand : "#CBD5E1",
            "stroke-width": stepFocus === "regret" ? 1.8 : 1.2
          }));

          // Grid & Ticks
          for (let i = 0; i <= 4; i++) {
            const frac = i / 4;
            const yv = frac * yMaxPlot;
            const yy = csy(yv);
            g.appendChild(S.el("line", { x1: cpx, y1: yy, x2: cpx + cpw, y2: yy, stroke: "#F1F5F9", "stroke-width": 1 }));
            g.appendChild(S.el("text", { x: cpx - 8, y: yy + 4, fill: P.subtle, "font-size": 12, "text-anchor": "end" }, yv.toFixed(0)));
          }
          for (let i = 0; i <= 4; i++) {
            const xv = Math.round((i / 4) * xMaxPlot);
            const xx = csx(xv);
            g.appendChild(S.el("line", { x1: xx, y1: cpy, x2: xx, y2: cpy + cph, stroke: "#F8FAFC", "stroke-width": 1 }));
            g.appendChild(S.el("text", { x: xx, y: cpy + cph + 18, fill: P.subtle, "font-size": 12, "text-anchor": "middle" }, String(xv)));
          }
          g.appendChild(S.el("line", { x1: cpx, y1: cpy, x2: cpx, y2: cpy + cph, stroke: P.slate, "stroke-width": 1.5 }));
          g.appendChild(S.el("line", { x1: cpx, y1: cpy + cph, x2: cpx + cpw, y2: cpy + cph, stroke: P.slate, "stroke-width": 1.5 }));
          g.appendChild(S.el("text", { x: cpx + cpw / 2, y: cpy + cph + 35, fill: P.muted, "font-size": 12.8, "font-weight": 600, "text-anchor": "middle" }, "交互轮数 t"));
          g.appendChild(S.el("text", {
            x: rx + 16, y: cpy + cph / 2, fill: P.muted, "font-size": 12.8, "font-weight": 600,
            "text-anchor": "middle", transform: `rotate(-90 ${rx + 16} ${cpy + cph / 2})`
          }, "累积遗憾"));

          const seriesList = [
            { key: "lr", pts: sim.histLR, color: P.gold, width: 2.3, dashed: true, label: "Lai–Robbins 对数下界" },
            { key: "eps", pts: sim.histE, color: P.red, width: 3.1, dashed: false, label: `$\\varepsilon$-贪心 ($\\varepsilon=${params.eps.toFixed(2)}$)` },
            { key: "ucb", pts: sim.histU, color: P.brand, width: 3.1, dashed: false, label: `UCB1 ($c=${params.c.toFixed(1)}$)` },
            { key: "ts", pts: sim.histT, color: P.teal, width: 3.1, dashed: false, label: "Thompson Sampling" }
          ];

          seriesList.forEach(s => {
            const dim = hKey && hKey !== s.key;
            const hot = hKey === s.key;
            const pts = s.pts;
            if (pts.length >= 2) {
              const stride = Math.max(1, Math.floor(pts.length / 160));
              const dParts = [];
              for (let i = 0; i < pts.length; i += stride) {
                dParts.push(`${i === 0 ? "M" : "L"} ${csx(pts[i][0]).toFixed(1)} ${csy(pts[i][1]).toFixed(1)}`);
              }
              const last = pts[pts.length - 1];
              dParts.push(`L ${csx(last[0]).toFixed(1)} ${csy(last[1]).toFixed(1)}`);
              g.appendChild(S.el("path", {
                d: dParts.join(" "), fill: "none", stroke: s.color,
                "stroke-width": hot ? s.width + 1.4 : s.width,
                "stroke-dasharray": s.dashed ? "7 5" : undefined,
                "stroke-linecap": "round", "stroke-linejoin": "round",
                opacity: dim ? 0.22 : 1
              }));
              g.appendChild(S.el("circle", {
                cx: csx(last[0]), cy: csy(last[1]), r: hot ? 5.8 : 4.2,
                fill: s.color, stroke: P.white, "stroke-width": 1.4, opacity: dim ? 0.25 : 1
              }));
            }
          });

          // Clean KaTeX Legend top-left inside plot
          const legX = cpx + 14, legY = cpy + 10;
          g.appendChild(S.el("rect", {
            x: legX - 6, y: legY - 4, width: 236, height: 100, rx: 8,
            fill: "rgba(255,255,255,0.92)", stroke: "#E2E8F0", "stroke-width": 1
          }));
          [seriesList[1], seriesList[2], seriesList[3], seriesList[0]].forEach((s, idx) => {
            const ly = legY + 12 + idx * 23;
            g.appendChild(S.el("line", {
              x1: legX + 4, y1: ly, x2: legX + 26, y2: ly,
              stroke: s.color, "stroke-width": 3, "stroke-dasharray": s.dashed ? "5 3" : undefined
            }));
            S.richText(g, {
              x: legX + 34, y: ly - 10, w: 192, h: 22,
              text: s.label, fontSize: 12.2, weight: 700, color: P.ink
            });
          });

          // --- Bottom Right (y: 594..762): Live Quantitative Comparison Bars ---
          S.richText(g, {
            x: rx, y: 592, w: 460, h: 26,
            text: "实时定量对照：累积遗憾 $L_t$ 与最优臂选中占比",
            fontSize: 15.2, weight: 800, color: P.navy
          });
          const compRows = [
            { key: "eps", name: "$\\varepsilon$-贪心", reg: sim.regE, optR: sim.t ? sim.nE[OPT_ARM] / sim.t : 0, col: P.red, bg: P.redPale, tag: "线性 $\\Theta(t)$" },
            { key: "ucb", name: "UCB1", reg: sim.regU, optR: sim.t ? sim.nU[OPT_ARM] / sim.t : 0, col: P.brand, bg: P.pale, tag: "对数 $\\mathcal{O}(\\ln t)$" },
            { key: "ts", name: "Thompson", reg: sim.regT, optR: sim.t ? sim.nT[OPT_ARM] / sim.t : 0, col: P.teal, bg: P.tealPale, tag: "后验对数" },
            { key: "lr", name: "Lai–Robbins", reg: curLR, optR: null, col: P.gold, bg: P.goldPale, tag: `$C_{\\mathrm{LR}}=${LAI_ROBBINS_C.toFixed(2)}$` }
          ];
          const maxBarReg = Math.max(10, sim.regE, sim.regU, sim.regT, curLR);
          compRows.forEach((rw, idx) => {
            const ry = 622 + idx * 35;
            const hot = hKey === rw.key;
            g.appendChild(S.el("rect", {
              x: rx, y: ry, width: 714, height: 30, rx: 7,
              fill: rw.bg, "fill-opacity": hot ? 0.95 : 0.62,
              stroke: hot ? rw.col : "none", "stroke-width": 1.5
            }));
            S.richText(g, {
              x: rx + 12, y: ry + 4, w: 120, h: 22,
              text: rw.name, fontSize: 13.2, weight: 800, color: P.navy
            });
            // Proportional regret bar
            const bx0 = rx + 136, bwMax = 240;
            g.appendChild(S.el("rect", { x: bx0, y: ry + 9, width: bwMax, height: 12, rx: 4, fill: "rgba(255,255,255,0.85)" }));
            g.appendChild(S.el("rect", {
              x: bx0, y: ry + 9, width: Math.max(3, bwMax * S.clamp(rw.reg / maxBarReg, 0, 1)), height: 12, rx: 4,
              fill: rw.col
            }));
            S.mathLabel(g, {
              x: rx + 448, y: ry + 15, w: 84, h: 22,
              tex: `L_t=${rw.reg.toFixed(1)}`, size: 12.6, color: rw.col, anchor: "end"
            });
            S.richText(g, {
              x: rx + 462, y: ry + 5, w: 118, h: 22,
              text: rw.optR !== null ? `最优臂 $${(rw.optR * 100).toFixed(0)}\\%$` : "信息论基准",
              fontSize: 12.2, weight: 700, color: P.slate, align: "center"
            });
            S.richText(g, {
              x: rx + 586, y: ry + 5, w: 118, h: 22,
              text: rw.tag, fontSize: 12, weight: 700, color: P.muted, align: "right"
            });
          });

          /* ---------- BOTTOM LINKED EQUATION STRIP ---------- */
          S.linkedEq(g, {
            x: 54, y: 774, w: 1496, h: 60, fontSize: 16, ctx,
            tokens: [
              { text: "UCB1：", w: 72 },
              { tex: "Q_t(a) + c\\sqrt{\\tfrac{\\ln t}{N_t(a)}}", key: "ucb", color: P.brand, bg: P.pale, w: 228 },
              { text: "TS：", w: 46 },
              { tex: "\\tilde{\\theta}_a \\sim \\mathcal{N}(\\mu_a, \\tau_a^2)", key: "ts", color: P.teal, bg: P.tealPale, w: 196 },
              { text: "下界：", w: 62 },
              { tex: "\\liminf \\tfrac{L_t}{\\ln t} \\ge \\sum_{\\Delta_a>0} \\tfrac{\\Delta_a}{D_{\\mathrm{KL}}(q^\\star(a)\\,\\|\\,q^\\star(a^\\star))}", key: "lr", color: P.gold, bg: P.goldPale, w: 396 }
            ]
          });
        }
      },

      /* ====================================================================
         Beat 3 (证明): Hoeffding 浓度不等式与 UCB1 次优臂拉动上界
         ==================================================================== */
      {
        tag: "证明",
        title: "Hoeffding 浓度不等式与 UCB1 次优臂拉动上界",
        shortTitle: "Hoeffding 与次优臂上界",
        core: "样本均值 $\\hat{\\mu}_n$ 越过真值 $\\delta$ 的概率受 $e^{-2n\\delta^2}$ 指数压制；当 $n$ 跨过临界阈值 $n_{\\mathrm{crit}} = \\lceil \\frac{2\\ln t}{\\Delta_a^2} \\rceil$ 后，次优臂上界严格低于 $q^\\star(a^\\star)$",
        caption: "拖动左下方滑柄直接改变次优臂拉动次数 $n = N_t(a)$，观察经验均值密度收窄、红色 Hoeffding 尾部指数塌缩以及右侧三步几何证明同步验证。",
        steps: [
          {
            short: "有限样本下的均值分布与置信半径",
            focus: "finite",
            duration: 7.0,
            caption: "当拉动次数 $n = N_t(a)$ 较小时，样本均值 $\\hat{\\mu}_n$ 分布宽阔，越过最优均值 $q^\\star(a^\\star)$ 的红色尾面积显著，置信半径 $r_t(n) = \\sqrt{\\frac{2\\ln t}{n}}$ 仍大于臂间隙 $\\Delta_a$。",
            onEnter(sim, params) {
              params.t = 150;
              params.gap = 0.42;
              syncDockSlider(0, 150, "t = 150");
              syncDockSlider(1, 0.42, "0.42");
              sim.nFloat = 5;
              sim.userDragged = false;
              sim.dragHold = 0;
            }
          },
          {
            short: "增加拉动次数压窄尾部概率",
            focus: "shrink",
            duration: 7.0,
            caption: "随着拉动次数 $n$ 增大，样本均值分布按 $1/\\sqrt{n}$ 迅速收窄，红色 Hoeffding 尾部上界 $e^{-2n\\Delta_a^2}$ 呈指数下降，置信上界 $q^\\star(a) + r_t(n)$ 持续向左回缩。",
            onEnter(sim, params) {
              params.t = 150;
              params.gap = 0.42;
              syncDockSlider(0, 150, "t = 150");
              syncDockSlider(1, 0.42, "0.42");
              sim.nFloat = 12;
              sim.userDragged = false;
              sim.dragHold = 0;
            }
          },
          {
            short: "跨越临界次数 $n_{\\mathrm{crit}}$ 淘汰次优臂",
            focus: "cross",
            duration: 7.5,
            caption: "当 $n$ 跨过 $n_{\\mathrm{crit}} = \\lceil \\frac{2\\ln t}{\\Delta_a^2} \\rceil$ 时，单半径已小于 $\\Delta_a$ 且尾概率降至 $t^{-4}$；继续跨过 $\\frac{8\\ln t}{\\Delta_a^2}$ 实现双半径彻底分离，导出 $\\mathbb{E}[N_T(a)] \\le \\frac{8\\ln T}{\\Delta_a^2} + 1 + \\frac{\\pi^2}{3}$。",
            onEnter(sim, params) {
              const st = computeBeat3Stats(45, params.t, params.gap);
              sim.nFloat = Math.max(20, st.nCrit - 12);
              sim.userDragged = false;
              sim.dragHold = 0;
            }
          },
          {
            short: "拖动拉动次数与臂间隙验证",
            focus: "free",
            duration: 7.0,
            caption: "直接拖动左下方圆柄调节拉动次数 $n$，或拖动总轮数 $t$ 与臂间隙 $\\Delta_a$，检验缩小间隙 $\\Delta_a$ 如何按 $1/\\Delta_a^2$ 平方级拉高所需拉动阈值。",
            onEnter(sim, params) {
              const st = computeBeat3Stats(sim.nFloat, params.t, params.gap);
              if (sim.nFloat < 10) sim.nFloat = st.nCrit;
              sim.userDragged = false;
            }
          }
        ],
        controls: [
          {
            id: "t",
            type: "slider",
            label: "总轮数 $t$",
            min: 30, max: 600, step: 10, default: 150,
            format: v => "t = " + v
          },
          {
            id: "gap",
            type: "slider",
            label: "臂间隙 $\\Delta_a$",
            min: 0.22, max: 0.55, step: 0.01, default: 0.42,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "jumpCrit",
            type: "button",
            label: "定位至 $n_{\\mathrm{crit}}$",
            tone: "teal",
            onClick: (p, sim, h) => {
              if (!sim) return;
              const st = computeBeat3Stats(10, p.t, p.gap);
              sim.nFloat = st.nCrit;
              sim.userDragged = true;
              h.rerender();
            }
          },
          {
            id: "jumpUcb",
            type: "button",
            label: "定位至 $\\lceil 8\\ln t / \\Delta_a^2 \\rceil$",
            tone: "gold",
            onClick: (p, sim, h) => {
              if (!sim) return;
              const st = computeBeat3Stats(10, p.t, p.gap);
              sim.nFloat = st.nUcb;
              sim.userDragged = true;
              h.rerender();
            }
          }
        ],
        sim: {
          init() {
            const sim = createBeat3Sim();
            sim.nFloat = 36;
            return sim;
          },
          step(sim, dt, params, stepInfo) {
            if (!sim) return;
            const safeDt = Math.min(0.05, Math.max(0.001, dt));
            const focus = (stepInfo && stepInfo.stepFocus) || "free";
            const stepT = (stepInfo && stepInfo.stepT) || 0;
            if (sim.userDragged) return;

            const st = computeBeat3Stats(sim.nFloat, params.t, params.gap);
            if (focus === "finite") {
              // Calm oscillation / slow rise in small-n regime (5 -> 16)
              const target = 5 + 11 * easeInOut(stepT);
              sim.nFloat += (target - sim.nFloat) * (1 - Math.exp(-safeDt * 4.5));
            } else if (focus === "shrink") {
              // Calm glide from 12 toward nCrit
              const target = 12 + (st.nCrit - 12) * easeInOut(stepT);
              sim.nFloat += (target - sim.nFloat) * (1 - Math.exp(-safeDt * 4.5));
            } else if (focus === "cross") {
              // Glide smoothly across nCrit and past nUcb
              const startN = Math.max(20, st.nCrit - 12);
              const endN = Math.min(st.nMax - 12, st.nUcb + 22);
              const target = startN + (endN - startN) * easeInOut(stepT);
              sim.nFloat += (target - sim.nFloat) * (1 - Math.exp(-safeDt * 4.2));
            }
          }
        },
        render(g, progress, params, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const sim = ctx.sim || createBeat3Sim();
          const hKey = ctx.hoverKey || null;
          const stepFocus = ctx.isThumbnail ? "free" : (ctx.stepFocus || "free");
          const t = params.t;
          const gap = params.gap;

          const baseSt = computeBeat3Stats(sim.nFloat, t, gap);
          const n = Math.round(S.clamp(sim.nFloat, 2, baseSt.nMax));
          const st = computeBeat3Stats(n, t, gap);

          const singleSeparated = n >= st.nCrit;
          const doubleSeparated = n >= st.nUcb;

          /* ---------- LEFT STAGE (x: 52..852): Empirical Mean Density + Draggable n Rail ---------- */
          S.richText(g, {
            x: 54, y: 154, w: 500, h: 30,
            text: `次优臂样本均值 $\\hat{\\mu}_n$ 密度与 Hoeffding 尾部（$n = ${n}$）`,
            fontSize: 17.5, weight: 800, color: P.navy
          });

          const statusText = doubleSeparated
            ? "双半径分离 $2r_t(n) < \\Delta_a$ · 淘汰次优臂"
            : singleSeparated
              ? "已跨过 $n_{\\mathrm{crit}}$ · 单侧上界低于 $q^\\star(a^\\star)$"
              : "置信上界仍越过 $q^\\star(a^\\star)$ · 需继续探索";
          mathPill(g, S, {
            x: 850, y: 169, anchor: "end", w: 282, h: 27,
            text: statusText,
            color: doubleSeparated ? P.green : singleSeparated ? P.teal : P.red,
            bg: doubleSeparated ? P.greenPale : singleSeparated ? P.tealPale : P.redPale,
            fontSize: 12.2
          });

          // --- Probability Density Plot (y: 204..544) ---
          const dx = 94, dy = 216, dw = 744, dh = 304;
          const xMin = 0.0, xMax = 1.32;
          const sx = v => dx + ((S.clamp(v, xMin, xMax) - xMin) / (xMax - xMin)) * dw;
          const baseY = dy + dh;

          g.appendChild(S.el("rect", {
            x: 54, y: dy - 16, width: 798, height: dh + 58, rx: 12,
            fill: "#FAFBFD", stroke: hKey === "tail" ? P.red : "#E2E8F0",
            "stroke-width": hKey === "tail" ? 1.8 : 1.1
          }));

          // Subtle vertical reference ticks on reward axis
          [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2].forEach(xv => {
            const xx = sx(xv);
            g.appendChild(S.el("line", {
              x1: xx, y1: dy + 42, x2: xx, y2: baseY,
              stroke: "#EEF2F6", "stroke-width": 1
            }));
            g.appendChild(S.el("text", {
              x: xx, y: baseY + 18, fill: P.subtle, "font-size": 12, "text-anchor": "middle"
            }, xv.toFixed(1)));
          });
          g.appendChild(S.el("line", { x1: dx, y1: baseY, x2: dx + dw, y2: baseY, stroke: P.slate, "stroke-width": 1.6 }));

          // Exact Hoeffding sub-Gaussian density envelope: exp(-2 n (x - qSub)^2)
          // Visual peak height scales calmly with sqrt(n) while staying inside plot height
          const peakPx = Math.min(206, 62 + 24 * Math.sqrt(n) * 0.65);
          const evalH = xv => peakPx * Math.exp(-2 * n * (xv - st.qSub) * (xv - st.qSub));

          const nPts = 140;
          const curvePts = [];
          const tailPts = [];
          for (let i = 0; i <= nPts; i++) {
            const xv = xMin + (i / nPts) * (xMax - xMin);
            const yPx = baseY - evalH(xv);
            curvePts.push([sx(xv), yPx]);
            if (xv >= st.qOpt) {
              tailPts.push([sx(xv), yPx]);
            }
          }

          // Main density fill & outline
          const fullFillD = `M ${dx.toFixed(1)} ${baseY.toFixed(1)} `
            + curvePts.map(pt => `L ${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`).join(" ")
            + ` L ${(dx + dw).toFixed(1)} ${baseY.toFixed(1)} Z`;
          const fullStrokeD = curvePts.map((pt, i) => `${i === 0 ? "M" : "L"} ${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`).join(" ");

          g.appendChild(S.el("path", { d: fullFillD, fill: P.brandLight, "fill-opacity": 0.14 }));
          g.appendChild(S.el("path", { d: fullStrokeD, fill: "none", stroke: P.brand, "stroke-width": 2.8 }));

          // Shaded Crimson Hoeffding Tail Area {x >= q*(a*)}
          if (tailPts.length >= 2) {
            const xOptPx = sx(st.qOpt);
            const yOptPx = baseY - evalH(st.qOpt);
            const tailFillD = `M ${xOptPx.toFixed(1)} ${baseY.toFixed(1)} L ${xOptPx.toFixed(1)} ${yOptPx.toFixed(1)} `
              + tailPts.map(pt => `L ${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`).join(" ")
              + ` L ${(dx + dw).toFixed(1)} ${baseY.toFixed(1)} Z`;
            g.appendChild(S.el("path", {
              d: tailFillD,
              fill: P.redLight, "fill-opacity": hKey === "tail" ? 0.52 : 0.34,
              stroke: P.red, "stroke-width": 1.6
            }));
          }

          // Vertical markers for q*(a) and q*(a*)
          const xSub = sx(st.qSub);
          const xOpt = sx(st.qOpt);
          g.appendChild(S.el("line", {
            x1: xSub, y1: dy + 46, x2: xSub, y2: baseY,
            stroke: P.brand, "stroke-width": 2, "stroke-dasharray": "5 4"
          }));
          g.appendChild(S.el("line", {
            x1: xOpt, y1: dy + 16, x2: xOpt, y2: baseY,
            stroke: P.gold, "stroke-width": 2.4, "stroke-dasharray": "6 4"
          }));

          // Labels for q*(a) and q*(a*)
          S.mathLabel(g, {
            x: xSub, y: baseY + 31, w: 124, h: 24,
            tex: `q^\\star(a)=${st.qSub.toFixed(2)}`, size: 12.6, color: P.brand, bg: "#FAFBFD"
          });
          S.mathLabel(g, {
            x: xOpt, y: baseY + 31, w: 132, h: 24,
            tex: `q^\\star(a^\\star)=${st.qOpt.toFixed(2)}`, size: 12.6, color: P.gold, bg: "#FAFBFD"
          });

          // Gap double-arrow Delta_a between q*(a) and q*(a*)
          const gapY = dy + 72;
          g.appendChild(S.el("line", {
            x1: xSub + 4, y1: gapY, x2: xOpt - 4, y2: gapY,
            stroke: P.gold, "stroke-width": 2.0,
            "marker-start": "url(#arr-gold)", "marker-end": "url(#arr-gold)"
          }));
          S.mathLabel(g, {
            x: (xSub + xOpt) / 2, y: gapY - 14, w: 122, h: 22,
            tex: `\\Delta_a = ${gap.toFixed(2)}`, size: 13, color: P.gold, bg: "#FAFBFD", rx: 4
          });

          // Animated Confidence Radius Bracket: q*(a) -> q*(a) + r_t(n)
          const ucbVal = st.qSub + st.radius;
          const ucbX = sx(Math.min(xMax - 0.01, ucbVal));
          const radY = dy + 24;
          const radCol = singleSeparated ? P.teal : P.red;
          g.appendChild(S.el("line", {
            x1: xSub, y1: radY, x2: ucbX, y2: radY,
            stroke: radCol, "stroke-width": 3.4, "stroke-linecap": "round"
          }));
          g.appendChild(S.el("line", { x1: xSub, y1: radY - 7, x2: xSub, y2: radY + 7, stroke: radCol, "stroke-width": 2.4 }));
          g.appendChild(S.el("line", { x1: ucbX, y1: radY - 8, x2: ucbX, y2: radY + 8, stroke: radCol, "stroke-width": 2.8 }));
          g.appendChild(S.el("circle", { cx: ucbX, cy: radY, r: 5.2, fill: radCol, stroke: P.white, "stroke-width": 1.6 }));

          S.mathLabel(g, {
            x: S.clamp((xSub + ucbX) / 2, dx + 94, dx + dw - 94), y: radY - 17, w: 204, h: 24,
            tex: `r_t(n) = \\sqrt{\\tfrac{2\\ln t}{n}} = ${st.radius.toFixed(3)}`,
            size: 12.6, color: radCol, bg: "#FAFBFD", rx: 4
          });

          // Optional double-radius marker 2 r_t(n) (subtle dashed tick showing full UCB1 proof criterion)
          const ucb2Val = st.qSub + 2 * st.radius;
          if (ucb2Val <= xMax - 0.02) {
            const ucb2X = sx(ucb2Val);
            g.appendChild(S.el("line", {
              x1: ucbX, y1: radY, x2: ucb2X, y2: radY,
              stroke: doubleSeparated ? P.green : P.subtle, "stroke-width": 1.6, "stroke-dasharray": "4 3"
            }));
            g.appendChild(S.el("circle", {
              cx: ucb2X, cy: radY, r: 3.8, fill: doubleSeparated ? P.green : P.subtle
            }));
            if (ucb2X - ucbX > 42) {
              S.mathLabel(g, {
                x: S.clamp(ucb2X, dx + 60, dx + dw - 54), y: radY + 18, w: 112, h: 20,
                tex: "q^\\star + 2r_t", size: 11.4, color: doubleSeparated ? P.green : P.subtle
              });
            }
          }

          // Tail probability callout pill inside right side of plot
          const tailBoxX = Math.min(dx + dw - 186, Math.max(xOpt + 16, dx + dw - 210));
          g.appendChild(S.el("rect", {
            x: tailBoxX, y: dy + 118, width: 176, height: 64, rx: 9,
            fill: P.white, stroke: P.red, "stroke-opacity": 0.45, "stroke-width": 1.3
          }));
          S.richText(g, {
            x: tailBoxX + 8, y: dy + 123, w: 160, h: 22,
            text: "Hoeffding 尾概率上界", fontSize: 11.8, weight: 700, color: P.red, align: "center"
          });
          S.tex(g, {
            x: tailBoxX + 6, y: dy + 144, w: 164, h: 32,
            tex: `e^{-2n\\Delta_a^2} = ${formatSciTex(st.tailGap)}`,
            fontSize: 13.5, color: P.navy
          });

          // --- Bottom Left (y: 590..754): Direct-Manipulation Draggable Pull-Count Track ---
          const trX = 96, trW = 716, trY = 668;
          const nToX = val => trX + ((S.clamp(val, 2, st.nMax) - 2) / (st.nMax - 2)) * trW;
          const xToN = svgX => 2 + S.clamp((svgX - trX) / trW, 0, 1) * (st.nMax - 2);

          g.appendChild(S.el("rect", {
            x: 54, y: 586, width: 798, height: 170, rx: 12,
            fill: P.white, stroke: hKey === "ncrit" ? P.teal : "#CBD5E1",
            "stroke-width": hKey === "ncrit" ? 1.8 : 1.2
          }));
          S.richText(g, {
            x: 74, y: 596, w: 500, h: 26,
            text: "直接拖动控制次优臂拉动次数 $n = N_t(a)$",
            fontSize: 15, weight: 800, color: P.navy
          });
          mathPill(g, S, {
            x: 834, y: 608, anchor: "end", w: 174, h: 24,
            text: `当前 $n = ${n}$ 次`,
            color: doubleSeparated ? P.green : singleSeparated ? P.teal : P.brand,
            bg: doubleSeparated ? P.greenPale : singleSeparated ? P.tealPale : P.pale,
            fontSize: 12.6
          });

          // 3 color-coded regimes along the rail
          const xCrit = nToX(st.nCrit);
          const xUcb = nToX(st.nUcb);
          g.appendChild(S.el("rect", { x: trX, y: trY - 7, width: Math.max(2, xCrit - trX), height: 14, rx: 7, fill: "#FEE2E2" }));
          g.appendChild(S.el("rect", { x: xCrit, y: trY - 7, width: Math.max(2, xUcb - xCrit), height: 14, fill: "#CCFBF1" }));
          g.appendChild(S.el("rect", { x: xUcb, y: trY - 7, width: Math.max(2, trX + trW - xUcb), height: 14, rx: 7, fill: "#DCFCE7" }));
          g.appendChild(S.el("rect", { x: trX, y: trY - 7, width: trW, height: 14, rx: 7, fill: "none", stroke: "#CBD5E1", "stroke-width": 1.1 }));

          // Threshold markers on rail: n_crit and 8 ln t / Delta^2
          g.appendChild(S.el("line", { x1: xCrit, y1: trY - 18, x2: xCrit, y2: trY + 18, stroke: P.teal, "stroke-width": 2.4 }));
          S.mathLabel(g, {
            x: S.clamp(xCrit, trX + 56, trX + trW - 80), y: trY + 34, w: 144, h: 24,
            tex: `n_{\\mathrm{crit}} = ${st.nCrit}`, size: 12.6, color: P.teal
          });

          g.appendChild(S.el("line", { x1: xUcb, y1: trY - 18, x2: xUcb, y2: trY + 18, stroke: P.green, "stroke-width": 2.4 }));
          S.mathLabel(g, {
            x: S.clamp(xUcb, trX + 90, trX + trW - 64), y: trY + 34, w: 168, h: 24,
            tex: `\\lceil 8\\ln t / \\Delta_a^2 \\rceil = ${st.nUcb}`, size: 12.4, color: P.green
          });

          g.appendChild(S.el("text", { x: trX, y: trY + 56, fill: P.subtle, "font-size": 11.8 }, "n = 2"));
          g.appendChild(S.el("text", { x: trX + trW, y: trY + 56, fill: P.subtle, "font-size": 11.8, "text-anchor": "end" }, `n = ${st.nMax}`));

          // Tactile S.draggable handle on the rail
          S.draggable(g, {
            id: "n-handle",
            x: nToX(n),
            y: trY,
            r: 13,
            color: doubleSeparated ? P.green : singleSeparated ? P.teal : P.brand,
            label: stepFocus === "free" ? `$n = ${n}$（拖动）` : `$n = ${n}$`,
            pulse: stepFocus === "free" || !sim.userDragged,
            ctx,
            onDrag: (mx) => {
              sim.nFloat = xToN(mx);
              sim.userDragged = true;
            }
          });

          /* ---------- VERTICAL DIVIDER ---------- */
          g.appendChild(S.el("line", {
            x1: 876, y1: 158, x2: 876, y2: 758, stroke: P.rule, "stroke-width": 1.2
          }));

          /* ---------- RIGHT STAGE (x: 902..1552): 3-Line Geometric Proof Verification ---------- */
          const rx = 902, rw = 650;
          S.richText(g, {
            x: rx, y: 154, w: 620, h: 30,
            text: "三步几何证明验证（当前 $t = " + t + ",\\; \\Delta_a = " + gap.toFixed(2) + "$）",
            fontSize: 17.5, weight: 800, color: P.navy
          });

          const dimL2 = stepFocus === "finite" && !hKey;
          const dimL3 = (stepFocus === "finite" || stepFocus === "shrink") && !hKey;

          // --- Proof Line 1 (y: 196..356): Hoeffding Concentration Tail ---
          const l1Hot = hKey === "tail" || stepFocus === "finite" || stepFocus === "shrink";
          g.appendChild(S.el("rect", {
            x: rx, y: 196, width: rw, height: 158, rx: 11,
            fill: P.pale, "fill-opacity": 0.72,
            stroke: P.brand, "stroke-opacity": l1Hot ? 0.85 : 0.35, "stroke-width": l1Hot ? 2.0 : 1.2
          }));
          S.richText(g, {
            x: rx + 18, y: 206, w: 420, h: 24,
            text: "第 1 步 · Hoeffding 指数集中不等式", fontSize: 14.5, weight: 800, color: P.brand
          });
          S.tex(g, {
            x: rx + 18, y: 234, w: rw - 36, h: 42,
            tex: "\\mathbb{P}\\bigl(\\hat{\\mu}_n - q^\\star(a) \\ge \\delta\\bigr) \\le e^{-2n\\delta^2}",
            fontSize: 17, color: P.navy, align: "left"
          });
          S.richText(g, {
            x: rx + 18, y: 280, w: rw - 36, h: 28,
            text: `令 $\\delta = r_t(n) = \\sqrt{\\tfrac{2\\ln t}{n}}$，则单侧错估尾概率严格受控于 $e^{-4\\ln t} = t^{-4} = ${formatSciTex(st.tailUcb)}$。`,
            fontSize: 13.4, weight: 600, color: P.ink
          });
          // Visual exponential shrinkage bar for tail at delta = Delta_a
          const logTailFrac = S.clamp(Math.min(20, 2 * n * gap * gap) / 20, 0, 1);
          S.richText(g, {
            x: rx + 18, y: 318, w: 280, h: 24,
            text: `越过 $q^\\star(a^\\star)$ 尾界：$e^{-2n\\Delta_a^2} = ${formatSciTex(st.tailGap)}$`,
            fontSize: 12.6, weight: 700, color: P.red
          });
          g.appendChild(S.el("rect", { x: rx + 318, y: 324, width: 312, height: 12, rx: 6, fill: "#E2E8F0" }));
          g.appendChild(S.el("rect", {
            x: rx + 318, y: 324, width: Math.max(4, 312 * (1 - logTailFrac)), height: 12, rx: 6,
            fill: P.redLight
          }));

          // --- Proof Line 2 (y: 372..546): Critical Threshold n_crit & Separation ---
          const l2G = S.el("g", { opacity: dimL2 ? 0.34 : 1 });
          const l2Hot = hKey === "ncrit" || stepFocus === "shrink" || stepFocus === "cross";
          l2G.appendChild(S.el("rect", {
            x: rx, y: 372, width: rw, height: 172, rx: 11,
            fill: P.tealPale, "fill-opacity": 0.78,
            stroke: P.teal, "stroke-opacity": l2Hot ? 0.88 : 0.35, "stroke-width": l2Hot ? 2.0 : 1.2
          }));
          S.richText(l2G, {
            x: rx + 18, y: 382, w: 460, h: 24,
            text: "第 2 步 · 临界阈值 $n_{\\mathrm{crit}}$ 与次优臂几何分离", fontSize: 14.5, weight: 800, color: P.teal
          });
          S.tex(l2G, {
            x: rx + 18, y: 412, w: rw - 36, h: 46,
            tex: `n_{\\mathrm{crit}} = \\left\\lceil \\frac{2\\ln t}{\\Delta_a^2} \\right\\rceil = \\left\\lceil \\frac{2\\ln ${t}}{${gap.toFixed(2)}^2} \\right\\rceil = ${st.nCrit}`,
            fontSize: 16.5, color: P.navy, align: "left"
          });
          S.richText(l2G, {
            x: rx + 18, y: 466, w: rw - 36, h: 30,
            text: singleSeparated
              ? `单半径条件满足：$r_t(${n}) = ${st.radius.toFixed(3)} \\le \\Delta_a = ${gap.toFixed(2)}$，中心上界低于 $q^\\star(a^\\star)$。`
              : `单半径尚未满足：$r_t(${n}) = ${st.radius.toFixed(3)} > \\Delta_a = ${gap.toFixed(2)}$，需增至 $n \\ge ${st.nCrit}$。`,
            fontSize: 13.4, weight: 700, color: singleSeparated ? P.teal : P.red
          });
          S.richText(l2G, {
            x: rx + 18, y: 500, w: rw - 36, h: 34,
            text: doubleSeparated
              ? `双半径充分条件成立：$2r_t(${n}) = ${(2 * st.radius).toFixed(3)} \\le \\Delta_a$（$n \\ge \\lceil \\tfrac{8\\ln t}{\\Delta_a^2} \\rceil = ${st.nUcb}$），除非落入 $t^{-4}$ 尾部事件。`
              : `计入样本波动后的双半径条件 $2r_t(n) < \\Delta_a$ 要求 $n > \\tfrac{8\\ln t}{\\Delta_a^2} \\approx ${st.nUcbRaw.toFixed(1)}$ 次。`,
            fontSize: 13, weight: 600, color: doubleSeparated ? P.green : P.slate
          });
          g.appendChild(l2G);

          // --- Proof Line 3 (y: 562..756): Expected Pull Upper Bound Theorem ---
          const l3G = S.el("g", { opacity: dimL3 ? 0.30 : 1 });
          const l3Hot = hKey === "bound" || stepFocus === "cross" || stepFocus === "free";
          l3G.appendChild(S.el("rect", {
            x: rx, y: 562, width: rw, height: 194, rx: 11,
            fill: P.goldPale, "fill-opacity": 0.85,
            stroke: P.gold, "stroke-opacity": l3Hot ? 0.90 : 0.40, "stroke-width": l3Hot ? 2.2 : 1.3
          }));
          S.richText(l3G, {
            x: rx + 18, y: 572, w: 500, h: 24,
            text: "第 3 步 · 次优臂期望拉动次数上界（UCB1 定理）", fontSize: 14.5, weight: 800, color: P.gold
          });
          // Highlighted theorem box
          l3G.appendChild(S.el("rect", {
            x: rx + 18, y: 602, width: rw - 36, height: 64, rx: 9,
            fill: P.white, stroke: P.goldLight, "stroke-width": 1.3
          }));
          S.tex(l3G, {
            x: rx + 26, y: 606, w: rw - 52, h: 56,
            tex: "\\mathbb{E}[N_T(a)] \\le \\frac{8\\ln T}{\\Delta_a^2} + 1 + \\frac{\\pi^2}{3}",
            fontSize: 19, color: P.navy
          });
          S.richText(l3G, {
            x: rx + 18, y: 676, w: rw - 36, h: 32,
            text: `代入 $T = ${t},\\; \\Delta_a = ${gap.toFixed(2)}$：主项 $\\tfrac{8\\ln T}{\\Delta_a^2} \\approx ${st.nUcbRaw.toFixed(1)}$，尾部级数常数 $1 + \\tfrac{\\pi^2}{3} \\approx 4.29$。`,
            fontSize: 13.4, weight: 700, color: P.ink
          });
          S.richText(l3G, {
            x: rx + 18, y: 712, w: rw - 36, h: 30,
            text: `结论：$\\mathbb{E}[N_{${t}}(a)] \\le ${st.expectedBound.toFixed(1)}$ 次，累加各次优臂即得对数遗憾 $L_T = \\mathcal{O}(\\ln T)$。`,
            fontSize: 13.6, weight: 800, color: P.gold
          });
          g.appendChild(l3G);

          /* ---------- BOTTOM LINKED EQUATION STRIP ---------- */
          S.linkedEq(g, {
            x: 54, y: 774, w: 1496, h: 60, fontSize: 16, ctx,
            tokens: [
              { text: "Hoeffding 尾界：", w: 134 },
              { tex: "e^{-2n\\delta^2}", key: "tail", color: P.red, bg: P.redPale, w: 108 },
              { tex: "\\Rightarrow", w: 38 },
              { tex: `n_{\\mathrm{crit}} = \\lceil \\tfrac{2\\ln t}{\\Delta_a^2} \\rceil = ${st.nCrit}`, key: "ncrit", color: P.teal, bg: P.tealPale, w: 224 },
              { tex: "\\Rightarrow", w: 38 },
              { tex: "\\mathbb{E}[N_T(a)] \\le \\tfrac{8\\ln T}{\\Delta_a^2} + 1 + \\tfrac{\\pi^2}{3}", key: "bound", color: P.gold, bg: P.goldPale, w: 328 }
            ]
          });
        }
      },

      /* ====================================================================
         Beat 4 (自测): 第 2 章三道随堂自测题（全 KaTeX 排版）
         ==================================================================== */
      {
        tag: "自测",
        title: "第 2 章随堂自测：探索项计算与遗憾阶分析",
        shortTitle: "第 2 章随堂自测",
        core: "检验 UCB1 探索奖励项数值计算、固定 $\\varepsilon$-贪心线性遗憾成因以及探索项分子分母的联合调节机制",
        caption: "请完成下方三道第 2 章随堂自测题，巩固多臂赌博机探索与利用权衡的核心定量结论。",
        duration: 4,
        render(g, progress, params, S) {
          const P = S.P;
          const cols = [
            {
              x: 42, title: "一、样本估计与增量更新", accent: P.brand,
              lines: [
                "真实期望 $q^\\star(a)$ 未知，奖励含随机噪声",
                "增量均值 $Q_{n+1} = Q_n + \\frac{1}{n}(R_n - Q_n)$",
                "纯贪心易受早期随机波动误导而锁定次优臂"
              ]
            },
            {
              x: 558, title: "二、三类探索策略与遗憾阶", accent: P.teal,
              lines: [
                "固定 $\\varepsilon$-贪心：线性遗憾 $\\Theta(\\varepsilon T)$",
                "UCB1：乐观上界 $Q_t(a) + c\\sqrt{\\frac{\\ln t}{N_t(a)}}$",
                "Thompson Sampling：后验采样逼近对数下界"
              ]
            },
            {
              x: 1074, title: "三、集中界与渐近下界", accent: P.gold,
              lines: [
                "Hoeffding 单侧尾概率 $\\le e^{-2n\\delta^2}$",
                "UCB1 界 $\\mathbb{E}[N_T(a)] \\le \\frac{8\\ln T}{\\Delta_a^2} + 1 + \\frac{\\pi^2}{3}$",
                "Lai–Robbins 下界 $\\sum_{\\Delta_a>0}\\frac{\\Delta_a}{D_{\\mathrm{KL}}}\\ln T$"
              ]
            }
          ];
          cols.forEach(c => {
            S.card(g, { x: c.x, y: 170, w: 484, h: 640, title: c.title, accent: c.accent, fill: P.pale });
            c.lines.forEach((ln, li) => {
              S.richText(g, {
                x: c.x + 24, y: 248 + li * 66, w: 436, h: 52,
                text: ln, fontSize: 16.2, weight: 600, color: P.ink, lineHeight: 1.45
              });
            });
          });
        },
        questions: [
          {
            type: "number",
            prompt: "在 UCB1 算法中，探索奖励项定义为 $\\sqrt{\\frac{2\\ln t}{N_t(a)}}$。若当前总轮数 $t = 100$（取 $\\ln 100 \\approx 4.605$），某臂已被拉动 $N_t(a) = 10$ 次，则该臂此刻的探索奖励项约等于多少？（保留两位小数）",
            answer: 0.96,
            tol: 0.03,
            explain: "代入公式得 $\\sqrt{\\frac{2 \\times 4.605}{10}} = \\sqrt{0.9210} \\approx 0.960$。随着该臂拉动次数 $N_t(a)$ 增加，探索半径按 $1/\\sqrt{N_t(a)}$ 逐步收缩。"
          },
          {
            type: "choice",
            prompt: "为什么采用固定探索率 $\\varepsilon > 0$ 的 $\\varepsilon$-贪心算法在平稳多臂赌博机上必然产生线性累积遗憾 $\\Theta(T)$？",
            options: [
              "因为样本均值估计量 $Q_t(a)$ 在独立同分布抽样下是有偏的",
              "因为即使已识别出最优臂，每一步仍以恒定正概率 $\\varepsilon$ 随机选择动作，使单步期望遗憾存在正下界",
              "因为 $\\varepsilon$-贪心算法无法处理超过 $2$ 条臂的多臂问题",
              "因为 Hoeffding 集中不等式对贪心选择收集的样本不成立"
            ],
            answer: 1,
            explain: "固定 $\\varepsilon$ 使每条次优臂每步至少以 $\\varepsilon / K$ 的概率被持续选中，单步期望遗憾下界为正常数 $\\frac{\\varepsilon}{K}\\sum_{a}\\Delta_a > 0$，累加 $T$ 步必然导致 $\\Theta(T)$ 线性遗憾。"
          },
          {
            type: "choice",
            prompt: "在 UCB1 的探索奖励项 $\\sqrt{\\frac{2\\ln t}{N_t(a)}}$ 中，分子 $\\ln t$ 与分母 $N_t(a)$ 共同发挥了怎样的作用？",
            options: [
              "保持每条臂在各轮中的探索权重恒定不变",
              "分母 $N_t(a)$ 随拉动增多收缩不确定性，分子 $\\ln t$ 随总轮数缓慢增长确保长期未被尝试的臂仍有机会被重新检验",
              "强制所有臂在 $T$ 轮交互中获得严格相等的拉动次数",
              "完全替代样本均值 $Q_t(a)$ 来决定最终选择的动作"
            ],
            answer: 1,
            explain: "分母 $N_t(a)$ 压低高频臂的探索溢价，分子 $\\ln t$ 则为长期冷门臂提供温和增长的试探机会，从而将每条次优臂的期望拉动次数严格控制在 $\\mathcal{O}(\\ln T)$。"
          }
        ]
      }
    ]
  });
})();
