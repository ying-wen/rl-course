/* ==========================================================================
   RL Interactive Lessons v3.1 — Flagship Microworld Lab: ch02-bandit-arena
   Multi-Armed Bandit Regret Arena: Greedy / ε-Greedy / Optimistic / UCB1 /
   Thompson Sampling racing on identical Gaussian rewards, with stationary &
   non-stationary drift modes and interactive manual arm pulling.
   ========================================================================== */
(function (global) {
  "use strict";

  const FONT_SANS = '-apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", "Noto Sans CJK SC", "Segoe UI", sans-serif';
  const FONT_MONO = 'ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace';

  const NUM_ARMS = 6;
  const BASE_MEANS = [0.25, 0.55, 0.85, 1.35, 0.65, 1.05];
  const NOISE_STD = 0.85;
  const MAX_HISTORY = 1200;

  const ALGOS = [
    { id: "greedy", label: "纯贪心", color: "#B91C1C" },
    { id: "eps", label: "ε-贪心", color: "#D97706" },
    { id: "opt", label: "乐观初值", color: "#6D28D9" },
    { id: "ucb", label: "UCB1", color: "#1E40AF" },
    { id: "ts", label: "汤普森采样", color: "#0F766E" }
  ];

  const FORMULAS = {
    stationary: "\\mathcal R_T = \\sum_{a=1}^{m} \\Delta(a)\\,\\mathbb{E}[N_T(a)], \\qquad A_t^{\\mathrm{UCB}} = \\arg\\max_a\\Bigl(Q_t(a) + c\\sqrt{\\frac{\\ln t}{N_t(a)}}\\Bigr)",
    drift: "Q_{t+1}(A_t) = Q_t(A_t) + \\alpha\\bigl(R_{t+1} - Q_t(A_t)\\bigr), \\qquad \\text{非平稳漂移下常数步长 }\\alpha\\text{ 指数遗忘旧样本}"
  };

  function clamp(v, lo, hi) { return v < lo ? lo : v > hi ? hi : v; }

  function fallbackMulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function randn(rng) {
    let u = 0, v = 0;
    while (u === 0) u = rng();
    while (v === 0) v = rng();
    return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
  }

  function drawRoundRect(ctx, x, y, w, h, r) {
    const rr = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + rr, y);
    ctx.arcTo(x + w, y, x + w, y + h, rr);
    ctx.arcTo(x + w, y + h, x, y + h, rr);
    ctx.arcTo(x, y + h, x, y, rr);
    ctx.arcTo(x, y, x + w, y, rr);
    ctx.closePath();
  }

  const SPEC = {
    id: "ch02-bandit-arena",
    chapter: 2,
    title: "多臂赌博机遗憾竞赛：贪心 / ε-贪心 / 乐观初值 / UCB1 / 汤普森采样",
    subtitle: "五种经典策略在同一随机噪声序列上同步竞速：点击任意摇臂可手动拉动或触发非平稳分布突变，直观对比锁死、线性遗憾与对数收敛",
    tag: "探索与利用 · 五法同台竞速",
    formula: FORMULAS.stationary,
    controls: [
      {
        id: "focus",
        type: "select",
        label: "估值柱观察",
        options: [
          { value: "ucb", label: "UCB1（均值+置信上界）" },
          { value: "ts", label: "汤普森采样（后验分布）" },
          { value: "greedy", label: "纯贪心（观察锁死）" },
          { value: "eps", label: "ε-贪心（随机探索）" },
          { value: "opt", label: "乐观初值（Q₀=+3.0）" }
        ],
        default: "ucb"
      },
      {
        id: "eps",
        type: "slider",
        label: "探索率 $\\varepsilon$",
        min: 0.01,
        max: 0.30,
        step: 0.01,
        default: 0.10,
        format: v => v.toFixed(2)
      },
      {
        id: "ucbC",
        type: "slider",
        label: "UCB 系数 $c$",
        min: 0.2,
        max: 2.5,
        step: 0.1,
        default: 1.2,
        format: v => v.toFixed(1)
      },
      {
        id: "nonstat",
        type: "toggle",
        label: "非平稳随机游走",
        default: false
      },
      {
        id: "constAlpha",
        type: "toggle",
        label: "常数步长 α=0.1",
        default: false
      },
      {
        id: "speed",
        type: "select",
        label: "采样速率",
        options: [
          { value: 1, label: "1 步/拍" },
          { value: 6, label: "6 步/拍" },
          { value: 24, label: "24 步/拍" }
        ],
        default: 6
      },
      { id: "shock", type: "button", label: "突变最优臂", tone: "gold" },
      { id: "reset", type: "button", label: "重置竞赛", tone: "primary" }
    ],

    mount: function mount(host) {
      const h = host || {};
      const P = Object.assign({
        brand: "#1E40AF", navy: "#0F172A", ink: "#111827", slate: "#334155",
        muted: "#4B5563", subtle: "#64748B", teal: "#0F766E", gold: "#B45309",
        red: "#B91C1C", green: "#15803D", rule: "#E2E8F0", white: "#FFFFFF"
      }, h.P || {});
      const makeRng = h.sim && typeof h.sim.mulberry32 === "function" ? h.sim.mulberry32 : fallbackMulberry32;
      const canvas = h.canvas || null;

      function readParam(id, fb) {
        if (!h.store) return fb;
        const v = typeof h.store.get === "function" ? h.store.get(id) : h.store[id];
        return v !== undefined ? v : fb;
      }

      let focusId = String(readParam("focus", "ucb"));
      let eps = Number(readParam("eps", 0.10)) || 0.10;
      let ucbC = Number(readParam("ucbC", 1.2)) || 1.2;
      let nonstat = Boolean(readParam("nonstat", false));
      let constAlpha = Boolean(readParam("constAlpha", false));
      let speed = Number(readParam("speed", 6)) || 6;

      let viewW = h.width || 1100;
      let viewH = h.height || 640;
      let seedCounter = 2026;
      let rng = makeRng(seedCounter);

      let trueMeans = BASE_MEANS.slice();
      let stepT = 0;
      let shockFlash = 0;
      let manualBanner = "";
      let manualBannerTimer = 0;
      let armRects = [];
      let hoverArm = -1;

      function makeAgent(id) {
        const initQ = id === "opt" ? 3.0 : 0.0;
        return {
          id: id,
          Q: new Array(NUM_ARMS).fill(initQ),
          N: new Array(NUM_ARMS).fill(0),
          sumR: new Array(NUM_ARMS).fill(0),
          regret: 0,
          optHits: 0,
          lastArm: -1,
          regretHist: [],
          optHist: []
        };
      }

      let agents = {};

      function bestArmIndex() {
        let bi = 0;
        for (let a = 1; a < NUM_ARMS; a++) {
          if (trueMeans[a] > trueMeans[bi]) bi = a;
        }
        return bi;
      }

      function resetAll(newSeed) {
        if (newSeed) seedCounter += 17;
        rng = makeRng(seedCounter);
        trueMeans = BASE_MEANS.slice();
        stepT = 0;
        shockFlash = 0;
        manualBanner = "";
        manualBannerTimer = 0;
        agents = {};
        for (let i = 0; i < ALGOS.length; i++) {
          agents[ALGOS[i].id] = makeAgent(ALGOS[i].id);
        }
        for (let k = 0; k < 18; k++) stepOnce();
        syncHost();
      }

      function selectArm(ag) {
        const id = ag.id;
        if (id === "ucb") {
          for (let a = 0; a < NUM_ARMS; a++) {
            if (ag.N[a] === 0) return a;
          }
          let bestA = 0, bestScore = -Infinity;
          const logT = Math.log(Math.max(2, stepT + 1));
          for (let a = 0; a < NUM_ARMS; a++) {
            const bonus = ucbC * Math.sqrt(logT / ag.N[a]);
            const sc = ag.Q[a] + bonus;
            if (sc > bestScore) { bestScore = sc; bestA = a; }
          }
          return bestA;
        }
        if (id === "ts") {
          let bestA = 0, bestSample = -Infinity;
          const priorVar = 1.5;
          const obsVar = NOISE_STD * NOISE_STD;
          for (let a = 0; a < NUM_ARMS; a++) {
            const prec = 1 / priorVar + ag.N[a] / obsVar;
            const postVar = 1 / prec;
            const postMean = constAlpha
              ? ag.Q[a]
              : postVar * (ag.sumR[a] / obsVar);
            const s = postMean + Math.sqrt(postVar) * randn(rng);
            if (s > bestSample) { bestSample = s; bestA = a; }
          }
          return bestA;
        }
        if (id === "eps" && rng() < eps) {
          return Math.floor(rng() * NUM_ARMS);
        }
        // greedy or opt or exploit branch of eps
        let bestA = 0, bestQ = -Infinity;
        for (let a = 0; a < NUM_ARMS; a++) {
          const jitter = (rng() - 0.5) * 1e-6;
          if (ag.Q[a] + jitter > bestQ) { bestQ = ag.Q[a] + jitter; bestA = a; }
        }
        return bestA;
      }

      function stepOnce() {
        stepT += 1;
        if (nonstat) {
          for (let a = 0; a < NUM_ARMS; a++) {
            trueMeans[a] = clamp(trueMeans[a] + randn(rng) * 0.032, -0.4, 2.2);
          }
        }
        const optA = bestArmIndex();
        const optMean = trueMeans[optA];
        // Common random numbers across all 5 algorithms for clean variance-reduced race
        const noises = new Array(NUM_ARMS);
        for (let a = 0; a < NUM_ARMS; a++) noises[a] = randn(rng) * NOISE_STD;

        for (let i = 0; i < ALGOS.length; i++) {
          const ag = agents[ALGOS[i].id];
          const a = selectArm(ag);
          const r = trueMeans[a] + noises[a];
          ag.N[a] += 1;
          ag.sumR[a] += r;
          const lr = constAlpha ? 0.10 : (1.0 / ag.N[a]);
          ag.Q[a] += lr * (r - ag.Q[a]);
          ag.lastArm = a;
          ag.regret += Math.max(0, optMean - trueMeans[a]);
          if (a === optA) ag.optHits += 1;
          if (stepT <= 240 || stepT % 4 === 0) {
            ag.regretHist.push({ t: stepT, y: ag.regret });
            ag.optHist.push({ t: stepT, y: (ag.optHits / stepT) * 100 });
            if (ag.regretHist.length > MAX_HISTORY) {
              ag.regretHist.shift();
              ag.optHist.shift();
            }
          }
        }
      }

      function triggerShock() {
        const curBest = bestArmIndex();
        const nextBest = (curBest + 2) % NUM_ARMS;
        const oldTop = trueMeans[curBest];
        trueMeans[curBest] = 0.25;
        trueMeans[nextBest] = Math.max(1.55, oldTop + 0.25);
        shockFlash = 1.0;
        manualBanner = "环境突变：臂 " + (curBest + 1) + " 跌落，臂 " + (nextBest + 1) + " 跃升为新最优臂！";
        manualBannerTimer = 4.0;
        syncHost();
      }

      function syncHost() {
        if (typeof h.setFormula === "function") {
          h.setFormula(nonstat || constAlpha ? FORMULAS.drift : FORMULAS.stationary);
        }
        if (typeof h.setHint === "function") {
          h.setHint("点击上方任意摇臂手动采样；按“突变最优臂”观察 1/N 样本均值与常数步长 α 的适应差异");
        }
        if (typeof h.setMetrics !== "function") return;
        const fAg = agents[focusId] || agents.ucb;
        const uAg = agents.ucb;
        const gAg = agents.greedy;
        const optA = bestArmIndex();
        h.setMetrics([
          { label: "总步数 T", value: String(stepT), tone: "brand" },
          { label: "当前最优臂", value: "臂 " + (optA + 1) + " (" + trueMeans[optA].toFixed(2) + ")", tone: "teal" },
          { label: "观察策略遗憾", value: fAg ? fAg.regret.toFixed(1) : "0", tone: "gold" },
          { label: "UCB1 / 贪心遗憾", value: (uAg ? uAg.regret.toFixed(0) : "0") + " / " + (gAg ? gAg.regret.toFixed(0) : "0"), tone: (gAg && uAg && gAg.regret > uAg.regret * 1.4) ? "red" : "green" }
        ]);
      }

      let accum = 0;
      let metricAccum = 0;

      function update(dt) {
        const safeDt = clamp(Number(dt) || 0, 0, 0.05);
        if (shockFlash > 0) shockFlash = Math.max(0, shockFlash - safeDt * 1.2);
        if (manualBannerTimer > 0) manualBannerTimer = Math.max(0, manualBannerTimer - safeDt);
        accum += safeDt * speed * 10;
        let runs = 0;
        while (accum >= 1 && runs < 40) {
          accum -= 1;
          stepOnce();
          runs++;
        }
        if (accum > 40) accum = 0;
        metricAccum += safeDt;
        if (metricAccum >= 0.12) {
          metricAccum = 0;
          syncHost();
        }
      }

      function render(ctx, w, height) {
        if (!ctx) return;
        viewW = Math.max(320, Number(w) || viewW);
        viewH = Math.max(260, Number(height) || viewH);
        const compact = viewW < 720;
        const splitY = Math.round(viewH * (compact ? 0.50 : 0.54));

        // Top backdrop
        ctx.fillStyle = shockFlash > 0.02
          ? "rgba(254, 243, 199, " + (0.25 + shockFlash * 0.4) + ")"
          : "#FFFFFF";
        ctx.fillRect(0, 0, viewW, splitY);
        ctx.fillStyle = "#F8FAFC";
        ctx.fillRect(0, splitY, viewW, viewH - splitY);

        // Divider
        ctx.strokeStyle = "#E2E8F0";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(0, splitY + 0.5);
        ctx.lineTo(viewW, splitY + 0.5);
        ctx.stroke();

        // === TOP ARENA: 6-arm interactive chart for focused algorithm ===
        const fAg = agents[focusId] || agents.ucb;
        const fMeta = ALGOS.find(x => x.id === focusId) || ALGOS[3];
        const optA = bestArmIndex();
        const padX = compact ? 16 : 34;
        const topSafe = viewW < 640 ? 108 : 64;
        const topY = topSafe + (compact ? 18 : 28);
        const baseY = splitY - (compact ? 42 : 36);
        const plotH = Math.max(70, baseY - topY);
        const yMin = -0.6, yMax = 3.2;
        const toY = v => baseY - ((clamp(v, yMin, yMax) - yMin) / (yMax - yMin)) * plotH;
        const zeroY = toY(0);

        // Arena header (kept below top-right HUD metrics)
        ctx.save();
        ctx.font = "700 " + (compact ? 11.5 : 13.5) + "px " + FONT_SANS;
        ctx.fillStyle = P.navy;
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText("6 臂实时估值与探索上界 · 当前视角：" + fMeta.label, padX, topSafe);

        if (!compact) {
          ctx.font = "500 11px " + FONT_SANS;
          ctx.fillStyle = P.subtle;
          ctx.textAlign = "left";
          ctx.fillText("虚线 = 真实均值 q*(a)   实柱 = 估计 Q_t(a)   蓝帽 = UCB / 后验不确定性", padX, topSafe + 16);
        }

        // Horizontal reference lines
        for (const tv of [0, 1, 2]) {
          const gy = toY(tv);
          ctx.strokeStyle = tv === 0 ? "rgba(15,23,42,0.22)" : "rgba(15,23,42,0.07)";
          ctx.lineWidth = tv === 0 ? 1.1 : 1;
          ctx.beginPath();
          ctx.moveTo(padX, gy);
          ctx.lineTo(viewW - padX, gy);
          ctx.stroke();
          ctx.font = "500 10px " + FONT_MONO;
          ctx.fillStyle = P.subtle;
          ctx.textAlign = "right";
          ctx.fillText(tv.toFixed(0), padX - 6, gy + 3);
        }

        const slotW = (viewW - padX * 2) / NUM_ARMS;
        const barW = Math.min(72, slotW * 0.52);
        armRects = [];
        const logT = Math.log(Math.max(2, stepT + 1));

        for (let a = 0; a < NUM_ARMS; a++) {
          const cx = padX + (a + 0.5) * slotW;
          const bx = cx - barW / 2;
          armRects.push({ a, x: cx - slotW * 0.42, y: topY - 8, w: slotW * 0.84, h: baseY - topY + 34 });

          if (hoverArm === a) {
            drawRoundRect(ctx, cx - slotW * 0.42, topY - 6, slotW * 0.84, baseY - topY + 30, 8);
            ctx.fillStyle = "rgba(30, 64, 175, 0.05)";
            ctx.fill();
          }

          const qVal = fAg.Q[a];
          const qY = toY(qVal);
          const barTop = Math.min(qY, zeroY);
          const barH = Math.max(2, Math.abs(zeroY - qY));
          const isBest = (a === optA);
          const isLast = (a === fAg.lastArm);

          drawRoundRect(ctx, bx, barTop, barW, barH, 4);
          ctx.fillStyle = isLast ? fMeta.color : (isBest ? "rgba(15,118,110,0.72)" : "rgba(59,130,246,0.45)");
          ctx.fill();
          if (isLast) {
            ctx.strokeStyle = P.navy;
            ctx.lineWidth = 1.6;
            ctx.stroke();
          }

          // Uncertainty cap (UCB bonus or TS 1.6*postStd)
          let bonus = 0;
          if (focusId === "ucb") {
            bonus = fAg.N[a] > 0 ? ucbC * Math.sqrt(logT / fAg.N[a]) : 1.8;
          } else if (focusId === "ts") {
            const postStd = Math.sqrt(1 / (1 / 1.5 + fAg.N[a] / (NOISE_STD * NOISE_STD)));
            bonus = 1.65 * postStd;
          }
          if (bonus > 0.02) {
            const capY = toY(qVal + bonus);
            ctx.strokeStyle = fMeta.color;
            ctx.lineWidth = 2.0;
            ctx.beginPath();
            ctx.moveTo(cx, qY);
            ctx.lineTo(cx, capY);
            ctx.moveTo(cx - barW * 0.32, capY);
            ctx.lineTo(cx + barW * 0.32, capY);
            ctx.stroke();
          }

          // True mean dashed marker
          const tY = toY(trueMeans[a]);
          ctx.strokeStyle = isBest ? P.teal : P.slate;
          ctx.lineWidth = isBest ? 2.2 : 1.5;
          ctx.setLineDash([4, 3]);
          ctx.beginPath();
          ctx.moveTo(bx - 8, tY);
          ctx.lineTo(bx + barW + 8, tY);
          ctx.stroke();
          ctx.setLineDash([]);

          // Labels
          ctx.font = (isBest ? "700" : "600") + " " + (slotW < 78 ? 10 : 11) + "px " + FONT_SANS;
          ctx.fillStyle = isBest ? P.teal : P.navy;
          ctx.textAlign = "center";
          ctx.fillText("臂 " + (a + 1) + (isBest ? " ★" : ""), cx, baseY + 12);
          ctx.font = "500 " + (slotW < 78 ? 9 : 10) + "px " + FONT_MONO;
          ctx.fillStyle = P.subtle;
          if (slotW < 78) {
            ctx.fillText("N=" + fAg.N[a], cx, baseY + 24);
            ctx.fillText("Q=" + qVal.toFixed(1), cx, baseY + 35);
          } else {
            ctx.fillText("N=" + fAg.N[a] + " · Q=" + qVal.toFixed(2), cx, baseY + 26);
          }
        }

        if (manualBannerTimer > 0 && manualBanner) {
          ctx.font = "600 11px " + FONT_SANS;
          const tw = Math.min(viewW - 24, ctx.measureText(manualBanner).width + 20);
          drawRoundRect(ctx, viewW / 2 - tw / 2, topSafe - 24, tw, 22, 11);
          ctx.fillStyle = "rgba(180, 83, 9, 0.14)";
          ctx.fill();
          ctx.fillStyle = P.gold;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(manualBanner, viewW / 2, topSafe - 13);
        }

        // === BOTTOM HALF: Left = Cumulative Pseudo-Regret | Right = Optimal Arm % ===
        const bPad = compact ? 14 : 28;
        const midX = Math.round(viewW * 0.52);
        const stripTop = splitY + 12;
        const stripBot = viewH - 68;

        ctx.strokeStyle = "rgba(15,23,42,0.08)";
        ctx.beginPath();
        ctx.moveTo(midX + 0.5, splitY + 10);
        ctx.lineTo(midX + 0.5, stripBot);
        ctx.stroke();

        function renderMultiChart(x0, x1, title, getter, yFixedMax, suffix) {
          const y0 = stripTop + (compact ? 34 : 26);
          const y1 = stripBot - 8;
          const pw = Math.max(80, x1 - x0);
          const ph = Math.max(46, y1 - y0);

          ctx.font = "700 " + (compact ? 11 : 12) + "px " + FONT_SANS;
          ctx.fillStyle = P.navy;
          ctx.textAlign = "left";
          ctx.textBaseline = "middle";
          ctx.fillText(title, x0, stripTop + 6);

          let maxY = yFixedMax || 10;
          if (!yFixedMax) {
            for (const al of ALGOS) {
              const hist = getter(agents[al.id]);
              for (const pt of hist) if (pt.y > maxY) maxY = pt.y;
            }
            maxY *= 1.12;
          }
          const maxT = Math.max(20, stepT);

          // Axes
          ctx.strokeStyle = "rgba(15,23,42,0.18)";
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(x0, y0);
          ctx.lineTo(x0, y1);
          ctx.lineTo(x1, y1);
          ctx.stroke();

          ctx.font = "500 9.5px " + FONT_MONO;
          ctx.fillStyle = P.subtle;
          ctx.textAlign = "left";
          ctx.fillText(maxY.toFixed(0) + suffix, x0 + 4, y0 + 8);
          ctx.textAlign = "right";
          ctx.fillText("T=" + stepT, x1, y1 + 11);

          // Curves
          for (const al of ALGOS) {
            const hist = getter(agents[al.id]);
            if (hist.length < 2) continue;
            const isFocus = (al.id === focusId);
            ctx.strokeStyle = al.color;
            ctx.lineWidth = isFocus ? 2.6 : 1.5;
            ctx.globalAlpha = isFocus ? 1.0 : 0.72;
            ctx.beginPath();
            for (let k = 0; k < hist.length; k++) {
              const px = x0 + (hist[k].t / maxT) * pw;
              const py = y1 - (clamp(hist[k].y, 0, maxY) / maxY) * ph;
              if (k === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
            }
            ctx.stroke();
          }
          ctx.globalAlpha = 1.0;

          // Inline legend: on compact screens draw neatly on second row; on wide screens right-align cleanly
          if (compact) {
            let lx = x0;
            ctx.font = "600 8.5px " + FONT_SANS;
            ctx.textAlign = "left";
            for (let i = 0; i < ALGOS.length; i++) {
              const al = ALGOS[i];
              const txt = al.label.slice(0, 3);
              ctx.fillStyle = al.color;
              ctx.fillText(txt, lx, stripTop + 21);
              lx += ctx.measureText(txt).width + 5;
            }
          } else {
            let lx = x1;
            ctx.font = "600 10px " + FONT_SANS;
            ctx.textAlign = "right";
            for (let i = ALGOS.length - 1; i >= 0; i--) {
              const al = ALGOS[i];
              const txt = al.label;
              const tw = ctx.measureText(txt).width;
              ctx.fillStyle = al.color;
              ctx.fillText(txt, lx, stripTop + 6);
              lx -= (tw + 10);
            }
          }
        }

        renderMultiChart(bPad + 6, midX - 18, "累计伪遗憾 R_T（越低越好）", ag => ag.regretHist, 0, "");
        renderMultiChart(midX + 18, viewW - bPad, "最优臂选中占比（%）", ag => ag.optHist, 100, "%");
        ctx.restore();
      }

      function onParam(id, val) {
        if (id === "focus") { focusId = String(val); syncHost(); }
        else if (id === "eps") { eps = clamp(Number(val) || 0.1, 0.01, 0.30); }
        else if (id === "ucbC") { ucbC = clamp(Number(val) || 1.2, 0.2, 2.5); }
        else if (id === "nonstat") { nonstat = Boolean(val); syncHost(); }
        else if (id === "constAlpha") { constAlpha = Boolean(val); syncHost(); }
        else if (id === "speed") { speed = clamp(Number(val) || 6, 1, 24); }
      }

      function onAction(id) {
        if (id === "shock") triggerShock();
        else if (id === "reset") resetAll(true);
      }

      function onPointer(type, x, y) {
        let hit = -1;
        for (const r of armRects) {
          if (x >= r.x && x <= r.x + r.w && y >= r.y && y <= r.y + r.h) { hit = r.a; break; }
        }
        if (type === "move") {
          hoverArm = hit;
          if (canvas && canvas.style) canvas.style.cursor = hit >= 0 ? "pointer" : "";
        } else if (type === "down" && hit >= 0) {
          const r = trueMeans[hit] + randn(rng) * NOISE_STD;
          const fAg = agents[focusId] || agents.ucb;
          fAg.N[hit] += 1;
          fAg.sumR[hit] += r;
          const lr = constAlpha ? 0.10 : (1.0 / fAg.N[hit]);
          fAg.Q[hit] += lr * (r - fAg.Q[hit]);
          fAg.lastArm = hit;
          manualBanner = "手动拉动臂 " + (hit + 1) + "：收到奖励 R = " + r.toFixed(2) + "（真均值 " + trueMeans[hit].toFixed(2) + "）";
          manualBannerTimer = 3.2;
          syncHost();
        } else if (type === "leave") {
          hoverArm = -1;
          if (canvas && canvas.style) canvas.style.cursor = "";
        }
      }

      resetAll(false);
      return {
        resize: (w, h2) => { viewW = w || viewW; viewH = h2 || viewH; },
        update, render, onParam, onAction, onPointer,
        onKey: () => {},
        destroy: () => {}
      };
    }
  };

  if (global.RLLab && typeof global.RLLab.register === "function") {
    global.RLLab.register(SPEC);
  }
})(typeof window !== "undefined" ? window : globalThis);
