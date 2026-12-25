/* ==========================================================================
   RL Interactive Lessons v3.1 — Flagship Microworld Lab: ch06-cliff-doubleq
   Dual interactive lab for Chapter 6:
     Mode 1: Cliff Walking (4x12) — SARSA (safe upper path) vs Q-learning
             (cliff-edge shortcut), contrasting online training vs greedy eval.
     Mode 2: Maximization Bias (Sutton & Barto Ex 6.7) — Single Q-learning
             overestimation vs Double Q-learning decoupled selection/evaluation.
   ========================================================================== */
(function (global) {
  "use strict";

  const FONT_SANS = '-apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", "Noto Sans CJK SC", "Segoe UI", sans-serif';
  const FONT_MONO = 'ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace';

  const ROWS = 4, COLS = 12;
  const ACTIONS = [[-1, 0], [0, 1], [1, 0], [0, -1]]; // U, R, D, L
  const ARROWS = ["↑", "→", "↓", "←"];
  const MAX_HIST = 320;

  const FORMULAS = {
    cliff: "Q_{\\mathrm{SARSA}}(S,A)\\leftarrow Q + \\alpha\\bigl[R + \\gamma Q(S',A') - Q\\bigr], \\quad Q_{\\mathrm{QL}}(S,A)\\leftarrow Q + \\alpha\\bigl[R + \\gamma\\max_{a'} Q(S',a') - Q\\bigr]",
    maxbias: "Y_t^{\\mathrm{DoubleQ}} = R_{t+1} + \\gamma\\,Q_2\\!\\bigl(S_{t+1},\\;\\arg\\max_a Q_1(S_{t+1},a)\\bigr), \\qquad \\mathbb{E}[\\max_a \\hat Q(B,a)] > 0 > -0.1"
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
    id: "ch06-cliff-doubleq",
    chapter: 6,
    title: "悬崖行走（SARSA vs Q-learning）与 Double Q 最大化偏差实训",
    subtitle: "模式一在 4×12 悬崖网格同步训练 SARSA 与 Q-learning，直击训练回报与测试贪心回报分离；模式二在多噪声动作状态下对比单 Q 高估与 Double Q 解耦",
    tag: "无模型控制 · 同/离策略与双表解耦",
    formula: FORMULAS.cliff,
    controls: [
      {
        id: "mode",
        type: "select",
        label: "实验模式",
        options: [
          { value: "cliff", label: "模式一：悬崖行走（SARSA vs Q-learning）" },
          { value: "maxbias", label: "模式二：最大化偏差（单 Q vs Double Q）" }
        ],
        default: "cliff"
      },
      {
        id: "eps",
        type: "slider",
        label: "探索率 $\\varepsilon$",
        min: 0.02,
        max: 0.25,
        step: 0.01,
        default: 0.10,
        format: v => v.toFixed(2)
      },
      {
        id: "alpha",
        type: "slider",
        label: "学习率 $\\alpha$",
        min: 0.05,
        max: 0.60,
        step: 0.05,
        default: 0.25,
        format: v => v.toFixed(2)
      },
      {
        id: "numB",
        type: "slider",
        label: "状态 B 动作数 M",
        min: 2,
        max: 16,
        step: 1,
        default: 10,
        format: v => String(Math.round(v))
      },
      {
        id: "speed",
        type: "select",
        label: "训练倍速",
        options: [
          { value: 1, label: "1× 慢速" },
          { value: 5, label: "5× 标准" },
          { value: 15, label: "15× 快训" }
        ],
        default: 5
      },
      { id: "reset", type: "button", label: "重置实验", tone: "primary" }
    ],

    mount: function mount(host) {
      const h = host || {};
      const P = Object.assign({
        brand: "#1E40AF", navy: "#0F172A", ink: "#111827", slate: "#334155",
        muted: "#4B5563", subtle: "#64748B", teal: "#0F766E", gold: "#B45309",
        red: "#B91C1C", green: "#15803D", rule: "#E2E8F0", white: "#FFFFFF"
      }, h.P || {});
      const makeRng = h.sim && typeof h.sim.mulberry32 === "function" ? h.sim.mulberry32 : fallbackMulberry32;

      function readParam(id, fb) {
        if (!h.store) return fb;
        const v = typeof h.store.get === "function" ? h.store.get(id) : h.store[id];
        return v !== undefined ? v : fb;
      }

      let mode = String(readParam("mode", "cliff"));
      let eps = Number(readParam("eps", 0.10)) || 0.10;
      let alpha = Number(readParam("alpha", 0.25)) || 0.25;
      let numB = Math.round(Number(readParam("numB", 10)) || 10);
      let speed = Number(readParam("speed", 5)) || 5;

      let viewW = h.width || 1100;
      let viewH = h.height || 640;
      let seed = 606;
      let rng = makeRng(seed);

      // --- Mode 1: Cliff Walking state ---
      let qSarsa = null, qQL = null;
      let cliffEp = 0;
      let sarsaTrainHist = [], qlTrainHist = [];
      let sarsaEvalRet = -100, qlEvalRet = -100;
      let sarsaPath = [], qlPath = [];

      // --- Mode 2: Maximization Bias state ---
      let mbEp = 0;
      let singleQ_A = [0, 0], singleQ_B = [];
      let dQ1_A = [0, 0], dQ2_A = [0, 0], dQ1_B = [], dQ2_B = [];
      let singleLeftHist = [], doubleLeftHist = [];
      let singleLeftMa = 50, doubleLeftMa = 50;

      function idx(r, c) { return (r * COLS + c) * 4; }
      function isCliff(r, c) { return r === ROWS - 1 && c >= 1 && c <= COLS - 2; }
      function isGoal(r, c) { return r === ROWS - 1 && c === COLS - 1; }

      function stepCliff(r, c, a) {
        let nr = clamp(r + ACTIONS[a][0], 0, ROWS - 1);
        let nc = clamp(c + ACTIONS[a][1], 0, COLS - 1);
        if (isCliff(nr, nc)) return { r: ROWS - 1, c: 0, reward: -100, done: false, fell: true };
        if (isGoal(nr, nc)) return { r: nr, c: nc, reward: -1, done: true, fell: false };
        return { r: nr, c: nc, reward: -1, done: false, fell: false };
      }

      function argmaxQ(Q, base, n) {
        let best = 0, bv = -Infinity;
        for (let a = 0; a < n; a++) {
          const v = Q[base + a] + (rng() - 0.5) * 1e-7;
          if (v > bv) { bv = v; best = a; }
        }
        return best;
      }

      function epsGreedy(Q, base, n) {
        if (rng() < eps) return Math.floor(rng() * n);
        return argmaxQ(Q, base, n);
      }

      function rolloutGreedyPath(Q) {
        let r = ROWS - 1, c = 0;
        const path = [[r, c]];
        let ret = 0;
        for (let t = 0; t < 50; t++) {
          let best = 0, bv = -Infinity;
          const base = idx(r, c);
          for (let a = 0; a < 4; a++) {
            if (Q[base + a] > bv) { bv = Q[base + a]; best = a; }
          }
          const nx = stepCliff(r, c, best);
          ret += nx.reward;
          r = nx.r; c = nx.c;
          path.push([r, c]);
          if (nx.done) break;
        }
        return { path, ret };
      }

      function runCliffEpisode() {
        cliffEp += 1;
        // SARSA episode
        let r = ROWS - 1, c = 0, a = epsGreedy(qSarsa, idx(r, c), 4), retS = 0;
        for (let t = 0; t < 200; t++) {
          const nx = stepCliff(r, c, a);
          retS += nx.reward;
          const na = epsGreedy(qSarsa, idx(nx.r, nx.c), 4);
          const cur = idx(r, c) + a;
          const target = nx.done ? nx.reward : (nx.reward + qSarsa[idx(nx.r, nx.c) + na]);
          qSarsa[cur] += alpha * (target - qSarsa[cur]);
          r = nx.r; c = nx.c; a = na;
          if (nx.done) break;
        }
        // Q-learning episode
        r = ROWS - 1; c = 0; let retQ = 0;
        for (let t = 0; t < 200; t++) {
          const act = epsGreedy(qQL, idx(r, c), 4);
          const nx = stepCliff(r, c, act);
          retQ += nx.reward;
          const cur = idx(r, c) + act;
          let maxNext = -Infinity;
          const nb = idx(nx.r, nx.c);
          for (let k = 0; k < 4; k++) if (qQL[nb + k] > maxNext) maxNext = qQL[nb + k];
          const target = nx.done ? nx.reward : (nx.reward + maxNext);
          qQL[cur] += alpha * (target - qQL[cur]);
          r = nx.r; c = nx.c;
          if (nx.done) break;
        }
        const prevS = sarsaTrainHist.length ? sarsaTrainHist[sarsaTrainHist.length - 1] : retS;
        const prevQ = qlTrainHist.length ? qlTrainHist[qlTrainHist.length - 1] : retQ;
        sarsaTrainHist.push(0.88 * prevS + 0.12 * Math.max(-120, retS));
        qlTrainHist.push(0.88 * prevQ + 0.12 * Math.max(-120, retQ));
        if (sarsaTrainHist.length > MAX_HIST) { sarsaTrainHist.shift(); qlTrainHist.shift(); }

        const es = rolloutGreedyPath(qSarsa);
        const eq = rolloutGreedyPath(qQL);
        sarsaPath = es.path; sarsaEvalRet = es.ret;
        qlPath = eq.path; qlEvalRet = eq.ret;
      }

      function runMaxBiasBatch() {
        // Average over 16 independent episodes per tick for smooth live curve
        let sLeft = 0, dLeft = 0;
        const B = 16;
        for (let k = 0; k < B; k++) {
          mbEp += 1;
          // Single Q: A -> 0 (Right, term r=0) or 1 (Left -> B)
          const aS = (rng() < eps) ? (rng() < 0.5 ? 0 : 1) : (singleQ_A[1] > singleQ_A[0] ? 1 : (singleQ_A[1] < singleQ_A[0] ? 0 : (rng() < 0.5 ? 0 : 1)));
          if (aS === 1) {
            sLeft += 1;
            const maxB = Math.max(...singleQ_B);
            singleQ_A[1] += alpha * (0 + maxB - singleQ_A[1]);
            const bAct = (rng() < eps) ? Math.floor(rng() * numB) : argmaxQ(singleQ_B, 0, numB);
            const rB = -0.1 + randn(rng);
            singleQ_B[bAct] += alpha * (rB - singleQ_B[bAct]);
          } else {
            singleQ_A[0] += alpha * (0 - singleQ_A[0]);
          }

          // Double Q: sum Q1+Q2 at A
          const sum0 = dQ1_A[0] + dQ2_A[0], sum1 = dQ1_A[1] + dQ2_A[1];
          const aD = (rng() < eps) ? (rng() < 0.5 ? 0 : 1) : (sum1 > sum0 ? 1 : (sum1 < sum0 ? 0 : (rng() < 0.5 ? 0 : 1)));
          if (aD === 1) {
            dLeft += 1;
            const flip1 = rng() < 0.5;
            if (flip1) {
              const bestB = argmaxQ(dQ1_B, 0, numB);
              dQ1_A[1] += alpha * (0 + dQ2_B[bestB] - dQ1_A[1]);
            } else {
              const bestB = argmaxQ(dQ2_B, 0, numB);
              dQ2_A[1] += alpha * (0 + dQ1_B[bestB] - dQ2_A[1]);
            }
            const sumB = dQ1_B.map((v, i) => v + dQ2_B[i]);
            const bAct = (rng() < eps) ? Math.floor(rng() * numB) : argmaxQ(sumB, 0, numB);
            const rB = -0.1 + randn(rng);
            if (rng() < 0.5) dQ1_B[bAct] += alpha * (rB - dQ1_B[bAct]);
            else dQ2_B[bAct] += alpha * (rB - dQ2_B[bAct]);
          } else {
            if (rng() < 0.5) dQ1_A[0] += alpha * (0 - dQ1_A[0]);
            else dQ2_A[0] += alpha * (0 - dQ2_A[0]);
          }
        }
        const sPct = (sLeft / B) * 100;
        const dPct = (dLeft / B) * 100;
        singleLeftMa = 0.86 * singleLeftMa + 0.14 * sPct;
        doubleLeftMa = 0.86 * doubleLeftMa + 0.14 * dPct;
        singleLeftHist.push(singleLeftMa);
        doubleLeftHist.push(doubleLeftMa);
        if (singleLeftHist.length > MAX_HIST) { singleLeftHist.shift(); doubleLeftHist.shift(); }
      }

      function resetAll(newSeed) {
        if (newSeed) seed += 19;
        rng = makeRng(seed);
        qSarsa = new Float64Array(ROWS * COLS * 4);
        qQL = new Float64Array(ROWS * COLS * 4);
        cliffEp = 0;
        sarsaTrainHist = []; qlTrainHist = [];
        for (let k = 0; k < 25; k++) runCliffEpisode();

        mbEp = 0;
        singleQ_A = [0, 0];
        singleQ_B = new Array(numB).fill(0);
        dQ1_A = [0, 0]; dQ2_A = [0, 0];
        dQ1_B = new Array(numB).fill(0);
        dQ2_B = new Array(numB).fill(0);
        singleLeftMa = 50; doubleLeftMa = 50;
        singleLeftHist = []; doubleLeftHist = [];
        for (let k = 0; k < 8; k++) runMaxBiasBatch();
        syncHost();
      }

      function syncHost() {
        if (typeof h.setFormula === "function") h.setFormula(FORMULAS[mode] || FORMULAS.cliff);
        if (typeof h.setHint === "function") {
          h.setHint(mode === "cliff"
            ? "蓝线=SARSA（安全绕行，训练回报高）；红线=Q-learning（贴崖捷径，测试贪心回报高）；调大 ε 观察两者差距扩大"
            : "左行进入状态 B 的真实期望为 -0.1（劣于右行 0），但单 Q 对 M 个噪声动作取最大产生正偏差；增大 M 观察高估加剧");
        }
        if (typeof h.setMetrics !== "function") return;
        if (mode === "cliff") {
          const sTr = sarsaTrainHist.length ? sarsaTrainHist[sarsaTrainHist.length - 1] : -100;
          const qTr = qlTrainHist.length ? qlTrainHist[qlTrainHist.length - 1] : -100;
          h.setMetrics([
            { label: "已训回合", value: String(cliffEp), tone: "brand" },
            { label: "训练探索回报 (SARSA/QL)", value: sTr.toFixed(1) + " / " + qTr.toFixed(1), tone: sTr > qTr ? "teal" : "gold" },
            { label: "测试贪心回报 (SARSA/QL)", value: sarsaEvalRet + " / " + qlEvalRet, tone: qlEvalRet >= sarsaEvalRet ? "green" : "muted" },
            { label: "最优安全 / 捷径步数", value: "15 步 / 13 步", tone: "muted" }
          ]);
        } else {
          const maxSingleB = singleQ_B.length ? Math.max(...singleQ_B) : 0;
          h.setMetrics([
            { label: "已训回合", value: String(mbEp), tone: "brand" },
            { label: "单 Q 选错(左行)率", value: singleLeftMa.toFixed(1) + "%", tone: singleLeftMa > 25 ? "red" : "gold" },
            { label: "Double Q 左行率", value: doubleLeftMa.toFixed(1) + "%", tone: "teal" },
            { label: "单 Q max Q(B,a)", value: (maxSingleB >= 0 ? "+" : "") + maxSingleB.toFixed(2) + " (真 -0.10)", tone: maxSingleB > 0 ? "red" : "green" }
          ]);
        }
      }

      let accum = 0, mAccum = 0;
      function update(dt) {
        const safeDt = clamp(Number(dt) || 0, 0, 0.05);
        accum += safeDt * speed * (mode === "cliff" ? 10 : 5);
        let steps = 0;
        while (accum >= 1 && steps < 25) {
          accum -= 1;
          if (mode === "cliff") runCliffEpisode(); else runMaxBiasBatch();
          steps++;
        }
        if (accum > 25) accum = 0;
        mAccum += safeDt;
        if (mAccum >= 0.14) { mAccum = 0; syncHost(); }
      }

      function renderCliff(ctx, w, height) {
        const compact = w < 720;
        const splitY = Math.round(height * 0.56);
        ctx.fillStyle = "#FFFFFF"; ctx.fillRect(0, 0, w, splitY);
        ctx.fillStyle = "#F8FAFC"; ctx.fillRect(0, splitY, w, height - splitY);
        ctx.strokeStyle = "#E2E8F0"; ctx.beginPath(); ctx.moveTo(0, splitY + 0.5); ctx.lineTo(w, splitY + 0.5); ctx.stroke();

        const padX = compact ? 14 : 36;
        const topSafe = w < 640 ? 108 : 64;
        const gridTop = topSafe + 18;
        const availW = w - padX * 2;
        const availH = Math.max(80, splitY - gridTop - 16);
        const cell = Math.min(availW / COLS, availH / ROWS);
        const gx0 = (w - cell * COLS) / 2;
        const gy0 = gridTop + (availH - cell * ROWS) / 2;

        ctx.font = "700 " + (compact ? 11.5 : 13) + "px " + FONT_SANS;
        ctx.fillStyle = P.navy; ctx.textAlign = "left"; ctx.textBaseline = "middle";
        ctx.fillText("4×12 悬崖行走网格：SARSA 安全路径（青） vs Q-learning 贴崖捷径（红）", padX, topSafe);

        // Draw grid
        for (let r = 0; r < ROWS; r++) {
          for (let c = 0; c < COLS; c++) {
            const x = gx0 + c * cell, y = gy0 + r * cell;
            if (isCliff(r, c)) {
              ctx.fillStyle = "#FEE2E2";
            } else if (r === ROWS - 1 && c === 0) {
              ctx.fillStyle = "#DBEAFE";
            } else if (isGoal(r, c)) {
              ctx.fillStyle = "#DCFCE7";
            } else {
              ctx.fillStyle = "#FFFFFF";
            }
            ctx.fillRect(x, y, cell, cell);
            ctx.strokeStyle = "#CBD5E1";
            ctx.lineWidth = 1;
            ctx.strokeRect(x, y, cell, cell);

            ctx.textAlign = "center"; ctx.textBaseline = "middle";
            if (isCliff(r, c)) {
              ctx.font = "700 10.5px " + FONT_SANS; ctx.fillStyle = P.red;
              ctx.fillText("悬崖", x + cell / 2, y + cell / 2 - 5);
              ctx.font = "500 9.5px " + FONT_MONO; ctx.fillText("-100", x + cell / 2, y + cell / 2 + 8);
            } else if (r === ROWS - 1 && c === 0) {
              ctx.font = "700 12px " + FONT_SANS; ctx.fillStyle = P.brand;
              ctx.fillText("起点 S", x + cell / 2, y + cell / 2);
            } else if (isGoal(r, c)) {
              ctx.font = "700 12px " + FONT_SANS; ctx.fillStyle = P.green;
              ctx.fillText("终点 G", x + cell / 2, y + cell / 2);
            } else {
              // Subtle Q-learning greedy arrow
              const base = idx(r, c);
              let best = 0, bv = -Infinity;
              for (let a = 0; a < 4; a++) if (qQL[base + a] > bv) { bv = qQL[base + a]; best = a; }
              ctx.font = "500 11px " + FONT_MONO; ctx.fillStyle = "rgba(100,116,139,0.45)";
              ctx.fillText(ARROWS[best], x + cell / 2, y + cell / 2);
            }
          }
        }

        // Draw learned greedy paths
        function drawPath(path, color, offset) {
          if (path.length < 2) return;
          ctx.save();
          ctx.strokeStyle = color;
          ctx.lineWidth = 3.2;
          ctx.lineCap = "round"; ctx.lineJoin = "round";
          ctx.beginPath();
          for (let i = 0; i < path.length; i++) {
            const px = gx0 + (path[i][1] + 0.5) * cell + offset;
            const py = gy0 + (path[i][0] + 0.5) * cell + offset;
            if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
          }
          ctx.stroke();
          ctx.restore();
        }
        drawPath(sarsaPath, P.teal, -4);
        drawPath(qlPath, P.red, 4);

        // Bottom: Left = Online Training Return | Right = Online vs Greedy Bar Summary
        const midX = Math.round(w * 0.64);
        const y0 = splitY + 34, y1 = height - 68;
        const x0 = padX + 14, x1 = midX - 20;

        ctx.font = "700 12px " + FONT_SANS; ctx.fillStyle = P.navy; ctx.textAlign = "left";
        ctx.fillText("训练期在线回报（带 ε-探索滑动均值，越高越好）", x0, splitY + 18);

        ctx.strokeStyle = "rgba(15,23,42,0.18)"; ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x0, y1); ctx.lineTo(x1, y1); ctx.stroke();

        const yMin = -110, yMax = -10;
        const mapY = v => y1 - ((clamp(v, yMin, yMax) - yMin) / (yMax - yMin)) * (y1 - y0);
        for (const tv of [-100, -50, -20]) {
          const gy = mapY(tv);
          ctx.strokeStyle = "rgba(15,23,42,0.06)";
          ctx.beginPath(); ctx.moveTo(x0, gy); ctx.lineTo(x1, gy); ctx.stroke();
          ctx.font = "500 9.5px " + FONT_MONO; ctx.fillStyle = P.subtle; ctx.textAlign = "right";
          ctx.fillText(String(tv), x0 - 4, gy + 3);
        }

        function plotCurve(arr, col) {
          if (arr.length < 2) return;
          ctx.strokeStyle = col; ctx.lineWidth = 2.2; ctx.beginPath();
          for (let i = 0; i < arr.length; i++) {
            const px = x0 + (i / (arr.length - 1)) * (x1 - x0);
            const py = mapY(arr[i]);
            if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
          }
          ctx.stroke();
        }
        plotCurve(qlTrainHist, P.red);
        plotCurve(sarsaTrainHist, P.teal);

        // Right summary comparison box
        const rx0 = midX + 12, rw = w - padX - rx0;
        ctx.font = "700 12px " + FONT_SANS; ctx.fillStyle = P.navy; ctx.textAlign = "left";
        ctx.fillText("训练期 vs 部署期（关掉 ε）核心对照", rx0, splitY + 18);
        const sTr = sarsaTrainHist.length ? sarsaTrainHist[sarsaTrainHist.length - 1] : -100;
        const qTr = qlTrainHist.length ? qlTrainHist[qlTrainHist.length - 1] : -100;
        const rows = [
          { name: "SARSA（同策略）", tr: sTr.toFixed(1), ev: String(sarsaEvalRet), note: "计入探索坠崖风险 → 绕远安全", col: P.teal },
          { name: "Q-learning（离策略）", tr: qTr.toFixed(1), ev: String(qlEvalRet), note: "学最优捷径 → 训练易坠崖，测试最优", col: P.red }
        ];
        rows.forEach((row, i) => {
          const ry = y0 + i * ((y1 - y0) * 0.50);
          drawRoundRect(ctx, rx0, ry, rw, (y1 - y0) * 0.44, 7);
          ctx.fillStyle = "#FFFFFF"; ctx.fill();
          ctx.strokeStyle = row.col; ctx.lineWidth = 1.3; ctx.stroke();
          ctx.font = "700 11.5px " + FONT_SANS; ctx.fillStyle = row.col; ctx.textAlign = "left";
          ctx.fillText(row.name, rx0 + 10, ry + 16);
          ctx.font = "600 10.5px " + FONT_MONO; ctx.fillStyle = P.ink;
          ctx.fillText("训练: " + row.tr + "   测试贪心: " + row.ev, rx0 + 10, ry + 33);
          if (rw > 180) {
            ctx.font = "500 10px " + FONT_SANS; ctx.fillStyle = P.subtle;
            ctx.fillText(row.note, rx0 + 10, ry + 48);
          }
        });
      }

      function renderMaxBias(ctx, w, height) {
        const compact = w < 720;
        const splitY = Math.round(height * 0.54);
        ctx.fillStyle = "#FFFFFF"; ctx.fillRect(0, 0, w, splitY);
        ctx.fillStyle = "#F8FAFC"; ctx.fillRect(0, splitY, w, height - splitY);
        ctx.strokeStyle = "#E2E8F0"; ctx.beginPath(); ctx.moveTo(0, splitY + 0.5); ctx.lineTo(w, splitY + 0.5); ctx.stroke();

        const padX = compact ? 14 : 34;
        const topSafe = w < 640 ? 108 : 64;
        ctx.font = "700 " + (compact ? 11.5 : 13) + "px " + FONT_SANS; ctx.fillStyle = P.navy; ctx.textAlign = "left"; ctx.textBaseline = "middle";
        ctx.fillText("最大化偏差机制：状态 B 的 M=" + numB + " 个噪声动作（真均值均为 -0.10）", padX, topSafe);

        // Top: Left = Single Q(B, a) bars | Right = Double Q1/Q2(B, a) bars
        const midX = Math.round(w * 0.50);
        const topY = topSafe + 32, baseY = splitY - 26;
        const yMin = -1.2, yMax = 1.4;
        const toY = v => baseY - ((clamp(v, yMin, yMax) - yMin) / (yMax - yMin)) * (baseY - topY);
        const zeroY = toY(0), trueY = toY(-0.1);

        function drawBarPanel(x0, x1, title, vals, accentCol, highlightMax) {
          ctx.font = "700 11px " + FONT_SANS; ctx.fillStyle = accentCol; ctx.textAlign = "left";
          ctx.fillText(title, x0, topSafe + 18);
          ctx.strokeStyle = "rgba(15,23,42,0.18)"; ctx.lineWidth = 1;
          ctx.beginPath(); ctx.moveTo(x0, zeroY); ctx.lineTo(x1, zeroY); ctx.stroke();
          ctx.strokeStyle = P.teal; ctx.setLineDash([4, 3]);
          ctx.beginPath(); ctx.moveTo(x0, trueY); ctx.lineTo(x1, trueY); ctx.stroke();
          ctx.setLineDash([]);

          const n = vals.length;
          const sw = (x1 - x0) / Math.max(1, n);
          const bw = Math.min(28, sw * 0.65);
          let maxI = 0;
          for (let i = 1; i < n; i++) if (vals[i] > vals[maxI]) maxI = i;
          for (let i = 0; i < n; i++) {
            const cx = x0 + (i + 0.5) * sw;
            const yv = toY(vals[i]);
            const top = Math.min(yv, zeroY);
            const bh = Math.max(2, Math.abs(zeroY - yv));
            drawRoundRect(ctx, cx - bw / 2, top, bw, bh, 3);
            ctx.fillStyle = (highlightMax && i === maxI && vals[i] > 0) ? P.red : accentCol;
            ctx.globalAlpha = (highlightMax && i === maxI) ? 0.95 : 0.55;
            ctx.fill();
            ctx.globalAlpha = 1;
          }
          ctx.font = "500 10px " + FONT_MONO; ctx.fillStyle = P.subtle; ctx.textAlign = "right";
          ctx.fillText("max=" + (vals[maxI] >= 0 ? "+" : "") + vals[maxI].toFixed(2), x1, topSafe + 18);
        }

        drawBarPanel(padX, midX - 20, "单 Q-learning：Q(B, a) 估值（取最大挑中正噪声尖峰！）", singleQ_B, P.red, true);
        const avgD = dQ1_B.map((v, i) => 0.5 * (v + dQ2_B[i]));
        drawBarPanel(midX + 20, w - padX, "Double Q-learning：解耦选评后的平均估值 (Q1+Q2)/2", avgD, P.teal, false);

        // Bottom: Left% curve over episodes
        const x0 = padX + 16, x1 = w - padX - 10;
        const y0 = splitY + 34, y1 = height - 68;
        ctx.font = "700 12px " + FONT_SANS; ctx.fillStyle = P.navy; ctx.textAlign = "left";
        ctx.fillText("状态 A 误选“向左（进入 B）”比例（最优理论下限 = ε/2 = " + (eps * 50).toFixed(1) + "%）", x0, splitY + 18);

        ctx.strokeStyle = "rgba(15,23,42,0.18)"; ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x0, y1); ctx.lineTo(x1, y1); ctx.stroke();

        const optY = y1 - (eps * 50 / 100) * (y1 - y0);
        ctx.strokeStyle = P.green; ctx.setLineDash([5, 4]);
        ctx.beginPath(); ctx.moveTo(x0, optY); ctx.lineTo(x1, optY); ctx.stroke();
        ctx.setLineDash([]);

        function plotPct(arr, col) {
          if (arr.length < 2) return;
          ctx.strokeStyle = col; ctx.lineWidth = 2.4; ctx.beginPath();
          for (let i = 0; i < arr.length; i++) {
            const px = x0 + (i / (arr.length - 1)) * (x1 - x0);
            const py = y1 - (clamp(arr[i], 0, 100) / 100) * (y1 - y0);
            if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
          }
          ctx.stroke();
        }
        plotPct(singleLeftHist, P.red);
        plotPct(doubleLeftHist, P.teal);

        ctx.font = "600 10.5px " + FONT_SANS; ctx.textAlign = "right";
        ctx.fillStyle = P.red; ctx.fillText("红=单 Q-learning", x1 - 120, splitY + 18);
        ctx.fillStyle = P.teal; ctx.fillText("青=Double Q", x1, splitY + 18);
      }

      function render(ctx, w, height) {
        if (!ctx) return;
        viewW = Math.max(320, Number(w) || viewW);
        viewH = Math.max(260, Number(height) || viewH);
        if (mode === "cliff") renderCliff(ctx, viewW, viewH);
        else renderMaxBias(ctx, viewW, viewH);
      }

      function onParam(id, val) {
        if (id === "mode") { mode = String(val); syncHost(); }
        else if (id === "eps") { eps = clamp(Number(val) || 0.1, 0.02, 0.25); syncHost(); }
        else if (id === "alpha") { alpha = clamp(Number(val) || 0.25, 0.05, 0.60); }
        else if (id === "numB") { numB = Math.round(clamp(Number(val) || 10, 2, 16)); resetAll(false); }
        else if (id === "speed") { speed = clamp(Number(val) || 5, 1, 15); }
      }

      resetAll(false);
      return {
        resize: (w, h2) => { viewW = w || viewW; viewH = h2 || viewH; },
        update, render, onParam,
        onAction: id => { if (id === "reset") resetAll(true); },
        onPointer: () => {},
        onKey: () => {},
        destroy: () => {}
      };
    }
  };

  if (global.RLLab && typeof global.RLLab.register === "function") {
    global.RLLab.register(SPEC);
  }
})(typeof window !== "undefined" ? window : globalThis);
