/* ==========================================================================
   RL Interactive Lessons v3.1 — Flagship Microworld Lab: ch12-offline-corridor
   Four-Door Corridor Offline RL Lab:
   Observe how standard off-policy Q-learning hallucinates over-optimistic OOD
   values on unseen doors, while BC / CQL (tunable kappa) / IQL (tunable tau)
   control extrapolation error and protect worst-case deployment return.
   ========================================================================== */
(function (global) {
  "use strict";

  const FONT_SANS = '-apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", "Noto Sans CJK SC", "Segoe UI", sans-serif';
  const FONT_MONO = 'ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace';

  const DOORS = 4;
  const FORMULAS = {
    cql: "\\mathcal L_{\\mathrm{CQL}}(Q) = \\mathcal L_{\\mathrm{TD}}(Q) + \\kappa_{\\mathrm{CQL}}\\,\\mathbb{E}_{s\\sim\\mathcal D}\\!\\Bigl[\\log\\sum_a e^{Q(s,a)} - \\mathbb{E}_{a\\sim\\hat b}[Q(s,a)]\\Bigr]",
    iql: "V_\\upsilon(s) = \\arg\\min_v\\,\\mathbb{E}_{a\\sim\\hat b(\\cdot\\mid s)}\\bigl[\\ell_\\upsilon^2(Q(s,a)-v)\\bigr], \\qquad \\text{全程只在已记录动作内回归}"
  };

  function clamp(v, lo, hi) { return v < lo ? lo : v > hi ? hi : v; }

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
    id: "ch12-offline-corridor",
    chapter: 12,
    title: "四门走廊离线覆盖缺口与 BC / CQL / IQL 控偏实验台",
    subtitle: "在固定离线数据集上对比普通 Q-learning、行为克隆（BC）、保守 Q 学习（CQL）与隐式 Q 学习（IQL）：调节末门覆盖缺口、CQL 保守权重 κ 与 IQL 分位数 υ",
    tag: "离线强化学习 · 覆盖缺口与保守控偏",
    formula: FORMULAS.cql,
    controls: [
      {
        id: "unseenBias",
        type: "slider",
        label: "未见动作外推初始偏置",
        min: 0.0,
        max: 2.5,
        step: 0.1,
        default: 1.6,
        format: v => "+" + v.toFixed(1)
      },
      {
        id: "kappa",
        type: "slider",
        label: "CQL 保守系数 $\\kappa$",
        min: 0.0,
        max: 2.0,
        step: 0.1,
        default: 0.8,
        format: v => v.toFixed(1)
      },
      {
        id: "tau",
        type: "slider",
        label: "IQL 上期望分位 $\\upsilon$",
        min: 0.50,
        max: 0.95,
        step: 0.05,
        default: 0.80,
        format: v => v.toFixed(2)
      },
      {
        id: "covLast",
        type: "toggle",
        label: "补齐末门前进行为数据",
        default: false
      },
      {
        id: "world",
        type: "select",
        label: "真实部署世界",
        options: [
          { value: "trap", label: "世界 B（未见门后是陷阱 r=-2）" },
          { value: "treasure", label: "世界 A（未见门后是宝藏 r=+3）" }
        ],
        default: "trap"
      },
      { id: "reset", type: "button", label: "重新拟合", tone: "primary" }
    ],

    mount: function mount(host) {
      const h = host || {};
      const P = Object.assign({
        brand: "#1E40AF", navy: "#0F172A", ink: "#111827", slate: "#334155",
        muted: "#4B5563", subtle: "#64748B", teal: "#0F766E", gold: "#B45309",
        red: "#B91C1C", green: "#15803D", rule: "#E2E8F0", white: "#FFFFFF"
      }, h.P || {});

      function readParam(id, fb) {
        if (!h.store) return fb;
        const v = typeof h.store.get === "function" ? h.store.get(id) : h.store[id];
        return v !== undefined ? v : fb;
      }

      let unseenBias = Number(readParam("unseenBias", 1.6));
      let kappa = Number(readParam("kappa", 0.8));
      let tau = Number(readParam("tau", 0.80));
      let covLast = Boolean(readParam("covLast", false));
      let world = String(readParam("world", "trap"));

      let viewW = h.width || 1100;
      let viewH = h.height || 640;

      // Exact deterministic offline corridor model (4 doors: s0, s1, s2, s3)
      // At each door s_i:
      //   action 0 = "安全退出" (always recorded, immediate terminal reward r_safe = [0.4, 0.6, 0.8, 1.0])
      //   action 1 = "推门前进" (recorded at s0, s1, s2 with N=[60, 40, 20]; at s3 N=0 unless covLast=true -> N=15)
      // True reward of pushing door s3: trap -> -2.0, treasure -> +3.0
      const SAFE_R = [0.4, 0.6, 0.8, 1.0];
      const GAMMA = 0.90;

      let iter = 0;
      // Q tables [door][2]: 0=safe, 1=push
      let qStd = [], qCQL = [], qIQL = [], vIQL = [];
      let histStd = [], histCQL = [], histIQL = [];

      function counts(i) {
        if (i === 0) return [30, 60];
        if (i === 1) return [25, 40];
        if (i === 2) return [20, 20];
        return covLast ? [25, 15] : [35, 0];
      }

      function trueFinalPushReward() { return world === "trap" ? -2.0 : 3.0; }

      function evalGreedy(Q) {
        // Deploy greedy policy from s0 in true world
        let ret = 0, disc = 1.0;
        for (let i = 0; i < DOORS; i++) {
          const act = Q[i][1] > Q[i][0] ? 1 : 0;
          if (act === 0) { ret += disc * SAFE_R[i]; break; }
          if (i === DOORS - 1) { ret += disc * trueFinalPushReward(); break; }
          disc *= GAMMA;
        }
        return ret;
      }

      function evalBC() {
        // Behavior policy pushes s0..s2 with high prob, exits safely at s3 when N_push=0
        let ret = 0, disc = 1.0;
        for (let i = 0; i < DOORS; i++) {
          const [n0, n1] = counts(i);
          const p1 = n1 / (n0 + n1);
          ret += disc * (1 - p1) * SAFE_R[i];
          if (i === DOORS - 1) ret += disc * p1 * trueFinalPushReward();
          disc *= GAMMA * p1;
        }
        return ret;
      }

      function resetFit() {
        iter = 0;
        qStd = Array.from({ length: DOORS }, () => [0.2, unseenBias]);
        qCQL = Array.from({ length: DOORS }, () => [0.2, unseenBias]);
        qIQL = Array.from({ length: DOORS }, () => [0.2, unseenBias]);
        vIQL = [0.2, 0.2, 0.2, 0.2];
        histStd = []; histCQL = []; histIQL = [];
        for (let k = 0; k < 4; k++) stepFit();
        syncHost();
      }

      function stepFit() {
        if (iter >= 120) return;
        iter += 1;
        const lr = 0.14;
        const r3Push = trueFinalPushReward();

        // 1. Standard Offline Q-learning (updates ONLY seen (s,a), queries max_{a'} Q(s',a') including UNSEEN!)
        const nextStd = qStd.map(r => r.slice());
        for (let i = 0; i < DOORS; i++) {
          const [n0, n1] = counts(i);
          if (n0 > 0) nextStd[i][0] += lr * (SAFE_R[i] - qStd[i][0]);
          if (n1 > 0) {
            const tgt = (i < DOORS - 1) ? GAMMA * Math.max(qStd[i + 1][0], qStd[i + 1][1]) : r3Push;
            nextStd[i][1] += lr * (tgt - qStd[i][1]);
          }
          // Unseen action (n1==0) keeps optimistic extrapolation + slight drift upward via function-approx coupling
          if (n1 === 0) nextStd[i][1] = clamp(qStd[i][1] + 0.015 * unseenBias, -3, 3.8);
        }
        qStd = nextStd;

        // 2. CQL: TD update on seen (s,a) + conservative penalty pushing down logsumexp(Q) & pulling up data Q
        const nextCQL = qCQL.map(r => r.slice());
        for (let i = 0; i < DOORS; i++) {
          const [n0, n1] = counts(i);
          const tot = n0 + n1;
          const b0 = n0 / tot, b1 = n1 / tot;
          const m = Math.max(qCQL[i][0], qCQL[i][1]);
          const e0 = Math.exp(qCQL[i][0] - m), e1 = Math.exp(qCQL[i][1] - m);
          const sm0 = e0 / (e0 + e1), sm1 = e1 / (e0 + e1);
          // TD + CQL gradient: -kappa * (softmax(a) - b(a))
          if (n0 > 0) nextCQL[i][0] += lr * ((SAFE_R[i] - qCQL[i][0]) - kappa * (sm0 - b0));
          if (n1 > 0) {
            const tgt = (i < DOORS - 1) ? GAMMA * Math.max(qCQL[i + 1][0], qCQL[i + 1][1]) : r3Push;
            nextCQL[i][1] += lr * ((tgt - qCQL[i][1]) - kappa * (sm1 - b1));
          } else {
            // Unseen action feels pure conservative push-down -kappa * softmax(1)
            nextCQL[i][1] += lr * (-kappa * sm1 * 1.45);
          }
          nextCQL[i][0] = clamp(nextCQL[i][0], -3.5, 3.5);
          nextCQL[i][1] = clamp(nextCQL[i][1], -3.5, 3.5);
        }
        qCQL = nextCQL;

        // 3. IQL: In-sample expectile regression V_tau(s) using ONLY seen actions; Q targets use V_tau(s') (NEVER unseen!)
        const nextV = vIQL.slice();
        const nextIQL = qIQL.map(r => r.slice());
        for (let i = 0; i < DOORS; i++) {
          const [n0, n1] = counts(i);
          const tot = n0 + n1;
          // Expectile gradient on seen actions only
          let gv = 0;
          if (n0 > 0) {
            const d0 = qIQL[i][0] - vIQL[i];
            gv += (n0 / tot) * (d0 >= 0 ? tau : (1 - tau)) * d0;
          }
          if (n1 > 0) {
            const d1 = qIQL[i][1] - vIQL[i];
            gv += (n1 / tot) * (d1 >= 0 ? tau : (1 - tau)) * d1;
          }
          nextV[i] += lr * 1.4 * gv;
          if (n0 > 0) nextIQL[i][0] += lr * (SAFE_R[i] - qIQL[i][0]);
          if (n1 > 0) {
            const tgt = (i < DOORS - 1) ? GAMMA * vIQL[i + 1] : r3Push;
            nextIQL[i][1] += lr * (tgt - qIQL[i][1]);
          } else {
            // In-sample policy extraction (AWR) strictly masks unseen actions (effective score = -inf / below safe)
            nextIQL[i][1] = -0.5;
          }
        }
        vIQL = nextV;
        qIQL = nextIQL;

        histStd.push(evalGreedy(qStd));
        histCQL.push(evalGreedy(qCQL));
        histIQL.push(evalGreedy(qIQL));
      }

      function syncHost() {
        if (typeof h.setFormula === "function") h.setFormula(kappa > 0 ? FORMULAS.cql : FORMULAS.iql);
        if (typeof h.setHint === "function") {
          h.setHint("观察末门 s3（推门记录 N=0）：普通 Q-learning 受外推高估误选推门踩陷阱；CQL 压低未见动作，IQL 只在已见动作内做上期望分位回归");
        }
        if (typeof h.setMetrics !== "function") return;
        const rStd = evalGreedy(qStd), rCQL = evalGreedy(qCQL), rIQL = evalGreedy(qIQL), rBC = evalBC();
        h.setMetrics([
          { label: "拟合轮数", value: iter + " / 120", tone: "brand" },
          { label: "普通 Q 部署回报", value: rStd.toFixed(2), tone: rStd < 0 ? "red" : "gold" },
          { label: "CQL / IQL 回报", value: rCQL.toFixed(2) + " / " + rIQL.toFixed(2), tone: "teal" },
          { label: "行为克隆 BC 回报", value: rBC.toFixed(2), tone: "muted" }
        ]);
      }

      let accum = 0, mAccum = 0;
      function update(dt) {
        const safeDt = clamp(Number(dt) || 0, 0, 0.05);
        accum += safeDt * 18;
        let k = 0;
        while (accum >= 1 && k < 6) { accum -= 1; stepFit(); k++; }
        if (accum > 6) accum = 0;
        mAccum += safeDt;
        if (mAccum >= 0.12) { mAccum = 0; syncHost(); }
      }

      function render(ctx, w, height) {
        if (!ctx) return;
        viewW = Math.max(320, Number(w) || viewW);
        viewH = Math.max(260, Number(height) || viewH);
        const compact = viewW < 720;
        const splitY = Math.round(viewH * 0.56);
        const padX = compact ? 16 : 30;

        ctx.fillStyle = "#FFFFFF"; ctx.fillRect(0, 0, viewW, splitY);
        ctx.fillStyle = "#F8FAFC"; ctx.fillRect(0, splitY, viewW, viewH - splitY);
        ctx.strokeStyle = "#E2E8F0"; ctx.beginPath(); ctx.moveTo(0, splitY + 0.5); ctx.lineTo(viewW, splitY + 0.5); ctx.stroke();

        const topSafe = viewW < 640 ? 108 : 64;
        ctx.font = "700 " + (compact ? 11.5 : 13) + "px " + FONT_SANS; ctx.fillStyle = P.navy; ctx.textAlign = "left"; ctx.textBaseline = "middle";
        ctx.fillText("四门走廊各门估值对照：普通 Q（红） vs CQL（蓝） vs IQL（青）", padX, topSafe);
        if (!compact) {
          ctx.font = "500 11px " + FONT_SANS; ctx.fillStyle = P.subtle; ctx.textAlign = "left";
          ctx.fillText("真实末门推门奖励 = " + (world === "trap" ? "-2.0（陷阱）" : "+3.0（宝藏）") + " · 安全退出 = +1.0", padX, topSafe + 16);
        }

        // Top: 4 door cards (4x1 on desktop, 2x2 grid on compact screens)
        const gap = compact ? 8 : 14;
        const cols = compact ? 2 : DOORS;
        const rowsN = compact ? 2 : 1;
        const cardW = (viewW - padX * 2 - gap * (cols - 1)) / cols;
        const cardAreaY = topSafe + (compact ? 16 : 28);
        const cardH = Math.max(76, (splitY - cardAreaY - 12 - gap * (rowsN - 1)) / rowsN);

        for (let i = 0; i < DOORS; i++) {
          const colIdx = i % cols;
          const rowIdx = Math.floor(i / cols);
          const cx = padX + colIdx * (cardW + gap);
          const cardY = cardAreaY + rowIdx * (cardH + gap);
          const [n0, n1] = counts(i);
          const ood = (n1 === 0);

          drawRoundRect(ctx, cx, cardY, cardW, cardH, 8);
          ctx.fillStyle = ood ? "#FEF2F2" : "#FFFFFF"; ctx.fill();
          ctx.strokeStyle = ood ? P.red : "#CBD5E1"; ctx.lineWidth = ood ? 1.6 : 1.1; ctx.stroke();

          ctx.font = "700 " + (compact ? 11 : 12) + "px " + FONT_SANS; ctx.fillStyle = ood ? P.red : P.navy; ctx.textAlign = "left";
          ctx.fillText("第 " + (i + 1) + " 门 s" + i, cx + 8, cardY + 15);

          ctx.font = "600 9px " + FONT_MONO; ctx.fillStyle = ood ? P.red : P.subtle; ctx.textAlign = "right";
          ctx.fillText(ood ? "推 N=0(OOD)" : ("退:" + n0 + " 推:" + n1), cx + cardW - 7, cardY + 15);

          // Draw 3 mini rows: Std Q, CQL, IQL comparing Safe(a0) vs Push(a1)
          const algos = [
            { name: "普通Q", q: qStd[i], col: P.red },
            { name: "CQL", q: qCQL[i], col: P.brand },
            { name: "IQL", q: qIQL[i], col: P.teal }
          ];
          const rStart = cardY + (compact ? 30 : 36);
          const rStep = Math.max(compact ? 18 : 26, (cardH - (compact ? 34 : 44)) / 3);
          algos.forEach((al, idx2) => {
            const ry = rStart + idx2 * rStep;
            const pickPush = al.q[1] > al.q[0];
            ctx.font = "700 10px " + FONT_SANS; ctx.fillStyle = al.col; ctx.textAlign = "left";
            ctx.fillText(al.name, cx + 8, ry + 6);
            ctx.font = "600 9.5px " + FONT_MONO; ctx.fillStyle = P.ink; ctx.textAlign = "right";
            const pushTxt = (idx2 === 2 && ood) ? "禁查" : al.q[1].toFixed(2);
            ctx.fillText("退 " + al.q[0].toFixed(2) + " | 推 " + pushTxt, cx + cardW - 7, ry + 6);

            if (!compact) {
              const badgeTxt = pickPush ? (ood ? "误选推门！" : "选推门 →") : "选安全退出";
              ctx.font = "600 9.5px " + FONT_SANS;
              ctx.fillStyle = (pickPush && ood) ? P.red : (pickPush ? P.brand : P.teal);
              ctx.textAlign = "left";
              ctx.fillText(badgeTxt, cx + 8, ry + 20);
            }
          });
        }

        // Bottom: Left = Deployment Return Bars | Right = Convergence Curve (clears bottom KaTeX card)
        const midX = Math.round(viewW * 0.44);
        const y0 = splitY + 32, y1 = viewH - 68;
        const rStd = evalGreedy(qStd), rCQL = evalGreedy(qCQL), rIQL = evalGreedy(qIQL), rBC = evalBC();

        ctx.font = "700 " + (compact ? 11 : 12) + "px " + FONT_SANS; ctx.fillStyle = P.navy; ctx.textAlign = "left";
        ctx.fillText(compact ? "真实部署回报（起点 s0）" : "真实环境部署回报对比（起点 s0 出发）", padX, splitY + 18);

        const bars = [
          { name: "普通 Q", v: rStd, col: P.red },
          { name: "行为克隆 BC", v: rBC, col: P.subtle },
          { name: "CQL (κ=" + kappa.toFixed(1) + ")", v: rCQL, col: P.brand },
          { name: "IQL (υ=" + tau.toFixed(2) + ")", v: rIQL, col: P.teal }
        ];
        const bx0 = padX + 90, bx1 = midX - 24;
        const bMin = -2.2, bMax = 2.6;
        const toBX = v => bx0 + ((clamp(v, bMin, bMax) - bMin) / (bMax - bMin)) * Math.max(60, bx1 - bx0);
        const zX = toBX(0);

        ctx.strokeStyle = "rgba(15,23,42,0.22)"; ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(zX, y0); ctx.lineTo(zX, y1); ctx.stroke();

        const rowH = (y1 - y0) / bars.length;
        bars.forEach((b, i) => {
          const cy = y0 + (i + 0.5) * rowH;
          ctx.font = "600 10.5px " + FONT_SANS; ctx.fillStyle = b.col; ctx.textAlign = "left";
          ctx.fillText(b.name, padX, cy + 3);
          const vx = toBX(b.v);
          const left = Math.min(zX, vx), bw2 = Math.max(3, Math.abs(vx - zX));
          drawRoundRect(ctx, left, cy - 7, bw2, 14, 3);
          ctx.fillStyle = b.col; ctx.globalAlpha = 0.85; ctx.fill(); ctx.globalAlpha = 1;
          ctx.font = "700 10px " + FONT_MONO; ctx.fillStyle = b.col;
          ctx.textAlign = b.v >= 0 ? "left" : "right";
          ctx.fillText((b.v >= 0 ? "+" : "") + b.v.toFixed(2), b.v >= 0 ? vx + 5 : vx - 5, cy + 3);
        });

        // Right: Return over offline gradient iterations
        const rx0 = midX + 20, rx1 = viewW - padX;
        ctx.font = "700 " + (compact ? 11 : 12) + "px " + FONT_SANS; ctx.fillStyle = P.navy; ctx.textAlign = "left";
        ctx.fillText(compact ? "拟合迭代回报演化" : "离线拟合迭代中的真实部署回报演化", rx0, splitY + 18);

        ctx.strokeStyle = "rgba(15,23,42,0.18)"; ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(rx0, y0); ctx.lineTo(rx0, y1); ctx.lineTo(rx1, y1); ctx.stroke();
        const mapRY = v => y1 - ((clamp(v, -2.0, 2.5) + 2.0) / 4.5) * (y1 - y0);
        const ryZero = mapRY(0);
        ctx.strokeStyle = "rgba(15,23,42,0.10)"; ctx.setLineDash([4, 3]);
        ctx.beginPath(); ctx.moveTo(rx0, ryZero); ctx.lineTo(rx1, ryZero); ctx.stroke();
        ctx.setLineDash([]);

        function drawCurve(arr, col, width) {
          if (arr.length < 2) return;
          ctx.strokeStyle = col; ctx.lineWidth = width; ctx.beginPath();
          for (let i = 0; i < arr.length; i++) {
            const x = rx0 + (i / (arr.length - 1)) * (rx1 - rx0);
            const y = mapRY(arr[i]);
            if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
          }
          ctx.stroke();
        }
        drawCurve(histStd, P.red, 2.0);
        drawCurve(histCQL, P.brand, 2.3);
        drawCurve(histIQL, P.teal, 2.3);
      }

      function onParam(id, val) {
        if (id === "unseenBias") { unseenBias = clamp(Number(val), 0, 2.5); resetFit(); }
        else if (id === "kappa") { kappa = clamp(Number(val), 0, 2.0); resetFit(); }
        else if (id === "tau") { tau = clamp(Number(val), 0.50, 0.95); resetFit(); }
        else if (id === "covLast") { covLast = Boolean(val); resetFit(); }
        else if (id === "world") { world = String(val); resetFit(); }
      }

      resetFit();
      return {
        resize: (w, h2) => { viewW = w || viewW; viewH = h2 || viewH; },
        update, render, onParam,
        onAction: id => { if (id === "reset") resetFit(); },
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
