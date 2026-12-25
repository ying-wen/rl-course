/* ==========================================================================
   RL Interactive Lessons v3.1 — Flagship Microworld Lab: ch09-deadly-triad
   Interactive Deadly Triad & Baird Star Divergence Lab:
   Toggle ANY ONE of the three switches (Function Approximation / Bootstrapping
   / Off-Policy) and immediately watch exponential divergence collapse into
   guaranteed convergence, in both the 2-State (w -> 2w) and Baird 7-Star MDPs.
   ========================================================================== */
(function (global) {
  "use strict";

  const FONT_SANS = '-apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", "Noto Sans CJK SC", "Segoe UI", sans-serif';
  const FONT_MONO = 'ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace';

  const MAX_HIST = 260;

  const FORMULAS = {
    triad_on: "\\mathbb{E}_{d_b}[\\Delta w] = \\alpha\\bigl(0.95\\cdot 1\\cdot(0.9\\cdot 2w - w) + 0.05\\cdot 2\\cdot(0.9\\cdot 2w - 2w)\\bigr) = +0.74\\,\\alpha w \\;\\Longrightarrow\\; w_t\\to\\infty",
    triad_off: "\\text{关闭致命三元组任一开关} \\;\\Longrightarrow\\; \\text{期望更新指向真值 } v_\\pi \\equiv 0,\\; \\|\\mathbf w_t\\|\\to 0",
    baird_on: "\\text{Baird 七星反例：}\\hat v(s_i)=2w_i+w_8\\;(i\\le 6),\\;\\hat v(s_7)=w_7+2w_8,\\; \\gamma=0.99\\;\\Longrightarrow\\;\\|\\mathbf w_t\\|\\to\\infty"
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
    id: "ch09-deadly-triad",
    chapter: 9,
    title: "致命三元组实时发散与 Baird 七星反例实验台",
    subtitle: "亲手拨动三个独立开关（函数逼近 / 自举更新 / 离策略分布）：三项齐开时参数呈指数爆炸，关闭任意一项即可立刻恢复稳定收敛",
    tag: "函数逼近 · 致命三元组三开关",
    formula: FORMULAS.triad_on,
    controls: [
      {
        id: "scene",
        type: "select",
        label: "反例环境",
        options: [
          { value: "two", label: "二状态反例（w → 2w，直观解析）" },
          { value: "baird", label: "Baird 七星反例（7 状态 8 权重）" }
        ],
        default: "two"
      },
      { id: "swFA", type: "toggle", label: "① 函数逼近（共享权重）", default: true },
      { id: "swBoot", type: "toggle", label: "② 自举更新（TD vs MC）", default: true },
      { id: "swOff", type: "toggle", label: "③ 离策略分布（d_b ≠ d_π）", default: true },
      {
        id: "alpha",
        type: "slider",
        label: "步长 $\\alpha$",
        min: 0.01,
        max: 0.15,
        step: 0.01,
        default: 0.05,
        format: v => v.toFixed(2)
      },
      {
        id: "gamma",
        type: "slider",
        label: "折扣率 $\\gamma$",
        min: 0.50,
        max: 0.99,
        step: 0.01,
        default: 0.90,
        format: v => v.toFixed(2)
      },
      { id: "reset", type: "button", label: "重置权重", tone: "primary" }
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

      let scene = String(readParam("scene", "two"));
      let swFA = Boolean(readParam("swFA", true));
      let swBoot = Boolean(readParam("swBoot", true));
      let swOff = Boolean(readParam("swOff", true));
      let alpha = Number(readParam("alpha", 0.05)) || 0.05;
      let gamma = Number(readParam("gamma", 0.90)) || 0.90;

      let viewW = h.width || 1100;
      let viewH = h.height || 640;

      // Two-state vars (either shared w or tabular [v0, v1])
      let wTwo = 1.0;
      let tabTwo = [1.0, 2.0];
      // Baird 7-star vars: 8 weights [w1..w6, w7, w8], or tabular [v1..v7]
      let wBaird = [1, 1, 1, 1, 1, 1, 10, 1];
      let tabBaird = [3, 3, 3, 3, 3, 3, 12];

      let stepT = 0;
      let normHist = [];
      let errHist = [];
      let pausedCap = false;

      function currentValues() {
        if (scene === "two") {
          return swFA ? [wTwo, 2 * wTwo] : [tabTwo[0], tabTwo[1]];
        }
        if (swFA) {
          const vals = [];
          for (let i = 0; i < 6; i++) vals.push(2 * wBaird[i] + wBaird[7]);
          vals.push(wBaird[6] + 2 * wBaird[7]);
          return vals;
        }
        return tabBaird.slice();
      }

      function currentNorm() {
        if (scene === "two") {
          return swFA ? Math.abs(wTwo) : Math.hypot(tabTwo[0], tabTwo[1]);
        }
        const arr = swFA ? wBaird : tabBaird;
        let s = 0;
        for (const x of arr) s += x * x;
        return Math.sqrt(s);
      }

      function currentRmsve() {
        const vals = currentValues();
        let s = 0;
        for (const v of vals) s += v * v;
        return Math.sqrt(s / vals.length);
      }

      function resetSim() {
        wTwo = 1.0;
        tabTwo = [1.0, 2.0];
        wBaird = [1, 1, 1, 1, 1, 1, 10, 1];
        tabBaird = [3, 3, 3, 3, 3, 3, 12];
        stepT = 0;
        pausedCap = false;
        normHist = [currentNorm()];
        errHist = [currentRmsve()];
        syncHost();
      }

      function stepOnce() {
        if (pausedCap) return;
        stepT += 1;
        if (scene === "two") {
          // True reward = 0 everywhere; target policy pi always goes to s1 (s0->s1, s1->s1).
          // Off-policy sampling: d_b = (0.95, 0.05); On-policy stationary d_pi = (0, 1) -> use (0.05, 0.95) for smooth visual demo
          const p0 = swOff ? 0.95 : 0.05;
          const p1 = 1 - p0;
          if (swFA) {
            const v0 = wTwo, v1 = 2 * wTwo;
            const target0 = swBoot ? (gamma * v1) : 0; // MC true return is 0
            const target1 = swBoot ? (gamma * v1) : 0;
            const dw = alpha * (p0 * 1.0 * (target0 - v0) + p1 * 2.0 * (target1 - v1));
            wTwo += dw;
            if (Math.abs(wTwo) > 1e5) { wTwo = Math.sign(wTwo) * 1e5; pausedCap = true; }
          } else {
            const v0 = tabTwo[0], v1 = tabTwo[1];
            const t0 = swBoot ? (gamma * v1) : 0;
            const t1 = swBoot ? (gamma * v1) : 0;
            tabTwo[0] += alpha * p0 * (t0 - v0);
            tabTwo[1] += alpha * p1 * (t1 - v1);
          }
        } else {
          // Baird 7-star: states 0..5 upper, state 6 lower; target policy always transitions to state 6 (reward 0).
          // Off-policy behavior visits each of 7 states uniformly (1/7 each); On-policy visits state 6 with ~0.95 prob.
          const probs = swOff
            ? [1/7, 1/7, 1/7, 1/7, 1/7, 1/7, 1/7]
            : [0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.94];
          const gEff = gamma;
          if (swFA) {
            const v7 = wBaird[6] + 2 * wBaird[7];
            const dw = new Array(8).fill(0);
            for (let i = 0; i < 6; i++) {
              const vi = 2 * wBaird[i] + wBaird[7];
              const delta = (swBoot ? gEff * v7 : 0) - vi;
              dw[i] += probs[i] * 2 * delta;
              dw[7] += probs[i] * 1 * delta;
            }
            const delta7 = (swBoot ? gEff * v7 : 0) - v7;
            dw[6] += probs[6] * 1 * delta7;
            dw[7] += probs[6] * 2 * delta7;
            for (let k = 0; k < 8; k++) wBaird[k] += alpha * dw[k];
            if (currentNorm() > 1e5) pausedCap = true;
          } else {
            const v7 = tabBaird[6];
            for (let i = 0; i < 7; i++) {
              const target = swBoot ? gEff * v7 : 0;
              tabBaird[i] += alpha * probs[i] * (target - tabBaird[i]);
            }
          }
        }
        normHist.push(currentNorm());
        errHist.push(currentRmsve());
        if (normHist.length > MAX_HIST) { normHist.shift(); errHist.shift(); }
      }

      function allThreeOn() { return swFA && swBoot && swOff; }

      function syncHost() {
        const triad = allThreeOn();
        if (typeof h.setFormula === "function") {
          h.setFormula(!triad ? FORMULAS.triad_off : (scene === "baird" ? FORMULAS.baird_on : FORMULAS.triad_on));
        }
        if (typeof h.setHint === "function") {
          h.setHint(triad
            ? "三开关全开（致命三元组激活）：试着关闭底部 ①/②/③ 任意一个开关，观察参数立刻掉头收敛！"
            : "已断开致命三元组（关闭了 " + (!swFA ? "函数逼近" : !swBoot ? "自举" : "离策略") + "）：参数稳步收敛至真值 0！");
        }
        if (typeof h.setMetrics !== "function") return;
        const nrm = currentNorm();
        const rms = currentRmsve();
        const driftSign = (scene === "two" && swFA && swBoot)
          ? ((swOff ? 0.95 : 0.05) * (2 * gamma - 1) + (swOff ? 0.05 : 0.95) * 4 * (gamma - 1))
          : null;
        h.setMetrics([
          { label: "迭代步数 t", value: String(stepT), tone: "brand" },
          { label: "三元组状态", value: triad ? "三项齐开 · 发散风险" : "已断开 · 稳定收敛", tone: triad ? "red" : "green" },
          { label: "参数范数 ‖w‖", value: nrm > 999 ? nrm.toExponential(2) : nrm.toFixed(3), tone: nrm > 20 ? "red" : "teal" },
          { label: driftSign !== null ? "二状态漂移系数" : "价值均方根误差", value: driftSign !== null ? (driftSign >= 0 ? "+" : "") + driftSign.toFixed(3) + "·αw" : rms.toFixed(3), tone: (driftSign !== null && driftSign > 0) ? "red" : "green" }
        ]);
      }

      let accum = 0, mAccum = 0;
      function update(dt) {
        const safeDt = clamp(Number(dt) || 0, 0, 0.05);
        accum += safeDt * 22;
        let k = 0;
        while (accum >= 1 && k < 12) { accum -= 1; stepOnce(); k++; }
        if (accum > 12) accum = 0;
        mAccum += safeDt;
        if (mAccum >= 0.10) { mAccum = 0; syncHost(); }
      }

      function render(ctx, w, height) {
        if (!ctx) return;
        viewW = Math.max(320, Number(w) || viewW);
        viewH = Math.max(260, Number(height) || viewH);
        const compact = viewW < 720;
        const splitY = Math.round(viewH * 0.54);
        const padX = compact ? 16 : 32;
        const triad = allThreeOn();

        ctx.fillStyle = "#FFFFFF"; ctx.fillRect(0, 0, viewW, splitY);
        ctx.fillStyle = "#F8FAFC"; ctx.fillRect(0, splitY, viewW, viewH - splitY);
        ctx.strokeStyle = "#E2E8F0"; ctx.beginPath(); ctx.moveTo(0, splitY + 0.5); ctx.lineTo(viewW, splitY + 0.5); ctx.stroke();

        // Top Header + 3 Switch Pills (placed safely below top-right HUD metrics)
        const topSafe = viewW < 640 ? 112 : 64;
        ctx.font = "700 " + (compact ? 11.5 : 13) + "px " + FONT_SANS; ctx.fillStyle = P.navy; ctx.textAlign = "left"; ctx.textBaseline = "middle";
        ctx.fillText(scene === "two" ? "二状态反例：φ(s0)=1, φ(s1)=2（真实回报恒为 0）" : "Baird 七星反例：6 个上态与 1 个下态共享权重 w8", padX, topSafe);

        const pills = [
          { label: "① 函数逼近", on: swFA },
          { label: "② 自举 TD", on: swBoot },
          { label: "③ 离策略", on: swOff }
        ];
        let px = padX;
        const pillY = topSafe + 14;
        for (let i = 0; i < pills.length; i++) {
          const pl = pills[i];
          const txt = pl.label + (pl.on ? " 开" : " 关");
          ctx.font = "700 10.5px " + FONT_SANS;
          const tw = ctx.measureText(txt).width + 14;
          drawRoundRect(ctx, px, pillY, tw, 20, 10);
          ctx.fillStyle = pl.on ? (triad ? "rgba(185,28,28,0.12)" : "rgba(30,64,175,0.10)") : "rgba(15,118,110,0.12)";
          ctx.fill();
          ctx.strokeStyle = pl.on ? (triad ? P.red : P.brand) : P.teal;
          ctx.lineWidth = 1.1; ctx.stroke();
          ctx.fillStyle = pl.on ? (triad ? P.red : P.brand) : P.teal;
          ctx.textAlign = "center";
          ctx.fillText(txt, px + tw / 2, pillY + 10);
          px += tw + 8;
        }

        // Top Visual: State Value Bars (below header & switch pills)
        const vals = currentValues();
        const maxAbs = Math.max(2.5, ...vals.map(Math.abs));
        const topY = pillY + 34, baseY = splitY - 30;
        const barAreaH = Math.max(54, baseY - topY);
        const n = vals.length;
        const sw = (viewW - padX * 2) / n;
        const bw = Math.min(96, sw * 0.46);

        ctx.strokeStyle = "rgba(15,23,42,0.22)"; ctx.lineWidth = 1.1;
        ctx.beginPath(); ctx.moveTo(padX, baseY); ctx.lineTo(viewW - padX, baseY); ctx.stroke();

        for (let i = 0; i < n; i++) {
          const cx = padX + (i + 0.5) * sw;
          const v = vals[i];
          const frac = clamp(Math.abs(v) / maxAbs, 0, 1);
          const bh = Math.max(3, frac * barAreaH);
          const by = baseY - bh;
          drawRoundRect(ctx, cx - bw / 2, by, bw, bh, 5);
          ctx.fillStyle = triad && Math.abs(v) > 3 ? "rgba(185,28,28,0.78)" : (i === n - 1 ? "rgba(15,118,110,0.75)" : "rgba(59,130,246,0.72)");
          ctx.fill();

          ctx.font = "700 11px " + FONT_MONO; ctx.fillStyle = triad && Math.abs(v) > 3 ? P.red : P.navy; ctx.textAlign = "center";
          const vStr = Math.abs(v) > 999 ? v.toExponential(1) : v.toFixed(2);
          ctx.fillText(vStr, cx, Math.max(topY - 6, by - 9));

          ctx.font = "600 11px " + FONT_SANS; ctx.fillStyle = P.slate;
          const sName = scene === "two" ? (i === 0 ? "状态 s0 (1·w)" : "状态 s1 (2·w)") : (i < 6 ? "上态 s" + (i + 1) : "下态 s7");
          ctx.fillText(sName, cx, baseY + 14);
        }

        // Bottom: Left = Parameter Norm Trajectory ||w_t|| | Right = Diagnostic Verdict (stacked cleanly on mobile)
        const midX = compact ? viewW - padX : Math.round(viewW * 0.65);
        const x0 = padX + 8, x1 = compact ? (viewW - padX - 4) : (midX - 20);
        const y0 = splitY + (compact ? 42 : 34), y1 = viewH - 68;
        const maxNorm = Math.max(2, ...normHist);
        const useLog = maxNorm > 25;

        ctx.font = "700 " + (compact ? 11 : 12) + "px " + FONT_SANS; ctx.fillStyle = P.navy; ctx.textAlign = "left";
        ctx.fillText("参数范数 ‖w_t‖ 演化轨迹" + (useLog ? "（对数纵轴 · 指数爆炸！）" : "（线性纵轴）"), x0, splitY + 16);
        if (compact) {
          ctx.font = "600 10.5px " + FONT_SANS; ctx.fillStyle = triad ? P.red : P.teal;
          ctx.fillText(triad ? "诊断：三项齐开形成正反馈发散，关闭任一开关即收敛" : "诊断：发散回路已切断，参数稳定收敛至真值 0", x0, splitY + 31);
        }

        ctx.strokeStyle = "rgba(15,23,42,0.18)"; ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x0, y1); ctx.lineTo(x1, y1); ctx.stroke();

        const mapY = val => {
          if (useLog) {
            const lv = Math.log10(Math.max(1e-3, val));
            const lmax = Math.log10(maxNorm * 1.2);
            const lmin = -2;
            return y1 - clamp((lv - lmin) / (lmax - lmin), 0, 1) * (y1 - y0);
          }
          return y1 - clamp(val / (maxNorm * 1.15), 0, 1) * (y1 - y0);
        };

        if (normHist.length >= 2) {
          ctx.strokeStyle = triad && maxNorm > 5 ? P.red : P.teal;
          ctx.lineWidth = 2.5;
          ctx.beginPath();
          for (let i = 0; i < normHist.length; i++) {
            const px2 = x0 + (i / (normHist.length - 1)) * (x1 - x0);
            const py2 = mapY(normHist[i]);
            if (i === 0) ctx.moveTo(px2, py2); else ctx.lineTo(px2, py2);
          }
          ctx.stroke();
        }
        ctx.font = "500 9.5px " + FONT_MONO; ctx.fillStyle = P.subtle;
        ctx.textAlign = "left"; ctx.fillText(maxNorm > 999 ? maxNorm.toExponential(1) : maxNorm.toFixed(1), x0 + 4, y0 + 8);
        ctx.textAlign = "right"; ctx.fillText("t=" + stepT, x1, y1 + 11);

        // Right diagnostic card (wide screens only; compact screens show inline diagnosis above curve)
        if (!compact) {
          const rx = midX + 12, rw = viewW - padX - rx;
          drawRoundRect(ctx, rx, splitY + 26, rw, y1 - splitY - 22, 8);
          ctx.fillStyle = "#FFFFFF"; ctx.fill();
          ctx.strokeStyle = triad ? P.red : P.teal; ctx.lineWidth = 1.4; ctx.stroke();
          ctx.font = "700 12px " + FONT_SANS; ctx.fillStyle = triad ? P.red : P.teal; ctx.textAlign = "left";
          ctx.fillText(triad ? "诊断：正反馈发散回路闭合" : "诊断：发散回路已切断", rx + 12, splitY + 46);
          ctx.font = "500 11px " + FONT_SANS; ctx.fillStyle = P.slate;
          const lines = triad
            ? ["① 离策略把 95% 权重压在 s0；", "② TD 自举用 2w 追赶自身；", "③ 共享权重使推高 s0 同步拉高 s1，", "   每轮按 (1+0.74α) 指数放大！"]
            : (!swFA
              ? ["关闭函数逼近（改为独立查表）：", "每个状态独立收敛至真值 0，", "无跨状态参数耦合放大。"]
              : !swBoot
              ? ["关闭自举（改用完整 MC 回报）：", "目标固定为真实回报 0，", "退化为标准监督回归，必收敛！"]
              : ["关闭离策略（改用同策略分布）：", "高权重落在终点稳态 s1/s7，", "半梯度期望更新稳定收缩至 0！"]);
          lines.forEach((ln, idx2) => {
            ctx.fillText(ln, rx + 12, splitY + 68 + idx2 * 18);
          });
        }
      }

      function onParam(id, val) {
        if (id === "scene") { scene = String(val); resetSim(); }
        else if (id === "swFA") { swFA = Boolean(val); resetSim(); }
        else if (id === "swBoot") { swBoot = Boolean(val); resetSim(); }
        else if (id === "swOff") { swOff = Boolean(val); resetSim(); }
        else if (id === "alpha") { alpha = clamp(Number(val) || 0.05, 0.01, 0.15); }
        else if (id === "gamma") { gamma = clamp(Number(val) || 0.90, 0.50, 0.99); syncHost(); }
      }

      resetSim();
      return {
        resize: (w, h2) => { viewW = w || viewW; viewH = h2 || viewH; },
        update, render, onParam,
        onAction: id => { if (id === "reset") resetSim(); },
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
