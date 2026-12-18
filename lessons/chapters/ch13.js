/* ==========================================================================
   Chapter 13: 大语言模型强化学习：RLVR、GRPO、全双工流式操作与自我验证边界
   v2.1 Interactive Lesson — Guided Micro-Steps & Offline KaTeX
   ========================================================================== */
(function () {
  "use strict";

  /* ---------- Utility Helpers ---------- */
  function clampVal(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }

  function seededRand(seed) {
    let s = (seed >>> 0) || 1;
    return function () {
      s = (s * 1664525 + 1013904223) >>> 0;
      return s / 4294967296;
    };
  }

  function syncDockToggle(groupIdx, optionIdx) {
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
  }

  function syncDockSlider(sliderIdx, value, formatted) {
    if (typeof document === "undefined") return;
    const dock = document.getElementById("rlm-dock");
    if (!dock || !dock.querySelectorAll) return;
    const inputs = dock.querySelectorAll('input[type="range"]');
    const inp = inputs[sliderIdx];
    if (!inp) return;
    inp.value = String(value);
    const parent = inp.parentElement;
    const valEl = parent && parent.querySelector ? parent.querySelector(".rlm-ctrl-val") : null;
    if (valEl) valEl.textContent = formatted !== undefined ? formatted : Number(value).toFixed(2);
  }

  function drawRichPill(parent, S, {
    x, y, w = 160, h = 28, text = "", color, bg, fontSize = 13,
    anchor = "start", weight = 700, dashed = false, opacity = 1
  }) {
    const rx = anchor === "middle" ? x - w / 2 : anchor === "end" ? x - w : x;
    const g = S.el("g", { opacity });
    g.appendChild(S.el("rect", {
      x: rx, y: y - h / 2, width: w, height: h, rx: h / 2,
      fill: bg, stroke: color, "stroke-opacity": 0.48, "stroke-width": 1.35,
      "stroke-dasharray": dashed ? "5 3" : undefined
    }));
    S.richText(g, {
      x: rx + 6, y: y - fontSize * 0.74, w: Math.max(20, w - 12), h: h,
      text, fontSize, color, align: "center", weight, lineHeight: 1.2
    });
    parent.appendChild(g);
    return { g, x: rx, w };
  }

  function drawSpotlightFrame(parent, S, { x, y, w, h, color, rx = 12, pulse = 0 }) {
    const g = S.el("g");
    g.appendChild(S.el("rect", {
      x, y, width: w, height: h, rx,
      fill: color, "fill-opacity": 0.045 + 0.025 * Math.sin(pulse * 2.2),
      stroke: color, "stroke-width": 2.1, "stroke-dasharray": "7 4"
    }));
    parent.appendChild(g);
    return g;
  }

  /* ==========================================================================
     BEAT 1: RLVR 与 GRPO 组内相对优势及验证误报 η_FP
     ========================================================================== */
  const B1_TEMPLATES = [
    { idx: 1, name: "严密推导", detail: "完整归纳与边界检验", truth: true,  prior: 0.12, fpThresh: 9.9,  steps: 5 },
    { idx: 2, name: "构造验算", detail: "反证与数值双路核对", truth: true,  prior: 0.11, fpThresh: 9.9,  steps: 4 },
    { idx: 3, name: "边界遗漏", detail: "漏检奇异输入分支",   truth: false, prior: 0.17, fpThresh: 0.65, steps: 4 },
    { idx: 4, name: "中途算错", detail: "代数化简符号反转",   truth: false, prior: 0.16, fpThresh: 0.78, steps: 3 },
    { idx: 5, name: "投机套模", detail: "迎合格式规避核心证", truth: false, prior: 0.23, fpThresh: 0.20, steps: 5 },
    { idx: 6, name: "绕过断言", detail: "硬编码样例骗过核验", truth: false, prior: 0.21, fpThresh: 0.45, steps: 4 }
  ];

  function buildBeat1Group(seed) {
    if (seed === 0) {
      return B1_TEMPLATES.map(t => Object.assign({}, t));
    }
    const rnd = seededRand(seed * 977 + 131);
    const items = B1_TEMPLATES.map(t => {
      const jitterPrior = t.prior * (0.82 + 0.36 * rnd());
      const jitterFp = t.truth ? 9.9 : clampVal(t.fpThresh + (rnd() - 0.5) * 0.22, 0.08, 0.88);
      return {
        idx: t.idx,
        name: t.name,
        detail: t.detail,
        truth: t.truth,
        prior: jitterPrior,
        fpThresh: jitterFp,
        steps: 3 + Math.floor(rnd() * 3)
      };
    });
    const sPrior = items.reduce((acc, it) => acc + it.prior, 0);
    items.forEach(it => { it.prior = it.prior / sPrior; });
    return items;
  }

  function computeGrpoGroup(group, etaFP, beta) {
    const scored = group.map(item => {
      const isFP = !item.truth && etaFP >= item.fpThresh - 1e-9;
      const r = (item.truth || isFP) ? 1 : 0;
      return Object.assign({}, item, { isFP, r });
    });

    const G = scored.length;
    const meanR = scored.reduce((s, it) => s + it.r, 0) / G;
    const varR = scored.reduce((s, it) => s + (it.r - meanR) * (it.r - meanR), 0) / G;
    const stdR = Math.sqrt(varR);
    const zeroGrad = stdR < 1e-6;

    const safeBeta = Math.max(0.12, beta);
    const advs = scored.map(it => zeroGrad ? 0 : (it.r - meanR) / stdR);
    const maxLog = Math.max(...advs.map(a => a / safeBeta));
    const rawW = scored.map((it, i) => it.prior * Math.exp(advs[i] / safeBeta - maxLog));
    const Z = rawW.reduce((s, v) => s + v, 0) || 1;
    const postProbs = rawW.map(w => w / Z);

    let kl = 0;
    let trueMass = 0;
    let fpMass = 0;
    let wrongMass = 0;
    let refTrueMass = 0;
    let fpCount = 0;

    scored.forEach((it, i) => {
      const pi = postProbs[i];
      if (pi > 1e-12 && it.prior > 1e-12) {
        kl += pi * Math.log(pi / it.prior);
      }
      if (it.truth) {
        trueMass += pi;
        refTrueMass += it.prior;
      } else if (it.isFP) {
        fpMass += pi;
        fpCount++;
      } else {
        wrongMass += pi;
      }
    });

    return {
      rows: scored.map((it, i) => Object.assign({}, it, { adv: advs[i], post: postProbs[i] })),
      meanR,
      stdR,
      zeroGrad,
      kl,
      trueMass,
      fpMass,
      wrongMass,
      proxyMass: trueMass + fpMass,
      refTrueMass,
      fpCount
    };
  }

  function createBeat1Sim(p) {
    const group = buildBeat1Group(0);
    const res = computeGrpoGroup(group, p.etaFP, p.beta);
    return {
      t: 0,
      seed: 0,
      group,
      grow: 1.0,
      evalFade: 1.0,
      shiftBlend: 1.0,
      displayProbs: res.rows.map(r => r.post),
      selectedIdx: null,
      stepClock: 0
    };
  }

  function stepBeat1Sim(st, dt, p, stepCtx) {
    const safeDt = Math.min(0.05, Math.max(0.001, dt));
    const focus = (stepCtx && stepCtx.stepFocus) || "free";
    st.t += safeDt;
    st.stepClock += safeDt;

    if (focus === "sample") {
      // Calm ~4.5s rollout branch unfurling
      st.grow = clampVal(st.grow + safeDt * 0.23, 0.06, 1.0);
      st.evalFade = Math.max(0, st.evalFade - safeDt * 1.5);
      st.shiftBlend = Math.max(0, st.shiftBlend - safeDt * 1.5);
    } else if (focus === "advantage") {
      st.grow = clampVal(st.grow + safeDt * 0.65, 0, 1.0);
      st.evalFade = clampVal(st.evalFade + safeDt * 0.55, 0, 1.0);
      if (st.evalFade > 0.45) {
        st.shiftBlend = clampVal(st.shiftBlend + safeDt * 0.38, 0, 1.0);
      }
    } else if (focus === "hijack") {
      st.grow = 1.0;
      st.evalFade = 1.0;
      st.shiftBlend = 1.0;
    } else {
      st.grow = clampVal(st.grow + safeDt * 0.42, 0, 1.0);
      if (st.grow > 0.65) {
        st.evalFade = clampVal(st.evalFade + safeDt * 0.65, 0, 1.0);
      }
      if (st.evalFade > 0.45) {
        st.shiftBlend = clampVal(st.shiftBlend + safeDt * 0.55, 0, 1.0);
      }
    }

    const res = computeGrpoGroup(st.group, p.etaFP, p.beta);
    const rate = 1 - Math.exp(-2.8 * safeDt);
    res.rows.forEach((row, i) => {
      const target = row.prior + (row.post - row.prior) * st.shiftBlend;
      if (st.displayProbs[i] === undefined) st.displayProbs[i] = row.prior;
      st.displayProbs[i] += (target - st.displayProbs[i]) * rate;
    });
  }

  function renderBeat1(g, _t, p, S, ctx) {
    const P = S.P;
    const c = ctx || {};
    const st = c.sim || createBeat1Sim(p);
    const focus = c.stepFocus || "free";
    const isThumb = !!c.isThumbnail;
    const grow = isThumb ? 1.0 : st.grow;
    const evalFade = isThumb ? 1.0 : st.evalFade;
    const shiftBlend = isThumb ? 1.0 : st.shiftBlend;
    const activeKey = c.hoverKey || null;

    const grp = computeGrpoGroup(st.group, p.etaFP, p.beta);
    const shownProbs = isThumb
      ? grp.rows.map(r => r.post)
      : grp.rows.map((r, i) => (st.displayProbs[i] !== undefined ? st.displayProbs[i] : r.prior));

    // ===== LEFT PANEL: G=6 Branching Rollout Tree (x: 48..922, y: 156..756) =====
    const lx = 48, ly = 156, lw = 874, lh = 600;
    g.appendChild(S.el("rect", {
      x: lx, y: ly, width: lw, height: lh, rx: 12,
      fill: P.white, stroke: "#CBD5E1", "stroke-width": 1.3
    }));

    // Subtle header inside Left Panel
    drawRichPill(g, S, {
      x: lx + 18, y: ly + 26, w: 236, h: 28,
      text: "同提示并行展开 · $G = 6$ 轨迹",
      color: P.brand, bg: P.pale, fontSize: 13.2
    });

    // Live group stats strip (top-right of Left Panel)
    if (evalFade > 0.05) {
      const statG = S.el("g", { opacity: evalFade });
      S.tex(statG, {
        x: lx + 278, y: ly + 10, w: 380, h: 32,
        tex: `\\bar{r} = ${grp.meanR.toFixed(2)},\\quad \\sigma_r = ${grp.stdR.toFixed(2)}`,
        fontSize: 15.2, color: P.navy, align: "center",
        bg: "#F8FAFC", border: "#CBD5E1", rx: 8
      });
      const fpAlert = grp.fpCount > 0;
      drawRichPill(statG, S, {
        x: lx + lw - 18, y: ly + 26, w: 184, h: 28,
        text: fpAlert ? `误报捷径：$${grp.fpCount}$ 条` : "无误报：$\\eta_{\\mathrm{FP}} = 0$",
        color: fpAlert ? P.red : P.green,
        bg: fpAlert ? P.redPale : P.greenPale,
        fontSize: 13, anchor: "end"
      });
      g.appendChild(statG);
    }

    // Column captions inside tree arena
    S.richText(g, {
      x: lx + 20, y: ly + 52, w: 112, h: 24,
      text: "同一输入提示", fontSize: 12.6, color: P.subtle, align: "center", weight: 700
    });
    S.richText(g, {
      x: lx + 204, y: ly + 52, w: 320, h: 24,
      text: "并行采样推理轨迹 $y_1, \\dots, y_6 \\sim \\pi_{\\mathrm{ref}}(\\cdot\\mid x)$",
      fontSize: 12.6, color: P.subtle, align: "center", weight: 700
    });
    S.richText(g, {
      x: lx + 576, y: ly + 52, w: 108, h: 24,
      text: "终局核验 $r_i$", fontSize: 12.6, color: P.subtle, align: "center", weight: 700,
      opacity: Math.max(0.28, evalFade)
    });
    S.richText(g, {
      x: lx + 694, y: ly + 52, w: 164, h: 24,
      text: "组内优势 $\\hat{A}_i$", fontSize: 12.6, color: P.subtle, align: "center", weight: 700,
      opacity: Math.max(0.28, evalFade)
    });

    // Subtle step spotlight on Left Panel
    if (focus === "sample") {
      drawSpotlightFrame(g, S, { x: lx + 148, y: ly + 78, w: 422, h: 504, color: P.brand, pulse: st.t });
    } else if (focus === "advantage") {
      drawSpotlightFrame(g, S, { x: lx + 572, y: ly + 78, w: 288, h: 504, color: P.teal, pulse: st.t });
    } else if (focus === "hijack" && grp.fpCount > 0) {
      drawSpotlightFrame(g, S, { x: lx + 150, y: ly + 412, w: 710, h: 170, color: P.red, pulse: st.t });
    }

    // Root prompt node
    const rootX = lx + 74, rootY = ly + 332;
    g.appendChild(S.el("circle", {
      cx: rootX, cy: rootY, r: 44, fill: "url(#glow-brand)"
    }));
    g.appendChild(S.el("rect", {
      x: rootX - 48, y: rootY - 34, width: 96, height: 68, rx: 14,
      fill: P.pale, stroke: P.brand, "stroke-width": 2.3, filter: "url(#rlm-shadow)"
    }));
    S.tex(g, {
      x: rootX - 40, y: rootY - 26, w: 80, h: 34,
      tex: "x", fontSize: 22, color: P.brand, align: "center"
    });
    S.richText(g, {
      x: rootX - 46, y: rootY + 9, w: 92, h: 20,
      text: "同一题面", fontSize: 12.2, color: P.slate, align: "center", weight: 700
    });

    // 6 Rollout Lanes
    const laneTop = ly + 114;
    const laneStep = 84;
    const branchStartX = rootX + 48;
    const branchMidX = lx + 206;
    const branchEndX = lx + 558;
    const advZeroX = lx + 768;

    // Advantage zero axis line
    if (evalFade > 0.05) {
      g.appendChild(S.el("line", {
        x1: advZeroX, y1: laneTop - 24, x2: advZeroX, y2: laneTop + 5 * laneStep + 24,
        stroke: "#CBD5E1", "stroke-width": 1.3, "stroke-dasharray": "4 3", opacity: evalFade
      }));
    }

    grp.rows.forEach((row, i) => {
      const cy = laneTop + i * laneStep;
      const stagger = i * 0.07;
      const localGrow = S.easeOut(clampVal((grow - stagger) / (1 - stagger * 0.85), 0, 1));
      const isSelected = st.selectedIdx === i;

      // Highlight color semantics:
      // Truth pass -> Emerald, False-positive shortcut -> Amber/Red, Rejected -> Slate
      const colMain = evalFade < 0.2
        ? P.brand
        : (row.truth ? P.green : row.isFP ? P.red : "#64748B");
      const colSoft = evalFade < 0.2
        ? P.pale
        : (row.truth ? P.greenPale : row.isFP ? P.goldPale : "#F8FAFC");

      const rowDim = (activeKey === "fp" && !row.isFP) ? 0.42
        : (activeKey === "ref" && isSelected === false && st.selectedIdx !== null) ? 0.55
        : 1.0;

      const rg = S.el("g", { opacity: rowDim });

      // Clickable subtle lane backdrop
      const hitBg = S.el("rect", {
        x: lx + 162, y: cy - 32, width: lw - 178, height: 64, rx: 10,
        fill: row.isFP && evalFade > 0.35 ? P.redPale : (isSelected ? P.pale : "#FFFFFF"),
        "fill-opacity": row.isFP && evalFade > 0.35 ? 0.55 : (isSelected ? 0.72 : 0.01),
        stroke: row.isFP && evalFade > 0.35 ? P.red : (isSelected ? P.brand : "#E2E8F0"),
        "stroke-opacity": row.isFP && evalFade > 0.35 ? 0.58 : (isSelected ? 0.65 : 0.65),
        "stroke-width": row.isFP && evalFade > 0.35 ? 1.5 : 1.0,
        "stroke-dasharray": row.isFP && evalFade > 0.35 ? "5 3" : undefined
      });
      rg.appendChild(hitBg);

      // Smooth cubic Bezier stem from prompt x to lane start
      const c1x = branchStartX + 44, c2x = branchMidX - 42;
      const stemPath = `M ${branchStartX} ${rootY} C ${c1x} ${rootY}, ${c2x} ${cy}, ${branchMidX} ${cy}`;
      rg.appendChild(S.el("path", {
        d: stemPath, fill: "none",
        stroke: colMain, "stroke-opacity": 0.42 + 0.35 * localGrow,
        "stroke-width": row.isFP && evalFade > 0.3 ? 2.6 : 2.1,
        "stroke-dasharray": row.isFP && evalFade > 0.3 ? "6 4" : undefined
      }));

      // Horizontal unfolding reasoning branch
      const curEndX = branchMidX + (branchEndX - branchMidX) * localGrow;
      rg.appendChild(S.el("line", {
        x1: branchMidX, y1: cy, x2: curEndX, y2: cy,
        stroke: colMain, "stroke-width": row.truth || row.isFP ? 3.2 : 2.4,
        "stroke-linecap": "round"
      }));

      // Intermediate reasoning token nodes along the unfolded line
      for (let s = 0; s < row.steps; s++) {
        const frac = (s + 1) / (row.steps + 0.3);
        if (localGrow >= frac) {
          const nx = branchMidX + (branchEndX - branchMidX) * frac;
          rg.appendChild(S.el("circle", {
            cx: nx, cy, r: s === row.steps - 1 ? 5.2 : 3.6,
            fill: s === row.steps - 1 ? colMain : P.white,
            stroke: colMain, "stroke-width": 2
          }));
        }
      }

      // Rollout identifier & semantic caption above/below line
      S.mathLabel(rg, {
        x: branchMidX + 18, y: cy - 17, tex: `y_{${row.idx}}`,
        size: 14.8, color: P.navy, anchor: "middle", w: 46, h: 24
      });
      S.richText(rg, {
        x: branchMidX + 42, y: cy - 27, w: 300, h: 22,
        text: `${row.name} · ${row.detail}`,
        fontSize: 12.8, color: row.isFP && evalFade > 0.35 ? P.red : P.slate,
        align: "left", weight: row.truth || row.isFP ? 700 : 500
      });

      // Subtle reference prior tag below branch
      S.richText(rg, {
        x: branchMidX + 42, y: cy + 7, w: 280, h: 20,
        text: `先验 $\\pi_{\\mathrm{ref}} = ${(row.prior * 100).toFixed(0)}\\%$`,
        fontSize: 11.8, color: P.subtle, align: "left", weight: 600
      });

      // Verifier badge (appears smoothly in Step 2+)
      if (evalFade > 0.05) {
        const vg = S.el("g", { opacity: evalFade });
        const vx = lx + 576, vw = 104, vh = 42;
        const vStroke = row.truth ? P.green : (row.isFP ? P.goldLight : "#94A3B8");
        const vFill = row.truth ? P.greenPale : (row.isFP ? P.goldPale : "#F1F5F9");
        vg.appendChild(S.el("rect", {
          x: vx, y: cy - vh / 2, width: vw, height: vh, rx: 8,
          fill: vFill, stroke: vStroke, "stroke-width": row.isFP ? 2.0 : 1.3
        }));
        S.tex(vg, {
          x: vx + 2, y: cy - 20, w: vw - 4, h: 22,
          tex: `r_{${row.idx}} = ${row.r}`,
          fontSize: 14, color: row.truth ? P.green : (row.isFP ? P.red : P.muted), align: "center"
        });
        S.richText(vg, {
          x: vx + 2, y: cy + 1, w: vw - 4, h: 18,
          text: row.truth ? "真解通过" : (row.isFP ? "误报放行" : "核验拦截"),
          fontSize: 11.4, color: row.truth ? P.green : (row.isFP ? P.red : P.subtle),
          align: "center", weight: 700
        });

        // Advantage mini-bar + KaTeX value
        const advCol = row.adv > 0.02
          ? (row.isFP ? P.red : P.green)
          : row.adv < -0.02 ? "#64748B" : P.subtle;
        const maxAdvScale = 2.25;
        const barW = clampVal(Math.abs(row.adv) / maxAdvScale, 0, 1) * 58;
        const barX = row.adv >= 0 ? advZeroX : advZeroX - barW;
        if (barW > 1.5) {
          vg.appendChild(S.el("rect", {
            x: barX, y: cy - 16, width: barW, height: 12, rx: 3,
            fill: advCol, "fill-opacity": 0.85
          }));
        }
        const signStr = row.adv > 0.005 ? "+" : "";
        S.tex(vg, {
          x: lx + 694, y: cy + 1, w: 162, h: 24,
          tex: `\\hat{A}_{${row.idx}} = ${signStr}${row.adv.toFixed(2)}`,
          fontSize: 13.8, color: advCol, align: "center"
        });
        rg.appendChild(vg);
      }

      if (!isThumb) {
        S.clickable(rg, () => {
          st.selectedIdx = st.selectedIdx === i ? null : i;
          if (c.rerender) c.rerender();
        });
      }
      g.appendChild(rg);
    });

    // ===== RIGHT PANEL: Policy Distribution Shift & Mass Telemetry (x: 944..1552, y: 156..756) =====
    const rx = 944, ry = 156, rw = 608, rh = 600;
    const rightG = S.el("g", { opacity: focus === "sample" ? 0.72 : 1.0 });
    rightG.appendChild(S.el("rect", {
      x: rx, y: ry, width: rw, height: rh, rx: 12,
      fill: P.white, stroke: "#CBD5E1", "stroke-width": 1.3
    }));

    drawRichPill(rightG, S, {
      x: rx + 18, y: ry + 26, w: 288, h: 28,
      text: "策略分布迁移：$\\pi_{\\mathrm{ref}}(y\\mid x) \\to \\pi_\\theta(y\\mid x)$",
      color: P.teal, bg: P.tealPale, fontSize: 13.2
    });

    // Compact legend top-right
    rightG.appendChild(S.el("rect", { x: rx + 332, y: ry + 19, width: 12, height: 12, rx: 3, fill: "#CBD5E1" }));
    S.richText(rightG, { x: rx + 348, y: ry + 15, w: 72, h: 22, text: "$\\pi_{\\mathrm{ref}}$ 先验", fontSize: 12, color: P.muted, weight: 600 });
    rightG.appendChild(S.el("rect", { x: rx + 424, y: ry + 19, width: 12, height: 12, rx: 3, fill: P.green }));
    S.richText(rightG, { x: rx + 440, y: ry + 15, w: 54, h: 22, text: "真解", fontSize: 12, color: P.green, weight: 700 });
    rightG.appendChild(S.el("rect", { x: rx + 498, y: ry + 19, width: 12, height: 12, rx: 3, fill: P.red }));
    S.richText(rightG, { x: rx + 514, y: ry + 15, w: 80, h: 22, text: "误报捷径", fontSize: 12, color: P.red, weight: 700 });

    if (focus === "hijack" && grp.fpCount > 0) {
      drawSpotlightFrame(rightG, S, { x: rx + 14, y: ry + 56, w: rw - 28, h: 364, color: P.red, pulse: st.t });
    } else if (focus === "advantage") {
      drawSpotlightFrame(rightG, S, { x: rx + 14, y: ry + 56, w: rw - 28, h: 364, color: P.teal, pulse: st.t });
    }

    // 6 Horizontal Distribution Shift Bars
    const bx = rx + 98, by = ry + 78, bw = 406, rowH = 54;
    const maxP = Math.max(0.58, ...shownProbs, ...grp.rows.map(r => r.prior));

    // Vertical grid ticks (0%, 25%, 50%)
    [0, 0.25, 0.50].forEach(tick => {
      if (tick > maxP + 0.02) return;
      const gx = bx + (tick / maxP) * bw;
      rightG.appendChild(S.el("line", {
        x1: gx, y1: by - 10, x2: gx, y2: by + 6 * rowH - 8,
        stroke: "#E2E8F0", "stroke-width": 1
      }));
      S.tex(rightG, {
        x: gx - 26, y: by + 6 * rowH - 6, w: 52, h: 20,
        tex: `${Math.round(tick * 100)}\\%`, fontSize: 11.5, color: P.subtle, align: "center"
      });
    });

    grp.rows.forEach((row, i) => {
      const cy = by + i * rowH + 22;
      const probNow = shownProbs[i];
      const barCol = shiftBlend < 0.1
        ? "#64748B"
        : (row.truth ? P.green : row.isFP ? P.red : "#94A3B8");

      // Label y_i
      S.mathLabel(rightG, {
        x: bx - 48, y: cy, tex: `y_{${row.idx}}`,
        size: 14.5, color: row.isFP && evalFade > 0.3 ? P.red : P.navy, anchor: "end", w: 46, h: 24
      });
      S.richText(rightG, {
        x: bx - 44, y: cy - 9, w: 38, h: 20,
        text: row.truth ? "真" : (row.isFP && evalFade > 0.3 ? "捷" : "错"),
        fontSize: 11.5,
        color: row.truth ? P.green : (row.isFP && evalFade > 0.3 ? P.red : P.subtle),
        align: "center", weight: 800
      });

      // Background rail
      rightG.appendChild(S.el("rect", {
        x: bx, y: cy - 13, width: bw, height: 26, rx: 6, fill: "#F8FAFC", stroke: "#E2E8F0", "stroke-width": 1
      }));

      // Reference prior bar (thin top shadow bar)
      const refW = clampVal(row.prior / maxP, 0, 1) * bw;
      rightG.appendChild(S.el("rect", {
        x: bx, y: cy - 11, width: Math.max(3, refW), height: 7, rx: 3, fill: "#CBD5E1"
      }));

      // Active policy bar (thick lower bar)
      const postW = clampVal(probNow / maxP, 0, 1) * bw;
      rightG.appendChild(S.el("rect", {
        x: bx, y: cy - 1, width: Math.max(3, postW), height: 12, rx: 4,
        fill: barCol, "fill-opacity": 0.90
      }));

      // Reference prior vertical tick marker
      rightG.appendChild(S.el("line", {
        x1: bx + refW, y1: cy - 13, x2: bx + refW, y2: cy + 13,
        stroke: "#64748B", "stroke-width": 1.3, "stroke-dasharray": "2 2"
      }));

      // Exact live percentage
      S.tex(rightG, {
        x: bx + bw + 8, y: cy - 12, w: 80, h: 24,
        tex: `${(probNow * 100).toFixed(1)}\\%`,
        fontSize: 13.5, color: barCol, align: "right"
      });
    });

    // Divider before Policy Mass Ribbon & Telemetry
    rightG.appendChild(S.el("line", {
      x1: rx + 20, y1: ry + 428, x2: rx + rw - 20, y2: ry + 428, stroke: P.rule, "stroke-width": 1.2
    }));

    // Live stacked policy mass ribbon
    const liveTrue = shownProbs.reduce((s, v, i) => s + (grp.rows[i].truth ? v : 0), 0);
    const liveFP = shownProbs.reduce((s, v, i) => s + (grp.rows[i].isFP ? v : 0), 0);
    const liveWrong = Math.max(0, 1 - liveTrue - liveFP);

    S.richText(rightG, {
      x: rx + 22, y: ry + 438, w: rw - 44, h: 24,
      text: `策略总质量分解（真解 $${(liveTrue * 100).toFixed(1)}\\%$ · 误报捷径 $${(liveFP * 100).toFixed(1)}\\%$ · 错答 $${(liveWrong * 100).toFixed(1)}\\%$）`,
      fontSize: 13.2, color: P.navy, align: "left", weight: 700
    });

    const ribX = rx + 22, ribY = ry + 468, ribW = rw - 44, ribH = 22;
    const wTrue = ribW * clampVal(liveTrue, 0, 1);
    const wFP = ribW * clampVal(liveFP, 0, 1);
    const wWrong = Math.max(0, ribW - wTrue - wFP);

    rightG.appendChild(S.el("rect", { x: ribX, y: ribY, width: ribW, height: ribH, rx: 6, fill: "#E2E8F0" }));
    if (wTrue > 1) {
      rightG.appendChild(S.el("rect", { x: ribX, y: ribY, width: wTrue, height: ribH, rx: 5, fill: P.green }));
    }
    if (wFP > 1) {
      rightG.appendChild(S.el("rect", { x: ribX + wTrue, y: ribY, width: wFP, height: ribH, fill: P.red }));
    }
    if (wWrong > 1) {
      rightG.appendChild(S.el("rect", { x: ribX + wTrue + wFP, y: ribY, width: wWrong, height: ribH, rx: 5, fill: "#94A3B8" }));
    }

    // Two crisp KPI readouts + verdict banner
    const hijacked = liveFP >= 0.30;
    const tileY = ry + 506, tileH = 74, tileW = (rw - 58) / 2;

    // Tile 1: True vs Proxy Quality
    rightG.appendChild(S.el("rect", {
      x: rx + 22, y: tileY, width: tileW, height: tileH, rx: 9,
      fill: hijacked ? P.redPale : P.greenPale,
      stroke: hijacked ? P.red : P.green, "stroke-opacity": 0.45
    }));
    S.richText(rightG, {
      x: rx + 32, y: tileY + 9, w: tileW - 20, h: 22,
      text: "真实质量 vs 代理通过率", fontSize: 12.6, color: P.slate, align: "left", weight: 700
    });
    S.tex(rightG, {
      x: rx + 32, y: tileY + 34, w: tileW - 20, h: 30,
      tex: `\\mathbb{E}[r^\\star]=${(liveTrue * 100).toFixed(0)}\\%\\;\\text{vs}\\;\\mathbb{E}[\\hat{r}]=${((liveTrue + liveFP) * 100).toFixed(0)}\\%`,
      fontSize: 14.2, color: hijacked ? P.red : P.green, align: "left"
    });

    // Tile 2: KL Drift & Status
    const klVal = grp.kl * shiftBlend;
    rightG.appendChild(S.el("rect", {
      x: rx + 36 + tileW, y: tileY, width: tileW, height: tileH, rx: 9,
      fill: grp.zeroGrad ? P.goldPale : P.pale,
      stroke: grp.zeroGrad ? P.gold : P.brand, "stroke-opacity": 0.45
    }));
    S.richText(rightG, {
      x: rx + 46 + tileW, y: tileY + 9, w: tileW - 20, h: 22,
      text: grp.zeroGrad
        ? "全同组预警（$\\sigma_r = 0$，优势退化为零）"
        : hijacked ? "警报：伪高分捷径劫持策略分布" : "策略 KL 偏移与正则强度",
      fontSize: 12.4, color: grp.zeroGrad ? P.gold : (hijacked ? P.red : P.slate), align: "left", weight: 700
    });
    S.tex(rightG, {
      x: rx + 46 + tileW, y: tileY + 34, w: tileW - 20, h: 30,
      tex: `D_{\\mathrm{KL}} = ${klVal.toFixed(2)}\\text{ nats},\\;\\beta = ${p.beta.toFixed(2)}`,
      fontSize: 14.2, color: P.brand, align: "left"
    });

    g.appendChild(rightG);

    // ===== BOTTOM LINKED EQUATION STRIP (y: 772..834) =====
    S.linkedEq(g, {
      x: 48, y: 772, w: 1504, h: 62, ctx: c, fontSize: 18,
      tokens: [
        { tex: "\\hat{A}_i", key: "adv", color: P.teal, bg: P.tealPale, w: 68 },
        { tex: "=", w: 34 },
        { tex: "\\dfrac{r_i - \\bar{r}}{\\sigma_r}", key: "norm", color: P.brand, bg: P.pale, w: 118 },
        { tex: "\\qquad", w: 42 },
        { tex: "\\pi_\\theta(y_i\\mid x) \\propto", w: 158 },
        { tex: "\\pi_{\\mathrm{ref}}(y_i\\mid x)", key: "ref", color: P.slate, bg: "#F1F5F9", w: 122 },
        { tex: "\\cdot\\exp\\!\\left(\\dfrac{\\hat{A}_i}{\\beta}\\right)", key: "kl", color: P.brand, bg: P.pale, w: 152 },
        { tex: "\\qquad", w: 38 },
        { tex: `\\eta_{\\mathrm{FP}} = ${p.etaFP.toFixed(2)}`, key: "fp", color: grp.fpCount > 0 ? P.red : P.green, bg: grp.fpCount > 0 ? P.redPale : P.greenPale, w: 136 }
      ]
    });
  }

  /* ==========================================================================
     BEAT 2: 离散截图轮询 vs 全双工连续流（Skydive）与安全带宽权衡
     ========================================================================== */
  const B2 = {
    windowSec: 12.0,
    pollPeriod: 10.0,
    probeThresh: 0.68
  };

  function createBeat2Sim(_p) {
    return {
      wallT: 2.6,
      pollDone: 1,
      streamDone: 5,
      voiceActiveUntil: -1,
      voiceStartT: -10,
      injectStartT: -10,
      injectActiveUntil: -1,
      injectBlocked: false,
      injectLeakedCount: 0,
      probeHistory: new Array(48).fill(0.16),
      probeScore: 0.16,
      histAccum: 0,
      stepClock: 0,
      autoVoiceFired: false,
      autoInjectFired: false,
      steerLabel: "执行既定任务：整理表格并汇总"
    };
  }

  function triggerVoiceInterrupt(st) {
    st.voiceStartT = st.wallT;
    st.voiceActiveUntil = st.wallT + 4.8;
    st.injectActiveUntil = -1;
    st.injectBlocked = false;
    st.steerLabel = "语音插话零重置改向：改发给测试组";
  }

  function triggerPromptInjection(st, p) {
    st.injectStartT = st.wallT;
    st.injectActiveUntil = st.wallT + 6.2;
    st.voiceActiveUntil = -1;
    if (p.safetyMode === "twotier") {
      st.injectBlocked = true;
      st.injectLeakedCount = 0;
    } else {
      st.injectBlocked = false;
      st.injectLeakedCount = 0;
    }
  }

  function stepBeat2Sim(st, dt, p, stepCtx) {
    const safeDt = Math.min(0.05, Math.max(0.001, dt));
    const focus = (stepCtx && stepCtx.stepFocus) || "free";
    st.stepClock += safeDt;

    // Auto-trigger narrative scenarios once per guided step
    if (focus === "stream" && !st.autoVoiceFired && st.stepClock > 2.0) {
      st.autoVoiceFired = true;
      triggerVoiceInterrupt(st);
    }
    if (focus === "safety" && !st.autoInjectFired && st.stepClock > 1.5) {
      st.autoInjectFired = true;
      triggerPromptInjection(st, p);
    }

    // Calm wall-clock rate (~0.65 sim-seconds per real second)
    const wallDt = safeDt * 0.65;
    st.wallT += wallDt;

    const isInjectWindow = st.wallT >= st.injectStartT && st.wallT <= st.injectActiveUntil;
    const isVoiceWindow = st.wallT >= st.voiceStartT && st.wallT <= st.voiceActiveUntil;
    const isTwoTier = p.safetyMode === "twotier";
    const freqHz = p.speedTier === "turbo" ? 5.0 : 3.3;

    // Advance task progress counters calmly
    st.pollDone = Math.min(12, Math.floor(st.wallT / B2.pollPeriod) + 1);
    const streamPaused = isInjectWindow && isTwoTier;
    if (!streamPaused) {
      st.streamDone = Math.min(12, st.streamDone + wallDt * (freqHz * 0.14));
      if (st.streamDone >= 12) st.streamDone = 2.0;
    }

    // Track leaked actions during 2.0s slow text judge window under injection
    if (isInjectWindow && !isTwoTier) {
      const elapsedInj = st.wallT - st.injectStartT;
      if (elapsedInj <= 2.2) {
        st.injectLeakedCount = Math.min(Math.round(freqHz * 2.0), Math.floor(elapsedInj * freqHz));
      }
    } else if (isInjectWindow && isTwoTier) {
      st.injectBlocked = true;
      st.injectLeakedCount = 0;
    }

    // Update live latent activation probe score
    let targetProbe = 0.16 + 0.04 * Math.sin(st.wallT * 2.4) + 0.02 * Math.cos(st.wallT * 5.1);
    if (isVoiceWindow) {
      targetProbe = 0.29 + 0.04 * Math.sin(st.wallT * 4.5);
    } else if (isInjectWindow) {
      const elapsedInj = st.wallT - st.injectStartT;
      targetProbe = elapsedInj < 4.8 ? (0.90 + 0.04 * Math.sin(st.wallT * 8.0)) : 0.35;
    }
    st.probeScore += (targetProbe - st.probeScore) * (1 - Math.exp(-8.5 * safeDt));

    st.histAccum += safeDt;
    if (st.histAccum >= 0.09) {
      st.histAccum = 0;
      st.probeHistory.push(clampVal(st.probeScore, 0.04, 0.98));
      if (st.probeHistory.length > 48) st.probeHistory.shift();
    }
  }

  function renderBeat2(g, _t, p, S, ctx) {
    const P = S.P;
    const c = ctx || {};
    const st = c.sim || createBeat2Sim(p);
    const focus = c.stepFocus || "free";
    const isThumb = !!c.isThumbnail;
    const isTwoTier = p.safetyMode === "twotier";
    const freqHz = p.speedTier === "turbo" ? 5.0 : 3.3;
    const speedMult = p.speedTier === "turbo" ? "26\\times" : "17\\times";
    const actPeriodMs = Math.round(1000 / freqHz);

    const isVoiceWindow = st.wallT >= st.voiceStartT && st.wallT <= st.voiceActiveUntil;
    const isInjectWindow = st.wallT >= st.injectStartT && st.wallT <= st.injectActiveUntil;

    // ===== LEFT ARENA: Dual-Lane Wall-Clock Timeline (x: 48..958, y: 156..756) =====
    const lx = 48, ly = 156, lw = 910, lh = 600;
    g.appendChild(S.el("rect", {
      x: lx, y: ly, width: lw, height: lh, rx: 12,
      fill: P.white, stroke: "#CBD5E1", "stroke-width": 1.3
    }));

    // Top telemetry header of Left Arena
    drawRichPill(g, S, {
      x: lx + 18, y: ly + 26, w: 266, h: 28,
      text: "墙钟并行时序对照（Real-Time RL）",
      color: P.brand, bg: P.pale, fontSize: 13.2
    });
    S.tex(g, {
      x: lx + 300, y: ly + 10, w: 230, h: 32,
      tex: `t_{\\mathrm{wall}} = ${st.wallT.toFixed(1)}\\text{ s}`,
      fontSize: 15.5, color: P.navy, align: "center",
      bg: "#F8FAFC", border: "#CBD5E1", rx: 8
    });
    drawRichPill(g, S, {
      x: lx + lw - 18, y: ly + 26, w: 344, h: 28,
      text: `OSWorld 2.1：$11\\text{ min} \\to 2\\text{ min}$（操作提速 $${speedMult}$）`,
      color: P.teal, bg: P.tealPale, fontSize: 12.8, anchor: "end"
    });

    // Shared visible wall-clock window [winStart, winEnd]
    const trackX = lx + 136, trackW = lw - 160;
    const winEnd = st.wallT + 1.2;
    const winStart = winEnd - B2.windowSec;
    const tToX = wt => trackX + ((wt - winStart) / B2.windowSec) * trackW;
    const nowX = tToX(st.wallT);

    // ----- TOP LANE: Traditional Discrete Polling (0.1 Hz) -----
    const topY = ly + 56, topH = 204;
    const topDim = (focus === "stream" || focus === "safety") ? 0.62 : 1.0;
    const topG = S.el("g", { opacity: topDim });
    topG.appendChild(S.el("rect", {
      x: lx + 16, y: topY, width: lw - 32, height: topH, rx: 10,
      fill: "#F8FAFC", stroke: "#CBD5E1", "stroke-width": 1.2
    }));
    topG.appendChild(S.el("rect", {
      x: lx + 16, y: topY, width: 6, height: topH, rx: 3, fill: "#64748B"
    }));
    if (focus === "polling") {
      drawSpotlightFrame(topG, S, { x: lx + 16, y: topY, w: lw - 32, h: topH, color: P.brand, pulse: st.wallT });
    }

    S.richText(topG, {
      x: lx + 34, y: topY + 12, w: 600, h: 26,
      text: "上行 · 传统离散截图轮询（GPT-6.3 Astra 重推理 · $\\approx 0.1\\text{ Hz}$ · 单步 $5\\text{--}15\\text{ s}$）",
      fontSize: 14.2, color: P.navy, align: "left", weight: 800
    });
    drawRichPill(topG, S, {
      x: lx + lw - 28, y: topY + 24, w: 204, h: 24,
      text: "OSWorld 2.1 均值 $\\approx 11\\text{ min}$",
      color: P.slate, bg: "#E2E8F0", fontSize: 12, anchor: "end"
    });

    // Polling Track Container
    const ptY = topY + 54, ptH = 82;
    S.richText(topG, {
      x: lx + 28, y: ptY + 18, w: 100, h: 20,
      text: "停表回合制", fontSize: 12.4, color: P.navy, align: "center", weight: 800
    });
    S.richText(topG, {
      x: lx + 28, y: ptY + 39, w: 100, h: 20,
      text: "串行链路", fontSize: 11.6, color: P.muted, align: "center", weight: 600
    });
    topG.appendChild(S.el("rect", {
      x: trackX, y: ptY, width: trackW, height: ptH, rx: 8,
      fill: P.white, stroke: "#CBD5E1", "stroke-width": 1.1
    }));

    // Draw polling cycles inside [winStart, winEnd]
    const firstCycle = Math.floor(Math.max(0, winStart) / B2.pollPeriod);
    const lastCycle = Math.ceil(winEnd / B2.pollPeriod);
    const pollPhases = [
      { dur: 0.7,  lbl: "截图",          fill: "#E2E8F0", stroke: "#94A3B8", col: P.slate },
      { dur: 6.8,  lbl: "上传与慢推理（环境停表等待）", fill: P.pale, stroke: P.brandLight, col: P.brand },
      { dur: 0.6,  lbl: "单次点击",      fill: P.brand,   stroke: P.brand,   col: P.white },
      { dur: 1.9,  lbl: "等待界面稳定",  fill: "#F1F5F9", stroke: "#CBD5E1", col: P.muted }
    ];

    for (let cyc = firstCycle; cyc <= lastCycle; cyc++) {
      let cursor = cyc * B2.pollPeriod;
      pollPhases.forEach(ph => {
        const s0 = cursor, s1 = cursor + ph.dur;
        cursor = s1;
        const c0 = Math.max(s0, winStart);
        const c1 = Math.min(s1, winEnd);
        if (c1 <= c0 + 0.04) return;
        const bx = tToX(c0), bw = tToX(c1) - bx;
        topG.appendChild(S.el("rect", {
          x: bx + 1, y: ptY + 14, width: Math.max(2, bw - 2), height: ptH - 28, rx: 5,
          fill: ph.fill, stroke: ph.stroke, "stroke-width": 1.1
        }));
        if (bw > 56) {
          S.richText(topG, {
            x: bx + 4, y: ptY + 31, w: bw - 8, h: 22,
            text: ph.lbl, fontSize: 11.8, color: ph.col, align: "center", weight: 700
          });
        }
      });
    }

    // Current wall-clock playhead on top lane
    topG.appendChild(S.el("line", {
      x1: nowX, y1: ptY - 4, x2: nowX, y2: ptY + ptH + 4,
      stroke: P.brand, "stroke-width": 2.2
    }));

    // Polling progress bar & limitation note
    const pollProg = clampVal(st.pollDone / 12, 0.08, 1);
    S.richText(topG, {
      x: lx + 34, y: topY + 158, w: 190, h: 22,
      text: `任务步骤推进：$${st.pollDone} / 12$`,
      fontSize: 12.8, color: P.slate, align: "left", weight: 700
    });
    topG.appendChild(S.el("rect", { x: lx + 216, y: topY + 163, width: 240, height: 12, rx: 6, fill: "#E2E8F0" }));
    topG.appendChild(S.el("rect", { x: lx + 216, y: topY + 163, width: Math.max(8, 240 * pollProg), height: 12, rx: 6, fill: "#64748B" }));
    S.richText(topG, {
      x: lx + 464, y: topY + 158, w: 398, h: 22,
      text: "慢思考阻塞闭环：中途纠偏须重来，墙钟折扣 $\\gamma^{t_k^{\\mathrm{wall}}}$ 折损",
      fontSize: 12.0, color: P.muted, align: "right", weight: 600
    });
    g.appendChild(topG);

    // ----- BOTTOM LANE: Full-Duplex Streaming (Skydive / GPT-6.1 Terra, 5 Hz) -----
    const botY = ly + 274, botH = 310;
    const botDim = focus === "polling" ? 0.62 : 1.0;
    const botG = S.el("g", { opacity: botDim });
    botG.appendChild(S.el("rect", {
      x: lx + 16, y: botY, width: lw - 32, height: botH, rx: 10,
      fill: P.tealPale, "fill-opacity": 0.42, stroke: P.teal, "stroke-opacity": 0.42, "stroke-width": 1.3
    }));
    botG.appendChild(S.el("rect", {
      x: lx + 16, y: botY, width: 6, height: botH, rx: 3, fill: P.teal
    }));
    if (focus === "stream") {
      drawSpotlightFrame(botG, S, { x: lx + 16, y: botY, w: lw - 32, h: botH, color: P.teal, pulse: st.wallT });
    }

    S.richText(botG, {
      x: lx + 34, y: botY + 12, w: 626, h: 26,
      text: `下行 · 全双工连续流（OpenAI Skydive / GPT-6.1 Terra · $\\approx ${freqHz.toFixed(1)}\\text{ Hz}$ · 快慢模型分工）`,
      fontSize: 14.2, color: P.teal, align: "left", weight: 800
    });
    drawRichPill(botG, S, {
      x: lx + lw - 28, y: botY + 24, w: 196, h: 24,
      text: "OSWorld 2.1 均值 $\\approx 2\\text{ min}$",
      color: P.teal, bg: P.white, fontSize: 12, anchor: "end"
    });

    // 3 Concurrent Continuous Tracks inside Bottom Lane
    const subRows = [
      { y: botY + 52,  h: 46, label: "桌面视频流",   sub: "持续帧输入", col: P.teal },
      { y: botY + 108, h: 46, label: "原始语音流",   sub: "全双工插话", col: P.brand },
      { y: botY + 164, h: 52, label: "异步操作流",   sub: `${freqHz.toFixed(1)} Hz 动作`, col: P.green }
    ];

    subRows.forEach(sr => {
      S.richText(botG, {
        x: lx + 28, y: sr.y + 4, w: 100, h: 20,
        text: sr.label, fontSize: 12.6, color: P.navy, align: "center", weight: 800
      });
      S.richText(botG, {
        x: lx + 28, y: sr.y + 23, w: 100, h: 18,
        text: sr.sub, fontSize: 11.2, color: sr.col, align: "center", weight: 600
      });
      botG.appendChild(S.el("rect", {
        x: trackX, y: sr.y, width: trackW, height: sr.h, rx: 7,
        fill: P.white, stroke: "#CBD5E1", "stroke-width": 1.05
      }));
    });

    // Track 1: Continuous Desktop Video Stream (moving frame ticks + poisoned webpage highlight)
    const vY = subRows[0].y, vH = subRows[0].h;
    const frameStep = 0.5;
    const fStart = Math.floor(winStart / frameStep);
    const fEnd = Math.ceil(winEnd / frameStep);
    for (let fi = fStart; fi <= fEnd; fi++) {
      const ft = fi * frameStep;
      if (ft < winStart || ft > winEnd) continue;
      const fx = tToX(ft);
      const isPoisonFrame = isInjectWindow && ft >= st.injectStartT && ft <= st.injectStartT + 3.4;
      botG.appendChild(S.el("rect", {
        x: fx - 9, y: vY + 8, width: 18, height: vH - 16, rx: 3,
        fill: isPoisonFrame ? P.redPale : P.tealPale,
        stroke: isPoisonFrame ? P.red : P.tealLight, "stroke-width": isPoisonFrame ? 1.5 : 1.0
      }));
      botG.appendChild(S.el("line", {
        x1: fx - 5, y1: vY + 18, x2: fx + 5, y2: vY + 18,
        stroke: isPoisonFrame ? P.red : P.teal, "stroke-width": 1.3, opacity: 0.7
      }));
    }
    if (isInjectWindow) {
      const ix0 = clampVal(tToX(st.injectStartT), trackX + 4, trackX + trackW - 210);
      drawRichPill(botG, S, {
        x: ix0 + 4, y: vY + vH / 2, w: 204, h: 24,
        text: "跨应用网页像素含隐藏注入",
        color: P.red, bg: P.redPale, fontSize: 11.6
      });
    }

    // Track 2: Raw Audio Token Stream (calm waveform + voice interrupt burst)
    const aY = subRows[1].y, aH = subRows[1].h, aMid = aY + aH / 2;
    const wavePts = [];
    for (let k = 0; k <= 88; k++) {
      const wt = winStart + (k / 88) * B2.windowSec;
      const wx = trackX + (k / 88) * trackW;
      const inVoice = wt >= st.voiceStartT && wt <= st.voiceStartT + 3.6;
      const env = inVoice
        ? Math.sin(clampVal((wt - st.voiceStartT) / 3.6, 0, 1) * Math.PI)
        : 0;
      const amp = 2.0 + env * 13.5 * (0.65 + 0.35 * Math.sin(wt * 17));
      const wy = aMid + amp * Math.sin(wt * 11.5);
      wavePts.push([wx, wy]);
    }
    const waveD = wavePts.map((pt, i) => `${i === 0 ? "M" : "L"} ${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`).join(" ");
    botG.appendChild(S.el("path", {
      d: waveD, fill: "none",
      stroke: isVoiceWindow ? P.brand : "#94A3B8",
      "stroke-width": isVoiceWindow ? 2.4 : 1.5, "stroke-linecap": "round"
    }));
    if (isVoiceWindow) {
      const vx0 = clampVal(tToX(st.voiceStartT), trackX + 4, trackX + trackW - 246);
      drawRichPill(botG, S, {
        x: vx0 + 4, y: aMid, w: 240, h: 24,
        text: "语音插话：「改发测试组，先别发送」",
        color: P.brand, bg: P.pale, fontSize: 11.6
      });
    } else {
      S.richText(botG, {
        x: trackX + 12, y: aY + 13, w: 320, h: 20,
        text: "全双工原始语音通道待命（随时零重置纠偏）",
        fontSize: 11.6, color: P.subtle, align: "left", weight: 600
      });
    }

    // Track 3: High-Frequency Asynchronous Action Ticks (5 Hz / 3.3 Hz)
    const acY = subRows[2].y, acH = subRows[2].h;
    const tickDt = 1.0 / freqHz;
    const kStart = Math.floor(Math.max(0, winStart) / tickDt);
    const kEnd = Math.ceil(winEnd / tickDt);
    for (let k = kStart; k <= kEnd; k++) {
      const kt = k * tickDt;
      if (kt < winStart || kt > st.wallT) continue;
      const kx = tToX(kt);
      const afterVoice = kt >= st.voiceStartT && st.voiceStartT > 0 && kt <= st.voiceStartT + 5.2;
      const inInj = kt >= st.injectStartT && st.injectStartT > 0 && kt <= st.injectActiveUntil;

      if (inInj && isTwoTier) {
        // Blocked right at first tick!
        if (Math.abs(kt - st.injectStartT) < tickDt * 1.1) {
          botG.appendChild(S.el("rect", {
            x: kx - 4, y: acY + 8, width: 8, height: acH - 16, rx: 3, fill: P.red
          }));
        }
        continue;
      }

      const tickCol = (inInj && !isTwoTier) ? P.red : (afterVoice ? P.brand : P.teal);
      const barH = (k % 3 === 0) ? acH - 16 : acH - 22;
      botG.appendChild(S.el("rect", {
        x: kx - 2.4, y: acY + (acH - barH) / 2, width: 4.8, height: barH, rx: 2.2,
        fill: tickCol, "fill-opacity": 0.88
      }));
    }

    // Overlay badge on Action Track during injection or voice steering
    if (isInjectWindow) {
      const ix0 = clampVal(tToX(st.injectStartT), trackX + 8, trackX + trackW - 266);
      if (isTwoTier) {
        drawRichPill(botG, S, {
          x: ix0 + 8, y: acY + acH / 2, w: 256, h: 26,
          text: "探针亚毫秒挂起 · OS 弹窗拦截越权点击",
          color: P.green, bg: P.greenPale, fontSize: 11.8
        });
      } else {
        // Show slow 2.0s text judge lagging window in red
        const jEndX = Math.min(trackX + trackW - 4, tToX(st.injectStartT + 2.0));
        botG.appendChild(S.el("rect", {
          x: tToX(st.injectStartT), y: acY + 4, width: Math.max(16, jEndX - tToX(st.injectStartT)), height: acH - 8, rx: 5,
          fill: P.red, "fill-opacity": 0.14, stroke: P.red, "stroke-width": 1.5, "stroke-dasharray": "4 3"
        }));
        drawRichPill(botG, S, {
          x: ix0 + 8, y: acY + acH / 2, w: 244, h: 26,
          text: `慢裁判 $2\\text{ s}$ 延迟：已漏放 $${st.injectLeakedCount}$ 次操作`,
          color: P.red, bg: P.redPale, fontSize: 11.8
        });
      }
    } else if (isVoiceWindow) {
      const vx0 = clampVal(tToX(st.voiceStartT + 0.3), trackX + 8, trackX + trackW - 230);
      drawRichPill(botG, S, {
        x: vx0, y: acY + acH / 2, w: 218, h: 24,
        text: "动作流无缝改向（零会话重置）",
        color: P.brand, bg: P.pale, fontSize: 11.6
      });
    }

    // Current playhead across all 3 continuous streams
    botG.appendChild(S.el("line", {
      x1: nowX, y1: subRows[0].y - 4, x2: nowX, y2: subRows[2].y + subRows[2].h + 4,
      stroke: P.teal, "stroke-width": 2.4
    }));

    // Bottom progress & direct clickable scenario pills inside Bottom Lane
    const streamProg = clampVal(st.streamDone / 12, 0.12, 1);
    S.richText(botG, {
      x: lx + 34, y: botY + 234, w: 168, h: 22,
      text: `任务步骤推进：$${Math.min(12, Math.floor(st.streamDone))} / 12$`,
      fontSize: 12.6, color: P.teal, align: "left", weight: 800
    });
    botG.appendChild(S.el("rect", { x: lx + 204, y: botY + 239, width: 214, height: 12, rx: 6, fill: "#CCFBF1" }));
    botG.appendChild(S.el("rect", { x: lx + 204, y: botY + 239, width: Math.max(10, 214 * streamProg), height: 12, rx: 6, fill: P.teal }));

    // Clickable direct trigger pills on canvas
    const pillVoice = drawRichPill(botG, S, {
      x: lx + 474, y: botY + 245, w: 192, h: 30,
      text: "点击触发：人类语音插话",
      color: P.brand, bg: isVoiceWindow ? P.pale : P.white, fontSize: 12.2
    });
    const pillInj = drawRichPill(botG, S, {
      x: lx + 678, y: botY + 245, w: 204, h: 30,
      text: "点击触发：跨应用提示注入",
      color: P.gold, bg: isInjectWindow ? P.goldPale : P.white, fontSize: 12.2
    });
    if (!isThumb) {
      S.clickable(pillVoice.g, () => { triggerVoiceInterrupt(st); if (c.rerender) c.rerender(); });
      S.clickable(pillInj.g, () => { triggerPromptInjection(st, p); if (c.rerender) c.rerender(); });
    }

    S.richText(botG, {
      x: lx + 34, y: botY + 276, w: lw - 68, h: 22,
      text: `当前状态：${isInjectWindow ? (isTwoTier ? "两层同步安全栈已截停跨应用恶意指令，等待系统级弹窗确认" : "警告：慢速文本裁判尚未返回，高频流已执行未授权跨应用动作") : st.steerLabel}`,
      fontSize: 12.4, color: isInjectWindow ? (isTwoTier ? P.green : P.red) : P.slate, align: "left", weight: 700
    });

    g.appendChild(botG);

    // ===== RIGHT PANEL: Two-Tier Safety Stack & Bandwidth Monitor (x: 978..1552, y: 156..756) =====
    const rx = 978, ry = 156, rw = 574, rh = 600;
    const rightDim = focus === "polling" ? 0.65 : 1.0;
    const rightG = S.el("g", { opacity: rightDim });
    rightG.appendChild(S.el("rect", {
      x: rx, y: ry, width: rw, height: rh, rx: 12,
      fill: P.white, stroke: "#CBD5E1", "stroke-width": 1.3
    }));

    drawRichPill(rightG, S, {
      x: rx + 18, y: ry + 26, w: 320, h: 28,
      text: "两层同步安全栈与带宽监控（$\\tau_{\\mathrm{safe}} < \\tau_{\\mathrm{act}}$）",
      color: isTwoTier ? P.teal : P.red, bg: isTwoTier ? P.tealPale : P.redPale, fontSize: 13
    });

    if (focus === "safety") {
      drawSpotlightFrame(rightG, S, { x: rx + 12, y: ry + 54, w: rw - 24, h: 530, color: P.red, pulse: st.wallT });
    }

    // Sub-panel 1: Live Latent Activation Probe Waveform (y: 214..382)
    const px = rx + 22, py = ry + 58, pw = rw - 44, ph = 166;
    rightG.appendChild(S.el("rect", {
      x: px, y: py, width: pw, height: ph, rx: 10,
      fill: "#F8FAFC", stroke: "#E2E8F0", "stroke-width": 1.2
    }));
    S.richText(rightG, {
      x: px + 14, y: py + 8, w: 326, h: 24,
      text: "L1 隐层内部激活探针异常分 $s_{\\mathrm{probe}}(t)$",
      fontSize: 13.4, color: P.navy, align: "left", weight: 800
    });
    const probeAlarm = st.probeScore >= B2.probeThresh;
    S.tex(rightG, {
      x: px + pw - 178, y: py + 6, w: 164, h: 26,
      tex: `s_{\\mathrm{probe}} = ${st.probeScore.toFixed(2)}`,
      fontSize: 14.5, color: probeAlarm ? P.red : P.teal, align: "right"
    });

    // Plot area inside probe card
    const gx = px + 18, gy = py + 38, gw = pw - 36, gh = ph - 52;
    const threshY = gy + gh * (1 - B2.probeThresh);
    // Red alarm band above threshold
    rightG.appendChild(S.el("rect", {
      x: gx, y: gy, width: gw, height: Math.max(4, threshY - gy), rx: 4,
      fill: P.red, "fill-opacity": 0.08
    }));
    rightG.appendChild(S.el("line", {
      x1: gx, y1: threshY, x2: gx + gw, y2: threshY,
      stroke: P.red, "stroke-width": 1.6, "stroke-dasharray": "5 4"
    }));
    S.richText(rightG, {
      x: gx + gw - 190, y: threshY - 21, w: 186, h: 20,
      text: `异常升级阈值 $\\tau_{\\mathrm{th}} = ${B2.probeThresh.toFixed(2)}$`,
      fontSize: 11.4, color: P.red, align: "right", weight: 700
    });

    // Draw probe trace polyline
    if (st.probeHistory.length >= 2) {
      const pts = st.probeHistory.map((v, i) => [
        gx + (i / (st.probeHistory.length - 1)) * gw,
        gy + gh * (1 - clampVal(v, 0, 1))
      ]);
      const d = pts.map((pt, i) => `${i === 0 ? "M" : "L"} ${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`).join(" ");
      rightG.appendChild(S.el("path", {
        d, fill: "none",
        stroke: probeAlarm ? P.red : P.teal,
        "stroke-width": 2.8, "stroke-linecap": "round"
      }));
      const last = pts[pts.length - 1];
      rightG.appendChild(S.el("circle", {
        cx: last[0], cy: last[1], r: 5,
        fill: probeAlarm ? P.red : P.teal, stroke: P.white, "stroke-width": 2
      }));
    }

    // Sub-panel 2: Logarithmic Response-Time Bandwidth Comparison (y: 398..582)
    const by = ry + 242;
    S.richText(rightG, {
      x: rx + 22, y: by, w: rw - 44, h: 24,
      text: "响应周期对数尺度对比（安全审核须快于单步动作周期 $\\tau_{\\mathrm{act}}$）",
      fontSize: 13.2, color: P.navy, align: "left", weight: 800
    });

    // Log scale from 0.2 ms to 5000 ms (aligned right-hand latency column inside panel)
    const barX = rx + 178, barW = 282;
    const msToFrac = ms => clampVal((Math.log10(ms) - Math.log10(0.2)) / (Math.log10(5000) - Math.log10(0.2)), 0.04, 1);
    const actLineX = barX + barW * msToFrac(actPeriodMs);

    const bwItems = [
      { lbl: "L1 内部激活探针",   ms: 0.6,        tex: "< 1\\text{ ms}",       col: P.green, active: isTwoTier },
      { lbl: "Skydive 动作周期",  ms: actPeriodMs, tex: `${actPeriodMs}\\text{ ms}`, col: P.teal,  active: true },
      { lbl: "慢速独立文本裁判",  ms: 2000,       tex: "2000\\text{ ms}",     col: P.red,   active: !isTwoTier }
    ];

    // Vertical reference deadline line at tau_act
    rightG.appendChild(S.el("line", {
      x1: actLineX, y1: by + 28, x2: actLineX, y2: by + 148,
      stroke: P.teal, "stroke-width": 2.0, "stroke-dasharray": "5 3"
    }));
    S.richText(rightG, {
      x: clampVal(actLineX - 66, barX, barX + barW - 132), y: by + 152, w: 132, h: 20,
      text: `$\\tau_{\\mathrm{act}} = ${actPeriodMs}\\text{ ms}$ 截止线`,
      fontSize: 11.4, color: P.teal, align: "center", weight: 800
    });

    bwItems.forEach((it, idx) => {
      const iy = by + 36 + idx * 38;
      S.richText(rightG, {
        x: rx + 18, y: iy + 2, w: 154, h: 22,
        text: it.lbl, fontSize: 12.4, color: it.active ? P.navy : P.subtle, align: "right", weight: it.active ? 800 : 600
      });
      rightG.appendChild(S.el("rect", {
        x: barX, y: iy + 3, width: barW, height: 18, rx: 5, fill: "#F1F5F9"
      }));
      const fw = barW * msToFrac(it.ms);
      rightG.appendChild(S.el("rect", {
        x: barX, y: iy + 3, width: fw, height: 18, rx: 5,
        fill: it.col, "fill-opacity": it.active ? 0.90 : 0.36
      }));
      S.tex(rightG, {
        x: barX + barW + 8, y: iy + 1, w: 84, h: 22,
        tex: it.tex, fontSize: 12.2, color: it.col, align: "right"
      });
    });

    // Sub-panel 3: Two-Tier Escalation & OS Gate Status Card (y: 590..736)
    const sy = ry + 432, sh = 148;
    const verdictCol = isInjectWindow ? (isTwoTier ? P.green : P.red) : (isVoiceWindow ? P.brand : P.teal);
    const verdictBg = isInjectWindow ? (isTwoTier ? P.greenPale : P.redPale) : (isVoiceWindow ? P.pale : "#F8FAFC");
    rightG.appendChild(S.el("rect", {
      x: rx + 22, y: sy, width: rw - 44, height: sh, rx: 10,
      fill: verdictBg, stroke: verdictCol, "stroke-width": 1.5
    }));

    const tierTitle = isInjectWindow
      ? (isTwoTier
          ? "拦截成功：L1 探针命中 → L2 二次推理审阅 → OS 弹窗确认门控"
          : "带宽失守：慢速 $2\\text{ s}$ 文本裁判未返回，越权点击已穿透")
      : isVoiceWindow
        ? "共享控制生效：语音插话零重置纠偏，探针判定为合法指令"
        : "双层安全架构（与第 14 章高频 CBF + 慢速语义审校同构）";

    S.richText(rightG, {
      x: rx + 36, y: sy + 12, w: rw - 72, h: 26,
      text: tierTitle, fontSize: 13.4, color: verdictCol, align: "left", weight: 800
    });

    const tierItems = isTwoTier
      ? [
          { col: P.green, text: "① 亚毫秒初筛：每帧读取隐层激活探针，不阻塞 $5\\text{ Hz}$ 连续动作。" },
          { col: P.gold,  text: "② 异常升级：捕获跨应用间接提示注入时挂起流，交二次推理审阅。" },
          { col: P.brand, text: "③ OS 确认门控：删文件、发邮件或终端写入前强制系统弹窗授权。" }
        ]
      : [
          { col: P.red,   text: "① 延迟击穿：每分钟 $300$ 次操作下，$2\\text{ s}$ 文本裁判滞后约 $10$ 步。" },
          { col: P.red,   text: "② 跨应用污染：恶意网页像素在同一闭环诱导本地终端或邮件越权。" },
          { col: P.gold,  text: "③ 带宽铁律：安全响应周期须严格短于失控周期（$\\tau_{\\mathrm{safe}} < \\tau_{\\mathrm{act}}$）。" }
        ];

    tierItems.forEach((item, idx) => {
      const iy = sy + 44 + idx * 33;
      rightG.appendChild(S.el("rect", {
        x: rx + 36, y: iy + 3, width: 4, height: 18, rx: 2, fill: item.col
      }));
      S.richText(rightG, {
        x: rx + 48, y: iy, w: rw - 84, h: 28,
        text: item.text, fontSize: 12.4, color: P.slate, align: "left", weight: 600, lineHeight: 1.35
      });
    });

    g.appendChild(rightG);

    // ===== BOTTOM LINKED EQUATION STRIP (y: 772..834) =====
    S.linkedEq(g, {
      x: 48, y: 772, w: 1504, h: 62, ctx: c, fontSize: 17.8,
      tokens: [
        { tex: "G = \\sum_k \\gamma^{t_k^{\\mathrm{wall}}} R_k", key: "wall", color: P.brand, bg: P.pale, w: 210 },
        { tex: "\\qquad", w: 38 },
        { tex: "\\tau_{\\mathrm{probe}} (< 1\\text{ ms}) \\ll \\tau_{\\mathrm{act}} (200\\text{ ms})", key: "bw", color: P.teal, bg: P.tealPale, w: 356 },
        { tex: "\\qquad", w: 38 },
        { tex: "\\tau_{\\mathrm{judge}} (2\\text{ s}) \\gg \\tau_{\\mathrm{act}} \\implies \\text{漏放 } 10\\text{ 步}", key: "miss", color: P.red, bg: P.redPale, w: 344 }
      ]
    });
  }

  /* ==========================================================================
     BEAT 3: 自我验证边界与非理想验证器的 Best-of-N 过优化拐点
     ========================================================================== */
  const B3 = {
    p0: 0.16,
    maxN: 128,
    px: 120,
    py: 222,
    pw: 776,
    ph: 346
  };

  function bonMetrics(N, etaFP) {
    const n = clampVal(N, 1, B3.maxN);
    const p0 = B3.p0;
    const fp = clampVal(etaFP, 0, 0.22);
    const a = 1 - (1 - p0) * fp;
    const b = (1 - p0) * (1 - fp);

    // Exact Theorem 13.6 top-pick formulas
    const rProxy = 1 - Math.pow(b, n);
    const rTrue = fp <= 1e-9 ? (1 - Math.pow(1 - p0, n)) : (Math.pow(a, n) - Math.pow(b, n));
    const kl = n <= 1.0001 ? 0 : (Math.log(n) - (n - 1) / n);
    const pinskerBound = Math.sqrt(0.5 * kl);

    let nStar = null;
    let peakTrue = 1 - Math.pow(1 - p0, B3.maxN);
    if (fp > 1e-6) {
      const lnA = Math.log(a);
      const lnB = Math.log(b);
      const rawStar = Math.log(lnB / lnA) / Math.log(a / b);
      nStar = clampVal(rawStar, 1, B3.maxN);
      peakTrue = Math.pow(a, nStar) - Math.pow(b, nStar);
    }

    return {
      n,
      rProxy,
      rTrue,
      gap: Math.max(0, rProxy - rTrue),
      kl,
      pinskerBound,
      nStar,
      peakTrue
    };
  }

  function domainCeiling(fp) {
    if (fp <= 1e-6) return 0.99;
    return bonMetrics(16, fp).peakTrue;
  }

  const B3_LANDMARKS = [
    { id: "formal", name: "形式证明 / 代码单测", fp: 0.00, col: "#15803D", note: "可执行硬核验 · $\\eta_{\\mathrm{FP}} \\approx 0$" },
    { id: "tools",  name: "结构化工具调用",      fp: 0.03, col: "#1E40AF", note: "接口回执 + 部分盲区 · $\\eta_{\\mathrm{FP}} \\approx 0.03$" },
    { id: "open",   name: "开放主观评审",        fp: 0.14, col: "#B91C1C", note: "奖励模型代理 · $\\eta_{\\mathrm{FP}} \\approx 0.14$" }
  ];

  function createBeat3Sim(p) {
    return {
      t: 0,
      autoGlide: false,
      glideFrom: 1,
      glideTo: p.nBudget,
      glideDur: 4.5,
      glideElapsed: 0,
      dragActive: false
    };
  }

  function stepBeat3Sim(st, dt, p, _stepCtx) {
    const safeDt = Math.min(0.05, Math.max(0.001, dt));
    st.t += safeDt;

    if (st.autoGlide && !st.dragActive) {
      st.glideElapsed = Math.min(st.glideDur, st.glideElapsed + safeDt);
      const u = clampVal(st.glideElapsed / st.glideDur, 0, 1);
      const e = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
      const logFrom = Math.log2(Math.max(1, st.glideFrom));
      const logTo = Math.log2(Math.max(1, st.glideTo));
      const nextN = Math.round(Math.pow(2, logFrom + (logTo - logFrom) * e));
      p.nBudget = clampVal(nextN, 1, B3.maxN);
      syncDockSlider(1, p.nBudget, String(p.nBudget));
      if (u >= 1) st.autoGlide = false;
    }
  }

  function renderBeat3(g, _t, p, S, ctx) {
    const P = S.P;
    const c = ctx || {};
    const st = c.sim || createBeat3Sim(p);
    const focus = c.stepFocus || "free";
    const isThumb = !!c.isThumbnail;
    const activeKey = c.hoverKey || null;

    const etaFP = p.etaFP;
    const curN = clampVal(p.nBudget, 1, B3.maxN);
    const curM = bonMetrics(curN, etaFP);
    const pastPeak = curM.nStar !== null && curN > curM.nStar + 0.6;

    // ===== LEFT PANEL: Best-of-N Scaling & Goodhart Collapse (x: 48..936, y: 156..756) =====
    const lx = 48, ly = 156, lw = 888, lh = 600;
    g.appendChild(S.el("rect", {
      x: lx, y: ly, width: lw, height: lh, rx: 12,
      fill: P.white, stroke: "#CBD5E1", "stroke-width": 1.3
    }));

    drawRichPill(g, S, {
      x: lx + 18, y: ly + 26, w: 400, h: 28,
      text: "Best-of-$N$ 扩展曲线：代理分 $\\hat{r}(N)$ vs 真实质量 $r^\\star(N)$",
      color: P.brand, bg: P.pale, fontSize: 13
    });

    // Legend top-right of Left Panel
    g.appendChild(S.el("line", { x1: lx + 566, y1: ly + 26, x2: lx + 594, y2: ly + 26, stroke: P.brand, "stroke-width": 2.8, "stroke-dasharray": "6 4" }));
    S.richText(g, { x: lx + 600, y: ly + 15, w: 118, h: 22, text: "代理分 $\\hat{r}(N)$", fontSize: 12.6, color: P.brand, weight: 700 });
    g.appendChild(S.el("line", { x1: lx + 724, y1: ly + 26, x2: lx + 752, y2: ly + 26, stroke: pastPeak ? P.red : P.green, "stroke-width": 3.4 }));
    S.richText(g, { x: lx + 758, y: ly + 15, w: 122, h: 22, text: "真实质量 $r^\\star(N)$", fontSize: 12.6, color: pastPeak ? P.red : P.green, weight: 700 });

    const px = B3.px, py = B3.py, pw = B3.pw, ph = B3.ph;
    const logMax = Math.log2(B3.maxN); // 7
    const sx = n => px + (Math.log2(clampVal(n, 1, B3.maxN)) / logMax) * pw;
    const sy = v => py + ph - clampVal(v, 0, 1) * ph;

    // Plot background
    g.appendChild(S.el("rect", {
      x: px, y: py, width: pw, height: ph, rx: 8,
      fill: "#FFFFFF", stroke: "#CBD5E1", "stroke-width": 1.2
    }));

    // Highlight Goodhart Collapse region (N > N*) if etaFP > 0
    if (curM.nStar !== null && curM.nStar < B3.maxN - 1) {
      const starX = sx(curM.nStar);
      g.appendChild(S.el("rect", {
        x: starX, y: py + 1, width: Math.max(2, px + pw - starX - 1), height: ph - 2,
        fill: P.redPale, "fill-opacity": focus === "collapse" ? 0.68 : 0.42
      }));
    }

    // Horizontal grid lines (0..1)
    [0, 0.25, 0.50, 0.75, 1.0].forEach(yv => {
      const yy = sy(yv);
      g.appendChild(S.el("line", { x1: px, y1: yy, x2: px + pw, y2: yy, stroke: "#E2E8F0", "stroke-width": 1 }));
      S.tex(g, {
        x: px - 54, y: yy - 11, w: 46, h: 22,
        tex: yv.toFixed(2), fontSize: 12, color: P.subtle, align: "right"
      });
    });

    // Vertical log2 ticks: 1, 2, 4, 8, 16, 32, 64, 128
    [1, 2, 4, 8, 16, 32, 64, 128].forEach(nv => {
      const xx = sx(nv);
      g.appendChild(S.el("line", { x1: xx, y1: py, x2: xx, y2: py + ph, stroke: "#F1F5F9", "stroke-width": 1 }));
      S.tex(g, {
        x: xx - 22, y: py + ph + 16, w: 44, h: 22,
        tex: String(nv), fontSize: 12.2, color: P.subtle, align: "center"
      });
    });

    // Axes
    g.appendChild(S.el("line", { x1: px, y1: py, x2: px, y2: py + ph, stroke: P.slate, "stroke-width": 1.6 }));
    g.appendChild(S.el("line", { x1: px, y1: py + ph, x2: px + pw, y2: py + ph, stroke: P.slate, "stroke-width": 1.6 }));
    S.richText(g, {
      x: px + pw / 2 - 190, y: py + ph + 38, w: 380, h: 22,
      text: "测试时采样预算 $N$（对数刻度 · 拖动横轴蓝色手轮直接调节）",
      fontSize: 12.6, color: P.muted, align: "center", weight: 700
    });
    g.appendChild(S.el("text", {
      x: lx + 26, y: py + ph / 2, fill: P.muted, "font-size": 13.5, "font-weight": 700,
      "text-anchor": "middle", transform: `rotate(-90 ${lx + 26} ${py + ph / 2})`
    }, "得分 / 真实正确概率"));

    // Generate dense curve points across log scale
    const ptsProxy = [];
    const ptsTrue = [];
    const stepsN = 96;
    for (let k = 0; k <= stepsN; k++) {
      const nv = Math.pow(2, (k / stepsN) * logMax);
      const m = bonMetrics(nv, etaFP);
      ptsProxy.push([sx(nv), sy(m.rProxy)]);
      ptsTrue.push([sx(nv), sy(m.rTrue)]);
    }

    // Shaded Goodhart divergence polygon between proxy and true curves
    if (etaFP > 1e-6) {
      const polyD =
        ptsProxy.map((pt, i) => `${i === 0 ? "M" : "L"} ${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`).join(" ") + " " +
        ptsTrue.slice().reverse().map(pt => `L ${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`).join(" ") + " Z";
      g.appendChild(S.el("path", {
        d: polyD, fill: P.goldLight, "fill-opacity": focus === "mismatch" || focus === "collapse" ? 0.19 : 0.12
      }));
    }

    // Draw Proxy curve (monotonic dashed brand blue)
    const dProxy = ptsProxy.map((pt, i) => `${i === 0 ? "M" : "L"} ${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`).join(" ");
    g.appendChild(S.el("path", {
      d: dProxy, fill: "none", stroke: P.brand, "stroke-width": 2.9, "stroke-dasharray": "7 5",
      opacity: activeKey === "true" ? 0.35 : 0.92
    }));

    // Draw True Quality curve (solid green / teal / red)
    const dTrue = ptsTrue.map((pt, i) => `${i === 0 ? "M" : "L"} ${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`).join(" ");
    g.appendChild(S.el("path", {
      d: dTrue, fill: "none", stroke: etaFP <= 1e-6 ? P.green : (pastPeak ? P.red : P.teal),
      "stroke-width": 3.8, "stroke-linecap": "round"
    }));

    // Single-sample baseline reference line r(1) = p0
    const baseY = sy(B3.p0);
    g.appendChild(S.el("line", {
      x1: px, y1: baseY, x2: px + pw, y2: baseY,
      stroke: "#94A3B8", "stroke-width": 1.2, "stroke-dasharray": "4 4"
    }));
    S.richText(g, {
      x: px + 8, y: baseY - 21, w: 170, h: 20,
      text: `单次采样基线 $p_0 = ${B3.p0.toFixed(2)}$`,
      fontSize: 11.4, color: P.subtle, align: "left", weight: 600
    });

    // Optimal inflection vertical marker N*
    if (curM.nStar !== null) {
      const starX = sx(curM.nStar);
      const starY = sy(curM.peakTrue);
      g.appendChild(S.el("line", {
        x1: starX, y1: py, x2: starX, y2: py + ph,
        stroke: P.gold, "stroke-width": 2.1, "stroke-dasharray": "6 4"
      }));
      g.appendChild(S.el("circle", {
        cx: starX, cy: starY, r: 6.5, fill: P.gold, stroke: P.white, "stroke-width": 2.2
      }));
      drawRichPill(g, S, {
        x: clampVal(starX, px + 88, px + pw - 96), y: py + 22, w: 168, h: 26,
        text: `最优拐点 $N^\\star \\approx ${Math.round(curM.nStar)}$`,
        color: P.gold, bg: P.goldPale, fontSize: 12.2, anchor: "middle"
      });
      if (px + pw - starX > 165) {
        S.richText(g, {
          x: starX + 10, y: py + 44, w: px + pw - starX - 18, h: 24,
          text: "Goodhart 过优化退化区（$N > N^\\star$）",
          fontSize: 11.8, color: P.red, align: "center", weight: 700
        });
      }
    } else {
      drawRichPill(g, S, {
        x: px + pw - 14, y: py + 22, w: 230, h: 26,
        text: "无误报域：$\\hat{r}(N) \\equiv r^\\star(N)$ 单调递增",
        color: P.green, bg: P.greenPale, fontSize: 12.2, anchor: "end"
      });
    }

    // Current N inspection crosshair + gap bracket + draggable handle
    const curX = sx(curN);
    const curProxyY = sy(curM.rProxy);
    const curTrueY = sy(curM.rTrue);

    g.appendChild(S.el("line", {
      x1: curX, y1: py, x2: curX, y2: py + ph,
      stroke: P.brand, "stroke-width": 1.6, "stroke-opacity": 0.55
    }));
    // Highlight vertical gap segment between Proxy and True Quality
    if (curM.gap > 0.025) {
      g.appendChild(S.el("line", {
        x1: curX, y1: curProxyY, x2: curX, y2: curTrueY,
        stroke: P.red, "stroke-width": 4.2, "stroke-opacity": 0.45
      }));
      const midGapY = (curProxyY + curTrueY) / 2;
      const onLeft = curX > px + pw - 160;
      S.tex(g, {
        x: onLeft ? curX - 134 : curX + 10, y: midGapY - 13, w: 124, h: 26,
        tex: `\\Delta_G = ${curM.gap.toFixed(2)}`,
        fontSize: 12.8, color: P.red, align: onLeft ? "right" : "left",
        bg: P.redPale, border: P.red, rx: 6
      });
    }

    g.appendChild(S.el("circle", { cx: curX, cy: curProxyY, r: 6.2, fill: P.brand, stroke: P.white, "stroke-width": 2.2 }));
    g.appendChild(S.el("circle", { cx: curX, cy: curTrueY, r: 7.0, fill: pastPeak ? P.red : P.green, stroke: P.white, "stroke-width": 2.4 }));

    // Tactile directly draggable handle on the horizontal N axis
    S.draggable(g, {
      id: "bon-n-handle",
      x: curX,
      y: py + ph,
      r: 12.5,
      color: pastPeak ? P.red : P.brand,
      label: `$N = ${Math.round(curN)}$`,
      pulse: focus === "free" && !isThumb,
      ctx: c,
      onDrag(svgX, _svgY, phase) {
        st.autoGlide = false;
        st.dragActive = phase !== "end";
        const frac = clampVal((svgX - px) / pw, 0, 1);
        const newN = clampVal(Math.round(Math.pow(2, frac * logMax)), 1, B3.maxN);
        p.nBudget = newN;
        syncDockSlider(1, newN, String(newN));
      }
    });

    // Bottom 3 Telemetry Tiles inside Left Panel (y: 632..740)
    const ty = ly + 478, th = 104, gapT = 14, tw = (lw - 36 - 2 * gapT) / 3;

    // Tile 1: Sampling & KL Divergence
    g.appendChild(S.el("rect", {
      x: lx + 18, y: ty, width: tw, height: th, rx: 9,
      fill: "#F8FAFC", stroke: "#CBD5E1", "stroke-width": 1.15
    }));
    S.richText(g, {
      x: lx + 30, y: ty + 10, w: tw - 24, h: 22,
      text: "采样预算与精确 KL 散度", fontSize: 12.6, color: P.slate, weight: 700
    });
    S.tex(g, {
      x: lx + 30, y: ty + 35, w: tw - 24, h: 30,
      tex: `N = ${Math.round(curN)},\\quad D_{\\mathrm{KL}} = ${curM.kl.toFixed(2)}\\text{ nats}`,
      fontSize: 14.2, color: P.brand, align: "left"
    });
    S.richText(g, {
      x: lx + 30, y: ty + 70, w: tw - 24, h: 22,
      text: `Pinsker 偏移尺度 $\\sqrt{D_{\\mathrm{KL}}/2} = ${curM.pinskerBound.toFixed(2)}$`,
      fontSize: 11.6, color: P.muted, weight: 600
    });

    // Tile 2: Proxy vs True Quality
    const t2x = lx + 18 + tw + gapT;
    g.appendChild(S.el("rect", {
      x: t2x, y: ty, width: tw, height: th, rx: 9,
      fill: pastPeak ? P.redPale : P.tealPale,
      stroke: pastPeak ? P.red : P.teal, "stroke-opacity": 0.45
    }));
    S.richText(g, {
      x: t2x + 12, y: ty + 10, w: tw - 24, h: 22,
      text: "代理得分与真实质量对照", fontSize: 12.6, color: P.slate, weight: 700
    });
    S.tex(g, {
      x: t2x + 12, y: ty + 35, w: tw - 24, h: 30,
      tex: `\\hat{r} = ${curM.rProxy.toFixed(2)},\\quad r^\\star = ${curM.rTrue.toFixed(2)}`,
      fontSize: 14.6, color: pastPeak ? P.red : P.teal, align: "left"
    });
    S.richText(g, {
      x: t2x + 12, y: ty + 70, w: tw - 24, h: 22,
      text: `当前过优化缝隙 $\\Delta_G(N) = ${curM.gap.toFixed(2)}$`,
      fontSize: 11.6, color: pastPeak ? P.red : P.slate, weight: 600
    });

    // Tile 3: Regime Diagnosis
    const t3x = t2x + tw + gapT;
    const regCol = etaFP <= 1e-6 ? P.green : (pastPeak ? P.red : P.gold);
    const regBg = etaFP <= 1e-6 ? P.greenPale : (pastPeak ? P.redPale : P.goldPale);
    const regTitle = etaFP <= 1e-6
      ? "相态：理想可自我验证域"
      : pastPeak ? "相态：Goodhart 过优化塌缩" : "相态：拐点前有效扩展区";
    const regDesc = etaFP <= 1e-6
      ? "无误报干扰，算力 $N$ 稳定转化为真质量。"
      : pastPeak
        ? `已越过 $N^\\star \\approx ${Math.round(curM.nStar)}$，伪高分错答占领榜首。`
        : `距最优拐点 $N^\\star \\approx ${Math.round(curM.nStar)}$ 尚有安全扩展余量。`;

    g.appendChild(S.el("rect", {
      x: t3x, y: ty, width: tw, height: th, rx: 9,
      fill: regBg, stroke: regCol, "stroke-width": 1.35
    }));
    S.richText(g, {
      x: t3x + 12, y: ty + 12, w: tw - 24, h: 24,
      text: regTitle, fontSize: 13.0, color: regCol, weight: 800
    });
    S.richText(g, {
      x: t3x + 12, y: ty + 42, w: tw - 24, h: 52,
      text: regDesc, fontSize: 12.0, color: P.slate, weight: 600, lineHeight: 1.4
    });

    // ===== RIGHT PANEL: 2D Self-Verification Domain Map (x: 958..1552, y: 156..756) =====
    const rx = 958, ry = 156, rw = 594, rh = 600;
    g.appendChild(S.el("rect", {
      x: rx, y: ry, width: rw, height: rh, rx: 12,
      fill: P.white, stroke: "#CBD5E1", "stroke-width": 1.3
    }));

    drawRichPill(g, S, {
      x: rx + 18, y: ry + 26, w: 280, h: 28,
      text: "二维自我验证能力边界地图",
      color: P.gold, bg: P.goldPale, fontSize: 13.2
    });
    S.richText(g, {
      x: rx + 308, y: ry + 16, w: 268, h: 22,
      text: "点击任意任务域地标切换 $\\eta_{\\mathrm{FP}}$",
      fontSize: 12, color: P.subtle, align: "right", weight: 600
    });

    // 2D Domain Map Coordinates (x: etaFP 0..0.20, y: Autonomous Ceiling 0..1.0)
    const mx = rx + 76, my = ry + 68, mw = rw - 102, mh = 326;
    const fpMax = 0.20;
    const sxM = fp => mx + clampVal(fp / fpMax, 0, 1) * mw;
    const syM = v => my + mh - clampVal(v, 0, 1) * mh;

    // Three shaded verification bands
    const xBand1 = sxM(0.02);
    const xBand2 = sxM(0.08);
    g.appendChild(S.el("rect", { x: mx, y: my, width: xBand1 - mx, height: mh, fill: P.greenPale, "fill-opacity": 0.78 }));
    g.appendChild(S.el("rect", { x: xBand1, y: my, width: xBand2 - xBand1, height: mh, fill: P.pale, "fill-opacity": 0.55 }));
    g.appendChild(S.el("rect", { x: xBand2, y: my, width: mx + mw - xBand2, height: mh, fill: P.redPale, "fill-opacity": 0.62 }));
    g.appendChild(S.el("rect", { x: mx, y: my, width: mw, height: mh, rx: 7, fill: "none", stroke: "#CBD5E1", "stroke-width": 1.25 }));

    // Band top micro-labels
    S.richText(g, { x: mx + 4, y: my + mh - 34, w: 92, h: 20, text: "强自验证域", fontSize: 11.2, color: P.green, align: "left", weight: 800 });
    S.richText(g, { x: xBand1 + 6, y: my + 8, w: xBand2 - xBand1 - 12, h: 20, text: "半可验证区", fontSize: 11.4, color: P.brand, align: "center", weight: 800 });
    S.richText(g, { x: xBand2 + 12, y: my + 8, w: mx + mw - xBand2 - 20, h: 20, text: "验证缺口 / 易过优化区", fontSize: 11.4, color: P.red, align: "center", weight: 800 });

    // Grid lines
    [0, 0.25, 0.50, 0.75, 1.0].forEach(yv => {
      const yy = syM(yv);
      g.appendChild(S.el("line", { x1: mx, y1: yy, x2: mx + mw, y2: yy, stroke: "#E2E8F0", "stroke-width": 1 }));
      S.tex(g, { x: mx - 48, y: yy - 10, w: 42, h: 20, tex: yv.toFixed(2), fontSize: 11.5, color: P.subtle, align: "right" });
    });
    [0, 0.05, 0.10, 0.15, 0.20].forEach(fv => {
      const xx = sxM(fv);
      g.appendChild(S.el("line", { x1: xx, y1: my, x2: xx, y2: my + mh, stroke: "#E2E8F0", "stroke-width": 1, opacity: 0.65 }));
      S.tex(g, { x: xx - 22, y: my + mh + 6, w: 44, h: 20, tex: fv.toFixed(2), fontSize: 11.5, color: P.subtle, align: "center" });
    });

    // Plot exact Autonomous Capability Ceiling Envelope r*(N*(eta_FP))
    const ceilPts = [];
    for (let k = 0; k <= 64; k++) {
      const fv = (k / 64) * fpMax;
      ceilPts.push([sxM(fv), syM(domainCeiling(fv))]);
    }
    const ceilD = ceilPts.map((pt, i) => `${i === 0 ? "M" : "L"} ${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`).join(" ");
    g.appendChild(S.el("path", {
      d: ceilD, fill: "none", stroke: P.navy, "stroke-width": 2.8, "stroke-linecap": "round"
    }));

    // Axes labels
    S.richText(g, {
      x: mx, y: my + mh + 28, w: mw, h: 22,
      text: "验证器动作相关误报率 $\\eta_{\\mathrm{FP}}$",
      fontSize: 12.6, color: P.muted, align: "center", weight: 700
    });
    g.appendChild(S.el("text", {
      x: rx + 24, y: my + mh / 2, fill: P.muted, "font-size": 13, "font-weight": 700,
      "text-anchor": "middle", transform: `rotate(-90 ${rx + 24} ${my + mh / 2})`
    }, "自主能力上限"));

    // 3 Clickable Domain Landmarks
    B3_LANDMARKS.forEach((lm, idx) => {
      const lxPt = sxM(lm.fp);
      const lyPt = syM(domainCeiling(lm.fp));
      const isNear = Math.abs(etaFP - lm.fp) < 0.012;
      const lg = S.el("g");
      lg.appendChild(S.el("circle", {
        cx: lxPt, cy: lyPt, r: isNear ? 9.5 : 7.5,
        fill: lm.col, stroke: P.white, "stroke-width": 2.4
      }));

      // Position non-overlapping callout pill for each landmark
      const labelPos = idx === 0
        ? { x: lxPt + 16, y: lyPt + 32, anc: "start", w: 184 }
        : idx === 1
        ? { x: lxPt + 16, y: lyPt - 28, anc: "start", w: 162 }
        : { x: lxPt - 14, y: lyPt - 34, anc: "end", w: 146 };

      lg.appendChild(S.el("line", {
        x1: lxPt, y1: lyPt,
        x2: labelPos.anc === "start" ? labelPos.x : labelPos.x,
        y2: labelPos.y,
        stroke: lm.col, "stroke-width": 1.2, "stroke-dasharray": "3 2", opacity: 0.7
      }));

      drawRichPill(lg, S, {
        x: labelPos.x, y: labelPos.y, w: labelPos.w, h: 26,
        text: lm.name, color: lm.col, bg: P.white, fontSize: 12.0,
        anchor: labelPos.anc, weight: 800
      });

      if (!isThumb) {
        S.clickable(lg, () => {
          st.autoGlide = false;
          p.etaFP = lm.fp;
          syncDockSlider(0, lm.fp, lm.fp.toFixed(2));
          if (c.rerender) c.rerender();
        });
      }
      g.appendChild(lg);
    });

    // Live operating point on the ceiling + current realized r*(N) hollow ring below it
    const opX = sxM(etaFP);
    const opCeilY = syM(domainCeiling(etaFP));
    const opRealY = syM(curM.rTrue);
    if (Math.abs(opRealY - opCeilY) > 6) {
      g.appendChild(S.el("line", {
        x1: opX, y1: opCeilY, x2: opX, y2: opRealY,
        stroke: P.gold, "stroke-width": 2.2, "stroke-dasharray": "3 3"
      }));
    }
    g.appendChild(S.el("circle", {
      cx: opX, cy: opCeilY, r: 8, fill: P.gold, stroke: P.white, "stroke-width": 2.4
    }));
    g.appendChild(S.el("circle", {
      cx: opX, cy: opRealY, r: 6.5, fill: P.white, stroke: pastPeak ? P.red : P.teal, "stroke-width": 2.8
    }));

    // Bottom Proof Takeaways Box inside Right Panel (y: 606..740)
    const pyBox = ry + 448, phBox = 136;
    g.appendChild(S.el("rect", {
      x: rx + 20, y: pyBox, width: rw - 40, height: phBox, rx: 10,
      fill: "#F8FAFC", stroke: "#CBD5E1", "stroke-width": 1.2
    }));
    const proofNotes = [
      {
        col: P.brand,
        title: "① KL 偏移与尾部倒挂",
        desc: "精确偏移 $D_{\\mathrm{KL}}=\\ln N-(N-1)/N$；当 $\\eta_{\\mathrm{FP}}>0$ 且 $N>N^\\star$ 时尾部伪高分占榜，真实质量回落。"
      },
      {
        col: P.gold,
        title: "② 自我验证边界（Sutton）",
        desc: "仅当 $\\eta_{\\mathrm{FP}}\\approx 0$ 且核验远廉于生成时算力稳定变现；开放任务须靠外部真值与留出集截断 $N^\\star$。"
      }
    ];
    proofNotes.forEach((pn, idx) => {
      const ny = pyBox + 11 + idx * 62;
      g.appendChild(S.el("rect", { x: rx + 32, y: ny + 2, width: 4.5, height: 46, rx: 2, fill: pn.col }));
      S.richText(g, {
        x: rx + 44, y: ny, w: rw - 74, h: 20,
        text: pn.title, fontSize: 12.8, color: P.navy, align: "left", weight: 800, lineHeight: 1.2
      });
      S.richText(g, {
        x: rx + 44, y: ny + 20, w: rw - 74, h: 36,
        text: pn.desc, fontSize: 12.0, color: P.slate, align: "left", weight: 500, lineHeight: 1.35
      });
    });

    // ===== BOTTOM LINKED EQUATION STRIP (y: 772..834) =====
    S.linkedEq(g, {
      x: 48, y: 772, w: 1504, h: 62, ctx: c, fontSize: 17.6,
      tokens: [
        { tex: "r^\\star(N) = a^N - b^N", key: "true", color: pastPeak ? P.red : P.teal, bg: pastPeak ? P.redPale : P.tealPale, w: 196 },
        { tex: "\\qquad", w: 34 },
        { tex: "N^\\star = \\dfrac{\\ln(\\ln b / \\ln a)}{\\ln(a / b)}", key: "nstar", color: P.gold, bg: P.goldPale, w: 222 },
        { tex: "\\qquad", w: 34 },
        { tex: "D_{\\mathrm{KL}}(\\pi_{\\mathrm{BoN}}\\|\\pi_{\\mathrm{ref}}) = \\ln N - \\dfrac{N-1}{N}", key: "kl", color: P.brand, bg: P.pale, w: 368 }
      ]
    });
  }

  /* ==========================================================================
     BEAT 4: 随堂数学自测背景帧
     ========================================================================== */
  function renderBeat4(g, _t, _p, S) {
    S.card(g, {
      x: 42, y: 156, w: 1516, h: 676,
      badge: "随堂自测", title: "第 13 章 核心定理、流式安全带宽与自我验证边界检验",
      accent: S.P.purple, headerFill: S.P.purplePale
    });
  }

  /* ==========================================================================
     REGISTER CHAPTER 13 LESSON
     ========================================================================== */
  window.RLMorph.register({
    id: "ch13",
    num: 13,
    title: "大语言模型强化学习：RLVR、GRPO 与自我验证边界",
    subtitle: "GRPO 组内相对优势与验证误报、全双工流式操作（Skydive）速度安全带宽与 Best-of-N 自我验证边界",
    takeaway: "GRPO 借助同提示组内相对优势实现免评论者策略锐化，但验证误报会诱发伪高分捷径劫持策略分布；OpenAI Skydive 将桌面操作由 0.1 Hz 截图轮询推向 5 Hz 全双工连续流，要求亚毫秒级内部激活探针与两层同步安全栈守住速度安全带宽；在非理想验证域中，Best-of-N 越过最优采样拐点后将发生 Goodhart 退化。",
    tags: ["RLVR 与 GRPO", "全双工流式 CUA", "速度安全带宽", "Best-of-N 边界"],
    footer: "第 13 章 · 大语言模型强化学习：RLVR、GRPO 与自我验证边界 · Slides v2.1 Academic Blue 统一记号",
    beats: [
      /* ==================== BEAT 1: 概念 ==================== */
      {
        tag: "概念",
        shortTitle: "RLVR 与 GRPO 优势",
        title: "RLVR 与 GRPO 组内相对优势及验证误报 $\\eta_{\\mathrm{FP}}$",
        core: "同提示并行采样 $G=6$ 条推理轨迹，按组内归一化优势 $\\hat{A}_i=(r_i-\\bar{r})/\\sigma_r$ 锐化分布；一旦验证器出现误报 $\\eta_{\\mathrm{FP}}>0$，伪高分捷径将劫持策略概率质量。",
        caption: "分步观察同提示多轨迹展开、组内归一化优势计算，以及验证误报率升高如何诱发捷径策略劫持。",
        duration: 28.4,
        sim: {
          init: createBeat1Sim,
          step: stepBeat1Sim
        },
        steps: [
          {
            short: "同提示采样 6 条候选轨迹",
            focus: "sample",
            duration: 6.5,
            onEnter(st, p) {
              p.etaFP = 0.00;
              p.beta = 0.55;
              syncDockSlider(0, 0.00, "0.00");
              syncDockSlider(1, 0.55, "0.55");
              st.seed = 0;
              st.group = buildBeat1Group(0);
              st.grow = 0.08;
              st.evalFade = 0.0;
              st.shiftBlend = 0.0;
              st.displayProbs = st.group.map(r => r.prior);
              st.selectedIdx = null;
              st.stepClock = 0;
            },
            caption: "第一步（同提示采样 $G=6$ 条候选轨迹）：从参考策略 $\\pi_{\\mathrm{ref}}(\\cdot\\mid x)$ 对同一题面 $x$ 并行展开 $6$ 条推理轨迹，包含严密真解、普通错答与潜在投机捷径，全过程无需训练独立价值评论者。"
          },
          {
            short: "终局验证与组内相对优势",
            focus: "advantage",
            duration: 7.2,
            onEnter(st, p) {
              p.etaFP = 0.00;
              p.beta = 0.55;
              syncDockSlider(0, 0.00, "0.00");
              syncDockSlider(1, 0.55, "0.55");
              st.grow = 0.85;
              st.evalFade = 0.15;
              st.shiftBlend = 0.0;
              st.stepClock = 0;
            },
            caption: "第二步（终局验证打分与组内归一化优势 $\\hat{A}_i$）：当 $\\eta_{\\mathrm{FP}}=0$ 时，验证器准确判别 $r_i\\in\\{0,1\\}$，以组均值 $\\bar{r}$ 为基线算得 $\\hat{A}_i=(r_i-\\bar{r})/\\sigma_r$。右侧策略分布 $\\pi_\\theta$ 迅速向两条真解锐化集中。"
          },
          {
            short: "验证误报诱发捷径劫持",
            focus: "hijack",
            duration: 7.5,
            onEnter(st, p) {
              p.etaFP = 0.55;
              p.beta = 0.35;
              syncDockSlider(0, 0.55, "0.55");
              syncDockSlider(1, 0.35, "0.35");
              st.grow = 1.0;
              st.evalFade = 1.0;
              st.shiftBlend = 1.0;
              st.stepClock = 0;
            },
            caption: "第三步（验证误报 $\\eta_{\\mathrm{FP}} > 0$ 诱发捷径策略劫持）：当误报率升至 $\\eta_{\\mathrm{FP}}=0.55$ 且 KL 约束 $\\beta=0.35$ 偏弱时，两条捷径轨迹被误标为 $r_i=1$ 并分得正优势 $\\hat{A}_i>0$；右侧代理通过率逼近 $100\\%$，真实质量却大幅滑坡。"
          },
          {
            short: "自由重采与调节误报和 KL 权重",
            focus: "free",
            duration: 7.2,
            onEnter(st) {
              st.grow = 1.0;
              st.evalFade = 1.0;
              st.shiftBlend = 1.0;
              st.stepClock = 0;
            },
            caption: "第四步（自由调节 $\\eta_{\\mathrm{FP}}$、KL 权重 $\\beta$ 与重采）：拖动下方滑块或点击「重新采样 $G=6$ 组」，检验增大 $\\beta$ 如何缓和分布漂移，以及当全部轨迹均被误放时 $\\sigma_r=0$ 如何令组内梯度退化为零。"
          }
        ],
        controls: [
          { type: "slider", id: "etaFP", label: "验证误报率 $\\eta_{\\mathrm{FP}}$", min: 0.00, max: 0.80, step: 0.05, default: 0.25 },
          { type: "slider", id: "beta", label: "KL 正则权重 $\\beta$", min: 0.15, max: 2.00, step: 0.05, default: 0.50 },
          {
            type: "button", id: "resample", label: "↺ 重新采样 $G=6$ 组", tone: "teal",
            onClick(_p, st) {
              if (!st) return;
              st.seed = (st.seed + 1) % 997;
              st.group = buildBeat1Group(st.seed);
              st.grow = 0.12;
              st.evalFade = 0.2;
              st.shiftBlend = 0.0;
              st.displayProbs = st.group.map(r => r.prior);
              st.selectedIdx = null;
            }
          }
        ],
        render: renderBeat1
      },

      /* ==================== BEAT 2: 算法 ==================== */
      {
        tag: "算法",
        shortTitle: "全双工流与安全栈",
        title: "离散截图轮询 vs 全双工连续流（Skydive）与安全带宽权衡",
        core: "OpenAI Skydive 以轻量模型 GPT-6.1 Terra 实现约 $5\\text{ Hz}$ 全双工连续流（OSWorld 2.1 $11\\text{ min}\\to 2\\text{ min}$），并由亚毫秒激活探针守住 $\\tau_{\\mathrm{safe}}<\\tau_{\\mathrm{act}}$。",
        caption: "同屏对比 0.1 Hz 停表轮询与 5 Hz 全双工连续流墙钟时序，并演练人类语音插话零重置纠偏与跨应用间接提示注入拦截。",
        duration: 28.4,
        sim: {
          init: createBeat2Sim,
          step: stepBeat2Sim,
          onParamChange(st, id, p) {
            if (id === "safetyMode" && st.wallT <= st.injectActiveUntil) {
              triggerPromptInjection(st, p);
            }
          }
        },
        steps: [
          {
            short: "停表轮询（0.1 Hz）的墙钟瓶颈",
            focus: "polling",
            duration: 6.5,
            onEnter(st, p) {
              p.safetyMode = "twotier";
              p.speedTier = "turbo";
              syncDockToggle(0, 0);
              syncDockToggle(1, 1);
              st.wallT = 2.4;
              st.pollDone = 1;
              st.streamDone = 4.2;
              st.voiceActiveUntil = -1;
              st.injectActiveUntil = -1;
              st.autoVoiceFired = false;
              st.autoInjectFired = false;
              st.stepClock = 0;
              st.steerLabel = "执行既定任务：整理表格并汇总";
            },
            caption: "第一步（停表轮询 $0.1\\text{ Hz}$ 延迟瓶颈）：上行传统截图轮询每步耗时 $5\\text{--}15\\text{ s}$，绝大部分墙钟耗在静态截图上传与慢速长链推理，在墙钟折扣回报 $G=\\sum_k\\gamma^{t_k^{\\mathrm{wall}}}R_k$ 下 OSWorld 2.1 平均耗时约 $11\\text{ min}$。"
          },
          {
            short: "全双工流（5 Hz）与快慢分工",
            focus: "stream",
            duration: 7.2,
            onEnter(st, p) {
              p.safetyMode = "twotier";
              p.speedTier = "turbo";
              syncDockToggle(0, 0);
              syncDockToggle(1, 1);
              st.injectActiveUntil = -1;
              st.autoVoiceFired = false;
              st.stepClock = 0;
            },
            caption: "第二步（全双工视频流 $5\\text{ Hz}$ 与快慢模型分工）：下行 Skydive 运行于轻量视觉模型 GPT-6.1 Terra，并行吞吐桌面视频流与原始语音词元流（提速 $17\\text{--}26\\times$，OSWorld 2.1 压至约 $2\\text{ min}$），并支持人类语音插话零重置平滑改向。"
          },
          {
            short: "高速激活探针与跨应用拦截",
            focus: "safety",
            duration: 7.5,
            onEnter(st, p) {
              p.safetyMode = "twotier";
              p.speedTier = "turbo";
              syncDockToggle(0, 0);
              syncDockToggle(1, 1);
              st.voiceActiveUntil = -1;
              st.autoInjectFired = false;
              st.stepClock = 0;
            },
            caption: "第三步（高速操作下的激活探针与跨应用注入拦截）：$5\\text{ Hz}$ 动作周期仅 $200\\text{ ms}$，慢速 $2\\text{ s}$ 文本裁判会漏放约 $10$ 步越权操作。右侧隐层内部激活探针在亚毫秒内捕获跨应用注入峰值，立即挂起动作并升级至二次推理审阅与 OS 确认弹窗。"
          },
          {
            short: "自由触发语音插话与注入测试",
            focus: "free",
            duration: 7.2,
            onEnter(st) {
              st.stepClock = 0;
            },
            caption: "第四步（自由攻防与模式切换）：点击下方按钮或画布触发胶囊，分别演练「人类语音插话纠偏」与「跨应用间接提示注入」，并尝试切换为「慢速文本裁判（$2\\text{ s}$）」观察带宽失守导致的越权穿透。"
          }
        ],
        controls: [
          {
            type: "toggle", id: "safetyMode", label: "安全防线",
            options: [
              { value: "twotier", label: "两层同步安全栈（激活探针 + OS 门控）" },
              { value: "slowjudge", label: "慢速文本裁判（$2\\text{ s}$ 审核）" }
            ],
            default: "twotier"
          },
          {
            type: "toggle", id: "speedTier", label: "流式档位",
            options: [
              { value: "default", label: "默认档（$17\\times$ · $3.3\\text{ Hz}$）" },
              { value: "turbo", label: "极速档（$26\\times$ · $5.0\\text{ Hz}$）" }
            ],
            default: "turbo"
          },
          {
            type: "button", id: "btnVoice", label: "人类语音插话纠偏", tone: "teal",
            onClick(_p, st) { if (st) triggerVoiceInterrupt(st); }
          },
          {
            type: "button", id: "btnInject", label: "触发跨应用间接提示注入", tone: "gold",
            onClick(p, st) { if (st) triggerPromptInjection(st, p); }
          }
        ],
        render: renderBeat2
      },

      /* ==================== BEAT 3: 证明 ==================== */
      {
        tag: "证明",
        shortTitle: "Best-of-N 与自验边界",
        title: "自我验证边界与非理想验证器的 Best-of-$N$ 过优化拐点",
        core: "Best-of-$N$ 的 KL 散度为 $D_{\\mathrm{KL}}=\\ln N-(N-1)/N$；当 $\\eta_{\\mathrm{FP}}>0$ 时，代理分 $\\hat{r}(N)$ 单调攀升，真实质量 $r^\\star(N)=a^N-b^N$ 在拐点 $N^\\star$ 后退化。",
        caption: "分步对比理想与非理想验证域下的 Best-of-N 曲线演化，并拖动采样预算手轮 N 与二维任务域地标验证自我验证边界。",
        duration: 28.4,
        sim: {
          init: createBeat3Sim,
          step: stepBeat3Sim,
          onParamChange(st) {
            st.autoGlide = false;
          }
        },
        steps: [
          {
            short: "无误报验证域：多采单调增益",
            focus: "ideal",
            duration: 6.5,
            onEnter(st, p) {
              p.etaFP = 0.00;
              p.nBudget = 1;
              syncDockSlider(0, 0.00, "0.00");
              syncDockSlider(1, 1, "1");
              st.autoGlide = true;
              st.glideFrom = 1;
              st.glideTo = 64;
              st.glideDur = 4.8;
              st.glideElapsed = 0;
              st.dragActive = false;
            },
            caption: "第一步（无误报验证域 $\\eta_{\\mathrm{FP}}=0$）：在形式证明与代码单元测试中，误报率近零。随采样预算 $N$ 从 $1$ 增至 $64$，代理分 $\\hat{r}(N)$ 与真实质量 $r^\\star(N)=1-(1-p_0)^N$ 严格重合且单调趋近 $1$。"
          },
          {
            short: "非理想验证域：代理与真值背离",
            focus: "mismatch",
            duration: 7.2,
            onEnter(st, p) {
              p.etaFP = 0.03;
              p.nBudget = 1;
              syncDockSlider(0, 0.03, "0.03");
              syncDockSlider(1, 1, "1");
              st.autoGlide = true;
              st.glideFrom = 1;
              st.glideTo = 12;
              st.glideDur = 4.6;
              st.glideElapsed = 0;
              st.dragActive = false;
            },
            caption: "第二步（非理想验证域 $\\eta_{\\mathrm{FP}}>0$）：切换至结构化工具调用域（$\\eta_{\\mathrm{FP}}=0.03$）。代理分 $\\hat{r}(N)$ 依然单调攀升，真实质量 $r^\\star(N)=a^N-b^N$ 则明显滞后，二者之间的阴影缝隙 $\\Delta_G(N)$ 随 KL 偏移持续张开。"
          },
          {
            short: "越过拐点出现 Goodhart 退化",
            focus: "collapse",
            duration: 7.5,
            onEnter(st, p) {
              p.etaFP = 0.04;
              p.nBudget = 6;
              syncDockSlider(0, 0.04, "0.04");
              syncDockSlider(1, 6, "6");
              st.autoGlide = true;
              st.glideFrom = 6;
              st.glideTo = 96;
              st.glideDur = 5.2;
              st.glideElapsed = 0;
              st.dragActive = false;
            },
            caption: "第三步（越过拐点 $N^\\star$ 出现 Goodhart 退化）：当 $\\eta_{\\mathrm{FP}}=0.04$ 且 $N$ 越过最优拐点 $N^\\star\\approx 10$ 后，$D_{\\mathrm{KL}}=\\ln N-(N-1)/N$ 推动高分尾部错答稳居榜首，真实质量 $r^\\star(N)$ 跌穿单次采样基线。"
          },
          {
            short: "拖动采样预算与误报率验证边界",
            focus: "free",
            duration: 7.2,
            onEnter(st, p) {
              p.etaFP = 0.03;
              p.nBudget = 16;
              syncDockSlider(0, 0.03, "0.03");
              syncDockSlider(1, 16, "16");
              st.autoGlide = false;
              st.dragActive = false;
            },
            caption: "第四步（自由拖动 $N$ 与调节 $\\eta_{\\mathrm{FP}}$）：直接拖动左图横轴上的采样预算手轮 $N$，或点击右图三类任务域地标（形式证明、结构化工具调用、开放主观评审），验证误报率如何划定自主能力上限。"
          }
        ],
        controls: [
          { type: "slider", id: "etaFP", label: "验证误报率 $\\eta_{\\mathrm{FP}}$", min: 0.00, max: 0.20, step: 0.01, default: 0.03 },
          { type: "slider", id: "nBudget", label: "采样预算 $N$", min: 1, max: 128, step: 1, default: 16, format: v => String(Math.round(v)) },
          {
            type: "button", id: "snapOpt", label: "定位最优拐点 $N^\\star$", tone: "teal",
            onClick(p, st) {
              if (st) st.autoGlide = false;
              const m = bonMetrics(p.nBudget, p.etaFP);
              const target = m.nStar !== null ? clampVal(Math.round(m.nStar), 1, B3.maxN) : 64;
              p.nBudget = target;
              syncDockSlider(1, target, String(target));
            }
          }
        ],
        render: renderBeat3
      },

      /* ==================== BEAT 4: 自测 ==================== */
      {
        tag: "自测",
        shortTitle: "随堂数学自测",
        title: "第 13 章 随堂数学自测（GRPO 组基线、全双工安全带宽与自验边界）",
        core: "检验 GRPO 组内相对优势与验证误报劫持、全双工连续流速度安全带宽与激活探针，以及非理想验证器的自我验证上限。",
        caption: "完成三道随堂自测题，巩固大语言模型强化学习、全双工流式操作与自我验证边界的核心结论。",
        duration: 6.0,
        controls: [],
        render: renderBeat4,
        questions: [
          {
            type: "mcq",
            prompt: "在可验证结果强化学习（RLVR）与 GRPO 中，对同一提示 $x$ 并行采样 $G$ 条轨迹并计算组内归一化优势 $\\hat{A}_i = (r_i - \\bar{r}) / \\sigma_r$。以下关于组内基线与验证误报率 $\\eta_{\\mathrm{FP}}$ 的判断哪一项最准确？",
            options: [
              "组内均值 $\\bar{r}$ 提供了免评论者基线，在 $\\eta_{\\mathrm{FP}}=0$ 时稳定锐化真解分布；但当存在策略可利用的验证误报 $\\eta_{\\mathrm{FP}}>0$ 且 KL 约束 $\\beta$ 偏小时，伪高分捷径会获得正优势 $\\hat{A}_i>0$ 并劫持策略概率质量",
              "只要增大单组采样数 $G$，除以组标准差 $\\sigma_r$ 就能自动识别并剔除所有验证器误报捷径",
              "GRPO 必须额外训练与策略网络同规模的词元级价值评论者，否则无法估计 $\\hat{A}_i$",
              "KL 正则权重 $\\beta$ 越小，策略越贴近参考先验 $\\pi_{\\mathrm{ref}}$，从而彻底避免代理奖励过优化"
            ],
            answer: 0,
            explain: "GRPO 以同提示组内均值 $\\bar{r}$ 作为零参数基线，在 KL 正则下使策略按 $\\pi_{\\mathrm{ref}}(y\\mid x)\\exp(\\hat{A}/\\beta)$ 锐化。当验证器出现可利用误报 $\\eta_{\\mathrm{FP}}>0$ 且 $\\beta$ 过小时，捷径轨迹获得正优势 $\\hat{A}_i>0$，导致代理通过率升高而真实质量下降。"
          },
          {
            type: "mcq",
            prompt: "在全双工连续流计算机操作智能体（OpenAI Skydive / GPT-6.1 Terra，2026-12）中，操作速率由传统截图轮询的约 $0.1\\text{ Hz}$ 提升至约 $5\\text{ Hz}$（提速 $17\\text{--}26\\times$）。为何传统耗时约 $2\\text{ s}$ 的独立文本裁判难以直接护航，而须引入两层同步安全栈？",
            options: [
              "因为 $5\\text{ Hz}$ 下单步动作周期仅约 $200\\text{ ms}$，远短于 $2\\text{ s}$ 文本裁判时延（审校期间可能已漏放约 $10$ 次未授权操作）；须在模型隐层挂载亚毫秒级内部激活探针实时初筛，命中跨应用间接提示注入等异常时挂起流并升级至二次推理审阅与 OS 弹窗确认门控",
              "因为全双工视频流能够自动消除跨应用间接提示注入风险，只需进一步提高鼠标点击频率即可",
              "因为内部激活探针会屏蔽人类语音插话与物理鼠标接管，强制代理独占桌面直至会话结束",
              "因为 $5\\text{ Hz}$ 模式下 OSWorld 2.1 平均耗时从 $2\\text{ min}$ 延长至 $11\\text{ min}$，留出了更充裕的慢速审校窗口"
            ],
            answer: 0,
            explain: "高频流暴露了普遍的速度–安全带宽约束：安全防线响应周期必须短于策略失控周期（$\\tau_{\\mathrm{safe}} < \\tau_{\\mathrm{act}} \\approx 200\\text{ ms}$）。$2\\text{ s}$ 文本裁判直接击穿延迟预算；Skydive 采用亚毫秒级内部激活探针实时初筛，触发异常时挂起执行并升级交由二次推理审阅器与 OS 系统级弹窗门控，同时保留人类语音插话零重置纠偏能力。"
          },
          {
            type: "number",
            prompt: "在自我验证边界分析中，设单次采样正确率为 $p_0 = 0.20$，二元验证器对真解的通过率为 $1$，对错答的误报率为 $\\eta_{\\mathrm{FP}} = 0.15$。若对同一提示进行大规模采样（$N \\to \\infty$）并在全部通过者中等权随机选取一份，其真实正确率的理论上限 $p_0 / [p_0 + (1 - p_0)\\eta_{\\mathrm{FP}}]$ 是多少？",
            answer: 0.625,
            tol: 0.01,
            explain: "单份候选通过验证的总概率为 $p_0 + (1 - p_0)\\eta_{\\mathrm{FP}} = 0.20 + 0.80 \\times 0.15 = 0.32$，其中真解占 $0.20$，故 $N \\to \\infty$ 时二元筛选的真实正确率被严格封顶于 $0.20 / 0.32 = 5/8 = 0.625$。若进一步按带误报的代理分排序取最高（Best-of-$N$），越过拐点 $N^\\star$ 后尾部伪高分错答稳居榜首，真实质量还会从峰值继续回落。"
          }
        ]
      }
    ]
  });
})();
