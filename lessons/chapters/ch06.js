/* ==========================================================================
   第 6 章：无模型控制与离策略纠偏 (v2.1 分步引导与离线 KaTeX 版)
   4 节拍交互式矢量动画 · 严格对齐 Slides v2.1 Academic Blue 视觉语言
   单步三目标回传树 · 4×12 悬崖行走同屏仿真 · 离策略重要采样连乘方差与加权修正
   ========================================================================== */
(function () {
  "use strict";

  /* ---------- 确定性伪随机数生成器 (Mulberry32) ---------- */
  function makeRng(seed) {
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) >>> 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function clampVal(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  function fmtSigned(v, dec) {
    const d = dec === undefined ? 1 : dec;
    const s = Number(v).toFixed(d);
    return Number(v) > 0 ? "+" + s : s;
  }

  /* ---------- 同步下方参数栏控件读数（兼容离线无 DOM 测试） ---------- */
  function syncDockSlider(sliderIdx, value, formatted) {
    try {
      if (typeof document === "undefined" || !document.getElementById) return;
      const dock = document.getElementById("rlm-dock");
      if (!dock || typeof dock.querySelectorAll !== "function") return;
      const inputs = dock.querySelectorAll('input[type="range"]');
      const inp = inputs && inputs[sliderIdx];
      if (!inp) return;
      inp.value = String(value);
      const wrap = inp.parentElement;
      const valEl = wrap && typeof wrap.querySelector === "function" ? wrap.querySelector(".rlm-ctrl-val") : null;
      if (valEl) valEl.textContent = formatted !== undefined ? formatted : Number(value).toFixed(2);
    } catch (_) {}
  }

  function syncDockToggle(groupIdx, optionIdx) {
    try {
      if (typeof document === "undefined" || !document.getElementById) return;
      const dock = document.getElementById("rlm-dock");
      if (!dock || typeof dock.querySelectorAll !== "function") return;
      const groups = dock.querySelectorAll(".rlm-seg-group");
      const seg = groups && groups[groupIdx];
      if (!seg || typeof seg.querySelectorAll !== "function") return;
      const btns = seg.querySelectorAll(".rlm-seg-btn");
      btns.forEach((b, i) => {
        if (b && b.classList) b.classList.toggle("active", i === optionIdx);
      });
    } catch (_) {}
  }

  /* ---------- 通用离线 KaTeX 徽章胶囊与柔光聚焦框 ---------- */
  function drawMathPill(parent, S, {
    x, y, w, h = 28, text = "", color, bg, fontSize = 13,
    anchor = "start", weight = 700, dashed = false, opacity = 1
  }) {
    const str = String(text || "");
    let wBox = w;
    if (!wBox) {
      const clean = str.replace(/\\[a-zA-Z]+/g, "x").replace(/[{}^_$]/g, "");
      let est = 0;
      for (let i = 0; i < clean.length; i++) {
        est += clean.charCodeAt(i) > 255 ? fontSize * 1.04 : fontSize * 0.65;
      }
      wBox = Math.max(70, est + 26);
    }
    const rx = anchor === "middle" ? x - wBox / 2 : anchor === "end" ? x - wBox : x;
    const g = S.el("g", { opacity });
    g.appendChild(S.el("rect", {
      x: rx, y: y - h / 2, width: wBox, height: h, rx: h / 2,
      fill: bg, stroke: color, "stroke-opacity": 0.45, "stroke-width": 1.3,
      "stroke-dasharray": dashed ? "5 3" : undefined
    }));
    S.richText(g, {
      x: rx + 6, y: y - fontSize * 0.72, w: Math.max(20, wBox - 12), h: h - 2,
      text: str, fontSize, weight, color, align: "center", lineHeight: 1.2
    });
    parent.appendChild(g);
    return { g, x: rx, w: wBox };
  }

  function drawFocusHalo(parent, S, { x, y, w, h, color, rx = 12, t = 0 }) {
    parent.appendChild(S.el("rect", {
      x, y, width: w, height: h, rx,
      fill: color, "fill-opacity": 0.045 + 0.025 * Math.sin(t * 2.1),
      stroke: color, "stroke-width": 2.0, "stroke-dasharray": "7 5"
    }));
  }

  /* ==========================================================================
     BEAT 1 SIMULATION: 单步无模型控制三目标（SARSA / Q-learning / 期望 SARSA）
     ========================================================================== */
  const B1_ACTIONS = [
    { id: "up", sym: "↑", tex: "\\uparrow", name: "北行", defaultQ: 0.8, stepEdit: 0.4, role: "安全上路" },
    { id: "down", sym: "↓", tex: "\\downarrow", name: "南行", defaultQ: -10.0, stepEdit: 2.0, role: "悬崖" },
    { id: "left", sym: "←", tex: "\\leftarrow", name: "西行", defaultQ: 0.4, stepEdit: 0.4, role: "折返" },
    { id: "right", sym: "→", tex: "\\rightarrow", name: "东行", defaultQ: 0.2, stepEdit: 0.4, role: "贴边" }
  ];
  const B1_REWARD = -1.0;

  function computeB1Stats(qVals, eps, gamma) {
    let bestIdx = 0;
    for (let i = 1; i < 4; i++) {
      if (qVals[i] > qVals[bestIdx] + 1e-12) bestIdx = i;
    }
    const probs = qVals.map((_, i) => (i === bestIdx ? (1 - eps) : 0) + eps / 4);
    const maxQ = qVals[bestIdx];
    let expQ = 0;
    for (let i = 0; i < 4; i++) expQ += probs[i] * qVals[i];
    const yQ = B1_REWARD + gamma * maxQ;
    const yExp = B1_REWARD + gamma * expQ;
    const cliffPull = probs[1] * gamma * qVals[1];
    return { bestIdx, probs, maxQ, expQ, yQ, yExp, cliffPull };
  }

  function createBeat1Sim(params) {
    const sim = {
      rng: makeRng(60109),
      qVals: B1_ACTIONS.map(a => a.defaultQ),
      sampledIdx: 0,
      sampleCount: 0,
      sumSarsa: 0,
      recentSamples: [],
      sampleAccum: 0,
      pulseProg: 0.55,
      cliffHitFlash: 0,
      guidedClock: 0,
      guidedCliffShown: false
    };
    // 预置 12 次历史采样以在缩略图与初屏展现均值收敛态势
    drawBeat1Samples(sim, 12, params, false);
    sim.sampledIdx = 0;
    sim.pulseProg = 0.65;
    return sim;
  }

  function resetBeat1Samples(sim) {
    sim.sampleCount = 0;
    sim.sumSarsa = 0;
    sim.recentSamples = [];
    sim.sampleAccum = 0;
    sim.cliffHitFlash = 0;
  }

  function recordB1Sample(sim, actIdx, params, triggerFlash) {
    const yVal = B1_REWARD + params.gamma * sim.qVals[actIdx];
    sim.sampledIdx = actIdx;
    sim.sampleCount += 1;
    sim.sumSarsa += yVal;
    sim.recentSamples.push({ idx: actIdx, y: yVal });
    if (sim.recentSamples.length > 26) sim.recentSamples.shift();
    sim.pulseProg = 0;
    if (triggerFlash && sim.qVals[actIdx] <= -4.0) {
      sim.cliffHitFlash = 1.0;
    }
    return yVal;
  }

  function drawBeat1Samples(sim, count, params, triggerFlash) {
    const st = computeB1Stats(sim.qVals, params.eps, params.gamma);
    for (let k = 0; k < count; k++) {
      const u = sim.rng();
      let acc = 0;
      let chosen = 3;
      for (let i = 0; i < 4; i++) {
        acc += st.probs[i];
        if (u <= acc) {
          chosen = i;
          break;
        }
      }
      recordB1Sample(sim, chosen, params, triggerFlash && k === count - 1);
    }
  }

  function stepBeat1Sim(sim, dt, params, stepCtx) {
    const safeDt = Math.min(0.05, Math.max(0.001, dt));
    const focus = (stepCtx && stepCtx.stepFocus) || "free";
    sim.cliffHitFlash = Math.max(0, sim.cliffHitFlash - safeDt * 0.72);
    sim.pulseProg = Math.min(1, sim.pulseProg + safeDt * 0.42);
    sim.guidedClock += safeDt;

    if (focus === "v2q") {
      // 平静展示从 (S_t, A_t) 到 4 个分支的值，不跳变
      sim.sampledIdx = 0;
      return;
    }
    if (focus === "qlearn") {
      // 匀速柔和展示贪心分支回传粒子循环
      if (sim.pulseProg >= 1) sim.pulseProg = 0;
      return;
    }
    if (focus === "sarsa") {
      // 在第 3 步引导中：前 3.1 秒演示安全抽样，3.1 秒命中悬崖分支演示向下拉扯，之后柔和继续抽样
      if (!sim.guidedCliffShown && sim.guidedClock >= 3.1) {
        sim.guidedCliffShown = true;
        recordB1Sample(sim, 1, params, true);
        sim.sampleAccum = 0;
        return;
      }
      sim.sampleAccum += safeDt;
      if (sim.sampleAccum >= 2.5) {
        sim.sampleAccum -= 2.5;
        drawBeat1Samples(sim, 1, params, true);
      }
      return;
    }
    // free 模式：每 ~2.4 秒柔和抽样一次 SARSA 后继动作
    sim.sampleAccum += safeDt;
    if (sim.sampleAccum >= 2.4) {
      sim.sampleAccum -= 2.4;
      drawBeat1Samples(sim, 1, params, true);
    }
  }

  function renderBeat1(g, _progress, params, S, ctx) {
    ctx = ctx || {};
    const P = S.P;
    const sim = ctx.sim || createBeat1Sim(params);
    const focus = ctx.isThumbnail ? "free" : (ctx.stepFocus || "free");
    const hKey = ctx.hoverKey || null;
    const tNow = ctx.time || 0;
    const eps = params.eps;
    const gamma = params.gamma;
    const st = computeB1Stats(sim.qVals, eps, gamma);
    const ySarsaCur = B1_REWARD + gamma * sim.qVals[sim.sampledIdx];
    const ySarsaMean = sim.sampleCount > 0 ? sim.sumSarsa / sim.sampleCount : st.yExp;
    const isV2Q = focus === "v2q";
    const isQ = focus === "qlearn";
    const isSarsaStep = focus === "sarsa";
    const isFree = focus === "free";

    /* ---------- 左栏标题与引导提示 (x: 48..784) ---------- */
    S.richText(g, {
      x: 52, y: 150, w: 460, h: 30,
      text: "单步状态-动作回传树（$R_{t+1} = -1.0$）",
      fontSize: 18, weight: 800, color: P.navy
    });

    const leftHintText = isV2Q
      ? "步骤 ① 无需转移概率：为每个后继动作直接维护 $Q(S_{t+1}, a')$"
      : isQ
        ? "步骤 ② 离策略取最大：只取最优分支 $\\max_{a'} Q(S_{t+1}, a')$，忽略悬崖"
        : isSarsaStep
          ? "步骤 ③ 探索风险计入目标：$\\frac{\\varepsilon}{4}$ 概率踏入悬崖下拉目标值"
          : "点击叶节点 $\\pm$ 修改 $Q(S_{t+1}, a')$ · 点击卡片抽样 $A_{t+1}$";

    if (isFree) {
      drawMathPill(g, S, {
        x: 52, y: 194, w: 448, h: 26,
        text: leftHintText, color: P.brand, bg: P.pale, fontSize: 12.6
      });
    } else {
      S.richText(g, {
        x: 52, y: 182, w: 720, h: 24,
        text: leftHintText, fontSize: 13.4, weight: 600, color: isQ ? P.brand : isSarsaStep ? P.teal : P.navy
      });
    }

    /* ---------- 左栏：交互式单步回传树 ---------- */
    const rootX = 418, rootY = 244;
    const midX = 418, midY = 340;
    const leafXs = [138, 324, 510, 696];
    const leafTopY = 442;
    const leafW = 168, leafH = 164;

    // 根节点 (S_t, A_t)
    const rootHit = hKey === "root";
    g.appendChild(S.el("rect", {
      x: rootX - 96, y: rootY - 25, width: 192, height: 50, rx: 12,
      fill: rootHit ? P.pale : P.white, stroke: P.brand, "stroke-width": rootHit ? 3 : 2.2,
      filter: "url(#rlm-shadow)"
    }));
    S.tex(g, {
      x: rootX - 90, y: rootY - 22, w: 180, h: 44,
      tex: "(S_t, A_t)", fontSize: 20, color: P.navy
    });

    // 转移边 (S_t, A_t) -> S_{t+1}
    const rHit = hKey === "r";
    g.appendChild(S.el("line", {
      x1: rootX, y1: rootY + 25, x2: midX, y2: midY - 31,
      stroke: rHit ? P.gold : P.slate, "stroke-width": rHit ? 3.4 : 2.3,
      "marker-end": rHit ? "url(#arr-gold)" : "url(#arr-ink)"
    }));
    // 奖励徽章
    drawMathPill(g, S, {
      x: rootX + 20, y: (rootY + midY) / 2, w: 138, h: 28,
      text: "$R_{t+1} = -1.0$",
      color: rHit ? P.gold : P.slate, bg: rHit ? P.goldPale : "#F8FAFC", fontSize: 13.5
    });

    // 中继状态节点 S_{t+1}
    g.appendChild(S.el("circle", {
      cx: midX, cy: midY, r: 29, fill: P.white, stroke: P.navy, "stroke-width": 2.4,
      filter: "url(#rlm-shadow)"
    }));
    S.tex(g, {
      x: midX - 28, y: midY - 19, w: 56, h: 38,
      tex: "S_{t+1}", fontSize: 18, color: P.navy
    });

    // 4 个后继动作分支 + 交互式叶节点卡片
    const branchAlpha = isV2Q ? S.easeOut(S.clamp((ctx.stepT || 0.8) * 1.45, 0.15, 1)) : 1;

    B1_ACTIONS.forEach((act, i) => {
      const lx = leafXs[i];
      const qv = sim.qVals[i];
      const prob = st.probs[i];
      const isGreedy = i === st.bestIdx;
      const isCliff = qv <= -4.0;
      const isSampled = i === sim.sampledIdx;

      // 根据步骤焦点或悬停决定线条高亮状态
      let lineCol = "#94A3B8";
      let lineW = 1.7;
      let dashed = false;
      let cardOp = branchAlpha;

      if (hKey === "maxq" || isQ) {
        if (isGreedy) {
          lineCol = P.brand; lineW = 3.4; dashed = false;
        } else {
          lineCol = "#CBD5E1"; lineW = 1.4; dashed = true; cardOp = 0.48;
        }
      } else if (hKey === "expq") {
        lineCol = isCliff ? P.red : isGreedy ? P.gold : P.goldLight;
        lineW = 1.5 + prob * 3.2;
      } else if (hKey === "sampleq") {
        if (isSampled) {
          lineCol = isCliff ? P.red : P.teal; lineW = 3.5;
        } else {
          lineCol = "#CBD5E1"; lineW = 1.4; dashed = true; cardOp = 0.55;
        }
      } else if (isSarsaStep || isFree) {
        if (isSampled) {
          lineCol = isCliff ? P.red : P.teal; lineW = 3.3;
        } else if (isGreedy) {
          lineCol = P.brand; lineW = 2.4;
        } else if (isCliff) {
          lineCol = P.redLight; lineW = 2.0; dashed = true;
        } else {
          lineCol = "#94A3B8"; lineW = 1.6;
        }
      } else {
        lineCol = isGreedy ? P.brand : isCliff ? P.red : P.slate;
        lineW = isGreedy ? 2.6 : 1.9;
      }

      // 柔和二次贝塞尔分支线
      const sx0 = midX + (i - 1.5) * 14;
      const sy0 = midY + 26;
      const ctrlX = S.lerp(sx0, lx, 0.52);
      const ctrlY = sy0 + 36;
      const ex = lx;
      const ey = leafTopY - 5;
      const pathD = `M ${sx0.toFixed(1)} ${sy0.toFixed(1)} Q ${ctrlX.toFixed(1)} ${ctrlY.toFixed(1)} ${ex.toFixed(1)} ${ey.toFixed(1)}`;
      const markerId = lineCol === P.brand ? "arr-brand"
        : lineCol === P.teal ? "arr-teal"
        : lineCol === P.gold || lineCol === P.goldLight ? "arr-gold"
        : lineCol === P.red || lineCol === P.redLight ? "arr-red"
        : "arr-muted";

      g.appendChild(S.el("path", {
        d: pathD, fill: "none", stroke: lineCol, "stroke-width": lineW,
        "stroke-dasharray": dashed ? "6 4" : undefined,
        "marker-end": `url(#${markerId})`, opacity: cardOp
      }));

      // 沿着高亮分支柔和回传的引导光点（从叶节点回流至 S_{t+1}，展示自举方向）
      const showParticle = (isQ && isGreedy) || ((isSarsaStep || isFree) && isSampled);
      if (showParticle && !ctx.isThumbnail) {
        const u = 1 - S.easeInOut(sim.pulseProg);
        const px = (1 - u) * (1 - u) * sx0 + 2 * (1 - u) * u * ctrlX + u * u * ex;
        const py = (1 - u) * (1 - u) * sy0 + 2 * (1 - u) * u * ctrlY + u * u * ey;
        g.appendChild(S.el("circle", {
          cx: px, cy: py, r: 6.5, fill: lineCol, stroke: P.white, "stroke-width": 2
        }));
      }

      // 分支权重标签（避免和卡片重叠，放在弧线中上段外侧）
      const ltx = 0.25 * sx0 + 0.5 * ctrlX + 0.25 * ex + (i === 0 ? -24 : i === 3 ? 24 : 0);
      const lty = 0.25 * sy0 + 0.5 * ctrlY + 0.25 * ey - 6;
      const probLabel = (isQ || hKey === "maxq")
        ? (isGreedy ? "$\\max$" : "$0$")
        : `$${prob.toFixed(2)}$`;
      S.mathLabel(g, {
        x: ltx, y: lty, tex: probLabel.replace(/^\$|\$$/g, ""),
        size: 12.8, color: lineCol === "#CBD5E1" ? P.subtle : lineCol,
        bg: P.white, border: lineCol === "#CBD5E1" ? "#E2E8F0" : lineCol, w: 54, h: 22, rx: 11, opacity: cardOp
      });

      // 叶节点卡片容器
      const cardX = lx - leafW / 2;
      const cardY = leafTopY;
      const cardBorder = isSampled && !isQ && !isV2Q
        ? (isCliff ? P.red : P.teal)
        : isGreedy ? P.brand
        : isCliff ? "#FCA5A5" : "#CBD5E1";
      const cardBg = isCliff && (isSampled && sim.cliffHitFlash > 0.1)
        ? "#FEE2E2"
        : isCliff ? P.redPale
        : isGreedy ? P.pale
        : P.white;

      const cardG = S.el("g", { opacity: cardOp });
      cardG.appendChild(S.el("rect", {
        x: cardX, y: cardY, width: leafW, height: leafH, rx: 11,
        fill: cardBg, stroke: cardBorder,
        "stroke-width": (isSampled && !isQ && !isV2Q) || (isQ && isGreedy) ? 2.6 : 1.4
      }));

      // 顶部点击区：点击卡片上部即可指定抽样此动作 A_{t+1}
      const topClickG = S.el("g");
      topClickG.appendChild(S.el("rect", {
        x: cardX + 2, y: cardY + 2, width: leafW - 4, height: 118, rx: 9,
        fill: "transparent"
      }));

      // 动作符号圆徽章 + 角色标签
      const badgeCol = isCliff ? P.red : isGreedy ? P.brand : P.slate;
      topClickG.appendChild(S.el("circle", {
        cx: cardX + 24, cy: cardY + 24, r: 14,
        fill: isCliff ? "#FEE2E2" : isGreedy ? "#DBEAFE" : "#F1F5F9",
        stroke: badgeCol, "stroke-width": 1.4
      }));
      S.tex(topClickG, {
        x: cardX + 10, y: cardY + 10, w: 28, h: 28,
        tex: act.tex, fontSize: 15, color: badgeCol
      });

      const tagTxt = isCliff ? "悬崖" : isGreedy ? "当前最优" : act.role;
      S.richText(topClickG, {
        x: cardX + 44, y: cardY + 13, w: 116, h: 24,
        text: tagTxt, fontSize: 13, weight: 700, color: badgeCol, align: "left"
      });

      // 中部大号 KaTeX 状态-动作价值 Q(S_{t+1}, a')
      S.tex(topClickG, {
        x: cardX + 6, y: cardY + 46, w: leafW - 12, h: 36,
        tex: `Q = ${fmtSigned(qv, 1)}`,
        fontSize: 20, color: isCliff ? P.red : P.navy
      });

      // ε-贪心概率条
      S.richText(topClickG, {
        x: cardX + 12, y: cardY + 86, w: leafW - 24, h: 20,
        text: `$\\pi_\\varepsilon = ${prob.toFixed(3)}$`,
        fontSize: 12.2, weight: 600, color: P.muted, align: "center"
      });
      topClickG.appendChild(S.el("rect", {
        x: cardX + 16, y: cardY + 110, width: leafW - 32, height: 7, rx: 3.5, fill: "#E2E8F0"
      }));
      topClickG.appendChild(S.el("rect", {
        x: cardX + 16, y: cardY + 110, width: Math.max(3, (leafW - 32) * prob), height: 7, rx: 3.5,
        fill: isCliff ? P.redLight : isGreedy ? P.brand : P.tealLight
      }));

      S.clickable(topClickG, () => {
        recordB1Sample(sim, i, params, true);
        if (ctx.rerender) ctx.rerender();
      });
      cardG.appendChild(topClickG);

      // 底部 − / + 交互式调节按钮（实时编辑 Q(S_{t+1}, a')）
      const btnY = cardY + 129;
      const minusG = S.el("g");
      minusG.appendChild(S.el("rect", {
        x: cardX + 16, y: btnY, width: 58, height: 26, rx: 6,
        fill: P.white, stroke: "#CBD5E1", "stroke-width": 1.2
      }));
      S.tex(minusG, { x: cardX + 16, y: btnY, w: 58, h: 26, tex: "-", fontSize: 16, color: P.slate });
      S.clickable(minusG, () => {
        sim.qVals[i] = clampVal(Number((sim.qVals[i] - act.stepEdit).toFixed(1)), -16.0, 4.0);
        resetBeat1Samples(sim);
        recordB1Sample(sim, sim.sampledIdx, params, false);
        if (ctx.rerender) ctx.rerender();
      });

      const plusG = S.el("g");
      plusG.appendChild(S.el("rect", {
        x: cardX + leafW - 74, y: btnY, width: 58, height: 26, rx: 6,
        fill: P.white, stroke: "#CBD5E1", "stroke-width": 1.2
      }));
      S.tex(plusG, { x: cardX + leafW - 74, y: btnY, w: 58, h: 26, tex: "+", fontSize: 16, color: P.slate });
      S.clickable(plusG, () => {
        sim.qVals[i] = clampVal(Number((sim.qVals[i] + act.stepEdit).toFixed(1)), -16.0, 4.0);
        resetBeat1Samples(sim);
        recordB1Sample(sim, sim.sampledIdx, params, false);
        if (ctx.rerender) ctx.rerender();
      });

      cardG.appendChild(minusG);
      cardG.appendChild(plusG);

      // 当前 SARSA 抽样角标（置于卡片正下方空白带，避免遮挡上方入边箭头）
      if (isSampled && !isQ && !isV2Q) {
        drawMathPill(cardG, S, {
          x: lx, y: cardY + leafH + 14, w: 112, h: 22,
          text: "本次抽样 $A_{t+1}$",
          color: isCliff ? P.red : P.teal, bg: isCliff ? P.redPale : P.tealPale,
          fontSize: 11.4, anchor: "middle"
        });
      }
      g.appendChild(cardG);
    });

    /* ---------- 左下方对比说明条 (y: 638..750) ---------- */
    const botBoxX = 54, botBoxY = 638, botBoxW = 726, botBoxH = 112;
    g.appendChild(S.el("rect", {
      x: botBoxX, y: botBoxY, width: botBoxW, height: botBoxH, rx: 11,
      fill: isV2Q ? P.pale : "#F8FAFC", stroke: isV2Q ? P.brand : "#E2E8F0", "stroke-width": isV2Q ? 1.7 : 1.2
    }));

    if (isV2Q) {
      S.richText(g, {
        x: botBoxX + 18, y: botBoxY + 12, w: botBoxW - 36, h: 28,
        text: "为何无模型控制必须从 $V(s)$ 转向状态-动作价值 $Q(s, a)$",
        fontSize: 15.5, weight: 800, color: P.brand
      });
      S.richText(g, {
        x: botBoxX + 18, y: botBoxY + 44, w: botBoxW - 36, h: 62,
        text: "仅有 $V(s)$ 时，选动作须算一步前瞻 $\\arg\\max_a \\sum_{s',r} p(s',r\\mid s,a)[r+\\gamma V(s')]$，缺少环境转移概率 $p$ 便无法计算；直接维护 $Q(S_{t+1},a')$ 后，直接比较四张卡片数值即可无模型决策。",
        fontSize: 14, weight: 500, color: P.ink, lineHeight: 1.48
      });
    } else {
      const cliffDelta = st.yQ - st.yExp;
      S.richText(g, {
        x: botBoxX + 18, y: botBoxY + 12, w: botBoxW - 36, h: 28,
        text: `探索风险定量拆分（$\\varepsilon = ${eps.toFixed(2)}$，$\\gamma = ${gamma.toFixed(2)}$）`,
        fontSize: 15, weight: 800, color: P.navy
      });
      S.richText(g, {
        x: botBoxX + 18, y: botBoxY + 44, w: botBoxW - 36, h: 62,
        text: `单次向下误触悬崖概率为 $\\frac{\\varepsilon}{4} = ${(eps / 4).toFixed(3)}$，仅这一条分支就使期望目标下沉 $\\gamma \\cdot \\frac{\\varepsilon}{4} Q(S_{t+1},\\downarrow) = ${st.cliffPull.toFixed(3)}$；因此离策略与同策略目标差高达 $Y_Q - Y_{\\mathrm{Exp}} = ${fmtSigned(cliffDelta, 3)}$。`,
        fontSize: 14, weight: 500, color: P.ink, lineHeight: 1.48
      });
    }

    /* ---------- 中央留白细分隔线 ---------- */
    g.appendChild(S.el("line", {
      x1: 804, y1: 158, x2: 804, y2: 752, stroke: "#E2E8F0", "stroke-width": 1.3
    }));

    /* ---------- 右栏：三种单步自举目标实时数值对比 (x: 828..1552) ---------- */
    S.richText(g, {
      x: 830, y: 150, w: 500, h: 30,
      text: "三种单步自举目标实时对照",
      fontSize: 18, weight: 800, color: P.navy
    });
    drawMathPill(g, S, {
      x: 1550, y: 165, w: 222, h: 26,
      text: `$\\varepsilon = ${eps.toFixed(2)}$ · $\\gamma = ${gamma.toFixed(2)}$`,
      color: P.slate, bg: "#F8FAFC", fontSize: 13, anchor: "end"
    });

    // 数值映射到公共数轴区间 [-12, +3]
    const numMin = -12.0, numMax = 3.0;
    const toBarFrac = v => clampVal((v - numMin) / (numMax - numMin), 0.02, 0.98);
    const zeroFrac = toBarFrac(0);

    const targets = [
      {
        id: "q",
        hover: "maxq",
        name: "Q-learning（离策略取最大）",
        badge: "忽略探索风险",
        accent: P.brand,
        pale: P.pale,
        active: isQ || hKey === "maxq",
        dim: isSarsaStep && !hKey,
        formula: `Y_Q = R_{t+1} + \\gamma \\max_{a'} Q(S_{t+1}, a') = ${st.yQ.toFixed(3)}`,
        val: st.yQ,
        note: `恒取最优值 ${fmtSigned(st.maxQ, 1)}，无论 $\\varepsilon$ 多大均不受悬崖分支牵引`
      },
      {
        id: "exp",
        hover: "expq",
        name: "期望 SARSA（精确条件期望）",
        badge: "零动作方差",
        accent: P.gold,
        pale: P.goldPale,
        active: isSarsaStep || hKey === "expq",
        dim: isQ && !hKey,
        formula: `Y_{\\mathrm{Exp}} = R_{t+1} + \\gamma \\sum_{a'} \\pi_\\varepsilon(a'\\mid S_{t+1}) Q(S_{t+1}, a') = ${st.yExp.toFixed(3)}`,
        val: st.yExp,
        note: `按四动作权重精确加权，后继期望 $${st.expQ.toFixed(3)}$ 平滑纳入悬崖风险`
      },
      {
        id: "sarsa",
        hover: "sampleq",
        name: "SARSA（单次随机抽样）",
        badge: sim.qVals[sim.sampledIdx] <= -4 ? "命中悬崖骤降" : "均值趋近 $Y_{\\mathrm{Exp}}$",
        accent: sim.qVals[sim.sampledIdx] <= -4 ? P.red : P.teal,
        pale: sim.qVals[sim.sampledIdx] <= -4 ? P.redPale : P.tealPale,
        active: isSarsaStep || hKey === "sampleq",
        dim: isQ && !hKey,
        formula: `Y_{\\mathrm{SARSA}} = R_{t+1} + \\gamma Q(S_{t+1}, ${B1_ACTIONS[sim.sampledIdx].tex}) = ${ySarsaCur.toFixed(3)}`,
        val: ySarsaCur,
        note: `已抽样 $${sim.sampleCount}$ 次，样本均值 $\\bar{Y}_{\\mathrm{SARSA}} = ${ySarsaMean.toFixed(3)}$（理论期望 $${st.yExp.toFixed(3)}$）`
      }
    ];

    targets.forEach((tg, idx) => {
      const cy = 198 + idx * 140;
      const ch = 126;
      const cx = 830, cw = 722;
      const op = tg.dim ? 0.56 : 1;

      const cg = S.el("g", { opacity: op });
      if (tg.active && !ctx.isThumbnail) {
        drawFocusHalo(cg, S, { x: cx - 4, y: cy - 4, w: cw + 8, h: ch + 8, color: tg.accent, rx: 14, t: tNow });
      }
      cg.appendChild(S.el("rect", {
        x: cx, y: cy, width: cw, height: ch, rx: 11,
        fill: tg.active ? tg.pale : P.white,
        stroke: tg.active ? tg.accent : "#CBD5E1",
        "stroke-width": tg.active ? 2.2 : 1.3
      }));
      cg.appendChild(S.el("rect", {
        x: cx, y: cy, width: 7, height: ch, rx: 3.5, fill: tg.accent
      }));

      // 标题与状态胶囊
      S.richText(cg, {
        x: cx + 20, y: cy + 10, w: 380, h: 26,
        text: tg.name, fontSize: 15.5, weight: 800, color: tg.accent
      });
      drawMathPill(cg, S, {
        x: cx + cw - 16, y: cy + 22, w: 158, h: 24,
        text: tg.badge, color: tg.accent, bg: P.white, fontSize: 12, anchor: "end"
      });

      // 精确 KaTeX 代入式
      S.tex(cg, {
        x: cx + 18, y: cy + 38, w: cw - 36, h: 38,
        tex: tg.formula, fontSize: 16.5, color: P.navy, align: "left"
      });

      // 内部水平进度标尺（直观对齐零点与悬崖负向深度）
      const bx = cx + 22, bw = cw - 44, by = cy + 82;
      cg.appendChild(S.el("rect", { x: bx, y: by, width: bw, height: 10, rx: 5, fill: "#E2E8F0" }));
      const zPx = bx + bw * zeroFrac;
      const vPx = bx + bw * toBarFrac(tg.val);
      cg.appendChild(S.el("rect", {
        x: Math.min(zPx, vPx), y: by, width: Math.max(4, Math.abs(vPx - zPx)), height: 10, rx: 5,
        fill: tg.accent
      }));
      cg.appendChild(S.el("line", {
        x1: zPx, y1: by - 4, x2: zPx, y2: by + 14, stroke: P.slate, "stroke-width": 1.6
      }));
      cg.appendChild(S.el("circle", {
        cx: vPx, cy: by + 5, r: 6.5, fill: tg.accent, stroke: P.white, "stroke-width": 2
      }));

      // 底部精炼解释
      S.richText(cg, {
        x: cx + 20, y: cy + 98, w: cw - 40, h: 24,
        text: tg.note, fontSize: 12.8, weight: 600, color: P.muted
      });

      S.hoverable(cg, tg.hover, ctx);
      g.appendChild(cg);
    });

    /* ---------- 右下方：三目标同轴对照与 SARSA 样本散布 (y: 622..748) ---------- */
    const axBoxX = 830, axBoxY = 622, axBoxW = 722, axBoxH = 126;
    g.appendChild(S.el("rect", {
      x: axBoxX, y: axBoxY, width: axBoxW, height: axBoxH, rx: 11,
      fill: "#F8FAFC", stroke: "#E2E8F0", "stroke-width": 1.2
    }));
    S.richText(g, {
      x: axBoxX + 18, y: axBoxY + 10, w: 686, h: 24,
      text: "公共数轴对照：蓝菱形 $Y_Q$ · 金竖线 $Y_{\\mathrm{Exp}}$ · 青圆点最近 SARSA 抽样与均值 $\\bar{Y}_{\\mathrm{SARSA}}$",
      fontSize: 13, weight: 700, color: P.navy
    });

    const lineX1 = axBoxX + 34, lineX2 = axBoxX + axBoxW - 34;
    const lineY = axBoxY + 74;
    const mapX = v => S.lerp(lineX1, lineX2, toBarFrac(v));

    g.appendChild(S.el("line", {
      x1: lineX1, y1: lineY, x2: lineX2, y2: lineY, stroke: P.slate, "stroke-width": 1.8
    }));
    [-12, -9, -6, -3, 0, 3].forEach(tk => {
      const tx = mapX(tk);
      g.appendChild(S.el("line", { x1: tx, y1: lineY - 5, x2: tx, y2: lineY + 5, stroke: P.slate, "stroke-width": 1.3 }));
      S.mathLabel(g, { x: tx, y: lineY + 20, tex: String(tk), size: 12.5, color: P.subtle, w: 36, h: 20 });
    });

    // 悬崖拖曳区间着色条 (Y_Exp 到 Y_Q)
    const xExp = mapX(st.yExp), xQ = mapX(st.yQ);
    if (Math.abs(xQ - xExp) > 2) {
      g.appendChild(S.el("rect", {
        x: Math.min(xExp, xQ), y: lineY - 5, width: Math.abs(xQ - xExp), height: 10, rx: 4,
        fill: P.goldLight, "fill-opacity": 0.30
      }));
    }

    // 最近 SARSA 抽样散点
    sim.recentSamples.forEach((sm, idx) => {
      const sx = mapX(sm.y);
      const jitter = ((idx % 5) - 2) * 3.4;
      const isCliffDot = sm.y <= -4.5;
      g.appendChild(S.el("circle", {
        cx: sx, cy: lineY - 14 + jitter, r: isCliffDot ? 4.8 : 3.6,
        fill: isCliffDot ? P.red : P.tealLight, "fill-opacity": 0.72
      }));
    });

    // 期望 SARSA 金色竖线标记
    g.appendChild(S.el("line", {
      x1: xExp, y1: lineY - 26, x2: xExp, y2: lineY + 14, stroke: P.gold, "stroke-width": 3
    }));
    S.mathLabel(g, {
      x: clampVal(xExp - 34, lineX1 + 24, lineX2 - 64), y: lineY - 30,
      tex: "Y_{\\mathrm{Exp}}", size: 12.5, color: P.gold, w: 60, h: 22
    });

    // Q-learning 蓝色菱形标记
    g.appendChild(S.el("polygon", {
      points: `${xQ},${lineY - 11} ${xQ + 9},${lineY} ${xQ},${lineY + 11} ${xQ - 9},${lineY}`,
      fill: P.brand, stroke: P.white, "stroke-width": 1.8
    }));
    S.mathLabel(g, {
      x: clampVal(xQ + 26, lineX1 + 58, lineX2 - 14), y: lineY - 28,
      tex: "Y_Q", size: 12.5, color: P.brand, w: 42, h: 22
    });

    // SARSA 样本均值青色三角标记
    const xMean = mapX(ySarsaMean);
    g.appendChild(S.el("polygon", {
      points: `${xMean},${lineY + 6} ${xMean - 7},${lineY + 18} ${xMean + 7},${lineY + 18}`,
      fill: P.teal, stroke: P.white, "stroke-width": 1.5
    }));

    /* ---------- 底部联动交互公式栏 (S.linkedEq) ---------- */
    S.linkedEq(g, {
      x: 48, y: 768, w: 1504, h: 60, ctx, fontSize: 16.5,
      tokens: [
        { tex: "Q(S_t,A_t) \\leftarrow Q + \\alpha\\Big[", color: P.navy, w: 230 },
        { key: "r", tex: "R_{t+1}", color: P.gold, bg: P.goldPale, w: 68 },
        { tex: "+\\;\\gamma\\cdot\\big\\{\\;", color: P.navy, w: 64 },
        { key: "maxq", tex: "\\max_{a'} Q(S_{t+1},a')\\;\\text{(Q-learning)}", color: P.brand, bg: P.pale, w: 274 },
        { tex: "\\;\\Big|\\;", color: P.subtle, w: 26 },
        { key: "expq", tex: "\\sum_{a'} \\pi_\\varepsilon Q(S_{t+1},a')\\;\\text{(期望 SARSA)}", color: P.gold, bg: P.goldPale, w: 300 },
        { tex: "\\;\\Big|\\;", color: P.subtle, w: 26 },
        { key: "sampleq", tex: "Q(S_{t+1},A_{t+1})\\;\\text{(SARSA)}", color: P.teal, bg: P.tealPale, w: 236 },
        { tex: "\\big\\} - Q(S_t,A_t)\\Big]", color: P.navy, w: 192 }
      ]
    });
  }

  /* ==========================================================================
     BEAT 2 SIMULATION: 4x12 悬崖行走实时同屏仿真（SARSA vs Q-learning）
     ========================================================================== */
  const CW_ROWS = 4;
  const CW_COLS = 12;
  const CW_DR = [-1, 0, 1, 0];
  const CW_DC = [0, 1, 0, -1];
  const CW_TEX = ["\\uparrow", "\\rightarrow", "\\downarrow", "\\leftarrow"];
  const CW_SEEDS = 6; // seed 0 为网格实景智能体，其余 5 颗种子同步统计稳定平滑曲线

  function cwEnvStep(r, c, a) {
    const nr = clampVal(r + CW_DR[a], 0, CW_ROWS - 1);
    const nc = clampVal(c + CW_DC[a], 0, CW_COLS - 1);
    if (nr === 3 && nc >= 1 && nc <= 10) {
      return { r: 3, c: 0, rew: -100, done: false, fell: true, cliffCell: [nr, nc] };
    }
    if (nr === 3 && nc === 11) {
      return { r: 3, c: 11, rew: -1, done: true, fell: false, cliffCell: null };
    }
    return { r: nr, c: nc, rew: -1, done: false, fell: false, cliffCell: null };
  }

  function cwPickAction(qArr, eps, rng) {
    if (eps > 0 && rng() < eps) {
      return Math.floor(rng() * 4);
    }
    let best = 0;
    let maxV = qArr[0];
    for (let a = 1; a < 4; a++) {
      if (qArr[a] > maxV + 1e-12) {
        maxV = qArr[a];
        best = a;
      }
    }
    return best;
  }

  function cwMakeTable() {
    return Array.from({ length: CW_ROWS * CW_COLS }, () => [0, 0, 0, 0]);
  }

  function cwGreedyPath(Q) {
    const path = [[3, 0]];
    const seen = new Set(["3,0"]);
    let r = 3, c = 0;
    for (let s = 0; s < 30; s++) {
      if (r === 3 && c === 11) break;
      const qArr = Q[r * CW_COLS + c];
      let best = 0;
      for (let a = 1; a < 4; a++) {
        if (qArr[a] > qArr[best] + 1e-12) best = a;
      }
      const nxt = cwEnvStep(r, c, best);
      if (nxt.fell) break;
      r = nxt.r;
      c = nxt.c;
      const key = r + "," + c;
      if (seen.has(key)) break;
      seen.add(key);
      path.push([r, c]);
    }
    return path;
  }

  function cwInitLiveAgent(rng, Q, eps) {
    const a0 = cwPickAction(Q[3 * CW_COLS + 0], eps, rng);
    return {
      r: 3, c: 0, prevR: 3, prevC: 0, act: a0,
      interp: 1.0,
      trail: [[3, 0]],
      fallFlash: 0,
      fallCell: null,
      epRet: 0,
      epSteps: 0,
      epFalls: 0
    };
  }

  function createBeat2Sim(params, preEpisodes) {
    const sim = {
      episode: 0,
      // 6 组并行真实 SARSA & Q-learning 表
      Qs: Array.from({ length: CW_SEEDS }, cwMakeTable),
      Qq: Array.from({ length: CW_SEEDS }, cwMakeTable),
      rngS: Array.from({ length: CW_SEEDS }, (_, i) => makeRng(6101 + i * 97)),
      rngQ: Array.from({ length: CW_SEEDS }, (_, i) => makeRng(6203 + i * 97)),
      // 滑动访问密度（指数衰减保持反映当前策略路线）
      visitS: new Float64Array(CW_ROWS * CW_COLS),
      visitQ: new Float64Array(CW_ROWS * CW_COLS),
      rowCountsS: [0, 0, 0, 0],
      rowCountsQ: [0, 0, 0, 0],
      // 回合原始回报与平滑曲线点
      rawS: [],
      rawQ: [],
      fallsS: [],
      fallsQ: [],
      curveS: [],
      curveQ: [],
      // 网格上可见的实时双智能体（共享 seed 0 表，缓步前行）
      liveS: null,
      liveQ: null,
      liveRngS: makeRng(6811),
      liveRngQ: makeRng(6917),
      stepClock: 0,
      bgEpAccum: 0
    };
    sim.liveS = cwInitLiveAgent(sim.liveRngS, sim.Qs[0], params.eps);
    sim.liveQ = cwInitLiveAgent(sim.liveRngQ, sim.Qq[0], params.eps);

    const nInit = preEpisodes !== undefined ? preEpisodes : 220;
    if (nInit > 0) {
      runBeat2Episodes(sim, nInit, params);
      // 推进几步让缩略图里双智能体已经在各自路线上行走
      for (let k = 0; k < 7; k++) advanceBeat2LiveOneStep(sim, params);
    }
    return sim;
  }

  function cwRunOneTrainingEpisode(Q, rng, eps, alpha, isSarsa, visitArr, rowArr) {
    let r = 3, c = 0;
    let a = cwPickAction(Q[r * CW_COLS + c], eps, rng);
    let epRet = 0;
    let falls = 0;
    for (let step = 0; step < 180; step++) {
      if (visitArr) visitArr[r * CW_COLS + c] += 1;
      if (rowArr) rowArr[r] += 1;
      const nxt = cwEnvStep(r, c, a);
      epRet += nxt.rew;
      if (nxt.fell) {
        falls += 1;
        if (rowArr) rowArr[3] += 1;
      }
      const idx = r * CW_COLS + c;
      const nIdx = nxt.r * CW_COLS + nxt.c;
      const nextA = cwPickAction(Q[nIdx], eps, rng);
      let boot = 0;
      if (!nxt.done) {
        if (isSarsa) {
          boot = Q[nIdx][nextA];
        } else {
          boot = Math.max(Q[nIdx][0], Q[nIdx][1], Q[nIdx][2], Q[nIdx][3]);
        }
      }
      Q[idx][a] += alpha * (nxt.rew + boot - Q[idx][a]);
      r = nxt.r;
      c = nxt.c;
      a = isSarsa ? nextA : cwPickAction(Q[nIdx], eps, rng);
      if (nxt.done) break;
    }
    return { ret: epRet, falls };
  }

  function runBeat2Episodes(sim, count, params) {
    const eps = params.eps;
    const alpha = params.alpha;
    for (let k = 0; k < count; k++) {
      // 温和衰减访问热图使之动态跟踪当前收敛路线
      for (let i = 0; i < CW_ROWS * CW_COLS; i++) {
        sim.visitS[i] *= 0.985;
        sim.visitQ[i] *= 0.985;
      }
      for (let r = 0; r < 4; r++) {
        sim.rowCountsS[r] *= 0.985;
        sim.rowCountsQ[r] *= 0.985;
      }
      let sumRS = 0, sumRQ = 0, sumFS = 0, sumFQ = 0;
      for (let sd = 0; sd < CW_SEEDS; sd++) {
        const resS = cwRunOneTrainingEpisode(sim.Qs[sd], sim.rngS[sd], eps, alpha, true, sim.visitS, sim.rowCountsS);
        const resQ = cwRunOneTrainingEpisode(sim.Qq[sd], sim.rngQ[sd], eps, alpha, false, sim.visitQ, sim.rowCountsQ);
        sumRS += resS.ret;
        sumRQ += resQ.ret;
        sumFS += resS.falls;
        sumFQ += resQ.falls;
      }
      sim.episode += 1;
      const avgRS = sumRS / CW_SEEDS;
      const avgRQ = sumRQ / CW_SEEDS;
      sim.rawS.push(avgRS);
      sim.rawQ.push(avgRQ);
      sim.fallsS.push(sumFS / CW_SEEDS);
      sim.fallsQ.push(sumFQ / CW_SEEDS);
      if (sim.rawS.length > 600) {
        sim.rawS.shift();
        sim.rawQ.shift();
        sim.fallsS.shift();
        sim.fallsQ.shift();
      }
      // 15 回合因果滑动均值
      const win = Math.min(15, sim.rawS.length);
      let ms = 0, mq = 0;
      for (let j = sim.rawS.length - win; j < sim.rawS.length; j++) {
        ms += sim.rawS[j];
        mq += sim.rawQ[j];
      }
      sim.curveS.push([sim.episode, Math.max(-130, ms / win)]);
      sim.curveQ.push([sim.episode, Math.max(-130, mq / win)]);
      if (sim.curveS.length > 360) {
        // 抽稀保留全段轮廓
        const thin = arr => {
          const out = [arr[0]];
          for (let i = 1; i < arr.length - 1; i += 2) out.push(arr[i]);
          out.push(arr[arr.length - 1]);
          return out;
        };
        sim.curveS = thin(sim.curveS);
        sim.curveQ = thin(sim.curveQ);
      }
    }
  }

  function advanceLiveSingle(ag, Q, rng, eps, alpha, isSarsa, forceFallAtCol) {
    if (ag.r === 3 && ag.c === 11) {
      ag.r = 3; ag.c = 0; ag.prevR = 3; ag.prevC = 0;
      ag.act = cwPickAction(Q[3 * CW_COLS + 0], eps, rng);
      ag.trail = [[3, 0]];
      ag.epRet = 0; ag.epSteps = 0; ag.epFalls = 0;
      ag.interp = 0;
      return;
    }
    const idx = ag.r * CW_COLS + ag.c;
    let a = isSarsa ? ag.act : cwPickAction(Q[idx], eps, rng);
    // 若特定引导步骤希望清晰演示贴崖随机探索失足（仅当 ε > 0 且位于悬崖正上方）
    if (forceFallAtCol && ag.r === 2 && ag.c === forceFallAtCol && eps > 0.02) {
      a = 2; // 模拟 ε/4 向下探索落入悬崖
    }
    const nxt = cwEnvStep(ag.r, ag.c, a);
    const nIdx = nxt.r * CW_COLS + nxt.c;
    const nextA = cwPickAction(Q[nIdx], eps, rng);
    const boot = nxt.done ? 0 : (isSarsa ? Q[nIdx][nextA] : Math.max(Q[nIdx][0], Q[nIdx][1], Q[nIdx][2], Q[nIdx][3]));
    Q[idx][a] += alpha * (nxt.rew + boot - Q[idx][a]);

    ag.prevR = ag.r;
    ag.prevC = ag.c;
    ag.r = nxt.r;
    ag.c = nxt.c;
    ag.act = nextA;
    ag.interp = 0;
    ag.epRet += nxt.rew;
    ag.epSteps += 1;
    if (nxt.fell) {
      ag.epFalls += 1;
      ag.fallFlash = 1.0;
      ag.fallCell = nxt.cliffCell;
      ag.trail = [[3, 0]];
    } else {
      ag.trail.push([ag.r, ag.c]);
      if (ag.trail.length > 22) ag.trail.shift();
    }
    if (ag.epSteps > 60) {
      ag.r = 3; ag.c = 0; ag.prevR = 3; ag.prevC = 0;
      ag.trail = [[3, 0]]; ag.epSteps = 0;
    }
  }

  function advanceBeat2LiveOneStep(sim, params, forceQFallCol) {
    advanceLiveSingle(sim.liveS, sim.Qs[0], sim.liveRngS, params.eps, params.alpha, true, null);
    advanceLiveSingle(sim.liveQ, sim.Qq[0], sim.liveRngQ, params.eps, params.alpha, false, forceQFallCol || null);
  }

  function stepBeat2Sim(sim, dt, params, stepCtx) {
    const safeDt = Math.min(0.05, Math.max(0.001, dt));
    const focus = (stepCtx && stepCtx.stepFocus) || "free";
    sim.liveS.fallFlash = Math.max(0, sim.liveS.fallFlash - safeDt * 0.68);
    sim.liveQ.fallFlash = Math.max(0, sim.liveQ.fallFlash - safeDt * 0.68);

    // 沉静稳健的网格行走节奏（约 0.58 秒移动一格，清晰可辨）
    const moveRate = 1.72;
    sim.liveS.interp = Math.min(1, sim.liveS.interp + safeDt * moveRate);
    sim.liveQ.interp = Math.min(1, sim.liveQ.interp + safeDt * moveRate);
    sim.stepClock += safeDt;

    if (sim.stepClock >= 0.58) {
      sim.stepClock -= 0.58;
      // 第 2 步中让贴崖行走的 Q-learning 至少清晰演示一次真实的 ε 坠崖脉冲
      const forceCol = (focus === "qedge" && sim.liveQ.epFalls === 0 && sim.liveQ.c === 5) ? 5 : null;
      advanceBeat2LiveOneStep(sim, params, forceCol);
    }

    // 后台柔和递增训练回合数使学习曲线实时延伸
    const epRate = focus === "init" ? 2.4 : 3.2;
    sim.bgEpAccum += safeDt * epRate;
    if (sim.bgEpAccum >= 1) {
      const nEp = Math.floor(sim.bgEpAccum);
      sim.bgEpAccum -= nEp;
      if (sim.episode < 550) {
        runBeat2Episodes(sim, Math.min(nEp, 3), params);
      }
    }
  }

  function renderBeat2(g, _progress, params, S, ctx) {
    ctx = ctx || {};
    const P = S.P;
    const sim = ctx.sim || createBeat2Sim(params, 240);
    const focus = ctx.isThumbnail ? "free" : (ctx.stepFocus || "free");
    const tNow = ctx.time || 0;
    const eps = params.eps;
    const view = params.densityView || "both";
    const isInit = focus === "init";
    const isQEdge = focus === "qedge";
    const isSarsaSafe = focus === "sarsasafe";

    // 计算近 30 回合统计均值
    const recentMean = arr => {
      if (!arr.length) return 0;
      const n = Math.min(30, arr.length);
      let s = 0;
      for (let i = arr.length - n; i < arr.length; i++) s += arr[i];
      return s / n;
    };
    const retS = recentMean(sim.rawS);
    const retQ = recentMean(sim.rawQ);
    const fallS = recentMean(sim.fallsS);
    const fallQ = recentMean(sim.fallsQ);

    /* ---------- 顶部标题与状态提示 ---------- */
    S.richText(g, {
      x: 52, y: 150, w: 680, h: 30,
      text: "$4 \\times 12$ 悬崖行走同屏仿真（每步 $r = -1$，红崖 $r = -100$ 并复位 $\\mathrm{S}$）",
      fontSize: 17.5, weight: 800, color: P.navy
    });
    drawMathPill(g, S, {
      x: 874, y: 164, w: 176, h: 26,
      text: `已训练 $${sim.episode}$ 局`,
      color: P.brand, bg: P.pale, fontSize: 13, anchor: "end"
    });

    /* ---------- 左上：$4 \times 12$ 悬崖行走网格 (x: 56..872, y: 192..464) ---------- */
    const gx = 56, gy = 192, cs = 68;

    // 归一化访问热图最大值（排除起点 S 以免压扁路径热度）
    let maxVS = 1e-6, maxVQ = 1e-6;
    for (let r = 0; r < CW_ROWS; r++) {
      for (let c = 0; c < CW_COLS; c++) {
        if (r === 3 && c === 0) continue;
        const idx = r * CW_COLS + c;
        if (sim.visitS[idx] > maxVS) maxVS = sim.visitS[idx];
        if (sim.visitQ[idx] > maxVQ) maxVQ = sim.visitQ[idx];
      }
    }

    // 网格外框柔光
    g.appendChild(S.el("rect", {
      x: gx - 4, y: gy - 4, width: CW_COLS * cs + 8, height: CW_ROWS * cs + 8, rx: 10,
      fill: P.white, stroke: "#CBD5E1", "stroke-width": 1.4
    }));

    for (let r = 0; r < CW_ROWS; r++) {
      for (let c = 0; c < CW_COLS; c++) {
        const cx = gx + c * cs;
        const cy = gy + r * cs;
        const idx = r * CW_COLS + c;
        const isCliff = r === 3 && c >= 1 && c <= 10;
        const isStart = r === 3 && c === 0;
        const isGoal = r === 3 && c === 11;

        let fill = P.white;
        if (isCliff) fill = P.redPale;
        else if (isStart) fill = P.pale;
        else if (isGoal) fill = P.goldPale;

        g.appendChild(S.el("rect", {
          x: cx, y: cy, width: cs, height: cs,
          fill, stroke: isCliff ? "#FCA5A5" : "#CBD5E1", "stroke-width": 1.15
        }));

        // 访问密度柔光叠加（顶部青条/色块代表 SARSA，底部蓝条/色块代表 Q-learning）
        if (!isCliff && !isStart && !isGoal) {
          const dS = clampVal(sim.visitS[idx] / maxVS, 0, 1);
          const dQ = clampVal(sim.visitQ[idx] / maxVQ, 0, 1);
          if ((view === "both" || view === "sarsa") && dS > 0.04) {
            const hRect = view === "both" ? cs * 0.48 : cs - 4;
            g.appendChild(S.el("rect", {
              x: cx + 2, y: cy + 2, width: cs - 4, height: hRect, rx: 4,
              fill: P.tealLight, "fill-opacity": (0.06 + dS * 0.34).toFixed(2)
            }));
          }
          if ((view === "both" || view === "q") && dQ > 0.04) {
            const yRect = view === "both" ? cy + cs * 0.50 : cy + 2;
            const hRect = view === "both" ? cs * 0.48 : cs - 4;
            g.appendChild(S.el("rect", {
              x: cx + 2, y: yRect, width: cs - 4, height: hRect, rx: 4,
              fill: P.brandLight, "fill-opacity": (0.06 + dQ * 0.34).toFixed(2)
            }));
          }

          // 单算法视图下叠加该格贪心方向 KaTeX 箭头
          if (view !== "both" && sim.episode >= 15) {
            const tbl = view === "sarsa" ? sim.Qs[0] : sim.Qq[0];
            const qArr = tbl[idx];
            let best = 0;
            for (let a = 1; a < 4; a++) if (qArr[a] > qArr[best] + 1e-12) best = a;
            S.tex(g, {
              x: cx + 18, y: cy + 18, w: 32, h: 32,
              tex: CW_TEX[best], fontSize: 16,
              color: view === "sarsa" ? P.teal : P.brand, opacity: 0.72
            });
          }
        }

        if (isStart) {
          S.tex(g, { x: cx + 8, y: cy + 16, w: cs - 16, h: 36, tex: "\\mathrm{S}", fontSize: 22, color: P.brand });
        } else if (isGoal) {
          S.tex(g, { x: cx + 8, y: cy + 16, w: cs - 16, h: 36, tex: "\\mathrm{G}", fontSize: 22, color: P.gold });
        } else if (isCliff) {
          // 柔和红斜纹
          g.appendChild(S.el("line", {
            x1: cx + 8, y1: cy + cs - 8, x2: cx + cs - 8, y2: cy + 8,
            stroke: "#FECACA", "stroke-width": 1.3
          }));
          S.tex(g, { x: cx + 4, y: cy + 20, w: cs - 8, h: 28, tex: "-100", fontSize: 13.5, color: P.red });
        }
      }
    }

    // 绘制两算法学得的当前贪心路线（高透明平滑折线）
    const drawLearnedRoute = (Q, color, dyOff, dashed, op) => {
      if (sim.episode < 20) return;
      const path = cwGreedyPath(Q);
      if (path.length < 4) return;
      const d = path.map((rc, idx) => {
        const px = gx + (rc[1] + 0.5) * cs;
        const py = gy + (rc[0] + 0.5) * cs + dyOff;
        return `${idx === 0 ? "M" : "L"} ${px.toFixed(1)} ${py.toFixed(1)}`;
      }).join(" ");
      g.appendChild(S.el("path", {
        d, fill: "none", stroke: color, "stroke-width": 3.4,
        "stroke-dasharray": dashed ? "8 5" : undefined,
        "stroke-linecap": "round", "stroke-linejoin": "round", opacity: op
      }));
    };

    if (view === "both" || view === "sarsa") {
      drawLearnedRoute(sim.Qs[0], P.teal, -7, false, isQEdge ? 0.28 : 0.85);
    }
    if (view === "both" || view === "q") {
      drawLearnedRoute(sim.Qq[0], P.brand, 7, true, isSarsaSafe ? 0.28 : 0.88);
    }

    // 绘制两个实时移动的智能体与坠崖复位红弧
    const drawLiveToken = (ag, color, letter, dyOff, op) => {
      const f = S.easeInOut(ag.interp);
      const ax = gx + (S.lerp(ag.prevC, ag.c, f) + 0.5) * cs;
      const ay = gy + (S.lerp(ag.prevR, ag.r, f) + 0.5) * cs + dyOff;

      // 坠崖红闪与复位弧线
      if (ag.fallFlash > 0.05 && ag.fallCell) {
        const fx = gx + (ag.fallCell[1] + 0.5) * cs;
        const fy = gy + (ag.fallCell[0] + 0.5) * cs;
        const sx = gx + 0.5 * cs;
        const sy = gy + 3.5 * cs;
        g.appendChild(S.el("circle", {
          cx: fx, cy: fy, r: 16 + (1 - ag.fallFlash) * 20,
          fill: P.redLight, "fill-opacity": (ag.fallFlash * 0.35).toFixed(2),
          stroke: P.red, "stroke-width": 2.4, opacity: ag.fallFlash
        }));
        g.appendChild(S.el("path", {
          d: `M ${fx.toFixed(1)} ${fy.toFixed(1)} Q ${((fx + sx) / 2).toFixed(1)} ${(fy + 38).toFixed(1)} ${sx.toFixed(1)} ${sy.toFixed(1)}`,
          fill: "none", stroke: P.red, "stroke-width": 2.4, "stroke-dasharray": "6 4",
          "marker-end": "url(#arr-red)", opacity: ag.fallFlash
        }));
        S.mathLabel(g, {
          x: fx, y: fy - 24, tex: "r=-100", size: 13.5, color: P.red,
          bg: P.redPale, border: P.red, w: 78, h: 24, rx: 12, opacity: ag.fallFlash
        });
      }

      const tg = S.el("g", { opacity: op });
      tg.appendChild(S.el("circle", {
        cx: ax, cy: ay, r: 18, fill: color, "fill-opacity": 0.18
      }));
      tg.appendChild(S.el("circle", {
        cx: ax, cy: ay, r: 13.5, fill: color, stroke: P.white, "stroke-width": 2.6,
        filter: "url(#rlm-shadow)"
      }));
      S.tex(tg, {
        x: ax - 13, y: ay - 13, w: 26, h: 26,
        tex: `\\mathrm{${letter}}`, fontSize: 13.5, color: P.white
      });
      g.appendChild(tg);
    };

    if (view === "both" || view === "q") {
      drawLiveToken(sim.liveQ, P.brand, "Q", 6, isSarsaSafe ? 0.35 : 1);
    }
    if (view === "both" || view === "sarsa") {
      drawLiveToken(sim.liveS, P.teal, "S", -6, isQEdge ? 0.35 : 1);
    }

    // 悬崖区底部小注
    S.richText(g, {
      x: gx + cs, y: gy + CW_ROWS * cs + 7, w: 10 * cs, h: 22,
      text: "青点 $\\mathrm{S}$：SARSA（同策略） · 蓝点 $\\mathrm{Q}$：Q-learning（离策略） · 色块深浅代表近期访问密度",
      fontSize: 12.6, weight: 600, color: P.muted, align: "center"
    });

    /* ---------- 右上：同屏实时遥测与贴崖失足解析 (x: 902..1552, y: 192..464) ---------- */
    const rx = 902, rw = 650;
    const stepFallP = eps / 4;
    const passFallP = 1 - Math.pow(1 - stepFallP, 10);

    const algoRows = [
      {
        name: "SARSA（同策略 · 安全绕行上路）",
        col: P.teal, pale: P.tealPale, active: isSarsaSafe,
        ret: retS, fall: fallS,
        sub: "自举使用实际探索动作 $A'$，悬崖边估值被拉低，主动走第 $0$ 行安全路"
      },
      {
        name: "Q-learning（离策略 · 贴崖最短路）",
        col: P.brand, pale: P.pale, active: isQEdge,
        ret: retQ, fall: fallQ,
        sub: "自举取 $\\max_{a'}$ 假定未来零探索，锁定贴崖 $13$ 步最优路却频遭坠崖罚分"
      }
    ];

    algoRows.forEach((ar, idx) => {
      const cy = 192 + idx * 102;
      const ch = 90;
      if (ar.active && !ctx.isThumbnail) {
        drawFocusHalo(g, S, { x: rx - 4, y: cy - 4, w: rw + 8, h: ch + 8, color: ar.col, rx: 13, t: tNow });
      }
      g.appendChild(S.el("rect", {
        x: rx, y: cy, width: rw, height: ch, rx: 11,
        fill: ar.active ? ar.pale : P.white,
        stroke: ar.active ? ar.col : "#CBD5E1", "stroke-width": ar.active ? 2.2 : 1.3
      }));
      g.appendChild(S.el("rect", { x: rx, y: cy, width: 7, height: ch, rx: 3.5, fill: ar.col }));

      S.richText(g, {
        x: rx + 20, y: cy + 10, w: 360, h: 26,
        text: ar.name, fontSize: 15.2, weight: 800, color: ar.col
      });
      S.richText(g, {
        x: rx + 20, y: cy + 40, w: 392, h: 42,
        text: ar.sub, fontSize: 12.8, weight: 500, color: P.muted, lineHeight: 1.38
      });

      // 右侧大号 KaTeX 实时读数
      S.tex(g, {
        x: rx + 416, y: cy + 12, w: 218, h: 32,
        tex: `\\bar{G} = ${ar.ret.toFixed(1)}`,
        fontSize: 19, color: P.navy, align: "right"
      });
      S.richText(g, {
        x: rx + 416, y: cy + 50, w: 218, h: 26,
        text: `坠崖 $${ar.fall.toFixed(2)}$ 次/局`,
        fontSize: 13.4, weight: 700, color: ar.fall > 0.16 ? P.red : P.teal, align: "right"
      });
    });

    // 右上底条：贴崖 10 格坠崖风险解析式
    g.appendChild(S.el("rect", {
      x: rx, y: 398, width: rw, height: 66, rx: 10,
      fill: isInit || isQEdge ? P.redPale : "#F8FAFC",
      stroke: isInit || isQEdge ? "#FCA5A5" : "#E2E8F0", "stroke-width": 1.3
    }));
    S.richText(g, {
      x: rx + 18, y: 407, w: rw - 36, h: 48,
      text: `探索率 $\\varepsilon = ${eps.toFixed(2)}$ 时，贴崖 $10$ 格每步向下失足概率为 $\\frac{\\varepsilon}{4} = ${(stepFallP * 100).toFixed(2)}\\%$，单趟至少坠崖一次概率 $1-(1-\\frac{\\varepsilon}{4})^{10} = ${(passFallP * 100).toFixed(1)}\\%$。`,
      fontSize: 13.4, weight: 600, color: P.ink, lineHeight: 1.42
    });

    /* ---------- 左下：实时平滑在线回合回报曲线 (x: 52..1006, y: 500..834) ---------- */
    const px0 = 52, py0 = 500, pw0 = 954, ph0 = 334;
    g.appendChild(S.el("rect", {
      x: px0, y: py0, width: pw0, height: ph0, rx: 12,
      fill: P.white, stroke: "#CBD5E1", "stroke-width": 1.3
    }));
    S.richText(g, {
      x: px0 + 18, y: py0 + 10, w: 540, h: 26,
      text: "在线回合回报曲线（$15$ 局滑动均值 · $6$ 组同环境并行种子）",
      fontSize: 15, weight: 800, color: P.navy
    });

    // 右上图例
    g.appendChild(S.el("line", { x1: px0 + 610, y1: py0 + 23, x2: px0 + 640, y2: py0 + 23, stroke: P.teal, "stroke-width": 3.4 }));
    S.richText(g, { x: px0 + 648, y: py0 + 13, w: 96, h: 22, text: "SARSA", fontSize: 13.5, weight: 700, color: P.teal });
    g.appendChild(S.el("line", { x1: px0 + 754, y1: py0 + 23, x2: px0 + 784, y2: py0 + 23, stroke: P.brand, "stroke-width": 3.2, "stroke-dasharray": "7 4" }));
    S.richText(g, { x: px0 + 792, y: py0 + 13, w: 130, h: 22, text: "Q-learning", fontSize: 13.5, weight: 700, color: P.brand });

    const padL = 66, padR = 68, padT = 46, padB = 46;
    const plotX = px0 + padL, plotY = py0 + padT;
    const plotW = pw0 - padL - padR, plotH = ph0 - padT - padB;
    const xMax = Math.max(60, sim.episode);
    const yMin = -120, yMax = 0;
    const mapPx = ep => plotX + clampVal((ep - 1) / Math.max(1, xMax - 1), 0, 1) * plotW;
    const mapPy = val => plotY + plotH - clampVal((val - yMin) / (yMax - yMin), 0, 1) * plotH;

    // 网格线与刻度
    [-120, -90, -60, -30, 0].forEach(yv => {
      const yy = mapPy(yv);
      g.appendChild(S.el("line", { x1: plotX, y1: yy, x2: plotX + plotW, y2: yy, stroke: "#E2E8F0", "stroke-width": 1 }));
      S.mathLabel(g, { x: plotX - 10, y: yy, tex: String(yv), size: 12.5, color: P.subtle, anchor: "end", w: 44, h: 20 });
    });
    for (let i = 0; i <= 5; i++) {
      const xv = Math.round(1 + (xMax - 1) * (i / 5));
      const xx = mapPx(xv);
      g.appendChild(S.el("line", { x1: xx, y1: plotY, x2: xx, y2: plotY + plotH, stroke: "#F1F5F9", "stroke-width": 1 }));
      S.mathLabel(g, { x: xx, y: plotY + plotH + 16, tex: String(xv), size: 12.5, color: P.subtle, w: 46, h: 20 });
    }
    g.appendChild(S.el("line", { x1: plotX, y1: plotY, x2: plotX, y2: plotY + plotH, stroke: P.slate, "stroke-width": 1.6 }));
    g.appendChild(S.el("line", { x1: plotX, y1: plotY + plotH, x2: plotX + plotW, y2: plotY + plotH, stroke: P.slate, "stroke-width": 1.6 }));
    S.richText(g, { x: plotX + plotW / 2 - 90, y: py0 + ph0 - 24, w: 180, h: 22, text: "训练回合数 $N$", fontSize: 13.2, weight: 600, color: P.muted, align: "center" });

    // 参考线：-13（贴崖无探索最短路）与 -25 引导标线
    const y13 = mapPy(-13);
    g.appendChild(S.el("line", {
      x1: plotX, y1: y13, x2: plotX + plotW, y2: y13,
      stroke: P.gold, "stroke-width": 1.5, "stroke-dasharray": "6 4"
    }));
    S.richText(g, {
      x: plotX + 8, y: y13 - 20, w: 230, h: 20,
      text: "最优最短路 $-13$（$\\varepsilon = 0$）", fontSize: 12, weight: 700, color: P.gold
    });

    const drawCurve = (pts, color, dashed, op, labelDy) => {
      if (!pts || pts.length < 2) return;
      const d = pts.map((pt, i) => `${i === 0 ? "M" : "L"} ${mapPx(pt[0]).toFixed(1)} ${mapPy(pt[1]).toFixed(1)}`).join(" ");
      g.appendChild(S.el("path", {
        d, fill: "none", stroke: color, "stroke-width": 3.1,
        "stroke-dasharray": dashed ? "7 4" : undefined,
        "stroke-linecap": "round", "stroke-linejoin": "round", opacity: op
      }));
      const last = pts[pts.length - 1];
      const lx = mapPx(last[0]), ly = mapPy(last[1]);
      g.appendChild(S.el("circle", { cx: lx, cy: ly, r: 4.8, fill: color, stroke: P.white, "stroke-width": 1.8, opacity: op }));
      S.mathLabel(g, {
        x: lx + 8, y: clampVal(ly + (labelDy || 0), plotY + 10, plotY + plotH - 10),
        tex: last[1].toFixed(1), size: 12.8, color, anchor: "start", w: 54, h: 22, opacity: op
      });
    };

    const lastS = sim.curveS.length ? mapPy(sim.curveS[sim.curveS.length - 1][1]) : 0;
    const lastQ = sim.curveQ.length ? mapPy(sim.curveQ[sim.curveQ.length - 1][1]) : 0;
    const closeEnds = Math.abs(lastS - lastQ) < 22;
    const dyS = closeEnds ? (lastS <= lastQ ? -9 : 9) : 0;
    const dyQ = closeEnds ? (lastS <= lastQ ? 9 : -9) : 0;

    drawCurve(sim.curveQ, P.brand, true, isSarsaSafe ? 0.45 : 1, dyQ);
    drawCurve(sim.curveS, P.teal, false, isQEdge ? 0.45 : 1, dyS);

    /* ---------- 右下：逐行访问密度指标 + 双更新式对比 (x: 1030..1552, y: 500..834) ---------- */
    const dx = 1030, dy = 500, dw = 522, dh = 334;
    g.appendChild(S.el("rect", {
      x: dx, y: dy, width: dw, height: dh, rx: 12,
      fill: P.white, stroke: "#CBD5E1", "stroke-width": 1.3
    }));
    S.richText(g, {
      x: dx + 18, y: dy + 10, w: dw - 36, h: 26,
      text: "各行访问密度分布（青：SARSA · 蓝：Q-learning）",
      fontSize: 14.8, weight: 800, color: P.navy
    });

    const totS = Math.max(1e-6, sim.rowCountsS[0] + sim.rowCountsS[1] + sim.rowCountsS[2] + sim.rowCountsS[3]);
    const totQ = Math.max(1e-6, sim.rowCountsQ[0] + sim.rowCountsQ[1] + sim.rowCountsQ[2] + sim.rowCountsQ[3]);
    const rowLabels = ["第 0 行（安全顶路）", "第 1 行（缓冲走廊）", "第 2 行（贴崖危险边）", "第 3 行（起终点与坠崖）"];

    rowLabels.forEach((lbl, ri) => {
      const ry = dy + 44 + ri * 42;
      const fracS = clampVal(sim.rowCountsS[ri] / totS, 0, 1);
      const fracQ = clampVal(sim.rowCountsQ[ri] / totQ, 0, 1);
      S.richText(g, { x: dx + 18, y: ry + 4, w: 162, h: 24, text: lbl, fontSize: 12.6, weight: 700, color: P.slate });

      const bx = dx + 184, bw = 266;
      // SARSA 青条
      g.appendChild(S.el("rect", { x: bx, y: ry + 3, width: bw, height: 11, rx: 5, fill: "#F1F5F9" }));
      g.appendChild(S.el("rect", { x: bx, y: ry + 3, width: Math.max(3, bw * fracS), height: 11, rx: 5, fill: P.teal }));
      S.mathLabel(g, { x: bx + bw + 8, y: ry + 9, tex: `${Math.round(fracS * 100)}\\%`, size: 11.8, color: P.teal, anchor: "start", w: 46, h: 18 });

      // Q-learning 蓝条
      g.appendChild(S.el("rect", { x: bx, y: ry + 18, width: bw, height: 11, rx: 5, fill: "#F1F5F9" }));
      g.appendChild(S.el("rect", { x: bx, y: ry + 18, width: Math.max(3, bw * fracQ), height: 11, rx: 5, fill: P.brand }));
      S.mathLabel(g, { x: bx + bw + 8, y: ry + 24, tex: `${Math.round(fracQ * 100)}\\%`, size: 11.8, color: P.brand, anchor: "start", w: 46, h: 18 });
    });

    // 右下底部双更新规则速查（纯离线 KaTeX）
    g.appendChild(S.el("line", { x1: dx + 16, y1: dy + 220, x2: dx + dw - 16, y2: dy + 220, stroke: "#E2E8F0", "stroke-width": 1.1 }));
    S.tex(g, {
      x: dx + 14, y: dy + 230, w: dw - 28, h: 42,
      tex: "\\text{SARSA: } Q(S,A)\\leftarrow Q + \\alpha\\big[R + Q(S',A') - Q\\big]",
      fontSize: 14.5, color: P.teal, align: "left", bg: P.tealPale, rx: 7
    });
    S.tex(g, {
      x: dx + 14, y: dy + 280, w: dw - 28, h: 42,
      tex: "\\text{Q-learning: } Q(S,A)\\leftarrow Q + \\alpha\\big[R + \\max_{a'} Q(S',a') - Q\\big]",
      fontSize: 14.5, color: P.brand, align: "left", bg: P.pale, rx: 7
    });
  }

  /* ==========================================================================
     BEAT 3 SIMULATION: 离策略重要采样比连乘方差爆炸与加权修正 (OIS vs WIS)
     ========================================================================== */
  const B3_PI_ALIGN = 0.90; // 目标策略选中对齐动作的概率（精确真值 v_π = 0.90）
  const B3_MAX_H = 10;

  function b3StepModel(ratio) {
    const b1 = clampVal(B3_PI_ALIGN / ratio, 0.25, 0.88);
    const b0 = 1 - b1;
    const r1 = B3_PI_ALIGN / b1;
    const r0 = (1 - B3_PI_ALIGN) / b0;
    const eRho2Step = B3_PI_ALIGN * r1 + (1 - B3_PI_ALIGN) * r0;
    return { b1, b0, r1, r0, eRho2Step, vPi: B3_PI_ALIGN, vB: b1 };
  }

  function evalTrajectory(actions, ratio) {
    const m = b3StepModel(ratio);
    const H = actions.length;
    let rho = 1.0;
    let alignedCount = 0;
    const stepRatios = [];
    const cumRhos = [];
    for (let k = 0; k < H; k++) {
      const rk = actions[k] === 1 ? m.r1 : m.r0;
      if (actions[k] === 1) alignedCount += 1;
      rho *= rk;
      stepRatios.push(rk);
      cumRhos.push(rho);
    }
    const G = H > 0 ? alignedCount / H : 0;
    return { actions: actions.slice(), stepRatios, cumRhos, rho, G, allAligned: alignedCount === H };
  }

  function createBeat3Sim(params, preEpisodes) {
    const sim = {
      rng: makeRng(6307),
      epCount: 0,
      sumRG: 0,
      sumR: 0,
      oisPts: [],
      wisPts: [],
      recentWeights: [],
      activeTraj: null,
      revealStep: 0,
      revealClock: 0,
      streamAccum: 0,
      alignedCount: 0,
      maxRhoSeen: 1,
      sumOisSqErr: 0,
      sumWisSqErr: 0
    };
    const H = Math.round(params.horizon);
    const initActions = Array.from({ length: H }, (_, k) => (k < Math.ceil(H * 0.65) ? 1 : 0));
    sim.activeTraj = evalTrajectory(initActions, params.ratio);
    sim.revealStep = H;
    const nPre = preEpisodes !== undefined ? preEpisodes : 72;
    if (nPre > 0) {
      runBeat3Batch(sim, nPre, params, false);
    }
    return sim;
  }

  function resetBeat3Sim(sim, params) {
    sim.rng = makeRng(6307 + Math.round(params.horizon) * 31 + Math.round(params.ratio * 100));
    sim.epCount = 0;
    sim.sumRG = 0;
    sim.sumR = 0;
    sim.oisPts = [];
    sim.wisPts = [];
    sim.recentWeights = [];
    sim.alignedCount = 0;
    sim.maxRhoSeen = 1;
    sim.sumOisSqErr = 0;
    sim.sumWisSqErr = 0;
    sim.streamAccum = 0;
    sim.revealClock = 0;
    drawBeat3One(sim, params, false);
  }

  function recordBeat3Traj(sim, traj, params, setAsActive) {
    const m = b3StepModel(params.ratio);
    sim.epCount += 1;
    sim.sumRG += traj.rho * traj.G;
    sim.sumR += traj.rho;
    if (traj.allAligned) sim.alignedCount += 1;
    if (traj.rho > sim.maxRhoSeen) sim.maxRhoSeen = traj.rho;

    const ois = sim.sumRG / sim.epCount;
    const wis = sim.sumR > 1e-12 ? sim.sumRG / sim.sumR : m.vB;
    sim.sumOisSqErr += Math.pow(ois - m.vPi, 2);
    sim.sumWisSqErr += Math.pow(wis - m.vPi, 2);

    sim.oisPts.push([sim.epCount, ois]);
    sim.wisPts.push([sim.epCount, wis]);
    if (sim.oisPts.length > 220) {
      const thin = arr => {
        const out = [arr[0]];
        for (let i = 1; i < arr.length - 1; i += 2) out.push(arr[i]);
        out.push(arr[arr.length - 1]);
        return out;
      };
      sim.oisPts = thin(sim.oisPts);
      sim.wisPts = thin(sim.wisPts);
    }

    sim.recentWeights.push({ rho: traj.rho, allAligned: traj.allAligned, G: traj.G });
    if (sim.recentWeights.length > 24) sim.recentWeights.shift();

    if (setAsActive) {
      sim.activeTraj = traj;
      sim.revealStep = 1;
      sim.revealClock = 0;
    }
  }

  function drawBeat3One(sim, params, forceAligned) {
    const H = Math.round(params.horizon);
    const m = b3StepModel(params.ratio);
    const acts = [];
    for (let k = 0; k < H; k++) {
      acts.push(forceAligned ? 1 : (sim.rng() < m.b1 ? 1 : 0));
    }
    const traj = evalTrajectory(acts, params.ratio);
    recordBeat3Traj(sim, traj, params, true);
    return traj;
  }

  function runBeat3Batch(sim, count, params, animateLast) {
    const H = Math.round(params.horizon);
    const m = b3StepModel(params.ratio);
    for (let i = 0; i < count; i++) {
      const acts = [];
      for (let k = 0; k < H; k++) {
        acts.push(sim.rng() < m.b1 ? 1 : 0);
      }
      const traj = evalTrajectory(acts, params.ratio);
      recordBeat3Traj(sim, traj, params, animateLast && i === count - 1);
    }
    if (!animateLast && sim.activeTraj) {
      sim.revealStep = sim.activeTraj.actions.length;
    }
  }

  function stepBeat3Sim(sim, dt, params, stepCtx) {
    const safeDt = Math.min(0.05, Math.max(0.001, dt));
    const focus = (stepCtx && stepCtx.stepFocus) || "free";
    const H = Math.round(params.horizon);

    if (!sim.activeTraj || sim.activeTraj.actions.length !== H) {
      drawBeat3One(sim, params, false);
    }

    // 逐步点亮左栏连乘链路（约 0.58 秒推进一格，从容可读）
    if (sim.revealStep < H) {
      sim.revealClock += safeDt;
      if (sim.revealClock >= 0.58) {
        sim.revealClock -= 0.58;
        sim.revealStep = Math.min(H, sim.revealStep + 1);
      }
    } else {
      // 完整显示后停顿一小段时间再温和抽取下一条轨迹并推进右图曲线
      sim.streamAccum += safeDt;
      const interval = focus === "single" ? 1.5 : 1.75;
      if (sim.streamAccum >= interval) {
        sim.streamAccum -= interval;
        // 每次顺便推进 3 条后台样本使右图 OIS/WIS 经验曲线流动自然
        runBeat3Batch(sim, 3, params, false);
        drawBeat3One(sim, params, false);
      }
    }
  }

  function renderBeat3(g, _progress, params, S, ctx) {
    ctx = ctx || {};
    const P = S.P;
    const sim = ctx.sim || createBeat3Sim(params, 72);
    const focus = ctx.isThumbnail ? "free" : (ctx.stepFocus || "free");
    const hKey = ctx.hoverKey || null;
    const tNow = ctx.time || 0;
    const H = Math.round(params.horizon);
    const ratio = params.ratio;
    const m = b3StepModel(ratio);
    const isSingle = focus === "single";
    const isExplode = focus === "explode";
    const isWis = focus === "wis";
    const isFree = focus === "free";

    if (!sim.activeTraj || sim.activeTraj.actions.length !== H) {
      sim.activeTraj = evalTrajectory(Array.from({ length: H }, () => 1), ratio);
      sim.revealStep = H;
    }
    const traj = sim.activeTraj;
    const visN = ctx.isThumbnail ? H : clampVal(sim.revealStep, 1, H);
    const curRho = traj.cumRhos[visN - 1] || 1;
    const peakRho = Math.pow(m.r1, H);
    const varTheo = Math.pow(m.eRho2Step, H) - 1;
    const pAllAlign = Math.pow(m.b1, H);

    /* ---------- 左栏：分步连乘重要采样比 (x: 48..786) ---------- */
    S.richText(g, {
      x: 52, y: 150, w: 500, h: 30,
      text: "多步轨迹重要采样比连乘 $\\rho_{t:T-1} = \\prod_{k=t}^{T-1} \\frac{\\pi(A_k\\mid S_k)}{b(A_k\\mid S_k)}$",
      fontSize: 17.5, weight: 800, color: P.navy
    });

    const leftSub = isSingle
      ? "步骤 ① 单步纠偏（$H=1$）：用 $\\pi/b$ 纠正行为策略偏差，方差温和可控"
      : isExplode
        ? "步骤 ② 多步连乘：极少数全对齐轨迹放大至 $r^H$，绝大多数迅速塌缩至 $0$"
        : isWis
          ? "步骤 ③ 分母归一化：分子分母同含最大权重 $r^H$，相互抵消压制方差"
          : "点击任意步骤圆片切换对齐/探索 · 左右拖动下方双滑点改 $H$ 与 $\\pi/b$";

    if (isFree) {
      drawMathPill(g, S, {
        x: 52, y: 192, w: 518, h: 25,
        text: leftSub, color: P.brand, bg: P.pale, fontSize: 12.2
      });
    } else {
      S.richText(g, {
        x: 52, y: 181, w: 726, h: 24,
        text: leftSub, fontSize: 13.2, weight: 600,
        color: isExplode ? P.red : isWis ? P.teal : P.brand
      });
    }

    // 左上连乘链主面板 (x: 50..784, y: 214..486)
    const boxX = 50, boxY = 214, boxW = 734, boxH = 272;
    if ((isSingle || isExplode || hKey === "rho") && !ctx.isThumbnail) {
      drawFocusHalo(g, S, { x: boxX - 4, y: boxY - 4, w: boxW + 8, h: boxH + 8, color: isExplode ? P.red : P.brand, rx: 14, t: tNow });
    }
    g.appendChild(S.el("rect", {
      x: boxX, y: boxY, width: boxW, height: boxH, rx: 12,
      fill: P.white, stroke: "#CBD5E1", "stroke-width": 1.35
    }));

    // 顶部策略概率条
    S.richText(g, {
      x: boxX + 18, y: boxY + 12, w: 460, h: 24,
      text: `目标 $\\pi(a_1) = 0.90$，行为 $b(a_1) = ${m.b1.toFixed(2)}$ $\\Rightarrow$ 对齐比 $r = ${m.r1.toFixed(2)}$，探索比 $${m.r0.toFixed(2)}$`,
      fontSize: 13.4, weight: 700, color: P.slate
    });
    drawMathPill(g, S, {
      x: boxX + boxW - 16, y: boxY + 24, w: 178, h: 26,
      text: `$\\rho = ${curRho >= 100 ? curRho.toFixed(0) : curRho >= 10 ? curRho.toFixed(1) : curRho.toFixed(2)}$`,
      color: curRho > 4 ? P.red : curRho < 0.25 ? P.subtle : P.brand,
      bg: curRho > 4 ? P.redPale : "#F8FAFC", fontSize: 14, anchor: "end"
    });

    // 连乘步进节点排布（最多 10 步自适应间距，零重叠）
    const chainLeft = boxX + 26;
    const chainRight = boxX + boxW - 26;
    const slotW = (chainRight - chainLeft) / Math.max(1, H);
    const nodeY = boxY + 106;
    const nodeR = H >= 9 ? 21 : H >= 7 ? 24 : 28;

    for (let k = 0; k < H; k++) {
      const cx = chainLeft + (k + 0.5) * slotW;
      const shown = k < visN;
      const isAligned = traj.actions[k] === 1;
      const rk = traj.stepRatios[k];
      const cumR = traj.cumRhos[k];

      // 乘号连接
      if (k > 0) {
        const mx = chainLeft + k * slotW;
        S.tex(g, {
          x: mx - 10, y: nodeY - 12, w: 20, h: 24,
          tex: "\\times", fontSize: H >= 9 ? 13 : 15,
          color: shown ? P.slate : "#CBD5E1"
        });
      }

      const ng = S.el("g", { opacity: shown ? 1 : 0.30 });
      const col = isAligned ? (cumR > 4 ? P.red : P.brand) : P.subtle;
      const fill = isAligned ? (cumR > 4 ? P.redPale : P.pale) : "#F1F5F9";

      // 顶部步号 k
      S.mathLabel(ng, {
        x: cx, y: nodeY - nodeR - 14, tex: `k=${k + 1}`,
        size: 11.5, color: P.subtle, w: 46, h: 18
      });

      // 可点击步骤圆片（点击切换对齐或探索，立即重算连乘）
      ng.appendChild(S.el("circle", {
        cx, cy: nodeY, r: nodeR, fill, stroke: col,
        "stroke-width": shown && k === visN - 1 ? 2.8 : 1.7
      }));
      S.tex(ng, {
        x: cx - nodeR, y: nodeY - 13, w: nodeR * 2, h: 26,
        tex: rk.toFixed(H >= 9 ? 1 : 2),
        fontSize: H >= 9 ? 11.5 : 13.5, color: col
      });

      // 下方累积乘积值 ρ_{0:k}
      const cumStr = cumR >= 100 ? cumR.toFixed(0) : cumR >= 10 ? cumR.toFixed(1) : cumR < 0.01 ? "0.00" : cumR.toFixed(2);
      S.mathLabel(ng, {
        x: cx, y: nodeY + nodeR + 18, tex: cumStr,
        size: H >= 9 ? 11 : 12.2, color: cumR > 4 ? P.red : cumR < 0.2 ? P.subtle : P.navy,
        w: 56, h: 20
      });

      S.clickable(ng, () => {
        const nextActs = traj.actions.slice();
        nextActs[k] = nextActs[k] === 1 ? 0 : 1;
        sim.activeTraj = evalTrajectory(nextActs, ratio);
        sim.revealStep = H;
        if (ctx.rerender) ctx.rerender();
      });
      g.appendChild(ng);
    }

    // 画布内两条可拖动微调轨道（直接拖动视界 H 与偏离度 π/b）
    const hTrackX1 = boxX + 94, hTrackX2 = boxX + 356, trackY = boxY + 228;
    const rTrackX1 = boxX + 468, rTrackX2 = boxX + 706;

    S.richText(g, { x: boxX + 18, y: trackY - 12, w: 72, h: 24, text: "视界 $H$", fontSize: 13, weight: 700, color: P.navy });
    g.appendChild(S.el("line", { x1: hTrackX1, y1: trackY, x2: hTrackX2, y2: trackY, stroke: "#CBD5E1", "stroke-width": 5, "stroke-linecap": "round" }));
    const hKnobX = S.lerp(hTrackX1, hTrackX2, (H - 1) / (B3_MAX_H - 1));
    g.appendChild(S.el("line", { x1: hTrackX1, y1: trackY, x2: hKnobX, y2: trackY, stroke: P.brand, "stroke-width": 5, "stroke-linecap": "round" }));
    S.draggable(g, {
      id: "b3-horizon", x: hKnobX, y: trackY, r: 10, color: P.brand,
      label: `$H = ${H}$`, pulse: isFree, ctx,
      onDrag(sx) {
        const frac = clampVal((sx - hTrackX1) / (hTrackX2 - hTrackX1), 0, 1);
        const newH = clampVal(Math.round(1 + frac * (B3_MAX_H - 1)), 1, B3_MAX_H);
        if (newH !== params.horizon) {
          params.horizon = newH;
          syncDockSlider(0, newH, "H = " + newH);
          resetBeat3Sim(sim, params);
          runBeat3Batch(sim, 48, params, true);
        }
      }
    });

    S.richText(g, { x: boxX + 382, y: trackY - 12, w: 82, h: 24, text: "偏离 $\\pi/b$", fontSize: 13, weight: 700, color: P.navy });
    g.appendChild(S.el("line", { x1: rTrackX1, y1: trackY, x2: rTrackX2, y2: trackY, stroke: "#CBD5E1", "stroke-width": 5, "stroke-linecap": "round" }));
    const rKnobX = S.lerp(rTrackX1, rTrackX2, (ratio - 1.20) / (2.30 - 1.20));
    g.appendChild(S.el("line", { x1: rTrackX1, y1: trackY, x2: rKnobX, y2: trackY, stroke: P.red, "stroke-width": 5, "stroke-linecap": "round" }));
    S.draggable(g, {
      id: "b3-ratio", x: rKnobX, y: trackY, r: 10, color: P.red,
      label: `$${ratio.toFixed(2)}\\times$`, pulse: isFree, ctx,
      onDrag(sx) {
        const frac = clampVal((sx - rTrackX1) / (rTrackX2 - rTrackX1), 0, 1);
        const newR = Number((1.20 + Math.round(frac * 22) * 0.05).toFixed(2));
        if (Math.abs(newR - params.ratio) > 1e-6) {
          params.ratio = newR;
          syncDockSlider(1, newR, newR.toFixed(2) + "×");
          resetBeat3Sim(sim, params);
          runBeat3Batch(sim, 48, params, true);
        }
      }
    });

    /* ---------- 左下方：近 24 条轨迹权重重尾分布条形图 (x: 50..784, y: 502..750) ---------- */
    const wBoxX = 50, wBoxY = 502, wBoxW = 734, wBoxH = 248;
    g.appendChild(S.el("rect", {
      x: wBoxX, y: wBoxY, width: wBoxW, height: wBoxH, rx: 12,
      fill: "#F8FAFC", stroke: "#E2E8F0", "stroke-width": 1.25
    }));
    S.richText(g, {
      x: wBoxX + 18, y: wBoxY + 11, w: 460, h: 24,
      text: "最近 $24$ 条抽样轨迹权重 $\\rho_i$（多数塌缩近 $0$，偶发全对齐重尾尖峰）",
      fontSize: 13.8, weight: 800, color: P.navy
    });

    const barAreaX = wBoxX + 24, barAreaY = wBoxY + 46, barAreaW = wBoxW - 48, barAreaH = 114;
    const baseLineY = barAreaY + barAreaH;
    g.appendChild(S.el("line", { x1: barAreaX, y1: baseLineY, x2: barAreaX + barAreaW, y2: baseLineY, stroke: P.slate, "stroke-width": 1.4 }));

    // 以对数压缩或峰值比例展示，使重尾尖峰与塌缩对比清晰可见
    const scaleTop = Math.max(2.5, peakRho);
    const weights = sim.recentWeights;
    const slotBw = barAreaW / 24;
    weights.forEach((wt, i) => {
      const bx = barAreaX + i * slotBw + 4;
      const bw = Math.max(8, slotBw - 8);
      // 用温和幂次映射同时保留 0 塌缩与峰值悬殊感
      const hFrac = clampVal(Math.pow(wt.rho / scaleTop, 0.55), 0.025, 1);
      const bh = hFrac * (barAreaH - 12);
      const col = wt.allAligned ? P.red : wt.rho >= 1 ? P.gold : "#94A3B8";
      g.appendChild(S.el("rect", {
        x: bx, y: baseLineY - bh, width: bw, height: bh, rx: 3.5,
        fill: col, "fill-opacity": wt.allAligned ? 0.92 : 0.78
      }));
      if (wt.allAligned || wt.rho > scaleTop * 0.45) {
        S.mathLabel(g, {
          x: bx + bw / 2, y: baseLineY - bh - 11,
          tex: wt.rho >= 10 ? wt.rho.toFixed(0) : wt.rho.toFixed(1),
          size: 11, color: P.red, w: 42, h: 16
        });
      }
    });

    // 三项理论定量指标卡（精确公式）
    const statsB3 = [
      { label: "全对齐概率 $b(a_1)^H$", val: `${(pAllAlign * 100).toFixed(pAllAlign < 0.01 ? 2 : 1)}\\%`, col: P.slate },
      { label: "全对齐峰值 $r^H$", val: peakRho >= 100 ? peakRho.toFixed(0) : peakRho.toFixed(1), col: P.red },
      { label: "理论方差 $\\mathrm{Var}_b(\\rho)$", val: varTheo >= 100 ? varTheo.toFixed(0) : varTheo.toFixed(1), col: varTheo > 15 ? P.red : P.gold }
    ];
    statsB3.forEach((stItem, idx) => {
      const sx = wBoxX + 18 + idx * 238;
      const sy = wBoxY + 174;
      g.appendChild(S.el("rect", {
        x: sx, y: sy, width: 224, height: 60, rx: 9,
        fill: P.white, stroke: "#CBD5E1", "stroke-width": 1.15
      }));
      S.richText(g, { x: sx + 10, y: sy + 6, w: 204, h: 22, text: stItem.label, fontSize: 12, weight: 700, color: P.muted, align: "center" });
      S.tex(g, { x: sx + 10, y: sy + 28, w: 204, h: 28, tex: stItem.val, fontSize: 18, color: stItem.col });
    });

    /* ---------- 中央留白分隔线 ---------- */
    g.appendChild(S.el("line", { x1: 802, y1: 158, x2: 802, y2: 752, stroke: "#E2E8F0", "stroke-width": 1.3 }));

    /* ---------- 右栏：普通 IS vs 加权 IS 实时经验估计曲线 (x: 822..1552) ---------- */
    S.richText(g, {
      x: 824, y: 150, w: 500, h: 30,
      text: "实时经验估计：普通重要采样（OIS）vs 加权重要采样（WIS）",
      fontSize: 17.5, weight: 800, color: P.navy
    });
    drawMathPill(g, S, {
      x: 1550, y: 164, w: 150, h: 26,
      text: `已采样 $${sim.epCount}$ 局`,
      color: P.teal, bg: P.tealPale, fontSize: 13, anchor: "end"
    });

    const px = 824, py = 198, pw = 728, ph = 362;
    if ((isWis || hKey === "wis" || hKey === "ois") && !ctx.isThumbnail) {
      drawFocusHalo(g, S, { x: px - 4, y: py - 4, w: pw + 8, h: ph + 8, color: hKey === "ois" ? P.red : P.teal, rx: 14, t: tNow });
    }
    g.appendChild(S.el("rect", {
      x: px, y: py, width: pw, height: ph, rx: 12,
      fill: P.white, stroke: "#CBD5E1", "stroke-width": 1.35
    }));

    // 顶部图例
    g.appendChild(S.el("line", { x1: px + 22, y1: py + 22, x2: px + 50, y2: py + 22, stroke: P.red, "stroke-width": 3.0 }));
    S.richText(g, { x: px + 56, y: py + 12, w: 200, h: 22, text: "OIS（无偏、重尾尖峰）", fontSize: 13, weight: 700, color: P.red });
    g.appendChild(S.el("line", { x1: px + 264, y1: py + 22, x2: px + 292, y2: py + 22, stroke: P.teal, "stroke-width": 3.2 }));
    S.richText(g, { x: px + 298, y: py + 12, w: 224, h: 22, text: "WIS（有界平滑、一致收敛）", fontSize: 13, weight: 700, color: P.teal });
    g.appendChild(S.el("line", { x1: px + 536, y1: py + 22, x2: px + 564, y2: py + 22, stroke: P.gold, "stroke-width": 2, "stroke-dasharray": "5 3" }));
    S.richText(g, { x: px + 570, y: py + 12, w: 140, h: 22, text: "真值 $v_\\pi = 0.90$", fontSize: 13, weight: 700, color: P.gold });

    const padL3 = 60, padR3 = 28, padT3 = 44, padB3 = 46;
    const gx3 = px + padL3, gy3 = py + padT3, gw3 = pw - padL3 - padR3, gh3 = ph - padT3 - padB3;
    const xMax3 = Math.max(40, sim.epCount);
    const yMin3 = 0, yMax3 = 2.4;
    const mapX3 = n => gx3 + clampVal((n - 1) / Math.max(1, xMax3 - 1), 0, 1) * gw3;
    const mapY3 = v => gy3 + gh3 - clampVal((v - yMin3) / (yMax3 - yMin3), 0, 1) * gh3;

    // 标尺与网格
    [0, 0.5, 1.0, 1.5, 2.0, 2.4].forEach(yv => {
      const yy = mapY3(yv);
      g.appendChild(S.el("line", { x1: gx3, y1: yy, x2: gx3 + gw3, y2: yy, stroke: "#E2E8F0", "stroke-width": 1 }));
      S.mathLabel(g, { x: gx3 - 8, y: yy, tex: yv.toFixed(1), size: 12, color: P.subtle, anchor: "end", w: 40, h: 18 });
    });
    for (let i = 0; i <= 4; i++) {
      const xv = Math.round(1 + (xMax3 - 1) * (i / 4));
      const xx = mapX3(xv);
      g.appendChild(S.el("line", { x1: xx, y1: gy3, x2: xx, y2: gy3 + gh3, stroke: "#F1F5F9", "stroke-width": 1 }));
      S.mathLabel(g, { x: xx, y: gy3 + gh3 + 16, tex: String(xv), size: 12, color: P.subtle, w: 46, h: 18 });
    }
    g.appendChild(S.el("line", { x1: gx3, y1: gy3, x2: gx3, y2: gy3 + gh3, stroke: P.slate, "stroke-width": 1.6 }));
    g.appendChild(S.el("line", { x1: gx3, y1: gy3 + gh3, x2: gx3 + gw3, y2: gy3 + gh3, stroke: P.slate, "stroke-width": 1.6 }));
    S.richText(g, { x: gx3 + gw3 / 2 - 90, y: py + ph - 24, w: 180, h: 22, text: "累计轨迹数 $N$", fontSize: 13, weight: 600, color: P.muted, align: "center" });

    // WIS 有界包络 [0, 1] 浅绿底带
    g.appendChild(S.el("rect", {
      x: gx3, y: mapY3(1.0), width: gw3, height: mapY3(0) - mapY3(1.0),
      fill: P.tealPale, "fill-opacity": 0.45
    }));

    // 真值 v_π = 0.90 金虚线 与 行为均值 v_b 灰虚线
    const yVpi = mapY3(m.vPi);
    g.appendChild(S.el("line", { x1: gx3, y1: yVpi, x2: gx3 + gw3, y2: yVpi, stroke: P.gold, "stroke-width": 1.8, "stroke-dasharray": "6 4" }));
    const yVb = mapY3(m.vB);
    g.appendChild(S.el("line", { x1: gx3, y1: yVb, x2: gx3 + gw3, y2: yVb, stroke: "#94A3B8", "stroke-width": 1.3, "stroke-dasharray": "4 4" }));
    S.mathLabel(g, { x: gx3 + 8, y: yVb - 10, tex: `v_b=${m.vB.toFixed(2)}`, size: 11.5, color: P.subtle, anchor: "start", w: 72, h: 18 });

    // 绘制 OIS 红色曲线与超界尖峰标牌
    const drawISCurve = (pts, color, width, op, markOverflow) => {
      if (!pts || pts.length < 2) return;
      const d = pts.map((pt, idx) => `${idx === 0 ? "M" : "L"} ${mapX3(pt[0]).toFixed(1)} ${mapY3(pt[1]).toFixed(1)}`).join(" ");
      g.appendChild(S.el("path", {
        d, fill: "none", stroke: color, "stroke-width": width,
        "stroke-linecap": "round", "stroke-linejoin": "round", opacity: op
      }));
      const last = pts[pts.length - 1];
      g.appendChild(S.el("circle", { cx: mapX3(last[0]), cy: mapY3(last[1]), r: 4.5, fill: color, stroke: P.white, "stroke-width": 1.8, opacity: op }));
      if (markOverflow) {
        let peakPt = null;
        for (let i = 0; i < pts.length; i++) {
          if (pts[i][1] > yMax3 && (!peakPt || pts[i][1] > peakPt[1])) peakPt = pts[i];
        }
        if (peakPt) {
          const pxPeak = clampVal(mapX3(peakPt[0]), gx3 + 48, gx3 + gw3 - 48);
          S.mathLabel(g, {
            x: pxPeak, y: gy3 + 12, tex: `\\uparrow ${peakPt[1].toFixed(1)}`,
            size: 11.8, color: P.red, bg: P.redPale, border: P.red, w: 66, h: 20, rx: 10
          });
        }
      }
    };

    drawISCurve(sim.oisPts, P.red, 2.7, hKey === "wis" ? 0.35 : 0.92, true);
    drawISCurve(sim.wisPts, P.teal, 3.2, hKey === "ois" ? 0.35 : 1.0, false);

    /* ---------- 右下方：OIS vs WIS 实测读数与分母归一化对照 (y: 576..750) ---------- */
    const curOis = sim.oisPts.length ? sim.oisPts[sim.oisPts.length - 1][1] : 0;
    const curWis = sim.wisPts.length ? sim.wisPts[sim.wisPts.length - 1][1] : 0;
    const rmseOis = sim.epCount > 0 ? Math.sqrt(sim.sumOisSqErr / sim.epCount) : 0;
    const rmseWis = sim.epCount > 0 ? Math.sqrt(sim.sumWisSqErr / sim.epCount) : 0;

    const compareCards = [
      {
        x: 824, title: "普通重要采样（OIS）", col: P.red, pale: P.redPale,
        active: isExplode || hKey === "ois",
        valTex: `\\hat{V}_{\\mathrm{OIS}} = ${curOis.toFixed(3)}`,
        denom: `分母恒为轨迹数 $N = ${sim.epCount}$`,
        rmse: `全程均方根误差 $\\mathrm{RMSE} = ${rmseOis.toFixed(3)}$`,
        tag: "严格无偏 · 偶发重尾剧烈尖峰"
      },
      {
        x: 1196, title: "加权重要采样（WIS）", col: P.teal, pale: P.tealPale,
        active: isWis || hKey === "wis" || hKey === "norm",
        valTex: `\\hat{V}_{\\mathrm{WIS}} = ${curWis.toFixed(3)}`,
        denom: `分母动态归一化 $\\sum \\rho_i = ${sim.sumR.toFixed(1)}$`,
        rmse: `全程均方根误差 $\\mathrm{RMSE} = ${rmseWis.toFixed(3)}$`,
        tag: "小样本偏向 $v_b$ · 有界低方差且一致"
      }
    ];

    compareCards.forEach(cc => {
      const cy = 576, cw = 356, ch = 174;
      g.appendChild(S.el("rect", {
        x: cc.x, y: cy, width: cw, height: ch, rx: 11,
        fill: cc.active ? cc.pale : P.white,
        stroke: cc.active ? cc.col : "#CBD5E1", "stroke-width": cc.active ? 2.2 : 1.3
      }));
      g.appendChild(S.el("rect", { x: cc.x, y: cy, width: cw, height: 6, rx: 3, fill: cc.col }));
      S.richText(g, { x: cc.x + 16, y: cy + 14, w: cw - 32, h: 24, text: cc.title, fontSize: 15, weight: 800, color: cc.col });
      S.tex(g, { x: cc.x + 16, y: cy + 40, w: cw - 32, h: 36, tex: cc.valTex, fontSize: 20, color: P.navy, align: "left" });
      S.richText(g, { x: cc.x + 16, y: cy + 82, w: cw - 32, h: 24, text: cc.denom, fontSize: 13.2, weight: 700, color: P.slate });
      S.richText(g, { x: cc.x + 16, y: cy + 108, w: cw - 32, h: 24, text: cc.rmse, fontSize: 13.2, weight: 600, color: P.ink });
      S.richText(g, { x: cc.x + 16, y: cy + 138, w: cw - 32, h: 24, text: cc.tag, fontSize: 12.6, weight: 700, color: cc.col });
    });

    /* ---------- 底部联动公式栏 (S.linkedEq) ---------- */
    S.linkedEq(g, {
      x: 48, y: 768, w: 1504, h: 60, ctx, fontSize: 16.5,
      tokens: [
        { key: "rho", tex: "\\rho_{t:T-1} = \\prod_{k=t}^{T-1}\\frac{\\pi(A_k\\mid S_k)}{b(A_k\\mid S_k)}", color: P.brand, bg: P.pale, w: 306 },
        { tex: "\\;\\Big|\\;", color: P.subtle, w: 28 },
        { key: "ois", tex: "\\hat{V}_{\\mathrm{OIS}} = \\frac{1}{N}\\sum_{i=1}^{N} \\rho_i G_i", color: P.red, bg: P.redPale, w: 262 },
        { tex: "\\;\\Big|\\;", color: P.subtle, w: 28 },
        { key: "wis", tex: "\\hat{V}_{\\mathrm{WIS}} = \\frac{\\sum_{i=1}^{N} \\rho_i G_i}{\\sum_{i=1}^{N} \\rho_i}", color: P.teal, bg: P.tealPale, w: 264 },
        { tex: "\\;\\Longrightarrow\\;", color: P.slate, w: 46 },
        { key: "norm", tex: "\\mathbb{E}_b[\\rho]=1,\\;\\mathrm{Var}_b(\\rho) = \\big(\\mathbb{E}_b[\\rho_k^2]\\big)^H - 1", color: P.gold, bg: P.goldPale, w: 400 }
      ]
    });
  }

  /* ==========================================================================
     BEAT 4: 随堂数学自测背景速查板（3 列离线 KaTeX 精简总结）
     ========================================================================== */
  function renderBeat4(g, _progress, _params, S) {
    const P = S.P;
    const cols = [
      {
        x: 48, title: "一、单步无模型控制三目标", accent: P.brand, bg: P.pale,
        lines: [
          "未知转移概率时改学状态-动作价值 $Q(s,a)$ 直接决策",
          "Q-learning 取 $\\max_{a'} Q(S_{t+1}, a')$，离策略且忽略探索失足",
          "期望 SARSA 对 $\\pi_\\varepsilon$ 求精确条件期望，消除动作抽样方差"
        ]
      },
      {
        x: 562, title: "二、悬崖行走同/离策略权衡", accent: P.teal, bg: P.tealPale,
        lines: [
          "$\\varepsilon > 0$ 时贴崖 $10$ 格单趟坠崖率 $1-(1-\\frac{\\varepsilon}{4})^{10}$",
          "SARSA 将探索失足计入目标，主动绕行第 $0$ 行安全上路",
          "Q-learning 锁定贴崖最短路（$-13$），在线探索回报反而低于 SARSA"
        ]
      },
      {
        x: 1076, title: "三、离策略重要采样方差与修正", accent: P.gold, bg: P.goldPale,
        lines: [
          "单步离策略控制免乘 $\\rho_t$，多步须连乘 $\\rho_{t:T-1} = \\prod \\frac{\\pi}{b}$",
          "普通重要采样（OIS）无偏但方差按视界 $H$ 指数发散",
          "加权重要采样（WIS）以 $\\sum \\rho_i$ 归一化，有界低方差且渐近一致"
        ]
      }
    ];
    cols.forEach(col => {
      S.card(g, { x: col.x, y: 170, w: 476, h: 642, title: col.title, accent: col.accent, fill: col.bg });
      col.lines.forEach((ln, li) => {
        S.richText(g, {
          x: col.x + 24, y: 248 + li * 82, w: 428, h: 68,
          text: ln, fontSize: 16, weight: 600, color: P.ink, lineHeight: 1.5
        });
      });
    });
  }

  /* ==========================================================================
     注册第 6 章（保留 num: 6 与全部章节元信息）
     ========================================================================== */
  window.RLMorph.register({
    id: "ch06",
    num: 6,
    title: "无模型控制与离策略纠偏",
    subtitle: "单步状态-动作价值三目标回传树、4×12 悬崖行走同屏实时仿真、多步离策略重要性采样连乘方差爆炸与加权纠偏",
    takeaway: "不知转移概率时必须直接学习状态-动作价值 Q(s, a) 才能无模型选动作；单步控制按后继动作处理方式分叉为 SARSA、期望 SARSA 与 Q-learning；悬崖行走揭示同策略安全绕路与离策略贴崖最优的权衡；多步离策略重要性采样比连乘易导致方差指数发散，加权重要采样通过分母归一化有效抑方差。",
    tags: ["Q(s, a)", "SARSA / Q-learning", "悬崖行走", "期望 SARSA", "重要采样"],
    footer: "第 6 章 · 无模型控制与离策略纠偏 · 与 Slides v2.1 Academic Blue 统一记号严格对齐",

    beats: [
      /* ==================== 节拍 1：概念 ==================== */
      {
        tag: "概念",
        shortTitle: "单步控制三目标",
        title: "单步无模型控制三目标：SARSA、Q-learning 与期望 SARSA",
        core: "不知转移概率时直接学状态-动作价值 $Q(s,a)$；单步自举在 $S_{t+1}$ 处按取最大、求期望或单次抽样分叉为三种目标",
        caption: "分步对比单步状态-动作回传树中 Q-learning、期望 SARSA 与 SARSA 三种自举目标对探索悬崖风险的不同响应。",
        duration: 28.5,
        sim: {
          init: createBeat1Sim,
          step: stepBeat1Sim,
          stepOnce(sim, params) {
            if (sim) drawBeat1Samples(sim, 1, params, true);
          },
          runBatch(sim, n, params) {
            if (sim) drawBeat1Samples(sim, n, params, true);
          },
          onParamChange(sim, _id, params) {
            if (!sim) return;
            resetBeat1Samples(sim);
            drawBeat1Samples(sim, 10, params, false);
          }
        },
        steps: [
          {
            short: "从 $V(s)$ 到状态-动作价值 $Q(s,a)$",
            focus: "v2q",
            duration: 7.0,
            onEnter(sim, params) {
              params.eps = 0.20;
              params.gamma = 0.90;
              syncDockSlider(0, 0.20, "0.20");
              syncDockSlider(1, 0.90, "0.90");
              sim.qVals = B1_ACTIONS.map(a => a.defaultQ);
              sim.sampledIdx = 0;
              sim.guidedClock = 0;
              sim.guidedCliffShown = false;
            },
            caption: "第一步：没有环境转移概率 $p(s',r\\mid s,a)$ 时，仅知状态价值 $V(s)$ 无法算一步前瞻。改为直接为后继状态 $S_{t+1}$ 的四个动作 $\\{\\uparrow,\\downarrow,\\leftarrow,\\rightarrow\\}$ 维护状态-动作价值 $Q(S_{t+1}, a')$（分别为 $+0.8, -10.0, +0.4, +0.2$），即可直接比大小决策。"
          },
          {
            short: "Q-learning：离策略取最大目标",
            focus: "qlearn",
            duration: 7.0,
            onEnter(sim) {
              sim.pulseProg = 0;
              sim.guidedClock = 0;
            },
            caption: "第二步：Q-learning 采用离策略目标 $Y_Q = R_{t+1} + \\gamma \\max_{a'} Q(S_{t+1}, a')$，只沿最优分支 $\\uparrow$（$+0.8$）回传，完全忽略其余分支。即使行为策略仍有 $\\varepsilon = 0.20$ 的探索概率，悬崖分支 $-10.0$ 对 $Y_Q$ 的影响严格为零。"
          },
          {
            short: "SARSA 与期望 SARSA：计入探索风险",
            focus: "sarsa",
            duration: 7.5,
            onEnter(sim, params) {
              sim.guidedClock = 0;
              sim.guidedCliffShown = false;
              sim.sampleAccum = 0;
              recordB1Sample(sim, 0, params, false);
            },
            caption: "第三步：同策略方法必须为探索失足买单。期望 SARSA 按 $\\varepsilon$-贪心权重对全部四动作加权，单条悬崖分支（权重 $\\frac{\\varepsilon}{4}=0.05$，值 $-10.0$）即把期望目标平滑下拉；SARSA 每次仅抽样单个 $A_{t+1}$，一旦抽中悬崖便骤降至 $-10.0$，多次抽样均值 $\\bar{Y}_{\\mathrm{SARSA}}$ 收敛至 $Y_{\\mathrm{Exp}}$。"
          },
          {
            short: "自由调节 $\\varepsilon$ 与点击观察三目标差异",
            focus: "free",
            duration: 7.0,
            onEnter(sim) {
              sim.sampleAccum = 0;
            },
            caption: "第四步：自由探索模式已解锁。拖动探索率 $\\varepsilon$ 与折扣率 $\\gamma$，点击四张叶节点的 $\\pm$ 按钮修改 $Q(S_{t+1},a')$，或点击叶节点与“抽样 $A_{t+1}$”实时观察三种目标值在公共数轴上的分离与聚合。"
          }
        ],
        controls: [
          { id: "eps", type: "slider", label: "探索率 $\\varepsilon$", min: 0.00, max: 0.40, step: 0.02, default: 0.20 },
          { id: "gamma", type: "slider", label: "折扣率 $\\gamma$", min: 0.50, max: 0.99, step: 0.01, default: 0.90 },
          {
            id: "sample1", type: "button", label: "抽样 $A_{t+1}$", tone: "teal",
            onClick(_p, _sim, h) { h.step(1); }
          },
          {
            id: "sample30", type: "button", label: "抽样 30 次",
            onClick(_p, _sim, h) { h.step(30); }
          },
          {
            id: "resetQ", type: "button", label: "恢复默认 $Q$", tone: "gold",
            onClick(p, sim, h) {
              if (sim) {
                sim.qVals = B1_ACTIONS.map(a => a.defaultQ);
                resetBeat1Samples(sim);
                drawBeat1Samples(sim, 10, p, false);
              }
              h.rerender();
            }
          }
        ],
        render: renderBeat1
      },

      /* ==================== 节拍 2：算法 ==================== */
      {
        tag: "算法",
        shortTitle: "悬崖行走同屏仿真",
        title: "$4\\times 12$ 悬崖行走同屏仿真：SARSA vs Q-learning",
        core: "在相同 $\\varepsilon$-贪心探索下，Q-learning 学到贴崖最优路却频繁失足坠崖，SARSA 主动绕行上方安全路径取得更高在线回报",
        caption: "在标准 4×12 悬崖行走网格上实时运行同环境双智能体 SARSA 与 Q-learning，同步观察学习路径、访问密度与平滑回合回报曲线。",
        duration: 28.5,
        sim: {
          init: params => createBeat2Sim(params, 220),
          step: stepBeat2Sim,
          runBatch(sim, n, params) {
            if (!sim) return;
            runBeat2Episodes(sim, n, params);
            advanceBeat2LiveOneStep(sim, params);
          },
          onParamChange(sim, id, params) {
            if (!sim) return;
            if (id === "eps" || id === "alpha") {
              // 改变核心超参后平滑推进 60 局以即时体现新策略权衡
              runBeat2Episodes(sim, 60, params);
            }
          }
        },
        steps: [
          {
            short: "初始探索与坠崖惩罚 $r=-100$",
            focus: "init",
            duration: 7.0,
            onEnter(sim, params) {
              params.eps = 0.10;
              params.alpha = 0.30;
              params.densityView = "both";
              syncDockSlider(0, 0.10, "0.10");
              syncDockSlider(1, 0.30, "0.30");
              syncDockToggle(0, 0);
              const fresh = createBeat2Sim(params, 12);
              Object.assign(sim, fresh);
            },
            caption: "第一步：训练初期（前十余局），SARSA（青点 $\\mathrm{S}$）与 Q-learning（蓝点 $\\mathrm{Q}$）对环境一无所知。底部红色悬崖区任一失足都会立刻承受 $r = -100$ 重罚并送回起点 $\\mathrm{S}$，在线回合回报剧烈下探。"
          },
          {
            short: "Q-learning 锁定贴崖最短路",
            focus: "qedge",
            duration: 7.0,
            onEnter(sim, params) {
              params.eps = 0.10;
              params.densityView = "both";
              syncDockSlider(0, 0.10, "0.10");
              syncDockToggle(0, 0);
              if (sim.episode < 180) {
                runBeat2Episodes(sim, 180 - sim.episode, params);
              }
              sim.liveQ = cwInitLiveAgent(sim.liveRngQ, sim.Qq[0], params.eps);
            },
            caption: "第二步：约 $180$ 局后，Q-learning 的访问热图与蓝色路径已紧紧锁定第 $2$ 行贴崖最短路（无探索时回报 $-13$）。但在 $\\varepsilon = 0.10$ 在线执行时，贴崖 $10$ 格单趟坠崖风险高达 $22.4\\%$，不时触发红色坠崖脉冲，在线回报被拖在 $-45$ 上下。"
          },
          {
            short: "SARSA 学会绕行安全上路",
            focus: "sarsasafe",
            duration: 7.5,
            onEnter(sim, params) {
              if (sim.episode < 320) {
                runBeat2Episodes(sim, 320 - sim.episode, params);
              }
              sim.liveS = cwInitLiveAgent(sim.liveRngS, sim.Qs[0], params.eps);
            },
            caption: "第三步：同屏观察 SARSA（青色）：因更新式直接使用实际探索动作 $A'$，悬崖边估值被频繁坠崖拉低，SARSA 主动绕行第 $0$、$1$ 行安全顶路。右下密度条显示 SARSA 约八成步数落在安全上行，在线回报稳定在 $-25$ 左右，显著高于 Q-learning。"
          },
          {
            short: "自由调节探索率 $\\varepsilon$ 与快进 100 局",
            focus: "free",
            duration: 7.0,
            onEnter() {},
            caption: "第四步：自由实验模式。尝试将探索率 $\\varepsilon$ 拖至 $0.00$ 并点击“快进 100 局”，观察 Q-learning 的贴崖 $-13$ 最短路如何在零探索下反超 SARSA；也可切换热图视图查看各格贪心策略箭头。"
          }
        ],
        controls: [
          { id: "eps", type: "slider", label: "探索率 $\\varepsilon$", min: 0.00, max: 0.25, step: 0.01, default: 0.10 },
          { id: "alpha", type: "slider", label: "学习率 $\\alpha$", min: 0.10, max: 0.60, step: 0.05, default: 0.30 },
          {
            id: "densityView", type: "toggle", label: "密度视图",
            options: [
              { value: "both", label: "双算法同屏" },
              { value: "sarsa", label: "仅 SARSA" },
              { value: "q", label: "仅 Q-learning" }
            ],
            default: "both"
          },
          {
            id: "fast100", type: "button", label: "快进 100 局", tone: "teal",
            onClick(_p, _sim, h) { h.step(100); }
          },
          {
            id: "resetCW", type: "button", label: "重置训练", tone: "gold",
            onClick(p, sim, h) {
              if (sim) Object.assign(sim, createBeat2Sim(p, 10));
              h.rerender();
            }
          }
        ],
        render: renderBeat2
      },

      /* ==================== 节拍 3：证明 ==================== */
      {
        tag: "证明",
        shortTitle: "重要采样方差与加权",
        title: "离策略重要采样比 $\\rho_{t:T-1}$ 的乘积方差爆炸与加权修正",
        core: "连乘重要采样比 $\\rho_{t:T-1} = \\prod_{k=t}^{T-1}\\frac{\\pi(A_k\\mid S_k)}{b(A_k\\mid S_k)}$ 虽保持无偏，但方差随视界 $H$ 指数发散；加权重要采样用分母归一化抑方差",
        caption: "分步演示单步重要采样纠偏、多步连乘重尾方差爆炸，以及加权重要采样（WIS）通过分母动态归一化稳定收敛的完整机理。",
        duration: 28.5,
        sim: {
          init: params => createBeat3Sim(params, 72),
          step: stepBeat3Sim,
          runBatch(sim, n, params) {
            if (sim) runBeat3Batch(sim, n, params, true);
          },
          onParamChange(sim, _id, params) {
            if (!sim) return;
            resetBeat3Sim(sim, params);
            runBeat3Batch(sim, 60, params, true);
          }
        },
        steps: [
          {
            short: "单步重要采样比纠正分布偏差",
            focus: "single",
            duration: 6.5,
            onEnter(sim, params) {
              params.horizon = 1;
              params.ratio = 1.80;
              syncDockSlider(0, 1, "H = 1");
              syncDockSlider(1, 1.80, "1.80×");
              resetBeat3Sim(sim, params);
              runBeat3Batch(sim, 48, params, true);
            },
            caption: "第一步：视界 $H = 1$ 时仅乘单个似然比 $\\rho_0 = \\frac{\\pi(A_0\\mid S_0)}{b(A_0\\mid S_0)}$。虽然行为策略均值仅为 $v_b = 0.50$，加权后 $\\mathbb{E}_b[\\rho_0 G] = v_\\pi = 0.90$ 严格无偏，且单步理论方差仅 $0.6$，普通与加权估计都能平稳靠近真值。"
          },
          {
            short: "多步连乘诱发权重重尾爆炸",
            focus: "explode",
            duration: 7.5,
            onEnter(sim, params) {
              params.horizon = 7;
              params.ratio = 1.85;
              syncDockSlider(0, 7, "H = 7");
              syncDockSlider(1, 1.85, "1.85×");
              resetBeat3Sim(sim, params);
              runBeat3Batch(sim, 45, params, false);
              // 紧接演示一条真实的全对齐轨迹，直观呈现 1.85^7 ≈ 74.2 的连乘放大与右图红线尖峰
              drawBeat3One(sim, params, true);
            },
            caption: "第二步：拉长至 $H = 7$、$\\pi/b = 1.85$ 后，一旦所有 $7$ 步连续对齐，乘积瞬间放大为 $1.85^7 \\approx 74.2$，而绝大多数含探索步的轨迹权重塌缩至近 $0$。这种重尾分布令右图红色 OIS 曲线剧烈冲高尖峰，方差按 $(\\mathbb{E}_b[\\rho_k^2])^H - 1$ 指数发散。"
          },
          {
            short: "加权重要采样用分母归一化抑方差",
            focus: "wis",
            duration: 7.5,
            onEnter(sim, params) {
              if (params.horizon < 5) {
                params.horizon = 6;
                params.ratio = 1.80;
                syncDockSlider(0, 6, "H = 6");
                syncDockSlider(1, 1.80, "1.80×");
                resetBeat3Sim(sim, params);
                runBeat3Batch(sim, 60, params, false);
              }
              runBeat3Batch(sim, 35, params, true);
            },
            caption: "第三步：聚焦右侧青色加权重要采样（WIS）曲线 $\\hat{V}_{\\mathrm{WIS}} = \\frac{\\sum \\rho_i G_i}{\\sum \\rho_i}$。当重尾巨权 $r^H$ 到来时，它同时出现在分子与分母中被直接抵消，估计值严格有界在 $[0,1]$ 内；小样本虽偏向 $v_b$，随 $N$ 增大渐近无偏收向 $v_\\pi = 0.90$。"
          },
          {
            short: "自由调节视界 $H$ 与策略偏离度",
            focus: "free",
            duration: 7.0,
            onEnter() {},
            caption: "第四步：自由实验模式。在左侧画布直接拖动视界 $H$ 与偏离比 $\\pi/b$ 的双圆点，或点击链路中任意一步圆片切换对齐与探索状态，再点击“演示全对齐轨迹”与“采样 +50 局”检验 OIS 与 WIS 的方差鸿沟。"
          }
        ],
        controls: [
          { id: "horizon", type: "slider", label: "视界长度 $H$", min: 1, max: 10, step: 1, default: 6, format: v => "H = " + v },
          { id: "ratio", type: "slider", label: "策略偏离比 $\\pi/b$", min: 1.20, max: 2.30, step: 0.05, default: 1.80, format: v => Number(v).toFixed(2) + "×" },
          {
            id: "drawAligned", type: "button", label: "演示全对齐轨迹", tone: "gold",
            onClick(p, sim, h) {
              if (sim) drawBeat3One(sim, p, true);
              h.rerender();
            }
          },
          {
            id: "batch50", type: "button", label: "采样 +50 局", tone: "teal",
            onClick(_p, _sim, h) { h.step(50); }
          },
          {
            id: "resetIS", type: "button", label: "重新采样",
            onClick(p, sim, h) {
              if (sim) {
                resetBeat3Sim(sim, p);
                runBeat3Batch(sim, 40, p, true);
              }
              h.rerender();
            }
          }
        ],
        render: renderBeat3
      },

      /* ==================== 节拍 4：自测 ==================== */
      {
        tag: "自测",
        shortTitle: "随堂数学自测",
        title: "第 6 章随堂数学自测（单步离策略、最大化偏差与重要采样连乘）",
        core: "检验单步免重要性比率机理、定理 $6.2$ 最大化偏差符号与多步重要采样比 $\\rho_{t:T-1}$ 的连乘计算",
        caption: "完成本组 3 道随堂检验题，确认已掌握 Q-learning 离策略免比率原因、最大化偏差性质与多步重要采样连乘计算。",
        duration: 4.0,
        controls: [],
        render: renderBeat4,
        questions: [
          {
            type: "choice",
            prompt: "1. 为何单步 Q-learning 属于离策略控制算法，却不需要在更新式前乘重要采样比率 $\\rho_t = \\frac{\\pi(A_t\\mid S_t)}{b(A_t\\mid S_t)}$？",
            options: [
              "因为 Q-learning 更新的是已给定状态-动作对 $(S_t, A_t)$ 的条件期望，后继动作直接由 $\\max_{a'} Q(S_{t+1}, a')$ 替代，目标中不再包含未来由行为策略 $b$ 抽取的随机动作",
              "因为单步更新时行为策略 $b$ 与目标策略 $\\pi$ 的似然比恒等于 $1$",
              "因为 Q-learning 在训练阶段强制要求探索率 $\\varepsilon = 0$，因此本质上是同策略算法",
              "因为单步 TD 误差的方差恒为零，不需要任何离策略分布修正"
            ],
            answer: 0,
            explain: "估计状态-动作价值 $Q(s,a)$ 时当前动作 $A_t = a$ 已作为条件固定，单步最优目标 $R_{t+1} + \\gamma \\max_{a'} Q(S_{t+1}, a')$ 不依赖未来由行为策略 $b$ 抽出的动作，因此无需乘重要采样比率 $\\rho$；一旦扩展至多步离策略回报则必须进行比率纠偏。"
          },
          {
            type: "choice",
            prompt: "2. 关于最大化偏差与 Double Q-learning 解耦不等式（定理 $6.2$），下列哪一项陈述完全准确？",
            options: [
              "单表对含噪无偏估计取 $\\max_a$ 会由 Jensen 不等式产生正向高估偏差；独立双表解耦选择与估值可消除正向高估，当各动作真值不全相等时反而可能引入非正偏差（轻度低估）",
              "Double Q-learning 在任意有限 MDP 中对最优状态-动作价值都严格无偏",
              "只要动作分支数 $K$ 足够大，单表取 $\\max_a$ 的正负噪声就会相互抵消从而消除高估",
              "Double Q-learning 通过把两张表的最大值直接相加取均值来避免高估"
            ],
            answer: 0,
            explain: "由 Jensen 不等式，$\\mathbb{E}[\\max_a \\hat{Q}(s,a)] \\ge \\max_a q(s,a)$ 必然引入系统性正向高估；独立双表给出 $\\mathbb{E}[Q^J(s, \\arg\\max_a Q^I(s,a))] = \\sum_a \\Pr(A^\\star = a)\\, q(s,a) \\le \\max_a q(s,a)$，从而彻底消除正向高估并在存在误选概率时略偏保守。"
          },
          {
            type: "number",
            prompt: "3. 在某条 $3$ 步离策略轨迹后缀 $(t, t+1, t+2)$ 上，目标策略 $\\pi$ 选中所观测动作的概率依次为 $0.8$、$0.9$、$0.75$，行为策略 $b$ 选中这些动作的概率依次为 $0.4$、$0.6$、$0.5$。求轨迹重要采样比率 $\\rho_{t:t+2} = \\prod_{k=t}^{t+2} \\frac{\\pi(A_k\\mid S_k)}{b(A_k\\mid S_k)}$ 的精确值。",
            answer: 4.5,
            tol: 0.02,
            explain: "逐项相除再连乘：$\\rho_{t:t+2} = \\frac{0.8}{0.4} \\times \\frac{0.9}{0.6} \\times \\frac{0.75}{0.5} = 2 \\times 1.5 \\times 1.5 = 4.5$。仅 $3$ 步就将单条轨迹权重放大至 $4.5$ 倍，长视界下连乘极易诱发普通重要采样方差指数发散。"
          }
        ]
      }
    ]
  });
})();
