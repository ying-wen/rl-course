/* ==========================================================================
   第 18 章：部分可观测、信念状态与预测状态表示 PSR (v2.1 分步引导与离线 KaTeX 版)
   4 节拍交互式矢量动画 · 严格对齐 Slides v2.1 Academic Blue 视觉语言
   统一数学记号：观测混叠纤维、信念单纯形 Δ(S)、贝叶斯滤子、PWLC α-向量、PSR Hankel 秩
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
     核心数学引擎 1：节拍 2 三态 POMDP 信念单纯形 Δ(S) 两阶段贝叶斯滤子
     ======================================================================== */
  const TRANS_MAT = {
    probe: [
      [0.84, 0.08, 0.08],
      [0.08, 0.84, 0.08],
      [0.08, 0.08, 0.84]
    ],
    explore: [
      [0.30, 0.60, 0.10],
      [0.10, 0.30, 0.60],
      [0.60, 0.10, 0.30]
    ]
  };

  function normalizeSimplex(b, minFloor) {
    const eps = minFloor === undefined ? 0 : minFloor;
    const c = [
      Math.max(eps, isFinite(b[0]) ? b[0] : 1 / 3),
      Math.max(eps, isFinite(b[1]) ? b[1] : 1 / 3),
      Math.max(eps, isFinite(b[2]) ? b[2] : 1 / 3)
    ];
    const sum = c[0] + c[1] + c[2] || 1;
    return [c[0] / sum, c[1] / sum, c[2] / sum];
  }

  function bayesStep3(b, action, obsIdx, pObs) {
    const Pmat = TRANS_MAT[action === "explore" ? "explore" : "probe"];
    const bMinus = [0, 0, 0];
    for (let sp = 0; sp < 3; sp++) {
      for (let s = 0; s < 3; s++) {
        bMinus[sp] += Pmat[s][sp] * b[s];
      }
    }
    const pOther = (1 - pObs) / 2;
    const like = [0, 1, 2].map(sp => (sp === obsIdx ? pObs : pOther));
    const unnorm = [0, 1, 2].map(sp => like[sp] * bMinus[sp]);
    const Z = unnorm[0] + unnorm[1] + unnorm[2] || 1e-9;
    const bNext = [unnorm[0] / Z, unnorm[1] / Z, unnorm[2] / Z];
    return { bMinus, like, Z, bNext };
  }

  function entropyBits(b) {
    let h = 0;
    for (let i = 0; i < b.length; i++) {
      if (b[i] > 1e-12) h -= b[i] * Math.log2(b[i]);
    }
    return h;
  }

  function replayBayesHistory(prior, events, pObs) {
    const p0 = normalizeSimplex(prior, 0.001);
    const states = [p0];
    const records = [];
    const entropyTrack = [{ label: "b_0", h: entropyBits(p0), stage: "post" }];
    let cur = p0;
    for (let i = 0; i < events.length; i++) {
      const ev = events[i];
      const res = bayesStep3(cur, ev.action, ev.obs, pObs);
      records.push({
        idx: i + 1,
        action: ev.action,
        obs: ev.obs,
        bPrev: cur,
        bMinus: res.bMinus,
        like: res.like,
        Z: res.Z,
        bNext: res.bNext,
        hPrev: entropyBits(cur),
        hMinus: entropyBits(res.bMinus),
        hNext: entropyBits(res.bNext)
      });
      entropyTrack.push({ label: `b_${i + 1}^-`, h: entropyBits(res.bMinus), stage: "pred" });
      entropyTrack.push({ label: `b_${i + 1}`, h: entropyBits(res.bNext), stage: "post" });
      states.push(res.bNext);
      cur = res.bNext;
    }
    return { states, records, entropyTrack };
  }

  /* ========================================================================
     核心数学引擎 2：节拍 3 老虎 POMDP PWLC α-向量与 4×4 PSR Hankel 低秩矩阵
     ======================================================================== */
  // 隐态 s_L（虎在左门、宝在右门，坐标 b = b(s_L) ∈ [0,1]）与 s_R（虎在右门、宝在左门）
  // 奖励设定：开对门得 +10，遇虎得 -20，先倾听付出成本 -1，听觉准确度 p_obs ∈ [0.55, 0.95]
  function computeTigerPWLC(b, pListen) {
    const p = clampVal(pListen, 0.55, 0.95);
    const q = 1 - p;
    // α_L = (-20, +10) => V_L(b) = -20*b + 10*(1 - b) = 10 - 30*b
    // α_R = (+10, -20) => V_R(b) = +10*b - 20*(1 - b) = 30*b - 20
    // α_listen = (v_listen, v_listen), 其中 v_listen = -1 + p*(+10) + q*(-20) = 30*p - 21
    const vListen = 30 * p - 21;
    const vLeft = 10 - 30 * b;
    const vRight = 30 * b - 20;
    const vNoListen = Math.max(vLeft, vRight);
    const vStar = Math.max(vLeft, vRight, vListen);

    // 切换阈值：10 - 30*b1 = vListen => b1 = (10 - vListen)/30；b2 = 1 - b1
    const bSwitchL = clampVal((10 - vListen) / 30, 0, 0.5);
    const bSwitchR = clampVal(1 - bSwitchL, 0.5, 1);

    let activeId = "listen";
    if (vLeft >= vRight && vLeft >= vListen) activeId = "left";
    else if (vRight >= vLeft && vRight >= vListen) activeId = "right";

    // Jensen 信息价值：先倾听后按贝叶斯后验 b^+ / b^- 执行最优开门（不含倾听成本 -1）
    const zPlus = p * b + q * (1 - b);
    const zMinus = q * b + p * (1 - b);
    const bPlus = zPlus > 1e-9 ? (p * b) / zPlus : b;
    const bMinus = zMinus > 1e-9 ? (q * b) / zMinus : b;
    const vAtPlus = Math.max(10 - 30 * bPlus, 30 * bPlus - 20);
    const vAtMinus = Math.max(10 - 30 * bMinus, 30 * bMinus - 20);
    const expPostV1 = zPlus * vAtPlus + zMinus * vAtMinus;
    const voiGross = Math.max(0, expPostV1 - vNoListen);
    const voiNet = expPostV1 - 1 - vNoListen;

    return {
      p, q, vListen, vLeft, vRight, vNoListen, vStar,
      bSwitchL, bSwitchR, activeId,
      zPlus, zMinus, bPlus, bMinus, vAtPlus, vAtMinus, expPostV1, voiGross, voiNet
    };
  }

  function computeTigerHankel(pListen) {
    const p = clampVal(pListen, 0.55, 0.95);
    const q = 1 - p;
    // 4 条可达历史 h_1..h_4 诱导的 4 个不同隐态信念 b(s_L | h_i)
    const b4 = (p * p) / (p * p + q * q);
    const histories = [
      { id: 0, tex: "h_1 = \\varnothing", desc: "初始先验", b: 0.50 },
      { id: 1, tex: "h_2 = (o_{\\mathrm{L}})", desc: "听见左声", b: p },
      { id: 2, tex: "h_3 = (o_{\\mathrm{R}})", desc: "听见右声", b: q },
      { id: 3, tex: "h_4 = (o_{\\mathrm{L}},o_{\\mathrm{L}})", desc: "连听两左", b: b4 }
    ];

    // 4 项可执行未来检验 t_1..t_4：前两项构成核心检验基 Q = {q_1, q_2}
    // u_j = [P(t_j | s_L), P(t_j | s_R)]
    const uList = [
      [p, q],         // q_1 = t_1: (听, 左声)
      [q, p],         // q_2 = t_2: (听, 右声)
      [p * p, q * q], // t_3: (听, 左; 听, 左)
      [1.0, 0.0]      // t_4: (开右门, 得宝)
    ];

    // 精确线性读出权重 m_t，使 u_t = m_1 u_1 + m_2 u_2
    const denom = 2 * p - 1;
    const weights = [
      [1.0, 0.0],
      [0.0, 1.0],
      [p * p - p + 1, p * p - p],
      [p / denom, -q / denom]
    ];

    const tests = [
      { id: 0, tex: "q_1", fullTex: "t_1\\,(\\text{听见左})", isCore: true, u: uList[0], m: weights[0] },
      { id: 1, tex: "q_2", fullTex: "t_2\\,(\\text{听见右})", isCore: true, u: uList[1], m: weights[1] },
      { id: 2, tex: "t_3", fullTex: "t_3\\,(\\text{连听两左})", isCore: false, u: uList[2], m: weights[2] },
      { id: 3, tex: "t_4", fullTex: "t_4\\,(\\text{开右见宝})", isCore: false, u: uList[3], m: weights[3] }
    ];

    // 构造 4×4 Hankel 矩阵 H_{i,j} = P(t_j | h_i) = b_i * u_j[0] + (1 - b_i) * u_j[1]
    const H = histories.map(h =>
      tests.map(t => h.b * t.u[0] + (1 - h.b) * t.u[1])
    );

    // 精确求秩-2 矩阵 H = B * U 的 4 个奇异值（G_B = B^T B, G_U = U U^T，2×2 特征值）
    let gb00 = 0, gb01 = 0, gb11 = 0;
    histories.forEach(h => {
      const a = h.b, c = 1 - h.b;
      gb00 += a * a; gb01 += a * c; gb11 += c * c;
    });
    let gu00 = 0, gu01 = 0, gu11 = 0;
    uList.forEach(u => {
      gu00 += u[0] * u[0]; gu01 += u[0] * u[1]; gu11 += u[1] * u[1];
    });
    const m00 = gb00 * gu00 + gb01 * gu01;
    const m01 = gb00 * gu01 + gb01 * gu11;
    const m10 = gb01 * gu00 + gb11 * gu01;
    const m11 = gb01 * gu01 + gb11 * gu11;
    const tr = m00 + m11;
    const det = m00 * m11 - m01 * m10;
    const disc = Math.sqrt(Math.max(0, tr * tr - 4 * det));
    const sig1 = Math.sqrt(Math.max(0, (tr + disc) / 2));
    const sig2 = Math.sqrt(Math.max(0, (tr - disc) / 2));

    return { histories, tests, H, singulars: [sig1, sig2, 0, 0] };
  }

  /* ========================================================================
     注册第 18 章交互动画课 (v2.1)
     ======================================================================== */
  window.RLMorph.register({
    id: "ch18",
    num: 18,
    title: "部分可观测、信念状态与预测状态表示 PSR",
    subtitle: "以 T-迷宫剖析观测混叠与无记忆策略失灵，在三维信念单纯形上实时演练贝叶斯滤子，并结合分段线性凸上包络与 Hankel 低秩分解贯通 POMDP 与预测状态表示。",
    takeaway: "部分可观测环境中不同隐状态发出相同观测，致使无记忆策略承受不可约预测误差与次优控制损失。贝叶斯信念状态是连续单纯形上的信息充分统计量，有限期最优价值构成 α-向量分段线性凸上包络并确立非负信息价值；预测状态表示依托 Hankel 矩阵低秩分解，无需命名隐状态即可纯由可观测检验概率构建自递推状态。",
    tags: ["观测混叠", "信念单纯形", "贝叶斯滤子", "PWLC 凸包络", "PSR Hankel 秩"],
    footer: "第 18 章 · 部分可观测、信念状态与预测状态表示 PSR（对齐课程教材第 18 章记号与定理）",

    beats: [
      /* ====================================================================
         节拍 1（概念）：T-迷宫观测混叠：相同观测背后的隐态歧义
         ==================================================================== */
      {
        tag: "概念",
        shortTitle: "T-迷宫观测混叠",
        title: "T-迷宫观测混叠：相同观测背后的隐态歧义",
        core: "不同线索沿走廊汇入同一岔口观测 $o_{\\mathrm{junction}}$，无记忆策略 $\\pi(a\\mid o)$ 成功率上限仅 $50\\%$，信念 $b_t$ 达 $100\\%$",
        caption: "依次对照世界 A 与世界 B 中无记忆策略与信念策略在空白走廊中的行为，观察右侧观测混叠纤维映射与不可约回报间隙，再自由切换世界或拖动转向概率。",
        footer: "第 18 章 · 18.1 观测混叠（Observation Aliasing）与信息充分状态必要性",
        steps: [
          {
            short: "世界 A：线索“上”与空白走廊",
            focus: "worldA",
            duration: 7.0,
            caption: "先看隐藏世界 A（起点线索为“上”，北支奖励 $+4$、南支惩罚 $-1$）。进入走廊后三格均发出完全相同的观测 $o_{\\mathrm{corridor}}$：上方无记忆智能体立刻遗忘起点线索，下方信念智能体则将 $b_t=(1,0)$ 沿走廊完整保留至岔口。",
            onEnter(sim, params) {
              sim.stepFocus = "worldA";
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.walkT = 0;
              params.world = "north";
              params.piUp = 0.50;
              sim.dispPi = 0.50;
              syncDockToggle(0, 0);
              syncDockSlider(0, 0.50, "0.50");
            }
          },
          {
            short: "世界 B：相同岔口下的隐态歧义",
            focus: "worldB",
            duration: 7.0,
            caption: "切换至隐藏世界 B（起点线索为“下”，奖励改在南支 $+4$）。抵达 T 形岔口时，传感器发出的观测依然是完全相同的 $o_{\\mathrm{junction}}$：无记忆策略 $\\pi(a\\mid o)$ 被迫输出与世界 A 相同的动作分布，而信念策略凭 $b_t=(0,1)$ 精准转向南支。",
            onEnter(sim, params) {
              sim.stepFocus = "worldB";
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.walkT = 0;
              params.world = "south";
              params.piUp = 0.50;
              sim.dispPi = 0.50;
              syncDockToggle(0, 1);
              syncDockSlider(0, 0.50, "0.50");
            }
          },
          {
            short: "混叠纤维与不可约控制间隙",
            focus: "fiber",
            duration: 7.2,
            caption: "聚焦右侧：两个不同隐状态 $s_{\\mathrm{J}}^{(A)}$ 与 $s_{\\mathrm{J}}^{(B)}$ 坍缩至同一观测纤维 $o_{\\mathrm{junction}}$。无论如何调节无记忆选上概率 $p = \\pi(\\text{上}\\mid o_{\\mathrm{junction}})$，两世界期望回报恒被锁死在 $+1.50$（成功率上限 $50\\%$），相对信念最优 $+4.00$ 存在不可约间隙 $2.50$。",
            onEnter(sim, params) {
              sim.stepFocus = "fiber";
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.walkT = 1.0;
              sim.dispPi = 0.15;
              params.piUp = 0.15;
              syncDockSlider(0, 0.15, "0.15");
            }
          },
          {
            short: "自由切换世界与拖动转向概率",
            focus: "free",
            duration: 6.8,
            caption: "自由探索模式：直接点击左侧舞台的“世界 A / 世界 B”或起点格切换隐藏线索，也可在右下方曲线上左右拖动 $p$ 手柄，验证任何无记忆策略都无法突破 $50\\%$ 期望成功率上限。",
            onEnter(sim, params) {
              sim.stepFocus = "free";
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.walkT = 0;
              sim.dispPi = params.piUp;
            }
          }
        ],
        controls: [
          {
            id: "world",
            type: "toggle",
            label: "隐藏世界",
            options: [
              { value: "north", label: "世界 A：线索“上”（北支 $+4$）" },
              { value: "south", label: "世界 B：线索“下”（南支 $+4$）" }
            ],
            default: "north"
          },
          {
            id: "piUp",
            type: "slider",
            label: "无记忆 $\\pi(\\text{上}\\mid o_{\\mathrm{junction}})$",
            min: 0.00, max: 1.00, step: 0.05, default: 0.50,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "flipWorld",
            type: "button",
            label: "切换世界 A / B",
            tone: "teal",
            onClick(p, sim, h) {
              p.world = p.world === "north" ? "south" : "north";
              syncDockToggle(0, p.world === "north" ? 0 : 1);
              if (sim) { sim.userOverride = true; sim.walkT = 0; }
              h.rerender();
            }
          },
          {
            id: "replay",
            type: "button",
            label: "重走走廊轨迹",
            onClick(p, sim, h) {
              if (sim) { sim.walkT = 0; }
              h.rerender();
            }
          }
        ],
        sim: {
          init(params) {
            return {
              stepFocus: "worldA",
              stepClock: 0,
              walkT: 0,
              dispPi: params.piUp,
              userOverride: false
            };
          },
          step(sim, dt, params, stepInfo) {
            if (!sim) return;
            const safeDt = Math.min(0.06, Math.max(0.001, dt));
            const focus = (stepInfo && stepInfo.stepFocus) || sim.stepFocus || "free";
            sim.stepFocus = focus;
            sim.stepClock += safeDt;

            if (sim.walkT < 1) {
              sim.walkT = clampVal(sim.walkT + safeDt / 4.4, 0, 1);
            }

            if (!sim.userOverride && focus === "fiber") {
              // 0..2.8s 从 0.15 平滑移到 0.85；2.8..5.6s 回到 0.50；5.6..7.2s 停驻
              let tgt = 0.50;
              if (sim.stepClock < 2.8) {
                const u = clampVal(sim.stepClock / 2.8, 0, 1);
                const e = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
                tgt = 0.15 + 0.70 * e;
              } else if (sim.stepClock < 5.4) {
                const u = clampVal((sim.stepClock - 2.8) / 2.6, 0, 1);
                const e = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
                tgt = 0.85 - 0.35 * e;
              }
              sim.dispPi = tgt;
              const snapped = Math.round(tgt * 20) / 20;
              if (Math.abs(params.piUp - snapped) > 0.01) {
                params.piUp = snapped;
                syncDockSlider(0, snapped, snapped.toFixed(2));
              }
            } else {
              sim.dispPi += (params.piUp - sim.dispPi) * Math.min(1, safeDt * 8);
            }
          },
          onParamChange(sim, key, params) {
            if (!sim) return;
            if (key === "piUp") {
              sim.userOverride = true;
              sim.dispPi = params.piUp;
            } else if (key === "world") {
              sim.userOverride = true;
              sim.walkT = 0;
            }
          }
        },
        render(g, progress, params, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const isThumb = !!ctx.isThumbnail;
          const sim = ctx.sim || { stepFocus: "free", stepClock: 4, walkT: 1, dispPi: params.piUp, userOverride: true };
          const stepFocus = isThumb ? "free" : (ctx.stepFocus || sim.stepFocus || "free");
          const hKey = ctx.hoverKey || null;

          const isNorth = params.world === "north";
          const piUp = clampVal(isThumb ? 0.50 : sim.dispPi, 0, 1);
          const walkT = isThumb ? 0.92 : clampVal(sim.walkT, 0, 1);

          const isFiber = stepFocus === "fiber";
          const isWorldStep = stepFocus === "worldA" || stepFocus === "worldB";
          const leftOpacity = isFiber && !hKey ? 0.52 : 1.0;
          const rightOpacity = isWorldStep && !hKey ? 0.56 : 1.0;

          /* ---------- 左侧开放舞台：交互式双轨 T-迷宫对比 (x: 52..880) ---------- */
          const lg = S.el("g", { opacity: leftOpacity });
          g.appendChild(lg);

          S.richText(lg, {
            x: 54, y: 154, w: 470, h: 34,
            text: "交互式 T-迷宫：相同走廊观测下的双策略对照",
            fontSize: 18.2, weight: 800, color: P.navy
          });

          // 舞台直接可点击世界切换胶囊（世界 A vs 世界 B）
          const btnA = mathPill(lg, S, {
            x: 702, y: 171, w: 164, h: 28, anchor: "end",
            text: isNorth ? "● 世界 A：线索“上”" : "○ 世界 A：线索“上”",
            color: isNorth ? P.brand : P.muted,
            bg: isNorth ? P.pale : "#F8FAFC",
            fontSize: 12.6, strokeOpacity: isNorth ? 0.95 : 0.35
          });
          S.clickable(btnA, () => {
            params.world = "north";
            sim.userOverride = true;
            sim.walkT = 0;
            syncDockToggle(0, 0);
            if (ctx.rerender) ctx.rerender();
          });

          const btnB = mathPill(lg, S, {
            x: 874, y: 171, w: 164, h: 28, anchor: "end",
            text: !isNorth ? "● 世界 B：线索“下”" : "○ 世界 B：线索“下”",
            color: !isNorth ? P.gold : P.muted,
            bg: !isNorth ? P.goldPale : "#F8FAFC",
            fontSize: 12.6, strokeOpacity: !isNorth ? 0.95 : 0.35
          });
          S.clickable(btnB, () => {
            params.world = "south";
            sim.userOverride = true;
            sim.walkT = 0;
            syncDockToggle(0, 1);
            if (ctx.rerender) ctx.rerender();
          });

          // 绘制一条完整的 T-迷宫泳道（mode = "reactive" | "belief"）
          function drawTMazeLane(yTop, mode) {
            const isBelief = mode === "belief";
            const laneH = 262;
            const accent = isBelief ? P.teal : P.red;
            const pale = isBelief ? P.tealPale : P.redPale;
            const laneHot = (isBelief && (hKey === "belief" || hKey === "opt")) ||
                            (!isBelief && (hKey === "loss" || hKey === "fiber"));
            const laneDim = hKey && !laneHot && hKey !== "fiber";

            const laneG = S.el("g", { opacity: laneDim ? 0.42 : 1 });
            lg.appendChild(laneG);

            // 外框容器
            laneG.appendChild(S.el("rect", {
              x: 54, y: yTop, width: 820, height: laneH, rx: 12,
              fill: P.white, stroke: laneHot ? accent : "#CBD5E1",
              "stroke-width": laneHot ? 2.0 : 1.25
            }));

            // 泳道标题栏
            laneG.appendChild(S.el("rect", {
              x: 54, y: yTop, width: 6, height: laneH, rx: 3, fill: accent
            }));
            S.richText(laneG, {
              x: 72, y: yTop + 10, w: 460, h: 28,
              text: isBelief
                ? "（2）信念/记忆策略 $\\pi(a\\mid b_t)$ · 跨走廊保留线索"
                : "（1）无记忆反应策略 $\\pi(a\\mid o)$ · 仅读取当前观测",
              fontSize: 15.2, weight: 800, color: accent
            });

            // 右上角结果状态胶囊
            const pWinThisWorld = isBelief ? 1.0 : (isNorth ? piUp : 1 - piUp);
            const avgSuccess = isBelief ? 100 : 50;
            const avgReturn = isBelief ? "+4.00" : "+1.50";
            mathPill(laneG, S, {
              x: 860, y: yTop + 23, w: 288, h: 26, anchor: "end",
              text: isBelief
                ? `期望成功率 $${avgSuccess}\\%$ · 回报 $${avgReturn}$`
                : `平均成功率上限 $${avgSuccess}\\%$ · 期望 $${avgReturn}$`,
              color: accent, bg: pale, fontSize: 12.2
            });

            // T-迷宫网格几何：4 个水平格（起点、走廊1、走廊2、T岔口）+ 上下分支（北支、南支）
            const cw = 112, ch = 60;
            const x0 = 84;
            const yMid = yTop + 120;
            const yNorth = yMid - ch - 8;
            const ySouth = yMid + ch + 8;

            const cueWorldCol = isNorth ? P.brand : P.gold;
            const cueWorldBg = isNorth ? P.pale : P.goldPale;

            const cells = [
              {
                x: x0, y: yMid, kind: "start",
                title: isNorth ? "起点：线索↑" : "起点：线索↓",
                obsTex: isNorth ? "o_0 = \\text{“上”}" : "o_0 = \\text{“下”}",
                fill: cueWorldBg, stroke: cueWorldCol
              },
              {
                x: x0 + cw + 8, y: yMid, kind: "corr",
                title: "走廊 1",
                obsTex: "o_{\\mathrm{corridor}}",
                fill: "#F8FAFC", stroke: "#94A3B8"
              },
              {
                x: x0 + 2 * (cw + 8), y: yMid, kind: "corr",
                title: "走廊 2",
                obsTex: "o_{\\mathrm{corridor}}",
                fill: "#F8FAFC", stroke: "#94A3B8"
              },
              {
                x: x0 + 3 * (cw + 8), y: yMid, kind: "junc",
                title: "T 形岔口",
                obsTex: "o_{\\mathrm{junction}}",
                fill: hKey === "fiber" ? P.redPale : (isBelief ? P.tealPale : P.redPale),
                stroke: hKey === "fiber" ? P.red : accent
              },
              {
                x: x0 + 3 * (cw + 8), y: yNorth, kind: "north",
                title: isNorth ? "北支（目标）" : "北支（误入）",
                obsTex: isNorth ? "R = +4" : "R = -1",
                fill: isNorth ? P.greenPale : P.redPale,
                stroke: isNorth ? P.green : P.red
              },
              {
                x: x0 + 3 * (cw + 8), y: ySouth, kind: "south",
                title: !isNorth ? "南支（目标）" : "南支（误入）",
                obsTex: !isNorth ? "R = +4" : "R = -1",
                fill: !isNorth ? P.greenPale : P.redPale,
                stroke: !isNorth ? P.green : P.red
              }
            ];

            cells.forEach(c => {
              const cellG = S.el("g");
              cellG.appendChild(S.el("rect", {
                x: c.x, y: c.y, width: cw, height: ch, rx: 8,
                fill: c.fill, stroke: c.stroke, "stroke-width": c.kind === "junc" ? 2.2 : 1.5
              }));
              S.richText(cellG, {
                x: c.x + 4, y: c.y + 7, w: cw - 8, h: 22,
                text: c.title, fontSize: 12.6, weight: 800, color: P.navy, align: "center"
              });
              S.tex(cellG, {
                x: c.x + 4, y: c.y + 31, w: cw - 8, h: 26,
                tex: c.obsTex, fontSize: 12.6,
                color: c.kind === "corr" ? P.muted : c.stroke, align: "center"
              });
              // 点击起点或出口可直接切换隐藏世界 A/B
              if (c.kind === "start" || c.kind === "north" || c.kind === "south") {
                S.clickable(cellG, () => {
                  params.world = c.kind === "north" ? "north" : (c.kind === "south" ? "south" : (isNorth ? "south" : "north"));
                  sim.userOverride = true;
                  sim.walkT = 0;
                  syncDockToggle(0, params.world === "north" ? 0 : 1);
                  if (ctx.rerender) ctx.rerender();
                });
              }
              laneG.appendChild(cellG);
            });

            // 走廊连接小箭头
            for (let k = 0; k < 3; k++) {
              const ax1 = x0 + k * (cw + 8) + cw + 1;
              const ax2 = ax1 + 6;
              laneG.appendChild(S.el("line", {
                x1: ax1, y1: yMid + ch / 2, x2: ax2, y2: yMid + ch / 2,
                stroke: "#94A3B8", "stroke-width": 2
              }));
            }

            // 智能体平滑行走轨迹（4 段：0->1->2->3->分支）
            const jx = x0 + 3 * (cw + 8) + cw / 2;
            const jy = yMid + ch / 2;
            const yGoalNorth = yNorth + ch / 2;
            const yGoalSouth = ySouth + ch / 2;

            // 无记忆策略按 piUp 展示：若 piUp >= 0.5 倾向北支、否则倾向南支（piUp=0.5 在岔口展示双分支随机猜测）
            const reactiveChoseNorth = piUp > 0.501 ? true : (piUp < 0.499 ? false : !isNorth);
            const targetY = isBelief
              ? (isNorth ? yGoalNorth : yGoalSouth)
              : (reactiveChoseNorth ? yGoalNorth : yGoalSouth);

            const wayPts = [
              [x0 + cw / 2, jy],
              [x0 + (cw + 8) + cw / 2, jy],
              [x0 + 2 * (cw + 8) + cw / 2, jy],
              [jx, jy],
              [jx + cw / 2 + 16, targetY]
            ];

            // 轨迹引导线
            const segF = walkT * 4;
            const segI = Math.min(3, Math.floor(segF));
            const segU = segF - segI;
            const ax = segI === 3 ? S.lerp(jx, jx + cw / 2 + 16, Math.max(0, (segU - 0.55) / 0.45)) : S.lerp(wayPts[segI][0], wayPts[segI + 1][0], segU);
            const ay = segI === 3 ? S.lerp(jy, targetY, Math.min(1, segU / 0.65)) : S.lerp(wayPts[segI][1], wayPts[segI + 1][1], segU);

            const trailPts = wayPts.slice(0, Math.min(segI + 1, 4));
            if (segI === 3 && segU > 0.55) trailPts.push([jx, targetY]);
            trailPts.push([ax, ay]);
            const trailD = trailPts.map((pt, i) => `${i === 0 ? "M" : "L"} ${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`).join(" ");
            laneG.appendChild(S.el("path", {
              d: trailD, fill: "none", stroke: accent,
              "stroke-width": 3.2, "stroke-dasharray": isBelief ? undefined : "6 4",
              "stroke-linecap": "round", opacity: 0.72
            }));

            // 无记忆策略在岔口处显示上下转向概率分配箭头（标注置于上下分支左侧空白区，零碰撞）
            if (!isBelief && walkT > 0.65) {
              const probOp = clampVal((walkT - 0.65) / 0.25, 0, 1);
              laneG.appendChild(S.el("line", {
                x1: jx - 24, y1: yMid + 4, x2: jx - 24, y2: yNorth + ch - 4,
                stroke: P.brand, "stroke-width": 2.2, "stroke-dasharray": "4 3",
                "marker-end": "url(#arr-brand)", opacity: probOp
              }));
              laneG.appendChild(S.el("line", {
                x1: jx - 24, y1: yMid + ch - 4, x2: jx - 24, y2: ySouth + 4,
                stroke: P.gold, "stroke-width": 2.2, "stroke-dasharray": "4 3",
                "marker-end": "url(#arr-gold)", opacity: probOp
              }));
              S.mathLabel(laneG, {
                x: x0 + 3 * (cw + 8) - 8, y: yNorth + ch / 2,
                tex: `p=${piUp.toFixed(2)}`, size: 11.8, color: P.brand, anchor: "end", w: 72, h: 20, opacity: probOp
              });
              S.mathLabel(laneG, {
                x: x0 + 3 * (cw + 8) - 8, y: ySouth + ch / 2,
                tex: `1-p=${(1 - piUp).toFixed(2)}`, size: 11.8, color: P.gold, anchor: "end", w: 86, h: 20, opacity: probOp
              });
            }

            // 智能体圆点
            laneG.appendChild(S.el("circle", {
              cx: ax, cy: ay, r: 17, fill: accent, "fill-opacity": 0.18
            }));
            laneG.appendChild(S.el("circle", {
              cx: ax, cy: ay, r: 11.5, fill: accent, stroke: P.white, "stroke-width": 2.4
            }));
            S.tex(laneG, {
              x: ax - 11, y: ay - 11, w: 22, h: 22,
              tex: isBelief ? "b_t" : "\\pi", fontSize: 11.2, color: P.white, align: "center"
            });

            // 右侧内部状态寄存器面板（放在 T-迷宫右侧空白处 x: 584..860）
            const regX = 588, regY = yTop + 48, regW = 272, regH = 198;
            laneG.appendChild(S.el("rect", {
              x: regX, y: regY, width: regW, height: regH, rx: 10,
              fill: "#F8FAFC", stroke: "#CBD5E1", "stroke-width": 1.15
            }));

            const inStart = segI === 0 && segU < 0.45;
            const curObsTex = inStart
              ? (isNorth ? "o_0 = \\text{“上”}" : "o_0 = \\text{“下”}")
              : (segI < 3 ? "o_t = o_{\\mathrm{corridor}}" : "o_t = o_{\\mathrm{junction}}");

            S.richText(laneG, {
              x: regX + 12, y: regY + 10, w: regW - 24, h: 24,
              text: "当前内部信息状态", fontSize: 13.2, weight: 800, color: P.navy
            });
            S.tex(laneG, {
              x: regX + 12, y: regY + 36, w: regW - 24, h: 28,
              tex: `\\text{当前观测：}\\;${curObsTex}`,
              fontSize: 13.0, color: P.slate, align: "left",
              bg: P.white, border: "#E2E8F0", rx: 6
            });

            if (isBelief) {
              const bVecTex = isNorth ? "(1.00,\\;0.00)" : "(0.00,\\;1.00)";
              S.tex(laneG, {
                x: regX + 12, y: regY + 72, w: regW - 24, h: 32,
                tex: `b_t = ${bVecTex}`,
                fontSize: 14.5, color: P.teal, align: "center",
                bg: P.tealPale, border: P.teal, rx: 7
              });
              S.richText(laneG, {
                x: regX + 12, y: regY + 114, w: regW - 24, h: 74,
                text: `穿越空白走廊时，$b_t$ 忠实锁存起点线索“${isNorth ? "上" : "下"}”；抵达岔口仍精准转向${isNorth ? "北支" : "南支"}，稳定获得 $+4.00$。`,
                fontSize: 12.6, weight: 600, color: P.ink, lineHeight: 1.44
              });
            } else {
              const memTex = inStart
                ? (isNorth ? "\\text{仅见 } o_0 = \\text{“上”}" : "\\text{仅见 } o_0 = \\text{“下”}")
                : "\\text{无记忆：线索已丢失}";
              S.tex(laneG, {
                x: regX + 12, y: regY + 72, w: regW - 24, h: 32,
                tex: memTex,
                fontSize: 13.4, color: inStart ? cueWorldCol : P.red, align: "center",
                bg: inStart ? cueWorldBg : P.redPale, border: inStart ? cueWorldCol : P.red, rx: 7
              });
              const rThisWorld = 5 * pWinThisWorld - 1;
              S.richText(laneG, {
                x: regX + 12, y: regY + 114, w: regW - 24, h: 74,
                text: `当前世界胜率 $${(pWinThisWorld * 100).toFixed(0)}\\%$（期望 $${fmtSigned(rThisWorld, 2)}$），但两世界等权平均恒被锁在 $50\\%$（$+1.50$）。`,
                fontSize: 12.6, weight: 600, color: P.ink, lineHeight: 1.44
              });
            }

            // 左侧走廊混叠括注
            S.richText(laneG, {
              x: x0 + cw + 12, y: yTop + laneH - 34, w: 224, h: 24,
              text: "走廊全程观测相同，不泄露线索",
              fontSize: 11.8, weight: 700, color: P.subtle, align: "center"
            });
          }

          drawTMazeLane(200, "reactive");
          drawTMazeLane(480, "belief");

          /* ---------- 中间轻量分隔线 ---------- */
          g.appendChild(S.el("line", {
            x1: 892, y1: 158, x2: 892, y2: 750, stroke: "#E2E8F0", "stroke-width": 1.2
          }));

          /* ---------- 右侧开放舞台：观测混叠纤维 + 期望回报对比图 (x: 910..1554) ---------- */
          const rg = S.el("g", { opacity: rightOpacity });
          g.appendChild(rg);

          S.richText(rg, {
            x: 912, y: 154, w: 420, h: 34,
            text: "观测混叠纤维映射与不可约控制间隙",
            fontSize: 18.2, weight: 800, color: P.navy
          });
          mathPill(rg, S, {
            x: 1550, y: 171, w: 214, h: 28, anchor: "end",
            text: "拖动下方手柄验证恒定 $50\\%$",
            color: P.brand, bg: P.pale, fontSize: 12.2
          });

          // 上半面板：观测混叠纤维几何图 (x: 912..1550, y: 200..446)
          const fibHot = hKey === "fiber" || isFiber;
          rg.appendChild(S.el("rect", {
            x: 912, y: 200, width: 638, height: 246, rx: 12,
            fill: P.white, stroke: fibHot ? P.red : "#CBD5E1",
            "stroke-width": fibHot ? 1.8 : 1.25
          }));
          S.richText(rg, {
            x: 928, y: 210, w: 420, h: 26,
            text: "多对一观测纤维 $\\mathcal{O}^{-1}(o_{\\mathrm{junction}})$ 与信念提升解歧",
            fontSize: 14.0, weight: 800, color: P.navy
          });

          // 隐状态集合椭圆 (左)
          rg.appendChild(S.el("ellipse", {
            cx: 1018, cy: 344, rx: 84, ry: 74,
            fill: "#F8FAFC", stroke: "#94A3B8", "stroke-width": 1.4, "stroke-dasharray": "5 4"
          }));
          S.richText(rg, {
            x: 942, y: 236, w: 152, h: 24,
            text: "隐状态空间 $\\mathcal{S}$", fontSize: 12.8, weight: 700, color: P.slate, align: "center"
          });

          // 两个隐态点 s_J^(A) 与 s_J^(B)
          const sAx = 1018, sAy = 310, sBx = 1018, sBy = 378;
          rg.appendChild(S.el("circle", {
            cx: sAx, cy: sAy, r: isNorth ? 12 : 9,
            fill: P.brand, stroke: isNorth ? P.navy : P.white, "stroke-width": 2.2
          }));
          S.mathLabel(rg, {
            x: sAx, y: sAy - 22, tex: "s_{\\mathrm{J}}^{(A)}\\,(\\text{宜上})",
            size: 12.2, color: P.brand, w: 126, h: 22
          });

          rg.appendChild(S.el("circle", {
            cx: sBx, cy: sBy, r: !isNorth ? 12 : 9,
            fill: P.gold, stroke: !isNorth ? P.navy : P.white, "stroke-width": 2.2
          }));
          S.mathLabel(rg, {
            x: sBx, y: sBy + 24, tex: "s_{\\mathrm{J}}^{(B)}\\,(\\text{宜下})",
            size: 12.2, color: P.gold, w: 126, h: 22
          });

          // 中间观测坍缩纤维点 o_junction
          const ox = 1236, oy = 332;
          rg.appendChild(S.el("path", {
            d: `M ${sAx + 14} ${sAy} C 1110 ${sAy}, 1150 ${oy - 12}, ${ox - 24} ${oy - 6}`,
            fill: "none", stroke: P.brand, "stroke-width": isNorth ? 3.0 : 2.0,
            "marker-end": "url(#arr-brand)"
          }));
          rg.appendChild(S.el("path", {
            d: `M ${sBx + 14} ${sBy} C 1110 ${sBy}, 1150 ${oy + 12}, ${ox - 24} ${oy + 6}`,
            fill: "none", stroke: P.gold, "stroke-width": !isNorth ? 3.0 : 2.0,
            "marker-end": "url(#arr-gold)"
          }));

          rg.appendChild(S.el("circle", {
            cx: ox, cy: oy, r: 28, fill: P.redPale, stroke: P.red, "stroke-width": 2.4
          }));
          S.tex(rg, {
            x: ox - 32, y: oy - 16, w: 64, h: 32,
            tex: "o_{\\mathrm{J}}", fontSize: 16, color: P.red, align: "center"
          });
          S.richText(rg, {
            x: ox - 68, y: oy + 34, w: 136, h: 42,
            text: "同一观测纤维\n不可区分",
            fontSize: 12.0, weight: 700, color: P.red, align: "center", lineHeight: 1.3
          });

          // 右侧：信念空间 Δ(S) 提升解歧
          const liftOp = hKey === "belief" || hKey === "opt" ? 1.0 : 0.92;
          const bAx = 1446, bAy = 288, bBx = 1446, bBy = 376;
          rg.appendChild(S.el("path", {
            d: `M ${ox + 30} ${oy - 8} C 1320 ${oy - 22}, 1356 ${bAy}, ${bAx - 64} ${bAy}`,
            fill: "none", stroke: P.teal, "stroke-width": 2.4, "stroke-dasharray": "5 3",
            "marker-end": "url(#arr-teal)", opacity: liftOp
          }));
          rg.appendChild(S.el("path", {
            d: `M ${ox + 30} ${oy + 8} C 1320 ${oy + 22}, 1356 ${bBy}, ${bBx - 64} ${bBy}`,
            fill: "none", stroke: P.teal, "stroke-width": 2.4, "stroke-dasharray": "5 3",
            "marker-end": "url(#arr-teal)", opacity: liftOp
          }));

          S.richText(rg, {
            x: 1354, y: 242, w: 186, h: 24,
            text: "信念充分统计解歧", fontSize: 12.8, weight: 700, color: P.teal, align: "center"
          });
          rg.appendChild(S.el("rect", {
            x: bAx - 58, y: bAy - 20, width: 138, height: 40, rx: 8,
            fill: P.tealPale, stroke: P.teal, "stroke-width": isNorth ? 2.2 : 1.3
          }));
          S.tex(rg, {
            x: bAx - 54, y: bAy - 16, w: 130, h: 32,
            tex: "b_t=(1,0)\\Rightarrow\\text{上}", fontSize: 12.4, color: P.teal, align: "center"
          });

          rg.appendChild(S.el("rect", {
            x: bBx - 58, y: bBy - 20, width: 138, height: 40, rx: 8,
            fill: P.tealPale, stroke: P.teal, "stroke-width": !isNorth ? 2.2 : 1.3
          }));
          S.tex(rg, {
            x: bBx - 54, y: bBy - 16, w: 130, h: 32,
            tex: "b_t=(0,1)\\Rightarrow\\text{下}", fontSize: 12.4, color: P.teal, align: "center"
          });

          // 下半面板：期望回报随 π(上|o_junction) 的变化曲线 (x: 912..1550, y: 462..748)
          const chartHot = hKey === "loss" || hKey === "opt" || isFiber;
          rg.appendChild(S.el("rect", {
            x: 912, y: 462, width: 638, height: 286, rx: 12,
            fill: P.white, stroke: chartHot ? P.brand : "#CBD5E1",
            "stroke-width": chartHot ? 1.8 : 1.25
          }));
          S.richText(rg, {
            x: 928, y: 472, w: 420, h: 26,
            text: "单趟期望回报与不可约混叠间隙 $\\Delta_{\\mathrm{ctrl}} = 2.50$",
            fontSize: 14.0, weight: 800, color: P.navy
          });

          const px = 980, py = 512, pw = 516, ph = 182;
          const sx = v => px + clampVal(v, 0, 1) * pw;
          const sy = v => py + ph - ((clampVal(v, -1.5, 4.5) + 1.5) / 6.0) * ph;

          [-1, 0, 1.5, 3, 4].forEach(yv => {
            const yy = sy(yv);
            rg.appendChild(S.el("line", {
              x1: px, y1: yy, x2: px + pw, y2: yy,
              stroke: yv === 0 ? "#94A3B8" : "#E2E8F0", "stroke-width": yv === 0 ? 1.3 : 1
            }));
            S.mathLabel(rg, {
              x: px - 10, y: yy, tex: yv === 1.5 ? "+1.5" : fmtSigned(yv, 0),
              size: 11.6, color: P.subtle, anchor: "end", w: 48, h: 20
            });
          });
          [0, 0.25, 0.5, 0.75, 1.0].forEach(xv => {
            const xx = sx(xv);
            rg.appendChild(S.el("line", {
              x1: xx, y1: py, x2: xx, y2: py + ph, stroke: "#F1F5F9", "stroke-width": 1
            }));
            S.mathLabel(rg, {
              x: xx, y: py + ph + 15, tex: xv.toFixed(2),
              size: 11.4, color: P.subtle, w: 40, h: 18
            });
          });
          rg.appendChild(S.el("line", { x1: px, y1: py, x2: px, y2: py + ph, stroke: P.slate, "stroke-width": 1.5 }));
          rg.appendChild(S.el("line", { x1: px, y1: py + ph, x2: px + pw, y2: py + ph, stroke: P.slate, "stroke-width": 1.5 }));

          S.richText(rg, {
            x: px + pw / 2 - 140, y: 718, w: 280, h: 24,
            text: "无记忆策略选上概率 $p = \\pi(\\text{上}\\mid o_{\\mathrm{junction}})$",
            fontSize: 12.6, weight: 700, color: P.slate, align: "center"
          });

          // 阴影区：不可约控制间隙 [+1.50 .. +4.00]
          rg.appendChild(S.el("rect", {
            x: px, y: sy(4.0), width: pw, height: sy(1.5) - sy(4.0),
            fill: P.redLight, "fill-opacity": 0.08
          }));

          // 世界 A 回报线 R_A(p) = 5p - 1（蓝虚线）
          rg.appendChild(S.el("line", {
            x1: sx(0), y1: sy(-1), x2: sx(1), y2: sy(4),
            stroke: P.brand, "stroke-width": 2.0, "stroke-dasharray": "6 4", opacity: 0.72
          }));
          // 世界 B 回报线 R_B(p) = 4 - 5p（金虚线）
          rg.appendChild(S.el("line", {
            x1: sx(0), y1: sy(4), x2: sx(1), y2: sy(-1),
            stroke: P.gold, "stroke-width": 2.0, "stroke-dasharray": "6 4", opacity: 0.72
          }));

          // 信念策略最优线 y = +4.00（青实线）
          rg.appendChild(S.el("line", {
            x1: px, y1: sy(4.0), x2: px + pw, y2: sy(4.0),
            stroke: P.teal, "stroke-width": 3.4
          }));
          S.mathLabel(rg, {
            x: px + pw - 6, y: sy(4.0) - 12,
            tex: "\\text{信念最优 } +4.00\\;(100\\%)",
            size: 11.8, color: P.teal, anchor: "end", w: 186, h: 20
          });

          // 无记忆策略等权平均线 y = +1.50（红实线）
          rg.appendChild(S.el("line", {
            x1: px, y1: sy(1.5), x2: px + pw, y2: sy(1.5),
            stroke: P.red, "stroke-width": 3.2
          }));
          S.mathLabel(rg, {
            x: px + pw - 6, y: sy(1.5) - 12,
            tex: "\\text{无记忆期望恒为 } +1.50\\;(50\\%)",
            size: 11.6, color: P.red, anchor: "end", w: 206, h: 20
          });

          // 当前 p 处的垂线与世界 A/B 得分点
          const hx = sx(piUp);
          const rA = 5 * piUp - 1;
          const rB = 4 - 5 * piUp;
          rg.appendChild(S.el("line", {
            x1: hx, y1: sy(4.0), x2: hx, y2: py + ph,
            stroke: P.slate, "stroke-width": 1.4, "stroke-dasharray": "4 3", opacity: 0.7
          }));
          // 不可约间隙双箭头段
          rg.appendChild(S.el("line", {
            x1: hx, y1: sy(4.0) + 4, x2: hx, y2: sy(1.5) - 12,
            stroke: P.red, "stroke-width": 2.4
          }));
          rg.appendChild(S.el("circle", { cx: hx, cy: sy(rA), r: 5.5, fill: P.brand, stroke: P.white, "stroke-width": 1.8 }));
          rg.appendChild(S.el("circle", { cx: hx, cy: sy(rB), r: 5.5, fill: P.gold, stroke: P.white, "stroke-width": 1.8 }));

          // 浮动读数卡（防裁切）
          const bW = 166, bH = 44;
          const bx = clampVal(piUp > 0.56 ? hx - bW - 18 : hx + 18, px + 6, px + pw - bW - 6);
          const by = sy(2.85) - bH / 2;
          rg.appendChild(S.el("rect", {
            x: bx, y: by, width: bW, height: bH, rx: 8,
            fill: "rgba(255,255,255,0.96)", stroke: P.red, "stroke-width": 1.35,
            filter: "url(#rlm-shadow)"
          }));
          S.tex(rg, {
            x: bx + 4, y: by + 2, w: bW - 8, h: 20,
            tex: `p = ${piUp.toFixed(2)},\\; \\bar{R} = +1.50`,
            fontSize: 12.2, color: P.red, align: "center"
          });
          S.tex(rg, {
            x: bx + 4, y: by + 22, w: bW - 8, h: 20,
            tex: `R_A=${fmtSigned(rA, 2)},\\; R_B=${fmtSigned(rB, 2)}`,
            fontSize: 11.4, color: P.slate, align: "center"
          });

          // 可拖动手柄：沿红线 y=+1.50 左右调节 π(上|o_junction)
          S.draggable(rg, {
            id: "ch18-b1-pi",
            x: hx, y: sy(1.5), r: 11,
            color: P.red,
            pulse: !isThumb && (stepFocus === "free" || isFiber),
            ctx,
            onDrag(svgX) {
              const raw = clampVal((svgX - px) / pw, 0, 1);
              const snapped = Math.round(raw * 20) / 20;
              params.piUp = snapped;
              sim.dispPi = snapped;
              sim.userOverride = true;
              syncDockSlider(0, snapped, snapped.toFixed(2));
            }
          });

          /* ---------- 底部联动 KaTeX 公式条 (y: 770..832) ---------- */
          S.linkedEq(g, {
            x: 54, y: 770, w: 1496, h: 60, fontSize: 15.8, ctx,
            tokens: [
              { tex: "O(o_{\\mathrm{junction}}\\mid s_{\\mathrm{J}}^{(A)}) = O(o_{\\mathrm{junction}}\\mid s_{\\mathrm{J}}^{(B)})", key: "fiber", color: P.red, bg: P.redPale, w: 420 },
              { tex: "\\Longrightarrow", w: 44 },
              { tex: "\\sup_{\\pi(a\\mid o)} J(\\pi) = +1.50", key: "loss", color: P.gold, bg: P.goldPale, w: 256 },
              { tex: "<", w: 32 },
              { tex: "b_t(s) = \\mathbb{P}(S_t=s\\mid H_t)", key: "belief", color: P.teal, bg: P.tealPale, w: 292 },
              { tex: "\\Rightarrow", w: 38 },
              { tex: "J(\\pi^\\star(b_t)) = +4.00", key: "opt", color: P.brand, bg: P.pale, w: 230 }
            ]
          });
        }
      },

      /* ====================================================================
         节拍 2（算法）：POMDP 信念单纯形 Δ(S) 实时贝叶斯滤子更新器
         ==================================================================== */
      {
        tag: "算法",
        shortTitle: "信念单纯形贝叶斯滤子",
        title: "POMDP 信念单纯形 $\\Delta(\\mathcal{S})$ 实时贝叶斯滤子更新器",
        core: "信念 $b_t \\in \\Delta(\\mathcal{S})$ 经转移预测 $b^- = P_a^\\top b_t$ 向中心扩散，再经观测似然 $O(o\\mid s',a)$ 校正并锐化收束",
        caption: "依次观察转移预测（熵增）、观测似然校正（熵减）与多步观测轨迹坍缩；随后可在单纯形三角形内直接拖动先验点 $b_0$，并点击观测按钮实时演练贝叶斯滤子。",
        footer: "第 18 章 · 18.2 贝叶斯信念滤子两阶段更新与 3 态概率单纯形几何演进",
        steps: [
          {
            short: "阶段 A：转移预测 $b^- = P_a^\\top b_t$",
            focus: "predict",
            duration: 7.0,
            caption: "第一步执行动作 $a$ 后的转移预测 $b^- = P_a^\\top b_t$（金色虚线箭头）：在环境转移不确定性作用下，先验信念 $b_0$ 向平稳中心 $(\\tfrac{1}{3},\\tfrac{1}{3},\\tfrac{1}{3})$ 漂移旋转，香农熵 $\\mathcal{H}$ 随之上升。",
            onEnter(sim, params) {
              sim.stepFocus = "predict";
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.prior = [0.68, 0.20, 0.12];
              sim.events = [{ action: "explore", obs: 0 }];
              sim.animPhase = 0;
              params.action = "explore";
              params.pObs = 0.82;
              syncDockToggle(0, 1);
              syncDockSlider(0, 0.82, "0.82");
            }
          },
          {
            short: "阶段 B：观测校正 $b_{t+1} \\propto O\\,b^-$",
            focus: "update",
            duration: 7.0,
            caption: "第二步收到观测 $o_1$ 后执行贝叶斯似然校正 $b_{t+1}(s') = O(o_1\\mid s',a)b^-(s')/Z$（青色实线箭头）：支持 $s_1$ 的观测将信念点从 $b^-$ 强力拉向顶点 $e_1$，香农熵 $\\mathcal{H}$ 显著跌落。",
            onEnter(sim, params) {
              sim.stepFocus = "update";
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.prior = [0.40, 0.38, 0.22];
              sim.events = [{ action: "probe", obs: 0 }];
              sim.animPhase = 0.45;
              params.action = "probe";
              params.pObs = 0.82;
              syncDockToggle(0, 0);
              syncDockSlider(0, 0.82, "0.82");
            }
          },
          {
            short: "多步观测轨迹与香农熵坍缩",
            focus: "collapse",
            duration: 7.4,
            caption: "从均匀先验 $(\\tfrac{1}{3},\\tfrac{1}{3},\\tfrac{1}{3})$ 出发连续接收观测 $o_1 \\to o_1 \\to o_1 \\to o_2$：前三次一致观测令信念快速逼近顶点 $e_1$、右侧熵曲线阶梯式塌缩；第四步突发反向观测 $o_2$ 则立即拉回不确定性。",
            onEnter(sim, params) {
              sim.stepFocus = "collapse";
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.prior = [1 / 3, 1 / 3, 1 / 3];
              sim.events = [{ action: "probe", obs: 0 }];
              sim.seqStage = 1;
              sim.animPhase = 0;
              params.action = "probe";
              params.pObs = 0.82;
              syncDockToggle(0, 0);
              syncDockSlider(0, 0.82, "0.82");
            }
          },
          {
            short: "自由拖动先验 $b_0$ 与点击观测",
            focus: "free",
            duration: 6.8,
            caption: "自由探索模式：在左侧单纯形内直接拖动先验点 $b_0$ 改变初始分布，或点击“观测 $o_1 / o_2 / o_3$”“执行探索动作”追加实时滤子步进，同步观察右侧柱状分解与熵曲线。",
            onEnter(sim, params) {
              sim.stepFocus = "free";
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.animPhase = 1.0;
            }
          }
        ],
        controls: [
          {
            id: "action",
            type: "toggle",
            label: "动作 $a$",
            options: [
              { value: "probe", label: "原地探测" },
              { value: "explore", label: "执行探索（轮转）" }
            ],
            default: "probe"
          },
          {
            id: "pObs",
            type: "slider",
            label: "传感准确度 $p_{\\mathrm{obs}}$",
            min: 0.50, max: 0.95, step: 0.05, default: 0.82,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "obs1",
            type: "button",
            label: "观测 $o_1$",
            onClick(p, sim, h) {
              if (!sim) return;
              sim.userOverride = true;
              sim.events = sim.events.slice(-6).concat([{ action: p.action, obs: 0 }]);
              sim.animPhase = 0;
              h.rerender();
            }
          },
          {
            id: "obs2",
            type: "button",
            label: "观测 $o_2$",
            tone: "teal",
            onClick(p, sim, h) {
              if (!sim) return;
              sim.userOverride = true;
              sim.events = sim.events.slice(-6).concat([{ action: p.action, obs: 1 }]);
              sim.animPhase = 0;
              h.rerender();
            }
          },
          {
            id: "obs3",
            type: "button",
            label: "观测 $o_3$",
            tone: "gold",
            onClick(p, sim, h) {
              if (!sim) return;
              sim.userOverride = true;
              sim.events = sim.events.slice(-6).concat([{ action: p.action, obs: 2 }]);
              sim.animPhase = 0;
              h.rerender();
            }
          },
          {
            id: "resetPrior",
            type: "button",
            label: "重置均匀先验",
            onClick(p, sim, h) {
              if (!sim) return;
              sim.userOverride = true;
              sim.prior = [1 / 3, 1 / 3, 1 / 3];
              sim.events = [{ action: p.action, obs: 0 }];
              sim.animPhase = 0;
              h.rerender();
            }
          }
        ],
        sim: {
          init() {
            return {
              stepFocus: "predict",
              stepClock: 0,
              prior: [0.68, 0.20, 0.12],
              events: [{ action: "explore", obs: 0 }],
              seqStage: 1,
              animPhase: 0,
              userOverride: false
            };
          },
          step(sim, dt, params, stepInfo) {
            if (!sim) return;
            const safeDt = Math.min(0.06, Math.max(0.001, dt));
            const focus = (stepInfo && stepInfo.stepFocus) || sim.stepFocus || "free";
            sim.stepFocus = focus;
            sim.stepClock += safeDt;

            if (!sim.userOverride) {
              if (focus === "predict") {
                // 专注演示阶段 A：animPhase 在 [0, 0.50] 区间从容推进
                sim.animPhase = clampVal(sim.stepClock / 4.2, 0, 0.50);
              } else if (focus === "update") {
                // 专注演示阶段 B：从 0.48 推至 1.00
                sim.animPhase = clampVal(0.48 + (sim.stepClock / 3.2) * 0.52, 0.48, 1.0);
              } else if (focus === "collapse") {
                const script = [0, 0, 0, 1];
                const wantStage = clampVal(1 + Math.floor(sim.stepClock / 1.75), 1, 4);
                if (wantStage > sim.seqStage) {
                  sim.seqStage = wantStage;
                  sim.events = script.slice(0, wantStage).map(o => ({ action: "probe", obs: o }));
                  sim.animPhase = 0;
                }
                sim.animPhase = clampVal(sim.animPhase + safeDt / 1.2, 0, 1);
              } else {
                sim.animPhase = clampVal(sim.animPhase + safeDt / 1.4, 0, 1);
              }
            } else {
              sim.animPhase = clampVal(sim.animPhase + safeDt / 1.1, 0, 1);
            }
          },
          onParamChange(sim, key, params) {
            if (!sim) return;
            if (key === "action") {
              sim.userOverride = true;
              if (sim.events.length) {
                sim.events[sim.events.length - 1] = {
                  action: params.action,
                  obs: sim.events[sim.events.length - 1].obs
                };
              }
              sim.animPhase = 0;
            } else if (key === "pObs") {
              sim.userOverride = true;
            }
          }
        },
        render(g, progress, params, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const isThumb = !!ctx.isThumbnail;
          const sim = ctx.sim || {
            stepFocus: "free", stepClock: 4,
            prior: [1 / 3, 1 / 3, 1 / 3],
            events: [{ action: "probe", obs: 0 }, { action: "probe", obs: 0 }],
            animPhase: 1, userOverride: true
          };
          const stepFocus = isThumb ? "free" : (ctx.stepFocus || sim.stepFocus || "free");
          const hKey = ctx.hoverKey || null;
          const pObs = clampVal(params.pObs, 0.50, 0.95);

          const hist = replayBayesHistory(sim.prior, sim.events.length ? sim.events : [{ action: params.action, obs: 0 }], pObs);
          const lastRec = hist.records[hist.records.length - 1];
          const phase = isThumb ? 1.0 : clampVal(sim.animPhase, 0, 1);
          const pStageA = clampVal(phase / 0.50, 0, 1);
          const pStageB = clampVal((phase - 0.50) / 0.50, 0, 1);

          const isPredictStep = stepFocus === "predict";
          const isUpdateStep = stepFocus === "update";
          const isCollapseStep = stepFocus === "collapse";

          const leftOp = 1.0;
          const rightOp = isPredictStep && !hKey ? 0.68 : 1.0;

          /* ---------- 左侧开放舞台：2D 等边信念单纯形 Δ(S) (x: 52..834) ---------- */
          const lg = S.el("g", { opacity: leftOp });
          g.appendChild(lg);

          S.richText(lg, {
            x: 54, y: 154, w: 460, h: 34,
            text: `三维信念单纯形 $\\Delta(\\mathcal{S})$（已演进 $${hist.records.length}$ 步）`,
            fontSize: 18.2, weight: 800, color: P.navy
          });
          mathPill(lg, S, {
            x: 828, y: 171, w: 266, h: 28, anchor: "end",
            text: "拖动蓝灰圆点可自由移动先验 $b_0$",
            color: P.brand, bg: P.pale, fontSize: 12.2
          });

          // 单纯形卡片底板 (x: 54..828, y: 198..750)
          lg.appendChild(S.el("rect", {
            x: 54, y: 198, width: 774, height: 552, rx: 12,
            fill: P.white, stroke: "#CBD5E1", "stroke-width": 1.25
          }));

          // 等边三角形顶点（边长 460，高 398）
          const V0 = { x: 441, y: 248 }; // s_1 顶
          const V1 = { x: 211, y: 646 }; // s_2 左下
          const V2 = { x: 671, y: 646 }; // s_3 右下
          const toXY = b => ({
            x: b[0] * V0.x + b[1] * V1.x + b[2] * V2.x,
            y: b[0] * V0.y + b[1] * V1.y + b[2] * V2.y
          });
          const fromXY = (x, y) => {
            const det = (V1.y - V2.y) * (V0.x - V2.x) + (V2.x - V1.x) * (V0.y - V2.y);
            const w0 = ((V1.y - V2.y) * (x - V2.x) + (V2.x - V1.x) * (y - V2.y)) / det;
            const w1 = ((V2.y - V0.y) * (x - V2.x) + (V0.x - V2.x) * (y - V2.y)) / det;
            const w2 = 1 - w0 - w1;
            return normalizeSimplex([w0, w1, w2], 0.02);
          };

          // 三角形填充与重心坐标网格
          lg.appendChild(S.el("polygon", {
            points: `${V0.x},${V0.y} ${V1.x},${V1.y} ${V2.x},${V2.y}`,
            fill: "#F8FAFC", stroke: P.navy, "stroke-width": 2.2
          }));
          [0.2, 0.4, 0.6, 0.8].forEach(f => {
            const a1 = toXY([f, 1 - f, 0]), a2 = toXY([f, 0, 1 - f]);
            const b1 = toXY([0, f, 1 - f]), b2 = toXY([1 - f, f, 0]);
            const c1 = toXY([1 - f, 0, f]), c2 = toXY([0, 1 - f, f]);
            lg.appendChild(S.el("line", { x1: a1.x, y1: a1.y, x2: a2.x, y2: a2.y, stroke: "#E2E8F0", "stroke-width": 1.0 }));
            lg.appendChild(S.el("line", { x1: b1.x, y1: b1.y, x2: b2.x, y2: b2.y, stroke: "#E2E8F0", "stroke-width": 1.0 }));
            lg.appendChild(S.el("line", { x1: c1.x, y1: c1.y, x2: c2.x, y2: c2.y, stroke: "#E2E8F0", "stroke-width": 1.0 }));
          });

          // 均匀平稳中心十字标记（当 b_0 紧邻中心时合并标注，避免碰撞）
          const centerPt = toXY([1 / 3, 1 / 3, 1 / 3]);
          const pt0 = toXY(hist.states[0]);
          const b0NearCenter = Math.hypot(pt0.x - centerPt.x, pt0.y - centerPt.y) < 48;
          lg.appendChild(S.el("circle", { cx: centerPt.x, cy: centerPt.y, r: 4, fill: "none", stroke: "#94A3B8", "stroke-width": 1.4 }));
          if (!b0NearCenter) {
            S.mathLabel(lg, {
              x: centerPt.x, y: centerPt.y + 18, tex: "\\text{中心}\\;(\\tfrac{1}{3},\\tfrac{1}{3},\\tfrac{1}{3})",
              size: 11.0, color: "#94A3B8", w: 112, h: 18
            });
          }

          // 顶点高亮与 KaTeX 标注
          const obsCols = [P.brand, P.teal, P.gold];
          const verts = [
            { pt: V0, col: P.brand, lx: V0.x, ly: V0.y - 22, tex: "e_1 = (1,0,0)\\;\\cdot\\;s_1", anchor: "middle" },
            { pt: V1, col: P.teal, lx: V1.x - 10, ly: V1.y + 24, tex: "e_2 = (0,1,0)\\;\\cdot\\;s_2", anchor: "start" },
            { pt: V2, col: P.gold, lx: V2.x + 10, ly: V2.y + 24, tex: "e_3 = (0,0,1)\\;\\cdot\\;s_3", anchor: "end" }
          ];
          verts.forEach((v, vi) => {
            const isTargetObs = lastRec.obs === vi && (pStageB > 0.1 || hKey === "like");
            if (isTargetObs) {
              lg.appendChild(S.el("circle", { cx: v.pt.x, cy: v.pt.y, r: 16, fill: v.col, "fill-opacity": 0.18 }));
            }
            lg.appendChild(S.el("circle", { cx: v.pt.x, cy: v.pt.y, r: 6.5, fill: v.col, stroke: P.white, "stroke-width": 2 }));
            S.mathLabel(lg, {
              x: v.lx, y: v.ly, tex: v.tex, size: 13.0, color: v.col, anchor: v.anchor, w: 188, h: 24
            });
          });

          // 历史轨迹发光折线（从 b_0 到最新一步之前）
          for (let k = 0; k < hist.records.length - 1; k++) {
            const rec = hist.records[k];
            const pA = toXY(rec.bPrev);
            const pB = toXY(rec.bNext);
            const fade = 0.35 + 0.55 * ((k + 1) / hist.records.length);
            lg.appendChild(S.el("line", {
              x1: pA.x, y1: pA.y, x2: pB.x, y2: pB.y,
              stroke: P.brandLight, "stroke-width": 3.0, opacity: fade
            }));
            lg.appendChild(S.el("circle", {
              cx: pB.x, cy: pB.y, r: 5.5, fill: P.brandLight, stroke: P.white, "stroke-width": 1.6, opacity: fade + 0.1
            }));
          }

          // 最新一步两阶段更新：bPrev --(金虚线 Stage A)--> bMinus --(青实线 Stage B)--> bNext
          const ptPrev = toXY(lastRec.bPrev);
          const ptMinus = toXY(lastRec.bMinus);
          const ptNext = toXY(lastRec.bNext);

          const predHot = hKey === "pred" || isPredictStep;
          const postHot = hKey === "post" || hKey === "like" || isUpdateStep;

          // Stage A: 转移预测金色虚线箭头
          S.arrow(lg, {
            x1: ptPrev.x, y1: ptPrev.y, x2: ptMinus.x, y2: ptMinus.y,
            color: P.gold, width: predHot ? 3.8 : 2.8, dashed: true, marker: "arr-gold", progress: pStageA
          });
          if (pStageA > 0.45) {
            lg.appendChild(S.el("circle", {
              cx: ptMinus.x, cy: ptMinus.y, r: predHot ? 8 : 6.5,
              fill: P.gold, stroke: P.white, "stroke-width": 2
            }));
            const d0mX = ptMinus.x - pt0.x;
            const d0mY = ptMinus.y - pt0.y;
            const mLblX = clampVal(ptMinus.x + (d0mX >= 0 ? 28 : -28), 160, 720);
            const mLblY = clampVal(ptMinus.y + (d0mY <= 0 ? -20 : 22), 250, 620);
            if (Math.hypot(ptMinus.x - pt0.x, ptMinus.y - pt0.y) > 12) {
              S.mathLabel(lg, {
                x: mLblX, y: mLblY, tex: "b^-", size: 13.5, color: P.gold, w: 42, h: 22
              });
            }
          }

          // Stage B: 观测似然校正青色实线箭头
          if (pStageB > 0.02) {
            S.arrow(lg, {
              x1: ptMinus.x, y1: ptMinus.y, x2: ptNext.x, y2: ptNext.y,
              color: P.teal, width: postHot ? 4.2 : 3.2, marker: "arr-teal", progress: pStageB
            });
          }

          // 动态发光追踪点（沿阶段 A → 阶段 B 柔和移动）
          const curPt = phase <= 0.50
            ? { x: S.lerp(ptPrev.x, ptMinus.x, pStageA), y: S.lerp(ptPrev.y, ptMinus.y, pStageA) }
            : { x: S.lerp(ptMinus.x, ptNext.x, pStageB), y: S.lerp(ptMinus.y, ptNext.y, pStageB) };
          const curCol = phase <= 0.50 ? P.gold : P.teal;
          lg.appendChild(S.el("circle", { cx: curPt.x, cy: curPt.y, r: 16, fill: curCol, "fill-opacity": 0.22 }));
          lg.appendChild(S.el("circle", { cx: curPt.x, cy: curPt.y, r: 8.5, fill: curCol, stroke: P.white, "stroke-width": 2.4 }));
          if (pStageB > 0.65) {
            const nLblX = clampVal(ptNext.x + (ptNext.x > 440 ? -34 : 34), 160, 720);
            const nLblY = clampVal(ptNext.y - 16, 250, 620);
            S.mathLabel(lg, {
              x: nLblX, y: nLblY, tex: `b_${hist.records.length}`,
              size: 14.0, color: P.teal, w: 46, h: 22
            });
          }

          // 直接可拖动先验点 b_0（S.draggable）
          S.draggable(lg, {
            id: "ch18-b2-prior",
            x: pt0.x, y: pt0.y, r: 11,
            color: P.brand,
            pulse: !isThumb && stepFocus === "free",
            ctx,
            onDrag(svgX, svgY) {
              sim.prior = fromXY(svgX, svgY);
              sim.userOverride = true;
              sim.animPhase = 1.0;
            }
          });
          S.mathLabel(lg, {
            x: b0NearCenter ? pt0.x : clampVal(pt0.x + (pt0.x <= ptMinus.x ? -28 : 28), 150, 720),
            y: b0NearCenter ? pt0.y + 24 : clampVal(pt0.y + (pt0.y >= ptMinus.y ? 22 : -22), 256, 632),
            tex: b0NearCenter ? "b_0 = (\\tfrac{1}{3},\\tfrac{1}{3},\\tfrac{1}{3})" : "b_0",
            size: b0NearCenter ? 11.6 : 13.0, color: P.brand,
            w: b0NearCenter ? 124 : 38, h: 20
          });

          // 舞台内快捷交互按钮条（直接点击发送观测 / 执行探索，y: 696..732）
          const quickBtns = [
            { x: 162, w: 122, text: "观测 $o_1$", col: P.brand, bg: P.pale, act: () => { sim.userOverride = true; sim.events = sim.events.slice(-6).concat([{ action: params.action, obs: 0 }]); sim.animPhase = 0; } },
            { x: 296, w: 122, text: "观测 $o_2$", col: P.teal, bg: P.tealPale, act: () => { sim.userOverride = true; sim.events = sim.events.slice(-6).concat([{ action: params.action, obs: 1 }]); sim.animPhase = 0; } },
            { x: 430, w: 122, text: "观测 $o_3$", col: P.gold, bg: P.goldPale, act: () => { sim.userOverride = true; sim.events = sim.events.slice(-6).concat([{ action: params.action, obs: 2 }]); sim.animPhase = 0; } },
            { x: 584, w: 158, text: "执行探索动作", col: P.purple, bg: P.purplePale, act: () => { sim.userOverride = true; params.action = "explore"; syncDockToggle(0, 1); sim.events = sim.events.slice(-6).concat([{ action: "explore", obs: lastRec.obs }]); sim.animPhase = 0; } },
            { x: 734, w: 112, text: "重置 $b_0$", col: P.slate, bg: "#F1F5F9", act: () => { sim.userOverride = true; sim.prior = [1 / 3, 1 / 3, 1 / 3]; sim.events = [{ action: params.action, obs: 0 }]; sim.animPhase = 0; } }
          ];
          quickBtns.forEach(qb => {
            const bNode = mathPill(lg, S, {
              x: qb.x, y: 716, w: qb.w, h: 30, anchor: "middle",
              text: qb.text, color: qb.col, bg: qb.bg, fontSize: 12.6, strokeOpacity: 0.65
            });
            S.clickable(bNode, () => {
              qb.act();
              if (ctx.rerender) ctx.rerender();
            });
          });

          // 左上角图例提示
          S.richText(lg, {
            x: 74, y: 212, w: 236, h: 52,
            text: "金虚线：转移预测 $b^- = P_a^\\top b_t$\n青实线：观测校正 $b_{t+1}\\propto O b^-$",
            fontSize: 12.2, weight: 700, color: P.slate, lineHeight: 1.5
          });

          /* ---------- 中间轻量分隔线 ---------- */
          g.appendChild(S.el("line", {
            x1: 846, y1: 158, x2: 846, y2: 750, stroke: "#E2E8F0", "stroke-width": 1.2
          }));

          /* ---------- 右侧开放舞台：三态信念分布柱状图 + 香农熵曲线 (x: 862..1554) ---------- */
          const rg = S.el("g", { opacity: rightOp });
          g.appendChild(rg);

          S.richText(rg, {
            x: 864, y: 154, w: 430, h: 34,
            text: "实时三态后验分解与香农熵 $\\mathcal{H}(b_t)$ 演化",
            fontSize: 18.2, weight: 800, color: P.navy
          });
          mathPill(rg, S, {
            x: 1550, y: 171, w: 230, h: 28, anchor: "end",
            tex: `Z = \\mathbb{P}(o_${lastRec.obs + 1}\\mid b_t, a) = ${lastRec.Z.toFixed(3)}`,
            color: P.purple, bg: P.purplePale, fontSize: 12.2
          });

          // 右上卡片：三态概率分解（先验 b_t → 预测 b^- → 后验 b_{t+1}）(x: 864..1550, y: 198..476)
          rg.appendChild(S.el("rect", {
            x: 864, y: 198, width: 686, height: 278, rx: 12,
            fill: P.white, stroke: postHot ? P.teal : "#CBD5E1",
            "stroke-width": postHot ? 1.8 : 1.25
          }));
          S.richText(rg, {
            x: 882, y: 210, w: 420, h: 26,
            text: `本步动作“${lastRec.action === "explore" ? "探索轮转" : "原地探测"}”+ 观测 $o_${lastRec.obs + 1}$（准确度 $${pObs.toFixed(2)}$）`,
            fontSize: 14.0, weight: 800, color: P.navy
          });

          // 列标题
          S.richText(rg, { x: 882, y: 244, w: 72, h: 22, text: "隐状态", fontSize: 12.4, weight: 700, color: P.muted });
          S.richText(rg, { x: 958, y: 244, w: 300, h: 22, text: "先验（淡） · 预测 $b^-$（金线） · 后验 $b_{t+1}$（实心条）", fontSize: 12.2, weight: 700, color: P.muted });
          S.richText(rg, { x: 1324, y: 244, w: 96, h: 22, text: "预测 $b^-$", fontSize: 12.4, weight: 700, color: P.gold, align: "right" });
          S.richText(rg, { x: 1430, y: 244, w: 102, h: 22, text: "后验 $b_{t+1}$", fontSize: 12.4, weight: 700, color: P.teal, align: "right" });

          const barX = 958, barW = 352;
          const dispPost = [0, 1, 2].map(i =>
            phase <= 0.50
              ? S.lerp(lastRec.bPrev[i], lastRec.bMinus[i], pStageA)
              : S.lerp(lastRec.bMinus[i], lastRec.bNext[i], pStageB)
          );

          [0, 1, 2].forEach(i => {
            const ry = 278 + i * 62;
            const col = obsCols[i];
            const isObsMatch = lastRec.obs === i;
            // 状态标签 + 似然徽章
            S.tex(rg, {
              x: 880, y: ry, w: 72, h: 24,
              tex: `s_${i + 1}`, fontSize: 15.5, color: col, align: "left"
            });
            S.tex(rg, {
              x: 880, y: ry + 24, w: 74, h: 20,
              tex: `O=${lastRec.like[i].toFixed(2)}`,
              fontSize: 11.4, color: isObsMatch ? col : P.subtle, align: "left"
            });

            // 柱条底槽
            rg.appendChild(S.el("rect", {
              x: barX, y: ry + 6, width: barW, height: 30, rx: 6, fill: "#F1F5F9"
            }));
            // 先验虚影轮廓
            rg.appendChild(S.el("rect", {
              x: barX, y: ry + 6, width: Math.max(3, lastRec.bPrev[i] * barW), height: 30, rx: 6,
              fill: col, "fill-opacity": 0.16, stroke: col, "stroke-opacity": 0.4, "stroke-dasharray": "4 3"
            }));
            // 当前实时后验实心条
            rg.appendChild(S.el("rect", {
              x: barX, y: ry + 10, width: Math.max(3, dispPost[i] * barW), height: 22, rx: 5,
              fill: col, opacity: 0.92
            }));
            // 转移预测 b^- 金色竖标
            const xm = barX + lastRec.bMinus[i] * barW;
            rg.appendChild(S.el("line", {
              x1: xm, y1: ry + 2, x2: xm, y2: ry + 40,
              stroke: P.gold, "stroke-width": 2.6
            }));

            // 精确数字读数
            S.tex(rg, {
              x: 1320, y: ry + 8, w: 100, h: 26,
              tex: lastRec.bMinus[i].toFixed(3), fontSize: 14.5, color: P.gold, align: "right"
            });
            S.tex(rg, {
              x: 1428, y: ry + 8, w: 104, h: 26,
              tex: dispPost[i].toFixed(3), fontSize: 15.2, color: col, align: "right"
            });
          });

          // 右下卡片：香农熵 H(b_t) 演化折线图 (x: 864..1550, y: 492..750)
          const entHot = isCollapseStep || hKey === "norm";
          rg.appendChild(S.el("rect", {
            x: 864, y: 492, width: 686, height: 258, rx: 12,
            fill: P.white, stroke: entHot ? P.teal : "#CBD5E1",
            "stroke-width": entHot ? 1.8 : 1.25
          }));
          S.richText(rg, {
            x: 882, y: 504, w: 420, h: 26,
            text: "香农熵 $\\mathcal{H}(b) = -\\sum_s b(s)\\log_2 b(s)$ 锯齿演化",
            fontSize: 14.0, weight: 800, color: P.navy
          });

          const curH = entropyBits(dispPost);
          const dH = lastRec.hNext - lastRec.hPrev;
          mathPill(rg, S, {
            x: 1534, y: 517, w: 206, h: 24, anchor: "end",
            tex: `\\Delta \\mathcal{H} = ${fmtSigned(dH, 3)}\\;\\mathrm{bit}`,
            color: dH <= 0 ? P.teal : P.red, bg: dH <= 0 ? P.tealPale : P.redPale, fontSize: 12.0
          });

          // 熵折线绘图区
          const ex = 930, ey = 548, ew = 594, eh = 132;
          const hMax = 1.65;
          const esy = v => ey + eh - (clampVal(v, 0, hMax) / hMax) * eh;

          [0, 0.5, 1.0, 1.585].forEach(lv => {
            const yy = esy(lv);
            const isMaxLine = lv > 1.5;
            rg.appendChild(S.el("line", {
              x1: ex, y1: yy, x2: ex + ew, y2: yy,
              stroke: isMaxLine ? P.gold : "#E2E8F0",
              "stroke-width": isMaxLine ? 1.4 : 1.0,
              "stroke-dasharray": isMaxLine ? "6 4" : undefined
            }));
            S.mathLabel(rg, {
              x: ex - 8, y: yy, tex: isMaxLine ? "\\log_2 3" : lv.toFixed(1),
              size: 11.4, color: isMaxLine ? P.gold : P.subtle, anchor: "end", w: 54, h: 18
            });
          });
          rg.appendChild(S.el("line", { x1: ex, y1: ey, x2: ex, y2: ey + eh, stroke: P.slate, "stroke-width": 1.4 }));
          rg.appendChild(S.el("line", { x1: ex, y1: ey + eh, x2: ex + ew, y2: ey + eh, stroke: P.slate, "stroke-width": 1.4 }));

          // 构造熵轨迹点（最后一步受 animPhase 实时插值）
          const ePts = hist.entropyTrack.slice(0, hist.entropyTrack.length - 1).map(pt => ({ h: pt.h, stage: pt.stage }));
          if (phase > 0.50) {
            ePts.push({ h: curH, stage: "post" });
          } else {
            ePts[ePts.length - 1] = { h: curH, stage: "pred" };
          }
          const nSlots = Math.max(2, ePts.length - 1);
          const coords = ePts.map((pt, idx) => [ex + (idx / nSlots) * ew, esy(pt.h), pt.stage]);

          if (coords.length >= 2) {
            const dLine = coords.map((pt, idx) => `${idx === 0 ? "M" : "L"} ${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`).join(" ");
            rg.appendChild(S.el("path", {
              d: dLine, fill: "none", stroke: P.brand, "stroke-width": 2.8, "stroke-linecap": "round", "stroke-linejoin": "round"
            }));
          }
          coords.forEach((pt, idx) => {
            const isPred = pt[2] === "pred";
            const isLast = idx === coords.length - 1;
            rg.appendChild(S.el("circle", {
              cx: pt[0], cy: pt[1], r: isLast ? 6.0 : 4.2,
              fill: isPred ? P.gold : P.teal, stroke: P.white, "stroke-width": 1.8
            }));
          });

          // 底部三阶段熵对比读数
          S.richText(rg, {
            x: 882, y: 696, w: 652, h: 42,
            text: `先验 $\\mathcal{H}(b_{t}) = ${lastRec.hPrev.toFixed(3)}$  →  预测 $\\mathcal{H}(b^-) = ${lastRec.hMinus.toFixed(3)}$（金点：转移增熵）  →  后验 $\\mathcal{H}(b_{t+1}) = ${lastRec.hNext.toFixed(3)}\\;\\mathrm{bit}$（青点：观测降熵）`,
            fontSize: 12.6, weight: 700, color: P.slate, lineHeight: 1.4
          });

          /* ---------- 底部联动 KaTeX 公式条 (y: 770..832) ---------- */
          S.linkedEq(g, {
            x: 54, y: 770, w: 1496, h: 60, fontSize: 16.0, ctx,
            tokens: [
              { tex: "b_{t+1}(s')", key: "post", color: P.teal, bg: P.tealPale, w: 144 },
              { tex: "=", w: 30 },
              { tex: "O(o\\mid s', a)", key: "like", color: P.brand, bg: P.pale, w: 166 },
              { tex: "\\cdot", w: 24 },
              { tex: "b^-(s') = (P_a^\\top b_t)(s')", key: "pred", color: P.gold, bg: P.goldPale, w: 270 },
              { tex: "\\Big/", w: 34 },
              { tex: "Z = \\sum_{\\tilde{s}} O(o\\mid \\tilde{s}, a)\\,b^-(\\tilde{s})", key: "norm", color: P.purple, bg: P.purplePale, w: 334 }
            ]
          });
        }
      },

      /* ====================================================================
         节拍 3（证明）：PWLC α-向量凸上包络与 PSR Hankel 低秩分解证明
         ==================================================================== */
      {
        tag: "证明",
        shortTitle: "PWLC 凸包络与 Hankel 秩",
        title: "PWLC $\\alpha$-向量凸上包络与 PSR Hankel 低秩分解证明",
        core: "最优价值 $V^\\star(b) = \\max_{\\alpha \\in \\Gamma} \\langle b, \\alpha \\rangle$ 呈凸上包络；PSR 的 Hankel 矩阵秩 $\\le |\\mathcal{S}|$ 实现纯可观测线性预测",
        caption: "左侧在经典老虎 POMDP 中拖动信念 $b$ 并点击 $\\alpha$-向量体悟分段线性凸性与信息价值；右侧在 $4\\times 4$ Hankel 矩阵上点选历史行与检验列，直观验证纯可观测线性预测。",
        footer: "第 18 章 · 18.2 Smallwood & Sondik（1973）PWLC 凸性定理与 18.4 PSR Hankel 低秩定理",
        steps: [
          {
            short: "三条 $\\alpha$-向量与 PWLC 凸上包络",
            focus: "pwlc",
            duration: 7.0,
            caption: "先看左侧经典老虎 POMDP：每项固定条件计划对应一条关于信念 $b = b(s_{\\mathrm{L}})$ 的线性函数 $\\langle b, \\alpha \\rangle$。对“开左门”“开右门”“先倾听”三条 $\\alpha$-向量取逐点极大值，最优价值 $V^\\star(b)$ 必然呈现分段线性且凸（PWLC）的上包络。",
            onEnter(sim, params) {
              sim.stepFocus = "pwlc";
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.selectedAlpha = null;
              sim.dispB = 0.50;
              params.bVal = 0.50;
              params.pListen = 0.85;
              syncDockSlider(0, 0.50, "0.50");
              syncDockSlider(1, 0.85, "0.85");
            }
          },
          {
            short: "凸性推论：中心信息价值严格为正",
            focus: "voi",
            duration: 7.2,
            caption: "由贝叶斯鞅性 $\\mathbb{E}[b_{t+1}\\mid b_t] = b_t$ 与凸性 Jensen 不等式：在歧义中心 $b = 0.50$ 处倾听使信念分裂至 $b^-, b^+$，割线中点大幅高出谷底（信息价值显著为正）；滑至确定端 $b = 0.92$ 时两后验落在同一线性面片上，信息价值归零。",
            onEnter(sim, params) {
              sim.stepFocus = "voi";
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.selectedAlpha = "listen";
              sim.dispB = 0.50;
              params.bVal = 0.50;
              syncDockSlider(0, 0.50, "0.50");
            }
          },
          {
            short: "PSR Hankel 低秩分解与核心检验 $Q$",
            focus: "hankel",
            duration: 7.4,
            caption: "聚焦右侧 $4\\times 4$ 行为 Hankel 矩阵 $H_{i,j} = \\mathbb{P}(t_j\\mid h_i)$：因底层仅有 $|\\mathcal{S}| = 2$ 个隐态，$H$ 经隐态瓶颈分解后秩恒为 $2$（第 3、4 奇异值严格为 $0$）。只需前两列核心检验 $Q = \\{q_1, q_2\\}$，任意未来检验皆可由 $p(t\\mid h) = m_t^\\top p(Q\\mid h)$ 精确线性读出。",
            onEnter(sim, params) {
              sim.stepFocus = "hankel";
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.selectedAlpha = null;
              sim.selHist = 1;
              params.psrTest = 2;
              syncDockToggle(0, 0);
            }
          },
          {
            short: "自由拖动 $b$ 并点击 $\\alpha$-向量与矩阵单元",
            focus: "free",
            duration: 6.8,
            caption: "自由探索模式：在左图沿包络线拖动信念手柄 $b$ 或点击三条 $\\alpha$-向量卡片高亮单条超平面；在右图点击任意历史行 $h_1\\dots h_4$ 或目标检验列 $t_3, t_4$，并调节倾听准确度 $p_{\\mathrm{obs}}$ 同步联动验证。",
            onEnter(sim, params) {
              sim.stepFocus = "free";
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.selectedAlpha = null;
              sim.dispB = params.bVal;
            }
          }
        ],
        controls: [
          {
            id: "bVal",
            type: "slider",
            label: "信念 $b(s_{\\mathrm{L}})$",
            min: 0.00, max: 1.00, step: 0.02, default: 0.50,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "pListen",
            type: "slider",
            label: "倾听准确度 $p_{\\mathrm{obs}}$",
            min: 0.55, max: 0.95, step: 0.05, default: 0.85,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "psrTest",
            type: "toggle",
            label: "PSR 目标检验",
            options: [
              { value: 2, label: "$t_3$（连听两左）" },
              { value: 3, label: "$t_4$（开右见宝）" }
            ],
            default: 2
          },
          {
            id: "jumpMid",
            type: "button",
            label: "歧义中心 $b=0.50$",
            tone: "teal",
            onClick(p, sim, h) {
              p.bVal = 0.50;
              if (sim) { sim.dispB = 0.50; sim.userOverride = true; }
              syncDockSlider(0, 0.50, "0.50");
              h.rerender();
            }
          },
          {
            id: "jumpHigh",
            type: "button",
            label: "确定端 $b=0.92$",
            tone: "gold",
            onClick(p, sim, h) {
              p.bVal = 0.92;
              if (sim) { sim.dispB = 0.92; sim.userOverride = true; }
              syncDockSlider(0, 0.92, "0.92");
              h.rerender();
            }
          }
        ],
        sim: {
          init(params) {
            return {
              stepFocus: "pwlc",
              stepClock: 0,
              dispB: params.bVal,
              selectedAlpha: null,
              selHist: 1,
              userOverride: false
            };
          },
          step(sim, dt, params, stepInfo) {
            if (!sim) return;
            const safeDt = Math.min(0.06, Math.max(0.001, dt));
            const focus = (stepInfo && stepInfo.stepFocus) || sim.stepFocus || "free";
            sim.stepFocus = focus;
            sim.stepClock += safeDt;

            if (!sim.userOverride) {
              if (focus === "voi") {
                // 0..1.6s 停在 0.50，1.6..4.2s 移至 0.92，4.2..6.2s 回到 0.50
                let tgt = 0.50;
                if (sim.stepClock < 1.6) {
                  tgt = 0.50;
                } else if (sim.stepClock < 4.2) {
                  const u = clampVal((sim.stepClock - 1.6) / 2.6, 0, 1);
                  const e = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
                  tgt = 0.50 + 0.42 * e;
                } else if (sim.stepClock < 6.4) {
                  const u = clampVal((sim.stepClock - 4.2) / 2.2, 0, 1);
                  const e = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
                  tgt = 0.92 - 0.42 * e;
                }
                sim.dispB = tgt;
                const snapped = Math.round(tgt * 50) / 50;
                if (Math.abs(params.bVal - snapped) > 0.015) {
                  params.bVal = snapped;
                  syncDockSlider(0, snapped, snapped.toFixed(2));
                }
              } else if (focus === "hankel") {
                sim.selHist = clampVal(Math.floor(sim.stepClock / 1.8) % 4, 0, 3);
                sim.dispB += (params.bVal - sim.dispB) * Math.min(1, safeDt * 6);
              } else {
                sim.dispB += (params.bVal - sim.dispB) * Math.min(1, safeDt * 6);
              }
            } else {
              sim.dispB += (params.bVal - sim.dispB) * Math.min(1, safeDt * 8);
            }
          },
          onParamChange(sim, key, params) {
            if (!sim) return;
            if (key === "bVal") {
              sim.userOverride = true;
              sim.dispB = params.bVal;
            } else if (key === "psrTest") {
              sim.userOverride = true;
            }
          }
        },
        render(g, progress, params, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const isThumb = !!ctx.isThumbnail;
          const sim = ctx.sim || { stepFocus: "free", stepClock: 4, dispB: params.bVal, selectedAlpha: null, selHist: 1, userOverride: true };
          const stepFocus = isThumb ? "free" : (ctx.stepFocus || sim.stepFocus || "free");
          const hKey = ctx.hoverKey || null;

          const bCur = clampVal(isThumb ? 0.50 : sim.dispB, 0, 1);
          const pListen = clampVal(params.pListen, 0.55, 0.95);
          const psrCol = params.psrTest === 3 ? 3 : 2;
          const selHist = clampVal(sim.selHist === undefined ? 1 : sim.selHist, 0, 3);

          const pwlc = computeTigerPWLC(bCur, pListen);
          const hankel = computeTigerHankel(pListen);

          const isPwlcFocus = stepFocus === "pwlc" || stepFocus === "voi";
          const isHankelFocus = stepFocus === "hankel";
          const leftOp = isHankelFocus && !hKey ? 0.50 : 1.0;
          const rightOp = isPwlcFocus && !hKey ? 0.50 : 1.0;

          /* ---------- 左侧开放舞台：老虎 POMDP 1D 信念 PWLC 凸上包络 (x: 52..814) ---------- */
          const lg = S.el("g", { opacity: leftOp });
          g.appendChild(lg);

          S.richText(lg, {
            x: 54, y: 154, w: 468, h: 34,
            text: "老虎 POMDP：$\\alpha$-向量与 PWLC 凸上包络 $V^\\star(b)$",
            fontSize: 18.0, weight: 800, color: P.navy
          });
          mathPill(lg, S, {
            x: 810, y: 171, w: 234, h: 28, anchor: "end",
            text: "沿上包络拖动蓝色手柄 $b$",
            color: P.brand, bg: P.pale, fontSize: 12.2
          });

          // 坐标图卡片 (x: 54..810, y: 198..568)
          const envHot = hKey === "pwlc" || stepFocus === "pwlc";
          const voiHot = hKey === "voi" || stepFocus === "voi";
          lg.appendChild(S.el("rect", {
            x: 54, y: 198, width: 756, height: 370, rx: 12,
            fill: P.white, stroke: envHot ? P.brand : (voiHot ? P.purple : "#CBD5E1"),
            "stroke-width": (envHot || voiHot) ? 1.8 : 1.25
          }));

          const px = 122, py = 236, pw = 640, ph = 264;
          const yMin = -22, yMax = 12;
          const sx = v => px + clampVal(v, 0, 1) * pw;
          const sy = v => py + ph - ((clampVal(v, yMin, yMax) - yMin) / (yMax - yMin)) * ph;

          // 底部最优动作切换分区色带
          const xSwL = sx(pwlc.bSwitchL);
          const xSwR = sx(pwlc.bSwitchR);
          lg.appendChild(S.el("rect", { x: px, y: py + ph - 18, width: Math.max(0, xSwL - px), height: 18, fill: P.teal, "fill-opacity": 0.16 }));
          lg.appendChild(S.el("rect", { x: xSwL, y: py + ph - 18, width: Math.max(0, xSwR - xSwL), height: 18, fill: P.purple, "fill-opacity": 0.14 }));
          lg.appendChild(S.el("rect", { x: xSwR, y: py + ph - 18, width: Math.max(0, px + pw - xSwR), height: 18, fill: P.gold, "fill-opacity": 0.16 }));

          // 网格与坐标刻度
          [-20, -10, 0, 5, 10].forEach(yv => {
            const yy = sy(yv);
            lg.appendChild(S.el("line", {
              x1: px, y1: yy, x2: px + pw, y2: yy,
              stroke: yv === 0 ? "#94A3B8" : "#E2E8F0", "stroke-width": yv === 0 ? 1.3 : 1
            }));
            S.mathLabel(lg, {
              x: px - 10, y: yy, tex: fmtSigned(yv, 0),
              size: 11.6, color: P.subtle, anchor: "end", w: 46, h: 18
            });
          });
          [0, 0.25, 0.5, 0.75, 1.0].forEach(xv => {
            const xx = sx(xv);
            lg.appendChild(S.el("line", {
              x1: xx, y1: py, x2: xx, y2: py + ph, stroke: "#F1F5F9", "stroke-width": 1
            }));
            S.mathLabel(lg, {
              x: xx, y: py + ph + 16, tex: xv.toFixed(2),
              size: 11.4, color: P.subtle, w: 40, h: 18
            });
          });
          lg.appendChild(S.el("line", { x1: px, y1: py, x2: px, y2: py + ph, stroke: P.slate, "stroke-width": 1.5 }));
          lg.appendChild(S.el("line", { x1: px, y1: py + ph, x2: px + pw, y2: py + ph, stroke: P.slate, "stroke-width": 1.5 }));

          S.richText(lg, {
            x: 64, y: 206, w: 180, h: 24,
            text: "价值 $V(b)$", fontSize: 12.8, weight: 700, color: P.slate
          });
          S.richText(lg, {
            x: px + pw / 2 - 170, y: 536, w: 340, h: 24,
            text: "信念 $b = b(s_{\\mathrm{L}}) \\in [0, 1]$（两端确定，中心 $0.5$ 最模糊）",
            fontSize: 12.6, weight: 700, color: P.slate, align: "center"
          });

          // 最优动作切换阈值虚线 b1*, b2*（靠近中心时向外展开、靠近端轴时向内展开，全参数区间零碰撞）
          [pwlc.bSwitchL, pwlc.bSwitchR].forEach((thr, ti) => {
            if (thr > 0.03 && thr < 0.97) {
              const tx = sx(thr);
              lg.appendChild(S.el("line", {
                x1: tx, y1: sy(pwlc.vListen), x2: tx, y2: py + ph,
                stroke: P.purple, "stroke-width": 1.4, "stroke-dasharray": "4 3", opacity: 0.72
              }));
              const placeRight = ti === 0 ? thr < 0.16 : thr <= 0.84;
              S.mathLabel(lg, {
                x: placeRight ? tx + 5 : tx - 5, y: py + ph - 28,
                tex: `b_${ti + 1}^\\star=${thr.toFixed(2)}`,
                size: 10.8, color: P.purple, anchor: placeRight ? "start" : "end", w: 74, h: 18
              });
            }
          });

          // 3 条线性 α-向量直线
          const selA = sim.selectedAlpha;
          const alphaLines = [
            { id: "left", pts: [[0, 10], [1, -20]], col: P.teal, name: "开左门" },
            { id: "right", pts: [[0, -20], [1, 10]], col: P.gold, name: "开右门" },
            { id: "listen", pts: [[0, pwlc.vListen], [1, pwlc.vListen]], col: P.purple, name: "先倾听" }
          ];
          alphaLines.forEach(al => {
            const isSel = selA === al.id;
            const isDim = selA && !isSel;
            lg.appendChild(S.el("line", {
              x1: sx(al.pts[0][0]), y1: sy(al.pts[0][1]),
              x2: sx(al.pts[1][0]), y2: sy(al.pts[1][1]),
              stroke: al.col,
              "stroke-width": isSel ? 3.8 : 2.1,
              "stroke-dasharray": isSel ? undefined : "7 5",
              opacity: isDim ? 0.28 : 0.90
            }));
          });

          // 凸上包络折线 V*(b) = max_α <b, α>
          const envPts = [
            [0, 10],
            [pwlc.bSwitchL, pwlc.vListen],
            [pwlc.bSwitchR, pwlc.vListen],
            [1, 10]
          ];
          const envD = envPts.map((pt, i) => `${i === 0 ? "M" : "L"} ${sx(pt[0]).toFixed(1)} ${sy(pt[1]).toFixed(1)}`).join(" ");
          lg.appendChild(S.el("path", {
            d: envD, fill: "none", stroke: P.brand,
            "stroke-width": envHot ? 5.0 : 4.2, "stroke-linecap": "round", "stroke-linejoin": "round",
            opacity: selA ? 0.55 : 1.0
          }));

          // Jensen 割线示意（连接后验 (b^-, V_1(b^-)) 与 (b^+, V_1(b^+))，展示信息价值）
          if (pwlc.voiGross > 0.05 || voiHot) {
            const xM = sx(pwlc.bMinus), yM = sy(pwlc.vAtMinus);
            const xP = sx(pwlc.bPlus), yP = sy(pwlc.vAtPlus);
            lg.appendChild(S.el("line", {
              x1: xM, y1: yM, x2: xP, y2: yP,
              stroke: P.purple, "stroke-width": 2.4, "stroke-dasharray": "5 3", opacity: 0.9
            }));
            lg.appendChild(S.el("circle", { cx: xM, cy: yM, r: 4.5, fill: P.purple, stroke: P.white, "stroke-width": 1.4 }));
            lg.appendChild(S.el("circle", { cx: xP, cy: yP, r: 4.5, fill: P.purple, stroke: P.white, "stroke-width": 1.4 }));
            // 割线中点到谷底 V_1(b) 的垂直信息价值线段
            const hx0 = sx(bCur);
            const ySec = sy(pwlc.expPostV1);
            const yV1 = sy(pwlc.vNoListen);
            if (yV1 - ySec > 8) {
              lg.appendChild(S.el("line", {
                x1: hx0, y1: ySec, x2: hx0, y2: yV1,
                stroke: P.red, "stroke-width": 2.6
              }));
              lg.appendChild(S.el("circle", { cx: hx0, cy: ySec, r: 4.5, fill: P.red }));
            }
          }

          // 当前信念垂线与可拖动手柄（ch18-b3-belief）
          const hx = sx(bCur);
          const hy = sy(pwlc.vStar);
          lg.appendChild(S.el("line", {
            x1: hx, y1: hy, x2: hx, y2: py + ph,
            stroke: P.brand, "stroke-width": 1.5, "stroke-dasharray": "4 3", opacity: 0.72
          }));

          // 智能防裁切浮动读数盒
          const rbW = 204, rbH = 50;
          const rbx = clampVal(bCur > 0.56 ? hx - rbW - 18 : hx + 18, px + 6, px + pw - rbW - 6);
          const rby = clampVal(hy + 18, py + 8, py + ph - rbH - 22);
          lg.appendChild(S.el("rect", {
            x: rbx, y: rby, width: rbW, height: rbH, rx: 8,
            fill: "rgba(255,255,255,0.96)", stroke: P.brand, "stroke-width": 1.4,
            filter: "url(#rlm-shadow)"
          }));
          S.tex(lg, {
            x: rbx + 4, y: rby + 3, w: rbW - 8, h: 22,
            tex: `b = ${bCur.toFixed(2)},\\; V^\\star = ${fmtSigned(pwlc.vStar, 2)}`,
            fontSize: 12.6, color: P.brand, align: "center"
          });
          S.tex(lg, {
            x: rbx + 4, y: rby + 25, w: rbW - 8, h: 21,
            tex: `\\mathrm{VoI}(b) = ${fmtSigned(pwlc.voiGross, 2)}`,
            fontSize: 11.8, color: pwlc.voiGross > 0.05 ? P.purple : P.muted, align: "center"
          });

          S.draggable(lg, {
            id: "ch18-b3-belief",
            x: hx, y: hy, r: 11,
            color: P.brand,
            pulse: !isThumb && (stepFocus === "free" || voiHot),
            ctx,
            onDrag(svgX) {
              const raw = clampVal((svgX - px) / pw, 0, 1);
              const snapped = Math.round(raw * 50) / 50;
              params.bVal = snapped;
              sim.dispB = snapped;
              sim.userOverride = true;
              syncDockSlider(0, snapped, snapped.toFixed(2));
            }
          });

          // 左侧下方：3 张可点击 α-向量交互卡片 (x: 54..810, y: 582..750)
          const alphaCards = [
            {
              id: "left", title: "开左门 $\\alpha_{\\mathrm{L}}$", col: P.teal, bg: P.tealPale,
              vecTex: "(-20,\\; +10)", exprTex: "10 - 30b", val: pwlc.vLeft
            },
            {
              id: "listen", title: "先倾听 $\\alpha_{\\mathrm{listen}}$", col: P.purple, bg: P.purplePale,
              vecTex: `(${pwlc.vListen.toFixed(1)},\\; ${pwlc.vListen.toFixed(1)})`,
              exprTex: `30 p_{\\mathrm{obs}} - 21 = ${pwlc.vListen.toFixed(1)}`, val: pwlc.vListen
            },
            {
              id: "right", title: "开右门 $\\alpha_{\\mathrm{R}}$", col: P.gold, bg: P.goldPale,
              vecTex: "(+10,\\; -20)", exprTex: "30b - 20", val: pwlc.vRight
            }
          ];
          alphaCards.forEach((ac, idx) => {
            const cx = 54 + idx * 256;
            const cw = 244;
            const isWin = pwlc.activeId === ac.id;
            const isSel = selA === ac.id;
            const cg = S.el("g");
            cg.appendChild(S.el("rect", {
              x: cx, y: 582, width: cw, height: 116, rx: 10,
              fill: isSel || isWin ? ac.bg : P.white,
              stroke: ac.col, "stroke-width": isSel ? 2.6 : (isWin ? 2.0 : 1.15),
              "stroke-opacity": isSel || isWin ? 0.95 : 0.45
            }));
            S.richText(cg, {
              x: cx + 10, y: 590, w: cw - 20, h: 24,
              text: `${ac.title}${isWin ? " ★" : ""}`,
              fontSize: 13.4, weight: 800, color: ac.col, align: "center"
            });
            S.tex(cg, {
              x: cx + 8, y: 616, w: cw - 16, h: 24,
              tex: `\\alpha = ${ac.vecTex}`, fontSize: 12.2, color: P.slate, align: "center"
            });
            S.tex(cg, {
              x: cx + 8, y: 642, w: cw - 16, h: 22,
              tex: `\\langle b, \\alpha \\rangle = ${ac.exprTex}`, fontSize: 12.0, color: P.muted, align: "center"
            });
            S.tex(cg, {
              x: cx + 8, y: 666, w: cw - 16, h: 24,
              tex: `\\text{当前值：}\\;${fmtSigned(ac.val, 2)}`,
              fontSize: 13.2, color: isWin ? ac.col : P.navy, align: "center"
            });
            S.clickable(cg, () => {
              sim.userOverride = true;
              sim.selectedAlpha = sim.selectedAlpha === ac.id ? null : ac.id;
              if (ctx.rerender) ctx.rerender();
            });
            lg.appendChild(cg);
          });

          S.richText(lg, {
            x: 56, y: 708, w: 752, h: 42,
            text: "点击任意 $\\alpha$-向量卡片可单独高亮该超平面；当前最优动作：$" +
              (pwlc.activeId === "listen" ? "\\text{先倾听（赚取信息价值）}" : (pwlc.activeId === "left" ? "\\text{直接开左门}" : "\\text{直接开右门}")) + "$。",
            fontSize: 12.8, weight: 700, color: P.slate, lineHeight: 1.4
          });

          /* ---------- 中间轻量分隔线 ---------- */
          g.appendChild(S.el("line", {
            x1: 826, y1: 158, x2: 826, y2: 750, stroke: "#E2E8F0", "stroke-width": 1.2
          }));

          /* ---------- 右侧开放舞台：PSR 4×4 Hankel 矩阵低秩分解器 (x: 842..1554) ---------- */
          const rg = S.el("g", { opacity: rightOp });
          g.appendChild(rg);

          S.richText(rg, {
            x: 844, y: 154, w: 470, h: 34,
            text: "PSR Hankel 矩阵 $H_{\\mathcal{T},\\mathcal{H}}$ 与核心检验低秩分解",
            fontSize: 18.0, weight: 800, color: P.navy
          });
          mathPill(rg, S, {
            x: 1550, y: 171, w: 210, h: 28, anchor: "end",
            tex: "\\operatorname{rank}(H) = 2 \\le |\\mathcal{S}|",
            color: P.gold, bg: P.goldPale, fontSize: 12.2
          });

          // 右上卡片：4×4 Hankel 矩阵 (x: 844..1550, y: 198..506)
          const hankHot = hKey === "rank" || hKey === "psr" || isHankelFocus;
          rg.appendChild(S.el("rect", {
            x: 844, y: 198, width: 706, height: 308, rx: 12,
            fill: P.white, stroke: hankHot ? P.gold : "#CBD5E1",
            "stroke-width": hankHot ? 1.8 : 1.25
          }));
          S.richText(rg, {
            x: 862, y: 208, w: 460, h: 24,
            text: "历史—检验条件概率表 $H_{i,j} = \\mathbb{P}(t_j\\mid h_i)$（点击行/列聚焦）",
            fontSize: 13.6, weight: 800, color: P.navy
          });
          mathPill(rg, S, {
            x: 1536, y: 220, w: 180, h: 24, anchor: "end",
            text: "青框：核心检验基 $Q$", color: P.teal, bg: P.tealPale, fontSize: 11.8
          });

          // 矩阵坐标参数
          const mx = 1018, my = 290, mcw = 126, mch = 48;

          // 核心检验基 Q 外框（覆盖第 0、1 列）
          rg.appendChild(S.el("rect", {
            x: mx - 2, y: 240, width: 2 * mcw + 4, height: 48 + 4 * mch + 8, rx: 9,
            fill: P.tealPale, "fill-opacity": 0.42, stroke: P.teal,
            "stroke-width": hKey === "psr" ? 2.4 : 1.6, "stroke-dasharray": "5 3"
          }));

          // 列标题 t_1..t_4
          hankel.tests.forEach((tObj, cj) => {
            const cx = mx + cj * mcw;
            const isTarget = cj === psrCol;
            const hdrG = S.el("g");
            hdrG.appendChild(S.el("rect", {
              x: cx + 4, y: 246, width: mcw - 8, height: 36, rx: 7,
              fill: tObj.isCore ? P.tealPale : (isTarget ? P.goldPale : "#F8FAFC"),
              stroke: tObj.isCore ? P.teal : (isTarget ? P.gold : "#CBD5E1"),
              "stroke-width": isTarget || tObj.isCore ? 1.7 : 1.1
            }));
            S.tex(hdrG, {
              x: cx + 6, y: 250, w: mcw - 12, h: 28,
              tex: tObj.fullTex, fontSize: 11.8,
              color: tObj.isCore ? P.teal : (isTarget ? P.gold : P.slate), align: "center"
            });
            if (!tObj.isCore) {
              S.clickable(hdrG, () => {
                params.psrTest = cj;
                sim.userOverride = true;
                syncDockToggle(0, cj === 2 ? 0 : 1);
                if (ctx.rerender) ctx.rerender();
              });
            }
            rg.appendChild(hdrG);
          });

          // 行标题 h_1..h_4 与 16 个矩阵单元
          hankel.histories.forEach((hObj, ri) => {
            const ry = my + ri * mch;
            const isSelRow = ri === selHist;

            const rHdr = S.el("g");
            rHdr.appendChild(S.el("rect", {
              x: 860, y: ry + 4, width: 148, height: mch - 8, rx: 7,
              fill: isSelRow ? P.pale : "#F8FAFC",
              stroke: isSelRow ? P.brand : "#CBD5E1", "stroke-width": isSelRow ? 1.9 : 1.1
            }));
            S.tex(rHdr, {
              x: 864, y: ry + 8, w: 140, h: 32,
              tex: hObj.tex, fontSize: 12.2, color: isSelRow ? P.brand : P.navy, align: "center"
            });
            S.clickable(rHdr, () => {
              sim.selHist = ri;
              sim.userOverride = true;
              if (ctx.rerender) ctx.rerender();
            });
            rg.appendChild(rHdr);

            hankel.tests.forEach((tObj, cj) => {
              const cx = mx + cj * mcw;
              const val = hankel.H[ri][cj];
              const isCoreHit = isSelRow && tObj.isCore;
              const isTargetHit = isSelRow && cj === psrCol;

              const cellG = S.el("g");
              cellG.appendChild(S.el("rect", {
                x: cx + 4, y: ry + 4, width: mcw - 8, height: mch - 8, rx: 7,
                fill: isTargetHit ? P.goldPale : (isCoreHit ? "#CCFBF1" : (isSelRow ? "#F8FAFC" : P.white)),
                stroke: isTargetHit ? P.gold : (isCoreHit ? P.teal : "#CBD5E1"),
                "stroke-width": isTargetHit || isCoreHit ? 2.1 : 1.05
              }));
              S.tex(cellG, {
                x: cx + 6, y: ry + 10, w: mcw - 12, h: 28,
                tex: val.toFixed(4), fontSize: 14.0,
                color: isTargetHit ? P.gold : (isCoreHit ? P.teal : P.navy), align: "center"
              });
              S.clickable(cellG, () => {
                sim.selHist = ri;
                sim.userOverride = true;
                if (!tObj.isCore) {
                  params.psrTest = cj;
                  syncDockToggle(0, cj === 2 ? 0 : 1);
                }
                if (ctx.rerender) ctx.rerender();
              });
              rg.appendChild(cellG);
            });
          });

          // 右中卡片：纯可观测线性预测实时验证 (x: 844..1550, y: 520..640)
          const tSel = hankel.tests[psrCol];
          const hSel = hankel.histories[selHist];
          const pq1 = hankel.H[selHist][0];
          const pq2 = hankel.H[selHist][1];
          const predVal = tSel.m[0] * pq1 + tSel.m[1] * pq2;
          const m2Sign = tSel.m[1] >= 0 ? "+" : "-";

          rg.appendChild(S.el("rect", {
            x: 844, y: 520, width: 706, height: 118, rx: 12,
            fill: P.tealPale, stroke: P.teal, "stroke-opacity": 0.48, "stroke-width": 1.4
          }));
          S.richText(rg, {
            x: 862, y: 530, w: 670, h: 24,
            text: `纯可观测线性预测（不依赖隐态身份，仅由核心检验 $p(Q\\mid h_${selHist + 1})$ 线性和读出）：`,
            fontSize: 13.0, weight: 800, color: P.teal
          });
          S.tex(rg, {
            x: 858, y: 558, w: 678, h: 34,
            tex: `p(${tSel.tex}\\mid h_${selHist + 1}) = m_{${tSel.tex}}^\\top p(Q\\mid h_${selHist + 1}) = (${tSel.m[0].toFixed(3)})\\cdot ${pq1.toFixed(4)} ${m2Sign} (${Math.abs(tSel.m[1]).toFixed(3)})\\cdot ${pq2.toFixed(4)}`,
            fontSize: 13.6, color: P.navy, align: "center"
          });
          S.tex(rg, {
            x: 858, y: 596, w: 678, h: 32,
            tex: `= ${predVal.toFixed(4)} \\;\\equiv\\; H_{${selHist + 1},${psrCol + 1}}\\quad(\\text{零误差精确重构})`,
            fontSize: 14.4, color: P.gold, align: "center"
          });

          // 右下卡片：Hankel 低秩分解与奇异值谱 SVD 柱条 (x: 844..1550, y: 650..750)
          rg.appendChild(S.el("rect", {
            x: 844, y: 650, width: 706, height: 100, rx: 12,
            fill: "#F8FAFC", stroke: hKey === "rank" ? P.gold : "#CBD5E1",
            "stroke-width": hKey === "rank" ? 1.8 : 1.2
          }));
          S.tex(rg, {
            x: 858, y: 658, w: 300, h: 36,
            tex: "H_{4\\times 4} = B_{4\\times 2}\\,U_{2\\times 4}",
            fontSize: 15.2, color: P.navy, align: "left"
          });
          S.richText(rg, {
            x: 858, y: 696, w: 300, h: 46,
            text: "所有过去到未来的统计信息必经 $|\\mathcal{S}|=2$ 维瓶颈，故第 3、4 奇异值严格为零。",
            fontSize: 12.0, weight: 600, color: P.muted, lineHeight: 1.38
          });

          // 4 根奇异值紧凑柱条 (x: 1178..1534)
          const svCols = [P.brand, P.teal, "#CBD5E1", "#CBD5E1"];
          const svMax = Math.max(2.6, hankel.singulars[0] * 1.08);
          hankel.singulars.forEach((sv, si) => {
            const bx = 1184 + si * 88;
            const bw = 54;
            const maxH = 52;
            const bh = Math.max(3, (sv / svMax) * maxH);
            const by = 720 - bh;
            rg.appendChild(S.el("rect", {
              x: bx, y: by, width: bw, height: bh, rx: 4, fill: svCols[si]
            }));
            S.mathLabel(rg, {
              x: bx + bw / 2, y: by - 10, tex: sv.toFixed(2),
              size: 11.4, color: si < 2 ? svCols[si] : P.subtle, w: 50, h: 16
            });
            S.mathLabel(rg, {
              x: bx + bw / 2, y: 734, tex: `\\sigma_${si + 1}`,
              size: 12.2, color: si < 2 ? P.navy : P.subtle, w: 40, h: 18
            });
          });

          /* ---------- 底部联动 KaTeX 公式条 (y: 770..832) ---------- */
          S.linkedEq(g, {
            x: 54, y: 770, w: 1496, h: 60, fontSize: 15.8, ctx,
            tokens: [
              { tex: "V^\\star(b) = \\max_{\\alpha\\in\\Gamma}\\langle b, \\alpha \\rangle", key: "pwlc", color: P.brand, bg: P.pale, w: 288 },
              { tex: "\\Longrightarrow", w: 44 },
              { tex: "\\mathbb{E}[V(b')] \\ge V(P_a^\\top b)", key: "voi", color: P.purple, bg: P.purplePale, w: 250 },
              { tex: "\\;\\Big|\\;", w: 32 },
              { tex: "\\operatorname{rank}(H_{\\mathcal{T},\\mathcal{H}}) \\le |\\mathcal{S}|", key: "rank", color: P.gold, bg: P.goldPale, w: 256 },
              { tex: "\\Longrightarrow", w: 44 },
              { tex: "p(t\\mid h) = m_t^\\top p(Q\\mid h)", key: "psr", color: P.teal, bg: P.tealPale, w: 274 }
            ]
          });
        }
      },

      /* ====================================================================
         节拍 4（自测）：第 18 章随堂数学自测（完整离线 KaTeX 排版）
         ==================================================================== */
      {
        tag: "自测",
        shortTitle: "第 18 章随堂自测",
        title: "第 18 章随堂数学自测：贝叶斯滤子、PWLC 凸性与 PSR 秩界",
        core: "检验贝叶斯后验精确计算、PWLC 凸上包络的信息价值根源与 PSR Hankel 矩阵低秩分解原理",
        caption: "请完成下方 $3$ 道随堂数学自测题（含 $1$ 道非均匀先验贝叶斯后验精确计算），点击“检查答案”实时批改。",
        duration: 4,
        footer: "第 18 章随堂自测 · 覆盖贝叶斯滤子计算、PWLC 凸性证明与 Hankel 矩阵秩界",
        render(g, progress, params, S) {
          const P = S.P;
          const cols = [
            {
              x: 56, title: "一、观测混叠与信念充分态", accent: P.brand, bg: P.pale,
              lines: [
                "不同隐态 $s_1 \\neq s_2$ 落入同一观测纤维 $o$ 构成观测混叠",
                "无记忆策略 $\\pi(a\\mid o)$ 承受不可约控制间隙 $\\Delta_{\\mathrm{ctrl}} > 0$",
                "信念 $b_t(s) = \\mathbb{P}(S_t = s\\mid H_t) \\in \\Delta(\\mathcal{S})$ 恢复马尔可夫性"
              ]
            },
            {
              x: 558, title: "二、贝叶斯滤子与 PWLC 凸性", accent: P.teal, bg: P.tealPale,
              lines: [
                "转移预测 $b^- = P_a^\\top b_t$ 增熵；似然校正 $b_{t+1} \\propto O b^-$ 减熵",
                "最优价值 $V^\\star(b) = \\max_{\\alpha \\in \\Gamma} \\langle b, \\alpha \\rangle$ 分段线性且凸",
                "由 Jensen 不等式：$\\mathbb{E}[V^\\star(b_{t+1})\\mid b_t, a] \\ge V^\\star(P_a^\\top b_t)$"
              ]
            },
            {
              x: 1060, title: "三、PSR 与 Hankel 低秩分解", accent: P.gold, bg: P.goldPale,
              lines: [
                "摒弃隐态黑盒，以可执行检验成功概率 $p(t\\mid h)$ 定义状态",
                "Hankel 矩阵 $H_{\\mathcal{T},\\mathcal{H}} = B U$ 满足 $\\operatorname{rank}(H) \\le |\\mathcal{S}|$",
                "核心检验集 $Q$ 支撑纯可观测线性读出 $p(t\\mid h) = m_t^\\top p(Q\\mid h)$"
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
                x: c.x + 24, y: 254 + li * 76, w: 436, h: 64,
                text: ln, fontSize: 15.6, weight: 600, color: P.ink, lineHeight: 1.46
              });
            });
          });
        },
        questions: [
          {
            type: "number",
            prompt: "1. 设两隐态 $\\{s_1, s_2\\}$ 的当前先验信念为 $b_t = (0.4, 0.6)$。智能体执行不改变隐态的原地探测动作（$P_a = I$）并收到观测 $o_1$，已知观测似然 $O(o_1\\mid s_1) = 0.75$、$O(o_1\\mid s_2) = 0.25$。求贝叶斯更新后的后验信念 $b_{t+1}(s_1)$（可填分数 $2/3$ 或小数 $0.667$）。",
            answer: 2 / 3,
            tol: 0.01,
            explain: "阶段 A 因 $P_a = I$ 得 $b^- = (0.4, 0.6)$；阶段 B 分子为 $O(o_1\\mid s_1) b^-(s_1) = 0.75 \\times 0.4 = 0.30$，归一化证据 $Z = 0.75 \\times 0.4 + 0.25 \\times 0.6 = 0.45$，故后验 $b_{t+1}(s_1) = 0.30 / 0.45 = 2/3 \\approx 0.667$。"
          },
          {
            type: "choice",
            prompt: "2. 有限期 POMDP 最优价值函数 $V^\\star(b)$ 关于信念状态 $b \\in \\Delta(\\mathcal{S})$ 为何呈分段线性凸（PWLC），并由此推出哪项核心性质？",
            options: [
              "每项固定条件计划的期望回报是线性函数 $\\langle b, \\alpha \\rangle$，取有限极大值必为凸函数；结合贝叶斯鞅性 $\\mathbb{E}[b_{t+1}\\mid b_t, a] = P_a^\\top b_t$ 与 Jensen 不等式，观测信息价值恒非负",
              "因为香农熵 $\\mathcal{H}(b)$ 是关于信念 $b$ 的严格凸函数，从而保证最优价值在中心 $b = 0.5$ 处达到全局最大值",
              "因为观测概率矩阵 $O$ 必须为单位矩阵，所以价值函数在单纯形上退化为一条单一线性平面",
              "因为转移矩阵 $P_a$ 满足双随机性，使得确定端点处的价值严格低于中间高不确定区域的价值"
            ],
            answer: 0,
            explain: "固定条件策略树对应线性泛函 $\\langle b, \\alpha \\rangle$，有限族仿射函数的逐点上包络必分段线性且凸；由凸性与期望后验守恒可得 $\\mathbb{E}[V^\\star(b_{t+1})\\mid b_t,a] \\ge V^\\star(P_a^\\top b_t)$，即获取观测信息的期望价值恒非负。"
          },
          {
            type: "choice",
            prompt: "3. 若部分可观测系统底层存在有限隐状态空间 $\\mathcal{S}$，预测状态表示（PSR）的 Hankel 矩阵 $H_{\\mathcal{T},\\mathcal{H}}$（$H_{i,j} = \\mathbb{P}(t_j\\mid h_i)$）为何总存在有限核心检验集 $Q$ 实现纯可观测线性预测？",
            options: [
              "因为 $H_{\\mathcal{T},\\mathcal{H}}$ 的行数与列数必然各自不超过 $|\\mathcal{S}|$",
              "因为按全概率公式 $H_{\\mathcal{T},\\mathcal{H}} = B U$ 穿过内维 $|\\mathcal{S}|$，故 $\\operatorname{rank}(H_{\\mathcal{T},\\mathcal{H}}) \\le |\\mathcal{S}|$，选出极大线性无关列基 $Q$ 即可令任意检验满足 $p(t\\mid h) = m_t^\\top p(Q\\mid h)$",
              "因为所有未来检验之间彼此统计独立，联合概率直接等于单步概率连乘",
              "因为无记忆策略在任意部分可观测环境中均可达到与全历史策略相同的最优回报"
            ],
            answer: 1,
            explain: "给定当前隐状态 $s \\in \\mathcal{S}$，过去历史 $h_i$ 与未来检验 $t_j$ 条件独立，故 $H_{i,j} = \\sum_{s\\in\\mathcal{S}} \\mathbb{P}(s\\mid h_i)\\mathbb{P}(t_j\\mid s)$，矩阵乘积内维为 $|\\mathcal{S}|$ 锁定 $\\operatorname{rank}(H) \\le |\\mathcal{S}|$，核心检验基 $Q$ 即可完全线性表出全部未来预测。"
          }
        ]
      }
    ]
  });
})();
