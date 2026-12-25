/* ==========================================================================
   第 9 章：价值函数逼近与致命三元组 — v2.1 分步引导与 KaTeX 交互课
   严格对齐 Slides v2.1 Academic Blue 视觉语言与全课统一数学记号
   ========================================================================== */
(function () {
  "use strict";

  /* ==================== 通用数值、样条与 KaTeX 辅助工具 ==================== */
  function fmtSigned(v, digits = 2) {
    const n = Number(v);
    if (!isFinite(n)) return (0).toFixed(digits);
    if (Math.abs(n) < 5e-4) return (0).toFixed(digits);
    return (n > 0 ? "+" : "−") + Math.abs(n).toFixed(digits);
  }

  function fmtTeXSigned(v, digits = 2) {
    const n = Number(v);
    if (!isFinite(n)) return (0).toFixed(digits);
    if (Math.abs(n) < 5e-4) return (0).toFixed(digits);
    return (n > 0 ? "+" : "-") + Math.abs(n).toFixed(digits);
  }

  function mathPill(parent, S, {
    x, y, w = 160, h = 28, text, tex,
    color = S.P.brand, bg = S.P.pale, border,
    fontSize = 13.2, weight = 700, anchor = "middle", opacity = 1
  }) {
    const g = S.el("g", { opacity });
    const rx0 = anchor === "start" ? x : anchor === "end" ? x - w : x - w / 2;
    const ry0 = y - h / 2;
    g.appendChild(S.el("rect", {
      x: rx0, y: ry0, width: w, height: h, rx: h / 2,
      fill: bg, stroke: border || color, "stroke-opacity": 0.42, "stroke-width": 1.25
    }));
    const fo = S.el("foreignObject", { x: rx0 + 4, y: ry0, width: Math.max(10, w - 8), height: h });
    const div = document.createElementNS
      ? document.createElementNS("http://www.w3.org/1999/xhtml", "div")
      : document.createElement("div");
    div.setAttribute("class", "rlm-fo-math");
    div.setAttribute("style",
      `width:100%;height:100%;display:flex;align-items:center;justify-content:center;` +
      `font-size:${fontSize}px;font-weight:${weight};color:${color};white-space:nowrap;overflow:visible;`
    );
    div.innerHTML = tex !== undefined ? S.renderTeX(tex, false) : S.renderInlineTeX(text || "");
    fo.appendChild(div);
    g.appendChild(fo);
    parent.appendChild(g);
    return g;
  }

  function syncDockToggle(optionIdx) {
    try {
      if (typeof document === "undefined") return;
      const dock = document.getElementById("rlm-dock");
      if (!dock) return;
      const btns = dock.querySelectorAll(".rlm-seg-group .rlm-seg-btn");
      if (!btns || !btns.length) return;
      btns.forEach((b, i) => {
        if (b.classList) b.classList.toggle("active", i === optionIdx);
      });
    } catch (_) {}
  }

  function syncDockSlider(sliderIdx, value, formatted) {
    try {
      if (typeof document === "undefined") return;
      const dock = document.getElementById("rlm-dock");
      if (!dock) return;
      const ranges = dock.querySelectorAll("input[type='range']");
      const vals = dock.querySelectorAll(".rlm-ctrl-val");
      if (ranges && ranges[sliderIdx]) ranges[sliderIdx].value = String(value);
      if (vals && vals[sliderIdx]) vals[sliderIdx].textContent = formatted;
    } catch (_) {}
  }

  /* 单调三次 Hermite 样条（Fritsch–Carlson），保证表格与局部瓦片零虚假过冲 */
  function monotoneSplinePath(pts) {
    const n = pts.length;
    if (n === 0) return "";
    if (n === 1) return `M ${pts[0][0].toFixed(1)} ${pts[0][1].toFixed(1)}`;
    const dx = new Float64Array(n - 1);
    const dy = new Float64Array(n - 1);
    const m = new Float64Array(n - 1);
    for (let i = 0; i < n - 1; i++) {
      dx[i] = pts[i + 1][0] - pts[i][0];
      dy[i] = pts[i + 1][1] - pts[i][1];
      m[i] = dx[i] !== 0 ? dy[i] / dx[i] : 0;
    }
    const t = new Float64Array(n);
    t[0] = m[0];
    t[n - 1] = m[n - 2];
    for (let i = 1; i < n - 1; i++) {
      t[i] = m[i - 1] * m[i] <= 0 ? 0 : (m[i - 1] + m[i]) * 0.5;
    }
    for (let i = 0; i < n - 1; i++) {
      if (Math.abs(m[i]) < 1e-9) {
        t[i] = 0;
        t[i + 1] = 0;
      } else {
        const a = t[i] / m[i];
        const b = t[i + 1] / m[i];
        const h = Math.hypot(a, b);
        if (h > 3) {
          const s = 3 / h;
          t[i] = s * a * m[i];
          t[i + 1] = s * b * m[i];
        }
      }
    }
    let d = `M ${pts[0][0].toFixed(1)} ${pts[0][1].toFixed(1)}`;
    for (let i = 0; i < n - 1; i++) {
      const h = dx[i] / 3;
      const c1x = pts[i][0] + h;
      const c1y = pts[i][1] + t[i] * h;
      const c2x = pts[i + 1][0] - h;
      const c2y = pts[i + 1][1] - t[i + 1] * h;
      d += ` C ${c1x.toFixed(1)} ${c1y.toFixed(1)}, ${c2x.toFixed(1)} ${c2y.toFixed(1)}, ${pts[i + 1][0].toFixed(1)} ${pts[i + 1][1].toFixed(1)}`;
    }
    return d;
  }

  /* ==================== 节拍 1：8 态梯度内积核矩阵 K(s, s~) ==================== */
  function computeKernelMatrix(repr, width) {
    const N = 8;
    const K = Array.from({ length: N }, () => new Float64Array(N));

    if (repr === "tabular") {
      for (let i = 0; i < N; i++) K[i][i] = 1.0;
      return K;
    }

    if (repr === "tile") {
      const span = width + 0.65;
      for (let i = 0; i < N; i++) {
        for (let j = 0; j < N; j++) {
          K[i][j] = Math.max(0, 1 - Math.abs(i - j) / span);
        }
      }
      return K;
    }

    // 全局耦合特征：4 个归一化全局基函数，构成精确正半定 Gram 矩阵，同时产生远端正向泛化与负向干扰
    const feats = [];
    const freqScale = 0.60 + (4 - width) * 0.22;
    for (let i = 0; i < N; i++) {
      const x = (i - 3.5) / 3.5;
      const f = [
        0.42,
        Math.cos(Math.PI * 0.72 * freqScale * x),
        Math.sin(Math.PI * 0.92 * freqScale * x),
        0.78 * Math.cos(Math.PI * 1.55 * freqScale * x)
      ];
      const norm = Math.sqrt(f.reduce((a, b) => a + b * b, 0)) || 1;
      feats.push(f.map(v => v / norm));
    }
    for (let i = 0; i < N; i++) {
      for (let j = 0; j < N; j++) {
        let dot = 0;
        for (let k = 0; k < 4; k++) dot += feats[i][k] * feats[j][k];
        K[i][j] = dot;
      }
    }
    return K;
  }

  /* ==================== 节拍 2：Baird 七态星形精确 2D 不变子空间线性代数 ==================== */
  // 经典 7 态、7 权 Baird 星形：
  //   上态 s1..s6 估值 2 w_i + w_7，底枢纽 s7 估值 2 w_7，奖励恒为 0，精确解 w* = 0。
  //   对称平面 w_1 = ... = w_6 = w_upper 在半梯度 TD、TDC 与 Emphatic TD 期望算子下严格不变。
  const BAIRD_OP_CACHE = new Map();

  function inv7(A) {
    const n = 7;
    const M = A.map((r, i) => r.concat(Array.from({ length: n }, (_, j) => (i === j ? 1 : 0))));
    for (let i = 0; i < n; i++) {
      let piv = i;
      for (let r = i + 1; r < n; r++) {
        if (Math.abs(M[r][i]) > Math.abs(M[piv][i])) piv = r;
      }
      const tmp = M[i]; M[i] = M[piv]; M[piv] = tmp;
      const d = M[i][i] || 1e-12;
      for (let j = 0; j < 2 * n; j++) M[i][j] /= d;
      for (let r = 0; r < n; r++) {
        if (r !== i) {
          const f = M[r][i];
          for (let j = 0; j < 2 * n; j++) M[r][j] -= f * M[i][j];
        }
      }
    }
    return M.map(r => r.slice(n));
  }

  function mul7(X, Y) {
    return X.map((_, i) => Y[0].map((__, j) => {
      let s = 0;
      for (let k = 0; k < 7; k++) s += X[i][k] * Y[k][j];
      return s;
    }));
  }

  function tr7(X) {
    return X[0].map((_, j) => X.map(r => r[j]));
  }

  function restrictTo2D(M) {
    const eu = [1, 1, 1, 1, 1, 1, 0];
    const e7 = [0, 0, 0, 0, 0, 0, 1];
    const mv = x => M.map(r => {
      let s = 0;
      for (let j = 0; j < 7; j++) s += r[j] * x[j];
      return s;
    });
    const ru = mv(eu);
    const r7 = mv(e7);
    return [
      [ru[0], r7[0]],
      [ru[6], r7[6]]
    ];
  }

  function spectralRadius2(M, alpha) {
    const a = 1 + alpha * M[0][0];
    const b = alpha * M[0][1];
    const c = alpha * M[1][0];
    const d = 1 + alpha * M[1][1];
    const tr = a + d;
    const det = a * d - b * c;
    const disc = tr * tr - 4 * det;
    if (disc >= 0) {
      const s = Math.sqrt(disc);
      return Math.max(Math.abs((tr + s) * 0.5), Math.abs((tr - s) * 0.5));
    }
    return Math.hypot(tr * 0.5, Math.sqrt(-disc) * 0.5);
  }

  function getBairdOperators(gamma) {
    const key = gamma.toFixed(3);
    if (BAIRD_OP_CACHE.has(key)) return BAIRD_OP_CACHE.get(key);

    const Phi = Array.from({ length: 7 }, (_, s) => {
      const v = new Array(7).fill(0);
      if (s < 6) { v[s] = 2; v[6] = 1; } else { v[6] = 2; }
      return v;
    });
    const zero7 = () => Array.from({ length: 7 }, () => new Array(7).fill(0));
    const Atd7 = zero7();
    const C7 = zero7();
    const Aetd7 = zero7();

    // 强调分布 m = d_b + gamma P_pi^T m，归一化后为精确概率分布
    const mRaw = [1 / 7, 1 / 7, 1 / 7, 1 / 7, 1 / 7, 1 / 7, (1 + 6 * gamma) / (7 * Math.max(1e-4, 1 - gamma))];
    const mSum = mRaw.reduce((a, b) => a + b, 0);
    const mBar = mRaw.map(v => v / mSum);

    for (let s = 0; s < 7; s++) {
      for (let i = 0; i < 7; i++) {
        for (let j = 0; j < 7; j++) {
          const diff = gamma * Phi[6][j] - Phi[s][j];
          Atd7[i][j] += (1 / 7) * Phi[s][i] * diff;
          Aetd7[i][j] += mBar[s] * Phi[s][i] * diff;
          C7[i][j] += (1 / 7) * Phi[s][i] * Phi[s][j];
        }
      }
    }

    const Cinv7 = inv7(C7);
    const Atdc7 = mul7(tr7(Atd7), mul7(Cinv7, Atd7)).map(r => r.map(v => -v));
    const res = {
      td: restrictTo2D(Atd7),
      tdc: restrictTo2D(Atdc7),
      etd: restrictTo2D(Aetd7),
      m7Ratio: mBar[6]
    };
    BAIRD_OP_CACHE.set(key, res);
    return res;
  }

  function traceBairdTraj(M, w0u, w07, alpha, steps, stepScale = 1, clipBound = 22) {
    const pts = [[w0u, w07]];
    let x = w0u, y = w07;
    const aEff = alpha * stepScale;
    for (let k = 1; k <= steps; k++) {
      const dx = aEff * (M[0][0] * x + M[0][1] * y);
      const dy = aEff * (M[1][0] * x + M[1][1] * y);
      x += dx;
      y += dy;
      if (!isFinite(x) || !isFinite(y) || Math.hypot(x, y) > clipBound) {
        const r = Math.hypot(x, y) || 1;
        pts.push([(x / r) * clipBound, (y / r) * clipBound]);
        while (pts.length <= steps) pts.push(pts[pts.length - 1]);
        break;
      }
      pts.push([x, y]);
    }
    return pts;
  }

  /* ==================== 节拍 3：Tsitsiklis–Van Roy 2D 几何投影引擎 ==================== */
  // 两态马尔可夫链：s1 -> s2 (1.0)，s2 -> 0.25 s1 + 0.75 s2；平稳分布 (0.20, 0.80)，零奖励。
  const TVR_P = [[0, 1], [0.25, 0.75]];
  const TVR_DPI = 0.20;

  function computeProjectionGeom(v1, v2, mu1, gamma) {
    const mu2 = 1 - mu1;
    const tv1 = gamma * (TVR_P[0][0] * v1 + TVR_P[0][1] * v2);
    const tv2 = gamma * (TVR_P[1][0] * v1 + TVR_P[1][1] * v2);
    const dotMu = (a1, a2, b1, b2) => mu1 * a1 * b1 + mu2 * a2 * b2;
    const normMu = (a1, a2) => Math.sqrt(Math.max(1e-12, dotMu(a1, a2, a1, a2)));
    const normInf = (a1, a2) => Math.max(Math.abs(a1), Math.abs(a2));

    const vMu = normMu(v1, v2);
    const tvMu = normMu(tv1, tv2);
    const vInf = Math.max(1e-9, normInf(v1, v2));
    const tvInf = normInf(tv1, tv2);

    const denom = Math.max(1e-12, dotMu(v1, v2, v1, v2));
    const c = dotMu(v1, v2, tv1, tv2) / denom;
    const p1 = c * v1;
    const p2 = c * v2;
    const pMu = normMu(p1, p2);

    return {
      v: [v1, v2],
      tv: [tv1, tv2],
      piv: [p1, p2],
      c,
      vMu,
      tvMu,
      pMu,
      infRatio: tvInf / vInf,
      bellMuRatio: tvMu / vMu,
      compRatio: Math.abs(c),
      ellipseA: vMu / Math.sqrt(Math.max(1e-6, mu1)),
      ellipseB: vMu / Math.sqrt(Math.max(1e-6, mu2))
    };
  }

  /* ==================== 注册第 9 章 ==================== */
  window.RLMorph.register({
    id: "ch09",
    num: 9,
    title: "价值函数逼近与致命三元组",
    subtitle: "分步演示参数共享下的梯度内积与状态耦合、Baird 七态星形反例中的离策略发散与梯度修正，以及投影 Bellman 算子在离策略分布下的几何扩张证明。",
    takeaway: "参数共享使单步更新按特征梯度内积联动影响其他状态；函数逼近、自举与离策略三者同现会诱发 Baird 星形发散（致命三元组）；同策略线性 TD 唯一收敛至投影不动点，而离策略分布错配可令投影 Bellman 算子严格扩张。",
    tags: ["梯度内积", "参数共享", "致命三元组", "Baird 星形反例", "正交投影", "TDC / Emphatic TD"],
    footer: "第 9 章 · 价值函数逼近与致命三元组（对齐课程教材第 9 章 Baird 反例与 Tsitsiklis–Van Roy 几何证明）",

    beats: [
      /* ==================== 节拍 1：概念 — 参数共享下的梯度内积与状态耦合 ==================== */
      {
        tag: "概念",
        shortTitle: "梯度内积与耦合",
        title: "参数共享下的梯度内积 $\\nabla\\hat{v}(s)^\\top\\nabla\\hat{v}(\\tilde{s})$ 与状态耦合",
        core: "更新状态 $s$ 时，任意状态 $\\tilde{s}$ 的价值估计按梯度内积同步变化：$\\Delta\\hat{v}(\\tilde{s}) \\approx \\alpha\\,\\delta\\,\\nabla\\hat{v}(s)^\\top\\nabla\\hat{v}(\\tilde{s})$",
        caption: "沿四个微步骤依次观察表格正交、局部瓦片编码与全局耦合特征下，单步更新状态 $s_4$ 如何经梯度内积矩阵 $K(s,\\tilde{s})$ 传导至其他状态 $\\tilde{s}$。",
        duration: 29.0,
        steps: [
          {
            short: "更新单一状态 s",
            focus: "tabular",
            duration: 7.0,
            caption: "【表格正交】仅对状态 $s_4$ 施加正向 TD 误差 $\\delta > 0$：各态特征向量两两正交，故所有 $\\tilde{s} \\neq s_4$ 均满足 $\\Delta\\hat{v}(\\tilde{s}) = 0$——零干扰，但也零泛化。",
            onEnter(sim, p) {
              p.repr = "tabular";
              syncDockToggle(0);
              if (!sim) return;
              sim.focusS = 3;
              sim.targetDelta = 1.85;
              sim.delta = 0.0;
              sim.autoLift = true;
              sim.disp.fill(0);
              sim.vel.fill(0);
              sim.hoverCol = null;
              sim.hoverRow = null;
            }
          },
          {
            short: "局部特征带来正向泛化",
            focus: "tile",
            duration: 7.0,
            caption: "【局部瓦片编码】切换至局部重叠特征并再次抬升 $s_4$：邻近状态 $s_3, s_5$ 因正内积 $\\nabla\\hat{v}(s_4)^\\top\\nabla\\hat{v}(\\tilde{s}) > 0$ 平滑同步上升，实现局部正向泛化且不波及远端。",
            onEnter(sim, p) {
              p.repr = "tile";
              syncDockToggle(1);
              if (!sim) return;
              sim.focusS = 3;
              sim.targetDelta = 1.85;
              sim.delta = 0.0;
              sim.autoLift = true;
              sim.disp.fill(0);
              sim.vel.fill(0);
              sim.hoverCol = null;
              sim.hoverRow = null;
            }
          },
          {
            short: "全局特征诱发远端干扰",
            focus: "global",
            duration: 7.5,
            caption: "【全局耦合特征】在全局共享特征下抬升 $s_4$，对照右侧 $8\\times 8$ 矩阵 $K(s,\\tilde{s})$ 的第 $s_4$ 行可见：远端状态 $\\tilde{s}$ 会同时产生正向泛化与负向干扰。",
            onEnter(sim, p) {
              p.repr = "global";
              syncDockToggle(2);
              if (!sim) return;
              sim.focusS = 3;
              sim.targetDelta = 1.85;
              sim.delta = 0.0;
              sim.autoLift = true;
              sim.disp.fill(0);
              sim.vel.fill(0);
              sim.hoverCol = null;
              sim.hoverRow = null;
            }
          },
          {
            short: "自由拖动与点击探索",
            focus: "free",
            duration: 7.5,
            caption: "【自由探索】上下拖动金色 $\\delta$ 手柄改变误差大小与正负号，点击任意状态 $s_1,\\dots,s_8$ 或右侧矩阵行切换更新态，并在下方自由切换表示方式与耦合带宽。",
            onEnter(sim) {
              if (!sim) return;
              sim.autoLift = false;
              if (Math.abs(sim.delta) < 0.25) sim.delta = 1.85;
            }
          }
        ],
        controls: [
          {
            id: "repr",
            type: "toggle",
            label: "特征表示",
            options: [
              { value: "tabular", label: "表格正交" },
              { value: "tile", label: "局部瓦片编码" },
              { value: "global", label: "全局耦合特征" }
            ],
            default: "global"
          },
          { id: "alpha", type: "slider", label: "步长 $\\alpha$", min: 0.20, max: 0.85, step: 0.05, default: 0.65, format: v => v.toFixed(2) },
          { id: "width", type: "slider", label: "耦合带宽", min: 1, max: 4, step: 1, default: 2 },
          {
            id: "pulse",
            type: "button",
            label: "重播单步更新 $\\delta$",
            tone: "teal",
            onClick(_p, sim) {
              if (!sim) return;
              sim.targetDelta = Math.abs(sim.delta) > 0.25 ? sim.delta : 1.85;
              sim.delta = 0.0;
              sim.disp.fill(0);
              sim.vel.fill(0);
              sim.manualReplayT = 0.0;
              sim.autoLift = false;
            }
          },
          {
            id: "reset",
            type: "button",
            label: "↺ 重置",
            onClick(_p, _sim, actions) {
              actions.reset();
            }
          }
        ],
        sim: {
          init(p) {
            const K = computeKernelMatrix(p.repr, p.width);
            const focusS = 3; // 0-indexed => s_4
            const delta = 1.85;
            const disp = Array.from({ length: 8 }, (_, j) => p.alpha * delta * K[focusS][j]);
            return {
              focusS,
              delta,
              targetDelta: 1.85,
              autoLift: false,
              manualReplayT: null,
              disp,
              vel: new Array(8).fill(0),
              hoverRow: null,
              hoverCol: null,
              dragHold: 0.0
            };
          },
          onParamChange(sim, id, p) {
            if (!sim) return;
            if (id === "repr") {
              sim.autoLift = false;
              if (Math.abs(sim.delta) < 0.25) sim.delta = sim.targetDelta || 1.85;
            }
            const K = computeKernelMatrix(p.repr, p.width);
            for (let j = 0; j < 8; j++) {
              const tgt = p.alpha * sim.delta * K[sim.focusS][j];
              sim.vel[j] += (tgt - sim.disp[j]) * 0.9;
            }
          },
          step(sim, dt, p, stepCtx) {
            if (!sim) return;
            const sc = stepCtx || {};
            if (sim.manualReplayT !== null) {
              sim.manualReplayT = Math.min(1, sim.manualReplayT + dt * 0.45);
              sim.delta = sim.targetDelta * (1 - Math.pow(1 - sim.manualReplayT, 3));
              if (sim.manualReplayT >= 1) sim.manualReplayT = null;
            } else if (sim.autoLift && sc.stepFocus && sc.stepFocus !== "free") {
              // 缓慢平滑地将 δ 从 0 抬升至目标值，便于清晰观察响应传播
              const u = Math.max(0, Math.min(1, ((sc.stepT || 0) - 0.06) / 0.46));
              const ease = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
              sim.delta = sim.targetDelta * ease;
            }

            const K = computeKernelMatrix(p.repr, p.width);
            sim.dragHold = Math.max(0, (sim.dragHold || 0) - dt);
            const isTight = sim.dragHold > 0;
            // 较 v2.0 放慢约 2.5 倍的沉稳临界阻尼，画面柔和易读
            const omega = isTight ? 14.0 : 6.0;
            const zeta = isTight ? 0.96 : 0.90;
            const sub = 2;
            const h = Math.min(0.04, dt) / sub;
            for (let s = 0; s < sub; s++) {
              for (let j = 0; j < 8; j++) {
                const target = p.alpha * sim.delta * K[sim.focusS][j];
                const acc = omega * omega * (target - sim.disp[j]) - 2 * zeta * omega * sim.vel[j];
                sim.vel[j] += acc * h;
                sim.disp[j] += sim.vel[j] * h;
              }
            }
          }
        },
        render(g, t, p, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const K = computeKernelMatrix(p.repr, p.width);
          const sim = ctx.sim || {
            focusS: 3, delta: 1.85, targetDelta: 1.85,
            disp: Array.from({ length: 8 }, (_, j) => p.alpha * 1.85 * K[3][j]),
            vel: new Array(8).fill(0), hoverRow: null, hoverCol: null
          };

          const stepFocus = ctx.stepFocus || "free";
          const focusIdx = sim.focusS;
          const delta = sim.delta;
          const targetDisp = Array.from({ length: 8 }, (_, j) => p.alpha * delta * K[focusIdx][j]);
          const disp = (ctx.isThumbnail || !ctx.playing) ? targetDisp : sim.disp;
          const hKey = ctx.hoverKey || null;

          // 默认展示代表性的远端状态或邻近状态用于底部数值联动
          let defaultInspect = (focusIdx + 1) % 8;
          if (p.repr === "global") {
            let minVal = 1e9, minIdx = 0;
            for (let j = 0; j < 8; j++) {
              if (j !== focusIdx && K[focusIdx][j] < minVal) {
                minVal = K[focusIdx][j];
                minIdx = j;
              }
            }
            defaultInspect = minIdx;
          }
          const inspectCol = sim.hoverCol !== null ? sim.hoverCol : defaultInspect;
          const inspectRow = sim.hoverRow !== null ? sim.hoverRow : focusIdx;

          /* ---------- 左侧开放舞台：8 态价值变化曲线 (x: 56..842, y: 158..752) ---------- */
          S.richText(g, {
            x: 56, y: 162, w: 410, h: 34,
            text: "状态价值单步改变量 $\\Delta\\hat{v}(\\tilde{s})$",
            fontSize: 18, weight: 800, color: P.navy, align: "left", lineHeight: 1.2
          });

          const leftHintText = stepFocus === "tabular"
            ? "步骤 1：表格正交（仅 $s_4$ 变化）"
            : stepFocus === "tile"
              ? "步骤 2：局部瓦片（邻近 $s_3,s_5$ 同步上升）"
              : stepFocus === "global"
                ? "步骤 3：全局耦合（远端正负偏移并存）"
                : "上下拖动 $\\delta$ 手柄 · 点击 $s_1\\text{--}s_8$ 切换";
          const leftHintCol = stepFocus === "tabular" ? P.slate : (stepFocus === "tile" ? P.teal : (stepFocus === "global" ? P.red : P.brand));
          const leftHintBg = stepFocus === "tabular" ? "#F1F5F9" : (stepFocus === "tile" ? P.tealPale : (stepFocus === "global" ? P.redPale : P.pale));
          mathPill(g, S, {
            x: 842, y: 176, w: 326, h: 28, anchor: "end",
            text: leftHintText, color: leftHintCol, bg: leftHintBg, fontSize: 12.8
          });

          const plotX = 112, plotW = 708, zeroY = 456, scaleY = 74;
          const colW = plotW / 8;
          const xs = Array.from({ length: 8 }, (_, j) => plotX + (j + 0.5) * colW);
          const ys = Array.from({ length: 8 }, (_, j) => zeroY - S.clamp(disp[j], -2.25, 2.25) * scaleY);
          const wavePts = xs.map((x, j) => [x, ys[j]]);

          // 引导性舞台说明带（步进聚焦，清晰不挡曲线）
          const stepBanner = stepFocus === "tabular"
            ? "观察焦点：仅当前状态 $s_4$ 抬升，所有 $\\tilde{s}\\neq s_4$ 保持 $\\Delta\\hat{v}(\\tilde{s})=0$"
            : stepFocus === "tile"
              ? "观察焦点：邻近状态 $s_3, s_5$ 按正内积 $\\nabla\\hat{v}(s_4)^\\top\\nabla\\hat{v}(\\tilde{s})>0$ 平滑上升"
              : stepFocus === "global"
                ? "观察焦点：抬升 $s_4$ 同时拉动远端状态产生蓝色正泛化与红色负干扰"
                : null;
          if (stepBanner) {
            S.richText(g, {
              x: plotX, y: 202, w: plotW, h: 36,
              text: stepBanner, fontSize: 13.8, weight: 700,
              color: leftHintCol, align: "center", lineHeight: 1.4,
              bg: leftHintBg, border: leftHintCol, rx: 8, pad: 6
            });
          }

          // 局部瓦片步骤高亮邻近泛化带（s_3..s_5）
          if (stepFocus === "tile" && p.repr === "tile") {
            const xL = xs[Math.max(0, focusIdx - 1)] - colW * 0.45;
            const xR = xs[Math.min(7, focusIdx + 1)] + colW * 0.45;
            g.appendChild(S.el("rect", {
              x: xL, y: 256, width: xR - xL, height: zeroY - 256, rx: 8,
              fill: P.teal, "fill-opacity": 0.06, stroke: P.teal, "stroke-opacity": 0.28,
              "stroke-width": 1.3, "stroke-dasharray": "5 4"
            }));
          }

          // 淡雅网格线与 Y 轴数值刻度
          [-2, -1, 0, 1, 2].forEach(lv => {
            const yy = zeroY - lv * scaleY;
            g.appendChild(S.el("line", {
              x1: plotX - 6, y1: yy, x2: plotX + plotW + 8, y2: yy,
              stroke: lv === 0 ? P.slate : "#E2E8F0",
              "stroke-width": lv === 0 ? 1.8 : 1,
              "stroke-dasharray": lv === 0 ? undefined : "4 4"
            }));
            g.appendChild(S.el("text", {
              x: plotX - 14, y: yy + 5, fill: lv === 0 ? P.navy : P.subtle,
              "font-size": 12.5, "font-weight": lv === 0 ? 800 : 600, "text-anchor": "end",
              "font-family": "ui-monospace, Menlo, monospace"
            }, lv > 0 ? `+${lv.toFixed(1)}` : lv.toFixed(1)));
          });

          S.mathLabel(g, {
            x: plotX + plotW + 12, y: zeroY, tex: "\\Delta=0",
            size: 12.5, color: P.subtle, anchor: "start", w: 54, h: 24
          });

          // 正/负区域裁剪路径：蓝色正泛化与红色负干扰
          const clipDefs = S.el("defs");
          const cPos = S.el("clipPath", { id: "ch09-b1-pos" });
          cPos.appendChild(S.el("rect", { x: plotX - 10, y: 244, width: plotW + 20, height: zeroY - 244 }));
          const cNeg = S.el("clipPath", { id: "ch09-b1-neg" });
          cNeg.appendChild(S.el("rect", { x: plotX - 10, y: zeroY, width: plotW + 20, height: 650 - zeroY }));
          clipDefs.appendChild(cPos);
          clipDefs.appendChild(cNeg);
          g.appendChild(clipDefs);

          const curveD = monotoneSplinePath(wavePts);
          const areaD = `${curveD} L ${xs[7].toFixed(1)} ${zeroY.toFixed(1)} L ${xs[0].toFixed(1)} ${zeroY.toFixed(1)} Z`;

          const waveHighlight = hKey === "dv" || hKey === "kernel";
          g.appendChild(S.el("path", {
            d: areaD, fill: P.brandLight, "fill-opacity": waveHighlight ? 0.24 : 0.15,
            "clip-path": "url(#ch09-b1-pos)"
          }));
          g.appendChild(S.el("path", {
            d: areaD, fill: P.redLight, "fill-opacity": waveHighlight ? 0.24 : 0.16,
            "clip-path": "url(#ch09-b1-neg)"
          }));

          if (sim.hoverCol !== null) {
            const hxLine = xs[sim.hoverCol];
            g.appendChild(S.el("line", {
              x1: hxLine, y1: 248, x2: hxLine, y2: 656,
              stroke: P.teal, "stroke-width": 1.8, "stroke-dasharray": "5 4", opacity: 0.78
            }));
          }

          g.appendChild(S.el("path", {
            d: curveD, fill: "none", stroke: P.brand,
            "stroke-width": waveHighlight ? 4.0 : 3.2, "stroke-linecap": "round",
            "clip-path": "url(#ch09-b1-pos)"
          }));
          g.appendChild(S.el("path", {
            d: curveD, fill: "none", stroke: P.red,
            "stroke-width": waveHighlight ? 4.0 : 3.2, "stroke-linecap": "round",
            "clip-path": "url(#ch09-b1-neg)"
          }));

          // 各状态的连杆、节点、KaTeX 状态芯片与精确数值
          for (let j = 0; j < 8; j++) {
            const xj = xs[j];
            const yj = ys[j];
            const val = disp[j];
            const isFocus = j === focusIdx;
            const isHoverCol = sim.hoverCol === j;
            const stemColor = isFocus ? P.gold : (val >= -1e-3 ? P.brand : P.red);

            g.appendChild(S.el("line", {
              x1: xj, y1: zeroY, x2: xj, y2: yj,
              stroke: stemColor,
              "stroke-width": isFocus ? 3.2 : (isHoverCol ? 3.0 : 2.2),
              opacity: Math.abs(val) < 0.015 ? 0.32 : 0.90
            }));

            if (Math.abs(val) > 0.04 || isFocus || isHoverCol) {
              g.appendChild(S.el("circle", {
                cx: xj, cy: yj, r: isFocus ? 16 : (isHoverCol ? 15 : 12),
                fill: isFocus ? "url(#glow-gold)" : (val >= 0 ? "url(#glow-brand)" : "url(#glow-red)")
              }));
            }
            g.appendChild(S.el("circle", {
              cx: xj, cy: yj, r: isFocus ? 7.6 : (isHoverCol ? 8.2 : 6.5),
              fill: isFocus ? P.gold : (Math.abs(val) < 0.015 ? "#94A3B8" : stemColor),
              stroke: P.white, "stroke-width": 2.4
            }));

            // 底部 KaTeX 状态芯片 s_j / \tilde{s}_j
            const chipY = 682;
            const chipBg = isFocus ? P.gold : (isHoverCol ? P.tealPale : "#F8FAFC");
            const chipBorder = isFocus ? P.gold : (isHoverCol ? P.teal : "#CBD5E1");
            const chipTxtCol = isFocus ? P.white : (isHoverCol ? P.teal : P.navy);
            g.appendChild(S.el("rect", {
              x: xj - 25, y: chipY - 14, width: 50, height: 28, rx: 14,
              fill: chipBg, stroke: chipBorder, "stroke-width": isFocus || isHoverCol ? 1.8 : 1.15
            }));
            S.mathLabel(g, {
              x: xj, y: chipY, tex: isFocus ? `s_${j + 1}` : `\\tilde{s}_${j + 1}`,
              size: 13.8, color: chipTxtCol, anchor: "middle", w: 44, h: 24
            });

            g.appendChild(S.el("text", {
              x: xj, y: 722,
              fill: Math.abs(targetDisp[j]) < 0.005 ? P.subtle : (isFocus ? P.gold : (targetDisp[j] > 0 ? P.brand : P.red)),
              "font-size": 13, "font-weight": 800, "text-anchor": "middle",
              "font-family": "ui-monospace, Menlo, monospace"
            }, fmtSigned(targetDisp[j], 2)));

            const hit = S.el("rect", {
              x: xj - colW * 0.46, y: 244, width: colW * 0.92, height: 472,
              fill: "transparent"
            });
            S.clickable(hit, () => {
              sim.focusS = j;
              sim.autoLift = false;
              if (Math.abs(sim.delta) < 0.25) sim.delta = 1.85;
              const Kn = computeKernelMatrix(p.repr, p.width);
              for (let m = 0; m < 8; m++) {
                sim.vel[m] += 1.8 * Math.sign(sim.delta || 1) * Kn[j][m];
              }
              if (ctx.rerender) ctx.rerender();
            });
            if (typeof hit.addEventListener === "function") {
              hit.addEventListener("pointerenter", () => {
                if (sim.hoverCol !== j) {
                  sim.hoverCol = j;
                  sim.hoverRow = sim.focusS;
                  if (ctx.rerender) ctx.rerender();
                }
              });
              hit.addEventListener("pointerleave", () => {
                if (sim.hoverCol === j) {
                  sim.hoverCol = null;
                  sim.hoverRow = null;
                  if (ctx.rerender) ctx.rerender();
                }
              });
            }
            g.appendChild(hit);
          }

          // 当前更新态 s 上的金色 TD 误差矢量 δ 与可拖拽手柄
          const fx = xs[focusIdx];
          const handleY = zeroY - S.clamp(delta, -2.15, 2.15) * scaleY;
          const deltaHot = hKey === "delta";
          const alphaHot = hKey === "alpha";

          if (Math.abs(handleY - zeroY) > 12) {
            S.arrow(g, {
              x1: fx, y1: zeroY, x2: fx, y2: handleY + (delta >= 0 ? 15 : -15),
              color: P.gold, width: deltaHot ? 4.2 : 3.2, marker: "arr-gold", dashed: true
            });
          }

          if (alphaHot && Math.abs(delta) > 0.25) {
            const peakY = ys[focusIdx];
            const bx = fx + 22;
            g.appendChild(S.el("path", {
              d: `M ${bx - 5} ${handleY} L ${bx} ${handleY} L ${bx} ${peakY} L ${bx - 5} ${peakY}`,
              fill: "none", stroke: P.teal, "stroke-width": 2.4
            }));
            mathPill(g, S, {
              x: bx + 8, y: (handleY + peakY) / 2, w: 96, h: 24, anchor: "start",
              tex: `\\times\\alpha = ${p.alpha.toFixed(2)}`, color: P.teal, bg: P.tealPale, fontSize: 12.2
            });
          }

          S.draggable(g, {
            id: "b1-delta",
            x: fx, y: handleY, r: deltaHot ? 14 : 12,
            color: P.gold, pulse: !ctx.isThumbnail && stepFocus === "free",
            ctx,
            onDrag(_sx, sy) {
              const raw = (zeroY - sy) / scaleY;
              sim.delta = S.clamp(raw, -2.15, 2.15);
              sim.targetDelta = sim.delta;
              sim.autoLift = false;
              sim.manualReplayT = null;
              sim.dragHold = 0.20;
              const Kn = computeKernelMatrix(p.repr, p.width);
              for (let m = 0; m < 8; m++) {
                const tgt = p.alpha * sim.delta * Kn[sim.focusS][m];
                sim.disp[m] = S.lerp(sim.disp[m], tgt, 0.55);
              }
            }
          });

          const badgeY = delta >= 0 ? Math.max(256, handleY - 27) : Math.min(646, handleY + 28);
          mathPill(g, S, {
            x: fx, y: badgeY, w: 112, h: 26, anchor: "middle",
            tex: `\\delta = ${fmtTeXSigned(delta, 2)}`, color: P.gold, bg: P.goldPale, fontSize: 12.8
          });

          /* ---------- 右侧开放舞台：8×8 梯度内积矩阵 K(s, s~) (x: 884..1550, y: 158..752) ---------- */
          const rightOpacity = stepFocus === "tabular" ? 0.52 : (stepFocus === "tile" ? 0.84 : 1.0);
          const rg = S.el("g", { opacity: rightOpacity });
          g.appendChild(rg);

          S.richText(rg, {
            x: 888, y: 162, w: 430, h: 34,
            text: "梯度内积矩阵 $K(s,\\tilde{s}) = \\nabla\\hat{v}(s)^\\top\\nabla\\hat{v}(\\tilde{s})$",
            fontSize: 17.5, weight: 800, color: P.navy, align: "left", lineHeight: 1.2
          });
          mathPill(rg, S, {
            x: 1548, y: 176, w: 214, h: 28, anchor: "end",
            text: "点击任意行切换更新态 $s$", color: P.brand, bg: P.pale, fontSize: 12.6
          });

          const hx = 958, hy = 248, cs = 54;
          S.richText(rg, {
            x: hx, y: 196, w: 8 * cs, h: 24,
            text: "受连带影响状态 $\\tilde{s}$",
            fontSize: 13.5, weight: 800, color: P.slate, align: "center", lineHeight: 1.2
          });
          S.richText(rg, {
            x: 882, y: 214, w: 74, h: 26,
            text: "更新态 $s$",
            fontSize: 12.8, weight: 800, color: P.gold, align: "right", lineHeight: 1.2
          });

          for (let i = 0; i < 8; i++) {
            const isRowAct = i === focusIdx;
            const isColHover = i === sim.hoverCol;
            S.mathLabel(rg, {
              x: hx + i * cs + cs / 2, y: hy - 14,
              tex: `\\tilde{s}_${i + 1}`, size: 13.2,
              color: isColHover ? P.teal : (isRowAct ? P.gold : P.muted),
              anchor: "middle", w: 42, h: 24
            });
            S.mathLabel(rg, {
              x: hx - 8, y: hy + i * cs + cs / 2,
              tex: `s_${i + 1}`, size: 13.2,
              color: isRowAct ? P.gold : P.muted,
              anchor: "end", w: 42, h: 24
            });

            for (let j = 0; j < 8; j++) {
              const v = K[i][j];
              const cx = hx + j * cs, cy = hy + i * cs;
              let fill = P.white;
              if (v > 0.01) {
                fill = `rgba(30,64,175,${(0.08 + Math.min(1, v) * 0.72).toFixed(2)})`;
              } else if (v < -0.01) {
                fill = `rgba(185,28,28,${(0.08 + Math.min(1, -v) * 0.72).toFixed(2)})`;
              }
              const cellG = S.el("g");
              const dimRow = (hKey === "kernel" || stepFocus === "global") && i !== focusIdx;
              cellG.appendChild(S.el("rect", {
                x: cx, y: cy, width: cs, height: cs, fill,
                opacity: dimRow ? 0.42 : 1,
                stroke: (sim.hoverRow === i && sim.hoverCol === j) ? P.teal : "#CBD5E1",
                "stroke-width": (sim.hoverRow === i && sim.hoverCol === j) ? 2.6 : 1
              }));
              const txtCol = Math.abs(v) > 0.52 ? P.white : P.navy;
              cellG.appendChild(S.el("text", {
                x: cx + cs / 2, y: cy + cs / 2 + 4.5, fill: txtCol,
                opacity: dimRow ? 0.52 : 1,
                "font-size": 11.8, "font-weight": i === focusIdx ? 800 : 600, "text-anchor": "middle",
                "font-family": "ui-monospace, Menlo, monospace"
              }, v.toFixed(2)));

              S.clickable(cellG, () => {
                sim.focusS = i;
                sim.autoLift = false;
                if (Math.abs(sim.delta) < 0.25) sim.delta = 1.85;
                if (ctx.rerender) ctx.rerender();
              });
              if (typeof cellG.addEventListener === "function") {
                cellG.addEventListener("pointerenter", () => {
                  if (sim.hoverRow !== i || sim.hoverCol !== j) {
                    sim.hoverRow = i;
                    sim.hoverCol = j;
                    if (ctx.rerender) ctx.rerender();
                  }
                });
                cellG.addEventListener("pointerleave", () => {
                  if (sim.hoverRow === i && sim.hoverCol === j) {
                    sim.hoverRow = null;
                    sim.hoverCol = null;
                    if (ctx.rerender) ctx.rerender();
                  }
                });
              }
              rg.appendChild(cellG);
            }
          }

          // 金色框高亮当前激活行 s
          rg.appendChild(S.el("rect", {
            x: hx - 2, y: hy + focusIdx * cs - 2, width: 8 * cs + 4, height: cs + 4,
            fill: "none", stroke: P.gold, "stroke-width": 3.4, rx: 4, "pointer-events": "none"
          }));

          if (sim.hoverCol !== null) {
            rg.appendChild(S.el("rect", {
              x: hx + sim.hoverCol * cs - 1, y: hy - 1, width: cs + 2, height: 8 * cs + 2,
              fill: "none", stroke: P.teal, "stroke-width": 2.2, "stroke-dasharray": "5 3", rx: 3, "pointer-events": "none"
            }));
          }

          // 右侧色条与统计读数 (x: 1412..1548)
          const cbDefs = S.el("defs");
          const lg = S.el("linearGradient", { id: "ch09-b1-cb", x1: "0%", y1: "0%", x2: "0%", y2: "100%" });
          lg.appendChild(S.el("stop", { offset: "0%", "stop-color": "#1E40AF", "stop-opacity": 0.86 }));
          lg.appendChild(S.el("stop", { offset: "50%", "stop-color": "#FFFFFF", "stop-opacity": 1 }));
          lg.appendChild(S.el("stop", { offset: "100%", "stop-color": "#B91C1C", "stop-opacity": 0.86 }));
          cbDefs.appendChild(lg);
          rg.appendChild(cbDefs);

          const cbX = 1416, cbY = 252, cbW = 16, cbH = 196;
          rg.appendChild(S.el("rect", { x: cbX, y: cbY, width: cbW, height: cbH, rx: 4, fill: "url(#ch09-b1-cb)", stroke: "#CBD5E1", "stroke-width": 1 }));
          [
            { y: cbY + 11, t: "+1.0 正泛化", c: P.brand },
            { y: cbY + cbH / 2 + 4, t: "0.0 正交", c: P.muted },
            { y: cbY + cbH - 2, t: "−1.0 负干扰", c: P.red }
          ].forEach(tk => {
            rg.appendChild(S.el("text", { x: cbX + 22, y: tk.y, fill: tk.c, "font-size": 12, "font-weight": 700 }, tk.t));
          });

          let posSum = 0, negSum = 0;
          for (let j = 0; j < 8; j++) {
            if (j === focusIdx) continue;
            if (K[focusIdx][j] > 0) posSum += K[focusIdx][j];
            else negSum += Math.abs(K[focusIdx][j]);
          }
          const statX = 1416;
          rg.appendChild(S.el("line", { x1: statX, y1: 470, x2: 1546, y2: 470, stroke: P.rule, "stroke-width": 1.2 }));
          S.richText(rg, {
            x: statX, y: 482, w: 132, h: 24,
            text: "同向泛化 $\\Sigma_+$", fontSize: 12.6, weight: 700, color: P.muted
          });
          rg.appendChild(S.el("text", {
            x: statX, y: 530, fill: P.brand, "font-size": 21, "font-weight": 800,
            "font-family": "ui-monospace, Menlo, monospace"
          }, `+${posSum.toFixed(2)}`));

          S.richText(rg, {
            x: statX, y: 552, w: 132, h: 24,
            text: "反向干扰 $\\Sigma_-$", fontSize: 12.6, weight: 700, color: P.muted
          });
          rg.appendChild(S.el("text", {
            x: statX, y: 600, fill: negSum > 0.01 ? P.red : P.green, "font-size": 21, "font-weight": 800,
            "font-family": "ui-monospace, Menlo, monospace"
          }, negSum > 0.01 ? `−${negSum.toFixed(2)}` : "0.00"));

          const modeTag = p.repr === "tabular" ? "零泛化 / 零干扰" : (p.repr === "tile" ? "局部正向泛化" : "远端正负耦合");
          const modeCol = p.repr === "tabular" ? P.slate : (p.repr === "tile" ? P.teal : P.red);
          rg.appendChild(S.el("text", { x: statX, y: 638, fill: P.subtle, "font-size": 12, "font-weight": 700 }, "当前机制"));
          rg.appendChild(S.el("text", { x: statX, y: 662, fill: modeCol, "font-size": 13.8, "font-weight": 800 }, modeTag));

          // 矩阵下方实时单元格配对说明（全 KaTeX）
          const kPair = K[inspectRow][inspectCol];
          const dPair = p.alpha * delta * K[focusIdx][inspectCol];
          S.richText(rg, {
            x: 908, y: 700, w: 540, h: 36,
            text: `核项 $K(s_${inspectRow + 1},\\tilde{s}_${inspectCol + 1}) = ${fmtTeXSigned(kPair, 2)}$　·　连带改变量 $\\Delta\\hat{v}(\\tilde{s}_${inspectCol + 1}) = ${fmtTeXSigned(dPair, 2)}$`,
            fontSize: 14, weight: 700, color: P.slate, align: "center", lineHeight: 1.4
          });

          /* ---------- 底部联动公式带 (y: 772..832, 100% KaTeX) ---------- */
          const kActive = K[focusIdx][inspectCol];
          const dvActive = p.alpha * delta * kActive;
          S.linkedEq(g, {
            x: 56, y: 772, w: 1492, h: 60, fontSize: 18, ctx,
            tokens: [
              { tex: "\\Delta\\hat{v}(\\tilde{s})", key: "dv", color: P.brand, bg: P.pale, w: 118 },
              { tex: "\\approx", w: 38 },
              { tex: "\\alpha", key: "alpha", color: P.teal, bg: P.tealPale, w: 50 },
              { tex: "\\cdot", w: 22 },
              { tex: "\\delta", key: "delta", color: P.gold, bg: P.goldPale, w: 50 },
              { tex: "\\cdot", w: 22 },
              { tex: "\\nabla\\hat{v}(s)^\\top\\nabla\\hat{v}(\\tilde{s})", key: "kernel", color: P.purple, bg: P.purplePale, w: 224 },
              {
                tex: `= ${p.alpha.toFixed(2)} \\times (${fmtTeXSigned(delta, 2)}) \\times (${fmtTeXSigned(kActive, 2)}) = ${fmtTeXSigned(dvActive, 2)}`,
                color: P.slate,
                w: 470
              }
            ]
          });
        }
      },

      /* ==================== 节拍 2：算法 — Baird 七态星形反例：离策略发散与梯度修正 ==================== */
      {
        tag: "算法",
        shortTitle: "Baird 星形反例",
        title: "Baird 七态星形反例：离策略发散与梯度修正",
        core: "离策略分布 $D_b$ 破坏矩阵 $A = \\Phi^\\top D_b(\\gamma P_\\pi - I)\\Phi$ 的稳定性，半梯度 TD 持续发散；TDC 与 Emphatic TD 稳健收敛至 $\\mathbf{w}^\\star = \\mathbf{0}$",
        caption: "分四步拆解 Baird 七态星形反例：先理解星形结构与离策略偏差，再观察半梯度 TD 如何经共享权重与自举发散，继而对照 TDC 与 Emphatic TD 的收敛轨线，最后自由拖动初值验证。",
        duration: 29.5,
        steps: [
          {
            short: "认识星形结构与离策略偏差",
            focus: "star",
            duration: 7.0,
            caption: "【星形与离策略偏差】Baird 七态星形中奖励恒为 $r \\equiv 0$，精确权重为 $\\mathbf{w}^\\star = \\mathbf{0}$。行为策略 $b$ 以 $6/7$ 均匀访问上态 $s_1\\text{--}s_6$，而目标策略 $\\pi$ 恒跃迁至 $s_7$，采样分布与目标分布明显错配。",
            onEnter(sim, p) {
              p.algo = "compare";
              syncDockToggle(3);
              if (!sim) return;
              sim.w0u = -1.15;
              sim.w07 = 2.20;
              sim.stepFloat = 0;
              sim.stepIdx = 0;
              sim.beadFrom = 6;
              sim.beadTo = 1;
              sim.beadT = 0;
              sim.visitPulse.fill(0);
              sim.userOverride = false;
            }
          },
          {
            short: "半梯度离策略 TD 发散",
            focus: "td",
            duration: 7.5,
            caption: "【半梯度 TD 发散】上态 $s_1\\text{--}s_6$ 与枢纽 $s_7$ 共享权重 $w_7$：更新上态推高 $w_7$ 并抬升 $\\hat{v}(s_7)$，再经自举反哺上态，使红色半梯度轨线沿不稳定方向发散（$\\rho(I+\\alpha A) > 1$）。",
            onEnter(sim, p) {
              p.algo = "td";
              syncDockToggle(0);
              if (!sim) return;
              sim.stepFloat = 0;
              sim.stepIdx = 0;
              sim.userOverride = false;
            }
          },
          {
            short: "TDC 与 Emphatic TD 恢复收敛",
            focus: "compare",
            duration: 7.5,
            caption: "【梯度修正恢复收敛】同屏叠绘 TDC（蓝色，沿 MSPBE 谷底下降）与 Emphatic TD（青色，按强调分布重加权）：二者谱半径均满足 $\\rho < 1$，从同一初值 $\\mathbf{w}_0$ 稳步收拢至 $\\mathbf{w}^\\star = \\mathbf{0}$。",
            onEnter(sim, p) {
              p.algo = "compare";
              syncDockToggle(3);
              if (!sim) return;
              sim.stepFloat = 0;
              sim.stepIdx = 0;
              sim.userOverride = false;
            }
          },
          {
            short: "拖动初值与步长验证",
            focus: "free",
            duration: 7.5,
            caption: "【自由验证】在相平面内任意拖动金色初值手柄 $\\mathbf{w}_0$，并调节步长 $\\alpha$、折扣率 $\\gamma$ 或切换单个算法视图，检验任意非零初值下的稳定与发散边界。",
            onEnter(sim) {
              if (!sim) return;
              if (sim.stepFloat < 105) {
                sim.stepFloat = 105;
                sim.stepIdx = 105;
              }
            }
          }
        ],
        controls: [
          {
            id: "algo",
            type: "toggle",
            label: "算法视图",
            options: [
              { value: "td", label: "半梯度 TD" },
              { value: "tdc", label: "TDC 梯度 TD" },
              { value: "etd", label: "Emphatic TD" },
              { value: "compare", label: "三算法对照" }
            ],
            default: "compare"
          },
          { id: "alpha", type: "slider", label: "步长 $\\alpha$", min: 0.04, max: 0.24, step: 0.02, default: 0.14, format: v => v.toFixed(2) },
          { id: "gamma", type: "slider", label: "折扣率 $\\gamma$", min: 0.78, max: 0.99, step: 0.01, default: 0.93, format: v => v.toFixed(2) },
          {
            id: "stepBtn",
            type: "button",
            label: "⏭ 单步推进",
            tone: "teal",
            onClick(_p, sim, actions) {
              if (sim) sim.userOverride = true;
              actions.step(1);
            }
          },
          {
            id: "resetBtn",
            type: "button",
            label: "↺ 重置",
            onClick(_p, _sim, actions) {
              actions.reset();
            }
          }
        ],
        sim: {
          init() {
            return {
              w0u: -1.15,
              w07: 2.20,
              stepFloat: 0,
              stepIdx: 0,
              beadFrom: 6,
              beadTo: 1,
              beadT: 0,
              beadRng: 17,
              visitPulse: new Array(7).fill(0),
              userOverride: false
            };
          },
          onParamChange(sim, id) {
            if (!sim) return;
            if (id === "algo") sim.userOverride = true;
            if (sim.stepFloat < 24) {
              sim.stepFloat = 24;
              sim.stepIdx = 24;
            }
          },
          stepOnce(sim) {
            if (!sim) return;
            const MAX_K = 220;
            sim.stepFloat = Math.min(MAX_K, sim.stepFloat + 8);
            sim.stepIdx = Math.floor(sim.stepFloat);
            sim.beadRng = (sim.beadRng * 1103515245 + 12345) & 0x7fffffff;
            sim.beadFrom = sim.beadTo;
            sim.beadTo = (sim.beadRng % 7 === 0) ? 6 : (sim.beadRng % 6);
            sim.beadT = 0.6;
            sim.visitPulse[sim.beadTo] = 1.0;
          },
          step(sim, dt, _p, stepCtx) {
            if (!sim) return;
            const MAX_K = 220;
            const sc = stepCtx || {};
            const isStarIntro = sc.stepFocus === "star" && !sim.userOverride;

            if (!isStarIntro) {
              // 较 v2.0 放慢约 2.5 倍（原 26 步/秒 -> 现 10.5 步/秒）
              sim.stepFloat += dt * 10.5;
              if (sim.stepFloat > MAX_K + 42) {
                sim.stepFloat = 0;
              }
              sim.stepIdx = Math.min(MAX_K, Math.floor(sim.stepFloat));
            }

            // 行为策略 b 的缓慢采样光点（原 2.4 -> 现 0.90，清晰可追踪）
            sim.beadT += dt * (isStarIntro ? 0.85 : 0.95);
            if (sim.beadT >= 1.0) {
              sim.beadT -= 1.0;
              sim.visitPulse[sim.beadTo] = 1.0;
              sim.beadRng = (sim.beadRng * 1103515245 + 12345) & 0x7fffffff;
              sim.beadFrom = sim.beadTo;
              const draw = sim.beadRng % 7;
              sim.beadTo = draw === 6 ? 6 : draw;
            }
            for (let i = 0; i < 7; i++) {
              sim.visitPulse[i] = Math.max(0, sim.visitPulse[i] - dt * 1.1);
            }
          }
        },
        render(g, t, p, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const MAX_K = 220;
          const sim = ctx.sim || {
            w0u: -1.15, w07: 2.20, stepFloat: 95, stepIdx: 95,
            beadFrom: 2, beadTo: 6, beadT: 0.45, visitPulse: [0, 0, 0.4, 0, 0, 0, 0.8], userOverride: false
          };
          const stepFocus = ctx.stepFocus || "free";
          const isStarIntro = !ctx.isThumbnail && stepFocus === "star" && !sim.userOverride;
          const hKey = ctx.hoverKey || null;
          const kIdx = ctx.isThumbnail ? 115 : (isStarIntro ? 0 : S.clamp(sim.stepIdx, 0, MAX_K));

          const ops = getBairdOperators(p.gamma);
          const rhoTD = spectralRadius2(ops.td, p.alpha);
          const rhoTDC = spectralRadius2(ops.tdc, p.alpha);
          const rhoETD = spectralRadius2(ops.etd, p.alpha);

          const trajTD = traceBairdTraj(ops.td, sim.w0u, sim.w07, p.alpha, MAX_K, 1.0, 22);
          const trajTDC = traceBairdTraj(ops.tdc, sim.w0u, sim.w07, p.alpha, MAX_K, 1.0, 22);
          const trajTDCAsymp = traceBairdTraj(ops.tdc, trajTDC[MAX_K][0], trajTDC[MAX_K][1], p.alpha, 160, 22, 22);
          const trajETD = traceBairdTraj(ops.etd, sim.w0u, sim.w07, p.alpha, MAX_K, 1.0, 22);

          const curTD = trajTD[kIdx];
          const curTDC = trajTDC[kIdx];
          const curETD = trajETD[kIdx];
          const activeCur = p.algo === "tdc" ? curTDC : (p.algo === "etd" ? curETD : curTD);
          const activeDiv = (p.algo === "td" || p.algo === "compare") && rhoTD > 1.0001;

          /* ---------- 左侧开放舞台：Baird 七态星形结构 (x: 52..612, y: 158..754) ---------- */
          S.richText(g, {
            x: 54, y: 162, w: 326, h: 32,
            text: "Baird 七态星形（$r \\equiv 0,\\; \\mathbf{w}^\\star = \\mathbf{0}$）",
            fontSize: 17.2, weight: 800, color: P.navy, align: "left", lineHeight: 1.2
          });

          if (isStarIntro) {
            mathPill(g, S, {
              x: 610, y: 176, w: 224, h: 28, anchor: "end",
              text: "步骤 1：行为 $b$ 与目标 $\\pi$ 错配", color: P.brand, bg: P.pale, fontSize: 12.6
            });
          } else {
            mathPill(g, S, {
              x: 610, y: 176, w: 230, h: 28, anchor: "end",
              text: activeDiv
                ? `$\\rho(I+\\alpha A) = ${rhoTD.toFixed(3)} > 1$ 发散`
                : `$\\rho(I+\\alpha A) < 1$ 收敛`,
              color: activeDiv ? P.red : P.green,
              bg: activeDiv ? P.redPale : P.greenPale,
              fontSize: 12.5
            });
          }

          // 6 个上态拱形布局 + 底枢纽 s_7
          const starCx = 332, starCy = 414;
          const nodePos = [];
          for (let i = 0; i < 6; i++) {
            const ang = (-152 + i * 24.8) * (Math.PI / 180);
            nodePos.push([starCx + 216 * Math.cos(ang), starCy + 168 * Math.sin(ang)]);
          }
          const hubPos = [332, 444];
          nodePos.push(hubPos);

          const offHot = hKey === "off" || isStarIntro;
          const bootHot = hKey === "boot" || stepFocus === "td";
          const faHot = hKey === "fa";

          // 虚线行为策略 b 返上态弧线
          S.curveArrow(g, {
            x1: hubPos[0] - 38, y1: hubPos[1] + 6,
            qx: 164, qy: 442, x2: nodePos[0][0] + 6, y2: nodePos[0][1] + 28,
            color: offHot ? P.red : P.subtle, width: offHot ? 3.0 : 1.9,
            marker: offHot ? "arr-red" : "arr-muted", dashed: true
          });
          S.richText(g, {
            x: 52, y: 458, w: 204, h: 28,
            text: "行为 $b$：以 $6/7$ 均匀访上态",
            fontSize: 12.8, weight: 700, color: offHot ? P.red : P.muted, align: "center", lineHeight: 1.2
          });

          // 实线目标策略 π：所有上态指向 s_7 + s_7 自环
          for (let i = 0; i < 6; i++) {
            const [nx, ny] = nodePos[i];
            const dx = hubPos[0] - nx, dy = hubPos[1] - ny;
            const dist = Math.hypot(dx, dy) || 1;
            const ux = dx / dist, uy = dy / dist;
            S.arrow(g, {
              x1: nx + ux * 28, y1: ny + uy * 28,
              x2: hubPos[0] - ux * 38, y2: hubPos[1] - uy * 38,
              color: bootHot ? P.gold : P.brand, width: bootHot ? 2.8 : 2.1,
              marker: bootHot ? "arr-gold" : "arr-brand"
            });
          }
          S.curveArrow(g, {
            x1: hubPos[0] + 36, y1: hubPos[1] - 12,
            qx: hubPos[0] + 122, qy: hubPos[1] - 42,
            x2: hubPos[0] + 38, y2: hubPos[1] + 16,
            color: bootHot ? P.gold : P.brand, width: bootHot ? 3.2 : 2.4,
            marker: bootHot ? "arr-gold" : "arr-brand"
          });
          S.richText(g, {
            x: 424, y: 458, w: 184, h: 28,
            text: "目标 $\\pi$：恒指向 $s_7$",
            fontSize: 12.8, weight: 700, color: bootHot ? P.gold : P.brand, align: "center", lineHeight: 1.2
          });

          const vUpper = 2 * activeCur[0] + activeCur[1];
          const vHub = 2 * activeCur[1];
          const vCompareSafe = 2 * curETD[1];

          for (let i = 0; i < 7; i++) {
            const [nx, ny] = nodePos[i];
            const isHub = i === 6;
            const val = isHub ? vHub : vUpper;
            const mag = Math.abs(val);
            const danger = isStarIntro ? 0 : S.clamp((mag - 3.5) / 8.0, 0, 1);
            const rBase = isHub ? 30 : 23;
            const rLive = rBase + (isStarIntro ? 0 : (isHub ? 8 : 6) * Math.tanh(mag / 9.0));
            const pulse = sim.visitPulse[i] || 0;

            const glowId = danger > 0.35 ? "glow-red" : (mag < 0.8 ? "glow-teal" : "glow-brand");
            g.appendChild(S.el("circle", {
              cx: nx, cy: ny, r: rLive + 11 + danger * 12 + pulse * 9,
              fill: `url(#${glowId})`, opacity: 0.42 + danger * 0.45
            }));

            const strokeCol = faHot ? P.purple : (danger > 0.35 ? P.red : (isHub ? P.teal : P.brand));
            const fillCol = danger > 0.35 ? P.redPale : (isHub ? P.tealPale : P.pale);
            g.appendChild(S.el("circle", {
              cx: nx, cy: ny, r: rLive, fill: fillCol,
              stroke: strokeCol, "stroke-width": isHub || faHot ? 3.0 : 2.3
            }));

            if (isHub && p.algo === "compare" && !isStarIntro) {
              const rSafe = 5 + 8 * Math.tanh(Math.abs(vCompareSafe) / 6);
              g.appendChild(S.el("circle", {
                cx: nx, cy: ny, r: rSafe, fill: P.teal, "fill-opacity": 0.22,
                stroke: P.teal, "stroke-width": 1.3, "stroke-dasharray": "3 2"
              }));
            }

            S.mathLabel(g, {
              x: nx, y: ny - 7, tex: `s_${i + 1}`,
              size: isHub ? 15 : 13.5, color: P.navy, anchor: "middle", w: 38, h: 22
            });
            g.appendChild(S.el("text", {
              x: nx, y: ny + 14, fill: danger > 0.35 ? P.red : P.slate,
              "font-size": 11.4, "font-weight": 700, "text-anchor": "middle",
              "font-family": "ui-monospace, Menlo, monospace"
            }, Math.abs(val) > 99 ? (val > 0 ? ">99" : "<-99") : fmtSigned(val, 1)));
          }

          // 行为策略采样光点
          if (!ctx.isThumbnail) {
            const fromP = nodePos[sim.beadFrom] || nodePos[0];
            const toP = nodePos[sim.beadTo] || hubPos;
            const bt = S.easeInOut(S.clamp(sim.beadT, 0, 1));
            const bx = S.lerp(fromP[0], toP[0], bt);
            const by = S.lerp(fromP[1], toP[1], bt) - Math.sin(bt * Math.PI) * 18;
            g.appendChild(S.el("circle", { cx: bx, cy: by, r: 12, fill: "url(#glow-gold)" }));
            g.appendChild(S.el("circle", { cx: bx, cy: by, r: 5.5, fill: P.goldLight, stroke: P.white, "stroke-width": 2 }));
          }

          // 共享特征参数化公式行（100% KaTeX）
          S.richText(g, {
            x: 54, y: 506, w: 558, h: 32,
            text: "$s_1\\text{--}s_6:\\; \\hat{v} = 2w_{\\mathrm{upper}} + w_7 \\quad\\cdot\\quad s_7:\\; \\hat{v} = 2w_7$",
            fontSize: 13.5, weight: 700, color: faHot ? P.purple : P.slate, align: "center", lineHeight: 1.3
          });

          // 底部 7 维权重范数演化曲线（使用独立 KaTeX 标题避免原始字符）
          const normSeries = (pts, endK) => {
            const out = [];
            const lim = Math.max(2, endK);
            for (let i = 0; i <= lim; i += 2) {
              out.push(Math.min(20, Math.sqrt(6 * pts[i][0] * pts[i][0] + pts[i][1] * pts[i][1])));
            }
            return out;
          };
          const spData = isStarIntro
            ? [Math.sqrt(6 * sim.w0u * sim.w0u + sim.w07 * sim.w07), Math.sqrt(6 * sim.w0u * sim.w0u + sim.w07 * sim.w07)]
            : (p.algo === "tdc" ? normSeries(trajTDC, kIdx)
              : (p.algo === "etd" ? normSeries(trajETD, kIdx) : normSeries(trajTD, kIdx)));
          const spCol = isStarIntro ? P.gold : (p.algo === "tdc" ? P.brand : (p.algo === "etd" ? P.teal : P.red));
          const spYMax = isStarIntro ? 8 : ((p.algo === "td" || p.algo === "compare") ? 20 : Math.max(5, Math.ceil(spData[0] * 1.25)));

          const spG = S.el("g", { opacity: isStarIntro ? 0.55 : 1.0 });
          g.appendChild(spG);
          S.sparkline(spG, {
            x: 58, y: 548, w: 552, h: 158,
            data: spData, yMin: 0, yMax: spYMax,
            color: spCol, refLine: 0, refColor: P.green,
            title: ""
          });
          S.richText(spG, {
            x: 70, y: 553, w: 530, h: 26,
            text: isStarIntro
              ? "权重范数 $\\|\\mathbf{w}_k\\|_2$（当前处于初值 $k = 0$，下一步启动迭代）"
              : (p.algo === "compare"
                ? "权重范数 $\\|\\mathbf{w}_k\\|_2$ 对照（红：半梯度 TD 发散 · 蓝/青：TDC 与 ETD 收敛）"
                : `权重范数 $\\|\\mathbf{w}_k\\|_2$ 演化（步数 $k = ${kIdx} / ${MAX_K}$）`),
            fontSize: 12.6, weight: 700, color: P.slate, align: "left", lineHeight: 1.2
          });

          if (p.algo === "compare" && !isStarIntro) {
            const padL = 10, padR = 10, padT = 26, padB = 10;
            const sw = 552 - padL - padR, sh = 158 - padT - padB;
            const syS = v => 548 + padT + sh - S.clamp(v / spYMax, 0, 1) * sh;
            [
              { arr: normSeries(trajETD, kIdx), col: P.teal, dash: false },
              { arr: normSeries(trajTDC, kIdx), col: P.brand, dash: true }
            ].forEach(s => {
              if (s.arr.length < 2) return;
              const d = s.arr.map((v, idx) => `${idx === 0 ? "M" : "L"} ${(58 + padL + (idx / (s.arr.length - 1)) * sw).toFixed(1)} ${syS(v).toFixed(1)}`).join(" ");
              spG.appendChild(S.el("path", {
                d, fill: "none", stroke: s.col, "stroke-width": 2.3,
                "stroke-dasharray": s.dash ? "5 3" : undefined, "stroke-linecap": "round"
              }));
            });
          }

          const nTD = Math.sqrt(6 * curTD[0] * curTD[0] + curTD[1] * curTD[1]);
          const nTDC = Math.sqrt(6 * curTDC[0] * curTDC[0] + curTDC[1] * curTDC[1]);
          const nETD = Math.sqrt(6 * curETD[0] * curETD[0] + curETD[1] * curETD[1]);
          S.richText(g, {
            x: 54, y: 718, w: 560, h: 30,
            text: `$k=${kIdx}:\\quad \\|\\mathbf{w}_{\\mathrm{TD}}\\|_2 = ${nTD > 19.9 ? ">20" : nTD.toFixed(2)},\\quad \\|\\mathbf{w}_{\\mathrm{TDC}}\\|_2 = ${nTDC.toFixed(2)},\\quad \\|\\mathbf{w}_{\\mathrm{ETD}}\\|_2 = ${nETD.toFixed(2)}$`,
            fontSize: 13.0, weight: 700, color: P.slate, align: "center", lineHeight: 1.3
          });

          /* ---------- 右侧开放舞台：2D 约化权重相平面 (x: 644..1550, y: 158..754) ---------- */
          S.richText(g, {
            x: 648, y: 162, w: 460, h: 32,
            text: "二维约化权重相平面 $(w_{\\mathrm{upper}},\\, w_7)$",
            fontSize: 17.5, weight: 800, color: P.navy, align: "left", lineHeight: 1.2
          });
          const rightHint = isStarIntro
            ? "步骤 1：初值 $\\mathbf{w}_0$ 与精确解 $\\mathbf{w}^\\star = \\mathbf{0}$"
            : stepFocus === "td"
              ? "步骤 2：半梯度 TD 沿不稳定模态发散"
              : stepFocus === "compare"
                ? "步骤 3：TDC 与 Emphatic TD 恢复收敛"
                : "直接拖动金色初值手柄 $\\mathbf{w}_0$ 实时重算";
          mathPill(g, S, {
            x: 1548, y: 176, w: 306, h: 28, anchor: "end",
            text: rightHint,
            color: stepFocus === "td" ? P.red : P.brand,
            bg: stepFocus === "td" ? P.redPale : P.pale,
            fontSize: 12.6
          });

          const px = 716, py = 204, pw = 830, ph = 492;
          const xMin = -4.0, xMax = 4.0, yMin = -9.0, yMax = 9.0;
          const sx = v => px + ((v - xMin) / (xMax - xMin)) * pw;
          const sy = v => py + ph - ((v - yMin) / (yMax - yMin)) * ph;

          const planeDefs = S.el("defs");
          const pClip = S.el("clipPath", { id: "ch09-b2-plane" });
          pClip.appendChild(S.el("rect", { x: px, y: py, width: pw, height: ph, rx: 10 }));
          planeDefs.appendChild(pClip);
          g.appendChild(planeDefs);

          g.appendChild(S.el("rect", {
            x: px, y: py, width: pw, height: ph, rx: 10,
            fill: "#FAFBFD", stroke: "#CBD5E1", "stroke-width": 1.3
          }));

          [-4, -2, 0, 2, 4].forEach(xv => {
            const xx = sx(xv);
            g.appendChild(S.el("line", {
              x1: xx, y1: py, x2: xx, y2: py + ph,
              stroke: xv === 0 ? "#94A3B8" : "#E2E8F0", "stroke-width": xv === 0 ? 1.5 : 1
            }));
            g.appendChild(S.el("text", {
              x: xx, y: py + ph + 19, fill: P.subtle, "font-size": 12.5, "font-weight": 600,
              "text-anchor": "middle", "font-family": "ui-monospace, Menlo, monospace"
            }, xv.toFixed(0)));
          });
          [-8, -4, 0, 4, 8].forEach(yv => {
            const yy = sy(yv);
            g.appendChild(S.el("line", {
              x1: px, y1: yy, x2: px + pw, y2: yy,
              stroke: yv === 0 ? "#94A3B8" : "#E2E8F0", "stroke-width": yv === 0 ? 1.5 : 1
            }));
            g.appendChild(S.el("text", {
              x: px - 10, y: yy + 4, fill: P.subtle, "font-size": 12.5, "font-weight": 600,
              "text-anchor": "end", "font-family": "ui-monospace, Menlo, monospace"
            }, yv.toFixed(0)));
          });

          S.richText(g, {
            x: px, y: 722, w: pw, h: 30,
            text: "上态共享权重 $w_{\\mathrm{upper}}$（$w_1 = \\dots = w_6$）",
            fontSize: 13.8, weight: 700, color: P.slate, align: "center", lineHeight: 1.3
          });
          S.richText(g, {
            x: 632, y: py + ph / 2 - 26, w: 66, h: 24,
            text: "枢纽权重",
            fontSize: 13.0, weight: 700, color: P.slate, align: "center", lineHeight: 1.2
          });
          S.mathLabel(g, {
            x: 665, y: py + ph / 2 + 12, tex: "w_7",
            size: 14.8, color: P.slate, anchor: "middle", w: 54, h: 26
          });

          const pg = S.el("g", { "clip-path": "url(#ch09-b2-plane)" });
          g.appendChild(pg);

          if (!isStarIntro) {
            if (p.algo === "tdc" || p.algo === "compare") {
              const slope = 2 / Math.max(0.05, 2 * p.gamma - 1);
              pg.appendChild(S.el("line", {
                x1: sx(-4), y1: sy(-4 * slope), x2: sx(4), y2: sy(4 * slope),
                stroke: P.brand, "stroke-width": 1.3, "stroke-dasharray": "6 5", opacity: p.algo === "tdc" ? 0.45 : 0.22
              }));
            }

            // 期望矢量场：Step 3 对照时展示 Emphatic TD 收敛流场，Step 2 展示半梯度 TD 发散流场
            const vfMat = p.algo === "tdc" ? ops.tdc : ((p.algo === "etd" || stepFocus === "compare") ? ops.etd : ops.td);
            const isTdField = vfMat === ops.td;
            S.vectorField(pg, {
              x: px, y: py, w: pw, h: ph,
              xMin, xMax, yMin, yMax,
              cols: 14, rows: 8, maxLen: 21,
              fn: (wu, w7) => [
                p.alpha * (vfMat[0][0] * wu + vfMat[0][1] * w7),
                p.alpha * (vfMat[1][0] * wu + vfMat[1][1] * w7)
              ],
              colorFn: (wu, w7, d) => {
                const radial = 6 * wu * d[0] + w7 * d[1];
                if (vfMat === ops.tdc) return P.brandLight;
                if (vfMat === ops.etd) return P.tealLight;
                return (isTdField && radial > 0) ? "#DC2626" : "#94A3B8";
              }
            });
          }

          // 精确解原点 w* = 0
          const ox = sx(0), oy = sy(0);
          pg.appendChild(S.el("circle", { cx: ox, cy: oy, r: 28, fill: "url(#glow-teal)" }));
          pg.appendChild(S.el("circle", { cx: ox, cy: oy, r: 11, fill: "none", stroke: P.teal, "stroke-width": 1.6, "stroke-dasharray": "3 3" }));
          pg.appendChild(S.el("circle", { cx: ox, cy: oy, r: 5.5, fill: P.teal, stroke: P.white, "stroke-width": 2 }));
          S.mathLabel(pg, {
            x: ox + 12, y: oy + 20, tex: "\\mathbf{w}^\\star = \\mathbf{0}",
            size: 13.5, color: P.teal, anchor: "start", w: 96, h: 26
          });

          const drawTraj = (pts, col, width, activeEnd, asympPts = null) => {
            const fullD = pts.map((pt, i) => `${i === 0 ? "M" : "L"} ${sx(pt[0]).toFixed(1)} ${sy(pt[1]).toFixed(1)}`).join(" ");
            pg.appendChild(S.el("path", {
              d: fullD, fill: "none", stroke: col, "stroke-width": width * 0.7,
              opacity: 0.25, "stroke-linecap": "round"
            }));
            if (asympPts && asympPts.length > 1) {
              const aD = asympPts.map((pt, i) => `${i === 0 ? "M" : "L"} ${sx(pt[0]).toFixed(1)} ${sy(pt[1]).toFixed(1)}`).join(" ");
              pg.appendChild(S.el("path", {
                d: aD, fill: "none", stroke: col, "stroke-width": 1.9,
                "stroke-dasharray": "4 4", opacity: 0.52
              }));
            }
            const slice = pts.slice(0, Math.max(2, activeEnd + 1));
            const liveD = slice.map((pt, i) => `${i === 0 ? "M" : "L"} ${sx(pt[0]).toFixed(1)} ${sy(pt[1]).toFixed(1)}`).join(" ");
            pg.appendChild(S.el("path", {
              d: liveD, fill: "none", stroke: col, "stroke-width": width,
              "stroke-linecap": "round", "stroke-linejoin": "round"
            }));
            const head = slice[slice.length - 1];
            const hxP = sx(head[0]), hyP = sy(head[1]);
            const glowName = col === P.red ? "glow-red" : (col === P.teal ? "glow-teal" : "glow-brand");
            pg.appendChild(S.el("circle", { cx: hxP, cy: hyP, r: 16, fill: `url(#${glowName})` }));
            pg.appendChild(S.el("circle", { cx: hxP, cy: hyP, r: 6.5, fill: col, stroke: P.white, "stroke-width": 2.4 }));
          };

          const showTD = !isStarIntro && (p.algo === "td" || p.algo === "compare");
          const showTDC = !isStarIntro && (p.algo === "tdc" || p.algo === "compare");
          const showETD = !isStarIntro && (p.algo === "etd" || p.algo === "compare");

          if (showTDC) drawTraj(trajTDC, P.brand, 3.2, kIdx, trajTDCAsymp);
          if (showETD) drawTraj(trajETD, P.teal, 3.4, kIdx, null);
          if (showTD) drawTraj(trajTD, P.red, 3.8, kIdx, null);

          // Step 1 静态引导卡片，或 Steps 2-4 图例与谱半径卡片
          let legH = 0;
          if (isStarIntro) {
            S.richText(g, {
              x: px + 16, y: py + 14, w: 404, h: 80,
              text: "相平面说明：在对称子空间 $w_1=\\dots=w_6=w_{\\mathrm{upper}}$ 上，$\\mathbf{w}^\\star=\\mathbf{0}$ 是唯一精确零价值解。下一步将从 $\\mathbf{w}_0$ 启动离策略迭代。",
              fontSize: 13.0, weight: 600, color: P.slate, align: "left", lineHeight: 1.48,
              bg: "rgba(255,255,255,0.95)", border: "#CBD5E1", rx: 8, pad: 10
            });
            legH = 92;
          } else {
            const legItems = [];
            if (showTD) legItems.push({ c: P.red, t: "半梯度 TD（离策略发散）" });
            if (showTDC) legItems.push({ c: P.brand, t: "TDC（沿 MSPBE 谷底收敛）" });
            if (showETD) legItems.push({ c: P.teal, t: "Emphatic TD（强调重加权收敛）" });
            legH = 18 + legItems.length * 24;
            g.appendChild(S.el("rect", {
              x: px + 12, y: py + 10, width: 248, height: legH, rx: 8,
              fill: "rgba(255,255,255,0.93)", stroke: "#E2E8F0", "stroke-width": 1.1
            }));
            legItems.forEach((it, idx) => {
              const ly = py + 29 + idx * 24;
              g.appendChild(S.el("line", { x1: px + 22, y1: ly - 4, x2: px + 44, y2: ly - 4, stroke: it.c, "stroke-width": 3.4, "stroke-linecap": "round" }));
              g.appendChild(S.el("text", { x: px + 52, y: ly, fill: P.ink, "font-size": 12.6, "font-weight": 700 }, it.t));
            });

            // 右上角谱半径实时读数浮层（全 KaTeX 标题）
            const specHot = hKey === "off" || hKey === "alpha";
            g.appendChild(S.el("rect", {
              x: px + pw - 292, y: py + 10, width: 280, height: 106, rx: 8,
              fill: "rgba(255,255,255,0.94)",
              stroke: specHot ? P.red : "#CBD5E1", "stroke-width": specHot ? 2.0 : 1.1
            }));
            S.richText(g, {
              x: px + pw - 280, y: py + 15, w: 260, h: 26,
              text: `精确谱半径 $\\rho(I+\\alpha A)$（$\\gamma=${p.gamma.toFixed(2)}$）`,
              fontSize: 12.6, weight: 800, color: P.navy, align: "left", lineHeight: 1.2
            });
            const rhoRows = [
              { lbl: "半梯度 TD", val: rhoTD, col: rhoTD > 1 ? P.red : P.green, tag: rhoTD > 1 ? "发散" : "收敛" },
              { lbl: "TDC 真梯度", val: rhoTDC, col: P.brand, tag: "收敛" },
              { lbl: "Emphatic TD", val: rhoETD, col: P.teal, tag: "收敛" }
            ];
            rhoRows.forEach((r, idx) => {
              const ry = py + 58 + idx * 21;
              g.appendChild(S.el("text", { x: px + pw - 278, y: ry, fill: P.slate, "font-size": 12.2, "font-weight": 700 }, r.lbl));
              g.appendChild(S.el("text", {
                x: px + pw - 22, y: ry, fill: r.col, "font-size": 12.4, "font-weight": 800,
                "text-anchor": "end", "font-family": "ui-monospace, Menlo, monospace"
              }, `${r.val.toFixed(4)} (${r.tag})`));
            });
          }

          // Step 2 发散机理简明注释条（底部左角，不遮挡轨线）
          if (stepFocus === "td" && !ctx.isThumbnail) {
            S.richText(g, {
              x: px + 14, y: py + ph - 54, w: 468, h: 42,
              text: "正反馈回路：共享 $w_7$ 推高 $\\hat{v}(s_7)$ $\\to$ 自举放大上态 $s_1\\text{--}s_6$ 误差",
              fontSize: 12.8, weight: 700, color: P.red, align: "center", lineHeight: 1.45,
              bg: "rgba(254,242,242,0.95)", border: P.red, rx: 8, pad: 7
            });
          }

          // 直接拖拽初值点 w_0 手柄
          const w0x = sx(sim.w0u), w0y = sy(sim.w07);
          S.draggable(g, {
            id: "b2-w0",
            x: w0x, y: w0y, r: 12,
            color: P.gold, pulse: !ctx.isThumbnail && stepFocus === "free",
            ctx,
            onDrag(svgX, svgY) {
              const nu = xMin + ((svgX - px) / pw) * (xMax - xMin);
              const n7 = yMin + ((py + ph - svgY) / ph) * (yMax - yMin);
              sim.w0u = S.clamp(nu, -3.6, 3.6);
              sim.w07 = S.clamp(n7, -8.2, 8.2);
              sim.userOverride = true;
              if (sim.stepIdx < 65) {
                sim.stepFloat = 95;
                sim.stepIdx = 95;
              }
            }
          });

          let w0LabelX = S.clamp(w0x, px + 88, px + pw - 88);
          let w0LabelY = w0y < py + 60 ? w0y + 28 : w0y - 25;
          if (w0LabelX - 82 < px + (isStarIntro ? 420 : 268) && w0LabelY - 14 < py + 18 + legH) {
            w0LabelY = Math.max(w0y + 28, py + legH + 30);
          }
          if (!isStarIntro && w0LabelX + 82 > px + pw - 298 && w0LabelY - 14 < py + 124) {
            w0LabelY = Math.max(w0y + 28, py + 132);
          }
          mathPill(g, S, {
            x: w0LabelX, y: w0LabelY, w: 146, h: 25, anchor: "middle",
            tex: `\\mathbf{w}_0 = (${sim.w0u.toFixed(1)},\\, ${sim.w07.toFixed(1)})`,
            color: P.gold, bg: P.goldPale, fontSize: 12.2
          });

          /* ---------- 底部联动公式带 (y: 772..832, 100% KaTeX) ---------- */
          S.linkedEq(g, {
            x: 56, y: 772, w: 1492, h: 60, fontSize: 17.5, ctx,
            tokens: [
              { tex: "\\mathbf{w}_{k+1} = \\mathbf{w}_k +", w: 162 },
              { tex: "\\alpha", key: "alpha", color: P.teal, bg: P.tealPale, w: 46 },
              { tex: "\\big[", w: 22 },
              { tex: "\\gamma\\,\\boldsymbol{\\phi}(s')^\\top\\mathbf{w}_k", key: "boot", color: P.gold, bg: P.goldPale, w: 152 },
              { tex: "-", w: 24 },
              { tex: "\\boldsymbol{\\phi}(s)^\\top\\mathbf{w}_k", key: "cur", color: P.brand, bg: P.pale, w: 122 },
              { tex: "\\big]", w: 22 },
              { tex: "\\boldsymbol{\\phi}(s)", key: "fa", color: P.purple, bg: P.purplePale, w: 72 },
              { tex: "\\Longrightarrow", w: 56 },
              { tex: "A = \\Phi^\\top D_b(\\gamma P_\\pi - I)\\Phi", key: "off", color: P.red, bg: P.redPale, w: 258 }
            ]
          });
        }
      },

      /* ==================== 节拍 3：证明 — 投影 Bellman 算子 Π_μ T_π 的离策略扩张几何证明 ==================== */
      {
        tag: "证明",
        shortTitle: "投影算子扩张证明",
        title: "投影 Bellman 算子 $\\Pi_\\mu \\mathcal{T}_\\pi$ 的离策略扩张几何证明",
        core: "即使 $\\|\\mathcal{T}_\\pi\\|_\\infty \\le \\gamma$ 且 $\\|\\Pi_\\mu\\|_\\mu = 1$，离策略分布 $\\mu$ 拉伸等范数椭圆后仍可使复合算子严格扩张（$\\|\\Pi_\\mu \\mathcal{T}_\\pi V\\|_\\mu > \\|V\\|_\\mu$）",
        caption: "在二维价值空间 $(V(s_1), V(s_2))$ 中分四步证明 Tsitsiklis–Van Roy 几何反例：先看 Bellman 算子在 $\\ell_\\infty$ 下的收缩，再对照同策略与离策略正交投影，最后自由调节验证。",
        duration: 29.0,
        steps: [
          {
            short: "线性子空间与 Bellman 收缩",
            focus: "bellman",
            duration: 7.0,
            caption: "【Bellman 收缩】先仅看一维特征子空间 $\\mathcal{F} = \\mathrm{span}(\\boldsymbol{\\phi})$ 与初始估计 $V \\in \\mathcal{F}$：经 Bellman 算子映射至 $\\mathcal{T}_\\pi V$，严格缩入 $\\ell_\\infty$ 方框内（$\\|\\mathcal{T}_\\pi V\\|_\\infty \\le \\gamma\\|V\\|_\\infty$），距离原点 $\\mathbf{0}$ 更近。",
            onEnter(sim, p) {
              p.mu1 = TVR_DPI;
              syncDockSlider(0, TVR_DPI, TVR_DPI.toFixed(2));
              if (!sim) return;
              sim.v1 = 1.00;
              sim.v2 = 2.00;
              sim.mu1 = TVR_DPI;
              sim.cycle = 0;
              sim.userDraggedMu = false;
            }
          },
          {
            short: "同策略分布下的正交投影",
            focus: "onpolicy",
            duration: 7.0,
            caption: "【同策略正交投影】取同策略平稳分布 $\\mu_1 = d_\\pi(s_1) = 0.20$，画出 $\\ell_2(d_\\pi)$ 等范数椭圆：将 $\\mathcal{T}_\\pi V$ 投影回 $\\mathcal{F}$ 得 $\\Pi_{d_\\pi}\\mathcal{T}_\\pi V$，严格落于原椭圆内部（倍率 $\\le \\gamma < 1$），稳定收敛。",
            onEnter(sim, p) {
              p.mu1 = TVR_DPI;
              syncDockSlider(0, TVR_DPI, TVR_DPI.toFixed(2));
              if (!sim) return;
              sim.mu1 = TVR_DPI;
              sim.cycle = 0;
              sim.userDraggedMu = false;
            }
          },
          {
            short: "离策略分布拉伸导致扩张",
            focus: "offpolicy",
            duration: 7.5,
            caption: "【离策略拉伸扩张】缓慢将采样权重 $\\mu_1$ 从 $0.20$ 移至 $0.85$：$\\mu$-等范数椭圆被强烈拉伸，斜向投影将 $\\Pi_\\mu\\mathcal{T}_\\pi V$ 推至原椭圆外部（$\\|\\Pi_\\mu\\mathcal{T}_\\pi V\\|_\\mu / \\|V\\|_\\mu > 1$），证明复合算子不再收缩。",
            onEnter(sim, p) {
              p.mu1 = TVR_DPI;
              syncDockSlider(0, TVR_DPI, TVR_DPI.toFixed(2));
              if (!sim) return;
              sim.mu1 = TVR_DPI;
              sim.cycle = 0;
              sim.userDraggedMu = false;
            }
          },
          {
            short: "自由调节分布与初值点",
            focus: "free",
            duration: 7.5,
            caption: "【自由验证】在左图拖动向量点 $V \\in \\mathcal{F}$ 旋转特征方向，或在右图拖动曲线圆点与上方滑块调节 $\\mu_1$ 和 $\\gamma$，实时观察收缩区与扩张区边界。",
            onEnter(sim, p) {
              if (!sim) return;
              if (!sim.userDraggedMu) {
                sim.mu1 = 0.85;
                p.mu1 = 0.85;
                syncDockSlider(0, 0.85, "0.85");
              }
            }
          }
        ],
        controls: [
          { id: "mu1", type: "slider", label: "分布权重 $\\mu_1$", min: 0.10, max: 0.90, step: 0.05, default: 0.85, format: v => v.toFixed(2) },
          { id: "gamma", type: "slider", label: "折扣率 $\\gamma$", min: 0.60, max: 0.98, step: 0.01, default: 0.95, format: v => v.toFixed(2) },
          {
            id: "snapOnPolicy",
            type: "button",
            label: "对齐同策略 $d_\\pi = 0.20$",
            tone: "teal",
            onClick(p, sim) {
              if (!sim) return;
              sim.mu1 = TVR_DPI;
              p.mu1 = TVR_DPI;
              sim.userDraggedMu = true;
              sim.cycle = 0;
              syncDockSlider(0, TVR_DPI, TVR_DPI.toFixed(2));
            }
          },
          {
            id: "snapOffPolicy",
            type: "button",
            label: "离策略扩张 $\\mu_1 = 0.85$",
            tone: "gold",
            onClick(p, sim) {
              if (!sim) return;
              sim.mu1 = 0.85;
              p.mu1 = 0.85;
              sim.userDraggedMu = true;
              sim.cycle = 0;
              syncDockSlider(0, 0.85, "0.85");
            }
          },
          {
            id: "resetV",
            type: "button",
            label: "↺ 重置",
            onClick(_p, _sim, actions) {
              actions.reset();
            }
          }
        ],
        sim: {
          init(p) {
            return {
              v1: 1.00,
              v2: 2.00,
              mu1: p.mu1,
              cycle: 0.0,
              userDraggedMu: false
            };
          },
          onParamChange(sim, id, p) {
            if (!sim) return;
            if (id === "mu1") {
              sim.mu1 = p.mu1;
              sim.userDraggedMu = true;
            }
          },
          step(sim, dt, p, stepCtx) {
            if (!sim) return;
            const sc = stepCtx || {};
            // 较 v2.0 放慢约 2.5 倍（0.42 -> 0.17）
            sim.cycle = (sim.cycle + dt * 0.17) % 1.0;

            // 步骤 3 自动平滑将 μ_1 从同策略 0.20 过渡至离策略 0.85
            if (sc.stepFocus === "offpolicy" && !sim.userDraggedMu) {
              const u = Math.max(0, Math.min(1, ((sc.stepT || 0) - 0.06) / 0.66));
              const ease = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
              const nextMu = Math.round((TVR_DPI + (0.85 - TVR_DPI) * ease) * 100) / 100;
              if (Math.abs(nextMu - sim.mu1) > 1e-4) {
                sim.mu1 = nextMu;
                p.mu1 = nextMu;
                syncDockSlider(0, nextMu, nextMu.toFixed(2));
              }
            }
          }
        },
        render(g, t, p, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const sim = ctx.sim || { v1: 1.00, v2: 2.00, mu1: p.mu1, cycle: 0.62, userDraggedMu: false };
          const stepFocus = ctx.stepFocus || "free";
          const stepT = ctx.stepT !== undefined ? ctx.stepT : 1;
          const isBellmanOnly = !ctx.isThumbnail && stepFocus === "bellman";
          const showProjection = !isBellmanOnly;

          const hKey = ctx.hoverKey || null;
          const mu1 = S.clamp(sim.mu1, 0.10, 0.90);
          const geom = computeProjectionGeom(sim.v1, sim.v2, mu1, p.gamma);
          const isExpand = geom.compRatio >= 1.0;
          const isStrictSafe = geom.compRatio <= p.gamma + 1e-4;
          const statusCol = isBellmanOnly ? P.green : (isExpand ? P.red : (isStrictSafe ? P.green : P.gold));
          const statusPale = isBellmanOnly ? P.greenPale : (isExpand ? P.redPale : (isStrictSafe ? P.greenPale : P.goldPale));

          /* ---------- 左侧开放二维价值空间 (x: 56..964, y: 158..754) ---------- */
          S.richText(g, {
            x: 56, y: 162, w: 500, h: 32,
            text: "二维价值空间 $(V(s_1),\\, V(s_2))$ 中的算子复合几何",
            fontSize: 17.5, weight: 800, color: P.navy, align: "left", lineHeight: 1.2
          });

          const leftBadgeText = stepFocus === "bellman"
            ? "步骤 1：Bellman 算子 $\\ell_\\infty$ 收缩"
            : stepFocus === "onpolicy"
              ? "步骤 2：同策略 $\\mu = d_\\pi$ 正交投影"
              : stepFocus === "offpolicy"
                ? "步骤 3：$\\mu_1: 0.20 \\to 0.85$ 拉伸扩张"
                : "拖动点 $V$ 旋转子空间 $\\mathcal{F}$";
          mathPill(g, S, {
            x: 958, y: 176, w: 280, h: 28, anchor: "end",
            text: leftBadgeText,
            color: stepFocus === "offpolicy" && isExpand ? P.red : P.brand,
            bg: stepFocus === "offpolicy" && isExpand ? P.redPale : P.pale,
            fontSize: 12.6
          });

          const px = 118, py = 204, pw = 840, ph = 492;
          const ox = 336, oy = 568, scale = 90; // 严格 1:1 等比例像素
          const sx = vx => ox + vx * scale;
          const sy = vy => oy - vy * scale;

          const defs3 = S.el("defs");
          const clip3 = S.el("clipPath", { id: "ch09-b3-plane" });
          clip3.appendChild(S.el("rect", { x: px, y: py, width: pw, height: ph, rx: 10 }));
          defs3.appendChild(clip3);
          g.appendChild(defs3);

          g.appendChild(S.el("rect", {
            x: px, y: py, width: pw, height: ph, rx: 10,
            fill: "#FAFBFD", stroke: "#CBD5E1", "stroke-width": 1.3
          }));

          for (let gx = -2; gx <= 6; gx++) {
            const xx = sx(gx);
            if (xx < px + 8 || xx > px + pw - 8) continue;
            g.appendChild(S.el("line", {
              x1: xx, y1: py, x2: xx, y2: py + ph,
              stroke: gx === 0 ? "#94A3B8" : "#E5E7EB", "stroke-width": gx === 0 ? 1.6 : 1
            }));
            g.appendChild(S.el("text", {
              x: xx, y: py + ph + 19, fill: P.subtle, "font-size": 12.5, "font-weight": 600,
              "text-anchor": "middle", "font-family": "ui-monospace, Menlo, monospace"
            }, String(gx)));
          }
          for (let gy = -1; gy <= 4; gy++) {
            const yy = sy(gy);
            if (yy < py + 8 || yy > py + ph - 8) continue;
            g.appendChild(S.el("line", {
              x1: px, y1: yy, x2: px + pw, y2: yy,
              stroke: gy === 0 ? "#94A3B8" : "#E5E7EB", "stroke-width": gy === 0 ? 1.6 : 1
            }));
            g.appendChild(S.el("text", {
              x: px - 10, y: yy + 4, fill: P.subtle, "font-size": 12.5, "font-weight": 600,
              "text-anchor": "end", "font-family": "ui-monospace, Menlo, monospace"
            }, String(gy)));
          }

          S.richText(g, {
            x: px, y: 722, w: pw, h: 30,
            text: "状态 $s_1$ 估值 $V(s_1)$（转移：$s_1\\to s_2,\\; s_2\\to 0.25 s_1 + 0.75 s_2$，平稳分布 $d_\\pi=(0.20, 0.80)$）",
            fontSize: 13.4, weight: 700, color: P.slate, align: "center", lineHeight: 1.3
          });
          S.richText(g, {
            x: 42, y: py + ph / 2 - 26, w: 62, h: 24,
            text: "状态 $s_2$",
            fontSize: 12.8, weight: 700, color: P.slate, align: "center", lineHeight: 1.2
          });
          S.mathLabel(g, {
            x: 73, y: py + ph / 2 + 12, tex: "V(s_2)",
            size: 14.2, color: P.slate, anchor: "middle", w: 62, h: 26
          });

          const vg = S.el("g", { "clip-path": "url(#ch09-b3-plane)" });
          g.appendChild(vg);

          const bellHot = hKey === "bell" || isBellmanOnly;
          const projHot = hKey === "proj" || stepFocus === "onpolicy";
          const compHot = hKey === "comp" || hKey === "ratio" || stepFocus === "offpolicy";

          // 1. \ell_\infty 等范数方框 { u : ||u||_\infty = ||V||_\infty }
          const vInf = Math.max(Math.abs(sim.v1), Math.abs(sim.v2));
          const infPx = vInf * scale;
          vg.appendChild(S.el("rect", {
            x: ox - infPx, y: oy - infPx, width: 2 * infPx, height: 2 * infPx,
            fill: bellHot ? "rgba(180,83,9,0.06)" : "none",
            stroke: bellHot ? P.gold : "#94A3B8",
            "stroke-width": bellHot ? 2.4 : 1.5, "stroke-dasharray": "6 5"
          }));
          // Step 1 时额外画出 γ 收缩内方框，使 ||T_π V||_\infty ≤ γ||V||_\infty 一目了然
          if (isBellmanOnly) {
            const gInfPx = infPx * p.gamma;
            vg.appendChild(S.el("rect", {
              x: ox - gInfPx, y: oy - gInfPx, width: 2 * gInfPx, height: 2 * gInfPx,
              fill: "rgba(21,128,61,0.05)", stroke: P.green, "stroke-width": 1.6, "stroke-dasharray": "4 4"
            }));
          }

          const infLabelX = Math.max(px + 12, ox - infPx + 8);
          const infLabelY = Math.max(py + 10, oy - infPx + 6);
          S.richText(vg, {
            x: infLabelX, y: infLabelY, w: 280, h: 26,
            text: "$\\ell_\\infty$ 等范数方框（$\\mathcal{T}_\\pi$ 缩入框内）",
            fontSize: 12.6, weight: 700, color: bellHot ? P.gold : P.subtle, align: "left", lineHeight: 1.2
          });

          // 2. 加权 \ell_2(\mu) 等范数椭圆 { u : ||u||_\mu = ||V||_\mu }（步骤 2-4 显示）
          if (showProjection) {
            const rxPx = geom.ellipseA * scale;
            const ryPx = geom.ellipseB * scale;
            vg.appendChild(S.el("ellipse", {
              cx: ox, cy: oy, rx: rxPx, ry: ryPx,
              fill: isExpand ? "rgba(185,28,28,0.06)" : "rgba(21,128,61,0.06)",
              stroke: projHot ? P.purple : statusCol,
              "stroke-width": projHot || compHot ? 3.2 : 2.3
            }));
            vg.appendChild(S.el("ellipse", {
              cx: ox, cy: oy, rx: rxPx * p.gamma, ry: ryPx * p.gamma,
              fill: "none", stroke: P.green, "stroke-width": 1.2,
              "stroke-dasharray": "4 4", opacity: isExpand ? 0.32 : 0.72
            }));
          }

          // 3. 1D 线性特征子空间直线 F = span(\phi)
          const fNorm = Math.hypot(sim.v1, sim.v2) || 1;
          const uxF = sim.v1 / fNorm, uyF = sim.v2 / fNorm;
          vg.appendChild(S.el("line", {
            x1: sx(-3.2 * uxF), y1: sy(-3.2 * uyF),
            x2: sx(7.8 * uxF), y2: sy(7.8 * uyF),
            stroke: P.brand, "stroke-width": 2.5, opacity: 0.88
          }));
          const fLblDist = Math.min(4.2, (oy - (py + 36)) / (scale * Math.max(0.25, uyF)));
          S.richText(vg, {
            x: S.clamp(sx(fLblDist * uxF) + 10, px + 80, px + pw - 210),
            y: S.clamp(sy(fLblDist * uyF) - 10, py + 12, py + ph - 36),
            w: 204, h: 28,
            text: "特征子空间 $\\mathcal{F} = \\mathrm{span}(\\boldsymbol{\\phi})$",
            fontSize: 13.4, weight: 800, color: P.brand, align: "left", lineHeight: 1.2
          });

          // 原点 V_\pi = 0
          vg.appendChild(S.el("circle", { cx: ox, cy: oy, r: 5, fill: P.navy }));
          S.mathLabel(vg, {
            x: ox - 10, y: oy + 19, tex: "V_\\pi = \\mathbf{0}",
            size: 13.0, color: P.navy, anchor: "end", w: 86, h: 24
          });

          const vx = sx(geom.v[0]), vy = sy(geom.v[1]);
          const tx = sx(geom.tv[0]), ty = sy(geom.tv[1]);
          const qx = sx(geom.piv[0]), qy = sy(geom.piv[1]);

          // Step 1 缓慢绘制 V -> T_π V；Step 2 缓慢绘制 T_π V -> Π T_π V
          const bellProg = isBellmanOnly ? S.easeOut(S.clamp((stepT - 0.06) / 0.48, 0, 1)) : 1;
          const projProg = (!ctx.isThumbnail && stepFocus === "onpolicy")
            ? S.easeOut(S.clamp((stepT - 0.08) / 0.45, 0, 1))
            : (showProjection ? 1 : 0);

          if (showProjection && projProg > 0.85) {
            [2, 3].forEach(pow => {
              const fac = Math.pow(geom.c, pow);
              const ix = sx(fac * sim.v1), iy = sy(fac * sim.v2);
              if (ix > px + 14 && ix < px + pw - 14 && iy > py + 14 && iy < py + ph - 14) {
                vg.appendChild(S.el("circle", {
                  cx: ix, cy: iy, r: 4.5, fill: statusCol, opacity: pow === 2 ? 0.58 : 0.34,
                  stroke: P.white, "stroke-width": 1.2
                }));
              }
            });

            // 沿 F 的复合效应高亮段 V -> Π_μ T_π V
            vg.appendChild(S.el("line", {
              x1: vx, y1: vy, x2: qx, y2: qy,
              stroke: statusCol, "stroke-width": compHot ? 6.2 : 4.4,
              "stroke-linecap": "round", opacity: 0.42
            }));
          }

          // 第 1 步箭头：Bellman 算子 V -> T_π V（金色）
          S.arrow(vg, {
            x1: vx, y1: vy, x2: tx, y2: ty,
            color: P.gold, width: bellHot ? 4.2 : 3.2, marker: "arr-gold",
            progress: bellProg
          });

          // 第 2 步箭头：μ-正交投影 T_π V -> Π_μ T_π V（紫色虚线）
          if (showProjection && projProg > 0.02) {
            S.arrow(vg, {
              x1: tx, y1: ty, x2: qx, y2: qy,
              color: P.purple, width: projHot ? 4.2 : 3.0, marker: "arr-purple", dashed: true,
              progress: projProg
            });

            if (projProg > 0.85) {
              const ptx = qx - tx, pty = qy - ty;
              const ptLen = Math.hypot(ptx, pty) || 1;
              const tuX = (ptx / ptLen) * 30, tuY = (pty / ptLen) * 30;
              vg.appendChild(S.el("line", {
                x1: qx - tuX, y1: qy - tuY, x2: qx + tuX, y2: qy + tuY,
                stroke: P.purple, "stroke-width": 1.6, opacity: 0.45
              }));
            }
          }

          // 缓慢移动的示踪光点
          if (!ctx.isThumbnail && !isBellmanOnly && projProg > 0.9) {
            const cyc = sim.cycle;
            let bx, by, bCol;
            if (cyc < 0.48) {
              const f = S.easeInOut(cyc / 0.48);
              bx = S.lerp(vx, tx, f);
              by = S.lerp(vy, ty, f);
              bCol = P.goldLight;
            } else {
              const f = S.easeInOut((cyc - 0.48) / 0.52);
              bx = S.lerp(tx, qx, f);
              by = S.lerp(ty, qy, f);
              bCol = P.purple;
            }
            vg.appendChild(S.el("circle", { cx: bx, cy: by, r: 10, fill: bCol, "fill-opacity": 0.24 }));
            vg.appendChild(S.el("circle", { cx: bx, cy: by, r: 4.5, fill: bCol, stroke: P.white, "stroke-width": 1.6 }));
          }

          // 关键点节点与防碰撞 KaTeX 标签
          if (bellProg > 0.65) {
            vg.appendChild(S.el("circle", { cx: tx, cy: ty, r: 8.5, fill: P.gold, stroke: P.white, "stroke-width": 2.4 }));
          }
          if (showProjection && projProg > 0.8) {
            vg.appendChild(S.el("circle", { cx: qx, cy: qy, r: 15, fill: isExpand ? "url(#glow-red)" : "url(#glow-green)" }));
            vg.appendChild(S.el("circle", { cx: qx, cy: qy, r: 9.0, fill: statusCol, stroke: P.white, "stroke-width": 2.5 }));
          }

          const vLx = S.clamp(vx - 82, px + 76, px + pw - 76);
          const vLy = S.clamp(vy - 20, py + 48, py + ph - 52);

          if (bellProg > 0.72) {
            const tvLx = S.clamp(tx + 96, px + 98, px + pw - 100);
            const tvLy = S.clamp(ty + 24, py + 48, py + ph - 22);
            mathPill(vg, S, {
              x: tvLx, y: tvLy, w: 178, h: 26, anchor: "middle",
              tex: `\\mathcal{T}_\\pi V\\,(${geom.tv[0].toFixed(2)},\\,${geom.tv[1].toFixed(2)})`,
              color: P.gold, bg: P.goldPale, fontSize: 12.2
            });
          }

          if (showProjection && projProg > 0.85) {
            let qLx, qLy;
            if (geom.c >= 1.0) {
              qLx = S.clamp(qx + 94, px + 104, px + pw - 104);
              qLy = S.clamp(qy - 20, py + 48, py + ph - 24);
            } else {
              qLx = S.clamp(qx - 88, px + 104, px + pw - 104);
              qLy = S.clamp(Math.max(qy + 30, vLy + 36), py + 48, py + ph - 22);
            }
            const projSub = stepFocus === "onpolicy" ? "d_\\pi" : "\\mu";
            mathPill(vg, S, {
              x: qLx, y: qLy, w: 176, h: 26, anchor: "middle",
              tex: `\\Pi_{${projSub}}\\mathcal{T}_\\pi V\\;(${geom.compRatio.toFixed(2)}\\times)`,
              color: statusCol, bg: statusPale, fontSize: 12.4
            });
          }

          // 直接拖拽点 V ∈ F
          S.draggable(g, {
            id: "b3-v",
            x: vx, y: vy, r: 12,
            color: P.brand, pulse: !ctx.isThumbnail && stepFocus === "free",
            ctx,
            onDrag(svgX, svgY) {
              const nv1 = (svgX - ox) / scale;
              const nv2 = (oy - svgY) / scale;
              sim.v1 = S.clamp(nv1, 0.28, 3.00);
              sim.v2 = S.clamp(nv2, 0.28, 3.00);
            }
          });
          mathPill(g, S, {
            x: vLx, y: vLy, w: 142, h: 25, anchor: "middle",
            tex: `V\\,(${sim.v1.toFixed(2)},\\,${sim.v2.toFixed(2)})`,
            color: P.brand, bg: P.pale, fontSize: 12.2
          });

          /* ---------- 右侧开放诊断区：范数仪表、扩张曲线与几何结论 (x: 996..1548, y: 158..754) ---------- */
          S.richText(g, {
            x: 996, y: 162, w: 290, h: 32,
            text: "范数收缩与扩张实时诊断",
            fontSize: 17.5, weight: 800, color: P.navy, align: "left", lineHeight: 1.2
          });
          mathPill(g, S, {
            x: 1548, y: 176, w: 224, h: 28, anchor: "end",
            text: isBellmanOnly
              ? "$\\ell_\\infty$ 严格收缩（$\\le \\gamma$）"
              : (isExpand ? "复合扩张发散（$> 1$）" : (isStrictSafe ? "同策略严格压缩（$\\le \\gamma$）" : "过渡收敛（$< 1$）")),
            color: statusCol, bg: statusPale, fontSize: 12.6
          });

          // 三条范数倍率仪表条（100% KaTeX）
          const gx0 = 996, gw = 552;
          const drawGauge = (gy, labelText, val, maxScale, barCol, noteText, highlight = false, dim = false) => {
            const gg = S.el("g", { opacity: dim ? 0.26 : 1.0 });
            g.appendChild(gg);
            S.richText(gg, {
              x: gx0, y: gy - 16, w: 360, h: 26,
              text: labelText, fontSize: 13.4, weight: 800,
              color: highlight ? barCol : P.slate, align: "left", lineHeight: 1.2
            });
            S.richText(gg, {
              x: gx0 + 356, y: gy - 17, w: gw - 356, h: 26,
              text: `$${val.toFixed(3)}\\times$　${noteText}`,
              fontSize: highlight ? 15.2 : 13.4, weight: 800,
              color: barCol, align: "right", lineHeight: 1.2
            });

            const by = gy + 12, bh = highlight ? 16 : 11;
            gg.appendChild(S.el("rect", { x: gx0, y: by, width: gw, height: bh, rx: bh / 2, fill: "#F1F5F9" }));
            const fillW = Math.max(4, S.clamp(val / maxScale, 0, 1) * gw);
            gg.appendChild(S.el("rect", { x: gx0, y: by, width: fillW, height: bh, rx: bh / 2, fill: barCol }));

            const xGam = gx0 + (p.gamma / maxScale) * gw;
            const xOne = gx0 + (1.0 / maxScale) * gw;
            gg.appendChild(S.el("line", { x1: xGam, y1: by - 3, x2: xGam, y2: by + bh + 3, stroke: P.green, "stroke-width": 2 }));
            gg.appendChild(S.el("line", { x1: xOne, y1: by - 4, x2: xOne, y2: by + bh + 4, stroke: P.red, "stroke-width": 2.2 }));
            if (highlight) {
              S.mathLabel(gg, {
                x: xGam - 6, y: by + bh + 15, tex: `\\gamma=${p.gamma.toFixed(2)}`,
                size: 12.0, color: P.green, anchor: "end", w: 80, h: 22
              });
              S.richText(gg, {
                x: xOne + 6, y: by + bh + 4, w: 120, h: 22,
                text: "$1.00$ 失稳界", fontSize: 12.0, weight: 800, color: P.red, align: "left", lineHeight: 1.2
              });
            }
          };

          drawGauge(220, "1. $\\ell_\\infty$ 收缩率 $\\|\\mathcal{T}_\\pi V\\|_\\infty / \\|V\\|_\\infty$", geom.infRatio, 1.85, P.green, "恒 $\\le \\gamma$", isBellmanOnly, false);
          drawGauge(276, "2. $\\ell_2(\\mu)$ 畸变率 $\\|\\mathcal{T}_\\pi V\\|_\\mu / \\|V\\|_\\mu$", geom.bellMuRatio, 1.85, geom.bellMuRatio > 1 ? P.gold : P.teal, geom.bellMuRatio > 1 ? "超出原椭圆" : "留于椭圆内", false, isBellmanOnly);
          drawGauge(334, "3. 复合倍率 $\\|\\Pi_\\mu \\mathcal{T}_\\pi V\\|_\\mu / \\|V\\|_\\mu$", geom.compRatio, 1.85, statusCol, isExpand ? "扩张" : "压缩", !isBellmanOnly, isBellmanOnly);

          // 中段交互式稳定曲线：复合倍率随 μ_1 变化
          const cg = S.el("g", { opacity: isBellmanOnly ? 0.25 : 1.0 });
          g.appendChild(cg);

          const cx0 = 1044, cy0 = 432, cw = 498, ch = 138;
          const cYMin = 0.55, cYMax = 1.75;
          const csx = m => cx0 + ((m - 0.10) / 0.80) * cw;
          const csy = v => cy0 + ch - S.clamp((v - cYMin) / (cYMax - cYMin), 0, 1) * ch;

          S.richText(cg, {
            x: 996, y: 400, w: 552, h: 26,
            text: "复合扩张倍率随分布权重 $\\mu_1$ 变化（可拖动曲线圆点切换 $\\mu_1$）",
            fontSize: 13.5, weight: 800, color: P.navy, align: "left", lineHeight: 1.2
          });
          cg.appendChild(S.el("rect", { x: cx0, y: cy0, width: cw, height: ch, rx: 8, fill: "#FAFBFD", stroke: "#CBD5E1", "stroke-width": 1.1 }));

          const yOneC = csy(1.0);
          const yGamC = csy(p.gamma);
          cg.appendChild(S.el("rect", { x: cx0 + 1, y: cy0 + 1, width: cw - 2, height: Math.max(0, yOneC - cy0 - 1), fill: P.redPale, opacity: 0.72 }));
          cg.appendChild(S.el("rect", { x: cx0 + 1, y: yGamC, width: cw - 2, height: Math.max(0, cy0 + ch - yGamC - 1), fill: P.greenPale, opacity: 0.72 }));

          cg.appendChild(S.el("line", { x1: cx0, y1: yOneC, x2: cx0 + cw, y2: yOneC, stroke: P.red, "stroke-width": 1.6, "stroke-dasharray": "5 4" }));
          cg.appendChild(S.el("line", { x1: cx0, y1: yGamC, x2: cx0 + cw, y2: yGamC, stroke: P.green, "stroke-width": 1.4, "stroke-dasharray": "5 4" }));
          cg.appendChild(S.el("text", { x: cx0 - 7, y: yOneC + 3, fill: P.red, "font-size": 11.5, "font-weight": 800, "text-anchor": "end", "font-family": "ui-monospace, Menlo, monospace" }, "1.0"));
          S.mathLabel(cg, {
            x: cx0 - 7, y: Math.max(yGamC + 3, yOneC + 16), tex: "\\gamma",
            size: 12.5, color: P.green, anchor: "end", w: 28, h: 20
          });

          const xDpi = csx(TVR_DPI);
          cg.appendChild(S.el("line", { x1: xDpi, y1: cy0, x2: xDpi, y2: cy0 + ch, stroke: P.teal, "stroke-width": 1.6, "stroke-dasharray": "4 3" }));
          S.mathLabel(cg, {
            x: xDpi + 6, y: cy0 + 15, tex: "d_\\pi = 0.20",
            size: 12.0, color: P.teal, anchor: "start", w: 96, h: 22
          });

          const curvePts = [];
          for (let i = 0; i <= 40; i++) {
            const m = 0.10 + (0.80 * i) / 40;
            const gm = computeProjectionGeom(sim.v1, sim.v2, m, p.gamma).compRatio;
            curvePts.push([csx(m), csy(gm)]);
          }
          const gPathD = curvePts.map((pt, i) => `${i === 0 ? "M" : "L"} ${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`).join(" ");
          cg.appendChild(S.el("path", { d: gPathD, fill: "none", stroke: P.navy, "stroke-width": 2.6, "stroke-linecap": "round" }));

          [0.1, 0.3, 0.5, 0.7, 0.9].forEach(m => {
            cg.appendChild(S.el("text", {
              x: csx(m), y: cy0 + ch + 16, fill: P.subtle, "font-size": 11.5, "font-weight": 600,
              "text-anchor": "middle", "font-family": "ui-monospace, Menlo, monospace"
            }, m.toFixed(1)));
          });

          const muDotX = csx(mu1), muDotY = csy(geom.compRatio);
          if (showProjection) {
            S.draggable(g, {
              id: "b3-mu",
              x: muDotX, y: muDotY, r: 9.5,
              color: statusCol, pulse: !ctx.isThumbnail && stepFocus === "free",
              ctx,
              onDrag(svgX) {
                const nm = 0.10 + ((svgX - cx0) / cw) * 0.80;
                const val = Math.round(S.clamp(nm, 0.10, 0.90) * 100) / 100;
                sim.mu1 = val;
                p.mu1 = val;
                sim.userDraggedMu = true;
                syncDockSlider(0, val, val.toFixed(2));
              }
            });
            mathPill(g, S, {
              x: S.clamp(muDotX, cx0 + 54, cx0 + cw - 54),
              y: muDotY > cy0 + 40 ? muDotY - 22 : muDotY + 22,
              w: 94, h: 22, anchor: "middle",
              tex: `\\mu_1=${mu1.toFixed(2)}`, color: statusCol, bg: statusPale, fontSize: 11.8
            });
          }

          // 底部几何稳定性结论条（100% KaTeX）
          const tvBound = 1 / Math.sqrt(Math.max(1e-6, 1 - p.gamma * p.gamma));
          g.appendChild(S.el("rect", { x: 996, y: 606, width: 5, height: 136, rx: 2.5, fill: statusCol }));

          let verdictHtml = "";
          if (isBellmanOnly) {
            verdictHtml =
              `<div style="font-weight:800;font-size:14.2px;color:${P.green};margin-bottom:5px;">步骤 1 结论：Bellman 算子在 $\\ell_\\infty$ 下恒以 $\\gamma$ 收缩</div>` +
              `<div style="color:${P.slate};margin-bottom:4px;">$\\mathcal{T}_\\pi V$ 严格位于原 $\\ell_\\infty$ 方框内部（当前倍率 $${geom.infRatio.toFixed(3)}\\times \\le \\gamma = ${p.gamma.toFixed(2)}$）。</div>` +
              `<div style="color:${P.slate};margin-bottom:4px;">但 $\\mathcal{T}_\\pi V$ 已离开线性子空间 $\\mathcal{F}$，必须再经投影算子 $\\Pi_\\mu$ 拉回 $\\mathcal{F}$。</div>` +
              `<div style="font-weight:700;color:${P.navy};">Tsitsiklis–Van Roy 误差界：$1/\\sqrt{1-\\gamma^2} = ${tvBound.toFixed(3)}\\times$</div>`;
          } else if (isExpand) {
            verdictHtml =
              `<div style="font-weight:800;font-size:14.2px;color:${P.red};margin-bottom:5px;">失稳机理：范数错配导致严格扩张（$${geom.compRatio.toFixed(3)}\\times > 1$）</div>` +
              `<div style="color:${P.slate};margin-bottom:4px;">虽然 $\\mathcal{T}_\\pi$ 在 $\\ell_\\infty$ 下恒以 $\\gamma=${p.gamma.toFixed(2)}$ 收缩，但离策略 $\\mu_1=${mu1.toFixed(2)}$ 拉伸了 $\\mu$-椭圆，</div>` +
              `<div style="color:${P.slate};margin-bottom:4px;">使 $\\mathcal{T}_\\pi V$ 落于原椭圆外部，经倾斜 $\\mu$-正交投影 $\\Pi_\\mu$ 后仍处于原椭圆之外。</div>` +
              `<div style="font-weight:700;color:${P.navy};">同策略 Tsitsiklis–Van Roy 界：$1/\\sqrt{1-\\gamma^2} = ${tvBound.toFixed(3)}\\times$</div>`;
          } else {
            verdictHtml =
              `<div style="font-weight:800;font-size:14.2px;color:${statusCol};margin-bottom:5px;">${isStrictSafe ? `收敛保障：同策略 $d_\\pi$ 统一于 $\\ell_2(d_\\pi)$（$${geom.compRatio.toFixed(3)}\\times \\le \\gamma$）` : `过渡收敛区：投影拉回椭圆内部（$${geom.compRatio.toFixed(3)}\\times < 1$）`}</div>` +
              `<div style="color:${P.slate};margin-bottom:4px;">平稳分布 $d_\\pi$ 下同时满足 $\\|\\mathcal{T}_\\pi\\|_{d_\\pi} \\le \\gamma$ 与 $\\|\\Pi_{d_\\pi}\\|_{d_\\pi} = 1$，复合算子必以 $\\gamma$ 压缩，</div>` +
              `<div style="color:${P.slate};margin-bottom:4px;">迭代唯一收敛至投影不动点 $v_{\\mathrm{TD}} = \\Pi_{d_\\pi}\\mathcal{T}_\\pi v_{\\mathrm{TD}}$。</div>` +
              `<div style="font-weight:700;color:${P.navy};">Tsitsiklis–Van Roy 界：$1/\\sqrt{1-\\gamma^2} = ${tvBound.toFixed(3)}\\times$（$\\gamma=${p.gamma.toFixed(2)}$）</div>`;
          }

          // 使用 foreignObject 直接渲染多行 HTML + KaTeX 结论块
          const vFo = S.el("foreignObject", { x: 1012, y: 604, width: 536, height: 144 });
          const vDiv = document.createElementNS
            ? document.createElementNS("http://www.w3.org/1999/xhtml", "div")
            : document.createElement("div");
          vDiv.setAttribute("class", "rlm-fo-math");
          vDiv.setAttribute("style", "width:100%;height:100%;font-size:13.0px;font-weight:600;line-height:1.45;overflow:visible;");
          // 对每段中的 $...$ 分别渲染 KaTeX，同时保留结构化 div 排版
          vDiv.innerHTML = verdictHtml.replace(/\$[^$\n]+?\$/g, m => S.renderTeX(m.slice(1, -1), false));
          vFo.appendChild(vDiv);
          g.appendChild(vFo);

          /* ---------- 底部联动反例公式带 (y: 772..832, 100% KaTeX) ---------- */
          S.linkedEq(g, {
            x: 56, y: 772, w: 1492, h: 60, fontSize: 17.5, ctx,
            tokens: [
              { tex: "\\Pi_\\mu \\mathcal{T}_\\pi", key: "comp", color: statusCol, bg: statusPale, w: 94 },
              { tex: ":", w: 22 },
              { tex: "\\|\\Pi_\\mu\\|_\\mu = 1", key: "proj", color: P.purple, bg: P.purplePale, w: 122 },
              { tex: ",", w: 22 },
              { tex: "\\|\\mathcal{T}_\\pi\\|_\\infty \\le \\gamma", key: "bell", color: P.gold, bg: P.goldPale, w: 142 },
              { tex: "\\nRightarrow", w: 46 },
              { tex: "\\|\\Pi_\\mu \\mathcal{T}_\\pi\\|_\\mu < 1", key: "ratio", color: statusCol, bg: statusPale, w: 158 },
              {
                tex: `\\quad (\\text{当前倍率} = ${geom.compRatio.toFixed(3)}\\times,\\; \\ell_\\infty = ${geom.infRatio.toFixed(3)}\\times)`,
                color: P.slate,
                w: 380
              }
            ]
          });
        }
      },

      /* ==================== 节拍 4：自测（全 KaTeX 随堂数学自测） ==================== */
      {
        tag: "自测",
        shortTitle: "随堂数学自测",
        title: "第 9 章随堂数学自测",
        core: "检验致命三元组构成、半梯度命名原因与 Tsitsiklis–Van Roy 误差放大因子 $1/\\sqrt{1-\\gamma^2}$ 的精确计算",
        caption: "完成本组 3 道随堂数学自测题，巩固致命三元组、半梯度机制与线性 TD 误差界。",
        duration: 4,
        render(g, _t, _p, S) {
          S.card(g, {
            x: 64, y: 168, w: 1472, h: 648,
            badge: "自测", title: "第 9 章核心结论速查（请完成卡片内 3 道随堂题）",
            accent: S.P.purple, headerFill: S.P.purplePale
          });
        },
        questions: [
          {
            type: "choice",
            prompt: "1. 强化学习中容易导致价值估计发散的“致命三元组（Deadly Triad）”由哪三个要素共同构成？",
            options: [
              "函数逼近（参数共享与泛化）、自举（TD 依赖当前估计）与离策略训练（采样分布与目标分布错配）",
              "折扣率 $\\gamma < 1$、$\\varepsilon$-贪心探索与蒙特卡洛整回合回报",
              "表格表示、动态规划全期望更新与优先扫描",
              "大批量梯度下降、经验回放与固定目标网络"
            ],
            answer: 0,
            explain: "Baird 七态星形反例表明：函数逼近、自举与离策略三者同时出现时，复合算子 $\\Pi_{D_b}\\mathcal{T}_\\pi$ 可能失去收缩性而引发发散；移除其中任意一角均可恢复相应情形下的收敛保证。"
          },
          {
            type: "choice",
            prompt: "2. 为何单步线性或深度 TD 更新被称为“半梯度（Semi-gradient）”方法？",
            options: [
              "因为自举目标 $R_{t+1} + \\gamma\\,\\hat{v}(S_{t+1}, \\mathbf{w})$ 也依赖参数 $\\mathbf{w}$，但求导时把目标视为常数，仅保留当前估计梯度 $\\nabla_{\\mathbf{w}}\\hat{v}(S_t, \\mathbf{w})$ 而省略后继梯度 $\\nabla_{\\mathbf{w}}\\hat{v}(S_{t+1}, \\mathbf{w})$",
              "因为每次更新都把真实梯度乘以常数 $1/2$",
              "因为半梯度更新只能在回合进行到一半时才开始执行",
              "因为半梯度算法只更新神经网络中一半的隐藏层权重"
            ],
            answer: 0,
            explain: "半梯度更新将自举目标视为冻结标签，只沿当前预测梯度 $\\nabla_{\\mathbf{w}}\\hat{v}(S_t, \\mathbf{w})$ 移动，省略了后继项求导（避免单样本残差梯度的条件方差偏置，并使同策略线性更新收敛至投影 Bellman 不动点）。"
          },
          {
            type: "number",
            prompt: "3. 根据 Tsitsiklis–Van Roy 定理，同策略线性 TD(0) 不动点误差的 $\\ell_2(d_\\pi)$ 范数放大因子为 $1/\\sqrt{1 - \\gamma^2}$。当折扣率 $\\gamma = 0.8$ 时，计算该放大因子的精确数值（可填小数 1.67 或分数 5/3）。",
            answer: 5 / 3,
            tol: 0.02,
            explain: "代入 $\\gamma = 0.8$ 得 $\\sqrt{1 - 0.8^2} = \\sqrt{0.36} = 0.6$，因此 $\\ell_2(d_\\pi)$ 范数放大因子为 $1/0.6 = 5/3 \\approx 1.667$（对应的平方价值误差放大倍数为 $1/(1 - 0.64) = 25/9 \\approx 2.778$）。"
          }
        ]
      }
    ]
  });
})();
