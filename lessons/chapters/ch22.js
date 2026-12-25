/* ==========================================================================
   第 22 章：深度网络的可塑性维持与抗遗忘 (v2.1 分步引导与离线 KaTeX 版)
   4 节拍交互式矢量动画 · 严格对齐 Slides v2.1 Academic Blue 视觉语言
   统一数学记号：休眠比例 ρ_dorm、有效秩 srank_δ(Φ)、权重范数 ‖W_k‖_F、
                S&P、CBP 效用再生与出权清零、LayerNorm+UPGD 与算法 22.5 下界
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
    x, y, text, tex, color, bg, fontSize = 12.6, anchor = "start",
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
     核心数学引擎 1：节拍 1 持续任务切换（k ∈ [1, 8]）三大解剖症状耦合模型
     - 4×6 = 24 个隐层 ReLU 单元的相对激活得分与休眠判定
     - 8 维特征奇异值谱 σ_1..σ_8 与精确 δ-阈值有效秩 srank_δ(Φ_k)（δ = 0.05）
     - 相对权重范数 ‖W_k‖_F / ‖W_0‖_F 与球面有效角步长衰减 1 / ‖W_k‖_F^2
     ======================================================================== */
  const B1_NEURON_COUNT = 24;
  // 确定性空间洗牌顺序，使休眠单元在 4×6 隐层网格中自然散布而非单调逐行熄灭
  const B1_DORM_ORDER = [
    2, 15, 9, 21, 5, 18, 0, 13, 23, 7, 16, 11,
    3, 20, 14, 8, 19, 1, 12, 22, 6, 17, 4, 10
  ];
  const B1_BASE_ACT = [
    1.18, 0.94, 0.86, 1.12, 1.04, 0.91,
    1.26, 0.89, 1.08, 0.82, 1.16, 0.97,
    1.03, 0.88, 1.14, 0.85, 0.96, 1.21,
    0.92, 1.07, 0.99, 0.87, 1.11, 0.95
  ];

  // 各单元按顺序排定的休眠阈值 rankIdx = 0..23
  const B1_RANK_OF = new Array(B1_NEURON_COUNT);
  B1_DORM_ORDER.forEach((unitIdx, rank) => {
    B1_RANK_OF[unitIdx] = rank;
  });

  function computeSrankDelta(sigmas, delta) {
    let total = 0;
    for (let i = 0; i < sigmas.length; i++) total += sigmas[i];
    if (total <= 1e-12) return 1;
    const target = (1 - delta) * total;
    let acc = 0;
    for (let i = 0; i < sigmas.length; i++) {
      acc += sigmas[i];
      if (acc >= target - 1e-9) return i + 1;
    }
    return sigmas.length;
  }

  function computeBeat1Anatomy(kVal, actMode) {
    const k = clampVal(Number(kVal) || 1, 1, 8);
    const u = (k - 1) / 7; // 0..1
    const isLN = actMode === "ln";

    // 1. 休眠比例目标与 24 个 ReLU 隐层单元状态
    // 裸 ReLU：从 k=1 的 1/24 (4.2%) 攀升至 k=8 的 17/24 (70.8%)
    // LayerNorm：居中预激活显著遏制休眠，仅从 1/24 (4.2%) 缓增至 4/24 (16.7%)
    const targetDormCount = isLN
      ? (1 + 3.0 * Math.pow(u, 1.05))
      : (1 + 16.0 * Math.pow(u, 1.08));

    const neurons = [];
    let deadCount = 0;
    for (let idx = 0; idx < B1_NEURON_COUNT; idx++) {
      const rank = B1_RANK_OF[idx];
      const base = B1_BASE_ACT[idx];
      // 当 rank + 0.5 <= targetDormCount 时该单元落入 z <= 0 休眠区
      const margin = (rank + 0.5) - targetDormCount;
      const isDormant = margin <= 0;
      if (isDormant) deadCount++;
      let act = 0;
      if (!isDormant) {
        const approach = clampVal(margin / 2.2, 0.22, 1.0);
        // 存活单元在后期承担更高激活（部分单元放大以代偿失活通道）
        const compBoost = isLN ? (1.0 + 0.08 * u) : (1.0 + 0.35 * u * approach);
        act = base * approach * compBoost;
      }
      neurons.push({
        idx,
        row: Math.floor(idx / 6),
        col: idx % 6,
        isDormant,
        act,
        gradActive: !isDormant
      });
    }
    const dormRatio = deadCount / B1_NEURON_COUNT;

    // 2. 8 维特征奇异值谱与精确 δ=0.05 阈值有效秩 srank_0.05(Φ_k)
    // 裸 ReLU：α 从 0.25 增至 1.65，srank_0.05 精确从 7 坍塌至 2
    // LayerNorm：α 从 0.25 缓增至 0.55，srank_0.05 保持在 7 -> 5
    const decayExp = isLN
      ? (0.25 + 0.30 * Math.pow(u, 1.05))
      : (0.25 + 1.40 * Math.pow(u, 1.12));
    const sigmas = [];
    let sumSig = 0;
    for (let i = 0; i < 8; i++) {
      const sv = Math.exp(-decayExp * i);
      sigmas.push(sv);
      sumSig += sv;
    }
    const srank = computeSrankDelta(sigmas, 0.05);
    const srankCont = sumSig / sigmas[0]; // 连续谱宽度辅助参考
    const topEnergyPct = (sigmas[0] / sumSig) * 100;

    // 3. 相对权重范数 ‖W_k‖_F / ‖W_0‖_F 与球面有效步长衰减
    // 裸 ReLU：1.0 -> 4.4；LayerNorm 仍有温和增长（定理 22.2 正交径向膨胀）：1.0 -> 2.55
    const normRatio = isLN
      ? (1.0 + 1.55 * Math.pow(u, 1.10))
      : (1.0 + 3.40 * Math.pow(u, 1.25));
    const effStepPct = (1 / (normRatio * normRatio)) * 100;

    return {
      k, u, isLN,
      neurons, deadCount, dormRatio,
      sigmas, sumSig, srank, srankCont, topEnergyPct,
      normRatio, effStepPct
    };
  }

  /* ========================================================================
     核心数学引擎 2：节拍 2 四大保塑策略跨 6 次任务切换实时仿真（beat.sim）
     对比：标准 SGD/Adam vs Shrink & Perturb vs CBP 效用再生 vs LayerNorm + UPGD
     并同步维护 6 单元隐藏层 CBP 效用追踪与零输出冲击再生演示
     ======================================================================== */
  const B2_TASKS = 6;
  const B2_PER_TASK = 30;
  const B2_TOTAL = B2_TASKS * B2_PER_TASK; // 180 步

  const B2_METHOD_META = [
    { id: "sgd",  name: "标准 SGD/Adam", short: "标准 SGD", colKey: "red",   bgKey: "redPale" },
    { id: "sp",   name: "Shrink & Perturb", short: "S&P", colKey: "gold",  bgKey: "goldPale" },
    { id: "cbp",  name: "CBP 效用再生", short: "CBP", colKey: "brand", bgKey: "pale" },
    { id: "upgd", name: "LayerNorm + UPGD", short: "LN+UPGD", colKey: "teal", bgKey: "tealPale" }
  ];

  function createBeat2Sim(params) {
    const rho = clampVal(Number(params && params.rho) || 0.06, 0.01, 0.14);
    const lam = clampVal(Number(params && params.lam) || 0.84, 0.60, 0.96);
    const sim = {
      step: 0,
      stepClock: 0,
      stepAcc: 0,
      userOverride: false,
      reinitPulse: 0,
      reinitCount: 0,
      lastReinitUnit: 3,
      rho,
      lam,
      // 4 策略内部状态：休眠率 d、有效秩 r (1..8)、权重范数 norm、历史保留率 ret
      st: {
        sgd:  { d: 0.05, r: 7.4, norm: 1.0, ret: 0.92, acc: 0.42 },
        sp:   { d: 0.05, r: 7.4, norm: 1.0, ret: 0.92, acc: 0.42 },
        cbp:  { d: 0.05, r: 7.4, norm: 1.0, ret: 0.92, acc: 0.42 },
        upgd: { d: 0.05, r: 7.4, norm: 1.0, ret: 0.92, acc: 0.42 }
      },
      hist: {
        sgd:  [[0, 0.42]],
        sp:   [[0, 0.42]],
        cbp:  [[0, 0.42]],
        upgd: [[0, 0.42]]
      },
      // 6 个隐藏单元用于右侧 CBP 效用再生可视化
      cbpUnits: [
        { id: 1, u: 0.86, age: 42, wOut: 0.74, reborn: false },
        { id: 2, u: 0.62, age: 38, wOut: 0.51, reborn: false },
        { id: 3, u: 0.79, age: 51, wOut: 0.68, reborn: false },
        { id: 4, u: 0.02, age: 46, wOut: 0.01, reborn: false },
        { id: 5, u: 0.54, age: 33, wOut: 0.44, reborn: false },
        { id: 6, u: 0.14, age: 29, wOut: 0.12, reborn: false }
      ]
    };
    // 预推 12 步，使初始进入即呈现清晰首任务上升形态
    for (let i = 0; i < 12; i++) advanceBeat2Once(sim, params);
    return sim;
  }

  function triggerCbpReinitDemo(sim) {
    if (!sim || !sim.cbpUnits) return;
    // 选出成熟单元中效用最低者执行一次入权更新、出权清零演示
    let minIdx = 0;
    let minU = Infinity;
    for (let i = 0; i < sim.cbpUnits.length; i++) {
      if (sim.cbpUnits[i].u < minU) {
        minU = sim.cbpUnits[i].u;
        minIdx = i;
      }
    }
    sim.cbpUnits.forEach((un, idx) => {
      if (idx === minIdx) {
        un.reborn = true;
        un.age = 0;
        un.wOut = 0.0;
        un.u = 0.04;
      } else {
        un.reborn = false;
        un.age += 6;
        // 温和演化使其他低效单元轮流成为候选
        if (idx === (minIdx + 2) % 6) {
          un.u = Math.max(0.02, un.u * 0.55);
          un.wOut = Math.max(0.01, un.wOut * 0.6);
        } else {
          un.u = clampVal(un.u + 0.04, 0.25, 0.92);
          un.wOut = clampVal(un.wOut + 0.03, 0.22, 0.84);
        }
      }
    });
    sim.lastReinitUnit = minIdx;
    sim.reinitPulse = 1.0;
    sim.reinitCount += 1;
  }

  function advanceBeat2Once(sim, params) {
    if (!sim || sim.step >= B2_TOTAL) return;
    const rho = clampVal(Number(params && params.rho) || 0.06, 0.01, 0.14);
    const lam = clampVal(Number(params && params.lam) || 0.84, 0.60, 0.96);
    sim.rho = rho;
    sim.lam = lam;

    sim.step += 1;
    const s = sim.step;
    const taskIdx = Math.floor((s - 1) / B2_PER_TASK); // 0..5
    const localStep = (s - 1) % B2_PER_TASK;           // 0..29
    const isSwitch = localStep === 0 && taskIdx > 0;

    if (isSwitch) {
      // 任务切换瞬间更新各方法内在老化状态与旧任务保留率
      const st = sim.st;

      // 1. Standard SGD/Adam：休眠持续上升、有效秩崩塌、旧知覆写严重
      st.sgd.d = clampVal(st.sgd.d + 0.128, 0.05, 0.72);
      st.sgd.r = clampVal(st.sgd.r - 1.12, 1.5, 7.6);
      st.sgd.norm = clampVal(st.sgd.norm + 0.62, 1.0, 4.8);
      st.sgd.ret = clampVal(st.sgd.ret * 0.78, 0.24, 0.95);

      // 2. Shrink & Perturb：全局收缩 1-lam 抑制休眠和范数，但过小 lam 显著冲刷旧知
      const shrinkAmt = 1 - lam; // 0.04..0.40
      st.sp.d = clampVal(st.sp.d + 0.105 - 0.56 * shrinkAmt, 0.09, 0.62);
      st.sp.r = clampVal(st.sp.r - 0.82 + 4.4 * shrinkAmt, 2.2, 7.5);
      st.sp.norm = clampVal(st.sp.norm * lam + (1 - lam) * 1.0 + 0.34, 1.0, 3.8);
      const spRetFactor = clampVal(0.62 + 0.32 * lam, 0.72, 0.93);
      st.sp.ret = clampVal(st.sp.ret * spRetFactor, 0.28, 0.92);

      // 3. CBP：按效用定向再生低效休眠单元，保留高贡献骨干特征
      st.cbp.d = clampVal(st.cbp.d + 0.095 - 1.48 * rho, 0.06, 0.54);
      st.cbp.r = clampVal(st.cbp.r - 0.68 + 10.2 * rho, 2.8, 7.6);
      st.cbp.norm = clampVal(st.cbp.norm * (1 - 0.45 * rho) + 0.22, 1.0, 3.0);
      // 替换率过高会略微损伤静默旧特征，适中时保留率高
      const cbpRetDecay = 0.945 - Math.max(0, rho - 0.07) * 1.15;
      st.cbp.ret = clampVal(st.cbp.ret * cbpRetDecay, 0.48, 0.93);

      // 4. LayerNorm + UPGD：预激活稳态 + 效用软保护门控，兼得最高可塑与保留
      st.upgd.d = clampVal(st.upgd.d + 0.024 - 0.26 * rho, 0.05, 0.22);
      st.upgd.r = clampVal(st.upgd.r - 0.16 + 0.12, 5.4, 7.6);
      st.upgd.norm = clampVal(1.12 + 0.10 * taskIdx, 1.0, 2.0);
      st.upgd.ret = clampVal(st.upgd.ret * 0.978, 0.74, 0.95);

      // 每次切换自动驱动一次 CBP 迷你单元演示更新
      triggerCbpReinitDemo(sim);
    }

    // 计算当前任务段内的在线学习曲线
    const keys = ["sgd", "sp", "cbp", "upgd"];
    keys.forEach(k => {
      const m = sim.st[k];
      const cap = clampVal((1 - m.d) * (m.r / 7.5), 0.10, 1.0);
      const normDamp = 1 / (1 + 0.11 * Math.max(0, m.norm - 1.2));
      const plastic = clampVal(cap * normDamp, 0.08, 1.0);
      const spChurn = k === "sp" ? Math.max(0, (0.76 - lam) * 0.34) : 0;
      const cbpChurn = k === "cbp" ? Math.max(0, (rho - 0.09) * 0.48) : 0;

      // 每次任务切换后存在初始落差，随后在 30 步内按当前可塑性爬升
      const startFloor = k === "upgd" ? 0.34 : (k === "cbp" ? 0.31 : (k === "sp" ? 0.28 : 0.27));
      const asymp = clampVal(0.28 + 0.65 * Math.pow(plastic, 0.68) - spChurn - cbpChurn, 0.31, 0.935);
      const speed = 0.065 + 0.18 * plastic;
      // 极轻的确定性微幅纹波使曲线具真实在线随机梯度质感
      const micro = 0.006 * Math.sin(s * 0.75 + (k === "sgd" ? 0 : k === "sp" ? 1.5 : k === "cbp" ? 3.1 : 4.6));
      const val = clampVal(startFloor + (asymp - startFloor) * (1 - Math.exp(-speed * (localStep + 1))) + micro, 0.24, 0.96);
      m.acc = val;
      sim.hist[k].push([s, val]);
    });

    // 平滑推进 CBP 新生单元输出权重从 0 逐步长出（展示下一步即获非零梯度）
    if (sim.cbpUnits && sim.cbpUnits[sim.lastReinitUnit] && localStep > 0 && localStep <= 12) {
      const uRec = sim.cbpUnits[sim.lastReinitUnit];
      uRec.wOut = clampVal(localStep * 0.032, 0, 0.38);
      uRec.u = clampVal(0.04 + localStep * 0.026, 0.04, 0.36);
      uRec.age = localStep;
    }
  }

  /* ========================================================================
     核心数学引擎 3：节拍 3 休眠不变性、奇异谱恢复与算法 22.5 (22A05) 下界
     ======================================================================== */
  const UPGD_EXACT_FLOOR = 1 / (1 + Math.E); // 0.2689414213699951...
  const UPGD_SIG_ONE = Math.E / (1 + Math.E); // 0.7310585786300049...

  function sigmoid(z) {
    return 1 / (1 + Math.exp(-z));
  }

  function upgdGate(uHat) {
    return 1 - sigmoid(uHat);
  }

  // 12 个确定性 2D 样本点（用于 ReLU 负半空间吸收不变性几何示意）
  const B3_DATA_PTS = [
    [0.24, 0.68], [0.40, 0.78], [0.58, 0.72], [0.72, 0.62],
    [0.30, 0.50], [0.46, 0.56], [0.64, 0.48], [0.78, 0.42],
    [0.36, 0.34], [0.52, 0.36], [0.68, 0.28], [0.48, 0.22]
  ];

  // 计算 2D 预激活 z(x) = w_1 x_1 + w_2 x_2 + b，固定法向 w = (0.78, 0.62)
  function evalHalfSpace(biasShift, perturb) {
    const wx = 0.78;
    const wy = 0.62;
    // 扰动 σ_p 提供逃逸推力，将偏置从深死区抬回活跃交界
    const effB = biasShift + perturb * 2.15;
    let activeCount = 0;
    let gradSumX = 0;
    let gradSumY = 0;
    const pts = B3_DATA_PTS.map(([x, y]) => {
      const z = wx * x + wy * y + effB;
      const active = z > 0;
      if (active) {
        activeCount++;
        gradSumX += x * Math.max(0.15, z);
        gradSumY += y * Math.max(0.15, z);
      }
      return { x, y, z, active };
    });
    const gradNorm = activeCount === 0
      ? 0
      : Math.hypot(gradSumX, gradSumY) / B3_DATA_PTS.length;
    return { wx, wy, effB, pts, activeCount, total: B3_DATA_PTS.length, gradNorm };
  }

  /* ========================================================================
     注册第 22 章交互动画课 (v2.1)
     ======================================================================== */
  window.RLMorph.register({
    id: "ch22",
    num: 22,
    title: "深度网络的可塑性维持与抗遗忘",
    subtitle: "剖析无重置持续任务切换中深度网络的可塑性丧失三大症状、四类代表性修复策略，以及休眠不变性、有效秩坍塌与效用门控精确下界。",
    takeaway: "持续非平稳单流中的深度网络同步呈现休眠单元比例攀升、特征有效秩坍塌与权重范数膨胀三大解剖症状；收缩扰动、持续反向传播效用再生与层归一化联合效用保护扰动梯度下降从不同机理维护可塑性与抗遗忘，且算法 22.5 证明效用门控写入因子严格大于 0.2689，天然保留残余可塑性。",
    tags: ["可塑性丧失", "休眠单元", "特征有效秩", "持续反向传播", "效用保护门控"],
    footer: "第 22 章 · 深度网络的可塑性维持与抗遗忘（对齐课程教材第 22 章统一记号与算法 22.5 下界）",

    beats: [
      /* ====================================================================
         节拍 1（概念）：持续任务切换中的可塑性丧失：三大解剖症状同步演进
         ==================================================================== */
      {
        tag: "概念",
        shortTitle: "可塑性丧失三大症状",
        title: "持续任务切换中的可塑性丧失：三大解剖症状同步演进",
        core: "随任务数 $k$ 累积，休眠比例 $\\rho_{\\mathrm{dorm}}$ 攀升、有效秩 $\\mathrm{srank}_\\delta$ 坍塌、范数 $\\|W_k\\|_F$ 膨胀同步演进",
        caption: "拖动左侧底部任务数 $k \\in [1, 8]$ 手柄，同步观察 $4\\times 6$ 隐层 $\\mathrm{ReLU}$ 网格休眠蔓延、特征奇异值谱向 $\\sigma_1$ 坍塌，以及右侧三轨解剖指标的联动演进。",
        steps: [
          {
            short: "休眠 $\\mathrm{ReLU}$ 单元随切换蔓延",
            focus: "dorm",
            duration: 7.0,
            caption: "先看左上 $4\\times 6$ 隐层 $\\mathrm{ReLU}$ 网格：随着持续任务数 $k$ 从 $1$ 推进至 $7$，活跃蓝色神经元成片落入预激活 $z\\le 0$ 的灰色休眠区，梯度归零导致休眠比例 $\\rho_{\\mathrm{dorm}}$ 攀升至 $60\\%$ 以上。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.dispK = 1.0;
              params.tasks = 1.0;
              params.actMode = "bare";
              params.symptom = "dorm";
              syncDockSlider(0, 1.0, "k = 1.0");
              syncDockToggle(0, 0);
              syncDockToggle(1, 1);
            }
          },
          {
            short: "特征奇异谱向 $\\sigma_1$ 坍塌压低 $\\mathrm{srank}_\\delta$",
            focus: "srank",
            duration: 7.2,
            caption: "聚焦左下奇异值谱 $\\sigma_1 \\dots \\sigma_8$：大量通道失活并叠加自举共适配后，尾部奇异值迅速衰减，$95\\%$ 能量门槛下的特征有效秩 $\\mathrm{srank}_{0.05}(\\Phi_k)$ 从满容的 $7$ 骤降至 $2$，隐层表征退化为低维子空间。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.dispK = 2.0;
              params.tasks = 2.0;
              params.actMode = "bare";
              params.symptom = "srank";
              syncDockSlider(0, 2.0, "k = 2.0");
              syncDockToggle(0, 0);
              syncDockToggle(1, 2);
            }
          },
          {
            short: "权重范数 $\\|W_k\\|_F$ 膨胀压缩有效角步长",
            focus: "norm",
            duration: 6.8,
            caption: "转向右侧第三轨：权重范数比 $\\|W_k\\|_F/\\|W_0\\|_F$ 持续膨胀至 $4\\times$ 以上。在尺度不变层上，名义步长引起的球面转角按 $\\Delta\\theta \\propto \\alpha / \\|W_k\\|_F^2$ 急剧萎缩，使参数实质陷入方向僵化。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.dispK = 4.0;
              params.tasks = 4.0;
              params.actMode = "bare";
              params.symptom = "norm";
              syncDockSlider(0, 4.0, "k = 4.0");
              syncDockToggle(0, 0);
              syncDockToggle(1, 3);
            }
          },
          {
            short: "拖动任务数 $k$ 手柄或切换 $\\mathrm{LayerNorm}$",
            focus: "free",
            duration: 7.0,
            caption: "自由探索模式：直接左右拖动左下任务数 $k \\in [1, 8]$ 蓝色手柄，或切换“加 $\\mathrm{LayerNorm}$”与右侧聚焦胶囊，实时对比三大解剖症状的联动变化。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              params.symptom = "all";
              syncDockToggle(1, 0);
            }
          }
        ],
        controls: [
          {
            id: "tasks",
            type: "slider",
            label: "持续任务数 $k$",
            min: 1.0, max: 8.0, step: 0.2, default: 6.0,
            format: v => "k = " + Number(v).toFixed(1)
          },
          {
            id: "actMode",
            type: "toggle",
            label: "网络结构",
            options: [
              { value: "bare", label: "裸 $\\mathrm{ReLU}$" },
              { value: "ln",   label: "加 $\\mathrm{LayerNorm}$" }
            ],
            default: "bare"
          },
          {
            id: "symptom",
            type: "toggle",
            label: "聚焦症状",
            options: [
              { value: "all",   label: "三症联动" },
              { value: "dorm",  label: "休眠率" },
              { value: "srank", label: "有效秩" },
              { value: "norm",  label: "权重范数" }
            ],
            default: "all"
          }
        ],
        sim: {
          init(params) {
            return {
              dispK: clampVal(Number(params && params.tasks) || 6.0, 1.0, 8.0),
              stepClock: 0,
              userOverride: false
            };
          },
          step(sim, dt, params, stepInfo) {
            if (!sim) return;
            const safeDt = Math.min(0.06, Math.max(0.001, dt));
            const focus = (stepInfo && stepInfo.stepFocus) || "free";
            sim.stepClock += safeDt;

            if (!sim.userOverride) {
              if (focus === "dorm") {
                const u = clampVal((sim.stepClock - 0.5) / 5.4, 0, 1);
                const ease = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
                const tgt = 1.0 + 6.2 * ease;
                sim.dispK = tgt;
                const snapped = Math.round(tgt * 5) / 5;
                if (Math.abs(params.tasks - snapped) >= 0.19) {
                  params.tasks = snapped;
                  syncDockSlider(0, snapped, "k = " + snapped.toFixed(1));
                }
              } else if (focus === "srank") {
                const u = clampVal((sim.stepClock - 0.4) / 5.4, 0, 1);
                const ease = 1 - Math.pow(1 - u, 3);
                const tgt = 2.0 + 6.0 * ease;
                sim.dispK = tgt;
                const snapped = Math.round(tgt * 5) / 5;
                if (Math.abs(params.tasks - snapped) >= 0.19) {
                  params.tasks = snapped;
                  syncDockSlider(0, snapped, "k = " + snapped.toFixed(1));
                }
              } else if (focus === "norm") {
                const u = clampVal((sim.stepClock - 0.4) / 5.0, 0, 1);
                const ease = 1 - Math.pow(1 - u, 3);
                const tgt = 4.0 + 4.0 * ease;
                sim.dispK = tgt;
                const snapped = Math.round(tgt * 5) / 5;
                if (Math.abs(params.tasks - snapped) >= 0.19) {
                  params.tasks = snapped;
                  syncDockSlider(0, snapped, "k = " + snapped.toFixed(1));
                }
              } else {
                sim.dispK += (params.tasks - sim.dispK) * Math.min(1, safeDt * 7.0);
              }
            } else {
              sim.dispK += (params.tasks - sim.dispK) * Math.min(1, safeDt * 9.0);
            }
          },
          onParamChange(sim, key, params) {
            if (!sim) return;
            sim.userOverride = true;
            if (key === "tasks") sim.dispK = clampVal(Number(params.tasks) || 1, 1, 8);
          }
        },
        render(g, progress, params, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const isThumb = !!ctx.isThumbnail;
          const sim = ctx.sim || { dispK: params.tasks || 6.0, userOverride: true };
          const stepFocus = isThumb ? "free" : (ctx.stepFocus || "free");
          const hKey = ctx.hoverKey || null;

          const kNow = isThumb ? 6.4 : clampVal(sim.dispK, 1.0, 8.0);
          const actMode = isThumb ? "bare" : (params.actMode || "bare");
          const symFilter = isThumb ? "all" : (params.symptom || "all");
          const an = computeBeat1Anatomy(kNow, actMode);

          const focusDorm  = hKey === "dorm"  || symFilter === "dorm"  || stepFocus === "dorm";
          const focusSrank = hKey === "srank" || symFilter === "srank" || stepFocus === "srank";
          const focusNorm  = hKey === "norm"  || hKey === "ntk" || symFilter === "norm" || stepFocus === "norm";
          const anySingle  = symFilter !== "all" || hKey !== null || (stepFocus !== "free");

          const dormOp  = (!anySingle || focusDorm)  ? 1.0 : 0.45;
          const srankOp = (!anySingle || focusSrank) ? 1.0 : 0.45;
          const normOp  = (!anySingle || focusNorm)  ? 1.0 : 0.45;

          /* ---------- 左侧开放舞台：4×6 ReLU 网格 + 奇异值谱 + 任务数拖轨 ---------- */
          S.richText(g, {
            x: 52, y: 156, w: 472, h: 30,
            text: "隐层解剖：$4\\times 6$ 激活网格与特征奇异值谱",
            fontSize: 18.0, weight: 800, color: P.navy
          });
          mathPill(g, S, {
            x: 788, y: 171, w: 244, h: 28, anchor: "end",
            text: an.isLN ? `任务 $k=${kNow.toFixed(1)}$ · 加 $\\mathrm{LayerNorm}$` : `任务 $k=${kNow.toFixed(1)}$ · 裸 $\\mathrm{ReLU}$`,
            color: an.isLN ? P.teal : P.brand,
            bg: an.isLN ? P.tealPale : P.pale,
            fontSize: 12.2
          });

          // 1A：4×6 = 24 ReLU 隐层神经元网格 (x: 52..788, y: 196..452)
          const gGrid = S.el("g", { opacity: dormOp });
          g.appendChild(gGrid);
          gGrid.appendChild(S.el("rect", {
            x: 52, y: 196, width: 736, height: 256, rx: 12,
            fill: "#F8FAFC",
            stroke: focusDorm ? P.red : "#CBD5E1",
            "stroke-width": focusDorm ? 1.9 : 1.2
          }));
          S.richText(gGrid, {
            x: 68, y: 204, w: 430, h: 24,
            text: "隐层 $\\mathrm{ReLU}$ 网格（蓝：活跃传导，灰：休眠零梯度）",
            fontSize: 13.4, weight: 700, color: P.navy
          });
          mathPill(gGrid, S, {
            x: 774, y: 217, w: 224, h: 24, anchor: "end",
            text: `休眠 $${an.deadCount}/24$（$${(an.dormRatio * 100).toFixed(1)}\\%$）`,
            color: an.dormRatio > 0.35 ? P.red : P.teal,
            bg: an.dormRatio > 0.35 ? P.redPale : P.tealPale,
            fontSize: 12.0
          });

          const cellW = 104, cellH = 40, gapX = 14, gapY = 12;
          const gx0 = 73, gy0 = 240;
          an.neurons.forEach(nr => {
            const cx = gx0 + nr.col * (cellW + gapX);
            const cy = gy0 + nr.row * (cellH + gapY);
            if (nr.isDormant) {
              gGrid.appendChild(S.el("rect", {
                x: cx, y: cy, width: cellW, height: cellH, rx: 8,
                fill: "#E2E8F0", stroke: "#94A3B8", "stroke-width": 1.3, "stroke-dasharray": "4 3"
              }));
              gGrid.appendChild(S.el("circle", {
                cx: cx + 18, cy: cy + cellH / 2, r: 9.5,
                fill: P.redPale, stroke: P.red, "stroke-width": 1.3
              }));
              gGrid.appendChild(S.el("text", {
                x: cx + 18, y: cy + cellH / 2 + 4, fill: P.red,
                "font-size": 11.2, "font-weight": 800, "text-anchor": "middle"
              }, "0"));
              gGrid.appendChild(S.el("text", {
                x: cx + 64, y: cy + 17, fill: "#64748B",
                "font-size": 11.2, "font-weight": 700, "text-anchor": "middle"
              }, "休眠单元"));
              gGrid.appendChild(S.el("text", {
                x: cx + 64, y: cy + 32, fill: "#94A3B8",
                "font-size": 10.4, "font-weight": 600, "text-anchor": "middle"
              }, "梯度归零"));
            } else {
              const strength = clampVal(nr.act / 1.45, 0.25, 1.0);
              const fillAlpha = (0.12 + 0.26 * strength).toFixed(2);
              const barW = Math.max(12, Math.round(strength * (cellW - 22)));
              gGrid.appendChild(S.el("rect", {
                x: cx, y: cy, width: cellW, height: cellH, rx: 8,
                fill: `rgba(30, 64, 175, ${fillAlpha})`,
                stroke: P.brandLight, "stroke-width": 1.5
              }));
              gGrid.appendChild(S.el("text", {
                x: cx + 10, y: cy + 17, fill: P.navy,
                "font-size": 11.4, "font-weight": 800
              }, `#${nr.idx + 1}`));
              gGrid.appendChild(S.el("text", {
                x: cx + cellW - 10, y: cy + 17, fill: P.brand,
                "font-size": 11.5, "font-weight": 800, "text-anchor": "end",
                "font-family": "ui-monospace, Menlo, monospace"
              }, nr.act.toFixed(2)));
              gGrid.appendChild(S.el("rect", {
                x: cx + 10, y: cy + 25, width: cellW - 20, height: 6, rx: 3, fill: "rgba(255,255,255,0.75)"
              }));
              gGrid.appendChild(S.el("rect", {
                x: cx + 10, y: cy + 25, width: barW, height: 6, rx: 3, fill: P.brand
              }));
            }
          });

          // 1B：特征奇异值谱 σ_1 .. σ_8 与有效秩 srank_0.05(Φ_k) (x: 52..788, y: 466..664)
          const gSpec = S.el("g", { opacity: srankOp });
          g.appendChild(gSpec);
          gSpec.appendChild(S.el("rect", {
            x: 52, y: 466, width: 736, height: 198, rx: 12,
            fill: P.white,
            stroke: focusSrank ? P.brand : "#CBD5E1",
            "stroke-width": focusSrank ? 1.9 : 1.2
          }));
          S.richText(gSpec, {
            x: 68, y: 474, w: 430, h: 24,
            text: "特征奇异值谱 $\\sigma_1 \\dots \\sigma_8$ 向主方向坍塌",
            fontSize: 13.4, weight: 700, color: P.navy
          });
          mathPill(gSpec, S, {
            x: 774, y: 486, w: 230, h: 24, anchor: "end",
            tex: `\\mathrm{srank}_{0.05}(\\Phi_k) = ${an.srank} / 8`,
            color: an.srank <= 3 ? P.red : P.brand,
            bg: an.srank <= 3 ? P.redPale : P.pale,
            fontSize: 12.2
          });

          const baseSpecY = 628, maxBarH = 110;
          const spX0 = 104, spStep = 82, barW = 46;
          // 水平参考线
          [0, 0.5, 1.0].forEach(lv => {
            const yy = baseSpecY - lv * maxBarH;
            gSpec.appendChild(S.el("line", {
              x1: 92, y1: yy, x2: 766, y2: yy,
              stroke: lv === 0 ? P.slate : "#E2E8F0", "stroke-width": lv === 0 ? 1.5 : 1
            }));
            gSpec.appendChild(S.el("text", {
              x: 84, y: yy + 4, fill: P.subtle, "font-size": 11.2, "text-anchor": "end"
            }, lv.toFixed(1)));
          });

          an.sigmas.forEach((sv, idx) => {
            const bx = spX0 + idx * spStep;
            const bh = Math.max(4, sv * maxBarH);
            const inEff = idx < an.srank;
            const fillCol = idx === 0 ? P.brand : (inEff ? P.brandLight : "#CBD5E1");
            gSpec.appendChild(S.el("rect", {
              x: bx, y: baseSpecY - bh, width: barW, height: bh, rx: 6,
              fill: fillCol, opacity: inEff ? 0.92 : 0.65
            }));
            gSpec.appendChild(S.el("text", {
              x: bx + barW / 2, y: baseSpecY - bh - 5,
              fill: inEff ? P.navy : P.subtle,
              "font-size": 11.2, "font-weight": 700, "text-anchor": "middle",
              "font-family": "ui-monospace, Menlo, monospace"
            }, sv.toFixed(2)));
            S.mathLabel(gSpec, {
              x: bx + barW / 2, y: baseSpecY + 18,
              tex: `\\sigma_${idx + 1}`, size: 12.6,
              color: inEff ? P.navy : P.subtle, w: 44, h: 20
            });
          });

          // 95% 能量有效秩截断虚线（置于第 srank 根柱右侧）
          if (an.srank < 8) {
            const cutX = spX0 + (an.srank - 1) * spStep + barW + (spStep - barW) / 2;
            gSpec.appendChild(S.el("line", {
              x1: cutX, y1: 506, x2: cutX, y2: baseSpecY,
              stroke: P.gold, "stroke-width": 2.0, "stroke-dasharray": "5 4"
            }));
            const lblOnRight = an.srank <= 5;
            mathPill(gSpec, S, {
              x: lblOnRight ? cutX + 8 : cutX - 8,
              y: 522,
              w: 138, h: 22,
              anchor: lblOnRight ? "start" : "end",
              text: "$95\\%$ 能量有效截断",
              color: P.gold, bg: P.goldPale, fontSize: 11.2
            });
          }

          // 1C：可拖动持续任务数滑轨 k ∈ [1, 8] (x: 52..788, y: 678..752)
          g.appendChild(S.el("rect", {
            x: 52, y: 678, width: 736, height: 74, rx: 12,
            fill: P.pale, stroke: P.brand, "stroke-opacity": 0.35, "stroke-width": 1.3
          }));
          S.richText(g, {
            x: 68, y: 686, w: 152, h: 22,
            text: "拖动任务切换数 $k$",
            fontSize: 12.6, weight: 800, color: P.brand
          });
          mathPill(g, S, {
            x: 68, y: 726, w: 124, h: 24, anchor: "start",
            tex: `k = ${kNow.toFixed(1)} / 8.0`,
            color: P.brand, bg: P.white, fontSize: 12.0
          });

          const trX0 = 236, trX1 = 754, trY = 708;
          const kToX = kv => trX0 + ((clampVal(kv, 1, 8) - 1) / 7) * (trX1 - trX0);
          g.appendChild(S.el("line", {
            x1: trX0, y1: trY, x2: trX1, y2: trY,
            stroke: "#CBD5E1", "stroke-width": 6, "stroke-linecap": "round"
          }));
          g.appendChild(S.el("line", {
            x1: trX0, y1: trY, x2: kToX(kNow), y2: trY,
            stroke: P.brand, "stroke-width": 6, "stroke-linecap": "round"
          }));
          for (let ti = 1; ti <= 8; ti++) {
            const tx = kToX(ti);
            g.appendChild(S.el("circle", {
              cx: tx, cy: trY, r: 4,
              fill: ti <= kNow + 0.05 ? P.brand : "#94A3B8"
            }));
            S.mathLabel(g, {
              x: tx, y: trY + 24, tex: `T_${ti}`,
              size: 11.6, color: ti <= kNow + 0.05 ? P.navy : P.subtle, w: 34, h: 18
            });
          }

          S.draggable(g, {
            id: "ch22-b1-task",
            x: kToX(kNow), y: trY, r: 12.0,
            color: P.brand,
            pulse: !isThumb && (stepFocus === "free" || stepFocus === "dorm"),
            ctx,
            onDrag(svgX) {
              const raw = 1 + clampVal((svgX - trX0) / (trX1 - trX0), 0, 1) * 7;
              const snapped = Math.round(raw * 5) / 5;
              params.tasks = snapped;
              if (sim) {
                sim.dispK = snapped;
                sim.userOverride = true;
              }
              syncDockSlider(0, snapped, "k = " + snapped.toFixed(1));
            }
          });

          /* ---------- 中间轻量分隔线 ---------- */
          g.appendChild(S.el("line", {
            x1: 806, y1: 160, x2: 806, y2: 752, stroke: "#E2E8F0", "stroke-width": 1.2
          }));

          /* ---------- 右侧开放舞台：三轨同步解剖轨迹 + 点击聚焦 + 实时机制卡 ---------- */
          S.richText(g, {
            x: 824, y: 156, w: 460, h: 30,
            text: "三大解剖指标跨任务同步演进",
            fontSize: 18.0, weight: 800, color: P.navy
          });

          // 可点击症状聚焦胶囊条 (y: 194..224)
          const symChips = [
            { id: "all",   idx: 0, x: 824,  w: 154, text: "三症联动", col: P.navy,  bg: "#F1F5F9" },
            { id: "dorm",  idx: 1, x: 990,  w: 176, text: "休眠率 $\\rho_{\\mathrm{dorm}}$", col: P.red,   bg: P.redPale },
            { id: "srank", idx: 2, x: 1178, w: 176, text: "有效秩 $\\mathrm{srank}$", col: P.brand, bg: P.pale },
            { id: "norm",  idx: 3, x: 1366, w: 182, text: "范数 $\\|W_k\\|_F$", col: P.gold,  bg: P.goldPale }
          ];
          symChips.forEach(ch => {
            const active = symFilter === ch.id;
            const cg = mathPill(g, S, {
              x: ch.x, y: 209, w: ch.w, h: 28, anchor: "start",
              text: ch.text,
              color: active ? P.white : ch.col,
              bg: active ? ch.col : ch.bg,
              fontSize: 12.2,
              strokeOpacity: active ? 0 : 0.45
            });
            S.clickable(cg, () => {
              params.symptom = ch.id;
              if (sim) sim.userOverride = true;
              syncDockToggle(1, ch.idx);
              if (ctx.rerender) ctx.rerender();
            });
          });

          // 3 轨共享任务轴同步图 (x: 824..1548, y: 234..568)
          g.appendChild(S.el("rect", {
            x: 824, y: 234, width: 724, height: 334, rx: 12,
            fill: P.white, stroke: "#CBD5E1", "stroke-width": 1.25
          }));

          const lpx = 944, lpw = 510;
          const sxK = kv => lpx + ((clampVal(kv, 1, 8) - 1) / 7) * lpw;
          const curKX = sxK(kNow);

          // 采样 3 条平滑参考轨迹（1..8）
          const NS = 42;
          const trajDorm = [], trajSrank = [], trajNorm = [];
          for (let i = 0; i <= NS; i++) {
            const kv = 1 + (7 * i) / NS;
            const a = computeBeat1Anatomy(kv, actMode);
            trajDorm.push([kv, a.dormRatio * 100]);
            trajSrank.push([kv, a.srank]);
            trajNorm.push([kv, a.normRatio]);
          }

          const lanes = [
            {
              key: "dorm", idx: 1, y0: 248, h: 86,
              yMin: 0, yMax: 85, ticks: [0, 40, 80],
              titleTex: "\\rho_{\\mathrm{dorm}}",
              subTxt: "休眠率",
              col: P.red, bg: P.redPale, op: dormOp, hot: focusDorm,
              pts: trajDorm, curVal: an.dormRatio * 100,
              valStr: `${(an.dormRatio * 100).toFixed(1)}%`
            },
            {
              key: "srank", idx: 2, y0: 350, h: 86,
              yMin: 0, yMax: 8, ticks: [2, 5, 8],
              titleTex: "\\mathrm{srank}",
              subTxt: "有效秩",
              col: P.brand, bg: P.pale, op: srankOp, hot: focusSrank,
              pts: trajSrank, curVal: an.srank,
              valStr: `${an.srank} / 8`
            },
            {
              key: "norm", idx: 3, y0: 452, h: 86,
              yMin: 0.8, yMax: 5.0, ticks: [1, 3, 5],
              titleTex: "\\|W_k\\|_F",
              subTxt: "范数比",
              col: P.gold, bg: P.goldPale, op: normOp, hot: focusNorm,
              pts: trajNorm, curVal: an.normRatio,
              valStr: `${an.normRatio.toFixed(2)}×`
            }
          ];

          lanes.forEach(ln => {
            const lg = S.el("g", { opacity: ln.op });
            const sy = v => ln.y0 + ln.h - ((clampVal(v, ln.yMin, ln.yMax) - ln.yMin) / (ln.yMax - ln.yMin)) * ln.h;

            // 左侧独立指标名列 (x: 830..908)，与曲线零重叠
            S.mathLabel(lg, {
              x: 868, y: ln.y0 + ln.h / 2 - 10, tex: ln.titleTex,
              size: 12.6, color: ln.col, anchor: "middle", w: 76, h: 22
            });
            lg.appendChild(S.el("text", {
              x: 868, y: ln.y0 + ln.h / 2 + 16, fill: P.muted,
              "font-size": 11.0, "font-weight": 700, "text-anchor": "middle"
            }, ln.subTxt));

            lg.appendChild(S.el("rect", {
              x: lpx, y: ln.y0, width: lpw, height: ln.h, rx: 7,
              fill: ln.hot ? ln.bg : "#F8FAFC",
              "fill-opacity": ln.hot ? 0.55 : 0.75,
              stroke: ln.hot ? ln.col : "#E2E8F0",
              "stroke-width": ln.hot ? 1.5 : 1.0
            }));
            // 纵轴刻度
            ln.ticks.forEach(tv => {
              const yy = sy(tv);
              lg.appendChild(S.el("line", {
                x1: lpx, y1: yy, x2: lpx + lpw, y2: yy,
                stroke: "#E2E8F0", "stroke-width": 0.9
              }));
              lg.appendChild(S.el("text", {
                x: lpx - 8, y: yy + 4, fill: P.subtle, "font-size": 10.8, "text-anchor": "end"
              }, ln.key === "dorm" ? `${tv}%` : String(tv)));
            });
            // 完整暗轨迹 + 截至 kNow 的高亮轨迹与面积
            const fullD = ln.pts.map((pt, i) => `${i === 0 ? "M" : "L"} ${sxK(pt[0]).toFixed(1)} ${sy(pt[1]).toFixed(1)}`).join(" ");
            lg.appendChild(S.el("path", {
              d: fullD, fill: "none", stroke: ln.col, "stroke-width": 1.6, "stroke-dasharray": "4 4", opacity: 0.32
            }));

            const activePts = ln.pts.filter(pt => pt[0] <= kNow);
            activePts.push([kNow, ln.curVal]);
            if (activePts.length >= 2) {
              const actD = activePts.map((pt, i) => `${i === 0 ? "M" : "L"} ${sxK(pt[0]).toFixed(1)} ${sy(pt[1]).toFixed(1)}`).join(" ");
              const areaD = actD + ` L ${curKX.toFixed(1)} ${(ln.y0 + ln.h).toFixed(1)} L ${lpx.toFixed(1)} ${(ln.y0 + ln.h).toFixed(1)} Z`;
              lg.appendChild(S.el("path", { d: areaD, fill: ln.col, "fill-opacity": 0.13 }));
              lg.appendChild(S.el("path", {
                d: actD, fill: "none", stroke: ln.col, "stroke-width": 3.0, "stroke-linecap": "round", "stroke-linejoin": "round"
              }));
            }
            // 当前光标圆点与右侧数值徽章
            const cyNow = sy(ln.curVal);
            lg.appendChild(S.el("circle", {
              cx: curKX, cy: cyNow, r: 5.5, fill: ln.col, stroke: P.white, "stroke-width": 2
            }));
            lg.appendChild(S.el("rect", {
              x: lpx + lpw + 10, y: ln.y0 + ln.h / 2 - 16, width: 74, height: 32, rx: 7,
              fill: ln.bg, stroke: ln.col, "stroke-opacity": 0.55, "stroke-width": 1.2
            }));
            lg.appendChild(S.el("text", {
              x: lpx + lpw + 47, y: ln.y0 + ln.h / 2 + 5,
              fill: ln.col, "font-size": 13.0, "font-weight": 800, "text-anchor": "middle",
              "font-family": "ui-monospace, Menlo, monospace"
            }, ln.valStr));

            S.clickable(lg, () => {
              params.symptom = symFilter === ln.key ? "all" : ln.key;
              if (sim) sim.userOverride = true;
              syncDockToggle(1, symFilter === ln.key ? 0 : ln.idx);
              if (ctx.rerender) ctx.rerender();
            });
            g.appendChild(lg);
          });

          // 穿透三轨的共享垂直当前任务线与底部刻度
          g.appendChild(S.el("line", {
            x1: curKX, y1: 246, x2: curKX, y2: 540,
            stroke: P.navy, "stroke-width": 1.5, "stroke-dasharray": "5 4", opacity: 0.65
          }));
          for (let ti = 1; ti <= 8; ti++) {
            S.mathLabel(g, {
              x: sxK(ti), y: 554, tex: `k=${ti}`,
              size: 11.4, color: Math.abs(ti - kNow) < 0.5 ? P.brand : P.subtle, w: 38, h: 18
            });
          }

          // 右侧底部：三张症状机理摘要卡 (x: 824..1548, y: 582..752)
          const mechCards = [
            {
              key: "dorm", idx: 1, x: 824, col: P.red, bg: P.redPale, op: dormOp, hot: focusDorm,
              title: "症状 1 · 门控休眠",
              valTex: `\\rho_{\\mathrm{dorm}} = ${(an.dormRatio * 100).toFixed(1)}\\%`,
              note: "预激活跌入 $z \\le 0$ 死区，反向梯度恒为零"
            },
            {
              key: "srank", idx: 2, x: 1070, col: P.brand, bg: P.pale, op: srankOp, hot: focusSrank,
              title: "症状 2 · 特征秩坍塌",
              valTex: `\\mathrm{srank}_{0.05} = ${an.srank}`,
              note: `首奇异值独占 $${an.topEnergyPct.toFixed(0)}\\%$ 谱能量，表达维数萎缩`
            },
            {
              key: "norm", idx: 3, x: 1316, col: P.gold, bg: P.goldPale, op: normOp, hot: focusNorm,
              title: "症状 3 · 范数膨胀",
              valTex: `\\tilde{\\alpha}/\\alpha \\approx ${an.effStepPct.toFixed(1)}\\%`,
              note: "球面角步长按 $1/\\|W_k\\|_F^2$ 衰减，参数方向硬化"
            }
          ];
          mechCards.forEach(mc => {
            const cg = S.el("g", { opacity: mc.op });
            cg.appendChild(S.el("rect", {
              x: mc.x, y: 582, width: 232, height: 170, rx: 12,
              fill: mc.hot ? mc.bg : "#F8FAFC",
              stroke: mc.col, "stroke-opacity": mc.hot ? 0.90 : 0.35,
              "stroke-width": mc.hot ? 2.0 : 1.25
            }));
            S.richText(cg, {
              x: mc.x + 12, y: 594, w: 208, h: 24,
              text: mc.title, fontSize: 13.8, weight: 800, color: mc.col, align: "center"
            });
            S.tex(cg, {
              x: mc.x + 12, y: 626, w: 208, h: 38,
              tex: mc.valTex, fontSize: 15.8, color: P.navy, align: "center",
              bg: P.white, border: mc.col, rx: 8
            });
            S.richText(cg, {
              x: mc.x + 14, y: 676, w: 204, h: 64,
              text: mc.note, fontSize: 12.2, weight: 600, color: P.slate, align: "center", lineHeight: 1.45
            });
            S.clickable(cg, () => {
              params.symptom = symFilter === mc.key ? "all" : mc.key;
              if (sim) sim.userOverride = true;
              syncDockToggle(1, symFilter === mc.key ? 0 : mc.idx);
              if (ctx.rerender) ctx.rerender();
            });
            g.appendChild(cg);
          });

          /* ---------- 底部联动 KaTeX 公式条 (y: 772..832) ---------- */
          S.linkedEq(g, {
            x: 52, y: 772, w: 1496, h: 60, fontSize: 16.0, ctx,
            tokens: [
              { tex: "\\rho_{\\mathrm{dorm}} \\uparrow", key: "dorm", color: P.red, bg: P.redPale, w: 112 },
              { tex: "\\Longrightarrow", w: 42 },
              { tex: "\\mathrm{srank}_\\delta(\\Phi_k) \\downarrow", key: "srank", color: P.brand, bg: P.pale, w: 166 },
              { tex: "\\Longrightarrow", w: 42 },
              { tex: "\\|W_k\\|_F \\uparrow", key: "norm", color: P.gold, bg: P.goldPale, w: 108 },
              { tex: "\\Longrightarrow", w: 42 },
              { tex: "\\tilde{\\alpha}_k \\propto \\alpha / \\|W_k\\|_F^2 \\downarrow", key: "ntk", color: P.navy, bg: "#F1F5F9", w: 238 }
            ]
          });
        }
      },

      /* ====================================================================
         节拍 2（算法）：四大可塑性修复策略跨 6 次任务切换实时对照
         ==================================================================== */
      {
        tag: "算法",
        shortTitle: "四大保塑策略对照",
        title: "四大可塑性修复策略跨 $6$ 次任务切换实时对照",
        core: "标准梯度法随切换退化；收缩扰动、$\\mathrm{CBP}$ 零冲击再生与 $\\mathrm{LayerNorm+UPGD}$ 分别护航新学可塑性与旧知保留",
        caption: "实时对比四种策略跨 $6$ 次任务切换的在线学习曲线、新学可塑性、历史保留率与残余休眠率；点击策略胶囊或右侧 $\\mathrm{CBP}$ 再生按钮观察出权清零的零冲击机制。",
        steps: [
          {
            short: "标准 $\\mathrm{SGD/Adam}$ 跨任务逐轮退化",
            focus: "sgd",
            duration: 7.0,
            caption: "先看红色基准曲线：标准 $\\mathrm{SGD/Adam}$ 在第 $1$ 任务能达到 $90\\%$ 以上精度，但每次切换都叠加休眠与低秩坍塌，至第 $6$ 任务新学精度跌破 $45\\%$，呈现典型可塑性丧失。",
            onEnter(sim, params) {
              Object.assign(sim, createBeat2Sim(params));
              sim.stepClock = 0;
              sim.userOverride = false;
              params.focusMethod = "sgd";
              syncDockToggle(0, 1);
            }
          },
          {
            short: "$\\mathrm{Shrink\\&Perturb}$ 周期收缩并注入随机先验",
            focus: "sp",
            duration: 6.8,
            caption: "金色曲线 $\\mathrm{Shrink\\&Perturb}$ 周期执行 $\\boldsymbol{\\theta} \\leftarrow \\lambda\\boldsymbol{\\theta} + \\sigma\\boldsymbol{\\xi}$，温和压低范数并唤醒通道，新学精度明显回升；但无差别全局收缩会同时冲刷部分旧任务知识。",
            onEnter(sim, params) {
              sim.stepClock = 0;
              sim.userOverride = false;
              while (sim.step < 68) advanceBeat2Once(sim, params);
              params.focusMethod = "sp";
              syncDockToggle(0, 2);
            }
          },
          {
            short: "$\\mathrm{CBP}$ 追踪效用再生低效单元且出权清零",
            focus: "cbp",
            duration: 7.2,
            caption: "蓝色曲线 $\\mathrm{CBP}$ 仅挑出成熟低效用休眠单元重抽入权，并将输出权重严格清零 $w_i^{\\mathrm{out}} \\leftarrow 0$。看右下角再生图示：替换瞬间输出扰动为零，同时在下一步立刻重启梯度流。",
            onEnter(sim, params) {
              sim.stepClock = 0;
              sim.userOverride = false;
              while (sim.step < 118) advanceBeat2Once(sim, params);
              triggerCbpReinitDemo(sim);
              params.focusMethod = "cbp";
              syncDockToggle(0, 3);
            }
          },
          {
            short: "$\\mathrm{LayerNorm+UPGD}$ 协同兼得保塑与抗遗忘",
            focus: "upgd",
            duration: 7.0,
            caption: "青色曲线 $\\mathrm{LayerNorm+UPGD}$ 以归一化锁稳预激活几何，并以平滑效用门控 $(1-\\bar{u}_i)(g_i+\\xi_i)$ 软保护高贡献权重、放活低效权重，在第 $6$ 任务新学精度与旧知保留上实现最佳平衡。",
            onEnter(sim, params) {
              sim.stepClock = 0;
              sim.userOverride = false;
              while (sim.step < 168) advanceBeat2Once(sim, params);
              params.focusMethod = "all";
              syncDockToggle(0, 0);
            }
          }
        ],
        controls: [
          {
            id: "rho",
            type: "slider",
            label: "$\\mathrm{CBP}$ 替换率 $\\rho$",
            min: 0.01, max: 0.14, step: 0.01, default: 0.06,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "lam",
            type: "slider",
            label: "$\\mathrm{S\\&P}$ 收缩 $\\lambda$",
            min: 0.60, max: 0.96, step: 0.02, default: 0.84,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "focusMethod",
            type: "toggle",
            label: "聚焦策略",
            options: [
              { value: "all",  label: "四法对照" },
              { value: "sgd",  label: "标准 SGD" },
              { value: "sp",   label: "S&P" },
              { value: "cbp",  label: "CBP" },
              { value: "upgd", label: "LN+UPGD" }
            ],
            default: "all"
          },
          {
            id: "nextSwitch",
            type: "button",
            label: "推进 1 次切换",
            tone: "teal",
            onClick: (p, sim, h) => {
              if (sim) {
                sim.userOverride = true;
                if (sim.step >= B2_TOTAL) {
                  Object.assign(sim, createBeat2Sim(p));
                  sim.userOverride = true;
                } else {
                  const nextBoundary = Math.min(B2_TOTAL, (Math.floor(sim.step / B2_PER_TASK) + 1) * B2_PER_TASK + 8);
                  while (sim.step < Math.min(B2_TOTAL, nextBoundary)) {
                    advanceBeat2Once(sim, p);
                  }
                }
              }
              h.rerender();
            }
          },
          {
            id: "rerun6",
            type: "button",
            label: "重跑 6 轮",
            tone: "gold",
            onClick: (p, sim, h) => {
              if (sim) {
                Object.assign(sim, createBeat2Sim(p));
                sim.userOverride = false;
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
            sim.reinitPulse = Math.max(0, sim.reinitPulse - safeDt * 0.95);
            sim.stepAcc += safeDt;
            // 平静推进：约每秒 8 步，全 6 轮约 21 秒自然走完
            const interval = 0.125;
            while (sim.stepAcc >= interval && sim.step < B2_TOTAL) {
              sim.stepAcc -= interval;
              advanceBeat2Once(sim, params);
            }
          },
          onParamChange(sim, key, params) {
            if (!sim) return;
            if (key === "rho" || key === "lam") {
              const targetStep = Math.max(48, sim.step);
              Object.assign(sim, createBeat2Sim(params));
              while (sim.step < targetStep) advanceBeat2Once(sim, params);
              sim.userOverride = true;
            } else if (key === "focusMethod") {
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
            while (sim.step < B2_TOTAL) advanceBeat2Once(sim, params);
          }
          const hKey = ctx.hoverKey || null;
          const focusMethod = isThumb ? "all" : (params.focusMethod || "all");
          const activeMethod = hKey && ["sgd", "sp", "cbp", "upgd"].includes(hKey)
            ? hKey
            : (focusMethod === "all" ? null : focusMethod);

          const curTask = Math.min(B2_TASKS, Math.floor(Math.max(0, sim.step - 1) / B2_PER_TASK) + 1);
          const rho = clampVal(Number(params.rho) || 0.06, 0.01, 0.14);
          const lam = clampVal(Number(params.lam) || 0.84, 0.60, 0.96);

          /* ---------- 左侧开放舞台：6 任务在线曲线 + 策略胶囊 + 超参诊断 ---------- */
          S.richText(g, {
            x: 52, y: 156, w: 540, h: 30,
            text: "跨 $6$ 次非平稳任务切换的实时在线学习曲线",
            fontSize: 18.0, weight: 800, color: P.navy
          });
          mathPill(g, S, {
            x: 938, y: 171, w: 236, h: 28, anchor: "end",
            text: `任务 $T_${curTask}$ · 步数 $${sim.step}/${B2_TOTAL}$`,
            color: P.teal, bg: P.tealPale, fontSize: 12.2
          });

          // 可点击策略聚焦胶囊条 (y: 194..224)
          const methodChips = [
            { id: "all",  idx: 0, x: 52,  w: 132, label: "四法对照",      col: P.navy,  bg: "#F1F5F9" },
            { id: "sgd",  idx: 1, x: 196, w: 170, label: "标准 SGD/Adam", col: P.red,   bg: P.redPale },
            { id: "sp",   idx: 2, x: 378, w: 182, label: "Shrink & Perturb", col: P.gold, bg: P.goldPale },
            { id: "cbp",  idx: 3, x: 572, w: 170, label: "CBP 效用再生",  col: P.brand, bg: P.pale },
            { id: "upgd", idx: 4, x: 754, w: 184, label: "LayerNorm + UPGD", col: P.teal, bg: P.tealPale }
          ];
          methodChips.forEach(mc => {
            const isSel = focusMethod === mc.id;
            const cg = mathPill(g, S, {
              x: mc.x, y: 209, w: mc.w, h: 28, anchor: "start",
              text: mc.label,
              color: isSel ? P.white : mc.col,
              bg: isSel ? mc.col : mc.bg,
              fontSize: 12.0, strokeOpacity: isSel ? 0 : 0.45
            });
            S.clickable(cg, () => {
              params.focusMethod = mc.id;
              if (sim) sim.userOverride = true;
              syncDockToggle(0, mc.idx);
              if (ctx.rerender) ctx.rerender();
            });
          });

          // 主学习曲线容器 (x: 52..938, y: 234..630)
          g.appendChild(S.el("rect", {
            x: 52, y: 234, width: 886, height: 396, rx: 12,
            fill: P.white, stroke: "#CBD5E1", "stroke-width": 1.3
          }));

          const px = 114, py = 268, pw = 796, ph = 314;
          const sx = stepV => px + (clampVal(stepV, 0, B2_TOTAL) / B2_TOTAL) * pw;
          const sy = accV => py + ph - ((clampVal(accV, 0.20, 1.00) - 0.20) / 0.80) * ph;

          // 6 个任务交替浅底纹 + 垂直切换线
          for (let ti = 0; ti < B2_TASKS; ti++) {
            const tx0 = sx(ti * B2_PER_TASK);
            const tw = pw / B2_TASKS;
            if (ti % 2 === 1) {
              g.appendChild(S.el("rect", {
                x: tx0, y: py, width: tw, height: ph, fill: "#F8FAFC"
              }));
            }
            if (ti > 0) {
              g.appendChild(S.el("line", {
                x1: tx0, y1: py, x2: tx0, y2: py + ph,
                stroke: "#CBD5E1", "stroke-width": 1.4, "stroke-dasharray": "5 4"
              }));
            }
            S.mathLabel(g, {
              x: tx0 + tw / 2, y: py - 12,
              tex: `\\text{任务 } T_${ti + 1}`,
              size: 11.6, color: (ti + 1) === curTask ? P.brand : P.muted, w: 72, h: 20
            });
          }

          // 水平网格与刻度
          [0.2, 0.4, 0.6, 0.8, 1.0].forEach(lv => {
            const yy = sy(lv);
            g.appendChild(S.el("line", {
              x1: px, y1: yy, x2: px + pw, y2: yy,
              stroke: lv === 0.2 ? P.slate : "#E2E8F0", "stroke-width": lv === 0.2 ? 1.5 : 1
            }));
            g.appendChild(S.el("text", {
              x: px - 10, y: yy + 4, fill: P.subtle, "font-size": 11.5, "text-anchor": "end"
            }, `${Math.round(lv * 100)}%`));
          });
          g.appendChild(S.el("line", { x1: px, y1: py, x2: px, y2: py + ph, stroke: P.slate, "stroke-width": 1.5 }));
          S.richText(g, {
            x: px + pw / 2 - 140, y: 598, w: 280, h: 22,
            text: "跨 $6$ 次任务切换的连续在线步数 $t$",
            fontSize: 12.6, weight: 700, color: P.slate, align: "center"
          });

          // 绘制 4 条实时学习曲线
          B2_METHOD_META.forEach(mm => {
            const col = P[mm.colKey];
            const pts = sim.hist[mm.id] || [];
            if (pts.length < 2) return;
            const isDim = activeMethod && activeMethod !== mm.id;
            const isHot = activeMethod === mm.id;
            const d = pts.map((pt, i) => `${i === 0 ? "M" : "L"} ${sx(pt[0]).toFixed(1)} ${sy(pt[1]).toFixed(1)}`).join(" ");
            g.appendChild(S.el("path", {
              d, fill: "none", stroke: col,
              "stroke-width": isHot ? 3.8 : (isDim ? 1.8 : 2.8),
              "stroke-dasharray": mm.id === "sp" ? "7 4" : undefined,
              "stroke-linecap": "round", "stroke-linejoin": "round",
              opacity: isDim ? 0.24 : 0.96
            }));
            const last = pts[pts.length - 1];
            g.appendChild(S.el("circle", {
              cx: sx(last[0]), cy: sy(last[1]),
              r: isHot ? 5.6 : 4.2, fill: col, stroke: P.white, "stroke-width": 1.6,
              opacity: isDim ? 0.30 : 1.0
            }));
          });

          // 若已进入第 6 任务，在末端标出可塑性缺口提示
          if (sim.step >= 160 && (!activeMethod || activeMethod === "sgd" || activeMethod === "upgd")) {
            const yTop = sy(sim.st.upgd.acc);
            const yBot = sy(sim.st.sgd.acc);
            const gapX = sx(sim.step) - 6;
            if (yBot - yTop > 28) {
              g.appendChild(S.el("line", {
                x1: gapX, y1: yTop + 6, x2: gapX, y2: yBot - 6,
                stroke: P.red, "stroke-width": 2.0, "stroke-dasharray": "4 3"
              }));
              mathPill(g, S, {
                x: Math.min(px + pw - 10, gapX - 8), y: (yTop + yBot) / 2,
                w: 158, h: 24, anchor: "end",
                text: `可塑性缺口 $${((sim.st.upgd.acc - sim.st.sgd.acc) * 100).toFixed(0)}\\%$`,
                color: P.red, bg: P.redPale, fontSize: 11.6
              });
            }
          }

          // 左侧底部：聚焦策略机理与当前超参诊断条 (x: 52..938, y: 644..752)
          g.appendChild(S.el("rect", {
            x: 52, y: 644, width: 886, height: 108, rx: 12,
            fill: "#F8FAFC", stroke: "#CBD5E1", "stroke-width": 1.25
          }));
          const eqCardMap = {
            sgd:  { col: P.red,   bg: P.redPale,  title: "标准梯度基线", tex: "w_{t+1} = w_t - \\alpha g_t" },
            sp:   { col: P.gold,  bg: P.goldPale, title: "Shrink & Perturb", tex: `\\boldsymbol{\\theta} \\leftarrow ${lam.toFixed(2)}\\boldsymbol{\\theta} + ${(1 - lam).toFixed(2)}\\boldsymbol{\\xi}` },
            cbp:  { col: P.brand, bg: P.pale,     title: "CBP 选择性再生", tex: `u_{i,t} \\text{ 最低 } (\\rho=${rho.toFixed(2)}) \\Rightarrow w_i^{\\mathrm{out}} \\leftarrow 0` },
            upgd: { col: P.teal,  bg: P.tealPale, title: "LayerNorm + UPGD", tex: "w_{i,t+1} = w_{i,t} - \\alpha[(1-\\bar{u}_i)(g_i+\\xi_i) + \\lambda w_i]" }
          };
          const showKey = activeMethod || "upgd";
          const curEq = eqCardMap[showKey];
          S.richText(g, {
            x: 68, y: 653, w: 410, h: 22,
            text: `当前聚焦更新规则（${curEq.title}）`,
            fontSize: 12.8, weight: 800, color: curEq.col
          });
          S.tex(g, {
            x: 68, y: 680, w: 416, h: 56,
            tex: curEq.tex, fontSize: 14.5, color: P.navy, align: "center",
            bg: curEq.bg, border: curEq.col, rx: 8
          });

          const spDiag = lam < 0.72
            ? "S&P 收缩偏强（$\\lambda$ 过低）：休眠下降但旧任务保留率明显受损。"
            : (lam > 0.92 ? "S&P 收缩偏弱（$\\lambda\\to 1$）：范数压制不足，后期新学速度滑落。" : "S&P 位于平衡带：周期回拉先验分布，可塑性恢复温和。");
          const cbpDiag = rho < 0.03
            ? "CBP 替换率 $\\rho$ 偏低：休眠通道补充偏慢，后期新学精度受限。"
            : (rho > 0.10 ? "CBP 替换率 $\\rho$ 偏高：高频置换略微损伤静默旧特征保留。" : "CBP 精准置换低效休眠单元，零输出冲击且保留高贡献骨干。");
          S.richText(g, {
            x: 504, y: 656, w: 420, h: 42,
            text: `• ${spDiag}`,
            fontSize: 12.4, weight: 600, color: P.slate, lineHeight: 1.42
          });
          S.richText(g, {
            x: 504, y: 702, w: 420, h: 42,
            text: `• ${cbpDiag}`,
            fontSize: 12.4, weight: 600, color: P.slate, lineHeight: 1.42
          });

          /* ---------- 中间轻量分隔线 ---------- */
          g.appendChild(S.el("line", {
            x1: 954, y1: 160, x2: 954, y2: 752, stroke: "#E2E8F0", "stroke-width": 1.2
          }));

          /* ---------- 右侧开放舞台：四法实时三项诊断 + CBP 零冲击再生示意 ---------- */
          S.richText(g, {
            x: 970, y: 156, w: 578, h: 30,
            text: "四法实时诊断对照与 $\\mathrm{CBP}$ 零冲击再生",
            fontSize: 18.0, weight: 800, color: P.navy
          });

          // 上部：三项指标分组条形图 (x: 970..1548, y: 196..514)
          g.appendChild(S.el("rect", {
            x: 970, y: 196, width: 578, height: 318, rx: 12,
            fill: P.white, stroke: "#CBD5E1", "stroke-width": 1.25
          }));

          const diagGroups = [
            {
              y: 204,
              title: curTask >= 6 ? "第 $6$ 任务新学精度（可塑性 · 越高越好）" : `当前 $T_${curTask}$ 新学精度（可塑性 · 越高越好）`,
              getter: id => sim.st[id].acc * 100,
              maxV: 100
            },
            {
              y: 308,
              title: "历史任务保留率（抗遗忘 · 越高越好）",
              getter: id => sim.st[id].ret * 100,
              maxV: 100
            },
            {
              y: 412,
              title: "残余休眠单元率 $\\rho_{\\mathrm{dorm}}$（越低越好）",
              getter: id => sim.st[id].d * 100,
              maxV: 80
            }
          ];

          const orderIds = ["upgd", "cbp", "sp", "sgd"];
          const labelById = { upgd: "LN+UPGD", cbp: "CBP 再生", sp: "S&P 收缩", sgd: "标准 SGD" };
          const colById = { upgd: P.teal, cbp: P.brand, sp: P.gold, sgd: P.red };

          diagGroups.forEach((dg, gIdx) => {
            if (gIdx > 0) {
              g.appendChild(S.el("line", {
                x1: 986, y1: dg.y - 4, x2: 1532, y2: dg.y - 4,
                stroke: "#E2E8F0", "stroke-width": 1
              }));
            }
            S.richText(g, {
              x: 986, y: dg.y, w: 540, h: 22,
              text: dg.title, fontSize: 12.6, weight: 800, color: P.navy
            });
            orderIds.forEach((id, ri) => {
              const rowY = dg.y + 25 + ri * 18;
              const val = dg.getter(id);
              const frac = clampVal(val / dg.maxV, 0.02, 1.0);
              const isDim = activeMethod && activeMethod !== id;
              const col = colById[id];
              const rg = S.el("g", { opacity: isDim ? 0.30 : 1.0 });
              rg.appendChild(S.el("text", {
                x: 1066, y: rowY + 10, fill: P.slate,
                "font-size": 11.4, "font-weight": 700, "text-anchor": "end"
              }, labelById[id]));
              rg.appendChild(S.el("rect", {
                x: 1076, y: rowY + 1, width: 396, height: 11, rx: 5, fill: "#F1F5F9"
              }));
              rg.appendChild(S.el("rect", {
                x: 1076, y: rowY + 1, width: Math.max(4, 396 * frac), height: 11, rx: 5, fill: col
              }));
              rg.appendChild(S.el("text", {
                x: 1532, y: rowY + 10.5, fill: col,
                "font-size": 11.6, "font-weight": 800, "text-anchor": "end",
                "font-family": "ui-monospace, Menlo, monospace"
              }, `${val.toFixed(1)}%`));
              g.appendChild(rg);
            });
          });

          // 下部：CBP 效用追踪与出权清零零冲击可视化器 (x: 970..1548, y: 526..752)
          const cbpHot = activeMethod === "cbp" || sim.reinitPulse > 0.05;
          g.appendChild(S.el("rect", {
            x: 970, y: 526, width: 578, height: 226, rx: 12,
            fill: cbpHot ? P.pale : "#F8FAFC",
            stroke: cbpHot ? P.brand : "#CBD5E1",
            "stroke-width": cbpHot ? 1.8 : 1.25
          }));
          S.richText(g, {
            x: 986, y: 534, w: 390, h: 24,
            text: "$\\mathrm{CBP}$ 隐藏单元效用 $u_i$ 与出权清零再生",
            fontSize: 13.4, weight: 800, color: P.navy
          });
          const trigBtn = mathPill(g, S, {
            x: 1534, y: 547, w: 124, h: 24, anchor: "end",
            text: "演示 1 次再生", color: P.white, bg: P.brand, fontSize: 11.5, strokeOpacity: 0
          });
          S.clickable(trigBtn, () => {
            triggerCbpReinitDemo(sim);
            if (ctx.rerender) ctx.rerender();
          });

          // 左侧 6 根隐藏单元效用柱 u_1 .. u_6 (x: 990..1284, y: 568..710)
          const ubX0 = 994, ubStep = 47, ubBaseY = 696, ubMaxH = 100;
          g.appendChild(S.el("line", {
            x1: 988, y1: ubBaseY, x2: 1280, y2: ubBaseY, stroke: P.slate, "stroke-width": 1.3
          }));
          (sim.cbpUnits || []).forEach((un, idx) => {
            const bx = ubX0 + idx * ubStep;
            const bh = Math.max(5, clampVal(un.u, 0, 1) * ubMaxH);
            const isTarget = idx === sim.lastReinitUnit;
            const barCol = isTarget ? (un.reborn ? P.teal : P.red) : P.brand;
            g.appendChild(S.el("rect", {
              x: bx, y: ubBaseY - bh, width: 32, height: bh, rx: 5,
              fill: barCol, opacity: isTarget ? 0.95 : 0.78,
              stroke: isTarget ? P.navy : "none", "stroke-width": isTarget ? 1.6 : 0
            }));
            g.appendChild(S.el("text", {
              x: bx + 16, y: ubBaseY - bh - 5, fill: barCol,
              "font-size": 10.6, "font-weight": 800, "text-anchor": "middle",
              "font-family": "ui-monospace, Menlo, monospace"
            }, un.u.toFixed(2)));
            S.mathLabel(g, {
              x: bx + 16, y: ubBaseY + 16, tex: `u_${un.id}`,
              size: 11.6, color: isTarget ? barCol : P.slate, w: 36, h: 18
            });
          });
          S.richText(g, {
            x: 988, y: 724, w: 294, h: 20,
            text: "仅定向替换效用最低成熟单元，保护主力骨干",
            fontSize: 11.4, weight: 600, color: P.muted, align: "center"
          });

          // 右侧新生单元零冲击连接示意 (x: 1294..1534, y: 568..740)
          g.appendChild(S.el("rect", {
            x: 1294, y: 568, width: 240, height: 172, rx: 10,
            fill: P.white, stroke: P.brand, "stroke-opacity": 0.35, "stroke-width": 1.2
          }));
          const nx = 1414, ny = 630;
          // 入权箭头
          S.arrow(g, { x1: 1312, y1: ny, x2: nx - 32, y2: ny, color: P.brand, width: 2.5, marker: "arr-brand" });
          S.mathLabel(g, { x: 1344, y: ny - 18, tex: "w_i^{\\mathrm{in}} \\sim \\mathcal{D}_0", size: 11.4, color: P.brand, w: 78, h: 20 });
          // 单元圆
          g.appendChild(S.el("circle", {
            cx: nx, cy: ny, r: 26,
            fill: sim.reinitPulse > 0.1 ? P.tealPale : P.pale,
            stroke: sim.reinitPulse > 0.1 ? P.teal : P.brand, "stroke-width": 2.4
          }));
          S.tex(g, {
            x: nx - 22, y: ny - 12, w: 44, h: 24,
            tex: `h_${sim.lastReinitUnit + 1}`, fontSize: 14.2, color: P.navy
          });
          // 出权清零箭头
          S.arrow(g, { x1: nx + 30, y1: ny, x2: 1520, y2: ny, color: P.teal, width: 2.5, dashed: true, marker: "arr-teal" });
          S.mathLabel(g, { x: 1484, y: ny - 18, tex: "w_i^{\\mathrm{out}} \\leftarrow 0", size: 11.6, color: P.teal, w: 74, h: 20 });

          // 零输出冲击等式胶囊
          S.tex(g, {
            x: 1304, y: 672, w: 220, h: 30,
            tex: "\\Delta\\hat{y}(x) = -w_i^{\\mathrm{out}} f_i(x) \\approx 0",
            fontSize: 12.2, color: P.green, align: "center",
            bg: P.greenPale, border: P.green, rx: 7
          });
          S.richText(g, {
            x: 1302, y: 709, w: 224, h: 24,
            text: "当前预测零冲击 · 下步即重启梯度",
            fontSize: 11.4, weight: 700, color: P.slate, align: "center"
          });

          /* ---------- 底部联动 KaTeX 公式条 (y: 772..832) ---------- */
          S.linkedEq(g, {
            x: 52, y: 772, w: 1496, h: 60, fontSize: 15.2, ctx,
            tokens: [
              { tex: "\\text{SGD}:\\; w - \\alpha g_t", key: "sgd", color: P.red, bg: P.redPale, w: 152 },
              { text: "·", w: 22 },
              { tex: "\\text{S\\&P}:\\; \\lambda\\boldsymbol{\\theta} + \\sigma\\boldsymbol{\\xi}", key: "sp", color: P.gold, bg: P.goldPale, w: 180 },
              { text: "·", w: 22 },
              { tex: "\\text{CBP}:\\; u_i \\text{ 最低} \\Rightarrow w_i^{\\mathrm{out}} \\leftarrow 0", key: "cbp", color: P.brand, bg: P.pale, w: 256 },
              { text: "·", w: 22 },
              { tex: "\\text{UPGD}:\\; w - \\alpha[(1-\\bar{u}_i)(g_i+\\xi_i) + \\lambda w_i]", key: "upgd", color: P.teal, bg: P.tealPale, w: 356 }
            ]
          });
        }
      },

      /* ====================================================================
         节拍 3（证明）：休眠不变性、秩坍塌几何与 UPGD 门控下界 (22A05)
         ==================================================================== */
      {
        tag: "证明",
        shortTitle: "休眠不变性与 22A05 下界",
        title: "休眠不变性、秩坍塌几何与 $\\mathrm{UPGD}$ 门控下界（$\\mathrm{22A05}$）",
        core: "死区 $\\mathrm{ReLU}$ 为零梯度吸收态；$\\mathrm{22A05}$ 证明 $\\mathrm{UPGD}$ 写入因子 $1-\\bar{u}_i$ 严格大于 $\\frac{1}{1+e}\\approx 0.2689$",
        caption: "左侧剖析负半空间零梯度吸收不变性与奇异谱扰动恢复；右侧依据算法 22.5 拖动归一化效用 $\\hat{u}_i$ 手柄，验证写入因子严格高于 $\\frac{1}{1+e}\\approx 0.2689$。",
        steps: [
          {
            short: "休眠 $\\mathrm{ReLU}$ 陷入 $z\\le 0$ 零梯度吸收态",
            focus: "dormancy",
            duration: 7.0,
            caption: "先看左上二维输入空间：当梯度过冲把超平面 $w^\\top x+b=0$ 推离全部样本簇，使所有样本满足 $z\\le 0$ 时，导数 $\\nabla_w \\mathrm{ReLU}(z)\\equiv \\mathbf{0}$。纯梯度下降无法将其迁出，形成吸收不动点。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.trapBias = -0.58;
              params.perturb = 0.00;
              syncDockSlider(1, 0.00, "0.00");
            }
          },
          {
            short: "自举幂次坍塌与扰动抬升奇异谱底界",
            focus: "rank",
            duration: 7.0,
            caption: "再看左下奇异值谱：由命题 22.3，自举更新按幂次 $(\\sigma_k/\\sigma_1)^{p^t}$ 压扁次要方向；注入各向同性扰动 $\\sigma_p$ 或正交正则可将谱底界抬升至 $\\sigma_{\\min}+c\\sigma_p$，同步恢复有效秩与活跃通道。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.trapBias = -0.98;
              params.perturb = 0.02;
              syncDockSlider(1, 0.02, "0.02");
            }
          },
          {
            short: "算法 $\\mathrm{22A05}$ 下界：$1-\\bar{u}_i > \\frac{1}{1+e}\\approx 0.2689$",
            focus: "upgd",
            duration: 7.4,
            caption: "转向右侧 $\\mathrm{UPGD}$ 门控曲线：因按最大效用归一化恒有 $\\hat{u}_i = \\frac{u_i}{u_{\\max}+\\epsilon} < 1$，灰色区域 $\\hat{u}_i > 1$ 不可达。故 $\\bar{u}_i = \\sigma(\\hat{u}_i) < \\frac{e}{1+e}\\approx 0.7311$，写入因子 $1-\\bar{u}_i$ 严格高于 $\\frac{1}{1+e}\\approx 0.2689$。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.dispU = -1.60;
              params.uNorm = -1.60;
              params.perturb = 0.14;
              syncDockSlider(0, -1.60, "-1.60");
              syncDockSlider(1, 0.14, "0.14");
            }
          },
          {
            short: "拖动效用 $\\hat{u}_i$ 手柄与扰动 $\\sigma_p$ 自由验算",
            focus: "free",
            duration: 7.0,
            caption: "自由验算模式：直接沿右侧曲线拖动金色 $\\hat{u}_i$ 手柄，对比负效用强再生区、零效用基准点 $0.5000$ 与上界软保护区 $\\frac{1}{1+e}\\approx 0.2689$，并调节 $\\sigma_p$ 观察死区解锁。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.trapBias = -0.96;
              sim.dispU = params.uNorm;
            }
          }
        ],
        controls: [
          {
            id: "uNorm",
            type: "slider",
            label: "归一化效用 $\\hat{u}_i$",
            min: -2.0, max: 1.0, step: 0.05, default: 0.90,
            format: v => fmtSigned(Number(v), 2)
          },
          {
            id: "perturb",
            type: "slider",
            label: "扰动强度 $\\sigma_p$",
            min: 0.00, max: 0.30, step: 0.02, default: 0.14,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "jumpNeg",
            type: "button",
            label: "负效用 $\\hat{u}=-1.5$",
            tone: "teal",
            onClick: (p, sim, h) => {
              p.uNorm = -1.50;
              if (sim) { sim.dispU = -1.50; sim.userOverride = true; }
              syncDockSlider(0, -1.50, "-1.50");
              h.rerender();
            }
          },
          {
            id: "jumpCeil",
            type: "button",
            label: "上界极限 $\\hat{u}\\to 1^-$",
            tone: "gold",
            onClick: (p, sim, h) => {
              p.uNorm = 1.00;
              if (sim) { sim.dispU = 1.00; sim.userOverride = true; }
              syncDockSlider(0, 1.00, "+1.00");
              h.rerender();
            }
          }
        ],
        sim: {
          init(params) {
            return {
              dispU: clampVal(Number(params && params.uNorm) || 0.90, -2.0, 1.0),
              trapBias: -0.96,
              stepClock: 0,
              userOverride: false
            };
          },
          step(sim, dt, params, stepInfo) {
            if (!sim) return;
            const safeDt = Math.min(0.06, Math.max(0.001, dt));
            const focus = (stepInfo && stepInfo.stepFocus) || "free";
            sim.stepClock += safeDt;

            if (!sim.userOverride) {
              if (focus === "dormancy") {
                // 超平面从穿簇活跃态平稳漂移入全死区
                const u = clampVal((sim.stepClock - 0.5) / 5.2, 0, 1);
                const ease = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
                sim.trapBias = -0.58 - 0.44 * ease;
              } else if (focus === "rank") {
                sim.trapBias = -0.98;
                const u = clampVal((sim.stepClock - 0.5) / 5.0, 0, 1);
                const ease = 1 - Math.pow(1 - u, 3);
                const tgtP = 0.02 + 0.22 * ease;
                const snapped = Math.round(tgtP * 50) / 50;
                if (Math.abs(params.perturb - snapped) >= 0.019) {
                  params.perturb = snapped;
                  syncDockSlider(1, snapped, snapped.toFixed(2));
                }
              } else if (focus === "upgd") {
                const u = clampVal((sim.stepClock - 0.5) / 5.6, 0, 1);
                const ease = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
                const tgtU = -1.60 + 2.58 * ease; // -1.60 -> +0.98
                sim.dispU = tgtU;
                const snapped = Math.round(tgtU * 20) / 20;
                if (Math.abs(params.uNorm - snapped) >= 0.045) {
                  params.uNorm = snapped;
                  syncDockSlider(0, snapped, fmtSigned(snapped, 2));
                }
              } else {
                sim.dispU += (params.uNorm - sim.dispU) * Math.min(1, safeDt * 7.0);
              }
            } else {
              sim.dispU += (params.uNorm - sim.dispU) * Math.min(1, safeDt * 9.0);
            }
          },
          onParamChange(sim, key, params) {
            if (!sim) return;
            sim.userOverride = true;
            if (key === "uNorm") sim.dispU = clampVal(Number(params.uNorm) || 0, -2.0, 1.0);
          }
        },
        render(g, progress, params, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const isThumb = !!ctx.isThumbnail;
          const sim = ctx.sim || { dispU: 0.90, trapBias: -0.96, userOverride: true };
          const stepFocus = isThumb ? "free" : (ctx.stepFocus || "free");
          const hKey = ctx.hoverKey || null;

          const uNow = isThumb ? 0.92 : clampVal(sim.dispU, -2.0, 1.0);
          const pert = isThumb ? 0.14 : clampVal(Number(params.perturb) || 0, 0, 0.30);
          const trapBias = isThumb ? -0.96 : clampVal(sim.trapBias, -1.10, -0.40);

          const isDormFocus = stepFocus === "dormancy" || hKey === "dead";
          const isRankFocus = stepFocus === "rank" || hKey === "rank";
          const isUpgdFocus = stepFocus === "upgd" || hKey === "floor";

          const topLeftOp = (stepFocus === "upgd" || stepFocus === "rank") && !hKey ? 0.56 : 1.0;
          const botLeftOp = (stepFocus === "upgd" || stepFocus === "dormancy") && !hKey ? 0.56 : 1.0;
          const rightOp   = (stepFocus === "dormancy" || stepFocus === "rank") && !hKey ? 0.56 : 1.0;

          /* ---------- 左侧开放舞台：休眠吸收不变性 + 奇异谱扰动恢复 ---------- */
          S.richText(g, {
            x: 52, y: 156, w: 460, h: 30,
            text: "休眠零梯度吸收态与奇异谱坍塌几何",
            fontSize: 18.0, weight: 800, color: P.navy
          });

          // 3A：2D 预激活半空间 w^T x + b <= 0 (x: 52..784, y: 196..462)
          const gTrap = S.el("g", { opacity: topLeftOp });
          g.appendChild(gTrap);
          const hs = evalHalfSpace(trapBias, pert);
          const isTrapped = hs.activeCount === 0;

          gTrap.appendChild(S.el("rect", {
            x: 52, y: 196, width: 732, height: 266, rx: 12,
            fill: "#F8FAFC",
            stroke: isDormFocus ? P.red : "#CBD5E1",
            "stroke-width": isDormFocus ? 1.9 : 1.25
          }));
          S.richText(gTrap, {
            x: 68, y: 204, w: 460, h: 24,
            text: "性质 A：预激活半空间 $z = w^\\top x + b \\le 0$ 吸收不变性",
            fontSize: 13.4, weight: 800, color: P.navy
          });
          mathPill(gTrap, S, {
            x: 770, y: 217, w: 184, h: 24, anchor: "end",
            text: isTrapped ? "全死区 · 梯度锁死" : `活跃样本 $${hs.activeCount}/${hs.total}$`,
            color: isTrapped ? P.red : P.teal,
            bg: isTrapped ? P.redPale : P.tealPale,
            fontSize: 11.8
          });

          // 2D 半空间绘图框 (x: 70..418, y: 236..446)
          const hx = 70, hy = 236, hw = 348, hh = 210;
          const mX = v => hx + clampVal(v, 0, 1) * hw;
          const mY = v => hy + hh - clampVal(v, 0, 1) * hh;
          gTrap.appendChild(S.el("rect", {
            x: hx, y: hy, width: hw, height: hh, rx: 9,
            fill: P.white, stroke: "#CBD5E1", "stroke-width": 1.2
          }));

          // 计算直线 wx*x + wy*y + effB = 0 在单位方框 [0,1]^2 上的交点多边形（切分死区 z<=0）
          const polyDead = [];
          const corners = [[0, 0], [1, 0], [1, 1], [0, 1]];
          const evalZ = (cx, cy) => hs.wx * cx + hs.wy * cy + hs.effB;
          for (let ci = 0; ci < 4; ci++) {
            const pA = corners[ci];
            const pB = corners[(ci + 1) % 4];
            const zA = evalZ(pA[0], pA[1]);
            const zB = evalZ(pB[0], pB[1]);
            if (zA <= 0) polyDead.push(pA);
            if ((zA <= 0 && zB > 0) || (zA > 0 && zB <= 0)) {
              const frac = zA / (zA - zB);
              polyDead.push([pA[0] + frac * (pB[0] - pA[0]), pA[1] + frac * (pB[1] - pA[1])]);
            }
          }
          if (polyDead.length >= 3) {
            const ptsStr = polyDead.map(pt => `${mX(pt[0]).toFixed(1)},${mY(pt[1]).toFixed(1)}`).join(" ");
            gTrap.appendChild(S.el("polygon", { points: ptsStr, fill: P.redPale, opacity: 0.82 }));
          }
          // 找到边界线段两端点
          const bndPts = [];
          for (let ci = 0; ci < 4; ci++) {
            const pA = corners[ci];
            const pB = corners[(ci + 1) % 4];
            const zA = evalZ(pA[0], pA[1]);
            const zB = evalZ(pB[0], pB[1]);
            if ((zA <= 0 && zB > 0) || (zA > 0 && zB <= 0)) {
              const frac = zA / (zA - zB);
              bndPts.push([pA[0] + frac * (pB[0] - pA[0]), pA[1] + frac * (pB[1] - pA[1])]);
            }
          }
          if (bndPts.length === 2) {
            const x1 = mX(bndPts[0][0]), y1 = mY(bndPts[0][1]);
            const x2 = mX(bndPts[1][0]), y2 = mY(bndPts[1][1]);
            gTrap.appendChild(S.el("line", {
              x1, y1, x2, y2, stroke: P.red, "stroke-width": 2.4, "stroke-dasharray": "6 4"
            }));
            // 法向量 w 箭头指向活跃区 z > 0
            const mxB = (x1 + x2) / 2, myB = (y1 + y2) / 2;
            const nxE = clampVal(mxB + hs.wx * 34, hx + 12, hx + hw - 12);
            const nyE = clampVal(myB - hs.wy * 34, hy + 12, hy + hh - 12);
            S.arrow(gTrap, { x1: mxB, y1: myB, x2: nxE, y2: nyE, color: P.teal, width: 2.2, marker: "arr-teal" });
          }

          // 区域标注
          S.mathLabel(gTrap, { x: hx + 64, y: hy + hh - 20, tex: "z \\le 0\\;(\\text{死区})", size: 11.6, color: P.red, w: 112, h: 20 });
          S.mathLabel(gTrap, { x: hx + hw - 66, y: hy + 20, tex: "z > 0\\;(\\text{活跃})", size: 11.6, color: P.teal, w: 112, h: 20 });

          // 绘制 12 个数据样本点
          hs.pts.forEach(pt => {
            gTrap.appendChild(S.el("circle", {
              cx: mX(pt.x), cy: mY(pt.y), r: 5.2,
              fill: pt.active ? P.teal : "#94A3B8",
              stroke: pt.active ? P.white : P.red,
              "stroke-width": pt.active ? 1.6 : 1.5
            }));
          });

          // 右半边：实时梯度读数 + 三行证明要点 (x: 434..768, y: 236..446)
          gTrap.appendChild(S.el("rect", {
            x: 434, y: 236, width: 334, height: 64, rx: 9,
            fill: isTrapped ? P.redPale : P.tealPale,
            stroke: isTrapped ? P.red : P.teal, "stroke-opacity": 0.55, "stroke-width": 1.3
          }));
          S.tex(gTrap, {
            x: 442, y: 242, w: 318, h: 26,
            tex: `\\|\\nabla_w \\mathcal{L}\\|_2 = ${hs.gradNorm.toFixed(3)}`,
            fontSize: 15.2, color: isTrapped ? P.red : P.teal, align: "center"
          });
          S.richText(gTrap, {
            x: 444, y: 273, w: 314, h: 22,
            text: isTrapped
              ? "纯梯度步恒停在死区（吸收不动点）"
              : `扰动 $\\sigma_p=${pert.toFixed(2)}$ 将边界推回样本簇，梯度复活`,
            fontSize: 11.8, weight: 700, color: P.slate, align: "center"
          });

          const trapBullets = [
            "1. 若对全批样本有 $w^\\top x + b \\le 0$，则 $\\mathrm{ReLU}'(z) \\equiv 0$。",
            "2. 由链式法则 $\\partial\\mathcal{L}/\\partial w = 0$，纯梯度更新永久锁死。",
            "3. 须借扰动 $\\sigma_p$、$\\mathrm{CBP}$ 重抽入权或 $\\mathrm{CReLU}$ 打破吸收态。"
          ];
          trapBullets.forEach((line, li) => {
            S.richText(gTrap, {
              x: 436, y: 310 + li * 45, w: 332, h: 42,
              text: line, fontSize: 12.5, weight: 600, color: P.slate, lineHeight: 1.42
            });
          });

          // 3B：奇异值谱坍塌与扰动恢复曲线 (x: 52..784, y: 476..752)
          const gRank = S.el("g", { opacity: botLeftOp });
          g.appendChild(gRank);
          gRank.appendChild(S.el("rect", {
            x: 52, y: 476, width: 732, height: 276, rx: 12,
            fill: P.white,
            stroke: isRankFocus ? P.teal : "#CBD5E1",
            "stroke-width": isRankFocus ? 1.9 : 1.25
          }));

          const sgdSpec = [], regSpec = [];
          for (let i = 1; i <= 8; i++) {
            const vSgd = Math.exp(-1.18 * (i - 1));
            const vReg = Math.min(1.0, Math.exp(-0.70 * (i - 1)) + pert * 1.45);
            sgdSpec.push([i, vSgd]);
            regSpec.push([i, vReg]);
          }
          const srSgd = computeSrankDelta(sgdSpec.map(x => x[1]), 0.05);
          const srReg = computeSrankDelta(regSpec.map(x => x[1]), 0.05);

          S.richText(gRank, {
            x: 68, y: 484, w: 460, h: 24,
            text: "性质 B：自举幂次谱坍塌与扰动谱底界抬升",
            fontSize: 13.4, weight: 800, color: P.navy
          });
          mathPill(gRank, S, {
            x: 770, y: 497, w: 226, h: 24, anchor: "end",
            tex: `\\mathrm{srank}_{0.05}:\\; ${srSgd} \\to ${srReg}`,
            color: P.teal, bg: P.tealPale, fontSize: 12.0
          });

          const rpx = 112, rpy = 520, rpw = 638, rph = 148;
          const sxI = idx => rpx + ((idx - 1) / 7) * rpw;
          const syS = v => rpy + rph - (clampVal(v, 0, 1.1) / 1.1) * rph;

          [0, 0.5, 1.0].forEach(lv => {
            const yy = syS(lv);
            gRank.appendChild(S.el("line", {
              x1: rpx, y1: yy, x2: rpx + rpw, y2: yy,
              stroke: lv === 0 ? P.slate : "#E2E8F0", "stroke-width": lv === 0 ? 1.5 : 1
            }));
            gRank.appendChild(S.el("text", {
              x: rpx - 10, y: yy + 4, fill: P.subtle, "font-size": 11.4, "text-anchor": "end"
            }, lv.toFixed(1)));
          });
          for (let i = 1; i <= 8; i++) {
            const xx = sxI(i);
            gRank.appendChild(S.el("line", { x1: xx, y1: rpy, x2: xx, y2: rpy + rph, stroke: "#F1F5F9", "stroke-width": 1 }));
            S.mathLabel(gRank, { x: xx, y: rpy + rph + 15, tex: `\\sigma_${i}`, size: 11.8, color: P.subtle, w: 34, h: 18 });
          }
          gRank.appendChild(S.el("line", { x1: rpx, y1: rpy, x2: rpx, y2: rpy + rph, stroke: P.slate, "stroke-width": 1.5 }));

          const mkP = arr => arr.map((pt, i) => `${i === 0 ? "M" : "L"} ${sxI(pt[0]).toFixed(1)} ${syS(pt[1]).toFixed(1)}`).join(" ");
          // 填充扰动恢复谱增益带
          const gainD = [
            mkP(regSpec),
            ...sgdSpec.slice().reverse().map(pt => `L ${sxI(pt[0]).toFixed(1)} ${syS(pt[1]).toFixed(1)}`),
            "Z"
          ].join(" ");
          gRank.appendChild(S.el("path", { d: gainD, fill: P.tealLight, "fill-opacity": 0.18 }));
          gRank.appendChild(S.el("path", { d: mkP(sgdSpec), fill: "none", stroke: P.red, "stroke-width": 2.8, "stroke-dasharray": "6 4" }));
          gRank.appendChild(S.el("path", { d: mkP(regSpec), fill: "none", stroke: P.teal, "stroke-width": 3.2 }));

          sgdSpec.forEach(pt => gRank.appendChild(S.el("circle", { cx: sxI(pt[0]), cy: syS(pt[1]), r: 3.8, fill: P.red })));
          regSpec.forEach(pt => gRank.appendChild(S.el("circle", { cx: sxI(pt[0]), cy: syS(pt[1]), r: 4.2, fill: P.teal, stroke: P.white, "stroke-width": 1.2 })));

          // 右上图例
          gRank.appendChild(S.el("line", { x1: 500, y1: 534, x2: 526, y2: 534, stroke: P.red, "stroke-width": 2.6, "stroke-dasharray": "5 3" }));
          S.richText(gRank, { x: 532, y: 524, w: 210, h: 20, text: "纯梯度/自举坍塌（$\\mathrm{srank}=2$）", fontSize: 11.8, weight: 700, color: P.red });
          gRank.appendChild(S.el("line", { x1: 500, y1: 556, x2: 526, y2: 556, stroke: P.teal, "stroke-width": 3.0 }));
          S.richText(gRank, { x: 532, y: 546, w: 210, h: 20, text: `扰动恢复（$\\sigma_p=${pert.toFixed(2)}$）`, fontSize: 11.8, weight: 700, color: P.teal });

          // 底部谱底界公式条
          S.tex(gRank, {
            x: 68, y: 702, w: 700, h: 36,
            tex: `\\sigma_k(\\Phi + \\xi) \\ge \\sigma_{\\min} + c\\,\\sigma_p \\qquad \\Longrightarrow \\qquad \\Delta\\mathrm{srank}_{0.05} = +${Math.max(0, srReg - srSgd)}`,
            fontSize: 13.8, color: P.teal, align: "center",
            bg: P.tealPale, border: P.teal, rx: 8
          });

          /* ---------- 中间轻量分隔线 ---------- */
          g.appendChild(S.el("line", {
            x1: 802, y1: 160, x2: 802, y2: 752, stroke: "#E2E8F0", "stroke-width": 1.2
          }));

          /* ---------- 右侧开放舞台：算法 22.5 (22A05) UPGD 门控下界精确可视化 ---------- */
          const gRight = S.el("g", { opacity: rightOp });
          g.appendChild(gRight);

          S.richText(gRight, {
            x: 820, y: 156, w: 460, h: 30,
            text: "算法 $\\mathrm{22A05}$：$\\mathrm{UPGD}$ 写入因子严格正下界",
            fontSize: 18.0, weight: 800, color: P.navy
          });
          mathPill(gRight, S, {
            x: 1548, y: 171, w: 214, h: 28, anchor: "end",
            tex: "\\text{下界 } \\frac{1}{1+e} \\approx 0.2689",
            color: P.gold, bg: P.goldPale, fontSize: 12.2
          });

          // 上部：精确写入因子曲线 + 可拖动 û 手柄 (x: 820..1548, y: 196..538)
          gRight.appendChild(S.el("rect", {
            x: 820, y: 196, width: 728, height: 342, rx: 12,
            fill: P.white,
            stroke: isUpgdFocus ? P.gold : "#CBD5E1",
            "stroke-width": isUpgdFocus ? 2.0 : 1.3
          }));
          S.richText(gRight, {
            x: 836, y: 204, w: 500, h: 24,
            text: "写入因子 $1 - \\bar{u}_i = 1 - \\sigma(\\hat{u}_i)$（沿曲线拖动金色手柄）",
            fontSize: 13.4, weight: 800, color: P.navy
          });

          const upx = 890, upy = 240, upw = 626, uph = 244;
          const uMin = -2.0, uMaxPlot = 1.35;
          const sxU = uv => upx + ((clampVal(uv, uMin, uMaxPlot) - uMin) / (uMaxPlot - uMin)) * upw;
          const syG = gv => upy + uph - clampVal(gv, 0, 1.0) * uph;

          const xZero = sxU(0);
          const xOne  = sxU(1.0);
          const yFloor = syG(UPGD_EXACT_FLOOR);
          const yHalf  = syG(0.5);

          // 三区域底色：负效用强再生（青）、正效用软保护（蓝）、不可达区 û>1（灰）
          gRight.appendChild(S.el("rect", { x: upx, y: upy, width: xZero - upx, height: uph, fill: P.tealPale, opacity: 0.45 }));
          gRight.appendChild(S.el("rect", { x: xZero, y: upy, width: xOne - xZero, height: uph, fill: P.pale, opacity: 0.48 }));
          gRight.appendChild(S.el("rect", { x: xOne, y: upy, width: upx + upw - xOne, height: uph, fill: "#E2E8F0", opacity: 0.65 }));

          // 底部红色不可冻结禁区 [0, 1/(1+e)]
          gRight.appendChild(S.el("rect", {
            x: upx, y: yFloor, width: xOne - upx, height: upy + uph - yFloor,
            fill: P.redPale, opacity: 0.78
          }));

          // 区域顶部简标
          S.richText(gRight, { x: upx + 6, y: upy + 6, w: xZero - upx - 12, h: 20, text: "负效用强再生区（$\\hat{u}_i < 0$）", fontSize: 11.4, weight: 700, color: P.teal, align: "center" });
          S.richText(gRight, { x: xZero + 4, y: upy + 6, w: xOne - xZero - 8, h: 20, text: "正效用软保护区", fontSize: 11.4, weight: 700, color: P.brand, align: "center" });
          S.richText(gRight, { x: xOne + 2, y: upy + 5, w: upx + upw - xOne - 4, h: 18, text: "不可达区", fontSize: 10.8, weight: 700, color: P.muted, align: "center" });
          S.tex(gRight, { x: xOne + 2, y: upy + 23, w: upx + upw - xOne - 4, h: 18, tex: "\\hat{u}_i > 1", fontSize: 11.0, color: P.muted, align: "center" });

          // 网格与刻度
          [0, 0.25, 0.50, 0.75, 1.00].forEach(lv => {
            const yy = syG(lv);
            gRight.appendChild(S.el("line", {
              x1: upx, y1: yy, x2: upx + upw, y2: yy,
              stroke: lv === 0 ? P.slate : "#CBD5E1", "stroke-width": lv === 0 ? 1.5 : 0.8, opacity: lv === 0 ? 1 : 0.55
            }));
            gRight.appendChild(S.el("text", {
              x: upx - 10, y: yy + 4, fill: P.subtle, "font-size": 11.4, "text-anchor": "end"
            }, lv.toFixed(2)));
          });
          [-2.0, -1.0, 0.0, 1.0].forEach(lv => {
            const xx = sxU(lv);
            gRight.appendChild(S.el("line", {
              x1: xx, y1: upy, x2: xx, y2: upy + uph,
              stroke: lv === 1.0 ? P.red : "#CBD5E1",
              "stroke-width": lv === 1.0 ? 2.0 : 1.0,
              "stroke-dasharray": lv === 1.0 ? "6 4" : "3 3"
            }));
            S.mathLabel(gRight, {
              x: xx, y: upy + uph + 15,
              tex: lv === 1.0 ? "1.0\\;(\\text{上界})" : lv.toFixed(1),
              size: 11.5, color: lv === 1.0 ? P.red : P.subtle, w: 72, h: 18
            });
          });
          gRight.appendChild(S.el("line", { x1: upx, y1: upy, x2: upx, y2: upy + uph, stroke: P.slate, "stroke-width": 1.5 }));

          S.richText(gRight, {
            x: upx + upw / 2 - 140, y: 512, w: 280, h: 20,
            text: "归一化效用 $\\hat{u}_i = u_i / (u_{\\max} + \\epsilon) < 1$",
            fontSize: 12.2, weight: 700, color: P.slate, align: "center"
          });

          // 水平参考线：0.5000 与精确下界 1/(1+e) ≈ 0.26894
          gRight.appendChild(S.el("line", {
            x1: upx, y1: yHalf, x2: xOne, y2: yHalf,
            stroke: P.muted, "stroke-width": 1.3, "stroke-dasharray": "5 4"
          }));
          S.mathLabel(gRight, {
            x: xZero + 8, y: yHalf - 11, tex: "\\text{零效用 } 0.5000",
            size: 11.2, color: P.muted, anchor: "start", w: 108, h: 18
          });
          gRight.appendChild(S.el("line", {
            x1: upx, y1: yFloor, x2: upx + upw, y2: yFloor,
            stroke: P.red, "stroke-width": 2.2, "stroke-dasharray": "7 4"
          }));
          S.richText(gRight, {
            x: upx + 12, y: yFloor + 16, w: xOne - upx - 24, h: 24,
            text: "不可冻结带：严格下界 $1 - \\sigma(1) = \\frac{1}{1+e} \\approx 0.26894 > 0.2689$",
            fontSize: 11.8, weight: 800, color: P.red, align: "center"
          });

          // 绘制可行域曲线 [-2.0, 1.0]（实线）与不可达延续段 (1.0, 1.35]（灰虚线）
          const feasPts = [], forbPts = [];
          for (let i = 0; i <= 60; i++) {
            const uv = uMin + (1.0 - uMin) * (i / 60);
            feasPts.push([sxU(uv), syG(upgdGate(uv))]);
          }
          for (let i = 0; i <= 16; i++) {
            const uv = 1.0 + (uMaxPlot - 1.0) * (i / 16);
            forbPts.push([sxU(uv), syG(upgdGate(uv))]);
          }
          const toPath = pts => pts.map((pt, i) => `${i === 0 ? "M" : "L"} ${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`).join(" ");
          gRight.appendChild(S.el("path", { d: toPath(forbPts), fill: "none", stroke: "#94A3B8", "stroke-width": 2.0, "stroke-dasharray": "4 4" }));
          gRight.appendChild(S.el("path", { d: toPath(feasPts), fill: "none", stroke: P.brand, "stroke-width": 3.4, "stroke-linecap": "round" }));

          // 边界点 (1, 1/(1+e)) 空心圆圈（强调严格大于，因 ε > 0）
          gRight.appendChild(S.el("circle", {
            cx: xOne, cy: yFloor, r: 5.5, fill: P.white, stroke: P.red, "stroke-width": 2.4
          }));

          // 当前效用 û 可拖动手柄与安全浮动读数卡
          const curGate = upgdGate(uNow);
          const curSig  = sigmoid(uNow);
          const curMargin = curGate - UPGD_EXACT_FLOOR;
          const ux = sxU(uNow);
          const uy = syG(curGate);

          gRight.appendChild(S.el("line", {
            x1: ux, y1: upy + uph, x2: ux, y2: uy,
            stroke: P.gold, "stroke-width": 1.6, "stroke-dasharray": "4 3"
          }));

          const fbW = 198, fbH = 70;
          const fbX = uNow >= -0.20 ? (xOne - fbW - 10) : (upx + 14);
          const fbY = uNow >= -0.20 ? (upy + 28) : (yFloor - fbH - 12);
          gRight.appendChild(S.el("rect", {
            x: fbX, y: fbY, width: fbW, height: fbH, rx: 9,
            fill: "rgba(255,255,255,0.96)", stroke: P.gold, "stroke-width": 1.5,
            filter: "url(#rlm-shadow)"
          }));
          S.tex(gRight, {
            x: fbX + 6, y: fbY + 4, w: fbW - 12, h: 20,
            tex: `\\hat{u}_i = ${fmtSigned(uNow, 2)},\\; \\bar{u}_i = ${curSig.toFixed(4)}`,
            fontSize: 11.6, color: P.navy, align: "center"
          });
          S.tex(gRight, {
            x: fbX + 6, y: fbY + 25, w: fbW - 12, h: 22,
            tex: `1 - \\bar{u}_i = ${curGate.toFixed(4)}`,
            fontSize: 12.8, color: P.brand, align: "center"
          });
          S.tex(gRight, {
            x: fbX + 6, y: fbY + 47, w: fbW - 12, h: 19,
            tex: `\\text{余量 } +${Math.max(0, curMargin).toFixed(4)}`,
            fontSize: 11.2, color: P.teal, align: "center"
          });

          S.draggable(gRight, {
            id: "ch22-b3-util",
            x: ux, y: uy, r: 12,
            color: P.gold,
            pulse: !isThumb && (stepFocus === "free" || stepFocus === "upgd"),
            ctx,
            onDrag(svgX) {
              const frac = clampVal((svgX - upx) / (xOne - upx), 0, 1);
              const rawU = uMin + frac * (1.0 - uMin);
              const snapped = Math.round(rawU * 20) / 20;
              params.uNorm = snapped;
              if (sim) {
                sim.dispU = snapped;
                sim.userOverride = true;
              }
              syncDockSlider(0, snapped, fmtSigned(snapped, 2));
            }
          });

          // 下部：算法 22.5 (22A05) 三行精确推导与推论双卡 (x: 820..1548, y: 552..752)
          gRight.appendChild(S.el("rect", {
            x: 820, y: 552, width: 728, height: 200, rx: 12,
            fill: "#F8FAFC", stroke: "#CBD5E1", "stroke-width": 1.25
          }));
          gRight.appendChild(S.el("rect", {
            x: 834, y: 564, width: 700, height: 84, rx: 10,
            fill: P.goldPale, stroke: P.gold, "stroke-opacity": 0.45, "stroke-width": 1.3
          }));
          S.tex(gRight, {
            x: 842, y: 570, w: 684, h: 34,
            tex: `u_{i,t} \\le u_{\\max,t},\\; \\epsilon > 0 \\;\\Longrightarrow\\; \\hat{u}_{i,t} = \\frac{u_{i,t}}{u_{\\max,t}+\\epsilon} < 1 \\;\\Longrightarrow\\; \\bar{u}_{i,t} < \\sigma(1) = \\frac{e}{1+e} \\approx ${UPGD_SIG_ONE.toFixed(4)}`,
            fontSize: 13.0, color: P.navy, align: "center"
          });
          S.tex(gRight, {
            x: 842, y: 608, w: 684, h: 34,
            tex: `\\therefore\\quad 1 - \\bar{u}_{i,t} \\;>\\; 1 - \\sigma(1) \\;=\\; \\frac{1}{1+e} \\;\\approx\\; 0.26894 \\;>\\; 0.2689`,
            fontSize: 14.6, color: P.red, align: "center"
          });

          const corCards = [
            {
              x: 834, col: P.teal, bg: P.tealPale,
              title: "推论 1 · 永不彻底冻结可塑性",
              desc: "即使全层最高效用权重仍保留 $>26.89\\%$ 写入通道（且衰减项 $\\lambda w_i$ 持续生效），避免参数死锁。"
            },
            {
              x: 1190, col: P.brand, bg: P.pale,
              title: "推论 2 · 软保护的适用边界",
              desc: "零效用处门控为 $0.50$，负效用处趋近 $1$；硬性零遗忘场景须叠加结构隔离或快慢双网。"
            }
          ];
          corCards.forEach(cc => {
            gRight.appendChild(S.el("rect", {
              x: cc.x, y: 658, width: 344, height: 82, rx: 9,
              fill: cc.bg, stroke: cc.col, "stroke-opacity": 0.40, "stroke-width": 1.2
            }));
            S.richText(gRight, {
              x: cc.x + 12, y: 665, w: 320, h: 22,
              text: cc.title, fontSize: 12.8, weight: 800, color: cc.col
            });
            S.richText(gRight, {
              x: cc.x + 12, y: 689, w: 320, h: 46,
              text: cc.desc, fontSize: 11.8, weight: 600, color: P.slate, lineHeight: 1.42
            });
          });

          /* ---------- 底部联动 KaTeX 公式条 (y: 772..832) ---------- */
          S.linkedEq(g, {
            x: 52, y: 772, w: 1496, h: 60, fontSize: 15.6, ctx,
            tokens: [
              { tex: "z_i \\le 0 \\Rightarrow \\nabla_{w_i}\\mathrm{ReLU}(z_i) = \\mathbf{0}", key: "dead", color: P.red, bg: P.redPale, w: 286 },
              { text: "·", w: 26 },
              { tex: "\\sigma_k(\\Phi+\\xi) \\ge \\sigma_{\\min} + c\\sigma_p", key: "rank", color: P.teal, bg: P.tealPale, w: 238 },
              { text: "·", w: 26 },
              { tex: "1 - \\bar{u}_i > 1 - \\sigma(1) = \\frac{1}{1+e} \\approx 0.2689", key: "floor", color: P.gold, bg: P.goldPale, w: 316 }
            ]
          });
        }
      },

      /* ====================================================================
         节拍 4（自测）：第 22 章随堂数学自测（完整离线 KaTeX 排版）
         ==================================================================== */
      {
        tag: "自测",
        shortTitle: "随堂数学自测",
        title: "第 22 章随堂数学自测：退化解剖、$\\mathrm{CBP}$ 与 $\\mathrm{22A05}$ 下界",
        core: "检验对三大退化症状、$\\mathrm{CBP}$ 出权清零原理与 $\\mathrm{UPGD}$ 下界 $\\frac{1}{1+e}$ 的掌握",
        caption: "请完成本组 $3$ 道随堂自测题（含算法 22.5 精确下界数值题），巩固本章可塑性维持与抗遗忘核心机理。",
        duration: 4,
        render(g, progress, params, S) {
          const P = S.P;
          const cols = [
            {
              x: 56, title: "一、可塑性丧失三大解剖症状", accent: P.brand, bg: P.pale,
              lines: [
                "休眠单元比例：$\\rho_{\\mathrm{dorm}}(\\vartheta) = \\frac{1}{d}\\sum_{i=1}^d \\mathbb{I}(\\rho_i^{\\mathrm{act}} \\le \\vartheta)$ 持续攀升",
                "有效秩坍塌：$\\mathrm{srank}_\\delta(\\Phi_t) = \\min\\{k : \\sum_{i\\le k}\\sigma_i \\ge (1-\\delta)\\sum\\sigma_i\\}$ 骤降",
                "权重范数膨胀：尺度不变层有效角步长按 $\\Delta\\theta_t \\propto \\alpha / \\|w_t\\|_2^2$ 萎缩"
              ]
            },
            {
              x: 558, title: "二、四大保塑与抗遗忘策略", accent: P.teal, bg: P.tealPale,
              lines: [
                "$\\mathrm{Shrink\\&Perturb}$：$\\boldsymbol{\\theta} \\leftarrow \\lambda\\boldsymbol{\\theta} + \\sigma\\boldsymbol{\\xi}$，拉回先验但易损旧知",
                "$\\mathrm{CBP}$ 效用再生：定向重抽低效成熟单元入权并置 $w_i^{\\mathrm{out}} \\leftarrow 0$，零输出冲击",
                "$\\mathrm{LayerNorm+UPGD}$：稳住预激活几何并以 $(1-\\bar{u}_i)(g_i+\\xi_i)$ 兼顾保塑与抗遗忘"
              ]
            },
            {
              x: 1060, title: "三、几何机理与 $\\mathrm{22A05}$ 下界", accent: P.gold, bg: P.goldPale,
              lines: [
                "休眠吸收态：若全批满足 $w_i^\\top x + b_i \\le 0$，则纯梯度步下 $\\nabla_{w_i}\\mathcal{L} \\equiv \\mathbf{0}$",
                "谱底界恢复：各向同性扰动与正交正则抬升尾部奇异值，阻断自举秩坍塌",
                "算法 $\\mathrm{22A05}$ 下界：$\\hat{u}_i < 1 \\Rightarrow 1 - \\sigma(\\hat{u}_i) > \\frac{1}{1+e} \\approx 0.2689$"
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
              text: c.title, fontSize: 18.6, weight: 800, color: P.navy
            });
            c.lines.forEach((ln, li) => {
              S.richText(g, {
                x: c.x + 24, y: 254 + li * 80, w: 436, h: 68,
                text: ln, fontSize: 15.2, weight: 600, color: P.ink, lineHeight: 1.48
              });
            });
          });
        },
        questions: [
          {
            type: "choice",
            prompt: "1. 在无重置持续任务切换流中，标准深度网络丧失可塑性的三大典型内在解剖症状是哪一项？",
            options: [
              "权重范数持续膨胀、休眠 $\\mathrm{ReLU}$ 神经元比例攀升，以及隐层特征有效秩 $\\mathrm{srank}_\\delta(\\Phi_t)$ 坍塌",
              "学习率自动上升、所有隐层奇异值保持相等，以及权重范数收敛至零",
              "训练样本总量不足、批量过小，以及策略动作空间被离散化",
              "仅出现旧任务遗忘，而新任务一阶梯度响应与特征有效秩恒定不变"
            ],
            answer: 0,
            explain: "持续视觉与深度强化学习实证表明，深度网络老化沿四环因果链同步演进：休眠比例 $\\rho_{\\mathrm{dorm}}$ 攀升削减活跃通道，特征有效秩 $\\mathrm{srank}_\\delta(\\Phi_t)$ 向主奇异方向坍塌，权重范数 $\\|W_\\ell\\|_F$ 膨胀使尺度不变层的球面有效步长按 $\\alpha / \\|W_\\ell\\|_2^2$ 萎缩。"
          },
          {
            type: "choice",
            prompt: "2. 在持续反向传播（$\\mathrm{CBP}$，算法 22.3）中，重抽低效用成熟隐藏单元的输入权重 $w_i^{\\mathrm{in}}$ 时，为何必须同步将其输出权重严格清零 $w_{ik}^{\\mathrm{out}} \\leftarrow 0$？",
            options: [
              "为了令该单元在后续所有训练步中永久保持零梯度而不再参与学习",
              "替换瞬间网络输出变化量恰为 $-w_i^{\\mathrm{out}} f_i(x) \\approx 0$，避免新随机入权向当前策略注入噪声，同时让出权在下一步即获非零梯度以重启通道",
              "为了把全网所有存活活跃单元的权重范数 $\\|W_\\ell\\|_F$ 瞬间减半",
              "为了把离散索引替换转化为可对替换率 $\\rho$ 求解析元梯度的平滑算子"
            ],
            answer: 1,
            explain: "设原层线性读出为 $\\hat{y}(x) = \\sum_j w_j^{\\mathrm{out}} f_j(x)$。被替换单元原本接近休眠，重抽入权并置 $w_i^{\\mathrm{out}} \\leftarrow 0$ 可保证替换瞬间近似零函数扰动；随后新入权给出非零激活 $f_i(x) > 0$，使 $w_i^{\\mathrm{out}}$ 首步即恢复非零梯度，次步起入权随之恢复更新。"
          },
          {
            type: "number",
            prompt: "3. 根据算法 22.5（$\\mathrm{UPGD}$，即 $\\mathrm{22A05}$），按最大效用归一化恒有 $\\hat{u}_i = \\frac{u_i}{u_{\\max}+\\epsilon} < 1$，经 $\\bar{u}_i = \\sigma(\\hat{u}_i) = \\frac{1}{1+e^{-\\hat{u}_i}}$ 映射后的写入因子为 $1 - \\bar{u}_i$。请计算其严格正下界 $1 - \\sigma(1) = \\frac{1}{1+e}$ 的四位小数近似值（如 $0.2689$）。",
            answer: 1 / (1 + Math.E),
            tol: 0.002,
            explain: "因 $u_i \\le u_{\\max}$ 且 $\\epsilon > 0$，必有 $\\hat{u}_i < 1$，又 $\\sigma(\\cdot)$ 严格递增，故 $\\bar{u}_i < \\sigma(1) = \\frac{e}{1+e} \\approx 0.7311$，从而写入因子 $1 - \\bar{u}_i > \\frac{1}{1+e} \\approx 0.26894 > 0.2689$。因此 $\\mathrm{UPGD}$ 对高贡献权重提供的是软保护而非完全冻结，天然保留残余可塑性。"
          }
        ]
      }
    ]
  });
})();
