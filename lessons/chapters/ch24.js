/* ==========================================================================
   第 24 章：整体智能体架构与分层记忆 (v2.1 分步引导与离线 KaTeX 版)
   4 节拍交互式矢量动画 · 严格对齐 Slides v2.1 Academic Blue 视觉语言
   统一数学记号：OaK / FC-STOMP 闭环、四层可逆记忆 (Z_t, B_t, K_t, θ)、
   六源保真度门控 w_k^*、Ashby 必要多样性律精确条件式 (24T12) 与双时间尺度稳定
   ========================================================================== */
(function () {
  "use strict";

  /* ---------- 通用数值与 UI 同步辅助函数 ---------- */
  function clampVal(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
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

  /* 确定性 LCG 伪随机流 */
  function lcgNext(state) {
    state.seed = (state.seed * 1664525 + 1013904223) >>> 0;
    return state.seed / 4294967296;
  }

  /* ========================================================================
     核心数学引擎 1：节拍 1 OaK / FC-STOMP 协同演化与消融动力学
     4 个连续非平稳任务域（t = 0, 25, 50, 75 切换），精确模拟三种配置：
     - full:   完整闭环（特征有效秩维持 + 选项抽象深度扩展 + 正迁移积累）
     - no_fc:  关闭新特征发现（跨任务有效秩坍缩，新域特征分辨受阻而能力停滞）
     - no_opt: 关闭选项抽象（规划退化为单步原始动作，换域恢复缓慢且深度受限）
     ======================================================================== */
  const B1_MAX_T = 100;
  const B1_SHIFTS = [25, 50, 75];
  const B1_REGIME_NAMES = ["域 I · 基准巡航", "域 II · 路线变迁", "域 III · 组合目标", "域 IV · 复合扰动"];

  const B1_QUADS = [
    {
      id: 0,
      key: "fc",
      code: "FC",
      name: "特征构造",
      symTex: "\\boldsymbol{\\phi}_{\\boldsymbol{\\psi}}(Z_t)",
      eqTex: "Z_{t+1} = u_{\\boldsymbol{\\psi}_t}(Z_t, A_t, Y_{t+1}),\\quad \\mathrm{srank}_\\delta(\\Phi_t) \\uparrow",
      role: "从非平稳经验流中持续生成并筛选高贡献表征特征，防止表征有效秩坍缩。",
      coupling: "表示漂移链：特征更新须同步校准下游读出，否则引发一阶漂移 $\\mathbf{w}^\\top J_{\\boldsymbol{\\phi}}\\Delta\\boldsymbol{\\psi}$。",
      ablationImpact: {
        full: "正常运转：每次环境换域自动发现新判别特征，维持高表征有效秩。",
        no_fc: "当前已关闭：表征冻结在初始旧域，新域状态混叠导致有效秩持续坍缩。",
        no_opt: "特征仍在线更新，但缺乏高层选项抽象将其封装为跨步技能。"
      }
    },
    {
      id: 1,
      key: "st",
      code: "ST",
      name: "子任务与 GVF",
      symTex: "\\langle C_i, \\Gamma_i, \\pi_i \\rangle",
      eqTex: "\\delta_{q,t} = C_{q,t+1} + \\Gamma_{q,t+1}\\hat{v}_q(Z_{t+1}) - \\hat{v}_q(Z_t)",
      role: "将高价值特征的达成事件转化为可检验子任务与通用价值函数预测。",
      coupling: "经验反馈环：离策略预测依赖实际轨迹覆盖，须与行动策略协同采样。",
      ablationImpact: {
        full: "正常运转：新特征源源不断催生高价值预测子任务，为选项学习提供目标。",
        no_fc: "上游特征枯竭：缺少新特征候选，子任务池停留在旧域而预测残差攀升。",
        no_opt: "预测头仍可估测信号，但无法转化为多步时间抽象控制子策略。"
      }
    },
    {
      id: 2,
      key: "opt",
      code: "O",
      name: "选项抽象",
      symTex: "o = (\\mathcal{I}_o, \\pi_o, \\beta_o)",
      eqTex: "A_t \\sim \\pi_o(\\cdot \\mid Z_t),\\quad \\text{依 } \\beta_o(Z_{t+1}) \\text{ 交回控制权}",
      role: "针对高价值子任务习得跨步时间抽象策略与终止函数，压缩长程规划树深。",
      coupling: "时间抽象增益：跨步宏动作把多步探索折叠为单次高层决策，加速换域适应。",
      ablationImpact: {
        full: "正常运转：跨任务沉淀可复用选项库，面对新复合任务迅速拼装求解。",
        no_fc: "特征分辨不足导致选项启动集 $\\mathcal{I}_o$ 与终止边界 $\\beta_o$ 模糊错配。",
        no_opt: "当前已关闭：系统退化为单步原始动作，规划深度锁死在 $H_{\\mathrm{plan}}=1.0$ 步。"
      }
    },
    {
      id: 3,
      key: "mp",
      code: "M&P",
      name: "模型与规划",
      symTex: "\\hat{m}_o = (\\hat{r}_o, \\hat{\\ell}_o, \\hat{P}_o)",
      eqTex: "\\hat{Q}(Z, o) \\leftarrow \\hat{r}_o + \\sum_{z'} \\hat{P}_o(z' \\mid Z)\\hat{V}(z')\\quad (C_{\\mathrm{plan}} \\le C_{\\mathrm{step}})",
      role: "在线拟合跨步选项后果模型，在单步剩余预算内执行后台规划并反哺新经验流。",
      coupling: "算力与读写屏障：先读旧参快照算误差，跨屏障后统一更新并按模型误差调降规划步数。",
      ablationImpact: {
        full: "正常运转：借助跨步选项模型进行多步前瞻规划，产生更高质量轨迹喂回特征构造。",
        no_fc: "模型建立在欠分辨旧表征上，跨域预测偏差放大并拖慢价值更新。",
        no_opt: "被迫在单步原始空间滚动搜索，受限于单步算力 $C_{\\mathrm{step}}$ 难以跨越长程瓶颈。"
      }
    }
  ];

  function computeBeat1Series(driftAmp) {
    const dAmp = clampVal(driftAmp || 0.6, 0.2, 1.0);
    const fullCap = [], noFcCap = [], noOptCap = [];
    const fullRank = [], noFcRank = [], noOptRank = [];
    const fullDepth = [], noFcDepth = [], noOptDepth = [];

    let cFull = 0.22, cNoFc = 0.22, cNoOpt = 0.22;
    let rFull = 0.78, rNoFc = 0.78, rNoOpt = 0.78;
    let hFull = 2.0, hNoFc = 2.0, hNoOpt = 1.0;

    for (let t = 0; t <= B1_MAX_T; t++) {
      const regime = t < 25 ? 0 : t < 50 ? 1 : t < 75 ? 2 : 3;
      const isShift = t === 25 || t === 50 || t === 75;
      if (isShift) {
        // 换域瞬态跌落：完整闭环因特征与选项迁移抗冲击更强，消融组跌落更深
        cFull = Math.max(0.18, cFull - 0.12 * dAmp);
        cNoFc = Math.max(0.14, cNoFc - 0.20 * dAmp);
        cNoOpt = Math.max(0.16, cNoOpt - 0.18 * dAmp);
        rFull = Math.max(0.62, rFull - 0.08 * dAmp);
        rNoFc = Math.max(0.20, rNoFc - 0.16 * dAmp);
        rNoOpt = Math.max(0.58, rNoOpt - 0.09 * dAmp);
      }

      fullCap.push(cFull);
      noFcCap.push(cNoFc);
      noOptCap.push(cNoOpt);
      fullRank.push(rFull);
      noFcRank.push(rNoFc);
      noOptRank.push(rNoOpt);
      fullDepth.push(hFull);
      noFcDepth.push(hNoFc);
      noOptDepth.push(hNoOpt);

      // 每步演化方程（反映特征秩、选项深度与非平稳漂移的真实耦合）
      const targetFull = Math.min(0.95, 0.56 + regime * 0.13);
      const targetNoFc = Math.max(0.28, 0.52 - regime * (0.075 * dAmp));
      const targetNoOpt = Math.min(0.68, 0.45 + regime * 0.065 - 0.05 * dAmp);

      rFull += 0.11 * (0.93 - rFull);
      rNoFc += 0.08 * (Math.max(0.22, 0.74 - regime * 0.17 * dAmp) - rNoFc);
      rNoOpt += 0.09 * (0.85 - rNoOpt);

      hFull += 0.08 * (Math.min(8.5, 3.4 + regime * 1.65) - hFull);
      hNoFc += 0.06 * (Math.max(1.6, 3.0 - regime * 0.45 * dAmp) - hNoFc);
      hNoOpt = 1.0;

      cFull += (0.115 + 0.025 * (rFull - 0.5)) * (targetFull - cFull);
      cNoFc += 0.095 * (targetNoFc - cNoFc);
      cNoOpt += 0.068 * (targetNoOpt - cNoOpt);
    }

    return {
      full: { cap: fullCap, rank: fullRank, depth: fullDepth },
      no_fc: { cap: noFcCap, rank: noFcRank, depth: noFcDepth },
      no_opt: { cap: noOptCap, rank: noOptRank, depth: noOptDepth }
    };
  }

  /* ========================================================================
     核心数学引擎 2：节拍 2 四层可逆记忆栈、保真度门控与 50 事件路由仿真
     5 类典型到达经验事件 + 保真度门控 w_k^* + 晋升阈值 τ_pro
     同步运行「四层门控路由」vs「朴素全量直写权重 θ」
     ======================================================================== */
  const B2_MAX_EVENTS = 50;

  const B2_EVENT_TYPES = [
    {
      id: "temp",
      name: "临时指令",
      sub: "本回合临时绕行口令",
      bias: 0.06,
      sigma: 0.30,
      persist: 0.10,
      netGain: 0.12,
      verOk: true,
      targetTier: 0, // L1 Z_t
      costPos: 0.08,
      genTiered: 0.18,
      genFlat: 0.10,
      verdictTiered: "零回滚吸收：仅驻留上下文 $Z_t$，会话结束自动清窗。",
      verdictFlat: "误写入慢权重 $\\theta$：临时口令覆盖长期表征，造成后续偏移。"
    },
    {
      id: "err",
      name: "单次异常报错",
      sub: "传感器偶发超时记录",
      bias: 0.18,
      sigma: 0.42,
      persist: 0.34,
      netGain: 0.32,
      verOk: true,
      targetTier: 1, // L2 B_t
      costPos: 0.34,
      genTiered: 0.44,
      genFlat: 0.22,
      verdictTiered: "情景索引入库：写入 $\\mathcal{B}_t$ 并附效用分 $\\hat{Q}(m)$，可单条毫秒下线。",
      verdictFlat: "单次异常直写 $\\theta$：过拟合偶发故障并破坏正常工况策略。"
    },
    {
      id: "tool",
      name: "经单测验证工具链",
      sub: "多情境复验通过宏选项",
      bias: 0.05,
      sigma: 0.22,
      persist: 0.76,
      netGain: 0.74,
      verOk: true,
      targetTier: 2, // L3 K_t
      costPos: 0.64,
      genTiered: 0.76,
      genFlat: 0.56,
      verdictTiered: "版本化晋升：经 $B_{\\mathrm{ver}}$ 复验固化至技能库 $\\mathcal{K}_t$，异常可按版本热卸载。",
      verdictFlat: "无版本隔离直写 $\\theta$：新工具与旧技能共享权重发生梯度冲突。"
    },
    {
      id: "law",
      name: "高置信跨域规律",
      sub: "全量回归验收物理规律",
      bias: 0.02,
      sigma: 0.16,
      persist: 0.94,
      netGain: 0.92,
      verOk: true,
      targetTier: 3, // L4 theta
      costPos: 0.90,
      genTiered: 0.92,
      genFlat: 0.78,
      verdictTiered: "跨过 $\\tau_{\\mathrm{pro}}$ 与回归门控：以低秩最小前向 $\\mathrm{KL}$ 慢速巩固进权重 $\\theta$。",
      verdictFlat: "虽含真规律，但在高频未锚定直写下易被后续噪声迅速冲刷。"
    },
    {
      id: "noise",
      name: "疑似噪声污染",
      sub: "未校验高偏置异常样本",
      bias: 0.86,
      sigma: 0.75,
      persist: 0.05,
      netGain: -0.45,
      verOk: false,
      targetTier: -1, // 保真门控关断 w_k^* = 0
      costPos: 0.92,
      genTiered: 0.06,
      genFlat: 0.08,
      verdictTiered: "保真门控刚性关断：$\\hat{b}_k \\ge b_{\\mathrm{crit}} \\Rightarrow w_k^* = 0$，拦截于慢权重之外。",
      verdictFlat: "无屏障直写权重 $\\theta$：触发记忆污染与全网灾难性遗忘急剧抬升。"
    }
  ];

  const B2_TIERS = [
    {
      idx: 0, code: "L1", name: "工作上下文", symTex: "Z_t",
      scale: "毫秒–分钟级", rollback: "零回滚成本（清窗复原）",
      cx: 0.10, cy: 0.20
    },
    {
      idx: 1, code: "L2", name: "情景记忆", symTex: "\\mathcal{B}_t",
      scale: "小时–天级", rollback: "单条可删改（毫秒下线）",
      cx: 0.35, cy: 0.45
    },
    {
      idx: 2, code: "L3", name: "程序技能库", symTex: "\\mathcal{K}_t",
      scale: "天–周级", rollback: "经验证入库（版本回退）",
      cx: 0.64, cy: 0.74
    },
    {
      idx: 3, code: "L4", name: "持久权重", symTex: "\\theta",
      scale: "周–季度级", rollback: "高回滚成本（快照链回退）",
      cx: 0.89, cy: 0.82
    }
  ];

  function resolveTierForEvent(ev, tau) {
    // 保真门控：b_crit = 0.45
    if (!ev.verOk || ev.bias >= 0.45) return -1;
    if (ev.id === "temp") return 0;
    if (ev.id === "err") return 1;
    if (ev.id === "tool") {
      // 若晋升阈值极高 (>0.82) 则暂留在 L2 情景记忆等待更多复验
      return ev.netGain >= tau * 0.95 ? 2 : 1;
    }
    if (ev.id === "law") {
      // 须严格越过晋升阈值 τ_pro 方可进入 L4 持久权重 θ
      return ev.netGain >= tau ? 3 : 2;
    }
    return 0;
  }

  function createBeat2Sim(params) {
    const sim = {
      seed: 135792468,
      n: 0,
      tau: clampVal(params.tau || 0.60, 0.25, 0.90),
      activeEventIdx: 0,
      lastRoutedTier: 0,
      packetT: 1,
      stepAcc: 0,
      stepClock: 0,
      userOverride: false,
      curFocus: "tiers",
      tierCounts: [0, 0, 0, 0],
      blockedCount: 0,
      flatThetaWrites: 0,
      flatNoiseHits: 0,
      tieredContam: 0.02,
      flatContam: 0.04,
      tieredGen: 0.24,
      flatGen: 0.24,
      hist: [{ n: 0, tContam: 0.02, fContam: 0.04, tGen: 0.24, fGen: 0.24 }],
      scatterTiered: [],
      scatterFlat: []
    };
    // 预注入 6 条混合经验建立初始可读轨迹
    const initSeq = [0, 1, 2, 0, 4, 3];
    initSeq.forEach(idx => injectBeat2Event(sim, idx, params));
    return sim;
  }

  function injectBeat2Event(sim, evIdx, params) {
    const idx = clampVal(Math.round(evIdx), 0, B2_EVENT_TYPES.length - 1);
    const ev = B2_EVENT_TYPES[idx];
    const tau = clampVal(params.tau || 0.60, 0.25, 0.90);
    sim.tau = tau;
    sim.activeEventIdx = idx;
    sim.packetT = 0;

    const dest = resolveTierForEvent(ev, tau);
    sim.lastRoutedTier = dest;

    if (sim.n >= B2_MAX_EVENTS) return;
    sim.n += 1;

    const jx = (lcgNext(sim) - 0.5) * 0.09;
    const jy = (lcgNext(sim) - 0.5) * 0.08;

    // 1. 分层门控路由记账
    if (dest === -1) {
      sim.blockedCount += 1;
      // 噪声被拦截，仅当阈值过低 (<0.35) 才存在微量泄漏风险
      const leak = tau < 0.35 ? (0.35 - tau) * 0.14 : 0.002;
      sim.tieredContam = clampVal(sim.tieredContam + leak, 0.01, 0.95);
    } else {
      sim.tierCounts[dest] += 1;
      if (dest === 0) {
        sim.tieredContam = Math.max(0.015, sim.tieredContam * 0.98);
        sim.tieredGen = clampVal(sim.tieredGen + 0.004, 0, 0.96);
      } else if (dest === 1) {
        sim.tieredContam = clampVal(sim.tieredContam + 0.003, 0.015, 0.95);
        sim.tieredGen = clampVal(sim.tieredGen + 0.012, 0, 0.96);
      } else if (dest === 2) {
        sim.tieredContam = clampVal(sim.tieredContam + (tau < 0.40 ? 0.014 : 0.004), 0.015, 0.95);
        sim.tieredGen = clampVal(sim.tieredGen + 0.026, 0, 0.96);
      } else if (dest === 3) {
        sim.tieredContam = clampVal(sim.tieredContam + (tau < 0.45 ? 0.028 : 0.006), 0.015, 0.95);
        sim.tieredGen = clampVal(sim.tieredGen + 0.036, 0, 0.96);
      }
      const tr = B2_TIERS[dest];
      sim.scatterTiered.push({
        tier: dest,
        evIdx: idx,
        x: clampVal(tr.cx + jx, 0.04, 0.96),
        y: clampVal(tr.cy + jy, 0.08, 0.95)
      });
    }

    // 2. 全量直写权重 θ 记账（无门控，全部直写 L4）
    sim.flatThetaWrites += 1;
    if (ev.id === "noise") {
      sim.flatNoiseHits += 1;
      sim.flatContam = clampVal(sim.flatContam + 0.095, 0.02, 0.96);
      sim.flatGen = clampVal(sim.flatGen - 0.045, 0.12, 0.95);
    } else if (ev.id === "temp") {
      sim.flatContam = clampVal(sim.flatContam + 0.022, 0.02, 0.96);
      sim.flatGen = clampVal(sim.flatGen - 0.008, 0.12, 0.95);
    } else if (ev.id === "err") {
      sim.flatContam = clampVal(sim.flatContam + 0.030, 0.02, 0.96);
      sim.flatGen = clampVal(sim.flatGen - 0.004, 0.12, 0.95);
    } else if (ev.id === "tool") {
      sim.flatContam = clampVal(sim.flatContam + 0.010, 0.02, 0.96);
      sim.flatGen = clampVal(sim.flatGen + 0.014, 0.12, 0.95);
    } else {
      sim.flatContam = clampVal(sim.flatContam + 0.004, 0.02, 0.96);
      sim.flatGen = clampVal(sim.flatGen + 0.020, 0.12, 0.95);
    }

    // 在全量直写模式下，所有点均落在高回滚成本区 (x ~ 0.88)，低质/噪声点掉进低泛化污染区
    sim.scatterFlat.push({
      tier: 3,
      evIdx: idx,
      isPoison: ev.id === "noise" || ev.id === "temp" || ev.id === "err",
      x: clampVal(0.89 + jx * 0.9, 0.78, 0.97),
      y: clampVal(ev.genFlat + jy, 0.05, 0.92)
    });

    sim.hist.push({
      n: sim.n,
      tContam: sim.tieredContam,
      fContam: sim.flatContam,
      tGen: sim.tieredGen,
      fGen: sim.flatGen
    });
  }

  function pickNextScheduledEvent(sim) {
    // 确定性混合分布：26% 临时指令，22% 异常报错，20% 单测工具链，14% 跨域规律，18% 噪声污染
    const r = lcgNext(sim);
    if (r < 0.26) return 0;
    if (r < 0.48) return 1;
    if (r < 0.68) return 2;
    if (r < 0.82) return 3;
    return 4;
  }

  /* ========================================================================
     核心数学引擎 3：节拍 3 Ashby 必要多样性律 (24T12) 与双时间尺度耦合稳态
     耦合离散系统：
       x_{t+1} = x_t + α_fast (-x_t - c y_t + ξ_t)
       y_{t+1} = y_t + β_slow ( c x_t - y_t)
     取交叉耦合 c = 2.2（连续 Schur 补 S_slow = 1 + c^2 = 5.84 > 0），
     离散 Jacobian J 的精确谱半径 ρ(J) 解析判据：
       tr(J)  = 2 - α_f - β_s
       det(J) = 1 - α_f - β_s + (1 + c^2) α_f β_s
     稳定临界边界：β_s^*(α_f) = α_f / ((1 + c^2) α_f - 1)（对 α_f > 1/(1+c^2)）
     ======================================================================== */
  const B3_COUPLE_C = 2.2;
  const B3_C2_PLUS_1 = 1 + B3_COUPLE_C * B3_COUPLE_C; // 5.84
  const B3_H_MAX = 1.5; // 目标安全上限 H_max (bit)

  function analyzeTwoTimescale(alphaFast, betaSlow) {
    const af = clampVal(alphaFast, 0.08, 0.95);
    const bs = clampVal(betaSlow, 0.02, 0.68);
    const tr = 2 - af - bs;
    const det = 1 - af - bs + B3_C2_PLUS_1 * af * bs;
    const disc = tr * tr - 4 * det;
    let rho;
    if (disc >= 0) {
      const sq = Math.sqrt(disc);
      rho = Math.max(Math.abs((tr + sq) / 2), Math.abs((tr - sq) / 2));
    } else {
      rho = Math.sqrt(Math.max(0, det));
    }
    const eps = bs / af;
    const stable = rho < 0.995;

    // 模拟 34 步耦合轨迹（含确定性高频快层扰动 ξ_t）
    const steps = 34;
    const xTraj = [], yTraj = [];
    let x = 1.0, y = 0.0;
    let diverged = false;
    for (let k = 0; k <= steps; k++) {
      xTraj.push([k, clampVal(x, -2.6, 2.6)]);
      yTraj.push([k, clampVal(y, -2.6, 2.6)]);
      if (Math.abs(x) > 2.4 || Math.abs(y) > 2.4) diverged = true;
      const xi = 0.16 * Math.sin(k * 1.45) + 0.08 * Math.cos(k * 2.7);
      const nx = x + af * (-x - B3_COUPLE_C * y + xi);
      const ny = y + bs * (B3_COUPLE_C * x - y);
      x = clampVal(nx, -6, 6);
      y = clampVal(ny, -6, 6);
    }

    return { af, bs, eps, rho, det, stable, diverged, xTraj, yTraj };
  }

  /* ========================================================================
     注册第 24 章交互动画课 (v2.1)
     ======================================================================== */
  window.RLMorph.register({
    id: "ch24",
    num: 24,
    title: "整体智能体架构与分层记忆",
    subtitle: "从 OaK 与 FC-STOMP 协同演化闭环出发，构建按回滚成本分级的四层可逆记忆读写路由，并结合 Ashby 必要多样性律精确条件式与双时间尺度谱稳定条件解析整体系统的稳态边界。",
    takeaway: "持续学习整体智能体须将特征构造、子任务预测、选项学习与模型规划编织为协同自举闭环；新经验按回滚成本由低到高分级路由至工作上下文、情景记忆、程序技能库与持久慢权重，并经独立校验门控逐级晋升；由 Ashby 必要多样性律精确条件式与双时间尺度 Schur 补条件可知，分层调节须兼顾扰动覆盖与时间尺度解耦。",
    tags: ["OaK 与 FC-STOMP", "四层可逆记忆", "回滚成本路由", "Ashby 必要多样性律", "双时间尺度稳定"],
    footer: "第 24 章 · 整体智能体架构与分层记忆（对齐课程教材第 24 章统一记号与 24T12 精确条件式）",

    beats: [
      /* ====================================================================
         节拍 1（概念）：OaK 与 FC-STOMP 认知闭环：特征、选项与模型的协同演化
         ==================================================================== */
      {
        tag: "概念",
        shortTitle: "OaK 与 FC-STOMP 闭环",
        title: "$\\mathrm{OaK}$ 与 $\\mathrm{FC}\\text{-}\\mathrm{STOMP}$ 认知闭环：特征、选项与模型的协同演化",
        core: "$\\mathrm{FC}\\text{-}\\mathrm{STOMP}$ 令特征、$\\mathrm{GVF}$、选项与模型首尾自举，消融任一环均导致非平稳能力停滞",
        caption: "依次观察完整 $\\mathrm{OaK}$ / $\\mathrm{FC}\\text{-}\\mathrm{STOMP}$ 闭环在四阶段非平稳任务流中的持续扩能、关闭新特征发现引发的表征有效秩坍缩、以及关闭选项抽象导致的规划深度退化，最后点击消融开关与四象限自由诊断。",
        steps: [
          {
            short: "完整闭环：特征、选项与模型协同扩能",
            focus: "full",
            duration: 7.0,
            caption: "启动完整 $\\mathrm{OaK}$ / $\\mathrm{FC}\\text{-}\\mathrm{STOMP}$ 闭环：左侧四象限在非平稳经验流驱动下首尾咬合，每次换域由特征构造恢复表征有效秩 $\\mathrm{srank}(\\Phi)$，选项抽象将规划前瞻深度扩展至 $6$–$8$ 步，右侧蓝色综合能力曲线跨四域持续攀升。",
            onEnter(sim, params) {
              sim.curFocus = "full";
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.tCur = 12;
              sim.selectedQuad = 0;
              params.ablation = "full";
              syncDockToggle(0, 0);
            }
          },
          {
            short: "关闭特征发现：表征有效秩坍缩致能力停滞",
            focus: "no_fc",
            duration: 7.2,
            caption: "切换至「关闭新特征发现」消融：左侧 $\\mathrm{FC}$ 象限被锁死，脉冲环在入口处受阻；每逢非平稳域切换，表征有效秩 $\\mathrm{srank}(\\Phi)$ 阶梯跌落，旧特征无法区分新域边界，右侧红色能力曲线停滞并缓步退化。",
            onEnter(sim, params) {
              sim.curFocus = "no_fc";
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.tCur = 58;
              sim.selectedQuad = 0;
              params.ablation = "no_fc";
              syncDockToggle(0, 1);
            }
          },
          {
            short: "关闭选项抽象：规划退化为单步而响应迟缓",
            focus: "no_opt",
            duration: 7.0,
            caption: "切换至「关闭选项抽象」消融：表征秩虽仍维持较高水平，但缺乏跨步宏动作使后台规划深度锁死在 $H_{\\mathrm{plan}}=1.0$ 步；换域后策略恢复迟缓，右侧金色能力曲线在长程复合任务中显著落后于完整闭环。",
            onEnter(sim, params) {
              sim.curFocus = "no_opt";
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.tCur = 78;
              sim.selectedQuad = 2;
              params.ablation = "no_opt";
              syncDockToggle(0, 2);
            }
          },
          {
            short: "点击消融开关与四象限自由探索耦合响应",
            focus: "free",
            duration: 6.8,
            caption: "自由实验模式：直接点击左侧三组消融开关或任一认知象限卡片查看耦合诊断，并拖动下方非平稳漂移强度滑块 $\\delta_{\\mathrm{env}}$ 观察完整闭环与消融变体之间的能力鸿沟如何随环境复杂度拉开。",
            onEnter(sim, params) {
              sim.curFocus = "free";
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.tCur = 92;
              sim.selectedQuad = 3;
              params.ablation = "full";
              syncDockToggle(0, 0);
            }
          }
        ],
        controls: [
          {
            id: "ablation",
            type: "toggle",
            label: "闭环消融开关",
            options: [
              { value: "full", label: "开启全部闭环" },
              { value: "no_fc", label: "关闭新特征发现" },
              { value: "no_opt", label: "关闭选项抽象" }
            ],
            default: "full"
          },
          {
            id: "drift",
            type: "slider",
            label: "非平稳漂移强度 $\\delta_{\\mathrm{env}}$",
            min: 0.2, max: 1.0, step: 0.1, default: 0.6,
            format: v => Number(v).toFixed(1)
          },
          {
            id: "replayLoop",
            type: "button",
            label: "重播经验流",
            tone: "teal",
            onClick: (p, sim, h) => {
              if (sim) {
                sim.tCur = 4;
                sim.userOverride = true;
              }
              h.rerender();
            }
          }
        ],
        sim: {
          init(params) {
            return {
              tCur: 12,
              pulsePhase: 0,
              stepClock: 0,
              selectedQuad: 0,
              userOverride: false,
              curFocus: "full",
              lastAblation: params.ablation || "full"
            };
          },
          step(sim, dt, params, stepInfo) {
            if (!sim) return;
            const safeDt = Math.min(0.06, Math.max(0.001, dt));
            const focus = (stepInfo && stepInfo.stepFocus) || sim.curFocus || "free";
            sim.stepClock += safeDt;
            const pulseSpeed = params.ablation === "full" ? 0.28 : 0.16;
            sim.pulsePhase = (sim.pulsePhase + safeDt * pulseSpeed) % 1;

            if (!sim.userOverride) {
              if (focus === "full") {
                sim.tCur = Math.min(B1_MAX_T, 10 + sim.stepClock * 12.8);
                sim.selectedQuad = Math.floor((sim.stepClock * 0.58) % 4);
              } else if (focus === "no_fc") {
                sim.tCur = Math.min(B1_MAX_T, 45 + sim.stepClock * 7.8);
                sim.selectedQuad = 0;
              } else if (focus === "no_opt") {
                sim.tCur = Math.min(B1_MAX_T, 60 + sim.stepClock * 5.8);
                sim.selectedQuad = 2;
              } else {
                sim.tCur = sim.tCur >= B1_MAX_T ? 10 : Math.min(B1_MAX_T, sim.tCur + safeDt * 7.5);
              }
            } else {
              sim.tCur = sim.tCur >= B1_MAX_T ? B1_MAX_T : Math.min(B1_MAX_T, sim.tCur + safeDt * 9.5);
            }
          },
          onParamChange(sim, key, params) {
            if (!sim) return;
            sim.userOverride = true;
            if (key === "ablation") {
              sim.lastAblation = params.ablation;
              if (params.ablation === "no_fc") sim.selectedQuad = 0;
              else if (params.ablation === "no_opt") sim.selectedQuad = 2;
              if (sim.tCur < 55) sim.tCur = 68;
            }
          }
        },
        render(g, progress, params, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const isThumb = !!ctx.isThumbnail;
          const sim = ctx.sim || { tCur: 86, pulsePhase: 0.35, selectedQuad: 0, curFocus: "free" };
          const hKey = ctx.hoverKey || null;
          const mode = isThumb ? "full" : (params.ablation || "full");
          const drift = clampVal(params.drift || 0.6, 0.2, 1.0);
          const tIdx = isThumb ? 92 : clampVal(Math.round(sim.tCur), 0, B1_MAX_T);
          const regimeIdx = tIdx < 25 ? 0 : tIdx < 50 ? 1 : tIdx < 75 ? 2 : 3;

          const allSeries = computeBeat1Series(drift);
          const curSeries = allSeries[mode] || allSeries.full;
          const curCap = curSeries.cap[tIdx];
          const curRank = curSeries.rank[tIdx];
          const curDepth = curSeries.depth[tIdx];
          const fullCapNow = allSeries.full.cap[tIdx];
          const capGap = curCap - fullCapNow;

          const hoverQuadMap = { fc: 0, st: 1, opt: 2, mp: 3, plan: 3 };
          const activeQuad = (hKey && hoverQuadMap[hKey] !== undefined) ? hoverQuadMap[hKey] : sim.selectedQuad;

          /* ---------- 左侧开放舞台：消融开关 + 四象限动态循环闭环 + 三项实时仪表 ---------- */
          S.richText(g, {
            x: 56, y: 155, w: 506, h: 30,
            text: "$\\mathrm{FC}\\text{-}\\mathrm{STOMP}$ 四象限动态闭环（点击消融或选象限）",
            fontSize: 17.2, weight: 800, color: P.navy
          });
          mathPill(g, S, {
            x: 782, y: 170, w: 204, h: 28, anchor: "end",
            text: `${B1_REGIME_NAMES[regimeIdx]} · $t=${tIdx}$`,
            color: P.brand, bg: P.pale, fontSize: 12.2
          });

          // 顶部直接可点击的 3 组消融开关条 (y: 194..232)
          const ablDefs = [
            { val: "full",   optIdx: 0, label: "开启全部闭环",   col: P.teal,  bg: P.tealPale },
            { val: "no_fc",  optIdx: 1, label: "关闭新特征发现", col: P.red,   bg: P.redPale },
            { val: "no_opt", optIdx: 2, label: "关闭选项抽象",   col: P.gold,  bg: P.goldPale }
          ];
          ablDefs.forEach((ad, ai) => {
            const bx = 56 + ai * 246;
            const isSel = mode === ad.val;
            const bgBtn = S.el("g");
            bgBtn.appendChild(S.el("rect", {
              x: bx, y: 194, width: 234, height: 36, rx: 9,
              fill: isSel ? ad.col : "#F8FAFC",
              stroke: isSel ? ad.col : "#CBD5E1",
              "stroke-width": isSel ? 2.0 : 1.2
            }));
            bgBtn.appendChild(S.el("circle", {
              cx: bx + 20, cy: 212, r: 5.2,
              fill: isSel ? P.white : ad.col
            }));
            S.richText(bgBtn, {
              x: bx + 32, y: 201, w: 192, h: 24,
              text: ad.label, fontSize: 13.6, weight: 800,
              color: isSel ? P.white : P.navy, align: "left"
            });
            S.clickable(bgBtn, () => {
              params.ablation = ad.val;
              sim.userOverride = true;
              if (ad.val === "no_fc") sim.selectedQuad = 0;
              else if (ad.val === "no_opt") sim.selectedQuad = 2;
              if (sim.tCur < 55) sim.tCur = 72;
              syncDockToggle(0, ad.optIdx);
              if (ctx.rerender) ctx.rerender();
            });
            g.appendChild(bgBtn);
          });

          // 四象限动态环主容器 (x: 56..782, y: 242..632)
          g.appendChild(S.el("rect", {
            x: 56, y: 242, width: 726, height: 390, rx: 14,
            fill: "#F8FAFC", stroke: "#CBD5E1", "stroke-width": 1.3
          }));

          // 背景淡色轨道圆环增强闭环整体感
          const cx = 419, cy = 437;
          g.appendChild(S.el("ellipse", {
            cx, cy, rx: 224, ry: 138, fill: "none",
            stroke: mode === "full" ? P.brandLight : "#CBD5E1",
            "stroke-opacity": 0.24, "stroke-width": 14
          }));

          // 4 条顺时针有向贝塞尔弧与脉冲粒子
          const arcPaths = [
            {
              // FC -> ST (top)
              p0: [356, 308], q: [419, 266], p1: [482, 308],
              col: P.brand, marker: "arr-brand", blocked: mode === "no_fc",
              lblX: 419, lblY: 259, lbl: "特征催生子任务"
            },
            {
              // ST -> O (right)
              p0: [648, 370], q: [734, 437], p1: [648, 504],
              col: P.purple, marker: "arr-purple", blocked: mode === "no_opt",
              lblX: 702, lblY: 437, lbl: "离策略控制"
            },
            {
              // O -> M&P (bottom)
              p0: [482, 566], q: [419, 608], p1: [356, 566],
              col: P.teal, marker: "arr-teal", blocked: mode === "no_opt",
              lblX: 419, lblY: 615, lbl: "跨步模型预测"
            },
            {
              // M&P -> FC (left)
              p0: [190, 504], q: [104, 437], p1: [190, 370],
              col: P.gold, marker: "arr-gold", blocked: mode === "no_fc",
              lblX: 134, lblY: 437, lbl: "新轨迹反哺"
            }
          ];

          arcPaths.forEach((ar, ai) => {
            const dStr = `M ${ar.p0[0]} ${ar.p0[1]} Q ${ar.q[0]} ${ar.q[1]} ${ar.p1[0]} ${ar.p1[1]}`;
            g.appendChild(S.el("path", {
              d: dStr, fill: "none",
              stroke: ar.blocked ? "#CBD5E1" : ar.col,
              "stroke-width": ar.blocked ? 2.0 : 3.2,
              "stroke-dasharray": ar.blocked ? "6 5" : undefined,
              "marker-end": ar.blocked ? "url(#arr-muted)" : `url(#${ar.marker})`
            }));
            // 弧线说明胶囊（带白底遮罩，与弧线零穿插）
            mathPill(g, S, {
              x: ar.lblX, y: ar.lblY, w: 112, h: 22, anchor: "middle",
              text: ar.lbl, color: ar.blocked ? P.subtle : ar.col,
              bg: P.white, fontSize: 11.4, strokeOpacity: ar.blocked ? 0.25 : 0.42
            });

            // 沿轨道循环流动的光点脉冲
            if (!ar.blocked) {
              const u = (sim.pulsePhase + ai * 0.25) % 1;
              const px = (1 - u) * (1 - u) * ar.p0[0] + 2 * (1 - u) * u * ar.q[0] + u * u * ar.p1[0];
              const py = (1 - u) * (1 - u) * ar.p0[1] + 2 * (1 - u) * u * ar.q[1] + u * u * ar.p1[1];
              g.appendChild(S.el("circle", { cx: px, cy: py, r: 9.5, fill: ar.col, "fill-opacity": 0.22 }));
              g.appendChild(S.el("circle", { cx: px, cy: py, r: 5.2, fill: ar.col, stroke: P.white, "stroke-width": 1.8 }));
            } else {
              // 阻断交叉提示标记
              const mx = 0.25 * ar.p0[0] + 0.5 * ar.q[0] + 0.25 * ar.p1[0];
              const my = 0.25 * ar.p0[1] + 0.5 * ar.q[1] + 0.25 * ar.p1[1];
              g.appendChild(S.el("circle", { cx: mx, cy: my, r: 9, fill: P.redPale, stroke: P.red, "stroke-width": 1.6 }));
              g.appendChild(S.el("line", { x1: mx - 4, y1: my - 4, x2: mx + 4, y2: my + 4, stroke: P.red, "stroke-width": 2 }));
              g.appendChild(S.el("line", { x1: mx + 4, y1: my - 4, x2: mx - 4, y2: my + 4, stroke: P.red, "stroke-width": 2 }));
            }
          });

          // 中央非平稳经验流枢纽 (x: 331..507, y: 395..479)
          const hubPulse = 1 + 0.03 * Math.sin(sim.pulsePhase * Math.PI * 2);
          g.appendChild(S.el("rect", {
            x: cx - 88, y: cy - 42, width: 176, height: 84, rx: 14,
            fill: P.white, stroke: P.navy, "stroke-width": 1.8, "stroke-dasharray": "5 3"
          }));
          S.richText(g, {
            x: cx - 82, y: cy - 34, w: 164, h: 22,
            text: "非平稳单流经验", fontSize: 13.0, weight: 800, color: P.navy, align: "center"
          });
          S.tex(g, {
            x: cx - 82, y: cy - 11, w: 164, h: 24,
            tex: "(O_t, A_t, R_{t+1})", fontSize: 13.2, color: P.brand, align: "center"
          });
          mathPill(g, S, {
            x: cx, y: cy + 25, w: 146, h: 22, anchor: "middle",
            text: mode === "full" ? "读写屏障同步" : (mode === "no_fc" ? "特征发现受阻" : "退化单步动作"),
            color: mode === "full" ? P.teal : (mode === "no_fc" ? P.red : P.gold),
            bg: mode === "full" ? P.tealPale : (mode === "no_fc" ? P.redPale : P.goldPale),
            fontSize: 11.2, opacity: clampVal(hubPulse, 0.85, 1)
          });

          // 绘制 4 个可点击象限节点卡片
          const quadLayout = [
            { id: 0, cx: 244, cy: 326, col: P.brand,  bg: P.pale,       off: mode === "no_fc",  offTxt: "已消融阻断" },
            { id: 1, cx: 594, cy: 326, col: P.purple, bg: P.purplePale, off: false,              offTxt: "" },
            { id: 2, cx: 594, cy: 548, col: P.teal,   bg: P.tealPale,   off: mode === "no_opt", offTxt: "退化为单步" },
            { id: 3, cx: 244, cy: 548, col: P.gold,   bg: P.goldPale,   off: false,              offTxt: "" }
          ];
          quadLayout.forEach(ql => {
            const qd = B1_QUADS[ql.id];
            const isSel = activeQuad === ql.id;
            const nw = 224, nh = 88;
            const qx = ql.cx - nw / 2, qy = ql.cy - nh / 2;
            const qg = S.el("g", { opacity: ql.off ? 0.62 : 1.0 });

            qg.appendChild(S.el("rect", {
              x: qx, y: qy, width: nw, height: nh, rx: 12,
              fill: ql.off ? P.redPale : (isSel ? ql.bg : P.white),
              stroke: ql.off ? P.red : (isSel ? ql.col : "#94A3B8"),
              "stroke-width": isSel ? 2.8 : 1.6,
              "stroke-dasharray": ql.off ? "6 4" : undefined,
              filter: isSel ? "url(#rlm-shadow)" : undefined
            }));
            // 左上代码徽标
            qg.appendChild(S.el("rect", {
              x: qx + 10, y: qy + 10, width: 46, height: 24, rx: 6,
              fill: ql.off ? P.red : ql.col
            }));
            S.richText(qg, {
              x: qx + 10, y: qy + 13, w: 46, h: 20,
              text: qd.code, fontSize: 12.6, weight: 800, color: P.white, align: "center"
            });
            S.richText(qg, {
              x: qx + 62, y: qy + 11, w: 150, h: 24,
              text: qd.name, fontSize: 15.6, weight: 800, color: P.navy
            });

            if (ql.off) {
              mathPill(qg, S, {
                x: ql.cx, y: qy + 62, w: 164, h: 24, anchor: "middle",
                text: ql.offTxt, color: P.red, bg: P.white, fontSize: 12.0
              });
            } else {
              S.tex(qg, {
                x: qx + 10, y: qy + 44, w: nw - 20, h: 32,
                tex: qd.symTex, fontSize: 14.8, color: ql.col, align: "center"
              });
            }

            S.clickable(qg, () => {
              sim.selectedQuad = ql.id;
              sim.userOverride = true;
              if (ctx.rerender) ctx.rerender();
            });
            S.hoverable(qg, qd.key, ctx);
            g.appendChild(qg);
          });

          // 下部：3 块实时性能遥测仪表 (y: 644..752)
          const meters = [
            {
              x: 56, title: "表征有效秩 $\\mathrm{srank}(\\Phi)$",
              val: curRank, max: 1.0,
              valTex: `${(curRank * 100).toFixed(0)}\\%`,
              col: curRank < 0.55 ? P.red : P.brand,
              bg: curRank < 0.55 ? P.redPale : P.pale,
              note: mode === "no_fc" ? "无新特征发现，秩持续跌落" : "新特征在线补充维持高秩"
            },
            {
              x: 303, title: "规划前瞻深度 $H_{\\mathrm{plan}}$",
              val: curDepth, max: 8.5,
              valTex: `${curDepth.toFixed(1)}\\,\\text{步}`,
              col: curDepth <= 1.2 ? P.gold : P.teal,
              bg: curDepth <= 1.2 ? P.goldPale : P.tealPale,
              note: mode === "no_opt" ? "仅单步搜索，跨步深度坍缩" : "选项宏动作显著放大前瞻视野"
            },
            {
              x: 550, title: "多域持续能力 $J_{\\mathrm{cap}}(t)$",
              val: curCap, max: 1.0,
              valTex: `${(curCap * 100).toFixed(0)}\\,\\text{分}`,
              col: mode === "full" ? P.green : (mode === "no_fc" ? P.red : P.gold),
              bg: mode === "full" ? P.greenPale : (mode === "no_fc" ? P.redPale : P.goldPale),
              note: mode === "full" ? "跨四非平稳域持续正向迁移" : `较完整闭环落后 ${(capGap * 100).toFixed(0)} 分`
            }
          ];
          meters.forEach(mt => {
            g.appendChild(S.el("rect", {
              x: mt.x, y: 644, width: 232, height: 108, rx: 11,
              fill: P.white, stroke: mt.col, "stroke-opacity": 0.45, "stroke-width": 1.4
            }));
            S.richText(g, {
              x: mt.x + 12, y: 651, w: 208, h: 24,
              text: mt.title, fontSize: 12.6, weight: 800, color: P.navy
            });
            S.tex(g, {
              x: mt.x + 12, y: 676, w: 94, h: 28,
              tex: mt.valTex, fontSize: 17.0, color: mt.col, align: "left"
            });
            // 进度条
            const barX = mt.x + 108, barW = 112;
            g.appendChild(S.el("rect", { x: barX, y: 685, width: barW, height: 12, rx: 6, fill: "#E2E8F0" }));
            g.appendChild(S.el("rect", {
              x: barX, y: 685, width: Math.max(6, barW * clampVal(mt.val / mt.max, 0, 1)),
              height: 12, rx: 6, fill: mt.col
            }));
            S.richText(g, {
              x: mt.x + 12, y: 716, w: 208, h: 28,
              text: mt.note, fontSize: 11.6, weight: 600, color: P.muted, lineHeight: 1.25
            });
          });

          /* ---------- 中间轻量分隔线 ---------- */
          g.appendChild(S.el("line", {
            x1: 800, y1: 160, x2: 800, y2: 752, stroke: "#E2E8F0", "stroke-width": 1.2
          }));

          /* ---------- 右侧开放舞台：多域持续能力对比曲线 + 当前象限深度诊断 ---------- */
          S.richText(g, {
            x: 818, y: 155, w: 440, h: 30,
            text: "跨非平稳域多期能力曲线：完整闭环与消融对照",
            fontSize: 17.4, weight: 800, color: P.navy
          });
          mathPill(g, S, {
            x: 1548, y: 170, w: 196, h: 28, anchor: "end",
            text: mode === "full" ? "闭环净增领先显著" : `能力差 $\\Delta J = ${(capGap * 100).toFixed(0)}$`,
            color: mode === "full" ? P.teal : P.red,
            bg: mode === "full" ? P.tealPale : P.redPale,
            fontSize: 12.2
          });

          // 上部：多域能力对比折线图 (x: 818..1548, y: 194..486)
          g.appendChild(S.el("rect", {
            x: 818, y: 194, width: 730, height: 292, rx: 12,
            fill: P.white, stroke: "#CBD5E1", "stroke-width": 1.3
          }));

          // 顶部横向紧凑图例（绝不遮挡曲线）
          const legX0 = 836;
          [
            { dx: 0,   col: P.teal,  dashed: false, label: "完整闭环" },
            { dx: 136, col: P.gold,  dashed: true,  label: "关闭选项抽象" },
            { dx: 296, col: P.red,   dashed: true,  label: "关闭新特征发现" }
          ].forEach(lgIt => {
            g.appendChild(S.el("line", {
              x1: legX0 + lgIt.dx, y1: 214, x2: legX0 + lgIt.dx + 24, y2: 214,
              stroke: lgIt.col, "stroke-width": 3.0, "stroke-dasharray": lgIt.dashed ? "6 4" : undefined
            }));
            S.richText(g, {
              x: legX0 + lgIt.dx + 30, y: 204, w: 112, h: 22,
              text: lgIt.label, fontSize: 12.2, weight: 700, color: lgIt.col
            });
          });
          S.richText(g, {
            x: 1356, y: 204, w: 180, h: 22,
            text: "虚线标识任务域突变", fontSize: 11.8, weight: 600, color: P.subtle, align: "right"
          });

          const px = 886, py = 236, pw = 636, ph = 198;
          const sx = tv => px + (clampVal(tv, 0, B1_MAX_T) / B1_MAX_T) * pw;
          const sy = yv => py + ph - clampVal(yv, 0, 1.0) * ph;

          // Y 轴网格与刻度
          [0, 0.25, 0.50, 0.75, 1.0].forEach(lv => {
            const yy = sy(lv);
            g.appendChild(S.el("line", {
              x1: px, y1: yy, x2: px + pw, y2: yy,
              stroke: lv === 0 ? P.slate : "#E2E8F0", "stroke-width": lv === 0 ? 1.5 : 1
            }));
            S.mathLabel(g, { x: px - 8, y: yy, tex: `${Math.round(lv * 100)}`, size: 11.6, color: P.subtle, anchor: "end", w: 40, h: 18 });
          });
          // X 轴与非平稳域变点竖线
          [0, 25, 50, 75, 100].forEach((xv, xi) => {
            const xx = sx(xv);
            const isShiftLine = xv > 0 && xv < 100;
            g.appendChild(S.el("line", {
              x1: xx, y1: py, x2: xx, y2: py + ph,
              stroke: isShiftLine ? P.goldLight : (xv === 0 ? P.slate : "#F1F5F9"),
              "stroke-width": isShiftLine ? 1.4 : (xv === 0 ? 1.5 : 1),
              "stroke-dasharray": isShiftLine ? "5 4" : undefined
            }));
            S.mathLabel(g, { x: xx, y: py + ph + 14, tex: String(xv), size: 11.6, color: P.subtle, w: 38, h: 18 });
            if (xi < 4) {
              S.richText(g, {
                x: sx(xv + 12.5) - 36, y: py + 4, w: 72, h: 20,
                text: `域 ${["I", "II", "III", "IV"][xi]}`, fontSize: 11.4, weight: 700,
                color: xi === regimeIdx ? P.brand : P.subtle, align: "center"
              });
            }
          });
          S.richText(g, {
            x: px + pw / 2 - 140, y: 460, w: 280, h: 22,
            text: "非平稳交互步 $t$（无回合重置单流）", fontSize: 12.4, weight: 700, color: P.slate, align: "center"
          });
          S.mathLabel(g, { x: 846, y: py + ph / 2, tex: "J_{\\mathrm{cap}}", size: 12.6, color: P.slate, w: 46, h: 22 });

          // 绘制三条能力曲线（按当前时刻 tIdx 裁剪并高亮当前选中变体）
          const drawCapLine = (arr, col, dashed, isActive) => {
            const pts = [];
            for (let k = 0; k <= tIdx; k++) pts.push(`${k === 0 ? "M" : "L"} ${sx(k).toFixed(1)} ${sy(arr[k]).toFixed(1)}`);
            if (pts.length >= 2) {
              g.appendChild(S.el("path", {
                d: pts.join(" "), fill: "none", stroke: col,
                "stroke-width": isActive ? 3.5 : 2.1,
                "stroke-opacity": isActive ? 1.0 : 0.45,
                "stroke-dasharray": dashed ? "6 4" : undefined,
                "stroke-linecap": "round"
              }));
            }
            g.appendChild(S.el("circle", {
              cx: sx(tIdx), cy: sy(arr[tIdx]), r: isActive ? 5.5 : 3.8,
              fill: col, stroke: P.white, "stroke-width": 1.8, opacity: isActive ? 1 : 0.6
            }));
          };
          drawCapLine(allSeries.no_fc.cap, P.red, true, mode === "no_fc");
          drawCapLine(allSeries.no_opt.cap, P.gold, true, mode === "no_opt");
          drawCapLine(allSeries.full.cap, P.teal, false, mode === "full");

          // 当前时刻竖标线
          g.appendChild(S.el("line", {
            x1: sx(tIdx), y1: py, x2: sx(tIdx), y2: py + ph,
            stroke: P.navy, "stroke-width": 1.2, "stroke-dasharray": "3 3", opacity: 0.45
          }));

          // 下部：当前选定象限诊断面板 (x: 818..1548, y: 500..752)
          const qInfo = B1_QUADS[activeQuad];
          const qCols = [P.brand, P.purple, P.teal, P.gold];
          const qBgs = [P.pale, P.purplePale, P.tealPale, P.goldPale];
          const qCol = qCols[activeQuad];
          const qBg = qBgs[activeQuad];

          g.appendChild(S.el("rect", {
            x: 818, y: 500, width: 730, height: 252, rx: 12,
            fill: "#F8FAFC", stroke: qCol, "stroke-opacity": 0.55, "stroke-width": 1.5
          }));

          // 4 个快速诊断切换页签 (y: 512..540)
          B1_QUADS.forEach((qd, qi) => {
            const tx = 834 + qi * 176;
            const isTab = qi === activeQuad;
            const tg = S.el("g");
            tg.appendChild(S.el("rect", {
              x: tx, y: 512, width: 166, height: 28, rx: 7,
              fill: isTab ? qCols[qi] : P.white,
              stroke: qCols[qi], "stroke-opacity": isTab ? 1 : 0.4, "stroke-width": 1.2
            }));
            S.richText(tg, {
              x: tx + 4, y: 516, w: 158, h: 22,
              text: `${qd.code} · ${qd.name}`, fontSize: 12.2, weight: 800,
              color: isTab ? P.white : qCols[qi], align: "center"
            });
            S.clickable(tg, () => {
              sim.selectedQuad = qi;
              sim.userOverride = true;
              if (ctx.rerender) ctx.rerender();
            });
            g.appendChild(tg);
          });

          // 选定象限核心数学算子 KaTeX 框 (y: 550..598)
          S.tex(g, {
            x: 834, y: 550, w: 698, h: 46,
            tex: qInfo.eqTex, fontSize: 14.4, color: P.navy, align: "center",
            bg: qBg, border: qCol, rx: 8
          });

          // 两行结构化诊断卡 (y: 608..740)
          g.appendChild(S.el("rect", {
            x: 834, y: 608, width: 698, height: 60, rx: 9,
            fill: P.white, stroke: "#CBD5E1", "stroke-width": 1.1
          }));
          S.richText(g, {
            x: 848, y: 614, w: 670, h: 22,
            text: `当前消融状态诊断（${mode === "full" ? "完整闭环" : mode === "no_fc" ? "关闭新特征发现" : "关闭选项抽象"}）`,
            fontSize: 12.6, weight: 800, color: qCol
          });
          S.richText(g, {
            x: 848, y: 638, w: 670, h: 26,
            text: qInfo.ablationImpact[mode], fontSize: 13.0, weight: 600, color: P.ink
          });

          g.appendChild(S.el("rect", {
            x: 834, y: 678, width: 698, height: 60, rx: 9,
            fill: P.white, stroke: "#CBD5E1", "stroke-width": 1.1
          }));
          S.richText(g, {
            x: 848, y: 684, w: 670, h: 22,
            text: `核心职责与闭环耦合机理`, fontSize: 12.6, weight: 800, color: P.navy
          });
          S.richText(g, {
            x: 848, y: 707, w: 670, h: 28,
            text: qInfo.coupling, fontSize: 12.8, weight: 600, color: P.slate
          });

          /* ---------- 底部联动 KaTeX 公式条 (y: 772..832) ---------- */
          S.linkedEq(g, {
            x: 56, y: 772, w: 1492, h: 60, fontSize: 15.6, ctx,
            tokens: [
              { tex: "\\boldsymbol{\\phi}_{\\boldsymbol{\\psi}}(Z_t)", key: "fc", color: P.brand, bg: P.pale, w: 122 },
              { tex: "\\to", w: 32 },
              { tex: "\\langle C_i, \\Gamma_i, \\pi_i \\rangle", key: "st", color: P.purple, bg: P.purplePale, w: 134 },
              { tex: "\\to", w: 32 },
              { tex: "o = (\\mathcal{I}_o, \\pi_o, \\beta_o)", key: "opt", color: P.teal, bg: P.tealPale, w: 168 },
              { tex: "\\to", w: 32 },
              { tex: "\\hat{m}_o = (\\hat{r}_o, \\hat{\\ell}_o, \\hat{P}_o)", key: "mp", color: P.gold, bg: P.goldPale, w: 186 },
              { tex: "\\to", w: 32 },
              { tex: "\\mathcal{P}_k(\\hat{m}, \\hat{Q}; C_{\\mathrm{plan}})", key: "plan", color: P.navy, bg: "#F1F5F9", w: 188 }
            ]
          });
        }
      },

      /* ====================================================================
         节拍 2（算法）：按回滚成本分级的四层记忆架构与读写路由仿真
         ==================================================================== */
      {
        tag: "算法",
        shortTitle: "四层记忆与回滚路由",
        title: "按回滚成本分级的四层记忆架构与读写路由仿真",
        core: "$\\mathrm{Cost}(Z_t)=0 < \\mathrm{Cost}(\\mathcal{B}_t) < \\mathrm{Cost}(\\mathcal{K}_t) \\ll \\mathrm{Cost}(\\theta)$：按验证门控分级写入防慢权重污染",
        caption: "点击左侧五类新到达经验事件，观察保真度门控 $w_k^*$ 与晋升阈值 $\\tau_{\\mathrm{pro}}$ 如何按回滚成本将经验分流至四层记忆栈，并实时对比朴素「全量直写权重 $\\theta$」引发的记忆污染与灾难性遗忘。",
        steps: [
          {
            short: "快层吸收：临时指令与异常止步低回滚层",
            focus: "tiers",
            duration: 7.0,
            caption: "先看分层门控模式下的快层吸收：临时指令直接路由至零回滚成本的工作上下文 $Z_t$，会话结束即清窗；单次异常报错落入可索引的情景记忆 $\\mathcal{B}_t$，允许单条毫秒级下线而不波及下游技能与权重。",
            onEnter(sim, params) {
              params.mode = "tiered";
              params.tau = 0.60;
              syncDockToggle(0, 0);
              syncDockSlider(0, 0.60, "0.60");
              Object.assign(sim, createBeat2Sim(params));
              sim.curFocus = "tiers";
              sim.userOverride = false;
              injectBeat2Event(sim, 0, params);
            }
          },
          {
            short: "校验晋升：经单测与回归验收才入慢层",
            focus: "promote",
            duration: 7.0,
            caption: "当经验经过外部校验 $B_{\\mathrm{ver}}$ 与下置信晋升门控 $\\tau_{\\mathrm{pro}}$：多情境复验通过的工具链晋升至版本化程序技能库 $\\mathcal{K}_t$；唯有高置信跨域规律才以低秩最小前向 $\\mathrm{KL}$ 缓速巩固进持久权重 $\\theta$，右侧散点沿高泛化前沿分布。",
            onEnter(sim, params) {
              params.mode = "tiered";
              syncDockToggle(0, 0);
              sim.curFocus = "promote";
              sim.userOverride = false;
              sim.stepClock = 0;
              injectBeat2Event(sim, 2, params);
              injectBeat2Event(sim, 3, params);
            }
          },
          {
            short: "反面对照：全量直写权重引发污染与遗忘",
            focus: "poison",
            duration: 7.2,
            caption: "切换至「全量直写权重 $\\theta$」对照：一旦撤去保真门控与分层隔离，未校验噪声样本与瞬时指令直接撞入高回滚成本的 L4 持久权重，散点坠入右下红色污染区，50 条事件内灾难性遗忘风险迅速突破警戒线。",
            onEnter(sim, params) {
              params.mode = "flat";
              syncDockToggle(0, 1);
              sim.curFocus = "poison";
              sim.userOverride = false;
              sim.stepClock = 0;
              for (let k = 0; k < 6; k++) injectBeat2Event(sim, k % 2 === 0 ? 4 : 0, params);
            }
          },
          {
            short: "点击五类事件与阈值自由检验路由边界",
            focus: "free",
            duration: 6.8,
            caption: "自由路由实验：直接点击左侧五张经验事件卡逐条注入观察脉冲路由路径，切换两种写入策略，或拖动晋升阈值 $\\tau_{\\mathrm{pro}}$ 观察慢权重巩固速度与抗污染安全裕度之间的折中。",
            onEnter(sim, params) {
              params.mode = "tiered";
              syncDockToggle(0, 0);
              sim.curFocus = "free";
              sim.userOverride = true;
              sim.stepClock = 0;
              injectBeat2Event(sim, 4, params);
            }
          }
        ],
        controls: [
          {
            id: "mode",
            type: "toggle",
            label: "写入路由策略",
            options: [
              { value: "tiered", label: "四层门控路由" },
              { value: "flat", label: "全量直写权重 $\\theta$" }
            ],
            default: "tiered"
          },
          {
            id: "tau",
            type: "slider",
            label: "晋升阈值 $\\tau_{\\mathrm{pro}}$",
            min: 0.25, max: 0.90, step: 0.05, default: 0.60,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "step10",
            type: "button",
            label: "注入 10 条事件",
            tone: "teal",
            onClick: (p, sim, h) => {
              if (sim) {
                sim.userOverride = true;
                for (let k = 0; k < 10; k++) {
                  injectBeat2Event(sim, pickNextScheduledEvent(sim), p);
                }
              }
              h.rerender();
            }
          },
          {
            id: "resetMem",
            type: "button",
            label: "重置记忆栈",
            onClick: (p, sim, h) => {
              if (sim) {
                Object.assign(sim, createBeat2Sim(p));
                sim.userOverride = true;
              }
              h.rerender();
            }
          }
        ],
        sim: {
          init(params) {
            return createBeat2Sim(params);
          },
          step(sim, dt, params, stepInfo) {
            if (!sim) return;
            const safeDt = Math.min(0.06, Math.max(0.001, dt));
            const focus = (stepInfo && stepInfo.stepFocus) || sim.curFocus || "free";
            sim.stepClock += safeDt;
            sim.packetT = Math.min(1, sim.packetT + safeDt * 1.45);
            sim.stepAcc += safeDt;

            const interval = 0.72;
            if (sim.stepAcc >= interval && sim.n < B2_MAX_EVENTS) {
              sim.stepAcc -= interval;
              if (!sim.userOverride) {
                if (focus === "tiers") {
                  injectBeat2Event(sim, sim.n % 2 === 0 ? 0 : 1, params);
                } else if (focus === "promote") {
                  injectBeat2Event(sim, sim.n % 2 === 0 ? 2 : 3, params);
                } else if (focus === "poison") {
                  injectBeat2Event(sim, sim.n % 3 === 0 ? 4 : pickNextScheduledEvent(sim), params);
                } else {
                  injectBeat2Event(sim, pickNextScheduledEvent(sim), params);
                }
              } else {
                injectBeat2Event(sim, pickNextScheduledEvent(sim), params);
              }
            }
          },
          onParamChange(sim, key, params) {
            if (!sim) return;
            sim.userOverride = true;
            if (key === "tau") {
              const prevEv = sim.activeEventIdx;
              const prevN = Math.max(12, sim.n);
              Object.assign(sim, createBeat2Sim(params));
              while (sim.n < prevN) injectBeat2Event(sim, pickNextScheduledEvent(sim), params);
              sim.activeEventIdx = prevEv;
              sim.lastRoutedTier = resolveTierForEvent(B2_EVENT_TYPES[prevEv], params.tau);
            } else if (key === "mode") {
              sim.packetT = 0;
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
            for (let k = 0; k < 28; k++) injectBeat2Event(sim, pickNextScheduledEvent(sim), params);
            sim.activeEventIdx = 2;
            sim.lastRoutedTier = 2;
            sim.packetT = 0.62;
          }

          const mode = isThumb ? "tiered" : (params.mode || "tiered");
          const isFlat = mode === "flat";
          const tau = clampVal(params.tau || 0.60, 0.25, 0.90);
          const hKey = ctx.hoverKey || null;

          const activeEv = B2_EVENT_TYPES[sim.activeEventIdx] || B2_EVENT_TYPES[0];
          const destTier = isFlat ? 3 : resolveTierForEvent(activeEv, tau);
          const curContam = isFlat ? sim.flatContam : sim.tieredContam;

          const tierColors = [P.teal, P.brand, P.purple, P.gold];
          const tierBgs = [P.tealPale, P.pale, P.purplePale, P.goldPale];
          const tierKeys = ["z", "b", "k", "w"];

          /* ---------- 左侧开放舞台：5 类可点击事件 -> 保真门控 -> 四层回滚记忆栈 ---------- */
          S.richText(g, {
            x: 56, y: 155, w: 530, h: 30,
            text: "按回滚成本分级的四层记忆栈（点击左侧事件注入路由）",
            fontSize: 17.4, weight: 800, color: P.navy
          });
          mathPill(g, S, {
            x: 836, y: 170, w: 184, h: 28, anchor: "end",
            tex: `n = ${sim.n} / ${B2_MAX_EVENTS}\\;\\text{事件}`,
            color: isFlat ? P.red : P.teal,
            bg: isFlat ? P.redPale : P.tealPale,
            fontSize: 12.4
          });

          // 左子栏：5 张可点击到达经验事件卡 (x: 56..266, y: 198..744)
          const evCentersY = [];
          B2_EVENT_TYPES.forEach((ev, ei) => {
            const ey = 198 + ei * 112;
            evCentersY.push(ey + 48);
            const isSel = ei === sim.activeEventIdx;
            const evDest = resolveTierForEvent(ev, tau);
            const isNoise = ev.id === "noise";
            const evCol = isNoise ? P.red : tierColors[Math.max(0, evDest)];
            const evBg = isNoise ? P.redPale : tierBgs[Math.max(0, evDest)];

            const eg = S.el("g");
            eg.appendChild(S.el("rect", {
              x: 56, y: ey, width: 210, height: 96, rx: 11,
              fill: isSel ? evBg : P.white,
              stroke: isSel ? evCol : "#CBD5E1",
              "stroke-width": isSel ? 2.5 : 1.3,
              filter: isSel ? "url(#rlm-shadow)" : undefined
            }));
            // 左侧色条
            eg.appendChild(S.el("rect", {
              x: 56, y: ey, width: 6, height: 96, rx: 3, fill: evCol
            }));
            S.richText(eg, {
              x: 70, y: ey + 10, w: 186, h: 24,
              text: ev.name, fontSize: 14.2, weight: 800, color: P.navy
            });
            S.richText(eg, {
              x: 70, y: ey + 36, w: 186, h: 22,
              text: ev.sub, fontSize: 11.6, weight: 600, color: P.muted
            });
            S.richText(eg, {
              x: 70, y: ey + 64, w: 186, h: 24,
              text: isNoise
                ? `偏置 $\\hat{b}=${ev.bias.toFixed(2)} \\ge b_{\\mathrm{crit}}$`
                : `净益 $${ev.netGain.toFixed(2)}$ · 偏置 $${ev.bias.toFixed(2)}$`,
              fontSize: 11.4, weight: 700, color: evCol
            });

            S.clickable(eg, () => {
              sim.userOverride = true;
              injectBeat2Event(sim, ei, params);
              if (ctx.rerender) ctx.rerender();
            });
            g.appendChild(eg);
          });

          // 中间竖向保真度与晋升门控屏障 (x: 294..352, y: 198..748)
          const gateHot = hKey === "gate";
          g.appendChild(S.el("rect", {
            x: 294, y: 198, width: 58, height: 550, rx: 12,
            fill: isFlat ? P.redPale : (gateHot ? P.tealPale : "#F1F5F9"),
            stroke: isFlat ? P.red : (gateHot ? P.teal : P.brand),
            "stroke-opacity": isFlat ? 0.85 : 0.45,
            "stroke-width": isFlat || gateHot ? 2.0 : 1.3,
            "stroke-dasharray": isFlat ? "6 4" : undefined
          }));
          S.richText(g, {
            x: 297, y: 214, w: 52, h: 64,
            text: isFlat ? "门控关闭" : "保真晋升门控",
            fontSize: 12.2, weight: 800, color: isFlat ? P.red : P.navy, align: "center", lineHeight: 1.35
          });
          S.tex(g, {
            x: 295, y: 294, w: 56, h: 28,
            tex: isFlat ? "w_k \\equiv 1" : "w_k^*",
            fontSize: 13.0, color: isFlat ? P.red : P.brand, align: "center"
          });
          S.tex(g, {
            x: 295, y: 332, w: 56, h: 28,
            tex: isFlat ? "\\text{直通}" : `\\tau=${tau.toFixed(2)}`,
            fontSize: 11.4, color: isFlat ? P.red : P.teal, align: "center"
          });
          // 底部拦截标记槽
          g.appendChild(S.el("rect", {
            x: 299, y: 668, width: 48, height: 68, rx: 8,
            fill: (!isFlat && destTier === -1) ? P.redPale : P.white,
            stroke: (!isFlat && destTier === -1) ? P.red : "#CBD5E1",
            "stroke-width": (!isFlat && destTier === -1) ? 2.0 : 1.1
          }));
          S.richText(g, {
            x: 300, y: 676, w: 46, h: 32,
            text: isFlat ? "未拦截" : "拦截槽",
            fontSize: 10.8, weight: 700, color: isFlat ? P.red : P.slate, align: "center"
          });
          S.tex(g, {
            x: 300, y: 708, w: 46, h: 22,
            tex: isFlat ? "0" : String(sim.blockedCount),
            fontSize: 13.6, color: isFlat ? P.red : P.teal, align: "center"
          });

          // 右子栏：4 层回滚成本记忆栈 (x: 378..836, y: 198..748)
          const tierCentersY = [];
          B2_TIERS.forEach((tr, ti) => {
            const ty = 198 + ti * 142;
            tierCentersY.push(ty + 62);
            const isTarget = destTier === ti;
            const isHover = hKey === tierKeys[ti];
            const poisonedTier4 = isFlat && ti === 3 && (activeEv.id === "noise" || sim.flatNoiseHits > 0);
            const tCol = poisonedTier4 ? P.red : tierColors[ti];
            const tBg = poisonedTier4 ? P.redPale : tierBgs[ti];
            const countVal = isFlat ? (ti === 3 ? sim.flatThetaWrites : 0) : sim.tierCounts[ti];

            const tg = S.el("g", { opacity: (isFlat && ti < 3) ? 0.42 : 1.0 });
            tg.appendChild(S.el("rect", {
              x: 378, y: ty, width: 458, height: 124, rx: 12,
              fill: (isTarget || isHover || poisonedTier4) ? tBg : P.white,
              stroke: (isTarget || isHover || poisonedTier4) ? tCol : "#CBD5E1",
              "stroke-width": (isTarget || isHover || poisonedTier4) ? 2.6 : 1.3
            }));

            // 标题与符号
            S.richText(tg, {
              x: 394, y: ty + 12, w: 230, h: 28,
              text: `${tr.code} · ${tr.name} $${tr.symTex}$`,
              fontSize: 15.8, weight: 800, color: P.navy
            });
            // 右上回滚成本胶囊
            mathPill(tg, S, {
              x: 822, y: ty + 25, w: 194, h: 24, anchor: "end",
              text: tr.rollback, color: tCol, bg: P.white, fontSize: 11.4
            });

            // 中行时间尺度与当前写入计数
            S.richText(tg, {
              x: 394, y: ty + 46, w: 426, h: 22,
              text: `尺度：${tr.scale}   ·   累计写入：$${countVal}$ 条`,
              fontSize: 12.4, weight: 600, color: P.slate
            });

            // 容量占用进度条
            const fillRatio = clampVal(countVal / Math.max(12, sim.n), 0, 1);
            tg.appendChild(S.el("rect", { x: 394, y: ty + 74, width: 424, height: 9, rx: 4.5, fill: "#E2E8F0" }));
            tg.appendChild(S.el("rect", {
              x: 394, y: ty + 74, width: Math.max(countVal > 0 ? 8 : 0, 424 * fillRatio),
              height: 9, rx: 4.5, fill: tCol
            }));

            // 底行状态提示
            let footTxt = "";
            if (isFlat && ti < 3) {
              footTxt = "朴素直写模式已跳过该缓冲层";
            } else if (poisonedTier4 && isTarget) {
              footTxt = "告警：未校验样本直写持久权重，引发全网表征干扰与遗忘";
            } else if (isTarget) {
              footTxt = isFlat ? activeEv.verdictFlat : activeEv.verdictTiered;
            } else {
              footTxt = ti === 0 ? "高速吸收易失信息，零参数扰动"
                : ti === 1 ? "索引检索与 MemRL 效用重排"
                : ti === 2 ? "经验证模块独立封装，按版本切换"
                : "仅允许低频离线巩固与不可变快照链推进";
            }
            S.richText(tg, {
              x: 394, y: ty + 92, w: 426, h: 24,
              text: footTxt, fontSize: 11.6, weight: isTarget ? 700 : 600,
              color: poisonedTier4 ? P.red : (isTarget ? tCol : P.muted)
            });

            S.hoverable(tg, tierKeys[ti], ctx);
            g.appendChild(tg);
          });

          // 绘制动态路由脉冲连线（当前事件 -> 门控 -> 目标层或拦截槽）
          const syEv = evCentersY[sim.activeEventIdx];
          if (destTier === -1 && !isFlat) {
            // 噪声被保真门控拦截到下方拦截槽
            const dRej = `M 266 ${syEv} Q 286 ${syEv} 299 702`;
            g.appendChild(S.el("path", {
              d: dRej, fill: "none", stroke: P.red, "stroke-width": 2.8,
              "stroke-dasharray": "6 4", "marker-end": "url(#arr-red)"
            }));
            const u = clampVal(sim.packetT, 0, 1);
            const bx = (1 - u) * (1 - u) * 266 + 2 * (1 - u) * u * 286 + u * u * 299;
            const by = (1 - u) * (1 - u) * syEv + 2 * (1 - u) * u * syEv + u * u * 702;
            g.appendChild(S.el("circle", { cx: bx, cy: by, r: 6.5, fill: P.red, stroke: P.white, "stroke-width": 2 }));
          } else {
            const tyDest = tierCentersY[Math.max(0, destTier)];
            const routeCol = isFlat ? P.red : tierColors[Math.max(0, destTier)];
            const routeMarker = isFlat ? "arr-red" : ["arr-teal", "arr-brand", "arr-purple", "arr-gold"][Math.max(0, destTier)];
            const dRoute = `M 266 ${syEv} C 316 ${syEv}, 330 ${tyDest}, 376 ${tyDest}`;
            g.appendChild(S.el("path", {
              d: dRoute, fill: "none", stroke: routeCol, "stroke-width": 3.2,
              "marker-end": `url(#${routeMarker})`
            }));
            // 三次贝塞尔曲线上运动的数据包圆点
            const u = clampVal(sim.packetT, 0, 1);
            const m1 = 1 - u;
            const bx = m1 * m1 * m1 * 266 + 3 * m1 * m1 * u * 316 + 3 * m1 * u * u * 330 + u * u * u * 376;
            const by = m1 * m1 * m1 * syEv + 3 * m1 * m1 * u * syEv + 3 * m1 * u * u * tyDest + u * u * u * tyDest;
            g.appendChild(S.el("circle", { cx: bx, cy: by, r: 11, fill: routeCol, "fill-opacity": 0.22 }));
            g.appendChild(S.el("circle", { cx: bx, cy: by, r: 6.2, fill: routeCol, stroke: P.white, "stroke-width": 2 }));
          }

          /* ---------- 中间轻量分隔线 ---------- */
          g.appendChild(S.el("line", {
            x1: 852, y1: 160, x2: 852, y2: 752, stroke: "#E2E8F0", "stroke-width": 1.2
          }));

          /* ---------- 右侧开放舞台：回滚成本-泛化散点图 + 50 事件污染遗忘监测 ---------- */
          S.richText(g, {
            x: 868, y: 155, w: 430, h: 30,
            text: "回滚成本与泛化分布及 $50$ 事件污染监测",
            fontSize: 17.4, weight: 800, color: P.navy
          });
          mathPill(g, S, {
            x: 1548, y: 170, w: 196, h: 28, anchor: "end",
            text: isFlat ? "直写 $\\theta$ 污染急剧攀升" : "分层门控守住低遗忘",
            color: isFlat ? P.red : P.teal,
            bg: isFlat ? P.redPale : P.tealPale,
            fontSize: 12.2
          });

          // 上部：回滚成本 vs 跨任务泛化散点图 (x: 868..1548, y: 198..466)
          g.appendChild(S.el("rect", {
            x: 868, y: 198, width: 680, height: 268, rx: 12,
            fill: P.white, stroke: "#CBD5E1", "stroke-width": 1.3
          }));
          S.richText(g, {
            x: 884, y: 205, w: 340, h: 22,
            text: "写入载体散点：回滚成本 vs 跨任务泛化",
            fontSize: 13.0, weight: 800, color: P.navy
          });
          S.richText(g, {
            x: 1236, y: 205, w: 296, h: 22,
            text: isFlat ? "当前展示：全量直写权重 $\\theta$" : "当前展示：四层门控路由",
            fontSize: 12.0, weight: 700, color: isFlat ? P.red : P.teal, align: "right"
          });

          const spx = 936, spy = 236, spw = 588, sph = 180;
          const sxS = v => spx + clampVal(v, 0, 1) * spw;
          const syS = v => spy + sph - clampVal(v, 0, 1) * sph;

          // 右下红色污染危险区（高回滚成本 + 低泛化）
          g.appendChild(S.el("rect", {
            x: sxS(0.72), y: syS(0.45), width: spw * 0.28, height: sph * 0.45, rx: 8,
            fill: P.redPale, stroke: P.red, "stroke-opacity": 0.45, "stroke-dasharray": "5 3"
          }));
          S.richText(g, {
            x: sxS(0.73), y: syS(0.42), w: spw * 0.26, h: 34,
            text: "未校验直写污染区", fontSize: 11.4, weight: 800, color: P.red, align: "center"
          });

          // 网格线与坐标轴
          [0, 0.5, 1.0].forEach(lv => {
            const yy = syS(lv);
            g.appendChild(S.el("line", { x1: spx, y1: yy, x2: spx + spw, y2: yy, stroke: lv === 0 ? P.slate : "#E2E8F0", "stroke-width": lv === 0 ? 1.5 : 1 }));
            S.mathLabel(g, { x: spx - 8, y: yy, tex: lv.toFixed(1), size: 11.2, color: P.subtle, anchor: "end", w: 36, h: 18 });
          });
          g.appendChild(S.el("line", { x1: spx, y1: spy, x2: spx, y2: spy + sph, stroke: P.slate, "stroke-width": 1.5 }));

          // 4 层理想对角区椭圆标注
          const xTickLabels = ["$Z_t$ 零", "$\\mathcal{B}_t$ 低", "$\\mathcal{K}_t$ 中", "$\\theta$ 极高"];
          B2_TIERS.forEach((tr, ti) => {
            const ex = sxS(tr.cx), ey = syS(tr.cy);
            const hot = hKey === tierKeys[ti];
            g.appendChild(S.el("ellipse", {
              cx: ex, cy: ey, rx: 46, ry: 22,
              fill: tierBgs[ti], "fill-opacity": hot ? 0.92 : 0.65,
              stroke: tierColors[ti], "stroke-width": hot ? 2.2 : 1.2, "stroke-dasharray": "4 3"
            }));
            S.mathLabel(g, {
              x: ex, y: ti === 3 ? ey + 30 : ey - 26,
              tex: tr.symTex, size: 12.2, color: tierColors[ti], w: 42, h: 18
            });
            S.richText(g, {
              x: ex - 42, y: spy + sph + 4, w: 84, h: 20,
              text: xTickLabels[ti], fontSize: 11.2, weight: 700, color: P.muted, align: "center"
            });
          });
          S.richText(g, {
            x: spx + spw / 2 - 120, y: 441, w: 240, h: 20,
            text: "写入回滚成本（对数分级）", fontSize: 12.0, weight: 700, color: P.slate, align: "center"
          });
          S.richText(g, {
            x: 874, y: spy + sph / 2 - 20, w: 44, h: 40,
            text: "泛化收益", fontSize: 11.6, weight: 700, color: P.slate, align: "center", lineHeight: 1.25
          });

          // 绘制当前模式下的已到达事件散点
          const activeScatter = isFlat ? sim.scatterFlat : sim.scatterTiered;
          activeScatter.forEach((pt, pi) => {
            const isLast = pi === activeScatter.length - 1;
            const col = isFlat ? (pt.isPoison ? P.red : P.gold) : tierColors[pt.tier];
            g.appendChild(S.el("circle", {
              cx: sxS(pt.x), cy: syS(pt.y), r: isLast ? 6.2 : 4.2,
              fill: col, "fill-opacity": isLast ? 1.0 : 0.78,
              stroke: P.white, "stroke-width": isLast ? 2.0 : 1.1
            }));
          });

          // 下部：50 事件污染与遗忘风险监测曲线 (x: 868..1548, y: 480..750)
          g.appendChild(S.el("rect", {
            x: 868, y: 480, width: 680, height: 270, rx: 12,
            fill: P.white, stroke: isFlat ? P.red : "#CBD5E1",
            "stroke-opacity": isFlat ? 0.65 : 0.9, "stroke-width": isFlat ? 1.8 : 1.3
          }));
          S.richText(g, {
            x: 884, y: 488, w: 340, h: 22,
            text: "累积记忆污染与灾难性遗忘风险监测",
            fontSize: 13.0, weight: 800, color: P.navy
          });
          // 右上紧凑图例
          g.appendChild(S.el("line", { x1: 1244, y1: 499, x2: 1266, y2: 499, stroke: P.red, "stroke-width": 2.8 }));
          S.richText(g, { x: 1270, y: 489, w: 120, h: 20, text: "全量直写 $\\theta$", fontSize: 11.8, weight: 700, color: P.red });
          g.appendChild(S.el("line", { x1: 1392, y1: 499, x2: 1414, y2: 499, stroke: P.teal, "stroke-width": 3.0 }));
          S.richText(g, { x: 1418, y: 489, w: 118, h: 20, text: "四层门控路由", fontSize: 11.8, weight: 700, color: P.teal });

          const mpx = 936, mpy = 520, mpw = 588, mph = 148;
          const sxM = nv => mpx + (clampVal(nv, 0, B2_MAX_EVENTS) / B2_MAX_EVENTS) * mpw;
          const syM = rv => mpy + mph - clampVal(rv, 0, 1.0) * mph;

          // 40% 灾难性遗忘警戒带
          g.appendChild(S.el("rect", {
            x: mpx, y: mpy, width: mpw, height: syM(0.40) - mpy,
            fill: P.redPale, opacity: 0.45
          }));
          g.appendChild(S.el("line", {
            x1: mpx, y1: syM(0.40), x2: mpx + mpw, y2: syM(0.40),
            stroke: P.red, "stroke-width": 1.3, "stroke-dasharray": "5 4"
          }));
          S.richText(g, {
            x: mpx + mpw - 156, y: syM(0.40) - 20, w: 152, h: 18,
            text: "遗忘污染警戒线 $40\\%$", fontSize: 11.0, weight: 700, color: P.red, align: "right"
          });

          [0, 0.4, 0.8].forEach(lv => {
            const yy = syM(lv);
            g.appendChild(S.el("line", { x1: mpx, y1: yy, x2: mpx + mpw, y2: yy, stroke: lv === 0 ? P.slate : "#E2E8F0", "stroke-width": lv === 0 ? 1.4 : 1 }));
            S.mathLabel(g, { x: mpx - 8, y: yy, tex: `${Math.round(lv * 100)}\\%`, size: 11.0, color: P.subtle, anchor: "end", w: 42, h: 18 });
          });
          [0, 10, 20, 30, 40, 50].forEach(nv => {
            const xx = sxM(nv);
            g.appendChild(S.el("line", { x1: xx, y1: mpy, x2: xx, y2: mpy + mph, stroke: nv === 0 ? P.slate : "#F1F5F9", "stroke-width": nv === 0 ? 1.4 : 1 }));
            S.mathLabel(g, { x: xx, y: mpy + mph + 13, tex: String(nv), size: 11.0, color: P.subtle, w: 30, h: 18 });
          });

          // 两条污染风险演化曲线
          if (sim.hist.length >= 2) {
            const dFlat = sim.hist.map((h, i) => `${i === 0 ? "M" : "L"} ${sxM(h.n).toFixed(1)} ${syM(h.fContam).toFixed(1)}`).join(" ");
            const dTier = sim.hist.map((h, i) => `${i === 0 ? "M" : "L"} ${sxM(h.n).toFixed(1)} ${syM(h.tContam).toFixed(1)}`).join(" ");
            g.appendChild(S.el("path", {
              d: dFlat, fill: "none", stroke: P.red,
              "stroke-width": isFlat ? 3.4 : 2.1, "stroke-opacity": isFlat ? 1.0 : 0.55,
              "stroke-dasharray": isFlat ? undefined : "6 4"
            }));
            g.appendChild(S.el("path", {
              d: dTier, fill: "none", stroke: P.teal,
              "stroke-width": isFlat ? 2.1 : 3.4, "stroke-opacity": isFlat ? 0.55 : 1.0
            }));
            const lastH = sim.hist[sim.hist.length - 1];
            g.appendChild(S.el("circle", { cx: sxM(lastH.n), cy: syM(lastH.fContam), r: isFlat ? 5.2 : 3.6, fill: P.red, stroke: P.white, "stroke-width": 1.6 }));
            g.appendChild(S.el("circle", { cx: sxM(lastH.n), cy: syM(lastH.tContam), r: isFlat ? 3.6 : 5.2, fill: P.teal, stroke: P.white, "stroke-width": 1.6 }));
          }

          // 底部 3 项实时 KPI 胶囊 (y: 702..740)
          const kpis = [
            {
              x: 884, w: 210,
              text: `当前污染风险：$${(curContam * 100).toFixed(0)}\\%$`,
              col: curContam > 0.35 ? P.red : P.teal, bg: curContam > 0.35 ? P.redPale : P.tealPale
            },
            {
              x: 1104, w: 204,
              text: isFlat ? `噪声击中 $\\theta$：$${sim.flatNoiseHits}$ 次` : `门控拦截噪声：$${sim.blockedCount}$ 次`,
              col: isFlat ? P.red : P.brand, bg: isFlat ? P.redPale : P.pale
            },
            {
              x: 1318, w: 214,
              text: `慢权重 $\\theta$ 写入：$${isFlat ? sim.flatThetaWrites : sim.tierCounts[3]}$ 次`,
              col: isFlat ? P.red : P.gold, bg: isFlat ? P.redPale : P.goldPale
            }
          ];
          kpis.forEach(kp => {
            mathPill(g, S, {
              x: kp.x, y: 721, w: kp.w, h: 30, anchor: "start",
              text: kp.text, color: kp.col, bg: kp.bg, fontSize: 12.0
            });
          });

          /* ---------- 底部联动 KaTeX 公式条 (y: 772..832) ---------- */
          S.linkedEq(g, {
            x: 56, y: 772, w: 1492, h: 60, fontSize: 15.2, ctx,
            tokens: [
              { tex: "\\mathrm{Cost}(Z_t)=0", key: "z", color: P.teal, bg: P.tealPale, w: 148 },
              { tex: "<", w: 26 },
              { tex: "\\mathrm{Cost}(\\mathcal{B}_t)", key: "b", color: P.brand, bg: P.pale, w: 112 },
              { tex: "<", w: 26 },
              { tex: "\\mathrm{Cost}(\\mathcal{K}_t)", key: "k", color: P.purple, bg: P.purplePale, w: 112 },
              { tex: "\\ll", w: 30 },
              { tex: "\\mathrm{Cost}(\\theta)", key: "w", color: P.gold, bg: P.goldPale, w: 102 },
              { text: "·", w: 28 },
              { tex: "w_k^* = \\frac{\\max(0,\\,\\nu - \\lambda_{\\mathrm{bias}}\\hat{b}_k)}{\\sigma_k^2}", key: "gate", color: P.navy, bg: "#F1F5F9", w: 286 }
            ]
          });
        }
      },

      /* ====================================================================
         节拍 3（证明）：Ashby 必要多样性律 (24T12 精确条件式) 与多尺度稳态
         ==================================================================== */
      {
        tag: "证明",
        shortTitle: "Ashby 律与多尺度稳态",
        title: "$\\mathrm{Ashby}$ 必要多样性律（$24\\mathrm{T}12$ 精确条件式）与多尺度稳态",
        core: "由 $24\\mathrm{T}12$ 得 $H(O) \\ge H(D) - H(R) - H(D\\mid O,R)$，且双尺度稳态需 $\\beta_{\\mathrm{slow}}\\ll\\alpha_{\\mathrm{fast}}$ 与 $\\mathrm{Schur}$ 补稳定",
        caption: "左侧拖动扰动熵 $H(D)$ 与调节器多样性 $H(R)$ 手柄，直接验证 $24\\mathrm{T}12$ 信息论不可达底板；右侧在二维多尺度稳定平面上拖动 $(\\alpha_{\\mathrm{fast}}, \\beta_{\\mathrm{slow}})$ 检验慢权重追逐快噪声引发的共振漂移边界。",
        steps: [
          {
            short: "香农熵链式法则锁定 $24\\mathrm{T}12$ 输出下界",
            focus: "ashby",
            duration: 7.2,
            caption: "先看左侧 $24\\mathrm{T}12$ 信息论证明：由 $H(D)\\le H(D,O,R)=H(O)+H(R\\mid O)+H(D\\mid O,R)$ 及 $H(R\\mid O)\\le H(R)$，立刻导出 $H(O)\\ge H(D)-H(R)-H(D\\mid O,R)$。当 $H(D)=6.0\\,\\mathrm{bit}$、$H(R)=3.0\\,\\mathrm{bit}$ 且无被动合并时，输出熵绝不可低于 $3.0\\,\\mathrm{bit}$ 禁区。",
            onEnter(sim, params) {
              sim.curFocus = "ashby";
              sim.userOverride = false;
              sim.stepClock = 0;
              params.hd = 6.0;
              params.hr = 3.0;
              params.hdor = 0.0;
              sim.dispHd = 6.0;
              sim.dispHr = 3.0;
              sim.dispHdor = 0.0;
              syncDockSlider(0, 6.0, "6.0 bit");
              syncDockSlider(1, 3.0, "3.0 bit");
              syncDockSlider(2, 0.0, "0.0 bit");
            }
          },
          {
            short: "扩增分层调节多样性或被动吸收跨越安全线",
            focus: "variety",
            duration: 7.0,
            caption: "抬升调节器多样性 $H(R)$ 从 $3.0\\,\\mathrm{bit}$ 增至 $5.0\\,\\mathrm{bit}$（依托四层记忆分解突破单层慢网容量瓶颈），残余输出下界 $H_{\\min}(O)$ 降至 $1.0\\,\\mathrm{bit} \\le H_{\\max}$，系统跨入安全稳态区；若存在物理被动吸收 $H(D\\mid O,R)>0$ 亦可同步放宽下界。",
            onEnter(sim, params) {
              sim.curFocus = "variety";
              sim.userOverride = false;
              sim.stepClock = 0;
              params.hd = 6.0;
              params.hr = 3.0;
              params.hdor = 0.0;
              sim.dispHd = 6.0;
              sim.dispHr = 3.0;
              sim.dispHdor = 0.0;
              syncDockSlider(0, 6.0, "6.0 bit");
              syncDockSlider(1, 3.0, "3.0 bit");
              syncDockSlider(2, 0.0, "0.0 bit");
            }
          },
          {
            short: "双时间尺度稳定平面：慢权重追逐快噪声致共振",
            focus: "timescale",
            duration: 7.2,
            caption: "转向右侧二维双时间尺度稳定平面：即便连续 $\\mathrm{Schur}$ 补满足稳定，若慢层更新步长 $\\beta_{\\mathrm{slow}}$ 过大去追逐快层噪声（红区 $\\rho(J)\\ge 1$），慢权重立即发生共振漂移；将 $\\beta_{\\mathrm{slow}}/\\alpha_{\\mathrm{fast}}$ 压回青色解耦稳态区后，耦合轨迹迅速收敛。",
            onEnter(sim, params) {
              sim.curFocus = "timescale";
              sim.userOverride = false;
              sim.stepClock = 0;
              params.hd = 6.0;
              params.hr = 5.0;
              params.hdor = 0.0;
              sim.dispHd = 6.0;
              sim.dispHr = 5.0;
              sim.dispHdor = 0.0;
              sim.alphaFast = 0.65;
              sim.betaSlow = 0.44;
              params.ratio = 0.68;
              syncDockSlider(1, 5.0, "5.0 bit");
              syncDockSlider(3, 0.68, "0.68");
            }
          },
          {
            short: "拖动熵柱手柄与二维稳定点自由验证边界",
            focus: "free",
            duration: 6.8,
            caption: "自由验证模式：上下拖动左侧 $H(D)$ 与 $H(R)$ 柱顶手柄检验 $24\\mathrm{T}12$ 熵平衡，或直接在右侧二维稳定平面上拖动 $(\\alpha_{\\mathrm{fast}},\\beta_{\\mathrm{slow}})$ 观察谱半径 $\\rho(J)$ 与快慢耦合轨线的实时相变。",
            onEnter(sim, params) {
              sim.curFocus = "free";
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.alphaFast = 0.65;
              sim.betaSlow = 0.10;
              params.ratio = 0.15;
              syncDockSlider(3, 0.15, "0.15");
            }
          }
        ],
        controls: [
          {
            id: "hd",
            type: "slider",
            label: "扰动熵 $H(D)$",
            min: 2.0, max: 7.5, step: 0.5, default: 6.0,
            format: v => `${Number(v).toFixed(1)} bit`
          },
          {
            id: "hr",
            type: "slider",
            label: "调节熵 $H(R)$",
            min: 0.5, max: 7.0, step: 0.5, default: 3.0,
            format: v => `${Number(v).toFixed(1)} bit`
          },
          {
            id: "hdor",
            type: "slider",
            label: "被动合并 $H(D\\mid O,R)$",
            min: 0.0, max: 3.0, step: 0.5, default: 0.0,
            format: v => `${Number(v).toFixed(1)} bit`
          },
          {
            id: "ratio",
            type: "slider",
            label: "慢快步长比 $\\beta_{\\mathrm{slow}}/\\alpha_{\\mathrm{fast}}$",
            min: 0.05, max: 0.90, step: 0.05, default: 0.15,
            format: v => Number(v).toFixed(2)
          }
        ],
        sim: {
          init(params) {
            const af = 0.65;
            const bs = clampVal(af * (params.ratio || 0.15), 0.02, 0.68);
            return {
              dispHd: params.hd || 6.0,
              dispHr: params.hr || 3.0,
              dispHdor: params.hdor || 0.0,
              alphaFast: af,
              betaSlow: bs,
              stepClock: 0,
              curFocus: "ashby",
              userOverride: false
            };
          },
          step(sim, dt, params, stepInfo) {
            if (!sim) return;
            const safeDt = Math.min(0.06, Math.max(0.001, dt));
            const focus = (stepInfo && stepInfo.stepFocus) || sim.curFocus || "free";
            sim.stepClock += safeDt;

            if (!sim.userOverride) {
              if (focus === "variety") {
                const u = clampVal((sim.stepClock - 0.5) / 4.4, 0, 1);
                const ease = 1 - Math.pow(1 - u, 3);
                const tgtHr = 3.0 + 2.0 * ease;
                sim.dispHr = tgtHr;
                const snapped = Math.round(tgtHr * 2) / 2;
                if (Math.abs(params.hr - snapped) >= 0.5) {
                  params.hr = snapped;
                  syncDockSlider(1, snapped, `${snapped.toFixed(1)} bit`);
                }
              } else if (focus === "timescale") {
                // 先在红区共振停留 2.2s，再平滑降回青色稳定解耦区
                const u = clampVal((sim.stepClock - 2.0) / 3.6, 0, 1);
                const ease = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
                sim.alphaFast = 0.65;
                sim.betaSlow = 0.44 - (0.44 - 0.09) * ease;
                const ratioSnap = Math.round(clampVal(sim.betaSlow / sim.alphaFast, 0.05, 0.90) * 20) / 20;
                if (Math.abs(params.ratio - ratioSnap) >= 0.05) {
                  params.ratio = ratioSnap;
                  syncDockSlider(3, ratioSnap, ratioSnap.toFixed(2));
                }
              } else {
                sim.dispHd += (params.hd - sim.dispHd) * Math.min(1, safeDt * 7);
                sim.dispHr += (params.hr - sim.dispHr) * Math.min(1, safeDt * 7);
                sim.dispHdor += (params.hdor - sim.dispHdor) * Math.min(1, safeDt * 7);
              }
            } else {
              sim.dispHd += (params.hd - sim.dispHd) * Math.min(1, safeDt * 9);
              sim.dispHr += (params.hr - sim.dispHr) * Math.min(1, safeDt * 9);
              sim.dispHdor += (params.hdor - sim.dispHdor) * Math.min(1, safeDt * 9);
            }
          },
          onParamChange(sim, key, params) {
            if (!sim) return;
            sim.userOverride = true;
            if (key === "hd") sim.dispHd = params.hd;
            if (key === "hr") sim.dispHr = params.hr;
            if (key === "hdor") sim.dispHdor = params.hdor;
            if (key === "ratio") {
              sim.betaSlow = clampVal(sim.alphaFast * params.ratio, 0.02, 0.68);
            }
          }
        },
        render(g, progress, params, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const isThumb = !!ctx.isThumbnail;
          const sim = ctx.sim || { dispHd: 6.0, dispHr: 4.5, dispHdor: 0.5, alphaFast: 0.65, betaSlow: 0.11, curFocus: "free" };
          const stepFocus = isThumb ? "free" : (ctx.stepFocus || sim.curFocus || "free");
          const hKey = ctx.hoverKey || null;

          const HD = isThumb ? 6.0 : clampVal(sim.dispHd, 2.0, 7.5);
          const HR = isThumb ? 4.5 : clampVal(sim.dispHr, 0.5, 7.0);
          const HDOR = isThumb ? 0.5 : clampVal(sim.dispHdor, 0.0, 3.0);
          const HminO = Math.max(0, HD - HR - HDOR);
          const isSafe = HminO <= B3_H_MAX + 1e-6;

          const af = isThumb ? 0.65 : clampVal(sim.alphaFast, 0.10, 0.95);
          const bs = isThumb ? 0.11 : clampVal(sim.betaSlow, 0.02, 0.68);
          const dyn = analyzeTwoTimescale(af, bs);

          const isLeftStep = stepFocus === "ashby" || stepFocus === "variety";
          const isRightStep = stepFocus === "timescale";
          const leftOp = isRightStep ? 0.50 : 1.0;
          const rightOp = isLeftStep ? 0.50 : 1.0;

          /* ---------- 左侧开放舞台：24T12 精确条件式熵平衡交互证明 ---------- */
          const lg = S.el("g", { opacity: leftOp });
          g.appendChild(lg);

          S.richText(lg, {
            x: 56, y: 155, w: 480, h: 30,
            text: "$\\mathrm{Ashby}$ 必要多样性律信息论熵平衡（$24\\mathrm{T}12$）",
            fontSize: 17.4, weight: 800, color: P.navy
          });
          mathPill(lg, S, {
            x: 788, y: 170, w: 204, h: 28, anchor: "end",
            text: isSafe ? "满足安全上限 $H_{\\max}$" : `超出上限 $+${(HminO - B3_H_MAX).toFixed(1)}\\,\\mathrm{bit}$`,
            color: isSafe ? P.green : P.red,
            bg: isSafe ? P.greenPale : P.redPale,
            fontSize: 12.2
          });

          // 顶部：精确链式法则推导框 (x: 56..788, y: 196..260)
          lg.appendChild(S.el("rect", {
            x: 56, y: 196, width: 732, height: 64, rx: 10,
            fill: P.mathWhisper, stroke: P.brand, "stroke-opacity": 0.42, "stroke-width": 1.3
          }));
          S.tex(lg, {
            x: 68, y: 200, w: 708, h: 26,
            tex: "H(D) \\le H(D,R) = H(D,O,R) = H(O) + H(R \\mid O) + H(D \\mid O,R)",
            fontSize: 13.8, color: P.slate, align: "center"
          });
          S.tex(lg, {
            x: 68, y: 228, w: 708, h: 28,
            tex: "H(R\\mid O)\\le H(R) \\;\\Longrightarrow\\; H(O) \\ge H(D) - H(R) - H(D \\mid O,R)",
            fontSize: 14.8, color: P.brand, align: "center"
          });

          // 中部：可拖动香农熵堆叠柱状图 (x: 56..788, y: 272..622)
          lg.appendChild(S.el("rect", {
            x: 56, y: 272, width: 732, height: 350, rx: 12,
            fill: P.white, stroke: "#CBD5E1", "stroke-width": 1.3
          }));
          S.richText(lg, {
            x: 74, y: 279, w: 492, h: 22,
            text: "拖动 $H(D)$ 与 $H(R)$ 柱顶手柄：验证 $H(O)$ 不可击穿理论底板",
            fontSize: 12.8, weight: 700, color: P.navy
          });
          mathPill(lg, S, {
            x: 774, y: 290, w: 168, h: 22, anchor: "end",
            text: `安全上限 $H_{\\max}=${B3_H_MAX.toFixed(1)}\\,\\mathrm{bit}$`,
            color: P.teal, bg: P.tealPale, fontSize: 11.2, dashed: true
          });

          const ex = 116, ey = 312, ew = 648, eh = 258;
          const eMax = 8.0;
          const syE = bv => ey + eh - (clampVal(bv, 0, eMax) / eMax) * eh;

          // Y 轴刻度网格 (0..8 bit)
          [0, 2, 4, 6, 8].forEach(lv => {
            const yy = syE(lv);
            lg.appendChild(S.el("line", {
              x1: ex, y1: yy, x2: ex + ew, y2: yy,
              stroke: lv === 0 ? P.slate : "#E2E8F0", "stroke-width": lv === 0 ? 1.6 : 1
            }));
            S.mathLabel(lg, { x: ex - 8, y: yy, tex: `${lv}`, size: 11.6, color: P.subtle, anchor: "end", w: 32, h: 18 });
          });
          lg.appendChild(S.el("line", { x1: ex, y1: ey, x2: ex, y2: ey + eh, stroke: P.slate, "stroke-width": 1.6 }));
          S.mathLabel(lg, { x: 82, y: ey + 10, tex: "\\mathrm{bit}", size: 11.8, color: P.muted, w: 38, h: 18 });

          // 安全目标上限虚线 H_max = 1.5 bit（紧凑标签置于左端空隙，绝不遮挡柱体）
          const ySafe = syE(B3_H_MAX);
          lg.appendChild(S.el("line", {
            x1: ex, y1: ySafe, x2: ex + ew, y2: ySafe,
            stroke: P.teal, "stroke-width": 1.8, "stroke-dasharray": "6 4"
          }));
          S.mathLabel(lg, {
            x: ex + 4, y: ySafe - 11, tex: "H_{\\max}",
            size: 11.2, color: P.teal, anchor: "start", w: 42, h: 18
          });

          // 柱 1：外部扰动熵 H(D) (x: 164..268, center 216)
          const c1X = 164, cW = 104;
          const yHD = syE(HD);
          const hdHot = hKey === "hd";
          lg.appendChild(S.el("rect", {
            x: c1X, y: yHD, width: cW, height: Math.max(2, ey + eh - yHD), rx: 7,
            fill: P.redPale, stroke: P.red, "stroke-width": hdHot ? 3.0 : 2.2
          }));
          S.mathLabel(lg, {
            x: c1X + cW / 2, y: Math.min(ey + eh - 18, (yHD + ey + eh) / 2),
            tex: `${HD.toFixed(1)}\\,\\mathrm{bit}`, size: 13.8, color: P.red, w: 78, h: 22
          });
          S.mathLabel(lg, { x: c1X + cW / 2, y: ey + eh + 20, tex: "H(D)\\;\\text{扰动}", size: 12.6, color: P.navy, w: 108, h: 22 });

          // 可拖动 H(D) 手柄
          S.draggable(lg, {
            id: "ch24-b3-hd",
            x: c1X + cW / 2, y: yHD, r: 11,
            color: P.red,
            pulse: !isThumb && (stepFocus === "ashby" || stepFocus === "free"),
            ctx,
            onDrag(_svgX, svgY) {
              const frac = clampVal((ey + eh - svgY) / eh, 0, 1);
              const raw = clampVal(frac * eMax, 2.0, 7.5);
              const snapped = Math.round(raw * 2) / 2;
              params.hd = snapped;
              sim.dispHd = snapped;
              sim.userOverride = true;
              syncDockSlider(0, snapped, `${snapped.toFixed(1)} bit`);
            }
          });

          // 柱 2：调节吸收 + 被动合并 + 残余预算堆叠柱 (x: 374..486, center 430)
          const c2X = 374, c2W = 112;
          const hrDraw = Math.min(eMax, HR);
          const hdorDraw = Math.min(Math.max(0, eMax - hrDraw), HDOR);
          const yHR = syE(hrDraw);
          const yHRplusP = syE(hrDraw + hdorDraw);

          // 底层：主动调节熵 H(R)
          const hrHot = hKey === "hr";
          lg.appendChild(S.el("rect", {
            x: c2X, y: yHR, width: c2W, height: Math.max(2, ey + eh - yHR), rx: 6,
            fill: P.pale, stroke: P.brand, "stroke-width": hrHot ? 3.0 : 2.2
          }));
          if (ey + eh - yHR > 26) {
            S.mathLabel(lg, {
              x: c2X + c2W / 2, y: (yHR + ey + eh) / 2,
              tex: `H(R)=${HR.toFixed(1)}`, size: 12.4, color: P.brand, w: 98, h: 22
            });
          }

          // 中层：被动合并项 H(D|O,R)
          if (HDOR > 0.01) {
            const hdorHot = hKey === "hdor";
            lg.appendChild(S.el("rect", {
              x: c2X, y: yHRplusP, width: c2W, height: Math.max(4, yHR - yHRplusP), rx: 4,
              fill: P.goldPale, stroke: P.gold, "stroke-width": hdorHot ? 2.8 : 1.8
            }));
            if (yHR - yHRplusP > 20) {
              S.mathLabel(lg, {
                x: c2X + c2W / 2, y: (yHR + yHRplusP) / 2,
                tex: `+${HDOR.toFixed(1)}`, size: 11.8, color: P.gold, w: 68, h: 18
              });
            }
          }

          // 顶层残余缺口（若 HD > HR + HDOR）
          if (HminO > 0.01) {
            lg.appendChild(S.el("rect", {
              x: c2X, y: yHD, width: c2W, height: Math.max(4, yHRplusP - yHD), rx: 5,
              fill: "rgba(239,68,68,0.16)", stroke: P.red, "stroke-width": 1.6, "stroke-dasharray": "5 3"
            }));
            if (yHRplusP - yHD > 22) {
              S.mathLabel(lg, {
                x: c2X + c2W / 2, y: (yHD + yHRplusP) / 2,
                tex: `\\text{缺口 } ${HminO.toFixed(1)}`, size: 11.8, color: P.red, w: 94, h: 20
              });
            }
          }
          // 水平参考虚线从柱 1 顶连至柱 2 顶
          lg.appendChild(S.el("line", {
            x1: c1X + cW, y1: yHD, x2: c2X, y2: yHD,
            stroke: P.red, "stroke-width": 1.3, "stroke-dasharray": "4 4", opacity: 0.65
          }));
          S.mathLabel(lg, { x: c2X + c2W / 2, y: ey + eh + 20, tex: "H(R)+H(D\\mid O,R)", size: 12.2, color: P.navy, w: 146, h: 22 });

          // 可拖动 H(R) 手柄
          S.draggable(lg, {
            id: "ch24-b3-hr",
            x: c2X + c2W / 2, y: yHR, r: 11.5,
            color: P.brand,
            pulse: !isThumb && (stepFocus === "variety" || stepFocus === "free"),
            ctx,
            onDrag(_svgX, svgY) {
              const frac = clampVal((ey + eh - svgY) / eh, 0, 1);
              const raw = clampVal(frac * eMax, 0.5, 7.0);
              const snapped = Math.round(raw * 2) / 2;
              params.hr = snapped;
              sim.dispHr = snapped;
              sim.userOverride = true;
              syncDockSlider(1, snapped, `${snapped.toFixed(1)} bit`);
            }
          });

          // 柱 3：输出熵下界 H(O) >= HminO 与不可达禁区 (x: 590..704, center 647)
          const c3X = 590, c3W = 114;
          const yFloor = syE(HminO);
          const hoHot = hKey === "ho";
          const floorCol = isSafe ? P.green : P.red;
          const floorBg = isSafe ? P.greenPale : P.redPale;

          // 不可达禁区矩形 [0 .. HminO]
          if (HminO > 0.01) {
            lg.appendChild(S.el("rect", {
              x: c3X, y: yFloor, width: c3W, height: Math.max(4, ey + eh - yFloor), rx: 6,
              fill: floorBg, stroke: floorCol, "stroke-width": hoHot ? 3.0 : 2.2
            }));
            // 禁区斜纹提示“不可击穿”
            for (let syLine = yFloor + 12; syLine < ey + eh - 4; syLine += 14) {
              lg.appendChild(S.el("line", {
                x1: c3X + 4, y1: syLine, x2: c3X + c3W - 4, y2: syLine - 8,
                stroke: floorCol, "stroke-opacity": 0.22, "stroke-width": 1.3
              }));
            }
          }
          // 顶部理论底板横梁 + 向上可行箭头
          lg.appendChild(S.el("line", {
            x1: c3X - 8, y1: yFloor, x2: c3X + c3W + 8, y2: yFloor,
            stroke: floorCol, "stroke-width": 3.4
          }));
          const arrowTopY = Math.max(ey + 18, yFloor - 48);
          S.arrow(lg, {
            x1: c3X + c3W / 2, y1: yFloor - 2, x2: c3X + c3W / 2, y2: arrowTopY,
            color: floorCol, width: 2.4, marker: isSafe ? "arr-green" : "arr-red"
          });
          mathPill(lg, S, {
            x: c3X + c3W / 2, y: Math.max(ey + 14, arrowTopY - 14), w: 126, h: 24, anchor: "middle",
            tex: `H(O) \\ge ${HminO.toFixed(1)}`,
            color: floorCol, bg: P.white, fontSize: 12.2
          });
          if (ey + eh - yFloor > 24) {
            S.richText(lg, {
              x: c3X + 4, y: (yFloor + ey + eh) / 2 - 10, w: c3W - 8, h: 22,
              text: "不可达禁区", fontSize: 11.4, weight: 800, color: floorCol, align: "center"
            });
          }
          S.mathLabel(lg, { x: c3X + c3W / 2, y: ey + eh + 20, tex: "H(O)\\;\\text{下界}", size: 12.6, color: P.navy, w: 112, h: 22 });

          // 底部：四层调节多样性分配条与被动缓冲说明 (x: 56..788, y: 634..752)
          lg.appendChild(S.el("rect", {
            x: 56, y: 634, width: 732, height: 118, rx: 12,
            fill: "#F8FAFC", stroke: "#CBD5E1", "stroke-width": 1.2
          }));
          S.richText(lg, {
            x: 74, y: 642, w: 470, h: 22,
            text: `总调节多样性 $H(R) = ${HR.toFixed(1)}\\,\\mathrm{bit}$ 的四层记忆分解（单层慢网容量上限约 $2.5\\,\\mathrm{bit}$）`,
            fontSize: 12.4, weight: 800, color: P.navy
          });
          S.richText(lg, {
            x: 548, y: 642, w: 224, h: 22,
            text: HDOR > 0 ? `被动合并贡献 $${HDOR.toFixed(1)}\\,\\mathrm{bit}$` : "当前单射：$H(D\\mid O,R)=0$",
            fontSize: 11.8, weight: 700, color: HDOR > 0 ? P.gold : P.slate, align: "right"
          });

          // 4 段堆叠横条 (x: 74..770, w: 696, max 7.0 bit)
          const bX0 = 74, bW = 696, bY = 674, bH = 26;
          lg.appendChild(S.el("rect", { x: bX0, y: bY, width: bW, height: bH, rx: 6, fill: "#E2E8F0" }));
          const tierShares = [
            { f: 0.34, col: P.teal,   lbl: "Z_t" },
            { f: 0.22, col: P.brand,  lbl: "\\mathcal{B}_t" },
            { f: 0.26, col: P.purple, lbl: "\\mathcal{K}_t" },
            { f: 0.18, col: P.gold,   lbl: "\\theta" }
          ];
          let runX = bX0;
          tierShares.forEach(ts => {
            const segW = (HR * ts.f / 7.0) * bW;
            if (segW > 2) {
              lg.appendChild(S.el("rect", {
                x: runX, y: bY, width: segW, height: bH, rx: 3, fill: ts.col
              }));
              if (segW > 46) {
                S.tex(lg, {
                  x: runX, y: bY + 2, w: segW, h: bH - 4,
                  tex: ts.lbl, fontSize: 11.4, color: P.white, align: "center"
                });
              }
              runX += segW;
            }
          });
          // 单层慢网容量上限虚线 (2.5 bit)
          const capX = bX0 + (2.5 / 7.0) * bW;
          lg.appendChild(S.el("line", {
            x1: capX, y1: bY - 4, x2: capX, y2: bY + bH + 4,
            stroke: P.red, "stroke-width": 2.0, "stroke-dasharray": "4 3"
          }));
          S.richText(lg, {
            x: 74, y: 710, w: 696, h: 34,
            text: "仅靠单层慢权重受容量与遗忘约束难以覆盖高熵扰动 $H(D)$；四层分层记忆借快环吸收高频变化，将有效调节熵扩展至覆盖 $H(D)-H_{\\max}$。",
            fontSize: 12.0, weight: 600, color: P.slate, lineHeight: 1.3
          });

          /* ---------- 中间轻量分隔线 ---------- */
          g.appendChild(S.el("line", {
            x1: 804, y1: 160, x2: 804, y2: 752, stroke: "#E2E8F0", "stroke-width": 1.2
          }));

          /* ---------- 右侧开放舞台：二维多尺度稳定平面 + 实时耦合轨线 ---------- */
          const rg = S.el("g", { opacity: rightOp });
          g.appendChild(rg);

          S.richText(rg, {
            x: 820, y: 155, w: 460, h: 30,
            text: "二维双时间尺度稳定平面（拖动蓝点检验共振边界）",
            fontSize: 17.4, weight: 800, color: P.navy
          });
          mathPill(rg, S, {
            x: 1548, y: 170, w: 200, h: 28, anchor: "end",
            tex: `\\rho(J) = ${dyn.rho.toFixed(2)}\\;${dyn.stable ? "< 1" : "\\ge 1"}`,
            color: dyn.stable ? P.teal : P.red,
            bg: dyn.stable ? P.tealPale : P.redPale,
            fontSize: 12.4
          });

          // 上部：二维稳定平面 (x: 820..1548, y: 196..514)
          const stabHot = hKey === "stab";
          rg.appendChild(S.el("rect", {
            x: 820, y: 196, width: 728, height: 318, rx: 12,
            fill: P.white, stroke: stabHot ? P.brand : (dyn.stable ? "#CBD5E1" : P.red),
            "stroke-width": stabHot || !dyn.stable ? 1.8 : 1.3
          }));
          S.richText(rg, {
            x: 838, y: 203, w: 420, h: 22,
            text: "快层步长 $\\alpha_{\\mathrm{fast}}$ 与慢层步长 $\\beta_{\\mathrm{slow}}$ 耦合相图",
            fontSize: 13.0, weight: 800, color: P.navy
          });
          S.tex(rg, {
            x: 1268, y: 202, w: 264, h: 24,
            tex: `\\varepsilon = \\frac{\\beta_{\\mathrm{slow}}}{\\alpha_{\\mathrm{fast}}} = ${dyn.eps.toFixed(2)}`,
            fontSize: 12.8, color: dyn.stable ? P.teal : P.red, align: "right"
          });

          const plx = 894, ply = 234, plw = 626, plh = 228;
          const afMin = 0.10, afMax = 0.95, bsMin = 0.02, bsMax = 0.68;
          const sxP = a => plx + ((clampVal(a, afMin, afMax) - afMin) / (afMax - afMin)) * plw;
          const syP = b => ply + plh - ((clampVal(b, bsMin, bsMax) - bsMin) / (bsMax - bsMin)) * plh;

          // 解析计算稳定边界曲线 β*(α) = α / (5.84 α - 1)
          const bndPts = [];
          const aCritStart = 1 / (B3_C2_PLUS_1 - 1 / bsMax); // β*(α) = bsMax 处
          const NBND = 60;
          for (let i = 0; i <= NBND; i++) {
            const av = aCritStart + ((afMax - aCritStart) * i) / NBND;
            const bv = clampVal(av / (B3_C2_PLUS_1 * av - 1), bsMin, bsMax);
            bndPts.push([sxP(av), syP(bv)]);
          }

          // 绿色/青色稳定区填充（整图底色）+ 红色上方共振发散区多边形
          rg.appendChild(S.el("rect", {
            x: plx, y: ply, width: plw, height: plh, fill: P.tealPale, opacity: 0.72
          }));
          const unstablePoly = [
            `M ${bndPts[0][0].toFixed(1)} ${ply.toFixed(1)}`,
            ...bndPts.map(pt => `L ${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`),
            `L ${(plx + plw).toFixed(1)} ${ply.toFixed(1)}`,
            "Z"
          ].join(" ");
          rg.appendChild(S.el("path", { d: unstablePoly, fill: P.redPale, opacity: 0.88 }));

          // 稳定临界曲线 ρ(J) = 1
          const bndLine = bndPts.map((pt, i) => `${i === 0 ? "M" : "L"} ${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`).join(" ");
          rg.appendChild(S.el("path", { d: bndLine, fill: "none", stroke: P.red, "stroke-width": 2.6 }));

          // 推荐时间尺度分离线 β = 0.25 α
          rg.appendChild(S.el("line", {
            x1: sxP(0.10), y1: syP(0.025), x2: sxP(0.95), y2: syP(0.2375),
            stroke: P.teal, "stroke-width": 1.6, "stroke-dasharray": "6 4"
          }));

          // 区域语义标签（置于大片空旷区，零重叠）
          mathPill(rg, S, {
            x: sxP(0.68), y: syP(0.58), w: 210, h: 26, anchor: "middle",
            text: "共振漂移失稳区 $\\rho(J) \\ge 1$",
            color: P.red, bg: P.white, fontSize: 11.8
          });
          mathPill(rg, S, {
            x: sxP(0.42), y: syP(0.12), w: 222, h: 26, anchor: "middle",
            text: "解耦稳定区 $\\beta_{\\mathrm{slow}} \\ll \\alpha_{\\mathrm{fast}}$",
            color: P.teal, bg: P.white, fontSize: 11.8
          });

          // 坐标网格与刻度
          [0.10, 0.30, 0.50, 0.70, 0.90].forEach(av => {
            const xx = sxP(av);
            rg.appendChild(S.el("line", { x1: xx, y1: ply, x2: xx, y2: ply + plh, stroke: "#CBD5E1", "stroke-opacity": 0.45, "stroke-width": 1 }));
            S.mathLabel(rg, { x: xx, y: ply + plh + 14, tex: av.toFixed(1), size: 11.2, color: P.subtle, w: 36, h: 18 });
          });
          [0.10, 0.30, 0.50, 0.65].forEach(bv => {
            const yy = syP(bv);
            rg.appendChild(S.el("line", { x1: plx, y1: yy, x2: plx + plw, y2: yy, stroke: "#CBD5E1", "stroke-opacity": 0.45, "stroke-width": 1 }));
            S.mathLabel(rg, { x: plx - 8, y: yy, tex: bv.toFixed(2), size: 11.2, color: P.subtle, anchor: "end", w: 42, h: 18 });
          });
          rg.appendChild(S.el("line", { x1: plx, y1: ply, x2: plx, y2: ply + plh, stroke: P.slate, "stroke-width": 1.6 }));
          rg.appendChild(S.el("line", { x1: plx, y1: ply + plh, x2: plx + plw, y2: ply + plh, stroke: P.slate, "stroke-width": 1.6 }));
          S.richText(rg, {
            x: plx + plw / 2 - 120, y: 486, w: 240, h: 22,
            text: "快层步长 $\\alpha_{\\mathrm{fast}}$（工作/情景层）", fontSize: 12.2, weight: 700, color: P.slate, align: "center"
          });
          S.mathLabel(rg, { x: 848, y: ply + plh / 2, tex: "\\beta_{\\mathrm{slow}}", size: 12.8, color: P.slate, w: 48, h: 22 });

          // 二维可拖动操作点 (α_fast, β_slow)
          const ptX = sxP(af), ptY = syP(bs);
          S.draggable(rg, {
            id: "ch24-b3-plane",
            x: ptX, y: ptY, r: 12,
            color: dyn.stable ? P.brand : P.red,
            pulse: !isThumb && (stepFocus === "timescale" || stepFocus === "free"),
            ctx,
            onDrag(svgX, svgY) {
              const newAf = clampVal(afMin + ((svgX - plx) / plw) * (afMax - afMin), afMin, afMax);
              const newBs = clampVal(bsMin + ((ply + plh - svgY) / plh) * (bsMax - bsMin), bsMin, bsMax);
              sim.alphaFast = Math.round(newAf * 100) / 100;
              sim.betaSlow = Math.round(newBs * 100) / 100;
              sim.userOverride = true;
              const rSnap = Math.round(clampVal(sim.betaSlow / sim.alphaFast, 0.05, 0.90) * 20) / 20;
              params.ratio = rSnap;
              syncDockSlider(3, rSnap, rSnap.toFixed(2));
            }
          });

          // 下部：实时快慢耦合响应轨线图 (x: 820..1548, y: 526..752)
          rg.appendChild(S.el("rect", {
            x: 820, y: 526, width: 728, height: 226, rx: 12,
            fill: P.white, stroke: "#CBD5E1", "stroke-width": 1.3
          }));
          S.richText(rg, {
            x: 838, y: 534, w: 340, h: 22,
            text: "快慢层耦合扰动响应轨迹（实测 $34$ 步）",
            fontSize: 12.8, weight: 800, color: P.navy
          });
          // 紧凑右上图例
          rg.appendChild(S.el("line", { x1: 1200, y1: 545, x2: 1222, y2: 545, stroke: P.teal, "stroke-width": 2.6 }));
          S.richText(rg, { x: 1226, y: 535, w: 120, h: 20, text: "快层偏移 $x_t$", fontSize: 11.6, weight: 700, color: P.teal });
          rg.appendChild(S.el("line", { x1: 1364, y1: 545, x2: 1386, y2: 545, stroke: dyn.stable ? P.gold : P.red, "stroke-width": 2.8 }));
          S.richText(rg, { x: 1390, y: 535, w: 140, h: 20, text: "慢权重偏移 $y_t$", fontSize: 11.6, weight: 700, color: dyn.stable ? P.gold : P.red });

          const tx0 = 894, ty0 = 564, tw = 626, th = 140;
          const sxT = k => tx0 + (k / 34) * tw;
          const syT = v => ty0 + th / 2 - (clampVal(v, -2.5, 2.5) / 2.5) * (th / 2);

          // 零基线与边界网格
          [-2, 0, 2].forEach(lv => {
            const yy = syT(lv);
            rg.appendChild(S.el("line", {
              x1: tx0, y1: yy, x2: tx0 + tw, y2: yy,
              stroke: lv === 0 ? P.slate : "#E2E8F0", "stroke-width": lv === 0 ? 1.3 : 1
            }));
            S.mathLabel(rg, { x: tx0 - 8, y: yy, tex: String(lv), size: 11.0, color: P.subtle, anchor: "end", w: 32, h: 18 });
          });
          rg.appendChild(S.el("line", { x1: tx0, y1: ty0, x2: tx0, y2: ty0 + th, stroke: P.slate, "stroke-width": 1.4 }));

          const mkTraj = pts => pts.map((pt, i) => `${i === 0 ? "M" : "L"} ${sxT(pt[0]).toFixed(1)} ${syT(pt[1]).toFixed(1)}`).join(" ");
          rg.appendChild(S.el("path", { d: mkTraj(dyn.xTraj), fill: "none", stroke: P.teal, "stroke-width": 2.4, "stroke-linecap": "round" }));
          rg.appendChild(S.el("path", {
            d: mkTraj(dyn.yTraj), fill: "none",
            stroke: dyn.stable ? P.gold : P.red, "stroke-width": 2.8, "stroke-linecap": "round"
          }));

          // 底部定理 24.2 稳态准则摘要条
          S.richText(rg, {
            x: 838, y: 716, w: 696, h: 28,
            text: dyn.stable
              ? "定理 24.2：$-A_{11}$ 与 $\\mathrm{Schur}$ 补 $-S_{\\mathrm{slow}}$ 均稳定且 $\\beta_{\\mathrm{slow}}\\ll\\alpha_{\\mathrm{fast}}$，慢权重屏蔽快噪声平滑收敛。"
              : "失稳警报：慢层步长 $\\beta_{\\mathrm{slow}}$ 越过临界边界，慢权重追逐快层扰动引发放大共振漂移。",
            fontSize: 12.0, weight: 700, color: dyn.stable ? P.teal : P.red
          });

          /* ---------- 底部联动 KaTeX 公式条 (y: 772..832) ---------- */
          S.linkedEq(g, {
            x: 56, y: 772, w: 1492, h: 60, fontSize: 15.6, ctx,
            tokens: [
              { tex: "H(O)", key: "ho", color: isSafe ? P.green : P.red, bg: isSafe ? P.greenPale : P.redPale, w: 72 },
              { tex: "\\ge", w: 30 },
              { tex: "H(D)", key: "hd", color: P.red, bg: P.redPale, w: 72 },
              { tex: "-", w: 26 },
              { tex: "H(R)", key: "hr", color: P.brand, bg: P.pale, w: 72 },
              { tex: "-", w: 26 },
              { tex: "H(D \\mid O, R)", key: "hdor", color: P.gold, bg: P.goldPale, w: 126 },
              { text: "·", w: 30 },
              { tex: "\\varepsilon = \\frac{\\beta_{\\mathrm{slow}}}{\\alpha_{\\mathrm{fast}}} \\ll 1,\\quad \\rho(J_{\\mathrm{sys}}) < 1", key: "stab", color: P.teal, bg: P.tealPale, w: 304 }
            ]
          });
        }
      },

      /* ====================================================================
         节拍 4（自测）：第 24 章随堂数学自测（完整离线 KaTeX 排版）
         ==================================================================== */
      {
        tag: "自测",
        shortTitle: "随堂数学自测",
        title: "第 24 章随堂数学自测：$\\mathrm{OaK}$ 闭环、四层记忆与 $24\\mathrm{T}12$",
        core: "检验对 $\\mathrm{OaK}$ 协同自举、四层记忆回滚排序与 $\\mathrm{Ashby}$ 精确下界 $24\\mathrm{T}12$ 的掌握",
        caption: "完成以下 $3$ 道随堂数学自测题，巩固 $\\mathrm{OaK}$ / $\\mathrm{FC}\\text{-}\\mathrm{STOMP}$ 闭环机理、四层记忆回滚路由与 $24\\mathrm{T}12$ 精确条件式计算。",
        duration: 4,
        render(g, progress, params, S) {
          const P = S.P;
          const cols = [
            {
              x: 56, title: "一、$\\mathrm{OaK}$ 与 $\\mathrm{FC}\\text{-}\\mathrm{STOMP}$ 自举闭环", accent: P.brand, bg: P.pale,
              lines: [
                "四环协同：特征构造 $\\to$ $\\mathrm{GVF}$ 子任务 $\\to$ 选项抽象 $\\to$ 模型规划",
                "读写屏障：先读旧参快照算误差，跨屏障后统一写回消除 $O(\\alpha^2)$ 顺序偏差",
                "非加性耦合：共享骨干一二阶干扰可致局部有益部件组合反降（$I_k < 0$）"
              ]
            },
            {
              x: 558, title: "二、按回滚成本分级的四层记忆栈", accent: P.teal, bg: P.tealPale,
              lines: [
                "严格偏序：$\\mathrm{Cost}(Z_t)=0 < \\mathrm{Cost}(\\mathcal{B}_t) < \\mathrm{Cost}(\\mathcal{K}_t) \\ll \\mathrm{Cost}(\\theta)$",
                "保真门控：$w_k^* = \\frac{\\max(0,\\,\\nu - \\lambda_{\\mathrm{bias}}\\hat{b}_k)}{\\sigma_k^2}$，高偏置样本刚性关断",
                "晋升铁律：须经独立校验 $B_{\\mathrm{ver}}$ 与门控 $\\tau_{\\mathrm{pro}}$ 方可缓速巩固进慢权重"
              ]
            },
            {
              x: 1060, title: "三、$\\mathrm{Ashby}$ 律（$24\\mathrm{T}12$）与双尺度稳态", accent: P.gold, bg: P.goldPale,
              lines: [
                "精确条件式：$H(O) \\ge H(D) - H(R) - H(D \\mid O, R)$",
                "单射无被动合并（$H(D\\mid O,R)=0$）时退化为 $H(O) \\ge H(D) - H(R)$",
                "双时间尺度耦合：$-A_{11}$ 与 $\\mathrm{Schur}$ 补 $-S_{\\mathrm{slow}}$ 均稳定且 $\\beta_{\\mathrm{slow}}\\ll\\alpha_{\\mathrm{fast}}$"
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
              text: c.title, fontSize: 18.4, weight: 800, color: P.navy
            });
            c.lines.forEach((ln, li) => {
              S.richText(g, {
                x: c.x + 24, y: 254 + li * 82, w: 436, h: 68,
                text: ln, fontSize: 15.4, weight: 600, color: P.ink, lineHeight: 1.45
              });
            });
          });
        },
        questions: [
          {
            type: "choice",
            prompt: "1. 在非平稳持续环境中，若将 $\\mathrm{OaK}$ / $\\mathrm{FC}\\text{-}\\mathrm{STOMP}$ 闭环中的「新特征发现（$\\mathrm{FC}$）」或「选项抽象（$\\mathrm{O}$）」单独消融，分别会导致哪类典型退化？",
            options: [
              "关闭新特征发现会导致跨任务表征有效秩坍缩与能力停滞；关闭选项抽象会使规划退化为单步原始动作，长程换域恢复显著变慢",
              "关闭新特征发现会无限放大规划深度；关闭选项抽象会消除全部环境非平稳性",
              "两项消融对全程回报 $J_T$ 均无影响，仅改变内存格式",
              "只要去掉读写屏障即可自动替代特征构造与选项抽象的全部功能"
            ],
            answer: 0,
            explain: "新特征发现维持共享表征有效秩 $\\mathrm{srank}(\\Phi)$ 以分辨新任务域边界；选项抽象将多步控制折叠为跨步宏动作以拉长有限预算内的规划前瞻深度。二者协同自举，消融任一环都会在非平稳任务流中暴露明显瓶颈。"
          },
          {
            type: "choice",
            prompt: "2. 按「写入后的回滚成本由低到高」排列四层可逆记忆栈，并在面对偏置越界（$\\hat{b}_k \\ge b_{\\mathrm{crit}}$）的未校验噪声样本时采取正确路由策略，下列哪一项准确？",
            options: [
              "$\\theta < \\mathcal{K}_t < \\mathcal{B}_t < Z_t$；噪声样本应直接写入慢权重 $\\theta$ 以加速覆盖",
              "$Z_t < \\mathcal{B}_t < \\mathcal{K}_t \\ll \\theta$；保真度门控将越界噪声权重刚性关断（$w_k^* = 0$），阻断其污染高回滚成本的慢权重 $\\theta$",
              "$\\mathcal{B}_t < Z_t < \\theta < \\mathcal{K}_t$；所有样本跳过外部验证 $B_{\\mathrm{ver}}$ 同步写入四层",
              "$\\mathcal{K}_t < Z_t < \\mathcal{B}_t < \\theta$；仅依赖模型自评多数投票即可完全阻断记忆污染"
            ],
            answer: 1,
            explain: "四层记忆回滚成本严格偏序为 $\\mathrm{Cost}(Z_t)=0 < \\mathrm{Cost}(\\mathcal{B}_t) < \\mathrm{Cost}(\\mathcal{K}_t) \\ll \\mathrm{Cost}(\\theta)$。对偏置越界的未校验噪声样本，保真度门控强制置 $w_k^*=0$ 并将其隔离在慢权重之外，防止灾难性遗忘与记忆污染。"
          },
          {
            type: "number",
            prompt: "3. 依 $\\mathrm{Ashby}$ 必要多样性律精确条件式（$24\\mathrm{T}12$）$H(O) \\ge H(D) - H(R) - H(D\\mid O,R)$：已知外部环境扰动熵 $H(D) = 7.0\\,\\mathrm{bit}$，系统物理被动吸收贡献 $H(D\\mid O,R) = 1.0\\,\\mathrm{bit}$。若要求输出残余熵下界不超过安全上限 $H_{\\max} = 1.5\\,\\mathrm{bit}$，调节器有效多样性 $H(R)$ 至少须达到多少 $\\mathrm{bit}$？",
            answer: 4.5,
            tol: 0.05,
            explain: "代入 $24\\mathrm{T}12$ 精确下界要求：$7.0 - H(R) - 1.0 \\le 1.5$，解得 $H(R) \\ge 4.5\\,\\mathrm{bit}$。若撤去被动缓冲（单射情形 $H(D\\mid O,R)=0$），则调节器多样性至少须提升至 $5.5\\,\\mathrm{bit}$ 方可守住同一安全上限。"
          }
        ]
      }
    ]
  });
})();
