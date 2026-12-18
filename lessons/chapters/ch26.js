/* ==========================================================================
   第 26 章：持续强化学习的基准设计与全生命期评价 (v2.1 分步引导与离线 KaTeX 版)
   4 节拍交互式矢量动画 · 严格对齐 Slides v2.1 Academic Blue 视觉语言
   统一数学记号：AULC、正向/反向迁移 FWT/BWT、26T11 按组最大回撤守卫、三预算前沿、26 章总图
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
     核心数学引擎 1：节拍 1 全生命期双学习器在线轨迹、AULC 积分与 FWT / BWT 矩阵
     T = 100 步跨 4 个非平稳体制段（每段 25 步），两学习器期末 t=100 严格同为 0.82
     ======================================================================== */
  const B1_T = 100;
  const B1_FINAL = 0.82;
  const B1_SHIFTS = [25, 50, 75];

  function buildLifetimeTrajectories(shock) {
    const sh = clampVal(shock === undefined ? 1.0 : shock, 0.6, 1.4);
    const ptsA = [];
    const ptsB = [];
    const cumA = [];
    const cumB = [];
    const regSumA = [0, 0, 0, 0];
    const regSumB = [0, 0, 0, 0];

    let accA = 0;
    let accB = 0;

    // 体制段起始点：智能体 A 凭借正向迁移逐段抬升，智能体 B 因冲击与可塑性下降反复深跌
    const baseStartA = [0.40, 0.54 - 0.05 * (sh - 1), 0.61 - 0.06 * (sh - 1), 0.66 - 0.06 * (sh - 1)];
    const baseStartB = [0.34, 0.24 - 0.08 * (sh - 1), 0.19 - 0.08 * (sh - 1), 0.17 - 0.07 * (sh - 1)];
    const peakB = [0.74, 0.67 - 0.07 * (sh - 1), 0.60 - 0.08 * (sh - 1), B1_FINAL];
    const rateA = [4.0, 4.7, 5.2, 5.6];

    for (let t = 1; t <= B1_T; t++) {
      const reg = Math.min(3, Math.floor((t - 1) / 25));
      const localStep = (t - 1) - reg * 25; // 0 .. 24
      const u = localStep / 24; // 0 .. 1

      // 智能体 A（稳健持续学习）：指数快速适应至 0.82
      const sA = clampVal(baseStartA[reg], 0.30, 0.74);
      const kA = rateA[reg];
      const fracA = (1 - Math.exp(-kA * u)) / (1 - Math.exp(-kA));
      const valA = t === B1_T ? B1_FINAL : sA + (B1_FINAL - sA) * fracA;

      // 智能体 B（中途遗忘 + 期末回炉重训）：前 3 段滞后恢复，末段高成本突击爬坡至严格 0.82
      const sB = clampVal(baseStartB[reg], 0.08, 0.38);
      const pB = reg < 3 ? clampVal(peakB[reg], 0.42, 0.76) : B1_FINAL;
      let valB;
      if (t === B1_T) {
        valB = B1_FINAL;
      } else if (reg < 3) {
        valB = sB + (pB - sB) * Math.pow(u, 1.32);
      } else {
        // 末段先低谷停滞，后半程靠高成本重训急剧追平 0.82
        valB = sB + (B1_FINAL - sB) * Math.pow(u, 1.24);
      }

      ptsA.push([t, valA]);
      ptsB.push([t, valB]);
      accA += valA;
      accB += valB;
      cumA.push(accA / t);
      cumB.push(accB / t);
      regSumA[reg] += valA;
      regSumB[reg] += valB;
    }

    const regAucA = regSumA.map(s => s / 25);
    const regAucB = regSumB.map(s => s / 25);
    const scratchAuc = 0.52;

    // 教材定义 FT_i = (AUC_i - AUC_i^0) / (1 - AUC_i^0)，取体制 2..4 均值
    const fwtPerRegA = [1, 2, 3].map(r => (regAucA[r] - scratchAuc) / (1 - scratchAuc));
    const fwtPerRegB = [1, 2, 3].map(r => (regAucB[r] - scratchAuc) / (1 - scratchAuc));
    const fwtA = (fwtPerRegA[0] + fwtPerRegA[1] + fwtPerRegA[2]) / 3;
    const fwtB = (fwtPerRegB[0] + fwtPerRegB[1] + fwtPerRegB[2]) / 3;

    // 反向迁移 BWT_i = P_i(T) - P_i(t_i)：A 几乎零遗忘，B 遭遇灾难性负向迁移
    const bwtPerRegA = [-0.04, -0.03, -0.02].map(v => v * (0.85 + 0.15 * sh));
    const bwtPerRegB = [-0.52, -0.45, -0.38].map(v => clampVal(v * (0.75 + 0.25 * sh), -0.68, -0.22));
    const bwtA = (bwtPerRegA[0] + bwtPerRegA[1] + bwtPerRegA[2]) / 3;
    const bwtB = (bwtPerRegB[0] + bwtPerRegB[1] + bwtPerRegB[2]) / 3;

    const aulcA = cumA[B1_T - 1];
    const aulcB = cumB[B1_T - 1];

    return {
      ptsA, ptsB, cumA, cumB,
      regAucA, regAucB,
      aulcA, aulcB,
      ratio: aulcA / Math.max(0.01, aulcB),
      fwtA, fwtB, bwtA, bwtB,
      fwtPerRegA, fwtPerRegB, bwtPerRegA, bwtPerRegB
    };
  }

  /* ========================================================================
     核心数学引擎 2：节拍 2 精确 26T11 交替遗忘反例 与 等三预算帕累托前沿
     精确对齐 textbook/26.md L2018 与 ContinuingBook.lean (hidden_forgetting)
     ======================================================================== */
  function build26T11Data(mode) {
    const K = 6;
    const g1 = [];
    const g2 = [];
    const mean = [];
    const minG = [];

    if (mode === "robust") {
      const r1 = [0.68, 0.75, 0.73, 0.82, 0.86, 0.90];
      const r2 = [0.54, 0.64, 0.71, 0.76, 0.80, 0.85];
      for (let k = 1; k <= K; k++) {
        const v1 = r1[k - 1];
        const v2 = r2[k - 1];
        g1.push([k, v1]);
        g2.push([k, v2]);
        mean.push([k, 0.5 * (v1 + v2)]);
        minG.push([k, Math.min(v1, v2)]);
      }
    } else {
      // 26T11 精确构造：奇数期 (1, 1/2 - 2^{-(k+1)})，偶数期 (1/2 - 2^{-(k+1)}, 1)
      for (let k = 1; k <= K; k++) {
        const low = 0.5 - Math.pow(2, -(k + 1));
        const v1 = k % 2 === 1 ? 1.0 : low;
        const v2 = k % 2 === 1 ? low : 1.0;
        g1.push([k, v1]);
        g2.push([k, v2]);
        mean.push([k, 0.5 * (v1 + v2)]);
        minG.push([k, Math.min(v1, v2)]);
      }
    }

    function calcMDD(pts) {
      let peak = -Infinity;
      let peakK = 1;
      let maxDD = 0;
      let bestFrom = 1;
      let bestTo = 1;
      for (let i = 0; i < pts.length; i++) {
        const k = pts[i][0];
        const v = pts[i][1];
        if (v > peak) {
          peak = v;
          peakK = k;
        }
        if (peak - v > maxDD) {
          maxDD = peak - v;
          bestFrom = peakK;
          bestTo = k;
        }
      }
      return { dd: maxDD, fromK: bestFrom, toK: bestTo };
    }

    const mdd1 = calcMDD(g1);
    const mdd2 = calcMDD(g2);
    const mddMax = Math.max(mdd1.dd, mdd2.dd);

    // 检验均值与跨组最小值是否单调严格递增
    let meanStrictUp = true;
    let minStrictUp = true;
    for (let i = 1; i < K; i++) {
      if (mean[i][1] <= mean[i - 1][1]) meanStrictUp = false;
      if (minG[i][1] <= minG[i - 1][1]) minStrictUp = false;
    }

    return { K, g1, g2, mean, minG, mdd1, mdd2, mddMax, meanStrictUp, minStrictUp };
  }

  /* 5 个代表性候选算法在三类不可通约资源（算力 / 交互 / 内存）上的真实权衡 */
  const PARETO_ALGOS = [
    { id: "F", name: "冻结先验", tex: "F", comp: 0.16, inter: 0.18, mem: 0.16, aulc: 0.46, col: "#64748B", note: "零更新开销，性能有天花板" },
    { id: "S", name: "轻量流式", tex: "S", comp: 0.26, inter: 0.74, mem: 0.24, aulc: 0.68, col: "#0F766E", note: "算力与内存极省，需更多交互步" },
    { id: "M", name: "在线深搜", tex: "M", comp: 0.88, inter: 0.30, mem: 0.38, aulc: 0.79, col: "#6D28D9", note: "极省交互步，但单步算力昂贵" },
    { id: "R", name: "重放重置", tex: "R", comp: 0.68, inter: 0.48, mem: 0.86, aulc: 0.75, col: "#B45309", note: "大池存储沉重，受三切片支配" },
    { id: "L", name: "持续闭环", tex: "L", comp: 0.54, inter: 0.52, mem: 0.54, aulc: 0.88, col: "#1E40AF", note: "保塑与分层记忆均衡，稳居前沿" }
  ];

  const BUDGET_SLICES = {
    compute: { key: "compute", prop: "comp", label: "等算力", axisTex: "\\text{归一化计算量}\\;B_{\\mathrm{comp}}", shortTex: "B_{\\mathrm{comp}}", color: "#1E40AF" },
    interact: { key: "interact", prop: "inter", label: "等交互", axisTex: "\\text{归一化交互步}\\;T_{\\mathrm{env}}", shortTex: "T_{\\mathrm{env}}", color: "#0F766E" },
    memory: { key: "memory", prop: "mem", label: "等内存", axisTex: "\\text{归一化存储量}\\;B_{\\mathrm{mem}}", shortTex: "B_{\\mathrm{mem}}", color: "#6D28D9" }
  };

  function computeParetoSlice(sliceKey, capVal) {
    const meta = BUDGET_SLICES[sliceKey] || BUDGET_SLICES.compute;
    const cap = clampVal(capVal === undefined ? 0.62 : capVal, 0.20, 0.95);
    const pts = PARETO_ALGOS.map(a => ({
      id: a.id, name: a.name, tex: a.tex, col: a.col, note: a.note,
      cost: a[meta.prop],
      perf: a.aulc,
      feasible: a[meta.prop] <= cap + 1e-9,
      dominated: false,
      domBy: null
    }));

    for (let i = 0; i < pts.length; i++) {
      for (let j = 0; j < pts.length; j++) {
        if (i === j) continue;
        if (pts[j].cost <= pts[i].cost && pts[j].perf >= pts[i].perf &&
           (pts[j].cost < pts[i].cost || pts[j].perf > pts[i].perf)) {
          pts[i].dominated = true;
          if (!pts[i].domBy || pts[j].perf > pts[i].domBy.perf) {
            pts[i].domBy = pts[j];
          }
        }
      }
    }

    const frontier = pts.filter(p => !p.dominated).sort((a, b) => a.cost - b.cost);
    const feasiblePts = pts.filter(p => p.feasible).sort((a, b) => b.perf - a.perf);
    const bestFeasible = feasiblePts.length ? feasiblePts[0] : null;
    return { meta, cap, pts, frontier, bestFeasible };
  }

  /* ========================================================================
     核心数学引擎 3：节拍 3 全书 26 章 6 阶段约束松弛演化总图
     6 项经典理想假设：已知模型 · 表格表示 · 回合重置 · 完全可观测 · 平稳世界 · 外部神谕
     ======================================================================== */
  const ASSUMPTION_AXES = [
    { id: "model",    name: "已知模型",   short: "已知模型", relaxAt: 2, ch: "Ch 05" },
    { id: "tabular",  name: "表格表示",   short: "表格表示", relaxAt: 3, ch: "Ch 09" },
    { id: "episodic", name: "免费重置",   short: "免费重置", relaxAt: 4, ch: "Ch 15" },
    { id: "fullobs",  name: "完全可观测", short: "全可观测", relaxAt: 5, ch: "Ch 18" },
    { id: "station",  name: "环境平稳",   short: "平稳世界", relaxAt: 6, ch: "Ch 21" },
    { id: "oracle",   name: "外部神谕",   short: "外部神谕", relaxAt: 6, ch: "Ch 25" }
  ];

  const COURSE_STAGES = [
    {
      m: 1,
      chs: "Ch 01–04",
      title: "有限已知 MDP",
      shortDesc: "交互闭环 · 赌博机 · 贝尔曼压缩 · 动态规划",
      relaxedLabel: "基线：六项经典假设全保留",
      relaxedDetail: "所有状态有限且完全可见、动力学概率已知、回合可免费重置",
      guarantee: "Bellman 算子 $\\gamma$-压缩不动点与控制信息分离（区分重构与控制）",
      eqTex: "\\|\\mathcal{T}u - \\mathcal{T}v\\|_\\infty \\le \\gamma\\|u - v\\|_\\infty",
      theorems: ["01T01"],
      thmDesc: "$\\mathrm{01T01}$：多期控制冲突引起严格损失的充分条件",
      radar: [1.00, 1.00, 1.00, 1.00, 1.00, 1.00],
      color: "#334155",
      bg: "#F1F5F9"
    },
    {
      m: 2,
      chs: "Ch 05–08",
      title: "无模型学习与规划",
      shortDesc: "MC/TD · SARSA/Q · 资格迹 · Dyna 规划",
      relaxedLabel: "撤去：已知模型",
      relaxedDetail: "环境转移概率与奖励函数未知，改由交互采样与学习模型驱动更新",
      guarantee: "随机逼近收敛与模型规划误差对策略迁移损失的上界控制",
      eqTex: "\\delta_t = R_{t+1} + \\gamma V(S_{t+1}) - V(S_t)",
      theorems: ["08T03"],
      thmDesc: "$\\mathrm{08T03}$：模型残差与真实执行策略迁移损失上界",
      radar: [0.16, 1.00, 1.00, 1.00, 1.00, 1.00],
      color: "#1E40AF",
      bg: "#EFF6FF"
    },
    {
      m: 3,
      chs: "Ch 09–12",
      title: "深度逼近与策略控制",
      shortDesc: "投影 TD · DQN · 策略梯度 · PPO / SAC",
      relaxedLabel: "撤去：表格表示",
      relaxedDetail: "状态动作空间维数爆炸，须以参数化函数逼近替代逐格查表",
      guarantee: "投影 Bellman 方程、信赖域单调改进与致命三元组发散反例预警",
      eqTex: "\\Pi_{\\Phi,D}\\mathcal{T}v_{\\mathbf{w}} = v_{\\mathbf{w}},\\quad \\nabla J(\\boldsymbol{\\theta}) = \\mathbb{E}[A\\,\\nabla\\ln\\pi_{\\boldsymbol{\\theta}}]",
      theorems: ["08T03"],
      thmDesc: "致命三元组发散边界（离策略 + 自举 + 函数逼近）与策略梯度定理",
      radar: [0.16, 0.16, 1.00, 1.00, 1.00, 1.00],
      color: "#0F766E",
      bg: "#F0FDFA"
    },
    {
      m: 4,
      chs: "Ch 13–15",
      title: "大模型、具身与离线总纲",
      shortDesc: "RLHF/GRPO · 具身控制 · 离线悲观 · 持续总纲",
      relaxedLabel: "撤去：免费重置与在线覆盖",
      relaxedDetail: "离线数据覆盖缺口、物理复位高昂代价与单一不可逆生命期目标确立",
      guarantee: "悲观置信下界抗分布外高估，并确立受限学习器全生命期目标 $J_T(L)$",
      eqTex: "J_T(L) = \\mathbb{E}\\Bigl[\\sum_{t=0}^{T-1} R_{t+1}^L\\Bigr],\\quad L=(\\nu_M,b,U)\\in\\mathfrak{L}(\\kappa)",
      theorems: ["01T01", "08T03"],
      thmDesc: "离线悲观下界 + 持续学习器受限资源类 $\\mathfrak{L}(\\kappa)$",
      radar: [0.16, 0.16, 0.18, 1.00, 1.00, 1.00],
      color: "#6D28D9",
      bg: "#F5F3FF"
    },
    {
      m: 5,
      chs: "Ch 16–20",
      title: "无终点、流式、POMDP 与选项",
      shortDesc: "平均奖励 · 单遍流式 · AIS/PSR · GVF · 选项",
      relaxedLabel: "撤去：有限回合与完全可观测",
      relaxedDetail: "无终止单流中折扣发散，环境局部可观测且须跨时间尺度抽象规划",
      guarantee: "平均奖励商空间、单遍 $O(d)$ 迹、AIS/PSR 主观状态与并行 GVF 预测",
      eqTex: "(I - P_\\pi)h_\\pi + r(\\pi)\\mathbf{1} = r_\\pi,\\quad \\mathrm{GVF}:\\,(\\pi_q, C, \\Gamma)",
      theorems: ["19T08"],
      thmDesc: "$\\mathrm{19T08}$：去中心化预测读出代理的一阶动作边际上界",
      radar: [0.16, 0.16, 0.16, 0.16, 1.00, 1.00],
      color: "#B45309",
      bg: "#FFFBEB"
    },
    {
      m: 6,
      chs: "Ch 21–26",
      title: "非平稳、保塑、记忆、自验与评测",
      shortDesc: "选项规划 · 保塑 · 元学习 · 四层记忆 · 自验 · 评测",
      relaxedLabel: "撤去：平稳世界与外部神谕",
      relaxedDetail: "开放非平稳大世界无外部裁判与重置，有限容量下必须自我保塑、检验与计分",
      guarantee: "UPGD 保塑再生、Ashby 必要多样性律、$e$-过程自验与按组最大回撤评测",
      eqTex: "\\mathfrak{E}+\\mathfrak{P}\\le m,\\quad \\sup_{k'>k}\\bigl(P_g(k)-P_g(k')\\bigr)\\le\\varepsilon",
      theorems: ["22A05", "24T12", "26T11"],
      thmDesc: "$\\mathrm{22A05}$ 保塑 $\\cdot$ $\\mathrm{24T12}$ Ashby 律 $\\cdot$ $\\mathrm{26T11}$ 按组最大回撤守卫",
      radar: [0.16, 0.16, 0.16, 0.16, 0.16, 0.16],
      color: "#B91C1C",
      bg: "#FEF2F2"
    }
  ];

  const SPINE_THEOREMS = [
    { id: "01T01", stage: 1, title: "控制信息分离", color: "#334155" },
    { id: "08T03", stage: 2, title: "规划迁移界",   color: "#1E40AF" },
    { id: "19T08", stage: 5, title: "预测读出界",   color: "#B45309" },
    { id: "22A05", stage: 6, title: "UPGD 保塑",    color: "#0F766E" },
    { id: "24T12", stage: 6, title: "Ashby 多样律", color: "#6D28D9" },
    { id: "26T11", stage: 6, title: "按组回撤守卫", color: "#B91C1C" }
  ];

  /* ========================================================================
     注册第 26 章交互动画课 (v2.1)
     ======================================================================== */
  window.RLMorph.register({
    id: "ch26",
    num: 26,
    title: "持续强化学习的基准设计与全生命期评价",
    subtitle: "破除期末快照幻觉，以全生命期曲线下面积与正反向迁移衡量持续适应，用按组最大回撤守卫封堵交替遗忘，沿三预算帕累托前沿收束全书二十六章约束松弛总图。",
    takeaway: "期末快照无法区分稳健持续学习与中途遗忘后再回炉重训；面对交替遗忘反例，总体均值与跨组最小值均可同步严格递增而失灵，唯有结合全生命期在线积分、按组跨期最大回撤守卫与等三预算帕累托前沿，才能在二十六章约束逐层松弛的终局建立严谨可复验的持续智能体评测体系。",
    tags: ["全生命期积分", "正反向迁移", "按组最大回撤", "三预算帕累托前沿", "全书约束松弛图"],
    footer: "第 26 章 · 持续强化学习的基准设计与全生命期评价（对齐课程教材第 26 章统一记号）",

    beats: [
      /* ====================================================================
         节拍 1（概念）：期末快照幻觉 vs 全生命期曲线下面积（AULC）与正反向迁移
         ==================================================================== */
      {
        tag: "概念",
        shortTitle: "快照幻觉与全生命期积分",
        title: "期末快照幻觉与全生命期曲线下面积（$\\mathrm{AULC}$）",
        core: "两学习器终点快照同为 $0.82$，但全程积分 $\\mathrm{AULC}$ 与正反向迁移差距悬殊",
        caption: "先看期末 $t=100$ 处两学习器完全重合的 $0.82$ 快照分，再将时间游标向左拖入全生命期内部，直观展开 $\\mathrm{AULC}$ 曲线下面积差距与正向/反向迁移矩阵分化。",
        steps: [
          {
            short: "期末 $t=100$ 的快照平局幻觉",
            focus: "snapshot",
            duration: 6.8,
            caption: "先聚焦右侧终点 $t=100$：若仅按传统期末快照计分，稳健持续学习器 $A$ 与中途反复崩塌、仅靠期末回炉重训的 $B$ 恰好交出完全相同的终点成绩 $0.82$，快照评测给出误导性平局。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.dispT = 100;
              params.inspectT = 100;
              params.shock = 1.0;
              syncDockSlider(0, 100, "t = 100");
              syncDockSlider(1, 1.0, "1.0×");
            }
          },
          {
            short: "展开全程积分 $\\mathrm{AULC}$ 揭示面积鸿沟",
            focus: "aulc",
            duration: 7.4,
            caption: "现在向左回扫时间游标 $t$ 进入 $4$ 个非平稳体制内部：智能体 $A$ 每次切换后迅速恢复，全程曲线下面积 $\\mathrm{AULC}_A \\approx 0.76$；智能体 $B$ 在中途深跌，全程仅 $\\mathrm{AULC}_B \\approx 0.44$，真实在线净产出相差逾 $1.7$ 倍。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.dispT = 100;
              params.inspectT = 100;
              syncDockSlider(0, 100, "t = 100");
            }
          },
          {
            short: "对比正向迁移 $\\mathrm{FWT}$ 与反向迁移 $\\mathrm{BWT}$",
            focus: "transfer",
            duration: 7.0,
            caption: "转向右侧正反向迁移柱图：智能体 $A$ 复用旧技能使后续体制起点稳步抬升（$\\mathrm{FWT}_A > 0$）且旧体制几乎无退化（$\\mathrm{BWT}_A \\approx 0$）；智能体 $B$ 则同时遭受负向迁移冲击与灾难性遗忘（$\\mathrm{BWT}_B \\ll 0$）。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.dispT = 62;
              params.inspectT = 62;
              syncDockSlider(0, 62, "t = 62");
            }
          },
          {
            short: "拖动游标 $t$ 与冲击强度自由检视",
            focus: "free",
            duration: 6.8,
            caption: "自由探索模式：直接左右拖动曲线上的竖向检视游标 $t \\in [1, 100]$，或调节体制切换冲击强度，实时对比任意时刻的瞬时分差与截至时刻 $t$ 的累计 $\\mathrm{AULC}$ 面积差。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.dispT = params.inspectT;
            }
          }
        ],
        controls: [
          {
            id: "inspectT",
            type: "slider",
            label: "检视时刻 $t$",
            min: 1, max: 100, step: 1, default: 100,
            format: v => "t = " + Math.round(v)
          },
          {
            id: "shock",
            type: "slider",
            label: "切换冲击强度",
            min: 0.6, max: 1.4, step: 0.1, default: 1.0,
            format: v => Number(v).toFixed(1) + "×"
          },
          {
            id: "jumpEnd",
            type: "button",
            label: "跳至期末 $t=100$",
            tone: "gold",
            onClick: (p, sim, h) => {
              p.inspectT = 100;
              if (sim) { sim.dispT = 100; sim.userOverride = true; }
              syncDockSlider(0, 100, "t = 100");
              h.rerender();
            }
          },
          {
            id: "jumpDip",
            type: "button",
            label: "跳至遗忘谷底 $t=54$",
            tone: "teal",
            onClick: (p, sim, h) => {
              p.inspectT = 54;
              if (sim) { sim.dispT = 54; sim.userOverride = true; }
              syncDockSlider(0, 54, "t = 54");
              h.rerender();
            }
          }
        ],
        sim: {
          init(params) {
            return {
              dispT: params.inspectT || 100,
              stepClock: 0,
              userOverride: false
            };
          },
          step(sim, dt, params, stepInfo) {
            if (!sim) return;
            const safeDt = clampVal(dt, 0.001, 0.06);
            const focus = (stepInfo && stepInfo.stepFocus) || "free";
            sim.stepClock += safeDt;

            if (!sim.userOverride) {
              if (focus === "snapshot") {
                sim.dispT += (100 - sim.dispT) * Math.min(1, safeDt * 7);
              } else if (focus === "aulc") {
                // 平滑从 t=100 回扫至 t=54，直观暴露内部面积差距
                const u = clampVal((sim.stepClock - 0.7) / 4.8, 0, 1);
                const ease = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
                const tgt = 100 - 46 * ease;
                sim.dispT = tgt;
                const snapped = Math.round(tgt);
                if (params.inspectT !== snapped) {
                  params.inspectT = snapped;
                  syncDockSlider(0, snapped, "t = " + snapped);
                }
              } else if (focus === "transfer") {
                const tgt = 62 + 10 * Math.sin(sim.stepClock * 0.9);
                sim.dispT = tgt;
                const snapped = Math.round(tgt);
                if (params.inspectT !== snapped) {
                  params.inspectT = snapped;
                  syncDockSlider(0, snapped, "t = " + snapped);
                }
              } else {
                sim.dispT += (params.inspectT - sim.dispT) * Math.min(1, safeDt * 8);
              }
            } else {
              sim.dispT += (params.inspectT - sim.dispT) * Math.min(1, safeDt * 10);
            }
          },
          onParamChange(sim, key, params) {
            if (!sim) return;
            sim.userOverride = true;
            if (key === "inspectT") sim.dispT = params.inspectT;
          }
        },
        render(g, progress, params, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const isThumb = !!ctx.isThumbnail;
          const sim = ctx.sim || { dispT: params.inspectT || 100, userOverride: true };
          const stepFocus = isThumb ? "free" : (ctx.stepFocus || "free");
          const hKey = ctx.hoverKey || null;

          const curT = isThumb ? 56 : clampVal(Math.round(sim.dispT), 1, B1_T);
          const data = buildLifetimeTrajectories(params.shock);

          const isSnap = stepFocus === "snapshot";
          const isAulc = stepFocus === "aulc";
          const isTrans = stepFocus === "transfer";
          const isFree = stepFocus === "free";

          const leftOp = isTrans ? 0.52 : 1.0;
          const rightOp = isSnap ? 0.50 : 1.0;

          /* ---------- 左侧开放舞台：双学习器全生命期曲线 + 可拖动时间游标 t ---------- */
          const lg = S.el("g", { opacity: leftOp });
          g.appendChild(lg);

          S.richText(lg, {
            x: 56, y: 156, w: 480, h: 32,
            text: "全生命期在线性能曲线 $R(t)$ 与 $\\mathrm{AULC}$ 积分面积",
            fontSize: 18.0, weight: 800, color: P.navy
          });
          mathPill(lg, S, {
            x: 798, y: 172, w: 238, h: 28, anchor: "end",
            text: curT === 100 ? "期末快照平局：$0.82 = 0.82$" : `当前时刻 $t = ${curT}$ · 全程 $T = 100$`,
            color: curT === 100 ? P.gold : P.teal,
            bg: curT === 100 ? P.goldPale : P.tealPale,
            fontSize: 12.2
          });

          // 主曲线图外框 (x: 56..798, y: 198..622)
          lg.appendChild(S.el("rect", {
            x: 56, y: 198, width: 742, height: 424, rx: 12,
            fill: P.white,
            stroke: (hKey === "aulc" || isAulc) ? P.teal : (hKey === "snap" || isSnap) ? P.gold : "#CBD5E1",
            "stroke-width": (hKey === "aulc" || hKey === "snap" || isAulc || isSnap) ? 1.8 : 1.25
          }));

          const px = 122, py = 246, pw = 640, ph = 314;
          const sx = tVal => px + ((clampVal(tVal, 1, B1_T) - 1) / (B1_T - 1)) * pw;
          const sy = yVal => py + ph - clampVal(yVal, 0, 1.0) * ph;

          // 4 个非平稳体制段交替淡背景 + 顶部体制标签
          const regMeta = [
            { r: 0, t0: 1,  t1: 25,  label: "体制 1", bg: "#F8FAFC" },
            { r: 1, t0: 25, t1: 50,  label: "体制 2", bg: "#FFFFFF" },
            { r: 2, t0: 50, t1: 75,  label: "体制 3", bg: "#F8FAFC" },
            { r: 3, t0: 75, t1: 100, label: "体制 4（B 回炉重训）", bg: "#FFFBEB" }
          ];
          regMeta.forEach((rm, idx) => {
            const x0 = sx(rm.t0);
            const x1 = sx(rm.t1);
            lg.appendChild(S.el("rect", {
              x: x0, y: py, width: x1 - x0, height: ph,
              fill: rm.bg, opacity: idx === 3 ? 0.55 : 0.9
            }));
            if (idx > 0) {
              lg.appendChild(S.el("line", {
                x1: x0, y1: py, x2: x0, y2: py + ph,
                stroke: "#CBD5E1", "stroke-width": 1.3, "stroke-dasharray": "5 4"
              }));
            }
            lg.appendChild(S.el("text", {
              x: (x0 + x1) / 2, y: py - 10,
              fill: idx === 3 ? P.gold : P.subtle,
              "font-size": 12.2, "font-weight": 700, "text-anchor": "middle"
            }, rm.label));
          });

          // 水平网格与刻度
          [0, 0.25, 0.50, 0.75, 1.00].forEach(lv => {
            const yy = sy(lv);
            lg.appendChild(S.el("line", {
              x1: px, y1: yy, x2: px + pw, y2: yy,
              stroke: lv === 0 ? P.slate : "#E2E8F0",
              "stroke-width": lv === 0 ? 1.6 : 1
            }));
            S.mathLabel(lg, { x: px - 10, y: yy, tex: lv.toFixed(2), size: 11.6, color: P.subtle, anchor: "end", w: 46, h: 20 });
          });

          // 竖轴线与横轴刻度
          lg.appendChild(S.el("line", { x1: px, y1: py, x2: px, y2: py + ph, stroke: P.slate, "stroke-width": 1.6 }));
          [1, 25, 50, 75, 100].forEach(tv => {
            const xx = sx(tv);
            lg.appendChild(S.el("line", { x1: xx, y1: py + ph, x2: xx, y2: py + ph + 5, stroke: P.slate, "stroke-width": 1.4 }));
            S.mathLabel(lg, { x: xx, y: py + ph + 16, tex: String(tv), size: 11.8, color: P.subtle, w: 36, h: 20 });
          });

          S.richText(lg, {
            x: px + pw / 2 - 140, y: 590, w: 280, h: 22,
            text: "全生命期持续交互步 $t \\in [1, 100]$（无重置）",
            fontSize: 12.8, weight: 700, color: P.slate, align: "center"
          });
          S.mathLabel(lg, { x: 84, y: py - 14, tex: "R(t)", size: 13.0, color: P.slate, w: 48, h: 22 });

          // 面积填充（[1..curT] 实色强调，[curT..100] 淡色保留；snapshot 模式下弱化内部面积以突出快照盲区）
          const areaAlphaA = isSnap ? 0.05 : 0.22;
          const areaAlphaB = isSnap ? 0.04 : 0.20;
          const baseY = sy(0);

          const buildAreaD = (pts, endIdx) => {
            if (endIdx < 1) return "";
            const segs = [`M ${sx(pts[0][0]).toFixed(1)} ${baseY.toFixed(1)}`];
            for (let i = 0; i <= endIdx; i++) {
              segs.push(`L ${sx(pts[i][0]).toFixed(1)} ${sy(pts[i][1]).toFixed(1)}`);
            }
            segs.push(`L ${sx(pts[endIdx][0]).toFixed(1)} ${baseY.toFixed(1)} Z`);
            return segs.join(" ");
          };
          const buildLineD = pts => pts.map((pt, i) => `${i === 0 ? "M" : "L"} ${sx(pt[0]).toFixed(1)} ${sy(pt[1]).toFixed(1)}`).join(" ");

          // 全程淡底面积
          lg.appendChild(S.el("path", { d: buildAreaD(data.ptsA, B1_T - 1), fill: P.tealLight, "fill-opacity": areaAlphaA * 0.45 }));
          lg.appendChild(S.el("path", { d: buildAreaD(data.ptsB, B1_T - 1), fill: P.goldLight, "fill-opacity": areaAlphaB * 0.45 }));

          // 截至游标 t 的实色积分面积
          if (curT >= 2 && !isSnap) {
            lg.appendChild(S.el("path", { d: buildAreaD(data.ptsA, curT - 1), fill: P.tealLight, "fill-opacity": areaAlphaA }));
            lg.appendChild(S.el("path", { d: buildAreaD(data.ptsB, curT - 1), fill: P.goldLight, "fill-opacity": areaAlphaB }));
          }

          // 绘制 A（Teal 实线）与 B（Amber/Gold 实线）两条轨迹
          const lineOp = isSnap ? 0.34 : 1.0;
          lg.appendChild(S.el("path", {
            d: buildLineD(data.ptsA), fill: "none", stroke: P.teal,
            "stroke-width": 3.1, "stroke-linecap": "round", "stroke-linejoin": "round", opacity: lineOp
          }));
          lg.appendChild(S.el("path", {
            d: buildLineD(data.ptsB), fill: "none", stroke: P.goldLight,
            "stroke-width": 2.8, "stroke-linecap": "round", "stroke-linejoin": "round", opacity: lineOp
          }));

          // 顶部水平图例条（放在 y=206..230 边框内上沿，与曲线零重叠）
          lg.appendChild(S.el("line", { x1: 72, y1: 215, x2: 100, y2: 215, stroke: P.teal, "stroke-width": 3.2 }));
          S.richText(lg, { x: 106, y: 204, w: 290, h: 22, text: `智能体 $A$（稳健持续 · $\\mathrm{AULC}=${data.aulcA.toFixed(2)}$）`, fontSize: 12.2, weight: 700, color: P.teal });
          lg.appendChild(S.el("line", { x1: 420, y1: 215, x2: 448, y2: 215, stroke: P.goldLight, "stroke-width": 3.0 }));
          S.richText(lg, { x: 454, y: 204, w: 326, h: 22, text: `智能体 $B$（遗忘重训 · $\\mathrm{AULC}=${data.aulcB.toFixed(2)}$）`, fontSize: 12.2, weight: 700, color: P.gold });

          // 期末 t = 100 重合快照点标注
          const ex = sx(B1_T);
          const ey = sy(B1_FINAL);
          lg.appendChild(S.el("circle", {
            cx: ex, cy: ey, r: isSnap ? 13 : 8.5,
            fill: P.goldPale, stroke: P.gold, "stroke-width": isSnap ? 3.2 : 2.2
          }));
          lg.appendChild(S.el("circle", { cx: ex, cy: ey, r: 4, fill: P.teal }));

          if (isSnap || curT >= 94) {
            mathPill(lg, S, {
              x: ex - 16, y: ey - 24, w: 186, h: 26, anchor: "end",
              text: "终点重合 $R_A = R_B = 0.82$",
              color: P.gold, bg: P.goldPale, fontSize: 11.8
            });
          }

          // 当前检视时刻 t 竖线、两点高差标尺与可拖动手柄
          const cxT = sx(curT);
          const valA = data.ptsA[curT - 1][1];
          const valB = data.ptsB[curT - 1][1];
          const yA = sy(valA);
          const yB = sy(valB);

          lg.appendChild(S.el("line", {
            x1: cxT, y1: py, x2: cxT, y2: py + ph,
            stroke: P.brand, "stroke-width": 1.8, "stroke-dasharray": "5 4", opacity: 0.85
          }));
          if (Math.abs(yB - yA) > 10 && !isSnap) {
            lg.appendChild(S.el("line", {
              x1: cxT, y1: yA, x2: cxT, y2: yB,
              stroke: P.red, "stroke-width": 4.2, opacity: 0.45
            }));
          }
          lg.appendChild(S.el("circle", { cx: cxT, cy: yA, r: 5.5, fill: P.teal, stroke: P.white, "stroke-width": 1.8 }));
          lg.appendChild(S.el("circle", { cx: cxT, cy: yB, r: 5.5, fill: P.goldLight, stroke: P.white, "stroke-width": 1.8 }));

          // 浮动检视读数卡（安全留在图内，远离游标避免遮挡）
          if (!isSnap) {
            const fbW = 190, fbH = 54;
            const fbX = curT > 66 ? cxT - fbW - 18 : cxT + 18;
            const fbY = clampVal((yA + yB) / 2 - fbH / 2, py + 12, py + ph - fbH - 12);
            lg.appendChild(S.el("rect", {
              x: fbX, y: fbY, width: fbW, height: fbH, rx: 9,
              fill: "rgba(255,255,255,0.96)", stroke: P.brand, "stroke-width": 1.35,
              filter: "url(#rlm-shadow)"
            }));
            S.tex(lg, {
              x: fbX + 6, y: fbY + 4, w: fbW - 12, h: 22,
              tex: `t=${curT}:\\; R_A=${valA.toFixed(2)},\\; R_B=${valB.toFixed(2)}`,
              fontSize: 12.2, color: P.navy, align: "center"
            });
            S.tex(lg, {
              x: fbX + 6, y: fbY + 28, w: fbW - 12, h: 22,
              tex: `\\Delta R(t) = ${fmtSigned(valA - valB, 2)}`,
              fontSize: 12.2, color: Math.abs(valA - valB) < 0.02 ? P.gold : P.red, align: "center"
            });
          }

          // 底部可拖动时间游标手柄（位于横轴底部 y = py + ph，避免遮挡曲线）
          S.draggable(lg, {
            id: "ch26-b1-cursor",
            x: cxT, y: py + ph, r: 11.5,
            color: P.brand,
            pulse: !isThumb && (isFree || isAulc),
            ctx,
            onDrag(svgX) {
              const frac = clampVal((svgX - px) / pw, 0, 1);
              const snapped = clampVal(Math.round(1 + frac * (B1_T - 1)), 1, B1_T);
              params.inspectT = snapped;
              sim.dispT = snapped;
              sim.userOverride = true;
              syncDockSlider(0, snapped, "t = " + snapped);
            }
          });

          // 左下部：截至时刻 t 的累计积分对比双条 (x: 56..798, y: 636..754)
          lg.appendChild(S.el("rect", {
            x: 56, y: 636, width: 742, height: 118, rx: 12,
            fill: "#F8FAFC", stroke: (hKey === "aulc" || isAulc) ? P.teal : "#CBD5E1",
            "stroke-width": (hKey === "aulc" || isAulc) ? 1.8 : 1.2
          }));
          const cA = data.cumA[curT - 1];
          const cB = data.cumB[curT - 1];
          S.richText(lg, {
            x: 74, y: 644, w: 460, h: 24,
            text: `截至 $t=${curT}$ 的累计曲线下面积 $\\mathrm{AULC}(1..${curT})$`,
            fontSize: 13.6, weight: 800, color: P.navy
          });
          mathPill(lg, S, {
            x: 782, y: 656, w: 224, h: 24, anchor: "end",
            tex: `\\Delta\\mathrm{AULC} = ${fmtSigned(cA - cB, 3)}`,
            color: P.teal, bg: P.tealPale, fontSize: 12.2
          });

          const barX = 216, barW = 468;
          [
            { y: 688, label: "智能体 $A$ 累计面积", val: cA, col: P.teal },
            { y: 724, label: "智能体 $B$ 累计面积", val: cB, col: P.goldLight }
          ].forEach(br => {
            S.richText(lg, { x: 74, y: br.y - 10, w: 136, h: 22, text: br.label, fontSize: 12.6, weight: 700, color: P.ink, align: "right" });
            lg.appendChild(S.el("rect", { x: barX, y: br.y - 10, width: barW, height: 20, rx: 6, fill: "#E2E8F0" }));
            lg.appendChild(S.el("rect", { x: barX, y: br.y - 10, width: Math.max(4, barW * clampVal(br.val, 0, 1)), height: 20, rx: 6, fill: br.col }));
            S.tex(lg, { x: barX + barW + 8, y: br.y - 11, w: 86, h: 22, tex: br.val.toFixed(3), fontSize: 13.4, color: br.col, align: "left" });
          });

          /* ---------- 中间轻量分隔线 ---------- */
          g.appendChild(S.el("line", {
            x1: 816, y1: 160, x2: 816, y2: 754, stroke: "#E2E8F0", "stroke-width": 1.2
          }));

          /* ---------- 右侧开放舞台：FWT / BWT 正反向迁移柱图 + 全程比值诊断 ---------- */
          const rg = S.el("g", { opacity: rightOp });
          g.appendChild(rg);

          S.richText(rg, {
            x: 836, y: 156, w: 460, h: 32,
            text: "正向迁移 $\\mathrm{FWT}$ 与反向迁移 $\\mathrm{BWT}$ 矩阵分解",
            fontSize: 18.0, weight: 800, color: P.navy
          });
          mathPill(rg, S, {
            x: 1548, y: 172, w: 210, h: 28, anchor: "end",
            tex: `\\mathrm{AULC}_A / \\mathrm{AULC}_B = ${data.ratio.toFixed(2)}\\times`,
            color: P.brand, bg: P.pale, fontSize: 12.4
          });

          // 上部：零轴对称双向迁移柱状图 (x: 836..1548, y: 198..490)
          const transHot = isTrans || hKey === "fwt" || hKey === "bwt";
          rg.appendChild(S.el("rect", {
            x: 836, y: 198, width: 712, height: 292, rx: 12,
            fill: P.white,
            stroke: transHot ? P.brand : "#CBD5E1",
            "stroke-width": transHot ? 1.8 : 1.25
          }));

          S.richText(rg, {
            x: 856, y: 208, w: 420, h: 24,
            text: "双向迁移指标对比（正值代表增益，负值代表干扰/遗忘）",
            fontSize: 13.2, weight: 700, color: P.navy
          });

          const zAxisX = 1236; // 零轴中心线
          const halfSpan = 216; // 对应 [-0.70, +0.70]
          const mapM = v => zAxisX + clampVal(v / 0.70, -1, 1) * halfSpan;

          // 正/负区域微底色
          rg.appendChild(S.el("rect", { x: zAxisX - halfSpan, y: 244, width: halfSpan, height: 196, fill: P.redPale, opacity: 0.36 }));
          rg.appendChild(S.el("rect", { x: zAxisX, y: 244, width: halfSpan, height: 196, fill: P.tealPale, opacity: 0.42 }));

          [-0.6, -0.3, 0, 0.3, 0.6].forEach(tv => {
            const xx = mapM(tv);
            rg.appendChild(S.el("line", {
              x1: xx, y1: 244, x2: xx, y2: 440,
              stroke: tv === 0 ? P.slate : "#E2E8F0",
              "stroke-width": tv === 0 ? 1.8 : 1,
              "stroke-dasharray": tv === 0 ? undefined : "4 4"
            }));
            S.mathLabel(rg, { x: xx, y: 458, tex: tv === 0 ? "0" : fmtSigned(tv, 1), size: 11.6, color: tv === 0 ? P.navy : P.subtle, w: 44, h: 20 });
          });

          const mRows = [
            { y: 274, lbl: "智能体 $A$ · $\\mathrm{FWT}$", val: data.fwtA, col: P.teal,      tag: "正向迁移" },
            { y: 320, lbl: "智能体 $B$ · $\\mathrm{FWT}$", val: data.fwtB, col: P.goldLight, tag: "冲击滞后" },
            { y: 368, lbl: "智能体 $A$ · $\\mathrm{BWT}$", val: data.bwtA, col: P.brand,     tag: "稳定保持" },
            { y: 414, lbl: "智能体 $B$ · $\\mathrm{BWT}$", val: data.bwtB, col: P.red,       tag: "灾难遗忘" }
          ];
          mRows.forEach((mr, idx) => {
            if (idx === 2) {
              rg.appendChild(S.el("line", { x1: 856, y1: 344, x2: 1528, y2: 344, stroke: "#E2E8F0", "stroke-width": 1.1 }));
            }
            S.richText(rg, { x: 852, y: mr.y - 11, w: 162, h: 24, text: mr.lbl, fontSize: 13.0, weight: 700, color: P.ink, align: "right" });
            const xEnd = mapM(mr.val);
            const rx = Math.min(zAxisX, xEnd);
            const rw = Math.max(4, Math.abs(xEnd - zAxisX));
            rg.appendChild(S.el("rect", { x: rx, y: mr.y - 12, width: rw, height: 24, rx: 6, fill: mr.col, opacity: 0.88 }));
            const valAnchor = mr.val >= 0 ? "start" : "end";
            const valX = mr.val >= 0 ? xEnd + 8 : xEnd - 8;
            S.mathLabel(rg, { x: valX, y: mr.y, tex: fmtSigned(mr.val, 2), size: 12.6, color: mr.col, anchor: valAnchor, w: 62, h: 22 });
          });

          // 下部：全生命期核心读数卡与单流评测三项铁律 (x: 836..1548, y: 506..754)
          rg.appendChild(S.el("rect", {
            x: 836, y: 506, width: 712, height: 248, rx: 12,
            fill: "#F8FAFC", stroke: "#CBD5E1", "stroke-width": 1.25
          }));

          // 顶部 3 枚精简数值徽章卡
          const kpis = [
            { x: 854, title: "期末快照差", valTex: "0.000", sub: "终点完全重合（幻觉）", col: P.gold, bg: P.goldPale },
            { x: 1084, title: "全程面积比", valTex: `${data.ratio.toFixed(2)}\\times`, sub: `AULC ${data.aulcA.toFixed(2)} 对比 ${data.aulcB.toFixed(2)}`, col: P.teal, bg: P.tealPale },
            { x: 1314, title: "反向遗忘差", valTex: fmtSigned(data.bwtA - data.bwtB, 2), sub: "B 遭受剧烈旧任务坍塌", col: P.red, bg: P.redPale }
          ];
          kpis.forEach(kp => {
            rg.appendChild(S.el("rect", {
              x: kp.x, y: 522, width: 216, height: 96, rx: 10,
              fill: kp.bg, stroke: kp.col, "stroke-opacity": 0.45, "stroke-width": 1.3
            }));
            rg.appendChild(S.el("text", { x: kp.x + 108, y: 544, fill: kp.col, "font-size": 13.0, "font-weight": 800, "text-anchor": "middle" }, kp.title));
            S.tex(rg, { x: kp.x + 12, y: 552, w: 192, h: 32, tex: kp.valTex, fontSize: 20.5, color: P.navy, align: "center" });
            rg.appendChild(S.el("text", { x: kp.x + 108, y: 604, fill: P.slate, "font-size": 11.8, "font-weight": 600, "text-anchor": "middle" }, kp.sub));
          });

          // 底部简明评测原则对照（2 行清晰排版，留白充裕）
          rg.appendChild(S.el("line", { x1: 856, y1: 634, x2: 1528, y2: 634, stroke: "#CBD5E1", "stroke-width": 1.0 }));
          S.richText(rg, {
            x: 856, y: 646, w: 672, h: 46,
            text: "1. 同外生流配对差：单流轨迹不可离线回放，须在同一外生流 $\\xi_i$ 下计全程配对差 $\\Delta_i = \\bar{R}_{T,i}(L) - \\bar{R}_{T,i}(L_0)$。",
            fontSize: 13.4, weight: 600, color: P.ink, lineHeight: 1.45
          });
          S.richText(rg, {
            x: 856, y: 698, w: 672, h: 46,
            text: "2. 等预算四臂解耦：在相同预算 $\\kappa$ 下对照冻结 $F$、当场搜索 $S$、重置 $R$ 与持续写回 $L$，剥离即时算力红利。",
            fontSize: 13.4, weight: 600, color: P.ink, lineHeight: 1.45
          });

          /* ---------- 底部联动 KaTeX 公式条 (y: 772..832) ---------- */
          S.linkedEq(g, {
            x: 56, y: 772, w: 1492, h: 60, fontSize: 15.6, ctx,
            tokens: [
              { tex: "\\mathrm{AULC}(L) = \\frac{1}{T}\\sum_{t=1}^{T} R_L(t)", key: "aulc", color: P.teal, bg: P.tealPale, w: 300 },
              { text: "·", w: 26 },
              { tex: "R_A(T) = R_B(T) = 0.82", key: "snap", color: P.gold, bg: P.goldPale, w: 230 },
              { text: "·", w: 26 },
              { tex: "\\mathrm{FWT}_i = \\frac{\\mathrm{AUC}_i - \\mathrm{AUC}_i^0}{1 - \\mathrm{AUC}_i^0}", key: "fwt", color: P.brand, bg: P.pale, w: 268 },
              { text: "·", w: 26 },
              { tex: "\\mathrm{BWT}_i = P_i(T) - P_i(t_i)", key: "bwt", color: P.red, bg: P.redPale, w: 232 }
            ]
          });
        }
      },

      /* ====================================================================
         节拍 2（算法）：按组最大回撤守卫 (26T11) 与等三预算帕累托前沿
         ==================================================================== */
      {
        tag: "算法",
        shortTitle: "26T11 回撤守卫与三预算前沿",
        title: "按组最大回撤守卫（$\\mathrm{26T11}$）与等三预算帕累托前沿",
        core: "交替遗忘可令均值与 $\\min_g$ 同步递增，唯有按组最大回撤与三预算前沿能封堵伪胜出",
        caption: "左侧精确复现教材 $\\mathrm{26T11}$ 交替遗忘反例，展示总体均值与匿名最小值如何双双被骗，再启用按组跨期最大回撤守卫即时报警；右侧沿算力、交互与内存三切片检视帕累托支配。",
        steps: [
          {
            short: "均值与 $\\min_g$ 同步递增却被交替遗忘欺骗",
            focus: "fooled",
            duration: 7.0,
            caption: "先看左侧教材 $\\mathrm{26T11}$ 精确反例：任务组 $G_1$ 与 $G_2$ 在 $1$ 与 $\\frac{1}{2}-2^{-(k+1)}$ 之间反相交替。令人警惕的是，总体均值 $\\bar{P}(k)$ 与每期匿名最小值 $\\min_g P_g(k)$ 竟然双双严格单调递增，彻底蒙蔽了聚合判据。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              params.mode = "counter";
              params.eps = 0.15;
              params.slice = "compute";
              sim.dispCap = 0.62;
              params.budgetCap = 0.62;
              syncDockToggle(0, 0);
              syncDockToggle(1, 0);
              syncDockSlider(0, 0.15, "0.15");
            }
          },
          {
            short: "按组最大回撤守卫立即标红 $0.625$ 崩塌",
            focus: "guard",
            duration: 7.2,
            caption: "开启按固定分组追踪跨期最大回撤 $\\mathrm{MDD}_{\\mathrm{grp}}$：分组 $G_1$ 在 $k=1\\to 2$ 暴跌 $1.000-0.375=0.625$，分组 $G_2$ 在 $k=2\\to 3$ 暴跌 $0.563$，远超容限 $\\varepsilon=0.15$，红灯警报立即拦截交替遗忘。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              params.mode = "counter";
              params.eps = 0.15;
              syncDockToggle(0, 0);
              syncDockSlider(0, 0.15, "0.15");
            }
          },
          {
            short: "三类不可通约预算切片与帕累托前沿",
            focus: "pareto",
            duration: 7.2,
            caption: "转向右侧等三预算帕累托前沿：算力 $B_{\\mathrm{comp}}$、交互步 $T_{\\mathrm{env}}$ 与内存 $B_{\\mathrm{mem}}$ 不可通约。轻量流式 $S$ 在等算力与等内存切片位于前沿，而在线深搜 $M$ 仅在等交互切片突围，大池重放 $R$ 则始终受持续闭环 $L$ 支配。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              params.slice = "compute";
              syncDockToggle(1, 0);
            }
          },
          {
            short: "切换反例模式、容限 $\\varepsilon$ 与预算切片实验",
            focus: "free",
            duration: 6.8,
            caption: "自由实验模式：点击左侧切换「$\\mathrm{26T11}$ 反例」与「真正稳健持续学习」对照红绿灯判定，点击右侧三个预算切片按钮并拖动蓝色预算上限线，观察帕累托最优学习器如何易主。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
            }
          }
        ],
        controls: [
          {
            id: "mode",
            type: "toggle",
            label: "遗忘模式",
            options: [
              { value: "counter", label: "$\\mathrm{26T11}$ 交替遗忘反例" },
              { value: "robust",  label: "真正稳健持续学习" }
            ],
            default: "counter"
          },
          {
            id: "slice",
            type: "toggle",
            label: "预算切片",
            options: [
              { value: "compute",  label: "等算力" },
              { value: "interact", label: "等交互" },
              { value: "memory",   label: "等内存" }
            ],
            default: "compute"
          },
          {
            id: "eps",
            type: "slider",
            label: "回撤容限 $\\varepsilon$",
            min: 0.05, max: 0.50, step: 0.05, default: 0.15,
            format: v => Number(v).toFixed(2)
          }
        ],
        sim: {
          init(params) {
            return {
              dispCap: 0.62,
              stepClock: 0,
              userOverride: false
            };
          },
          step(sim, dt, params, stepInfo) {
            if (!sim) return;
            const safeDt = clampVal(dt, 0.001, 0.06);
            const focus = (stepInfo && stepInfo.stepFocus) || "free";
            sim.stepClock += safeDt;

            if (!sim.userOverride) {
              if (focus === "pareto") {
                // 在 7.2s 内依次展示等算力 -> 等交互 -> 等内存三个切片
                const sliceOrder = ["compute", "interact", "memory"];
                const idx = Math.min(2, Math.floor(sim.stepClock / 2.35));
                if (params.slice !== sliceOrder[idx]) {
                  params.slice = sliceOrder[idx];
                  syncDockToggle(1, idx);
                }
                sim.dispCap = 0.60 + 0.14 * Math.sin(sim.stepClock * 1.1);
              } else if (focus === "guard") {
                // 第 5 秒短暂切到稳健模式再切回？保持反例状态，清晰展示红色回撤箭
                sim.dispCap += (0.62 - sim.dispCap) * Math.min(1, safeDt * 6);
              }
            }
          },
          onParamChange(sim, key, params) {
            if (!sim) return;
            sim.userOverride = true;
          }
        },
        render(g, progress, params, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const isThumb = !!ctx.isThumbnail;
          const sim = ctx.sim || { dispCap: 0.62, userOverride: true };
          const stepFocus = isThumb ? "free" : (ctx.stepFocus || "free");
          const hKey = ctx.hoverKey || null;

          const mode = params.mode || "counter";
          const isCounter = mode === "counter";
          const eps = clampVal(params.eps || 0.15, 0.05, 0.50);
          const sliceKey = params.slice || "compute";
          const capVal = isThumb ? 0.62 : clampVal(sim.dispCap, 0.20, 0.95);

          const t11 = build26T11Data(mode);
          const par = computeParetoSlice(sliceKey, capVal);

          const isFooled = stepFocus === "fooled";
          const isGuard = stepFocus === "guard";
          const isPareto = stepFocus === "pareto";
          const isFree = stepFocus === "free";

          const leftOp = isPareto ? 0.50 : 1.0;
          const rightOp = (isFooled || isGuard) ? 0.50 : 1.0;

          /* ---------- 左侧开放舞台：26T11 精确交替遗忘反例可视化 ---------- */
          const lg = S.el("g", { opacity: leftOp });
          g.appendChild(lg);

          S.richText(lg, {
            x: 56, y: 156, w: 410, h: 32,
            text: "$\\mathrm{26T11}$ 交替遗忘反例与按组回撤守卫",
            fontSize: 18.0, weight: 800, color: P.navy
          });

          // 舞台内可点击模式切换双胶囊（与底栏同步）
          const modeBtns = [
            { id: "counter", label: "26T11 反例", x: 556, w: 112, idx: 0, col: P.red, bg: P.redPale },
            { id: "robust",  label: "稳健持续",   x: 676, w: 122, idx: 1, col: P.green, bg: P.greenPale }
          ];
          modeBtns.forEach(mb => {
            const active = mode === mb.id;
            const bgG = S.el("g");
            bgG.appendChild(S.el("rect", {
              x: mb.x, y: 157, width: mb.w, height: 28, rx: 14,
              fill: active ? mb.col : P.white,
              stroke: active ? mb.col : "#CBD5E1", "stroke-width": 1.4
            }));
            bgG.appendChild(S.el("text", {
              x: mb.x + mb.w / 2, y: 176,
              fill: active ? P.white : P.slate,
              "font-size": 12.6, "font-weight": 800, "text-anchor": "middle"
            }, mb.label));
            S.clickable(bgG, () => {
              params.mode = mb.id;
              sim.userOverride = true;
              syncDockToggle(0, mb.idx);
              if (ctx.rerender) ctx.rerender();
            });
            lg.appendChild(bgG);
          });

          // 主轨迹绘图区 (x: 56..798, y: 198..582)
          const alertFired = t11.mddMax > eps;
          lg.appendChild(S.el("rect", {
            x: 56, y: 198, width: 742, height: 384, rx: 12,
            fill: P.white,
            stroke: (isGuard || hKey === "mdd") ? (alertFired ? P.red : P.green) : "#CBD5E1",
            "stroke-width": (isGuard || hKey === "mdd") ? 1.8 : 1.25
          }));

          const px = 122, py = 248, pw = 640, ph = 278;
          const sx = k => px + ((k - 1) / (t11.K - 1)) * pw;
          const sy = v => py + ph - clampVal(v, 0, 1.08) / 1.08 * ph;

          // 顶部 4 项清晰水平图例 (y=215)
          const leg2 = [
            { x: 74,  col: P.brand,     dashed: false, txt: "分组 $G_1$" },
            { x: 204, col: P.goldLight, dashed: false, txt: "分组 $G_2$" },
            { x: 334, col: P.green,     dashed: true,  txt: "总体均值 $\\bar{P}(k)$" },
            { x: 526, col: P.teal,      dashed: true,  txt: "跨组最小 $\\min_g$" }
          ];
          leg2.forEach(li => {
            lg.appendChild(S.el("line", {
              x1: li.x, y1: 218, x2: li.x + 24, y2: 218,
              stroke: li.col, "stroke-width": 2.8, "stroke-dasharray": li.dashed ? "5 3" : undefined
            }));
            S.richText(lg, { x: li.x + 30, y: 207, w: 158, h: 22, text: li.txt, fontSize: 12.2, weight: 700, color: li.col });
          });

          // 网格与坐标刻度
          [0, 0.25, 0.50, 0.75, 1.00].forEach(lv => {
            const yy = sy(lv);
            lg.appendChild(S.el("line", {
              x1: px, y1: yy, x2: px + pw, y2: yy,
              stroke: lv === 0 ? P.slate : "#E2E8F0",
              "stroke-width": lv === 0 ? 1.6 : 1
            }));
            S.mathLabel(lg, { x: px - 10, y: yy, tex: lv.toFixed(2), size: 11.6, color: P.subtle, anchor: "end", w: 46, h: 20 });
          });
          lg.appendChild(S.el("line", { x1: px, y1: py, x2: px, y2: py + ph, stroke: P.slate, "stroke-width": 1.6 }));

          for (let k = 1; k <= t11.K; k++) {
            const xx = sx(k);
            lg.appendChild(S.el("line", { x1: xx, y1: py, x2: xx, y2: py + ph, stroke: "#F1F5F9", "stroke-width": 1 }));
            S.mathLabel(lg, { x: xx, y: py + ph + 15, tex: `k=${k}`, size: 11.8, color: P.subtle, w: 42, h: 20 });
          }
          S.richText(lg, {
            x: px + pw / 2 - 140, y: 552, w: 280, h: 22,
            text: "持续评测周期 $k = 1, 2, \\dots, 6$",
            fontSize: 12.6, weight: 700, color: P.slate, align: "center"
          });
          S.mathLabel(lg, { x: 84, y: py - 8, tex: "P_{\\mathrm{pass}}", size: 12.4, color: P.slate, w: 54, h: 22 });

          const mkP = pts => pts.map((pt, i) => `${i === 0 ? "M" : "L"} ${sx(pt[0]).toFixed(1)} ${sy(pt[1]).toFixed(1)}`).join(" ");

          const grpOpacity = isFooled ? 0.36 : 0.96;
          const aggOpacity = isGuard ? 0.45 : 1.0;

          // 分组 G1（蓝）与 G2（金）
          lg.appendChild(S.el("path", { d: mkP(t11.g1), fill: "none", stroke: P.brand, "stroke-width": isGuard ? 3.2 : 2.6, opacity: grpOpacity }));
          lg.appendChild(S.el("path", { d: mkP(t11.g2), fill: "none", stroke: P.goldLight, "stroke-width": isGuard ? 3.2 : 2.6, opacity: grpOpacity }));

          // 总体均值（绿虚线）与匿名最小值（青虚线）
          lg.appendChild(S.el("path", {
            d: mkP(t11.mean), fill: "none", stroke: P.green,
            "stroke-width": (isFooled || hKey === "mean") ? 3.5 : 2.4, "stroke-dasharray": "7 4", opacity: aggOpacity
          }));
          lg.appendChild(S.el("path", {
            d: mkP(t11.minG), fill: "none", stroke: P.teal,
            "stroke-width": (isFooled || hKey === "ming") ? 3.5 : 2.4, "stroke-dasharray": "4 3", opacity: aggOpacity
          }));

          // 各周期圆点
          t11.g1.forEach(pt => lg.appendChild(S.el("circle", { cx: sx(pt[0]), cy: sy(pt[1]), r: 4.5, fill: P.brand, stroke: P.white, "stroke-width": 1.4, opacity: grpOpacity })));
          t11.g2.forEach(pt => lg.appendChild(S.el("circle", { cx: sx(pt[0]), cy: sy(pt[1]), r: 4.5, fill: P.goldLight, stroke: P.white, "stroke-width": 1.4, opacity: grpOpacity })));
          t11.mean.forEach(pt => lg.appendChild(S.el("circle", { cx: sx(pt[0]), cy: sy(pt[1]), r: 4.2, fill: P.green, stroke: P.white, "stroke-width": 1.2, opacity: aggOpacity })));
          t11.minG.forEach(pt => lg.appendChild(S.el("circle", { cx: sx(pt[0]), cy: sy(pt[1]), r: 4.2, fill: P.teal, stroke: P.white, "stroke-width": 1.2, opacity: aggOpacity })));

          // 红色跨期最大回撤标注箭头（反例模式下直观标红 k=1->2 暴跌 0.625 及 k=2->3 暴跌 0.563）
          if (isCounter && !isFooled) {
            const xDrop1 = sx(2);
            const yTop1 = sy(1.0);
            const yBot1 = sy(0.375);
            S.arrow(lg, { x1: xDrop1 - 12, y1: yTop1 + 4, x2: xDrop1 - 12, y2: yBot1 - 4, color: P.red, width: 3.2, marker: "arr-red" });
            mathPill(lg, S, {
              x: xDrop1 + 8, y: (yTop1 + yBot1) / 2 - 26, w: 162, h: 26, anchor: "start",
              text: "$G_1$ 暴跌 $-0.625$", color: P.red, bg: P.redPale, fontSize: 12.0
            });

            const xDrop2 = sx(4);
            const yBot2 = sy(0.5 - Math.pow(2, -5));
            S.arrow(lg, { x1: xDrop2 - 12, y1: yTop1 + 4, x2: xDrop2 - 12, y2: yBot2 - 4, color: P.red, width: 2.3, dashed: true, marker: "arr-red" });
            mathPill(lg, S, {
              x: xDrop2 + 8, y: (yTop1 + yBot2) / 2 + 26, w: 158, h: 24, anchor: "start",
              text: "$G_1$ 再跌 $-0.531$", color: P.red, bg: P.redPale, fontSize: 11.6
            });
          } else if (!isCounter) {
            mathPill(lg, S, {
              x: sx(4), y: sy(0.95), w: 236, h: 26, anchor: "middle",
              text: "双组稳步上升 · 最大回撤仅 $0.02$", color: P.green, bg: P.greenPale, fontSize: 12.0
            });
          }

          // 左下部：3 项审计守卫仪表卡 (x: 56..798, y: 596..754)
          const gCards = [
            {
              x: 56, w: 238,
              title: "总体均值 $\\bar{P}(k)$",
              valTex: isCounter ? "0.625 \\to 0.746\\uparrow" : "0.610 \\to 0.875\\uparrow",
              badge: isCounter ? "被欺骗（误判通过）" : "稳步上升",
              col: isCounter ? P.gold : P.green,
              bg: isCounter ? P.goldPale : P.greenPale,
              hot: isFooled || hKey === "mean"
            },
            {
              x: 308, w: 238,
              title: "跨组最小 $\\min_g P_g(k)$",
              valTex: isCounter ? "0.250 \\to 0.492\\uparrow" : "0.540 \\to 0.850\\uparrow",
              badge: isCounter ? "同样被欺骗（换组垫底）" : "下界抬升",
              col: isCounter ? P.gold : P.teal,
              bg: isCounter ? P.goldPale : P.tealPale,
              hot: isFooled || hKey === "ming"
            },
            {
              x: 560, w: 238,
              title: "按组最大回撤 $\\mathrm{MDD}_{\\mathrm{grp}}$",
              valTex: `${t11.mddMax.toFixed(3)} ${alertFired ? ">" : "\\le"} ${eps.toFixed(2)}`,
              badge: alertFired ? "红灯警报：拦截退化" : "绿灯通过：真复利",
              col: alertFired ? P.red : P.green,
              bg: alertFired ? P.redPale : P.greenPale,
              hot: isGuard || hKey === "mdd"
            }
          ];
          gCards.forEach(gc => {
            lg.appendChild(S.el("rect", {
              x: gc.x, y: 596, width: gc.w, height: 158, rx: 11,
              fill: gc.hot ? gc.bg : P.white,
              stroke: gc.col, "stroke-opacity": gc.hot ? 0.92 : 0.42,
              "stroke-width": gc.hot ? 2.1 : 1.3
            }));
            S.richText(lg, {
              x: gc.x + 8, y: 608, w: gc.w - 16, h: 24,
              text: gc.title, fontSize: 12.8, weight: 800, color: P.navy, align: "center"
            });
            S.tex(lg, {
              x: gc.x + 8, y: 644, w: gc.w - 16, h: 34,
              tex: gc.valTex, fontSize: 15.8, color: gc.col, align: "center"
            });
            mathPill(lg, S, {
              x: gc.x + gc.w / 2, y: 716, w: gc.w - 22, h: 28, anchor: "middle",
              text: gc.badge, color: gc.col, bg: P.white, fontSize: 11.6
            });
          });

          /* ---------- 中间轻量分隔线 ---------- */
          g.appendChild(S.el("line", {
            x1: 816, y1: 160, x2: 816, y2: 754, stroke: "#E2E8F0", "stroke-width": 1.2
          }));

          /* ---------- 右侧开放舞台：等三预算帕累托前沿（等算力 / 等交互 / 等内存） ---------- */
          const rg = S.el("g", { opacity: rightOp });
          g.appendChild(rg);

          S.richText(rg, {
            x: 836, y: 156, w: 340, h: 32,
            text: "等三预算帕累托前沿切片",
            fontSize: 18.0, weight: 800, color: P.navy
          });

          // 右上角 3 枚可点击切片按钮（等算力 / 等交互 / 等内存）
          const sliceBtns = [
            { id: "compute",  label: "等算力", x: 1216, idx: 0, col: P.brand },
            { id: "interact", label: "等交互", x: 1328, idx: 1, col: P.teal },
            { id: "memory",   label: "等内存", x: 1440, idx: 2, col: P.purple }
          ];
          sliceBtns.forEach(sb => {
            const active = sliceKey === sb.id;
            const bG = S.el("g");
            bG.appendChild(S.el("rect", {
              x: sb.x, y: 157, width: 104, height: 28, rx: 14,
              fill: active ? sb.col : P.white,
              stroke: active ? sb.col : "#CBD5E1", "stroke-width": 1.4
            }));
            bG.appendChild(S.el("text", {
              x: sb.x + 52, y: 176,
              fill: active ? P.white : P.slate,
              "font-size": 12.6, "font-weight": 800, "text-anchor": "middle"
            }, sb.label));
            S.clickable(bG, () => {
              params.slice = sb.id;
              sim.userOverride = true;
              syncDockToggle(1, sb.idx);
              if (ctx.rerender) ctx.rerender();
            });
            rg.appendChild(bG);
          });

          // 帕累托散点与前沿曲线图 (x: 836..1548, y: 198..582)
          rg.appendChild(S.el("rect", {
            x: 836, y: 198, width: 712, height: 384, rx: 12,
            fill: P.white,
            stroke: (isPareto || hKey === "budget") ? par.meta.color : "#CBD5E1",
            "stroke-width": (isPareto || hKey === "budget") ? 1.8 : 1.25
          }));

          const rx0 = 910, ry0 = 248, rw = 598, rh = 278;
          const sxC = c => rx0 + clampVal((c - 0.05) / 0.95, 0, 1) * rw;
          const syP = v => ry0 + rh - clampVal((v - 0.30) / 0.68, 0, 1) * rh;

          // 预算上限左侧可行半平面淡色填充
          const capX = sxC(capVal);
          rg.appendChild(S.el("rect", {
            x: rx0, y: ry0, width: Math.max(2, capX - rx0), height: rh,
            fill: par.meta.color, "fill-opacity": 0.06
          }));

          // 网格与刻度
          [0.40, 0.55, 0.70, 0.85, 0.95].forEach(lv => {
            const yy = syP(lv);
            rg.appendChild(S.el("line", { x1: rx0, y1: yy, x2: rx0 + rw, y2: yy, stroke: "#E2E8F0", "stroke-width": 1 }));
            S.mathLabel(rg, { x: rx0 - 10, y: yy, tex: lv.toFixed(2), size: 11.4, color: P.subtle, anchor: "end", w: 46, h: 20 });
          });
          [0.2, 0.4, 0.6, 0.8, 1.0].forEach(lv => {
            const xx = sxC(lv);
            rg.appendChild(S.el("line", { x1: xx, y1: ry0, x2: xx, y2: ry0 + rh, stroke: "#F1F5F9", "stroke-width": 1 }));
            S.mathLabel(rg, { x: xx, y: ry0 + rh + 15, tex: lv.toFixed(1), size: 11.4, color: P.subtle, w: 36, h: 20 });
          });
          rg.appendChild(S.el("line", { x1: rx0, y1: ry0, x2: rx0, y2: ry0 + rh, stroke: P.slate, "stroke-width": 1.6 }));
          rg.appendChild(S.el("line", { x1: rx0, y1: ry0 + rh, x2: rx0 + rw, y2: ry0 + rh, stroke: P.slate, "stroke-width": 1.6 }));

          S.mathLabel(rg, { x: rx0 + rw / 2, y: 562, tex: par.meta.axisTex, size: 12.6, color: P.slate, w: 260, h: 22 });
          S.mathLabel(rg, { x: 874, y: ry0 - 8, tex: "\\mathrm{AULC}", size: 12.4, color: P.slate, w: 58, h: 22 });

          // 顶部图例说明
          rg.appendChild(S.el("circle", { cx: 866, cy: 218, r: 6, fill: par.meta.color }));
          S.richText(rg, { x: 878, y: 207, w: 186, h: 22, text: "帕累托前沿（非支配）", fontSize: 12.2, weight: 700, color: par.meta.color });
          rg.appendChild(S.el("circle", { cx: 1094, cy: 218, r: 6, fill: "#CBD5E1", stroke: P.muted, "stroke-width": 1.5 }));
          S.richText(rg, { x: 1106, y: 207, w: 186, h: 22, text: "受支配点（效率落后）", fontSize: 12.2, weight: 700, color: P.muted });
          mathPill(rg, S, {
            x: 1532, y: 218, w: 196, h: 24, anchor: "end",
            tex: `\\text{预算上限 } ${par.meta.shortTex} \\le ${capVal.toFixed(2)}`,
            color: par.meta.color, bg: "#F8FAFC", fontSize: 11.6
          });

          // 绘制帕累托前沿阶梯与连线
          if (par.frontier.length >= 2) {
            const frontD = par.frontier.map((pt, idx) => `${idx === 0 ? "M" : "L"} ${sxC(pt.cost).toFixed(1)} ${syP(pt.perf).toFixed(1)}`).join(" ");
            rg.appendChild(S.el("path", {
              d: frontD, fill: "none", stroke: par.meta.color, "stroke-width": 3.0, "stroke-linecap": "round"
            }));
          }

          // 从支配者指向受支配点的灰色虚线箭头
          par.pts.forEach(pt => {
            if (pt.dominated && pt.domBy) {
              const x1 = sxC(pt.domBy.cost), y1 = syP(pt.domBy.perf);
              const x2 = sxC(pt.cost), y2 = syP(pt.perf);
              const dx = x2 - x1, dy = y2 - y1, dLen = Math.hypot(dx, dy) || 1;
              S.arrow(rg, {
                x1: x1 + (dx / dLen) * 16, y1: y1 + (dy / dLen) * 16,
                x2: x2 - (dx / dLen) * 16, y2: y2 - (dy / dLen) * 16,
                color: "#94A3B8", width: 1.7, dashed: true, marker: "arr-muted"
              });
            }
          });

          // 可拖动预算上限竖线
          rg.appendChild(S.el("line", {
            x1: capX, y1: ry0, x2: capX, y2: ry0 + rh,
            stroke: par.meta.color, "stroke-width": 1.8, "stroke-dasharray": "5 4"
          }));

          // 5 个候选算法节点（含智能错位标签避免任何遮挡）
          par.pts.forEach(pt => {
            const cx = sxC(pt.cost);
            const cy = syP(pt.perf);
            const isWin = par.bestFeasible && par.bestFeasible.id === pt.id;
            const fillCol = pt.dominated ? "#F1F5F9" : pt.col;
            const strokeCol = pt.dominated ? "#94A3B8" : P.white;
            if (isWin) {
              rg.appendChild(S.el("circle", { cx, cy, r: 21, fill: "none", stroke: P.green, "stroke-width": 2.2, "stroke-dasharray": "4 3" }));
            }
            rg.appendChild(S.el("circle", {
              cx, cy, r: pt.dominated ? 12 : 14,
              fill: fillCol, stroke: strokeCol, "stroke-width": pt.dominated ? 1.8 : 2.6,
              filter: pt.dominated ? undefined : "url(#rlm-shadow)"
            }));
            S.tex(rg, {
              x: cx - 12, y: cy - 11, w: 24, h: 22,
              tex: pt.tex, fontSize: 13.5, color: pt.dominated ? P.slate : P.white, align: "center"
            });

            // 按算法位置分配无遮挡标签偏移（全三切片零重叠）
            let lblX = cx;
            let lblY = cy - 25;
            let lblAlign = "center";
            if (pt.id === "F") {
              lblX = cx + 18;
              lblY = cy;
              lblAlign = "left";
            } else if (pt.id === "R") {
              lblY = cy + 25;
              lblAlign = pt.cost > 0.78 ? "right" : "center";
              if (lblAlign === "right") lblX = cx + 12;
            } else if (pt.id === "S") {
              lblY = cy + 25;
            } else if (pt.id === "M") {
              lblY = cy - 25;
              if (pt.cost > 0.78) { lblAlign = "right"; lblX = cx + 12; }
            } else if (pt.id === "L") {
              lblY = cy - 25;
            }
            const boxX = lblAlign === "left" ? lblX : lblAlign === "right" ? lblX - 114 : lblX - 57;
            S.richText(rg, {
              x: boxX, y: lblY - 10, w: 114, h: 20,
              text: `${pt.name} (${pt.perf.toFixed(2)})`,
              fontSize: 11.4, weight: pt.dominated ? 600 : 800,
              color: pt.dominated ? P.muted : pt.col,
              align: lblAlign
            });
          });

          // 底部可拖动预算上限手柄
          S.draggable(rg, {
            id: "ch26-b2-cap",
            x: capX, y: ry0 + rh, r: 11,
            color: par.meta.color,
            pulse: !isThumb && (isFree || isPareto),
            ctx,
            onDrag(svgX) {
              const frac = clampVal((svgX - rx0) / rw, 0, 1);
              const val = clampVal(0.05 + frac * 0.95, 0.20, 0.95);
              sim.dispCap = Math.round(val * 100) / 100;
              sim.userOverride = true;
            }
          });

          // 右下部：当前预算切片审计结论卡 (x: 836..1548, y: 596..754)
          rg.appendChild(S.el("rect", {
            x: 836, y: 596, width: 712, height: 158, rx: 11,
            fill: "#F8FAFC", stroke: "#CBD5E1", "stroke-width": 1.25
          }));
          const winAlgo = par.bestFeasible;
          const frontStr = par.frontier.map(f => f.tex).join(" \\to ");
          const domStr = par.pts.filter(p => p.dominated).map(p => p.tex).join(",\\,");
          S.richText(rg, {
            x: 856, y: 608, w: 410, h: 24,
            text: `当前切片：${par.meta.label}（预算上限 $${par.meta.shortTex} \\le ${capVal.toFixed(2)}$）`,
            fontSize: 14.0, weight: 800, color: par.meta.color
          });
          if (winAlgo) {
            mathPill(rg, S, {
              x: 1530, y: 620, w: 236, h: 26, anchor: "end",
              text: `预算内最优：$${winAlgo.tex}$ ${winAlgo.name}（$${winAlgo.perf.toFixed(2)}$）`,
              color: P.green, bg: P.greenPale, fontSize: 11.8
            });
          }
          S.richText(rg, {
            x: 856, y: 646, w: 672, h: 26,
            text: `帕累托前沿序：$${frontStr}$；本切片受支配算法：$${domStr || "\\varnothing"}$`,
            fontSize: 13.4, weight: 700, color: P.navy
          });
          S.richText(rg, {
            x: 856, y: 682, w: 672, h: 60,
            text: sliceKey === "compute"
              ? "等算力视角下，在线深搜 $M$ 因单步计算开销过大落入受支配区；拖动上限至 $0.35$ 以下时轻量流式 $S$ 胜出，放宽至 $0.55$ 以上由持续闭环 $L$ 占优。"
              : sliceKey === "interact"
                ? "等交互步视角下，在线深搜 $M$ 以极少环境样本达到 $0.79$ 跻身前沿，轻量流式 $S$ 则因高样本需求落入受支配区——单按步数排名与按算力排名完全反转。"
                : "等内存视角下，重放重置 $R$ 因庞大经验池受 $L$ 与 $M$ 双重支配；压缩分层记忆使 $L$ 与流式 $S$ 共占前沿，证明三预算不可通约须分切片齐报。",
            fontSize: 13.0, weight: 600, color: P.slate, lineHeight: 1.46
          });

          /* ---------- 底部联动 KaTeX 公式条 (y: 772..832) ---------- */
          S.linkedEq(g, {
            x: 56, y: 772, w: 1492, h: 60, fontSize: 15.2, ctx,
            tokens: [
              { tex: "\\bar{P}(k) = \\tfrac{3}{4} - 2^{-(k+2)}\\uparrow", key: "mean", color: P.green, bg: P.greenPale, w: 248 },
              { text: "·", w: 24 },
              { tex: "\\min_g P_g(k) = \\tfrac{1}{2} - 2^{-(k+1)}\\uparrow", key: "ming", color: P.teal, bg: P.tealPale, w: 274 },
              { text: "·", w: 24 },
              { tex: "\\mathrm{MDD}_{\\mathrm{grp}} = \\max_g \\sup_{k'>k}\\bigl(P_g(k) - P_g(k')\\bigr) \\le \\varepsilon", key: "mdd", color: P.red, bg: P.redPale, w: 438 },
              { text: "·", w: 24 },
              { tex: "\\kappa = (T_{\\mathrm{env}},\\, B_{\\mathrm{mem}},\\, B_{\\mathrm{comp}})", key: "budget", color: P.brand, bg: P.pale, w: 256 }
            ]
          });
        }
      },

      /* ====================================================================
         节拍 3（证明）：全书 26 章约束松弛演化总图：从封闭 MDP 到开放持续智能体
         ==================================================================== */
      {
        tag: "证明",
        shortTitle: "26 章约束松弛演化总图",
        title: "全书 $26$ 章约束松弛总图：从封闭 $\\mathrm{MDP}$ 到开放持续智能体",
        core: "全书 $26$ 章逐层撤去六项经典理想假设，每一层松弛均由对应定理与反例闭环收束",
        caption: "左侧为横跨全书六大板块的约束松弛阶梯，右侧为六维经典假设雷达图与代表性形式化定理读数；点击任意阶梯或拖动松弛深度滑块 $m \\in [1, 6]$，透视全书统一理论弧线。",
        steps: [
          {
            short: "阶段 $1\\text{–}3$：撤去已知模型与表格表示",
            focus: "classic",
            duration: 6.8,
            caption: "从第 $1$–$4$ 章封闭已知 $\\mathrm{MDP}$（$\\mathrm{01T01}$）出发，第 $5$–$8$ 章撤去已知模型假设并确立模型规划误差界（$\\mathrm{08T03}$），第 $9$–$12$ 章再撤去表格表示假设迈入深度函数逼近与策略控制。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.dispStage = 1;
              params.stage = 1;
              syncDockSlider(0, 1, "阶段 1");
            }
          },
          {
            short: "阶段 $4\\text{–}5$：撤去免费重置与完全可观测",
            focus: "continual_core",
            duration: 7.0,
            caption: "进入第 $13$–$15$ 章离线、具身与持续总纲后，免费重置假设被撤去；第 $16$–$20$ 章进一步撤去有限回合与完全可观测假设，以平均奖励商空间、单遍流式迹、主观状态构造与并行 $\\mathrm{GVF}$ 读出界（$\\mathrm{19T08}$）替代经典前提。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.dispStage = 4;
              params.stage = 4;
              syncDockSlider(0, 4, "阶段 4");
            }
          },
          {
            short: "阶段 $6$：撤去平稳性与神谕，收束持续智能体",
            focus: "open_world",
            duration: 7.2,
            caption: "在终局第 $21$–$26$ 章，六维经典理想假设全面撤去：面对开放非平稳世界，全书由 $\\mathrm{22A05}$ 效用保护保塑、$\\mathrm{24T12}$ Ashby 必要多样性律与 $\\mathrm{26T11}$ 按组最大回撤守卫共同收束为完整持续智能体闭环。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.dispStage = 6;
              params.stage = 6;
              syncDockSlider(0, 6, "阶段 6");
            }
          },
          {
            short: "点击阶梯或拖动深度 $m$ 自由检视全书脉络",
            focus: "free",
            duration: 6.8,
            caption: "自由探索模式：直接点击左侧任意一阶板块或拖动底部松弛深度手柄 $m \\in [1, 6]$，观察右侧六轴雷达如何收缩、哪些经典假设失效以及哪些代表定理取而代之。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.dispStage = params.stage || 6;
            }
          }
        ],
        controls: [
          {
            id: "stage",
            type: "slider",
            label: "松弛深度 $m$",
            min: 1, max: 6, step: 1, default: 6,
            format: v => "阶段 " + Math.round(v)
          },
          {
            id: "jumpClassic",
            type: "button",
            label: "起点：封闭 $\\mathrm{MDP}$",
            tone: "brand",
            onClick: (p, sim, h) => {
              p.stage = 1;
              if (sim) { sim.dispStage = 1; sim.userOverride = true; }
              syncDockSlider(0, 1, "阶段 1");
              h.rerender();
            }
          },
          {
            id: "jumpOpen",
            type: "button",
            label: "终局：开放持续智能体",
            tone: "teal",
            onClick: (p, sim, h) => {
              p.stage = 6;
              if (sim) { sim.dispStage = 6; sim.userOverride = true; }
              syncDockSlider(0, 6, "阶段 6");
              h.rerender();
            }
          }
        ],
        sim: {
          init(params) {
            return {
              dispStage: params.stage || 6,
              radarCur: COURSE_STAGES[(params.stage || 6) - 1].radar.slice(),
              stepClock: 0,
              userOverride: false
            };
          },
          step(sim, dt, params, stepInfo) {
            if (!sim) return;
            const safeDt = clampVal(dt, 0.001, 0.06);
            const focus = (stepInfo && stepInfo.stepFocus) || "free";
            sim.stepClock += safeDt;

            if (!sim.userOverride) {
              if (focus === "classic") {
                const targetM = sim.stepClock < 2.2 ? 1 : sim.stepClock < 4.5 ? 2 : 3;
                if (params.stage !== targetM) {
                  params.stage = targetM;
                  syncDockSlider(0, targetM, "阶段 " + targetM);
                }
                sim.dispStage = targetM;
              } else if (focus === "continual_core") {
                const targetM = sim.stepClock < 3.4 ? 4 : 5;
                if (params.stage !== targetM) {
                  params.stage = targetM;
                  syncDockSlider(0, targetM, "阶段 " + targetM);
                }
                sim.dispStage = targetM;
              } else if (focus === "open_world") {
                if (params.stage !== 6) {
                  params.stage = 6;
                  syncDockSlider(0, 6, "阶段 6");
                }
                sim.dispStage = 6;
              } else {
                sim.dispStage = params.stage || 6;
              }
            } else {
              sim.dispStage = params.stage || 6;
            }

            // 平滑插值六维雷达顶点，使假设松弛呈现柔和几何收缩动画
            const tgtRadar = COURSE_STAGES[clampVal(Math.round(sim.dispStage), 1, 6) - 1].radar;
            const kBlend = Math.min(1, safeDt * 7.5);
            for (let i = 0; i < 6; i++) {
              sim.radarCur[i] += (tgtRadar[i] - sim.radarCur[i]) * kBlend;
            }
          },
          onParamChange(sim, key, params) {
            if (!sim) return;
            sim.userOverride = true;
            if (key === "stage") sim.dispStage = params.stage;
          }
        },
        render(g, progress, params, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const isThumb = !!ctx.isThumbnail;
          const sim = ctx.sim || { dispStage: params.stage || 6, radarCur: COURSE_STAGES[5].radar.slice(), userOverride: true };
          const stepFocus = isThumb ? "free" : (ctx.stepFocus || "free");
          const hKey = ctx.hoverKey || null;

          const curM = isThumb ? 6 : clampVal(Math.round(sim.dispStage), 1, 6);
          const stageObj = COURSE_STAGES[curM - 1];
          const radarVals = isThumb ? COURSE_STAGES[5].radar : sim.radarCur;

          const relaxedCount = ASSUMPTION_AXES.filter(ax => curM >= ax.relaxAt).length;

          /* ---------- 左侧开放舞台：6 阶段递进约束松弛阶梯 + 底部深度拖柄 ---------- */
          S.richText(g, {
            x: 56, y: 156, w: 480, h: 32,
            text: "全书 $6$ 阶段约束松弛演化阶梯（点击任意阶段）",
            fontSize: 18.0, weight: 800, color: P.navy
          });
          mathPill(g, S, {
            x: 798, y: 172, w: 204, h: 28, anchor: "end",
            text: `已松弛经典假设：$${relaxedCount} / 6$`,
            color: stageObj.color, bg: stageObj.bg, fontSize: 12.2
          });

          // 阶梯舞台外框 (x: 56..798, y: 198..668)
          g.appendChild(S.el("rect", {
            x: 56, y: 198, width: 742, height: 470, rx: 12,
            fill: "#FAFBFD", stroke: "#CBD5E1", "stroke-width": 1.25
          }));

          // 左上角留白区：三条贯穿全书的底层数学主线索引（零遮挡，位于高阶台阶左侧空域）
          g.appendChild(S.el("rect", {
            x: 72, y: 212, width: 222, height: 138, rx: 10,
            fill: P.white, stroke: "#CBD5E1", "stroke-width": 1.15
          }));
          g.appendChild(S.el("text", { x: 86, y: 234, fill: P.navy, "font-size": 13.0, "font-weight": 800 }, "三条底层数学主线"));
          const thMini = [
            { y: 258, col: P.brand, key: "t1", label: "主线一 · 投影不动点" },
            { y: 286, col: P.teal,  key: "t2", label: "主线二 · 非平稳追踪" },
            { y: 314, col: P.gold,  key: "t3", label: "主线三 · 容量与统计界" }
          ];
          thMini.forEach(tm => {
            const hit = hKey === tm.key;
            g.appendChild(S.el("circle", { cx: 92, cy: tm.y - 4, r: hit ? 5.5 : 4.2, fill: tm.col }));
            g.appendChild(S.el("text", {
              x: 104, y: tm.y, fill: hit ? tm.col : P.slate,
              "font-size": 12.2, "font-weight": hit ? 800 : 600
            }, tm.label));
          });
          g.appendChild(S.el("text", { x: 86, y: 339, fill: P.subtle, "font-size": 11.0, "font-weight": 600 }, "悬停底部公式可联动高亮"));

          // 柔和升阶虚线脊柱连接 6 阶（从左下 m=1 升向右上 m=6）
          const stairW = 398, stairH = 62;
          const getStairPos = idx => ({
            x: 72 + idx * 62,
            y: 590 - idx * 74
          });

          for (let i = 0; i < 5; i++) {
            const pA = getStairPos(i);
            const pB = getStairPos(i + 1);
            const activeSeg = (i + 1) < curM;
            g.appendChild(S.el("line", {
              x1: pA.x + 26, y1: pA.y,
              x2: pB.x + 26, y2: pB.y + stairH,
              stroke: activeSeg ? COURSE_STAGES[i + 1].color : "#CBD5E1",
              "stroke-width": activeSeg ? 2.4 : 1.5,
              "stroke-dasharray": activeSeg ? undefined : "4 3"
            }));
          }

          // 绘制 6 个可点击阶梯卡片
          COURSE_STAGES.forEach((st, idx) => {
            const pos = getStairPos(idx);
            const isNow = st.m === curM;
            const isPast = st.m < curM;
            const op = isNow ? 1.0 : isPast ? 0.88 : 0.44;
            const sg = S.el("g", { opacity: op });

            sg.appendChild(S.el("rect", {
              x: pos.x, y: pos.y, width: stairW, height: stairH, rx: 10,
              fill: isNow ? st.bg : P.white,
              stroke: st.color,
              "stroke-opacity": isNow ? 1.0 : 0.55,
              "stroke-width": isNow ? 2.5 : 1.3,
              filter: isNow ? "url(#rlm-shadow)" : undefined
            }));

            // 左侧阶段编号徽标
            sg.appendChild(S.el("rect", {
              x: pos.x + 10, y: pos.y + 10, width: 78, height: 22, rx: 5,
              fill: st.color
            }));
            sg.appendChild(S.el("text", {
              x: pos.x + 49, y: pos.y + 25, fill: P.white,
              "font-size": 11.8, "font-weight": 800, "text-anchor": "middle"
            }, st.chs));

            // 阶段主标题
            sg.appendChild(S.el("text", {
              x: pos.x + 98, y: pos.y + 26, fill: P.navy,
              "font-size": 14.2, "font-weight": 800
            }, st.title));

            // 第二行：撤去的假设标签
            sg.appendChild(S.el("text", {
              x: pos.x + 12, y: pos.y + 50, fill: st.color,
              "font-size": 12.0, "font-weight": 700
            }, st.relaxedLabel));

            // 右上角选中指示点
            if (isNow) {
              sg.appendChild(S.el("circle", {
                cx: pos.x + stairW - 18, cy: pos.y + 20, r: 5.5, fill: st.color
              }));
            }

            S.clickable(sg, () => {
              params.stage = st.m;
              sim.dispStage = st.m;
              sim.userOverride = true;
              syncDockSlider(0, st.m, "阶段 " + st.m);
              if (ctx.rerender) ctx.rerender();
            });
            g.appendChild(sg);
          });

          // 底部松弛深度拖轨 + S.draggable 手柄 m ∈ [1, 6] (x: 56..798, y: 682..754)
          g.appendChild(S.el("rect", {
            x: 56, y: 682, width: 742, height: 72, rx: 12,
            fill: "#F8FAFC", stroke: "#CBD5E1", "stroke-width": 1.2
          }));
          S.richText(g, {
            x: 74, y: 690, w: 220, h: 22,
            text: "拖动松弛深度 $m \\in [1, 6]$",
            fontSize: 12.8, weight: 800, color: P.navy
          });

          const trX0 = 132, trX1 = 746, trY = 724;
          const mapM = mVal => trX0 + ((clampVal(mVal, 1, 6) - 1) / 5) * (trX1 - trX0);
          g.appendChild(S.el("line", { x1: trX0, y1: trY, x2: trX1, y2: trY, stroke: "#CBD5E1", "stroke-width": 5, "stroke-linecap": "round" }));
          g.appendChild(S.el("line", { x1: trX0, y1: trY, x2: mapM(curM), y2: trY, stroke: stageObj.color, "stroke-width": 5, "stroke-linecap": "round" }));

          for (let m = 1; m <= 6; m++) {
            const mx = mapM(m);
            const lit = m <= curM;
            const mg = S.el("g");
            mg.appendChild(S.el("circle", {
              cx: mx, cy: trY, r: 6.5,
              fill: lit ? COURSE_STAGES[m - 1].color : P.white,
              stroke: lit ? COURSE_STAGES[m - 1].color : "#94A3B8", "stroke-width": 2
            }));
            S.mathLabel(mg, { x: mx, y: trY + 19, tex: `m=${m}`, size: 11.2, color: m === curM ? stageObj.color : P.subtle, w: 40, h: 18 });
            S.clickable(mg, () => {
              params.stage = m;
              sim.dispStage = m;
              sim.userOverride = true;
              syncDockSlider(0, m, "阶段 " + m);
              if (ctx.rerender) ctx.rerender();
            });
            g.appendChild(mg);
          }

          S.draggable(g, {
            id: "ch26-b3-depth",
            x: mapM(curM), y: trY, r: 11.5,
            color: stageObj.color,
            pulse: !isThumb && stepFocus === "free",
            ctx,
            onDrag(svgX) {
              const frac = clampVal((svgX - trX0) / (trX1 - trX0), 0, 1);
              const snapped = clampVal(Math.round(1 + frac * 5), 1, 6);
              params.stage = snapped;
              sim.dispStage = snapped;
              sim.userOverride = true;
              syncDockSlider(0, snapped, "阶段 " + snapped);
            }
          });

          /* ---------- 中间轻量分隔线 ---------- */
          g.appendChild(S.el("line", {
            x1: 816, y1: 160, x2: 816, y2: 754, stroke: "#E2E8F0", "stroke-width": 1.2
          }));

          /* ---------- 右侧开放舞台：6 轴经典假设雷达 + 阶段保证与核心定理脊柱 ---------- */
          S.richText(g, {
            x: 836, y: 156, w: 460, h: 32,
            text: "六维经典假设雷达与替代数学保证",
            fontSize: 18.0, weight: 800, color: P.navy
          });
          mathPill(g, S, {
            x: 1548, y: 172, w: 182, h: 28, anchor: "end",
            text: `当前：${stageObj.chs}`,
            color: stageObj.color, bg: stageObj.bg, fontSize: 12.2
          });

          // 上半区：六轴雷达图 + 六项假设实时状态清单 (x: 836..1548, y: 198..486)
          g.appendChild(S.el("rect", {
            x: 836, y: 198, width: 712, height: 288, rx: 12,
            fill: P.white, stroke: "#CBD5E1", "stroke-width": 1.25
          }));

          const rcx = 1028, rcy = 344, radMax = 96;
          const axisPt = (idx, rFrac) => {
            const ang = -Math.PI / 2 + (idx * Math.PI) / 3;
            return [rcx + Math.cos(ang) * radMax * rFrac, rcy + Math.sin(ang) * radMax * rFrac];
          };

          // 3 层参考正六边形
          [0.33, 0.66, 1.0].forEach((lv, li) => {
            const poly = ASSUMPTION_AXES.map((_, i) => axisPt(i, lv).map(v => v.toFixed(1)).join(",")).join(" ");
            g.appendChild(S.el("polygon", {
              points: poly, fill: li === 2 ? "#F8FAFC" : "none",
              stroke: li === 2 ? "#CBD5E1" : "#E2E8F0",
              "stroke-width": li === 2 ? 1.3 : 1.0,
              "stroke-dasharray": li === 2 ? "4 3" : undefined
            }));
          });

          // 6 条径向轴线与顶点外侧标签
          ASSUMPTION_AXES.forEach((ax, i) => {
            const [ex, ey] = axisPt(i, 1.0);
            const relaxed = curM >= ax.relaxAt;
            g.appendChild(S.el("line", {
              x1: rcx, y1: rcy, x2: ex, y2: ey,
              stroke: relaxed ? "#FCA5A5" : "#CBD5E1", "stroke-width": 1.2
            }));
            const [lx, ly] = axisPt(i, 1.28);
            g.appendChild(S.el("text", {
              x: lx, y: ly + 4,
              fill: relaxed ? P.red : P.navy,
              "font-size": 12.0, "font-weight": 800, "text-anchor": "middle"
            }, ax.short));
          });

          // 当前阶段动态六边形多边形
          const curPoly = radarVals.map((rv, i) => axisPt(i, rv).map(v => v.toFixed(1)).join(",")).join(" ");
          g.appendChild(S.el("polygon", {
            points: curPoly,
            fill: stageObj.color, "fill-opacity": 0.18,
            stroke: stageObj.color, "stroke-width": 2.6, "stroke-linejoin": "round"
          }));
          radarVals.forEach((rv, i) => {
            const [vx, vy] = axisPt(i, rv);
            const relaxed = curM >= ASSUMPTION_AXES[i].relaxAt;
            g.appendChild(S.el("circle", {
              cx: vx, cy: vy, r: 4.8,
              fill: relaxed ? P.red : P.brand, stroke: P.white, "stroke-width": 1.6
            }));
          });

          // 雷达中心提示
          g.appendChild(S.el("text", {
            x: rcx, y: rcy + 4, fill: stageObj.color,
            "font-size": 12.2, "font-weight": 800, "text-anchor": "middle"
          }, `${6 - relaxedCount}/6 保留`));

          // 右上侧：6 项假设状态清单 (x: 1216..1532, y: 214..472)
          g.appendChild(S.el("text", { x: 1222, y: 226, fill: P.navy, "font-size": 13.4, "font-weight": 800 }, "经典前提保留与撤去状态"));
          ASSUMPTION_AXES.forEach((ax, i) => {
            const ry = 242 + i * 38;
            const relaxed = curM >= ax.relaxAt;
            const justRelaxed = curM === ax.relaxAt;
            g.appendChild(S.el("rect", {
              x: 1220, y: ry, width: 310, height: 32, rx: 7,
              fill: justRelaxed ? P.redPale : (relaxed ? "#FEF2F2" : "#F8FAFC"),
              stroke: justRelaxed ? P.red : (relaxed ? "#FECACA" : "#E2E8F0"),
              "stroke-width": justRelaxed ? 1.6 : 1.0
            }));
            g.appendChild(S.el("circle", {
              cx: 1236, cy: ry + 16, r: 4.5,
              fill: relaxed ? P.red : P.brand
            }));
            g.appendChild(S.el("text", {
              x: 1250, y: ry + 20,
              fill: relaxed ? P.red : P.navy,
              "font-size": 12.8, "font-weight": 700
            }, ax.name));
            g.appendChild(S.el("text", {
              x: 1518, y: ry + 20,
              fill: relaxed ? P.red : P.teal,
              "font-size": 11.8, "font-weight": 800, "text-anchor": "end"
            }, relaxed ? `已撤去（${ax.ch} 起）` : "经典前提保留"));
          });

          // 下半区：当前阶段替代数学保证 + 全书 6 项代表定理脊柱 (x: 836..1548, y: 500..754)
          g.appendChild(S.el("rect", {
            x: 836, y: 500, width: 712, height: 254, rx: 12,
            fill: "#F8FAFC", stroke: stageObj.color, "stroke-opacity": 0.55, "stroke-width": 1.5
          }));

          // 阶段标题与内容综述
          S.richText(g, {
            x: 856, y: 512, w: 672, h: 24,
            text: `阶段 ${curM}（${stageObj.chs}）· ${stageObj.title}：${stageObj.shortDesc}`,
            fontSize: 13.8, weight: 800, color: stageObj.color
          });
          S.richText(g, {
            x: 856, y: 540, w: 672, h: 26,
            text: `替代保证：${stageObj.guarantee}`,
            fontSize: 13.0, weight: 600, color: P.ink
          });

          // 核心公式展示框
          g.appendChild(S.el("rect", {
            x: 856, y: 572, width: 672, height: 50, rx: 9,
            fill: P.white, stroke: stageObj.color, "stroke-opacity": 0.35, "stroke-width": 1.2
          }));
          S.tex(g, {
            x: 864, y: 576, w: 656, h: 42,
            tex: stageObj.eqTex, fontSize: 15.2, color: P.navy, align: "center"
          });

          // 本阶段代表定理说明
          S.richText(g, {
            x: 856, y: 632, w: 672, h: 24,
            text: `代表性定理/反例：${stageObj.thmDesc}`,
            fontSize: 12.8, weight: 700, color: P.slate
          });

          // 全书 6 项代表定理脊柱（01T01 · 08T03 · 19T08 · 22A05 · 24T12 · 26T11，点击可直达对应阶段）
          g.appendChild(S.el("line", { x1: 856, y1: 666, x2: 1528, y2: 666, stroke: "#CBD5E1", "stroke-width": 1.0 }));
          const spW = 104, spGap = 9;
          SPINE_THEOREMS.forEach((st, idx) => {
            const sx0 = 856 + idx * (spW + spGap);
            const isHit = stageObj.theorems.indexOf(st.id) >= 0;
            const reached = curM >= st.stage;
            const tg = S.el("g", { opacity: isHit ? 1.0 : reached ? 0.78 : 0.42 });
            tg.appendChild(S.el("rect", {
              x: sx0, y: 678, width: spW, height: 62, rx: 8,
              fill: isHit ? st.color : P.white,
              stroke: st.color, "stroke-width": isHit ? 2.0 : 1.2
            }));
            S.tex(tg, {
              x: sx0 + 4, y: 682, w: spW - 8, h: 24,
              tex: `\\mathrm{${st.id}}`, fontSize: 13.0, color: isHit ? P.white : st.color, align: "center"
            });
            tg.appendChild(S.el("text", {
              x: sx0 + spW / 2, y: 726,
              fill: isHit ? P.white : P.slate,
              "font-size": 11.4, "font-weight": 700, "text-anchor": "middle"
            }, st.title));
            S.clickable(tg, () => {
              params.stage = st.stage;
              sim.dispStage = st.stage;
              sim.userOverride = true;
              syncDockSlider(0, st.stage, "阶段 " + st.stage);
              if (ctx.rerender) ctx.rerender();
            });
            g.appendChild(tg);
          });

          /* ---------- 底部联动 KaTeX 公式条 (y: 772..832) ---------- */
          S.linkedEq(g, {
            x: 56, y: 772, w: 1492, h: 60, fontSize: 15.2, ctx,
            tokens: [
              { tex: "\\Pi_{\\Phi_t,D_t}\\mathcal{T}_t\\hat{v} = \\hat{v}", key: "t1", color: P.brand, bg: P.pale, w: 220 },
              { text: "·", w: 24 },
              { tex: "\\dot{\\mathbf{w}} = -\\mathbf{P}_t A_t(\\mathbf{w}-\\mathbf{w}_t^*) + \\dot{\\mathbf{w}}_t^*", key: "t2", color: P.teal, bg: P.tealPale, w: 354 },
              { text: "·", w: 24 },
              { tex: "\\mathfrak{E} + \\mathfrak{P} \\le m", key: "t3", color: P.gold, bg: P.goldPale, w: 186 },
              { text: "·", w: 24 },
              { tex: "\\Delta_i = \\bar{R}_{T,i}(L) - \\bar{R}_{T,i}(L_0)", key: "guard", color: P.red, bg: P.redPale, w: 280 }
            ]
          });
        }
      },

      /* ====================================================================
         节拍 4（自测）：第 26 章随堂数学自测（完整离线 KaTeX 排版）
         ==================================================================== */
      {
        tag: "自测",
        shortTitle: "随堂数学自测",
        title: "第 $26$ 章随堂数学自测：$\\mathrm{AULC}$、$\\mathrm{26T11}$ 守卫与三预算前沿",
        core: "检验全生命期积分、$\\mathrm{26T11}$ 按组最大回撤精确计算与等三预算帕累托不可通约性",
        caption: "完成全书收官章节的 $3$ 道随堂数学自测题（含 $\\mathrm{26T11}$ 按组最大回撤精确计算），巩固全生命期评价与 $26$ 章统一框架。",
        duration: 4,
        render(g, progress, params, S) {
          const P = S.P;
          const cols = [
            {
              x: 56, title: "一、全生命期积分与迁移", accent: P.brand, bg: P.pale,
              lines: [
                "全生命期在线积分：$\\mathrm{AULC}(L) = \\frac{1}{T}\\sum_{t=1}^{T} R_L(t)$，破除终点快照幻觉",
                "同外生流配对差：$\\Delta_i = \\bar{R}_{T,i}(L) - \\bar{R}_{T,i}(L_0)$，单流不可离线回放",
                "前向与反向迁移：$\\mathrm{FWT}_i$ 衡量新任务加速，$\\mathrm{BWT}_i = P_i(T) - P_i(t_i)$ 捕获旧任务遗忘"
              ]
            },
            {
              x: 558, title: "二、$\\mathrm{26T11}$ 守卫与三预算前沿", accent: P.teal, bg: P.tealPale,
              lines: [
                "交替遗忘反例：$G_1, G_2$ 轮流取 $1$ 与 $\\frac{1}{2}-2^{-(k+1)}$，均值与 $\\min_g$ 均严格递增",
                "按组最大回撤守卫：对每个固定分组 $g$ 强制 $\\sup_{k'>k}(P_g(k) - P_g(k')) \\le \\varepsilon$",
                "等三预算帕累托切片：算力 $B_{\\mathrm{comp}}$、交互 $T_{\\mathrm{env}}$ 与内存 $B_{\\mathrm{mem}}$ 不可通约须齐报"
              ]
            },
            {
              x: 1060, title: "三、全书 $26$ 章统一收束", accent: P.gold, bg: P.goldPale,
              lines: [
                "六阶段逐层撤去已知模型、表格、免费重置、全可观测、平稳性与外部神谕",
                "三条核心主线：投影不动点 $\\Pi\\mathcal{T}\\hat{v}=\\hat{v}$、非平稳追踪动力学、有限容量统计界",
                "核心定理脊柱：$\\mathrm{01T01} \\to \\mathrm{08T03} \\to \\mathrm{19T08} \\to \\mathrm{22A05}/\\mathrm{24T12}/\\mathrm{26T11}$"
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
                text: ln, fontSize: 15.2, weight: 600, color: P.ink, lineHeight: 1.48
              });
            });
          });
        },
        questions: [
          {
            type: "choice",
            prompt: "1. 在无重置持续强化学习评测中，若两个学习器在期末 $t=T$ 交出相同的最终快照分 $R_A(T)=R_B(T)=0.82$，为什么必须补充全生命期曲线下面积 $\\mathrm{AULC}$ 与正反向迁移指标？",
            options: [
              "因为期末快照完全抹平了跨体制切换后的恢复速度、探索损耗与中途遗忘深谷，无法区分稳健持续学习器与中途崩塌、仅靠末期高成本重训追平的滞后者",
              "因为期末快照分在数学上永远不能超过 $0.50$",
              "因为 $\\mathrm{AULC}$ 只需运行一次单臂离线日志回放即可无偏估计",
              "因为正向迁移 $\\mathrm{FWT}$ 与反向迁移 $\\mathrm{BWT}$ 必定恒为正值"
            ],
            answer: 0,
            explain: "两个学习器完全可能在终局 $t=T$ 取得相同的快照分，但稳健持续学习器凭借正向迁移（$\\mathrm{FWT}>0$）与低遗忘（$\\mathrm{BWT}\\approx 0$）在全生命期累积远高于滞后重训者的曲线下面积 $\\mathrm{AULC}$。"
          },
          {
            type: "choice",
            prompt: "2. 根据教材 $\\mathrm{26T11}$ 的两组交替遗忘反例，为什么即便总体平均通过率 $\\bar{P}(k)=\\frac{3}{4}-2^{-(k+2)}$ 与匿名最低组通过率 $\\min_g P_{\\mathrm{pass},g}(k)=\\frac{1}{2}-2^{-(k+1)}$ 同步严格递增，仍不能排除分组遗忘？",
            options: [
              "因为 $\\min_g$ 只能在任务数大于 $10$ 时使用",
              "因为匿名 $\\min_g$ 每轮都会更换垫底分组的身份：当分组 $G_1$ 与 $G_2$ 轮流从 $1$ 暴跌至不足 $\\frac{1}{2}$ 时，均值与每期最低分仍可单调抬升，唯有按固定分组约束跨期最大回撤 $\\sup_{k'>k}(P_g(k)-P_g(k'))\\le\\varepsilon$ 才能封堵漏洞",
              "因为总体通过率严格递增必然导致每个分组通过率同时递减",
              "因为交替遗忘只会降低等算力切片表现，不影响任务通过率"
            ],
            answer: 1,
            explain: "聚合指标与每期匿名最小值 $\\min_g$ 允许算法「轮流牺牲不同固定分组」而维持指标单调上升；按固定分组追踪跨期最大回撤 $\\mathrm{MDD}_{\\mathrm{grp}}$ 可立即揭露超过 $0.50$ 的反复崩塌。"
          },
          {
            type: "number",
            prompt: "3. 在 $\\mathrm{26T11}$ 精确交替遗忘序列中，固定分组 $G_1$ 在前 $4$ 个周期的通过率依次为 $P_{G_1}(1)=1.00$、$P_{G_1}(2)=\\frac{1}{2}-2^{-3}=0.375$、$P_{G_1}(3)=1.00$、$P_{G_1}(4)=\\frac{1}{2}-2^{-5}=0.46875$。请问分组 $G_1$ 的跨期最大回撤 $\\max_{1\\le k_1<k_2\\le 4}\\bigl(P_{G_1}(k_1)-P_{G_1}(k_2)\\bigr)$ 等于多少？（支持填小数 $0.625$ 或分数 $5/8$）",
            answer: 0.625,
            tol: 0.005,
            explain: "固定追踪分组 $G_1$，其历史峰值在 $k_1=1$ 处为 $1.000$，随后在 $k_2=2$ 处跌至最低谷 $0.375$，故跨期最大回撤为 $1.000 - 0.375 = 0.625 = 5/8$。"
          }
        ]
      }
    ]
  });
})();
