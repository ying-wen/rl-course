/* ==========================================================================
   第 5 章：无模型预测：MC 与 TD(0) (v2.1 分步引导与离线 KaTeX 版)
   4 节拍交互式矢量动画 · 严格对齐 Slides v2.1 Academic Blue 视觉语言
   泥地四步轨迹对照 · 20 种子偏差方差仿真 · A-B 批量确定等价性证明
   ========================================================================== */
(function () {
  "use strict";

  /* ==================== 通用数学与 KaTeX 渲染辅助 ==================== */
  const GAMMA_MUD = 0.9;
  const PSLIP_MUD = 0.9;
  const TRUE_V_S4 = (1 - PSLIP_MUD) / (1 - GAMMA_MUD * PSLIP_MUD); // 10/19 ≈ 0.526316
  const TRUE_V_S7 = GAMMA_MUD * TRUE_V_S4;                          //  9/19 ≈ 0.473684

  const GRID_TEX = [
    ["\\mathrm{S1}", "\\mathrm{S2}", "\\mathrm{G}"],
    ["\\mathrm{S3}", "\\text{墙}", "\\mathrm{S4}"],
    ["\\mathrm{S5}", "\\mathrm{S6}", "\\mathrm{S7}"]
  ];

  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) >>> 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function fmtTeXSigned(v, digits = 3) {
    const n = Number(v);
    if (!isFinite(n) || Math.abs(n) < 5e-5) return "+0." + "0".repeat(digits);
    return (n >= 0 ? "+" : "-") + Math.abs(n).toFixed(digits);
  }

  function mathPill(parent, S, {
    x, y, w, h = 28, text, tex,
    color = S.P.brand, bg = S.P.pale, border,
    fontSize = 13, weight = 700, anchor = "start", opacity = 1
  }) {
    let wBox = w;
    if (!wBox) {
      const clean = String(tex || text || "").replace(/\\[a-zA-Z]+/g, "x").replace(/[{}^_$]/g, "");
      let est = 0;
      for (let i = 0; i < clean.length; i++) {
        est += clean.charCodeAt(i) > 255 ? fontSize * 1.05 : fontSize * 0.65;
      }
      wBox = Math.max(68, est + 26);
    }
    const rx0 = anchor === "middle" ? x - wBox / 2 : anchor === "end" ? x - wBox : x;
    const ry0 = y - h / 2;
    const g = S.el("g", { opacity });
    g.appendChild(S.el("rect", {
      x: rx0, y: ry0, width: wBox, height: h, rx: h / 2,
      fill: bg, stroke: border || color, "stroke-opacity": 0.42, "stroke-width": 1.25
    }));
    const fo = S.el("foreignObject", { x: rx0 + 4, y: ry0, width: Math.max(10, wBox - 8), height: h });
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

  /* ========================================================================
     BEAT 1 MODEL: 泥地四步轨迹 S7 -> S4 -> S4 -> S4 -> G 上的 MC 与 TD(0)
     ======================================================================== */
  const B1_TRAJ_CELLS = [[2, 2], [1, 2], [1, 2], [1, 2], [0, 2]];
  const B1_STATE_NAMES = ["S7", "S4", "S4", "S4", "G"];
  const B1_REWARDS = [0, 0, 0, 1]; // R_1, R_2, R_3, R_4
  const B1_STEP_DESC = [
    "向上步入泥地",
    "泥地第 1 次打滑",
    "泥地第 2 次打滑",
    "脱困抵达终点"
  ];

  function getBeat1InitValues(preset) {
    if (preset === "zero") return { S7: 0.0, S4: 0.0 };
    return { S7: 0.40, S4: 0.50 }; // 与教材例 5.2 完全一致
  }

  function computeBeat1Trace(alpha, preset) {
    const v0 = getBeat1InitValues(preset);
    const td = { S7: v0.S7, S4: v0.S4 };
    const tdSnaps = [{ t: 0, S7: td.S7, S4: td.S4, step: null }];
    const tdSteps = [];

    for (let k = 0; k < 4; k++) {
      const sFrom = B1_STATE_NAMES[k];
      const sTo = B1_STATE_NAMES[k + 1];
      const r = B1_REWARDS[k];
      const vOld = td[sFrom];
      const vNext = sTo === "G" ? 0.0 : td[sTo];
      const target = r + GAMMA_MUD * vNext;
      const delta = target - vOld;
      const vNew = vOld + alpha * delta;
      td[sFrom] = vNew;

      const rec = {
        k, tFrom: k, tTo: k + 1,
        sFrom, sTo, r, vOld, vNext, target, delta, vNew,
        isTerminal: sTo === "G",
        isSlip: sFrom === sTo,
        desc: B1_STEP_DESC[k]
      };
      tdSteps.push(rec);
      tdSnaps.push({ t: k + 1, S7: td.S7, S4: td.S4, step: rec });
    }

    // 首次访问 MC：直到 t = 4 抵达 G 后一次性回传完整回报
    const G3 = 1.0;
    const G2 = GAMMA_MUD * G3;       // 0.900
    const G1 = GAMMA_MUD * G2;       // 0.810 (S4 首次访问)
    const G0 = GAMMA_MUD * G1;       // 0.729 (S7 首次访问)
    const mcEndS4 = v0.S4 + alpha * (G1 - v0.S4);
    const mcEndS7 = v0.S7 + alpha * (G0 - v0.S7);

    const mcSnaps = [
      { t: 0, S7: v0.S7, S4: v0.S4, settled: false, buffered: 0 },
      { t: 1, S7: v0.S7, S4: v0.S4, settled: false, buffered: 1 },
      { t: 2, S7: v0.S7, S4: v0.S4, settled: false, buffered: 2 },
      { t: 3, S7: v0.S7, S4: v0.S4, settled: false, buffered: 3 },
      { t: 4, S7: mcEndS7, S4: mcEndS4, settled: true, buffered: 4 }
    ];

    return {
      v0, tdSnaps, tdSteps, mcSnaps,
      returns: { G0, G1, G2, G3 },
      mcDeltaS7: mcEndS7 - v0.S7,
      mcDeltaS4: mcEndS4 - v0.S4
    };
  }

  function makeBeat1State(startSettled) {
    return {
      mode: startSettled ? "free" : "step01",
      stepFloat: startSettled ? 4.0 : 0.0,
      targetStep: startSettled ? 4 : 0,
      phaseTime: 0.0,
      mcSweep: startSettled ? 1.0 : 0.0,
      replayAll: false,
      flashPulse: 0.0
    };
  }

  /* ========================================================================
     BEAT 2 MODEL: 20 种子同轨迹流 MC vs TD(0) 偏差-方差仿真 (K = 120 局)
     ======================================================================== */
  const B2_MAX_EP = 120;
  const B2_SEEDS = 20;
  const B2_BASE_SEED = 5087;
  const B2_SIM_CACHE = {};

  function computeBeat2Ensemble(alpha, v0, seedShift) {
    const key = `${alpha.toFixed(2)}_${v0.toFixed(2)}_${seedShift}`;
    if (B2_SIM_CACHE[key]) return B2_SIM_CACHE[key];

    const mcS4All = Array.from({ length: B2_MAX_EP + 1 }, () => new Float64Array(B2_SEEDS));
    const tdS4All = Array.from({ length: B2_MAX_EP + 1 }, () => new Float64Array(B2_SEEDS));
    const rmseMc = new Float64Array(B2_MAX_EP + 1);
    const rmseTd = new Float64Array(B2_MAX_EP + 1);
    const singleMcS4 = new Float64Array(B2_MAX_EP + 1);
    const singleTdS4 = new Float64Array(B2_MAX_EP + 1);
    const mcS7Mean = new Float64Array(B2_MAX_EP + 1);
    const tdS7Mean = new Float64Array(B2_MAX_EP + 1);

    const initErr = Math.sqrt(0.5 * (Math.pow(v0 - TRUE_V_S4, 2) + Math.pow(v0 - TRUE_V_S7, 2)));
    rmseMc[0] = initErr;
    rmseTd[0] = initErr;

    // 公平单局有效收缩率配对：泥地 S4 每局平均访问 10 次且单步收缩率 μ = 1 - γ·p = 0.19，
    // 回合末冻结表累加 TD 误差的期望漂移为 1.9*(v_π(S4)-V(S4))，故取 α_S4 = α/2 使单局收缩率
    // (1 - 0.95α) 与首访 MC 的 (1 - α) 严格对齐，纯正展现初值自举偏差与低方差优势。
    const alphaS4TD = alpha * 0.5;

    for (let r = 0; r < B2_SEEDS; r++) {
      const rng = mulberry32(B2_BASE_SEED + seedShift * 1009 + r * 313);
      let m4 = v0, m7 = v0, t4 = v0, t7 = v0;
      mcS4All[0][r] = m4;
      tdS4All[0][r] = t4;
      mcS7Mean[0] += m7 / B2_SEEDS;
      tdS7Mean[0] += t7 / B2_SEEDS;
      if (r === 0) {
        singleMcS4[0] = m4;
        singleTdS4[0] = t4;
      }

      for (let ep = 1; ep <= B2_MAX_EP; ep++) {
        let slips = 0;
        while (slips < 200 && rng() < PSLIP_MUD) slips++;

        // 同轨迹首访 MC（常步长 α）
        const g4 = Math.pow(GAMMA_MUD, slips);
        const g7 = GAMMA_MUD * g4;
        m7 += alpha * (g7 - m7);
        m4 += alpha * (g4 - m4);

        // 同轨迹回合冻结表 TD(0)（无终局顺序近因伪影）
        const d7 = GAMMA_MUD * t4 - t7;
        const d4 = slips * (GAMMA_MUD * t4 - t4) + (1.0 - t4);
        t7 += alpha * d7;
        t4 = Math.max(-0.2, Math.min(1.4, t4 + alphaS4TD * d4));

        mcS4All[ep][r] = m4;
        tdS4All[ep][r] = t4;
        mcS7Mean[ep] += m7 / B2_SEEDS;
        tdS7Mean[ep] += t7 / B2_SEEDS;
        rmseMc[ep] += Math.sqrt(0.5 * (Math.pow(m4 - TRUE_V_S4, 2) + Math.pow(m7 - TRUE_V_S7, 2))) / B2_SEEDS;
        rmseTd[ep] += Math.sqrt(0.5 * (Math.pow(t4 - TRUE_V_S4, 2) + Math.pow(t7 - TRUE_V_S7, 2))) / B2_SEEDS;

        if (r === 0) {
          singleMcS4[ep] = m4;
          singleTdS4[ep] = t4;
        }
      }
    }

    const mcMean = new Float64Array(B2_MAX_EP + 1);
    const mcStd = new Float64Array(B2_MAX_EP + 1);
    const tdMean = new Float64Array(B2_MAX_EP + 1);
    const tdStd = new Float64Array(B2_MAX_EP + 1);

    for (let ep = 0; ep <= B2_MAX_EP; ep++) {
      let sm = 0, st = 0;
      for (let r = 0; r < B2_SEEDS; r++) {
        sm += mcS4All[ep][r];
        st += tdS4All[ep][r];
      }
      const um = sm / B2_SEEDS;
      const ut = st / B2_SEEDS;
      mcMean[ep] = um;
      tdMean[ep] = ut;
      let vm = 0, vt = 0;
      for (let r = 0; r < B2_SEEDS; r++) {
        vm += Math.pow(mcS4All[ep][r] - um, 2);
        vt += Math.pow(tdS4All[ep][r] - ut, 2);
      }
      mcStd[ep] = Math.sqrt(vm / B2_SEEDS);
      tdStd[ep] = Math.sqrt(vt / B2_SEEDS);
    }

    let crossEp = null;
    for (let ep = 6; ep <= B2_MAX_EP; ep++) {
      if (rmseTd[ep] < rmseMc[ep] && rmseTd[ep - 1] >= rmseMc[ep - 1]) {
        crossEp = ep;
        break;
      }
    }

    const out = {
      mcMean, mcStd, tdMean, tdStd,
      mcS7Mean, tdS7Mean,
      rmseMc, rmseTd,
      singleMcS4, singleTdS4,
      crossEp
    };
    B2_SIM_CACHE[key] = out;
    return out;
  }

  function makeBeat2State() {
    return {
      curEp: 120,
      targetEp: 120,
      seedShift: 0,
      playRate: 10
    };
  }

  /* ========================================================================
     BEAT 3 MODEL: 经典 A-B 批量确定等价性数据集
     ======================================================================== */
  const B3_MAX_EPS = 14;

  function makeClassicABDataset() {
    // 1 条 A,0,B,0 + 6 条 B,1 + 1 条 B,0 = 8 条
    return [
      { kind: "AB0" },
      { kind: "B1" }, { kind: "B1" }, { kind: "B1" },
      { kind: "B1" }, { kind: "B1" }, { kind: "B1" },
      { kind: "B0" }
    ];
  }

  function makeBeat3State() {
    return {
      episodes: makeClassicABDataset(),
      scanFloat: 8.0,
      propPhase: 0.0,
      lastEditedIdx: -1
    };
  }

  function computeABStats(episodes, gamma) {
    let nAB0 = 0, nB1 = 0, nB0 = 0;
    for (let i = 0; i < episodes.length; i++) {
      const k = episodes[i].kind;
      if (k === "AB0") nAB0++;
      else if (k === "B1") nB1++;
      else nB0++;
    }
    const totalB = nAB0 + nB1 + nB0; // 每条轨迹都访问 B 一次
    const nBZeroTotal = nAB0 + nB0;
    const pB1 = totalB > 0 ? nB1 / totalB : 0;
    const pB0 = totalB > 0 ? nBZeroTotal / totalB : 0;
    const vMcA = 0.0;
    const vMcB = pB1;
    const vTdB = pB1;
    const vTdA = gamma * pB1;
    return {
      totalK: episodes.length,
      nAB0, nB1, nB0, totalB, nBZeroTotal,
      pB1, pB0, vMcA, vMcB, vTdB, vTdA
    };
  }

  /* ========================================================================
     REGISTER CHAPTER 5
     ======================================================================== */
  window.RLMorph.register({
    id: "ch05",
    num: 5,
    title: "无模型预测：MC 与 TD(0)",
    subtitle: "泥地四步轨迹上的 MC 与 TD(0) 更新对比、20 种子偏差方差与收敛曲线，以及经典 A–B 两态批量确定等价性证明",
    takeaway: "撤去转移概率后，无模型预测只能依赖交互样本：蒙特卡洛（MC）等待整回合结束用完整回报无偏更新但方差较高；时序差分 TD(0) 每步利用后继估值自举即时更新，以可衰减的初始偏差换取更低方差与持续任务适用性；在有限批量数据上，批量 MC 最小化训练集平方误差，批量 TD(0) 则收敛至经验极大似然 MDP 的确定等价解。",
    tags: ["无模型预测", "蒙特卡洛 MC", "时序差分 TD(0)", "偏差方差权衡", "确定等价性"],
    beats: [
      /* ====================================================================
         Beat 1 (概念): 泥地四步轨迹上的 MC 与 TD(0) 更新对比
         ==================================================================== */
      {
        tag: "概念",
        title: "泥地四步轨迹上的 MC 与 $\\mathrm{TD}(0)$ 更新对比",
        shortTitle: "四步轨迹：MC vs TD(0)",
        core: "沿同一条 4 步泥地轨迹 $\\mathrm{S7}\\to\\mathrm{S4}\\to\\mathrm{S4}\\to\\mathrm{S4}\\to\\mathrm{G}$（$R_4=+1,\\;\\gamma=0.9$）：$\\mathrm{TD}(0)$ 每步即用 $R_{t+1}+\\gamma V(S_{t+1})$ 自举更新，MC 则等待回合终止后以完整回报 $G_t$ 一次性结算",
        caption: "对比同一条四步泥地轨迹上 MC 与 $\\mathrm{TD}(0)$ 的更新时机与数值变化：依次观察第 $1$ 步即时自举、泥地连续打滑中的负向修正，以及抵达终点后的 MC 整局回传结算。",
        steps: [
          {
            short: "步 t=0→1：TD(0) 即时自举，MC 等待",
            focus: "step01",
            duration: 7.0,
            caption: "步骤 $t=0 \\to 1$：智能体从 $\\mathrm{S7}$ 迈入泥地 $\\mathrm{S4}$（$R_1=0$）。$\\mathrm{TD}(0)$ 立即读取当前估值 $V(\\mathrm{S4})$ 算出一步目标 $Y_0 = R_1 + \\gamma V(\\mathrm{S4})$ 并实时更新 $V(\\mathrm{S7})$；而 MC 因回合尚未结束，只能缓存转移并处于等待状态。",
            onEnter(sim) {
              sim.mode = "step01";
              sim.stepFloat = 0.0;
              sim.targetStep = 1;
              sim.phaseTime = 0.0;
              sim.mcSweep = 0.0;
              sim.replayAll = false;
            }
          },
          {
            short: "步 t=1→3：泥地打滑中的逐步修正",
            focus: "step13",
            duration: 7.5,
            caption: "步骤 $t=1 \\to 3$：智能体在 $\\mathrm{S4}$ 连续两次原地打滑（$R_2=R_3=0$）。每次打滑都立刻产生负向 TD 误差 $\\delta_t = \\gamma V(\\mathrm{S4}) - V(\\mathrm{S4}) < 0$，推动 $\\mathrm{TD}(0)$ 逐步下调 $V(\\mathrm{S4})$；MC 仍未见到终点，价值表保持完全冻结。",
            onEnter(sim) {
              sim.mode = "step13";
              sim.stepFloat = 1.0;
              sim.targetStep = 3;
              sim.phaseTime = 0.0;
              sim.mcSweep = 0.0;
              sim.replayAll = false;
            }
          },
          {
            short: "步 t=4 达终点：MC 整局回传结算",
            focus: "step4",
            duration: 7.5,
            caption: "步骤 $t=4$ 抵达终点 $\\mathrm{G}$（$R_4=+1$）：$\\mathrm{TD}(0)$ 仅对当前出发格 $\\mathrm{S4}$ 完成第 $4$ 次单步更新（目标 $Y_3=1$）；此时 MC 终于获得完整回合回报 $G_1 = \\gamma^2 = 0.810$ 与 $G_0 = \\gamma^3 = 0.729$，沿轨迹一次性倒推结算 $V_{\\mathrm{MC}}(\\mathrm{S4})$ 与 $V_{\\mathrm{MC}}(\\mathrm{S7})$。",
            onEnter(sim) {
              sim.mode = "step4";
              sim.stepFloat = 3.0;
              sim.targetStep = 4;
              sim.phaseTime = 0.0;
              sim.mcSweep = 0.0;
              sim.replayAll = false;
            }
          },
          {
            short: "自由调节步长 α 与单步重演",
            focus: "free",
            duration: 7.0,
            caption: "自由探索模式：拖动步长 $\\alpha$ 或切换初值 $V_0$，点击时间轴节点 $t=0\\dots 4$ 或下方「单步推进」「重演四步轨迹」按钮，逐项检验 MC 与 $\\mathrm{TD}(0)$ 的实时计算细节。",
            onEnter(sim) {
              sim.mode = "free";
              sim.stepFloat = 4.0;
              sim.targetStep = 4;
              sim.mcSweep = 1.0;
              sim.replayAll = false;
            }
          }
        ],
        controls: [
          {
            id: "alpha",
            type: "slider",
            label: "步长 $\\alpha$",
            min: 0.10, max: 0.80, step: 0.05, default: 0.20,
            format: v => v.toFixed(2)
          },
          {
            id: "initPreset",
            type: "toggle",
            label: "初始估值 $V_0$",
            options: [
              { value: "prior", label: "例 5.2 初值 $(0.4, 0.5)$" },
              { value: "zero", label: "全零初值 $(0, 0)$" }
            ],
            default: "prior"
          },
          {
            id: "stepNext",
            type: "button",
            label: "单步推进 ($+1$ 步)",
            tone: "teal",
            onClick(_p, sim, h) {
              if (!sim) return;
              sim.mode = "free";
              sim.replayAll = false;
              const cur = Math.floor(sim.targetStep + 1e-6);
              if (cur >= 4) {
                sim.stepFloat = 0.0;
                sim.targetStep = 0;
                sim.mcSweep = 0.0;
              } else {
                sim.targetStep = cur + 1;
                sim.stepFloat = sim.targetStep;
                sim.mcSweep = sim.targetStep >= 4 ? 1.0 : 0.0;
              }
              sim.flashPulse = 1.0;
              h.rerender();
            }
          },
          {
            id: "replayAll",
            type: "button",
            label: "重演四步轨迹",
            tone: "gold",
            onClick(_p, sim, h) {
              if (!sim) return;
              sim.mode = "free";
              sim.replayAll = true;
              sim.stepFloat = 0.0;
              sim.targetStep = 4;
              sim.phaseTime = 0.0;
              sim.mcSweep = 0.0;
              h.rerender();
            }
          }
        ],
        sim: {
          init() {
            return makeBeat1State(true);
          },
          step(sim, dt, _params, stepInfo) {
            if (!sim) return;
            const focus = (stepInfo && stepInfo.stepFocus) || sim.mode || "free";
            sim.phaseTime += dt;
            if (sim.flashPulse > 0) sim.flashPulse = Math.max(0, sim.flashPulse - dt * 0.9);

            if (sim.replayAll) {
              // 冷静四步重演：约 7.2 秒走完 4 步，抵达后展开 MC 回传弧
              if (sim.stepFloat < 4.0) {
                sim.stepFloat = Math.min(4.0, sim.stepFloat + dt * 0.56);
              } else {
                sim.mcSweep = Math.min(1.0, sim.mcSweep + dt * 0.68);
                if (sim.mcSweep >= 1.0) sim.replayAll = false;
              }
              return;
            }

            if (focus === "step01") {
              // 0 -> 1 在前 2.2 秒平稳滑行，其余时间静置供细读
              const tMove = Math.min(1.0, Math.max(0.0, (sim.phaseTime - 0.55) / 1.95));
              sim.stepFloat = 1.0 * (1 - Math.pow(1 - tMove, 3));
              sim.targetStep = sim.stepFloat >= 0.96 ? 1 : 0;
              sim.mcSweep = 0.0;
            } else if (focus === "step13") {
              // 1 -> 2 (0.4..2.0s), 停顿阅读 (2.0..3.1s), 2 -> 3 (3.1..4.7s), 静置阅读
              if (sim.phaseTime < 0.4) {
                sim.stepFloat = 1.0;
              } else if (sim.phaseTime < 2.0) {
                const u = (sim.phaseTime - 0.4) / 1.6;
                sim.stepFloat = 1.0 + (1 - Math.pow(1 - u, 3));
              } else if (sim.phaseTime < 3.1) {
                sim.stepFloat = 2.0;
              } else if (sim.phaseTime < 4.7) {
                const u = (sim.phaseTime - 3.1) / 1.6;
                sim.stepFloat = 2.0 + (1 - Math.pow(1 - u, 3));
              } else {
                sim.stepFloat = 3.0;
              }
              sim.targetStep = Math.floor(sim.stepFloat + 0.04);
              sim.mcSweep = 0.0;
            } else if (focus === "step4") {
              // 3 -> 4 (0.4..2.2s), 随后 2.2..4.1s 温和展开 MC 回传弧
              if (sim.phaseTime < 0.4) {
                sim.stepFloat = 3.0;
                sim.mcSweep = 0.0;
              } else if (sim.phaseTime < 2.2) {
                const u = (sim.phaseTime - 0.4) / 1.8;
                sim.stepFloat = 3.0 + (1 - Math.pow(1 - u, 3));
                sim.mcSweep = 0.0;
              } else {
                sim.stepFloat = 4.0;
                sim.mcSweep = Math.min(1.0, (sim.phaseTime - 2.2) / 1.9);
              }
              sim.targetStep = sim.stepFloat >= 3.96 ? 4 : 3;
            } else {
              // 自由模式下平滑追随用户点击的目标步数
              const diff = sim.targetStep - sim.stepFloat;
              if (Math.abs(diff) > 0.005) {
                const dir = diff > 0 ? 1 : -1;
                sim.stepFloat += dir * Math.min(Math.abs(diff), dt * 1.15);
              } else {
                sim.stepFloat = sim.targetStep;
              }
              if (sim.stepFloat >= 3.98) {
                sim.mcSweep = Math.min(1.0, sim.mcSweep + dt * 0.72);
              } else {
                sim.mcSweep = 0.0;
              }
            }
          }
        },
        render(g, _progress, params, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const sim = ctx.sim || makeBeat1State(true);
          const stepFocus = ctx.isThumbnail ? "free" : (ctx.stepFocus || "free");
          const hKey = ctx.hoverKey || null;
          const alpha = params.alpha;
          const trace = computeBeat1Trace(alpha, params.initPreset);

          const sf = ctx.isThumbnail ? 4.0 : S.clamp(sim.stepFloat, 0, 4);
          const completedStep = Math.floor(sf + 0.04); // 0..4
          const frac = sf - Math.floor(sf);
          const mcSweep = ctx.isThumbnail ? 1.0 : sim.mcSweep;
          const isGoalReached = completedStep >= 4;

          const tdNow = trace.tdSnaps[completedStep];
          const mcNow = trace.mcSnaps[completedStep];
          const activeTdRec = completedStep > 0 ? trace.tdSteps[completedStep - 1] : null;

          /* ---------- TOP STEP GUIDE STRIP (y: 148..178) ---------- */
          const hintMap = {
            step01: "步骤 ① $t=0\\to 1$：$\\mathrm{TD}(0)$ 借 $V(\\mathrm{S4})$ 立即自举更新 $\\mathrm{S7}$，MC 冻结等待回合结束",
            step13: "步骤 ② $t=1\\to 3$：每次泥地打滑即时产生 $\\delta_t < 0$ 修正 $V_{\\mathrm{TD}}(\\mathrm{S4})$，MC 仍在缓存轨迹",
            step4: "步骤 ③ $t=4$ 抵达 $\\mathrm{G}$：$\\mathrm{TD}(0)$ 完成第 $4$ 步更新，MC 一次性回传完整回报 $G_1, G_0$",
            free: "自由探索：点击下方时间轴节点 $t=0\\dots 4$ 或调节步长 $\\alpha$，对照两类预测方法的每步数值变化"
          };
          S.richText(g, {
            x: 52, y: 150, w: 1180, h: 28,
            text: hintMap[stepFocus] || hintMap.free,
            fontSize: 14.5, weight: 700, color: P.brand
          });
          mathPill(g, S, {
            x: 1550, y: 162, anchor: "end", w: 286, h: 28,
            text: `当前时刻 $t = ${completedStep} / 4$ · 步长 $\\alpha = ${alpha.toFixed(2)}$`,
            color: P.navy, bg: "#F1F5F9", border: "#CBD5E1", fontSize: 13
          });

          /* ================================================================
             LEFT ZONE (x: 52..618): 3×3 泥地网格 + 5 节点交互时间轴
             ================================================================ */
          const gx = 104, gy = 194, cs = 128, pad = 6;
          const cellCenter = (r, c) => [gx + (c + 0.5) * cs, gy + (r + 0.5) * cs];

          g.appendChild(S.el("rect", {
            x: gx - 10, y: gy - 10, width: cs * 3 + 20, height: cs * 3 + 20, rx: 14,
            fill: "#F8FAFC", stroke: "#E2E8F0", "stroke-width": 1.2
          }));

          for (let r = 0; r < 3; r++) {
            for (let c = 0; c < 3; c++) {
              const cx = gx + c * cs + pad / 2;
              const cy = gy + r * cs + pad / 2;
              const w = cs - pad, h = cs - pad;
              const [mx, my] = cellCenter(r, c);
              const isWall = r === 1 && c === 1;
              const isGoal = r === 0 && c === 2;
              const isMud = r === 1 && c === 2;
              const isStart = r === 2 && c === 2;
              const activeCol = c === 2;

              const tileG = S.el("g", { opacity: activeCol || isWall ? 1 : 0.45 });
              let fill = P.white, stroke = "#CBD5E1", sw = 1.4;
              if (isWall) { fill = "#1E293B"; stroke = "#0F172A"; }
              else if (isGoal) { fill = P.goldPale; stroke = isGoalReached ? P.gold : P.goldLight; sw = isGoalReached ? 2.8 : 2.1; }
              else if (isMud) {
                fill = "#FEF3C7";
                stroke = activeTdRec && activeTdRec.sFrom === "S4" ? P.teal : P.gold;
                sw = activeTdRec && activeTdRec.sFrom === "S4" ? 2.8 : 2.1;
              } else if (isStart) {
                fill = P.pale;
                stroke = activeTdRec && activeTdRec.sFrom === "S7" ? P.teal : P.brand;
                sw = activeTdRec && activeTdRec.sFrom === "S7" ? 2.8 : 2.1;
              }

              tileG.appendChild(S.el("rect", {
                x: cx, y: cy, width: w, height: h, rx: 10,
                fill, stroke, "stroke-width": sw
              }));

              if (isWall) {
                tileG.appendChild(S.el("text", {
                  x: mx, y: my + 7, fill: "#CBD5E1",
                  "font-size": 18, "font-weight": 800, "text-anchor": "middle"
                }, "墙"));
              } else if (isGoal) {
                if (isGoalReached) {
                  tileG.appendChild(S.el("circle", {
                    cx: mx, cy: my, r: 44, fill: "url(#glow-gold)", opacity: 0.78
                  }));
                }
                S.richText(tileG, {
                  x: cx + 8, y: cy + 6, w: w - 16, h: 22,
                  text: "$\\mathrm{G}$ 终点", fontSize: 13.5, weight: 800, color: P.gold
                });
                S.tex(tileG, {
                  x: cx + 6, y: my - 15, w: w - 12, h: 32,
                  tex: "R_4 = +1", fontSize: 18, color: P.gold
                });
                S.tex(tileG, {
                  x: cx + 6, y: cy + h - 26, w: w - 12, h: 22,
                  tex: "V(\\mathrm{G})=0", fontSize: 12, color: P.muted
                });
                S.clickable(tileG, () => {
                  sim.mode = "free"; sim.replayAll = false;
                  sim.targetStep = 4; sim.stepFloat = 4; sim.mcSweep = 1.0;
                  if (ctx.rerender) ctx.rerender();
                });
              } else if (isMud || isStart) {
                const sKey = isMud ? "S4" : "S7";
                S.richText(tileG, {
                  x: cx + 8, y: cy + 6, w: w - 16, h: 22,
                  text: isMud ? "$\\mathrm{S4}$ 泥地" : "$\\mathrm{S7}$ 起点",
                  fontSize: 13.2, weight: 800, color: isMud ? P.gold : P.brand
                });
                // 格内同时显示实时 TD 与 MC 估值芯片
                tileG.appendChild(S.el("rect", {
                  x: cx + 7, y: cy + 36, width: w - 14, height: 34, rx: 6,
                  fill: P.tealPale, stroke: P.teal, "stroke-opacity": 0.45, "stroke-width": 1.1
                }));
                S.tex(tileG, {
                  x: cx + 8, y: cy + 38, w: w - 16, h: 30,
                  tex: `\\mathrm{TD}: ${tdNow[sKey].toFixed(3)}`, fontSize: 13.2, color: P.teal
                });
                tileG.appendChild(S.el("rect", {
                  x: cx + 7, y: cy + 76, width: w - 14, height: 34, rx: 6,
                  fill: mcNow.settled ? P.goldPale : "#F1F5F9",
                  stroke: mcNow.settled ? P.gold : "#CBD5E1", "stroke-opacity": 0.65, "stroke-width": 1.1
                }));
                S.tex(tileG, {
                  x: cx + 8, y: cy + 78, w: w - 16, h: 30,
                  tex: `\\mathrm{MC}: ${mcNow[sKey].toFixed(3)}`, fontSize: 13.2,
                  color: mcNow.settled ? P.gold : P.subtle
                });
                S.clickable(tileG, () => {
                  sim.mode = "free"; sim.replayAll = false;
                  const nxt = isStart ? 0 : (completedStep === 1 ? 2 : completedStep === 2 ? 3 : 1);
                  sim.targetStep = nxt; sim.stepFloat = nxt; sim.mcSweep = 0.0;
                  if (ctx.rerender) ctx.rerender();
                });
              } else {
                S.tex(tileG, {
                  x: cx + 6, y: cy + 8, w: w - 12, h: 24,
                  tex: GRID_TEX[r][c], fontSize: 13.5, color: P.subtle, align: "left"
                });
              }
              g.appendChild(tileG);
            }
          }

          // 轨迹指示弧：S7->S4, S4 自环打滑弧, S4->G
          const [s7x, s7y] = cellCenter(2, 2);
          const [s4x, s4y] = cellCenter(1, 2);
          const [gx0, gy0] = cellCenter(0, 2);
          g.appendChild(S.el("path", {
            d: `M ${s7x + 48} ${s7y - 16} Q ${s7x + 76} ${(s7y + s4y) / 2} ${s4x + 48} ${s4y + 18}`,
            fill: "none", stroke: sf >= 0.8 ? P.teal : "#CBD5E1",
            "stroke-width": sf >= 0.8 ? 2.4 : 1.5, "stroke-dasharray": sf >= 0.8 ? undefined : "5 4",
            "marker-end": sf >= 0.8 ? "url(#arr-teal)" : "url(#arr-muted)"
          }));
          // S4 泥地自环弧
          const slipActive = sf >= 1.1 && sf < 3.5;
          g.appendChild(S.el("path", {
            d: `M ${s4x + 56} ${s4y - 18} C ${s4x + 106} ${s4y - 46}, ${s4x + 106} ${s4y + 46}, ${s4x + 56} ${s4y + 18}`,
            fill: "none", stroke: sf >= 1.8 ? P.gold : "#CBD5E1",
            "stroke-width": slipActive ? 2.8 : 1.7, "stroke-dasharray": sf >= 1.8 ? undefined : "5 4",
            "marker-end": sf >= 1.8 ? "url(#arr-gold)" : "url(#arr-muted)"
          }));
          S.richText(g, {
            x: s4x + 104, y: s4y - 16, w: 84, h: 32,
            text: "打滑 $\\times 2$", fontSize: 12.5, weight: 700,
            color: sf >= 1.8 ? P.gold : P.subtle
          });
          // S4 -> G 弧
          g.appendChild(S.el("path", {
            d: `M ${s4x + 48} ${s4y - 18} Q ${s4x + 76} ${(s4y + gy0) / 2} ${gx0 + 48} ${gy0 + 18}`,
            fill: "none", stroke: sf >= 3.6 ? P.green : "#CBD5E1",
            "stroke-width": sf >= 3.6 ? 2.6 : 1.5, "stroke-dasharray": sf >= 3.6 ? undefined : "5 4",
            "marker-end": sf >= 3.6 ? "url(#arr-green)" : "url(#arr-muted)"
          }));

          // 平滑移动的智能体圆点（停驻格子右上角，避免遮挡 TD/MC 数值框；打滑时沿自环轻柔绕弧）
          const idx0 = Math.min(3, Math.floor(sf));
          const c0 = B1_TRAJ_CELLS[idx0];
          const c1 = B1_TRAJ_CELLS[Math.min(4, idx0 + 1)];
          const [p0x, p0y] = cellCenter(c0[0], c0[1]);
          const [p1x, p1y] = cellCenter(c1[0], c1[1]);
          const offX = 44, offY = -44;
          let ax, ay;
          if (c0[0] === c1[0] && c0[1] === c1[1] && frac > 0.02 && frac < 0.98) {
            const ang = frac * Math.PI;
            ax = p0x + offX + 34 * Math.sin(ang);
            ay = p0y + offY + 24 * Math.sin(ang * 2) * 0.55;
          } else {
            ax = S.lerp(p0x + offX, p1x + offX, S.easeInOut(frac));
            ay = S.lerp(p0y + offY, p1y + offY, S.easeInOut(frac));
          }
          g.appendChild(S.el("circle", { cx: ax, cy: ay, r: 17, fill: "url(#glow-teal)", opacity: 0.9 }));
          g.appendChild(S.el("circle", {
            cx: ax, cy: ay, r: 10.5, fill: P.navy, stroke: P.white, "stroke-width": 2.8,
            filter: "url(#rlm-shadow)"
          }));

          /* ---------- INTERACTIVE 5-NODE STEP TIMELINE (x: 52..618, y: 604..754) ---------- */
          g.appendChild(S.el("rect", {
            x: 52, y: 604, width: 566, height: 150, rx: 12,
            fill: "#F8FAFC", stroke: "#CBD5E1", "stroke-width": 1.2
          }));
          S.richText(g, {
            x: 68, y: 612, w: 360, h: 24,
            text: "四步轨迹时间轴（点击任一时刻跳转）", fontSize: 13.5, weight: 800, color: P.navy
          });
          S.richText(g, {
            x: 424, y: 612, w: 180, h: 24,
            text: "青点 $\\mathrm{TD}$ · 金弧 $\\mathrm{MC}$", fontSize: 12.2, weight: 700, color: P.muted, align: "right"
          });

          const tlY = 682;
          const tlXs = [96, 212, 328, 444, 560];
          const nodeLbls = ["\\mathrm{S7}", "\\mathrm{S4}", "\\mathrm{S4}", "\\mathrm{S4}", "\\mathrm{G}"];

          // 连接线段与奖励标注
          for (let k = 0; k < 4; k++) {
            const doneSeg = sf >= k + 0.96;
            const segProg = S.clamp(sf - k, 0, 1);
            g.appendChild(S.el("line", {
              x1: tlXs[k] + 20, y1: tlY, x2: tlXs[k + 1] - 20, y2: tlY,
              stroke: "#E2E8F0", "stroke-width": 3.5, "stroke-linecap": "round"
            }));
            if (segProg > 0.01) {
              g.appendChild(S.el("line", {
                x1: tlXs[k] + 20, y1: tlY,
                x2: S.lerp(tlXs[k] + 20, tlXs[k + 1] - 20, segProg), y2: tlY,
                stroke: k === 3 ? P.green : P.teal, "stroke-width": 3.5, "stroke-linecap": "round"
              }));
            }
            const midX = (tlXs[k] + tlXs[k + 1]) / 2;
            S.mathLabel(g, {
              x: midX, y: tlY - 19, w: 72, h: 22,
              tex: `R_${k + 1}=${B1_REWARDS[k] === 1 ? "+1" : "0"}`,
              size: 12, color: B1_REWARDS[k] === 1 ? P.green : P.muted
            });
            // 每步下方的 TD 即时更新小点
            g.appendChild(S.el("circle", {
              cx: midX, cy: tlY + 21, r: doneSeg ? 5.2 : 3.4,
              fill: doneSeg ? P.teal : "#CBD5E1", stroke: P.white, "stroke-width": 1.3
            }));
            if (doneSeg) {
              S.mathLabel(g, {
                x: midX, y: tlY + 37, w: 58, h: 20,
                tex: `\\delta_${k}`, size: 11.4, color: P.teal
              });
            }
          }

          // MC 终局回传金色弧（从 t=4 回到 t=1 和 t=0）
          if (mcSweep > 0.03) {
            const arcOp = S.easeOut(mcSweep);
            const pathG1 = `M ${tlXs[4]} ${tlY + 20} Q ${(tlXs[4] + tlXs[1]) / 2} ${tlY + 68} ${tlXs[1] + 8} ${tlY + 22}`;
            const pathG0 = `M ${tlXs[4]} ${tlY + 20} Q ${(tlXs[4] + tlXs[0]) / 2} ${tlY + 80} ${tlXs[0] + 8} ${tlY + 22}`;
            g.appendChild(S.el("path", {
              d: pathG1, fill: "none", stroke: P.gold, "stroke-width": 2.2,
              "stroke-dasharray": "6 4", opacity: arcOp, "marker-end": "url(#arr-gold)"
            }));
            g.appendChild(S.el("path", {
              d: pathG0, fill: "none", stroke: P.gold, "stroke-width": 2.5,
              opacity: arcOp, "marker-end": "url(#arr-gold)"
            }));
            S.mathLabel(g, {
              x: (tlXs[4] + tlXs[0]) / 2, y: tlY + 57, w: 196, h: 22,
              tex: "G_1=0.81,\\; G_0=0.729", size: 12, color: P.gold,
              bg: P.goldPale, border: P.gold, opacity: arcOp
            });
          } else {
            S.richText(g, {
              x: 78, y: tlY + 46, w: 510, h: 22,
              text: "MC 等待终点 $\\mathrm{G}$ 出现后再一次性回传完整回报 $G_t$",
              fontSize: 12.2, weight: 600, color: P.gold, align: "center", opacity: 0.85
            });
          }

          // 5 个可点击时间节点
          for (let i = 0; i < 5; i++) {
            const reached = sf >= i - 0.05;
            const isCur = completedStep === i;
            const ng = S.el("g");
            ng.appendChild(S.el("circle", {
              cx: tlXs[i], cy: tlY, r: isCur ? 20 : 17.5,
              fill: i === 4 && reached ? P.gold : (isCur ? P.brand : (reached ? P.white : "#F1F5F9")),
              stroke: i === 4 ? P.gold : (reached ? P.brand : "#CBD5E1"),
              "stroke-width": isCur ? 3.0 : 2.0
            }));
            S.mathLabel(ng, {
              x: tlXs[i], y: tlY, w: 38, h: 24,
              tex: nodeLbls[i], size: 12.6,
              color: (isCur || (i === 4 && reached)) ? P.white : P.navy
            });
            S.mathLabel(ng, {
              x: tlXs[i], y: tlY - 31, w: 46, h: 20,
              tex: `t=${i}`, size: 11.6, color: isCur ? P.brand : P.subtle
            });
            S.clickable(ng, () => {
              sim.mode = "free"; sim.replayAll = false;
              sim.targetStep = i; sim.stepFloat = i;
              sim.mcSweep = i === 4 ? 1.0 : 0.0;
              if (ctx.rerender) ctx.rerender();
            });
            g.appendChild(ng);
          }

          /* ================================================================
             RIGHT ZONE: 并排实时更新面板 (MC 面板 x:644..1086 | TD(0) 面板 x:1110..1552)
             ================================================================ */
          const panelY = 186, panelH = 568, panelW = 442;
          const mcX = 644, tdX = 1110;
          const mcOp = hKey === "td" ? 0.42 : 1;
          const tdOp = hKey === "mc" ? 0.42 : 1;

          // 公共条形估值绘制辅助
          function drawValueBarRow(parent, { x, y, w, stateTex, val, v0Val, prevVal, color, active, badgeTex }) {
            S.mathLabel(parent, {
              x, y: y + 14, w: 72, h: 26,
              tex: `V(${stateTex})`, size: 15, color: P.navy, anchor: "start"
            });
            const barX = x + 76, barW = w - 186, barH = 22;
            parent.appendChild(S.el("rect", {
              x: barX, y: y + 3, width: barW, height: barH, rx: 6,
              fill: "#F1F5F9", stroke: "#E2E8F0", "stroke-width": 1
            }));
            // 真值参考虚线
            const trueRef = stateTex === "\\mathrm{S4}" ? TRUE_V_S4 : TRUE_V_S7;
            const tx = barX + S.clamp(trueRef, 0, 1) * barW;
            parent.appendChild(S.el("line", {
              x1: tx, y1: y - 1, x2: tx, y2: y + barH + 7,
              stroke: P.brand, "stroke-width": 1.3, "stroke-dasharray": "3 3", opacity: 0.65
            }));
            // 初值刻度线
            const x0 = barX + S.clamp(v0Val, 0, 1) * barW;
            parent.appendChild(S.el("line", {
              x1: x0, y1: y + 1, x2: x0, y2: y + barH + 5,
              stroke: "#94A3B8", "stroke-width": 1.5
            }));
            // 填充条
            const fillW = Math.max(3, S.clamp(val, 0, 1) * barW);
            parent.appendChild(S.el("rect", {
              x: barX, y: y + 3, width: fillW, height: barH, rx: 6,
              fill: active ? color : "#94A3B8", "fill-opacity": active ? 0.88 : 0.45
            }));
            // 上一步参考虚框（若发生变动）
            if (prevVal !== undefined && Math.abs(prevVal - val) > 1e-4) {
              const xp = barX + S.clamp(prevVal, 0, 1) * barW;
              parent.appendChild(S.el("circle", {
                cx: xp, cy: y + 14, r: 3.5, fill: P.white, stroke: color, "stroke-width": 1.6
              }));
            }
            // 右侧数值与变化标签
            S.tex(parent, {
              x: barX + barW + 8, y: y + 1, w: 100, h: 26,
              tex: val.toFixed(3), fontSize: 15.5, color: active ? color : P.muted, align: "right"
            });
            if (badgeTex) {
              S.tex(parent, {
                x: barX, y: y + 27, w: barW, h: 20,
                tex: badgeTex, fontSize: 12, color: active ? color : P.subtle, align: "right"
              });
            }
          }

          /* ---------- MIDDLE PANEL: MC 整局回报更新 ---------- */
          const mcG = S.el("g", { opacity: mcOp });
          const mcBorder = isGoalReached ? P.gold : "#CBD5E1";
          mcG.appendChild(S.el("rect", {
            x: mcX, y: panelY, width: panelW, height: panelH, rx: 12,
            fill: P.white, stroke: mcBorder, "stroke-width": isGoalReached ? 2.2 : 1.4
          }));
          mcG.appendChild(S.el("rect", {
            x: mcX, y: panelY, width: panelW, height: 7, rx: 4, fill: P.gold
          }));
          S.richText(mcG, {
            x: mcX + 18, y: panelY + 18, w: 230, h: 30,
            text: "蒙特卡洛（首次访问 MC）", fontSize: 18, weight: 800, color: P.navy
          });
          mathPill(mcG, S, {
            x: mcX + panelW - 16, y: panelY + 32, anchor: "end", w: 176, h: 26,
            text: isGoalReached ? "已抵达 $\\mathrm{G}$：整局结算" : "待回合结束…",
            color: isGoalReached ? P.white : P.gold,
            bg: isGoalReached ? P.gold : P.goldPale,
            border: P.gold, fontSize: 12.6
          });
          mcG.appendChild(S.el("line", {
            x1: mcX + 16, y1: panelY + 56, x2: mcX + panelW - 16, y2: panelY + 56,
            stroke: P.rule, "stroke-width": 1
          }));

          // MC 实时价值条
          const mcShowSettled = isGoalReached && mcSweep > 0.25;
          const mcDispS7 = mcShowSettled ? S.lerp(trace.v0.S7, mcNow.S7, S.easeOut((mcSweep - 0.25) / 0.75)) : trace.v0.S7;
          const mcDispS4 = mcShowSettled ? S.lerp(trace.v0.S4, mcNow.S4, S.easeOut((mcSweep - 0.25) / 0.75)) : trace.v0.S4;

          S.richText(mcG, {
            x: mcX + 18, y: panelY + 68, w: 406, h: 22,
            text: "价值表估计（蓝虚线为真实 $v_{\\pi_0}$，灰线为初值 $V_0$）",
            fontSize: 12.4, weight: 600, color: P.muted
          });
          drawValueBarRow(mcG, {
            x: mcX + 18, y: panelY + 98, w: panelW - 36,
            stateTex: "\\mathrm{S7}", val: mcDispS7, v0Val: trace.v0.S7, prevVal: trace.v0.S7,
            color: P.gold, active: mcShowSettled,
            badgeTex: mcShowSettled
              ? `\\Delta = ${fmtTeXSigned(trace.mcDeltaS7, 3)}`
              : "\\text{冻结：尚无完整回报 } G_0"
          });
          drawValueBarRow(mcG, {
            x: mcX + 18, y: panelY + 154, w: panelW - 36,
            stateTex: "\\mathrm{S4}", val: mcDispS4, v0Val: trace.v0.S4, prevVal: trace.v0.S4,
            color: P.gold, active: mcShowSettled,
            badgeTex: mcShowSettled
              ? `\\Delta = ${fmtTeXSigned(trace.mcDeltaS4, 3)}`
              : "\\text{冻结：尚无完整回报 } G_1"
          });

          // MC 内部状态区：等待缓存 vs 终局回传结算
          mcG.appendChild(S.el("rect", {
            x: mcX + 18, y: panelY + 220, width: panelW - 36, height: 224, rx: 10,
            fill: isGoalReached ? P.goldPale : "#F8FAFC",
            stroke: isGoalReached ? P.gold : "#CBD5E1",
            "stroke-opacity": isGoalReached ? 0.55 : 0.9, "stroke-width": 1.3
          }));

          if (!isGoalReached) {
            S.richText(mcG, {
              x: mcX + 34, y: panelY + 234, w: 374, h: 26,
              text: `轨迹缓存区（已记录 $${completedStep}$ 条转移，等待终止）`,
              fontSize: 14.5, weight: 800, color: P.gold
            });
            const cacheItems = [];
            for (let k = 0; k < completedStep; k++) {
              cacheItems.push(`$t=${k}:\\; (${B1_STATE_NAMES[k]} \\xrightarrow{R_${k + 1}=0} ${B1_STATE_NAMES[k + 1]})$`);
            }
            if (!cacheItems.length) {
              S.richText(mcG, {
                x: mcX + 34, y: panelY + 276, w: 374, h: 52,
                text: "尚未迈出第 $1$ 步；MC 必须收集至终止态 $\\mathrm{G}$ 才能逆序汇总完整回报 $G_t$。",
                fontSize: 13.8, color: P.slate, lineHeight: 1.55
              });
            } else {
              cacheItems.forEach((txt, idx) => {
                mcG.appendChild(S.el("rect", {
                  x: mcX + 34, y: panelY + 270 + idx * 36, width: 374, height: 28, rx: 6,
                  fill: P.white, stroke: "#E2E8F0", "stroke-width": 1
                }));
                S.richText(mcG, {
                  x: mcX + 46, y: panelY + 273 + idx * 36, w: 350, h: 22,
                  text: txt, fontSize: 13.5, weight: 600, color: P.navy
                });
              });
            }
            S.richText(mcG, {
              x: mcX + 34, y: panelY + 392, w: 374, h: 42,
              text: "原因：未知后续还需打滑几次，无法确定 $G_t = \\sum_{k=t}^{T-1}\\gamma^{k-t}R_{k+1}$。",
              fontSize: 13, weight: 600, color: P.muted, lineHeight: 1.45
            });
          } else {
            S.richText(mcG, {
              x: mcX + 34, y: panelY + 232, w: 374, h: 24,
              text: "终点 $\\mathrm{G}$ 触发：逆序计算完整回报并一次性更新",
              fontSize: 14.5, weight: 800, color: P.gold
            });
            S.tex(mcG, {
              x: mcX + 30, y: panelY + 262, w: 382, h: 32,
              tex: "G_3 = 1.000,\\; G_2 = 0.900,\\; G_1 = 0.810,\\; G_0 = 0.729",
              fontSize: 13.8, color: P.navy, align: "left"
            });
            mcG.appendChild(S.el("line", {
              x1: mcX + 34, y1: panelY + 300, x2: mcX + panelW - 34, y2: panelY + 300,
              stroke: P.gold, "stroke-opacity": 0.35, "stroke-width": 1
            }));
            S.tex(mcG, {
              x: mcX + 26, y: panelY + 310, w: 390, h: 36,
              tex: `V(\\mathrm{S4}) \\leftarrow ${trace.v0.S4.toFixed(2)} + ${alpha.toFixed(2)}(0.810 - ${trace.v0.S4.toFixed(2)}) = ${mcNow.S4.toFixed(3)}`,
              fontSize: 13.4, color: P.gold, align: "left"
            });
            S.tex(mcG, {
              x: mcX + 26, y: panelY + 354, w: 390, h: 36,
              tex: `V(\\mathrm{S7}) \\leftarrow ${trace.v0.S7.toFixed(2)} + ${alpha.toFixed(2)}(0.729 - ${trace.v0.S7.toFixed(2)}) = ${mcNow.S7.toFixed(3)}`,
              fontSize: 13.4, color: P.gold, align: "left"
            });
            S.richText(mcG, {
              x: mcX + 34, y: panelY + 400, w: 374, h: 36,
              text: "特点：目标 $G_t$ 对 $v_\\pi$ 严格无偏，但单局须等待全部 $T=4$ 步才更新一次。",
              fontSize: 12.8, weight: 600, color: P.slate, lineHeight: 1.4
            });
          }

          // MC 底部摘要条
          mcG.appendChild(S.el("rect", {
            x: mcX + 18, y: panelY + 462, width: panelW - 36, height: 88, rx: 9,
            fill: "#FFFBEB", stroke: "#FDE68A", "stroke-width": 1.2
          }));
          S.richText(mcG, {
            x: mcX + 32, y: panelY + 474, w: 378, h: 28,
            text: `本回合累计写表次数：$${isGoalReached ? 2 : 0}$ 次（仅终局写 $\\mathrm{S4}, \\mathrm{S7}$）`,
            fontSize: 13.6, weight: 800, color: P.gold
          });
          S.richText(mcG, {
            x: mcX + 32, y: panelY + 506, w: 378, h: 34,
            text: "存储开销：$O(T)$ 轨迹缓存；无法用于无终止持续任务。",
            fontSize: 13.2, weight: 600, color: P.slate, lineHeight: 1.4
          });
          g.appendChild(mcG);

          /* ---------- RIGHT PANEL: TD(0) 单步在线自举更新 ---------- */
          const tdG = S.el("g", { opacity: tdOp });
          tdG.appendChild(S.el("rect", {
            x: tdX, y: panelY, width: panelW, height: panelH, rx: 12,
            fill: P.white, stroke: completedStep > 0 ? P.teal : "#CBD5E1",
            "stroke-width": completedStep > 0 ? 2.2 : 1.4
          }));
          tdG.appendChild(S.el("rect", {
            x: tdX, y: panelY, width: panelW, height: 7, rx: 4, fill: P.teal
          }));
          S.richText(tdG, {
            x: tdX + 18, y: panelY + 18, w: 230, h: 30,
            text: "时序差分 $\\mathrm{TD}(0)$（单步自举）", fontSize: 18, weight: 800, color: P.navy
          });
          mathPill(tdG, S, {
            x: tdX + panelW - 16, y: panelY + 32, anchor: "end", w: 176, h: 26,
            text: completedStep > 0 ? `第 $${completedStep}$ 步已即时更新` : "准备迈出第 $1$ 步",
            color: completedStep > 0 ? P.white : P.teal,
            bg: completedStep > 0 ? P.teal : P.tealPale,
            border: P.teal, fontSize: 12.6
          });
          tdG.appendChild(S.el("line", {
            x1: tdX + 16, y1: panelY + 56, x2: tdX + panelW - 16, y2: panelY + 56,
            stroke: P.rule, "stroke-width": 1
          }));

          S.richText(tdG, {
            x: tdX + 18, y: panelY + 68, w: 406, h: 22,
            text: "价值表估计（每迈出一步即更新出发状态 $S_t$）",
            fontSize: 12.4, weight: 600, color: P.muted
          });
          const prevSnap = completedStep > 0 ? trace.tdSnaps[completedStep - 1] : trace.tdSnaps[0];
          drawValueBarRow(tdG, {
            x: tdX + 18, y: panelY + 98, w: panelW - 36,
            stateTex: "\\mathrm{S7}", val: tdNow.S7, v0Val: trace.v0.S7, prevVal: prevSnap.S7,
            color: P.teal, active: completedStep >= 1,
            badgeTex: completedStep >= 1
              ? (completedStep === 1
                ? `\\text{本步更新 } ${fmtTeXSigned(tdNow.S7 - prevSnap.S7, 3)}`
                : `\\text{已于 } t=1 \\text{ 更新为 } ${tdNow.S7.toFixed(3)}`)
              : "\\text{等待步 } 0\\to 1"
          });
          drawValueBarRow(tdG, {
            x: tdX + 18, y: panelY + 154, w: panelW - 36,
            stateTex: "\\mathrm{S4}", val: tdNow.S4, v0Val: trace.v0.S4, prevVal: prevSnap.S4,
            color: P.teal, active: completedStep >= 2,
            badgeTex: completedStep >= 2
              ? `\\text{本步更新 } ${fmtTeXSigned(tdNow.S4 - prevSnap.S4, 3)}`
              : "\\text{等待步 } 1\\to 2"
          });

          // TD(0) 当前步计算面板
          tdG.appendChild(S.el("rect", {
            x: tdX + 18, y: panelY + 220, width: panelW - 36, height: 146, rx: 10,
            fill: P.tealPale, stroke: P.teal, "stroke-opacity": 0.45, "stroke-width": 1.3
          }));

          if (!activeTdRec) {
            S.richText(tdG, {
              x: tdX + 34, y: panelY + 242, w: 374, h: 100,
              text: "在 $t=0$ 处于起点 $\\mathrm{S7}$。只要迈出第 $1$ 步看到 $(S_0, R_1, S_1)$，$\\mathrm{TD}(0)$ 便直接读取当前表中 $V(S_1)$ 完成自举更新，无需等待回合结束。",
              fontSize: 13.8, color: P.slate, lineHeight: 1.58
            });
          } else {
            const dCol = activeTdRec.delta >= 0 ? P.teal : P.red;
            S.richText(tdG, {
              x: tdX + 32, y: panelY + 229, w: 380, h: 24,
              text: `当前步 $t=${activeTdRec.tFrom}\\to ${activeTdRec.tTo}$：$\\mathrm{${activeTdRec.sFrom}} \\xrightarrow{R_${activeTdRec.tTo}=${activeTdRec.r}} \\mathrm{${activeTdRec.sTo}}$（${activeTdRec.desc}）`,
              fontSize: 13.8, weight: 800, color: P.navy
            });
            S.tex(tdG, {
              x: tdX + 28, y: panelY + 258, w: 386, h: 30,
              tex: `Y_${activeTdRec.k}^{\\mathrm{TD}} = ${activeTdRec.r} + 0.9\\times ${activeTdRec.vNext.toFixed(3)} = ${activeTdRec.target.toFixed(3)}`,
              fontSize: 14.2, color: P.navy, align: "left"
            });
            S.tex(tdG, {
              x: tdX + 28, y: panelY + 291, w: 386, h: 30,
              tex: `\\delta_${activeTdRec.k} = ${activeTdRec.target.toFixed(3)} - ${activeTdRec.vOld.toFixed(3)} = ${fmtTeXSigned(activeTdRec.delta, 3)}`,
              fontSize: 14.2, color: dCol, align: "left"
            });
            S.tex(tdG, {
              x: tdX + 24, y: panelY + 324, w: 394, h: 32,
              tex: `V(\\mathrm{${activeTdRec.sFrom}}) \\leftarrow ${activeTdRec.vOld.toFixed(3)} + ${alpha.toFixed(2)}(${fmtTeXSigned(activeTdRec.delta, 3)}) = ${activeTdRec.vNew.toFixed(3)}`,
              fontSize: 13.4, color: P.teal, align: "left"
            });
          }

          // TD(0) 4 步逐行更新台账
          S.richText(tdG, {
            x: tdX + 20, y: panelY + 378, w: 390, h: 22,
            text: "四步在线更新记录（每走一步即时写表，空间 $O(1)$）",
            fontSize: 12.6, weight: 700, color: P.slate
          });
          for (let k = 0; k < 4; k++) {
            const rec = trace.tdSteps[k];
            const ry = panelY + 406 + k * 37;
            const done = completedStep > k;
            const isNow = completedStep === k + 1;
            const rowG = S.el("g", { opacity: done ? 1 : 0.36 });
            rowG.appendChild(S.el("rect", {
              x: tdX + 18, y: ry, width: panelW - 36, height: 31, rx: 6,
              fill: isNow ? P.tealPale : "#F8FAFC",
              stroke: isNow ? P.teal : "#E2E8F0", "stroke-width": isNow ? 1.6 : 1
            }));
            S.tex(rowG, {
              x: tdX + 24, y: ry + 2, w: 122, h: 27,
              tex: `t=${k}:\\;\\mathrm{${rec.sFrom}}\\to\\mathrm{${rec.sTo}}`,
              fontSize: 12.4, color: P.navy, align: "left"
            });
            S.tex(rowG, {
              x: tdX + 148, y: ry + 2, w: 126, h: 27,
              tex: `\\delta_${k}=${fmtTeXSigned(rec.delta, 3)}`,
              fontSize: 12.4, color: rec.delta >= 0 ? P.teal : P.red, align: "center"
            });
            S.tex(rowG, {
              x: tdX + 276, y: ry + 2, w: 140, h: 27,
              tex: `V(\\mathrm{${rec.sFrom}})=${rec.vNew.toFixed(3)}`,
              fontSize: 12.4, color: P.teal, align: "right"
            });
            S.clickable(rowG, () => {
              sim.mode = "free"; sim.replayAll = false;
              sim.targetStep = k + 1; sim.stepFloat = k + 1;
              sim.mcSweep = k + 1 === 4 ? 1.0 : 0.0;
              if (ctx.rerender) ctx.rerender();
            });
            tdG.appendChild(rowG);
          }
          g.appendChild(tdG);

          /* ---------- BOTTOM LINKED EQUATION STRIP (KaTeX) ---------- */
          S.linkedEq(g, {
            x: 52, y: 774, w: 1500, h: 60, fontSize: 16.2, ctx,
            tokens: [
              { text: "统一更新模板：", w: 132 },
              { tex: "V(S_t) \\leftarrow V(S_t) + \\alpha\\big[Y_t - V(S_t)\\big]", color: P.navy, w: 326 },
              { text: "｜", w: 28 },
              { text: "首访 MC：", w: 86 },
              { tex: "Y_t = G_t", key: "mc", color: P.gold, bg: P.goldPale, w: 126 },
              { text: "（终局结算）", w: 112 },
              { text: "｜", w: 28 },
              { tex: "\\mathrm{TD}(0):", w: 72 },
              { tex: "Y_t = R_{t+1} + \\gamma V(S_{t+1})", key: "td", color: P.teal, bg: P.tealPale, w: 268 },
              { text: "（每步自举）", w: 112 }
            ]
          });
        }
      },

      /* ====================================================================
         Beat 2 (算法): 同轨迹 MC vs TD(0) 的偏差-方差与收敛速度对比
         ==================================================================== */
      {
        tag: "算法",
        title: "同轨迹 MC 与 $\\mathrm{TD}(0)$ 的偏差–方差与收敛速度对比",
        shortTitle: "偏差–方差与 RMSE 收敛",
        core: "同轨迹泥地流（真值 $v_\\pi(\\mathrm{S4}) = \\frac{10}{19} \\approx 0.526$）：$\\mathrm{TD}(0)$ 早期承担可衰减自举偏差，中后期凭低方差实现更窄波动带与更低均方根误差",
        caption: "$20$ 组随机种子同轨迹仿真：依次观察初值偏置下 $\\mathrm{TD}(0)$ 的自举滞后、中后期 MC 与 $\\mathrm{TD}(0)$ 的方差带差异，以及步长 $\\alpha$ 对稳态误差与波动幅度的不同影响。",
        steps: [
          {
            short: "初始偏差下 TD(0) 的自举偏移",
            focus: "bias",
            duration: 7.0,
            caption: "前 $30$ 回合（初值 $V_0 = 0.00$）：MC 直接以无偏完整回报 $G_t$ 拉升估值，起步阶段均方根误差下降较快；$\\mathrm{TD}(0)$ 依赖尚未校准的后继估值 $V(\\mathrm{S4})$ 自举更新 $\\mathrm{S7}$，呈现明显的早期自举滞后偏差。",
            onEnter(sim, params) {
              params.alpha = 0.10;
              params.v0 = 0.00;
              syncDockSlider(0, 0.10, "0.10");
              syncDockSlider(1, 0.00, "0.00");
              sim.curEp = 1;
              sim.targetEp = 30;
              sim.playRate = 6.5;
            }
          },
          {
            short: "中后期方差对比：MC 波动更大",
            focus: "variance",
            duration: 7.5,
            caption: "第 $30 \\to 120$ 回合：一旦初始偏差衰减，两类方法均环绕解析真值 $v_\\pi(\\mathrm{S4}) = 0.526$；但 MC 完整回报累积整局打滑随机性（单局标准差高达 $0.303$），$20$ 种子 $\\pm 1\\sigma$ 方差带与单种子抖动显著宽于 $\\mathrm{TD}(0)$，$\\mathrm{RMSE}$ 曲线在第 $30$–$40$ 局交叉后由 $\\mathrm{TD}(0)$ 持续领先。",
            onEnter(sim, params) {
              params.alpha = 0.12;
              params.v0 = 0.00;
              syncDockSlider(0, 0.12, "0.12");
              syncDockSlider(1, 0.00, "0.00");
              sim.curEp = 30;
              sim.targetEp = 120;
              sim.playRate = 17.5;
            }
          },
          {
            short: "步长 α 对两类方法稳定性的影响",
            focus: "alpha",
            duration: 7.0,
            caption: "放大步长至 $\\alpha = 0.24$（对比浅色虚线 $\\alpha = 0.06$ 参考）：大步长虽加速抹平初始偏差，但常步长稳态误差随 $\\sqrt{\\alpha}$ 膨胀；高方差的 MC 稳态 $\\mathrm{RMSE}$ 明显抬升，而低方差的 $\\mathrm{TD}(0)$ 在大步长下依然保持显著更低的误差平台。",
            onEnter(sim, params) {
              params.alpha = 0.24;
              params.v0 = 0.00;
              syncDockSlider(0, 0.24, "0.24");
              syncDockSlider(1, 0.00, "0.00");
              sim.curEp = 12;
              sim.targetEp = 120;
              sim.playRate = 24.0;
            }
          },
          {
            short: "自由调节 α、初值偏置与多局",
            focus: "free",
            duration: 7.0,
            caption: "自由探索模式：调节步长 $\\alpha$ 与初值偏置 $V_0$（尝试 $V_0 = 0.50$ 消除初值偏差，或 $V_0 = 0.95$ 制造乐观高估），拖动图上回合游标或点击「换 20 组随机种子」检验结论稳健性。",
            onEnter(sim, params) {
              params.alpha = 0.10;
              params.v0 = 0.00;
              syncDockSlider(0, 0.10, "0.10");
              syncDockSlider(1, 0.00, "0.00");
              sim.curEp = 120;
              sim.targetEp = 120;
              sim.playRate = 18.0;
            }
          }
        ],
        controls: [
          {
            id: "alpha",
            type: "slider",
            label: "步长 $\\alpha$",
            min: 0.04, max: 0.28, step: 0.02, default: 0.10,
            format: v => v.toFixed(2)
          },
          {
            id: "v0",
            type: "slider",
            label: "初值偏置 $V_0$",
            min: 0.00, max: 1.00, step: 0.05, default: 0.00,
            format: v => v.toFixed(2)
          },
          {
            id: "step20",
            type: "button",
            label: "推进 $+20$ 局",
            tone: "teal",
            onClick(_p, sim, h) {
              if (!sim) return;
              if (sim.targetEp >= B2_MAX_EP) {
                sim.targetEp = 20;
              } else {
                sim.targetEp = Math.min(B2_MAX_EP, Math.round(sim.targetEp) + 20);
              }
              sim.curEp = sim.targetEp;
              sim.playRate = 20.0;
              h.rerender();
            }
          },
          {
            id: "reseed",
            type: "button",
            label: "换 $20$ 组随机种子",
            onClick(_p, sim, h) {
              if (!sim) return;
              sim.seedShift = (sim.seedShift + 1) % 8;
              h.rerender();
            }
          },
          {
            id: "reset",
            type: "button",
            label: "重置默认",
            tone: "gold",
            onClick(p, sim, h) {
              p.alpha = 0.10;
              p.v0 = 0.00;
              syncDockSlider(0, 0.10, "0.10");
              syncDockSlider(1, 0.00, "0.00");
              if (sim) {
                sim.seedShift = 0;
                sim.curEp = 120;
                sim.targetEp = 120;
              }
              h.rerender();
            }
          }
        ],
        sim: {
          init() {
            return makeBeat2State();
          },
          step(sim, dt) {
            if (!sim) return;
            if (sim.curEp < sim.targetEp) {
              sim.curEp = Math.min(sim.targetEp, sim.curEp + dt * (sim.playRate || 14));
            } else if (sim.curEp > sim.targetEp) {
              sim.curEp = Math.max(sim.targetEp, sim.curEp - dt * (sim.playRate || 24));
            }
          },
          onParamChange(sim) {
            if (!sim) return;
            if (sim.curEp < 20) sim.curEp = sim.targetEp;
          }
        },
        render(g, _progress, params, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const sim = ctx.sim || makeBeat2State();
          const stepFocus = ctx.isThumbnail ? "free" : (ctx.stepFocus || "free");
          const hKey = ctx.hoverKey || null;
          const alpha = params.alpha;
          const v0 = params.v0;
          const epNow = Math.max(1, Math.min(B2_MAX_EP, Math.round(ctx.isThumbnail ? 120 : sim.curEp)));

          const ens = computeBeat2Ensemble(alpha, v0, sim.seedShift);
          const refSmall = stepFocus === "alpha" ? computeBeat2Ensemble(0.06, v0, sim.seedShift) : null;

          /* ---------- TOP STEP GUIDE STRIP ---------- */
          const hintMap = {
            bias: "步骤 ① 初始偏置阶段（$k=1\\dots 30$）：MC 目标无偏直奔真值，$\\mathrm{TD}(0)$ 受初值 $V_0$ 拖曳出现自举滞后",
            variance: "步骤 ② 中后期方差对比（$k=30\\dots 120$）：金色 MC 方差带明显宽于青色 $\\mathrm{TD}(0)$，误差曲线交叉后 TD 持续领先",
            alpha: "步骤 ③ 步长稳定性对比：当前大步长 $\\alpha = 0.24$（实线）对比小步长 $\\alpha = 0.06$（虚线），MC 稳态噪声显著放大",
            free: "自由探索：左右拖动图上深蓝回合游标、调节 $\\alpha$ 与 $V_0$，观察偏差消除速度与稳态方差的权衡"
          };
          S.richText(g, {
            x: 52, y: 150, w: 1180, h: 28,
            text: hintMap[stepFocus] || hintMap.free,
            fontSize: 14.3, weight: 700, color: P.brand
          });
          mathPill(g, S, {
            x: 1550, y: 162, anchor: "end", w: 304, h: 28,
            text: `已运行 $${epNow} / 120$ 局 · $20$ 种子同轨迹流`,
            color: P.teal, bg: P.tealPale, border: P.teal, fontSize: 12.8
          });

          /* ================================================================
             LEFT PLOT (x: 52..786, y: 186..650): V_MC(S4) 与 V_TD(S4) 20 种子方差带
             ================================================================ */
          const lx = 52, ly = 186, lw = 734, lh = 464;
          const lPadL = 64, lPadR = 24, lPadT = 56, lPadB = 46;
          const lpx = lx + lPadL, lpy = ly + lPadT, lpw = lw - lPadL - lPadR, lph = lh - lPadT - lPadB;
          const lsx = ep => lpx + (ep / B2_MAX_EP) * lpw;
          const lsy = v => lpy + lph - S.clamp(v, 0, 1.0) * lph;

          g.appendChild(S.el("rect", {
            x: lx, y: ly, width: lw, height: lh, rx: 12,
            fill: P.white, stroke: "#CBD5E1", "stroke-width": 1.3
          }));
          S.richText(g, {
            x: lx + 18, y: ly + 12, w: 500, h: 28,
            text: "泥地状态 $\\mathrm{S4}$ 估值演化（$20$ 种子均值 $\\pm 1\\sigma$ 方差带）",
            fontSize: 16.5, weight: 800, color: P.navy
          });

          // 引导阶段区间柔光底色
          if (stepFocus === "bias") {
            g.appendChild(S.el("rect", {
              x: lsx(0), y: lpy, width: lsx(30) - lsx(0), height: lph,
              fill: P.pale, opacity: 0.65
            }));
            S.richText(g, {
              x: lsx(2), y: lpy + 6, w: 160, h: 22,
              text: "早期自举偏差区", fontSize: 12, weight: 700, color: P.brand
            });
          } else if (stepFocus === "variance") {
            g.appendChild(S.el("rect", {
              x: lsx(45), y: lpy, width: lsx(120) - lsx(45), height: lph,
              fill: P.tealPale, opacity: 0.55
            }));
            S.richText(g, {
              x: lsx(48), y: lpy + 6, w: 200, h: 22,
              text: "中后期稳态方差对照区", fontSize: 12, weight: 700, color: P.teal
            });
          }

          // 网格线与坐标刻度
          for (let i = 0; i <= 5; i++) {
            const yv = i * 0.2;
            const yy = lsy(yv);
            g.appendChild(S.el("line", { x1: lpx, y1: yy, x2: lpx + lpw, y2: yy, stroke: "#E2E8F0", "stroke-width": 1 }));
            g.appendChild(S.el("text", { x: lpx - 10, y: yy + 4.5, fill: P.subtle, "font-size": 12.5, "text-anchor": "end" }, yv.toFixed(1)));
          }
          [0, 30, 60, 90, 120].forEach(ev => {
            const xx = lsx(ev);
            g.appendChild(S.el("line", { x1: xx, y1: lpy, x2: xx, y2: lpy + lph, stroke: "#F1F5F9", "stroke-width": 1 }));
            g.appendChild(S.el("text", { x: xx, y: lpy + lph + 18, fill: P.subtle, "font-size": 12.5, "text-anchor": "middle" }, String(ev)));
          });
          g.appendChild(S.el("line", { x1: lpx, y1: lpy, x2: lpx, y2: lpy + lph, stroke: P.slate, "stroke-width": 1.5 }));
          g.appendChild(S.el("line", { x1: lpx, y1: lpy + lph, x2: lpx + lpw, y2: lpy + lph, stroke: P.slate, "stroke-width": 1.5 }));
          S.richText(g, {
            x: lpx + lpw / 2 - 80, y: ly + lh - 24, w: 160, h: 22,
            text: "交互回合数 $k$", fontSize: 13.5, weight: 700, color: P.muted, align: "center"
          });
          S.mathLabel(g, {
            x: lpx, y: ly + 44, anchor: "start", w: 80, h: 22,
            tex: "V(\\mathrm{S4})", size: 12.5, color: P.muted
          });

          // 初值 V_0 参考线与真值 v_pi(S4) = 0.526 虚线
          const yV0 = lsy(v0);
          g.appendChild(S.el("line", {
            x1: lpx, y1: yV0, x2: lpx + lpw, y2: yV0,
            stroke: "#94A3B8", "stroke-width": 1.2, "stroke-dasharray": "4 4"
          }));
          const yTrue = lsy(TRUE_V_S4);
          g.appendChild(S.el("line", {
            x1: lpx, y1: yTrue, x2: lpx + lpw, y2: yTrue,
            stroke: P.brand, "stroke-width": 1.9, "stroke-dasharray": "7 5"
          }));
          S.mathLabel(g, {
            x: lpx + lpw - 6, y: yTrue - 13, anchor: "end", w: 168, h: 24,
            tex: "v_\\pi(\\mathrm{S4}) = 0.526", size: 12.8, color: P.brand,
            bg: "rgba(255,255,255,0.88)"
          });

          // 构造多边形方差带与曲线路径辅助
          function buildBandPath(meanArr, stdArr, maxEp) {
            const up = [], dn = [];
            for (let ep = 0; ep <= maxEp; ep++) {
              const xx = lsx(ep).toFixed(1);
              up.push(`${ep === 0 ? "M" : "L"} ${xx} ${lsy(meanArr[ep] + stdArr[ep]).toFixed(1)}`);
              dn.push(`L ${xx} ${lsy(meanArr[ep] - stdArr[ep]).toFixed(1)}`);
            }
            dn.reverse();
            return up.join(" ") + " " + dn.join(" ") + " Z";
          }
          function buildLinePath(arr, maxEp, sxFn, syFn) {
            const segs = [];
            for (let ep = 0; ep <= maxEp; ep++) {
              segs.push(`${ep === 0 ? "M" : "L"} ${sxFn(ep).toFixed(1)} ${syFn(arr[ep]).toFixed(1)}`);
            }
            return segs.join(" ");
          }

          const mcDim = hKey === "td" ? 0.25 : 1;
          const tdDim = hKey === "mc" ? 0.25 : 1;

          // MC 方差带 + 单种子抖动线 + 均值线
          const mcPlotG = S.el("g", { opacity: mcDim });
          mcPlotG.appendChild(S.el("path", {
            d: buildBandPath(ens.mcMean, ens.mcStd, epNow),
            fill: P.goldLight, "fill-opacity": 0.16, stroke: P.goldLight, "stroke-opacity": 0.35, "stroke-width": 1
          }));
          mcPlotG.appendChild(S.el("path", {
            d: buildLinePath(ens.singleMcS4, epNow, lsx, lsy),
            fill: "none", stroke: P.gold, "stroke-width": 1.3, "stroke-dasharray": "4 3", opacity: 0.55
          }));
          mcPlotG.appendChild(S.el("path", {
            d: buildLinePath(ens.mcMean, epNow, lsx, lsy),
            fill: "none", stroke: P.gold, "stroke-width": 3.0, "stroke-linecap": "round"
          }));
          g.appendChild(mcPlotG);

          // TD(0) 方差带 + 单种子线 + 均值线
          const tdPlotG = S.el("g", { opacity: tdDim });
          tdPlotG.appendChild(S.el("path", {
            d: buildBandPath(ens.tdMean, ens.tdStd, epNow),
            fill: P.tealLight, "fill-opacity": 0.20, stroke: P.teal, "stroke-opacity": 0.40, "stroke-width": 1
          }));
          tdPlotG.appendChild(S.el("path", {
            d: buildLinePath(ens.singleTdS4, epNow, lsx, lsy),
            fill: "none", stroke: P.teal, "stroke-width": 1.3, "stroke-dasharray": "4 3", opacity: 0.55
          }));
          tdPlotG.appendChild(S.el("path", {
            d: buildLinePath(ens.tdMean, epNow, lsx, lsy),
            fill: "none", stroke: P.teal, "stroke-width": 3.0, "stroke-linecap": "round"
          }));
          g.appendChild(tdPlotG);

          // 左图图例（右上紧凑排列）
          const legLX = lpx + lpw - 246, legLY = lpy + 12;
          g.appendChild(S.el("rect", {
            x: legLX - 8, y: legLY - 4, width: 248, height: 54, rx: 7,
            fill: "rgba(255,255,255,0.92)", stroke: "#E2E8F0", "stroke-width": 1
          }));
          g.appendChild(S.el("line", { x1: legLX, y1: legLY + 12, x2: legLX + 24, y2: legLY + 12, stroke: P.gold, "stroke-width": 3 }));
          S.richText(g, { x: legLX + 30, y: legLY + 2, w: 204, h: 20, text: "MC 均值 $\\pm 1\\sigma$（虚线为单种子）", fontSize: 12, weight: 700, color: P.gold });
          g.appendChild(S.el("line", { x1: legLX, y1: legLY + 36, x2: legLX + 24, y2: legLY + 36, stroke: P.teal, "stroke-width": 3 }));
          S.richText(g, { x: legLX + 30, y: legLY + 26, w: 204, h: 20, text: "$\\mathrm{TD}(0)$ 均值 $\\pm 1\\sigma$（低方差）", fontSize: 12, weight: 700, color: P.teal });

          // 左图当前回合可拖动游标线
          const curLX = lsx(epNow);
          g.appendChild(S.el("line", {
            x1: curLX, y1: lpy, x2: curLX, y2: lpy + lph,
            stroke: P.navy, "stroke-width": 1.3, "stroke-dasharray": "4 3", opacity: 0.45
          }));
          g.appendChild(S.el("circle", { cx: curLX, cy: lsy(ens.mcMean[epNow]), r: 5, fill: P.gold, stroke: P.white, "stroke-width": 1.8 }));
          g.appendChild(S.el("circle", { cx: curLX, cy: lsy(ens.tdMean[epNow]), r: 5, fill: P.teal, stroke: P.white, "stroke-width": 1.8 }));
          S.draggable(g, {
            id: "b2-ep-scrub",
            x: curLX, y: lpy + lph, r: 9.5, color: P.brand, pulse: stepFocus === "free",
            onDrag(mx) {
              const ep = Math.round(S.clamp((mx - lpx) / lpw, 0, 1) * B2_MAX_EP);
              sim.curEp = Math.max(1, ep);
              sim.targetEp = sim.curEp;
            },
            ctx
          });

          /* ================================================================
             RIGHT PLOT (x: 816..1554, y: 186..650): 联合 RMSE 收敛曲线
             ================================================================ */
          const rx = 816, ry = 186, rw = 738, rh = 464;
          const rPadL = 64, rPadR = 24, rPadT = 56, rPadB = 46;
          const rpx = rx + rPadL, rpy = ry + rPadT, rpw = rw - rPadL - rPadR, rph = rh - rPadT - rPadB;
          const rsx = ep => rpx + (ep / B2_MAX_EP) * rpw;
          const yMaxRmse = Math.max(0.32, Math.ceil(Math.max(ens.rmseMc[0], ens.rmseTd[0], 0.30) * 1.12 * 10) / 10);
          const rsy = v => rpy + rph - S.clamp(v / yMaxRmse, 0, 1) * rph;

          g.appendChild(S.el("rect", {
            x: rx, y: ry, width: rw, height: rh, rx: 12,
            fill: P.white, stroke: "#CBD5E1", "stroke-width": 1.3
          }));
          S.richText(g, {
            x: rx + 18, y: ry + 12, w: 540, h: 28,
            text: "联合均方根误差 $\\mathrm{RMSE}_k$（$\\mathrm{S7},\\mathrm{S4}$ · $20$ 种子平均）",
            fontSize: 16.5, weight: 800, color: P.navy
          });

          // 网格线与刻度
          const rTicks = 5;
          for (let i = 0; i <= rTicks; i++) {
            const yv = (yMaxRmse * i) / rTicks;
            const yy = rsy(yv);
            g.appendChild(S.el("line", { x1: rpx, y1: yy, x2: rpx + rpw, y2: yy, stroke: "#E2E8F0", "stroke-width": 1 }));
            g.appendChild(S.el("text", { x: rpx - 10, y: yy + 4.5, fill: P.subtle, "font-size": 12.5, "text-anchor": "end" }, yv.toFixed(2)));
          }
          [0, 30, 60, 90, 120].forEach(ev => {
            const xx = rsx(ev);
            g.appendChild(S.el("line", { x1: xx, y1: rpy, x2: xx, y2: rpy + rph, stroke: "#F1F5F9", "stroke-width": 1 }));
            g.appendChild(S.el("text", { x: xx, y: rpy + rph + 18, fill: P.subtle, "font-size": 12.5, "text-anchor": "middle" }, String(ev)));
          });
          g.appendChild(S.el("line", { x1: rpx, y1: rpy, x2: rpx, y2: rpy + rph, stroke: P.slate, "stroke-width": 1.5 }));
          g.appendChild(S.el("line", { x1: rpx, y1: rpy + rph, x2: rpx + rpw, y2: rpy + rph, stroke: P.slate, "stroke-width": 1.5 }));
          S.richText(g, {
            x: rpx + rpw / 2 - 80, y: ry + rh - 24, w: 160, h: 22,
            text: "交互回合数 $k$", fontSize: 13.5, weight: 700, color: P.muted, align: "center"
          });
          S.mathLabel(g, {
            x: rpx, y: ry + 44, anchor: "start", w: 80, h: 22,
            tex: "\\mathrm{RMSE}", size: 12.4, color: P.muted
          });

          // 步骤 ③ 中叠加小步长 α = 0.06 参考虚线
          if (refSmall) {
            g.appendChild(S.el("path", {
              d: buildLinePath(refSmall.rmseMc, epNow, rsx, rsy),
              fill: "none", stroke: P.gold, "stroke-width": 1.8, "stroke-dasharray": "6 4", opacity: 0.45
            }));
            g.appendChild(S.el("path", {
              d: buildLinePath(refSmall.rmseTd, epNow, rsx, rsy),
              fill: "none", stroke: P.teal, "stroke-width": 1.8, "stroke-dasharray": "6 4", opacity: 0.45
            }));
          }

          // 主 RMSE 曲线
          g.appendChild(S.el("path", {
            d: buildLinePath(ens.rmseMc, epNow, rsx, rsy),
            fill: "none", stroke: P.gold, "stroke-width": 3.2, "stroke-linecap": "round", opacity: mcDim
          }));
          g.appendChild(S.el("path", {
            d: buildLinePath(ens.rmseTd, epNow, rsx, rsy),
            fill: "none", stroke: P.teal, "stroke-width": 3.4, "stroke-linecap": "round", opacity: tdDim
          }));

          // 交叉点标注（当 TD 从初值滞后反超 MC 时）
          if (ens.crossEp && epNow >= ens.crossEp) {
            const cxCross = rsx(ens.crossEp);
            const cyCross = rsy(ens.rmseTd[ens.crossEp]);
            g.appendChild(S.el("line", {
              x1: cxCross, y1: rpy + 36, x2: cxCross, y2: rpy + rph,
              stroke: P.brand, "stroke-width": 1.3, "stroke-dasharray": "4 4", opacity: 0.55
            }));
            g.appendChild(S.el("circle", {
              cx: cxCross, cy: cyCross, r: 5.5, fill: P.white, stroke: P.brand, "stroke-width": 2.4
            }));
            mathPill(g, S, {
              x: S.clamp(cxCross, rpx + 92, rpx + rpw - 92), y: rpy + 22, anchor: "middle",
              w: 168, h: 24,
              text: `第 $${ens.crossEp}$ 局 $\\mathrm{TD}$ 反超`,
              color: P.brand, bg: P.pale, fontSize: 12
            });
          }

          // 当前终点圆点
          const curRX = rsx(epNow);
          g.appendChild(S.el("circle", { cx: curRX, cy: rsy(ens.rmseMc[epNow]), r: 5.2, fill: P.gold, stroke: P.white, "stroke-width": 1.8 }));
          g.appendChild(S.el("circle", { cx: curRX, cy: rsy(ens.rmseTd[epNow]), r: 5.2, fill: P.teal, stroke: P.white, "stroke-width": 1.8 }));

          // 右图图例
          const legRX = rpx + rpw - 252, legRY = rpy + 12;
          g.appendChild(S.el("rect", {
            x: legRX - 8, y: legRY - 4, width: 254, height: refSmall ? 74 : 54, rx: 7,
            fill: "rgba(255,255,255,0.92)", stroke: "#E2E8F0", "stroke-width": 1
          }));
          g.appendChild(S.el("line", { x1: legRX, y1: legRY + 12, x2: legRX + 24, y2: legRY + 12, stroke: P.gold, "stroke-width": 3.2 }));
          S.richText(g, { x: legRX + 30, y: legRY + 2, w: 210, h: 20, text: `首访 MC RMSE（$\\alpha=${alpha.toFixed(2)}$）`, fontSize: 12, weight: 700, color: P.gold });
          g.appendChild(S.el("line", { x1: legRX, y1: legRY + 36, x2: legRX + 24, y2: legRY + 36, stroke: P.teal, "stroke-width": 3.2 }));
          S.richText(g, { x: legRX + 30, y: legRY + 26, w: 210, h: 20, text: `$\\mathrm{TD}(0)$ RMSE（$\\alpha=${alpha.toFixed(2)}$）`, fontSize: 12, weight: 700, color: P.teal });
          if (refSmall) {
            g.appendChild(S.el("line", { x1: legRX, y1: legRY + 58, x2: legRX + 24, y2: legRY + 58, stroke: P.slate, "stroke-width": 1.8, "stroke-dasharray": "5 3" }));
            S.richText(g, { x: legRX + 30, y: legRY + 48, w: 210, h: 20, text: "虚线对照：小步长 $\\alpha = 0.06$", fontSize: 11.8, weight: 600, color: P.muted });
          }

          /* ================================================================
             TELEMETRY CARDS STRIP (y: 668..756)
             ================================================================ */
          const mcM = ens.mcMean[epNow], tdM = ens.tdMean[epNow];
          const mcS = ens.mcStd[epNow], tdS = ens.tdStd[epNow];
          const rMc = ens.rmseMc[epNow], rTd = ens.rmseTd[epNow];
          const varDropPct = mcS > 1e-4 ? Math.round((1 - (tdS * tdS) / (mcS * mcS)) * 100) : 0;

          const cards = [
            {
              x: 52, w: 484, accent: P.brand, title: `第 $${epNow}$ 局均值与偏差（真值 $0.526$）`,
              line1: `\\bar{V}_{\\mathrm{MC}}(\\mathrm{S4}) = ${mcM.toFixed(3)}\\quad(\\text{偏差 } ${fmtTeXSigned(mcM - TRUE_V_S4, 3)})`,
              line2: `\\bar{V}_{\\mathrm{TD}}(\\mathrm{S4}) = ${tdM.toFixed(3)}\\quad(\\text{偏差 } ${fmtTeXSigned(tdM - TRUE_V_S4, 3)})`
            },
            {
              x: 558, w: 484, accent: P.gold, title: "20 种子标准差（方差带半宽）",
              line1: `\\sigma_{\\mathrm{MC}} = ${mcS.toFixed(3)}\\quad\\text{vs}\\quad\\sigma_{\\mathrm{TD}} = ${tdS.toFixed(3)}`,
              line2: varDropPct > 0
                ? `\\mathrm{TD}(0)\\text{ 方差较 MC 降低约 } ${varDropPct}\\%`
                : "\\text{早期偏差尚未完全衰减，请继续推进回合}"
            },
            {
              x: 1064, w: 490, accent: P.teal, title: `联合均方根误差 $\\mathrm{RMSE}_{${epNow}}$`,
              line1: `\\mathrm{MC}:\\; ${rMc.toFixed(3)}\\qquad \\mathrm{TD}(0):\\; ${rTd.toFixed(3)}`,
              line2: rTd <= rMc
                ? `\\mathrm{TD}(0)\\text{ 误差更低 } (${fmtTeXSigned(rTd - rMc, 3)})`
                : `\\text{初值偏置期 MC 暂占优 } (${fmtTeXSigned(rMc - rTd, 3)})`
            }
          ];

          cards.forEach(c => {
            g.appendChild(S.el("rect", {
              x: c.x, y: 668, width: c.w, height: 88, rx: 10,
              fill: "#F8FAFC", stroke: "#CBD5E1", "stroke-width": 1.2
            }));
            g.appendChild(S.el("rect", {
              x: c.x, y: 668, width: 5, height: 88, rx: 3, fill: c.accent
            }));
            S.richText(g, {
              x: c.x + 16, y: 675, w: c.w - 24, h: 22,
              text: c.title, fontSize: 13.2, weight: 800, color: P.navy
            });
            S.tex(g, {
              x: c.x + 14, y: 700, w: c.w - 22, h: 24,
              tex: c.line1, fontSize: 13.8, color: P.ink, align: "left"
            });
            S.tex(g, {
              x: c.x + 14, y: 726, w: c.w - 22, h: 24,
              tex: c.line2, fontSize: 13.4, color: c.accent, align: "left"
            });
          });

          /* ---------- BOTTOM LINKED EQUATION STRIP (KaTeX) ---------- */
          S.linkedEq(g, {
            x: 52, y: 774, w: 1502, h: 60, fontSize: 16, ctx,
            tokens: [
              { text: "偏差–方差权衡：", w: 136 },
              { tex: "\\mathrm{MSE} = \\mathrm{Bias}^2 + \\mathrm{Var}", color: P.navy, w: 204 },
              { text: "｜", w: 26 },
              { tex: "\\mathrm{MC}:\\; \\mathrm{Var}(G\\mid\\mathrm{S4})=0.0920", key: "mc", color: P.gold, bg: P.goldPale, w: 286 },
              { text: "（零渐近偏差）", w: 122 },
              { text: "｜", w: 26 },
              { tex: "\\mathrm{TD}(0):\\; \\mathrm{Var}(Y^*\\mid\\mathrm{S4})=0.0249", key: "td", color: P.teal, bg: P.tealPale, w: 304 },
              { text: "（低方差更稳）", w: 122 }
            ]
          });
        }
      },

      /* ====================================================================
         Beat 3 (证明): 批量确定等价性：经典 A–B 两态样本反例
         ==================================================================== */
      {
        tag: "证明",
        title: "批量确定等价性：经典 $\\mathrm{A}$–$\\mathrm{B}$ 两态样本反例",
        shortTitle: "批量确定等价性 A–B 反例",
        core: "经典 8 条 $\\mathrm{A}$–$\\mathrm{B}$ 样本上：批量 MC 最小化训练平方误差得 $V_{\\mathrm{MC}}(\\mathrm{A})=0$，批量 $\\mathrm{TD}(0)$ 解经验 MLE 模型得 $V_{\\mathrm{TD}}(\\mathrm{A})=0.75$",
        caption: "依次观察 $8$ 条固定批量轨迹、批量 MC 与批量 $\\mathrm{TD}(0)$ 的精确不动点推导，并直接点击「$+1$ 条 $\\mathrm{B}\\to 1$」「$+1$ 条 $\\mathrm{B}\\to 0$」或轨迹卡片实时修改经验数据集验证确定等价性。",
        steps: [
          {
            short: "观察 8 条固定批量轨迹",
            focus: "data",
            duration: 6.5,
            caption: "固定数据集 $\\mathcal{D}$ 包含 $8$ 条观测回合：仅第 $1$ 条经过状态 $\\mathrm{A}$（$\\mathrm{A}\\xrightarrow{0}\\mathrm{B}\\xrightarrow{0}\\text{终}$），其余 $7$ 条从 $\\mathrm{B}$ 出发（$6$ 次得 $+1$，$1$ 次得 $0$）。汇总可得经验访问次数 $N(\\mathrm{A})=1$、$N(\\mathrm{B})=8$。",
            onEnter(sim, params) {
              params.gamma = 1.00;
              syncDockSlider(0, 1.00, "1.00");
              sim.episodes = makeClassicABDataset();
              sim.scanFloat = 1.0;
              sim.propPhase = 0.0;
              sim.lastEditedIdx = -1;
            }
          },
          {
            short: "批量 MC：含 A 轨迹求均值得 0",
            focus: "mc",
            duration: 7.5,
            caption: "批量 MC 直接最小化训练集回报平方误差 $\\sum (G - V(s))^2$，其唯一驻点即各状态样本回报均值。由于含 $\\mathrm{A}$ 的轨迹仅有第 $1$ 条且回报为 $0$，批量 MC 必然给出 $V_{\\mathrm{MC}}(\\mathrm{A}) = 0$，忽略了「$\\mathrm{A}$ 必到 $\\mathrm{B}$」的结构关联。",
            onEnter(sim) {
              sim.scanFloat = sim.episodes.length;
              sim.propPhase = 0.0;
            }
          },
          {
            short: "批量 TD(0)：借状态 B 反推 0.75",
            focus: "td",
            duration: 7.5,
            caption: "批量 $\\mathrm{TD}(0)$ 令各状态平均 TD 误差为零，等价于先由 $8$ 条样本拟合经验极大似然（MLE）马尔可夫模型（$\\hat{P}(\\mathrm{B}\\mid\\mathrm{A})=1,\\; \\hat{r}(\\mathrm{B})=6/8=0.75$），再求解确定等价 Bellman 方程，借状态 $\\mathrm{B}$ 的 $6/8$ 胜率反推 $V_{\\mathrm{TD}}(\\mathrm{A}) = 0.75$。",
            onEnter(sim) {
              sim.scanFloat = sim.episodes.length;
              sim.propPhase = 0.0;
            }
          },
          {
            short: "自由增删轨迹验证确定等价性",
            focus: "free",
            duration: 7.0,
            caption: "自由探索模式：直接点击「$+1$ 条 $\\mathrm{B}\\to 1$」「$+1$ 条 $\\mathrm{B}\\to 0$」或点击左侧任意一条 $\\mathrm{B}$ 轨迹卡片翻转其终局奖励 $1 \\leftrightarrow 0$，实时观察 $V_{\\mathrm{MC}}(\\mathrm{A})\\equiv 0$ 与 $V_{\\mathrm{TD}}(\\mathrm{A}) = \\gamma\\cdot\\frac{n_{\\mathrm{B}1}}{K}$ 的同步演化。",
            onEnter(sim) {
              sim.scanFloat = sim.episodes.length;
            }
          }
        ],
        controls: [
          {
            id: "addB1",
            type: "button",
            label: "$+1$ 条 $\\mathrm{B}\\to 1$",
            tone: "teal",
            onClick(_p, sim, h) {
              if (!sim || sim.episodes.length >= B3_MAX_EPS) return;
              sim.episodes.push({ kind: "B1" });
              sim.scanFloat = sim.episodes.length;
              sim.lastEditedIdx = sim.episodes.length - 1;
              h.rerender();
            }
          },
          {
            id: "addB0",
            type: "button",
            label: "$+1$ 条 $\\mathrm{B}\\to 0$",
            tone: "gold",
            onClick(_p, sim, h) {
              if (!sim || sim.episodes.length >= B3_MAX_EPS) return;
              sim.episodes.push({ kind: "B0" });
              sim.scanFloat = sim.episodes.length;
              sim.lastEditedIdx = sim.episodes.length - 1;
              h.rerender();
            }
          },
          {
            id: "popEp",
            type: "button",
            label: "删除末条",
            onClick(_p, sim, h) {
              if (!sim || sim.episodes.length <= 2) return;
              sim.episodes.pop();
              sim.scanFloat = sim.episodes.length;
              sim.lastEditedIdx = -1;
              h.rerender();
            }
          },
          {
            id: "gamma",
            type: "slider",
            label: "折扣率 $\\gamma$",
            min: 0.60, max: 1.00, step: 0.05, default: 1.00,
            format: v => v.toFixed(2)
          },
          {
            id: "resetClassic",
            type: "button",
            label: "重置经典 $8$ 条",
            onClick(p, sim, h) {
              p.gamma = 1.00;
              syncDockSlider(0, 1.00, "1.00");
              if (sim) {
                sim.episodes = makeClassicABDataset();
                sim.scanFloat = 8.0;
                sim.lastEditedIdx = -1;
              }
              h.rerender();
            }
          }
        ],
        sim: {
          init() {
            return makeBeat3State();
          },
          step(sim, dt, _params, stepInfo) {
            if (!sim) return;
            const focus = (stepInfo && stepInfo.stepFocus) || "free";
            if (focus === "data") {
              sim.scanFloat = Math.min(sim.episodes.length, sim.scanFloat + dt * 1.45);
            } else {
              sim.scanFloat = sim.episodes.length;
            }
            if (focus === "td" || focus === "free") {
              sim.propPhase = (sim.propPhase + dt * 0.34) % 1.0;
            }
          }
        },
        render(g, _progress, params, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const sim = ctx.sim || makeBeat3State();
          const stepFocus = ctx.isThumbnail ? "free" : (ctx.stepFocus || "free");
          const hKey = ctx.hoverKey || null;
          const gamma = params.gamma;
          const stats = computeABStats(sim.episodes, gamma);
          const scanCnt = Math.max(1, Math.min(sim.episodes.length, Math.round(sim.scanFloat)));

          /* ---------- TOP STEP GUIDE STRIP ---------- */
          const hintMap = {
            data: "步骤 ① 观察固定批量数据集 $\\mathcal{D}$：共 $8$ 条回合，仅第 $1$ 条经过 $\\mathrm{A}$，全部 $8$ 条均经过 $\\mathrm{B}$",
            mc: "步骤 ② 批量 MC：直接最小化训练集平方误差，仅对含 $\\mathrm{A}$ 的第 $1$ 条求均值，必然得到 $V_{\\mathrm{MC}}(\\mathrm{A}) = 0$",
            td: "步骤 ③ 批量 $\\mathrm{TD}(0)$：先拟合经验 MLE 转移图，再沿 $\\mathrm{B} \\to \\mathrm{A}$ 反向求解确定等价方程，得 $V_{\\mathrm{TD}}(\\mathrm{A}) = 0.75$",
            free: "自由探索：点击「$+1$ 条 $\\mathrm{B}\\to 1$」「$+1$ 条 $\\mathrm{B}\\to 0$」或直接点击任一 $\\mathrm{B}$ 轨迹芯片翻转奖励 $1\\leftrightarrow 0$"
          };
          S.richText(g, {
            x: 52, y: 150, w: 1160, h: 28,
            text: hintMap[stepFocus] || hintMap.free,
            fontSize: 14.3, weight: 700, color: P.brand
          });
          mathPill(g, S, {
            x: 1550, y: 162, anchor: "end", w: 326, h: 28,
            text: `共 $${stats.totalK}$ 条轨迹 · $N(\\mathrm{A})=1,\\; N(\\mathrm{B})=${stats.totalB}$`,
            color: P.navy, bg: "#F1F5F9", border: "#CBD5E1", fontSize: 12.8
          });

          /* ================================================================
             LEFT TOP (x: 52..768, y: 186..460): 可直接编辑的批量轨迹列表
             ================================================================ */
          const lx = 52, lw = 716;
          g.appendChild(S.el("rect", {
            x: lx, y: 186, width: lw, height: 274, rx: 12,
            fill: P.white, stroke: "#CBD5E1", "stroke-width": 1.3
          }));
          S.richText(g, {
            x: lx + 18, y: 198, w: 340, h: 26,
            text: `经验数据集 $\\mathcal{D}$（$\\gamma = ${gamma.toFixed(2)}$）`,
            fontSize: 16.5, weight: 800, color: P.navy
          });

          // 画布内直达按钮：+1 条 B->1 / +1 条 B->0
          const btnAdd1 = mathPill(g, S, {
            x: lx + lw - 168, y: 210, anchor: "end", w: 138, h: 26,
            text: "$+1$ 条 $\\mathrm{B}\\to 1$", color: P.teal, bg: P.tealPale, border: P.teal, fontSize: 12.2,
            opacity: sim.episodes.length >= B3_MAX_EPS ? 0.4 : 1
          });
          S.clickable(btnAdd1, () => {
            if (sim.episodes.length >= B3_MAX_EPS) return;
            sim.episodes.push({ kind: "B1" });
            sim.scanFloat = sim.episodes.length;
            sim.lastEditedIdx = sim.episodes.length - 1;
            if (ctx.rerender) ctx.rerender();
          });
          const btnAdd0 = mathPill(g, S, {
            x: lx + lw - 16, y: 210, anchor: "end", w: 138, h: 26,
            text: "$+1$ 条 $\\mathrm{B}\\to 0$", color: P.gold, bg: P.goldPale, border: P.gold, fontSize: 12.2,
            opacity: sim.episodes.length >= B3_MAX_EPS ? 0.4 : 1
          });
          S.clickable(btnAdd0, () => {
            if (sim.episodes.length >= B3_MAX_EPS) return;
            sim.episodes.push({ kind: "B0" });
            sim.scanFloat = sim.episodes.length;
            sim.lastEditedIdx = sim.episodes.length - 1;
            if (ctx.rerender) ctx.rerender();
          });

          g.appendChild(S.el("line", {
            x1: lx + 16, y1: 232, x2: lx + lw - 16, y2: 232, stroke: P.rule, "stroke-width": 1
          }));

          // 紧凑 2 列（最多 7 行）或自动排布显示全部轨迹芯片
          const colsEp = sim.episodes.length > 8 ? 3 : 2;
          const rowsEp = Math.ceil(sim.episodes.length / colsEp);
          const chipGapX = 12, chipGapY = 9;
          const chipW = (lw - 36 - (colsEp - 1) * chipGapX) / colsEp;
          const chipH = Math.min(42, Math.floor((204 - (rowsEp - 1) * chipGapY) / Math.max(1, rowsEp)));

          sim.episodes.forEach((ep, i) => {
            const col = i % colsEp;
            const row = Math.floor(i / colsEp);
            const cx = lx + 18 + col * (chipW + chipGapX);
            const cy = 244 + row * (chipH + chipGapY);
            const scanned = i < scanCnt;
            const isAB = ep.kind === "AB0";
            const isB1 = ep.kind === "B1";
            // 步骤 ② MC 时：只亮含 A 的回合 1，淡化仅含 B 的其余轨迹
            const dimForMC = stepFocus === "mc" && !isAB;
            const op = !scanned ? 0.28 : (dimForMC ? 0.34 : 1);

            const bg = isAB ? P.pale : (isB1 ? P.greenPale : P.redPale);
            const bd = isAB ? P.brand : (isB1 ? P.green : P.red);
            const cg = S.el("g", { opacity: op });
            cg.appendChild(S.el("rect", {
              x: cx, y: cy, width: chipW, height: chipH, rx: 8,
              fill: bg, stroke: bd,
              "stroke-width": (stepFocus === "mc" && isAB) || sim.lastEditedIdx === i ? 2.4 : 1.35
            }));
            const labelText = isAB
              ? `\\#${i + 1}:\\;\\mathrm{A}\\xrightarrow{0}\\mathrm{B}\\xrightarrow{0}\\text{终}`
              : isB1
                ? `\\#${i + 1}:\\;\\mathrm{B}\\xrightarrow{+1}\\text{终}`
                : `\\#${i + 1}:\\;\\mathrm{B}\\xrightarrow{0}\\text{终}`;
            S.tex(cg, {
              x: cx + 8, y: cy + (chipH - 26) / 2, w: chipW - 16, h: 26,
              tex: labelText, fontSize: colsEp === 3 ? 12.6 : 14, color: P.navy, align: "left"
            });
            if (!isAB) {
              S.clickable(cg, () => {
                ep.kind = ep.kind === "B1" ? "B0" : "B1";
                sim.lastEditedIdx = i;
                if (ctx.rerender) ctx.rerender();
              });
            }
            g.appendChild(cg);
          });

          /* ================================================================
             LEFT BOTTOM (x: 52..768, y: 478..756): 经验 MLE 马尔可夫转移图
             ================================================================ */
          const mleOp = stepFocus === "mc" ? 0.45 : 1;
          const mleG = S.el("g", { opacity: mleOp });
          mleG.appendChild(S.el("rect", {
            x: lx, y: 478, width: lw, height: 278, rx: 12,
            fill: P.white, stroke: stepFocus === "td" ? P.teal : "#CBD5E1",
            "stroke-width": stepFocus === "td" ? 2.2 : 1.3
          }));
          S.richText(mleG, {
            x: lx + 18, y: 490, w: 500, h: 26,
            text: "经验极大似然（MLE）马尔可夫转移图",
            fontSize: 16.5, weight: 800, color: P.navy
          });
          mathPill(mleG, S, {
            x: lx + lw - 16, y: 503, anchor: "end", w: 196, h: 25,
            text: "批量 $\\mathrm{TD}(0)$ 确定等价模型",
            color: P.teal, bg: P.tealPale, border: P.teal, fontSize: 12
          });
          mleG.appendChild(S.el("line", {
            x1: lx + 16, y1: 522, x2: lx + lw - 16, y2: 522, stroke: P.rule, "stroke-width": 1
          }));

          const axPos = 152, ayPos = 626;
          const bxPos = 414, byPos = 626;
          const t1x = 674, t1y = 574;
          const t0x = 674, t0y = 678;

          // 转移边：A -> B (1.0), B -> +1 (nB1/K), B -> 0 ((1+nB0)/K)
          S.arrow(mleG, {
            x1: axPos + 42, y1: ayPos, x2: bxPos - 44, y2: byPos,
            color: P.brand, width: 3.2, marker: "arr-brand"
          });
          S.mathLabel(mleG, {
            x: (axPos + bxPos) / 2, y: ayPos - 22, w: 168, h: 26,
            tex: "\\hat{P}(\\mathrm{B}\\mid\\mathrm{A}) = 1.0", size: 13.5, color: P.brand
          });
          S.mathLabel(mleG, {
            x: (axPos + bxPos) / 2, y: ayPos + 20, w: 120, h: 22,
            tex: "\\hat{r}(\\mathrm{A}) = 0", size: 12.8, color: P.muted
          });

          const wB1 = 1.6 + 3.4 * stats.pB1;
          const wB0 = 1.6 + 3.4 * stats.pB0;
          S.arrow(mleG, {
            x1: bxPos + 40, y1: byPos - 14, x2: t1x - 58, y2: t1y + 4,
            color: P.green, width: wB1, marker: "arr-green"
          });
          S.mathLabel(mleG, {
            x: (bxPos + t1x) / 2 - 12, y: (byPos + t1y) / 2 - 22, w: 126, h: 38,
            tex: `\\hat{P}=\\frac{${stats.nB1}}{${stats.totalB}}`, size: 13.8, color: P.green
          });

          S.arrow(mleG, {
            x1: bxPos + 40, y1: byPos + 14, x2: t0x - 58, y2: t0y - 4,
            color: P.red, width: wB0, marker: "arr-red"
          });
          S.mathLabel(mleG, {
            x: (bxPos + t0x) / 2 - 12, y: (byPos + t0y) / 2 + 24, w: 126, h: 38,
            tex: `\\hat{P}=\\frac{${stats.nBZeroTotal}}{${stats.totalB}}`, size: 13.8, color: P.red
          });

          // 步骤 ③ 与自由模式下的柔和反向传播脉冲（+1 -> B -> A）
          if (stepFocus === "td" || stepFocus === "free") {
            const ph = sim.propPhase;
            let pxPulse, pyPulse;
            if (ph < 0.5) {
              const u = ph * 2;
              pxPulse = S.lerp(t1x - 56, bxPos + 34, S.easeInOut(u));
              pyPulse = S.lerp(t1y + 4, byPos - 10, S.easeInOut(u));
            } else {
              const u = (ph - 0.5) * 2;
              pxPulse = S.lerp(bxPos - 38, axPos + 38, S.easeInOut(u));
              pyPulse = byPos;
            }
            mleG.appendChild(S.el("circle", { cx: pxPulse, cy: pyPulse, r: 13, fill: "url(#glow-teal)", opacity: 0.9 }));
            mleG.appendChild(S.el("circle", { cx: pxPulse, cy: pyPulse, r: 5.2, fill: P.teal, stroke: P.white, "stroke-width": 1.6 }));
          }

          // 状态节点 A, B 与两类终局框
          mleG.appendChild(S.el("circle", { cx: axPos, cy: ayPos, r: 38, fill: P.pale, stroke: P.brand, "stroke-width": 2.6 }));
          S.tex(mleG, { x: axPos - 34, y: ayPos - 26, w: 68, h: 26, tex: "\\mathrm{A}", fontSize: 20, color: P.navy });
          S.tex(mleG, { x: axPos - 36, y: ayPos + 4, w: 72, h: 22, tex: stats.vTdA.toFixed(2), fontSize: 13.5, color: P.teal });

          mleG.appendChild(S.el("circle", { cx: bxPos, cy: byPos, r: 38, fill: P.tealPale, stroke: P.teal, "stroke-width": 2.6 }));
          S.tex(mleG, { x: bxPos - 34, y: byPos - 26, w: 68, h: 26, tex: "\\mathrm{B}", fontSize: 20, color: P.navy });
          S.tex(mleG, { x: bxPos - 36, y: byPos + 4, w: 72, h: 22, tex: stats.vTdB.toFixed(2), fontSize: 13.5, color: P.teal });

          mleG.appendChild(S.el("rect", { x: t1x - 54, y: t1y - 24, width: 108, height: 48, rx: 9, fill: P.greenPale, stroke: P.green, "stroke-width": 2 }));
          S.tex(mleG, { x: t1x - 50, y: t1y - 16, w: 100, h: 32, tex: "\\text{终 }(+1)", fontSize: 15, color: P.green });

          mleG.appendChild(S.el("rect", { x: t0x - 54, y: t0y - 24, width: 108, height: 48, rx: 9, fill: P.redPale, stroke: P.red, "stroke-width": 2 }));
          S.tex(mleG, { x: t0x - 50, y: t0y - 16, w: 100, h: 32, tex: "\\text{终 }(0)", fontSize: 15, color: P.red });

          S.richText(mleG, {
            x: lx + 20, y: 714, w: lw - 40, h: 38,
            text: `经验奖励均值：$\\hat{r}(\\mathrm{B}) = \\frac{${stats.nB1}}{${stats.totalB}} = ${stats.pB1.toFixed(3)}$（汇聚全部 $${stats.totalB}$ 条经 $\\mathrm{B}$ 的转移样本）`,
            fontSize: 13.2, weight: 600, color: P.slate, align: "center"
          });
          g.appendChild(mleG);

          /* ================================================================
             RIGHT TOP (x: 794..1554, y: 186..498): 批量 MC vs 批量 TD(0) 精确推导
             ================================================================ */
          const rx = 794, rw = 760, subW = 368;
          const mcBoxOp = hKey === "td" ? 0.38 : (stepFocus === "td" ? 0.52 : 1);
          const tdBoxOp = hKey === "mc" ? 0.38 : (stepFocus === "mc" ? 0.42 : 1);

          // 批量 MC 证明列
          const mcProofG = S.el("g", { opacity: mcBoxOp });
          mcProofG.appendChild(S.el("rect", {
            x: rx, y: 186, width: subW, height: 312, rx: 12,
            fill: P.goldPale, stroke: P.gold,
            "stroke-width": stepFocus === "mc" ? 2.4 : 1.5, "stroke-opacity": stepFocus === "mc" ? 0.95 : 0.55
          }));
          S.richText(mcProofG, {
            x: rx + 16, y: 198, w: subW - 32, h: 26,
            text: "批量 MC（最小化训练集平方误差）", fontSize: 16, weight: 800, color: P.gold
          });
          mcProofG.appendChild(S.el("line", {
            x1: rx + 14, y1: 230, x2: rx + subW - 14, y2: 230, stroke: P.gold, "stroke-opacity": 0.3, "stroke-width": 1
          }));
          S.tex(mcProofG, {
            x: rx + 14, y: 238, w: subW - 28, h: 40,
            tex: "\\min_V \\sum_{(s,G)\\in\\mathcal{D}} \\bigl(G - V(s)\\bigr)^2",
            fontSize: 15.2, color: P.navy, align: "center"
          });
          S.richText(mcProofG, {
            x: rx + 18, y: 284, w: subW - 36, h: 26,
            text: "• 驻点即各状态首访回报的样本均值", fontSize: 13.6, weight: 600, color: P.ink
          });
          S.richText(mcProofG, {
            x: rx + 18, y: 312, w: subW - 36, h: 26,
            text: "• 含 $\\mathrm{A}$ 仅第 $1$ 条（$G_0 = 0$）：", fontSize: 13.6, weight: 600, color: P.ink
          });
          S.tex(mcProofG, {
            x: rx + 26, y: 338, w: subW - 44, h: 30,
            tex: "V_{\\mathrm{MC}}(\\mathrm{A}) = 0.000", fontSize: 15.5, color: P.gold, align: "left"
          });
          S.richText(mcProofG, {
            x: rx + 18, y: 372, w: subW - 36, h: 26,
            text: `• 含 $\\mathrm{B}$ 共 $${stats.totalB}$ 条（$${stats.nB1}$ 次得 $+1$）：`, fontSize: 13.6, weight: 600, color: P.ink
          });
          S.tex(mcProofG, {
            x: rx + 26, y: 398, w: subW - 44, h: 38,
            tex: `V_{\\mathrm{MC}}(\\mathrm{B}) = \\frac{${stats.nB1}}{${stats.totalB}} = ${stats.vMcB.toFixed(3)}`,
            fontSize: 14.8, color: P.navy, align: "left"
          });
          S.richText(mcProofG, {
            x: rx + 18, y: 444, w: subW - 36, h: 46,
            text: "训练集上 $\\mathrm{A}$ 的误差为 $0$，但完全忽略了 $\\mathrm{A}\\to\\mathrm{B}$ 的后继转移结构。",
            fontSize: 12.6, weight: 600, color: P.muted, lineHeight: 1.42
          });
          g.appendChild(mcProofG);

          // 批量 TD(0) 证明列
          const tdProofX = rx + subW + 24;
          const tdProofG = S.el("g", { opacity: tdBoxOp });
          tdProofG.appendChild(S.el("rect", {
            x: tdProofX, y: 186, width: subW, height: 312, rx: 12,
            fill: P.tealPale, stroke: P.teal,
            "stroke-width": stepFocus === "td" ? 2.4 : 1.5, "stroke-opacity": stepFocus === "td" ? 0.95 : 0.55
          }));
          S.richText(tdProofG, {
            x: tdProofX + 16, y: 198, w: subW - 32, h: 26,
            text: "批量 $\\mathrm{TD}(0)$（确定等价 MLE 解）", fontSize: 16, weight: 800, color: P.teal
          });
          tdProofG.appendChild(S.el("line", {
            x1: tdProofX + 14, y1: 230, x2: tdProofX + subW - 14, y2: 230, stroke: P.teal, "stroke-opacity": 0.3, "stroke-width": 1
          }));
          S.tex(tdProofG, {
            x: tdProofX + 14, y: 238, w: subW - 28, h: 40,
            tex: "\\sum_{t:\\,S_t=s}\\delta_t = 0 \\iff V = \\hat{r} + \\gamma\\hat{P}V",
            fontSize: 15, color: P.navy, align: "center"
          });
          S.richText(tdProofG, {
            x: tdProofX + 18, y: 284, w: subW - 36, h: 26,
            text: "• 先解经验状态 $\\mathrm{B}$ 的 Bellman 方程：", fontSize: 13.6, weight: 600, color: P.ink
          });
          S.tex(tdProofG, {
            x: tdProofX + 26, y: 310, w: subW - 44, h: 38,
            tex: `V_{\\mathrm{TD}}(\\mathrm{B}) = \\frac{${stats.nB1}}{${stats.totalB}} = ${stats.vTdB.toFixed(3)}`,
            fontSize: 14.8, color: P.navy, align: "left"
          });
          S.richText(tdProofG, {
            x: tdProofX + 18, y: 352, w: subW - 36, h: 26,
            text: "• 再借 $\\hat{P}(\\mathrm{B}\\mid\\mathrm{A}) = 1$ 反推状态 $\\mathrm{A}$：", fontSize: 13.6, weight: 600, color: P.ink
          });
          const classicFracTag = (stats.nB1 === 6 && stats.totalB === 8 && Math.abs(gamma - 1) < 1e-6) ? " = \\tfrac{3}{4}" : "";
          S.tex(tdProofG, {
            x: tdProofX + 22, y: 382, w: subW - 36, h: 36,
            tex: `V_{\\mathrm{TD}}(\\mathrm{A}) = ${gamma.toFixed(2)}\\times ${stats.vTdB.toFixed(3)} = ${stats.vTdA.toFixed(3)}${classicFracTag}`,
            fontSize: 14.4, color: P.teal, align: "left"
          });
          S.richText(tdProofG, {
            x: tdProofX + 18, y: 444, w: subW - 36, h: 46,
            text: "跨轨迹共享状态 $\\mathrm{B}$ 的统计，在马尔可夫环境下对未来新轨迹泛化更准。",
            fontSize: 12.6, weight: 600, color: P.muted, lineHeight: 1.42
          });
          g.appendChild(tdProofG);

          /* ================================================================
             RIGHT BOTTOM (x: 794..1554, y: 516..756): 目标函数几何 + 柱状定量对比
             ================================================================ */
          // 左半：1D 目标抛物线几何（MC 平方误差 vs TD Bellman 残差平方）
          const px0 = rx, py0 = 516, pw0 = 386, ph0 = 240;
          g.appendChild(S.el("rect", {
            x: px0, y: py0, width: pw0, height: ph0, rx: 12,
            fill: P.white, stroke: "#CBD5E1", "stroke-width": 1.3
          }));
          S.richText(g, {
            x: px0 + 14, y: py0 + 10, w: pw0 - 28, h: 24,
            text: "目标极小点对照（横轴为候选估值 $v = V(\\mathrm{A})$）",
            fontSize: 13.6, weight: 800, color: P.navy
          });
          const gpx = px0 + 46, gpy = py0 + 44, gpw = pw0 - 66, gph = ph0 - 82;
          const gsx = v => gpx + S.clamp(v, 0, 1) * gpw;
          const gsy = yv => gpy + gph - S.clamp(yv, 0, 1) * gph;

          g.appendChild(S.el("line", { x1: gpx, y1: gpy, x2: gpx, y2: gpy + gph, stroke: P.slate, "stroke-width": 1.3 }));
          g.appendChild(S.el("line", { x1: gpx, y1: gpy + gph, x2: gpx + gpw, y2: gpy + gph, stroke: P.slate, "stroke-width": 1.3 }));
          [0, 0.25, 0.5, 0.75, 1.0].forEach(tv => {
            const xx = gsx(tv);
            g.appendChild(S.el("line", { x1: xx, y1: gpy + gph, x2: xx, y2: gpy + gph + 4, stroke: P.slate, "stroke-width": 1.2 }));
            g.appendChild(S.el("text", { x: xx, y: gpy + gph + 17, fill: P.subtle, "font-size": 11.5, "text-anchor": "middle" }, tv.toFixed(2)));
          });

          // MC 抛物线 J_MC(v) = (0 - v)^2 与 TD 抛物线 J_TD(v) = (vTdA - v)^2
          const ptsMcObj = [], ptsTdObj = [];
          for (let i = 0; i <= 50; i++) {
            const v = i / 50;
            ptsMcObj.push(`${i === 0 ? "M" : "L"} ${gsx(v).toFixed(1)} ${gsy(v * v).toFixed(1)}`);
            ptsTdObj.push(`${i === 0 ? "M" : "L"} ${gsx(v).toFixed(1)} ${gsy(Math.pow(v - stats.vTdA, 2)).toFixed(1)}`);
          }
          g.appendChild(S.el("path", {
            d: ptsMcObj.join(" "), fill: "none", stroke: P.gold, "stroke-width": 2.6, opacity: mcBoxOp
          }));
          g.appendChild(S.el("path", {
            d: ptsTdObj.join(" "), fill: "none", stroke: P.teal, "stroke-width": 2.8, opacity: tdBoxOp
          }));

          // 两个极小点标记与水平分歧双向标注
          const xMcMin = gsx(0), xTdMin = gsx(stats.vTdA);
          g.appendChild(S.el("circle", { cx: xMcMin, cy: gsy(0), r: 6, fill: P.gold, stroke: P.white, "stroke-width": 2 }));
          g.appendChild(S.el("circle", { cx: xTdMin, cy: gsy(0), r: 6, fill: P.teal, stroke: P.white, "stroke-width": 2 }));
          if (stats.vTdA > 0.08) {
            g.appendChild(S.el("line", {
              x1: xMcMin + 8, y1: gpy + 46, x2: xTdMin - 8, y2: gpy + 46,
              stroke: P.brand, "stroke-width": 1.8, "marker-end": "url(#arr-brand)"
            }));
            S.mathLabel(g, {
              x: (xMcMin + xTdMin) / 2, y: gpy + 33, w: 120, h: 20,
              tex: `\\Delta = +${stats.vTdA.toFixed(2)}`, size: 12, color: P.brand
            });
          }
          S.mathLabel(g, { x: gpx + 4, y: gpy + 10, anchor: "start", w: 122, h: 22, tex: "J_{\\mathrm{MC}}(v) = v^2", size: 11.4, color: P.gold });
          S.mathLabel(g, { x: gpx + gpw - 6, y: gpy + 10, anchor: "end", w: 186, h: 22, tex: "J_{\\mathrm{TD}}(v)=(v-\\gamma\\hat{V}(\\mathrm{B}))^2", size: 11.0, color: P.teal });

          // 右半：四项批量估值定量柱状图
          const bx0 = rx + pw0 + 18, by0 = 516, bw0 = rw - pw0 - 18, bh0 = 240;
          g.appendChild(S.el("rect", {
            x: bx0, y: by0, width: bw0, height: bh0, rx: 12,
            fill: P.white, stroke: "#CBD5E1", "stroke-width": 1.3
          }));
          S.richText(g, {
            x: bx0 + 14, y: by0 + 10, w: bw0 - 28, h: 24,
            text: "批量收敛估值定量对比", fontSize: 14, weight: 800, color: P.navy
          });
          const barItems = [
            { tex: "V_{\\mathrm{MC}}(\\mathrm{A})", val: stats.vMcA, color: P.gold, op: mcBoxOp },
            { tex: "V_{\\mathrm{TD}}(\\mathrm{A})", val: stats.vTdA, color: P.teal, op: tdBoxOp },
            { tex: "V_{\\mathrm{MC}}(\\mathrm{B})", val: stats.vMcB, color: P.brandLight, op: mcBoxOp },
            { tex: "V_{\\mathrm{TD}}(\\mathrm{B})", val: stats.vTdB, color: P.brand, op: tdBoxOp }
          ];
          barItems.forEach((it, idx) => {
            const ryy = by0 + 52 + idx * 45;
            const bgG = S.el("g", { opacity: it.op });
            S.mathLabel(bgG, {
              x: bx0 + 14, y: ryy + 10, anchor: "start", w: 92, h: 26,
              tex: it.tex, size: 13.8, color: P.navy
            });
            const trackX = bx0 + 108, trackW = bw0 - 184;
            bgG.appendChild(S.el("rect", {
              x: trackX, y: ryy, width: trackW, height: 20, rx: 5, fill: "#F1F5F9"
            }));
            bgG.appendChild(S.el("rect", {
              x: trackX, y: ryy, width: Math.max(4, trackW * S.clamp(it.val, 0, 1)), height: 20, rx: 5,
              fill: it.color
            }));
            S.tex(bgG, {
              x: trackX + trackW + 6, y: ryy - 2, w: 62, h: 24,
              tex: it.val.toFixed(3), fontSize: 13.5, color: it.color, align: "right"
            });
            g.appendChild(bgG);
          });

          /* ---------- BOTTOM LINKED EQUATION STRIP (KaTeX) ---------- */
          S.linkedEq(g, {
            x: 52, y: 774, w: 1502, h: 60, fontSize: 16, ctx,
            tokens: [
              { text: "批量确定等价性：", w: 146 },
              { tex: "V_{\\mathrm{MC}}(\\mathrm{A}) = 0", key: "mc", color: P.gold, bg: P.goldPale, w: 162 },
              { tex: "\\neq", w: 38 },
              { tex: `V_{\\mathrm{TD}}(\\mathrm{A}) = \\gamma\\,\\frac{${stats.nB1}}{${stats.totalB}} = ${stats.vTdA.toFixed(3)}`, key: "td", color: P.teal, bg: P.tealPale, w: 286 },
              { text: "｜", w: 26 },
              { tex: "\\hat{V}_{\\mathrm{TD}} = (I - \\gamma\\hat{P})^{-1}\\hat{r}", key: "td", color: P.brand, bg: P.pale, w: 248 }
            ]
          });
        }
      },

      /* ====================================================================
         Beat 4 (自测): 第 5 章三道随堂自测题
         ==================================================================== */
      {
        tag: "自测",
        title: "第 5 章随堂自测：确定等价性、偏差方差与任务适用性",
        shortTitle: "第 5 章随堂自测",
        core: "检验经典 $\\mathrm{A}$–$\\mathrm{B}$ 两态批量 $\\mathrm{TD}(0)$ 精确数值、MC 与 $\\mathrm{TD}(0)$ 的偏差–方差权衡以及持续任务适用原因",
        caption: "请完成下方三道第 5 章随堂自测题，巩固无模型预测中蒙特卡洛与时序差分的核心异同。",
        duration: 4,
        render(g, _progress, _params, S) {
          const P = S.P;
          const cols = [
            {
              x: 42, title: "一、无模型更新模板", accent: P.brand,
              lines: [
                "撤去转移概率 $p$，改用真实轨迹样本",
                "统一增量形式 $V(S_t) \\leftarrow V(S_t) + \\alpha[Y_t - V(S_t)]$",
                "MC 取 $Y_t = G_t$，$\\mathrm{TD}(0)$ 取 $Y_t = R_{t+1} + \\gamma V(S_{t+1})$"
              ]
            },
            {
              x: 558, title: "二、偏差与方差权衡", accent: P.teal,
              lines: [
                "首次访问 MC 对 $v_\\pi$ 无自举偏差、方差较高",
                "$\\mathrm{TD}(0)$ 存在可衰减初值偏差、单步方差更低",
                "$\\mathrm{TD}(0)$ 无需等待终局，直接支持持续任务"
              ]
            },
            {
              x: 1074, title: "三、批量确定等价性", accent: P.gold,
              lines: [
                "经典 $8$ 条 $\\mathrm{A}$–$\\mathrm{B}$ 样本上两类批量解分歧",
                "批量 MC 最小化训练集平方误差得 $V_{\\mathrm{MC}}(\\mathrm{A}) = 0$",
                "批量 $\\mathrm{TD}(0)$ 解经验 MLE 模型得 $V_{\\mathrm{TD}}(\\mathrm{A}) = 0.75$"
              ]
            }
          ];
          cols.forEach(c => {
            S.card(g, { x: c.x, y: 170, w: 484, h: 640, title: c.title, accent: c.accent, fill: P.pale });
            c.lines.forEach((ln, li) => {
              S.richText(g, {
                x: c.x + 24, y: 248 + li * 62, w: 436, h: 48,
                text: ln, fontSize: 16.5, weight: 600, color: P.ink, lineHeight: 1.45
              });
            });
          });
        },
        questions: [
          {
            type: "number",
            prompt: "在经典 $\\mathrm{A}$–$\\mathrm{B}$ 两态批量算例（折扣率 $\\gamma = 1$）中，共观测到 $8$ 条回合：$1$ 条「$\\mathrm{A}\\xrightarrow{0}\\mathrm{B}\\xrightarrow{0}\\text{终}$」，$6$ 条「$\\mathrm{B}\\xrightarrow{1}\\text{终}$」，$1$ 条「$\\mathrm{B}\\xrightarrow{0}\\text{终}$」。批量 $\\mathrm{TD}(0)$ 收敛后给出的状态估值 $V_{\\mathrm{TD}}(\\mathrm{A})$ 等于多少？（可填小数或分数如 $3/4$）",
            answer: 0.75,
            tol: 0.01,
            explain: "批量 $\\mathrm{TD}(0)$ 收敛至经验极大似然 MDP 的确定等价价值：$\\hat{P}(\\mathrm{B}\\mid\\mathrm{A}) = 1$、$\\hat{r}(\\mathrm{A}) = 0$、$\\hat{r}(\\mathrm{B}) = 6/8 = 3/4$，故 $V_{\\mathrm{TD}}(\\mathrm{A}) = 0 + 1 \\times 3/4 = 0.75$（而批量 MC 仅按含 $\\mathrm{A}$ 轨迹求均值得到 $V_{\\mathrm{MC}}(\\mathrm{A}) = 0$）。"
          },
          {
            type: "choice",
            prompt: "在同策略无模型预测中，首次访问 MC 与 $\\mathrm{TD}(0)$ 的偏差–方差权衡表现为以下哪一项？",
            options: [
              "MC 偏差高但方差低，$\\mathrm{TD}(0)$ 严格无偏但方差高",
              "MC 目标 $G_t$ 对 $v_\\pi$ 无偏但累积整局随机性导致方差较高；$\\mathrm{TD}(0)$ 自举引入与初值相关的偏差，但仅依赖单步转移噪声故方差更低",
              "两者在任意有限步数下均严格无偏且方差相同",
              "只有 MC 能收敛到真实价值 $v_\\pi$，$\\mathrm{TD}(0)$ 在表格情形下无法收敛"
            ],
            answer: 1,
            explain: "完整回报 $G_t$ 的期望严格等于 $v_\\pi(s)$，但聚合了整局所有后续随机转移；$\\mathrm{TD}(0)$ 用当前估值 $V(S_{t+1})$ 截断未来噪声，以随迭代衰减的初始偏差换取更低方差与更快收敛。"
          },
          {
            type: "choice",
            prompt: "为什么 $\\mathrm{TD}(0)$ 可以直接应用于无终止时刻的持续任务，而标准蒙特卡洛（MC）预测不能直接套用？",
            options: [
              "因为 $\\mathrm{TD}(0)$ 不需要环境返回的标量奖励信号",
              "因为 MC 必须等待整回合终止才能算得完整回报 $G_t$，而 $\\mathrm{TD}(0)$ 仅凭单步转移 $(S_t, R_{t+1}, S_{t+1})$ 与当前估值即可在线自举更新",
              "因为标准 MC 必须事先已知一步联合概率 $p$",
              "因为 $\\mathrm{TD}(0)$ 不需要设置学习步长 $\\alpha$"
            ],
            answer: 1,
            explain: "持续任务永不终止，整局完整回报 $G_t$ 无法在有限步内回填且轨迹缓存无界；$\\mathrm{TD}(0)$ 每步仅需单步后果与当前价值表 $V(S_{t+1})$ 即可实时完成在线更新。"
          }
        ]
      }
    ]
  });
})();
