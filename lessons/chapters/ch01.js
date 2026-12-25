/* ==========================================================================
   第 1 章：强化学习问题与大世界视角 (v2.1 分步引导与离线 KaTeX 版)
   4 节拍交互式矢量动画 · 对齐 Slides v2.1 Academic Blue 视觉语言
   经验流与延迟折扣回报 · 容量缺口与状态折叠 (01T01) · 复合误差与闭环纠偏
   ========================================================================== */
(function () {
  "use strict";

  /* ---------- Dock Sync & Shared Helper Primitives ---------- */
  function syncDockSlider(sliderIdx, value, formatted) {
    try {
      if (typeof document === "undefined") return;
      const dock = document.getElementById("rlm-dock");
      if (!dock || !dock.querySelectorAll) return;
      const inputs = dock.querySelectorAll('input[type="range"]');
      const inp = inputs[sliderIdx];
      if (!inp) return;
      inp.value = String(value);
      const valEl = inp.parentElement && inp.parentElement.querySelector
        ? inp.parentElement.querySelector(".rlm-ctrl-val")
        : null;
      if (valEl) valEl.textContent = formatted !== undefined ? formatted : Number(value).toFixed(2);
    } catch (_) {}
  }

  function syncDockToggle(groupIdx, optionIdx) {
    try {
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
    } catch (_) {}
  }

  function mathPill(parent, S, {
    x, y, text, color, bg, fontSize = 13, anchor = "start", w, h = 28,
    strokeOpacity = 0.45, dashed = false, opacity = 1
  }) {
    const str = String(text || "");
    let wBox = w;
    if (!wBox) {
      const clean = str.replace(/\\[a-zA-Z]+/g, "x").replace(/[{}^_$]/g, "");
      let est = 0;
      for (let i = 0; i < clean.length; i++) {
        est += clean.charCodeAt(i) > 255 ? fontSize * 1.05 : fontSize * 0.64;
      }
      wBox = Math.max(72, est + 28);
    }
    const rx = anchor === "middle" ? x - wBox / 2 : anchor === "end" ? x - wBox : x;
    const g = S.el("g", { opacity });
    g.appendChild(S.el("rect", {
      x: rx, y: y - h / 2, width: wBox, height: h, rx: h / 2,
      fill: bg, stroke: color, "stroke-opacity": strokeOpacity, "stroke-width": 1.3,
      "stroke-dasharray": dashed ? "5 3" : undefined
    }));
    S.richText(g, {
      x: rx + 6, y: y - h / 2 + 2, w: Math.max(20, wBox - 12), h: h - 4,
      text: str, fontSize, weight: 700, color, align: "center", lineHeight: 1.2
    });
    parent.appendChild(g);
    return g;
  }

  /* Deterministic Mulberry32 PRNG */
  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) >>> 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  /* ========================================================================
     BEAT 1 MODEL: Continuous Experience Stream & Delayed Discounted Return
     Horizon T = 5 (k = 0, 1, 2, 3, 4)
       Strategy A (immediate): R_{t+1} = +1, then 0, 0, 0, 0 -> G_t = 1
       Strategy B (delayed):   0, 0, 0, 0, then R_{t+5} = +R_delay -> G_t = gamma^4 R_delay
     Crossover threshold: gamma* = R_delay^(-1/4)
     ======================================================================== */
  const B1_HORIZON = 5;

  function makeBeat1State() {
    return {
      posFloat: 3.4,       // Mid-stream visual state for thumbnail & initial preview
      singleTime: 0,       // Step 1 calm single-triplet timer (0..7s)
      accumTime: 0,        // Step 2 step-by-step accumulation timer
      sweepTime: 0,        // Step 3 calm gamma sweep timer
      autoSweep: false,    // Disabled immediately if user drags gamma slider
      userEditedGamma: false,
      holdTimer: 0
    };
  }

  function b1Rewards(strategy, rDelay) {
    if (strategy === "immediate") return [1, 0, 0, 0, 0];
    return [0, 0, 0, 0, rDelay];
  }

  function b1PartialReturn(rewards, gamma, maxStepIncl) {
    let sum = 0;
    for (let k = 0; k <= Math.min(B1_HORIZON - 1, maxStepIncl); k++) {
      sum += Math.pow(gamma, k) * rewards[k];
    }
    return sum;
  }

  /* ========================================================================
     BEAT 2 MODEL: Closed Small World vs Open Big World State Folding (01T01)
     |S_env| = 12 environment states with required optimal action a* in {L, R}
     Action gaps: g1 = 1.00 (L states), g2 = 0.80 (R states)
     Bayes irreducible control loss inside a conflicted cell with mix (p, 1-p):
       inf_{pi in Pi_Z} L(pi | z) = min{ p * g1, (1 - p) * g2 }
     ======================================================================== */
  const B2_ENV_COUNT = 12;
  const B2_G1 = 1.00;
  const B2_G2 = 0.80;

  function makeBeat2State() {
    return {
      phase: 0.4,
      foldTimer: 0,
      autoFold: false,
      sweepTimer: 0,
      autoSweepP: false,
      userTouched: false
    };
  }

  /* Deterministic 12 environment states balanced by pMix with interleaved L/R pattern */
  function buildBeat2Mapping(zCap, pMix, grouping) {
    const cap = Math.max(2, Math.min(B2_ENV_COUNT, Math.round(zCap)));
    const nLeft = Math.max(1, Math.min(B2_ENV_COUNT - 1, Math.round(B2_ENV_COUNT * pMix)));
    // Interleave L and R states smoothly across indices 0..11
    const envStates = [];
    let leftPlaced = 0;
    for (let i = 0; i < B2_ENV_COUNT; i++) {
      const targetLeft = Math.round(((i + 1) * nLeft) / B2_ENV_COUNT);
      const isLeft = targetLeft > leftPlaced;
      if (isLeft) leftPlaced++;
      envStates.push({
        id: i,
        label: `s_{${i + 1}}`,
        opt: isLeft ? "L" : "R",
        gap: isLeft ? B2_G1 : B2_G2
      });
    }

    // Assign each environment state s_i to a subjective cell z_j in 0..cap-1
    const cells = [];
    for (let j = 0; j < cap; j++) {
      cells.push({ id: j, states: [], nL: 0, nR: 0, conflict: false, bayesLoss: 0 });
    }

    if (cap >= B2_ENV_COUNT) {
      envStates.forEach((st, i) => {
        st.z = i;
        cells[i].states.push(st);
      });
    } else if (grouping === "aligned") {
      // Group L states into first leftCells slots, R states into remaining slots (zero conflict)
      const leftCells = Math.max(1, Math.min(cap - 1, Math.round((cap * nLeft) / B2_ENV_COUNT)));
      const rightCells = Math.max(1, cap - leftCells);
      let lIdx = 0, rIdx = 0;
      envStates.forEach(st => {
        const z = st.opt === "L"
          ? (lIdx++ % leftCells)
          : (leftCells + (rIdx++ % rightCells));
        st.z = z;
        cells[z].states.push(st);
      });
    } else {
      // Appearance-based folding (modulo cap): naturally collides opposite actions when cap < 12
      // Ensure at least one conflicted cell exists whenever cap < 12
      envStates.forEach((st, i) => {
        const z = i % cap;
        st.z = z;
        cells[z].states.push(st);
      });
      // Edge guard: if cap happens to separate L/R purely by parity (e.g. cap=2 with alternating L,R),
      // swap two adjacent assignments so appearance folding exhibits non-degenerate conflict
      const hasAny = cells.some(c => {
        const hasL = c.states.some(s => s.opt === "L");
        const hasR = c.states.some(s => s.opt === "R");
        return hasL && hasR;
      });
      if (!hasAny && cap < B2_ENV_COUNT) {
        const sL = envStates.find(s => s.opt === "L");
        const sR = envStates.find(s => s.opt === "R");
        if (sL && sR && sL.z !== sR.z) {
          const oldZ = sR.z;
          cells[oldZ].states = cells[oldZ].states.filter(s => s.id !== sR.id);
          sR.z = sL.z;
          cells[sL.z].states.push(sR);
        }
      }
    }

    let conflictedCells = 0;
    let focalCell = cells[0];
    let globalLoss = 0;
    cells.forEach(c => {
      c.nL = c.states.filter(s => s.opt === "L").length;
      c.nR = c.states.filter(s => s.opt === "R").length;
      c.conflict = c.nL > 0 && c.nR > 0;
      if (c.conflict) {
        conflictedCells++;
        const pLocal = c.nL / c.states.length;
        c.bayesLoss = Math.min(pLocal * B2_G1, (1 - pLocal) * B2_G2);
        globalLoss += (c.states.length / B2_ENV_COUNT) * c.bayesLoss;
      } else {
        c.bayesLoss = 0;
      }
    });
    const firstConflict = cells.find(c => c.conflict);
    if (firstConflict) focalCell = firstConflict;

    const hasConflict = conflictedCells > 0;
    const focalBayesBound = hasConflict ? Math.min(pMix * B2_G1, (1 - pMix) * B2_G2) : 0;

    return {
      cap,
      envStates,
      cells,
      conflictedCells,
      hasConflict,
      focalCell,
      focalBayesBound,
      globalLoss
    };
  }

  /* ========================================================================
     BEAT 3 MODEL: Compounding Error O(eps * H^2) vs Closed-Loop O(eps * H)
     Common-random-number stochastic rollouts across H_MAX = 40 steps
     ======================================================================== */
  const B3_H_MAX = 40;
  const B3_NUM_TRAJ = 14;
  const B3_CORRIDOR = 0.20;
  const B3_EPS_OOD = 0.65;

  function makeBeat3State() {
    return {
      seed: 10371,
      tCursor: 24,
      stepAnim: 0,
      shimmer: 0
    };
  }

  /* Generate deterministic common-random-number trajectories up to B3_H_MAX */
  function buildBeat3Rollouts(seed, eps, qRec) {
    const rng = mulberry32(seed);
    const openTrajs = [];
    const closedTrajs = [];
    const openOodFrac = new Array(B3_H_MAX + 1).fill(0);
    const openEmpCost = new Array(B3_H_MAX + 1).fill(0);
    const closedEmpCost = new Array(B3_H_MAX + 1).fill(0);

    // Pre-sample uniform random numbers so smooth dragging of eps/H never flickers
    const draws = [];
    for (let i = 0; i < B3_NUM_TRAJ; i++) {
      const row = [];
      for (let t = 0; t < B3_H_MAX; t++) {
        row.push({
          uErr: rng(),
          sign: rng() < 0.5 ? -1 : 1,
          mag: 0.75 + rng() * 0.50,
          uRec: rng(),
          jitter: (rng() - 0.5) * 0.045
        });
      }
      draws.push(row);
    }

    // Trajectory 0 is a clean hero trajectory whose first deviation occurs reliably around t = 5
    // so Step 1 (single-step shift) is always pedagogically crisp!
    const heroErrStep = 5;
    for (let i = 0; i < B3_NUM_TRAJ; i++) {
      let yOpen = 0;
      let oodOpen = false;
      let cumOpen = 0;
      const ptsOpen = [{ t: 0, y: 0, ood: false, cost: 0 }];

      let yClosed = 0;
      let oodClosed = false;
      let cumClosed = 0;
      const ptsClosed = [{ t: 0, y: 0, ood: false, cost: 0 }];

      const heroDir = i % 2 === 0 ? 1 : -1;

      for (let t = 1; t <= B3_H_MAX; t++) {
        const d = draws[i][t - 1];
        const triggerInDist = (i === 0 && t === heroErrStep) ? true : (d.uErr < eps);

        // --- Open-loop behavioral cloning rollout ---
        if (!oodOpen) {
          if (triggerInDist) {
            const dir = i === 0 ? 1 : d.sign;
            yOpen += dir * (0.24 + 0.06 * d.mag);
            oodOpen = Math.abs(yOpen) > B3_CORRIDOR;
            cumOpen += 1.0;
          } else {
            yOpen = yOpen * 0.85 + d.jitter;
          }
        } else {
          // Once off-distribution, error rate jumps to eps_ood >> eps
          const dir = yOpen >= 0 ? 1 : -1;
          if (d.uErr < B3_EPS_OOD) {
            yOpen += dir * (0.045 + 0.045 * d.mag);
            cumOpen += 1.0;
          } else {
            yOpen += d.jitter * 1.4;
            cumOpen += 0.35;
          }
        }
        yOpen = Math.max(-0.98, Math.min(0.98, yOpen));
        ptsOpen.push({ t, y: yOpen, ood: oodOpen, cost: cumOpen });

        // --- Closed-loop interactive RL recovery rollout ---
        if (!oodClosed) {
          if (triggerInDist) {
            const dir = i === 0 ? heroDir : d.sign;
            yClosed += dir * (0.23 + 0.05 * d.mag);
            oodClosed = Math.abs(yClosed) > B3_CORRIDOR;
            cumClosed += 1.0;
          } else {
            yClosed = yClosed * 0.78 + d.jitter * 0.85;
          }
        } else {
          if (d.uRec < qRec) {
            // Closed-loop feedback pulls state cleanly back inside the corridor
            yClosed *= 0.36;
            if (Math.abs(yClosed) <= B3_CORRIDOR) oodClosed = false;
            cumClosed += 0.25;
          } else {
            const dir = yClosed >= 0 ? 1 : -1;
            yClosed += dir * 0.05;
            cumClosed += 1.0;
          }
        }
        yClosed = Math.max(-0.95, Math.min(0.95, yClosed));
        ptsClosed.push({ t, y: yClosed, ood: oodClosed, cost: cumClosed });

        if (oodOpen) openOodFrac[t] += 1 / B3_NUM_TRAJ;
        openEmpCost[t] += cumOpen / B3_NUM_TRAJ;
        closedEmpCost[t] += cumClosed / B3_NUM_TRAJ;
      }

      openTrajs.push(ptsOpen);
      closedTrajs.push(ptsClosed);
    }

    return { openTrajs, closedTrajs, openOodFrac, openEmpCost, closedEmpCost, heroErrStep };
  }

  /* ========================================================================
     REGISTER CHAPTER 1
     ======================================================================== */
  window.RLMorph.register({
    id: "ch01",
    num: 1,
    title: "强化学习问题与大世界视角",
    subtitle: "经验流交互闭环与延迟折扣回报、大世界容量缺口与状态折叠下界、模仿学习复合误差与闭环纠偏证明",
    takeaway: "强化学习通过连续经验流中的动作与延迟奖励反馈优化长期折扣回报；在大世界表征容量受限时，唯有异优动作冲突折叠才会诱发严格正的贝叶斯不可约控制损失；相较开环模仿的二次复合误差，闭环交互采样可将分布偏移压回线性量级。",
    tags: ["经验流闭环", "折扣回报", "大世界状态折叠", "01T01 冲突下界", "复合误差与纠偏"],
    beats: [
      /* ====================================================================
         Beat 1 (概念): 经验流交互闭环与延迟折扣回报 G_t
         ==================================================================== */
      {
        tag: "概念",
        title: "经验流交互闭环与延迟折扣回报 $G_t$",
        shortTitle: "经验流与折扣回报",
        core: "智能体沿经验流逐时刻发出动作 $A_t$ 并接收环境后果 $(O_{t+1}, R_{t+1})$，折扣率 $\\gamma$ 权衡即时收益与延迟高回报并决定最优决策",
        caption: "观察连续经验流中的单步交互三元组、延迟奖励的指数折扣累加，以及折扣率 $\\gamma$ 跨过临界阈值 $\\gamma^\\star = R_{\\mathrm{delay}}^{-1/4}$ 时最优方案的翻转。",
        steps: [
          {
            short: "单步交互三元组",
            focus: "single",
            duration: 7.0,
            caption: "聚焦单步交互 $k=0$：智能体基于当前观测 $O_t$ 发出动作 $A_t$，环境依物理规律返回下一时刻观测 $O_{t+1}$ 与标量奖励 $R_{t+1}$；按控制权边界，执行器与奖励产生机制均归环境，策略不可直接篡改。",
            onEnter(sim, params) {
              sim.singleTime = 0;
              sim.posFloat = 0;
              sim.autoSweep = false;
              params.strategy = "immediate";
              syncDockToggle(0, 1);
            }
          },
          {
            short: "延迟奖励的折扣累加",
            focus: "accum",
            duration: 7.5,
            caption: "沿时间步 $k = 0, 1, 2, 3, 4$ 逐拍推进：即时方案在 $k=0$ 立即获得 $R_{t+1}=+1$，延迟方案前四步奖励为 $0$ 并在 $k=4$ 收到 $+R_{\\mathrm{delay}}$，经折扣权重 $\\gamma^k$ 累加为长期回报 $G_t = \\sum_{k=0}^{4} \\gamma^k R_{t+k+1}$。",
            onEnter(sim, params) {
              sim.accumTime = 0;
              sim.posFloat = 0;
              sim.autoSweep = false;
              params.strategy = "delayed";
              syncDockToggle(0, 0);
            }
          },
          {
            short: "折扣率 $\\gamma$ 改变最优决策",
            focus: "sweep",
            duration: 7.5,
            caption: "平稳扫过折扣率 $\\gamma \\in [0.45, 0.92]$：当 $\\gamma < \\gamma^\\star = R_{\\mathrm{delay}}^{-1/4}$ 时即时小奖占优；一旦 $\\gamma$ 跨过 $\\gamma^\\star$，远端奖励的折现值 $\\gamma^4 R_{\\mathrm{delay}}$ 反超 $1$，最优动作发生翻转。",
            onEnter(sim, params) {
              sim.sweepTime = 0;
              sim.posFloat = 4.0;
              sim.autoSweep = !sim.userEditedGamma;
              if (sim.autoSweep) {
                params.gamma = 0.45;
                syncDockSlider(0, params.gamma, params.gamma.toFixed(2));
              }
            }
          },
          {
            short: "自由调节参数",
            focus: "free",
            duration: 7.0,
            caption: "自由探索：拖动折扣率 $\\gamma$ 与延迟奖励 $R_{\\mathrm{delay}}$ 滑块，点击舞台上的即时或延迟轨道切换观察方案，或点击“前进一步”逐拍检验 $\\gamma^k R_{t+k+1}$ 的累加效果。",
            onEnter(sim, params) {
              sim.autoSweep = false;
              if (!sim.userEditedGamma && params.gamma < 0.55) {
                params.gamma = 0.80;
                syncDockSlider(0, params.gamma, params.gamma.toFixed(2));
              }
            }
          }
        ],
        controls: [
          {
            id: "gamma",
            type: "slider",
            label: "折扣率 $\\gamma$",
            min: 0.35, max: 0.98, step: 0.01, default: 0.80,
            format: v => v.toFixed(2)
          },
          {
            id: "rDelay",
            type: "slider",
            label: "延迟奖励 $R_{\\mathrm{delay}}$",
            min: 2.0, max: 8.0, step: 0.5, default: 5.0,
            format: v => "+" + v.toFixed(1)
          },
          {
            id: "strategy",
            type: "toggle",
            label: "观察方案",
            options: [
              { value: "delayed", label: "延迟大奖 ($k=4$)" },
              { value: "immediate", label: "即时小奖 ($k=0$)" }
            ],
            default: "delayed"
          },
          {
            id: "step1",
            type: "button",
            label: "前进一步",
            onClick: (p, sim, h) => h.step(1)
          },
          {
            id: "reset",
            type: "button",
            label: "重播经验流",
            tone: "gold",
            onClick: (p, sim, h) => {
              if (sim) {
                sim.posFloat = 0;
                sim.singleTime = 0;
                sim.accumTime = 0;
                sim.holdTimer = 0;
              }
              h.rerender();
            }
          }
        ],
        sim: {
          init() {
            return makeBeat1State();
          },
          step(sim, dt, params, stepInfo) {
            if (!sim) return;
            const focus = (stepInfo && stepInfo.stepFocus) || "free";

            if (focus === "single") {
              sim.singleTime = Math.min(7.0, sim.singleTime + dt);
              sim.posFloat = Math.min(0.95, sim.singleTime / 5.4);
              return;
            }
            if (focus === "accum") {
              sim.accumTime += dt;
              // Calm ~1.35s per step across k = 0..4
              sim.posFloat = Math.min(4.0, sim.accumTime * 0.68);
              return;
            }
            if (focus === "sweep") {
              sim.sweepTime = Math.min(7.5, sim.sweepTime + dt);
              sim.posFloat = 4.0;
              if (sim.autoSweep) {
                const u = Math.min(1, sim.sweepTime / 5.8);
                const ease = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
                const gVal = Math.round((0.45 + ease * 0.47) * 100) / 100;
                params.gamma = gVal;
                syncDockSlider(0, gVal, gVal.toFixed(2));
              }
              return;
            }
            // Free exploration: calm continuous glide (~1.7s per step + 1.5s hold at k=4)
            if (sim.posFloat < 4.0) {
              sim.posFloat = Math.min(4.0, sim.posFloat + dt * 0.56);
            } else {
              sim.holdTimer += dt;
              if (sim.holdTimer >= 1.55) {
                sim.posFloat = 0;
                sim.holdTimer = 0;
              }
            }
          },
          stepOnce(sim) {
            if (!sim) return;
            sim.holdTimer = 0;
            const cur = Math.floor(sim.posFloat + 0.05);
            sim.posFloat = cur >= 4 ? 0 : cur + 1;
          },
          onParamChange(sim, id) {
            if (!sim) return;
            if (id === "gamma") {
              sim.autoSweep = false;
              sim.userEditedGamma = true;
            }
          }
        },
        render(g, progress, params, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const sim = ctx.sim || makeBeat1State();
          const hKey = ctx.hoverKey || null;
          const stepFocus = ctx.isThumbnail ? "free" : (ctx.stepFocus || "free");
          const gamma = params.gamma;
          const rDelay = params.rDelay;
          const isDelayed = params.strategy === "delayed";

          const isSingle = stepFocus === "single";
          const isAccum = stepFocus === "accum";
          const isSweep = stepFocus === "sweep";
          const isFree = stepFocus === "free";

          const rewImm = b1Rewards("immediate", rDelay);
          const rewDel = b1Rewards("delayed", rDelay);
          const curStepIdx = isSingle ? 0 : Math.min(4, Math.floor(sim.posFloat + 0.02));
          const partImm = b1PartialReturn(rewImm, gamma, curStepIdx);
          const partDel = b1PartialReturn(rewDel, gamma, curStepIdx);
          const fullImm = 1.0;
          const fullDel = Math.pow(gamma, 4) * rDelay;
          const gammaStar = Math.pow(1 / rDelay, 0.25);
          const delayWins = fullDel > fullImm + 1e-6;

          /* ---------- LEFT STAGE (x: 56..834): Open Continuous Experience Stream ---------- */
          S.richText(g, {
            x: 56, y: 154, w: 510, h: 32,
            text: "连续经验流交互轨道（点击轨道切换方案）",
            fontSize: 18, weight: 800, color: P.navy
          });
          mathPill(g, S, {
            x: 826, y: 170, anchor: "end", w: 236, h: 26,
            text: isSingle
              ? "聚焦单步：$O_t \\to A_t \\to (R_{t+1}, O_{t+1})$"
              : `当前推进至步数 $k = ${curStepIdx}$`,
            color: P.brand, bg: P.pale, fontSize: 12.6
          });

          const stepXs = [152, 304, 456, 608, 760];
          const laneImmY = 304;
          const laneDelY = 486;

          // Subtle time-axis guide lines
          stepXs.forEach((sx, k) => {
            const stepOp = isSingle && k > 1 ? 0.22 : 1;
            g.appendChild(S.el("line", {
              x1: sx, y1: 214, x2: sx, y2: 598,
              stroke: k === curStepIdx ? P.brandLight : "#E2E8F0",
              "stroke-width": k === curStepIdx ? 1.8 : 1.1,
              "stroke-dasharray": k === curStepIdx ? "5 4" : "3 5",
              opacity: stepOp
            }));
            // Milestone tick label at bottom of timeline
            S.mathLabel(g, {
              x: sx, y: 616, w: 86, h: 26,
              tex: `k=${k}`, size: 13.5,
              color: k === curStepIdx ? P.brand : P.slate, opacity: stepOp
            });
            const gk = Math.pow(gamma, k);
            const gHot = hKey === "gamma" || (isAccum && k === curStepIdx);
            S.mathLabel(g, {
              x: sx, y: 642, w: 122, h: 24,
              tex: `\\gamma^${k}=${gk.toFixed(2)}`, size: 12.2,
              color: gHot ? P.red : P.muted, opacity: stepOp
            });
          });

          // Horizontal time axis spine
          g.appendChild(S.el("line", {
            x1: 96, y1: 598, x2: 812, y2: 598,
            stroke: P.slate, "stroke-width": 1.4, "marker-end": "url(#arr-ink)"
          }));
          S.richText(g, {
            x: 56, y: 586, w: 60, h: 24,
            text: "时刻", fontSize: 12.5, weight: 700, color: P.muted
          });

          // Step 1 spotlight enclosure on k=0 -> k=1 single-step triplet
          if (isSingle) {
            const st = sim.singleTime;
            const pulseOp = 0.72 + 0.18 * Math.sin(st * 1.8);
            g.appendChild(S.el("rect", {
              x: 102, y: 218, width: 254, height: 356, rx: 16,
              fill: P.pale, "fill-opacity": 0.42,
              stroke: P.brand, "stroke-width": 2, "stroke-dasharray": "7 5",
              opacity: pulseOp
            }));
            mathPill(g, S, {
              x: 229, y: 232, anchor: "middle", w: 204, h: 26,
              text: "单步因果闭环（控制权边界）",
              color: P.brand, bg: P.white, fontSize: 12.2
            });
          }

          // Helper to draw each open stream lane
          const drawLane = ({ laneY, isImm, active, rewards }) => {
            const laneCol = isImm ? P.gold : P.teal;
            const laneBg = isImm ? P.goldPale : P.tealPale;
            const laneOp = isSweep ? 1 : (active ? 1 : 0.42);
            const laneG = S.el("g", { opacity: laneOp });

            // Clickable soft lane ribbon
            laneG.appendChild(S.el("rect", {
              x: 72, y: laneY - 56, width: 748, height: 112, rx: 14,
              fill: active || isSweep ? laneBg : "#F8FAFC",
              "fill-opacity": active || isSweep ? 0.48 : 0.72,
              stroke: active || isSweep ? laneCol : "#E2E8F0",
              "stroke-opacity": active || isSweep ? 0.42 : 0.9,
              "stroke-width": active ? 1.8 : 1.1
            }));

            // Lane title badge top-left
            S.richText(laneG, {
              x: 86, y: laneY - 50, w: 300, h: 24,
              text: isImm
                ? "方案 A · 即时小奖（$R_{t+1}=+1$）"
                : `方案 B · 延迟大奖（$R_{t+5}=+${rDelay.toFixed(1)}$）`,
              fontSize: 13.5, weight: 800, color: laneCol
            });

            // Stream track path
            laneG.appendChild(S.el("line", {
              x1: stepXs[0], y1: laneY + 8, x2: stepXs[4], y2: laneY + 8,
              stroke: laneCol, "stroke-width": active || isSweep ? 3.2 : 2.0,
              "stroke-opacity": 0.32, "stroke-linecap": "round"
            }));

            // Progress wake along track
            const fracX = stepXs[0] + (stepXs[4] - stepXs[0]) * S.clamp(sim.posFloat / 4, 0, 1);
            if (active || isSweep) {
              laneG.appendChild(S.el("line", {
                x1: stepXs[0], y1: laneY + 8, x2: fracX, y2: laneY + 8,
                stroke: laneCol, "stroke-width": 4.2, "stroke-linecap": "round",
                opacity: 0.85
              }));
            }

            // Milestone nodes & reward bursts
            stepXs.forEach((sx, k) => {
              const nodeOp = isSingle && k > 1 ? 0.25 : 1;
              const reached = sim.posFloat >= k - 0.05;
              const rVal = rewards[k];
              const hasRew = rVal > 0;
              const rewHot = hKey === "rew" || (hasRew && reached && (active || isSweep));

              if (hasRew && reached) {
                laneG.appendChild(S.el("circle", {
                  cx: sx, cy: laneY + 8, r: rewHot ? 32 : 24,
                  fill: isImm ? "url(#glow-gold)" : "url(#glow-teal)", opacity: nodeOp
                }));
              }
              laneG.appendChild(S.el("circle", {
                cx: sx, cy: laneY + 8,
                r: hasRew ? 12 : 7,
                fill: reached ? (hasRew ? laneCol : P.white) : "#F1F5F9",
                stroke: laneCol,
                "stroke-width": hasRew ? 2.6 : 1.8,
                opacity: nodeOp
              }));

              // Reward tag directly above/below milestone
              const rewTex = hasRew ? `+${rVal.toFixed(rVal % 1 === 0 ? 0 : 1)}` : "0";
              S.mathLabel(laneG, {
                x: sx, y: laneY + 34, w: 86, h: 24,
                tex: `R_{t+${k + 1}}=${rewTex}`,
                size: hasRew ? 12.8 : 11.4,
                color: hasRew ? laneCol : P.subtle,
                opacity: nodeOp * (reached ? 1 : 0.6)
              });
            });

            // Living agent sphere + organic curved triplet arc O_t -> A_t -> (O_{t+1}, R_{t+1})
            if (active || isSweep) {
              const ax = stepXs[0] + (stepXs[4] - stepXs[0]) * S.clamp(sim.posFloat / 4, 0, 1);
              const ay = laneY + 8;

              // Draw active triplet arc on the active lane
              if (active && curStepIdx < 4) {
                const x0 = stepXs[curStepIdx];
                const x1 = stepXs[curStepIdx + 1];
                const arcProgress = isSingle
                  ? S.clamp((sim.singleTime - 1.2) / 3.4, 0.08, 1)
                  : S.clamp(sim.posFloat - curStepIdx, 0.15, 1);
                const qx = (x0 + x1) / 2;
                const qy = laneY - 38;
                laneG.appendChild(S.el("path", {
                  d: `M ${x0} ${ay - 8} Q ${qx} ${qy} ${S.lerp(x0, x1, arcProgress).toFixed(1)} ${S.lerp(ay - 8, ay - 8, arcProgress).toFixed(1)}`,
                  fill: "none", stroke: P.brand, "stroke-width": 2.4,
                  "stroke-dasharray": "6 4",
                  "marker-end": arcProgress > 0.35 ? "url(#arr-brand)" : undefined
                }));
                S.mathLabel(laneG, {
                  x: qx, y: laneY - 32, w: 96, h: 24,
                  tex: `A_{t+${curStepIdx}}`, size: 13.5, color: P.brand
                });
                if (isSingle) {
                  S.mathLabel(laneG, {
                    x: x0 - 24, y: ay - 22, w: 66, h: 24,
                    tex: "O_t", size: 13.5, color: P.teal
                  });
                  if (sim.singleTime > 3.6) {
                    const arrOp = S.clamp((sim.singleTime - 3.6) / 1.0, 0, 1);
                    S.mathLabel(laneG, {
                      x: x1 + 26, y: ay - 22, w: 96, h: 24,
                      tex: "O_{t+1}", size: 13.5, color: P.teal, opacity: arrOp
                    });
                  }
                }
              }

              // Agent luminous orb
              laneG.appendChild(S.el("circle", {
                cx: ax, cy: ay, r: 22,
                fill: isImm ? "url(#glow-gold)" : "url(#glow-teal)", "pointer-events": "none"
              }));
              laneG.appendChild(S.el("circle", {
                cx: ax, cy: ay, r: 12.5,
                fill: laneCol, stroke: P.white, "stroke-width": 3,
                filter: "url(#rlm-shadow)", "pointer-events": "none"
              }));
              laneG.appendChild(S.el("circle", {
                cx: ax, cy: ay, r: 3.6, fill: P.white, "pointer-events": "none"
              }));
            }

            // Click lane to switch active strategy
            S.clickable(laneG, () => {
              params.strategy = isImm ? "immediate" : "delayed";
              syncDockToggle(0, isImm ? 1 : 0);
              if (ctx.rerender) ctx.rerender();
            });

            g.appendChild(laneG);
          };

          drawLane({ laneY: laneImmY, isImm: true, active: !isDelayed, rewards: rewImm });
          drawLane({ laneY: laneDelY, isImm: false, active: isDelayed, rewards: rewDel });

          // Bottom-left concise live readout bar (y: 676..752)
          g.appendChild(S.el("rect", {
            x: 56, y: 678, width: 774, height: 74, rx: 11,
            fill: "#F8FAFC", stroke: "#E2E8F0", "stroke-width": 1.2
          }));
          const activeRewArr = isDelayed ? rewDel : rewImm;
          const stepRew = activeRewArr[curStepIdx];
          const stepContrib = Math.pow(gamma, curStepIdx) * stepRew;
          S.richText(g, {
            x: 74, y: 686, w: 740, h: 28,
            text: isSingle
              ? "因果脚标对齐：$O_{t+1}$ 与 $R_{t+1}$ 共用脚标 $t+1$，强调它们是动作 $A_t$ 的环境后果"
              : `当前时刻 $k=${curStepIdx}$：收到 $R_{t+${curStepIdx + 1}}=${stepRew.toFixed(1)}$，本步折现贡献 $\\gamma^${curStepIdx} R_{t+${curStepIdx + 1}} = ${stepContrib.toFixed(3)}$`,
            fontSize: 13.8, weight: 700, color: P.navy
          });
          S.richText(g, {
            x: 74, y: 718, w: 740, h: 26,
            text: isSweep
              ? `临界折扣率 $\\gamma^\\star = ${rDelay.toFixed(1)}^{-1/4} \\approx ${gammaStar.toFixed(3)}$：当前 $\\gamma = ${gamma.toFixed(2)}$，${delayWins ? "延迟大奖胜出" : "即时小奖胜出"}`
              : "控制权判据：电机执行器、环境演化与奖励计算模块均属环境，智能体仅直接控制策略 $\\pi$",
            fontSize: 13, weight: 600, color: isSweep ? (delayWins ? P.teal : P.gold) : P.muted
          });

          /* ---------- VERTICAL DIVIDER ---------- */
          g.appendChild(S.el("line", {
            x1: 850, y1: 158, x2: 850, y2: 756, stroke: P.rule, "stroke-width": 1.2
          }));

          /* ---------- RIGHT STAGE (x: 874..1548): Return Bars + Gamma Crossover Curve ---------- */
          const rx = 874, rw = 674;
          const rightTopOp = isSingle ? 0.28 : 1;
          const rightBotOp = isSingle ? 0.20 : (isAccum ? 0.42 : 1);

          // --- Top Right: Live Discounted Return Comparison Bars ---
          const topG = S.el("g", { opacity: rightTopOp });
          S.richText(topG, {
            x: rx, y: 154, w: 430, h: 32,
            text: "累计折扣回报 $G_t = \\sum_{k=0}^{4} \\gamma^k R_{t+k+1}$",
            fontSize: 17.5, weight: 800, color: P.navy
          });
          mathPill(topG, S, {
            x: rx + rw, y: 170, anchor: "end", w: 196, h: 28,
            text: delayWins ? "当前胜出：延迟大奖" : "当前胜出：即时小奖",
            color: delayWins ? P.teal : P.gold,
            bg: delayWins ? P.tealPale : P.goldPale,
            fontSize: 12.8
          });

          const barMax = Math.max(3.2, rDelay * 0.92);
          const barX = rx + 118, barW = 412;
          const shownImm = isAccum ? partImm : fullImm;
          const shownDel = isAccum ? partDel : fullDel;

          const drawReturnRow = ({ rowY, titleTex, val, fullVal, color, bg, isWinner }) => {
            const hot = hKey === "gt" || isWinner;
            topG.appendChild(S.el("rect", {
              x: rx, y: rowY - 10, width: rw, height: 64, rx: 11,
              fill: isWinner ? bg : "#FAFBFD",
              stroke: isWinner ? color : "#E2E8F0",
              "stroke-opacity": hot ? 0.8 : 0.7,
              "stroke-width": isWinner ? 2.0 : 1.1
            }));
            S.richText(topG, {
              x: rx + 12, y: rowY + 8, w: 102, h: 28,
              text: titleTex, fontSize: 13.5, weight: 800, color
            });
            // Track background
            topG.appendChild(S.el("rect", {
              x: barX, y: rowY + 9, width: barW, height: 26, rx: 7, fill: "#E2E8F0"
            }));
            // Ghost outline of full horizon return during Step 2 accumulation
            const ghostW = barW * S.clamp(fullVal / barMax, 0, 1);
            if (isAccum && fullVal > val + 0.01) {
              topG.appendChild(S.el("rect", {
                x: barX, y: rowY + 9, width: Math.max(4, ghostW), height: 26, rx: 7,
                fill: color, "fill-opacity": 0.16, stroke: color, "stroke-dasharray": "4 3", "stroke-width": 1.2
              }));
            }
            // Active filled return bar
            const fillW = barW * S.clamp(val / barMax, 0, 1);
            if (fillW > 1) {
              topG.appendChild(S.el("rect", {
                x: barX, y: rowY + 9, width: Math.max(5, fillW), height: 26, rx: 7,
                fill: color
              }));
            }
            S.tex(topG, {
              x: barX + barW + 10, y: rowY + 4, w: 126, h: 36,
              tex: val.toFixed(3), fontSize: 18, color, align: "right"
            });
          };

          drawReturnRow({
            rowY: 206, titleTex: "即时 $G_t^{\\mathrm{imm}}$",
            val: shownImm, fullVal: fullImm, color: P.gold, bg: P.goldPale, isWinner: !delayWins
          });
          drawReturnRow({
            rowY: 284, titleTex: "延迟 $G_t^{\\mathrm{del}}$",
            val: shownDel, fullVal: fullDel, color: P.teal, bg: P.tealPale, isWinner: delayWins
          });

          // Compact 5-pillar discount weight strip gamma^0 .. gamma^4 (y: 360..436)
          S.richText(topG, {
            x: rx, y: 356, w: 420, h: 24,
            text: `折扣权重指数衰减 $\\gamma^k$（当前 $\\gamma = ${gamma.toFixed(2)}$）`,
            fontSize: 13.2, weight: 700, color: P.slate
          });
          for (let k = 0; k < B1_HORIZON; k++) {
            const px = rx + k * 136;
            const pw = 122;
            const gk = Math.pow(gamma, k);
            const maxH = 34;
            const bh = Math.max(4, maxH * gk);
            const activeK = k === curStepIdx;
            topG.appendChild(S.el("rect", {
              x: px, y: 386, width: pw, height: 52, rx: 8,
              fill: activeK || hKey === "gamma" ? P.pale : "#F8FAFC",
              stroke: activeK ? P.brand : "#E2E8F0", "stroke-width": activeK ? 1.8 : 1
            }));
            topG.appendChild(S.el("rect", {
              x: px + 10, y: 386 + 44 - bh, width: 22, height: bh, rx: 4,
              fill: k === 4 ? P.teal : (k === 0 ? P.gold : P.brandLight)
            }));
            S.tex(topG, {
              x: px + 36, y: 390, w: 80, h: 22,
              tex: `\\gamma^${k}`, fontSize: 12.5, color: P.slate, align: "left"
            });
            S.tex(topG, {
              x: px + 36, y: 412, w: 80, h: 22,
              tex: gk.toFixed(2), fontSize: 13, color: P.navy, align: "left"
            });
          }
          g.appendChild(topG);

          // --- Bottom Right (y: 460..752): Crossover Curve G_t(gamma) vs gamma ---
          const botG = S.el("g", { opacity: rightBotOp });
          S.richText(botG, {
            x: rx, y: 458, w: 410, h: 28,
            text: "回报随折扣率 $\\gamma$ 变化与决策翻转阈值",
            fontSize: 16.5, weight: 800, color: P.navy
          });
          mathPill(botG, S, {
            x: rx + rw, y: 472, anchor: "end", w: 230, h: 26,
            text: `阈值 $\\gamma^\\star = R_{\\mathrm{delay}}^{-1/4} \\approx ${gammaStar.toFixed(3)}$`,
            color: P.red, bg: P.redPale, fontSize: 12.5
          });

          const cx0 = rx + 52, cy0 = 504, cw = rw - 70, ch = 196;
          const gMin = 0.35, gMax = 1.00;
          const yMaxPlot = Math.max(3.2, rDelay * 1.05);
          const gsx = gv => cx0 + ((S.clamp(gv, gMin, gMax) - gMin) / (gMax - gMin)) * cw;
          const gsy = val => cy0 + ch - (S.clamp(val, 0, yMaxPlot) / yMaxPlot) * ch;

          // Shaded regime regions left/right of gammaStar
          const xCross = gsx(gammaStar);
          botG.appendChild(S.el("rect", {
            x: cx0, y: cy0, width: Math.max(0, xCross - cx0), height: ch,
            fill: P.goldLight, "fill-opacity": 0.08
          }));
          botG.appendChild(S.el("rect", {
            x: xCross, y: cy0, width: Math.max(0, cx0 + cw - xCross), height: ch,
            fill: P.tealLight, "fill-opacity": 0.08
          }));

          // Grid & axes
          for (let i = 0; i <= 4; i++) {
            const v = (i / 4) * yMaxPlot;
            const yy = gsy(v);
            botG.appendChild(S.el("line", { x1: cx0, y1: yy, x2: cx0 + cw, y2: yy, stroke: "#F1F5F9", "stroke-width": 1 }));
            botG.appendChild(S.el("text", {
              x: cx0 - 8, y: yy + 4, fill: P.subtle, "font-size": 11.8, "text-anchor": "end"
            }, v.toFixed(1)));
          }
          [0.4, 0.55, 0.7, 0.85, 1.0].forEach(gv => {
            const xx = gsx(gv);
            botG.appendChild(S.el("line", { x1: xx, y1: cy0 + ch, x2: xx, y2: cy0 + ch + 5, stroke: P.slate, "stroke-width": 1.2 }));
            botG.appendChild(S.el("text", {
              x: xx, y: cy0 + ch + 18, fill: P.subtle, "font-size": 11.8, "text-anchor": "middle"
            }, gv.toFixed(2)));
          });
          botG.appendChild(S.el("line", { x1: cx0, y1: cy0, x2: cx0, y2: cy0 + ch, stroke: P.slate, "stroke-width": 1.5 }));
          botG.appendChild(S.el("line", { x1: cx0, y1: cy0 + ch, x2: cx0 + cw, y2: cy0 + ch, stroke: P.slate, "stroke-width": 1.5 }));
          S.mathLabel(botG, { x: cx0 - 6, y: cy0 - 12, w: 66, h: 24, tex: "G_t", size: 13.5, color: P.muted, anchor: "end" });
          S.richText(botG, {
            x: cx0 + cw / 2 - 90, y: cy0 + ch + 22, w: 180, h: 24,
            text: "折扣率 $\\gamma$", fontSize: 13, weight: 600, color: P.muted, align: "center"
          });

          // Horizontal gold line: G_imm = 1
          const yImmLine = gsy(1.0);
          botG.appendChild(S.el("line", {
            x1: cx0, y1: yImmLine, x2: cx0 + cw, y2: yImmLine,
            stroke: P.gold, "stroke-width": 2.6, "stroke-dasharray": "7 4"
          }));
          S.richText(botG, {
            x: cx0 + 8, y: Math.max(cy0 + 4, yImmLine - 24), w: 170, h: 22,
            text: "即时：$G_t^{\\mathrm{imm}} = 1$", fontSize: 12.2, weight: 700, color: P.gold
          });

          // Teal curve: G_del(gamma) = gamma^4 * R_delay
          const delCurve = [];
          for (let i = 0; i <= 70; i++) {
            const gv = gMin + (i / 70) * (gMax - gMin);
            delCurve.push([gsx(gv), gsy(Math.pow(gv, 4) * rDelay)]);
          }
          botG.appendChild(S.el("path", {
            d: delCurve.map((pt, i) => `${i === 0 ? "M" : "L"} ${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`).join(" "),
            fill: "none", stroke: P.teal, "stroke-width": 3.2, "stroke-linecap": "round"
          }));
          S.richText(botG, {
            x: cx0 + cw - 208, y: cy0 + 8, w: 202, h: 24,
            text: "延迟：$G_t^{\\mathrm{del}} = \\gamma^4 R_{\\mathrm{delay}}$",
            fontSize: 12.4, weight: 700, color: P.teal, align: "right"
          });

          // Crossover marker at gammaStar
          const crossHot = hKey === "cross" || isSweep;
          botG.appendChild(S.el("line", {
            x1: xCross, y1: cy0, x2: xCross, y2: cy0 + ch,
            stroke: P.red, "stroke-width": crossHot ? 2.6 : 1.8, "stroke-dasharray": "5 4"
          }));
          botG.appendChild(S.el("circle", {
            cx: xCross, cy: yImmLine, r: 6.5, fill: P.red, stroke: P.white, "stroke-width": 2
          }));
          S.mathLabel(botG, {
            x: S.clamp(xCross, cx0 + 70, cx0 + cw - 70), y: cy0 + ch - 16, w: 128, h: 24,
            tex: `\\gamma^\\star=${gammaStar.toFixed(3)}`,
            size: 12.5, color: P.red, bg: P.redPale, border: P.red
          });

          // Live current gamma vertical needle & dots
          const xCurG = gsx(gamma);
          botG.appendChild(S.el("line", {
            x1: xCurG, y1: cy0, x2: xCurG, y2: cy0 + ch,
            stroke: P.brand, "stroke-width": 2.0, "stroke-dasharray": "3 3"
          }));
          botG.appendChild(S.el("circle", {
            cx: xCurG, cy: yImmLine, r: 5.8, fill: P.gold, stroke: P.white, "stroke-width": 2
          }));
          botG.appendChild(S.el("circle", {
            cx: xCurG, cy: gsy(fullDel), r: 6.4, fill: P.teal, stroke: P.white, "stroke-width": 2
          }));
          g.appendChild(botG);

          /* ---------- BOTTOM LINKED EQUATION STRIP (KaTeX) ---------- */
          S.linkedEq(g, {
            x: 56, y: 774, w: 1492, h: 60, fontSize: 16.5, ctx,
            tokens: [
              { text: "折扣回报：", w: 102 },
              { tex: "G_t", key: "gt", color: P.brand, bg: P.pale, w: 54 },
              { tex: "=", w: 30 },
              { tex: "\\sum_{k=0}^{T-1}", w: 72 },
              { tex: "\\gamma^k", key: "gamma", color: P.red, bg: P.redPale, w: 62 },
              { tex: "R_{t+k+1}", key: "rew", color: P.gold, bg: P.goldPale, w: 94 },
              { tex: "\\quad\\Longrightarrow\\quad", w: 76 },
              { text: "翻转条件：", w: 102 },
              { tex: "\\gamma^4 R_{\\mathrm{delay}} > 1", key: "cross", color: P.teal, bg: P.tealPale, w: 176 },
              { tex: "\\iff", w: 46 },
              { tex: `\\gamma > \\gamma^\\star \\approx ${gammaStar.toFixed(3)}`, key: "cross", color: P.teal, bg: P.tealPale, w: 204 }
            ]
          });
        }
      },

      /* ====================================================================
         Beat 2 (算法): 封闭小世界与开放大世界的容量缺口与状态折叠 (01T01)
         ==================================================================== */
      {
        tag: "算法",
        title: "封闭小世界与开放大世界的容量缺口与状态折叠",
        shortTitle: "容量缺口与状态折叠",
        core: "当 $|\\mathcal{S}_{\\mathrm{env}}| \\gg |\\mathcal{Z}|$ 时状态必然多对一折叠；唯有同纤维存在异优动作冲突，才诱发贝叶斯不可约损失 $\\min\\{p g_1, (1-p) g_2\\} > 0$",
        caption: "依次观察封闭小世界的一一映射、大世界的多对一状态折叠与同纤维动作冲突碰撞，验证 01T01 不可约控制损失下界以及共享最优动作的零损失反例。",
        steps: [
          {
            short: "封闭小世界的一一映射",
            focus: "small",
            duration: 7.0,
            caption: "封闭小世界情形 $|\\mathcal{Z}| = |\\mathcal{S}_{\\mathrm{env}}| = 12$：每个环境状态 $s_i$ 独享一个主体状态槽 $z_i$，一一映射保留全部最优动作信息，贝叶斯不可约控制损失严格为 $0$。",
            onEnter(sim, params) {
              sim.autoFold = false;
              sim.autoSweepP = false;
              params.zCap = 12;
              params.grouping = "conflict";
              syncDockSlider(0, 12, "12");
              syncDockToggle(0, 0);
            }
          },
          {
            short: "大世界中的多对一状态折叠",
            focus: "fold",
            duration: 7.5,
            caption: "进入开放大世界：主体表征容量 $|\\mathcal{Z}|$ 由 $12$ 收缩至 $4$，多条状态纤维被迫汇入同一主观状态格 $z \\in \\mathcal{Z}$，压缩比 $|\\mathcal{S}_{\\mathrm{env}}|/|\\mathcal{Z}|$ 升至 $3\\times$。",
            onEnter(sim, params) {
              sim.foldTimer = 0;
              sim.autoFold = !sim.userTouched;
              sim.autoSweepP = false;
              if (sim.autoFold) {
                params.zCap = 12;
                params.grouping = "conflict";
                syncDockSlider(0, 12, "12");
                syncDockToggle(0, 0);
              }
            }
          },
          {
            short: "冲突折叠与不可约误差下界",
            focus: "conflict",
            duration: 7.5,
            caption: "当最优动作为左（$g_1=1.0$）与右（$g_2=0.8$）的状态以条件比例 $(p, 1-p)$ 折叠进同一格 $z$ 时，反向动作箭头在 $z$ 内正面碰撞，任意策略 $\\pi \\in \\Pi_{\\mathcal{Z}}$ 必受不可约损失 $\\min\\{p g_1, (1-p) g_2\\}$。",
            onEnter(sim, params) {
              sim.autoFold = false;
              sim.sweepTimer = 0;
              sim.autoSweepP = !sim.userTouched;
              params.zCap = 4;
              params.grouping = "conflict";
              syncDockSlider(0, 4, "4");
              syncDockToggle(0, 0);
              if (sim.autoSweepP) {
                params.pMix = 0.15;
                syncDockSlider(1, 0.15, "0.15");
              }
            }
          },
          {
            short: "自由调节容量与冲突比例",
            focus: "free",
            duration: 7.0,
            caption: "自由探索：拖动容量 $|\\mathcal{Z}|$ 与冲突比例 $p$，或直接点击右侧主体状态网格切换“按表象折叠（冲突）”与“按最优动作对齐（零损失）”，直观检验 01T01 的非退化冲突条件。",
            onEnter(sim, params) {
              sim.autoFold = false;
              sim.autoSweepP = false;
              if (!sim.userTouched) {
                params.pMix = 0.45;
                syncDockSlider(1, 0.45, "0.45");
              }
            }
          }
        ],
        controls: [
          {
            id: "zCap",
            type: "slider",
            label: "表征容量 $|\\mathcal{Z}|$",
            min: 2, max: 12, step: 1, default: 4,
            format: v => String(v)
          },
          {
            id: "pMix",
            type: "slider",
            label: "冲突比例 $p$",
            min: 0.05, max: 0.95, step: 0.05, default: 0.45,
            format: v => v.toFixed(2)
          },
          {
            id: "grouping",
            type: "toggle",
            label: "状态折叠方式",
            options: [
              { value: "conflict", label: "按表象折叠（冲突）" },
              { value: "aligned", label: "按最优动作对齐（零损失）" }
            ],
            default: "conflict"
          },
          {
            id: "btnSmall",
            type: "button",
            label: "封闭小世界 ($|\\mathcal{Z}|=12$)",
            onClick: (p, sim, h) => {
              if (sim) { sim.userTouched = true; sim.autoFold = false; sim.autoSweepP = false; }
              p.zCap = 12;
              syncDockSlider(0, 12, "12");
              h.rerender();
            }
          },
          {
            id: "btnBig",
            type: "button",
            label: "开放大世界 ($|\\mathcal{Z}|=4$)",
            tone: "teal",
            onClick: (p, sim, h) => {
              if (sim) { sim.userTouched = true; sim.autoFold = false; sim.autoSweepP = false; }
              p.zCap = 4;
              p.grouping = "conflict";
              syncDockSlider(0, 4, "4");
              syncDockToggle(0, 0);
              h.rerender();
            }
          }
        ],
        sim: {
          init() {
            return makeBeat2State();
          },
          step(sim, dt, params, stepInfo) {
            if (!sim) return;
            const focus = (stepInfo && stepInfo.stepFocus) || "free";
            sim.phase = (sim.phase + dt * 0.22) % 1;

            if (focus === "fold" && sim.autoFold) {
              sim.foldTimer += dt;
              let nextCap = 12;
              if (sim.foldTimer > 4.6) nextCap = 4;
              else if (sim.foldTimer > 3.1) nextCap = 6;
              else if (sim.foldTimer > 1.6) nextCap = 8;
              if (params.zCap !== nextCap) {
                params.zCap = nextCap;
                syncDockSlider(0, nextCap, String(nextCap));
              }
            } else if (focus === "conflict" && sim.autoSweepP) {
              sim.sweepTimer = Math.min(7.5, sim.sweepTimer + dt);
              // Smoothly ride p from 0.15 -> 0.85 -> 0.45 across the tent peak p* = 0.444
              let pVal;
              if (sim.sweepTimer < 4.2) {
                const u = sim.sweepTimer / 4.2;
                const e = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
                pVal = 0.15 + e * 0.70;
              } else {
                const u = Math.min(1, (sim.sweepTimer - 4.2) / 2.3);
                const e = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
                pVal = 0.85 - e * 0.40;
              }
              const qVal = Math.round(pVal * 20) / 20;
              if (Math.abs(params.pMix - qVal) > 1e-6) {
                params.pMix = qVal;
                syncDockSlider(1, qVal, qVal.toFixed(2));
              }
            }
          },
          onParamChange(sim) {
            if (!sim) return;
            sim.userTouched = true;
            sim.autoFold = false;
            sim.autoSweepP = false;
          }
        },
        render(g, progress, params, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const sim = ctx.sim || makeBeat2State();
          const hKey = ctx.hoverKey || null;
          const stepFocus = ctx.isThumbnail ? "free" : (ctx.stepFocus || "free");
          const zCap = params.zCap;
          const pMix = params.pMix;
          const grouping = params.grouping;

          const isSmall = stepFocus === "small";
          const isFold = stepFocus === "fold";
          const isConflictStep = stepFocus === "conflict";

          const map = buildBeat2Mapping(zCap, pMix, grouping);
          const peakP = B2_G2 / (B2_G1 + B2_G2); // 0.8 / 1.8 = 0.4444
          const peakLoss = (B2_G1 * B2_G2) / (B2_G1 + B2_G2);

          /* ---------- LEFT STAGE (x: 56..836): Interactive 2D State-Folding Map ---------- */
          S.richText(g, {
            x: 56, y: 154, w: 500, h: 32,
            text: "状态空间映射 $\\varphi: \\mathcal{S}_{\\mathrm{env}} \\to \\mathcal{Z}$",
            fontSize: 18, weight: 800, color: P.navy
          });

          const toggleModePill = mathPill(g, S, {
            x: 828, y: 170, anchor: "end", w: 264, h: 28,
            text: grouping === "conflict"
              ? "表象折叠（点击切同优对齐）"
              : "同优对齐（点击切表象折叠）",
            color: grouping === "conflict" ? P.red : P.green,
            bg: grouping === "conflict" ? P.redPale : P.greenPale,
            fontSize: 12.4
          });
          S.clickable(toggleModePill, () => {
            sim.userTouched = true;
            sim.autoFold = false;
            sim.autoSweepP = false;
            params.grouping = params.grouping === "conflict" ? "aligned" : "conflict";
            syncDockToggle(0, params.grouping === "conflict" ? 0 : 1);
            if (ctx.rerender) ctx.rerender();
          });

          // Column headers inside Left Stage
          S.richText(g, {
            x: 64, y: 194, w: 280, h: 26,
            text: "环境真实状态 $\\mathcal{S}_{\\mathrm{env}}$（$|\\mathcal{S}_{\\mathrm{env}}|=12$）",
            fontSize: 14, weight: 700, color: P.slate
          });
          S.richText(g, {
            x: 516, y: 194, w: 312, h: 26,
            text: `智能体有限表征 $\\mathcal{Z}$（$|\\mathcal{Z}|=${map.cap}$）`,
            fontSize: 14, weight: 700, color: P.navy
          });

          // 1. Environment state tiles (3 cols x 4 rows, x: 64..346, y: 228..648)
          const envX0 = 64, envY0 = 230, envCols = 3, envW = 86, envH = 92, envGap = 12;
          const envAnchors = [];
          map.envStates.forEach((st, idx) => {
            const r = Math.floor(idx / envCols);
            const c = idx % envCols;
            const tx = envX0 + c * (envW + envGap);
            const ty = envY0 + r * (envH + envGap);
            const isL = st.opt === "L";
            const col = isL ? P.brand : P.gold;
            const bg = isL ? P.pale : P.goldPale;
            const inFocal = map.hasConflict && st.z === map.focalCell.id;
            const tileOp = isConflictStep && !inFocal ? 0.42 : 1;

            const tg = S.el("g", { opacity: tileOp });
            tg.appendChild(S.el("rect", {
              x: tx, y: ty, width: envW, height: envH, rx: 10,
              fill: bg, stroke: col, "stroke-width": inFocal && isConflictStep ? 2.4 : 1.5
            }));
            S.mathLabel(tg, {
              x: tx + 10, y: ty + 18, w: 48, h: 22,
              tex: st.label, size: 12.8, color: P.slate, anchor: "start"
            });
            // Action direction arrow icon inside tile
            const axC = tx + envW / 2, ayC = ty + 52;
            S.arrow(tg, {
              x1: isL ? axC + 20 : axC - 20, y1: ayC,
              x2: isL ? axC - 20 : axC + 20, y2: ayC,
              color: col, width: 3.0, marker: isL ? "arr-brand" : "arr-gold"
            });
            S.richText(tg, {
              x: tx + 4, y: ty + 67, w: envW - 8, h: 22,
              text: isL ? "$a^\\star=\\text{左}$" : "$a^\\star=\\text{右}$",
              fontSize: 11.4, weight: 700, color: col, align: "center"
            });
            g.appendChild(tg);
            envAnchors.push([tx + envW, ty + envH / 2]);
          });

          // 2. Agent representation grid Z (dynamic layout adapting cleanly to |Z| in 2..12)
          const zX0 = 516, zY0 = 230, zAreaW = 312, zAreaH = 404;
          const zCols = map.cap <= 4 ? 1 : (map.cap <= 8 ? 2 : 3);
          const zRows = Math.ceil(map.cap / zCols);
          const zGap = map.cap <= 4 ? 14 : 10;
          const zCellW = (zAreaW - (zCols - 1) * zGap) / zCols;
          const zCellH = (zAreaH - (zRows - 1) * zGap) / zRows;
          const zAnchors = [];

          map.cells.forEach((cell, j) => {
            const r = Math.floor(j / zCols);
            const c = j % zCols;
            const zx = zX0 + c * (zCellW + zGap);
            const zy = zY0 + r * (zCellH + zGap);
            zAnchors.push([zx, zy + zCellH / 2, zx, zy, zCellW, zCellH]);
          });

          // 3. Smooth Bezier mapping fibers phi(s_i) -> z_j (x: 348..516)
          map.envStates.forEach((st, idx) => {
            const [x1, y1] = envAnchors[idx];
            const [x2, y2] = zAnchors[st.z];
            const isL = st.opt === "L";
            const col = isL ? P.brandLight : P.goldLight;
            const cell = map.cells[st.z];
            const isFocalEdge = map.hasConflict && st.z === map.focalCell.id;
            const edgeOp = isConflictStep
              ? (isFocalEdge ? 0.88 : 0.16)
              : (cell.conflict ? 0.72 : 0.45);
            const cx1 = x1 + (x2 - x1) * 0.42;
            const cx2 = x1 + (x2 - x1) * 0.58;
            const dPath = `M ${x1} ${y1} C ${cx1} ${y1}, ${cx2} ${y2}, ${x2} ${y2}`;
            g.appendChild(S.el("path", {
              d: dPath, fill: "none",
              stroke: cell.conflict && (hKey === "loss" || isConflictStep) ? P.redLight : col,
              "stroke-width": isFocalEdge && isConflictStep ? 2.6 : 1.7,
              opacity: edgeOp
            }));

            // Calm drifting light bead along representative fibers
            if (idx % 2 === 0 || isFocalEdge) {
              const t = (sim.phase + idx * 0.17) % 1;
              const u = 1 - t;
              const bx = u * u * u * x1 + 3 * u * u * t * cx1 + 3 * u * t * t * cx2 + t * t * t * x2;
              const by = u * u * u * y1 + 3 * u * u * t * y1 + 3 * u * t * t * y2 + t * t * t * y2;
              g.appendChild(S.el("circle", {
                cx: bx, cy: by, r: isFocalEdge ? 3.8 : 2.8,
                fill: isL ? P.brand : P.gold, opacity: edgeOp
              }));
            }
          });

          // 4. Draw Z cells on top of fiber endpoints
          map.cells.forEach((cell, j) => {
            const [, , zx, zy, cw, ch] = zAnchors[j];
            const isFocal = map.hasConflict && j === map.focalCell.id;
            const cellOp = isConflictStep && !isFocal ? 0.36 : 1;
            const pureL = !cell.conflict && cell.nL > 0;
            const pureR = !cell.conflict && cell.nR > 0;

            let fill = P.white;
            let stroke = "#CBD5E1";
            if (cell.conflict) {
              fill = P.redPale;
              stroke = P.red;
            } else if (pureL) {
              fill = P.pale;
              stroke = P.brand;
            } else if (pureR) {
              fill = P.goldPale;
              stroke = P.gold;
            }

            const cg = S.el("g", { opacity: cellOp });
            cg.appendChild(S.el("rect", {
              x: zx, y: zy, width: cw, height: ch, rx: 11,
              fill, stroke, "stroke-width": isFocal ? 2.6 : (cell.conflict ? 2.0 : 1.5)
            }));

            // Top label row inside Z cell
            S.mathLabel(cg, {
              x: zx + 10, y: zy + 17, w: 54, h: 22,
              tex: `z_{${j + 1}}`, size: cw < 120 ? 12.2 : 13.5, color: P.navy, anchor: "start"
            });
            if (cw >= 130) {
              S.richText(cg, {
                x: zx + cw - 92, y: zy + 7, w: 84, h: 20,
                text: `${cell.states.length} 态汇入`,
                fontSize: 11.4, weight: 700, color: cell.conflict ? P.red : P.muted, align: "right"
              });
            }

            // Center action arrow(s): visible head-on collision when conflicted!
            const midX = zx + cw / 2;
            const midY = zy + ch * 0.56;
            const span = Math.min(44, cw * 0.32);

            if (cell.conflict) {
              // Pulsing crimson collision halo in center
              const pulseR = 11 + 3.5 * Math.sin(sim.phase * Math.PI * 2);
              cg.appendChild(S.el("circle", {
                cx: midX, cy: midY, r: pulseR, fill: P.redLight, "fill-opacity": 0.22
              }));
              // Leftward blue arrow colliding from right toward center & rightward amber arrow from left
              S.arrow(cg, {
                x1: midX - 6, y1: midY - (ch > 72 ? 6 : 3),
                x2: midX - span - 8, y2: midY - (ch > 72 ? 6 : 3),
                color: P.brand, width: 2.8, marker: "arr-brand"
              });
              S.arrow(cg, {
                x1: midX + 6, y1: midY + (ch > 72 ? 6 : 3),
                x2: midX + span + 8, y2: midY + (ch > 72 ? 6 : 3),
                color: P.gold, width: 2.8, marker: "arr-gold"
              });
              // Crisp X collision marker at midpoint
              cg.appendChild(S.el("circle", {
                cx: midX, cy: midY, r: 8.5, fill: P.red, stroke: P.white, "stroke-width": 1.8
              }));
              cg.appendChild(S.el("path", {
                d: `M ${midX - 3.5} ${midY - 3.5} L ${midX + 3.5} ${midY + 3.5} M ${midX + 3.5} ${midY - 3.5} L ${midX - 3.5} ${midY + 3.5}`,
                stroke: P.white, "stroke-width": 1.8, "stroke-linecap": "round"
              }));
              if (ch >= 78) {
                S.richText(cg, {
                  x: zx + 6, y: zy + ch - 23, w: cw - 12, h: 20,
                  text: "异优冲突（左 vs 右）",
                  fontSize: 11.4, weight: 800, color: P.red, align: "center"
                });
              }
            } else if (pureL) {
              S.arrow(cg, {
                x1: midX + span * 0.7, y1: midY,
                x2: midX - span * 0.7, y2: midY,
                color: P.brand, width: 2.8, marker: "arr-brand"
              });
              if (ch >= 78) {
                S.richText(cg, {
                  x: zx + 6, y: zy + ch - 23, w: cw - 12, h: 20,
                  text: "无冲突 · 统一向左",
                  fontSize: 11.4, weight: 700, color: P.brand, align: "center"
                });
              }
            } else if (pureR) {
              S.arrow(cg, {
                x1: midX - span * 0.7, y1: midY,
                x2: midX + span * 0.7, y2: midY,
                color: P.gold, width: 2.8, marker: "arr-gold"
              });
              if (ch >= 78) {
                S.richText(cg, {
                  x: zx + 6, y: zy + ch - 23, w: cw - 12, h: 20,
                  text: "无冲突 · 统一向右",
                  fontSize: 11.4, weight: 700, color: P.gold, align: "center"
                });
              }
            }

            // Clicking any Z cell toggles conflict vs aligned grouping
            S.clickable(cg, () => {
              sim.userTouched = true;
              sim.autoFold = false;
              sim.autoSweepP = false;
              params.grouping = params.grouping === "conflict" ? "aligned" : "conflict";
              syncDockToggle(0, params.grouping === "conflict" ? 0 : 1);
              if (ctx.rerender) ctx.rerender();
            });
            g.appendChild(cg);
          });

          // Bottom-left regime status bar (y: 668..752)
          g.appendChild(S.el("rect", {
            x: 56, y: 668, width: 774, height: 84, rx: 11,
            fill: map.hasConflict ? P.redPale : (map.cap < 12 ? P.greenPale : P.pale),
            stroke: map.hasConflict ? P.red : (map.cap < 12 ? P.green : P.brand),
            "stroke-opacity": 0.40, "stroke-width": 1.3
          }));
          const regimeHead = map.cap >= 12
            ? "封闭小世界（$|\\mathcal{Z}| = |\\mathcal{S}_{\\mathrm{env}}| = 12$）：一一映射，控制信息零损失"
            : map.hasConflict
              ? `开放大世界冲突折叠（压缩比 ${(12 / map.cap).toFixed(1)}×）：${map.conflictedCells} / ${map.cap} 个主体格发生异优动作碰撞`
              : `同优动作零损失压缩（压缩比 ${(12 / map.cap).toFixed(1)}×）：仅 $|\\mathcal{Z}| < |\\mathcal{S}_{\\mathrm{env}}|$ 并不必然造成控制损失`;
          S.richText(g, {
            x: 74, y: 678, w: 740, h: 28,
            text: regimeHead, fontSize: 14, weight: 800,
            color: map.hasConflict ? P.red : (map.cap < 12 ? P.green : P.brand)
          });
          S.richText(g, {
            x: 74, y: 712, w: 740, h: 28,
            text: "大世界假设的条件论证（01T01）：控制信息 $\\neq$ 重构信息，唯有同纤维内存在异优冲突时才产生不可约误差下界。",
            fontSize: 13.2, weight: 600, color: P.slate
          });

          /* ---------- VERTICAL DIVIDER ---------- */
          g.appendChild(S.el("line", {
            x1: 850, y1: 158, x2: 850, y2: 756, stroke: P.rule, "stroke-width": 1.2
          }));

          /* ---------- RIGHT STAGE (x: 874..1548): Capacity Gauge + Exact 01T01 Bayes Bound ---------- */
          const rx = 874, rw = 674;

          // --- Top Right (y: 154..332): Representation Capacity & Utilization Gauge ---
          S.richText(g, {
            x: rx, y: 154, w: 420, h: 30,
            text: "表征容量利用率与冲突纤维占比",
            fontSize: 17.5, weight: 800, color: P.navy
          });
          mathPill(g, S, {
            x: rx + rw, y: 169, anchor: "end", w: 182, h: 26,
            text: `压缩比 $|\\mathcal{S}_{\\mathrm{env}}|/|\\mathcal{Z}| = ${(12 / map.cap).toFixed(1)}\\times$`,
            color: P.brand, bg: P.pale, fontSize: 12.4
          });

          // Gauge 1: Capacity ratio |Z| / |S_env|
          const capFrac = map.cap / B2_ENV_COUNT;
          S.richText(g, {
            x: rx, y: 196, w: 420, h: 24,
            text: `表征容量占比 $|\\mathcal{Z}|/|\\mathcal{S}_{\\mathrm{env}}|$（${map.cap} / 12）`,
            fontSize: 13.5, weight: 700, color: P.slate
          });
          S.tex(g, {
            x: rx + rw - 110, y: 193, w: 110, h: 26,
            tex: `${Math.round(capFrac * 100)}\\%`, fontSize: 14.5, color: P.brand, align: "right"
          });
          g.appendChild(S.el("rect", {
            x: rx, y: 224, width: rw, height: 16, rx: 8, fill: "#E2E8F0"
          }));
          g.appendChild(S.el("rect", {
            x: rx, y: 224, width: Math.max(8, rw * capFrac), height: 16, rx: 8,
            fill: map.cap >= 12 ? P.teal : P.brand
          }));

          // Gauge 2: Clean vs Conflicted cells inside Z
          const confFrac = map.conflictedCells / map.cap;
          const cleanCells = map.cap - map.conflictedCells;
          S.richText(g, {
            x: rx, y: 256, w: 450, h: 24,
            text: `主体状态格构成：纯净格 ${cleanCells} 个 vs 冲突格 ${map.conflictedCells} 个`,
            fontSize: 13.5, weight: 700, color: P.slate
          });
          S.tex(g, {
            x: rx + rw - 140, y: 253, w: 140, h: 26,
            tex: map.hasConflict ? `\\text{冲突 } ${Math.round(confFrac * 100)}\\%` : "\\text{零冲突 } 0\\%",
            fontSize: 13.5, color: map.hasConflict ? P.red : P.green, align: "right"
          });
          g.appendChild(S.el("rect", {
            x: rx, y: 284, width: rw, height: 18, rx: 9, fill: P.greenLight, "fill-opacity": 0.78
          }));
          if (confFrac > 0) {
            const cwRed = Math.max(10, rw * confFrac);
            g.appendChild(S.el("rect", {
              x: rx + rw - cwRed, y: 284, width: cwRed, height: 18, rx: 9, fill: P.redLight
            }));
          }
          // Subtle numeric KPI pills beneath gauge
          const kpis = [
            { x: rx, lbl: "焦点纤维下界", val: map.focalBayesBound.toFixed(3), c: map.hasConflict ? P.red : P.green, bg: map.hasConflict ? P.redPale : P.greenPale },
            { x: rx + 230, lbl: "动作间隙 $(g_1, g_2)$", val: "(1.0, 0.8)", c: P.brand, bg: P.pale },
            { x: rx + 460, lbl: "最坏峰值 $p^\\star$", val: peakP.toFixed(3), c: P.gold, bg: P.goldPale }
          ];
          kpis.forEach(k => {
            g.appendChild(S.el("rect", {
              x: k.x, y: 314, width: 214, height: 50, rx: 9,
              fill: k.bg, stroke: k.c, "stroke-opacity": 0.36, "stroke-width": 1.2
            }));
            S.richText(g, {
              x: k.x + 10, y: 318, w: 194, h: 20,
              text: k.lbl, fontSize: 11.8, weight: 700, color: P.slate, align: "center"
            });
            S.tex(g, {
              x: k.x + 10, y: 337, w: 194, h: 24,
              tex: k.val, fontSize: 16, color: k.c
            });
          });

          // --- Bottom Right (y: 386..752): Exact 01T01 Bayes Irreducible Loss Bound Plot ---
          const plotOp = isSmall ? 0.28 : (isFold ? 0.56 : 1);
          const botG = S.el("g", { opacity: plotOp });
          S.richText(botG, {
            x: rx, y: 386, w: 460, h: 28,
            text: "01T01 贝叶斯不可约控制损失下界（单纤维 $z$）",
            fontSize: 16.5, weight: 800, color: P.navy
          });
          mathPill(botG, S, {
            x: rx + rw, y: 400, anchor: "end", w: 208, h: 26,
            text: map.hasConflict
              ? `当前下界 $= ${map.focalBayesBound.toFixed(3)} > 0$`
              : "无冲突：下界恒为 $0$",
            color: map.hasConflict ? P.red : P.green,
            bg: map.hasConflict ? P.redPale : P.greenPale,
            fontSize: 12.5
          });

          const px = rx + 54, py = 434, pw = rw - 72, ph = 260;
          const yMaxL = 1.05;
          const psx = pv => px + S.clamp(pv, 0, 1) * pw;
          const psy = lv => py + ph - (S.clamp(lv, 0, yMaxL) / yMaxL) * ph;

          // Grid & Axes
          for (let i = 0; i <= 4; i++) {
            const v = i * 0.25;
            const yy = psy(v);
            botG.appendChild(S.el("line", { x1: px, y1: yy, x2: px + pw, y2: yy, stroke: "#F1F5F9", "stroke-width": 1 }));
            botG.appendChild(S.el("text", { x: px - 8, y: yy + 4, fill: P.subtle, "font-size": 11.8, "text-anchor": "end" }, v.toFixed(2)));
          }
          [0, 0.25, 0.5, 0.75, 1.0].forEach(pv => {
            const xx = psx(pv);
            botG.appendChild(S.el("line", { x1: xx, y1: py + ph, x2: xx, y2: py + ph + 5, stroke: P.slate, "stroke-width": 1.2 }));
            botG.appendChild(S.el("text", { x: xx, y: py + ph + 18, fill: P.subtle, "font-size": 11.8, "text-anchor": "middle" }, pv.toFixed(2)));
          });
          botG.appendChild(S.el("line", { x1: px, y1: py, x2: px, y2: py + ph, stroke: P.slate, "stroke-width": 1.5 }));
          botG.appendChild(S.el("line", { x1: px, y1: py + ph, x2: px + pw, y2: py + ph, stroke: P.slate, "stroke-width": 1.5 }));
          S.richText(botG, {
            x: px - 46, y: py - 24, w: 180, h: 22,
            text: "控制损失 $\\mathcal{L}$", fontSize: 12.6, weight: 700, color: P.muted
          });
          S.richText(botG, {
            x: px + pw / 2 - 140, y: py + ph + 24, w: 280, h: 24,
            text: "纤维内“向左”状态条件概率 $p = \\mathbb{P}(a^\\star=\\text{左}\\mid z)$",
            fontSize: 12.6, weight: 600, color: P.muted, align: "center"
          });

          // Linear loss lines p*g1 (if choose R) and (1-p)*g2 (if choose L)
          botG.appendChild(S.el("line", {
            x1: psx(0), y1: psy(0), x2: psx(1), y2: psy(B2_G1),
            stroke: P.brandLight, "stroke-width": 2.0, "stroke-dasharray": "6 4", opacity: map.hasConflict ? 0.85 : 0.30
          }));
          botG.appendChild(S.el("line", {
            x1: psx(0), y1: psy(B2_G2), x2: psx(1), y2: psy(0),
            stroke: P.goldLight, "stroke-width": 2.0, "stroke-dasharray": "6 4", opacity: map.hasConflict ? 0.85 : 0.30
          }));
          S.mathLabel(botG, {
            x: psx(0.86), y: psy(0.86 * B2_G1) - 18, w: 112, h: 22,
            tex: "p\\,g_1", size: 13, color: P.brand, opacity: map.hasConflict ? 1 : 0.35
          });
          S.mathLabel(botG, {
            x: psx(0.16), y: psy(0.84 * B2_G2) - 18, w: 136, h: 22,
            tex: "(1-p)\\,g_2", size: 13, color: P.gold, opacity: map.hasConflict ? 1 : 0.35
          });

          if (map.hasConflict) {
            // Irreducible lower-envelope tent min{p g1, (1-p) g2} + shaded forbidden loss region
            const tentPath = `M ${psx(0)} ${psy(0)} L ${psx(peakP)} ${psy(peakLoss)} L ${psx(1)} ${psy(0)}`;
            botG.appendChild(S.el("path", {
              d: tentPath + " Z", fill: P.redLight, "fill-opacity": hKey === "bound" ? 0.24 : 0.14
            }));
            botG.appendChild(S.el("path", {
              d: tentPath, fill: "none", stroke: P.red,
              "stroke-width": hKey === "bound" ? 4.0 : 3.2, "stroke-linejoin": "round"
            }));
            S.richText(botG, {
              x: psx(peakP) - 96, y: psy(peakLoss * 0.42) - 12, w: 192, h: 24,
              text: "不可消除损失禁区", fontSize: 12.6, weight: 800, color: P.red, align: "center"
            });

            // Peak marker
            botG.appendChild(S.el("line", {
              x1: psx(peakP), y1: psy(peakLoss), x2: psx(peakP), y2: psy(0),
              stroke: P.gold, "stroke-width": 1.4, "stroke-dasharray": "4 3"
            }));
            S.mathLabel(botG, {
              x: psx(peakP), y: psy(peakLoss) - 18, w: 176, h: 24,
              tex: `\\text{峰值 } ${peakLoss.toFixed(3)}`, size: 12.2, color: P.red, bg: P.white
            });
          } else {
            // Zero-loss green floor when small world or aligned grouping
            botG.appendChild(S.el("line", {
              x1: psx(0), y1: psy(0) - 2, x2: psx(1), y2: psy(0) - 2,
              stroke: P.green, "stroke-width": 4.0
            }));
            S.richText(botG, {
              x: px + pw / 2 - 170, y: py + ph * 0.44, w: 340, h: 32,
              text: "同纤维内无异优冲突：最优策略损失恒为 $0$",
              fontSize: 14.5, weight: 800, color: P.green, align: "center",
              bg: P.greenPale, border: P.green, rx: 8, pad: 4
            });
          }

          // Current pMix vertical marker & live dot
          const xCurP = psx(pMix);
          const yCurL = psy(map.focalBayesBound);
          botG.appendChild(S.el("line", {
            x1: xCurP, y1: py, x2: xCurP, y2: py + ph,
            stroke: P.navy, "stroke-width": 1.6, "stroke-dasharray": "3 3", opacity: 0.7
          }));
          botG.appendChild(S.el("circle", {
            cx: xCurP, cy: yCurL, r: 7.2,
            fill: map.hasConflict ? P.red : P.green, stroke: P.white, "stroke-width": 2.4
          }));
          S.mathLabel(botG, {
            x: S.clamp(xCurP + (pMix > 0.65 ? -10 : 10), px + 92, px + pw - 92),
            y: Math.max(py + 22, yCurL - 22), w: 174, h: 24,
            tex: `p=${pMix.toFixed(2)},\\; L=${map.focalBayesBound.toFixed(3)}`,
            size: 12.2, color: map.hasConflict ? P.red : P.green,
            anchor: pMix > 0.65 ? "end" : "start", bg: P.white
          });
          g.appendChild(botG);

          /* ---------- BOTTOM LINKED EQUATION STRIP (KaTeX) ---------- */
          S.linkedEq(g, {
            x: 56, y: 774, w: 1492, h: 60, fontSize: 16.5, ctx,
            tokens: [
              { text: "01T01 贝叶斯下界：", w: 164 },
              { tex: "\\inf_{\\pi \\in \\Pi_{\\mathcal{Z}}} \\mathcal{L}(\\pi \\mid z)", key: "loss", color: P.navy, bg: P.pale, w: 224 },
              { tex: "=", w: 32 },
              { tex: "\\min\\{p\\,g_1,\\; (1-p)\\,g_2\\}", key: "bound", color: P.red, bg: P.redPale, w: 236 },
              { tex: map.hasConflict ? `= ${map.focalBayesBound.toFixed(3)} > 0` : "= 0", key: "bound", color: map.hasConflict ? P.red : P.green, bg: map.hasConflict ? P.redPale : P.greenPale, w: 146 },
              { text: map.hasConflict ? "（同纤维异优冲突）" : "（无异优冲突，零损失）", w: 204 }
            ]
          });
        }
      },

      /* ====================================================================
         Beat 3 (证明): 模仿学习复合误差 O(eps * H^2) 与交互纠偏
         ==================================================================== */
      {
        tag: "证明",
        title: "模仿学习复合误差 $O(\\varepsilon H^2)$ 与交互纠偏",
        shortTitle: "复合误差与闭环纠偏",
        core: "开环模仿单步出错 $\\varepsilon$ 即偏离专家分布并触发 $\\varepsilon_{\\mathrm{ood}} \\gg \\varepsilon$，致累计代价按 $O(\\varepsilon H^2)$ 二次累积；闭环交互采样将轨迹拉回分布，代价降至 $O(\\varepsilon H)$",
        caption: "依次观察单步误差触发分布偏移、开环模仿轨迹束的二次扩散、闭环强化学习纠偏拉回安全走廊，并在舞台上直接拖动视界 $H$ 与单步错误率 $\\varepsilon$ 手柄验证二次与线性差距。",
        steps: [
          {
            short: "单步偏差触发分布偏移",
            focus: "shift",
            duration: 7.0,
            caption: "观察单条开环模仿轨迹：在专家分布内每步仅以小概率 $\\varepsilon$ 出错；但一旦在第 $t=5$ 步跨出专家走廊边界进入分布外区域，策略面临未见状态，后续错误率骤升至 $\\varepsilon_{\\mathrm{ood}} \\gg \\varepsilon$。",
            onEnter(sim) {
              sim.stepAnim = 0;
              sim.tCursor = 0;
            }
          },
          {
            short: "开环模仿的二次累积扩散",
            focus: "quad",
            duration: 7.5,
            caption: "释放 $14$ 条随机开环模仿轨迹束（红扇）：第 $t$ 步的失误会影响剩余 $H-t$ 步，总超额代价上界为 $\\sum_{t=0}^{H-1} \\varepsilon(H-t) \\le \\varepsilon H^2$，在右侧曲线上呈鲜明的二次加速上扬。",
            onEnter(sim) {
              sim.stepAnim = 0;
              sim.tCursor = 0;
            }
          },
          {
            short: "闭环交互采样拉回分布",
            focus: "recover",
            duration: 7.5,
            caption: "叠加闭环强化学习轨迹束（青线）：智能体在偏离状态下亲自交互并学习纠偏动作，以恢复率 $q_{\\mathrm{rec}}$ 迅速折返专家走廊，避免持续分布外漂移，超额代价被压回线性量级 $O(\\varepsilon H)$。",
            onEnter(sim) {
              sim.stepAnim = 0;
              sim.tCursor = 0;
            }
          },
          {
            short: "拖动视界与错误率验证",
            focus: "drag",
            duration: 7.0,
            caption: "直接交互验证：左右拖动走廊上的视界手柄 $H$，或上下拖动右侧错误率手柄 $\\varepsilon$，实时观察红扇扩散与 $\\varepsilon H^2$ 相对 $O(\\varepsilon H)$ 的倍数差距如何随 $H$ 线性拉开。",
            onEnter(sim, params) {
              sim.tCursor = params.H;
            }
          }
        ],
        controls: [
          {
            id: "H",
            type: "slider",
            label: "任务视界 $H$",
            min: 8, max: 40, step: 1, default: 24,
            format: v => String(v)
          },
          {
            id: "eps",
            type: "slider",
            label: "单步错误率 $\\varepsilon$",
            min: 0.01, max: 0.12, step: 0.01, default: 0.05,
            format: v => Math.round(v * 100) + "%"
          },
          {
            id: "qRec",
            type: "slider",
            label: "闭环纠偏率 $q_{\\mathrm{rec}}$",
            min: 0.30, max: 0.90, step: 0.05, default: 0.70,
            format: v => Math.round(v * 100) + "%"
          },
          {
            id: "resample",
            type: "button",
            label: "重采轨迹束",
            tone: "teal",
            onClick: (p, sim, h) => {
              if (sim) sim.seed = (sim.seed + 7919) >>> 0;
              h.rerender();
            }
          }
        ],
        sim: {
          init(params) {
            const s = makeBeat3State();
            s.tCursor = params ? params.H : 24;
            return s;
          },
          step(sim, dt, params, stepInfo) {
            if (!sim) return;
            const focus = (stepInfo && stepInfo.stepFocus) || "drag";
            sim.shimmer = (sim.shimmer + dt * 0.35) % 1;

            if (focus === "shift" || focus === "quad" || focus === "recover") {
              sim.stepAnim += dt;
              const u = Math.min(1, sim.stepAnim / 5.4);
              const e = u < 0.5 ? 2 * u * u : 1 - Math.pow(-2 * u + 2, 2) / 2;
              sim.tCursor = e * params.H;
            } else {
              sim.tCursor = params.H;
            }
          },
          onParamChange(sim, id, params) {
            if (!sim) return;
            if (id === "H") sim.tCursor = params.H;
          }
        },
        render(g, progress, params, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const sim = ctx.sim || makeBeat3State();
          const hKey = ctx.hoverKey || null;
          const stepFocus = ctx.isThumbnail ? "drag" : (ctx.stepFocus || "drag");
          const H = params.H;
          const eps = params.eps;
          const qRec = params.qRec;

          const isShift = stepFocus === "shift";
          const isQuad = stepFocus === "quad";
          const isRecover = stepFocus === "recover";
          const isDrag = stepFocus === "drag";

          const data = buildBeat3Rollouts(sim.seed, eps, qRec);
          const curT = isDrag ? H : S.clamp(sim.tCursor, 0, H);
          const curTStep = Math.min(H, Math.max(1, Math.round(curT)));

          // Analytical cost bounds
          const quadAt = h => eps * h * h;
          const linAt = h => (eps / Math.max(0.25, qRec)) * h;
          const quadH = quadAt(H);
          const linH = linAt(H);
          const ratioHL = linH > 1e-6 ? quadH / linH : H;

          /* ---------- LEFT STAGE (x: 56..834): 2D Trajectory Corridor ---------- */
          S.richText(g, {
            x: 56, y: 154, w: 500, h: 32,
            text: isDrag
              ? "二维轨迹走廊 · 拖动视界手柄 $H$ 验证扩散"
              : "二维轨迹走廊：专家分布 vs 分布外漂移与闭环拉回",
            fontSize: 17.5, weight: 800, color: P.navy
          });
          mathPill(g, S, {
            x: 826, y: 170, anchor: "end", w: 238, h: 26,
            text: `$\\varepsilon = ${(eps * 100).toFixed(0)}\\%$ · $\\varepsilon_{\\mathrm{ood}} = ${(B3_EPS_OOD * 100).toFixed(0)}\\%$`,
            color: P.red, bg: P.redPale, fontSize: 12.6
          });

          const cx = 104, cy = 204, cw = 718, ch = 430;
          const tsx = t => cx + (S.clamp(t, 0, B3_H_MAX) / B3_H_MAX) * cw;
          const tsy = y => cy + ch / 2 - S.clamp(y, -1, 1) * (ch * 0.46);

          // Corridor background & OOD bands
          g.appendChild(S.el("rect", {
            x: cx, y: cy, width: cw, height: ch, rx: 12,
            fill: "#FAFBFD", stroke: "#CBD5E1", "stroke-width": 1.3
          }));

          const yCorrTop = tsy(B3_CORRIDOR);
          const yCorrBot = tsy(-B3_CORRIDOR);
          // OOD upper & lower zones
          g.appendChild(S.el("rect", {
            x: cx + 1, y: cy + 1, width: cw - 2, height: yCorrTop - cy - 1, rx: 10,
            fill: P.redPale, "fill-opacity": 0.52
          }));
          g.appendChild(S.el("rect", {
            x: cx + 1, y: yCorrBot, width: cw - 2, height: cy + ch - yCorrBot - 1, rx: 10,
            fill: P.redPale, "fill-opacity": 0.52
          }));
          // Expert in-distribution safe corridor band
          g.appendChild(S.el("rect", {
            x: cx + 1, y: yCorrTop, width: cw - 2, height: yCorrBot - yCorrTop,
            fill: P.greenPale, "fill-opacity": 0.82
          }));
          g.appendChild(S.el("line", {
            x1: cx, y1: yCorrTop, x2: cx + cw, y2: yCorrTop,
            stroke: P.green, "stroke-width": 1.4, "stroke-dasharray": "6 4", opacity: 0.72
          }));
          g.appendChild(S.el("line", {
            x1: cx, y1: yCorrBot, x2: cx + cw, y2: yCorrBot,
            stroke: P.green, "stroke-width": 1.4, "stroke-dasharray": "6 4", opacity: 0.72
          }));
          // Expert center reference path pi*
          g.appendChild(S.el("line", {
            x1: cx, y1: tsy(0), x2: cx + cw, y2: tsy(0),
            stroke: P.brand, "stroke-width": 2.2, "stroke-dasharray": "9 5", opacity: 0.78
          }));

          // Zone annotations
          S.richText(g, {
            x: cx + 14, y: cy + 10, w: 300, h: 24,
            text: "分布外失控区（$\\varepsilon_{\\mathrm{ood}} \\gg \\varepsilon$）",
            fontSize: 12.6, weight: 700, color: P.red
          });
          S.richText(g, {
            x: cx + 14, y: yCorrTop + 8, w: 260, h: 24,
            text: "专家安全走廊（参考策略 $\\pi^\\star$）",
            fontSize: 12.6, weight: 700, color: P.green
          });
          S.richText(g, {
            x: cx + 14, y: cy + ch - 30, w: 300, h: 24,
            text: "分布外失控区（未见状态持续漂移）",
            fontSize: 12.6, weight: 700, color: P.red
          });

          // Time grid ticks
          [0, 10, 20, 30, 40].forEach(tv => {
            const xx = tsx(tv);
            g.appendChild(S.el("line", { x1: xx, y1: cy, x2: xx, y2: cy + ch, stroke: "#E2E8F0", "stroke-width": 1, opacity: 0.65 }));
            g.appendChild(S.el("text", { x: xx, y: cy + ch + 18, fill: P.subtle, "font-size": 12, "text-anchor": "middle" }, String(tv)));
          });
          S.richText(g, {
            x: cx + cw / 2 - 90, y: cy + ch + 22, w: 180, h: 24,
            text: "时间步 $t \\in [0, H]$", fontSize: 13, weight: 700, color: P.muted, align: "center"
          });
          g.appendChild(S.el("text", {
            x: 78, y: tsy(0) - 4, fill: P.muted, "font-size": 12.5, "font-weight": 700, "text-anchor": "middle"
          }, "状态"));
          g.appendChild(S.el("text", {
            x: 78, y: tsy(0) + 14, fill: P.muted, "font-size": 12.5, "font-weight": 700, "text-anchor": "middle"
          }, "偏离"));

          // Dim inactive future region beyond current horizon H
          const xGate = tsx(H);
          if (H < B3_H_MAX) {
            g.appendChild(S.el("rect", {
              x: xGate, y: cy + 1, width: cx + cw - xGate - 1, height: ch - 2,
              fill: "#F8FAFC", "fill-opacity": 0.72
            }));
          }

          // Helper to render trajectory polyline smoothly up to tLimit
          const drawTrajPath = (pts, tLimit, color, width, opacity, dashed) => {
            const kMax = Math.min(pts.length - 1, Math.floor(tLimit));
            const frac = tLimit - kMax;
            let d = `M ${tsx(pts[0].t).toFixed(1)} ${tsy(pts[0].y).toFixed(1)}`;
            for (let k = 1; k <= kMax; k++) {
              d += ` L ${tsx(pts[k].t).toFixed(1)} ${tsy(pts[k].y).toFixed(1)}`;
            }
            let headX = tsx(pts[kMax].t);
            let headY = tsy(pts[kMax].y);
            if (kMax < pts.length - 1 && frac > 0.01) {
              const nx = S.lerp(pts[kMax].t, pts[kMax + 1].t, frac);
              const ny = S.lerp(pts[kMax].y, pts[kMax + 1].y, frac);
              headX = tsx(nx);
              headY = tsy(ny);
              d += ` L ${headX.toFixed(1)} ${headY.toFixed(1)}`;
            }
            g.appendChild(S.el("path", {
              d, fill: "none", stroke: color, "stroke-width": width,
              opacity, "stroke-linecap": "round", "stroke-linejoin": "round",
              "stroke-dasharray": dashed ? "6 4" : undefined
            }));
            return [headX, headY];
          };

          // Render Red Imitation Rollouts (Hero in Step 1, Full Fan in Steps 2-4)
          const redHot = hKey === "quad" || isQuad || isShift;
          if (isShift) {
            // Step 1: Spotlight single hero imitation trajectory leaving the corridor at t=5
            const hero = data.openTrajs[0];
            const [hx, hy] = drawTrajPath(hero, curT, P.red, 3.6, 0.96, false);
            g.appendChild(S.el("circle", {
              cx: hx, cy: hy, r: 7, fill: P.red, stroke: P.white, "stroke-width": 2.2
            }));
            // Highlight exact deviation point at t = heroErrStep
            if (curT >= data.heroErrStep) {
              const pErr = hero[data.heroErrStep];
              const ex = tsx(pErr.t), ey = tsy(pErr.y);
              g.appendChild(S.el("circle", { cx: ex, cy: ey, r: 18, fill: "url(#glow-red)" }));
              g.appendChild(S.el("circle", { cx: ex, cy: ey, r: 6.5, fill: P.gold, stroke: P.white, "stroke-width": 2 }));
              S.richText(g, {
                x: ex - 10, y: ey - 46, w: 230, h: 32,
                text: "单步失误 $\\varepsilon \\Rightarrow$ 越界进入分布外",
                fontSize: 12.6, weight: 800, color: P.red, bg: P.white, border: P.red, rx: 7, pad: 3
              });
            }
          } else {
            // Steps 2, 3, 4: Full 14-trajectory red fan
            const fanOp = hKey === "lin" ? 0.22 : (redHot ? 0.62 : 0.44);
            data.openTrajs.forEach((pts, i) => {
              const isHero = i === 0;
              const [hx, hy] = drawTrajPath(pts, curT, P.redLight, isHero ? 3.0 : 1.7, isHero ? 0.92 : fanOp, false);
              if (curT > 0.5) {
                g.appendChild(S.el("circle", {
                  cx: hx, cy: hy, r: isHero ? 5.2 : 3.2,
                  fill: P.red, opacity: isHero ? 0.95 : fanOp + 0.15
                }));
              }
            });
          }

          // Render Teal Closed-Loop RL Recovery Rollouts (Steps 3 & 4)
          if (isRecover || isDrag) {
            const tealHot = hKey === "lin" || isRecover;
            const tOp = hKey === "quad" ? 0.22 : (tealHot ? 0.72 : 0.54);
            data.closedTrajs.forEach((pts, i) => {
              const isHero = i === 0;
              const [hx, hy] = drawTrajPath(pts, curT, P.teal, isHero ? 3.2 : 1.8, isHero ? 0.96 : tOp, false);
              if (curT > 0.5) {
                g.appendChild(S.el("circle", {
                  cx: hx, cy: hy, r: isHero ? 5.5 : 3.2,
                  fill: P.teal, stroke: isHero ? P.white : "none", "stroke-width": isHero ? 1.8 : 0,
                  opacity: isHero ? 1 : tOp + 0.15
                }));
              }
            });
            // Recovery pull-back callout pill on hero closed-loop dip
            if (curT >= data.heroErrStep + 2) {
              const pRec = data.closedTrajs[0][Math.min(H, data.heroErrStep + 2)];
              S.richText(g, {
                x: S.clamp(tsx(pRec.t) - 24, cx + 10, cx + cw - 210),
                y: tsy(pRec.y) + 18, w: 204, h: 28,
                text: "闭环纠偏拉回走廊（$q_{\\mathrm{rec}}$）",
                fontSize: 12.2, weight: 800, color: P.teal, bg: P.tealPale, border: P.teal, rx: 7, pad: 2
              });
            }
          }

          // Horizon Gate Line & Tactile Draggable Handle for H (always interactive!)
          g.appendChild(S.el("line", {
            x1: xGate, y1: cy - 4, x2: xGate, y2: cy + ch + 4,
            stroke: P.brand, "stroke-width": 2.4, "stroke-dasharray": "6 4"
          }));
          S.draggable(g, {
            id: "ch01-b3-h-handle",
            x: xGate, y: cy + ch - 18, r: 12, color: P.brand,
            label: isDrag ? "$H$（左右拖动）" : `$H=${H}$`,
            pulse: isDrag, ctx,
            onDrag: mx => {
              const nextH = Math.round(S.clamp(((mx - cx) / cw) * B3_H_MAX, 8, 40));
              params.H = nextH;
              sim.tCursor = nextH;
              syncDockSlider(0, nextH, String(nextH));
            }
          });

          // Bottom-left corridor legend & proof summary strip (y: 682..754)
          g.appendChild(S.el("rect", {
            x: 56, y: 682, width: 774, height: 70, rx: 11,
            fill: "#F8FAFC", stroke: "#E2E8F0", "stroke-width": 1.2
          }));
          S.richText(g, {
            x: 74, y: 690, w: 740, h: 26,
            text: `证明直觉：第 $t$ 步失误（概率 $\\varepsilon$）可令余下 $H-t$ 步持续受损，$\\sum_{t=0}^{H-1} \\varepsilon(H-t) = \\frac{1}{2}\\varepsilon H(H+1) \\le \\varepsilon H^2$`,
            fontSize: 13.4, weight: 700, color: P.navy
          });
          S.richText(g, {
            x: 74, y: 720, w: 740, h: 24,
            text: `闭环纠偏：每次偏离平均仅停留 $1/q_{\\mathrm{rec}} \\approx ${(1 / qRec).toFixed(2)}$ 步即重返走廊，总超额代价维持在线性量级 $O(\\varepsilon H)$`,
            fontSize: 13, weight: 600, color: P.teal
          });

          /* ---------- VERTICAL DIVIDER ---------- */
          g.appendChild(S.el("line", {
            x1: 850, y1: 158, x2: 850, y2: 756, stroke: P.rule, "stroke-width": 1.2
          }));

          /* ---------- RIGHT STAGE (x: 874..1548): Cumulative Cost Curve + Sparkline ---------- */
          const rx = 874, rw = 674;
          const rightOp = isShift ? 0.30 : 1;
          const rightG = S.el("g", { opacity: rightOp });

          S.richText(rightG, {
            x: rx, y: 154, w: 460, h: 30,
            text: "累计超额代价曲线：$O(\\varepsilon H^2)$ vs $O(\\varepsilon H)$",
            fontSize: 17.5, weight: 800, color: P.navy
          });
          mathPill(rightG, S, {
            x: rx + rw, y: 169, anchor: "end", w: 188, h: 26,
            text: `二次 / 线性比 $\\approx ${ratioHL.toFixed(1)}\\times$`,
            color: P.red, bg: P.redPale, fontSize: 12.6
          });

          const px = rx + 54, py = 206, pw = rw - 72, ph = 278;
          const yMaxCost = Math.max(25, Math.ceil((quadAt(B3_H_MAX) * 1.22) / 10) * 10);
          const csx = h => px + (S.clamp(h, 0, B3_H_MAX) / B3_H_MAX) * pw;
          const csy = v => py + ph - (S.clamp(v, 0, yMaxCost) / yMaxCost) * ph;

          // Grid & axes
          for (let i = 0; i <= 4; i++) {
            const v = (i / 4) * yMaxCost;
            const yy = csy(v);
            rightG.appendChild(S.el("line", { x1: px, y1: yy, x2: px + pw, y2: yy, stroke: "#F1F5F9", "stroke-width": 1 }));
            rightG.appendChild(S.el("text", { x: px - 8, y: yy + 4, fill: P.subtle, "font-size": 11.8, "text-anchor": "end" }, Math.round(v)));
          }
          [0, 10, 20, 30, 40].forEach(hv => {
            const xx = csx(hv);
            rightG.appendChild(S.el("line", { x1: xx, y1: py + ph, x2: xx, y2: py + ph + 5, stroke: P.slate, "stroke-width": 1.2 }));
            rightG.appendChild(S.el("text", { x: xx, y: py + ph + 18, fill: P.subtle, "font-size": 11.8, "text-anchor": "middle" }, String(hv)));
          });
          rightG.appendChild(S.el("line", { x1: px, y1: py, x2: px, y2: py + ph, stroke: P.slate, "stroke-width": 1.5 }));
          rightG.appendChild(S.el("line", { x1: px, y1: py + ph, x2: px + pw, y2: py + ph, stroke: P.slate, "stroke-width": 1.5 }));
          S.richText(rightG, {
            x: px - 46, y: py - 24, w: 180, h: 22,
            text: "累计超额代价", fontSize: 12.6, weight: 700, color: P.muted
          });
          S.richText(rightG, {
            x: px + pw / 2 - 90, y: py + ph + 22, w: 180, h: 24,
            text: "任务视界 $h$", fontSize: 12.8, weight: 700, color: P.muted, align: "center"
          });

          // Shaded wedge between quadratic & linear curves up to curTStep
          const hPlotLim = Math.max(1, curTStep);
          let wedgeD = "";
          for (let h = 0; h <= hPlotLim; h++) {
            wedgeD += `${h === 0 ? "M" : "L"} ${csx(h).toFixed(1)} ${csy(quadAt(h)).toFixed(1)} `;
          }
          for (let h = hPlotLim; h >= 0; h--) {
            wedgeD += `L ${csx(h).toFixed(1)} ${csy(linAt(h)).toFixed(1)} `;
          }
          wedgeD += "Z";
          rightG.appendChild(S.el("path", {
            d: wedgeD, fill: P.redLight, "fill-opacity": (isRecover || isDrag) ? 0.11 : 0.06
          }));

          // Full ghost curves (0..40) for reference
          const buildCurveD = (fn, maxH) => {
            let d = "";
            for (let h = 0; h <= maxH; h++) {
              d += `${h === 0 ? "M" : "L"} ${csx(h).toFixed(1)} ${csy(fn(h)).toFixed(1)} `;
            }
            return d;
          };
          rightG.appendChild(S.el("path", {
            d: buildCurveD(quadAt, B3_H_MAX), fill: "none", stroke: P.redLight, "stroke-width": 1.5, "stroke-dasharray": "5 4", opacity: 0.36
          }));
          if (isRecover || isDrag) {
            rightG.appendChild(S.el("path", {
              d: buildCurveD(linAt, B3_H_MAX), fill: "none", stroke: P.tealLight, "stroke-width": 1.5, "stroke-dasharray": "5 4", opacity: 0.36
            }));
          }

          // Active Quadratic Bound Curve: eps * h^2
          rightG.appendChild(S.el("path", {
            d: buildCurveD(quadAt, hPlotLim), fill: "none", stroke: P.red,
            "stroke-width": hKey === "quad" ? 4.2 : 3.2, "stroke-linecap": "round"
          }));
          // Empirical open-loop rollout mean cost (dashed crimson)
          rightG.appendChild(S.el("path", {
            d: buildCurveD(h => data.openEmpCost[h], hPlotLim), fill: "none", stroke: P.gold,
            "stroke-width": 2.1, "stroke-dasharray": "5 3", opacity: 0.85
          }));

          // Active Linear Closed-Loop Curve: (eps / qRec) * h
          if (isRecover || isDrag) {
            rightG.appendChild(S.el("path", {
              d: buildCurveD(linAt, hPlotLim), fill: "none", stroke: P.teal,
              "stroke-width": hKey === "lin" ? 4.2 : 3.2, "stroke-linecap": "round"
            }));
            rightG.appendChild(S.el("path", {
              d: buildCurveD(h => data.closedEmpCost[h], hPlotLim), fill: "none", stroke: P.tealLight,
              "stroke-width": 2.0, "stroke-dasharray": "4 3", opacity: 0.85
            }));
          }

          // Vertical H gate on cost plot & interactive eps draggable handle at (H, quadH)
          const xCostH = csx(H);
          rightG.appendChild(S.el("line", {
            x1: xCostH, y1: py, x2: xCostH, y2: py + ph,
            stroke: P.brand, "stroke-width": 1.8, "stroke-dasharray": "5 4"
          }));

          if (isRecover || isDrag) {
            rightG.appendChild(S.el("circle", {
              cx: xCostH, cy: csy(linH), r: 6.2, fill: P.teal, stroke: P.white, "stroke-width": 2
            }));
          }

          // Second tactile draggable handle: drag up/down on (H, eps*H^2) to adjust eps!
          S.draggable(rightG, {
            id: "ch01-b3-eps-handle",
            x: xCostH, y: csy(quadH), r: 11, color: P.red,
            label: isDrag ? "$\\varepsilon$（上下拖动）" : `$\\varepsilon H^2=${quadH.toFixed(1)}$`,
            pulse: isDrag, ctx,
            onDrag: (mx, my) => {
              const targetCost = S.clamp(((py + ph - my) / ph) * yMaxCost, 0.5, yMaxCost);
              const rawEps = targetCost / Math.max(1, params.H * params.H);
              const nextEps = Math.round(S.clamp(rawEps, 0.01, 0.12) * 100) / 100;
              params.eps = nextEps;
              syncDockSlider(1, nextEps, Math.round(nextEps * 100) + "%");
            }
          });

          // Compact curve legend top-left inside plot
          const legItems = [
            { y: py + 14, col: P.red, dash: false, txt: "开环上界 $\\varepsilon H^2$" },
            { y: py + 36, col: P.gold, dash: true, txt: "开环采样均值" },
            { y: py + 58, col: P.teal, dash: false, txt: "闭环纠偏 $O(\\varepsilon H)$" }
          ];
          legItems.forEach((lg, idx) => {
            if (idx === 2 && !(isRecover || isDrag)) return;
            rightG.appendChild(S.el("line", {
              x1: px + 14, y1: lg.y, x2: px + 38, y2: lg.y,
              stroke: lg.col, "stroke-width": 2.8, "stroke-dasharray": lg.dash ? "5 3" : undefined
            }));
            S.richText(rightG, {
              x: px + 44, y: lg.y - 10, w: 170, h: 22,
              text: lg.txt, fontSize: 12.2, weight: 700, color: P.slate
            });
          });

          // --- Bottom Right (y: 534..752): Live Readout Cards + OOD Fraction Sparkline ---
          const cardY = 536;
          // Left KPI card: Open-loop quadratic
          rightG.appendChild(S.el("rect", {
            x: rx, y: cardY, width: 326, height: 84, rx: 10,
            fill: P.redPale, stroke: P.red, "stroke-opacity": 0.42, "stroke-width": 1.3
          }));
          S.richText(rightG, {
            x: rx + 14, y: cardY + 8, w: 298, h: 22,
            text: "开环模仿最坏界（二次累积）", fontSize: 13, weight: 800, color: P.red
          });
          S.tex(rightG, {
            x: rx + 14, y: cardY + 34, w: 298, h: 38,
            tex: `\\varepsilon H^2 = ${eps.toFixed(2)} \\times ${H}^2 = ${quadH.toFixed(1)}`,
            fontSize: 16.5, color: P.navy, align: "left"
          });

          // Right KPI card: Closed-loop linear
          const linCardOp = (isRecover || isDrag) ? 1 : 0.35;
          const linCardG = S.el("g", { opacity: linCardOp });
          linCardG.appendChild(S.el("rect", {
            x: rx + 348, y: cardY, width: 326, height: 84, rx: 10,
            fill: P.tealPale, stroke: P.teal, "stroke-opacity": 0.42, "stroke-width": 1.3
          }));
          S.richText(linCardG, {
            x: rx + 362, y: cardY + 8, w: 298, h: 22,
            text: "闭环纠偏线性界（实时拉回）", fontSize: 13, weight: 800, color: P.teal
          });
          S.tex(linCardG, {
            x: rx + 362, y: cardY + 34, w: 298, h: 38,
            tex: `\\frac{\\varepsilon}{q_{\\mathrm{rec}}} H \\approx ${linH.toFixed(1)}`,
            fontSize: 16.5, color: P.navy, align: "left"
          });
          rightG.appendChild(linCardG);

          // S.sparkline telemetry showing step-by-step open-loop OOD drift fraction over 0..H
          const oodSlice = data.openOodFrac.slice(0, Math.max(2, hPlotLim + 1));
          S.sparkline(rightG, {
            x: rx, y: 636, w: rw, h: 116,
            data: oodSlice, yMin: 0, yMax: 1.0,
            color: P.red, refLine: 0.5, refColor: P.gold,
            title: `开环分布外轨迹占比随步长演进（第 ${hPlotLim} 步达到 ${Math.round(oodSlice[oodSlice.length - 1] * 100)}%）`
          });
          g.appendChild(rightG);

          /* ---------- BOTTOM LINKED EQUATION STRIP (KaTeX) ---------- */
          S.linkedEq(g, {
            x: 56, y: 774, w: 1492, h: 60, fontSize: 16.5, ctx,
            tokens: [
              { text: "复合误差上界：", w: 136 },
              { tex: "\\mathbb{E}[J(\\hat{\\pi})] - J(\\pi^\\star)", key: "quad", color: P.navy, bg: P.pale, w: 236 },
              { tex: "\\le", w: 32 },
              { tex: "\\varepsilon H^2", key: "quad", color: P.red, bg: P.redPale, w: 84 },
              { text: "（开环模仿）   vs   ", w: 164 },
              { tex: "\\mathbb{E}[J(\\pi_{\\mathrm{RL}})] - J(\\pi^\\star)", key: "lin", color: P.navy, bg: P.tealPale, w: 248 },
              { tex: "=", w: 30 },
              { tex: "O(\\varepsilon H)", key: "lin", color: P.teal, bg: P.tealPale, w: 108 },
              { text: "（闭环纠偏）", w: 118 }
            ]
          });
        }
      },

      /* ====================================================================
         Beat 4 (自测): 第 1 章三道随堂自测题 (全离线 KaTeX 升级)
         ==================================================================== */
      {
        tag: "自测",
        title: "第 1 章随堂自测：交互边界、级联误差与 01T01",
        shortTitle: "第 1 章随堂自测",
        core: "通过控制权边界、长视野开环衰减计算与大世界状态折叠 01T01 精确条件三道小题检验本章掌握程度",
        caption: "请完成下方三道随堂自测题，巩固对控制权边界、开环级联误差与大世界假设（01T01）的非退化冲突条件的理解。",
        duration: 4,
        render(g, progress, params, S) {
          const P = S.P;
          const cols = [
            {
              x: 42, title: "一、经验流闭环与控制边界", accent: P.brand,
              lines: [
                "沿经验流交互：$O_t \\to A_t \\to (R_{t+1}, O_{t+1})$",
                "折扣回报：$G_t = \\sum_{k=0}^{T-1} \\gamma^k R_{t+k+1}$",
                "执行器、传感器与奖励计算模块均属环境"
              ]
            },
            {
              x: 558, title: "二、大世界折叠与 01T01", accent: P.teal,
              lines: [
                "容量缺口 $|\\mathcal{Z}| < |\\mathcal{S}_{\\mathrm{env}}|$ 引发多对一折叠",
                "异优冲突下界：$\\min\\{p g_1, (1-p) g_2\\} > 0$",
                "共享最优动作折叠仍可实现零控制损失"
              ]
            },
            {
              x: 1074, title: "三、复合误差与闭环纠偏", accent: P.gold,
              lines: [
                "开环模仿单步出错 $\\varepsilon$ 触发 $\\varepsilon_{\\mathrm{ood}} \\gg \\varepsilon$",
                "开环超额代价二次累积：$\\mathbb{E}[J(\\hat{\\pi})]-J(\\pi^\\star) \\le \\varepsilon H^2$",
                "闭环交互采样将轨迹拉回分布，代价降至 $O(\\varepsilon H)$"
              ]
            }
          ];
          cols.forEach(c => {
            S.card(g, { x: c.x, y: 170, w: 484, h: 640, title: c.title, accent: c.accent, fill: P.pale });
            c.lines.forEach((ln, li) => {
              S.richText(g, {
                x: c.x + 24, y: 252 + li * 74, w: 436, h: 58,
                text: ln, fontSize: 16.5, weight: 600, color: P.ink, lineHeight: 1.48
              });
            });
          });
        },
        questions: [
          {
            type: "choice",
            prompt: "在实体机器人行走任务中，依照强化学习“控制权边界”原则，以下哪一项应划归“环境”而非“智能体”？",
            options: [
              "电机执行器摩擦特性、电池电量消耗与标量奖励计算模块",
              "从观测历史更新主体状态的递推映射 $u$",
              "根据主体状态输出动作分布的策略 $\\pi(\\cdot \\mid Z_t)$",
              "智能体内部维护的低维主体状态表征 $Z_t$"
            ],
            answer: 0,
            explain: "控制权边界规定：凡不能被策略 $\\pi$ 直接改写的环节均属环境。电机动力学、电量变化与奖励模块 $R_{t+1}$ 不可由策略任意篡改，必须划在环境一侧。"
          },
          {
            type: "number",
            prompt: "某开环模仿学习策略在每一步的准确率为 $p = 0.99$，且任意一步偏离即导致整条轨迹失败。在步长 $T = 100$ 的任务中，完整成功的概率 $p^T$ 约等于多少？（保留三位小数）",
            answer: 0.366,
            tol: 0.01,
            explain: "$p^T = 0.99^{100} \\approx 0.36603$（约 $36.6\\%$）。即使单步准确率高达 $99\\%$，在缺乏闭环纠偏时误差仍会沿时间步级联放大。"
          },
          {
            type: "choice",
            prompt: "根据大世界假设条件论证（01T01）的数学条件，当确定性编码器满足 $|\\mathcal{Z}| < |\\mathcal{S}_{\\mathrm{env}}|$ 引发状态折叠混叠时，以下哪一项判断严格正确？",
            options: [
              "只要发生状态折叠混叠，任何策略的真实环境控制损失必定严格大于 $0$",
              "唯有同纤维混叠状态存在异优动作冲突（如贝叶斯下界 $\\min\\{p g_1, (1-p) g_2\\} > 0$ 或最坏冲突裕度 $\\varepsilon > 0$）时，才必然产生严格正的控制损失；若被折叠状态共享同一最优动作，仍可实现零损失",
              "只要不断加宽神经网络隐藏层，就能完全消除观测混叠带来的信息不足",
              "随机编码核 $\\varphi: \\mathcal{S}_{\\mathrm{env}} \\to \\Delta(\\mathcal{Z})$ 在 $|\\mathcal{Z}| = 2$ 时绝不可能是单射"
            ],
            answer: 1,
            explain: "单纯压缩状态（如被混叠状态共享同一最优动作的零损失反例）不必然导致控制损失；唯有同纤维存在异优动作冲突时，贝叶斯不可约下界 $\\min\\{p g_1, (1-p) g_2\\}$ 与最坏价值缺口下界 $\\varepsilon/2$ 才严格为正。"
          }
        ]
      }
    ]
  });
})();
