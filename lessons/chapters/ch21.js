/* ==========================================================================
   第 21 章：选项模型与非平稳规划 (v2.1 分步引导与离线 KaTeX 版)
   4 节拍交互式矢量动画 · 严格对齐 Slides v2.1 Academic Blue 视觉语言
   统一记号：恒定步长 α、指数近因核 α(1-α)^k、选项模型 (r_o, l_o, P_o)、
   全程净财富 W_T 与伸缩消元、命题 21.1 选项持时线性误差界 |r_hat - r| L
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

  function makeRng(seed) {
    let s = (seed * 2654435761 + 1013904223) >>> 0;
    return function () {
      s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
      return s / 4294967296;
    };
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
     核心数学引擎 1：节拍 1 可重置三元实验室 vs 永不重置非平稳单流追踪
     固定确定性高斯噪声序列，使拖动 α 与切换体制时曲线对比完全同源无抖动
     ======================================================================== */
  const B1_T = 120;
  const B1_NOISE_SEQ = (function () {
    const rng = makeRng(2107);
    const out = [];
    for (let i = 0; i <= B1_T; i++) {
      const u1 = Math.max(1e-6, rng());
      const u2 = rng();
      out.push(Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2));
    }
    return out;
  })();

  function computeBeat1Stream(alpha, sigma, regime) {
    const a = clampVal(alpha, 0.02, 0.50);
    const sig = clampVal(sigma, 0.05, 0.50);
    const isDrift = regime === "drift";

    const truth = [];
    const avgPts = [];
    const constPts = [];
    let qAvg = 0.0;
    let qConst = 0.0;
    let mseAvg = 0.0;
    let mseConst = 0.0;
    let msePostAvg = 0.0;
    let msePostConst = 0.0;
    let postCount = 0;

    for (let t = 1; t <= B1_T; t++) {
      let mu;
      if (!isDrift) {
        if (t <= 40) mu = 0.75;
        else if (t <= 80) mu = -0.70;
        else mu = 0.80;
      } else {
        if (t <= 40) mu = 0.45 + 0.35 * Math.sin((t / 40) * Math.PI);
        else if (t <= 80) mu = -0.75 + 0.012 * (t - 40);
        else mu = 0.82 - 0.009 * (t - 80);
      }
      const obs = mu + sig * B1_NOISE_SEQ[t];
      qAvg = qAvg + (1 / t) * (obs - qAvg);
      qConst = (1 - a) * qConst + a * obs;

      truth.push([t, mu]);
      avgPts.push([t, qAvg]);
      constPts.push([t, qConst]);

      const eA = qAvg - mu;
      const eC = qConst - mu;
      mseAvg += eA * eA;
      mseConst += eC * eC;
      if (t > 40) {
        msePostAvg += eA * eA;
        msePostConst += eC * eC;
        postCount++;
      }
    }

    const lagSteps = 1 / a;
    const varSteady = (a / (2 - a)) * sig * sig;

    // 理论偏差-方差权衡曲线（针对 α ∈ [0.02, 0.50] 采样）
    // 跳跃幅值 J ≈ 1.45 每 40 步切换一次，等效漂移率 q_eff 给出清晰 U 形总误差
    const qEff = isDrift ? 0.022 : 0.030;
    const tradeLag = [];
    const tradeVar = [];
    const tradeTot = [];
    let bestA = 0.16;
    let bestTot = 1e9;
    const N = 48;
    for (let i = 0; i <= N; i++) {
      const av = 0.02 + (0.48 * i) / N;
      const lagErr = qEff / (av * 1.15);
      const varErr = (av / (2 - av)) * sig * sig;
      const totErr = lagErr + varErr;
      tradeLag.push([av, lagErr]);
      tradeVar.push([av, varErr]);
      tradeTot.push([av, totErr]);
      if (totErr < bestTot) {
        bestTot = totErr;
        bestA = av;
      }
    }

    return {
      alpha: a,
      sigma: sig,
      regime,
      truth,
      avgPts,
      constPts,
      mseAvg: mseAvg / B1_T,
      mseConst: mseConst / B1_T,
      msePostAvg: msePostAvg / Math.max(1, postCount),
      msePostConst: msePostConst / Math.max(1, postCount),
      lagSteps,
      varSteady,
      tradeLag,
      tradeVar,
      tradeTot,
      bestA,
      bestTot,
      curLagErr: qEff / (a * 1.15),
      curTotErr: qEff / (a * 1.15) + varSteady
    };
  }

  /* ========================================================================
     核心数学引擎 2：节拍 2 非平稳双室走廊迷宫在线仿真
     5x7 双室网格：S=(2,0), G=(2,6), 中墙 c=3 (1..3 永久墙, 北门 D_N=(0,3), 南门 D_S=(4,3))
     同时在线运行三类学习器：(1) 无规划 TD  (2) 单步优先扫描 Dyna-Q+  (3) 选项模型重规划
     ======================================================================== */
  const B2_ROWS = 5;
  const B2_COLS = 7;
  const B2_N = B2_ROWS * B2_COLS;
  const B2_S = [2, 0];
  const B2_G = [2, 6];
  const B2_DN = [0, 3];
  const B2_DS = [4, 3];
  const B2_DIRS = [[-1, 0], [1, 0], [0, -1], [0, 1]];
  const B2_ARROWS = ["↑", "↓", "←", "→"];
  const B2_MAX_T = 260;
  const B2_OPT_RATE = 0.10; // 10 步最短路得 +1

  function b2Sid(r, c) {
    return r * B2_COLS + c;
  }

  function b2Pos(s) {
    return [Math.floor(s / B2_COLS), s % B2_COLS];
  }

  function b2IsPermWall(r, c) {
    return r < 0 || r >= B2_ROWS || c < 0 || c >= B2_COLS || (c === 3 && (r === 1 || r === 2 || r === 3));
  }

  function b2IsWall(r, c, regime) {
    if (b2IsPermWall(r, c)) return true;
    if (regime === 0 && r === 4 && c === 3) return true; // 体制 0：北门开、南门封
    if (regime === 1 && r === 0 && c === 3) return true; // 体制 1：南门开、北门封
    return false;
  }

  function b2EnvStep(s, a, regime) {
    const [r, c] = b2Pos(s);
    const nr = r + B2_DIRS[a][0];
    const nc = c + B2_DIRS[a][1];
    if (b2IsWall(nr, nc, regime)) {
      return { sp: s, rew: 0.0, done: false, hitWall: true };
    }
    if (nr === B2_G[0] && nc === B2_G[1]) {
      return { sp: b2Sid(B2_S[0], B2_S[1]), rew: 1.0, done: true, hitWall: false };
    }
    return { sp: b2Sid(nr, nc), rew: 0.0, done: false, hitWall: false };
  }

  function b2SolveExactQ(regime, gamma) {
    const q = Array.from({ length: B2_N }, () => [0, 0, 0, 0]);
    for (let it = 0; it < 55; it++) {
      for (let s = 0; s < B2_N; s++) {
        const [r, c] = b2Pos(s);
        if (b2IsWall(r, c, regime) || (r === B2_G[0] && c === B2_G[1])) continue;
        for (let a = 0; a < 4; a++) {
          const res = b2EnvStep(s, a, regime);
          const mx = res.done ? 0 : Math.max(...q[res.sp]);
          q[s][a] = res.rew + gamma * mx;
        }
      }
    }
    return q;
  }

  const B2_WARM_Q0 = b2SolveExactQ(0, 0.90);

  const B2_LM_POS = [B2_S, B2_DN, B2_DS, B2_G];
  const B2_OPT_DEFS = [
    { id: 0, from: 0, target: 1, labelTex: "o_{\\mathrm{N}1}" }, // S -> DN
    { id: 1, from: 0, target: 2, labelTex: "o_{\\mathrm{S}1}" }, // S -> DS
    { id: 2, from: 1, target: 3, labelTex: "o_{\\mathrm{N}2}" }, // DN -> G
    { id: 3, from: 2, target: 3, labelTex: "o_{\\mathrm{S}2}" }  // DS -> G
  ];

  function b2StepToward(cur, tgt, regime) {
    const [r, c] = cur;
    const [tr, tc] = tgt;
    const cands = [];
    if (r > tr) cands.push(0);
    if (r < tr) cands.push(1);
    if (c > tc) cands.push(2);
    if (c < tc) cands.push(3);
    if (tc === 3 && c < 3 && r !== tr) {
      cands.sort((a, b) => (a <= 1 ? 0 : 1) - (b <= 1 ? 0 : 1));
    } else {
      cands.sort((a, b) => (a >= 2 ? 0 : 1) - (b >= 2 ? 0 : 1));
    }
    for (let i = 0; i < cands.length; i++) {
      const a = cands[i];
      const nr = r + B2_DIRS[a][0];
      const nc = c + B2_DIRS[a][1];
      if (!b2IsWall(nr, nc, regime)) return { nr, nc, blocked: false };
    }
    return { nr: r, nc: c, blocked: true };
  }

  function b2PickEps(arr, rng, eps, validMask) {
    const idxs = [];
    for (let a = 0; a < 4; a++) {
      if (!validMask || validMask[a]) idxs.push(a);
    }
    if (!idxs.length) return 0;
    if (rng() < eps) return idxs[Math.floor(rng() * idxs.length)];
    let best = -1e9;
    let pick = idxs[0];
    for (let i = 0; i < idxs.length; i++) {
      const a = idxs[i];
      const val = arr[a] + (rng() - 0.5) * 1e-5;
      if (val > best) {
        best = val;
        pick = a;
      }
    }
    return pick;
  }

  function createBeat2Sim(params) {
    const qMF = B2_WARM_Q0.map(row => row.slice());
    const qDy = B2_WARM_Q0.map(row => row.slice());
    const mDy = Array.from({ length: B2_N }, (_, s) => {
      const [r, c] = b2Pos(s);
      return [0, 1, 2, 3].map(a => {
        const res = b2EnvStep(s, a, 0);
        const nr = r + B2_DIRS[a][0];
        const nc = c + B2_DIRS[a][1];
        return {
          sp: res.sp,
          r: res.rew,
          done: res.done,
          lastT: 0,
          valid: !b2IsPermWall(nr, nc)
        };
      });
    });

    const sim = {
      t: 0,
      regime: 0,
      autoFlips: [60, 160],
      flipLog: [],
      lastFlipT: -1,
      gamma: 0.90,
      rngMF: makeRng(401),
      rngDy: makeRng(402),
      rngOp: makeRng(403),
      qMF,
      qDy,
      mDy,
      prio: new Float64Array(B2_N),
      sMF: b2Sid(B2_S[0], B2_S[1]),
      sDy: b2Sid(B2_S[0], B2_S[1]),
      opPos: [B2_S[0], B2_S[1]],
      opActive: 0,
      opSteps: 0,
      opCumR: 0,
      optMod: [
        { rHat: 0.0, lHat: 5.0, pSucc: 0.98, lastT: 0 },
        { rHat: 0.0, lHat: 8.5, pSucc: 0.05, lastT: 0 },
        { rHat: 1.0, lHat: 5.0, pSucc: 0.98, lastT: 0 },
        { rHat: 1.0, lHat: 5.0, pSucc: 0.98, lastT: 0 }
      ],
      vLM: [0.0, 0.50, 0.50, 0.0],
      qOpt: [0.35, -0.25, 0.90, 0.90],
      rBarOpt: 0.095,
      rewMF: 0,
      rewDy: 0,
      rewOp: 0,
      regMF: 0,
      regDy: 0,
      regOp: 0,
      // 各次变点后的恢复计时与平均恢复时滞
      recMF: null,
      recDy: null,
      recOp: null,
      recHistMF: [],
      recHistDy: [],
      recHistOp: [],
      tripsPostMF: 0,
      tripsPostDy: 0,
      tripsPostOp: 0,
      passedNewMF: false,
      passedNewDy: false,
      passedNewOp: false,
      hist: [{ t: 0, rewMF: 0, rewDy: 0, rewOp: 0, regMF: 0, regDy: 0, regOp: 0 }],
      stepAcc: 0,
      stepClock: 0,
      userOverride: false
    };
    for (let k = 0; k < 6; k++) advanceBeat2Once(sim, params);
    return sim;
  }

  function triggerBeat2Flip(sim, manual) {
    if (!sim) return;
    // 若上一次变点在再次翻转前仍未恢复，按实际耗时计入历史恢复记录，避免周期回弹掩盖僵化
    if (sim.lastFlipT >= 0) {
      const span = Math.max(10, sim.t - sim.lastFlipT);
      sim.recHistMF.push(sim.recMF !== null ? sim.recMF : span);
      sim.recHistDy.push(sim.recDy !== null ? sim.recDy : span);
      sim.recHistOp.push(sim.recOp !== null ? sim.recOp : span);
    }
    sim.regime = 1 - sim.regime;
    sim.lastFlipT = sim.t;
    sim.flipLog.push({ t: sim.t, regime: sim.regime, manual: !!manual });
    sim.tripsPostMF = 0;
    sim.tripsPostDy = 0;
    sim.tripsPostOp = 0;
    sim.passedNewMF = false;
    sim.passedNewDy = false;
    sim.passedNewOp = false;
    sim.recMF = null;
    sim.recDy = null;
    sim.recOp = null;
  }

  function advanceBeat2Once(sim, params) {
    if (!sim || sim.t >= B2_MAX_T) return;
    const Np = clampVal(Math.round((params && params.np) || 6), 1, 12);
    const alphaM = clampVal((params && params.alphaM) || 0.35, 0.10, 0.60);
    const gamma = sim.gamma;

    sim.t += 1;
    if (!sim.userOverride && sim.autoFlips.indexOf(sim.t) >= 0) {
      triggerBeat2Flip(sim, false);
    }

    const reg = sim.regime;
    const newDoorSid = reg === 0 ? b2Sid(B2_DN[0], B2_DN[1]) : b2Sid(B2_DS[0], B2_DS[1]);

    // 1. 无规划模型自由 TD
    const vmMF = sim.mDy[sim.sMF].map(e => e.valid);
    const aMF = b2PickEps(sim.qMF[sim.sMF], sim.rngMF, 0.14, vmMF);
    const resMF = b2EnvStep(sim.sMF, aMF, reg);
    const mxMF = resMF.done ? 0 : Math.max(...sim.qMF[resMF.sp]);
    sim.qMF[sim.sMF][aMF] += 0.28 * (resMF.rew + gamma * mxMF - sim.qMF[sim.sMF][aMF]);
    sim.sMF = resMF.sp;
    if (sim.sMF === newDoorSid) sim.passedNewMF = true;
    const rStepMF = resMF.done ? 1.0 : 0.0;
    sim.rewMF += rStepMF;
    sim.regMF += Math.max(0, B2_OPT_RATE - rStepMF);
    if (resMF.done && sim.lastFlipT >= 0 && sim.passedNewMF) {
      sim.tripsPostMF += 1;
      if (sim.tripsPostMF >= 2 && sim.recMF === null) {
        sim.recMF = Math.max(10, sim.t - sim.lastFlipT);
      }
    }

    // 2. 单步世界模型优先扫描 Dyna-Q+
    const vmDy = sim.mDy[sim.sDy].map(e => e.valid);
    const aDy = b2PickEps(sim.qDy[sim.sDy], sim.rngDy, 0.05, vmDy);
    const resDy = b2EnvStep(sim.sDy, aDy, reg);
    const mxDy = resDy.done ? 0 : Math.max(...sim.qDy[resDy.sp]);
    const tdDy = resDy.rew + gamma * mxDy - sim.qDy[sim.sDy][aDy];
    sim.qDy[sim.sDy][aDy] += 0.50 * tdDy;
    const cellM = sim.mDy[sim.sDy][aDy];
    const transChanged = cellM.sp !== resDy.sp;
    cellM.sp = resDy.sp;
    cellM.done = resDy.done;
    cellM.r = (1 - alphaM) * cellM.r + alphaM * resDy.rew;
    cellM.lastT = sim.t;
    sim.prio[sim.sDy] = Math.max(sim.prio[sim.sDy], Math.abs(tdDy) + (transChanged ? 1.0 : 0));
    sim.sDy = resDy.sp;
    if (sim.sDy === newDoorSid) sim.passedNewDy = true;
    const rStepDy = resDy.done ? 1.0 : 0.0;
    sim.rewDy += rStepDy;
    sim.regDy += Math.max(0, B2_OPT_RATE - rStepDy);
    if (resDy.done && sim.lastFlipT >= 0 && sim.passedNewDy) {
      sim.tripsPostDy += 1;
      if (sim.tripsPostDy >= 2 && sim.recDy === null) {
        sim.recDy = Math.max(10, sim.t - sim.lastFlipT);
      }
    }
    const dySweeps = Math.max(2, Math.round(Np * 2.5));
    for (let p = 0; p < dySweeps; p++) {
      let bestS = -1;
      let bestP = 0.004;
      for (let st = 0; st < B2_N; st++) {
        if (sim.prio[st] > bestP) {
          bestP = sim.prio[st];
          bestS = st;
        }
      }
      if (bestS < 0) bestS = Math.floor(sim.rngDy() * B2_N);
      else sim.prio[bestS] = 0;
      const [br, bc] = b2Pos(bestS);
      if (b2IsPermWall(br, bc) || (br === B2_G[0] && bc === B2_G[1])) continue;
      const oldV = Math.max(...sim.qDy[bestS]);
      for (let a = 0; a < 4; a++) {
        const em = sim.mDy[bestS][a];
        if (!em.valid) {
          sim.qDy[bestS][a] = -1.0;
          continue;
        }
        const mx = em.done ? 0 : Math.max(...sim.qDy[em.sp]);
        const bns = 0.0022 * Math.sqrt(Math.max(0, sim.t - em.lastT));
        const target = em.r + bns + gamma * mx;
        sim.qDy[bestS][a] += (0.28 + 0.55 * alphaM) * (target - sim.qDy[bestS][a]);
      }
      const newV = Math.max(...sim.qDy[bestS]);
      const diff = Math.abs(newV - oldV);
      if (diff > 0.004) {
        for (let d = 0; d < 4; d++) {
          const nr = br + B2_DIRS[d][0];
          const nc = bc + B2_DIRS[d][1];
          if (!b2IsPermWall(nr, nc)) {
            const ns = b2Sid(nr, nc);
            sim.prio[ns] = Math.max(sim.prio[ns], diff);
          }
        }
      }
    }

    // 3. 选项模型在线重规划（跨步宏边 SMDP + RVI 锚定）
    if (sim.opActive === null) {
      if (sim.opPos[0] === B2_DN[0] && sim.opPos[1] === B2_DN[1]) sim.opActive = 2;
      else if (sim.opPos[0] === B2_DS[0] && sim.opPos[1] === B2_DS[1]) sim.opActive = 3;
      else sim.opActive = sim.qOpt[0] >= sim.qOpt[1] ? 0 : 1;
      sim.opSteps = 0;
      sim.opCumR = 0;
    }
    const def = B2_OPT_DEFS[sim.opActive];
    const tgt = B2_LM_POS[def.target];
    const mv = b2StepToward(sim.opPos, tgt, reg);
    sim.opSteps += 1;
    let rStepOp = 0.0;
    if (mv.blocked) {
      sim.opCumR += -0.20;
      const m = sim.optMod[sim.opActive];
      const effA = Math.min(0.90, alphaM * 1.6);
      m.rHat = (1 - effA) * m.rHat + effA * sim.opCumR;
      m.lHat = (1 - effA) * m.lHat + effA * (sim.opSteps + 6);
      m.pSucc = (1 - effA) * m.pSucc + effA * 0.0;
      m.lastT = sim.t;
      sim.opActive = null;
    } else {
      sim.opPos = [mv.nr, mv.nc];
      if (b2Sid(sim.opPos[0], sim.opPos[1]) === newDoorSid) sim.passedNewOp = true;
      if (sim.opPos[0] === tgt[0] && sim.opPos[1] === tgt[1]) {
        const hitG = def.target === 3;
        if (hitG) {
          sim.opCumR += 1.0;
          rStepOp = 1.0;
        }
        const m = sim.optMod[sim.opActive];
        const effA = Math.min(0.90, alphaM * 1.4);
        m.rHat = (1 - effA) * m.rHat + effA * sim.opCumR;
        m.lHat = (1 - effA) * m.lHat + effA * Math.min(6, sim.opSteps);
        m.pSucc = (1 - effA) * m.pSucc + effA * 1.0;
        m.lastT = sim.t;
        if (hitG) sim.opPos = [B2_S[0], B2_S[1]];
        sim.opActive = null;
      }
    }
    sim.rewOp += rStepOp;
    sim.regOp += Math.max(0, B2_OPT_RATE - rStepOp);
    if (rStepOp > 0.5 && sim.lastFlipT >= 0 && sim.passedNewOp) {
      sim.tripsPostOp += 1;
      if (sim.tripsPostOp >= 2 && sim.recOp === null) {
        sim.recOp = Math.max(10, sim.t - sim.lastFlipT);
      }
    }
    for (let sw = 0; sw < Np; sw++) {
      for (let oi = 0; oi < 4; oi++) {
        const m = sim.optMod[oi];
        const d = B2_OPT_DEFS[oi];
        const nextV = d.target === 3 ? sim.vLM[0] : sim.vLM[d.target];
        const failV = sim.vLM[0] - 0.60;
        const idleBonus = 0.016 * Math.sqrt(Math.max(0, sim.t - m.lastT));
        const endV = m.pSucc * nextV + (1 - m.pSucc) * failV;
        sim.qOpt[oi] = m.rHat + idleBonus - sim.rBarOpt * m.lHat + endV;
      }
      const newVS = Math.max(sim.qOpt[0], sim.qOpt[1]);
      sim.rBarOpt = clampVal(sim.rBarOpt + 0.12 * (newVS / 10.0), 0.04, 0.13);
      sim.vLM[0] = 0;
      sim.vLM[1] = sim.qOpt[2] - newVS;
      sim.vLM[2] = sim.qOpt[3] - newVS;
    }

    sim.hist.push({
      t: sim.t,
      rewMF: sim.rewMF,
      rewDy: sim.rewDy,
      rewOp: sim.rewOp,
      regMF: Math.max(0, sim.t * B2_OPT_RATE - sim.rewMF),
      regDy: Math.max(0, sim.t * B2_OPT_RATE - sim.rewDy),
      regOp: Math.max(0, sim.t * B2_OPT_RATE - sim.rewOp)
    });
  }

  /* ========================================================================
     核心数学引擎 3：节拍 3 全生命期净财富伸缩分解 & 选项持时线性误差界
     对齐教材 21.2.2 节命题 21.1、例 21.3 与 21.7 节全生命期净账判据
     ======================================================================== */
  function computeBeat3Model(durL, driftDelta, planCost) {
    const L = clampVal(durL, 1, 14);
    const delta = clampVal(driftDelta, 0.02, 0.14);
    const cPlan = clampVal(planCost, 0.0, 0.20);

    // 左侧：4 段全生命期伸缩账本
    const phi = [12, 19, 25, 21, 28]; // 5 个边界势能，中间 3 对相邻抵消，仅剩 Φ(z_0)=12 与 Φ(z_T)=28
    const segG = [26, 28, 22, 24]; // 总累计回报 ΣG_k = 100
    const baseC = [3, 4, 3, 3];
    const extraPerSeg = Math.round((cPlan * 180 + L * 1.1) / 4);
    const segC = baseC.map(b => b + extraPerSeg);
    const sumG = segG.reduce((a, b) => a + b, 0);
    const sumC = segC.reduce((a, b) => a + b, 0);
    const deltaPhi = phi[4] - phi[0]; // +16（终端势移）
    const netWealth = sumG - sumC - deltaPhi;
    const baseNoPlan = 56;
    const deltaNet = netWealth - baseNoPlan; // 全生命期相对无规划基线净增益
    const snapshotScore = 92; // 期末离线快照误导分数

    // 右侧：命题 21.1 持时线性误差界与最优持时 U 型曲线
    // 规划深度加速项 c0 / L（单步滚出误差压低）+ 漂移/率滞后线性放大项 delta * L
    const c0 = 1.25;
    const eps0 = 0.06;
    const lCap = 4.0;
    const lStar = clampVal(Math.sqrt(c0 / delta), 1.5, 13.5);

    const ptsLin = [];
    const ptsSpd = [];
    const ptsTot = [];
    const ptsInt = [];
    for (let i = 0; i <= 52; i++) {
      const lv = 1 + (13 * i) / 52;
      const errLin = eps0 + delta * lv;
      const errSpd = c0 / lv;
      const errTot = errLin + errSpd;
      const effL = lv <= lCap ? lv : lCap + 0.14 * (lv - lCap);
      const errInt = eps0 + delta * effL + c0 / Math.max(1, lv);
      ptsLin.push([lv, errLin]);
      ptsSpd.push([lv, errSpd]);
      ptsTot.push([lv, errTot]);
      ptsInt.push([lv, errInt]);
    }

    const curLin = eps0 + delta * L;
    const curSpd = c0 / L;
    const curTot = curLin + curSpd;
    const effLCur = L <= lCap ? L : lCap + 0.14 * (L - lCap);
    const curInt = eps0 + delta * effLCur + c0 / L;

    // 教材例 21.3 持时排序翻转校验：
    // 短选项 o_S (l_S = 2): 真实优势 A_true = 0.00，滞后率误差扣减 2 * delta
    // 长选项 o_L (l_L = L): 真实优势 A_true = +0.42（严格更优），滞后率误差扣减 L * delta
    const shortL = 2;
    const trueAdvS = 0.00;
    const trueAdvL = 0.42;
    const estAdvS = trueAdvS - shortL * delta;
    const estAdvL = trueAdvL - L * delta;
    const rankFlipped = estAdvL < estAdvS;
    const marginGap = trueAdvL - trueAdvS; // 0.42
    const relErr = Math.abs(L - shortL) * delta; // 长短选项相对率误差

    return {
      L,
      delta,
      cPlan,
      phi,
      segG,
      segC,
      sumG,
      sumC,
      deltaPhi,
      netWealth,
      deltaNet,
      snapshotScore,
      c0,
      eps0,
      lStar,
      ptsLin,
      ptsSpd,
      ptsTot,
      ptsInt,
      curLin,
      curSpd,
      curTot,
      curInt,
      shortL,
      trueAdvS,
      trueAdvL,
      estAdvS,
      estAdvL,
      rankFlipped,
      marginGap,
      relErr
    };
  }

  /* ========================================================================
     注册第 21 章交互动画课 (v2.1)
     ======================================================================== */
  window.RLMorph.register({
    id: "ch21",
    num: 21,
    title: "选项模型与非平稳规划",
    subtitle: "从可重置实验室走向永不重置非平稳经验流，对比衰减步长与恒定步长指数近因追踪，实证选项模型在线重规划加速改道，并推导全生命期净财富伸缩分解与选项持时线性误差界。",
    takeaway: "在永不重置的非平稳单流中，衰减步长会因学习率趋零而冻结失效，恒定步长则按指数近因权重持续追踪环境漂移；跨步选项模型在线重规划能在局部通道变化后以极少扫描完成改道，而规划收益必须经全生命期净财富伸缩分解与持时线性误差界双重校准。",
    tags: ["非平稳追踪", "指数近因核", "选项模型重规划", "全生命期净财富", "持时线性误差界"],
    footer: "第 21 章 · 选项模型与非平稳规划（对齐课程教材第 21 章统一记号）",

    beats: [
      /* ====================================================================
         节拍 1（概念）：可重置三元实验室 vs 永不重置非平稳经验流
         ==================================================================== */
      {
        tag: "概念",
        shortTitle: "可重置与非平稳流",
        title: "可重置三元实验室与永不重置非平稳经验流",
        core: "衰减步长 $\\alpha_t=1/t$ 在非平稳流后期冻结，恒定步长 $\\alpha$ 借指数近因核 $(1-\\alpha)^k\\alpha$ 持续追踪漂移",
        caption: "依次对照可重置实验室的平稳收敛、永不重置单流中 $1/t$ 步长的僵化失效与恒定步长 $\\alpha$ 的指数近因追踪，最后直接拖动 $\\alpha$ 手柄权衡追踪滞后与稳态噪声方差。",
        steps: [
          {
            short: "可重置实验室：清零复位下 $1/t$ 收敛",
            focus: "lab",
            duration: 6.8,
            caption: "先看左上可重置三元实验室：动力学与目标 $\\theta^\\star\\equiv +0.65$ 静止不变，每回合终了强制复位到 $s_0$。在此设定下，衰减步长 $\\alpha_t=1/t$ 对历史等权平均，误差随 $1/\\sqrt{t}$ 稳步收敛至唯一真值。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.dispAlpha = 0.16;
              params.alpha = 0.16;
              params.regime = "step";
              syncDockSlider(0, 0.16, "0.16");
              syncDockToggle(0, 0);
            }
          },
          {
            short: "永不重置单流：体制跃迁致 $1/t$ 僵死",
            focus: "freeze",
            duration: 7.2,
            caption: "转向左下永不重置单流：没有复位按钮，隐含最优靶标 $\\theta^\\star(t)$ 在 $t=40$ 与 $t=80$ 两次跃迁且旧权重保持在线。衰减步长 $\\alpha_t=1/t$（红线）在后期步长趋零，彻底僵死在旧体制均值附近；恒定步长 $\\alpha$（蓝线）则顺畅追上每次切换。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.dispAlpha = 0.16;
              params.alpha = 0.16;
              syncDockSlider(0, 0.16, "0.16");
            }
          },
          {
            short: "指数近因核权衡：滞后 $1/\\alpha$ 对稳态方差",
            focus: "kernel",
            duration: 7.2,
            caption: "聚焦右侧指数近因核 $w_k=\\alpha(1-\\alpha)^k$：调小 $\\alpha$ 会把记忆拖长、导致变点后严重滞后（$\\tau_{\\mathrm{lag}}\\approx 1/\\alpha$）；调大 $\\alpha$ 缩短响应时间，却会放大稳态噪声方差 $\\frac{\\alpha}{2-\\alpha}\\sigma^2$，二者构成清晰的 U 形最优步长权衡。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.dispAlpha = 0.05;
              params.alpha = 0.05;
              syncDockSlider(0, 0.05, "0.05");
            }
          },
          {
            short: "拖动 $\\alpha$ 手柄并切换漂移体制自由实验",
            focus: "free",
            duration: 6.8,
            caption: "自由验证模式：直接左右拖动右侧蓝色 $\\alpha$ 手柄实时重塑指数近因权重核与左侧追踪轨迹，或点击「切换漂移体制」胶囊对比阶跃跃迁与连续漂移场景。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.dispAlpha = params.alpha;
            }
          }
        ],
        controls: [
          {
            id: "alpha",
            type: "slider",
            label: "恒定步长 $\\alpha$",
            min: 0.02, max: 0.50, step: 0.02, default: 0.16,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "sigma",
            type: "slider",
            label: "观测噪声 $\\sigma$",
            min: 0.05, max: 0.50, step: 0.05, default: 0.25,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "regime",
            type: "toggle",
            label: "漂移体制",
            options: [
              { value: "step", label: "阶跃跃迁" },
              { value: "drift", label: "连续漂移" }
            ],
            default: "step"
          },
          {
            id: "optAlpha",
            type: "button",
            label: "跳至最优 $\\alpha^\\star$",
            tone: "teal",
            onClick: (p, sim, h) => {
              const st = computeBeat1Stream(p.alpha, p.sigma, p.regime);
              const snapped = clampVal(Math.round(st.bestA * 50) / 50, 0.02, 0.50);
              p.alpha = snapped;
              if (sim) {
                sim.dispAlpha = snapped;
                sim.userOverride = true;
              }
              syncDockSlider(0, snapped, snapped.toFixed(2));
              h.rerender();
            }
          }
        ],
        sim: {
          init(params) {
            return {
              dispAlpha: (params && params.alpha) || 0.16,
              stepClock: 0,
              streamPhase: 0,
              userOverride: false
            };
          },
          step(sim, dt, params, stepInfo) {
            if (!sim) return;
            const safeDt = Math.min(0.06, Math.max(0.001, dt));
            const focus = (stepInfo && stepInfo.stepFocus) || "free";
            sim.stepClock += safeDt;
            sim.streamPhase = (sim.streamPhase + safeDt * 0.14) % 1;

            if (!sim.userOverride && focus === "kernel") {
              const u = clampVal((sim.stepClock - 0.5) / 5.4, 0, 1);
              // 平缓扫过小 α -> 大 α -> 最优附近
              const raw = u < 0.65
                ? 0.04 + (0.42 - 0.04) * (u / 0.65)
                : 0.42 + (0.18 - 0.42) * ((u - 0.65) / 0.35);
              sim.dispAlpha = raw;
              const snapped = clampVal(Math.round(raw * 50) / 50, 0.02, 0.50);
              if (params && Math.abs(params.alpha - snapped) >= 0.02) {
                params.alpha = snapped;
                syncDockSlider(0, snapped, snapped.toFixed(2));
              }
            } else if (params) {
              sim.dispAlpha += (params.alpha - sim.dispAlpha) * Math.min(1, safeDt * 8.0);
            }
          },
          onParamChange(sim, key, params) {
            if (!sim) return;
            sim.userOverride = true;
            if (key === "alpha" && params) sim.dispAlpha = params.alpha;
          }
        },
        render(g, progress, params, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const isThumb = !!ctx.isThumbnail;
          const sim = ctx.sim || { dispAlpha: params.alpha, streamPhase: 0.65, stepClock: 4, userOverride: true };
          const stepFocus = isThumb ? "free" : (ctx.stepFocus || "free");
          const hKey = ctx.hoverKey || null;

          const curAlpha = isThumb ? 0.16 : clampVal(sim.dispAlpha, 0.02, 0.50);
          const curSigma = clampVal(params.sigma || 0.25, 0.05, 0.50);
          const curRegime = params.regime || "step";
          const m = computeBeat1Stream(curAlpha, curSigma, curRegime);

          const isLab = stepFocus === "lab";
          const isFreeze = stepFocus === "freeze";
          const isKernel = stepFocus === "kernel";
          const isFree = stepFocus === "free";

          const labOp = isKernel ? 0.48 : (isFreeze ? 0.65 : 1.0);
          const streamOp = isLab ? 0.48 : (isKernel ? 0.68 : 1.0);
          const rightOp = (isLab || isFreeze) ? 0.50 : 1.0;

          /* ---------- 左侧舞台：分泳道经验流对比 (x: 56..820) ---------- */
          S.richText(g, {
            x: 56, y: 156, w: 500, h: 32,
            text: "经验流分泳道：可重置实验室 vs 永不重置单流",
            fontSize: 18.0, weight: 800, color: P.navy
          });
          mathPill(g, S, {
            x: 820, y: 172, w: 220, h: 28, anchor: "end",
            text: `变点时刻 $t = 40,\\; 80$`,
            color: P.red, bg: P.redPale, fontSize: 12.4
          });

          // 上泳道：可重置三元实验室 (x: 56..820, y: 196..338)
          const labG = S.el("g", { opacity: labOp });
          g.appendChild(labG);
          labG.appendChild(S.el("rect", {
            x: 56, y: 196, width: 764, height: 142, rx: 12,
            fill: "#F8FAFC", stroke: isLab ? P.brand : "#CBD5E1", "stroke-width": isLab ? 1.8 : 1.2
          }));
          S.richText(labG, {
            x: 74, y: 204, w: 460, h: 24,
            text: "上泳道 · 可重置三元实验室（固定动力学，每回合复位 $s_0$）",
            fontSize: 13.6, weight: 800, color: P.navy
          });
          mathPill(labG, S, {
            x: 804, y: 216, w: 192, h: 24, anchor: "end",
            text: "$\\alpha_t = 1/t$ 平稳收敛",
            color: P.teal, bg: P.tealPale, fontSize: 11.8
          });

          const epBoxes = [
            { idx: 0, x: 74,  lbl: "回合 $1$" },
            { idx: 1, x: 324, lbl: "回合 $2$" },
            { idx: 2, x: 574, lbl: "回合 $3$" }
          ];
          const epW = 212;
          const epY = 236;
          const epH = 66;
          epBoxes.forEach((eb, i) => {
            labG.appendChild(S.el("rect", {
              x: eb.x, y: epY, width: epW, height: epH, rx: 9,
              fill: P.white, stroke: P.brand, "stroke-opacity": 0.42, "stroke-width": 1.3
            }));
            // 恒定平稳目标线 θ* ≡ +0.65
            labG.appendChild(S.el("line", {
              x1: eb.x + 12, y1: epY + 24, x2: eb.x + epW - 12, y2: epY + 24,
              stroke: P.gold, "stroke-width": 1.8, "stroke-dasharray": "5 4"
            }));
            // 1/t 估计逐回合逼近平稳真值
            const ptsEp = [];
            for (let k = 0; k <= 16; k++) {
              const frac = k / 16;
              const damp = Math.exp(-(i * 1.1 + frac * 1.4));
              const yv = epY + 24 + 22 * damp * Math.cos(frac * 5.2 + i);
              ptsEp.push(`${k === 0 ? "M" : "L"} ${(eb.x + 14 + frac * (epW - 28)).toFixed(1)} ${yv.toFixed(1)}`);
            }
            labG.appendChild(S.el("path", {
              d: ptsEp.join(" "), fill: "none", stroke: P.brand, "stroke-width": 2.2
            }));
            S.richText(labG, {
              x: eb.x + 10, y: epY + 44, w: epW - 20, h: 20,
              text: `${eb.lbl}：起点 $s_0$，目标 $\\theta^\\star$ 不变`,
              fontSize: 11.4, weight: 600, color: P.slate, align: "center"
            });
            if (i < 2) {
              const rxSep = eb.x + epW + 19;
              labG.appendChild(S.el("line", {
                x1: rxSep, y1: epY + 4, x2: rxSep, y2: epY + epH - 4,
                stroke: P.muted, "stroke-width": 1.4, "stroke-dasharray": "4 3"
              }));
              S.tex(labG, {
                x: rxSep - 18, y: epY + 18, w: 36, h: 26,
                tex: "\\circlearrowleft", fontSize: 16, color: P.red, align: "center",
                bg: P.redPale, rx: 6
              });
            }
          });
          // 上泳道归位粒子
          const epProg = (sim.streamPhase * 3) % 3;
          const epIdx = Math.floor(epProg);
          const epFrac = epProg - epIdx;
          const labDotX = epBoxes[epIdx].x + 14 + epFrac * (epW - 28);
          labG.appendChild(S.el("circle", {
            cx: labDotX, cy: epY + 24, r: 5.5, fill: P.brand, stroke: P.white, "stroke-width": 1.8
          }));
          S.richText(labG, {
            x: 74, y: 311, w: 728, h: 22,
            text: "实验者可在回合终了任意重置状态并隔离训练与部署；平稳真值下 $\\alpha_t = 1/t$ 逐步消噪且渐近无偏。",
            fontSize: 12.2, weight: 600, color: P.muted
          });

          // 下泳道：永不重置单流（t=40, 80 体制跃迁）(x: 56..820, y: 350..754)
          const stG = S.el("g", { opacity: streamOp });
          g.appendChild(stG);
          const updHot = isFreeze || hKey === "upd";
          stG.appendChild(S.el("rect", {
            x: 56, y: 350, width: 764, height: 404, rx: 12,
            fill: P.white, stroke: updHot ? P.brand : "#CBD5E1",
            "stroke-width": updHot ? 1.8 : 1.25
          }));
          S.richText(stG, {
            x: 74, y: 358, w: 400, h: 24,
            text: "下泳道 · 永不重置单流（旧权重在线延续）",
            fontSize: 13.8, weight: 800, color: P.navy
          });

          // 顶部右对齐图例
          const leg1 = [
            { x: 468, col: P.navy,  dash: true,  tex: "\\theta^\\star(t)" },
            { x: 584, col: P.red,   dash: false, tex: "\\alpha_t=1/t" },
            { x: 702, col: P.brand, dash: false, tex: `\\alpha=${curAlpha.toFixed(2)}` }
          ];
          leg1.forEach(lg => {
            stG.appendChild(S.el("line", {
              x1: lg.x, y1: 370, x2: lg.x + 22, y2: 370,
              stroke: lg.col, "stroke-width": 2.8, "stroke-dasharray": lg.dash ? "5 3" : undefined
            }));
            S.mathLabel(stG, { x: lg.x + 26, y: 370, tex: lg.tex, size: 11.8, color: lg.col, anchor: "start", w: 86, h: 20 });
          });

          const px = 114, py = 398, pw = 682, ph = 232;
          const sx = tVal => px + ((clampVal(tVal, 0, B1_T)) / B1_T) * pw;
          const sy = yVal => py + ph - ((clampVal(yVal, -1.25, 1.25) + 1.25) / 2.50) * ph;

          // 三个体制柔和色带
          stG.appendChild(S.el("rect", { x: sx(0),  y: py, width: sx(40) - sx(0),   height: ph, fill: P.pale, "fill-opacity": 0.45 }));
          stG.appendChild(S.el("rect", { x: sx(40), y: py, width: sx(80) - sx(40),  height: ph, fill: P.goldPale, "fill-opacity": 0.55 }));
          stG.appendChild(S.el("rect", { x: sx(80), y: py, width: sx(120) - sx(80), height: ph, fill: P.tealPale, "fill-opacity": 0.45 }));

          S.richText(stG, { x: sx(20) - 48,  y: py + 4, w: 96, h: 20, text: "体制 I",   fontSize: 11.4, weight: 700, color: P.brand, align: "center" });
          S.richText(stG, { x: sx(60) - 48,  y: py + 4, w: 96, h: 20, text: "体制 II",  fontSize: 11.4, weight: 700, color: P.gold,  align: "center" });
          S.richText(stG, { x: sx(100) - 48, y: py + 4, w: 96, h: 20, text: "体制 III", fontSize: 11.4, weight: 700, color: P.teal,  align: "center" });

          // 网格与坐标轴
          [-1.0, -0.5, 0.0, 0.5, 1.0].forEach(lv => {
            const yy = sy(lv);
            stG.appendChild(S.el("line", {
              x1: px, y1: yy, x2: px + pw, y2: yy,
              stroke: lv === 0 ? P.slate : "#E2E8F0", "stroke-width": lv === 0 ? 1.4 : 1
            }));
            S.mathLabel(stG, { x: px - 10, y: yy, tex: fmtSigned(lv, 1), size: 11.4, color: P.subtle, anchor: "end", w: 42, h: 20 });
          });
          [0, 20, 40, 60, 80, 100, 120].forEach(tv => {
            const xx = sx(tv);
            const isShift = tv === 40 || tv === 80;
            stG.appendChild(S.el("line", {
              x1: xx, y1: py, x2: xx, y2: py + ph,
              stroke: isShift ? P.red : (tv === 0 ? P.slate : "#F1F5F9"),
              "stroke-width": isShift ? 1.8 : (tv === 0 ? 1.5 : 1),
              "stroke-dasharray": isShift ? "6 4" : undefined
            }));
            S.mathLabel(stG, { x: xx, y: py + ph + 14, tex: String(tv), size: 11.4, color: isShift ? P.red : P.subtle, w: 34, h: 18 });
          });
          stG.appendChild(S.el("line", { x1: px, y1: py + ph, x2: px + pw, y2: py + ph, stroke: P.slate, "stroke-width": 1.5 }));

          // 绘制 3 条单流曲线（在 freeze 步按步内进度柔和展开，其余完整呈现）
          const revealFrac = isThumb ? 1.0 : (isFreeze ? clampVal(0.28 + (sim.stepClock / 5.2) * 0.72, 0.28, 1.0) : 1.0);
          const maxK = Math.max(2, Math.floor((B1_T - 1) * revealFrac));

          const mkCurve = pts => pts.slice(0, maxK + 1).map((pt, i) =>
            `${i === 0 ? "M" : "L"} ${sx(pt[0]).toFixed(1)} ${sy(pt[1]).toFixed(1)}`
          ).join(" ");

          stG.appendChild(S.el("path", {
            d: mkCurve(m.truth), fill: "none", stroke: P.navy, "stroke-width": 2.3, "stroke-dasharray": "6 4"
          }));
          stG.appendChild(S.el("path", {
            d: mkCurve(m.avgPts), fill: "none", stroke: P.red, "stroke-width": 2.9, "stroke-linecap": "round"
          }));
          stG.appendChild(S.el("path", {
            d: mkCurve(m.constPts), fill: "none", stroke: P.brand, "stroke-width": 3.2, "stroke-linecap": "round"
          }));

          // 末端指示点
          const lastT = m.truth[maxK][0];
          stG.appendChild(S.el("circle", { cx: sx(lastT), cy: sy(m.avgPts[maxK][1]), r: 4.8, fill: P.red, stroke: P.white, "stroke-width": 1.6 }));
          stG.appendChild(S.el("circle", { cx: sx(lastT), cy: sy(m.constPts[maxK][1]), r: 5.2, fill: P.brand, stroke: P.white, "stroke-width": 1.8 }));

          // 在 t=68 处标示 1/t 冻结警示（当曲线展开过 t=60）
          if (maxK > 60) {
            mathPill(stG, S, {
              x: sx(62), y: sy(m.avgPts[60][1]) - 22, w: 146, h: 24, anchor: "middle",
              text: "$1/t$ 步长趋零冻结", color: P.red, bg: P.redPale, fontSize: 11.4
            });
          }

          S.richText(stG, {
            x: px + pw / 2 - 140, y: 653, w: 280, h: 20,
            text: "持续单流交互步数 $t$（无重置）",
            fontSize: 12.6, weight: 700, color: P.slate, align: "center"
          });

          // 底部三张实时量化对比卡 (y: 682..742)
          const b1Cards = [
            {
              x: 74, w: 234, col: P.red, bg: P.redPale,
              lbl: "变点后 $1/t$ 均方误差",
              val: `\\mathrm{MSE}_{1/t} = ${m.msePostAvg.toFixed(2)}`
            },
            {
              x: 320, w: 234, col: P.brand, bg: P.pale,
              lbl: "变点后恒定 $\\alpha$ 均方误差",
              val: `\\mathrm{MSE}_{\\alpha} = ${m.msePostConst.toFixed(2)}`
            },
            {
              x: 566, w: 236, col: P.teal, bg: P.tealPale,
              lbl: "相对追踪误差压缩比",
              val: `${(m.msePostAvg / Math.max(0.01, m.msePostConst)).toFixed(1)}\\times\\;\\text{更准}`
            }
          ];
          b1Cards.forEach(cd => {
            stG.appendChild(S.el("rect", {
              x: cd.x, y: 682, width: cd.w, height: 60, rx: 9,
              fill: cd.bg, stroke: cd.col, "stroke-opacity": 0.42, "stroke-width": 1.3
            }));
            S.richText(stG, {
              x: cd.x + 6, y: 687, w: cd.w - 12, h: 20,
              text: cd.lbl, fontSize: 11.6, weight: 700, color: P.slate, align: "center"
            });
            S.tex(stG, {
              x: cd.x + 6, y: 710, w: cd.w - 12, h: 26,
              tex: cd.val, fontSize: 14.5, color: cd.col, align: "center"
            });
          });

          /* ---------- 中间轻量分隔线 ---------- */
          g.appendChild(S.el("line", {
            x1: 838, y1: 160, x2: 838, y2: 754, stroke: "#E2E8F0", "stroke-width": 1.2
          }));

          /* ---------- 右侧舞台：指数近因权重核 + α 拖动手柄 + 偏差-方差权衡 (x: 856..1548) ---------- */
          const rg = S.el("g", { opacity: rightOp });
          g.appendChild(rg);

          S.richText(rg, {
            x: 856, y: 156, w: 430, h: 32,
            text: "指数近因权重核与滞后-方差权衡",
            fontSize: 18.0, weight: 800, color: P.navy
          });

          // 可点击切换体制胶囊
          const regimePill = mathPill(rg, S, {
            x: 1548, y: 172, w: 218, h: 28, anchor: "end",
            text: curRegime === "step" ? "体制：阶跃跃迁（点击切换）" : "体制：连续漂移（点击切换）",
            color: P.gold, bg: P.goldPale, fontSize: 12.0, strokeOpacity: 0.75
          });
          S.clickable(regimePill, () => {
            const nextReg = params.regime === "step" ? "drift" : "step";
            params.regime = nextReg;
            sim.userOverride = true;
            syncDockToggle(0, nextReg === "step" ? 0 : 1);
            if (ctx.rerender) ctx.rerender();
          });

          // 上板：指数近因权重分布 w_k = α(1-α)^k vs 等权 1/t (x: 856..1548, y: 196..472)
          const kerHot = isKernel || hKey === "kernel";
          rg.appendChild(S.el("rect", {
            x: 856, y: 196, width: 692, height: 276, rx: 12,
            fill: P.white, stroke: kerHot ? P.teal : "#CBD5E1", "stroke-width": kerHot ? 1.8 : 1.25
          }));
          S.richText(rg, {
            x: 874, y: 204, w: 400, h: 24,
            text: "过去滞后 $k$ 步权重：$w_k = \\alpha(1-\\alpha)^k$ 与等权 $1/t$",
            fontSize: 13.4, weight: 800, color: P.navy
          });
          mathPill(rg, S, {
            x: 1532, y: 216, w: 206, h: 24, anchor: "end",
            tex: `\\tau_{\\mathrm{lag}} \\approx 1/\\alpha = ${m.lagSteps.toFixed(1)}\\;\\text{步}`,
            color: P.teal, bg: P.tealPale, fontSize: 11.8
          });

          const kx = 916, ky = 240, kw = 608, kh = 144;
          const KBARS = 18;
          const yMaxK = 0.52;
          const syK = wv => ky + kh - (clampVal(wv, 0, yMaxK) / yMaxK) * kh;
          const barSlot = kw / KBARS;

          // 柔和阴影标示有效记忆窗口 k <= 1/α
          const effSpanPx = Math.min(kw, (m.lagSteps / KBARS) * kw);
          rg.appendChild(S.el("rect", {
            x: kx, y: ky, width: effSpanPx, height: kh,
            fill: P.tealPale, "fill-opacity": 0.65
          }));

          [0, 0.25, 0.50].forEach(lv => {
            const yy = syK(lv);
            rg.appendChild(S.el("line", {
              x1: kx, y1: yy, x2: kx + kw, y2: yy,
              stroke: lv === 0 ? P.slate : "#E2E8F0", "stroke-width": lv === 0 ? 1.5 : 1
            }));
            S.mathLabel(rg, { x: kx - 8, y: yy, tex: lv.toFixed(2), size: 11.2, color: P.subtle, anchor: "end", w: 42, h: 18 });
          });

          // 绘制指数近因权重柱
          for (let k = 0; k < KBARS; k++) {
            const wk = curAlpha * Math.pow(1 - curAlpha, k);
            const bx = kx + k * barSlot + 4;
            const bw = Math.max(8, barSlot - 8);
            const yTop = syK(wk);
            const bh = Math.max(2, ky + kh - yTop);
            rg.appendChild(S.el("rect", {
              x: bx, y: yTop, width: bw, height: bh, rx: 4,
              fill: k === 0 ? P.teal : P.brand,
              "fill-opacity": clampVal(0.92 - k * 0.032, 0.35, 0.92)
            }));
            if (k % 3 === 0 || k === KBARS - 1) {
              S.mathLabel(rg, {
                x: bx + bw / 2, y: ky + kh + 14,
                tex: String(k), size: 11.0, color: P.subtle, w: 26, h: 18
              });
            }
          }

          // 等权样本平均 1/t (t=100 -> 0.01) 红色参考虚线
          const yUnif = syK(0.01);
          rg.appendChild(S.el("line", {
            x1: kx, y1: yUnif, x2: kx + kw, y2: yUnif,
            stroke: P.red, "stroke-width": 2.0, "stroke-dasharray": "6 4"
          }));
          S.mathLabel(rg, {
            x: kx + kw - 4, y: yUnif - 12,
            tex: "\\text{等权 } 1/t = 0.01\\;(t=100)",
            size: 11.4, color: P.red, anchor: "end", w: 162, h: 20
          });

          // 触觉水平 α 拖轨 (x: 966..1486, y: 440)
          const railX0 = 968, railX1 = 1484, railY = 440;
          const aToX = av => railX0 + ((clampVal(av, 0.02, 0.50) - 0.02) / 0.48) * (railX1 - railX0);
          S.richText(rg, {
            x: 868, y: 428, w: 94, h: 24,
            text: "拖动 $\\alpha$", fontSize: 13.0, weight: 800, color: P.brand, align: "right"
          });
          rg.appendChild(S.el("line", {
            x1: railX0, y1: railY, x2: railX1, y2: railY,
            stroke: "#CBD5E1", "stroke-width": 6, "stroke-linecap": "round"
          }));
          const hxAlpha = aToX(curAlpha);
          rg.appendChild(S.el("line", {
            x1: railX0, y1: railY, x2: hxAlpha, y2: railY,
            stroke: P.brand, "stroke-width": 6, "stroke-linecap": "round"
          }));
          // 标出理论最优 α* 刻度
          const xBestA = aToX(m.bestA);
          rg.appendChild(S.el("line", {
            x1: xBestA, y1: railY - 12, x2: xBestA, y2: railY + 12,
            stroke: P.teal, "stroke-width": 2.0
          }));
          S.mathLabel(rg, { x: xBestA, y: railY - 22, tex: "\\alpha^\\star", size: 11.6, color: P.teal, w: 32, h: 18 });
          S.mathLabel(rg, { x: railX0, y: railY + 18, tex: "0.02", size: 10.8, color: P.subtle, w: 36, h: 16 });
          S.mathLabel(rg, { x: railX1, y: railY + 18, tex: "0.50", size: 10.8, color: P.subtle, w: 36, h: 16 });

          S.draggable(rg, {
            id: "ch21-b1-alpha",
            x: hxAlpha, y: railY, r: 12,
            color: P.brand,
            pulse: !isThumb && (isFree || isKernel),
            ctx,
            onDrag(svgX) {
              const frac = clampVal((svgX - railX0) / (railX1 - railX0), 0, 1);
              const raw = 0.02 + frac * 0.48;
              const snapped = clampVal(Math.round(raw * 50) / 50, 0.02, 0.50);
              params.alpha = snapped;
              sim.dispAlpha = snapped;
              sim.userOverride = true;
              syncDockSlider(0, snapped, snapped.toFixed(2));
            }
          });
          S.mathLabel(rg, {
            x: 1516, y: railY, tex: curAlpha.toFixed(2),
            size: 13.0, color: P.brand, anchor: "middle", w: 50, h: 24,
            bg: P.pale, border: P.brand, rx: 6
          });

          // 下板：追踪滞后 vs 稳态噪声方差权衡曲线 (x: 856..1548, y: 486..754)
          const tvHot = isKernel || hKey === "lag" || hKey === "var";
          rg.appendChild(S.el("rect", {
            x: 856, y: 486, width: 692, height: 268, rx: 12,
            fill: P.white, stroke: tvHot ? P.gold : "#CBD5E1", "stroke-width": tvHot ? 1.8 : 1.25
          }));
          S.richText(rg, {
            x: 874, y: 494, w: 330, h: 24,
            text: "滞后偏置 vs 稳态方差 U 形权衡",
            fontSize: 13.4, weight: 800, color: P.navy
          });

          const legT = [
            { x: 1188, col: P.gold,  dash: true,  txt: "滞后项" },
            { x: 1296, col: P.teal,  dash: false, txt: "方差项" },
            { x: 1404, col: P.brand, dash: false, txt: "综合误差" }
          ];
          legT.forEach(lt => {
            rg.appendChild(S.el("line", {
              x1: lt.x, y1: 506, x2: lt.x + 20, y2: 506,
              stroke: lt.col, "stroke-width": 2.6, "stroke-dasharray": lt.dash ? "5 3" : undefined
            }));
            S.richText(rg, { x: lt.x + 24, y: 496, w: 74, h: 20, text: lt.txt, fontSize: 11.4, weight: 700, color: lt.col });
          });

          const tx = 918, ty = 526, tw = 602, th = 132;
          const yMaxTr = Math.max(0.45, Math.min(1.4, m.tradeTot[3][1] * 1.15));
          const sxA = av => tx + ((clampVal(av, 0.02, 0.50) - 0.02) / 0.48) * tw;
          const syTr = ev => ty + th - (clampVal(ev, 0, yMaxTr) / yMaxTr) * th;

          [0, yMaxTr * 0.5, yMaxTr].forEach((lv, idx) => {
            const yy = syTr(lv);
            rg.appendChild(S.el("line", {
              x1: tx, y1: yy, x2: tx + tw, y2: yy,
              stroke: idx === 0 ? P.slate : "#E2E8F0", "stroke-width": idx === 0 ? 1.5 : 1
            }));
            S.mathLabel(rg, { x: tx - 8, y: yy, tex: lv.toFixed(2), size: 11.0, color: P.subtle, anchor: "end", w: 42, h: 18 });
          });
          [0.05, 0.15, 0.25, 0.35, 0.45].forEach(av => {
            const xx = sxA(av);
            rg.appendChild(S.el("line", { x1: xx, y1: ty, x2: xx, y2: ty + th, stroke: "#F1F5F9", "stroke-width": 1 }));
            S.mathLabel(rg, { x: xx, y: ty + th + 13, tex: av.toFixed(2), size: 11.0, color: P.subtle, w: 36, h: 18 });
          });
          rg.appendChild(S.el("line", { x1: tx, y1: ty, x2: tx, y2: ty + th, stroke: P.slate, "stroke-width": 1.5 }));

          const mkTr = pts => pts.map((pt, i) =>
            `${i === 0 ? "M" : "L"} ${sxA(pt[0]).toFixed(1)} ${syTr(pt[1]).toFixed(1)}`
          ).join(" ");

          rg.appendChild(S.el("path", { d: mkTr(m.tradeLag), fill: "none", stroke: P.gold, "stroke-width": 2.2, "stroke-dasharray": "5 4" }));
          rg.appendChild(S.el("path", { d: mkTr(m.tradeVar), fill: "none", stroke: P.teal, "stroke-width": 2.4 }));
          rg.appendChild(S.el("path", { d: mkTr(m.tradeTot), fill: "none", stroke: P.brand, "stroke-width": 3.0 }));

          // 最优 α* 标记点
          rg.appendChild(S.el("circle", {
            cx: sxA(m.bestA), cy: syTr(m.bestTot), r: 6.0, fill: P.teal, stroke: P.white, "stroke-width": 2
          }));
          S.mathLabel(rg, {
            x: sxA(m.bestA), y: Math.max(ty + 14, syTr(m.bestTot) - 16),
            tex: `\\alpha^\\star\\approx ${m.bestA.toFixed(2)}`,
            size: 11.4, color: P.teal, w: 86, h: 18, bg: "rgba(255,255,255,0.92)", rx: 4
          });

          // 当前 α 竖线与读数圆点
          const curAx = sxA(curAlpha);
          rg.appendChild(S.el("line", {
            x1: curAx, y1: ty, x2: curAx, y2: ty + th,
            stroke: P.brand, "stroke-width": 1.6, "stroke-dasharray": "4 3"
          }));
          rg.appendChild(S.el("circle", {
            cx: curAx, cy: syTr(m.curTotErr), r: 5.5, fill: P.brand, stroke: P.white, "stroke-width": 1.8
          }));

          // 底部两张实时数值卡（追踪滞后 & 稳态方差）(y: 686..744)
          const rCards = [
            {
              x: 874, w: 320, col: P.gold, bg: P.goldPale,
              hot: hKey === "lag",
              tex: `\\tau_{\\mathrm{lag}} \\approx \\frac{1}{\\alpha} = ${m.lagSteps.toFixed(1)}\\;\\text{步}`
            },
            {
              x: 1212, w: 320, col: P.teal, bg: P.tealPale,
              hot: hKey === "var",
              tex: `\\mathrm{Var}_\\infty = \\frac{\\alpha}{2-\\alpha}\\sigma^2 = ${m.varSteady.toFixed(4)}`
            }
          ];
          rCards.forEach(rc => {
            rg.appendChild(S.el("rect", {
              x: rc.x, y: 686, width: rc.w, height: 56, rx: 9,
              fill: rc.bg, stroke: rc.col, "stroke-opacity": rc.hot ? 0.95 : 0.45,
              "stroke-width": rc.hot ? 2.0 : 1.3
            }));
            S.tex(rg, {
              x: rc.x + 8, y: 692, w: rc.w - 16, h: 44,
              tex: rc.tex, fontSize: 15.0, color: rc.col, align: "center"
            });
          });

          /* ---------- 底部联动 KaTeX 公式条 (y: 772..832) ---------- */
          S.linkedEq(g, {
            x: 56, y: 772, w: 1492, h: 60, fontSize: 15.6, ctx,
            tokens: [
              { tex: "Q_{t+1} = (1-\\alpha)Q_t + \\alpha R_{t+1}", key: "upd", color: P.brand, bg: P.pale, w: 288 },
              { tex: "=", w: 24 },
              { tex: "(1-\\alpha)^t Q_0 + \\sum_{k=0}^{t-1}\\alpha(1-\\alpha)^k R_{t-k}", key: "kernel", color: P.teal, bg: P.tealPale, w: 374 },
              { text: "·", w: 24 },
              { tex: "\\tau_{\\mathrm{lag}} \\approx \\frac{1}{\\alpha}", key: "lag", color: P.gold, bg: P.goldPale, w: 112 },
              { text: "·", w: 24 },
              { tex: "\\mathrm{Var}_\\infty = \\frac{\\alpha}{2-\\alpha}\\sigma^2", key: "var", color: P.navy, bg: "#F1F5F9", w: 168 }
            ]
          });
        }
      },

      /* ====================================================================
         节拍 2（算法）：非平稳流追踪与选项模型在线重规划仿真器
         ==================================================================== */
      {
        tag: "算法",
        shortTitle: "选项模型在线重规划",
        title: "非平稳流追踪与选项模型在线重规划仿真器",
        core: "通道切换后无模型 $\\mathrm{TD}$ 须逐格重走，单步 $\\mathrm{Dyna}$ 逐跳传播，选项模型凭跨步宏边数次扫描即完成改道",
        caption: "在双室走廊迷宫上实时比较无规划 TD、单步 Dyna 与选项模型重规划：两次通道翻转后，选项模型仅刷新受损宏边并在数次扫描内重路由整室价值，显著压低恢复时滞 $\\tau_{\\mathrm{rec}}$ 与累计遗憾。",
        steps: [
          {
            short: "体制 I 稳态运行：三法共享初始基线",
            focus: "steady",
            duration: 6.8,
            caption: "先看左侧双室走廊迷宫（北门 $D_N$ 畅通、南门 $D_S$ 封堵）。三类学习器均从相同起点 $S$ 出发沿北通道抵达目标 $G$（最短 $10$ 步得 $+1$，到站后无缝续跑）。观察选项模型用四条跨步宏边把 $35$ 格网格压缩为紧凑门站图。",
            onEnter(sim, params) {
              Object.assign(sim, createBeat2Sim(params));
              sim.userOverride = false;
              sim.stepClock = 0;
              params.view = "option";
              syncDockToggle(0, 0);
            }
          },
          {
            short: "首次翻转（$t=60$）：北门封堵、南门开启",
            focus: "flip1",
            duration: 7.2,
            caption: "第 $60$ 步环境无通知翻转通道：北门封堵、南门开启。无规划 $\\mathrm{TD}$（红虚线）必须逐格碰撞试错来消退北路旧值；单步 $\\mathrm{Dyna}$（蓝线）借助模型逐格回传；选项模型（青线）撞门后立刻更新北宏边，借未受损的右室宏边 $o_{\\mathrm{S}2}$ 数次扫描即完成改道。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              while (sim.t < 58) advanceBeat2Once(sim, params);
            }
          },
          {
            short: "二次翻转（$t=160$）：恢复时滞与遗憾分化",
            focus: "flip2",
            duration: 7.2,
            caption: "推进至第 $160$ 步发生第二次通道翻转：聚焦右侧累计奖励与累计遗憾曲线，可见选项模型每次变点后恢复时滞 $\\tau_{\\mathrm{rec}}$ 最短、累计遗憾斜率近乎平坦，单步 $\\mathrm{Dyna}$ 居中，无规划 $\\mathrm{TD}$ 遗憾持续阶梯爬升。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              while (sim.t < 156) advanceBeat2Once(sim, params);
            }
          },
          {
            short: "点击翻转通道并调节规划预算 $N_p$ 与 $\\alpha_m$",
            focus: "free",
            duration: 6.8,
            caption: "自由实验模式：随时点击迷宫上方「立即翻转环境通道」按钮（或直接点击南北门格）触发突发变点，切换三种视图热力图，并调节后台规划预算 $N_p$ 与模型步长 $\\alpha_m$ 观察实时响应。",
            onEnter(sim) {
              sim.userOverride = true;
              sim.stepClock = 0;
            }
          }
        ],
        controls: [
          {
            id: "np",
            type: "slider",
            label: "规划预算 $N_p$",
            min: 1, max: 12, step: 1, default: 6,
            format: v => `${v} 扫/步`
          },
          {
            id: "alphaM",
            type: "slider",
            label: "模型步长 $\\alpha_m$",
            min: 0.10, max: 0.60, step: 0.05, default: 0.35,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "view",
            type: "toggle",
            label: "迷宫视图",
            options: [
              { value: "option", label: "选项重规划" },
              { value: "dyna", label: "单步 Dyna" },
              { value: "mf", label: "无规划 TD" }
            ],
            default: "option"
          },
          {
            id: "flipNow",
            type: "button",
            label: "立即翻转环境通道",
            tone: "gold",
            onClick: (p, sim, h) => {
              if (sim) {
                sim.userOverride = true;
                triggerBeat2Flip(sim, true);
              }
              h.rerender();
            }
          },
          {
            id: "resetMaze",
            type: "button",
            label: "重置仿真",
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
            sim.stepAcc += safeDt;
            // 平静推进：约每秒 11 步，全生命期 260 步在 3 个引导步内从容走完
            const interval = 0.092;
            while (sim.stepAcc >= interval && sim.t < B2_MAX_T) {
              sim.stepAcc -= interval;
              advanceBeat2Once(sim, params);
            }
          },
          onParamChange(sim, key, params) {
            if (!sim) return;
            if (key === "np" || key === "alphaM") {
              const targetT = Math.max(80, sim.t);
              Object.assign(sim, createBeat2Sim(params));
              while (sim.t < targetT) advanceBeat2Once(sim, params);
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
            while (sim.t < 210) advanceBeat2Once(sim, params);
          }
          const stepFocus = isThumb ? "free" : (ctx.stepFocus || "free");
          const hKey = ctx.hoverKey || null;
          const viewMode = params.view || "option";
          const Np = clampVal(Math.round(params.np || 6), 1, 12);

          const isFlip2 = stepFocus === "flip2";
          const leftOp = isFlip2 ? 0.72 : 1.0;

          /* ---------- 左侧开放舞台：5x7 非平稳双室走廊迷宫 + 选项宏边 + 预算条 (x: 56..836) ---------- */
          const lg = S.el("g", { opacity: leftOp });
          g.appendChild(lg);

          S.richText(lg, {
            x: 56, y: 156, w: 390, h: 32,
            text: "非平稳双室走廊迷宫与宏边重规划",
            fontSize: 18.0, weight: 800, color: P.navy
          });

          mathPill(lg, S, {
            x: 660, y: 172, w: 184, h: 28, anchor: "end",
            text: sim.regime === 0 ? "体制 I：北门畅通" : "体制 II：南门畅通",
            color: sim.regime === 0 ? P.brand : P.teal,
            bg: sim.regime === 0 ? P.pale : P.tealPale,
            fontSize: 12.2
          });

          // 舞台内直接可点击「立即翻转环境通道」按钮
          const flipBtn = mathPill(lg, S, {
            x: 836, y: 172, w: 164, h: 28, anchor: "end",
            text: "立即翻转环境通道",
            color: P.white, bg: P.gold, fontSize: 12.2, strokeOpacity: 0
          });
          S.clickable(flipBtn, () => {
            sim.userOverride = true;
            triggerBeat2Flip(sim, true);
            if (ctx.rerender) ctx.rerender();
          });

          // 三法视图切换胶囊条 (y: 196..226)
          const tabs = [
            { id: "option", idx: 0, label: "选项模型重规划（宏边）", col: P.teal,  bg: P.tealPale, x: 56,  w: 254 },
            { id: "dyna",   idx: 1, label: "单步世界模型 Dyna",     col: P.brand, bg: P.pale,     x: 320, w: 250 },
            { id: "mf",     idx: 2, label: "无规划模型自由 TD",     col: P.red,   bg: P.redPale,  x: 580, w: 256 }
          ];
          tabs.forEach(tb => {
            const active = viewMode === tb.id;
            const tg = S.el("g");
            tg.appendChild(S.el("rect", {
              x: tb.x, y: 196, width: tb.w, height: 30, rx: 8,
              fill: active ? tb.bg : "#F8FAFC",
              stroke: active ? tb.col : "#CBD5E1",
              "stroke-width": active ? 2.0 : 1.1
            }));
            S.richText(tg, {
              x: tb.x + 6, y: 202, w: tb.w - 12, h: 20,
              text: tb.label, fontSize: 12.4, weight: active ? 800 : 600,
              color: active ? tb.col : P.muted, align: "center"
            });
            S.clickable(tg, () => {
              params.view = tb.id;
              syncDockToggle(0, tb.idx);
              if (ctx.rerender) ctx.rerender();
            });
            lg.appendChild(tg);
          });

          // 迷宫底板 (x: 56..836, y: 236..592)
          lg.appendChild(S.el("rect", {
            x: 56, y: 236, width: 780, height: 356, rx: 12,
            fill: "#F8FAFC", stroke: (hKey === "qplan" || hKey === "mupd") ? P.teal : "#CBD5E1",
            "stroke-width": (hKey === "qplan" || hKey === "mupd") ? 1.8 : 1.25
          }));

          const cellW = 90, cellH = 60;
          const mx0 = 131, my0 = 268; // 7*90=630 -> x:131..761, 5*60=300 -> y:268..568
          S.richText(lg, { x: mx0, y: 243, w: 270, h: 20, text: "左室（出发区 $S$）", fontSize: 12.2, weight: 700, color: P.slate, align: "center" });
          S.richText(lg, { x: mx0 + 270, y: 243, w: 90, h: 20, text: "门墙", fontSize: 12.2, weight: 800, color: P.gold, align: "center" });
          S.richText(lg, { x: mx0 + 360, y: 243, w: 270, h: 20, text: "右室（目标区 $G$）", fontSize: 12.2, weight: 700, color: P.slate, align: "center" });

          const activeQ = viewMode === "mf" ? sim.qMF : sim.qDy;
          const bestOptLeft = sim.qOpt[0] >= sim.qOpt[1] ? 0 : 1;

          for (let r = 0; r < B2_ROWS; r++) {
            for (let c = 0; c < B2_COLS; c++) {
              const cx = mx0 + c * cellW;
              const cy = my0 + r * cellH;
              const sIdx = b2Sid(r, c);
              const isPerm = b2IsPermWall(r, c);
              const isGateN = r === B2_DN[0] && c === B2_DN[1];
              const isGateS = r === B2_DS[0] && c === B2_DS[1];
              const isWallNow = b2IsWall(r, c, sim.regime);
              const isStart = r === B2_S[0] && c === B2_S[1];
              const isGoal = r === B2_G[0] && c === B2_G[1];

              let fill = P.white;
              if (isPerm) {
                fill = "#334155";
              } else if (isWallNow) {
                fill = P.redPale;
              } else if (isStart) {
                fill = P.goldPale;
              } else if (isGoal) {
                fill = P.greenPale;
              } else if (isGateN || isGateS) {
                fill = P.tealPale;
              } else if (viewMode === "option") {
                // 选项视图：按当前规划通道高亮对应半区走廊价值
                const onNorthCorridor = (c < 3 && r <= 2) || (c > 3 && r <= 2);
                const onSouthCorridor = (c < 3 && r >= 2) || (c > 3 && r >= 2);
                const activeCor = bestOptLeft === 0 ? onNorthCorridor : onSouthCorridor;
                const intensity = activeCor ? (0.10 + (c / 6) * 0.24) : 0.04;
                fill = `rgba(15,118,110,${intensity.toFixed(2)})`;
              } else {
                const vCell = Math.max(...activeQ[sIdx]);
                const norm = clampVal(vCell, 0, 1.0);
                fill = viewMode === "dyna"
                  ? `rgba(30,64,175,${(0.05 + norm * 0.36).toFixed(2)})`
                  : `rgba(185,28,28,${(0.05 + norm * 0.32).toFixed(2)})`;
              }

              const cellG = S.el("g");
              cellG.appendChild(S.el("rect", {
                x: cx, y: cy, width: cellW, height: cellH,
                fill,
                stroke: (isGateN || isGateS) ? (isWallNow ? P.red : P.teal) : "#94A3B8",
                "stroke-width": (isGateN || isGateS) ? 2.4 : 1.0
              }));

              if (isGateN || isGateS) {
                if (isWallNow) {
                  // 封堵斜纹线
                  cellG.appendChild(S.el("line", { x1: cx + 10, y1: cy + 10, x2: cx + cellW - 10, y2: cy + cellH - 10, stroke: P.red, "stroke-width": 2.4, opacity: 0.7 }));
                  cellG.appendChild(S.el("line", { x1: cx + cellW - 10, y1: cy + 10, x2: cx + 10, y2: cy + cellH - 10, stroke: P.red, "stroke-width": 2.4, opacity: 0.7 }));
                }
                S.richText(cellG, {
                  x: cx + 4, y: cy + 18, w: cellW - 8, h: 24,
                  text: isGateN
                    ? (isWallNow ? "$D_N$ 封堵" : "$D_N$ 畅通")
                    : (isWallNow ? "$D_S$ 封堵" : "$D_S$ 畅通"),
                  fontSize: 12.2, weight: 800, color: isWallNow ? P.red : P.teal, align: "center"
                });
                S.clickable(cellG, () => {
                  sim.userOverride = true;
                  triggerBeat2Flip(sim, true);
                  if (ctx.rerender) ctx.rerender();
                });
              } else if (isStart) {
                S.tex(cellG, { x: cx + 4, y: cy + 12, w: cellW - 8, h: 34, tex: "S", fontSize: 18, color: P.gold, align: "center" });
              } else if (isGoal) {
                S.tex(cellG, { x: cx + 4, y: cy + 6, w: cellW - 8, h: 26, tex: "G", fontSize: 17.5, color: P.green, align: "center" });
                S.tex(cellG, { x: cx + 4, y: cy + 32, w: cellW - 8, h: 20, tex: "+1", fontSize: 12.5, color: P.green, align: "center" });
              } else if (!isPerm && viewMode !== "option") {
                // 单步 Dyna / 无规划 TD：展示单格价值与贪心箭头
                const rowQ = activeQ[sIdx];
                let bestA = 0, bestV = -1e9;
                for (let a = 0; a < 4; a++) {
                  if (sim.mDy[sIdx][a].valid && rowQ[a] > bestV) {
                    bestV = rowQ[a];
                    bestA = a;
                  }
                }
                S.tex(cellG, {
                  x: cx + 4, y: cy + 8, w: cellW - 26, h: 22,
                  tex: Math.max(0, bestV).toFixed(2),
                  fontSize: 11.4, color: P.navy, align: "left"
                });
                cellG.appendChild(S.el("text", {
                  x: cx + cellW - 18, y: cy + cellH - 14,
                  fill: viewMode === "dyna" ? P.brand : P.red,
                  "font-size": 17, "font-weight": 800, "text-anchor": "middle"
                }, B2_ARROWS[bestA]));
              }
              lg.appendChild(cellG);
            }
          }

          // 若处于选项模型视图，叠加四条跨步选项宏边弧线与实时持时读数
          if (viewMode === "option") {
            const cellCenter = ([r, c]) => [mx0 + (c + 0.5) * cellW, my0 + (r + 0.5) * cellH];
            const ptS = cellCenter(B2_S);
            const ptDN = cellCenter(B2_DN);
            const ptDS = cellCenter(B2_DS);
            const ptG = cellCenter(B2_G);

            const macroArcs = [
              {
                oi: 0, p1: ptS, p2: ptDN, q: [mx0 + 0.9 * cellW, my0 + 0.55 * cellH],
                lx: mx0 + 1.45 * cellW, ly: my0 + 1.05 * cellH, active: bestOptLeft === 0
              },
              {
                oi: 1, p1: ptS, p2: ptDS, q: [mx0 + 0.9 * cellW, my0 + 4.45 * cellH],
                lx: mx0 + 1.45 * cellW, ly: my0 + 3.95 * cellH, active: bestOptLeft === 1
              },
              {
                oi: 2, p1: ptDN, p2: ptG, q: [mx0 + 6.1 * cellW, my0 + 0.55 * cellH],
                lx: mx0 + 5.55 * cellW, ly: my0 + 1.05 * cellH, active: bestOptLeft === 0
              },
              {
                oi: 3, p1: ptDS, p2: ptG, q: [mx0 + 6.1 * cellW, my0 + 4.45 * cellH],
                lx: mx0 + 5.55 * cellW, ly: my0 + 3.95 * cellH, active: bestOptLeft === 1
              }
            ];

            macroArcs.forEach(ma => {
              const mod = sim.optMod[ma.oi];
              const isBroken = mod.pSucc < 0.45;
              const col = isBroken ? P.red : (ma.active ? P.teal : "#94A3B8");
              const mkr = isBroken ? "arr-red" : (ma.active ? "arr-teal" : "arr-muted");
              lg.appendChild(S.el("path", {
                d: `M ${ma.p1[0]} ${ma.p1[1]} Q ${ma.q[0]} ${ma.q[1]} ${ma.p2[0]} ${ma.p2[1]}`,
                fill: "none", stroke: col,
                "stroke-width": ma.active ? 3.8 : 2.2,
                "stroke-dasharray": isBroken ? "6 4" : undefined,
                "marker-end": `url(#${mkr})`,
                opacity: ma.active ? 0.96 : 0.65
              }));
              S.mathLabel(lg, {
                x: ma.lx, y: ma.ly,
                tex: `${B2_OPT_DEFS[ma.oi].labelTex}:\\;\\hat{\\ell}=${mod.lHat.toFixed(1)}`,
                size: 11.2, color: col, w: 94, h: 22,
                bg: "rgba(255,255,255,0.94)", border: col, rx: 6
              });
            });
          }

          // 当前被查看智能体的实时位置圆点
          const agPos = viewMode === "option"
            ? sim.opPos
            : (viewMode === "dyna" ? b2Pos(sim.sDy) : b2Pos(sim.sMF));
          const agCol = viewMode === "option" ? P.teal : (viewMode === "dyna" ? P.brand : P.red);
          lg.appendChild(S.el("circle", {
            cx: mx0 + (agPos[1] + 0.5) * cellW,
            cy: my0 + (agPos[0] + 0.5) * cellH,
            r: 13, fill: agCol, stroke: P.white, "stroke-width": 3, filter: "url(#rlm-shadow)"
          }));

          // 底部：实时算力预算分配条 & 三法恢复时滞对比卡 (x: 56..836, y: 604..754)
          lg.appendChild(S.el("rect", {
            x: 56, y: 604, width: 780, height: 150, rx: 12,
            fill: P.white, stroke: "#CBD5E1", "stroke-width": 1.25
          }));

          // 算力预算条
          S.richText(lg, {
            x: 74, y: 613, w: 260, h: 22,
            text: `每步更新预算切分（$1$ 实步 + $N_p=${Np}$ 后台扫描）`,
            fontSize: 12.2, weight: 700, color: P.navy
          });
          const barX = 352, barY = 616, barW = 466, barH = 18;
          const realFrac = 1 / (1 + Np);
          const realW = Math.max(46, barW * realFrac);
          lg.appendChild(S.el("rect", { x: barX, y: barY, width: barW, height: barH, rx: 6, fill: P.tealPale, stroke: P.teal, "stroke-opacity": 0.45 }));
          lg.appendChild(S.el("rect", { x: barX, y: barY, width: realW, height: barH, rx: 6, fill: P.gold }));
          S.richText(lg, {
            x: barX + 4, y: barY - 1, w: realW - 8, h: 18,
            text: "实步", fontSize: 10.6, weight: 700, color: P.white, align: "center"
          });
          S.richText(lg, {
            x: barX + realW + 6, y: barY - 1, w: barW - realW - 12, h: 18,
            text: `后台扫描 $N_p=${Np}$：单步跨 $1$ 格 vs 选项跨 $5$ 格宏边`,
            fontSize: 11.2, weight: 700, color: P.teal, align: "center"
          });

          // 三张实时对比卡（取历次变点平均恢复时滞 τ_rec，诚实计入未恢复窗口）
          const fmtRec = (hist, curRec) => {
            if (sim.lastFlipT < 0 && hist.length === 0) return "\\text{稳态}";
            const samples = hist.slice();
            if (curRec !== null) {
              samples.push(curRec);
              const avg = samples.reduce((a, b) => a + b, 0) / samples.length;
              return `${avg.toFixed(0)}\\;\\text{步}`;
            }
            const curWait = Math.max(1, sim.t - sim.lastFlipT);
            if (samples.length === 0) return `> ${curWait}\\;\\text{步}`;
            const avg = (samples.reduce((a, b) => a + b, 0) + curWait) / (samples.length + 1);
            return `> ${avg.toFixed(0)}\\;\\text{步}`;
          };
          const sumCards = [
            { x: 74,  col: P.teal,  bg: P.tealPale, title: "选项模型重规划", rew: sim.rewOp, rec: fmtRec(sim.recHistOp, sim.recOp) },
            { x: 326, col: P.brand, bg: P.pale,     title: "单步 Dyna",      rew: sim.rewDy, rec: fmtRec(sim.recHistDy, sim.recDy) },
            { x: 578, col: P.red,   bg: P.redPale,  title: "无规划 TD",      rew: sim.rewMF, rec: fmtRec(sim.recHistMF, sim.recMF) }
          ];
          sumCards.forEach(sc => {
            lg.appendChild(S.el("rect", {
              x: sc.x, y: 646, width: 240, height: 96, rx: 10,
              fill: sc.bg, stroke: sc.col, "stroke-opacity": 0.48, "stroke-width": 1.4
            }));
            S.richText(lg, {
              x: sc.x + 8, y: 653, w: 224, h: 20,
              text: sc.title, fontSize: 13.0, weight: 800, color: sc.col, align: "center"
            });
            S.tex(lg, {
              x: sc.x + 8, y: 678, w: 224, h: 24,
              tex: `\\textstyle\\sum R_t = ${sc.rew.toFixed(0)}`,
              fontSize: 14.4, color: P.navy, align: "center"
            });
            S.tex(lg, {
              x: sc.x + 8, y: 708, w: 224, h: 24,
              tex: `\\tau_{\\mathrm{rec}}:\\;${sc.rec}`,
              fontSize: 12.6, color: sc.col, align: "center"
            });
          });

          /* ---------- 中间轻量分隔线 ---------- */
          g.appendChild(S.el("line", {
            x1: 852, y1: 160, x2: 852, y2: 754, stroke: "#E2E8F0", "stroke-width": 1.2
          }));

          /* ---------- 右侧开放舞台：双曲线实时追踪（累计奖励 + 累计遗憾）(x: 868..1548) ---------- */
          S.richText(g, {
            x: 868, y: 156, w: 460, h: 32,
            text: "双变点恢复曲线与累计遗憾对比",
            fontSize: 18.0, weight: 800, color: P.navy
          });
          mathPill(g, S, {
            x: 1548, y: 172, w: 172, h: 28, anchor: "end",
            tex: `t = ${sim.t} / ${B2_MAX_T}`,
            color: P.brand, bg: P.pale, fontSize: 12.6
          });

          const latest = sim.hist[sim.hist.length - 1];

          // 上图：全生命期累计奖励 Σ R_t (x: 868..1548, y: 196..468)
          g.appendChild(S.el("rect", {
            x: 868, y: 196, width: 680, height: 272, rx: 12,
            fill: P.white, stroke: "#CBD5E1", "stroke-width": 1.25
          }));
          S.richText(g, {
            x: 886, y: 204, w: 300, h: 24,
            text: "累计全生命期奖励 $\\sum_{k=1}^t R_k$",
            fontSize: 13.4, weight: 800, color: P.navy
          });
          const leg2 = [
            { x: 1184, col: P.teal,  dash: false, txt: "选项重规划" },
            { x: 1308, col: P.brand, dash: false, txt: "单步 Dyna" },
            { x: 1424, col: P.red,   dash: true,  txt: "无规划 TD" }
          ];
          leg2.forEach(lt => {
            g.appendChild(S.el("line", {
              x1: lt.x, y1: 216, x2: lt.x + 20, y2: 216,
              stroke: lt.col, "stroke-width": 2.8, "stroke-dasharray": lt.dash ? "5 3" : undefined
            }));
            S.richText(g, { x: lt.x + 24, y: 206, w: 88, h: 20, text: lt.txt, fontSize: 11.4, weight: 700, color: lt.col });
          });

          const r1x = 928, r1y = 240, r1w = 598, r1h = 186;
          const sx2 = tv => r1x + (clampVal(tv, 0, B2_MAX_T) / B2_MAX_T) * r1w;
          const yMaxRew = 28;
          const syRew = rv => r1y + r1h - (clampVal(rv, 0, yMaxRew) / yMaxRew) * r1h;

          [0, 7, 14, 21, 28].forEach(lv => {
            const yy = syRew(lv);
            g.appendChild(S.el("line", {
              x1: r1x, y1: yy, x2: r1x + r1w, y2: yy,
              stroke: lv === 0 ? P.slate : "#E2E8F0", "stroke-width": lv === 0 ? 1.5 : 1
            }));
            S.mathLabel(g, { x: r1x - 8, y: yy, tex: String(lv), size: 11.2, color: P.subtle, anchor: "end", w: 34, h: 18 });
          });
          [0, 60, 120, 160, 220, 260].forEach(tv => {
            const xx = sx2(tv);
            g.appendChild(S.el("line", { x1: xx, y1: r1y, x2: xx, y2: r1y + r1h, stroke: tv === 0 ? P.slate : "#F1F5F9", "stroke-width": tv === 0 ? 1.5 : 1 }));
            S.mathLabel(g, { x: xx, y: r1y + r1h + 14, tex: String(tv), size: 11.0, color: P.subtle, w: 34, h: 18 });
          });

          // 理论最优上界虚线 r* t = 0.10 t
          g.appendChild(S.el("line", {
            x1: sx2(0), y1: syRew(0), x2: sx2(B2_MAX_T), y2: syRew(B2_MAX_T * B2_OPT_RATE),
            stroke: P.gold, "stroke-width": 1.6, "stroke-dasharray": "6 4", opacity: 0.75
          }));
          S.mathLabel(g, { x: sx2(B2_MAX_T) - 4, y: syRew(B2_MAX_T * B2_OPT_RATE) - 10, tex: "r^\\star t", size: 11.6, color: P.gold, anchor: "end", w: 42, h: 18 });

          // 变点竖线
          sim.flipLog.forEach((fl, fi) => {
            const fx = sx2(fl.t);
            g.appendChild(S.el("line", {
              x1: fx, y1: r1y, x2: fx, y2: r1y + r1h,
              stroke: P.red, "stroke-width": 1.7, "stroke-dasharray": "5 4", opacity: 0.78
            }));
            if (fi < 3) {
              S.richText(g, { x: fx + 4, y: r1y + 3, w: 68, h: 18, text: `翻转 ${fi + 1}`, fontSize: 10.8, weight: 700, color: P.red });
            }
          });

          const mkH = (key, syFn) => sim.hist.map((pt, i) =>
            `${i === 0 ? "M" : "L"} ${sx2(pt.t).toFixed(1)} ${syFn(pt[key]).toFixed(1)}`
          ).join(" ");

          g.appendChild(S.el("path", { d: mkH("rewMF", syRew), fill: "none", stroke: P.red,   "stroke-width": 2.6, "stroke-dasharray": "6 4" }));
          g.appendChild(S.el("path", { d: mkH("rewDy", syRew), fill: "none", stroke: P.brand, "stroke-width": 2.8 }));
          g.appendChild(S.el("path", { d: mkH("rewOp", syRew), fill: "none", stroke: P.teal,  "stroke-width": 3.4 }));

          g.appendChild(S.el("circle", { cx: sx2(latest.t), cy: syRew(latest.rewMF), r: 4.2, fill: P.red,   stroke: P.white, "stroke-width": 1.5 }));
          g.appendChild(S.el("circle", { cx: sx2(latest.t), cy: syRew(latest.rewDy), r: 4.4, fill: P.brand, stroke: P.white, "stroke-width": 1.5 }));
          g.appendChild(S.el("circle", { cx: sx2(latest.t), cy: syRew(latest.rewOp), r: 5.0, fill: P.teal,  stroke: P.white, "stroke-width": 1.8 }));

          // 下图：累计遗憾 Regret_t = r* t - Σ R_k (x: 868..1548, y: 482..754)
          g.appendChild(S.el("rect", {
            x: 868, y: 482, width: 680, height: 272, rx: 12,
            fill: P.white, stroke: isFlip2 ? P.teal : "#CBD5E1", "stroke-width": isFlip2 ? 1.8 : 1.25
          }));
          S.richText(g, {
            x: 886, y: 490, w: 390, h: 24,
            text: "累计遗憾 $\\mathrm{Regret}_t = r^\\star t - \\sum_{k=1}^t R_k$（越低越优）",
            fontSize: 13.4, weight: 800, color: P.navy
          });
          mathPill(g, S, {
            x: 1532, y: 502, w: 196, h: 24, anchor: "end",
            tex: `\\text{选项遗憾 } ${latest.regOp.toFixed(1)}\\;\\text{vs}\\;\\mathrm{TD}\\;${latest.regMF.toFixed(1)}`,
            color: P.teal, bg: P.tealPale, fontSize: 11.4
          });

          const r2y = 526, r2h = 180;
          const yMaxReg = 16;
          const syReg = rgv => r2y + r2h - (clampVal(rgv, 0, yMaxReg) / yMaxReg) * r2h;

          [0, 4, 8, 12, 16].forEach(lv => {
            const yy = syReg(lv);
            g.appendChild(S.el("line", {
              x1: r1x, y1: yy, x2: r1x + r1w, y2: yy,
              stroke: lv === 0 ? P.slate : "#E2E8F0", "stroke-width": lv === 0 ? 1.5 : 1
            }));
            S.mathLabel(g, { x: r1x - 8, y: yy, tex: String(lv), size: 11.2, color: P.subtle, anchor: "end", w: 34, h: 18 });
          });
          [0, 60, 120, 160, 220, 260].forEach(tv => {
            const xx = sx2(tv);
            g.appendChild(S.el("line", { x1: xx, y1: r2y, x2: xx, y2: r2y + r2h, stroke: tv === 0 ? P.slate : "#F1F5F9", "stroke-width": tv === 0 ? 1.5 : 1 }));
            S.mathLabel(g, { x: xx, y: r2y + r2h + 13, tex: String(tv), size: 11.0, color: P.subtle, w: 34, h: 18 });
          });

          sim.flipLog.forEach(fl => {
            const fx = sx2(fl.t);
            g.appendChild(S.el("line", {
              x1: fx, y1: r2y, x2: fx, y2: r2y + r2h,
              stroke: P.red, "stroke-width": 1.6, "stroke-dasharray": "5 4", opacity: 0.72
            }));
          });

          g.appendChild(S.el("path", { d: mkH("regMF", syReg), fill: "none", stroke: P.red,   "stroke-width": 2.6, "stroke-dasharray": "6 4" }));
          g.appendChild(S.el("path", { d: mkH("regDy", syReg), fill: "none", stroke: P.brand, "stroke-width": 2.8 }));
          g.appendChild(S.el("path", { d: mkH("regOp", syReg), fill: "none", stroke: P.teal,  "stroke-width": 3.4 }));

          g.appendChild(S.el("circle", { cx: sx2(latest.t), cy: syReg(latest.regMF), r: 4.2, fill: P.red,   stroke: P.white, "stroke-width": 1.5 }));
          g.appendChild(S.el("circle", { cx: sx2(latest.t), cy: syReg(latest.regDy), r: 4.4, fill: P.brand, stroke: P.white, "stroke-width": 1.5 }));
          g.appendChild(S.el("circle", { cx: sx2(latest.t), cy: syReg(latest.regOp), r: 5.0, fill: P.teal,  stroke: P.white, "stroke-width": 1.8 }));

          S.richText(g, {
            x: r1x + r1w / 2 - 120, y: 728, w: 240, h: 20,
            text: "持续环境交互步数 $t$", fontSize: 12.6, weight: 700, color: P.slate, align: "center"
          });

          /* ---------- 底部联动 KaTeX 公式条 (y: 772..832) ---------- */
          S.linkedEq(g, {
            x: 56, y: 772, w: 1492, h: 60, fontSize: 15.6, ctx,
            tokens: [
              { tex: "\\widehat{Q}_{\\mathrm{plan}}(z, o)", key: "qplan", color: P.teal, bg: P.tealPale, w: 148 },
              { tex: "=", w: 24 },
              { tex: "\\hat{r}_o(z) - \\bar{R}\\,\\hat{\\ell}_o(z)", key: "rlen", color: P.gold, bg: P.goldPale, w: 176 },
              { tex: "+", w: 24 },
              { tex: "\\sum_{y}\\hat{P}_o(y\\mid z)\\,\\hat{v}(y)", key: "tail", color: P.brand, bg: P.pale, w: 204 },
              { text: "·", w: 26 },
              { tex: "\\hat{m}_o \\leftarrow (1-\\alpha_m)\\hat{m}_o + \\alpha_m m_{\\mathrm{obs}}", key: "mupd", color: P.navy, bg: "#F1F5F9", w: 332 }
            ]
          });
        }
      },

      /* ====================================================================
         节拍 3（证明）：全生命期净财富伸缩分解与选项持时线性误差界
         ==================================================================== */
      {
        tag: "证明",
        shortTitle: "净财富分解与持时界",
        title: "全生命期净财富伸缩分解与选项持时线性误差界",
        core: "相邻势差逐项伸缩相消得精确全程净财富 $W_T$；平均奖励率滞后误差随选项持时 $L$ 线性放大至 $|\\hat{r}-r|L$",
        caption: "依次观察全生命期逐段势差伸缩消元、瀑布账本击穿期末快照幻觉、命题 21.1 选项持时线性误差界与最优持时 $L^\\star$，最后直接拖动持时 $L$ 手柄验证排序翻转与提前中断截断。",
        steps: [
          {
            short: "全生命期逐段势差伸缩消元恒等式",
            focus: "telescope",
            duration: 7.0,
            caption: "先看左上全生命期伸缩带：将总视野 $T$ 切分为多段，每段真实净增量 $\\Delta W_k = G_k - C_k - [\\Phi(z_{k+1})-\\Phi(z_k)]$ 逐段相加时，相邻交界处的 $-\\Phi(z_k)$ 与 $+\\Phi(z_k)$ 成对精确相消，仅余起点 $+\\Phi(z_0)$ 与终点 $-\\Phi(z_T)$。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.dispL = 5;
              params.dur = 5;
              params.drift = 0.05;
              params.cost = 0.06;
              syncDockSlider(0, 5, "5 步");
              syncDockSlider(1, 0.05, "0.05");
              syncDockSlider(2, 0.06, "0.06");
            }
          },
          {
            short: "瀑布账本击穿期末快照幻觉（$\\Delta_{\\mathrm{net}}>0$）",
            focus: "snapshot",
            duration: 6.8,
            caption: "聚焦左下全程净财富瀑布账本：离线期末快照（$92$ 分）掩盖了前期试错与后台规划成本 $\\sum C_k$ 以及对终端势能的透支 $\\Delta\\Phi$。唯有扣除全部成本后检验 $\\Delta_{\\mathrm{net}} = \\Delta J_T - C_{\\mathrm{plan}} > 0$，才能确认在线选项规划真正回本。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              params.cost = 0.12;
              syncDockSlider(2, 0.12, "0.12");
            }
          },
          {
            short: "命题 21.1：误差随选项持时 $L$ 线性放大",
            focus: "linear",
            duration: 7.2,
            caption: "转向右侧命题 21.1 误差界探索器：拉长选项持时 $L$ 虽能借跨步压缩压低步数误差 $c_0/L$（金虚线），但平均奖励率滞后与单步模型漂移会按 $|\\hat{r}-r|L$ 线性放大（红线）。当 $L$ 超过临界值时甚至会翻转长短选项排序，引入提前中断可将误差锁在安全带内。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.dispL = 2;
              params.dur = 2;
              params.cost = 0.06;
              syncDockSlider(0, 2, "2 步");
              syncDockSlider(2, 0.06, "0.06");
            }
          },
          {
            short: "拖动持时 $L$ 手柄并检验最优粒度 $L^\\star$",
            focus: "free",
            duration: 6.8,
            caption: "自由验证模式：直接拖动右侧曲线上的蓝色持时 $L$ 手柄观察线性误差界、U 形最优持时 $L^\\star$ 与右下长短选项排序翻转阈值，或点击「跳至最优 $L^\\star$」锁定误差谷底。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.dispL = params.dur;
            }
          }
        ],
        controls: [
          {
            id: "dur",
            type: "slider",
            label: "选项持时 $L$",
            min: 1, max: 14, step: 1, default: 5,
            format: v => `${v} 步`
          },
          {
            id: "drift",
            type: "slider",
            label: "漂移/率误差 $\\delta_{\\mathrm{drift}}$",
            min: 0.02, max: 0.14, step: 0.01, default: 0.05,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "cost",
            type: "slider",
            label: "规划单价 $c_{\\mathrm{plan}}$",
            min: 0.00, max: 0.20, step: 0.02, default: 0.06,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "optL",
            type: "button",
            label: "跳至最优 $L^\\star$",
            tone: "teal",
            onClick: (p, sim, h) => {
              const m = computeBeat3Model(p.dur, p.drift, p.cost);
              const best = clampVal(Math.round(m.lStar), 1, 14);
              p.dur = best;
              if (sim) {
                sim.dispL = best;
                sim.userOverride = true;
              }
              syncDockSlider(0, best, `${best} 步`);
              h.rerender();
            }
          }
        ],
        sim: {
          init(params) {
            return {
              dispL: (params && params.dur) || 5,
              stepClock: 0,
              userOverride: false
            };
          },
          step(sim, dt, params, stepInfo) {
            if (!sim) return;
            const safeDt = Math.min(0.06, Math.max(0.001, dt));
            const focus = (stepInfo && stepInfo.stepFocus) || "free";
            sim.stepClock += safeDt;

            if (!sim.userOverride && focus === "linear") {
              const u = clampVal((sim.stepClock - 0.5) / 5.4, 0, 1);
              const raw = 2 + 10.5 * u;
              sim.dispL = raw;
              const snapped = clampVal(Math.round(raw), 1, 14);
              if (params && params.dur !== snapped) {
                params.dur = snapped;
                syncDockSlider(0, snapped, `${snapped} 步`);
              }
            } else if (params) {
              sim.dispL += (params.dur - sim.dispL) * Math.min(1, safeDt * 8.0);
            }
          },
          onParamChange(sim, key, params) {
            if (!sim) return;
            sim.userOverride = true;
            if (key === "dur" && params) sim.dispL = params.dur;
          }
        },
        render(g, progress, params, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const isThumb = !!ctx.isThumbnail;
          const sim = ctx.sim || { dispL: params.dur, stepClock: 4, userOverride: true };
          const stepFocus = isThumb ? "free" : (ctx.stepFocus || "free");
          const hKey = ctx.hoverKey || null;

          const curL = isThumb ? 5 : clampVal(sim.dispL, 1, 14);
          const curDrift = clampVal(params.drift || 0.05, 0.02, 0.14);
          const curCost = clampVal(params.cost || 0.06, 0.00, 0.20);
          const m = computeBeat3Model(curL, curDrift, curCost);

          const isTele = stepFocus === "telescope";
          const isSnap = stepFocus === "snapshot";
          const isLin = stepFocus === "linear";
          const isFree = stepFocus === "free";

          const leftOp = isLin ? 0.48 : 1.0;
          const rightOp = (isTele || isSnap) ? 0.48 : 1.0;

          /* ---------- 左侧舞台：全生命期净财富伸缩分解带 + 瀑布账本 (x: 56..816) ---------- */
          const lg = S.el("g", { opacity: leftOp });
          g.appendChild(lg);

          S.richText(lg, {
            x: 56, y: 156, w: 480, h: 32,
            text: "全生命期净财富伸缩分解（击穿快照幻觉）",
            fontSize: 18.0, weight: 800, color: P.navy
          });
          mathPill(lg, S, {
            x: 816, y: 172, w: 222, h: 28, anchor: "end",
            text: m.deltaNet > 0
              ? `净回本：$\\Delta_{\\mathrm{net}} = +${m.deltaNet}$`
              : `净亏损：$\\Delta_{\\mathrm{net}} = ${m.deltaNet}$`,
            color: m.deltaNet > 0 ? P.green : P.red,
            bg: m.deltaNet > 0 ? P.greenPale : P.redPale,
            fontSize: 12.2
          });

          // 上板：逐段势差伸缩消元带 (x: 56..816, y: 196..444)
          const teleHot = isTele || hKey === "wealth";
          lg.appendChild(S.el("rect", {
            x: 56, y: 196, width: 760, height: 248, rx: 12,
            fill: "#F8FAFC", stroke: teleHot ? P.brand : "#CBD5E1", "stroke-width": teleHot ? 1.8 : 1.25
          }));
          S.richText(lg, {
            x: 74, y: 204, w: 724, h: 24,
            text: "沿全生命期时间轴的逐段净增 $\\Delta W_k = G_k - C_k - [\\Phi(z_{k+1}) - \\Phi(z_k)]$（中间势差成对相消）",
            fontSize: 13.0, weight: 800, color: P.navy
          });

          // 4 个生命期段卡片 (k=1..4)
          const segW = 148, segGap = 40, segX0 = 76, segY = 248, segH = 122;
          const cancelProg = isThumb ? 1.0 : (isTele ? clampVal((sim.stepClock - 0.6) / 4.2, 0, 1) : 1.0);

          for (let k = 0; k < 4; k++) {
            const sxK = segX0 + k * (segW + segGap);
            lg.appendChild(S.el("rect", {
              x: sxK, y: segY, width: segW, height: segH, rx: 10,
              fill: P.white, stroke: P.brand, "stroke-opacity": 0.45, "stroke-width": 1.4
            }));
            S.richText(lg, {
              x: sxK + 6, y: segY + 6, w: segW - 12, h: 20,
              text: `阶段 ${k + 1}`, fontSize: 12.0, weight: 800, color: P.slate, align: "center"
            });
            // 回报与成本读数
            S.tex(lg, {
              x: sxK + 8, y: segY + 28, w: segW - 16, h: 24,
              tex: `+G_${k + 1}=${m.segG[k]}`, fontSize: 13.0, color: P.brand, align: "center",
              bg: P.pale, rx: 5
            });
            S.tex(lg, {
              x: sxK + 8, y: segY + 56, w: segW - 16, h: 24,
              tex: `-C_${k + 1}=-${m.segC[k]}`, fontSize: 13.0, color: P.red, align: "center",
              bg: P.redPale, rx: 5
            });
            // 左右边界势差项：左 +Φ(z_k)，右 -Φ(z_{k+1})
            const leftKeep = k === 0;
            const rightKeep = k === 3;
            S.tex(lg, {
              x: sxK + 4, y: segY + 88, w: 68, h: 24,
              tex: `+\\Phi(z_${k})`, fontSize: 11.4,
              color: leftKeep ? P.green : P.gold, align: "center",
              bg: leftKeep ? P.greenPale : P.goldPale, rx: 5,
              opacity: leftKeep ? 1.0 : (1.0 - 0.55 * cancelProg)
            });
            S.tex(lg, {
              x: sxK + segW - 72, y: segY + 88, w: 68, h: 24,
              tex: rightKeep ? `-\\Phi(z_T)` : `-\\Phi(z_${k + 1})`, fontSize: 11.4,
              color: rightKeep ? P.green : P.gold, align: "center",
              bg: rightKeep ? P.greenPale : P.goldPale, rx: 5,
              opacity: rightKeep ? 1.0 : (1.0 - 0.55 * cancelProg)
            });

            // 相邻段之间的伸缩抵消弧与 = 0 徽章
            if (k < 3) {
              const pairFade = clampVal(cancelProg * 3 - k * 0.75, 0, 1);
              const ax1 = sxK + segW - 22;
              const ax2 = sxK + segW + segGap + 22;
              const midX = (ax1 + ax2) / 2;
              lg.appendChild(S.el("path", {
                d: `M ${ax1} ${segY + 114} Q ${midX} ${segY + 136} ${ax2} ${segY + 114}`,
                fill: "none", stroke: P.teal, "stroke-width": 2.2,
                "stroke-dasharray": "4 3", opacity: 0.25 + 0.75 * pairFade
              }));
              if (pairFade > 0.25) {
                S.tex(lg, {
                  x: midX - 24, y: segY + 118, w: 48, h: 20,
                  tex: "= 0", fontSize: 11.4, color: P.teal, align: "center",
                  bg: P.tealPale, border: P.teal, rx: 5, opacity: pairFade
                });
              }
            }
          }

          // 伸缩消元结论公式条 (y: 394..434)
          S.tex(lg, {
            x: 74, y: 396, w: 724, h: 36,
            tex: `W_T = \\sum_{k=1}^{4} G_k - \\sum_{k=1}^{4} C_k - \\bigl[\\Phi(z_T) - \\Phi(z_0)\\bigr] = ${m.sumG} - ${m.sumC} - (${m.phi[4]}-${m.phi[0]}) = ${m.netWealth}`,
            fontSize: 14.0, color: P.navy, align: "center",
            bg: P.white, border: P.brand, rx: 8
          });

          // 下板：全程净财富瀑布账本 vs 期末离线快照 (x: 56..816, y: 458..754)
          const snapHot = isSnap || hKey === "wealth";
          lg.appendChild(S.el("rect", {
            x: 56, y: 458, width: 760, height: 296, rx: 12,
            fill: P.white, stroke: snapHot ? P.gold : "#CBD5E1", "stroke-width": snapHot ? 1.8 : 1.25
          }));
          S.richText(lg, {
            x: 74, y: 466, w: 480, h: 24,
            text: "全程账本瀑布分解 vs 期末离线快照对照",
            fontSize: 13.6, weight: 800, color: P.navy
          });
          mathPill(lg, S, {
            x: 798, y: 478, w: 214, h: 24, anchor: "end",
            tex: `\\text{快照偏差 } = +${m.snapshotScore - m.netWealth}`,
            color: P.red, bg: P.redPale, fontSize: 11.8
          });

          const wfTop = 508, wfH = 172, wfMax = 112;
          const yWf = val => wfTop + wfH - (clampVal(val, 0, wfMax) / wfMax) * wfH;
          lg.appendChild(S.el("line", { x1: 82, y1: wfTop + wfH, x2: 792, y2: wfTop + wfH, stroke: P.slate, "stroke-width": 1.6 }));

          const wfCols = [
            { lbl: "累计回报", sub: "$\\sum G_k$", val: m.sumG, lo: 0, hi: m.sumG, col: P.brand, sign: "+" },
            { lbl: "试错与规划", sub: "$-\\sum C_k$", val: -m.sumC, lo: Math.max(0, m.sumG - m.sumC), hi: m.sumG, col: P.red, sign: "-" },
            { lbl: "终端势移", sub: "$-\\Delta\\Phi$", val: -m.deltaPhi, lo: Math.max(0, m.netWealth), hi: Math.max(0, m.sumG - m.sumC), col: P.gold, sign: "-" },
            { lbl: "全程净财富", sub: "$W_T$", val: m.netWealth, lo: 0, hi: Math.max(0, m.netWealth), col: m.deltaNet > 0 ? P.teal : P.red, sign: "=" },
            { lbl: "期末快照", sub: "离线误导", val: m.snapshotScore, lo: 0, hi: m.snapshotScore, col: P.muted, sign: "", dashed: true }
          ];
          wfCols.forEach((c, idx) => {
            const bx = 96 + idx * 140;
            const bw = 96;
            const yTop = yWf(c.hi);
            const yBot = yWf(c.lo);
            const bh = Math.max(4, yBot - yTop);
            lg.appendChild(S.el("rect", {
              x: bx, y: yTop, width: bw, height: bh, rx: 6,
              fill: c.col, "fill-opacity": c.dashed ? 0.25 : 0.82,
              stroke: c.col, "stroke-width": c.dashed ? 2.0 : 1.0,
              "stroke-dasharray": c.dashed ? "5 4" : undefined
            }));
            // 瀑布连接虚线
            if (idx < 3) {
              const nextLoY = yWf(idx === 0 ? m.sumG : (idx === 1 ? Math.max(0, m.sumG - m.sumC) : Math.max(0, m.netWealth)));
              lg.appendChild(S.el("line", {
                x1: bx + bw, y1: nextLoY, x2: bx + 140, y2: nextLoY,
                stroke: "#94A3B8", "stroke-width": 1.2, "stroke-dasharray": "3 3"
              }));
            }
            S.tex(lg, {
              x: bx - 4, y: Math.max(490, yTop - 24), w: bw + 8, h: 22,
              tex: `${c.sign}${Math.abs(Math.round(c.val))}`, fontSize: 13.6, color: c.col, align: "center"
            });
            S.richText(lg, {
              x: bx - 10, y: wfTop + wfH + 6, w: bw + 20, h: 18,
              text: c.lbl, fontSize: 12.2, weight: 700, color: P.ink, align: "center"
            });
            S.richText(lg, {
              x: bx - 10, y: wfTop + wfH + 24, w: bw + 20, h: 18,
              text: c.sub, fontSize: 11.4, weight: 600, color: P.muted, align: "center"
            });
          });

          S.richText(lg, {
            x: 74, y: 726, w: 724, h: 22,
            text: `结论：无规划基线为 $56$；仅当 $\\Delta_{\\mathrm{net}} = W_T - 56 = ${fmtSigned(m.deltaNet, 0)} > 0$ 时，后台选项规划才在全生命期口径下回本。`,
            fontSize: 12.2, weight: 700, color: m.deltaNet > 0 ? P.teal : P.red
          });

          /* ---------- 中间轻量分隔线 ---------- */
          g.appendChild(S.el("line", {
            x1: 834, y1: 160, x2: 834, y2: 754, stroke: "#E2E8F0", "stroke-width": 1.2
          }));

          /* ---------- 右侧舞台：选项持时线性误差界探索器 + 排序翻转校验 (x: 852..1548) ---------- */
          const rg = S.el("g", { opacity: rightOp });
          g.appendChild(rg);

          S.richText(rg, {
            x: 852, y: 156, w: 450, h: 32,
            text: "选项持时线性误差界与最优粒度 $L^\\star$",
            fontSize: 18.0, weight: 800, color: P.navy
          });
          mathPill(rg, S, {
            x: 1548, y: 172, w: 196, h: 28, anchor: "end",
            tex: `L^\\star = \\sqrt{c_0/\\delta} \\approx ${m.lStar.toFixed(1)}`,
            color: P.teal, bg: P.tealPale, fontSize: 12.4
          });

          // 上板：持时 L ∈ [1, 14] 误差界曲线与可拖动 L 手柄 (x: 852..1548, y: 196..540)
          const linHot = isLin || hKey === "linbound" || hKey === "lstar";
          rg.appendChild(S.el("rect", {
            x: 852, y: 196, width: 696, height: 344, rx: 12,
            fill: P.white, stroke: linHot ? P.brand : "#CBD5E1", "stroke-width": linHot ? 1.8 : 1.25
          }));
          S.richText(rg, {
            x: 870, y: 204, w: 260, h: 24,
            text: "持时 $L$ 线性漂移 vs 跨步压缩",
            fontSize: 13.4, weight: 800, color: P.navy
          });

          const leg3 = [
            { x: 1126, col: P.red,   dash: false, txt: "线性漂移界" },
            { x: 1236, col: P.gold,  dash: true,  txt: "步数项" },
            { x: 1326, col: P.brand, dash: false, txt: "总误差" },
            { x: 1422, col: P.teal,  dash: false, txt: "提前中断" }
          ];
          leg3.forEach(lt => {
            rg.appendChild(S.el("line", {
              x1: lt.x, y1: 216, x2: lt.x + 18, y2: 216,
              stroke: lt.col, "stroke-width": 2.6, "stroke-dasharray": lt.dash ? "5 3" : undefined
            }));
            S.richText(rg, { x: lt.x + 22, y: 206, w: 86, h: 20, text: lt.txt, fontSize: 11.2, weight: 700, color: lt.col });
          });

          const rx = 914, ry = 242, rw = 606, rh = 242;
          const yMaxE = Math.max(1.8, Math.min(3.2, 0.25 + 14 * curDrift + 0.55));
          const sxL = lv => rx + ((clampVal(lv, 1, 14) - 1) / 13) * rw;
          const syE = ev => ry + rh - (clampVal(ev, 0, yMaxE) / yMaxE) * rh;

          [0, yMaxE * 0.25, yMaxE * 0.5, yMaxE * 0.75, yMaxE].forEach((lv, idx) => {
            const yy = syE(lv);
            rg.appendChild(S.el("line", {
              x1: rx, y1: yy, x2: rx + rw, y2: yy,
              stroke: idx === 0 ? P.slate : "#E2E8F0", "stroke-width": idx === 0 ? 1.5 : 1
            }));
            S.mathLabel(rg, { x: rx - 8, y: yy, tex: lv.toFixed(1), size: 11.2, color: P.subtle, anchor: "end", w: 38, h: 18 });
          });
          [1, 3, 5, 7, 9, 11, 14].forEach(lv => {
            const xx = sxL(lv);
            rg.appendChild(S.el("line", { x1: xx, y1: ry, x2: xx, y2: ry + rh, stroke: lv === 1 ? P.slate : "#F1F5F9", "stroke-width": lv === 1 ? 1.5 : 1 }));
            S.mathLabel(rg, { x: xx, y: ry + rh + 14, tex: String(lv), size: 11.2, color: P.subtle, w: 30, h: 18 });
          });
          rg.appendChild(S.el("line", { x1: rx, y1: ry, x2: rx, y2: ry + rh, stroke: P.slate, "stroke-width": 1.5 }));

          const mkE = pts => pts.map((pt, i) =>
            `${i === 0 ? "M" : "L"} ${sxL(pt[0]).toFixed(1)} ${syE(pt[1]).toFixed(1)}`
          ).join(" ");

          rg.appendChild(S.el("path", { d: mkE(m.ptsSpd), fill: "none", stroke: P.gold,  "stroke-width": 2.2, "stroke-dasharray": "6 4" }));
          rg.appendChild(S.el("path", { d: mkE(m.ptsLin), fill: "none", stroke: P.red,   "stroke-width": 2.8 }));
          rg.appendChild(S.el("path", { d: mkE(m.ptsInt), fill: "none", stroke: P.teal,  "stroke-width": 2.6 }));
          rg.appendChild(S.el("path", { d: mkE(m.ptsTot), fill: "none", stroke: P.brand, "stroke-width": 3.2 }));

          // 最优持时 L* 竖虚线与星点
          const xStar = sxL(m.lStar);
          const yStar = syE(m.eps0 + curDrift * m.lStar + m.c0 / m.lStar);
          rg.appendChild(S.el("line", {
            x1: xStar, y1: ry, x2: xStar, y2: ry + rh,
            stroke: P.teal, "stroke-width": 1.5, "stroke-dasharray": "4 4", opacity: 0.72
          }));
          rg.appendChild(S.el("circle", { cx: xStar, cy: yStar, r: 6.0, fill: P.teal, stroke: P.white, "stroke-width": 2 }));
          S.mathLabel(rg, {
            x: xStar, y: ry + 14,
            tex: `L^\\star\\approx ${m.lStar.toFixed(1)}`,
            size: 11.4, color: P.teal, w: 80, h: 20, bg: "rgba(255,255,255,0.92)", rx: 5
          });

          // 当前持时 L 竖线与浮动读数卡
          const hxL = sxL(curL);
          const hyTot = syE(m.curTot);
          rg.appendChild(S.el("line", {
            x1: hxL, y1: ry, x2: hxL, y2: ry + rh,
            stroke: P.brand, "stroke-width": 1.6, "stroke-dasharray": "5 4", opacity: 0.75
          }));
          rg.appendChild(S.el("circle", { cx: hxL, cy: syE(m.curLin), r: 5.0, fill: P.red,  stroke: P.white, "stroke-width": 1.6 }));
          rg.appendChild(S.el("circle", { cx: hxL, cy: syE(m.curInt), r: 5.0, fill: P.teal, stroke: P.white, "stroke-width": 1.6 }));

          const fbW = 196, fbH = 54;
          const fbX = clampVal(curL > 8.5 ? hxL - fbW - 18 : hxL + 18, rx + 8, rx + rw - fbW - 8);
          const fbY = clampVal(hyTot - 24, ry + 26, ry + rh - fbH - 8);
          rg.appendChild(S.el("rect", {
            x: fbX, y: fbY, width: fbW, height: fbH, rx: 9,
            fill: "rgba(255,255,255,0.96)", stroke: P.brand, "stroke-width": 1.4, filter: "url(#rlm-shadow)"
          }));
          S.tex(rg, {
            x: fbX + 6, y: fbY + 4, w: fbW - 12, h: 22,
            tex: `L = ${Math.round(curL)},\\; \\delta L = ${(curDrift * curL).toFixed(2)}`,
            fontSize: 12.2, color: P.red, align: "center"
          });
          S.tex(rg, {
            x: fbX + 6, y: fbY + 28, w: fbW - 12, h: 22,
            tex: `E_{\\mathrm{tot}}=${m.curTot.toFixed(2)},\\; E_{\\mathrm{int}}=${m.curInt.toFixed(2)}`,
            fontSize: 11.8, color: P.teal, align: "center"
          });

          // 直接可拖动持时 L 手柄
          S.draggable(rg, {
            id: "ch21-b3-dur",
            x: hxL, y: hyTot, r: 12,
            color: P.brand,
            pulse: !isThumb && (isFree || isLin),
            ctx,
            onDrag(svgX) {
              const frac = clampVal((svgX - rx) / rw, 0, 1);
              const snapped = clampVal(Math.round(1 + frac * 13), 1, 14);
              params.dur = snapped;
              sim.dispL = snapped;
              sim.userOverride = true;
              syncDockSlider(0, snapped, `${snapped} 步`);
            }
          });

          S.richText(rg, {
            x: rx + rw / 2 - 140, y: 514, w: 280, h: 20,
            text: "选项期望持时 $L$（拖动蓝色手柄）",
            fontSize: 12.6, weight: 700, color: P.slate, align: "center"
          });

          // 下板：例 21.3 持时线性放大排序翻转校验卡 (x: 852..1548, y: 554..754)
          rg.appendChild(S.el("rect", {
            x: 852, y: 554, width: 696, height: 200, rx: 12,
            fill: m.rankFlipped ? P.redPale : "#F8FAFC",
            stroke: m.rankFlipped ? P.red : "#CBD5E1", "stroke-width": m.rankFlipped ? 1.8 : 1.25
          }));
          S.richText(rg, {
            x: 870, y: 562, w: 420, h: 24,
            text: "持时排序翻转校验（滞后率 $\\hat{r} = r + \\delta_{\\mathrm{drift}}$）",
            fontSize: 13.4, weight: 800, color: P.navy
          });
          mathPill(rg, S, {
            x: 1532, y: 574, w: 224, h: 24, anchor: "end",
            text: m.rankFlipped ? "排序翻转：长选项被误淘汰" : "排序保序：$\\Delta > \\Delta\\varepsilon$",
            color: m.rankFlipped ? P.red : P.green,
            bg: m.rankFlipped ? P.white : P.greenPale, fontSize: 11.8
          });

          // 两条横向对比条：短选项 o_S (l_S=2) vs 长选项 o_L (l_L=L)
          const rBarX0 = 1044, rBarW = 472;
          const advMap = v => rBarX0 + ((clampVal(v, -1.2, 0.7) + 1.2) / 1.9) * rBarW;
          const xZeroA = advMap(0);
          rg.appendChild(S.el("line", {
            x1: xZeroA, y1: 598, x2: xZeroA, y2: 706,
            stroke: P.slate, "stroke-width": 1.4, "stroke-dasharray": "4 3"
          }));

          const rowsCmp = [
            {
              y: 616, lbl: `短选项 $o_S$ ($\\ell=2$)`,
              trueA: m.trueAdvS, estA: m.estAdvS, col: P.slate
            },
            {
              y: 668, lbl: `长选项 $o_L$ ($\\ell=${Math.round(curL)}$)`,
              trueA: m.trueAdvL, estA: m.estAdvL, col: m.rankFlipped ? P.red : P.teal
            }
          ];
          rowsCmp.forEach(rc => {
            S.richText(rg, {
              x: 868, y: rc.y - 10, w: 168, h: 22,
              text: rc.lbl, fontSize: 12.6, weight: 700, color: P.navy, align: "right"
            });
            const xTrue = advMap(rc.trueA);
            const xEst = advMap(rc.estA);
            // 虚线显示滞后率带来的线性扣减箭头（从真实优势向左拖至估计优势）
            rg.appendChild(S.el("line", {
              x1: xTrue, y1: rc.y, x2: xEst, y2: rc.y,
              stroke: rc.col, "stroke-width": 6, "stroke-linecap": "round", opacity: 0.35
            }));
            rg.appendChild(S.el("circle", { cx: xTrue, cy: rc.y, r: 6, fill: P.white, stroke: P.navy, "stroke-width": 2 }));
            rg.appendChild(S.el("circle", { cx: xEst, cy: rc.y, r: 7, fill: rc.col, stroke: P.white, "stroke-width": 2 }));
            S.tex(rg, {
              x: clampVal(xEst - 42, rBarX0 - 4, rBarX0 + rBarW - 84), y: rc.y + 10, w: 84, h: 20,
              tex: `\\hat{A}=${fmtSigned(rc.estA, 2)}`, fontSize: 11.4, color: rc.col, align: "center"
            });
          });

          S.richText(rg, {
            x: 870, y: 722, w: 662, h: 24,
            text: `空心圆为真实优势（$o_L$ 严格领先 $+0.42$），实心圆为滞后估值：当 $(L-2)\\delta_{\\mathrm{drift}} = ${m.relErr.toFixed(2)} > 0.42$ 时排序翻转。`,
            fontSize: 12.0, weight: 700, color: m.rankFlipped ? P.red : P.slate
          });

          /* ---------- 底部联动 KaTeX 公式条 (y: 772..832) ---------- */
          S.linkedEq(g, {
            x: 56, y: 772, w: 1492, h: 60, fontSize: 15.2, ctx,
            tokens: [
              { tex: "W_T = \\sum G_k - \\sum C_k - [\\Phi(z_T)-\\Phi(z_0)]", key: "wealth", color: P.brand, bg: P.pale, w: 396 },
              { text: "·", w: 24 },
              { tex: "|\\hat{\\mathcal{T}}_o^{\\hat{r}}\\tilde{v} - \\mathcal{T}_o^r\\tilde{v}| \\le \\varepsilon_0 + |\\hat{r}-r|\\,L", key: "linbound", color: P.red, bg: P.redPale, w: 320 },
              { text: "·", w: 24 },
              { tex: "L^\\star = \\sqrt{c_0 / \\delta_{\\mathrm{drift}}}", key: "lstar", color: P.teal, bg: P.tealPale, w: 174 }
            ]
          });
        }
      },

      /* ====================================================================
         节拍 4（自测）：第 21 章随堂数学自测（完整离线 KaTeX 排版）
         ==================================================================== */
      {
        tag: "自测",
        shortTitle: "随堂数学自测",
        title: "第 21 章随堂数学自测：非平稳追踪、选项重规划与持时界",
        core: "检验恒定步长指数近因核、全生命期净财富伸缩分解与选项持时线性误差界的核心计算与判据",
        caption: "完成本组 $3$ 道随堂数学自测题，巩固非平稳单流追踪、全生命期净财富核算与平均奖励选项持时线性误差界的核心结论。",
        duration: 4,
        render(g, progress, params, S) {
          const P = S.P;
          const cols = [
            {
              x: 56, title: "一、永不重置单流与指数近因核", accent: P.brand, bg: P.pale,
              lines: [
                "恒定步长递推：$Q_{t+1} = (1-\\alpha)Q_t + \\alpha R_{t+1}$",
                "指数近因权重：$w_k = \\alpha(1-\\alpha)^k$，滞后步长 $\\tau_{\\mathrm{lag}} \\approx 1/\\alpha$",
                "偏差-方差权衡：小 $\\alpha$ 滞后加剧，大 $\\alpha$ 放大稳态方差 $\\frac{\\alpha}{2-\\alpha}\\sigma^2$"
              ]
            },
            {
              x: 558, title: "二、选项模型与非平稳在线重规划", accent: P.teal, bg: P.tealPale,
              lines: [
                "跨步规划算子：$\\widehat{Q}_{\\mathrm{plan}}(z,o) = \\hat{r}_o(z) - \\bar{R}\\,\\hat{\\ell}_o(z) + \\sum_y \\hat{P}_o(y\\mid z)\\hat{v}(y)$",
                "局部变化重路由：仅刷新受损通道宏边，复用未变区域技能，数次扫描跨越整室",
                "提前中断止损：途经状态满足 $\\hat{v}(z) > \\hat{q}(z,o) + 2\\varepsilon$ 时交回控制"
              ]
            },
            {
              x: 1060, title: "三、全程净财富与持时线性误差界", accent: P.gold, bg: P.goldPale,
              lines: [
                "伸缩恒等式：$W_T = \\sum G_k - \\sum C_k - [\\Phi(z_T)-\\Phi(z_0)]$",
                "全生命期回本判据：$\\Delta_{\\mathrm{net}} = \\Delta J_T - C_{\\mathrm{plan}} > 0$，拒绝离线快照幻觉",
                "命题 21.1 线性界：$|\\hat{\\mathcal{T}}_o^{\\hat{r}}\\tilde{v} - \\mathcal{T}_o^r\\tilde{v}| \\le \\varepsilon_0 + |\\hat{r}-r|\\,L$"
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
                x: c.x + 24, y: 254 + li * 82, w: 436, h: 68,
                text: ln, fontSize: 15.4, weight: 600, color: P.ink, lineHeight: 1.45
              });
            });
          });
        },
        questions: [
          {
            type: "choice",
            prompt: "1. 在永不重置的非平稳经验流中，为何衰减步长 $\\alpha_t = 1/t$ 会在环境体制切换后丧失追踪能力，而恒定步长 $\\alpha \\in (0,1)$ 可以持续追踪？",
            options: [
              "因为 $\\alpha_t = 1/t$ 在平稳环境中也不收敛，必须改用恒定步长",
              "因为随时间步 $t$ 增大，$1/t \\to 0$ 使新样本权重趋零而旧历史锁定估计；恒定步长 $\\alpha$ 赋予滞后 $k$ 步的样本指数近因权重 $\\alpha(1-\\alpha)^k$，以稳态方差 $\\frac{\\alpha}{2-\\alpha}\\sigma^2$ 换取持续追踪能力",
              "因为恒定步长 $\\alpha$ 能同时使追踪滞后与稳态观测方差都降为零",
              "因为 $\\alpha_t = 1/t$ 只能用于单步模型，不能用于选项模型"
            ],
            answer: 1,
            explain: "样本平均对全部历史赋予等权 $1/t$；当环境在 $t$ 较大时发生体制漂移，趋近于 $0$ 的学习率使参数近乎冻结。恒定步长 $\\alpha$ 通过指数近因核 $w_k = \\alpha(1-\\alpha)^k$ 持续遗忘陈旧经验，在等效窗长 $1/\\alpha$ 与稳态方差 $\\frac{\\alpha}{2-\\alpha}\\sigma^2$ 之间取得可控权衡。"
          },
          {
            type: "choice",
            prompt: "2. 结合全生命期净财富伸缩分解 $W_T = \\sum G_k - \\sum C_k - [\\Phi(z_T)-\\Phi(z_0)]$ 与命题 21.1 平均奖励选项算子扰动界，以下哪项判断准确？",
            options: [
              "只要期末离线快照分数足够高，就不必关心前期的试错与规划成本 $\\sum C_k$",
              "在无折扣平均奖励设定下，选项持时 $L$ 越长，平均奖励率估计滞后误差 $|\\hat{r}-r|$ 就被压缩得越小",
              "相邻段边界势差逐对伸缩相消后，唯有核对全生命期净增益 $\\Delta_{\\mathrm{net}} = \\Delta J_T - C_{\\mathrm{plan}} > 0$ 方能确认规划回本；且率滞后误差随持时呈线性放大 $|\\hat{r}-r|L$，过长选项可能反转排序",
              "终端势移 $\\Phi(z_T) - \\Phi(z_0)$ 恒为零，对全生命期净财富无影响"
            ],
            answer: 2,
            explain: "逐段势差伸缩消元仅消去中间交界项，保留了全部试错与规划成本 $\\sum C_k$ 及终端势移 $\\Phi(z_T)-\\Phi(z_0)$，因而不可用期末快照替代全程净财富；同时命题 21.1 表明率滞后项 $|\\hat{r}-r|L$ 随持时 $L$ 线性放大，须平衡跨步压缩收益、控制粒度 $L^\\star$ 或启用提前中断。"
          },
          {
            type: "number",
            prompt: "3. 采用恒定步长 $\\alpha = 0.2$ 执行指数近因更新 $Q_{t+1} = (1-\\alpha)Q_t + \\alpha R_{t+1}$。请问滞后 $k=2$ 步的历史样本在当前估计中所占权重 $w_2 = \\alpha(1-\\alpha)^2$ 等于多少？",
            answer: 0.128,
            tol: 0.005,
            explain: "递推展开 $Q_{t+1} = \\alpha R_{t+1} + \\alpha(1-\\alpha) R_t + \\alpha(1-\\alpha)^2 R_{t-1} + \\cdots$。代入 $\\alpha = 0.2$ 得 $w_2 = 0.2 \\times (1 - 0.2)^2 = 0.2 \\times 0.64 = 0.128$。"
          }
        ]
      }
    ]
  });
})();
