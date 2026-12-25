/* ==========================================================================
   第 17 章：持续流式离策略与强调 TD (v2.1 分步引导与离线 KaTeX 版)
   4 节拍交互式矢量动画 · 严格对齐 Slides v2.1 Academic Blue 视觉语言
   统一数学记号：实时期限 Δt_max、资格迹 z_t、跟随迹 F_t、强调权重 M_t、M-矩阵 K
   ========================================================================== */
(function () {
  "use strict";

  /* ---------- 通用数值与 UI 同步辅助函数 ---------- */
  function clampVal(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  function fmtSigned(v, digits) {
    const d = digits === undefined ? 3 : digits;
    const n = Number(v);
    if (!isFinite(n)) return (0).toFixed(d);
    const clean = Math.abs(n) < 0.5 * Math.pow(10, -d) ? 0 : n;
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
    x, y, text, tex, color, bg, fontSize = 12.8, anchor = "start",
    w, h = 28, strokeOpacity = 0.45, dashed = false, opacity = 1
  }) {
    const src = tex !== undefined ? tex : String(text || "");
    let wBox = w;
    if (!wBox) {
      const clean = src.replace(/\\[a-zA-Z]+/g, "x").replace(/[{}^_$]/g, "");
      let est = 0;
      for (let i = 0; i < clean.length; i++) {
        est += clean.charCodeAt(i) > 255 ? fontSize * 1.04 : fontSize * 0.62;
      }
      wBox = Math.max(66, est + 26);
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
     核心数学引擎 1：节拍 1 单遍重访序列累积迹与替代迹精确对比
     流式到达序列：S_1 -> S_2 -> S_1 -> S_1 -> S_3 (γ = 0.90)
     ======================================================================== */
  const STREAM_SEQ = ["s_1", "s_2", "s_1", "s_1", "s_3"];

  function computeStreamingTraces(lam) {
    const gamma = 0.90;
    const gl = gamma * clampVal(lam, 0, 0.95);
    let zAcc = 0;
    let zRep = 0;
    const rows = [];
    for (let t = 0; t < STREAM_SEQ.length; t++) {
      const s = STREAM_SEQ[t];
      const hit = s === "s_1";
      zAcc = gl * zAcc + (hit ? 1 : 0);
      zRep = hit ? 1 : gl * zRep;
      rows.push({ t, stateTex: s, hit, zAcc, zRep });
    }
    const peakAcc = Math.max(...rows.map(r => r.zAcc));
    const peakRep = Math.max(...rows.map(r => r.zRep));
    return { gl, rows, peakAcc, peakRep };
  }

  /* ========================================================================
     核心数学引擎 2 & 3：三态 Baird 型离策略环（节拍 2 与节拍 3 统一模型）
     状态 s_1, s_2, s_3；目标策略 π 以 0.90 汇聚枢纽 s_3、以 0.10 漫游外围；
     行为策略 b 以 q_b = 0.90 / ρ 进入 s_3，平稳分布 d_μ = ((1-q_b)/2, (1-q_b)/2, q_b)；
     线性特征矩阵 Φ ∈ R^{3×2} 满列秩，真值为零 θ* = (0, 0)^T。
     ======================================================================== */
  const P_PI = [
    [0.00, 0.10, 0.90],
    [0.10, 0.00, 0.90],
    [0.05, 0.05, 0.90]
  ];
  const PHI = [
    [1.0, 1.0],
    [-0.8, 1.1],
    [0.2, 2.0]
  ];
  const INTEREST_LEVELS = [0.5, 1.0, 2.0];

  function inv3(A) {
    const M = A.map((r, i) => r.concat([i === 0 ? 1 : 0, i === 1 ? 1 : 0, i === 2 ? 1 : 0]));
    for (let i = 0; i < 3; i++) {
      let piv = i;
      for (let r = i + 1; r < 3; r++) {
        if (Math.abs(M[r][i]) > Math.abs(M[piv][i])) piv = r;
      }
      const tmp = M[i];
      M[i] = M[piv];
      M[piv] = tmp;
      const d = Math.abs(M[i][i]) > 1e-12 ? M[i][i] : 1e-12;
      for (let j = 0; j < 6; j++) M[i][j] /= d;
      for (let r = 0; r < 3; r++) {
        if (r !== i) {
          const f = M[r][i];
          for (let j = 0; j < 6; j++) M[r][j] -= f * M[i][j];
        }
      }
    }
    return M.map(r => r.slice(3));
  }

  function mul3(A, B) {
    return [0, 1, 2].map(i => [0, 1, 2].map(j =>
      A[i][0] * B[0][j] + A[i][1] * B[1][j] + A[i][2] * B[2][j]
    ));
  }

  function eigSym2(A) {
    const a = A[0][0];
    const d = A[1][1];
    const b = 0.5 * (A[0][1] + A[1][0]);
    const tr = a + d;
    const disc = Math.sqrt(Math.max(0, (a - d) * (a - d) + 4 * b * b));
    const lmax = 0.5 * (tr + disc);
    const lmin = 0.5 * (tr - disc);
    const psi = 0.5 * Math.atan2(2 * b, a - d);
    return {
      a, b, d, lmin, lmax, psi,
      uMax: [Math.cos(psi), Math.sin(psi)],
      uMin: [-Math.sin(psi), Math.cos(psi)]
    };
  }

  function computeRingSystem(gamma, lam, rho, Ivec) {
    const gm = clampVal(gamma, 0.50, 0.96);
    const lm = clampVal(lam, 0.00, 0.90);
    const rh = clampVal(rho, 1.00, 5.00);
    const iv = Ivec && Ivec.length === 3 ? Ivec : [1.0, 1.0, 1.0];

    const qb = clampVal(0.90 / rh, 0.16, 0.90);
    const dmu = [0.5 * (1 - qb), 0.5 * (1 - qb), qb];

    // P_pi^(λ) = (1 - λ) P_pi (I - γλ P_pi)^{-1}
    const IglP = [0, 1, 2].map(i => [0, 1, 2].map(j => (i === j ? 1 : 0) - gm * lm * P_PI[i][j]));
    const Plam = mul3(P_PI, inv3(IglP)).map(r => r.map(v => (1 - lm) * v));
    const Blam = [0, 1, 2].map(i => [0, 1, 2].map(j => (i === j ? 1 : 0) - gm * Plam[i][j]));
    const BlamInv = inv3(Blam);

    const dI = dmu.map((v, i) => v * iv[i]);
    const m = [0, 1, 2].map(j => dI[0] * BlamInv[0][j] + dI[1] * BlamInv[1][j] + dI[2] * BlamInv[2][j]);

    const Ktd = [0, 1, 2].map(i => [0, 1, 2].map(j => dmu[i] * Blam[i][j]));
    const Ketd = [0, 1, 2].map(i => [0, 1, 2].map(j => m[i] * Blam[i][j]));

    const proj = K => {
      const A = [[0, 0], [0, 0]];
      for (let a = 0; a < 2; a++) {
        for (let b = 0; b < 2; b++) {
          let sum = 0;
          for (let i = 0; i < 3; i++) {
            for (let j = 0; j < 3; j++) sum += PHI[i][a] * K[i][j] * PHI[j][b];
          }
          A[a][b] = sum;
        }
      }
      return A;
    };

    const Atd = proj(Ktd);
    const Aetd = proj(Ketd);
    const eTD = eigSym2(Atd);
    const eETD = eigSym2(Aetd);

    const rowSumETD = Ketd.map(r => r[0] + r[1] + r[2]);
    const colSumETD = [0, 1, 2].map(j => Ketd[0][j] + Ketd[1][j] + Ketd[2][j]);
    const rowSumTD = Ktd.map(r => r[0] + r[1] + r[2]);
    const colSumTD = [0, 1, 2].map(j => Ktd[0][j] + Ktd[1][j] + Ktd[2][j]);

    const rhoHub = 0.90 / qb;
    const rhoPer = 0.10 / Math.max(1e-6, 1 - qb);
    const secMoment = gm * gm * (qb * rhoHub * rhoHub + (1 - qb) * rhoPer * rhoPer);

    return {
      gm, lm, rh, qb, dmu, dI, m, iv,
      Blam, Ktd, Ketd, Atd, Aetd, eTD, eETD,
      rowSumETD, colSumETD, rowSumTD, colSumTD,
      rhoHub, rhoPer, secMoment
    };
  }

  /* 节拍 2 实时单步步进内核 */
  function createBeat2Sim(params, existingIvec) {
    const iv = existingIvec ? existingIvec.slice() : [1.0, 1.0, 1.0];
    const th0 = [0.28, 1.12];
    const err0 = Math.hypot(th0[0], th0[1]);
    return {
      stepCount: 0,
      seed: 803,
      state: 0,
      prevState: 0,
      lastActionHub: false,
      Ivec: iv,
      F: iv[0],
      M: iv[0],
      rhoPrev: 1.0,
      rhoCur: 1.0,
      thTD: th0.slice(),
      thETD: th0.slice(),
      errTDHist: [err0],
      errETDHist: [err0],
      fHist: [iv[0]],
      mHist: [iv[0]],
      rhoHist: [1.0],
      autoAccum: 0,
      stepClock: 0,
      pulseClock: 0,
      userOverride: false
    };
  }

  function advanceBeat2OneStep(sim, params) {
    if (!sim) return;
    const gamma = clampVal(params.gamma, 0.55, 0.95);
    const lam = clampVal(params.lam, 0.00, 0.80);
    const rho = clampVal(params.rho, 1.00, 4.00);
    const sys = computeRingSystem(gamma, lam, rho, sim.Ivec);

    // 确定性 LCG 伪随机驱动行为策略 b 转移
    sim.seed = (Math.imul(sim.seed, 1664525) + 1013904223) >>> 0;
    const u1 = sim.seed / 4294967296;
    sim.seed = (Math.imul(sim.seed, 1664525) + 1013904223) >>> 0;
    const u2 = sim.seed / 4294967296;

    const sCur = sim.state;
    const goHub = u1 < sys.qb;
    const rhoT = goHub ? sys.rhoHub : sys.rhoPer;
    const sNext = goHub ? 2 : (sCur === 0 ? 1 : (sCur === 1 ? 0 : (u2 < 0.5 ? 0 : 1)));

    // 严格按教材递推 F_t = ρ_{t-1} γ F_{t-1} + I_t，M_t = λ I_t + (1-λ) F_t
    const fNext = clampVal(sim.rhoPrev * gamma * sim.F + sim.Ivec[sCur], 0, 45);
    const mNext = lam * sim.Ivec[sCur] + (1 - lam) * fNext;

    // 期望半梯度权重演进（严格对应系统矩阵 A_TD 与 A_ETD）
    const aTD = 0.088;
    const trETD = Math.max(0.5, sys.Aetd[0][0] + sys.Aetd[1][1]);
    const aETD = 0.032 / (1 + 0.11 * trETD);

    const nt0 = sim.thTD[0] - aTD * (sys.Atd[0][0] * sim.thTD[0] + sys.Atd[0][1] * sim.thTD[1]);
    const nt1 = sim.thTD[1] - aTD * (sys.Atd[1][0] * sim.thTD[0] + sys.Atd[1][1] * sim.thTD[1]);
    const tdNormRaw = Math.hypot(nt0, nt1);
    const tdCap = 12.0;
    if (tdNormRaw > tdCap && tdNormRaw > 1e-9) {
      sim.thTD = [(nt0 / tdNormRaw) * tdCap, (nt1 / tdNormRaw) * tdCap];
    } else {
      sim.thTD = [nt0, nt1];
    }

    const ne0 = sim.thETD[0] - aETD * (sys.Aetd[0][0] * sim.thETD[0] + sys.Aetd[0][1] * sim.thETD[1]);
    const ne1 = sim.thETD[1] - aETD * (sys.Aetd[1][0] * sim.thETD[0] + sys.Aetd[1][1] * sim.thETD[1]);
    sim.thETD = [ne0, ne1];

    sim.prevState = sCur;
    sim.state = sNext;
    sim.lastActionHub = goHub;
    sim.F = fNext;
    sim.M = mNext;
    sim.rhoCur = rhoT;
    sim.rhoPrev = rhoT;
    sim.stepCount += 1;
    sim.pulseClock = 0;

    sim.errTDHist.push(Math.hypot(sim.thTD[0], sim.thTD[1]));
    sim.errETDHist.push(Math.hypot(sim.thETD[0], sim.thETD[1]));
    sim.fHist.push(fNext);
    sim.mHist.push(mNext);
    sim.rhoHist.push(rhoT);

    if (sim.errTDHist.length > 140) {
      sim.errTDHist.shift();
      sim.errETDHist.shift();
      sim.fHist.shift();
      sim.mHist.shift();
      sim.rhoHist.shift();
    }
  }

  /* ========================================================================
     注册第 17 章交互动画课 (v2.1)
     ======================================================================== */
  window.RLMorph.register({
    id: "ch17",
    num: 17,
    title: "持续流式离策略与强调 TD",
    subtitle: "单遍常内存约束与硬实时期限、资格迹即时归因、强调 TD 跟随迹离策略步进，以及行与列严格对角占优的 M-矩阵正定性证明。",
    takeaway: "严格单遍流式学习禁止维护随时间增长的经验回放池并受硬实时期限约束，仅凭与特征维数同阶的资格迹与标量跟随迹实现多步离策略信用分配。强调 TD 通过跟随迹重构稳态强调分布，使关键系统矩阵成为行和与列和皆严格为正的 M-矩阵，从而对任意离策略偏斜保证对称正定收敛。",
    tags: ["单遍流式", "硬实时期限", "资格迹与替代迹", "强调 TD", "M-矩阵正定性"],
    footer: "第 17 章 · 持续流式离策略与强调 TD（对齐课程教材第 17 章单遍流式约束、ETD 与 M-矩阵定理）",

    beats: [
      /* ====================================================================
         节拍 1（概念）：单遍流式约束：O(1) 回放内存、硬实时期限与资格迹
         ==================================================================== */
      {
        tag: "概念",
        shortTitle: "单遍流式与资格迹",
        title: "单遍流式约束：$O(1)$ 回放内存、硬实时期限 $\\Delta t_{\\max}$ 与资格迹",
        core: "单遍流式弃用 $O(N)$ 回放池，以 $O(d)$ 资格迹在硬实时期限 $\\Delta t_{\\max}$ 内即时完成多步归因",
        caption: "依次对比单遍流式与经验回放的内存边界、拖动硬实时期限 $\\Delta t_{\\max}$ 检验超时临界点、观察内存标度与累积迹 / 替代迹差异。",
        footer: "第 17 章 · 17.1–17.6 单遍流式资源边界、硬实时期限与累积迹 / 替代迹对比",
        steps: [
          {
            short: "单遍经验流与 $O(1)$ 零回放架构",
            focus: "stream",
            duration: 7.0,
            caption: "左上方展示持续到达的经验流 $(S_t, A_t, R_{t+1})$：传统经验回放池需缓存 $O(N)$ 历史样本并做多轮小批量抽样；而严格单遍流式仅保留 $|\\mathcal{D}_t|=1$ 当前样本，靠 $O(d)$ 资格迹 $z_t$ 即时写回后立即丢弃。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.dispBudget = 72;
              params.budget = 72;
              syncDockSlider(0, 72, "72 ms");
            }
          },
          {
            short: "硬实时期限 $\\Delta t_{\\max}$ 实时压测",
            focus: "deadline",
            duration: 7.2,
            caption: "聚焦左下角墙钟期限标尺：当硬实时预算 $\\Delta t_{\\max}$ 从 $100\\;\\mathrm{ms}$ 收紧至 $40\\;\\mathrm{ms}$ 时，经验回放因多轮批量梯度突发耗时突破截止线触发超时；单遍流式恒定约 $20\\;\\mathrm{ms}$ 始终绿灯守约。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.dispBudget = 100;
              params.budget = 100;
              syncDockSlider(0, 100, "100 ms");
            }
          },
          {
            short: "内存标度与累积迹 / 替代迹对比",
            focus: "scaling",
            duration: 7.0,
            caption: "聚焦右侧：流长度 $T$ 跨四个数量级增至 $10^6$ 时，回放内存 $O(N)$ 线性攀升，流式内存 $O(d)$ 始终水平恒定；下方在单遍重访序列上对比累积迹叠加过冲与替代迹置 $1$ 截顶控方差。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.dispBudget = 52;
              params.budget = 52;
              params.traceType = "accum";
              syncDockSlider(0, 52, "52 ms");
              syncDockToggle(0, 0);
            }
          },
          {
            short: "自由拖动 $\\Delta t_{\\max}$ 与切换迹型",
            focus: "free",
            duration: 6.8,
            caption: "自由探索模式：直接左右拖动左下方墙钟标尺上的 $\\Delta t_{\\max}$ 蓝色手柄，点击右下角“累积迹 / 替代迹”切换按钮，或调节 $\\lambda$ 观察单遍重访下的资格迹包络变化。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              params.traceType = "replace";
              syncDockToggle(0, 1);
            }
          }
        ],
        controls: [
          {
            id: "budget",
            type: "slider",
            label: "硬期限 $\\Delta t_{\\max}$",
            min: 14, max: 116, step: 2, default: 60,
            format: v => `${Math.round(v)} ms`
          },
          {
            id: "lam",
            type: "slider",
            label: "迹衰减 $\\lambda$",
            min: 0.00, max: 0.95, step: 0.05, default: 0.80,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "traceType",
            type: "toggle",
            label: "资格迹型",
            options: [
              { value: "accum", label: "累积迹" },
              { value: "replace", label: "替代迹" }
            ],
            default: "replace"
          }
        ],
        sim: {
          init(params) {
            return {
              dispBudget: params.budget,
              flowPhase: 0,
              stepClock: 0,
              userOverride: false
            };
          },
          step(sim, dt, params, stepInfo) {
            if (!sim) return;
            const safeDt = Math.min(0.06, Math.max(0.001, dt));
            const focus = (stepInfo && stepInfo.stepFocus) || "free";
            sim.stepClock += safeDt;
            sim.flowPhase = (sim.flowPhase + safeDt * 0.28) % 1;

            if (!sim.userOverride) {
              if (focus === "deadline") {
                const u = clampVal((sim.stepClock - 0.6) / 4.2, 0, 1);
                const ease = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
                const tgt = 100 - 60 * ease; // 100ms -> 40ms
                sim.dispBudget = tgt;
                const snap = Math.round(tgt / 2) * 2;
                if (Math.abs(params.budget - snap) >= 2) {
                  params.budget = snap;
                  syncDockSlider(0, snap, `${snap} ms`);
                }
              } else if (focus === "scaling") {
                const want = sim.stepClock > 3.5 ? "replace" : "accum";
                if (params.traceType !== want) {
                  params.traceType = want;
                  syncDockToggle(0, want === "accum" ? 0 : 1);
                }
                sim.dispBudget += (params.budget - sim.dispBudget) * Math.min(1, safeDt * 5);
              } else {
                sim.dispBudget += (params.budget - sim.dispBudget) * Math.min(1, safeDt * 6);
              }
            } else {
              sim.dispBudget += (params.budget - sim.dispBudget) * Math.min(1, safeDt * 8);
            }
          },
          onParamChange(sim, key, params) {
            if (!sim) return;
            if (key === "budget") {
              sim.userOverride = true;
              sim.dispBudget = params.budget;
            } else if (key === "traceType") {
              sim.userOverride = true;
            }
          }
        },
        render(g, progress, params, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const isThumb = !!ctx.isThumbnail;
          const sim = ctx.sim || { dispBudget: params.budget, flowPhase: 0.42, stepClock: 4, userOverride: true };
          const stepFocus = isThumb ? "free" : (ctx.stepFocus || "free");
          const hKey = ctx.hoverKey || null;

          const budget = isThumb ? 56 : clampVal(sim.dispBudget, 14, 116);
          const lam = clampVal(params.lam, 0, 0.95);
          const traceType = params.traceType === "accum" ? "accum" : "replace";
          const tr = computeStreamingTraces(lam);

          const isStream = stepFocus === "stream";
          const isDeadline = stepFocus === "deadline";
          const isScaling = stepFocus === "scaling";
          const isFree = stepFocus === "free";

          const leftOp = isScaling && hKey !== "deadline" && hKey !== "mem" ? 0.50 : 1.0;
          const rightOp = (isStream || isDeadline) && hKey !== "trace" && hKey !== "mem" ? 0.52 : 1.0;

          // 单步耗时物理量（毫秒）
          const cAct = 12;
          const cUpdStream = 8;
          const tStream = cAct + cUpdStream; // 20 ms 恒定
          const cUpdReplay = 64;
          const tReplayAvg = cAct + cUpdReplay; // 76 ms
          const tReplayTail = 98; // 多轮批抽样尾延迟突发
          const replayMiss = tReplayAvg > budget;
          const replayTailMiss = tReplayTail > budget;
          const streamOk = tStream <= budget;

          /* ==================== 左侧舞台 (x: 52..798) ==================== */
          const lg = S.el("g", { opacity: leftOp });
          g.appendChild(lg);

          S.richText(lg, {
            x: 54, y: 154, w: 460, h: 32,
            text: "单遍经验流通道与硬实时期限 $\\Delta t_{\\max}$",
            fontSize: 18, weight: 800, color: P.navy
          });
          mathPill(lg, S, {
            x: 796, y: 170, w: 268, h: 28, anchor: "end",
            text: replayMiss
              ? `回放违约 · 流式余量 $+${Math.max(0, Math.round(budget - tStream))}\\;\\mathrm{ms}$`
              : replayTailMiss
                ? "回放尾延迟越界 · 流式稳健"
                : "预算宽松 · 拖动 $\\Delta t_{\\max}$ 压测",
            color: replayMiss ? P.red : (replayTailMiss ? P.gold : P.teal),
            bg: replayMiss ? P.redPale : (replayTailMiss ? P.goldPale : P.tealPale),
            fontSize: 12.2
          });

          /* ---- 左上盒：实时单遍经验流传送对比 (y: 194..452) ---- */
          const convHot = hKey === "mem" || isStream;
          lg.appendChild(S.el("rect", {
            x: 54, y: 194, width: 742, height: 258, rx: 12,
            fill: P.white, stroke: convHot ? P.brand : "#CBD5E1",
            "stroke-width": convHot ? 1.8 : 1.25
          }));

          // 顶部到达流导轨 (y: 204..240)
          S.richText(lg, {
            x: 70, y: 206, w: 220, h: 24,
            text: "到达经验流 $(S_t, A_t, R_{t+1})$",
            fontSize: 13.5, weight: 700, color: P.navy
          });
          lg.appendChild(S.el("line", {
            x1: 296, y1: 218, x2: 774, y2: 218,
            stroke: "#CBD5E1", "stroke-width": 2.2, "stroke-dasharray": "6 4"
          }));
          // 平滑滑行的 4 个流式样本胶囊
          for (let k = 0; k < 4; k++) {
            const frac = (sim.flowPhase + k * 0.25) % 1;
            const pxTok = 308 + frac * 436;
            const opTok = frac < 0.08 ? frac / 0.08 : (frac > 0.90 ? (1 - frac) / 0.10 : 1);
            const tokG = S.el("g", { opacity: opTok });
            tokG.appendChild(S.el("rect", {
              x: pxTok - 26, y: 205, width: 52, height: 24, rx: 12,
              fill: P.pale, stroke: P.brand, "stroke-width": 1.3
            }));
            S.tex(tokG, {
              x: pxTok - 24, y: 206, w: 48, h: 22,
              tex: k === 3 ? "\\chi_t" : `\\chi_{t-${3 - k}}`,
              fontSize: 12.2, color: P.brand, align: "center"
            });
            lg.appendChild(tokG);
          }

          // 上轨：经验回放学习 O(N) (y: 248..338)
          lg.appendChild(S.el("rect", {
            x: 70, y: 248, width: 710, height: 88, rx: 10,
            fill: P.redPale, stroke: P.red, "stroke-opacity": 0.42, "stroke-width": 1.3
          }));
          S.richText(lg, {
            x: 84, y: 256, w: 220, h: 24,
            text: "经验回放：$O(N)$ 持续膨胀池",
            fontSize: 13.6, weight: 800, color: P.red
          });
          S.richText(lg, {
            x: 84, y: 282, w: 240, h: 46,
            text: "历史样本堆积留存，每步随机重读多轮小批量，触发梯度突发超时。",
            fontSize: 12.2, weight: 500, color: P.slate, lineHeight: 1.38
          });
          // 可视化不断填满的回放池槽位阵 (12 个槽)
          const bufX = 334, bufY = 264;
          for (let b = 0; b < 12; b++) {
            const fillRatio = b < 9 ? 1 : 0.45 + 0.4 * Math.sin(sim.flowPhase * Math.PI * 2 + b);
            const isSampled = (b === Math.floor(sim.flowPhase * 12) % 12) || (b === (Math.floor(sim.flowPhase * 12) + 5) % 12);
            lg.appendChild(S.el("rect", {
              x: bufX + b * 22, y: bufY, width: 17, height: 54, rx: 4,
              fill: isSampled ? P.red : "#FECACA",
              opacity: clampVal(fillRatio, 0.35, 1),
              stroke: isSampled ? P.navy : P.red, "stroke-width": isSampled ? 1.6 : 0.8
            }));
          }
          // 批量抽样回送标识
          mathPill(lg, S, {
            x: 766, y: 277, w: 150, h: 24, anchor: "end",
            text: "多轮批量重读 $\\times 8$", color: P.red, bg: P.white, fontSize: 11.8
          });
          mathPill(lg, S, {
            x: 766, y: 311, w: 150, h: 24, anchor: "end",
            tex: "\\mathrm{Mem} = O(N)", color: P.red, bg: P.white, fontSize: 12.0
          });

          // 下轨：单遍流式资格迹 O(1) 回放 / O(d) 迹 (y: 348..438)
          lg.appendChild(S.el("rect", {
            x: 70, y: 348, width: 710, height: 90, rx: 10,
            fill: P.tealPale, stroke: P.teal, "stroke-opacity": 0.55, "stroke-width": 1.5
          }));
          S.richText(lg, {
            x: 84, y: 356, w: 232, h: 24,
            text: "单遍流式：$O(1)$ 回放 + $O(d)$ 迹",
            fontSize: 13.6, weight: 800, color: P.teal
          });
          S.richText(lg, {
            x: 84, y: 382, w: 238, h: 48,
            text: "单条样本到达后仅写一次即焚（$|\\mathcal{D}_t|=1$），定长向量 $z_t$ 接管多步信用。",
            fontSize: 12.2, weight: 500, color: P.slate, lineHeight: 1.38
          });
          // 单槽输入 -> 定长资格迹向量 z_t (4 维柱条) -> 读后即弃
          lg.appendChild(S.el("rect", {
            x: 334, y: 368, width: 64, height: 48, rx: 8,
            fill: P.white, stroke: P.teal, "stroke-width": 1.8
          }));
          S.tex(lg, {
            x: 336, y: 373, w: 60, h: 20, tex: "\\chi_t", fontSize: 13.8, color: P.teal
          });
          S.tex(lg, {
            x: 336, y: 393, w: 60, h: 18, tex: "|\\mathcal{D}_t|=1", fontSize: 10.6, color: P.muted
          });
          S.arrow(lg, { x1: 404, y1: 392, x2: 444, y2: 392, color: P.teal, width: 2.2, marker: "arr-teal" });

          // 定长 O(d) 资格迹向量 z_t 盒
          lg.appendChild(S.el("rect", {
            x: 450, y: 360, width: 146, height: 64, rx: 8,
            fill: P.white, stroke: P.brand, "stroke-width": 1.5
          }));
          S.tex(lg, {
            x: 454, y: 362, w: 62, h: 22, tex: "z_t \\in \\mathbb{R}^d", fontSize: 11.4, color: P.brand, align: "left"
          });
          for (let d = 0; d < 4; d++) {
            const hBar = 10 + 26 * Math.pow(0.90 * lam, d);
            lg.appendChild(S.el("rect", {
              x: 468 + d * 28, y: 418 - hBar, width: 18, height: hBar, rx: 3,
              fill: d === 0 ? P.brand : P.teal, opacity: 0.92 - d * 0.14
            }));
          }

          S.arrow(lg, { x1: 602, y1: 392, x2: 636, y2: 392, color: P.muted, width: 1.8, marker: "arr-muted", dashed: true });
          mathPill(lg, S, {
            x: 766, y: 377, w: 122, h: 24, anchor: "end",
            text: "读完即销毁", color: P.slate, bg: P.white, fontSize: 11.8, dashed: true
          });
          mathPill(lg, S, {
            x: 766, y: 410, w: 122, h: 24, anchor: "end",
            tex: "\\mathrm{Mem} = O(d)", color: P.teal, bg: P.white, fontSize: 12.0
          });

          /* ---- 左下盒：硬实时截止期限标尺 + S.draggable 手柄 (y: 468..754) ---- */
          const dlHot = hKey === "deadline" || isDeadline || isFree;
          lg.appendChild(S.el("rect", {
            x: 54, y: 468, width: 742, height: 286, rx: 12,
            fill: P.white, stroke: dlHot ? P.brand : "#CBD5E1",
            "stroke-width": dlHot ? 1.8 : 1.25
          }));
          S.richText(lg, {
            x: 70, y: 478, w: 500, h: 26,
            text: "单步墙钟延迟与硬实时期限（左右拖动 $\\Delta t_{\\max}$ 手柄）",
            fontSize: 14.4, weight: 800, color: P.navy
          });
          mathPill(lg, S, {
            x: 780, y: 491, w: 162, h: 24, anchor: "end",
            tex: `\\Delta t_{\\max} = ${Math.round(budget)}\\;\\mathrm{ms}`,
            color: P.brand, bg: P.pale, fontSize: 12.6
          });

          // 时间标尺映射 [0, 120] ms -> x: 194..756
          const gx0 = 194, gw = 562;
          const sxMs = ms => gx0 + (clampVal(ms, 0, 120) / 120) * gw;
          const xDead = sxMs(budget);

          // 超时红色阴影区 (xDead .. gx0 + gw) 与达标淡绿区 (gx0 .. xDead)
          lg.appendChild(S.el("rect", {
            x: gx0, y: 526, width: Math.max(0, xDead - gx0), height: 142, rx: 4,
            fill: P.greenPale, opacity: 0.72
          }));
          lg.appendChild(S.el("rect", {
            x: xDead, y: 526, width: Math.max(0, gx0 + gw - xDead), height: 142, rx: 4,
            fill: P.redPale, opacity: 0.78
          }));

          // 纵向刻度网格
          [0, 20, 40, 60, 80, 100, 120].forEach(ms => {
            const xx = sxMs(ms);
            lg.appendChild(S.el("line", {
              x1: xx, y1: 526, x2: xx, y2: 672,
              stroke: ms === 0 ? P.slate : "#CBD5E1", "stroke-width": ms === 0 ? 1.6 : 1
            }));
            S.mathLabel(lg, {
              x: xx, y: 684, tex: `${ms}`, size: 11.8, color: P.subtle, anchor: "middle", w: 40, h: 20
            });
          });
          S.mathLabel(lg, {
            x: gx0 + gw + 2, y: 684, tex: "\\mathrm{ms}", size: 11.4, color: P.muted, anchor: "start", w: 32, h: 20
          });

          // 行 1：经验回放单步耗时（12ms 推理 + 64ms 批量梯度 + 22ms 尾峰）
          S.richText(lg, {
            x: 68, y: 544, w: 120, h: 20,
            text: "经验回放", fontSize: 13.2, weight: 800, color: replayMiss ? P.red : P.slate, align: "right"
          });
          S.richText(lg, {
            x: 68, y: 564, w: 120, h: 20,
            text: "多轮批量", fontSize: 12.2, weight: 600, color: replayMiss ? P.red : P.muted, align: "right"
          });
          const wAct = sxMs(cAct) - gx0;
          const wRepUpd = sxMs(tReplayAvg) - sxMs(cAct);
          const wRepTail = sxMs(tReplayTail) - sxMs(tReplayAvg);
          lg.appendChild(S.el("rect", { x: gx0, y: 546, width: wAct, height: 38, rx: 5, fill: P.brandLight }));
          lg.appendChild(S.el("rect", {
            x: gx0 + wAct, y: 546, width: wRepUpd, height: 38, rx: 5,
            fill: replayMiss ? P.red : P.goldLight
          }));
          lg.appendChild(S.el("rect", {
            x: sxMs(tReplayAvg), y: 551, width: wRepTail, height: 28, rx: 4,
            fill: replayTailMiss ? P.redLight : "#FDE68A", "fill-opacity": 0.45,
            stroke: replayTailMiss ? P.red : P.gold, "stroke-width": 1.3, "stroke-dasharray": "4 3"
          }));
          S.tex(lg, {
            x: gx0 + wAct + 6, y: 552, w: wRepUpd - 12, h: 26,
            tex: "\\tau_{\\mathrm{replay}} = 76\\;\\mathrm{ms}",
            fontSize: 12.6, color: P.white, align: "center"
          });
          S.tex(lg, {
            x: sxMs(tReplayAvg) + 2, y: 553, w: wRepTail - 4, h: 24,
            tex: "98", fontSize: 11.4, color: replayTailMiss ? P.red : P.gold, align: "center"
          });

          // 行 2：单遍流式资格迹单步耗时（12ms 推理 + 8ms O(d) 更新 = 20ms）
          S.richText(lg, {
            x: 68, y: 608, w: 120, h: 20,
            text: "单遍流式", fontSize: 13.2, weight: 800, color: streamOk ? P.teal : P.red, align: "right"
          });
          S.richText(lg, {
            x: 68, y: 628, w: 120, h: 20,
            text: "$O(d)$ 迹更新", fontSize: 12.2, weight: 600, color: streamOk ? P.teal : P.red, align: "right"
          });
          const wStrUpd = sxMs(tStream) - sxMs(cAct);
          lg.appendChild(S.el("rect", { x: gx0, y: 610, width: wAct, height: 38, rx: 5, fill: P.brand }));
          lg.appendChild(S.el("rect", {
            x: gx0 + wAct, y: 610, width: wStrUpd, height: 38, rx: 5,
            fill: streamOk ? P.teal : P.red
          }));
          S.mathLabel(lg, {
            x: sxMs(tStream) + 8, y: 629,
            tex: `\\tau_{\\mathrm{stream}} = ${tStream}\\;\\mathrm{ms}\\;${streamOk ? "< \\Delta t_{\\max}" : "> \\Delta t_{\\max}"}`,
            size: 12.8, color: streamOk ? P.teal : P.red, anchor: "start", w: 220, h: 26
          });

          // 硬实时截止竖线 + S.draggable 手柄
          lg.appendChild(S.el("line", {
            x1: xDead, y1: 520, x2: xDead, y2: 674,
            stroke: P.brand, "stroke-width": 2.6, "stroke-dasharray": "6 4"
          }));
          S.draggable(lg, {
            id: "ch17-b1-deadline",
            x: xDead, y: 526, r: 11.5,
            color: P.brand,
            pulse: !isThumb && (isDeadline || isFree),
            ctx,
            onDrag(svgX) {
              const rawMs = ((svgX - gx0) / gw) * 120;
              const snapped = clampVal(Math.round(rawMs / 2) * 2, 14, 116);
              params.budget = snapped;
              sim.dispBudget = snapped;
              sim.userOverride = true;
              syncDockSlider(0, snapped, `${snapped} ms`);
            }
          });

          // 底部实时结论摘要行 (y: 704..744)
          lg.appendChild(S.el("rect", {
            x: 70, y: 704, width: 710, height: 38, rx: 8,
            fill: "#F8FAFC", stroke: "#E2E8F0", "stroke-width": 1.1
          }));
          S.richText(lg, {
            x: 84, y: 711, w: 682, h: 24,
            text: replayMiss
              ? `当前 $\\Delta t_{\\max}=${Math.round(budget)}\\;\\mathrm{ms}$：回放单步 $76\\;\\mathrm{ms}$（尾峰 $98\\;\\mathrm{ms}$）已超时违约；流式仅 $20\\;\\mathrm{ms}$ 稳定达标。`
              : `当前 $\\Delta t_{\\max}=${Math.round(budget)}\\;\\mathrm{ms}$：流式保持 $20\\;\\mathrm{ms}$ 恒定低延迟，${replayTailMiss ? "回放尾峰 $98\\;\\mathrm{ms}$ 仍超限。" : "向左拖动蓝色手柄可压测紧实时期限。"}`,
            fontSize: 12.6, weight: 700, color: replayMiss ? P.red : P.slate
          });

          /* ==================== 中间轻量分隔线 ==================== */
          g.appendChild(S.el("line", {
            x1: 812, y1: 158, x2: 812, y2: 754, stroke: "#E2E8F0", "stroke-width": 1.2
          }));

          /* ==================== 右侧舞台 (x: 826..1548) ==================== */
          const rg = S.el("g", { opacity: rightOp });
          g.appendChild(rg);

          S.richText(rg, {
            x: 828, y: 154, w: 430, h: 32,
            text: "长流内存标度与单遍资格迹对比",
            fontSize: 18, weight: 800, color: P.navy
          });
          mathPill(rg, S, {
            x: 1546, y: 170, w: 230, h: 28, anchor: "end",
            tex: `\\gamma\\lambda = ${tr.gl.toFixed(2)},\\; T \\in [10^2, 10^6]`,
            color: P.teal, bg: P.tealPale, fontSize: 12.2
          });

          /* ---- 右上盒：对数标度内存曲线 T in [10^2, 10^6] (y: 194..482) ---- */
          const scaleHot = hKey === "mem" || isScaling;
          rg.appendChild(S.el("rect", {
            x: 828, y: 194, width: 718, height: 288, rx: 12,
            fill: P.white, stroke: scaleHot ? P.teal : "#CBD5E1",
            "stroke-width": scaleHot ? 1.8 : 1.25
          }));
          S.richText(rg, {
            x: 844, y: 204, w: 450, h: 24,
            text: "跨步内存标度（以特征维数 $d$ 为单位，双对数坐标）",
            fontSize: 13.8, weight: 700, color: P.navy
          });
          mathPill(rg, S, {
            x: 1532, y: 216, w: 188, h: 22, anchor: "end",
            text: "流式恒守 $2d$ · 零增长", color: P.teal, bg: P.tealPale, fontSize: 11.6
          });

          const px = 908, py = 240, pw = 610, ph = 182;
          const sxLogT = logT => px + ((logT - 2) / 4) * pw; // log10(T) in [2, 6]
          const syLogM = logM => py + ph - (clampVal(logM, 0, 4.2) / 4.2) * ph; // log10(Mem/d) in [0, 4.2]

          // 网格线与双对数 KaTeX 刻度
          [0, 1, 2, 3, 4].forEach(lv => {
            const yy = syLogM(lv);
            rg.appendChild(S.el("line", {
              x1: px, y1: yy, x2: px + pw, y2: yy,
              stroke: lv === 0 ? P.slate : "#E2E8F0", "stroke-width": lv === 0 ? 1.5 : 1
            }));
            S.mathLabel(rg, {
              x: px - 10, y: yy, tex: `10^{${lv}}d`,
              size: 11.8, color: P.subtle, anchor: "end", w: 56, h: 20
            });
          });
          [2, 3, 4, 5, 6].forEach(lt => {
            const xx = sxLogT(lt);
            rg.appendChild(S.el("line", {
              x1: xx, y1: py, x2: xx, y2: py + ph,
              stroke: lt === 2 ? P.slate : "#F1F5F9", "stroke-width": lt === 2 ? 1.5 : 1
            }));
            S.mathLabel(rg, {
              x: xx, y: py + ph + 16, tex: `10^{${lt}}`,
              size: 11.8, color: P.subtle, anchor: "middle", w: 46, h: 20
            });
          });
          S.richText(rg, {
            x: px + pw / 2 - 110, y: 452, w: 220, h: 22,
            text: "持续交互流长度 $T$（对数标度）",
            fontSize: 12.6, weight: 700, color: P.slate, align: "center"
          });

          // 经验回放 O(N) 线性增长曲线（log10(N/d) 从 0.4 到 3.9）与禁区淡红渐变
          const repPts = [];
          const strPts = [];
          for (let i = 0; i <= 40; i++) {
            const lt = 2 + (i / 40) * 4;
            const logMemRep = 0.4 + 0.88 * (lt - 2);
            const logMemStr = Math.log10(2.0); // 2d: w + z_t
            repPts.push([sxLogT(lt), syLogM(logMemRep)]);
            strPts.push([sxLogT(lt), syLogM(logMemStr)]);
          }
          // 两线之间差距阴影
          const gapD = [
            `M ${repPts[0][0].toFixed(1)} ${repPts[0][1].toFixed(1)}`,
            ...repPts.slice(1).map(pt => `L ${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`),
            ...strPts.slice().reverse().map(pt => `L ${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`),
            "Z"
          ].join(" ");
          rg.appendChild(S.el("path", { d: gapD, fill: P.redLight, "fill-opacity": 0.08 }));

          const repD = repPts.map((pt, i) => `${i === 0 ? "M" : "L"} ${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`).join(" ");
          const strD = strPts.map((pt, i) => `${i === 0 ? "M" : "L"} ${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`).join(" ");
          rg.appendChild(S.el("path", { d: repD, fill: "none", stroke: P.red, "stroke-width": 3.2, "stroke-linecap": "round" }));
          rg.appendChild(S.el("path", { d: strD, fill: "none", stroke: P.teal, "stroke-width": 3.4, "stroke-linecap": "round" }));

          // 曲线清晰标注（无碰撞定位）
          S.richText(rg, {
            x: sxLogT(4.3), y: syLogM(3.55), w: 230, h: 24,
            text: "经验回放 $O(N)$：随 $T$ 爆涨", fontSize: 12.6, weight: 800, color: P.red
          });
          S.richText(rg, {
            x: sxLogT(4.15), y: syLogM(0.82), w: 250, h: 24,
            text: "单遍流式 $O(d)$：恒定常内存", fontSize: 12.6, weight: 800, color: P.teal
          });
          // 标出 T=10^6 处的内存鸿沟双箭头
          const xEnd = sxLogT(6);
          rg.appendChild(S.el("line", {
            x1: xEnd - 12, y1: repPts[40][1] + 6, x2: xEnd - 12, y2: strPts[40][1] - 6,
            stroke: P.gold, "stroke-width": 2.0, "stroke-dasharray": "4 3"
          }));
          mathPill(rg, S, {
            x: xEnd - 22, y: (repPts[40][1] + strPts[40][1]) * 0.5, w: 122, h: 24, anchor: "end",
            text: "差距 $> 10^3\\times$", color: P.gold, bg: P.goldPale, fontSize: 11.8
          });

          /* ---- 右下盒：单遍重访下的累积迹 vs 替代迹交互对比 (y: 498..754) ---- */
          const trHot = hKey === "trace" || isScaling || isFree;
          rg.appendChild(S.el("rect", {
            x: 828, y: 498, width: 718, height: 256, rx: 12,
            fill: P.white, stroke: trHot ? P.teal : "#CBD5E1",
            "stroke-width": trHot ? 1.8 : 1.25
          }));
          S.richText(rg, {
            x: 844, y: 508, w: 368, h: 24,
            text: "单遍重访序列 $z_t(s_1)$ 对比（点击切换高亮）",
            fontSize: 13.8, weight: 800, color: P.navy
          });

          // 两个画布内直接可点击切换按钮：累积迹 / 替代迹
          const accBtn = S.el("g");
          accBtn.appendChild(S.el("rect", {
            x: 1280, y: 506, width: 116, height: 26, rx: 13,
            fill: traceType === "accum" ? P.goldPale : "#F8FAFC",
            stroke: traceType === "accum" ? P.gold : "#CBD5E1",
            "stroke-width": traceType === "accum" ? 1.9 : 1.1
          }));
          S.richText(accBtn, {
            x: 1286, y: 510, w: 104, h: 20, text: "累积迹（叠加）",
            fontSize: 11.8, weight: 700, color: traceType === "accum" ? P.gold : P.muted, align: "center"
          });
          S.clickable(accBtn, () => {
            params.traceType = "accum";
            sim.userOverride = true;
            syncDockToggle(0, 0);
            if (ctx.rerender) ctx.rerender();
          });
          rg.appendChild(accBtn);

          const repBtn = S.el("g");
          repBtn.appendChild(S.el("rect", {
            x: 1406, y: 506, width: 126, height: 26, rx: 13,
            fill: traceType === "replace" ? P.tealPale : "#F8FAFC",
            stroke: traceType === "replace" ? P.teal : "#CBD5E1",
            "stroke-width": traceType === "replace" ? 1.9 : 1.1
          }));
          S.richText(repBtn, {
            x: 1412, y: 510, w: 114, h: 20, text: "替代迹（置 $1$）",
            fontSize: 11.8, weight: 700, color: traceType === "replace" ? P.teal : P.muted, align: "center"
          });
          S.clickable(repBtn, () => {
            params.traceType = "replace";
            sim.userOverride = true;
            syncDockToggle(0, 1);
            if (ctx.rerender) ctx.rerender();
          });
          rg.appendChild(repBtn);

          // 5 步分组柱状图 (x: 896..1518, y: 556..682)
          const bx0 = 896, by0 = 556, bwTot = 622, bhTot = 126;
          const yMaxZ = Math.max(2.2, tr.peakAcc * 1.14);
          const syZ = v => by0 + bhTot - (clampVal(v, 0, yMaxZ) / yMaxZ) * bhTot;

          [0, 1.0, 2.0].forEach(lv => {
            if (lv <= yMaxZ + 0.05) {
              const yy = syZ(lv);
              rg.appendChild(S.el("line", {
                x1: bx0, y1: yy, x2: bx0 + bwTot, y2: yy,
                stroke: lv === 1 ? P.teal : (lv === 0 ? P.slate : "#E2E8F0"),
                "stroke-width": lv === 1 ? 1.5 : (lv === 0 ? 1.5 : 1),
                "stroke-dasharray": lv === 1 ? "6 4" : undefined
              }));
              S.mathLabel(rg, {
                x: bx0 - 8, y: yy, tex: lv.toFixed(1),
                size: 11.5, color: lv === 1 ? P.teal : P.subtle, anchor: "end", w: 38, h: 18
              });
            }
          });
          S.mathLabel(rg, {
            x: bx0 + bwTot - 4, y: syZ(1.0) - 12,
            tex: "\\text{替代迹封顶 } 1.0", size: 11.2, color: P.teal, anchor: "end", w: 120, h: 18
          });

          const slotW = bwTot / tr.rows.length;
          tr.rows.forEach((r, i) => {
            const cx = bx0 + i * slotW + slotW * 0.5;
            const barW = 30;
            const hAcc = Math.max(2, by0 + bhTot - syZ(r.zAcc));
            const hRep = Math.max(2, by0 + bhTot - syZ(r.zRep));
            const accOp = traceType === "accum" ? 1.0 : 0.36;
            const repOp = traceType === "replace" ? 1.0 : 0.36;

            // 累积迹柱
            rg.appendChild(S.el("rect", {
              x: cx - barW - 3, y: syZ(r.zAcc), width: barW, height: hAcc, rx: 4,
              fill: r.zAcc > 1.01 ? P.gold : P.goldLight, opacity: accOp,
              stroke: traceType === "accum" && r.zAcc > 1.01 ? P.navy : "none", "stroke-width": 1.2
            }));
            S.mathLabel(rg, {
              x: cx - barW / 2 - 3, y: Math.max(by0 - 10, syZ(r.zAcc) - 10),
              tex: r.zAcc.toFixed(2), size: 11.0, color: P.gold, anchor: "middle", w: 44, h: 16, opacity: accOp
            });

            // 替代迹柱
            rg.appendChild(S.el("rect", {
              x: cx + 3, y: syZ(r.zRep), width: barW, height: hRep, rx: 4,
              fill: P.teal, opacity: repOp,
              stroke: traceType === "replace" && r.hit ? P.navy : "none", "stroke-width": 1.2
            }));
            S.mathLabel(rg, {
              x: cx + barW / 2 + 3, y: Math.max(by0 - 10, syZ(r.zRep) - 10),
              tex: r.zRep.toFixed(2), size: 11.0, color: P.teal, anchor: "middle", w: 44, h: 16, opacity: repOp
            });

            // 底部时间步与访问态标签
            S.mathLabel(rg, {
              x: cx, y: by0 + bhTot + 15,
              tex: `t=${r.t}:\\;${r.stateTex}`,
              size: 11.8, color: r.hit ? P.brand : P.muted, anchor: "middle", w: 88, h: 20
            });
          });

          // 底部解读行 (y: 716..746)
          S.richText(rg, {
            x: 844, y: 714, w: 686, h: 32,
            text: traceType === "accum"
              ? `当前高亮“累积迹”：第 $3$ 步连续重访 $s_1$ 使 $z_3(s_1) = ${tr.peakAcc.toFixed(2)} > 1$，高 $\\lambda$ 单遍更新易引发步长过冲。`
              : `当前高亮“替代迹”：每次访问 $s_1$ 直接置 $z_t(s_1)\\leftarrow 1$（峰值恒为 $1.00$），在 $O(d)$ 内存下稳健控幅。`,
            fontSize: 12.6, weight: 700, color: traceType === "accum" ? P.gold : P.teal
          });

          /* ==================== 底部联动 KaTeX 公式条 (y: 772..832) ==================== */
          S.linkedEq(g, {
            x: 52, y: 772, w: 1496, h: 60, fontSize: 16.4, ctx,
            tokens: [
              { tex: "|\\mathcal{D}_t| = 1,\\; \\mathrm{Mem} = O(d)", key: "mem", color: P.brand, bg: P.pale, w: 274 },
              { tex: "\\quad\\cdot\\quad", w: 40 },
              {
                tex: traceType === "replace"
                  ? "z_t(S_t) = 1,\\; z_t(s) = \\gamma\\lambda z_{t-1}(s)"
                  : "z_t = \\gamma\\lambda z_{t-1} + \\phi(S_t)",
                key: "trace", color: P.teal, bg: P.tealPale, w: traceType === "replace" ? 344 : 264
              },
              { tex: "\\quad\\cdot\\quad", w: 40 },
              { tex: "C_{\\mathrm{act}} + C_{\\mathrm{upd}} \\le \\Delta t_{\\max}", key: "deadline", color: P.gold, bg: P.goldPale, w: 288 }
            ]
          });
        }
      },

      /* ====================================================================
         节拍 2（算法）：离策略流式偏差与强调 TD（ETD）跟随迹 F_t 实时步进器
         ==================================================================== */
      {
        tag: "算法",
        shortTitle: "强调 TD 跟随迹步进",
        title: "离策略流式偏差与强调 $\\mathrm{TD}$（$\\mathrm{ETD}$）跟随迹 $F_t$ 实时步进器",
        core: "强调 $\\mathrm{ETD}(\\lambda)$ 以标量跟随迹 $F_t$ 沿目标策略 $\\pi$ 累积关注度，纠偏离策略发散",
        caption: "观察三态离策略环上标准 TD 发散而 ETD 借跟随迹 $F_t$ 稳健收敛；点击状态节点切换关注度 $I(s)$，或点击下方“推进 1 步 / 推进 20 步 / 重置”逐步检查。",
        footer: "第 17 章 · 17.4 离策略流式两/三态反例与强调 TD（ETD）实时单遍步进",
        steps: [
          {
            short: "离策略分布失配与标准 $\\mathrm{TD}$ 发散",
            focus: "mismatch",
            duration: 7.0,
            caption: "先看离策略分布失配：行为策略 $b$ 高频停留在外围 $s_1, s_2$（$\\rho = 3.0$），而目标策略 $\\pi$ 以 $90\\%$ 概率汇聚枢纽 $s_3$。按行为分布直接自举使标准离策略 $\\mathrm{TD}$ 权重误差 $\\|\\theta_t - \\theta^\\star\\|_2$ 持续发散。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              params.rho = 3.00;
              params.lam = 0.25;
              params.gamma = 0.90;
              syncDockSlider(0, 3.00, "3.00");
              syncDockSlider(1, 0.25, "0.25");
              syncDockSlider(2, 0.90, "0.90");
              const fresh = createBeat2Sim(params, [1.0, 1.0, 1.0]);
              Object.assign(sim, fresh);
              for (let k = 0; k < 12; k++) advanceBeat2OneStep(sim, params);
            }
          },
          {
            short: "跟随迹 $F_t$ 沿目标策略 $\\pi$ 传递权重",
            focus: "followon",
            duration: 7.2,
            caption: "聚焦左侧环图与右下遥测：每步仅用 $O(1)$ 标量递推 $F_t = \\rho_{t-1}\\gamma F_{t-1} + I_t$。每当进入目标常访枢纽 $s_3$（$\\rho > 1$），跟随迹便将上游关注度汇聚到 $s_3$，令稳态强调权重 $m_3$ 远高于 $m_1, m_2$。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              if (sim.stepCount < 18) {
                for (let k = sim.stepCount; k < 20; k++) advanceBeat2OneStep(sim, params);
              }
            }
          },
          {
            short: "强调权重 $M_t$ 驱动 $\\mathrm{ETD}(\\lambda)$ 平滑收敛",
            focus: "converge",
            duration: 7.0,
            caption: "聚焦右上误差轨迹：以强调权重 $M_t = \\lambda I_t + (1-\\lambda)F_t$ 重加权当前特征后，枢纽 $s_3$ 的纠偏更新压过外围自举偏移，$\\mathrm{ETD}(\\lambda)$ 权重误差沿蓝绿曲线单调趋近真值 $\\theta^\\star = 0$。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              if (sim.stepCount < 38) {
                for (let k = sim.stepCount; k < 42; k++) advanceBeat2OneStep(sim, params);
              }
            }
          },
          {
            short: "点击调节关注度 $I(s)$ 与手动步进",
            focus: "free",
            duration: 6.8,
            caption: "自由探索模式：直接点击左侧环上的 $s_1, s_2, s_3$ 节点循环调整关注度 $I(s) \\in \\{0.5, 1.0, 2.0\\}$，或使用下方“推进 1 步”“推进 20 步”“重置”与滑块检验全参数区间。",
            onEnter(sim) {
              sim.userOverride = false;
              sim.stepClock = 0;
            }
          }
        ],
        controls: [
          {
            id: "rho",
            type: "slider",
            label: "离策略比 $\\rho$",
            min: 1.00, max: 4.00, step: 0.10, default: 3.00,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "lam",
            type: "slider",
            label: "迹衰减 $\\lambda$",
            min: 0.00, max: 0.80, step: 0.05, default: 0.25,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "gamma",
            type: "slider",
            label: "折扣率 $\\gamma$",
            min: 0.55, max: 0.95, step: 0.05, default: 0.90,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "step1",
            type: "button",
            label: "推进 1 步",
            tone: "teal",
            onClick: (p, sim, h) => {
              if (sim) sim.userOverride = true;
              h.step(1);
            }
          },
          {
            id: "step20",
            type: "button",
            label: "推进 20 步",
            tone: "gold",
            onClick: (p, sim, h) => {
              if (sim) sim.userOverride = true;
              h.step(20);
            }
          },
          {
            id: "reset",
            type: "button",
            label: "重置",
            onClick: (p, sim, h) => {
              if (sim) {
                const keepI = sim.Ivec ? sim.Ivec.slice() : [1.0, 1.0, 1.0];
                Object.assign(sim, createBeat2Sim(p, keepI));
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
          stepOnce(sim, params) {
            advanceBeat2OneStep(sim, params);
          },
          runBatch(sim, n, params) {
            const count = clampVal(Math.round(n || 1), 1, 60);
            for (let k = 0; k < count; k++) advanceBeat2OneStep(sim, params);
          },
          step(sim, dt, params, stepInfo) {
            if (!sim) return;
            const safeDt = Math.min(0.06, Math.max(0.001, dt));
            const focus = (stepInfo && stepInfo.stepFocus) || "free";
            sim.stepClock += safeDt;
            sim.pulseClock = Math.min(1, sim.pulseClock + safeDt * 2.4);

            // 讲解播放时以平静节奏自动步进（每 ~0.42s 推进 1 步，最多到 65 步防止溢出）
            if (!sim.userOverride && focus !== "free") {
              sim.autoAccum += safeDt;
              if (sim.autoAccum >= 0.42 && sim.stepCount < 68) {
                sim.autoAccum -= 0.42;
                advanceBeat2OneStep(sim, params);
              }
            }
          },
          onParamChange(sim, key, params) {
            if (!sim) return;
            sim.userOverride = true;
            const keepI = sim.Ivec ? sim.Ivec.slice() : [1.0, 1.0, 1.0];
            const prevSteps = clampVal(sim.stepCount, 12, 50);
            Object.assign(sim, createBeat2Sim(params, keepI));
            sim.userOverride = true;
            for (let k = 0; k < prevSteps; k++) advanceBeat2OneStep(sim, params);
          }
        },
        render(g, progress, params, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const isThumb = !!ctx.isThumbnail;
          let sim = ctx.sim;
          if (!sim) {
            sim = createBeat2Sim(params);
            for (let k = 0; k < 45; k++) advanceBeat2OneStep(sim, params);
          } else if (isThumb && sim.stepCount < 30) {
            const snap = createBeat2Sim(params, sim.Ivec);
            for (let k = 0; k < 46; k++) advanceBeat2OneStep(snap, params);
            sim = snap;
          }

          const stepFocus = isThumb ? "free" : (ctx.stepFocus || "free");
          const hKey = ctx.hoverKey || null;
          const sys = computeRingSystem(params.gamma, params.lam, params.rho, sim.Ivec);

          const isMismatch = stepFocus === "mismatch";
          const isFollowon = stepFocus === "followon";
          const isConverge = stepFocus === "converge";

          const leftOp = isConverge && hKey !== "followon" && hKey !== "emphasis" ? 0.50 : 1.0;
          const rightOp = isFollowon && hKey !== "update" && hKey !== "trace" ? 0.56 : 1.0;

          /* ==================== 左侧舞台：三态离策略流式环 (x: 52..798) ==================== */
          const lg = S.el("g", { opacity: leftOp });
          g.appendChild(lg);

          S.richText(lg, {
            x: 54, y: 154, w: 486, h: 32,
            text: "三态离策略流式环（点击节点调节关注度 $I(s)$）",
            fontSize: 17.8, weight: 800, color: P.navy
          });
          mathPill(lg, S, {
            x: 796, y: 170, w: 196, h: 28, anchor: "end",
            tex: `t = ${sim.stepCount},\\; \\rho_{\\mathrm{hub}} = ${sys.rhoHub.toFixed(2)}`,
            color: P.brand, bg: P.pale, fontSize: 12.6
          });

          // 环图主画布 (x: 54..796, y: 194..620)
          const ringHot = hKey === "followon" || hKey === "emphasis" || isFollowon;
          lg.appendChild(S.el("rect", {
            x: 54, y: 194, width: 742, height: 426, rx: 12,
            fill: P.white, stroke: ringHot ? P.teal : "#CBD5E1",
            "stroke-width": ringHot ? 1.8 : 1.25
          }));

          // 顶部策略分布简明对照条
          S.richText(lg, {
            x: 72, y: 204, w: 430, h: 24,
            text: `行为策略 $b(a_{\\mathrm{hub}})=${sys.qb.toFixed(2)}$ vs 目标策略 $\\pi(a_{\\mathrm{hub}})=0.90$`,
            fontSize: 13.0, weight: 700, color: P.slate
          });
          mathPill(lg, S, {
            x: 780, y: 216, w: 238, h: 24, anchor: "end",
            tex: `d_\\mu(s_3)=${sys.dmu[2].toFixed(2)} \\to m_3=${sys.m[2].toFixed(2)}`,
            color: P.teal, bg: P.tealPale, fontSize: 12.0
          });

          // 三个节点坐标（慷慨留白，零拥挤）
          const nodes = [
            { idx: 0, x: 208, y: 314, tex: "s_1", phiTex: "(1,\\,1)", pillX: 70, pillY: 256 },
            { idx: 1, x: 208, y: 520, tex: "s_2", phiTex: "(-0.8,\\,1.1)", pillX: 70, pillY: 560 },
            { idx: 2, x: 584, y: 416, tex: "s_3", phiTex: "(0.2,\\,2.0)", pillX: 506, pillY: 256 }
          ];

          const curFrom = sim.prevState;
          const curTo = sim.state;

          // 绘制转移有向弧（外围漫游虚线 + 目标汇聚枢纽实线）
          const edges = [
            { from: 0, to: 2, qx: 406, qy: 318, hub: true, lx: 412, ly: 314 },
            { from: 1, to: 2, qx: 406, qy: 516, hub: true, lx: 412, ly: 526 },
            { from: 0, to: 1, qx: 146, qy: 417, hub: false, lx: 112, ly: 417 },
            { from: 1, to: 0, qx: 268, qy: 417, hub: false, lx: 298, ly: 417 },
            { from: 2, to: 0, qx: 386, qy: 388, hub: false, lx: 388, ly: 392 },
            { from: 2, to: 1, qx: 386, qy: 448, hub: false, lx: 388, ly: 454 }
          ];

          edges.forEach(e => {
            const A = nodes[e.from];
            const B = nodes[e.to];
            const ang1 = Math.atan2(e.qy - A.y, e.qx - A.x);
            const ang2 = Math.atan2(B.y - e.qy, B.x - e.qx);
            const x1 = A.x + Math.cos(ang1) * 48;
            const y1 = A.y + Math.sin(ang1) * 48;
            const x2 = B.x - Math.cos(ang2) * 52;
            const y2 = B.y - Math.sin(ang2) * 52;
            const isAct = sim.stepCount > 0 && curFrom === e.from && curTo === e.to;

            lg.appendChild(S.el("path", {
              d: `M ${x1.toFixed(1)} ${y1.toFixed(1)} Q ${e.qx} ${e.qy} ${x2.toFixed(1)} ${y2.toFixed(1)}`,
              fill: "none",
              stroke: isAct ? (e.hub ? P.teal : P.gold) : (e.hub ? P.brandLight : "#CBD5E1"),
              "stroke-width": isAct ? 4.0 : (e.hub ? 2.4 : 1.6),
              "stroke-dasharray": e.hub ? undefined : "6 4",
              "marker-end": `url(#${isAct ? (e.hub ? "arr-teal" : "arr-gold") : (e.hub ? "arr-brand" : "arr-muted")})`
            }));

            // 活动转移运动光点
            if (isAct && !isThumb) {
              const u = S.easeOut(sim.pulseClock);
              const pxDot = (1 - u) * (1 - u) * x1 + 2 * (1 - u) * u * e.qx + u * u * x2;
              const pyDot = (1 - u) * (1 - u) * y1 + 2 * (1 - u) * u * e.qy + u * u * y2;
              lg.appendChild(S.el("circle", {
                cx: pxDot, cy: pyDot, r: 6.5,
                fill: e.hub ? P.teal : P.gold, stroke: P.white, "stroke-width": 2
              }));
            }
          });

          // s_3 -> s_3 自环（枢纽高频滞留，跟随迹在此不断累积）
          const isSelfHub = sim.stepCount > 0 && curFrom === 2 && curTo === 2;
          lg.appendChild(S.el("path", {
            d: "M 626 382 C 724 316, 724 516, 626 450",
            fill: "none",
            stroke: isSelfHub ? P.teal : P.brand,
            "stroke-width": isSelfHub ? 4.2 : 2.6,
            "marker-end": `url(#${isSelfHub ? "arr-teal" : "arr-brand"})`
          }));
          if (isSelfHub && !isThumb) {
            const u = S.easeOut(sim.pulseClock);
            const om = 1 - u;
            const pxLoop = om * om * om * 626 + 3 * om * om * u * 724 + 3 * om * u * u * 724 + u * u * u * 626;
            const pyLoop = om * om * om * 382 + 3 * om * om * u * 316 + 3 * om * u * u * 516 + u * u * u * 450;
            lg.appendChild(S.el("circle", {
              cx: pxLoop, cy: pyLoop, r: 6.5,
              fill: P.teal, stroke: P.white, "stroke-width": 2
            }));
          }
          S.mathLabel(lg, {
            x: 724, y: 416,
            tex: `\\pi=0.90`, size: 12.2, color: isSelfHub ? P.teal : P.brand,
            anchor: "middle", w: 78, h: 22, bg: P.white, border: isSelfHub ? P.teal : "#CBD5E1"
          });
          S.mathLabel(lg, {
            x: 416, y: 314,
            tex: `\\rho=${sys.rhoHub.toFixed(2)}`, size: 12.2, color: P.teal,
            anchor: "middle", w: 88, h: 22, bg: P.tealPale, border: P.teal
          });
          S.mathLabel(lg, {
            x: 112, y: 417,
            tex: `\\rho=${sys.rhoPer.toFixed(2)}`, size: 11.4, color: P.muted,
            anchor: "middle", w: 78, h: 20, bg: "#F8FAFC", border: "#CBD5E1"
          });

          // 绘制 3 个可点击状态节点（带强调权重光环与关注度 I(s) 切换标签）
          const maxM = Math.max(1.5, ...sys.m);
          nodes.forEach(nd => {
            const mVal = sys.m[nd.idx];
            const dVal = sys.dmu[nd.idx];
            const iVal = sim.Ivec[nd.idx];
            const isCur = sim.state === nd.idx;
            const haloR = 48 + 20 * clampVal(mVal / maxM, 0.12, 1.0);

            const ng = S.el("g");
            // 强调权重光环（视觉直觉：m_3 远高于 m_1, m_2）
            ng.appendChild(S.el("circle", {
              cx: nd.x, cy: nd.y, r: haloR,
              fill: nd.idx === 2 ? P.tealLight : P.brandLight,
              "fill-opacity": isCur ? 0.24 : 0.12,
              stroke: nd.idx === 2 ? P.teal : P.brand,
              "stroke-opacity": isCur ? 0.72 : 0.28,
              "stroke-width": isCur ? 2.0 : 1.1,
              "stroke-dasharray": isCur ? undefined : "4 3"
            }));

            // 主圆节点
            ng.appendChild(S.el("circle", {
              cx: nd.x, cy: nd.y, r: 44,
              fill: isCur ? (nd.idx === 2 ? P.tealPale : P.pale) : P.white,
              stroke: isCur ? (nd.idx === 2 ? P.teal : P.brand) : "#64748B",
              "stroke-width": isCur ? 3.2 : 2.0,
              filter: isCur ? "url(#rlm-shadow)" : undefined
            }));
            S.tex(ng, {
              x: nd.x - 36, y: nd.y - 32, w: 72, h: 28,
              tex: nd.tex, fontSize: 19, color: nd.idx === 2 ? P.teal : P.navy
            });
            S.tex(ng, {
              x: nd.x - 42, y: nd.y - 2, w: 84, h: 20,
              tex: `\\phi=${nd.phiTex}`, fontSize: 10.6, color: P.muted
            });
            S.tex(ng, {
              x: nd.x - 38, y: nd.y + 18, w: 76, h: 20,
              tex: `m=${mVal.toFixed(2)}`, fontSize: 11.4, color: nd.idx === 2 ? P.teal : P.brand
            });

            // 点击节点循环调节 I(s_i) ∈ {0.5, 1.0, 2.0}
            S.clickable(ng, () => {
              const curPos = INTEREST_LEVELS.findIndex(v => Math.abs(v - sim.Ivec[nd.idx]) < 0.05);
              sim.Ivec[nd.idx] = INTEREST_LEVELS[(curPos + 1) % INTEREST_LEVELS.length];
              sim.userOverride = true;
              if (ctx.rerender) ctx.rerender();
            });
            lg.appendChild(ng);

            // 旁边可点击关注度胶囊 I(s_i) 与行为占比 d_μ
            const ig = S.el("g");
            ig.appendChild(S.el("rect", {
              x: nd.pillX, y: nd.pillY, width: 174, height: 34, rx: 8,
              fill: iVal > 1.2 ? P.goldPale : "#F8FAFC",
              stroke: iVal > 1.2 ? P.gold : "#CBD5E1", "stroke-width": 1.3
            }));
            S.tex(ig, {
              x: nd.pillX + 4, y: nd.pillY + 4, w: 166, h: 26,
              tex: `I(${nd.tex})=${iVal.toFixed(1)},\\; d_\\mu=${dVal.toFixed(2)}`,
              fontSize: 11.8, color: iVal > 1.2 ? P.gold : P.slate, align: "center"
            });
            S.clickable(ig, () => {
              const curPos = INTEREST_LEVELS.findIndex(v => Math.abs(v - sim.Ivec[nd.idx]) < 0.05);
              sim.Ivec[nd.idx] = INTEREST_LEVELS[(curPos + 1) % INTEREST_LEVELS.length];
              sim.userOverride = true;
              if (ctx.rerender) ctx.rerender();
            });
            lg.appendChild(ig);
          });

          // 环图底部图例说明
          S.richText(lg, {
            x: 72, y: 590, w: 708, h: 22,
            text: "外环半径按稳态强调权重 $m_s$ 缩放：枢纽 $s_3$ 汇集上游流量（$m_3 / m_1 = " + (sys.m[2] / Math.max(0.01, sys.m[0])).toFixed(1) + "\\times$），彻底压过外围自举偏差。",
            fontSize: 12.2, weight: 600, color: P.slate
          });

          /* ---- 左下盒：当前单步跟随迹与强调权重实时算式卡 (y: 634..754) ---- */
          lg.appendChild(S.el("rect", {
            x: 54, y: 634, width: 742, height: 120, rx: 12,
            fill: "#F8FAFC", stroke: "#CBD5E1", "stroke-width": 1.25
          }));
          const cards2 = [
            {
              x: 70, w: 222, title: "当前重要性比", color: P.gold, bg: P.goldPale,
              tex: `\\rho_t = ${sim.rhoCur.toFixed(2)}`,
              sub: sim.lastActionHub ? "目标动作 $a_{\\mathrm{hub}}$" : "探索动作 $a_{\\mathrm{per}}$",
              hot: hKey === "followon"
            },
            {
              x: 308, w: 232, title: "跟随迹（单标量）", color: P.brand, bg: P.pale,
              tex: `F_t = ${sim.F.toFixed(2)}`,
              sub: `$\\rho_{t-1}\\gamma F_{t-1} + I_t$`,
              hot: hKey === "followon" || isFollowon
            },
            {
              x: 556, w: 224, title: "当前强调权重", color: P.teal, bg: P.tealPale,
              tex: `M_t = ${sim.M.toFixed(2)}`,
              sub: `$\\lambda I_t + (1-\\lambda)F_t$`,
              hot: hKey === "emphasis" || isConverge
            }
          ];
          cards2.forEach(c => {
            lg.appendChild(S.el("rect", {
              x: c.x, y: 648, width: c.w, height: 92, rx: 10,
              fill: c.bg, stroke: c.color,
              "stroke-opacity": c.hot ? 0.95 : 0.42, "stroke-width": c.hot ? 2.1 : 1.25
            }));
            S.richText(lg, {
              x: c.x + 8, y: 654, w: c.w - 16, h: 20,
              text: c.title, fontSize: 12.2, weight: 700, color: c.color, align: "center"
            });
            S.tex(lg, {
              x: c.x + 8, y: 676, w: c.w - 16, h: 32,
              tex: c.tex, fontSize: 18.0, color: P.navy, align: "center"
            });
            S.richText(lg, {
              x: c.x + 8, y: 712, w: c.w - 16, h: 22,
              text: c.sub, fontSize: 11.4, weight: 600, color: P.muted, align: "center"
            });
          });

          /* ==================== 中间轻量分隔线 ==================== */
          g.appendChild(S.el("line", {
            x1: 812, y1: 158, x2: 812, y2: 754, stroke: "#E2E8F0", "stroke-width": 1.2
          }));

          /* ==================== 右侧舞台：同步步进轨迹与遥测 (x: 826..1548) ==================== */
          const rg = S.el("g", { opacity: rightOp });
          g.appendChild(rg);

          const tdDiverges = sys.eTD.lmin < 0;
          S.richText(rg, {
            x: 828, y: 154, w: 460, h: 32,
            text: "同步步进权重误差与 $F_t, M_t, \\rho_t$ 遥测",
            fontSize: 17.8, weight: 800, color: P.navy
          });
          mathPill(rg, S, {
            x: 1546, y: 170, w: 230, h: 28, anchor: "end",
            text: tdDiverges ? "离策略失稳：TD 发散 · ETD 收敛" : "近同策略：二者皆稳健收敛",
            color: tdDiverges ? P.red : P.teal,
            bg: tdDiverges ? P.redPale : P.tealPale,
            fontSize: 12.0
          });

          /* ---- 右上盒：权重误差 ||θ_t - θ*||_2 曲线 (y: 194..490) ---- */
          const trajHot = hKey === "update" || isMismatch || isConverge;
          rg.appendChild(S.el("rect", {
            x: 828, y: 194, width: 718, height: 296, rx: 12,
            fill: P.white, stroke: trajHot ? P.teal : "#CBD5E1",
            "stroke-width": trajHot ? 1.8 : 1.25
          }));
          S.richText(rg, {
            x: 844, y: 204, w: 430, h: 26,
            text: "权重误差轨迹 $\\|\\theta_t - \\theta^\\star\\|_2$（真解 $\\theta^\\star = \\mathbf{0}$）",
            fontSize: 13.8, weight: 800, color: P.navy
          });

          const curErrTD = sim.errTDHist[sim.errTDHist.length - 1] || 0;
          const curErrETD = sim.errETDHist[sim.errETDHist.length - 1] || 0;
          mathPill(rg, S, {
            x: 1532, y: 217, w: 242, h: 24, anchor: "end",
            tex: `\\mathrm{TD}:${curErrTD.toFixed(2)}\\;\\mid\\;\\mathrm{ETD}:${curErrETD.toFixed(2)}`,
            color: P.navy, bg: "#F8FAFC", fontSize: 12.0
          });

          const px2 = 896, py2 = 244, pw2 = 620, ph2 = 198;
          const nPts = sim.errTDHist.length;
          const xMaxStep = Math.max(50, nPts - 1);
          const yMaxErr = Math.max(2.6, Math.min(8.0, Math.ceil(Math.max(2.4, ...sim.errTDHist) * 1.12)));
          const sxT = idx => px2 + (idx / Math.max(1, xMaxStep)) * pw2;
          const syE = v => py2 + ph2 - (clampVal(v, 0, yMaxErr) / yMaxErr) * ph2;

          // 网格与刻度
          const yTicks2 = 4;
          for (let i = 0; i <= yTicks2; i++) {
            const yv = (yMaxErr * i) / yTicks2;
            const yy = syE(yv);
            rg.appendChild(S.el("line", {
              x1: px2, y1: yy, x2: px2 + pw2, y2: yy,
              stroke: i === 0 ? P.slate : "#E2E8F0", "stroke-width": i === 0 ? 1.5 : 1
            }));
            S.mathLabel(rg, {
              x: px2 - 8, y: yy, tex: yv.toFixed(1),
              size: 11.6, color: P.subtle, anchor: "end", w: 40, h: 18
            });
          }
          for (let i = 0; i <= 5; i++) {
            const xv = Math.round((xMaxStep * i) / 5);
            const xx = sxT(xv);
            rg.appendChild(S.el("line", {
              x1: xx, y1: py2, x2: xx, y2: py2 + ph2,
              stroke: i === 0 ? P.slate : "#F1F5F9", "stroke-width": i === 0 ? 1.5 : 1
            }));
            S.mathLabel(rg, {
              x: xx, y: py2 + ph2 + 15, tex: `${xv}`,
              size: 11.6, color: P.subtle, anchor: "middle", w: 38, h: 18
            });
          }
          S.richText(rg, {
            x: px2 + pw2 / 2 - 90, y: 462, w: 180, h: 22,
            text: "单遍流步数 $t$", fontSize: 12.6, weight: 700, color: P.slate, align: "center"
          });

          // 零误差参考线
          rg.appendChild(S.el("line", {
            x1: px2, y1: syE(0), x2: px2 + pw2, y2: syE(0),
            stroke: P.green, "stroke-width": 1.6, "stroke-dasharray": "5 4"
          }));

          // 绘制标准 TD 与 ETD 两条误差轨迹
          if (nPts >= 2) {
            const dTD = sim.errTDHist.map((v, i) => `${i === 0 ? "M" : "L"} ${sxT(i).toFixed(1)} ${syE(v).toFixed(1)}`).join(" ");
            const dETD = sim.errETDHist.map((v, i) => `${i === 0 ? "M" : "L"} ${sxT(i).toFixed(1)} ${syE(v).toFixed(1)}`).join(" ");
            rg.appendChild(S.el("path", { d: dTD, fill: "none", stroke: P.red, "stroke-width": 3.0, "stroke-linecap": "round" }));
            rg.appendChild(S.el("path", { d: dETD, fill: "none", stroke: P.teal, "stroke-width": 3.4, "stroke-linecap": "round" }));
          }
          const lastIdx = nPts - 1;
          rg.appendChild(S.el("circle", { cx: sxT(lastIdx), cy: syE(curErrTD), r: 5.2, fill: P.red, stroke: P.white, "stroke-width": 1.6 }));
          rg.appendChild(S.el("circle", { cx: sxT(lastIdx), cy: syE(curErrETD), r: 5.6, fill: P.teal, stroke: P.white, "stroke-width": 1.8 }));

          // 清晰左上图例
          rg.appendChild(S.el("rect", {
            x: px2 + 12, y: py2 + 8, width: 224, height: 52, rx: 8,
            fill: "rgba(255,255,255,0.92)", stroke: "#E2E8F0", "stroke-width": 1.1
          }));
          rg.appendChild(S.el("line", { x1: px2 + 24, y1: py2 + 23, x2: px2 + 50, y2: py2 + 23, stroke: P.red, "stroke-width": 3 }));
          S.richText(rg, { x: px2 + 58, y: py2 + 12, w: 170, h: 22, text: "标准离策略 $\\mathrm{TD}(\\lambda)$", fontSize: 12.2, weight: 700, color: P.red });
          rg.appendChild(S.el("line", { x1: px2 + 24, y1: py2 + 45, x2: px2 + 50, y2: py2 + 45, stroke: P.teal, "stroke-width": 3.2 }));
          S.richText(rg, { x: px2 + 58, y: py2 + 34, w: 170, h: 22, text: "强调 $\\mathrm{ETD}(\\lambda)$", fontSize: 12.2, weight: 700, color: P.teal });

          /* ---- 右下盒：实时 F_t, M_t, ρ_t 柱状与滚动折线遥测 (y: 504..754) ---- */
          const telHot = hKey === "followon" || hKey === "emphasis" || hKey === "trace" || isFollowon;
          rg.appendChild(S.el("rect", {
            x: 828, y: 504, width: 718, height: 250, rx: 12,
            fill: P.white, stroke: telHot ? P.brand : "#CBD5E1",
            "stroke-width": telHot ? 1.8 : 1.25
          }));
          S.richText(rg, {
            x: 844, y: 514, w: 430, h: 24,
            text: "实时跟随迹 $F_t$、强调权重 $M_t$ 与采样比 $\\rho_t$ 步进序列",
            fontSize: 13.6, weight: 800, color: P.navy
          });
          const varWarn = sys.secMoment >= 1.0;
          mathPill(rg, S, {
            x: 1532, y: 526, w: 224, h: 24, anchor: "end",
            tex: `\\gamma^2\\mathbb{E}_b[\\rho^2] = ${sys.secMoment.toFixed(2)}\\;${varWarn ? "\\ge 1" : "< 1"}`,
            color: varWarn ? P.gold : P.teal, bg: varWarn ? P.goldPale : P.tealPale, fontSize: 11.8
          });

          // 左侧实时三柱卡 (x: 844..1048, y: 550..736)
          rg.appendChild(S.el("rect", {
            x: 844, y: 550, width: 204, height: 186, rx: 9,
            fill: "#F8FAFC", stroke: "#E2E8F0", "stroke-width": 1.1
          }));
          const barMax = Math.max(8, sim.F, sim.M, sim.rhoCur) * 1.15;
          const liveBars = [
            { tex: "\\rho_t", val: sim.rhoCur, col: P.gold, x: 874 },
            { tex: "F_t", val: sim.F, col: P.brand, x: 932 },
            { tex: "M_t", val: sim.M, col: P.teal, x: 990 }
          ];
          liveBars.forEach(b => {
            const hMax = 114;
            const bh = Math.max(4, (clampVal(b.val, 0, barMax) / barMax) * hMax);
            const by = 698 - bh;
            rg.appendChild(S.el("rect", { x: b.x, y: 584, width: 32, height: hMax, rx: 5, fill: "#E2E8F0", opacity: 0.45 }));
            rg.appendChild(S.el("rect", { x: b.x, y: by, width: 32, height: bh, rx: 5, fill: b.col }));
            S.mathLabel(rg, { x: b.x + 16, y: Math.max(564, by - 11), tex: b.val.toFixed(1), size: 11.4, color: b.col, w: 46, h: 18 });
            S.mathLabel(rg, { x: b.x + 16, y: 716, tex: b.tex, size: 12.6, color: P.navy, w: 42, h: 20 });
          });

          // 右侧近 36 步滚动折线 (x: 1064..1532, y: 550..736)
          const spX = 1064, spY = 550, spW = 468, spH = 186;
          rg.appendChild(S.el("rect", {
            x: spX, y: spY, width: spW, height: spH, rx: 9,
            fill: "#F8FAFC", stroke: "#E2E8F0", "stroke-width": 1.1
          }));
          const winLen = 36;
          const fSlice = sim.fHist.slice(-winLen);
          const mSlice = sim.mHist.slice(-winLen);
          const rSlice = sim.rhoHist.slice(-winLen);
          const spMax = Math.max(8, ...fSlice, ...mSlice, ...rSlice) * 1.12;
          const ix0 = spX + 44, iy0 = spY + 26, iw = spW - 60, ih = spH - 54;
          const sxSp = k => ix0 + (k / Math.max(1, winLen - 1)) * iw;
          const sySp = v => iy0 + ih - (clampVal(v, 0, spMax) / spMax) * ih;

          // Y 刻度与网格
          [0, 0.5, 1.0].forEach(frac => {
            const v = spMax * frac;
            const yy = sySp(v);
            rg.appendChild(S.el("line", { x1: ix0, y1: yy, x2: ix0 + iw, y2: yy, stroke: "#E2E8F0", "stroke-width": 1 }));
            S.mathLabel(rg, { x: ix0 - 6, y: yy, tex: v.toFixed(0), size: 10.8, color: P.subtle, anchor: "end", w: 34, h: 16 });
          });

          // ρ_t 淡金柱底 + F_t 蓝线 + M_t 青线
          rSlice.forEach((rv, i) => {
            const xx = sxSp(i);
            const hR = Math.max(1.5, iy0 + ih - sySp(rv));
            rg.appendChild(S.el("rect", {
              x: xx - 3.5, y: sySp(rv), width: 7, height: hR, rx: 2,
              fill: P.goldLight, opacity: 0.34
            }));
          });
          if (fSlice.length >= 2) {
            const dF = fSlice.map((v, i) => `${i === 0 ? "M" : "L"} ${sxSp(i).toFixed(1)} ${sySp(v).toFixed(1)}`).join(" ");
            const dM = mSlice.map((v, i) => `${i === 0 ? "M" : "L"} ${sxSp(i).toFixed(1)} ${sySp(v).toFixed(1)}`).join(" ");
            rg.appendChild(S.el("path", { d: dF, fill: "none", stroke: P.brand, "stroke-width": 2.4, "stroke-dasharray": "5 3" }));
            rg.appendChild(S.el("path", { d: dM, fill: "none", stroke: P.teal, "stroke-width": 2.8 }));
          }
          // 迷你内嵌图例
          S.richText(rg, {
            x: ix0 + 4, y: spY + 4, w: iw, h: 20,
            text: "近 $36$ 步波形：金柱 $\\rho_t$ · 蓝虚线 $F_t$ · 青实线 $M_t$",
            fontSize: 11.4, weight: 700, color: P.slate
          });
          S.richText(rg, {
            x: ix0, y: iy0 + ih + 6, w: iw, h: 18,
            text: varWarn
              ? "注：当前 $\\gamma^2\\mathbb{E}_b[\\rho^2]\\ge 1$，连访枢纽时 $F_t$ 呈现高方差脉冲。"
              : "当前二阶矩受控，$F_t$ 与 $M_t$ 围绕稳态平稳波动。",
            fontSize: 11.2, weight: 600, color: varWarn ? P.gold : P.muted
          });

          /* ==================== 底部联动 KaTeX 公式条 (y: 772..832) ==================== */
          S.linkedEq(g, {
            x: 52, y: 772, w: 1496, h: 60, fontSize: 15.8, ctx,
            tokens: [
              { tex: "F_t = \\rho_{t-1}\\gamma F_{t-1} + I_t", key: "followon", color: P.brand, bg: P.pale, w: 256 },
              { tex: "\\;\\cdot\\;", w: 26 },
              { tex: "M_t = \\lambda I_t + (1-\\lambda)F_t", key: "emphasis", color: P.teal, bg: P.tealPale, w: 252 },
              { tex: "\\;\\cdot\\;", w: 26 },
              { tex: "z_t = \\rho_t(\\gamma\\lambda z_{t-1} + M_t\\phi_t)", key: "trace", color: P.gold, bg: P.goldPale, w: 286 },
              { tex: "\\;\\cdot\\;", w: 26 },
              { tex: "\\Delta\\theta_t = \\alpha\\delta_t z_t", key: "update", color: P.navy, bg: "#F1F5F9", w: 168 }
            ]
          });
        }
      },

      /* ====================================================================
         节拍 3（证明）：强调加权矩阵 M 正定性证明：行/列严格对角占优 M-矩阵
         ==================================================================== */
      {
        tag: "证明",
        shortTitle: "强调矩阵 M 正定性证明",
        title: "强调加权矩阵 $M$ 正定性证明：行/列严格对角占优 M-矩阵",
        core: "稳态强调分布 $m^\\top = (d_\\mu\\circ I)^\\top(I-\\gamma P_\\pi)^{-1}$ 使 $M(I-\\gamma P_\\pi)$ 成为严格正定 M-矩阵",
        caption: "点击左侧 $3\\times 3$ 矩阵的行和与列和核对严格对角占优结构，并沿右侧谱曲线拖动离策略比 $\\rho$ 手柄观察特征值穿越零点与二维稳定椭圆演化。",
        footer: "第 17 章 · 17.4 强调分布正定定理（Sutton 等 2016）与 Gershgorin 严格对角占优证明",
        steps: [
          {
            short: "标准 $\\mathrm{TD}$ 列和转负导致失稳",
            focus: "td_fail",
            duration: 7.0,
            caption: "先检验标准离策略矩阵 $K_{\\mathrm{TD}} = D_\\mu(I - \\gamma P_\\pi)$：当离策略比 $\\rho = 3.0$ 时，虽然三行之和皆正，但第 $3$ 列之和已跌为负值，破坏对角占优；右侧最小特征值 $\\lambda_{\\min} < 0$，二维二次型撕裂为红色双曲鞍面。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              params.matMode = "td";
              params.rho = 3.00;
              params.gamma = 0.90;
              sim.dispRho = 3.00;
              sim.hlKind = "col";
              sim.hlIdx = 2;
              syncDockSlider(0, 3.00, "3.00");
              syncDockSlider(1, 0.90, "0.90");
              syncDockToggle(0, 1);
            }
          },
          {
            short: "强调加权 $M$ 恢复行与列严格正和",
            focus: "m_struct",
            duration: 7.2,
            caption: "切换至强调关键矩阵 $K_{\\mathrm{ETD}} = M(I - \\gamma P_\\pi)$：由 $m^\\top = (d_\\mu\\circ I)^\\top(I - \\gamma P_\\pi)^{-1} > \\mathbf{0}^\\top$，矩阵对角全正、非对角全非正，且每行和 $m_i(1-\\gamma) > 0$、每列和 $d_\\mu(s_j)I(s_j) > 0$ 皆严格为正。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              params.matMode = "etd";
              params.rho = 3.00;
              sim.dispRho = 3.00;
              sim.hlKind = "row";
              sim.hlIdx = 0;
              syncDockSlider(0, 3.00, "3.00");
              syncDockToggle(0, 0);
            }
          },
          {
            short: "Gershgorin 定理 $\\Rightarrow \\lambda_{\\min} > 0$ 全域保稳",
            focus: "gershgorin",
            duration: 7.0,
            caption: "聚焦右侧特征值曲线与二维椭圆：对称化矩阵 $S = K + K^\\top$ 严格对角占优且对角全正，由 Gershgorin 圆盘定理所有特征值恒大于零。扫过整个 $\\rho \\in [1, 4.5]$ 区间，标准 TD 坠入红区，ETD 始终闭合收敛。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              params.matMode = "etd";
              sim.dispRho = 1.00;
              params.rho = 1.00;
              sim.hlKind = "col";
              sim.hlIdx = 2;
              syncDockSlider(0, 1.00, "1.00");
              syncDockToggle(0, 0);
            }
          },
          {
            short: "自由拖动 $\\rho$ 与点击行列高亮",
            focus: "free",
            duration: 6.8,
            caption: "自由探索模式：拖动右侧特征值曲线上的 $\\rho$ 手柄、调节折扣率 $\\gamma$，或直接点击左侧 $3\\times 3$ 矩阵任意行和 / 列和卡片逐项验证正定性。",
            onEnter(sim, params) {
              sim.userOverride = false;
              sim.stepClock = 0;
              sim.dispRho = params.rho;
            }
          }
        ],
        controls: [
          {
            id: "rho",
            type: "slider",
            label: "离策略比 $\\rho$",
            min: 1.00, max: 5.00, step: 0.10, default: 3.00,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "gamma",
            type: "slider",
            label: "折扣率 $\\gamma$",
            min: 0.50, max: 0.96, step: 0.02, default: 0.90,
            format: v => Number(v).toFixed(2)
          },
          {
            id: "matMode",
            type: "toggle",
            label: "对比矩阵",
            options: [
              { value: "etd", label: "强调 $M(I-\\gamma P_\\pi)$" },
              { value: "td", label: "标准 $D_\\mu(I-\\gamma P_\\pi)$" }
            ],
            default: "etd"
          }
        ],
        sim: {
          init(params) {
            return {
              dispRho: params.rho,
              hlKind: "col",
              hlIdx: 2,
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
              if (focus === "m_struct") {
                // 平静依次扫过三行与三列，展示行和与列和皆严格正
                const phase = Math.floor(sim.stepClock / 1.15) % 6;
                sim.hlKind = phase < 3 ? "row" : "col";
                sim.hlIdx = phase % 3;
                sim.dispRho += (params.rho - sim.dispRho) * Math.min(1, safeDt * 6);
              } else if (focus === "gershgorin") {
                const u = clampVal((sim.stepClock - 0.4) / 4.8, 0, 1);
                const ease = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
                const tgt = 1.0 + 3.2 * ease; // 1.0 -> 4.2 穿越失稳临界点
                sim.dispRho = tgt;
                const snap = Math.round(tgt * 10) / 10;
                if (Math.abs(params.rho - snap) >= 0.09) {
                  params.rho = snap;
                  syncDockSlider(0, snap, snap.toFixed(2));
                }
              } else {
                sim.dispRho += (params.rho - sim.dispRho) * Math.min(1, safeDt * 6);
              }
            } else {
              sim.dispRho += (params.rho - sim.dispRho) * Math.min(1, safeDt * 8);
            }
          },
          onParamChange(sim, key, params) {
            if (!sim) return;
            if (key === "rho") {
              sim.userOverride = true;
              sim.dispRho = params.rho;
            } else if (key === "matMode" || key === "gamma") {
              sim.userOverride = true;
            }
          }
        },
        render(g, progress, params, S, ctx) {
          ctx = ctx || {};
          const P = S.P;
          const isThumb = !!ctx.isThumbnail;
          const sim = ctx.sim || { dispRho: params.rho, hlKind: "col", hlIdx: 2, stepClock: 4, userOverride: true };
          const stepFocus = isThumb ? "free" : (ctx.stepFocus || "free");
          const hKey = ctx.hoverKey || null;

          const rho = isThumb ? 3.00 : clampVal(sim.dispRho, 1.00, 5.00);
          const gamma = clampVal(params.gamma, 0.50, 0.96);
          const matMode = params.matMode === "td" ? "td" : "etd";
          const isETD = matMode === "etd";
          const sys = computeRingSystem(gamma, 0.0, rho, [1.0, 1.0, 1.0]);

          const isTdFail = stepFocus === "td_fail";
          const isMStruct = stepFocus === "m_struct";
          const isGersh = stepFocus === "gershgorin";
          const isFree = stepFocus === "free";

          const leftOp = isGersh && hKey !== "kmat" && hKey !== "sums" && hKey !== "mvec" ? 0.54 : 1.0;
          const rightOp = isMStruct && hKey !== "pd" ? 0.54 : 1.0;

          /* ==================== 左侧舞台：交互式 3×3 M-矩阵验证器 (x: 52..810) ==================== */
          const lg = S.el("g", { opacity: leftOp });
          g.appendChild(lg);

          S.richText(lg, {
            x: 54, y: 154, w: 430, h: 32,
            text: isETD ? "强调关键矩阵 $K_{\\mathrm{ETD}} = M(I - \\gamma P_\\pi)$" : "标准离策略矩阵 $K_{\\mathrm{TD}} = D_\\mu(I - \\gamma P_\\pi)$",
            fontSize: 17.6, weight: 800, color: isETD ? P.teal : P.red
          });

          // 画布内切换按钮（强调 K_ETD / 标准 K_TD）
          const swETD = S.el("g");
          swETD.appendChild(S.el("rect", {
            x: 556, y: 156, width: 122, height: 28, rx: 14,
            fill: isETD ? P.tealPale : "#F8FAFC",
            stroke: isETD ? P.teal : "#CBD5E1", "stroke-width": isETD ? 1.9 : 1.1
          }));
          S.richText(swETD, {
            x: 562, y: 161, w: 110, h: 20, text: "强调 $K_{\\mathrm{ETD}}$",
            fontSize: 12.2, weight: 700, color: isETD ? P.teal : P.muted, align: "center"
          });
          S.clickable(swETD, () => {
            params.matMode = "etd";
            sim.userOverride = true;
            syncDockToggle(0, 0);
            if (ctx.rerender) ctx.rerender();
          });
          lg.appendChild(swETD);

          const swTD = S.el("g");
          swTD.appendChild(S.el("rect", {
            x: 686, y: 156, width: 122, height: 28, rx: 14,
            fill: !isETD ? P.redPale : "#F8FAFC",
            stroke: !isETD ? P.red : "#CBD5E1", "stroke-width": !isETD ? 1.9 : 1.1
          }));
          S.richText(swTD, {
            x: 692, y: 161, w: 110, h: 20, text: "标准 $K_{\\mathrm{TD}}$",
            fontSize: 12.2, weight: 700, color: !isETD ? P.red : P.muted, align: "center"
          });
          S.clickable(swTD, () => {
            params.matMode = "td";
            sim.userOverride = true;
            syncDockToggle(0, 1);
            if (ctx.rerender) ctx.rerender();
          });
          lg.appendChild(swTD);

          // 3×3 矩阵主容器 (x: 54..808, y: 194..614)
          const matHot = hKey === "kmat" || hKey === "sums" || isMStruct || isTdFail;
          lg.appendChild(S.el("rect", {
            x: 54, y: 194, width: 754, height: 420, rx: 12,
            fill: P.white, stroke: matHot ? (isETD ? P.teal : P.red) : "#CBD5E1",
            "stroke-width": matHot ? 1.8 : 1.25
          }));

          // 顶部说明横条（权重向量 m 或 d_μ）
          const mvecHot = hKey === "mvec";
          lg.appendChild(S.el("rect", {
            x: 70, y: 206, width: 722, height: 34, rx: 8,
            fill: mvecHot ? P.pale : (isETD ? P.tealPale : P.redPale),
            stroke: mvecHot ? P.brand : (isETD ? P.teal : P.red),
            "stroke-opacity": mvecHot ? 0.95 : 0.36, "stroke-width": mvecHot ? 2.0 : 1.1
          }));
          S.richText(lg, {
            x: 78, y: 211, w: 706, h: 24,
            text: isETD
              ? `稳态强调分布 $m = (${sys.m[0].toFixed(2)},\\; ${sys.m[1].toFixed(2)},\\; ${sys.m[2].toFixed(2)})^\\top > \\mathbf{0}$ · 点击任意行和或列和聚焦校验`
              : `行为分布 $d_\\mu = (${sys.dmu[0].toFixed(2)},\\; ${sys.dmu[1].toFixed(2)},\\; ${sys.dmu[2].toFixed(2)})^\\top$ · 注意第 $3$ 列和跌破零点`,
            fontSize: 12.8, weight: 700, color: mvecHot ? P.brand : (isETD ? P.teal : P.red), align: "center"
          });

          const Kmat = isETD ? sys.Ketd : sys.Ktd;
          const rSums = isETD ? sys.rowSumETD : sys.rowSumTD;
          const cSums = isETD ? sys.colSumETD : sys.colSumTD;

          // 3×3 矩阵几何参数
          const gx = 128, gy = 282, cw = 152, ch = 76;
          const hlKind = hKey === "sums" ? sim.hlKind : sim.hlKind;
          const hlIdx = clampVal(sim.hlIdx, 0, 2);

          // 列标题 (s_1, s_2, s_3)
          for (let j = 0; j < 3; j++) {
            const cx = gx + j * cw;
            const colOn = hlKind === "col" && hlIdx === j;
            const cg = S.el("g");
            cg.appendChild(S.el("rect", {
              x: cx + 10, y: 250, width: cw - 20, height: 24, rx: 6,
              fill: colOn ? (cSums[j] < 0 ? P.redPale : P.goldPale) : "#F8FAFC",
              stroke: colOn ? (cSums[j] < 0 ? P.red : P.gold) : "#E2E8F0", "stroke-width": colOn ? 1.6 : 1
            }));
            S.tex(cg, {
              x: cx + 12, y: 251, w: cw - 24, h: 22,
              tex: `\\text{列 } s_${j + 1}`, fontSize: 12.2,
              color: colOn ? (cSums[j] < 0 ? P.red : P.gold) : P.muted, align: "center"
            });
            S.clickable(cg, () => {
              sim.hlKind = "col";
              sim.hlIdx = j;
              sim.userOverride = true;
              if (ctx.rerender) ctx.rerender();
            });
            lg.appendChild(cg);
          }

          // 行标题 (s_1, s_2, s_3)
          for (let i = 0; i < 3; i++) {
            const ry = gy + i * ch;
            const rowOn = hlKind === "row" && hlIdx === i;
            const rtg = S.el("g");
            rtg.appendChild(S.el("rect", {
              x: 66, y: ry + 12, width: 52, height: ch - 24, rx: 7,
              fill: rowOn ? P.tealPale : "#F8FAFC",
              stroke: rowOn ? P.teal : "#E2E8F0", "stroke-width": rowOn ? 1.7 : 1
            }));
            S.tex(rtg, {
              x: 68, y: ry + 22, w: 48, h: 30,
              tex: `s_${i + 1}`, fontSize: 14.2, color: rowOn ? P.teal : P.navy, align: "center"
            });
            S.clickable(rtg, () => {
              sim.hlKind = "row";
              sim.hlIdx = i;
              sim.userOverride = true;
              if (ctx.rerender) ctx.rerender();
            });
            lg.appendChild(rtg);
          }

          // 3×3 单元格
          for (let i = 0; i < 3; i++) {
            for (let j = 0; j < 3; j++) {
              const val = Kmat[i][j];
              const isDiag = i === j;
              const isLit = (hlKind === "row" && hlIdx === i) || (hlKind === "col" && hlIdx === j);
              const cx = gx + j * cw;
              const cy = gy + i * ch;

              const cellFill = isLit
                ? (hlKind === "col" && cSums[j] < 0 ? "#FEE2E2" : (isDiag ? "#DBEAFE" : (hlKind === "row" ? "#CCFBF1" : "#FEF3C7")))
                : (isDiag ? P.pale : "#F8FAFC");
              const cellStroke = isLit
                ? (hlKind === "col" && cSums[j] < 0 ? P.red : (hlKind === "row" ? P.teal : P.gold))
                : (isDiag ? P.brandLight : "#CBD5E1");

              const cg = S.el("g");
              cg.appendChild(S.el("rect", {
                x: cx + 4, y: cy + 4, width: cw - 8, height: ch - 8, rx: 8,
                fill: cellFill, stroke: cellStroke, "stroke-width": isLit ? 2.2 : (isDiag ? 1.6 : 1.1)
              }));
              S.tex(cg, {
                x: cx + 8, y: cy + 12, w: cw - 16, h: 28,
                tex: fmtSigned(val, 3),
                fontSize: 16.6, color: isDiag ? P.brand : (val < -0.001 ? P.slate : P.muted), align: "center"
              });
              S.tex(cg, {
                x: cx + 8, y: cy + 44, w: cw - 16, h: 20,
                tex: isDiag ? `k_{${i + 1}${j + 1}} > 0` : `k_{${i + 1}${j + 1}} \\le 0`,
                fontSize: 11.0, color: isDiag ? P.brand : P.subtle, align: "center"
              });
              S.clickable(cg, () => {
                sim.userOverride = true;
                if (sim.hlKind === "row" && sim.hlIdx === i) {
                  sim.hlKind = "col";
                  sim.hlIdx = j;
                } else {
                  sim.hlKind = "row";
                  sim.hlIdx = i;
                }
                if (ctx.rerender) ctx.rerender();
              });
              lg.appendChild(cg);
            }
          }

          // 当前高亮行/列醒目外框
          if (hlKind === "row") {
            lg.appendChild(S.el("rect", {
              x: gx + 1, y: gy + hlIdx * ch + 1, width: 3 * cw - 2, height: ch - 2, rx: 10,
              fill: "none", stroke: P.teal, "stroke-width": 2.8
            }));
          } else {
            const badCol = cSums[hlIdx] < 0;
            lg.appendChild(S.el("rect", {
              x: gx + hlIdx * cw + 1, y: gy + 1, width: cw - 2, height: 3 * ch - 2, rx: 10,
              fill: "none", stroke: badCol ? P.red : P.gold, "stroke-width": 2.8
            }));
          }

          // 右侧：可点击行和列 (x: 600..794)
          S.tex(lg, {
            x: 600, y: 250, w: 192, h: 24,
            tex: "\\text{行和 } (K\\mathbf{1})_i > 0", fontSize: 12.2, color: P.teal, align: "center"
          });
          for (let i = 0; i < 3; i++) {
            const ry = gy + i * ch;
            const active = hlKind === "row" && hlIdx === i;
            const rgRow = S.el("g");
            rgRow.appendChild(S.el("rect", {
              x: 600, y: ry + 8, width: 192, height: ch - 16, rx: 8,
              fill: active ? P.tealPale : "#F8FAFC",
              stroke: active ? P.teal : "#CBD5E1", "stroke-width": active ? 2.1 : 1.15
            }));
            S.tex(rgRow, {
              x: 606, y: ry + 13, w: 180, h: 24,
              tex: `${fmtSigned(rSums[i], 3)} > 0`,
              fontSize: 14.2, color: P.teal, align: "center"
            });
            S.tex(rgRow, {
              x: 606, y: ry + 39, w: 180, h: 20,
              tex: isETD ? `= m_${i + 1}(1-\\gamma)` : `= d_\\mu(s_${i + 1})(1-\\gamma)`,
              fontSize: 11.2, color: P.muted, align: "center"
            });
            S.clickable(rgRow, () => {
              sim.hlKind = "row";
              sim.hlIdx = i;
              sim.userOverride = true;
              if (ctx.rerender) ctx.rerender();
            });
            lg.appendChild(rgRow);
          }

          // 下方：可点击列和行 (y: 522..598)
          S.tex(lg, {
            x: 62, y: 540, w: 60, h: 40,
            tex: "\\mathbf{1}^\\top K", fontSize: 13.4, color: P.gold, align: "center"
          });
          for (let j = 0; j < 3; j++) {
            const cx = gx + j * cw;
            const val = cSums[j];
            const neg = val < -1e-4;
            const active = hlKind === "col" && hlIdx === j;
            const cgCol = S.el("g");
            cgCol.appendChild(S.el("rect", {
              x: cx + 4, y: 522, width: cw - 8, height: 74, rx: 8,
              fill: neg ? P.redPale : (active ? P.goldPale : "#F8FAFC"),
              stroke: neg ? P.red : (active ? P.gold : "#CBD5E1"),
              "stroke-width": (active || neg) ? 2.1 : 1.15
            }));
            S.tex(cgCol, {
              x: cx + 8, y: 528, w: cw - 16, h: 28,
              tex: `${fmtSigned(val, 3)}\\;${neg ? "< 0" : "> 0"}`,
              fontSize: 14.0, color: neg ? P.red : P.gold, align: "center"
            });
            S.tex(cgCol, {
              x: cx + 8, y: 560, w: cw - 16, h: 24,
              tex: isETD ? `= d_\\mu(s_${j + 1})I_${j + 1}` : (neg ? "\\text{列占优破缺}" : "\\text{尚为正}"),
              fontSize: 11.4, color: neg ? P.red : P.muted, align: "center"
            });
            S.clickable(cgCol, () => {
              sim.hlKind = "col";
              sim.hlIdx = j;
              sim.userOverride = true;
              if (ctx.rerender) ctx.rerender();
            });
            lg.appendChild(cgCol);
          }

          // 右下角列和状态徽章 (x: 600..792, y: 522..596)
          const allColsPos = cSums.every(v => v > 0);
          lg.appendChild(S.el("rect", {
            x: 600, y: 522, width: 192, height: 74, rx: 8,
            fill: allColsPos ? P.greenPale : P.redPale,
            stroke: allColsPos ? P.green : P.red, "stroke-width": 1.6
          }));
          S.richText(lg, {
            x: 608, y: 531, w: 176, h: 24,
            text: allColsPos ? "全部行和与列和皆 $>0$" : "第 $3$ 列和 $< 0$",
            fontSize: 12.2, weight: 700, color: allColsPos ? P.green : P.red, align: "center"
          });
          S.richText(lg, {
            x: 608, y: 558, w: 176, h: 24,
            text: allColsPos ? "严格对角占优 M-矩阵" : "丧失对角占优与正定保证",
            fontSize: 12.4, weight: 800, color: allColsPos ? P.green : P.red, align: "center"
          });

          /* ---- 左下盒：3 步 Gershgorin 正定性证明核对条 (y: 626..754) ---- */
          lg.appendChild(S.el("rect", {
            x: 54, y: 626, width: 754, height: 128, rx: 12,
            fill: "#F8FAFC", stroke: "#CBD5E1", "stroke-width": 1.25
          }));
          const proofItems = [
            {
              x: 68, w: 224, ok: true,
              head: "① $Z$-矩阵符号结构",
              body: "对角元 $k_{ii} > 0$，非对角元 $k_{ij} \\le 0$（对一切 $i \\neq j$）。"
            },
            {
              x: 304, w: 238, ok: allColsPos,
              head: "② 行与列皆严格正和",
              body: isETD
                ? "行和 $m_i(1-\\gamma)>0$，列和 $d_\\mu(s_j)I_j > 0$，对称和行占优。"
                : "行和虽正但列和出现负值，$K_{\\mathrm{TD}}+K_{\\mathrm{TD}}^\\top$ 失去占优。"
            },
            {
              x: 554, w: 240, ok: isETD ? true : sys.eTD.lmin > 0,
              head: "③ Gershgorin $\\Rightarrow A \\succ 0$",
              body: isETD
                ? "$S=K+K^\\top$ 特征值全正 $\\Rightarrow \\Phi^\\top S \\Phi \\succ 0$，单时标收敛。"
                : (sys.eTD.lmin > 0 ? "当前近同策略偶发保正，偏斜增大即穿越零点失稳。" : "最小特征值跌破零点，离策略半梯度发散。")
            }
          ];
          proofItems.forEach(pi => {
            lg.appendChild(S.el("rect", {
              x: pi.x, y: 638, width: pi.w, height: 104, rx: 9,
              fill: pi.ok ? P.white : P.redPale,
              stroke: pi.ok ? (isETD ? P.teal : P.brandLight) : P.red,
              "stroke-opacity": 0.65, "stroke-width": 1.35
            }));
            S.richText(lg, {
              x: pi.x + 10, y: 644, w: pi.w - 20, h: 24,
              text: `${pi.ok ? "满足 · " : "违背 · "}${pi.head}`,
              fontSize: 12.6, weight: 800, color: pi.ok ? (isETD ? P.teal : P.brand) : P.red
            });
            S.richText(lg, {
              x: pi.x + 10, y: 672, w: pi.w - 20, h: 64,
              text: pi.body, fontSize: 11.8, weight: 500, color: P.slate, lineHeight: 1.4
            });
          });

          /* ==================== 中间轻量分隔线 ==================== */
          g.appendChild(S.el("line", {
            x1: 820, y1: 158, x2: 820, y2: 754, stroke: "#E2E8F0", "stroke-width": 1.2
          }));

          /* ==================== 右侧舞台：对称部特征值谱 + 2D 稳定椭圆 (x: 832..1548) ==================== */
          const rg = S.el("g", { opacity: rightOp });
          g.appendChild(rg);

          S.richText(rg, {
            x: 834, y: 154, w: 452, h: 32,
            text: "对称部最小特征值与二维稳定几何",
            fontSize: 17.6, weight: 800, color: P.navy
          });
          mathPill(rg, S, {
            x: 1546, y: 170, w: 244, h: 28, anchor: "end",
            text: isFree ? "左右拖动 $\\rho$ 手柄检验失稳临界" : "扫过 $\\rho \\in [1, 5]$ 验证 $\\lambda_{\\min} > 0$",
            color: P.brand, bg: P.pale, fontSize: 12.0
          });

          /* ---- 右上盒：λ_min((A + A^T)/2) 随 ρ ∈ [1.0, 5.0] 变化曲线 (y: 194..458) ---- */
          const eigHot = hKey === "pd" || isGersh || isFree;
          rg.appendChild(S.el("rect", {
            x: 834, y: 194, width: 712, height: 264, rx: 12,
            fill: P.white, stroke: eigHot ? P.brand : "#CBD5E1",
            "stroke-width": eigHot ? 1.8 : 1.25
          }));
          S.richText(rg, {
            x: 850, y: 204, w: 430, h: 24,
            text: "对称部最小特征值 $\\lambda_{\\min}\\!\\left(\\frac{1}{2}(A + A^\\top)\\right)$ 随 $\\rho$ 变化",
            fontSize: 13.4, weight: 800, color: P.navy
          });
          mathPill(rg, S, {
            x: 1532, y: 216, w: 186, h: 22, anchor: "end",
            tex: `\\gamma = ${gamma.toFixed(2)},\\; \\rho = ${rho.toFixed(2)}`,
            color: P.slate, bg: "#F8FAFC", fontSize: 11.8
          });

          // 预采样 ρ ∈ [1.0, 5.0] 谱曲线
          const tdSpec = [];
          const etdSpec = [];
          let etdPeak = 2.0;
          let rhoCrit = null;
          for (let i = 0; i <= 40; i++) {
            const rr = 1.0 + (i / 40) * 4.0;
            const s = computeRingSystem(gamma, 0.0, rr, [1.0, 1.0, 1.0]);
            tdSpec.push([rr, s.eTD.lmin]);
            etdSpec.push([rr, s.eETD.lmin]);
            if (s.eETD.lmin > etdPeak) etdPeak = s.eETD.lmin;
            if (rhoCrit === null && i > 0 && tdSpec[i - 1][1] >= 0 && s.eTD.lmin < 0) {
              const t0 = tdSpec[i - 1][1] / (tdSpec[i - 1][1] - s.eTD.lmin);
              rhoCrit = tdSpec[i - 1][0] + t0 * (rr - tdSpec[i - 1][0]);
            }
          }

          const px3 = 902, py3 = 236, pw3 = 602, ph3 = 176;
          const yMinSp = -0.75;
          const yMaxSp = Math.max(2.2, Math.ceil(etdPeak * 1.15 * 2) / 2);
          const sxR = rr => px3 + ((clampVal(rr, 1.0, 5.0) - 1.0) / 4.0) * pw3;
          const syL = lv => py3 + ph3 - ((clampVal(lv, yMinSp, yMaxSp) - yMinSp) / (yMaxSp - yMinSp)) * ph3;
          const yZeroSp = syL(0);

          // 稳定正半区与失稳负半区背景
          rg.appendChild(S.el("rect", {
            x: px3, y: py3, width: pw3, height: Math.max(0, yZeroSp - py3),
            fill: P.greenPale, opacity: 0.48
          }));
          rg.appendChild(S.el("rect", {
            x: px3, y: yZeroSp, width: pw3, height: Math.max(0, py3 + ph3 - yZeroSp),
            fill: P.redPale, opacity: 0.72
          }));

          // 网格与坐标刻度
          const yGridVals = [yMinSp, 0, yMaxSp * 0.5, yMaxSp];
          yGridVals.forEach(yv => {
            const yy = syL(yv);
            rg.appendChild(S.el("line", {
              x1: px3, y1: yy, x2: px3 + pw3, y2: yy,
              stroke: Math.abs(yv) < 1e-6 ? P.navy : "#E2E8F0",
              "stroke-width": Math.abs(yv) < 1e-6 ? 1.8 : 1,
              "stroke-dasharray": Math.abs(yv) < 1e-6 ? "6 4" : undefined
            }));
            S.mathLabel(rg, {
              x: px3 - 8, y: yy, tex: yv.toFixed(1),
              size: 11.4, color: Math.abs(yv) < 1e-6 ? P.navy : P.subtle, anchor: "end", w: 42, h: 18
            });
          });
          [1, 2, 3, 4, 5].forEach(rv => {
            const xx = sxR(rv);
            rg.appendChild(S.el("line", {
              x1: xx, y1: py3, x2: xx, y2: py3 + ph3,
              stroke: rv === 1 ? P.slate : "#F1F5F9", "stroke-width": rv === 1 ? 1.5 : 1
            }));
            S.mathLabel(rg, {
              x: xx, y: py3 + ph3 + 14, tex: rv.toFixed(1),
              size: 11.4, color: P.subtle, anchor: "middle", w: 36, h: 18
            });
          });
          S.richText(rg, {
            x: px3 + pw3 / 2 - 110, y: 432, w: 220, h: 22,
            text: "离策略失配比 $\\rho = \\pi(a_{\\mathrm{hub}})/b(a_{\\mathrm{hub}})$",
            fontSize: 12.2, weight: 700, color: P.slate, align: "center"
          });

          // 标出失稳区与正定区文字
          S.richText(rg, {
            x: px3 + pw3 - 150, y: yZeroSp + 6, w: 144, h: 20,
            text: "失稳负区 $\\lambda_{\\min} < 0$", fontSize: 11.4, weight: 700, color: P.red, align: "right"
          });

          // 临界点垂直参考
          if (rhoCrit !== null) {
            const xCrit = sxR(rhoCrit);
            rg.appendChild(S.el("circle", { cx: xCrit, cy: yZeroSp, r: 4.5, fill: P.red, stroke: P.white, "stroke-width": 1.4 }));
            S.mathLabel(rg, {
              x: xCrit + 6, y: yZeroSp - 13,
              tex: `\\rho_c \\approx ${rhoCrit.toFixed(2)}`, size: 11.2, color: P.red, anchor: "start", w: 86, h: 18
            });
          }

          // 绘制 ETD 与 TD 特征值曲线
          const dEtdSp = etdSpec.map((pt, i) => `${i === 0 ? "M" : "L"} ${sxR(pt[0]).toFixed(1)} ${syL(pt[1]).toFixed(1)}`).join(" ");
          const dTdSp = tdSpec.map((pt, i) => `${i === 0 ? "M" : "L"} ${sxR(pt[0]).toFixed(1)} ${syL(pt[1]).toFixed(1)}`).join(" ");
          rg.appendChild(S.el("path", { d: dEtdSp, fill: "none", stroke: P.teal, "stroke-width": 3.4, "stroke-linecap": "round" }));
          rg.appendChild(S.el("path", { d: dTdSp, fill: "none", stroke: P.red, "stroke-width": 3.0, "stroke-linecap": "round" }));

          // 曲线标签
          S.mathLabel(rg, {
            x: sxR(4.6), y: Math.max(py3 + 14, syL(etdSpec[36][1]) - 14),
            tex: "\\mathrm{ETD}:\\;\\lambda_{\\min}>0", size: 12.0, color: P.teal, anchor: "end", w: 130, h: 20
          });
          S.mathLabel(rg, {
            x: sxR(4.6), y: Math.min(py3 + ph3 - 12, syL(tdSpec[36][1]) + 14),
            tex: "\\mathrm{TD}:\\;\\lambda_{\\min}", size: 11.8, color: P.red, anchor: "end", w: 100, h: 20
          });

          // 当前 ρ 竖向追踪线、圆点与 S.draggable 手柄
          const xCurR = sxR(rho);
          const yCurETD = syL(sys.eETD.lmin);
          const yCurTD = syL(sys.eTD.lmin);
          rg.appendChild(S.el("line", {
            x1: xCurR, y1: py3, x2: xCurR, y2: py3 + ph3,
            stroke: P.brand, "stroke-width": 1.6, "stroke-dasharray": "4 4", opacity: 0.72
          }));
          rg.appendChild(S.el("circle", { cx: xCurR, cy: yCurETD, r: 6.2, fill: P.teal, stroke: P.white, "stroke-width": 2 }));
          S.draggable(rg, {
            id: "ch17-b3-rho",
            x: xCurR, y: yCurTD, r: 11.5,
            color: sys.eTD.lmin < 0 ? P.red : P.brand,
            pulse: !isThumb && (isGersh || isFree),
            ctx,
            onDrag(svgX) {
              const rawR = 1.0 + ((svgX - px3) / pw3) * 4.0;
              const snapped = clampVal(Math.round(rawR * 10) / 10, 1.0, 5.0);
              params.rho = snapped;
              sim.dispRho = snapped;
              sim.userOverride = true;
              syncDockSlider(0, snapped, snapped.toFixed(2));
            }
          });

          /* ---- 右下盒：二维二次型稳定等高线椭圆 vs 双曲鞍面 (y: 472..754) ---- */
          rg.appendChild(S.el("rect", {
            x: 834, y: 472, width: 712, height: 282, rx: 12,
            fill: P.white, stroke: eigHot ? P.teal : "#CBD5E1",
            "stroke-width": eigHot ? 1.8 : 1.25
          }));
          S.richText(rg, {
            x: 850, y: 482, w: 460, h: 24,
            text: "二维二次型几何 $\\theta^\\top A \\theta = c$（参数平面 $(\\theta_1, \\theta_2)$）",
            fontSize: 13.6, weight: 800, color: P.navy
          });

          // 左侧正方形相平面 (x: 854..1154, y: 512..738 -> 中心 (1004, 625))
          const qx0 = 854, qy0 = 512, qw = 300, qh = 226;
          const qcx = qx0 + qw / 2, qcy = qy0 + qh / 2;
          const qScale = 64; // 1.0 权重单位 -> 64px，显示域约 x∈[-2.3,2.3], y∈[-1.7,1.7]
          const mapQ = (t1, t2) => [qcx + t1 * qScale, qcy - t2 * qScale];
          const inQBox = (pxv, pyv) => pxv >= qx0 + 4 && pxv <= qx0 + qw - 4 && pyv >= qy0 + 4 && pyv <= qy0 + qh - 4;

          rg.appendChild(S.el("rect", {
            x: qx0, y: qy0, width: qw, height: qh, rx: 10,
            fill: "#F8FAFC", stroke: "#CBD5E1", "stroke-width": 1.15
          }));
          // 坐标轴
          rg.appendChild(S.el("line", { x1: qx0 + 8, y1: qcy, x2: qx0 + qw - 8, y2: qcy, stroke: "#94A3B8", "stroke-width": 1.1 }));
          rg.appendChild(S.el("line", { x1: qcx, y1: qy0 + 8, x2: qcx, y2: qy0 + qh - 8, stroke: "#94A3B8", "stroke-width": 1.1 }));
          S.mathLabel(rg, { x: qx0 + qw - 18, y: qcy - 12, tex: "\\theta_1", size: 11.4, color: P.muted, w: 28, h: 18 });
          S.mathLabel(rg, { x: qcx + 16, y: qy0 + 14, tex: "\\theta_2", size: 11.4, color: P.muted, w: 28, h: 18 });

          // 1) 若标准 TD 失稳 (λ_min < 0)，绘制红色双曲鞍面分支与负曲率失稳方向箭头
          const eTD = sys.eTD;
          const eETD = sys.eETD;
          const cETD = 1.65;
          const cTD = Math.max(0.08, (1 - gamma) * cETD);

          if (eTD.lmin > 0.004) {
            // 闭合 TD 椭圆（近同策略稳定）
            const r1 = clampVal(Math.sqrt(cTD / eTD.lmax), 0.12, 1.55);
            const r2 = clampVal(Math.sqrt(cTD / eTD.lmin), 0.12, 1.55);
            const pts = [];
            for (let k = 0; k <= 64; k++) {
              const ang = (k / 64) * Math.PI * 2;
              const u = r1 * Math.cos(ang);
              const v = r2 * Math.sin(ang);
              const t1 = u * eTD.uMax[0] + v * eTD.uMin[0];
              const t2 = u * eTD.uMax[1] + v * eTD.uMin[1];
              const pt = mapQ(t1, t2);
              pts.push([clampVal(pt[0], qx0 + 4, qx0 + qw - 4), clampVal(pt[1], qy0 + 4, qy0 + qh - 4)]);
            }
            const dTdEll = pts.map((pt, i) => `${i === 0 ? "M" : "L"} ${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`).join(" ") + " Z";
            rg.appendChild(S.el("path", {
              d: dTdEll, fill: P.goldPale, "fill-opacity": 0.35,
              stroke: P.gold, "stroke-width": 2.2, "stroke-dasharray": "6 4"
            }));
          } else {
            // 红色双曲鞍面：λ_max u^2 - |λ_min| v^2 = -c_TD => 两支发散双曲线 + 外指红色发散箭头
            const lamP = Math.max(0.05, eTD.lmax);
            const lamN = Math.max(0.03, -eTD.lmin);
            [-1, 1].forEach(sign => {
              let seg = "";
              let started = false;
              for (let k = -26; k <= 26; k++) {
                const u = (k / 26) * 1.45;
                const v = sign * Math.sqrt((cTD + lamP * u * u) / lamN);
                const t1 = u * eTD.uMax[0] + v * eTD.uMin[0];
                const t2 = u * eTD.uMax[1] + v * eTD.uMin[1];
                const [sxP, syP] = mapQ(t1, t2);
                if (inQBox(sxP, syP)) {
                  seg += `${started ? "L" : "M"} ${sxP.toFixed(1)} ${syP.toFixed(1)} `;
                  started = true;
                } else {
                  started = false;
                }
              }
              if (seg) {
                rg.appendChild(S.el("path", {
                  d: seg, fill: "none", stroke: P.red, "stroke-width": 2.6, "stroke-dasharray": "6 4"
                }));
              }
              // 沿负特征向量方向的外指发散箭头
              const p1 = mapQ(sign * 0.55 * eTD.uMin[0], sign * 0.55 * eTD.uMin[1]);
              const p2 = mapQ(sign * 1.38 * eTD.uMin[0], sign * 1.38 * eTD.uMin[1]);
              if (inQBox(p1[0], p1[1]) && inQBox(p2[0], p2[1])) {
                S.arrow(rg, { x1: p1[0], y1: p1[1], x2: p2[0], y2: p2[1], color: P.red, width: 2.3, marker: "arr-red" });
              }
            });
          }

          // 2) ETD 严格正定闭合稳定椭圆（对任意 ρ, γ 始终闭合且内指原点）
          {
            const r1 = clampVal(Math.sqrt(cETD / Math.max(0.05, eETD.lmax)), 0.18, 1.45);
            const r2 = clampVal(Math.sqrt(cETD / Math.max(0.05, eETD.lmin)), 0.18, 1.45);
            const pts = [];
            for (let k = 0; k <= 64; k++) {
              const ang = (k / 64) * Math.PI * 2;
              const u = r1 * Math.cos(ang);
              const v = r2 * Math.sin(ang);
              const t1 = u * eETD.uMax[0] + v * eETD.uMin[0];
              const t2 = u * eETD.uMax[1] + v * eETD.uMin[1];
              const pt = mapQ(t1, t2);
              pts.push([clampVal(pt[0], qx0 + 4, qx0 + qw - 4), clampVal(pt[1], qy0 + 4, qy0 + qh - 4)]);
            }
            const dEtdEll = pts.map((pt, i) => `${i === 0 ? "M" : "L"} ${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`).join(" ") + " Z";
            rg.appendChild(S.el("path", {
              d: dEtdEll, fill: P.tealLight, "fill-opacity": 0.16,
              stroke: P.teal, "stroke-width": 3.0
            }));
            // 沿长轴内指收敛箭头
            [-1, 1].forEach(sign => {
              const pOut = mapQ(sign * r2 * 0.96 * eETD.uMin[0], sign * r2 * 0.96 * eETD.uMin[1]);
              const pIn = mapQ(sign * r2 * 0.34 * eETD.uMin[0], sign * r2 * 0.34 * eETD.uMin[1]);
              if (inQBox(pOut[0], pOut[1]) && inQBox(pIn[0], pIn[1])) {
                S.arrow(rg, { x1: pOut[0], y1: pOut[1], x2: pIn[0], y2: pIn[1], color: P.teal, width: 2.2, marker: "arr-teal" });
              }
            });
          }

          // 原点真解 θ* = 0
          rg.appendChild(S.el("circle", { cx: qcx, cy: qcy, r: 4.5, fill: P.navy, stroke: P.white, "stroke-width": 1.5 }));

          // 右侧诊断读数列 (x: 1170..1532, y: 512..738)
          // 卡 1：ETD 正定结论
          rg.appendChild(S.el("rect", {
            x: 1170, y: 512, width: 362, height: 82, rx: 10,
            fill: P.tealPale, stroke: P.teal, "stroke-width": 1.6
          }));
          S.richText(rg, {
            x: 1184, y: 518, w: 334, h: 22,
            text: "强调 $\\mathrm{ETD}$：严格闭合稳定椭圆", fontSize: 13.0, weight: 800, color: P.teal
          });
          S.tex(rg, {
            x: 1184, y: 542, w: 334, h: 24,
            tex: `\\lambda_{\\min} = +${eETD.lmin.toFixed(3)} > 0,\\; \\lambda_{\\max} = +${eETD.lmax.toFixed(3)}`,
            fontSize: 13.2, color: P.navy, align: "left"
          });
          S.richText(rg, {
            x: 1184, y: 568, w: 334, h: 22,
            text: "任意方向 $\\theta^\\top A_{\\mathrm{ETD}}\\theta > 0$，流向原点收敛。",
            fontSize: 11.6, weight: 600, color: P.slate
          });

          // 卡 2：标准 TD 特征值诊断
          const tdBad = eTD.lmin < 0;
          rg.appendChild(S.el("rect", {
            x: 1170, y: 604, width: 362, height: 82, rx: 10,
            fill: tdBad ? P.redPale : P.goldPale,
            stroke: tdBad ? P.red : P.gold, "stroke-width": 1.6
          }));
          S.richText(rg, {
            x: 1184, y: 610, w: 334, h: 22,
            text: tdBad ? "标准离策略 $\\mathrm{TD}$：撕裂为双曲鞍面" : "标准离策略 $\\mathrm{TD}$：尚在稳定椭圆内",
            fontSize: 13.0, weight: 800, color: tdBad ? P.red : P.gold
          });
          S.tex(rg, {
            x: 1184, y: 634, w: 334, h: 24,
            tex: `\\lambda_{\\min} = ${fmtSigned(eTD.lmin, 3)},\\; \\lambda_{\\max} = ${fmtSigned(eTD.lmax, 3)}`,
            fontSize: 13.2, color: tdBad ? P.red : P.navy, align: "left"
          });
          S.richText(rg, {
            x: 1184, y: 660, w: 334, h: 22,
            text: tdBad
              ? "沿负特征方向 $\\theta^\\top A_{\\mathrm{TD}}\\theta < 0$，参数向外发散。"
              : "增大 $\\rho$ 越过临界点 $\\rho_c$ 后立即转为负特征值失稳。",
            fontSize: 11.6, weight: 600, color: P.slate
          });

          // 卡 3：强调权重分布摘要
          rg.appendChild(S.el("rect", {
            x: 1170, y: 696, width: 362, height: 42, rx: 8,
            fill: hKey === "mvec" ? P.pale : "#F8FAFC",
            stroke: hKey === "mvec" ? P.brand : "#E2E8F0", "stroke-width": hKey === "mvec" ? 1.8 : 1.1
          }));
          S.richText(rg, {
            x: 1178, y: 705, w: 346, h: 24,
            text: `枢纽权重放大 $m_3 / d_\\mu(s_3) = ${(sys.m[2] / Math.max(0.01, sys.dmu[2])).toFixed(1)}\\times$（自动纠偏）`,
            fontSize: 12.4, weight: 700, color: P.brand, align: "center"
          });

          /* ==================== 底部联动 KaTeX 公式条 (y: 772..832) ==================== */
          S.linkedEq(g, {
            x: 52, y: 772, w: 1496, h: 60, fontSize: 15.6, ctx,
            tokens: [
              { tex: "m^\\top = (d_\\mu\\circ I)^\\top(I-\\gamma P_\\pi)^{-1}", key: "mvec", color: P.brand, bg: P.pale, w: 320 },
              { tex: "\\;\\Rightarrow\\;", w: 40 },
              { tex: "K = M(I-\\gamma P_\\pi)", key: "kmat", color: P.teal, bg: P.tealPale, w: 204 },
              { tex: ":\\;", w: 20 },
              { tex: "K\\mathbf{1}>\\mathbf{0},\\; \\mathbf{1}^\\top K>\\mathbf{0}", key: "sums", color: P.gold, bg: P.goldPale, w: 220 },
              { tex: "\\;\\Rightarrow\\;", w: 40 },
              { tex: "A_{\\mathrm{ETD}}+A_{\\mathrm{ETD}}^\\top = \\Phi^\\top(K+K^\\top)\\Phi \\succ 0", key: "pd", color: P.green, bg: P.greenPale, w: 356 }
            ]
          });
        }
      },

      /* ====================================================================
         节拍 4（自测）：第 17 章随堂数学自测（3 题 + 3 栏 KaTeX 总结底版）
         ==================================================================== */
      {
        tag: "自测",
        shortTitle: "随堂数学自测",
        title: "第 17 章随堂数学自测：流式约束、跟随迹与 M-矩阵正定性",
        core: "检验单遍流式内存期限约束、跟随迹 $F_t$ 递推口算与 M-矩阵正定性证明逻辑",
        caption: "完成本组 $3$ 道随堂数学自测题，核对单遍流式约束、强调权重 $M_t$ 递推与 M-矩阵正定性关键定理。",
        footer: "第 17 章随堂自测 · 覆盖单遍流式边界、强调跟随迹递推与 M-矩阵正定性证明",
        duration: 4,
        render(g, progress, params, S) {
          const P = S.P;
          const cols = [
            {
              x: 56, title: "一、单遍流式与硬实时期限", accent: P.brand, bg: P.pale,
              lines: [
                "严守 $|\\mathcal{D}_t|=1$ 零回放池，跨步存储与算力恒为 $O(d)$",
                "硬实时控制约束 $C_{\\mathrm{act}} + C_{\\mathrm{upd}} \\le \\Delta t_{\\max}$，严控尾延迟",
                "单遍重访下，替代迹置 $z_t(S_t)=1$ 截顶防过冲并抑制高 $\\lambda$ 方差"
              ]
            },
            {
              x: 558, title: "二、强调 $\\mathrm{ETD}(\\lambda)$ 与跟随迹", accent: P.teal, bg: P.tealPale,
              lines: [
                "跟随迹 $F_t = \\rho_{t-1}\\gamma F_{t-1} + I_t$ 仅占 $O(1)$ 单标量内存",
                "强调权重 $M_t = \\lambda I_t + (1-\\lambda)F_t$ 沿目标策略 $\\pi$ 抬升常访态权重",
                "方差边界：当 $\\gamma^2\\mathbb{E}_b[\\rho^2] \\ge 1$ 时二阶矩可发散，需慎控步长"
              ]
            },
            {
              x: 1060, title: "三、M-矩阵严格对角占优证明", accent: P.gold, bg: P.goldPale,
              lines: [
                "稳态强调分布 $m^\\top = (d_\\mu\\circ I)^\\top(I - \\gamma P_\\pi)^{-1} > \\mathbf{0}^\\top$",
                "关键矩阵 $K = M(I-\\gamma P_\\pi)$ 对角全正、非对角非正且行列和皆严格正",
                "由 Gershgorin 定理得 $K+K^\\top \\succ 0 \\Rightarrow A_{\\mathrm{ETD}} = \\Phi^\\top K\\Phi \\succ 0$"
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
                text: ln, fontSize: 15.6, weight: 600, color: P.ink, lineHeight: 1.45
              });
            });
          });
        },
        questions: [
          {
            type: "choice",
            prompt: "1. 在严格单遍流式设定（$|\\mathcal{D}_t|=1$、硬实时期限 $\\Delta t_{\\max}$）下，相较于 $O(N)$ 经验回放池，资格迹方法能够同时满足常内存与硬实时约束的核心原因是什么？",
            options: [
              "仅维护与特征维数同阶的 $O(d)$ 参数与资格迹向量，每条转移到达后单步 $O(d)$ 即时写回并立刻丢弃，使存储与单步耗时均不随流长度 $T$ 增长",
              "在后台将全部历史样本缓存至外部存储，待长流结束后再离线多轮随机抽样训练",
              "将折扣率 $\\gamma$ 设为负值，自动抵消所有未来步的信用分配需求",
              "通过持续扩大随机小批量尺寸 $B$ 来降低单步梯度更新的墙钟耗时"
            ],
            answer: 0,
            explain: "严格单遍流式以 $O(d)$ 资格迹 $z_t$ 替代 $O(N)$ 回放池实现多步信用回传，样本读完即焚（$|\\mathcal{D}_t|=1$），单步算力恒为 $O(d)$，因而可稳定满足 $C_{\\mathrm{act}} + C_{\\mathrm{upd}} \\le \\Delta t_{\\max}$。"
          },
          {
            type: "number",
            prompt: "2. 设基础关注度恒为 $I_t = 1$，初始跟随迹 $F_0 = 1$，折扣率 $\\gamma = 0.8$，每步重要性采样比 $\\rho_t = 1.0$。依递推式 $F_t = \\rho_{t-1}\\gamma F_{t-1} + I_t$ 与 $M_t = \\lambda I_t + (1-\\lambda)F_t$，取 $\\lambda = 0.5$，计算第 $2$ 步的强调权重 $M_2$（精确到小数点后两位）。",
            answer: 1.72,
            tol: 0.02,
            explain: "先逐步递推跟随迹：$F_1 = 1.0\\times 0.8\\times 1 + 1 = 1.80$，$F_2 = 1.0\\times 0.8\\times 1.80 + 1 = 1.44 + 1 = 2.44$；再代入强调权重定义得 $M_2 = 0.5\\times 1 + (1 - 0.5)\\times 2.44 = 0.50 + 1.22 = 1.72$。"
          },
          {
            type: "choice",
            prompt: "3. 在强调 TD 正定性证明中，令稳态强调分布满足 $m^\\top = (d_\\mu\\circ I)^\\top(I - \\gamma P_\\pi)^{-1}$ 且 $M = \\operatorname{diag}(m)$。关键矩阵 $K = M(I - \\gamma P_\\pi)$ 之所以保证对称化后 $K + K^\\top \\succ 0$，最核心的结构性质是什么？",
            options: [
              "$K$ 对角元全正、非对角元全非正，且每行和 $(K\\mathbf{1})_s = m_s(1-\\gamma) > 0$ 与每列和 $(\\mathbf{1}^\\top K)_s = d_\\mu(s)I(s) > 0$ 皆严格为正，使 $K + K^\\top$ 严格对角占优",
              "$K$ 本身恒为对称正交矩阵，因而所有特征值严格等于 $1$",
              "$K$ 的非对角元全为正数，只需矩阵迹大于零即可推出正定",
              "$M$ 将行为分布强行均匀化，使目标转移矩阵 $P_\\pi$ 退化为单位矩阵"
            ],
            answer: 0,
            explain: "标准离策略矩阵 $D_\\mu(I-\\gamma P_\\pi)$ 仅行和为正、列和可能跌为负值；而强调分布精确满足 $m^\\top(I-\\gamma P_\\pi) = (d_\\mu\\circ I)^\\top > \\mathbf{0}^\\top$，补齐了严格列和为正，使对称阵 $S = K + K^\\top$ 严格对角占优，由 Gershgorin 圆盘定理立得 $K + K^\\top \\succ 0$。"
          }
        ]
      }
    ]
  });
})();
