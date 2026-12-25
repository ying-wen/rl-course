/* ==========================================================================
   v3.0 Flagship Real-Simulation Microworld #2: ch11-cartpole-ppo
   Real Barto-Sutton-Anderson (1983) CartPole RK2 rigid-body physics and
   genuine on-policy training: REINFORCE / REINFORCE + Baseline / PPO-Clip.
   ========================================================================== */
(function (global) {
  "use strict";

  /* ------------------------------------------------------------------------
     Exact Barto-Sutton-Anderson (1983) physical constants & RL constants
     ------------------------------------------------------------------------ */
  const GRAVITY = 9.8;
  const MASS_CART = 1.0;
  const MASS_POLE = 0.1;
  const TOTAL_MASS = MASS_CART + MASS_POLE;
  const HALF_POLE_LEN = 0.5;
  const POLE_MASS_LEN = MASS_POLE * HALF_POLE_LEN;
  const FORCE_MAG = 10.0;
  const TAU = 0.02;
  const X_LIMIT = 2.4;
  const THETA_LIMIT = (12 * Math.PI) / 180;
  const MAX_STEPS = 250;

  const GAMMA = 0.99;
  const BATCH_EPS = 6;
  const WARM_START_EPS = 15;
  const PG_RETURN_SCALE = 12.5;
  const PPO_EPOCHS = 4;
  const PPO_NUM_MINIBATCHES = 4;
  const PPO_LR_SCALE = 9.0;
  const VALUE_FIT_STEPS = 12;
  const VALUE_FIT_LR = 0.25;
  const WEIGHT_CAP = 40.0;
  const VALUE_CAP = 500.0;
  const MAX_HISTORY = 800;
  const MAX_RATIO_SAMPLES = 120;
  const MAX_TRAIL_POINTS = 40;
  const MAX_STEPS_PER_FRAME = 28;
  const DEFAULT_SEED = 42;
  const POKE_IMPULSE = 0.55;
  const MAX_DRAG_IMPULSE = 1.05;

  const FONT_SANS = '-apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", "Noto Sans CJK SC", "Segoe UI", sans-serif';
  const FONT_MONO = 'ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace';

  const FORMULAS = {
    ppo: "L^{\\mathrm{CLIP}}(\\theta) = \\mathbb{E}\\!\\left[\\min\\!\\big(r_t(\\theta)\\hat A_t,\\; \\mathrm{clip}(r_t(\\theta), 1-\\varepsilon, 1+\\varepsilon)\\hat A_t\\big)\\right]",
    baseline: "\\nabla_\\theta J(\\theta) \\approx \\frac{1}{B}\\sum_{b=1}^{B}\\sum_{t=0}^{T_b-1}\\big(G_{b,t} - V_\\psi(s_{b,t})\\big)\\nabla_\\theta\\log\\pi_\\theta(a_{b,t}\\mid s_{b,t})",
    reinforce: "\\nabla_\\theta J(\\theta) \\approx \\frac{1}{B}\\sum_{b=1}^{B}\\sum_{t=0}^{T_b-1} G_{b,t}\\,\\nabla_\\theta\\log\\pi_\\theta(a_{b,t}\\mid s_{b,t})"
  };

  const ALGO_META = {
    reinforce: { name: "REINFORCE (无基线)", short: "REINFORCE" },
    baseline: { name: "REINFORCE + 基线", short: "基线 PG" },
    ppo: { name: "PPO-Clip", short: "PPO" }
  };

  const FALLBACK_PALETTE = {
    brand: "#1E40AF",
    brandLight: "#3B82F6",
    navy: "#0F172A",
    ink: "#111827",
    slate: "#334155",
    muted: "#4B5563",
    subtle: "#64748B",
    teal: "#0F766E",
    tealLight: "#14B8A6",
    tealPale: "#F0FDFA",
    gold: "#B45309",
    goldLight: "#D97706",
    goldPale: "#FFFBEB",
    red: "#B91C1C",
    redLight: "#EF4444",
    redPale: "#FEF2F2",
    green: "#15803D",
    greenLight: "#22C55E",
    greenPale: "#F0FDF4",
    pale: "#EFF6FF",
    rule: "#E2E8F0",
    white: "#FFFFFF",
    purple: "#6D28D9"
  };

  /* ------------------------------------------------------------------------
     Numerical & canvas utility helpers
     ------------------------------------------------------------------------ */
  function fallbackMulberry32(seed) {
    let a = seed >>> 0;
    return function next() {
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function lerp(a, b, t) {
    return a + (b - a) * t;
  }

  function sigmoid(z) {
    if (z >= 0) {
      return 1 / (1 + Math.exp(-z));
    }
    const ez = Math.exp(z);
    return ez / (1 + ez);
  }

  function logSigmoid(z) {
    if (z >= 0) {
      return -Math.log1p(Math.exp(-z));
    }
    return z - Math.log1p(Math.exp(z));
  }

  function dot4(w, f) {
    return w[0] * f[0] + w[1] * f[1] + w[2] * f[2] + w[3] * f[3];
  }

  function dot5(v, pf) {
    return v[0] * pf[0] + v[1] * pf[1] + v[2] * pf[2] + v[3] * pf[3] + v[4] * pf[4];
  }

  function fmtSigned(v, digits) {
    const n = Number(v);
    if (!Number.isFinite(n)) return "0." + "0".repeat(digits);
    const clean = Math.abs(n) < 0.5 * Math.pow(10, -digits) ? 0 : n;
    return (clean >= 0 ? "+" : "-") + Math.abs(clean).toFixed(digits);
  }

  function hexToRgb(hex) {
    const s = String(hex || "#0F172A").replace("#", "");
    const num = parseInt(s.length === 3 ? s[0] + s[0] + s[1] + s[1] + s[2] + s[2] : s, 16);
    return [(num >> 16) & 255, (num >> 8) & 255, num & 255];
  }

  function rgba(hex, alpha) {
    const c = hexToRgb(hex);
    return "rgba(" + c[0] + "," + c[1] + "," + c[2] + "," + clamp(alpha, 0, 1).toFixed(3) + ")";
  }

  function mixRgb(c1, c2, t) {
    const k = clamp(t, 0, 1);
    return (
      "rgb(" +
      Math.round(lerp(c1[0], c2[0], k)) + "," +
      Math.round(lerp(c1[1], c2[1], k)) + "," +
      Math.round(lerp(c1[2], c2[2], k)) + ")"
    );
  }

  function drawRoundedRect(ctx, x, y, w, h, r) {
    const rad = Math.max(0, Math.min(r, Math.abs(w) * 0.5, Math.abs(h) * 0.5));
    ctx.beginPath();
    if (typeof ctx.roundRect === "function") {
      ctx.roundRect(x, y, w, h, rad);
      return;
    }
    ctx.moveTo(x + rad, y);
    ctx.arcTo(x + w, y, x + w, y + h, rad);
    ctx.arcTo(x + w, y + h, x, y + h, rad);
    ctx.arcTo(x, y + h, x, y, rad);
    ctx.arcTo(x, y, x + w, y, rad);
    ctx.closePath();
  }

  /* ------------------------------------------------------------------------
     Physics & feature maps
     ------------------------------------------------------------------------ */
  function cartPoleDeriv(x, xDot, theta, thetaDot, force) {
    const cosT = Math.cos(theta);
    const sinT = Math.sin(theta);
    const temp = (force + POLE_MASS_LEN * thetaDot * thetaDot * sinT) / TOTAL_MASS;
    const denom = HALF_POLE_LEN * (4.0 / 3.0 - (MASS_POLE * cosT * cosT) / TOTAL_MASS);
    const thetaAcc = (GRAVITY * sinT - cosT * temp) / denom;
    const xAcc = temp - (POLE_MASS_LEN * thetaAcc * cosT) / TOTAL_MASS;
    return [xDot, xAcc, thetaDot, thetaAcc];
  }

  function stepCartPoleRK2(state, action) {
    const force = action === 1 ? FORCE_MAG : -FORCE_MAG;
    const x = state[0];
    const xd = state[1];
    const th = state[2];
    const thd = state[3];

    const k1 = cartPoleDeriv(x, xd, th, thd, force);
    const k2 = cartPoleDeriv(
      x + 0.5 * TAU * k1[0],
      xd + 0.5 * TAU * k1[1],
      th + 0.5 * TAU * k1[2],
      thd + 0.5 * TAU * k1[3],
      force
    );

    const nx = x + TAU * k2[0];
    const nxd = xd + TAU * k2[1];
    const nth = th + TAU * k2[2];
    const nthd = thd + TAU * k2[3];

    let failReason = "";
    if (Math.abs(nth) > THETA_LIMIT) {
      failReason = nth > 0 ? "theta_pos" : "theta_neg";
    } else if (Math.abs(nx) > X_LIMIT) {
      failReason = nx > 0 ? "x_pos" : "x_neg";
    }

    return {
      next: [nx, nxd, nth, nthd],
      done: failReason !== "",
      reason: failReason
    };
  }

  function policyFeatures(st) {
    return [st[0] / 2.4, st[1] / 2.0, st[2] / 0.21, st[3] / 1.5];
  }

  function valueFeatures(phi) {
    return [1.0, phi[0] * phi[0], phi[1] * phi[1], phi[2] * phi[2], phi[3] * phi[3]];
  }

  function fitValueBaselineMSE(v, batch) {
    const n = batch.length;
    if (n === 0) return;
    const invN = 1 / n;
    for (let epoch = 0; epoch < VALUE_FIT_STEPS; epoch++) {
      let g0 = 0;
      let g1 = 0;
      let g2 = 0;
      let g3 = 0;
      let g4 = 0;
      for (let i = 0; i < n; i++) {
        const tr = batch[i];
        const pf = tr.pf;
        const err = tr.G - dot5(v, pf);
        g0 += err * pf[0];
        g1 += err * pf[1];
        g2 += err * pf[2];
        g3 += err * pf[3];
        g4 += err * pf[4];
      }
      const step = VALUE_FIT_LR * invN;
      v[0] = clamp(v[0] + step * g0, -VALUE_CAP, VALUE_CAP);
      v[1] = clamp(v[1] + step * g1, -VALUE_CAP, VALUE_CAP);
      v[2] = clamp(v[2] + step * g2, -VALUE_CAP, VALUE_CAP);
      v[3] = clamp(v[3] + step * g3, -VALUE_CAP, VALUE_CAP);
      v[4] = clamp(v[4] + step * g4, -VALUE_CAP, VALUE_CAP);
    }
  }

  function computeMovingAvg(arr, windowSize) {
    const n = arr.length;
    const out = new Float64Array(n);
    let sum = 0;
    for (let i = 0; i < n; i++) {
      sum += arr[i];
      if (i >= windowSize) sum -= arr[i - windowSize];
      out[i] = sum / Math.min(i + 1, windowSize);
    }
    return out;
  }

  /* ------------------------------------------------------------------------
     Lab Spec & Controller
     ------------------------------------------------------------------------ */
  const SPEC = {
    id: "ch11-cartpole-ppo",
    chapter: 11,
    title: "真实物理 CartPole：REINFORCE / 基线 / PPO 实训",
    subtitle: "浏览器内实时 60 FPS 刚体倒立摆物理与真实策略梯度训练：调大步长可将普通策略梯度训崩，开启 PPO 裁剪则稳住信任域",
    tag: "策略优化 · 真物理真训练",
    formula: FORMULAS.ppo,
    controls: [
      {
        id: "algo",
        type: "select",
        label: "算法",
        options: [
          { value: "reinforce", label: "REINFORCE (无基线)" },
          { value: "baseline", label: "REINFORCE + 基线" },
          { value: "ppo", label: "PPO-Clip" }
        ],
        default: "ppo"
      },
      {
        id: "lr",
        type: "slider",
        label: "学习率 $\\alpha$",
        min: 0.02,
        max: 0.80,
        step: 0.02,
        default: 0.16,
        format: v => v.toFixed(2)
      },
      {
        id: "clip",
        type: "slider",
        label: "裁剪 $\\varepsilon$",
        min: 0.05,
        max: 0.50,
        step: 0.05,
        default: 0.20,
        format: v => v.toFixed(2)
      },
      {
        id: "speed",
        type: "select",
        label: "训练倍速",
        options: [
          { value: 1, label: "1× 实时" },
          { value: 6, label: "6× 加速" },
          { value: 24, label: "24× 快训" }
        ],
        default: 6
      },
      { id: "poke", type: "button", label: "轻推摆杆", tone: "gold" },
      { id: "reset", type: "button", label: "重置权重", tone: "primary" }
    ],

    mount: function mount(host) {
      const h = host || {};
      const P = Object.assign({}, FALLBACK_PALETTE, h.P || {});
      const makeRng =
        h.sim && typeof h.sim.mulberry32 === "function"
          ? h.sim.mulberry32
          : fallbackMulberry32;
      const canvas = h.canvas || null;

      function readParam(id, fallback) {
        if (!h.store) return fallback;
        const val = typeof h.store.get === "function" ? h.store.get(id) : h.store[id];
        return val !== undefined ? val : fallback;
      }

      /* Palette RGB caches for smooth tilt interpolation */
      const RGB_TEAL = hexToRgb(P.teal);
      const RGB_TEAL_LIGHT = hexToRgb(P.tealLight);
      const RGB_GOLD_LIGHT = hexToRgb(P.goldLight);
      const RGB_RED_LIGHT = hexToRgb(P.redLight);

      /* Parameters */
      let algo = String(readParam("algo", "ppo"));
      if (!ALGO_META[algo]) algo = "ppo";
      let lr = clamp(Number(readParam("lr", 0.16)) || 0.16, 0.02, 0.80);
      let clipEps = clamp(Number(readParam("clip", 0.20)) || 0.20, 0.05, 0.50);
      let speed = clamp(Number(readParam("speed", 6)) || 6, 1, 24);

      /* Viewport metrics */
      let viewW = h.width || 1100;
      let viewH = h.height || 640;

      /* Seed & PRNG */
      let baseSeed = DEFAULT_SEED;
      let rng = makeRng(baseSeed);

      /* Learned parameters: w = [w_x, w_xdot, w_theta, w_thetadot], bias b, value v */
      let w = [0, 0, 0, 0];
      let prevW = [0, 0, 0, 0];
      let bias = 0;
      let v = [0, 0, 0, 0, 0];
      let valueInited = false;
      let weightScaleSmooth = 2.5;

      /* Environment & episode tracking */
      let envState = [0, 0, 0, 0];
      let stepCount = 0;
      let episodeCount = 0;
      let historyStartEp = 0;
      let returns = [];
      let mean10 = 0;
      let epTraj = [];
      let batch = [];
      let epInBatch = 0;
      let updateCount = 0;
      let wheelAngle = 0;

      /* Latest action & policy probability for rendering */
      let lastAction = 1;
      let lastProbRight = 0.5;
      let lastValueEst = 0;

      /* Latest batch diagnostics for ratio plot */
      let lastRatios = []; // { r, adv, activeClip, outOfBand }
      let lastBatchSize = 0;
      let lastActiveClipFrac = 0;
      let lastOutFrac = 0;
      let lastKl = 0;
      let lastMaxRatio = 1.0;
      let lastUpdateAlgo = algo;
      let runLrMin = lr;
      let runLrMax = lr;

      /* Ghost run from previous algorithm/reset for A/B comparison */
      let ghostRun = null; // { label, returns, ma10, algo }

      /* Visual animation states */
      let simAccum = 0;
      let trail = [];
      let flashAlpha = 0;
      let flashKind = ""; // "fail" | "mastery"
      let flashReason = "";
      let flashLabel = "";
      let updateFlash = 0;
      let pokeFlash = 0;
      let pokeImpulseLast = 0;
      let pokeSign = 1;
      let metricSyncAccum = 0;

      /* Pointer interaction for pole poking */
      let isHoveringTip = false;
      let isDragging = false;
      let dragStartX = 0;
      let dragCurX = 0;
      let lastGeom = null;

      function currentAlgoColor() {
        if (algo === "ppo") return P.teal;
        if (algo === "baseline") return P.brand;
        if (episodeCount >= 30 && mean10 < 28) return P.red;
        return P.gold;
      }

      function computeRecentMean(arr, k) {
        const n = arr.length;
        if (n === 0) return 0;
        const start = Math.max(0, n - k);
        let sum = 0;
        for (let i = start; i < n; i++) sum += arr[i];
        return sum / (n - start);
      }

      function saveGhostIfUseful() {
        if (returns.length < BATCH_EPS) return;
        const copy = returns.slice();
        const meta = ALGO_META[algo] || ALGO_META.ppo;
        const lrTag =
          Math.abs(runLrMax - runLrMin) < 0.005
            ? runLrMin.toFixed(2)
            : runLrMin.toFixed(2) + "–" + runLrMax.toFixed(2);
        ghostRun = {
          label: meta.short + " α=" + lrTag,
          returns: copy,
          ma10: computeMovingAvg(copy, 10),
          startEp: historyStartEp,
          algo: algo
        };
      }

      function resetEpisode(clearTrail) {
        envState = [
          (rng() - 0.5) * 0.1,
          (rng() - 0.5) * 0.1,
          (rng() - 0.5) * 0.1,
          (rng() - 0.5) * 0.1
        ];
        stepCount = 0;
        epTraj = [];
        const f = policyFeatures(envState);
        lastProbRight = sigmoid(dot4(w, f) + bias);
        lastValueEst = dot5(v, valueFeatures(f));
        lastAction = lastProbRight >= 0.5 ? 1 : 0;
        if (clearTrail) trail.length = 0;
      }

      function performBatchUpdate() {
        const n = batch.length;
        if (n === 0) return;

        prevW = [w[0], w[1], w[2], w[3]];

        if (!valueInited && algo !== "reinforce") {
          let sumG = 0;
          for (let i = 0; i < n; i++) sumG += batch[i].G;
          v[0] = sumG / n;
          valueInited = true;
        }

        let advForDisplay = new Float64Array(n);
        let activeClipCount = 0;
        let activeTotalCount = 0;

        if (algo === "reinforce" || algo === "baseline") {
          let g0 = 0;
          let g1 = 0;
          let g2 = 0;
          let g3 = 0;
          let gb = 0;
          const invScale = 1 / PG_RETURN_SCALE;
          for (let i = 0; i < n; i++) {
            const tr = batch[i];
            const weightRaw = algo === "reinforce" ? tr.G : tr.G - dot5(v, tr.pf);
            advForDisplay[i] = weightRaw;
            const z = dot4(w, tr.f) + bias;
            const p = sigmoid(z);
            const coeff = weightRaw * invScale * (tr.a - p);
            g0 += coeff * tr.f[0];
            g1 += coeff * tr.f[1];
            g2 += coeff * tr.f[2];
            g3 += coeff * tr.f[3];
            gb += coeff;
          }
          const step = lr / BATCH_EPS;
          w[0] = clamp(w[0] + step * g0, -WEIGHT_CAP, WEIGHT_CAP);
          w[1] = clamp(w[1] + step * g1, -WEIGHT_CAP, WEIGHT_CAP);
          w[2] = clamp(w[2] + step * g2, -WEIGHT_CAP, WEIGHT_CAP);
          w[3] = clamp(w[3] + step * g3, -WEIGHT_CAP, WEIGHT_CAP);
          bias = clamp(bias + step * gb, -WEIGHT_CAP, WEIGHT_CAP);

          if (algo === "baseline") {
            fitValueBaselineMSE(v, batch);
          }
        } else {
          /* PPO-Clip: normalized advantages + 4 epochs of shuffled mini-batches */
          let meanA = 0;
          for (let i = 0; i < n; i++) {
            const aVal = batch[i].G - dot5(v, batch[i].pf);
            advForDisplay[i] = aVal;
            meanA += aVal;
          }
          meanA /= n;
          let varA = 0;
          for (let i = 0; i < n; i++) {
            const d = advForDisplay[i] - meanA;
            varA += d * d;
          }
          const stdA = Math.sqrt(varA / n) + 1e-6;
          for (let i = 0; i < n; i++) {
            advForDisplay[i] = (advForDisplay[i] - meanA) / stdA;
          }

          const indices = new Int32Array(n);
          for (let i = 0; i < n; i++) indices[i] = i;
          const mbSize = Math.max(16, Math.ceil(n / PPO_NUM_MINIBATCHES));
          const eps = clipEps;

          for (let epoch = 0; epoch < PPO_EPOCHS; epoch++) {
            for (let i = n - 1; i > 0; i--) {
              const j = Math.floor(rng() * (i + 1));
              const tmp = indices[i];
              indices[i] = indices[j];
              indices[j] = tmp;
            }
            for (let s = 0; s < n; s += mbSize) {
              const end = Math.min(n, s + mbSize);
              const m = end - s;
              let g0 = 0;
              let g1 = 0;
              let g2 = 0;
              let g3 = 0;
              let gb = 0;
              for (let k = s; k < end; k++) {
                const idx = indices[k];
                const tr = batch[idx];
                const adv = advForDisplay[idx];
                const z = dot4(w, tr.f) + bias;
                const p = sigmoid(z);
                const logp = tr.a === 1 ? logSigmoid(z) : logSigmoid(-z);
                const ratio = Math.exp(clamp(logp - tr.logp, -20, 20));
                activeTotalCount++;
                if ((adv > 0 && ratio > 1 + eps) || (adv < 0 && ratio < 1 - eps)) {
                  activeClipCount++;
                  continue;
                }
                const coeff = ratio * adv * (tr.a - p);
                g0 += coeff * tr.f[0];
                g1 += coeff * tr.f[1];
                g2 += coeff * tr.f[2];
                g3 += coeff * tr.f[3];
                gb += coeff;
              }
              const step = (lr * PPO_LR_SCALE) / m;
              w[0] = clamp(w[0] + step * g0, -WEIGHT_CAP, WEIGHT_CAP);
              w[1] = clamp(w[1] + step * g1, -WEIGHT_CAP, WEIGHT_CAP);
              w[2] = clamp(w[2] + step * g2, -WEIGHT_CAP, WEIGHT_CAP);
              w[3] = clamp(w[3] + step * g3, -WEIGHT_CAP, WEIGHT_CAP);
              bias = clamp(bias + step * gb, -WEIGHT_CAP, WEIGHT_CAP);
            }
          }
          fitValueBaselineMSE(v, batch);
        }

        /* Measure true post-update probability ratios r_t(theta) & Schulman KL */
        let klSum = 0;
        let outCount = 0;
        let maxR = 0;
        const stride = Math.max(1, n / MAX_RATIO_SAMPLES);
        const sampled = [];
        let nextSampleAt = 0;
        const epsRef = clipEps;

        for (let i = 0; i < n; i++) {
          const tr = batch[i];
          const z = dot4(w, tr.f) + bias;
          const logp = tr.a === 1 ? logSigmoid(z) : logSigmoid(-z);
          const diff = clamp(logp - tr.logp, -20, 20);
          const r = Math.exp(diff);
          klSum += r - 1 - diff;
          const out = r > 1 + epsRef || r < 1 - epsRef;
          if (out) outCount++;
          if (r > maxR) maxR = r;
          if (i >= nextSampleAt && sampled.length < MAX_RATIO_SAMPLES) {
            const adv = advForDisplay[i];
            const active =
              algo === "ppo" && ((adv > 0 && r > 1 + epsRef) || (adv < 0 && r < 1 - epsRef));
            sampled.push({
              r: r,
              adv: adv,
              activeClip: active,
              outOfBand: out
            });
            nextSampleAt += stride;
          }
        }

        lastRatios = sampled;
        lastBatchSize = n;
        lastOutFrac = outCount / n;
        lastActiveClipFrac =
          algo === "ppo" && activeTotalCount > 0 ? activeClipCount / activeTotalCount : 0;
        lastKl = Math.max(0, klSum / n);
        lastMaxRatio = maxR;
        lastUpdateAlgo = algo;
        updateCount++;
        updateFlash = 1.0;

        batch = [];
        epInBatch = 0;
      }

      function finishEpisode(reason, silent) {
        const epLen = epTraj.length;
        episodeCount++;
        returns.push(epLen);
        if (returns.length > MAX_HISTORY) {
          returns.shift();
          historyStartEp++;
        }
        mean10 = computeRecentMean(returns, 10);

        let gReturn = 0;
        for (let t = epLen - 1; t >= 0; t--) {
          gReturn = 1.0 + GAMMA * gReturn;
          epTraj[t].G = gReturn;
        }
        for (let t = 0; t < epLen; t++) {
          batch.push(epTraj[t]);
        }
        epInBatch++;

        if (!silent) {
          if (reason === "mastery") {
            flashAlpha = 0.24;
            flashKind = "mastery";
            flashReason = "mastery";
            flashLabel = "满步平衡 · 250 步";
          } else {
            flashAlpha = 0.30;
            flashKind = "fail";
            flashReason = reason;
            flashLabel =
              reason === "theta_pos" || reason === "theta_neg"
                ? "倾倒终止 · |θ| > 12°"
                : "越界终止 · |x| > 2.4 m";
          }
        }

        if (epInBatch >= BATCH_EPS) {
          performBatchUpdate();
        }
        resetEpisode(true);
      }

      function stepSimulation(silent) {
        const f = policyFeatures(envState);
        const pf = valueFeatures(f);
        const z = dot4(w, f) + bias;
        const pRight = sigmoid(z);
        const action = rng() < pRight ? 1 : 0;
        const logp = action === 1 ? logSigmoid(z) : logSigmoid(-z);

        lastProbRight = pRight;
        lastAction = action;
        lastValueEst = dot5(v, pf);

        epTraj.push({ f: f, pf: pf, a: action, logp: logp, G: 0 });

        const prevX = envState[0];
        const res = stepCartPoleRK2(envState, action);
        envState = res.next;
        stepCount++;
        wheelAngle += (envState[0] - prevX) * 6.5;

        if (res.done) {
          finishEpisode(res.reason, silent);
          return true;
        }
        if (stepCount >= MAX_STEPS) {
          finishEpisode("mastery", silent);
          return true;
        }
        return false;
      }

      function recordTrailPoint() {
        const tiltFrac = clamp(Math.abs(envState[2]) / THETA_LIMIT, 0, 1);
        trail.push({ cartX: envState[0], theta: envState[2], u: tiltFrac });
        if (trail.length > MAX_TRAIL_POINTS) {
          trail.shift();
        }
      }

      function syncFormulaAndHint() {
        if (typeof h.setFormula === "function") {
          h.setFormula(FORMULAS[algo] || FORMULAS.ppo);
        }
        if (typeof h.setHint === "function") {
          h.setHint(
            "拖拽或点击摆杆、按 A/D 或 ←/→ 施加角速度扰动，调高学习率可对比无裁剪策略梯度与 PPO-Clip 的稳定性。"
          );
        }
      }

      function syncMetrics() {
        if (typeof h.setMetrics !== "function") return;
        const meanTone =
          mean10 >= 200
            ? "teal"
            : mean10 >= 100
              ? "brand"
              : episodeCount >= 30 && mean10 < 30
                ? "red"
                : "muted";
        const stepTone = stepCount >= 200 ? "green" : "muted";
        let ratioVal = "等待首批";
        let ratioTone = "muted";
        if (updateCount > 0) {
          const klStr = lastKl >= 10 ? ">9.99" : lastKl.toFixed(3);
          if (algo === "ppo") {
            ratioVal = (lastActiveClipFrac * 100).toFixed(0) + "% / " + klStr;
            ratioTone = lastKl > 0.10 ? "red" : lastActiveClipFrac > 0.25 ? "gold" : "teal";
          } else {
            ratioVal = "未裁剪 / " + klStr;
            ratioTone = lastKl > 0.12 ? "red" : lastOutFrac > 0.25 ? "gold" : "muted";
          }
        }
        h.setMetrics([
          { label: "回合", value: String(episodeCount), tone: "brand" },
          { label: "近10局均分", value: returns.length > 0 ? mean10.toFixed(1) : "0.0", tone: meanTone },
          { label: "本次步数", value: stepCount + " / " + MAX_STEPS, tone: stepTone },
          { label: "裁剪比例 / KL", value: ratioVal, tone: ratioTone }
        ]);
      }

      function initTraining(keepSeed, doWarmStart) {
        if (!keepSeed) {
          baseSeed = (baseSeed + 101) >>> 0;
        }
        rng = makeRng(baseSeed);

        w = [
          (rng() - 0.5) * 0.16,
          (rng() - 0.5) * 0.16,
          (rng() - 0.5) * 0.16,
          (rng() - 0.5) * 0.16
        ];
        prevW = [w[0], w[1], w[2], w[3]];
        bias = 0;
        v = [0, 0, 0, 0, 0];
        valueInited = false;
        weightScaleSmooth = 2.5;

        episodeCount = 0;
        historyStartEp = 0;
        returns = [];
        mean10 = 0;
        batch = [];
        epInBatch = 0;
        updateCount = 0;
        wheelAngle = 0;

        lastRatios = [];
        lastBatchSize = 0;
        lastActiveClipFrac = 0;
        lastOutFrac = 0;
        lastKl = 0;
        lastMaxRatio = 1.0;
        lastUpdateAlgo = algo;
        runLrMin = lr;
        runLrMax = lr;

        simAccum = 0;
        flashAlpha = 0;
        flashKind = "";
        flashReason = "";
        flashLabel = "";
        updateFlash = 0;
        pokeFlash = 0;
        isDragging = false;
        trail.length = 0;

        resetEpisode(true);

        if (doWarmStart) {
          let guard = 0;
          const maxGuard = WARM_START_EPS * (MAX_STEPS + 2);
          while (episodeCount < WARM_START_EPS && guard < maxGuard) {
            stepSimulation(true);
            guard++;
          }
          updateFlash = 0;
          /* Advance 5 real steps on the visible episode so frame 1 shows live motion trail */
          for (let k = 0; k < 5; k++) {
            recordTrailPoint();
            const ended = stepSimulation(true);
            if (ended) break;
          }
        }
        recordTrailPoint();
        syncFormulaAndHint();
        syncMetrics();
      }

      function applyPoke(deltaThetaDot) {
        const imp = clamp(deltaThetaDot, -MAX_DRAG_IMPULSE, MAX_DRAG_IMPULSE);
        if (Math.abs(imp) < 0.04) return;
        envState[3] += imp;
        pokeImpulseLast = imp;
        pokeFlash = 1.0;
        const f = policyFeatures(envState);
        lastProbRight = sigmoid(dot4(w, f) + bias);
        lastValueEst = dot5(v, valueFeatures(f));
      }

      /* ------------------------------------------------------------------------
         Geometry helper for consistent rendering & pointer hit-testing
         ------------------------------------------------------------------------ */
      function computeLayout(width, height) {
        const compact = width < 720;
        const arenaRatio = height < 480 ? 0.54 : 0.58;
        const splitY = Math.round(height * arenaRatio);
        const padX = compact ? 14 : 24;

        const trackMargin = Math.max(compact ? 30 : 48, width * 0.07);
        const trackLeft = trackMargin;
        const trackRight = width - trackMargin;
        const trackSpan = Math.max(120, trackRight - trackLeft);
        const pxPerMeter = trackSpan / (2 * X_LIMIT);
        const trackY = Math.round(splitY * 0.77);

        const cartW = clamp(width * 0.062, 58, 82);
        const cartH = clamp(cartW * 0.45, 28, 36);
        const wheelR = clamp(cartH * 0.24, 6.5, 8.5);
        const cartX = trackLeft + ((envState[0] + X_LIMIT) / (2 * X_LIMIT)) * trackSpan;
        const cartBottomY = trackY - wheelR * 1.15;
        const cartTopY = cartBottomY - cartH;
        const pivotX = cartX;
        const pivotY = cartTopY + 3;

        const polePx = clamp(Math.min(pivotY - (height < 500 ? 52 : 70), 178), 84, 182);
        const tipX = pivotX + Math.sin(envState[2]) * polePx;
        const tipY = pivotY - Math.cos(envState[2]) * polePx;

        const bottomSafe = height < 480 ? 48 : 56;
        const stripTop = splitY + 12;
        const stripBottom = Math.max(stripTop + 96, height - bottomSafe);

        const wLeft = Math.round(width * 0.44);
        const wMid = Math.round(width * 0.28);
        const wRight = width - wLeft - wMid;

        return {
          w: width,
          h: height,
          compact: compact,
          splitY: splitY,
          padX: padX,
          trackLeft: trackLeft,
          trackRight: trackRight,
          trackSpan: trackSpan,
          pxPerMeter: pxPerMeter,
          trackY: trackY,
          cartW: cartW,
          cartH: cartH,
          wheelR: wheelR,
          cartX: cartX,
          cartBottomY: cartBottomY,
          cartTopY: cartTopY,
          pivotX: pivotX,
          pivotY: pivotY,
          polePx: polePx,
          tipX: tipX,
          tipY: tipY,
          stripTop: stripTop,
          stripBottom: stripBottom,
          col1: { x: 0, w: wLeft },
          col2: { x: wLeft, w: wMid },
          col3: { x: wLeft + wMid, w: wRight }
        };
      }

      /* ------------------------------------------------------------------------
         Rendering: Top Physical Arena
         ------------------------------------------------------------------------ */
      function poleColorForFrac(u) {
        if (u <= 0.52) {
          return mixRgb(RGB_TEAL, RGB_GOLD_LIGHT, u / 0.52);
        }
        return mixRgb(RGB_GOLD_LIGHT, RGB_RED_LIGHT, (u - 0.52) / 0.48);
      }

      function poleHighlightForFrac(u) {
        if (u <= 0.52) {
          return mixRgb(RGB_TEAL_LIGHT, [251, 191, 36], u / 0.52);
        }
        return mixRgb([251, 191, 36], [252, 165, 165], (u - 0.52) / 0.48);
      }

      function renderArena(ctx, g) {
        const {
          w, splitY, padX, trackLeft, trackRight, trackSpan, trackY,
          cartW, cartH, wheelR, cartX, cartBottomY, cartTopY,
          pivotX, pivotY, polePx, tipX, tipY, compact
        } = g;

        /* Subtle studio vertical backdrop */
        const bgGrad = ctx.createLinearGradient(0, 0, 0, splitY);
        bgGrad.addColorStop(0, "#FFFFFF");
        bgGrad.addColorStop(0.78, "#F8FAFC");
        bgGrad.addColorStop(1, "#F1F5F9");
        ctx.fillStyle = bgGrad;
        ctx.fillRect(0, 0, w, splitY);

        /* Faint failure or mastery wash */
        if (flashAlpha > 0.005) {
          const flashHex = flashKind === "mastery" ? P.tealLight : P.redLight;
          const rg = ctx.createRadialGradient(
            pivotX,
            pivotY - polePx * 0.45,
            24,
            pivotX,
            pivotY - polePx * 0.25,
            Math.max(w * 0.42, splitY * 0.9)
          );
          rg.addColorStop(0, rgba(flashHex, flashAlpha * 0.55));
          rg.addColorStop(1, rgba(flashHex, 0));
          ctx.fillStyle = rg;
          ctx.fillRect(0, 0, w, splitY);
        }

        /* Faint vertical distance guide lines */
        const majorTicks = [-2.4, -1.6, -0.8, 0, 0.8, 1.6, 2.4];
        ctx.save();
        ctx.lineWidth = 1;
        for (let i = 0; i < majorTicks.length; i++) {
          const val = majorTicks[i];
          const tx = trackLeft + ((val + X_LIMIT) / (2 * X_LIMIT)) * trackSpan;
          ctx.strokeStyle = val === 0 ? "rgba(15, 23, 42, 0.065)" : "rgba(15, 23, 42, 0.03)";
          ctx.beginPath();
          ctx.moveTo(tx, 58);
          ctx.lineTo(tx, trackY);
          ctx.stroke();
        }
        ctx.restore();

        /* Top-left open status header (kept clear of top-right floating .rll-metrics) */
        const algoCol = currentAlgoColor();
        const meta = ALGO_META[algo] || ALGO_META.ppo;
        const hx = Math.max(16, padX - 4);
        const hy = 22;

        ctx.save();
        ctx.fillStyle = algoCol;
        ctx.beginPath();
        ctx.arc(hx + 5, hy, 4.5, 0, Math.PI * 2);
        ctx.fill();

        ctx.font = "700 13px " + FONT_SANS;
        ctx.fillStyle = P.navy;
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText(meta.name, hx + 16, hy);
        const nameW = ctx.measureText(meta.name).width;

        ctx.font = "500 11.5px " + FONT_MONO;
        ctx.fillStyle = P.subtle;
        const paramTxt = compact
          ? "α=" + lr.toFixed(2)
          : algo === "ppo"
            ? "α=" + lr.toFixed(2) + "  ε=" + clipEps.toFixed(2) + "  4 epoch"
            : "α=" + lr.toFixed(2) + "  γ=0.99  无裁剪";
        ctx.fillText(paramTxt, hx + 26 + nameW, hy + 0.5);

        /* Compact 6-segment batch collection progress bar */
        const by = hy + 19;
        ctx.font = "500 10.5px " + FONT_SANS;
        ctx.fillStyle = P.subtle;
        ctx.fillText("批进度", hx, by);
        const segX0 = hx + 40;
        const segW = 16;
        const segH = 5.5;
        const segGap = 4;
        for (let i = 0; i < BATCH_EPS; i++) {
          const sx = segX0 + i * (segW + segGap);
          const filled = i < epInBatch;
          drawRoundedRect(ctx, sx, by - segH / 2, segW, segH, 2.5);
          if (updateFlash > 0.15) {
            ctx.fillStyle = rgba(algoCol, 0.35 + updateFlash * 0.65);
          } else {
            ctx.fillStyle = filled ? algoCol : "rgba(15, 23, 42, 0.10)";
          }
          ctx.fill();
        }
        ctx.font = "500 10.5px " + FONT_MONO;
        ctx.fillStyle = P.subtle;
        ctx.fillText(
          epInBatch + "/" + BATCH_EPS + " 局  ·  更新 #" + updateCount,
          segX0 + BATCH_EPS * (segW + segGap) + 6,
          by + 0.5
        );

        /* Subtle live physical state readout */
        if (!compact) {
          const deg = (envState[2] * 180) / Math.PI;
          const vText =
            algo === "reinforce"
              ? "基线: 无"
              : "V(s)=" + lastValueEst.toFixed(1);
          ctx.font = "500 11px " + FONT_MONO;
          ctx.fillStyle = P.muted;
          ctx.fillText(
            "x=" + fmtSigned(envState[0], 2) + "m   θ=" + fmtSigned(deg, 1) + "°   θ̇=" + fmtSigned(envState[3], 2) + "rad/s   " + vText,
            hx,
            by + 18
          );
        }
        ctx.restore();

        /* Transient failure / mastery status stamp near top-center */
        if (flashAlpha > 0.02 && flashLabel) {
          ctx.save();
          const stampA = clamp(flashAlpha * 3.2, 0, 0.92);
          ctx.font = "600 12px " + FONT_SANS;
          ctx.fillStyle = rgba(flashKind === "mastery" ? P.teal : P.red, stampA);
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(flashLabel, w * 0.5, 26);
          ctx.restore();
        }

        /* Track rail shadow & metallic rail */
        const railH = 7;
        ctx.save();
        ctx.fillStyle = "rgba(15, 23, 42, 0.06)";
        drawRoundedRect(ctx, trackLeft - 8, trackY + railH + 1, trackSpan + 16, 5, 2.5);
        ctx.fill();

        const railGrad = ctx.createLinearGradient(0, trackY, 0, trackY + railH);
        railGrad.addColorStop(0, "#CBD5E1");
        railGrad.addColorStop(0.45, "#94A3B8");
        railGrad.addColorStop(1, "#64748B");
        ctx.fillStyle = railGrad;
        drawRoundedRect(ctx, trackLeft - 10, trackY, trackSpan + 20, railH, 3.5);
        ctx.fill();

        ctx.fillStyle = "rgba(255, 255, 255, 0.55)";
        ctx.fillRect(trackLeft - 6, trackY + 1, trackSpan + 12, 1.5);

        /* Brushed-steel end-stop bumpers at -2.4m and +2.4m */
        const drawBumper = (bx, hit) => {
          const bw = 9;
          const bh = 26;
          drawRoundedRect(ctx, bx - bw / 2, trackY - bh + railH, bw, bh, 3);
          ctx.fillStyle = hit ? P.redLight : "#475569";
          ctx.fill();
          ctx.strokeStyle = hit ? P.red : "#334155";
          ctx.lineWidth = 1;
          ctx.stroke();
          if (hit && flashAlpha > 0.02) {
            ctx.fillStyle = rgba(P.redLight, flashAlpha * 0.9);
            ctx.beginPath();
            ctx.arc(bx, trackY - bh * 0.4, 18, 0, Math.PI * 2);
            ctx.fill();
          }
        };
        drawBumper(trackLeft - 6, flashReason === "x_neg" && flashAlpha > 0.03);
        drawBumper(trackRight + 6, flashReason === "x_pos" && flashAlpha > 0.03);

        /* Minor ticks every 0.4m, major ticks & labels */
        ctx.textAlign = "center";
        ctx.textBaseline = "top";
        for (let k = -6; k <= 6; k++) {
          const val = k * 0.4;
          const tx = trackLeft + ((val + X_LIMIT) / (2 * X_LIMIT)) * trackSpan;
          const isMajor = k % 2 === 0;
          ctx.strokeStyle = isMajor ? "rgba(51, 65, 85, 0.55)" : "rgba(100, 116, 139, 0.30)";
          ctx.lineWidth = isMajor ? 1.2 : 1;
          ctx.beginPath();
          ctx.moveTo(tx, trackY + railH + 1);
          ctx.lineTo(tx, trackY + railH + (isMajor ? 7 : 4));
          ctx.stroke();
          if (isMajor) {
            ctx.font = "500 10.5px " + FONT_MONO;
            ctx.fillStyle = k === 0 ? P.slate : P.subtle;
            const lbl = k === 0 ? "0" : (val > 0 ? "+" : "") + val.toFixed(1) + (Math.abs(k) === 6 ? "m" : "");
            ctx.fillText(lbl, tx, trackY + railH + 9);
          }
        }
        ctx.restore();

        /* Dashed +-12 deg failure cone anchored at cart hinge */
        const tiltFrac = clamp(Math.abs(envState[2]) / THETA_LIMIT, 0, 1);
        const coneLen = polePx + 18;
        ctx.save();
        const fanAlpha = 0.035 + tiltFrac * tiltFrac * 0.085;
        const fanHex = tiltFrac > 0.65 ? P.redLight : tiltFrac > 0.35 ? P.goldLight : P.tealLight;
        ctx.fillStyle = rgba(fanHex, fanAlpha);
        ctx.beginPath();
        ctx.moveTo(pivotX, pivotY);
        ctx.arc(pivotX, pivotY, coneLen, -Math.PI / 2 - THETA_LIMIT, -Math.PI / 2 + THETA_LIMIT);
        ctx.closePath();
        ctx.fill();

        /* Vertical 0-deg reference */
        ctx.setLineDash([2, 4]);
        ctx.strokeStyle = "rgba(100, 116, 139, 0.32)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(pivotX, pivotY);
        ctx.lineTo(pivotX, pivotY - coneLen);
        ctx.stroke();

        /* Left & right +-12 deg limit lines */
        ctx.setLineDash([5, 4]);
        for (const dir of [-1, 1]) {
          const ang = dir * THETA_LIMIT;
          const ex = pivotX + Math.sin(ang) * coneLen;
          const ey = pivotY - Math.cos(ang) * coneLen;
          const threatened =
            (dir === 1 && (envState[2] > THETA_LIMIT * 0.6 || (flashReason === "theta_pos" && flashAlpha > 0.03))) ||
            (dir === -1 && (envState[2] < -THETA_LIMIT * 0.6 || (flashReason === "theta_neg" && flashAlpha > 0.03)));
          ctx.strokeStyle = threatened ? rgba(P.redLight, 0.78) : "rgba(100, 116, 139, 0.42)";
          ctx.lineWidth = threatened ? 1.7 : 1.1;
          ctx.beginPath();
          ctx.moveTo(pivotX, pivotY);
          ctx.lineTo(ex, ey);
          ctx.stroke();

          ctx.setLineDash([]);
          ctx.font = "500 10px " + FONT_MONO;
          ctx.fillStyle = threatened ? P.red : P.subtle;
          ctx.textAlign = dir === -1 ? "right" : "left";
          ctx.textBaseline = "bottom";
          ctx.fillText(dir === -1 ? "-12°" : "+12°", ex + dir * 4, ey - 1);
          ctx.setLineDash([5, 4]);
        }
        ctx.setLineDash([]);

        /* Live angle arc between 0 and theta */
        if (Math.abs(envState[2]) > 0.01) {
          const arcR = Math.min(46, polePx * 0.32);
          ctx.strokeStyle = poleColorForFrac(tiltFrac);
          ctx.lineWidth = 2.2;
          ctx.beginPath();
          const a0 = -Math.PI / 2;
          const a1 = a0 + envState[2];
          ctx.arc(pivotX, pivotY, arcR, a0, a1, envState[2] < 0);
          ctx.stroke();
        }
        ctx.restore();

        /* Subtle fading trail of the pole tip */
        if (trail.length > 1) {
          ctx.save();
          ctx.lineCap = "round";
          ctx.lineJoin = "round";
          for (let i = 1; i < trail.length; i++) {
            const p0 = trail[i - 1];
            const p1 = trail[i];
            const frac = i / trail.length;
            const cx0 = trackLeft + ((p0.cartX + X_LIMIT) / (2 * X_LIMIT)) * trackSpan;
            const x0 = cx0 + Math.sin(p0.theta) * polePx;
            const y0 = pivotY - Math.cos(p0.theta) * polePx;
            const cx1 = trackLeft + ((p1.cartX + X_LIMIT) / (2 * X_LIMIT)) * trackSpan;
            const x1 = cx1 + Math.sin(p1.theta) * polePx;
            const y1 = pivotY - Math.cos(p1.theta) * polePx;
            ctx.strokeStyle = rgba(
              p1.u > 0.6 ? P.redLight : p1.u > 0.35 ? P.goldLight : P.tealLight,
              frac * frac * 0.42
            );
            ctx.lineWidth = 1.2 + frac * 3.0;
            ctx.beginPath();
            ctx.moveTo(x0, y0);
            ctx.lineTo(x1, y1);
            ctx.stroke();
          }
          ctx.restore();
        }

        /* Live thrust force arrow attached to the cart */
        const dir = lastAction === 1 ? 1 : -1;
        const chosenProb = dir === 1 ? lastProbRight : 1 - lastProbRight;
        const arrowLen = 28 + chosenProb * 34;
        const arrowY = cartTopY + cartH * 0.52;
        const ax0 = cartX + dir * (cartW * 0.5 + 5);
        const ax1 = ax0 + dir * arrowLen;
        const arrowHex = dir === 1 ? P.teal : P.brand;

        ctx.save();
        ctx.strokeStyle = arrowHex;
        ctx.fillStyle = arrowHex;
        ctx.lineWidth = 3.2;
        ctx.lineCap = "round";
        ctx.beginPath();
        ctx.moveTo(ax0, arrowY);
        ctx.lineTo(ax1 - dir * 8, arrowY);
        ctx.stroke();

        ctx.beginPath();
        ctx.moveTo(ax1, arrowY);
        ctx.lineTo(ax1 - dir * 10, arrowY - 5.5);
        ctx.lineTo(ax1 - dir * 10, arrowY + 5.5);
        ctx.closePath();
        ctx.fill();

        ctx.font = "600 10.5px " + FONT_MONO;
        ctx.fillStyle = arrowHex;
        ctx.textAlign = dir === 1 ? "left" : "right";
        ctx.textBaseline = "bottom";
        ctx.fillText(dir === 1 ? "+10 N" : "-10 N", ax0 + dir * 2, arrowY - 8);
        ctx.restore();

        /* Tapered pole with soft shadow & dynamic tilt color */
        const pCol = poleColorForFrac(tiltFrac);
        const pHi = poleHighlightForFrac(tiltFrac);
        ctx.save();
        ctx.translate(pivotX, pivotY);
        ctx.rotate(envState[2]);

        /* Soft shadow */
        ctx.fillStyle = "rgba(15, 23, 42, 0.10)";
        ctx.beginPath();
        ctx.moveTo(-4.8 + 2.5, 2);
        ctx.lineTo(4.8 + 2.5, 2);
        ctx.lineTo(3.0 + 2.5, -polePx + 2);
        ctx.lineTo(-3.0 + 2.5, -polePx + 2);
        ctx.closePath();
        ctx.fill();

        /* Main tapered body */
        const poleGrad = ctx.createLinearGradient(-5, 0, 5, 0);
        poleGrad.addColorStop(0, pCol);
        poleGrad.addColorStop(0.38, pHi);
        poleGrad.addColorStop(1, pCol);
        ctx.fillStyle = poleGrad;
        ctx.beginPath();
        ctx.moveTo(-5.4, 2);
        ctx.lineTo(5.4, 2);
        ctx.lineTo(3.2, -polePx);
        ctx.lineTo(-3.2, -polePx);
        ctx.closePath();
        ctx.fill();

        /* Tip mass bob */
        const tipR = isDragging ? 8 : isHoveringTip ? 7.4 : 6.2;
        if (isHoveringTip || isDragging) {
          ctx.strokeStyle = rgba(P.goldLight, isDragging ? 0.85 : 0.55);
          ctx.lineWidth = 1.6;
          ctx.setLineDash([3, 3]);
          ctx.beginPath();
          ctx.arc(0, -polePx, tipR + 7, 0, Math.PI * 2);
          ctx.stroke();
          ctx.setLineDash([]);
        }
        ctx.fillStyle = pCol;
        ctx.beginPath();
        ctx.arc(0, -polePx, tipR, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = "rgba(255, 255, 255, 0.65)";
        ctx.beginPath();
        ctx.arc(-tipR * 0.28, -polePx - tipR * 0.28, tipR * 0.34, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();

        /* Interactive drag preview arrow at pole tip */
        if (isDragging) {
          const dx = dragCurX - dragStartX;
          const previewImp = Math.abs(dx) > 10 ? clamp(dx * 0.0085, -MAX_DRAG_IMPULSE, MAX_DRAG_IMPULSE) : 0;
          if (Math.abs(previewImp) >= 0.04) {
            const pLen = clamp(Math.abs(dx), 18, 120);
            const sgn = previewImp >= 0 ? 1 : -1;
            const ex = tipX + sgn * pLen;
            ctx.save();
            ctx.strokeStyle = P.goldLight;
            ctx.fillStyle = P.goldLight;
            ctx.lineWidth = 2.6;
            ctx.setLineDash([5, 3]);
            ctx.beginPath();
            ctx.moveTo(tipX, tipY);
            ctx.lineTo(ex - sgn * 8, tipY);
            ctx.stroke();
            ctx.setLineDash([]);
            ctx.beginPath();
            ctx.moveTo(ex, tipY);
            ctx.lineTo(ex - sgn * 10, tipY - 5);
            ctx.lineTo(ex - sgn * 10, tipY + 5);
            ctx.closePath();
            ctx.fill();
            ctx.font = "600 11px " + FONT_MONO;
            ctx.textAlign = "center";
            ctx.textBaseline = "bottom";
            ctx.fillText("Δθ̇=" + fmtSigned(previewImp, 2), (tipX + ex) * 0.5, tipY - 9);
            ctx.restore();
          }
        } else if (pokeFlash > 0.02) {
          const sgn = pokeImpulseLast >= 0 ? 1 : -1;
          const len = 34 + (1 - pokeFlash) * 20;
          ctx.save();
          ctx.strokeStyle = rgba(P.goldLight, pokeFlash);
          ctx.fillStyle = rgba(P.goldLight, pokeFlash);
          ctx.lineWidth = 2.8;
          ctx.beginPath();
          ctx.moveTo(tipX, tipY);
          ctx.lineTo(tipX + sgn * (len - 7), tipY);
          ctx.stroke();
          ctx.beginPath();
          ctx.moveTo(tipX + sgn * len, tipY);
          ctx.lineTo(tipX + sgn * (len - 9), tipY - 4.5);
          ctx.lineTo(tipX + sgn * (len - 9), tipY + 4.5);
          ctx.closePath();
          ctx.fill();
          ctx.font = "600 10.5px " + FONT_MONO;
          ctx.textAlign = sgn > 0 ? "left" : "right";
          ctx.textBaseline = "bottom";
          ctx.fillText("Δθ̇=" + fmtSigned(pokeImpulseLast, 2), tipX + sgn * 6, tipY - 8);
          ctx.restore();
        }

        /* Soft shadow beneath cart */
        ctx.save();
        ctx.fillStyle = "rgba(15, 23, 42, 0.16)";
        ctx.beginPath();
        ctx.ellipse(cartX, trackY + 1.5, cartW * 0.56, 4.2, 0, 0, Math.PI * 2);
        ctx.fill();

        /* Steel-blue cart chassis */
        const cartGrad = ctx.createLinearGradient(0, cartTopY, 0, cartBottomY);
        cartGrad.addColorStop(0, "#2563EB");
        cartGrad.addColorStop(0.55, "#1E40AF");
        cartGrad.addColorStop(1, "#172554");
        drawRoundedRect(ctx, cartX - cartW / 2, cartTopY, cartW, cartH, 7);
        ctx.fillStyle = cartGrad;
        ctx.fill();
        ctx.strokeStyle = "#1E3A8A";
        ctx.lineWidth = 1.2;
        ctx.stroke();

        /* Top rim highlight & subtle inner chassis line */
        ctx.fillStyle = "rgba(255, 255, 255, 0.28)";
        drawRoundedRect(ctx, cartX - cartW / 2 + 4, cartTopY + 2.2, cartW - 8, 3.2, 1.5);
        ctx.fill();

        ctx.strokeStyle = "rgba(255, 255, 255, 0.14)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(cartX - cartW / 2 + 8, cartTopY + cartH * 0.62);
        ctx.lineTo(cartX + cartW / 2 - 8, cartTopY + cartH * 0.62);
        ctx.stroke();

        /* Rotating wheels */
        const wheelOffsets = [-cartW * 0.30, cartW * 0.30];
        const wheelY = trackY - wheelR * 0.92;
        for (let i = 0; i < 2; i++) {
          const wx = cartX + wheelOffsets[i];
          ctx.fillStyle = "#1E293B";
          ctx.beginPath();
          ctx.arc(wx, wheelY, wheelR, 0, Math.PI * 2);
          ctx.fill();
          ctx.strokeStyle = "#94A3B8";
          ctx.lineWidth = 1.6;
          ctx.stroke();

          ctx.strokeStyle = "#CBD5E1";
          ctx.lineWidth = 1.1;
          ctx.beginPath();
          ctx.moveTo(wx + Math.cos(wheelAngle) * (wheelR - 2.5), wheelY + Math.sin(wheelAngle) * (wheelR - 2.5));
          ctx.lineTo(wx - Math.cos(wheelAngle) * (wheelR - 2.5), wheelY - Math.sin(wheelAngle) * (wheelR - 2.5));
          ctx.stroke();

          ctx.fillStyle = "#E2E8F0";
          ctx.beginPath();
          ctx.arc(wx, wheelY, 2.0, 0, Math.PI * 2);
          ctx.fill();
        }

        /* Metallic hinge */
        ctx.fillStyle = "#0F172A";
        ctx.beginPath();
        ctx.arc(pivotX, pivotY, 8.6, 0, Math.PI * 2);
        ctx.fill();

        const hingeGrad = ctx.createRadialGradient(pivotX - 2, pivotY - 2, 1, pivotX, pivotY, 6.8);
        hingeGrad.addColorStop(0, "#F8FAFC");
        hingeGrad.addColorStop(0.55, "#CBD5E1");
        hingeGrad.addColorStop(1, "#64748B");
        ctx.fillStyle = hingeGrad;
        ctx.beginPath();
        ctx.arc(pivotX, pivotY, 6.6, 0, Math.PI * 2);
        ctx.fill();

        ctx.fillStyle = "#334155";
        ctx.beginPath();
        ctx.arc(pivotX, pivotY, 2.1, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();

        /* Inline Bernoulli policy probability bar centered below track */
        const barW = clamp(w * 0.24, 150, 260);
        const barH = 7;
        const barX = w * 0.5 - barW * 0.5;
        const barY = Math.min(splitY - 19, trackY + railH + 34);
        const pL = 1 - lastProbRight;
        const pR = lastProbRight;

        ctx.save();
        drawRoundedRect(ctx, barX, barY - barH / 2, barW, barH, barH / 2);
        ctx.fillStyle = "rgba(15, 23, 42, 0.08)";
        ctx.fill();
        ctx.save();
        ctx.clip();
        const splitPx = barW * pL;
        if (splitPx > 0.5) {
          ctx.fillStyle = lastAction === 0 ? P.brand : rgba(P.brandLight, 0.36);
          ctx.fillRect(barX, barY - barH / 2, splitPx, barH);
        }
        if (barW - splitPx > 0.5) {
          ctx.fillStyle = lastAction === 1 ? P.teal : rgba(P.tealLight, 0.36);
          ctx.fillRect(barX + splitPx, barY - barH / 2, barW - splitPx, barH);
        }
        ctx.restore();

        /* 0.5 center tick */
        ctx.strokeStyle = "#FFFFFF";
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.moveTo(w * 0.5, barY - barH / 2 - 1.5);
        ctx.lineTo(w * 0.5, barY + barH / 2 + 1.5);
        ctx.stroke();

        ctx.font = (lastAction === 0 ? "700" : "500") + " 11px " + FONT_MONO;
        ctx.fillStyle = lastAction === 0 ? P.brand : P.subtle;
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        ctx.fillText("◀ π(左|s) " + (pL * 100).toFixed(0) + "%", barX - 9, barY + 0.5);

        ctx.font = (lastAction === 1 ? "700" : "500") + " 11px " + FONT_MONO;
        ctx.fillStyle = lastAction === 1 ? P.teal : P.subtle;
        ctx.textAlign = "left";
        ctx.fillText("π(右|s) " + (pR * 100).toFixed(0) + "% ▶", barX + barW + 9, barY + 0.5);
        ctx.restore();
      }

      /* ------------------------------------------------------------------------
         Rendering: Bottom Left — Live Real Episode Return Curve
         ------------------------------------------------------------------------ */
      function renderReturnChart(ctx, g) {
        const col = g.col1;
        const padL = g.compact ? 36 : 44;
        const padR = g.compact ? 14 : 20;
        const x0 = col.x + padL;
        const x1 = col.x + col.w - padR;
        const yTitle = g.stripTop + 8;
        const y0 = g.stripTop + 26;
        const y1 = g.stripBottom - 16;
        const pw = Math.max(40, x1 - x0);
        const ph = Math.max(40, y1 - y0);

        const algoCol = currentAlgoColor();
        const ma10 = computeMovingAvg(returns, 10);

        ctx.save();
        /* Header */
        ctx.font = "700 12.5px " + FONT_SANS;
        ctx.fillStyle = P.navy;
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText("回合回报曲线", col.x + (g.compact ? 12 : 20), yTitle);

        /* Minimal inline legend */
        let legX = x1;
        ctx.font = "500 10.5px " + FONT_SANS;
        ctx.textAlign = "right";
        if (ghostRun) {
          const gLbl = "上轮 " + ghostRun.label;
          ctx.fillStyle = P.subtle;
          ctx.fillText(gLbl, legX, yTitle);
          const gw = ctx.measureText(gLbl).width;
          ctx.setLineDash([4, 3]);
          ctx.strokeStyle = "rgba(100, 116, 139, 0.72)";
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          ctx.moveTo(legX - gw - 18, yTitle);
          ctx.lineTo(legX - gw - 5, yTitle);
          ctx.stroke();
          ctx.setLineDash([]);
          legX -= gw + 28;
        }
        const curLbl = col.w < 400 ? "均线" : "近10局均线";
        ctx.fillStyle = algoCol;
        ctx.fillText(curLbl, legX, yTitle);
        const cw = ctx.measureText(curLbl).width;
        ctx.strokeStyle = algoCol;
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        ctx.moveTo(legX - cw - 18, yTitle);
        ctx.lineTo(legX - cw - 5, yTitle);
        ctx.stroke();

        /* Axes & grid */
        const yMax = 260;
        const toY = (val) => y1 - (clamp(val, 0, yMax) / yMax) * ph;
        const ghostEnd = ghostRun ? ghostRun.startEp + ghostRun.returns.length : 0;
        const curEnd = historyStartEp + returns.length;
        const xMax = Math.max(60, Math.ceil(Math.max(curEnd, ghostEnd) / 20) * 20);
        const xMin = Math.min(historyStartEp, ghostRun ? ghostRun.startEp : historyStartEp);
        const xSpan = Math.max(20, xMax - xMin);
        const toX = (ep) => x0 + ((ep - xMin) / xSpan) * pw;

        const yTicks = [0, 50, 100, 150, 200, 250];
        ctx.font = "500 10px " + FONT_MONO;
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        for (let i = 0; i < yTicks.length; i++) {
          const val = yTicks[i];
          const py = toY(val);
          ctx.beginPath();
          if (val === 250) {
            ctx.setLineDash([5, 4]);
            ctx.strokeStyle = rgba(P.teal, 0.42);
            ctx.lineWidth = 1.1;
          } else {
            ctx.setLineDash([]);
            ctx.strokeStyle = val === 0 ? "rgba(15, 23, 42, 0.18)" : "rgba(15, 23, 42, 0.055)";
            ctx.lineWidth = 1;
          }
          ctx.moveTo(x0, py);
          ctx.lineTo(x1, py);
          ctx.stroke();
          ctx.setLineDash([]);
          ctx.fillStyle = val === 250 ? P.teal : P.subtle;
          ctx.fillText(String(val), x0 - 6, py);
        }

        /* Mastery line inline tag */
        ctx.font = "500 9.5px " + FONT_SANS;
        ctx.fillStyle = rgba(P.teal, 0.78);
        ctx.textAlign = "right";
        ctx.textBaseline = "bottom";
        ctx.fillText("250 满步", x1 - 2, toY(250) - 2);

        /* X-axis ticks */
        const xStep = xSpan <= 80 ? 20 : xSpan <= 200 ? 40 : Math.ceil(xSpan / 5 / 20) * 20;
        const firstTick = Math.ceil(xMin / xStep) * xStep;
        ctx.font = "500 10px " + FONT_MONO;
        ctx.fillStyle = P.subtle;
        ctx.textAlign = "center";
        ctx.textBaseline = "top";
        for (let ep = firstTick; ep <= xMax; ep += xStep) {
          const px = toX(ep);
          if (x1 - px < 28) continue;
          ctx.fillText(String(ep), px, y1 + 4);
        }
        ctx.textAlign = "right";
        ctx.font = "500 9.5px " + FONT_MONO;
        ctx.fillText(xMax + " 局", x1, y1 + 4);

        /* Ghost curve (previous run MA10) */
        if (ghostRun && ghostRun.ma10.length > 1) {
          ctx.save();
          ctx.setLineDash([5, 4]);
          ctx.strokeStyle = "rgba(100, 116, 139, 0.58)";
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          for (let i = 0; i < ghostRun.ma10.length; i++) {
            const px = toX(ghostRun.startEp + i + 1);
            const py = toY(ghostRun.ma10[i]);
            if (i === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          }
          ctx.stroke();
          ctx.setLineDash([]);
          ctx.restore();
        }

        /* Faint per-episode raw dots */
        if (returns.length > 0) {
          ctx.fillStyle = rgba(algoCol, 0.28);
          for (let i = 0; i < returns.length; i++) {
            const px = toX(historyStartEp + i + 1);
            const py = toY(returns[i]);
            ctx.beginPath();
            ctx.arc(px, py, 2.0, 0, Math.PI * 2);
            ctx.fill();
          }

          /* Soft area fill under MA10 */
          if (ma10.length > 1) {
            const areaGrad = ctx.createLinearGradient(0, y0, 0, y1);
            areaGrad.addColorStop(0, rgba(algoCol, 0.16));
            areaGrad.addColorStop(1, rgba(algoCol, 0.01));
            ctx.fillStyle = areaGrad;
            ctx.beginPath();
            ctx.moveTo(toX(historyStartEp + 1), y1);
            for (let i = 0; i < ma10.length; i++) {
              ctx.lineTo(toX(historyStartEp + i + 1), toY(ma10[i]));
            }
            ctx.lineTo(toX(historyStartEp + ma10.length), y1);
            ctx.closePath();
            ctx.fill();

            /* Bold MA10 curve */
            ctx.strokeStyle = algoCol;
            ctx.lineWidth = 2.3;
            ctx.lineJoin = "round";
            ctx.lineCap = "round";
            ctx.beginPath();
            for (let i = 0; i < ma10.length; i++) {
              const px = toX(historyStartEp + i + 1);
              const py = toY(ma10[i]);
              if (i === 0) ctx.moveTo(px, py);
              else ctx.lineTo(px, py);
            }
            ctx.stroke();
          }

          /* Live head dot */
          const lastIdx = ma10.length - 1;
          const lx = toX(historyStartEp + lastIdx + 1);
          const ly = toY(ma10[lastIdx]);
          ctx.fillStyle = rgba(algoCol, 0.22);
          ctx.beginPath();
          ctx.arc(lx, ly, 6, 0, Math.PI * 2);
          ctx.fill();
          ctx.fillStyle = algoCol;
          ctx.beginPath();
          ctx.arc(lx, ly, 3.2, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.restore();
      }

      /* ------------------------------------------------------------------------
         Rendering: Bottom Middle — Live PPO Ratio r_t(theta) & Clipping Band
         ------------------------------------------------------------------------ */
      function renderRatioChart(ctx, g) {
        const col = g.col2;
        const padL = g.compact ? 32 : 40;
        const padR = g.compact ? 18 : 26;
        const x0 = col.x + padL;
        const x1 = col.x + col.w - padR;
        const yTitle = g.stripTop + 8;
        const y0 = g.stripTop + 26;
        const y1 = g.stripBottom - 16;
        const pw = Math.max(40, x1 - x0);
        const ph = Math.max(40, y1 - y0);

        const yMin = 0.30;
        const yMax = 1.90;
        const toY = (r) => y1 - ((clamp(r, yMin, yMax) - yMin) / (yMax - yMin)) * ph;

        ctx.save();
        /* Header */
        ctx.font = "700 12.5px " + FONT_SANS;
        ctx.fillStyle = P.navy;
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText(g.compact ? "概率比 rₜ(θ)" : "概率比 rₜ(θ) 与裁剪带", col.x + (g.compact ? 10 : 16), yTitle);

        if (updateCount > 0) {
          ctx.font = "600 10.5px " + FONT_MONO;
          ctx.textAlign = "right";
          if (algo === "ppo") {
            ctx.fillStyle = lastActiveClipFrac > 0.25 ? P.gold : P.teal;
            ctx.fillText("裁剪 " + (lastActiveClipFrac * 100).toFixed(0) + "%", x1 + 8, yTitle);
          } else {
            ctx.fillStyle = lastOutFrac > 0.25 ? P.red : P.subtle;
            ctx.fillText("越界 " + (lastOutFrac * 100).toFixed(0) + "%", x1 + 8, yTitle);
          }
        }

        /* Shaded [1 - eps, 1 + eps] trust band */
        const loBand = 1 - clipEps;
        const hiBand = 1 + clipEps;
        const yHi = toY(hiBand);
        const yLo = toY(loBand);
        const isPpo = algo === "ppo";

        ctx.fillStyle = isPpo
          ? rgba(P.tealLight, 0.11 + updateFlash * 0.08)
          : "rgba(100, 116, 139, 0.075)";
        ctx.fillRect(x0, yHi, pw, Math.max(1, yLo - yHi));

        /* Subtle gridlines */
        const rTicks = [0.4, 0.8, 1.0, 1.2, 1.6, 1.8];
        ctx.font = "500 9.5px " + FONT_MONO;
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        for (let i = 0; i < rTicks.length; i++) {
          const val = rTicks[i];
          const py = toY(val);
          ctx.strokeStyle = val === 1.0 ? "rgba(15, 23, 42, 0.28)" : "rgba(15, 23, 42, 0.055)";
          ctx.lineWidth = val === 1.0 ? 1.2 : 1;
          ctx.beginPath();
          ctx.moveTo(x0, py);
          ctx.lineTo(x1, py);
          ctx.stroke();
          ctx.fillStyle = val === 1.0 ? P.slate : P.subtle;
          ctx.fillText(val.toFixed(1), x0 - 5, py);
        }

        /* Dashed clipping envelope lines 1 + eps and 1 - eps */
        ctx.setLineDash([4, 3]);
        ctx.strokeStyle = isPpo ? rgba(P.teal, 0.72) : "rgba(100, 116, 139, 0.45)";
        ctx.lineWidth = 1.25;
        ctx.beginPath();
        ctx.moveTo(x0, yHi);
        ctx.lineTo(x1, yHi);
        ctx.moveTo(x0, yLo);
        ctx.lineTo(x1, yLo);
        ctx.stroke();
        ctx.setLineDash([]);

        const yOne = toY(1.0);
        ctx.font = "500 9.5px " + FONT_MONO;
        ctx.fillStyle = isPpo ? P.teal : P.subtle;
        ctx.textAlign = "left";
        ctx.fillText("1+ε", x1 + 3, Math.min(yHi, yOne - 6.5));
        ctx.fillText("1-ε", x1 + 3, Math.max(yLo, yOne + 6.5));

        /* Bottom hairline */
        ctx.strokeStyle = "rgba(15, 23, 42, 0.16)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(x0, y1);
        ctx.lineTo(x1, y1);
        ctx.stroke();

        /* Plot actual batch transition ratios r_t(theta) */
        const m = lastRatios.length;
        if (m === 0) {
          ctx.font = "500 11px " + FONT_SANS;
          ctx.fillStyle = P.subtle;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText("等待首个批次 (" + epInBatch + "/" + BATCH_EPS + ")", x0 + pw * 0.5, y0 + ph * 0.5);
        } else {
          let overflowed = false;
          for (let i = 0; i < m; i++) {
            const pt = lastRatios[i];
            const px = x0 + 3 + ((i + 0.5) / m) * Math.max(10, pw - 6);
            const rawR = pt.r;
            const py = toY(rawR);
            const isOverHi = rawR > yMax;
            const isOverLo = rawR < yMin;
            if (isOverHi || isOverLo) overflowed = true;

            const outNow = rawR > hiBand || rawR < loBand;
            const activeNow =
              lastUpdateAlgo === "ppo" &&
              ((pt.adv > 0 && rawR > hiBand) || (pt.adv < 0 && rawR < loBand));

            let dotHex = P.teal;
            if (lastUpdateAlgo === "ppo") {
              dotHex = activeNow ? P.goldLight : outNow ? P.brandLight : P.teal;
            } else {
              dotHex = outNow ? P.redLight : P.teal;
            }

            /* Stem from r = 1.0 */
            ctx.strokeStyle = rgba(dotHex, outNow ? 0.34 : 0.18);
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.moveTo(px, yOne);
            ctx.lineTo(px, py);
            ctx.stroke();

            if (isOverHi || isOverLo) {
              /* Sharp chevron/triangle indicating value escaped plotted y-range */
              const s = isOverHi ? -1 : 1;
              ctx.fillStyle = dotHex;
              ctx.beginPath();
              ctx.moveTo(px, py + s * 1);
              ctx.lineTo(px - 3, py - s * 4.5);
              ctx.lineTo(px + 3, py - s * 4.5);
              ctx.closePath();
              ctx.fill();
            } else {
              ctx.fillStyle = dotHex;
              ctx.beginPath();
              ctx.arc(px, py, activeNow ? 2.8 : 2.1, 0, Math.PI * 2);
              ctx.fill();
              if (activeNow) {
                ctx.strokeStyle = P.gold;
                ctx.lineWidth = 0.8;
                ctx.stroke();
              }
            }
          }

          /* Bottom axis micro-caption */
          ctx.font = "500 9.5px " + FONT_MONO;
          ctx.fillStyle = P.subtle;
          ctx.textAlign = "left";
          ctx.textBaseline = "top";
          ctx.fillText("N=" + lastBatchSize + "  KL=" + (lastKl >= 10 ? ">9.99" : lastKl.toFixed(3)), x0, y1 + 4);
          if (overflowed) {
            ctx.textAlign = "right";
            ctx.fillStyle = lastUpdateAlgo === "ppo" ? P.gold : P.red;
            const maxStr = lastMaxRatio > 99 ? ">99" : lastMaxRatio.toFixed(2);
            ctx.fillText("max r=" + maxStr, x1 + 8, y1 + 4);
          } else {
            ctx.textAlign = "right";
            ctx.fillStyle = P.subtle;
            ctx.fillText(
              lastUpdateAlgo === "ppo" ? "橙=裁剪  青=保留" : "红=越界  青=带内",
              x1 + 8,
              y1 + 4
            );
          }
        }
        ctx.restore();
      }

      /* ------------------------------------------------------------------------
         Rendering: Bottom Right — Live 4-Weight Bar Gauge
         ------------------------------------------------------------------------ */
      function renderWeightGauge(ctx, g) {
        const col = g.col3;
        const padL = g.compact ? 12 : 18;
        const padR = g.compact ? 12 : 20;
        const x0 = col.x + padL;
        const x1 = col.x + col.w - padR;
        const yTitle = g.stripTop + 8;
        const y0 = g.stripTop + 28;
        const y1 = g.stripBottom - 16;
        const innerW = Math.max(80, x1 - x0);
        const ph = Math.max(60, y1 - y0);

        const maxAbsW = Math.max(Math.abs(w[0]), Math.abs(w[1]), Math.abs(w[2]), Math.abs(w[3]));
        const targetScale = Math.max(2.5, Math.ceil(maxAbsW * 1.18 * 2) / 2);
        weightScaleSmooth = lerp(weightScaleSmooth, targetScale, 0.18);
        const scale = Math.max(2.5, weightScaleSmooth);

        ctx.save();
        /* Header */
        ctx.font = "700 12.5px " + FONT_SANS;
        ctx.fillStyle = P.navy;
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText("策略权重 θ 实时演化", x0, yTitle);

        const biasSaturated = Math.abs(bias) > 2.5;
        ctx.font = (biasSaturated ? "700" : "500") + " 10.5px " + FONT_MONO;
        ctx.fillStyle = biasSaturated ? P.red : P.subtle;
        ctx.textAlign = "right";
        ctx.fillText("b=" + fmtSigned(bias, 2), x1, yTitle);

        const labelColW = g.compact ? 62 : 76;
        const valColW = 46;
        const trackX0 = x0 + labelColW;
        const trackX1 = Math.max(trackX0 + 44, x1 - valColW);
        const trackMid = (trackX0 + trackX1) * 0.5;
        const halfTrack = (trackX1 - trackX0) * 0.5;

        const items = [
          { sym: "w_x", desc: "位置", val: w[0], prev: prevW[0] },
          { sym: "w_ẋ", desc: "速度", val: w[1], prev: prevW[1] },
          { sym: "w_θ", desc: "倾角", val: w[2], prev: prevW[2] },
          { sym: "w_θ̇", desc: "角速", val: w[3], prev: prevW[3] }
        ];

        const rowH = ph / 4;
        const barH = clamp(rowH * 0.42, 10, 15);

        /* Zero vertical center rule */
        ctx.strokeStyle = "rgba(15, 23, 42, 0.22)";
        ctx.lineWidth = 1.1;
        ctx.beginPath();
        ctx.moveTo(trackMid, y0 + 2);
        ctx.lineTo(trackMid, y1 - 2);
        ctx.stroke();

        /* Scale tick labels */
        ctx.font = "500 9.5px " + FONT_MONO;
        ctx.fillStyle = P.subtle;
        ctx.textBaseline = "top";
        ctx.textAlign = "left";
        ctx.fillText("-" + scale.toFixed(1), trackX0, y1 + 4);
        ctx.textAlign = "center";
        ctx.fillText("0", trackMid, y1 + 4);
        ctx.textAlign = "right";
        ctx.fillText("+" + scale.toFixed(1), trackX1, y1 + 4);

        for (let i = 0; i < 4; i++) {
          const it = items[i];
          const cy = y0 + (i + 0.5) * rowH;
          const isKeyAngle = i >= 2;

          /* Label */
          ctx.textBaseline = "middle";
          ctx.textAlign = "left";
          ctx.font = (isKeyAngle ? "700" : "600") + " 11.5px " + FONT_MONO;
          ctx.fillStyle = isKeyAngle ? P.navy : P.slate;
          ctx.fillText(it.sym, x0, cy);

          if (!g.compact) {
            ctx.font = "500 10.5px " + FONT_SANS;
            ctx.fillStyle = P.subtle;
            ctx.fillText(it.desc, x0 + 36, cy + 0.5);
          }

          /* Background bar track */
          drawRoundedRect(ctx, trackX0, cy - barH / 2, trackX1 - trackX0, barH, barH / 2);
          ctx.fillStyle = "rgba(15, 23, 42, 0.055)";
          ctx.fill();

          /* Filled diverging bar */
          const norm = clamp(it.val / scale, -1, 1);
          const len = Math.abs(norm) * halfTrack;
          const barCol = it.val >= 0 ? (isKeyAngle ? P.teal : P.brandLight) : P.goldLight;
          if (len > 0.8) {
            const bx = norm >= 0 ? trackMid : trackMid - len;
            drawRoundedRect(ctx, bx, cy - barH / 2, len, barH, 3);
            ctx.fillStyle = barCol;
            ctx.fill();
          }

          /* Previous-batch ghost marker tick */
          if (updateCount > 0) {
            const pNorm = clamp(it.prev / scale, -1, 1);
            const px = trackMid + pNorm * halfTrack;
            ctx.strokeStyle = "rgba(15, 23, 42, 0.45)";
            ctx.lineWidth = 1.4;
            ctx.beginPath();
            ctx.moveTo(px, cy - barH / 2 - 2);
            ctx.lineTo(px, cy + barH / 2 + 2);
            ctx.stroke();
          }

          /* Signed numeric value */
          ctx.font = "600 10.5px " + FONT_MONO;
          ctx.fillStyle = it.val >= 0 ? (isKeyAngle ? P.teal : P.brand) : P.gold;
          ctx.textAlign = "right";
          ctx.fillText(fmtSigned(it.val, 2), x1, cy + 0.5);
        }

        /* Concise interpretive line tucked bottom-right (well clear of left formula pill) */
        if (innerW >= 190 && g.h - g.stripBottom >= 26) {
          ctx.font = "500 9.5px " + FONT_SANS;
          ctx.fillStyle = P.subtle;
          ctx.textAlign = "right";
          ctx.textBaseline = "top";
          ctx.fillText("w_θ, w_θ̇ > 0：右倾时增大右推概率", x1, y1 + 20);
        }
        ctx.restore();
      }

      /* ------------------------------------------------------------------------
         Controller lifecycle callbacks
         ------------------------------------------------------------------------ */
      function resize(w, height) {
        viewW = Math.max(1, Number(w) || viewW);
        viewH = Math.max(1, Number(height) || viewH);
      }

      function update(dt) {
        const safeDt = clamp(Number(dt) || 0, 0, 0.05);

        if (flashAlpha > 0) flashAlpha = Math.max(0, flashAlpha - safeDt * 0.82);
        if (updateFlash > 0) updateFlash = Math.max(0, updateFlash - safeDt * 2.2);
        if (pokeFlash > 0) pokeFlash = Math.max(0, pokeFlash - safeDt * 2.0);

        if (!isDragging) {
          simAccum += safeDt * speed;
          let stepsRun = 0;
          let ended = false;
          while (simAccum >= TAU && stepsRun < MAX_STEPS_PER_FRAME) {
            simAccum -= TAU;
            ended = stepSimulation(false);
            stepsRun++;
            if (speed === 1) recordTrailPoint();
          }
          if (simAccum > TAU * MAX_STEPS_PER_FRAME) {
            simAccum = 0;
          }
          if (speed > 1 && stepsRun > 0 && !ended) {
            recordTrailPoint();
          }
        }

        metricSyncAccum += safeDt;
        if (metricSyncAccum >= 0.08) {
          metricSyncAccum = 0;
          syncMetrics();
        }
      }

      function render(ctx, w, height) {
        if (!ctx) return;
        const cw = Math.max(1, Number(w) || viewW);
        const ch = Math.max(1, Number(height) || viewH);
        viewW = cw;
        viewH = ch;

        const g = computeLayout(cw, ch);
        lastGeom = g;

        /* Bottom strip open backdrop */
        ctx.fillStyle = "#F8FAFC";
        ctx.fillRect(0, g.splitY, cw, ch - g.splitY);

        renderArena(ctx, g);

        /* Open minimal hairlines separating arena & 3-part bottom strip */
        ctx.save();
        ctx.strokeStyle =
          updateFlash > 0.05
            ? rgba(currentAlgoColor(), 0.14 + updateFlash * 0.35)
            : "rgba(15, 23, 42, 0.09)";
        ctx.lineWidth = updateFlash > 0.05 ? 1.4 : 1;
        ctx.beginPath();
        ctx.moveTo(0, g.splitY + 0.5);
        ctx.lineTo(cw, g.splitY + 0.5);
        ctx.stroke();

        ctx.strokeStyle = "rgba(15, 23, 42, 0.075)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(g.col2.x + 0.5, g.splitY + 12);
        ctx.lineTo(g.col2.x + 0.5, g.stripBottom);
        ctx.moveTo(g.col3.x + 0.5, g.splitY + 12);
        ctx.lineTo(g.col3.x + 0.5, g.stripBottom);
        ctx.stroke();
        ctx.restore();

        renderReturnChart(ctx, g);
        renderRatioChart(ctx, g);
        renderWeightGauge(ctx, g);
      }

      function onParam(id, val) {
        if (id === "algo") {
          const next = String(val);
          if (!ALGO_META[next] || next === algo) return;
          saveGhostIfUseful();
          algo = next;
          /* Keep the same seed on algorithm switch for controlled A/B comparison */
          initTraining(true, true);
        } else if (id === "lr") {
          lr = clamp(Number(val) || 0.16, 0.02, 0.80);
          if (lr < runLrMin) runLrMin = lr;
          if (lr > runLrMax) runLrMax = lr;
        } else if (id === "clip") {
          clipEps = clamp(Number(val) || 0.20, 0.05, 0.50);
          syncMetrics();
        } else if (id === "speed") {
          speed = clamp(Number(val) || 6, 1, 24);
          simAccum = 0;
        }
      }

      function onAction(id) {
        if (id === "poke") {
          applyPoke(pokeSign * POKE_IMPULSE);
          pokeSign = -pokeSign;
        } else if (id === "reset") {
          saveGhostIfUseful();
          initTraining(false, false);
        }
      }

      function setCursor(name) {
        if (canvas && canvas.style && canvas.style.cursor !== name) {
          canvas.style.cursor = name;
        }
      }

      function isNearPole(x, y, g) {
        if (!g || y > g.splitY) return false;
        const dTip = Math.hypot(x - g.tipX, y - g.tipY);
        if (dTip <= 28) return true;
        const vx = g.tipX - g.pivotX;
        const vy = g.tipY - g.pivotY;
        const len2 = vx * vx + vy * vy || 1;
        const t = clamp(((x - g.pivotX) * vx + (y - g.pivotY) * vy) / len2, 0.15, 1.0);
        const px = g.pivotX + t * vx;
        const py = g.pivotY + t * vy;
        return Math.hypot(x - px, y - py) <= 18;
      }

      function onPointer(type, x, y) {
        const g = lastGeom || computeLayout(viewW, viewH);
        if (type === "move") {
          if (isDragging) {
            dragCurX = x;
            setCursor("grabbing");
          } else {
            isHoveringTip = isNearPole(x, y, g);
            setCursor(isHoveringTip ? "grab" : y < g.splitY ? "pointer" : "");
          }
        } else if (type === "down") {
          if (y <= g.splitY) {
            isDragging = true;
            dragStartX = x;
            dragCurX = x;
            isHoveringTip = true;
            setCursor("grabbing");
          }
        } else if (type === "up") {
          if (isDragging) {
            const dx = dragCurX - dragStartX;
            isDragging = false;
            isHoveringTip = isNearPole(x, y, g);
            setCursor(isHoveringTip ? "grab" : y < g.splitY ? "pointer" : "");
            if (Math.abs(dx) > 10) {
              applyPoke(clamp(dx * 0.0085, -MAX_DRAG_IMPULSE, MAX_DRAG_IMPULSE));
            } else {
              const tapDir = x >= g.pivotX ? 1 : -1;
              applyPoke(tapDir * POKE_IMPULSE);
            }
          }
        } else if (type === "leave") {
          if (!isDragging) {
            isHoveringTip = false;
            setCursor("");
          }
        }
      }

      function onKey(type, key) {
        if (type !== "down") return;
        if (key === "ArrowRight" || key === "d" || key === "D") {
          applyPoke(POKE_IMPULSE);
        } else if (key === "ArrowLeft" || key === "a" || key === "A") {
          applyPoke(-POKE_IMPULSE);
        }
      }

      function destroy() {
        isDragging = false;
        isHoveringTip = false;
        setCursor("");
        trail.length = 0;
        batch.length = 0;
        epTraj.length = 0;
      }

      /* Fast 15-episode warm start on mount so the very first frame shows real training */
      initTraining(true, true);

      return {
        resize: resize,
        update: update,
        render: render,
        onAction: onAction,
        onParam: onParam,
        onPointer: onPointer,
        onKey: onKey,
        destroy: destroy
      };
    }
  };

  if (global.RLLab && typeof global.RLLab.register === "function") {
    global.RLLab.register(SPEC);
  }
})(typeof window !== "undefined" ? window : globalThis);
