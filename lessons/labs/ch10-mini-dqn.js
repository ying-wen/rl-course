/* ==========================================================================
   v3.0 Real-Simulation Microworld #7
   第 10 章：浏览器真·反向传播 Mini-DQN 实训（接球环境）(ch10-mini-dqn)
   - 真实 6x6 离散接球环境（CatcherEnv）：每局 5 步，接住 +1 / 漏接 -1，gamma = 0.92
   - 真实 4 -> 24 -> 3 ReLU MLP（Float64Array）+ 精确 MSE 反向传播 + Adam 优化器
   - 梯度裁剪 |g| <= 5.0：关闭回放或目标网络时呈现真实振荡与退化且不出现 NaN
   - 三项真实消融开关：经验回放（容量 1200 / 批 16）、目标网络冻结（C = 60）、Double DQN
   - 固定 180 个最优轨迹探针状态精确计算 E[max Q(s,a)] 与解析最优值 V* = 0.8523
   - 切换消融开关或重置网络自动保存上轮接球率与 max Q 虚线残影供即时 A/B 对比
   - 零伪造曲线、零外部依赖、不重置画布变换矩阵、Academic Blue 纯净画布
   ========================================================================== */
(function (global) {
  "use strict";

  /* ---------- 环境与算法超参数 ---------- */
  const COLS = 6;
  const ROWS = 6;
  const MAX_ROW = ROWS - 1;
  const GAMMA = 0.92;

  const IN_DIM = 4;
  const HID_DIM = 24;
  const OUT_DIM = 3;

  const REPLAY_CAP = 1200;
  const BATCH_SIZE = 16;
  const TARGET_SYNC_C = 60;
  const ONLINE_REPEATS = 3;

  const EPS_START = 0.90;
  const EPS_END = 0.05;
  const EPS_DECAY_STEPS = 1500;

  const ADAM_B1 = 0.9;
  const ADAM_B2 = 0.999;
  const ADAM_EPS = 1e-8;
  const GRAD_CLIP = 5.0;

  const WARM_START_STEPS = 350;
  const CATCH_WINDOW = 50;
  const STRIP_LEN = 120;
  const BASE_STEPS_PER_SEC = 4.0;
  const MAX_HIST_POINTS = 360;
  const INIT_SAMPLE_STRIDE = 20;
  const DEFAULT_X_MAX = 2500;
  const INIT_SEED = 202610;

  const ACTION_LABELS = ["左", "停", "右"];
  const ACTION_DELTAS = [-1, 0, 1];

  const FORMULA_DDQN =
    "Y_t^{\\mathrm{DDQN}} = R_{t+1} + \\gamma\\, Q_{\\theta^-}\\!\\Bigl(S_{t+1},\\; \\arg\\max_{a} Q_\\theta(S_{t+1}, a)\\Bigr)";
  const FORMULA_DQN =
    "Y_t^{\\mathrm{DQN}} = R_{t+1} + \\gamma\\, \\max_{a} Q_{\\theta^-}(S_{t+1}, a)";
  const FORMULA_MOVING =
    "Y_t = R_{t+1} + \\gamma\\, \\max_{a} Q_\\theta(S_{t+1}, a)\\quad(\\theta^- \\equiv \\theta)";

  const DEFAULT_PALETTE = {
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
    white: "#FFFFFF"
  };

  const FONT_SANS =
    '-apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", "Noto Sans CJK SC", "Segoe UI", sans-serif';
  const FONT_MONO =
    'ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace';

  /* ---------- 确定性随机数生成器（Mulberry32 + Box-Muller） ---------- */
  function createRng(seed) {
    let s = seed >>> 0;
    function rand() {
      s = (s + 0x6d2b79f5) >>> 0;
      let t = Math.imul(s ^ (s >>> 15), 1 | s);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    }
    function randn() {
      const u1 = Math.max(1e-12, rand());
      const u2 = rand();
      return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
    }
    function randInt(n) {
      return Math.floor(rand() * n);
    }
    return { rand: rand, randn: randn, randInt: randInt };
  }

  /* ---------- 通用数值与格式化辅助 ---------- */
  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function lerp(a, b, t) {
    return a + (b - a) * t;
  }

  function argmax3(q) {
    if (q[0] >= q[1] && q[0] >= q[2]) return 0;
    return q[1] >= q[2] ? 1 : 2;
  }

  function max3(q) {
    const m = q[0] >= q[1] ? q[0] : q[1];
    return m >= q[2] ? m : q[2];
  }

  function fmtSigned(v, digits) {
    const d = digits === undefined ? 2 : digits;
    if (!Number.isFinite(v)) return "0.00";
    const clean = Math.abs(v) < 0.5 * Math.pow(10, -d) ? 0 : v;
    return (clean >= 0 ? "+" : "\u2212") + Math.abs(clean).toFixed(d);
  }

  function fmtStepTick(step) {
    if (step === 0) return "0";
    if (step >= 1000) {
      const k = step / 1000;
      return Number.isInteger(k) ? k + "k" : k.toFixed(1) + "k";
    }
    return String(Math.round(step));
  }

  function chooseNiceStep(span, targetTicks) {
    if (span <= 0) return 1;
    const raw = span / Math.max(1, targetTicks);
    const pow = Math.pow(10, Math.floor(Math.log10(raw)));
    const frac = raw / pow;
    if (frac <= 1.2) return 1 * pow;
    if (frac <= 2.5) return 2 * pow;
    if (frac <= 5.5) return 5 * pow;
    return 10 * pow;
  }

  function configInfo(replay, target, ddqn) {
    if (replay && target && ddqn) {
      return { label: "完整 DDQN", short: "R+T+D", tone: "teal", colorKey: "brand" };
    }
    if (replay && target && !ddqn) {
      return { label: "标准 DQN", short: "R+T", tone: "gold", colorKey: "gold" };
    }
    if (replay && !target && ddqn) {
      return { label: "无目标网", short: "仅回放", tone: "gold", colorKey: "orange" };
    }
    if (replay && !target && !ddqn) {
      return { label: "无目标·DQN", short: "仅回放", tone: "gold", colorKey: "orange" };
    }
    if (!replay && target && ddqn) {
      return { label: "无回放", short: "T+D", tone: "red", colorKey: "red" };
    }
    if (!replay && target && !ddqn) {
      return { label: "无回放·DQN", short: "仅目标", tone: "red", colorKey: "red" };
    }
    return { label: "无回放·无目标", short: "裸在线", tone: "red", colorKey: "red" };
  }

  function configStrokeColor(info, P) {
    if (info.colorKey === "brand") return P.brand;
    if (info.colorKey === "gold") return P.goldLight;
    if (info.colorKey === "orange") return "#C2410C";
    return P.red;
  }

  function configFormula(target, ddqn) {
    if (!target) return FORMULA_MOVING;
    return ddqn ? FORMULA_DDQN : FORMULA_DQN;
  }

  /* ---------- 状态编码与精确最优值 ---------- */
  function encodeState(px, fx, fy, out) {
    out[0] = (px - 2.5) / 2.5;
    out[1] = (fx - 2.5) / 2.5;
    out[2] = (fx - px) / 5.0;
    out[3] = (MAX_ROW - fy) / 5.0;
    return out;
  }

  function exactStateValue(px, fx, fy) {
    const rem = MAX_ROW - fy;
    if (rem <= 0) return px === fx ? 1.0 : -1.0;
    const disc = Math.pow(GAMMA, rem - 1);
    return Math.abs(fx - px) <= rem ? disc : -disc;
  }

  /* 固定 180 个最优轨迹探针状态（36 组初始位置 x 5 步，精确均值 V* = 0.8523） */
  function buildOptimalProbeSet() {
    const features = new Float64Array(COLS * COLS * MAX_ROW * IN_DIM);
    let idx = 0;
    let sumV = 0;
    const tmp = new Float64Array(IN_DIM);
    for (let px0 = 0; px0 < COLS; px0++) {
      for (let fx = 0; fx < COLS; fx++) {
        let px = px0;
        for (let fy = 0; fy < MAX_ROW; fy++) {
          encodeState(px, fx, fy, tmp);
          const off = idx * IN_DIM;
          features[off] = tmp[0];
          features[off + 1] = tmp[1];
          features[off + 2] = tmp[2];
          features[off + 3] = tmp[3];
          sumV += Math.pow(GAMMA, MAX_ROW - 1 - fy);
          idx++;
          if (px < fx) px++;
          else if (px > fx) px--;
        }
      }
    }
    return {
      count: idx,
      features: features,
      trueMeanV: sumV / idx
    };
  }

  const PROBE_SET = buildOptimalProbeSet();

  /* ---------- 真实 2 层 ReLU MLP（Float64Array + Adam） ---------- */
  function createMLP(rng) {
    const W1 = new Float64Array(HID_DIM * IN_DIM);
    const b1 = new Float64Array(HID_DIM);
    const W2 = new Float64Array(OUT_DIM * HID_DIM);
    const b2 = new Float64Array(OUT_DIM);

    if (rng) {
      const s1 = Math.sqrt(4.0 / (IN_DIM + HID_DIM));
      const s2 = Math.sqrt(2.0 / (HID_DIM + OUT_DIM));
      for (let i = 0; i < W1.length; i++) W1[i] = rng.randn() * s1;
      for (let i = 0; i < W2.length; i++) W2[i] = rng.randn() * s2;
    }

    return {
      W1: W1,
      b1: b1,
      W2: W2,
      b2: b2,
      h: new Float64Array(HID_DIM),
      gW1: new Float64Array(HID_DIM * IN_DIM),
      gb1: new Float64Array(HID_DIM),
      gW2: new Float64Array(OUT_DIM * HID_DIM),
      gb2: new Float64Array(OUT_DIM),
      mW1: new Float64Array(HID_DIM * IN_DIM),
      vW1: new Float64Array(HID_DIM * IN_DIM),
      mb1: new Float64Array(HID_DIM),
      vb1: new Float64Array(HID_DIM),
      mW2: new Float64Array(OUT_DIM * HID_DIM),
      vW2: new Float64Array(OUT_DIM * HID_DIM),
      mb2: new Float64Array(OUT_DIM),
      vb2: new Float64Array(OUT_DIM),
      adamT: 0
    };
  }

  function copyWeights(dst, src) {
    dst.W1.set(src.W1);
    dst.b1.set(src.b1);
    dst.W2.set(src.W2);
    dst.b2.set(src.b2);
  }

  function forwardMLP(net, x, xOffset, outQ) {
    const W1 = net.W1;
    const b1 = net.b1;
    const W2 = net.W2;
    const b2 = net.b2;
    const h = net.h;
    const x0 = x[xOffset];
    const x1 = x[xOffset + 1];
    const x2 = x[xOffset + 2];
    const x3 = x[xOffset + 3];

    for (let j = 0; j < HID_DIM; j++) {
      const off = j * IN_DIM;
      const z = b1[j] + W1[off] * x0 + W1[off + 1] * x1 + W1[off + 2] * x2 + W1[off + 3] * x3;
      h[j] = z > 0.0 ? z : 0.0;
    }

    for (let k = 0; k < OUT_DIM; k++) {
      let z = b2[k];
      const off = k * HID_DIM;
      for (let j = 0; j < HID_DIM; j++) {
        z += W2[off + j] * h[j];
      }
      outQ[k] = Number.isFinite(z) ? z : 0.0;
    }
    return outQ;
  }

  function zeroGradMLP(net) {
    net.gW1.fill(0.0);
    net.gb1.fill(0.0);
    net.gW2.fill(0.0);
    net.gb2.fill(0.0);
  }

  function accumBackwardMLP(net, x, xOffset, action, dLdq) {
    if (!Number.isFinite(dLdq)) return;
    const h = net.h;
    const W2 = net.W2;
    const gW1 = net.gW1;
    const gb1 = net.gb1;
    const gW2 = net.gW2;
    const gb2 = net.gb2;
    const x0 = x[xOffset];
    const x1 = x[xOffset + 1];
    const x2 = x[xOffset + 2];
    const x3 = x[xOffset + 3];

    gb2[action] += dLdq;
    const off2 = action * HID_DIM;
    for (let j = 0; j < HID_DIM; j++) {
      const hj = h[j];
      if (hj > 0.0) {
        gW2[off2 + j] += dLdq * hj;
        const dz = dLdq * W2[off2 + j];
        gb1[j] += dz;
        const off1 = j * IN_DIM;
        gW1[off1] += dz * x0;
        gW1[off1 + 1] += dz * x1;
        gW1[off1 + 2] += dz * x2;
        gW1[off1 + 3] += dz * x3;
      }
    }
  }

  function updateAdamArray(param, grad, m, v, stepSize, scale) {
    const oneMinusB1 = 1.0 - ADAM_B1;
    const oneMinusB2 = 1.0 - ADAM_B2;
    for (let i = 0; i < param.length; i++) {
      let gi = grad[i] * scale;
      if (!Number.isFinite(gi)) continue;
      if (gi > GRAD_CLIP) gi = GRAD_CLIP;
      else if (gi < -GRAD_CLIP) gi = -GRAD_CLIP;
      const mi = ADAM_B1 * m[i] + oneMinusB1 * gi;
      const vi = ADAM_B2 * v[i] + oneMinusB2 * gi * gi;
      m[i] = mi;
      v[i] = vi;
      const next = param[i] - (stepSize * mi) / (Math.sqrt(vi) + ADAM_EPS);
      if (Number.isFinite(next)) {
        param[i] = next > 50.0 ? 50.0 : next < -50.0 ? -50.0 : next;
      }
    }
  }

  function stepAdamMLP(net, lr, scale) {
    net.adamT++;
    const bc1 = 1.0 - Math.pow(ADAM_B1, net.adamT);
    const bc2 = 1.0 - Math.pow(ADAM_B2, net.adamT);
    const stepSize = (lr * Math.sqrt(bc2)) / bc1;
    updateAdamArray(net.W1, net.gW1, net.mW1, net.vW1, stepSize, scale);
    updateAdamArray(net.b1, net.gb1, net.mb1, net.vb1, stepSize, scale);
    updateAdamArray(net.W2, net.gW2, net.mW2, net.vW2, stepSize, scale);
    updateAdamArray(net.b2, net.gb2, net.mb2, net.vb2, stepSize, scale);
  }

  /* ---------- 真实 6x6 接球环境 ---------- */
  function createCatcherEnv() {
    return {
      px: 2,
      fx: 0,
      fy: 0,
      episode: 1,
      queuedFx: -1
    };
  }

  function resetCatcher(env, rng, keepPaddle) {
    if (!keepPaddle) env.px = 2;
    if (env.queuedFx >= 0 && env.queuedFx < COLS) {
      env.fx = env.queuedFx;
      env.queuedFx = -1;
    } else {
      env.fx = rng.randInt(COLS);
    }
    env.fy = 0;
  }

  function stepCatcher(env, action) {
    const nextPx = clamp(env.px + ACTION_DELTAS[action], 0, COLS - 1);
    const nextFy = env.fy + 1;
    const done = nextFy >= MAX_ROW;
    const caught = done && nextPx === env.fx;
    const reward = done ? (caught ? 1.0 : -1.0) : 0.0;
    env.px = nextPx;
    env.fy = nextFy;
    return {
      px: nextPx,
      fx: env.fx,
      fy: nextFy,
      reward: reward,
      done: done,
      caught: caught
    };
  }

  /* ---------- 经验回放环形缓冲区（平铺 TypedArray 零 GC） ---------- */
  function createReplayBuffer(capacity) {
    return {
      cap: capacity,
      s: new Float64Array(capacity * IN_DIM),
      sn: new Float64Array(capacity * IN_DIM),
      a: new Uint8Array(capacity),
      r: new Float64Array(capacity),
      done: new Uint8Array(capacity),
      seq: new Uint32Array(capacity),
      flash: new Float32Array(capacity),
      head: 0,
      size: 0,
      totalAdded: 0
    };
  }

  function clearReplayBuffer(buf) {
    buf.head = 0;
    buf.size = 0;
    buf.totalAdded = 0;
    buf.flash.fill(0);
    buf.seq.fill(0);
  }

  function pushTransition(buf, sVec, action, reward, snVec, done) {
    const idx = buf.head;
    const off = idx * IN_DIM;
    buf.s[off] = sVec[0];
    buf.s[off + 1] = sVec[1];
    buf.s[off + 2] = sVec[2];
    buf.s[off + 3] = sVec[3];
    buf.sn[off] = snVec[0];
    buf.sn[off + 1] = snVec[1];
    buf.sn[off + 2] = snVec[2];
    buf.sn[off + 3] = snVec[3];
    buf.a[idx] = action;
    buf.r[idx] = reward;
    buf.done[idx] = done ? 1 : 0;
    buf.totalAdded++;
    buf.seq[idx] = buf.totalAdded;
    buf.flash[idx] = 0;
    buf.head = (idx + 1) % buf.cap;
    if (buf.size < buf.cap) buf.size++;
    return idx;
  }

  /* ---------- 圆角矩形路径辅助 ---------- */
  function roundRectPath(ctx, x, y, w, h, r) {
    const rr = Math.min(r, w * 0.5, h * 0.5);
    ctx.beginPath();
    ctx.moveTo(x + rr, y);
    ctx.lineTo(x + w - rr, y);
    ctx.quadraticCurveTo(x + w, y, x + w, y + rr);
    ctx.lineTo(x + w, y + h - rr);
    ctx.quadraticCurveTo(x + w, y + h, x + w - rr, y + h);
    ctx.lineTo(x + rr, y + h);
    ctx.quadraticCurveTo(x, y + h, x, y + h - rr);
    ctx.lineTo(x, y + rr);
    ctx.quadraticCurveTo(x, y, x + rr, y);
    ctx.closePath();
  }

  /* ---------- 实验规范与控制器 ---------- */
  const SPEC = {
    id: "ch10-mini-dqn",
    chapter: 10,
    title: "浏览器真·反向传播 Mini-DQN 实训（接球环境）",
    subtitle:
      "在真实 60 FPS 接球小游戏中实时训练 2 层神经网络：亲手关闭经验回放或目标网络观察真实 Q 值发散，开启 Double DQN 抑制高估偏差",
    tag: "深度价值 · 真反传 DQN",
    formula: FORMULA_DDQN,
    controls: [
      { id: "replay", type: "toggle", label: "经验回放", default: true },
      { id: "target", type: "toggle", label: "目标网络冻结", default: true },
      { id: "ddqn", type: "toggle", label: "Double DQN", default: true },
      {
        id: "speed",
        type: "select",
        label: "训练倍速",
        options: [
          { value: 1, label: "1× 观察" },
          { value: 12, label: "12× 加速" },
          { value: 60, label: "60× 快训" }
        ],
        default: 12
      },
      {
        id: "lr",
        type: "slider",
        label: "学习率 $\\alpha$",
        min: 0.002,
        max: 0.04,
        step: 0.002,
        default: 0.012,
        format: v => v.toFixed(3)
      },
      { id: "reset", type: "button", label: "重置网络", tone: "primary" }
    ],

    mount: function (host) {
      const h = host || {};
      const P = Object.assign({}, DEFAULT_PALETTE, h.P || {});
      const store = h.store;

      let useReplay = store ? Boolean(store.get("replay")) : true;
      let useTarget = store ? Boolean(store.get("target")) : true;
      let useDDQN = store ? Boolean(store.get("ddqn")) : true;
      let speed = store ? Number(store.get("speed")) || 12 : 12;
      let lr = store ? Number(store.get("lr")) || 0.012 : 0.012;

      let baseSeed = INIT_SEED;
      let rng = createRng(baseSeed);
      const env = createCatcherEnv();
      const buf = createReplayBuffer(REPLAY_CAP);
      let onlineNet = createMLP(rng);
      let targetNet = createMLP(null);
      copyWeights(targetNet, onlineNet);

      /* 复用的前向计算临时缓冲 */
      const tmpS = new Float64Array(IN_DIM);
      const tmpSn = new Float64Array(IN_DIM);
      const tmpQ1 = new Float64Array(OUT_DIM);
      const tmpQ2 = new Float64Array(OUT_DIM);
      const curQ = new Float64Array(OUT_DIM);

      /* 训练统计状态 */
      let totalSteps = 0;
      let updateCount = 0;
      let syncCount = 0;
      let episodeCount = 0;
      let curEps = EPS_START;
      let curMeanMaxQ = 0;
      let curCatchRate = 0;
      let lastAction = 1;
      let lastGreedyAction = 1;
      let lastWasExplore = false;

      const catchRing = new Uint8Array(CATCH_WINDOW);
      let catchRingHead = 0;
      let catchRingLen = 0;
      let catchRingSum = 0;

      /* 采样可视化状态 */
      const lastBatchSet = new Uint8Array(REPLAY_CAP);
      const lastBatchIdx = new Int32Array(BATCH_SIZE);
      let lastBatchCount = 0;
      let lastBatchInWindow = 0;
      let lastBatchOlder = 0;
      let lastUpdateModeReplay = true;

      /* 历史轨迹与上轮残影（用于 A/B 对比） */
      let sampleStride = INIT_SAMPLE_STRIDE;
      let hist = [];
      let ghost = null;

      /* 动画与交互状态 */
      let stepAccum = 0;
      let visPx = 2.0;
      let prevPx = 2.0;
      let prevFy = 0.0;
      let visQ = [0, 0, 0];
      let qScaleSmooth = 1.15;
      let qChartMinSmooth = -0.75;
      let qChartMaxSmooth = 1.3;
      let syncPulse = 0;
      let paddleFlash = 0;
      let paddleFlashType = 0;
      let applePop = 1.0;
      let effects = [];
      let hoverCol = -1;
      let hoverSlot = -1;
      let animClock = 0;
      let metricDirty = true;
      let metricTimer = 0;
      let viewW = h.width || 1100;
      let viewH = h.height || 640;

      function setCursor(name) {
        if (h.canvas && h.canvas.style) {
          h.canvas.style.cursor = name || "";
        }
      }

      function computeProbeMeanMaxQ() {
        const feats = PROBE_SET.features;
        const n = PROBE_SET.count;
        let sum = 0;
        for (let i = 0; i < n; i++) {
          forwardMLP(onlineNet, feats, i * IN_DIM, tmpQ1);
          sum += max3(tmpQ1);
        }
        return sum / n;
      }

      function computeCurQ() {
        encodeState(env.px, env.fx, env.fy, tmpS);
        forwardMLP(onlineNet, tmpS, 0, curQ);
        lastGreedyAction = argmax3(curQ);
      }

      function recordHistoryPoint() {
        hist.push({
          step: totalSteps,
          catchRate: catchRingLen > 0 ? catchRingSum / catchRingLen : null,
          meanMaxQ: curMeanMaxQ
        });
        if (hist.length > MAX_HIST_POINTS) {
          const next = [];
          for (let i = 0; i < hist.length; i += 2) {
            next.push(hist[i]);
          }
          if (next[next.length - 1] !== hist[hist.length - 1]) {
            next.push(hist[hist.length - 1]);
          }
          hist = next;
          sampleStride *= 2;
        }
      }

      function saveGhostIfUseful() {
        if (hist.length < 2 || totalSteps < 40) return;
        const info = configInfo(useReplay, useTarget, useDDQN);
        ghost = {
          short: info.short,
          label: info.label,
          maxStep: totalSteps,
          points: hist.map(function (pt) {
            return {
              step: pt.step,
              catchRate: pt.catchRate,
              meanMaxQ: pt.meanMaxQ
            };
          })
        };
      }

      function computeBatchWindowStats() {
        const visCount = Math.min(buf.size, STRIP_LEN);
        const minSeq = buf.totalAdded - visCount + 1;
        let inWin = 0;
        for (let i = 0; i < lastBatchCount; i++) {
          const idx = lastBatchIdx[i];
          if (buf.seq[idx] >= minSeq) inWin++;
        }
        lastBatchInWindow = inWin;
        lastBatchOlder = lastBatchCount - inWin;
      }

      function computeTdTarget(itemIdx) {
        const reward = buf.r[itemIdx];
        if (buf.done[itemIdx]) return reward;
        const off = itemIdx * IN_DIM;
        const evalNet = useTarget ? targetNet : onlineNet;
        if (useDDQN) {
          forwardMLP(onlineNet, buf.sn, off, tmpQ1);
          const bestA = argmax3(tmpQ1);
          forwardMLP(evalNet, buf.sn, off, tmpQ2);
          return reward + GAMMA * tmpQ2[bestA];
        }
        forwardMLP(evalNet, buf.sn, off, tmpQ2);
        return reward + GAMMA * max3(tmpQ2);
      }

      function afterWeightUpdate(isWarm) {
        updateCount++;
        if (useTarget) {
          if (updateCount % TARGET_SYNC_C === 0) {
            copyWeights(targetNet, onlineNet);
            syncCount++;
            if (!isWarm) syncPulse = 1.0;
          }
        } else {
          copyWeights(targetNet, onlineNet);
        }
      }

      function trainOneStep(latestIdx, isWarm) {
        if (useReplay) {
          if (buf.size < BATCH_SIZE) {
            lastBatchCount = 0;
            lastBatchInWindow = 0;
            lastBatchOlder = 0;
            lastUpdateModeReplay = true;
            return;
          }
          lastBatchSet.fill(0);
          zeroGradMLP(onlineNet);
          for (let b = 0; b < BATCH_SIZE; b++) {
            const idx = rng.randInt(buf.size);
            lastBatchIdx[b] = idx;
            lastBatchSet[idx] = 1;
            buf.flash[idx] = 1.0;
            const y = computeTdTarget(idx);
            const off = idx * IN_DIM;
            forwardMLP(onlineNet, buf.s, off, tmpQ1);
            const err = tmpQ1[buf.a[idx]] - y;
            accumBackwardMLP(onlineNet, buf.s, off, buf.a[idx], err);
          }
          lastBatchCount = BATCH_SIZE;
          lastUpdateModeReplay = true;
          computeBatchWindowStats();
          stepAdamMLP(onlineNet, lr, 1.0 / BATCH_SIZE);
          afterWeightUpdate(isWarm);
        } else {
          /* 关闭经验回放：仅在最新一条相关转移上连续更新 */
          lastBatchSet.fill(0);
          lastBatchSet[latestIdx] = 1;
          lastBatchIdx[0] = latestIdx;
          lastBatchCount = 1;
          lastBatchInWindow = 1;
          lastBatchOlder = 0;
          lastUpdateModeReplay = false;
          buf.flash.fill(0);
          buf.flash[latestIdx] = 1.0;

          const off = latestIdx * IN_DIM;
          for (let rep = 0; rep < ONLINE_REPEATS; rep++) {
            const y = computeTdTarget(latestIdx);
            zeroGradMLP(onlineNet);
            forwardMLP(onlineNet, buf.s, off, tmpQ1);
            const err = tmpQ1[buf.a[latestIdx]] - y;
            accumBackwardMLP(onlineNet, buf.s, off, buf.a[latestIdx], err);
            stepAdamMLP(onlineNet, lr, 1.0);
            afterWeightUpdate(isWarm);
          }
        }
      }

      function spawnEpisodeEffect(fx, px, caught) {
        effects.push({
          fx: fx,
          px: px,
          caught: caught,
          age: 0,
          duration: 0.46,
          startAngle: (totalSteps * 1.17) % (Math.PI * 2)
        });
        if (effects.length > 6) effects.shift();
        paddleFlash = 1.0;
        paddleFlashType = caught ? 1 : -1;
        applePop = 0.0;
      }

      function stepSimulation(isWarm) {
        curEps = Math.max(
          EPS_END,
          EPS_START - ((EPS_START - EPS_END) * totalSteps) / EPS_DECAY_STEPS
        );

        const oldPx = env.px;
        const oldFx = env.fx;
        const oldFy = env.fy;
        encodeState(oldPx, oldFx, oldFy, tmpS);

        forwardMLP(onlineNet, tmpS, 0, tmpQ1);
        const greedyA = argmax3(tmpQ1);
        let action;
        let explored = false;
        if (rng.rand() < curEps) {
          action = rng.randInt(OUT_DIM);
          explored = true;
        } else {
          action = greedyA;
        }

        const res = stepCatcher(env, action);
        encodeState(res.px, res.fx, res.fy, tmpSn);
        const latestIdx = pushTransition(buf, tmpS, action, res.reward, tmpSn, res.done);

        totalSteps++;
        lastAction = action;
        lastWasExplore = explored;
        prevPx = oldPx;

        if (res.done) {
          episodeCount++;
          env.episode = episodeCount + 1;
          const val = res.caught ? 1 : 0;
          if (catchRingLen < CATCH_WINDOW) {
            catchRing[catchRingHead] = val;
            catchRingSum += val;
            catchRingLen++;
            catchRingHead = (catchRingHead + 1) % CATCH_WINDOW;
          } else {
            catchRingSum -= catchRing[catchRingHead];
            catchRing[catchRingHead] = val;
            catchRingSum += val;
            catchRingHead = (catchRingHead + 1) % CATCH_WINDOW;
          }
          curCatchRate = catchRingLen > 0 ? catchRingSum / catchRingLen : 0;
          if (!isWarm) spawnEpisodeEffect(oldFx, res.px, res.caught);
          resetCatcher(env, rng, true);
          prevFy = 0.0;
        } else {
          prevFy = oldFy;
        }

        trainOneStep(latestIdx, isWarm);

        if (totalSteps % sampleStride === 0) {
          curMeanMaxQ = computeProbeMeanMaxQ();
          recordHistoryPoint();
        }
      }

      function syncFormulaAndHint() {
        if (typeof h.setFormula === "function") {
          h.setFormula(configFormula(useTarget, useDDQN));
        }
        if (typeof h.setHint === "function") {
          h.setHint("点击棋盘列指定下次掉落；切换开关保留上轮虚线对比。");
        }
      }

      function syncMetrics() {
        if (typeof h.setMetrics !== "function") return;
        const info = configInfo(useReplay, useTarget, useDDQN);

        let catchStr = "\u2014";
        let catchTone = "muted";
        if (catchRingLen > 0) {
          const pct = curCatchRate * 100;
          catchStr = pct.toFixed(0) + "%";
          if (curCatchRate >= 0.90) catchTone = "teal";
          else if (curCatchRate >= 0.72) catchTone = "green";
          else if (episodeCount >= 30 && curCatchRate < 0.45) catchTone = "red";
          else catchTone = "gold";
        }

        const qDiff = curMeanMaxQ - PROBE_SET.trueMeanV;
        let qTone = "brand";
        if (curMeanMaxQ > 0.98 || curMeanMaxQ < -0.25) qTone = "red";
        else if (curMeanMaxQ > 0.89) qTone = "gold";
        else if (Math.abs(qDiff) <= 0.08 && totalSteps >= 400) qTone = "teal";

        const epsTone = curEps <= EPS_END + 0.01 ? "muted" : "gold";

        h.setMetrics([
          { label: "已训步数", value: String(totalSteps), tone: "brand" },
          { label: "近50局接球率", value: catchStr, tone: catchTone },
          { label: "平均 max Q", value: fmtSigned(curMeanMaxQ, 2), tone: qTone },
          { label: "探索率 \u03b5", value: curEps.toFixed(2), tone: epsTone },
          { label: "配置", value: info.label, tone: info.tone }
        ]);
        metricDirty = false;
      }

      function resetRun(advanceSeed, warmSteps) {
        if (advanceSeed) {
          baseSeed = (baseSeed + 101) >>> 0;
        }
        rng = createRng(baseSeed);
        onlineNet = createMLP(rng);
        targetNet = createMLP(null);
        copyWeights(targetNet, onlineNet);
        clearReplayBuffer(buf);

        env.episode = 1;
        env.queuedFx = -1;
        resetCatcher(env, rng, false);

        totalSteps = 0;
        updateCount = 0;
        syncCount = 0;
        episodeCount = 0;
        curEps = EPS_START;
        curCatchRate = 0;
        catchRing.fill(0);
        catchRingHead = 0;
        catchRingLen = 0;
        catchRingSum = 0;

        lastBatchSet.fill(0);
        lastBatchCount = 0;
        lastBatchInWindow = 0;
        lastBatchOlder = 0;
        lastUpdateModeReplay = useReplay;
        lastAction = 1;
        lastGreedyAction = 1;
        lastWasExplore = false;

        sampleStride = INIT_SAMPLE_STRIDE;
        hist = [];
        stepAccum = 0;
        effects = [];
        syncPulse = 0;
        paddleFlash = 0;
        paddleFlashType = 0;
        applePop = 1.0;

        curMeanMaxQ = computeProbeMeanMaxQ();
        recordHistoryPoint();

        for (let i = 0; i < warmSteps; i++) {
          stepSimulation(true);
        }

        curEps = Math.max(
          EPS_END,
          EPS_START - ((EPS_START - EPS_END) * totalSteps) / EPS_DECAY_STEPS
        );
        curMeanMaxQ = computeProbeMeanMaxQ();
        if (hist.length === 0 || hist[hist.length - 1].step !== totalSteps) {
          recordHistoryPoint();
        }
        computeCurQ();
        if (lastBatchCount > 0) computeBatchWindowStats();

        visPx = env.px;
        prevPx = env.px;
        prevFy = env.fy;
        visQ[0] = curQ[0];
        visQ[1] = curQ[1];
        visQ[2] = curQ[2];
        qScaleSmooth = Math.max(1.15, Math.abs(curQ[0]), Math.abs(curQ[1]), Math.abs(curQ[2]));
        qChartMinSmooth = -0.75;
        qChartMaxSmooth = 1.3;

        syncFormulaAndHint();
        syncMetrics();
      }

      /* ---------- 响应控件与事件 ---------- */
      function onParam(key, val) {
        if (key === "speed") {
          speed = Number(val) || 12;
          return;
        }
        if (key === "lr") {
          lr = clamp(Number(val) || 0.012, 0.001, 0.1);
          return;
        }
        if (key === "replay") {
          const next = Boolean(val);
          if (next === useReplay) return;
          saveGhostIfUseful();
          useReplay = next;
          resetRun(false, 0);
          return;
        }
        if (key === "target") {
          const next = Boolean(val);
          if (next === useTarget) return;
          saveGhostIfUseful();
          useTarget = next;
          resetRun(false, 0);
          return;
        }
        if (key === "ddqn") {
          const next = Boolean(val);
          if (next === useDDQN) return;
          saveGhostIfUseful();
          useDDQN = next;
          resetRun(false, 0);
        }
      }

      function onAction(id) {
        if (id === "reset") {
          saveGhostIfUseful();
          resetRun(true, 0);
        }
      }

      /* ---------- 布局计算（严格避让右上 .rll-metrics 与左下 .rll-formula） ---------- */
      function computeLayout(w, hgt) {
        const stacked = w < 780;
        const padX = stacked ? 16 : 24;
        const metricsH = w < 900 ? 108 : 66;
        const formulaH = 72;

        let leftRect;
        let rightRect;
        let splitX = null;

        if (!stacked) {
          const gap = 28;
          const leftW = Math.round(clamp(w * 0.39, 300, 490));
          const rightX = padX + leftW + gap;
          const rightW = Math.max(300, w - rightX - padX);
          const leftTop = w < 940 ? metricsH : 22;
          const rightBottom = w < 1180 ? formulaH : 20;

          leftRect = {
            x: padX,
            y: leftTop,
            w: leftW,
            h: Math.max(240, hgt - leftTop - formulaH)
          };
          rightRect = {
            x: rightX,
            y: metricsH,
            w: rightW,
            h: Math.max(240, hgt - metricsH - rightBottom)
          };
          splitX = padX + leftW + gap * 0.5;
        } else {
          const availH = Math.max(380, hgt - metricsH - formulaH);
          const topH = Math.round(availH * 0.48);
          leftRect = { x: padX, y: metricsH, w: w - padX * 2, h: topH - 8 };
          rightRect = { x: padX, y: metricsH + topH + 8, w: w - padX * 2, h: availH - topH - 8 };
        }

        /* 左侧 6x6 棋盘 + 底部 3 根 Q 值柱 */
        const headH = 26;
        const qBandH = clamp(leftRect.h * 0.25, 86, 126);
        const colIdxH = 18;
        const maxBoardW = leftRect.w - 8;
        const maxBoardH = Math.max(120, leftRect.h - headH - qBandH - colIdxH - 12);
        const boardSize = Math.floor(Math.min(maxBoardW, maxBoardH) / COLS) * COLS;
        const cell = boardSize / COLS;
        const boardX = Math.round(leftRect.x + (leftRect.w - boardSize) * 0.5);
        const totalLeftContentH = headH + boardSize + colIdxH + 10 + qBandH;
        const leftStartY = Math.round(leftRect.y + Math.max(0, (leftRect.h - totalLeftContentH) * 0.45));
        const boardY = leftStartY + headH;
        const qBandY = boardY + boardSize + colIdxH + 10;

        /* 右侧 3 行开放诊断区 */
        const rGap = rightRect.h < 420 ? 10 : 14;
        const r3H = clamp(Math.round((rightRect.h - rGap * 2) * 0.25), 102, 136);
        const r12Avail = Math.max(160, rightRect.h - rGap * 2 - r3H);
        const r1H = Math.round(r12Avail * 0.49);
        const r2H = r12Avail - r1H;

        const row1 = { x: rightRect.x, y: rightRect.y, w: rightRect.w, h: r1H };
        const row2 = { x: rightRect.x, y: row1.y + r1H + rGap, w: rightRect.w, h: r2H };
        const row3 = { x: rightRect.x, y: row2.y + r2H + rGap, w: rightRect.w, h: r3H };

        const axisLeft = 40;
        const axisRight = 12;
        const chartHead = 24;
        const chartFoot = 20;

        const plot1 = {
          x: row1.x + axisLeft,
          y: row1.y + chartHead,
          w: Math.max(120, row1.w - axisLeft - axisRight),
          h: Math.max(54, row1.h - chartHead - chartFoot)
        };
        const plot2 = {
          x: row2.x + axisLeft,
          y: row2.y + chartHead,
          w: Math.max(120, row2.w - axisLeft - axisRight),
          h: Math.max(54, row2.h - chartHead - chartFoot)
        };

        const stripX = row3.x;
        const stripW = row3.w;
        const stripY = row3.y + (row3.h < 114 ? 26 : 30);
        const stripH = clamp(Math.round((row3.h - 68) * 0.56), 15, 26);
        const syncY = row3.y + row3.h - 11;

        return {
          stacked: stacked,
          splitX: splitX,
          leftRect: leftRect,
          rightRect: rightRect,
          leftStartY: leftStartY,
          board: { x: boardX, y: boardY, size: boardSize, cell: cell },
          qBand: { x: boardX, y: qBandY, w: boardSize, h: qBandH },
          row1: row1,
          row2: row2,
          row3: row3,
          rGap: rGap,
          plot1: plot1,
          plot2: plot2,
          strip: { x: stripX, y: stripY, w: stripW, h: stripH },
          syncY: syncY
        };
      }

      /* ---------- 仿真与动画步进 ---------- */
      function update(rawDt) {
        const dt = clamp(rawDt || 0, 0, 0.05);
        animClock += dt;

        const rate = BASE_STEPS_PER_SEC * speed;
        stepAccum += dt * rate;
        let stepped = 0;
        const maxPerFrame = 18;
        while (stepAccum >= 1.0 && stepped < maxPerFrame) {
          stepAccum -= 1.0;
          stepSimulation(false);
          stepped++;
        }
        if (stepAccum > 1.0) stepAccum = stepAccum % 1.0;

        if (stepped > 0) {
          computeCurQ();
          if (totalSteps % sampleStride !== 0 && speed <= 12) {
            /* 在低倍速下每局结束保持最新探针估值实时更新 */
            if (env.fy === 0) curMeanMaxQ = computeProbeMeanMaxQ();
          }
          metricDirty = true;
        }

        /* 衰减回放条金色闪烁 */
        const flashDecay = dt * 3.8;
        for (let i = 0; i < buf.size; i++) {
          if (buf.flash[i] > 0) {
            const nf = buf.flash[i] - flashDecay;
            buf.flash[i] = nf > 0 ? nf : 0;
          }
        }
        if (lastBatchCount > 0) {
          if (useReplay) {
            for (let b = 0; b < lastBatchCount; b++) {
              const idx = lastBatchIdx[b];
              if (buf.flash[idx] < 0.72) buf.flash[idx] = 0.72;
            }
          } else {
            buf.flash[lastBatchIdx[0]] = 1.0;
          }
        }

        /* 平滑档板、Q 柱与特效 */
        const pLerp = 1.0 - Math.exp(-(speed <= 1 ? 20 : speed <= 12 ? 30 : 44) * dt);
        visPx += (env.px - visPx) * pLerp;
        if (Math.abs(env.px - visPx) < 0.002) visPx = env.px;

        const qLerp = 1.0 - Math.exp(-22 * dt);
        let maxAbsVisQ = 1.1;
        for (let k = 0; k < OUT_DIM; k++) {
          visQ[k] += (curQ[k] - visQ[k]) * qLerp;
          const av = Math.abs(visQ[k]);
          if (av > maxAbsVisQ) maxAbsVisQ = av;
        }
        const targetQScale = Math.max(1.15, Math.ceil((maxAbsVisQ + 0.12) * 5) / 5);
        qScaleSmooth += (targetQScale - qScaleSmooth) * (1.0 - Math.exp(-6 * dt));

        if (syncPulse > 0) syncPulse = Math.max(0, syncPulse - dt * 2.2);
        if (paddleFlash > 0) paddleFlash = Math.max(0, paddleFlash - dt * 2.8);
        if (applePop < 1.0) applePop = Math.min(1.0, applePop + dt * 11.0);

        for (let i = effects.length - 1; i >= 0; i--) {
          effects[i].age += dt;
          if (effects[i].age >= effects[i].duration) {
            effects.splice(i, 1);
          }
        }

        metricTimer += dt;
        if (metricDirty && metricTimer >= 0.08) {
          metricTimer = 0;
          syncMetrics();
        }
      }

      /* ---------- 绘制：左侧 6x6 接球棋盘与 Q 值柱 ---------- */
      function drawApple(ctx, cx, cy, radius, alpha) {
        if (alpha <= 0.01 || radius <= 1) return;
        ctx.save();
        ctx.globalAlpha = alpha;

        /* 柔和暖红光晕 */
        const glow = ctx.createRadialGradient(cx, cy, radius * 0.25, cx, cy, radius * 1.65);
        glow.addColorStop(0, "rgba(239, 68, 68, 0.28)");
        glow.addColorStop(1, "rgba(239, 68, 68, 0)");
        ctx.fillStyle = glow;
        ctx.beginPath();
        ctx.arc(cx, cy, radius * 1.65, 0, Math.PI * 2);
        ctx.fill();

        /* 立体果身 */
        const grad = ctx.createRadialGradient(
          cx - radius * 0.34,
          cy - radius * 0.36,
          radius * 0.14,
          cx,
          cy,
          radius
        );
        grad.addColorStop(0, "#FCA5A5");
        grad.addColorStop(0.32, "#EF4444");
        grad.addColorStop(1, "#991B1B");
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(cx, cy, radius, 0, Math.PI * 2);
        ctx.fill();

        /* 高光点 */
        ctx.fillStyle = "rgba(255, 255, 255, 0.55)";
        ctx.beginPath();
        ctx.ellipse(
          cx - radius * 0.34,
          cy - radius * 0.34,
          radius * 0.22,
          radius * 0.13,
          -Math.PI / 5,
          0,
          Math.PI * 2
        );
        ctx.fill();

        /* 果柄与嫩叶 */
        ctx.strokeStyle = "#78350F";
        ctx.lineWidth = Math.max(1.4, radius * 0.12);
        ctx.lineCap = "round";
        ctx.beginPath();
        ctx.moveTo(cx, cy - radius * 0.84);
        ctx.quadraticCurveTo(cx + radius * 0.08, cy - radius * 1.24, cx + radius * 0.22, cy - radius * 1.32);
        ctx.stroke();

        ctx.fillStyle = "#16A34A";
        ctx.beginPath();
        ctx.ellipse(
          cx + radius * 0.34,
          cy - radius * 1.06,
          radius * 0.32,
          radius * 0.15,
          -0.42,
          0,
          Math.PI * 2
        );
        ctx.fill();

        ctx.restore();
      }

      function drawArenaAndQ(ctx, g) {
        const b = g.board;
        const cell = b.cell;
        const headY = g.leftStartY + 15;

        /* 顶部标题行 */
        ctx.save();
        ctx.font = "700 13px " + FONT_SANS;
        ctx.fillStyle = P.navy;
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText("6\u00d76 接球环境", b.x, headY);

        /* 探索 / 贪心指示 */
        const modeText = lastWasExplore ? "随机探索" : "贪心决策";
        const modeColor = lastWasExplore ? P.gold : P.teal;
        ctx.font = "600 11px " + FONT_SANS;
        const modeW = ctx.measureText(modeText).width;
        const metaText = "第 " + (episodeCount + 1) + " 局 · ";
        ctx.fillStyle = modeColor;
        ctx.textAlign = "right";
        ctx.fillText(modeText, b.x + b.size, headY);

        ctx.beginPath();
        ctx.arc(b.x + b.size - modeW - 8, headY, 3.2, 0, Math.PI * 2);
        ctx.fill();

        ctx.fillStyle = P.subtle;
        ctx.fillText(metaText, b.x + b.size - modeW - 15, headY);
        ctx.restore();

        /* 棋盘基底 */
        ctx.save();
        roundRectPath(ctx, b.x, b.y, b.size, b.size, 10);
        ctx.fillStyle = P.white;
        ctx.fill();
        ctx.clip();

        /* 苹果所在列淡色引导带 */
        ctx.fillStyle = "rgba(239, 68, 68, 0.045)";
        ctx.fillRect(b.x + env.fx * cell, b.y, cell, b.size);

        /* 底部档板轨道微底色 */
        ctx.fillStyle = "rgba(30, 64, 175, 0.04)";
        ctx.fillRect(b.x, b.y + MAX_ROW * cell, b.size, cell);

        /* 悬停列提示 */
        if (hoverCol >= 0 && hoverCol < COLS) {
          ctx.fillStyle = "rgba(59, 130, 246, 0.075)";
          ctx.fillRect(b.x + hoverCol * cell, b.y, cell, b.size);
        }

        /* 细网格线 */
        ctx.strokeStyle = "#E8EEF5";
        ctx.lineWidth = 1;
        for (let i = 1; i < COLS; i++) {
          const gx = Math.round(b.x + i * cell) + 0.5;
          ctx.beginPath();
          ctx.moveTo(gx, b.y);
          ctx.lineTo(gx, b.y + b.size);
          ctx.stroke();
        }
        for (let j = 1; j < ROWS; j++) {
          const gy = Math.round(b.y + j * cell) + 0.5;
          ctx.strokeStyle = j === MAX_ROW ? "#CBD5E1" : "#E8EEF5";
          ctx.beginPath();
          ctx.moveTo(b.x, gy);
          ctx.lineTo(b.x + b.size, gy);
          ctx.stroke();
        }

        /* 苹果落点虚线 */
        const subT = speed <= 12 ? clamp(stepAccum, 0, 1) : 1.0;
        const appleRow = prevFy < env.fy ? lerp(prevFy, env.fy, subT) : env.fy;
        const appleCx = b.x + (env.fx + 0.5) * cell;
        const appleCy = b.y + (appleRow + 0.5) * cell;
        const paddleTopY = b.y + MAX_ROW * cell + cell * 0.42;

        ctx.save();
        ctx.setLineDash([4, 4]);
        ctx.strokeStyle = "rgba(220, 38, 38, 0.24)";
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.moveTo(appleCx, appleCy + cell * 0.24);
        ctx.lineTo(appleCx, paddleTopY);
        ctx.stroke();
        ctx.restore();

        /* 淡出下落尾迹 */
        const appleR = cell * 0.29;
        const trailSteps = 4;
        for (let k = 1; k <= trailSteps; k++) {
          const ty = appleRow - k * 0.48;
          if (ty < -0.2) break;
          const frac = 1.0 - k / (trailSteps + 1);
          ctx.fillStyle = "rgba(239, 68, 68, " + (frac * 0.18).toFixed(3) + ")";
          ctx.beginPath();
          ctx.arc(appleCx, b.y + (ty + 0.5) * cell, appleR * (0.35 + frac * 0.48), 0, Math.PI * 2);
          ctx.fill();
        }

        /* 已预约下一落点标记 */
        if (env.queuedFx >= 0 && env.queuedFx < COLS) {
          const qx = b.x + (env.queuedFx + 0.5) * cell;
          const qy = b.y + cell * 0.5;
          ctx.save();
          ctx.setLineDash([3, 3]);
          ctx.strokeStyle = P.brandLight;
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          ctx.arc(qx, qy, appleR * 0.82, 0, Math.PI * 2);
          ctx.stroke();
          ctx.restore();
        }

        /* 贪心动作目标格微提示 */
        const intentCol = clamp(env.px + ACTION_DELTAS[lastGreedyAction], 0, COLS - 1);
        ctx.fillStyle = "rgba(15, 118, 110, 0.09)";
        roundRectPath(
          ctx,
          b.x + intentCol * cell + 5,
          b.y + MAX_ROW * cell + cell * 0.22,
          cell - 10,
          cell * 0.56,
          6
        );
        ctx.fill();

        /* 钢蓝色滑动档板 */
        const padW = cell * 0.80;
        const padH = Math.max(11, cell * 0.27);
        const padCx = b.x + (visPx + 0.5) * cell;
        const padX = padCx - padW * 0.5;
        const padY = b.y + MAX_ROW * cell + (cell - padH) * 0.5 + 1;

        ctx.fillStyle = "rgba(15, 23, 42, 0.14)";
        roundRectPath(ctx, padX + 1, padY + 3, padW, padH, padH * 0.48);
        ctx.fill();

        const pGrad = ctx.createLinearGradient(padX, padY, padX, padY + padH);
        if (paddleFlash > 0.05 && paddleFlashType > 0) {
          pGrad.addColorStop(0, "#2DD4BF");
          pGrad.addColorStop(1, "#0F766E");
        } else if (paddleFlash > 0.05 && paddleFlashType < 0) {
          pGrad.addColorStop(0, "#F87171");
          pGrad.addColorStop(1, "#B91C1C");
        } else {
          pGrad.addColorStop(0, "#3B82F6");
          pGrad.addColorStop(1, "#1E40AF");
        }
        roundRectPath(ctx, padX, padY, padW, padH, padH * 0.48);
        ctx.fillStyle = pGrad;
        ctx.fill();

        /* 档板顶部高光条 */
        ctx.fillStyle = "rgba(255, 255, 255, 0.42)";
        roundRectPath(ctx, padX + padW * 0.14, padY + 2, padW * 0.72, Math.max(2, padH * 0.22), 2);
        ctx.fill();

        /* 苹果本体 */
        const popScale = 0.65 + 0.35 * (1.0 - Math.pow(1.0 - applePop, 3));
        drawApple(ctx, appleCx, appleCy, appleR * popScale, 1.0);

        /* 接住 / 漏接粒子与文字反馈 */
        for (let i = 0; i < effects.length; i++) {
          const ef = effects[i];
          const u = clamp(ef.age / ef.duration, 0, 1);
          const fade = 1.0 - u;
          const ecx = b.x + (ef.fx + 0.5) * cell;
          const ecy = b.y + (MAX_ROW + 0.46) * cell;

          ctx.save();
          if (u < 0.28) {
            const echoAlpha = ((0.28 - u) / 0.28) * 0.72;
            drawApple(ctx, ecx, ecy, appleR * (1.0 - u * 0.9), echoAlpha);
          }
          if (ef.caught) {
            ctx.strokeStyle = "rgba(20, 184, 166, " + (fade * 0.85).toFixed(3) + ")";
            ctx.lineWidth = 2.4 * fade + 0.6;
            ctx.beginPath();
            ctx.arc(ecx, ecy, cell * (0.24 + u * 0.62), 0, Math.PI * 2);
            ctx.stroke();

            const sparks = 7;
            for (let s = 0; s < sparks; s++) {
              const ang = ef.startAngle + (s * Math.PI * 2) / sparks;
              const dist = cell * (0.2 + u * 0.58);
              const sx = ecx + Math.cos(ang) * dist;
              const sy = ecy + Math.sin(ang) * dist - u * 8;
              ctx.fillStyle =
                s % 2 === 0
                  ? "rgba(21, 128, 61, " + fade.toFixed(3) + ")"
                  : "rgba(245, 158, 11, " + fade.toFixed(3) + ")";
              ctx.beginPath();
              ctx.arc(sx, sy, Math.max(1.2, 3.0 * fade), 0, Math.PI * 2);
              ctx.fill();
            }

            ctx.font = "800 15px " + FONT_MONO;
            ctx.fillStyle = "rgba(21, 128, 61, " + fade.toFixed(3) + ")";
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText("+1", ecx, ecy - 10 - u * 24);
          } else {
            ctx.strokeStyle = "rgba(220, 38, 38, " + (fade * 0.78).toFixed(3) + ")";
            ctx.lineWidth = 2.2 * fade + 0.5;
            ctx.beginPath();
            ctx.arc(ecx, ecy, cell * (0.2 + u * 0.52), 0, Math.PI * 2);
            ctx.stroke();

            ctx.font = "800 15px " + FONT_MONO;
            ctx.fillStyle = "rgba(185, 28, 28, " + fade.toFixed(3) + ")";
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText("\u22121", ecx, ecy - 10 - u * 22);
          }
          ctx.restore();
        }

        ctx.restore();

        /* 棋盘细边框 */
        roundRectPath(ctx, b.x, b.y, b.size, b.size, 10);
        ctx.strokeStyle = "#CBD5E1";
        ctx.lineWidth = 1.2;
        ctx.stroke();

        /* 列编号 0..5 */
        ctx.font = "500 10px " + FONT_MONO;
        ctx.textAlign = "center";
        ctx.textBaseline = "top";
        for (let c = 0; c < COLS; c++) {
          ctx.fillStyle = c === env.px ? P.brand : c === env.fx ? P.red : "#94A3B8";
          ctx.fillText(String(c), b.x + (c + 0.5) * cell, b.y + b.size + 4);
        }

        /* 档板正下方 3 根实时 Q 值柱（左 / 停 / 右） */
        const qb = g.qBand;
        const clusterW = Math.min(b.size - 8, Math.max(158, cell * 3.1));
        const anchorCx = clamp(padCx, b.x + clusterW * 0.5 + 2, b.x + b.size - clusterW * 0.5 - 2);
        const clusterX = anchorCx - clusterW * 0.5;

        /* 细连接引导线指向档板 */
        ctx.save();
        ctx.strokeStyle = "rgba(100, 116, 139, 0.35)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(padCx, b.y + b.size + 1);
        ctx.lineTo(anchorCx, qb.y + 4);
        ctx.stroke();

        ctx.font = "600 10.5px " + FONT_SANS;
        ctx.fillStyle = P.subtle;
        ctx.textAlign = "left";
        ctx.textBaseline = "top";
        ctx.fillText("当前 Q(s,a)", b.x, qb.y + 2);

        const curVStar = exactStateValue(env.px, env.fx, env.fy);
        ctx.textAlign = "right";
        ctx.fillStyle = curVStar >= 0 ? P.teal : P.red;
        ctx.fillText("V*(s) " + fmtSigned(curVStar, 2), b.x + b.size, qb.y + 2);

        const barAreaTop = qb.y + 28;
        const barAreaBottom = qb.y + qb.h - 20;
        const barAreaH = Math.max(36, barAreaBottom - barAreaTop);
        const zeroY = barAreaTop + barAreaH * 0.54;
        const upH = zeroY - barAreaTop;
        const downH = barAreaBottom - zeroY;
        const scale = qScaleSmooth;

        /* 零基准线 */
        ctx.strokeStyle = "#CBD5E1";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(clusterX, Math.round(zeroY) + 0.5);
        ctx.lineTo(clusterX + clusterW, Math.round(zeroY) + 0.5);
        ctx.stroke();

        /* 零刻度字 */
        ctx.font = "500 9.5px " + FONT_MONO;
        ctx.fillStyle = "#94A3B8";
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        if (clusterX - b.x >= 18) {
          ctx.fillText("0", clusterX - 5, zeroY);
        }

        /* 当前状态精确 V*(s) 参考虚线 */
        const vRatio = clamp(curVStar / scale, -1, 1);
        const vStarY = zeroY - (vRatio >= 0 ? vRatio * upH : vRatio * downH);
        ctx.save();
        ctx.setLineDash([3, 3]);
        ctx.strokeStyle = curVStar >= 0 ? "rgba(15, 118, 110, 0.45)" : "rgba(185, 28, 28, 0.42)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(clusterX, vStarY);
        ctx.lineTo(clusterX + clusterW, vStarY);
        ctx.stroke();
        ctx.restore();

        const slotW = clusterW / OUT_DIM;
        const barW = Math.min(34, slotW * 0.54);

        for (let a = 0; a < OUT_DIM; a++) {
          const cx = clusterX + (a + 0.5) * slotW;
          const bx = cx - barW * 0.5;
          const qVal = visQ[a];
          const isGreedy = a === lastGreedyAction;
          const ratio = clamp(qVal / scale, -1, 1);
          const bh = Math.abs(ratio) * (ratio >= 0 ? upH : downH);
          const by = ratio >= 0 ? zeroY - bh : zeroY;

          if (isGreedy) {
            ctx.fillStyle = ratio >= 0 ? P.teal : "#0D9488";
          } else {
            ctx.fillStyle = ratio >= 0 ? "#94A3B8" : "#FCA5A5";
          }

          if (bh >= 1.2) {
            roundRectPath(ctx, bx, by, barW, bh, 4);
            ctx.fill();
          } else {
            ctx.fillRect(bx, zeroY - 1, barW, 2);
          }

          /* 精确实时 Q 数值（显示未平滑的真实输出） */
          ctx.font = (isGreedy ? "700" : "600") + " 10.5px " + FONT_MONO;
          ctx.fillStyle = isGreedy ? P.teal : P.slate;
          ctx.textAlign = "center";
          if (ratio >= 0) {
            ctx.textBaseline = "bottom";
            ctx.fillText(fmtSigned(curQ[a], 2), cx, Math.max(barAreaTop - 1, by - 3));
          } else {
            ctx.textBaseline = "top";
            ctx.fillText(fmtSigned(curQ[a], 2), cx, Math.min(barAreaBottom + 1, by + bh + 2));
          }

          /* 动作标签 */
          ctx.font = (isGreedy ? "700" : "600") + " 11px " + FONT_SANS;
          ctx.fillStyle = isGreedy ? P.teal : P.muted;
          ctx.textBaseline = "top";
          ctx.fillText(ACTION_LABELS[a], cx, qb.y + qb.h - 15);

          /* 若本步因探索选中了非贪心动作，加金色圆点标记 */
          if (lastWasExplore && a === lastAction && a !== lastGreedyAction) {
            ctx.fillStyle = P.goldLight;
            ctx.beginPath();
            ctx.arc(cx + 12, qb.y + qb.h - 9, 2.8, 0, Math.PI * 2);
            ctx.fill();
          }
        }
        ctx.restore();
      }

      /* ---------- 绘制：右侧折线图公共轴与曲线 ---------- */
      function computeXMax() {
        const ghostCap = ghost
          ? Math.min(ghost.maxStep, Math.max(DEFAULT_X_MAX, totalSteps * 2))
          : 0;
        const raw = Math.max(DEFAULT_X_MAX, totalSteps, ghostCap);
        const step = chooseNiceStep(raw, 5);
        return Math.ceil(raw / step) * step;
      }

      function drawCatchRateChart(ctx, g, xMax, curColor) {
        const row = g.row1;
        const p = g.plot1;

        ctx.save();
        ctx.font = "700 12.5px " + FONT_SANS;
        ctx.fillStyle = P.navy;
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        const hy = row.y + 10;
        ctx.fillText("接球率（近 50 局滑动平均）", row.x, hy);

        /* 右侧图例 */
        let lx = row.x + row.w;
        ctx.font = "600 10.5px " + FONT_SANS;
        ctx.textAlign = "right";

        if (ghost) {
          const gLabel = "上轮 " + ghost.short;
          const gw = ctx.measureText(gLabel).width;
          ctx.fillStyle = P.subtle;
          ctx.fillText(gLabel, lx, hy);
          ctx.save();
          ctx.setLineDash([4, 3]);
          ctx.strokeStyle = "#94A3B8";
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          ctx.moveTo(lx - gw - 18, hy);
          ctx.lineTo(lx - gw - 5, hy);
          ctx.stroke();
          ctx.restore();
          lx -= gw + 28;
        }

        const cLabel =
          "当前 " + (catchRingLen > 0 ? (curCatchRate * 100).toFixed(0) + "%" : "\u2014");
        const cw = ctx.measureText(cLabel).width;
        ctx.fillStyle = curColor;
        ctx.fillText(cLabel, lx, hy);
        ctx.strokeStyle = curColor;
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        ctx.moveTo(lx - cw - 18, hy);
        ctx.lineTo(lx - cw - 5, hy);
        ctx.stroke();

        /* 水平网格与 y 刻度 */
        const yTicks = [0, 0.25, 0.5, 0.75, 1.0];
        ctx.font = "500 10px " + FONT_MONO;
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        for (let i = 0; i < yTicks.length; i++) {
          const tv = yTicks[i];
          const py = Math.round(p.y + p.h * (1 - tv)) + 0.5;
          ctx.strokeStyle = tv === 0 ? "#CBD5E1" : "#E9EFF6";
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(p.x, py);
          ctx.lineTo(p.x + p.w, py);
          ctx.stroke();
          if (tv === 0 || tv === 0.5 || tv === 1.0) {
            ctx.fillStyle = P.subtle;
            ctx.fillText(Math.round(tv * 100) + "%", p.x - 6, py);
          }
        }

        /* 100% 虚线参考 */
        ctx.save();
        ctx.setLineDash([5, 4]);
        ctx.strokeStyle = "rgba(21, 128, 61, 0.55)";
        ctx.lineWidth = 1.2;
        const y100 = Math.round(p.y) + 0.5;
        ctx.beginPath();
        ctx.moveTo(p.x, y100);
        ctx.lineTo(p.x + p.w, y100);
        ctx.stroke();

        /* 随机基线 16.7% */
        const yRand = p.y + p.h * (1 - 1 / COLS);
        ctx.strokeStyle = "rgba(100, 116, 139, 0.28)";
        ctx.setLineDash([2, 3]);
        ctx.beginPath();
        ctx.moveTo(p.x, yRand);
        ctx.lineTo(p.x + p.w, yRand);
        ctx.stroke();
        ctx.restore();

        ctx.font = "500 9.5px " + FONT_SANS;
        ctx.fillStyle = "#94A3B8";
        ctx.textAlign = "right";
        ctx.textBaseline = "bottom";
        ctx.fillText("随机 17%", p.x + p.w - 2, yRand - 2);

        /* x 轴刻度 */
        const xStep = chooseNiceStep(xMax, 5);
        ctx.font = "500 9.5px " + FONT_MONO;
        ctx.fillStyle = "#94A3B8";
        ctx.textAlign = "center";
        ctx.textBaseline = "top";
        for (let sx = 0; sx <= xMax; sx += xStep) {
          const px = p.x + (sx / xMax) * p.w;
          ctx.fillText(fmtStepTick(sx), px, p.y + p.h + 4);
        }

        /* 上轮残影曲线 */
        if (ghost && ghost.points.length > 1) {
          ctx.save();
          ctx.beginPath();
          ctx.rect(p.x - 1, p.y - 2, p.w + 2, p.h + 4);
          ctx.clip();
          ctx.setLineDash([5, 4]);
          ctx.strokeStyle = "rgba(100, 116, 139, 0.45)";
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          let started = false;
          for (let i = 0; i < ghost.points.length; i++) {
            const pt = ghost.points[i];
            if (pt.catchRate === null) continue;
            if (pt.step > xMax) {
              const px = p.x + p.w;
              const py = p.y + p.h * (1 - clamp(pt.catchRate, 0, 1));
              if (started) ctx.lineTo(px, py);
              break;
            }
            const px = p.x + (pt.step / xMax) * p.w;
            const py = p.y + p.h * (1 - clamp(pt.catchRate, 0, 1));
            if (!started) {
              ctx.moveTo(px, py);
              started = true;
            } else {
              ctx.lineTo(px, py);
            }
          }
          ctx.stroke();
          ctx.restore();
        }

        /* 当前接球率曲线 + 柔光面积 */
        const pts = [];
        for (let i = 0; i < hist.length; i++) {
          const pt = hist[i];
          if (pt.catchRate === null) continue;
          pts.push({
            x: p.x + (pt.step / xMax) * p.w,
            y: p.y + p.h * (1 - clamp(pt.catchRate, 0, 1))
          });
        }

        if (pts.length >= 2) {
          const areaGrad = ctx.createLinearGradient(0, p.y, 0, p.y + p.h);
          areaGrad.addColorStop(0, curColor + "22");
          areaGrad.addColorStop(1, curColor + "02");
          ctx.fillStyle = areaGrad;
          ctx.beginPath();
          ctx.moveTo(pts[0].x, p.y + p.h);
          for (let i = 0; i < pts.length; i++) ctx.lineTo(pts[i].x, pts[i].y);
          ctx.lineTo(pts[pts.length - 1].x, p.y + p.h);
          ctx.closePath();
          ctx.fill();

          ctx.strokeStyle = curColor;
          ctx.lineWidth = 2.1;
          ctx.lineJoin = "round";
          ctx.lineCap = "round";
          ctx.beginPath();
          ctx.moveTo(pts[0].x, pts[0].y);
          for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i].x, pts[i].y);
          ctx.stroke();
        }

        if (pts.length >= 1) {
          const last = pts[pts.length - 1];
          ctx.fillStyle = curColor + "33";
          ctx.beginPath();
          ctx.arc(last.x, last.y, 5.5, 0, Math.PI * 2);
          ctx.fill();
          ctx.fillStyle = curColor;
          ctx.beginPath();
          ctx.arc(last.x, last.y, 2.8, 0, Math.PI * 2);
          ctx.fill();
        }

        ctx.restore();
      }

      function drawMeanQChart(ctx, g, xMax, curColor) {
        const row = g.row2;
        const p = g.plot2;
        const trueV = PROBE_SET.trueMeanV;

        /* 平滑自适应纵轴范围 */
        let lo = -0.65;
        let hi = 1.25;
        for (let i = 0; i < hist.length; i++) {
          const v = hist[i].meanMaxQ;
          if (v < lo) lo = v;
          if (v > hi) hi = v;
        }
        if (ghost) {
          for (let i = 0; i < ghost.points.length; i++) {
            if (ghost.points[i].step > xMax) break;
            const v = ghost.points[i].meanMaxQ;
            if (v < lo) lo = v;
            if (v > hi) hi = v;
          }
        }
        const pad = Math.max(0.12, (hi - lo) * 0.08);
        const targetMin = Math.max(-4.0, Math.floor((lo - pad) * 4) / 4);
        const targetMax = Math.min(4.5, Math.ceil((hi + pad) * 4) / 4);
        qChartMinSmooth += (targetMin - qChartMinSmooth) * 0.16;
        qChartMaxSmooth += (targetMax - qChartMaxSmooth) * 0.16;
        const yMin = qChartMinSmooth;
        const yMax = Math.max(yMin + 0.5, qChartMaxSmooth);
        const ySpan = yMax - yMin;

        function mapY(v) {
          return p.y + p.h * (1.0 - (v - yMin) / ySpan);
        }

        ctx.save();
        const hy = row.y + 10;
        ctx.font = "700 12.5px " + FONT_SANS;
        ctx.fillStyle = P.navy;
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText("平均 max Q(s,a) 与最优值", row.x, hy);

        /* 右侧图例 */
        let lx = row.x + row.w;
        ctx.font = "600 10.5px " + FONT_SANS;
        ctx.textAlign = "right";

        const vLabel = "最优 V* " + trueV.toFixed(2);
        const vw = ctx.measureText(vLabel).width;
        ctx.fillStyle = P.teal;
        ctx.fillText(vLabel, lx, hy);
        ctx.save();
        ctx.setLineDash([4, 3]);
        ctx.strokeStyle = P.teal;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(lx - vw - 17, hy);
        ctx.lineTo(lx - vw - 5, hy);
        ctx.stroke();
        ctx.restore();
        lx -= vw + 26;

        if (ghost && row.w >= 470) {
          const gLabel = "上轮 " + ghost.short;
          const gw = ctx.measureText(gLabel).width;
          ctx.fillStyle = P.subtle;
          ctx.fillText(gLabel, lx, hy);
          ctx.save();
          ctx.setLineDash([4, 3]);
          ctx.strokeStyle = "#94A3B8";
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.moveTo(lx - gw - 17, hy);
          ctx.lineTo(lx - gw - 5, hy);
          ctx.stroke();
          ctx.restore();
          lx -= gw + 26;
        }

        const bias = curMeanMaxQ - trueV;
        const cLabel = fmtSigned(curMeanMaxQ, 2) + " (" + fmtSigned(bias, 2) + ")";
        const cw = ctx.measureText(cLabel).width;
        ctx.fillStyle = curColor;
        ctx.fillText(cLabel, lx, hy);
        ctx.strokeStyle = curColor;
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        ctx.moveTo(lx - cw - 17, hy);
        ctx.lineTo(lx - cw - 5, hy);
        ctx.stroke();

        /* 水平网格与 y 刻度 */
        const yStep = chooseNiceStep(ySpan, 4);
        const firstTick = Math.ceil(yMin / yStep) * yStep;
        ctx.font = "500 10px " + FONT_MONO;
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        for (let tv = firstTick; tv <= yMax + 1e-6; tv += yStep) {
          const py = Math.round(mapY(tv)) + 0.5;
          if (py < p.y - 2 || py > p.y + p.h + 2) continue;
          const isZero = Math.abs(tv) < 1e-6;
          ctx.strokeStyle = isZero ? "#CBD5E1" : "#E9EFF6";
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(p.x, py);
          ctx.lineTo(p.x + p.w, py);
          ctx.stroke();
          ctx.fillStyle = isZero ? P.slate : P.subtle;
          ctx.fillText(isZero ? "0.0" : fmtSigned(tv, 1), p.x - 6, py);
        }

        /* 裁剪区内的参考线、高估阴影与曲线 */
        ctx.save();
        ctx.beginPath();
        ctx.rect(p.x - 1, p.y - 2, p.w + 2, p.h + 4);
        ctx.clip();

        const yTrue = mapY(trueV);

        /* 上轮残影 */
        if (ghost && ghost.points.length > 1) {
          ctx.save();
          ctx.setLineDash([5, 4]);
          ctx.strokeStyle = "rgba(100, 116, 139, 0.45)";
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          for (let i = 0; i < ghost.points.length; i++) {
            const pt = ghost.points[i];
            const px = p.x + (Math.min(pt.step, xMax) / xMax) * p.w;
            const py = mapY(pt.meanMaxQ);
            if (i === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
            if (pt.step > xMax) break;
          }
          ctx.stroke();
          ctx.restore();
        }

        /* 高于 V* 的高估偏差半透明警示带（精确插值过零点） */
        if (hist.length >= 2) {
          ctx.fillStyle = "rgba(220, 38, 38, 0.14)";
          ctx.beginPath();
          const x0 = p.x + (hist[0].step / xMax) * p.w;
          ctx.moveTo(x0, yTrue);
          if (hist[0].meanMaxQ > trueV) {
            ctx.lineTo(x0, mapY(hist[0].meanMaxQ));
          }
          for (let i = 1; i < hist.length; i++) {
            const prev = hist[i - 1];
            const curr = hist[i];
            const px0 = p.x + (prev.step / xMax) * p.w;
            const px1 = p.x + (curr.step / xMax) * p.w;
            const v0 = prev.meanMaxQ;
            const v1 = curr.meanMaxQ;
            const above0 = v0 > trueV;
            const above1 = v1 > trueV;
            if (above0 && above1) {
              ctx.lineTo(px1, mapY(v1));
            } else if (!above0 && above1) {
              const t = (trueV - v0) / (v1 - v0);
              ctx.lineTo(lerp(px0, px1, t), yTrue);
              ctx.lineTo(px1, mapY(v1));
            } else if (above0 && !above1) {
              const t = (trueV - v0) / (v1 - v0);
              ctx.lineTo(lerp(px0, px1, t), yTrue);
              ctx.lineTo(px1, yTrue);
            } else {
              ctx.lineTo(px1, yTrue);
            }
          }
          ctx.lineTo(p.x + (hist[hist.length - 1].step / xMax) * p.w, yTrue);
          ctx.closePath();
          ctx.fill();
        }

        /* 真实最优基线 V* = 0.85 */
        ctx.save();
        ctx.setLineDash([5, 4]);
        ctx.strokeStyle = "rgba(15, 118, 110, 0.78)";
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.moveTo(p.x, yTrue);
        ctx.lineTo(p.x + p.w, yTrue);
        ctx.stroke();
        ctx.restore();

        /* 当前 max Q 曲线 */
        if (hist.length >= 2) {
          ctx.strokeStyle = curColor;
          ctx.lineWidth = 2.1;
          ctx.lineJoin = "round";
          ctx.lineCap = "round";
          ctx.beginPath();
          for (let i = 0; i < hist.length; i++) {
            const px = p.x + (hist[i].step / xMax) * p.w;
            const py = mapY(hist[i].meanMaxQ);
            if (i === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          }
          ctx.stroke();
        }

        if (hist.length >= 1) {
          const last = hist[hist.length - 1];
          const lxPt = p.x + (last.step / xMax) * p.w;
          const lyPt = mapY(last.meanMaxQ);
          ctx.fillStyle = curColor + "33";
          ctx.beginPath();
          ctx.arc(lxPt, lyPt, 5.5, 0, Math.PI * 2);
          ctx.fill();
          ctx.fillStyle = curColor;
          ctx.beginPath();
          ctx.arc(lxPt, lyPt, 2.8, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.restore();

        /* 底轴线与 x 刻度 */
        ctx.strokeStyle = "#CBD5E1";
        ctx.lineWidth = 1;
        const botY = Math.round(p.y + p.h) + 0.5;
        ctx.beginPath();
        ctx.moveTo(p.x, botY);
        ctx.lineTo(p.x + p.w, botY);
        ctx.stroke();

        const xStep = chooseNiceStep(xMax, 5);
        ctx.font = "500 9.5px " + FONT_MONO;
        ctx.fillStyle = "#94A3B8";
        ctx.textAlign = "center";
        ctx.textBaseline = "top";
        for (let sx = 0; sx <= xMax; sx += xStep) {
          const px = p.x + (sx / xMax) * p.w;
          ctx.fillText(fmtStepTick(sx), px, p.y + p.h + 4);
        }

        ctx.restore();
      }

      /* ---------- 绘制：右侧底部经验回放条与目标网络同步条 ---------- */
      function getSlotBufIndex(slot) {
        const visCount = Math.min(buf.size, STRIP_LEN);
        if (slot < 0 || slot >= visCount) return -1;
        const startIdx = (buf.head - visCount + buf.cap) % buf.cap;
        return (startIdx + slot) % buf.cap;
      }

      function drawReplayAndSync(ctx, g) {
        const row = g.row3;
        const st = g.strip;

        ctx.save();
        const hy = row.y + 10;
        ctx.font = "700 12.5px " + FONT_SANS;
        ctx.fillStyle = useReplay ? P.navy : P.red;
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText(
          useReplay ? "经验回放缓冲区（最近 120 条）" : "经验回放已关闭（仅学最新 1 条 \u00d7 3）",
          row.x,
          hy
        );

        ctx.font = "600 10.5px " + FONT_MONO;
        ctx.fillStyle = P.subtle;
        ctx.textAlign = "right";
        if (useReplay) {
          const batchInfo =
            lastBatchCount > 0
              ? "批 16（窗内 " + lastBatchInWindow + " · 更早 " + lastBatchOlder + "）"
              : "等待装满 16 条";
          ctx.fillText(buf.size + " / " + REPLAY_CAP + " · " + batchInfo, row.x + row.w, hy);
        } else {
          ctx.fillText("批 1 · 连续相关帧", row.x + row.w, hy);
        }

        /* 120 个槽位带 */
        const gap = st.w >= 480 ? 1.2 : 0.7;
        const slotW = (st.w - gap * (STRIP_LEN - 1)) / STRIP_LEN;
        const visCount = Math.min(buf.size, STRIP_LEN);
        const startIdx = (buf.head - visCount + buf.cap) % buf.cap;

        for (let i = 0; i < STRIP_LEN; i++) {
          const sx = st.x + i * (slotW + gap);
          if (i >= visCount) {
            ctx.fillStyle = "#E2E8F0";
            ctx.fillRect(sx, st.y, slotW, st.h);
            continue;
          }
          const bIdx = (startIdx + i) % buf.cap;
          const r = buf.r[bIdx];
          const isNewest = i === visCount - 1;
          const isSelectedNow = lastUpdateModeReplay === useReplay && lastBatchSet[bIdx] === 1;
          const flash = buf.flash[bIdx];

          let fill;
          if (r > 0.5) fill = "#16A34A";
          else if (r < -0.5) fill = "#EF4444";
          else fill = "#60A5FA";

          ctx.globalAlpha = !useReplay && !isNewest ? 0.18 : 0.92;
          ctx.fillStyle = fill;
          ctx.fillRect(sx, st.y, slotW, st.h);
          ctx.globalAlpha = 1.0;

          if (flash > 0.06 || isSelectedNow) {
            const strength = isSelectedNow ? 1.0 : flash * 0.7;
            ctx.fillStyle = "rgba(245, 158, 11, " + (strength * 0.55).toFixed(3) + ")";
            ctx.fillRect(sx - 0.5, st.y - 1, slotW + 1, st.h + 2);

            const dotX = sx + slotW * 0.5;
            const dotY = st.y - 5.5;
            if (isSelectedNow) {
              ctx.fillStyle = "rgba(245, 158, 11, 0.34)";
              ctx.beginPath();
              ctx.arc(dotX, dotY, 4.4, 0, Math.PI * 2);
              ctx.fill();
            }
            ctx.fillStyle = isSelectedNow ? "#F59E0B" : "rgba(245, 158, 11, " + strength.toFixed(3) + ")";
            ctx.beginPath();
            ctx.arc(dotX, dotY, isSelectedNow ? 2.4 : 1.7, 0, Math.PI * 2);
            ctx.fill();
          }

          if (i === hoverSlot) {
            ctx.strokeStyle = P.navy;
            ctx.lineWidth = 1.4;
            ctx.strokeRect(sx - 0.6, st.y - 0.8, slotW + 1.2, st.h + 1.6);
          }
        }

        /* 槽位说明或悬停详情 */
        const capY = st.y + st.h + 6;
        ctx.font = "500 10px " + FONT_SANS;
        ctx.textAlign = "left";
        ctx.textBaseline = "top";
        const hoveredIdx = getSlotBufIndex(hoverSlot);
        if (hoveredIdx >= 0) {
          const actName = ACTION_LABELS[buf.a[hoveredIdx]];
          const rv = buf.r[hoveredIdx];
          const rText = rv > 0.5 ? "+1 接住" : rv < -0.5 ? "\u22121 漏接" : "0 下落";
          ctx.fillStyle = P.navy;
          ctx.fillText(
            "转移 #" + buf.seq[hoveredIdx] + " · 动作 " + actName + " · 奖励 " + rText,
            row.x,
            capY
          );
        } else {
          ctx.fillStyle = "#64748B";
          ctx.fillText("绿 +1 接住 · 红 \u22121 漏接 · 蓝 0 下落 · 金 本批采样", row.x, capY);
        }

        if (useReplay && lastBatchOlder > 0) {
          ctx.textAlign = "right";
          ctx.fillStyle = P.gold;
          ctx.fillText("\u2190 更早缓冲命中 " + lastBatchOlder + " 条", row.x + row.w, capY);
        }

        /* 目标网络冻结倒计时条 */
        const barH = 8;
        const barY = g.syncY;
        const lblY = barY - 11;
        const rem = TARGET_SYNC_C - (updateCount % TARGET_SYNC_C);
        const prog = (updateCount % TARGET_SYNC_C) / TARGET_SYNC_C;

        ctx.font = "600 11px " + FONT_SANS;
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        if (useTarget) {
          ctx.fillStyle = syncPulse > 0.2 ? P.teal : P.slate;
          ctx.fillText(
            syncPulse > 0.45 ? "已同步目标网络 \u03b8\u207b \u2190 \u03b8" : "距同步 \u03b8\u207b 还剩 " + rem + " 步",
            row.x,
            lblY
          );
        } else {
          ctx.fillStyle = "#C2410C";
          ctx.fillText("目标网络未冻结：\u03b8\u207b 每步跟随 \u03b8（移动目标）", row.x, lblY);
        }

        ctx.font = "500 10px " + FONT_MONO;
        ctx.fillStyle = P.subtle;
        ctx.textAlign = "right";
        ctx.fillText(
          useTarget ? "周期 C = " + TARGET_SYNC_C + " · 已同步 " + syncCount + " 次" : "冻结 0 步 · 更新 " + updateCount,
          row.x + row.w,
          lblY
        );

        roundRectPath(ctx, row.x, barY, row.w, barH, 4);
        ctx.fillStyle = "#E2E8F0";
        ctx.fill();

        if (useTarget) {
          const fillW = Math.max(0, row.w * (syncPulse > 0.5 ? 1.0 : prog));
          if (fillW > 1) {
            roundRectPath(ctx, row.x, barY, fillW, barH, 4);
            const tGrad = ctx.createLinearGradient(row.x, barY, row.x + fillW, barY);
            tGrad.addColorStop(0, "#14B8A6");
            tGrad.addColorStop(1, "#0F766E");
            ctx.fillStyle = tGrad;
            ctx.fill();
          }
          if (syncPulse > 0.02) {
            roundRectPath(ctx, row.x, barY, row.w, barH, 4);
            ctx.fillStyle = "rgba(20, 184, 166, " + (syncPulse * 0.45).toFixed(3) + ")";
            ctx.fill();
          }
        } else {
          ctx.save();
          roundRectPath(ctx, row.x, barY, row.w, barH, 4);
          ctx.clip();
          const pulseAlpha = 0.52 + 0.16 * Math.sin(animClock * 9.0);
          ctx.fillStyle = "rgba(234, 88, 12, " + pulseAlpha.toFixed(3) + ")";
          ctx.fillRect(row.x, barY, row.w, barH);
          ctx.strokeStyle = "rgba(255, 255, 255, 0.35)";
          ctx.lineWidth = 4;
          const shift = (animClock * 36) % 16;
          for (let sx = row.x - 16 + shift; sx < row.x + row.w + 16; sx += 16) {
            ctx.beginPath();
            ctx.moveTo(sx, barY + barH + 2);
            ctx.lineTo(sx + 8, barY - 2);
            ctx.stroke();
          }
          ctx.restore();
        }

        ctx.restore();
      }

      /* ---------- 主渲染入口 ---------- */
      function render(ctx, w, hgt) {
        if (!ctx || w <= 0 || hgt <= 0) return;
        viewW = w;
        viewH = hgt;
        const g = computeLayout(w, hgt);

        /* 清空纯净舞台底色 */
        ctx.fillStyle = "#F8FAFC";
        ctx.fillRect(0, 0, w, hgt);

        /* 左右轻量分隔线 */
        ctx.strokeStyle = "#E2E8F0";
        ctx.lineWidth = 1;
        if (!g.stacked && g.splitX !== null) {
          const sx = Math.round(g.splitX) + 0.5;
          const topY = g.leftRect.y;
          const botY = Math.min(g.leftRect.y + g.leftRect.h, g.rightRect.y + g.rightRect.h);
          ctx.beginPath();
          ctx.moveTo(sx, topY);
          ctx.lineTo(sx, botY);
          ctx.stroke();
        }

        /* 右侧 3 行轻量水平分隔线 */
        const sep1Y = Math.round(g.row1.y + g.row1.h + g.rGap * 0.5) + 0.5;
        const sep2Y = Math.round(g.row2.y + g.row2.h + g.rGap * 0.5) + 0.5;
        ctx.beginPath();
        ctx.moveTo(g.rightRect.x, sep1Y);
        ctx.lineTo(g.rightRect.x + g.rightRect.w, sep1Y);
        ctx.moveTo(g.rightRect.x, sep2Y);
        ctx.lineTo(g.rightRect.x + g.rightRect.w, sep2Y);
        ctx.stroke();

        const info = configInfo(useReplay, useTarget, useDDQN);
        const curColor = configStrokeColor(info, P);
        const xMax = computeXMax();

        drawArenaAndQ(ctx, g);
        drawCatchRateChart(ctx, g, xMax, curColor);
        drawMeanQChart(ctx, g, xMax, curColor);
        drawReplayAndSync(ctx, g);
      }

      /* ---------- 指针交互（点击列预约掉落 / 悬停回放槽查看详情） ---------- */
      function hitTest(x, y) {
        const g = computeLayout(viewW, viewH);
        const b = g.board;
        let col = -1;
        if (x >= b.x && x <= b.x + b.size && y >= b.y && y <= b.y + b.size) {
          col = clamp(Math.floor((x - b.x) / b.cell), 0, COLS - 1);
        }
        const st = g.strip;
        let slot = -1;
        if (x >= st.x && x <= st.x + st.w && y >= st.y - 8 && y <= st.y + st.h + 4) {
          slot = clamp(Math.floor(((x - st.x) / st.w) * STRIP_LEN), 0, STRIP_LEN - 1);
        }
        return { col: col, slot: slot };
      }

      function onPointer(type, x, y) {
        if (type === "leave") {
          hoverCol = -1;
          hoverSlot = -1;
          setCursor("");
          return;
        }
        const hit = hitTest(x, y);
        hoverCol = hit.col;
        hoverSlot = hit.slot;
        setCursor(hit.col >= 0 ? "pointer" : "");
        if (type === "down" && hit.col >= 0) {
          env.queuedFx = hit.col;
        }
      }

      function resize(w, hgt) {
        viewW = w || viewW;
        viewH = hgt || viewH;
      }

      function destroy() {
        effects = [];
        hist = [];
        ghost = null;
        setCursor("");
      }

      /* 首次挂载预热 350 步真实训练，首帧即展示活跃档板与真实学习曲线 */
      ghost = null;
      resetRun(false, WARM_START_STEPS);

      return {
        resize: resize,
        update: update,
        render: render,
        onParam: onParam,
        onAction: onAction,
        onPointer: onPointer,
        destroy: destroy
      };
    }
  };

  if (global.RLLab && typeof global.RLLab.register === "function") {
    global.RLLab.register(SPEC);
  }
})(typeof window !== "undefined" ? window : globalThis);
