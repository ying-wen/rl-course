/* ==========================================================================
   v3.0 Flagship Real-Simulation Microworld #4
   第 22 章：真实 2 层 ReLU 网络持续学习可塑性沙盒 (ch22-relu-plasticity)
   - 2 -> 16 -> 1 真实 Float64 MLP + 精确 BCE 反向传播（含逐样本精确 LayerNorm 反传）
   - 4 类持续切换二维非线性任务（XOR 象限 / 同心圆环 / 对角条带 / 双月弧）
   - 4 种真实保塑机制：标准 SGD / Shrink & Perturb / CBP 效用再生 / LN + UPGD（算法 22.5）
   - 真实 16x16 对称循环 Jacobi SVD 特征奇异值谱与 srank_0.05 有效秩
   - 零伪造数据、零外部依赖、Academic Blue 纯白学术画布
   ========================================================================== */
(function (global) {
  "use strict";

  const H = 16;                // 隐藏层 ReLU 单元数
  const M = 120;               // 固定二维样本数
  const DOMAIN = 1.5;          // 渲染域 [-1.5, 1.5]^2
  const BATCH_SIZE = 30;       // 小批大小（每 epoch 4 批）
  const SWITCH_EVERY = 180;    // 自动切换任务步数
  const WARM_START_STEPS = 220;// 首次挂载预热步数（首帧即处于任务 #2 过渡态）
  const STEPS_PER_SEC = 36;    // 实时训练速率（约 5 秒切换一次任务）
  const GRID = 96;             // 离屏决策边界采样分辨率
  const LN_EPS = 1e-5;         // LayerNorm 数值稳定项
  const UPGD_EPS = 1e-8;       // UPGD 归一化分母稳定项
  const SRANK_DELTA = 0.05;    // 有效秩截断阈值 delta = 0.05
  const MOMENTUM = 0.90;       // 统一动量系数
  const SP_STEP_DECAY = 0.0025;// S&P 每步温和收缩系数
  const SP_SWITCH_SHRINK = 0.78;
  const SP_SWITCH_NOISE = 0.32;
  const CBP_INTERVAL = 20;     // CBP 检查间隔
  const CBP_MATURITY = 40;     // CBP 成熟年龄阈值
  const UPGD_BETA_U = 0.94;    // UPGD 一阶效用滑动平均系数
  const UPGD_WD = 0.005;       // UPGD 温和权重衰减
  const UPGD_NOISE = 0.06;     // UPGD 随机扰动标准差
  const UTIL_DECAY = 0.96;     // 贡献效用 EMA 衰减系数
  const MAX_HISTORY = 260;     // 轨迹窗口最大采样点数
  const DATA_SEED = 202501;    // 固定点集种子
  const INIT_SEED = 77;        // 网络初始化种子

  const TASK_NAMES = ["XOR 象限", "同心圆环", "对角条带", "双月弧"];

  const METHOD_SHORT = {
    sgd: "SGD",
    sp: "S&P",
    cbp: "CBP",
    upgd: "UPGD"
  };

  const METHOD_FORMULAS = {
    sgd: "\\mathrm{ReLU}(z) = \\max(0, z),\\qquad z_i \\le 0 \\implies \\nabla_{w_i}\\mathcal{L} = 0",
    sp: "\\boldsymbol{\\theta} \\leftarrow (1 - \\lambda_{\\mathrm{sp}})\\boldsymbol{\\theta},\\quad \\text{切换时 } 0.78\\,\\boldsymbol{\\theta} + 0.32\\,\\boldsymbol{\\varepsilon}",
    cbp: "u_i \\leftarrow 0.96\\,u_i + 0.04\\,|h_i|\\,|v_i|;\\quad \\mathbf{w}_i \\sim \\mathrm{He},\\; v_i \\leftarrow 0",
    upgd: "\\bar{u}_j = \\sigma\\!\\left(\\tfrac{u_j}{u_{\\max} + \\epsilon}\\right) < 0.7311,\\quad 1 - \\bar{u}_j > \\tfrac{1}{1+e} \\approx 0.2689"
  };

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
    rule: "#E5E7EB",
    white: "#FFFFFF"
  };

  const FONT_SANS = '-apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", "Noto Sans CJK SC", "Segoe UI", sans-serif';

  /* ---------- 确定性伪随机数（Mulberry32 + Box-Muller） ---------- */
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
    return { rand, randn };
  }

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function sigmoid(x) {
    if (x >= 0) {
      const e = Math.exp(-x);
      return 1.0 / (1.0 + e);
    }
    const e = Math.exp(x);
    return e / (1.0 + e);
  }

  function padNeuron(i) {
    const n = i + 1;
    return n < 10 ? "h0" + n : "h" + n;
  }

  function fmtSigned(v, digits) {
    const d = digits === undefined ? 2 : digits;
    const clean = Math.abs(v) < 0.5 * Math.pow(10, -d) ? 0 : v;
    return (clean >= 0 ? "+" : "-") + Math.abs(clean).toFixed(d);
  }

  /* ---------- 双月弧参考中心线 ---------- */
  const MOON_N = 40;
  const MOON_C1X = new Float64Array(MOON_N);
  const MOON_C1Y = new Float64Array(MOON_N);
  const MOON_C2X = new Float64Array(MOON_N);
  const MOON_C2Y = new Float64Array(MOON_N);
  for (let i = 0; i < MOON_N; i++) {
    const t = (Math.PI * i) / (MOON_N - 1);
    MOON_C1X[i] = -0.28 + 0.62 * Math.cos(t);
    MOON_C1Y[i] = -0.10 + 0.62 * Math.sin(t);
    MOON_C2X[i] = 0.28 - 0.62 * Math.cos(t);
    MOON_C2Y[i] = 0.10 - 0.62 * Math.sin(t);
  }

  function taskLabel(x1, x2, taskIdx) {
    const kind = ((taskIdx % 4) + 4) % 4;
    const cycle = Math.floor(taskIdx / 4);
    const angle = cycle * 0.48;
    const ca = Math.cos(angle);
    const sa = Math.sin(angle);
    const u = ca * x1 - sa * x2;
    const v = sa * x1 + ca * x2;
    if (kind === 0) {
      return u * v > 0 ? 1 : 0;
    }
    if (kind === 1) {
      const cx = cycle > 0 ? 0.18 * Math.cos(cycle * 1.7) : 0;
      const cy = cycle > 0 ? 0.18 * Math.sin(cycle * 1.7) : 0;
      const dx = u - cx;
      const dy = v - cy;
      return dx * dx + dy * dy < 0.72 * 0.72 ? 1 : 0;
    }
    if (kind === 2) {
      return Math.abs(u - v) < 0.65 ? 1 : 0;
    }
    let d1 = Infinity;
    let d2 = Infinity;
    for (let i = 0; i < MOON_N; i++) {
      const a1 = u - MOON_C1X[i];
      const b1 = v - MOON_C1Y[i];
      const r1 = a1 * a1 + b1 * b1;
      if (r1 < d1) d1 = r1;
      const a2 = u - MOON_C2X[i];
      const b2 = v - MOON_C2Y[i];
      const r2 = a2 * a2 + b2 * b2;
      if (r2 < d2) d2 = r2;
    }
    return d1 < d2 ? 1 : 0;
  }

  /* ---------- 固定 120 点二维数据集（分层抖动网格） ---------- */
  function buildDataset() {
    const rng = createRng(DATA_SEED);
    const xs1 = new Float64Array(M);
    const xs2 = new Float64Array(M);
    const ys = new Float64Array(M);
    const cols = 12;
    const rows = 10;
    const span = 2.42;
    let k = 0;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const gx = -1.21 + ((c + 0.5) / cols) * span;
        const gy = -1.21 + ((r + 0.5) / rows) * span;
        xs1[k] = clamp(gx + (rng.rand() - 0.5) * 0.16, -1.25, 1.25);
        xs2[k] = clamp(gy + (rng.rand() - 0.5) * 0.16, -1.25, 1.25);
        k++;
      }
    }
    return { xs1, xs2, ys };
  }

  /* ---------- 真实 2 -> 16 -> 1 ReLU 网络与 Jacobi SVD ---------- */
  function createSimulation() {
    const data = buildDataset();
    const w1 = new Float64Array(H);
    const w2 = new Float64Array(H);
    const b = new Float64Array(H);
    const v = new Float64Array(H);
    const gw1 = new Float64Array(H);
    const gw2 = new Float64Array(H);
    const gb = new Float64Array(H);
    const gv = new Float64Array(H);
    const mw1 = new Float64Array(H);
    const mw2 = new Float64Array(H);
    const mb = new Float64Array(H);
    const mv = new Float64Array(H);
    // UPGD 逐权重一阶效用统计（算法 22.5）
    const uw1 = new Float64Array(H);
    const uw2 = new Float64Array(H);
    const ub = new Float64Array(H);
    const uv = new Float64Array(H);
    // 前向/反向临时缓冲
    const z = new Float64Array(H);
    const zt = new Float64Array(H);
    const h = new Float64Array(H);
    const gzt = new Float64Array(H);
    const batchMeanH = new Float64Array(H);
    // 单元级诊断统计
    const util = new Float64Array(H);
    const age = new Int32Array(H);
    const activeCount = new Int32Array(H);
    const flash = new Float64Array(H);
    // 全样本激活矩阵 Phi (H x M)、格拉姆矩阵 G (H x H)、奇异值谱
    const phi = new Float64Array(H * M);
    const gram = new Float64Array(H * H);
    const sigma = new Float64Array(H);
    const samplePred = new Float64Array(M);
    // 小批打乱索引
    const order = new Int32Array(M);
    for (let m = 0; m < M; m++) order[m] = m;

    let rng = createRng(INIT_SEED);
    let bOut = 0;
    let mbOut = 0;
    let ubOut = 0;
    let batchPtr = M;

    const state = {
      data,
      w1, w2, b, v,
      util, age, activeCount, flash,
      phi, sigma, samplePred,
      method: "sgd",
      lr: 0.14,
      step: 0,
      stepsInTask: 0,
      taskIdx: 0,
      acc: 0.5,
      loss: Math.LN2,
      deadCount: 0,
      srank: H,
      wNorm: 0,
      minGate: 0.5,
      replacements: 0,
      lastShock: 0,
      dirtyBoundary: true,
      dirtyMetrics: true,
      history: [],
      markers: [], // { step, kind: "task" | "method", label }
      resetCount: 0
    };

    function assignTaskLabels(idx) {
      for (let m = 0; m < M; m++) {
        data.ys[m] = taskLabel(data.xs1[m], data.xs2[m], idx);
      }
    }

    function forwardSingle(x1, x2, useLN) {
      let mean = 0;
      for (let i = 0; i < H; i++) {
        const zi = w1[i] * x1 + w2[i] * x2 + b[i];
        z[i] = zi;
        mean += zi;
      }
      let invStd = 1.0;
      if (useLN) {
        mean /= H;
        let varSum = 0;
        for (let i = 0; i < H; i++) {
          const d = z[i] - mean;
          varSum += d * d;
        }
        invStd = 1.0 / Math.sqrt(varSum / H + LN_EPS);
        for (let i = 0; i < H; i++) {
          const zti = (z[i] - mean) * invStd;
          zt[i] = zti;
          h[i] = zti > 0 ? zti : 0;
        }
      } else {
        for (let i = 0; i < H; i++) {
          const zi = z[i];
          zt[i] = zi;
          h[i] = zi > 0 ? zi : 0;
        }
      }
      let logit = bOut;
      for (let i = 0; i < H; i++) logit += v[i] * h[i];
      return { prob: sigmoid(logit), invStd };
    }

    function predictProb(x1, x2) {
      return forwardSingle(x1, x2, state.method === "upgd").prob;
    }

    function computeJacobiSvd() {
      const invM = 1.0 / M;
      for (let i = 0; i < H; i++) {
        const oi = i * M;
        for (let j = i; j < H; j++) {
          const oj = j * M;
          let sum = 0;
          for (let m = 0; m < M; m++) sum += phi[oi + m] * phi[oj + m];
          const val = sum * invM;
          gram[i * H + j] = val;
          gram[j * H + i] = val;
        }
      }
      for (let sweep = 0; sweep < 40; sweep++) {
        let maxOff = 0;
        for (let p = 0; p < H - 1; p++) {
          for (let q = p + 1; q < H; q++) {
            const apq = gram[p * H + q];
            const absApq = Math.abs(apq);
            if (absApq > maxOff) maxOff = absApq;
            if (absApq <= 1e-13) continue;
            const app = gram[p * H + p];
            const aqq = gram[q * H + q];
            const tau = (aqq - app) / (2.0 * apq);
            const t = tau >= 0
              ? 1.0 / (tau + Math.sqrt(1.0 + tau * tau))
              : -1.0 / (-tau + Math.sqrt(1.0 + tau * tau));
            const c = 1.0 / Math.sqrt(1.0 + t * t);
            const s = t * c;
            for (let k = 0; k < H; k++) {
              if (k === p || k === q) continue;
              const gkp = gram[k * H + p];
              const gkq = gram[k * H + q];
              const np = c * gkp - s * gkq;
              const nq = s * gkp + c * gkq;
              gram[k * H + p] = np;
              gram[p * H + k] = np;
              gram[k * H + q] = nq;
              gram[q * H + k] = nq;
            }
            gram[p * H + p] = app - t * apq;
            gram[q * H + q] = aqq + t * apq;
            gram[p * H + q] = 0;
            gram[q * H + p] = 0;
          }
        }
        if (maxOff <= 1e-12) break;
      }
      for (let i = 0; i < H; i++) {
        sigma[i] = Math.sqrt(Math.max(0, gram[i * H + i]));
      }
      // 降序排列奇异值
      for (let i = 1; i < H; i++) {
        const key = sigma[i];
        let j = i - 1;
        while (j >= 0 && sigma[j] < key) {
          sigma[j + 1] = sigma[j];
          j--;
        }
        sigma[j + 1] = key;
      }
      let total = 0;
      for (let i = 0; i < H; i++) total += sigma[i];
      if (total <= 1e-12) {
        state.srank = 0;
        return;
      }
      const thresh = 1.0 - SRANK_DELTA;
      let cum = 0;
      let rank = H;
      for (let i = 0; i < H; i++) {
        cum += sigma[i];
        if (cum / total >= thresh) {
          rank = i + 1;
          break;
        }
      }
      state.srank = rank;
    }

    function evaluate(runSvd) {
      const useLN = state.method === "upgd";
      let correct = 0;
      let lossSum = 0;
      activeCount.fill(0);
      for (let m = 0; m < M; m++) {
        const { prob } = forwardSingle(data.xs1[m], data.xs2[m], useLN);
        samplePred[m] = prob;
        const y = data.ys[m];
        if ((prob >= 0.5 ? 1 : 0) === y) correct++;
        const pc = clamp(prob, 1e-12, 1.0 - 1e-12);
        lossSum += -(y * Math.log(pc) + (1.0 - y) * Math.log(1.0 - pc));
        for (let i = 0; i < H; i++) {
          const hi = h[i];
          phi[i * M + m] = hi;
          if (hi > 0) activeCount[i]++;
        }
      }
      let dead = 0;
      for (let i = 0; i < H; i++) {
        if (activeCount[i] === 0) dead++;
      }
      let normSq = 0;
      for (let i = 0; i < H; i++) {
        normSq += w1[i] * w1[i] + w2[i] * w2[i] + v[i] * v[i];
      }
      state.acc = correct / M;
      state.loss = lossSum / M;
      state.deadCount = dead;
      state.wNorm = Math.sqrt(normSq);
      if (runSvd) computeJacobiSvd();
    }

    function recordHistory() {
      const deadFrac = state.deadCount / H;
      const hist = state.history;
      if (hist.length > 0 && hist[hist.length - 1].step === state.step) {
        hist[hist.length - 1].acc = state.acc;
        hist[hist.length - 1].deadFrac = deadFrac;
      } else {
        hist.push({ step: state.step, acc: state.acc, deadFrac });
      }
      if (hist.length > MAX_HISTORY) {
        hist.splice(0, hist.length - MAX_HISTORY);
      }
      if (hist.length > 0) {
        const minStep = hist[0].step;
        while (state.markers.length > 0 && state.markers[0].step < minStep) {
          state.markers.shift();
        }
      }
    }

    function runCbpMaintenance() {
      const ac = new Int32Array(H);
      for (let m = 0; m < M; m++) {
        forwardSingle(data.xs1[m], data.xs2[m], false);
        for (let i = 0; i < H; i++) {
          if (h[i] > 0) ac[i]++;
        }
      }
      const targets = [];
      for (let i = 0; i < H; i++) {
        if (ac[i] === 0) targets.push(i);
      }
      if (targets.length === 0) {
        let best = -1;
        let bestUtil = Infinity;
        for (let i = 0; i < H; i++) {
          if (age[i] >= CBP_MATURITY && util[i] < bestUtil) {
            bestUtil = util[i];
            best = i;
          }
        }
        if (best >= 0) targets.push(best);
      }
      if (targets.length === 0) return;

      const heIn = Math.sqrt(2.0 / 2.0);
      let maxShock = 0;
      // 仅用于统计真实输出瞬时变化量
      const prevProb = new Float64Array(M);
      for (let m = 0; m < M; m++) {
        prevProb[m] = forwardSingle(data.xs1[m], data.xs2[m], false).prob;
      }
      for (let t = 0; t < targets.length; t++) {
        const i = targets[t];
        w1[i] = rng.randn() * heIn;
        w2[i] = rng.randn() * heIn;
        b[i] = rng.randn() * 0.25;
        v[i] = 0.0;
        mw1[i] = 0;
        mw2[i] = 0;
        mb[i] = 0;
        mv[i] = 0;
        util[i] = 0;
        age[i] = 0;
        flash[i] = 1.15;
        state.replacements++;
      }
      for (let m = 0; m < M; m++) {
        const nextProb = forwardSingle(data.xs1[m], data.xs2[m], false).prob;
        const diff = Math.abs(nextProb - prevProb[m]);
        if (diff > maxShock) maxShock = diff;
      }
      state.lastShock = maxShock;
      state.dirtyBoundary = true;
    }

    function applyShrinkAndPerturbSwitch() {
      for (let i = 0; i < H; i++) {
        w1[i] = w1[i] * SP_SWITCH_SHRINK + rng.randn() * SP_SWITCH_NOISE;
        w2[i] = w2[i] * SP_SWITCH_SHRINK + rng.randn() * SP_SWITCH_NOISE;
        b[i] = b[i] * SP_SWITCH_SHRINK + rng.randn() * SP_SWITCH_NOISE;
        v[i] = v[i] * SP_SWITCH_SHRINK + rng.randn() * SP_SWITCH_NOISE;
        mw1[i] = 0;
        mw2[i] = 0;
        mb[i] = 0;
        mv[i] = 0;
      }
      bOut *= SP_SWITCH_SHRINK;
      mbOut = 0;
    }

    function switchTask() {
      // 切换前先记录该任务收尾准确率，再记录切换后新任务首刻落差
      evaluate(false);
      state.history.push({ step: state.step, acc: state.acc, deadFrac: state.deadCount / H });
      state.taskIdx++;
      state.stepsInTask = 0;
      assignTaskLabels(state.taskIdx);
      if (state.method === "sp") {
        applyShrinkAndPerturbSwitch();
      }
      state.markers.push({
        step: state.step,
        kind: "task",
        label: "#" + (state.taskIdx + 1)
      });
      evaluate(true);
      state.history.push({ step: state.step, acc: state.acc, deadFrac: state.deadCount / H });
      if (state.history.length > MAX_HISTORY) {
        state.history.splice(0, state.history.length - MAX_HISTORY);
      }
      const minStep = state.history[0].step;
      while (state.markers.length > 0 && state.markers[0].step < minStep) {
        state.markers.shift();
      }
      state.dirtyBoundary = true;
      state.dirtyMetrics = true;
    }

    function trainStep(silent) {
      state.step++;
      state.stepsInTask++;
      const method = state.method;
      const useLN = method === "upgd";
      const lr = state.lr;

      gw1.fill(0);
      gw2.fill(0);
      gb.fill(0);
      gv.fill(0);
      batchMeanH.fill(0);
      let gbOut = 0;

      for (let bi = 0; bi < BATCH_SIZE; bi++) {
        if (batchPtr >= M) {
          for (let k = M - 1; k > 0; k--) {
            const j = Math.floor(rng.rand() * (k + 1));
            const tmp = order[k];
            order[k] = order[j];
            order[j] = tmp;
          }
          batchPtr = 0;
        }
        const m = order[batchPtr++];
        const x1 = data.xs1[m];
        const x2 = data.xs2[m];
        const y = data.ys[m];
        const { prob, invStd } = forwardSingle(x1, x2, useLN);
        const dLogit = prob - y;
        gbOut += dLogit;
        for (let i = 0; i < H; i++) {
          const hi = h[i];
          batchMeanH[i] += hi;
          gv[i] += dLogit * hi;
          gzt[i] = zt[i] > 0 ? dLogit * v[i] : 0;
        }
        if (useLN) {
          let sumG = 0;
          let sumGZt = 0;
          for (let i = 0; i < H; i++) {
            sumG += gzt[i];
            sumGZt += gzt[i] * zt[i];
          }
          const meanG = sumG / H;
          const meanGZt = sumGZt / H;
          for (let i = 0; i < H; i++) {
            const gz = invStd * (gzt[i] - meanG - zt[i] * meanGZt);
            gw1[i] += gz * x1;
            gw2[i] += gz * x2;
            gb[i] += gz;
          }
        } else {
          for (let i = 0; i < H; i++) {
            const gz = gzt[i];
            if (gz !== 0) {
              gw1[i] += gz * x1;
              gw2[i] += gz * x2;
              gb[i] += gz;
            }
          }
        }
      }

      const invB = 1.0 / BATCH_SIZE;
      for (let i = 0; i < H; i++) {
        gw1[i] *= invB;
        gw2[i] *= invB;
        gb[i] *= invB;
        gv[i] *= invB;
        batchMeanH[i] *= invB;
      }
      gbOut *= invB;

      if (method === "upgd") {
        // 算法 22.5：一阶效用 EMA + 归一化门控 (1 - sigmoid(u / (u_max + eps))) > 1/(1+e) ≈ 0.2689
        let uMax = 0;
        const oneMinus = 1.0 - UPGD_BETA_U;
        for (let i = 0; i < H; i++) {
          uw1[i] = UPGD_BETA_U * uw1[i] + oneMinus * (-gw1[i] * w1[i]);
          uw2[i] = UPGD_BETA_U * uw2[i] + oneMinus * (-gw2[i] * w2[i]);
          ub[i] = UPGD_BETA_U * ub[i] + oneMinus * (-gb[i] * b[i]);
          uv[i] = UPGD_BETA_U * uv[i] + oneMinus * (-gv[i] * v[i]);
          if (uw1[i] > uMax) uMax = uw1[i];
          if (uw2[i] > uMax) uMax = uw2[i];
          if (ub[i] > uMax) uMax = ub[i];
          if (uv[i] > uMax) uMax = uv[i];
        }
        ubOut = UPGD_BETA_U * ubOut + oneMinus * (-gbOut * bOut);
        if (ubOut > uMax) uMax = ubOut;
        const denom = uMax + UPGD_EPS;
        let minGate = 1.0;
        for (let i = 0; i < H; i++) {
          mw1[i] = MOMENTUM * mw1[i] + gw1[i];
          mw2[i] = MOMENTUM * mw2[i] + gw2[i];
          mb[i] = MOMENTUM * mb[i] + gb[i];
          mv[i] = MOMENTUM * mv[i] + gv[i];
          const g1 = 1.0 - sigmoid(Math.max(-12.0, uw1[i] / denom));
          const g2 = 1.0 - sigmoid(Math.max(-12.0, uw2[i] / denom));
          const g3 = 1.0 - sigmoid(Math.max(-12.0, ub[i] / denom));
          const g4 = 1.0 - sigmoid(Math.max(-12.0, uv[i] / denom));
          if (g1 < minGate) minGate = g1;
          if (g2 < minGate) minGate = g2;
          if (g3 < minGate) minGate = g3;
          if (g4 < minGate) minGate = g4;
          w1[i] -= lr * (g1 * (mw1[i] + rng.randn() * UPGD_NOISE) + UPGD_WD * w1[i]);
          w2[i] -= lr * (g2 * (mw2[i] + rng.randn() * UPGD_NOISE) + UPGD_WD * w2[i]);
          b[i] -= lr * (g3 * (mb[i] + rng.randn() * UPGD_NOISE) + UPGD_WD * b[i]);
          v[i] -= lr * (g4 * (mv[i] + rng.randn() * UPGD_NOISE) + UPGD_WD * v[i]);
        }
        mbOut = MOMENTUM * mbOut + gbOut;
        const g5 = 1.0 - sigmoid(Math.max(-12.0, ubOut / denom));
        if (g5 < minGate) minGate = g5;
        bOut -= lr * (g5 * (mbOut + rng.randn() * UPGD_NOISE) + UPGD_WD * bOut);
        state.minGate = minGate;
      } else {
        const keep = method === "sp" ? 1.0 - SP_STEP_DECAY : 1.0;
        for (let i = 0; i < H; i++) {
          mw1[i] = MOMENTUM * mw1[i] + gw1[i];
          mw2[i] = MOMENTUM * mw2[i] + gw2[i];
          mb[i] = MOMENTUM * mb[i] + gb[i];
          mv[i] = MOMENTUM * mv[i] + gv[i];
          w1[i] = w1[i] * keep - lr * mw1[i];
          w2[i] = w2[i] * keep - lr * mw2[i];
          b[i] = b[i] * keep - lr * mb[i];
          v[i] = v[i] * keep - lr * mv[i];
        }
        mbOut = MOMENTUM * mbOut + gbOut;
        bOut = bOut * keep - lr * mbOut;
      }

      // 统一维护各隐藏单元贡献效用与年龄
      const uAlpha = 1.0 - UTIL_DECAY;
      for (let i = 0; i < H; i++) {
        util[i] = UTIL_DECAY * util[i] + uAlpha * batchMeanH[i] * Math.abs(v[i]);
        age[i]++;
      }

      if (method === "cbp" && state.step % CBP_INTERVAL === 0) {
        runCbpMaintenance();
      }

      if (!silent && state.step % 2 === 0) {
        state.dirtyBoundary = true;
      }
      const needSvd = state.step % 15 === 0;
      const needHist = state.step % 5 === 0;
      if (needSvd || needHist || (!silent && state.step % 3 === 0)) {
        evaluate(needSvd);
        if (needHist) recordHistory();
        if (!silent) state.dirtyMetrics = true;
      }
    }

    function setMethod(nextMethod, keepWeights) {
      if (!METHOD_FORMULAS[nextMethod]) return;
      const changed = state.method !== nextMethod;
      state.method = nextMethod;
      if (keepWeights && changed) {
        // 切换保塑方法时保留当前网络权重以便观察恢复过程，仅重置优化器缓冲
        mw1.fill(0);
        mw2.fill(0);
        mb.fill(0);
        mv.fill(0);
        mbOut = 0;
        uw1.fill(0);
        uw2.fill(0);
        ub.fill(0);
        uv.fill(0);
        ubOut = 0;
        if (state.step > 0) {
          state.markers.push({
            step: state.step,
            kind: "method",
            label: METHOD_SHORT[nextMethod]
          });
        }
        evaluate(true);
        state.dirtyBoundary = true;
        state.dirtyMetrics = true;
      }
    }

    function reset(warmSteps, seedOffset) {
      const seed = INIT_SEED + (seedOffset || 0);
      rng = createRng(seed);
      const heIn = Math.sqrt(2.0 / 2.0);
      const heOut = Math.sqrt(2.0 / H);
      for (let i = 0; i < H; i++) {
        w1[i] = rng.randn() * heIn;
        w2[i] = rng.randn() * heIn;
        b[i] = rng.randn() * 0.25;
        v[i] = rng.randn() * heOut;
      }
      bOut = 0;
      mw1.fill(0);
      mw2.fill(0);
      mb.fill(0);
      mv.fill(0);
      mbOut = 0;
      uw1.fill(0);
      uw2.fill(0);
      ub.fill(0);
      uv.fill(0);
      ubOut = 0;
      util.fill(0);
      age.fill(0);
      flash.fill(0);
      batchPtr = M;
      state.step = 0;
      state.stepsInTask = 0;
      state.taskIdx = 0;
      state.minGate = 0.5;
      state.replacements = 0;
      state.lastShock = 0;
      state.history = [];
      state.markers = [];
      assignTaskLabels(0);
      evaluate(true);
      recordHistory();
      const nWarm = warmSteps || 0;
      for (let s = 0; s < nWarm; s++) {
        trainStep(true);
        if (state.stepsInTask >= SWITCH_EVERY) {
          switchTask();
        }
      }
      flash.fill(0);
      evaluate(true);
      recordHistory();
      state.dirtyBoundary = true;
      state.dirtyMetrics = true;
    }

    function getNeuronBoundary(idx) {
      if (state.method === "upgd") {
        let mw1Avg = 0;
        let mw2Avg = 0;
        let mbAvg = 0;
        for (let i = 0; i < H; i++) {
          mw1Avg += w1[i];
          mw2Avg += w2[i];
          mbAvg += b[i];
        }
        mw1Avg /= H;
        mw2Avg /= H;
        mbAvg /= H;
        return {
          a: w1[idx] - mw1Avg,
          b: w2[idx] - mw2Avg,
          c: b[idx] - mbAvg,
          rawA: w1[idx],
          rawB: w2[idx],
          rawC: b[idx],
          isLN: true
        };
      }
      return {
        a: w1[idx],
        b: w2[idx],
        c: b[idx],
        rawA: w1[idx],
        rawB: w2[idx],
        rawC: b[idx],
        isLN: false
      };
    }

    function getNeuronSampleActive(idx, m) {
      return phi[idx * M + m] > 0;
    }

    function isFiniteNet() {
      if (!isFinite(bOut)) return false;
      for (let i = 0; i < H; i++) {
        if (!isFinite(w1[i]) || !isFinite(w2[i]) || !isFinite(b[i]) || !isFinite(v[i])) return false;
      }
      return true;
    }

    function computeGradsOnBatch(indices, useLN) {
      gw1.fill(0);
      gw2.fill(0);
      gb.fill(0);
      gv.fill(0);
      let gbOut = 0;
      const len = indices.length;
      let lossSum = 0;
      for (let bi = 0; bi < len; bi++) {
        const m = indices[bi];
        const x1 = data.xs1[m];
        const x2 = data.xs2[m];
        const y = data.ys[m];
        const { prob, invStd } = forwardSingle(x1, x2, useLN);
        const pc = clamp(prob, 1e-12, 1.0 - 1e-12);
        lossSum += -(y * Math.log(pc) + (1.0 - y) * Math.log(1.0 - pc));
        const dLogit = prob - y;
        gbOut += dLogit;
        for (let i = 0; i < H; i++) {
          gv[i] += dLogit * h[i];
          gzt[i] = zt[i] > 0 ? dLogit * v[i] : 0;
        }
        if (useLN) {
          let sumG = 0;
          let sumGZt = 0;
          for (let i = 0; i < H; i++) {
            sumG += gzt[i];
            sumGZt += gzt[i] * zt[i];
          }
          const meanG = sumG / H;
          const meanGZt = sumGZt / H;
          for (let i = 0; i < H; i++) {
            const gz = invStd * (gzt[i] - meanG - zt[i] * meanGZt);
            gw1[i] += gz * x1;
            gw2[i] += gz * x2;
            gb[i] += gz;
          }
        } else {
          for (let i = 0; i < H; i++) {
            const gz = gzt[i];
            if (gz !== 0) {
              gw1[i] += gz * x1;
              gw2[i] += gz * x2;
              gb[i] += gz;
            }
          }
        }
      }
      const inv = 1.0 / len;
      for (let i = 0; i < H; i++) {
        gw1[i] *= inv;
        gw2[i] *= inv;
        gb[i] *= inv;
        gv[i] *= inv;
      }
      return {
        loss: lossSum * inv,
        gw1: new Float64Array(gw1),
        gw2: new Float64Array(gw2),
        gb: new Float64Array(gb),
        gv: new Float64Array(gv),
        gbOut: gbOut * inv
      };
    }

    return {
      state,
      reset,
      trainStep,
      switchTask,
      setMethod,
      evaluate,
      predictProb,
      getNeuronBoundary,
      getNeuronSampleActive,
      isFiniteNet,
      computeGradsOnBatch,
      getBOut: function () { return bOut; },
      setBOut: function (val) { bOut = val; }
    };
  }

  /* ---------- 二维半平面裁剪（Sutherland-Hodgman，用于绘制精确死区阴影） ---------- */
  function clipHalfPlane(poly, a, bCoef, c) {
    // 保留满足 a * x + bCoef * y + c <= 0 的多边形顶点
    const out = [];
    const n = poly.length;
    if (n === 0) return out;
    let prev = poly[n - 1];
    let prevVal = a * prev[0] + bCoef * prev[1] + c;
    let prevIn = prevVal <= 0;
    for (let i = 0; i < n; i++) {
      const curr = poly[i];
      const currVal = a * curr[0] + bCoef * curr[1] + c;
      const currIn = currVal <= 0;
      if (currIn !== prevIn) {
        const denom = prevVal - currVal;
        const t = Math.abs(denom) < 1e-12 ? 0.5 : prevVal / denom;
        out.push([prev[0] + t * (curr[0] - prev[0]), prev[1] + t * (curr[1] - prev[1])]);
      }
      if (currIn) out.push(curr);
      prev = curr;
      prevVal = currVal;
      prevIn = currIn;
    }
    return out;
  }

  function intersectLineWithBox(a, bCoef, c, lo, hi) {
    const pts = [];
    function pushUnique(x, y) {
      if (x < lo - 1e-6 || x > hi + 1e-6 || y < lo - 1e-6 || y > hi + 1e-6) return;
      const cx = clamp(x, lo, hi);
      const cy = clamp(y, lo, hi);
      for (let i = 0; i < pts.length; i++) {
        if (Math.hypot(pts[i][0] - cx, pts[i][1] - cy) < 1e-5) return;
      }
      pts.push([cx, cy]);
    }
    if (Math.abs(bCoef) > 1e-10) {
      pushUnique(lo, -(a * lo + c) / bCoef);
      pushUnique(hi, -(a * hi + c) / bCoef);
    }
    if (Math.abs(a) > 1e-10) {
      pushUnique(-(bCoef * lo + c) / a, lo);
      pushUnique(-(bCoef * hi + c) / a, hi);
    }
    return pts.length >= 2 ? [pts[0], pts[1]] : null;
  }

  function roundRectPath(ctx, x, y, w, h, r) {
    const rad = Math.min(r, w * 0.5, h * 0.5);
    ctx.beginPath();
    ctx.moveTo(x + rad, y);
    ctx.lineTo(x + w - rad, y);
    ctx.quadraticCurveTo(x + w, y, x + w, y + rad);
    ctx.lineTo(x + w, y + h - rad);
    ctx.quadraticCurveTo(x + w, y + h, x + w - rad, y + h);
    ctx.lineTo(x + rad, y + h);
    ctx.quadraticCurveTo(x, y + h, x, y + h - rad);
    ctx.lineTo(x, y + rad);
    ctx.quadraticCurveTo(x, y, x + rad, y);
    ctx.closePath();
  }

  /* ---------- Marching Squares 边对查找表（p = 0.50 等值线） ---------- */
  // 边索引：0=上, 1=右, 2=下, 3=左
  const MS_TABLE = [
    [],
    [[3, 0]],
    [[0, 1]],
    [[3, 1]],
    [[1, 2]],
    [[3, 0], [1, 2]],
    [[0, 2]],
    [[3, 2]],
    [[2, 3]],
    [[0, 2]],
    [[0, 1], [2, 3]],
    [[1, 2]],
    [[1, 3]],
    [[0, 1]],
    [[0, 3]],
    []
  ];

  /* ---------- RLLab 契约定义 ---------- */
  const LAB_SPEC = {
    id: "ch22-relu-plasticity",
    chapter: 22,
    title: "真实 2 层 ReLU 网络持续学习可塑性沙盒",
    subtitle: "浏览器内 60 FPS 真实反向传播：在持续切换的二维任务上亲眼观察死神经元增多、有效秩坍塌与决策边界僵死，一键开启 CBP / S&P / UPGD 恢复可塑性",
    tag: "可塑性维持 · 真反传 + 真 SVD",
    formula: METHOD_FORMULAS.sgd,
    controls: [
      {
        id: "method",
        type: "select",
        label: "保塑方法",
        options: [
          { value: "sgd", label: "标准 SGD" },
          { value: "sp", label: "Shrink & Perturb" },
          { value: "cbp", label: "CBP 效用再生" },
          { value: "upgd", label: "LN + UPGD" }
        ],
        default: "sgd"
      },
      {
        id: "lr",
        type: "slider",
        label: "学习率 $\\eta$",
        min: 0.02,
        max: 0.35,
        step: 0.01,
        default: 0.14,
        format: function (v) { return Number(v).toFixed(2); }
      },
      { id: "autoSwitch", type: "toggle", label: "自动切换任务", default: true },
      { id: "paused", type: "toggle", label: "暂停", default: false },
      { id: "nextTask", type: "button", label: "立即切换任务", tone: "teal" },
      { id: "reset", type: "button", label: "重置网络", tone: "primary" }
    ],

    mount: function mount(host) {
      const h = host || {};
      const canvas = h.canvas || null;
      const store = h.store || null;
      const P = Object.assign({}, DEFAULT_PALETTE, h.P || {});

      function readStore(id, fallback) {
        if (!store) return fallback;
        if (typeof store.get === "function") {
          const val = store.get(id);
          return val === undefined ? fallback : val;
        }
        return store[id] === undefined ? fallback : store[id];
      }

      function writeStore(id, val) {
        if (!store) return;
        if (typeof store.set === "function") {
          store.set(id, val);
        } else {
          store[id] = val;
        }
      }

      const sim = createSimulation();
      const st = sim.state;

      st.method = String(readStore("method", "sgd"));
      if (!METHOD_FORMULAS[st.method]) st.method = "sgd";
      st.lr = clamp(Number(readStore("lr", 0.14)) || 0.14, 0.02, 0.35);
      let autoSwitch = Boolean(readStore("autoSwitch", true));
      let paused = Boolean(readStore("paused", false));

      let viewW = (canvas && (canvas.clientWidth || canvas.width)) || 960;
      let viewH = (canvas && (canvas.clientHeight || canvas.height)) || 580;
      let accum = 0;
      let elapsed = 0;
      let hoveredNeuron = -1;
      let pinnedNeuron = -1;
      let downHandled = false;
      let lastCursor = "";
      let lastHintKey = "";
      let lastMetricsStep = -1;
      let destroyed = false;

      // 离屏 96x96 决策边界缓冲与等值线缓存
      let offCanvas = null;
      let offCtx = null;
      let offImg = null;
      if (typeof document !== "undefined" && typeof document.createElement === "function") {
        offCanvas = document.createElement("canvas");
        offCanvas.width = GRID;
        offCanvas.height = GRID;
        offCtx = offCanvas.getContext("2d");
        if (offCtx) {
          offImg = offCtx.createImageData(GRID, GRID);
        }
      }
      const probGrid = new Float64Array(GRID * GRID);
      const contourSegs = []; // 归一化坐标 [x0, y0, x1, y1] in [0, 1]

      // 布局缓存（CSS 逻辑像素）
      let layout = null;
      const tileRects = new Array(H);

      function rebuildBoundary() {
        const invG = 1.0 / GRID;
        const span = DOMAIN * 2.0;
        const pixels = offImg ? offImg.data : null;
        for (let r = 0; r < GRID; r++) {
          const x2 = DOMAIN - (r + 0.5) * invG * span;
          const rowOff = r * GRID;
          for (let c = 0; c < GRID; c++) {
            const x1 = -DOMAIN + (c + 0.5) * invG * span;
            const p = sim.predictProb(x1, x2);
            probGrid[rowOff + c] = p;
            if (pixels) {
              const idx = (rowOff + c) * 4;
              const d = p - 0.5;
              const mag = Math.pow(Math.min(1.0, Math.abs(d) * 2.0), 0.78);
              let rr, gg, bb;
              if (d >= 0) {
                // 正类 y = 1：柔和学术蓝 (#93C5FD -> #60A5FA)
                rr = 250 + (142 - 250) * mag;
                gg = 251 + (194 - 251) * mag;
                bb = 253 + (252 - 253) * mag;
              } else {
                // 负类 y = 0：柔和暖琥珀 (#FCD391 -> #FBBF68)
                rr = 250 + (252 - 250) * mag;
                gg = 251 + (208 - 251) * mag;
                bb = 253 + (140 - 253) * mag;
              }
              pixels[idx] = rr | 0;
              pixels[idx + 1] = gg | 0;
              pixels[idx + 2] = bb | 0;
              pixels[idx + 3] = 255;
            }
          }
        }
        if (offCtx && offImg) {
          offCtx.putImageData(offImg, 0, 0);
        }

        // Marching Squares 提取精确 y_hat = 0.50 等值线
        contourSegs.length = 0;
        function interp(va, vb) {
          const dv = vb - va;
          if (Math.abs(dv) < 1e-12) return 0.5;
          return clamp((0.5 - va) / dv, 0.0, 1.0);
        }
        for (let r = 0; r < GRID - 1; r++) {
          const r0 = r * GRID;
          const r1 = r0 + GRID;
          for (let c = 0; c < GRID - 1; c++) {
            const v0 = probGrid[r0 + c];
            const v1 = probGrid[r0 + c + 1];
            const v2 = probGrid[r1 + c + 1];
            const v3 = probGrid[r1 + c];
            const code = (v0 >= 0.5 ? 1 : 0) | (v1 >= 0.5 ? 2 : 0) | (v2 >= 0.5 ? 4 : 0) | (v3 >= 0.5 ? 8 : 0);
            if (code === 0 || code === 15) continue;
            const pairs = MS_TABLE[code];
            const ex0 = (c + 0.5 + interp(v0, v1)) * invG;
            const ey0 = (r + 0.5) * invG;
            const ex1 = (c + 1.5) * invG;
            const ey1 = (r + 0.5 + interp(v1, v2)) * invG;
            const ex2 = (c + 0.5 + interp(v3, v2)) * invG;
            const ey2 = (r + 1.5) * invG;
            const ex3 = (c + 0.5) * invG;
            const ey3 = (r + 0.5 + interp(v0, v3)) * invG;
            const ex = [ex0, ex1, ex2, ex3];
            const ey = [ey0, ey1, ey2, ey3];
            for (let k = 0; k < pairs.length; k++) {
              const eA = pairs[k][0];
              const eB = pairs[k][1];
              contourSegs.push(ex[eA], ey[eA], ex[eB], ey[eB]);
            }
          }
        }
        st.dirtyBoundary = false;
      }

      function computeLayout(w, hgt) {
        const padX = clamp(Math.round(w * 0.022), 14, 24);
        const stacked = w < 680;
        let leftRect, rightRect, divLine;
        if (!stacked) {
          const gap = clamp(Math.round(w * 0.028), 18, 28);
          const availW = Math.max(240, w - padX * 2 - gap);
          const leftW = Math.round(availW * 0.48);
          const rightW = availW - leftW;
          // 为引擎右上角悬浮 .rll-metrics 与左下角悬浮 .rll-formula 预留安全区
          const leftTop = w < 1020 ? 64 : 16;
          const rightTop = w < 780 ? 102 : 64;
          const leftBottom = 58;
          const rightBottom = w < 1060 ? 58 : 16;
          leftRect = { x: padX, y: leftTop, w: leftW, h: Math.max(180, hgt - leftTop - leftBottom) };
          rightRect = { x: padX + leftW + gap, y: rightTop, w: rightW, h: Math.max(220, hgt - rightTop - rightBottom) };
          const divTop = Math.min(leftTop, rightTop) + 2;
          const divBot = hgt - Math.min(leftBottom, rightBottom) - 2;
          divLine = { x: padX + leftW + Math.round(gap * 0.5), y1: divTop, y2: divBot };
        } else {
          const gap = 14;
          const topSafe = w < 520 ? 106 : 66;
          const botSafe = 58;
          const availW = Math.max(200, w - padX * 2);
          const availH = Math.max(280, hgt - topSafe - botSafe - gap);
          const topH = Math.round(availH * 0.44);
          leftRect = { x: padX, y: topSafe, w: availW, h: topH };
          rightRect = { x: padX, y: topSafe + topH + gap, w: availW, h: availH - topH };
          divLine = null;
        }

        // 左侧正方形决策边界区域（保持 1:1 几何比例）
        const leftHead = 22;
        const leftFoot = 24;
        const axisL = 22;
        const axisB = 18;
        const maxPlotW = Math.max(110, leftRect.w - axisL - 4);
        const maxPlotH = Math.max(110, leftRect.h - leftHead - leftFoot - axisB);
        const plotSize = Math.floor(Math.min(maxPlotW, maxPlotH));
        const plotX = leftRect.x + axisL + Math.floor((maxPlotW - plotSize) * 0.5);
        const plotY = leftRect.y + leftHead + Math.floor((maxPlotH - plotSize) * 0.5);

        // 右侧三段开放式纵排布局（仅用细发丝线分隔）
        const secGap = clamp(Math.round(rightRect.h * 0.026), 10, 18);
        const usableRH = rightRect.h - secGap * 2;
        const gridH = Math.round(usableRH * 0.43);
        const svdH = Math.round(usableRH * 0.27);
        const timeH = usableRH - gridH - svdH;

        const gridSec = { x: rightRect.x, y: rightRect.y, w: rightRect.w, h: gridH };
        const svdSec = { x: rightRect.x, y: gridSec.y + gridH + secGap, w: rightRect.w, h: svdH };
        const timeSec = { x: rightRect.x, y: svdSec.y + svdH + secGap, w: rightRect.w, h: timeH };

        // 4x4 神经元瓦片矩形
        const gHead = 21;
        const tileGap = clamp(Math.round(Math.min(gridSec.w, gridSec.h) * 0.022), 5, 8);
        const tw = (gridSec.w - tileGap * 3) / 4;
        const th = Math.max(22, (gridSec.h - gHead - tileGap * 3) / 4);
        for (let i = 0; i < H; i++) {
          const r = Math.floor(i / 4);
          const c = i % 4;
          tileRects[i] = {
            x: gridSec.x + c * (tw + tileGap),
            y: gridSec.y + gHead + r * (th + tileGap),
            w: tw,
            h: th
          };
        }

        layout = {
          w, h: hgt, pad: padX, stacked, leftRect, rightRect, divLine,
          plot: { x: plotX, y: plotY, s: plotSize },
          leftHead, leftFoot,
          gridSec, svdSec, timeSec, gHead, secGap
        };
      }

      function hitTestTile(x, y) {
        for (let i = 0; i < H; i++) {
          const r = tileRects[i];
          if (r && x >= r.x && x <= r.x + r.w && y >= r.y && y <= r.y + r.h) {
            return i;
          }
        }
        return -1;
      }

      function updateFormula() {
        if (typeof h.setFormula === "function") {
          h.setFormula(METHOD_FORMULAS[st.method] || METHOD_FORMULAS.sgd);
        }
      }

      function buildHintText() {
        const inspect = hoveredNeuron >= 0 ? hoveredNeuron : pinnedNeuron;
        if (inspect >= 0) {
          const name = padNeuron(inspect);
          const prefix = pinnedNeuron === inspect && hoveredNeuron !== inspect ? "已固定 " : "查看 ";
          const ac = st.activeCount[inspect];
          const pct = ((ac / M) * 100).toFixed(1);
          const uStr = st.util[inspect].toFixed(2);
          const vStr = fmtSigned(st.v[inspect], 2);
          const tail = pinnedNeuron === inspect ? " 再次点击或按 Esc 取消固定。" : " 点击该瓦片可固定超平面。";
          if (ac === 0) {
            return prefix + name + "（死区，0/" + M + " 样本活跃，效用 $u = " + uStr + "$，出权 $v = " + vStr + "$）。该单元在全部样本上输出恒为 0，梯度恒为 0。" + tail;
          }
          const lnNote = st.method === "upgd" ? " 细虚线为归一化前 $z = 0$，实线与阴影对应层归一化后 $\\tilde{z} = 0$。" : " 阴影斜线侧为 $z \\le 0$ 死区，箭头指向 $z > 0$ 激活方向。";
          return prefix + name + "（" + ac + "/" + M + " 样本活跃，" + pct + "%，效用 $u = " + uStr + "$，出权 $v = " + vStr + "$）。" + lnNote + tail;
        }
        if (st.method === "sp") {
          return "Shrink & Perturb 每步施加温和权重收缩，并在任务切换时按 0.78 收缩权重并注入高斯扰动，抑制范数增长并重新激活部分失活单元。悬停右侧单元可查看超平面。";
        }
        if (st.method === "cbp") {
          return "CBP 持续追踪贡献效用 $u_i$，每 20 步优先替换完全休眠单元或最低效用成熟单元：按 He 分布重抽输入权重并置出权 $v_i = 0$（绿环标注新生单元）。";
        }
        if (st.method === "upgd") {
          return "LN + UPGD 在 ReLU 前执行逐样本精确层归一化，并按算法 22.5 以门控系数 $(1 - \\bar{u}_j) > 0.2689$ 同步调节梯度与扰动，当前最小门控 " + st.minGate.toFixed(4) + "。";
        }
        return "悬停或点击右侧任意 ReLU 单元，可在左侧查看其真实超平面与死区半空间。标准 SGD 无维护机制，持续切换任务后部分单元会落入全样本零梯度区。";
      }

      function updateHint(force) {
        if (typeof h.setHint !== "function") return;
        const inspect = hoveredNeuron >= 0 ? hoveredNeuron : pinnedNeuron;
        const key = st.method + "|" + inspect + "|" + pinnedNeuron + "|" + (inspect >= 0 ? st.activeCount[inspect] : Math.floor(st.step / 30));
        if (!force && key === lastHintKey) return;
        lastHintKey = key;
        h.setHint(buildHintText());
      }

      function updateMetrics(force) {
        if (typeof h.setMetrics !== "function") return;
        if (!force && !st.dirtyMetrics && Math.abs(st.step - lastMetricsStep) < 5) return;
        st.dirtyMetrics = false;
        lastMetricsStep = st.step;

        const accPct = (st.acc * 100).toFixed(1) + "%";
        const accTone = st.acc >= 0.9 ? "green" : st.acc >= 0.75 ? "brand" : st.acc >= 0.6 ? "gold" : "red";
        const accColor = accTone === "green" ? P.green : accTone === "brand" ? P.brand : accTone === "gold" ? P.gold : P.red;

        const deadTone = st.deadCount === 0 ? "green" : st.deadCount <= 4 ? "gold" : "red";
        const deadColor = deadTone === "green" ? P.green : deadTone === "gold" ? P.gold : P.red;

        const srTone = st.srank >= 7 ? "teal" : st.srank >= 4 ? "brand" : "red";
        const srColor = srTone === "teal" ? P.teal : srTone === "brand" ? P.brand : P.red;

        const normTone = st.wNorm <= 10 ? "muted" : st.wNorm <= 16 ? "gold" : "red";
        const normColor = normTone === "muted" ? P.muted : normTone === "gold" ? P.gold : P.red;

        h.setMetrics([
          { label: "步数", value: String(st.step), tone: "muted" },
          { label: "当前准确率", value: accPct, color: accColor, tone: accTone },
          { label: "真死神经元", value: st.deadCount + " / " + H, color: deadColor, tone: deadTone },
          { label: "有效秩 srank", value: st.srank + " / " + H, color: srColor, tone: srTone },
          { label: "权重范数 ‖W‖_F", value: st.wNorm.toFixed(2), color: normColor, tone: normTone }
        ]);
      }

      function syncCursor() {
        if (!canvas || !canvas.style) return;
        const next = hoveredNeuron >= 0 ? "pointer" : "";
        if (next !== lastCursor) {
          canvas.style.cursor = next;
          lastCursor = next;
        }
      }

      /* ---------- 渲染：左侧 2D 决策边界 ---------- */
      function renderLeft(ctx) {
        const L = layout;
        const px = L.plot.x;
        const py = L.plot.y;
        const ps = L.plot.s;
        const span = DOMAIN * 2.0;

        function toX(x1) { return px + ((x1 + DOMAIN) / span) * ps; }
        function toY(x2) { return py + ((DOMAIN - x2) / span) * ps; }

        // 顶部简洁标题行
        ctx.font = "600 12.5px " + FONT_SANS;
        ctx.fillStyle = P.navy;
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        const headY = py - 12;
        ctx.fillText(ps >= 280 ? "二维决策边界  [-1.5, 1.5]²" : "二维决策边界", px, headY);

        ctx.font = "500 11px " + FONT_SANS;
        ctx.fillStyle = P.subtle;
        ctx.textAlign = "right";
        const progText = autoSwitch
          ? "本任务 " + st.stepsInTask + " / " + SWITCH_EVERY + " 步"
          : "本任务已训练 " + st.stepsInTask + " 步";
        ctx.fillText(progText, px + ps, headY);

        // 离屏概率场双线性平滑绘制
        ctx.save();
        ctx.beginPath();
        ctx.rect(px, py, ps, ps);
        ctx.clip();

        if (offCanvas) {
          ctx.imageSmoothingEnabled = true;
          ctx.imageSmoothingQuality = "high";
          ctx.drawImage(offCanvas, px, py, ps, ps);
        } else {
          ctx.fillStyle = "#F8FAFC";
          ctx.fillRect(px, py, ps, ps);
        }

        // 坐标原点参考十字虚线
        ctx.save();
        ctx.strokeStyle = "rgba(15, 23, 42, 0.14)";
        ctx.lineWidth = 1;
        ctx.setLineDash([4, 4]);
        const zx = Math.round(toX(0)) + 0.5;
        const zy = Math.round(toY(0)) + 0.5;
        ctx.beginPath();
        ctx.moveTo(zx, py);
        ctx.lineTo(zx, py + ps);
        ctx.moveTo(px, zy);
        ctx.lineTo(px + ps, zy);
        ctx.stroke();
        ctx.restore();

        // 精确 y_hat = 0.50 白色等值线（配极淡深色描边增强对比度）
        if (contourSegs.length > 0) {
          ctx.beginPath();
          for (let i = 0; i < contourSegs.length; i += 4) {
            ctx.moveTo(px + contourSegs[i] * ps, py + contourSegs[i + 1] * ps);
            ctx.lineTo(px + contourSegs[i + 2] * ps, py + contourSegs[i + 3] * ps);
          }
          ctx.lineCap = "round";
          ctx.lineJoin = "round";
          ctx.strokeStyle = "rgba(15, 23, 42, 0.24)";
          ctx.lineWidth = 3.6;
          ctx.stroke();
          ctx.strokeStyle = "#FFFFFF";
          ctx.lineWidth = 1.9;
          ctx.stroke();
        }

        // 若悬停或固定了某个隐藏单元，绘制其真实死区半平面阴影
        const inspect = hoveredNeuron >= 0 ? hoveredNeuron : pinnedNeuron;
        let boundaryInfo = null;
        if (inspect >= 0) {
          boundaryInfo = sim.getNeuronBoundary(inspect);
          const box = [
            [-DOMAIN, -DOMAIN],
            [DOMAIN, -DOMAIN],
            [DOMAIN, DOMAIN],
            [-DOMAIN, DOMAIN]
          ];
          const deadPoly = clipHalfPlane(box, boundaryInfo.a, boundaryInfo.b, boundaryInfo.c);
          if (deadPoly.length >= 3) {
            ctx.save();
            ctx.beginPath();
            ctx.moveTo(toX(deadPoly[0][0]), toY(deadPoly[0][1]));
            for (let i = 1; i < deadPoly.length; i++) {
              ctx.lineTo(toX(deadPoly[i][0]), toY(deadPoly[i][1]));
            }
            ctx.closePath();
            ctx.fillStyle = "rgba(15, 23, 42, 0.085)";
            ctx.fill();
            ctx.clip();
            ctx.strokeStyle = "rgba(30, 41, 59, 0.22)";
            ctx.lineWidth = 1;
            const stepPx = 10;
            ctx.beginPath();
            for (let d = -ps; d < ps * 2; d += stepPx) {
              ctx.moveTo(px + d, py);
              ctx.lineTo(px + d - ps, py + ps);
            }
            ctx.stroke();
            ctx.restore();
          }
        }

        // 120 个真实样本点
        const xs1 = st.data.xs1;
        const xs2 = st.data.xs2;
        const ys = st.data.ys;
        const ptR = clamp(ps * 0.011, 3.0, 4.4);
        for (let m = 0; m < M; m++) {
          const sx = toX(xs1[m]);
          const sy = toY(xs2[m]);
          const isPos = ys[m] === 1;
          const predPos = st.samplePred[m] >= 0.5;
          const activeForInspect = inspect < 0 || sim.getNeuronSampleActive(inspect, m);

          ctx.save();
          ctx.globalAlpha = activeForInspect ? 0.96 : 0.28;
          ctx.beginPath();
          ctx.arc(sx, sy, ptR, 0, Math.PI * 2);
          ctx.fillStyle = isPos ? "#1D4ED8" : "#D97706";
          ctx.fill();
          ctx.lineWidth = 1.25;
          ctx.strokeStyle = "#FFFFFF";
          ctx.stroke();

          if (inspect < 0 && isPos !== predPos) {
            ctx.beginPath();
            ctx.arc(sx, sy, ptR + 2.3, 0, Math.PI * 2);
            ctx.strokeStyle = "rgba(185, 28, 28, 0.58)";
            ctx.lineWidth = 1.05;
            ctx.stroke();
          }
          ctx.restore();
        }

        // 绘制选中神经元的精确超平面与激活法向箭头
        if (inspect >= 0 && boundaryInfo) {
          if (boundaryInfo.isLN) {
            const rawSeg = intersectLineWithBox(boundaryInfo.rawA, boundaryInfo.rawB, boundaryInfo.rawC, -DOMAIN, DOMAIN);
            if (rawSeg) {
              ctx.save();
              ctx.strokeStyle = "rgba(15, 23, 42, 0.42)";
              ctx.lineWidth = 1.3;
              ctx.setLineDash([4, 4]);
              ctx.beginPath();
              ctx.moveTo(toX(rawSeg[0][0]), toY(rawSeg[0][1]));
              ctx.lineTo(toX(rawSeg[1][0]), toY(rawSeg[1][1]));
              ctx.stroke();
              ctx.restore();
            }
          }
          const seg = intersectLineWithBox(boundaryInfo.a, boundaryInfo.b, boundaryInfo.c, -DOMAIN, DOMAIN);
          const norm = Math.hypot(boundaryInfo.a, boundaryInfo.b);
          if (seg && norm > 1e-9) {
            const xA = toX(seg[0][0]);
            const yA = toY(seg[0][1]);
            const xB = toX(seg[1][0]);
            const yB = toY(seg[1][1]);
            ctx.save();
            ctx.strokeStyle = "#FFFFFF";
            ctx.lineWidth = 4.2;
            ctx.beginPath();
            ctx.moveTo(xA, yA);
            ctx.lineTo(xB, yB);
            ctx.stroke();

            ctx.strokeStyle = P.navy;
            ctx.lineWidth = 2.1;
            ctx.beginPath();
            ctx.moveTo(xA, yA);
            ctx.lineTo(xB, yB);
            ctx.stroke();

            // 激活法向箭头（屏幕 y 轴向下，故法向 y 分量取反）
            const midX = (xA + xB) * 0.5;
            const midY = (yA + yB) * 0.5;
            const nx = boundaryInfo.a / norm;
            const ny = -boundaryInfo.b / norm;
            const arrowLen = clamp(ps * 0.085, 20, 32);
            const tipX = midX + nx * arrowLen;
            const tipY = midY + ny * arrowLen;
            ctx.strokeStyle = P.navy;
            ctx.fillStyle = P.navy;
            ctx.lineWidth = 2.0;
            ctx.beginPath();
            ctx.moveTo(midX, midY);
            ctx.lineTo(tipX, tipY);
            ctx.stroke();

            const headLen = 7.5;
            const ang = Math.atan2(ny, nx);
            ctx.beginPath();
            ctx.moveTo(tipX, tipY);
            ctx.lineTo(tipX - headLen * Math.cos(ang - 0.45), tipY - headLen * Math.sin(ang - 0.45));
            ctx.lineTo(tipX - headLen * Math.cos(ang + 0.45), tipY - headLen * Math.sin(ang + 0.45));
            ctx.closePath();
            ctx.fill();

            const lbl = boundaryInfo.isLN ? "z̃ > 0" : "z > 0";
            ctx.font = "600 10.5px " + FONT_SANS;
            const lx = clamp(tipX + nx * 13, px + 24, px + ps - 24);
            const ly = clamp(tipY + ny * 11, py + 24, py + ps - 14);
            const lw = ctx.measureText(lbl).width + 8;
            roundRectPath(ctx, lx - lw * 0.5, ly - 8, lw, 16, 4);
            ctx.fillStyle = "rgba(255, 255, 255, 0.90)";
            ctx.fill();
            ctx.fillStyle = P.navy;
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(lbl, lx, ly);
            ctx.restore();
          } else {
            // 超平面已完全移出 [-1.5, 1.5]^2
            const centerVal = boundaryInfo.c;
            const note = centerVal <= 0
              ? padNeuron(inspect) + " 超平面位于区域外（全区死区，梯度恒为 0）"
              : padNeuron(inspect) + " 超平面位于区域外（全区激活，处于线性区）";
            ctx.save();
            ctx.font = "600 11px " + FONT_SANS;
            const nw = Math.min(ps - 24, ctx.measureText(note).width + 18);
            const nx0 = px + (ps - nw) * 0.5;
            const ny0 = py + ps - 36;
            roundRectPath(ctx, nx0, ny0, nw, 24, 5);
            ctx.fillStyle = "rgba(15, 23, 42, 0.84)";
            ctx.fill();
            ctx.fillStyle = "#F8FAFC";
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(note, px + ps * 0.5, ny0 + 12, nw - 10);
            ctx.restore();
          }
        }

        // 左上角轻量化任务标签
        const kind = st.taskIdx % 4;
        const cycle = Math.floor(st.taskIdx / 4);
        const taskLabelText = "任务 #" + (st.taskIdx + 1) + " · " + TASK_NAMES[kind]
          + (cycle > 0 ? "（第 " + (cycle + 1) + " 轮）" : "");
        ctx.save();
        ctx.font = "600 11.5px " + FONT_SANS;
        const badgeW = Math.min(ps - 18, ctx.measureText(taskLabelText).width + 18);
        roundRectPath(ctx, px + 9, py + 9, badgeW, 24, 5);
        ctx.fillStyle = "rgba(255, 255, 255, 0.88)";
        ctx.fill();
        ctx.strokeStyle = "rgba(15, 23, 42, 0.14)";
        ctx.lineWidth = 1;
        ctx.stroke();
        ctx.fillStyle = P.navy;
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText(taskLabelText, px + 18, py + 21, badgeW - 14);
        ctx.restore();

        // 顶部极细任务切换进度条
        if (autoSwitch) {
          const frac = clamp(st.stepsInTask / SWITCH_EVERY, 0, 1);
          ctx.fillStyle = "rgba(15, 23, 42, 0.08)";
          ctx.fillRect(px, py, ps, 2.5);
          ctx.fillStyle = P.brand;
          ctx.fillRect(px, py, ps * frac, 2.5);
        }

        ctx.restore(); // 结束 plot 裁剪

        // 外框细发丝线
        ctx.strokeStyle = "#CBD5E1";
        ctx.lineWidth = 1;
        ctx.strokeRect(px + 0.5, py + 0.5, ps - 1, ps - 1);

        // 坐标轴刻度 (-1, 0, +1)
        ctx.font = "500 10px " + FONT_SANS;
        ctx.fillStyle = P.subtle;
        const ticks = [-1, 0, 1];
        ctx.textAlign = "center";
        ctx.textBaseline = "top";
        for (let i = 0; i < ticks.length; i++) {
          const tv = ticks[i];
          const tx = toX(tv);
          ctx.fillText(tv === 0 ? "0" : (tv > 0 ? "+1" : "-1"), tx, py + ps + 4);
        }
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        for (let i = 0; i < ticks.length; i++) {
          const tv = ticks[i];
          const ty = toY(tv);
          ctx.fillText(tv === 0 ? "0" : (tv > 0 ? "+1" : "-1"), px - 5, ty);
        }

        // 底部紧凑图例
        const legY = py + ps + 28;
        ctx.font = "500 11px " + FONT_SANS;
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        let cx = px;

        ctx.beginPath();
        ctx.arc(cx + 4, legY, 3.8, 0, Math.PI * 2);
        ctx.fillStyle = "#1D4ED8";
        ctx.fill();
        ctx.fillStyle = P.slate;
        ctx.fillText("y = 1", cx + 12, legY);
        cx += 50;

        ctx.beginPath();
        ctx.arc(cx + 4, legY, 3.8, 0, Math.PI * 2);
        ctx.fillStyle = "#D97706";
        ctx.fill();
        ctx.fillStyle = P.slate;
        ctx.fillText("y = 0", cx + 12, legY);
        cx += 50;

        ctx.strokeStyle = "rgba(15, 23, 42, 0.35)";
        ctx.lineWidth = 3.2;
        ctx.beginPath();
        ctx.moveTo(cx, legY);
        ctx.lineTo(cx + 14, legY);
        ctx.stroke();
        ctx.strokeStyle = "#FFFFFF";
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.moveTo(cx, legY);
        ctx.lineTo(cx + 14, legY);
        ctx.stroke();
        ctx.fillStyle = P.slate;
        ctx.fillText("ŷ = 0.50", cx + 19, legY);

        if (ps >= 300) {
          ctx.textAlign = "right";
          ctx.fillStyle = P.subtle;
          const rInfo = inspect >= 0
            ? padNeuron(inspect) + (st.activeCount[inspect] === 0 ? " · 死区" : " · 活跃 " + Math.round((st.activeCount[inspect] / M) * 100) + "%")
            : "红圈：当前误分类点";
          ctx.fillText(rInfo, px + ps, legY);
        }
      }

      /* ---------- 渲染：右侧上段 4x4 隐藏层神经元网格 ---------- */
      function renderNeuronGrid(ctx) {
        const sec = layout.gridSec;
        const headY = sec.y + 9;
        ctx.font = "600 12.5px " + FONT_SANS;
        ctx.fillStyle = P.navy;
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText("隐藏层 16 个 ReLU 单元", sec.x, headY);

        // 右上微型图例
        ctx.font = "500 10.5px " + FONT_SANS;
        ctx.textAlign = "right";
        ctx.fillStyle = P.subtle;
        let rx = sec.x + sec.w;
        if (sec.w >= 430) {
          const tip = pinnedNeuron >= 0 ? "已固定 " + padNeuron(pinnedNeuron) : "悬停/点击检视超平面";
          ctx.fillText(tip, rx, headY);
          rx -= ctx.measureText(tip).width + 12;
        }
        const swatches = [
          { label: "死区", bg: "#334155", bd: "#1E293B" },
          { label: "低效", bg: "#F1F5F9", bd: "#CBD5E1" },
          { label: "高效", bg: "#DBEAFE", bd: "#1D4ED8" }
        ];
        for (let i = 0; i < swatches.length; i++) {
          const sw = swatches[i];
          ctx.fillStyle = P.subtle;
          ctx.fillText(sw.label, rx, headY);
          rx -= ctx.measureText(sw.label).width + 4;
          roundRectPath(ctx, rx - 9, headY - 4.5, 9, 9, 2);
          ctx.fillStyle = sw.bg;
          ctx.fill();
          ctx.strokeStyle = sw.bd;
          ctx.lineWidth = 1;
          ctx.stroke();
          rx -= 16;
        }

        let maxUtil = 1e-6;
        for (let i = 0; i < H; i++) {
          if (st.util[i] > maxUtil) maxUtil = st.util[i];
        }

        for (let i = 0; i < H; i++) {
          const r = tileRects[i];
          const ac = st.activeCount[i];
          const actFrac = ac / M;
          const isDead = ac === 0;
          const uNorm = clamp(st.util[i] / maxUtil, 0, 1);
          const isHover = hoveredNeuron === i;
          const isPinned = pinnedNeuron === i;
          const fl = st.flash[i];

          let fill, border, idxColor, valColor, actBarColor, utilBarColor;
          if (isDead) {
            fill = "#334155";
            border = "#1E293B";
            idxColor = "#E2E8F0";
            valColor = "#CBD5E1";
            actBarColor = "#64748B";
            utilBarColor = "#64748B";
          } else if (uNorm >= 0.45) {
            const t = clamp((uNorm - 0.45) / 0.55, 0, 1);
            const rr = Math.round(235 + (214 - 235) * t);
            const gg = Math.round(244 + (232 - 244) * t);
            const bb = Math.round(255 + (254 - 255) * t);
            fill = "rgb(" + rr + "," + gg + "," + bb + ")";
            border = "#2563EB";
            idxColor = "#1E3A8A";
            valColor = "#1D4ED8";
            actBarColor = "#1D4ED8";
            utilBarColor = "#0F766E";
          } else if (uNorm >= 0.16) {
            fill = "#F8FAFC";
            border = "#93C5FD";
            idxColor = P.navy;
            valColor = P.slate;
            actBarColor = "#3B82F6";
            utilBarColor = "#14B8A6";
          } else {
            fill = "#F1F5F9";
            border = "#CBD5E1";
            idxColor = P.slate;
            valColor = P.subtle;
            actBarColor = "#64748B";
            utilBarColor = "#94A3B8";
          }

          roundRectPath(ctx, r.x, r.y, r.w, r.h, 6);
          ctx.fillStyle = fill;
          ctx.fill();
          ctx.lineWidth = isPinned ? 2.2 : isHover ? 1.8 : 1.0;
          ctx.strokeStyle = isPinned || isHover ? P.navy : border;
          ctx.stroke();

          // CBP 再生脉冲绿环
          if (fl > 0) {
            const alpha = clamp(fl / 1.15, 0, 1);
            const pulse = 1.5 + (1.0 - alpha) * 4.0 + Math.sin(elapsed * 18) * 0.6;
            ctx.save();
            roundRectPath(ctx, r.x - pulse, r.y - pulse, r.w + pulse * 2, r.h + pulse * 2, 7.5);
            ctx.strokeStyle = "rgba(22, 163, 74, " + (alpha * 0.92).toFixed(3) + ")";
            ctx.lineWidth = 2.4;
            ctx.stroke();
            ctx.restore();
          }

          const padX = Math.max(5, Math.min(8, r.w * 0.08));
          const padY = Math.max(4, Math.min(7, r.h * 0.14));
          const topY = r.y + padY + 5;

          // 左上：单元编号 + 固定标记/出权极性小点
          ctx.font = "600 10.5px " + FONT_SANS;
          ctx.fillStyle = idxColor;
          ctx.textAlign = "left";
          ctx.textBaseline = "middle";
          ctx.fillText(padNeuron(i), r.x + padX, topY);

          if (isPinned) {
            ctx.beginPath();
            ctx.arc(r.x + padX + 24, topY, 2.6, 0, Math.PI * 2);
            ctx.fillStyle = isDead ? "#F8FAFC" : P.navy;
            ctx.fill();
          }

          // 右上：活跃比例或“死区”/“新生”标注
          ctx.textAlign = "right";
          if (fl > 0.55) {
            ctx.font = "700 10px " + FONT_SANS;
            ctx.fillStyle = P.green;
            ctx.fillText("新生", r.x + r.w - padX, topY);
          } else if (isDead) {
            ctx.font = "700 10px " + FONT_SANS;
            ctx.fillStyle = "#F8FAFC";
            ctx.fillText("死区", r.x + r.w - padX, topY);
          } else {
            ctx.font = "500 10px " + FONT_SANS;
            ctx.fillStyle = valColor;
            ctx.fillText(Math.round(actFrac * 100) + "%", r.x + r.w - padX, topY);
          }

          // 活跃率与效用双微型进度条
          const barW = Math.max(12, r.w - padX * 2);
          const barH = r.h >= 44 ? 4.2 : 3.2;
          const compact = r.h < 38;
          const actY = compact ? r.y + r.h - padY - barH * 2 - 2.5 : r.y + r.h - padY - barH * 2 - 5.5;
          const utilY = actY + barH + (compact ? 2.5 : 4.5);

          roundRectPath(ctx, r.x + padX, actY, barW, barH, barH * 0.5);
          ctx.fillStyle = isDead ? "rgba(15, 23, 42, 0.45)" : "rgba(15, 23, 42, 0.09)";
          ctx.fill();
          if (actFrac > 0) {
            roundRectPath(ctx, r.x + padX, actY, Math.max(2, barW * actFrac), barH, barH * 0.5);
            ctx.fillStyle = actBarColor;
            ctx.fill();
          }

          roundRectPath(ctx, r.x + padX, utilY, barW, barH * 0.85, barH * 0.4);
          ctx.fillStyle = isDead ? "rgba(15, 23, 42, 0.45)" : "rgba(15, 23, 42, 0.08)";
          ctx.fill();
          if (uNorm > 0.005) {
            roundRectPath(ctx, r.x + padX, utilY, Math.max(2, barW * uNorm), barH * 0.85, barH * 0.4);
            ctx.fillStyle = utilBarColor;
            ctx.fill();
          }

          if (r.h >= 54 && r.w >= 72) {
            ctx.font = "500 9.5px " + FONT_SANS;
            ctx.fillStyle = isDead ? "#94A3B8" : P.subtle;
            ctx.textAlign = "left";
            ctx.textBaseline = "bottom";
            ctx.fillText("u " + st.util[i].toFixed(2), r.x + padX, actY - 2);
            ctx.textAlign = "right";
            ctx.fillText("v " + fmtSigned(st.v[i], 1), r.x + r.w - padX, actY - 2);
          }
        }
      }

      /* ---------- 渲染：右侧中段 Jacobi SVD 奇异值谱 ---------- */
      function renderSvdSpectrum(ctx) {
        const sec = layout.svdSec;
        const headY = sec.y + 9;
        ctx.font = "600 12px " + FONT_SANS;
        ctx.fillStyle = P.navy;
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText(sec.w >= 410 ? "特征矩阵 Φ 奇异值谱（Jacobi SVD）" : "Φ 奇异值谱（Jacobi SVD）", sec.x, headY);

        ctx.font = "500 11px " + FONT_SANS;
        ctx.fillStyle = P.slate;
        ctx.textAlign = "right";
        ctx.fillText("srank₀.₀₅ = " + st.srank + "  ·  ‖W‖_F = " + st.wNorm.toFixed(2), sec.x + sec.w, headY);

        const padL = 30;
        const padR = 6;
        const padT = 22;
        const padB = 16;
        const cw = Math.max(80, sec.w - padL - padR);
        const ch = Math.max(36, sec.h - padT - padB);
        const cx = sec.x + padL;
        const cy = sec.y + padT;

        // 极淡底线与中线
        ctx.strokeStyle = "#F1F5F9";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(cx, cy + ch * 0.5);
        ctx.lineTo(cx + cw, cy + ch * 0.5);
        ctx.moveTo(cx, cy);
        ctx.lineTo(cx + cw, cy);
        ctx.stroke();

        ctx.strokeStyle = "#CBD5E1";
        ctx.beginPath();
        ctx.moveTo(cx, cy + ch + 0.5);
        ctx.lineTo(cx + cw, cy + ch + 0.5);
        ctx.stroke();

        const sMax = Math.max(1e-6, st.sigma[0]);
        ctx.font = "500 9.5px " + FONT_SANS;
        ctx.fillStyle = P.subtle;
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        ctx.fillText(st.srank > 0 ? st.sigma[0].toFixed(2) : "0", cx - 5, cy + 4);
        ctx.fillText("0", cx - 5, cy + ch);

        if (st.srank === 0) {
          ctx.font = "500 11px " + FONT_SANS;
          ctx.fillStyle = P.subtle;
          ctx.textAlign = "center";
          ctx.fillText("全隐层休眠（Φ = 0，srank = 0）", cx + cw * 0.5, cy + ch * 0.5);
        } else {
          const slot = cw / H;
          const bw = Math.max(4, slot * 0.68);
          const boff = (slot - bw) * 0.5;
          for (let i = 0; i < H; i++) {
            const frac = clamp(st.sigma[i] / sMax, 0, 1);
            const bh = Math.max(frac > 0.002 ? 1.5 : 0, frac * ch);
            const bx = cx + i * slot + boff;
            const by = cy + ch - bh;
            if (i < st.srank) {
              const t = st.srank > 1 ? i / (st.srank - 1) : 0;
              const rr = Math.round(30 + (59 - 30) * t);
              const gg = Math.round(64 + (130 - 64) * t);
              const bb = Math.round(175 + (246 - 175) * t);
              ctx.fillStyle = "rgb(" + rr + "," + gg + "," + bb + ")";
            } else {
              ctx.fillStyle = "#CBD5E1";
            }
            if (bh > 0) {
              ctx.fillRect(bx, by, bw, bh);
            }
          }

          // srank_0.05 截断竖虚线
          const cutIdx = Math.min(H, st.srank);
          const cutX = cx + cutIdx * slot;
          ctx.save();
          ctx.strokeStyle = P.gold;
          ctx.lineWidth = 1.4;
          ctx.setLineDash([3, 3]);
          ctx.beginPath();
          ctx.moveTo(cutX, cy - 2);
          ctx.lineTo(cutX, cy + ch);
          ctx.stroke();
          ctx.restore();

          const cutLbl = "srank=" + st.srank + " (95%)";
          ctx.font = "600 10px " + FONT_SANS;
          ctx.fillStyle = P.gold;
          const alignRight = cutX > cx + cw - 72;
          ctx.textAlign = alignRight ? "right" : "left";
          ctx.textBaseline = "top";
          ctx.fillText(cutLbl, alignRight ? cutX - 4 : cutX + 4, cy + 1);
        }

        // x 轴奇异值序号
        ctx.font = "500 9.5px " + FONT_SANS;
        ctx.fillStyle = P.subtle;
        ctx.textAlign = "center";
        ctx.textBaseline = "top";
        const slot = cw / H;
        const marks = [1, 4, 8, 12, 16];
        for (let i = 0; i < marks.length; i++) {
          const idx = marks[i];
          ctx.fillText(String(idx), cx + (idx - 0.5) * slot, cy + ch + 3);
        }
      }

      /* ---------- 渲染：右侧下段 多任务准确率与休眠率轨迹 ---------- */
      function renderTimeline(ctx) {
        const sec = layout.timeSec;
        const headY = sec.y + 9;
        ctx.font = "600 12px " + FONT_SANS;
        ctx.fillStyle = P.navy;
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText("多任务准确率与休眠比例轨迹", sec.x, headY);

        // 右上紧凑图例
        ctx.font = "500 10.5px " + FONT_SANS;
        ctx.textAlign = "right";
        let rx = sec.x + sec.w;
        const items = [
          { label: "休眠率", color: P.red, dash: false },
          { label: "准确率", color: P.brand, dash: false }
        ];
        if (sec.w >= 340) {
          items.unshift({ label: "切换", color: "#94A3B8", dash: true });
        }
        for (let i = 0; i < items.length; i++) {
          const it = items[i];
          ctx.fillStyle = P.subtle;
          ctx.fillText(it.label, rx, headY);
          rx -= ctx.measureText(it.label).width + 4;
          ctx.save();
          ctx.strokeStyle = it.color;
          ctx.lineWidth = it.dash ? 1.2 : 2.0;
          if (it.dash) ctx.setLineDash([2.5, 2.5]);
          ctx.beginPath();
          ctx.moveTo(rx - 13, headY);
          ctx.lineTo(rx, headY);
          ctx.stroke();
          ctx.restore();
          rx -= 21;
        }

        const padL = 30;
        const padR = 8;
        const padT = 22;
        const padB = 16;
        const cw = Math.max(80, sec.w - padL - padR);
        const ch = Math.max(40, sec.h - padT - padB);
        const cx = sec.x + padL;
        const cy = sec.y + padT;

        // 水平参考网格 (0%, 50%, 100%)
        const yTicks = [0, 0.5, 1];
        ctx.font = "500 9.5px " + FONT_SANS;
        ctx.fillStyle = P.subtle;
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        for (let i = 0; i < yTicks.length; i++) {
          const frac = yTicks[i];
          const yy = cy + (1 - frac) * ch;
          ctx.save();
          ctx.strokeStyle = frac === 0 ? "#CBD5E1" : "#E5E7EB";
          ctx.lineWidth = 1;
          if (frac === 0.5) ctx.setLineDash([3, 3]);
          ctx.beginPath();
          ctx.moveTo(cx, Math.round(yy) + 0.5);
          ctx.lineTo(cx + cw, Math.round(yy) + 0.5);
          ctx.stroke();
          ctx.restore();
          ctx.fillText(Math.round(frac * 100) + "%", cx - 4, yy);
        }

        const hist = st.history;
        if (hist.length === 0) return;
        const sMin = hist[0].step;
        const sMax = Math.max(sMin + 60, hist[hist.length - 1].step);
        const sSpan = sMax - sMin;
        function sx(step) { return cx + ((step - sMin) / sSpan) * cw; }
        function sy(frac) { return cy + (1 - clamp(frac, 0, 1)) * ch; }

        // 任务切换 / 方法切换竖虚线标记
        for (let i = 0; i < st.markers.length; i++) {
          const mk = st.markers[i];
          if (mk.step < sMin || mk.step > sMax) continue;
          const mx = sx(mk.step);
          ctx.save();
          if (mk.kind === "task") {
            ctx.strokeStyle = "rgba(100, 116, 139, 0.5)";
            ctx.lineWidth = 1;
            ctx.setLineDash([3, 3]);
          } else {
            ctx.strokeStyle = "rgba(15, 118, 110, 0.72)";
            ctx.lineWidth = 1.2;
            ctx.setLineDash([2, 2]);
          }
          ctx.beginPath();
          ctx.moveTo(mx, cy);
          ctx.lineTo(mx, cy + ch);
          ctx.stroke();
          ctx.restore();

          if (mx > cx + 8 && mx < cx + cw - 10) {
            ctx.font = "600 9px " + FONT_SANS;
            ctx.fillStyle = mk.kind === "task" ? P.subtle : P.teal;
            ctx.textAlign = "left";
            ctx.textBaseline = "top";
            ctx.fillText(mk.label, mx + 2.5, cy + (mk.kind === "task" ? 1 : 11));
          }
        }

        // 休眠比例浅红填充面积
        ctx.beginPath();
        ctx.moveTo(sx(hist[0].step), cy + ch);
        for (let i = 0; i < hist.length; i++) {
          ctx.lineTo(sx(hist[i].step), sy(hist[i].deadFrac));
        }
        ctx.lineTo(sx(hist[hist.length - 1].step), cy + ch);
        ctx.closePath();
        ctx.fillStyle = "rgba(185, 28, 28, 0.08)";
        ctx.fill();

        // 休眠比例折线
        ctx.beginPath();
        for (let i = 0; i < hist.length; i++) {
          const x = sx(hist[i].step);
          const y = sy(hist[i].deadFrac);
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.strokeStyle = P.red;
        ctx.lineWidth = 1.6;
        ctx.lineJoin = "round";
        ctx.stroke();

        // 准确率折线
        ctx.beginPath();
        for (let i = 0; i < hist.length; i++) {
          const x = sx(hist[i].step);
          const y = sy(hist[i].acc);
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.strokeStyle = P.brand;
        ctx.lineWidth = 2.1;
        ctx.lineJoin = "round";
        ctx.stroke();

        // x 轴步数刻度
        ctx.font = "500 9.5px " + FONT_SANS;
        ctx.fillStyle = P.subtle;
        ctx.textBaseline = "top";
        ctx.textAlign = "left";
        ctx.fillText(String(sMin), cx, cy + ch + 3);
        ctx.textAlign = "center";
        ctx.fillText(String(Math.round((sMin + sMax) * 0.5)) + " 步", cx + cw * 0.5, cy + ch + 3);
        ctx.textAlign = "right";
        ctx.fillText(String(Math.round(sMax)), cx + cw, cy + ch + 3);
      }

      /* ---------- 初始化与预热 ---------- */
      sim.reset(WARM_START_STEPS, 0);
      computeLayout(viewW, viewH);
      updateFormula();
      updateMetrics(true);
      updateHint(true);

      /* ---------- 生命周期回调 ---------- */
      function resize(w, hgt) {
        if (typeof w === "number" && w > 0) viewW = w;
        if (typeof hgt === "number" && hgt > 0) viewH = hgt;
        computeLayout(viewW, viewH);
      }

      function update(dt) {
        if (destroyed) return;
        const safeDt = clamp(Number(dt) || 0, 0, 0.05);
        elapsed += safeDt;
        for (let i = 0; i < H; i++) {
          if (st.flash[i] > 0) {
            st.flash[i] = Math.max(0, st.flash[i] - safeDt);
          }
        }
        if (!paused) {
          accum += safeDt * STEPS_PER_SEC;
          const stepsToRun = Math.min(8, Math.floor(accum));
          if (stepsToRun > 0) {
            accum -= stepsToRun;
            for (let s = 0; s < stepsToRun; s++) {
              sim.trainStep(false);
              if (autoSwitch && st.stepsInTask >= SWITCH_EVERY) {
                sim.switchTask();
              }
            }
          }
        }
        updateMetrics(false);
        updateHint(false);
      }

      function render(ctx, w, hgt) {
        if (destroyed || !ctx) return;
        const rw = typeof w === "number" && w > 0 ? w : viewW;
        const rh = typeof hgt === "number" && hgt > 0 ? hgt : viewH;
        if (!layout || layout.w !== rw || layout.h !== rh) {
          computeLayout(rw, rh);
        }
        if (st.dirtyBoundary) {
          rebuildBoundary();
        }

        // 纯白学术底色
        ctx.save();
        ctx.fillStyle = P.white;
        ctx.fillRect(0, 0, rw, rh);

        // 极细发丝分隔线
        ctx.strokeStyle = P.rule;
        ctx.lineWidth = 1;
        if (layout.divLine) {
          const dx = layout.divLine.x + 0.5;
          ctx.beginPath();
          ctx.moveTo(dx, layout.divLine.y1);
          ctx.lineTo(dx, layout.divLine.y2);
          ctx.stroke();
        }
        const dy1 = Math.round(layout.gridSec.y + layout.gridSec.h + layout.secGap * 0.5) + 0.5;
        const dy2 = Math.round(layout.svdSec.y + layout.svdSec.h + layout.secGap * 0.5) + 0.5;
        ctx.beginPath();
        ctx.moveTo(layout.rightRect.x, dy1);
        ctx.lineTo(layout.rightRect.x + layout.rightRect.w, dy1);
        ctx.moveTo(layout.rightRect.x, dy2);
        ctx.lineTo(layout.rightRect.x + layout.rightRect.w, dy2);
        ctx.stroke();

        renderLeft(ctx);
        renderNeuronGrid(ctx);
        renderSvdSpectrum(ctx);
        renderTimeline(ctx);
        ctx.restore();
      }

      function onAction(id) {
        if (id === "nextTask") {
          sim.switchTask();
          updateMetrics(true);
          updateHint(true);
        } else if (id === "reset") {
          accum = 0;
          pinnedNeuron = -1;
          hoveredNeuron = -1;
          st.resetCount++;
          sim.reset(0, 0);
          syncCursor();
          updateFormula();
          updateMetrics(true);
          updateHint(true);
        }
      }

      function onParam(id, value) {
        if (id === "method") {
          const next = String(value);
          if (METHOD_FORMULAS[next]) {
            sim.setMethod(next, true);
            updateFormula();
            updateMetrics(true);
            updateHint(true);
          }
        } else if (id === "lr") {
          const num = Number(value);
          if (isFinite(num)) st.lr = clamp(num, 0.02, 0.35);
        } else if (id === "autoSwitch") {
          const next = Boolean(value);
          if (next && !autoSwitch && st.stepsInTask >= SWITCH_EVERY) {
            st.stepsInTask = 0;
          }
          autoSwitch = next;
        } else if (id === "paused") {
          paused = Boolean(value);
          accum = 0;
        }
      }

      function onPointer(arg1, arg2, arg3) {
        let type = "";
        let px = -1;
        let py = -1;
        if (typeof arg1 === "string") {
          type = arg1;
          px = Number(arg2);
          py = Number(arg3);
        } else if (arg1 && typeof arg1 === "object") {
          type = String(arg1.type || "");
          if (typeof arg1.x === "number" && typeof arg1.y === "number") {
            px = arg1.x;
            py = arg1.y;
          } else if (typeof arg1.clientX === "number" && canvas && typeof canvas.getBoundingClientRect === "function") {
            const rect = canvas.getBoundingClientRect();
            px = arg1.clientX - rect.left;
            py = arg1.clientY - rect.top;
          }
        }
        const normType = type.toLowerCase();
        if (normType === "leave" || normType === "pointerleave" || normType === "pointerout" || normType === "mouseout") {
          downHandled = false;
          if (hoveredNeuron !== -1) {
            hoveredNeuron = -1;
            syncCursor();
            updateHint(true);
          }
          return;
        }
        if (!isFinite(px) || !isFinite(py)) return;
        const hit = hitTestTile(px, py);
        if (normType === "move" || normType === "pointermove" || normType === "mousemove") {
          if (hit !== hoveredNeuron) {
            hoveredNeuron = hit;
            syncCursor();
            updateHint(true);
          }
        } else if (normType === "down" || normType === "pointerdown" || normType === "mousedown") {
          downHandled = true;
          if (hit >= 0) {
            pinnedNeuron = pinnedNeuron === hit ? -1 : hit;
            hoveredNeuron = hit;
            syncCursor();
            updateHint(true);
          }
        } else if (normType === "click") {
          if (downHandled) {
            downHandled = false;
            return;
          }
          if (hit >= 0) {
            pinnedNeuron = pinnedNeuron === hit ? -1 : hit;
            hoveredNeuron = hit;
            syncCursor();
            updateHint(true);
          }
        }
      }

      function onKey(arg1, arg2, arg3) {
        let key = "";
        let rawEv = null;
        if (typeof arg1 === "string" && (arg1 === "down" || arg1 === "up")) {
          if (arg1 !== "down") return;
          key = String(arg2 || "");
          rawEv = arg3 || null;
        } else if (typeof arg1 === "string") {
          key = arg1;
          rawEv = arg2 || null;
        } else if (arg1 && typeof arg1 === "object") {
          key = String(arg1.key || arg1.code || "");
          rawEv = arg1;
        }
        if (key === "Escape") {
          if (pinnedNeuron !== -1) {
            pinnedNeuron = -1;
            updateHint(true);
          }
        } else if (key === "n" || key === "N") {
          onAction("nextTask");
        } else if (key === "r" || key === "R") {
          onAction("reset");
        } else if (key === " " || key === "Space") {
          const next = !paused;
          paused = next;
          accum = 0;
          writeStore("paused", next);
          if (rawEv && typeof rawEv.preventDefault === "function") {
            rawEv.preventDefault();
          }
        }
      }

      function destroy() {
        destroyed = true;
        if (canvas && canvas.style) canvas.style.cursor = "";
        offCanvas = null;
        offCtx = null;
        offImg = null;
      }

      return {
        resize,
        update,
        render,
        onAction,
        onParam,
        onPointer,
        onKey,
        destroy
      };
    }
  };

  Object.defineProperty(LAB_SPEC, "_createSimulation", {
    value: createSimulation,
    enumerable: false
  });

  if (global.RLLab && typeof global.RLLab.register === "function") {
    global.RLLab.register(LAB_SPEC);
  } else {
    global.__RLLabPending = global.__RLLabPending || [];
    global.__RLLabPending.push(LAB_SPEC);
  }
})(typeof window !== "undefined" ? window : globalThis);
