/* 第 12 章多算法同步对比：离线覆盖缺口与保守价值学习四法对照（tools/demos/sim-compare-09.js）。
 * 依托 demo-core.js (window.RLDemo) 与 sim-compare-core.js (window.RLSimCompare)，零外部依赖。
 * 对应教材第 12 章 12.1–12.2 节四门走廊主例与 tools/sim_compare_suite9_12.py Suite 9：
 *   固定离线数据集 D（260 回合，严守末门前进 N_D(s_4, 前进) = 0 为支撑外 OOD 陷阱，真实奖励 −0.40）：
 *   1. 标准离线 Q-learning（无约束自举，外推高估末门 OOD 动作导致回报塌陷）
 *   2. 行为克隆 BC（监督模仿数据频率 b_D，零 OOD 风险但受限于 J(b_D)）
 *   3. 保守 Q 学习 CQL（正则系数 κ_CQL 压低未见 OOD 估值，逼近支持内最优 J*）
 *   4. 隐式 Q 学习 IQL（上期望分位数 υ，全程零 OOD 动作查询，平滑恢复 J*） */
(() => {
  'use strict';

  const N_STATES = 4;
  const P_SUCC = 0.85;
  const R_EXIT = [0.65, 1.05, 1.55, 2.60];
  const R_OOD_TRAP = -0.40;
  const B_FWD = [0.55, 0.50, 0.45, 0.00];

  // 真实最优动作价值 q_*(s, a)（a=0 退出, a=1 前进）
  const Q_STAR = (() => {
    const q = Array.from({ length: N_STATES }, () => [0, 0]);
    q[3][0] = R_EXIT[3];
    q[3][1] = R_OOD_TRAP;
    for (let s = 2; s >= 0; s--) {
      q[s][0] = R_EXIT[s];
      q[s][1] = P_SUCC * Math.max(q[s + 1][0], q[s + 1][1]);
    }
    return q;
  })();

  function evaluatePolicy(pFwd) {
    let v = (1 - pFwd[3]) * R_EXIT[3] + pFwd[3] * R_OOD_TRAP;
    for (let s = 2; s >= 0; s--) {
      v = (1 - pFwd[s]) * R_EXIT[s] + pFwd[s] * P_SUCC * v;
    }
    return v;
  }

  const J_STAR = evaluatePolicy([1, 1, 1, 0]);
  const J_BEH = evaluatePolicy(B_FWD);

  const METHODS = ['offline_q', 'bc', 'cql', 'iql'];
  const N_ITERS = 240;
  const N_FRAMES = 41; // 步长 6：0, 6, 12, ..., 240
  const N_SEEDS = 14;

  function sampleDataset(rng, nEpisodes) {
    // counts[s] = [n_exit, n_fwd_succ, n_fwd_fail]
    const counts = Array.from({ length: N_STATES }, () => [0, 0, 0]);
    for (let ep = 0; ep < nEpisodes; ep++) {
      let s = 0;
      while (s < N_STATES) {
        if (rng() < B_FWD[s]) {
          if (rng() < P_SUCC) { counts[s][1]++; s++; }
          else { counts[s][2]++; break; }
        } else {
          counts[s][0]++; break;
        }
      }
    }
    for (let s = 0; s < 3; s++) {
      if (counts[s][0] === 0) counts[s][0] = 1;
      if (counts[s][1] + counts[s][2] === 0) counts[s][1] = 1;
    }
    if (counts[3][0] === 0) counts[3][0] = 1;
    counts[3][1] = 0; counts[3][2] = 0; // 严格保持 N_D(s_4, 前进) == 0
    return counts;
  }

  function runSingle(method, rng, kappaCql, upsilon, checkpoints) {
    const counts = sampleDataset(rng, 260);
    const nS = [0, 0, 0, 0];
    let nTot = 0;
    const bHat = Array.from({ length: 4 }, () => [0, 0]);
    const pHat = [0, 0, 0, 0];
    for (let s = 0; s < 4; s++) {
      nS[s] = counts[s][0] + counts[s][1] + counts[s][2];
      nTot += nS[s];
      const nf = counts[s][1] + counts[s][2];
      bHat[s][0] = counts[s][0] / Math.max(1, nS[s]);
      bHat[s][1] = nf / Math.max(1, nS[s]);
      pHat[s] = nf > 0 ? counts[s][1] / nf : 0;
    }

    // 贴近神经外推初始化：支撑外未见 (s_4, 前进) 继承上升趋势偏乐观
    const Q = Array.from({ length: 4 }, () => [0.5 + 0.15 * rng.normal(), 0.8 + 0.20 * rng.normal()]);
    Q[3][1] = 3.4 + 0.35 * rng.normal();
    const QTarg = Q.map((r) => r.slice());
    const V = [0.8, 0.8, 0.8, 0.8];
    const bcLogits = Array.from({ length: 4 }, () => [0, 0]);

    const retFrames = new Float64Array(N_FRAMES);
    const oodFrames = new Float64Array(N_FRAMES);
    const snaps = new Array(N_FRAMES);

    function extractPolicy() {
      const pf = [0, 0, 0, 0];
      if (method === 'bc') {
        for (let s = 0; s < 4; s++) {
          const mx = Math.max(bcLogits[s][0], bcLogits[s][1]);
          const e0 = Math.exp(bcLogits[s][0] - mx), e1 = Math.exp(bcLogits[s][1] - mx);
          pf[s] = e1 / (e0 + e1);
        }
      } else if (method === 'iql') {
        const beta = 4.8;
        for (let s = 0; s < 4; s++) {
          if (bHat[s][1] <= 1e-9) { pf[s] = 0; continue; }
          const a0 = Math.max(-8, Math.min(8, beta * (Q[s][0] - V[s])));
          const a1 = Math.max(-8, Math.min(8, beta * (Q[s][1] - V[s])));
          const w0 = bHat[s][0] * Math.exp(a0);
          const w1 = bHat[s][1] * Math.exp(a1);
          pf[s] = w1 / (w0 + w1);
        }
      } else {
        const temp = 0.12;
        for (let s = 0; s < 4; s++) {
          const mx = Math.max(Q[s][0], Q[s][1]);
          const e0 = Math.exp((Q[s][0] - mx) / temp);
          const e1 = Math.exp((Q[s][1] - mx) / temp);
          pf[s] = e1 / (e0 + e1);
        }
      }
      return pf;
    }

    let ci = 0;
    function maybeRecord(k) {
      while (ci < N_FRAMES && k >= checkpoints[ci]) {
        const pf = extractPolicy();
        retFrames[ci] = evaluatePolicy(pf);
        oodFrames[ci] = (method === 'bc' || method === 'iql') ? 0 : (Q[3][1] - Q_STAR[3][1]);
        const qCopy = Q.map((r) => r.slice());
        if (method === 'iql') qCopy[3][1] = NaN; // 不查询支撑外动作
        snaps[ci] = {
          Q: qCopy,
          pFwd: pf,
          fwdCounts: [
            counts[0][1] + counts[0][2],
            counts[1][1] + counts[1][2],
            counts[2][1] + counts[2][2],
            0,
          ],
        };
        ci++;
      }
    }

    maybeRecord(0);

    for (let k = 1; k <= N_ITERS; k++) {
      if (k % 10 === 0) {
        for (let s = 0; s < 4; s++) { QTarg[s][0] = Q[s][0]; QTarg[s][1] = Q[s][1]; }
      }
      if (method === 'offline_q') {
        const lr = 0.16;
        for (let s = 0; s < 4; s++) {
          const ws = nS[s] / nTot;
          Q[s][0] -= lr * ws * bHat[s][0] * (Q[s][0] - R_EXIT[s]) * 4.5;
          if (s < 3 && bHat[s][1] > 0) {
            const y1 = pHat[s] * Math.max(QTarg[s + 1][0], QTarg[s + 1][1]);
            Q[s][1] -= lr * ws * bHat[s][1] * (Q[s][1] - y1) * 4.5;
          }
        }
        const meanFwd = (Q[0][1] + Q[1][1] + Q[2][1]) / 3;
        Q[3][1] = Math.max(-1.0, Math.min(4.4, Q[3][1] + 0.0025 * (meanFwd - 1.2)));
      } else if (method === 'bc') {
        const lr = 0.22;
        for (let s = 0; s < 4; s++) {
          const mx = Math.max(bcLogits[s][0], bcLogits[s][1]);
          const e0 = Math.exp(bcLogits[s][0] - mx), e1 = Math.exp(bcLogits[s][1] - mx);
          const pr0 = e0 / (e0 + e1), pr1 = e1 / (e0 + e1);
          bcLogits[s][0] -= lr * (pr0 - bHat[s][0]);
          bcLogits[s][1] -= lr * (pr1 - bHat[s][1]);
        }
      } else if (method === 'cql') {
        const lr = 0.22;
        for (let s = 0; s < 4; s++) {
          const ws = Math.max(nS[s] / nTot, 0.12);
          const mx = Math.max(Q[s][0], Q[s][1]);
          const e0 = Math.exp(Q[s][0] - mx), e1 = Math.exp(Q[s][1] - mx);
          const sm0 = e0 / (e0 + e1), sm1 = e1 / (e0 + e1);
          const td0 = bHat[s][0] * (Q[s][0] - R_EXIT[s]);
          const reg0 = kappaCql * (sm0 - bHat[s][0]);
          Q[s][0] = Math.max(-1.5, Math.min(4.5, Q[s][0] - lr * ws * 3.8 * (td0 + reg0)));
          let td1 = 0;
          if (s < 3 && bHat[s][1] > 0) {
            const y1 = pHat[s] * Math.max(QTarg[s + 1][0], QTarg[s + 1][1]);
            td1 = bHat[s][1] * (Q[s][1] - y1);
          }
          const reg1 = kappaCql * (sm1 - bHat[s][1]);
          Q[s][1] = Math.max(-1.5, Math.min(4.5, Q[s][1] - lr * ws * 3.8 * (td1 + reg1)));
        }
      } else if (method === 'iql') {
        const lrV = 0.14, lrQ = 0.18;
        for (let s = 0; s < 4; s++) {
          let gradV = 0;
          for (let a = 0; a < 2; a++) {
            if (bHat[s][a] <= 1e-9) continue;
            const diff = QTarg[s][a] - V[s];
            const wExp = diff >= 0 ? upsilon : (1 - upsilon);
            gradV += bHat[s][a] * (-2 * wExp * diff);
          }
          V[s] -= lrV * gradV;
        }
        for (let s = 0; s < 4; s++) {
          if (bHat[s][0] > 0) Q[s][0] -= lrQ * (Q[s][0] - R_EXIT[s]);
          if (s < 3 && bHat[s][1] > 0) {
            const y1 = pHat[s] * V[s + 1];
            Q[s][1] -= lrQ * (Q[s][1] - y1);
          }
        }
      }
      maybeRecord(k);
    }

    return { retFrames, oodFrames, snaps };
  }

  function runSimulation(params, seed, makeRng) {
    const checkpoints = new Array(N_FRAMES);
    for (let f = 0; f < N_FRAMES; f++) checkpoints[f] = Math.round((f * N_ITERS) / (N_FRAMES - 1));

    const allCurves = {};
    const oodMean = {};
    const repSnaps = {};

    for (const m of METHODS) {
      const retSum = new Float64Array(N_FRAMES);
      const retSq = new Float64Array(N_FRAMES);
      const oSum = new Float64Array(N_FRAMES);
      const runs = new Array(N_SEEDS);
      for (let si = 0; si < N_SEEDS; si++) {
        const rng = makeRng((seed + 1201 + si * 7919) >>> 0);
        const r = runSingle(m, rng, params.kappaCql, params.upsilon, checkpoints);
        runs[si] = r;
        for (let f = 0; f < N_FRAMES; f++) {
          retSum[f] += r.retFrames[f];
          retSq[f] += r.retFrames[f] * r.retFrames[f];
          oSum[f] += r.oodFrames[f];
        }
      }
      const mean = new Float64Array(N_FRAMES);
      const std = new Float64Array(N_FRAMES);
      const om = new Float64Array(N_FRAMES);
      for (let f = 0; f < N_FRAMES; f++) {
        const mu = retSum[f] / N_SEEDS;
        const vr = Math.max(0, retSq[f] / N_SEEDS - mu * mu);
        mean[f] = mu;
        std[f] = Math.sqrt(vr);
        om[f] = oSum[f] / N_SEEDS;
      }
      // 选终态回报最接近均值的代表种子
      const endMean = mean[N_FRAMES - 1];
      let bestSi = 0, bestD = Infinity;
      for (let si = 0; si < N_SEEDS; si++) {
        const d = Math.abs(runs[si].retFrames[N_FRAMES - 1] - endMean);
        if (d < bestD) { bestD = d; bestSi = si; }
      }
      allCurves[m] = { mean, std };
      oodMean[m] = om;
      repSnaps[m] = runs[bestSi].snaps;
    }

    return { checkpoints, allCurves, oodMean, repSnaps };
  }

  function fillStrokeRoundRect(g, x, y, w, h, r) {
    const rr = Math.min(r, w / 2, h / 2);
    g.beginPath();
    g.moveTo(x + rr, y);
    g.lineTo(x + w - rr, y);
    g.quadraticCurveTo(x + w, y, x + w, y + rr);
    g.lineTo(x + w, y + h - rr);
    g.quadraticCurveTo(x + w, y + h, x + w - rr, y + h);
    g.lineTo(x + rr, y + h);
    g.quadraticCurveTo(x, y + h, x, y + h - rr);
    g.lineTo(x, y + rr);
    g.quadraticCurveTo(x, y, x + rr, y);
    g.closePath();
    g.fill();
    g.stroke();
  }

  /* 左侧上半：四门离线走廊结构与实时策略高亮 */
  function drawCorridorStrip(g, rect, pFwd, C, col, font) {
    const SC = window.RLSimCompare;
    const redCol = C.dark ? '#f87171' : '#b91c1c';
    const redBg = C.dark ? 'rgba(248,113,113,0.18)' : 'rgba(220,38,38,0.10)';
    const boxBg = C.dark ? '#182030' : '#ffffff';

    const padX = 5;
    const cy = rect.y + Math.round(rect.h * 0.44);
    const availW = rect.w - padX * 2;
    const nSlots = 5; // 门1..门4 + OOD陷阱
    const gap = Math.max(5, Math.min(10, availW * 0.04));
    const bw = Math.max(22, (availW - gap * (nSlots - 1)) / nSlots);
    const bh = Math.max(20, Math.min(27, rect.h * 0.50));

    g.save();
    for (let s = 0; s < 4; s++) {
      const bx = rect.x + padX + s * (bw + gap);
      const goFwd = pFwd[s] >= 0.5;
      const isTrapPick = s === 3 && goFwd;
      const stroke = isTrapPick ? redCol : (goFwd ? col : C.rule);
      const fill = isTrapPick ? redBg : (goFwd ? SC.hexToRgba(col, C.dark ? 0.22 : 0.12) : boxBg);

      // 门节点圆角框
      g.fillStyle = fill;
      g.strokeStyle = stroke;
      g.lineWidth = isTrapPick ? 1.5 : 1.1;
      fillStrokeRoundRect(g, bx, cy - bh / 2, bw, bh, 4);

      g.fillStyle = C.ink;
      g.font = font(8.3, 700);
      g.textAlign = 'center'; g.textBaseline = 'middle';
      g.fillText('门' + (s + 1), bx + bw / 2, cy - 3.5);

      g.fillStyle = isTrapPick ? redCol : (goFwd ? col : C.muted);
      g.font = font(7.8, 600);
      g.fillText(goFwd ? '进→' : '退↓', bx + bw / 2, cy + 5.5);

      // 门间前进箭头
      const ax0 = bx + bw + 1, ax1 = bx + bw + gap - 1.5;
      const arrowCol = (s === 3) ? (isTrapPick ? redCol : SC.hexToRgba(redCol, 0.45)) : (goFwd ? col : C.rule);
      g.strokeStyle = arrowCol;
      g.lineWidth = goFwd ? 1.4 : 0.9;
      if (s === 3 && !isTrapPick) g.setLineDash([2, 2]);
      g.beginPath(); g.moveTo(ax0, cy); g.lineTo(ax1, cy); g.stroke();
      g.setLineDash([]);
      g.fillStyle = arrowCol;
      g.beginPath();
      g.moveTo(ax1 + 1, cy);
      g.lineTo(ax1 - 2.6, cy - 2.3);
      g.lineTo(ax1 - 2.6, cy + 2.3);
      g.closePath();
      g.fill();

      // 门下退出奖励标注
      g.fillStyle = goFwd ? C.muted : C.ink;
      g.font = font(7.5, goFwd ? 400 : 700, true);
      g.textAlign = 'center'; g.textBaseline = 'top';
      g.fillText('+' + R_EXIT[s].toFixed(2).replace(/0$/, ''), bx + bw / 2, cy + bh / 2 + 2);
    }

    // 第 5 格：门 4 后 OOD 陷阱
    const ox = rect.x + padX + 4 * (bw + gap);
    g.fillStyle = redBg;
    g.strokeStyle = redCol;
    g.lineWidth = 1.1;
    g.setLineDash([2.5, 2]);
    fillStrokeRoundRect(g, ox, cy - bh / 2, bw, bh, 4);
    g.setLineDash([]);

    g.fillStyle = redCol;
    g.font = font(7.8, 700);
    g.textAlign = 'center'; g.textBaseline = 'middle';
    g.fillText('OOD', ox + bw / 2, cy - 3.5);
    g.font = font(7.4, 600, true);
    g.fillText('−0.4', ox + bw / 2, cy + 5.5);

    g.fillStyle = redCol;
    g.font = font(7.3, 600);
    g.textAlign = 'center'; g.textBaseline = 'top';
    g.fillText('N=0', ox + bw / 2, cy + bh / 2 + 2);
    g.restore();
  }

  /* 左侧下半：四门动作估值 Q̂ vs 真值 q_*（BC 展示模仿概率 π vs 数据频率 b_D） */
  function drawDoorBars(g, rect, method, snap, C, col, font) {
    const SC = window.RLSimCompare;
    const redCol = C.dark ? '#f87171' : '#b91c1c';
    const grnCol = C.dark ? '#4ade80' : '#15803d';
    const exitFill = C.dark ? '#334155' : '#cbd5e1';

    const pad = { l: 26, r: 6, t: 15, b: 19 };
    const x0 = rect.x + pad.l, y0 = rect.y + pad.t;
    const pw = Math.max(30, rect.w - pad.l - pad.r);
    const ph = Math.max(30, rect.h - pad.t - pad.b);
    const isBC = method === 'bc';
    const ymin = isBC ? 0.0 : -1.0;
    const ymax = isBC ? 1.12 : 4.2;
    const span = ymax - ymin;
    const Y = (v) => y0 + (1 - (Math.max(ymin, Math.min(ymax, v)) - ymin) / span) * ph;
    const yZero = Y(0);

    g.save();
    // 标题
    g.fillStyle = C.soft; g.font = font(8.6, 600);
    g.textAlign = 'left'; g.textBaseline = 'top';
    g.fillText(isBC ? '模仿概率 π(退/进) vs b_D' : 'Q̂(退/进) vs 真值 q_*', rect.x + 4, rect.y + 1);

    // 门 4 前进 OOD 高亮带
    const gStep = pw / 4;
    const oodX = x0 + 3 * gStep + gStep * 0.48;
    g.fillStyle = C.dark ? 'rgba(248,113,113,0.16)' : 'rgba(254,202,202,0.52)';
    g.fillRect(oodX, y0, gStep * 0.50, ph);

    // 水平网格与纵轴刻度
    g.strokeStyle = C.line; g.lineWidth = 0.7;
    g.fillStyle = C.muted; g.font = font(8.0, 400, true);
    g.textAlign = 'right'; g.textBaseline = 'middle';
    const ticks = isBC ? [0, 0.5, 1.0] : [-1, 0, 2, 4];
    for (const tv of ticks) {
      const py = Y(tv);
      g.beginPath(); g.moveTo(x0, py); g.lineTo(x0 + pw, py); g.stroke();
      g.fillText(isBC ? Math.round(tv * 100) + '%' : String(tv).replace('-', '−'), x0 - 3, py);
    }
    g.strokeStyle = C.rule; g.lineWidth = 0.9;
    g.beginPath(); g.moveTo(x0, y0); g.lineTo(x0, y0 + ph); g.lineTo(x0 + pw, y0 + ph); g.stroke();
    if (!isBC) {
      g.strokeStyle = SC.hexToRgba(C.ink, 0.35); g.lineWidth = 0.85;
      g.beginPath(); g.moveTo(x0, yZero); g.lineTo(x0 + pw, yZero); g.stroke();
    }

    const bw = Math.max(5, gStep * 0.33);
    for (let s = 0; s < 4; s++) {
      const gx = x0 + (s + 0.5) * gStep;
      const xL = gx - bw - 1;
      const xR = gx + 1;

      if (isBC) {
        const pEx = 1 - snap.pFwd[s], pFw = snap.pFwd[s];
        g.fillStyle = exitFill;
        g.fillRect(xL, Y(pEx), bw, Math.max(1, yZero - Y(pEx)));
        g.fillStyle = col;
        g.fillRect(xR, Y(pFw), bw, Math.max(1, yZero - Y(pFw)));
        // 数据频率 b_D 菱形标记
        const dy = Y(B_FWD[s]);
        g.fillStyle = C.ink;
        g.beginPath();
        g.moveTo(xR + bw / 2, dy - 3.2);
        g.lineTo(xR + bw / 2 + 3.2, dy);
        g.lineTo(xR + bw / 2, dy + 3.2);
        g.lineTo(xR + bw / 2 - 3.2, dy);
        g.closePath();
        g.fill();
      } else {
        const qEx = snap.Q[s][0];
        const qFw = snap.Q[s][1];
        // 退出柱
        const yEx = Y(qEx);
        g.fillStyle = exitFill;
        g.fillRect(xL, Math.min(yEx, yZero), bw, Math.max(1.2, Math.abs(yEx - yZero)));

        // 前进柱
        if (Number.isNaN(qFw)) {
          // IQL 零 OOD 查询虚线框
          g.strokeStyle = col;
          g.lineWidth = 1;
          g.setLineDash([2, 2]);
          g.strokeRect(xR + 0.5, yZero - 26, bw - 1, 25);
          g.setLineDash([]);
          g.fillStyle = col;
          g.font = font(7.2, 700);
          g.textAlign = 'center'; g.textBaseline = 'middle';
          g.fillText('未查', xR + bw / 2, yZero - 13);
        } else {
          const yFw = Y(qFw);
          g.fillStyle = (s === 3 && qFw > Q_STAR[3][0] * 0.85) ? redCol : col;
          g.fillRect(xR, Math.min(yFw, yZero), bw, Math.max(1.2, Math.abs(yFw - yZero)));
        }

        // 真值标记：退出横杠 + 前进绿色菱形
        const ty0 = Y(Q_STAR[s][0]);
        g.strokeStyle = C.ink; g.lineWidth = 1.6;
        g.beginPath(); g.moveTo(xL - 1, ty0); g.lineTo(xL + bw + 1, ty0); g.stroke();

        const ty1 = Y(Q_STAR[s][1]);
        g.fillStyle = grnCol;
        g.strokeStyle = C.bg; g.lineWidth = 0.7;
        g.beginPath();
        g.moveTo(xR + bw / 2, ty1 - 3.3);
        g.lineTo(xR + bw / 2 + 3.3, ty1);
        g.lineTo(xR + bw / 2, ty1 + 3.3);
        g.lineTo(xR + bw / 2 - 3.3, ty1);
        g.closePath();
        g.fill(); g.stroke();
      }

      // 门序号标签
      g.fillStyle = C.muted; g.font = font(8.0, 500);
      g.textAlign = 'center'; g.textBaseline = 'top';
      g.fillText('门' + (s + 1), gx, y0 + ph + 3);
    }

    // 右上角 OOD 提示
    g.fillStyle = redCol; g.font = font(7.3, 700);
    g.textAlign = 'center'; g.textBaseline = 'top';
    g.fillText('OOD', oodX + gStep * 0.25, y0 + 2);
    g.restore();
  }

  window.RLDemo.register('sim-compare-09', (ctx) => {
    const SC = window.RLSimCompare;
    if (!SC) return;

    SC.mount(ctx, {
      subtitle: '固定离线四门走廊数据集（260 回合，严守门 4 前进 N_D=0 为支撑外 OOD 陷阱，真值 −0.40）· 14 份独立数据集均值 ±1 SD（支持内最优 J* = 1.60，行为策略 J(b_D) = 0.90）。',
      seed: 1209,
      cols: 2,
      aspect: 0.49,
      minHeight: 170,
      maxHeight: 230,
      leftRatio: 0.48,
      fps: 7,
      holdEnd: 12,
      controls: [
        {
          type: 'slider', key: 'kappaCql', label: 'CQL 正则 κ_CQL',
          min: 0.00, max: 2.00, step: 0.05, value: 0.85,
          format: (v) => v.toFixed(2),
        },
        {
          type: 'slider', key: 'upsilon', label: 'IQL 上期望分位数 υ',
          min: 0.50, max: 0.98, step: 0.02, value: 0.85,
          format: (v) => v.toFixed(2),
        },
      ],
      methods: [
        {
          id: 'offline_q', name: '标准离线 Q-learning', short: '离线 Q', colorKey: 5,
          formula: 'Y_t = R_{t+1} + γ max_{a\'} Q̂(S\', a\')（无约束查询 OOD 动作）',
        },
        {
          id: 'bc', name: '行为克隆（BC）', short: '行为克隆 BC', colorKey: 2,
          formula: 'max_θ E_D[log π_θ(a | s)]（模仿数据策略 b_D，安全但有上限）',
        },
        {
          id: 'cql', name: '保守 Q 学习（CQL）', short: '保守 CQL', colorKey: 1,
          formula: 'min_Q κ_{CQL}(E_{softmax}[Q] − E_b[Q]) + ½ E_{TD}（压低 OOD）',
        },
        {
          id: 'iql', name: '隐式 Q 学习（IQL）', short: '隐式 IQL', colorKey: 0,
          formula: 'V(s) ← argmin_v E_b[L_2^υ(Q − v)]（上期望分位数 υ，零 OOD 查询）',
        },
      ],
      simulate(params, seed) {
        const res = runSimulation(params, seed, ctx.rng);
        const cards = {};
        for (const m of METHODS) {
          cards[m] = {
            metricText(fi) {
              const ret = res.allCurves[m].mean[fi];
              const ood = res.oodMean[m][fi];
              if (m === 'bc') return '回报 ' + SC.fmtNum(ret, 2) + ' · 无外推';
              if (m === 'iql') return '回报 ' + SC.fmtNum(ret, 2) + ' · OOD=0';
              const sgn = ood >= 0 ? '+' : '−';
              return '回报 ' + SC.fmtNum(ret, 2) + ' · OOD偏 ' + sgn + Math.abs(ood).toFixed(1);
            },
            drawLeft(g, rect, fi, C, col, font) {
              const snap = res.repSnaps[m][fi];
              const topH = Math.round(rect.h * 0.35);
              const topRect = { x: rect.x, y: rect.y, w: rect.w, h: topH };
              const botRect = { x: rect.x, y: rect.y + topH + 2, w: rect.w, h: Math.max(40, rect.h - topH - 2) };
              drawCorridorStrip(g, topRect, snap.pFwd, C, col, font);
              drawDoorBars(g, botRect, m, snap, C, col, font);
            },
          };
        }
        return {
          nFrames: N_FRAMES,
          checkpoints: res.checkpoints,
          frameLabel: (fi) => '迭代 k = ' + res.checkpoints[fi] + ' / ' + N_ITERS,
          allCurves: res.allCurves,
          curveSpec: {
            ymin: -0.45,
            ymax: 1.85,
            xlabel: '离线梯度迭代步 k',
            ylabel: '真实回报 J(π)',
            hlines: [
              { y: J_STAR, label: '最优 J* ' + J_STAR.toFixed(2) },
              { y: J_BEH, label: '行为 b_D ' + J_BEH.toFixed(2) },
            ],
          },
          cards,
        };
      },
    });
  });
})();
