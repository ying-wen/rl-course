/* 第 9 章多算法同步对比：致命三元组 Baird 7 星反例与真梯度 / 强调 TD 四法对照（tools/demos/sim-compare-07.js）。
 * 依托 demo-core.js (window.RLDemo) 与 sim-compare-core.js (window.RLSimCompare)，零外部依赖。
 * 对应教材第 9 章 9.4–9.5 节与 tools/sim_compare_suite78.py Suite 7：
 *   1. 半梯度离策略 TD(0)（函数逼近 + 自举 + 离策略 b ≠ π，指数发散）
 *   2. 半梯度同策略 TD(0)（撤去离策略，按 d_π 采样，ρ_t ≡ 1，稳定收敛）
 *   3. TDC 真梯度离策略法（双时间尺度最小化 MSPBE，离策略稳定收敛）
 *   4. 强调时序差分 ETD(0)（稳态强调权 M_t 重加权 d_b 恢复矩阵正定，稳定收敛） */
(() => {
  'use strict';

  // Baird 7 星反例 7×8 线性特征矩阵 X：前 6 态 2w_i + w_8，第 7 态 w_7 + 2w_8；奖励恒 0
  const N_STATES = 7;
  const DIM = 8;
  const X_BAIRD = [
    [2, 0, 0, 0, 0, 0, 0, 1],
    [0, 2, 0, 0, 0, 0, 0, 1],
    [0, 0, 2, 0, 0, 0, 0, 1],
    [0, 0, 0, 2, 0, 0, 0, 1],
    [0, 0, 0, 0, 2, 0, 0, 1],
    [0, 0, 0, 0, 0, 2, 0, 1],
    [0, 0, 0, 0, 0, 0, 1, 2],
  ];
  const W0 = [1, 1, 1, 1, 1, 1, 10, 1];
  const METHODS = ['off_td', 'on_td', 'tdc', 'etd'];
  const TOTAL_STEPS = 2400;
  const N_FRAMES = 41;
  const N_SEEDS = 12;
  const EXPLODE_CAP = 1e5;

  function dotX(s, w) {
    if (s < 6) return 2 * w[s] + w[7];
    return w[6] + 2 * w[7];
  }

  function addScaledX(w, s, scale) {
    if (s < 6) {
      w[s] += 2 * scale;
      w[7] += scale;
    } else {
      w[6] += scale;
      w[7] += 2 * scale;
    }
  }

  function vecNorm(w) {
    let ss = 0;
    for (let i = 0; i < DIM; i++) ss += w[i] * w[i];
    return Math.sqrt(ss);
  }

  function computeRmsve(w) {
    let ss = 0;
    for (let s = 0; s < N_STATES; s++) {
      const v = dotX(s, w);
      ss += v * v;
    }
    return Math.sqrt(ss / N_STATES);
  }

  function clampNorm(w, maxNorm) {
    const n = vecNorm(w);
    if (n > maxNorm) {
      const k = maxNorm / n;
      for (let i = 0; i < DIM; i++) w[i] *= k;
    }
  }

  function fmtCompact(v) {
    if (!Number.isFinite(v)) return '∞';
    if (v >= 1000) return (v / 1000).toFixed(1) + 'k';
    if (v >= 100) return v.toFixed(0);
    if (v >= 10) return v.toFixed(1);
    return v.toFixed(2);
  }

  function runSimulation(params, seed, makeRng) {
    const alpha = params.alpha;
    const gamma = params.gamma;
    const checkpoints = new Array(N_FRAMES);
    for (let f = 0; f < N_FRAMES; f++) {
      checkpoints[f] = Math.round((f * TOTAL_STEPS) / (N_FRAMES - 1));
    }

    // 稳态强调权 M(s) = 7 * m(s)，由 (I - γ P_π^⊤) m = d_b 精确闭式解出
    const mHub = (1 + 6 * gamma) / Math.max(1e-4, 1 - gamma);
    const alphaOff = alpha;
    const alphaOn = Math.min(0.075, 3.0 * alpha);
    const alphaTdc = Math.min(0.006, 0.55 * alpha);
    const betaTdc = Math.min(0.055, 5.5 * alpha);
    const alphaEtd = Math.min(0.016, 0.8 * alpha);

    const rmsveSum = {}, rmsveSq = {}, wnormSum = {};
    const seedFinalRmsve = {}, seedWTrace = {};
    for (const m of METHODS) {
      rmsveSum[m] = new Float64Array(N_FRAMES);
      rmsveSq[m] = new Float64Array(N_FRAMES);
      wnormSum[m] = new Float64Array(N_FRAMES);
      seedFinalRmsve[m] = new Float64Array(N_SEEDS);
      seedWTrace[m] = new Array(N_SEEDS);
    }

    const w = new Float64Array(DIM);
    const vAux = new Float64Array(DIM);

    for (let si = 0; si < N_SEEDS; si++) {
      // 1. 半梯度离策略 TD(0)
      {
        const rng = makeRng((seed + 101 + si * 7919) >>> 0);
        w.set(W0);
        let s = rng.int(N_STATES);
        const trace = new Array(N_FRAMES);
        let ci = 0;
        for (let t = 0; t <= TOTAL_STEPS; t++) {
          while (ci < N_FRAMES && t >= checkpoints[ci]) {
            const rv = computeRmsve(w);
            const wn = vecNorm(w);
            rmsveSum.off_td[ci] += rv;
            rmsveSq.off_td[ci] += rv * rv;
            wnormSum.off_td[ci] += wn;
            trace[ci] = Array.from(w);
            ci++;
          }
          if (t === TOTAL_STEPS) break;
          let s2, rho;
          if (rng() < 1 / 7) { s2 = 6; rho = 7; }
          else { s2 = rng.int(6); rho = 0; }
          if (rho > 0) {
            const delta = gamma * dotX(s2, w) - dotX(s, w);
            addScaledX(w, s, alphaOff * rho * delta);
            clampNorm(w, EXPLODE_CAP);
          }
          s = s2;
        }
        seedFinalRmsve.off_td[si] = computeRmsve(w);
        seedWTrace.off_td[si] = trace;
      }

      // 2. 半梯度同策略 TD(0)（行为=目标 π_ε，ρ_t ≡ 1）
      {
        const rng = makeRng((seed + 211 + si * 7919) >>> 0);
        w.set(W0);
        let s = rng.int(N_STATES);
        const trace = new Array(N_FRAMES);
        let ci = 0;
        for (let t = 0; t <= TOTAL_STEPS; t++) {
          while (ci < N_FRAMES && t >= checkpoints[ci]) {
            const rv = computeRmsve(w);
            const wn = vecNorm(w);
            rmsveSum.on_td[ci] += rv;
            rmsveSq.on_td[ci] += rv * rv;
            wnormSum.on_td[ci] += wn;
            trace[ci] = Array.from(w);
            ci++;
          }
          if (t === TOTAL_STEPS) break;
          const s2 = rng() < 0.5 ? 6 : rng.int(6);
          const delta = gamma * dotX(s2, w) - dotX(s, w);
          addScaledX(w, s, alphaOn * delta);
          s = s2;
        }
        seedFinalRmsve.on_td[si] = computeRmsve(w);
        seedWTrace.on_td[si] = trace;
      }

      // 3. TDC 真梯度离策略法（最小化投影 Bellman 误差 MSPBE）
      {
        const rng = makeRng((seed + 307 + si * 7919) >>> 0);
        w.set(W0);
        vAux.fill(0);
        let s = rng.int(N_STATES);
        const trace = new Array(N_FRAMES);
        let ci = 0;
        for (let t = 0; t <= TOTAL_STEPS; t++) {
          while (ci < N_FRAMES && t >= checkpoints[ci]) {
            const rv = computeRmsve(w);
            const wn = vecNorm(w);
            rmsveSum.tdc[ci] += rv;
            rmsveSq.tdc[ci] += rv * rv;
            wnormSum.tdc[ci] += wn;
            trace[ci] = Array.from(w);
            ci++;
          }
          if (t === TOTAL_STEPS) break;
          let s2, rho;
          if (rng() < 1 / 7) { s2 = 6; rho = 7; }
          else { s2 = rng.int(6); rho = 0; }
          const delta = gamma * dotX(s2, w) - dotX(s, w);
          const xv = dotX(s, vAux);
          if (rho > 0) {
            addScaledX(w, s, alphaTdc * rho * delta);
            addScaledX(w, s2, -alphaTdc * rho * gamma * xv);
            clampNorm(w, EXPLODE_CAP);
          }
          addScaledX(vAux, s, betaTdc * (rho * delta - xv));
          clampNorm(vAux, EXPLODE_CAP);
          s = s2;
        }
        seedFinalRmsve.tdc[si] = computeRmsve(w);
        seedWTrace.tdc[si] = trace;
      }

      // 4. 强调时序差分 ETD(0)（稳态强调权 M(s) 重加权 d_b）
      {
        const rng = makeRng((seed + 409 + si * 7919) >>> 0);
        w.set(W0);
        let s = rng.int(N_STATES);
        const trace = new Array(N_FRAMES);
        let ci = 0;
        for (let t = 0; t <= TOTAL_STEPS; t++) {
          while (ci < N_FRAMES && t >= checkpoints[ci]) {
            const rv = computeRmsve(w);
            const wn = vecNorm(w);
            rmsveSum.etd[ci] += rv;
            rmsveSq.etd[ci] += rv * rv;
            wnormSum.etd[ci] += wn;
            trace[ci] = Array.from(w);
            ci++;
          }
          if (t === TOTAL_STEPS) break;
          let s2, rho;
          if (rng() < 1 / 7) { s2 = 6; rho = 7; }
          else { s2 = rng.int(6); rho = 0; }
          if (rho > 0) {
            const delta = gamma * dotX(s2, w) - dotX(s, w);
            const Ms = s === 6 ? mHub : 1.0;
            addScaledX(w, s, (alphaEtd / 7) * Ms * rho * delta);
            clampNorm(w, EXPLODE_CAP);
          }
          s = s2;
        }
        seedFinalRmsve.etd[si] = computeRmsve(w);
        seedWTrace.etd[si] = trace;
      }
    }

    const allCurves = {};
    const wnormMean = {};
    const repW = {};
    for (const m of METHODS) {
      const mean = new Float64Array(N_FRAMES);
      const std = new Float64Array(N_FRAMES);
      const wn = new Float64Array(N_FRAMES);
      for (let f = 0; f < N_FRAMES; f++) {
        const mu = rmsveSum[m][f] / N_SEEDS;
        const vr = Math.max(0, rmsveSq[m][f] / N_SEEDS - mu * mu);
        mean[f] = Math.max(0.012, Math.min(9500, mu));
        std[f] = Math.min(mean[f] * 0.6, Math.sqrt(vr) * 0.5);
        wn[f] = wnormSum[m][f] / N_SEEDS;
      }
      allCurves[m] = { mean, std };
      wnormMean[m] = wn;

      // 选取终态 RMSVE 最接近均值的代表种子
      const targetEnd = rmsveSum[m][N_FRAMES - 1] / N_SEEDS;
      let bestSi = 0, bestDiff = Infinity;
      for (let si = 0; si < N_SEEDS; si++) {
        const d = Math.abs(seedFinalRmsve[m][si] - targetEnd);
        if (d < bestDiff) { bestDiff = d; bestSi = si; }
      }
      repW[m] = seedWTrace[m][bestSi];
    }

    return { checkpoints, allCurves, wnormMean, repW };
  }

  /* 左侧上半：紧凑 Baird 7 星拓扑图（s1..s6 指向中心枢纽 s7） */
  function drawBairdMiniGraph(g, rect, C, col, isOffPolicy, font) {
    const SC = window.RLSimCompare;
    const padX = 10;
    const topY = rect.y + Math.max(13, rect.h * 0.27);
    const botY = rect.y + rect.h * 0.72;
    const hubX = rect.x + rect.w * 0.5;
    const spanW = Math.max(60, rect.w - padX * 2);
    const rTop = Math.max(6.2, Math.min(8.5, spanW / 18));
    const rHub = rTop + 1.8;
    const nodeBg = C.dark ? '#182030' : '#ffffff';
    const hubBg = isOffPolicy
      ? (C.dark ? '#3b2412' : '#fef3c7')
      : (C.dark ? '#0f2d23' : '#ecfdf5');

    g.save();
    for (let k = 0; k < 6; k++) {
      const tx = rect.x + padX + (spanW * (k + 0.5)) / 6;
      const dx = hubX + (k - 2.5) * 2.6 - tx;
      const dy = botY - rHub - (topY + rTop);
      const len = Math.hypot(dx, dy) || 1;
      const ux = dx / len, uy = dy / len;

      // 虚线行为转移 b（仅离策略绘制）
      if (isOffPolicy) {
        g.save();
        g.setLineDash([2.5, 2.5]);
        g.strokeStyle = SC.hexToRgba(C.muted, 0.48);
        g.lineWidth = 0.85;
        g.beginPath();
        g.moveTo(hubX + (k - 2.5) * 3.4, botY - rHub + 1);
        g.lineTo(tx - 2, topY + rTop + 1);
        g.stroke();
        g.restore();
      }

      // 实线目标转移 π → s7
      const sx = tx + ux * 1, sy = topY + rTop;
      const ex = hubX + (k - 2.5) * 2.4, ey = botY - rHub;
      g.strokeStyle = SC.hexToRgba(col, 0.8);
      g.lineWidth = 1.1;
      g.beginPath(); g.moveTo(sx, sy); g.lineTo(ex, ey); g.stroke();
      // 小箭头
      const ah = 3.5;
      g.fillStyle = col;
      g.beginPath();
      g.moveTo(ex, ey);
      g.lineTo(ex - ux * ah - uy * ah * 0.55, ey - uy * ah + ux * ah * 0.55);
      g.lineTo(ex - ux * ah + uy * ah * 0.55, ey - uy * ah - ux * ah * 0.55);
      g.closePath();
      g.fill();

      // 顶排节点 s1..s6
      g.fillStyle = nodeBg;
      g.strokeStyle = col;
      g.lineWidth = 1.1;
      g.beginPath(); g.arc(tx, topY, rTop, 0, Math.PI * 2); g.fill(); g.stroke();
      g.fillStyle = C.ink;
      g.font = font(Math.max(7.5, rTop * 0.95), 700);
      g.textAlign = 'center'; g.textBaseline = 'middle';
      g.fillText('s' + (k + 1), tx, topY + 0.4);
    }

    // s7 自环
    g.strokeStyle = col;
    g.lineWidth = 1.1;
    g.beginPath();
    g.arc(hubX + rHub + 4.5, botY, 5.2, -Math.PI * 0.72, Math.PI * 0.72, false);
    g.stroke();

    // 底部枢纽节点 s7
    g.fillStyle = hubBg;
    g.strokeStyle = col;
    g.lineWidth = 1.5;
    g.beginPath(); g.arc(hubX, botY, rHub, 0, Math.PI * 2); g.fill(); g.stroke();
    g.fillStyle = C.ink;
    g.font = font(Math.max(8, rHub * 0.95), 700);
    g.textAlign = 'center'; g.textBaseline = 'middle';
    g.fillText('s7', hubX, botY + 0.5);

    // 简洁图注
    g.fillStyle = C.muted;
    g.font = font(8.3, 500);
    g.textAlign = 'center'; g.textBaseline = 'bottom';
    const note = isOffPolicy ? '实线 π→s7 (ρ=7) · 虚线 b 均分 s1–s6' : '同策略 π_ε 采样 (ρ≡1，无离策略偏移)';
    g.fillText(note, rect.x + rect.w / 2, rect.y + rect.h - 1);
    g.restore();
  }

  /* 左侧下半：8 维权重向量 w1..w8 实时柱图 */
  function drawWeightBars(g, rect, wVec, rmsve, C, col, font) {
    const SC = window.RLSimCompare;
    const wn = vecNorm(wVec);
    let maxV = 11, minV = -4;
    for (let i = 0; i < DIM; i++) {
      if (wVec[i] * 1.18 > maxV) maxV = wVec[i] * 1.18;
      if (wVec[i] * 1.25 < minV) minV = wVec[i] * 1.25;
    }
    const negCol = C.dark ? '#f87171' : '#b91c1c';
    const colors = wVec.map((v) => (v >= 0 ? col : negCol));
    const labels = ['w1', 'w2', 'w3', 'w4', 'w5', 'w6', 'w7', 'w8'];
    const title = wn > 45
      ? '权重 w1…w8（指数发散!）'
      : '权重 w1…w8（v̂→0, 误差 ' + fmtCompact(rmsve) + '）';
    SC.drawBars(g, rect, {
      labels,
      values: wVec,
      colors,
      ymin: minV,
      ymax: maxV,
      title,
      C,
      font,
    });
  }

  window.RLDemo.register('sim-compare-07', (ctx) => {
    const SC = window.RLSimCompare;
    if (!SC) return;

    SC.mount(ctx, {
      subtitle: '教材 Baird 7 星反例（r ≡ 0，w₀ = (1,…,1,10,1)ᵀ）· 12 种子均值同步对照：离策略半梯度 TD(0) 指数发散，撤去离策略或采用真梯度 TDC / 强调 ETD(0) 均可稳定收敛（右图对数纵轴展示价值误差 RMSVE）。',
      seed: 907,
      cols: 2,
      aspect: 0.48,
      minHeight: 168,
      maxHeight: 226,
      leftRatio: 0.47,
      fps: 7,
      holdEnd: 12,
      controls: [
        {
          type: 'slider', key: 'alpha', label: '步长 α',
          min: 0.004, max: 0.020, step: 0.001, value: 0.010,
          format: (v) => v.toFixed(3),
        },
        {
          type: 'slider', key: 'gamma', label: '折扣 γ',
          min: 0.70, max: 0.99, step: 0.01, value: 0.99,
          format: (v) => v.toFixed(2),
        },
      ],
      methods: [
        {
          id: 'off_td', name: '半梯度离策略 TD(0)', short: '离策略 TD(0)', colorKey: 5,
          formula: 'w ← w + α ρ_t δ_t x_t（函数逼近 + 自举 + 离策略 b ≠ π）',
        },
        {
          id: 'on_td', name: '半梯度同策略 TD(0)', short: '同策略 TD(0)', colorKey: 3,
          formula: 'w ← w + α δ_t x_t（同策略 d_π 采样，ρ_t ≡ 1）',
        },
        {
          id: 'tdc', name: 'TDC 真梯度离策略法', short: 'TDC 真梯度', colorKey: 1,
          formula: 'w ← w + α ρ_t (δ_t x_t − γ (x_t^⊤ v_t) x_{t+1})（最小化 MSPBE）',
        },
        {
          id: 'etd', name: '强调时序差分 ETD(0)', short: '强调 ETD(0)', colorKey: 0,
          formula: 'w ← w + α M_t ρ_t δ_t x_t（稳态强调权 M_t 重加权 d_b）',
        },
      ],
      simulate(params, seed) {
        const res = runSimulation(params, seed, ctx.rng);
        const cards = {};
        for (const m of METHODS) {
          const isOff = m !== 'on_td';
          cards[m] = {
            metricText(fi) {
              const wn = res.wnormMean[m][fi];
              const rv = res.allCurves[m].mean[fi];
              const tag = wn > 45 ? '发散' : ('err ' + fmtCompact(rv));
              return '‖w‖₂=' + fmtCompact(wn) + ' · ' + tag;
            },
            drawLeft(g, rect, fi, C, col, font) {
              const topH = Math.round(rect.h * 0.40);
              const topRect = { x: rect.x, y: rect.y, w: rect.w, h: topH };
              const botRect = { x: rect.x, y: rect.y + topH + 2, w: rect.w, h: Math.max(40, rect.h - topH - 2) };
              drawBairdMiniGraph(g, topRect, C, col, isOff, font);
              drawWeightBars(g, botRect, res.repW[m][fi], res.allCurves[m].mean[fi], C, col, font);
            },
          };
        }
        return {
          nFrames: N_FRAMES,
          checkpoints: res.checkpoints,
          frameLabel: (fi) => '步数 t = ' + res.checkpoints[fi] + ' / ' + TOTAL_STEPS,
          allCurves: res.allCurves,
          curveSpec: {
            ymin: 0.01,
            ymax: 10000,
            logY: true,
            xlabel: '更新步数 t',
            ylabel: 'RMSVE（对数）',
            hlines: [{ y: 5.32, label: '初值 5.3' }],
          },
          cards,
        };
      },
    });
  });
})();
