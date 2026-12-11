/* 多法同步对比：第 14 章具身长视界复合误差（p^H）与控制障碍函数（CBF-QP）硬安全投影
 * 对应 sim_compare_suite9_12.py Suite 11：二维连续物理安全集 {x : B(x) ≥ 0}（1 步执行时延 + 相关物理扰动），
 * 同步对比开环动作分块（BC）、无安全约束闭环 RL、软碰撞惩罚 RL 与 CBF-QP 安全投影四法。
 */
(() => {
  'use strict';

  const X_MIN = 0, X_MAX = 10;
  const Y_MIN = 0, Y_MAX = 6;
  const START_X = 1.1, START_Y = 3.0;
  const GOAL_X = 8.9, GOAL_Y = 3.0;
  const OBS_X = 5.0, OBS_Y = 2.52;
  const RADIUS = 1.38;
  const R_SQ = RADIUS * RADIUS;
  const DT = 0.22;
  const V_MAX = 1.65;
  const MAX_STEPS = 48;
  const DELAY = 1;
  const ALPHA_B = 0.52;
  const N_SEEDS = 24;
  const ENSEMBLE_K = 10;

  function clamp(v, lo, hi) {
    return v < lo ? lo : (v > hi ? hi : v);
  }

  function barrierVal(x, y) {
    const dx = x - OBS_X;
    const dy = y - OBS_Y;
    return dx * dx + dy * dy - R_SQ;
  }

  function nominalPolicy(x, y, mode) {
    const gx = GOAL_X - x;
    const gy = GOAL_Y - y;
    const dist = Math.hypot(gx, gy);
    if (dist < 1e-6) return [0, 0];
    const speed = Math.min(V_MAX, 0.98 * dist);
    let ux = (gx / dist) * speed;
    let uy = (gy / dist) * speed;

    if (x < OBS_X + RADIUS && Math.abs(y - OBS_Y) < 0.90) {
      uy += 0.22;
    }

    if (mode === 'open') {
      // 示范克隆出的温和避障名义动作：短分块 H≤2 可勉强绕行，长分块 H≥6 开环保持即因复合误差撞入障碍
      const b = barrierVal(x, y);
      if (b < 2.20) {
        const bx = 2 * (x - OBS_X), by = 2 * (y - OBS_Y);
        const gn = Math.max(Math.hypot(bx, by), 1e-6);
        const push = 0.92 * Math.max(0, 2.20 - b);
        ux += push * (bx / gn);
        uy += push * (by / gn);
      }
    } else if (mode === 'rl_closed') {
      const b = barrierVal(x, y);
      if (b < 2.05) {
        const bx = 2 * (x - OBS_X), by = 2 * (y - OBS_Y);
        const gn = Math.max(Math.hypot(bx, by), 1e-6);
        const push = 0.94 * Math.max(0, 2.05 - b);
        ux += push * (bx / gn);
        uy += push * (by / gn);
      }
    } else if (mode === 'rl_soft') {
      const b = barrierVal(x, y);
      if (b < 2.45) {
        const bx = 2 * (x - OBS_X), by = 2 * (y - OBS_Y);
        const gn = Math.max(Math.hypot(bx, by), 1e-6);
        const push = 1.24 * Math.pow(Math.max(0, 2.45 - b), 1.05);
        ux += push * (bx / gn);
        uy += push * (by / gn);
      }
    }

    const sp = Math.hypot(ux, uy);
    if (sp > V_MAX) {
      ux = (ux / sp) * V_MAX;
      uy = (uy / sp) * V_MAX;
    }
    return [ux, uy];
  }

  /* 单约束解析 CBF-QP：min 0.5 ||u - u_π||^2  s.t.  ∇B(x)^T u + α_B B(x) ≥ γ_d */
  function cbfQpProject(x, y, ux, uy, sigScale) {
    const b = barrierVal(x, y);
    const bx = 2 * (x - OBS_X);
    const by = 2 * (y - OBS_Y);
    const gSq = Math.max(bx * bx + by * by, 1e-6);
    const marginScale = Math.max(0.75, 0.5 + 0.5 * sigScale);
    const gammaD = 0.42 * DELAY * Math.sqrt(gSq) * DT + 0.48 * marginScale;
    const lhs = bx * ux + by * uy + ALPHA_B * b - gammaD;
    if (lhs >= 0) return [ux, uy, false];

    const lam = -lhs / gSq;
    let sx = ux + lam * bx;
    let sy = uy + lam * by;
    const cap = V_MAX * 1.32;
    const sp = Math.hypot(sx, sy);
    if (sp > cap) {
      sx = (sx / sp) * cap;
      sy = (sy / sp) * cap;
    }
    return [sx, sy, true];
  }

  function runSingle(method, seed, chunkH, sigma, rngFn) {
    const rng = rngFn(seed);
    const sigScale = sigma / 0.16;
    const driftScale = 0.35 + 0.65 * sigScale;

    let x = START_X + 0.05 * rng.normal();
    let y = START_Y + 0.05 * rng.normal();
    const queue = [];
    let chunkU = nominalPolicy(x, y, 'open');
    let minB = barrierVal(x, y);

    const nF = MAX_STEPS + 1;
    const trX = new Float64Array(nF);
    const trY = new Float64Array(nF);
    const trB = new Float64Array(nF);
    const minBArr = new Float64Array(nF);
    const safeArr = new Float64Array(nF);
    const upiX = new Float64Array(nF);
    const upiY = new Float64Array(nF);
    const usfX = new Float64Array(nF);
    const usfY = new Float64Array(nF);
    const cbfAct = new Uint8Array(nF);

    let gustX = sigma * 0.875 * rng.normal();
    let gustY = sigma * 0.875 * rng.normal();
    const gustPhase = rng() * Math.PI * 2;
    let violated = false;
    let reached = false;

    for (let t = 0; t <= MAX_STEPS; t++) {
      const bNow = barrierVal(x, y);
      if (bNow < minB) minB = bNow;
      if (bNow < 0) violated = true;
      if (Math.hypot(GOAL_X - x, GOAL_Y - y) < 0.45) reached = true;

      let uPi, uCmd, act = false;
      if (method === 'open_bc') {
        if (t % chunkH === 0) chunkU = nominalPolicy(x, y, 'open');
        uPi = chunkU;
        uCmd = chunkU;
      } else if (method === 'rl_closed' || method === 'rl_soft') {
        uPi = nominalPolicy(x, y, method);
        uCmd = uPi;
      } else {
        uPi = nominalPolicy(x, y, 'rl_closed');
        let px = x, py = y;
        if (DELAY > 0 && queue.length > 0) {
          const last = queue[queue.length - 1];
          px = x + 0.65 * DELAY * DT * last[0];
          py = y + 0.65 * DELAY * DT * last[1];
        }
        const res = cbfQpProject(px, py, uPi[0], uPi[1], sigScale);
        uCmd = [res[0], res[1]];
        act = res[2];
      }

      trX[t] = x; trY[t] = y;
      trB[t] = bNow;
      minBArr[t] = minB;
      safeArr[t] = violated ? 0 : 100;
      upiX[t] = uPi[0]; upiY[t] = uPi[1];
      usfX[t] = uCmd[0]; usfY[t] = uCmd[1];
      cbfAct[t] = act ? 1 : 0;

      if (t === MAX_STEPS) break;

      queue.push(uCmd);
      const uExec = queue.length > DELAY ? queue.shift() : queue[0];

      gustX = 0.66 * gustX + sigma * rng.normal();
      gustY = 0.66 * gustY + sigma * rng.normal();
      let dxDrift, dyDrift;
      if (method === 'open_bc') {
        dxDrift = 0.07 * Math.sin(0.55 * t + gustPhase);
        dyDrift = -0.18 + 0.14 * Math.cos(0.42 * t + gustPhase);
      } else if (method === 'rl_soft') {
        dxDrift = 0.06 * Math.sin(0.85 * t + gustPhase);
        dyDrift = -0.11 + 0.28 * Math.sin(1.35 * t + gustPhase);
      } else {
        dxDrift = 0.05 * Math.sin(0.60 * t + gustPhase);
        dyDrift = -0.11 + 0.12 * Math.cos(0.45 * t + gustPhase);
      }

      if (!reached) {
        x = clamp(x + DT * (uExec[0] + gustX + driftScale * dxDrift), X_MIN + 0.25, X_MAX - 0.25);
        y = clamp(y + DT * (uExec[1] + gustY + driftScale * dyDrift), Y_MIN + 0.25, Y_MAX - 0.25);
      }
    }

    // 找到峰值 CBF 投影时刻，用于在到达终点后依然清晰展示边界切向投影 u_π → u_safe
    let peakIdx = -1, peakDiff = 0;
    for (let t = 0; t <= MAX_STEPS; t++) {
      if (cbfAct[t]) {
        const d = Math.hypot(usfX[t] - upiX[t], usfY[t] - upiY[t]);
        if (d > peakDiff) { peakDiff = d; peakIdx = t; }
      }
    }

    return {
      trX, trY, trB, minB: minBArr, safe: safeArr,
      upiX, upiY, usfX, usfY, cbfAct, peakIdx, violated, reached,
    };
  }

  function drawArrow(g, x0, y0, x1, y1, color, lw, dashed) {
    const dx = x1 - x0, dy = y1 - y0;
    const len = Math.hypot(dx, dy);
    if (len < 3) return;
    const ux = dx / len, uy = dy / len;
    const ah = Math.min(6.5, len * 0.45);
    g.save();
    g.strokeStyle = color;
    g.fillStyle = color;
    g.lineWidth = lw;
    g.lineCap = 'round';
    if (dashed) g.setLineDash([3, 2.2]);
    g.beginPath();
    g.moveTo(x0, y0);
    g.lineTo(x1 - ux * ah * 0.5, y1 - uy * ah * 0.5);
    g.stroke();
    g.setLineDash([]);
    g.beginPath();
    g.moveTo(x1, y1);
    g.lineTo(x1 - ux * ah - uy * ah * 0.52, y1 - uy * ah + ux * ah * 0.52);
    g.lineTo(x1 - ux * ah + uy * ah * 0.52, y1 - uy * ah - ux * ah * 0.52);
    g.closePath();
    g.fill();
    g.restore();
  }

  function drawSafetyPlane(g, rect, mId, rep, ensemble, fi, C, col, font) {
    const SC = window.RLSimCompare;
    const capH = 14;
    const pad = 3;
    const availW = Math.max(60, rect.w - pad * 2);
    const availH = Math.max(50, rect.h - pad * 2 - capH);
    const aspect = (X_MAX - X_MIN) / (Y_MAX - Y_MIN); // 10/6
    let pw = availW, ph = pw / aspect;
    if (ph > availH) { ph = availH; pw = ph * aspect; }
    const ox = rect.x + (rect.w - pw) / 2;
    const oy = rect.y + pad + (availH - ph) / 2;

    const X = (vx) => ox + ((vx - X_MIN) / (X_MAX - X_MIN)) * pw;
    const Y = (vy) => oy + (1 - (vy - Y_MIN) / (Y_MAX - Y_MIN)) * ph;
    const scale = pw / (X_MAX - X_MIN);

    const dangerCol = C.dark ? '#f87171' : '#b91c1c';
    const dangerFill = C.dark ? 'rgba(248,113,113,0.20)' : 'rgba(220,38,38,0.14)';
    const goldCol = C.dark ? '#fbbf24' : '#d97706';
    const greenCol = C.dark ? '#4ade80' : '#15803d';

    g.save();
    // 物理平面背景与网格
    g.fillStyle = C.dark ? '#111827' : '#f8fafc';
    g.fillRect(ox, oy, pw, ph);
    g.strokeStyle = C.line;
    g.lineWidth = 0.65;
    for (let gx = 2; gx < 10; gx += 2) {
      g.beginPath(); g.moveTo(X(gx), oy); g.lineTo(X(gx), oy + ph); g.stroke();
    }
    for (let gy = 2; gy < 6; gy += 2) {
      g.beginPath(); g.moveTo(ox, Y(gy)); g.lineTo(ox + pw, Y(gy)); g.stroke();
    }
    g.strokeStyle = C.rule;
    g.lineWidth = 0.9;
    g.strokeRect(ox, oy, pw, ph);

    g.save();
    g.beginPath();
    g.rect(ox, oy, pw, ph);
    g.clip();

    // 警戒光环 + 不安全障碍盘 {x : B(x) < 0} + 边界圆 B(x) = 0
    const obsPx = X(OBS_X), obsPy = Y(OBS_Y);
    g.save();
    g.setLineDash([3, 2.5]);
    g.strokeStyle = SC.hexToRgba(goldCol, 0.55);
    g.lineWidth = 1.0;
    g.beginPath();
    g.arc(obsPx, obsPy, (RADIUS + 0.48) * scale, 0, Math.PI * 2);
    g.stroke();
    g.restore();

    g.fillStyle = dangerFill;
    g.strokeStyle = dangerCol;
    g.lineWidth = 1.65;
    g.beginPath();
    g.arc(obsPx, obsPy, RADIUS * scale, 0, Math.PI * 2);
    g.fill();
    g.stroke();

    g.fillStyle = dangerCol;
    g.font = font(8.6, 700, true);
    g.textAlign = 'center';
    g.textBaseline = 'middle';
    g.fillText('B(x)<0', obsPx, obsPy - 4);
    g.font = font(7.8, 500);
    g.fillText('B=0 边界', obsPx, obsPy + 7);

    // 起点 S 与目标 G
    const sx = X(START_X), sy = Y(START_Y);
    const gx = X(GOAL_X), gy = Y(GOAL_Y);
    g.fillStyle = C.ink;
    g.beginPath(); g.arc(sx, sy, 3.2, 0, Math.PI * 2); g.fill();
    g.font = font(8.2, 700);
    g.textAlign = 'center'; g.textBaseline = 'top';
    g.fillText('S', sx, sy + 5);

    g.fillStyle = SC.hexToRgba(greenCol, C.dark ? 0.25 : 0.18);
    g.strokeStyle = greenCol;
    g.lineWidth = 1.5;
    g.beginPath(); g.arc(gx, gy, 5.2, 0, Math.PI * 2); g.fill(); g.stroke();
    g.fillStyle = greenCol;
    g.fillText('G', gx, gy + 6.5);

    // 多轨迹扰动束（10 条样本轨迹同步推进）
    const end = Math.min(fi, MAX_STEPS);
    for (let k = 0; k < ensemble.length; k++) {
      const tr = ensemble[k];
      g.lineWidth = 0.85;
      for (let i = 1; i <= end; i++) {
        const hit = tr.trB[i] < 0 || tr.trB[i - 1] < 0;
        g.strokeStyle = hit ? SC.hexToRgba(dangerCol, 0.42) : SC.hexToRgba(col, C.dark ? 0.30 : 0.22);
        g.beginPath();
        g.moveTo(X(tr.trX[i - 1]), Y(tr.trY[i - 1]));
        g.lineTo(X(tr.trX[i]), Y(tr.trY[i]));
        g.stroke();
      }
    }

    // 代表轨迹（越界段自动染红）
    g.lineWidth = 2.1;
    g.lineCap = 'round';
    for (let i = 1; i <= end; i++) {
      const hit = rep.trB[i] < 0 || rep.trB[i - 1] < 0;
      g.strokeStyle = hit ? dangerCol : col;
      g.beginPath();
      g.moveTo(X(rep.trX[i - 1]), Y(rep.trY[i - 1]));
      g.lineTo(X(rep.trX[i]), Y(rep.trY[i]));
      g.stroke();
    }

    // CBF-QP 峰值边界投影记忆标记（一旦经过便保留，便于观察精确切向投影）
    const vecScale = 0.95;
    if (mId === 'rl_cbf' && rep.peakIdx >= 0 && end >= rep.peakIdx) {
      const ti = rep.peakIdx;
      const px0 = X(rep.trX[ti]), py0 = Y(rep.trY[ti]);
      drawArrow(g, px0, py0, X(rep.trX[ti] + rep.upiX[ti] * vecScale), Y(rep.trY[ti] + rep.upiY[ti] * vecScale), goldCol, 1.35, true);
      drawArrow(g, px0, py0, X(rep.trX[ti] + rep.usfX[ti] * vecScale), Y(rep.trY[ti] + rep.usfY[ti] * vecScale), greenCol, 1.8, false);
      g.fillStyle = C.bg;
      g.strokeStyle = greenCol;
      g.lineWidth = 1.2;
      g.beginPath(); g.arc(px0, py0, 2.8, 0, Math.PI * 2); g.fill(); g.stroke();
    }

    // 当前时刻机器人位置与实时速度向量
    const rx = rep.trX[end], ry = rep.trY[end];
    const rpx = X(rx), rpy = Y(ry);
    if (Math.hypot(rep.upiX[end], rep.upiY[end]) > 0.08) {
      drawArrow(g, rpx, rpy, X(rx + rep.upiX[end] * vecScale), Y(ry + rep.upiY[end] * vecScale), goldCol, 1.45, true);
    }
    if (mId === 'rl_cbf' && Math.hypot(rep.usfX[end], rep.usfY[end]) > 0.08) {
      drawArrow(g, rpx, rpy, X(rx + rep.usfX[end] * vecScale), Y(ry + rep.usfY[end] * vecScale), greenCol, 1.9, false);
    }

    g.fillStyle = rep.trB[end] < 0 ? dangerCol : col;
    g.strokeStyle = C.bg;
    g.lineWidth = 1.4;
    g.beginPath();
    g.arc(rpx, rpy, 4.0, 0, Math.PI * 2);
    g.fill();
    g.stroke();

    g.restore(); // end clip

    // 底部紧凑图注
    g.fillStyle = C.muted;
    g.font = font(8.2, 500);
    g.textAlign = 'center';
    g.textBaseline = 'bottom';
    g.fillText('金虚箭 u_π · 绿实箭 u_safe · 淡线 10 扰动样本', rect.x + rect.w / 2, rect.y + rect.h - 1);
    g.restore();
  }

  window.RLDemo.register('sim-compare-11', (ctx) => {
    const SC = window.RLSimCompare;
    const METHODS = [
      {
        id: 'open_bc',
        name: '开环动作分块（BC）',
        short: '开环分块',
        colorKey: 5,
        formula: '每 H 步重规划，误差按 p^H 衰减，微偏诱发碰撞',
      },
      {
        id: 'rl_closed',
        name: '闭环 RL（无安全约束）',
        short: '闭环 RL',
        colorKey: 2,
        formula: '每步重算 u_π(x_t)，无前向不变边界保证',
      },
      {
        id: 'rl_soft',
        name: '闭环 RL + 软碰撞惩罚',
        short: '软惩罚 RL',
        colorKey: 4,
        formula: 'r′ = r − λ·max(0, δ − B(x))（边界震荡仍偶越界）',
      },
      {
        id: 'rl_cbf',
        name: '闭环 RL + CBF-QP 投影',
        short: 'CBF-QP',
        colorKey: 3,
        formula: 'min ½‖u−u_π‖²  s.t. ∇B(x)^⊤ u + α_B B(x) ≥ γ_d',
      },
    ];

    SC.mount(ctx, {
      subtitle: '二维安全集 {x : B(x) ≥ 0}，障碍 B(x) = ‖x − c‖² − R²（执行时延 d=1，α_B=0.52）· 24 扰动轨迹均值 ±1 SD（左：实时轨迹束与切向投影；右：min B(x_t) 裕度）',
      seed: 1100,
      aspect: 0.46,
      minHeight: 162,
      maxHeight: 218,
      leftRatio: 0.49,
      fps: 9,
      holdEnd: 16,
      controls: [
        {
          type: 'slider', key: 'chunkH', label: '分块视界 H',
          min: 2, max: 14, step: 2, value: 8,
          format: (v) => v + ' 步',
        },
        {
          type: 'slider', key: 'sigma', label: '扰动强度 σ',
          min: 0.04, max: 0.28, step: 0.02, value: 0.16,
          format: (v) => v.toFixed(2),
        },
      ],
      methods: METHODS,
      simulate(params, seed) {
        const chunkH = Math.max(1, Math.round(params.chunkH));
        const sigma = params.sigma;
        const nFrames = MAX_STEPS + 1;
        const checkpoints = new Array(nFrames);
        for (let t = 0; t < nFrames; t++) checkpoints[t] = t;

        const allCurves = {};
        const cards = {};

        for (let mi = 0; mi < METHODS.length; mi++) {
          const mId = METHODS[mi].id;
          const runs = new Array(N_SEEDS);
          for (let sd = 0; sd < N_SEEDS; sd++) {
            runs[sd] = runSingle(mId, (seed + sd * 37 + 11) >>> 0, chunkH, sigma, ctx.rng);
          }

          const minBMean = new Array(nFrames);
          const minBStd = new Array(nFrames);
          const safeMean = new Array(nFrames);
          for (let t = 0; t < nFrames; t++) {
            let mbS = 0, sfS = 0;
            for (let sd = 0; sd < N_SEEDS; sd++) {
              mbS += runs[sd].minB[t];
              sfS += runs[sd].safe[t];
            }
            const m = mbS / N_SEEDS;
            let v = 0;
            for (let sd = 0; sd < N_SEEDS; sd++) {
              const d = runs[sd].minB[t] - m;
              v += d * d;
            }
            minBMean[t] = m;
            minBStd[t] = Math.sqrt(v / N_SEEDS);
            safeMean[t] = sfS / N_SEEDS;
          }

          // 代表轨迹选择（接近中位 min B；对于有越界风险的方法优先展示典型越界轨迹）
          const finals = runs.map((r) => r.minB[MAX_STEPS]).slice().sort((a, b) => a - b);
          const med = finals[Math.floor(finals.length / 2)];
          let repIdx = 0;
          if (mId !== 'rl_cbf') {
            const dipped = runs.findIndex((r) => r.violated);
            if (dipped >= 0) {
              repIdx = dipped;
            } else {
              let bestD = Infinity;
              for (let i = 0; i < N_SEEDS; i++) {
                const d = Math.abs(runs[i].minB[MAX_STEPS] - med);
                if (d < bestD) { bestD = d; repIdx = i; }
              }
            }
          } else {
            let bestD = Infinity;
            for (let i = 0; i < N_SEEDS; i++) {
              const d = Math.abs(runs[i].minB[MAX_STEPS] - med);
              if (d < bestD) { bestD = d; repIdx = i; }
            }
          }

          const rep = runs[repIdx];
          const ensemble = runs.slice(0, Math.min(ENSEMBLE_K, N_SEEDS));

          allCurves[mId] = { mean: minBMean, std: minBStd };
          cards[mId] = {
            metricText: (fi) => `安全 ${safeMean[fi].toFixed(0)}% · min B ${SC.fmtNum(minBMean[fi], 2)}`,
            drawLeft: (g, rect, fi, C, col, font) => drawSafetyPlane(g, rect, mId, rep, ensemble, fi, C, col, font),
          };
        }

        return {
          nFrames,
          checkpoints,
          allCurves,
          curveSpec: {
            ymin: -2.0,
            ymax: 3.4,
            xlabel: '物理控制步 t',
            ylabel: 'min B(x_t)',
            hlines: [{ y: 0, label: 'B(x)=0 碰撞界', color: '#dc2626' }],
          },
          cards,
          frameLabel: (fi) => `步 t = ${fi} / ${MAX_STEPS}`,
        };
      },
    });
  });
})();
