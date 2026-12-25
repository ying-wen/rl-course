/* 多算法同步对比 03（tools/demos/sim-compare-03.js）：
 * 第 6 章 4×12 悬崖行走任务上 SARSA、Expected SARSA、Q-learning 与 Double Q-learning 同步控制对比。
 * 严格遵循工具链约定：零外部依赖、零全局泄漏、统一教材记号（Y_t, b, Q(S_t,A_t), δ_t）。 */
(() => {
  'use strict';

  const ROWS = 4;
  const COLS = 12;
  const N_CELLS = ROWS * COLS;
  const START = [3, 0];
  const GOAL = [3, 11];
  const START_IDX = START[0] * COLS + START[1]; // 36
  const GOAL_IDX = GOAL[0] * COLS + GOAL[1];    // 47
  const CLIFF_SET = new Set();
  for (let c = 1; c <= 10; c++) CLIFF_SET.add(`3,${c}`);

  const ACTIONS = [[-1, 0], [0, 1], [1, 0], [0, -1]]; // 0:上 1:右 2:下 3:左
  const GAMMA = 1.0;
  const N_EPISODES = 500;
  const MAX_STEPS = 200;
  const N_SEEDS = 10;

  // 38 帧（前密后匀，清晰呈现早期路径形成与后期同/离策略分叉）
  const CHECKPOINTS = [
    1, 3, 5, 8, 11, 15, 20, 26, 33, 41,
    50, 60, 72, 85, 99, 114, 130, 146, 163, 180,
    198, 216, 234, 252, 270, 288, 306, 324, 342, 360,
    378, 396, 414, 432, 450, 468, 484, 500,
  ];
  const N_FRAMES = CHECKPOINTS.length;
  // 仅在检查点及其 7 回合平滑窗口内计算冻结贪心回报，避免无效计算
  const NEED_GREEDY = new Uint8Array(N_EPISODES);
  for (let fi = 0; fi < N_FRAMES; fi++) {
    const idx = CHECKPOINTS[fi] - 1;
    for (let j = Math.max(0, idx - 6); j <= idx; j++) NEED_GREEDY[j] = 1;
  }

  // 预计算确定性转移表（每步 −1，坠崖 −100 并退回起点）
  const NEXT_S = new Int32Array(N_CELLS * 4);
  const REWARD = new Float64Array(N_CELLS * 4);
  const DONE = new Uint8Array(N_CELLS * 4);
  const FELL = new Uint8Array(N_CELLS * 4);
  for (let s = 0; s < N_CELLS; s++) {
    const r = Math.floor(s / COLS);
    const c = s % COLS;
    for (let a = 0; a < 4; a++) {
      let nr = r + ACTIONS[a][0];
      let nc = c + ACTIONS[a][1];
      if (nr < 0) nr = 0; else if (nr >= ROWS) nr = ROWS - 1;
      if (nc < 0) nc = 0; else if (nc >= COLS) nc = COLS - 1;
      const ns = nr * COLS + nc;
      const sa = s * 4 + a;
      if (nr === 3 && nc >= 1 && nc <= 10) {
        NEXT_S[sa] = START_IDX;
        REWARD[sa] = -100.0;
        DONE[sa] = 0;
        FELL[sa] = 1;
      } else {
        NEXT_S[sa] = ns;
        REWARD[sa] = -1.0;
        DONE[sa] = ns === GOAL_IDX ? 1 : 0;
        FELL[sa] = 0;
      }
    }
  }

  function epsGreedy(Q, s, eps, R) {
    if (eps > 0 && R() < eps) return R.int(4);
    const base = s * 4;
    let mx = Q[base];
    for (let a = 1; a < 4; a++) if (Q[base + a] > mx) mx = Q[base + a];
    let cnt = 0;
    let chosen = 0;
    for (let a = 0; a < 4; a++) {
      if (mx - Q[base + a] <= 1e-12) {
        cnt++;
        if (cnt === 1 || R() * cnt < 1) chosen = a;
      }
    }
    return chosen;
  }

  function epsGreedySum(Q1, Q2, s, eps, R) {
    if (eps > 0 && R() < eps) return R.int(4);
    const base = s * 4;
    let mx = Q1[base] + Q2[base];
    for (let a = 1; a < 4; a++) {
      const v = Q1[base + a] + Q2[base + a];
      if (v > mx) mx = v;
    }
    let cnt = 0;
    let chosen = 0;
    for (let a = 0; a < 4; a++) {
      if (mx - (Q1[base + a] + Q2[base + a]) <= 1e-12) {
        cnt++;
        if (cnt === 1 || R() * cnt < 1) chosen = a;
      }
    }
    return chosen;
  }

  function argmaxTieRandom(Q, s, R) {
    const base = s * 4;
    let mx = Q[base];
    for (let a = 1; a < 4; a++) if (Q[base + a] > mx) mx = Q[base + a];
    let cnt = 0;
    let chosen = 0;
    for (let a = 0; a < 4; a++) {
      if (mx - Q[base + a] <= 1e-12) {
        cnt++;
        if (cnt === 1 || R() * cnt < 1) chosen = a;
      }
    }
    return chosen;
  }

  function maxQRow(Q, s) {
    const base = s * 4;
    let mx = Q[base];
    for (let a = 1; a < 4; a++) if (Q[base + a] > mx) mx = Q[base + a];
    return mx;
  }

  function expectedQRow(Q, s, eps) {
    const base = s * 4;
    let mx = Q[base];
    for (let a = 1; a < 4; a++) if (Q[base + a] > mx) mx = Q[base + a];
    let cnt = 0;
    let sumAll = 0;
    let sumBest = 0;
    for (let a = 0; a < 4; a++) {
      const v = Q[base + a];
      sumAll += v;
      if (mx - v <= 1e-12) { cnt++; sumBest += v; }
    }
    return (eps * 0.25) * sumAll + ((1.0 - eps) / cnt) * sumBest;
  }

  const VISIT_STAMP = new Int32Array(N_CELLS * 4);
  let stampSeq = 0;

  function evalGreedyReturnOnly(Q, Q2) {
    stampSeq++;
    let s = START_IDX;
    let totalR = 0;
    for (let step = 0; step < 60; step++) {
      if (s === GOAL_IDX) return totalR;
      const base = s * 4;
      let bestA = 0;
      let bestV = Q2 ? (Q[base] + Q2[base]) : Q[base];
      for (let a = 1; a < 4; a++) {
        const v = Q2 ? (Q[base + a] + Q2[base + a]) : Q[base + a];
        if (v > bestV) { bestV = v; bestA = a; }
      }
      const sa = base + bestA;
      if (FELL[sa]) return totalR - 100.0;
      const ns = NEXT_S[sa];
      totalR -= 1.0;
      s = ns;
      if (s === GOAL_IDX) return totalR;
      const key = s * 4 + bestA;
      if (VISIT_STAMP[key] === stampSeq) return -60.0;
      VISIT_STAMP[key] = stampSeq;
    }
    return -60.0;
  }

  function evalGreedyPath(Q, Q2) {
    stampSeq++;
    let s = START_IDX;
    const trail = [START];
    let totalR = 0;
    let reached = false;
    for (let step = 0; step < 60; step++) {
      if (s === GOAL_IDX) { reached = true; break; }
      const base = s * 4;
      let bestA = 0;
      let bestV = Q2 ? (Q[base] + Q2[base]) : Q[base];
      for (let a = 1; a < 4; a++) {
        const v = Q2 ? (Q[base + a] + Q2[base + a]) : Q[base + a];
        if (v > bestV) { bestV = v; bestA = a; }
      }
      const sa = base + bestA;
      if (FELL[sa]) {
        totalR -= 100.0;
        const r = Math.floor(s / COLS) + ACTIONS[bestA][0];
        const c = (s % COLS) + ACTIONS[bestA][1];
        trail.push([Math.max(0, Math.min(ROWS - 1, r)), Math.max(0, Math.min(COLS - 1, c))]);
        return { totalR, trail, reached: false };
      }
      const ns = NEXT_S[sa];
      totalR -= 1.0;
      s = ns;
      trail.push([Math.floor(s / COLS), s % COLS]);
      if (s === GOAL_IDX) { reached = true; break; }
      const key = s * 4 + bestA;
      if (VISIT_STAMP[key] === stampSeq) {
        totalR = -60.0;
        return { totalR, trail, reached: false };
      }
      VISIT_STAMP[key] = stampSeq;
    }
    if (!reached) totalR = -60.0;
    return { totalR, trail, reached };
  }

  function makeVisualSnap(Q, Q2, visits, greedyInfo, falls) {
    const vals = [];
    for (let i = 0; i < N_CELLS; i++) {
      if (i >= 37 && i <= 46) continue;
      if (i === START_IDX || i === GOAL_IDX) continue;
      vals.push(visits[i]);
    }
    vals.sort((a, b) => a - b);
    const p98 = vals.length ? vals[Math.min(vals.length - 1, Math.floor(vals.length * 0.96))] : 1;
    const vmax = Math.max(p98, 1e-3);

    const normVisits = new Float64Array(N_CELLS).fill(NaN);
    const arrows = new Int8Array(N_CELLS).fill(-1);
    for (let s = 0; s < N_CELLS; s++) {
      if (s >= 37 && s <= 46) continue;
      if (s === GOAL_IDX) continue;
      normVisits[s] = Math.min(1.0, visits[s] / vmax);
      if (s === START_IDX) continue;
      const base = s * 4;
      let mx = Q2 ? (Q[base] + Q2[base]) : Q[base];
      let mn = mx;
      let bestA = 0;
      for (let a = 1; a < 4; a++) {
        const v = Q2 ? (Q[base + a] + Q2[base + a]) : Q[base + a];
        if (v > mx) { mx = v; bestA = a; }
        if (v < mn) mn = v;
      }
      if (mx - mn > 1e-6) arrows[s] = bestA;
    }
    return {
      normVisits,
      arrows,
      trail: greedyInfo.trail,
      reached: greedyInfo.reached,
      steps: greedyInfo.trail.length - 1,
      falls,
    };
  }

  function causalSmooth(arr, w) {
    const n = arr.length;
    const out = new Float64Array(n);
    let acc = 0;
    for (let i = 0; i < n; i++) {
      acc += arr[i];
      if (i >= w) acc -= arr[i - w];
      out[i] = acc / Math.min(i + 1, w);
    }
    return out;
  }

  function meanStd(mat, nSeeds, nFrames) {
    const mean = new Float64Array(nFrames);
    const std = new Float64Array(nFrames);
    for (let fi = 0; fi < nFrames; fi++) {
      let sum = 0;
      for (let si = 0; si < nSeeds; si++) sum += mat[si * nFrames + fi];
      const m = sum / nSeeds;
      let sq = 0;
      for (let si = 0; si < nSeeds; si++) {
        const d = mat[si * nFrames + fi] - m;
        sq += d * d;
      }
      mean[fi] = m;
      std[fi] = Math.sqrt(sq / nSeeds);
    }
    return { mean, std };
  }

  const METHODS = [
    {
      id: 'sarsa',
      name: 'SARSA · 同策略控制',
      short: 'SARSA',
      colorKey: 1,
      formula: 'Q(S_t,A_t) ← Q + α[Y_t − Q], Y_t = R_{t+1} + γ Q(S_{t+1},A_{t+1})',
    },
    {
      id: 'expected_sarsa',
      name: 'Expected SARSA · 期望目标',
      short: 'Expected SARSA',
      colorKey: 0,
      formula: "Y_t = R_{t+1} + γ Σ_{a'} b(a'|S_{t+1}) Q(S_{t+1},a')",
    },
    {
      id: 'q_learning',
      name: 'Q-learning · 离策略最优控制',
      short: 'Q-learning',
      colorKey: 5,
      formula: "Q(S_t,A_t) ← Q + α[Y_t − Q], Y_t = R_{t+1} + γ max_{a'} Q(S_{t+1},a')",
    },
    {
      id: 'double_q',
      name: 'Double Q-learning · 双表去偏',
      short: 'Double Q-learning',
      colorKey: 2,
      formula: "Y_t = R_{t+1} + γ Q^B(S_{t+1}, argmax_{a'} Q^A(S_{t+1},a'))",
    },
  ];

  window.RLDemo.register('sim-compare-03', (ctx) => {
    const SC = window.RLSimCompare;
    if (!SC) return;

    function runMethod(methodId, eps, alpha, seed) {
      const onlineMat = new Float64Array(N_SEEDS * N_FRAMES);
      const greedyMat = new Float64Array(N_SEEDS * N_FRAMES);
      const repSnaps = new Array(N_FRAMES);

      const epOnline = new Float64Array(N_EPISODES);
      const epGreedy = new Float64Array(N_EPISODES);

      for (let si = 0; si < N_SEEDS; si++) {
        const isRep = (si === 0);
        const R = ctx.rng((seed + si * 7919) >>> 0);
        const isDouble = (methodId === 'double_q');
        const Q = new Float64Array(N_CELLS * 4);
        const Q2 = isDouble ? new Float64Array(N_CELLS * 4) : null;
        const visits = isRep ? new Float64Array(N_CELLS) : null;
        let falls = 0;
        let curFi = 0;

        for (let ep = 0; ep < N_EPISODES; ep++) {
          let s = START_IDX;
          let epRet = 0;
          let a = methodId === 'sarsa' ? epsGreedy(Q, s, eps, R) : 0;

          for (let step = 0; step < MAX_STEPS; step++) {
            if (isRep) visits[s] += 1.0;
            if (methodId !== 'sarsa') {
              a = isDouble ? epsGreedySum(Q, Q2, s, eps, R) : epsGreedy(Q, s, eps, R);
            }
            const sa = s * 4 + a;
            const ns = NEXT_S[sa];
            const r = REWARD[sa];
            const dn = DONE[sa];
            if (isRep && FELL[sa]) falls++;
            epRet += r;

            if (methodId === 'sarsa') {
              let na = 0;
              let target = r;
              if (!dn) {
                na = epsGreedy(Q, ns, eps, R);
                target = r + GAMMA * Q[ns * 4 + na];
              }
              Q[sa] += alpha * (target - Q[sa]);
              s = ns; a = na;
            } else if (methodId === 'expected_sarsa') {
              const target = dn ? r : (r + GAMMA * expectedQRow(Q, ns, eps));
              Q[sa] += alpha * (target - Q[sa]);
              s = ns;
            } else if (methodId === 'q_learning') {
              const target = dn ? r : (r + GAMMA * maxQRow(Q, ns));
              Q[sa] += alpha * (target - Q[sa]);
              s = ns;
            } else {
              // Double Q-learning：50% 对称更新 Q^A / Q^B
              if (R() < 0.5) {
                const target = dn ? r : (r + GAMMA * Q2[ns * 4 + argmaxTieRandom(Q, ns, R)]);
                Q[sa] += alpha * (target - Q[sa]);
              } else {
                const target = dn ? r : (r + GAMMA * Q[ns * 4 + argmaxTieRandom(Q2, ns, R)]);
                Q2[sa] += alpha * (target - Q2[sa]);
              }
              s = ns;
            }
            if (dn) break;
          }

          epOnline[ep] = epRet < -160.0 ? -160.0 : epRet;
          const epNum = ep + 1;
          if (isRep && curFi < N_FRAMES && epNum === CHECKPOINTS[curFi]) {
            const gInfo = evalGreedyPath(Q, Q2);
            epGreedy[ep] = gInfo.totalR;
            while (curFi < N_FRAMES && epNum === CHECKPOINTS[curFi]) {
              repSnaps[curFi] = makeVisualSnap(Q, Q2, visits, gInfo, falls);
              curFi++;
            }
          } else if (NEED_GREEDY[ep]) {
            epGreedy[ep] = evalGreedyReturnOnly(Q, Q2);
          }
          if (isRep) {
            for (let k = 0; k < N_CELLS; k++) visits[k] *= 0.96;
          }
        }

        const smOn = causalSmooth(epOnline, 11);
        const rowOff = si * N_FRAMES;
        for (let fi = 0; fi < N_FRAMES; fi++) {
          const idx = CHECKPOINTS[fi] - 1;
          onlineMat[rowOff + fi] = smOn[idx];
          let gSum = 0, gCnt = 0;
          for (let j = Math.max(0, idx - 6); j <= idx; j++) { gSum += epGreedy[j]; gCnt++; }
          greedyMat[rowOff + fi] = gSum / gCnt;
        }
      }

      const onMS = meanStd(onlineMat, N_SEEDS, N_FRAMES);
      const grMS = meanStd(greedyMat, N_SEEDS, N_FRAMES);
      return {
        onlineMean: onMS.mean,
        onlineStd: onMS.std,
        greedyMean: grMS.mean,
        repSnaps,
      };
    }

    function simulate(params, seed) {
      const eps = params.eps;
      const alpha = params.alpha;
      const results = {};
      const allCurves = {};
      let minVal = -95;

      for (const m of METHODS) {
        const res = runMethod(m.id, eps, alpha, seed);
        results[m.id] = res;
        allCurves[m.id] = { mean: res.onlineMean, std: res.onlineStd };
        for (let fi = 0; fi < N_FRAMES; fi++) {
          const lo = res.onlineMean[fi] - res.onlineStd[fi] * 0.5;
          if (lo < minVal) minVal = lo;
        }
      }
      const ymin = Math.max(-165, Math.min(-105, Math.floor(minVal / 10) * 10 - 5));

      const cards = {};
      for (const m of METHODS) {
        const res = results[m.id];
        cards[m.id] = {
          metricText(fi) {
            return `在线 ${SC.fmtNum(res.onlineMean[fi], 1)} | 贪心 ${SC.fmtNum(res.greedyMean[fi], 1)}`;
          },
          drawLeft(g, rect, fi, C, col, font) {
            const snap = res.repSnaps[fi];
            const subH = 16;
            const gridRect = { x: rect.x, y: rect.y, w: rect.w, h: Math.max(40, rect.h - subH) };
            const geom = SC.drawGrid(g, gridRect, {
              rows: ROWS,
              cols: COLS,
              cliff: CLIFF_SET,
              values: snap.normVisits,
              vmin: 0,
              vmax: 1,
              color: col,
              start: START,
              goal: GOAL,
              startLabel: 'S',
              goalLabel: 'G',
              arrows: snap.arrows,
              trail: snap.trail,
              C,
              font,
            });
            // 高亮悬崖区外框并在小格下补充清晰的 S 标签与统计说明
            g.save();
            const cliffX = geom.ox + geom.cw;
            const cliffY = geom.oy + 3 * geom.cw;
            g.strokeStyle = C.dark ? '#f87171' : '#dc2626';
            g.lineWidth = 1.25;
            g.strokeRect(cliffX + 0.6, cliffY + 0.6, 10 * geom.cw - 1.2, geom.cw - 1.2);
            if (geom.cw < 20) {
              g.fillStyle = C.ink;
              g.font = font(Math.max(8, Math.min(10, geom.cw * 0.55)), 700);
              g.textAlign = 'center';
              g.textBaseline = 'middle';
              g.fillText('S', geom.ox + geom.cw / 2, cliffY + geom.cw / 2);
            }
            const pathTag = snap.reached ? `贪心 ${snap.steps} 步` : '未达终点';
            g.fillStyle = C.muted;
            g.font = font(9.5, 500);
            g.textAlign = 'center';
            g.textBaseline = 'top';
            g.fillText(
              `悬崖(−100) · 坠崖 ${snap.falls} 次 · ${pathTag}`,
              rect.x + rect.w / 2,
              Math.min(rect.y + rect.h - 12, geom.oy + geom.gh + 4)
            );
            g.restore();
          },
        };
      }

      return {
        nFrames: N_FRAMES,
        checkpoints: CHECKPOINTS,
        frameLabel(fi) {
          return `第 ${CHECKPOINTS[fi]} / ${N_EPISODES} 回合`;
        },
        allCurves,
        curveSpec: {
          ymin,
          ymax: -5,
          xlabel: '回合数',
          ylabel: '在线回报',
          hlines: [{ y: -13, label: '最优 −13' }],
        },
        cards,
      };
    }

    SC.mount(ctx, {
      seed: 42,
      cols: 2,
      aspect: 0.44,
      minHeight: 150,
      maxHeight: 196,
      leftRatio: 0.49,
      fps: 7,
      holdEnd: 12,
      subtitle: `4×12 悬崖行走（γ = 1，每步 −1，悬崖 −100 退回起点）· ${N_SEEDS} 种子在线回报均值 ± SD（左图 = 近期足迹热力 + 贪心路径）`,
      controls: [
        { type: 'slider', key: 'eps', label: '探索率 ε', min: 0.00, max: 0.25, step: 0.01, value: 0.10, format: (v) => v.toFixed(2) },
        { type: 'slider', key: 'alpha', label: '步长 α', min: 0.05, max: 0.60, step: 0.05, value: 0.25, format: (v) => v.toFixed(2) },
      ],
      methods: METHODS,
      simulate,
    });
  });
})();
