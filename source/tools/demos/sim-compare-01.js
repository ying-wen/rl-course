/* 多算法同步对比 01（tools/demos/sim-compare-01.js）：
 * 6×9 Dyna-Maze 上六大核心强化学习范式同步演化对照：
 * 价值迭代 (DP)、Dyna-Q、Q-learning、首访蒙特卡洛控制 (MC)、REINFORCE、行动者–评论者 (Actor–Critic)。
 * 严格遵循工具链约定：零外部依赖、零全局泄漏、统一教材记号（Y_t, Q(S_t,A_t), V(s), δ_t）。 */
(() => {
  'use strict';

  const ROWS = 6;
  const COLS = 9;
  const N_CELLS = ROWS * COLS;
  const START = [2, 0];
  const GOAL = [0, 8];
  const WALL_COORDS = [[1, 2], [2, 2], [3, 2], [4, 5], [0, 7], [1, 7], [2, 7]];
  const WALL_SET = new Set(WALL_COORDS.map(([r, c]) => `${r},${c}`));
  const ACTIONS = [[-1, 0], [0, 1], [1, 0], [0, -1]]; // 0:上 1:右 2:下 3:左
  const GAMMA = 0.95;
  const TOTAL_STEPS = 6000;
  const N_FRAMES = 37;
  const N_SEEDS = 6;

  /* 构建静态 6×9 Dyna-Maze 转移表与精确最优价值 v_* */
  function buildEnv() {
    const freeRC = [];
    const cellToState = new Int32Array(N_CELLS).fill(-1);
    for (let r = 0; r < ROWS; r++) {
      for (let c = 0; c < COLS; c++) {
        if (!WALL_SET.has(`${r},${c}`)) {
          cellToState[r * COLS + c] = freeRC.length;
          freeRC.push([r, c]);
        }
      }
    }
    const nS = freeRC.length;
    const startIdx = cellToState[START[0] * COLS + START[1]];
    const goalIdx = cellToState[GOAL[0] * COLS + GOAL[1]];
    const nextS = new Int32Array(nS * 4);
    const reward = new Float64Array(nS * 4);
    const done = new Uint8Array(nS * 4);

    for (let s = 0; s < nS; s++) {
      const [r, c] = freeRC[s];
      const base = s * 4;
      if (s === goalIdx) {
        for (let a = 0; a < 4; a++) {
          nextS[base + a] = s;
          done[base + a] = 1;
        }
        continue;
      }
      for (let a = 0; a < 4; a++) {
        const nr = r + ACTIONS[a][0];
        const nc = c + ACTIONS[a][1];
        let ns = s;
        if (nr >= 0 && nr < ROWS && nc >= 0 && nc < COLS) {
          const cid = cellToState[nr * COLS + nc];
          if (cid >= 0) ns = cid;
        }
        nextS[base + a] = ns;
        if (ns === goalIdx) {
          reward[base + a] = 1.0;
          done[base + a] = 1;
        }
      }
    }

    // 价值迭代求精确最优价值 v_*
    const vStar = new Float64Array(nS);
    const vNext = new Float64Array(nS);
    for (let iter = 0; iter < 500; iter++) {
      let maxDiff = 0;
      for (let s = 0; s < nS; s++) {
        if (s === goalIdx) { vNext[s] = 0; continue; }
        const base = s * 4;
        let best = -Infinity;
        for (let a = 0; a < 4; a++) {
          const q = reward[base + a] + (done[base + a] ? 0 : GAMMA * vStar[nextS[base + a]]);
          if (q > best) best = q;
        }
        const d = Math.abs(best - vStar[s]);
        if (d > maxDiff) maxDiff = d;
        vNext[s] = best;
      }
      vStar.set(vNext);
      if (maxDiff < 1e-12) break;
    }
    let vStarMax = 0;
    for (let s = 0; s < nS; s++) if (vStar[s] > vStarMax) vStarMax = vStar[s];

    // 预计算均匀随机策略在起点的精确价值（第 0 帧各学习器共享）
    const piUnif = new Float64Array(nS * 4).fill(0.25);
    const vUnifBuf = new Float64Array(nS);
    const vUnifStart = evalPolicyStartRaw(nS, goalIdx, startIdx, nextS, reward, done, piUnif, vUnifBuf, 1e-7, 400);

    return { nS, freeRC, cellToState, startIdx, goalIdx, nextS, reward, done, vStar, vStarS0: vStar[startIdx], vStarMax, vUnifStart };
  }

  function evalPolicyStartRaw(nS, goalIdx, startIdx, nextS, reward, done, pi, vBuf, tol, maxIter) {
    for (let iter = 0; iter < maxIter; iter++) {
      let maxDiff = 0;
      for (let s = 0; s < nS; s++) {
        if (s === goalIdx) continue;
        const b = s * 4;
        const p0 = pi[b], p1 = pi[b + 1], p2 = pi[b + 2], p3 = pi[b + 3];
        let acc = 0;
        if (p0 !== 0) acc += p0 * (reward[b] + (done[b] ? 0 : GAMMA * vBuf[nextS[b]]));
        if (p1 !== 0) acc += p1 * (reward[b + 1] + (done[b + 1] ? 0 : GAMMA * vBuf[nextS[b + 1]]));
        if (p2 !== 0) acc += p2 * (reward[b + 2] + (done[b + 2] ? 0 : GAMMA * vBuf[nextS[b + 2]]));
        if (p3 !== 0) acc += p3 * (reward[b + 3] + (done[b + 3] ? 0 : GAMMA * vBuf[nextS[b + 3]]));
        const diff = Math.abs(acc - vBuf[s]);
        if (diff > maxDiff) maxDiff = diff;
        vBuf[s] = acc;
      }
      if (maxDiff < tol) break;
    }
    return vBuf[startIdx];
  }

  function greedyPolicyFromQ(nS, Q, piOut) {
    for (let s = 0; s < nS; s++) {
      const base = s * 4;
      let mx = Q[base];
      for (let a = 1; a < 4; a++) if (Q[base + a] > mx) mx = Q[base + a];
      let cnt = 0;
      for (let a = 0; a < 4; a++) {
        if (mx - Q[base + a] <= 1e-12) cnt++;
      }
      const p = 1.0 / cnt;
      for (let a = 0; a < 4; a++) {
        piOut[base + a] = (mx - Q[base + a] <= 1e-12) ? p : 0.0;
      }
    }
  }

  function softmaxAll(nS, theta, piOut) {
    for (let s = 0; s < nS; s++) {
      const base = s * 4;
      let mx = theta[base];
      for (let a = 1; a < 4; a++) if (theta[base + a] > mx) mx = theta[base + a];
      let sum = 0;
      for (let a = 0; a < 4; a++) {
        const e = Math.exp(theta[base + a] - mx);
        piOut[base + a] = e;
        sum += e;
      }
      const inv = 1.0 / sum;
      for (let a = 0; a < 4; a++) piOut[base + a] *= inv;
    }
  }

  function softmaxRow(theta, base, out4) {
    let mx = theta[base];
    for (let a = 1; a < 4; a++) if (theta[base + a] > mx) mx = theta[base + a];
    let sum = 0;
    for (let a = 0; a < 4; a++) {
      const e = Math.exp(theta[base + a] - mx);
      out4[a] = e;
      sum += e;
    }
    const inv = 1.0 / sum;
    for (let a = 0; a < 4; a++) out4[a] *= inv;
  }

  function sampleCat4(p4, R) {
    const u = R();
    let acc = p4[0];
    if (u < acc) return 0;
    acc += p4[1];
    if (u < acc) return 1;
    acc += p4[2];
    if (u < acc) return 2;
    return 3;
  }

  function epsGreedy(Q, s, eps, R) {
    if (R() < eps) return R.int(4);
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

  function rolloutGreedyTrail(env, pi, maxSteps = 35) {
    let s = env.startIdx;
    const trail = [env.freeRC[s]];
    const seen = new Uint8Array(env.nS);
    seen[s] = 1;
    for (let step = 0; step < maxSteps; step++) {
      if (s === env.goalIdx) break;
      const base = s * 4;
      let bestA = 0;
      let bestP = pi[base];
      for (let a = 1; a < 4; a++) {
        if (pi[base + a] > bestP) { bestP = pi[base + a]; bestA = a; }
      }
      const ns = env.nextS[base + bestA];
      trail.push(env.freeRC[ns]);
      if (ns === env.goalIdx || seen[ns]) break;
      seen[ns] = 1;
      s = ns;
    }
    return trail;
  }

  function buildVisualSnap(env, heatVec, pi, recentTrail, optPct, extra) {
    const values = new Float64Array(N_CELLS).fill(NaN);
    const arrows = new Int8Array(N_CELLS).fill(-1);
    for (let s = 0; s < env.nS; s++) {
      const [r, c] = env.freeRC[s];
      const cell = r * COLS + c;
      if (s === env.goalIdx) continue;
      values[cell] = Math.max(0, Math.min(1, heatVec[s]));
      const base = s * 4;
      let mx = pi[base], mn = pi[base], bestA = 0;
      for (let a = 1; a < 4; a++) {
        const p = pi[base + a];
        if (p > mx) { mx = p; bestA = a; }
        if (p < mn) mn = p;
      }
      if (mx - mn > 0.05) arrows[cell] = bestA;
    }
    const trail = optPct > 5.0 ? rolloutGreedyTrail(env, pi) : recentTrail.slice(-18);
    return { values, arrows, trail, opt: optPct, ...extra };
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

  const ENV = buildEnv();

  const METHODS = [
    {
      id: 'dp',
      name: '价值迭代 · 动态规划 (DP)',
      short: 'DP 价值迭代',
      colorKey: 0,
      xlabel: '等价更新步',
      heatTag: '热图：V(s) / v_*',
      formula: "V(s) ← max_a Σ_{s',r} p(s',r|s,a)[r + γ V(s')]",
    },
    {
      id: 'dynaq',
      name: 'Dyna-Q · 模型与规划',
      short: 'Dyna-Q',
      colorKey: 1,
      heatTag: '热图：max_a Q(s,a)',
      formula: "Y_t = R_{t+1} + γ max_{a'} Q(S_{t+1},a')（+n步规划）",
    },
    {
      id: 'qlearn',
      name: 'Q-learning · 离策略 TD',
      short: 'Q-learning',
      colorKey: 3,
      heatTag: '热图：max_a Q(s,a)',
      formula: "Q(S_t,A_t) ← Q + α[R_{t+1} + γ max_{a'} Q(S_{t+1},a') − Q]",
    },
    {
      id: 'mc',
      name: '首访蒙特卡洛控制 (MC)',
      short: 'MC Control',
      colorKey: 2,
      heatTag: '热图：max_a Q(s,a)',
      formula: 'Q(S_t,A_t) ← Q + α[G_t − Q(S_t,A_t)]（首访回报）',
    },
    {
      id: 'reinforce',
      name: 'REINFORCE · 策略梯度',
      short: 'REINFORCE',
      colorKey: 4,
      heatTag: '热图：确定度 max_a π_θ',
      formula: 'θ ← θ + α_θ G_t ∇_θ ln π_θ(A_t|S_t)',
    },
    {
      id: 'ac',
      name: '行动者–评论者 (Actor–Critic)',
      short: 'Actor–Critic',
      colorKey: 5,
      heatTag: '热图：评论者 V(s)',
      formula: 'δ_t = R_{t+1} + γ V(S_{t+1}) − V(S_t), θ ← θ + α_θ δ_t e_t',
    },
  ];

  window.RLDemo.register('sim-compare-01', (ctx) => {
    const SC = window.RLSimCompare;
    if (!SC) return;

    // 缓存固定 (seed, alpha) 下不依赖规划步数 n 的 5 种方法，拖动 n 滑块时即时响应
    let baseCacheKey = '';
    let baseCache = null;

    function simulate(params, seed) {
      const nPlan = Math.round(params.nPlan);
      const alphaBase = params.alpha;
      const scale = alphaBase / 0.50;

      const checkpoints = new Array(N_FRAMES);
      for (let i = 0; i < N_FRAMES; i++) {
        checkpoints[i] = Math.round((i * TOTAL_STEPS) / (N_FRAMES - 1));
      }

      const nS = ENV.nS;
      const invVMax = 1.0 / (ENV.vStarMax + 1e-12);
      const invVS0 = 100.0 / ENV.vStarS0;
      const unifPct = ENV.vUnifStart * invVS0;

      const piBuf = new Float64Array(nS * 4);
      const vEvalBuf = new Float64Array(nS);
      const heatBuf = new Float64Array(nS);
      const p4 = new Float64Array(4);
      const detSeen = new Int32Array(nS);
      let detStamp = 0;

      function tryFastDetStart(pi) {
        detStamp++;
        let s = ENV.startIdx;
        let disc = 1.0;
        for (let step = 0; step <= nS; step++) {
          if (s === ENV.goalIdx) return 0.0;
          const base = s * 4;
          let detA = -1;
          if (pi[base] === 1.0) detA = 0;
          else if (pi[base + 1] === 1.0) detA = 1;
          else if (pi[base + 2] === 1.0) detA = 2;
          else if (pi[base + 3] === 1.0) detA = 3;
          if (detA < 0) return -1.0;
          detSeen[s] = detStamp;
          const sa = base + detA;
          if (ENV.done[sa]) return disc * ENV.reward[sa];
          const ns = ENV.nextS[sa];
          if (detSeen[ns] === detStamp) return 0.0;
          disc *= GAMMA;
          s = ns;
        }
        return 0.0;
      }

      function evalCurPolicy(pi, t, hasSignal) {
        if (t === 0 || !hasSignal) return unifPct;
        const det = tryFastDetStart(pi);
        if (det >= 0) return det * invVS0;
        return evalPolicyStartRaw(nS, ENV.goalIdx, ENV.startIdx, ENV.nextS, ENV.reward, ENV.done, pi, vEvalBuf, 8e-4, 85) * invVS0;
      }

      const cacheKey = `${seed}|${alphaBase.toFixed(3)}`;
      if (cacheKey !== baseCacheKey || !baseCache) {
        const matsBase = {
          dp: new Float64Array(N_SEEDS * N_FRAMES),
          qlearn: new Float64Array(N_SEEDS * N_FRAMES),
          mc: new Float64Array(N_SEEDS * N_FRAMES),
          reinforce: new Float64Array(N_SEEDS * N_FRAMES),
          ac: new Float64Array(N_SEEDS * N_FRAMES),
        };
        const snapsBase = { dp: [], qlearn: [], mc: [], reinforce: [], ac: [] };

        // 1. DP 价值迭代（全宽扫描，确定性）
        const dpVHist = [];
        const dpPiHist = [];
        const dpV = new Float64Array(nS);
        const dpQ = new Float64Array(nS * 4);
        for (let sw = 0; sw < 25; sw++) {
          for (let s = 0; s < nS; s++) {
            const base = s * 4;
            if (s === ENV.goalIdx) {
              dpQ[base] = dpQ[base + 1] = dpQ[base + 2] = dpQ[base + 3] = 0;
            } else {
              for (let a = 0; a < 4; a++) {
                dpQ[base + a] = ENV.reward[base + a] + (ENV.done[base + a] ? 0 : GAMMA * dpV[ENV.nextS[base + a]]);
              }
            }
          }
          const piSnap = new Float64Array(nS * 4);
          greedyPolicyFromQ(nS, dpQ, piSnap);
          dpVHist.push(dpV.slice());
          dpPiHist.push(piSnap);
          for (let s = 0; s < nS; s++) {
            dpV[s] = (s === ENV.goalIdx) ? 0 : maxQRow(dpQ, s);
          }
        }

        const dpCurve = new Float64Array(N_FRAMES);
        vEvalBuf.fill(0);
        for (let fi = 0; fi < N_FRAMES; fi++) {
          const t = checkpoints[fi];
          const sw = Math.min(Math.floor(t / 46), dpVHist.length - 1);
          const opt = evalCurPolicy(dpPiHist[sw], t, sw > 0);
          dpCurve[fi] = opt;
          for (let s = 0; s < nS; s++) heatBuf[s] = dpVHist[sw][s] * invVMax;
          snapsBase.dp.push(buildVisualSnap(ENV, heatBuf, dpPiHist[sw], [START], opt > 1.0 ? opt : 0, { sweeps: sw, optRaw: opt }));
          snapsBase.dp[fi].opt = opt;
        }
        for (let si = 0; si < N_SEEDS; si++) {
          matsBase.dp.set(dpCurve, si * N_FRAMES);
        }

        const alphaQL = Math.min(0.98, 0.80 * scale);
        const alphaMC = Math.min(0.60, 0.14 * scale);
        const alphaRF = 0.65 * scale;
        const alphaACV = Math.min(0.85, 0.35 * scale);
        const alphaACTh = 2.20 * scale;
        const lamAC = 0.70;

        for (let si = 0; si < N_SEEDS; si++) {
          const isRep = (si === 0);
          const seedBase = (seed + si * 7919) >>> 0;

          // 3. Q-learning (离策略单步 TD)
          {
            const R = ctx.rng((seedBase + 263) >>> 0);
            const Q = new Float64Array(nS * 4);
            let s = ENV.startIdx, curFi = 0, hasSignal = false;
            let recent = [ENV.freeRC[s]];
            vEvalBuf.fill(0);

            for (let t = 0; t <= TOTAL_STEPS; t++) {
              while (curFi < N_FRAMES && t >= checkpoints[curFi]) {
                greedyPolicyFromQ(nS, Q, piBuf);
                const opt = evalCurPolicy(piBuf, t, hasSignal);
                matsBase.qlearn[si * N_FRAMES + curFi] = opt;
                if (isRep) {
                  for (let k = 0; k < nS; k++) heatBuf[k] = maxQRow(Q, k) * invVMax;
                  snapsBase.qlearn.push(buildVisualSnap(ENV, heatBuf, piBuf, recent, opt, {}));
                }
                curFi++;
              }
              if (t === TOTAL_STEPS) break;
              const a = epsGreedy(Q, s, 0.08, R);
              const sa = s * 4 + a;
              const ns = ENV.nextS[sa];
              const r = ENV.reward[sa];
              const dn = ENV.done[sa];
              if (r > 0) hasSignal = true;
              const target = r + (dn ? 0 : GAMMA * maxQRow(Q, ns));
              Q[sa] += alphaQL * (target - Q[sa]);
              if (dn) {
                s = ENV.startIdx;
                if (isRep) recent = [ENV.freeRC[s]];
              } else {
                s = ns;
                if (isRep) {
                  recent.push(ENV.freeRC[s]);
                  if (recent.length > 36) recent = recent.slice(-18);
                }
              }
            }
          }

          // 4. First-Visit MC Control
          {
            const R = ctx.rng((seedBase + 397) >>> 0);
            const Q = new Float64Array(nS * 4);
            const MAX_EP = 250;
            const epSA = new Int32Array(MAX_EP);
            const epR = new Float64Array(MAX_EP);
            const firstSeen = new Int32Array(nS * 4);
            let epLen = 0, s = ENV.startIdx, curFi = 0, hasSignal = false;
            let recent = [ENV.freeRC[s]];
            vEvalBuf.fill(0);

            for (let t = 0; t <= TOTAL_STEPS; t++) {
              while (curFi < N_FRAMES && t >= checkpoints[curFi]) {
                greedyPolicyFromQ(nS, Q, piBuf);
                const opt = evalCurPolicy(piBuf, t, hasSignal);
                matsBase.mc[si * N_FRAMES + curFi] = opt;
                if (isRep) {
                  for (let k = 0; k < nS; k++) heatBuf[k] = maxQRow(Q, k) * invVMax;
                  snapsBase.mc.push(buildVisualSnap(ENV, heatBuf, piBuf, recent, opt, {}));
                }
                curFi++;
              }
              if (t === TOTAL_STEPS) break;
              const a = epsGreedy(Q, s, 0.18, R);
              const sa = s * 4 + a;
              const ns = ENV.nextS[sa];
              const r = ENV.reward[sa];
              const dn = ENV.done[sa];
              epSA[epLen] = sa;
              epR[epLen] = r;
              epLen++;
              if (dn || epLen >= MAX_EP) {
                firstSeen.fill(-1);
                for (let k = 0; k < epLen; k++) {
                  if (firstSeen[epSA[k]] === -1) firstSeen[epSA[k]] = k;
                }
                let G = 0;
                for (let k = epLen - 1; k >= 0; k--) {
                  G = epR[k] + GAMMA * G;
                  const esa = epSA[k];
                  if (firstSeen[esa] === k) Q[esa] += alphaMC * (G - Q[esa]);
                }
                if (G > 0) hasSignal = true;
                epLen = 0;
                s = ENV.startIdx;
                if (isRep) recent = [ENV.freeRC[s]];
              } else {
                s = ns;
                if (isRep) {
                  recent.push(ENV.freeRC[s]);
                  if (recent.length > 36) recent = recent.slice(-18);
                }
              }
            }
          }

          // 5. REINFORCE (策略梯度)
          {
            const R = ctx.rng((seedBase + 523) >>> 0);
            const theta = new Float64Array(nS * 4);
            const MAX_EP = 250;
            const epS = new Int32Array(MAX_EP);
            const epA = new Int32Array(MAX_EP);
            const epR = new Float64Array(MAX_EP);
            const epG = new Float64Array(MAX_EP);
            let epLen = 0, s = ENV.startIdx, curFi = 0, hasSignal = false;
            let recent = [ENV.freeRC[s]];
            vEvalBuf.fill(0);

            for (let t = 0; t <= TOTAL_STEPS; t++) {
              while (curFi < N_FRAMES && t >= checkpoints[curFi]) {
                if (hasSignal || isRep) softmaxAll(nS, theta, piBuf);
                const opt = evalCurPolicy(piBuf, t, hasSignal);
                matsBase.reinforce[si * N_FRAMES + curFi] = opt;
                if (isRep) {
                  for (let k = 0; k < nS; k++) {
                    if (k === ENV.goalIdx) { heatBuf[k] = 0; continue; }
                    const b = k * 4;
                    const mx = Math.max(piBuf[b], piBuf[b + 1], piBuf[b + 2], piBuf[b + 3]);
                    heatBuf[k] = (mx - 0.25) / 0.75;
                  }
                  snapsBase.reinforce.push(buildVisualSnap(ENV, heatBuf, piBuf, recent, opt, {}));
                }
                curFi++;
              }
              if (t === TOTAL_STEPS) break;
              const a = hasSignal ? (softmaxRow(theta, s * 4, p4), sampleCat4(p4, R)) : R.int(4);
              const sa = s * 4 + a;
              const ns = ENV.nextS[sa];
              const r = ENV.reward[sa];
              const dn = ENV.done[sa];
              epS[epLen] = s;
              epA[epLen] = a;
              epR[epLen] = r;
              epLen++;
              if (dn || epLen >= MAX_EP) {
                let G = 0;
                for (let k = epLen - 1; k >= 0; k--) {
                  G = epR[k] + GAMMA * G;
                  epG[k] = G;
                }
                if (epG[0] > 0) {
                  hasSignal = true;
                  for (let k = 0; k < epLen; k++) {
                    const es = epS[k], ea = epA[k], gk = epG[k];
                    const base = es * 4;
                    softmaxRow(theta, base, p4);
                    for (let j = 0; j < 4; j++) {
                      const grad = (j === ea ? 1.0 : 0.0) - p4[j];
                      let nv = theta[base + j] + alphaRF * gk * grad;
                      if (nv > 8.0) nv = 8.0; else if (nv < -8.0) nv = -8.0;
                      theta[base + j] = nv;
                    }
                  }
                }
                epLen = 0;
                s = ENV.startIdx;
                if (isRep) recent = [ENV.freeRC[s]];
              } else {
                s = ns;
                if (isRep) {
                  recent.push(ENV.freeRC[s]);
                  if (recent.length > 36) recent = recent.slice(-18);
                }
              }
            }
          }

          // 6. Actor-Critic (带资格迹 e_t 的在线行动者–评论者)
          {
            const R = ctx.rng((seedBase + 659) >>> 0);
            const theta = new Float64Array(nS * 4);
            const V = new Float64Array(nS);
            const eV = new Float64Array(nS);
            const eTh = new Float64Array(nS * 4);
            const activeFlag = new Uint8Array(nS);
            const activeList = new Int32Array(nS);
            let nActive = 0;
            const MAX_EP = 400;
            const decay = GAMMA * lamAC;
            let epLen = 0, s = ENV.startIdx, curFi = 0, hasSignal = false;
            let recent = [ENV.freeRC[s]];
            vEvalBuf.fill(0);

            for (let t = 0; t <= TOTAL_STEPS; t++) {
              while (curFi < N_FRAMES && t >= checkpoints[curFi]) {
                if (hasSignal || isRep) softmaxAll(nS, theta, piBuf);
                const opt = evalCurPolicy(piBuf, t, hasSignal);
                matsBase.ac[si * N_FRAMES + curFi] = opt;
                if (isRep) {
                  for (let k = 0; k < nS; k++) heatBuf[k] = V[k] * invVMax;
                  snapsBase.ac.push(buildVisualSnap(ENV, heatBuf, piBuf, recent, opt, {}));
                }
                curFi++;
              }
              if (t === TOTAL_STEPS) break;
              if (hasSignal) {
                softmaxRow(theta, s * 4, p4);
              } else {
                p4[0] = p4[1] = p4[2] = p4[3] = 0.25;
              }
              const a = hasSignal ? sampleCat4(p4, R) : R.int(4);
              const sa = s * 4 + a;
              const ns = ENV.nextS[sa];
              const r = ENV.reward[sa];
              const dn = ENV.done[sa];
              const delta = r + (dn ? 0 : GAMMA * V[ns]) - V[s];
              if (delta !== 0) hasSignal = true;

              if (!activeFlag[s]) {
                activeFlag[s] = 1;
                activeList[nActive++] = s;
              }
              for (let idx = 0; idx < nActive; idx++) {
                const st = activeList[idx];
                eV[st] *= decay;
                const b = st * 4;
                eTh[b] *= decay; eTh[b + 1] *= decay; eTh[b + 2] *= decay; eTh[b + 3] *= decay;
              }
              eV[s] += 1.0;
              const sb = s * 4;
              eTh[sb] -= p4[0]; eTh[sb + 1] -= p4[1]; eTh[sb + 2] -= p4[2]; eTh[sb + 3] -= p4[3];
              eTh[sb + a] += 1.0;

              if (delta !== 0) {
                const stepV = alphaACV * delta;
                const stepTh = alphaACTh * delta;
                for (let idx = 0; idx < nActive; idx++) {
                  const st = activeList[idx];
                  V[st] += stepV * eV[st];
                  const b = st * 4;
                  for (let j = 0; j < 4; j++) {
                    let nv = theta[b + j] + stepTh * eTh[b + j];
                    if (nv > 8.0) nv = 8.0; else if (nv < -8.0) nv = -8.0;
                    theta[b + j] = nv;
                  }
                }
              }

              epLen++;
              if (dn || epLen >= MAX_EP) {
                for (let idx = 0; idx < nActive; idx++) {
                  const st = activeList[idx];
                  activeFlag[st] = 0;
                  eV[st] = 0;
                  const b = st * 4;
                  eTh[b] = eTh[b + 1] = eTh[b + 2] = eTh[b + 3] = 0;
                }
                nActive = 0;
                epLen = 0;
                s = ENV.startIdx;
                if (isRep) recent = [ENV.freeRC[s]];
              } else {
                s = ns;
                if (isRep) {
                  recent.push(ENV.freeRC[s]);
                  if (recent.length > 36) recent = recent.slice(-18);
                }
              }
            }
          }
        }

        const curvesBase = {};
        for (const id of ['dp', 'qlearn', 'mc', 'reinforce', 'ac']) {
          const ms = meanStd(matsBase[id], N_SEEDS, N_FRAMES);
          curvesBase[id] = { mean: ms.mean, std: id === 'dp' ? null : ms.std };
        }
        baseCache = { curvesBase, snapsBase };
        baseCacheKey = cacheKey;
      }

      // 2. Dyna-Q (模型学习 + nPlan 步随机规划，响应 n 与 α 滑块)
      const dynaMat = new Float64Array(N_SEEDS * N_FRAMES);
      const dynaSnaps = [];
      const alphaDyna = alphaBase;
      for (let si = 0; si < N_SEEDS; si++) {
        const isRep = (si === 0);
        const seedBase = (seed + si * 7919) >>> 0;
        const R = ctx.rng((seedBase + 131) >>> 0);
        const Q = new Float64Array(nS * 4);
        const seenFlag = new Uint8Array(nS * 4);
        const seenList = new Int32Array(nS * 4);
        const modR = new Float64Array(nS * 4);
        const modNS = new Int32Array(nS * 4);
        const modDn = new Uint8Array(nS * 4);
        let nSeen = 0, hasSignal = false;
        let s = ENV.startIdx, curFi = 0;
        let recent = [ENV.freeRC[s]];
        vEvalBuf.fill(0);

        for (let t = 0; t <= TOTAL_STEPS; t++) {
          while (curFi < N_FRAMES && t >= checkpoints[curFi]) {
            greedyPolicyFromQ(nS, Q, piBuf);
            const opt = evalCurPolicy(piBuf, t, hasSignal);
            dynaMat[si * N_FRAMES + curFi] = opt;
            if (isRep) {
              for (let k = 0; k < nS; k++) heatBuf[k] = maxQRow(Q, k) * invVMax;
              dynaSnaps.push(buildVisualSnap(ENV, heatBuf, piBuf, recent, opt, {}));
            }
            curFi++;
          }
          if (t === TOTAL_STEPS) break;
          const a = epsGreedy(Q, s, 0.10, R);
          const sa = s * 4 + a;
          const ns = ENV.nextS[sa];
          const r = ENV.reward[sa];
          const dn = ENV.done[sa];
          if (r > 0) hasSignal = true;
          const target = r + (dn ? 0 : GAMMA * maxQRow(Q, ns));
          Q[sa] += alphaDyna * (target - Q[sa]);
          if (!seenFlag[sa]) {
            seenFlag[sa] = 1;
            seenList[nSeen++] = sa;
          }
          modR[sa] = r; modNS[sa] = ns; modDn[sa] = dn;
          for (let p = 0; p < nPlan; p++) {
            const psa = seenList[R.int(nSeen)];
            const ptgt = modR[psa] + (modDn[psa] ? 0 : GAMMA * maxQRow(Q, modNS[psa]));
            Q[psa] += alphaDyna * (ptgt - Q[psa]);
          }
          if (dn) {
            s = ENV.startIdx;
            if (isRep) recent = [ENV.freeRC[s]];
          } else {
            s = ns;
            if (isRep) {
              recent.push(ENV.freeRC[s]);
              if (recent.length > 36) recent = recent.slice(-18);
            }
          }
        }
      }

      const allCurves = {
        ...baseCache.curvesBase,
        dynaq: meanStd(dynaMat, N_SEEDS, N_FRAMES),
      };
      const snaps = {
        ...baseCache.snapsBase,
        dynaq: dynaSnaps,
      };

      const cards = {};
      for (const m of METHODS) {
        cards[m.id] = {
          metricText(fi) {
            const pct = allCurves[m.id].mean[fi];
            if (m.id === 'dp') return `扫描 ${snaps.dp[fi].sweeps} 轮 · ${pct.toFixed(0)}%`;
            if (m.id === 'dynaq') return `n=${nPlan} · ${pct.toFixed(0)}%`;
            return `最优率 ${pct.toFixed(0)}%`;
          },
          drawLeft(g, rect, fi, C, col, font) {
            const snap = snaps[m.id][fi];
            const subH = 14;
            const gridRect = { x: rect.x, y: rect.y, w: rect.w, h: Math.max(40, rect.h - subH) };
            const geom = SC.drawGrid(g, gridRect, {
              rows: ROWS,
              cols: COLS,
              walls: WALL_SET,
              values: snap.values,
              vmin: 0,
              vmax: 1,
              color: col,
              start: START,
              goal: GOAL,
              goalLabel: '+1',
              startLabel: 'S',
              arrows: snap.arrows,
              trail: snap.trail,
              C,
              font,
            });
            g.save();
            g.fillStyle = C.muted;
            g.font = font(9.5, 500);
            g.textAlign = 'center';
            g.textBaseline = 'top';
            g.fillText(m.heatTag, rect.x + rect.w / 2, Math.min(rect.y + rect.h - 12, geom.oy + geom.gh + 3));
            g.restore();
          },
        };
      }

      return {
        nFrames: N_FRAMES,
        checkpoints,
        frameLabel(fi) {
          return `t = ${checkpoints[fi]} / ${TOTAL_STEPS}`;
        },
        allCurves,
        curveSpec: {
          ymin: 0,
          ymax: 105,
          xlabel: '交互步数 t',
          ylabel: '最优率 %',
          hlines: [{ y: 100, label: '100%' }],
        },
        cards,
      };
    }

    SC.mount(ctx, {
      seed: 42,
      cols: 2,
      aspect: 0.44,
      minHeight: 150,
      maxHeight: 198,
      leftRatio: 0.48,
      fps: 7,
      holdEnd: 12,
      subtitle: `6×9 Dyna-Maze（γ = 0.95，起点 S(2,0) → 终点 +1(0,8)）· ${N_SEEDS} 组随机种子均值 ± SD（统一指标：v_π(S) / v_*(S) × 100%）`,
      controls: [
        { type: 'slider', key: 'nPlan', label: '规划步数 n', min: 0, max: 15, step: 1, value: 5, format: (v) => String(Math.round(v)) },
        { type: 'slider', key: 'alpha', label: '步长 α', min: 0.10, max: 0.90, step: 0.05, value: 0.50, format: (v) => v.toFixed(2) },
      ],
      methods: METHODS,
      simulate,
    });
  });
})();
