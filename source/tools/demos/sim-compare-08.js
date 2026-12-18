/* 第 10 章多算法同步对比：最大化偏差与深度价值稳定四法对照（tools/demos/sim-compare-08.js）。
 * 依托 demo-core.js (window.RLDemo) 与 sim-compare-core.js (window.RLSimCompare)，零外部依赖。
 * 对应教材第 10 章 10.2 / 10.4 / 10.6 节与 tools/sim_compare_suite78.py Suite 8：
 *   双峰噪声分支基准（A 选右得 0.00 最优；选左入 B，10 噪动作双峰回报 −0.10 ± σ，真均值 −0.10，q_*(A,左)=−0.095）：
 *   1. 朴素在线 Q 网络（无目标副本 + 共享特征耦合，自举震荡且显著高估）
 *   2. DQN（经验回放 + 周期冻结目标副本 w̄，抑制震荡但最大化正偏持续）
 *   3. Double DQN（在线 argmax 与目标副本估值解耦，消除正偏）
 *   4. 分布价值学习 C51（51 原子分类投影最小化交叉熵，实时分辨双峰回报分布） */
(() => {
  'use strict';

  const GAMMA = 0.95;
  const K_B = 10;
  const R_RIGHT = 0.0;
  const V_STAR_B = -0.10;
  const Q_STAR_RIGHT = R_RIGHT;
  const Q_STAR_LEFT = GAMMA * V_STAR_B; // -0.095
  const EPS = 0.15;
  const C_SH = 0.30;

  // C51 固定 51 原子支撑网格（覆盖 σ ∈ [0.4, 2.0] 全部双峰范围 [-2.10, +1.90]）
  const N_ATOMS = 51;
  const V_MIN = -2.4;
  const V_MAX = 2.4;
  const DZ = (V_MAX - V_MIN) / (N_ATOMS - 1);
  const Z_ATOMS = new Float64Array(N_ATOMS);
  // 预计算 r=0 非终止投影索引与权重表（Φ T Z 线性插值，零循环内除法）
  const PROJ_L = new Int32Array(N_ATOMS);
  const PROJ_U = new Int32Array(N_ATOMS);
  const PROJ_WL = new Float64Array(N_ATOMS);
  const PROJ_WU = new Float64Array(N_ATOMS);
  for (let i = 0; i < N_ATOMS; i++) {
    Z_ATOMS[i] = V_MIN + i * DZ;
    const tz = Math.max(V_MIN, Math.min(V_MAX, GAMMA * Z_ATOMS[i]));
    const b = (tz - V_MIN) / DZ;
    const l = Math.floor(b), u = Math.ceil(b);
    PROJ_L[i] = l;
    PROJ_U[i] = u;
    if (l === u) { PROJ_WL[i] = 1; PROJ_WU[i] = 0; }
    else { PROJ_WL[i] = u - b; PROJ_WU[i] = b - l; }
  }

  const METHODS = ['naive_q', 'dqn', 'ddqn', 'c51'];
  const TOTAL_EPS = 400;
  const N_FRAMES = 41;
  const N_SEEDS = 16;
  const BUF_CAP = 400;

  function argmax(arr, rng) {
    let best = 0, bestV = arr[0], nTies = 1;
    for (let i = 1; i < arr.length; i++) {
      const v = arr[i];
      if (v > bestV + 1e-12) {
        bestV = v; best = i; nTies = 1;
      } else if (rng && Math.abs(v - bestV) <= 1e-12) {
        nTies++;
        if (rng() * nTies < 1) best = i;
      }
    }
    return best;
  }

  function maxVal(arr) {
    let m = arr[0];
    for (let i = 1; i < arr.length; i++) if (arr[i] > m) m = arr[i];
    return m;
  }

  function dotZ(probs) {
    let s = 0;
    for (let i = 0; i < N_ATOMS; i++) s += probs[i] * Z_ATOMS[i];
    return s;
  }

  function termAtom(r) {
    const tz = Math.max(V_MIN, Math.min(V_MAX, r));
    const b = (tz - V_MIN) / DZ;
    const l = Math.floor(b), u = Math.ceil(b);
    return l === u ? [l, u, 1, 0] : [l, u, u - b, b - l];
  }

  function updateTerminalC51(dst, atom, alpha) {
    const keep = 1 - alpha;
    for (let j = 0; j < N_ATOMS; j++) dst[j] *= keep;
    dst[atom[0]] += alpha * atom[2];
    if (atom[3] > 0) dst[atom[1]] += alpha * atom[3];
  }

  function updateBootstrapC51(dst, targetProbs, alpha, buf) {
    buf.fill(0);
    for (let j = 0; j < N_ATOMS; j++) {
      const pj = targetProbs[j];
      if (pj <= 1e-12) continue;
      buf[PROJ_L[j]] += pj * PROJ_WL[j];
      if (PROJ_WU[j] > 0) buf[PROJ_U[j]] += pj * PROJ_WU[j];
    }
    const keep = 1 - alpha;
    for (let j = 0; j < N_ATOMS; j++) dst[j] = dst[j] * keep + alpha * buf[j];
  }

  function runSimulation(params, seed, makeRng) {
    const syncEvery = Math.max(1, Math.round(params.syncC));
    const sigma = params.sigma;
    const rHigh = V_STAR_B + sigma;
    const rLow = V_STAR_B - sigma;
    const atomRight = termAtom(R_RIGHT);
    const atomHigh = termAtom(rHigh);
    const atomLow = termAtom(rLow);

    const checkpoints = new Array(N_FRAMES);
    for (let f = 0; f < N_FRAMES; f++) {
      checkpoints[f] = Math.round((f * TOTAL_EPS) / (N_FRAMES - 1));
    }

    const biasSum = {}, biasSq = {}, optSum = {}, qSum = {};
    for (const m of METHODS) {
      biasSum[m] = new Float64Array(N_FRAMES);
      biasSq[m] = new Float64Array(N_FRAMES);
      optSum[m] = new Float64Array(N_FRAMES);
      qSum[m] = Array.from({ length: N_FRAMES }, () => new Float64Array(3));
    }
    const c51DistSum = Array.from({ length: N_FRAMES }, () => new Float64Array(N_ATOMS));
    const projBuf = new Float64Array(N_ATOMS);

    // 预分配环形回放缓冲区（零 splice 开销）
    const repS = new Int8Array(BUF_CAP);
    const repA = new Int8Array(BUF_CAP);
    const repR = new Float64Array(BUF_CAP);

    for (let si = 0; si < N_SEEDS; si++) {
      const baseSeed = (seed + 5003 + si * 7919) >>> 0;

      // 1. 朴素在线 Q 网络（无冻结目标副本，活目标自举 + 共享耦合 c_sh）
      {
        const rng = makeRng(baseSeed);
        const thA = new Float64Array(2);
        const thB = new Float64Array(K_B);
        let wSh = 0, rLen = 0, rPtr = 0;
        const alpha = 0.09;
        let ci = 0;
        for (let ep = 0; ep <= TOTAL_EPS; ep++) {
          while (ci < N_FRAMES && ep >= checkpoints[ci]) {
            const q0 = thA[0], q1 = thA[1] + C_SH * wSh;
            const mB = maxVal(thB) + C_SH * wSh;
            const bErr = q1 - Q_STAR_LEFT;
            biasSum.naive_q[ci] += bErr;
            biasSq.naive_q[ci] += bErr * bErr;
            if (q0 >= q1) optSum.naive_q[ci] += 100;
            qSum.naive_q[ci][0] += q0;
            qSum.naive_q[ci][1] += q1;
            qSum.naive_q[ci][2] += mB;
            ci++;
          }
          if (ep === TOTAL_EPS) break;
          const q0 = thA[0], q1 = thA[1] + C_SH * wSh;
          const aA = rng() < EPS ? rng.int(2) : (q0 > q1 + 1e-12 ? 0 : (q1 > q0 + 1e-12 ? 1 : rng.int(2)));
          if (aA === 0) {
            repS[rPtr] = 0; repA[rPtr] = 0; repR[rPtr] = R_RIGHT;
            rPtr = (rPtr + 1) % BUF_CAP; if (rLen < BUF_CAP) rLen++;
          } else {
            repS[rPtr] = 0; repA[rPtr] = 1; repR[rPtr] = 0;
            rPtr = (rPtr + 1) % BUF_CAP; if (rLen < BUF_CAP) rLen++;
            const aB = rng() < EPS ? rng.int(K_B) : argmax(thB, rng);
            const rB = rng() < 0.5 ? rHigh : rLow;
            repS[rPtr] = 1; repA[rPtr] = aB; repR[rPtr] = rB;
            rPtr = (rPtr + 1) % BUF_CAP; if (rLen < BUF_CAP) rLen++;
          }
          const nBat = rLen < 8 ? rLen : 8;
          for (let bi = 0; bi < nBat; bi++) {
            const idx = rng.int(rLen);
            const st = repS[idx], act = repA[idx], rew = repR[idx];
            if (st === 0 && act === 0) {
              thA[0] += alpha * (rew - thA[0]);
            } else if (st === 0 && act === 1) {
              const target = GAMMA * (maxVal(thB) + C_SH * wSh);
              const td = target - (thA[1] + C_SH * wSh);
              thA[1] += alpha * td;
              wSh += alpha * C_SH * td;
            } else {
              const td = rew - (thB[act] + C_SH * wSh);
              thB[act] += alpha * td;
              wSh += alpha * C_SH * td;
            }
          }
        }
      }

      // 2. DQN（同结构网络 + 经验回放 + 每 C 回合同步冻结目标副本 w̄）
      {
        const rng = makeRng(baseSeed);
        const thA = new Float64Array(2);
        const thB = new Float64Array(K_B);
        let wSh = 0;
        const thBt = new Float64Array(K_B);
        let wSht = 0, rLen = 0, rPtr = 0;
        const alpha = 0.05;
        let ci = 0;
        for (let ep = 0; ep <= TOTAL_EPS; ep++) {
          while (ci < N_FRAMES && ep >= checkpoints[ci]) {
            const q0 = thA[0], q1 = thA[1] + C_SH * wSh;
            const mB = maxVal(thB) + C_SH * wSh;
            const bErr = q1 - Q_STAR_LEFT;
            biasSum.dqn[ci] += bErr;
            biasSq.dqn[ci] += bErr * bErr;
            if (q0 >= q1) optSum.dqn[ci] += 100;
            qSum.dqn[ci][0] += q0;
            qSum.dqn[ci][1] += q1;
            qSum.dqn[ci][2] += mB;
            ci++;
          }
          if (ep === TOTAL_EPS) break;
          const q0 = thA[0], q1 = thA[1] + C_SH * wSh;
          const aA = rng() < EPS ? rng.int(2) : (q0 > q1 + 1e-12 ? 0 : (q1 > q0 + 1e-12 ? 1 : rng.int(2)));
          if (aA === 0) {
            repS[rPtr] = 0; repA[rPtr] = 0; repR[rPtr] = R_RIGHT;
            rPtr = (rPtr + 1) % BUF_CAP; if (rLen < BUF_CAP) rLen++;
          } else {
            repS[rPtr] = 0; repA[rPtr] = 1; repR[rPtr] = 0;
            rPtr = (rPtr + 1) % BUF_CAP; if (rLen < BUF_CAP) rLen++;
            const aB = rng() < EPS ? rng.int(K_B) : argmax(thB, rng);
            const rB = rng() < 0.5 ? rHigh : rLow;
            repS[rPtr] = 1; repA[rPtr] = aB; repR[rPtr] = rB;
            rPtr = (rPtr + 1) % BUF_CAP; if (rLen < BUF_CAP) rLen++;
          }
          const nBat = rLen < 8 ? rLen : 8;
          for (let bi = 0; bi < nBat; bi++) {
            const idx = rng.int(rLen);
            const st = repS[idx], act = repA[idx], rew = repR[idx];
            if (st === 0 && act === 0) {
              thA[0] += alpha * (rew - thA[0]);
            } else if (st === 0 && act === 1) {
              const target = GAMMA * (maxVal(thBt) + C_SH * wSht);
              const td = target - (thA[1] + C_SH * wSh);
              thA[1] += alpha * td;
              wSh += alpha * C_SH * td;
            } else {
              const td = rew - (thB[act] + C_SH * wSh);
              thB[act] += alpha * td;
              wSh += alpha * C_SH * td;
            }
          }
          if ((ep + 1) % syncEvery === 0) {
            thBt.set(thB);
            wSht = wSh;
          }
        }
      }

      // 3. Double DQN（在线网络选动作 + 独立副本估值，算法 10.4）
      {
        const rng = makeRng(baseSeed);
        const q1A = new Float64Array(2), q2A = new Float64Array(2);
        const q1B = new Float64Array(K_B), q2B = new Float64Array(K_B);
        const qbMean = new Float64Array(K_B);
        const alpha = 0.09;
        let ci = 0;
        for (let ep = 0; ep <= TOTAL_EPS; ep++) {
          while (ci < N_FRAMES && ep >= checkpoints[ci]) {
            const q0 = 0.5 * (q1A[0] + q2A[0]);
            const q1 = 0.5 * (q1A[1] + q2A[1]);
            for (let k = 0; k < K_B; k++) qbMean[k] = 0.5 * (q1B[k] + q2B[k]);
            const bErr = q1 - Q_STAR_LEFT;
            biasSum.ddqn[ci] += bErr;
            biasSq.ddqn[ci] += bErr * bErr;
            if (q0 >= q1) optSum.ddqn[ci] += 100;
            qSum.ddqn[ci][0] += q0;
            qSum.ddqn[ci][1] += q1;
            qSum.ddqn[ci][2] += maxVal(qbMean);
            ci++;
          }
          if (ep === TOTAL_EPS) break;
          const qa0 = q1A[0] + q2A[0], qa1 = q1A[1] + q2A[1];
          const aA = rng() < EPS ? rng.int(2) : (qa0 > qa1 + 1e-12 ? 0 : (qa1 > qa0 + 1e-12 ? 1 : rng.int(2)));
          if (aA === 0) {
            if (rng() < 0.5) q1A[0] += alpha * (R_RIGHT - q1A[0]);
            else q2A[0] += alpha * (R_RIGHT - q2A[0]);
          } else {
            if (rng() < 0.5) {
              const aStar = argmax(q1B, rng);
              q1A[1] += alpha * (GAMMA * q2B[aStar] - q1A[1]);
            } else {
              const aStar = argmax(q2B, rng);
              q2A[1] += alpha * (GAMMA * q1B[aStar] - q2A[1]);
            }
            for (let k = 0; k < K_B; k++) qbMean[k] = q1B[k] + q2B[k];
            const aB = rng() < EPS ? rng.int(K_B) : argmax(qbMean, rng);
            const rB = rng() < 0.5 ? rHigh : rLow;
            if (rng() < 0.5) q1B[aB] += alpha * (rB - q1B[aB]);
            else q2B[aB] += alpha * (rB - q2B[aB]);
          }
        }
      }

      // 4. 分布价值学习 C51（51 原子分类投影 + 独立双头解耦，算法 10.8）
      {
        const rng = makeRng(baseSeed);
        const initP = () => {
          const p = new Float64Array(N_ATOMS);
          p.fill(1 / N_ATOMS);
          return p;
        };
        const p1A = [initP(), initP()], p2A = [initP(), initP()];
        const q1AVal = new Float64Array(2), q2AVal = new Float64Array(2);
        const p1B = Array.from({ length: K_B }, initP);
        const p2B = Array.from({ length: K_B }, initP);
        const q1BVal = new Float64Array(K_B);
        const q2BVal = new Float64Array(K_B);
        const qbSumC51 = new Float64Array(K_B);
        const visB = new Float64Array(K_B);
        let visSum = 0, rLen = 0, rPtr = 0;
        const alpha = 0.045;
        let ci = 0;
        for (let ep = 0; ep <= TOTAL_EPS; ep++) {
          while (ci < N_FRAMES && ep >= checkpoints[ci]) {
            const q0 = 0.5 * (q1AVal[0] + q2AVal[0]);
            const q1 = 0.5 * (q1AVal[1] + q2AVal[1]);
            let mB = -Infinity;
            for (let k = 0; k < K_B; k++) {
              const qk = 0.5 * (q1BVal[k] + q2BVal[k]);
              if (qk > mB) mB = qk;
            }
            const bErr = q1 - Q_STAR_LEFT;
            biasSum.c51[ci] += bErr;
            biasSq.c51[ci] += bErr * bErr;
            if (q0 >= q1) optSum.c51[ci] += 100;
            qSum.c51[ci][0] += q0;
            qSum.c51[ci][1] += q1;
            qSum.c51[ci][2] += mB;

            const dOut = c51DistSum[ci];
            if (visSum > 0) {
              for (let k = 0; k < K_B; k++) {
                const wk = visB[k] / visSum;
                if (wk <= 0) continue;
                const hwk = 0.5 * wk;
                const a1 = p1B[k], a2 = p2B[k];
                for (let j = 0; j < N_ATOMS; j++) dOut[j] += hwk * (a1[j] + a2[j]);
              }
            } else {
              for (let j = 0; j < N_ATOMS; j++) dOut[j] += 1 / N_ATOMS;
            }
            ci++;
          }
          if (ep === TOTAL_EPS) break;
          const qa0 = q1AVal[0] + q2AVal[0];
          const qa1 = q1AVal[1] + q2AVal[1];
          const aA = rng() < EPS ? rng.int(2) : (qa0 > qa1 + 1e-12 ? 0 : (qa1 > qa0 + 1e-12 ? 1 : rng.int(2)));
          if (aA === 0) {
            repS[rPtr] = 0; repA[rPtr] = 0; repR[rPtr] = 0;
            rPtr = (rPtr + 1) % BUF_CAP; if (rLen < BUF_CAP) rLen++;
          } else {
            repS[rPtr] = 0; repA[rPtr] = 1; repR[rPtr] = 0;
            rPtr = (rPtr + 1) % BUF_CAP; if (rLen < BUF_CAP) rLen++;
            for (let k = 0; k < K_B; k++) qbSumC51[k] = q1BVal[k] + q2BVal[k];
            const aB = rng() < EPS ? rng.int(K_B) : argmax(qbSumC51, rng);
            const isHigh = rng() < 0.5 ? 1 : -1;
            repS[rPtr] = 1; repA[rPtr] = aB; repR[rPtr] = isHigh;
            rPtr = (rPtr + 1) % BUF_CAP; if (rLen < BUF_CAP) rLen++;
            visB[aB] += 1;
            visSum += 1;
          }
          const nBat = rLen < 6 ? rLen : 6;
          for (let bi = 0; bi < nBat; bi++) {
            const idx = rng.int(rLen);
            const st = repS[idx], act = repA[idx], rewFlag = repR[idx];
            const h = rng() < 0.5 ? 0 : 1;
            if (st === 0 && act === 0) {
              if (h === 0) {
                updateTerminalC51(p1A[0], atomRight, alpha);
                q1AVal[0] = dotZ(p1A[0]);
              } else {
                updateTerminalC51(p2A[0], atomRight, alpha);
                q2AVal[0] = dotZ(p2A[0]);
              }
            } else if (st === 0 && act === 1) {
              if (h === 0) {
                const aStar = argmax(q1BVal, rng);
                updateBootstrapC51(p1A[1], p2B[aStar], alpha, projBuf);
                q1AVal[1] = dotZ(p1A[1]);
              } else {
                const aStar = argmax(q2BVal, rng);
                updateBootstrapC51(p2A[1], p1B[aStar], alpha, projBuf);
                q2AVal[1] = dotZ(p2A[1]);
              }
            } else {
              const atom = rewFlag > 0 ? atomHigh : atomLow;
              if (h === 0) {
                updateTerminalC51(p1B[act], atom, alpha);
                q1BVal[act] = dotZ(p1B[act]);
              } else {
                updateTerminalC51(p2B[act], atom, alpha);
                q2BVal[act] = dotZ(p2B[act]);
              }
            }
          }
        }
      }
    }

    const allCurves = {};
    const optMean = {};
    const qMean = {};
    const c51Dist = new Array(N_FRAMES);
    let maxBiasPeak = 0.45;
    for (const m of METHODS) {
      const mean = new Float64Array(N_FRAMES);
      const std = new Float64Array(N_FRAMES);
      const opt = new Float64Array(N_FRAMES);
      const qs = new Array(N_FRAMES);
      for (let f = 0; f < N_FRAMES; f++) {
        const mu = biasSum[m][f] / N_SEEDS;
        const vr = Math.max(0, biasSq[m][f] / N_SEEDS - mu * mu);
        mean[f] = mu;
        std[f] = Math.sqrt(vr) * 0.5;
        opt[f] = optSum[m][f] / N_SEEDS;
        qs[f] = [qSum[m][f][0] / N_SEEDS, qSum[m][f][1] / N_SEEDS, qSum[m][f][2] / N_SEEDS];
        if (mu + std[f] > maxBiasPeak) maxBiasPeak = mu + std[f];
      }
      allCurves[m] = { mean, std };
      optMean[m] = opt;
      qMean[m] = qs;
    }
    for (let f = 0; f < N_FRAMES; f++) {
      const arr = new Float64Array(N_ATOMS);
      for (let j = 0; j < N_ATOMS; j++) arr[j] = c51DistSum[f][j] / N_SEEDS;
      c51Dist[f] = arr;
    }

    return {
      checkpoints, allCurves, optMean, qMean, c51Dist,
      rHigh, rLow,
      ymaxBias: Math.min(1.4, Math.max(0.55, Math.ceil((maxBiasPeak + 0.08) * 10) / 10)),
    };
  }

  /* 左侧（非 C51）：估计 Q(A,右) / Q(A,左) / max Q(B) vs 真值 q_* 柱图 */
  function drawQVsTrue(g, rect, qVals, C, col, font) {
    const SC = window.RLSimCompare;
    const pad = { l: 30, r: 6, t: 18, b: 22 };
    const x0 = rect.x + pad.l, y0 = rect.y + pad.t;
    const pw = Math.max(30, rect.w - pad.l - pad.r);
    const ph = Math.max(30, rect.h - pad.t - pad.b);

    const truths = [Q_STAR_RIGHT, Q_STAR_LEFT, V_STAR_B];
    let ymax = 0.72, ymin = -0.32;
    for (let i = 0; i < 3; i++) {
      if (qVals[i] + 0.16 > ymax) ymax = qVals[i] + 0.16;
      if (qVals[i] - 0.14 < ymin) ymin = qVals[i] - 0.14;
    }
    ymax = Math.min(1.6, Math.ceil(ymax * 5) / 5);
    const span = Math.max(1e-6, ymax - ymin);
    const Y = (v) => y0 + (1 - (Math.max(ymin, Math.min(ymax, v)) - ymin) / span) * ph;
    const yZero = Y(0);

    g.save();
    g.fillStyle = C.soft; g.font = font(9.2, 600);
    g.textAlign = 'left'; g.textBaseline = 'top';
    g.fillText('Q̂ 与真值 q_* 对照', rect.x + 6, rect.y + 2);
    g.fillStyle = C.muted; g.font = font(8.3, 500);
    g.textAlign = 'right'; g.textBaseline = 'top';
    g.fillText('— 真值 q_*', rect.x + rect.w - 4, rect.y + 3);

    g.strokeStyle = C.line; g.lineWidth = 0.75;
    g.fillStyle = C.muted; g.font = font(8.5, 400, true);
    g.textAlign = 'right'; g.textBaseline = 'middle';
    for (const tv of [ymin, 0, ymax]) {
      const py = Y(tv);
      g.beginPath(); g.moveTo(x0, py); g.lineTo(x0 + pw, py); g.stroke();
      g.fillText(SC.fmtNum(tv, 1), x0 - 3, py);
    }
    g.strokeStyle = C.rule; g.lineWidth = 0.9;
    g.beginPath(); g.moveTo(x0, y0); g.lineTo(x0, y0 + ph); g.lineTo(x0 + pw, y0 + ph); g.stroke();
    g.strokeStyle = SC.hexToRgba(C.ink, 0.35); g.lineWidth = 0.9;
    g.beginPath(); g.moveTo(x0, yZero); g.lineTo(x0 + pw, yZero); g.stroke();

    const labels = ['Q(A,右)', 'Q(A,左)', 'max Q(B)'];
    const greenCol = C.dark ? '#4ade80' : '#15803d';
    const barCols = [greenCol, col, SC.hexToRgba(col, 0.78)];
    const step = pw / 3;
    const bw = Math.min(34, step * 0.56);

    for (let i = 0; i < 3; i++) {
      const cx = x0 + (i + 0.5) * step;
      const v = qVals[i];
      const by = Y(v);
      const top = Math.min(by, yZero), bh = Math.max(1.5, Math.abs(by - yZero));
      g.fillStyle = barCols[i];
      g.fillRect(cx - bw / 2, top, bw, bh);

      const ty = Y(truths[i]);
      g.strokeStyle = C.ink;
      g.lineWidth = 2.0;
      g.beginPath();
      g.moveTo(cx - bw * 0.62, ty);
      g.lineTo(cx + bw * 0.62, ty);
      g.stroke();

      const txt = (v >= 0 ? '+' : '−') + Math.abs(v).toFixed(2);
      g.fillStyle = C.ink; g.font = font(8.6, 600, true);
      g.textAlign = 'center';
      if (v >= 0) {
        g.textBaseline = 'bottom';
        g.fillText(txt, cx, Math.max(y0 + 9, top - 2));
      } else {
        g.textBaseline = 'top';
        g.fillText(txt, cx, Math.min(y0 + ph - 9, Math.max(by, ty) + 2));
      }

      g.fillStyle = C.muted; g.font = font(8.5, 500);
      g.textAlign = 'center'; g.textBaseline = 'top';
      g.fillText(labels[i], cx, y0 + ph + 4);
    }
    g.restore();
  }

  /* 左侧（C51 专属）：51 原子双峰回报分布直方图 vs 真实双峰参考线 */
  function drawC51Hist(g, rect, dist, rLow, rHigh, C, col, font) {
    const SC = window.RLSimCompare;
    const pad = { l: 28, r: 6, t: 18, b: 22 };
    const x0 = rect.x + pad.l, y0 = rect.y + pad.t;
    const pw = Math.max(30, rect.w - pad.l - pad.r);
    const ph = Math.max(30, rect.h - pad.t - pad.b);

    let maxP = 0.45;
    for (let j = 0; j < N_ATOMS; j++) if (dist[j] * 1.15 > maxP) maxP = dist[j] * 1.15;
    maxP = Math.min(0.75, Math.ceil(maxP * 20) / 20);
    const X = (z) => x0 + ((z - V_MIN) / (V_MAX - V_MIN)) * pw;
    const Y = (p) => y0 + (1 - Math.max(0, Math.min(maxP, p)) / maxP) * ph;

    g.save();
    g.fillStyle = C.soft; g.font = font(9.2, 600);
    g.textAlign = 'center'; g.textBaseline = 'top';
    g.fillText('C51 51 原子双峰回报分布', rect.x + rect.w / 2, rect.y + 2);

    g.strokeStyle = C.line; g.lineWidth = 0.7;
    g.fillStyle = C.muted; g.font = font(8.2, 400, true);
    g.textAlign = 'right'; g.textBaseline = 'middle';
    for (const pv of [0, maxP / 2, maxP]) {
      const py = Y(pv);
      g.beginPath(); g.moveTo(x0, py); g.lineTo(x0 + pw, py); g.stroke();
      g.fillText(pv.toFixed(2), x0 - 3, py);
    }

    g.strokeStyle = C.rule; g.lineWidth = 0.9;
    g.beginPath(); g.moveTo(x0, y0); g.lineTo(x0, y0 + ph); g.lineTo(x0 + pw, y0 + ph); g.stroke();

    const bw = Math.max(1.6, (pw / N_ATOMS) * 0.86);
    g.fillStyle = SC.hexToRgba(col, 0.85);
    for (let j = 0; j < N_ATOMS; j++) {
      const p = dist[j];
      if (p <= 1e-4) continue;
      const bx = X(Z_ATOMS[j]) - bw / 2;
      const by = Y(p);
      g.fillRect(bx, by, bw, Math.max(1, y0 + ph - by));
    }

    const redCol = C.dark ? '#f87171' : '#b91c1c';
    const grnCol = C.dark ? '#4ade80' : '#15803d';
    const drawV = (zv, color, dash, lbl, align) => {
      const px = X(zv);
      g.save();
      g.setLineDash(dash); g.strokeStyle = color; g.lineWidth = 1.1;
      g.beginPath(); g.moveTo(px, y0); g.lineTo(px, y0 + ph); g.stroke();
      g.restore();
      if (lbl) {
        g.fillStyle = color; g.font = font(8.0, 700, true);
        g.textAlign = align; g.textBaseline = 'top';
        g.fillText(lbl, px + (align === 'left' ? 2.5 : -2.5), y0 + 2);
      }
    };
    drawV(rLow, redCol, [3, 2], SC.fmtNum(rLow, 1), 'left');
    drawV(rHigh, grnCol, [3, 2], '+' + rHigh.toFixed(1), 'right');
    drawV(V_STAR_B, SC.hexToRgba(C.ink, 0.55), [1.5, 2], '', 'center');

    g.fillStyle = C.muted; g.font = font(8.2, 400, true);
    g.textAlign = 'center'; g.textBaseline = 'top';
    [-2, 0, 2].forEach((zv) => g.fillText(String(zv).replace('-', '−'), X(zv), y0 + ph + 3));
    g.fillStyle = C.muted; g.font = font(8.2, 500);
    g.textAlign = 'right'; g.textBaseline = 'top';
    g.fillText('z_i', x0 + pw, y0 + ph + 11);
    g.restore();
  }

  window.RLDemo.register('sim-compare-08', (ctx) => {
    const SC = window.RLSimCompare;
    if (!SC) return;

    SC.mount(ctx, {
      subtitle: '教材例 10.2 扩展：状态 A 选右得 0.00（最优），选左进入状态 B（10 噪动作双峰回报 −0.10 ± σ，真均值 −0.10，q_*(A,左)=−0.095）· 16 种子均值 ± 0.5 SD 同步对照。',
      seed: 1008,
      cols: 2,
      aspect: 0.47,
      minHeight: 164,
      maxHeight: 222,
      leftRatio: 0.47,
      fps: 7,
      holdEnd: 12,
      controls: [
        {
          type: 'slider', key: 'syncC', label: '目标同步周期 C',
          min: 5, max: 60, step: 5, value: 30,
          format: (v) => v + ' 回合',
        },
        {
          type: 'slider', key: 'sigma', label: '双峰噪声 σ',
          min: 0.4, max: 2.0, step: 0.1, value: 1.4,
          format: (v) => v.toFixed(1),
        },
      ],
      methods: [
        {
          id: 'naive_q', name: '朴素在线 Q 网络', short: '朴素 Q 网络', colorKey: 5,
          formula: 'Y_t = R_{t+1} + γ max_{a\'} Q_w(S\', a\')（活目标自举 + 共享耦合）',
        },
        {
          id: 'dqn', name: 'DQN（冻结目标网络 + 回放）', short: 'DQN', colorKey: 2,
          formula: 'Y_t = R_{t+1} + γ max_{a\'} Q_{w̄}(S\', a\')（稳震荡，仍存正偏）',
        },
        {
          id: 'ddqn', name: 'Double DQN（选评解耦）', short: 'Double DQN', colorKey: 1,
          formula: 'Y_t = R_{t+1} + γ Q_{w̄}(S\', argmax_{a\'} Q_w(S\', a\'))（消除正偏）',
        },
        {
          id: 'c51', name: '分布价值学习 C51（51 原子）', short: '分布 C51', colorKey: 4,
          formula: 'Φ T Z(s, a) 最小化交叉熵（51 原子分辨双峰完整分布）',
        },
      ],
      simulate(params, seed) {
        const res = runSimulation(params, seed, ctx.rng);
        const cards = {};
        for (const m of METHODS) {
          cards[m] = {
            metricText(fi) {
              const b = res.allCurves[m].mean[fi];
              const o = res.optMean[m][fi];
              const sign = b >= 0 ? '+' : '−';
              return '正偏 ' + sign + Math.abs(b).toFixed(2) + ' · 选右 ' + Math.round(o) + '%';
            },
            drawLeft(g, rect, fi, C, col, font) {
              if (m === 'c51') {
                drawC51Hist(g, rect, res.c51Dist[fi], res.rLow, res.rHigh, C, col, font);
              } else {
                drawQVsTrue(g, rect, res.qMean[m][fi], C, col, font);
              }
            },
          };
        }
        return {
          nFrames: N_FRAMES,
          checkpoints: res.checkpoints,
          frameLabel: (fi) => '回合 E = ' + res.checkpoints[fi] + ' / ' + TOTAL_EPS,
          allCurves: res.allCurves,
          curveSpec: {
            ymin: -0.20,
            ymax: res.ymaxBias,
            xlabel: '已完成回合 E',
            ylabel: '高估偏差 Q̂(A,左)−q_*',
            hlines: [{ y: 0, label: '无偏 0' }],
          },
          cards,
        };
      },
    });
  });
})();
