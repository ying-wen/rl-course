/* 第 7 章 · 多法同步对比：单步 TD(0)、n 步 TD、累积迹 TD(λ) 与真在线荷兰迹 TD(λ)（5×9 迂回迷宫）。
 * 依托 demo-core.js（window.RLDemo）与 sim-compare-core.js（window.RLSimCompare）：
 * 精确求解线性方程 (I − γ P_π) v_π = r_π 得真值，多随机种子共享同批轨迹实时仿真 RMSE 均值±标准差，
 * 并在左侧 5×9 迷宫同步绘制状态价值热力图、当前回合轨迹与资格迹信用回传光点。 */
(() => {
  'use strict';

  const H = 5;
  const W = 9;
  const N_CELLS = H * W;
  const GAMMA = 0.95;
  const ALPHA = 0.60;
  const P_GUIDE = 0.70;
  const N_EPISODES = 60;
  const N_SEEDS = 12;
  const START = [4, 0];
  const GOAL = [0, 8];
  const START_IDX = START[0] * W + START[1];
  const GOAL_IDX = GOAL[0] * W + GOAL[1];
  const DIRS = [[-1, 0], [0, 1], [1, 0], [0, -1]];
  const WALL_LIST = [
    [1, 2], [2, 2], [3, 2], [4, 2],
    [0, 5], [1, 5], [2, 5], [3, 5],
  ];
  const WALL_SET = new Set(WALL_LIST.map(([r, c]) => `${r},${c}`));
  const WALL_MASK = new Uint8Array(N_CELLS);
  for (const [r, c] of WALL_LIST) WALL_MASK[r * W + c] = 1;

  // 预建 5×9 迂回迷宫转移、引导-随机评估策略 π 与精确真值 v_π
  function buildEnv() {
    const validCells = [];
    const cellToCompact = new Int16Array(N_CELLS).fill(-1);
    for (let idx = 0; idx < N_CELLS; idx++) {
      if (!WALL_MASK[idx]) {
        cellToCompact[idx] = validCells.length;
        validCells.push(idx);
      }
    }
    const nS = validCells.length; // 37
    const nextCell = new Int16Array(N_CELLS * 4);
    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) {
        const s = r * W + c;
        for (let a = 0; a < 4; a++) {
          if (s === GOAL_IDX || WALL_MASK[s]) {
            nextCell[s * 4 + a] = s;
          } else {
            const nr = r + DIRS[a][0];
            const nc = c + DIRS[a][1];
            const ns = nr * W + nc;
            nextCell[s * 4 + a] =
              nr >= 0 && nr < H && nc >= 0 && nc < W && !WALL_MASK[ns] ? ns : s;
          }
        }
      }
    }

    // 从终点做 BFS 最短步距
    const dist = new Int16Array(N_CELLS).fill(-1);
    const queue = [GOAL_IDX];
    dist[GOAL_IDX] = 0;
    for (let head = 0; head < queue.length; head++) {
      const cur = queue[head];
      const cr = (cur / W) | 0;
      const cc = cur % W;
      for (let a = 0; a < 4; a++) {
        const nr = cr + DIRS[a][0];
        const nc = cc + DIRS[a][1];
        if (nr >= 0 && nr < H && nc >= 0 && nc < W) {
          const nb = nr * W + nc;
          if (!WALL_MASK[nb] && dist[nb] === -1) {
            dist[nb] = dist[cur] + 1;
            queue.push(nb);
          }
        }
      }
    }

    // 评估策略 π：70% 沿最短路引导 + 30% 四向均匀探索（产生真实重访）
    const policy = new Float64Array(N_CELLS * 4);
    const policyCdf = new Float64Array(N_CELLS * 4);
    for (let k = 0; k < nS; k++) {
      const s = validCells[k];
      if (s === GOAL_IDX) {
        for (let a = 0; a < 4; a++) policy[s * 4 + a] = 0.25;
      } else {
        const dCur = dist[s];
        let nGood = 0;
        for (let a = 0; a < 4; a++) {
          if (dist[nextCell[s * 4 + a]] < dCur) nGood++;
        }
        const base = (1 - P_GUIDE) / 4;
        const bonus = nGood > 0 ? P_GUIDE / nGood : 0;
        let sum = 0;
        for (let a = 0; a < 4; a++) {
          const p = base + (dist[nextCell[s * 4 + a]] < dCur ? bonus : 0);
          policy[s * 4 + a] = p;
          sum += p;
        }
        for (let a = 0; a < 4; a++) policy[s * 4 + a] /= sum;
      }
      let acc = 0;
      for (let a = 0; a < 4; a++) {
        acc += policy[s * 4 + a];
        policyCdf[s * 4 + a] = a === 3 ? 1 : acc;
      }
    }

    // 高斯消元（列主元）精确求解 (I − γ P_π) v_π = r_π
    const A = Array.from({ length: nS }, () => new Float64Array(nS + 1));
    for (let i = 0; i < nS; i++) {
      A[i][i] = 1.0;
      const s = validCells[i];
      if (s === GOAL_IDX) continue;
      for (let a = 0; a < 4; a++) {
        const p = policy[s * 4 + a];
        const ns = nextCell[s * 4 + a];
        if (ns === GOAL_IDX) {
          A[i][nS] += p;
        } else {
          A[i][cellToCompact[ns]] -= GAMMA * p;
        }
      }
    }
    for (let col = 0; col < nS; col++) {
      let piv = col;
      let maxAbs = Math.abs(A[col][col]);
      for (let r = col + 1; r < nS; r++) {
        const v = Math.abs(A[r][col]);
        if (v > maxAbs) { maxAbs = v; piv = r; }
      }
      if (piv !== col) { const tmp = A[col]; A[col] = A[piv]; A[piv] = tmp; }
      const diag = A[col][col];
      for (let r = col + 1; r < nS; r++) {
        const f = A[r][col] / diag;
        if (f === 0) continue;
        for (let c = col; c <= nS; c++) A[r][c] -= f * A[col][c];
      }
    }
    const vSol = new Float64Array(nS);
    for (let i = nS - 1; i >= 0; i--) {
      let rhs = A[i][nS];
      for (let c = i + 1; c < nS; c++) rhs -= A[i][c] * vSol[c];
      vSol[i] = rhs / A[i][i];
    }

    const vTrue = new Float64Array(N_CELLS);
    const nonGoalCells = [];
    let maxVTrue = 1e-3;
    for (let i = 0; i < nS; i++) {
      const s = validCells[i];
      vTrue[s] = vSol[i];
      if (s !== GOAL_IDX) {
        nonGoalCells.push(s);
        if (vSol[i] > maxVTrue) maxVTrue = vSol[i];
      }
    }

    return { validCells, nonGoalCells, nNonGoal: nonGoalCells.length, nextCell, policyCdf, vTrue, maxVTrue };
  }

  const ENV = buildEnv();

  // 40 帧检查点：前期逐回合密集采样（1..20），后期每 2 回合采样至 60
  const SNAP_EPISODES = [];
  for (let e = 1; e <= 20; e++) SNAP_EPISODES.push(e);
  for (let e = 22; e <= N_EPISODES; e += 2) SNAP_EPISODES.push(e);
  const SNAP_INDEX = new Int16Array(N_EPISODES + 1).fill(-1);
  SNAP_EPISODES.forEach((ep, i) => { SNAP_INDEX[ep] = i; });

  function sampleEpisode(rng, maxSteps = 160) {
    const states = [];
    const rewards = [];
    const nextStates = [];
    const dones = [];
    let s = START_IDX;
    for (let step = 0; step < maxSteps; step++) {
      const u = rng();
      const base = s * 4;
      let a = 3;
      if (u < ENV.policyCdf[base]) a = 0;
      else if (u < ENV.policyCdf[base + 1]) a = 1;
      else if (u < ENV.policyCdf[base + 2]) a = 2;
      const ns = ENV.nextCell[base + a];
      const done = ns === GOAL_IDX ? 1 : 0;
      states.push(s);
      rewards.push(done ? 1.0 : 0.0);
      nextStates.push(ns);
      dones.push(done);
      s = ns;
      if (done) break;
    }
    return { states, rewards, nextStates, dones, len: states.length };
  }

  function calcRmse(V) {
    let sumSq = 0;
    const ng = ENV.nonGoalCells;
    for (let i = 0; i < ng.length; i++) {
      const s = ng[i];
      const d = V[s] - ENV.vTrue[s];
      sumSq += d * d;
    }
    return Math.sqrt(sumSq / ng.length);
  }

  function countLit(V) {
    let cnt = 0;
    const ng = ENV.nonGoalCells;
    for (let i = 0; i < ng.length; i++) {
      if (V[ng[i]] > 0.03) cnt++;
    }
    return cnt;
  }

  const METHOD_IDS = ['td0', 'nstep', 'td_lambda_acc', 'true_online'];

  function runAll(ctx, params, baseSeed) {
    const lam = params.lam;
    const nStep = Math.max(1, Math.round(params.nStep));
    const nFrames = SNAP_EPISODES.length;

    const sumRmse = {};
    const sumSqRmse = {};
    const repSnaps = {};
    for (const id of METHOD_IDS) {
      sumRmse[id] = new Float64Array(nFrames);
      sumSqRmse[id] = new Float64Array(nFrames);
      repSnaps[id] = new Array(nFrames);
    }

    const gammaPows = new Float64Array(nStep + 2);
    gammaPows[0] = 1.0;
    for (let k = 1; k < gammaPows.length; k++) gammaPows[k] = gammaPows[k - 1] * GAMMA;

    const V = new Float64Array(N_CELLS);
    const eTrace = new Float64Array(N_CELLS);
    const lastTrace = new Float64Array(N_CELLS);
    const valid = ENV.validCells;
    const nValid = valid.length;
    const gl = GAMMA * lam;

    for (let sd = 0; sd < N_SEEDS; sd++) {
      const rng = ctx.rng((baseSeed + sd * 7919) >>> 0);
      const episodes = new Array(N_EPISODES);
      for (let ep = 0; ep < N_EPISODES; ep++) episodes[ep] = sampleEpisode(rng);

      // 代表种子第 1 回合保证清晰抵达终点（18..30 步），使首回合信用回传波一目了然
      if (sd === 0) {
        let tries = 0;
        while (tries < 60 && (!episodes[0].dones[episodes[0].len - 1] || episodes[0].len < 18 || episodes[0].len > 30)) {
          episodes[0] = sampleEpisode(rng);
          tries++;
        }
      }

      for (let mi = 0; mi < METHOD_IDS.length; mi++) {
        const m = METHOD_IDS[mi];
        V.fill(0);

        for (let ep = 0; ep < N_EPISODES; ep++) {
          const tr = episodes[ep];
          const T = tr.len;
          const st = tr.states;
          const rw = tr.rewards;
          const nsArr = tr.nextStates;
          const dn = tr.dones;
          const snapIdx = sd === 0 ? SNAP_INDEX[ep + 1] : -1;
          if (snapIdx >= 0) lastTrace.fill(0);

          if (m === 'td0') {
            for (let t = 0; t < T; t++) {
              const s = st[t];
              const vNs = dn[t] ? 0.0 : V[nsArr[t]];
              const delta = rw[t] + GAMMA * vNs - V[s];
              V[s] += ALPHA * delta;
              if (snapIdx >= 0 && dn[t]) lastTrace[s] = 1.0;
            }
          } else if (m === 'nstep') {
            for (let t = 0; t < T; t++) {
              const tau = t - nStep + 1;
              if (tau >= 0) {
                const endK = tau + nStep < T ? tau + nStep : T;
                let G = 0.0;
                for (let k = tau; k < endK; k++) G += gammaPows[k - tau] * rw[k];
                if (tau + nStep < T && !dn[endK - 1]) {
                  G += gammaPows[nStep] * V[st[tau + nStep]];
                }
                const sTau = st[tau];
                V[sTau] += ALPHA * (G - V[sTau]);
                if (snapIdx >= 0 && tau + nStep >= T && dn[T - 1]) {
                  const w = gammaPows[T - 1 - tau];
                  if (w > lastTrace[sTau]) lastTrace[sTau] = w;
                }
              }
            }
            const tailStart = T - nStep + 1 > 0 ? T - nStep + 1 : 0;
            for (let tau = tailStart; tau < T; tau++) {
              let G = 0.0;
              for (let k = tau; k < T; k++) G += gammaPows[k - tau] * rw[k];
              const sTau = st[tau];
              V[sTau] += ALPHA * (G - V[sTau]);
              if (snapIdx >= 0 && dn[T - 1]) {
                const w = gammaPows[T - 1 - tau];
                if (w > lastTrace[sTau]) lastTrace[sTau] = w;
              }
            }
          } else if (m === 'td_lambda_acc') {
            eTrace.fill(0);
            for (let t = 0; t < T; t++) {
              const s = st[t];
              for (let i = 0; i < nValid; i++) eTrace[valid[i]] *= gl;
              eTrace[s] += 1.0;
              const vNs = dn[t] ? 0.0 : V[nsArr[t]];
              const delta = rw[t] + GAMMA * vNs - V[s];
              const stepDelta = ALPHA * delta;
              for (let i = 0; i < nValid; i++) {
                const idx = valid[i];
                if (eTrace[idx] > 1e-9) V[idx] += stepDelta * eTrace[idx];
              }
              if (snapIdx >= 0 && dn[t]) lastTrace.set(eTrace);
            }
          } else {
            // 真在线荷兰迹 TD(λ)（Van Seijen & Sutton 2014 表格精确形式）
            eTrace.fill(0);
            let vOld = 0.0;
            for (let t = 0; t < T; t++) {
              const s = st[t];
              const vS = V[s];
              const vNs = dn[t] ? 0.0 : V[nsArr[t]];
              const delta = rw[t] + GAMMA * vNs - vS;
              for (let i = 0; i < nValid; i++) eTrace[valid[i]] *= gl;
              eTrace[s] = (1.0 - ALPHA) * eTrace[s] + 1.0;
              const diff = vS - vOld;
              const coeff = ALPHA * (delta + diff);
              for (let i = 0; i < nValid; i++) {
                const idx = valid[i];
                if (eTrace[idx] > 1e-9) V[idx] += coeff * eTrace[idx];
              }
              V[s] -= ALPHA * diff;
              vOld = vNs;
              if (snapIdx >= 0 && dn[t]) lastTrace.set(eTrace);
            }
          }

          const fi = SNAP_INDEX[ep + 1];
          if (fi >= 0) {
            const r = calcRmse(V);
            sumRmse[m][fi] += r;
            sumSqRmse[m][fi] += r * r;
            if (sd === 0) {
              const trail = new Array(T + 1);
              for (let k = 0; k < T; k++) trail[k] = [(st[k] / W) | 0, st[k] % W];
              trail[T] = [(nsArr[T - 1] / W) | 0, nsArr[T - 1] % W];
              repSnaps[m][fi] = {
                V: V.slice(),
                trace: lastTrace.slice(),
                trail,
                lit: countLit(V),
              };
            }
          }
        }
      }
    }

    const allCurves = {};
    let yMax = 0.35;
    for (const id of METHOD_IDS) {
      const mean = new Array(nFrames);
      const std = new Array(nFrames);
      for (let i = 0; i < nFrames; i++) {
        const mu = sumRmse[id][i] / N_SEEDS;
        const vr = Math.max(0, sumSqRmse[id][i] / N_SEEDS - mu * mu);
        mean[i] = mu;
        std[i] = Math.sqrt(vr);
        if (mu + std[i] > yMax) yMax = mu + std[i];
      }
      allCurves[id] = { mean, std };
    }

    const cards = {};
    for (const id of METHOD_IDS) {
      cards[id] = {
        metricText(fi) {
          const rm = allCurves[id].mean[fi];
          const lit = repSnaps[id][fi].lit;
          return `RMSE ${window.RLSimCompare.fmtNum(rm, 3)} · 亮 ${lit}/${ENV.nNonGoal}`;
        },
        drawLeft(g, rect, fi, C, col, font) {
          const snap = repSnaps[id][fi];
          const footH = 14;
          const gridRect = { x: rect.x, y: rect.y, w: rect.w, h: Math.max(40, rect.h - footH) };
          const lay = window.RLSimCompare.drawGrid(g, gridRect, {
            rows: H,
            cols: W,
            walls: WALL_SET,
            values: snap.V,
            vmin: 0,
            vmax: ENV.maxVTrue,
            color: col,
            start: START,
            goal: GOAL,
            startLabel: 'S',
            goalLabel: '+1',
            showVal: false,
            C,
            font,
          });

          // 绘制当前回合轨迹折线（淡金色虚线，显示重访与走廊路径）
          const { ox, oy, cw } = lay;
          const traceCol = C.dark ? '#fbbf24' : '#d97706';
          if (snap.trail.length > 1) {
            g.save();
            g.strokeStyle = window.RLSimCompare.hexToRgba(traceCol, C.dark ? 0.52 : 0.48);
            g.lineWidth = Math.max(1.1, cw * 0.08);
            g.lineJoin = 'round';
            g.beginPath();
            for (let k = 0; k < snap.trail.length; k++) {
              const px = ox + (snap.trail[k][1] + 0.5) * cw;
              const py = oy + (snap.trail[k][0] + 0.5) * cw;
              if (k === 0) g.moveTo(px, py);
              else g.lineTo(px, py);
            }
            g.stroke();
            g.restore();
          }

          // 叠加格内紧凑估值读数与资格迹信用光点
          let trMax = 1.0;
          for (let i = 0; i < N_CELLS; i++) {
            if (snap.trace[i] > trMax) trMax = snap.trace[i];
          }
          g.save();
          for (let r = 0; r < H; r++) {
            for (let c = 0; c < W; c++) {
              const idx = r * W + c;
              if (WALL_MASK[idx] || idx === GOAL_IDX) continue;
              const x = ox + c * cw;
              const y = oy + r * cw;
              const val = snap.V[idx];
              if (val > 0.04 && cw >= 18) {
                g.fillStyle = C.ink;
                g.font = font(Math.max(7.5, Math.min(9.5, cw * 0.34)), 600, true);
                g.textAlign = 'center';
                g.textBaseline = 'middle';
                g.fillText(val.toFixed(2).replace(/^0/, ''), x + cw * 0.5, y + cw * 0.62);
              }
              const trVal = snap.trace[idx];
              if (trVal > 0.04) {
                const ratio = Math.min(1, trVal / trMax);
                const rad = Math.max(1.8, cw * (0.09 + 0.13 * ratio));
                g.fillStyle = traceCol;
                g.beginPath();
                g.arc(x + cw * 0.78, y + cw * 0.24, rad, 0, Math.PI * 2);
                g.fill();
                g.strokeStyle = C.bg;
                g.lineWidth = 0.8;
                g.stroke();
              }
            }
          }
          g.fillStyle = C.muted;
          g.font = font(9.5, 500);
          g.textAlign = 'center';
          g.textBaseline = 'bottom';
          g.fillText(
            `已回传 ${snap.lit}/${ENV.nNonGoal} 格 · 金点 = 终局迹 eₜ(s)`,
            rect.x + rect.w / 2,
            rect.y + rect.h - 1
          );
          g.restore();
        },
      };
    }

    return {
      nFrames,
      checkpoints: SNAP_EPISODES,
      allCurves,
      cards,
      frameLabel: (fi) => `第 ${SNAP_EPISODES[fi]} / ${N_EPISODES} 回合`,
      curveSpec: {
        ymin: 0,
        ymax: Math.min(0.65, yMax * 1.08),
        xlabel: '回合数',
        ylabel: 'RMSE',
      },
    };
  }

  window.RLDemo.register('sim-compare-04', (ctx) => {
    window.RLSimCompare.mount(ctx, {
      subtitle: `5×9 迂回迷宫同策略评估（γ = ${GAMMA}，α = ${ALPHA}，${N_SEEDS} 种子共享轨迹均值 ± 1 SD；金点 = 终局信用回传权重）`,
      seed: 2025,
      fps: 6,
      holdEnd: 12,
      aspect: 0.45,
      minHeight: 150,
      maxHeight: 218,
      leftRatio: 0.48,
      controls: [
        {
          type: 'slider',
          key: 'lam',
          label: '迹衰减 λ',
          min: 0.0,
          max: 0.95,
          step: 0.05,
          value: 0.80,
          format: (v) => v.toFixed(2),
        },
        {
          type: 'slider',
          key: 'nStep',
          label: '多步窗口 n',
          min: 1,
          max: 10,
          step: 1,
          value: 4,
          format: (v) => `${Math.round(v)} 步`,
        },
      ],
      methods: [
        {
          id: 'td0',
          name: 'TD(0) · 单步自举',
          short: 'TD(0)',
          colorKey: 0,
          formula: 'Y_t = R_{t+1} + γ V(S_{t+1}),  δ_t = Y_t − V(S_t)',
        },
        {
          id: 'nstep',
          name: 'n 步 TD · 固定窗口',
          short: 'n 步 TD',
          colorKey: 1,
          formula: 'Y_τ = G_{τ:τ+n},  V(S_τ) ← V(S_τ) + α [Y_τ − V(S_τ)]',
        },
        {
          id: 'td_lambda_acc',
          name: '累积迹 TD(λ) · Accumulating',
          short: '累积迹 TD(λ)',
          colorKey: 2,
          formula: 'e_t(s) = γ·λ e_{t−1}(s) + 1[S_t=s],  ΔV(s) = α δ_t e_t(s)',
        },
        {
          id: 'true_online',
          name: '真在线荷兰迹 TD(λ) · Dutch',
          short: '真在线荷兰迹',
          colorKey: 3,
          formula: 'e_t(s) = (1 − α) γ·λ e_{t−1}(s) + 1[S_t=s],  含在线修正',
        },
      ],
      simulate: (params, seed) => runAll(ctx, params, seed),
    });
  });
})();
