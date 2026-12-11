/* 多算法同步对比 02（tools/demos/sim-compare-02.js）：
 * 第 5 章教材原版 3×3 泥地任务上 DP 策略评估、首访 MC 与单步 TD(0) 的预测演化对比。
 * 严格遵循工具链约定：零外部依赖、零全局泄漏、统一教材记号（Y_t, d_π, V(s), δ_t）。 */
(() => {
  'use strict';

  const ROWS = 3;
  const COLS = 3;
  const N_CELLS = ROWS * COLS;
  const N_STATES = 7;
  // 状态索引：0:S1(0,0), 1:S2(0,1), 2:S3(1,0), 3:S4(1,2 泥地), 4:S5(2,0), 5:S6(2,1), 6:S7(2,2 起点)
  const STATE_POS = [[0, 0], [0, 1], [1, 0], [1, 2], [2, 0], [2, 1], [2, 2]];
  const NEXT_DET = [1, -1, 0, 3, 2, 4, 3]; // -1 表示进入终点 G(0,2)
  const MUD_IDX = 3; // S4
  const S7_IDX = 6;
  const WALL_SET = new Set(['1,1']);
  const MUD_SET = new Set(['1,2']);
  const GOAL = [0, 2];
  // 均匀探索起点的精确状态访问权重 d_{π0}(s) = [4,5,3,20,2,1,1] / 36
  const D_WEIGHTS = [4 / 36, 5 / 36, 3 / 36, 20 / 36, 2 / 36, 1 / 36, 1 / 36];
  const CELL_LABELS = {
    '0,0': 'S1→',
    '0,1': 'S2→',
    '1,0': 'S3↑',
    '1,2': 'S4泥↑',
    '2,0': 'S5↑',
    '2,1': 'S6←',
    '2,2': 'S7起↑',
  };

  const V_INIT = 0.50;
  const TOTAL_EPISODES = 300;
  const N_FRAMES = 41;
  const N_SEEDS = 12;

  function exactTruth(gamma) {
    const vS4 = 0.1 / (1.0 - 0.9 * gamma);
    return new Float64Array([
      gamma,              // S1
      1.0,                // S2
      gamma * gamma,      // S3
      vS4,                // S4 (γ=0.9 -> 10/19 ≈ 0.5263)
      gamma ** 3,         // S5
      gamma ** 4,         // S6
      gamma * vS4,        // S7 (γ=0.9 -> 9/19 ≈ 0.4737)
    ]);
  }

  function weightedRMSE(V, vTrue) {
    let acc = 0;
    for (let i = 0; i < N_STATES; i++) {
      const d = V[i] - vTrue[i];
      acc += D_WEIGHTS[i] * d * d;
    }
    return Math.sqrt(acc);
  }

  function vecToGrid(V) {
    const g = new Float64Array(N_CELLS).fill(NaN);
    for (let i = 0; i < N_STATES; i++) {
      const [r, c] = STATE_POS[i];
      g[r * COLS + c] = V[i];
    }
    return g;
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
      id: 'dp',
      name: '动态规划策略评估 (DP)',
      short: 'DP 策略评估',
      colorKey: 0,
      xlabel: '对齐回合（6回合/轮）',
      formula: "V_{k+1}(s) = Σ_{s',r} p(s',r|s,π_0(s))[r + γ V_k(s')]",
    },
    {
      id: 'mc',
      name: '首访蒙特卡洛预测 (MC)',
      short: '首访 MC',
      colorKey: 2,
      formula: 'V(S_t) ← V(S_t) + α[Y_t − V(S_t)], Y_t = G_t',
    },
    {
      id: 'td',
      name: '单步时序差分 TD(0)',
      short: 'TD(0)',
      colorKey: 1,
      formula: 'V(S_t) ← V(S_t) + α[Y_t − V(S_t)], Y_t = R_{t+1} + γ V(S_{t+1})',
    },
  ];

  window.RLDemo.register('sim-compare-02', (ctx) => {
    const SC = window.RLSimCompare;
    if (!SC) return;

    function simulate(params, seed) {
      const alpha = params.alpha;
      const gamma = params.gamma;
      const vTrue = exactTruth(gamma);

      const checkpoints = new Array(N_FRAMES);
      for (let i = 0; i < N_FRAMES; i++) {
        checkpoints[i] = Math.round((i * TOTAL_EPISODES) / (N_FRAMES - 1));
      }

      const rmseMat = {
        dp: new Float64Array(N_SEEDS * N_FRAMES),
        mc: new Float64Array(N_SEEDS * N_FRAMES),
        td: new Float64Array(N_SEEDS * N_FRAMES),
      };
      const s4Mat = {
        dp: new Float64Array(N_SEEDS * N_FRAMES),
        mc: new Float64Array(N_SEEDS * N_FRAMES),
        td: new Float64Array(N_SEEDS * N_FRAMES),
      };
      const snaps = { dp: [], mc: [], td: [] };

      // 1. DP 迭代策略评估（已知泥地转移模型 p，V_0 = 0.50）
      const dpHist = [];
      let vDP = new Float64Array(N_STATES).fill(V_INIT);
      dpHist.push(vDP.slice());
      for (let sw = 0; sw < 55; sw++) {
        const vNext = new Float64Array(N_STATES);
        for (let s = 0; s < N_STATES; s++) {
          if (s === MUD_IDX) {
            vNext[s] = 0.9 * (gamma * vDP[MUD_IDX]) + 0.1 * 1.0;
          } else {
            const ns = NEXT_DET[s];
            vNext[s] = ns === -1 ? 1.0 : gamma * vDP[ns];
          }
        }
        vDP = vNext;
        dpHist.push(vDP.slice());
      }

      const dpRmse = new Float64Array(N_FRAMES);
      const dpS4 = new Float64Array(N_FRAMES);
      for (let fi = 0; fi < N_FRAMES; fi++) {
        const sw = Math.min(Math.round(checkpoints[fi] / 6), dpHist.length - 1);
        const V = dpHist[sw];
        dpRmse[fi] = weightedRMSE(V, vTrue);
        dpS4[fi] = V[MUD_IDX];
        snaps.dp.push({ grid: vecToGrid(V), sweeps: sw, s4: V[MUD_IDX] });
      }
      for (let si = 0; si < N_SEEDS; si++) {
        rmseMat.dp.set(dpRmse, si * N_FRAMES);
        s4Mat.dp.set(dpS4, si * N_FRAMES);
      }

      // 2 & 3. 首访 MC 与单步在线 TD(0) 共享同一批采样轨迹与相同步长 α
      const MAX_STEPS = 500;
      const trS = new Int32Array(MAX_STEPS);
      const trR = new Float64Array(MAX_STEPS);
      const trNS = new Int32Array(MAX_STEPS);
      const trDn = new Uint8Array(MAX_STEPS);
      const firstSeen = new Int32Array(N_STATES);

      for (let si = 0; si < N_SEEDS; si++) {
        const isRep = (si === 0);
        const R = ctx.rng((seed + si * 7919) >>> 0);
        const vMC = new Float64Array(N_STATES).fill(V_INIT);
        const vTD = new Float64Array(N_STATES).fill(V_INIT);

        const r0 = weightedRMSE(vMC, vTrue);
        rmseMat.mc[si * N_FRAMES] = r0;
        rmseMat.td[si * N_FRAMES] = r0;
        s4Mat.mc[si * N_FRAMES] = V_INIT;
        s4Mat.td[si * N_FRAMES] = V_INIT;
        if (isRep) {
          snaps.mc.push({ grid: vecToGrid(vMC), s4: vMC[MUD_IDX] });
          snaps.td.push({ grid: vecToGrid(vTD), s4: vTD[MUD_IDX] });
        }

        let curFi = 1;
        for (let ep = 1; ep <= TOTAL_EPISODES; ep++) {
          let s = R.int(N_STATES);
          let len = 0;
          for (let step = 0; step < MAX_STEPS; step++) {
            let ns, r, dn;
            if (s === MUD_IDX) {
              if (R() < 0.9) {
                ns = MUD_IDX; r = 0.0; dn = 0;
              } else {
                ns = -1; r = 1.0; dn = 1;
              }
            } else {
              ns = NEXT_DET[s];
              dn = ns === -1 ? 1 : 0;
              r = dn ? 1.0 : 0.0;
            }
            trS[len] = s; trR[len] = r; trNS[len] = ns; trDn[len] = dn;
            len++;
            if (dn) break;
            s = ns;
          }

          // 单步在线 TD(0)：V(S_t) ← V(S_t) + α[R_{t+1} + γ V(S_{t+1}) − V(S_t)]
          for (let k = 0; k < len; k++) {
            const es = trS[k], er = trR[k], ens = trNS[k], edn = trDn[k];
            const y = er + (edn ? 0.0 : gamma * vTD[ens]);
            vTD[es] += alpha * (y - vTD[es]);
          }

          // 回合末首访 MC：V(S_t) ← V(S_t) + α[G_t − V(S_t)]
          firstSeen.fill(-1);
          for (let k = 0; k < len; k++) {
            if (firstSeen[trS[k]] === -1) firstSeen[trS[k]] = k;
          }
          let G = 0;
          for (let k = len - 1; k >= 0; k--) {
            G = trR[k] + gamma * G;
            const es = trS[k];
            if (firstSeen[es] === k) vMC[es] += alpha * (G - vMC[es]);
          }

          while (curFi < N_FRAMES && ep >= checkpoints[curFi]) {
            const rmMC = weightedRMSE(vMC, vTrue);
            const rmTD = weightedRMSE(vTD, vTrue);
            rmseMat.mc[si * N_FRAMES + curFi] = rmMC;
            rmseMat.td[si * N_FRAMES + curFi] = rmTD;
            s4Mat.mc[si * N_FRAMES + curFi] = vMC[MUD_IDX];
            s4Mat.td[si * N_FRAMES + curFi] = vTD[MUD_IDX];
            if (isRep) {
              snaps.mc.push({ grid: vecToGrid(vMC), s4: vMC[MUD_IDX] });
              snaps.td.push({ grid: vecToGrid(vTD), s4: vTD[MUD_IDX] });
            }
            curFi++;
          }
        }
      }

      const allCurves = {};
      const s4Mean = {};
      let maxCurveY = 0.25;
      for (const m of METHODS) {
        const ms = meanStd(rmseMat[m.id], N_SEEDS, N_FRAMES);
        allCurves[m.id] = { mean: ms.mean, std: m.id === 'dp' ? null : ms.std };
        s4Mean[m.id] = meanStd(s4Mat[m.id], N_SEEDS, N_FRAMES).mean;
        for (let fi = 0; fi < N_FRAMES; fi++) {
          const top = ms.mean[fi] + (m.id === 'dp' ? 0 : ms.std[fi]);
          if (top > maxCurveY) maxCurveY = top;
        }
      }
      const ymax = Math.ceil(maxCurveY * 1.12 * 20) / 20;

      const truthNote = `真值 S4=${vTrue[MUD_IDX].toFixed(2)} · S7=${vTrue[S7_IDX].toFixed(2)}`;
      const cards = {};
      for (const m of METHODS) {
        cards[m.id] = {
          metricText(fi) {
            const rm = allCurves[m.id].mean[fi];
            if (m.id === 'dp') return `扫描 ${snaps.dp[fi].sweeps} 轮 · ${rm.toFixed(3)}`;
            return `RMSE ${rm.toFixed(3)} · S4=${s4Mean[m.id][fi].toFixed(2)}`;
          },
          drawLeft(g, rect, fi, C, col, font) {
            const snap = snaps[m.id][fi];
            const subH = 14;
            const gridRect = { x: rect.x, y: rect.y, w: rect.w, h: Math.max(40, rect.h - subH) };
            const geom = SC.drawGrid(g, gridRect, {
              rows: ROWS,
              cols: COLS,
              walls: WALL_SET,
              mud: MUD_SET,
              values: snap.grid,
              vmin: 0,
              vmax: 1,
              color: col,
              goal: GOAL,
              goalLabel: 'G +1',
              cellLabels: CELL_LABELS,
              showVal: true,
              C,
              font,
            });
            // 高亮 S4 泥地框边
            g.save();
            g.strokeStyle = C.dark ? '#fbbf24' : '#d97706';
            g.lineWidth = 1.6;
            g.strokeRect(geom.ox + 2 * geom.cw + 1, geom.oy + 1 * geom.cw + 1, geom.cw - 2, geom.cw - 2);
            g.fillStyle = C.muted;
            g.font = font(9, 500, true);
            g.textAlign = 'center';
            g.textBaseline = 'top';
            g.fillText(truthNote, rect.x + rect.w / 2, Math.min(rect.y + rect.h - 12, geom.oy + geom.gh + 3));
            g.restore();
          },
        };
      }

      return {
        nFrames: N_FRAMES,
        checkpoints,
        frameLabel(fi) {
          return `E = ${checkpoints[fi]} / ${TOTAL_EPISODES}`;
        },
        allCurves,
        curveSpec: {
          ymin: 0,
          ymax,
          xlabel: '回合数 E',
          ylabel: '加权 RMSE',
        },
        cards,
      };
    }

    SC.mount(ctx, {
      seed: 2026,
      cols: 3,
      aspect: 0.56,
      minHeight: 154,
      maxHeight: 206,
      leftRatio: 0.48,
      fps: 7,
      holdEnd: 12,
      subtitle: `教材 3×3 泥地（S4 泥地 0.9 滞留 / 0.1 进 G，V_0 = 0.50）· ${N_SEEDS} 种子共享轨迹，d_π 加权 RMSE 均值 ± SD`,
      controls: [
        { type: 'slider', key: 'alpha', label: '步长 α', min: 0.02, max: 0.25, step: 0.01, value: 0.10, format: (v) => v.toFixed(2) },
        { type: 'slider', key: 'gamma', label: '折扣率 γ', min: 0.50, max: 0.95, step: 0.05, value: 0.90, format: (v) => v.toFixed(2) },
      ],
      methods: METHODS,
      simulate,
    });
  });
})();
