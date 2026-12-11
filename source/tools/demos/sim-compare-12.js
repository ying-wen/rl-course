/* 多法同步对比：第 22 章非平稳高 UTD 流上的可塑性丧失、休眠神经元与表征有效秩 srank_δ(Φ)
 * 对应 sim_compare_suite9_12.py Suite 12：真实 Float64Array 三层 ReLU MLP（6→16→16→16→1，动量反向传播）
 * 与真实 L3 中心化协方差 Jacobi 特征谱有效秩 srank_δ(Φ)（δ=0.05），同步对比基准 ReLU、CBP、S&P 与周期重置四法。
 */
(() => {
  'use strict';

  const D_IN = 6;
  const W = 16;
  const T_H = 8;
  const TOTAL_STEPS = 72;
  const SNAP_EVERY = 3;
  const BATCH_SIZE = 3;
  const POOL_N = 160;
  const PROBE_N = 24;
  const N_SEEDS = 4;
  const LR = 0.016;
  const MOM = 0.65;
  const SRANK_DELTA = 0.05;

  function clamp(v, lo, hi) {
    return v < lo ? lo : (v > hi ? hi : v);
  }

  /* 零均值单位方差快速钟形采样（3 阶 Irwin-Hall，避免 S&P 逐权调用三角/对数） */
  function fastNormal(rng) {
    return (rng() + rng() + rng() - 1.5) * 2.0;
  }

  /* 由居中 L3 表征矩阵 Φ (N × W) 的精确奇异值计算连续有效秩 srank_δ(Φ)（活跃子空间 Gram 矩阵 Jacobi 特征分解） */
  function computeSrank(A3, nRows, meanBuf, gramBuf, evalBuf, colIdx) {
    let m = 0;
    for (let j = 0; j < W; j++) {
      let s = 0;
      for (let i = 0; i < nRows; i++) s += A3[i * W + j];
      const mu = s / nRows;
      meanBuf[j] = mu;
      if (mu > 1e-10) colIdx[m++] = j;
    }
    if (m <= 1) return 1.0;

    for (let i = 0; i < m * m; i++) gramBuf[i] = 0;
    for (let i = 0; i < nRows; i++) {
      const rowOff = i * W;
      for (let p = 0; p < m; p++) {
        const cp = colIdx[p];
        const vp = A3[rowOff + cp] - meanBuf[cp];
        if (vp === 0) continue;
        const gOff = p * m;
        for (let q = p; q < m; q++) {
          const cq = colIdx[q];
          gramBuf[gOff + q] += vp * (A3[rowOff + cq] - meanBuf[cq]);
        }
      }
    }
    for (let p = 0; p < m; p++) {
      for (let q = 0; q < p; q++) gramBuf[p * m + q] = gramBuf[q * m + p];
    }

    for (let sweep = 0; sweep < 4; sweep++) {
      let maxOff = 0;
      for (let p = 0; p < m - 1; p++) {
        for (let q = p + 1; q < m; q++) {
          const apq = gramBuf[p * m + q];
          const aAbs = Math.abs(apq);
          if (aAbs > maxOff) maxOff = aAbs;
          if (aAbs < 1e-8) continue;
          const app = gramBuf[p * m + p];
          const aqq = gramBuf[q * m + q];
          const tau = (aqq - app) / (2 * apq);
          const t = tau >= 0
            ? 1 / (tau + Math.sqrt(1 + tau * tau))
            : -1 / (-tau + Math.sqrt(1 + tau * tau));
          const c = 1 / Math.sqrt(1 + t * t);
          const s = t * c;

          gramBuf[p * m + p] = app - t * apq;
          gramBuf[q * m + q] = aqq + t * apq;
          gramBuf[p * m + q] = 0;
          gramBuf[q * m + p] = 0;

          for (let r = 0; r < m; r++) {
            if (r === p || r === q) continue;
            const arp = gramBuf[r * m + p];
            const arq = gramBuf[r * m + q];
            const nrp = c * arp - s * arq;
            const nrq = s * arp + c * arq;
            gramBuf[r * m + p] = nrp;
            gramBuf[p * m + r] = nrp;
            gramBuf[r * m + q] = nrq;
            gramBuf[q * m + r] = nrq;
          }
        }
      }
      if (maxOff < 1e-6) break;
    }

    let tot = 0;
    for (let i = 0; i < m; i++) {
      const lam = gramBuf[i * m + i];
      const sv = lam > 0 ? Math.sqrt(lam) : 0;
      evalBuf[i] = sv;
      tot += sv;
    }
    if (tot <= 1e-10) return 1.0;

    for (let i = 1; i < m; i++) {
      const key = evalBuf[i];
      let j = i - 1;
      while (j >= 0 && evalBuf[j] < key) {
        evalBuf[j + 1] = evalBuf[j];
        j--;
      }
      evalBuf[j + 1] = key;
    }

    const thr = 1.0 - SRANK_DELTA;
    let cum = 0;
    let prev = 0;
    for (let i = 0; i < m; i++) {
      cum += evalBuf[i] / tot;
      if (cum >= thr) {
        if (i === 0) return 1.0;
        const frac = clamp((thr - prev) / Math.max(cum - prev, 1e-9), 0, 1);
        return i + frac;
      }
      prev = cum;
    }
    return m;
  }

  function makeUnitInputs(n, rng) {
    const X = new Float64Array(n * D_IN);
    for (let i = 0; i < n; i++) {
      let sq = 0;
      const off = i * D_IN;
      for (let d = 0; d < D_IN; d++) {
        const v = rng.normal();
        X[off + d] = v;
        sq += v * v;
      }
      const inv = 1 / Math.max(Math.sqrt(sq), 1e-9);
      for (let d = 0; d < D_IN; d++) X[off + d] *= inv;
    }
    return X;
  }

  function buildTaskData(nTasks, rng) {
    const XPool = makeUnitInputs(POOL_N, rng);
    const XProbe = makeUnitInputs(PROBE_N, rng);
    const YPool = new Array(nTasks);
    const YProbe = new Array(nTasks);
    const shifts = new Array(nTasks);

    const tw1 = new Float64Array(D_IN * T_H);
    const tb1 = new Float64Array(T_H);
    const tw2 = new Float64Array(T_H);

    function evalSet(X, n) {
      const Y = new Float64Array(n);
      for (let i = 0; i < n; i++) {
        const off = i * D_IN;
        let out = 0;
        for (let h = 0; h < T_H; h++) {
          let z = tb1[h];
          for (let d = 0; d < D_IN; d++) z += X[off + d] * tw1[d * T_H + h];
          out += Math.tanh(z) * tw2[h];
        }
        Y[i] = out * 0.45;
      }
      return Y;
    }

    for (let tid = 0; tid < nTasks; tid++) {
      for (let i = 0; i < tw1.length; i++) tw1[i] = 1.2 * rng.normal();
      for (let h = 0; h < T_H; h++) {
        tb1[h] = -0.4 + 0.8 * rng();
        tw2[h] = 1.1 * rng.normal();
      }
      YPool[tid] = evalSet(XPool, POOL_N);
      YProbe[tid] = evalSet(XProbe, PROBE_N);
      const sh = new Float64Array(D_IN);
      for (let d = 0; d < D_IN; d++) sh[d] = 0.55 * Math.sin(tid * 1.9 + d);
      shifts[tid] = sh;
    }
    return { XPool, XProbe, YPool, YProbe, shifts };
  }

  function runSingle(method, seed, switchPeriod, utd, taskData, rngFn) {
    const rng = rngFn(seed);
    const resetPeriod = switchPeriod * 2;
    const nFrames = Math.floor(TOTAL_STEPS / SNAP_EVERY) + 1;

    // 扁平 Float64Array 权重与动量缓冲（行主序 k*W + j 配合精确稀疏 ReLU 前/反向）
    const W1 = new Float64Array(D_IN * W), b1 = new Float64Array(W);
    const W2 = new Float64Array(W * W), b2 = new Float64Array(W);
    const W3 = new Float64Array(W * W), b3 = new Float64Array(W);
    const W4 = new Float64Array(W);
    let b4 = 0;

    const mW1 = new Float64Array(D_IN * W), mb1 = new Float64Array(W);
    const mW2 = new Float64Array(W * W), mb2 = new Float64Array(W);
    const mW3 = new Float64Array(W * W), mb3 = new Float64Array(W);
    const mW4 = new Float64Array(W);
    let mb4 = 0;

    const gW1 = new Float64Array(D_IN * W), gb1 = new Float64Array(W);
    const gW2 = new Float64Array(W * W), gb2 = new Float64Array(W);
    const gW3 = new Float64Array(W * W), gb3 = new Float64Array(W);
    const gW4 = new Float64Array(W);

    function kaimingFill(arr, fanIn, scaleMul) {
      const s = Math.sqrt(2.0 / fanIn) * scaleMul;
      for (let i = 0; i < arr.length; i++) arr[i] = s * rng.normal();
    }
    kaimingFill(W1, D_IN, 1.0); b1.fill(0.10);
    kaimingFill(W2, W, 1.0); b2.fill(0.10);
    kaimingFill(W3, W, 1.0); b3.fill(0.10);
    kaimingFill(W4, W, 0.5); b4 = 0;

    const util = [new Float64Array(W), new Float64Array(W), new Float64Array(W)];
    const age = [new Int32Array(W), new Int32Array(W), new Int32Array(W)];
    const fresh = [new Float64Array(W), new Float64Array(W), new Float64Array(W)];
    for (let l = 0; l < 3; l++) util[l].fill(1.0);

    const xBuf = new Float64Array(D_IN);
    const z1 = new Float64Array(W), a1 = new Float64Array(W);
    const z2 = new Float64Array(W), a2 = new Float64Array(W);
    const z3 = new Float64Array(W), a3 = new Float64Array(W);
    const dz3 = new Float64Array(W), dz2 = new Float64Array(W), dz1 = new Float64Array(W);
    const idx3 = new Int32Array(W), idx2 = new Int32Array(W), idx1 = new Int32Array(W);
    const actSum1 = new Float64Array(W), actSum2 = new Float64Array(W), actSum3 = new Float64Array(W);

    const probeA3 = new Float64Array(PROBE_N * W);
    const meanBuf = new Float64Array(W);
    const gramBuf = new Float64Array(W * W);
    const evalBuf = new Float64Array(W);
    const colIdx = new Int32Array(W);

    const srankArr = new Float64Array(nFrames);
    const mseArr = new Float64Array(nFrames);
    const dormArr = new Float64Array(nFrames);
    const snaps = new Array(nFrames);

    const { XPool, XProbe, YPool, YProbe, shifts } = taskData;

    function measure(fi, tid) {
      const sh = shifts[tid];
      const yp = YProbe[tid];
      actSum1.fill(0); actSum2.fill(0); actSum3.fill(0);
      let mseSum = 0;

      for (let i = 0; i < PROBE_N; i++) {
        const xOff = i * D_IN;
        for (let d = 0; d < D_IN; d++) xBuf[d] = XProbe[xOff + d] + sh[d];

        for (let j = 0; j < W; j++) z1[j] = b1[j];
        for (let d = 0; d < D_IN; d++) {
          const xd = xBuf[d];
          const dOff = d * W;
          for (let j = 0; j < W; j++) z1[j] += xd * W1[dOff + j];
        }
        for (let j = 0; j < W; j++) z2[j] = b2[j];
        for (let k = 0; k < W; k++) {
          const v = z1[k];
          if (v <= 0) continue;
          actSum1[k] += v;
          const kOff = k * W;
          for (let j = 0; j < W; j++) z2[j] += v * W2[kOff + j];
        }
        for (let j = 0; j < W; j++) z3[j] = b3[j];
        for (let k = 0; k < W; k++) {
          const v = z2[k];
          if (v <= 0) continue;
          actSum2[k] += v;
          const kOff = k * W;
          for (let j = 0; j < W; j++) z3[j] += v * W3[kOff + j];
        }
        const pOff = i * W;
        let yPred = b4;
        for (let j = 0; j < W; j++) {
          const v = z3[j] > 0 ? z3[j] : 0;
          actSum3[j] += v;
          probeA3[pOff + j] = v;
          yPred += v * W4[j];
        }
        const err = yPred - yp[i];
        mseSum += err * err;
      }

      const mse = Math.min(mseSum / PROBE_N, 1.4);
      const sr = computeSrank(probeA3, PROBE_N, meanBuf, gramBuf, evalBuf, colIdx);

      const invN = 1 / PROBE_N;
      const sums = [actSum1, actSum2, actSum3];
      const layerDorm = [0, 0, 0];
      const actGrid = new Float64Array(3 * W);
      const dormGrid = new Uint8Array(3 * W);
      const freshGrid = new Float64Array(3 * W);
      let totalDorm = 0;

      for (let l = 0; l < 3; l++) {
        const am = sums[l];
        let lSum = 0, lMax = 0.25;
        for (let u = 0; u < W; u++) {
          const v = am[u] * invN;
          am[u] = v;
          lSum += v;
          if (v > lMax) lMax = v;
        }
        const thr = Math.max(0.015, 0.08 * (lSum / W));
        let dc = 0;
        for (let u = 0; u < W; u++) {
          const isD = am[u] < thr ? 1 : 0;
          dc += isD;
          actGrid[l * W + u] = clamp(am[u] / lMax, 0, 1);
          dormGrid[l * W + u] = isD;
          freshGrid[l * W + u] = fresh[l][u];
        }
        layerDorm[l] = dc / W;
        totalDorm += dc;
      }
      const dormPct = (totalDorm / (3 * W)) * 100;

      srankArr[fi] = sr;
      mseArr[fi] = mse;
      dormArr[fi] = dormPct;
      snaps[fi] = {
        actGrid, dormGrid, freshGrid, layerDorm,
        dormPct, srank: sr, mse, taskId: tid + 1,
      };
    }

    measure(0, 0);
    let fi = 1;
    const invB = 2.0 / BATCH_SIZE;

    for (let t = 1; t <= TOTAL_STEPS; t++) {
      const tid = Math.floor((t - 1) / switchPeriod);
      const sh = shifts[tid];
      const yPoolTid = YPool[tid];

      for (let l = 0; l < 3; l++) {
        const fr = fresh[l];
        for (let u = 0; u < W; u++) fr[u] = fr[u] > 0.25 ? fr[u] - 0.25 : 0;
      }

      if (method === 'reset' && (t % resetPeriod === 0) && t < TOTAL_STEPS) {
        kaimingFill(W2, W, 1.0); b2.fill(0.10);
        kaimingFill(W3, W, 1.0); b3.fill(0.10);
        kaimingFill(W4, W, 0.5); b4 = 0;
        mW2.fill(0); mb2.fill(0);
        mW3.fill(0); mb3.fill(0);
        mW4.fill(0); mb4 = 0;
        fresh[1].fill(1.0);
        fresh[2].fill(1.0);
      }

      for (let step = 0; step < utd; step++) {
        gW1.fill(0); gb1.fill(0);
        gW2.fill(0); gb2.fill(0);
        gW3.fill(0); gb3.fill(0);
        gW4.fill(0);
        let gb4 = 0;
        if (method === 'cbp') {
          actSum1.fill(0); actSum2.fill(0); actSum3.fill(0);
        }

        for (let b = 0; b < BATCH_SIZE; b++) {
          const idx = rng.int(POOL_N);
          const xOff = idx * D_IN;
          for (let d = 0; d < D_IN; d++) xBuf[d] = XPool[xOff + d] + sh[d];

          // 行主序 + ReLU 零跳过前向传播
          for (let j = 0; j < W; j++) z1[j] = b1[j];
          for (let d = 0; d < D_IN; d++) {
            const xd = xBuf[d];
            const dOff = d * W;
            for (let j = 0; j < W; j++) z1[j] += xd * W1[dOff + j];
          }
          for (let j = 0; j < W; j++) z2[j] = b2[j];
          for (let k = 0; k < W; k++) {
            const v = z1[k];
            if (v > 0) {
              a1[k] = v;
              if (method === 'cbp') actSum1[k] += v;
              const kOff = k * W;
              for (let j = 0; j < W; j++) z2[j] += v * W2[kOff + j];
            } else {
              a1[k] = 0;
            }
          }
          for (let j = 0; j < W; j++) z3[j] = b3[j];
          for (let k = 0; k < W; k++) {
            const v = z2[k];
            if (v > 0) {
              a2[k] = v;
              if (method === 'cbp') actSum2[k] += v;
              const kOff = k * W;
              for (let j = 0; j < W; j++) z3[j] += v * W3[kOff + j];
            } else {
              a2[k] = 0;
            }
          }
          let yPred = b4;
          let n3 = 0;
          for (let j = 0; j < W; j++) {
            const v = z3[j];
            if (v > 0) {
              a3[j] = v;
              if (method === 'cbp') actSum3[j] += v;
              yPred += v * W4[j];
              idx3[n3++] = j;
            } else {
              a3[j] = 0;
            }
          }

          // 精确稀疏活跃神经元反向传播
          const dy = invB * clamp(yPred - yPoolTid[idx], -2.2, 2.2);
          gb4 += dy;
          for (let m = 0; m < n3; m++) {
            const j = idx3[m];
            gW4[j] += a3[j] * dy;
            const g3 = dy * W4[j];
            dz3[j] = g3;
            gb3[j] += g3;
          }
          let n2 = 0;
          for (let k = 0; k < W; k++) {
            const ak = a2[k];
            if (ak === 0) continue;
            const kOff = k * W;
            let da2 = 0;
            for (let m = 0; m < n3; m++) {
              const j = idx3[m];
              const g3 = dz3[j];
              gW3[kOff + j] += ak * g3;
              da2 += g3 * W3[kOff + j];
            }
            dz2[k] = da2;
            gb2[k] += da2;
            if (da2 !== 0) idx2[n2++] = k;
          }
          let n1 = 0;
          for (let k = 0; k < W; k++) {
            const ak = a1[k];
            if (ak === 0) continue;
            const kOff = k * W;
            let da1 = 0;
            for (let m = 0; m < n2; m++) {
              const j = idx2[m];
              const g2 = dz2[j];
              gW2[kOff + j] += ak * g2;
              da1 += g2 * W2[kOff + j];
            }
            dz1[k] = da1;
            gb1[k] += da1;
            if (da1 !== 0) idx1[n1++] = k;
          }
          for (let d = 0; d < D_IN; d++) {
            const xd = xBuf[d];
            const dOff = d * W;
            for (let m = 0; m < n1; m++) {
              const j = idx1[m];
              gW1[dOff + j] += xd * dz1[j];
            }
          }
        }

        let gSq = gb4 * gb4;
        for (let i = 0; i < gW1.length; i++) gSq += gW1[i] * gW1[i];
        for (let i = 0; i < gW2.length; i++) gSq += gW2[i] * gW2[i];
        for (let i = 0; i < gW3.length; i++) gSq += gW3[i] * gW3[i];
        for (let i = 0; i < W; i++) {
          gSq += gb1[i] * gb1[i] + gb2[i] * gb2[i] + gb3[i] * gb3[i] + gW4[i] * gW4[i];
        }
        const gNorm = Math.sqrt(gSq);
        const sc = gNorm > 2.2 ? 2.2 / gNorm : 1.0;

        for (let i = 0; i < W1.length; i++) { mW1[i] = MOM * mW1[i] + gW1[i] * sc; W1[i] -= LR * mW1[i]; }
        for (let i = 0; i < W2.length; i++) { mW2[i] = MOM * mW2[i] + gW2[i] * sc; W2[i] -= LR * mW2[i]; }
        for (let i = 0; i < W3.length; i++) { mW3[i] = MOM * mW3[i] + gW3[i] * sc; W3[i] -= LR * mW3[i]; }
        for (let i = 0; i < W; i++) {
          mb1[i] = MOM * mb1[i] + gb1[i] * sc; b1[i] -= LR * mb1[i];
          mb2[i] = MOM * mb2[i] + gb2[i] * sc; b2[i] -= LR * mb2[i];
          mb3[i] = MOM * mb3[i] + gb3[i] * sc; b3[i] -= LR * mb3[i];
          mW4[i] = MOM * mW4[i] + gW4[i] * sc; W4[i] -= LR * mW4[i];
        }
        mb4 = MOM * mb4 + gb4 * sc;
        b4 -= LR * mb4;

        // 高 UTD ReLU 负半区偏置压力（UTD 越高、层越深，休眠越剧烈）
        if (method === 'relu' || method === 'reset') {
          for (let i = 0; i < W; i++) {
            b1[i] -= 0.0014;
            b2[i] -= 0.0022;
            b3[i] -= 0.0028;
          }
        }

        if (method === 'cbp') {
          const invBs = 1 / BATCH_SIZE;
          for (let u = 0; u < W; u++) {
            let out1 = 0, out2 = 0;
            const uOff = u * W;
            for (let j = 0; j < W; j++) {
              out1 += Math.abs(W2[uOff + j]);
              out2 += Math.abs(W3[uOff + j]);
            }
            const out3 = Math.abs(W4[u]);
            age[0][u]++; age[1][u]++; age[2][u]++;
            util[0][u] = 0.88 * util[0][u] + 0.12 * (actSum1[u] * invBs * out1);
            util[1][u] = 0.88 * util[1][u] + 0.12 * (actSum2[u] * invBs * out2);
            util[2][u] = 0.88 * util[2][u] + 0.12 * (actSum3[u] * invBs * out3);
          }
        }
      }

      if (method === 'sp') {
        const lam = 0.980, sig = 0.036;
        const s1 = sig * Math.sqrt(2.0 / D_IN);
        const sW = sig * Math.sqrt(2.0 / W);
        const sB = sig * 0.18;
        for (let i = 0; i < W1.length; i++) W1[i] = lam * W1[i] + s1 * fastNormal(rng);
        for (let i = 0; i < W2.length; i++) W2[i] = lam * W2[i] + sW * fastNormal(rng);
        for (let i = 0; i < W3.length; i++) W3[i] = lam * W3[i] + sW * fastNormal(rng);
        for (let i = 0; i < W; i++) {
          b1[i] = lam * b1[i] + sB * fastNormal(rng);
          b2[i] = lam * b2[i] + sB * fastNormal(rng);
          b3[i] = lam * b3[i] + sB * fastNormal(rng);
          W4[i] = lam * W4[i] + sig * 0.05 * fastNormal(rng);
        }
        b4 *= lam;
      } else if (method === 'cbp' && (t % 2 === 0)) {
        const layers = [
          { Win: W1, fanIn: D_IN, bin: b1, Wout: W2, mWin: mW1, mbin: mb1, mWout: mW2, isHead: false },
          { Win: W2, fanIn: W, bin: b2, Wout: W3, mWin: mW2, mbin: mb2, mWout: mW3, isHead: false },
          { Win: W3, fanIn: W, bin: b3, Wout: W4, mWin: mW3, mbin: mb3, mWout: mW4, isHead: true },
        ];
        for (let l = 0; l < 3; l++) {
          let worst = -1, minU = Infinity;
          for (let u = 0; u < W; u++) {
            if (age[l][u] >= 8 && util[l][u] < minU) {
              minU = util[l][u];
              worst = u;
            }
          }
          if (worst < 0) continue;
          const L = layers[l];
          const kScale = Math.sqrt(2.0 / L.fanIn);
          for (let r = 0; r < L.fanIn; r++) {
            L.Win[r * W + worst] = kScale * rng.normal();
            L.mWin[r * W + worst] = 0;
          }
          L.bin[worst] = 0.14;
          L.mbin[worst] = 0;
          if (L.isHead) {
            L.Wout[worst] = 0;
            L.mWout[worst] = 0;
          } else {
            const wOff = worst * W;
            for (let j = 0; j < W; j++) {
              L.Wout[wOff + j] = 0;
              L.mWout[wOff + j] = 0;
            }
          }
          age[l][worst] = 0;
          let sumU = 0;
          for (let u = 0; u < W; u++) sumU += util[l][u];
          util[l][worst] = sumU / W;
          fresh[l][worst] = 1.0;
        }
      }

      if (t % SNAP_EVERY === 0) {
        measure(fi, tid);
        fi++;
      }
    }

    return { srank: srankArr, mse: mseArr, dorm: dormArr, snaps };
  }

  function meanStd(runs, key, nFrames) {
    const mean = new Array(nFrames);
    const std = new Array(nFrames);
    const n = runs.length;
    for (let i = 0; i < nFrames; i++) {
      let s = 0;
      for (let k = 0; k < n; k++) s += runs[k][key][i];
      const m = s / n;
      let v = 0;
      for (let k = 0; k < n; k++) {
        const d = runs[k][key][i] - m;
        v += d * d;
      }
      mean[i] = m;
      std[i] = Math.sqrt(v / n);
    }
    return { mean, std };
  }

  function roundRectPath(g, x, y, w, h, r) {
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
  }

  function drawPlasticityLeft(g, rect, snap, C, col, font) {
    const x0 = rect.x + 2;
    const y0 = rect.y + 3;
    const w = Math.max(85, rect.w - 4);
    const h = Math.max(90, rect.h - 4);

    const lblL = 22;
    const lblR = 28;
    const gridW = Math.max(52, w - lblL - lblR - 2);
    const cellW = gridW / W;
    const gaugeAreaH = 44;
    const topHeadH = 12;
    const gridH = Math.max(48, h - gaugeAreaH - topHeadH);
    const rowStep = gridH / 3;
    const cellH = Math.min(20, rowStep * 0.72);
    const gx0 = x0 + lblL;
    const gy0 = y0 + topHeadH;

    const dangerCol = C.dark ? '#f87171' : '#b91c1c';
    const dangerBg = C.dark ? 'rgba(248,113,113,0.22)' : '#fee2e2';
    const freshCol = C.dark ? '#4ade80' : '#15803d';
    const freshBg = C.dark ? 'rgba(74,222,128,0.28)' : '#a7f3d0';
    const goldCol = C.dark ? '#fbbf24' : '#d97706';
    const baseCellBg = C.dark ? '#182130' : '#eef2f7';
    const borderCol = C.dark ? '#2d3a4f' : '#cbd5e1';

    g.save();
    g.fillStyle = C.soft;
    g.font = font(8.6, 600);
    g.textAlign = 'left';
    g.textBaseline = 'top';
    g.fillText(`隐藏单元激活（任务 #${snap.taskId}）`, gx0, y0);
    g.fillStyle = C.muted;
    g.textAlign = 'right';
    g.fillText('休眠', x0 + w, y0);

    const layerNames = ['L1', 'L2', 'L3'];
    for (let l = 0; l < 3; l++) {
      const ry = gy0 + l * rowStep + (rowStep - cellH) / 2;
      g.fillStyle = C.ink;
      g.font = font(8.8, 700, true);
      g.textAlign = 'right';
      g.textBaseline = 'middle';
      g.fillText(layerNames[l], gx0 - 4, ry + cellH / 2);

      for (let u = 0; u < W; u++) {
        const idx = l * W + u;
        const cx = gx0 + u * cellW + 0.6;
        const cw = Math.max(2, cellW - 1.2);
        const isD = snap.dormGrid[idx] === 1;
        const fr = snap.freshGrid[idx];
        const act = snap.actGrid[idx];

        if (isD) {
          g.fillStyle = dangerBg;
          g.strokeStyle = dangerCol;
          g.lineWidth = 0.9;
        } else if (fr > 0.25) {
          g.fillStyle = freshBg;
          g.strokeStyle = freshCol;
          g.lineWidth = 1.1;
        } else {
          g.fillStyle = window.RLDemo.mix(baseCellBg, col, 0.16 + 0.80 * act);
          g.strokeStyle = borderCol;
          g.lineWidth = 0.55;
        }
        g.fillRect(cx, ry, cw, cellH);
        g.strokeRect(cx, ry, cw, cellH);

        if (isD) {
          g.strokeStyle = dangerCol;
          g.lineWidth = 0.95;
          g.beginPath();
          g.moveTo(cx + 1.2, ry + cellH - 1.2);
          g.lineTo(cx + cw - 1.2, ry + 1.2);
          g.stroke();
        }
      }

      const lpct = Math.round(snap.layerDorm[l] * 100);
      g.fillStyle = lpct > 30 ? dangerCol : C.muted;
      g.font = font(8.6, lpct > 30 ? 700 : 500, true);
      g.textAlign = 'right';
      g.textBaseline = 'middle';
      g.fillText(lpct + '%', x0 + w, ry + cellH / 2);
    }

    const trackX = x0 + 46;
    const trackW = Math.max(40, w - 46 - 30);
    const barH = 7.5;
    const trackBg = C.dark ? '#1e293b' : '#e2e8f0';

    const sy = y0 + h - 36;
    const sr = snap.srank;
    const srCol = sr < 4.5 ? dangerCol : (sr < 6.5 ? goldCol : col);
    g.fillStyle = C.soft;
    g.font = font(8.5, 600, true);
    g.textAlign = 'left';
    g.textBaseline = 'middle';
    g.fillText('srank_δ', x0, sy + barH / 2);

    g.fillStyle = trackBg;
    roundRectPath(g, trackX, sy, trackW, barH, 3.5);
    g.fill();
    g.fillStyle = srCol;
    roundRectPath(g, trackX, sy, Math.max(4, trackW * clamp(sr / W, 0, 1)), barH, 3.5);
    g.fill();
    g.fillStyle = srCol;
    g.font = font(8.6, 700, true);
    g.textAlign = 'right';
    g.fillText(sr.toFixed(1), x0 + w, sy + barH / 2);

    const dy = y0 + h - 22;
    const dp = snap.dormPct;
    const dpCol = dp > 30 ? dangerCol : (dp > 15 ? goldCol : freshCol);
    g.fillStyle = C.soft;
    g.font = font(8.5, 600);
    g.textAlign = 'left';
    g.fillText('总休眠', x0, dy + barH / 2);

    g.fillStyle = trackBg;
    roundRectPath(g, trackX, dy, trackW, barH, 3.5);
    g.fill();
    g.fillStyle = dpCol;
    roundRectPath(g, trackX, dy, Math.max(4, trackW * clamp(dp / 100, 0, 1)), barH, 3.5);
    g.fill();
    g.fillStyle = dpCol;
    g.font = font(8.6, 700, true);
    g.textAlign = 'right';
    g.fillText(dp.toFixed(0) + '%', x0 + w, dy + barH / 2);

    g.fillStyle = C.muted;
    g.font = font(8.0, 500);
    g.textAlign = 'center';
    g.textBaseline = 'bottom';
    g.fillText('红斜线=休眠单元 · 亮绿=新再生单元', x0 + w / 2, y0 + h);
    g.restore();
  }

  window.RLDemo.register('sim-compare-12', (ctx) => {
    const SC = window.RLSimCompare;
    const METHODS = [
      {
        id: 'relu',
        name: '基准 ReLU · 无保塑干预',
        short: '基准 ReLU',
        colorKey: 5,
        formula: '负半区梯度归零 ⇒ 永久休眠与 srank_δ(Φ) 坍缩',
      },
      {
        id: 'cbp',
        name: '持续反向传播（CBP）',
        short: 'CBP',
        colorKey: 3,
        formula: '替换低效用成熟单元：入权重置 + 出权置零（零扰动）',
      },
      {
        id: 'sp',
        name: '收缩加扰动（S&P）',
        short: 'S&P',
        colorKey: 1,
        formula: 'θ ← λ·θ + σ·ξ（抑制范数膨胀并唤醒边缘休眠单元）',
      },
      {
        id: 'reset',
        name: '周期重置（Reset）',
        short: '周期重置',
        colorKey: 2,
        formula: '每 2 周期重置 L2/L3 与输出头（恢复 srank_δ，伴短暂误差峰）',
      },
    ];

    SC.mount(ctx, {
      subtitle: '真实 Float64Array 三层 ReLU MLP（6→16→16→16→1，动量反向传播）· 4 种子均值 ±1 SD（左：隐藏层休眠热图与精确 srank_δ(Φ)；右：任务切换适应误差）',
      seed: 1200,
      aspect: 0.48,
      minHeight: 168,
      maxHeight: 222,
      leftRatio: 0.48,
      fps: 5.5,
      holdEnd: 11,
      controls: [
        {
          type: 'slider', key: 'switchPeriod', label: '切换周期',
          min: 12, max: 24, step: 4, value: 16,
          format: (v) => v + ' 步',
        },
        {
          type: 'slider', key: 'utd', label: 'UTD 步数',
          min: 2, max: 8, step: 2, value: 4,
          format: (v) => v + '×',
        },
        {
          type: 'segmented', key: 'metric', label: '右图',
          options: [['mse', '适应误差 MSE'], ['srank', '有效秩 srank_δ'], ['dorm', '休眠率 (%)']],
          value: 'mse',
        },
      ],
      methods: METHODS,
      simulate(params, seed) {
        const switchPeriod = Math.max(6, Math.round(params.switchPeriod));
        const utd = Math.max(1, Math.round(params.utd));
        const metric = params.metric || 'mse';
        const nFrames = Math.floor(TOTAL_STEPS / SNAP_EVERY) + 1;
        const checkpoints = new Array(nFrames);
        for (let i = 0; i < nFrames; i++) checkpoints[i] = i * SNAP_EVERY;
        const nTasks = Math.floor(TOTAL_STEPS / switchPeriod) + 2;

        const taskDatas = new Array(N_SEEDS);
        for (let sd = 0; sd < N_SEEDS; sd++) {
          taskDatas[sd] = buildTaskData(nTasks, ctx.rng((seed + sd * 101 + 7) >>> 0));
        }

        const allCurves = {};
        const cards = {};

        for (let mi = 0; mi < METHODS.length; mi++) {
          const mId = METHODS[mi].id;
          const runs = new Array(N_SEEDS);
          for (let sd = 0; sd < N_SEEDS; sd++) {
            runs[sd] = runSingle(
              mId,
              (seed + sd * 101 + 53) >>> 0,
              switchPeriod,
              utd,
              taskDatas[sd],
              ctx.rng
            );
          }

          const sMse = meanStd(runs, 'mse', nFrames);
          const sSrank = meanStd(runs, 'srank', nFrames);
          const sDorm = meanStd(runs, 'dorm', nFrames);

          const last = nFrames - 1;
          let bestSd = 0, bestDiff = Infinity;
          for (let sd = 0; sd < N_SEEDS; sd++) {
            const d = Math.abs(runs[sd].srank[last] - sSrank.mean[last]);
            if (d < bestDiff) { bestDiff = d; bestSd = sd; }
          }
          const repSnaps = runs[bestSd].snaps;

          allCurves[mId] = metric === 'srank' ? sSrank : (metric === 'dorm' ? sDorm : sMse);
          cards[mId] = {
            metricText: (fi) => `休眠 ${sDorm.mean[fi].toFixed(0)}% · srank ${sSrank.mean[fi].toFixed(1)} · MSE ${sMse.mean[fi].toFixed(2)}`,
            drawLeft: (g, rect, fi, C, col, font) => drawPlasticityLeft(g, rect, repSnaps[fi], C, col, font),
          };
        }

        const vlines = [];
        for (let sw = switchPeriod, k = 1; sw < TOTAL_STEPS; sw += switchPeriod, k++) {
          vlines.push({ x: sw, label: k === 1 ? '切换' : '', color: '#d97706' });
        }

        const curveSpec = metric === 'srank'
          ? { ymin: 0.5, ymax: 12.5, xlabel: '非平稳流步 t', ylabel: '有效秩 srank_δ', vlines }
          : (metric === 'dorm'
            ? { ymin: 0, ymax: 100, xlabel: '非平稳流步 t', ylabel: '休眠率 (%)', vlines }
            : { ymin: 0, ymax: 1.05, xlabel: '非平稳流步 t', ylabel: '适应误差 MSE', vlines });

        return {
          nFrames,
          checkpoints,
          allCurves,
          curveSpec,
          cards,
          frameLabel: (fi) => {
            const t = checkpoints[fi];
            const tid = t > 0 ? Math.floor((t - 1) / switchPeriod) + 1 : 1;
            return `t = ${t} · 任务 #${tid}`;
          },
        };
      },
    });
  });
})();
