/* 第 11 章 · 多法同步对比：策略梯度方差缩减四法同迷宫对照（6×9 Dyna-Maze Tabular Softmax）
 * （REINFORCE、REINFORCE + 状态基线 b(s)、行动者–评论者 Actor–Critic、PPO-Clip + GAE）。
 * 依托 demo-core.js（window.RLDemo）与 sim-compare-core.js（window.RLSimCompare）：
 * 多随机种子实时仿真精确策略评估最优率 v_{π_t}(S)/v_*(S) 均值±标准差（直接显化方差缩减），
 * 并在左侧 6×9 迷宫同步绘制策略确定度热力图 max_a π_θ(a|s)、主方向箭头与采样轨迹。 */
(() => {
  'use strict';

  const H = 6;
  const W = 9;
  const N_S = H * W; // 54
  const N_SA = N_S * 4; // 216
  const START = [2, 0];
  const GOAL = [0, 8];
  const START_IDX = START[0] * W + START[1];
  const GOAL_IDX = GOAL[0] * W + GOAL[1];
  const GAMMA = 0.95;
  const OPT_RETURN = Math.pow(GAMMA, 13);
  const STEP_PEN = -0.01;
  const GOAL_REW = 2.0;
  const MAX_EP_LEN = 250;
  const TOTAL_STEPS = 10800;
  const EVAL_EVERY = 300;
  const N_SEEDS = 6;
  const RHO_MIN = Math.exp(-5.0);
  const RHO_MAX = Math.exp(5.0);
  const INV_2P32 = 1 / 4294967296;
  const DIRS = [[-1, 0], [0, 1], [1, 0], [0, -1]];
  const WALL_LIST = [
    [1, 2], [2, 2], [3, 2],
    [4, 5],
    [0, 7], [1, 7], [2, 7],
  ];
  const WALL_SET = new Set(WALL_LIST.map(([r, c]) => `${r},${c}`));
  const WALL_MASK = new Uint8Array(N_S);
  for (const [r, c] of WALL_LIST) WALL_MASK[r * W + c] = 1;

  // 预建 Dyna-Maze 确定性转移表，并按到终点 BFS 步距升序排列有效状态以加速 Gauss–Seidel 策略评估
  const nsTab = new Int16Array(N_SA);
  const rewTab = new Float64Array(N_SA);
  const notDoneTab = new Float64Array(N_SA);
  const doneTab = new Uint8Array(N_SA);
  const bfsDist = new Int16Array(N_S).fill(-1);
  {
    const q = [GOAL_IDX];
    bfsDist[GOAL_IDX] = 0;
    for (let head = 0; head < q.length; head++) {
      const cur = q[head];
      const cr = (cur / W) | 0;
      const cc = cur % W;
      for (let a = 0; a < 4; a++) {
        const nr = cr + DIRS[a][0];
        const nc = cc + DIRS[a][1];
        if (nr >= 0 && nr < H && nc >= 0 && nc < W) {
          const nb = nr * W + nc;
          if (!WALL_MASK[nb] && bfsDist[nb] === -1) {
            bfsDist[nb] = bfsDist[cur] + 1;
            q.push(nb);
          }
        }
      }
    }
  }

  const validList = [];
  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) {
      const s = r * W + c;
      if (WALL_MASK[s] || s === GOAL_IDX) {
        for (let a = 0; a < 4; a++) nsTab[s * 4 + a] = s;
        continue;
      }
      validList.push(s);
      for (let a = 0; a < 4; a++) {
        const sa = s * 4 + a;
        const nr = r + DIRS[a][0];
        const nc = c + DIRS[a][1];
        const cand = nr * W + nc;
        const ns = nr >= 0 && nr < H && nc >= 0 && nc < W && !WALL_MASK[cand] ? cand : s;
        nsTab[sa] = ns;
        if (ns === GOAL_IDX) {
          rewTab[sa] = 1.0;
          doneTab[sa] = 1;
          notDoneTab[sa] = 0.0;
        } else {
          rewTab[sa] = 0.0;
          doneTab[sa] = 0;
          notDoneTab[sa] = 1.0;
        }
      }
    }
  }
  validList.sort((a, b) => bfsDist[a] - bfsDist[b]);
  const validStates = Int16Array.from(validList);
  const N_VALID = validStates.length;

  // 37 帧同步检查点：0, 300, 600, ..., 10800
  const EVAL_STEPS = [];
  for (let t = 0; t <= TOTAL_STEPS; t += EVAL_EVERY) EVAL_STEPS.push(t);
  const N_FRAMES = EVAL_STEPS.length;

  // 复用工作缓冲区 + 逐状态脏标记 Softmax 缓存（完全精确，零冗余 Math.exp）
  const probCache = new Float64Array(N_SA);
  const probDirty = new Uint8Array(N_S);
  const evalV = new Float64Array(N_S);
  const workTheta = new Float64Array(N_SA);
  const workV = new Float64Array(N_S);
  const trajS = new Int16Array(MAX_EP_LEN);
  const trajA = new Uint8Array(MAX_EP_LEN);
  const trajR = new Float64Array(MAX_EP_LEN);
  const gsBuf = new Float64Array(MAX_EP_LEN);
  const BATCH_SIZE = 160;
  const bufS = new Int16Array(BATCH_SIZE);
  const bufA = new Uint8Array(BATCH_SIZE);
  const bufR = new Float64Array(BATCH_SIZE);
  const bufDone = new Uint8Array(BATCH_SIZE);
  const bufTrunc = new Uint8Array(BATCH_SIZE);
  const bufNextV = new Float64Array(BATCH_SIZE);
  const bufOldP = new Float64Array(BATCH_SIZE);
  const bufV = new Float64Array(BATCH_SIZE);
  const advs = new Float64Array(BATCH_SIZE);
  const rets = new Float64Array(BATCH_SIZE);
  const order = new Int16Array(BATCH_SIZE);

  function ensureProb(s) {
    if (!probDirty[s]) return;
    const b = s << 2;
    const t0 = workTheta[b], t1 = workTheta[b + 1], t2 = workTheta[b + 2], t3 = workTheta[b + 3];
    let mx = t0;
    if (t1 > mx) mx = t1;
    if (t2 > mx) mx = t2;
    if (t3 > mx) mx = t3;
    const e0 = Math.exp(t0 - mx);
    const e1 = Math.exp(t1 - mx);
    const e2 = Math.exp(t2 - mx);
    const e3 = Math.exp(t3 - mx);
    const inv = 1.0 / (e0 + e1 + e2 + e3);
    probCache[b] = e0 * inv;
    probCache[b + 1] = e1 * inv;
    probCache[b + 2] = e2 * inv;
    probCache[b + 3] = e3 * inv;
    probDirty[s] = 0;
  }

  // 热启动 Gauss–Seidel 精确策略评估（按到终点距离升序扫掠，仅重算脏状态 Softmax）
  function evalPolicyOptimality() {
    for (let i = 0; i < N_VALID; i++) ensureProb(validStates[i]);
    for (let sweep = 0; sweep < 120; sweep++) {
      let maxDiff = 0.0;
      for (let i = 0; i < N_VALID; i++) {
        const s = validStates[i];
        const b = s << 2;
        const vn =
          probCache[b] * (rewTab[b] + GAMMA * notDoneTab[b] * evalV[nsTab[b]]) +
          probCache[b + 1] * (rewTab[b + 1] + GAMMA * notDoneTab[b + 1] * evalV[nsTab[b + 1]]) +
          probCache[b + 2] * (rewTab[b + 2] + GAMMA * notDoneTab[b + 2] * evalV[nsTab[b + 2]]) +
          probCache[b + 3] * (rewTab[b + 3] + GAMMA * notDoneTab[b + 3] * evalV[nsTab[b + 3]]);
        let diff = vn - evalV[s];
        if (diff < 0) diff = -diff;
        if (diff > maxDiff) maxDiff = diff;
        evalV[s] = vn;
      }
      if (maxDiff < 1e-5) break;
    }
    return (100.0 * evalV[START_IDX]) / OPT_RETURN;
  }

  function captureSnapshot(opt, seedVal) {
    const cert = new Float64Array(N_S);
    const arrows = new Int8Array(N_S).fill(-1);
    let certSum = 0.0;
    for (let i = 0; i < N_VALID; i++) {
      const s = validStates[i];
      const b = s << 2;
      const p0 = probCache[b], p1 = probCache[b + 1], p2 = probCache[b + 2], p3 = probCache[b + 3];
      let mx = p0, bestA = 0;
      if (p1 > mx) { mx = p1; bestA = 1; }
      if (p2 > mx) { mx = p2; bestA = 2; }
      if (p3 > mx) { mx = p3; bestA = 3; }
      const normC = Math.max(0, Math.min(1, (mx - 0.25) / 0.75));
      cert[s] = normC;
      certSum += mx;
      if (normC > 0.06) arrows[s] = bestA;
    }

    let tx = seedVal | 0;
    if (tx === 0) tx = 0x9e3779b9 | 0;
    const trail = [START];
    let s = START_IDX;
    let reached = false;
    for (let step = 0; step < 42; step++) {
      const b = s << 2;
      const p0 = probCache[b], p1 = probCache[b + 1], p2 = probCache[b + 2], p3 = probCache[b + 3];
      let mx = p0, bestA = 0;
      if (p1 > mx) { mx = p1; bestA = 1; }
      if (p2 > mx) { mx = p2; bestA = 2; }
      if (p3 > mx) { mx = p3; bestA = 3; }
      let a;
      if (mx > 0.50) {
        a = bestA;
      } else {
        tx ^= tx << 13; tx ^= tx >>> 17; tx ^= tx << 5;
        const u = (tx >>> 0) * INV_2P32;
        a = u < p0 ? 0 : (u < p0 + p1 ? 1 : (u < p0 + p1 + p2 ? 2 : 3));
      }
      const sa = b + a;
      const ns = nsTab[sa];
      trail.push([(ns / W) | 0, ns % W]);
      if (doneTab[sa]) {
        reached = true;
        break;
      }
      s = ns;
    }

    return { cert, arrows, trail, reached, meanCert: certSum / N_VALID, opt };
  }

  function resetState() {
    workTheta.fill(0);
    workV.fill(0);
    evalV.fill(0);
    probCache.fill(0.25);
    probDirty.fill(0);
  }

  function seedXor(seedRng) {
    let x = (seedRng() * 4294967296) | 0;
    if (x === 0) x = 0x9e3779b9 | 0;
    return x;
  }

  function runReinforce(seedRng, seedVal, useBaseline, lrScale, captureSnaps) {
    resetState();
    let rs = seedXor(seedRng);
    const theta = workTheta;
    const V = workV;
    const optCurve = new Float64Array(N_FRAMES);
    const snaps = captureSnaps ? new Array(N_FRAMES) : null;
    let evalIdx = 0;

    function record(curT) {
      while (evalIdx < N_FRAMES && curT >= EVAL_STEPS[evalIdx]) {
        const opt = evalPolicyOptimality();
        optCurve[evalIdx] = opt;
        if (captureSnaps) snaps[evalIdx] = captureSnapshot(opt, seedVal + EVAL_STEPS[evalIdx] * 17);
        evalIdx++;
      }
    }

    record(0);
    let t = 0;
    const alphaPi = (useBaseline ? 0.28 : 0.18) * lrScale;
    const alphaV = 0.30;
    const stepEnt = alphaPi * 0.008;

    while (t < TOTAL_STEPS) {
      let si = START_IDX;
      let len = 0;
      for (let k = 0; k < MAX_EP_LEN; k++) {
        if (probDirty[si]) ensureProb(si);
        const b = si << 2;
        const p0 = probCache[b], p1 = probCache[b + 1], p2 = probCache[b + 2];
        rs ^= rs << 13; rs ^= rs >>> 17; rs ^= rs << 5;
        const u = (rs >>> 0) * INV_2P32;
        const a = u < p0 ? 0 : (u < p0 + p1 ? 1 : (u < p0 + p1 + p2 ? 2 : 3));
        const sa = b + a;
        const nsi = nsTab[sa];
        const done = doneTab[sa];
        trajS[len] = si;
        trajA[len] = a;
        trajR[len] = done ? GOAL_REW : STEP_PEN;
        len++;
        t++;
        if (done || t >= TOTAL_STEPS) break;
        si = nsi;
      }
      let G = 0.0;
      for (let k = len - 1; k >= 0; k--) {
        G = trajR[k] + GAMMA * G;
        gsBuf[k] = G;
      }
      for (let k = 0; k < len; k++) {
        const st = trajS[k];
        const act = trajA[k];
        if (probDirty[st]) ensureProb(st);
        const b = st << 2;
        const p0 = probCache[b], p1 = probCache[b + 1], p2 = probCache[b + 2], p3 = probCache[b + 3];
        const t0 = theta[b], t1 = theta[b + 1], t2 = theta[b + 2], t3 = theta[b + 3];
        let adv;
        if (useBaseline) {
          adv = gsBuf[k] - V[st];
          V[st] += alphaV * adv;
        } else {
          adv = gsBuf[k];
        }
        if (adv > 4.0) adv = 4.0;
        else if (adv < -4.0) adv = -4.0;
        // 精确恒等式：∂H/∂θ_i = −p_i (θ_i − Σ_j p_j θ_j)
        const meanT = p0 * t0 + p1 * t1 + p2 * t2 + p3 * t3;
        const sc = alphaPi * adv;
        theta[b] = t0 - sc * p0 - stepEnt * p0 * (t0 - meanT);
        theta[b + 1] = t1 - sc * p1 - stepEnt * p1 * (t1 - meanT);
        theta[b + 2] = t2 - sc * p2 - stepEnt * p2 * (t2 - meanT);
        theta[b + 3] = t3 - sc * p3 - stepEnt * p3 * (t3 - meanT);
        theta[b + act] += sc;
        probDirty[st] = 1;
      }
      record(t);
    }
    record(TOTAL_STEPS);
    return { optCurve, snaps };
  }

  function runActorCritic(seedRng, seedVal, lrScale, captureSnaps) {
    resetState();
    let rs = seedXor(seedRng);
    const theta = workTheta;
    const V = workV;
    const optCurve = new Float64Array(N_FRAMES);
    const snaps = captureSnaps ? new Array(N_FRAMES) : null;
    let evalIdx = 0;

    function record(curT) {
      while (evalIdx < N_FRAMES && curT >= EVAL_STEPS[evalIdx]) {
        const opt = evalPolicyOptimality();
        optCurve[evalIdx] = opt;
        if (captureSnaps) snaps[evalIdx] = captureSnapshot(opt, seedVal + EVAL_STEPS[evalIdx] * 17);
        evalIdx++;
      }
    }

    record(0);
    let t = 0;
    const alphaPi = 0.52 * lrScale;
    const alphaV = 0.58;
    const stepEnt = alphaPi * 0.012;

    while (t < TOTAL_STEPS) {
      let si = START_IDX;
      for (let k = 0; k < MAX_EP_LEN; k++) {
        if (probDirty[si]) ensureProb(si);
        const b = si << 2;
        const p0 = probCache[b], p1 = probCache[b + 1], p2 = probCache[b + 2], p3 = probCache[b + 3];
        rs ^= rs << 13; rs ^= rs >>> 17; rs ^= rs << 5;
        const u = (rs >>> 0) * INV_2P32;
        const a = u < p0 ? 0 : (u < p0 + p1 ? 1 : (u < p0 + p1 + p2 ? 2 : 3));
        const sa = b + a;
        const nsi = nsTab[sa];
        const done = doneTab[sa];
        const r = done ? GOAL_REW : STEP_PEN;
        const delta = r + (done ? 0.0 : GAMMA * V[nsi]) - V[si];
        V[si] += alphaV * delta;

        let adv = delta;
        if (adv > 4.0) adv = 4.0;
        else if (adv < -4.0) adv = -4.0;
        const t0 = theta[b], t1 = theta[b + 1], t2 = theta[b + 2], t3 = theta[b + 3];
        const meanT = p0 * t0 + p1 * t1 + p2 * t2 + p3 * t3;
        const sc = alphaPi * adv;
        theta[b] = t0 - sc * p0 - stepEnt * p0 * (t0 - meanT);
        theta[b + 1] = t1 - sc * p1 - stepEnt * p1 * (t1 - meanT);
        theta[b + 2] = t2 - sc * p2 - stepEnt * p2 * (t2 - meanT);
        theta[b + 3] = t3 - sc * p3 - stepEnt * p3 * (t3 - meanT);
        theta[b + a] += sc;
        probDirty[si] = 1;

        t++;
        if (done || t >= TOTAL_STEPS) break;
        si = nsi;
      }
      record(t);
    }
    record(TOTAL_STEPS);
    return { optCurve, snaps };
  }

  function runPPO(seedRng, seedVal, lrScale, gaeLam, captureSnaps) {
    resetState();
    let rs = seedXor(seedRng);
    const theta = workTheta;
    const V = workV;
    const optCurve = new Float64Array(N_FRAMES);
    const snaps = captureSnaps ? new Array(N_FRAMES) : null;
    let evalIdx = 0;

    function record(curT) {
      while (evalIdx < N_FRAMES && curT >= EVAL_STEPS[evalIdx]) {
        const opt = evalPolicyOptimality();
        optCurve[evalIdx] = opt;
        if (captureSnaps) snaps[evalIdx] = captureSnapshot(opt, seedVal + EVAL_STEPS[evalIdx] * 17);
        evalIdx++;
      }
    }

    record(0);
    let t = 0;
    const clipEps = 0.20;
    const nEpochs = 3;
    const lrPi = (0.55 * lrScale) / nEpochs;
    const lrV = 0.45 / nEpochs;
    const stepEnt = lrPi * 0.015;
    const gl = GAMMA * gaeLam;

    let si = START_IDX;
    let epLen = 0;

    while (t < TOTAL_STEPS) {
      let nb = 0;
      for (let k = 0; k < BATCH_SIZE && t < TOTAL_STEPS; k++) {
        if (probDirty[si]) ensureProb(si);
        const b = si << 2;
        const p0 = probCache[b], p1 = probCache[b + 1], p2 = probCache[b + 2], p3 = probCache[b + 3];
        rs ^= rs << 13; rs ^= rs >>> 17; rs ^= rs << 5;
        const u = (rs >>> 0) * INV_2P32;
        let a, pAct;
        if (u < p0) { a = 0; pAct = p0; }
        else if (u < p0 + p1) { a = 1; pAct = p1; }
        else if (u < p0 + p1 + p2) { a = 2; pAct = p2; }
        else { a = 3; pAct = p3; }

        const sa = b + a;
        const nsi = nsTab[sa];
        const done = doneTab[sa];
        epLen++;
        const trunc = !done && epLen >= MAX_EP_LEN ? 1 : 0;

        bufS[nb] = si;
        bufA[nb] = a;
        bufR[nb] = done ? GOAL_REW : STEP_PEN;
        bufDone[nb] = done;
        bufTrunc[nb] = trunc;
        bufNextV[nb] = done ? 0.0 : V[nsi];
        bufOldP[nb] = pAct > 1e-9 ? pAct : 1e-9;
        bufV[nb] = V[si];
        nb++;
        t++;
        if (done || trunc) {
          si = START_IDX;
          epLen = 0;
        } else {
          si = nsi;
        }
      }

      // GAE(λ) 反向递推
      let gae = 0.0;
      let nextV = nb === 0 || bufDone[nb - 1] ? 0.0 : V[si];
      for (let i = nb - 1; i >= 0; i--) {
        if (bufDone[i]) {
          nextV = 0.0;
          gae = 0.0;
        } else if (bufTrunc[i]) {
          nextV = bufNextV[i];
          gae = 0.0;
        }
        const delta = bufR[i] + GAMMA * nextV - bufV[i];
        gae = delta + gl * gae;
        advs[i] = gae;
        rets[i] = gae + bufV[i];
        nextV = bufV[i];
      }

      let aMean = 0.0;
      for (let i = 0; i < nb; i++) aMean += advs[i];
      aMean /= nb;
      let aVar = 0.0;
      for (let i = 0; i < nb; i++) {
        const d = advs[i] - aMean;
        aVar += d * d;
      }
      const aStd = Math.sqrt(aVar / nb);
      if (aStd > 1e-6) {
        const invStd = 1.0 / (aStd + 1e-6);
        for (let i = 0; i < nb; i++) advs[i] = (advs[i] - aMean) * invStd;
      }

      for (let i = 0; i < nb; i++) order[i] = i;
      for (let ep = 0; ep < nEpochs; ep++) {
        for (let i = nb - 1; i > 0; i--) {
          rs ^= rs << 13; rs ^= rs >>> 17; rs ^= rs << 5;
          const j = (((rs >>> 0) * INV_2P32) * (i + 1)) | 0;
          const tmp = order[i];
          order[i] = order[j];
          order[j] = tmp;
        }
        for (let k = 0; k < nb; k++) {
          const idx = order[k];
          const st = bufS[idx];
          const act = bufA[idx];
          const adv = advs[idx];

          V[st] += lrV * (rets[idx] - V[st]);
          if (probDirty[st]) ensureProb(st);
          const b = st << 2;
          const p0 = probCache[b], p1 = probCache[b + 1], p2 = probCache[b + 2], p3 = probCache[b + 3];
          const pAct = act === 0 ? p0 : (act === 1 ? p1 : (act === 2 ? p2 : p3));

          let rho = (pAct > 1e-9 ? pAct : 1e-9) / bufOldP[idx];
          if (rho > RHO_MAX) rho = RHO_MAX;
          else if (rho < RHO_MIN) rho = RHO_MIN;

          const clipped = (adv > 0 && rho > 1.0 + clipEps) || (adv < 0 && rho < 1.0 - clipEps);
          const t0 = theta[b], t1 = theta[b + 1], t2 = theta[b + 2], t3 = theta[b + 3];
          const meanT = p0 * t0 + p1 * t1 + p2 * t2 + p3 * t3;
          if (clipped) {
            theta[b] = t0 - stepEnt * p0 * (t0 - meanT);
            theta[b + 1] = t1 - stepEnt * p1 * (t1 - meanT);
            theta[b + 2] = t2 - stepEnt * p2 * (t2 - meanT);
            theta[b + 3] = t3 - stepEnt * p3 * (t3 - meanT);
          } else {
            const sc = lrPi * rho * adv;
            theta[b] = t0 - sc * p0 - stepEnt * p0 * (t0 - meanT);
            theta[b + 1] = t1 - sc * p1 - stepEnt * p1 * (t1 - meanT);
            theta[b + 2] = t2 - sc * p2 - stepEnt * p2 * (t2 - meanT);
            theta[b + 3] = t3 - sc * p3 - stepEnt * p3 * (t3 - meanT);
            theta[b + act] += sc;
          }
          probDirty[st] = 1;
        }
      }
      record(t);
    }
    record(TOTAL_STEPS);
    return { optCurve, snaps };
  }

  const METHOD_IDS = ['reinforce', 'reinforce_b', 'actor_critic', 'ppo_clip'];

  function runAll(ctx, params, baseSeed) {
    const lrScale = params.alpha / 0.30;
    const gaeLam = params.lam;

    const allCurves = {};
    const repSnaps = {};

    for (let mi = 0; mi < METHOD_IDS.length; mi++) {
      const m = METHOD_IDS[mi];
      const runs = new Array(N_SEEDS);
      const mean = new Array(N_FRAMES).fill(0);
      const std = new Array(N_FRAMES).fill(0);

      for (let sd = 0; sd < N_SEEDS; sd++) {
        const seedVal = (baseSeed + sd * 7919) >>> 0;
        const rng = ctx.rng(seedVal);
        let res;
        if (m === 'reinforce') res = runReinforce(rng, seedVal, false, lrScale, false);
        else if (m === 'reinforce_b') res = runReinforce(rng, seedVal, true, lrScale, false);
        else if (m === 'actor_critic') res = runActorCritic(rng, seedVal, lrScale, false);
        else res = runPPO(rng, seedVal, lrScale, gaeLam, false);

        runs[sd] = res.optCurve;
        for (let i = 0; i < N_FRAMES; i++) mean[i] += res.optCurve[i];
      }
      for (let i = 0; i < N_FRAMES; i++) mean[i] /= N_SEEDS;
      for (let i = 0; i < N_FRAMES; i++) {
        let ss = 0;
        for (let sd = 0; sd < N_SEEDS; sd++) {
          const d = runs[sd][i] - mean[i];
          ss += d * d;
        }
        std[i] = Math.sqrt(ss / N_SEEDS);
      }

      const targetEnd = mean[N_FRAMES - 1];
      let repSd = 0;
      let bestDiff = Infinity;
      for (let sd = 0; sd < N_SEEDS; sd++) {
        const diff = Math.abs(runs[sd][N_FRAMES - 1] - targetEnd);
        if (diff < bestDiff) { bestDiff = diff; repSd = sd; }
      }
      const repSeedVal = (baseSeed + repSd * 7919) >>> 0;
      const repRng = ctx.rng(repSeedVal);
      if (m === 'reinforce') repSnaps[m] = runReinforce(repRng, repSeedVal, false, lrScale, true).snaps;
      else if (m === 'reinforce_b') repSnaps[m] = runReinforce(repRng, repSeedVal, true, lrScale, true).snaps;
      else if (m === 'actor_critic') repSnaps[m] = runActorCritic(repRng, repSeedVal, lrScale, true).snaps;
      else repSnaps[m] = runPPO(repRng, repSeedVal, lrScale, gaeLam, true).snaps;
      allCurves[m] = { mean, std };
    }

    const cards = {};
    for (const id of METHOD_IDS) {
      cards[id] = {
        metricText(fi) {
          const mu = allCurves[id].mean[fi];
          const sd = allCurves[id].std[fi];
          return `最优 ${window.RLSimCompare.fmtNum(mu, 1)}% · σ ${window.RLSimCompare.fmtNum(sd, 1)}%`;
        },
        drawLeft(g, rect, fi, C, col, font) {
          const snap = repSnaps[id][fi];
          const footH = 14;
          const gridRect = { x: rect.x, y: rect.y, w: rect.w, h: Math.max(40, rect.h - footH) };
          const lay = window.RLSimCompare.drawGrid(g, gridRect, {
            rows: H,
            cols: W,
            walls: WALL_SET,
            values: snap.cert,
            vmin: 0,
            vmax: 1.0,
            color: col,
            start: START,
            goal: GOAL,
            startLabel: 'S',
            goalLabel: '+1',
            arrows: snap.arrows,
            trail: snap.reached ? snap.trail : null,
            C,
            font,
          });

          if (!snap.reached && snap.trail.length > 1) {
            const { ox, oy, cw } = lay;
            g.save();
            g.setLineDash([3, 3]);
            g.strokeStyle = window.RLSimCompare.hexToRgba(col, 0.72);
            g.lineWidth = Math.max(1.3, cw * 0.09);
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

          g.save();
          g.fillStyle = snap.reached ? col : C.muted;
          g.font = font(9.5, 500);
          g.textAlign = 'center';
          g.textBaseline = 'bottom';
          g.fillText(
            `确定度 ${snap.meanCert.toFixed(2)} · ${snap.reached ? `抵达 (${snap.trail.length - 1}步)` : '探索中'}`,
            rect.x + rect.w / 2,
            rect.y + rect.h - 1
          );
          g.restore();
        },
      };
    }

    return {
      nFrames: N_FRAMES,
      checkpoints: EVAL_STEPS,
      allCurves,
      cards,
      frameLabel: (fi) => `t = ${EVAL_STEPS[fi]} / ${TOTAL_STEPS}`,
      curveSpec: {
        ymin: 0,
        ymax: 108,
        xlabel: '环境交互步 t',
        ylabel: '最优率 (%)',
        hlines: [{ y: 100, label: '100% 最优' }],
      },
    };
  }

  window.RLDemo.register('sim-compare-06', (ctx) => {
    window.RLSimCompare.mount(ctx, {
      subtitle: `6×9 Dyna-Maze Softmax 策略梯度（γ = ${GAMMA}，${N_SEEDS} 种子精确评估最优率均值 ± 1 SD；左图热色 = 确定度 max π(a|s)）`,
      seed: 300,
      fps: 7,
      holdEnd: 14,
      aspect: 0.45,
      minHeight: 152,
      maxHeight: 218,
      leftRatio: 0.46,
      controls: [
        {
          type: 'slider',
          key: 'alpha',
          label: '策略步长 α',
          min: 0.10,
          max: 0.60,
          step: 0.05,
          value: 0.30,
          format: (v) => v.toFixed(2),
        },
        {
          type: 'slider',
          key: 'lam',
          label: 'GAE 衰减 λ',
          min: 0.0,
          max: 0.98,
          step: 0.02,
          value: 0.92,
          format: (v) => v.toFixed(2),
        },
      ],
      methods: [
        {
          id: 'reinforce',
          name: 'REINFORCE · 蒙特卡洛策略梯度',
          short: 'REINFORCE',
          colorKey: 4,
          formula: 'Y_t = G_t,  θ ← θ + α Y_t ∇log π_θ(a_t|s_t)',
        },
        {
          id: 'reinforce_b',
          name: 'REINFORCE + 状态基线 b(s)',
          short: 'REINFORCE+b(s)',
          colorKey: 2,
          formula: 'Y_t = G_t − b(s_t),  b(s) ≈ V(s) 无偏降方差',
        },
        {
          id: 'actor_critic',
          name: '行动者–评论者 · Actor-Critic',
          short: 'Actor-Critic',
          colorKey: 5,
          formula: 'Y_t = δ_t = r_{t+1} + γ V(s_{t+1}) − V(s_t)  (d_π 自举)',
        },
        {
          id: 'ppo_clip',
          name: 'PPO-Clip + GAE(λ)',
          short: 'PPO-Clip+GAE',
          colorKey: 1,
          formula: 'Y_t = Â_t^{GAE},  min(ρ_t Y_t, clip(ρ_t, 1±ε) Y_t)',
        },
      ],
      simulate: (params, seed) => runAll(ctx, params, seed),
    });
  });
})();
