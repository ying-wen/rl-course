/* 第 8 章 · 多法同步对比：6×9 捷径迷宫开墙后的规划传播与非平稳适应
 * （Q-learning、Dyna-Q、优先扫描 Prioritized Sweeping、Dyna-Q+）。
 * 依托 demo-core.js（window.RLDemo）与 sim-compare-core.js（window.RLSimCompare）：
 * 在 t = 1200 步突然打开右侧通道 (3,8)，多随机种子同源初探实时仿真累计奖励均值±标准差，
 * 并在左侧 6×9 迷宫同步展示动态墙体、状态价值热力图、贪心策略箭头与路径切换。 */
(() => {
  'use strict';

  const H = 6;
  const W = 9;
  const N_S = H * W; // 54
  const N_SA = N_S * 4; // 216
  const START = [5, 3];
  const GOAL = [0, 8];
  const SHORTCUT = [3, 8];
  const START_IDX = START[0] * W + START[1];
  const GOAL_IDX = GOAL[0] * W + GOAL[1];
  const SHORTCUT_IDX = SHORTCUT[0] * W + SHORTCUT[1];
  const CHANGE_STEP = 1200;
  const TOTAL_STEPS = 4000;
  const ALPHA = 0.8;
  const GAMMA = 0.95;
  const EPS = 0.10;
  const PS_THETA = 1e-4;
  const N_SEEDS = 6;
  const DIRS = [[-1, 0], [0, 1], [1, 0], [0, -1]];
  const INV_2P32 = 1 / 4294967296;

  const WALLS_BEFORE_SET = new Set();
  const WALLS_AFTER_SET = new Set();
  const WALL_BEFORE_MASK = new Uint8Array(N_S);
  const WALL_AFTER_MASK = new Uint8Array(N_S);
  for (let c = 1; c <= 8; c++) {
    WALLS_BEFORE_SET.add(`3,${c}`);
    WALL_BEFORE_MASK[3 * W + c] = 1;
    if (c <= 7) {
      WALLS_AFTER_SET.add(`3,${c}`);
      WALL_AFTER_MASK[3 * W + c] = 1;
    }
  }

  // 预建 √τ 查找表（0..4000），避免 Dyna-Q+ 规划循环内重复调用 Math.sqrt
  const SQRT_TAB = new Float64Array(TOTAL_STEPS + 1);
  for (let i = 0; i <= TOTAL_STEPS; i++) SQRT_TAB[i] = Math.sqrt(i);

  // 预建开墙前/后两张确定性转移表（到达目标得 +1 并终止重置）
  function buildTrans(wallMask) {
    const nsTab = new Int16Array(N_SA);
    const rTab = new Float64Array(N_SA);
    const doneTab = new Uint8Array(N_SA);
    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) {
        const s = r * W + c;
        for (let a = 0; a < 4; a++) {
          const sa = s * 4 + a;
          const nr = r + DIRS[a][0];
          const nc = c + DIRS[a][1];
          const cand = nr * W + nc;
          const ns = nr >= 0 && nr < H && nc >= 0 && nc < W && !wallMask[cand] ? cand : s;
          if (ns === GOAL_IDX) {
            nsTab[sa] = START_IDX;
            rTab[sa] = 1.0;
            doneTab[sa] = 1;
          } else {
            nsTab[sa] = ns;
            rTab[sa] = 0.0;
            doneTab[sa] = 0;
          }
        }
      }
    }
    return { nsTab, rTab, doneTab };
  }

  const TRANS_BEFORE = buildTrans(WALL_BEFORE_MASK);
  const TRANS_AFTER = buildTrans(WALL_AFTER_MASK);
  const NS_B = TRANS_BEFORE.nsTab;
  const R_B = TRANS_BEFORE.rTab;
  const DONE_B = TRANS_BEFORE.doneTab;
  const NS_A = TRANS_AFTER.nsTab;
  const R_A = TRANS_AFTER.rTab;
  const DONE_A = TRANS_AFTER.doneTab;

  // 41 帧同步检查点：在开墙时刻 t = 1200 后加密采样以清晰呈现路径切换
  const CHECKPOINTS = [];
  for (let t = 0; t < CHANGE_STEP; t += 100) CHECKPOINTS.push(t);
  for (let t = CHANGE_STEP; t <= CHANGE_STEP + 960; t += 80) CHECKPOINTS.push(t);
  for (let t = CHANGE_STEP + 1080; t < TOTAL_STEPS; t += 120) CHECKPOINTS.push(t);
  if (CHECKPOINTS[CHECKPOINTS.length - 1] !== TOTAL_STEPS) CHECKPOINTS.push(TOTAL_STEPS);
  const N_FRAMES = CHECKPOINTS.length;

  function evalGreedyPath(Q, t) {
    const nsTab = t < CHANGE_STEP ? NS_B : NS_A;
    const doneTab = t < CHANGE_STEP ? DONE_B : DONE_A;
    const path = [START];
    let s = START_IDX;
    const seen = new Uint8Array(N_S);
    let reached = false;
    let usesShortcut = false;
    for (let step = 0; step < 36; step++) {
      const b = s << 2;
      let mx = Q[b];
      let mn = mx;
      let bestA = 0;
      for (let a = 1; a < 4; a++) {
        const v = Q[b + a];
        if (v > mx) { mx = v; bestA = a; }
        if (v < mn) mn = v;
      }
      if (mx - mn <= 1e-9) break;
      const sa = b + bestA;
      if (doneTab[sa]) {
        path.push(GOAL);
        reached = true;
        break;
      }
      const ns = nsTab[sa];
      if (ns === SHORTCUT_IDX) usesShortcut = true;
      path.push([(ns / W) | 0, ns % W]);
      seen[ns]++;
      if (seen[ns] > 2) break;
      s = ns;
    }
    return { path, reached, usesShortcut, steps: reached ? path.length - 1 : -1 };
  }

  function captureSnapshot(Q, t, cumR) {
    const V = new Float64Array(N_S);
    const arrows = new Int8Array(N_S).fill(-1);
    for (let s = 0; s < N_S; s++) {
      const b = s << 2;
      let mx = Q[b];
      let mn = mx;
      let bestA = 0;
      for (let a = 1; a < 4; a++) {
        const v = Q[b + a];
        if (v > mx) { mx = v; bestA = a; }
        if (v < mn) mn = v;
      }
      V[s] = mx;
      if (mx - mn > 1e-4) arrows[s] = bestA;
    }
    const gp = evalGreedyPath(Q, t);
    return { V, arrows, cumR, ...gp };
  }

  // 复用工作缓冲区（零热循环 GC 分配）
  const workQ = new Float64Array(N_SA);
  const modelNs = new Int16Array(N_SA);
  const modelR = new Float64Array(N_SA);
  const modelDone = new Uint8Array(N_SA);
  const modelKnown = new Uint8Array(N_SA);
  const lastVisit = new Int32Array(N_SA);
  const visitedStateFlag = new Uint8Array(N_S);
  const visitedStates = new Int16Array(N_S);
  const visitedSAFlag = new Uint8Array(N_SA);
  const visitedSA = new Int16Array(N_SA);
  const bestPrio = new Float64Array(N_SA);
  let heapPrio = new Float64Array(1024);
  let heapSA = new Int16Array(1024);
  const preds = Array.from({ length: N_S }, () => new Int16Array(12));
  const predLen = new Uint8Array(N_S);

  function pickEpsGreedy(Q, s, st) {
    let x = st[0];
    x ^= x << 13; x ^= x >>> 17; x ^= x << 5;
    const uEps = (x >>> 0) * INV_2P32;
    let a;
    if (uEps < EPS) {
      x ^= x << 13; x ^= x >>> 17; x ^= x << 5;
      a = (x >>> 0) & 3;
    } else {
      const b = s << 2;
      const q0 = Q[b], q1 = Q[b + 1], q2 = Q[b + 2], q3 = Q[b + 3];
      let mx = q0;
      if (q1 > mx) mx = q1;
      if (q2 > mx) mx = q2;
      if (q3 > mx) mx = q3;
      const tol = mx - 1e-12;
      let cnt = 0;
      a = 0;
      if (q0 >= tol) { cnt = 1; a = 0; }
      if (q1 >= tol) {
        cnt++;
        if (cnt === 1) a = 1;
        else {
          x ^= x << 13; x ^= x >>> 17; x ^= x << 5;
          if ((x >>> 0) * INV_2P32 * cnt < 1) a = 1;
        }
      }
      if (q2 >= tol) {
        cnt++;
        if (cnt === 1) a = 2;
        else {
          x ^= x << 13; x ^= x >>> 17; x ^= x << 5;
          if ((x >>> 0) * INV_2P32 * cnt < 1) a = 2;
        }
      }
      if (q3 >= tol) {
        cnt++;
        if (cnt === 1) a = 3;
        else {
          x ^= x << 13; x ^= x >>> 17; x ^= x << 5;
          if ((x >>> 0) * INV_2P32 * cnt < 1) a = 3;
        }
      }
    }
    st[0] = x;
    return a;
  }

  const rngBox = new Int32Array(1);

  function seedXorshift(seedRng) {
    let x = (seedRng() * 4294967296) | 0;
    if (x === 0) x = 0x9e3779b9 | 0;
    return x;
  }

  function runQLearning(seedRng, captureSnaps) {
    const Q = workQ;
    Q.fill(0);
    rngBox[0] = seedXorshift(seedRng);
    const curve = new Float64Array(N_FRAMES);
    const snaps = captureSnaps ? new Array(N_FRAMES) : null;
    let cpIdx = 1;
    let cumR = 0.0;
    let s = START_IDX;
    if (captureSnaps) snaps[0] = captureSnapshot(Q, 0, 0.0);

    for (let t = 1; t <= TOTAL_STEPS; t++) {
      const a = pickEpsGreedy(Q, s, rngBox);
      const sa = (s << 2) + a;
      const before = t < CHANGE_STEP;
      const ns = before ? NS_B[sa] : NS_A[sa];
      const r = before ? R_B[sa] : R_A[sa];
      const done = before ? DONE_B[sa] : DONE_A[sa];

      let target = r;
      if (!done) {
        const nb = ns << 2;
        let mx = Q[nb];
        if (Q[nb + 1] > mx) mx = Q[nb + 1];
        if (Q[nb + 2] > mx) mx = Q[nb + 2];
        if (Q[nb + 3] > mx) mx = Q[nb + 3];
        target = r + GAMMA * mx;
      }
      Q[sa] += ALPHA * (target - Q[sa]);
      cumR += r;
      s = done ? START_IDX : ns;

      if (cpIdx < N_FRAMES && t === CHECKPOINTS[cpIdx]) {
        curve[cpIdx] = cumR;
        if (captureSnaps) snaps[cpIdx] = captureSnapshot(Q, t, cumR);
        cpIdx++;
      }
    }
    return { curve, snaps, endUsesShortcut: captureSnaps ? snaps[N_FRAMES - 1].usesShortcut : evalGreedyPath(Q, TOTAL_STEPS).usesShortcut };
  }

  function runDynaQ(seedRng, nPlan, captureSnaps) {
    const Q = workQ;
    Q.fill(0);
    visitedSAFlag.fill(0);
    let nVisitedSA = 0;
    rngBox[0] = seedXorshift(seedRng);
    // 规划独立随机流，保证首回合探索路径与 Q-learning 同源可比
    let px = (seedRng() * 4294967296) | 0;
    if (px === 0) px = 0x517cc1b7 | 0;

    const curve = new Float64Array(N_FRAMES);
    const snaps = captureSnaps ? new Array(N_FRAMES) : null;
    let cpIdx = 1;
    let cumR = 0.0;
    let s = START_IDX;
    if (captureSnaps) snaps[0] = captureSnapshot(Q, 0, 0.0);

    for (let t = 1; t <= TOTAL_STEPS; t++) {
      const a = pickEpsGreedy(Q, s, rngBox);
      const sa = (s << 2) + a;
      const before = t < CHANGE_STEP;
      const ns = before ? NS_B[sa] : NS_A[sa];
      const r = before ? R_B[sa] : R_A[sa];
      const done = before ? DONE_B[sa] : DONE_A[sa];

      let target = r;
      if (!done) {
        const nb = ns << 2;
        let mx = Q[nb];
        if (Q[nb + 1] > mx) mx = Q[nb + 1];
        if (Q[nb + 2] > mx) mx = Q[nb + 2];
        if (Q[nb + 3] > mx) mx = Q[nb + 3];
        target = r + GAMMA * mx;
      }
      Q[sa] += ALPHA * (target - Q[sa]);

      if (!visitedSAFlag[sa]) {
        visitedSAFlag[sa] = 1;
        visitedSA[nVisitedSA++] = sa;
      }
      modelNs[sa] = ns;
      modelR[sa] = r;
      modelDone[sa] = done;

      const scaleSA = INV_2P32 * nVisitedSA;
      for (let k = 0; k < nPlan; k++) {
        px ^= px << 13; px ^= px >>> 17; px ^= px << 5;
        const psa = visitedSA[((px >>> 0) * scaleSA) | 0];
        let pt = modelR[psa];
        if (!modelDone[psa]) {
          const nb = modelNs[psa] << 2;
          let mx = Q[nb];
          if (Q[nb + 1] > mx) mx = Q[nb + 1];
          if (Q[nb + 2] > mx) mx = Q[nb + 2];
          if (Q[nb + 3] > mx) mx = Q[nb + 3];
          pt += GAMMA * mx;
        }
        Q[psa] += ALPHA * (pt - Q[psa]);
      }

      cumR += r;
      s = done ? START_IDX : ns;

      if (cpIdx < N_FRAMES && t === CHECKPOINTS[cpIdx]) {
        curve[cpIdx] = cumR;
        if (captureSnaps) snaps[cpIdx] = captureSnapshot(Q, t, cumR);
        cpIdx++;
      }
    }
    return { curve, snaps, endUsesShortcut: captureSnaps ? snaps[N_FRAMES - 1].usesShortcut : evalGreedyPath(Q, TOTAL_STEPS).usesShortcut };
  }

  function runPrioSweep(seedRng, nPlan, captureSnaps) {
    const Q = workQ;
    Q.fill(0);
    modelKnown.fill(0);
    bestPrio.fill(0);
    predLen.fill(0);
    let heapSize = 0;
    rngBox[0] = seedXorshift(seedRng);

    function heapPush(p, sa) {
      if (heapSize >= heapPrio.length) {
        const nextP = new Float64Array(heapPrio.length * 2);
        nextP.set(heapPrio);
        heapPrio = nextP;
        const nextSA = new Int16Array(heapSA.length * 2);
        nextSA.set(heapSA);
        heapSA = nextSA;
      }
      let i = heapSize++;
      while (i > 0) {
        const par = (i - 1) >> 1;
        if (heapPrio[par] >= p) break;
        heapPrio[i] = heapPrio[par];
        heapSA[i] = heapSA[par];
        i = par;
      }
      heapPrio[i] = p;
      heapSA[i] = sa;
    }

    const curve = new Float64Array(N_FRAMES);
    const snaps = captureSnaps ? new Array(N_FRAMES) : null;
    let cpIdx = 1;
    let cumR = 0.0;
    let s = START_IDX;
    if (captureSnaps) snaps[0] = captureSnapshot(Q, 0, 0.0);

    for (let t = 1; t <= TOTAL_STEPS; t++) {
      const a = pickEpsGreedy(Q, s, rngBox);
      const sa = (s << 2) + a;
      const before = t < CHANGE_STEP;
      const ns = before ? NS_B[sa] : NS_A[sa];
      const r = before ? R_B[sa] : R_A[sa];
      const done = before ? DONE_B[sa] : DONE_A[sa];

      if (modelKnown[sa] && !modelDone[sa] && modelNs[sa] !== ns) {
        const oldNs = modelNs[sa];
        const oArr = preds[oldNs];
        const oLen = predLen[oldNs];
        for (let j = 0; j < oLen; j++) {
          if (oArr[j] === sa) {
            oArr[j] = oArr[oLen - 1];
            predLen[oldNs] = oLen - 1;
            break;
          }
        }
      }
      if (!done) {
        const pArr = preds[ns];
        const pLen = predLen[ns];
        let exists = false;
        for (let j = 0; j < pLen; j++) {
          if (pArr[j] === sa) { exists = true; break; }
        }
        if (!exists && pLen < 12) {
          pArr[pLen] = sa;
          predLen[ns] = pLen + 1;
        }
      }
      modelKnown[sa] = 1;
      modelNs[sa] = ns;
      modelR[sa] = r;
      modelDone[sa] = done;

      let target = r;
      if (!done) {
        const nb = ns << 2;
        let mx = Q[nb];
        if (Q[nb + 1] > mx) mx = Q[nb + 1];
        if (Q[nb + 2] > mx) mx = Q[nb + 2];
        if (Q[nb + 3] > mx) mx = Q[nb + 3];
        target = r + GAMMA * mx;
      }
      let tdErr = target - Q[sa];
      if (tdErr < 0) tdErr = -tdErr;
      if (tdErr > PS_THETA && tdErr > bestPrio[sa]) {
        bestPrio[sa] = tdErr;
        heapPush(tdErr, sa);
      }

      let updates = 0;
      while (heapSize > 0 && updates < nPlan) {
        const pVal = heapPrio[0];
        const psa = heapSA[0];
        heapSize--;
        if (heapSize > 0) {
          const lp = heapPrio[heapSize];
          const lsa = heapSA[heapSize];
          let hi = 0;
          const half = heapSize >> 1;
          while (hi < half) {
            let ch = (hi << 1) + 1;
            const right = ch + 1;
            if (right < heapSize && heapPrio[right] > heapPrio[ch]) ch = right;
            if (lp >= heapPrio[ch]) break;
            heapPrio[hi] = heapPrio[ch];
            heapSA[hi] = heapSA[ch];
            hi = ch;
          }
          heapPrio[hi] = lp;
          heapSA[hi] = lsa;
        }
        const curBest = bestPrio[psa];
        if (pVal < curBest - 1e-12 || curBest <= PS_THETA) continue;
        bestPrio[psa] = 0.0;

        let pt = modelR[psa];
        if (!modelDone[psa]) {
          const nb = modelNs[psa] << 2;
          let mx = Q[nb];
          if (Q[nb + 1] > mx) mx = Q[nb + 1];
          if (Q[nb + 2] > mx) mx = Q[nb + 2];
          if (Q[nb + 3] > mx) mx = Q[nb + 3];
          pt += GAMMA * mx;
        }
        Q[psa] += ALPHA * (pt - Q[psa]);
        updates++;

        const ps = psa >> 2;
        const pArr = preds[ps];
        const pLen = predLen[ps];
        for (let j = 0; j < pLen; j++) {
          const bsa = pArr[j];
          let bt = modelR[bsa];
          if (!modelDone[bsa]) {
            const nb = modelNs[bsa] << 2;
            let mx = Q[nb];
            if (Q[nb + 1] > mx) mx = Q[nb + 1];
            if (Q[nb + 2] > mx) mx = Q[nb + 2];
            if (Q[nb + 3] > mx) mx = Q[nb + 3];
            bt += GAMMA * mx;
          }
          let bp = bt - Q[bsa];
          if (bp < 0) bp = -bp;
          if (bp > PS_THETA && bp > bestPrio[bsa]) {
            bestPrio[bsa] = bp;
            heapPush(bp, bsa);
          }
        }
      }

      cumR += r;
      s = done ? START_IDX : ns;

      if (cpIdx < N_FRAMES && t === CHECKPOINTS[cpIdx]) {
        curve[cpIdx] = cumR;
        if (captureSnaps) snaps[cpIdx] = captureSnapshot(Q, t, cumR);
        cpIdx++;
      }
    }
    return { curve, snaps, endUsesShortcut: captureSnaps ? snaps[N_FRAMES - 1].usesShortcut : evalGreedyPath(Q, TOTAL_STEPS).usesShortcut };
  }

  function runDynaQPlus(seedRng, nPlan, kappa, captureSnaps) {
    const Q = workQ;
    Q.fill(0);
    modelKnown.fill(0);
    lastVisit.fill(0);
    visitedStateFlag.fill(0);
    let nVisitedStates = 0;
    rngBox[0] = seedXorshift(seedRng);
    let px = (seedRng() * 4294967296) | 0;
    if (px === 0) px = 0x27d4eb2d | 0;

    const curve = new Float64Array(N_FRAMES);
    const snaps = captureSnaps ? new Array(N_FRAMES) : null;
    let cpIdx = 1;
    let cumR = 0.0;
    let s = START_IDX;
    if (captureSnaps) snaps[0] = captureSnapshot(Q, 0, 0.0);

    for (let t = 1; t <= TOTAL_STEPS; t++) {
      const a = pickEpsGreedy(Q, s, rngBox);
      const sa = (s << 2) + a;
      const before = t < CHANGE_STEP;
      const ns = before ? NS_B[sa] : NS_A[sa];
      const r = before ? R_B[sa] : R_A[sa];
      const done = before ? DONE_B[sa] : DONE_A[sa];

      let target = r;
      if (!done) {
        const nb = ns << 2;
        let mx = Q[nb];
        if (Q[nb + 1] > mx) mx = Q[nb + 1];
        if (Q[nb + 2] > mx) mx = Q[nb + 2];
        if (Q[nb + 3] > mx) mx = Q[nb + 3];
        target = r + GAMMA * mx;
      }
      Q[sa] += ALPHA * (target - Q[sa]);

      if (!visitedStateFlag[s]) {
        visitedStateFlag[s] = 1;
        visitedStates[nVisitedStates++] = s;
        const base = s << 2;
        for (let aa = 0; aa < 4; aa++) {
          const k = base + aa;
          if (!modelKnown[k]) {
            modelKnown[k] = 1;
            modelNs[k] = s;
            modelR[k] = 0.0;
            modelDone[k] = 0;
          }
        }
      }
      modelKnown[sa] = 1;
      modelNs[sa] = ns;
      modelR[sa] = r;
      modelDone[sa] = done;
      lastVisit[sa] = t;

      const scaleChoice = INV_2P32 * (nVisitedStates << 2);
      for (let k = 0; k < nPlan; k++) {
        px ^= px << 13; px ^= px >>> 17; px ^= px << 5;
        const pick = ((px >>> 0) * scaleChoice) | 0;
        const psa = (visitedStates[pick >> 2] << 2) | (pick & 3);
        let pt = modelR[psa];
        if (kappa > 0) {
          const tau = t - lastVisit[psa];
          if (tau > 0) pt += kappa * SQRT_TAB[tau];
        }
        if (!modelDone[psa]) {
          const nb = modelNs[psa] << 2;
          let mx = Q[nb];
          if (Q[nb + 1] > mx) mx = Q[nb + 1];
          if (Q[nb + 2] > mx) mx = Q[nb + 2];
          if (Q[nb + 3] > mx) mx = Q[nb + 3];
          pt += GAMMA * mx;
        }
        Q[psa] += ALPHA * (pt - Q[psa]);
      }

      cumR += r;
      s = done ? START_IDX : ns;

      if (cpIdx < N_FRAMES && t === CHECKPOINTS[cpIdx]) {
        curve[cpIdx] = cumR;
        if (captureSnaps) snaps[cpIdx] = captureSnapshot(Q, t, cumR);
        cpIdx++;
      }
    }
    return { curve, snaps, endUsesShortcut: captureSnaps ? snaps[N_FRAMES - 1].usesShortcut : evalGreedyPath(Q, TOTAL_STEPS).usesShortcut };
  }

  const METHOD_IDS = ['qlearning', 'dynaq', 'prio_sweep', 'dynaq_plus'];

  function runAll(ctx, params, baseSeed) {
    const nPlan = Math.max(1, Math.round(params.nPlan));
    const kappa = params.kappa;

    const allCurves = {};
    const repSnaps = {};
    let yMax = 20;

    for (let mi = 0; mi < METHOD_IDS.length; mi++) {
      const m = METHOD_IDS[mi];
      const runs = new Array(N_SEEDS);
      const endSc = new Uint8Array(N_SEEDS);
      const mean = new Array(N_FRAMES).fill(0);
      const std = new Array(N_FRAMES).fill(0);

      for (let sd = 0; sd < N_SEEDS; sd++) {
        // 四法共用同源探索种子（ctx.rng(seed + k * 7919)），消除首回合随机游走噪声
        const rng = ctx.rng((baseSeed + sd * 7919) >>> 0);
        let res;
        if (m === 'qlearning') res = runQLearning(rng, false);
        else if (m === 'dynaq') res = runDynaQ(rng, nPlan, false);
        else if (m === 'prio_sweep') res = runPrioSweep(rng, nPlan, false);
        else res = runDynaQPlus(rng, nPlan, kappa, false);

        runs[sd] = res.curve;
        endSc[sd] = res.endUsesShortcut ? 1 : 0;
        for (let i = 0; i < N_FRAMES; i++) mean[i] += res.curve[i];
      }
      for (let i = 0; i < N_FRAMES; i++) mean[i] /= N_SEEDS;
      for (let i = 0; i < N_FRAMES; i++) {
        let ss = 0;
        for (let sd = 0; sd < N_SEEDS; sd++) {
          const d = runs[sd][i] - mean[i];
          ss += d * d;
        }
        std[i] = Math.sqrt(ss / N_SEEDS);
        if (mean[i] + std[i] * 0.5 > yMax) yMax = mean[i] + std[i] * 0.5;
      }

      const targetEnd = mean[N_FRAMES - 1];
      const preferSc = m === 'dynaq_plus' && kappa > 0 ? 1 : (m === 'dynaq' || m === 'prio_sweep' ? 0 : -1);
      let repSd = 0;
      let bestScore = Infinity;
      for (let sd = 0; sd < N_SEEDS; sd++) {
        const diff = Math.abs(runs[sd][N_FRAMES - 1] - targetEnd);
        const penalty = preferSc >= 0 && endSc[sd] !== preferSc ? 1e4 : 0;
        if (diff + penalty < bestScore) { bestScore = diff + penalty; repSd = sd; }
      }
      const repRng = ctx.rng((baseSeed + repSd * 7919) >>> 0);
      if (m === 'qlearning') repSnaps[m] = runQLearning(repRng, true).snaps;
      else if (m === 'dynaq') repSnaps[m] = runDynaQ(repRng, nPlan, true).snaps;
      else if (m === 'prio_sweep') repSnaps[m] = runPrioSweep(repRng, nPlan, true).snaps;
      else repSnaps[m] = runDynaQPlus(repRng, nPlan, kappa, true).snaps;
      allCurves[m] = { mean, std };
    }

    const cards = {};
    for (const id of METHOD_IDS) {
      cards[id] = {
        metricText(fi) {
          const rMean = allCurves[id].mean[fi];
          const snap = repSnaps[id][fi];
          const stepTxt = snap.reached ? `${snap.steps}步` : '探索中';
          return `累计 ${window.RLSimCompare.fmtNum(rMean, 1)} · ${stepTxt}`;
        },
        drawLeft(g, rect, fi, C, col, font) {
          const t = CHECKPOINTS[fi];
          const opened = t >= CHANGE_STEP;
          const snap = repSnaps[id][fi];
          const footH = 14;
          const gridRect = { x: rect.x, y: rect.y, w: rect.w, h: Math.max(40, rect.h - footH) };
          const pathCol = opened && snap.usesShortcut ? (C.dark ? '#4ade80' : '#15803d') : col;

          const lay = window.RLSimCompare.drawGrid(g, gridRect, {
            rows: H,
            cols: W,
            walls: opened ? WALLS_AFTER_SET : WALLS_BEFORE_SET,
            values: snap.V,
            vmin: 0,
            vmax: 1.0,
            color: col,
            start: START,
            goal: GOAL,
            startLabel: 'S',
            goalLabel: '+1',
            arrows: snap.arrows,
            trail: snap.reached ? snap.path : null,
            C,
            font,
          });

          const { ox, oy, cw } = lay;

          // 开墙后高亮 (3,8) 捷径格
          if (opened) {
            const sx = ox + SHORTCUT[1] * cw;
            const sy = oy + SHORTCUT[0] * cw;
            const scCol = C.dark ? '#4ade80' : '#16a34a';
            g.save();
            g.fillStyle = window.RLSimCompare.hexToRgba(scCol, snap.usesShortcut ? 0.32 : 0.18);
            g.fillRect(sx + 1, sy + 1, cw - 2, cw - 2);
            g.strokeStyle = scCol;
            g.lineWidth = 1.6;
            g.strokeRect(sx + 1, sy + 1, cw - 2, cw - 2);
            if (cw >= 16) {
              g.fillStyle = C.dark ? '#bbf7d0' : '#15803d';
              g.font = font(Math.max(7, Math.min(9, cw * 0.38)), 700);
              g.textAlign = 'center';
              g.textBaseline = 'middle';
              g.fillText('捷径', sx + cw / 2, sy + cw / 2);
            }
            g.restore();
          }

          if (opened && snap.usesShortcut && snap.reached && snap.path.length > 1) {
            g.save();
            g.strokeStyle = pathCol;
            g.lineWidth = Math.max(2.0, Math.min(3.0, cw * 0.15));
            g.lineJoin = 'round';
            g.lineCap = 'round';
            g.beginPath();
            for (let k = 0; k < snap.path.length; k++) {
              const px = ox + (snap.path[k][1] + 0.5) * cw;
              const py = oy + (snap.path[k][0] + 0.5) * cw;
              if (k === 0) g.moveTo(px, py);
              else g.lineTo(px, py);
            }
            g.stroke();
            g.restore();
          }

          let statusTxt;
          let statusCol = C.muted;
          if (!opened) {
            statusTxt = snap.reached ? `左侧绕路 (${snap.steps} 步)` : '探索迷宫中…';
          } else if (snap.usesShortcut && snap.reached) {
            statusTxt = `已发现右端捷径 (${snap.steps} 步)`;
            statusCol = C.dark ? '#4ade80' : '#15803d';
          } else if (snap.reached) {
            statusTxt = `仍沿旧左侧绕路 (${snap.steps} 步)`;
            statusCol = C.dark ? '#fbbf24' : '#b45309';
          } else {
            statusTxt = '开墙后探索中…';
          }
          g.save();
          g.fillStyle = statusCol;
          g.font = font(9.5, 600);
          g.textAlign = 'center';
          g.textBaseline = 'bottom';
          g.fillText(statusTxt, rect.x + rect.w / 2, rect.y + rect.h - 1);
          g.restore();
        },
      };
    }

    return {
      nFrames: N_FRAMES,
      checkpoints: CHECKPOINTS,
      allCurves,
      cards,
      frameLabel: (fi) => {
        const t = CHECKPOINTS[fi];
        return `t = ${t} / ${TOTAL_STEPS}${t >= CHANGE_STEP ? ' (已开墙)' : ''}`;
      },
      curveSpec: {
        ymin: 0,
        ymax: Math.ceil((yMax * 1.12) / 10) * 10,
        xlabel: '环境交互步 t',
        ylabel: '累计奖励',
        vlines: [{ x: CHANGE_STEP, label: '开墙' }],
      },
    };
  }

  window.RLDemo.register('sim-compare-05', (ctx) => {
    window.RLSimCompare.mount(ctx, {
      subtitle: `6×9 捷径迷宫（α = ${ALPHA}，γ = ${GAMMA}，ε = ${EPS}，${N_SEEDS} 种子均值 ± 1 SD；t = ${CHANGE_STEP} 右端捷径开启）`,
      seed: 100,
      fps: 7,
      holdEnd: 14,
      aspect: 0.45,
      minHeight: 152,
      maxHeight: 218,
      leftRatio: 0.46,
      controls: [
        {
          type: 'slider',
          key: 'nPlan',
          label: '规划步数 n',
          min: 5,
          max: 45,
          step: 5,
          value: 25,
          format: (v) => `${Math.round(v)} 步`,
        },
        {
          type: 'slider',
          key: 'kappa',
          label: '探索系数 κ',
          min: 0.0,
          max: 0.0020,
          step: 0.0001,
          value: 0.0005,
          format: (v) => v.toFixed(4),
        },
      ],
      methods: [
        {
          id: 'qlearning',
          name: 'Q-learning · 无规划 (n = 0)',
          short: 'Q-learning',
          colorKey: 0,
          formula: 'Y_t = R_{t+1} + γ max_{a\'} Q(S_{t+1}, a\'),  δ_t = Y_t − Q(S_t, A_t)',
        },
        {
          id: 'dynaq',
          name: 'Dyna-Q · 随机采样规划',
          short: 'Dyna-Q',
          colorKey: 2,
          formula: '实步更新 + n 次均匀采样模型回溯 Y = r + γ max Q\'',
        },
        {
          id: 'prio_sweep',
          name: '优先扫描 · Prioritized Sweeping',
          short: '优先扫描',
          colorKey: 4,
          formula: '按残差 P = |δ| 优先队列向已知前驱反传（≤ n 步）',
        },
        {
          id: 'dynaq_plus',
          name: 'Dyna-Q+ · 时滞探索奖金',
          short: 'Dyna-Q+',
          colorKey: 1,
          formula: '规划奖励 r_{plan} = r + κ √τ(s,a),  τ = t − t_{s,a}',
        },
      ],
      simulate: (params, seed) => runAll(ctx, params, seed),
    });
  });
})();
