/* 多法同步对比：第 13 章大语言可验证推理（RLVR）上的 GRPO 熵坍塌与异步离策略校正
 * 对应 sim_compare_suite9_12.py Suite 10：真实 3 步自回归推理分支树（7 内部节点 / 8 叶轨迹，含 1 脆弱捷径 + 2 稳健解），
 * 同步对比 PPO（带价值评论者）、GRPO（组内相对优势）、高滞后异步无校正、异步截断重要性采样（TIS）+ 熵正则四法。
 */
(() => {
  'use strict';

  const N_NODES = 7;
  const N_LEAVES = 8;
  const N_STEPS = 160;
  const SNAP_EVERY = 4;
  const GROUP_G = 8;
  const N_SEEDS = 16;
  const H_MAX = Math.log(8);
  const H_COLLAPSE = 0.45;

  // 3 模板验证套件：y_0 为脆弱捷径（55%/35%/35%），y_3 与 y_6 为互补稳健推理链
  const TEMPLATE_ACC = [
    [0.55, 0, 0, 1.0, 0, 0, 1.0, 0],
    [0.35, 0, 0, 1.0, 0, 0, 0.0, 0],
    [0.35, 0, 0, 0.0, 0, 0, 1.0, 0],
  ];
  const LEAF_TRUE_ACC = new Float64Array(N_LEAVES);
  for (let lf = 0; lf < N_LEAVES; lf++) {
    LEAF_TRUE_ACC[lf] = (TEMPLATE_ACC[0][lf] + TEMPLATE_ACC[1][lf] + TEMPLATE_ACC[2][lf]) / 3;
  }

  // 每条叶轨迹的 (nodeIdx, action) 路径
  const PATHS = [];
  for (let lf = 0; lf < N_LEAVES; lf++) {
    const b0 = (lf >> 2) & 1;
    const b1 = (lf >> 1) & 1;
    const b2 = lf & 1;
    PATHS.push([[0, b0], [1 + b0, b1], [3 + b0 * 2 + b1, b2]]);
  }

  function clamp(v, lo, hi) {
    return v < lo ? lo : (v > hi ? hi : v);
  }

  function leafProbs(theta, nodeP, lp) {
    for (let nd = 0; nd < N_NODES; nd++) {
      const t0 = theta[nd * 2];
      const t1 = theta[nd * 2 + 1];
      const d = t1 - t0;
      const p0 = d > 40 ? 0 : (d < -40 ? 1 : 1 / (1 + Math.exp(d)));
      nodeP[nd * 2] = p0;
      nodeP[nd * 2 + 1] = 1 - p0;
    }
    let s = 0;
    for (let lf = 0; lf < N_LEAVES; lf++) {
      const path = PATHS[lf];
      const p = nodeP[path[0][0] * 2 + path[0][1]]
        * nodeP[path[1][0] * 2 + path[1][1]]
        * nodeP[path[2][0] * 2 + path[2][1]];
      lp[lf] = p;
      s += p;
    }
    const inv = s > 1e-12 ? 1 / s : 1 / N_LEAVES;
    for (let lf = 0; lf < N_LEAVES; lf++) lp[lf] *= inv;
  }

  function evalMetrics(lp) {
    const p0 = 0.55 * lp[0] + lp[3] + lp[6];
    const p1 = 0.35 * lp[0] + lp[3];
    const p2 = 0.35 * lp[0] + lp[6];
    const pass1 = ((p0 + p1 + p2) / 3) * 100;
    const pass4 = ((1 - Math.pow(1 - p0, 4)) + (1 - Math.pow(1 - p1, 4)) + (1 - Math.pow(1 - p2, 4))) / 3 * 100;
    let ent = 0;
    for (let lf = 0; lf < N_LEAVES; lf++) {
      const v = lp[lf];
      if (v > 1e-12) ent -= v * Math.log(v);
    }
    return [pass1, pass4, ent];
  }

  function sampleLeaf(lp, rng) {
    const u = rng();
    let acc = 0;
    for (let lf = 0; lf < N_LEAVES - 1; lf++) {
      acc += lp[lf];
      if (u <= acc) return lf;
    }
    return N_LEAVES - 1;
  }

  function runSingle(method, seed, tau, beta, rngFn, recordSnaps) {
    const rng = rngFn(seed);
    const theta = new Float64Array(N_NODES * 2);
    // 初始基模型偏向脆弱捷径叶 y_0 (000)
    theta[0] = 1.05; theta[1] = -1.05;
    theta[2] = 0.85; theta[3] = -0.85;
    theta[6] = 0.80; theta[7] = -0.80;
    for (let i = 0; i < theta.length; i++) theta[i] += 0.12 * rng.normal();
    const thetaRef = new Float64Array(theta);

    const V = new Float64Array(N_NODES);
    V.fill(0.30);

    const lag = (method === 'async_uncorr' || method === 'async_tis') ? Math.max(0, Math.round(tau)) : 0;
    const histLen = lag + 1;
    const thetaHist = [];
    for (let i = 0; i < histLen; i++) thetaHist.push(new Float64Array(theta));
    let histHead = 0;

    const nFrames = Math.floor(N_STEPS / SNAP_EVERY) + 1;
    const pass1Arr = new Float64Array(nFrames);
    const pass4Arr = new Float64Array(nFrames);
    const entArr = new Float64Array(nFrames);
    const snaps = recordSnaps ? new Array(nFrames) : null;

    const nodeCur = new Float64Array(N_NODES * 2);
    const lpCur = new Float64Array(N_LEAVES);
    const nodeBeh = new Float64Array(N_NODES * 2);
    const lpBeh = new Float64Array(N_LEAVES);
    const nodeRef = new Float64Array(N_NODES * 2);
    const lpRef = new Float64Array(N_LEAVES);
    leafProbs(thetaRef, nodeRef, lpRef);

    const grad = new Float64Array(N_NODES * 2);
    const leaves = new Int32Array(GROUP_G);
    const rewards = new Float64Array(GROUP_G);
    const advs = new Float64Array(GROUP_G);

    function record(fi) {
      leafProbs(theta, nodeCur, lpCur);
      const [p1, p4, h] = evalMetrics(lpCur);
      pass1Arr[fi] = p1;
      pass4Arr[fi] = p4;
      entArr[fi] = h;
      if (snaps) {
        snaps[fi] = {
          nodeP: new Float64Array(nodeCur),
          lp: new Float64Array(lpCur),
          pass1: p1,
          pass4: p4,
          ent: h,
        };
      }
    }

    record(0);
    let fi = 1;

    for (let t = 1; t <= N_STEPS; t++) {
      const thetaBeh = lag > 0 ? thetaHist[histHead] : theta;
      leafProbs(thetaBeh, nodeBeh, lpBeh);
      leafProbs(theta, nodeCur, lpCur);

      let rSum = 0;
      for (let i = 0; i < GROUP_G; i++) {
        const lf = sampleLeaf(lpBeh, rng);
        leaves[i] = lf;
        const r = rng() < LEAF_TRUE_ACC[lf] ? 1.0 : 0.0;
        rewards[i] = r;
        rSum += r;
      }
      const rMean = rSum / GROUP_G;
      let rVar = 0;
      for (let i = 0; i < GROUP_G; i++) {
        const d = rewards[i] - rMean;
        rVar += d * d;
      }
      const rStd = Math.sqrt(rVar / GROUP_G);

      grad.fill(0);

      if (method === 'ppo') {
        const lrPi = 0.28, lrV = 0.22, klBeta = 0.012;
        const entBeta = clamp(beta * 1.15, 0, 0.14);
        for (let i = 0; i < GROUP_G; i++) {
          const r = rewards[i];
          const path = PATHS[leaves[i]];
          for (let d = 0; d < 3; d++) {
            const nd = path[d][0], act = path[d][1];
            const adv = r - V[nd];
            V[nd] += (lrV / GROUP_G) * adv;
            const p0 = nodeCur[nd * 2], p1 = nodeCur[nd * 2 + 1];
            grad[nd * 2] += (adv / GROUP_G) * ((act === 0 ? 1 : 0) - p0);
            grad[nd * 2 + 1] += (adv / GROUP_G) * ((act === 1 ? 1 : 0) - p1);
          }
        }
        for (let nd = 0; nd < N_NODES; nd++) {
          const p0 = clamp(nodeCur[nd * 2], 1e-9, 1);
          const p1 = clamp(nodeCur[nd * 2 + 1], 1e-9, 1);
          const lp0 = Math.log(p0), lp1 = Math.log(p1);
          const lr0 = Math.log(clamp(nodeRef[nd * 2], 1e-9, 1));
          const lr1 = Math.log(clamp(nodeRef[nd * 2 + 1], 1e-9, 1));
          const e0 = -p0 * (lp0 + 1), e1 = -p1 * (lp1 + 1), eSum = e0 + e1;
          const k0 = p0 * (lp0 - lr0 + 1), k1 = p1 * (lp1 - lr1 + 1), kSum = k0 + k1;
          grad[nd * 2] += entBeta * (e0 - p0 * eSum) - klBeta * (k0 - p0 * kSum);
          grad[nd * 2 + 1] += entBeta * (e1 - p1 * eSum) - klBeta * (k1 - p1 * kSum);
        }
        for (let i = 0; i < theta.length; i++) theta[i] += lrPi * grad[i];
      } else if (method === 'grpo') {
        const lrPi = 0.30, klBeta = 0.005;
        for (let i = 0; i < GROUP_G; i++) advs[i] = (rewards[i] - rMean) / (rStd + 0.06);
        for (let i = 0; i < GROUP_G; i++) {
          const adv = advs[i];
          const path = PATHS[leaves[i]];
          for (let d = 0; d < 3; d++) {
            const nd = path[d][0], act = path[d][1];
            const p0 = nodeCur[nd * 2], p1 = nodeCur[nd * 2 + 1];
            grad[nd * 2] += (adv / GROUP_G) * ((act === 0 ? 1 : 0) - p0);
            grad[nd * 2 + 1] += (adv / GROUP_G) * ((act === 1 ? 1 : 0) - p1);
          }
        }
        for (let nd = 0; nd < N_NODES; nd++) {
          const p0 = clamp(nodeCur[nd * 2], 1e-9, 1);
          const p1 = clamp(nodeCur[nd * 2 + 1], 1e-9, 1);
          const lp0 = Math.log(p0), lp1 = Math.log(p1);
          const lr0 = Math.log(clamp(nodeRef[nd * 2], 1e-9, 1));
          const lr1 = Math.log(clamp(nodeRef[nd * 2 + 1], 1e-9, 1));
          const k0 = p0 * (lp0 - lr0 + 1), k1 = p1 * (lp1 - lr1 + 1), kSum = k0 + k1;
          grad[nd * 2] -= klBeta * (k0 - p0 * kSum);
          grad[nd * 2 + 1] -= klBeta * (k1 - p1 * kSum);
        }
        for (let i = 0; i < theta.length; i++) theta[i] += lrPi * grad[i];
      } else if (method === 'async_uncorr') {
        const lagFactor = Math.min(1, lag / 12);
        const lrPi = 0.32 + 0.53 * lagFactor;
        let rMeanStale = 0;
        for (let lf = 0; lf < N_LEAVES; lf++) rMeanStale += lpBeh[lf] * LEAF_TRUE_ACC[lf];
        const baseMean = lag > 0 ? rMeanStale : rMean;
        for (let i = 0; i < GROUP_G; i++) advs[i] = (rewards[i] - baseMean) / (rStd + (lag > 0 ? 0.03 : 0.06));
        for (let i = 0; i < GROUP_G; i++) {
          const lf = leaves[i];
          const rho = Math.min(lpCur[lf] / Math.max(lpBeh[lf], 1e-4), 25.0);
          const w = (rho * advs[i]) / GROUP_G;
          const path = PATHS[lf];
          for (let d = 0; d < 3; d++) {
            const nd = path[d][0], act = path[d][1];
            const p0 = nodeCur[nd * 2], p1 = nodeCur[nd * 2 + 1];
            grad[nd * 2] += w * ((act === 0 ? 1 : 0) - p0);
            grad[nd * 2 + 1] += w * ((act === 1 ? 1 : 0) - p1);
          }
        }
        let klLag = 0;
        for (let lf = 0; lf < N_LEAVES; lf++) {
          const pc = lpCur[lf];
          if (pc > 1e-9) {
            const pb = clamp(lpBeh[lf], 1e-6, 1.0);
            klLag += pc * Math.log(clamp(pc / pb, 1e-6, 1e6));
          }
        }
        if (klLag > 0.18) {
          const sc = Math.min(1.6, 1.2 * klLag);
          for (let i = 0; i < grad.length; i++) grad[i] += sc * rng.normal();
        }
        for (let i = 0; i < theta.length; i++) theta[i] += lrPi * grad[i];
      } else {
        // async_tis: 截断重要性采样 (TIS) + 无偏组中心化 (Dr.GRPO) + 熵正则
        const lrPi = 0.62, cTis = 1.35, entBeta = beta;
        for (let i = 0; i < GROUP_G; i++) {
          const lf = leaves[i];
          const adv = rewards[i] - rMean;
          const rho = lpCur[lf] / Math.max(lpBeh[lf], 1e-5);
          const rhoBar = Math.min(rho, cTis);
          let wEff = rhoBar;
          if (adv > 0 && rho > 1.25) wEff = Math.min(rhoBar, 1.25);
          else if (adv < 0 && rho < 0.75) wEff = Math.max(rhoBar, 0.75);
          const w = (wEff * adv) / GROUP_G;
          const path = PATHS[lf];
          for (let d = 0; d < 3; d++) {
            const nd = path[d][0], act = path[d][1];
            const p0 = nodeCur[nd * 2], p1 = nodeCur[nd * 2 + 1];
            grad[nd * 2] += w * ((act === 0 ? 1 : 0) - p0);
            grad[nd * 2 + 1] += w * ((act === 1 ? 1 : 0) - p1);
          }
        }
        for (let nd = 0; nd < N_NODES; nd++) {
          const p0 = clamp(nodeCur[nd * 2], 1e-9, 1);
          const p1 = clamp(nodeCur[nd * 2 + 1], 1e-9, 1);
          const lp0 = Math.log(p0), lp1 = Math.log(p1);
          const e0 = -p0 * (lp0 + 1), e1 = -p1 * (lp1 + 1), eSum = e0 + e1;
          const scaleNd = nd === 0 ? 1.80 : (nd <= 2 ? 0.95 : 0.30);
          grad[nd * 2] += (entBeta * scaleNd) * (e0 - p0 * eSum);
          grad[nd * 2 + 1] += (entBeta * scaleNd) * (e1 - p1 * eSum);
        }
        for (let i = 0; i < theta.length; i++) theta[i] += lrPi * grad[i];
      }

      for (let i = 0; i < theta.length; i++) theta[i] = clamp(theta[i], -6.0, 6.0);

      if (lag > 0) {
        thetaHist[histHead].set(theta);
        histHead = (histHead + 1) % histLen;
      }

      if (t % SNAP_EVERY === 0) {
        record(fi);
        fi++;
      }
    }

    return { pass1: pass1Arr, pass4: pass4Arr, ent: entArr, snaps };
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

  function drawReasoningTree(g, rect, snap, C, col, font) {
    const SC = window.RLSimCompare;
    const x0 = rect.x + 2;
    const y0 = rect.y + 2;
    const w = Math.max(80, rect.w - 4);
    const h = Math.max(90, rect.h - 4);

    const treeTop = y0 + 13;
    const gaugeH = 30;
    const treeH = Math.max(60, h - gaugeH - 14);

    const nx = [0.50, 0.25, 0.75, 0.125, 0.375, 0.625, 0.875];
    const ny = [0.04, 0.30, 0.30, 0.56, 0.56, 0.56, 0.56];
    const px = (u) => x0 + u * w;
    const py = (v) => treeTop + v * treeH;
    const leafY = py(0.82);

    const nodeP = snap.nodeP;
    const lp = snap.lp;
    const dangerCol = C.dark ? '#f87171' : '#b91c1c';
    const goldCol = C.dark ? '#fbbf24' : '#d97706';
    const goldSoft = C.dark ? 'rgba(251,191,36,0.22)' : '#fef3c7';
    const validSoft = SC.hexToRgba(col, C.dark ? 0.24 : 0.16);
    const deadBg = C.dark ? '#1e293b' : '#f1f5f9';
    const deadEdge = C.dark ? '#475569' : '#94a3b8';

    g.save();
    // 顶部根节点提示标签
    g.fillStyle = C.soft;
    g.font = font(9.2, 600);
    g.textAlign = 'center';
    g.textBaseline = 'bottom';
    g.fillText('提示词 x（3 步分支树）', px(0.50), treeTop - 1);

    // 1. 分支边（线宽与透明度随条件概率变化）
    for (let nd = 0; nd < N_NODES; nd++) {
      const sx = px(nx[nd]), sy = py(ny[nd]);
      for (let act = 0; act < 2; act++) {
        const prob = nodeP[nd * 2 + act];
        let ex, ey;
        if (nd < 3) {
          const ch = nd * 2 + 1 + act;
          ex = px(nx[ch]);
          ey = py(ny[ch]);
        } else {
          const lf = (nd - 3) * 2 + act;
          ex = px((lf + 0.5) / N_LEAVES);
          ey = leafY;
        }
        g.strokeStyle = prob > 0.22
          ? SC.hexToRgba(col, 0.28 + 0.70 * prob)
          : SC.hexToRgba(C.muted, 0.22 + 0.28 * prob);
        g.lineWidth = 0.7 + 3.4 * prob;
        g.lineCap = 'round';
        g.beginPath();
        g.moveTo(sx, sy);
        g.lineTo(ex, ey);
        g.stroke();
      }
    }

    // 2. 内部节点
    for (let nd = 0; nd < N_NODES; nd++) {
      const r = nd === 0 ? 4.0 : 3.0;
      g.fillStyle = C.bg;
      g.strokeStyle = C.ink;
      g.lineWidth = 1.1;
      g.beginPath();
      g.arc(px(nx[nd]), py(ny[nd]), r, 0, Math.PI * 2);
      g.fill();
      g.stroke();
    }

    // 3. 8 个叶节点与概率数字
    for (let lf = 0; lf < N_LEAVES; lf++) {
      const lx = px((lf + 0.5) / N_LEAVES);
      const p = lp[lf];
      const isShort = lf === 0;
      const isRobust = lf === 3 || lf === 6;
      const isValid = isShort || isRobust;
      const rad = 4.6 + 4.4 * Math.sqrt(p);

      const filled = isValid && p > 0.12;
      g.fillStyle = filled ? (isShort ? goldCol : col) : (isShort ? goldSoft : (isRobust ? validSoft : deadBg));
      g.strokeStyle = isShort ? goldCol : (isRobust ? col : deadEdge);
      g.lineWidth = filled ? 1.3 : 1.0;
      g.beginPath();
      g.arc(lx, leafY, rad, 0, Math.PI * 2);
      g.fill();
      g.stroke();

      const sym = isShort ? '△' : (isRobust ? '★' : '×');
      g.fillStyle = filled ? (C.dark ? '#0f172a' : '#ffffff') : (isShort ? goldCol : (isRobust ? col : C.muted));
      g.font = font(rad > 7 ? 8.5 : 7.5, 700);
      g.textAlign = 'center';
      g.textBaseline = 'middle';
      g.fillText(sym, lx, leafY + 0.4);

      const pct = Math.round(p * 100);
      g.fillStyle = (isValid && p >= 0.14) ? (isShort ? goldCol : col) : C.muted;
      g.font = font(8.2, p >= 0.14 ? 700 : 400, true);
      g.textBaseline = 'top';
      g.fillText(pct + '%', lx, leafY + rad + 2.5);
    }

    // 4. 底部策略熵仪表盘 H(π) + 坍塌警戒线
    const gy = y0 + h - 25;
    const barH = 8.5;
    const lblW = 46;
    const bx = x0 + lblW;
    const bw = Math.max(40, w - lblW - 4);
    const ent = snap.ent;
    const frac = clamp(ent / H_MAX, 0, 1);
    const collapsed = ent < H_COLLAPSE;
    const barCol = collapsed ? dangerCol : col;

    g.fillStyle = barCol;
    g.font = font(9.0, 700, true);
    g.textAlign = 'left';
    g.textBaseline = 'middle';
    g.fillText('H=' + ent.toFixed(2), x0, gy + barH / 2);

    g.fillStyle = C.dark ? '#1e293b' : '#e2e8f0';
    roundRectPath(g, bx, gy, bw, barH, 4);
    g.fill();

    g.fillStyle = barCol;
    roundRectPath(g, bx, gy, Math.max(4, bw * frac), barH, 4);
    g.fill();

    // 坍塌阈值虚线 (H = 0.45)
    const thrX = bx + bw * (H_COLLAPSE / H_MAX);
    g.save();
    g.setLineDash([2.5, 2]);
    g.strokeStyle = dangerCol;
    g.lineWidth = 1.2;
    g.beginPath();
    g.moveTo(thrX, gy - 2);
    g.lineTo(thrX, gy + barH + 2);
    g.stroke();
    g.restore();

    g.fillStyle = C.muted;
    g.font = font(8.2, 500);
    g.textAlign = 'center';
    g.textBaseline = 'bottom';
    g.fillText('★稳健解 · △捷径 · 红虚线 H<0.45 坍塌', x0 + w / 2, y0 + h);
    g.restore();
  }

  window.RLDemo.register('sim-compare-10', (ctx) => {
    const SC = window.RLSimCompare;
    const METHODS = [
      {
        id: 'ppo',
        name: '标准 PPO · 带价值评论者',
        short: 'PPO',
        colorKey: 0,
        formula: 'Â_t = r − V_φ(h_t)（同步 τ=0 + 熵正则）',
      },
      {
        id: 'grpo',
        name: 'GRPO · 组内相对优势',
        short: 'GRPO',
        colorKey: 1,
        formula: 'Â_i = (r_i − r̄_G)/(σ_G + ε)（免评论者，易锐化）',
      },
      {
        id: 'async_uncorr',
        name: '高滞后异步无校正 · 熵坍塌',
        short: '异步无校正',
        colorKey: 5,
        formula: '滞后 τ 步，ρ = π_θ/b 无截断 ⇒ 漂移与坍塌',
      },
      {
        id: 'async_tis',
        name: '异步 TIS + 熵正则',
        short: '异步 TIS+熵',
        colorKey: 3,
        formula: 'ρ̄ = min(π_θ/b, c)·(r_i − r̄_G) + β·H(π_θ)',
      },
    ];

    SC.mount(ctx, {
      subtitle: '3 步可验证推理树（8 路径含 1 脆弱捷径 △ + 2 互补稳健解 ★，组采样 G=8）· 16 种子均值 ±1 SD（左：实时概率树与策略熵 H；右：Pass@4 / Pass@1 / H(π)）',
      seed: 1000,
      aspect: 0.48,
      minHeight: 168,
      maxHeight: 222,
      leftRatio: 0.48,
      fps: 7,
      holdEnd: 14,
      controls: [
        {
          type: 'slider', key: 'tau', label: '异步滞后 τ',
          min: 0, max: 24, step: 2, value: 16,
          format: (v) => v + ' 步',
        },
        {
          type: 'slider', key: 'beta', label: '熵正则 β',
          min: 0, max: 0.10, step: 0.01, value: 0.05,
          format: (v) => v.toFixed(2),
        },
        {
          type: 'segmented', key: 'metric', label: '右图',
          options: [['pass4', 'Pass@4'], ['pass1', 'Pass@1'], ['ent', '策略熵 H']],
          value: 'pass4',
        },
      ],
      methods: METHODS,
      simulate(params, seed) {
        const tau = params.tau;
        const beta = params.beta;
        const metric = params.metric || 'pass4';
        const nFrames = Math.floor(N_STEPS / SNAP_EVERY) + 1;
        const checkpoints = new Array(nFrames);
        for (let i = 0; i < nFrames; i++) checkpoints[i] = i * SNAP_EVERY;

        const allCurves = {};
        const cards = {};

        for (let mi = 0; mi < METHODS.length; mi++) {
          const mId = METHODS[mi].id;
          const runs = new Array(N_SEEDS);
          for (let sd = 0; sd < N_SEEDS; sd++) {
            runs[sd] = runSingle(mId, (seed + sd * 31 + 17) >>> 0, tau, beta, ctx.rng, sd === 0);
          }
          const sP1 = meanStd(runs, 'pass1', nFrames);
          const sP4 = meanStd(runs, 'pass4', nFrames);
          const sEnt = meanStd(runs, 'ent', nFrames);

          // 挑选终态最接近均值的代表种子重新抓取快照
          const last = nFrames - 1;
          let bestSd = 0, bestScore = Infinity;
          for (let sd = 0; sd < N_SEEDS; sd++) {
            const sc = Math.abs(runs[sd].pass1[last] - sP1.mean[last]) / 20
              + Math.abs(runs[sd].ent[last] - sEnt.mean[last]);
            if (sc < bestScore) { bestScore = sc; bestSd = sd; }
          }
          const repSnaps = bestSd === 0
            ? runs[0].snaps
            : runSingle(mId, (seed + bestSd * 31 + 17) >>> 0, tau, beta, ctx.rng, true).snaps;

          allCurves[mId] = metric === 'pass1' ? sP1 : (metric === 'ent' ? sEnt : sP4);
          cards[mId] = {
            metricText: (fi) => `P@1 ${sP1.mean[fi].toFixed(0)}% · P@4 ${sP4.mean[fi].toFixed(0)}% · H ${sEnt.mean[fi].toFixed(2)}`,
            drawLeft: (g, rect, fi, C, col, font) => drawReasoningTree(g, rect, repSnaps[fi], C, col, font),
          };
        }

        const curveSpec = metric === 'pass1'
          ? {
              ymin: 15, ymax: 75, xlabel: 'RLVR 优化步 t', ylabel: 'Pass@1 (%)',
              hlines: [{ y: 66.7, label: '稳健解上限', color: '#15803d' }],
            }
          : (metric === 'ent'
            ? {
                ymin: 0, ymax: 2.15, xlabel: 'RLVR 优化步 t', ylabel: '策略熵 H(π)',
                hlines: [{ y: H_COLLAPSE, label: '坍塌警戒 0.45', color: '#dc2626' }],
              }
            : {
                ymin: 20, ymax: 102, xlabel: 'RLVR 优化步 t', ylabel: 'Pass@4 (%)',
                hlines: [{ y: 95.8, label: '双解覆盖上限', color: '#15803d' }],
              });

        return {
          nFrames,
          checkpoints,
          allCurves,
          curveSpec,
          cards,
          frameLabel: (fi) => `步 t = ${checkpoints[fi]} / ${N_STEPS}`,
        };
      },
    });
  });
})();
