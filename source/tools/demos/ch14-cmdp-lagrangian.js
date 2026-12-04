/* 第 14 章：约束 MDP（CMDP）与拉格朗日对偶上升 / 安全–性能前沿。
 * 对应 14.2 节“扣分与上限”与 14.10 节“安全是约束”：
 * 给定 4 个基础物理操作策略 π₀（保守慢抓）、π₁（稳健中速）、π₂（折中提速，落在上凹包内部！）、π₃（激进高速）：
 * - 拉格朗日函数 L(π, λ) = J_R(π) − λ (J_K(π) − k_max)，对偶函数 g(λ) = max_π L(π, λ)；
 * - 任意固定罚系数 λ 只会选上凹包顶点（π₀、π₁、π₃），永远不会选中内部纯策略 π₂；
 * - 在随机混合策略类下且满足 Slater 条件（k_max > min J_K = 0.05）时强对偶成立（零对偶间隙），
 *   而纯确定性策略存在正对偶间隙 Δ_gap = J_R^{mix}(k_max) − J_R^{det}(k_max)；
 * - 原始–对偶次梯度上升 λ_{t+1} = max(0, λ_t + η(J_K(π_t) − k_max)) 的瞬时纯策略在边界两侧切换，
 *   其时间平均混合策略收敛到安全最优前沿点。 */
(() => {
  'use strict';

  const POLICIES = [
    { id: 'π₀', name: '保守慢抓', cost: 0.05, rew: 2.0 },
    { id: 'π₁', name: '稳健中速', cost: 0.22, rew: 4.6 },
    { id: 'π₂', name: '折中提速', cost: 0.45, rew: 5.4 }, // 严格位于 π₁–π₃ 弦下方，展示纯策略对偶间隙！
    { id: 'π₃', name: '激进高速', cost: 0.72, rew: 7.6 },
  ];

  /* 上凹包顶点索引（π₀, π₁, π₃）：斜率依次为 (4.6−2.0)/(0.22−0.05)=15.294 与 (7.6−4.6)/(0.72−0.22)=6.000。 */
  const HULL = [0, 1, 3];

  /* 给定乘子 λ ≥ 0，求最大拉格朗日策略及对偶上界 g(λ)。 */
  function bestForLambda(lambda, kMax) {
    let bestIdx = 0, bestVal = -Infinity;
    for (let i = 0; i < POLICIES.length; i++) {
      const p = POLICIES[i];
      const val = p.rew - lambda * (p.cost - kMax);
      if (val > bestVal + 1e-12) { bestVal = val; bestIdx = i; }
    }
    return { idx: bestIdx, policy: POLICIES[bestIdx], dualVal: bestVal };
  }

  /* 计算给定代价上限 k_max 下的纯确定性最优、随机混合最优（强对偶）、最优乘子 λ* 与对偶间隙。 */
  function solveCMDP(kMax) {
    const feasibleDet = POLICIES.filter((p) => p.cost <= kMax + 1e-12);
    const detOpt = feasibleDet.length ? feasibleDet.reduce((a, b) => (b.rew > a.rew ? b : a)) : null;
    const minCost = POLICIES[0].cost;
    const slater = kMax > minCost + 1e-9;

    if (kMax < minCost - 1e-12) {
      return { feasible: false, slater: false, detOpt: null, mixOpt: null, lambdaStar: Infinity, gap: NaN };
    }
    /* 在上凹包分段线性前沿上插值求随机混合最优 */
    let mixRew = POLICIES[0].rew, mixCost = POLICIES[0].cost, lambdaStar = 0, mixDesc = '100% π₀';
    if (kMax >= POLICIES[3].cost - 1e-12) {
      mixRew = POLICIES[3].rew; mixCost = POLICIES[3].cost; lambdaStar = 0; mixDesc = '100% π₃';
    } else {
      for (let h = 0; h < HULL.length - 1; h++) {
        const a = POLICIES[HULL[h]], b = POLICIES[HULL[h + 1]];
        if (kMax >= a.cost - 1e-12 && kMax <= b.cost + 1e-12) {
          const wB = (kMax - a.cost) / (b.cost - a.cost);
          const wA = 1 - wB;
          mixRew = wA * a.rew + wB * b.rew;
          mixCost = kMax;
          lambdaStar = (b.rew - a.rew) / (b.cost - a.cost);
          mixDesc = wA > 0.995 ? `100% ${a.id}` : wB > 0.995 ? `100% ${b.id}` : `${Math.round(wA * 100)}% ${a.id} + ${Math.round(wB * 100)}% ${b.id}`;
          break;
        }
      }
    }
    const gap = detOpt ? Math.max(0, mixRew - detOpt.rew) : NaN;
    return {
      feasible: true, slater, detOpt,
      mixOpt: { cost: mixCost, rew: mixRew, desc: mixDesc },
      lambdaStar, gap,
    };
  }

  /* 执行一步原始–对偶次梯度上升（支持纯策略硬切换或平滑熵正则策略）。 */
  function dualStep(state, kMax, eta) {
    const br = bestForLambda(state.lambda, kMax);
    const nextLambda = Math.max(0, state.lambda + eta * (br.policy.cost - kMax));
    const n = state.n + 1;
    const avgCost = state.avgCost + (br.policy.cost - state.avgCost) / n;
    const avgRew = state.avgRew + (br.policy.rew - state.avgRew) / n;
    return {
      n,
      lambda: nextLambda,
      prevLambda: state.lambda,
      chosenIdx: br.idx,
      cost: br.policy.cost,
      rew: br.policy.rew,
      dualVal: br.dualVal,
      avgCost,
      avgRew,
    };
  }

  const model = { POLICIES, HULL, bestForLambda, solveCMDP, dualStep };
  if (typeof module === 'object' && module.exports) module.exports = model;
  if (typeof window === 'undefined' || !window.RLDemo) return;

  const num = (x, d = 2) => {
    if (!Number.isFinite(x)) return '∞';
    let s = (Math.abs(x) < 1e-12 ? 0 : x).toFixed(d);
    if (s.includes('.')) s = s.replace(/0+$/, '').replace(/\.$/, '');
    return s.replace(/^(-?)0\./, '$1.').replace('-', '−');
  };

  window.RLDemo.register('ch14-cmdp-lagrangian', (ctx) => {
    const { el } = ctx;
    let kMax = 0.48, initLambda = 2.0, eta = 4.0;
    let hist = [];

    function reset(lam = initLambda) {
      const br = bestForLambda(lam, kMax);
      hist = [{
        n: 0, lambda: lam, prevLambda: lam,
        chosenIdx: br.idx, cost: br.policy.cost, rew: br.policy.rew,
        dualVal: br.dualVal, avgCost: br.policy.cost, avgRew: br.policy.rew,
      }];
      update();
    }

    function stepMany(count) {
      for (let i = 0; i < count; i++) {
        const prev = hist[hist.length - 1];
        if (hist.length >= 120) break;
        hist.push(dualStep(prev, kMax, eta));
      }
      lamSl.value = Math.min(18, +hist[hist.length - 1].lambda.toFixed(2));
      update();
    }

    const kSl = ctx.slider({ label: '安全上限 kmax', min: 0.02, max: 0.80, step: 0.01, value: kMax, format: (v) => num(v, 2), oninput: (v) => { kMax = v; reset(hist[hist.length - 1].lambda); } });
    const lamSl = ctx.slider({ label: '乘子 λ', min: 0.0, max: 18.0, step: 0.2, value: initLambda, format: (v) => num(v, 1), oninput: (v) => { initLambda = v; reset(v); } });
    const etaSl = ctx.slider({ label: '对偶步长 η', min: 0.5, max: 10.0, step: 0.5, value: eta, format: (v) => num(v, 1), oninput: (v) => { eta = v; update(); } });

    const b1 = ctx.button('单步对偶上升', () => stepMany(1), true);
    const b25 = ctx.button('运行 25 步', () => stepMany(25));
    const bStar = ctx.button('跳至最优 λ*', () => {
      const sol = solveCMDP(kMax);
      if (Number.isFinite(sol.lambdaStar)) {
        initLambda = Math.min(18, sol.lambdaStar);
        lamSl.value = +initLambda.toFixed(1);
        reset(sol.lambdaStar);
      }
    });
    const b0 = ctx.button('重置', () => reset(2.0));

    const leftPane = el('div'), rightPane = el('div');
    const grid = el('div', { class: 'demo-grid2' }, leftPane, rightPane);
    const read = ctx.readout();
    const box = ctx.steps('原始–对偶计算过程');

    ctx.stage.append(
      ctx.row(kSl.node, lamSl.node, etaSl.node),
      ctx.row(b1, b25, bStar, b0),
      grid,
      ctx.legend([
        ['var(--d1)', '混合策略安全前沿（强对偶）'],
        ['var(--d2)', ['斜率 λ 支撑线 / 乘子 λ', el('sub', { text: 't' })]],
        ['var(--d4)', '时间平均混合策略 / 平均代价'],
        ['var(--d3)', ['代价上限 k', el('sub', { text: 'max' }), ' / 违约超界']],
      ]),
      read, box.node
    );

    /* 左画布：收益–代价前沿（可行半平面、上凹包、4 个纯策略、支撑超平面与平均混合点）。 */
    ctx.canvas({
      parent: leftPane, aspect: 0.78, maxHeight: 295, minHeight: 215,
      label: '收益与代价前沿图：展示可行域、上凹包、纯策略对偶间隙与斜率 λ 支撑线',
      draw(g, w, h) {
        const Cc = ctx.colors();
        const cur = hist[hist.length - 1];
        const sol = solveCMDP(kMax);
        const hullPts = HULL.map((i) => [POLICIES[i].cost, POLICIES[i].rew]);
        const ax = ctx.plot(g, w, h, {
          series: [{ data: hullPts, color: Cc.series[0], width: 2.2 }],
          xmin: 0, xmax: 0.85, ymin: 0, ymax: 9.0,
          xlabel: '期望代价 JK(π)', ylabel: '期望收益 JR(π)', xticks: 4, yticks: 5, pad: { l: 42, t: 22 },
        });
        /* 淡色可行半平面 J_K ≤ k_max */
        const xCap = ax.X(kMax);
        g.save();
        g.fillStyle = Cc.series[3]; g.globalAlpha = 0.08;
        g.fillRect(ax.P.l, ax.P.t, Math.max(0, xCap - ax.P.l), h - ax.P.b - ax.P.t);
        g.restore();
        /* 代价上限竖线 */
        g.strokeStyle = Cc.series[2]; g.lineWidth = 1.6; g.setLineDash([5, 3]);
        g.beginPath(); g.moveTo(xCap, ax.P.t); g.lineTo(xCap, h - ax.P.b); g.stroke();
        g.setLineDash([]);
        g.fillStyle = Cc.series[2]; g.font = ctx.font(10.5, 600); g.textAlign = kMax > 0.62 ? 'right' : 'left'; g.textBaseline = 'top';
        g.fillText(`上限 ${num(kMax, 2)}`, xCap + (kMax > 0.62 ? -4 : 4), ax.P.t + 2);

        /* 斜率为 cur.lambda 的拉格朗日支撑直线：J_R = g(λ) + λ (J_K − k_max) */
        const lam = cur.lambda, br = bestForLambda(lam, kMax);
        const yAt = (c) => br.policy.rew + lam * (c - br.policy.cost);
        g.save();
        g.beginPath(); g.rect(ax.P.l, ax.P.t, w - ax.P.l - ax.P.r, h - ax.P.t - ax.P.b); g.clip();
        g.strokeStyle = Cc.series[1]; g.lineWidth = 1.6; g.setLineDash([6, 4]);
        g.beginPath(); g.moveTo(ax.X(0), ax.Y(yAt(0))); g.lineTo(ax.X(0.85), ax.Y(yAt(0.85))); g.stroke();
        g.restore(); g.setLineDash([]);

        /* 若存在确定性对偶间隙，用红色双箭头标注 */
        if (sol.feasible && sol.detOpt && sol.gap > 0.05) {
          const gx = ax.X(sol.mixOpt.cost);
          g.strokeStyle = Cc.series[2]; g.lineWidth = 1.8;
          g.beginPath(); g.moveTo(gx, ax.Y(sol.detOpt.rew)); g.lineTo(gx, ax.Y(sol.mixOpt.rew)); g.stroke();
          g.fillStyle = Cc.series[2]; g.font = ctx.font(10, 600); g.textAlign = 'left'; g.textBaseline = 'middle';
          g.fillText(`间隙 ${num(sol.gap, 2)}`, gx + 4, (ax.Y(sol.detOpt.rew) + ax.Y(sol.mixOpt.rew)) / 2);
        }

        /* 4 个基础纯策略点 */
        POLICIES.forEach((p, i) => {
          const px = ax.X(p.cost), py = ax.Y(p.rew);
          const isBest = i === br.idx;
          const feas = p.cost <= kMax + 1e-12;
          g.beginPath(); g.arc(px, py, isBest ? 6 : 4.5, 0, 2 * Math.PI);
          g.fillStyle = i === 2 ? Cc.bg : (feas ? Cc.series[0] : Cc.muted);
          g.fill();
          g.strokeStyle = isBest ? Cc.series[1] : (i === 2 ? Cc.ink : Cc.bg);
          g.lineWidth = isBest ? 2.4 : 1.5; g.stroke();
          g.fillStyle = Cc.ink; g.font = ctx.font(10.5, isBest ? 700 : 500);
          g.textAlign = (i === 1 || i === 3) ? 'right' : 'left';
          g.textBaseline = i === 2 ? 'top' : 'bottom';
          const ox = (i === 1 || i === 3) ? -7 : 7, oy = i === 2 ? 6 : -6;
          g.fillText(`${p.id}(${num(p.cost, 2)},${num(p.rew, 1)})`, px + ox, py + oy);
        });

        /* 混合最优星标 & 时间平均混合点 */
        if (sol.feasible) {
          const mx = ax.X(sol.mixOpt.cost), my = ax.Y(sol.mixOpt.rew);
          g.strokeStyle = Cc.series[0]; g.lineWidth = 2;
          g.beginPath(); g.arc(mx, my, 6.5, 0, 2 * Math.PI); g.stroke();
        }
        if (hist.length > 1) {
          const tx = ax.X(cur.avgCost), ty = ax.Y(cur.avgRew);
          g.fillStyle = Cc.series[3]; g.beginPath(); g.arc(tx, ty, 5, 0, 2 * Math.PI); g.fill();
          g.strokeStyle = Cc.bg; g.lineWidth = 1.5; g.stroke();
        }
        g.fillStyle = Cc.soft; g.font = ctx.font(11.5, 600); g.textAlign = 'left'; g.textBaseline = 'top';
        g.fillText('安全–性能前沿（π₂ 落入凹包内）', ax.P.l + 4, 3);
      },
    });

    /* 右画布：对偶上升轨迹（乘子 λ_t 演化 + 运行平均代价逼近 k_max）。 */
    ctx.canvas({
      parent: rightPane, aspect: 0.78, maxHeight: 295, minHeight: 215,
      label: '对偶上升迭代轨迹：展示乘子 λ_t 与时间平均代价向安全上限 k_max 收敛',
      draw(g, w, h) {
        const Cc = ctx.colors();
        const sol = solveCMDP(kMax);
        const maxN = Math.max(25, hist.length - 1);
        /* 上半画 λ_t，下半画 J_K 平均与上限 */
        const mid = Math.round(h * 0.50);
        const lamMax = Math.max(12, ...hist.map((x) => x.lambda), Number.isFinite(sol.lambdaStar) ? sol.lambdaStar * 1.25 : 16);
        const h1 = Number.isFinite(sol.lambdaStar) ? [{ y: sol.lambdaStar, color: Cc.series[0], label: `λ*=${num(sol.lambdaStar, 1)}` }] : [];
        ctx.plot(g, w, mid, {
          series: [{ data: hist.map((x) => [x.n, x.lambda]), color: Cc.series[1], width: 2.1 }],
          xmin: 0, xmax: maxN, ymin: 0, ymax: lamMax,
          ylabel: '乘子 λ', yticks: 3, xticks: 4, hlines: h1, pad: { l: 42, t: 18, b: 18 },
        });
        g.save();
        g.translate(0, mid);
        ctx.plot(g, w, h - mid, {
          series: [
            { data: hist.map((x) => [x.n, x.cost]), color: Cc.muted, width: 1.2, dash: [3, 3] },
            { data: hist.map((x) => [x.n, x.avgCost]), color: Cc.series[3], width: 2.2 },
          ],
          xmin: 0, xmax: maxN, ymin: 0, ymax: 0.85,
          xlabel: '对偶步数 t', ylabel: '代价 JK', yticks: 3, xticks: 4,
          hlines: [{ y: kMax, color: Cc.series[2], label: `上限 ${num(kMax, 2)}` }],
          pad: { l: 42, t: 12, b: 28 },
        });
        g.restore();
        g.fillStyle = Cc.soft; g.font = ctx.font(11.5, 600); g.textAlign = 'left'; g.textBaseline = 'top';
        g.fillText('原始–对偶迭代：乘子振荡，平均混合策略收敛', 46, 2);
      },
    });

    function update() {
      const cur = hist[hist.length - 1];
      const sol = solveCMDP(kMax);
      const br = bestForLambda(cur.lambda, kMax);
      if (!sol.feasible) {
        read.innerHTML = `<span style="color:var(--warn)">无可行策略：安全上限 k<sub>max</sub> = ${num(kMax, 2)} &lt; 最小可达代价 0.05（Slater 条件不成立，λ → ∞）</span>`;
      } else {
        read.innerHTML = `第 <b>${cur.n}</b> 步　λ = <b>${num(cur.lambda, 2)}</b> → 最优响应 <b>${br.policy.id}（${br.policy.name}）</b>　` +
          `混合最优 <b>${num(sol.mixOpt.rew, 2)}</b>（${sol.mixOpt.desc}）vs 纯策略最优 <b>${num(sol.detOpt.rew, 2)}</b>（${sol.detOpt.id}）` +
          (sol.gap > 0.01 ? `　<span style="color:var(--warn)">纯策略对偶间隙 Δ = <b>${num(sol.gap, 2)}</b></span>` : '　无纯策略间隙');
      }
      const lines = [
        ['拉格朗日目标（当前 λ）', `L(${br.policy.id}, λ) = ${num(br.policy.rew, 1)} − ${num(cur.lambda, 2)}×(${num(br.policy.cost, 2)} − ${num(kMax, 2)}) = ${num(br.dualVal, 2)}`],
        ['下步对偶上升更新', `λ_{t+1} = max(0, λ_t + η(J_K − k_{max})) = max(0, ${num(cur.lambda, 2)} + ${num(eta, 1)}×(${num(br.policy.cost - kMax, 2)})) = ${num(Math.max(0, cur.lambda + eta * (br.policy.cost - kMax)), 2)}`],
      ];
      if (sol.feasible) {
        lines.push(['Slater 条件与强对偶（随机混合策略）', `${sol.slater ? '存在严格安全策略 π₀ (0.05 < k_{max})，强对偶成立：' : '边界可行：'}J_R* = ${num(sol.mixOpt.rew, 2)}，λ* = ${num(sol.lambdaStar, 2)}`]);
        lines.push(['时间平均混合策略（绿点）', `已运行 ${cur.n} 步：平均代价 ${num(cur.avgCost, 3)}（上限 ${num(kMax, 2)}），平均收益 ${num(cur.avgRew, 2)}`]);
      } else {
        lines.push(['不可行诊断', 'k_{max} < 0.05 低于最保守策略代价，乘子单调发散提示约束本身无法满足']);
      }
      box.set(lines, `CMDP 原始–对偶步骤（t = ${cur.n}）`);
      ctx.redraw();
    }

    reset(initLambda);
  });
})();
