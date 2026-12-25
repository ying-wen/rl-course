/* 第 5 章：五状态随机游走（A–E）：MC 与 TD(0) 的偏差–方差与初值敏感性实验。
 * 对应 Sutton & Barto 例 6.2 与第 5 章 5.4–5.5 节：
 *   T_L(0) — A — B — C — D — E — T_R(+1)，均匀随机策略，中心 C 出发，
 *   真值 v_π = [1/6, 2/6, 3/6, 4/6, 5/6]。可调步长 α、初值 V_0、回合数 N，
 *   对照单次运行估计曲线、20 次独立运行平均 RMSE 以及最近回合的 TD 目标 vs MC 回报。 */
(() => {
  'use strict';

  const NAMES = ['A', 'B', 'C', 'D', 'E'];
  const TRUE_V = [1 / 6, 2 / 6, 3 / 6, 4 / 6, 5 / 6];
  const N_RUNS = 20;

  function sampleEpisode(rnd) {
    let s = 2; // 从中心 C 出发
    const traj = [];
    while (s >= 0 && s < 5) {
      const step = rnd() < 0.5 ? -1 : 1;
      const sNext = s + step;
      const r = sNext === 5 ? 1 : 0;
      traj.push({ s, step, sNext, r });
      s = sNext;
    }
    return traj;
  }

  function rmse(V) {
    let ss = 0;
    for (let i = 0; i < 5; i++) ss += (V[i] - TRUE_V[i]) ** 2;
    return Math.sqrt(ss / 5);
  }

  function runSingle(alpha, v0, nEp, rnd) {
    const vTD = Array(5).fill(v0);
    const vMC = Array(5).fill(v0);
    const errTD = [], errMC = [];
    let lastEp = null, lastSnapshotTD = null;
    for (let ep = 0; ep < nEp; ep++) {
      const traj = sampleEpisode(rnd);
      lastEp = traj;
      lastSnapshotTD = vTD.slice();
      // TD(0) 在线一步更新
      for (const tr of traj) {
        const nextVal = tr.sNext >= 0 && tr.sNext < 5 ? vTD[tr.sNext] : 0;
        vTD[tr.s] += alpha * (tr.r + nextVal - vTD[tr.s]);
      }
      // 每次访问 / 首访 MC（此处终局奖励仅在末尾，整条轨迹每步回报 G_t 相等）
      const G = traj[traj.length - 1].r;
      const seen = new Set();
      for (const tr of traj) {
        if (seen.has(tr.s)) continue;
        seen.add(tr.s);
        vMC[tr.s] += alpha * (G - vMC[tr.s]);
      }
      errTD.push(rmse(vTD));
      errMC.push(rmse(vMC));
    }
    return { vTD, vMC, errTD, errMC, lastEp, lastSnapshotTD };
  }

  function runAveraged(alpha, v0, nEp, seedBase) {
    const avgTD = Array(nEp).fill(0);
    const avgMC = Array(nEp).fill(0);
    let firstRun = null;
    for (let r = 0; r < N_RUNS; r++) {
      const res = runSingle(alpha, v0, nEp, RLDemo.rng(seedBase + r * 97));
      if (r === 0) firstRun = res;
      for (let i = 0; i < nEp; i++) {
        avgTD[i] += res.errTD[i] / N_RUNS;
        avgMC[i] += res.errMC[i] / N_RUNS;
      }
    }
    return { firstRun, avgTD, avgMC };
  }

  const num = (x, d = 3) => (Number.isFinite(x) ? x.toFixed(d).replace('-', '−') : '—');

  RLDemo.register('ch05-mc-td-bias-var', (ctx) => {
    const { el } = ctx;
    let alpha = 0.10, v0 = 0.50, nEp = 50, seedBase = 101;
    let data = null;

    const aSl = ctx.slider({ label: '步长 α', min: 0.01, max: 0.40, step: 0.01, value: alpha, format: (x) => x.toFixed(2), oninput: (x) => { alpha = x; recompute(); } });
    const vSl = ctx.slider({ label: '初值 V₀', min: 0.0, max: 1.0, step: 0.05, value: v0, format: (x) => x.toFixed(2), oninput: (x) => { v0 = x; recompute(); } });
    const nSl = ctx.slider({ label: '回合数 N', min: 5, max: 150, step: 5, value: nEp, format: (x) => String(Math.round(x)), oninput: (x) => { nEp = Math.round(x); recompute(); } });

    const plusBtn = ctx.button('+1 回合（看目标差异）', () => {
      nEp = Math.min(150, nEp + 1);
      nSl.value = nEp;
      recompute();
    }, true);
    const resampleBtn = ctx.button('换随机种子', () => { seedBase += 13; recompute(); });
    const resetBtn = ctx.button('恢复默认', () => {
      alpha = 0.10; v0 = 0.50; nEp = 50; seedBase = 101;
      aSl.value = alpha; vSl.value = v0; nSl.value = nEp;
      recompute();
    });

    const leftBox = el('div'), rightBox = el('div');
    const read = ctx.readout();
    const stepsBox = ctx.steps('最近一条回合轨迹：TD(0) 单步目标 vs MC 完整回报');

    ctx.stage.append(
      ctx.row(aSl.node, vSl.node, nSl.node),
      ctx.row(plusBtn, resampleBtn, resetBtn),
      el('div', { class: 'demo-grid2' }, leftBox, rightBox),
      read,
      stepsBox.node,
    );

    ctx.canvas({
      parent: leftBox, aspect: 0.78, maxHeight: 280, minHeight: 220, label: '五个状态的价值估计与真值对比',
      draw(g, w, h) {
        const C = ctx.colors();
        const fr = data.firstRun;
        const P = ctx.plot(g, w, h, {
          series: [
            { data: TRUE_V.map((v, i) => [i, v]), color: C.ink, dash: [5, 4], width: 1.6 },
            { data: fr.vMC.map((v, i) => [i, v]), color: C.series[1], width: 2.1 },
            { data: fr.vTD.map((v, i) => [i, v]), color: C.accent, width: 2.2 },
          ],
          xmin: 0, xmax: 4, ymin: 0, ymax: 1,
          xlabel: '状态（A=0 … E=4）', ylabel: '估计价值 V(s)',
          xticks: 4, yticks: 4,
          hlines: [{ y: v0, color: C.muted, label: `初值 V₀=${v0.toFixed(2)}` }],
          pad: { l: 44, b: 32 },
        });
        for (let i = 0; i < 5; i++) {
          g.fillStyle = C.series[1]; g.beginPath(); g.arc(P.X(i), P.Y(fr.vMC[i]), 3.8, 0, Math.PI * 2); g.fill();
          g.fillStyle = C.accent; g.beginPath(); g.arc(P.X(i), P.Y(fr.vTD[i]), 4.0, 0, Math.PI * 2); g.fill();
          g.fillStyle = C.ink; g.font = ctx.font(11, 700); g.textAlign = 'center'; g.textBaseline = 'top';
          g.fillText(NAMES[i], P.X(i), P.Y(0) + 18);
        }
      },
    });
    leftBox.append(ctx.legend([
      ['var(--ink)', '真值 vπ（1/6 … 5/6）'],
      ['var(--accent)', 'TD(0) 单次运行'],
      ['var(--d2)', '首访 MC 单次运行'],
    ]));

    ctx.canvas({
      parent: rightBox, aspect: 0.78, maxHeight: 280, minHeight: 220, label: '20 次运行平均 RMSE 学习曲线',
      draw(g, w, h) {
        const C = ctx.colors();
        const ymax = Math.max(0.25, ...data.avgMC, ...data.avgTD) * 1.08;
        ctx.plot(g, w, h, {
          series: [
            { data: data.avgMC.map((v, i) => [i + 1, v]), color: C.series[1], width: 2.1 },
            { data: data.avgTD.map((v, i) => [i + 1, v]), color: C.accent, width: 2.2 },
          ],
          xmin: 1, xmax: Math.max(10, nEp), ymin: 0, ymax,
          xlabel: '回合数', ylabel: '平均 RMSE',
          xticks: 4, yticks: 4, pad: { l: 46, b: 32 },
        });
      },
    });
    rightBox.append(ctx.legend([
      ['var(--accent)', `TD(0)（${N_RUNS} 次运行平均 RMSE）`],
      ['var(--d2)', `首访 MC（${N_RUNS} 次运行平均 RMSE）`],
    ]));

    function recompute() {
      data = runAveraged(alpha, v0, nEp, seedBase);
      const tdLast = data.avgTD[data.avgTD.length - 1];
      const mcLast = data.avgMC[data.avgMC.length - 1];
      const win = tdLast < mcLast ? 'TD(0) 均方根误差更低' : 'MC 均方根误差更低';
      read.innerHTML =
        `第 <b>${nEp}</b> 回合（${N_RUNS} 次运行平均）：TD(0) RMSE = <b>${num(tdLast, 4)}</b>　` +
        `MC RMSE = <b>${num(mcLast, 4)}</b>　→ <b>${win}</b>` +
        `<br><span class="demo-note">将初值 V₀ 拖到极端值（0.00 或 1.00）并观察前 15 回合，能直接看到 TD(0) 的自举初值偏差与 MC 的高方差权衡。</span>`;

      const ep = data.firstRun.lastEp || [];
      const snap = data.firstRun.lastSnapshotTD || Array(5).fill(v0);
      const pathStr = ep.map((tr) => NAMES[tr.s]).join(' → ') + ' → ' + (ep.length && ep[ep.length - 1].sNext === 5 ? 'T_R (+1)' : 'T_L (0)');
      const G = ep.length ? ep[ep.length - 1].r : 0;
      const firstStep = ep[0];
      const nextVal = firstStep && firstStep.sNext >= 0 && firstStep.sNext < 5 ? snap[firstStep.sNext] : 0;
      const tdTarget = firstStep ? firstStep.r + nextVal : 0;

      stepsBox.set([
        [`第 ${nEp} 回合抽样轨迹（共 ${ep.length} 步）`, pathStr],
        ['首步起点 C 处的 TD(0) 单步自举目标（立刻可算）', { html: ctx.m(`R_1 + V(S_1) = ${firstStep ? firstStep.r : 0} + ${num(nextVal, 3)} = `) + `<b>${num(tdTarget, 3)}</b>` }],
        ['同一状态 C 处的 MC 完整回报目标（须等回合终止）', { html: ctx.m(`G_0 = `) + `<b>${G}.000</b>（方差大但无初值偏差）` }],
        ['增量更新公式对比', `TD: V(C) ← V(C) + α[${num(tdTarget, 3)} − V(C)]　|　MC: V(C) ← V(C) + α[${G} − V(C)]`],
      ], '单步 TD 目标 vs 完整 MC 回报');
      ctx.redraw();
    }

    recompute();
  });
})();
