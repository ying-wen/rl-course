/* 第 15 章：非平稳环境下的持续跟踪 vs 分回合衰减步长 1/t 冻结。
 * 对应第 15 章 15.1–15.3 节：在规律突变（Regime Shift）或平滑漂移（Smooth Drift）的
 * 300 步持续流上，用共享外生噪声流（CRN）同场比较：
 *   1) 衰减步长 1/t（分回合平稳假设 → 后期权重冻结失效）；
 *   2) 常数步长 α（指数遗忘旧经验 → 持续跟踪）；
 *   3) 漂移检测重置基线（突变后重置计数 → 快速重学，但平滑漂移下可能频繁误触发）。 */
(() => {
  'use strict';

  const T = 300;

  function trueSignal(t, regime) {
    if (regime === 'shift') {
      if (t < 100) return 0.80;
      if (t < 200) return -0.70;
      return 0.65;
    }
    return 0.85 * Math.sin((2 * Math.PI * t) / 140);
  }

  function simulate(regime, alpha, sigma, seed) {
    const rnd = RLDemo.rng(seed);
    const truth = [], obs = [];
    const qInv = [], qConst = [], qReset = [];
    const errInv = [], errConst = [], errReset = [];
    const cumInv = [], cumConst = [], cumReset = [];

    let qi = 0, qc = 0, qr = 0, nReset = 0, resetCount = 0;
    let phSum = 0;
    let cI = 0, cC = 0, cR = 0;

    for (let t = 0; t < T; t++) {
      const qStar = trueSignal(t, regime);
      const r = qStar + sigma * rnd.normal();
      truth.push(qStar);
      obs.push(r);

      // 决策回报：根据当前估计符号决定是否押注（sign(Q) * qStar，直观映射全生命期累积收益）
      cI += (qi >= 0 ? 1 : -1) * qStar;
      cC += (qc >= 0 ? 1 : -1) * qStar;
      cR += (qr >= 0 ? 1 : -1) * qStar;
      cumInv.push(cI);
      cumConst.push(cC);
      cumReset.push(cR);

      // 1) 1/t 衰减步长
      const aInv = 1 / (t + 1);
      qi += aInv * (r - qi);

      // 2) 常数步长 α
      qc += alpha * (r - qc);

      // 3) 简单累积残差检测重置（近似 Page–Hinkley 突变检测）
      const resid = Math.abs(r - qr) - (sigma * 1.15 + 0.22);
      phSum = Math.max(0, phSum + resid);
      if (phSum > 2.6 && nReset > 12) {
        nReset = 0;
        phSum = 0;
        resetCount += 1;
      }
      nReset += 1;
      qr += (1 / nReset) * (r - qr);

      qInv.push(qi);
      qConst.push(qc);
      qReset.push(qr);
      errInv.push(Math.abs(qi - qStar));
      errConst.push(Math.abs(qc - qStar));
      errReset.push(Math.abs(qr - qStar));
    }

    const lateRmse = (arr) => {
      let s = 0, cnt = 0;
      for (let t = 100; t < T; t++) { s += arr[t] * arr[t]; cnt++; }
      return Math.sqrt(s / cnt);
    };

    return {
      truth, qInv, qConst, qReset, errInv, errConst, errReset,
      cumInv, cumConst, cumReset, resetCount,
      rmseInv: lateRmse(errInv), rmseConst: lateRmse(errConst), rmseReset: lateRmse(errReset),
    };
  }

  const num = (x, d = 3) => (Number.isFinite(x) ? x.toFixed(d).replace('-', '−') : '—');

  RLDemo.register('ch15-nonstationarity-reset', (ctx) => {
    const { el } = ctx;
    let regime = 'shift', alpha = 0.15, sigma = 0.25, seed = 42;
    let res = null;

    const regSeg = ctx.segmented(
      [['shift', '规律突变（t = 100, 200 跳变）'], ['drift', '平滑漂移（连续慢漂）']],
      regime,
      (v) => { regime = v; recompute(); },
      '非平稳类型',
    );
    const aSl = ctx.slider({ label: '常数步长 α', min: 0.02, max: 0.50, step: 0.02, value: alpha, format: (x) => x.toFixed(2), oninput: (x) => { alpha = x; recompute(); } });
    const sSl = ctx.slider({ label: '观测噪声 σ', min: 0.0, max: 0.80, step: 0.05, value: sigma, format: (x) => x.toFixed(2), oninput: (x) => { sigma = x; recompute(); } });
    const seedBtn = ctx.button('换随机流', () => { seed += 7; recompute(); });
    const resetBtn = ctx.button('恢复默认', () => {
      regime = 'shift'; alpha = 0.15; sigma = 0.25; seed = 42;
      regSeg.set(regime); aSl.value = alpha; sSl.value = sigma;
      recompute();
    });

    const leftBox = el('div'), rightBox = el('div');
    const read = ctx.readout();
    const stepsBox = ctx.steps('步长记忆窗口与全生命期绩效对照');

    ctx.stage.append(
      ctx.row(regSeg.node),
      ctx.row(aSl.node, sSl.node, seedBtn, resetBtn),
      el('div', { class: 'demo-grid2' }, leftBox, rightBox),
      read,
      stepsBox.node,
    );

    ctx.canvas({
      parent: leftBox, aspect: 0.72, maxHeight: 280, minHeight: 220, label: '真值轨迹与三种步长跟踪曲线',
      draw(g, w, h) {
        const C = ctx.colors();
        ctx.plot(g, w, h, {
          series: [
            { data: res.truth, color: C.ink, dash: [5, 4], width: 1.6 },
            { data: res.qInv, color: C.series[2], width: 1.9 },
            { data: res.qReset, color: C.series[1], width: 1.8 },
            { data: res.qConst, color: C.accent, width: 2.1 },
          ],
          xmin: 1, xmax: T, ymin: -1.25, ymax: 1.25,
          xlabel: '持续交互步数 t', ylabel: '估计值 Qₜ',
          xticks: 3, yticks: 4, pad: { l: 44, b: 32 },
        });
      },
    });
    leftBox.append(ctx.legend([
      ['var(--ink)', '真值 q*(t)'],
      ['var(--accent)', '常数步长 α（持续跟踪）'],
      ['var(--d2)', '检测重置基线'],
      ['var(--d3)', '衰减步长 1/t（冻结失灵）'],
    ]));

    ctx.canvas({
      parent: rightBox, aspect: 0.72, maxHeight: 280, minHeight: 220, label: '全生命期累积收益对比',
      draw(g, w, h) {
        const C = ctx.colors();
        const all = [...res.cumInv, ...res.cumConst, ...res.cumReset];
        const ymin = Math.min(-10, ...all) * 1.05;
        const ymax = Math.max(20, ...all) * 1.08;
        ctx.plot(g, w, h, {
          series: [
            { data: res.cumInv, color: C.series[2], width: 1.9 },
            { data: res.cumReset, color: C.series[1], width: 1.9 },
            { data: res.cumConst, color: C.accent, width: 2.2 },
          ],
          xmin: 1, xmax: T, ymin, ymax,
          xlabel: '持续交互步数 t', ylabel: '累积生命期收益',
          xticks: 3, yticks: 4, hlines: [{ y: 0, color: C.muted }], pad: { l: 48, b: 32 },
        });
      },
    });
    rightBox.append(ctx.legend([
      ['var(--accent)', '常数步长 α 累积收益'],
      ['var(--d2)', '检测重置累积收益'],
      ['var(--d3)', '衰减步长 1/t 累积收益'],
    ]));

    function recompute() {
      res = simulate(regime, alpha, sigma, seed);
      const lastC = res.cumConst[T - 1], lastR = res.cumReset[T - 1], lastI = res.cumInv[T - 1];
      read.innerHTML =
        `后期跟踪 RMSE（t > 100）：常数步长 α = <b>${num(res.rmseConst, 3)}</b>　` +
        `检测重置 = <b>${num(res.rmseReset, 3)}</b>（触发 ${res.resetCount} 次）　` +
        `衰减 1/t = <b style="color:var(--d3)">${num(res.rmseInv, 3)}</b>` +
        `<br>全生命期累积收益（300 步配对同噪声流）：常数 α = <b>${num(lastC, 1)}</b>　` +
        `重置 = <b>${num(lastR, 1)}</b>　1/t = <b style="color:var(--d3)">${num(lastI, 1)}</b>。`;

      stepsBox.set([
        ['衰减步长 $1/t$ 为何在持续流中冻结', `到第 200 步时新样本权重仅剩 1/200 = 0.005，旧历史占 99.5%，环境跳变后几乎不再响应。`],
        ['常数步长 $α$ 的有效遗忘窗口', `当前 α = ${alpha.toFixed(2)}，历史权重按 (1−α)^k 指数衰减，有效记忆窗口约 1/α ≈ ${(1 / alpha).toFixed(1)} 步。`],
        ['方差–滞后权衡', `增大 α 可缩短滞后但放大噪声 σ = ${sigma.toFixed(2)}；减小 α 抗噪更稳但跟踪变慢，需按非平稳速率权衡（第 23 章 IDBD 在线自适应）。`],
        ['突变重置的适用边界', regime === 'shift'
          ? `突变环境下，检测重置触发 ${res.resetCount} 次，跳变后清空旧计数快速恢复。`
          : `连续慢漂环境下，没有清晰重置边界，常数步长连续跟踪往往比离散重置更平稳。`],
      ], '持续学习跟踪机制核对');
      ctx.redraw();
    }

    recompute();
  });
})();
