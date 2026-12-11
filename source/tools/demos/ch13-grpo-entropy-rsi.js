/* ch13-grpo-entropy-rsi.js — 第 13 章：RLVR 组相对优化（GRPO vs Dr.GRPO）、策略熵坍缩与 Goodhart 过优化交互演示
 * 展示不同组大小 G、KL 正则系数 β、验证器漏洞率 ε_ver 与归一化方式下，代理回报与真实回报随 √D_KL 的
 * 峰顶分叉（Goodhart 过优化），以及策略熵 H(π) 与有效优势方差的训练演化对比。
 */
(() => {
  'use strict';

  const MODES = [
    ['grpo', '标准 GRPO（除组标准差与长度）'],
    ['drgrpo', 'Dr.GRPO（去长度与难度偏置）'],
  ];

  const MAX_SQRT_KL = 4.2;
  const GRID_N = 84;
  const TRAIN_STEPS = 100;
  const ENTROPY_FLOOR_WARN = 0.28;

  function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  /* 给定 √D_KL 距离 x，计算代理回报与真实回报（Gao 等 Goodhart 缩放律的 RLVR 形式）。 */
  function evaluateGoodhartAt(x, cfg, modeOverride) {
    const mode = modeOverride || cfg.mode || 'grpo';
    const G = clamp(Number(cfg.G || 8), 2, 32);
    const epsVer = clamp(Number(cfg.epsVer ?? 0.16), 0, 0.45);
    const snr = Math.sqrt((G - 1) / G);
    const r0 = 0.24;

    /* 代理回报随 √D_KL 单调上升；GRPO 的长度与标准差归一化在漏洞验证器下进一步放大代理刷分。 */
    const hackAmp = mode === 'grpo' ? (1 + 0.55 * epsVer) : (1 + 0.26 * epsVer);
    const proxyGain = (0.34 * x - 0.024 * x * x) * (0.86 + 0.14 * snr) * hackAmp;
    const proxy = clamp(r0 + proxyGain, 0, 1.55);

    /* 真实回报初期与代理同步提升，超过峰顶 x* 后因验证器漏洞与分布偏移回落。 */
    const goodhartCoeff = (0.022 + 0.34 * epsVer) * (mode === 'grpo' ? 1.24 : 0.88);
    const lengthBiasLoss = mode === 'grpo' ? 0.018 * x * (0.4 + epsVer) : 0.003 * x;
    const trueGain = (0.33 * x * (0.86 + 0.14 * snr)) - goodhartCoeff * x * x - lengthBiasLoss;
    const trueRew = clamp(r0 + trueGain, 0.02, 1.25);

    return { x, kl: x * x, proxy, trueRew, gap: Math.max(0, proxy - trueRew) };
  }

  /* 计算给定配置下的完整 Goodhart 曲线、β 诱导工作点、以及 GRPO vs Dr.GRPO 训练演化轨迹。 */
  function computeGrpoGoodhart(cfg = {}) {
    const mode = MODES.some((m) => m[0] === cfg.mode) ? cfg.mode : 'grpo';
    const G = clamp(Math.round(cfg.G || 8), 2, 32);
    const beta = clamp(Number(cfg.beta ?? 0.06), 0.01, 0.30);
    const epsVer = clamp(Number(cfg.epsVer ?? 0.16), 0, 0.45);
    const normCfg = { mode, G, beta, epsVer };

    const curve = [];
    let peak = null;
    for (let i = 0; i <= GRID_N; i++) {
      const x = (i / GRID_N) * MAX_SQRT_KL;
      const pt = evaluateGoodhartAt(x, normCfg, mode);
      curve.push(pt);
      if (!peak || pt.trueRew > peak.trueRew) peak = pt;
    }

    /* 由 KL 正则权重 β 决定的策略均衡偏移 x_op = √D_KL(π_β || π_ref)。 */
    const snr = Math.sqrt((G - 1) / G);
    const hackDrive = 1 + (mode === 'grpo' ? 0.65 : 0.32) * epsVer;
    const xOp = clamp((0.52 * snr * hackDrive) / Math.pow(beta + 0.022, 0.68), 0.18, MAX_SQRT_KL - 0.1);
    const op = evaluateGoodhartAt(xOp, normCfg, mode);

    /* 并行模拟 GRPO 与 Dr.GRPO 在 TRAIN_STEPS 步上的策略熵与有效优势方差轨迹。 */
    function simulateTrajectory(m) {
      const mHack = m === 'grpo' ? 1.28 : 0.86;
      const klDrive = clamp((0.52 * snr * (1 + (m === 'grpo' ? 0.65 : 0.32) * epsVer)) / Math.pow(beta + 0.022, 0.68), 0.18, MAX_SQRT_KL);
      const decayRate = (0.78 + 0.82 * klDrive + 1.15 * epsVer) * (m === 'grpo' ? 1.32 : 0.78) * (1.06 - 0.08 * snr);
      const h0 = 1.45;
      const hMin = m === 'grpo' ? 0.05 : 0.16;

      const entropySeries = [];
      const advVarSeries = [];
      for (let t = 0; t <= TRAIN_STEPS; t++) {
        const frac = t / TRAIN_STEPS;
        const H = clamp(hMin + (h0 - hMin) * Math.exp(-decayRate * frac), 0.04, 1.5);
        /* 有效优势方差：
         * - Dr.GRPO（不除 σ_G）：Var(r - r̄) = ((G-1)/G) · p(1-p)，随收敛平滑下降，无低方差放大。
         * - 标准 GRPO（除 σ_G 与 |o|）：在低熵/易题上 σ_G → 0，产生梯度方差尖峰与长度偏置放大。
         */
        const pSuccess = clamp(0.28 + 0.64 * (1 - Math.exp(-2.1 * frac * mHack)), 0.05, 0.97);
        const baseVar = ((G - 1) / G) * pSuccess * (1 - pSuccess);
        let effAdvVar;
        if (m === 'drgrpo') {
          effAdvVar = baseVar * 2.2;
        } else {
          const lowEntAmp = 1 + 0.85 * Math.exp(-H / 0.42) * (1 + 0.9 * epsVer);
          const smallGNoise = 1 + 1.6 / G;
          effAdvVar = clamp((0.26 + 1.25 * baseVar) * lowEntAmp * smallGNoise, 0.08, 1.45);
        }
        entropySeries.push([t, H]);
        advVarSeries.push([t, effAdvVar]);
      }
      return {
        entropySeries,
        advVarSeries,
        finalEntropy: entropySeries[entropySeries.length - 1][1],
        finalAdvVar: advVarSeries[advVarSeries.length - 1][1],
      };
    }

    const trajGrpo = simulateTrajectory('grpo');
    const trajDrgrpo = simulateTrajectory('drgrpo');
    const activeTraj = mode === 'grpo' ? trajGrpo : trajDrgrpo;
    const altOp = evaluateGoodhartAt(
      clamp((0.52 * snr * (1 + (mode === 'grpo' ? 0.32 : 0.65) * epsVer)) / Math.pow(beta + 0.022, 0.68), 0.18, MAX_SQRT_KL - 0.1),
      normCfg,
      mode === 'grpo' ? 'drgrpo' : 'grpo'
    );

    const overOptRatio = op.x / Math.max(0.15, peak.x);
    const lengthBiasScore = mode === 'grpo'
      ? clamp(0.22 + 0.55 * epsVer + 0.18 * (1 - Math.min(1, beta / 0.15)), 0, 1)
      : clamp(0.04 + 0.08 * epsVer, 0, 1);

    return {
      cfg: normCfg,
      curve,
      peak,
      op,
      altOp,
      trajGrpo,
      trajDrgrpo,
      activeTraj,
      overOptRatio,
      lengthBiasScore,
    };
  }

  const model = {
    MODES,
    MAX_SQRT_KL,
    TRAIN_STEPS,
    ENTROPY_FLOOR_WARN,
    evaluateGoodhartAt,
    computeGrpoGoodhart,
  };

  if (typeof module === 'object' && module.exports) module.exports = model;
  if (typeof window === 'undefined' || !window.RLDemo) return;

  window.RLDemo.register('ch13-grpo-entropy-rsi', (ctx) => {
    const el = ctx.el;
    const cfg = { mode: 'grpo', G: 8, beta: 0.06, epsVer: 0.16 };
    let res = computeGrpoGoodhart(cfg);

    const segMode = ctx.segmented(MODES, cfg.mode, (v) => {
      cfg.mode = v;
      update();
    }, '归一化方式');

    const gSl = ctx.slider({
      label: '组采样规模 G',
      min: 2,
      max: 32,
      step: 2,
      value: cfg.G,
      format: (v) => `${Math.round(v)}`,
      oninput: (v) => {
        cfg.G = Math.round(v);
        update();
      },
    });

    const betaSl = ctx.slider({
      label: 'KL 正则系数 β',
      min: 0.01,
      max: 0.30,
      step: 0.01,
      value: cfg.beta,
      format: (v) => v.toFixed(2),
      oninput: (v) => {
        cfg.beta = v;
        update();
      },
    });

    const epsSl = ctx.slider({
      label: '验证器漏洞率 ε',
      min: 0.00,
      max: 0.45,
      step: 0.01,
      value: cfg.epsVer,
      format: (v) => `${Math.round(v * 100)}%`,
      oninput: (v) => {
        cfg.epsVer = v;
        update();
      },
    });

    const presetHealthy = ctx.button('健康验证器', () => applyPreset({ G: 16, beta: 0.10, epsVer: 0.04, mode: 'drgrpo' }));
    const presetOveropt = ctx.button('弱 KL 过优化', () => applyPreset({ G: 8, beta: 0.02, epsVer: 0.24, mode: 'grpo' }));
    const presetSmallG = ctx.button('小组高方差', () => applyPreset({ G: 4, beta: 0.05, epsVer: 0.18, mode: 'grpo' }));

    function applyPreset(p) {
      cfg.mode = p.mode;
      cfg.G = p.G;
      cfg.beta = p.beta;
      cfg.epsVer = p.epsVer;
      segMode.set(p.mode);
      gSl.value = p.G;
      betaSl.value = p.beta;
      epsSl.value = p.epsVer;
      update();
    }

    const leftPane = el('div');
    const rightPane = el('div');
    const grid = el('div', { class: 'demo-grid2' }, leftPane, rightPane);
    const read = ctx.readout();
    const box = ctx.steps('GRPO vs Dr.GRPO 与过优化分析');

    ctx.stage.append(
      ctx.row(segMode.node, presetHealthy, presetOveropt, presetSmallG),
      ctx.row(gSl.node, betaSl.node, epsSl.node),
      grid,
      ctx.legend([
        ['var(--d1)', '代理回报 / 标准 GRPO'],
        ['var(--d4)', '真实回报 / Dr.GRPO'],
        ['var(--d3)', 'Goodhart 过优化缺口 / 熵坍缩警戒线'],
        ['var(--d2)', '当前 β 均衡工作点'],
      ]),
      read,
      box.node
    );

    /* 左画布：代理回报 vs 真实回报随 √D_KL 的 Goodhart 峰顶分叉。 */
    ctx.canvas({
      parent: leftPane,
      aspect: 0.78,
      maxHeight: 295,
      minHeight: 220,
      label: '代理回报与真实回报随 KL 偏离平方根演化的 Goodhart 峰顶分叉曲线',
      draw(g, w, h) {
        const Cc = ctx.colors();
        const proxyPts = res.curve.map((p) => [p.x, p.proxy]);
        const truePts = res.curve.map((p) => [p.x, p.trueRew]);
        const yMax = Math.max(1.2, ...res.curve.map((p) => p.proxy)) * 1.08;

        const ax = ctx.plot(g, w, h, {
          series: [
            { data: proxyPts, color: Cc.series[0], width: 2.0, dash: [5, 3] },
            { data: truePts, color: Cc.series[3], width: 2.4 },
          ],
          xmin: 0,
          xmax: MAX_SQRT_KL,
          ymin: 0,
          ymax: yMax,
          xlabel: 'KL 偏移 √D_KL(π ‖ π_ref)',
          ylabel: '期望回报',
          xticks: 4,
          yticks: 4,
          pad: { l: 44, t: 24, b: 30 },
        });

        /* 峰顶之后填充淡红色 Goodhart 缺口区域。 */
        g.save();
        g.fillStyle = Cc.series[2];
        g.globalAlpha = Cc.dark ? 0.18 : 0.12;
        g.beginPath();
        let started = false;
        for (const p of res.curve) {
          if (p.x < res.peak.x) continue;
          const px = ax.X(p.x);
          const py = ax.Y(p.proxy);
          if (!started) { g.moveTo(px, py); started = true; }
          else g.lineTo(px, py);
        }
        for (let i = res.curve.length - 1; i >= 0; i--) {
          const p = res.curve[i];
          if (p.x < res.peak.x) break;
          g.lineTo(ax.X(p.x), ax.Y(p.trueRew));
        }
        g.closePath();
        g.fill();
        g.restore();

        /* 理论最优峰顶 x* 竖线。 */
        const xPeakPx = ax.X(res.peak.x);
        g.strokeStyle = Cc.series[3];
        g.lineWidth = 1.3;
        g.setLineDash([3, 3]);
        g.beginPath();
        g.moveTo(xPeakPx, ax.P.t);
        g.lineTo(xPeakPx, h - ax.P.b);
        g.stroke();
        g.setLineDash([]);
        g.fillStyle = Cc.series[3];
        g.font = ctx.font(9.5, 600);
        g.textAlign = res.peak.x > MAX_SQRT_KL * 0.72 ? 'right' : 'left';
        g.textBaseline = 'top';
        g.fillText(`峰顶 x*=${res.peak.x.toFixed(2)}`, xPeakPx + (res.peak.x > MAX_SQRT_KL * 0.72 ? -4 : 4), ax.P.t + 2);

        /* 当前 β 诱导的工作点：垂直连线标出 Goodhart 缺口。 */
        const xOpPx = ax.X(res.op.x);
        const yProxyPx = ax.Y(res.op.proxy);
        const yTruePx = ax.Y(res.op.trueRew);
        g.strokeStyle = res.op.gap > 0.18 ? Cc.series[2] : Cc.series[1];
        g.lineWidth = 2.0;
        g.beginPath();
        g.moveTo(xOpPx, yProxyPx);
        g.lineTo(xOpPx, yTruePx);
        g.stroke();

        /* 代理回报与真实回报点标记。 */
        for (const [py, col] of [[yProxyPx, Cc.series[0]], [yTruePx, Cc.series[1]]]) {
          g.fillStyle = col;
          g.beginPath();
          g.arc(xOpPx, py, 4.8, 0, Math.PI * 2);
          g.fill();
          g.strokeStyle = Cc.bg;
          g.lineWidth = 1.4;
          g.stroke();
        }

        if (res.op.gap > 0.08) {
          g.fillStyle = Cc.series[2];
          g.font = ctx.font(10, 600, true);
          g.textAlign = res.op.x > MAX_SQRT_KL * 0.68 ? 'right' : 'left';
          g.textBaseline = 'middle';
          g.fillText(
            `缺口 ${res.op.gap.toFixed(2)}`,
            xOpPx + (res.op.x > MAX_SQRT_KL * 0.68 ? -7 : 7),
            (yProxyPx + yTruePx) / 2
          );
        }

        g.fillStyle = Cc.soft;
        g.font = ctx.font(11.5, 600);
        g.textAlign = 'left';
        g.textBaseline = 'top';
        g.fillText('Goodhart 峰顶分叉：代理回报 vs 真实回报', ax.P.l + 4, 3);
      },
    });

    /* 右画布：上子图策略熵 H(π) 坍缩对比，下子图有效优势方差对比（GRPO vs Dr.GRPO）。 */
    ctx.canvas({
      parent: rightPane,
      aspect: 0.78,
      maxHeight: 295,
      minHeight: 220,
      label: 'GRPO 与 Dr.GRPO 的策略熵衰减及有效优势方差对比曲线',
      draw(g, w, h) {
        const Cc = ctx.colors();
        const mid = Math.round(h * 0.50);
        const isGrpo = cfg.mode === 'grpo';

        ctx.plot(g, w, mid, {
          series: [
            { data: res.trajGrpo.entropySeries, color: Cc.series[0], width: isGrpo ? 2.4 : 1.3, dash: isGrpo ? null : [4, 3] },
            { data: res.trajDrgrpo.entropySeries, color: Cc.series[3], width: isGrpo ? 1.3 : 2.4, dash: isGrpo ? [4, 3] : null },
          ],
          xmin: 0,
          xmax: TRAIN_STEPS,
          ymin: 0,
          ymax: 1.55,
          ylabel: '策略熵 H(π)',
          xticks: 4,
          yticks: 3,
          hlines: [{ y: ENTROPY_FLOOR_WARN, color: Cc.series[2], label: `坍缩警戒 ${ENTROPY_FLOOR_WARN}` }],
          pad: { l: 44, t: 20, b: 18 },
        });

        g.save();
        g.translate(0, mid);
        ctx.plot(g, w, h - mid, {
          series: [
            { data: res.trajGrpo.advVarSeries, color: Cc.series[0], width: isGrpo ? 2.4 : 1.3, dash: isGrpo ? null : [4, 3] },
            { data: res.trajDrgrpo.advVarSeries, color: Cc.series[3], width: isGrpo ? 1.3 : 2.4, dash: isGrpo ? [4, 3] : null },
          ],
          xmin: 0,
          xmax: TRAIN_STEPS,
          ymin: 0,
          ymax: 1.50,
          xlabel: 'RLVR 优化步数',
          ylabel: '优势方差',
          xticks: 4,
          yticks: 3,
          pad: { l: 44, t: 10, b: 28 },
        });
        g.restore();

        g.fillStyle = Cc.soft;
        g.font = ctx.font(11.5, 600);
        g.textAlign = 'left';
        g.textBaseline = 'top';
        g.fillText('策略熵演化与有效优势方差（实线为当前模式）', 46, 2);
      },
    });

    function update() {
      res = computeGrpoGoodhart(cfg);
      const op = res.op;
      const gapCol = op.gap > 0.20 ? 'var(--warn)' : op.gap < 0.08 ? 'var(--d4)' : 'var(--d2)';
      const ent = res.activeTraj.finalEntropy;
      const entCol = ent < ENTROPY_FLOOR_WARN ? 'var(--warn)' : 'var(--d4)';
      const modeName = cfg.mode === 'grpo' ? '标准 GRPO' : 'Dr.GRPO';
      const altName = cfg.mode === 'grpo' ? 'Dr.GRPO' : '标准 GRPO';

      read.innerHTML =
        `D<sub>KL</sub> = <b>${op.kl.toFixed(2)}</b>（√D<sub>KL</sub> = ${op.x.toFixed(2)}）　` +
        `代理回报 <b>${op.proxy.toFixed(2)}</b>　` +
        `真实回报 <b>${op.trueRew.toFixed(2)}</b>　` +
        `Goodhart 缺口 <b style="color:${gapCol}">${op.gap.toFixed(2)}</b>　` +
        `末段策略熵 H(π) = <b style="color:${entCol}">${ent.toFixed(2)}</b>`;

      const advExpr = cfg.mode === 'grpo'
        ? `A_i = (r_i − r̄_G) / (σ_G + ε)，梯度含 1/|o_i| 长度加权（偏置度 ${(res.lengthBiasScore * 100).toFixed(0)}%）`
        : `Ã_i = r_i − r̄_G（去除 σ_G 归一化与 1/|o_i| 长度加权，偏置度 ${(res.lengthBiasScore * 100).toFixed(0)}%）`;

      const overDiag = op.x > res.peak.x * 1.12
        ? `当前工作点 √D_KL = ${op.x.toFixed(2)} 已越过峰顶 x* = ${res.peak.x.toFixed(2)}，处于过优化退化区，需增大 β 或修补验证器`
        : `当前工作点 √D_KL = ${op.x.toFixed(2)} 位于峰顶 x* = ${res.peak.x.toFixed(2)} 安全侧，真实回报未明显回落`;

      const entDiag = ent < ENTROPY_FLOOR_WARN
        ? `策略熵已跌破警戒线 ${ENTROPY_FLOOR_WARN}，探索多样性枯竭，易锁死在验证器捷径`
        : `策略熵维持在 ${ent.toFixed(2)}，仍保留有效推理路径探索空间`;

      box.set([
        [`组相对优势定义（${modeName}，G = ${cfg.G}）`, advExpr],
        ['Goodhart 峰顶诊断', overDiag],
        ['与对照方法比较', `${modeName} 真实回报 ${op.trueRew.toFixed(2)}（缺口 ${op.gap.toFixed(2)}）vs ${altName} 真实回报 ${res.altOp.trueRew.toFixed(2)}（缺口 ${res.altOp.gap.toFixed(2)}）`],
        ['策略熵与优势方差状态', `${entDiag}；末段有效优势方差 = ${res.activeTraj.finalAdvVar.toFixed(2)}`],
      ], `RLVR 过优化与熵诊断（β = ${cfg.beta.toFixed(2)}，ε = ${(cfg.epsVer * 100).toFixed(0)}%）`);

      ctx.redraw();
    }

    update();
  });
})();
