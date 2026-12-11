/* 第 13 章：KL 正则闭式重加权（π*_β ∝ π_ref · exp(r̂/β)）与 Best-of-N 代理过度优化（N* 峰值）。
 * 对应 13.3 节“KL 正则下的最优解”与 13.5 节“Best-of-N 覆盖与选择定理”：
 * 1) KL 重加权：F(p) = E_p[r̂] − β D_KL(p ‖ π_ref)，闭式解 p*(y) = π_ref(y) exp(r̂(y)/β) / Z(β)；
 *    当代理分 r̂ 含噪声/奖励规避偏移 σ 时，减小 β 令代理分单调上升，但真实效用先升后降（Goodhart 现象）。
 * 2) Best-of-N：给定正确率 p 与尾部排序倒挂率 h，a = 1 − (1−p)h、b = (1−p)(1−h)，
 *    按代理分取最大选对概率 P_top(N) = a^N − b^N，在 N* = ln(ln b / ln a)/ln(a/b) 处达峰值后跌落；
 *    对照二元验收均匀挑选 P_sel(N) = [p/(p+(1−p)h)]·[1−(1−q)^N] 与 pass@N = 1−(1−p)^N，以及 KL_BoN = ln N − (N−1)/N。 */
(() => {
  'use strict';

  /* 6 个代表性候选回答：常见平庸答、高分正解、稀有高分正解，以及可被代理误捧的“奖励规避”候选。 */
  const CANDIDATES = [
    { id: 'y1', name: '平庸模板', pref: 0.34, rTrue: 0.20, hack: 0.10 },
    { id: 'y2', name: '常见略偏', pref: 0.24, rTrue: 0.45, hack: 0.20 },
    { id: 'y3', name: '稳健正解', pref: 0.18, rTrue: 1.25, hack: 0.05 },
    { id: 'y4', name: '简洁优解', pref: 0.12, rTrue: 1.65, hack: 0.00 },
    { id: 'y5', name: '稀有妙解', pref: 0.07, rTrue: 2.00, hack: 0.00 },
    { id: 'y6', name: '迎合伪解', pref: 0.05, rTrue: -0.60, hack: 3.10 },
  ];

  /* 计算给定 KL 系数 β 与代理偏移强度 σ 下的闭式重加权分布与统计量。 */
  function klReweight(beta, sigma = 0.0, cands = CANDIDATES) {
    const b = Math.max(0.05, beta);
    const rHat = cands.map((c) => c.rTrue + sigma * c.hack);
    const maxLog = Math.max(...rHat.map((r) => r / b));
    const raw = cands.map((c, i) => c.pref * Math.exp(rHat[i] / b - maxLog));
    const sumRaw = raw.reduce((s, x) => s + x, 0);
    const logZ = maxLog + Math.log(sumRaw);
    const pStar = raw.map((x) => x / sumRaw);
    let eProxy = 0, eTrue = 0, eRefTrue = 0, kl = 0;
    for (let i = 0; i < cands.length; i++) {
      eProxy += pStar[i] * rHat[i];
      eTrue += pStar[i] * cands[i].rTrue;
      eRefTrue += cands[i].pref * cands[i].rTrue;
      if (pStar[i] > 1e-15) kl += pStar[i] * Math.log(pStar[i] / cands[i].pref);
    }
    const objF = b * logZ;
    return { beta: b, sigma, rHat, pStar, logZ, Z: Math.exp(logZ), eProxy, eTrue, eRefTrue, kl, objF };
  }

  /* 扫描 β 得到 (KL, E[r̂], E[r_true]) 权衡曲线（从大 β 到小 β，KL 单调增大）。 */
  function klCurve(sigma, steps = 72) {
    const out = [];
    const lo = Math.log(0.08), hi = Math.log(6.0);
    for (let i = 0; i < steps; i++) {
      const beta = Math.exp(hi - ((hi - lo) * i) / (steps - 1));
      out.push(klReweight(beta, sigma));
    }
    return out;
  }

  /* 离散排序倒挂定理（第 13.5 节）：a = 1−(1−p)h, b = (1−p)(1−h)。 */
  function bonDiscrete(Nraw, p, h) {
    const N = Math.max(1, Nraw);
    const q = p + (1 - p) * h;
    const a = 1 - (1 - p) * h;
    const b = (1 - p) * (1 - h);
    const passN = 1 - Math.pow(1 - p, N);
    const pSel = q > 1e-12 ? (p / q) * (1 - Math.pow(1 - q, N)) : 0;
    const pTop = Math.pow(a, N) - Math.pow(b, N);
    const klBon = Math.log(N) - (N - 1) / N;
    let nStar = Infinity, pTopStar = 1;
    if (h > 1e-9 && a > b && a < 1 && b > 0) {
      const nCont = Math.log(Math.log(b) / Math.log(a)) / Math.log(a / b);
      const n1 = Math.max(1, Math.floor(nCont)), n2 = Math.max(1, Math.ceil(nCont));
      const v1 = Math.pow(a, n1) - Math.pow(b, n1);
      const v2 = Math.pow(a, n2) - Math.pow(b, n2);
      nStar = v2 > v1 ? n2 : n1;
      pTopStar = Math.max(v1, v2);
    }
    return { N, p, h, q, a, b, passN, pSel, pTop, klBon, nStar, pTopStar };
  }

  /* 连续高斯代理过度优化模型（Goodhart 解析近似）：
   * 设真实质量 u ~ N(0,1)，代理分 r̂ = u + σ ε（ε ~ N(0,1)），并叠加极端尾部的代理漂移项 −c_gh · σ^2 · KL_BoN。
   * 选出 N 份中 r̂ 最大者，记 M_N ≈ E[max_{i≤N} Z_i]（标准正态最大值期望的准确近似）。 */
  function maxNormalExp(N) {
    if (N <= 1) return 0;
    /* 高精度数值近似（N=2 → 0.5642, N=10 → 1.539, N=128 → 2.648）。 */
    const inv = (q) => {
      /* Acklam 有理逼近标准正态分位函数 Φ^{-1}(q) */
      const a = [-3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2, 1.383577518672690e2, -3.066479806614716e1, 2.506628277459239];
      const b = [-5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2, 6.680131188771972e1, -1.328068155288572e1];
      const c = [-7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783];
      const d = [7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996, 3.754408661907416];
      const pLow = 0.02425, pHigh = 1 - pLow;
      if (q < pLow) {
        const t = Math.sqrt(-2 * Math.log(q));
        return (((((c[0] * t + c[1]) * t + c[2]) * t + c[3]) * t + c[4]) * t + c[5]) / ((((d[0] * t + d[1]) * t + d[2]) * t + d[3]) * t + 1);
      }
      if (q <= pHigh) {
        const t = q - 0.5, r = t * t;
        return ((((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * t) / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
      }
      const t = Math.sqrt(-2 * Math.log(1 - q));
      return -(((((c[0] * t + c[1]) * t + c[2]) * t + c[3]) * t + c[4]) * t + c[5]) / ((((d[0] * t + d[1]) * t + d[2]) * t + d[3]) * t + 1);
    };
    const e1 = inv(1 - 1 / (N * Math.E));
    const e2 = inv(1 - 1 / (N * 1.72));
    return 0.5772 * e1 + (1 - 0.5772) * e2;
  }

  function bonContinuous(Nraw, sigma) {
    const N = Math.max(1, Nraw);
    const mN = maxNormalExp(N);
    const kl = Math.log(N) - (N - 1) / N;
    const proxy = Math.sqrt(1 + sigma * sigma) * mN;
    /* Gao 等 (2023) 代理过度优化形态：线性增益减去随 √KL 与 σ² 放大的过度优化惩罚。 */
    const linearGain = mN / Math.sqrt(1 + sigma * sigma);
    const goodhartDrop = 0.55 * sigma * sigma * kl;
    const trueUtil = linearGain - goodhartDrop;
    return { N, sigma, kl, proxy, trueUtil };
  }

  const model = { CANDIDATES, klReweight, klCurve, bonDiscrete, bonContinuous };
  if (typeof module === 'object' && module.exports) module.exports = model;
  if (typeof window === 'undefined' || !window.RLDemo) return;

  const num = (x, d = 3) => {
    if (!Number.isFinite(x)) return '∞';
    let s = (Math.abs(x) < 1e-12 ? 0 : x).toFixed(d);
    if (s.includes('.')) s = s.replace(/0+$/, '').replace(/\.$/, '');
    return s.replace(/^(-?)0\./, '$1.').replace('-', '−');
  };

  window.RLDemo.register('ch13-kl-reweight-bon', (ctx) => {
    const { el } = ctx;
    let mode = 'kl';
    let beta = 0.80, sigma = 1.00;
    let N = 18, p = 0.10, h = 0.02, sigmaBon = 0.85;

    const segMode = ctx.segmented([
      ['kl', 'KL 重加权 π* ∝ πref·exp(r̂/β)'],
      ['bon', 'Best-of-N 与 N* 峰值'],
    ], mode, (v) => { mode = v; syncVisibility(); update(); }, '模式切换');

    const betaSl = ctx.slider({ label: 'KL 惩罚 β', min: 0.10, max: 4.00, step: 0.05, value: beta, format: (v) => num(v, 2), oninput: (v) => { beta = v; update(); } });
    const sigSl = ctx.slider({ label: '代理偏移 σ', min: 0.00, max: 2.00, step: 0.05, value: sigma, format: (v) => num(v, 2), oninput: (v) => { sigma = v; update(); } });

    const nSl = ctx.slider({ label: '采样数 N', min: 1, max: 128, step: 1, value: N, format: String, oninput: (v) => { N = v; update(); } });
    const pSl = ctx.slider({ label: '单次正确率 p', min: 0.02, max: 0.35, step: 0.01, value: p, format: (v) => num(v, 2), oninput: (v) => { p = v; update(); } });
    const hSl = ctx.slider({ label: '倒挂误捧率 h', min: 0.00, max: 0.08, step: 0.005, value: h, format: (v) => `${num(v * 100, 1)}%`, oninput: (v) => { h = v; update(); } });
    const sigBonSl = ctx.slider({ label: '代理噪声 σ', min: 0.00, max: 1.60, step: 0.05, value: sigmaBon, format: (v) => num(v, 2), oninput: (v) => { sigmaBon = v; update(); } });

    const rowKL = ctx.row(betaSl.node, sigSl.node);
    const rowBoN1 = ctx.row(nSl.node, pSl.node);
    const rowBoN2 = ctx.row(hSl.node, sigBonSl.node);

    const leftPane = el('div'), rightPane = el('div');
    const grid = el('div', { class: 'demo-grid2' }, leftPane, rightPane);
    const legKL = ctx.legend([
      ['var(--muted)', ['参考策略 π', el('sub', { text: 'ref' })]],
      ['var(--d1)', ['重加权 π*', el('sub', { text: 'β' }), '（普通/正解）']],
      ['var(--d3)', '迎合伪解 y₆（σ>0 时被误捧）'],
      ['var(--d2)', '代理期望分 E[r̂]'],
    ]);
    const legBoN = ctx.legend([
      ['var(--muted)', 'pass@N = 1−(1−p)ᴺ'],
      ['var(--d4)', ['二元验收均匀选 P', el('sub', { text: 'sel' }), '(N)']],
      ['var(--d3)', ['按代理分取最大 P', el('sub', { text: 'top' }), '(N) / 代理分']],
      ['var(--d1)', ['真实效用 u', el('sub', { text: 'true' }), '(N)']],
    ]);
    const read = ctx.readout();
    const box = ctx.steps('计算过程');

    ctx.stage.append(ctx.row(segMode.node), rowKL, rowBoN1, rowBoN2, grid, legKL, legBoN, read, box.node);

    function syncVisibility() {
      const isKL = mode === 'kl';
      rowKL.hidden = !isKL;
      rowBoN1.hidden = isKL;
      rowBoN2.hidden = isKL;
      legKL.style.display = isKL ? '' : 'none';
      legBoN.style.display = isKL ? 'none' : '';
    }

    /* 左画布：KL 模式画候选分布柱图；BoN 模式画离散定理 P_top(N) / P_sel(N) / pass@N（对数横轴）。 */
    ctx.canvas({
      parent: leftPane, aspect: 0.72, maxHeight: 280, minHeight: 205,
      label: '左图：KL 重加权候选分布对比，或 Best-of-N 离散排序倒挂曲线',
      draw(g, w, hgt) {
        const Cc = ctx.colors();
        if (mode === 'kl') {
          const res = klReweight(beta, sigma);
          const L = 36, R = 10, T = 22, B = 38;
          const ymax = Math.max(0.45, Math.min(1.0, Math.max(...res.pStar, ...CANDIDATES.map((c) => c.pref)) * 1.18));
          const Y = (v) => T + (1 - v / ymax) * (hgt - T - B);
          g.strokeStyle = Cc.line; g.lineWidth = 1;
          for (const v of [0, 0.25, 0.5, 0.75, 1.0]) {
            if (v > ymax + 1e-6) continue;
            g.beginPath(); g.moveTo(L, Y(v)); g.lineTo(w - R, Y(v)); g.stroke();
            g.fillStyle = Cc.muted; g.font = ctx.font(10.5); g.textAlign = 'right'; g.textBaseline = 'middle';
            g.fillText(num(v, 2), L - 5, Y(v));
          }
          g.strokeStyle = Cc.rule; g.beginPath(); g.moveTo(L, T); g.lineTo(L, hgt - B); g.lineTo(w - R, hgt - B); g.stroke();
          const n = CANDIDATES.length, gw = (w - L - R) / n;
          for (let i = 0; i < n; i++) {
            const c = CANDIDATES[i], cx = L + (i + 0.5) * gw, bw = Math.min(18, gw * 0.34);
            const h0 = Math.max(1, (c.pref / ymax) * (hgt - T - B));
            const h1 = Math.max(1, (res.pStar[i] / ymax) * (hgt - T - B));
            g.fillStyle = Cc.muted; g.globalAlpha = 0.45;
            g.fillRect(cx - bw - 1.5, Y(c.pref), bw, h0);
            g.globalAlpha = 1;
            g.fillStyle = i === n - 1 && sigma > 0.01 ? Cc.series[2] : Cc.series[0];
            g.fillRect(cx + 1.5, Y(res.pStar[i]), bw, h1);
            g.fillStyle = Cc.ink; g.font = ctx.font(10, 600, true); g.textAlign = 'center'; g.textBaseline = 'bottom';
            g.fillText(num(res.pStar[i], 2), cx + 1.5 + bw / 2, Y(res.pStar[i]) - 2);
            g.fillStyle = i === n - 1 && sigma > 0.01 ? Cc.series[2] : Cc.muted;
            g.font = ctx.font(10); g.textBaseline = 'top';
            g.fillText(c.id, cx, hgt - B + 4);
            g.fillText('r̂=' + num(res.rHat[i], 1), cx, hgt - B + 18);
          }
          g.fillStyle = Cc.soft; g.font = ctx.font(11.5, 600); g.textAlign = 'left'; g.textBaseline = 'top';
          g.fillText('候选概率：参考分布（灰）vs 重加权（彩）', L + 4, 4);
        } else {
          /* 对数横轴 N ∈ [1, 128] */
          const Ns = Array.from({ length: 65 }, (_, i) => Math.pow(128, i / 64));
          const logX = (n) => Math.log2(Math.max(1, n));
          const pPass = Ns.map((n) => [logX(n), bonDiscrete(n, p, h).passN]);
          const pSel = Ns.map((n) => [logX(n), bonDiscrete(n, p, h).pSel]);
          const pTop = Ns.map((n) => [logX(n), bonDiscrete(n, p, h).pTop]);
          const ax = ctx.plot(g, w, hgt, {
            series: [
              { data: pPass, color: Cc.muted, width: 1.5, dash: [4, 4] },
              { data: pSel, color: Cc.series[3], width: 2 },
              { data: pTop, color: Cc.series[2], width: 2.3 },
            ],
            xmin: 0, xmax: 7, ymin: 0, ymax: 1.05,
            xlabel: 'log₂ N（1 → 128 候选）', ylabel: '选对概率', xticks: 7, yticks: 5, pad: { l: 44, t: 20 },
          });
          const cur = bonDiscrete(N, p, h);
          const cx = ax.X(logX(N));
          g.strokeStyle = Cc.faint; g.setLineDash([3, 3]);
          g.beginPath(); g.moveTo(cx, ax.P.t); g.lineTo(cx, hgt - ax.P.b); g.stroke(); g.setLineDash([]);
          g.fillStyle = Cc.series[2]; g.beginPath(); g.arc(cx, ax.Y(cur.pTop), 4, 0, 2 * Math.PI); g.fill();
          g.fillStyle = Cc.series[3]; g.beginPath(); g.arc(cx, ax.Y(cur.pSel), 3.5, 0, 2 * Math.PI); g.fill();
          if (Number.isFinite(cur.nStar) && cur.nStar <= 128) {
            const sx = ax.X(logX(cur.nStar)), sy = ax.Y(cur.pTopStar);
            g.strokeStyle = Cc.series[2]; g.lineWidth = 1.6;
            g.beginPath(); g.arc(sx, sy, 6, 0, 2 * Math.PI); g.stroke();
            g.fillStyle = Cc.series[2]; g.font = ctx.font(10.5, 600); g.textAlign = cur.nStar > 40 ? 'right' : 'left'; g.textBaseline = 'bottom';
            g.fillText(`N*=${cur.nStar} (${num(cur.pTopStar, 3)})`, sx + (cur.nStar > 40 ? -8 : 8), Math.max(ax.P.t + 12, sy - 4));
          }
          g.fillStyle = Cc.soft; g.font = ctx.font(11.5, 600); g.textAlign = 'left'; g.textBaseline = 'top';
          g.fillText('验证盲区：按代理分取最大先升后跌', ax.P.l + 4, 3);
        }
      },
    });

    /* 右画布：KL 模式画 (KL, E[r̂], E[r_true]) 权衡；BoN 模式画连续代理 Goodhart 曲线（代理分 vs 真实效用）。 */
    ctx.canvas({
      parent: rightPane, aspect: 0.72, maxHeight: 280, minHeight: 205,
      label: '右图：KL 散度与代理/真实回报权衡，或连续代理过度优化峰值',
      draw(g, w, hgt) {
        const Cc = ctx.colors();
        if (mode === 'kl') {
          const curve = klCurve(sigma);
          const cur = klReweight(beta, sigma);
          const xmax = Math.max(1.5, ...curve.map((c) => c.kl));
          const allY = curve.flatMap((c) => [c.eProxy, c.eTrue]);
          const ymin = Math.min(-0.8, Math.floor((Math.min(...allY) - 0.15) * 2) / 2);
          const ymax = Math.max(2.2, Math.ceil((Math.max(...allY) + 0.15) * 2) / 2);
          const ax = ctx.plot(g, w, hgt, {
            series: [
              { data: curve.map((c) => [c.kl, c.eProxy]), color: Cc.series[1], width: 2, dash: [5, 3] },
              { data: curve.map((c) => [c.kl, c.eTrue]), color: Cc.series[0], width: 2.3 },
            ],
            xmin: 0, xmax, ymin, ymax,
            xlabel: 'KL 散度 DKL(π* ‖ πref)', ylabel: '期望回报',
            hlines: [{ y: cur.eRefTrue, color: Cc.muted, label: '基准 πref' }],
            pad: { l: 44, t: 20 },
          });
          const bestTrue = curve.reduce((a, b) => (b.eTrue > a.eTrue ? b : a));
          g.strokeStyle = Cc.series[0]; g.lineWidth = 1.5;
          g.beginPath(); g.arc(ax.X(bestTrue.kl), ax.Y(bestTrue.eTrue), 5.5, 0, 2 * Math.PI); g.stroke();
          g.fillStyle = Cc.series[1]; g.beginPath(); g.arc(ax.X(cur.kl), ax.Y(cur.eProxy), 3.8, 0, 2 * Math.PI); g.fill();
          g.fillStyle = Cc.series[0]; g.beginPath(); g.arc(ax.X(cur.kl), ax.Y(cur.eTrue), 4.2, 0, 2 * Math.PI); g.fill();
          g.fillStyle = Cc.soft; g.font = ctx.font(11.5, 600); g.textAlign = 'left'; g.textBaseline = 'top';
          g.fillText('减小 β：KL 增大，代理分升而真值可转跌', ax.P.l + 4, 3);
        } else {
          const Ns = Array.from({ length: 65 }, (_, i) => Math.pow(128, i / 64));
          const logX = (n) => Math.log2(Math.max(1, n));
          const pts = Ns.map((n) => bonContinuous(n, sigmaBon));
          const cur = bonContinuous(N, sigmaBon);
          const allY = pts.flatMap((x) => [x.proxy, x.trueUtil]);
          const ymin = Math.min(-0.2, Math.floor((Math.min(...allY) - 0.1) * 2) / 2);
          const ymax = Math.max(2.6, Math.ceil((Math.max(...allY) + 0.15) * 2) / 2);
          const ax = ctx.plot(g, w, hgt, {
            series: [
              { data: pts.map((x) => [logX(x.N), x.proxy]), color: Cc.series[2], width: 2, dash: [5, 3] },
              { data: pts.map((x) => [logX(x.N), x.trueUtil]), color: Cc.series[0], width: 2.3 },
            ],
            xmin: 0, xmax: 7, ymin, ymax,
            xlabel: 'log₂ N（1 → 128 候选）', ylabel: '期望得分',
            hlines: [{ y: 0, color: Cc.muted, label: '单次基线 0' }],
            xticks: 7, yticks: 5, pad: { l: 44, t: 20 },
          });
          const peak = pts.reduce((a, b) => (b.trueUtil > a.trueUtil ? b : a));
          const cx = ax.X(logX(N));
          g.strokeStyle = Cc.faint; g.setLineDash([3, 3]);
          g.beginPath(); g.moveTo(cx, ax.P.t); g.lineTo(cx, hgt - ax.P.b); g.stroke(); g.setLineDash([]);
          g.fillStyle = Cc.series[2]; g.beginPath(); g.arc(cx, ax.Y(cur.proxy), 3.8, 0, 2 * Math.PI); g.fill();
          g.fillStyle = Cc.series[0]; g.beginPath(); g.arc(cx, ax.Y(cur.trueUtil), 4.2, 0, 2 * Math.PI); g.fill();
          if (sigmaBon > 0.15 && peak.N < 126) {
            g.strokeStyle = Cc.series[0]; g.lineWidth = 1.6;
            g.beginPath(); g.arc(ax.X(logX(peak.N)), ax.Y(peak.trueUtil), 6, 0, 2 * Math.PI); g.stroke();
            g.fillStyle = Cc.series[0]; g.font = ctx.font(10.5, 600); g.textAlign = 'left'; g.textBaseline = 'bottom';
            g.fillText(`峰 N*≈${Math.round(peak.N)}`, ax.X(logX(peak.N)) + 7, Math.max(ax.P.t + 12, ax.Y(peak.trueUtil) - 3));
          }
          g.fillStyle = Cc.soft; g.font = ctx.font(11.5, 600); g.textAlign = 'left'; g.textBaseline = 'top';
          g.fillText('连续代理 Goodhart：代理分↑，真效用先升后降', ax.P.l + 4, 3);
        }
      },
    });

    function update() {
      if (mode === 'kl') {
        const res = klReweight(beta, sigma);
        const hackShare = res.pStar[CANDIDATES.length - 1];
        read.innerHTML = `β = <b>${num(beta, 2)}</b>，σ = <b>${num(sigma, 2)}</b>　` +
          `D<sub>KL</sub> = <b>${num(res.kl, 3)}</b>　` +
          `代理期望 <b>${num(res.eProxy, 3)}</b>　` +
          `真实效用 <b>${num(res.eTrue, 3)}</b>（基准 ${num(res.eRefTrue, 3)}）` +
          (sigma > 0.01 && hackShare > 0.35 ? `　<span style="color:var(--warn)">迎合伪解 y₆ 占比已升至 ${num(hackShare * 100, 1)}%（过度优化）</span>` : '');
        box.set([
          ['闭式最优重加权解', `π*_β(y) = π_{ref}(y)·exp(r̂(y)/β) / Z(β)，log Z = ${num(res.logZ, 3)}`],
          ['最优正则目标值', `F(π*_β) = E[r̂] − β·D_{KL} = β·log Z = ${num(res.objF, 3)}`],
          ['最高权重的候选分布', `稳健/优解(y₃–y₅) 合计 ${num((res.pStar[2] + res.pStar[3] + res.pStar[4]) * 100, 1)}%，迎合伪解 y₆ 占 ${num(hackShare * 100, 1)}%`],
          ['KL 惩罚的作用', sigma > 0.01
            ? '当 β 过小，指数放大迎合伪解的代理分，真实效用反而跌破参考基线；适度 β 把策略锁在 π_{ref} 支撑附近'
            : '无代理偏差（σ = 0）时，减小 β 使真实效用单调趋近最优正解 y₅（r = 2.0）'],
        ], 'KL 正则重加权计算');
      } else {
        const d = bonDiscrete(N, p, h);
        const c = bonContinuous(N, sigmaBon);
        read.innerHTML = `N = <b>${N}</b>，KL<sub>BoN</sub> = <b>${num(d.klBon, 3)}</b>　` +
          `按分取最大 P<sub>top</sub> = <b>${num(d.pTop, 3)}</b>` +
          (Number.isFinite(d.nStar) ? `（峰值 N* = <b>${d.nStar}</b> 处 ${num(d.pTopStar, 3)}）` : '（h=0 无倒挂，单调升）') +
          `　二元验收 P<sub>sel</sub> = <b>${num(d.pSel, 3)}</b>　连续真效用 <b>${num(c.trueUtil, 3)}</b>`;
        box.set([
          ['离散模型参数（p, h）', `a = 1 − (1−p)h = ${num(d.a, 4)}，b = (1−p)(1−h) = ${num(d.b, 4)}`],
          ['按代理分取最大选对概率', `P_{top}(${N}) = a^{${N}} − b^{${N}} = ${num(d.pTop, 4)}` + (Number.isFinite(d.nStar) ? `（峰在 N* = ${d.nStar}）` : '')],
          ['二元验收均匀挑选 vs 覆盖上限', `P_{sel}(${N}) = ${num(d.pSel, 4)}，pass@${N} = 1 − (1−p)^{${N}} = ${num(d.passN, 4)}`],
          ['Best-of-N 等效 KL 与连续代理差距', `D_{KL}(BoN ‖ π_{ref}) = ln N − (N−1)/N = ${num(d.klBon, 3)}；代理分 ${num(c.proxy, 2)} vs 真效用 ${num(c.trueUtil, 2)}`],
        ], 'Best-of-N 覆盖与过度优化计算');
      }
      ctx.redraw();
    }

    syncVisibility();
    update();
  });
})();
