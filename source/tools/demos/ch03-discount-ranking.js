/* 第 3 章：折扣率 γ 导致的策略排序翻转（泥地例 γ_c ≈ 0.7394）与势差塑形不变性。
 * 对应第 3 章 3.3–3.5 节及补充阅读：
 *   模式 A：泥地 S7 处比较穿泥地 π₁（v_{π₁}(S7) = (1-p)γ/(1-pγ)）与绕远路 π₂（v_{π₂}(S7) = γ⁵），
 *          在 p = 0.9 时交点满足 9γ⁵ - 10γ⁴ + 1 = 0，γ_c ≈ 0.7394。
 *   模式 B：四格走廊 0→1→2→3(终) 上比较势差塑形 F = γΦ(s') - Φ(s)（最优策略恒不变）
 *          与非势差进展奖励（右 +1、左 0，诱导来回绕圈 5.74 > 2.71）。 */
(() => {
  'use strict';

  function mudValues(gamma, p) {
    const v1 = gamma <= 0 ? 0 : ((1 - p) * gamma) / (1 - p * gamma);
    const v2 = gamma ** 5;
    return { v1, v2 };
  }

  function findCrossing(p) {
    // 解 (1-p)γ/(1-pγ) = γ⁵ 在 (0,1) 内的唯一交点
    let lo = 1e-4, hi = 0.9999;
    const f = (g) => ((1 - p) * g) / (1 - p * g) - g ** 5;
    if (f(lo) * f(hi) > 0) return null;
    for (let i = 0; i < 60; i++) {
      const mid = (lo + hi) / 2;
      if (f(lo) * f(mid) <= 0) hi = mid; else lo = mid;
    }
    return (lo + hi) / 2;
  }

  function shapingCompare(gamma, phi, kind, goalR) {
    // 走廊 0 -> 1 -> 2 -> 3(终)，Φ(3) = 0 固定
    const P = [phi[0], phi[1], phi[2], 0];
    if (kind === 'potential') {
      const fRight = [0, 1, 2].map((s) => gamma * P[s + 1] - P[s]);
      const fLeft = [1, 2].map((s) => gamma * P[s - 1] - P[s]);
      // 直走 0->1->2->3: Σ γ^k (r_k + F_k) = γ²*goalR - Φ(0)
      const gDirect = (gamma ** 2) * goalR + fRight[0] + gamma * fRight[1] + (gamma ** 2) * fRight[2];
      // 绕圈 0->1->2->1->2... : 前两步 fRight[0] + γ fRight[1]，此后两步循环 (fLeft[1] + γ fRight[1])
      const loopTail = gamma < 0.999 ? (gamma ** 2) * (fLeft[1] + gamma * fRight[1]) / (1 - gamma ** 2) : -P[0];
      const gCycle = fRight[0] + gamma * fRight[1] + loopTail;
      return { fRight, fLeft, gDirect, gCycle, delta: gDirect - gCycle };
    }
    // 非势差进展奖励：右移 +1，左移 0；到达终点加 goalR
    const fRight = [1, 1, 1];
    const fLeft = [0, 0];
    const gDirect = 1 + gamma + (gamma ** 2) * (1 + goalR);
    // 来回 0->1->2->1->2... : R = 1, 1, 0, 1, 0, 1, ...
    const gCycle = 1 + gamma + (gamma ** 3) / (1 - gamma ** 2);
    return { fRight, fLeft, gDirect, gCycle, delta: gDirect - gCycle };
  }

  const num = (x, d = 4) => (Number.isFinite(x) ? x.toFixed(d).replace('-', '−') : '—');
  function rrect(g, x, y, w, h, r) {
    g.beginPath();
    if (typeof g.roundRect === 'function') { g.roundRect(x, y, w, h, r); return; }
    g.moveTo(x + r, y); g.lineTo(x + w - r, y); g.quadraticCurveTo(x + w, y, x + w, y + r);
    g.lineTo(x + w, y + h - r); g.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
    g.lineTo(x + r, y + h); g.quadraticCurveTo(x, y + h, x, y + h - r);
    g.lineTo(x, y + r); g.quadraticCurveTo(x, y, x + r, y); g.closePath();
  }

  RLDemo.register('ch03-discount-ranking', (ctx) => {
    const { el } = ctx;
    let mode = 'gamma';
    let gamma = 0.74;
    let slip = 0.90;
    let shapeKind = 'potential';
    let goalR = 0;
    const phi = [-3.0, -2.0, -1.0];

    const modeSeg = ctx.segmented(
      [['gamma', '折扣 γ 排序翻转（泥地）'], ['shaping', '势差塑形 vs 绕圈陷阱（走廊）']],
      mode,
      (v) => { mode = v; syncLayout(); refresh(); },
      '演示模式',
    );

    const gSl = ctx.slider({ label: '折扣 γ', min: 0.05, max: 0.98, step: 0.01, value: gamma, format: (x) => num(x, 2), oninput: (x) => { gamma = x; refresh(); } });
    const pSl = ctx.slider({ label: '泥地打滑 p', min: 0.50, max: 0.95, step: 0.05, value: slip, format: (x) => num(x, 2), oninput: (x) => { slip = x; refresh(); } });
    const jumpBtn = ctx.button('跳到交点 γc', () => {
      const gc = findCrossing(slip);
      if (gc != null) { gamma = +gc.toFixed(2); gSl.value = gamma; refresh(); }
    });

    const kindSeg = ctx.segmented(
      [['potential', '势差塑形 F = γΦ(s′) − Φ(s)'], ['nonpot', '非势差进展奖励（右 +1 / 左 0）']],
      shapeKind,
      (v) => { shapeKind = v; syncLayout(); refresh(); },
      '塑形类型',
    );
    const goalSeg = ctx.segmented(
      [[0, '原奖励 R终 = 0（纯看塑形和）'], [1, '原奖励 R终 = +1（看优势差）']],
      goalR,
      (v) => { goalR = v; refresh(); },
      '原任务奖励',
    );
    const phi0Sl = ctx.slider({ label: 'Φ(0)', min: -5, max: 5, step: 0.2, value: phi[0], format: (x) => num(x, 1), oninput: (x) => { phi[0] = x; refresh(); } });
    const phi1Sl = ctx.slider({ label: 'Φ(1)', min: -5, max: 5, step: 0.2, value: phi[1], format: (x) => num(x, 1), oninput: (x) => { phi[1] = x; refresh(); } });
    const phi2Sl = ctx.slider({ label: 'Φ(2)', min: -5, max: 5, step: 0.2, value: phi[2], format: (x) => num(x, 1), oninput: (x) => { phi[2] = x; refresh(); } });

    const gammaControls = ctx.row(pSl.node, jumpBtn);
    const shapeControls1 = ctx.row(kindSeg.node, goalSeg.node);
    const shapeControls2 = ctx.row(phi0Sl.node, phi1Sl.node, phi2Sl.node);
    const canvasHost = el('div');
    const legendGamma = ctx.legend([
      ['var(--d2)', 'π₁ 穿泥地：v(S7) = (1−p)γ/(1−pγ)'],
      ['var(--accent)', 'π₂ 安全绕路：v(S7) = γ⁵'],
      ['var(--d3)', '策略排序翻转临界点 γc'],
    ]);
    const legendShape = ctx.legend([
      ['var(--accent)', '直走终点（0→1→2→3）'],
      ['var(--d2)', '势差左移负弧 / 来回绕圈回报'],
      ['var(--d3)', '非势差绕圈翻盘警示'],
    ]);
    const read = ctx.readout();
    const stepsBox = ctx.steps('解析核对');

    ctx.stage.append(
      ctx.row(modeSeg.node),
      ctx.row(gSl.node),
      gammaControls,
      shapeControls1,
      shapeControls2,
      canvasHost,
      legendGamma,
      legendShape,
      read,
      stepsBox.node,
    );

    function syncLayout() {
      gammaControls.hidden = mode !== 'gamma';
      shapeControls1.hidden = mode !== 'shaping';
      shapeControls2.hidden = mode !== 'shaping' || shapeKind !== 'potential';
      legendGamma.style.display = mode === 'gamma' ? '' : 'none';
      legendShape.style.display = mode === 'shaping' ? '' : 'none';
      if (mode === 'shaping' && gamma < 0.5) { gamma = 0.90; gSl.value = 0.90; }
    }

    ctx.canvas({
      parent: canvasHost, aspect: 0.45, maxHeight: 300, minHeight: 225, label: '折扣排序翻转与势差塑形可视化',
      draw(g, w, h) {
        const C = ctx.colors();
        if (mode === 'gamma') {
          const N = 120;
          const s1 = [], s2 = [];
          for (let i = 0; i <= N; i++) {
            const x = (i / N) * 0.99;
            const { v1, v2 } = mudValues(x, slip);
            s1.push([x, v1]);
            s2.push([x, v2]);
          }
          const P = ctx.plot(g, w, h, {
            series: [
              { data: s1, color: C.series[1], width: 2.2 },
              { data: s2, color: C.accent, width: 2.2 },
            ],
            xmin: 0, xmax: 1, ymin: 0, ymax: 1, xlabel: '折扣率 γ', ylabel: 'v(S7)', xticks: 5, yticks: 4, pad: { l: 44, r: 16, t: 16, b: 34 },
          });
          const gc = findCrossing(slip);
          if (gc != null) {
            const vc = mudValues(gc, slip).v2;
            g.save();
            g.strokeStyle = C.series[2]; g.setLineDash([4, 3]); g.lineWidth = 1.4;
            g.beginPath(); g.moveTo(P.X(gc), P.Y(0)); g.lineTo(P.X(gc), P.Y(1)); g.stroke();
            g.restore();
            g.fillStyle = C.series[2];
            g.beginPath(); g.arc(P.X(gc), P.Y(vc), 4.5, 0, Math.PI * 2); g.fill();
            g.font = ctx.font(11.5, 700, true);
            g.textAlign = gc > 0.65 ? 'right' : 'left';
            g.textBaseline = 'top';
            g.fillText(`γc ≈ ${num(gc, 4)}`, P.X(gc) + (gc > 0.65 ? -6 : 6), P.Y(1) + 4);
          }
          // Current gamma vertical cursor + dots
          const cur = mudValues(gamma, slip);
          g.strokeStyle = C.rule; g.lineWidth = 1.2;
          g.beginPath(); g.moveTo(P.X(gamma), P.Y(0)); g.lineTo(P.X(gamma), P.Y(1)); g.stroke();
          g.fillStyle = C.series[1]; g.beginPath(); g.arc(P.X(gamma), P.Y(cur.v1), 5, 0, Math.PI * 2); g.fill();
          g.fillStyle = C.accent; g.beginPath(); g.arc(P.X(gamma), P.Y(cur.v2), 5, 0, Math.PI * 2); g.fill();
          return;
        }

        // Mode B: Corridor arcs (left 58%) + Return comparison bars (right 38%)
        const res = shapingCompare(gamma, phi, shapeKind, goalR);
        const splitX = w * 0.60;
        const n = 4, pad = 18;
        const stepX = (splitX - pad * 2) / n;
        const cy = h * 0.50;
        const boxW = Math.min(54, stepX * 0.66), boxH = 38;
        const cx = (i) => pad + stepX * (i + 0.5);

        // Corridor nodes
        for (let i = 0; i < n; i++) {
          const x = cx(i);
          g.fillStyle = i === 3 ? C.accentSoft : C.surface;
          g.strokeStyle = i === 3 ? C.accent : C.rule;
          g.lineWidth = i === 3 ? 1.8 : 1.2;
          rrect(g, x - boxW / 2, cy - boxH / 2, boxW, boxH, 6); g.fill(); g.stroke();
          g.fillStyle = C.ink; g.font = ctx.font(12, 700); g.textAlign = 'center'; g.textBaseline = 'middle';
          g.fillText(i === 3 ? '3 终' : String(i), x, cy - 5);
          if (shapeKind === 'potential') {
            g.fillStyle = C.muted; g.font = ctx.font(10, 400, true);
            g.fillText(`Φ=${i === 3 ? '0' : num(phi[i], 1)}`, x, cy + 10);
          }
        }
        // Right arcs (top)
        for (let i = 0; i < 3; i++) {
          const x0 = cx(i) + boxW * 0.35, x1 = cx(i + 1) - boxW * 0.35, xm = (x0 + x1) / 2;
          g.strokeStyle = C.accent; g.lineWidth = 1.6;
          g.beginPath(); g.moveTo(x0, cy - boxH / 2 - 2); g.quadraticCurveTo(xm, cy - boxH / 2 - 28, x1, cy - boxH / 2 - 2); g.stroke();
          g.fillStyle = C.accent; g.font = ctx.font(11, 700, true); g.textAlign = 'center'; g.textBaseline = 'bottom';
          const v = res.fRight[i];
          g.fillText((v >= 0 ? '+' : '') + num(v, 2), xm, cy - boxH / 2 - 18);
        }
        // Left arcs (bottom, states 1->0 and 2->1)
        for (let i = 0; i < 2; i++) {
          const x0 = cx(i + 1) - boxW * 0.35, x1 = cx(i) + boxW * 0.35, xm = (x0 + x1) / 2;
          g.strokeStyle = C.series[1]; g.lineWidth = 1.6;
          g.beginPath(); g.moveTo(x0, cy + boxH / 2 + 2); g.quadraticCurveTo(xm, cy + boxH / 2 + 28, x1, cy + boxH / 2 + 2); g.stroke();
          g.fillStyle = C.series[1]; g.font = ctx.font(11, 700, true); g.textAlign = 'center'; g.textBaseline = 'top';
          const v = res.fLeft[i];
          g.fillText((v >= 0 ? '+' : '') + num(v, 2), xm, cy + boxH / 2 + 19);
        }

        // Right panel: Direct vs Cycle return bar comparison
        const rx = splitX + 26, rw = w - rx - 16;
        const vals = [res.gDirect, res.gCycle];
        const minV = Math.min(0, ...vals) - 0.5;
        const maxV = Math.max(1, ...vals) + 1.0;
        const t0 = 26, b0 = h - 38;
        const Y = (v) => t0 + (1 - (v - minV) / (maxV - minV)) * (b0 - t0);
        g.strokeStyle = C.rule; g.lineWidth = 1;
        g.beginPath(); g.moveTo(rx, Y(0)); g.lineTo(rx + rw, Y(0)); g.stroke();

        const labels = ['直走终点', '1↔2 绕圈'];
        const barW = Math.min(54, rw * 0.30);
        const flipped = res.gCycle > res.gDirect + 1e-6;
        vals.forEach((v, idx) => {
          const bx = rx + rw * (idx === 0 ? 0.28 : 0.72) - barW / 2;
          const y0 = Y(0), yv = Y(v);
          g.fillStyle = idx === 0 ? C.accent : (flipped ? C.series[2] : C.series[1]);
          g.fillRect(bx, Math.min(y0, yv), barW, Math.max(2, Math.abs(yv - y0)));
          g.fillStyle = C.ink; g.font = ctx.font(12, 700, true); g.textAlign = 'center';
          g.textBaseline = v >= 0 ? 'bottom' : 'top';
          g.fillText(num(v, 2), bx + barW / 2, v >= 0 ? yv - 4 : yv + 4);
          g.fillStyle = C.muted; g.font = ctx.font(11.5, 600); g.textBaseline = 'top';
          g.fillText(labels[idx], bx + barW / 2, b0 + 8);
        });
      },
    });

    function refresh() {
      if (mode === 'gamma') {
        const { v1, v2 } = mudValues(gamma, slip);
        const gc = findCrossing(slip);
        const winner = Math.abs(v1 - v2) < 1e-4 ? '两条策略几乎并列' : (v1 > v2 ? 'π₁（穿泥地近路）占优' : 'π₂（安全绕远路）占优');
        read.innerHTML =
          `当前 γ = <b>${num(gamma, 2)}</b>（打滑 p = ${num(slip, 2)}）　` +
          `v<sub>π₁</sub>(S7) = <b>${num(v1, 4)}</b>　v<sub>π₂</sub>(S7) = <b>${num(v2, 4)}</b>　→ <b>${winner}</b>` +
          (gc != null ? `<br>策略排序翻转临界点：<b>γ<sub>c</sub> ≈ ${num(gc, 4)}</b>（γ < γ<sub>c</sub> 偏短视赌近路，γ > γ<sub>c</sub> 偏远视绕稳路）。` : '');
        stepsBox.set([
          ['穿泥地策略 $π_1$ 在 S4 处满足自洽方程', `v_{π₁}(S4) = (1−p)/(1−pγ) = ${num((1 - slip) / (1 - slip * gamma), 4)}`],
          ['从而在 S7 处的解析价值', `v_{π₁}(S7) = γ·v_{π₁}(S4) = ${num(v1, 4)}`],
          ['确定性绕远路 $π_2$（6 步到达 G）', `v_{π₂}(S7) = γ^5 = ${num(v2, 4)}`],
          ['差值与排序结论', { html: ctx.m(`v_{π₂}(S7) − v_{π₁}(S7) = `) + `<b>${num(v2 - v1, 4)}</b>（${winner}）` }],
        ], '解析公式核对（泥地 S7）');
      } else {
        const res = shapingCompare(gamma, phi, shapeKind, goalR);
        const flipped = res.gCycle > res.gDirect + 1e-6;
        read.innerHTML =
          `直走终点 G<sub>0</sub> = <b>${num(res.gDirect, 3)}</b>　1↔2 无限绕圈 G<sub>0</sub> = <b>${num(res.gCycle, 3)}</b>　` +
          `优势差 Δ = <b>${num(res.delta, 3)}</b>` +
          (shapeKind === 'potential'
            ? `<br>无论怎样拖动 Φ(0)、Φ(1)、Φ(2)，势差折现和始终望远镜抵消为 −Φ(0) = <b>${num(-phi[0], 2)}</b>，两策略优势差恒等于 γ²R<sub>终</sub> = <b>${num((gamma ** 2) * goalR, 3)}</b>（最优策略严格不变）。`
            : `<br><b style="color:var(--d3)">${flipped ? '策略已翻转：往返奖励规避严格优于直走终点。' : '增大 γ 可见往返奖励规避反超直走终点。'}</b>（γ = 0.9, R<sub>终</sub> = 0 时为 109/19 ≈ 5.74 vs 2.71）。`);
        stepsBox.set(
          shapeKind === 'potential'
            ? [
                ['势差塑形附加奖励', 'F(s,a,s′) = γΦ(s′) − Φ(s)，且终止态 Φ(3) = 0'],
                ['向右三段附加奖励', `F(0→1)=${num(res.fRight[0], 2)}, F(1→2)=${num(res.fRight[1], 2)}, F(2→3)=${num(res.fRight[2], 2)}`],
                ['向左退回惩罚（抵消绕圈）', `F(1→0)=${num(res.fLeft[0], 2)}, F(2→1)=${num(res.fLeft[1], 2)}`],
                ['望远镜抵消结论', { html: ctx.m(`Σ γ^k F_k = −Φ(0) = ${num(-phi[0], 2)}，ΔG_0 = γ^2 R_{终} = `) + `<b>${num(res.delta, 3)}</b>` }],
              ]
            : [
                ['非势差进展奖励：向右得 $+1$、向左得 $0$，无法写成 $γΦ(s′) − Φ(s)$', null],
                ['直走终点 $0→1→2→3$', `G_0^{直} = 1 + γ + γ^2(1 + R_{终}) = ${num(res.gDirect, 3)}`],
                ['来回绕圈 $0→1→2→1→2…$', `G_0^{圈} = 1 + γ + γ^3/(1 − γ^2) = ${num(res.gCycle, 3)}`],
                ['比较结果', { html: ctx.m(`G_0^{圈} − G_0^{直} = `) + `<b style="color:var(--d3)">${num(res.gCycle - res.gDirect, 3)}</b>` }],
              ],
          shapeKind === 'potential' ? '势差塑形不变性核对' : '非势差绕圈反例核对',
        );
      }
      ctx.redraw();
    }

    syncLayout();
    refresh();
  });
})();
