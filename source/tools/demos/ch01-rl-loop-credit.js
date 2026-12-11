/* 第 1 章：智能体–环境交互闭环、延迟信用分配与奖励塑形陷阱。
 * 对应第 1 章 1.2–1.3 节：五格一维走廊 0–1–2–3–4(终点)，可逐步选择动作，
 * 切换“仅终点稀疏奖励”与“非势差进展奖励（右移 +1、左移 0）”，并可打开打滑噪声。 */
(() => {
  'use strict';

  const GOAL = 4;
  const GOAL_REWARD = 4;
  const SLIP_PROB = 0.25;

  function stepEnv(s, a, rewardMode, slip, rnd) {
    if (s === GOAL) return { s, a, slipped: false, sNext: GOAL, r: 0, done: true };
    const slipped = slip && rnd() < SLIP_PROB;
    const effA = slipped ? -a : a;
    const sNext = Math.max(0, Math.min(GOAL, s + effA));
    let r = 0;
    if (rewardMode === 'sparse') {
      r = sNext === GOAL ? GOAL_REWARD : 0;
    } else {
      // 非势差进展奖励：向右前进一步得 +1，向左退回得 0；到达终点额外得 +1
      const movedRight = sNext > s;
      r = (movedRight ? 1 : 0) + (sNext === GOAL ? 1 : 0);
    }
    return { s, a, slipped, sNext, r, done: sNext === GOAL };
  }

  function calcReturn(hist, gamma) {
    let g0 = 0, raw = 0;
    for (let k = 0; k < hist.length; k++) {
      g0 += (gamma ** k) * hist[k].r;
      raw += hist[k].r;
    }
    return { g0, raw };
  }

  const num = (x, d = 2) => {
    if (!Number.isFinite(x)) return '∞';
    return x.toFixed(d).replace('-', '−');
  };
  const sub = (n) => String(n).replace(/\d/g, (d) => '₀₁₂₃₄₅₆₇₈₉'[d]);
  function rrect(g, x, y, w, h, r) {
    g.beginPath();
    if (typeof g.roundRect === 'function') { g.roundRect(x, y, w, h, r); return; }
    g.moveTo(x + r, y); g.lineTo(x + w - r, y); g.quadraticCurveTo(x + w, y, x + w, y + r);
    g.lineTo(x + w, y + h - r); g.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
    g.lineTo(x + r, y + h); g.quadraticCurveTo(x, y + h, x, y + h - r);
    g.lineTo(x, y + r); g.quadraticCurveTo(x, y, x + r, y); g.closePath();
  }

  RLDemo.register('ch01-rl-loop-credit', (ctx) => {
    const { el } = ctx;
    let rewardMode = 'sparse';
    let slip = false;
    let gamma = 0.90;
    let seed = 11;
    let rnd = ctx.rng(seed);
    let state = 0;
    let hist = [];
    let autoPolicy = null;

    const modeSeg = ctx.segmented(
      [['sparse', '仅终点稀疏奖励（+4）'], ['hack', '非势差进展奖励（右 +1 / 左 0）']],
      rewardMode,
      (v) => { rewardMode = v; resetEpisode(); },
      '奖励设计',
    );
    const slipChk = ctx.checkbox('开启打滑噪声（25% 反向）', slip, (v) => { slip = v; resetEpisode(); });
    const gammaSl = ctx.slider({
      label: '折扣 γ', min: 0.50, max: 0.99, step: 0.01, value: gamma,
      format: (x) => num(x, 2),
      oninput: (x) => { gamma = x; refresh(); },
    });

    const leftBtn = ctx.button('← 左移', () => { auto.stop(); takeAction(-1); });
    const rightBtn = ctx.button('→ 右移', () => { auto.stop(); takeAction(1); }, true);
    const demoDirectBtn = ctx.button('演示：直奔终点', () => startDemo('direct'));
    const demoHackBtn = ctx.button('演示：往返循环', () => startDemo('cycle'));
    const resetBtn = ctx.button('重置回合', () => { seed += 1; resetEpisode(); });

    let acc = 0;
    const auto = ctx.loop((dt) => {
      acc += dt;
      const gap = ctx.reduced() ? 0.55 : 0.28;
      if (acc < gap) return true;
      acc = 0;
      if (state === GOAL || hist.length >= 16) return false;
      let a = 1;
      if (autoPolicy === 'cycle') {
        a = state < 2 ? 1 : state === 2 ? -1 : 1;
        if (state === 1 && hist.length >= 2) a = 1;
        if (state === 2) a = -1;
      }
      takeAction(a);
      return state !== GOAL && hist.length < 16;
    });
    auto.onstop = () => { autoPolicy = null; };

    function startDemo(kind) {
      auto.stop();
      resetEpisode();
      autoPolicy = kind;
      auto.start();
    }

    function takeAction(a) {
      if (state === GOAL) return;
      const tr = stepEnv(state, a, rewardMode, slip, rnd);
      hist.push(tr);
      state = tr.sNext;
      refresh();
    }

    function resetEpisode() {
      auto.stop();
      rnd = ctx.rng(seed);
      state = 0;
      hist = [];
      refresh();
    }

    const visBox = el('div');
    const read = ctx.readout();
    const stepsBox = ctx.steps('交互轨迹与延迟信用记录');

    ctx.stage.append(
      ctx.row(modeSeg.node, slipChk.node),
      ctx.row(gammaSl.node),
      visBox,
      ctx.row(leftBtn, rightBtn, demoDirectBtn, demoHackBtn, resetBtn),
      read,
      stepsBox.node,
    );

    ctx.canvas({
      parent: visBox, aspect: 0.44, maxHeight: 280, minHeight: 210, label: '智能体–环境交互走廊与闭环',
      draw(g, w, h) {
        const C = ctx.colors();
        const padX = 24, nCells = 5;
        const cellW = Math.min(110, (w - padX * 2) / nCells);
        const totalW = cellW * nCells;
        const ox = (w - totalW) / 2;
        const trackY = h * 0.46;
        const cellH = Math.min(64, h * 0.28);

        // 顶部状态：Agent <-> Environment 闭环指示
        const last = hist[hist.length - 1];
        const topY = 18;
        g.font = ctx.font(12, 600);
        g.textAlign = 'center';
        g.textBaseline = 'middle';
        const pillW = Math.min(168, w * 0.34), pillH = 28;
        const ax = w * 0.24, ex = w * 0.76;

        // Agent box
        g.fillStyle = C.accentSoft;
        g.strokeStyle = C.accent;
        g.lineWidth = 1.6;
        rrect(g, ax - pillW / 2, topY, pillW, pillH, 6); g.fill(); g.stroke();
        g.fillStyle = C.ink;
        g.fillText('智能体（Agent）', ax, topY + pillH / 2);

        // Environment box
        g.fillStyle = C.tint;
        g.strokeStyle = C.rule;
        g.lineWidth = 1.4;
        rrect(g, ex - pillW / 2, topY, pillW, pillH, 6); g.fill(); g.stroke();
        g.fillStyle = C.ink;
        g.fillText('环境（Environment）', ex, topY + pillH / 2);

        // Arrows between Agent and Environment
        const x1 = ax + pillW / 2 + 6, x2 = ex - pillW / 2 - 6;
        const yUp = topY + 8, yDn = topY + pillH - 8;
        g.strokeStyle = C.accent; g.fillStyle = C.accent; g.lineWidth = 1.5;
        g.beginPath(); g.moveTo(x1, yUp); g.lineTo(x2 - 5, yUp); g.stroke();
        g.beginPath(); g.moveTo(x2, yUp); g.lineTo(x2 - 7, yUp - 3.5); g.lineTo(x2 - 7, yUp + 3.5); g.closePath(); g.fill();

        const rCol = last && last.r > 0 ? C.series[1] : C.muted;
        g.strokeStyle = rCol; g.fillStyle = rCol; g.lineWidth = 1.5;
        g.beginPath(); g.moveTo(x2, yDn); g.lineTo(x1 + 5, yDn); g.stroke();
        g.beginPath(); g.moveTo(x1, yDn); g.lineTo(x1 + 7, yDn - 3.5); g.lineTo(x1 + 7, yDn + 3.5); g.closePath(); g.fill();

        g.font = ctx.font(11, 600, true);
        g.fillStyle = C.accent;
        g.textBaseline = 'bottom';
        const actLabel = last ? `A${sub(hist.length - 1)} = ${last.a > 0 ? '→' : '←'}${last.slipped ? ' (打滑)' : ''}` : 'Aₜ';
        g.fillText(actLabel, (x1 + x2) / 2, yUp - 2);
        g.fillStyle = rCol;
        g.textBaseline = 'top';
        const fbLabel = last ? `R${sub(hist.length)} = +${last.r}, S${sub(hist.length)} = ${last.sNext}` : 'Rₜ₊₁, Sₜ₊₁';
        g.fillText(fbLabel, (x1 + x2) / 2, yDn + 3);

        // 5-cell corridor
        for (let i = 0; i < nCells; i++) {
          const x = ox + i * cellW;
          const isGoal = i === GOAL;
          const isCur = i === state;
          g.fillStyle = isGoal ? C.accentSoft : isCur ? C.tint : C.surface;
          g.strokeStyle = isCur ? C.accent : isGoal ? C.accent : C.rule;
          g.lineWidth = isCur ? 2.2 : 1.2;
          rrect(g, x + 3, trackY, cellW - 6, cellH, 7); g.fill(); g.stroke();

          g.fillStyle = C.muted;
          g.font = ctx.font(11, 600);
          g.textAlign = 'left';
          g.textBaseline = 'top';
          g.fillText(isGoal ? 's=4 终点' : `s=${i}`, x + 9, trackY + 6);

          if (isGoal) {
            g.fillStyle = C.accent;
            g.font = ctx.font(13, 700, true);
            g.textAlign = 'center';
            g.textBaseline = 'middle';
            g.fillText(rewardMode === 'sparse' ? '+4' : '+1 终', x + cellW / 2, trackY + cellH * 0.62);
          }

          if (isCur) {
            const cx = x + cellW / 2, cy = trackY + cellH * 0.60;
            g.fillStyle = C.accent;
            g.beginPath(); g.arc(cx, cy, 12, 0, Math.PI * 2); g.fill();
            g.fillStyle = C.bg;
            g.font = ctx.font(11, 700);
            g.textAlign = 'center';
            g.textBaseline = 'middle';
            g.fillText('体', cx, cy + 0.5);
          }
        }

        // Non-potential shaping arc hints
        if (rewardMode === 'hack') {
          g.font = ctx.font(10.5, 600);
          g.textAlign = 'center';
          for (let i = 0; i < GOAL; i++) {
            const xMid = ox + (i + 1) * cellW;
            g.fillStyle = C.series[1];
            g.textBaseline = 'bottom';
            g.fillText('→ +1', xMid, trackY - 4);
            g.fillStyle = C.muted;
            g.textBaseline = 'top';
            g.fillText('← 0', xMid, trackY + cellH + 5);
          }
        }

        // Bottom credit strip: per-step γ^k R_{k+1} bars
        const barTop = trackY + cellH + 26;
        const barH = Math.max(24, h - barTop - 16);
        g.font = ctx.font(11);
        g.fillStyle = C.muted;
        g.textAlign = 'left';
        g.textBaseline = 'top';
        g.fillText('各步对 G₀ 的折现贡献 γᵏRₖ₊₁：', ox, barTop);
        if (hist.length > 0) {
          const bw = Math.min(28, (totalW - 150) / Math.max(hist.length, 6));
          const sx = ox + 152;
          for (let k = 0; k < hist.length; k++) {
            const contrib = (gamma ** k) * hist[k].r;
            const frac = Math.min(1, contrib / GOAL_REWARD);
            const bx = sx + k * (bw + 3);
            g.fillStyle = C.line;
            g.fillRect(bx, barTop + 2, bw, barH - 4);
            if (contrib > 0) {
              const fh = Math.max(3, (barH - 4) * frac);
              g.fillStyle = rewardMode === 'hack' && state !== GOAL && hist.length >= 6 ? C.series[2] : C.series[1];
              g.fillRect(bx, barTop + barH - 2 - fh, bw, fh);
            }
            g.fillStyle = C.muted;
            g.font = ctx.font(9.5, 400, true);
            g.textAlign = 'center';
            g.textBaseline = 'bottom';
            g.fillText(String(k + 1), bx + bw / 2, barTop + barH + 10);
          }
        }
      },
    });
    visBox.append(ctx.legend([
      ['var(--accent)', '智能体动作与终点'],
      ['var(--d2)', '单步折现贡献 γᵏRₖ₊₁'],
      ['var(--d3)', '正回报循环警示（非势差陷阱）'],
    ]));

    function refresh() {
      const { g0, raw } = calcReturn(hist, gamma);
      const directBenchmark = rewardMode === 'sparse'
        ? (gamma ** 3) * GOAL_REWARD
        : (1 + gamma + gamma ** 2 + (gamma ** 3) * 2);
      const isHacking = rewardMode === 'hack' && state !== GOAL && g0 > directBenchmark + 1e-6;
      read.innerHTML =
        `当前步数 <b>t = ${hist.length}</b>　状态 <b>S<sub>${hist.length}</sub> = ${state}</b>${state === GOAL ? '（已达终点）' : ''}　` +
        `累计折扣回报 G<sub>0</sub> = <b>${num(g0, 3)}</b>（未折扣和 ${num(raw, 1)}）` +
        `<br>直奔终点基准（4 步无滑）：G<sub>0</sub> = <b>${num(directBenchmark, 3)}</b>` +
        (isHacking
          ? `　<b style="color:var(--d3)">已触发奖励规避陷阱：永不到达终点反而超过直奔终点回报。</b>`
          : rewardMode === 'sparse'
            ? '　<span class="demo-note">前 3 步奖励全为 0，必须等到第 4 步到达终点才出现 +4，这就是延迟信用分配。</span>'
            : '　<span class="demo-note">试试在 s=1 与 s=2 之间反复左右移动，或点击“演示：往返循环”。</span>');

      const lines = [];
      if (hist.length === 0) {
        lines.push(['点击“→ 右移”或预设演示按钮，逐步观察 $(S_t, A_t, R_{t+1}, S_{t+1})$ 转移记录。', null]);
      } else {
        const shown = hist.slice(-5);
        const offset = hist.length - shown.length;
        if (offset > 0) lines.push([`（前 ${offset} 步记录从略，均已计入 $G_0$）`, null]);
        shown.forEach((tr, idx) => {
          const k = offset + idx;
          const c = (gamma ** k) * tr.r;
          lines.push([
            `第 ${k + 1} 步${tr.slipped ? '（打滑反向）' : ''}`,
            { html: ctx.m(`(S_${k}=${tr.s}, A_${k}=${tr.a > 0 ? '→' : '←'}) → (R_${k + 1}=+${tr.r}, S_${k + 1}=${tr.sNext})`) + `　折现贡献 ${ctx.m(`γ^{${k}}R_{${k + 1}} = `)}<b>${num(c, 3)}</b>` },
          ]);
        });
        lines.push(['当前总回报', { html: ctx.m(`G_0 = Σ_{k=0}^{${hist.length - 1}} γ^k R_{k+1} = `) + `<b>${num(g0, 3)}</b>` }]);
      }
      stepsBox.set(lines, `交互轨迹与延迟信用记录（共 ${hist.length} 步）`);
      ctx.redraw();
    }

    refresh();
  });
})();
