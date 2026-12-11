/* 第 18 章：POMDP 信念状态更新与观测混叠消解。
 * 4 格走廊 POMDP：S0（左墙 L）、S1（中廊 M）、S2（中廊 M，唯一目标：采集得 +10）、S3（右墙 R）。
 * S1 与 S2 发出完全相同的观测“中廊”（观测混叠）：
 * - 无记忆反射策略仅读当前观测 o_t，见“中廊”时无法区分 S1 与 S2，要么盲目采集吃罚分、要么来回徘徊；
 * - 贝叶斯信念滤波器按 b̄(s') = Σ_s T(s'|s,a) b_t(s) 与 b_{t+1}(s') ∝ O(o_{t+1}|s') b̄(s') 递推维护后验分布：
 *   即使一步向左后仍见“中廊”，负证据（未撞左墙）也会通过贝叶斯公式将信念迅速集中到 S1，再向右一步精准抵达 S2 采集。 */
(() => {
  'use strict';

  const STATES = [
    { id: 0, name: 'S₀', label: '左墙', obs: 'L', goal: false },
    { id: 1, name: 'S₁', label: '中廊', obs: 'M', goal: false },
    { id: 2, name: 'S₂', label: '中廊★', obs: 'M', goal: true },
    { id: 3, name: 'S₃', label: '右墙', obs: 'R', goal: false },
  ];
  const OBS_NAME = { L: '左墙', M: '中廊', R: '右墙' };
  const ACT_NAME = { left: '向左 ←', right: '向右 →', harvest: '采集 ★' };

  /* 转移概率 T(s' | s, a)：移动时以 1−δ 成功、δ 原地打滑；采集停留在原位。 */
  function transProb(s, a, sNext, slip) {
    if (a === 'harvest') return sNext === s ? 1 : 0;
    const target = a === 'left' ? Math.max(0, s - 1) : Math.min(3, s + 1);
    if (target === s) return sNext === s ? 1 : 0;
    if (sNext === target) return 1 - slip;
    if (sNext === s) return slip;
    return 0;
  }

  /* 观测似然 O(o | s)：准确观测概率 1−ε，其余两个错误观测各 ε/2。 */
  function obsProb(o, s, noise) {
    return STATES[s].obs === o ? 1 - noise : noise / 2;
  }

  /* 一步精确贝叶斯信念更新：返回 { pred, like, norm, post }。 */
  function bayesUpdate(b, a, obs, slip, noise) {
    const pred = [0, 0, 0, 0];
    for (let sp = 0; sp < 4; sp++) {
      let sum = 0;
      for (let s = 0; s < 4; s++) sum += transProb(s, a, sp, slip) * b[s];
      pred[sp] = sum;
    }
    const like = [0, 1, 2, 3].map((sp) => obsProb(obs, sp, noise));
    const unnorm = pred.map((p, sp) => p * like[sp]);
    const norm = unnorm.reduce((acc, x) => acc + x, 0);
    const post = norm > 1e-15 ? unnorm.map((x) => x / norm) : [0.25, 0.25, 0.25, 0.25];
    return { pred, like, norm, post };
  }

  /* 由初始观测 o0 对均匀先验做一步条件化，得到 b0。 */
  function initBelief(obs0, noise) {
    const u = [0, 1, 2, 3].map((s) => 0.25 * obsProb(obs0, s, noise));
    const z = u.reduce((a, b) => a + b, 0);
    return u.map((x) => x / z);
  }

  /* 香农熵 H(b)（以比特计，上限 log₂4 = 2 bits）。 */
  function entropy(b) {
    let h = 0;
    for (const p of b) if (p > 1e-12) h -= p * Math.log2(p);
    return h;
  }

  /* 信念策略：高置信在 S₂ 时采集；知晓在 S₀/S₁ 时向右；知晓在 S₃ 时向左；混叠不确定时先向左定位。 */
  function beliefPolicy(b) {
    if (b[2] >= 0.78) return 'harvest';
    if (b[0] >= 0.65 || (b[1] >= 0.60 && b[1] > b[2])) return 'right';
    if (b[3] >= 0.65) return 'left';
    return 'left';
  }

  /* 无记忆反射策略：只看当前观测 o_t；见左墙向右、见右墙向左、见“中廊”因无法分辨 S₁/S₂ 只能对称随机试探。 */
  function reactivePolicy(obs, rand) {
    if (obs === 'L') return 'right';
    if (obs === 'R') return 'left';
    const u = rand();
    return u < 0.5 ? 'harvest' : (u < 0.75 ? 'left' : 'right');
  }

  /* 环境真实单步演化：移动每步代价 −1；采集为不可逆交付动作——在 S₂ 得 +10，误采其他格扣 −10 并结束本回合。 */
  function envStep(state, action, slip, noise, rand) {
    let nextState = state;
    if (action === 'left') nextState = rand() < slip ? state : Math.max(0, state - 1);
    else if (action === 'right') nextState = rand() < slip ? state : Math.min(3, state + 1);
    const reward = action === 'harvest' ? (state === 2 ? 10 : -10) : -1;
    const done = action === 'harvest';
    const trueObs = STATES[nextState].obs;
    const others = ['L', 'M', 'R'].filter((x) => x !== trueObs);
    const u = rand();
    const obs = u < 1 - noise ? trueObs : (u < 1 - noise / 2 ? others[0] : others[1]);
    return { nextState, obs, reward, done };
  }

  /* 批量蒙特卡洛对比：同一批随机种子上评估信念策略 vs 无记忆反射策略的平均回合回报（最多 12 步）。 */
  function benchmarkPolicies(slip, noise, episodes = 60, rngFn) {
    const R = rngFn(1818);
    let sumB = 0, sumR = 0, succB = 0, succR = 0;
    for (let ep = 0; ep < episodes; ep++) {
      const start = ep % 2 === 0 ? 1 : 2;
      /* 1) 贝叶斯信念策略 */
      let s = start, o = 'M', b = initBelief(o, noise), ret = 0, ok = false;
      for (let t = 0; t < 12; t++) {
        const a = beliefPolicy(b);
        const st = envStep(s, a, slip, noise, R);
        ret += st.reward; s = st.nextState; o = st.obs;
        b = bayesUpdate(b, a, o, slip, noise).post;
        if (st.done) { ok = st.reward > 0; break; }
      }
      sumB += ret; if (ok) succB++;
      /* 2) 无记忆反射策略 */
      s = start; o = 'M'; ret = 0; ok = false;
      for (let t = 0; t < 12; t++) {
        const a = reactivePolicy(o, R);
        const st = envStep(s, a, slip, noise, R);
        ret += st.reward; s = st.nextState; o = st.obs;
        if (st.done) { ok = st.reward > 0; break; }
      }
      sumR += ret; if (ok) succR++;
    }
    return {
      beliefMean: sumB / episodes,
      reactiveMean: sumR / episodes,
      beliefSucc: succB / episodes,
      reactiveSucc: succR / episodes,
    };
  }

  const model = { STATES, OBS_NAME, ACT_NAME, transProb, obsProb, bayesUpdate, initBelief, entropy, beliefPolicy, reactivePolicy, envStep, benchmarkPolicies };
  if (typeof module === 'object' && module.exports) module.exports = model;
  if (typeof window === 'undefined' || !window.RLDemo) return;

  const num = (x, d = 3) => {
    let s = (Math.abs(x) < 1e-12 ? 0 : x).toFixed(d);
    if (s.includes('.')) s = s.replace(/0+$/, '').replace(/\.$/, '');
    return s.replace(/^(-?)0\./, '$1.').replace('-', '−');
  };

  window.RLDemo.register('ch18-belief-pomdp', (ctx) => {
    const { el } = ctx;
    let slip = 0.05, noise = 0.05, hideTrue = false, epSeed = 18;
    let R = ctx.rng(epSeed);
    let trueState = 2, lastObs = 'M', belief = initBelief('M', noise);
    let predBelief = belief.slice(), totalRet = 0, stepNum = 0, finished = false;
    let lastLog = null, entHist = [[0, entropy(belief)]];

    function resetEpisode(nextSeed = false) {
      if (nextSeed) epSeed += 1;
      R = ctx.rng(epSeed);
      trueState = R() < 0.5 ? 1 : 2; // 隐含起点位于混叠对 S₁ 或 S₂
      lastObs = 'M';
      belief = initBelief(lastObs, noise);
      predBelief = belief.slice();
      totalRet = 0; stepNum = 0; finished = false; lastLog = null;
      entHist = [[0, entropy(belief)]];
      update();
    }

    function takeAction(action) {
      if (finished) resetEpisode(true);
      const prevB = belief.slice();
      const prevS = trueState;
      const st = envStep(trueState, action, slip, noise, R);
      const upd = bayesUpdate(prevB, action, st.obs, slip, noise);
      trueState = st.nextState;
      lastObs = st.obs;
      predBelief = upd.pred;
      belief = upd.post;
      totalRet += st.reward;
      stepNum += 1;
      finished = st.done;
      entHist.push([stepNum, entropy(belief)]);
      lastLog = { prevS, action, st, prevB, upd };
      update();
    }

    const bL = ctx.button('向左 ←', () => takeAction('left'));
    const bR = ctx.button('向右 →', () => takeAction('right'));
    const bH = ctx.button('采集 ★（S₂ 得 +10，误采 −10）', () => takeAction('harvest'));
    const bAuto = ctx.button('信念最优一步', () => takeAction(beliefPolicy(belief)), true);
    const bReset = ctx.button('新回合', () => resetEpisode(true));

    const slipSl = ctx.slider({ label: '打滑率 δ', min: 0.00, max: 0.25, step: 0.01, value: slip, format: (v) => num(v, 2), oninput: (v) => { slip = v; update(); } });
    const noiseSl = ctx.slider({ label: '观测噪声 ε', min: 0.00, max: 0.20, step: 0.01, value: noise, format: (v) => num(v, 2), oninput: (v) => { noise = v; update(); } });
    const hideChk = ctx.checkbox('隐藏真实位置（盲走视角）', hideTrue, (c) => { hideTrue = c; ctx.redraw(); });

    const topPane = el('div'), leftPane = el('div'), rightPane = el('div');
    const grid = el('div', { class: 'demo-grid2' }, leftPane, rightPane);
    const read = ctx.readout();
    const box = ctx.steps('贝叶斯信念更新过程');

    ctx.stage.append(
      ctx.row(bL, bR, bH, bAuto, bReset),
      ctx.row(slipSl.node, noiseSl.node, hideChk.node),
      topPane,
      ctx.legend([
        ['var(--d1)', ['后验信念 b', el('sub', { text: 't+1' }), '(s)']],
        ['var(--muted)', '转移预测 b̄(s)（浅柱）'],
        ['var(--d2)', '观测混叠对（S₁ 与 S₂ 同见“中廊”）'],
        ['var(--d4)', '目标采集格 S₂'],
      ]),
      read,
      grid
    );
    rightPane.append(box.node);

    /* 上图：4 格走廊地图 + 混叠括号 + 每格正下方的预测/后验信念柱状图。 */
    ctx.canvas({
      parent: topPane, aspect: 0.34, maxHeight: 245, minHeight: 195,
      label: '四格观测混叠走廊与实时贝叶斯信念分布柱状图',
      draw(g, w, h) {
        const Cc = ctx.colors();
        const L = 18, Rpad = 18, gap = 10;
        const cw = (w - L - Rpad - 3 * gap) / 4;
        const cellY = 28, cellH = 54;
        /* 混叠顶括号（覆盖 S₁ 与 S₂） */
        const x1 = L + cw + gap, x2 = L + 3 * cw + 2 * gap;
        g.strokeStyle = Cc.series[1]; g.lineWidth = 1.4;
        g.beginPath(); g.moveTo(x1 + 4, cellY - 5); g.lineTo(x1 + 4, cellY - 12); g.lineTo(x2 - 4, cellY - 12); g.lineTo(x2 - 4, cellY - 5); g.stroke();
        g.fillStyle = Cc.series[1]; g.font = ctx.font(11, 600); g.textAlign = 'center'; g.textBaseline = 'bottom';
        g.fillText('观测混叠：S₁ 与 S₂ 均观测为“中廊”', (x1 + x2) / 2, cellY - 13);

        const barTop = cellY + cellH + 18, barH = Math.max(46, h - barTop - 24);
        STATES.forEach((st, i) => {
          const x = L + i * (cw + gap);
          const isTrue = !hideTrue && i === trueState;
          /* 走廊格框 */
          g.fillStyle = st.goal ? ctx.mix(Cc.bg, Cc.series[3], 0.08) : Cc.bg;
          g.fillRect(x, cellY, cw, cellH);
          g.strokeStyle = isTrue ? Cc.accent : (st.obs === 'M' ? Cc.series[1] : Cc.rule);
          g.lineWidth = isTrue ? 2.4 : 1.2;
          g.strokeRect(x, cellY, cw, cellH);
          g.fillStyle = Cc.ink; g.font = ctx.font(12, 700); g.textAlign = 'left'; g.textBaseline = 'top';
          g.fillText(st.name, x + 7, cellY + 6);
          g.fillStyle = st.goal ? Cc.series[3] : Cc.muted; g.font = ctx.font(10.5, st.goal ? 600 : 400); g.textAlign = 'right';
          g.fillText(st.label, x + cw - 7, cellY + 7);
          if (isTrue) {
            g.fillStyle = Cc.accent; g.beginPath(); g.arc(x + cw / 2, cellY + cellH - 15, 7, 0, 2 * Math.PI); g.fill();
            g.fillStyle = Cc.bg; g.font = ctx.font(9.5, 700); g.textAlign = 'center'; g.textBaseline = 'middle';
            g.fillText('我', x + cw / 2, cellY + cellH - 14.5);
          } else if (hideTrue && i === 1) {
            g.fillStyle = Cc.muted; g.font = ctx.font(10); g.textAlign = 'center'; g.textBaseline = 'middle';
            g.fillText('位置隐藏', x + cw + gap / 2, cellY + cellH - 14);
          }

          /* 信念柱状图：左浅柱为预测 b̄，右主柱为后验 b */
          g.strokeStyle = Cc.line; g.lineWidth = 1;
          g.beginPath(); g.moveTo(x, barTop + barH); g.lineTo(x + cw, barTop + barH); g.stroke();
          const bw = Math.min(24, cw * 0.32), cx = x + cw / 2;
          const hp = Math.max(1, predBelief[i] * barH);
          const hb = Math.max(1, belief[i] * barH);
          g.fillStyle = Cc.muted; g.globalAlpha = 0.35;
          g.fillRect(cx - bw - 2, barTop + barH - hp, bw, hp);
          g.globalAlpha = 1;
          g.fillStyle = st.goal ? Cc.series[3] : Cc.series[0];
          g.fillRect(cx + 2, barTop + barH - hb, bw, hb);
          g.fillStyle = Cc.ink; g.font = ctx.font(11, 600, true); g.textAlign = 'center'; g.textBaseline = 'bottom';
          g.fillText(`b=${num(belief[i], 2)}`, cx + 2 + bw / 2, barTop + barH - hb - 2);
          g.fillStyle = Cc.muted; g.font = ctx.font(10); g.textBaseline = 'top';
          g.fillText(`P(o|${st.name})=${num(obsProb(lastObs, i, noise), 2)}`, cx, barTop + barH + 5);
        });
      },
    });

    /* 左下图：信念熵 H(b_t) 下降曲线 + 右侧 60 回合平均回报条（信念策略 vs 无记忆反射策略）。 */
    ctx.canvas({
      parent: leftPane, aspect: 0.72, maxHeight: 270, minHeight: 205,
      label: '信念熵随步数下降，以及贝叶斯信念策略与无记忆反射策略的 60 回合回报对照',
      draw(g, w, h) {
        const Cc = ctx.colors();
        const splitX = Math.round(w * 0.58);
        const maxT = Math.max(6, stepNum);
        ctx.plot(g, splitX, h, {
          series: [{ data: entHist, color: Cc.series[0], width: 2.2 }],
          xmin: 0, xmax: maxT, ymin: 0, ymax: 1.5,
          xlabel: '步数 t', ylabel: '信念熵 H(b) (bit)', xticks: 4, yticks: 3,
          hlines: [{ y: 1.0, color: Cc.series[1], label: '二态混叠 1 bit' }],
          pad: { l: 42, r: 8, t: 22, b: 28 },
        });
        g.fillStyle = Cc.soft; g.font = ctx.font(11, 600); g.textAlign = 'left'; g.textBaseline = 'top';
        g.fillText('信念熵变化', 44, 3);

        /* 右小半：60 回合蒙特卡洛回报对比 */
        const bm = benchmarkPolicies(slip, noise, 60, ctx.rng);
        const rx = splitX + 12, rw = w - rx - 8, top = 26, bot = h - 34, midY = top + (bot - top) * 0.65;
        g.strokeStyle = Cc.line; g.lineWidth = 1;
        g.beginPath(); g.moveTo(rx, midY); g.lineTo(rx + rw, midY); g.stroke();
        const scale = (bot - top) * 0.55 / 10;
        const bars = [
          { name: '信念策略', val: bm.beliefMean, succ: bm.beliefSucc, col: Cc.series[3] },
          { name: '反射策略', val: bm.reactiveMean, succ: bm.reactiveSucc, col: Cc.series[2] },
        ];
        const bw = Math.min(34, (rw - 24) / 2);
        bars.forEach((item, idx) => {
          const bx = rx + 12 + idx * (bw + 18);
          const bh = item.val * scale;
          g.fillStyle = item.col;
          g.fillRect(bx, bh >= 0 ? midY - bh : midY, bw, Math.max(2, Math.abs(bh)));
          g.fillStyle = Cc.ink; g.font = ctx.font(10.5, 600, true); g.textAlign = 'center';
          g.textBaseline = bh >= 0 ? 'bottom' : 'top';
          g.fillText(num(item.val, 1), bx + bw / 2, bh >= 0 ? midY - bh - 2 : midY - bh + 2);
          g.fillStyle = Cc.muted; g.font = ctx.font(10); g.textBaseline = 'top';
          g.fillText(item.name, bx + bw / 2, bot + 4);
          g.fillText(`成 ${Math.round(item.succ * 100)}%`, bx + bw / 2, bot + 17);
        });
        g.fillStyle = Cc.soft; g.font = ctx.font(11, 600); g.textAlign = 'left'; g.textBaseline = 'top';
        g.fillText('60 回合均值', rx, 3);
      },
    });

    function update() {
      const recAct = beliefPolicy(belief);
      const ent = entropy(belief);
      read.innerHTML = `第 <b>${stepNum}</b> 步　观测 <b>「${OBS_NAME[lastObs]}」</b>　` +
        `信念熵 H(b) = <b>${num(ent, 2)}</b> bit　累计回报 <b>${totalRet > 0 ? '+' : ''}${totalRet}</b>　` +
        (finished
          ? (lastLog && lastLog.st.reward > 0
            ? `<span style="color:var(--d4)"><b>已在 S₂ 精准采集（+10）。</b>点“新回合”或任意动作再试。</span>`
            : `<span style="color:var(--warn)"><b>在 ${STATES[trueState].name} 误采触发罚分（−10）。</b>先定位消歧再采集。</span>`)
          : `信念策略建议：<b>${ACT_NAME[recAct]}</b>（无记忆反射策略见「中廊」只能盲猜）`);

      if (!lastLog) {
        box.set([
          ['初始观测与先验', `观测 o₀ = 「中廊」，由对称先验条件化得 b₀ = (${belief.map((x) => num(x, 2)).join(', ')})`],
          ['混叠困局', 'S₁ 与 S₂ 发出相同观测，单凭 o₀ 无法分辨，信念熵 ≈ 1 bit'],
          ['信息收集动作', '点击「向左 ←」或「信念最优一步」：即使未撞左墙，仍见「中廊」的负证据也会把后验推向 S₁'],
        ], '出发前：观测混叠下的先验信念');
      } else {
        const { action, st, upd } = lastLog;
        const bStr = (arr) => `(${arr.map((x) => num(x, 2)).join(', ')})`;
        box.set([
          [`第 ${stepNum} 步执行 ${ACT_NAME[action]}，获得观测「${OBS_NAME[st.obs]}」`, `奖励 r = ${st.reward > 0 ? '+' : ''}${st.reward}`],
          ['① 转移预测（按动作推进信念）', `b̄(s') = Σ_s T(s'|s,a) b(s) = ${bStr(upd.pred)}`],
          ['② 观测似然与归一化常数', `O(「${OBS_NAME[st.obs]}」|s') = ${bStr(upd.like)}，Z = ${num(upd.norm, 3)}`],
          ['③ 贝叶斯后验更新', `b_{${stepNum}}(s') = O·b̄ / Z = ${bStr(upd.post)}，H = ${num(ent, 2)} bit`],
        ], `第 ${stepNum} 步贝叶斯滤波计算`);
      }
      ctx.redraw();
    }

    resetEpisode(false);
  });
})();
