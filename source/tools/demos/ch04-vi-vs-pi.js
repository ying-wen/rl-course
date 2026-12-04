/* 第 4 章：策略迭代（PI）与价值迭代（VI）在泥地网格上的并排对照。
 * 复用课程 3×3 泥地模型（S1–S7, G, 中间墙, S4 打滑 p_slip），逐轮同步比较：
 *   左侧 PI：每轮外层改进前做若干步内层策略评价扫掠；
 *   右侧 VI：每轮做一步 Bellman 最优扫掠；
 *   下方对数残差图：log₁₀ Δ_k、理论收缩上界 γ^k Δ₀ 与贪心损失上界 2γθ/(1−γ)。 */
(() => {
  'use strict';

  const POS = { S1: [0, 0], S2: [1, 0], G: [2, 0], S3: [0, 1], S4: [2, 1], S5: [0, 2], S6: [1, 2], S7: [2, 2] };
  const AT = {};
  for (const [s, xy] of Object.entries(POS)) AT[xy.join()] = s;
  const STATES = ['S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7'];
  const ACTS = [['up', 0, -1, '↑'], ['right', 1, 0, '→'], ['down', 0, 1, '↓'], ['left', -1, 0, '←']];
  const PI0 = { S1: 1, S2: 1, S3: 0, S4: 0, S5: 0, S6: 3, S7: 0 };

  function makeModel(gamma, slip) {
    function outcomes(s, a) {
      const [x, y] = POS[s], [, dx, dy] = ACTS[a];
      const nxt = AT[[x + dx, y + dy].join()] || s;
      const move = [s === 'S4' ? 1 - slip : 1, nxt, nxt === 'G' ? 1 : 0];
      return s === 'S4' ? [[slip, s, 0], move] : [move];
    }
    const q = (V, s, a) => outcomes(s, a).reduce((acc, [p, n, r]) => acc + p * (r + gamma * (n === 'G' ? 0 : V[n])), 0);
    function exactOptimal() {
      let V = Object.fromEntries(STATES.map((s) => [s, 0]));
      for (let i = 0; i < 4000; i++) {
        const W = Object.fromEntries(STATES.map((s) => [s, Math.max(...ACTS.map((_, a) => q(V, s, a)))]));
        const d = Math.max(...STATES.map((s) => Math.abs(W[s] - V[s])));
        V = W;
        if (d < 1e-13) break;
      }
      return V;
    }
    function exactPolicy(pi) {
      let V = Object.fromEntries(STATES.map((s) => [s, 0]));
      for (let i = 0; i < 4000; i++) {
        const W = Object.fromEntries(STATES.map((s) => [s, q(V, s, pi[s])]));
        const d = Math.max(...STATES.map((s) => Math.abs(W[s] - V[s])));
        V = W;
        if (d < 1e-13) break;
      }
      return V;
    }
    return { q, exactOptimal, exactPolicy };
  }

  RLDemo.register('ch04-vi-vs-pi', (ctx) => {
    const { el, fmt } = ctx;
    let gamma = 0.90, slip = 0.90, theta = 1e-3, piEvalCap = 8;
    let M, vStar;
    // PI state
    let piV, piPi, piSweeps, piOuter, piPhase, piStable, piHist, piErrHist, piInnerCount;
    // VI state
    let viV, viSweeps, viHist, viErrHist;

    const gSl = ctx.slider({ label: 'γ', min: 0.60, max: 0.96, step: 0.01, value: gamma, format: (x) => x.toFixed(2), oninput: (x) => { gamma = x; reset(); } });
    const sSl = ctx.slider({ label: '打滑 p', min: 0.0, max: 0.95, step: 0.05, value: slip, format: (x) => x.toFixed(2), oninput: (x) => { slip = x; reset(); } });
    const tSeg = ctx.segmented([[1e-2, 'θ = 10⁻²'], [1e-3, 'θ = 10⁻³'], [1e-4, 'θ = 10⁻⁴']], theta, (v) => { theta = v; reset(); }, '停止阈值');
    const stepBtn = ctx.button('同步扫掠一步', () => { auto.stop(); stepBoth(); refresh(); }, true);
    const autoBtn = ctx.button('连续播放', () => (auto.running ? auto.stop() : auto.start()));
    const resetBtn = ctx.button('清零重置', () => reset());

    let acc = 0;
    const auto = ctx.loop((dt) => {
      acc += dt;
      if (acc < (ctx.reduced() ? 0.45 : 0.18)) return true;
      acc = 0;
      stepBoth();
      refresh();
      const viDone = viHist.length > 0 && viHist[viHist.length - 1] < theta * 0.1;
      return !(piStable && viDone) && viSweeps < 120;
    });
    const _start = auto.start;
    auto.start = () => { autoBtn.textContent = '暂停'; acc = 0; _start(); };
    auto.onstop = () => { autoBtn.textContent = '连续播放'; };

    function reset() {
      auto.stop();
      M = makeModel(gamma, slip);
      vStar = M.exactOptimal();
      piV = Object.fromEntries(STATES.map((s) => [s, 0]));
      piPi = { ...PI0 };
      piSweeps = 0; piOuter = 0; piPhase = 'eval'; piStable = false; piInnerCount = 0;
      piHist = []; piErrHist = [];
      viV = Object.fromEntries(STATES.map((s) => [s, 0]));
      viSweeps = 0; viHist = []; viErrHist = [];
      refresh();
    }

    function stepPI() {
      if (piStable) return;
      // 一次 Bellman 评价扫掠；达到内层上限或误差 < θ 时执行一次贪心策略改进
      const W = {};
      for (const s of STATES) W[s] = M.q(piV, s, piPi[s]);
      const d = Math.max(...STATES.map((s) => Math.abs(W[s] - piV[s])));
      piV = W;
      piSweeps += 1;
      piInnerCount += 1;
      piHist.push(d);
      piErrHist.push(Math.max(...STATES.map((s) => Math.abs(piV[s] - vStar[s]))));
      if (d < theta || piInnerCount >= piEvalCap) {
        let changed = false;
        const nextPi = { ...piPi };
        for (const s of STATES) {
          const qs = ACTS.map((_, a) => M.q(piV, s, a));
          const best = Math.max(...qs);
          if (qs[piPi[s]] < best - 1e-10) {
            nextPi[s] = qs.findIndex((v) => v >= best - 1e-10);
            changed = true;
          }
        }
        piPi = nextPi;
        piOuter += 1;
        piInnerCount = 0;
        piPhase = changed ? 'improved' : 'stable';
        if (!changed && d < theta) piStable = true;
      } else {
        piPhase = 'eval';
      }
    }

    function stepVI() {
      const W = {};
      for (const s of STATES) W[s] = Math.max(...ACTS.map((_, a) => M.q(viV, s, a)));
      const d = Math.max(...STATES.map((s) => Math.abs(W[s] - viV[s])));
      viV = W;
      viSweeps += 1;
      viHist.push(d);
      viErrHist.push(Math.max(...STATES.map((s) => Math.abs(viV[s] - vStar[s]))));
    }

    function stepBoth() {
      stepPI();
      stepVI();
    }

    const piBox = el('div'), viBox = el('div'), chartBox = el('div');
    const read = ctx.readout();
    const stepsBox = ctx.steps('收敛速度与贪心次优损失上界对照');
    ctx.stage.append(
      ctx.row(gSl.node, sSl.node),
      ctx.row(tSeg.node, stepBtn, autoBtn, resetBtn),
      el('div', { class: 'demo-grid2' }, piBox, viBox),
      chartBox,
      read,
      stepsBox.node,
    );

    function drawGrid(G, w, h, V, title, isPI) {
      const C = ctx.colors();
      const topH = 22, n = 3;
      const size = Math.min(w - 8, h - topH - 4), cs = size / n, ox = (w - size) / 2;
      const vmax = Math.max(1e-9, ...STATES.map((s) => vStar[s]));
      G.fillStyle = isPI ? C.series[1] : C.accent;
      G.font = ctx.font(12.5, 700);
      G.textAlign = 'center';
      G.textBaseline = 'middle';
      G.fillText(title, w / 2, topH / 2);

      for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
        const s = AT[[x, y].join()], X = ox + x * cs, Y = topH + y * cs;
        if (!s) {
          G.fillStyle = ctx.mix(C.bg, C.ink, 0.40);
          G.fillRect(X + 1, Y + 1, cs - 2, cs - 2);
          continue;
        }
        const tone = isPI ? C.series[1] : C.accent;
        G.fillStyle = s === 'G' ? C.accentSoft : ctx.mix(C.bg, tone, 0.06 + 0.48 * Math.max(0, V[s]) / vmax);
        G.fillRect(X + 1, Y + 1, cs - 2, cs - 2);
        if (s === 'S4') {
          G.strokeStyle = C.series[1]; G.lineWidth = 2.5; G.strokeRect(X + 2, Y + 2, cs - 4, cs - 4);
        } else {
          G.strokeStyle = C.line; G.lineWidth = 1; G.strokeRect(X + 1, Y + 1, cs - 2, cs - 2);
        }
        G.fillStyle = C.muted; G.font = ctx.font(cs * 0.13); G.textAlign = 'left'; G.textBaseline = 'top';
        G.fillText(s === 'S4' ? 'S4 泥' : s, X + 5, Y + 4);
        G.textAlign = 'center'; G.textBaseline = 'middle';
        if (s === 'G') {
          G.fillStyle = C.ink; G.font = ctx.font(cs * 0.21, 700);
          G.fillText('G +1', X + cs / 2, Y + cs / 2);
          continue;
        }
        G.fillStyle = C.ink; G.font = ctx.font(cs * 0.19, 600, true);
        G.fillText(V[s].toFixed(3), X + cs / 2, Y + cs * 0.48);

        let arrows;
        if (isPI) {
          arrows = [piPi[s]];
        } else {
          const qs = ACTS.map((_, a) => M.q(V, s, a)), best = Math.max(...qs);
          arrows = ACTS.map((_, a) => a).filter((a) => qs[a] > best - 1e-9);
        }
        G.fillStyle = isPI ? C.series[1] : C.accent;
        G.font = ctx.font(cs * 0.21, 700);
        G.fillText(arrows.map((a) => ACTS[a][3]).join(''), X + cs / 2, Y + cs * 0.80);
      }
    }

    ctx.canvas({
      parent: piBox, aspect: 0.96, maxHeight: 270, minHeight: 210, label: '策略迭代网格',
      draw(G, w, h) { drawGrid(G, w, h, piV, `策略迭代 PI（${piOuter} 次改进 / ${piSweeps} 扫掠）`, true); },
    });
    ctx.canvas({
      parent: viBox, aspect: 0.96, maxHeight: 270, minHeight: 210, label: '价值迭代网格',
      draw(G, w, h) { drawGrid(G, w, h, viV, `价值迭代 VI（${viSweeps} 次扫掠）`, false); },
    });

    ctx.canvas({
      parent: chartBox, aspect: 0.34, maxHeight: 220, minHeight: 170, label: '残差对数曲线与理论收缩界',
      draw(G, w, h) {
        const C = ctx.colors();
        const viData = viHist.map((d, i) => [i + 1, Math.log10(Math.max(d, 1e-10))]);
        const piData = piHist.map((d, i) => [i + 1, Math.log10(Math.max(d, 1e-10))]);
        const xmax = Math.max(15, viHist.length, piHist.length);
        const bound = viData.length
          ? [[1, viData[0][1]], [xmax, viData[0][1] + (xmax - 1) * Math.log10(gamma)]]
          : [];
        ctx.plot(G, w, h, {
          series: [
            { data: bound, color: C.muted, dash: [5, 4], width: 1.3 },
            { data: piData, color: C.series[1], width: 2.0 },
            { data: viData, color: C.accent, width: 2.0 },
          ],
          xmin: 1, xmax, ymin: -7, ymax: 0.2,
          xlabel: '累计 Bellman 扫掠次数 k', ylabel: 'log₁₀ Δₖ',
          hlines: [{ y: Math.log10(theta), color: C.series[2], label: `阈值 θ = ${theta}` }],
          pad: { l: 44, b: 32 },
        });
      },
    });
    chartBox.append(ctx.legend([
      ['var(--d2)', 'PI 扫掠残差 Δₖ'],
      ['var(--accent)', 'VI 扫掠残差 Δₖ'],
      ['var(--muted)', 'γᵏ Δ₀ 理论收缩斜率'],
      ['var(--d3)', '停止阈值 θ'],
    ]));

    function refresh() {
      const viD = viHist.length ? viHist[viHist.length - 1] : null;
      const viErr = Math.max(...STATES.map((s) => Math.abs(viV[s] - vStar[s])));
      const piErr = Math.max(...STATES.map((s) => Math.abs(piV[s] - vStar[s])));
      const greedyBound = (2 * gamma * theta) / (1 - gamma);
      const liveBound = viD != null ? (2 * gamma * viD) / (1 - gamma) : null;
      const viQs7 = ACTS.map((_, a) => M.q(viV, 'S7', a));
      const viS7Act = ACTS[viQs7.indexOf(Math.max(...viQs7))][3];
      const piS7Act = ACTS[piPi.S7][3];

      read.innerHTML =
        `PI：外层改进 <b>${piOuter}</b> 次（累计 ${piSweeps} 扫掠，S7 动作 <b>${piS7Act}</b>，表误差 ${piErr.toExponential(2)}）` +
        `　|　VI：扫掠 <b>${viSweeps}</b> 次（S7 动作 <b>${viS7Act}</b>，表误差 ${viErr.toExponential(2)}）` +
        `<br>停止阈值 θ = ${theta} 保证贪心策略损失上界 2γθ/(1−γ) = <b>${fmt(greedyBound, 4)}</b>` +
        (liveBound != null ? `；当前 VI 残差给出实时上界 <b>${fmt(liveBound, 4)}</b>。` : '。');

      stepsBox.set([
        ['Bellman 收缩因子（每次全表扫掠）', `‖T V_{k+1} − T V_k‖_∞ ≤ γ ‖V_{k+1} − V_k‖_∞，当前 γ = ${gamma.toFixed(2)}`],
        ['阈值停止时的贪心策略次优上界', { html: ctx.m(`‖v_* − v_{π}‖_∞ ≤ 2γθ / (1 − γ) = `) + `<b>${fmt(greedyBound, 4)}</b>` }],
        ['PI 与 VI 的核心区别', `PI 每轮内层评价最多做 ${piEvalCap} 次线性扫掠再贪心改进（外层只需 2–3 次即稳定）；VI 每扫掠一次就同时取 max_a，步步收缩。`],
        ['S7 动作切换观察', `初值策略 π_0 让 S7 向上穿泥地（↑）；随着绕路价值传播回来，PI 与 VI 都会把 S7 切换为向左绕行（←）。`],
      ], '算法对照与理论界');
      ctx.redraw();
    }

    reset();
  });
})();
