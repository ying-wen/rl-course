/* 第 24 章：持续学习整体智能体非加性耦合失效与四步排障沙盘（检出 → 定位 → 解耦 → 复测）。
 * 对应 24.4 节“组件相加不等于整体”与“整体智能体耦合的非加性故障排查四步流程”：
 * - 四类持续学习部件参数：特征可塑性 p、表示漂移率 d、模型规划步长 H、写入门控阈值 τ；
 * - 任一轻度缺陷单独开启时，全生命期回报率仅轻微下降（约 −4% 至 −7%）；
 * - 两个以上轻度缺陷耦合时，跨部件耦合（漂移×规划 H²、低可塑×漂移、弱门控误切×漂移）产生显著负交互项
 *   I = Δ_joint − Σ Δ_j < 0，导致全生命期回报率非线性崩塌；
 * - 学习者可按四步流程演练：① 检出（测交互项 I）→ ② 定位（分解耦合通道与误切日志）→
 *   ③ 解耦（隔离写入门控与限制漂移规划深度）→ ④ 复测（独立随机流配对复核）。 */
(() => {
  'use strict';

  const NOMINAL = { p: 0.95, d: 0.05, H: 2, tau: 0.55 };

  /* 四类预设场景：健康基准、单部件轻故障、双轻故障耦合崩塌（默认）。 */
  const PRESETS = {
    healthy: { label: '健康基准', p: 0.95, d: 0.05, H: 2, tau: 0.55 },
    single: { label: '单故障（温和）', p: 0.95, d: 0.42, H: 2, tau: 0.55 },
    coupled: { label: '多轻故障耦合崩塌', p: 0.55, d: 0.42, H: 6, tau: 0.14 },
  };

  /* 计算门控偏离最优区间（~0.55）的误写/漏写代价：τ 过低引发高频误切，τ 过高漏检真实切换。 */
  function gateFault(tau) {
    const tooLow = Math.max(0, 0.50 - tau) / 0.45;  // 弱门控误写（对应第 24 章 B 站误切）
    const tooHigh = Math.max(0, tau - 0.65) / 0.30; // 过严门控漏切
    return { tooLow, tooHigh };
  }

  /* 在 T=200 步（每 50 步一次非平稳切换）上确定性仿真持续学习器的即时回报率与统计量。 */
  function simulate(cfg, opts = {}) {
    const { p, d, H, tau } = cfg;
    const decoupled = !!opts.decoupled;
    const seed = opts.seed || 2401;

    /* 轻量确定性噪声流，确保 ④ 复测可换独立随机流配对检验。 */
    let a = seed >>> 0;
    const rand = () => {
      a = (a + 0x6D2B79F5) >>> 0;
      let t = Math.imul(a ^ (a >>> 15), a | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };

    const gF = gateFault(tau);
    const plastDef = Math.max(0, NOMINAL.p - p);        // 可塑性缺口
    const driftEx = Math.max(0, d - NOMINAL.d);         // 表示漂移超量
    const horEx = Math.max(0, H - NOMINAL.H) / 6;       // 规划步长超量（归一）

    /* 单部件独立主效应（各自单独发生时均为温和损耗 4%–8%） */
    const penP = 0.12 * plastDef;
    const penD = 0.14 * driftEx;
    const penH = 0.06 * horEx;
    const penTau = 0.08 * gF.tooLow + 0.11 * gF.tooHigh;

    /* 三条非加性跨部件耦合通道（解耦后阻断主耦合通路） */
    const cDriftPlan = (decoupled ? 0.12 : 1.0) * (0.58 * driftEx * horEx * (1 + 0.5 * horEx));
    const cPlastDrift = (decoupled ? 0.25 : 1.0) * (0.52 * plastDef * driftEx);
    const cGateDrift = (decoupled ? 0.10 : 1.0) * (0.48 * gF.tooLow * (driftEx + 0.35 * horEx));
    const totalCoupling = cDriftPlan + cPlastDrift + cGateDrift;

    /* 模拟 200 步全生命期轨迹（每 50 步发生一次环境规律切换） */
    const T = 200, series = [];
    let sumR = 0, tailSum = 0;
    for (let t = 0; t < T; t++) {
      const phase = t % 50;
      const regime = Math.floor(t / 50);
      /* 每次切换后需要按可塑性 p 重新适应；低可塑叠加高漂移恢复显著变慢 */
      const adaptRate = 0.10 + 0.16 * p / (1 + (decoupled ? 0.3 : 1.4) * driftEx);
      const transient = (0.20 + 0.25 * gF.tooHigh) * Math.exp(-adaptRate * phase);
      /* 耦合损耗随寿命累积加剧（模拟可塑性与模型误差在后半程滚雪球） */
      const ageFactor = 0.65 + 0.70 * (t / T);
      const baseRate = 0.94 - transient - (penP + penD + penH + penTau) - totalCoupling * ageFactor;
      const noiseAmp = 0.015 + 0.025 * gF.tooLow * (decoupled ? 0.2 : 1.0);
      const r = Math.max(0.05, Math.min(0.98, baseRate + (rand() - 0.5) * 2 * noiseAmp - 0.008 * regime * plastDef));
      sumR += r;
      if (t >= 180) tailSum += r;
      series.push([t + 1, r]);
    }
    const falseSwitches = Math.round(4 + (decoupled ? 0.18 : 1.0) * gF.tooLow * (24 + 52 * driftEx + 12 * horEx));
    return {
      meanRate: sumR / T,
      tailRate: tailSum / 20,
      series,
      falseSwitches,
      channels: { driftPlan: cDriftPlan, plastDrift: cPlastDrift, gateDrift: cGateDrift },
    };
  }

  /* 计算单部件效应 Δ₁..Δ₄、线性加性预测与真实非加性交互项 I = Δ_joint − ΣΔ_j。 */
  function analyzeCoupling(cfg, opts = {}) {
    const seed = opts.seed || 2401;
    const base = simulate(NOMINAL, { seed });
    const joint = simulate(cfg, { seed, decoupled: !!opts.decoupled });
    const onlyP = simulate({ ...NOMINAL, p: cfg.p }, { seed });
    const onlyD = simulate({ ...NOMINAL, d: cfg.d }, { seed });
    const onlyH = simulate({ ...NOMINAL, H: cfg.H }, { seed });
    const onlyT = simulate({ ...NOMINAL, tau: cfg.tau }, { seed });

    const dP = onlyP.meanRate - base.meanRate;
    const dD = onlyD.meanRate - base.meanRate;
    const dH = onlyH.meanRate - base.meanRate;
    const dT = onlyT.meanRate - base.meanRate;
    const sumSingle = dP + dD + dH + dT;
    const dJoint = joint.meanRate - base.meanRate;
    const interaction = dJoint - sumSingle;
    const additiveSeries = base.series.map(([t, r0], i) => {
      const addDelta = (onlyP.series[i][1] - r0) + (onlyD.series[i][1] - r0) + (onlyH.series[i][1] - r0) + (onlyT.series[i][1] - r0);
      return [t, Math.max(0.05, Math.min(0.98, r0 + addDelta))];
    });
    return {
      base, joint, additiveSeries,
      singles: [
        { key: 'p', name: '可塑性 p', delta: dP },
        { key: 'd', name: '漂移率 d', delta: dD },
        { key: 'H', name: '规划步 H', delta: dH },
        { key: 'tau', name: '写入门控 τ', delta: dT },
      ],
      sumSingle, dJoint, interaction,
    };
  }

  const model = { NOMINAL, PRESETS, gateFault, simulate, analyzeCoupling };
  if (typeof module === 'object' && module.exports) module.exports = model;
  if (typeof window === 'undefined' || !window.RLDemo) return;

  const pct = (x, signed = false) => {
    const v = x * 100;
    const s = Math.abs(v).toFixed(1);
    if (signed) return (v > 0.05 ? '+' : v < -0.05 ? '−' : '') + s + '%';
    return s + '%';
  };
  const num = (x, d = 2) => {
    let s = (Math.abs(x) < 1e-12 ? 0 : x).toFixed(d);
    if (s.includes('.')) s = s.replace(/0+$/, '').replace(/\.$/, '');
    return s.replace(/^(-?)0\./, '$1.').replace('-', '−');
  };

  window.RLDemo.register('ch24-agent-loop-coupling', (ctx) => {
    const { el } = ctx;
    let cfg = { p: PRESETS.coupled.p, d: PRESETS.coupled.d, H: PRESETS.coupled.H, tau: PRESETS.coupled.tau };
    let preset = 'coupled';
    let diagStep = 1; // 1=检出, 2=定位, 3=解耦, 4=复测
    let retestSeed = 2409;

    const segPreset = ctx.segmented(
      Object.entries(PRESETS).map(([k, v]) => [k, v.label]),
      preset,
      (v) => {
        preset = v;
        cfg = { p: PRESETS[v].p, d: PRESETS[v].d, H: PRESETS[v].H, tau: PRESETS[v].tau };
        pSl.value = cfg.p; dSl.value = cfg.d; hSl.value = cfg.H; tSl.value = cfg.tau;
        diagStep = 1; segDiag.set(1); update();
      },
      '故障预设'
    );

    const segDiag = ctx.segmented([
      [1, '① 检出'],
      [2, '② 定位'],
      [3, '③ 解耦'],
      [4, '④ 复测'],
    ], diagStep, (v) => {
      diagStep = v;
      if (v === 4) retestSeed += 7;
      update();
    }, '四步排障流程');

    const pSl = ctx.slider({ label: '特征可塑性 p', min: 0.15, max: 1.00, step: 0.05, value: cfg.p, format: (v) => num(v, 2), oninput: (v) => { cfg.p = v; preset = ''; segPreset.set(''); update(); } });
    const dSl = ctx.slider({ label: '表示漂移率 d', min: 0.00, max: 0.70, step: 0.02, value: cfg.d, format: (v) => num(v, 2), oninput: (v) => { cfg.d = v; preset = ''; segPreset.set(''); update(); } });
    const hSl = ctx.slider({ label: '规划步长 H', min: 0, max: 8, step: 1, value: cfg.H, format: String, oninput: (v) => { cfg.H = v; preset = ''; segPreset.set(''); update(); } });
    const tSl = ctx.slider({ label: '写入门控 τ', min: 0.05, max: 0.95, step: 0.03, value: cfg.tau, format: (v) => num(v, 2), oninput: (v) => { cfg.tau = v; preset = ''; segPreset.set(''); update(); } });

    const leftPane = el('div'), rightPane = el('div');
    const grid = el('div', { class: 'demo-grid2' }, leftPane, rightPane);
    const read = ctx.readout();
    const box = ctx.steps('四步排障诊断');

    ctx.stage.append(
      ctx.row(el('span', { class: 'demo-note', text: '场景', style: 'margin:0' }), segPreset.node, el('span', { class: 'demo-note', text: '排障闭环', style: 'margin:0' }), segDiag.node),
      ctx.row(pSl.node, dSl.node),
      ctx.row(hSl.node, tSl.node),
      grid,
      ctx.legend([
        ['var(--muted)', '健康基准'],
        ['var(--d2)', ['线性加性预测（基准+ΣΔ', el('sub', { text: 'j' }), '）']],
        ['var(--d3)', '耦合实测（非加性耦合崩塌）'],
        ['var(--d4)', '③ 解耦 / ④ 独立复测'],
      ]),
      read, box.node
    );

    let anaRaw = null, anaFix = null;

    /* 左画布：全生命期回报率轨迹（标出 3 次规律切换时刻），直观呈现线性预测与耦合崩塌之差。 */
    ctx.canvas({
      parent: leftPane, aspect: 0.74, maxHeight: 285, minHeight: 210,
      label: '全生命期回报率时间轨迹：对比健康基准、线性加性预测、耦合实测与解耦复测曲线',
      draw(g, w, h) {
        const Cc = ctx.colors();
        const series = [
          { data: anaRaw.base.series, color: Cc.muted, width: 1.4, dash: [4, 4] },
          { data: anaRaw.additiveSeries, color: Cc.series[1], width: 1.8, dash: [6, 3] },
          { data: anaRaw.joint.series, color: anaRaw.interaction < -0.05 ? Cc.series[2] : Cc.series[0], width: 2.1 },
        ];
        if (diagStep >= 3 && anaFix) {
          series.push({ data: anaFix.joint.series, color: Cc.series[3], width: 2.3 });
        }
        const ax = ctx.plot(g, w, h, {
          series, xmin: 0, xmax: 200, ymin: 0, ymax: 1.02,
          xlabel: '生命期步数 t（每 50 步切换规律）', ylabel: '瞬时回报率',
          xticks: 4, yticks: 5, pad: { l: 42, t: 20 },
        });
        g.strokeStyle = Cc.faint; g.setLineDash([2, 3]);
        for (const tSw of [50, 100, 150]) {
          g.beginPath(); g.moveTo(ax.X(tSw), ax.P.t); g.lineTo(ax.X(tSw), h - ax.P.b); g.stroke();
        }
        g.setLineDash([]);
        g.fillStyle = Cc.soft; g.font = ctx.font(11.5, 600); g.textAlign = 'left'; g.textBaseline = 'top';
        g.fillText(diagStep >= 3 ? '解耦后生命期回报率显著回升' : '耦合实测远低于线性加性预测', ax.P.l + 4, 3);
      },
    });

    /* 右画布：单部件主效应 Δ₁..Δ₄、加性和 ΣΔ_j、耦合实测 Δ_joint 与交互项 I（② 定位时叠加耦合通道占比）。 */
    ctx.canvas({
      parent: rightPane, aspect: 0.74, maxHeight: 285, minHeight: 210,
      label: '非加性交互项分解柱状图：各单部件效应之和与实际耦合损失之差即耦合交互项 I',
      draw(g, w, h) {
        const Cc = ctx.colors();
        const cur = diagStep >= 3 && anaFix ? anaFix : anaRaw;
        const items = [
          { lab: '可塑', val: cur.singles[0].delta, col: Cc.series[0] },
          { lab: '漂移', val: cur.singles[1].delta, col: Cc.series[0] },
          { lab: '规划', val: cur.singles[2].delta, col: Cc.series[0] },
          { lab: '门控', val: cur.singles[3].delta, col: Cc.series[0] },
          { lab: 'ΣΔ', val: cur.sumSingle, col: Cc.series[1] },
          { lab: '耦合', val: cur.dJoint, col: cur.interaction < -0.05 ? Cc.series[2] : Cc.series[3] },
          { lab: '交互 I', val: cur.interaction, col: cur.interaction < -0.05 ? Cc.series[2] : Cc.series[3] },
        ];
        const L = 40, Rpad = 8, T = 24, B = 36;
        const minV = Math.min(-0.18, ...items.map((x) => x.val)) * 1.18;
        const maxV = Math.max(0.06, ...items.map((x) => x.val)) * 1.25;
        const Y = (v) => T + ((maxV - v) / (maxV - minV)) * (h - T - B);
        g.strokeStyle = Cc.line; g.lineWidth = 1;
        g.beginPath(); g.moveTo(L, Y(0)); g.lineTo(w - Rpad, Y(0)); g.stroke();
        g.fillStyle = Cc.muted; g.font = ctx.font(10); g.textAlign = 'right'; g.textBaseline = 'middle';
        for (const v of [0, -0.1, -0.2, -0.3, -0.4, -0.5]) {
          if (v < minV || v > maxV) continue;
          g.strokeStyle = v === 0 ? Cc.rule : Cc.line;
          g.beginPath(); g.moveTo(L, Y(v)); g.lineTo(w - Rpad, Y(v)); g.stroke();
          g.fillText(`${Math.round(v * 100)}%`, L - 4, Y(v));
        }
        const bw = (w - L - Rpad) / items.length;
        items.forEach((it, idx) => {
          const x = L + idx * bw + bw * 0.16, ww = bw * 0.68;
          const y0 = Y(0), y1 = Y(it.val);
          g.fillStyle = it.col;
          g.fillRect(x, Math.min(y0, y1), ww, Math.max(2, Math.abs(y1 - y0)));
          g.fillStyle = Cc.ink; g.font = ctx.font(9.5, 600, true); g.textAlign = 'center';
          g.textBaseline = it.val >= 0 ? 'bottom' : 'top';
          g.fillText(pct(it.val, true), x + ww / 2, it.val >= 0 ? y1 - 2 : y1 + 2);
          g.fillStyle = idx >= 5 ? Cc.ink : Cc.muted; g.font = ctx.font(10, idx >= 5 ? 600 : 400); g.textBaseline = 'top';
          g.fillText(it.lab, x + ww / 2, h - B + 8);
        });
        g.fillStyle = Cc.soft; g.font = ctx.font(11.5, 600); g.textAlign = 'left'; g.textBaseline = 'top';
        g.fillText(diagStep >= 3 ? '解耦后：交互项 I 趋近零' : '效应分解：交互项 I = Δ耦合 − ΣΔ', L + 2, 3);
      },
    });

    function update() {
      anaRaw = analyzeCoupling(cfg, { seed: 2401, decoupled: false });
      anaFix = analyzeCoupling(cfg, { seed: diagStep === 4 ? retestSeed : 2401, decoupled: true });
      const ch = anaRaw.joint.channels;
      const ranked = [
        ['表示漂移 × 规划步长 H', ch.driftPlan],
        ['低可塑性 × 表示漂移', ch.plastDrift],
        ['弱写入门控 × 漂移/规划', ch.gateDrift],
      ].sort((a, b) => b[1] - a[1]);

      const active = diagStep >= 3 ? anaFix : anaRaw;
      read.innerHTML = `基准回报率 <b>${pct(anaRaw.base.meanRate)}</b>　` +
        `单部件之和 <b>${pct(anaRaw.sumSingle, true)}</b>　` +
        `耦合实测 <b>${pct(anaRaw.joint.meanRate)}</b>（${pct(anaRaw.dJoint, true)}）　` +
        `非加性交互项 I = <b style="color:${active.interaction < -0.05 ? 'var(--warn)' : 'var(--d4)'}">${pct(active.interaction, true)}</b>` +
        (diagStep >= 3 ? `　→ 解耦后回报率升至 <b style="color:var(--d4)">${pct(anaFix.joint.meanRate)}</b>（净恢复 ${pct(anaFix.joint.meanRate - anaRaw.joint.meanRate, true)}）` : '');

      const lines = [];
      if (diagStep === 1) {
        lines.push(['① 检出：并行测单部件与整体耦合', `ΣΔ_j = ${pct(anaRaw.sumSingle, true)}，Δ_{耦合} = ${pct(anaRaw.dJoint, true)}`]);
        lines.push(['计算高阶耦合交互项', `I = Δ_{耦合} − ΣΔ_j = ${pct(anaRaw.interaction, true)}（${anaRaw.interaction < -0.05 ? '存在显著负耦合。' : '近似可加，无严重耦合'}）`]);
        lines.push(['下一步提示', '点「② 定位」查看 3 条跨部件耦合通道占比与误切日志']);
      } else if (diagStep === 2) {
        lines.push(['② 定位：主冲突耦合通道排序', `首因「${ranked[0][0]}」（${pct(-ranked[0][1], true)}），次因「${ranked[1][0]}」（${pct(-ranked[1][1], true)}）`]);
        lines.push(['日志核查：写入门控误触发次数', `真实规律仅切换 3 次，当前触发 ${anaRaw.joint.falseSwitches} 次（门控阈值 τ = ${num(cfg.tau, 2)}）`]);
        lines.push(['下一步提示', '点「③ 解耦」切断共享信号冲突与漂移滚出放大通路']);
      } else if (diagStep === 3) {
        lines.push(['③ 解耦措施：接口隔离 + 规划限深', '写入门控仅读专属检验通道（防漂移误切），漂移态上截断多步想象展开']);
        lines.push(['耦合交互项变化', `I：${pct(anaRaw.interaction, true)} → ${pct(anaFix.interaction, true)}；误切 ${anaRaw.joint.falseSwitches} → ${anaFix.joint.falseSwitches} 次`]);
        lines.push(['全生命期与末段（后 10%）恢复', `全期 ${pct(anaRaw.joint.meanRate)} → ${pct(anaFix.joint.meanRate)}，末段 ${pct(anaRaw.joint.tailRate)} → ${pct(anaFix.joint.tailRate)}`]);
      } else {
        lines.push(['④ 复测：独立新随机流配对检验', `独立流种子 #${retestSeed}：耦合解耦后回报率 ${pct(anaFix.joint.meanRate)}，相对解耦前提升 ${pct(anaFix.joint.meanRate - anaRaw.joint.meanRate, true)}`]);
        lines.push(['末段表现与交互残差复核', `末段回报率 ${pct(anaFix.joint.tailRate)}，交互残差 I = ${pct(anaFix.interaction, true)}（可交付门控验收）`]);
        lines.push(['再次复测', '再次点击「④ 复测」可切换新独立随机流验证稳定性']);
      }
      box.set(lines, `四步排障 · 第 ${diagStep} 步`);
      ctx.redraw();
    }

    update();
  });
})();
