/* ch22-plasticity-dormant.js — 第 22 章：深度网络可塑性丧失、休眠神经元与有效秩坍缩交互演示
 * 展示非平稳任务切换流下，基准 ReLU、持续反向传播（CBP）、收缩加扰动（S&P）与周期重置（Reset）
 * 四种机制在三层网络神经元激活热图、休眠神经元率、有效秩 srank_δ(Φ) 与新任务适应误差上的动态演化。
 */
(() => {
  'use strict';

  const LAYERS = 3;
  const WIDTH = 16;
  const MAX_STEPS = 160;
  const DORMANT_THR = 0.05;
  const ADAPT_ERR_THR = 0.30;

  const METHODS = [
    ['relu', '基准 ReLU'],
    ['cbp', '持续反向传播 CBP'],
    ['sp', '收缩加扰动 S&P'],
    ['reset', '周期重置 Reset'],
  ];

  function mulberry32(seed) {
    let a = (seed >>> 0) || 1;
    const r = () => {
      a |= 0;
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    r.normal = () => {
      const u1 = Math.max(1e-12, r());
      const u2 = r();
      return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    };
    return r;
  }

  function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  /* 由表征谱能量分布计算连续有效秩 srank_δ(Φ)（δ = 0.05 阈值截断 + 谱熵平滑）。 */
  function computeEffectiveRank(energies, delta = 0.05) {
    const pos = energies.map((x) => Math.max(1e-9, x)).sort((a, b) => b - a);
    const total = pos.reduce((s, x) => s + x, 0);
    if (total <= 1e-12) return 1.0;
    let cum = 0;
    let kCut = pos.length;
    for (let i = 0; i < pos.length; i++) {
      cum += pos[i] / total;
      if (cum >= 1 - delta) {
        kCut = i + 1;
        break;
      }
    }
    let H = 0;
    for (let i = 0; i < pos.length; i++) {
      const p = pos[i] / total;
      H -= p * Math.log(p);
    }
    const erank = Math.exp(H);
    return clamp(0.45 * kCut + 0.55 * erank, 1.0, WIDTH);
  }

  /* 纯确定性仿真：在非平稳任务流上运行 MAX_STEPS 步，返回完整轨迹快照。 */
  function simulatePlasticity(cfg = {}) {
    const method = METHODS.some((m) => m[0] === cfg.method) ? cfg.method : 'relu';
    const switchPeriod = clamp(Math.round(cfg.switchPeriod || 20), 10, 40);
    const utd = clamp(Number(cfg.utd || 4), 1, 8);
    const seed = cfg.seed || 2207;
    const rng = mulberry32(seed);

    /* 每层 WIDTH 个神经元的状态：激活值 act、效用值 util、成熟步数 age、近期重置标记 fresh、谱能量 spec。 */
    const layers = Array.from({ length: LAYERS }, (_, l) =>
      Array.from({ length: WIDTH }, (_, i) => {
        const initAct = clamp(0.45 + 0.35 * rng() + 0.05 * (l === 0 ? 1 : 0), 0.18, 0.96);
        return {
          act: initAct,
          util: initAct * (0.7 + 0.4 * rng()),
          age: Math.floor(rng() * 6),
          fresh: 0,
          spec: 0.65 + 0.35 * rng(),
          dirBias: (i + 1) / WIDTH,
        };
      })
    );

    const resetPeriod = Math.max(24, switchPeriod * 2);
    const utdScale = 0.45 + 0.18 * utd;
    const history = [];

    let taskId = 0;
    let taskError = 0.72;
    let stepsSinceSwitch = 0;
    let lastAdaptSteps = null;
    let currentAdapted = false;
    let cumulativeReplaced = 0;

    function takeSnapshot(t, isSwitch, isReset) {
      const layerDormant = [];
      let totalDormant = 0;
      const actGrid = [];
      const freshGrid = [];
      for (let l = 0; l < LAYERS; l++) {
        let dCount = 0;
        const rowA = [];
        const rowF = [];
        for (let i = 0; i < WIDTH; i++) {
          const u = layers[l][i];
          if (u.act < DORMANT_THR) dCount++;
          rowA.push(u.act);
          rowF.push(u.fresh);
        }
        layerDormant.push(dCount / WIDTH);
        totalDormant += dCount;
        actGrid.push(rowA);
        freshGrid.push(rowF);
      }
      const dormantFrac = totalDormant / (LAYERS * WIDTH);
      /* 以深层表征（L3 + L2 混合）奇异能量计算有效秩 srank_δ(Φ)：休眠神经元贡献为零。 */
      const specEnergies = [];
      for (let i = 0; i < WIDTH; i++) {
        const u2 = layers[1][i];
        const u3 = layers[2][i];
        const a3 = u3.act >= DORMANT_THR ? u3.act : 0;
        const a2 = u2.act >= DORMANT_THR ? u2.act : 0;
        const alive = a3 * 0.78 + a2 * 0.22;
        specEnergies.push(alive > 0 ? alive * u3.spec : 1e-7);
      }
      const srank = computeEffectiveRank(specEnergies, 0.05);
      history.push({
        t,
        taskId,
        isSwitch,
        isReset,
        dormantFrac,
        layerDormant,
        srank,
        error: clamp(taskError, 0.04, 1.0),
        adaptSteps: lastAdaptSteps,
        replaced: cumulativeReplaced,
        actGrid,
        freshGrid,
      });
    }

    takeSnapshot(0, false, false);

    for (let t = 1; t <= MAX_STEPS; t++) {
      const isSwitch = t % switchPeriod === 0;
      let isReset = false;

      if (isSwitch) {
        taskId += 1;
        stepsSinceSwitch = 0;
        currentAdapted = false;
        /* 非平稳任务切换：目标函数突跳，同时梯度冲击导致部分边缘 ReLU 神经元被推入负半区。 */
        const shockBase = 0.56 + 0.04 * Math.min(taskId, 6);
        taskError = clamp(Math.max(taskError + 0.42, shockBase), 0.48, 0.94);
        for (let l = 0; l < LAYERS; l++) {
          const depthFactor = 0.72 + 0.28 * l;
          for (let i = 0; i < WIDTH; i++) {
            const u = layers[l][i];
            if (u.act < DORMANT_THR) continue;
            /* 前 2 个主特征通道保留较高活跃度以形成低秩主导子空间，其余通道更易受冲击休眠。 */
            const protect = i < 2 ? 0.35 : 1.0;
            const shock = (0.055 + 0.032 * utdScale) * depthFactor * protect * (0.45 + rng());
            if (method === 'relu' || method === 'reset') {
              u.act = clamp(u.act - shock, i < 2 ? 0.28 : 0, 1);
            } else if (method === 'sp') {
              u.act = clamp(u.act - 0.50 * shock, 0, 1);
            } else {
              u.act = clamp(u.act - 0.38 * shock, 0, 1);
            }
          }
        }
      } else {
        stepsSinceSwitch += 1;
      }

      /* 常规梯度更新步：高 UTD 加速权重范数增长、表征向主方向坍缩并增加休眠风险。 */
      const driftRate = (0.005 + 0.0045 * utdScale) * (1 + 0.035 * taskId);
      for (let l = 0; l < LAYERS; l++) {
        const depthMul = 0.70 + 0.30 * l;
        for (let i = 0; i < WIDTH; i++) {
          const u = layers[l][i];
          u.age += 1;
          u.fresh = Math.max(0, u.fresh - 0.25);

          if (u.act < DORMANT_THR) {
            /* 基准 ReLU 中零激活神经元梯度为零，保持休眠；S&P 可靠随机扰动缓慢唤醒。 */
            if (method === 'sp') {
              if (rng() < 0.05 + 0.008 * utd) {
                u.act = clamp(0.24 + 0.30 * rng(), 0.18, 0.70);
                u.spec = clamp(0.45 + 0.35 * rng(), 0.32, 0.95);
                u.fresh = 0.7;
              }
            }
            u.util *= 0.86;
            continue;
          }

          /* 激活漂移与表征坍缩（前 2–3 个主特征吸收主导谱能量，其余通道谱能量塌缩）。 */
          const collapsePush = i < 2 ? 0.085 * utdScale : -0.055 * utdScale * depthMul;
          const stepNoise = 0.032 * rng.normal();
          const minFloor = i < 2 ? 0.24 : 0;
          u.act = clamp(u.act - driftRate * depthMul * (i < 2 ? 0.25 : 0.60 + 0.65 * rng()) + stepNoise, minFloor, 1);
          if (u.act < DORMANT_THR) u.act = 0;

          /* 谱能量演化：若无保塑机制，主方向持续集中，次方向塌陷，拉低 srank。 */
          if (method === 'relu' || method === 'reset') {
            u.spec = clamp(u.spec * (1 + collapsePush) + 0.01 * rng.normal(), 0.01, 14.0);
          } else if (method === 'sp') {
            /* 收缩加扰动：权重向原点收缩 λθ + σξ，抑制主导方向发散并补充各向同性方差。 */
            const spBias = i < 4 ? 1.18 : 0.72;
            u.spec = clamp(0.92 * u.spec + 0.08 * spBias * (0.65 + 0.35 * rng()), 0.14, 2.2);
            u.act = clamp(0.95 * u.act + 0.05 * (0.36 + 0.24 * rng()), 0, 1);
          } else {
            /* CBP 保持未替换特征温和演化，防止单方向极端垄断。 */
            u.spec = clamp(0.94 * u.spec + 0.06 * (0.84 + 0.24 * rng()), 0.28, 1.55);
          }
          u.util = 0.85 * u.util + 0.15 * (u.act * (0.4 + 0.6 * Math.min(1.5, u.spec)));
        }
      }

      /* 机制专属保塑操作。 */
      if (method === 'cbp') {
        /* 持续反向传播：按成熟度门控选择效用最低的神经元做零函数扰动替换（入权随机初始化、出权置零）。 */
        const replaceQuota = Math.max(1, Math.round(0.45 * Math.sqrt(utd)));
        for (let l = 0; l < LAYERS; l++) {
          const candidates = layers[l]
            .map((u, idx) => ({ u, idx }))
            .filter((item) => item.u.age >= 5 && (item.u.act < DORMANT_THR || item.u.util < 0.26))
            .sort((a, b) => a.u.util - b.u.util);
          const count = Math.min(replaceQuota, candidates.length);
          for (let k = 0; k < count; k++) {
            const target = candidates[k].u;
            target.act = clamp(0.42 + 0.38 * rng(), 0.35, 0.90);
            target.util = 0.45;
            target.age = 0;
            target.spec = 0.78 + 0.28 * rng();
            target.fresh = 1.0;
            cumulativeReplaced += 1;
          }
        }
      } else if (method === 'reset' && t % resetPeriod === 0) {
        /* 周期重置：清空深层（L2、L3）与部分 L1 权重，瞬间恢复有效秩，但引发短暂误差尖峰。 */
        isReset = true;
        for (let l = 0; l < LAYERS; l++) {
          for (let i = 0; i < WIDTH; i++) {
            if (l === 0 && rng() > 0.35) continue;
            const u = layers[l][i];
            u.act = clamp(0.45 + 0.40 * rng(), 0.35, 0.92);
            u.util = 0.48;
            u.age = 0;
            u.spec = 0.75 + 0.30 * rng();
            u.fresh = 1.0;
            cumulativeReplaced += 1;
          }
        }
        taskError = clamp(taskError + 0.30, 0.40, 0.86);
      }

      /* 计算当前有效容量并更新新任务适应误差。 */
      let aliveCount = 0;
      const specNow = [];
      for (let l = 0; l < LAYERS; l++) {
        for (let i = 0; i < WIDTH; i++) {
          if (layers[l][i].act >= DORMANT_THR) aliveCount++;
        }
      }
      for (let i = 0; i < WIDTH; i++) {
        const u2 = layers[1][i];
        const u3 = layers[2][i];
        const a3 = u3.act >= DORMANT_THR ? u3.act : 0;
        const a2 = u2.act >= DORMANT_THR ? u2.act : 0;
        const alive = a3 * 0.78 + a2 * 0.22;
        specNow.push(alive > 0 ? alive * u3.spec : 1e-7);
      }
      const aliveFrac = aliveCount / (LAYERS * WIDTH);
      const rankRatio = computeEffectiveRank(specNow, 0.05) / WIDTH;
      const plasticity = clamp(0.48 * aliveFrac + 0.52 * rankRatio, 0.08, 1.0);

      /* 适应速率与残差下界均由当前可塑性决定；S&P 略有扰动底噪，CBP 零扰动下界最低。 */
      const floorBase = method === 'sp' ? 0.13 : method === 'cbp' ? 0.09 : 0.10;
      const errorFloor = clamp(floorBase + 0.48 * Math.pow(1 - plasticity, 1.45), 0.08, 0.72);
      const learnRate = (0.14 + 0.032 * utd) * Math.pow(plasticity, 1.35);
      taskError = clamp(
        taskError - learnRate * Math.max(0, taskError - errorFloor) + 0.012 * rng.normal(),
        0.06,
        0.96
      );

      if (!currentAdapted && taskError <= ADAPT_ERR_THR && stepsSinceSwitch > 0) {
        currentAdapted = true;
        lastAdaptSteps = stepsSinceSwitch;
      }

      takeSnapshot(t, isSwitch, isReset);
    }

    return { method, switchPeriod, utd, resetPeriod, history };
  }

  const model = {
    LAYERS,
    WIDTH,
    MAX_STEPS,
    DORMANT_THR,
    ADAPT_ERR_THR,
    METHODS,
    computeEffectiveRank,
    simulatePlasticity,
  };

  if (typeof module === 'object' && module.exports) module.exports = model;
  if (typeof window === 'undefined' || !window.RLDemo) return;

  window.RLDemo.register('ch22-plasticity-dormant', (ctx) => {
    const el = ctx.el;
    const cfg = { method: 'relu', switchPeriod: 20, utd: 4 };
    let sim = simulatePlasticity(cfg);
    let stepIdx = 120;

    const segMethod = ctx.segmented(METHODS, cfg.method, (v) => {
      cfg.method = v;
      recompute(false);
    }, '保塑方法选择');

    const swSl = ctx.slider({
      label: '非平稳切换周期',
      min: 12,
      max: 40,
      step: 4,
      value: cfg.switchPeriod,
      format: (v) => `每 ${Math.round(v)} 步`,
      oninput: (v) => {
        cfg.switchPeriod = Math.round(v);
        recompute(false);
      },
    });

    const utdSl = ctx.slider({
      label: '更新-数据比（UTD）',
      min: 1,
      max: 8,
      step: 1,
      value: cfg.utd,
      format: (v) => `${Math.round(v)}×`,
      oninput: (v) => {
        cfg.utd = Math.round(v);
        recompute(false);
      },
    });

    let loop = null;
    const playBtn = ctx.button('播放', () => {
      if (loop.running) {
        loop.stop();
        playBtn.textContent = '播放';
      } else {
        if (stepIdx >= MAX_STEPS) stepIdx = 0;
        playBtn.textContent = '暂停';
        loop.start();
      }
    }, true);

    const stepBtn = ctx.button('单步推进', () => {
      if (loop.running) {
        loop.stop();
        playBtn.textContent = '播放';
      }
      stepIdx = stepIdx < MAX_STEPS ? stepIdx + 1 : 0;
      renderTextAndDraw();
    });

    const resetBtn = ctx.button('重置', () => {
      if (loop.running) {
        loop.stop();
        playBtn.textContent = '播放';
      }
      stepIdx = 0;
      renderTextAndDraw();
    });

    let accumMs = 0;
    loop = ctx.loop((dt) => {
      accumMs += dt;
      if (accumMs < 0.085) return;
      accumMs = 0;
      if (stepIdx >= MAX_STEPS) {
        loop.stop();
        playBtn.textContent = '播放';
        return;
      }
      stepIdx += 1;
      renderTextAndDraw();
    });
    loop.onstop = () => { playBtn.textContent = '播放'; };

    const leftPane = el('div');
    const rightPane = el('div');
    const grid = el('div', { class: 'demo-grid2' }, leftPane, rightPane);
    const read = ctx.readout();
    const box = ctx.steps('可塑性退化与保塑机制诊断');

    ctx.stage.append(
      ctx.row(segMethod.node, playBtn, stepBtn, resetBtn),
      ctx.row(swSl.node, utdSl.node),
      grid,
      ctx.legend([
        ['var(--d1)', '活跃神经元 / 有效秩 srank'],
        ['var(--d3)', '休眠神经元（a < 0.05） / 适应误差'],
        ['var(--d4)', '新近再生神经元（CBP / Reset）'],
        ['var(--d2)', '任务切换时刻'],
      ]),
      read,
      box.node
    );

    /* 左画布：三层神经元激活热图 + 每层实时休眠率柱条。 */
    ctx.canvas({
      parent: leftPane,
      aspect: 0.78,
      maxHeight: 295,
      minHeight: 220,
      label: '三层深度网络神经元激活热图与各层实时休眠神经元比例',
      draw(g, w, h) {
        const Cc = ctx.colors();
        const snap = sim.history[stepIdx];
        const padL = 52;
        const padR = 54;
        const padT = 30;
        const padB = 34;
        const innerW = Math.max(80, w - padL - padR);
        const innerH = Math.max(90, h - padT - padB);
        const rowGap = 14;
        const cellH = Math.max(18, (innerH - rowGap * (LAYERS - 1)) / LAYERS);
        const cellW = innerW / WIDTH;
        const layerNames = ['L1 浅层', 'L2 中层', 'L3 表征'];

        g.fillStyle = Cc.soft;
        g.font = ctx.font(11.5, 600);
        g.textAlign = 'left';
        g.textBaseline = 'top';
        g.fillText(`三层网络激活热图（t = ${snap.t}，任务 #${snap.taskId + 1}）`, 6, 4);

        for (let l = 0; l < LAYERS; l++) {
          const y = padT + l * (cellH + rowGap);
          g.fillStyle = Cc.ink;
          g.font = ctx.font(10.5, 600);
          g.textAlign = 'right';
          g.textBaseline = 'middle';
          g.fillText(layerNames[l], padL - 8, y + cellH / 2);

          for (let i = 0; i < WIDTH; i++) {
            const x = padL + i * cellW;
            const a = snap.actGrid[l][i];
            const fr = snap.freshGrid[l][i];
            const isDormant = a < DORMANT_THR;

            if (isDormant) {
              g.fillStyle = ctx.mix(Cc.bg, Cc.series[2], Cc.dark ? 0.34 : 0.22);
            } else if (fr > 0.25) {
              g.fillStyle = ctx.mix(Cc.bg, Cc.series[3], 0.35 + 0.55 * a);
            } else {
              g.fillStyle = ctx.mix(Cc.bg, Cc.series[0], 0.16 + 0.82 * a);
            }
            g.fillRect(x + 1, y + 1, Math.max(2, cellW - 2), Math.max(2, cellH - 2));

            /* 休眠神经元绘制红色斜线标记，在色盲或打印场景亦清晰可辨。 */
            if (isDormant) {
              g.strokeStyle = Cc.series[2];
              g.lineWidth = 1.2;
              g.strokeRect(x + 1.5, y + 1.5, Math.max(1, cellW - 3), Math.max(1, cellH - 3));
              g.beginPath();
              g.moveTo(x + 2.5, y + cellH - 2.5);
              g.lineTo(x + cellW - 2.5, y + 2.5);
              g.stroke();
            } else {
              g.strokeStyle = Cc.line;
              g.lineWidth = 0.8;
              g.strokeRect(x + 1, y + 1, Math.max(1, cellW - 2), Math.max(1, cellH - 2));
            }
          }

          /* 右侧实时休眠率读数与微型进度条。 */
          const dPct = snap.layerDormant[l];
          const barX = padL + innerW + 6;
          const barW = Math.max(20, padR - 12);
          g.fillStyle = dPct > 0.35 ? Cc.series[2] : Cc.muted;
          g.font = ctx.font(10, 600, true);
          g.textAlign = 'left';
          g.textBaseline = 'bottom';
          g.fillText(`${Math.round(dPct * 100)}%`, barX, y + cellH * 0.54);
          g.fillStyle = Cc.line;
          g.fillRect(barX, y + cellH * 0.62, barW, 5);
          g.fillStyle = dPct > 0.35 ? Cc.series[2] : Cc.series[1];
          g.fillRect(barX, y + cellH * 0.62, barW * clamp(dPct, 0, 1), 5);
        }

        /* 底部整体休眠比例条与标注。 */
        const barY = h - 18;
        const barH = 8;
        g.fillStyle = Cc.muted;
        g.font = ctx.font(10, 500);
        g.textAlign = 'left';
        g.textBaseline = 'middle';
        g.fillText('总休眠率', 6, barY + barH / 2);
        g.fillStyle = Cc.line;
        g.fillRect(padL, barY, innerW, barH);
        g.fillStyle = snap.dormantFrac > 0.35 ? Cc.series[2] : snap.dormantFrac > 0.15 ? Cc.series[1] : Cc.series[3];
        g.fillRect(padL, barY, innerW * clamp(snap.dormantFrac, 0, 1), barH);
        g.fillStyle = Cc.ink;
        g.font = ctx.font(10, 600, true);
        g.fillText(`${(snap.dormantFrac * 100).toFixed(1)}%`, padL + innerW + 6, barY + barH / 2);
      },
    });

    /* 右画布：上子图有效秩 srank_δ(Φ)，下子图新任务适应误差，叠加任务切换与当前步游标。 */
    ctx.canvas({
      parent: rightPane,
      aspect: 0.78,
      maxHeight: 295,
      minHeight: 220,
      label: '跨任务切换的有效秩 srank 与新任务适应误差演化曲线',
      draw(g, w, h) {
        const Cc = ctx.colors();
        const mid = Math.round(h * 0.50);
        const rankFull = sim.history.map((s) => [s.t, s.srank]);
        const rankNow = sim.history.slice(0, stepIdx + 1).map((s) => [s.t, s.srank]);
        const errFull = sim.history.map((s) => [s.t, s.error]);
        const errNow = sim.history.slice(0, stepIdx + 1).map((s) => [s.t, s.error]);

        const axTop = ctx.plot(g, w, mid, {
          series: [
            { data: rankFull, color: Cc.line, width: 1.2 },
            { data: rankNow, color: Cc.series[0], width: 2.2 },
          ],
          xmin: 0,
          xmax: MAX_STEPS,
          ymin: 0,
          ymax: WIDTH + 0.5,
          ylabel: '有效秩 srank',
          xticks: 4,
          yticks: 4,
          pad: { l: 44, t: 20, b: 18 },
        });

        /* 任务切换虚线与当前步游标（上图）。 */
        for (const s of sim.history) {
          if (s.isSwitch) {
            g.strokeStyle = Cc.series[1];
            g.globalAlpha = 0.35;
            g.setLineDash([2, 3]);
            g.beginPath();
            g.moveTo(axTop.X(s.t), axTop.P.t);
            g.lineTo(axTop.X(s.t), mid - axTop.P.b);
            g.stroke();
            g.globalAlpha = 1;
          }
          if (s.isReset) {
            g.strokeStyle = Cc.series[3];
            g.globalAlpha = 0.55;
            g.setLineDash([4, 2]);
            g.beginPath();
            g.moveTo(axTop.X(s.t), axTop.P.t);
            g.lineTo(axTop.X(s.t), mid - axTop.P.b);
            g.stroke();
            g.globalAlpha = 1;
          }
        }
        g.setLineDash([]);
        const cur = sim.history[stepIdx];
        g.fillStyle = Cc.series[0];
        g.beginPath();
        g.arc(axTop.X(cur.t), axTop.Y(cur.srank), 4.2, 0, Math.PI * 2);
        g.fill();

        g.save();
        g.translate(0, mid);
        const axBot = ctx.plot(g, w, h - mid, {
          series: [
            { data: errFull, color: Cc.line, width: 1.2 },
            { data: errNow, color: Cc.series[2], width: 2.1 },
          ],
          xmin: 0,
          xmax: MAX_STEPS,
          ymin: 0,
          ymax: 1.0,
          xlabel: '非平稳训练步数 t',
          ylabel: '适应误差',
          xticks: 4,
          yticks: 4,
          hlines: [{ y: ADAPT_ERR_THR, color: Cc.series[3], label: `收敛阈值 ${ADAPT_ERR_THR.toFixed(2)}` }],
          pad: { l: 44, t: 10, b: 38 },
        });
        for (const s of sim.history) {
          if (s.isSwitch) {
            g.strokeStyle = Cc.series[1];
            g.globalAlpha = 0.35;
            g.setLineDash([2, 3]);
            g.beginPath();
            g.moveTo(axBot.X(s.t), axBot.P.t);
            g.lineTo(axBot.X(s.t), h - mid - axBot.P.b);
            g.stroke();
            g.globalAlpha = 1;
          }
        }
        g.setLineDash([]);
        g.fillStyle = Cc.series[2];
        g.beginPath();
        g.arc(axBot.X(cur.t), axBot.Y(cur.error), 4.2, 0, Math.PI * 2);
        g.fill();
        g.restore();

        g.fillStyle = Cc.soft;
        g.font = ctx.font(11.5, 600);
        g.textAlign = 'left';
        g.textBaseline = 'top';
        g.fillText('表征有效秩与新任务适应曲线', 46, 2);
      },
    });

    function renderTextAndDraw() {
      const snap = sim.history[stepIdx];
      const initRank = sim.history[0].srank;
      const rankRetain = (snap.srank / Math.max(1e-6, initRank)) * 100;
      const adaptText = snap.adaptSteps === null ? '尚未达标' : `${snap.adaptSteps} 步`;
      const methodLabel = METHODS.find((m) => m[0] === cfg.method)[1];
      const dormCol = snap.dormantFrac > 0.35 ? 'var(--warn)' : snap.dormantFrac < 0.12 ? 'var(--d4)' : 'var(--d2)';

      read.innerHTML =
        `步数 <b>${snap.t}</b>/${MAX_STEPS}（任务 #${snap.taskId + 1}）　` +
        `休眠率 <b style="color:${dormCol}">${(snap.dormantFrac * 100).toFixed(1)}%</b>　` +
        `有效秩 srank<sub>δ</sub> = <b>${snap.srank.toFixed(1)}</b>/${WIDTH}（保持 ${rankRetain.toFixed(0)}%）　` +
        `适应误差 <b>${snap.error.toFixed(2)}</b>　` +
        `最近适应步数 <b>${adaptText}</b>`;

      const mechDesc = {
        relu: '无保塑干预：负半区 ReLU 梯度归零形成永久休眠，高 UTD 放大表征谱坍缩',
        cbp: `持续反向传播：累计零函数扰动替换 ${snap.replaced} 个低效用成熟单元，维持高有效秩`,
        sp: '收缩加扰动（θ ← λθ + σξ）：压缩大权重并注入各向同性方差，唤醒部分休眠单元',
        reset: `周期重置（每 ${sim.resetPeriod} 步）：强行清零深层恢复有效秩，伴随重置瞬间误差尖峰`,
      }[cfg.method];

      box.set([
        ['当前策略与工况', `${methodLabel}，切换周期 ${cfg.switchPeriod} 步，UTD = ${cfg.utd}×`],
        ['各层休眠神经元分布', `L1 ${(snap.layerDormant[0] * 100).toFixed(0)}%　|　L2 ${(snap.layerDormant[1] * 100).toFixed(0)}%　|　L3 ${(snap.layerDormant[2] * 100).toFixed(0)}%`],
        ['有效秩与容量诊断', `srank_δ(Φ) = ${snap.srank.toFixed(2)}（初始 ${initRank.toFixed(2)}），${snap.srank < 6 ? '表征已显著坍缩，新任务适应受阻' : '表征维度健康，具备持续适应能力'}`],
        ['机理说明', mechDesc],
      ], `可塑性诊断（t = ${snap.t}）`);

      ctx.redraw();
    }

    function recompute(resetStep) {
      sim = simulatePlasticity(cfg);
      if (resetStep) stepIdx = 0;
      else stepIdx = clamp(stepIdx, 0, MAX_STEPS);
      renderTextAndDraw();
    }

    renderTextAndDraw();
  });
})();
