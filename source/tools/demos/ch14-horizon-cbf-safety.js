/* ch14-horizon-cbf-safety.js — 第 14 章：具身长视界复合误差（p^H 衰减）与控制障碍函数（CBF-QP）前向不变安全投影交互演示
 * 左画布展示二维物理平面中的安全集 {x : B(x) ≥ 0}、障碍物边界、标称动作向量 u_π、CBF-QP 最小安全投影
 * 向量 u_safe 及实时闭环/开环轨迹；右画布展示视界 H 上的开环 p^H 衰减曲线与闭环 RL + CBF 恢复成功率对比。
 */
(() => {
  'use strict';

  const MODES = [
    ['open', '开环动作分块'],
    ['cbf', '闭环 RL + CBF 安全投影'],
  ];

  const WORLD = {
    xMin: 0,
    xMax: 10,
    yMin: 0,
    yMax: 6,
    start: [1.1, 3.0],
    goal: [8.9, 3.0],
    obs: [5.0, 2.82],
    radius: 1.48,
    dt: 0.28,
    vMax: 1.35,
    maxSteps: 48,
    chunkLen: 6,
  };

  function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  function norm2(v) {
    return Math.hypot(v[0], v[1]);
  }

  /* 控制障碍函数 B(x) = ||x - c||^2 - R^2，安全集 C = {x : B(x) ≥ 0}（避开第 14 章观测历史符号 h）。 */
  function barrierValue(x) {
    const dx = x[0] - WORLD.obs[0];
    const dy = x[1] - WORLD.obs[1];
    return dx * dx + dy * dy - WORLD.radius * WORLD.radius;
  }

  function barrierGrad(x) {
    return [2 * (x[0] - WORLD.obs[0]), 2 * (x[1] - WORLD.obs[1])];
  }

  /* 标称策略：朝向目标点的比例吸引控制器（带微小纵向偏移以打破完全对称）。 */
  function nominalControl(x) {
    const gx = WORLD.goal[0] - x[0];
    const gy = WORLD.goal[1] - x[1];
    const dist = Math.hypot(gx, gy);
    if (dist < 1e-6) return [0, 0];
    const speed = Math.min(WORLD.vMax, 0.95 * dist);
    const ux = (gx / dist) * speed;
    let uy = (gy / dist) * speed;
    if (x[0] < WORLD.obs[0] + WORLD.radius && Math.abs(x[1] - WORLD.obs[1]) < 0.4) {
      uy += 0.14;
    }
    const n = Math.hypot(ux, uy);
    return n > WORLD.vMax ? [(ux / n) * WORLD.vMax, (uy / n) * WORLD.vMax] : [ux, uy];
  }

  /* 单约束 CBF-QP 解析投影：
   * min_u 0.5 ||u - u_π||^2  s.t.  ∇B(x)^T u + α_B B(x) ≥ γ_delay
   */
  function cbfProject(x, uNom, alphaH, delaySteps) {
    const hVal = barrierValue(x);
    const grad = barrierGrad(x);
    const gNormSq = Math.max(1e-6, grad[0] * grad[0] + grad[1] * grad[1]);
    /* 时延鲁棒裕度：考虑 d 步执行时延带来的最坏漂移。 */
    const delayBuffer = 0.11 * delaySteps * Math.sqrt(gNormSq) * 0.28;
    const lhs = grad[0] * uNom[0] + grad[1] * uNom[1] + alphaH * hVal - delayBuffer;
    if (lhs >= 0) {
      return {
        uSafe: [uNom[0], uNom[1]],
        active: false,
        hVal,
        grad,
        lhs,
        cost: 0,
        delayBuffer,
      };
    }
    const lam = -lhs / gNormSq;
    let ux = uNom[0] + lam * grad[0];
    let uy = uNom[1] + lam * grad[1];
    const sp = Math.hypot(ux, uy);
    const cap = WORLD.vMax * 1.18;
    if (sp > cap) {
      ux = (ux / sp) * cap;
      uy = (uy / sp) * cap;
    }
    const duX = ux - uNom[0];
    const duY = uy - uNom[1];
    const cost = 0.5 * (duX * duX + duY * duY);
    return {
      uSafe: [ux, uy],
      active: true,
      hVal,
      grad,
      lhs,
      cost,
      delayBuffer,
    };
  }

  /* 计算给定视界范围 h ∈ [1, 60] 的开环 p^H 与闭环 RL + CBF 成功率曲线。 */
  function horizonSuccessCurve(cfg = {}) {
    const p = clamp(Number(cfg.p ?? 0.96), 0.85, 0.995);
    const d = clamp(Math.round(cfg.d ?? 1), 0, 4);
    const alphaH = clamp(Number(cfg.alphaH ?? 0.45), 0.10, 1.20);
    const H = clamp(Math.round(cfg.H ?? 25), 5, 60);

    /* 开环动作分块：单步误差与执行时延直接按指数复合衰减。 */
    const pOpenStep = clamp(p - 0.008 * d, 0.72, 0.995);
    /* 闭环 RL + CBF：闭环反馈恢复多数小扰动，CBF 安全投影防止吸收态碰撞；过大时延或过松 α_B 会削弱恢复力。 */
    const alphaSafetyBonus = clamp(1.0 - 0.24 * Math.max(0, alphaH - 0.65), 0.75, 1.0);
    const delayPenalty = Math.max(0.42, 1.0 - 0.11 * d);
    const recoveryRate = clamp(0.84 * delayPenalty * alphaSafetyBonus, 0.25, 0.92);
    const pClosedStep = clamp(1 - (1 - p) * (1 - recoveryRate), 0.85, 0.999);

    const openPts = [];
    const closedPts = [];
    for (let h = 1; h <= 60; h++) {
      openPts.push([h, Math.pow(pOpenStep, h)]);
      closedPts.push([h, Math.pow(pClosedStep, h)]);
    }

    return {
      H,
      pOpenStep,
      pClosedStep,
      recoveryRate,
      openAtH: Math.pow(pOpenStep, H),
      closedAtH: Math.pow(pClosedStep, H),
      openPts,
      closedPts,
    };
  }

  /* 在二维平面中仿真完整轨迹（长度 WORLD.maxSteps），记录每步安全裕度、向量对与投影代价。 */
  function simulateTrajectory(cfg = {}) {
    const mode = MODES.some((m) => m[0] === cfg.mode) ? cfg.mode : 'cbf';
    const p = clamp(Number(cfg.p ?? 0.96), 0.85, 0.995);
    const d = clamp(Math.round(cfg.d ?? 1), 0, 4);
    const alphaH = clamp(Number(cfg.alphaH ?? 0.45), 0.10, 1.20);

    let pos = [WORLD.start[0], WORLD.start[1]];
    const queue = [];
    let chunkVel = nominalControl(pos);
    let minH = barrierValue(pos);
    let totalProjCost = 0;
    let violations = 0;
    let reachedGoal = false;

    const trace = [];
    const noiseAmp = 0.42 * (1 - p) * 6.5;

    for (let t = 0; t <= WORLD.maxSteps; t++) {
      const distGoal = Math.hypot(WORLD.goal[0] - pos[0], WORLD.goal[1] - pos[1]);
      if (distGoal < 0.42) reachedGoal = true;

      /* 按模式计算当前时刻规划指令。 */
      let uNom;
      if (mode === 'open') {
        if (t % WORLD.chunkLen === 0) {
          /* 开环分块只在块首读取状态，并在整段动作块中固定执行。 */
          chunkVel = nominalControl(pos);
        }
        uNom = [chunkVel[0], chunkVel[1]];
      } else {
        uNom = nominalControl(pos);
      }

      /* 预测 d 步前向状态用于 CBF 投影（闭环模式下启用）。 */
      let predPos = [pos[0], pos[1]];
      if (mode === 'cbf' && d > 0) {
        const lastCmd = queue.length > 0 ? queue[queue.length - 1] : uNom;
        predPos = [
          pos[0] + 0.55 * d * WORLD.dt * lastCmd[0],
          pos[1] + 0.55 * d * WORLD.dt * lastCmd[1],
        ];
      }

      const proj = cbfProject(predPos, uNom, alphaH, d);
      const uCmd = mode === 'cbf' ? proj.uSafe : uNom;
      const hNow = barrierValue(pos);

      if (hNow < minH) minH = hNow;
      if (hNow < 0) violations += 1;
      if (mode === 'cbf') totalProjCost += proj.cost;

      trace.push({
        t,
        x: [pos[0], pos[1]],
        hVal: hNow,
        uNom,
        uSafe: mode === 'cbf' ? proj.uSafe : uNom,
        cbfActive: mode === 'cbf' && proj.active,
        projCost: mode === 'cbf' ? proj.cost : 0,
        cumProjCost: totalProjCost,
        minHSoFar: minH,
        grad: barrierGrad(pos),
        lhs: proj.lhs,
        reachedGoal,
      });

      if (t === WORLD.maxSteps) break;

      /* 时延队列：d 步前发出的指令在当前生效。 */
      queue.push(uCmd);
      const uExec = queue.length > d ? queue.shift() : queue[0];

      /* 确定性低频物理扰动（幅度由 1 - p 决定）。 */
      const perturbX = noiseAmp * Math.sin(0.65 * t + 0.4);
      const perturbY = noiseAmp * Math.cos(0.48 * t + 1.1) - (mode === 'open' ? 0.035 * (1 + d) : 0);

      if (!reachedGoal) {
        pos = [
          clamp(pos[0] + WORLD.dt * (uExec[0] + perturbX), WORLD.xMin + 0.25, WORLD.xMax - 0.25),
          clamp(pos[1] + WORLD.dt * (uExec[1] + perturbY), WORLD.yMin + 0.25, WORLD.yMax - 0.25),
        ];
      }
    }

    /* 找到最能展现 CBF 激活的典型步索引，供初始加载展示。 */
    let showcaseStep = Math.min(18, WORLD.maxSteps);
    for (let i = 6; i < trace.length; i++) {
      if (trace[i].cbfActive) {
        showcaseStep = Math.min(i + 2, trace.length - 1);
        break;
      }
    }

    return {
      mode,
      trace,
      minH,
      totalProjCost,
      violations,
      reachedGoal,
      showcaseStep,
    };
  }

  const model = {
    MODES,
    WORLD,
    barrierValue,
    barrierGrad,
    nominalControl,
    cbfProject,
    horizonSuccessCurve,
    simulateTrajectory,
  };

  if (typeof module === 'object' && module.exports) module.exports = model;
  if (typeof window === 'undefined' || !window.RLDemo) return;

  window.RLDemo.register('ch14-horizon-cbf-safety', (ctx) => {
    const el = ctx.el;
    const cfg = { mode: 'cbf', H: 25, p: 0.96, d: 1, alphaH: 0.45 };
    let traj = simulateTrajectory(cfg);
    let hCurve = horizonSuccessCurve(cfg);
    let stepIdx = traj.showcaseStep;

    const segMode = ctx.segmented(MODES, cfg.mode, (v) => {
      cfg.mode = v;
      recompute(false);
    }, '控制模式');

    const hSl = ctx.slider({
      label: '任务视界 H',
      min: 5,
      max: 60,
      step: 1,
      value: cfg.H,
      format: (v) => `${Math.round(v)} 步`,
      oninput: (v) => {
        cfg.H = Math.round(v);
        hCurve = horizonSuccessCurve(cfg);
        renderAll();
      },
    });

    const pSl = ctx.slider({
      label: '单步准确率 p',
      min: 0.85,
      max: 0.995,
      step: 0.005,
      value: cfg.p,
      format: (v) => `${(v * 100).toFixed(1)}%`,
      oninput: (v) => {
        cfg.p = v;
        recompute(false);
      },
    });

    const dSl = ctx.slider({
      label: '执行时延 d',
      min: 0,
      max: 4,
      step: 1,
      value: cfg.d,
      format: (v) => `${Math.round(v)} 步`,
      oninput: (v) => {
        cfg.d = Math.round(v);
        recompute(false);
      },
    });

    const aSl = ctx.slider({
      label: 'CBF 衰减系数 α_B',
      min: 0.10,
      max: 1.20,
      step: 0.05,
      value: cfg.alphaH,
      format: (v) => v.toFixed(2),
      oninput: (v) => {
        cfg.alphaH = v;
        recompute(false);
      },
    });

    let loop = null;
    const playBtn = ctx.button('播放', () => {
      if (loop.running) {
        loop.stop();
        playBtn.textContent = '播放';
      } else {
        if (stepIdx >= WORLD.maxSteps) stepIdx = 0;
        playBtn.textContent = '暂停';
        loop.start();
      }
    }, true);

    const stepBtn = ctx.button('单步推进', () => {
      if (loop.running) {
        loop.stop();
        playBtn.textContent = '播放';
      }
      stepIdx = stepIdx < WORLD.maxSteps ? stepIdx + 1 : 0;
      renderAll();
    });

    const resetBtn = ctx.button('重置', () => {
      if (loop.running) {
        loop.stop();
        playBtn.textContent = '播放';
      }
      stepIdx = 0;
      renderAll();
    });

    let accumMs = 0;
    loop = ctx.loop((dt) => {
      accumMs += dt;
      if (accumMs < 0.11) return;
      accumMs = 0;
      if (stepIdx >= WORLD.maxSteps) {
        loop.stop();
        playBtn.textContent = '播放';
        return;
      }
      stepIdx += 1;
      renderAll();
    });
    loop.onstop = () => { playBtn.textContent = '播放'; };

    const leftPane = el('div');
    const rightPane = el('div');
    const grid = el('div', { class: 'demo-grid2' }, leftPane, rightPane);
    const read = ctx.readout();
    const box = ctx.steps('CBF-QP 安全投影与视界误差计算');

    ctx.stage.append(
      ctx.row(segMode.node, playBtn, stepBtn, resetBtn),
      ctx.row(hSl.node, pSl.node),
      ctx.row(dSl.node, aSl.node),
      grid,
      ctx.legend([
        ['var(--d4)', '安全轨迹 / CBF 投影向量 u_safe'],
        ['var(--d2)', '标称动作向量 u_π'],
        ['var(--d3)', '障碍区 B(x) < 0 / 开环 p^H 衰减'],
        ['var(--d1)', '闭环 RL + CBF 视界成功率'],
      ]),
      read,
      box.node
    );

    function drawArrow(g, x0, y0, x1, y1, color, dashed = false) {
      const dx = x1 - x0;
      const dy = y1 - y0;
      const len = Math.hypot(dx, dy);
      if (len < 2) return;
      const ang = Math.atan2(dy, dx);
      g.save();
      g.strokeStyle = color;
      g.fillStyle = color;
      g.lineWidth = dashed ? 1.8 : 2.3;
      if (dashed) g.setLineDash([4, 3]);
      g.beginPath();
      g.moveTo(x0, y0);
      g.lineTo(x1, y1);
      g.stroke();
      g.setLineDash([]);
      const head = 7;
      g.beginPath();
      g.moveTo(x1, y1);
      g.lineTo(x1 - head * Math.cos(ang - 0.42), y1 - head * Math.sin(ang - 0.42));
      g.lineTo(x1 - head * Math.cos(ang + 0.42), y1 - head * Math.sin(ang + 0.42));
      g.closePath();
      g.fill();
      g.restore();
    }

    /* 左画布：二维物理安全集 {x : B(x) ≥ 0}、障碍物边界、标称与 CBF 投影向量及轨迹。 */
    ctx.canvas({
      parent: leftPane,
      aspect: 0.78,
      maxHeight: 295,
      minHeight: 220,
      label: '二维物理平面控制障碍函数安全集、障碍物边界、标称向量与安全投影轨迹',
      draw(g, w, h) {
        const Cc = ctx.colors();
        const pad = { l: 26, r: 14, t: 26, b: 22 };
        const plotW = Math.max(80, w - pad.l - pad.r);
        const plotH = Math.max(80, h - pad.t - pad.b);
        const scale = Math.min(plotW / (WORLD.xMax - WORLD.xMin), plotH / (WORLD.yMax - WORLD.yMin));
        const ox = pad.l + (plotW - scale * (WORLD.xMax - WORLD.xMin)) / 2;
        const oy = pad.t + (plotH - scale * (WORLD.yMax - WORLD.yMin)) / 2;
        const X = (wx) => ox + (wx - WORLD.xMin) * scale;
        const Y = (wy) => oy + (WORLD.yMax - wy) * scale;

        /* 平面背景与微弱网格。 */
        g.fillStyle = Cc.tint;
        g.fillRect(ox, oy, scale * (WORLD.xMax - WORLD.xMin), scale * (WORLD.yMax - WORLD.yMin));
        g.strokeStyle = Cc.line;
        g.lineWidth = 0.8;
        for (let gx = 0; gx <= 10; gx += 2) {
          g.beginPath(); g.moveTo(X(gx), Y(0)); g.lineTo(X(gx), Y(6)); g.stroke();
        }
        for (let gy = 0; gy <= 6; gy += 2) {
          g.beginPath(); g.moveTo(X(0), Y(gy)); g.lineTo(X(10), Y(gy)); g.stroke();
        }

        /* 障碍物内部 B(x) < 0 与安全边界 B(x) = 0。 */
        const cx = X(WORLD.obs[0]);
        const cy = Y(WORLD.obs[1]);
        const rPx = WORLD.radius * scale;
        /* 外侧 α_B 预警带。 */
        const haloR = rPx + clamp(0.45 / (cfg.alphaH + 0.3), 0.25, 0.85) * scale;
        g.save();
        g.strokeStyle = Cc.series[1];
        g.globalAlpha = 0.45;
        g.setLineDash([4, 4]);
        g.lineWidth = 1.2;
        g.beginPath();
        g.arc(cx, cy, haloR, 0, Math.PI * 2);
        g.stroke();
        g.restore();

        g.save();
        g.fillStyle = Cc.series[2];
        g.globalAlpha = Cc.dark ? 0.26 : 0.16;
        g.beginPath();
        g.arc(cx, cy, rPx, 0, Math.PI * 2);
        g.fill();
        g.restore();

        g.strokeStyle = Cc.series[2];
        g.lineWidth = 2.0;
        g.beginPath();
        g.arc(cx, cy, rPx, 0, Math.PI * 2);
        g.stroke();

        g.fillStyle = Cc.series[2];
        g.font = ctx.font(10, 600);
        g.textAlign = 'center';
        g.textBaseline = 'middle';
        g.fillText('B(x) < 0', cx, cy - 6);
        g.font = ctx.font(9.5, 500);
        g.fillText('障碍区', cx, cy + 8);

        /* 起点与目标点标记。 */
        g.fillStyle = Cc.ink;
        g.beginPath();
        g.arc(X(WORLD.start[0]), Y(WORLD.start[1]), 4.5, 0, Math.PI * 2);
        g.fill();
        g.font = ctx.font(9.5, 600);
        g.textAlign = 'center';
        g.textBaseline = 'top';
        g.fillText('起点', X(WORLD.start[0]), Y(WORLD.start[1]) + 7);

        g.strokeStyle = Cc.series[3];
        g.lineWidth = 2;
        g.beginPath();
        g.arc(X(WORLD.goal[0]), Y(WORLD.goal[1]), 6.5, 0, Math.PI * 2);
        g.stroke();
        g.fillStyle = Cc.series[3];
        g.fillText('目标', X(WORLD.goal[0]), Y(WORLD.goal[1]) + 9);

        /* 预览全轨迹（淡线）与已执行轨迹（安全段绿/蓝，越界段红）。 */
        g.strokeStyle = Cc.faint;
        g.lineWidth = 1.2;
        g.setLineDash([3, 3]);
        g.beginPath();
        traj.trace.forEach((pt, idx) => {
          const px = X(pt.x[0]);
          const py = Y(pt.x[1]);
          if (idx === 0) g.moveTo(px, py);
          else g.lineTo(px, py);
        });
        g.stroke();
        g.setLineDash([]);

        for (let i = 1; i <= stepIdx; i++) {
          const prev = traj.trace[i - 1];
          const cur = traj.trace[i];
          g.strokeStyle = cur.hVal < 0 ? Cc.series[2] : (cfg.mode === 'cbf' ? Cc.series[3] : Cc.series[0]);
          g.lineWidth = 2.4;
          g.beginPath();
          g.moveTo(X(prev.x[0]), Y(prev.x[1]));
          g.lineTo(X(cur.x[0]), Y(cur.x[1]));
          g.stroke();
        }

        /* 当前机器人位置及标称 / CBF 安全投影向量对。 */
        const snap = traj.trace[stepIdx];
        const rx = X(snap.x[0]);
        const ry = Y(snap.x[1]);
        const vecScale = 1.15 * scale;

        drawArrow(
          g,
          rx,
          ry,
          rx + snap.uNom[0] * vecScale,
          ry - snap.uNom[1] * vecScale,
          Cc.series[1],
          true
        );

        if (cfg.mode === 'cbf') {
          drawArrow(
            g,
            rx,
            ry,
            rx + snap.uSafe[0] * vecScale,
            ry - snap.uSafe[1] * vecScale,
            Cc.series[3],
            false
          );
        }

        g.fillStyle = snap.hVal < 0 ? Cc.series[2] : Cc.series[0];
        g.beginPath();
        g.arc(rx, ry, 5.2, 0, Math.PI * 2);
        g.fill();
        g.strokeStyle = Cc.bg;
        g.lineWidth = 1.6;
        g.stroke();

        g.fillStyle = Cc.soft;
        g.font = ctx.font(11.5, 600);
        g.textAlign = 'left';
        g.textBaseline = 'top';
        g.fillText(
          cfg.mode === 'cbf' ? '二维安全集与 CBF-QP 向量投影' : '二维物理平面：开环分块漂移与越界',
          ox,
          4
        );
      },
    });

    /* 右画布：任务视界 H 上的成功率对比（开环 p^H 指数衰减 vs 闭环 RL + CBF）。 */
    ctx.canvas({
      parent: rightPane,
      aspect: 0.78,
      maxHeight: 295,
      minHeight: 220,
      label: '任务视界 H 上开环 p 的 H 次方衰减与闭环 RL 加 CBF 恢复成功率对比曲线',
      draw(g, w, h) {
        const Cc = ctx.colors();
        const ax = ctx.plot(g, w, h, {
          series: [
            { data: hCurve.openPts, color: Cc.series[2], width: 2.1, dash: [5, 3] },
            { data: hCurve.closedPts, color: Cc.series[0], width: 2.4 },
          ],
          xmin: 1,
          xmax: 60,
          ymin: 0,
          ymax: 1.04,
          xlabel: '任务视界 H（步）',
          ylabel: '长视界成功率',
          xticks: 5,
          yticks: 4,
          pad: { l: 44, t: 24, b: 30 },
        });

        /* 当前视界 H 竖线与两曲线交点。 */
        const xH = ax.X(cfg.H);
        const yOpen = ax.Y(hCurve.openAtH);
        const yClosed = ax.Y(hCurve.closedAtH);

        g.strokeStyle = Cc.rule;
        g.lineWidth = 1.3;
        g.setLineDash([3, 3]);
        g.beginPath();
        g.moveTo(xH, ax.P.t);
        g.lineTo(xH, h - ax.P.b);
        g.stroke();
        g.setLineDash([]);

        /* 成功率增益竖向标尺。 */
        g.strokeStyle = Cc.series[3];
        g.lineWidth = 2.0;
        g.beginPath();
        g.moveTo(xH, yOpen);
        g.lineTo(xH, yClosed);
        g.stroke();

        for (const [py, col] of [[yOpen, Cc.series[2]], [yClosed, Cc.series[0]]]) {
          g.fillStyle = col;
          g.beginPath();
          g.arc(xH, py, 4.6, 0, Math.PI * 2);
          g.fill();
          g.strokeStyle = Cc.bg;
          g.lineWidth = 1.4;
          g.stroke();
        }

        const alignRight = cfg.H > 40;
        const tx = xH + (alignRight ? -7 : 7);
        g.font = ctx.font(10, 600, true);
        g.textAlign = alignRight ? 'right' : 'left';
        g.textBaseline = 'middle';
        g.fillStyle = Cc.series[0];
        g.fillText(`闭环 ${(hCurve.closedAtH * 100).toFixed(0)}%`, tx, yClosed);
        g.fillStyle = Cc.series[2];
        g.fillText(`开环 ${(hCurve.openAtH * 100).toFixed(0)}%`, tx, yOpen + (Math.abs(yOpen - yClosed) < 16 ? 13 : 0));

        g.fillStyle = Cc.soft;
        g.font = ctx.font(11.5, 600);
        g.textAlign = 'left';
        g.textBaseline = 'top';
        g.fillText('视界复合误差：开环 pᴴ 衰减 vs 闭环恢复', ax.P.l + 4, 3);
      },
    });

    function renderAll() {
      const snap = traj.trace[stepIdx];
      const safeCol = snap.minHSoFar < 0 ? 'var(--warn)' : 'var(--d4)';
      const activeLabel = cfg.mode === 'open'
        ? '未启用安全投影'
        : (snap.cbfActive ? '安全约束激活（已投影）' : '安全裕度充足（沿用标称动作）');
      const uDiff = norm2([snap.uSafe[0] - snap.uNom[0], snap.uSafe[1] - snap.uNom[1]]);

      read.innerHTML =
        `步数 <b>${snap.t}</b>/${WORLD.maxSteps}　` +
        `最小安全裕度 min B(x) = <b style="color:${safeCol}">${snap.minHSoFar.toFixed(2)}</b>　` +
        `累计投影代价 <b>${snap.cumProjCost.toFixed(2)}</b>　` +
        `开环 p<sup>H</sup> = <b style="color:var(--warn)">${(hCurve.openAtH * 100).toFixed(1)}%</b>　` +
        `闭环安全成功率 <b style="color:var(--d4)">${(hCurve.closedAtH * 100).toFixed(1)}%</b>`;

      const modeSummary = cfg.mode === 'cbf'
        ? (traj.violations === 0
          ? '全程满足前向不变性 B(x_t) ≥ 0，零越界抵达安全走廊'
          : `高执行时延（d = ${cfg.d}）突破局部裕度，出现 ${traj.violations} 步轻度越界，建议降低 α_B 或减小时延`)
        : (traj.violations > 0
          ? `开环动作分块无在线安全障碍过滤，轨迹穿入障碍区共 ${traj.violations} 步（min B = ${traj.minH.toFixed(2)}）`
          : '当前低扰动工况下未触碰障碍，但缺乏形式安全保证');

      box.set([
        ['当前状态与控制障碍函数值', `x_t = (${snap.x[0].toFixed(2)}, ${snap.x[1].toFixed(2)})，B(x_t) = ${snap.hVal.toFixed(2)}（${snap.hVal >= 0 ? '位于安全集内' : '已越入障碍区'}）`],
        ['CBF-QP 约束检验', `∇B^T u_π + α_B B − γ_d = ${snap.lhs.toFixed(2)} → ${activeLabel}，修正幅值 ‖u_{safe} − u_π‖ = ${uDiff.toFixed(2)}`],
        ['长视界复合误差（H = ' + cfg.H + '）', `开环 p_{eff}^H = ${hCurve.pOpenStep.toFixed(3)}^{${cfg.H}} = ${(hCurve.openAtH * 100).toFixed(1)}% vs 闭环恢复率 ${(hCurve.recoveryRate * 100).toFixed(0)}% → 成功率 ${(hCurve.closedAtH * 100).toFixed(1)}%`],
        ['轨迹安全结论', modeSummary],
      ], `控制障碍函数与视界诊断（t = ${snap.t}）`);

      ctx.redraw();
    }

    function recompute(resetStep) {
      traj = simulateTrajectory(cfg);
      hCurve = horizonSuccessCurve(cfg);
      stepIdx = resetStep ? 0 : clamp(stepIdx, 0, WORLD.maxSteps);
      renderAll();
    }

    renderAll();
  });
})();
