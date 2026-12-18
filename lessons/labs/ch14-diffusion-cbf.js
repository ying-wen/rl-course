/* ==========================================================================
   Chapter 14 Flagship Lab (v3.0):
   Diffusion Multimodal Denoising & Keyboard-Controlled 2D CBF Safety Barrier
   - Mode 1 (diffusion): 240-particle exact score-based reverse-time
     probability-flow ODE (VP-SDE) on a 2-component Gaussian mixture around a
     draggable obstacle, contrasted with L2/MSE mean trajectory collapse.
   - Mode 2 (cbf): Interactive 2D single-integrator robot (WASD / Arrows /
     click-to-goal / calm autopilot) with 3 draggable obstacles and exact
     multi-obstacle QP-CBF projection via Dykstra's algorithm.
   Aligns with Slides v2.1 Academic Blue palette and window.RLLab contract.
   ========================================================================== */
(function (global) {
  "use strict";

  const FONT_SANS =
    '-apple-system, BlinkMacSystemFont, "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", "Noto Sans CJK SC", "Segoe UI", sans-serif';
  const FONT_SERIF = 'Georgia, "Times New Roman", "STIXGeneral", serif';
  const FONT_MONO =
    'ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace';

  const FORMULA_DIFFUSION =
    "\\mathbf{a}_{k-1} = \\mathbf{a}_k + \\Delta t\\,\\nabla_{\\mathbf{a}}\\log p_t(\\mathbf{a}_k \\mid \\mathbf{s}) + \\sigma_k\\boldsymbol{\\epsilon},\\quad \\hat{\\mathbf{a}}_{\\mathrm{MSE}} = \\mathbb{E}[\\mathbf{a}\\mid\\mathbf{s}]";
  const FORMULA_CBF =
    "\\mathbf{u}_{\\mathrm{safe}} = \\arg\\min_{\\mathbf{u}} \\tfrac{1}{2}\\|\\mathbf{u}-\\mathbf{u}_{\\mathrm{nom}}\\|^2 \\quad\\text{s.t.}\\quad \\nabla h(\\mathbf{x})\\cdot\\mathbf{u} + \\alpha\\,h(\\mathbf{x}) \\ge 0";

  const HINT_DIFFUSION =
    "拖动中央障碍物 $O$ 或调节双峰权重，观察 240 个粒子沿实时得分场 $\\nabla\\log p_t$ 分裂为上下两条可行通道，并与 MSE 均值轨迹对比。";
  const HINT_CBF =
    "按 WASD 或方向键直接操控机器人，点击画布空白处设置目标点，拖动任意圆形障碍物可实时更新安全边界。";

  /* ---------- Small Math & Canvas Utilities ---------- */
  function fmtSigned(v) {
    const clean = Math.abs(v) < 0.0045 ? 0 : v;
    return (clean >= 0 ? "+" : "") + clean.toFixed(2);
  }

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function lerp(a, b, t) {
    return a + (b - a) * t;
  }

  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6d2b79f5) >>> 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function hexToRgb(hex) {
    const m = /^#?([0-9a-f]{6})$/i.exec(String(hex || "").trim());
    if (!m) return [30, 64, 175];
    const n = parseInt(m[1], 16);
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  }

  function rgbaMix(cA, cB, t, alpha) {
    const k = clamp(t, 0, 1);
    const r = Math.round(cA[0] + (cB[0] - cA[0]) * k);
    const g = Math.round(cA[1] + (cB[1] - cA[1]) * k);
    const b = Math.round(cA[2] + (cB[2] - cA[2]) * k);
    return "rgba(" + r + "," + g + "," + b + "," + alpha.toFixed(3) + ")";
  }

  function roundRectPath(ctx, x, y, w, h, r) {
    const rr = Math.min(r, w * 0.5, h * 0.5);
    ctx.beginPath();
    ctx.moveTo(x + rr, y);
    ctx.arcTo(x + w, y, x + w, y + h, rr);
    ctx.arcTo(x + w, y + h, x, y + h, rr);
    ctx.arcTo(x, y + h, x, y, rr);
    ctx.arcTo(x, y, x + w, y, rr);
    ctx.closePath();
  }

  function drawPill(ctx, cx, cy, text, opts) {
    const font = (opts && opts.font) || "600 11.5px " + FONT_SANS;
    const padX = (opts && opts.padX) != null ? opts.padX : 10;
    const h = (opts && opts.h) != null ? opts.h : 24;
    const fill = (opts && opts.fill) || "rgba(255,255,255,0.94)";
    const stroke = (opts && opts.stroke) || "#CBD5E1";
    const strokeW = (opts && opts.strokeW) != null ? opts.strokeW : 1.1;
    const color = (opts && opts.color) || "#0F172A";
    const align = (opts && opts.align) || "center";
    const radius = (opts && opts.radius) != null ? opts.radius : h * 0.5;

    ctx.save();
    ctx.font = font;
    const tw = ctx.measureText ? ctx.measureText(text).width : text.length * 7;
    const w = tw + padX * 2;
    const rx = align === "left" ? cx : align === "right" ? cx - w : cx - w * 0.5;
    const ry = cy - h * 0.5;

    if (opts && opts.shadow) {
      ctx.fillStyle = "rgba(15,23,42,0.06)";
      roundRectPath(ctx, rx, ry + 1.5, w, h, radius);
      ctx.fill();
    }

    roundRectPath(ctx, rx, ry, w, h, radius);
    ctx.fillStyle = fill;
    ctx.fill();
    if (stroke && strokeW > 0) {
      ctx.lineWidth = strokeW;
      ctx.strokeStyle = stroke;
      ctx.stroke();
    }

    ctx.fillStyle = color;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(text, rx + w * 0.5, cy + 0.5);
    ctx.restore();
    return { x: rx, y: ry, w: w, h: h };
  }

  function drawArrow(ctx, x0, y0, x1, y1, opts) {
    const dx = x1 - x0;
    const dy = y1 - y0;
    const len = Math.hypot(dx, dy);
    if (len < 1.5) return;
    const color = (opts && opts.color) || "#0F172A";
    const lineWidth = (opts && opts.lineWidth) || 2;
    const headLen = Math.min((opts && opts.headLen) || 9, len * 0.65);
    const headAngle = (opts && opts.headAngle) || 0.44;
    const dash = (opts && opts.dash) || null;
    const angle = Math.atan2(dy, dx);
    const shaftEndX = x1 - Math.cos(angle) * (headLen * 0.72);
    const shaftEndY = y1 - Math.sin(angle) * (headLen * 0.72);

    ctx.save();
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = lineWidth;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    ctx.beginPath();
    if (dash) ctx.setLineDash(dash);
    ctx.moveTo(x0, y0);
    ctx.lineTo(shaftEndX, shaftEndY);
    ctx.stroke();
    if (dash) ctx.setLineDash([]);

    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(
      x1 - headLen * Math.cos(angle - headAngle),
      y1 - headLen * Math.sin(angle - headAngle)
    );
    ctx.lineTo(
      x1 - headLen * Math.cos(angle + headAngle),
      y1 - headLen * Math.sin(angle + headAngle)
    );
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  function drawHatchedDisk(ctx, sx, sy, sr, opts) {
    const active = !!(opts && opts.active);
    const danger = !!(opts && opts.danger);
    const hovered = !!(opts && opts.hovered);
    const border =
      (opts && opts.border) ||
      (danger ? "#B91C1C" : hovered || active ? "#1E40AF" : "#475569");
    const hatchColor = danger
      ? "rgba(185,28,28,0.16)"
      : active
      ? "rgba(15,118,110,0.18)"
      : "rgba(100,116,139,0.20)";

    ctx.save();
    // Subtle ground shadow
    ctx.beginPath();
    ctx.arc(sx, sy + 2.5, sr + 0.5, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(15,23,42,0.08)";
    ctx.fill();

    // Base frosted slate-white fill
    ctx.beginPath();
    ctx.arc(sx, sy, sr, 0, Math.PI * 2);
    const grad = ctx.createRadialGradient(
      sx - sr * 0.28,
      sy - sr * 0.28,
      sr * 0.1,
      sx,
      sy,
      sr
    );
    if (danger) {
      grad.addColorStop(0, "#FEF2F2");
      grad.addColorStop(1, "#FEE2E2");
    } else {
      grad.addColorStop(0, "#F8FAFC");
      grad.addColorStop(1, "#E2E8F0");
    }
    ctx.fillStyle = grad;
    ctx.fill();

    // Clipped diagonal architectural hatching
    ctx.save();
    ctx.beginPath();
    ctx.arc(sx, sy, Math.max(1, sr - 1), 0, Math.PI * 2);
    ctx.clip();
    ctx.strokeStyle = hatchColor;
    ctx.lineWidth = 1.1;
    const step = 10;
    ctx.beginPath();
    for (let d = -sr * 2.2; d <= sr * 2.2; d += step) {
      ctx.moveTo(sx + d - sr, sy + sr);
      ctx.lineTo(sx + d + sr, sy - sr);
    }
    ctx.stroke();
    ctx.restore();

    // Crisp rim
    ctx.beginPath();
    ctx.arc(sx, sy, sr, 0, Math.PI * 2);
    ctx.lineWidth = hovered || active ? 2.4 : 2.0;
    ctx.strokeStyle = border;
    ctx.stroke();

    // Subtle inner highlight ring
    ctx.beginPath();
    ctx.arc(sx, sy, Math.max(1, sr - 2.6), 0, Math.PI * 2);
    ctx.lineWidth = 0.8;
    ctx.strokeStyle = "rgba(255,255,255,0.72)";
    ctx.stroke();
    ctx.restore();
  }

  /* ---------- Mode 1 Math: Exact VP-SDE 2-Component GMM Score & ODE ---------- */
  const DIFF_N = 240;
  const DIFF_START = { x: -3.05, y: 0.0 };
  const DIFF_GOAL = { x: 3.05, y: 0.0 };
  const DIFF_OBS_R = 0.68;
  const DIFF_CLEARANCE = DIFF_OBS_R + 0.50; // 1.18
  const DIFF_SIGMA0 = 0.135;
  const DIFF_SIGMA_P = 0.88;
  const DIFF_BETA_MIN = 0.12;
  const DIFF_BETA_MAX = 9.4;
  const DIFF_SWEEP_SEC = 5.0;
  const DIFF_PAUSE_SEC = 2.4;
  const DIFF_TAIL_LEN = 7;

  function vpSchedule(t) {
    const tc = clamp(t, 0, 1);
    const beta = DIFF_BETA_MIN + tc * (DIFF_BETA_MAX - DIFF_BETA_MIN);
    const integral =
      DIFF_BETA_MIN * tc + 0.5 * (DIFF_BETA_MAX - DIFF_BETA_MIN) * tc * tc;
    const alphaBar = Math.exp(-integral);
    const sqrtAlphaBar = Math.exp(-0.5 * integral);
    const varT =
      alphaBar * DIFF_SIGMA0 * DIFF_SIGMA0 +
      (1 - alphaBar) * DIFF_SIGMA_P * DIFF_SIGMA_P;
    return { beta, alphaBar, sqrtAlphaBar, varT, sigmaT: Math.sqrt(varT) };
  }

  function diffModes(obs) {
    const mx = obs.x;
    const topY = obs.y + DIFF_CLEARANCE;
    const botY = obs.y - DIFF_CLEARANCE;
    return { mx, topY, botY };
  }

  // Exact closed-form score grad_y log p_t(y) and posterior r1 = p_t(top | y)
  function evalScore(yx, yy, t, obs, bias, out) {
    const sc = vpSchedule(t);
    const sa = sc.sqrtAlphaBar;
    const invVar = 1 / sc.varT;
    const halfInvVar = 0.5 * invVar;
    const w1 = clamp(bias, 1e-4, 1 - 1e-4);
    const w2 = 1 - w1;

    const m1x = sa * obs.x;
    const m1y = sa * (obs.y + DIFF_CLEARANCE);
    const m2x = m1x;
    const m2y = sa * (obs.y - DIFF_CLEARANCE);

    const dx1 = yx - m1x;
    const dy1 = yy - m1y;
    const dx2 = yx - m2x;
    const dy2 = yy - m2y;

    const lp1 = Math.log(w1) - (dx1 * dx1 + dy1 * dy1) * halfInvVar;
    const lp2 = Math.log(w2) - (dx2 * dx2 + dy2 * dy2) * halfInvVar;
    const lmax = lp1 > lp2 ? lp1 : lp2;
    const e1 = Math.exp(lp1 - lmax);
    const e2 = Math.exp(lp2 - lmax);
    const r1 = e1 / (e1 + e2);
    const r2 = 1 - r1;

    const ex = r1 * m1x + r2 * m2x;
    const ey = r1 * m1y + r2 * m2y;
    const sx = (ex - yx) * invVar;
    const sy = (ey - yy) * invVar;

    // Exact probability-flow ODE forward drift dy/dt = -0.5 * beta * (y + sigma_p^2 * score)
    const coeff = -0.5 * sc.beta;
    const sp2 = DIFF_SIGMA_P * DIFF_SIGMA_P;
    out.sx = sx;
    out.sy = sy;
    out.r1 = r1;
    out.fx = coeff * (yx + sp2 * sx);
    out.fy = coeff * (yy + sp2 * sy);
    return out;
  }

  // Exact analytical saddle ridge y where p_t(top | y) = 0.5
  function evalSaddleY(t, obs, bias) {
    const sc = vpSchedule(t);
    const sa = sc.sqrtAlphaBar;
    const m1y = sa * (obs.y + DIFF_CLEARANCE);
    const m2y = sa * (obs.y - DIFF_CLEARANCE);
    const gap = m1y - m2y;
    if (Math.abs(gap) < 1e-5) return null;
    const w1 = clamp(bias, 1e-4, 1 - 1e-4);
    return 0.5 * (m1y + m2y) - (sc.varT / gap) * Math.log(w1 / (1 - w1));
  }

  // Two-segment C1/G1 smooth cubic Bezier passing strictly through waypoint (yx, yy)
  function evalTrajectoryControls(yx, yy) {
    const sx = DIFF_START.x;
    const sy = DIFF_START.y;
    const gx = DIFF_GOAL.x;
    const gy = DIFF_GOAL.y;
    const dlx = yx - sx;
    const drx = gx - yx;
    return {
      q1x: sx + 0.36 * dlx,
      q1y: sy + 0.22 * (yy - sy),
      q2x: yx - 0.42 * dlx,
      q2y: yy,
      r1x: yx + 0.42 * drx,
      r1y: yy,
      r2x: gx - 0.36 * drx,
      r2y: gy + 0.22 * (yy - gy),
    };
  }

  function cubicPt(p0, p1, p2, p3, u) {
    const mu = 1 - u;
    return (
      mu * mu * mu * p0 +
      3 * mu * mu * u * p1 +
      3 * mu * u * u * p2 +
      u * u * u * p3
    );
  }

  // Check geometric collision of 2-segment cubic Bezier trajectory against circle obstacle
  function trajectoryHitsObstacle(yx, yy, obs, radiusPad) {
    const rad = obs.r + (radiusPad || 0);
    const rad2 = rad * rad;
    // Fast waypoint check
    const dwx = yx - obs.x;
    const dwy = yy - obs.y;
    if (dwx * dwx + dwy * dwy < rad2) return true;

    const c = evalTrajectoryControls(yx, yy);
    const sx = DIFF_START.x;
    const sy = DIFF_START.y;
    const gx = DIFF_GOAL.x;
    const gy = DIFF_GOAL.y;
    const N = 8;
    for (let i = 1; i < N; i++) {
      const u = i / N;
      const lx = cubicPt(sx, c.q1x, c.q2x, yx, u);
      const ly = cubicPt(sy, c.q1y, c.q2y, yy, u);
      const dlx = lx - obs.x;
      const dly = ly - obs.y;
      if (dlx * dlx + dly * dly < rad2) return true;

      const rx = cubicPt(yx, c.r1x, c.r2x, gx, u);
      const ry = cubicPt(yy, c.r1y, c.r2y, gy, u);
      const drx = rx - obs.x;
      const dry = ry - obs.y;
      if (drx * drx + dry * dry < rad2) return true;
    }
    return false;
  }

  function traceTrajectoryScreen(ctx, toSX, toSY, yx, yy) {
    const c = evalTrajectoryControls(yx, yy);
    ctx.moveTo(toSX(DIFF_START.x), toSY(DIFF_START.y));
    ctx.bezierCurveTo(
      toSX(c.q1x),
      toSY(c.q1y),
      toSX(c.q2x),
      toSY(c.q2y),
      toSX(yx),
      toSY(yy)
    );
    ctx.bezierCurveTo(
      toSX(c.r1x),
      toSY(c.r1y),
      toSX(c.r2x),
      toSY(c.r2y),
      toSX(DIFF_GOAL.x),
      toSY(DIFF_GOAL.y)
    );
  }

  /* ---------- Mode 2 Math: Exact Multi-Obstacle QP-CBF (Dykstra) ---------- */
  const ROBOT_R = 0.22;
  const CBF_U_MAX = 2.15;
  const CBF_KP = 2.05;
  const CBF_TRAIL_MAX = 210;
  const CBF_HIST_MAX = 150;

  function defaultCbfObstacles() {
    return [
      { id: "O₁", x: -0.85, y: -0.05, r: 0.56 },
      { id: "O₂", x: 1.05, y: 0.88, r: 0.48 },
      { id: "O₃", x: 0.95, y: -0.92, r: 0.52 },
    ];
  }

  // Exact Dykstra's Euclidean projection onto { u in R^2 : a_i . u >= b_i }
  function solveCbfQp(x, y, uNomX, uNomY, obstacles, alpha) {
    const m = obstacles.length;
    const ax = [];
    const ay = [];
    const a2 = [];
    const b = [];
    const hs = [];

    let minH = Infinity;
    let minIdx = 0;
    for (let i = 0; i < m; i++) {
      const ob = obstacles[i];
      const dx = x - ob.x;
      const dy = y - ob.y;
      const R = ob.r + ROBOT_R;
      const h = dx * dx + dy * dy - R * R;
      hs.push(h);
      if (h < minH) {
        minH = h;
        minIdx = i;
      }
      ax.push(2 * dx);
      ay.push(2 * dy);
      a2.push(4 * (dx * dx + dy * dy));
      b.push(-alpha * h);
    }

    let ux = uNomX;
    let uy = uNomY;
    const px = new Array(m).fill(0);
    const py = new Array(m).fill(0);
    const ITERS = 14;
    for (let it = 0; it < ITERS; it++) {
      let maxStep = 0;
      for (let i = 0; i < m; i++) {
        if (a2[i] < 1e-10) continue;
        const sx = ux + px[i];
        const sy = uy + py[i];
        const dot = ax[i] * sx + ay[i] * sy;
        let nx = sx;
        let ny = sy;
        if (dot < b[i]) {
          const lam = (b[i] - dot) / a2[i];
          nx = sx + lam * ax[i];
          ny = sy + lam * ay[i];
        }
        px[i] = sx - nx;
        py[i] = sy - ny;
        const step = Math.hypot(nx - ux, ny - uy);
        if (step > maxStep) maxStep = step;
        ux = nx;
        uy = ny;
      }
      if (maxStep < 1e-7) break;
    }

    // Identify constraints actively clamping u_safe (non-zero dual or tight margin with violation of u_nom)
    const active = new Array(m).fill(false);
    for (let i = 0; i < m; i++) {
      const nomViol = ax[i] * uNomX + ay[i] * uNomY < b[i] - 1e-3;
      const dualMag = Math.hypot(px[i], py[i]);
      const tight = ax[i] * ux + ay[i] * uy <= b[i] + 0.03;
      active[i] = dualMag > 1e-3 || (nomViol && tight);
    }

    // Guard against infeasible opposing-obstacle overlap if user sandwiches the robot
    const uLim = CBF_U_MAX * 2.1;
    const uNorm = Math.hypot(ux, uy);
    if (uNorm > uLim) {
      ux = (ux / uNorm) * uLim;
      uy = (uy / uNorm) * uLim;
    }

    const duX = ux - uNomX;
    const duY = uy - uNomY;
    const duNorm = Math.hypot(duX, duY);

    return {
      uSafeX: ux,
      uSafeY: uy,
      duX,
      duY,
      duNorm,
      intervened: duNorm > 0.035,
      hs,
      minH,
      minIdx,
      active,
    };
  }

  // Exact radius at which nominal max speed toward obstacle center first activates CBF:
  // alpha * (r^2 - R^2) = 2 * r * uMax
  function cbfActivationRadius(R, alpha, uMax) {
    const a = Math.max(0.2, alpha);
    const k = uMax / a;
    return k + Math.sqrt(k * k + R * R);
  }

  /* ---------- Key & Pointer Normalization ---------- */
  function mapKeyToDir(key, code) {
    const k = String(key || "").toLowerCase();
    const c = String(code || "");
    if (k === "w" || k === "arrowup" || c === "KeyW" || c === "ArrowUp") return "up";
    if (k === "s" || k === "arrowdown" || c === "KeyS" || c === "ArrowDown") return "down";
    if (k === "a" || k === "arrowleft" || c === "KeyA" || c === "ArrowLeft") return "left";
    if (k === "d" || k === "arrowright" || c === "KeyD" || c === "ArrowRight") return "right";
    return null;
  }

  function normalizePointer(a, b, c, d, canvas) {
    let type = "";
    let x = NaN;
    let y = NaN;
    let ev = null;
    if (a && typeof a === "object") {
      type = String(a.type || "");
      x = Number(a.x);
      y = Number(a.y);
      ev = a.originalEvent || a.event || a;
    } else {
      type = String(a || "");
      x = Number(b);
      y = Number(c);
      ev = d || null;
    }
    type = type.toLowerCase();
    if (type === "pointerdown" || type === "mousedown") type = "down";
    else if (type === "pointermove" || type === "mousemove") type = "move";
    else if (type === "pointerup" || type === "mouseup") type = "up";
    else if (
      type === "leave" ||
      type === "pointercancel" ||
      type === "pointerleave" ||
      type === "mouseleave"
    ) {
      type = "cancel";
    }
    if ((!Number.isFinite(x) || !Number.isFinite(y)) && ev && canvas && canvas.getBoundingClientRect) {
      const rect = canvas.getBoundingClientRect();
      x = (ev.clientX || 0) - rect.left;
      y = (ev.clientY || 0) - rect.top;
    }
    return { type, x, y, ev };
  }

  function normalizeKey(a, b, c) {
    let type = "";
    let key = "";
    let code = "";
    let ev = null;
    if (a && typeof a === "object") {
      type = String(a.type || (a.down === false ? "up" : "down"));
      key = a.key != null ? a.key : "";
      code = a.code != null ? a.code : "";
      ev = a.originalEvent || a.event || a;
    } else if (typeof b === "boolean") {
      key = String(a || "");
      type = b ? "down" : "up";
      ev = c || null;
    } else {
      type = String(a || "");
      key = b != null ? String(b) : "";
      ev = c || null;
      code = (ev && ev.code) || key;
    }
    type = type.toLowerCase();
    if (type === "keydown") type = "down";
    else if (type === "keyup") type = "up";
    return { type, key, code, ev };
  }

  /* ---------- Lab Specification ---------- */
  const LAB_SPEC = {
    id: "ch14-diffusion-cbf",
    chapter: 14,
    title: "Diffusion 多模态去噪与键盘可操控 2D CBF 安全屏障",
    subtitle:
      "一键切换两套真实 60 FPS 物理微世界：观察 240 个粒子如何绕障分裂成双峰可行轨迹（对比 MSE 均值撞墙），或用方向键/WASD 故意撞向障碍感受精确 QP-CBF 安全偏转",
    tag: "具身控制与安全 · 真物理可操控",
    controls: [
      {
        id: "mode",
        type: "select",
        label: "微世界",
        options: [
          { value: "diffusion", label: "Diffusion 多模态去噪" },
          { value: "cbf", label: "CBF 键盘安全屏障" },
        ],
        default: "diffusion",
      },
      { id: "showMse", type: "toggle", label: "显示 MSE 均值崩溃", default: true },
      { id: "cbfOn", type: "toggle", label: "开启 CBF 安全滤波", default: true },
      {
        id: "gamma",
        type: "slider",
        label: "保守度 $\\alpha$ (CBF)",
        min: 0.4,
        max: 4.5,
        step: 0.1,
        default: 1.6,
        format: function (v) {
          return Number(v).toFixed(1);
        },
      },
      {
        id: "bias",
        type: "slider",
        label: "双峰权重（上/下）",
        min: 0.15,
        max: 0.85,
        step: 0.05,
        default: 0.5,
        format: function (v) {
          return Math.round(Number(v) * 100) + "%";
        },
      },
      { id: "replay", type: "button", label: "重新撒噪 / 复位", tone: "primary" },
    ],

    mount: function mount(host) {
      const H = host || {};
      const canvas = H.canvas || null;
      const baseCtx = H.ctx || (canvas && canvas.getContext ? canvas.getContext("2d") : null);

      const C = Object.assign(
        {
          brand: "#1E40AF",
          brandLight: "#3B82F6",
          navy: "#0F172A",
          ink: "#111827",
          slate: "#334155",
          muted: "#4B5563",
          subtle: "#64748B",
          teal: "#0F766E",
          tealLight: "#14B8A6",
          tealPale: "#F0FDFA",
          gold: "#B45309",
          goldLight: "#D97706",
          goldPale: "#FFFBEB",
          red: "#B91C1C",
          redLight: "#EF4444",
          redPale: "#FEF2F2",
          green: "#15803D",
          greenLight: "#22C55E",
          greenPale: "#F0FDF4",
          pale: "#EFF6FF",
          rule: "#CBD5E1",
          white: "#FFFFFF",
        },
        H.P || {}
      );

      const RGB_TEAL = hexToRgb(C.teal);
      const RGB_TEAL_LIGHT = hexToRgb(C.tealLight);
      const RGB_BRAND = hexToRgb(C.brand);
      const RGB_BRAND_LIGHT = hexToRgb(C.brandLight);
      const RGB_SLATE = hexToRgb(C.subtle);
      const RGB_RED = hexToRgb(C.red);

      function readParam(id, fallback) {
        if (H.store) {
          if (typeof H.store.get === "function") {
            const v = H.store.get(id);
            if (v !== undefined) return v;
          }
          if (H.store[id] !== undefined) return H.store[id];
        }
        return fallback;
      }

      const params = {
        mode: readParam("mode", "diffusion") === "cbf" ? "cbf" : "diffusion",
        showMse: Boolean(readParam("showMse", true)),
        cbfOn: Boolean(readParam("cbfOn", true)),
        gamma: clamp(Number(readParam("gamma", 1.6)) || 1.6, 0.4, 4.5),
        bias: clamp(Number(readParam("bias", 0.5)) || 0.5, 0.15, 0.85),
      };

      let viewW = H.width || (canvas && canvas.clientWidth) || 960;
      let viewH = H.height || (canvas && canvas.clientHeight) || 540;
      let animClock = 0;
      let metricsAccum = 0;
      let metricsDirty = true;

      /* ---------- Viewport Transform (Uniform Aspect, Math Y-Up) ---------- */
      function getTransform(w, h) {
        const W = Math.max(120, w || viewW || 960);
        const Hh = Math.max(120, h || viewH || 540);
        const scale = Math.min(W / 8.2, Hh / 4.85);
        const cx = W * 0.5;
        const cy = Hh * 0.485;
        return {
          W,
          H: Hh,
          scale,
          cx,
          cy,
          halfW: (W * 0.5) / scale,
          halfH: (Hh * 0.5) / scale,
          toSX: function (wx) {
            return cx + wx * scale;
          },
          toSY: function (wy) {
            return cy - wy * scale;
          },
          toWX: function (sx) {
            return (sx - cx) / scale;
          },
          toWY: function (sy) {
            return (cy - sy) / scale;
          },
        };
      }

      /* ---------- Mode 1 State: Diffusion ---------- */
      const diff = {
        seed: 20260414,
        t: 0.36,
        pauseTimer: 0,
        fadeIn: 1,
        obs: { x: 0.0, y: 0.0, r: DIFF_OBS_R },
        draggingObs: false,
        hoverObs: false,
        dragOffX: 0,
        dragOffY: 0,
        pointerDownSX: 0,
        pointerDownSY: 0,
        particles: [],
        topCount: 120,
        safeCount: 240,
        mseCollides: true,
        mseY: 0,
      };

      const tmpScore = { sx: 0, sy: 0, r1: 0.5, fx: 0, fy: 0 };
      const tmpScore2 = { sx: 0, sy: 0, r1: 0.5, fx: 0, fy: 0 };

      function sampleNoiseCloud(seed) {
        const rng = mulberry32(seed);
        const arr = new Array(DIFF_N);
        for (let i = 0; i < DIFF_N; i++) {
          const u1 = Math.max(1e-7, rng());
          const u2 = rng();
          const rad = Math.sqrt(-2 * Math.log(u1)) * DIFF_SIGMA_P;
          const ang = 2 * Math.PI * u2;
          const zx = clamp(rad * Math.cos(ang), -2.45, 2.45);
          const zy = clamp(rad * Math.sin(ang), -1.95, 1.95);
          arr[i] = {
            zx,
            zy,
            x: zx,
            y: zy,
            r1: params.bias,
            hit: false,
            tailX: [zx],
            tailY: [zy],
          };
        }
        diff.particles = arr;
      }

      function stepParticlesHeun(tFrom, tTo, recordTail) {
        const dtNeg = tTo - tFrom; // negative when denoising
        if (Math.abs(dtNeg) < 1e-8) return;
        const obs = diff.obs;
        const bias = params.bias;
        const pts = diff.particles;
        for (let i = 0; i < pts.length; i++) {
          const p = pts[i];
          evalScore(p.x, p.y, tFrom, obs, bias, tmpScore);
          const px = p.x + dtNeg * tmpScore.fx;
          const py = p.y + dtNeg * tmpScore.fy;
          evalScore(px, py, tTo, obs, bias, tmpScore2);
          p.x += 0.5 * dtNeg * (tmpScore.fx + tmpScore2.fx);
          p.y += 0.5 * dtNeg * (tmpScore.fy + tmpScore2.fy);
          p.r1 = tmpScore2.r1;
          if (recordTail) {
            p.tailX.push(p.x);
            p.tailY.push(p.y);
            if (p.tailX.length > DIFF_TAIL_LEN) {
              p.tailX.shift();
              p.tailY.shift();
            }
          }
        }
      }

      function recomputeDiffStats() {
        const obs = diff.obs;
        const pts = diff.particles;
        let top = 0;
        let safe = 0;
        for (let i = 0; i < pts.length; i++) {
          const p = pts[i];
          evalScore(p.x, p.y, diff.t, obs, params.bias, tmpScore);
          p.r1 = tmpScore.r1;
          if (p.r1 >= 0.5) top++;
          const hit = trajectoryHitsObstacle(p.x, p.y, obs, 0);
          p.hit = hit;
          if (!hit) safe++;
        }
        diff.topCount = top;
        diff.safeCount = safe;
        const modes = diffModes(obs);
        diff.mseY = params.bias * modes.topY + (1 - params.bias) * modes.botY;
        diff.mseCollides = trajectoryHitsObstacle(modes.mx, diff.mseY, obs, 0);
      }

      // Fast deterministic re-integration from t=1 down to targetT (< 0.5 ms in V8)
      function integrateDiffusionFromStart(targetT, steps) {
        const tEnd = clamp(targetT, 0, 1);
        const pts = diff.particles;
        for (let i = 0; i < pts.length; i++) {
          const p = pts[i];
          p.x = p.zx;
          p.y = p.zy;
          p.tailX = [p.zx];
          p.tailY = [p.zy];
        }
        diff.t = 1.0;
        const nSteps = Math.max(1, steps || Math.ceil((1 - tEnd) * 72));
        if (1 - tEnd > 1e-6) {
          const dt = (1 - tEnd) / nSteps;
          const tailStart = Math.max(0, nSteps - DIFF_TAIL_LEN * 2);
          for (let s = 0; s < nSteps; s++) {
            const t0 = 1 - s * dt;
            const t1 = s === nSteps - 1 ? tEnd : 1 - (s + 1) * dt;
            const rec = s >= tailStart && (s - tailStart) % 2 === 1;
            stepParticlesHeun(t0, t1, rec);
          }
        }
        diff.t = tEnd;
        recomputeDiffStats();
        metricsDirty = true;
      }

      function resetDiffusion(newSeed, startT) {
        if (newSeed) diff.seed = (diff.seed + 7919) >>> 0;
        sampleNoiseCloud(diff.seed);
        diff.pauseTimer = 0;
        diff.fadeIn = startT >= 0.99 ? 0.0 : 1.0;
        integrateDiffusionFromStart(startT != null ? startT : 1.0, 68);
      }

      /* ---------- Mode 2 State: CBF ---------- */
      const cbf = {
        x: -2.95,
        y: 0.08,
        heading: 0,
        goal: { x: 2.85, y: 0.02 },
        obstacles: defaultCbfObstacles(),
        ctrlMode: "autopilot", // "autopilot" | "goal" | "manual"
        autoLeg: 0,
        autoPause: 0,
        uNomX: 0,
        uNomY: 0,
        uSafeX: 0,
        uSafeY: 0,
        uAppX: 0,
        uAppY: 0,
        duX: 0,
        duY: 0,
        duNorm: 0,
        intervened: false,
        hs: [1, 1, 1],
        minH: 1,
        minIdx: 0,
        active: [false, false, false],
        wasInCollision: false,
        collisions: 0,
        trail: [],
        trailAccum: 0,
        hHist: [],
        histAccum: 0,
        draggingIdx: -1,
        hoverIdx: -1,
        dragOffX: 0,
        dragOffY: 0,
        pointerDownSX: 0,
        pointerDownSY: 0,
        pointerDownActive: false,
        pointerMoved: false,
        initializedLive: false,
      };

      const keys = { up: false, down: false, left: false, right: false };

      function clearKeys() {
        keys.up = false;
        keys.down = false;
        keys.left = false;
        keys.right = false;
      }

      function computeNominalVelocity() {
        const kx = (keys.right ? 1 : 0) - (keys.left ? 1 : 0);
        const ky = (keys.up ? 1 : 0) - (keys.down ? 1 : 0);
        if (kx !== 0 || ky !== 0) {
          const inv = 1 / Math.hypot(kx, ky);
          return { ux: kx * inv * CBF_U_MAX, uy: ky * inv * CBF_U_MAX };
        }
        if (cbf.ctrlMode === "manual") {
          return { ux: 0, uy: 0 };
        }
        const dx = cbf.goal.x - cbf.x;
        const dy = cbf.goal.y - cbf.y;
        const dist = Math.hypot(dx, dy);
        if (dist < 0.04) return { ux: 0, uy: 0 };
        const maxSpd = cbf.ctrlMode === "autopilot" ? CBF_U_MAX * 0.88 : CBF_U_MAX;
        const spd = Math.min(maxSpd, CBF_KP * dist);
        let ux = (dx / dist) * spd;
        let uy = (dy / dist) * spd;
        // Tiny tangential tie-breaker only in autopilot near exact unstable stagnation
        if (cbf.ctrlMode === "autopilot") {
          const ob0 = cbf.obstacles[0];
          const rx = cbf.x - ob0.x;
          const ry = cbf.y - ob0.y;
          const rn = Math.hypot(rx, ry);
          if (rn > 0.1 && rn < ob0.r + ROBOT_R + 0.35) {
            const cross = Math.abs(rx * dy - ry * dx) / (rn * dist);
            if (cross < 0.04) {
              const tx = -ry / rn;
              const ty = rx / rn;
              ux += tx * 0.14;
              uy += ty * 0.14;
            }
          }
        }
        return { ux, uy };
      }

      function refreshCbfSnapshot() {
        const lastNom = computeNominalVelocity();
        const lastQp = solveCbfQp(
          cbf.x,
          cbf.y,
          lastNom.ux,
          lastNom.uy,
          cbf.obstacles,
          params.gamma
        );
        cbf.uNomX = lastNom.ux;
        cbf.uNomY = lastNom.uy;
        cbf.uSafeX = lastQp.uSafeX;
        cbf.uSafeY = lastQp.uSafeY;
        cbf.uAppX = params.cbfOn ? lastQp.uSafeX : lastNom.ux;
        cbf.uAppY = params.cbfOn ? lastQp.uSafeY : lastNom.uy;
        cbf.duX = lastQp.duX;
        cbf.duY = lastQp.duY;
        cbf.duNorm = lastQp.duNorm;
        cbf.intervened = params.cbfOn && lastQp.intervened;
        cbf.hs = lastQp.hs;
        cbf.minH = lastQp.minH;
        cbf.minIdx = lastQp.minIdx;
        cbf.active = lastQp.active;
      }

      function stepCbfPhysics(dt) {
        const substeps = 4;
        const hdt = dt / substeps;
        let lastQp = null;
        let lastNom = { ux: 0, uy: 0 };

        for (let s = 0; s < substeps; s++) {
          lastNom = computeNominalVelocity();
          lastQp = solveCbfQp(
            cbf.x,
            cbf.y,
            lastNom.ux,
            lastNom.uy,
            cbf.obstacles,
            params.gamma
          );
          const appX = params.cbfOn ? lastQp.uSafeX : lastNom.ux;
          const appY = params.cbfOn ? lastQp.uSafeY : lastNom.uy;

          cbf.x += appX * hdt;
          cbf.y += appY * hdt;

          // Keep robot inside clean visible workspace bounds
          cbf.x = clamp(cbf.x, -3.72, 3.72);
          cbf.y = clamp(cbf.y, -1.96, 1.96);

          cbf.uAppX = appX;
          cbf.uAppY = appY;
        }

        // Refresh exact QP state at updated pose for crisp vector rendering
        refreshCbfSnapshot();

        const spdApp = Math.hypot(cbf.uAppX, cbf.uAppY);
        const spdNom = Math.hypot(cbf.uNomX, cbf.uNomY);
        if (spdApp > 0.08) {
          cbf.heading = Math.atan2(cbf.uAppY, cbf.uAppX);
        } else if (spdNom > 0.08) {
          cbf.heading = Math.atan2(cbf.uNomY, cbf.uNomX);
        }

        // Track collision rising edge (breach threshold avoids floating-point noise)
        const inCol = cbf.minH < -0.025 && cbf.draggingIdx === -1;
        if (inCol && !cbf.wasInCollision) {
          cbf.collisions++;
          metricsDirty = true;
        }
        cbf.wasInCollision = inCol;

        // Calm autopilot shuttling so the robot glides around obstacles continuously until user takes over
        if (cbf.ctrlMode === "autopilot") {
          const distG = Math.hypot(cbf.goal.x - cbf.x, cbf.goal.y - cbf.y);
          if (distG < 0.12) {
            cbf.autoPause += dt;
            if (cbf.autoPause > 1.35) {
              cbf.autoPause = 0;
              cbf.autoLeg = (cbf.autoLeg + 1) % 2;
              if (cbf.autoLeg === 0) {
                cbf.goal = { x: 2.85, y: 0.02 };
              } else {
                cbf.goal = { x: -2.95, y: -0.10 };
              }
            }
          } else {
            cbf.autoPause = 0;
          }
        }

        // Record smooth trail
        cbf.trailAccum += dt;
        if (cbf.trailAccum >= 0.024) {
          cbf.trailAccum = 0;
          const prev = cbf.trail.length ? cbf.trail[cbf.trail.length - 1] : null;
          if (!prev || Math.hypot(cbf.x - prev.x, cbf.y - prev.y) > 0.022) {
            cbf.trail.push({
              x: cbf.x,
              y: cbf.y,
              breach: cbf.minH < -0.025,
              active: cbf.intervened,
            });
            if (cbf.trail.length > CBF_TRAIL_MAX) cbf.trail.shift();
          }
        }

        // Record live h(x) sparkline history
        cbf.histAccum += dt;
        if (cbf.histAccum >= 0.032) {
          cbf.histAccum = 0;
          cbf.hHist.push(cbf.minH);
          if (cbf.hHist.length > CBF_HIST_MAX) cbf.hHist.shift();
        }
      }

      function resetCbf(preRollLive) {
        cbf.obstacles = defaultCbfObstacles();
        cbf.x = -2.95;
        cbf.y = 0.08;
        cbf.heading = 0;
        cbf.goal = { x: 2.85, y: 0.02 };
        cbf.ctrlMode = "autopilot";
        cbf.autoLeg = 0;
        cbf.autoPause = 0;
        cbf.wasInCollision = false;
        cbf.collisions = 0;
        cbf.trail = [{ x: cbf.x, y: cbf.y, breach: false, active: false }];
        cbf.trailAccum = 0;
        cbf.hHist = [];
        cbf.histAccum = 0;
        cbf.draggingIdx = -1;

        if (preRollLive) {
          // Pre-simulate ~1.5 s so on first entry the robot is already hugging and sliding along O1's barrier
          for (let i = 0; i < 92; i++) {
            stepCbfPhysics(1 / 60);
          }
        } else {
          stepCbfPhysics(1 / 240);
        }
        cbf.initializedLive = true;
        metricsDirty = true;
      }

      /* ---------- Host Formula / Hint / Metrics Sync ---------- */
      function syncModeChrome() {
        if (typeof H.setFormula === "function") {
          H.setFormula(params.mode === "diffusion" ? FORMULA_DIFFUSION : FORMULA_CBF);
        }
        if (typeof H.setHint === "function") {
          H.setHint(params.mode === "diffusion" ? HINT_DIFFUSION : HINT_CBF);
        }
        metricsDirty = true;
        pushMetrics();
      }

      function pushMetrics() {
        if (typeof H.setMetrics !== "function") return;
        if (params.mode === "diffusion") {
          const topPct = Math.round((diff.topCount / DIFF_N) * 100);
          const botPct = 100 - topPct;
          const safePct = ((diff.safeCount / DIFF_N) * 100).toFixed(1) + "%";
          const tLabel = diff.t <= 0.002 ? "0.00" : diff.t.toFixed(2);
          H.setMetrics([
            { label: "去噪步 t", value: tLabel, tone: "brand" },
            {
              label: "上/下分流",
              value: topPct + "% / " + botPct + "%",
              tone: "teal",
            },
            {
              label: "Diffusion 安全率",
              value: safePct,
              tone: diff.safeCount / DIFF_N >= 0.9 ? "green" : "gold",
            },
            {
              label: "MSE 状态",
              value: diff.mseCollides ? "碰撞失效" : "未碰撞",
              tone: diff.mseCollides ? "red" : "green",
            },
          ]);
        } else {
          const breach = cbf.minH < -0.025;
          const hText = fmtSigned(cbf.minH);
          let statusText = "安全（h ≥ 0）";
          let statusTone = "green";
          if (breach) {
            statusText = "越界穿透";
            statusTone = "red";
          } else if (!params.cbfOn) {
            statusText = "无滤波保护";
            statusTone = "gold";
          } else if (cbf.intervened) {
            statusText = "CBF 切向偏转";
            statusTone = "teal";
          }
          const shownDu = params.cbfOn ? cbf.duNorm : 0;
          H.setMetrics([
            {
              label: "最小 h(x)",
              value: hText,
              tone: breach ? "red" : cbf.minH < 0.25 ? "teal" : "green",
            },
            {
              label: "安全状态",
              value: statusText,
              tone: statusTone,
            },
            {
              label: "干预偏差 ‖Δu‖",
              value: shownDu.toFixed(2),
              tone: shownDu > 0.04 ? "gold" : "muted",
            },
            {
              label: "碰撞次数",
              value: String(cbf.collisions),
              tone: cbf.collisions > 0 ? "red" : "green",
            },
          ]);
        }
        metricsDirty = false;
      }

      /* ---------- Shared Background Grid ---------- */
      function drawWorkspaceBackground(ctx, tf) {
        ctx.fillStyle = C.white;
        ctx.fillRect(0, 0, tf.W, tf.H);

        // Ultra-subtle radial vignette toward corners keeping 92%+ pure white
        const vig = ctx.createRadialGradient(
          tf.cx,
          tf.cy,
          tf.scale * 1.4,
          tf.cx,
          tf.cy,
          Math.max(tf.W, tf.H) * 0.68
        );
        vig.addColorStop(0, "rgba(255,255,255,0)");
        vig.addColorStop(1, "rgba(241,245,249,0.52)");
        ctx.fillStyle = vig;
        ctx.fillRect(0, 0, tf.W, tf.H);

        // Subtle architectural coordinate grid (spacing 0.5 world units)
        const step = 0.5;
        const xMin = Math.floor(-tf.halfW / step) * step;
        const xMax = Math.ceil(tf.halfW / step) * step;
        const yMin = Math.floor(-tf.halfH / step) * step;
        const yMax = Math.ceil(tf.halfH / step) * step;

        ctx.save();
        ctx.lineWidth = 1;
        ctx.strokeStyle = "rgba(148,163,184,0.14)";
        ctx.beginPath();
        for (let gx = xMin; gx <= xMax + 1e-6; gx += step) {
          const sx = Math.round(tf.toSX(gx)) + 0.5;
          ctx.moveTo(sx, 0);
          ctx.lineTo(sx, tf.H);
        }
        for (let gy = yMin; gy <= yMax + 1e-6; gy += step) {
          const sy = Math.round(tf.toSY(gy)) + 0.5;
          ctx.moveTo(0, sy);
          ctx.lineTo(tf.W, sy);
        }
        ctx.stroke();

        // Faint primary axes through origin
        ctx.strokeStyle = "rgba(148,163,184,0.24)";
        ctx.beginPath();
        ctx.moveTo(0, Math.round(tf.cy) + 0.5);
        ctx.lineTo(tf.W, Math.round(tf.cy) + 0.5);
        ctx.moveTo(Math.round(tf.cx) + 0.5, 0);
        ctx.lineTo(Math.round(tf.cx) + 0.5, tf.H);
        ctx.stroke();
        ctx.restore();
      }

      /* ---------- Render Mode 1: Diffusion ---------- */
      function renderDiffusion(ctx, tf) {
        const obs = diff.obs;
        const modes = diffModes(obs);
        const sc = vpSchedule(diff.t);
        const fade = diff.fadeIn;

        // 1. Live score vector field grad_y log p_t(y)
        ctx.save();
        const fStep = 0.48;
        const fxMin = Math.ceil((-tf.halfW + 0.25) / fStep) * fStep;
        const fxMax = Math.floor((tf.halfW - 0.25) / fStep) * fStep;
        const fyMin = Math.ceil((-tf.halfH + 0.28) / fStep) * fStep;
        const fyMax = Math.floor((tf.halfH - 0.28) / fStep) * fStep;
        const refScale = 1.6 / Math.max(0.24, sc.sigmaT);
        const maxLenPx = fStep * 0.52 * tf.scale;

        ctx.lineWidth = 1.15;
        ctx.lineCap = "round";
        for (let wy = fyMin; wy <= fyMax + 1e-6; wy += fStep) {
          for (let wx = fxMin; wx <= fxMax + 1e-6; wx += fStep) {
            evalScore(wx, wy, diff.t, obs, params.bias, tmpScore);
            const mag = Math.hypot(tmpScore.sx, tmpScore.sy);
            if (mag < 1e-4) continue;
            const L = maxLenPx * Math.tanh(mag / refScale);
            if (L < 2.2) continue;
            const ux = tmpScore.sx / mag;
            const uy = -tmpScore.sy / mag; // screen y-down
            const sx = tf.toSX(wx);
            const sy = tf.toSY(wy);
            const x0 = sx - ux * L * 0.45;
            const y0 = sy - uy * L * 0.45;
            const x1 = sx + ux * L * 0.55;
            const y1 = sy + uy * L * 0.55;

            const dec = Math.abs(tmpScore.r1 - 0.5) * 2;
            const alpha = (0.10 + 0.16 * Math.tanh(mag / refScale)) * (0.65 + 0.35 * dec);
            const col = rgbaMix(RGB_BRAND_LIGHT, RGB_TEAL_LIGHT, tmpScore.r1, alpha);
            ctx.strokeStyle = col;
            ctx.beginPath();
            ctx.moveTo(x0, y0);
            ctx.lineTo(x1, y1);
            const ang = Math.atan2(uy, ux);
            const hl = Math.min(4.2, L * 0.42);
            ctx.moveTo(x1, y1);
            ctx.lineTo(x1 - hl * Math.cos(ang - 0.52), y1 - hl * Math.sin(ang - 0.52));
            ctx.moveTo(x1, y1);
            ctx.lineTo(x1 - hl * Math.cos(ang + 0.52), y1 - hl * Math.sin(ang + 0.52));
            ctx.stroke();
          }
        }
        ctx.restore();

        // 2. Exact analytical saddle ridge (r_1 = 0.5)
        const saddleY = evalSaddleY(diff.t, obs, params.bias);
        if (saddleY !== null && Math.abs(saddleY) < tf.halfH - 0.15) {
          const sy = tf.toSY(saddleY);
          ctx.save();
          ctx.setLineDash([5, 5]);
          ctx.strokeStyle = "rgba(100,116,139,0.40)";
          ctx.lineWidth = 1.1;
          ctx.beginPath();
          ctx.moveTo(tf.toSX(DIFF_START.x + 0.35), sy);
          ctx.lineTo(tf.toSX(DIFF_GOAL.x - 0.35), sy);
          ctx.stroke();
          ctx.setLineDash([]);
          ctx.font = "500 10.5px " + FONT_SANS;
          ctx.fillStyle = "rgba(71,85,105,0.78)";
          ctx.textAlign = "right";
          ctx.textBaseline = "bottom";
          ctx.fillText("分流鞍脊 (r₁ = 0.5)", tf.toSX(DIFF_GOAL.x - 0.4), sy - 3);
          ctx.restore();
        }

        // 3. Target Gaussian mixture density contour rings (upper & lower modes)
        const modeList = [
          {
            y: modes.topY,
            rgb: RGB_TEAL,
            hex: C.teal,
            w: params.bias,
            label: "上方模态 μ₁",
            above: true,
          },
          {
            y: modes.botY,
            rgb: RGB_BRAND,
            hex: C.brand,
            w: 1 - params.bias,
            label: "下方模态 μ₂",
            above: false,
          },
        ];
        for (let k = 0; k < modeList.length; k++) {
          const md = modeList[k];
          const mxS = tf.toSX(modes.mx);
          const myS = tf.toSY(md.y);

          // Contracting p_t marginal halo (tracks current sqrt(alphaBar) * mu_k and sigma_t)
          const curMxS = tf.toSX(sc.sqrtAlphaBar * modes.mx);
          const curMyS = tf.toSY(sc.sqrtAlphaBar * md.y);
          const haloR = Math.max(8, sc.sigmaT * 1.15 * tf.scale);
          const hg = ctx.createRadialGradient(curMxS, curMyS, 2, curMxS, curMyS, haloR);
          hg.addColorStop(0, rgbaMix(md.rgb, md.rgb, 0, 0.08 * (0.5 + md.w)));
          hg.addColorStop(1, rgbaMix(md.rgb, md.rgb, 0, 0));
          ctx.fillStyle = hg;
          ctx.beginPath();
          ctx.arc(curMxS, curMyS, haloR, 0, Math.PI * 2);
          ctx.fill();

          // Clean target p_0 1-sigma and 2-sigma contour rings
          ctx.save();
          ctx.strokeStyle = rgbaMix(md.rgb, md.rgb, 0, 0.28 + 0.18 * md.w);
          ctx.lineWidth = 1.25;
          ctx.setLineDash([4, 3]);
          ctx.beginPath();
          ctx.arc(mxS, myS, DIFF_SIGMA0 * 2.0 * tf.scale, 0, Math.PI * 2);
          ctx.stroke();
          ctx.setLineDash([]);

          ctx.strokeStyle = rgbaMix(md.rgb, md.rgb, 0, 0.42);
          ctx.lineWidth = 1.1;
          ctx.beginPath();
          ctx.arc(mxS, myS, DIFF_SIGMA0 * 1.0 * tf.scale, 0, Math.PI * 2);
          ctx.stroke();

          // Mode label with live mixture weight
          const pct = Math.round(md.w * 100) + "%";
          const ly = md.above
            ? Math.max(20, myS - DIFF_SIGMA0 * 2.0 * tf.scale - 10)
            : Math.min(tf.H - 22, myS + DIFF_SIGMA0 * 2.0 * tf.scale + 12);
          ctx.font = "600 11.5px " + FONT_SANS;
          ctx.fillStyle = md.hex;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(md.label + "  (" + pct + ")", mxS, ly);
          ctx.restore();
        }

        // 4. Translucent reference ribbons for the two clean modes (subtle corridor guides)
        ctx.save();
        ctx.lineWidth = 1.6;
        ctx.setLineDash([3, 5]);
        ctx.strokeStyle = rgbaMix(RGB_TEAL, RGB_TEAL, 0, 0.24 * (1 - diff.t * 0.45));
        ctx.beginPath();
        traceTrajectoryScreen(ctx, tf.toSX, tf.toSY, modes.mx, modes.topY);
        ctx.stroke();

        ctx.strokeStyle = rgbaMix(RGB_BRAND, RGB_BRAND, 0, 0.24 * (1 - diff.t * 0.45));
        ctx.beginPath();
        traceTrajectoryScreen(ctx, tf.toSX, tf.toSY, modes.mx, modes.botY);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.restore();

        // 5. 240 silky translucent Bezier trajectory ribbons (batched by quantized responsibility tone)
        ctx.save();
        const ribbonAlpha = lerp(0.095, 0.052, diff.t) * fade;
        const pts = diff.particles;
        ctx.lineWidth = 1.15;
        const BINS = 5;
        const binPaths = new Array(BINS);
        for (let b = 0; b < BINS; b++) binPaths[b] = [];
        const hitList = [];

        for (let i = 0; i < pts.length; i++) {
          const p = pts[i];
          if (p.hit) {
            hitList.push(p);
          } else {
            const bi = Math.min(BINS - 1, Math.floor(p.r1 * BINS));
            binPaths[bi].push(p);
          }
        }
        for (let b = 0; b < BINS; b++) {
          const list = binPaths[b];
          if (!list.length) continue;
          const frac = (b + 0.5) / BINS;
          const clarity = clamp(1 - diff.t * 0.72, 0.28, 1);
          const targetRgb = frac >= 0.5 ? RGB_TEAL : RGB_BRAND;
          ctx.strokeStyle = rgbaMix(
            RGB_SLATE,
            targetRgb,
            Math.abs(frac - 0.5) * 2 * clarity,
            ribbonAlpha
          );
          ctx.beginPath();
          for (let i = 0; i < list.length; i++) {
            traceTrajectoryScreen(ctx, tf.toSX, tf.toSY, list[i].x, list[i].y);
          }
          ctx.stroke();
        }
        if (hitList.length) {
          ctx.strokeStyle = rgbaMix(RGB_RED, RGB_RED, 0, Math.min(0.18, ribbonAlpha * 1.9));
          ctx.beginPath();
          for (let i = 0; i < hitList.length; i++) {
            traceTrajectoryScreen(ctx, tf.toSX, tf.toSY, hitList[i].x, hitList[i].y);
          }
          ctx.stroke();
        }
        ctx.restore();

        // 6. Draggable circular obstacle O
        const oxS = tf.toSX(obs.x);
        const oyS = tf.toSY(obs.y);
        const orS = obs.r * tf.scale;
        drawHatchedDisk(ctx, oxS, oyS, orS, {
          hovered: diff.hoverObs || diff.draggingObs,
          danger: params.showMse && diff.mseCollides,
          border:
            diff.hoverObs || diff.draggingObs
              ? C.brand
              : params.showMse && diff.mseCollides
              ? "rgba(185,28,28,0.72)"
              : "#475569",
        });

        // Obstacle center label (shifted opposite the MSE line so it stays clear)
        let labelOffset = 0;
        if (params.showMse && diff.mseCollides) {
          const dyMse = diff.mseY - obs.y;
          labelOffset = dyMse >= 0.2 ? orS * 0.40 : -orS * 0.42;
        }
        ctx.save();
        ctx.font = "italic 700 20px " + FONT_SERIF;
        ctx.fillStyle = "#1E293B";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText("O", oxS, oyS + labelOffset - 6);
        ctx.font = "500 10.5px " + FONT_SANS;
        ctx.fillStyle = "#475569";
        ctx.fillText("可拖动障碍", oxS, oyS + labelOffset + 12);
        ctx.restore();

        // 7. MSE regression trajectory & collision highlight (when enabled)
        if (params.showMse) {
          const mseHit = diff.mseCollides;
          const mseColor = mseHit ? C.red : C.gold;
          const mxS = tf.toSX(modes.mx);
          const myS = tf.toSY(diff.mseY);

          ctx.save();
          // Highlight colliding segment strictly clipped inside obstacle O
          if (mseHit) {
            ctx.save();
            ctx.beginPath();
            ctx.arc(oxS, oyS, Math.max(1, orS - 1), 0, Math.PI * 2);
            ctx.clip();
            ctx.strokeStyle = "rgba(239,68,68,0.28)";
            ctx.lineWidth = 11;
            ctx.lineCap = "round";
            ctx.beginPath();
            traceTrajectoryScreen(ctx, tf.toSX, tf.toSY, modes.mx, diff.mseY);
            ctx.stroke();
            ctx.restore();
          }

          // Subtle white halo beneath dashed MSE stroke for crisp readability
          ctx.strokeStyle = "rgba(255,255,255,0.88)";
          ctx.lineWidth = 5.4;
          ctx.beginPath();
          traceTrajectoryScreen(ctx, tf.toSX, tf.toSY, modes.mx, diff.mseY);
          ctx.stroke();

          // Bold dashed MSE trajectory
          ctx.strokeStyle = mseColor;
          ctx.lineWidth = 3.0;
          ctx.setLineDash([10, 6]);
          ctx.lineCap = "round";
          ctx.beginPath();
          traceTrajectoryScreen(ctx, tf.toSX, tf.toSY, modes.mx, diff.mseY);
          ctx.stroke();
          ctx.setLineDash([]);

          // Diamond waypoint marker at y_hat_MSE
          ctx.save();
          ctx.translate(mxS, myS);
          ctx.rotate(Math.PI * 0.25);
          ctx.fillStyle = C.white;
          ctx.strokeStyle = mseColor;
          ctx.lineWidth = 2.4;
          ctx.fillRect(-5.5, -5.5, 11, 11);
          ctx.strokeRect(-5.5, -5.5, 11, 11);
          ctx.restore();

          if (mseHit) {
            // Crisp collision cross mark at left entry of obstacle
            ctx.strokeStyle = C.red;
            ctx.lineWidth = 2.3;
            const cs = 6;
            ctx.beginPath();
            ctx.moveTo(mxS - cs, myS - cs);
            ctx.lineTo(mxS + cs, myS + cs);
            ctx.moveTo(mxS + cs, myS - cs);
            ctx.lineTo(mxS - cs, myS + cs);
            ctx.stroke();

            // Objective academic collision callout badge (placed neatly clear of center)
            const badgeAbove = diff.mseY - obs.y > 0.22;
            const badgeY = badgeAbove
              ? myS - 26
              : Math.min(tf.H - 46, oyS + orS * 0.56);
            drawPill(ctx, mxS, badgeY, "碰撞失效（均值落入障碍）", {
              color: C.red,
              stroke: "rgba(185,28,28,0.55)",
              fill: "rgba(255,255,255,0.96)",
              font: "600 11.5px " + FONT_SANS,
              h: 24,
              padX: 11,
              shadow: true,
            });
          } else {
            const above = diff.mseY > obs.y;
            drawPill(ctx, mxS, myS + (above ? -22 : 22), "MSE 均值（单峰偏置未碰撞）", {
              color: C.gold,
              stroke: "rgba(180,83,9,0.50)",
              fill: "rgba(255,255,255,0.95)",
              font: "600 11px " + FONT_SANS,
              h: 22,
              padX: 10,
              shadow: true,
            });
          }
          ctx.restore();
        }

        // 8. 240 glowing particles + short denoising motion tails
        ctx.save();
        ctx.lineCap = "round";
        for (let i = 0; i < pts.length; i++) {
          const p = pts[i];
          const px = tf.toSX(p.x);
          const py = tf.toSY(p.y);
          const tl = p.tailX.length;

          // Motion comet tail
          if (tl > 1 && diff.t > 0.01) {
            ctx.strokeStyle = p.hit
              ? rgbaMix(RGB_RED, RGB_RED, 0, 0.24 * fade)
              : rgbaMix(RGB_BRAND_LIGHT, RGB_TEAL_LIGHT, p.r1, 0.24 * fade);
            ctx.lineWidth = 1.25;
            ctx.beginPath();
            ctx.moveTo(tf.toSX(p.tailX[0]), tf.toSY(p.tailY[0]));
            for (let k = 1; k < tl; k++) {
              ctx.lineTo(tf.toSX(p.tailX[k]), tf.toSY(p.tailY[k]));
            }
            ctx.stroke();
          }

          // Soft luminous outer halo (no shadowBlur -> locked 60 FPS)
          ctx.fillStyle = p.hit
            ? rgbaMix(RGB_RED, RGB_RED, 0, 0.20 * fade)
            : rgbaMix(RGB_BRAND_LIGHT, RGB_TEAL_LIGHT, p.r1, 0.20 * fade);
          ctx.beginPath();
          ctx.arc(px, py, 5.4, 0, Math.PI * 2);
          ctx.fill();

          // Crisp core dot
          const coreCol = p.hit
            ? rgbaMix(RGB_RED, RGB_RED, 0, 0.88 * fade)
            : rgbaMix(RGB_BRAND, RGB_TEAL, p.r1, 0.90 * fade);
          ctx.fillStyle = coreCol;
          ctx.beginPath();
          ctx.arc(px, py, 2.55, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.restore();

        // 9. Start S & Goal G endpoint nodes
        drawEndpointNode(ctx, tf.toSX(DIFF_START.x), tf.toSY(DIFF_START.y), "S", "起点 s₀", C.navy, false);
        drawEndpointNode(ctx, tf.toSX(DIFF_GOAL.x), tf.toSY(DIFF_GOAL.y), "G", "目标 g", C.green, true);

        // 10. Minimal top-left denoising progress track (clear of top-right .rll-metrics)
        drawDiffusionProgressBar(ctx, tf);

        // 11. Minimal bottom-right legend pill (clear of bottom-left .rll-formula)
        drawDiffusionLegend(ctx, tf);
      }

      function drawEndpointNode(ctx, sx, sy, sym, caption, color, pulse) {
        ctx.save();
        if (pulse) {
          const ph = (animClock * 0.9) % 1;
          ctx.beginPath();
          ctx.arc(sx, sy, 16 + ph * 11, 0, Math.PI * 2);
          ctx.strokeStyle = rgbaMix(hexToRgb(color), hexToRgb(color), 0, (1 - ph) * 0.30);
          ctx.lineWidth = 1.6;
          ctx.stroke();
        }
        ctx.beginPath();
        ctx.arc(sx, sy + 2, 16, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(15,23,42,0.08)";
        ctx.fill();

        ctx.beginPath();
        ctx.arc(sx, sy, 16, 0, Math.PI * 2);
        ctx.fillStyle = C.white;
        ctx.fill();
        ctx.lineWidth = 2.6;
        ctx.strokeStyle = color;
        ctx.stroke();

        ctx.font = "italic 700 15px " + FONT_SERIF;
        ctx.fillStyle = color;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(sym, sx, sy + 0.5);

        ctx.font = "600 11.5px " + FONT_SANS;
        ctx.fillStyle = C.slate;
        ctx.textBaseline = "top";
        ctx.fillText(caption, sx, sy + 22);
        ctx.restore();
      }

      function drawDiffusionProgressBar(ctx, tf) {
        if (tf.W < 600) return;
        const pw = 188;
        const ph = 38;
        const px = 14;
        const py = 12;
        const prog = clamp(1 - diff.t, 0, 1);

        ctx.save();
        roundRectPath(ctx, px, py + 1.5, pw, ph, 9);
        ctx.fillStyle = "rgba(15,23,42,0.04)";
        ctx.fill();
        roundRectPath(ctx, px, py, pw, ph, 9);
        ctx.fillStyle = "rgba(255,255,255,0.90)";
        ctx.fill();
        ctx.lineWidth = 1;
        ctx.strokeStyle = C.rule;
        ctx.stroke();

        ctx.font = "600 10.5px " + FONT_SANS;
        ctx.fillStyle = C.slate;
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText(diff.t <= 0.002 ? "逆向 ODE 去噪完成" : "逆向去噪进度", px + 10, py + 12.5);

        ctx.font = "600 10.5px " + FONT_MONO;
        ctx.fillStyle = C.brand;
        ctx.textAlign = "right";
        ctx.fillText("t = " + diff.t.toFixed(2), px + pw - 10, py + 12.5);

        const tx = px + 10;
        const ty = py + 26.5;
        const tw = pw - 20;
        roundRectPath(ctx, tx, ty - 2.5, tw, 5, 2.5);
        ctx.fillStyle = "#E2E8F0";
        ctx.fill();

        const fw = Math.max(4, tw * prog);
        const grad = ctx.createLinearGradient(tx, ty, tx + tw, ty);
        grad.addColorStop(0, C.brandLight);
        grad.addColorStop(1, C.teal);
        roundRectPath(ctx, tx, ty - 2.5, fw, 5, 2.5);
        ctx.fillStyle = grad;
        ctx.fill();

        ctx.beginPath();
        ctx.arc(tx + tw * prog, ty, 4.2, 0, Math.PI * 2);
        ctx.fillStyle = C.white;
        ctx.fill();
        ctx.lineWidth = 2;
        ctx.strokeStyle = prog > 0.9 ? C.teal : C.brand;
        ctx.stroke();
        ctx.restore();
      }

      function drawDiffusionLegend(ctx, tf) {
        if (tf.W < 880) return;
        const items = [
          { kind: "dot", color: C.teal, text: "上峰轨迹" },
          { kind: "dot", color: C.brand, text: "下峰轨迹" },
          { kind: "dash", color: diff.mseCollides ? C.red : C.gold, text: "MSE 均值" },
          { kind: "arrow", color: C.subtle, text: "得分场 ∇ log p_t" },
        ];
        const h = 28;
        const py = tf.H - h - 12;
        ctx.save();
        ctx.font = "500 11px " + FONT_SANS;
        let totalW = 14;
        const widths = items.map(function (it) {
          const tw = ctx.measureText ? ctx.measureText(it.text).width : it.text.length * 7;
          const bw = 18 + tw + 12;
          totalW += bw;
          return bw;
        });
        totalW += 2;
        const px = tf.W - totalW - 14;

        roundRectPath(ctx, px, py + 1.5, totalW, h, 8);
        ctx.fillStyle = "rgba(15,23,42,0.04)";
        ctx.fill();
        roundRectPath(ctx, px, py, totalW, h, 8);
        ctx.fillStyle = "rgba(255,255,255,0.90)";
        ctx.fill();
        ctx.lineWidth = 1;
        ctx.strokeStyle = C.rule;
        ctx.stroke();

        let curX = px + 10;
        const cy = py + h * 0.5;
        for (let i = 0; i < items.length; i++) {
          const it = items[i];
          if (it.kind === "dot") {
            ctx.fillStyle = it.color;
            ctx.beginPath();
            ctx.arc(curX + 6, cy, 4, 0, Math.PI * 2);
            ctx.fill();
          } else if (it.kind === "dash") {
            ctx.strokeStyle = it.color;
            ctx.lineWidth = 2.4;
            ctx.setLineDash([4, 3]);
            ctx.beginPath();
            ctx.moveTo(curX, cy);
            ctx.lineTo(curX + 13, cy);
            ctx.stroke();
            ctx.setLineDash([]);
          } else {
            drawArrow(ctx, curX, cy, curX + 13, cy, {
              color: it.color,
              lineWidth: 1.4,
              headLen: 5,
            });
          }
          ctx.fillStyle = C.slate;
          ctx.textAlign = "left";
          ctx.textBaseline = "middle";
          ctx.fillText(it.text, curX + 18, cy + 0.5);
          curX += widths[i];
        }
        ctx.restore();
      }

      /* ---------- Render Mode 2: CBF ---------- */
      function renderCbf(ctx, tf) {
        const obs = cbf.obstacles;
        const breach = cbf.minH < -0.025;

        // 1. Soft radial barrier potential field & alpha-dependent activation zone
        for (let i = 0; i < obs.length; i++) {
          const ob = obs[i];
          const sx = tf.toSX(ob.x);
          const sy = tf.toSY(ob.y);
          const R = ob.r + ROBOT_R;
          const Rs = R * tf.scale;
          const isAct = params.cbfOn && cbf.active[i];
          const isHit = cbf.hs[i] < -0.025;

          const rAct = cbfActivationRadius(R, params.gamma, CBF_U_MAX);
          const rActS = Math.min(rAct, R + 2.35) * tf.scale;

          // Soft field glow from R to rAct
          const fieldR = Math.max(Rs + 28, rActS);
          const fg = ctx.createRadialGradient(sx, sy, Math.max(1, Rs * 0.85), sx, sy, fieldR);
          if (isHit) {
            fg.addColorStop(0, "rgba(185,28,28,0.18)");
            fg.addColorStop(0.55, "rgba(239,68,68,0.06)");
            fg.addColorStop(1, "rgba(239,68,68,0)");
          } else if (isAct) {
            fg.addColorStop(0, "rgba(15,118,110,0.20)");
            fg.addColorStop(0.45, "rgba(20,184,166,0.08)");
            fg.addColorStop(1, "rgba(20,184,166,0)");
          } else if (params.cbfOn) {
            fg.addColorStop(0, "rgba(15,118,110,0.11)");
            fg.addColorStop(0.5, "rgba(20,184,166,0.04)");
            fg.addColorStop(1, "rgba(20,184,166,0)");
          } else {
            fg.addColorStop(0, "rgba(180,83,9,0.08)");
            fg.addColorStop(1, "rgba(180,83,9,0)");
          }
          ctx.fillStyle = fg;
          ctx.beginPath();
          ctx.arc(sx, sy, fieldR, 0, Math.PI * 2);
          ctx.fill();

          // Iso-contours of h_i(x) = ||x - c_i||^2 - R_i^2
          const levels = [0.35, 0.9, 1.65];
          ctx.save();
          for (let lv = 0; lv < levels.length; lv++) {
            const cVal = levels[lv];
            const rad = Math.sqrt(R * R + cVal) * tf.scale;
            ctx.beginPath();
            ctx.arc(sx, sy, rad, 0, Math.PI * 2);
            ctx.lineWidth = 0.9;
            ctx.strokeStyle = params.cbfOn
              ? "rgba(15,118,110," + (0.16 - lv * 0.04).toFixed(3) + ")"
              : "rgba(148,163,184," + (0.15 - lv * 0.035).toFixed(3) + ")";
            ctx.stroke();
          }

          // Dynamic alpha-dependent intervention activation ring
          if (params.cbfOn && rAct < R + 2.35) {
            ctx.setLineDash([4, 6]);
            ctx.lineWidth = 1.25;
            ctx.strokeStyle = isAct ? "rgba(217,119,6,0.58)" : "rgba(217,119,6,0.28)";
            ctx.beginPath();
            ctx.arc(sx, sy, rActS, 0, Math.PI * 2);
            ctx.stroke();
            ctx.setLineDash([]);
            if (i === 0) {
              ctx.font = "500 10px " + FONT_SANS;
              ctx.fillStyle = "rgba(180,83,9,0.78)";
              ctx.textAlign = "center";
              ctx.textBaseline = "bottom";
              ctx.fillText("干预起效界 (α=" + params.gamma.toFixed(1) + ")", sx, sy - rActS - 4);
            }
          }
          ctx.restore();
        }

        // 2. Exact C-obstacle zero-level-set rings h_i(x) = 0 (radius r_i + r_robot)
        for (let i = 0; i < obs.length; i++) {
          const ob = obs[i];
          const sx = tf.toSX(ob.x);
          const sy = tf.toSY(ob.y);
          const R = ob.r + ROBOT_R;
          const Rs = R * tf.scale;
          const isAct = params.cbfOn && cbf.active[i];
          const isHit = cbf.hs[i] < -0.025;

          ctx.save();
          // Soft translucent margin annulus
          ctx.beginPath();
          ctx.arc(sx, sy, Rs, 0, Math.PI * 2);
          ctx.fillStyle = isHit
            ? "rgba(239,68,68,0.10)"
            : isAct
            ? "rgba(20,184,166,0.10)"
            : params.cbfOn
            ? "rgba(20,184,166,0.045)"
            : "rgba(148,163,184,0.045)";
          ctx.fill();

          // Glowing outer ring when active or breached
          if (isAct || isHit) {
            ctx.beginPath();
            ctx.arc(sx, sy, Rs, 0, Math.PI * 2);
            ctx.lineWidth = 6.5;
            ctx.strokeStyle = isHit
              ? "rgba(239,68,68,0.24)"
              : "rgba(20,184,166,0.28)";
            ctx.stroke();
          }

          // Zero-level-set border h = 0
          ctx.beginPath();
          ctx.arc(sx, sy, Rs, 0, Math.PI * 2);
          ctx.lineWidth = isAct || isHit ? 2.4 : 1.75;
          ctx.setLineDash(isAct || isHit ? [] : [7, 4]);
          ctx.strokeStyle = isHit
            ? C.red
            : params.cbfOn
            ? isAct
              ? C.teal
              : "rgba(15,118,110,0.68)"
            : "rgba(100,116,139,0.52)";
          ctx.stroke();
          ctx.setLineDash([]);

          if (i === 0) {
            ctx.font = "600 10.5px " + FONT_MONO;
            ctx.fillStyle = isHit ? C.red : params.cbfOn ? C.teal : C.subtle;
            ctx.textAlign = "center";
            ctx.textBaseline = "top";
            ctx.fillText("h = 0  (∂C)", sx, sy + Rs + 5);
          }
          ctx.restore();
        }

        // 3. Physical obstacle cores (draggable)
        for (let i = 0; i < obs.length; i++) {
          const ob = obs[i];
          const sx = tf.toSX(ob.x);
          const sy = tf.toSY(ob.y);
          const sr = ob.r * tf.scale;
          const isHit = cbf.hs[i] < -0.025;
          const isAct = params.cbfOn && cbf.active[i];
          const isHov = cbf.hoverIdx === i || cbf.draggingIdx === i;

          drawHatchedDisk(ctx, sx, sy, sr, {
            active: isAct,
            danger: isHit,
            hovered: isHov,
          });

          ctx.save();
          ctx.font = "italic 700 16px " + FONT_SERIF;
          ctx.fillStyle = isHit ? C.red : "#1E293B";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(ob.id, sx, sy - 4);
          ctx.font = "500 9.5px " + FONT_MONO;
          ctx.fillStyle = isHit ? C.red : "#475569";
          const hi = cbf.hs[i];
          ctx.fillText("h=" + fmtSigned(hi), sx, sy + 12);
          ctx.restore();
        }

        // 4. Live active tangent boundary line at closest contact point on ∂C_i
        const rxS = tf.toSX(cbf.x);
        const ryS = tf.toSY(cbf.y);
        if (params.cbfOn) {
          for (let i = 0; i < obs.length; i++) {
            if (!cbf.active[i]) continue;
            const ob = obs[i];
            const dx = cbf.x - ob.x;
            const dy = cbf.y - ob.y;
            const dist = Math.hypot(dx, dy);
            if (dist < 1e-4) continue;
            const nx = dx / dist;
            const ny = dy / dist;
            const tx = -ny;
            const ty = nx;
            const R = ob.r + ROBOT_R;
            const bx = ob.x + nx * R;
            const by = ob.y + ny * R;
            const halfLen = 0.85;

            ctx.save();
            ctx.strokeStyle = "rgba(15,118,110,0.62)";
            ctx.lineWidth = 1.5;
            ctx.setLineDash([4, 3]);
            ctx.beginPath();
            ctx.moveTo(tf.toSX(bx - tx * halfLen), tf.toSY(by - ty * halfLen));
            ctx.lineTo(tf.toSX(bx + tx * halfLen), tf.toSY(by + ty * halfLen));
            ctx.stroke();
            ctx.setLineDash([]);

            // Contact point bead on ∂C_i
            ctx.fillStyle = C.teal;
            ctx.beginPath();
            ctx.arc(tf.toSX(bx), tf.toSY(by), 3.6, 0, Math.PI * 2);
            ctx.fill();
            ctx.restore();
          }
        }

        // 5. Goal beacon (shown in autopilot / goal mode, muted in manual mode)
        const gxS = tf.toSX(cbf.goal.x);
        const gyS = tf.toSY(cbf.goal.y);
        let goalInObs = false;
        for (let i = 0; i < obs.length; i++) {
          if (Math.hypot(cbf.goal.x - obs[i].x, cbf.goal.y - obs[i].y) < obs[i].r + ROBOT_R) {
            goalInObs = true;
            break;
          }
        }
        if (cbf.ctrlMode !== "manual") {
          const gCol = goalInObs ? C.gold : C.green;
          const gRgb = hexToRgb(gCol);
          const ph = (animClock * 0.95) % 1;
          ctx.save();
          ctx.beginPath();
          ctx.arc(gxS, gyS, 11 + ph * 14, 0, Math.PI * 2);
          ctx.strokeStyle = rgbaMix(gRgb, gRgb, 0, (1 - ph) * 0.38);
          ctx.lineWidth = 1.6;
          ctx.stroke();

          ctx.beginPath();
          ctx.arc(gxS, gyS, 11, 0, Math.PI * 2);
          ctx.fillStyle = "rgba(255,255,255,0.92)";
          ctx.fill();
          ctx.lineWidth = 2.0;
          ctx.strokeStyle = gCol;
          ctx.stroke();

          // Crosshair
          ctx.beginPath();
          ctx.moveTo(gxS - 15, gyS);
          ctx.lineTo(gxS - 6, gyS);
          ctx.moveTo(gxS + 6, gyS);
          ctx.lineTo(gxS + 15, gyS);
          ctx.moveTo(gxS, gyS - 15);
          ctx.lineTo(gxS, gyS - 6);
          ctx.moveTo(gxS, gyS + 6);
          ctx.lineTo(gxS, gyS + 15);
          ctx.lineWidth = 1.4;
          ctx.strokeStyle = gCol;
          ctx.stroke();

          ctx.beginPath();
          ctx.arc(gxS, gyS, 3.2, 0, Math.PI * 2);
          ctx.fillStyle = gCol;
          ctx.fill();

          drawPill(ctx, gxS, gyS + 25, goalInObs ? "目标 g（障碍内）" : "目标 g", {
            color: gCol,
            stroke: rgbaMix(gRgb, gRgb, 0, 0.45),
            font: "600 10.5px " + FONT_SANS,
            h: 20,
            padX: 8,
          });
          ctx.restore();
        }

        // 6. Robot trajectory trail
        if (cbf.trail.length > 1) {
          ctx.save();
          ctx.lineCap = "round";
          ctx.lineJoin = "round";
          const n = cbf.trail.length;
          for (let i = 1; i < n; i++) {
            const p0 = cbf.trail[i - 1];
            const p1 = cbf.trail[i];
            const frac = i / n;
            const alpha = frac * frac * 0.72;
            if (alpha < 0.02) continue;
            ctx.strokeStyle = p1.breach
              ? rgbaMix(RGB_RED, RGB_RED, 0, alpha)
              : p1.active
              ? rgbaMix(RGB_TEAL, RGB_TEAL, 0, alpha)
              : rgbaMix(RGB_BRAND, RGB_BRAND, 0, alpha * 0.82);
            ctx.lineWidth = 1.6 + frac * 1.9;
            ctx.beginPath();
            ctx.moveTo(tf.toSX(p0.x), tf.toSY(p0.y));
            ctx.lineTo(tf.toSX(p1.x), tf.toSY(p1.y));
            ctx.stroke();
          }
          ctx.restore();
        }

        // 7. Robot chassis (exact physical radius ROBOT_R)
        const rrS = ROBOT_R * tf.scale;
        const rCol = breach ? C.red : cbf.intervened ? C.teal : C.brand;
        const rRgb = hexToRgb(rCol);
        ctx.save();
        if (breach || cbf.intervened) {
          ctx.beginPath();
          ctx.arc(rxS, ryS, rrS + 6.5, 0, Math.PI * 2);
          ctx.fillStyle = rgbaMix(rRgb, rRgb, 0, breach ? 0.24 : 0.16);
          ctx.fill();
        }
        ctx.beginPath();
        ctx.arc(rxS, ryS + 2, rrS, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(15,23,42,0.12)";
        ctx.fill();

        const rg = ctx.createRadialGradient(
          rxS - rrS * 0.3,
          ryS - rrS * 0.3,
          1,
          rxS,
          ryS,
          rrS
        );
        rg.addColorStop(0, C.white);
        rg.addColorStop(1, breach ? C.redPale : cbf.intervened ? C.tealPale : C.pale);
        ctx.beginPath();
        ctx.arc(rxS, ryS, rrS, 0, Math.PI * 2);
        ctx.fillStyle = rg;
        ctx.fill();
        ctx.lineWidth = 2.6;
        ctx.strokeStyle = rCol;
        ctx.stroke();

        // Directional heading indicator (math angle -> screen angle is -heading)
        const sAng = -cbf.heading;
        ctx.save();
        ctx.translate(rxS, ryS);
        ctx.rotate(sAng);
        ctx.fillStyle = rCol;
        ctx.beginPath();
        ctx.moveTo(rrS * 0.62, 0);
        ctx.lineTo(-rrS * 0.26, -rrS * 0.34);
        ctx.lineTo(-rrS * 0.08, 0);
        ctx.lineTo(-rrS * 0.26, rrS * 0.34);
        ctx.closePath();
        ctx.fill();
        ctx.restore();
        ctx.restore();

        // 8. Exact velocity vectors: u_nom (dashed red), u_safe (bold teal), Δu (amber)
        const vScale = 0.56 * tf.scale;
        const nomLen = Math.hypot(cbf.uNomX, cbf.uNomY);
        const safeLen = Math.hypot(cbf.uSafeX, cbf.uSafeY);
        const nomTipX = rxS + cbf.uNomX * vScale;
        const nomTipY = ryS - cbf.uNomY * vScale;
        const safeTipX = rxS + cbf.uSafeX * vScale;
        const safeTipY = ryS - cbf.uSafeY * vScale;

        if (params.cbfOn && cbf.intervened) {
          // Dashed crimson nominal unsafe command u_nom
          if (nomLen > 0.04) {
            drawArrow(ctx, rxS, ryS, nomTipX, nomTipY, {
              color: C.red,
              lineWidth: 2.3,
              headLen: 9,
              dash: [6, 4],
            });
            drawVectorLabel(ctx, tf, rxS, ryS, nomTipX, nomTipY, "u_nom", C.red);
          }

          // Amber QP deflection correction Δu = u_safe - u_nom
          if (Math.hypot(safeTipX - nomTipX, safeTipY - nomTipY) > 7) {
            drawArrow(ctx, nomTipX, nomTipY, safeTipX, safeTipY, {
              color: C.goldLight,
              lineWidth: 2.4,
              headLen: 8.5,
            });
            const midX = 0.5 * (nomTipX + safeTipX);
            const midY = 0.5 * (nomTipY + safeTipY);
            const pdx = safeTipX - nomTipX;
            const pdy = safeTipY - nomTipY;
            const pl = Math.hypot(pdx, pdy) || 1;
            drawPill(
              ctx,
              clamp(midX - (pdy / pl) * 14, 24, tf.W - 24),
              clamp(midY + (pdx / pl) * 14, 16, tf.H - 16),
              "Δu",
              {
                color: C.gold,
                stroke: "rgba(180,83,9,0.45)",
                font: "700 10.5px " + FONT_MONO,
                h: 18,
                padX: 5,
              }
            );
          }

          // Bold teal safe filtered velocity u_safe
          if (safeLen > 0.04) {
            drawArrow(ctx, rxS, ryS, safeTipX, safeTipY, {
              color: C.teal,
              lineWidth: 3.1,
              headLen: 10.5,
            });
            drawVectorLabel(ctx, tf, rxS, ryS, safeTipX, safeTipY, "u_safe", C.teal);
          }
        } else if (params.cbfOn) {
          if (safeLen > 0.05) {
            drawArrow(ctx, rxS, ryS, safeTipX, safeTipY, {
              color: C.teal,
              lineWidth: 2.6,
              headLen: 9.5,
            });
            drawVectorLabel(ctx, tf, rxS, ryS, safeTipX, safeTipY, "u = u_nom", C.teal);
          }
        } else {
          if (nomLen > 0.05) {
            drawArrow(ctx, rxS, ryS, nomTipX, nomTipY, {
              color: C.red,
              lineWidth: 2.8,
              headLen: 10,
              dash: [7, 4],
            });
            drawVectorLabel(ctx, tf, rxS, ryS, nomTipX, nomTipY, "u_nom (无滤波)", C.red);
          }
        }

        // 9. Status badge above robot on breach or top-left pill on active CBF intervention
        if (breach) {
          drawPill(
            ctx,
            clamp(rxS, 92, tf.W - 92),
            Math.max(24, ryS - rrS - 20),
            "越界穿透  h = " + cbf.minH.toFixed(2),
            {
              color: C.red,
              stroke: "rgba(185,28,28,0.65)",
              fill: "rgba(255,255,255,0.96)",
              font: "700 11.5px " + FONT_SANS,
              h: 24,
              padX: 10,
              shadow: true,
            }
          );
        }

        // Top-left compact mode status chip
        const chipText = breach
          ? "安全约束失效：越界穿透"
          : !params.cbfOn
          ? "CBF 已关闭（直接执行 u_nom）"
          : cbf.intervened
          ? "CBF-QP 实时偏转介入（h ≥ 0）"
          : cbf.ctrlMode === "manual"
          ? "手动操控模式（WASD / 方向键）"
          : "自动趋近目标（按键或点击可切换控制）";
        const chipCol = breach
          ? C.red
          : !params.cbfOn
          ? C.gold
          : cbf.intervened
          ? C.teal
          : C.brand;
        drawPill(ctx, 14, 26, chipText, {
          align: "left",
          color: chipCol,
          stroke: rgbaMix(hexToRgb(chipCol), hexToRgb(chipCol), 0, 0.42),
          fill: "rgba(255,255,255,0.92)",
          font: "600 11px " + FONT_SANS,
          h: 24,
          padX: 10,
        });

        // 10. Bottom-right miniature live h(x) sparkline (clear of bottom-left .rll-formula)
        drawBarrierSparkline(ctx, tf);

        // 11. Top-left compact WASD keycaps & vector legend (stacked below status chip)
        drawCbfHudLegend(ctx, tf);
      }

      function drawVectorLabel(ctx, tf, x0, y0, x1, y1, text, color) {
        const dx = x1 - x0;
        const dy = y1 - y0;
        const len = Math.hypot(dx, dy);
        if (len < 12) return;
        const lx = clamp(x1 + (dx / len) * 20, 38, tf.W - 38);
        const ly = clamp(y1 + (dy / len) * 14, 18, tf.H - 18);
        drawPill(ctx, lx, ly, text, {
          color: color,
          stroke: rgbaMix(hexToRgb(color), hexToRgb(color), 0, 0.40),
          font: "700 10.5px " + FONT_MONO,
          h: 18,
          padX: 5,
        });
      }

      function drawBarrierSparkline(ctx, tf) {
        if (tf.W < 760) return;
        const bw = 186;
        const bh = 62;
        const bx = tf.W - bw - 14;
        const by = tf.H - bh - 12;

        ctx.save();
        roundRectPath(ctx, bx, by + 1.5, bw, bh, 8);
        ctx.fillStyle = "rgba(15,23,42,0.04)";
        ctx.fill();
        roundRectPath(ctx, bx, by, bw, bh, 8);
        ctx.fillStyle = "rgba(255,255,255,0.90)";
        ctx.fill();
        ctx.lineWidth = 1;
        ctx.strokeStyle = C.rule;
        ctx.stroke();

        ctx.font = "600 10px " + FONT_SANS;
        ctx.fillStyle = C.slate;
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText("实时 h(x) = min hᵢ", bx + 9, by + 11);

        const breach = cbf.minH < -0.025;
        ctx.font = "700 10px " + FONT_MONO;
        ctx.fillStyle = breach ? C.red : C.teal;
        ctx.textAlign = "right";
        ctx.fillText(fmtSigned(cbf.minH), bx + bw - 9, by + 11);

        const px = bx + 9;
        const py = by + 20;
        const pw = bw - 18;
        const ph = bh - 27;
        const yMin = -0.8;
        const yMax = 2.4;
        const mapY = function (val) {
          return py + ph * (1 - clamp((val - yMin) / (yMax - yMin), 0, 1));
        };
        const yZero = mapY(0);

        // Unsafe band fill below h = 0
        ctx.fillStyle = "rgba(239,68,68,0.08)";
        ctx.fillRect(px, yZero, pw, py + ph - yZero);

        // Zero reference line
        ctx.strokeStyle = "rgba(185,28,28,0.45)";
        ctx.lineWidth = 1;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(px, yZero);
        ctx.lineTo(px + pw, yZero);
        ctx.stroke();
        ctx.setLineDash([]);

        // Sparkline trace
        const hist = cbf.hHist;
        if (hist.length > 1) {
          ctx.strokeStyle = breach ? C.red : C.teal;
          ctx.lineWidth = 1.7;
          ctx.beginPath();
          for (let i = 0; i < hist.length; i++) {
            const x = px + (i / Math.max(1, CBF_HIST_MAX - 1)) * pw;
            const y = mapY(hist[i]);
            if (i === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
          }
          ctx.stroke();

          // Latest dot
          const lx = px + ((hist.length - 1) / Math.max(1, CBF_HIST_MAX - 1)) * pw;
          const ly = mapY(hist[hist.length - 1]);
          ctx.fillStyle = breach ? C.red : C.teal;
          ctx.beginPath();
          ctx.arc(lx, ly, 2.7, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.restore();
      }

      function drawCbfHudLegend(ctx, tf) {
        if (tf.W < 560) return;
        const bx = 14;
        const by = 46;

        ctx.save();
        // Compact WASD keycaps
        const cap = 20;
        const gap = 3;
        const drawCap = function (x, y, label, active) {
          roundRectPath(ctx, x, y, cap, cap, 4.5);
          ctx.fillStyle = active ? C.brand : "rgba(255,255,255,0.92)";
          ctx.fill();
          ctx.lineWidth = 1;
          ctx.strokeStyle = active ? C.brand : C.rule;
          ctx.stroke();
          ctx.font = "700 10px " + FONT_MONO;
          ctx.fillStyle = active ? C.white : C.slate;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(label, x + cap * 0.5, y + cap * 0.5 + 0.5);
        };
        drawCap(bx + cap + gap, by, "W", keys.up);
        drawCap(bx, by + cap + gap, "A", keys.left);
        drawCap(bx + cap + gap, by + cap + gap, "S", keys.down);
        drawCap(bx + (cap + gap) * 2, by + cap + gap, "D", keys.right);

        // Vector legend pill beside keycaps
        const lx = bx + (cap + gap) * 3 + 8;
        const lh = 26;
        const ly = by + cap + gap - 3;
        const items = [
          { color: C.red, dash: [4, 2.5], text: "u_nom" },
          { color: C.teal, dash: null, text: "u_safe" },
          { color: C.goldLight, dash: null, text: "Δu 偏转" },
        ];
        ctx.font = "600 10.5px " + FONT_SANS;
        let twSum = 12;
        const widths = items.map(function (it) {
          const w = 18 + (ctx.measureText ? ctx.measureText(it.text).width : 36) + 10;
          twSum += w;
          return w;
        });
        roundRectPath(ctx, lx, ly, twSum, lh, 7);
        ctx.fillStyle = "rgba(255,255,255,0.92)";
        ctx.fill();
        ctx.lineWidth = 1;
        ctx.strokeStyle = C.rule;
        ctx.stroke();

        let cx = lx + 9;
        const cy = ly + lh * 0.5;
        for (let i = 0; i < items.length; i++) {
          const it = items[i];
          drawArrow(ctx, cx, cy, cx + 14, cy, {
            color: it.color,
            lineWidth: 2,
            headLen: 5.5,
            dash: it.dash,
          });
          ctx.fillStyle = C.slate;
          ctx.textAlign = "left";
          ctx.textBaseline = "middle";
          ctx.fillText(it.text, cx + 18, cy + 0.5);
          cx += widths[i];
        }
        ctx.restore();
      }

      /* ---------- Cursor Helper ---------- */
      function setCursor(cur) {
        if (canvas && canvas.style && canvas.style.cursor !== cur) {
          canvas.style.cursor = cur;
        }
      }

      /* ---------- Initialize Both Microworlds ---------- */
      // Start Diffusion pre-integrated at t = 0.26 so frame 0 shows crisp splitting streams + vector field
      resetDiffusion(false, 0.26);
      // Pre-roll CBF on startup if initialized in CBF mode, else lazily when user switches
      resetCbf(true);
      syncModeChrome();

      const onWindowBlur = function () {
        clearKeys();
      };
      if (typeof global.addEventListener === "function") {
        global.addEventListener("blur", onWindowBlur);
      }

      function redrawNow() {
        if (!baseCtx) return;
        const dpr = Math.max(1, H.dpr || 1);
        const W = H.width || viewW || (canvas && canvas.clientWidth) || 960;
        const Hh = H.height || viewH || (canvas && canvas.clientHeight) || 540;
        if (typeof baseCtx.setTransform === "function") {
          baseCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
        }
        controller.render(baseCtx, W, Hh);
      }

      /* ---------- Lifecycle Methods ---------- */
      const controller = {
        resize: function resize(w, h) {
          if (w > 0) viewW = w;
          if (h > 0) viewH = h;
        },

        update: function update(dtRaw) {
          const dt = clamp(Number(dtRaw) || 0, 0, 0.05);
          if (dt <= 0) return;
          animClock += dt;

          if (params.mode === "diffusion") {
            if (diff.fadeIn < 1) {
              diff.fadeIn = Math.min(1, diff.fadeIn + dt * 4.2);
            }
            if (!diff.draggingObs) {
              if (diff.t > 0) {
                const stepTotal = dt / DIFF_SWEEP_SEC;
                const nextT = Math.max(0, diff.t - stepTotal);
                const midT = 0.5 * (diff.t + nextT);
                stepParticlesHeun(diff.t, midT, false);
                stepParticlesHeun(midT, nextT, true);
                diff.t = nextT;
                recomputeDiffStats();
                if (diff.t <= 0) {
                  diff.pauseTimer = 0;
                  metricsDirty = true;
                }
              } else {
                diff.pauseTimer += dt;
                if (diff.pauseTimer >= DIFF_PAUSE_SEC) {
                  resetDiffusion(true, 1.0);
                }
              }
            }
          } else {
            stepCbfPhysics(dt);
          }

          metricsAccum += dt;
          if (metricsDirty || metricsAccum >= 0.085) {
            metricsAccum = 0;
            pushMetrics();
          }
        },

        render: function render(ctx, w, h) {
          const g = ctx || baseCtx;
          if (!g) return;
          const W = w || viewW || (canvas && canvas.clientWidth) || 960;
          const Hh = h || viewH || (canvas && canvas.clientHeight) || 540;
          viewW = W;
          viewH = Hh;
          const tf = getTransform(W, Hh);

          g.save();
          drawWorkspaceBackground(g, tf);
          if (params.mode === "diffusion") {
            renderDiffusion(g, tf);
          } else {
            renderCbf(g, tf);
          }
          g.restore();
        },

        onParam: function onParam(idOrObj, val) {
          if (idOrObj && typeof idOrObj === "object") {
            const keysList = Object.keys(idOrObj);
            for (let i = 0; i < keysList.length; i++) {
              this.onParam(keysList[i], idOrObj[keysList[i]]);
            }
            return;
          }
          const id = String(idOrObj || "");
          if (id === "mode") {
            const next = val === "cbf" ? "cbf" : "diffusion";
            if (next !== params.mode) {
              params.mode = next;
              clearKeys();
              diff.draggingObs = false;
              cbf.draggingIdx = -1;
              setCursor("");
              if (next === "cbf" && !cbf.initializedLive) {
                resetCbf(true);
              }
              syncModeChrome();
            }
          } else if (id === "showMse") {
            params.showMse = Boolean(val);
            metricsDirty = true;
            redrawNow();
          } else if (id === "cbfOn") {
            params.cbfOn = Boolean(val);
            refreshCbfSnapshot();
            metricsDirty = true;
            pushMetrics();
            redrawNow();
          } else if (id === "gamma") {
            params.gamma = clamp(Number(val) || 1.6, 0.4, 4.5);
            refreshCbfSnapshot();
            metricsDirty = true;
            pushMetrics();
            redrawNow();
          } else if (id === "bias") {
            const nb = clamp(Number(val) || 0.5, 0.15, 0.85);
            if (Math.abs(nb - params.bias) > 1e-4) {
              params.bias = nb;
              // Re-integrate current noise cloud live so split ratio updates immediately and exactly
              diff.pauseTimer = 0;
              integrateDiffusionFromStart(diff.t, 60);
              pushMetrics();
              redrawNow();
            }
          } else if (id === "replay") {
            controller.onAction("replay");
          }
          if (id === "mode") redrawNow();
        },

        onAction: function onAction(id) {
          if (id === "replay" || id === "reset") {
            if (params.mode === "diffusion") {
              resetDiffusion(true, 1.0);
              pushMetrics();
              redrawNow();
            } else {
              clearKeys();
              resetCbf(false);
              pushMetrics();
              redrawNow();
            }
          }
        },

        onPointer: function onPointer(a, b, c, d) {
          const ev = normalizePointer(a, b, c, d, canvas);
          if (ev.type === "click") return false;
          const tf = getTransform(viewW, viewH);
          const wx = tf.toWX(ev.x);
          const wy = tf.toWY(ev.y);

          if (params.mode === "diffusion") {
            const obs = diff.obs;
            const dist = Math.hypot(wx - obs.x, wy - obs.y);
            const over = Number.isFinite(dist) && dist <= obs.r + 0.1;

            if (ev.type === "down") {
              diff.pointerDownSX = ev.x;
              diff.pointerDownSY = ev.y;
              if (over) {
                diff.draggingObs = true;
                diff.dragOffX = obs.x - wx;
                diff.dragOffY = obs.y - wy;
                setCursor("grabbing");
                return true;
              }
            } else if (ev.type === "move") {
              if (diff.draggingObs && Number.isFinite(wx) && Number.isFinite(wy)) {
                obs.x = clamp(wx + diff.dragOffX, -1.55, 1.55);
                obs.y = clamp(wy + diff.dragOffY, -0.50, 0.54);
                diff.pauseTimer = 0;
                integrateDiffusionFromStart(diff.t, 52);
                setCursor("grabbing");
                redrawNow();
                return true;
              }
              diff.hoverObs = over;
              setCursor(over ? "grab" : "");
            } else if (ev.type === "up" || ev.type === "cancel") {
              if (ev.type === "cancel") diff.hoverObs = false;
              if (diff.draggingObs) {
                diff.draggingObs = false;
                setCursor(ev.type === "up" && over ? "grab" : "");
                redrawNow();
                return true;
              }
              setCursor("");
            }
            return false;
          }

          // Mode 2: CBF pointer interaction (drag obstacles or click to place goal)
          const obsList = cbf.obstacles;
          let hitIdx = -1;
          let bestDist = Infinity;
          if (Number.isFinite(wx) && Number.isFinite(wy)) {
            for (let i = 0; i < obsList.length; i++) {
              const dd = Math.hypot(wx - obsList[i].x, wy - obsList[i].y);
              if (dd <= obsList[i].r + 0.08 && dd < bestDist) {
                bestDist = dd;
                hitIdx = i;
              }
            }
          }

          if (ev.type === "down") {
            cbf.pointerDownSX = ev.x;
            cbf.pointerDownSY = ev.y;
            cbf.pointerDownActive = true;
            cbf.pointerMoved = false;
            if (hitIdx !== -1) {
              cbf.draggingIdx = hitIdx;
              cbf.dragOffX = obsList[hitIdx].x - wx;
              cbf.dragOffY = obsList[hitIdx].y - wy;
              setCursor("grabbing");
              return true;
            }
          } else if (ev.type === "move") {
            if (cbf.draggingIdx !== -1 && Number.isFinite(wx) && Number.isFinite(wy)) {
              const ob = obsList[cbf.draggingIdx];
              ob.x = clamp(wx + cbf.dragOffX, -3.35, 3.35);
              ob.y = clamp(wy + cbf.dragOffY, -1.68, 1.68);
              cbf.pointerMoved = true;

              // Gently displace robot radially outside ∂C when user drags obstacle onto it with CBF on
              if (params.cbfOn) {
                const dx = cbf.x - ob.x;
                const dy = cbf.y - ob.y;
                const dNow = Math.hypot(dx, dy);
                const minR = ob.r + ROBOT_R + 0.01;
                if (dNow < minR) {
                  const nx = dNow > 1e-4 ? dx / dNow : 1;
                  const ny = dNow > 1e-4 ? dy / dNow : 0;
                  cbf.x = clamp(ob.x + nx * minR, -3.72, 3.72);
                  cbf.y = clamp(ob.y + ny * minR, -1.96, 1.96);
                }
              }
              refreshCbfSnapshot();
              setCursor("grabbing");
              redrawNow();
              return true;
            }
            if (
              cbf.pointerDownActive &&
              Math.hypot(ev.x - cbf.pointerDownSX, ev.y - cbf.pointerDownSY) > 5
            ) {
              cbf.pointerMoved = true;
            }
            cbf.hoverIdx = hitIdx;
            setCursor(hitIdx !== -1 ? "grab" : "crosshair");
          } else if (ev.type === "up" || ev.type === "cancel") {
            const wasDown = cbf.pointerDownActive;
            cbf.pointerDownActive = false;
            if (ev.type === "cancel") cbf.hoverIdx = -1;
            if (cbf.draggingIdx !== -1) {
              cbf.draggingIdx = -1;
              setCursor(ev.type === "up" && hitIdx !== -1 ? "grab" : "");
              redrawNow();
              return true;
            }
            if (
              ev.type === "up" &&
              wasDown &&
              !cbf.pointerMoved &&
              Number.isFinite(wx) &&
              Number.isFinite(wy)
            ) {
              cbf.goal.x = clamp(wx, -3.65, 3.65);
              cbf.goal.y = clamp(wy, -1.9, 1.9);
              cbf.ctrlMode = "goal";
              refreshCbfSnapshot();
              redrawNow();
              return true;
            }
            setCursor("");
          }
          return false;
        },

        onKey: function onKey(a, b, c) {
          const ke = normalizeKey(a, b, c);
          if (ke.ev && ke.ev.target) {
            const tag = String(ke.ev.target.tagName || "").toUpperCase();
            if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return false;
          }
          const dir = mapKeyToDir(ke.key, ke.code);
          if (!dir) return false;
          if (ke.type === "up") {
            keys[dir] = false;
            return params.mode === "cbf";
          }
          if (params.mode !== "cbf") return false;
          keys[dir] = true;
          cbf.ctrlMode = "manual";
          if (ke.ev && typeof ke.ev.preventDefault === "function") {
            ke.ev.preventDefault();
          }
          return true;
        },

        destroy: function destroy() {
          clearKeys();
          setCursor("");
          if (typeof global.removeEventListener === "function") {
            global.removeEventListener("blur", onWindowBlur);
          }
        },
      };

      return controller;
    },
  };

  if (global.RLLab && typeof global.RLLab.register === "function") {
    global.RLLab.register(LAB_SPEC);
  } else {
    global.__RLLabPending = global.__RLLabPending || [];
    global.__RLLabPending.push(LAB_SPEC);
  }
})(typeof window !== "undefined" ? window : globalThis);
