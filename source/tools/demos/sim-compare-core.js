/* 共享多算法同步对比引擎（tools/demos/sim-compare-core.js）。
 * 依托 demo-core.js 的 RLDemo 运行时：零外部依赖、2x DPR 高清 Canvas、亮暗主题自适应、
 * 视口外自动暂停，统一提供多卡片对照、时间轴拖拽、播放/暂停/单步/倍速/随机种子与超参控件。 */
(() => {
  'use strict';
  if (window.RLSimCompare) return;

  const LIGHT_PAL = ['#1e40af', '#0d9488', '#d97706', '#15803d', '#7c3aed', '#b91c1c'];
  const DARK_PAL  = ['#60a5fa', '#2dd4bf', '#fbbf24', '#4ade80', '#c084fc', '#f87171'];

  function palette(C) {
    return C && C.dark ? DARK_PAL : LIGHT_PAL;
  }

  function hexToRgba(hex, alpha) {
    if (!hex || !hex.startsWith('#')) return hex || `rgba(30,64,175,${alpha})`;
    let c = hex.slice(1);
    if (c.length === 3) c = c[0] + c[0] + c[1] + c[1] + c[2] + c[2];
    const r = parseInt(c.slice(0, 2), 16);
    const g = parseInt(c.slice(2, 4), 16);
    const b = parseInt(c.slice(4, 6), 16);
    return `rgba(${r},${g},${b},${alpha})`;
  }

  function fmtNum(v, d = 2) {
    if (!Number.isFinite(v)) return '—';
    return v.toFixed(d).replace('-', '−');
  }

  /* 将卡片画布一分为二：左侧环境/相图（46%），右侧同步曲线（52%） */
  function splitCard(w, h, ratio = 0.46) {
    const gap = Math.max(8, Math.round(w * 0.025));
    const lw = Math.round((w - gap) * ratio);
    const rw = Math.max(40, w - gap - lw);
    return {
      left:  { x: 0, y: 0, w: lw, h },
      right: { x: lw + gap, y: 0, w: rw, h },
    };
  }

  /* 通用网格/迷宫绘制器（支持热力图、墙壁、泥地、悬崖、策略箭头与实时足迹） */
  function drawGrid(g, rect, opt) {
    const {
      rows, cols, walls = new Set(), mud = new Set(), cliff = new Set(),
      values = null, vmin = 0, vmax = 1, color = '#1e40af',
      start = null, goal = null, arrows = null, trail = null,
      cellLabels = null, showVal = false, C, font,
    } = opt;
    const pad = 3;
    const cw = Math.floor(Math.min((rect.w - pad * 2) / cols, (rect.h - pad * 2) / rows));
    const gw = cw * cols, gh = cw * rows;
    const ox = rect.x + Math.floor((rect.w - gw) / 2);
    const oy = rect.y + Math.floor((rect.h - gh) / 2);
    const key = (r, c) => `${r},${c}`;
    const bgBase = C.dark ? '#151b26' : '#ffffff';
    const wallBg = C.dark ? '#334155' : '#64748b';
    const mudBg  = C.dark ? '#451a03' : '#fef3c7';
    const cliffBg = C.dark ? '#450a0a' : '#fee2e2';

    g.save();
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const x = ox + c * cw, y = oy + r * cw, k = key(r, c);
        if (walls.has(k)) {
          g.fillStyle = wallBg;
          g.fillRect(x, y, cw, cw);
        } else if (cliff.has(k)) {
          g.fillStyle = cliffBg;
          g.fillRect(x, y, cw, cw);
        } else {
          let fill = mud.has(k) ? mudBg : bgBase;
          if (values && Number.isFinite(values[r * cols + c])) {
            const t = Math.max(0, Math.min(1, (values[r * cols + c] - vmin) / Math.max(1e-9, vmax - vmin)));
            fill = window.RLDemo.mix(mud.has(k) ? mudBg : bgBase, color, t * (C.dark ? 0.65 : 0.42));
          }
          g.fillStyle = fill;
          g.fillRect(x, y, cw, cw);
        }
        g.strokeStyle = C.dark ? '#263042' : '#dbe3ec';
        g.lineWidth = 0.8;
        g.strokeRect(x + 0.4, y + 0.4, cw - 0.8, cw - 0.8);

        if (walls.has(k) && cw >= 18) {
          g.fillStyle = C.dark ? '#cbd5e1' : '#f8fafc';
          g.font = font(Math.max(8, Math.min(10, cw * 0.42)), 600);
          g.textAlign = 'center'; g.textBaseline = 'middle';
          g.fillText('墙', x + cw / 2, y + cw / 2);
        } else if (cliff.has(k) && cw >= 14) {
          g.fillStyle = C.dark ? '#fca5a5' : '#b91c1c';
          g.font = font(Math.max(7, Math.min(9.5, cw * 0.45)), 600);
          g.textAlign = 'center'; g.textBaseline = 'middle';
          g.fillText('×', x + cw / 2, y + cw / 2);
        } else if (goal && goal[0] === r && goal[1] === c) {
          g.strokeStyle = color; g.lineWidth = 1.6;
          g.strokeRect(x + 1.5, y + 1.5, cw - 3, cw - 3);
          g.fillStyle = C.ink;
          g.font = font(Math.max(8, Math.min(11, cw * 0.45)), 700);
          g.textAlign = 'center'; g.textBaseline = 'middle';
          g.fillText(opt.goalLabel || 'G', x + cw / 2, y + cw / 2);
        } else if (start && start[0] === r && start[1] === c) {
          g.strokeStyle = C.soft; g.lineWidth = 1.3;
          g.strokeRect(x + 1.5, y + 1.5, cw - 3, cw - 3);
          if (!arrows || cw >= 20) {
            g.fillStyle = C.soft;
            g.font = font(Math.max(7.5, Math.min(10, cw * 0.4)), 700);
            g.textAlign = 'center'; g.textBaseline = 'middle';
            g.fillText(opt.startLabel || 'S', x + cw / 2, y + cw / 2);
          }
        }

        if (cellLabels && cellLabels[k] && cw >= 22) {
          g.fillStyle = C.muted;
          g.font = font(Math.max(7.5, Math.min(9.5, cw * 0.28)), 600);
          g.textAlign = 'left'; g.textBaseline = 'top';
          g.fillText(cellLabels[k], x + 2.5, y + 2);
        }
        if (showVal && values && Number.isFinite(values[r * cols + c]) && !walls.has(k) && (!goal || goal[0] !== r || goal[1] !== c) && cw >= 24) {
          g.fillStyle = C.ink;
          g.font = font(Math.max(8, Math.min(11, cw * 0.3)), 600, true);
          g.textAlign = 'center'; g.textBaseline = 'middle';
          g.fillText(fmtNum(values[r * cols + c], 2), x + cw / 2, y + cw * 0.58);
        }
        // 策略箭头（0:上, 1:右, 2:下, 3:左）
        if (arrows && arrows[r * cols + c] != null && arrows[r * cols + c] >= 0 && !walls.has(k) && !cliff.has(k) && !(goal && goal[0] === r && goal[1] === c)) {
          const a = arrows[r * cols + c];
          const dirs = [[0, -1], [1, 0], [0, 1], [-1, 0]];
          const [dx, dy] = dirs[a] || [0, 0];
          const cx = x + cw / 2, cy = y + cw / 2, len = cw * 0.28;
          g.strokeStyle = hexToRgba(C.ink, 0.55);
          g.lineWidth = Math.max(1, cw * 0.065);
          g.beginPath();
          g.moveTo(cx - dx * len * 0.6, cy - dy * len * 0.6);
          g.lineTo(cx + dx * len, cy + dy * len);
          g.stroke();
          const hx = cx + dx * len, hy = cy + dy * len, ah = cw * 0.14;
          g.fillStyle = hexToRgba(C.ink, 0.65);
          g.beginPath();
          g.moveTo(hx, hy);
          g.lineTo(hx - dx * ah - dy * ah * 0.65, hy - dy * ah + dx * ah * 0.65);
          g.lineTo(hx - dx * ah + dy * ah * 0.65, hy - dy * ah - dx * ah * 0.65);
          g.closePath();
          g.fill();
        }
      }
    }

    // 贪心路径足迹
    if (trail && trail.length > 1) {
      g.strokeStyle = color;
      g.lineWidth = Math.max(1.8, Math.min(2.8, cw * 0.14));
      g.lineJoin = 'round'; g.lineCap = 'round';
      g.beginPath();
      trail.forEach(([r, c], idx) => {
        const px = ox + (c + 0.5) * cw, py = oy + (r + 0.5) * cw;
        if (idx === 0) g.moveTo(px, py); else g.lineTo(px, py);
      });
      g.stroke();
      const [lr, lc] = trail[trail.length - 1];
      g.fillStyle = color;
      g.beginPath();
      g.arc(ox + (lc + 0.5) * cw, oy + (lr + 0.5) * cw, Math.max(2.6, cw * 0.15), 0, Math.PI * 2);
      g.fill();
    }
    g.restore();
    return { ox, oy, cw, gw, gh };
  }

  /* 通用同步对比曲线绘制器：其余方法绘为浅灰参照线，当前方法绘为粗彩线 + SD 阴影带 */
  function drawSyncCurve(g, rect, opt) {
    const {
      xs, curves, activeId, activeColor, fi,
      ymin, ymax, xlabel = '', ylabel = '',
      hlines = [], vlines = [], logY = false, C, font,
    } = opt;
    const pad = { l: 45, r: 14, t: 13, b: 24 };
    const x0 = rect.x + pad.l, y0 = rect.y + pad.t;
    const pw = Math.max(30, rect.w - pad.l - pad.r);
    const ph = Math.max(30, rect.h - pad.t - pad.b);
    const xmin = xs[0], xmax = xs[xs.length - 1] || 1;
    const mapY = (v) => logY ? Math.log10(Math.max(1e-6, v)) : v;
    const lo = mapY(ymin), hi = mapY(ymax);
    const span = Math.max(1e-9, hi - lo);
    const X = (v) => x0 + ((v - xmin) / Math.max(1e-9, xmax - xmin)) * pw;
    const Y = (v) => y0 + (1 - (mapY(v) - lo) / span) * ph;

    g.save();
    // 水平参考网格
    g.strokeStyle = C.line; g.lineWidth = 0.75;
    g.font = font(9.2, 400, true); g.fillStyle = C.muted;
    g.textAlign = 'right'; g.textBaseline = 'middle';
    const supDig = (n) => String(n).replace(/-/g, '⁻').replace(/[0-9]/g, (d) => '⁰¹²³⁴⁵⁶⁷⁸⁹'[+d]);
    const nTicks = 3;
    for (let i = 0; i <= nTicks; i++) {
      const t = i / nTicks;
      const yVal = lo + t * span;
      const py = y0 + (1 - t) * ph;
      g.beginPath(); g.moveTo(x0, py); g.lineTo(x0 + pw, py); g.stroke();
      const disp = logY ? (10 ** yVal) : yVal;
      let lbl;
      if (logY) {
        const exp = Math.round(yVal);
        lbl = Math.abs(yVal - exp) < 0.08
          ? (exp === 0 ? '1' : exp === 1 ? '10' : '10' + supDig(exp))
          : (disp >= 100 ? disp.toExponential(0) : (disp >= 1 ? disp.toFixed(0) : disp.toFixed(2)));
      } else {
        lbl = Math.abs(disp) >= 100 ? String(Math.round(disp)) : String(+disp.toPrecision(3));
      }
      g.fillText(lbl.replace('-', '−'), x0 - 4, py);
    }

    // X 轴首中末刻度（右端右对齐防裁切）
    g.textBaseline = 'top';
    [xmin, (xmin + xmax) / 2, xmax].forEach((xv, idx) => {
      g.textAlign = idx === 0 ? 'left' : (idx === 2 ? 'right' : 'center');
      const s = xmax >= 1000 ? (xv === 0 ? '0' : (xv / 1000).toFixed(1).replace(/\.0$/, '') + 'k') : String(Math.round(xv));
      g.fillText(s, X(xv), y0 + ph + 3);
    });

    // 坐标轴框线
    g.strokeStyle = C.rule; g.lineWidth = 1;
    g.beginPath(); g.moveTo(x0, y0); g.lineTo(x0, y0 + ph); g.lineTo(x0 + pw, y0 + ph); g.stroke();

    // 水平参照虚线（智能上/下避让，永不压线）
    for (const hl of hlines) {
      const py = Y(hl.y);
      if (py >= y0 - 2 && py <= y0 + ph + 2) {
        g.save(); g.setLineDash([3, 3]); g.strokeStyle = hl.color || C.muted; g.lineWidth = 1;
        g.beginPath(); g.moveTo(x0, py); g.lineTo(x0 + pw, py); g.stroke(); g.restore();
        if (hl.label) {
          g.fillStyle = hl.color || C.muted; g.font = font(8.8, 500);
          g.textAlign = 'right';
          if (py - y0 < 12) {
            g.textBaseline = 'top';
            g.fillText(hl.label, x0 + pw - 2, py + 3);
          } else {
            g.textBaseline = 'bottom';
            g.fillText(hl.label, x0 + pw - 2, py - 3);
          }
        }
      }
    }

    // 垂直事件虚线（如开墙、任务切换）
    for (const vl of vlines) {
      const px = X(vl.x);
      if (px >= x0 && px <= x0 + pw) {
        g.save(); g.setLineDash([3, 3]); g.strokeStyle = vl.color || C.warn; g.lineWidth = 1;
        g.beginPath(); g.moveTo(px, y0); g.lineTo(px, y0 + ph); g.stroke(); g.restore();
        if (vl.label) {
          g.fillStyle = vl.color || C.warn; g.font = font(8.5, 600);
          g.textAlign = 'left'; g.textBaseline = 'top';
          g.fillText(vl.label, Math.min(x0 + pw - 26, px + 3), y0 + 2);
        }
      }
    }

    // 裁剪绘图区
    g.save();
    g.beginPath(); g.rect(x0, y0 - 2, pw, ph + 4); g.clip();
    const end = Math.min(fi, xs.length - 1);

    // 1. 其余方法：淡灰参照线
    const grayCol = C.dark ? 'rgba(148,163,184,0.32)' : 'rgba(100,116,139,0.28)';
    for (const [id, c] of Object.entries(curves)) {
      if (id === activeId || !c || !c.mean) continue;
      g.strokeStyle = grayCol; g.lineWidth = 1.15; g.lineJoin = 'round';
      g.beginPath();
      let pen = false;
      for (let i = 0; i <= end; i++) {
        const v = c.mean[i];
        if (!Number.isFinite(v)) { pen = false; continue; }
        const px = X(xs[i]), py = Y(v);
        if (pen) g.lineTo(px, py); else { g.moveTo(px, py); pen = true; }
      }
      g.stroke();
    }

    // 2. 当前方法：±SD 阴影带 + 粗彩线 + 末端圆点
    const cur = curves[activeId];
    if (cur && cur.mean) {
      if (cur.std && end >= 1) {
        g.fillStyle = hexToRgba(activeColor, C.dark ? 0.22 : 0.14);
        g.beginPath();
        let started = false;
        for (let i = 0; i <= end; i++) {
          const m = cur.mean[i], s = cur.std[i] || 0;
          if (!Number.isFinite(m)) continue;
          const px = X(xs[i]), py = Y(m + s);
          if (!started) { g.moveTo(px, py); started = true; } else g.lineTo(px, py);
        }
        for (let i = end; i >= 0; i--) {
          const m = cur.mean[i], s = cur.std[i] || 0;
          if (!Number.isFinite(m)) continue;
          g.lineTo(X(xs[i]), Y(logY ? Math.max(ymin, m - s) : (m - s)));
        }
        if (started) { g.closePath(); g.fill(); }
      }
      g.strokeStyle = activeColor; g.lineWidth = 2.1; g.lineJoin = 'round';
      g.beginPath();
      let pen = false, lx = null, ly = null;
      for (let i = 0; i <= end; i++) {
        const v = cur.mean[i];
        if (!Number.isFinite(v)) { pen = false; continue; }
        const px = X(xs[i]), py = Y(v);
        if (pen) g.lineTo(px, py); else { g.moveTo(px, py); pen = true; }
        lx = px; ly = py;
      }
      g.stroke();
      if (lx != null) {
        g.fillStyle = activeColor;
        g.beginPath(); g.arc(lx, ly, 3.2, 0, Math.PI * 2); g.fill();
        g.strokeStyle = C.bg; g.lineWidth = 1.2; g.stroke();
      }
    }
    g.restore();

    // 轴标签
    g.fillStyle = C.muted; g.font = font(9.5, 500);
    if (xlabel) {
      g.textAlign = 'center'; g.textBaseline = 'bottom';
      g.fillText(xlabel, x0 + pw / 2, rect.y + rect.h);
    }
    if (ylabel) {
      g.save();
      g.translate(rect.x + 9, y0 + ph / 2);
      g.rotate(-Math.PI / 2);
      g.textAlign = 'center'; g.textBaseline = 'middle';
      g.fillText(ylabel, 0, 0);
      g.restore();
    }
    g.restore();
    return { X, Y, x0, y0, pw, ph };
  }

  /* 通用紧凑柱状图绘制器（权重向量 / 双峰分布 / Q 值对照） */
  function drawBars(g, rect, opt) {
    const {
      labels, values, colors, ymin = 0, ymax = 1, title = '',
      refY = null, refLabel = '', C, font,
    } = opt;
    const pad = { l: 28, r: 6, t: title ? 16 : 8, b: 20 };
    const x0 = rect.x + pad.l, y0 = rect.y + pad.t;
    const pw = Math.max(24, rect.w - pad.l - pad.r);
    const ph = Math.max(24, rect.h - pad.t - pad.b);
    const span = Math.max(1e-9, ymax - ymin);
    const Y = (v) => y0 + (1 - (Math.max(ymin, Math.min(ymax, v)) - ymin) / span) * ph;
    const yZero = Y(Math.max(ymin, Math.min(ymax, 0)));

    g.save();
    if (title) {
      g.fillStyle = C.soft; g.font = font(9.5, 600);
      g.textAlign = 'center'; g.textBaseline = 'top';
      g.fillText(title, rect.x + rect.w / 2, rect.y + 2);
    }
    g.strokeStyle = C.line; g.lineWidth = 0.8;
    g.beginPath(); g.moveTo(x0, yZero); g.lineTo(x0 + pw, yZero); g.stroke();
    g.strokeStyle = C.rule; g.lineWidth = 0.9;
    g.beginPath(); g.moveTo(x0, y0); g.lineTo(x0, y0 + ph); g.lineTo(x0 + pw, y0 + ph); g.stroke();

    g.fillStyle = C.muted; g.font = font(8.5, 400, true);
    g.textAlign = 'right'; g.textBaseline = 'middle';
    [ymin, (ymin + ymax) / 2, ymax].forEach((v) => g.fillText(fmtNum(v, Math.abs(ymax) >= 10 ? 0 : 1), x0 - 3, Y(v)));

    const n = values.length;
    const step = pw / Math.max(1, n);
    const bw = Math.max(2, step * 0.68);
    for (let i = 0; i < n; i++) {
      const v = Number.isFinite(values[i]) ? values[i] : 0;
      const bx = x0 + i * step + (step - bw) / 2;
      const by = Y(v);
      const top = Math.min(by, yZero), bh = Math.max(1, Math.abs(by - yZero));
      g.fillStyle = Array.isArray(colors) ? colors[i % colors.length] : colors;
      g.fillRect(bx, top, bw, bh);
      if (labels && labels[i] != null && (n <= 10 || i % Math.ceil(n / 6) === 0)) {
        g.fillStyle = C.muted; g.font = font(8.5, 500);
        g.textAlign = 'center'; g.textBaseline = 'top';
        g.fillText(String(labels[i]), bx + bw / 2, y0 + ph + 3);
      }
    }
    if (refY != null) {
      const ry = Y(refY);
      g.save(); g.setLineDash([3, 3]); g.strokeStyle = C.warn; g.lineWidth = 1;
      g.beginPath(); g.moveTo(x0, ry); g.lineTo(x0 + pw, ry); g.stroke(); g.restore();
      if (refLabel) {
        g.fillStyle = C.warn; g.font = font(8.5, 600); g.textAlign = 'right'; g.textBaseline = 'bottom';
        g.fillText(refLabel, x0 + pw - 2, ry - 2);
      }
    }
    g.restore();
  }

  /* 挂载一套完整多卡同步对比交互组件 */
  function mount(ctx, spec) {
    const el = ctx.el;
    const params = {};
    let seed = spec.seed ?? 42;
    let speed = 1;
    let fi = 0;
    let acc = 0;
    let hold = 0;
    let sim = null;

    if (spec.subtitle) {
      ctx.stage.append(el('div', { class: 'sc-sub', text: spec.subtitle }));
    }

    // 控制栏：播放/暂停 + 单步 + 倍速 + 时间轴 + 重置/换种子
    const playBtn = ctx.button('暂停', () => {
      if (loop.running) { loop.stop(); syncPlayBtn(); }
      else {
        if (sim && fi >= sim.nFrames - 1) fi = 0;
        hold = 0; acc = 0; loop.start(); syncPlayBtn();
      }
    }, true);
    const stepBtn = ctx.button('单步', () => {
      if (loop.running) { loop.stop(); syncPlayBtn(); }
      if (!sim) return;
      fi = (fi + 1) % sim.nFrames;
      syncScrub(); paintAll();
    });
    const speedSeg = ctx.segmented([[0.5, '0.5×'], [1, '1×'], [2, '2×'], [4, '4×']], 1, (v) => { speed = v; }, '播放倍速');
    const scrubInput = el('input', { type: 'range', min: 0, max: 1, step: 1, value: 0, 'aria-label': '演化进度' });
    const scrubOut = el('output', { text: '' });
    scrubInput.addEventListener('input', () => {
      if (loop.running) { loop.stop(); syncPlayBtn(); }
      fi = +scrubInput.value;
      if (sim) scrubOut.textContent = sim.frameLabel(fi);
      paintAll();
    });
    const scrubWrap = el('label', { class: 'sc-scrub' }, scrubInput, scrubOut);
    const resetBtn = ctx.button('重播', () => {
      fi = 0; hold = 0; acc = 0;
      syncScrub(); paintAll();
      if (!ctx.reduced()) { loop.start(); syncPlayBtn(); }
    });
    const seedBtn = ctx.button('换种子', () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      rebuild(true);
    });
    ctx.stage.append(el('div', { class: 'sc-bar' }, playBtn, stepBtn, speedSeg.node, scrubWrap, resetBtn, seedBtn));

    // 可选超参控件区
    if (spec.controls && spec.controls.length) {
      const pRow = el('div', { class: 'sc-params' });
      for (const c of spec.controls) {
        params[c.key] = c.value;
        if (c.type === 'slider') {
          const sl = ctx.slider({
            label: c.label, min: c.min, max: c.max, step: c.step, value: c.value,
            format: c.format || ((x) => String(x)),
            oninput: (v) => { params[c.key] = v; rebuild(false); },
          });
          pRow.append(sl.node);
        } else if (c.type === 'segmented') {
          const sg = ctx.segmented(c.options, c.value, (v) => { params[c.key] = v; rebuild(false); }, c.label || '');
          pRow.append(el('span', { class: 'demo-note', text: c.label || '' }), sg.node);
        }
      }
      ctx.stage.append(pRow);
    }

    // 卡片网格
    const cols = spec.cols || (spec.methods.length === 3 ? 3 : 2);
    const grid = el('div', { class: 'sc-grid' + (cols === 3 ? ' sc-cols-3' : '') });
    const cardMap = new Map();
    for (let idx = 0; idx < spec.methods.length; idx++) {
      const m = spec.methods[idx];
      const nameEl = el('span', { class: 'sc-card-name', text: m.name });
      const statEl = el('span', { class: 'sc-card-stat', text: '' });
      const formEl = el('div', { class: 'sc-card-formula' });
      formEl.innerHTML = ctx.m(m.formula || '');
      const card = el('div', { class: 'sc-card' }, el('div', { class: 'sc-card-top' }, nameEl, statEl), formEl);
      const cv = ctx.canvas({
        parent: card,
        aspect: spec.aspect ?? 0.44,
        minHeight: spec.minHeight ?? 148,
        maxHeight: spec.maxHeight ?? 215,
        label: m.name + ' 动态演化对照',
        draw(g, w, h) {
          if (!sim) return;
          const C = ctx.colors();
          const pal = palette(C);
          const col = pal[(m.colorKey ?? idx) % pal.length];
          card.style.setProperty('--sc-col', col);
          const cObj = sim.cards[m.id];
          if (!cObj) return;
          statEl.textContent = cObj.metricText ? cObj.metricText(fi) : '';
          const { left, right } = splitCard(w, h, spec.leftRatio ?? 0.46);
          if (cObj.drawLeft) cObj.drawLeft(g, left, fi, C, col, ctx.font.bind(ctx));
          const cs = sim.curveSpec || {};
          drawSyncCurve(g, right, {
            xs: sim.checkpoints,
            curves: sim.allCurves,
            activeId: m.id,
            activeColor: col,
            fi,
            ymin: cs.ymin ?? 0,
            ymax: cs.ymax ?? 1,
            xlabel: m.xlabel || cs.xlabel || '',
            ylabel: cs.ylabel || '',
            hlines: cs.hlines || [],
            vlines: cs.vlines || [],
            logY: !!cs.logY,
            C,
            font: ctx.font.bind(ctx),
          });
        },
      });
      grid.append(card);
      cardMap.set(m.id, { card, statEl, cv, m, idx });
    }
    ctx.stage.append(grid);

    // 底部简洁图例
    const leg = el('div', { class: 'sc-foot-legend' });
    const renderLegend = () => {
      const C = ctx.colors();
      const pal = palette(C);
      leg.replaceChildren(
        ...spec.methods.map((m, i) => {
          const col = pal[(m.colorKey ?? i) % pal.length];
          return el('span', {}, el('i', { style: `background:${col}` }), m.short || m.name);
        }),
        el('span', {}, el('i', { style: `background:${C.muted};opacity:.45` }), '灰线 = 其余方法对照')
      );
    };
    ctx.stage.append(leg);
    ctx.onRedraw(renderLegend);

    function syncPlayBtn() {
      playBtn.textContent = loop.running ? '暂停' : '播放';
    }
    function syncScrub() {
      if (!sim) return;
      scrubInput.max = String(Math.max(0, sim.nFrames - 1));
      scrubInput.value = String(fi);
      scrubOut.textContent = sim.frameLabel(fi);
    }
    function paintAll() {
      cardMap.forEach((c) => c.cv.paint());
    }

    const baseFps = spec.fps ?? 7;
    const holdEnd = spec.holdEnd ?? 12;
    const loop = ctx.loop((dt) => {
      if (!sim || sim.nFrames <= 1) return false;
      acc += dt * baseFps * speed;
      if (acc < 1) return true;
      const steps = Math.min(4, Math.floor(acc));
      acc -= steps;
      for (let s = 0; s < steps; s++) {
        if (fi < sim.nFrames - 1) {
          fi++;
        } else {
          hold++;
          if (hold >= holdEnd) { fi = 0; hold = 0; }
        }
      }
      syncScrub();
      paintAll();
      return true;
    });
    loop.onstop = syncPlayBtn;

    function rebuild(resetFrame) {
      sim = spec.simulate(params, seed);
      if (resetFrame || fi >= sim.nFrames) fi = ctx.reduced() ? Math.max(0, sim.nFrames - 1) : 0;
      hold = 0; acc = 0;
      syncScrub();
      renderLegend();
      paintAll();
      if (!ctx.reduced() && !loop.running && resetFrame) {
        loop.start();
        syncPlayBtn();
      }
    }

    rebuild(true);
    if (ctx.reduced()) {
      fi = Math.max(0, sim.nFrames - 1);
      syncScrub();
      paintAll();
      syncPlayBtn();
    } else {
      loop.start();
      syncPlayBtn();
    }
  }

  window.RLSimCompare = { mount, palette, hexToRgba, fmtNum, splitCard, drawGrid, drawSyncCurve, drawBars };
})();
