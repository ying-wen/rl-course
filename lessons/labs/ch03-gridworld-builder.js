/* ==========================================================================
   v3.0 Real-Simulation Microworld #5: ch03-gridworld-builder
   Interactive 7x9 Gridworld MDP builder with exact synchronous Bellman
   optimality value iteration, finite-horizon backward induction, live
   contraction curve, 4-action Q(s,a) compass, and WASD / Arrow play.
   ========================================================================== */
(function (global) {
  "use strict";

  const LAB_ID = "ch03-gridworld-builder";
  const ROWS = 7;
  const COLS = 9;
  const CELLS = ROWS * COLS;

  const EMPTY = 0;
  const WALL = 1;
  const MUD = 2;
  const CLIFF = 3;
  const GOAL_BIG = 4;
  const GOAL_SMALL = 5;

  const REWARD_EMPTY = -0.04;
  const REWARD_MUD = -0.50;
  const REWARD_CLIFF = -10.0;
  const REWARD_GOAL_BIG = 10.0;
  const REWARD_GOAL_SMALL = 2.0;

  const MAX_INF_SWEEPS = 120;
  const INF_TOL = 1e-4;
  const MAX_FIN_H = 16;
  const TIE_EPS = 1e-7;

  // Action indices: 0 = up, 1 = right, 2 = down, 3 = left
  const DR = [-1, 0, 1, 0];
  const DC = [0, 1, 0, -1];
  const DIR_ANGLES = [-Math.PI / 2, 0, Math.PI / 2, Math.PI];
  const DIR_ARROWS = ["\u2191", "\u2192", "\u2193", "\u2190"];

  const MINUS = "\u2212";
  const FONT_SANS =
    '-apple-system, BlinkMacSystemFont, "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", "Noto Sans CJK SC", "Segoe UI", sans-serif';
  const FONT_MONO =
    'ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace';

  const FORMULA_INF =
    "V_{k+1}(s) = \\max_{a\\in\\mathcal{A}} \\sum_{s',r} p(s',r\\mid s,a)\\,\\bigl[r + \\gamma V_k(s')\\bigr]";
  const FORMULA_FIN =
    "V_{h}^{*}(s) = \\max_{a\\in\\mathcal{A}} \\sum_{s',r} p(s',r\\mid s,a)\\,\\bigl[r + \\gamma V_{h-1}^{*}(s')\\bigr],\\quad V_{0}^{*}(s)=0";

  const HINT_INF =
    "点击或拖拽格子绘制地形（点 +10 终点可切 +2）；悬停查看四向 Q(s,a)；按 WASD / 方向键操控，R 复位。";
  const HINT_FIN =
    "拖动剩余步数 $H$ 观察有限期倒推策略翻转；点击或拖拽格子绘制地形；按 WASD / 方向键操控，R 复位。";

  const BRUSH_META = {
    wall: { label: "墙体", cell: WALL, color: "#334155", fill: "rgba(51,65,85,0.28)" },
    mud: { label: "泥地", cell: MUD, color: "#B45309", fill: "rgba(180,83,9,0.22)" },
    cliff: { label: "悬崖", cell: CLIFF, color: "#B91C1C", fill: "rgba(185,28,28,0.24)" },
    goal: { label: "终点", cell: GOAL_BIG, color: "#15803D", fill: "rgba(21,128,61,0.24)" },
    empty: { label: "擦除", cell: EMPTY, color: "#64748B", fill: "rgba(100,116,139,0.14)" }
  };

  const CHAR_TO_CELL = {
    ".": EMPTY,
    "#": WALL,
    "M": MUD,
    "C": CLIFF,
    "G": GOAL_BIG,
    "g": GOAL_SMALL,
    "S": EMPTY
  };

  const PRESETS = {
    dual: {
      name: "双终点权衡",
      rows: [
        ".........",
        "..###..G.",
        "....#....",
        "..S.MM...",
        "....###..",
        ".g.......",
        "........."
      ]
    },
    cliff: {
      name: "悬崖绕行",
      rows: [
        ".........",
        ".........",
        "...MMM...",
        ".........",
        ".........",
        ".........",
        "S.CCCCC.G"
      ]
    },
    maze: {
      name: "经典迷宫",
      rows: [
        ".....#...",
        ".g.#.#.G.",
        ".###.#...",
        ".....#.#.",
        ".#.###.#.",
        ".S.MM....",
        "........."
      ]
    }
  };

  const FALLBACK_PALETTE = {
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
    rule: "#E2E8F0",
    white: "#FFFFFF"
  };

  /* ------------------------------------------------------------------------
     Math, formatting & canvas helpers
     ------------------------------------------------------------------------ */
  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function lerp(a, b, t) {
    return a + (b - a) * t;
  }

  function lerpAngle(a, b, t) {
    let diff = b - a;
    while (diff > Math.PI) diff -= Math.PI * 2;
    while (diff < -Math.PI) diff += Math.PI * 2;
    return a + diff * t;
  }

  function fallbackMulberry32(seed) {
    let a = seed >>> 0;
    return function next() {
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function mixRgb(a, b, t) {
    const k = clamp(t, 0, 1);
    const r = Math.round(a[0] + (b[0] - a[0]) * k);
    const g = Math.round(a[1] + (b[1] - a[1]) * k);
    const bl = Math.round(a[2] + (b[2] - a[2]) * k);
    return "rgb(" + r + "," + g + "," + bl + ")";
  }

  function valueToFill(v) {
    const WHITE = [255, 255, 255];
    const POS1 = [224, 242, 254];
    const POS2 = [153, 246, 228];
    const POS3 = [74, 222, 128];
    const NEG1 = [255, 241, 242];
    const NEG2 = [254, 205, 211];
    const NEG3 = [252, 165, 165];

    if (!Number.isFinite(v) || Math.abs(v) < 1e-4) {
      return "#FFFFFF";
    }
    const mag = Math.pow(clamp(Math.abs(v) / 10.0, 0, 1), 0.68);
    if (v > 0) {
      if (mag < 0.35) return mixRgb(WHITE, POS1, mag / 0.35);
      if (mag < 0.72) return mixRgb(POS1, POS2, (mag - 0.35) / 0.37);
      return mixRgb(POS2, POS3, (mag - 0.72) / 0.28);
    }
    if (mag < 0.32) return mixRgb(WHITE, NEG1, mag / 0.32);
    if (mag < 0.68) return mixRgb(NEG1, NEG2, (mag - 0.32) / 0.36);
    return mixRgb(NEG2, NEG3, (mag - 0.68) / 0.32);
  }

  function fmtSigned(v, dec) {
    const d = dec === undefined ? 2 : dec;
    const safe = Number.isFinite(v) ? v : 0;
    const eps = Math.pow(10, -d) * 0.49;
    const clean = Math.abs(safe) < eps ? 0 : safe;
    if (clean > 0) return "+" + clean.toFixed(d);
    if (clean < 0) return MINUS + Math.abs(clean).toFixed(d);
    return (0).toFixed(d);
  }

  function fmtCell(v, dec) {
    const d = dec === undefined ? 2 : dec;
    const safe = Number.isFinite(v) ? v : 0;
    const eps = Math.pow(10, -d) * 0.49;
    const clean = Math.abs(safe) < eps ? 0 : safe;
    if (clean < 0) return MINUS + Math.abs(clean).toFixed(d);
    return clean.toFixed(d);
  }

  function fmtResidual(d) {
    if (!Number.isFinite(d)) return "\u2014";
    if (d <= 0) return "0";
    if (d >= 1) return d.toFixed(2);
    if (d >= 0.01) return d.toFixed(3);
    if (d >= 1e-4) return d.toFixed(4);
    return d.toExponential(1).replace("e-", "e" + MINUS);
  }

  function roundRectPath(ctx, x, y, w, h, r) {
    const rr = Math.max(0, Math.min(r, w * 0.5, h * 0.5));
    ctx.beginPath();
    ctx.moveTo(x + rr, y);
    ctx.arcTo(x + w, y, x + w, y + h, rr);
    ctx.arcTo(x + w, y + h, x, y + h, rr);
    ctx.arcTo(x, y + h, x, y, rr);
    ctx.arcTo(x, y, x + w, y, rr);
    ctx.closePath();
  }

  function measureW(ctx, text) {
    if (ctx && typeof ctx.measureText === "function") {
      return ctx.measureText(text).width;
    }
    return String(text || "").length * 6.5;
  }

  function drawDash(ctx, pattern) {
    if (ctx && typeof ctx.setLineDash === "function") {
      ctx.setLineDash(pattern);
    }
  }

  function drawStar(ctx, cx, cy, outerR, innerR, points) {
    ctx.beginPath();
    const step = Math.PI / points;
    let rot = -Math.PI / 2;
    for (let i = 0; i < points * 2; i++) {
      const r = i % 2 === 0 ? outerR : innerR;
      const x = cx + Math.cos(rot) * r;
      const y = cy + Math.sin(rot) * r;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
      rot += step;
    }
    ctx.closePath();
  }

  function drawDiamond(ctx, cx, cy, rx, ry) {
    ctx.beginPath();
    ctx.moveTo(cx, cy - ry);
    ctx.lineTo(cx + rx, cy);
    ctx.lineTo(cx, cy + ry);
    ctx.lineTo(cx - rx, cy);
    ctx.closePath();
  }

  function drawArrowGlyph(ctx, cx, cy, angle, len, color, lineW, alpha) {
    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(angle);
    if (alpha !== undefined && alpha < 1) ctx.globalAlpha = alpha;
    const half = len * 0.52;
    const headLen = len * 0.44;
    const headW = len * 0.34;
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = lineW;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.beginPath();
    ctx.moveTo(-half, 0);
    ctx.lineTo(half - headLen * 0.55, 0);
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(half, 0);
    ctx.lineTo(half - headLen, -headW);
    ctx.lineTo(half - headLen * 0.78, 0);
    ctx.lineTo(half - headLen, headW);
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  /* ------------------------------------------------------------------------
     Exact MDP transitions & Bellman optimality DP helpers
     ------------------------------------------------------------------------ */
  function isTerminal(cell) {
    return cell === CLIFF || cell === GOAL_BIG || cell === GOAL_SMALL;
  }

  function stepReward(cell) {
    if (cell === GOAL_BIG) return REWARD_GOAL_BIG;
    if (cell === GOAL_SMALL) return REWARD_GOAL_SMALL;
    if (cell === CLIFF) return REWARD_CLIFF;
    if (cell === MUD) return REWARD_MUD;
    return REWARD_EMPTY;
  }

  function parsePreset(key) {
    const def = PRESETS[key] || PRESETS.dual;
    const grid = new Uint8Array(CELLS);
    let startIdx = 0;
    let foundStart = false;
    for (let r = 0; r < ROWS; r++) {
      const line = def.rows[r] || "";
      for (let c = 0; c < COLS; c++) {
        const ch = line.charAt(c) || ".";
        const idx = r * COLS + c;
        grid[idx] = CHAR_TO_CELL[ch] !== undefined ? CHAR_TO_CELL[ch] : EMPTY;
        if (ch === "S") {
          startIdx = idx;
          foundStart = true;
        }
      }
    }
    if (!foundStart) {
      startIdx = findNearestOpen(grid, 3 * COLS + 2);
    }
    return { grid: grid, startIdx: startIdx, name: def.name };
  }

  function findNearestOpen(grid, originIdx) {
    const or = Math.floor(clamp(originIdx, 0, CELLS - 1) / COLS);
    const oc = clamp(originIdx, 0, CELLS - 1) % COLS;
    let bestIdx = -1;
    let bestDist = Infinity;
    for (let r = 0; r < ROWS; r++) {
      for (let c = 0; c < COLS; c++) {
        const idx = r * COLS + c;
        if (grid[idx] !== EMPTY && grid[idx] !== MUD) continue;
        const d = Math.abs(r - or) + Math.abs(c - oc);
        if (d < bestDist) {
          bestDist = d;
          bestIdx = idx;
        }
      }
    }
    if (bestIdx !== -1) return bestIdx;
    for (let i = 0; i < CELLS; i++) {
      if (grid[i] !== WALL) return i;
    }
    return 0;
  }

  function computeQ(grid, prevV, idx, gamma, slip, outQ) {
    const r = Math.floor(idx / COLS);
    const c = idx % COLS;
    const pMain = 1 - slip;
    const pSide = slip * 0.5;
    for (let a = 0; a < 4; a++) {
      const d0 = a;
      const d1 = (a + 3) & 3;
      const d2 = (a + 1) & 3;
      let q = 0;
      for (let k = 0; k < 3; k++) {
        const prob = k === 0 ? pMain : pSide;
        if (prob <= 0) continue;
        const d = k === 0 ? d0 : k === 1 ? d1 : d2;
        let nr = r + DR[d];
        let nc = c + DC[d];
        if (nr < 0 || nr >= ROWS || nc < 0 || nc >= COLS || grid[nr * COLS + nc] === WALL) {
          nr = r;
          nc = c;
        }
        const ns = nr * COLS + nc;
        const nt = grid[ns];
        const rew = stepReward(nt);
        q += prob * (rew + (isTerminal(nt) ? 0 : gamma * prevV[ns]));
      }
      outQ[a] = q;
    }
    return outQ;
  }

  function bellmanSweep(grid, prevV, gamma, slip) {
    const nextV = new Float64Array(CELLS);
    const cellDelta = new Float64Array(CELLS);
    const policy = new Int8Array(CELLS);
    const tieMask = new Uint8Array(CELLS);
    const qBuf = new Float64Array(4);
    let maxDelta = 0;

    for (let s = 0; s < CELLS; s++) {
      const cell = grid[s];
      if (cell === WALL || isTerminal(cell)) {
        nextV[s] = 0;
        cellDelta[s] = 0;
        policy[s] = -1;
        tieMask[s] = 0;
        continue;
      }
      computeQ(grid, prevV, s, gamma, slip, qBuf);
      let best = -Infinity;
      let worst = Infinity;
      let bestA = 0;
      for (let a = 0; a < 4; a++) {
        const q = qBuf[a];
        if (q > best) {
          best = q;
          bestA = a;
        }
        if (q < worst) worst = q;
      }
      nextV[s] = best;
      const diff = Math.abs(best - prevV[s]);
      cellDelta[s] = diff;
      if (diff > maxDelta) maxDelta = diff;

      if (best - worst <= TIE_EPS) {
        policy[s] = -1;
        tieMask[s] = 15;
      } else {
        let mask = 0;
        // Prefer deterministic readable priority among strict ties: right, up, down, left
        const order = [1, 0, 2, 3];
        let chosen = bestA;
        let picked = false;
        for (let i = 0; i < 4; i++) {
          const a = order[i];
          if (best - qBuf[a] <= TIE_EPS) {
            mask |= 1 << a;
            if (!picked) {
              chosen = a;
              picked = true;
            }
          }
        }
        policy[s] = chosen;
        tieMask[s] = mask;
      }
    }

    return { V: nextV, cellDelta: cellDelta, policy: policy, tieMask: tieMask, maxDelta: maxDelta };
  }

  function solveMDP(grid, gamma, slip) {
    const zeroV = new Float64Array(CELLS);
    const zeroDelta = new Float64Array(CELLS);
    const emptyPi = new Int8Array(CELLS);
    emptyPi.fill(-1);
    const fullTie = new Uint8Array(CELLS);
    for (let s = 0; s < CELLS; s++) {
      fullTie[s] = grid[s] === WALL || isTerminal(grid[s]) ? 0 : 15;
    }

    const infV = [zeroV];
    const infCellDelta = [zeroDelta];
    const infPi = [emptyPi];
    const infMask = [fullTie];
    const infResiduals = [NaN];
    let converged = false;

    for (let k = 1; k <= MAX_INF_SWEEPS; k++) {
      const res = bellmanSweep(grid, infV[k - 1], gamma, slip);
      infV.push(res.V);
      infCellDelta.push(res.cellDelta);
      infPi.push(res.policy);
      infMask.push(res.tieMask);
      infResiduals.push(res.maxDelta);
      if (res.maxDelta < INF_TOL) {
        converged = true;
        break;
      }
    }

    // Exact finite-horizon backward induction shares the exact Bellman optimality
    // recursion from V_0* = 0; ensure at least MAX_FIN_H horizons are computed.
    const finV = [zeroV];
    const finCellDelta = [zeroDelta];
    const finPi = [emptyPi];
    const finMask = [fullTie];
    for (let h = 1; h <= MAX_FIN_H; h++) {
      if (h < infV.length) {
        finV.push(infV[h]);
        finCellDelta.push(infCellDelta[h]);
        finPi.push(infPi[h]);
        finMask.push(infMask[h]);
      } else {
        const res = bellmanSweep(grid, finV[h - 1], gamma, slip);
        finV.push(res.V);
        finCellDelta.push(res.cellDelta);
        finPi.push(res.policy);
        finMask.push(res.tieMask);
      }
    }

    return {
      infV: infV,
      infCellDelta: infCellDelta,
      infPi: infPi,
      infMask: infMask,
      infResiduals: infResiduals,
      infMaxK: infV.length - 1,
      converged: converged,
      finV: finV,
      finCellDelta: finCellDelta,
      finPi: finPi,
      finMask: finMask
    };
  }

  function mapKeyToCommand(key, code) {
    // Check physical key code first so active IME (key === "Process") still moves cleanly.
    const c = String(code || "");
    if (c === "KeyW" || c === "ArrowUp") return 0;
    if (c === "KeyD" || c === "ArrowRight") return 1;
    if (c === "KeyS" || c === "ArrowDown") return 2;
    if (c === "KeyA" || c === "ArrowLeft") return 3;
    if (c === "KeyR") return "reset";
    if (!c) {
      const k = String(key || "").toLowerCase();
      if (k === "w" || k === "arrowup") return 0;
      if (k === "d" || k === "arrowright") return 1;
      if (k === "s" || k === "arrowdown") return 2;
      if (k === "a" || k === "arrowleft") return 3;
      if (k === "r") return "reset";
    }
    return null;
  }

  /* ------------------------------------------------------------------------
     Lab registration spec
     ------------------------------------------------------------------------ */
  const LAB_SPEC = {
    id: LAB_ID,
    chapter: 3,
    title: "可自由画图 Gridworld MDP 与价值迭代建造器",
    subtitle:
      "自由绘制墙体、泥地、悬崖与终点，实时观测精确 Bellman 值迭代波前传播与有限期倒推最优策略，并可用方向键 / WASD 亲自操控",
    tag: "有限 MDP · 可建造可操控",
    formula: FORMULA_INF,
    controls: [
      {
        id: "brush",
        type: "select",
        label: "画笔",
        options: [
          { value: "wall", label: "墙体" },
          { value: "mud", label: "泥地" },
          { value: "cliff", label: "悬崖" },
          { value: "goal", label: "终点" },
          { value: "empty", label: "擦除" }
        ],
        default: "wall"
      },
      {
        id: "horizon",
        type: "select",
        label: "模式",
        options: [
          { value: "inf", label: "无限期" },
          { value: "fin", label: "有限期倒推" }
        ],
        default: "inf"
      },
      { id: "remH", type: "slider", label: "剩余步数 $H$", min: 1, max: 16, step: 1, default: 6 },
      {
        id: "gamma",
        type: "slider",
        label: "折扣率 $\\gamma$",
        min: 0.50,
        max: 0.99,
        step: 0.01,
        default: 0.90,
        format: function (v) {
          return Number(v).toFixed(2);
        }
      },
      {
        id: "slip",
        type: "slider",
        label: "侧滑概率",
        min: 0.00,
        max: 0.40,
        step: 0.05,
        default: 0.10,
        format: function (v) {
          return Math.round(Number(v) * 100) + "%";
        }
      },
      {
        id: "preset",
        type: "select",
        label: "地图",
        options: [
          { value: "dual", label: "双终点权衡" },
          { value: "cliff", label: "悬崖绕行" },
          { value: "maze", label: "经典迷宫" }
        ],
        default: "dual"
      },
      { id: "stepVI", type: "button", label: "迭代 1 轮", tone: "teal" },
      { id: "runVI", type: "button", label: "重置并动画求解", tone: "primary" }
    ],

    mount: function mount(host) {
      const H = host || {};
      const P = Object.assign({}, FALLBACK_PALETTE, H.P || {});
      const store = H.store;
      const rng =
        H.sim && typeof H.sim.mulberry32 === "function"
          ? H.sim.mulberry32(20260303)
          : fallbackMulberry32(20260303);

      function readStore(key, fallback) {
        if (store && typeof store.get === "function") {
          const v = store.get(key);
          if (v !== undefined && v !== null) return v;
        }
        return fallback;
      }

      const params = {
        brush: BRUSH_META[readStore("brush", "wall")] ? readStore("brush", "wall") : "wall",
        horizon: readStore("horizon", "inf") === "fin" ? "fin" : "inf",
        remH: clamp(Math.round(Number(readStore("remH", 6)) || 6), 1, MAX_FIN_H),
        gamma: clamp(Number(readStore("gamma", 0.90)) || 0.90, 0.50, 0.99),
        slip: clamp(Number(readStore("slip", 0.10)), 0.00, 0.40),
        preset: PRESETS[readStore("preset", "dual")] ? readStore("preset", "dual") : "dual"
      };
      if (!Number.isFinite(params.slip)) params.slip = 0.10;

      const initialMap = parsePreset(params.preset);
      let grid = initialMap.grid;
      let startIdx = initialMap.startIdx;
      let mapName = initialMap.name;
      let isCustomEdited = false;

      let dp = solveMDP(grid, params.gamma, params.slip);

      // Value-iteration display state (starts converged on frame 1)
      let animating = false;
      let animK = dp.infMaxK;
      let displayK = dp.infMaxK;
      let lastAnimIntK = dp.infMaxK;
      let animH = params.remH;
      let animTargetH = params.remH;
      let lastAnimIntH = params.remH;

      const renderV = new Float64Array(CELLS);
      const cellHalo = new Float32Array(CELLS);
      const flipFlash = new Float32Array(CELLS);
      const paintRipple = new Float32Array(CELLS);
      const arrowAngle = new Float32Array(CELLS);
      const prevPolicy = new Int8Array(CELLS);
      prevPolicy.fill(-1);

      // Agent state
      let agentIdx = startIdx;
      let agentVisR = Math.floor(startIdx / COLS);
      let agentVisC = startIdx % COLS;
      let agentRecoilR = 0;
      let agentRecoilC = 0;
      let agentFacing = 1;
      let agentReturn = 0;
      let agentSteps = 0;
      let hasWalked = false;
      let lastEpisodeReturn = null;
      let lastOutcome = "";
      let agentResetTimer = 0;
      let agentTrail = [startIdx];

      // Floating popups, rings & brief status note
      const popups = [];
      const rings = [];
      let statusNote = "";
      let statusTimer = 0;

      // Pointer & keyboard state
      let hoverIdx = -1;
      let isPainting = false;
      let activePaintCell = WALL;
      let lastPaintedIdx = -1;
      const heldDirs = [];
      let repeatTimer = 0;
      let elapsed = 0;
      let destroyed = false;

      // Layout cache
      let viewW = typeof H.width === "number" && H.width > 0 ? H.width : 1080;
      let viewH = typeof H.height === "number" && H.height > 0 ? H.height : 600;
      let layout = null;
      let lastMetricsKey = "";

      function setCursor(cur) {
        if (H.canvas && H.canvas.style) {
          H.canvas.style.cursor = cur || "";
        }
      }

      function showNote(text, duration) {
        statusNote = String(text || "");
        statusTimer = duration === undefined ? 2.4 : duration;
      }

      function getCurrentSlice() {
        if (params.horizon === "fin") {
          const h = animating ? clamp(Math.floor(animH + 1e-6), 0, MAX_FIN_H) : params.remH;
          const prevV = h >= 1 ? dp.finV[h - 1] : dp.finV[0];
          return {
            mode: "fin",
            idx: h,
            V: dp.finV[h],
            prevV: prevV,
            pi: dp.finPi[h],
            mask: dp.finMask[h],
            cellDelta: dp.finCellDelta[h],
            maxDelta: h >= 1 && h < dp.infResiduals.length ? dp.infResiduals[h] : 0
          };
        }
        const k = animating ? clamp(Math.floor(animK + 1e-6), 0, dp.infMaxK) : clamp(displayK, 0, dp.infMaxK);
        const prevV = k >= 1 ? dp.infV[k - 1] : dp.infV[0];
        return {
          mode: "inf",
          idx: k,
          V: dp.infV[k],
          prevV: prevV,
          pi: dp.infPi[k],
          mask: dp.infMask[k],
          cellDelta: dp.infCellDelta[k],
          maxDelta: k >= 1 ? dp.infResiduals[k] : NaN
        };
      }

      function snapVisualsToSlice() {
        const sl = getCurrentSlice();
        for (let s = 0; s < CELLS; s++) {
          renderV[s] = sl.V[s];
          prevPolicy[s] = sl.pi[s];
          arrowAngle[s] = sl.pi[s] >= 0 ? DIR_ANGLES[sl.pi[s]] : 0;
          cellHalo[s] = 0;
          flipFlash[s] = 0;
        }
      }

      function markPolicyFlips(newPi, deltaArr) {
        for (let s = 0; s < CELLS; s++) {
          if (grid[s] === WALL || isTerminal(grid[s])) {
            prevPolicy[s] = -1;
            continue;
          }
          const a = newPi[s];
          const old = prevPolicy[s];
          if (old >= 0 && a >= 0 && a !== old) {
            flipFlash[s] = 1.0;
          } else if (old < 0 && a >= 0) {
            arrowAngle[s] = DIR_ANGLES[a];
          }
          prevPolicy[s] = a;
          if (deltaArr) {
            const d = deltaArr[s];
            if (d > 1e-3) {
              const glow = clamp(Math.pow(d / 2.2, 0.52), 0.14, 1.0);
              if (glow > cellHalo[s]) cellHalo[s] = glow;
            }
          }
        }
      }

      function resetAgent(clearHistory) {
        if (grid[startIdx] === WALL || isTerminal(grid[startIdx])) {
          startIdx = findNearestOpen(grid, startIdx);
        }
        agentIdx = startIdx;
        agentVisR = Math.floor(startIdx / COLS);
        agentVisC = startIdx % COLS;
        agentRecoilR = 0;
        agentRecoilC = 0;
        agentReturn = 0;
        agentSteps = 0;
        agentResetTimer = 0;
        agentTrail = [startIdx];
        if (clearHistory) {
          hasWalked = false;
          lastEpisodeReturn = null;
          lastOutcome = "";
        }
      }

      function syncFormulaAndHint() {
        if (typeof H.setFormula === "function") {
          H.setFormula(params.horizon === "fin" ? FORMULA_FIN : FORMULA_INF);
        }
        if (typeof H.setHint === "function") {
          H.setHint(params.horizon === "fin" ? HINT_FIN : HINT_INF);
        }
      }

      function traceGreedyPath(fromIdx, sl) {
        const path = [];
        if (fromIdx < 0 || fromIdx >= CELLS || grid[fromIdx] === WALL || isTerminal(grid[fromIdx])) {
          return { path: path, outcome: "none" };
        }
        path.push(fromIdx);
        let cur = fromIdx;
        if (sl.mode === "fin") {
          let rem = sl.idx;
          const limit = Math.min(rem, 20);
          for (let step = 0; step < limit; step++) {
            const a = dp.finPi[rem][cur];
            if (a < 0) return { path: path, outcome: "none" };
            const r = Math.floor(cur / COLS);
            const c = cur % COLS;
            let nr = r + DR[a];
            let nc = c + DC[a];
            if (nr < 0 || nr >= ROWS || nc < 0 || nc >= COLS || grid[nr * COLS + nc] === WALL) {
              return { path: path, outcome: "none" };
            }
            cur = nr * COLS + nc;
            path.push(cur);
            rem -= 1;
            const t = grid[cur];
            if (t === GOAL_BIG) return { path: path, outcome: "big" };
            if (t === GOAL_SMALL) return { path: path, outcome: "small" };
            if (t === CLIFF) return { path: path, outcome: "cliff" };
          }
          return { path: path, outcome: "none" };
        }
        const seen = new Uint8Array(CELLS);
        seen[cur] = 1;
        for (let step = 0; step < 24; step++) {
          const a = sl.pi[cur];
          if (a < 0) return { path: path, outcome: "none" };
          const r = Math.floor(cur / COLS);
          const c = cur % COLS;
          let nr = r + DR[a];
          let nc = c + DC[a];
          if (nr < 0 || nr >= ROWS || nc < 0 || nc >= COLS || grid[nr * COLS + nc] === WALL) {
            return { path: path, outcome: "none" };
          }
          cur = nr * COLS + nc;
          path.push(cur);
          const t = grid[cur];
          if (t === GOAL_BIG) return { path: path, outcome: "big" };
          if (t === GOAL_SMALL) return { path: path, outcome: "small" };
          if (t === CLIFF) return { path: path, outcome: "cliff" };
          if (seen[cur]) return { path: path, outcome: "none" };
          seen[cur] = 1;
        }
        return { path: path, outcome: "none" };
      }

      function pushMetrics(force) {
        if (typeof H.setMetrics !== "function") return;
        const sl = getCurrentSlice();
        const vStart = grid[startIdx] !== WALL ? sl.V[startIdx] : 0;
        const shownG =
          agentSteps > 0 || agentResetTimer > 0
            ? agentReturn
            : lastEpisodeReturn !== null
            ? lastEpisodeReturn
            : 0;
        const gLabel =
          !hasWalked
            ? "累计回报 G"
            : agentSteps > 0 || agentResetTimer > 0
            ? "本局回报 G"
            : "上局回报 G";
        const gTone = !hasWalked ? "muted" : shownG > 0.05 ? "green" : shownG < -0.5 ? "red" : "gold";
        const gVal = !hasWalked ? "待操控" : fmtSigned(shownG, 2);

        let items;
        if (params.horizon === "fin") {
          const traced = traceGreedyPath(startIdx, sl);
          let targetVal = "未达终点";
          let targetTone = "muted";
          if (traced.outcome === "big") {
            targetVal = "大终点 +10";
            targetTone = "green";
          } else if (traced.outcome === "small") {
            targetVal = "小终点 +2";
            targetTone = "gold";
          } else if (traced.outcome === "cliff") {
            targetVal = "悬崖 " + MINUS + "10";
            targetTone = "red";
          }
          const hText = animating ? sl.idx + " / " + animTargetH + " 步" : params.remH + " 步";
          items = [
            { label: "剩余步数 H", value: hText, tone: "brand" },
            { label: "起点最优导向", value: targetVal, tone: targetTone },
            { label: "起点价值 V*(S)", value: fmtSigned(vStart, 2), tone: vStart >= 0 ? "teal" : "red" },
            { label: gLabel, value: gVal, tone: gTone }
          ];
        } else {
          const isDone = !animating && sl.idx >= dp.infMaxK && dp.converged;
          const kVal = isDone ? sl.idx + " (收敛)" : String(sl.idx);
          const dVal = sl.idx === 0 ? "\u2014" : fmtResidual(sl.maxDelta);
          const dTone = sl.idx === 0 ? "muted" : sl.maxDelta < INF_TOL * 10 ? "teal" : "gold";
          items = [
            { label: "迭代轮次 k", value: kVal, tone: isDone ? "green" : "brand" },
            { label: "残差 \u2016\u0394V\u2016\u221e", value: dVal, tone: dTone },
            { label: "起点价值 V(S)", value: fmtSigned(vStart, 2), tone: vStart >= 0 ? "brand" : "red" },
            { label: gLabel, value: gVal, tone: gTone }
          ];
        }

        const key =
          items[0].value + "|" + items[1].value + "|" + items[2].value + "|" + items[3].label + ":" + items[3].value;
        if (force || key !== lastMetricsKey) {
          lastMetricsKey = key;
          H.setMetrics(items);
        }
      }

      function recomputeDP(snapToEnd, pulseFlips) {
        dp = solveMDP(grid, params.gamma, params.slip);
        if (snapToEnd) {
          animating = false;
          displayK = dp.infMaxK;
          animK = dp.infMaxK;
          lastAnimIntK = dp.infMaxK;
          animH = params.remH;
          animTargetH = params.remH;
          lastAnimIntH = params.remH;
        } else {
          displayK = clamp(displayK, 0, dp.infMaxK);
          animK = clamp(animK, 0, dp.infMaxK);
          lastAnimIntK = clamp(lastAnimIntK, 0, dp.infMaxK);
        }
        if (pulseFlips) {
          const sl = getCurrentSlice();
          markPolicyFlips(sl.pi, null);
        } else {
          snapVisualsToSlice();
        }
        pushMetrics(true);
      }

      function loadPreset(presetKey) {
        const parsed = parsePreset(presetKey);
        grid = parsed.grid;
        startIdx = parsed.startIdx;
        mapName = parsed.name;
        isCustomEdited = false;
        popups.length = 0;
        rings.length = 0;
        paintRipple.fill(0);
        resetAgent(true);
        recomputeDP(true, false);
      }

      function applyPaint(idx, targetCell) {
        if (idx < 0 || idx >= CELLS) return false;
        if (grid[idx] === targetCell) return false;
        const wasNonValued = grid[idx] === WALL || isTerminal(grid[idx]);
        const isNowNonValued = targetCell === WALL || isTerminal(targetCell);
        grid[idx] = targetCell;
        isCustomEdited = true;
        paintRipple[idx] = 1.0;
        if (wasNonValued !== isNowNonValued) {
          renderV[idx] = 0;
        }
        if (idx === startIdx && isNowNonValued) {
          startIdx = findNearestOpen(grid, startIdx);
        }
        if (idx === agentIdx && isNowNonValued) {
          agentIdx = findNearestOpen(grid, startIdx);
          agentVisR = Math.floor(agentIdx / COLS);
          agentVisC = agentIdx % COLS;
          agentTrail = [agentIdx];
        }
        recomputeDP(true, true);
        return true;
      }

      function spawnPopup(r, c, text, color) {
        if (popups.length > 10) popups.shift();
        popups.push({ r: r, c: c, text: text, color: color, age: 0, life: 0.90 });
      }

      function spawnRing(r, c, color) {
        if (rings.length > 6) rings.shift();
        rings.push({ r: r, c: c, color: color, age: 0, life: 0.65 });
      }

      function stepAgent(action) {
        if (agentResetTimer > 0) {
          resetAgent(false);
        }
        if (grid[agentIdx] === WALL || isTerminal(grid[agentIdx])) {
          resetAgent(false);
        }
        hasWalked = true;
        agentFacing = action;

        const u = rng();
        let realized = action;
        if (u >= 1 - params.slip) {
          realized = u < 1 - params.slip * 0.5 ? (action + 3) & 3 : (action + 1) & 3;
        }
        const slipped = realized !== action;

        const r = Math.floor(agentIdx / COLS);
        const c = agentIdx % COLS;
        let nr = r + DR[realized];
        let nc = c + DC[realized];
        let bumped = false;
        if (nr < 0 || nr >= ROWS || nc < 0 || nc >= COLS || grid[nr * COLS + nc] === WALL) {
          nr = r;
          nc = c;
          bumped = true;
          agentRecoilR = DR[realized] * 0.16;
          agentRecoilC = DC[realized] * 0.16;
        }

        const ns = nr * COLS + nc;
        const nt = grid[ns];
        const rew = stepReward(nt);
        agentReturn += Math.pow(params.gamma, agentSteps) * rew;
        agentSteps += 1;
        agentIdx = ns;

        if (!bumped) {
          agentTrail.push(ns);
          if (agentTrail.length > 26) agentTrail.shift();
        }

        if (nt === GOAL_BIG) {
          spawnPopup(nr, nc, "+10", P.green);
          spawnRing(nr, nc, P.green);
          lastEpisodeReturn = agentReturn;
          lastOutcome = "big";
          agentResetTimer = 0.72;
        } else if (nt === GOAL_SMALL) {
          spawnPopup(nr, nc, "+2", P.gold);
          spawnRing(nr, nc, P.gold);
          lastEpisodeReturn = agentReturn;
          lastOutcome = "small";
          agentResetTimer = 0.72;
        } else if (nt === CLIFF) {
          spawnPopup(nr, nc, MINUS + "10", P.red);
          spawnRing(nr, nc, P.red);
          lastEpisodeReturn = agentReturn;
          lastOutcome = "cliff";
          agentResetTimer = 0.72;
        } else {
          if (slipped) {
            spawnPopup(nr, nc, nt === MUD ? "侧滑 " + MINUS + "0.5" : "侧滑", P.gold);
          } else if (nt === MUD) {
            spawnPopup(nr, nc, MINUS + "0.5", P.gold);
          }
          if (params.horizon === "fin" && agentSteps >= params.remH) {
            spawnPopup(nr, nc, "步数耗尽", P.subtle);
            spawnRing(nr, nc, P.brand);
            lastEpisodeReturn = agentReturn;
            lastOutcome = "timeout";
            agentResetTimer = 0.78;
          }
        }
        pushMetrics(true);
      }

      function clearKeys() {
        heldDirs.length = 0;
        repeatTimer = 0;
      }

      function onWindowBlur() {
        clearKeys();
        isPainting = false;
        lastPaintedIdx = -1;
      }

      if (typeof global.addEventListener === "function") {
        global.addEventListener("blur", onWindowBlur);
      }

      /* --------------------------------------------------------------------
         Layout computation (reserves top-right metrics & bottom-left formula)
         -------------------------------------------------------------------- */
      function computeLayout(w, h) {
        const padX = clamp(Math.round(w * 0.022), 14, 28);
        const stacked = w < 780;
        if (!stacked) {
          const gap = clamp(Math.round(w * 0.024), 18, 30);
          const rightW = clamp(Math.round(w * 0.275), 244, 344);
          const leftW = Math.max(240, w - padX * 2 - gap - rightW);
          const topSafe = h < 500 ? 58 : 66;
          const bottomSafe = h < 500 ? 58 : 68;
          const availH = Math.max(180, h - topSafe - bottomSafe);

          const cellSize = Math.max(24, Math.floor(Math.min(leftW / COLS, availH / ROWS)));
          const gridW = cellSize * COLS;
          const gridH = cellSize * ROWS;
          const gridX = Math.round(padX + (leftW - gridW) * 0.5);
          const gridY = Math.round(topSafe + (availH - gridH) * 0.5);

          const rightX = w - padX - rightW;
          const rightY = topSafe;
          const rightH = Math.max(200, h - topSafe - 16);
          const divX = Math.round(rightX - gap * 0.5);

          const curveH = Math.round(rightH * 0.34);
          const legendH = clamp(Math.round(rightH * 0.22), 92, 128);
          const compassH = Math.max(110, rightH - curveH - legendH);

          layout = {
            w: w,
            h: h,
            stacked: false,
            gridX: gridX,
            gridY: gridY,
            gridW: gridW,
            gridH: gridH,
            cellSize: cellSize,
            divX: divX,
            rightX: rightX,
            rightY: rightY,
            rightW: rightW,
            rightH: rightH,
            curve: { x: rightX, y: rightY, w: rightW, h: curveH },
            compass: { x: rightX, y: rightY + curveH, w: rightW, h: compassH },
            legend: { x: rightX, y: rightY + curveH + compassH, w: rightW, h: legendH }
          };
        } else {
          const topSafe = 64;
          const bottomSafe = 60;
          const availW = Math.max(200, w - padX * 2);
          const availH = Math.max(220, h - topSafe - bottomSafe);
          const gridZoneH = Math.round(availH * 0.62);
          const stripZoneH = Math.max(100, availH - gridZoneH - 12);

          const cellSize = Math.max(18, Math.floor(Math.min(availW / COLS, gridZoneH / ROWS)));
          const gridW = cellSize * COLS;
          const gridH = cellSize * ROWS;
          const gridX = Math.round((w - gridW) * 0.5);
          const gridY = Math.round(topSafe + (gridZoneH - gridH) * 0.5);

          const stripY = gridY + gridH + 14;
          const halfW = Math.floor((availW - 16) * 0.5);
          layout = {
            w: w,
            h: h,
            stacked: true,
            gridX: gridX,
            gridY: gridY,
            gridW: gridW,
            gridH: gridH,
            cellSize: cellSize,
            divY: stripY - 7,
            rightX: padX,
            rightY: stripY,
            rightW: availW,
            rightH: stripZoneH,
            curve: { x: padX, y: stripY, w: halfW, h: stripZoneH },
            compass: { x: padX + halfW + 16, y: stripY, w: availW - halfW - 16, h: stripZoneH },
            legend: null
          };
        }
      }

      function hitTestGrid(x, y) {
        if (!layout) return -1;
        const gx = x - layout.gridX;
        const gy = y - layout.gridY;
        if (gx < 0 || gy < 0 || gx >= layout.gridW || gy >= layout.gridH) return -1;
        const c = Math.floor(gx / layout.cellSize);
        const r = Math.floor(gy / layout.cellSize);
        if (r < 0 || r >= ROWS || c < 0 || c >= COLS) return -1;
        return r * COLS + c;
      }

      /* --------------------------------------------------------------------
         Rendering: open grid, heatmap, arrows, agent & right inspection strip
         -------------------------------------------------------------------- */
      function renderGridHeader(ctx, L) {
        const y = L.stacked ? 44 : Math.max(24, L.gridY - 22);
        const x = L.gridX;
        // Leave generous room for floating top-right .rll-metrics pills.
        const metricsLeft = Math.max(x + 120, L.w - 455);
        const maxW = Math.max(0, metricsLeft - x);
        if (maxW < 80) return;

        ctx.save();
        ctx.textBaseline = "middle";
        ctx.textAlign = "left";

        const title = mapName + (isCustomEdited ? " (已编辑)" : "");
        ctx.font = "700 13px " + FONT_SANS;
        ctx.fillStyle = P.navy;
        ctx.fillText(title, x, y);
        let curX = x + measureW(ctx, title) + 10;

        const dimText = ROWS + "\u00d7" + COLS;
        ctx.font = "500 11.5px " + FONT_MONO;
        const dimW = measureW(ctx, dimText);
        if (curX + dimW <= metricsLeft) {
          ctx.fillStyle = P.subtle;
          ctx.fillText(dimText, curX, y + 0.5);
          curX += dimW + 12;
        }

        const bm = BRUSH_META[params.brush] || BRUSH_META.wall;
        const brushText = "画笔: " + bm.label;
        ctx.font = "600 11px " + FONT_SANS;
        const bw = measureW(ctx, brushText) + 18;
        if (curX + bw <= metricsLeft) {
          ctx.beginPath();
          ctx.arc(curX + 4, y + 0.5, 3.6, 0, Math.PI * 2);
          ctx.fillStyle = bm.color;
          ctx.fill();
          ctx.fillStyle = P.slate;
          ctx.fillText(brushText, curX + 12, y + 0.5);
          curX += bw + 12;
        }

        if (statusTimer > 0 && statusNote) {
          const alpha = clamp(statusTimer / 0.35, 0, 1);
          const nw = measureW(ctx, statusNote) + 16;
          if (curX + nw <= metricsLeft + 30) {
            ctx.globalAlpha = alpha;
            roundRectPath(ctx, curX, y - 10, nw, 20, 10);
            ctx.fillStyle = P.pale;
            ctx.fill();
            ctx.strokeStyle = "#BFDBFE";
            ctx.lineWidth = 1;
            ctx.stroke();
            ctx.fillStyle = P.brand;
            ctx.fillText(statusNote, curX + 8, y + 0.5);
          }
        } else {
          const modeNote =
            params.horizon === "fin"
              ? "精确有限期倒推"
              : animating
              ? "Bellman 波前传播中"
              : "精确同步值迭代";
          ctx.font = "500 11px " + FONT_SANS;
          const mw = measureW(ctx, modeNote);
          if (curX + mw <= metricsLeft) {
            ctx.fillStyle = P.subtle;
            ctx.fillText(modeNote, curX, y + 0.5);
          }
        }
        ctx.restore();
      }

      function renderCell(ctx, L, s, sl) {
        const r = Math.floor(s / COLS);
        const c = s % COLS;
        const cs = L.cellSize;
        const gap = clamp(Math.round(cs * 0.055), 2, 4);
        const x = L.gridX + c * cs + gap * 0.5;
        const y = L.gridY + r * cs + gap * 0.5;
        const sz = cs - gap;
        const rad = clamp(sz * 0.14, 4, 8);
        const cx = x + sz * 0.5;
        const cy = y + sz * 0.5;
        const cell = grid[s];

        if (cell === WALL) {
          roundRectPath(ctx, x, y, sz, sz, rad);
          const wg = ctx.createLinearGradient(x, y, x + sz, y + sz);
          wg.addColorStop(0, "#334155");
          wg.addColorStop(1, "#1E293B");
          ctx.fillStyle = wg;
          ctx.fill();

          // Architectural diagonal hatching
          ctx.save();
          roundRectPath(ctx, x + 1, y + 1, sz - 2, sz - 2, Math.max(2, rad - 1));
          ctx.clip();
          ctx.strokeStyle = "rgba(148,163,184,0.22)";
          ctx.lineWidth = 1;
          const step = Math.max(7, Math.round(sz * 0.17));
          ctx.beginPath();
          for (let d = -sz; d <= sz * 2; d += step) {
            ctx.moveTo(x + d, y + sz);
            ctx.lineTo(x + d + sz, y);
          }
          ctx.stroke();
          ctx.restore();

          roundRectPath(ctx, x, y, sz, sz, rad);
          ctx.strokeStyle = "#0F172A";
          ctx.lineWidth = 1;
          ctx.stroke();
          return;
        }

        if (cell === GOAL_BIG || cell === GOAL_SMALL) {
          const isBig = cell === GOAL_BIG;
          roundRectPath(ctx, x, y, sz, sz, rad);
          const gg = ctx.createLinearGradient(x, y, x, y + sz);
          if (isBig) {
            gg.addColorStop(0, "#16A34A");
            gg.addColorStop(1, "#15803D");
          } else {
            gg.addColorStop(0, "#D97706");
            gg.addColorStop(1, "#B45309");
          }
          ctx.fillStyle = gg;
          ctx.fill();

          roundRectPath(ctx, x + 2.5, y + 2.5, sz - 5, sz - 5, Math.max(2, rad - 2));
          ctx.strokeStyle = "rgba(255,255,255,0.34)";
          ctx.lineWidth = 1;
          ctx.stroke();

          ctx.fillStyle = "rgba(255,255,255,0.92)";
          const iconR = clamp(sz * 0.145, 4, 9);
          if (isBig) {
            drawStar(ctx, cx, cy - sz * 0.19, iconR, iconR * 0.46, 5);
          } else {
            drawDiamond(ctx, cx, cy - sz * 0.19, iconR * 0.88, iconR);
          }
          ctx.fill();

          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillStyle = "#FFFFFF";
          const valFs = clamp(Math.round(sz * 0.25), 10, 16);
          ctx.font = "700 " + valFs + "px " + FONT_MONO;
          ctx.fillText(isBig ? "+10" : "+2", cx, cy + sz * 0.12);

          if (sz >= 50) {
            ctx.font = "500 " + clamp(Math.round(sz * 0.155), 8.5, 10) + "px " + FONT_SANS;
            ctx.fillStyle = "rgba(255,255,255,0.82)";
            ctx.fillText(isBig ? "大终点" : "小终点", cx, cy + sz * 0.34);
          }
          return;
        }

        if (cell === CLIFF) {
          roundRectPath(ctx, x, y, sz, sz, rad);
          const cg = ctx.createLinearGradient(x, y, x, y + sz);
          cg.addColorStop(0, "#DC2626");
          cg.addColorStop(1, "#991B1B");
          ctx.fillStyle = cg;
          ctx.fill();

          ctx.save();
          roundRectPath(ctx, x + 1, y + 1, sz - 2, sz - 2, Math.max(2, rad - 1));
          ctx.clip();
          ctx.strokeStyle = "rgba(254,226,226,0.18)";
          ctx.lineWidth = Math.max(2.5, sz * 0.08);
          const step = Math.max(10, Math.round(sz * 0.26));
          ctx.beginPath();
          for (let d = -sz; d <= sz * 2; d += step) {
            ctx.moveTo(x + d, y + sz + 4);
            ctx.lineTo(x + d + sz, y - 4);
          }
          ctx.stroke();
          ctx.restore();

          roundRectPath(ctx, x, y, sz, sz, rad);
          ctx.strokeStyle = "#7F1D1D";
          ctx.lineWidth = 1;
          ctx.stroke();

          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillStyle = "#FFFFFF";
          const valFs = clamp(Math.round(sz * 0.24), 9.5, 15);
          ctx.font = "700 " + valFs + "px " + FONT_MONO;
          ctx.fillText(MINUS + "10", cx, cy - (sz >= 50 ? sz * 0.05 : 0));
          if (sz >= 50) {
            ctx.font = "500 " + clamp(Math.round(sz * 0.155), 8.5, 10) + "px " + FONT_SANS;
            ctx.fillStyle = "rgba(254,226,226,0.88)";
            ctx.fillText("悬崖", cx, cy + sz * 0.22);
          }
          return;
        }

        // Walkable cell: EMPTY or MUD
        const v = renderV[s];
        roundRectPath(ctx, x, y, sz, sz, rad);
        ctx.fillStyle = valueToFill(v);
        ctx.fill();

        if (cell === MUD) {
          ctx.save();
          roundRectPath(ctx, x + 1, y + 1, sz - 2, sz - 2, Math.max(2, rad - 1));
          ctx.clip();
          ctx.fillStyle = "rgba(180,83,9,0.15)";
          ctx.fillRect(x, y, sz, sz);
          ctx.fillStyle = "rgba(146,64,14,0.22)";
          const sp = Math.max(7, Math.round(sz * 0.20));
          for (let py = y + sp * 0.5; py < y + sz; py += sp) {
            const offset = Math.floor((py - y) / sp) % 2 === 0 ? 0 : sp * 0.5;
            for (let px = x + offset; px < x + sz; px += sp) {
              ctx.beginPath();
              ctx.arc(px, py, 1.35, 0, Math.PI * 2);
              ctx.fill();
            }
          }
          ctx.restore();

          roundRectPath(ctx, x + 1.5, y + 1.5, sz - 3, sz - 3, Math.max(2, rad - 1.5));
          drawDash(ctx, [3, 2.5]);
          ctx.strokeStyle = "rgba(180,83,9,0.62)";
          ctx.lineWidth = 1.15;
          ctx.stroke();
          drawDash(ctx, []);

          if (sz >= 42) {
            ctx.font = "700 " + clamp(Math.round(sz * 0.15), 8, 9.5) + "px " + FONT_SANS;
            ctx.fillStyle = "#92400E";
            ctx.textAlign = "right";
            ctx.textBaseline = "top";
            ctx.fillText("泥", x + sz - 4, y + 3);
          }
        } else {
          roundRectPath(ctx, x, y, sz, sz, rad);
          ctx.strokeStyle = "rgba(148,163,184,0.38)";
          ctx.lineWidth = 0.9;
          ctx.stroke();
        }

        // Bellman-residual wavefront halo
        if (cellHalo[s] > 0.015) {
          roundRectPath(ctx, x + 1.5, y + 1.5, sz - 3, sz - 3, Math.max(2, rad - 1));
          ctx.fillStyle = "rgba(59,130,246," + (cellHalo[s] * 0.22).toFixed(3) + ")";
          ctx.fill();
          ctx.strokeStyle = "rgba(30,64,175," + (cellHalo[s] * 0.72).toFixed(3) + ")";
          ctx.lineWidth = 2.0;
          ctx.stroke();
        }

        // Policy-flip flash highlight
        if (flipFlash[s] > 0.015) {
          roundRectPath(ctx, x + 2, y + 2, sz - 4, sz - 4, Math.max(2, rad - 1.5));
          ctx.strokeStyle = "rgba(217,119,6," + (flipFlash[s] * 0.85).toFixed(3) + ")";
          ctx.lineWidth = 2.2;
          ctx.stroke();
        }

        // Start cell corner tag
        if (s === startIdx && sz >= 36) {
          const bw = clamp(Math.round(sz * 0.24), 11, 15);
          const bh = bw;
          roundRectPath(ctx, x + 3.5, y + 3.5, bw, bh, 3.5);
          ctx.fillStyle = "rgba(30,64,175,0.14)";
          ctx.fill();
          ctx.font = "700 " + Math.max(8, Math.round(bw * 0.72)) + "px " + FONT_SANS;
          ctx.fillStyle = P.brand;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText("S", x + 3.5 + bw * 0.5, y + 3.5 + bh * 0.5 + 0.4);
        }

        // Optimal policy arrow (or symmetric multi-arrows on strict tie, dot when all 4 tie)
        const piA = sl.pi[s];
        const mask = sl.mask[s];
        const arrowCy = cy - (sz >= 38 ? sz * 0.10 : 0);
        const isAgentHere = s === agentIdx;
        const arrowAlpha = isAgentHere ? 0.24 : 0.92;
        if (piA < 0) {
          ctx.beginPath();
          ctx.arc(cx, arrowCy, clamp(sz * 0.045, 1.8, 3.0), 0, Math.PI * 2);
          ctx.fillStyle = "rgba(100,116,139," + (isAgentHere ? 0.2 : 0.52) + ")";
          ctx.fill();
        } else {
          let tieCount = 0;
          for (let a = 0; a < 4; a++) {
            if (mask & (1 << a)) tieCount += 1;
          }
          const arrowColor = flipFlash[s] > 0.25 ? P.gold : P.navy;
          if (tieCount === 1) {
            drawArrowGlyph(
              ctx,
              cx,
              arrowCy,
              arrowAngle[s],
              clamp(sz * 0.34, 10, 22),
              arrowColor,
              clamp(sz * 0.045, 1.7, 2.7),
              arrowAlpha
            );
          } else {
            const subLen = clamp(sz * 0.24, 7.5, 15);
            const off = clamp(sz * 0.11, 3.5, 7);
            for (let a = 0; a < 4; a++) {
              if (mask & (1 << a)) {
                drawArrowGlyph(
                  ctx,
                  cx + DC[a] * off,
                  arrowCy + DR[a] * off,
                  DIR_ANGLES[a],
                  subLen,
                  arrowColor,
                  clamp(sz * 0.036, 1.4, 2.2),
                  arrowAlpha * 0.9
                );
              }
            }
          }
        }

        // Value number V(s)
        if (sz >= 38) {
          const dec = sz >= 52 ? 2 : 1;
          const vFs = clamp(Math.round(sz * 0.185), 9, 12);
          ctx.font = "600 " + vFs + "px " + FONT_MONO;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillStyle = v < -2 ? "#7F1D1D" : "rgba(15,23,42,0.82)";
          ctx.fillText(fmtCell(v, dec), cx, cy + sz * 0.30);
        }

        // Paint ripple
        if (paintRipple[s] > 0.01) {
          roundRectPath(ctx, x, y, sz, sz, rad);
          ctx.strokeStyle = "rgba(30,64,175," + (paintRipple[s] * 0.7).toFixed(3) + ")";
          ctx.lineWidth = 1.5 + paintRipple[s] * 2;
          ctx.stroke();
        }
      }

      function renderGrid(ctx, L, sl) {
        const pad = 6;
        // Soft open-board elevation shadow (no heavy opaque card)
        ctx.save();
        roundRectPath(ctx, L.gridX - pad, L.gridY - pad + 2, L.gridW + pad * 2, L.gridH + pad * 2, 12);
        ctx.fillStyle = "rgba(15,23,42,0.045)";
        ctx.fill();

        roundRectPath(ctx, L.gridX - pad, L.gridY - pad, L.gridW + pad * 2, L.gridH + pad * 2, 12);
        ctx.fillStyle = "#F1F5F9";
        ctx.fill();
        ctx.strokeStyle = "#CBD5E1";
        ctx.lineWidth = 1;
        ctx.stroke();
        ctx.restore();

        for (let s = 0; s < CELLS; s++) {
          renderCell(ctx, L, s, sl);
        }

        // Subtle animated optimal-policy preview ribbon from agent
        const traced = traceGreedyPath(agentIdx, sl);
        if (traced.path.length > 1) {
          const ribbonColor =
            traced.outcome === "small"
              ? "rgba(217,119,6,0.34)"
              : traced.outcome === "big"
              ? "rgba(21,128,61,0.28)"
              : "rgba(30,64,175,0.24)";
          ctx.save();
          ctx.strokeStyle = ribbonColor;
          ctx.lineWidth = clamp(L.cellSize * 0.068, 2.4, 4.4);
          ctx.lineCap = "round";
          ctx.lineJoin = "round";
          drawDash(ctx, [6, 6]);
          if ("lineDashOffset" in ctx) ctx.lineDashOffset = -elapsed * 22;
          ctx.beginPath();
          for (let i = 0; i < traced.path.length; i++) {
            const idx = traced.path[i];
            const px = L.gridX + ((idx % COLS) + 0.5) * L.cellSize;
            const py = L.gridY + (Math.floor(idx / COLS) + 0.5) * L.cellSize;
            if (i === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          }
          ctx.stroke();
          drawDash(ctx, []);
          ctx.restore();
        }

        // Manual walk breadcrumb trail
        if (agentTrail.length > 1) {
          ctx.save();
          ctx.lineCap = "round";
          ctx.lineJoin = "round";
          for (let i = 1; i < agentTrail.length; i++) {
            const frac = i / (agentTrail.length - 1);
            const a = agentTrail[i - 1];
            const b = agentTrail[i];
            const x0 = L.gridX + ((a % COLS) + 0.5) * L.cellSize;
            const y0 = L.gridY + (Math.floor(a / COLS) + 0.5) * L.cellSize;
            const x1 = L.gridX + ((b % COLS) + 0.5) * L.cellSize;
            const y1 = L.gridY + (Math.floor(b / COLS) + 0.5) * L.cellSize;
            ctx.strokeStyle = "rgba(30,64,175," + (0.14 + frac * 0.42).toFixed(3) + ")";
            ctx.lineWidth = 2.0 + frac * 1.6;
            ctx.beginPath();
            ctx.moveTo(x0, y0);
            ctx.lineTo(x1, y1);
            ctx.stroke();
          }
          ctx.restore();
        }

        // Hover highlight & brush ghost preview
        if (hoverIdx >= 0 && hoverIdx < CELLS) {
          const hr = Math.floor(hoverIdx / COLS);
          const hc = hoverIdx % COLS;
          const gap = clamp(Math.round(L.cellSize * 0.055), 2, 4);
          const hx = L.gridX + hc * L.cellSize + gap * 0.5;
          const hy = L.gridY + hr * L.cellSize + gap * 0.5;
          const hsz = L.cellSize - gap;
          const hrad = clamp(hsz * 0.14, 4, 8);
          const bm = BRUSH_META[params.brush] || BRUSH_META.wall;

          ctx.save();
          roundRectPath(ctx, hx + 1, hy + 1, hsz - 2, hsz - 2, Math.max(2, hrad - 1));
          ctx.fillStyle = bm.fill;
          ctx.fill();
          ctx.strokeStyle = P.brand;
          ctx.lineWidth = 2.2;
          ctx.stroke();
          ctx.restore();
        }

        // Expanding rings on terminal contact
        for (let i = 0; i < rings.length; i++) {
          const rg = rings[i];
          const t = clamp(rg.age / rg.life, 0, 1);
          const ease = 1 - Math.pow(1 - t, 3);
          const rx = L.gridX + (rg.c + 0.5) * L.cellSize;
          const ry = L.gridY + (rg.r + 0.5) * L.cellSize;
          const rr = L.cellSize * (0.20 + ease * 0.52);
          ctx.save();
          ctx.globalAlpha = 1 - t;
          ctx.beginPath();
          ctx.arc(rx, ry, rr, 0, Math.PI * 2);
          ctx.strokeStyle = rg.color;
          ctx.lineWidth = 3.2 * (1 - t * 0.6);
          ctx.stroke();
          ctx.restore();
        }

        // Agent token
        const ax = L.gridX + (agentVisC + agentRecoilC + 0.5) * L.cellSize;
        const ay = L.gridY + (agentVisR + agentRecoilR + 0.5) * L.cellSize;
        const ar = clamp(L.cellSize * 0.21, 7, 15);
        const pulse = 1 + Math.sin(elapsed * 3.8) * 0.05;

        ctx.save();
        // Soft breathing aura
        ctx.beginPath();
        ctx.arc(ax, ay, ar * 1.42 * pulse, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(30,64,175,0.16)";
        ctx.fill();

        // Ground shadow
        ctx.beginPath();
        ctx.arc(ax, ay + 2, ar + 1, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(15,23,42,0.22)";
        ctx.fill();

        // Core puck
        const ag = ctx.createRadialGradient(ax - ar * 0.3, ay - ar * 0.3, ar * 0.1, ax, ay, ar);
        ag.addColorStop(0, "#3B82F6");
        ag.addColorStop(1, "#1E40AF");
        ctx.beginPath();
        ctx.arc(ax, ay, ar, 0, Math.PI * 2);
        ctx.fillStyle = ag;
        ctx.fill();
        ctx.lineWidth = 2.4;
        ctx.strokeStyle = "#FFFFFF";
        ctx.stroke();

        // Inner facing chevron
        const fa = DIR_ANGLES[agentFacing];
        ctx.translate(ax, ay);
        ctx.rotate(fa);
        ctx.strokeStyle = "rgba(255,255,255,0.95)";
        ctx.lineWidth = clamp(ar * 0.19, 1.5, 2.4);
        ctx.lineCap = "round";
        ctx.lineJoin = "round";
        ctx.beginPath();
        ctx.moveTo(-ar * 0.18, -ar * 0.32);
        ctx.lineTo(ar * 0.28, 0);
        ctx.lineTo(-ar * 0.18, ar * 0.32);
        ctx.stroke();
        ctx.restore();

        // Floating reward / slip popups
        for (let i = 0; i < popups.length; i++) {
          const pp = popups[i];
          const t = clamp(pp.age / pp.life, 0, 1);
          const ease = 1 - Math.pow(1 - t, 3);
          const px = L.gridX + (pp.c + 0.5) * L.cellSize;
          const py = L.gridY + (pp.r + 0.5) * L.cellSize - L.cellSize * (0.28 + ease * 0.52);
          ctx.save();
          ctx.globalAlpha = t < 0.7 ? 1 : 1 - (t - 0.7) / 0.3;
          ctx.font = "700 12px " + FONT_MONO;
          const tw = measureW(ctx, pp.text) + 12;
          roundRectPath(ctx, px - tw * 0.5, py - 10, tw, 20, 10);
          ctx.fillStyle = "rgba(255,255,255,0.94)";
          ctx.fill();
          ctx.strokeStyle = pp.color;
          ctx.lineWidth = 1.2;
          ctx.stroke();
          ctx.fillStyle = pp.color;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(pp.text, px, py + 0.5);
          ctx.restore();
        }
      }

      function renderCurvePanel(ctx, box, sl) {
        const x = box.x;
        const y = box.y;
        const w = box.w;
        const h = box.h;
        if (w < 120 || h < 80) return;

        ctx.save();
        ctx.textBaseline = "top";

        if (params.horizon === "inf") {
          ctx.font = "700 12px " + FONT_SANS;
          ctx.fillStyle = P.navy;
          ctx.textAlign = "left";
          ctx.fillText("Bellman 收缩曲线", x, y);

          ctx.fillStyle = P.subtle;
          ctx.textAlign = "right";
          ctx.textBaseline = "top";
          ctx.font = "500 10.5px " + FONT_MONO;
          const tail = " \u2016\u0394V\u2016\u221e";
          const tailW = measureW(ctx, tail);
          ctx.fillText(tail, x + w, y + 1.5);
          ctx.font = "500 8px " + FONT_MONO;
          const subW = measureW(ctx, "10");
          ctx.fillText("10", x + w - tailW, y + 5.5);
          ctx.font = "500 10.5px " + FONT_MONO;
          ctx.fillText("log", x + w - tailW - subW, y + 1.5);

          const padL = 32;
          const padR = 8;
          const padT = 24;
          const padB = 22;
          const px = x + padL;
          const py = y + padT;
          const pw = Math.max(40, w - padL - padR);
          const ph = Math.max(30, h - padT - padB);

          const logMin = -4.3;
          const logMax = 1.25;
          const totalK = Math.max(10, dp.infMaxK);

          function toX(k) {
            return px + ((k - 1) / Math.max(1, totalK - 1)) * pw;
          }
          function toY(val) {
            const lv = Math.log10(Math.max(val, 1e-6));
            return py + (1 - clamp((lv - logMin) / (logMax - logMin), 0, 1)) * ph;
          }

          // Horizontal log gridlines
          const ticks = [
            { e: 1, label: "10\u00b9" },
            { e: 0, label: "10\u2070" },
            { e: -2, label: "10\u207b\u00b2" },
            { e: -4, label: "10\u207b\u2074" }
          ];
          ctx.font = "500 9.5px " + FONT_MONO;
          ctx.textAlign = "right";
          ctx.textBaseline = "middle";
          for (let i = 0; i < ticks.length; i++) {
            const tk = ticks[i];
            const ty = py + (1 - (tk.e - logMin) / (logMax - logMin)) * ph;
            ctx.beginPath();
            drawDash(ctx, tk.e === -4 ? [3, 3] : [2, 3]);
            ctx.strokeStyle = tk.e === -4 ? "rgba(15,118,110,0.42)" : "rgba(148,163,184,0.28)";
            ctx.lineWidth = 1;
            ctx.moveTo(px, ty);
            ctx.lineTo(px + pw, ty);
            ctx.stroke();
            ctx.fillStyle = tk.e === -4 ? P.teal : P.subtle;
            ctx.fillText(tk.label, px - 5, ty);
          }
          drawDash(ctx, []);

          // Axes
          ctx.strokeStyle = "#CBD5E1";
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(px, py);
          ctx.lineTo(px, py + ph);
          ctx.lineTo(px + pw, py + ph);
          ctx.stroke();

          // Exact Banach reference upper bound: d1 * gamma^(k-1)
          const d1 = dp.infMaxK >= 1 ? Math.max(dp.infResiduals[1], 1e-4) : 10;
          ctx.beginPath();
          drawDash(ctx, [4, 3]);
          ctx.strokeStyle = "rgba(180,83,9,0.68)";
          ctx.lineWidth = 1.4;
          for (let i = 0; i <= 40; i++) {
            const kf = 1 + ((totalK - 1) * i) / 40;
            const ref = d1 * Math.pow(params.gamma, kf - 1);
            const rx = toX(kf);
            const ry = toY(ref);
            if (i === 0) ctx.moveTo(rx, ry);
            else ctx.lineTo(rx, ry);
          }
          ctx.stroke();
          drawDash(ctx, []);

          // Faint preview of full converged curve while stepping/animating
          if (sl.idx < dp.infMaxK && dp.infMaxK >= 2) {
            ctx.beginPath();
            ctx.strokeStyle = "rgba(30,64,175,0.14)";
            ctx.lineWidth = 1.2;
            for (let k = 1; k <= dp.infMaxK; k++) {
              const rx = toX(k);
              const ry = toY(dp.infResiduals[k]);
              if (k === 1) ctx.moveTo(rx, ry);
              else ctx.lineTo(rx, ry);
            }
            ctx.stroke();
          }

          // Active curve up to current k
          const maxPlotK = Math.min(sl.idx, dp.infMaxK);
          if (maxPlotK >= 1) {
            ctx.beginPath();
            for (let k = 1; k <= maxPlotK; k++) {
              const rx = toX(k);
              const ry = toY(dp.infResiduals[k]);
              if (k === 1) ctx.moveTo(rx, ry);
              else ctx.lineTo(rx, ry);
            }
            ctx.strokeStyle = P.brand;
            ctx.lineWidth = 2.1;
            ctx.lineJoin = "round";
            ctx.stroke();

            if (maxPlotK >= 2) {
              ctx.lineTo(toX(maxPlotK), py + ph);
              ctx.lineTo(toX(1), py + ph);
              ctx.closePath();
              ctx.fillStyle = "rgba(30,64,175,0.07)";
              ctx.fill();
            }

            const ex = toX(maxPlotK);
            const ey = toY(dp.infResiduals[maxPlotK]);
            ctx.beginPath();
            ctx.arc(ex, ey, 4.0, 0, Math.PI * 2);
            ctx.fillStyle = P.brand;
            ctx.fill();
            ctx.lineWidth = 1.6;
            ctx.strokeStyle = "#FFFFFF";
            ctx.stroke();
          }

          // Inline micro-legend inside top-right of plot
          ctx.textBaseline = "top";
          ctx.textAlign = "right";
          ctx.fillStyle = P.gold;
          ctx.font = "500 9.5px " + FONT_SANS;
          const boundLabel = " 上界";
          const boundW = measureW(ctx, boundLabel);
          ctx.fillText(boundLabel, px + pw - 2, py + 1.5);
          ctx.font = "600 7.5px " + FONT_MONO;
          const supW = measureW(ctx, "k");
          ctx.fillText("k", px + pw - 2 - boundW, py);
          ctx.font = "500 9.5px " + FONT_MONO;
          const gamLabel = "\u03b3";
          const gamW = measureW(ctx, gamLabel);
          ctx.fillText(gamLabel, px + pw - 2 - boundW - supW, py + 1.5);
          const lineRight = px + pw - 6 - boundW - supW - gamW;
          ctx.beginPath();
          drawDash(ctx, [3.5, 2.5]);
          ctx.strokeStyle = "rgba(180,83,9,0.78)";
          ctx.lineWidth = 1.4;
          ctx.moveTo(lineRight - 14, py + 6.5);
          ctx.lineTo(lineRight, py + 6.5);
          ctx.stroke();
          drawDash(ctx, []);

          // X-axis ticks
          ctx.font = "500 9.5px " + FONT_MONO;
          ctx.fillStyle = P.subtle;
          ctx.textBaseline = "top";
          ctx.textAlign = "left";
          ctx.fillText("1", px, py + ph + 4);
          ctx.textAlign = "center";
          ctx.fillText("轮次 k", px + pw * 0.5, py + ph + 4);
          ctx.textAlign = "right";
          ctx.fillText(String(totalK), px + pw, py + ph + 4);
        } else {
          // Finite-horizon mode: V*(s; h) vs h for inspected cell (fallback to startIdx)
          const rawIdx = hoverIdx >= 0 ? hoverIdx : agentIdx;
          const targetIdx =
            grid[rawIdx] !== WALL && !isTerminal(grid[rawIdx]) ? rawIdx : startIdx;
          const tr = Math.floor(targetIdx / COLS);
          const tc = targetIdx % COLS;

          ctx.font = "700 12px " + FONT_SANS;
          ctx.fillStyle = P.navy;
          ctx.textAlign = "left";
          ctx.fillText("有限期价值曲线", x, y);

          ctx.font = "500 10.5px " + FONT_MONO;
          ctx.fillStyle = P.subtle;
          ctx.textAlign = "right";
          ctx.fillText("V*(s; h) (" + tr + "," + tc + ")", x + w, y + 1.5);

          const padL = 32;
          const padR = 8;
          const padT = 24;
          const padB = 22;
          const px = x + padL;
          const py = y + padT;
          const pw = Math.max(40, w - padL - padR);
          const ph = Math.max(30, h - padT - padB);

          let vMin = 0;
          let vMax = 1;
          for (let hi = 0; hi <= MAX_FIN_H; hi++) {
            const v = dp.finV[hi][targetIdx];
            if (v < vMin) vMin = v;
            if (v > vMax) vMax = v;
          }
          const span = Math.max(1.2, vMax - vMin);
          const yLo = vMin - span * 0.12;
          const yHi = vMax + span * 0.16;

          function toX(hi) {
            return px + (hi / MAX_FIN_H) * pw;
          }
          function toY(v) {
            return py + (1 - clamp((v - yLo) / (yHi - yLo), 0, 1)) * ph;
          }

          // Zero baseline & top/bottom ticks
          ctx.font = "500 9.5px " + FONT_MONO;
          ctx.textAlign = "right";
          ctx.textBaseline = "middle";
          const yTicks = [yHi, 0, yLo];
          for (let i = 0; i < yTicks.length; i++) {
            const val = yTicks[i];
            if (i === 1 && (Math.abs(yHi) < 0.25 || Math.abs(yLo) < 0.25)) continue;
            const ty = toY(val);
            ctx.beginPath();
            drawDash(ctx, i === 1 ? [3, 3] : [2, 3]);
            ctx.strokeStyle = i === 1 ? "rgba(100,116,139,0.40)" : "rgba(148,163,184,0.25)";
            ctx.lineWidth = 1;
            ctx.moveTo(px, ty);
            ctx.lineTo(px + pw, ty);
            ctx.stroke();
            ctx.fillStyle = P.subtle;
            ctx.fillText(fmtCell(val, 1), px - 5, ty);
          }
          drawDash(ctx, []);

          // Axes
          ctx.strokeStyle = "#CBD5E1";
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(px, py);
          ctx.lineTo(px, py + ph);
          ctx.lineTo(px + pw, py + ph);
          ctx.stroke();

          // Curve
          ctx.beginPath();
          for (let hi = 0; hi <= MAX_FIN_H; hi++) {
            const rx = toX(hi);
            const ry = toY(dp.finV[hi][targetIdx]);
            if (hi === 0) ctx.moveTo(rx, ry);
            else ctx.lineTo(rx, ry);
          }
          ctx.strokeStyle = P.teal;
          ctx.lineWidth = 2.1;
          ctx.lineJoin = "round";
          ctx.stroke();

          ctx.lineTo(toX(MAX_FIN_H), toY(0));
          ctx.lineTo(toX(0), toY(0));
          ctx.closePath();
          ctx.fillStyle = "rgba(15,118,110,0.08)";
          ctx.fill();

          // Current H vertical cursor
          const curH = sl.idx;
          const cxH = toX(curH);
          const cyH = toY(dp.finV[curH][targetIdx]);
          ctx.beginPath();
          drawDash(ctx, [3, 3]);
          ctx.strokeStyle = "rgba(30,64,175,0.65)";
          ctx.lineWidth = 1.3;
          ctx.moveTo(cxH, py);
          ctx.lineTo(cxH, py + ph);
          ctx.stroke();
          drawDash(ctx, []);

          ctx.beginPath();
          ctx.arc(cxH, cyH, 4.4, 0, Math.PI * 2);
          ctx.fillStyle = P.brand;
          ctx.fill();
          ctx.lineWidth = 1.8;
          ctx.strokeStyle = "#FFFFFF";
          ctx.stroke();

          // X-axis labels
          ctx.font = "500 9.5px " + FONT_MONO;
          ctx.fillStyle = P.subtle;
          ctx.textBaseline = "top";
          ctx.textAlign = "left";
          ctx.fillText("0", px, py + ph + 4);
          ctx.textAlign = "center";
          ctx.fillText("剩余步数 h", px + pw * 0.5, py + ph + 4);
          ctx.textAlign = "right";
          ctx.fillText(String(MAX_FIN_H), px + pw, py + ph + 4);
        }
        ctx.restore();
      }

      function renderCompassPanel(ctx, box, sl) {
        const x = box.x;
        const y = box.y + (layout.stacked ? 0 : 12);
        const w = box.w;
        const h = box.h - (layout.stacked ? 0 : 12);
        if (w < 120 || h < 90) return;

        const isHovered = hoverIdx >= 0 && hoverIdx < CELLS;
        const idx = isHovered ? hoverIdx : agentIdx;
        const r = Math.floor(idx / COLS);
        const c = idx % COLS;
        const cell = grid[idx];

        ctx.save();
        ctx.textBaseline = "top";
        ctx.font = "700 12px " + FONT_SANS;
        ctx.fillStyle = P.navy;
        ctx.textAlign = "left";
        ctx.fillText("状态-动作价值 Q(s,a)", x, y);

        ctx.font = "500 10.5px " + FONT_SANS;
        ctx.fillStyle = isHovered ? P.brand : P.subtle;
        ctx.textAlign = "right";
        const tag =
          (isHovered ? "悬停" : "当前") +
          " (" +
          r +
          "," +
          c +
          ")" +
          (idx === startIdx ? " 起点" : cell === MUD ? " 泥地" : "");
        ctx.fillText(tag, x + w, y + 1.5);

        const bodyTop = y + 20;
        const bodyH = Math.max(60, h - 38);
        const cx = x + w * 0.5;
        const cy = bodyTop + bodyH * 0.5;

        if (cell === WALL || isTerminal(cell)) {
          const msg =
            cell === WALL
              ? "墙体 · 不可通行"
              : cell === GOAL_BIG
              ? "大终点 · 奖励 +10"
              : cell === GOAL_SMALL
              ? "小终点 · 奖励 +2"
              : "悬崖 · 奖励 " + MINUS + "10";
          const col =
            cell === WALL ? P.slate : cell === GOAL_BIG ? P.green : cell === GOAL_SMALL ? P.gold : P.red;
          ctx.beginPath();
          ctx.arc(cx, cy, clamp(Math.min(w, bodyH) * 0.22, 16, 26), 0, Math.PI * 2);
          ctx.fillStyle = "rgba(148,163,184,0.12)";
          ctx.fill();
          ctx.strokeStyle = col;
          ctx.lineWidth = 1.6;
          ctx.stroke();

          ctx.font = "700 11.5px " + FONT_SANS;
          ctx.fillStyle = col;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(msg, cx, cy);
          ctx.restore();
          return;
        }

        const qBuf = new Float64Array(4);
        if (sl.idx >= 1) {
          computeQ(grid, sl.prevV, idx, params.gamma, params.slip, qBuf);
        }
        let maxQ = -Infinity;
        let minQ = Infinity;
        for (let a = 0; a < 4; a++) {
          if (qBuf[a] > maxQ) maxQ = qBuf[a];
          if (qBuf[a] < minQ) minQ = qBuf[a];
        }
        const spread = Math.max(0.20, maxQ - minQ);
        const allTied = sl.idx === 0 || maxQ - minQ <= TIE_EPS;

        const maxR = clamp(Math.min(w * 0.24, (w - 118) * 0.5, bodyH * 0.31), 22, 50);
        const minR = maxR * 0.42;
        const hubR = clamp(maxR * 0.46, 13, 22);

        // Subtle circular reference ring
        ctx.beginPath();
        ctx.arc(cx, cy, maxR, 0, Math.PI * 2);
        ctx.strokeStyle = "rgba(148,163,184,0.22)";
        ctx.lineWidth = 1;
        drawDash(ctx, [2.5, 3]);
        ctx.stroke();
        drawDash(ctx, []);

        // 4 diamond petals
        const mask = sl.mask[idx];
        const optArrows = [];
        for (let a = 0; a < 4; a++) {
          const isOpt = !allTied && Boolean(mask & (1 << a));
          if (isOpt) optArrows.push(DIR_ARROWS[a]);
          const norm = allTied ? 0.52 : clamp((qBuf[a] - minQ) / spread, 0, 1);
          const tipR = lerp(minR, maxR, 0.22 + norm * 0.78);
          const halfW = clamp(maxR * (isOpt ? 0.30 : 0.22), 5.5, 13);
          const ang = DIR_ANGLES[a];

          ctx.save();
          ctx.translate(cx, cy);
          ctx.rotate(ang);
          ctx.beginPath();
          ctx.moveTo(hubR * 0.65, 0);
          ctx.lineTo(hubR + (tipR - hubR) * 0.35, -halfW);
          ctx.lineTo(tipR, 0);
          ctx.lineTo(hubR + (tipR - hubR) * 0.35, halfW);
          ctx.closePath();

          if (isOpt) {
            ctx.fillStyle = params.horizon === "fin" ? P.teal : P.brand;
            ctx.strokeStyle = params.horizon === "fin" ? "#115E59" : "#1E3A8A";
            ctx.lineWidth = 1.4;
          } else if (qBuf[a] < -0.8) {
            ctx.fillStyle = "rgba(248,113,113,0.42)";
            ctx.strokeStyle = "rgba(185,28,28,0.45)";
            ctx.lineWidth = 1;
          } else {
            ctx.fillStyle = "rgba(203,213,225,0.68)";
            ctx.strokeStyle = "rgba(100,116,139,0.45)";
            ctx.lineWidth = 1;
          }
          ctx.fill();
          ctx.stroke();
          ctx.restore();

          // Exact Q(s,a) numeric label around each petal
          const lx = cx + DC[a] * (maxR + (a === 1 || a === 3 ? 10 : 12));
          const ly = cy + DR[a] * (maxR + (a === 0 || a === 2 ? 12 : 10));
          const txt = DIR_ARROWS[a] + " " + fmtSigned(qBuf[a], 2);
          ctx.font = (isOpt ? "700 " : "500 ") + "10.5px " + FONT_MONO;
          ctx.fillStyle = isOpt
            ? params.horizon === "fin"
              ? P.teal
              : P.brand
            : qBuf[a] < -0.8
            ? P.red
            : P.muted;
          ctx.textAlign = a === 1 ? "left" : a === 3 ? "right" : "center";
          ctx.textBaseline = a === 0 ? "bottom" : a === 2 ? "top" : "middle";
          ctx.fillText(txt, lx, ly);
        }

        // Center hub showing V(s)
        ctx.beginPath();
        ctx.arc(cx, cy, hubR, 0, Math.PI * 2);
        ctx.fillStyle = "#FFFFFF";
        ctx.fill();
        ctx.strokeStyle = P.navy;
        ctx.lineWidth = 1.6;
        ctx.stroke();

        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.font = "700 " + clamp(Math.round(hubR * 0.62), 9, 11.5) + "px " + FONT_MONO;
        ctx.fillStyle = P.navy;
        ctx.fillText(fmtCell(sl.V[idx], 2), cx, cy - 1);

        // Micro-footer summarizing optimal action & transition probabilities
        const footY = y + h - 4;
        ctx.font = "500 10px " + FONT_SANS;
        ctx.fillStyle = P.subtle;
        ctx.textAlign = "center";
        ctx.textBaseline = "bottom";
        const slipHalf = Math.round(params.slip * 50);
        const mainPct = 100 - Math.round(params.slip * 100);
        const optTxt = allTied ? "最优: 并列" : "最优: " + optArrows.join(" / ");
        const dynTxt =
          params.slip > 0
            ? "主向 " + mainPct + "% · 侧滑 " + slipHalf + "% / " + slipHalf + "%"
            : "确定性转移";
        ctx.fillText(optTxt + "  (" + dynTxt + ")", cx, footY);
        ctx.restore();
      }

      function renderLegendPanel(ctx, box) {
        if (!box || box.w < 120 || box.h < 64) return;
        const x = box.x;
        const y = box.y + 12;
        const w = box.w;

        ctx.save();
        // Compact 2-column swatch grid (no outer box)
        const entries = [
          { kind: "big", label: "大终点 +10" },
          { kind: "small", label: "小终点 +2" },
          { kind: "cliff", label: "悬崖 " + MINUS + "10" },
          { kind: "mud", label: "泥地 " + MINUS + "0.5" },
          { kind: "wall", label: "墙体" },
          { kind: "agent", label: "智能体 / 轨迹" }
        ];
        const colW = w * 0.5;
        const rowH = 20;
        const sw = 12;
        ctx.font = "500 10.5px " + FONT_SANS;
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";

        for (let i = 0; i < entries.length; i++) {
          const col = i % 2;
          const row = Math.floor(i / 2);
          const ex = x + col * colW;
          const ey = y + row * rowH;
          const item = entries[i];

          if (item.kind === "agent") {
            ctx.beginPath();
            ctx.arc(ex + sw * 0.5, ey + sw * 0.5, sw * 0.44, 0, Math.PI * 2);
            ctx.fillStyle = P.brand;
            ctx.fill();
            ctx.strokeStyle = "#FFFFFF";
            ctx.lineWidth = 1.4;
            ctx.stroke();
          } else {
            roundRectPath(ctx, ex, ey, sw, sw, 3);
            if (item.kind === "big") ctx.fillStyle = P.green;
            else if (item.kind === "small") ctx.fillStyle = P.goldLight;
            else if (item.kind === "cliff") ctx.fillStyle = P.red;
            else if (item.kind === "mud") ctx.fillStyle = "rgba(180,83,9,0.22)";
            else ctx.fillStyle = "#1E293B";
            ctx.fill();
            if (item.kind === "mud") {
              drawDash(ctx, [2, 1.5]);
              ctx.strokeStyle = P.gold;
              ctx.lineWidth = 1;
              ctx.stroke();
              drawDash(ctx, []);
            }
          }
          ctx.fillStyle = P.slate;
          ctx.fillText(item.label, ex + sw + 7, ey + sw * 0.5 + 0.5);
        }

        // Compact value heatmap color bar
        const barY = y + rowH * 3 + 8;
        if (barY + 20 <= box.y + box.h + 4) {
          const barH = 7;
          const grad = ctx.createLinearGradient(x, 0, x + w, 0);
          grad.addColorStop(0.0, valueToFill(-10));
          grad.addColorStop(0.30, valueToFill(-2.5));
          grad.addColorStop(0.50, "#FFFFFF");
          grad.addColorStop(0.70, valueToFill(2.5));
          grad.addColorStop(1.0, valueToFill(10));
          roundRectPath(ctx, x, barY, w, barH, 3.5);
          ctx.fillStyle = grad;
          ctx.fill();
          ctx.strokeStyle = "#CBD5E1";
          ctx.lineWidth = 0.8;
          ctx.stroke();

          ctx.font = "500 9.5px " + FONT_MONO;
          ctx.fillStyle = P.subtle;
          ctx.textBaseline = "top";
          ctx.textAlign = "left";
          ctx.fillText(MINUS + "10", x, barY + barH + 3);
          ctx.textAlign = "center";
          ctx.fillText("价值色标 V(s)", x + w * 0.5, barY + barH + 3);
          ctx.textAlign = "right";
          ctx.fillText("+10", x + w, barY + barH + 3);
        }
        ctx.restore();
      }

      /* --------------------------------------------------------------------
         Initialize frame 1 immediately
         -------------------------------------------------------------------- */
      snapVisualsToSlice();
      computeLayout(viewW, viewH);
      syncFormulaAndHint();
      pushMetrics(true);

      /* --------------------------------------------------------------------
         Controller lifecycle
         -------------------------------------------------------------------- */
      const controller = {
        resize: function resize(w, h) {
          if (typeof w === "number" && w > 0) viewW = w;
          if (typeof h === "number" && h > 0) viewH = h;
          computeLayout(viewW, viewH);
        },

        update: function update(dt) {
          if (destroyed) return;
          const safeDt = clamp(Number(dt) || 0, 0, 0.05);
          elapsed += safeDt;

          if (statusTimer > 0) {
            statusTimer = Math.max(0, statusTimer - safeDt);
          }

          // Wavefront playback animation
          if (animating) {
            if (params.horizon === "inf") {
              const speed = animK < 8 ? 3.2 : animK < 20 ? 6.0 : animK < 45 ? 10.5 : 16.5;
              animK = Math.min(dp.infMaxK, animK + speed * safeDt);
              const intK = Math.floor(animK + 1e-6);
              if (intK > lastAnimIntK) {
                for (let k = lastAnimIntK + 1; k <= intK; k++) {
                  markPolicyFlips(dp.infPi[k], dp.infCellDelta[k]);
                }
                lastAnimIntK = intK;
              }
              const k0 = intK;
              const k1 = Math.min(dp.infMaxK, k0 + 1);
              const frac = clamp(animK - k0, 0, 1);
              const v0 = dp.infV[k0];
              const v1 = dp.infV[k1];
              for (let s = 0; s < CELLS; s++) {
                renderV[s] = lerp(v0[s], v1[s], frac);
              }
              displayK = intK;
              if (animK >= dp.infMaxK - 1e-6) {
                animating = false;
                animK = dp.infMaxK;
                displayK = dp.infMaxK;
              }
              pushMetrics(false);
            } else {
              const speed = animTargetH <= 6 ? 2.4 : 3.6;
              animH = Math.min(animTargetH, animH + speed * safeDt);
              const intH = Math.floor(animH + 1e-6);
              if (intH > lastAnimIntH) {
                for (let hi = lastAnimIntH + 1; hi <= intH; hi++) {
                  markPolicyFlips(dp.finPi[hi], dp.finCellDelta[hi]);
                }
                lastAnimIntH = intH;
              }
              const h0 = intH;
              const h1 = Math.min(MAX_FIN_H, h0 + 1);
              const frac = clamp(animH - h0, 0, 1);
              const v0 = dp.finV[h0];
              const v1 = dp.finV[h1];
              for (let s = 0; s < CELLS; s++) {
                renderV[s] = lerp(v0[s], v1[s], frac);
              }
              if (animH >= animTargetH - 1e-6) {
                animating = false;
                animH = animTargetH;
              }
              pushMetrics(false);
            }
          } else {
            // Smooth scalar interpolation when stepping, painting, or dragging sliders
            const sl = getCurrentSlice();
            const blend = 1 - Math.exp(-18 * safeDt);
            for (let s = 0; s < CELLS; s++) {
              renderV[s] = lerp(renderV[s], sl.V[s], blend);
            }
          }

          // Smooth arrow rotation & halo/flash decay
          const slNow = getCurrentSlice();
          const rotBlend = 1 - Math.exp(-16 * safeDt);
          for (let s = 0; s < CELLS; s++) {
            const a = slNow.pi[s];
            if (a >= 0) {
              arrowAngle[s] = lerpAngle(arrowAngle[s], DIR_ANGLES[a], rotBlend);
            }
            if (cellHalo[s] > 0) cellHalo[s] = Math.max(0, cellHalo[s] - safeDt * 1.85);
            if (flipFlash[s] > 0) flipFlash[s] = Math.max(0, flipFlash[s] - safeDt * 2.1);
            if (paintRipple[s] > 0) paintRipple[s] = Math.max(0, paintRipple[s] - safeDt * 3.4);
          }

          // Held-key continuous walking
          if (heldDirs.length > 0 && agentResetTimer <= 0) {
            repeatTimer -= safeDt;
            if (repeatTimer <= 0) {
              stepAgent(heldDirs[heldDirs.length - 1]);
              repeatTimer = 0.135;
            }
          }

          // Post-terminal automatic reset
          if (agentResetTimer > 0) {
            agentResetTimer -= safeDt;
            if (agentResetTimer <= 0) {
              resetAgent(false);
              pushMetrics(true);
            }
          }

          // Smooth agent glide & bump recoil decay
          const targetR = Math.floor(agentIdx / COLS);
          const targetC = agentIdx % COLS;
          const moveBlend = 1 - Math.exp(-22 * safeDt);
          agentVisR = lerp(agentVisR, targetR, moveBlend);
          agentVisC = lerp(agentVisC, targetC, moveBlend);
          const recDecay = Math.exp(-20 * safeDt);
          agentRecoilR *= recDecay;
          agentRecoilC *= recDecay;

          // Update popups & rings
          for (let i = popups.length - 1; i >= 0; i--) {
            popups[i].age += safeDt;
            if (popups[i].age >= popups[i].life) popups.splice(i, 1);
          }
          for (let i = rings.length - 1; i >= 0; i--) {
            rings[i].age += safeDt;
            if (rings[i].age >= rings[i].life) rings.splice(i, 1);
          }
        },

        render: function render(ctx, w, h) {
          if (destroyed || !ctx) return;
          const rw = typeof w === "number" && w > 0 ? w : viewW;
          const rh = typeof h === "number" && h > 0 ? h : viewH;
          if (!layout || layout.w !== rw || layout.h !== rh) {
            computeLayout(rw, rh);
          }
          const L = layout;
          const sl = getCurrentSlice();

          // Open pure academic stage surface
          ctx.fillStyle = "#F8FAFC";
          ctx.fillRect(0, 0, rw, rh);

          renderGridHeader(ctx, L);
          renderGrid(ctx, L, sl);

          // Single slim architectural hairline separating main board and inspection strip
          ctx.save();
          ctx.strokeStyle = P.rule;
          ctx.lineWidth = 1;
          ctx.beginPath();
          if (!L.stacked) {
            ctx.moveTo(L.divX + 0.5, L.rightY);
            ctx.lineTo(L.divX + 0.5, L.h - 18);
          } else {
            ctx.moveTo(L.rightX, L.divY + 0.5);
            ctx.lineTo(L.rightX + L.rightW, L.divY + 0.5);
          }
          ctx.stroke();

          if (!L.stacked) {
            const sep1 = L.curve.y + L.curve.h + 0.5;
            const sep2 = L.compass.y + L.compass.h + 0.5;
            ctx.beginPath();
            ctx.moveTo(L.rightX, sep1);
            ctx.lineTo(L.rightX + L.rightW, sep1);
            ctx.moveTo(L.rightX, sep2);
            ctx.lineTo(L.rightX + L.rightW, sep2);
            ctx.stroke();
          }
          ctx.restore();

          renderCurvePanel(ctx, L.curve, sl);
          renderCompassPanel(ctx, L.compass, sl);
          if (L.legend) {
            renderLegendPanel(ctx, L.legend);
          }
        },

        onParam: function onParam(id, val) {
          if (id && typeof id === "object") {
            const keys = Object.keys(id);
            for (let i = 0; i < keys.length; i++) {
              controller.onParam(keys[i], id[keys[i]]);
            }
            return;
          }
          if (id === "brush") {
            if (BRUSH_META[val]) params.brush = val;
          } else if (id === "horizon") {
            const next = val === "fin" ? "fin" : "inf";
            if (next !== params.horizon) {
              params.horizon = next;
              animating = false;
              animK = dp.infMaxK;
              displayK = dp.infMaxK;
              animH = params.remH;
              animTargetH = params.remH;
              const sl = getCurrentSlice();
              markPolicyFlips(sl.pi, null);
              syncFormulaAndHint();
              pushMetrics(true);
            }
          } else if (id === "remH") {
            const nextH = clamp(Math.round(Number(val) || 1), 1, MAX_FIN_H);
            if (nextH !== params.remH) {
              params.remH = nextH;
              if (params.horizon === "fin") {
                animating = false;
                animH = nextH;
                animTargetH = nextH;
                markPolicyFlips(dp.finPi[nextH], dp.finCellDelta[nextH]);
                pushMetrics(true);
              } else {
                showNote("切换至有限期倒推可查看 H 步策略", 2.2);
              }
            }
          } else if (id === "gamma") {
            const nextG = clamp(Number(val), 0.50, 0.99);
            if (Number.isFinite(nextG) && Math.abs(nextG - params.gamma) > 1e-6) {
              params.gamma = nextG;
              recomputeDP(true, true);
            }
          } else if (id === "slip") {
            const nextS = clamp(Number(val), 0.00, 0.40);
            if (Number.isFinite(nextS) && Math.abs(nextS - params.slip) > 1e-6) {
              params.slip = nextS;
              recomputeDP(true, true);
            }
          } else if (id === "preset") {
            if (PRESETS[val]) {
              params.preset = val;
              loadPreset(val);
            }
          }
        },

        onAction: function onAction(id) {
          if (id === "runVI") {
            if (params.horizon === "inf") {
              animating = true;
              animK = 0;
              displayK = 0;
              lastAnimIntK = 0;
              renderV.fill(0);
              cellHalo.fill(0);
              flipFlash.fill(0);
              prevPolicy.fill(-1);
              pushMetrics(true);
            } else {
              animating = true;
              animH = 0;
              lastAnimIntH = 0;
              animTargetH = params.remH;
              renderV.fill(0);
              cellHalo.fill(0);
              flipFlash.fill(0);
              prevPolicy.fill(-1);
              pushMetrics(true);
            }
          } else if (id === "stepVI") {
            if (params.horizon === "inf") {
              const cur = animating ? Math.floor(animK + 1e-6) : displayK;
              animating = false;
              if (cur < dp.infMaxK) {
                const next = cur + 1;
                displayK = next;
                animK = next;
                lastAnimIntK = next;
                markPolicyFlips(dp.infPi[next], dp.infCellDelta[next]);
                pushMetrics(true);
              } else {
                showNote("已收敛，可点击重置后逐步观察", 2.0);
              }
            } else {
              const curH = animating ? Math.floor(animH + 1e-6) : params.remH;
              animating = false;
              if (curH < MAX_FIN_H) {
                const nextH = curH + 1;
                params.remH = nextH;
                animH = nextH;
                animTargetH = nextH;
                lastAnimIntH = nextH;
                if (store && typeof store.set === "function") {
                  store.set("remH", nextH, true);
                }
                markPolicyFlips(dp.finPi[nextH], dp.finCellDelta[nextH]);
                pushMetrics(true);
              } else {
                showNote("已达最大步数 H = 16", 2.0);
              }
            }
          }
        },

        onPointer: function onPointer(type, x, y, ev) {
          if (destroyed) return;
          if (type === "leave") {
            hoverIdx = -1;
            if (!isPainting) setCursor("");
            return;
          }
          if (type === "up") {
            isPainting = false;
            lastPaintedIdx = -1;
            hoverIdx = hitTestGrid(x, y);
            setCursor(hoverIdx >= 0 ? "crosshair" : "");
            return;
          }
          const idx = hitTestGrid(x, y);
          hoverIdx = idx;
          if (type === "move") {
            if (isPainting && idx >= 0 && idx !== lastPaintedIdx) {
              lastPaintedIdx = idx;
              applyPaint(idx, activePaintCell);
            }
            setCursor(idx >= 0 ? "crosshair" : "");
          } else if (type === "down") {
            if (ev && ev.pointerType === "mouse" && ev.button !== 0) return;
            if (idx >= 0) {
              if (params.brush === "goal") {
                activePaintCell = grid[idx] === GOAL_BIG ? GOAL_SMALL : GOAL_BIG;
              } else {
                activePaintCell = (BRUSH_META[params.brush] || BRUSH_META.wall).cell;
              }
              isPainting = true;
              lastPaintedIdx = idx;
              applyPaint(idx, activePaintCell);
              setCursor("crosshair");
            }
          }
        },

        onKey: function onKey(type, key, ev) {
          if (destroyed) return;
          const cmd = mapKeyToCommand(key, ev && ev.code);
          if (cmd === null) return;
          if (type === "up") {
            if (typeof cmd === "number") {
              const pos = heldDirs.indexOf(cmd);
              if (pos !== -1) heldDirs.splice(pos, 1);
            }
            return;
          }
          if (type === "down") {
            if (ev && ev.repeat) return;
            if (cmd === "reset") {
              resetAgent(false);
              showNote("智能体已复位至起点", 1.4);
              pushMetrics(true);
              return;
            }
            if (heldDirs.indexOf(cmd) === -1) {
              heldDirs.push(cmd);
            }
            stepAgent(cmd);
            repeatTimer = 0.21;
          }
        },

        getState: function getState() {
          const sl = getCurrentSlice();
          return {
            rows: ROWS,
            cols: COLS,
            preset: params.preset,
            horizon: params.horizon,
            remH: params.remH,
            gamma: params.gamma,
            slip: params.slip,
            brush: params.brush,
            animating: animating,
            k: sl.idx,
            infMaxK: dp.infMaxK,
            converged: dp.converged,
            maxDelta: sl.maxDelta,
            startIdx: startIdx,
            agentIdx: agentIdx,
            agentReturn: agentReturn,
            agentSteps: agentSteps,
            hoverIdx: hoverIdx,
            grid: Array.from(grid),
            V: Array.from(sl.V),
            pi: Array.from(sl.pi),
            infResiduals: dp.infResiduals.slice()
          };
        },

        destroy: function destroy() {
          if (destroyed) return;
          destroyed = true;
          clearKeys();
          isPainting = false;
          setCursor("");
          if (typeof global.removeEventListener === "function") {
            global.removeEventListener("blur", onWindowBlur);
          }
        }
      };

      return controller;
    }
  };

  if (global.RLLab && typeof global.RLLab.register === "function") {
    global.RLLab.register(LAB_SPEC);
  } else {
    global.__RLLabPending = global.__RLLabPending || [];
    global.__RLLabPending.push(LAB_SPEC);
  }
})(typeof window !== "undefined" ? window : globalThis);
