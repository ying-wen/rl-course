/* ==========================================================================
   第 8 章 · 可对弈 MCTS 井字棋与实时 UCT 搜索树 (v3.0 旗舰交互实验)
   真实 3×3 井字棋 + 真实蒙特卡洛树搜索（选择 / 扩展 / 模拟 / 回传）
   对齐 Slides v2.1 Academic Blue 纯白极简视觉语言与 RLLab v3.0 契约
   ========================================================================== */
(function (global) {
  "use strict";

  if (!global.RLLab || typeof global.RLLab.register !== "function") return;

  /* -------------------- 常量与基础调色板 -------------------- */
  const EMPTY = 0;
  const HUMAN = 1; // X（人类，学术蓝）
  const AI = 2;    // O（算法，深蓝绿）

  const CELL_NAMES = ["A1", "B1", "C1", "A2", "B2", "C2", "A3", "B3", "C3"];
  const COLS = ["A", "B", "C"];
  const ROWS = ["1", "2", "3"];
  const LINES = [
    [0, 1, 2], [3, 4, 5], [6, 7, 8],
    [0, 3, 6], [1, 4, 7], [2, 5, 8],
    [0, 4, 8], [2, 4, 6]
  ];

  // 确定性初始开局种子：纯均匀 rollout 下 c=1.4 时 B2 领先，c=0.0 时明显出现分支停滞
  const OPENING_SEED = 2;
  const OPENING_PREVIEW_SIMS = 60;

  const FONT_SANS = '-apple-system, BlinkMacSystemFont, "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", "Noto Sans CJK SC", "Segoe UI", sans-serif';
  const FONT_MONO = '"SF Mono", ui-monospace, "JetBrains Mono", Menlo, Consolas, monospace';

  const DEFAULT_PALETTE = {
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
    rule: "#E5E7EB",
    white: "#FFFFFF"
  };

  /* -------------------- 数学与工具函数 -------------------- */
  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function lerp(a, b, t) {
    return a + (b - a) * t;
  }

  function easeOutCubic(t) {
    const x = clamp(t, 0, 1);
    return 1 - Math.pow(1 - x, 3);
  }

  function easeInOutQuad(t) {
    const x = clamp(t, 0, 1);
    return x < 0.5 ? 2 * x * x : 1 - Math.pow(-2 * x + 2, 2) / 2;
  }

  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) >>> 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function otherPlayer(p) {
    return p === HUMAN ? AI : HUMAN;
  }

  function playerChar(p) {
    return p === HUMAN ? "X" : "O";
  }

  function checkTerminal(board) {
    for (let i = 0; i < LINES.length; i++) {
      const a = LINES[i][0], b = LINES[i][1], c = LINES[i][2];
      const v = board[a];
      if (v !== EMPTY && v === board[b] && v === board[c]) {
        return { winner: v, line: LINES[i] };
      }
    }
    for (let i = 0; i < 9; i++) {
      if (board[i] === EMPTY) return null;
    }
    return { winner: EMPTY, line: null };
  }

  function legalMoves(board) {
    const out = [];
    for (let i = 0; i < 9; i++) {
      if (board[i] === EMPTY) out.push(i);
    }
    return out;
  }

  function winRateRGB(wr) {
    const t = clamp(wr, 0, 1);
    // 红 (0.0) -> 亮红 (0.32) -> 琥珀 (0.50) -> 黄绿 (0.68) -> 绿 (1.0)
    const stops = [
      [0.00, 185, 28, 28],
      [0.32, 220, 38, 38],
      [0.50, 217, 119, 6],
      [0.68, 77, 154, 42],
      [1.00, 21, 128, 61]
    ];
    for (let i = 0; i < stops.length - 1; i++) {
      const s0 = stops[i], s1 = stops[i + 1];
      if (t <= s1[0]) {
        const u = (t - s0[0]) / (s1[0] - s0[0]);
        return [
          Math.round(lerp(s0[1], s1[1], u)),
          Math.round(lerp(s0[2], s1[2], u)),
          Math.round(lerp(s0[3], s1[3], u))
        ];
      }
    }
    return [21, 128, 61];
  }

  function rgbStr(rgb, a) {
    return a === undefined
      ? "rgb(" + rgb[0] + "," + rgb[1] + "," + rgb[2] + ")"
      : "rgba(" + rgb[0] + "," + rgb[1] + "," + rgb[2] + "," + clamp(a, 0, 1).toFixed(3) + ")";
  }

  function hexToRgba(hex, a) {
    const h = String(hex || "#1E40AF").replace("#", "");
    const n = parseInt(h.length === 3 ? h.split("").map(ch => ch + ch).join("") : h, 16);
    const r = (n >> 16) & 255;
    const g = (n >> 8) & 255;
    const b = n & 255;
    return "rgba(" + r + "," + g + "," + b + "," + clamp(a, 0, 1).toFixed(3) + ")";
  }

  function rrPath(ctx, x, y, w, h, r) {
    const rad = Math.max(0, Math.min(r, w * 0.5, h * 0.5));
    ctx.beginPath();
    ctx.moveTo(x + rad, y);
    ctx.arcTo(x + w, y, x + w, y + h, rad);
    ctx.arcTo(x + w, y + h, x, y + h, rad);
    ctx.arcTo(x, y + h, x, y, rad);
    ctx.arcTo(x, y, x + w, y, rad);
    ctx.closePath();
  }

  function cubicPoint(x0, y0, cx0, cy0, cx1, cy1, x1, y1, t) {
    const u = 1 - t;
    const tt = t * t, uu = u * u;
    const uuu = uu * u, ttt = tt * t;
    return {
      x: uuu * x0 + 3 * uu * t * cx0 + 3 * u * tt * cx1 + ttt * x1,
      y: uuu * y0 + 3 * uu * t * cy0 + 3 * u * tt * cy1 + ttt * y1
    };
  }

  function drawPartialCubic(ctx, x0, y0, cx0, cy0, cx1, cy1, x1, y1, tEnd, steps) {
    const n = steps || 18;
    const lim = clamp(tEnd, 0, 1);
    ctx.beginPath();
    ctx.moveTo(x0, y0);
    for (let i = 1; i <= n; i++) {
      const p = cubicPoint(x0, y0, cx0, cy0, cx1, cy1, x1, y1, (lim * i) / n);
      ctx.lineTo(p.x, p.y);
    }
    ctx.stroke();
  }

  function readStore(store, id, fallback) {
    if (!store) return fallback;
    if (typeof store.get === "function") {
      const v = store.get(id);
      return v !== undefined && v !== null ? v : fallback;
    }
    if (Object.prototype.hasOwnProperty.call(store, id) && store[id] !== undefined && store[id] !== null) {
      return store[id];
    }
    return fallback;
  }

  /* -------------------- 真实 MCTS 核心数据结构 -------------------- */
  let globalNodeId = 1;

  function createNode(board, playerToMove, move, parent) {
    const term = checkTerminal(board);
    return {
      id: globalNodeId++,
      board: board.slice(),
      playerToMove: playerToMove,
      move: move,
      mover: parent ? parent.playerToMove : playerToMove,
      depth: parent ? parent.depth + 1 : 0,
      parent: parent || null,
      children: [],
      untried: term ? [] : legalMoves(board),
      terminal: term,
      visits: 0,
      wins: 0 // 相对于 mover 视角的累计得分：胜 +1，和 +0.5，负 0
    };
  }

  function computeUCB(child, parentVisits, c, visitsOverride, winsOverride) {
    const n = visitsOverride !== undefined ? visitsOverride : child.visits;
    const w = winsOverride !== undefined ? winsOverride : child.wins;
    if (n <= 0) {
      return { total: c > 0 ? Infinity : 0, exploit: 0, explore: c > 0 ? Infinity : 0 };
    }
    const exploit = w / n;
    const explore = c > 0 ? c * Math.sqrt(Math.log(Math.max(1, parentVisits)) / n) : 0;
    return { total: exploit + explore, exploit: exploit, explore: explore };
  }

  function runOneMCTS(root, c, rng, recordSnapshots) {
    const path = [root];
    let node = root;
    const isGreedy = c <= 1e-9;

    // 1. 选择 (Selection)
    while (!node.terminal && node.untried.length === 0 && node.children.length > 0) {
      let best = null;
      let bestVal = -Infinity;
      let tieCount = 0;
      const lnN = Math.log(Math.max(1, node.visits));
      for (let i = 0; i < node.children.length; i++) {
        const ch = node.children[i];
        const val = ch.wins / ch.visits + (isGreedy ? 0 : c * Math.sqrt(lnN / ch.visits));
        if (val > bestVal + 1e-12) {
          bestVal = val;
          best = ch;
          tieCount = 1;
        } else if (!isGreedy && Math.abs(val - bestVal) <= 1e-12) {
          // 仅在 c > 0 时均匀打破平局；c = 0 时保持确定性贪心，真实呈现分支停滞
          tieCount++;
          if (rng() < 1 / tieCount) best = ch;
        }
      }
      node = best;
      path.push(node);
    }

    // 2. 扩展 (Expansion)
    let expanded = null;
    if (!node.terminal && node.untried.length > 0) {
      const idx = Math.floor(rng() * node.untried.length);
      const mv = node.untried.splice(idx, 1)[0];
      const nextBoard = node.board.slice();
      nextBoard[mv] = node.playerToMove;
      expanded = createNode(nextBoard, otherPlayer(node.playerToMove), mv, node);
      node.children.push(expanded);
      node = expanded;
      path.push(node);
    }

    // 3. 模拟 (Simulation / Rollout，采用标准均匀随机默认策略)
    const rolloutStartBoard = node.board.slice();
    const rolloutMoves = [];
    let term = node.terminal;
    if (!term) {
      const rb = node.board.slice();
      let rp = node.playerToMove;
      while (!(term = checkTerminal(rb))) {
        let chosen = -1;
        let seen = 0;
        for (let i = 0; i < 9; i++) {
          if (rb[i] === EMPTY) {
            seen++;
            if (rng() < 1 / seen) chosen = i;
          }
        }
        rb[chosen] = rp;
        rolloutMoves.push({ cell: chosen, player: rp });
        rp = otherPlayer(rp);
      }
    }
    const winner = term.winner;
    const winLine = term.line;

    // 如有逐阶段动画，记录回传前快照以便在“回传”阶段逐层递增显示
    let preSnap = null;
    if (recordSnapshots) {
      preSnap = new Map();
      for (let i = 0; i < path.length; i++) {
        preSnap.set(path[i], { visits: path[i].visits, wins: path[i].wins });
      }
    }

    // 4. 回传 (Backpropagation)
    for (let i = path.length - 1; i >= 0; i--) {
      const cur = path[i];
      cur.visits += 1;
      if (winner === EMPTY) cur.wins += 0.5;
      else if (winner === cur.mover) cur.wins += 1.0;
    }

    return {
      path: path,
      expanded: expanded,
      wasTerminal: expanded === null && !!node.terminal,
      rolloutStartBoard: rolloutStartBoard,
      rolloutMoves: rolloutMoves,
      winner: winner,
      winLine: winLine,
      rootPlayer: root.playerToMove,
      preSnap: preSnap
    };
  }

  function countTreeStats(root) {
    if (!root) return { count: 0, maxDepth: 0 };
    let count = 0;
    let maxDepth = 0;
    const stack = [root];
    while (stack.length > 0) {
      const cur = stack.pop();
      count++;
      if (cur.depth > maxDepth) maxDepth = cur.depth;
      for (let i = 0; i < cur.children.length; i++) {
        stack.push(cur.children[i]);
      }
    }
    return { count: count, maxDepth: maxDepth };
  }

  function pickRobustChild(root, getN, getW) {
    if (!root || root.children.length === 0) return null;
    let best = null;
    let bestN = -1;
    let bestWR = -1;
    let bestIsWin = false;
    for (let i = 0; i < root.children.length; i++) {
      const ch = root.children[i];
      const n = getN ? getN(ch) : ch.visits;
      if (n <= 0) continue;
      const w = getW ? getW(ch) : ch.wins;
      const wr = w / n;
      const isWin = !!(ch.terminal && ch.terminal.winner === root.playerToMove);
      if (isWin && !bestIsWin) {
        best = ch; bestN = n; bestWR = wr; bestIsWin = true;
      } else if (isWin === bestIsWin) {
        if (n > bestN || (n === bestN && wr > bestWR + 1e-9)) {
          best = ch; bestN = n; bestWR = wr;
        }
      }
    }
    return best;
  }

  function findChildByMove(parent, move) {
    if (!parent) return null;
    for (let i = 0; i < parent.children.length; i++) {
      if (parent.children[i].move === move) return parent.children[i];
    }
    return null;
  }

  function depth1Ancestor(node) {
    let cur = node;
    while (cur && cur.depth > 1) cur = cur.parent;
    return cur && cur.depth === 1 ? cur : null;
  }

  function isOnAncestorChain(node, leaf) {
    let cur = leaf;
    while (cur) {
      if (cur === node) return true;
      cur = cur.parent;
    }
    return false;
  }

  /* -------------------- 1D 无重叠树层定位 -------------------- */
  function relaxLayerX(items, leftBound, rightBound, gap) {
    const n = items.length;
    if (n === 0) return;
    if (n === 1) {
      items[0].tx = clamp(items[0].anchor, leftBound + items[0].tr, rightBound - items[0].tr);
      return;
    }
    // 初始按锚点展开微距
    for (let i = 0; i < n; i++) {
      items[i].tx = items[i].anchor;
    }
    for (let iter = 0; iter < 6; iter++) {
      // 从左到右推开重叠
      items[0].tx = Math.max(items[0].tx, leftBound + items[0].tr);
      for (let i = 1; i < n; i++) {
        const minX = items[i - 1].tx + items[i - 1].tr + items[i].tr + gap;
        if (items[i].tx < minX) items[i].tx = minX;
      }
      // 从右到左推回边界内
      items[n - 1].tx = Math.min(items[n - 1].tx, rightBound - items[n - 1].tr);
      for (let i = n - 2; i >= 0; i--) {
        const maxX = items[i + 1].tx - items[i + 1].tr - items[i].tr - gap;
        if (items[i].tx > maxX) items[i].tx = maxX;
      }
      // 轻度拉回父节点中心，保持层次视觉对称
      if (iter < 5) {
        for (let i = 0; i < n; i++) {
          items[i].tx = lerp(items[i].tx, items[i].anchor, 0.28);
        }
      }
    }
    // 最终安全夹紧（左推一次，右推一次）
    items[0].tx = Math.max(items[0].tx, leftBound + items[0].tr);
    for (let i = 1; i < n; i++) {
      const minX = items[i - 1].tx + items[i - 1].tr + items[i].tr + gap;
      if (items[i].tx < minX) items[i].tx = minX;
    }
    if (items[n - 1].tx > rightBound - items[n - 1].tr) {
      items[n - 1].tx = rightBound - items[n - 1].tr;
      for (let i = n - 2; i >= 0; i--) {
        const maxX = items[i + 1].tx - items[i + 1].tr - items[i].tr - gap;
        if (items[i].tx > maxX) items[i].tx = maxX;
      }
    }
  }

  /* -------------------- 注册 RLLab 实验 -------------------- */
  global.RLLab.register({
    id: "ch08-mcts-tictactoe",
    chapter: 8,
    title: "可对弈 MCTS 井字棋与实时 UCT 搜索树",
    subtitle: "与真实蒙特卡洛树搜索实时对弈，亲眼观察 UCT 如何在真实棋盘上逐步选择、扩展、模拟与回传",
    tag: "模型规划 · 可对弈",
    formula: "\\mathrm{UCB1}(s,a) = \\frac{W(s,a)}{N(s,a)} + c\\sqrt{\\frac{\\ln N(s)}{N(s,a)}}",
    controls: [
      { id: "sims", type: "slider", label: "每步模拟次数", min: 5, max: 400, step: 5, default: 80 },
      { id: "c", type: "slider", label: "探索系数 $c$", min: 0.0, max: 3.0, step: 0.1, default: 1.4, format: v => v.toFixed(1) },
      {
        id: "speed",
        type: "select",
        label: "推演速度",
        options: [
          { value: "slow", label: "慢速逐轮" },
          { value: "norm", label: "正常" },
          { value: "fast", label: "瞬间" }
        ],
        default: "norm"
      },
      { id: "step1", type: "button", label: "单步 1 轮 MCTS", tone: "teal" },
      { id: "reset", type: "button", label: "重新开局", tone: "primary" }
    ],

    mount(host) {
      const H = host || {};
      const P = Object.assign({}, DEFAULT_PALETTE, H.P || {});

      const PHASE_META = [
        { key: "select",   idx: 0, label: "选择", color: P.brand, light: P.brandLight, pale: P.pale },
        { key: "expand",   idx: 1, label: "扩展", color: P.teal,  light: P.tealLight,  pale: P.tealPale },
        { key: "simulate", idx: 2, label: "模拟", color: P.gold,  light: P.goldLight,  pale: P.goldPale },
        { key: "backprop", idx: 3, label: "回传", color: P.green, light: P.greenLight, pale: P.greenPale }
      ];

      /* ---------- 参数与会话状态 ---------- */
      const params = {
        sims: clamp(Math.round(Number(readStore(H.store, "sims", 80)) || 80), 5, 400),
        c: clamp(Number(readStore(H.store, "c", 1.4)), 0, 3),
        speed: String(readStore(H.store, "speed", "norm") || "norm")
      };
      if (!isFinite(params.c)) params.c = 1.4;
      if (params.speed !== "slow" && params.speed !== "norm" && params.speed !== "fast") {
        params.speed = "norm";
      }

      const score = { human: 0, draw: 0, ai: 0 };
      let matchCounter = 1;
      let rng = mulberry32(OPENING_SEED);

      /* ---------- 棋局与搜索树状态 ---------- */
      let board = Array(9).fill(EMPTY);
      let pieceAnim = Array(9).fill(1); // 0..1 落子描边进度
      let lastMove = -1;
      let lastAIChosenMove = -1;
      let turn = HUMAN;
      let gameResult = null; // null | { winner, line }
      let winLineAnim = 0;

      // treeMode: "preview" | "ai-thinking" | "ai-done" | "human-eval"
      let treeMode = "preview";
      let treeRoot = null;
      let treeStats = { count: 0, maxDepth: 0 };

      // AI 推演调度
      let aiSimsDone = 0;
      let aiTargetSims = params.sims;
      let aiBatchAccum = 0;
      let aiTotalDur = 1.6;
      let aiElapsed = 0;
      let aiSettleTimer = 0;
      let aiPendingCommit = false;
      let aiLeadInDelay = 0;

      // 4 阶段单轮/实时轨迹动画
      // anim: { trace, phase (0..3), phaseT (0..1), durs[4], deferCommit, active, fade }
      let anim = null;
      let lastTrace = null;
      let pulseClock = 0;
      let lastFrameDt = 1 / 60;

      // 节点平滑位置缓存（WeakMap 防泄漏）
      const nodePos = new WeakMap();
      let snapNextLayout = true;
      let renderedNodes = []; // [{ node, x, y, r, depth }]

      // 交互悬停与指针
      let pointerX = -1;
      let pointerY = -1;
      let pointerInside = false;
      let hoveredCell = -1;
      let hoveredNode = null;
      let hoveredSkip = false;
      let handledDownClick = false;

      // 视口与几何缓存
      let viewW = (H.canvas && H.canvas.clientWidth) || 1200;
      let viewH = (H.canvas && H.canvas.clientHeight) || 680;
      let layout = null;
      let skipBtnRect = null;

      // 节流同步外部指标/提示
      let lastMetricsKey = "";
      let lastHintText = "";
      let destroyed = false;

      /* ---------- 延迟提交访问量读取 ---------- */
      function isDeferredActive() {
        return !!(anim && anim.active && anim.deferCommit && anim.trace && anim.trace.preSnap);
      }

      function isNodeVisibleInAnim(node) {
        if (!isDeferredActive()) return true;
        if (node === anim.trace.expanded && anim.phase === 0) return false;
        return true;
      }

      function getBackpropReachedIndex() {
        if (!isDeferredActive() || anim.phase < 3) return Infinity;
        const len = anim.trace.path.length;
        if (len <= 1) return 0;
        const raw = (len - 1) * (1 - clamp(anim.phaseT, 0, 1));
        return Math.ceil(raw - 0.12);
      }

      function dispVisits(node) {
        if (!isDeferredActive()) return node.visits;
        const snap = anim.trace.preSnap.get(node);
        if (!snap) return node.visits;
        if (anim.phase < 3) return snap.visits;
        const idx = anim.trace.path.indexOf(node);
        return idx >= getBackpropReachedIndex() ? node.visits : snap.visits;
      }

      function dispWins(node) {
        if (!isDeferredActive()) return node.wins;
        const snap = anim.trace.preSnap.get(node);
        if (!snap) return node.wins;
        if (anim.phase < 3) return snap.wins;
        const idx = anim.trace.path.indexOf(node);
        return idx >= getBackpropReachedIndex() ? node.wins : snap.wins;
      }

      function getPhaseDurs(mode, trace) {
        const skipExp = !trace || trace.expanded === null;
        const skipRoll = !trace || trace.rolloutMoves.length === 0;
        if (mode === "step") {
          return [0.30, skipExp ? 0.08 : 0.24, skipRoll ? 0.14 : 0.38, 0.30];
        }
        if (mode === "slow") {
          return [0.28, skipExp ? 0.07 : 0.22, skipRoll ? 0.12 : 0.34, 0.28];
        }
        if (mode === "fast4") {
          return [0.045, skipExp ? 0.02 : 0.035, skipRoll ? 0.02 : 0.05, 0.045];
        }
        // norm 逐轮展示的快速节拍
        return [0.06, 0.05, 0.06, 0.06];
      }

      function finalizeAnimCommit() {
        if (anim) {
          anim.deferCommit = false;
          anim.active = false;
          anim.phase = 3;
          anim.phaseT = 1;
        }
      }

      function startSingleStepAnim(trace, durMode, deferCommit) {
        lastTrace = trace;
        const durs = getPhaseDurs(durMode, trace);
        anim = {
          trace: trace,
          phase: 0,
          phaseT: 0,
          durs: durs,
          deferCommit: !!deferCommit,
          active: true,
          mode: durMode
        };
      }

      /* ---------- 指标与提示同步 ---------- */
      function syncHostUI(force) {
        if (destroyed) return;
        const rv = treeRoot ? dispVisits(treeRoot) : 0;
        const best = treeRoot ? pickRobustChild(treeRoot, dispVisits, dispWins) : null;
        const shownChild = (treeMode === "ai-done" && lastAIChosenMove >= 0)
          ? (findChildByMove(treeRoot, lastAIChosenMove) || best)
          : best;

        const simStr = treeMode === "ai-thinking"
          ? (rv + " / " + aiTargetSims)
          : (treeMode === "ai-done" ? (rv + " 轮") : String(rv));

        const moverP = shownChild ? shownChild.mover : (treeRoot ? treeRoot.playerToMove : HUMAN);
        const bestStr = shownChild ? (playerChar(moverP) + "·" + CELL_NAMES[shownChild.move]) : "—";
        const bestTone = shownChild ? (moverP === HUMAN ? "brand" : "teal") : "muted";

        let wrStr = "—";
        let wrTone = "muted";
        if (shownChild) {
          const bn = dispVisits(shownChild);
          if (bn > 0) {
            const wr = dispWins(shownChild) / bn;
            wrStr = (wr * 100).toFixed(1) + "%";
            if (wr >= 0.58) wrTone = "green";
            else if (wr <= 0.42) wrTone = "red";
            else wrTone = "gold";
          }
        }

        const hideExpanded = isDeferredActive() && anim.trace.expanded && anim.phase === 0;
        const shownNodeCount = Math.max(0, treeStats.count - (hideExpanded ? 1 : 0));

        const metrics = [
          { label: "已模拟", value: simStr, tone: "brand" },
          { label: "树节点数", value: String(shownNodeCount), tone: "teal" },
          { label: "当前最优选", value: bestStr, tone: bestTone },
          { label: "估胜率", value: wrStr, tone: wrTone }
        ];

        const mKey = simStr + "|" + shownNodeCount + "|" + bestStr + "|" + wrStr;
        if ((force || mKey !== lastMetricsKey) && typeof H.setMetrics === "function") {
          lastMetricsKey = mKey;
          try { H.setMetrics(metrics); } catch (e) {}
        }

        let hint = "";
        if (gameResult) {
          if (gameResult.winner === HUMAN) hint = "人类 (X) 获胜，可悬停树节点复盘或重新开局。";
          else if (gameResult.winner === AI) hint = "MCTS (O) 获胜，可调整模拟次数与 c 再战。";
          else hint = "双方和棋，点击“重新开局”开始新一局。";
        } else if (treeMode === "ai-thinking") {
          hint = "MCTS (O) 正在按 UCB1 逐步展开并回传。";
        } else if (params.c <= 1e-9 && countStarvedBranches(treeRoot) > 0) {
          hint = "c = 0.0 退化为纯贪心，部分分支停滞在 N = 1。";
        } else if (treeMode === "preview") {
          hint = "点击空格执 X 先手，或拖动 c 观察开局树变化。";
        } else if (treeMode === "human-eval") {
          hint = "右侧为 X 视角评估树，可继续单步或直接落子。";
        } else {
          hint = "MCTS 已落 " + (lastAIChosenMove >= 0 ? CELL_NAMES[lastAIChosenMove] : "") + "，请点击空格落子 X。";
        }

        if ((force || hint !== lastHintText) && typeof H.setHint === "function") {
          lastHintText = hint;
          try { H.setHint(hint); } catch (e) {}
        }
      }

      function countStarvedBranches(root) {
        if (!root || params.c > 1e-9) return 0;
        const rv = dispVisits(root);
        if (rv < root.children.length + 6) return 0;
        let cnt = 0;
        for (let i = 0; i < root.children.length; i++) {
          if (dispVisits(root.children[i]) <= 1) cnt++;
        }
        return cnt;
      }

      function isStarvedNode(node) {
        if (!node || !treeRoot || node.depth !== 1 || params.c > 1e-9) return false;
        const rv = dispVisits(treeRoot);
        if (rv < treeRoot.children.length + 6) return false;
        return dispVisits(node) <= 1;
      }

      /* ---------- 开局预览与对局流程 ---------- */
      function buildOpeningPreview(simCount, snap) {
        finalizeAnimCommit();
        const previewRng = mulberry32(OPENING_SEED);
        treeRoot = createNode(Array(9).fill(EMPTY), HUMAN, -1, null);
        treeMode = "preview";
        lastTrace = null;
        anim = null;
        const total = Math.max(1, Math.round(simCount));
        for (let i = 0; i < total; i++) {
          lastTrace = runOneMCTS(treeRoot, params.c, previewRng, false);
        }
        treeStats = countTreeStats(treeRoot);
        if (lastTrace) {
          anim = {
            trace: lastTrace,
            phase: 3,
            phaseT: 1,
            durs: [0.2, 0.2, 0.2, 0.2],
            deferCommit: false,
            active: false,
            mode: "static"
          };
        }
        // 为后续单步推演保留连续流，同时真实对局时会切换新随机种子
        rng = previewRng;
        if (snap) snapNextLayout = true;
        hoveredNode = null;
        syncHostUI(true);
      }

      function resetGame(isInitial) {
        finalizeAnimCommit();
        board = Array(9).fill(EMPTY);
        pieceAnim = Array(9).fill(1);
        lastMove = -1;
        lastAIChosenMove = -1;
        turn = HUMAN;
        gameResult = null;
        winLineAnim = 0;
        aiSimsDone = 0;
        aiPendingCommit = false;
        aiSettleTimer = 0;
        aiLeadInDelay = 0;
        hoveredCell = -1;
        hoveredNode = null;
        hoveredSkip = false;
        skipBtnRect = null;
        matchCounter++;
        const initSims = isInitial ? OPENING_PREVIEW_SIMS : Math.max(5, Math.min(400, params.sims === 80 ? OPENING_PREVIEW_SIMS : params.sims));
        buildOpeningPreview(initSims, true);
      }

      function placeHumanMove(cell) {
        if (gameResult || turn !== HUMAN || treeMode === "ai-thinking") return false;
        if (cell < 0 || cell > 8 || board[cell] !== EMPTY) return false;

        finalizeAnimCommit();
        board[cell] = HUMAN;
        pieceAnim[cell] = 0;
        lastMove = cell;
        hoveredNode = null;

        const term = checkTerminal(board);
        if (term) {
          gameResult = term;
          winLineAnim = 0;
          if (term.winner === HUMAN) score.human++;
          else if (term.winner === EMPTY) score.draw++;
          syncHostUI(true);
          return true;
        }

        // 启动真实 MCTS 为 AI (O) 搜索
        turn = AI;
        treeMode = "ai-thinking";
        rng = mulberry32(((Date.now() & 0xffffffff) ^ Math.imul(matchCounter++, 2654435761) ^ (cell * 9973)) >>> 0);
        treeRoot = createNode(board, AI, -1, null);
        treeStats = { count: 1, maxDepth: 0 };
        aiSimsDone = 0;
        aiTargetSims = clamp(Math.round(params.sims), 5, 400);
        aiBatchAccum = 0;
        aiElapsed = 0;
        aiTotalDur = clamp(0.65 + Math.sqrt(aiTargetSims) * 0.115, 0.72, 2.95);
        aiSettleTimer = 0;
        aiPendingCommit = false;
        aiLeadInDelay = params.speed === "fast" ? 0.08 : 0.18;
        anim = null;
        lastTrace = null;
        snapNextLayout = true;

        if (params.speed === "fast") {
          finishAISearchImmediately(true);
        } else {
          syncHostUI(true);
        }
        return true;
      }

      function commitAIMove() {
        if (gameResult || turn !== AI || !treeRoot) return;
        finalizeAnimCommit();
        const chosen = pickRobustChild(treeRoot);
        let mv = chosen ? chosen.move : -1;
        if (mv < 0) {
          const lm = legalMoves(board);
          mv = lm.length ? lm[0] : -1;
        }
        if (mv < 0) return;

        board[mv] = AI;
        pieceAnim[mv] = 0;
        lastMove = mv;
        lastAIChosenMove = mv;
        treeMode = "ai-done";
        aiPendingCommit = false;
        aiSettleTimer = 0;
        hoveredSkip = false;
        skipBtnRect = null;

        const term = checkTerminal(board);
        if (term) {
          gameResult = term;
          winLineAnim = 0;
          if (term.winner === AI) score.ai++;
          else if (term.winner === EMPTY) score.draw++;
        } else {
          turn = HUMAN;
        }
        treeStats = countTreeStats(treeRoot);
        syncHostUI(true);
      }

      function finishAISearchImmediately(withBriefDelay) {
        if (treeMode !== "ai-thinking" || !treeRoot) return;
        finalizeAnimCommit();
        const remain = Math.max(0, aiTargetSims - aiSimsDone);
        for (let i = 0; i < remain; i++) {
          lastTrace = runOneMCTS(treeRoot, params.c, rng, false);
          aiSimsDone++;
        }
        treeStats = countTreeStats(treeRoot);
        if (lastTrace) {
          anim = {
            trace: lastTrace,
            phase: 3,
            phaseT: 1,
            durs: [0.1, 0.1, 0.1, 0.1],
            deferCommit: false,
            active: false,
            mode: "static"
          };
        }
        if (withBriefDelay) {
          aiPendingCommit = true;
          aiSettleTimer = 0.09;
          syncHostUI(true);
        } else {
          commitAIMove();
        }
      }

      function triggerSingleStep() {
        if (gameResult) {
          if (typeof H.setHint === "function") {
            lastHintText = "对局已结束，请点击“重新开局”开始新一局。";
            try { H.setHint(lastHintText); } catch (e) {}
          }
          return;
        }
        finalizeAnimCommit();

        if (treeMode === "ai-thinking") {
          if (aiPendingCommit) {
            commitAIMove();
            return;
          }
          aiLeadInDelay = 0;
          if (aiSimsDone < aiTargetSims) {
            const tr = runOneMCTS(treeRoot, params.c, rng, true);
            aiSimsDone++;
            treeStats = countTreeStats(treeRoot);
            startSingleStepAnim(tr, "step", true);
            if (aiSimsDone >= aiTargetSims) {
              aiPendingCommit = true;
              aiSettleTimer = 0.30;
            }
          } else {
            commitAIMove();
          }
          syncHostUI(true);
          return;
        }

        if (treeMode === "ai-done") {
          // 切换至当前局面的 X 视角评估树，从 N = 0 开始逐轮演示
          treeRoot = createNode(board, HUMAN, -1, null);
          treeMode = "human-eval";
          lastAIChosenMove = -1;
          hoveredNode = null;
          snapNextLayout = true;
        }

        if (!treeRoot) {
          treeRoot = createNode(board, turn, -1, null);
        }

        const trace = runOneMCTS(treeRoot, params.c, rng, true);
        treeStats = countTreeStats(treeRoot);
        startSingleStepAnim(trace, "step", true);
        syncHostUI(true);
      }

      /* ---------- 布局计算 ---------- */
      function computeLayout(w, h) {
        const compact = w < 1040 || h < 580;
        const pad = clamp(Math.round(Math.min(w, h) * 0.032), 16, 36);
        const splitX = Math.round(w * 0.435);

        // 左侧棋盘区（底部为宿主悬浮 .rll-formula 预留安全区）
        const leftX = pad;
        const leftW = splitX - pad * 1.9;
        const headerH = compact ? 48 : 58;
        const formulaSafeH = compact ? 64 : 68;
        const footerH = (compact ? 26 : 32) + formulaSafeH;
        const coordLeft = compact ? 19 : 24;
        const coordTop = compact ? 17 : 21;

        const availBW = Math.max(160, leftW - coordLeft);
        const availBH = Math.max(160, h - pad - headerH - footerH - coordTop);
        const boardSize = clamp(Math.floor(Math.min(availBW, availBH)), 180, 620);
        const cellSize = boardSize / 3;

        const boardX = Math.round(leftX + coordLeft + (availBW - boardSize) * 0.5);
        const boardY = Math.round(pad + headerH + coordTop + (availBH - boardSize) * 0.5);

        // 右侧搜索树区（右上角为宿主悬浮 .rll-metrics 预留安全区）
        const rightX = splitX + Math.round(pad * 0.8);
        const rightW = w - rightX - pad;
        const metricsSafeTop = compact ? 62 : 64;

        const miniSize = clamp(Math.round(Math.min(rightW * 0.132, h * 0.128)), 52, 86);
        const miniX = Math.round(w - pad - miniSize);
        const miniY = Math.round(Math.max(metricsSafeTop, pad + 48));

        const legendH = compact ? 52 : 60;
        const layerLabelW = compact ? 38 : 46;
        const treeLeft = rightX + layerLabelW;
        const treeRight = w - pad;
        const treeTop = Math.round(Math.max(metricsSafeTop + 8, pad + (compact ? 60 : 66)));
        const treeBottom = h - pad - legendH;
        const treeH = Math.max(170, treeBottom - treeTop);

        const depthY = [
          Math.round(treeTop + treeH * 0.08),
          Math.round(treeTop + treeH * 0.37),
          Math.round(treeTop + treeH * 0.68),
          Math.round(treeTop + treeH * 0.92)
        ];

        return {
          w: w, h: h, pad: pad, compact: compact, splitX: splitX,
          leftX: leftX, leftW: leftW,
          boardX: boardX, boardY: boardY, boardSize: boardSize, cellSize: cellSize,
          rightX: rightX, rightW: rightW,
          miniX: miniX, miniY: miniY, miniSize: miniSize,
          treeLeft: treeLeft, treeRight: treeRight, treeW: Math.max(180, treeRight - treeLeft),
          treeTop: treeTop, treeBottom: treeBottom,
          depthY: depthY,
          legendY: h - pad - legendH + 10,
          legendH: legendH
        };
      }

      /* ---------- 选择并排布可见树节点（深度 0..3） ---------- */
      function buildVisibleTree(L) {
        if (!treeRoot) return { layers: [[], [], [], []], hiddenCounts: new Map(), maxN1: 1, maxN2: 1, maxN3: 1 };

        const hiddenCounts = new Map();
        const activeSet = new Set();
        const activeTrace = anim ? anim.trace : lastTrace;
        if (activeTrace && activeTrace.path) {
          for (let i = 0; i < activeTrace.path.length; i++) {
            if (isNodeVisibleInAnim(activeTrace.path[i])) {
              activeSet.add(activeTrace.path[i]);
            }
          }
        }
        const hoverSet = new Set();
        let hc = hoveredNode;
        while (hc) {
          hoverSet.add(hc);
          hc = hc.parent;
        }
        const mustKeep = (node) => activeSet.has(node) || hoverSet.has(node);

        // 深度 0：根
        const d0 = [treeRoot];

        // 深度 1：按落子格编号 A1..C3 稳定排序（零抖动，B2 居中）
        const d1 = treeRoot.children
          .filter(isNodeVisibleInAnim)
          .slice()
          .sort((a, b) => a.move - b.move);

        let maxN1 = 1;
        for (let i = 0; i < d1.length; i++) {
          const n = dispVisits(d1[i]);
          if (n > maxN1) maxN1 = n;
        }

        // 深度 2：从可见 d1 中按预算挑选高频响应 + 活跃/悬停节点
        const maxD2 = clamp(Math.floor(L.treeW / (L.compact ? 40 : 46)), 8, 17);
        const d2Candidates = [];
        for (let pi = 0; pi < d1.length; pi++) {
          const par = d1[pi];
          const visKids = par.children.filter(isNodeVisibleInAnim);
          if (visKids.length === 0) continue;
          const sorted = visKids.slice().sort((a, b) => {
            const dn = dispVisits(b) - dispVisits(a);
            if (dn !== 0) return dn;
            return a.move - b.move;
          });
          const parN = dispVisits(par);
          for (let rank = 0; rank < sorted.length; rank++) {
            const ch = sorted[rank];
            const must = mustKeep(ch) ? 1 : 0;
            // 优先保证高访问父节点的前几名回复展示，同时避免单一父节点垄断全部名额
            const scoreVal = must * 1e6 + (dispVisits(ch) + 0.35 * Math.sqrt(parN)) / (1 + rank * 0.58) + (rank === 0 && parN >= 2 ? 4 : 0);
            d2Candidates.push({ node: ch, pi: pi, must: must, score: scoreVal });
          }
        }
        d2Candidates.sort((a, b) => b.score - a.score);
        const d2Selected = new Set();
        for (let i = 0; i < d2Candidates.length; i++) {
          if (d2Selected.size >= maxD2 && !d2Candidates[i].must) break;
          d2Selected.add(d2Candidates[i].node);
        }
        const d2 = [];
        for (let pi = 0; pi < d1.length; pi++) {
          const par = d1[pi];
          const visKids = par.children.filter(isNodeVisibleInAnim).slice().sort((a, b) => a.move - b.move);
          let shown = 0;
          for (let i = 0; i < visKids.length; i++) {
            if (d2Selected.has(visKids[i])) {
              d2.push(visKids[i]);
              shown++;
            }
          }
          if (visKids.length > shown) hiddenCounts.set(par, visKids.length - shown);
        }

        let maxN2 = 1;
        for (let i = 0; i < d2.length; i++) {
          const n = dispVisits(d2[i]);
          if (n > maxN2) maxN2 = n;
        }

        // 深度 3：从可见 d2 中挑选最佳延续 + 活跃/悬停节点
        const maxD3 = clamp(Math.floor(L.treeW / (L.compact ? 42 : 48)), 7, 15);
        const d3Candidates = [];
        for (let pi = 0; pi < d2.length; pi++) {
          const par = d2[pi];
          const visKids = par.children.filter(isNodeVisibleInAnim);
          if (visKids.length === 0) continue;
          const sorted = visKids.slice().sort((a, b) => {
            const dn = dispVisits(b) - dispVisits(a);
            return dn !== 0 ? dn : a.move - b.move;
          });
          for (let rank = 0; rank < sorted.length; rank++) {
            const ch = sorted[rank];
            const must = mustKeep(ch) ? 1 : 0;
            const scoreVal = must * 1e6 + dispVisits(ch) / (1 + rank * 0.72) + (rank === 0 ? 2 : 0);
            d3Candidates.push({ node: ch, pi: pi, must: must, score: scoreVal });
          }
        }
        d3Candidates.sort((a, b) => b.score - a.score);
        const d3Selected = new Set();
        for (let i = 0; i < d3Candidates.length; i++) {
          if (d3Selected.size >= maxD3 && !d3Candidates[i].must) break;
          d3Selected.add(d3Candidates[i].node);
        }
        const d3 = [];
        for (let pi = 0; pi < d2.length; pi++) {
          const par = d2[pi];
          const visKids = par.children.filter(isNodeVisibleInAnim).slice().sort((a, b) => a.move - b.move);
          let shown = 0;
          for (let i = 0; i < visKids.length; i++) {
            if (d3Selected.has(visKids[i])) {
              d3.push(visKids[i]);
              shown++;
            }
          }
          if (visKids.length > shown) hiddenCounts.set(par, visKids.length - shown);
        }

        let maxN3 = 1;
        for (let i = 0; i < d3.length; i++) {
          const n = dispVisits(d3[i]);
          if (n > maxN3) maxN3 = n;
          const deeper = d3[i].children.filter(isNodeVisibleInAnim).length;
          if (deeper > 0) hiddenCounts.set(d3[i], deeper);
        }

        return { layers: [d0, d1, d2, d3], hiddenCounts: hiddenCounts, maxN1: maxN1, maxN2: maxN2, maxN3: maxN3 };
      }

      function layoutTreeTargets(L, vis) {
        const targets = new Map();
        const centerX = L.treeLeft + L.treeW * 0.5;
        const gap = L.compact ? 6 : 9;

        // d = 0（根）
        const rootR = L.compact ? 21 : clamp(Math.round(L.treeW * 0.040), 22, 29);
        if (vis.layers[0].length === 1) {
          targets.set(vis.layers[0][0], { tx: centerX, ty: L.depthY[0], tr: rootR });
        }

        // d = 1（半径 ∝ √N）
        const d1 = vis.layers[1];
        if (d1.length > 0) {
          const minR1 = L.compact ? 9.5 : clamp(L.treeW * 0.017, 10, 14);
          const maxR1 = L.compact ? 20.5 : clamp(L.treeW * 0.039, 20, 29);
          const rawR = d1.map(nd => {
            const n = dispVisits(nd);
            return minR1 + (maxR1 - minR1) * Math.sqrt(Math.max(0, n) / Math.max(1, vis.maxN1));
          });
          let sumW = rawR.reduce((acc, r) => acc + r * 2, 0) + gap * Math.max(0, d1.length - 1);
          const scale = sumW > L.treeW ? L.treeW / sumW : 1;
          const radii = rawR.map(r => r * scale);
          const items = d1.map((nd, i) => {
            // 按 9 格顺序给出对称自然锚点
            const frac = d1.length === 1 ? 0.5 : i / (d1.length - 1);
            const span = Math.min(L.treeW - radii[0] - radii[d1.length - 1], Math.max(d1.length * (L.compact ? 42 : 56), L.treeW * 0.72));
            const start = centerX - span * 0.5;
            return { node: nd, tr: radii[i], anchor: start + frac * span, tx: 0 };
          });
          relaxLayerX(items, L.treeLeft, L.treeRight, gap * scale);
          for (let i = 0; i < items.length; i++) {
            targets.set(items[i].node, { tx: items[i].tx, ty: L.depthY[1], tr: items[i].tr });
          }
        }

        // d = 2 与 d = 3
        for (let depth = 2; depth <= 3; depth++) {
          const list = vis.layers[depth];
          if (list.length === 0) continue;
          const maxN = depth === 2 ? vis.maxN2 : vis.maxN3;
          const minR = depth === 2 ? (L.compact ? 7.5 : 8.5) : (L.compact ? 6.0 : 7.0);
          const maxR = depth === 2 ? (L.compact ? 14.0 : 18.0) : (L.compact ? 11.0 : 14.0);
          const rawR = list.map(nd => minR + (maxR - minR) * Math.sqrt(Math.max(0, dispVisits(nd)) / Math.max(1, maxN)));
          const localGap = depth === 2 ? (L.compact ? 5 : 7) : (L.compact ? 4 : 6);
          const sumW = rawR.reduce((acc, r) => acc + r * 2, 0) + localGap * Math.max(0, list.length - 1);
          const scale = sumW > L.treeW ? L.treeW / sumW : 1;

          // 按父节点统计同父子节点个数，给每个子节点一个对称偏移锚点
          const siblingCount = new Map();
          const siblingIdx = new Map();
          for (let i = 0; i < list.length; i++) {
            const p = list[i].parent;
            const c = siblingCount.get(p) || 0;
            siblingIdx.set(list[i], c);
            siblingCount.set(p, c + 1);
          }
          const items = list.map((nd, i) => {
            const pt = targets.get(nd.parent) || { tx: centerX };
            const cnt = siblingCount.get(nd.parent) || 1;
            const idx = siblingIdx.get(nd) || 0;
            const spread = (L.compact ? 22 : 28);
            const anchor = pt.tx + (idx - (cnt - 1) * 0.5) * spread;
            return { node: nd, tr: rawR[i] * scale, anchor: anchor, tx: 0 };
          });
          relaxLayerX(items, L.treeLeft, L.treeRight, localGap * scale);
          for (let i = 0; i < items.length; i++) {
            targets.set(items[i].node, { tx: items[i].tx, ty: L.depthY[depth], tr: items[i].tr });
          }
        }

        return targets;
      }

      /* ---------- 绘图原语：棋子与迷你棋盘 ---------- */
      function drawX(ctx, cx, cy, half, color, lineWidth, progress) {
        const p = clamp(progress === undefined ? 1 : progress, 0, 1);
        if (p <= 0.001) return;
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = lineWidth;
        ctx.lineCap = "round";
        const p1 = easeOutCubic(clamp(p / 0.52, 0, 1));
        if (p1 > 0) {
          ctx.beginPath();
          ctx.moveTo(cx - half, cy - half);
          ctx.lineTo(lerp(cx - half, cx + half, p1), lerp(cy - half, cy + half, p1));
          ctx.stroke();
        }
        const p2 = easeOutCubic(clamp((p - 0.44) / 0.56, 0, 1));
        if (p2 > 0) {
          ctx.beginPath();
          ctx.moveTo(cx + half, cy - half);
          ctx.lineTo(lerp(cx + half, cx - half, p2), lerp(cy - half, cy + half, p2));
          ctx.stroke();
        }
        ctx.restore();
      }

      function drawO(ctx, cx, cy, rad, color, lineWidth, progress) {
        const p = easeOutCubic(clamp(progress === undefined ? 1 : progress, 0, 1));
        if (p <= 0.001) return;
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = lineWidth;
        ctx.lineCap = "round";
        ctx.beginPath();
        ctx.arc(cx, cy, rad, -Math.PI * 0.5, -Math.PI * 0.5 + Math.PI * 2 * p);
        ctx.stroke();
        ctx.restore();
      }

      function drawMiniBoard(ctx, x, y, size, stateBoard, opts) {
        const o = opts || {};
        const cs = size / 3;
        ctx.save();
        rrPath(ctx, x, y, size, size, 6);
        ctx.fillStyle = P.white;
        ctx.fill();
        ctx.lineWidth = o.borderWidth || 1;
        ctx.strokeStyle = o.borderColor || "#CBD5E1";
        ctx.stroke();

        // 高亮目标格
        if (o.highlightCell !== undefined && o.highlightCell >= 0) {
          const hc = o.highlightCell % 3;
          const hr = Math.floor(o.highlightCell / 3);
          ctx.fillStyle = o.highlightFill || hexToRgba(P.tealLight, 0.16);
          ctx.fillRect(x + hc * cs + 1, y + hr * cs + 1, cs - 2, cs - 2);
        }

        // 内部细网格线
        ctx.strokeStyle = "#E2E8F0";
        ctx.lineWidth = 1;
        ctx.beginPath();
        for (let i = 1; i <= 2; i++) {
          ctx.moveTo(x + i * cs, y + 3);
          ctx.lineTo(x + i * cs, y + size - 3);
          ctx.moveTo(x + 3, y + i * cs);
          ctx.lineTo(x + size - 3, y + i * cs);
        }
        ctx.stroke();

        // 已有棋子
        const lw = Math.max(1.5, cs * 0.13);
        for (let i = 0; i < 9; i++) {
          const v = stateBoard[i];
          if (v === EMPTY) continue;
          const cx = x + (i % 3 + 0.5) * cs;
          const cy = y + (Math.floor(i / 3) + 0.5) * cs;
          if (v === HUMAN) drawX(ctx, cx, cy, cs * 0.25, P.brand, lw, 1);
          else drawO(ctx, cx, cy, cs * 0.26, P.teal, lw, 1);
        }

        // 模拟推演的琥珀色落子点与微符号
        if (o.rolloutMoves && o.rolloutCount > 0) {
          const cnt = Math.min(o.rolloutCount, o.rolloutMoves.length);
          for (let i = 0; i < cnt; i++) {
            const rm = o.rolloutMoves[i];
            const cx = x + (rm.cell % 3 + 0.5) * cs;
            const cy = y + (Math.floor(rm.cell / 3) + 0.5) * cs;
            const isNewest = o.isSimulating && i === cnt - 1;
            const dotR = isNewest ? cs * (0.28 + 0.08 * Math.sin(pulseClock * 16)) : cs * 0.20;
            ctx.beginPath();
            ctx.arc(cx, cy, dotR, 0, Math.PI * 2);
            ctx.fillStyle = isNewest
              ? hexToRgba(P.goldLight, 0.34)
              : hexToRgba(P.goldLight, 0.15);
            ctx.fill();
            if (isNewest) {
              ctx.strokeStyle = P.goldLight;
              ctx.lineWidth = 1.2;
              ctx.stroke();
            }
            const symColor = isNewest ? P.gold : (rm.player === HUMAN ? hexToRgba(P.brand, 0.72) : hexToRgba(P.teal, 0.72));
            if (rm.player === HUMAN) drawX(ctx, cx, cy, cs * 0.15, symColor, Math.max(1.1, lw * 0.72), 1);
            else drawO(ctx, cx, cy, cs * 0.16, symColor, Math.max(1.1, lw * 0.72), 1);
          }
        }

        // 终局连线
        if (o.winLine && o.showWinLine) {
          const a = o.winLine[0], b = o.winLine[2];
          ctx.save();
          ctx.strokeStyle = o.winner === HUMAN ? hexToRgba(P.brand, 0.65) : hexToRgba(P.teal, 0.65);
          ctx.lineWidth = Math.max(1.8, cs * 0.12);
          ctx.lineCap = "round";
          ctx.beginPath();
          ctx.moveTo(x + (a % 3 + 0.5) * cs, y + (Math.floor(a / 3) + 0.5) * cs);
          ctx.lineTo(x + (b % 3 + 0.5) * cs, y + (Math.floor(b / 3) + 0.5) * cs);
          ctx.stroke();
          ctx.restore();
        }

        ctx.restore();
      }

      /* ---------- 绘制左侧 3×3 棋盘 ---------- */
      function renderLeftBoard(ctx, L) {
        const bx = L.boardX, by = L.boardY, bs = L.boardSize, cs = L.cellSize;
        const headerY = L.pad + 4;

        // 标题状态行
        ctx.save();
        let statusText = "轮到人类执 X 落子";
        let statusColor = P.brand;
        if (gameResult) {
          if (gameResult.winner === HUMAN) { statusText = "人类 (X) 获胜"; statusColor = P.brand; }
          else if (gameResult.winner === AI) { statusText = "MCTS (O) 获胜"; statusColor = P.teal; }
          else { statusText = "本局和棋"; statusColor = P.gold; }
        } else if (treeMode === "ai-thinking") {
          const rv = treeRoot ? dispVisits(treeRoot) : 0;
          statusText = "MCTS (O) 搜索中 · " + rv + " / " + aiTargetSims;
          statusColor = P.teal;
        }

        const dotR = L.compact ? 4.5 : 5.5;
        ctx.beginPath();
        ctx.arc(L.leftX + dotR, headerY + 11, dotR, 0, Math.PI * 2);
        ctx.fillStyle = statusColor;
        ctx.fill();
        if (treeMode === "ai-thinking") {
          ctx.beginPath();
          ctx.arc(L.leftX + dotR, headerY + 11, dotR + 3 + 2 * Math.sin(pulseClock * 8), 0, Math.PI * 2);
          ctx.strokeStyle = hexToRgba(P.tealLight, 0.45);
          ctx.lineWidth = 1.5;
          ctx.stroke();
        }

        ctx.font = "700 " + (L.compact ? 14.5 : 16.5) + "px " + FONT_SANS;
        ctx.fillStyle = P.navy;
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText(statusText, L.leftX + dotR * 2 + 8, headerY + 11);

        // 右上角比分统计（简洁无框）
        ctx.font = "600 " + (L.compact ? 11.5 : 12.5) + "px " + FONT_MONO;
        ctx.fillStyle = P.subtle;
        ctx.textAlign = "right";
        ctx.fillText("人 " + score.human + " · 和 " + score.draw + " · 机 " + score.ai, L.splitX - L.pad * 0.9, headerY + 11);

        // 副说明行（说明格内数值的视角）
        let subText = "";
        if (gameResult) {
          subText = "点击“重新开局”再来一局，或悬停右侧树节点复盘";
        } else if (treeMode === "preview") {
          subText = "格内为 X 视角开局 MCTS 评估，点击空格先手落子";
        } else if (treeMode === "ai-thinking") {
          subText = "实时展示 O 视角访问量 N、胜率 W/N 与 UCB1";
        } else if (treeMode === "ai-done") {
          subText = "空格保留上一步 O 视角评估（已落 " + (lastAIChosenMove >= 0 ? CELL_NAMES[lastAIChosenMove] : "") + "）";
        } else {
          subText = "格内为当前局面 X 视角评估，点击空格落子 X";
        }
        ctx.font = "500 " + (L.compact ? 11.0 : 12.0) + "px " + FONT_SANS;
        ctx.fillStyle = P.subtle;
        ctx.textAlign = "left";
        ctx.fillText(subText, L.leftX, headerY + (L.compact ? 30 : 34), L.leftW);

        // 坐标刻度 A B C / 1 2 3
        ctx.font = "600 " + (L.compact ? 11 : 12) + "px " + FONT_MONO;
        ctx.fillStyle = "#94A3B8";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        for (let i = 0; i < 3; i++) {
          ctx.fillText(COLS[i], bx + (i + 0.5) * cs, by - (L.compact ? 10 : 12));
          ctx.fillText(ROWS[i], bx - (L.compact ? 12 : 14), by + (i + 0.5) * cs);
        }

        // 棋盘底板（极淡阴影，纯白底）
        ctx.save();
        ctx.shadowColor = "rgba(15, 23, 42, 0.065)";
        ctx.shadowBlur = 18;
        ctx.shadowOffsetY = 6;
        rrPath(ctx, bx, by, bs, bs, 14);
        ctx.fillStyle = P.white;
        ctx.fill();
        ctx.restore();

        // 预计算根节点深度-1 统计
        const rootVisits = treeRoot ? dispVisits(treeRoot) : 0;
        const rootPlayer = treeRoot ? treeRoot.playerToMove : HUMAN;
        const rootAccent = rootPlayer === HUMAN ? P.brand : P.teal;
        const d1ByMove = Array(9).fill(null);
        let maxD1N = 1;
        if (treeRoot) {
          for (let i = 0; i < treeRoot.children.length; i++) {
            const ch = treeRoot.children[i];
            if (!isNodeVisibleInAnim(ch)) continue;
            d1ByMove[ch.move] = ch;
            const n = dispVisits(ch);
            if (n > maxD1N) maxD1N = n;
          }
        }
        const bestD1 = treeRoot ? pickRobustChild(treeRoot, dispVisits, dispWins) : null;

        // 跨视图高亮目标（来自悬停树节点）
        const hoveredD1Anc = hoveredNode ? depth1Ancestor(hoveredNode) : null;
        const hoverTreeMoveD1 = hoveredD1Anc ? hoveredD1Anc.move : -1;
        const hoverTreeMoveExact = hoveredNode && hoveredNode.depth >= 1 ? hoveredNode.move : -1;

        // 当前动画轨迹的深度-1 格
        const activeD1Move = (anim && anim.active && anim.trace && anim.trace.path.length > 1)
          ? anim.trace.path[1].move
          : -1;
        const activePhaseColor = (anim && anim.active) ? PHASE_META[anim.phase].light : null;

        // 裁切至棋盘圆角内绘制各格热力与数值
        ctx.save();
        rrPath(ctx, bx, by, bs, bs, 14);
        ctx.clip();

        for (let idx = 0; idx < 9; idx++) {
          const col = idx % 3;
          const row = Math.floor(idx / 3);
          const cx0 = bx + col * cs;
          const cy0 = by + row * cs;
          const piece = board[idx];
          const ch = d1ByMove[idx];
          const isHoverBoard = hoveredCell === idx;
          const isHoverFromTree = hoverTreeMoveD1 === idx || hoverTreeMoveExact === idx;
          const isClickable = !gameResult && turn === HUMAN && treeMode !== "ai-thinking" && piece === EMPTY;

          if (piece === EMPTY) {
            if (ch) {
              const n = dispVisits(ch);
              const w = dispWins(ch);
              const wr = n > 0 ? w / n : 0.5;
              const rgb = winRateRGB(wr);
              const starved = isStarvedNode(ch);

              // 半透明热力底色：色相表示胜率，透明度随 sqrt(N/N_max) 增强
              if (n > 0) {
                const alpha = starved ? 0.05 : (0.065 + 0.21 * Math.sqrt(n / maxD1N));
                ctx.fillStyle = rgbStr(rgb, alpha);
                ctx.fillRect(cx0, cy0, cs, cs);
              } else {
                ctx.fillStyle = "#F8FAFC";
                ctx.fillRect(cx0, cy0, cs, cs);
              }

              // 悬停时的浅色虚影 X 提示可落子
              if (isHoverBoard && isClickable) {
                drawX(ctx, cx0 + cs * 0.5, cy0 + cs * 0.5, cs * 0.27, hexToRgba(P.brand, 0.14), Math.max(4, cs * 0.058), 1);
              }

              // 格内紧凑指标：胜率% + 双微条 + N 与 UCB1
              const padIn = clamp(cs * 0.10, 8, 16);
              const barW = cs - padIn * 2;
              const ucb = computeUCB(ch, rootVisits, params.c, n, w);

              if (n > 0) {
                // 胜率主数值
                const wrPct = Math.round(wr * 100) + "%";
                const wrFs = clamp(Math.round(cs * 0.22), 16, 30);
                ctx.font = "700 " + wrFs + "px " + FONT_MONO;
                ctx.fillStyle = starved ? P.subtle : rgbStr(rgb, 0.96);
                ctx.textAlign = "center";
                ctx.textBaseline = "middle";
                ctx.fillText(wrPct, cx0 + cs * 0.5, cy0 + cs * 0.40);

                // 胜率微条（含 50% 刻度线）
                const barY = cy0 + cs * 0.57;
                const barH = clamp(cs * 0.044, 4, 6);
                rrPath(ctx, cx0 + padIn, barY, barW, barH, barH * 0.5);
                ctx.fillStyle = "rgba(15, 23, 42, 0.09)";
                ctx.fill();
                if (wr > 0.005) {
                  rrPath(ctx, cx0 + padIn, barY, Math.max(barH, barW * wr), barH, barH * 0.5);
                  ctx.fillStyle = starved ? "#94A3B8" : rgbStr(rgb, 0.88);
                  ctx.fill();
                }
                // 50% 中线刻度
                ctx.fillStyle = "rgba(15, 23, 42, 0.35)";
                ctx.fillRect(cx0 + padIn + barW * 0.5 - 0.5, barY - 1.2, 1, barH + 2.4);

                // 访问占比微条
                const vBarY = barY + barH + 3.5;
                const vBarH = clamp(cs * 0.024, 2.2, 3.5);
                rrPath(ctx, cx0 + padIn, vBarY, barW, vBarH, vBarH * 0.5);
                ctx.fillStyle = "rgba(15, 23, 42, 0.06)";
                ctx.fill();
                rrPath(ctx, cx0 + padIn, vBarY, Math.max(vBarH, barW * (n / maxD1N)), vBarH, vBarH * 0.5);
                ctx.fillStyle = starved ? "#CBD5E1" : hexToRgba(rootAccent, 0.72);
                ctx.fill();

                // 底行：N 与 UCB1
                const metaFs = clamp(Math.round(cs * 0.098), 9.5, 13.0);
                const metaY = cy0 + cs * 0.81;
                ctx.font = "600 " + metaFs + "px " + FONT_MONO;
                ctx.fillStyle = P.slate;
                ctx.textAlign = "left";
                ctx.fillText("N=" + n, cx0 + padIn, metaY);

                const uStr = isFinite(ucb.total)
                  ? ((cs >= 122 ? "U=" : "U") + ucb.total.toFixed(2))
                  : "U=∞";
                ctx.fillStyle = P.subtle;
                ctx.textAlign = "right";
                ctx.fillText(uStr, cx0 + cs - padIn, metaY);
              } else {
                ctx.font = "500 " + clamp(Math.round(cs * 0.11), 10, 13) + "px " + FONT_SANS;
                ctx.fillStyle = "#94A3B8";
                ctx.textAlign = "center";
                ctx.textBaseline = "middle";
                ctx.fillText("待扩展", cx0 + cs * 0.5, cy0 + cs * 0.45);
                ctx.font = "500 " + clamp(Math.round(cs * 0.095), 9, 12) + "px " + FONT_MONO;
                ctx.fillText(params.c > 0 ? "UCB=∞" : "N=0", cx0 + cs * 0.5, cy0 + cs * 0.62);
              }

              // 左上角极小标记：优 / 停滞 / 终局
              if (starved) {
                const tf = clamp(Math.round(cs * 0.088), 9, 11);
                ctx.font = "600 " + tf + "px " + FONT_SANS;
                ctx.fillStyle = P.gold;
                ctx.textAlign = "left";
                ctx.textBaseline = "top";
                ctx.fillText("停滞", cx0 + padIn * 0.8, cy0 + padIn * 0.65);
              } else if (bestD1 === ch && treeMode !== "ai-done") {
                const tf = clamp(Math.round(cs * 0.090), 9.5, 11.5);
                ctx.font = "700 " + tf + "px " + FONT_SANS;
                ctx.fillStyle = rootAccent;
                ctx.textAlign = "right";
                ctx.textBaseline = "top";
                ctx.fillText("优", cx0 + cs - padIn * 0.8, cy0 + padIn * 0.6);
              } else if (ch.terminal) {
                const tf = clamp(Math.round(cs * 0.085), 9, 11);
                ctx.font = "600 " + tf + "px " + FONT_SANS;
                ctx.fillStyle = ch.terminal.winner === rootPlayer ? P.green : (ch.terminal.winner === EMPTY ? P.gold : P.red);
                ctx.textAlign = "right";
                ctx.textBaseline = "top";
                ctx.fillText(ch.terminal.winner === rootPlayer ? "胜" : (ch.terminal.winner === EMPTY ? "和" : "负"), cx0 + cs - padIn * 0.8, cy0 + padIn * 0.6);
              }
            } else {
              // 尚未扩展的空格（例如单步模式 N = 0 或终局后）
              if (isHoverBoard && isClickable) {
                ctx.fillStyle = hexToRgba(P.brandLight, 0.05);
                ctx.fillRect(cx0, cy0, cs, cs);
                drawX(ctx, cx0 + cs * 0.5, cy0 + cs * 0.5, cs * 0.27, hexToRgba(P.brand, 0.22), Math.max(4, cs * 0.058), 1);
              } else if (treeMode === "ai-thinking" || treeMode === "human-eval") {
                ctx.font = "500 " + clamp(Math.round(cs * 0.10), 9.5, 12) + "px " + FONT_MONO;
                ctx.fillStyle = "#CBD5E1";
                ctx.textAlign = "center";
                ctx.textBaseline = "middle";
                ctx.fillText("N=0", cx0 + cs * 0.5, cy0 + cs * 0.5);
              }
            }
          } else {
            // 已落子格
            const isWinCell = gameResult && gameResult.line && gameResult.line.indexOf(idx) >= 0;
            const dimOthers = gameResult && gameResult.line && !isWinCell;
            if (isWinCell) {
              ctx.fillStyle = hexToRgba(piece === HUMAN ? P.brandLight : P.tealLight, 0.10);
              ctx.fillRect(cx0, cy0, cs, cs);
            } else if (idx === lastMove && !gameResult) {
              ctx.fillStyle = hexToRgba(piece === HUMAN ? P.brandLight : P.tealLight, 0.055);
              ctx.fillRect(cx0, cy0, cs, cs);
            }
            const cx = cx0 + cs * 0.5;
            const cy = cy0 + cs * 0.5;
            const lw = clamp(cs * 0.072, 5.5, 11.5);
            ctx.save();
            if (dimOthers) ctx.globalAlpha = 0.42;
            if (piece === HUMAN) {
              drawX(ctx, cx, cy, cs * 0.27, P.brand, lw, pieceAnim[idx]);
            } else {
              drawO(ctx, cx, cy, cs * 0.285, P.teal, lw, pieceAnim[idx]);
            }
            ctx.restore();

            // 若是 AI 刚落下的格，在底角保留其真实 N 与胜率，与右侧决策树 1-to-1 对齐
            if (treeMode === "ai-done" && idx === lastAIChosenMove && ch && dispVisits(ch) > 0) {
              const n = dispVisits(ch);
              const wr = Math.round((dispWins(ch) / n) * 100);
              ctx.font = "600 " + clamp(Math.round(cs * 0.088), 9, 11.5) + "px " + FONT_MONO;
              ctx.fillStyle = P.teal;
              ctx.textAlign = "center";
              ctx.textBaseline = "bottom";
              ctx.fillText("N=" + n + " · " + wr + "%", cx, cy0 + cs - clamp(cs * 0.05, 4, 8));
            }
          }

          // 单元格内框线：活跃 MCTS 阶段 / 悬停跨视图联动 / 停滞虚线
          const inset = 2.5;
          if (ch && piece === EMPTY && isStarvedNode(ch) && !isHoverBoard && !isHoverFromTree) {
            ctx.save();
            ctx.setLineDash([4, 3]);
            ctx.strokeStyle = "rgba(148, 163, 184, 0.75)";
            ctx.lineWidth = 1.2;
            ctx.strokeRect(cx0 + inset + 1, cy0 + inset + 1, cs - (inset + 1) * 2, cs - (inset + 1) * 2);
            ctx.restore();
          }

          if (ch && piece === EMPTY && bestD1 === ch && treeMode !== "ai-done" && !isHoverBoard && !isHoverFromTree) {
            ctx.strokeStyle = hexToRgba(rootAccent, 0.55);
            ctx.lineWidth = 1.8;
            ctx.strokeRect(cx0 + inset, cy0 + inset, cs - inset * 2, cs - inset * 2);
          }

          if (activeD1Move === idx && activePhaseColor) {
            ctx.save();
            ctx.strokeStyle = activePhaseColor;
            ctx.lineWidth = 2.6;
            ctx.strokeRect(cx0 + inset, cy0 + inset, cs - inset * 2, cs - inset * 2);
            ctx.restore();
          }

          if ((isHoverBoard && (isClickable || ch)) || isHoverFromTree) {
            ctx.save();
            const isExactDeep = hoverTreeMoveExact === idx && hoveredNode && hoveredNode.depth >= 2;
            ctx.strokeStyle = isExactDeep
              ? hexToRgba(hoveredNode.mover === HUMAN ? P.brand : P.teal, 0.82)
              : (isHoverBoard && isClickable ? P.brand : rootAccent);
            ctx.lineWidth = isExactDeep ? 2.2 : 2.8;
            if (isExactDeep) ctx.setLineDash([5, 3]);
            ctx.strokeRect(cx0 + inset, cy0 + inset, cs - inset * 2, cs - inset * 2);
            ctx.restore();
          }
        }

        // 内部主网格线
        ctx.strokeStyle = "#CBD5E1";
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        for (let i = 1; i <= 2; i++) {
          ctx.moveTo(bx + i * cs, by);
          ctx.lineTo(bx + i * cs, by + bs);
          ctx.moveTo(bx, by + i * cs);
          ctx.lineTo(bx + bs, by + i * cs);
        }
        ctx.stroke();

        ctx.restore(); // 结束棋盘圆角裁切

        // 棋盘外细边框
        rrPath(ctx, bx, by, bs, bs, 14);
        ctx.strokeStyle = "#CBD5E1";
        ctx.lineWidth = 1.5;
        ctx.stroke();

        // 终局发光连线
        if (gameResult && gameResult.line) {
          const a = gameResult.line[0], b = gameResult.line[2];
          const x0 = bx + (a % 3 + 0.5) * cs;
          const y0 = by + (Math.floor(a / 3) + 0.5) * cs;
          const x1 = bx + (b % 3 + 0.5) * cs;
          const y1 = by + (Math.floor(b / 3) + 0.5) * cs;
          const t = easeOutCubic(winLineAnim);
          const lx = lerp(x0, x1, t);
          const ly = lerp(y0, y1, t);
          const lineColor = gameResult.winner === HUMAN ? P.brand : P.teal;
          ctx.save();
          ctx.lineCap = "round";
          ctx.strokeStyle = hexToRgba(lineColor, 0.22);
          ctx.lineWidth = clamp(cs * 0.14, 12, 20);
          ctx.beginPath();
          ctx.moveTo(x0, y0);
          ctx.lineTo(lx, ly);
          ctx.stroke();

          ctx.strokeStyle = lineColor;
          ctx.lineWidth = clamp(cs * 0.055, 5, 8);
          ctx.beginPath();
          ctx.moveTo(x0, y0);
          ctx.lineTo(lx, ly);
          ctx.stroke();
          ctx.restore();
        }

        // 左侧底部图例 / 终局提示 / 跳过动画按钮
        const footY = by + bs + (L.compact ? 20 : 24);
        skipBtnRect = null;

        if (gameResult) {
          ctx.font = "600 " + (L.compact ? 11.5 : 12.5) + "px " + FONT_SANS;
          ctx.fillStyle = P.slate;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText("点击“重新开局”再来一局", bx + bs * 0.5, footY);
        } else {
          // 胜率渐变色带图例
          ctx.textBaseline = "middle";
          ctx.textAlign = "left";
          const fs = L.compact ? 10.5 : 11.5;
          ctx.font = "600 " + fs + "px " + FONT_SANS;
          ctx.fillStyle = P.brand;
          ctx.fillText("X 人类", bx, footY);
          ctx.fillStyle = P.teal;
          ctx.fillText("O 算法", bx + (L.compact ? 42 : 48), footY);

          const gX = bx + (L.compact ? 94 : 108);
          const gW = L.compact ? 58 : 74;
          const gH = 6;
          const grad = ctx.createLinearGradient(gX, 0, gX + gW, 0);
          grad.addColorStop(0, "rgb(185,28,28)");
          grad.addColorStop(0.5, "rgb(217,119,6)");
          grad.addColorStop(1, "rgb(21,128,61)");
          rrPath(ctx, gX, footY - gH * 0.5, gW, gH, 3);
          ctx.fillStyle = grad;
          ctx.fill();

          ctx.font = "500 " + (fs - 0.5) + "px " + FONT_SANS;
          ctx.fillStyle = P.subtle;
          ctx.fillText("胜率 W/N", gX + gW + 6, footY);

          // 慢速/正常推演时提供轻量“跳过动画”按钮
          if (treeMode === "ai-thinking" && !aiPendingCommit && aiTargetSims - aiSimsDone > 1) {
            const label = "跳过动画";
            ctx.font = "600 " + fs + "px " + FONT_SANS;
            const tw = ctx.measureText(label).width;
            const bw = tw + 14;
            const bh = 21;
            const rx = bx + bs - bw;
            const ry = footY - bh * 0.5;
            skipBtnRect = { x: rx, y: ry, w: bw, h: bh };
            rrPath(ctx, rx, ry, bw, bh, 5);
            ctx.fillStyle = hoveredSkip ? P.pale : "#F8FAFC";
            ctx.fill();
            ctx.strokeStyle = hoveredSkip ? P.brandLight : "#CBD5E1";
            ctx.lineWidth = 1;
            ctx.stroke();
            ctx.fillStyle = hoveredSkip ? P.brand : P.slate;
            ctx.textAlign = "center";
            ctx.fillText(label, rx + bw * 0.5, footY);
          }
        }

        ctx.restore();
      }

      /* ---------- 绘制右侧实时 UCT 搜索树 ---------- */
      function renderRightTree(ctx, L, dt) {
        ctx.save();
        const headerY = L.pad + 4;

        // 标题与副行（限制在宿主右上角 .rll-metrics 左侧）
        const titleMaxW = Math.max(120, L.w - (L.compact ? 336 : 368) - L.rightX);
        ctx.font = "700 " + (L.compact ? 14.5 : 16.5) + "px " + FONT_SANS;
        ctx.fillStyle = P.navy;
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText("实时 UCT 搜索树", L.rightX, headerY + 11, titleMaxW);

        const rootP = treeRoot ? treeRoot.playerToMove : HUMAN;
        const modeTag = treeMode === "ai-done" ? "上步决策树" : (treeMode === "ai-thinking" ? "推演中" : "当前评估树");
        ctx.font = "500 " + (L.compact ? 10.5 : 12.0) + "px " + FONT_SANS;
        ctx.fillStyle = P.subtle;
        const subRight = L.compact
          ? ("根：" + playerChar(rootP) + " 待落子 · 深度 " + treeStats.maxDepth)
          : ("根：" + playerChar(rootP) + " 待落子 · " + modeTag + " · 深度 " + treeStats.maxDepth);
        ctx.fillText(subRight, L.rightX, headerY + (L.compact ? 30 : 34), titleMaxW);

        const starvedCount = countStarvedBranches(treeRoot);
        if (starvedCount > 0) {
          ctx.font = "600 " + (L.compact ? 10.5 : 11.5) + "px " + FONT_SANS;
          ctx.fillStyle = P.gold;
          ctx.fillText("c = 0.0：" + starvedCount + " 个分支停滞在 N = 1", L.rightX, headerY + (L.compact ? 47 : 52));
        }

        // 层级细引导线与 d=0..3 标签
        const layerPlayers = [
          "d=0 根",
          "d=1 " + playerChar(rootP),
          "d=2 " + playerChar(otherPlayer(rootP)),
          "d=3 " + playerChar(rootP)
        ];
        const vis = buildVisibleTree(L);
        const targets = layoutTreeTargets(L, vis);

        for (let d = 0; d < 4; d++) {
          const ly = L.depthY[d];
          const hasAny = vis.layers[d].length > 0;
          ctx.strokeStyle = hasAny ? "rgba(226, 232, 240, 0.72)" : "rgba(226, 232, 240, 0.35)";
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(L.treeLeft - 4, ly);
          ctx.lineTo(d === 0 ? L.miniX - 10 : L.treeRight, ly);
          ctx.stroke();

          ctx.font = "600 " + (L.compact ? 9.5 : 10.5) + "px " + FONT_MONO;
          ctx.fillStyle = hasAny ? "#94A3B8" : "#CBD5E1";
          ctx.textAlign = "left";
          ctx.textBaseline = "middle";
          ctx.fillText(layerPlayers[d], L.rightX, ly);
        }

        // 更新节点平滑坐标
        const damp = snapNextLayout ? 1 : (1 - Math.exp(-15 * Math.max(dt, 0.008)));
        const flatVisible = [];
        for (let d = 0; d < 4; d++) {
          for (let i = 0; i < vis.layers[d].length; i++) {
            const nd = vis.layers[d][i];
            const tgt = targets.get(nd);
            let st = nodePos.get(nd);
            if (!st) {
              const pSt = nd.parent ? nodePos.get(nd.parent) : null;
              st = {
                x: pSt && !snapNextLayout ? pSt.x : tgt.tx,
                y: pSt && !snapNextLayout ? pSt.y : tgt.ty,
                r: snapNextLayout ? tgt.tr : 2,
                alpha: snapNextLayout ? 1 : 0.05
              };
              nodePos.set(nd, st);
            } else {
              st.x = lerp(st.x, tgt.tx, damp);
              st.y = lerp(st.y, tgt.ty, damp);
              st.r = lerp(st.r, tgt.tr, damp);
              st.alpha = lerp(st.alpha, 1, damp);
            }
            flatVisible.push({ node: nd, x: st.x, y: st.y, r: st.r, alpha: st.alpha, depth: d });
          }
        }
        snapNextLayout = false;
        renderedNodes = flatVisible;

        const bestD1 = treeRoot ? pickRobustChild(treeRoot, dispVisits, dispWins) : null;
        const activeTrace = anim ? anim.trace : lastTrace;
        const isAnimActive = !!(anim && anim.active && activeTrace);
        const activePhase = isAnimActive ? anim.phase : -1;
        const activePhaseT = isAnimActive ? anim.phaseT : 1;

        // 活跃路径上的边集合（按可见最深节点截取至 depth <= 3）
        const activePathVis = [];
        if (activeTrace && activeTrace.path) {
          for (let i = 0; i < activeTrace.path.length; i++) {
            const nd = activeTrace.path[i];
            if (nd.depth <= 3 && isNodeVisibleInAnim(nd) && targets.has(nd)) {
              activePathVis.push(nd);
            }
          }
        }
        const activeEdgeSet = new Set();
        for (let i = 0; i < activePathVis.length - 1; i++) {
          activeEdgeSet.add(activePathVis[i].id + "->" + activePathVis[i + 1].id);
        }

        // 1. 绘制基础树边（线宽 ∝ 访问占比 N_child / N_parent）
        for (let i = 0; i < flatVisible.length; i++) {
          const item = flatVisible[i];
          const nd = item.node;
          if (!nd.parent) continue;
          const pSt = nodePos.get(nd.parent);
          if (!pSt) continue;

          const pn = Math.max(1, dispVisits(nd.parent));
          const cn = dispVisits(nd);
          const share = cn / pn;
          const baseLW = clamp(0.9 + 6.4 * share, 0.9, 7.6);
          const cyMid = (pSt.y + item.y) * 0.5;

          const isHoverEdge = (hoveredNode && isOnAncestorChain(nd, hoveredNode))
            || (hoveredCell >= 0 && nd.depth === 1 && nd.move === hoveredCell);
          const isChosenAI = treeMode === "ai-done" && nd.depth === 1 && nd.move === lastAIChosenMove;
          const isActiveEdge = activeEdgeSet.has(nd.parent.id + "->" + nd.id);

          ctx.save();
          ctx.globalAlpha = item.alpha;
          ctx.lineCap = "round";
          ctx.beginPath();
          ctx.moveTo(pSt.x, pSt.y);
          ctx.bezierCurveTo(pSt.x, cyMid, item.x, cyMid, item.x, item.y);

          if (isHoverEdge) {
            ctx.strokeStyle = nd.mover === HUMAN ? P.brand : P.teal;
            ctx.lineWidth = Math.max(baseLW + 1.2, 2.8);
          } else if (isChosenAI) {
            ctx.strokeStyle = P.teal;
            ctx.lineWidth = Math.max(baseLW + 0.8, 3.0);
          } else if (isActiveEdge && isAnimActive) {
            ctx.strokeStyle = hexToRgba(PHASE_META[activePhase].light, 0.30);
            ctx.lineWidth = Math.max(baseLW + 1.0, 2.4);
          } else if (isActiveEdge && !isAnimActive) {
            ctx.strokeStyle = hexToRgba(P.slate, 0.42);
            ctx.lineWidth = Math.max(baseLW, 2.0);
          } else {
            const accent = nd.mover === HUMAN ? P.brandLight : P.tealLight;
            ctx.strokeStyle = share > 0.14
              ? hexToRgba(accent, 0.24 + 0.36 * Math.min(1, share * 1.4))
              : "rgba(148, 163, 184, 0.42)";
            ctx.lineWidth = baseLW;
          }
          ctx.stroke();
          ctx.restore();
        }

        // 2. 绘制活跃 MCTS 阶段的动态轨迹脉冲
        if (isAnimActive && activePathVis.length >= 2) {
          const segCount = activePathVis.length - 1;
          const pMeta = PHASE_META[activePhase];
          ctx.save();
          ctx.lineCap = "round";

          if (activePhase === 0) {
            // 选择：蓝色光束自根向下推进
            const totalProg = easeInOutQuad(activePhaseT) * segCount;
            for (let s = 0; s < segCount; s++) {
              const a = nodePos.get(activePathVis[s]);
              const b = nodePos.get(activePathVis[s + 1]);
              if (!a || !b) continue;
              const segP = clamp(totalProg - s, 0, 1);
              if (segP <= 0) break;
              const cm = (a.y + b.y) * 0.5;
              ctx.strokeStyle = hexToRgba(pMeta.light, 0.28);
              ctx.lineWidth = 7.5;
              drawPartialCubic(ctx, a.x, a.y, a.x, cm, b.x, cm, b.x, b.y, segP, 16);
              ctx.strokeStyle = pMeta.color;
              ctx.lineWidth = 3.0;
              drawPartialCubic(ctx, a.x, a.y, a.x, cm, b.x, cm, b.x, b.y, segP, 16);
              if (segP < 1 || s === segCount - 1) {
                const pt = cubicPoint(a.x, a.y, a.x, cm, b.x, cm, b.x, b.y, segP);
                ctx.beginPath();
                ctx.arc(pt.x, pt.y, 4.6, 0, Math.PI * 2);
                ctx.fillStyle = pMeta.color;
                ctx.fill();
              }
            }
          } else if (activePhase === 1 || activePhase === 2) {
            // 扩展 / 模拟：整条选定路径保持清晰亮色
            for (let s = 0; s < segCount; s++) {
              const a = nodePos.get(activePathVis[s]);
              const b = nodePos.get(activePathVis[s + 1]);
              if (!a || !b) continue;
              const cm = (a.y + b.y) * 0.5;
              const isNewEdge = activePhase === 1 && activeTrace.expanded && activePathVis[s + 1] === activeTrace.expanded;
              ctx.strokeStyle = isNewEdge ? P.teal : hexToRgba(pMeta.color, 0.72);
              ctx.lineWidth = isNewEdge ? 3.2 : 2.2;
              drawPartialCubic(ctx, a.x, a.y, a.x, cm, b.x, cm, b.x, b.y, isNewEdge ? easeOutCubic(activePhaseT) : 1, 16);
            }
          } else if (activePhase === 3) {
            // 回传：绿色脉冲自叶节点向上流回根部
            const totalProg = easeInOutQuad(activePhaseT) * segCount;
            for (let k = 0; k < segCount; k++) {
              const s = segCount - 1 - k;
              const a = nodePos.get(activePathVis[s + 1]); // 下（起点）
              const b = nodePos.get(activePathVis[s]);     // 上（终点）
              if (!a || !b) continue;
              const segP = clamp(totalProg - k, 0, 1);
              if (segP <= 0) break;
              const cm = (a.y + b.y) * 0.5;
              ctx.strokeStyle = hexToRgba(P.greenLight, 0.30);
              ctx.lineWidth = 7.5;
              drawPartialCubic(ctx, a.x, a.y, a.x, cm, b.x, cm, b.x, b.y, segP, 16);
              ctx.strokeStyle = P.green;
              ctx.lineWidth = 3.0;
              drawPartialCubic(ctx, a.x, a.y, a.x, cm, b.x, cm, b.x, b.y, segP, 16);
              if (segP < 1 || k === segCount - 1) {
                const pt = cubicPoint(a.x, a.y, a.x, cm, b.x, cm, b.x, b.y, segP);
                ctx.beginPath();
                ctx.arc(pt.x, pt.y, 4.8, 0, Math.PI * 2);
                ctx.fillStyle = P.green;
                ctx.fill();
              }
            }
          }
          ctx.restore();
        }

        // 模拟阶段：从当前叶节点向右上角 Rollout 小棋盘连一条琥珀虚线
        if (isAnimActive && activePhase === 2 && activePathVis.length > 0) {
          const leafNd = activePathVis[activePathVis.length - 1];
          const lSt = nodePos.get(leafNd);
          if (lSt) {
            const tx = L.miniX;
            const ty = L.miniY + L.miniSize * 0.5;
            const cx0 = lerp(lSt.x, tx, 0.55);
            const cy0 = lSt.y - 24;
            const cx1 = tx - 26;
            const cy1 = ty;
            ctx.save();
            ctx.setLineDash([4, 4]);
            ctx.lineDashOffset = -pulseClock * 28;
            ctx.strokeStyle = hexToRgba(P.goldLight, 0.72);
            ctx.lineWidth = 1.6;
            ctx.beginPath();
            ctx.moveTo(lSt.x, lSt.y);
            ctx.bezierCurveTo(cx0, cy0, cx1, cy1, tx, ty);
            ctx.stroke();
            const spark = cubicPoint(lSt.x, lSt.y, cx0, cy0, cx1, cy1, tx, ty, (activePhaseT * 1.4) % 1);
            ctx.setLineDash([]);
            ctx.beginPath();
            ctx.arc(spark.x, spark.y, 3.2, 0, Math.PI * 2);
            ctx.fillStyle = P.goldLight;
            ctx.fill();
            ctx.restore();
          }
        }

        // 3. 绘制所有可见节点
        const backpropReach = getBackpropReachedIndex();
        for (let i = 0; i < flatVisible.length; i++) {
          const item = flatVisible[i];
          const nd = item.node;
          const x = item.x, y = item.y, r = item.r;
          const n = dispVisits(nd);
          const w = dispWins(nd);
          const wr = n > 0 ? w / n : 0.5;
          const rgb = winRateRGB(wr);

          const isRoot = nd.depth === 0;
          const isHovered = hoveredNode === nd || (hoveredCell >= 0 && nd.depth === 1 && nd.move === hoveredCell);
          const isBest = bestD1 === nd && treeMode !== "ai-done";
          const isChosen = treeMode === "ai-done" && nd.depth === 1 && nd.move === lastAIChosenMove;
          const isStarved = isStarvedNode(nd);
          const isExpandedNow = isAnimActive && activePhase === 1 && activeTrace.expanded === nd;
          const isBackpropPulse = isAnimActive && activePhase === 3 && activePathVis.indexOf(nd) >= backpropReach && activePathVis.indexOf(nd) >= 0;
          const isOnActivePath = isAnimActive && activePathVis.indexOf(nd) >= 0;

          ctx.save();
          ctx.globalAlpha = item.alpha;

          // 新扩展节点波纹
          if (isExpandedNow) {
            const rr = r + 14 * easeOutCubic(activePhaseT);
            ctx.beginPath();
            ctx.arc(x, y, rr, 0, Math.PI * 2);
            ctx.strokeStyle = hexToRgba(P.tealLight, 0.72 * (1 - activePhaseT));
            ctx.lineWidth = 2.4;
            ctx.stroke();
          }

          // 回传到达微脉冲
          if (isBackpropPulse) {
            ctx.beginPath();
            ctx.arc(x, y, r + 4.5, 0, Math.PI * 2);
            ctx.fillStyle = hexToRgba(P.greenLight, 0.16);
            ctx.fill();
          }

          // 悬停或选中外晕
          if (isHovered || isChosen) {
            ctx.beginPath();
            ctx.arc(x, y, r + 4.5, 0, Math.PI * 2);
            ctx.fillStyle = hexToRgba(nd.mover === HUMAN ? P.brandLight : P.tealLight, 0.16);
            ctx.fill();
          }

          // 节点纯白底圆
          if (isRoot || isHovered || isBest || isChosen) {
            ctx.save();
            ctx.shadowColor = "rgba(15, 23, 42, 0.10)";
            ctx.shadowBlur = 8;
            ctx.shadowOffsetY = 2;
            ctx.beginPath();
            ctx.arc(x, y, r, 0, Math.PI * 2);
            ctx.fillStyle = P.white;
            ctx.fill();
            ctx.restore();
          } else {
            ctx.beginPath();
            ctx.arc(x, y, r, 0, Math.PI * 2);
            ctx.fillStyle = P.white;
            ctx.fill();
          }

          // 外环（轨道 + 胜率 W/N 弧线）
          const ringW = isRoot ? 3.2 : (nd.depth === 1 ? clamp(r * 0.17, 2.2, 3.8) : clamp(r * 0.18, 1.8, 3.0));
          ctx.beginPath();
          ctx.arc(x, y, r - ringW * 0.5, 0, Math.PI * 2);
          ctx.strokeStyle = isStarved ? "#CBD5E1" : "#E2E8F0";
          ctx.lineWidth = ringW;
          if (isStarved) ctx.setLineDash([3, 2.5]);
          ctx.stroke();
          ctx.setLineDash([]);

          if (n > 0) {
            ctx.beginPath();
            ctx.arc(x, y, r - ringW * 0.5, -Math.PI * 0.5, -Math.PI * 0.5 + Math.PI * 2 * clamp(wr, 0.03, 1));
            ctx.strokeStyle = isStarved ? "#94A3B8" : rgbStr(rgb, 0.95);
            ctx.lineWidth = ringW;
            ctx.lineCap = "round";
            ctx.stroke();
          }

          // 终局节点双外细环提示
          if (nd.terminal && !isRoot) {
            const tc = nd.terminal.winner === EMPTY ? P.gold : (nd.terminal.winner === nd.mover ? P.green : P.red);
            ctx.beginPath();
            ctx.arc(x, y, r + 2.2, 0, Math.PI * 2);
            ctx.strokeStyle = hexToRgba(tc, 0.65);
            ctx.lineWidth = 1.1;
            ctx.stroke();
          }

          // 活跃/悬停细外圈
          if (isHovered) {
            ctx.beginPath();
            ctx.arc(x, y, r + 1.5, 0, Math.PI * 2);
            ctx.strokeStyle = nd.mover === HUMAN ? P.brand : P.teal;
            ctx.lineWidth = 1.8;
            ctx.stroke();
          } else if (isOnActivePath && !isRoot && activePhase >= 0) {
            ctx.beginPath();
            ctx.arc(x, y, r + 1.3, 0, Math.PI * 2);
            ctx.strokeStyle = hexToRgba(PHASE_META[activePhase].color, 0.68);
            ctx.lineWidth = 1.4;
            ctx.stroke();
          }

          // 节点内部文字
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          const moverColor = nd.mover === HUMAN ? P.brand : P.teal;

          if (isRoot) {
            const pCol = nd.playerToMove === HUMAN ? P.brand : P.teal;
            ctx.font = "800 " + Math.round(r * 0.48) + "px " + FONT_MONO;
            ctx.fillStyle = pCol;
            ctx.fillText(playerChar(nd.playerToMove), x, y - r * 0.22);
            ctx.font = "600 " + Math.round(r * 0.36) + "px " + FONT_MONO;
            ctx.fillStyle = P.slate;
            ctx.fillText("N=" + n, x, y + r * 0.30);

            if (nd.untried.length > 0 && L.miniX - (x + r + 10) >= 54) {
              ctx.font = "500 10px " + FONT_SANS;
              ctx.fillStyle = "#94A3B8";
              ctx.textAlign = "left";
              ctx.fillText("+" + nd.untried.length + " 待扩展", x + r + 8, y);
            }
          } else if (nd.depth === 1) {
            const coord = CELL_NAMES[nd.move];
            if (r >= 15.5) {
              ctx.font = "700 " + clamp(Math.round(r * 0.48), 9.5, 13) + "px " + FONT_MONO;
              ctx.fillStyle = isStarved ? P.subtle : moverColor;
              ctx.fillText(coord, x, y - r * 0.22);
              ctx.font = "600 " + clamp(Math.round(r * 0.39), 8.5, 11) + "px " + FONT_MONO;
              ctx.fillStyle = P.slate;
              ctx.fillText(String(n), x, y + r * 0.32);
            } else {
              ctx.font = "700 " + clamp(Math.round(r * 0.72), 8.5, 10.5) + "px " + FONT_MONO;
              ctx.fillStyle = isStarved ? P.subtle : moverColor;
              ctx.fillText(coord, x, y + 0.5);
            }

            // 节点下方紧凑胜率/次数标签
            ctx.font = "600 " + (L.compact ? 8.5 : 9.5) + "px " + FONT_MONO;
            ctx.fillStyle = isStarved ? "#94A3B8" : rgbStr(rgb, 0.92);
            ctx.fillText(n > 0 ? (Math.round(wr * 100) + "%") : "—", x, y + r + 8.5);

            // 节点上方极小“已落”/“优”标记
            if (isChosen) {
              ctx.font = "700 " + (L.compact ? 9 : 10) + "px " + FONT_SANS;
              ctx.fillStyle = P.teal;
              ctx.fillText("已落", x, y - r - 8);
            } else if (isBest) {
              ctx.font = "700 " + (L.compact ? 9 : 10) + "px " + FONT_SANS;
              ctx.fillStyle = moverColor;
              ctx.fillText("优", x, y - r - 8);
            }
          } else {
            // 深度 2 与 3
            if (r >= 9.2) {
              ctx.font = "700 " + clamp(Math.round(r * 0.68), 7.5, 10.5) + "px " + FONT_MONO;
              ctx.fillStyle = moverColor;
              ctx.fillText(CELL_NAMES[nd.move], x, y + 0.5);
            } else if (r >= 6.5) {
              ctx.beginPath();
              ctx.arc(x, y, 2.2, 0, Math.PI * 2);
              ctx.fillStyle = moverColor;
              ctx.fill();
            }
          }

          // 折叠子节点数量小注记（+m）
          const hidden = vis.hiddenCounts.get(nd);
          if (hidden > 0) {
            ctx.font = "600 8.5px " + FONT_MONO;
            ctx.fillStyle = "#94A3B8";
            ctx.textAlign = "center";
            ctx.fillText("+" + hidden, x, y + r + (nd.depth === 1 ? 18 : 8.5));
          }

          // 回传阶段向上浮动的得分微标记（+1 / +0.5 / 0）
          if (isBackpropPulse && isDeferredActive()) {
            const idxInPath = activePathVis.indexOf(nd);
            if (idxInPath === Math.max(0, Math.min(activePathVis.length - 1, backpropReach))) {
              const delta = activeTrace.winner === EMPTY ? "+0.5" : (activeTrace.winner === nd.mover ? "+1" : "+0");
              ctx.font = "700 9.5px " + FONT_MONO;
              ctx.fillStyle = delta === "+1" ? P.green : (delta === "+0.5" ? P.gold : P.red);
              ctx.textAlign = "left";
              ctx.fillText(delta, x + r + 4, y - 4);
            }
          }

          ctx.restore();
        }

        // 若当前活跃轨迹被截断在深度 3 之上（depth > 3），在 d=3 尾节点旁注记
        if (isAnimActive && activeTrace.path.length > 4 && activePathVis.length === 4) {
          const tail = nodePos.get(activePathVis[3]);
          if (tail) {
            ctx.font = "600 9px " + FONT_MONO;
            ctx.fillStyle = PHASE_META[activePhase].color;
            ctx.textAlign = "center";
            ctx.fillText("↓ d=" + (activeTrace.path.length - 1), tail.x, tail.y + tail.r + 17);
          }
        }

        // 4. 右上角 Rollout 推演小棋盘
        renderRolloutMiniPanel(ctx, L, activeTrace, isAnimActive && activePhase === 2, isAnimActive ? activePhase : 3, activePhaseT);

        // 5. 底部四阶段图例与编码说明
        renderPhaseLegend(ctx, L, activeTrace, activePhase);

        ctx.restore();
      }

      function renderRolloutMiniPanel(ctx, L, trace, isSimPhase, activePhase, phaseT) {
        const mx = L.miniX, my = L.miniY, ms = L.miniSize;
        if (!trace) return;

        let shownMoves = trace.rolloutMoves.length;
        let showWin = true;
        if (activePhase === 0 || activePhase === 1) {
          shownMoves = 0;
          showWin = trace.rolloutMoves.length === 0;
        } else if (isSimPhase) {
          shownMoves = Math.ceil(clamp(phaseT, 0, 1) * trace.rolloutMoves.length);
          showWin = phaseT >= 0.88;
        }

        drawMiniBoard(ctx, mx, my, ms, trace.rolloutStartBoard, {
          borderColor: isSimPhase ? P.goldLight : "#CBD5E1",
          borderWidth: isSimPhase ? 2.0 : 1.0,
          rolloutMoves: trace.rolloutMoves,
          rolloutCount: shownMoves,
          isSimulating: isSimPhase,
          winLine: trace.winLine,
          winner: trace.winner,
          showWinLine: showWin
        });

        ctx.save();
        ctx.textAlign = "center";
        ctx.textBaseline = "top";
        ctx.font = "600 " + (L.compact ? 9.5 : 10.5) + "px " + FONT_SANS;
        let cap = "";
        let capCol = P.subtle;
        if (isSimPhase && !showWin) {
          cap = "随机模拟推演…";
          capCol = P.gold;
        } else if (activePhase === 0 || activePhase === 1) {
          cap = "等待模拟";
          capCol = "#94A3B8";
        } else if (trace.wasTerminal) {
          cap = trace.winner === EMPTY ? "终局：和棋" : ("终局：" + playerChar(trace.winner) + " 胜");
          capCol = trace.winner === EMPTY ? P.gold : (trace.winner === HUMAN ? P.brand : P.teal);
        } else {
          const rp = trace.rootPlayer;
          const rw = trace.winner === EMPTY ? "+0.5" : (trace.winner === rp ? "+1" : "0");
          cap = (trace.winner === EMPTY ? "和棋" : (playerChar(trace.winner) + " 胜")) + " (" + rw + ")";
          capCol = trace.winner === EMPTY ? P.gold : (trace.winner === rp ? P.green : P.red);
        }
        ctx.fillStyle = capCol;
        ctx.fillText(cap, mx + ms * 0.5, my + ms + 5);
        ctx.restore();
      }

      function renderPhaseLegend(ctx, L, trace, activePhase) {
        const y0 = L.legendY;
        const x0 = L.rightX;
        const w = L.rightW;
        ctx.save();

        // 顶部细分隔线
        ctx.strokeStyle = P.rule;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(x0, y0 - 4);
        ctx.lineTo(x0 + w, y0 - 4);
        ctx.stroke();

        // 四阶段横向指示条（选择 / 扩展 / 模拟 / 回传）
        const pillH = L.compact ? 22 : 24;
        const pillY = y0 + 2;
        const gap = L.compact ? 6 : 8;
        const pillW = Math.min(L.compact ? 68 : 78, (w - gap * 3) / 4);

        for (let i = 0; i < 4; i++) {
          const pm = PHASE_META[i];
          const px = x0 + i * (pillW + gap);
          const isAct = activePhase === i;
          rrPath(ctx, px, pillY, pillW, pillH, 5);
          ctx.fillStyle = isAct ? pm.pale : "#F8FAFC";
          ctx.fill();
          ctx.strokeStyle = isAct ? pm.color : "#E2E8F0";
          ctx.lineWidth = isAct ? 1.6 : 1;
          ctx.stroke();

          ctx.beginPath();
          ctx.arc(px + 11, pillY + pillH * 0.5, isAct ? 4.0 : 3.2, 0, Math.PI * 2);
          ctx.fillStyle = pm.color;
          ctx.fill();

          ctx.font = (isAct ? "700 " : "600 ") + (L.compact ? 10.5 : 11.5) + "px " + FONT_SANS;
          ctx.fillStyle = isAct ? pm.color : P.slate;
          ctx.textAlign = "left";
          ctx.textBaseline = "middle";
          ctx.fillText((i + 1) + " " + pm.label, px + 19, pillY + pillH * 0.5 + 0.5);
        }

        // 右侧单行实时步骤微述（空间充足时显示在四阶段右侧）
        const stripEnd = x0 + 4 * pillW + 3 * gap + 12;
        let desc = "";
        if (trace && activePhase >= 0) {
          const pathCoords = trace.path.slice(1, 5).map(n => CELL_NAMES[n.move]).join("→");
          if (activePhase === 0) desc = "沿最大 UCB1 下探：" + (pathCoords || "根");
          else if (activePhase === 1) desc = trace.expanded ? ("扩展 " + playerChar(trace.expanded.mover) + "·" + CELL_NAMES[trace.expanded.move]) : "抵达终局，无需扩展";
          else if (activePhase === 2) desc = trace.rolloutMoves.length > 0 ? ("随机模拟 " + trace.rolloutMoves.length + " 步至终局") : "直接读取终局胜负";
          else desc = "沿 " + (pathCoords || "根") + " 回传至根（" + (trace.winner === EMPTY ? "和棋" : (playerChar(trace.winner) + " 胜")) + "）";
        } else {
          desc = "半径 ∝ √N · 环色 = W/N · 线宽 ∝ 访问占比";
        }

        if (x0 + w - stripEnd >= 120) {
          ctx.font = "500 " + (L.compact ? 10.5 : 11.5) + "px " + FONT_SANS;
          ctx.fillStyle = activePhase >= 0 ? PHASE_META[activePhase].color : P.subtle;
          ctx.textAlign = "right";
          ctx.textBaseline = "middle";
          ctx.fillText(desc, x0 + w, pillY + pillH * 0.5 + 0.5, x0 + w - stripEnd);
        }

        // 底部视觉编码小注
        const encY = pillY + pillH + (L.compact ? 12 : 14);
        ctx.font = "500 " + (L.compact ? 10 : 11) + "px " + FONT_SANS;
        ctx.fillStyle = "#64748B";
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        const leftNote = (x0 + w - stripEnd < 120 && activePhase >= 0)
          ? desc
          : "半径 ∝ √N  ·  外环 = 落子方胜率 W/N  ·  线宽 ∝ 访问占比  ·  悬停节点查看棋局";
        ctx.fillText(leftNote, x0, encY, w);

        ctx.restore();
      }

      /* ---------- 绘制树节点悬停浮卡（迷你 3×3 棋盘 + N / W/N / UCT） ---------- */
      function renderNodeTooltip(ctx, L) {
        const nd = hoveredNode;
        if (!nd || !pointerInside) return;
        const st = nodePos.get(nd);
        if (!st) return;

        const n = dispVisits(nd);
        const w = dispWins(nd);
        const wr = n > 0 ? w / n : 0;
        const isRoot = nd.depth === 0;
        const pn = nd.parent ? dispVisits(nd.parent) : 0;
        const ucb = !isRoot ? computeUCB(nd, pn, params.c, n, w) : null;
        const rootP = treeRoot ? treeRoot.playerToMove : HUMAN;
        const showRootDiff = !isRoot && nd.mover !== rootP && n > 0;

        const miniS = 68;
        const pad = 11;
        const cardW = 252;
        const hasSplitLine = !isRoot && ucb && n > 0 && isFinite(ucb.total);
        const bodyRows = isRoot
          ? 3
          : (2 + (ucb ? 1 : 0) + (hasSplitLine ? 1 : 0) + (showRootDiff ? 1 : 0) + (nd.terminal ? 1 : 0));
        const cardH = Math.max(miniS + pad * 2, pad * 2 + 20 + bodyRows * 16);

        let tx = pointerX + 16;
        let ty = pointerY - cardH * 0.35;
        if (tx + cardW > L.w - 10) tx = pointerX - cardW - 16;
        if (tx < 10) tx = 10;
        if (ty + cardH > L.h - 10) ty = L.h - cardH - 10;
        if (ty < 10) ty = 10;

        ctx.save();
        ctx.shadowColor = "rgba(15, 23, 42, 0.16)";
        ctx.shadowBlur = 18;
        ctx.shadowOffsetY = 6;
        rrPath(ctx, tx, ty, cardW, cardH, 10);
        ctx.fillStyle = "rgba(255, 255, 255, 0.98)";
        ctx.fill();
        ctx.restore();

        ctx.save();
        rrPath(ctx, tx, ty, cardW, cardH, 10);
        ctx.strokeStyle = "#CBD5E1";
        ctx.lineWidth = 1.2;
        ctx.stroke();

        // 左侧迷你 3×3 棋盘
        drawMiniBoard(ctx, tx + pad, ty + (cardH - miniS) * 0.5, miniS, nd.board, {
          highlightCell: nd.move,
          highlightFill: hexToRgba(nd.mover === HUMAN ? P.brandLight : P.tealLight, 0.22),
          borderColor: nd.mover === HUMAN ? hexToRgba(P.brand, 0.45) : hexToRgba(P.teal, 0.45),
          winLine: nd.terminal ? nd.terminal.line : null,
          winner: nd.terminal ? nd.terminal.winner : EMPTY,
          showWinLine: !!nd.terminal
        });

        // 右侧数据读数
        const rx = tx + pad + miniS + 11;
        let ry = ty + pad + 8;
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";

        ctx.font = "700 12px " + FONT_SANS;
        ctx.fillStyle = isRoot ? (nd.playerToMove === HUMAN ? P.brand : P.teal) : (nd.mover === HUMAN ? P.brand : P.teal);
        ctx.fillText(
          isRoot
            ? ("根节点 · " + playerChar(nd.playerToMove) + " 待落子")
            : ("落子 " + playerChar(nd.mover) + "→" + CELL_NAMES[nd.move] + "（d=" + nd.depth + "）"),
          rx, ry
        );

        ry += 18;
        ctx.font = "600 11px " + FONT_MONO;
        ctx.fillStyle = P.ink;
        const wFmt = Number.isInteger(w) ? String(w) : w.toFixed(1);
        ctx.fillText("N = " + n + "   W = " + wFmt, rx, ry);

        ry += 16;
        const persp = playerChar(isRoot ? nd.playerToMove : nd.mover);
        ctx.fillStyle = n > 0 ? rgbStr(winRateRGB(wr), 0.96) : P.subtle;
        ctx.fillText("W/N = " + (n > 0 ? (wr * 100).toFixed(1) + "%" : "—") + " (" + persp + "视角)", rx, ry);

        if (!isRoot && ucb) {
          ry += 16;
          ctx.fillStyle = P.slate;
          ctx.fillText("UCT = " + (isFinite(ucb.total) ? ucb.total.toFixed(3) : "∞"), rx, ry);
          if (n > 0 && isFinite(ucb.total)) {
            ry += 15;
            ctx.font = "500 10px " + FONT_MONO;
            ctx.fillStyle = P.subtle;
            ctx.fillText(ucb.exploit.toFixed(2) + " + " + ucb.explore.toFixed(2) + " (c=" + params.c.toFixed(1) + ")", rx, ry);
          }
        } else if (isRoot) {
          ry += 16;
          ctx.font = "500 10.5px " + FONT_SANS;
          ctx.fillStyle = P.subtle;
          ctx.fillText("已扩展 " + nd.children.length + " / " + (nd.children.length + nd.untried.length), rx, ry);
        }

        if (showRootDiff) {
          ry += 15;
          ctx.font = "500 10px " + FONT_SANS;
          ctx.fillStyle = "#64748B";
          ctx.fillText("对根方 " + playerChar(rootP) + "：" + ((1 - wr) * 100).toFixed(1) + "%", rx, ry);
        }

        if (nd.terminal) {
          ry += 15;
          ctx.font = "600 10.5px " + FONT_SANS;
          ctx.fillStyle = nd.terminal.winner === EMPTY ? P.gold : (nd.terminal.winner === HUMAN ? P.brand : P.teal);
          ctx.fillText(nd.terminal.winner === EMPTY ? "终局：和棋" : ("终局：" + playerChar(nd.terminal.winner) + " 获胜"), rx, ry);
        }

        ctx.restore();
      }

      /* ---------- 命中检测 ---------- */
      function hitTest(x, y) {
        if (!layout) return;
        const L = layout;

        // 跳过动画按钮
        hoveredSkip = !!(skipBtnRect
          && x >= skipBtnRect.x && x <= skipBtnRect.x + skipBtnRect.w
          && y >= skipBtnRect.y && y <= skipBtnRect.y + skipBtnRect.h);

        // 左侧棋盘格
        let cell = -1;
        if (x >= L.boardX && x <= L.boardX + L.boardSize && y >= L.boardY && y <= L.boardY + L.boardSize) {
          const c = clamp(Math.floor((x - L.boardX) / L.cellSize), 0, 2);
          const r = clamp(Math.floor((y - L.boardY) / L.cellSize), 0, 2);
          cell = r * 3 + c;
        }
        hoveredCell = cell;

        // 右侧树节点（就近命中，含柔和点击容差）
        let bestNd = null;
        let bestDist = Infinity;
        for (let i = renderedNodes.length - 1; i >= 0; i--) {
          const item = renderedNodes[i];
          const dx = x - item.x;
          const dy = y - item.y;
          const dist = Math.hypot(dx, dy);
          const hitR = Math.max(item.r + 5, 13);
          if (dist <= hitR && dist < bestDist) {
            bestDist = dist;
            bestNd = item.node;
          }
        }
        hoveredNode = bestNd;

        // 光标状态
        if (H.canvas && H.canvas.style) {
          const canPlayCell = hoveredCell >= 0 && !gameResult && turn === HUMAN && treeMode !== "ai-thinking" && board[hoveredCell] === EMPTY;
          const canPlayNode = hoveredNode && hoveredNode.depth === 1 && (treeMode === "preview" || treeMode === "human-eval")
            && !gameResult && turn === HUMAN && board[hoveredNode.move] === EMPTY;
          H.canvas.style.cursor = (hoveredSkip || canPlayCell || canPlayNode) ? "pointer" : "default";
        }
      }

      function handleActivate(x, y) {
        hitTest(x, y);
        if (hoveredSkip && treeMode === "ai-thinking") {
          finishAISearchImmediately(false);
          return;
        }
        if (hoveredCell >= 0) {
          placeHumanMove(hoveredCell);
          return;
        }
        if (hoveredNode && hoveredNode.depth === 1 && (treeMode === "preview" || treeMode === "human-eval")) {
          placeHumanMove(hoveredNode.move);
        }
      }

      /* ---------- 帧更新 ---------- */
      function update(rawDt) {
        if (destroyed) return;
        const dt = clamp(Number(rawDt) || 0, 0, 0.08);
        lastFrameDt = dt > 0 ? dt : 1 / 60;
        pulseClock += dt;

        // 棋子描边动画
        for (let i = 0; i < 9; i++) {
          if (pieceAnim[i] < 1) {
            const dur = board[i] === HUMAN ? 0.22 : 0.25;
            pieceAnim[i] = Math.min(1, pieceAnim[i] + dt / dur);
          }
        }

        // 终局连线动画
        if (gameResult && gameResult.line && winLineAnim < 1) {
          winLineAnim = Math.min(1, winLineAnim + dt / 0.36);
        }

        // 推进单轮四阶段轨迹动画
        if (anim && anim.active) {
          const curDur = Math.max(0.03, anim.durs[anim.phase] || 0.2);
          anim.phaseT += dt / curDur;
          while (anim.active && anim.phaseT >= 1) {
            anim.phaseT -= 1;
            if (anim.phase < 3) {
              anim.phase++;
            } else {
              anim.phase = 3;
              anim.phaseT = 1;
              anim.active = false;
              anim.deferCommit = false;
            }
          }
          syncHostUI(false);
        }

        // 推进 AI 实时 MCTS 搜索
        if (treeMode === "ai-thinking" && treeRoot) {
          if (aiLeadInDelay > 0) {
            aiLeadInDelay -= dt;
            return;
          }

          if (aiPendingCommit) {
            if (!anim || !anim.active) {
              aiSettleTimer -= dt;
              if (aiSettleTimer <= 0) {
                commitAIMove();
              }
            }
            return;
          }

          if (params.speed === "fast") {
            finishAISearchImmediately(true);
            return;
          }

          if (params.speed === "slow") {
            if (!anim || !anim.active) {
              if (aiSimsDone < aiTargetSims) {
                const tr = runOneMCTS(treeRoot, params.c, rng, true);
                aiSimsDone++;
                treeStats = countTreeStats(treeRoot);
                startSingleStepAnim(tr, "slow", true);
                syncHostUI(false);
              }
              if (aiSimsDone >= aiTargetSims) {
                aiPendingCommit = true;
                aiSettleTimer = 0.26;
              }
            }
            return;
          }

          // 若用户刚在搜索中途点击了“单步 1 轮 MCTS”，等待该轮完整演示完毕再继续
          if (anim && anim.active && anim.mode === "step") return;

          // 正常速度：平滑推进整批模拟，同时持续播送最新轨迹的四阶段脉冲
          aiElapsed += dt;
          const targetFrac = clamp(easeInOutQuad(aiElapsed / aiTotalDur), 0, 1);
          const wantDone = Math.min(aiTargetSims, Math.max(aiSimsDone + (aiBatchAccum >= 1 ? 1 : 0), Math.ceil(targetFrac * aiTargetSims)));
          const baseRate = aiTargetSims / aiTotalDur;
          aiBatchAccum += dt * baseRate;
          let toRun = wantDone - aiSimsDone;
          if (toRun <= 0 && aiBatchAccum >= 1) {
            toRun = Math.floor(aiBatchAccum);
            aiBatchAccum -= toRun;
          } else if (toRun > 0) {
            aiBatchAccum = Math.max(0, aiBatchAccum - toRun);
          }

          // 在 sims 很小时（例如 5..12）保持逐轮视觉可读性
          if (aiTargetSims <= 12) {
            toRun = Math.min(toRun, 1);
          }

          if (toRun > 0) {
            let latest = null;
            for (let i = 0; i < toRun && aiSimsDone < aiTargetSims; i++) {
              latest = runOneMCTS(treeRoot, params.c, rng, false);
              aiSimsDone++;
            }
            if (latest) {
              lastTrace = latest;
              treeStats = countTreeStats(treeRoot);
              if (!anim || !anim.active || toRun >= 4) {
                startSingleStepAnim(latest, aiTargetSims <= 12 ? "fast4" : "norm", false);
              }
            }
            syncHostUI(false);
          }

          if (aiSimsDone >= aiTargetSims) {
            aiPendingCommit = true;
            aiSettleTimer = 0.24;
            if (lastTrace) {
              startSingleStepAnim(lastTrace, "norm", false);
            }
            syncHostUI(true);
          }
        }
      }

      /* ---------- 主渲染 ---------- */
      function render(ctx, w, h) {
        if (destroyed || !ctx) return;
        const cw = (w && w > 0) ? w : viewW;
        const ch = (h && h > 0) ? h : viewH;
        if (!layout || Math.abs(cw - viewW) > 0.5 || Math.abs(ch - viewH) > 0.5) {
          viewW = cw;
          viewH = ch;
          layout = computeLayout(viewW, viewH);
        }
        const L = layout;

        ctx.save();
        // 纯白画布底
        ctx.fillStyle = P.white;
        ctx.fillRect(0, 0, L.w, L.h);

        // 中央极淡纵向分隔线
        ctx.strokeStyle = P.rule;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(L.splitX + 0.5, L.pad);
        ctx.lineTo(L.splitX + 0.5, L.h - L.pad);
        ctx.stroke();

        renderLeftBoard(ctx, L);
        renderRightTree(ctx, L, lastFrameDt);
        renderNodeTooltip(ctx, L);
        ctx.restore();
      }

      /* ---------- 生命周期与事件回调 ---------- */
      function resize(w, h) {
        if (w && h) {
          viewW = w;
          viewH = h;
          layout = computeLayout(viewW, viewH);
          snapNextLayout = true;
        }
      }

      function onAction(id) {
        if (id === "reset") {
          resetGame(false);
        } else if (id === "step1") {
          triggerSingleStep();
        }
      }

      function onParam(id, val) {
        if (id === "sims") {
          params.sims = clamp(Math.round(Number(val) || 80), 5, 400);
          if (treeMode === "preview") {
            buildOpeningPreview(params.sims, false);
          } else if (treeMode === "ai-thinking") {
            aiTargetSims = params.sims;
            aiTotalDur = clamp(0.65 + Math.sqrt(aiTargetSims) * 0.115, 0.72, 2.95);
            if (aiSimsDone >= aiTargetSims && !aiPendingCommit) {
              aiPendingCommit = true;
              aiSettleTimer = 0.15;
            }
            syncHostUI(true);
          }
        } else if (id === "c") {
          const parsed = Number(val);
          params.c = isFinite(parsed) ? clamp(Math.round(parsed * 10) / 10, 0, 3) : 1.4;
          if (treeMode === "preview") {
            // 在开局预览下实时以同一种子重跑，直观对比 c = 0.0 与 c = 1.4 / 3.0 的分支分配
            buildOpeningPreview(params.sims, false);
          } else {
            syncHostUI(true);
          }
        } else if (id === "speed") {
          const s = String(val || "norm");
          if (s === "slow" || s === "norm" || s === "fast") {
            params.speed = s;
            if (treeMode === "ai-thinking" && s === "fast") {
              finishAISearchImmediately(false);
            } else if (treeMode === "ai-thinking" && s === "norm") {
              finalizeAnimCommit();
            }
          }
        }
      }

      function onPointer(type, x, y) {
        const t = String(type || "").toLowerCase();
        if (t === "leave" || t === "pointerleave" || t === "mouseleave" || t === "cancel") {
          pointerInside = false;
          hoveredCell = -1;
          hoveredNode = null;
          hoveredSkip = false;
          handledDownClick = false;
          if (H.canvas && H.canvas.style) H.canvas.style.cursor = "default";
          return;
        }
        pointerX = x;
        pointerY = y;
        pointerInside = true;
        if (t === "move" || t === "pointermove" || t === "mousemove" || t === "enter") {
          hitTest(x, y);
        } else if (t === "down" || t === "pointerdown" || t === "mousedown") {
          handledDownClick = true;
          handleActivate(x, y);
        } else if (t === "click") {
          // 防止宿主同时派发 down 与 click 造成重复触发
          if (handledDownClick) {
            handledDownClick = false;
            return;
          }
          handleActivate(x, y);
        } else if (t === "up" || t === "pointerup" || t === "mouseup") {
          hitTest(x, y);
        }
      }

      function onKey(typeOrEv, keyArg, evArg) {
        let key = "";
        let ev = null;
        if (typeOrEv === "down" || typeOrEv === "up") {
          if (typeOrEv !== "down") return;
          key = String(keyArg || "");
          ev = evArg || null;
        } else if (typeof typeOrEv === "string") {
          key = typeOrEv;
        } else if (typeOrEv && typeOrEv.key) {
          key = String(typeOrEv.key);
          ev = typeOrEv;
        }
        if (!key) return;
        if (ev && (ev.ctrlKey || ev.metaKey || ev.altKey)) return;
        if (key === "r" || key === "R") {
          if (ev && ev.repeat) return;
          resetGame(false);
        } else if (key === "s" || key === "S" || key === "n" || key === "N") {
          triggerSingleStep();
        } else if (/^[1-9]$/.test(key)) {
          if (ev && ev.repeat) return;
          placeHumanMove(Number(key) - 1);
        }
      }

      function destroy() {
        destroyed = true;
        if (H.canvas && H.canvas.style) {
          H.canvas.style.cursor = "default";
        }
        renderedNodes = [];
        hoveredNode = null;
        anim = null;
        lastTrace = null;
        treeRoot = null;
      }

      // 初始化：立刻构建 60 轮开局搜索树，首帧即饱满生动
      layout = computeLayout(viewW, viewH);
      resetGame(true);

      return { resize, update, render, onAction, onParam, onPointer, onKey, destroy };
    }
  });
})(typeof window !== "undefined" ? window : globalThis);
