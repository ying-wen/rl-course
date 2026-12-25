/* ==========================================================================
   v3.0 Real-Simulation Microworld #9
   第 20 章：可画墙四室迷宫实时拉普拉斯谱分解（Eigenoptions）
   - 9×9 可编辑状态网格，点击或拖拽实时切换墙体与通道
   - 基于 RLSim.jacobiEigenSym 实时求解精确图拉普拉斯矩阵 L = D − A
   - 支持经典四室（Sutton-Precup-Singh 偏移格局）、双室单门与哑铃走廊预设
   - 连通分量 BFS 检测：完全封堵门洞时 λ₂ 精确归零，并构造正交核空间基
   - 自动按边 Dirichlet 能量与零交叉定位瓶颈门洞，驱动特征选项流场与探索粒子
   - 零伪造数据、零外部依赖、Academic Blue 学术画布
   ========================================================================== */
(function (global) {
  "use strict";

  const G = 9;
  const TOTAL_CELLS = G * G;
  const MIN_OPEN_CELLS = 2;
  const PARTICLE_COUNT = 18;
  const MAX_SPECTRUM_BARS = 10;
  const TRAIL_LEN = 14;
  const JACOBI_SWEEPS = 30;
  const ZERO_EIG_TOL = 1e-10;
  const DEGEN_TOL = 1e-6;
  const DIRS = [
    [-1, 0],
    [0, 1],
    [1, 0],
    [0, -1]
  ];
  const FORWARD_DIRS = [
    [0, 1],
    [1, 0]
  ];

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
    rule: "#E2E8F0",
    white: "#FFFFFF",
    wall: "#1E293B",
    wallDeep: "#0F172A",
    stage: "#F8FAFC"
  };

  const FONT_SANS = '-apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", "Noto Sans CJK SC", "Segoe UI", sans-serif';
  const FONT_MONO = 'ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace';

  const SUB_DIGITS = ["₀", "₁", "₂", "₃", "₄", "₅", "₆", "₇", "₈", "₉"];

  const COLOR_STOPS = [
    { t: -1.0, r: 30, g: 64, b: 175 },   // #1E40AF
    { t: -0.58, r: 59, g: 130, b: 246 }, // #3B82F6
    { t: -0.22, r: 191, g: 219, b: 254 },// #BFDBFE
    { t: 0.0, r: 255, g: 255, b: 255 },  // #FFFFFF
    { t: 0.22, r: 253, g: 230, b: 138 }, // #FDE68A
    { t: 0.58, r: 217, g: 119, b: 6 },   // #D97706
    { t: 1.0, r: 180, g: 83, b: 9 }      // #B45309
  ];

  const DEFAULT_HINT = "点击或拖拽迷宫格子切换墙体与通道；点击右侧 λ₂–λ₄ 柱条或悬停阶梯图可联动定位瓶颈。";

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function lerp(a, b, t) {
    return a + (b - a) * t;
  }

  function toSub(n) {
    const s = String(Math.max(0, Math.round(n)));
    let out = "";
    for (let i = 0; i < s.length; i++) {
      const code = s.charCodeAt(i) - 48;
      out += code >= 0 && code <= 9 ? SUB_DIGITS[code] : s[i];
    }
    return out;
  }

  function fmtSigned(v, dec) {
    if (!Number.isFinite(v)) return "0";
    const eps = 0.5 * Math.pow(10, -(dec + 1));
    if (Math.abs(v) < eps) {
      return (0).toFixed(dec);
    }
    return (v < 0 ? "−" : "+") + Math.abs(v).toFixed(dec);
  }

  function fmtNonNeg(v, dec) {
    if (!Number.isFinite(v) || v <= 0) return (0).toFixed(dec);
    return v.toFixed(dec);
  }

  function fmtCoord(r, c) {
    return "(" + (r + 1) + "," + (c + 1) + ")";
  }

  function samplePotentialColor(normVal) {
    const t = clamp(Number.isFinite(normVal) ? normVal : 0, -1, 1);
    const shaped = t < 0 ? -Math.pow(-t, 0.9) : Math.pow(t, 0.9);
    let lo = COLOR_STOPS[0];
    let hi = COLOR_STOPS[COLOR_STOPS.length - 1];
    for (let i = 0; i < COLOR_STOPS.length - 1; i++) {
      if (shaped >= COLOR_STOPS[i].t && shaped <= COLOR_STOPS[i + 1].t) {
        lo = COLOR_STOPS[i];
        hi = COLOR_STOPS[i + 1];
        break;
      }
    }
    const span = hi.t - lo.t;
    const u = span > 1e-9 ? (shaped - lo.t) / span : 0;
    const r = Math.round(lerp(lo.r, hi.r, u));
    const g = Math.round(lerp(lo.g, hi.g, u));
    const b = Math.round(lerp(lo.b, hi.b, u));
    const lum = 0.299 * r + 0.587 * g + 0.114 * b;
    return {
      r: r,
      g: g,
      b: b,
      css: "rgb(" + r + "," + g + "," + b + ")",
      isDark: lum < 146
    };
  }

  function roundRectPath(ctx, x, y, w, h, radii) {
    let tl, tr, br, bl;
    if (typeof radii === "number") {
      tl = tr = br = bl = Math.max(0, Math.min(radii, w * 0.5, h * 0.5));
    } else {
      const lim = Math.min(w * 0.5, h * 0.5);
      tl = Math.max(0, Math.min(radii[0] || 0, lim));
      tr = Math.max(0, Math.min(radii[1] || 0, lim));
      br = Math.max(0, Math.min(radii[2] || 0, lim));
      bl = Math.max(0, Math.min(radii[3] || 0, lim));
    }
    ctx.beginPath();
    ctx.moveTo(x + tl, y);
    ctx.lineTo(x + w - tr, y);
    if (tr > 0) ctx.quadraticCurveTo(x + w, y, x + w, y + tr);
    ctx.lineTo(x + w, y + h - br);
    if (br > 0) ctx.quadraticCurveTo(x + w, y + h, x + w - br, y + h);
    ctx.lineTo(x + bl, y + h);
    if (bl > 0) ctx.quadraticCurveTo(x, y + h, x, y + h - bl);
    ctx.lineTo(x, y + tl);
    if (tl > 0) ctx.quadraticCurveTo(x, y, x + tl, y);
    ctx.closePath();
  }

  function nowMs() {
    if (global.performance && typeof global.performance.now === "function") {
      return global.performance.now();
    }
    return Date.now();
  }

  function createRng(seed) {
    if (global.RLSim && typeof global.RLSim.mulberry32 === "function") {
      return global.RLSim.mulberry32(seed);
    }
    let a = seed >>> 0;
    return function next() {
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  /* ------------------------------------------------------------------------
     Maze Presets (9×9 editable interior enclosed by an outer wall frame)
     ------------------------------------------------------------------------ */
  function buildPresetGrid(name) {
    const w = new Uint8Array(TOTAL_CELLS);
    if (name === "two") {
      for (let r = 0; r < G; r++) {
        w[r * G + 4] = 1;
      }
      w[4 * G + 4] = 0;
      return w;
    }
    if (name === "h") {
      for (let r = 0; r < G; r++) {
        if (r === 4) continue;
        w[r * G + 3] = 1;
        w[r * G + 4] = 1;
        w[r * G + 5] = 1;
      }
      return w;
    }
    // Default "four": Sutton-Precup-Singh (1999) Four-Rooms layout
    for (let r = 0; r < G; r++) {
      w[r * G + 4] = 1;
    }
    for (let c = 0; c <= 4; c++) {
      w[4 * G + c] = 1;
    }
    for (let c = 4; c < G; c++) {
      w[5 * G + c] = 1;
    }
    w[2 * G + 4] = 0; // 上中门洞
    w[7 * G + 4] = 0; // 下中门洞
    w[4 * G + 1] = 0; // 左侧门洞
    w[5 * G + 6] = 0; // 右侧门洞
    return w;
  }

  /* ------------------------------------------------------------------------
     Real Graph Laplacian Eigensolver & Eigenoption Analyzer
     ------------------------------------------------------------------------ */
  function createSpectralEngine(simOverride) {
    const sim = simOverride || global.RLSim;
    const jacobi = sim && typeof sim.jacobiEigenSym === "function" ? sim.jacobiEigenSym : null;
    if (!jacobi) {
      throw new Error("ch20-eigenoptions-grid requires RLSim.jacobiEigenSym.");
    }

    const grid = new Uint8Array(TOTAL_CELLS);
    let presetName = "four";
    let openCount = 0;
    let solveMs = 0;
    let editVersion = 0;

    // Last spectral decomposition (sorted ascending by eigenvalue)
    let openCells = [];       // openIdx -> flat grid cell (0..80)
    let cellToOpen = new Int16Array(TOTAL_CELLS);
    let compIdByOpen = new Int16Array(0);
    let compCount = 0;
    let compSizes = [];
    let eigenvalues = new Float64Array(0);
    let eigenvectors = [];    // eigenvectors[k] = Float64Array(N), 0-based (k=0 -> λ₁)
    const prevGridVecs = Object.create(null); // 1-based k -> Float64Array(81)

    // Derived active eigenoption state
    let mode = null;

    function countOpen() {
      let n = 0;
      for (let i = 0; i < TOTAL_CELLS; i++) {
        if (!grid[i]) n++;
      }
      return n;
    }

    function clearPrevVecs() {
      const keys = Object.keys(prevGridVecs);
      for (let i = 0; i < keys.length; i++) {
        delete prevGridVecs[keys[i]];
      }
    }

    function alignDegeneratePair(u, w, kOneBased, cells) {
      const n = u.length;
      const targets = [];
      const prev = prevGridVecs[kOneBased];
      if (prev) {
        targets.push(function (i) {
          return prev[cells[i]];
        });
      }
      targets.push(function (i) {
        const c = cells[i] % G;
        const r = (cells[i] - c) / G;
        return (c - 4) + 0.37 * (r - 4);
      });
      targets.push(function (i) {
        const c = cells[i] % G;
        const r = (cells[i] - c) / G;
        return r - 4;
      });
      targets.push(function (i) {
        const c = cells[i] % G;
        const r = (cells[i] - c) / G;
        return (c - 4) * (r - 4);
      });

      for (let t = 0; t < targets.length; t++) {
        const fn = targets[t];
        let pu = 0;
        let pw = 0;
        for (let i = 0; i < n; i++) {
          const a = fn(i);
          if (a === 0) continue;
          pu += u[i] * a;
          pw += w[i] * a;
        }
        const norm = Math.hypot(pu, pw);
        if (norm > 1e-6) {
          const cs = pu / norm;
          const sn = pw / norm;
          for (let i = 0; i < n; i++) {
            const ui = u[i];
            const wi = w[i];
            u[i] = cs * ui + sn * wi;
            w[i] = -sn * ui + cs * wi;
          }
          return;
        }
      }
    }

    function canonicalizeSign(vec, kOneBased, cells) {
      const n = vec.length;
      if (n === 0) return;

      const prev = prevGridVecs[kOneBased];
      if (prev) {
        let dot = 0;
        for (let i = 0; i < n; i++) {
          dot += vec[i] * prev[cells[i]];
        }
        if (Math.abs(dot) > 0.15) {
          if (dot < 0) {
            for (let i = 0; i < n; i++) vec[i] = -vec[i];
          }
          return;
        }
      }

      if (kOneBased === 1) {
        let sum = 0;
        for (let i = 0; i < n; i++) sum += vec[i];
        if (sum < 0) {
          for (let i = 0; i < n; i++) vec[i] = -vec[i];
        }
        return;
      }

      const probes = [
        function (r, c) { return (c - 4) + 0.37 * (r - 4); },
        function (r, c) { return r - 4; },
        function (r, c) { return (c - 4) * (r - 4); }
      ];
      for (let p = 0; p < probes.length; p++) {
        let score = 0;
        for (let i = 0; i < n; i++) {
          const cell = cells[i];
          const c = cell % G;
          const r = (cell - c) / G;
          score += vec[i] * probes[p](r, c);
        }
        if (Math.abs(score) > 1e-5) {
          if (score < 0) {
            for (let i = 0; i < n; i++) vec[i] = -vec[i];
          }
          return;
        }
      }

      for (let i = 0; i < n; i++) {
        if (Math.abs(vec[i]) > 1e-6) {
          if (vec[i] < 0) {
            for (let j = 0; j < n; j++) vec[j] = -vec[j];
          }
          return;
        }
      }
    }

    function buildLaplacian(cellsSubset, localMap) {
      const m = cellsSubset.length;
      const L = new Float64Array(m * m);
      for (let i = 0; i < m; i++) {
        const cell = cellsSubset[i];
        const c = cell % G;
        const r = (cell - c) / G;
        let deg = 0;
        for (let d = 0; d < 4; d++) {
          const nr = r + DIRS[d][0];
          const nc = c + DIRS[d][1];
          if (nr < 0 || nr >= G || nc < 0 || nc >= G) continue;
          const j = localMap[nr * G + nc];
          if (j !== -1) {
            L[i * m + j] = -1;
            deg++;
          }
        }
        L[i * m + i] = deg;
      }
      return L;
    }

    function buildFullLaplacian() {
      return buildLaplacian(openCells, cellToOpen);
    }

    function solve() {
      const t0 = nowMs();

      openCells = [];
      cellToOpen = new Int16Array(TOTAL_CELLS);
      cellToOpen.fill(-1);
      for (let cell = 0; cell < TOTAL_CELLS; cell++) {
        if (!grid[cell]) {
          cellToOpen[cell] = openCells.length;
          openCells.push(cell);
        }
      }
      openCount = openCells.length;

      if (openCount === 0) {
        compIdByOpen = new Int16Array(0);
        compCount = 0;
        compSizes = [];
        eigenvalues = new Float64Array(0);
        eigenvectors = [];
        solveMs = nowMs() - t0;
        editVersion++;
        return;
      }

      // BFS connected components
      compIdByOpen = new Int16Array(openCount);
      compIdByOpen.fill(-1);
      const components = [];
      const queue = new Int16Array(openCount);

      for (let start = 0; start < openCount; start++) {
        if (compIdByOpen[start] !== -1) continue;
        const cid = components.length;
        const members = [];
        let head = 0;
        let tail = 0;
        queue[tail++] = start;
        compIdByOpen[start] = cid;

        while (head < tail) {
          const u = queue[head++];
          members.push(u);
          const cell = openCells[u];
          const c = cell % G;
          const r = (cell - c) / G;
          for (let d = 0; d < 4; d++) {
            const nr = r + DIRS[d][0];
            const nc = c + DIRS[d][1];
            if (nr < 0 || nr >= G || nc < 0 || nc >= G) continue;
            const v = cellToOpen[nr * G + nc];
            if (v !== -1 && compIdByOpen[v] === -1) {
              compIdByOpen[v] = cid;
              queue[tail++] = v;
            }
          }
        }
        members.sort(function (a, b) { return a - b; });
        components.push(members);
      }

      compCount = components.length;
      compSizes = components.map(function (m) { return m.length; });

      eigenvalues = new Float64Array(openCount);
      eigenvectors = new Array(openCount);

      if (compCount === 1) {
        // Connected graph: run exact Jacobi directly on full N×N Laplacian
        const L = buildLaplacian(openCells, cellToOpen);
        const res = jacobi(L, openCount, JACOBI_SWEEPS);
        for (let k = 0; k < openCount; k++) {
          const srcCol = openCount - 1 - k; // reverse descending -> ascending
          const rawVal = res.values[srcCol];
          eigenvalues[k] = rawVal <= ZERO_EIG_TOL ? 0 : rawVal;
          const vec = new Float64Array(openCount);
          for (let i = 0; i < openCount; i++) {
            vec[i] = res.vectors[i * openCount + srcCol];
          }
          eigenvectors[k] = vec;
        }
        // Guarantee exact constant kernel vector v₁
        eigenvalues[0] = 0;
        const invSqrtN = 1 / Math.sqrt(openCount);
        for (let i = 0; i < openCount; i++) {
          eigenvectors[0][i] = invSqrtN;
        }
      } else {
        // Disconnected graph: exact Helmert orthonormal kernel basis + per-component Jacobi
        const invSqrtN = 1 / Math.sqrt(openCount);
        const v1 = new Float64Array(openCount);
        v1.fill(invSqrtN);
        eigenvalues[0] = 0;
        eigenvectors[0] = v1;

        let prefixSize = components[0].length;
        for (let m = 1; m < compCount; m++) {
          const curMembers = components[m];
          const curSize = curMembers.length;
          const totalPrefix = prefixSize + curSize;
          const negCoeff = -Math.sqrt(curSize / (prefixSize * totalPrefix));
          const posCoeff = Math.sqrt(prefixSize / (curSize * totalPrefix));
          const kv = new Float64Array(openCount);
          for (let p = 0; p < m; p++) {
            const pm = components[p];
            for (let i = 0; i < pm.length; i++) {
              kv[pm[i]] = negCoeff;
            }
          }
          for (let i = 0; i < curSize; i++) {
            kv[curMembers[i]] = posCoeff;
          }
          eigenvalues[m] = 0;
          eigenvectors[m] = kv;
          prefixSize = totalPrefix;
        }

        const nonZeroPairs = [];
        const localMap = new Int16Array(TOTAL_CELLS);
        for (let cid = 0; cid < compCount; cid++) {
          const members = components[cid];
          const sz = members.length;
          if (sz < 2) continue;
          localMap.fill(-1);
          const subsetCells = new Array(sz);
          for (let i = 0; i < sz; i++) {
            const cell = openCells[members[i]];
            subsetCells[i] = cell;
            localMap[cell] = i;
          }
          const Lc = buildLaplacian(subsetCells, localMap);
          const res = jacobi(Lc, sz, JACOBI_SWEEPS);
          // Skip smallest eigenpair (constant vector on this component)
          for (let k = 1; k < sz; k++) {
            const srcCol = sz - 1 - k;
            const rawVal = res.values[srcCol];
            const val = rawVal <= ZERO_EIG_TOL ? 0 : rawVal;
            const embedded = new Float64Array(openCount);
            for (let i = 0; i < sz; i++) {
              embedded[members[i]] = res.vectors[i * sz + srcCol];
            }
            nonZeroPairs.push({ val: val, vec: embedded, cid: cid });
          }
        }

        nonZeroPairs.sort(function (a, b) {
          if (Math.abs(a.val - b.val) > 1e-12) return a.val - b.val;
          return a.cid - b.cid;
        });

        for (let i = 0; i < nonZeroPairs.length; i++) {
          eigenvalues[compCount + i] = nonZeroPairs[i].val;
          eigenvectors[compCount + i] = nonZeroPairs[i].vec;
        }
      }

      // Align degenerate non-zero pairs for k = 2..4 so axes remain crisp & stable
      const alignLimit = Math.min(openCount - 1, 5);
      for (let k = Math.max(1, compCount); k < alignLimit; k++) {
        if (Math.abs(eigenvalues[k + 1] - eigenvalues[k]) < DEGEN_TOL) {
          alignDegeneratePair(eigenvectors[k], eigenvectors[k + 1], k + 1, openCells);
        }
      }

      // Canonicalize signs for displayed eigenvectors (1-based k = 1..5)
      const signLimit = Math.min(openCount, 6);
      for (let k = 0; k < signLimit; k++) {
        canonicalizeSign(eigenvectors[k], k + 1, openCells);
      }

      // Cache previous eigenvectors on the 9×9 grid for sign continuity
      for (let k = 1; k < Math.min(openCount, 5); k++) {
        const snapshot = new Float64Array(TOTAL_CELLS);
        const vec = eigenvectors[k];
        for (let i = 0; i < openCount; i++) {
          snapshot[openCells[i]] = vec[i];
        }
        prevGridVecs[k + 1] = snapshot;
      }

      solveMs = nowMs() - t0;
      editVersion++;
    }

    function computeMode(eigIdxRaw, signRaw) {
      const requestedK = clamp(Math.round(Number(eigIdxRaw) || 2), 2, 4);
      const sign = Number(signRaw) < 0 ? -1 : 1;
      const available = openCount >= requestedK;
      const kIdx = available ? requestedK - 1 : Math.max(0, openCount - 1);
      const lambdaK = openCount > 0 ? eigenvalues[kIdx] : 0;
      const lambda2 = openCount >= 2 ? eigenvalues[1] : 0;
      const vec = available && eigenvectors[kIdx] ? eigenvectors[kIdx] : new Float64Array(openCount);

      const gridVals = new Float64Array(TOTAL_CELLS);
      gridVals.fill(NaN);
      let maxAbs = 0;
      let minVal = Infinity;
      let maxVal = -Infinity;
      for (let i = 0; i < openCount; i++) {
        const v = vec[i];
        gridVals[openCells[i]] = v;
        const av = Math.abs(v);
        if (av > maxAbs) maxAbs = av;
        if (v < minVal) minVal = v;
        if (v > maxVal) maxVal = v;
      }
      if (!Number.isFinite(minVal)) {
        minVal = 0;
        maxVal = 0;
      }

      // Sorted profile ascending
      const sorted = new Array(openCount);
      for (let i = 0; i < openCount; i++) {
        const cell = openCells[i];
        const c = cell % G;
        const r = (cell - c) / G;
        sorted[i] = { openIdx: i, cell: cell, r: r, c: c, val: vec[i] };
      }
      sorted.sort(function (a, b) {
        if (a.val !== b.val) return a.val - b.val;
        return a.cell - b.cell;
      });

      const cellRank = new Int16Array(TOTAL_CELLS);
      cellRank.fill(-1);
      for (let i = 0; i < sorted.length; i++) {
        cellRank[sorted[i].cell] = i;
      }

      // Edge Dirichlet energy E(u, v) = (v_k(u) - v_k(v))^2 and zero-crossings
      const edges = [];
      let totalEnergy = 0;
      for (let i = 0; i < openCount; i++) {
        const cellA = openCells[i];
        const cA = cellA % G;
        const rA = (cellA - cA) / G;
        const va = vec[i];
        for (let d = 0; d < 2; d++) {
          const rB = rA + FORWARD_DIRS[d][0];
          const cB = cA + FORWARD_DIRS[d][1];
          if (rB >= G || cB >= G) continue;
          const cellB = rB * G + cB;
          const j = cellToOpen[cellB];
          if (j === -1) continue;
          const vb = vec[j];
          const diff = va - vb;
          const energy = diff * diff;
          totalEnergy += energy;
          const isZeroCross = (va * vb <= 1e-12) && (Math.abs(diff) > 1e-4);
          edges.push({
            u: i,
            v: j,
            cellA: cellA,
            cellB: cellB,
            rA: rA,
            cA: cA,
            rB: rB,
            cB: cB,
            va: va,
            vb: vb,
            diff: Math.abs(diff),
            energy: energy,
            share: 0,
            isZeroCross: isZeroCross,
            rank: 0
          });
        }
      }

      edges.sort(function (a, b) {
        if (Math.abs(b.energy - a.energy) > 1e-15) return b.energy - a.energy;
        if (a.cellA !== b.cellA) return a.cellA - b.cellA;
        return a.cellB - b.cellB;
      });

      const hasEnergy = totalEnergy > 1e-11 && available;
      let zeroCrossCount = 0;
      for (let i = 0; i < edges.length; i++) {
        edges[i].rank = i;
        edges[i].share = hasEnergy ? edges[i].energy / totalEnergy : 0;
        if (edges[i].isZeroCross && edges[i].share >= 0.005) {
          zeroCrossCount++;
        }
      }

      const topEdges = hasEnergy ? edges.slice(0, 4) : [];
      const topShare = topEdges.length > 0 ? topEdges[0].share : 0;
      let top4Sum = 0;
      for (let i = 0; i < topEdges.length; i++) top4Sum += topEdges[i].share;

      // Determine whether v_k varies on each connected component
      const compMin = new Float64Array(compCount);
      const compMax = new Float64Array(compCount);
      compMin.fill(Infinity);
      compMax.fill(-Infinity);
      for (let i = 0; i < openCount; i++) {
        const cid = compIdByOpen[i];
        const v = vec[i];
        if (v < compMin[cid]) compMin[cid] = v;
        if (v > compMax[cid]) compMax[cid] = v;
      }
      const compActive = new Uint8Array(compCount);
      for (let cid = 0; cid < compCount; cid++) {
        compActive[cid] = (compMax[cid] - compMin[cid] > 1e-6 && available) ? 1 : 0;
      }

      // Greedy eigenoption policy maximizing sign * (v_k(s') - v_k(s))
      const bestNext = new Array(openCount);
      const primaryNext = new Int16Array(openCount);
      primaryNext.fill(-1);
      const isSubgoal = new Uint8Array(TOTAL_CELLS);
      const subgoals = [];
      const activeOpen = [];
      const phiByOpen = new Float64Array(openCount);

      for (let i = 0; i < openCount; i++) {
        const phiI = sign * vec[i];
        phiByOpen[i] = phiI;
        if (!compActive[compIdByOpen[i]]) {
          bestNext[i] = [];
          continue;
        }
        activeOpen.push(i);
        const cell = openCells[i];
        const c = cell % G;
        const r = (cell - c) / G;
        let maxPhi = phiI;
        for (let d = 0; d < 4; d++) {
          const nr = r + DIRS[d][0];
          const nc = c + DIRS[d][1];
          if (nr < 0 || nr >= G || nc < 0 || nc >= G) continue;
          const j = cellToOpen[nr * G + nc];
          if (j === -1) continue;
          const phiJ = sign * vec[j];
          if (phiJ > maxPhi) maxPhi = phiJ;
        }
        if (maxPhi <= phiI + 1e-9) {
          bestNext[i] = [];
          isSubgoal[cell] = 1;
          subgoals.push({ openIdx: i, cell: cell, r: r, c: c, val: vec[i], phi: phiI });
        } else {
          const ties = [];
          for (let d = 0; d < 4; d++) {
            const nr = r + DIRS[d][0];
            const nc = c + DIRS[d][1];
            if (nr < 0 || nr >= G || nc < 0 || nc >= G) continue;
            const j = cellToOpen[nr * G + nc];
            if (j === -1) continue;
            const phiJ = sign * vec[j];
            if (maxPhi - phiJ <= 1e-9) {
              ties.push(j);
            }
          }
          bestNext[i] = ties;
          primaryNext[i] = ties.length > 0 ? ties[0] : -1;
        }
      }

      // Compute median phi among active cells for seeding particles on far side of bottlenecks
      const sortedActivePhi = activeOpen.map(function (i) { return phiByOpen[i]; }).sort(function (a, b) { return a - b; });
      const spawnCutoff = sortedActivePhi.length > 0
        ? sortedActivePhi[Math.floor(sortedActivePhi.length * 0.45)]
        : 0;
      const farSpawnPool = [];
      for (let i = 0; i < activeOpen.length; i++) {
        const oi = activeOpen[i];
        if (phiByOpen[oi] <= spawnCutoff + 1e-9 && bestNext[oi].length > 0) {
          farSpawnPool.push(oi);
        }
      }
      const anySpawnPool = [];
      for (let i = 0; i < activeOpen.length; i++) {
        const oi = activeOpen[i];
        if (bestNext[oi].length > 0) anySpawnPool.push(oi);
      }

      // Compute steepest jump index on sorted profile for visual annotation
      let maxJump = 0;
      let maxJumpIdx = -1;
      for (let i = 0; i < sorted.length - 1; i++) {
        const jmp = sorted[i + 1].val - sorted[i].val;
        if (jmp > maxJump) {
          maxJump = jmp;
          maxJumpIdx = i;
        }
      }

      mode = {
        eigIdx: requestedK,
        sign: sign,
        available: available,
        lambdaK: lambdaK,
        lambda2: lambda2,
        vec: vec,
        gridVals: gridVals,
        maxAbs: maxAbs > 1e-12 ? maxAbs : 1,
        rawMaxAbs: maxAbs,
        minVal: minVal,
        maxVal: maxVal,
        sorted: sorted,
        cellRank: cellRank,
        edges: edges,
        topEdges: topEdges,
        totalEnergy: totalEnergy,
        hasEnergy: hasEnergy,
        topShare: topShare,
        top4Sum: top4Sum,
        zeroCrossCount: zeroCrossCount,
        bestNext: bestNext,
        primaryNext: primaryNext,
        isSubgoal: isSubgoal,
        subgoals: subgoals,
        compActive: compActive,
        farSpawnPool: farSpawnPool,
        anySpawnPool: anySpawnPool,
        maxJump: maxJump,
        maxJumpIdx: maxJumpIdx
      };
      return mode;
    }

    function loadPreset(name) {
      presetName = name === "two" || name === "h" ? name : "four";
      const src = buildPresetGrid(presetName);
      grid.set(src);
      clearPrevVecs();
      solve();
    }

    function setCell(r, c, makeWall) {
      if (r < 0 || r >= G || c < 0 || c >= G) {
        return { changed: false, blocked: false, solveMs: 0 };
      }
      const cell = r * G + c;
      const target = makeWall ? 1 : 0;
      if (grid[cell] === target) {
        return { changed: false, blocked: false, solveMs: 0 };
      }
      if (target === 1 && countOpen() <= MIN_OPEN_CELLS) {
        return { changed: false, blocked: true, solveMs: 0 };
      }
      grid[cell] = target;
      solve();
      return { changed: true, blocked: false, solveMs: solveMs };
    }

    function getMetrics() {
      const disconnected = compCount !== 1;
      const m = mode;
      const lam2 = openCount >= 2 ? eigenvalues[1] : 0;
      const lamK = m ? m.lambdaK : 0;
      const topShareStr = m && m.hasEnergy ? (m.topShare * 100).toFixed(1) + "%" : "—";
      const topTone = m && m.hasEnergy ? (m.topShare >= 0.14 ? "gold" : "brand") : "muted";
      return [
        {
          label: "连通状态",
          value: disconnected ? "图已断开 (λ₂ = 0)" : "单连通",
          tone: disconnected ? "red" : "green"
        },
        {
          label: "代数连通度 λ₂",
          value: fmtNonNeg(lam2, 4),
          tone: lam2 > ZERO_EIG_TOL ? "brand" : "red"
        },
        {
          label: "当前 λₖ",
          value: m && m.available ? fmtNonNeg(lamK, 4) : "—",
          tone: m && m.available ? "teal" : "muted"
        },
        {
          label: "可达格数 N",
          value: openCount + " / " + TOTAL_CELLS,
          tone: "muted"
        },
        {
          label: "顶门洞能量占比",
          value: topShareStr,
          tone: topTone
        }
      ];
    }

    // Initialize with classic four-rooms
    loadPreset("four");
    computeMode(2, 1);

    return {
      G: G,
      getGrid: function () { return grid; },
      getPreset: function () { return presetName; },
      getOpenCells: function () { return openCells; },
      getCellToOpen: function () { return cellToOpen; },
      getOpenCount: function () { return openCount; },
      getCompCount: function () { return compCount; },
      getCompSizes: function () { return compSizes; },
      getCompIdByOpen: function () { return compIdByOpen; },
      getEigenvalues: function () { return eigenvalues; },
      getEigenvectors: function () { return eigenvectors; },
      getSolveMs: function () { return solveMs; },
      getEditVersion: function () { return editVersion; },
      getMode: function () { return mode; },
      buildFullLaplacian: buildFullLaplacian,
      loadPreset: loadPreset,
      setCell: setCell,
      solve: solve,
      computeMode: computeMode,
      getMetrics: getMetrics
    };
  }

  /* ------------------------------------------------------------------------
     Lab Specification & Controller
     ------------------------------------------------------------------------ */
  const LAB_SPEC = {
    id: "ch20-eigenoptions-grid",
    chapter: 20,
    title: "可画墙四室迷宫实时拉普拉斯谱分解（Eigenoptions）",
    subtitle: "任意绘制或打通迷宫墙体与门洞，实时计算图拉普拉斯矩阵特征向量：亲眼看 Fiedler 向量 v₂ 零交叉自动定位瓶颈门洞并诱导跨室选项",
    tag: "时间抽象 · 实时谱分解",
    formula: "L = D - A,\\qquad r_{\\mathrm{int}}^{(k)}(s, s') = v_k(s') - v_k(s)",
    hint: DEFAULT_HINT,
    controls: [
      {
        id: "eigIdx",
        type: "select",
        label: "特征向量",
        options: [
          { value: 2, label: "v₂ (Fiedler)" },
          { value: 3, label: "v₃ (次瓶颈)" },
          { value: 4, label: "v₄ (细划分)" }
        ],
        default: 2
      },
      {
        id: "sign",
        type: "select",
        label: "选项方向",
        options: [
          { value: 1, label: "爬升 +vₖ" },
          { value: -1, label: "下降 −vₖ" }
        ],
        default: 1
      },
      {
        id: "showFlow",
        type: "toggle",
        label: "显示特征选项流场",
        default: true
      },
      {
        id: "preset",
        type: "select",
        label: "迷宫",
        options: [
          { value: "four", label: "经典四室" },
          { value: "two", label: "双室单门" },
          { value: "h", label: "哑铃走廊" }
        ],
        default: "four"
      },
      {
        id: "spawn",
        type: "button",
        label: "释放探索粒子",
        tone: "teal"
      },
      {
        id: "reset",
        type: "button",
        label: "重置迷宫",
        tone: "primary"
      }
    ],

    mount: function (host) {
      const P = Object.assign({}, DEFAULT_PALETTE, host.P || {});
      const canvas = host.canvas;
      const store = host.store;
      const engine = createSpectralEngine(host.sim);
      const rng = createRng(20260420);

      let eigIdx = Number(store.get("eigIdx")) || 2;
      let sign = Number(store.get("sign")) < 0 ? -1 : 1;
      let showFlow = Boolean(store.get("showFlow"));
      let preset = String(store.get("preset") || "four");

      if (preset !== engine.getPreset()) {
        engine.loadPreset(preset);
      }
      engine.computeMode(eigIdx, sign);

      let simTime = 0;
      let hintTimer = 0;
      let width = host.width || 1200;
      let height = host.height || 700;
      let hud = { metricsLeft: width - 560, metricsBottom: 68, formulaRight: 360, formulaTop: height - 60 };
      let layout = null;

      // Interactive pointer & hover state
      let isPainting = false;
      let paintMode = 1; // 1 = draw wall, 0 = carve open
      let lastPaintedCell = -1;
      let hoverCell = -1;       // 0..80 from maze
      let hoverStepCell = -1;   // 0..80 from sorted step plot
      let hoverEigBar = -1;     // 0-based index in eigenvalue bar chart
      let hoverEdgeRank = -1;   // 0..3 index in top-4 bottleneck bars

      // Animated explorer particles & subtle ripples
      const particles = [];
      const ripples = [];

      function cellCenterGrid(cell) {
        const c = cell % G;
        const r = (cell - c) / G;
        return { x: c + 0.5, y: r + 0.5 };
      }

      function addRipple(cell, color, maxRadiusCells, duration) {
        if (cell < 0 || cell >= TOTAL_CELLS) return;
        const pt = cellCenterGrid(cell);
        ripples.push({
          gx: pt.x,
          gy: pt.y,
          age: 0,
          duration: duration || 0.45,
          maxR: maxRadiusCells || 0.72,
          color: color || P.tealLight
        });
        if (ripples.length > 40) ripples.shift();
      }

      function pickNextOpen(openIdx, mode) {
        const ties = mode.bestNext[openIdx];
        if (!ties || ties.length === 0) return -1;
        if (ties.length === 1) return ties[0];
        return ties[Math.floor(rng() * ties.length)];
      }

      function spawnParticle(p, forceFar, delay, withRipple) {
        const mode = engine.getMode();
        const openCells = engine.getOpenCells();
        const n = openCells.length;
        if (n === 0) {
          p.active = false;
          return;
        }
        const farPool = mode.farSpawnPool;
        const anyPool = mode.anySpawnPool;
        let startOpen = -1;
        if (anyPool.length > 0) {
          const useFar = farPool.length > 0 && (forceFar || rng() < 0.76);
          const pool = useFar ? farPool : anyPool;
          startOpen = pool[Math.floor(rng() * pool.length)];
        } else {
          // Flat eigenvector (e.g. disconnected v₂): gently idle on an open cell
          startOpen = Math.floor(rng() * n);
        }
        const nextOpen = pickNextOpen(startOpen, mode);
        const startCell = openCells[startOpen];
        const pt = cellCenterGrid(startCell);

        p.active = true;
        p.cell = startCell;
        p.nextCell = nextOpen !== -1 ? openCells[nextOpen] : -1;
        p.t = 0;
        p.speed = 2.4 + rng() * 0.95;
        p.dwell = 0;
        p.dwellMax = 0.48 + rng() * 0.36;
        p.delay = delay || 0;
        p.fade = 0;
        p.gx = pt.x;
        p.gy = pt.y;
        p.idlePhase = rng() * Math.PI * 2;
        p.trail = [{ x: pt.x, y: pt.y }];

        if (withRipple && p.nextCell !== -1) {
          addRipple(startCell, "rgba(15, 118, 110, 0.55)", 0.52, 0.38);
        }
      }

      function resetParticles(forceFar, prewarm) {
        particles.length = 0;
        for (let i = 0; i < PARTICLE_COUNT; i++) {
          const p = {};
          spawnParticle(p, forceFar, prewarm ? 0 : (i / PARTICLE_COUNT) * 0.28, !prewarm && forceFar && i < 10);
          particles.push(p);
        }
        if (prewarm) {
          // Advance silently so frame 0 shows flowing trails across doorways
          const stepDt = 0.04;
          for (let s = 0; s < 55; s++) {
            stepParticles(stepDt, false);
          }
          ripples.length = 0;
        }
      }

      function retargetParticles() {
        const mode = engine.getMode();
        const cellToOpen = engine.getCellToOpen();
        const openCells = engine.getOpenCells();
        for (let i = 0; i < particles.length; i++) {
          const p = particles[i];
          if (!p.active) {
            spawnParticle(p, false, 0, false);
            continue;
          }
          const oi = p.cell >= 0 && p.cell < TOTAL_CELLS ? cellToOpen[p.cell] : -1;
          if (oi === -1) {
            spawnParticle(p, false, 0, false);
            continue;
          }
          const nextOpen = pickNextOpen(oi, mode);
          if (nextOpen === -1) {
            p.nextCell = -1;
            p.t = 0;
            p.dwell = Math.min(p.dwell, 0.25);
          } else {
            const newNextCell = openCells[nextOpen];
            if (p.nextCell === newNextCell) continue;
            // Snap cleanly to closer of current endpoints if policy flipped
            if (p.nextCell !== -1 && cellToOpen[p.nextCell] !== -1 && p.t > 0.5) {
              p.cell = p.nextCell;
              const oi2 = cellToOpen[p.cell];
              const next2 = pickNextOpen(oi2, mode);
              p.nextCell = next2 !== -1 ? openCells[next2] : -1;
            } else {
              p.nextCell = newNextCell;
            }
            p.t = 0;
            p.dwell = 0;
          }
        }
      }

      function stepParticles(dt, emitRipples) {
        const mode = engine.getMode();
        const cellToOpen = engine.getCellToOpen();
        const openCells = engine.getOpenCells();

        for (let i = 0; i < particles.length; i++) {
          const p = particles[i];
          if (!p.active) continue;
          if (p.delay > 0) {
            p.delay -= dt;
            continue;
          }
          p.fade = Math.min(1, p.fade + dt * 4.5);

          if (p.nextCell === -1) {
            // Arrived at subgoal or idling on flat component
            const oi = cellToOpen[p.cell];
            const isFlat = oi === -1 || !mode.compActive[engine.getCompIdByOpen()[oi]];
            const pt = cellCenterGrid(p.cell);
            if (isFlat) {
              p.idlePhase += dt * 1.8;
              p.gx = pt.x + Math.cos(p.idlePhase) * 0.09;
              p.gy = pt.y + Math.sin(p.idlePhase * 1.3) * 0.09;
              p.trail.length = 1;
              p.trail[0] = { x: p.gx, y: p.gy };
            } else {
              p.gx = pt.x;
              p.gy = pt.y;
              if (p.dwell === 0 && emitRipples) {
                addRipple(p.cell, P.tealLight, 0.78, 0.56);
              }
              p.dwell += dt;
              if (p.trail.length > 2 && p.dwell > 0.08) {
                p.trail.shift();
              }
              if (p.dwell >= p.dwellMax) {
                spawnParticle(p, false, 0, false);
              }
            }
            continue;
          }

          p.t += p.speed * dt;
          while (p.t >= 1 && p.nextCell !== -1) {
            p.t -= 1;
            p.cell = p.nextCell;
            const oi = cellToOpen[p.cell];
            if (oi === -1) {
              spawnParticle(p, false, 0, false);
              break;
            }
            const nextOpen = pickNextOpen(oi, mode);
            p.nextCell = nextOpen !== -1 ? openCells[nextOpen] : -1;
            if (p.nextCell === -1) {
              p.t = 0;
              p.dwell = 0;
            }
          }

          if (!p.active) continue;
          const a = cellCenterGrid(p.cell);
          if (p.nextCell !== -1) {
            const b = cellCenterGrid(p.nextCell);
            // Smooth mild interpolation for organic glide across cells
            const s = p.t;
            p.gx = lerp(a.x, b.x, s);
            p.gy = lerp(a.y, b.y, s);
          } else {
            p.gx = a.x;
            p.gy = a.y;
          }

          const last = p.trail[p.trail.length - 1];
          if (!last || Math.hypot(p.gx - last.x, p.gy - last.y) > 0.03) {
            p.trail.push({ x: p.gx, y: p.gy });
            if (p.trail.length > TRAIL_LEN) {
              p.trail.shift();
            }
          }
        }
      }

      resetParticles(false, true);

      function measureHud() {
        let metricsLeft = width - Math.min(width * 0.72, 560) - 12;
        let metricsBottom = width >= 940 ? 64 : 112;
        let formulaRight = Math.min(width * 0.68, 360) + 12;
        let formulaTop = height - 58;

        const stage = canvas && canvas.parentElement ? canvas.parentElement : null;
        if (stage && typeof stage.getBoundingClientRect === "function" && typeof stage.querySelector === "function") {
          const sr = stage.getBoundingClientRect();
          if (sr.width > 10 && sr.height > 10) {
            const mEl = stage.querySelector(".rll-metrics");
            if (mEl && mEl.offsetParent !== null) {
              const mr = mEl.getBoundingClientRect();
              if (mr.width > 0 && mr.height > 0) {
                metricsLeft = Math.max(8, mr.left - sr.left);
                metricsBottom = Math.max(0, mr.bottom - sr.top);
              }
            }
            const fEl = stage.querySelector(".rll-formula");
            if (fEl && fEl.offsetParent !== null) {
              const fr = fEl.getBoundingClientRect();
              if (fr.width > 0 && fr.height > 0) {
                formulaRight = Math.max(0, fr.right - sr.left);
                formulaTop = Math.min(height, fr.top - sr.top);
              }
            } else {
              formulaRight = 0;
              formulaTop = height;
            }
          }
        }
        hud = {
          metricsLeft: metricsLeft,
          metricsBottom: metricsBottom,
          formulaRight: formulaRight,
          formulaTop: formulaTop
        };
      }

      function computeLayout(w, h) {
        const stacked = w < 860 || (w / Math.max(1, h)) < 1.05;
        const padX = w < 640 ? 12 : 20;
        const rightTop = Math.max(66, hud.metricsBottom + 10);
        const formulaSafeBottom = Math.max(16, h - hud.formulaTop + 10);

        if (!stacked) {
          const leftFrac = w >= 1200 ? 0.565 : 0.55;
          const splitX = Math.round(w * leftFrac);
          const leftX = padX;
          const leftW = Math.max(180, splitX - padX - 14);
          const headerH = 38;
          const coordPadLeft = 18;
          const coordPadTop = 16;
          const legendH = 26;
          const canSitBeside = hud.metricsLeft - leftX >= 240;
          const headerTop = canSitBeside ? 14 : rightTop;
          const headerW = canSitBeside ? Math.min(leftW, hud.metricsLeft - leftX - 12) : leftW;
          let availTop = headerTop + headerH + coordPadTop + 6;
          if (hud.metricsLeft < splitX + 10) {
            availTop = Math.max(availTop, hud.metricsBottom + coordPadTop + 8);
          }
          const availBottom = h - formulaSafeBottom - legendH - 6;
          const availH = Math.max(160, availBottom - availTop);
          const availW = Math.max(160, leftW - coordPadLeft - 10);
          const cellSize = Math.floor(Math.min(availW / G, availH / G));
          const gridSize = cellSize * G;
          const gridX = Math.round(leftX + coordPadLeft + (availW - gridSize) * 0.5);
          const gridY = Math.round(availTop + (availH - gridSize) * 0.5);

          const rightX = splitX + 14;
          const rightW = Math.max(200, w - rightX - padX);
          const rightH = Math.max(200, h - rightTop - 16);
          const rowGap = 14;
          const usableH = rightH - rowGap * 2;
          const h1 = Math.round(usableH * 0.355);
          const h2 = Math.round(usableH * 0.355);
          const h3 = Math.max(70, usableH - h1 - h2);

          return {
            stacked: false,
            w: w,
            h: h,
            splitX: splitX,
            headerRect: { x: leftX, y: headerTop, w: headerW, h: headerH },
            grid: { x: gridX, y: gridY, size: gridSize, cell: cellSize },
            legend: { x: gridX, y: gridY + gridSize + 10, w: gridSize, h: legendH },
            divider: { x: splitX, y1: rightTop, y2: h - 16 },
            specRect: { x: rightX, y: rightTop, w: rightW, h: h1 },
            stepRect: { x: rightX, y: rightTop + h1 + rowGap, w: rightW, h: h2 },
            barRect: { x: rightX, y: rightTop + h1 + rowGap + h2 + rowGap, w: rightW, h: h3 },
            eigBars: [],
            stepPlot: null,
            barHit: []
          };
        }

        // Stacked layout for narrow viewports
        const innerW = Math.max(220, w - padX * 2);
        const headerBeside = hud.metricsLeft - padX >= 250;
        const headerH = 34;
        const headerRect = headerBeside
          ? { x: padX, y: 12, w: hud.metricsLeft - padX - 10, h: headerH }
          : { x: padX, y: rightTop, w: innerW, h: headerH };
        const topAreaTop = (headerBeside ? rightTop : rightTop + headerH + 6) + 2;
        const topAreaH = Math.max(160, Math.round((h - topAreaTop - formulaSafeBottom) * 0.54));
        const coordPadLeft = 16;
        const coordPadTop = 14;
        const legendH = 22;
        const cellSize = Math.floor(Math.min((innerW - coordPadLeft - 8) / G, (topAreaH - coordPadTop - legendH - 8) / G));
        const gridSize = cellSize * G;
        const gridX = Math.round(padX + coordPadLeft + (innerW - coordPadLeft - gridSize) * 0.5);
        const gridY = Math.round(topAreaTop + coordPadTop);

        const bottomY = gridY + gridSize + legendH + 14;
        const bottomH = Math.max(100, h - bottomY - formulaSafeBottom);
        const colGap = 14;
        const colW = Math.floor((innerW - colGap * 2) / 3);

        return {
          stacked: true,
          w: w,
          h: h,
          splitX: w,
          headerRect: headerRect,
          grid: { x: gridX, y: gridY, size: gridSize, cell: cellSize },
          legend: { x: gridX, y: gridY + gridSize + 6, w: gridSize, h: legendH },
          divider: null,
          specRect: { x: padX, y: bottomY, w: colW, h: bottomH },
          stepRect: { x: padX + colW + colGap, y: bottomY, w: colW, h: bottomH },
          barRect: { x: padX + (colW + colGap) * 2, y: bottomY, w: innerW - (colW + colGap) * 2, h: bottomH },
          eigBars: [],
          stepPlot: null,
          barHit: []
        };
      }

      function syncMetrics() {
        host.setMetrics(engine.getMetrics());
        measureHud();
        layout = computeLayout(width, height);
      }

      function setTemporaryHint(text, duration) {
        host.setHint(text);
        hintTimer = duration || 2.8;
      }

      function applyCellPaint(r, c, makeWall) {
        const cell = r * G + c;
        if (cell === lastPaintedCell) return;
        const res = engine.setCell(r, c, makeWall);
        if (res.blocked) {
          setTemporaryHint("至少保留 " + MIN_OPEN_CELLS + " 个可达通道格，以维持图拉普拉斯谱分解有效。", 2.6);
          lastPaintedCell = cell;
          return;
        }
        if (res.changed) {
          lastPaintedCell = cell;
          engine.computeMode(eigIdx, sign);
          retargetParticles();
          addRipple(cell, makeWall ? "rgba(30, 41, 59, 0.45)" : "rgba(15, 118, 110, 0.55)", 0.68, 0.34);
          syncMetrics();
          const compCount = engine.getCompCount();
          if (compCount >= 2) {
            setTemporaryHint("迷宫已分裂为 " + compCount + " 个连通分量，代数连通度 λ₂ 降为 0.0000。", 3.0);
          }
        }
      }

      function hitGrid(x, y) {
        if (!layout) return null;
        const g = layout.grid;
        if (g.cell <= 0) return null;
        if (x < g.x || y < g.y || x >= g.x + g.size || y >= g.y + g.size) return null;
        const c = Math.floor((x - g.x) / g.cell);
        const r = Math.floor((y - g.y) / g.cell);
        if (r < 0 || r >= G || c < 0 || c >= G) return null;
        return { r: r, c: c, cell: r * G + c };
      }

      function hitEigBar(x, y) {
        if (!layout || !layout.eigBars) return -1;
        const bars = layout.eigBars;
        for (let i = 0; i < bars.length; i++) {
          const b = bars[i];
          if (x >= b.hx && x <= b.hx + b.hw && y >= b.hy && y <= b.hy + b.hh) {
            return i;
          }
        }
        return -1;
      }

      function hitStepPlot(x, y) {
        if (!layout || !layout.stepPlot) return -1;
        const sp = layout.stepPlot;
        if (x < sp.x - 4 || x > sp.x + sp.w + 4 || y < sp.y - 4 || y > sp.y + sp.h + 4) return -1;
        const sorted = engine.getMode().sorted;
        if (sorted.length === 0) return -1;
        const u = clamp((x - sp.x) / Math.max(1, sp.w), 0, 1);
        const idx = sorted.length === 1 ? 0 : Math.round(u * (sorted.length - 1));
        return sorted[idx].cell;
      }

      function hitBottleneckBar(x, y) {
        if (!layout || !layout.barHit) return -1;
        const list = layout.barHit;
        for (let i = 0; i < list.length; i++) {
          const b = list[i];
          if (x >= b.x && x <= b.x + b.w && y >= b.y && y <= b.y + b.h) {
            return i;
          }
        }
        return -1;
      }

      function syncCursor() {
        if (!canvas || !canvas.style) return;
        const clickableEig = hoverEigBar >= 1 && hoverEigBar <= 3 && engine.getOpenCount() >= hoverEigBar + 1;
        if (hoverCell !== -1 || clickableEig || hoverStepCell !== -1 || hoverEdgeRank !== -1) {
          canvas.style.cursor = "pointer";
        } else {
          canvas.style.cursor = "";
        }
      }

      function syncHover(x, y) {
        const gh = hitGrid(x, y);
        hoverCell = gh ? gh.cell : -1;
        hoverEigBar = hoverCell === -1 ? hitEigBar(x, y) : -1;
        hoverStepCell = hoverCell === -1 && hoverEigBar === -1 ? hitStepPlot(x, y) : -1;
        hoverEdgeRank = hoverCell === -1 && hoverEigBar === -1 && hoverStepCell === -1 ? hitBottleneckBar(x, y) : -1;
        syncCursor();
      }

      /* --------------------------------------------------------------------
         Rendering Helpers
         -------------------------------------------------------------------- */
      function renderHeaderAndLegend(ctx, lay, mode) {
        const hr = lay.headerRect;
        const grid = engine.getGrid();
        const kSub = toSub(mode.eigIdx);
        const activeCell = hoverCell !== -1 ? hoverCell : hoverStepCell;

        ctx.save();
        ctx.beginPath();
        ctx.rect(hr.x, hr.y, hr.w, hr.h + 4);
        ctx.clip();

        ctx.textAlign = "left";
        ctx.textBaseline = "top";
        ctx.font = "700 13px " + FONT_SANS;
        ctx.fillStyle = P.navy;
        ctx.fillText("9×9 可编辑状态网格 · v" + kSub + " 势场", hr.x, hr.y);

        ctx.font = "500 11px " + FONT_SANS;
        ctx.fillStyle = P.subtle;
        let subLine;
        if (activeCell !== -1) {
          const c = activeCell % G;
          const r = (activeCell - c) / G;
          const isW = grid[activeCell] === 1;
          if (isW) {
            subLine = "格 " + fmtCoord(r, c) + " · 墙体 · 点击或拖拽拆墙";
          } else {
            const val = mode.gridVals[activeCell];
            const tag = mode.isSubgoal[activeCell] ? " · 局部极值子目标" : "";
            const act = hoverCell !== -1 ? " · 点击筑墙" : " · 阶梯图定位";
            subLine = "格 " + fmtCoord(r, c) + " · v" + kSub + " = " + fmtSigned(val, 3) + tag + act;
          }
        } else {
          const dirLabel = mode.sign > 0 ? "沿 +v" + kSub + " 爬升至局部极大" : "沿 −v" + kSub + " 下降至局部极小";
          subLine = dirLabel + " · 求解耗时 " + engine.getSolveMs().toFixed(1) + " ms";
        }
        ctx.fillText(subLine, hr.x, hr.y + 19);
        ctx.restore();

        // Compact diverging colorbar & glyph legend directly under the maze
        const lg = lay.legend;
        if (lg.w < 160) return;

        ctx.save();
        const cy = lg.y + lg.h * 0.5;
        const barW = Math.min(130, Math.max(72, Math.round(lg.w * 0.28)));
        const barH = 8;
        ctx.font = "600 10px " + FONT_SANS;
        ctx.textBaseline = "middle";
        const leftLbl = "−v" + kSub;
        const rightLbl = "+v" + kSub;
        const lw = ctx.measureText(leftLbl).width;
        const rw = ctx.measureText(rightLbl).width;

        const showGlyphs = lg.w >= 340;
        const glyphW = showGlyphs ? 148 : 0;
        const totalW = lw + 6 + barW + 6 + rw + (showGlyphs ? 18 + glyphW : 0);
        let curX = lg.x + Math.max(0, (lg.w - totalW) * 0.5);

        ctx.fillStyle = P.brand;
        ctx.textAlign = "left";
        ctx.fillText(leftLbl, curX, cy);
        curX += lw + 6;

        const grad = ctx.createLinearGradient(curX, cy, curX + barW, cy);
        for (let i = 0; i < COLOR_STOPS.length; i++) {
          const st = COLOR_STOPS[i];
          grad.addColorStop((st.t + 1) * 0.5, "rgb(" + st.r + "," + st.g + "," + st.b + ")");
        }
        roundRectPath(ctx, curX, cy - barH * 0.5, barW, barH, 4);
        ctx.fillStyle = grad;
        ctx.fill();
        ctx.strokeStyle = "rgba(15, 23, 42, 0.14)";
        ctx.lineWidth = 1;
        ctx.stroke();

        // Zero tick mark
        const midX = curX + barW * 0.5;
        ctx.beginPath();
        ctx.moveTo(midX, cy - barH * 0.5 - 1.5);
        ctx.lineTo(midX, cy + barH * 0.5 + 1.5);
        ctx.strokeStyle = P.slate;
        ctx.lineWidth = 1;
        ctx.stroke();
        curX += barW + 6;

        ctx.fillStyle = P.gold;
        ctx.fillText(rightLbl, curX, cy);
        curX += rw + 18;

        if (showGlyphs) {
          // Bottleneck dashed cut swatch
          ctx.beginPath();
          ctx.setLineDash([4, 2]);
          ctx.moveTo(curX, cy);
          ctx.lineTo(curX + 16, cy);
          ctx.strokeStyle = P.red;
          ctx.lineWidth = 2.2;
          ctx.stroke();
          ctx.setLineDash([]);
          ctx.fillStyle = P.muted;
          ctx.font = "500 10px " + FONT_SANS;
          ctx.fillText("瓶颈割边", curX + 20, cy);
          curX += 72;

          // Subgoal star swatch
          drawSubgoalMarker(ctx, curX + 6, cy, 4.6, 0, true);
          ctx.fillStyle = P.muted;
          ctx.fillText("终止子目标", curX + 15, cy);
        }
        ctx.restore();
      }

      function drawSubgoalMarker(ctx, cx, cy, radius, pulse, compact) {
        ctx.save();
        if (!compact) {
          const ringR = radius * (1.7 + 0.35 * Math.sin(pulse * 2.8));
          const ringAlpha = 0.28 + 0.14 * Math.cos(pulse * 2.8);
          ctx.beginPath();
          ctx.arc(cx, cy, ringR, 0, Math.PI * 2);
          ctx.strokeStyle = "rgba(255, 255, 255, " + (ringAlpha + 0.2).toFixed(3) + ")";
          ctx.lineWidth = 2.4;
          ctx.stroke();

          ctx.beginPath();
          ctx.arc(cx, cy, ringR, 0, Math.PI * 2);
          ctx.strokeStyle = "rgba(20, 184, 166, " + (ringAlpha + 0.35).toFixed(3) + ")";
          ctx.lineWidth = 1.3;
          ctx.stroke();
        }

        // Crisp 4-point diamond star with white halo
        const outer = radius;
        const inner = radius * 0.42;
        ctx.beginPath();
        for (let i = 0; i < 8; i++) {
          const ang = (i * Math.PI) / 4 - Math.PI / 2;
          const rr = i % 2 === 0 ? outer : inner;
          const px = cx + Math.cos(ang) * rr;
          const py = cy + Math.sin(ang) * rr;
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.closePath();
        ctx.fillStyle = P.teal;
        ctx.fill();
        ctx.strokeStyle = P.white;
        ctx.lineWidth = compact ? 1.4 : 2;
        ctx.lineJoin = "round";
        ctx.stroke();
        ctx.restore();
      }

      function drawArrow(ctx, x1, y1, x2, y2, headLen, color, lineW) {
        const dx = x2 - x1;
        const dy = y2 - y1;
        const len = Math.hypot(dx, dy);
        if (len < 1) return;
        const ux = dx / len;
        const uy = dy / len;
        const px = -uy;
        const py = ux;

        ctx.save();
        ctx.strokeStyle = color;
        ctx.fillStyle = color;
        ctx.lineWidth = lineW;
        ctx.lineCap = "round";
        ctx.lineJoin = "round";

        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2 - ux * headLen * 0.55, y2 - uy * headLen * 0.55);
        ctx.stroke();

        ctx.beginPath();
        ctx.moveTo(x2, y2);
        ctx.lineTo(x2 - ux * headLen + px * headLen * 0.62, y2 - uy * headLen + py * headLen * 0.62);
        ctx.lineTo(x2 - ux * headLen - px * headLen * 0.62, y2 - uy * headLen - py * headLen * 0.62);
        ctx.closePath();
        ctx.fill();
        ctx.restore();
      }

      function renderMaze(ctx, lay, mode) {
        const g = lay.grid;
        const cs = g.cell;
        if (cs <= 4) return;
        const grid = engine.getGrid();
        const cellToOpen = engine.getCellToOpen();
        const framePad = Math.max(4, Math.min(7, Math.round(cs * 0.11)));

        // Subtle coordinate ticks (1..9) outside outer wall frame
        ctx.save();
        ctx.font = "600 9.5px " + FONT_MONO;
        ctx.fillStyle = "#94A3B8";
        ctx.textAlign = "center";
        ctx.textBaseline = "bottom";
        for (let c = 0; c < G; c++) {
          ctx.fillText(String(c + 1), g.x + (c + 0.5) * cs, g.y - framePad - 3);
        }
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        for (let r = 0; r < G; r++) {
          ctx.fillText(String(r + 1), g.x - framePad - 5, g.y + (r + 0.5) * cs);
        }
        ctx.restore();

        // Outer architectural boundary frame
        ctx.save();
        ctx.shadowColor = "rgba(15, 23, 42, 0.10)";
        ctx.shadowBlur = 16;
        ctx.shadowOffsetY = 4;
        roundRectPath(ctx, g.x - framePad, g.y - framePad, g.size + framePad * 2, g.size + framePad * 2, framePad + 3);
        ctx.fillStyle = P.wall;
        ctx.fill();
        ctx.restore();

        // Clip interior grid
        ctx.save();
        roundRectPath(ctx, g.x, g.y, g.size, g.size, 3);
        ctx.fillStyle = P.white;
        ctx.fill();
        ctx.clip();

        // 1. Open cells painted by diverging v_k(s) colormap
        const darkMask = new Uint8Array(TOTAL_CELLS);
        const showNums = cs >= 36;
        const invMax = mode.rawMaxAbs > 1e-12 ? 1 / mode.rawMaxAbs : 0;

        for (let r = 0; r < G; r++) {
          const py = g.y + r * cs;
          for (let c = 0; c < G; c++) {
            const cell = r * G + c;
            if (grid[cell]) continue;
            const px = g.x + c * cs;
            const val = mode.gridVals[cell];
            const col = samplePotentialColor(val * invMax);
            darkMask[cell] = col.isDark ? 1 : 0;
            ctx.fillStyle = col.css;
            ctx.fillRect(px, py, cs + 0.4, cs + 0.4);
          }
        }

        // Subtle hairlines between adjacent open cells
        ctx.strokeStyle = "rgba(15, 23, 42, 0.09)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        for (let r = 0; r < G; r++) {
          for (let c = 0; c < G; c++) {
            const cell = r * G + c;
            if (grid[cell]) continue;
            const px = g.x + c * cs;
            const py = g.y + r * cs;
            if (c + 1 < G && !grid[cell + 1]) {
              const ex = Math.round(px + cs) + 0.5;
              ctx.moveTo(ex, py);
              ctx.lineTo(ex, py + cs);
            }
            if (r + 1 < G && !grid[cell + G]) {
              const ey = Math.round(py + cs) + 0.5;
              ctx.moveTo(px, ey);
              ctx.lineTo(px + cs, ey);
            }
          }
        }
        ctx.stroke();

        // Subtle centered/bottom value readouts
        if (showNums && mode.available) {
          const fontSize = showFlow ? Math.max(8, Math.min(9.5, cs * 0.165)) : Math.max(9, Math.min(11, cs * 0.2));
          ctx.font = (showFlow ? "500 " : "600 ") + fontSize.toFixed(1) + "px " + FONT_MONO;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          for (let r = 0; r < G; r++) {
            for (let c = 0; c < G; c++) {
              const cell = r * G + c;
              if (grid[cell]) continue;
              if (showFlow && mode.isSubgoal[cell] && cs < 48) continue;
              const val = mode.gridVals[cell];
              const cx = g.x + (c + 0.5) * cs;
              const cy = showFlow ? g.y + (r + 0.81) * cs : g.y + (r + 0.5) * cs;
              ctx.fillStyle = darkMask[cell]
                ? (showFlow ? "rgba(255, 255, 255, 0.72)" : "rgba(255, 255, 255, 0.90)")
                : (showFlow ? "rgba(15, 23, 42, 0.48)" : "rgba(15, 23, 42, 0.72)");
              ctx.fillText(fmtSigned(val, 2), cx, cy);
            }
          }
        }

        // 2. Seamless architectural charcoal walls
        const wallRadius = Math.max(3, Math.min(7, cs * 0.14));
        for (let r = 0; r < G; r++) {
          const py = g.y + r * cs;
          for (let c = 0; c < G; c++) {
            const cell = r * G + c;
            if (!grid[cell]) continue;
            const px = g.x + c * cs;
            const up = r > 0 && grid[cell - G] === 1;
            const dn = r + 1 < G && grid[cell + G] === 1;
            const lt = c > 0 && grid[cell - 1] === 1;
            const rt = c + 1 < G && grid[cell + 1] === 1;

            const rTL = !up && !lt ? wallRadius : 0;
            const rTR = !up && !rt ? wallRadius : 0;
            const rBR = !dn && !rt ? wallRadius : 0;
            const rBL = !dn && !lt ? wallRadius : 0;

            roundRectPath(ctx, px - 0.3, py - 0.3, cs + 0.6, cs + 0.6, [rTL, rTR, rBR, rBL]);
            ctx.fillStyle = P.wall;
            ctx.fill();

            // Subtle inner highlight along exposed top/left edge
            if (!up) {
              ctx.fillStyle = "rgba(255, 255, 255, 0.08)";
              ctx.fillRect(px + rTL * 0.5, py, cs - (rTL + rTR) * 0.5, 1.5);
            }
            if (!dn) {
              ctx.fillStyle = "rgba(0, 0, 0, 0.22)";
              ctx.fillRect(px + rBL * 0.5, py + cs - 1.5, cs - (rBL + rBR) * 0.5, 1.5);
            }
            // Subtle architectural mortar dot
            ctx.fillStyle = "rgba(148, 163, 184, 0.10)";
            ctx.fillRect(px + cs * 0.22, py + cs * 0.22, cs * 0.56, cs * 0.56);
          }
        }

        // 3. Directional eigenoption policy arrows
        if (showFlow && mode.available) {
          const openCells = engine.getOpenCells();
          const arrowLen = cs * 0.38;
          const headLen = Math.max(4.5, cs * 0.135);
          const lineW = Math.max(1.4, cs * 0.036);
          for (let i = 0; i < openCells.length; i++) {
            const nxt = mode.primaryNext[i];
            if (nxt === -1) continue;
            const cellA = openCells[i];
            const cellB = openCells[nxt];
            const cA = cellA % G;
            const rA = (cellA - cA) / G;
            const cB = cellB % G;
            const rB = (cellB - cB) / G;
            const dx = cB - cA;
            const dy = rB - rA;
            const cx = g.x + (cA + 0.5) * cs;
            const cy = g.y + (rA + (showNums ? 0.42 : 0.5)) * cs;
            const color = darkMask[cellA] ? "rgba(255, 255, 255, 0.86)" : "rgba(15, 23, 42, 0.72)";
            drawArrow(
              ctx,
              cx - dx * arrowLen * 0.5,
              cy - dy * arrowLen * 0.5,
              cx + dx * arrowLen * 0.5,
              cy + dy * arrowLen * 0.5,
              headLen,
              color,
              lineW
            );
          }
        }

        // 4. Zero-crossing nodal lines & glowing bottleneck cut-lines
        if (mode.hasEnergy) {
          const edges = mode.edges;
          const topShare = mode.topShare;
          const secThresh = Math.max(0.035, topShare * 0.52);

          for (let i = edges.length - 1; i >= 0; i--) {
            const e = edges[i];
            const isHoveredEdge = hoverEdgeRank !== -1 && e.rank === hoverEdgeRank;
            const isTop = e.rank < 4 && e.share >= 0.04;
            const isSec = !isTop && e.rank < 8 && e.share >= secThresh;
            const isWeakZC = !isTop && !isSec && e.isZeroCross && e.share >= 0.004;
            if (!isHoveredEdge && !isTop && !isSec && !isWeakZC) continue;

            const verticalEdge = e.cB !== e.cA;
            const x1 = verticalEdge ? g.x + e.cB * cs : g.x + e.cA * cs + 1;
            const y1 = verticalEdge ? g.y + e.rA * cs + 1 : g.y + e.rB * cs;
            const x2 = verticalEdge ? g.x + e.cB * cs : g.x + (e.cA + 1) * cs - 1;
            const y2 = verticalEdge ? g.y + (e.rA + 1) * cs - 1 : g.y + e.rB * cs;

            ctx.save();
            ctx.lineCap = "round";
            if (isHoveredEdge) {
              // Highlight the two adjacent cells of the hovered bottleneck edge
              ctx.fillStyle = "rgba(185, 28, 28, 0.14)";
              ctx.fillRect(g.x + e.cA * cs, g.y + e.rA * cs, cs, cs);
              ctx.fillRect(g.x + e.cB * cs, g.y + e.rB * cs, cs, cs);

              ctx.strokeStyle = "rgba(239, 68, 68, 0.48)";
              ctx.lineWidth = 9;
              ctx.beginPath();
              ctx.moveTo(x1, y1);
              ctx.lineTo(x2, y2);
              ctx.stroke();

              ctx.strokeStyle = "#DC2626";
              ctx.lineWidth = 3.6;
              ctx.setLineDash([6, 3]);
              ctx.beginPath();
              ctx.moveTo(x1, y1);
              ctx.lineTo(x2, y2);
              ctx.stroke();
            } else if (isTop) {
              const strength = clamp(e.share / Math.max(0.05, topShare), 0.55, 1);
              ctx.strokeStyle = "rgba(239, 68, 68, " + (0.28 * strength).toFixed(3) + ")";
              ctx.lineWidth = 6.5;
              ctx.beginPath();
              ctx.moveTo(x1, y1);
              ctx.lineTo(x2, y2);
              ctx.stroke();

              ctx.strokeStyle = P.red;
              ctx.lineWidth = 2.6;
              ctx.setLineDash([5, 3]);
              ctx.beginPath();
              ctx.moveTo(x1, y1);
              ctx.lineTo(x2, y2);
              ctx.stroke();
            } else if (isSec) {
              ctx.strokeStyle = "rgba(245, 158, 11, 0.25)";
              ctx.lineWidth = 5;
              ctx.beginPath();
              ctx.moveTo(x1, y1);
              ctx.lineTo(x2, y2);
              ctx.stroke();

              ctx.strokeStyle = P.goldLight;
              ctx.lineWidth = 2.1;
              ctx.setLineDash([4, 3]);
              ctx.beginPath();
              ctx.moveTo(x1, y1);
              ctx.lineTo(x2, y2);
              ctx.stroke();
            } else if (isWeakZC) {
              ctx.strokeStyle = "rgba(15, 23, 42, 0.28)";
              ctx.lineWidth = 1.4;
              ctx.setLineDash([3, 3]);
              ctx.beginPath();
              ctx.moveTo(x1, y1);
              ctx.lineTo(x2, y2);
              ctx.stroke();
            }
            ctx.setLineDash([]);

            // Crisp diamond knot on zero-crossing bottleneck edges
            if ((isTop || isHoveredEdge) && e.isZeroCross) {
              const mx = (x1 + x2) * 0.5;
              const my = (y1 + y2) * 0.5;
              const dr = isHoveredEdge ? 4.8 : 3.6;
              ctx.beginPath();
              ctx.moveTo(mx, my - dr);
              ctx.lineTo(mx + dr, my);
              ctx.lineTo(mx, my + dr);
              ctx.lineTo(mx - dr, my);
              ctx.closePath();
              ctx.fillStyle = P.red;
              ctx.fill();
              ctx.strokeStyle = P.white;
              ctx.lineWidth = 1.5;
              ctx.stroke();
            }
            ctx.restore();
          }
        }

        // 5. Subgoal termination stars/rings
        if (showFlow && mode.available) {
          const starR = Math.max(5.5, Math.min(8.5, cs * 0.16));
          for (let i = 0; i < mode.subgoals.length; i++) {
            const sg = mode.subgoals[i];
            const cx = g.x + (sg.c + 0.5) * cs;
            const cy = g.y + (sg.r + (showNums && cs >= 48 ? 0.42 : 0.5)) * cs;
            drawSubgoalMarker(ctx, cx, cy, starR, simTime + i * 0.9, false);
          }
        }

        // 6. Subtle ripples (wall toggles & subgoal arrivals)
        for (let i = 0; i < ripples.length; i++) {
          const rp = ripples[i];
          const u = clamp(rp.age / rp.duration, 0, 1);
          const alpha = (1 - u) * (1 - u);
          ctx.save();
          ctx.globalAlpha = alpha;
          ctx.beginPath();
          ctx.arc(g.x + rp.gx * cs, g.y + rp.gy * cs, (0.14 + u * rp.maxR) * cs, 0, Math.PI * 2);
          ctx.strokeStyle = rp.color;
          ctx.lineWidth = 2;
          ctx.stroke();
          ctx.restore();
        }

        // 7. Animated explorer particles & glowing tapered trails
        if (showFlow && mode.available) {
          for (let i = 0; i < particles.length; i++) {
            const p = particles[i];
            if (!p.active || p.delay > 0) continue;
            const dwellFade = p.nextCell === -1 && p.dwellMax > 0
              ? 1 - clamp((p.dwell - p.dwellMax * 0.65) / (p.dwellMax * 0.35), 0, 1)
              : 1;
            const alpha = p.fade * dwellFade;
            if (alpha <= 0.02) continue;

            // Tapered trail
            if (p.trail.length >= 2) {
              ctx.save();
              ctx.lineCap = "round";
              for (let j = 1; j < p.trail.length; j++) {
                const frac = j / (p.trail.length - 1);
                const aPt = p.trail[j - 1];
                const bPt = p.trail[j];
                ctx.beginPath();
                ctx.moveTo(g.x + aPt.x * cs, g.y + aPt.y * cs);
                ctx.lineTo(g.x + bPt.x * cs, g.y + bPt.y * cs);
                ctx.strokeStyle = "rgba(15, 118, 110, " + (alpha * frac * 0.52).toFixed(3) + ")";
                ctx.lineWidth = 1.1 + frac * Math.max(2.0, cs * 0.052);
                ctx.stroke();
              }
              ctx.restore();
            }

            const px = g.x + p.gx * cs;
            const py = g.y + p.gy * cs;
            const coreR = Math.max(2.6, Math.min(3.8, cs * 0.068));

            ctx.save();
            ctx.globalAlpha = alpha;
            // Outer soft halo
            ctx.beginPath();
            ctx.arc(px, py, coreR * 2.25, 0, Math.PI * 2);
            ctx.fillStyle = "rgba(20, 184, 166, 0.28)";
            ctx.fill();
            // White core + vivid teal ring
            ctx.beginPath();
            ctx.arc(px, py, coreR, 0, Math.PI * 2);
            ctx.fillStyle = P.white;
            ctx.fill();
            ctx.strokeStyle = P.teal;
            ctx.lineWidth = 1.9;
            ctx.stroke();
            ctx.restore();
          }
        }

        // 8. Linked step-plot hover highlight on grid
        if (hoverStepCell !== -1 && cellToOpen[hoverStepCell] !== -1) {
          const c = hoverStepCell % G;
          const r = (hoverStepCell - c) / G;
          ctx.save();
          roundRectPath(ctx, g.x + c * cs + 2, g.y + r * cs + 2, cs - 4, cs - 4, 4);
          ctx.strokeStyle = P.teal;
          ctx.lineWidth = 2.6;
          ctx.stroke();
          ctx.restore();
        }

        // 9. Direct maze cell hover preview (build wall vs carve open)
        if (hoverCell !== -1) {
          const c = hoverCell % G;
          const r = (hoverCell - c) / G;
          const px = g.x + c * cs;
          const py = g.y + r * cs;
          const isW = grid[hoverCell] === 1;
          ctx.save();
          roundRectPath(ctx, px + 2, py + 2, cs - 4, cs - 4, 4);
          if (isW) {
            ctx.fillStyle = "rgba(255, 255, 255, 0.18)";
            ctx.fill();
            ctx.strokeStyle = P.tealLight;
            ctx.lineWidth = 2;
            ctx.setLineDash([4, 3]);
            ctx.stroke();
            ctx.setLineDash([]);
            // Subtle open-channel plus glyph
            const arm = Math.max(4, cs * 0.12);
            ctx.strokeStyle = "rgba(255, 255, 255, 0.85)";
            ctx.lineWidth = 1.8;
            ctx.beginPath();
            ctx.moveTo(px + cs * 0.5 - arm, py + cs * 0.5);
            ctx.lineTo(px + cs * 0.5 + arm, py + cs * 0.5);
            ctx.moveTo(px + cs * 0.5, py + cs * 0.5 - arm);
            ctx.lineTo(px + cs * 0.5, py + cs * 0.5 + arm);
            ctx.stroke();
          } else {
            ctx.fillStyle = "rgba(15, 23, 42, 0.16)";
            ctx.fill();
            ctx.strokeStyle = darkMask[hoverCell] ? "rgba(255, 255, 255, 0.9)" : P.navy;
            ctx.lineWidth = 2;
            ctx.setLineDash([4, 3]);
            ctx.stroke();
          }
          ctx.restore();
        }

        ctx.restore(); // end grid clip
      }

      function renderSpectrumChart(ctx, lay, mode) {
        const rect = lay.specRect;
        const eigs = engine.getEigenvalues();
        const count = Math.min(MAX_SPECTRUM_BARS, eigs.length);
        lay.eigBars = [];

        ctx.save();
        // Title & spectral gap note
        ctx.textBaseline = "top";
        ctx.textAlign = "left";
        ctx.font = "700 12px " + FONT_SANS;
        ctx.fillStyle = P.navy;
        ctx.fillText("最小 " + MAX_SPECTRUM_BARS + " 个拉普拉斯特征值", rect.x, rect.y);

        if (rect.w >= 260) {
          ctx.textAlign = "right";
          ctx.font = "600 10.5px " + FONT_SANS;
          const disconnected = engine.getCompCount() >= 2;
          ctx.fillStyle = disconnected ? P.red : P.brand;
          const gapText = disconnected
            ? "谱隙消失（λ₂ = 0）"
            : "谱隙 λ₂ = " + fmtNonNeg(mode.lambda2, 4);
          ctx.fillText(gapText, rect.x + rect.w, rect.y + 1);
        }

        const plotTop = rect.y + 24;
        const plotBottom = rect.y + rect.h - 20;
        const plotLeft = rect.x + 32;
        const plotRight = rect.x + rect.w - 6;
        const plotW = Math.max(40, plotRight - plotLeft);
        const plotH = Math.max(32, plotBottom - plotTop);

        if (count === 0) {
          ctx.restore();
          return;
        }

        let maxVal = 0;
        for (let i = 0; i < count; i++) {
          if (eigs[i] > maxVal) maxVal = eigs[i];
        }
        const yMax = Math.max(0.25, maxVal * 1.18);

        // Subtle horizontal gridlines
        ctx.strokeStyle = P.rule;
        ctx.lineWidth = 1;
        ctx.font = "500 9.5px " + FONT_MONO;
        ctx.fillStyle = "#94A3B8";
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        const ticks = 3;
        for (let t = 0; t <= ticks; t++) {
          const v = (yMax * t) / ticks;
          const py = Math.round(plotBottom - (t / ticks) * plotH) + 0.5;
          ctx.beginPath();
          ctx.moveTo(plotLeft, py);
          ctx.lineTo(plotRight, py);
          ctx.strokeStyle = t === 0 ? "#CBD5E1" : "rgba(226, 232, 240, 0.85)";
          ctx.stroke();
          ctx.fillText(v.toFixed(2), plotLeft - 5, py);
        }

        // Spectral gap dashed reference at λ₂
        let y2Ref = -999;
        if (count >= 2 && mode.lambda2 > ZERO_EIG_TOL) {
          y2Ref = plotBottom - (mode.lambda2 / yMax) * plotH;
          ctx.save();
          ctx.beginPath();
          ctx.setLineDash([3, 3]);
          ctx.moveTo(plotLeft, y2Ref);
          ctx.lineTo(plotRight, y2Ref);
          ctx.strokeStyle = "rgba(30, 64, 175, 0.35)";
          ctx.lineWidth = 1.1;
          ctx.stroke();
          ctx.restore();
        }

        const slotW = plotW / MAX_SPECTRUM_BARS;
        const barW = Math.max(8, Math.min(30, slotW * 0.62));
        const selectedIdx = mode.available ? mode.eigIdx - 1 : -1;

        for (let i = 0; i < count; i++) {
          const val = eigs[i];
          const frac = clamp(val / yMax, 0, 1);
          const bh = val <= ZERO_EIG_TOL ? 2 : Math.max(3, frac * plotH);
          const bx = plotLeft + i * slotW + (slotW - barW) * 0.5;
          const by = plotBottom - bh;
          const isZero = val <= ZERO_EIG_TOL;
          const isSelected = i === selectedIdx;
          const isSelectable = i >= 1 && i <= 3;
          const isHovered = i === hoverEigBar;

          lay.eigBars.push({
            hx: plotLeft + i * slotW,
            hw: slotW,
            hy: plotTop - 4,
            hh: plotH + 22
          });

          if (isHovered) {
            roundRectPath(ctx, plotLeft + i * slotW + 2, plotTop - 2, slotW - 4, plotH + 2, 4);
            ctx.fillStyle = "rgba(15, 118, 110, 0.06)";
            ctx.fill();
          }

          let fill;
          if (isSelected) {
            fill = P.teal;
          } else if (i === 0) {
            fill = "#94A3B8";
          } else if (isZero) {
            fill = P.redLight;
          } else if (i === 1) {
            fill = P.brand;
          } else if (isSelectable) {
            fill = "#93C5FD";
          } else {
            fill = "#CBD5E1";
          }

          roundRectPath(ctx, bx, by, barW, bh, [3, 3, 0, 0]);
          ctx.fillStyle = fill;
          ctx.fill();

          if (isSelected) {
            ctx.strokeStyle = "#115E59";
            ctx.lineWidth = 1.4;
            ctx.stroke();
          }

          // Value label for λ₁, λ₂, selected bar, or hovered bar
          const showLabel = isHovered || isSelected || (i === 1 && rect.w >= 260) || (i === 0 && rect.w >= 320);
          if (showLabel) {
            ctx.font = (isSelected || isHovered ? "700 " : "500 ") + "9px " + FONT_MONO;
            ctx.textAlign = "center";
            ctx.textBaseline = "bottom";
            ctx.fillStyle = isSelected ? P.teal : (isZero && i > 0 ? P.red : P.slate);
            const dec = val < 0.1 && val > 0 ? 3 : 2;
            let labelY = Math.max(plotTop + 8, by - 3);
            if (y2Ref > 0 && labelY > y2Ref - 2 && labelY - 9 < y2Ref + 2) {
              labelY = Math.max(plotTop + 8, y2Ref - 3);
            }
            ctx.fillText(val <= ZERO_EIG_TOL ? "0" : val.toFixed(dec), bx + barW * 0.5, labelY);
          }

          // X-axis subscript label λ₁..λ₁₀
          ctx.font = (isSelected || isSelectable ? "600 " : "500 ") + "10px " + FONT_SANS;
          ctx.textAlign = "center";
          ctx.textBaseline = "top";
          ctx.fillStyle = isSelected ? P.teal : (isSelectable ? P.slate : "#94A3B8");
          ctx.fillText("λ" + toSub(i + 1), bx + barW * 0.5, plotBottom + 4);
        }

        // Bracket label highlighting λ₂..λ₄ clickable selector on wide viewports
        if (rect.w >= 340 && count >= 4) {
          const xStart = plotLeft + slotW + (slotW - barW) * 0.5;
          const xEnd = plotLeft + 3 * slotW + (slotW + barW) * 0.5;
          const ly = plotBottom + 16.5;
          ctx.strokeStyle = "rgba(15, 118, 110, 0.35)";
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(xStart, ly - 1.5);
          ctx.lineTo(xStart, ly);
          ctx.lineTo(xEnd, ly);
          ctx.lineTo(xEnd, ly - 1.5);
          ctx.stroke();
        }
        ctx.restore();
      }

      function renderStepPlot(ctx, lay, mode) {
        const rect = lay.stepRect;
        const sorted = mode.sorted;
        const kSub = toSub(mode.eigIdx);

        ctx.save();
        ctx.textBaseline = "top";
        ctx.textAlign = "left";
        ctx.font = "700 12px " + FONT_SANS;
        ctx.fillStyle = P.navy;
        ctx.fillText("排序特征向量 v" + kSub + "（阶梯剖面）", rect.x, rect.y);

        if (rect.w >= 280) {
          ctx.textAlign = "right";
          ctx.font = "500 10.5px " + FONT_SANS;
          ctx.fillStyle = P.subtle;
          const note = mode.maxJump > 0.015
            ? "最大阶跃 Δ = " + mode.maxJump.toFixed(3)
            : "平坦平台 = 房间 · 陡跃 = 门洞";
          ctx.fillText(note, rect.x + rect.w, rect.y + 1);
        }

        const plotTop = rect.y + 24;
        const plotBottom = rect.y + rect.h - 18;
        const plotLeft = rect.x + 36;
        const plotRight = rect.x + rect.w - 8;
        const plotW = Math.max(40, plotRight - plotLeft);
        const plotH = Math.max(32, plotBottom - plotTop);
        lay.stepPlot = { x: plotLeft, y: plotTop, w: plotW, h: plotH };

        const yLim = Math.max(0.05, mode.rawMaxAbs * 1.18);
        const yZero = plotTop + plotH * 0.5;

        function yOf(v) {
          return yZero - (v / yLim) * (plotH * 0.5);
        }

        // Frame border ticks (+max, 0, -max)
        ctx.font = "500 9.5px " + FONT_MONO;
        ctx.fillStyle = "#94A3B8";
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        const yTicks = [yLim, 0, -yLim];
        for (let i = 0; i < yTicks.length; i++) {
          const tv = yTicks[i];
          const py = Math.round(yOf(tv)) + 0.5;
          ctx.beginPath();
          if (tv === 0) ctx.setLineDash([4, 3]);
          ctx.moveTo(plotLeft, py);
          ctx.lineTo(plotRight, py);
          ctx.strokeStyle = tv === 0 ? "#64748B" : "rgba(226, 232, 240, 0.85)";
          ctx.lineWidth = tv === 0 ? 1.1 : 1;
          ctx.stroke();
          ctx.setLineDash([]);
          ctx.fillText(tv === 0 ? "0" : fmtSigned(tv, 2), plotLeft - 5, py);
        }

        const n = sorted.length;
        if (n === 0 || !mode.available) {
          ctx.restore();
          return;
        }

        function xOf(i) {
          return n === 1 ? plotLeft + plotW * 0.5 : plotLeft + (i / (n - 1)) * plotW;
        }

        // Subtle stepped area fill split across zero line
        const invMax = mode.rawMaxAbs > 1e-12 ? 1 / mode.rawMaxAbs : 0;
        for (let i = 0; i < n; i++) {
          const item = sorted[i];
          const px = xOf(i);
          const py = yOf(item.val);
          const col = samplePotentialColor(item.val * invMax);
          const stepW = n > 1 ? plotW / (n - 1) : plotW * 0.2;
          ctx.fillStyle = "rgba(" + col.r + "," + col.g + "," + col.b + ", 0.18)";
          if (item.val >= 0) {
            ctx.fillRect(px - stepW * 0.5, py, stepW, yZero - py);
          } else {
            ctx.fillRect(px - stepW * 0.5, yZero, stepW, py - yZero);
          }
        }

        // Highlight steepest vertical jump (doorway cliff)
        if (mode.maxJumpIdx >= 0 && mode.maxJump > 0.025) {
          const jx = (xOf(mode.maxJumpIdx) + xOf(mode.maxJumpIdx + 1)) * 0.5;
          const jy1 = yOf(sorted[mode.maxJumpIdx].val);
          const jy2 = yOf(sorted[mode.maxJumpIdx + 1].val);
          ctx.save();
          ctx.strokeStyle = "rgba(185, 28, 28, 0.55)";
          ctx.lineWidth = 2;
          ctx.setLineDash([2, 2]);
          ctx.beginPath();
          ctx.moveTo(jx, jy1);
          ctx.lineTo(jx, jy2);
          ctx.stroke();
          ctx.restore();
        }

        // Crisp step polyline connecting sorted states
        ctx.beginPath();
        for (let i = 0; i < n; i++) {
          const px = xOf(i);
          const py = yOf(sorted[i].val);
          if (i === 0) {
            ctx.moveTo(px, py);
          } else {
            const midX = (xOf(i - 1) + px) * 0.5;
            ctx.lineTo(midX, yOf(sorted[i - 1].val));
            ctx.lineTo(midX, py);
            ctx.lineTo(px, py);
          }
        }
        ctx.strokeStyle = P.slate;
        ctx.lineWidth = 1.4;
        ctx.stroke();

        // Colored state dots matching maze colormap
        const dotR = n > 60 ? 2.1 : 2.6;
        for (let i = 0; i < n; i++) {
          const item = sorted[i];
          const col = samplePotentialColor(item.val * invMax);
          ctx.beginPath();
          ctx.arc(xOf(i), yOf(item.val), dotR, 0, Math.PI * 2);
          ctx.fillStyle = col.css;
          ctx.fill();
          ctx.strokeStyle = "rgba(15, 23, 42, 0.35)";
          ctx.lineWidth = 0.6;
          ctx.stroke();
        }

        // Bidirectional linked hover crosshair dot
        const linkedCell = hoverStepCell !== -1 ? hoverStepCell : hoverCell;
        const rank = linkedCell !== -1 ? mode.cellRank[linkedCell] : -1;
        if (rank !== -1) {
          const item = sorted[rank];
          const hx = xOf(rank);
          const hy = yOf(item.val);
          ctx.save();
          ctx.setLineDash([2, 2]);
          ctx.strokeStyle = "rgba(15, 118, 110, 0.65)";
          ctx.lineWidth = 1.1;
          ctx.beginPath();
          ctx.moveTo(hx, plotTop);
          ctx.lineTo(hx, plotBottom);
          ctx.stroke();
          ctx.setLineDash([]);

          ctx.beginPath();
          ctx.arc(hx, hy, 5.2, 0, Math.PI * 2);
          ctx.fillStyle = P.teal;
          ctx.fill();
          ctx.strokeStyle = P.white;
          ctx.lineWidth = 1.8;
          ctx.stroke();

          // Compact inline tag near dot
          const tag = fmtCoord(item.r, item.c) + " " + fmtSigned(item.val, 3);
          ctx.font = "600 9.5px " + FONT_MONO;
          const tw = ctx.measureText(tag).width + 8;
          const tx = clamp(hx - tw * 0.5, plotLeft, plotRight - tw);
          const ty = hy > plotTop + 22 ? hy - 20 : hy + 8;
          roundRectPath(ctx, tx, ty, tw, 15, 3);
          ctx.fillStyle = "rgba(15, 23, 42, 0.86)";
          ctx.fill();
          ctx.fillStyle = P.white;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(tag, tx + tw * 0.5, ty + 7.5);
          ctx.restore();
        }

        // X-axis caption
        ctx.font = "500 9.5px " + FONT_SANS;
        ctx.fillStyle = "#94A3B8";
        ctx.textAlign = "left";
        ctx.textBaseline = "top";
        ctx.fillText("1", plotLeft, plotBottom + 4);
        ctx.textAlign = "center";
        ctx.fillText("按 v" + kSub + " 升序排列的状态序号", plotLeft + plotW * 0.5, plotBottom + 4);
        ctx.textAlign = "right";
        ctx.fillText("N = " + n, plotRight, plotBottom + 4);

        ctx.restore();
      }

      function renderBottleneckBars(ctx, lay, mode) {
        const rect = lay.barRect;
        const kSub = toSub(mode.eigIdx);
        lay.barHit = [];

        ctx.save();
        ctx.textBaseline = "top";
        ctx.textAlign = "left";
        ctx.font = "700 12px " + FONT_SANS;
        ctx.fillStyle = P.navy;
        ctx.fillText("前 4 瓶颈边 Dirichlet 能量占比", rect.x, rect.y);

        if (rect.w >= 260 && mode.hasEnergy) {
          ctx.textAlign = "right";
          ctx.font = "600 10.5px " + FONT_SANS;
          ctx.fillStyle = P.gold;
          ctx.fillText("前 4 边合计 " + (mode.top4Sum * 100).toFixed(1) + "%", rect.x + rect.w, rect.y + 1);
        }

        const bodyTop = rect.y + 24;
        const bodyH = Math.max(40, rect.y + rect.h - bodyTop);

        if (!mode.available || !mode.hasEnergy) {
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.font = "500 11.5px " + FONT_SANS;
          ctx.fillStyle = P.subtle;
          const msg = engine.getCompCount() >= 2
            ? "图已断开，v" + kSub + " 在各连通分量内为常数（λ" + kSub + " = 0）"
            : "当前无非零 Dirichlet 边能量";
          ctx.fillText(msg, rect.x + rect.w * 0.5, bodyTop + bodyH * 0.45);
          ctx.restore();
          return;
        }

        const top = mode.topEdges;
        const rows = Math.max(1, top.length);
        const rowH = Math.min(34, bodyH / rows);
        const labelW = rect.w >= 310 ? 96 : 74;
        const valW = 46;
        const trackX = rect.x + labelW;
        const trackW = Math.max(36, rect.w - labelW - valW - 4);
        const barH = Math.max(8, Math.min(13, rowH * 0.42));
        const scaleMax = Math.max(0.25, Math.min(0.65, mode.topShare * 1.25));

        for (let i = 0; i < top.length; i++) {
          const e = top[i];
          const ry = bodyTop + i * rowH;
          const cy = ry + rowH * 0.5;
          const isHovered = i === hoverEdgeRank;

          lay.barHit.push({ x: rect.x, y: ry, w: rect.w, h: rowH });

          if (isHovered) {
            roundRectPath(ctx, rect.x - 4, ry + 1, rect.w + 8, rowH - 2, 5);
            ctx.fillStyle = "rgba(185, 28, 28, 0.06)";
            ctx.fill();
          }

          // Edge coordinate label (1-based)
          ctx.textAlign = "left";
          ctx.textBaseline = "middle";
          ctx.font = (isHovered ? "700 " : "600 ") + "10.5px " + FONT_MONO;
          ctx.fillStyle = isHovered ? P.red : P.slate;
          const edgeTxt = fmtCoord(e.rA, e.cA) + "–" + fmtCoord(e.rB, e.cB);
          ctx.fillText(edgeTxt, rect.x, cy);

          // Track background
          roundRectPath(ctx, trackX, cy - barH * 0.5, trackW, barH, barH * 0.5);
          ctx.fillStyle = "#E2E8F0";
          ctx.fill();

          // Filled energy share bar
          const fillFrac = clamp(e.share / scaleMax, 0.02, 1);
          const fw = Math.max(barH * 0.6, trackW * fillFrac);
          roundRectPath(ctx, trackX, cy - barH * 0.5, fw, barH, barH * 0.5);
          ctx.fillStyle = isHovered ? "#DC2626" : (e.isZeroCross ? P.red : (i < 2 ? P.goldLight : "#F59E0B"));
          ctx.fill();

          // Subtle zero-crossing tag placed cleanly inside/after bar
          if (e.isZeroCross && rect.w >= 340) {
            const zTxt = "零交叉";
            ctx.font = "600 9px " + FONT_SANS;
            const zw = ctx.measureText(zTxt).width;
            if (fw > zw + 12) {
              ctx.fillStyle = "rgba(255, 255, 255, 0.92)";
              ctx.textAlign = "right";
              ctx.fillText(zTxt, trackX + fw - 5, cy + 0.5);
            } else if (trackX + fw + zw + 8 < trackX + trackW) {
              ctx.fillStyle = P.red;
              ctx.textAlign = "left";
              ctx.fillText(zTxt, trackX + fw + 6, cy + 0.5);
            }
          }

          // Exact percentage readout
          ctx.textAlign = "right";
          ctx.font = "700 10.5px " + FONT_MONO;
          ctx.fillStyle = isHovered ? P.red : P.navy;
          ctx.fillText((e.share * 100).toFixed(1) + "%", rect.x + rect.w, cy);
        }

        ctx.restore();
      }

      function render(ctx, w, h) {
        if (!layout || w !== width || h !== height) {
          width = w;
          height = h;
          measureHud();
          layout = computeLayout(w, h);
        }
        const lay = layout;
        const mode = engine.getMode();

        // Clean flat academic stage background
        ctx.fillStyle = P.stage;
        ctx.fillRect(0, 0, w, h);

        // Subtle vertical & horizontal hairlines separating open regions (no card boxes)
        ctx.save();
        ctx.strokeStyle = P.rule;
        ctx.lineWidth = 1;
        if (lay.divider) {
          const dx = Math.round(lay.divider.x) + 0.5;
          ctx.beginPath();
          ctx.moveTo(dx, lay.divider.y1);
          ctx.lineTo(dx, lay.divider.y2);
          ctx.stroke();

          const hLine1 = Math.round((lay.specRect.y + lay.specRect.h + lay.stepRect.y) * 0.5) + 0.5;
          const hLine2 = Math.round((lay.stepRect.y + lay.stepRect.h + lay.barRect.y) * 0.5) + 0.5;
          ctx.beginPath();
          ctx.moveTo(lay.specRect.x, hLine1);
          ctx.lineTo(lay.specRect.x + lay.specRect.w, hLine1);
          ctx.moveTo(lay.stepRect.x, hLine2);
          ctx.lineTo(lay.stepRect.x + lay.stepRect.w, hLine2);
          ctx.stroke();
        } else {
          const hy = Math.round(lay.specRect.y - 7) + 0.5;
          ctx.beginPath();
          ctx.moveTo(lay.specRect.x, hy);
          ctx.lineTo(lay.barRect.x + lay.barRect.w, hy);
          ctx.stroke();
        }
        ctx.restore();

        renderHeaderAndLegend(ctx, lay, mode);
        renderMaze(ctx, lay, mode);
        renderSpectrumChart(ctx, lay, mode);
        renderStepPlot(ctx, lay, mode);
        renderBottleneckBars(ctx, lay, mode);
      }

      function update(dt) {
        if (dt <= 0) return;
        simTime += dt;

        if (hintTimer > 0) {
          hintTimer -= dt;
          if (hintTimer <= 0) {
            hintTimer = 0;
            host.setHint(DEFAULT_HINT);
          }
        }

        if (showFlow) {
          stepParticles(dt, true);
        }

        for (let i = ripples.length - 1; i >= 0; i--) {
          ripples[i].age += dt;
          if (ripples[i].age >= ripples[i].duration) {
            ripples.splice(i, 1);
          }
        }
      }

      function resize(w, h) {
        width = Math.max(1, w);
        height = Math.max(1, h);
        measureHud();
        layout = computeLayout(width, height);
      }

      function onParam(key, val) {
        if (key === "eigIdx") {
          eigIdx = clamp(Math.round(Number(val) || 2), 2, 4);
          engine.computeMode(eigIdx, sign);
          retargetParticles();
          syncMetrics();
        } else if (key === "sign") {
          sign = Number(val) < 0 ? -1 : 1;
          engine.computeMode(eigIdx, sign);
          retargetParticles();
        } else if (key === "showFlow") {
          showFlow = Boolean(val);
        } else if (key === "preset") {
          preset = String(val || "four");
          engine.loadPreset(preset);
          engine.computeMode(eigIdx, sign);
          resetParticles(false, true);
          syncMetrics();
        }
      }

      function onAction(id) {
        if (id === "spawn") {
          if (!showFlow) {
            showFlow = true;
            store.set("showFlow", true);
          }
          resetParticles(true, false);
        } else if (id === "reset") {
          engine.loadPreset(preset);
          engine.computeMode(eigIdx, sign);
          resetParticles(false, true);
          syncMetrics();
          host.setHint(DEFAULT_HINT);
          hintTimer = 0;
        }
      }

      function onPointer(type, x, y, ev) {
        if (type === "leave") {
          if (!isPainting) {
            hoverCell = -1;
            hoverStepCell = -1;
            hoverEigBar = -1;
            hoverEdgeRank = -1;
            syncCursor();
          }
          return;
        }
        if (type === "up") {
          isPainting = false;
          lastPaintedCell = -1;
          syncHover(x, y);
          return;
        }
        if (type === "down") {
          if (ev && ev.pointerType === "mouse" && ev.button !== 0) return;
          const gh = hitGrid(x, y);
          if (gh) {
            hoverCell = gh.cell;
            hoverStepCell = -1;
            hoverEigBar = -1;
            hoverEdgeRank = -1;
            isPainting = true;
            lastPaintedCell = -1;
            paintMode = engine.getGrid()[gh.cell] === 1 ? 0 : 1;
            applyCellPaint(gh.r, gh.c, paintMode === 1);
            syncCursor();
            return;
          }
          const eb = hitEigBar(x, y);
          if (eb >= 1 && eb <= 3 && engine.getOpenCount() >= eb + 1) {
            store.set("eigIdx", eb + 1);
            return;
          }
          return;
        }
        if (type === "move") {
          if (isPainting) {
            const gh = hitGrid(x, y);
            hoverCell = gh ? gh.cell : -1;
            if (gh) {
              applyCellPaint(gh.r, gh.c, paintMode === 1);
            }
            syncCursor();
            return;
          }
          syncHover(x, y);
        }
      }

      function onKey(type, key) {
        if (type !== "down") return;
        if (key === "2" || key === "3" || key === "4") {
          store.set("eigIdx", Number(key));
        } else if (key === "f" || key === "F") {
          store.set("sign", sign > 0 ? -1 : 1);
        } else if (key === "s" || key === "S") {
          onAction("spawn");
        } else if (key === "r" || key === "R") {
          onAction("reset");
        }
      }

      function destroy() {
        isPainting = false;
        if (canvas && canvas.style) canvas.style.cursor = "";
        particles.length = 0;
        ripples.length = 0;
      }

      // Initial metric population & HUD measurement
      syncMetrics();

      return {
        resize: resize,
        update: update,
        render: render,
        onParam: onParam,
        onAction: onAction,
        onPointer: onPointer,
        onKey: onKey,
        destroy: destroy
      };
    }
  };

  Object.defineProperty(LAB_SPEC, "_createEngine", {
    value: createSpectralEngine,
    enumerable: false
  });

  if (global.RLLab && typeof global.RLLab.register === "function") {
    global.RLLab.register(LAB_SPEC);
  } else {
    global.__RLLabPending = global.__RLLabPending || [];
    global.__RLLabPending.push(LAB_SPEC);
  }
})(typeof window !== "undefined" ? window : globalThis);
