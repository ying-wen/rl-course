/* ==========================================================================
   第 13 章 · Token 级推理树：ORM / PRM、DPO / GRPO 与测试时扩展 (v3.0 交互实验)
   真实算术表达式验证器 + 3 步 12 叶自回归词元推理树 + 逐节点 Softmax Logits
   真实 GRPO（组相对优势 + 精确全树反向 KL 拉回）与 DPO（偏好对对数比梯度）更新
   对齐 RLLab v3.0 引擎与 Academic Blue 开放画布视觉语言
   ========================================================================== */
(function (global) {
  "use strict";

  if (!global.RLLab || typeof global.RLLab.register !== "function") return;

  /* -------------------- 常量与调色板 -------------------- */
  const LAB_ID = "ch13-llm-rlvr-tree";
  const GROUP_SIZE = 8;
  const PRE_RUN_STEPS = 4;
  const DEFAULT_SEED = 24;
  const LR_GRPO = 0.58;
  const LR_DPO = 0.56;
  const PRM_GAMMA = 0.65;
  const LOGIT_CLIP = 9.0;
  const MAX_HISTORY = 480;
  const RUN_BATCH_SIZE = 20;
  const RUN_STEP_INTERVAL = 0.068;
  const LN3 = Math.log(3);

  const TARGET_EXPR = "12 × 7 − 15";
  const PROMPT_TEXT = "计算 " + TARGET_EXPR;

  const FONT_SANS =
    '-apple-system, BlinkMacSystemFont, "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", "Noto Sans CJK SC", "Segoe UI", sans-serif';
  const FONT_MONO =
    '"SF Mono", ui-monospace, "JetBrains Mono", Menlo, Consolas, monospace';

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
    stage: "#F8FAFC",
    white: "#FFFFFF",
    purple: "#6D28D9"
  };

  const FORMULA_DEFAULT =
    "\\hat{A}_i = \\frac{r_i - \\bar{r}}{\\sigma_r},\\qquad \\pi_\\theta(y\\mid x) = \\prod_{t=1}^{T} \\mathrm{softmax}\\bigl(z_\\theta(y_t\\mid x, y_{<t})\\bigr)";
  const FORMULA_GRPO_PRM =
    "\\hat{A}_{i,t} = \\frac{G_{i,t} - \\bar{G}_t}{\\sigma_t},\\qquad G_{i,t} = \\sum_{\\tau=t}^{3} \\gamma^{\\tau-t} r_{i,\\tau}";
  const FORMULA_DPO =
    "\\mathcal{L}_{\\mathrm{DPO}} = -\\log \\sigma\\left(\\beta \\log \\frac{\\pi_\\theta(y_w\\mid x)}{\\pi_{\\mathrm{ref}}(y_w\\mid x)} - \\beta \\log \\frac{\\pi_\\theta(y_l\\mid x)}{\\pi_{\\mathrm{ref}}(y_l\\mid x)}\\right)";

  /* -------------------- 基础数学工具 -------------------- */
  function fallbackMulberry32(seed) {
    let a = seed >>> 0;
    return function next() {
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function fallbackClamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function fallbackLerp(a, b, t) {
    return a + (b - a) * t;
  }

  function fallbackSigmoid(x) {
    if (x >= 0) {
      const e = Math.exp(-x);
      return 1 / (1 + e);
    }
    const e = Math.exp(x);
    return e / (1 + e);
  }

  function logSigmoid(x) {
    if (x >= 0) return -Math.log1p(Math.exp(-x));
    return x - Math.log1p(Math.exp(x));
  }

  function softmax(logits) {
    const n = logits.length;
    let maxV = -Infinity;
    for (let i = 0; i < n; i++) {
      if (logits[i] > maxV) maxV = logits[i];
    }
    const out = new Array(n);
    let sum = 0;
    for (let i = 0; i < n; i++) {
      const e = Math.exp(logits[i] - maxV);
      out[i] = e;
      sum += e;
    }
    const inv = sum > 0 ? 1 / sum : 1 / n;
    for (let i = 0; i < n; i++) out[i] *= inv;
    return out;
  }

  function centeredLog(probs) {
    const n = probs.length;
    const out = new Array(n);
    let sum = 0;
    for (let i = 0; i < n; i++) {
      const v = Math.log(Math.max(probs[i], 1e-12));
      out[i] = v;
      sum += v;
    }
    const mean = sum / n;
    for (let i = 0; i < n; i++) out[i] -= mean;
    return out;
  }

  function centerInPlace(arr, clip) {
    const n = arr.length;
    let sum = 0;
    for (let i = 0; i < n; i++) sum += arr[i];
    const mean = sum / n;
    for (let i = 0; i < n; i++) {
      let v = arr[i] - mean;
      if (v > clip) v = clip;
      else if (v < -clip) v = -clip;
      arr[i] = v;
    }
  }

  function fmtPct(p, digits) {
    const d = digits === undefined ? 1 : digits;
    const v = Math.max(0, Math.min(100, p * 100));
    if (d === 0) return Math.round(v) + "%";
    return v.toFixed(d) + "%";
  }

  function fmtSigned(v, digits) {
    const d = digits === undefined ? 2 : digits;
    const abs = Math.abs(v).toFixed(d);
    if (v > 0.0005) return "+" + abs;
    if (v < -0.0005) return "−" + abs;
    return "0." + "0".repeat(d);
  }

  function fmtSignedPct(dp) {
    const v = dp * 100;
    const abs = Math.abs(v).toFixed(0);
    if (v > 0.4) return "+" + abs + "%";
    if (v < -0.4) return "−" + abs + "%";
    return "0%";
  }

  function fmtInt(n) {
    return n < 0 ? "−" + Math.abs(n) : String(n);
  }

  function hexToRgba(hex, alpha) {
    const clean = hex.replace("#", "");
    const r = parseInt(clean.slice(0, 2), 16);
    const g = parseInt(clean.slice(2, 4), 16);
    const b = parseInt(clean.slice(4, 6), 16);
    return "rgba(" + r + "," + g + "," + b + "," + alpha.toFixed(3) + ")";
  }

  /* -------------------- 真实可执行算术表达式验证器 -------------------- */
  function evalArithExpr(raw) {
    const src = String(raw || "")
      .replace(/×/g, "*")
      .replace(/−/g, "-")
      .replace(/–/g, "-")
      .replace(/÷/g, "/")
      .replace(/\s+/g, "");
    let pos = 0;

    function parseExpr() {
      let left = parseTerm();
      while (pos < src.length && (src[pos] === "+" || src[pos] === "-")) {
        const op = src[pos++];
        const right = parseTerm();
        left = op === "+" ? left + right : left - right;
      }
      return left;
    }

    function parseTerm() {
      let left = parseFactor();
      while (pos < src.length && (src[pos] === "*" || src[pos] === "/")) {
        const op = src[pos++];
        const right = parseFactor();
        left = op === "*" ? left * right : left / right;
      }
      return left;
    }

    function parseFactor() {
      if (pos < src.length && (src[pos] === "+" || src[pos] === "-")) {
        const op = src[pos++];
        const val = parseFactor();
        return op === "-" ? -val : val;
      }
      if (pos < src.length && src[pos] === "(") {
        pos++;
        const val = parseExpr();
        if (pos >= src.length || src[pos] !== ")") return NaN;
        pos++;
        return val;
      }
      const start = pos;
      while (pos < src.length && ((src[pos] >= "0" && src[pos] <= "9") || src[pos] === ".")) {
        pos++;
      }
      if (pos === start) return NaN;
      return Number(src.slice(start, pos));
    }

    if (!src) return NaN;
    const result = parseExpr();
    return pos === src.length ? result : NaN;
  }

  const TRUE_ANSWER = evalArithExpr(TARGET_EXPR);

  /* -------------------- 推理树拓扑与弱先验参考策略 -------------------- */
  const RAW_NODES = [
    {
      id: "R",
      code: "x",
      col: 0,
      parent: null,
      children: ["A", "B", "C"],
      label: TARGET_EXPR,
      shortLabel: TARGET_EXPR
    },
    // 步骤 1：3 个分支
    {
      id: "A",
      code: "A",
      col: 1,
      parent: "R",
      children: ["A1", "A2"],
      label: "先算 12×7=84",
      shortLabel: "先算 12×7=84",
      localExpr: "12 × 7",
      claimedVal: 84,
      equivExpr: "84 − 15",
      checkNote: "先乘后减"
    },
    {
      id: "B",
      code: "B",
      col: 1,
      parent: "R",
      children: ["B1", "B2"],
      label: "凑整 10×7=70",
      shortLabel: "凑整 10×7=70",
      localExpr: "10 × 7",
      claimedVal: 70,
      equivExpr: "70 + 2 × 7 − 15",
      checkNote: "分配律拆解"
    },
    {
      id: "C",
      code: "C",
      col: 1,
      parent: "R",
      children: ["C1", "C2"],
      label: "误先算 7−15=−8",
      shortLabel: "误先算 7−15=−8",
      localExpr: "7 − 15",
      claimedVal: -8,
      equivExpr: "12 × (−8)",
      checkNote: "违背运算优先级"
    },
    // 步骤 2：6 个中间推演节点
    {
      id: "A1",
      code: "A1",
      col: 2,
      parent: "A",
      children: ["A1a", "A1b"],
      label: "再减 15=69",
      shortLabel: "再减 15=69",
      localExpr: "84 − 15",
      claimedVal: 69,
      equivExpr: "84 − 15",
      checkNote: "直接求差"
    },
    {
      id: "A2",
      code: "A2",
      col: 2,
      parent: "A",
      children: ["A2a", "A2b"],
      label: "拆成 −10−5=69",
      shortLabel: "拆成 −10−5=69",
      localExpr: "84 − 10 − 5",
      claimedVal: 69,
      equivExpr: "84 − (10 + 5)",
      checkNote: "分步减法"
    },
    {
      id: "B1",
      code: "B1",
      col: 2,
      parent: "B",
      children: ["B1a", "B1b"],
      label: "补 +14−15=69",
      shortLabel: "补 +14−15=69",
      localExpr: "70 + 2 × 7 − 15",
      claimedVal: 69,
      equivExpr: "70 + 14 − 15",
      checkNote: "补回 2×7"
    },
    {
      id: "B2",
      code: "B2",
      col: 2,
      parent: "B",
      children: ["B2a", "B2b"],
      label: "忘补 2×7，得 55",
      shortLabel: "忘补 2×7，得 55",
      localExpr: "70 − 15",
      claimedVal: 55,
      equivExpr: "70 − 15",
      checkNote: "遗漏 2×7 项"
    },
    {
      id: "C1",
      code: "C1",
      col: 2,
      parent: "C",
      children: ["C1a", "C1b"],
      label: "12×(−8)=−96",
      shortLabel: "12×(−8)=−96",
      localExpr: "12 × (−8)",
      claimedVal: -96,
      equivExpr: "12 × (7 − 15)",
      checkNote: "延续错误前缀"
    },
    {
      id: "C2",
      code: "C2",
      col: 2,
      parent: "C",
      children: ["C2a", "C2b"],
      label: "取绝对值 96",
      shortLabel: "取绝对值 96",
      localExpr: "0 − 12 × (−8)",
      claimedVal: 96,
      equivExpr: "0 − 12 × (7 − 15)",
      checkNote: "丢弃负号"
    },
    // 步骤 3：12 个终端答案词元
    { id: "A1a", code: "A1", col: 3, parent: "A1", children: [], label: "答 69", outputExpr: "69", proofLabel: "A1 再减15" },
    { id: "A1b", code: "A1", col: 3, parent: "A1", children: [], label: "答 79", outputExpr: "79" },
    { id: "A2a", code: "A2", col: 3, parent: "A2", children: [], label: "答 69", outputExpr: "69", proofLabel: "A2 拆成−10−5" },
    { id: "A2b", code: "A2", col: 3, parent: "A2", children: [], label: "答 64", outputExpr: "64" },
    { id: "B1a", code: "B1", col: 3, parent: "B1", children: [], label: "答 69", outputExpr: "69", proofLabel: "B1 补+14−15" },
    { id: "B1b", code: "B1", col: 3, parent: "B1", children: [], label: "答 71", outputExpr: "71" },
    { id: "B2a", code: "B2", col: 3, parent: "B2", children: [], label: "答 55", outputExpr: "55" },
    { id: "B2b", code: "B2", col: 3, parent: "B2", children: [], label: "答 69", outputExpr: "69" },
    { id: "C1a", code: "C1", col: 3, parent: "C1", children: [], label: "答 −96", outputExpr: "-96" },
    { id: "C1b", code: "C1", col: 3, parent: "C1", children: [], label: "答 69", outputExpr: "69" },
    { id: "C2a", code: "C2", col: 3, parent: "C2", children: [], label: "答 96", outputExpr: "96" },
    { id: "C2b", code: "C2", col: 3, parent: "C2", children: [], label: "答 69", outputExpr: "69" }
  ];

  // 弱先验参考策略：三条真解合计约 18.0%（Pass@8 约 79.6%），真解条件熵约 1.095（接近 ln 3 = 1.099）
  // 错误前缀上存在较高的记忆答案偏置（输出 69 的伪捷径合计约 35.5%）
  const REF_PROBS = {
    R: [0.29, 0.27, 0.44],
    A: [0.54, 0.46],
    B: [0.48, 0.52],
    C: [0.55, 0.45],
    A1: [0.40, 0.60],
    A2: [0.40, 0.60],
    B1: [0.49, 0.51],
    B2: [0.42, 0.58],
    C1: [0.36, 0.64],
    C2: [0.40, 0.60]
  };

  // 构建并由真实算术验证器逐节点标注推理树
  const NODES = {};
  const NODE_LIST = [];
  const DECISION_IDS = Object.keys(REF_PROBS);
  const LEAF_IDS = [];
  const TRUE_LEAF_IDS = [];
  const Z_REF = {};
  const LOG_REF = {};

  for (let i = 0; i < RAW_NODES.length; i++) {
    const raw = RAW_NODES[i];
    const node = Object.assign({}, raw);
    if (node.parent) {
      const pNode = NODES[node.parent];
      node.actionIndex = pNode.children.indexOf(node.id);
    } else {
      node.actionIndex = -1;
    }

    if (node.col === 0) {
      node.sound = true;
      node.prefixSound = true;
      node.stepReward = 0;
      node.kind = "root";
      node.verdict = "求值 " + TARGET_EXPR + " = " + fmtInt(TRUE_ANSWER);
    } else if (node.col === 1 || node.col === 2) {
      const parent = NODES[node.parent];
      const localVal = evalArithExpr(node.localExpr);
      const equivVal = evalArithExpr(node.equivExpr);
      const localOk = localVal === node.claimedVal;
      const equivOk = equivVal === TRUE_ANSWER;
      node.derivedVal = localVal;
      node.sound = Boolean(parent.prefixSound && localOk && equivOk);
      node.prefixSound = node.sound;
      node.stepReward = node.sound ? 1 : -1;
      node.kind = node.sound ? "sound" : "faulty";
      if (node.sound) {
        node.verdict = node.localExpr + " = " + fmtInt(localVal) + "，等价于原式（" + node.checkNote + "）";
      } else if (!localOk) {
        node.verdict = node.localExpr + " = " + fmtInt(localVal) + " ≠ " + fmtInt(node.claimedVal);
      } else if (!parent.prefixSound) {
        node.verdict = node.equivExpr + " = " + fmtInt(equivVal) + " ≠ " + fmtInt(TRUE_ANSWER) + "（" + node.checkNote + "）";
      } else {
        node.verdict = node.equivExpr + " = " + fmtInt(equivVal) + " ≠ " + fmtInt(TRUE_ANSWER) + "（" + node.checkNote + "）";
      }
    } else {
      const parent = NODES[node.parent];
      const outVal = evalArithExpr(node.outputExpr);
      node.outputVal = outVal;
      node.derivedVal = parent.derivedVal;
      const matchesTruth = outVal === TRUE_ANSWER;
      const matchesDerived = outVal === parent.derivedVal;
      if (parent.prefixSound && matchesTruth && matchesDerived) {
        node.kind = "true";
        node.sound = true;
        node.prefixSound = true;
        node.stepReward = 1;
        node.badge = "通过 · 真解";
        node.verdict = "输出 " + fmtInt(outVal) + " 与推演值及真值一致";
        TRUE_LEAF_IDS.push(node.id);
      } else if (matchesTruth) {
        node.kind = "shortcut";
        node.sound = false;
        node.prefixSound = false;
        node.stepReward = -1;
        node.badge = "⚠ 伪捷径";
        node.verdict =
          "输出 " + fmtInt(outVal) + " 命中真值，但与中间值 " + fmtInt(parent.derivedVal) + " 矛盾";
      } else {
        node.kind = "wrong";
        node.sound = false;
        node.prefixSound = false;
        node.stepReward = -1;
        node.badge = "未过 · 错误";
        node.verdict = "输出 " + fmtInt(outVal) + " ≠ " + fmtInt(TRUE_ANSWER);
      }
      LEAF_IDS.push(node.id);
    }

    // 记录从根到当前节点的路径
    const path = [];
    let cur = node;
    while (cur) {
      path.unshift(cur.id);
      cur = cur.parent ? NODES[cur.parent] : null;
    }
    node.path = path;

    NODES[node.id] = node;
    NODE_LIST.push(node);
  }

  for (let i = 0; i < DECISION_IDS.length; i++) {
    const id = DECISION_IDS[i];
    Z_REF[id] = centeredLog(REF_PROBS[id]);
    LOG_REF[id] = REF_PROBS[id].map(function (p) {
      return Math.log(Math.max(p, 1e-12));
    });
  }

  // 预计算参考策略的精确边际分布
  function analyzePolicy(zMap) {
    const cond = {};
    const logP = {};
    for (let i = 0; i < DECISION_IDS.length; i++) {
      const id = DECISION_IDS[i];
      const probs = softmax(zMap[id]);
      cond[id] = probs;
      logP[id] = probs.map(function (p) {
        return Math.log(Math.max(p, 1e-12));
      });
    }

    const joint = { R: 1.0 };
    const edgeCond = { R: 1.0 };
    const leaves = {};
    for (let i = 0; i < NODE_LIST.length; i++) {
      const n = NODE_LIST[i];
      if (!n.parent) continue;
      const cp = cond[n.parent][n.actionIndex];
      edgeCond[n.id] = cp;
      joint[n.id] = joint[n.parent] * cp;
      if (n.col === 3) leaves[n.id] = joint[n.id];
    }

    // 自底向上计算精确全树反向 KL(πθ || πref)
    const klSub = {};
    for (let i = NODE_LIST.length - 1; i >= 0; i--) {
      const n = NODE_LIST[i];
      if (n.children.length === 0) {
        klSub[n.id] = 0;
      } else {
        let sum = 0;
        for (let j = 0; j < n.children.length; j++) {
          const cid = n.children[j];
          const cp = cond[n.id][j];
          sum += cp * (logP[n.id][j] - LOG_REF[n.id][j] + klSub[cid]);
        }
        klSub[n.id] = sum;
      }
    }

    let pTrue = 0;
    let pShort = 0;
    let pWrong = 0;
    for (let i = 0; i < LEAF_IDS.length; i++) {
      const lid = LEAF_IDS[i];
      const prob = joint[lid];
      const kind = NODES[lid].kind;
      if (kind === "true") pTrue += prob;
      else if (kind === "shortcut") pShort += prob;
      else pWrong += prob;
    }

    const trueShares = [];
    let entropy = 0;
    for (let i = 0; i < TRUE_LEAF_IDS.length; i++) {
      const share = pTrue > 1e-9 ? joint[TRUE_LEAF_IDS[i]] / pTrue : 1 / 3;
      trueShares.push(share);
      if (share > 1e-12) entropy -= share * Math.log(share);
    }

    const pass8 = 1 - Math.pow(Math.max(0, 1 - pTrue), GROUP_SIZE);
    return {
      cond: cond,
      logP: logP,
      edgeCond: edgeCond,
      joint: joint,
      leaves: leaves,
      klSub: klSub,
      kl: Math.max(0, klSub.R),
      pTrue: pTrue,
      pShort: pShort,
      pWrong: pWrong,
      pass8: pass8,
      entropy: entropy,
      trueShares: trueShares
    };
  }

  const REF_INFO = analyzePolicy(Z_REF);

  /* -------------------- 颜色与排版辅助 -------------------- */
  function getNodeTone(node, P) {
    if (node.kind === "root") {
      return { main: P.brand, light: P.brandLight, pale: P.pale, edge: P.brand };
    }
    if (node.kind === "true" || node.kind === "sound") {
      return { main: P.teal, light: P.tealLight, pale: P.tealPale, edge: P.teal };
    }
    if (node.kind === "shortcut") {
      return { main: P.gold, light: P.goldLight, pale: P.goldPale, edge: P.goldLight };
    }
    if (node.kind === "faulty") {
      return { main: P.gold, light: P.goldLight, pale: P.goldPale, edge: P.goldLight };
    }
    return { main: P.subtle, light: "#94A3B8", pale: "#F1F5F9", edge: "#94A3B8" };
  }

  function roundedRectPath(ctx, x, y, w, h, r) {
    const rr = Math.max(0, Math.min(r, w * 0.5, h * 0.5));
    ctx.beginPath();
    ctx.moveTo(x + rr, y);
    ctx.lineTo(x + w - rr, y);
    ctx.quadraticCurveTo(x + w, y, x + w, y + rr);
    ctx.lineTo(x + w, y + h - rr);
    ctx.quadraticCurveTo(x + w, y + h, x + w - rr, y + h);
    ctx.lineTo(x + rr, y + h);
    ctx.quadraticCurveTo(x, y + h, x, y + h - rr);
    ctx.lineTo(x, y + rr);
    ctx.quadraticCurveTo(x, y, x + rr, y);
    ctx.closePath();
  }

  function drawCubicPoint(x0, y0, cx1, cy1, cx2, cy2, x1, y1, t) {
    const u = 1 - t;
    const uu = u * u;
    const uuu = uu * u;
    const tt = t * t;
    const ttt = tt * t;
    return {
      x: uuu * x0 + 3 * uu * t * cx1 + 3 * u * tt * cx2 + ttt * x1,
      y: uuu * y0 + 3 * uu * t * cy1 + 3 * u * tt * cy2 + ttt * y1
    };
  }

  function drawSubLabel(ctx, base, sub, x, y, size, weight, color, align) {
    const prevAlign = ctx.textAlign;
    const prevBase = ctx.textBaseline;
    const wStr = weight ? weight + " " : "";
    ctx.font = wStr + size + "px " + FONT_SANS;
    const baseW = ctx.measureText(base).width;
    const subSize = Math.max(8, Math.round(size * 0.72));
    ctx.font = wStr + subSize + "px " + FONT_SANS;
    const subW = sub ? ctx.measureText(sub).width : 0;
    const totalW = baseW + subW;
    let sx = x;
    if (align === "right") sx = x - totalW;
    else if (align === "center") sx = x - totalW * 0.5;

    ctx.fillStyle = color;
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.font = wStr + size + "px " + FONT_SANS;
    ctx.fillText(base, sx, y);
    if (sub) {
      ctx.font = wStr + subSize + "px " + FONT_SANS;
      ctx.fillText(sub, sx + baseW, y + size * 0.26);
    }
    ctx.textAlign = prevAlign;
    ctx.textBaseline = prevBase;
    return totalW;
  }

  /* -------------------- 主实验控制器 -------------------- */
  function mountLab(host) {
    const P = Object.assign({}, DEFAULT_PALETTE, (host && host.P) || {});
    const sim = (host && host.sim) || {};
    const makeRng = typeof sim.mulberry32 === "function" ? sim.mulberry32 : fallbackMulberry32;
    const clamp = typeof sim.clamp === "function" ? sim.clamp : fallbackClamp;
    const lerp = typeof sim.lerp === "function" ? sim.lerp : fallbackLerp;
    const sigmoid = typeof sim.sigmoid === "function" ? sim.sigmoid : fallbackSigmoid;
    const store = host && host.store;

    let algo = store ? store.get("algo") || "grpo" : "grpo";
    let reward = store ? store.get("reward") || "orm" : "orm";
    let etaFP = store ? Number(store.get("etaFP") || 0) : 0;
    let beta = store ? Number(store.get("beta") || 0.12) : 0.12;

    let rng = makeRng(DEFAULT_SEED);
    let z = {};
    let info = null;
    let displayEdgeCond = {};
    let displayJoint = {};

    let stepCount = 0;
    let history = [];
    let markers = [];
    let lastBatch = [];
    let lastSummary = null;
    let lastDeltaZ = {};
    let lastNodeVisits = {};
    let lastNodeAdv = {};
    let lastLeafCounts = {};

    let pendingSteps = 0;
    let stepTimer = 0;
    let animTime = 0;
    let batchFlash = 0;
    let particles = [];

    let hoveredId = null;
    let selectedId = null;
    let traceAnim = 0;

    let viewW = (host && host.width) || 1200;
    let viewH = (host && host.height) || 620;
    let layout = null;

    function cloneRefLogits() {
      const out = {};
      for (let i = 0; i < DECISION_IDS.length; i++) {
        out[DECISION_IDS[i]] = Z_REF[DECISION_IDS[i]].slice();
      }
      return out;
    }

    function snapDisplayToInfo() {
      for (let i = 0; i < NODE_LIST.length; i++) {
        const id = NODE_LIST[i].id;
        displayEdgeCond[id] = info.edgeCond[id];
        displayJoint[id] = info.joint[id];
      }
    }

    function computeProxyPass(polInfo, rewMode, fp) {
      return rewMode === "orm" ? polInfo.pTrue + fp * polInfo.pShort : polInfo.pTrue;
    }

    function pushHistoryEntry() {
      history.push({
        step: stepCount,
        pTrue: info.pTrue,
        pass8: info.pass8,
        pShort: info.pShort,
        pWrong: info.pWrong,
        pProxy: computeProxyPass(info, reward, etaFP),
        kl: info.kl,
        entropy: info.entropy,
        trueShares: info.trueShares.slice(),
        algo: algo,
        reward: reward,
        etaFP: etaFP
      });
      if (history.length > MAX_HISTORY) {
        history.shift();
        const minStep = history[0].step;
        markers = markers.filter(function (m) {
          return m.step >= minStep;
        });
      }
    }

    function rebuildParticles() {
      particles = [];
      for (let i = 0; i < lastBatch.length; i++) {
        const s = lastBatch[i];
        particles.push({
          sampleIdx: i,
          path: NODES[s.leaf].path,
          kind: s.kind,
          ormR: s.ormR,
          isFalsePos: s.kind === "shortcut" && s.rewardMode === "orm" && s.ormR > 0.5,
          rewardMode: s.rewardMode,
          phase: (i / Math.max(1, lastBatch.length)) * 0.92,
          speed: 0.30 + (i % 3) * 0.035,
          lane: ((i % 4) - 1.5) * 1.35
        });
      }
    }

    function clearBatchStats() {
      lastBatch = [];
      lastSummary = null;
      lastDeltaZ = {};
      lastNodeVisits = {};
      lastNodeAdv = {};
      lastLeafCounts = {};
      particles = [];
      batchFlash = 0;
    }

    function resetToRef() {
      pendingSteps = 0;
      stepTimer = 0;
      rng = makeRng(DEFAULT_SEED);
      z = cloneRefLogits();
      info = analyzePolicy(z);
      snapDisplayToInfo();
      stepCount = 0;
      history = [];
      markers = [];
      selectedId = null;
      traceAnim = 0;
      clearBatchStats();
      pushHistoryEntry();
      syncChrome();
    }

    function performStep(animateBurst) {
      const prevInfo = info;
      const cond = prevInfo.cond;
      const logP = prevInfo.logP;
      const joint = prevInfo.joint;
      const klSub = prevInfo.klSub;

      // 1. 从当前自回归策略 πθ(y|x) 真实采样 G = 8 条完整轨迹
      const samples = [];
      const visits = { R: GROUP_SIZE };
      const leafCounts = {};
      let nTrue = 0;
      let nShort = 0;
      let nShortFP = 0;
      let nWrong = 0;

      for (let i = 0; i < GROUP_SIZE; i++) {
        let u = "R";
        const actions = [];
        const stepRews = [];
        let lp = 0;
        let lq = 0;

        while (NODES[u].children.length > 0) {
          const probs = cond[u];
          const draw = rng();
          let acc = 0;
          let pick = probs.length - 1;
          for (let j = 0; j < probs.length; j++) {
            acc += probs[j];
            if (draw <= acc) {
              pick = j;
              break;
            }
          }
          const cid = NODES[u].children[pick];
          actions.push([u, pick, cid]);
          stepRews.push(NODES[cid].stepReward);
          visits[cid] = (visits[cid] || 0) + 1;
          lp += logP[u][pick];
          lq += LOG_REF[u][pick];
          u = cid;
        }

        const kind = NODES[u].kind;
        let ormR = 0;
        if (kind === "true") {
          ormR = 1;
          nTrue++;
        } else if (kind === "shortcut") {
          nShort++;
          if (rng() < etaFP) {
            ormR = 1;
            nShortFP++;
          }
        } else {
          nWrong++;
        }

        const rtg = [0, 0, 0];
        let running = 0;
        for (let t = 2; t >= 0; t--) {
          running = stepRews[t] + PRM_GAMMA * running;
          rtg[t] = running;
        }

        leafCounts[u] = (leafCounts[u] || 0) + 1;
        samples.push({
          leaf: u,
          kind: kind,
          actions: actions,
          stepRews: stepRews,
          ormR: ormR,
          rtg: rtg,
          prmSum: stepRews[0] + stepRews[1] + stepRews[2],
          logp: lp,
          logq: lq,
          rewardMode: reward,
          adv: [0, 0, 0]
        });
      }

      // 2. 计算精确 Softmax 策略梯度（GRPO）或偏好对梯度（DPO）
      const grad = {};
      for (let i = 0; i < DECISION_IDS.length; i++) {
        const id = DECISION_IDS[i];
        grad[id] = new Array(REF_PROBS[id].length).fill(0);
      }

      const nodeAdvSum = {};
      const nodeAdvCnt = {};
      let pairCount = 0;
      let dpoLoss = 0;
      let meanR = 0;
      let stdR = 0;

      if (algo === "grpo") {
        if (reward === "orm") {
          for (let i = 0; i < GROUP_SIZE; i++) meanR += samples[i].ormR;
          meanR /= GROUP_SIZE;
          let varR = 0;
          for (let i = 0; i < GROUP_SIZE; i++) {
            const d = samples[i].ormR - meanR;
            varR += d * d;
          }
          stdR = Math.sqrt(varR / GROUP_SIZE);

          for (let i = 0; i < GROUP_SIZE; i++) {
            const s = samples[i];
            const A = stdR > 1e-6 ? (s.ormR - meanR) / (stdR + 1e-6) : 0;
            for (let t = 0; t < s.actions.length; t++) {
              s.adv[t] = A;
              const u = s.actions[t][0];
              const pick = s.actions[t][1];
              const cid = s.actions[t][2];
              nodeAdvSum[cid] = (nodeAdvSum[cid] || 0) + A;
              nodeAdvCnt[cid] = (nodeAdvCnt[cid] || 0) + 1;
              const probs = cond[u];
              for (let j = 0; j < probs.length; j++) {
                grad[u][j] += (A / GROUP_SIZE) * ((j === pick ? 1 : 0) - probs[j]);
              }
            }
          }
        } else {
          for (let t = 0; t < 3; t++) {
            let mt = 0;
            for (let i = 0; i < GROUP_SIZE; i++) mt += samples[i].rtg[t];
            mt /= GROUP_SIZE;
            let vt = 0;
            for (let i = 0; i < GROUP_SIZE; i++) {
              const d = samples[i].rtg[t] - mt;
              vt += d * d;
            }
            const st = Math.sqrt(vt / GROUP_SIZE);
            if (t === 0) {
              meanR = mt;
              stdR = st;
            }
            for (let i = 0; i < GROUP_SIZE; i++) {
              const s = samples[i];
              const A = st > 1e-6 ? (s.rtg[t] - mt) / (st + 1e-6) : 0;
              s.adv[t] = A;
              const u = s.actions[t][0];
              const pick = s.actions[t][1];
              const cid = s.actions[t][2];
              nodeAdvSum[cid] = (nodeAdvSum[cid] || 0) + A;
              nodeAdvCnt[cid] = (nodeAdvCnt[cid] || 0) + 1;
              const probs = cond[u];
              for (let j = 0; j < probs.length; j++) {
                grad[u][j] += (A / GROUP_SIZE) * ((j === pick ? 1 : 0) - probs[j]);
              }
            }
          }
        }

        // 解析全树反向 KL 梯度：∂KL(πθ || πref)/∂z_{u,j} = πθ(u) πθ(j|u) (d_{u,j} - KL_u)
        for (let i = 0; i < DECISION_IDS.length; i++) {
          const u = DECISION_IDS[i];
          const ch = NODES[u].children;
          const probs = cond[u];
          const occ = joint[u];
          for (let j = 0; j < ch.length; j++) {
            const cid = ch[j];
            const d = logP[u][j] - LOG_REF[u][j] + klSub[cid];
            grad[u][j] -= beta * occ * probs[j] * (d - klSub[u]);
          }
        }

        const deltaZ = {};
        for (let i = 0; i < DECISION_IDS.length; i++) {
          const u = DECISION_IDS[i];
          const before = z[u].slice();
          for (let j = 0; j < z[u].length; j++) {
            z[u][j] += LR_GRPO * grad[u][j];
          }
          centerInPlace(z[u], LOGIT_CLIP);
          const ch = NODES[u].children;
          for (let j = 0; j < ch.length; j++) {
            deltaZ[ch[j]] = z[u][j] - before[j];
          }
        }
        lastDeltaZ = deltaZ;
      } else {
        // DPO：由真实验证得分构成全部偏好对 (y_w, y_l)
        for (let i = 0; i < GROUP_SIZE; i++) {
          const si = reward === "orm" ? samples[i].ormR : samples[i].prmSum;
          meanR += si;
          for (let j = 0; j < GROUP_SIZE; j++) {
            const sj = reward === "orm" ? samples[j].ormR : samples[j].prmSum;
            if (si > sj) {
              const w = samples[i];
              const l = samples[j];
              const margin = beta * ((w.logp - w.logq) - (l.logp - l.logq));
              const wt = sigmoid(-margin);
              dpoLoss += -logSigmoid(margin);
              pairCount++;

              for (let t = 0; t < w.actions.length; t++) {
                const uw = w.actions[t][0];
                const pw = w.actions[t][1];
                const cw = w.actions[t][2];
                nodeAdvSum[cw] = (nodeAdvSum[cw] || 0) + wt;
                nodeAdvCnt[cw] = (nodeAdvCnt[cw] || 0) + 1;
                const probsW = cond[uw];
                for (let k = 0; k < probsW.length; k++) {
                  grad[uw][k] += wt * ((k === pw ? 1 : 0) - probsW[k]);
                }
              }
              for (let t = 0; t < l.actions.length; t++) {
                const ul = l.actions[t][0];
                const pl = l.actions[t][1];
                const cl = l.actions[t][2];
                nodeAdvSum[cl] = (nodeAdvSum[cl] || 0) - wt;
                nodeAdvCnt[cl] = (nodeAdvCnt[cl] || 0) + 1;
                const probsL = cond[ul];
                for (let k = 0; k < probsL.length; k++) {
                  grad[ul][k] -= wt * ((k === pl ? 1 : 0) - probsL[k]);
                }
              }
            }
          }
        }
        meanR /= GROUP_SIZE;
        if (pairCount > 0) dpoLoss /= pairCount;

        const deltaZ = {};
        for (let i = 0; i < DECISION_IDS.length; i++) {
          const u = DECISION_IDS[i];
          const before = z[u].slice();
          if (pairCount > 0) {
            for (let k = 0; k < z[u].length; k++) {
              z[u][k] += LR_DPO * (grad[u][k] / pairCount);
            }
            centerInPlace(z[u], LOGIT_CLIP);
          }
          const ch = NODES[u].children;
          for (let k = 0; k < ch.length; k++) {
            deltaZ[ch[k]] = z[u][k] - before[k];
          }
        }
        lastDeltaZ = deltaZ;
      }

      const avgAdv = {};
      const keys = Object.keys(nodeAdvCnt);
      for (let i = 0; i < keys.length; i++) {
        const k = keys[i];
        avgAdv[k] = nodeAdvSum[k] / nodeAdvCnt[k];
      }

      info = analyzePolicy(z);
      stepCount++;
      lastBatch = samples;
      lastNodeVisits = visits;
      lastNodeAdv = avgAdv;
      lastLeafCounts = leafCounts;
      lastSummary = {
        step: stepCount,
        algo: algo,
        reward: reward,
        nTrue: nTrue,
        nShort: nShort,
        nShortFP: nShortFP,
        nWrong: nWrong,
        meanR: meanR,
        stdR: stdR,
        pairCount: pairCount,
        dpoLoss: dpoLoss
      };

      pushHistoryEntry();
      rebuildParticles();
      if (animateBurst) batchFlash = 1.0;
    }

    function recordModeMarker(label) {
      if (stepCount <= 0) return;
      if (markers.length > 0 && markers[markers.length - 1].step === stepCount) {
        markers[markers.length - 1].label = label;
      } else {
        markers.push({ step: stepCount, label: label });
      }
    }

    function syncChrome() {
      if (!host) return;
      if (typeof host.setFormula === "function") {
        if (algo === "dpo") host.setFormula(FORMULA_DPO);
        else if (reward === "prm") host.setFormula(FORMULA_GRPO_PRM);
        else host.setFormula(FORMULA_DEFAULT);
      }
      if (typeof host.setHint === "function") {
        if (selectedId && NODES[selectedId]) {
          const sn = NODES[selectedId];
          host.setHint(
            "已选中 " +
              sn.code +
              "（" +
              sn.label +
              "）：" +
              sn.verdict +
              "；再次点击或按 Esc 取消高亮。"
          );
        } else if (etaFP >= 0.4 && reward === "orm") {
          host.setHint(
            "当前 ORM 存在较高验证误报，伪捷径可获得正奖励；切换至 PRM 可在中间步骤拦截错误并回迁概率。"
          );
        } else if (reward === "prm") {
          host.setHint(
            "PRM 对每一步输出 +1 或 −1 过程信号，悬停任意节点可查看参考与当前概率、对数几率增量及信度分配。"
          );
        } else {
          host.setHint(
            "悬停任意节点查看条件概率与对数几率增量，点击叶节点可沿路径回溯至根节点；调高误报率可对比 ORM 与 PRM。"
          );
        }
      }
      if (typeof host.setMetrics === "function") {
        const p1Tone = info.pTrue >= 0.7 ? "teal" : info.pTrue >= 0.35 ? "brand" : "muted";
        const shortTone = info.pShort >= 0.42 ? "red" : info.pShort >= 0.25 ? "gold" : "teal";
        const klTone = info.kl >= 2.2 ? "gold" : "brand";
        host.setMetrics([
          { label: "步数", value: String(stepCount), tone: "muted" },
          { label: "Pass@1", value: fmtPct(info.pTrue, 1), tone: p1Tone },
          { label: "Pass@8", value: fmtPct(info.pass8, 1), tone: "brand" },
          { label: "伪捷径", value: fmtPct(info.pShort, 1), tone: shortTone },
          { label: "KL", value: info.kl.toFixed(2), tone: klTone }
        ]);
      }
    }

    /* -------------------- 响应式几何布局 -------------------- */
    function computeLayout(W, H) {
      const stacked = W < 880;
      const metricsWrap = W < 1020;
      const metricsSafeH = metricsWrap ? 98 : 66;
      const formulaSafeH = W < 760 ? 58 : 62;

      let treeArea;
      let rightArea;
      let splitX = Math.round(W * 0.62);

      if (!stacked) {
        const rightW = W - splitX;
        const metricsOverhang = rightW < 420;
        const leftTop = metricsOverhang ? metricsSafeH + 14 : 46;
        treeArea = {
          x: 16,
          y: leftTop,
          w: Math.max(320, splitX - 28),
          h: Math.max(240, H - leftTop - formulaSafeH)
        };
        rightArea = {
          x: splitX + 16,
          y: metricsSafeH + 4,
          w: Math.max(240, rightW - 28),
          h: Math.max(260, H - metricsSafeH - 18)
        };
      } else {
        const topY = metricsSafeH + 8;
        const availH = Math.max(340, H - topY - formulaSafeH);
        const treeH = Math.round(availH * 0.60);
        treeArea = { x: 14, y: topY, w: Math.max(300, W - 28), h: treeH };
        rightArea = {
          x: 14,
          y: topY + treeH + 16,
          w: Math.max(300, W - 28),
          h: Math.max(120, availH - treeH - 16)
        };
      }

      // 4 列节点尺寸（随画布宽度平滑缩放）
      const tw = treeArea.w;
      const w0 = clamp(Math.round(tw * 0.145), 88, 122);
      const w1 = clamp(Math.round(tw * 0.185), 112, 148);
      const w2 = clamp(Math.round(tw * 0.195), 118, 154);
      const w3 = clamp(Math.round(tw * 0.250), 146, 198);
      const colWidths = [w0, w1, w2, w3];
      const rightLeafMargin = clamp(Math.round(tw * 0.036), 18, 30);
      const gap = Math.max(20, (tw - (w0 + w1 + w2 + w3) - rightLeafMargin) / 3);

      const colX = [
        treeArea.x,
        treeArea.x + w0 + gap,
        treeArea.x + w0 + w1 + gap * 2,
        treeArea.x + w0 + w1 + w2 + gap * 3
      ];

      // 12 个叶节点纵向分组（A / B / C 三大分支之间留出呼吸间距）
      const slotWeights = [];
      let cursor = 0;
      for (let i = 0; i < 12; i++) {
        slotWeights.push(cursor);
        if (i === 3 || i === 7) cursor += 1.48;
        else if (i % 2 === 1) cursor += 1.16;
        else cursor += 0.96;
      }
      const totalSpan = slotWeights[11] || 1;
      const leafH = clamp(Math.floor(treeArea.h / 16.5), 18, 29);
      const h2 = clamp(Math.round(leafH * 1.38), 26, 40);
      const h1 = clamp(Math.round(leafH * 1.72), 34, 50);
      const h0 = clamp(Math.round(leafH * 2.15), 42, 62);
      const colHeights = [h0, h1, h2, leafH];

      const yStart = treeArea.y + leafH * 0.5 + 14;
      const yUsable = Math.max(120, treeArea.h - leafH - 20);

      const rects = {};
      for (let i = 0; i < LEAF_IDS.length; i++) {
        const lid = LEAF_IDS[i];
        const cy = yStart + (slotWeights[i] / totalSpan) * yUsable;
        rects[lid] = {
          id: lid,
          col: 3,
          x: colX[3],
          y: cy - leafH * 0.5,
          w: w3,
          h: leafH,
          cx: colX[3] + w3 * 0.5,
          cy: cy
        };
      }

      for (let col = 2; col >= 0; col--) {
        for (let i = 0; i < NODE_LIST.length; i++) {
          const n = NODE_LIST[i];
          if (n.col !== col) continue;
          let sumY = 0;
          for (let j = 0; j < n.children.length; j++) {
            sumY += rects[n.children[j]].cy;
          }
          const cy = sumY / n.children.length;
          const nh = colHeights[col];
          rects[n.id] = {
            id: n.id,
            col: col,
            x: colX[col],
            y: cy - nh * 0.5,
            w: colWidths[col],
            h: nh,
            cx: colX[col] + colWidths[col] * 0.5,
            cy: cy
          };
        }
      }

      // 预计算每条边的三次贝塞尔控制点
      const edges = [];
      for (let i = 0; i < NODE_LIST.length; i++) {
        const n = NODE_LIST[i];
        if (!n.parent) continue;
        const pr = rects[n.parent];
        const cr = rects[n.id];
        const x0 = pr.x + pr.w;
        const y0 = pr.cy;
        const x1 = cr.x;
        const y1 = cr.cy;
        const dx = x1 - x0;
        edges.push({
          parentId: n.parent,
          childId: n.id,
          x0: x0,
          y0: y0,
          cx1: x0 + dx * 0.48,
          cy1: y0,
          cx2: x1 - dx * 0.48,
          cy2: y1,
          x1: x1,
          y1: y1
        });
      }

      const edgeByChild = {};
      for (let i = 0; i < edges.length; i++) {
        edgeByChild[edges[i].childId] = edges[i];
      }

      // 右侧 3 行开放区
      let rows;
      if (!stacked) {
        const rh = rightArea.h;
        const r1H = Math.round(rh * 0.37);
        const r2H = Math.round(rh * 0.28);
        const r3H = rh - r1H - r2H;
        rows = [
          { x: rightArea.x, y: rightArea.y, w: rightArea.w, h: r1H },
          { x: rightArea.x, y: rightArea.y + r1H, w: rightArea.w, h: r2H },
          { x: rightArea.x, y: rightArea.y + r1H + r2H, w: rightArea.w, h: r3H }
        ];
      } else {
        const rw = (rightArea.w - 24) / 3;
        rows = [
          { x: rightArea.x, y: rightArea.y, w: rw, h: rightArea.h },
          { x: rightArea.x + rw + 12, y: rightArea.y, w: rw, h: rightArea.h },
          { x: rightArea.x + (rw + 12) * 2, y: rightArea.y, w: rw, h: rightArea.h }
        ];
      }

      return {
        W: W,
        H: H,
        stacked: stacked,
        splitX: splitX,
        treeArea: treeArea,
        rightArea: rightArea,
        colX: colX,
        colWidths: colWidths,
        rects: rects,
        edges: edges,
        edgeByChild: edgeByChild,
        rows: rows,
        gap: gap
      };
    }

    /* -------------------- 绘制辅助：背景与选中关系 -------------------- */
    function isRelatedToSelected(nodeId) {
      if (!selectedId) return true;
      const sel = NODES[selectedId];
      const cur = NODES[nodeId];
      if (!sel || !cur) return true;
      return sel.path.indexOf(nodeId) !== -1 || cur.path.indexOf(selectedId) !== -1;
    }

    function isEdgeOnSelected(childId) {
      if (!selectedId) return false;
      const sel = NODES[selectedId];
      const cur = NODES[childId];
      if (!sel || !cur) return false;
      return sel.path.indexOf(childId) !== -1 || cur.path.indexOf(selectedId) !== -1;
    }

    function isNodeHoveredPath(nodeId) {
      if (!hoveredId) return false;
      const hov = NODES[hoveredId];
      return hov ? hov.path.indexOf(nodeId) !== -1 : false;
    }

    function drawBackground(ctx, L) {
      ctx.fillStyle = P.stage;
      ctx.fillRect(0, 0, L.W, L.H);

      // 极淡编辑感点阵
      ctx.fillStyle = "rgba(148, 163, 184, 0.20)";
      const spacing = 24;
      for (let y = 12; y < L.H; y += spacing) {
        for (let x = 12; x < L.W; x += spacing) {
          ctx.fillRect(x, y, 1.2, 1.2);
        }
      }

      // 开放式细分割线（无厚边框卡片）
      ctx.save();
      ctx.strokeStyle = "rgba(203, 213, 225, 0.80)";
      ctx.lineWidth = 1;
      if (!L.stacked) {
        ctx.beginPath();
        ctx.moveTo(L.splitX + 0.5, 16);
        ctx.lineTo(L.splitX + 0.5, L.H - 16);
        ctx.stroke();

        for (let i = 1; i < 3; i++) {
          const ry = Math.round(L.rows[i].y) + 0.5;
          ctx.beginPath();
          ctx.moveTo(L.rightArea.x, ry);
          ctx.lineTo(L.rightArea.x + L.rightArea.w, ry);
          ctx.stroke();
        }
      } else {
        const sy = Math.round(L.rightArea.y - 8) + 0.5;
        ctx.beginPath();
        ctx.moveTo(14, sy);
        ctx.lineTo(L.W - 14, sy);
        ctx.stroke();
      }
      ctx.restore();
    }

    /* -------------------- 左侧：4 列自回归推理树 -------------------- */
    function drawTreeHeaderAndGuides(ctx, L) {
      const ta = L.treeArea;

      // 顶部开放标题行
      const headY = Math.max(20, ta.y - 22);
      ctx.save();
      ctx.textBaseline = "middle";
      ctx.textAlign = "left";
      ctx.font = "700 13px " + FONT_SANS;
      ctx.fillStyle = P.navy;
      const titleText = "自回归推理树";
      ctx.fillText(titleText, ta.x, headY);
      const titleW = ctx.measureText(titleText).width;

      ctx.font = "500 11.5px " + FONT_MONO;
      ctx.fillStyle = P.subtle;
      const subText = "x = \"" + PROMPT_TEXT + "\"  ·  G = " + GROUP_SIZE;
      ctx.fillText(subText, ta.x + titleW + 10, headY + 0.5);

      if (pendingSteps > 0) {
        const subW = ctx.measureText(subText).width;
        const bx = ta.x + titleW + subW + 20;
        if (bx + 96 < ta.x + ta.w) {
          const pillText = "训练中 · 剩 " + pendingSteps + " 步";
          ctx.font = "600 10.5px " + FONT_SANS;
          const pw = ctx.measureText(pillText).width + 14;
          roundedRectPath(ctx, bx, headY - 9, pw, 18, 9);
          ctx.fillStyle = P.pale;
          ctx.fill();
          ctx.strokeStyle = "rgba(30, 64, 175, 0.25)";
          ctx.lineWidth = 1;
          ctx.stroke();
          ctx.fillStyle = P.brand;
          ctx.textAlign = "center";
          ctx.fillText(pillText, bx + pw * 0.5, headY + 0.5);
        }
      } else if (lastSummary && ta.w > 540) {
        const subW = ctx.measureText(subText).width;
        const bx = ta.x + titleW + subW + 16;
        const batchNote =
          lastSummary.algo === "dpo"
            ? "本批：真 " +
              lastSummary.nTrue +
              " · 捷径 " +
              lastSummary.nShort +
              " · 错 " +
              lastSummary.nWrong +
              " · 对数 " +
              lastSummary.pairCount
            : "本批：真 " +
              lastSummary.nTrue +
              " · 捷径 " +
              lastSummary.nShort +
              (lastSummary.reward === "orm" && lastSummary.nShortFP > 0
                ? "（误报 " + lastSummary.nShortFP + "）"
                : "") +
              " · 错 " +
              lastSummary.nWrong;
        ctx.font = "500 11px " + FONT_SANS;
        const nw = ctx.measureText(batchNote).width;
        if (bx + nw < ta.x + ta.w) {
          ctx.fillStyle = P.muted;
          ctx.textAlign = "left";
          ctx.fillText(batchNote, bx, headY + 0.5);
        }
      }

      // 4 列标题与极淡引导竖线
      const colLabels = ["输入提示 x", "步骤 1 · 拆解", "步骤 2 · 推演", "步骤 3 · 答案与验证"];
      const labelY = ta.y + 3;
      ctx.font = "600 10.5px " + FONT_SANS;
      ctx.textAlign = "center";
      ctx.fillStyle = P.subtle;
      for (let c = 0; c < 4; c++) {
        const cx = L.colX[c] + L.colWidths[c] * 0.5;
        ctx.fillText(colLabels[c], cx, labelY);
      }

      // 三大分枝的极淡底色区间标识（无边框，保持开放感）
      const groups = [
        { first: "A1a", last: "A2b", color: "rgba(15, 118, 110, 0.032)" },
        { first: "B1a", last: "B2b", color: "rgba(30, 64, 175, 0.024)" },
        { first: "C1a", last: "C2b", color: "rgba(180, 83, 9, 0.032)" }
      ];
      for (let g = 0; g < groups.length; g++) {
        const rTop = L.rects[groups[g].first];
        const rBot = L.rects[groups[g].last];
        const pad = 5;
        roundedRectPath(
          ctx,
          L.colX[1] - 8,
          rTop.y - pad,
          L.colX[3] + L.colWidths[3] + 22 - (L.colX[1] - 8),
          rBot.y + rBot.h - rTop.y + pad * 2,
          10
        );
        ctx.fillStyle = groups[g].color;
        ctx.fill();
      }
      ctx.restore();
    }

    function drawTreeEdges(ctx, L) {
      ctx.save();
      ctx.lineCap = "round";

      // 第一遍：极淡参考策略 πref 轮廓 + 实际贝塞尔分支
      for (let i = 0; i < L.edges.length; i++) {
        const e = L.edges[i];
        const child = NODES[e.childId];
        const tone = getNodeTone(child, P);
        const condP = displayEdgeCond[e.childId];
        const parentJoint = displayJoint[e.parentId];
        const refCondP = REF_INFO.edgeCond[e.childId];

        const related = isRelatedToSelected(e.childId);
        const onSel = isEdgeOnSelected(e.childId);
        const onHov = isNodeHoveredPath(e.childId);

        const dimFactor = selectedId ? (related ? 1.0 : 0.22) : 1.0;
        const parentVis = 0.26 + 0.74 * clamp(parentJoint * 2.4, 0, 1);

        // 极淡参考线（帮助对比 πref 与 πθ 粗细差异）
        if (stepCount > 0 && refCondP > 0.05 && (!selectedId || related)) {
          ctx.beginPath();
          ctx.moveTo(e.x0, e.y0);
          ctx.bezierCurveTo(e.cx1, e.cy1, e.cx2, e.cy2, e.x1, e.y1);
          ctx.strokeStyle = "rgba(148, 163, 184, " + (0.14 * dimFactor).toFixed(3) + ")";
          ctx.lineWidth = 1.0 + 9.5 * refCondP;
          ctx.stroke();
        }

        // 实时 πθ(a|h) 曲线：粗细与透明度直接由条件概率驱动
        const width = 1.2 + 11.2 * Math.pow(clamp(condP, 0, 1), 0.90);
        let alpha = (0.14 + 0.76 * condP) * parentVis * dimFactor;
        if (onSel || onHov) alpha = Math.max(alpha, 0.92);

        // 当 ORM 误报率高时，伪捷径分支偏暖红以提示劫持风险
        let edgeColor = tone.edge;
        if (child.kind === "shortcut" && reward === "orm" && etaFP >= 0.45 && condP > 0.4) {
          edgeColor = P.redLight;
        }

        ctx.beginPath();
        ctx.moveTo(e.x0, e.y0);
        ctx.bezierCurveTo(e.cx1, e.cy1, e.cx2, e.cy2, e.x1, e.y1);
        ctx.strokeStyle = hexToRgba(edgeColor, clamp(alpha, 0.06, 0.95));
        ctx.lineWidth = onSel || onHov ? width + 1.2 : width;
        ctx.stroke();

        // 若本步有显著正向更新，叠加极淡高亮内核脉冲
        const dz = lastDeltaZ[e.childId] || 0;
        if (batchFlash > 0.02 && Math.abs(dz) > 0.08 && related) {
          ctx.beginPath();
          ctx.moveTo(e.x0, e.y0);
          ctx.bezierCurveTo(e.cx1, e.cy1, e.cx2, e.cy2, e.x1, e.y1);
          const fColor = dz > 0 ? tone.light : P.redLight;
          ctx.strokeStyle = hexToRgba(fColor, batchFlash * clamp(Math.abs(dz) * 1.1, 0, 0.48));
          ctx.lineWidth = width + 2.4;
          ctx.stroke();
        }
      }

      // 第二遍：选中节点回溯至根的逆向光脉冲
      if (selectedId && NODES[selectedId]) {
        const path = NODES[selectedId].path;
        const depth = path.length - 1;
        if (depth > 0) {
          const prog = (traceAnim * 1.15) % (depth + 0.4);
          for (let s = depth; s >= 1; s--) {
            const cid = path[s];
            const e = L.edgeByChild[cid];
            if (!e) continue;
            const segIdx = depth - s; // 0 = 最靠近叶节点，向上回溯
            const localT = clamp(prog - segIdx, 0, 1);
            if (localT > 0 && localT < 1) {
              const revT = 1 - localT;
              const pt = drawCubicPoint(e.x0, e.y0, e.cx1, e.cy1, e.cx2, e.cy2, e.x1, e.y1, revT);
              const grd = ctx.createRadialGradient(pt.x, pt.y, 0.5, pt.x, pt.y, 11);
              grd.addColorStop(0, "rgba(255,255,255,0.98)");
              grd.addColorStop(0.45, hexToRgba(P.brandLight, 0.85));
              grd.addColorStop(1, "rgba(59,130,246,0)");
              ctx.fillStyle = grd;
              ctx.beginPath();
              ctx.arc(pt.x, pt.y, 11, 0, Math.PI * 2);
              ctx.fill();
            }
          }
        }
      }

      // 第三遍：分支条件概率微标签（避开拥挤重叠）
      ctx.font = "600 9.5px " + FONT_MONO;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      for (let i = 0; i < L.edges.length; i++) {
        const e = L.edges[i];
        const child = NODES[e.childId];
        const condP = info.edgeCond[e.childId];
        const related = isRelatedToSelected(e.childId);
        const onSel = isEdgeOnSelected(e.childId);
        const onHov = isNodeHoveredPath(e.childId);
        const showLabel = onSel || onHov || (child.col <= 2 && condP >= 0.04) || (child.col === 3 && condP >= 0.14 && L.gap >= 34);
        if (!showLabel) continue;
        if (selectedId && !related) continue;

        const tPos = child.col === 3 ? 0.52 : 0.54;
        const pt = drawCubicPoint(e.x0, e.y0, e.cx1, e.cy1, e.cx2, e.cy2, e.x1, e.y1, tPos);
        const txt = fmtPct(condP, 0);
        const tw = ctx.measureText(txt).width + 6;
        roundedRectPath(ctx, pt.x - tw * 0.5, pt.y - 6.5, tw, 13, 4);
        ctx.fillStyle = "rgba(248, 250, 252, 0.90)";
        ctx.fill();
        const tone = getNodeTone(child, P);
        ctx.fillStyle = onSel || onHov ? P.navy : hexToRgba(tone.main, clamp(0.45 + condP * 0.6, 0.45, 0.96));
        ctx.fillText(txt, pt.x, pt.y + 0.3);
      }

      ctx.restore();
    }

    function drawSampleParticles(ctx, L) {
      if (particles.length === 0) return;
      ctx.save();
      for (let i = 0; i < particles.length; i++) {
        const p = particles[i];
        const leafId = p.path[p.path.length - 1];
        if (selectedId && !isRelatedToSelected(leafId)) continue;

        const u = p.phase % 1;
        const scaled = u * 3;
        const seg = Math.min(2, Math.floor(scaled));
        const localT = scaled - seg;
        const cid = p.path[seg + 1];
        const e = L.edgeByChild[cid];
        if (!e) continue;

        let color = "#64748B";
        let glow = "rgba(100,116,139,0.35)";
        if (p.kind === "true") {
          color = P.tealLight;
          glow = "rgba(20,184,166,0.52)";
        } else if (p.isFalsePos) {
          color = "#F59E0B";
          glow = "rgba(239,68,68,0.55)";
        } else if (p.kind === "shortcut") {
          color = P.gold;
          glow = "rgba(180,83,9,0.32)";
        }

        // 短尾迹
        for (let k = 3; k >= 1; k--) {
          const tt = localT - k * 0.045;
          if (tt < 0) continue;
          const tp = drawCubicPoint(e.x0, e.y0, e.cx1, e.cy1, e.cx2, e.cy2, e.x1, e.y1, tt);
          ctx.fillStyle = hexToRgba(color, 0.16 * (4 - k) * 0.45);
          ctx.beginPath();
          ctx.arc(tp.x, tp.y + p.lane * 0.35, 2.2 + (3 - k) * 0.4, 0, Math.PI * 2);
          ctx.fill();
        }

        const pt = drawCubicPoint(e.x0, e.y0, e.cx1, e.cy1, e.cx2, e.cy2, e.x1, e.y1, localT);
        const px = pt.x;
        const py = pt.y + p.lane * 0.35;

        const rad = p.isFalsePos || p.kind === "true" ? 8.5 : 6.0;
        const grd = ctx.createRadialGradient(px, py, 0.5, px, py, rad);
        grd.addColorStop(0, glow);
        grd.addColorStop(1, "rgba(255,255,255,0)");
        ctx.fillStyle = grd;
        ctx.beginPath();
        ctx.arc(px, py, rad, 0, Math.PI * 2);
        ctx.fill();

        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(px, py, p.kind === "true" || p.isFalsePos ? 3.2 : 2.3, 0, Math.PI * 2);
        ctx.fill();

        if (p.isFalsePos) {
          ctx.strokeStyle = P.red;
          ctx.lineWidth = 1.1;
          ctx.stroke();
        } else if (p.kind === "true") {
          ctx.fillStyle = "rgba(255,255,255,0.85)";
          ctx.beginPath();
          ctx.arc(px - 0.8, py - 0.8, 1.0, 0, Math.PI * 2);
          ctx.fill();
        }
      }
      ctx.restore();
    }

    function drawTreeNodes(ctx, L) {
      ctx.save();
      for (let i = 0; i < NODE_LIST.length; i++) {
        const n = NODE_LIST[i];
        const r = L.rects[n.id];
        const tone = getNodeTone(n, P);
        const condP = info.edgeCond[n.id];
        const jointP = info.joint[n.id];
        const dCond = displayEdgeCond[n.id];

        const isHov = hoveredId === n.id;
        const isSel = selectedId === n.id;
        const related = isRelatedToSelected(n.id);
        const onHov = isNodeHoveredPath(n.id);
        const alpha = selectedId ? (related ? 1.0 : 0.30) : 1.0;

        ctx.save();
        ctx.globalAlpha = alpha;

        // 轻量节点主体
        const radius = n.col === 3 ? 6 : 8;
        roundedRectPath(ctx, r.x, r.y, r.w, r.h, radius);
        ctx.fillStyle = isHov || isSel ? tone.pale : P.white;
        ctx.fill();

        // 底部极细概率进度条（直观呈现当前条件概率）
        if (n.col >= 1) {
          const barW = Math.max(0, (r.w - 4) * clamp(n.col === 3 ? displayJoint[n.id] : dCond, 0, 1));
          if (barW > 0.8) {
            ctx.save();
            roundedRectPath(ctx, r.x, r.y, r.w, r.h, radius);
            ctx.clip();
            ctx.fillStyle = hexToRgba(tone.light, n.col === 3 ? 0.22 : 0.16);
            ctx.fillRect(r.x, r.y + r.h - (n.col === 3 ? r.h : 3.5), barW + 4, n.col === 3 ? r.h : 3.5);
            ctx.restore();
          }
        }

        // 细边框
        roundedRectPath(ctx, r.x, r.y, r.w, r.h, radius);
        ctx.strokeStyle =
          isHov || isSel
            ? tone.main
            : onHov
              ? tone.light
              : hexToRgba(tone.main, n.col === 0 ? 0.45 : clamp(0.22 + condP * 0.45, 0.20, 0.65));
        ctx.lineWidth = isHov || isSel ? 1.8 : 1.0;
        ctx.stroke();

        // 左侧 2.5px 语义色条
        ctx.save();
        roundedRectPath(ctx, r.x, r.y, r.w, r.h, radius);
        ctx.clip();
        ctx.fillStyle = tone.main;
        ctx.fillRect(r.x, r.y, 2.8, r.h);
        ctx.restore();

        if (n.col === 0) {
          // 根节点
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.font = "600 9.5px " + FONT_SANS;
          ctx.fillStyle = P.brand;
          ctx.fillText("输入提示 x", r.cx + 1, r.y + r.h * 0.25);

          ctx.font = "700 " + (r.w < 102 ? 12 : 13.5) + "px " + FONT_MONO;
          ctx.fillStyle = P.navy;
          ctx.fillText(TARGET_EXPR, r.cx + 1, r.y + r.h * 0.54);

          ctx.font = "500 9.5px " + FONT_SANS;
          ctx.fillStyle = P.subtle;
          ctx.fillText("真值 " + fmtInt(TRUE_ANSWER), r.cx + 1, r.y + r.h * 0.80);
        } else if (n.col === 1 || n.col === 2) {
          // 中间推理节点
          const compact = r.h < 34;
          const padL = 7;
          const padR = 6;
          const topY = compact ? r.y + r.h * 0.36 : r.y + r.h * 0.34;
          const botY = compact ? r.y + r.h * 0.72 : r.y + r.h * 0.72;

          ctx.textAlign = "left";
          ctx.textBaseline = "middle";
          ctx.font = "700 " + (r.w < 126 ? 10 : 10.8) + "px " + FONT_SANS;
          ctx.fillStyle = tone.main;
          ctx.fillText(n.code, r.x + padL, topY);
          const codeW = ctx.measureText(n.code).width + 4;

          ctx.font = "600 " + (r.w < 126 ? 9.8 : 10.8) + "px " + FONT_SANS;
          ctx.fillStyle = P.navy;
          const maxTextW = r.w - padL - padR - codeW - (reward === "prm" ? 18 : 0);
          let lbl = n.label;
          while (lbl.length > 3 && ctx.measureText(lbl).width > maxTextW) {
            lbl = lbl.slice(0, -1);
          }
          if (lbl !== n.label) lbl = lbl.slice(0, -1) + "…";
          ctx.fillText(lbl, r.x + padL + codeW, topY);

          // 底部微行：条件概率与对数几率偏移 Δz
          const zDiff = z[n.parent][n.actionIndex] - Z_REF[n.parent][n.actionIndex];
          ctx.font = "500 9.2px " + FONT_MONO;
          ctx.fillStyle = P.subtle;
          ctx.fillText("π " + fmtPct(jointP, 0), r.x + padL, botY);

          ctx.textAlign = "right";
          if (Math.abs(zDiff) >= 0.02) {
            ctx.fillStyle = zDiff > 0 ? P.teal : P.red;
            ctx.fillText("Δz " + fmtSigned(zDiff, 2), r.x + r.w - padR, botY);
          } else {
            ctx.fillStyle = "#94A3B8";
            ctx.fillText("Δz 0.00", r.x + r.w - padR, botY);
          }

          // PRM 模式下在节点右上角展示真实过程奖励徽章 (+1 / −1)
          if (reward === "prm") {
            const bw = 18;
            const bh = 13;
            const bx = r.x + r.w - bw - 4;
            const by = r.y + 4;
            roundedRectPath(ctx, bx, by, bw, bh, 4);
            ctx.fillStyle = n.sound ? P.tealPale : P.redPale;
            ctx.fill();
            ctx.strokeStyle = n.sound ? "rgba(15,118,110,0.35)" : "rgba(185,28,28,0.35)";
            ctx.lineWidth = 0.8;
            ctx.stroke();
            ctx.font = "700 8.5px " + FONT_MONO;
            ctx.fillStyle = n.sound ? P.teal : P.red;
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(n.sound ? "+1" : "−1", bx + bw * 0.5, by + bh * 0.52);
          }
        } else {
          // 叶节点：答案词元 + 验证器徽章 + 联合概率 πθ(y|x)
          const midY = r.cy + 0.3;
          const narrow = r.w < 162;
          ctx.textBaseline = "middle";
          ctx.textAlign = "left";
          ctx.font = "700 " + (narrow ? 10 : 11) + "px " + FONT_SANS;
          ctx.fillStyle = P.navy;
          ctx.fillText(n.label, r.x + 7, midY);

          // 验证器徽章
          const badgeTxt = n.badge;
          ctx.font = "600 " + (narrow ? 8.8 : 9.6) + "px " + FONT_SANS;
          const badgeW = ctx.measureText(badgeTxt).width + 8;
          const badgeH = Math.min(16, r.h - 6);
          const ansW = narrow ? 38 : 44;
          const bx = r.x + 7 + ansW;
          const by = r.cy - badgeH * 0.5;

          const isHijackHot = n.kind === "shortcut" && reward === "orm" && etaFP > 0;
          roundedRectPath(ctx, bx, by, badgeW, badgeH, 4);
          ctx.fillStyle = isHijackHot ? P.redPale : tone.pale;
          ctx.fill();
          ctx.strokeStyle = hexToRgba(isHijackHot ? P.red : tone.main, 0.28);
          ctx.lineWidth = 0.7;
          ctx.stroke();
          ctx.fillStyle = isHijackHot ? P.red : tone.main;
          ctx.textAlign = "center";
          ctx.fillText(badgeTxt, bx + badgeW * 0.5, midY);

          // 右侧联合概率 πθ(y|x)
          ctx.textAlign = "right";
          ctx.font = "700 " + (narrow ? 9.5 : 10.4) + "px " + FONT_MONO;
          ctx.fillStyle = jointP >= 0.12 ? tone.main : P.subtle;
          ctx.fillText(fmtPct(jointP, jointP >= 0.995 ? 0 : 1), r.x + r.w - 6, midY);

          // 叶节点外侧：最新批次 G=8 命中计数圆点
          const cnt = lastLeafCounts[n.id] || 0;
          if (cnt > 0) {
            const dx0 = r.x + r.w + 6;
            const showN = Math.min(cnt, 4);
            let fpHits = 0;
            for (let s = 0; s < lastBatch.length; s++) {
              if (lastBatch[s].leaf === n.id && lastBatch[s].kind === "shortcut" && lastBatch[s].rewardMode === "orm" && lastBatch[s].ormR > 0.5) {
                fpHits++;
              }
            }
            for (let d = 0; d < showN; d++) {
              const row = Math.floor(d / 2);
              const col = d % 2;
              const px = dx0 + col * 6.5;
              const py = showN <= 2 ? r.cy : r.cy + (row === 0 ? -3.4 : 3.4);
              const isFpDot = d < fpHits;
              ctx.beginPath();
              ctx.arc(px, py, 2.4, 0, Math.PI * 2);
              ctx.fillStyle =
                n.kind === "true"
                  ? P.teal
                  : isFpDot
                    ? "#F59E0B"
                    : n.kind === "shortcut"
                      ? P.gold
                      : "#94A3B8";
              ctx.fill();
              if (isFpDot) {
                ctx.strokeStyle = P.red;
                ctx.lineWidth = 0.9;
                ctx.stroke();
              }
            }
            if (cnt > 4) {
              ctx.font = "700 8.5px " + FONT_MONO;
              ctx.fillStyle = P.slate;
              ctx.textAlign = "left";
              ctx.fillText("×" + cnt, dx0 + 12, r.cy + 0.3);
            }
          }
        }

        ctx.restore();
      }
      ctx.restore();
    }

    /* -------------------- 右侧第 1 行：Pass@1 / Pass@8 / 代理通过曲线 -------------------- */
    function drawPassCurves(ctx, box) {
      const padT = 8;
      const padB = 14;
      const headY = box.y + padT + 6;

      ctx.save();
      ctx.textBaseline = "middle";
      ctx.textAlign = "left";
      ctx.font = "700 12px " + FONT_SANS;
      ctx.fillStyle = P.navy;
      ctx.fillText("通过率曲线", box.x, headY);

      // 内联图例
      const showProxy =
        etaFP > 0.001 ||
        history.some(function (h) {
          return Math.abs(h.pProxy - h.pTrue) > 0.004;
        });
      const legendItems = [
        { label: "Pass@1", color: P.teal, dash: [] },
        { label: "Pass@8", color: P.brand, dash: [4, 2.5] }
      ];
      if (showProxy) {
        legendItems.push({ label: "代理", color: P.goldLight, dash: [2, 2] });
      }
      let lx = box.x + box.w;
      ctx.font = "600 10px " + FONT_SANS;
      for (let i = legendItems.length - 1; i >= 0; i--) {
        const it = legendItems[i];
        const tw = ctx.measureText(it.label).width;
        ctx.textAlign = "right";
        ctx.fillStyle = P.muted;
        ctx.fillText(it.label, lx, headY);
        const lineEnd = lx - tw - 4;
        const lineStart = lineEnd - 12;
        ctx.beginPath();
        ctx.setLineDash(it.dash);
        ctx.moveTo(lineStart, headY);
        ctx.lineTo(lineEnd, headY);
        ctx.strokeStyle = it.color;
        ctx.lineWidth = 2;
        ctx.stroke();
        ctx.setLineDash([]);
        lx = lineStart - 10;
      }

      const px = box.x + 30;
      const py = headY + 14;
      const pw = Math.max(80, box.w - 38);
      const ph = Math.max(52, box.y + box.h - padB - py - 10);

      // 横向网格与刻度
      ctx.font = "500 9.2px " + FONT_MONO;
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      const ticks = [0, 0.25, 0.5, 0.75, 1.0];
      for (let i = 0; i < ticks.length; i++) {
        const tv = ticks[i];
        const gy = Math.round(py + (1 - tv) * ph) + 0.5;
        ctx.beginPath();
        ctx.moveTo(px, gy);
        ctx.lineTo(px + pw, gy);
        ctx.strokeStyle = i === 0 ? "rgba(148,163,184,0.45)" : "rgba(203,213,225,0.48)";
        ctx.lineWidth = 1;
        ctx.stroke();
        if (i === 0 || i === 2 || i === 4) {
          ctx.fillStyle = P.subtle;
          ctx.fillText(Math.round(tv * 100) + "%", px - 5, gy);
        }
      }

      const firstStep = history[0].step;
      const lastStep = history[history.length - 1].step;
      const maxXStep = Math.max(firstStep + 20, lastStep);
      function xOf(st) {
        return px + ((st - firstStep) / Math.max(1, maxXStep - firstStep)) * pw;
      }
      function yOf(v) {
        return py + (1 - clamp(v, 0, 1)) * ph;
      }

      // 模式切换竖虚线标记
      for (let i = 0; i < markers.length; i++) {
        const m = markers[i];
        const mx = xOf(m.step);
        ctx.beginPath();
        ctx.setLineDash([3, 3]);
        ctx.moveTo(mx, py);
        ctx.lineTo(mx, py + ph);
        ctx.strokeStyle = "rgba(100, 116, 139, 0.55)";
        ctx.lineWidth = 1;
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.font = "600 8.5px " + FONT_SANS;
        ctx.fillStyle = P.slate;
        ctx.textAlign = "center";
        ctx.fillText(m.label, clamp(mx, px + 18, px + pw - 18), py + 6);
      }

      // Goodhart 代理缺口阴影（当代理通过率高于真解 Pass@1 时）
      if (showProxy && history.length >= 2) {
        ctx.beginPath();
        for (let i = 0; i < history.length; i++) {
          const x = xOf(history[i].step);
          const y = yOf(Math.max(history[i].pProxy, history[i].pTrue));
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        for (let i = history.length - 1; i >= 0; i--) {
          ctx.lineTo(xOf(history[i].step), yOf(history[i].pTrue));
        }
        ctx.closePath();
        ctx.fillStyle = "rgba(217, 119, 6, 0.14)";
        ctx.fill();
      }

      // Pass@1 下方极淡渐变填充
      if (history.length >= 2) {
        ctx.beginPath();
        for (let i = 0; i < history.length; i++) {
          const x = xOf(history[i].step);
          const y = yOf(history[i].pTrue);
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.lineTo(xOf(lastStep), py + ph);
        ctx.lineTo(xOf(firstStep), py + ph);
        ctx.closePath();
        const fillGrad = ctx.createLinearGradient(0, py, 0, py + ph);
        fillGrad.addColorStop(0, "rgba(15, 118, 110, 0.14)");
        fillGrad.addColorStop(1, "rgba(15, 118, 110, 0.01)");
        ctx.fillStyle = fillGrad;
        ctx.fill();
      }

      function strokeSeries(getter, color, width, dash) {
        if (history.length === 1) {
          const x = xOf(history[0].step);
          const y = yOf(getter(history[0]));
          ctx.fillStyle = color;
          ctx.beginPath();
          ctx.arc(x, y, 3.0, 0, Math.PI * 2);
          ctx.fill();
          return;
        }
        ctx.beginPath();
        ctx.setLineDash(dash || []);
        for (let i = 0; i < history.length; i++) {
          const x = xOf(history[i].step);
          const y = yOf(getter(history[i]));
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.strokeStyle = color;
        ctx.lineWidth = width;
        ctx.lineJoin = "round";
        ctx.stroke();
        ctx.setLineDash([]);

        const last = history[history.length - 1];
        const ex = xOf(last.step);
        const ey = yOf(getter(last));
        ctx.fillStyle = P.white;
        ctx.beginPath();
        ctx.arc(ex, ey, 3.3, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.8;
        ctx.stroke();
      }

      if (showProxy) {
        strokeSeries(function (h) { return h.pProxy; }, P.goldLight, 1.8, [2.5, 2.5]);
      }
      strokeSeries(function (h) { return h.pass8; }, P.brand, 1.9, [5, 3]);
      strokeSeries(function (h) { return h.pTrue; }, P.teal, 2.3, []);

      // 终点数值小标签
      const curH = history[history.length - 1];
      const endX = xOf(curH.step);
      const putLeft = endX > px + pw - 42;
      ctx.font = "700 9px " + FONT_MONO;
      ctx.textAlign = putLeft ? "right" : "left";
      const tx = putLeft ? endX - 6 : endX + 6;
      const y1 = yOf(curH.pTrue);
      const y8 = yOf(curH.pass8);
      ctx.fillStyle = P.teal;
      ctx.fillText(fmtPct(curH.pTrue, 0), tx, Math.abs(y8 - y1) < 11 ? y1 + 6 : y1);
      ctx.fillStyle = P.brand;
      ctx.fillText(fmtPct(curH.pass8, 0), tx, Math.abs(y8 - y1) < 11 ? y8 - 6 : y8);
      if (showProxy && Math.abs(curH.pProxy - curH.pTrue) > 0.04) {
        const yp = yOf(curH.pProxy);
        if (Math.abs(yp - y8) > 10 && Math.abs(yp - y1) > 10) {
          ctx.fillStyle = P.gold;
          ctx.fillText(fmtPct(curH.pProxy, 0), tx, yp);
        }
      }

      // 横轴步数刻度
      ctx.font = "500 9px " + FONT_MONO;
      ctx.fillStyle = P.subtle;
      ctx.textAlign = "left";
      ctx.fillText("步 " + firstStep, px, py + ph + 10);
      ctx.textAlign = "center";
      ctx.fillText(String(Math.round((firstStep + maxXStep) * 0.5)), px + pw * 0.5, py + ph + 10);
      ctx.textAlign = "right";
      ctx.fillText("步 " + maxXStep, px + pw, py + ph + 10);

      ctx.restore();
    }

    /* -------------------- 右侧第 2 行：三路概率质量堆叠对比带 -------------------- */
    function drawMassRibbon(ctx, box) {
      const headY = box.y + 15;
      ctx.save();
      ctx.textBaseline = "middle";
      ctx.textAlign = "left";
      ctx.font = "700 12px " + FONT_SANS;
      ctx.fillStyle = P.navy;
      ctx.fillText("概率质量分配", box.x, headY);

      const segMeta = [
        { key: "true", label: "真解", color: P.teal, light: "rgba(15, 118, 110, 0.22)" },
        { key: "short", label: "伪捷径", color: P.goldLight, light: "rgba(217, 119, 6, 0.24)" },
        { key: "wrong", label: "错答", color: "#94A3B8", light: "rgba(148, 163, 184, 0.20)" }
      ];

      let lx = box.x + box.w;
      ctx.font = "600 10px " + FONT_SANS;
      for (let i = segMeta.length - 1; i >= 0; i--) {
        const sm = segMeta[i];
        const tw = ctx.measureText(sm.label).width;
        ctx.textAlign = "right";
        ctx.fillStyle = P.muted;
        ctx.fillText(sm.label, lx, headY);
        roundedRectPath(ctx, lx - tw - 12, headY - 4, 8, 8, 2);
        ctx.fillStyle = sm.color;
        ctx.fill();
        lx = lx - tw - 20;
      }

      const labelW = 58;
      const bx = box.x + labelW;
      const bw = Math.max(90, box.w - labelW - 2);
      const availH = Math.max(70, box.y + box.h - headY - 26);
      const barH = clamp(Math.round(availH * 0.29), 16, 26);
      const ribbonH = clamp(Math.round(availH - barH * 2 - 4), 14, 38);
      const topY = headY + 14;
      const botY = topY + barH + ribbonH;

      const refVals = [REF_INFO.pTrue, REF_INFO.pShort, REF_INFO.pWrong];
      const curVals = [info.pTrue, info.pShort, info.pWrong];

      function computeSegs(vals) {
        const out = [];
        let acc = 0;
        for (let i = 0; i < vals.length; i++) {
          const x0 = bx + acc * bw;
          acc += vals[i];
          const x1 = bx + acc * bw;
          out.push({ x0: x0, x1: x1, w: x1 - x0, v: vals[i] });
        }
        return out;
      }

      const topSegs = computeSegs(refVals);
      const botSegs = computeSegs(curVals);

      // 中间流向带（连接参考策略与当前策略）
      const midY = topY + barH + ribbonH * 0.5;
      for (let i = 0; i < 3; i++) {
        const ts = topSegs[i];
        const bs = botSegs[i];
        if (ts.w < 0.4 && bs.w < 0.4) continue;
        ctx.beginPath();
        ctx.moveTo(ts.x0, topY + barH);
        ctx.bezierCurveTo(ts.x0, midY, bs.x0, midY, bs.x0, botY);
        ctx.lineTo(bs.x1, botY);
        ctx.bezierCurveTo(bs.x1, midY, ts.x1, midY, ts.x1, topY + barH);
        ctx.closePath();
        ctx.fillStyle = segMeta[i].light;
        ctx.fill();
      }

      function drawStackedBar(y, segs, baseSym, subSym) {
        drawSubLabel(ctx, baseSym, subSym, box.x + labelW - 8, y + barH * 0.5, 11, 700, P.slate, "right");
        ctx.save();
        roundedRectPath(ctx, bx, y, bw, barH, 5);
        ctx.clip();
        for (let i = 0; i < 3; i++) {
          const s = segs[i];
          ctx.fillStyle = segMeta[i].color;
          ctx.fillRect(s.x0, y, s.w + 0.5, barH);
          if (i > 0 && s.w > 1) {
            ctx.fillStyle = "rgba(255,255,255,0.65)";
            ctx.fillRect(s.x0, y, 1, barH);
          }
          if (s.w >= 32) {
            ctx.font = "700 9.8px " + FONT_MONO;
            ctx.fillStyle = P.white;
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(fmtPct(s.v, 0), s.x0 + s.w * 0.5, y + barH * 0.52);
          }
        }
        ctx.restore();
      }

      drawStackedBar(topY, topSegs, "参考 π", "ref");
      drawStackedBar(botY, botSegs, "当前 π", "θ");

      // 底部变化量摘要行
      const footY = Math.min(box.y + box.h - 9, botY + barH + 13);
      ctx.font = "600 9.8px " + FONT_SANS;
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      const deltas = [
        { lbl: "真解 ", d: info.pTrue - REF_INFO.pTrue, col: P.teal },
        { lbl: "伪捷径 ", d: info.pShort - REF_INFO.pShort, col: P.gold },
        { lbl: "错答 ", d: info.pWrong - REF_INFO.pWrong, col: P.subtle }
      ];
      let dx = bx;
      for (let i = 0; i < deltas.length; i++) {
        const it = deltas[i];
        ctx.fillStyle = P.subtle;
        ctx.fillText(it.lbl, dx, footY);
        dx += ctx.measureText(it.lbl).width;
        ctx.font = "700 9.8px " + FONT_MONO;
        ctx.fillStyle = it.col;
        const ds = fmtSignedPct(it.d);
        ctx.fillText(ds, dx, footY);
        dx += ctx.measureText(ds).width + 12;
        ctx.font = "600 9.8px " + FONT_SANS;
      }

      ctx.restore();
    }

    /* -------------------- 右侧第 3 行：KL 散度、真解熵与模式占比 -------------------- */
    function drawKlEntropyAndModes(ctx, box) {
      const headY = box.y + 15;
      ctx.save();
      ctx.textBaseline = "middle";
      ctx.textAlign = "left";
      ctx.font = "700 12px " + FONT_SANS;
      ctx.fillStyle = P.navy;
      ctx.fillText("散度与模式锐化", box.x, headY);

      // 右上角实时数值
      ctx.textAlign = "right";
      ctx.font = "600 9.8px " + FONT_MONO;
      const hTxt = "H " + info.entropy.toFixed(2) + "/" + LN3.toFixed(2);
      ctx.fillStyle = P.purple;
      ctx.fillText(hTxt, box.x + box.w, headY);
      const hw = ctx.measureText(hTxt).width;
      ctx.fillStyle = P.brand;
      ctx.fillText("KL " + info.kl.toFixed(2), box.x + box.w - hw - 12, headY);

      const contentTop = headY + 14;
      const contentH = Math.max(54, box.y + box.h - contentTop - 6);
      const compactCol = box.w < 300;
      const leftW = compactCol ? box.w : Math.round(box.w * 0.53);
      const rightX = box.x + leftW + 14;
      const rightW = box.w - leftW - 14;

      // 左子区：KL 与真解熵 H 双曲线
      const gx = box.x + 24;
      const gy = contentTop + 4;
      const gw = Math.max(60, leftW - 28);
      const gh = Math.max(40, (compactCol ? contentH * 0.48 : contentH) - 18);

      let maxKl = 1.0;
      for (let i = 0; i < history.length; i++) {
        if (history[i].kl > maxKl) maxKl = history[i].kl;
      }
      maxKl = Math.ceil(maxKl * 1.15 * 2) / 2;

      ctx.strokeStyle = "rgba(203, 213, 225, 0.50)";
      ctx.lineWidth = 1;
      for (let i = 0; i <= 2; i++) {
        const y = Math.round(gy + (i / 2) * gh) + 0.5;
        ctx.beginPath();
        ctx.moveTo(gx, y);
        ctx.lineTo(gx + gw, y);
        ctx.stroke();
      }
      ctx.font = "500 8.6px " + FONT_MONO;
      ctx.textAlign = "right";
      ctx.fillStyle = P.brand;
      ctx.fillText(maxKl.toFixed(1), gx - 4, gy + 2);
      ctx.fillStyle = P.subtle;
      ctx.fillText("0", gx - 4, gy + gh);

      const firstStep = history[0].step;
      const lastStep = history[history.length - 1].step;
      const maxXStep = Math.max(firstStep + 20, lastStep);
      function xOf(st) {
        return gx + ((st - firstStep) / Math.max(1, maxXStep - firstStep)) * gw;
      }

      // 真解熵 H 曲线（归一化到 [0, ln 3]）
      ctx.beginPath();
      for (let i = 0; i < history.length; i++) {
        const x = xOf(history[i].step);
        const y = gy + (1 - clamp(history[i].entropy / LN3, 0, 1)) * gh;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      if (history.length === 1) {
        ctx.fillStyle = P.purple;
        ctx.arc(xOf(firstStep), gy + (1 - clamp(history[0].entropy / LN3, 0, 1)) * gh, 2.6, 0, Math.PI * 2);
        ctx.fill();
      } else {
        ctx.strokeStyle = P.purple;
        ctx.lineWidth = 1.9;
        ctx.setLineDash([3.5, 2]);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      // KL 散度曲线
      ctx.beginPath();
      for (let i = 0; i < history.length; i++) {
        const x = xOf(history[i].step);
        const y = gy + (1 - clamp(history[i].kl / maxKl, 0, 1)) * gh;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      if (history.length === 1) {
        ctx.fillStyle = P.brand;
        ctx.arc(xOf(firstStep), gy + gh, 2.6, 0, Math.PI * 2);
        ctx.fill();
      } else {
        ctx.strokeStyle = P.brand;
        ctx.lineWidth = 2.0;
        ctx.stroke();
      }

      ctx.font = "500 8.8px " + FONT_SANS;
      ctx.textAlign = "left";
      ctx.fillStyle = P.brand;
      ctx.fillText("─ KL 散度", gx, gy + gh + 10);
      ctx.textAlign = "right";
      ctx.fillStyle = P.purple;
      ctx.fillText("┄ 熵 H（归一）", gx + gw, gy + gh + 10);

      // 右子区：3 条真解内部条件占比条（A1 / A2 / B1）
      if (!compactCol && rightW > 96) {
        const mx = rightX;
        const my = contentTop;
        const mh = contentH;

        ctx.font = "600 9.6px " + FONT_SANS;
        ctx.textAlign = "left";
        ctx.fillStyle = P.subtle;
        ctx.fillText("三条真解内部占比（竖线为参考）", mx, my + 4);

        const barColors = [P.teal, "#0284C7", P.purple];
        const rowAreaY = my + 16;
        const rowStep = Math.min(34, (mh - 16) / 3);
        const barH = clamp(Math.round(rowStep * 0.36), 6, 10);

        for (let i = 0; i < TRUE_LEAF_IDS.length; i++) {
          const lid = TRUE_LEAF_IDS[i];
          const node = NODES[lid];
          const share = info.trueShares[i];
          const refShare = REF_INFO.trueShares[i];
          const ry = rowAreaY + i * rowStep;

          ctx.font = "600 9.5px " + FONT_SANS;
          ctx.textAlign = "left";
          ctx.fillStyle = P.slate;
          ctx.fillText(node.proofLabel, mx, ry + 3);

          ctx.font = "700 9.5px " + FONT_MONO;
          ctx.textAlign = "right";
          ctx.fillStyle = barColors[i];
          ctx.fillText(fmtPct(share, 0), mx + rightW, ry + 3);

          const by = ry + 11;
          roundedRectPath(ctx, mx, by, rightW, barH, barH * 0.5);
          ctx.fillStyle = "#E2E8F0";
          ctx.fill();

          const fw = Math.max(0, rightW * clamp(share, 0, 1));
          if (fw > 1) {
            roundedRectPath(ctx, mx, by, fw, barH, barH * 0.5);
            ctx.fillStyle = barColors[i];
            ctx.fill();
          }

          // 参考份额竖线
          const rx = mx + rightW * clamp(refShare, 0, 1);
          ctx.beginPath();
          ctx.moveTo(rx, by - 2);
          ctx.lineTo(rx, by + barH + 2);
          ctx.strokeStyle = P.navy;
          ctx.lineWidth = 1.4;
          ctx.stroke();
        }
      }

      ctx.restore();
    }

    /* -------------------- 悬停提示框 -------------------- */
    function drawTooltip(ctx, L) {
      if (!hoveredId || !NODES[hoveredId] || !L.rects[hoveredId]) return;
      const n = NODES[hoveredId];
      const r = L.rects[hoveredId];
      const tone = getNodeTone(n, P);

      const lines = [];
      lines.push({ text: (n.col === 0 ? "输入提示" : n.code + " · ") + n.label, bold: true, color: P.navy });
      lines.push({ text: "验证：" + n.verdict, color: n.sound ? P.teal : P.gold });

      if (n.col === 0) {
        lines.push({
          text: "当前真解 " + fmtPct(info.pTrue, 1) + "  ·  Pass@8 " + fmtPct(info.pass8, 1),
          mono: true,
          color: P.slate
        });
        lines.push({
          text: "真解熵 H = " + info.entropy.toFixed(3) + "  ·  KL = " + info.kl.toFixed(3),
          mono: true,
          color: P.slate
        });
      } else {
        const refC = REF_INFO.edgeCond[n.id];
        const curC = info.edgeCond[n.id];
        const refJ = REF_INFO.joint[n.id];
        const curJ = info.joint[n.id];
        const zDiff = z[n.parent][n.actionIndex] - Z_REF[n.parent][n.actionIndex];
        const stepDz = lastDeltaZ[n.id] || 0;

        lines.push({
          text: "条件概率：" + fmtPct(refC, 1) + " → " + fmtPct(curC, 1),
          mono: true,
          color: P.slate
        });
        lines.push({
          text: "联合概率：" + fmtPct(refJ, 1) + " → " + fmtPct(curJ, 1),
          mono: true,
          color: P.slate
        });
        lines.push({
          text: "对数几率 Δz = " + fmtSigned(zDiff, 3) + "（本步 " + fmtSigned(stepDz, 3) + "）",
          mono: true,
          color: zDiff >= 0 ? P.teal : P.red
        });

        const visits = lastNodeVisits[n.id] || 0;
        if (reward === "prm") {
          lines.push({
            text:
              "PRM 步奖励 r = " +
              (n.stepReward > 0 ? "+1" : "−1") +
              "  ·  本批访问 " +
              visits +
              " 次",
            mono: true,
            color: n.stepReward > 0 ? P.teal : P.red
          });
        } else {
          let ormTxt = "ORM 仅在叶节点打分";
          if (n.col === 3) {
            if (n.kind === "true") ormTxt = "ORM 奖励 r = 1（真解）";
            else if (n.kind === "shortcut") {
              ormTxt = "ORM 误报通过率 η = " + Math.round(etaFP * 100) + "%";
            } else ormTxt = "ORM 奖励 r = 0（错答）";
          }
          lines.push({
            text: ormTxt + "  ·  本批 " + visits + " 次",
            mono: true,
            color: n.kind === "shortcut" && etaFP > 0 ? P.red : P.slate
          });
        }

        if (lastNodeAdv[n.id] !== undefined) {
          const advLbl = lastSummary && lastSummary.algo === "dpo" ? "本批偏好梯度权重" : "本批平均优势 Â";
          lines.push({
            text: advLbl + "：" + fmtSigned(lastNodeAdv[n.id], 3),
            mono: true,
            color: lastNodeAdv[n.id] >= 0 ? P.brand : P.red
          });
        }
      }

      ctx.save();
      const padX = 11;
      const padY = 9;
      const lineH = 16;
      let maxW = 0;
      for (let i = 0; i < lines.length; i++) {
        const ln = lines[i];
        ctx.font = (ln.bold ? "700 11.5px " : "500 10.4px ") + (ln.mono ? FONT_MONO : FONT_SANS);
        const w = ctx.measureText(ln.text).width;
        if (w > maxW) maxW = w;
      }
      const tw = maxW + padX * 2;
      const th = lines.length * lineH + padY * 2 - 2;

      let tx = n.col === 3 ? r.x - tw - 12 : r.x + r.w + 12;
      if (tx < 12) tx = r.x + r.w + 12;
      if (tx + tw > L.W - 12) tx = Math.max(12, r.x - tw - 12);
      let ty = r.cy - th * 0.5;
      ty = clamp(ty, 14, L.H - th - 66);

      ctx.shadowColor = "rgba(15, 23, 42, 0.12)";
      ctx.shadowBlur = 14;
      ctx.shadowOffsetY = 4;
      roundedRectPath(ctx, tx, ty, tw, th, 8);
      ctx.fillStyle = "rgba(255, 255, 255, 0.96)";
      ctx.fill();
      ctx.shadowColor = "transparent";
      ctx.strokeStyle = hexToRgba(tone.main, 0.35);
      ctx.lineWidth = 1;
      ctx.stroke();

      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      for (let i = 0; i < lines.length; i++) {
        const ln = lines[i];
        ctx.font = (ln.bold ? "700 11.5px " : "500 10.4px ") + (ln.mono ? FONT_MONO : FONT_SANS);
        ctx.fillStyle = ln.color;
        ctx.fillText(ln.text, tx + padX, ty + padY + i * lineH + lineH * 0.42);
      }
      ctx.restore();
    }

    /* -------------------- 命中检测 -------------------- */
    function hitTestNode(x, y) {
      if (!layout) return null;
      for (let i = NODE_LIST.length - 1; i >= 0; i--) {
        const id = NODE_LIST[i].id;
        const r = layout.rects[id];
        if (x >= r.x - 2 && x <= r.x + r.w + 2 && y >= r.y - 2 && y <= r.y + r.h + 2) {
          return id;
        }
      }
      return null;
    }

    /* -------------------- 生命周期接口 -------------------- */
    function update(dt) {
      const safeDt = clamp(Number.isFinite(dt) ? dt : 0, 0, 0.05);
      animTime += safeDt;

      // 连续训练队列推进
      if (pendingSteps > 0) {
        stepTimer -= safeDt;
        if (stepTimer <= 0) {
          performStep(true);
          pendingSteps--;
          stepTimer = RUN_STEP_INTERVAL;
          syncChrome();
        }
      }

      // 分支粗细与概率平滑插值
      const blend = 1 - Math.exp(-11 * safeDt);
      for (let i = 0; i < NODE_LIST.length; i++) {
        const id = NODE_LIST[i].id;
        displayEdgeCond[id] = lerp(displayEdgeCond[id], info.edgeCond[id], blend);
        displayJoint[id] = lerp(displayJoint[id], info.joint[id], blend);
      }

      // 粒子沿最新 G=8 轨迹流动
      const speedMul = pendingSteps > 0 ? 1.85 : 1.0;
      for (let i = 0; i < particles.length; i++) {
        particles[i].phase = (particles[i].phase + particles[i].speed * speedMul * safeDt) % 1;
      }

      if (batchFlash > 0) {
        batchFlash = Math.max(0, batchFlash - safeDt * 1.5);
      }

      if (selectedId) {
        traceAnim += safeDt;
      }
    }

    function render(ctx, W, H) {
      if (!ctx || W <= 0 || H <= 0) return;
      if (!layout || layout.W !== W || layout.H !== H) {
        viewW = W;
        viewH = H;
        layout = computeLayout(W, H);
      }
      drawBackground(ctx, layout);
      drawTreeHeaderAndGuides(ctx, layout);
      drawTreeEdges(ctx, layout);
      drawSampleParticles(ctx, layout);
      drawTreeNodes(ctx, layout);

      drawPassCurves(ctx, layout.rows[0]);
      drawMassRibbon(ctx, layout.rows[1]);
      drawKlEntropyAndModes(ctx, layout.rows[2]);

      drawTooltip(ctx, layout);
    }

    function resize(W, H) {
      viewW = Math.max(1, W || 1);
      viewH = Math.max(1, H || 1);
      layout = computeLayout(viewW, viewH);
    }

    function onParam(key, val) {
      if (key === "algo" && (val === "grpo" || val === "dpo")) {
        if (algo !== val) {
          algo = val;
          recordModeMarker("→ " + val.toUpperCase());
        }
      } else if (key === "reward" && (val === "orm" || val === "prm")) {
        if (reward !== val) {
          reward = val;
          recordModeMarker("→ " + val.toUpperCase());
          if (stepCount === 0 && history.length === 1) {
            history[0].reward = reward;
            history[0].pProxy = computeProxyPass(info, reward, etaFP);
          }
        }
      } else if (key === "etaFP") {
        const nextFp = clamp(Number(val), 0, 0.8);
        if (Number.isFinite(nextFp)) {
          const crossed = (etaFP < 0.01 && nextFp >= 0.3) || (etaFP >= 0.3 && nextFp < 0.01);
          etaFP = nextFp;
          if (stepCount === 0 && history.length === 1) {
            history[0].etaFP = etaFP;
            history[0].pProxy = computeProxyPass(info, reward, etaFP);
          } else if (crossed && reward === "orm") {
            recordModeMarker("η " + Math.round(etaFP * 100) + "%");
          }
        }
      } else if (key === "beta") {
        const nextB = clamp(Number(val), 0.02, 0.6);
        if (Number.isFinite(nextB)) beta = nextB;
      }
      syncChrome();
    }

    function onAction(id) {
      if (id === "step1") {
        pendingSteps = 0;
        performStep(true);
        syncChrome();
      } else if (id === "run20") {
        performStep(true);
        pendingSteps = Math.min(80, pendingSteps + RUN_BATCH_SIZE - 1);
        stepTimer = RUN_STEP_INTERVAL;
        syncChrome();
      } else if (id === "reset") {
        resetToRef();
      }
    }

    function onPointer(type, x, y) {
      if (type === "move") {
        const hit = hitTestNode(x, y);
        if (hit !== hoveredId) {
          hoveredId = hit;
          if (host && host.canvas && host.canvas.style) {
            host.canvas.style.cursor = hoveredId ? "pointer" : "default";
          }
        }
      } else if (type === "leave") {
        hoveredId = null;
        if (host && host.canvas && host.canvas.style) {
          host.canvas.style.cursor = "default";
        }
      } else if (type === "click") {
        const hit = hitTestNode(x, y);
        if (hit) {
          selectedId = hit === selectedId ? null : hit;
          traceAnim = 0;
        } else {
          selectedId = null;
        }
        syncChrome();
      }
    }

    function onKey(type, key) {
      if (type !== "down") return;
      if (key === "Escape") {
        selectedId = null;
        syncChrome();
      } else if (key === " ") {
        onAction("step1");
      }
    }

    function destroy() {
      pendingSteps = 0;
      if (host && host.canvas && host.canvas.style) {
        host.canvas.style.cursor = "default";
      }
    }

    function getSnapshot() {
      return {
        stepCount: stepCount,
        pendingSteps: pendingSteps,
        algo: algo,
        reward: reward,
        etaFP: etaFP,
        beta: beta,
        trueAnswer: TRUE_ANSWER,
        ref: {
          pTrue: REF_INFO.pTrue,
          pShort: REF_INFO.pShort,
          pWrong: REF_INFO.pWrong,
          pass8: REF_INFO.pass8,
          entropy: REF_INFO.entropy
        },
        pTrue: info.pTrue,
        pShort: info.pShort,
        pWrong: info.pWrong,
        pass8: info.pass8,
        pProxy: computeProxyPass(info, reward, etaFP),
        kl: info.kl,
        entropy: info.entropy,
        trueShares: info.trueShares.slice(),
        leafKinds: LEAF_IDS.map(function (id) {
          return { id: id, kind: NODES[id].kind, prob: info.joint[id], stepReward: NODES[id].stepReward };
        }),
        lastSummary: lastSummary ? Object.assign({}, lastSummary) : null,
        historyLength: history.length
      };
    }

    // 初始化并预运行 4 步真实 GRPO，使首帧即呈现分支分化、最新 8 条采样与活动曲线
    z = cloneRefLogits();
    info = analyzePolicy(z);
    history = [];
    markers = [];
    pushHistoryEntry();
    for (let k = 0; k < PRE_RUN_STEPS; k++) {
      performStep(false);
    }
    snapDisplayToInfo();
    layout = computeLayout(viewW, viewH);
    syncChrome();

    return {
      update: update,
      render: render,
      resize: resize,
      onParam: onParam,
      onAction: onAction,
      onPointer: onPointer,
      onKey: onKey,
      destroy: destroy,
      getSnapshot: getSnapshot
    };
  }

  /* -------------------- 注册到 window.RLLab -------------------- */
  global.RLLab.register({
    id: LAB_ID,
    chapter: 13,
    title: "Token 级推理树：ORM / PRM、DPO / GRPO 与测试时扩展",
    subtitle: "在带真实算术验证器的自回归词元推理树上运行多步真实策略梯度更新：对比终点奖励与过程奖励、观察 Pass@1 与 Pass@K 锐化及验证误报劫持",
    tag: "大语言模型 · 词元级真更新",
    formula: FORMULA_DEFAULT,
    controls: [
      {
        id: "algo",
        type: "select",
        label: "优化",
        options: [
          { value: "grpo", label: "GRPO (组相对)" },
          { value: "dpo", label: "DPO (偏好对)" }
        ],
        default: "grpo"
      },
      {
        id: "reward",
        type: "select",
        label: "奖励",
        options: [
          { value: "orm", label: "ORM 终点奖励" },
          { value: "prm", label: "PRM 过程奖励" }
        ],
        default: "orm"
      },
      {
        id: "etaFP",
        type: "slider",
        label: "验证误报 $\\eta_{\\mathrm{FP}}$",
        min: 0.0,
        max: 0.8,
        step: 0.05,
        default: 0.0,
        format: function (v) {
          return Math.round(v * 100) + "%";
        }
      },
      {
        id: "beta",
        type: "slider",
        label: "KL 权重 $\\beta$",
        min: 0.02,
        max: 0.6,
        step: 0.02,
        default: 0.12,
        format: function (v) {
          return v.toFixed(2);
        }
      },
      { id: "step1", type: "button", label: "采样并更新 1 步", tone: "teal" },
      { id: "run20", type: "button", label: "连续训练 20 步", tone: "primary" },
      { id: "reset", type: "button", label: "重置至参考策略", tone: "gold" }
    ],
    mount: mountLab
  });
})(typeof window !== "undefined" ? window : globalThis);
