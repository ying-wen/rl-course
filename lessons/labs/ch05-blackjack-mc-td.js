/* ==========================================================================
   Chapter 5 Real-Simulation Microworld (v3.0):
   Playable Blackjack 2D Value Surface (MC) & 19-State Random Walk (MC vs TD)
   - Mode 1 (bj): Interactive infinite-deck Blackjack card table (Hit / Stand /
     Next Hand, keyboard H / S / Enter) paired with real First-Visit Monte
     Carlo evaluation of Sutton & Barto's policy pi(stick | s) = I(s >= 20),
     rendering the 10x10 value heatmap V(sum 12..21, dealer A..10) for
     no-usable-ace and usable-ace slices plus an aligned dealer-mean profile.
   - Mode 2 (rw): Real 19-state Random Walk (Sutton & Barto Ex. 7.1) with live
     animated walker along the chain, comparing constant-alpha TD(0) and
     constant-alpha First-Visit MC against the exact linear value function
     v_pi(i) = (i - 10) / 10, plus 5-run averaged RMSE convergence curves.
   ========================================================================== */
(function (global) {
  "use strict";

  const FONT_SANS =
    '-apple-system, BlinkMacSystemFont, "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", "Noto Sans CJK SC", "Segoe UI", sans-serif';
  const FONT_SERIF = 'Georgia, "Times New Roman", "STIXGeneral", serif';
  const FONT_MONO =
    'ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace';

  const FORMULA_BJ =
    "V(S_t) \\leftarrow V(S_t) + \\frac{1}{N(S_t)}\\bigl(G_t - V(S_t)\\bigr),\\qquad \\pi(\\text{停牌}\\mid s)=\\mathbb{I}(s\\ge 20)";
  const FORMULA_RW =
    "V(S_t) \\leftarrow V(S_t) + \\alpha\\bigl[R_{t+1} + \\gamma V(S_{t+1}) - V(S_t)\\bigr]";

  const HINT_BJ =
    "点击画布按钮或按 H 要牌、S 停牌、Enter 发下一手；悬停右侧热力图查看 V(s) 与样本数 N(s)，点击快跑观察曲面收敛。";
  const HINT_RW =
    "悬停上方 19 态曲线对比 TD(0) 与 MC 估值，悬停下方查看 RMSE；调节步长 $\\alpha$ 实时生效，点击清空样本可重跑。";

  const RANKS = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"];
  const DEALER_LABELS = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10"];
  const SUITS = [
    { symbol: "\u2660", red: false }, // spades
    { symbol: "\u2665", red: true },  // hearts
    { symbol: "\u2666", red: true },  // diamonds
    { symbol: "\u2663", red: false }  // clubs
  ];
  const MINUS = "\u2212";

  const BJ_PREWARM = 2500;
  const BJ_TRICKLE_RATE = 4;
  const BJ_BURST_SMALL = 2000;
  const BJ_BURST_LARGE = 20000;

  const RW_STATES = 19;
  const RW_START = 10;
  const RW_RUNS = 5;
  const RW_PREWARM = 30;
  const RW_EP_RATE = 4;
  const RW_BURST_SMALL = 200;
  const RW_BURST_LARGE = 2000;
  const RW_MAX_STEPS = 10000;
  const RW_MAX_HIST = 480;
  const RW_INIT_RMSE = Math.sqrt(0.3);

  const RW_TRUE = new Float64Array(RW_STATES + 2);
  for (let i = 0; i <= RW_STATES + 1; i++) {
    RW_TRUE[i] = (i - RW_START) / 10;
  }

  /* ------------------------------------------------------------------------
     Numeric, Color, and Typography Helpers
     ------------------------------------------------------------------------ */
  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function lerp(a, b, t) {
    return a + (b - a) * t;
  }

  function easeOutCubic(t) {
    const u = 1 - clamp(t, 0, 1);
    return 1 - u * u * u;
  }

  function mulberry32(seed) {
    let a = seed >>> 0;
    return function next() {
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function fmtInt(n) {
    const v = Math.round(Number(n) || 0);
    return String(v).replace(/\B(?=(\d{3})+(?!\d))/g, ",");
  }

  function fmtSigned(v, digits, compact) {
    const d = digits === undefined ? 2 : digits;
    const eps = Math.pow(10, -d) * 0.45;
    const clean = Math.abs(v) < eps ? 0 : v;
    const sign = clean > 0 ? "+" : clean < 0 ? MINUS : "";
    let body = Math.abs(clean).toFixed(d);
    if (compact && body.startsWith("0.") && clean !== 0) {
      body = body.slice(1);
    }
    if (clean === 0) return "0." + "0".repeat(d);
    return sign + body;
  }

  function fmtNum(v, digits) {
    const d = digits === undefined ? 3 : digits;
    const n = Number.isFinite(v) ? v : 0;
    if (n < 0) return MINUS + Math.abs(n).toFixed(d);
    return n.toFixed(d);
  }

  function pointInRect(x, y, r) {
    return Boolean(r && x >= r.x && x <= r.x + r.w && y >= r.y && y <= r.y + r.h);
  }

  function measureW(ctx, text) {
    if (ctx && typeof ctx.measureText === "function") {
      return ctx.measureText(text).width;
    }
    return String(text || "").length * 7;
  }

  // Diverging academic palette: deep red (-1) -> rose -> warm cream (0) -> sea teal -> deep teal (+1)
  function valueColorRgb(v) {
    const x = clamp(v, -1, 1);
    let c0, c1, t;
    if (x < -0.5) {
      c0 = [168, 28, 34];
      c1 = [228, 108, 106];
      t = (x + 1) / 0.5;
    } else if (x < 0) {
      c0 = [228, 108, 106];
      c1 = [250, 247, 240];
      t = (x + 0.5) / 0.5;
    } else if (x < 0.5) {
      c0 = [250, 247, 240];
      c1 = [66, 179, 168];
      t = x / 0.5;
    } else {
      c0 = [66, 179, 168];
      c1 = [13, 108, 100];
      t = (x - 0.5) / 0.5;
    }
    return [
      Math.round(lerp(c0[0], c1[0], t)),
      Math.round(lerp(c0[1], c1[1], t)),
      Math.round(lerp(c0[2], c1[2], t))
    ];
  }

  function valueInk(rgb) {
    const lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2];
    return lum < 146 ? "#FFFFFF" : "#0F172A";
  }

  function rgbStr(rgb, alpha) {
    if (alpha === undefined) return "rgb(" + rgb[0] + "," + rgb[1] + "," + rgb[2] + ")";
    return "rgba(" + rgb[0] + "," + rgb[1] + "," + rgb[2] + "," + alpha.toFixed(3) + ")";
  }

  /* ------------------------------------------------------------------------
     Canvas Primitives (no matrix-overwrite calls; always save/restore)
     ------------------------------------------------------------------------ */
  function roundRectPath(ctx, x, y, w, h, r) {
    const ww = Math.max(0, w);
    const hh = Math.max(0, h);
    const rr = Math.max(0, Math.min(r || 0, ww * 0.5, hh * 0.5));
    ctx.beginPath();
    ctx.moveTo(x + rr, y);
    ctx.arcTo(x + ww, y, x + ww, y + hh, rr);
    ctx.arcTo(x + ww, y + hh, x, y + hh, rr);
    ctx.arcTo(x, y + hh, x, y, rr);
    ctx.arcTo(x, y, x + ww, y, rr);
    ctx.closePath();
  }

  function drawCardPanel(ctx, rect, radius) {
    const r = radius === undefined ? 14 : radius;
    ctx.save();
    ctx.fillStyle = "rgba(15, 23, 42, 0.035)";
    roundRectPath(ctx, rect.x, rect.y + 2, rect.w, rect.h, r);
    ctx.fill();

    ctx.fillStyle = "#FFFFFF";
    roundRectPath(ctx, rect.x, rect.y, rect.w, rect.h, r);
    ctx.fill();

    ctx.strokeStyle = "#E2E8F0";
    ctx.lineWidth = 1;
    roundRectPath(ctx, rect.x + 0.5, rect.y + 0.5, Math.max(0, rect.w - 1), Math.max(0, rect.h - 1), r);
    ctx.stroke();
    ctx.restore();
  }

  function drawPill(ctx, x, y, text, opts) {
    const o = opts || {};
    const font = o.font || "600 11px " + FONT_SANS;
    const padX = o.padX !== undefined ? o.padX : 9;
    const h = o.h !== undefined ? o.h : 22;
    const align = o.align || "left";
    const radius = o.radius !== undefined ? o.radius : h * 0.5;

    ctx.save();
    ctx.font = font;
    const tw = measureW(ctx, text);
    const w = o.minW ? Math.max(o.minW, tw + padX * 2) : tw + padX * 2;
    const rx = align === "center" ? x - w * 0.5 : align === "right" ? x - w : x;
    const ry = y - h * 0.5;

    if (o.fill) {
      ctx.fillStyle = o.fill;
      roundRectPath(ctx, rx, ry, w, h, radius);
      ctx.fill();
    }
    if (o.stroke) {
      ctx.strokeStyle = o.stroke;
      ctx.lineWidth = o.lineWidth || 1;
      roundRectPath(ctx, rx + 0.5, ry + 0.5, Math.max(0, w - 1), Math.max(0, h - 1), radius);
      ctx.stroke();
    }
    ctx.fillStyle = o.color || "#0F172A";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(text, rx + w * 0.5, y + 0.5);
    ctx.restore();
    return { x: rx, y: ry, w: w, h: h };
  }

  // Typographic subscript renderer so Canvas never displays raw underscores
  function drawSubText(ctx, base, sub, x, y, opts) {
    const o = opts || {};
    const size = o.size || 11.5;
    const subSize = o.subSize || Math.max(7.5, size * 0.72);
    const weight = o.weight || "600";
    const family = o.family || FONT_SERIF;
    const italic = o.italic ? "italic " : "";
    const align = o.align || "center";
    const baseline = o.baseline || "middle";
    const gap = o.gap !== undefined ? o.gap : 0.4;
    const drop = o.drop !== undefined ? o.drop : size * 0.24;

    ctx.save();
    ctx.font = italic + weight + " " + size + "px " + family;
    const bw = measureW(ctx, base);
    ctx.font = weight + " " + subSize + "px " + (o.subFamily || FONT_SANS);
    const sw = measureW(ctx, sub);
    const total = bw + gap + sw;
    const startX = align === "center" ? x - total * 0.5 : align === "right" ? x - total : x;

    ctx.fillStyle = o.color || "#0F172A";
    ctx.textAlign = "left";
    ctx.textBaseline = baseline;
    ctx.font = italic + weight + " " + size + "px " + family;
    ctx.fillText(base, startX, y);
    ctx.font = weight + " " + subSize + "px " + (o.subFamily || FONT_SANS);
    ctx.fillText(sub, startX + bw + gap, y + drop);
    ctx.restore();
    return total;
  }

  /* ------------------------------------------------------------------------
     Playing Card Renderer
     ------------------------------------------------------------------------ */
  function drawPlayingCard(ctx, cx, cy, cw, ch, card, faceUp, flipScaleX, enterT) {
    const et = clamp(enterT === undefined ? 1 : enterT, 0, 1);
    const ease = easeOutCubic(et);
    const sx = Math.max(0.03, Math.abs(flipScaleX === undefined ? 1 : flipScaleX));
    const offsetY = (1 - ease) * -16;
    const r = Math.max(4, Math.min(8, cw * 0.11));

    ctx.save();
    ctx.translate(cx, cy + offsetY);
    ctx.scale(sx, 0.94 + 0.06 * ease);

    // Card drop shadow
    ctx.fillStyle = "rgba(2, 18, 17, 0.34)";
    roundRectPath(ctx, -cw * 0.5 + 1.5, -ch * 0.5 + 3.5, cw, ch, r);
    ctx.fill();

    // Card body
    ctx.fillStyle = "#FFFFFF";
    roundRectPath(ctx, -cw * 0.5, -ch * 0.5, cw, ch, r);
    ctx.fill();
    ctx.strokeStyle = faceUp ? "#CBD5E1" : "#E2E8F0";
    ctx.lineWidth = 1;
    roundRectPath(ctx, -cw * 0.5 + 0.5, -ch * 0.5 + 0.5, cw - 1, ch - 1, r);
    ctx.stroke();

    if (!faceUp) {
      const inset = Math.max(3, cw * 0.085);
      const iw = Math.max(2, cw - inset * 2);
      const ih = Math.max(2, ch - inset * 2);
      const ir = Math.max(2, r - 2);

      const grad = ctx.createLinearGradient(-iw * 0.5, -ih * 0.5, iw * 0.5, ih * 0.5);
      grad.addColorStop(0, "#1E3A8A");
      grad.addColorStop(1, "#0F172A");
      ctx.fillStyle = grad;
      roundRectPath(ctx, -iw * 0.5, -ih * 0.5, iw, ih, ir);
      ctx.fill();

      // Subtle clipped diamond lattice
      ctx.save();
      roundRectPath(ctx, -iw * 0.5 + 1, -ih * 0.5 + 1, Math.max(1, iw - 2), Math.max(1, ih - 2), Math.max(1, ir - 1));
      ctx.clip();
      ctx.strokeStyle = "rgba(191, 219, 254, 0.22)";
      ctx.lineWidth = 0.8;
      const step = Math.max(7, cw * 0.14);
      ctx.beginPath();
      for (let d = -ih; d <= iw + ih; d += step) {
        ctx.moveTo(-iw * 0.5 + d, -ih * 0.5);
        ctx.lineTo(-iw * 0.5 + d - ih, ih * 0.5);
        ctx.moveTo(-iw * 0.5 + d, -ih * 0.5);
        ctx.lineTo(-iw * 0.5 + d + ih, ih * 0.5);
      }
      ctx.stroke();
      ctx.restore();

      ctx.strokeStyle = "rgba(219, 234, 254, 0.42)";
      ctx.lineWidth = 0.9;
      roundRectPath(ctx, -iw * 0.5 + 2.5, -ih * 0.5 + 2.5, Math.max(1, iw - 5), Math.max(1, ih - 5), Math.max(1, ir - 1));
      ctx.stroke();

      // Center diamond emblem
      const dm = Math.max(4, Math.min(9, cw * 0.14));
      ctx.fillStyle = "rgba(219, 234, 254, 0.85)";
      ctx.beginPath();
      ctx.moveTo(0, -dm * 1.25);
      ctx.lineTo(dm, 0);
      ctx.lineTo(0, dm * 1.25);
      ctx.lineTo(-dm, 0);
      ctx.closePath();
      ctx.fill();
      ctx.restore();
      return;
    }

    const suit = SUITS[card.suit] || SUITS[0];
    const rankStr = RANKS[card.rank - 1] || String(card.rank);
    const ink = suit.red ? "#B91C1C" : "#0F172A";
    const cornerFont = Math.max(10, Math.round(cw * (rankStr.length > 1 ? 0.21 : 0.24)));
    const cornerSuit = Math.max(9, Math.round(cw * 0.2));
    const padX = Math.max(4.5, cw * 0.11);
    const padY = Math.max(4.5, ch * 0.085);

    ctx.fillStyle = ink;
    // Top-left corner pip
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    const pipX = -cw * 0.5 + padX + cornerFont * 0.34;
    ctx.font = "700 " + cornerFont + "px " + FONT_SANS;
    ctx.fillText(rankStr, pipX, -ch * 0.5 + padY);
    ctx.font = cornerSuit + "px " + FONT_SERIF;
    ctx.fillText(suit.symbol, pipX, -ch * 0.5 + padY + cornerFont * 0.98);

    // Bottom-right corner pip (inverted)
    ctx.save();
    ctx.rotate(Math.PI);
    ctx.font = "700 " + cornerFont + "px " + FONT_SANS;
    ctx.fillText(rankStr, pipX, -ch * 0.5 + padY);
    ctx.font = cornerSuit + "px " + FONT_SERIF;
    ctx.fillText(suit.symbol, pipX, -ch * 0.5 + padY + cornerFont * 0.98);
    ctx.restore();

    // Subtle inner tint panel for face cards (J / Q / K)
    if (card.rank >= 11) {
      const fx = cw * 0.27;
      const fy = ch * 0.3;
      ctx.fillStyle = suit.red ? "rgba(185, 28, 28, 0.055)" : "rgba(15, 23, 42, 0.05)";
      roundRectPath(ctx, -fx, -fy, fx * 2, fy * 2, 4);
      ctx.fill();
      ctx.strokeStyle = suit.red ? "rgba(185, 28, 28, 0.24)" : "rgba(30, 64, 175, 0.22)";
      ctx.lineWidth = 0.8;
      roundRectPath(ctx, -fx, -fy, fx * 2, fy * 2, 4);
      ctx.stroke();

      ctx.fillStyle = ink;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.font = "700 " + Math.max(15, Math.round(cw * 0.34)) + "px " + FONT_SERIF;
      ctx.fillText(rankStr, 0, -ch * 0.05);
      ctx.font = Math.max(12, Math.round(cw * 0.24)) + "px " + FONT_SERIF;
      ctx.fillText(suit.symbol, 0, ch * 0.15);
    } else {
      ctx.fillStyle = ink;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      const centerSize = Math.max(18, Math.round(cw * (card.rank === 1 ? 0.52 : 0.44)));
      ctx.font = centerSize + "px " + FONT_SERIF;
      ctx.fillText(suit.symbol, 0, 1);
    }

    ctx.restore();
  }

  /* ------------------------------------------------------------------------
     Blackjack Simulation Helpers (Exact Infinite-Deck Sutton & Barto Rules)
     ------------------------------------------------------------------------ */
  function cardValue(rank) {
    return rank >= 10 ? 10 : rank;
  }

  function evalCards(cards) {
    let raw = 0;
    let hasAce = false;
    for (let i = 0; i < cards.length; i++) {
      const v = cardValue(cards[i].rank);
      raw += v;
      if (v === 1) hasAce = true;
    }
    if (hasAce && raw + 10 <= 21) {
      return { sum: raw + 10, usable: true };
    }
    return { sum: raw, usable: false };
  }

  function bjIndex(usable, playerSum, dealerShowing) {
    return (usable ? 100 : 0) + (playerSum - 12) * 10 + (dealerShowing - 1);
  }

  function niceAxisStep(span, targetTicks) {
    const raw = Math.max(1e-6, span / Math.max(1, targetTicks));
    const pow = Math.pow(10, Math.floor(Math.log10(raw)));
    const frac = raw / pow;
    if (frac <= 1.2) return 1 * pow;
    if (frac <= 2.4) return 2 * pow;
    if (frac <= 6) return 5 * pow;
    return 10 * pow;
  }

  /* ------------------------------------------------------------------------
     Main Lab Specification
     ------------------------------------------------------------------------ */
  const LAB_SPEC = {
    id: "ch05-blackjack-mc-td",
    chapter: 5,
    title: "可玩 21 点价值曲面与 19 态随机游走 MC / TD 实训",
    subtitle:
      "亲自玩 21 点或一键跑十万局真实首次访问蒙特卡洛，看二维价值曲面从噪声中浮现；切换至 19 态随机游走直击 MC 与 TD(0) 的真实 RMSE 对决",
    tag: "无模型预测 · 可玩真采样",
    controls: [
      {
        id: "mode",
        type: "select",
        label: "微世界",
        options: [
          { value: "bj", label: "21 点（MC 曲面）" },
          { value: "rw", label: "19 态随机游走" }
        ],
        default: "bj"
      },
      {
        id: "ace",
        type: "select",
        label: "可用 A（21 点）",
        options: [
          { value: "no", label: "无可用 A" },
          { value: "yes", label: "有可用 A" }
        ],
        default: "no"
      },
      {
        id: "alpha",
        type: "slider",
        label: "步长 $\\alpha$",
        min: 0.01,
        max: 0.25,
        step: 0.01,
        default: 0.06,
        format: v => v.toFixed(2)
      },
      { id: "run1k", type: "button", label: "快跑 +2,000 局", tone: "teal" },
      { id: "run20k", type: "button", label: "快跑 +20,000 局", tone: "primary" },
      { id: "reset", type: "button", label: "清空样本", tone: "gold" }
    ],

    mount: function mount(host) {
      const mkRng =
        host && host.sim && typeof host.sim.mulberry32 === "function"
          ? host.sim.mulberry32
          : mulberry32;
      const store = host && host.store ? host.store : null;

      let mode = store ? String(store.get("mode") || "bj") : "bj";
      let aceSlice = store ? String(store.get("ace") || "no") : "no";
      let alpha = store ? clamp(Number(store.get("alpha")) || 0.06, 0.01, 0.25) : 0.06;

      let viewW = Math.max(1, (host && host.width) || 1200);
      let viewH = Math.max(1, (host && host.height) || 640);
      let elapsed = 0;
      let metricsTimer = 0;
      let lastCursor = "";

      function setCursor(c) {
        const next = c || "";
        if (next === lastCursor) return;
        lastCursor = next;
        if (host && host.canvas && host.canvas.style) {
          host.canvas.style.cursor = next;
        }
      }

      /* --------------------------------------------------------------------
         Mode 1 State: Blackjack MC + Playable Table
         -------------------------------------------------------------------- */
      let bjSeedCounter = 0;
      let bjSimRng = mkRng(5012026);
      let bjHandRng = mkRng(5022026);
      const bjV = new Float64Array(200);
      const bjN = new Int32Array(200);
      const bjVisitStamp = new Int32Array(200);
      let bjStamp = 0;
      const bjFlash = new Float32Array(200);
      let bjEpisodes = 0;
      let bjReturnSum = 0;
      let bjTrickleAccum = 0;
      const bjTrajBuf = new Int32Array(24);

      const bjTally = { win: 0, draw: 0, loss: 0 };
      const bjHand = {
        player: [],
        dealer: [],
        phase: "playing", // "playing" | "done"
        outcome: 0,       // +1 win, 0 draw, -1 loss
        resultText: "",
        holeRevealed: false,
        holeFlip: 0,      // 0 = face-down, 1 = face-up
        bannerT: 0
      };

      let bjHoverCell = null; // { sum, dealer, idx }
      let bjHoverBtn = null;
      let bjPressedBtn = null;
      let bjHitTargets = {
        hit: null,
        stand: null,
        deal: null,
        switchAce: null,
        sliceToggle: null,
        heatmap: null,
        profile: null
      };

      function drawFastVal() {
        const r = (bjSimRng() * 13) | 0;
        return r >= 9 ? 10 : r + 1;
      }

      function drawVisualCard() {
        return {
          rank: ((bjHandRng() * 13) | 0) + 1,
          suit: (bjHandRng() * 4) | 0,
          anim: 0
        };
      }

      function runBlackjackEpisodes(count, recordFlash) {
        const n = Math.max(0, count | 0);
        for (let ep = 0; ep < n; ep++) {
          const p1 = drawFastVal();
          const p2 = drawFastVal();
          const d1 = drawFastVal();
          const d2 = drawFastVal();

          let pRaw = p1 + p2;
          let pHasAce = p1 === 1 || p2 === 1;
          let pUsable = pHasAce && pRaw + 10 <= 21 ? 1 : 0;
          let pSum = pUsable ? pRaw + 10 : pRaw;

          let dRaw = d1 + d2;
          let dHasAce = d1 === 1 || d2 === 1;
          let dSum = dHasAce && dRaw + 10 <= 21 ? dRaw + 10 : dRaw;

          let tLen = 0;
          let G = 0;
          let settled = false;

          if (pSum === 21) {
            bjTrajBuf[tLen++] = 100 + 90 + (d1 - 1);
            G = dSum === 21 ? 0 : 1;
            settled = true;
          } else {
            while (true) {
              if (pSum >= 12) {
                bjTrajBuf[tLen++] = pUsable * 100 + (pSum - 12) * 10 + (d1 - 1);
              }
              if (pSum >= 20) break;
              const c = drawFastVal();
              pRaw += c;
              if (c === 1) pHasAce = true;
              pUsable = pHasAce && pRaw + 10 <= 21 ? 1 : 0;
              pSum = pUsable ? pRaw + 10 : pRaw;
              if (pSum > 21) {
                G = -1;
                settled = true;
                break;
              }
            }
          }

          if (!settled) {
            while (dSum < 17) {
              const c = drawFastVal();
              dRaw += c;
              if (c === 1) dHasAce = true;
              dSum = dHasAce && dRaw + 10 <= 21 ? dRaw + 10 : dRaw;
            }
            if (dSum > 21 || pSum > dSum) G = 1;
            else if (pSum < dSum) G = -1;
            else G = 0;
          }

          bjStamp++;
          if (bjStamp >= 0x70000000) {
            bjVisitStamp.fill(0);
            bjStamp = 1;
          }
          for (let i = 0; i < tLen; i++) {
            const idx = bjTrajBuf[i];
            if (bjVisitStamp[idx] === bjStamp) continue;
            bjVisitStamp[idx] = bjStamp;
            bjN[idx]++;
            bjV[idx] += (G - bjV[idx]) / bjN[idx];
            if (recordFlash && bjEpisodes < 6000) {
              bjFlash[idx] = 1;
            }
          }

          bjEpisodes++;
          bjReturnSum += G;
        }
      }

      function settleHumanHand(outcome, text) {
        bjHand.phase = "done";
        bjHand.outcome = outcome;
        bjHand.resultText = text;
        bjHand.holeRevealed = true;
        bjHand.bannerT = 0;
        if (outcome > 0) bjTally.win++;
        else if (outcome < 0) bjTally.loss++;
        else bjTally.draw++;
        pushMetrics();
      }

      function dealHumanHand(preferDecisionState) {
        let pCards, dCards, pEval, dEval;
        const tries = preferDecisionState ? 64 : 1;
        for (let k = 0; k < tries; k++) {
          pCards = [drawVisualCard(), drawVisualCard()];
          dCards = [drawVisualCard(), drawVisualCard()];
          pEval = evalCards(pCards);
          dEval = evalCards(dCards);
          if (!preferDecisionState) break;
          if (!pEval.usable && pEval.sum >= 12 && pEval.sum <= 19) break;
        }
        pCards[0].anim = preferDecisionState ? 1 : -0.02;
        pCards[1].anim = preferDecisionState ? 1 : -0.14;
        dCards[0].anim = preferDecisionState ? 1 : -0.08;
        dCards[1].anim = preferDecisionState ? 1 : -0.2;

        bjHand.player = pCards;
        bjHand.dealer = dCards;
        bjHand.phase = "playing";
        bjHand.outcome = 0;
        bjHand.resultText = "";
        bjHand.holeRevealed = false;
        bjHand.holeFlip = 0;
        bjHand.bannerT = 0;

        if (!preferDecisionState && pEval.sum === 21) {
          if (dEval.sum === 21) {
            settleHumanHand(0, "和局 · 双方天生 21 点 (0)");
          } else {
            settleHumanHand(1, "玩家胜 · 天生 21 点 (+1)");
          }
        }
      }

      function humanHit() {
        if (bjHand.phase !== "playing") return;
        const c = drawVisualCard();
        c.anim = 0;
        bjHand.player.push(c);
        const ev = evalCards(bjHand.player);
        if (ev.sum > 21) {
          settleHumanHand(-1, "玩家爆牌 (" + MINUS + "1)");
        } else if (ev.sum === 21) {
          humanStand();
        }
      }

      function humanStand() {
        if (bjHand.phase !== "playing") return;
        bjHand.holeRevealed = true;
        const pEval = evalCards(bjHand.player);
        let dEval = evalCards(bjHand.dealer);
        let delay = 0;
        while (dEval.sum < 17) {
          const c = drawVisualCard();
          delay -= 0.14;
          c.anim = delay;
          bjHand.dealer.push(c);
          dEval = evalCards(bjHand.dealer);
        }
        if (dEval.sum > 21) {
          settleHumanHand(1, "庄家爆牌 · 玩家胜 (+1)");
        } else if (pEval.sum > dEval.sum) {
          settleHumanHand(1, "玩家胜 (+1)");
        } else if (pEval.sum < dEval.sum) {
          settleHumanHand(-1, "庄家胜 (" + MINUS + "1)");
        } else {
          settleHumanHand(0, "和局 (0)");
        }
      }

      function getBjRowMean(usableFlag, sum) {
        let acc = 0;
        let cnt = 0;
        const base = (usableFlag ? 100 : 0) + (sum - 12) * 10;
        for (let d = 0; d < 10; d++) {
          if (bjN[base + d] > 0) {
            acc += bjV[base + d];
            cnt++;
          }
        }
        return cnt > 0 ? { val: acc / cnt, count: cnt } : { val: null, count: 0 };
      }

      function resetBlackjack() {
        bjSeedCounter++;
        bjSimRng = mkRng(5012026 + bjSeedCounter * 7919);
        bjHandRng = mkRng(5022026 + bjSeedCounter * 6271);
        bjV.fill(0);
        bjN.fill(0);
        bjVisitStamp.fill(0);
        bjFlash.fill(0);
        bjStamp = 0;
        bjEpisodes = 0;
        bjReturnSum = 0;
        bjTrickleAccum = 0;
        bjTally.win = 0;
        bjTally.draw = 0;
        bjTally.loss = 0;
        dealHumanHand(true);
        pushMetrics();
      }

      /* --------------------------------------------------------------------
         Mode 2 State: 19-State Random Walk (5 Parallel Independent Runs)
         -------------------------------------------------------------------- */
      let rwSeedCounter = 0;
      let rwRngs = [];
      let rwVtd = [];
      let rwVmc = [];
      let rwWalkRng = mkRng(5039945);
      const rwSeen = new Int32Array(RW_STATES + 2);
      let rwStamp = 0;
      let rwEpisodes = 0;
      let rwEpAccum = 0;

      const rwMeanTd = new Float64Array(RW_STATES + 2);
      const rwMeanMc = new Float64Array(RW_STATES + 2);
      const rwMinTd = new Float64Array(RW_STATES + 2);
      const rwMaxTd = new Float64Array(RW_STATES + 2);
      const rwMinMc = new Float64Array(RW_STATES + 2);
      const rwMaxMc = new Float64Array(RW_STATES + 2);

      let rwCurRmseTd = RW_INIT_RMSE;
      let rwCurRmseMc = RW_INIT_RMSE;
      let rwHist = []; // { ep, td, mc, tdMin, tdMax, mcMin, mcMax }
      let rwHistStride = 1;
      let rwHistMax = RW_INIT_RMSE;

      const rwVisual = {
        s: RW_START,
        prevS: RW_START,
        t: 1,
        stepTimer: 0,
        pauseTimer: 0,
        trail: [], // { s, life }
        termFlash: 0,
        termDir: 0
      };

      let rwHoverState = -1;
      let rwHoverHist = -1;
      let rwHitRegions = {
        topPlot: null,
        botPlot: null,
        stateXs: new Float64Array(RW_STATES + 2)
      };

      function computeRunRmse(arr) {
        let sumSq = 0;
        for (let i = 1; i <= RW_STATES; i++) {
          const d = arr[i] - RW_TRUE[i];
          sumSq += d * d;
        }
        return Math.sqrt(sumSq / RW_STATES);
      }

      function refreshRwStats() {
        for (let i = 1; i <= RW_STATES; i++) {
          let st = 0, sm = 0;
          let loT = Infinity, hiT = -Infinity;
          let loM = Infinity, hiM = -Infinity;
          for (let r = 0; r < RW_RUNS; r++) {
            const vt = rwVtd[r][i];
            const vm = rwVmc[r][i];
            st += vt;
            sm += vm;
            if (vt < loT) loT = vt;
            if (vt > hiT) hiT = vt;
            if (vm < loM) loM = vm;
            if (vm > hiM) hiM = vm;
          }
          rwMeanTd[i] = st / RW_RUNS;
          rwMeanMc[i] = sm / RW_RUNS;
          rwMinTd[i] = loT;
          rwMaxTd[i] = hiT;
          rwMinMc[i] = loM;
          rwMaxMc[i] = hiM;
        }
        let accTd = 0, accMc = 0;
        let loRt = Infinity, hiRt = -Infinity;
        let loRm = Infinity, hiRm = -Infinity;
        for (let r = 0; r < RW_RUNS; r++) {
          const rt = computeRunRmse(rwVtd[r]);
          const rm = computeRunRmse(rwVmc[r]);
          accTd += rt;
          accMc += rm;
          if (rt < loRt) loRt = rt;
          if (rt > hiRt) hiRt = rt;
          if (rm < loRm) loRm = rm;
          if (rm > hiRm) hiRm = rm;
        }
        rwCurRmseTd = accTd / RW_RUNS;
        rwCurRmseMc = accMc / RW_RUNS;
        const peak = Math.max(hiRt, hiRm, rwCurRmseTd, rwCurRmseMc);
        if (peak > rwHistMax) rwHistMax = peak;
        return {
          ep: rwEpisodes,
          td: rwCurRmseTd,
          mc: rwCurRmseMc,
          tdMin: loRt,
          tdMax: hiRt,
          mcMin: loRm,
          mcMax: hiRm
        };
      }

      function pushRwHistPoint(pt) {
        if (rwHist.length >= RW_MAX_HIST) {
          const next = [rwHist[0]];
          for (let i = 2; i < rwHist.length; i += 2) {
            next.push(rwHist[i]);
          }
          rwHist = next;
          rwHistStride *= 2;
        }
        const last = rwHist.length > 0 ? rwHist[rwHist.length - 1] : null;
        if (last && last.ep === pt.ep) {
          rwHist[rwHist.length - 1] = pt;
        } else {
          rwHist.push(pt);
        }
      }

      function runRandomWalkEpisodes(count) {
        const n = Math.max(0, count | 0);
        if (n === 0) return;
        const a = alpha;
        const recordEvery = n > 250 ? Math.max(rwHistStride, Math.ceil(n / 180)) : rwHistStride;

        for (let ep = 0; ep < n; ep++) {
          for (let r = 0; r < RW_RUNS; r++) {
            const rng = rwRngs[r];
            const vt = rwVtd[r];
            const vm = rwVmc[r];
            rwStamp++;
            if (rwStamp >= 0x70000000) {
              rwSeen.fill(0);
              rwStamp = 1;
            }
            let s = RW_START;
            let G = 0;
            let steps = 0;
            while (s >= 1 && s <= RW_STATES && steps < RW_MAX_STEPS) {
              steps++;
              if (rwSeen[s] !== rwStamp) rwSeen[s] = rwStamp;
              const ns = rng() < 0.5 ? s - 1 : s + 1;
              const rew = ns === RW_STATES + 1 ? 1 : ns === 0 ? -1 : 0;
              vt[s] += a * (rew + vt[ns] - vt[s]);
              s = ns;
              G = rew;
            }
            for (let i = 1; i <= RW_STATES; i++) {
              if (rwSeen[i] === rwStamp) {
                vm[i] += a * (G - vm[i]);
              }
            }
          }
          rwEpisodes++;
          const isLast = ep === n - 1;
          if (isLast || rwEpisodes % recordEvery === 0) {
            const pt = refreshRwStats();
            pushRwHistPoint(pt);
          }
        }
      }

      function resetRandomWalk() {
        rwSeedCounter++;
        const base = 5032026 + rwSeedCounter * 31337;
        rwRngs = [];
        rwVtd = [];
        rwVmc = [];
        for (let r = 0; r < RW_RUNS; r++) {
          rwRngs.push(mkRng(base + r * 9973));
          rwVtd.push(new Float64Array(RW_STATES + 2));
          rwVmc.push(new Float64Array(RW_STATES + 2));
        }
        rwWalkRng = mkRng(base + 7919);
        rwSeen.fill(0);
        rwStamp = 0;
        rwEpisodes = 0;
        rwEpAccum = 0;
        rwHistStride = 1;
        rwHistMax = RW_INIT_RMSE;
        rwHist = [];
        const initPt = refreshRwStats();
        rwHist.push(initPt);

        rwVisual.s = RW_START;
        rwVisual.prevS = RW_START;
        rwVisual.t = 1;
        rwVisual.stepTimer = 0;
        rwVisual.pauseTimer = 0;
        rwVisual.trail = [{ s: RW_START, life: 1 }];
        rwVisual.termFlash = 0;
        rwVisual.termDir = 0;
        pushMetrics();
      }

      /* --------------------------------------------------------------------
         HUD, Formula, and Mode-Specific Dock Sync
         -------------------------------------------------------------------- */
      function syncDockChrome() {
        if (!host || !host.canvas || typeof host.canvas.closest !== "function") return;
        const root = host.canvas.closest(".rll-root");
        if (!root || typeof root.querySelector !== "function") return;
        const btn1 = root.querySelector('[data-control-id="run1k"]');
        const btn2 = root.querySelector('[data-control-id="run20k"]');
        const aceCtrl = root.querySelector('[data-control-id="ace"]');
        const alphaCtrl = root.querySelector('[data-control-id="alpha"]');
        if (btn1) btn1.textContent = mode === "bj" ? "快跑 +2,000 局" : "快跑 +200 回合";
        if (btn2) btn2.textContent = mode === "bj" ? "快跑 +20,000 局" : "快跑 +2,000 回合";
        if (aceCtrl && aceCtrl.style) aceCtrl.style.opacity = mode === "bj" ? "1" : "0.45";
        if (alphaCtrl && alphaCtrl.style) alphaCtrl.style.opacity = mode === "rw" ? "1" : "0.45";
      }

      function syncFormulaAndHint() {
        if (host && typeof host.setFormula === "function") {
          host.setFormula(mode === "bj" ? FORMULA_BJ : FORMULA_RW);
        }
        if (host && typeof host.setHint === "function") {
          host.setHint(mode === "bj" ? HINT_BJ : HINT_RW);
        }
        syncDockChrome();
      }

      function pushMetrics() {
        if (!host || typeof host.setMetrics !== "function") return;
        if (mode === "bj") {
          const avgAll = bjEpisodes > 0 ? bjReturnSum / bjEpisodes : null;
          const row20 = getBjRowMean(aceSlice === "yes", 20);
          const netHuman = bjTally.win - bjTally.loss;
          host.setMetrics([
            { label: "已采样局数", value: fmtInt(bjEpisodes), tone: "brand" },
            {
              label: "总均值",
              value: avgAll === null ? "\u2014" : fmtSigned(avgAll, 3, false),
              tone: avgAll === null ? "muted" : avgAll > 0.02 ? "teal" : avgAll < -0.02 ? "red" : "muted"
            },
            {
              label: "20 点胜率差",
              value: row20.val === null ? "\u2014" : fmtSigned(row20.val, 3, false),
              tone: row20.val === null ? "muted" : row20.val >= 0 ? "teal" : "red"
            },
            {
              label: "人类战绩",
              value: bjTally.win + "胜 " + bjTally.draw + "平 " + bjTally.loss + "负",
              tone: netHuman > 0 ? "green" : netHuman < 0 ? "red" : "muted"
            }
          ]);
        } else {
          const diff = rwCurRmseMc - rwCurRmseTd;
          host.setMetrics([
            { label: "已采样回合", value: fmtInt(rwEpisodes), tone: "brand" },
            { label: "TD(0) RMSE", value: fmtNum(rwCurRmseTd, 3), tone: "teal" },
            { label: "MC RMSE", value: fmtNum(rwCurRmseMc, 3), tone: "gold" },
            {
              label: "MC " + MINUS + " TD 差值",
              value: fmtSigned(diff, 3, false),
              tone: diff > 0.005 ? "teal" : diff < -0.005 ? "gold" : "muted"
            }
          ]);
        }
      }

      /* --------------------------------------------------------------------
         Rendering — Mode 1: Playable Blackjack + 10x10 Heatmap + Side Profile
         -------------------------------------------------------------------- */
      function drawActionButton(ctx, rect, label, keyHint, style) {
        const s = style || {};
        const enabled = s.enabled !== false;
        const hover = enabled && s.hover;
        const pressed = enabled && s.pressed;
        const pulse = enabled && s.pulse ? 0.5 + 0.5 * Math.sin(elapsed * 4.2) : 0;
        const r = Math.min(9, rect.h * 0.28);
        const dy = pressed ? 1 : 0;

        ctx.save();
        if (pulse > 0) {
          ctx.strokeStyle = "rgba(30, 64, 175, " + (0.2 + 0.32 * pulse).toFixed(3) + ")";
          ctx.lineWidth = 2.5;
          roundRectPath(ctx, rect.x - 2, rect.y - 2 + dy, rect.w + 4, rect.h + 4, r + 2);
          ctx.stroke();
        }

        if (enabled) {
          ctx.fillStyle = pressed ? (s.activeBg || s.bg) : hover ? (s.hoverBg || s.bg) : s.bg;
          roundRectPath(ctx, rect.x, rect.y + dy, rect.w, rect.h, r);
          ctx.fill();
          if (s.border) {
            ctx.strokeStyle = s.border;
            ctx.lineWidth = 1;
            roundRectPath(ctx, rect.x + 0.5, rect.y + 0.5 + dy, Math.max(0, rect.w - 1), Math.max(0, rect.h - 1), r);
            ctx.stroke();
          }
        } else {
          ctx.fillStyle = "#F1F5F9";
          roundRectPath(ctx, rect.x, rect.y, rect.w, rect.h, r);
          ctx.fill();
          ctx.strokeStyle = "#E2E8F0";
          ctx.lineWidth = 1;
          roundRectPath(ctx, rect.x + 0.5, rect.y + 0.5, Math.max(0, rect.w - 1), Math.max(0, rect.h - 1), r);
          ctx.stroke();
        }

        const fSize = clamp(Math.round(rect.h * 0.36), 10.5, 13);
        const fullText = keyHint ? label + " (" + keyHint + ")" : label;
        ctx.font = "600 " + fSize + "px " + FONT_SANS;
        const fitText = measureW(ctx, fullText) <= rect.w - 10 ? fullText : label;
        ctx.fillStyle = enabled ? (s.fg || "#FFFFFF") : "#94A3B8";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(fitText, rect.x + rect.w * 0.5, rect.y + rect.h * 0.5 + dy + 0.5);
        ctx.restore();
      }

      function renderBlackjack(ctx, w, h) {
        const padX = clamp(Math.round(w * 0.02), 12, 24);
        const stacked = w < 760;
        let leftRect, rightRect;

        // Reserve generous safe zones for floating .rll-metrics (top-right) and .rll-formula (bottom-left)
        if (!stacked) {
          const gap = clamp(Math.round(w * 0.018), 14, 22);
          const availW = Math.max(320, w - padX * 2 - gap);
          const leftW = clamp(Math.round(availW * 0.39), 270, 500);
          const rightW = Math.max(240, availW - leftW);
          const leftTop = w < 1040 ? 68 : 16;
          const rightTop = w < 860 ? 102 : 68;
          const leftBottom = 74;
          const rightBottom = padX + leftW + gap < 610 ? 74 : 20;
          leftRect = { x: padX, y: leftTop, w: leftW, h: Math.max(260, h - leftTop - leftBottom) };
          rightRect = { x: padX + leftW + gap, y: rightTop, w: rightW, h: Math.max(260, h - rightTop - rightBottom) };
        } else {
          const gap = 12;
          const topSafe = w < 540 ? 104 : 68;
          const botSafe = 74;
          const availW = Math.max(240, w - padX * 2);
          const availH = Math.max(360, h - topSafe - botSafe - gap);
          const topH = Math.round(availH * 0.44);
          leftRect = { x: padX, y: topSafe, w: availW, h: topH };
          rightRect = { x: padX, y: topSafe + topH + gap, w: availW, h: availH - topH };
        }

        bjHitTargets = {
          hit: null,
          stand: null,
          deal: null,
          switchAce: null,
          sliceToggle: null,
          heatmap: null,
          profile: null
        };

        const viewUsable = aceSlice === "yes";
        const pEval = evalCards(bjHand.player);
        const dEval = evalCards(bjHand.dealer);
        const dealerUpVal = bjHand.dealer.length > 0 ? cardValue(bjHand.dealer[0].rank) : 1;
        const dealerUpLabel = DEALER_LABELS[dealerUpVal - 1] || "A";

        /* --- LEFT PANEL: Playable Blackjack Card Table --- */
        drawCardPanel(ctx, leftRect, 14);
        const lp = clamp(Math.round(leftRect.w * 0.04), 10, 18);
        const headY = leftRect.y + 22;

        ctx.save();
        ctx.font = "700 13.5px " + FONT_SANS;
        ctx.fillStyle = "#0F172A";
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText("21 点对局台", leftRect.x + lp, headY);
        ctx.restore();

        if (leftRect.w >= 310) {
          drawPill(ctx, leftRect.x + leftRect.w - lp, headY, "无限副牌 · 庄家 17 点停", {
            align: "right",
            h: 20,
            padX: 8,
            font: "500 10.5px " + FONT_SANS,
            fill: "#F8FAFC",
            stroke: "#E2E8F0",
            color: "#64748B"
          });
        }

        const btnH = clamp(Math.round(leftRect.h * 0.088), 30, 38);
        const refStripH = leftRect.h >= 340 ? 28 : 22;
        const feltX = leftRect.x + lp;
        const feltY = leftRect.y + 39;
        const feltW = Math.max(120, leftRect.w - lp * 2);
        const feltH = Math.max(120, leftRect.h - 39 - refStripH - btnH - lp - 14);

        // Felt table surface
        ctx.save();
        const feltGrad = ctx.createRadialGradient(
          feltX + feltW * 0.5,
          feltY + feltH * 0.45,
          Math.max(10, feltW * 0.08),
          feltX + feltW * 0.5,
          feltY + feltH * 0.5,
          Math.max(feltW, feltH) * 0.78
        );
        feltGrad.addColorStop(0, "#14534D");
        feltGrad.addColorStop(0.68, "#0E3F3B");
        feltGrad.addColorStop(1, "#092B29");
        ctx.fillStyle = feltGrad;
        roundRectPath(ctx, feltX, feltY, feltW, feltH, 12);
        ctx.fill();

        ctx.strokeStyle = "rgba(255, 255, 255, 0.14)";
        ctx.lineWidth = 1;
        roundRectPath(ctx, feltX + 6, feltY + 6, Math.max(1, feltW - 12), Math.max(1, feltH - 12), 8);
        ctx.stroke();

        // Subtle center divider line
        const midFeltY = feltY + feltH * 0.5;
        ctx.strokeStyle = "rgba(204, 251, 241, 0.14)";
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.moveTo(feltX + 18, midFeltY);
        ctx.lineTo(feltX + feltW - 18, midFeltY);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.restore();

        // Card sizing inside felt (guarantees clear center lane for result banner at any height)
        const labelInset = clamp(Math.round(feltH * 0.068), 14, 24);
        const labelToCard = clamp(Math.round(feltH * 0.036), 8, 15);
        const centerLane = clamp(Math.round(feltH * 0.11), 24, 38);
        const cardH = clamp(
          Math.floor((feltH - labelInset * 2 - labelToCard * 2 - centerLane) * 0.5),
          36,
          106
        );
        const cardW = Math.round(cardH * 0.71);

        function drawHandRow(cards, cy, hideSecond) {
          const n = cards.length;
          if (n === 0) return;
          const idealGap = Math.max(6, Math.round(cardW * 0.14));
          const maxSpan = Math.max(cardW, feltW - 34);
          let step = cardW + idealGap;
          if (n > 1 && cardW + (n - 1) * step > maxSpan) {
            step = (maxSpan - cardW) / (n - 1);
          }
          const totalW = cardW + (n - 1) * step;
          const startX = feltX + (feltW - totalW) * 0.5 + cardW * 0.5;
          for (let i = 0; i < n; i++) {
            const card = cards[i];
            if (card.anim < 0) continue;
            const cx = startX + i * step;
            let isUp = true;
            let flipX = 1;
            if (hideSecond && i === 1) {
              const p = clamp(bjHand.holeFlip, 0, 1);
              isUp = p >= 0.5;
              flipX = Math.cos(Math.PI * p);
            }
            drawPlayingCard(ctx, cx, cy, cardW, cardH, card, isUp, flipX, card.anim);
          }
        }

        // Dealer zone
        const dealerLabelY = feltY + labelInset;
        const dealerCardY = dealerLabelY + labelToCard + cardH * 0.5;
        ctx.save();
        ctx.font = "600 11.5px " + FONT_SANS;
        ctx.fillStyle = "rgba(240, 253, 250, 0.88)";
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText("庄家", feltX + 16, dealerLabelY);
        ctx.restore();

        const dealerBadgeText = bjHand.holeRevealed && bjHand.holeFlip >= 0.5
          ? (dEval.sum > 21 ? dEval.sum + " 点 · 爆牌" : dEval.sum + " 点")
          : "明牌 " + dealerUpLabel;
        drawPill(ctx, feltX + feltW - 16, dealerLabelY, dealerBadgeText, {
          align: "right",
          h: 20,
          padX: 8,
          font: "600 10.5px " + FONT_SANS,
          fill: "rgba(9, 43, 41, 0.62)",
          stroke: "rgba(204, 251, 241, 0.24)",
          color: "#F0FDFA"
        });
        drawHandRow(bjHand.dealer, dealerCardY, true);

        // Center banner or quiet dealer rule text
        if (bjHand.phase === "done" && bjHand.resultText) {
          const sc = 0.92 + 0.08 * easeOutCubic(bjHand.bannerT);
          ctx.save();
          ctx.translate(feltX + feltW * 0.5, midFeltY);
          ctx.scale(sc, sc);
          const isWin = bjHand.outcome > 0;
          const isLoss = bjHand.outcome < 0;
          drawPill(ctx, 0, 0, bjHand.resultText, {
            align: "center",
            h: 26,
            padX: 14,
            font: "700 11.5px " + FONT_SANS,
            fill: isWin ? "#0F766E" : isLoss ? "#B91C1C" : "#334155",
            stroke: isWin ? "#99F6E4" : isLoss ? "#FECACA" : "#CBD5E1",
            lineWidth: 1.2,
            color: "#FFFFFF"
          });
          ctx.restore();
        } else if (feltH >= 200) {
          ctx.save();
          ctx.font = "500 10.5px " + FONT_SANS;
          ctx.fillStyle = "rgba(204, 251, 241, 0.5)";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText("固定评估策略：低于 20 点要牌 · 20 及 21 点停牌", feltX + feltW * 0.5, midFeltY);
          ctx.restore();
        }

        // Player zone
        const playerLabelY = feltY + feltH - labelInset;
        const playerCardY = playerLabelY - labelToCard - cardH * 0.5;
        drawHandRow(bjHand.player, playerCardY, false);

        ctx.save();
        ctx.font = "600 11.5px " + FONT_SANS;
        ctx.fillStyle = "rgba(240, 253, 250, 0.92)";
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText("玩家", feltX + 16, playerLabelY);
        ctx.restore();

        const pBadgeText = pEval.sum > 21 ? pEval.sum + " 点 · 爆牌" : pEval.sum + " 点";
        const pBadgeRect = drawPill(ctx, feltX + feltW - 16, playerLabelY, pBadgeText, {
          align: "right",
          h: 21,
          padX: 9,
          font: "700 11px " + FONT_SANS,
          fill: pEval.sum > 21 ? "rgba(185, 28, 28, 0.85)" : pEval.sum >= 20 ? "rgba(15, 118, 110, 0.9)" : "rgba(15, 23, 42, 0.65)",
          stroke: "rgba(240, 253, 250, 0.3)",
          color: "#FFFFFF"
        });
        if (pEval.usable && pEval.sum <= 21) {
          drawPill(ctx, pBadgeRect.x - 6, playerLabelY, "可用 A", {
            align: "right",
            h: 20,
            padX: 7,
            font: "700 10.5px " + FONT_SANS,
            fill: "#FEF3C7",
            stroke: "#F59E0B",
            color: "#92400E"
          });
        }

        // Reference strip below felt (shows fixed-policy V(s) without polluting it)
        const refY = feltY + feltH + refStripH * 0.5 + 4;
        ctx.save();
        ctx.font = "500 11px " + FONT_SANS;
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillStyle = "#475569";
        let rightLimit = leftRect.x + leftRect.w - lp;
        const inTable = pEval.sum >= 12 && pEval.sum <= 21;
        if (inTable && pEval.usable !== viewUsable) {
          const chipTxt = pEval.usable ? "切至有可用 A" : "切至无可用 A";
          const chipRect = drawPill(ctx, rightLimit, refY, chipTxt, {
            align: "right",
            h: 20,
            padX: 8,
            font: "600 10.5px " + FONT_SANS,
            fill: bjHoverBtn === "switchAce" ? "#DBEAFE" : "#EFF6FF",
            stroke: "#93C5FD",
            color: "#1E40AF"
          });
          bjHitTargets.switchAce = chipRect;
          rightLimit = chipRect.x - 6;
        }
        let refText = "";
        if (bjHand.phase === "done") {
          refText = "手动对局不混入右侧固定策略估计，按 Enter 发下一手。";
        } else if (!inTable) {
          refText = "当前点数 " + pEval.sum + "（小于 12），要牌不会爆牌，未计入右侧状态表。";
        } else {
          const idx = bjIndex(pEval.usable, pEval.sum, dealerUpVal);
          const actStr = pEval.sum >= 20 ? "停牌" : "要牌";
          const vStr = bjN[idx] > 0 ? "V(s) = " + fmtSigned(bjV[idx], 2, false) : "尚无样本";
          refText = "策略参考：(" + pEval.sum + ", " + dealerUpLabel + ") 建议" + actStr + " · " + vStr;
        }
        ctx.beginPath();
        ctx.rect(feltX, refY - 12, Math.max(40, rightLimit - feltX), 24);
        ctx.clip();
        ctx.fillText(refText, feltX, refY);
        ctx.restore();

        // Action buttons
        const btnY = leftRect.y + leftRect.h - lp - btnH + 2;
        const btnGap = 8;
        const bw = (feltW - btnGap * 2) / 3;
        const hitRect = { x: feltX, y: btnY, w: bw, h: btnH };
        const standRect = { x: feltX + bw + btnGap, y: btnY, w: bw, h: btnH };
        const dealRect = { x: feltX + (bw + btnGap) * 2, y: btnY, w: bw, h: btnH };
        bjHitTargets.hit = hitRect;
        bjHitTargets.stand = standRect;
        bjHitTargets.deal = dealRect;

        const canAct = bjHand.phase === "playing";
        drawActionButton(ctx, hitRect, "要牌", "H", {
          enabled: canAct,
          hover: bjHoverBtn === "hit",
          pressed: bjPressedBtn === "hit",
          bg: "#0F766E",
          hoverBg: "#0D645D",
          activeBg: "#115E59"
        });
        drawActionButton(ctx, standRect, "停牌", "S", {
          enabled: canAct,
          hover: bjHoverBtn === "stand",
          pressed: bjPressedBtn === "stand",
          bg: "#1E40AF",
          hoverBg: "#1D4ED8",
          activeBg: "#1E3A8A"
        });
        drawActionButton(ctx, dealRect, "发下一手", "Enter", {
          enabled: !canAct,
          hover: bjHoverBtn === "deal",
          pressed: bjPressedBtn === "deal",
          pulse: !canAct,
          bg: "#0F172A",
          hoverBg: "#1E293B",
          activeBg: "#020617"
        });

        /* --- RIGHT PANEL: 10x10 2D Value Heatmap + Side Profile Curve --- */
        drawCardPanel(ctx, rightRect, 14);
        const rp = clamp(Math.round(rightRect.w * 0.03), 12, 20);
        const rHeadY = rightRect.y + 22;

        ctx.save();
        ctx.font = "700 13.5px " + FONT_SANS;
        ctx.fillStyle = "#0F172A";
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        const hTitle = "状态价值曲面 V(s)";
        ctx.fillText(hTitle, rightRect.x + rp, rHeadY);
        const hTitleW = measureW(ctx, hTitle);
        ctx.restore();

        bjHitTargets.sliceToggle = drawPill(
          ctx,
          rightRect.x + rp + hTitleW + 8,
          rHeadY,
          viewUsable ? "有可用 A" : "无可用 A",
          {
            align: "left",
            h: 20,
            padX: 8,
            font: "600 10.5px " + FONT_SANS,
            fill: viewUsable ? "#FEF3C7" : bjHoverBtn === "sliceToggle" ? "#DBEAFE" : "#EFF6FF",
            stroke: viewUsable ? "#F59E0B" : "#BFDBFE",
            color: viewUsable ? "#92400E" : "#1E40AF"
          }
        );

        // Diverging colorbar legend in header right
        const cbW = clamp(Math.round(rightRect.w * 0.19), 76, 142);
        const cbH = 8;
        const cbRight = rightRect.x + rightRect.w - rp - 18;
        const cbX = cbRight - cbW;
        if (cbX > bjHitTargets.sliceToggle.x + bjHitTargets.sliceToggle.w + 34) {
          ctx.save();
          const cbGrad = ctx.createLinearGradient(cbX, 0, cbRight, 0);
          cbGrad.addColorStop(0, rgbStr(valueColorRgb(-1)));
          cbGrad.addColorStop(0.25, rgbStr(valueColorRgb(-0.5)));
          cbGrad.addColorStop(0.5, rgbStr(valueColorRgb(0)));
          cbGrad.addColorStop(0.75, rgbStr(valueColorRgb(0.5)));
          cbGrad.addColorStop(1, rgbStr(valueColorRgb(1)));
          ctx.fillStyle = cbGrad;
          roundRectPath(ctx, cbX, rHeadY - cbH * 0.5, cbW, cbH, 4);
          ctx.fill();
          ctx.strokeStyle = "#CBD5E1";
          ctx.lineWidth = 0.8;
          roundRectPath(ctx, cbX, rHeadY - cbH * 0.5, cbW, cbH, 4);
          ctx.stroke();

          ctx.font = "600 10px " + FONT_MONO;
          ctx.fillStyle = "#64748B";
          ctx.textBaseline = "middle";
          ctx.textAlign = "right";
          ctx.fillText(MINUS + "1", cbX - 5, rHeadY + 0.5);
          ctx.textAlign = "center";
          ctx.fillText("0", cbX + cbW * 0.5, rHeadY + cbH + 4);
          ctx.textAlign = "left";
          ctx.fillText("+1", cbRight + 4, rHeadY + 0.5);
          ctx.restore();
        }

        const yAxisW = 42;
        const colHeadH = 34;
        const footH = 22;
        const innerX = rightRect.x + rp + yAxisW;
        const innerY = rightRect.y + 42 + colHeadH;
        const innerW = Math.max(180, rightRect.w - rp * 2 - yAxisW);
        const innerH = Math.max(140, rightRect.h - 42 - colHeadH - footH - rp + 4);

        const showProfile = innerW >= 290;
        const profGap = showProfile ? clamp(Math.round(innerW * 0.036), 14, 24) : 0;
        const profW = showProfile ? clamp(Math.round(innerW * 0.27), 96, 185) : 0;
        const gridW = Math.max(140, innerW - profW - profGap);
        const gridH = innerH;
        const cellW = gridW / 10;
        const cellH = gridH / 10;

        bjHitTargets.heatmap = { x: innerX, y: innerY, w: gridW, h: gridH };
        if (showProfile) {
          bjHitTargets.profile = { x: innerX + gridW + profGap, y: innerY, w: profW, h: gridH };
        }

        // Axis titles and column headers (dealer showing card)
        ctx.save();
        ctx.font = "600 10.5px " + FONT_SANS;
        ctx.fillStyle = "#64748B";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText("庄家明牌", innerX + gridW * 0.5, innerY - 24);

        ctx.font = "700 11px " + FONT_MONO;
        ctx.fillStyle = "#334155";
        for (let d = 0; d < 10; d++) {
          ctx.fillText(DEALER_LABELS[d], innerX + (d + 0.5) * cellW, innerY - 9);
        }

        // Row labels (player sum 21 at top down to 12 at bottom)
        ctx.textAlign = "right";
        for (let r = 0; r < 10; r++) {
          const sum = 21 - r;
          ctx.fillStyle = sum >= 20 ? "#0F766E" : "#334155";
          ctx.fillText(String(sum), innerX - 7, innerY + (r + 0.5) * cellH);
        }

        // Rotated Y-axis label
        ctx.save();
        ctx.translate(rightRect.x + rp + 10, innerY + gridH * 0.5);
        ctx.rotate(-Math.PI * 0.5);
        ctx.font = "600 10.5px " + FONT_SANS;
        ctx.fillStyle = "#64748B";
        ctx.textAlign = "center";
        ctx.fillText("玩家点数", 0, 0);
        ctx.restore();
        ctx.restore();

        // Draw 10x10 heatmap cells
        const showDigits = cellW >= 25 && cellH >= 15;
        const compactNum = cellW < 39;
        const cellFont = clamp(Math.round(Math.min(cellW * (compactNum ? 0.3 : 0.23), cellH * 0.42)), 8.5, 11);

        ctx.save();
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        for (let r = 0; r < 10; r++) {
          const sum = 21 - r;
          const cy = innerY + r * cellH;
          for (let d = 0; d < 10; d++) {
            const cx = innerX + d * cellW;
            const idx = bjIndex(viewUsable, sum, d + 1);
            const cnt = bjN[idx];
            if (cnt > 0) {
              const rgb = valueColorRgb(bjV[idx]);
              ctx.fillStyle = rgbStr(rgb);
              ctx.fillRect(cx + 0.6, cy + 0.6, Math.max(1, cellW - 1.2), Math.max(1, cellH - 1.2));
              if (showDigits) {
                ctx.font = "600 " + cellFont + "px " + FONT_MONO;
                ctx.fillStyle = valueInk(rgb);
                ctx.fillText(fmtSigned(bjV[idx], 2, compactNum), cx + cellW * 0.5, cy + cellH * 0.5 + 0.4);
              }
            } else {
              ctx.fillStyle = "#F1F5F9";
              ctx.fillRect(cx + 0.6, cy + 0.6, Math.max(1, cellW - 1.2), Math.max(1, cellH - 1.2));
              if (showDigits) {
                ctx.font = "500 " + cellFont + "px " + FONT_SANS;
                ctx.fillStyle = "#94A3B8";
                ctx.fillText("\u2014", cx + cellW * 0.5, cy + cellH * 0.5);
              }
            }

            const fl = bjFlash[idx];
            if (fl > 0.02) {
              ctx.strokeStyle = "rgba(255, 255, 255, " + (fl * 0.85).toFixed(3) + ")";
              ctx.lineWidth = 2;
              ctx.strokeRect(cx + 2, cy + 2, Math.max(1, cellW - 4), Math.max(1, cellH - 4));
            }
          }
        }

        // Outer border of heatmap
        ctx.strokeStyle = "#CBD5E1";
        ctx.lineWidth = 1;
        ctx.strokeRect(innerX, innerY, gridW, gridH);

        // Policy threshold divider between sum 20 and sum 19 (row index 2)
        const threshY = innerY + 2 * cellH;
        ctx.strokeStyle = "rgba(15, 23, 42, 0.72)";
        ctx.lineWidth = 1.6;
        ctx.setLineDash([5, 3]);
        ctx.beginPath();
        ctx.moveTo(innerX - 3, threshY);
        ctx.lineTo(innerX + gridW + (showProfile ? profGap + profW : 3), threshY);
        ctx.stroke();
        ctx.setLineDash([]);

        // Highlight player's current cell (sum, dealerShowing)
        if (inTable) {
          const pr = 21 - pEval.sum;
          const pd = dealerUpVal - 1;
          const hx = innerX + pd * cellW;
          const hy = innerY + pr * cellH;
          const sameSlice = pEval.usable === viewUsable;
          ctx.save();
          if (sameSlice) {
            const pulse = 0.5 + 0.5 * Math.sin(elapsed * 4.5);
            ctx.strokeStyle = "#FFFFFF";
            ctx.lineWidth = 4;
            roundRectPath(ctx, hx + 1, hy + 1, Math.max(1, cellW - 2), Math.max(1, cellH - 2), 3);
            ctx.stroke();
            ctx.strokeStyle = pulse > 0.5 ? "#1E40AF" : "#2563EB";
            ctx.lineWidth = 2.4;
            roundRectPath(ctx, hx + 1, hy + 1, Math.max(1, cellW - 2), Math.max(1, cellH - 2), 3);
            ctx.stroke();
          } else {
            ctx.strokeStyle = "#1E40AF";
            ctx.lineWidth = 1.8;
            ctx.setLineDash([3, 2]);
            ctx.strokeRect(hx + 1.5, hy + 1.5, Math.max(1, cellW - 3), Math.max(1, cellH - 3));
            ctx.setLineDash([]);
          }
          ctx.restore();
        }

        // Highlight hovered cell
        if (bjHoverCell) {
          const hr = 21 - bjHoverCell.sum;
          const hd = bjHoverCell.dealer - 1;
          ctx.strokeStyle = "#0F172A";
          ctx.lineWidth = 2;
          ctx.strokeRect(innerX + hd * cellW + 1, innerY + hr * cellH + 1, Math.max(1, cellW - 2), Math.max(1, cellH - 2));
        }
        ctx.restore();

        // Side profile curve: V(sum) averaged over dealer showing cards A..10
        if (showProfile) {
          const px = innerX + gridW + profGap;
          const py = innerY;
          const xOf = v => px + ((clamp(v, -1, 1) + 1) * 0.5) * profW;
          const xZero = xOf(0);

          ctx.save();
          ctx.fillStyle = "#F8FAFC";
          ctx.fillRect(px, py, profW, gridH);
          ctx.strokeStyle = "#E2E8F0";
          ctx.lineWidth = 1;
          ctx.strokeRect(px, py, profW, gridH);

          ctx.font = "600 10.5px " + FONT_SANS;
          ctx.fillStyle = "#64748B";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText("按庄家均值", px + profW * 0.5, py - 24);

          ctx.font = "600 9.5px " + FONT_MONO;
          ctx.fillText(MINUS + "1", px + 4, py - 9);
          ctx.fillText("0", xZero, py - 9);
          ctx.fillText("+1", px + profW - 4, py - 9);

          // Horizontal row guides & vertical gridlines
          ctx.strokeStyle = "#E2E8F0";
          ctx.lineWidth = 0.8;
          for (let g = -0.5; g <= 0.5; g += 0.5) {
            const gx = xOf(g);
            ctx.beginPath();
            ctx.moveTo(gx, py);
            ctx.lineTo(gx, py + gridH);
            ctx.stroke();
          }
          ctx.strokeStyle = "#94A3B8";
          ctx.lineWidth = 1;
          ctx.setLineDash([3, 3]);
          ctx.beginPath();
          ctx.moveTo(xZero, py);
          ctx.lineTo(xZero, py + gridH);
          ctx.stroke();
          ctx.setLineDash([]);

          // Gather row averages
          const pts = [];
          for (let r = 0; r < 10; r++) {
            const sum = 21 - r;
            const rm = getBjRowMean(viewUsable, sum);
            if (rm.val !== null) {
              pts.push({ r: r, sum: sum, val: rm.val, x: xOf(rm.val), y: py + (r + 0.5) * cellH });
            }
          }

          // Subtle horizontal bars from 0 to mean value for unmistakable cliff feel
          const barH = Math.max(3, cellH * 0.34);
          for (let i = 0; i < pts.length; i++) {
            const pt = pts[i];
            const isPos = pt.val >= 0;
            ctx.fillStyle = isPos ? "rgba(15, 118, 110, 0.22)" : "rgba(185, 28, 28, 0.20)";
            const bx = isPos ? xZero : pt.x;
            const bwBar = Math.max(0.5, Math.abs(pt.x - xZero));
            ctx.fillRect(bx, pt.y - barH * 0.5, bwBar, barH);
          }

          // Connecting profile polyline
          if (pts.length >= 2) {
            ctx.strokeStyle = "#0F172A";
            ctx.lineWidth = 1.9;
            ctx.lineJoin = "round";
            ctx.beginPath();
            ctx.moveTo(pts[0].x, pts[0].y);
            for (let i = 1; i < pts.length; i++) {
              ctx.lineTo(pts[i].x, pts[i].y);
            }
            ctx.stroke();
          }

          // Row dots and key callouts (21, 20, 19, or hovered row)
          const hoverSum = bjHoverCell ? bjHoverCell.sum : inTable && pEval.usable === viewUsable ? pEval.sum : -1;
          for (let i = 0; i < pts.length; i++) {
            const pt = pts[i];
            const active = pt.sum === hoverSum;
            ctx.fillStyle = pt.val >= 0 ? "#0F766E" : "#B91C1C";
            ctx.beginPath();
            ctx.arc(pt.x, pt.y, active ? 4.8 : 3.2, 0, Math.PI * 2);
            ctx.fill();
            ctx.strokeStyle = "#FFFFFF";
            ctx.lineWidth = 1.2;
            ctx.stroke();

            if ((profW >= 112 && (pt.sum === 21 || pt.sum === 20 || pt.sum === 19 || pt.sum === 12)) || active) {
              const txt = fmtSigned(pt.val, 2, false);
              ctx.font = (active ? "700 " : "600 ") + "9.5px " + FONT_MONO;
              const tw = measureW(ctx, txt);
              const placeLeft = pt.x + tw + 8 > px + profW - 2;
              const tx = placeLeft ? Math.max(px + 3, pt.x - tw - 7) : pt.x + 7;
              ctx.fillStyle = active ? "#0F172A" : "#475569";
              ctx.textAlign = "left";
              ctx.textBaseline = "middle";
              const ty = pt.sum === 19 && !placeLeft ? pt.y + 8 : pt.y + 0.5;
              ctx.fillText(txt, tx, ty);
            }
          }

          // Label the 19|20 cliff
          if (profW >= 118) {
            ctx.font = "600 9px " + FONT_SANS;
            ctx.fillStyle = "#334155";
            ctx.textAlign = "left";
            ctx.textBaseline = "bottom";
            ctx.fillText("停牌线 s = 20", px + 3, threshY - 2);
          }
          ctx.restore();
        }

        // Footer note inside right card
        ctx.save();
        ctx.font = "500 10.5px " + FONT_SANS;
        ctx.fillStyle = "#64748B";
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        const footText = viewUsable
          ? "有可用 A 状态出现频率较低，初期方差更大；虚线为停牌阈值 s = 20。"
          : "蓝框标出当前玩家手牌状态；虚线分隔 19 与 20 点停牌阈值，悬停方格查看 N(s)。";
        ctx.beginPath();
        ctx.rect(rightRect.x + rp, rightRect.y + rightRect.h - footH - 2, rightRect.w - rp * 2, footH + 2);
        ctx.clip();
        ctx.fillText(footText, rightRect.x + rp, rightRect.y + rightRect.h - footH * 0.5 - 2);
        ctx.restore();

        // Floating hover tooltip on heatmap
        if (bjHoverCell) {
          const idx = bjHoverCell.idx;
          const cnt = bjN[idx];
          const valStr = cnt > 0 ? fmtSigned(bjV[idx], 3, false) : "尚无样本";
          const line1 =
            "玩家 " + bjHoverCell.sum + " · 庄家 " + DEALER_LABELS[bjHoverCell.dealer - 1] + " · " + (viewUsable ? "有可用 A" : "无可用 A");
          const line2 = "V(s) = " + valStr + "   N(s) = " + fmtInt(cnt);
          const line3 = "固定策略动作：" + (bjHoverCell.sum >= 20 ? "停牌" : "要牌");

          ctx.save();
          ctx.font = "600 11px " + FONT_SANS;
          const w1 = measureW(ctx, line1);
          ctx.font = "600 11px " + FONT_MONO;
          const w2 = measureW(ctx, line2);
          ctx.font = "500 10.5px " + FONT_SANS;
          const w3 = measureW(ctx, line3);
          const tw = Math.max(w1, w2, w3) + 20;
          const th = 58;
          const anchorX = innerX + (bjHoverCell.dealer - 0.5) * cellW;
          const anchorY = innerY + (21 - bjHoverCell.sum) * cellH;
          let tx = anchorX + cellW * 0.55;
          let ty = anchorY - th * 0.35;
          if (tx + tw > rightRect.x + rightRect.w - 8) tx = anchorX - cellW * 0.55 - tw;
          tx = clamp(tx, rightRect.x + 8, rightRect.x + rightRect.w - tw - 8);
          ty = clamp(ty, rightRect.y + 8, rightRect.y + rightRect.h - th - 8);

          ctx.fillStyle = "rgba(15, 23, 42, 0.94)";
          roundRectPath(ctx, tx, ty, tw, th, 8);
          ctx.fill();
          ctx.strokeStyle = "rgba(148, 163, 184, 0.35)";
          ctx.lineWidth = 1;
          roundRectPath(ctx, tx + 0.5, ty + 0.5, tw - 1, th - 1, 8);
          ctx.stroke();

          ctx.textAlign = "left";
          ctx.textBaseline = "middle";
          ctx.font = "600 11px " + FONT_SANS;
          ctx.fillStyle = "#F8FAFC";
          ctx.fillText(line1, tx + 10, ty + 14);
          ctx.font = "600 11px " + FONT_MONO;
          ctx.fillStyle = cnt > 0 ? (bjV[idx] >= 0 ? "#5EEAD4" : "#FCA5A5") : "#CBD5E1";
          ctx.fillText(line2, tx + 10, ty + 31);
          ctx.font = "500 10.5px " + FONT_SANS;
          ctx.fillStyle = "#CBD5E1";
          ctx.fillText(line3, tx + 10, ty + 47);
          ctx.restore();
        }
      }

      /* --------------------------------------------------------------------
         Rendering — Mode 2: 19-State Random Walk (Chain + Value + RMSE)
         -------------------------------------------------------------------- */
      function drawLegendItem(ctx, rightX, y, label, kind, color) {
        ctx.save();
        ctx.font = "600 10.5px " + FONT_SANS;
        const tw = measureW(ctx, label);
        const swatchW = kind === "band" ? 14 : 18;
        const gap = 5;
        const total = swatchW + gap + tw;
        const sx = rightX - total;

        if (kind === "band") {
          ctx.fillStyle = color;
          roundRectPath(ctx, sx, y - 4, swatchW, 8, 2);
          ctx.fill();
        } else {
          ctx.strokeStyle = color;
          ctx.lineWidth = kind === "dashed" ? 1.8 : 2.3;
          if (kind === "dashed") ctx.setLineDash([4, 3]);
          ctx.beginPath();
          ctx.moveTo(sx, y);
          ctx.lineTo(sx + swatchW, y);
          ctx.stroke();
          ctx.setLineDash([]);
          if (kind === "dot") {
            ctx.fillStyle = color;
            ctx.beginPath();
            ctx.arc(sx + swatchW * 0.5, y, 2.8, 0, Math.PI * 2);
            ctx.fill();
          }
        }
        ctx.fillStyle = "#475569";
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText(label, sx + swatchW + gap, y + 0.5);
        ctx.restore();
        return total;
      }

      function renderRandomWalk(ctx, w, h) {
        const padX = clamp(Math.round(w * 0.022), 14, 26);
        const topSafe = w < 560 ? 104 : 66;
        const botSafe = 68;
        const availW = Math.max(280, w - padX * 2);
        const gap = clamp(Math.round((h - topSafe - botSafe) * 0.035), 12, 20);
        const availH = Math.max(300, h - topSafe - botSafe - gap);
        const topH = Math.round(availH * 0.46);
        const botH = availH - topH;

        const topRect = { x: padX, y: topSafe, w: availW, h: topH };
        const botRect = { x: padX, y: topSafe + topH + gap, w: availW, h: botH };

        /* --- TOP PANEL: 19-State Chain + Value Curves --- */
        drawCardPanel(ctx, topRect, 14);
        const tp = clamp(Math.round(topRect.w * 0.02), 12, 20);
        const tHeadY = topRect.y + 20;

        ctx.save();
        ctx.font = "700 13.5px " + FONT_SANS;
        ctx.fillStyle = "#0F172A";
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        const tTitle = "19 态随机游走与状态价值估计";
        ctx.fillText(tTitle, topRect.x + tp, tHeadY);
        const tTitleW = measureW(ctx, tTitle);
        ctx.restore();

        let tLeftEnd = topRect.x + tp + tTitleW;
        if (topRect.w >= 760) {
          const pillR = drawPill(ctx, tLeftEnd + 8, tHeadY, "\u03B3 = 1 · 左右等概率 0.5", {
            align: "left",
            h: 19,
            padX: 7,
            font: "500 10.5px " + FONT_SANS,
            fill: "#F8FAFC",
            stroke: "#E2E8F0",
            color: "#64748B"
          });
          tLeftEnd = pillR.x + pillR.w;
        }

        // Top-panel legend (only draw items that clear the left title cleanly)
        if (topRect.x + topRect.w - tp - tLeftEnd >= 230) {
          let lx = topRect.x + topRect.w - tp;
          if (lx - tLeftEnd >= 340) {
            lx -= drawLegendItem(ctx, lx, tHeadY, "5 次运行范围", "band", "rgba(100, 116, 139, 0.22)") + 12;
          }
          lx -= drawLegendItem(ctx, lx, tHeadY, "首次访问 MC", "dot", "#D97706") + 12;
          lx -= drawLegendItem(ctx, lx, tHeadY, "TD(0)", "dot", "#0F766E") + 12;
          if (lx - tLeftEnd >= 82) {
            // True value legend with subscript pi
            ctx.save();
            const sx = lx - 78;
            ctx.strokeStyle = "#475569";
            ctx.lineWidth = 1.8;
            ctx.setLineDash([4, 3]);
            ctx.beginPath();
            ctx.moveTo(sx, tHeadY);
            ctx.lineTo(sx + 18, tHeadY);
            ctx.stroke();
            ctx.setLineDash([]);
            ctx.font = "600 10.5px " + FONT_SANS;
            ctx.fillStyle = "#475569";
            ctx.textAlign = "left";
            ctx.textBaseline = "middle";
            ctx.fillText("真值", sx + 23, tHeadY + 0.5);
            const vw = drawSubText(ctx, "v", "\u03C0", sx + 47, tHeadY + 0.5, {
              size: 11.5,
              subSize: 8.5,
              italic: true,
              align: "left",
              color: "#475569"
            });
            ctx.font = "600 10.5px " + FONT_SERIF;
            ctx.fillText("(s)", sx + 47 + vw + 0.5, tHeadY + 0.5);
            ctx.restore();
          }
        }

        const axisL = 44;
        const axisR = 26;
        const plotX = topRect.x + tp + axisL;
        const plotW = Math.max(180, topRect.w - tp * 2 - axisL - axisR);
        const stepX = plotW / (RW_STATES + 1);
        const xAt = s => plotX + s * stepX;
        for (let i = 0; i <= RW_STATES + 1; i++) {
          rwHitRegions.stateXs[i] = xAt(i);
        }

        const chainY = topRect.y + 56;
        const valTop = chainY + 30;
        const valBot = topRect.y + topRect.h - 18;
        const valH = Math.max(54, valBot - valTop);
        const yOfV = v => valTop + (1 - (clamp(v, -1.05, 1.05) + 1) * 0.5) * valH;

        rwHitRegions.topPlot = { x: plotX - 10, y: chainY - 18, w: plotW + 20, h: valBot - chainY + 24 };

        // 19-state chain edges
        ctx.save();
        ctx.strokeStyle = "#CBD5E1";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(xAt(0) + 18, chainY);
        ctx.lineTo(xAt(RW_STATES + 1) - 18, chainY);
        ctx.stroke();

        // Fading walker trail
        for (let i = 0; i < rwVisual.trail.length; i++) {
          const tr = rwVisual.trail[i];
          const tx = xAt(tr.s);
          ctx.fillStyle = "rgba(30, 64, 175, " + (tr.life * 0.24).toFixed(3) + ")";
          ctx.beginPath();
          ctx.arc(tx, chainY, Math.max(4, Math.min(13, stepX * 0.34)), 0, Math.PI * 2);
          ctx.fill();
        }

        // Terminal arrows
        const leftEdgeX = xAt(0) + 21;
        ctx.fillStyle = "#B91C1C";
        ctx.beginPath();
        ctx.moveTo(leftEdgeX - 4, chainY);
        ctx.lineTo(leftEdgeX + 3, chainY - 3.5);
        ctx.lineTo(leftEdgeX + 3, chainY + 3.5);
        ctx.closePath();
        ctx.fill();

        const rightEdgeX = xAt(RW_STATES + 1) - 21;
        ctx.fillStyle = "#0F766E";
        ctx.beginPath();
        ctx.moveTo(rightEdgeX + 4, chainY);
        ctx.lineTo(rightEdgeX - 3, chainY - 3.5);
        ctx.lineTo(rightEdgeX - 3, chainY + 3.5);
        ctx.closePath();
        ctx.fill();

        // Terminal boxes TL (-1) and TR (+1)
        const termW = clamp(Math.round(stepX * 0.88), 32, 42);
        const termH = 26;
        const flL = rwVisual.termDir < 0 ? rwVisual.termFlash : 0;
        const flR = rwVisual.termDir > 0 ? rwVisual.termFlash : 0;

        ctx.fillStyle = flL > 0.05 ? "rgba(185, 28, 28, " + (0.15 + 0.8 * flL).toFixed(3) + ")" : "#FEF2F2";
        roundRectPath(ctx, xAt(0) - termW * 0.5, chainY - termH * 0.5, termW, termH, 6);
        ctx.fill();
        ctx.strokeStyle = "#B91C1C";
        ctx.lineWidth = 1.4;
        roundRectPath(ctx, xAt(0) - termW * 0.5, chainY - termH * 0.5, termW, termH, 6);
        ctx.stroke();
        drawSubText(ctx, "T", "L", xAt(0), chainY - 2, {
          size: 10.5,
          subSize: 7.5,
          weight: "700",
          color: flL > 0.45 ? "#FFFFFF" : "#991B1B"
        });
        ctx.font = "600 8.5px " + FONT_MONO;
        ctx.fillStyle = flL > 0.45 ? "#FEE2E2" : "#B91C1C";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(MINUS + "1", xAt(0), chainY + 7.5);

        ctx.fillStyle = flR > 0.05 ? "rgba(15, 118, 110, " + (0.15 + 0.8 * flR).toFixed(3) + ")" : "#F0FDFA";
        roundRectPath(ctx, xAt(RW_STATES + 1) - termW * 0.5, chainY - termH * 0.5, termW, termH, 6);
        ctx.fill();
        ctx.strokeStyle = "#0F766E";
        ctx.lineWidth = 1.4;
        roundRectPath(ctx, xAt(RW_STATES + 1) - termW * 0.5, chainY - termH * 0.5, termW, termH, 6);
        ctx.stroke();
        drawSubText(ctx, "T", "R", xAt(RW_STATES + 1), chainY - 2, {
          size: 10.5,
          subSize: 7.5,
          weight: "700",
          color: flR > 0.45 ? "#FFFFFF" : "#115E59"
        });
        ctx.font = "600 8.5px " + FONT_MONO;
        ctx.fillStyle = flR > 0.45 ? "#CCFBF1" : "#0F766E";
        ctx.fillText("+1", xAt(RW_STATES + 1), chainY + 7.5);

        // 19 non-terminal state circles
        const nodeR = clamp(stepX * 0.25, 5.5, 10.5);
        const denseLabels = stepX < 28;
        for (let i = 1; i <= RW_STATES; i++) {
          const nx = xAt(i);
          const isStart = i === RW_START;
          const isHov = i === rwHoverState;
          const rgb = valueColorRgb(rwMeanTd[i]);

          ctx.fillStyle = rgbStr(rgb);
          ctx.beginPath();
          ctx.arc(nx, chainY, isHov ? nodeR + 1.5 : nodeR, 0, Math.PI * 2);
          ctx.fill();
          ctx.strokeStyle = isStart ? "#1E40AF" : isHov ? "#0F172A" : "#64748B";
          ctx.lineWidth = isStart || isHov ? 1.8 : 1;
          ctx.stroke();

          if (isStart) {
            ctx.font = "700 9px " + FONT_SANS;
            ctx.fillStyle = "#1E40AF";
            ctx.textAlign = "center";
            ctx.textBaseline = "bottom";
            ctx.fillText("起点", nx, chainY - nodeR - 2);
          }

          if (!denseLabels || i === 1 || i === 5 || i === 10 || i === 15 || i === 19 || isHov) {
            drawSubText(ctx, "s", String(i), nx, chainY + nodeR + 8, {
              size: denseLabels ? 9.5 : 10,
              subSize: denseLabels ? 7 : 7.5,
              italic: true,
              weight: isStart || isHov ? "700" : "500",
              color: isStart ? "#1E40AF" : isHov ? "#0F172A" : "#64748B"
            });
          }
        }

        // Live moving agent dot
        const curDrawS = lerp(rwVisual.prevS, rwVisual.s, easeOutCubic(rwVisual.t));
        const ax = xAt(curDrawS);
        ctx.fillStyle = "rgba(30, 64, 175, 0.22)";
        ctx.beginPath();
        ctx.arc(ax, chainY, 8.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = "#1E40AF";
        ctx.beginPath();
        ctx.arc(ax, chainY, 5, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = "#FFFFFF";
        ctx.lineWidth = 1.6;
        ctx.stroke();

        // Floating reward pulse at terminal
        if (rwVisual.termFlash > 0.08 && rwVisual.termDir !== 0) {
          const fx = rwVisual.termDir < 0 ? xAt(0) : xAt(RW_STATES + 1);
          const fy = chainY - 17 - (1 - rwVisual.termFlash) * 10;
          ctx.font = "700 10.5px " + FONT_MONO;
          ctx.fillStyle =
            rwVisual.termDir < 0
              ? "rgba(185, 28, 28, " + rwVisual.termFlash.toFixed(3) + ")"
              : "rgba(15, 118, 110, " + rwVisual.termFlash.toFixed(3) + ")";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(rwVisual.termDir < 0 ? "R = " + MINUS + "1" : "R = +1", fx, fy);
        }
        ctx.restore();

        // Value function chart grid
        ctx.save();
        ctx.fillStyle = "#FAFBFD";
        ctx.fillRect(plotX, valTop, plotW, valH);

        const yTicks = [-1, -0.5, 0, 0.5, 1];
        ctx.font = "500 9.5px " + FONT_MONO;
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        for (let k = 0; k < yTicks.length; k++) {
          const yv = yTicks[k];
          const yy = yOfV(yv);
          ctx.strokeStyle = yv === 0 ? "#CBD5E1" : "#E2E8F0";
          ctx.lineWidth = yv === 0 ? 1.1 : 0.8;
          ctx.beginPath();
          ctx.moveTo(plotX, yy);
          ctx.lineTo(plotX + plotW, yy);
          ctx.stroke();
          ctx.fillStyle = "#64748B";
          ctx.fillText(yv === 0 ? "0.0" : fmtSigned(yv, 1, false), plotX - 7, yy);
        }

        // Subtle vertical guides at key states
        ctx.strokeStyle = "rgba(203, 213, 225, 0.55)";
        ctx.lineWidth = 0.8;
        const guideStates = [1, 5, 10, 15, 19];
        for (let k = 0; k < guideStates.length; k++) {
          const gx = xAt(guideStates[k]);
          ctx.beginPath();
          ctx.moveTo(gx, valTop);
          ctx.lineTo(gx, valBot);
          ctx.stroke();
        }

        // 5-run min-max shaded envelopes
        function drawBand(loArr, hiArr, fill) {
          ctx.fillStyle = fill;
          ctx.beginPath();
          for (let i = 1; i <= RW_STATES; i++) {
            const x = xAt(i);
            const y = yOfV(hiArr[i]);
            if (i === 1) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
          }
          for (let i = RW_STATES; i >= 1; i--) {
            ctx.lineTo(xAt(i), yOfV(loArr[i]));
          }
          ctx.closePath();
          ctx.fill();
        }
        drawBand(rwMinMc, rwMaxMc, "rgba(217, 119, 6, 0.13)");
        drawBand(rwMinTd, rwMaxTd, "rgba(15, 118, 110, 0.13)");

        // True linear line v_pi(i) = (i - 10)/10
        ctx.strokeStyle = "#475569";
        ctx.lineWidth = 1.8;
        ctx.setLineDash([6, 4]);
        ctx.beginPath();
        ctx.moveTo(xAt(0), yOfV(-1));
        ctx.lineTo(xAt(RW_STATES + 1), yOfV(1));
        ctx.stroke();
        ctx.setLineDash([]);

        // MC & TD(0) mean curves
        function drawValLine(arr, color, lw) {
          ctx.strokeStyle = color;
          ctx.lineWidth = lw;
          ctx.lineJoin = "round";
          ctx.beginPath();
          for (let i = 1; i <= RW_STATES; i++) {
            const x = xAt(i);
            const y = yOfV(arr[i]);
            if (i === 1) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
          }
          ctx.stroke();
          ctx.fillStyle = color;
          for (let i = 1; i <= RW_STATES; i++) {
            ctx.beginPath();
            ctx.arc(xAt(i), yOfV(arr[i]), i === rwHoverState ? 4.4 : 2.5, 0, Math.PI * 2);
            ctx.fill();
          }
        }
        drawValLine(rwMeanMc, "#D97706", 2.2);
        drawValLine(rwMeanTd, "#0F766E", 2.4);

        ctx.strokeStyle = "#CBD5E1";
        ctx.lineWidth = 1;
        ctx.strokeRect(plotX, valTop, plotW, valH);

        // Hover crosshair & tooltip on top value chart
        if (rwHoverState >= 1 && rwHoverState <= RW_STATES) {
          const i = rwHoverState;
          const hx = xAt(i);
          ctx.strokeStyle = "rgba(15, 23, 42, 0.35)";
          ctx.lineWidth = 1;
          ctx.setLineDash([3, 3]);
          ctx.beginPath();
          ctx.moveTo(hx, valTop);
          ctx.lineTo(hx, valBot);
          ctx.stroke();
          ctx.setLineDash([]);

          const l1 = "状态 s" + i + "  真值 " + fmtSigned(RW_TRUE[i], 3, false);
          const l2 = "TD(0) " + fmtSigned(rwMeanTd[i], 3, false) + "   MC " + fmtSigned(rwMeanMc[i], 3, false);
          ctx.font = "600 10.5px " + FONT_MONO;
          const tw = Math.max(measureW(ctx, l1), measureW(ctx, l2)) + 20;
          const th = 40;
          let tx = hx + 10;
          if (tx + tw > plotX + plotW - 4) tx = hx - tw - 10;
          const ty = valTop + 6;
          ctx.fillStyle = "rgba(15, 23, 42, 0.92)";
          roundRectPath(ctx, tx, ty, tw, th, 7);
          ctx.fill();
          ctx.textAlign = "left";
          ctx.textBaseline = "middle";
          ctx.fillStyle = "#F8FAFC";
          ctx.fillText(l1, tx + 10, ty + 13);
          ctx.fillStyle = "#5EEAD4";
          const tdPart = "TD(0) " + fmtSigned(rwMeanTd[i], 3, false);
          ctx.fillText(tdPart, tx + 10, ty + 28);
          ctx.fillStyle = "#FCD34D";
          ctx.fillText("MC " + fmtSigned(rwMeanMc[i], 3, false), tx + 10 + measureW(ctx, tdPart) + 12, ty + 28);
        }
        ctx.restore();

        /* --- BOTTOM PANEL: Live RMSE vs Episodes --- */
        drawCardPanel(ctx, botRect, 14);
        const bp = tp;
        const bHeadY = botRect.y + 20;

        ctx.save();
        ctx.font = "700 13.5px " + FONT_SANS;
        ctx.fillStyle = "#0F172A";
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        const bTitle = "均方根误差（RMSE）随回合演化";
        ctx.fillText(bTitle, botRect.x + bp, bHeadY);
        const bTitleW = measureW(ctx, bTitle);
        ctx.restore();

        let bLeftEnd = botRect.x + bp + bTitleW;
        if (botRect.w >= 720) {
          const pillB = drawPill(ctx, bLeftEnd + 8, bHeadY, RW_RUNS + " 次独立运行均值 · \u03B1 = " + alpha.toFixed(2), {
            align: "left",
            h: 19,
            padX: 7,
            font: "500 10.5px " + FONT_SANS,
            fill: "#F8FAFC",
            stroke: "#E2E8F0",
            color: "#64748B"
          });
          bLeftEnd = pillB.x + pillB.w;
        }

        if (botRect.x + botRect.w - bp - bLeftEnd >= 190) {
          let lx = botRect.x + botRect.w - bp;
          if (lx - bLeftEnd >= 290) {
            lx -= drawLegendItem(ctx, lx, bHeadY, "初始误差 0.548", "dashed", "#94A3B8") + 12;
          }
          lx -= drawLegendItem(ctx, lx, bHeadY, "MC RMSE", "line", "#D97706") + 12;
          drawLegendItem(ctx, lx, bHeadY, "TD(0) RMSE", "line", "#0F766E");
        }

        const bAxisL = 48;
        const bAxisR = 78;
        const bAxisT = 38;
        const bAxisB = 28;
        const bx = botRect.x + bp + bAxisL;
        const by = botRect.y + bAxisT;
        const bw = Math.max(160, botRect.w - bp * 2 - bAxisL - bAxisR);
        const bh = Math.max(80, botRect.h - bAxisT - bAxisB);
        rwHitRegions.botPlot = { x: bx, y: by, w: bw, h: bh };

        const xMax = Math.max(100, rwEpisodes <= 100 ? 100 : Math.ceil(rwEpisodes * 1.02));
        const yMax = Math.max(0.6, Math.ceil((rwHistMax + 0.03) * 10) / 10);
        const xOfEp = ep => bx + clamp(ep / xMax, 0, 1) * bw;
        const yOfR = r => by + (1 - clamp(r / yMax, 0, 1)) * bh;

        ctx.save();
        ctx.fillStyle = "#FAFBFD";
        ctx.fillRect(bx, by, bw, bh);

        // Y-axis ticks & grid
        const yStep = yMax <= 0.65 ? 0.15 : niceAxisStep(yMax, 4);
        ctx.font = "500 10px " + FONT_MONO;
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        for (let yv = 0; yv <= yMax + 1e-6; yv += yStep) {
          const yy = yOfR(yv);
          ctx.strokeStyle = yv === 0 ? "#CBD5E1" : "#E2E8F0";
          ctx.lineWidth = 0.8;
          ctx.beginPath();
          ctx.moveTo(bx, yy);
          ctx.lineTo(bx + bw, yy);
          ctx.stroke();
          ctx.fillStyle = "#64748B";
          ctx.fillText(yv.toFixed(2), bx - 7, yy);
        }

        // Initial RMSE reference line
        const yInit = yOfR(RW_INIT_RMSE);
        ctx.strokeStyle = "#94A3B8";
        ctx.lineWidth = 1;
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.moveTo(bx, yInit);
        ctx.lineTo(bx + bw, yInit);
        ctx.stroke();
        ctx.setLineDash([]);

        // X-axis ticks & grid
        const xStep = niceAxisStep(xMax, clamp(Math.floor(bw / 110), 4, 8));
        ctx.textAlign = "center";
        ctx.textBaseline = "top";
        for (let xv = 0; xv <= xMax + 1e-6; xv += xStep) {
          const xx = xOfEp(xv);
          ctx.strokeStyle = "#E2E8F0";
          ctx.lineWidth = 0.8;
          ctx.beginPath();
          ctx.moveTo(xx, by);
          ctx.lineTo(xx, by + bh);
          ctx.stroke();
          ctx.fillStyle = "#64748B";
          ctx.fillText(fmtInt(xv), xx, by + bh + 6);
        }

        // Axis labels (place episode label in right gutter so it never collides with the rightmost tick)
        ctx.font = "600 10px " + FONT_SANS;
        ctx.fillStyle = "#64748B";
        ctx.textAlign = "left";
        ctx.textBaseline = "top";
        ctx.fillText("回合数", bx + bw + 14, by + bh + 6);

        ctx.save();
        ctx.translate(botRect.x + bp + 11, by + bh * 0.5);
        ctx.rotate(-Math.PI * 0.5);
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText("RMSE", 0, 0);
        ctx.restore();

        // Draw RMSE min-max bands
        if (rwHist.length >= 2) {
          function drawHistBand(minKey, maxKey, fill) {
            ctx.fillStyle = fill;
            ctx.beginPath();
            for (let i = 0; i < rwHist.length; i++) {
              const p = rwHist[i];
              const px = xOfEp(p.ep);
              const py = yOfR(p[maxKey]);
              if (i === 0) ctx.moveTo(px, py);
              else ctx.lineTo(px, py);
            }
            for (let i = rwHist.length - 1; i >= 0; i--) {
              const p = rwHist[i];
              ctx.lineTo(xOfEp(p.ep), yOfR(p[minKey]));
            }
            ctx.closePath();
            ctx.fill();
          }
          drawHistBand("mcMin", "mcMax", "rgba(217, 119, 6, 0.11)");
          drawHistBand("tdMin", "tdMax", "rgba(15, 118, 110, 0.11)");

          function drawHistLine(key, color, lw) {
            ctx.strokeStyle = color;
            ctx.lineWidth = lw;
            ctx.lineJoin = "round";
            ctx.beginPath();
            for (let i = 0; i < rwHist.length; i++) {
              const p = rwHist[i];
              const px = xOfEp(p.ep);
              const py = yOfR(p[key]);
              if (i === 0) ctx.moveTo(px, py);
              else ctx.lineTo(px, py);
            }
            ctx.stroke();
          }
          drawHistLine("mc", "#D97706", 2.2);
          drawHistLine("td", "#0F766E", 2.5);
        }

        // End dots and non-overlapping right-side value badges
        const lastPt = rwHist[rwHist.length - 1];
        if (lastPt) {
          const lx = xOfEp(lastPt.ep);
          const yTd = yOfR(lastPt.td);
          const yMc = yOfR(lastPt.mc);

          ctx.fillStyle = "#D97706";
          ctx.beginPath();
          ctx.arc(lx, yMc, 3.8, 0, Math.PI * 2);
          ctx.fill();
          ctx.strokeStyle = "#FFFFFF";
          ctx.lineWidth = 1.4;
          ctx.stroke();

          ctx.fillStyle = "#0F766E";
          ctx.beginPath();
          ctx.arc(lx, yTd, 4, 0, Math.PI * 2);
          ctx.fill();
          ctx.strokeStyle = "#FFFFFF";
          ctx.lineWidth = 1.4;
          ctx.stroke();

          let lblTdY = yTd;
          let lblMcY = yMc;
          const minSep = 20;
          if (Math.abs(lblTdY - lblMcY) < minSep) {
            const mid = (lblTdY + lblMcY) * 0.5;
            if (lastPt.td <= lastPt.mc) {
              lblTdY = mid + minSep * 0.5;
              lblMcY = mid - minSep * 0.5;
            } else {
              lblTdY = mid - minSep * 0.5;
              lblMcY = mid + minSep * 0.5;
            }
          }
          lblTdY = clamp(lblTdY, by + 11, by + bh - 11);
          lblMcY = clamp(lblMcY, by + 11, by + bh - 11);

          const tagX = bx + bw + 6;
          drawPill(ctx, tagX, lblTdY, "TD " + lastPt.td.toFixed(3), {
            align: "left",
            h: 18,
            padX: 6,
            font: "700 10px " + FONT_MONO,
            fill: "#F0FDFA",
            stroke: "#5EEAD4",
            color: "#0F766E"
          });
          drawPill(ctx, tagX, lblMcY, "MC " + lastPt.mc.toFixed(3), {
            align: "left",
            h: 18,
            padX: 6,
            font: "700 10px " + FONT_MONO,
            fill: "#FFFBEB",
            stroke: "#FCD34D",
            color: "#B45309"
          });
        }

        ctx.strokeStyle = "#CBD5E1";
        ctx.lineWidth = 1;
        ctx.strokeRect(bx, by, bw, bh);

        // Hover crosshair on RMSE plot
        if (rwHoverHist >= 0 && rwHoverHist < rwHist.length) {
          const pt = rwHist[rwHoverHist];
          const hx = xOfEp(pt.ep);
          ctx.strokeStyle = "rgba(15, 23, 42, 0.35)";
          ctx.lineWidth = 1;
          ctx.setLineDash([3, 3]);
          ctx.beginPath();
          ctx.moveTo(hx, by);
          ctx.lineTo(hx, by + bh);
          ctx.stroke();
          ctx.setLineDash([]);

          ctx.fillStyle = "#0F766E";
          ctx.beginPath();
          ctx.arc(hx, yOfR(pt.td), 4.5, 0, Math.PI * 2);
          ctx.fill();
          ctx.fillStyle = "#D97706";
          ctx.beginPath();
          ctx.arc(hx, yOfR(pt.mc), 4.5, 0, Math.PI * 2);
          ctx.fill();

          const diff = pt.mc - pt.td;
          const s1 = "回合 " + fmtInt(pt.ep) + "   MC " + MINUS + " TD = " + fmtSigned(diff, 3, false);
          const s2 = "TD(0) " + pt.td.toFixed(3) + "   MC " + pt.mc.toFixed(3);
          ctx.font = "600 10.5px " + FONT_MONO;
          const tw = Math.max(measureW(ctx, s1), measureW(ctx, s2)) + 20;
          const th = 40;
          let tx = hx + 10;
          if (tx + tw > bx + bw - 4) tx = hx - tw - 10;
          const ty = by + 6;
          ctx.fillStyle = "rgba(15, 23, 42, 0.92)";
          roundRectPath(ctx, tx, ty, tw, th, 7);
          ctx.fill();
          ctx.textAlign = "left";
          ctx.textBaseline = "middle";
          ctx.fillStyle = "#F8FAFC";
          ctx.fillText(s1, tx + 10, ty + 13);
          ctx.fillStyle = "#5EEAD4";
          const tdTxt = "TD(0) " + pt.td.toFixed(3);
          ctx.fillText(tdTxt, tx + 10, ty + 28);
          ctx.fillStyle = "#FCD34D";
          ctx.fillText("MC " + pt.mc.toFixed(3), tx + 10 + measureW(ctx, tdTxt) + 12, ty + 28);
        }
        ctx.restore();
      }

      /* --------------------------------------------------------------------
         Update Loop
         -------------------------------------------------------------------- */
      function update(rawDt) {
        const dt = clamp(Number(rawDt) || 0, 0, 0.05);
        elapsed += dt;
        metricsTimer += dt;

        if (mode === "bj") {
          // Gentle continuous MC trickle
          bjTrickleAccum += dt * BJ_TRICKLE_RATE;
          if (bjTrickleAccum >= 1) {
            const batch = Math.floor(bjTrickleAccum);
            bjTrickleAccum -= batch;
            runBlackjackEpisodes(batch, true);
          }

          // Decay heatmap flash highlights
          const decay = dt * 2.2;
          for (let i = 0; i < 200; i++) {
            if (bjFlash[i] > 0) {
              bjFlash[i] = bjFlash[i] > decay ? bjFlash[i] - decay : 0;
            }
          }

          // Animate playing card entry & hole card flip
          for (let i = 0; i < bjHand.player.length; i++) {
            if (bjHand.player[i].anim < 1) {
              bjHand.player[i].anim = Math.min(1, bjHand.player[i].anim + dt * 4.8);
            }
          }
          for (let i = 0; i < bjHand.dealer.length; i++) {
            if (bjHand.dealer[i].anim < 1) {
              bjHand.dealer[i].anim = Math.min(1, bjHand.dealer[i].anim + dt * 4.8);
            }
          }
          if (bjHand.holeRevealed && bjHand.holeFlip < 1) {
            bjHand.holeFlip = Math.min(1, bjHand.holeFlip + dt * 4.2);
          }
          if (bjHand.phase === "done" && bjHand.bannerT < 1) {
            bjHand.bannerT = Math.min(1, bjHand.bannerT + dt * 5.0);
          }
        } else {
          // Gentle continuous Random Walk episodes (~4 episodes/sec)
          rwEpAccum += dt * RW_EP_RATE;
          if (rwEpAccum >= 1) {
            const batch = Math.floor(rwEpAccum);
            rwEpAccum -= batch;
            runRandomWalkEpisodes(batch);
          }

          // Animate live walker dot along the 19-state chain
          if (rwVisual.termFlash > 0) {
            rwVisual.termFlash = Math.max(0, rwVisual.termFlash - dt * 2.1);
          }
          for (let i = rwVisual.trail.length - 1; i >= 0; i--) {
            rwVisual.trail[i].life -= dt * 1.9;
            if (rwVisual.trail[i].life <= 0) rwVisual.trail.splice(i, 1);
          }
          if (rwVisual.t < 1) {
            rwVisual.t = Math.min(1, rwVisual.t + dt * 11.5);
          }
          if (rwVisual.pauseTimer > 0) {
            rwVisual.pauseTimer -= dt;
            if (rwVisual.pauseTimer <= 0) {
              rwVisual.s = RW_START;
              rwVisual.prevS = RW_START;
              rwVisual.t = 1;
              rwVisual.trail = [{ s: RW_START, life: 1 }];
            }
          } else {
            rwVisual.stepTimer += dt;
            if (rwVisual.stepTimer >= 0.095) {
              rwVisual.stepTimer = 0;
              rwVisual.prevS = rwVisual.s;
              const ns = rwWalkRng() < 0.5 ? rwVisual.s - 1 : rwVisual.s + 1;
              rwVisual.s = ns;
              rwVisual.t = 0;
              if (ns >= 1 && ns <= RW_STATES) {
                rwVisual.trail.push({ s: ns, life: 1 });
                if (rwVisual.trail.length > 10) rwVisual.trail.shift();
              } else {
                rwVisual.termDir = ns === RW_STATES + 1 ? 1 : -1;
                rwVisual.termFlash = 1;
                rwVisual.pauseTimer = 0.28;
              }
            }
          }
        }

        if (metricsTimer >= 0.16) {
          metricsTimer = 0;
          pushMetrics();
        }
      }

      /* --------------------------------------------------------------------
         Pointer & Keyboard Interaction
         -------------------------------------------------------------------- */
      function hitTestBjButton(x, y) {
        const canAct = bjHand.phase === "playing";
        if (canAct && pointInRect(x, y, bjHitTargets.hit)) return "hit";
        if (canAct && pointInRect(x, y, bjHitTargets.stand)) return "stand";
        if (!canAct && pointInRect(x, y, bjHitTargets.deal)) return "deal";
        if (pointInRect(x, y, bjHitTargets.switchAce)) return "switchAce";
        if (pointInRect(x, y, bjHitTargets.sliceToggle)) return "sliceToggle";
        return null;
      }

      function updateBjHover(x, y) {
        bjHoverBtn = hitTestBjButton(x, y);
        const hm = bjHitTargets.heatmap;
        if (pointInRect(x, y, hm)) {
          const col = clamp(Math.floor(((x - hm.x) / hm.w) * 10), 0, 9);
          const row = clamp(Math.floor(((y - hm.y) / hm.h) * 10), 0, 9);
          const sum = 21 - row;
          const dealer = col + 1;
          bjHoverCell = { sum: sum, dealer: dealer, idx: bjIndex(aceSlice === "yes", sum, dealer) };
        } else {
          bjHoverCell = null;
        }
        setCursor(bjHoverBtn ? "pointer" : "");
      }

      function toggleAceSlice(nextVal) {
        const target = nextVal || (aceSlice === "yes" ? "no" : "yes");
        aceSlice = target;
        if (store && typeof store.set === "function") {
          store.set("ace", target, true);
        }
        bjHoverCell = null;
        pushMetrics();
      }

      function updateRwHover(x, y) {
        rwHoverState = -1;
        rwHoverHist = -1;
        if (pointInRect(x, y, rwHitRegions.topPlot)) {
          let best = -1;
          let bestD = Infinity;
          for (let i = 1; i <= RW_STATES; i++) {
            const d = Math.abs(x - rwHitRegions.stateXs[i]);
            if (d < bestD) {
              bestD = d;
              best = i;
            }
          }
          if (best !== -1 && bestD <= Math.max(22, (rwHitRegions.stateXs[2] - rwHitRegions.stateXs[1]) * 0.7)) {
            rwHoverState = best;
          }
        }
        const bp = rwHitRegions.botPlot;
        if (pointInRect(x, y, bp) && rwHist.length > 0) {
          const xMax = Math.max(100, rwEpisodes <= 100 ? 100 : Math.ceil(rwEpisodes * 1.02));
          const targetEp = clamp((x - bp.x) / bp.w, 0, 1) * xMax;
          let lo = 0;
          let hi = rwHist.length - 1;
          while (lo < hi) {
            const mid = (lo + hi) >> 1;
            if (rwHist[mid].ep < targetEp) lo = mid + 1;
            else hi = mid;
          }
          let best = lo;
          if (lo > 0 && Math.abs(rwHist[lo - 1].ep - targetEp) < Math.abs(rwHist[lo].ep - targetEp)) {
            best = lo - 1;
          }
          rwHoverHist = best;
        }
        setCursor("");
      }

      function onPointer(type, x, y) {
        if (mode === "bj") {
          if (type === "move") {
            updateBjHover(x, y);
          } else if (type === "down") {
            if (typeof document !== "undefined" && document.activeElement) {
              const tag = String(document.activeElement.tagName || "").toUpperCase();
              if (tag === "BUTTON" && typeof document.activeElement.blur === "function") {
                document.activeElement.blur();
              }
            }
            updateBjHover(x, y);
            bjPressedBtn = bjHoverBtn;
          } else if (type === "up") {
            updateBjHover(x, y);
            const fired = bjPressedBtn && bjPressedBtn === bjHoverBtn ? bjPressedBtn : null;
            bjPressedBtn = null;
            if (fired === "hit") humanHit();
            else if (fired === "stand") humanStand();
            else if (fired === "deal") dealHumanHand(false);
            else if (fired === "switchAce") {
              toggleAceSlice(evalCards(bjHand.player).usable ? "yes" : "no");
            } else if (fired === "sliceToggle") {
              toggleAceSlice();
            }
          } else if (type === "leave") {
            bjPressedBtn = null;
            bjHoverBtn = null;
            bjHoverCell = null;
            setCursor("");
          }
        } else {
          if (type === "move" || type === "down") {
            updateRwHover(x, y);
          } else if (type === "leave") {
            rwHoverState = -1;
            rwHoverHist = -1;
            setCursor("");
          }
        }
      }

      function onKey(type, key, ev) {
        if (type !== "down" || mode !== "bj") return;
        if (ev && (ev.ctrlKey || ev.metaKey || ev.altKey || ev.repeat)) return;
        const k = String(key || "");
        const lower = k.toLowerCase();
        if (lower === "h") {
          if (bjHand.phase === "playing") {
            if (ev && typeof ev.preventDefault === "function") ev.preventDefault();
            humanHit();
          }
        } else if (lower === "s") {
          if (bjHand.phase === "playing") {
            if (ev && typeof ev.preventDefault === "function") ev.preventDefault();
            humanStand();
          }
        } else if (k === "Enter") {
          const targetTag = ev && ev.target ? String(ev.target.tagName || "").toUpperCase() : "";
          if (targetTag === "BUTTON" || targetTag === "A") return;
          if (bjHand.phase === "done") {
            if (ev && typeof ev.preventDefault === "function") ev.preventDefault();
            dealHumanHand(false);
          }
        }
      }

      function onParam(key, val) {
        if (key === "mode") {
          const next = val === "rw" ? "rw" : "bj";
          if (next === mode) return;
          mode = next;
          bjHoverCell = null;
          bjHoverBtn = null;
          bjPressedBtn = null;
          rwHoverState = -1;
          rwHoverHist = -1;
          setCursor("");
          syncFormulaAndHint();
          pushMetrics();
        } else if (key === "ace") {
          aceSlice = val === "yes" ? "yes" : "no";
          bjHoverCell = null;
          pushMetrics();
        } else if (key === "alpha") {
          const num = Number(val);
          if (Number.isFinite(num)) {
            alpha = clamp(num, 0.01, 0.25);
          }
        }
      }

      function onAction(id) {
        if (mode === "bj") {
          if (id === "run1k") {
            runBlackjackEpisodes(BJ_BURST_SMALL, false);
            pushMetrics();
          } else if (id === "run20k") {
            runBlackjackEpisodes(BJ_BURST_LARGE, false);
            pushMetrics();
          } else if (id === "reset") {
            resetBlackjack();
          }
        } else {
          if (id === "run1k") {
            runRandomWalkEpisodes(RW_BURST_SMALL);
            pushMetrics();
          } else if (id === "run20k") {
            runRandomWalkEpisodes(RW_BURST_LARGE);
            pushMetrics();
          } else if (id === "reset") {
            resetRandomWalk();
          }
        }
      }

      function render(ctx, w, h) {
        if (!ctx) return;
        const cw = Math.max(1, w || viewW);
        const ch = Math.max(1, h || viewH);
        ctx.save();
        ctx.fillStyle = "#F8FAFC";
        ctx.fillRect(0, 0, cw, ch);
        if (mode === "bj") {
          renderBlackjack(ctx, cw, ch);
        } else {
          renderRandomWalk(ctx, cw, ch);
        }
        ctx.restore();
      }

      function resize(w, h) {
        viewW = Math.max(1, w || 1);
        viewH = Math.max(1, h || 1);
      }

      function destroy() {
        setCursor("");
      }

      function getSnapshot() {
        const rowMeansNo = {};
        const rowMeansYes = {};
        for (let s = 12; s <= 21; s++) {
          rowMeansNo[s] = getBjRowMean(false, s).val;
          rowMeansYes[s] = getBjRowMean(true, s).val;
        }
        return {
          mode: mode,
          ace: aceSlice,
          alpha: alpha,
          bj: {
            episodes: bjEpisodes,
            meanReturn: bjEpisodes > 0 ? bjReturnSum / bjEpisodes : 0,
            V: Array.from(bjV),
            N: Array.from(bjN),
            rowMeansNo: rowMeansNo,
            rowMeansYes: rowMeansYes,
            tally: Object.assign({}, bjTally),
            hand: {
              phase: bjHand.phase,
              outcome: bjHand.outcome,
              playerSum: evalCards(bjHand.player).sum,
              playerUsable: evalCards(bjHand.player).usable,
              dealerUp: bjHand.dealer.length > 0 ? cardValue(bjHand.dealer[0].rank) : 0,
              dealerCount: bjHand.dealer.length,
              playerCount: bjHand.player.length
            }
          },
          rw: {
            episodes: rwEpisodes,
            runs: RW_RUNS,
            rmseTd: rwCurRmseTd,
            rmseMc: rwCurRmseMc,
            meanTd: Array.from(rwMeanTd.slice(1, RW_STATES + 1)),
            meanMc: Array.from(rwMeanMc.slice(1, RW_STATES + 1)),
            histLen: rwHist.length,
            histStride: rwHistStride
          }
        };
      }

      // Initialize both microworlds with real pre-warmed samples
      runBlackjackEpisodes(BJ_PREWARM, false);
      dealHumanHand(true);
      resetRandomWalk();
      runRandomWalkEpisodes(RW_PREWARM);

      syncFormulaAndHint();
      pushMetrics();

      return {
        resize: resize,
        update: update,
        render: render,
        onParam: onParam,
        onAction: onAction,
        onPointer: onPointer,
        onKey: onKey,
        destroy: destroy,
        getSnapshot: getSnapshot
      };
    }
  };

  if (global.RLLab && typeof global.RLLab.register === "function") {
    global.RLLab.register(LAB_SPEC);
  } else {
    global.__RLLabPending = global.__RLLabPending || [];
    global.__RLLabPending.push(LAB_SPEC);
  }
})(typeof window !== "undefined" ? window : globalThis);
