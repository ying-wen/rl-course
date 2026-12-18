/* ==========================================================================
   RL Interactive Lesson Engine v2.1 (Offline KaTeX + Guided Micro-Steps)
   1600x900 Vector SVG Stage · Step-by-Step Walkthrough · Live Manipulables
   Matches Slides v2.1 Academic Blue design language 1:1
   ========================================================================== */
(function (global) {
  "use strict";

  const NS = "http://www.w3.org/2000/svg";
  const XHTML_NS = "http://www.w3.org/1999/xhtml";
  const STORAGE_KEY = "rl_morph_lessons_progress_v1";

  function escHtml(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }

  const TEX_CACHE = new Map();
  function renderTeX(tex, displayMode) {
    const src = String(tex == null ? "" : tex);
    const key = (displayMode ? "D:" : "I:") + src;
    const cached = TEX_CACHE.get(key);
    if (cached !== undefined) return cached;
    if (global.katex && typeof global.katex.renderToString === "function") {
      try {
        const html = global.katex.renderToString(src, { throwOnError: false, displayMode: !!displayMode, strict: false });
        if (TEX_CACHE.size > 4000) TEX_CACHE.clear();
        TEX_CACHE.set(key, html);
        return html;
      } catch (e) {}
    }
    return escHtml(src);
  }

  function renderInlineTeX(str) {
    const s = String(str == null ? "" : str);
    if (s.indexOf("$") === -1) return escHtml(s);
    // Support $$...$$ and $...$ cleanly
    const parts = s.split(/(\$\$[\s\S]+?\$\$|\$[^$\n]+?\$)/g);
    return parts.map(part => {
      if (part.startsWith("$$") && part.endsWith("$$") && part.length > 4) {
        return renderTeX(part.slice(2, -2), true);
      }
      if (part.startsWith("$") && part.endsWith("$") && part.length > 2) {
        return renderTeX(part.slice(1, -1), false);
      }
      return escHtml(part);
    }).join("");
  }

  function stripTeXForSpeech(str) {
    return String(str == null ? "" : str).replace(/\$\$?([^$]+)\$\$?/g, "$1").replace(/\\[a-zA-Z]+/g, " ");
  }

  const PALETTE = {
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
    mathWhisper: "#F0F9FF",
    rule: "#E5E7EB",
    white: "#FFFFFF",
    purple: "#6D28D9",
    purplePale: "#F5F3FF",
  };

  function el(tag, attrs, text) {
    const node = document.createElementNS(NS, tag);
    if (attrs) {
      for (const k of Object.keys(attrs)) {
        if (attrs[k] !== undefined && attrs[k] !== null) {
          node.setAttribute(k, String(attrs[k]));
        }
      }
    }
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }
  function lerp(a, b, t) { return a + (b - a) * clamp(t, 0, 1); }
  function easeOut(t) { const x = clamp(t, 0, 1); return 1 - Math.pow(1 - x, 3); }
  function easeInOut(t) {
    const x = clamp(t, 0, 1);
    return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2;
  }

  /* ---------- Reusable Slides v2.1 SVG Primitives ---------- */
  const SVG = {
    P: PALETTE,
    el,
    clamp,
    lerp,
    easeOut,
    easeInOut,
    renderTeX,
    renderInlineTeX,

    defs(svg) {
      const d = el("defs");
      const addMarker = (id, color) => {
        const m = el("marker", {
          id, viewBox: "0 0 10 10", refX: 8.5, refY: 5,
          markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse"
        });
        m.appendChild(el("path", { d: "M 0 1.2 L 9 5 L 0 8.8 z", fill: color }));
        d.appendChild(m);
      };
      addMarker("arr-brand", PALETTE.brand);
      addMarker("arr-teal", PALETTE.teal);
      addMarker("arr-gold", PALETTE.gold);
      addMarker("arr-red", PALETTE.red);
      addMarker("arr-green", PALETTE.green);
      addMarker("arr-muted", PALETTE.muted);
      addMarker("arr-ink", PALETTE.ink);
      addMarker("arr-purple", PALETTE.purple);

      // v2.0 subtle academic drop shadow & radial glows
      const flt = el("filter", { id: "rlm-shadow", x: "-15%", y: "-15%", width: "130%", height: "130%" });
      flt.appendChild(el("feDropShadow", { dx: 0, dy: 2, stdDeviation: 3, "flood-color": "#0F172A", "flood-opacity": 0.12 }));
      d.appendChild(flt);

      const addGlow = (id, color) => {
        const rg = el("radialGradient", { id, cx: "50%", cy: "50%", r: "50%" });
        rg.appendChild(el("stop", { offset: "0%", "stop-color": color, "stop-opacity": 0.35 }));
        rg.appendChild(el("stop", { offset: "100%", "stop-color": color, "stop-opacity": 0 }));
        d.appendChild(rg);
      };
      addGlow("glow-brand", PALETTE.brandLight);
      addGlow("glow-teal", PALETTE.tealLight);
      addGlow("glow-gold", PALETTE.goldLight);
      addGlow("glow-red", PALETTE.redLight);
      addGlow("glow-green", PALETTE.greenLight);

      svg.appendChild(d);
    },

    /* Slides v2.1 Academic Blue Frame Header + Footer (1600x900) */
    chrome(svg, { chapterNum, chapterTitle, beatIdx, beatCount, beatTag, beatTitle, coreLine, footer }) {
      svg.appendChild(el("rect", { x: 0, y: 0, width: 1600, height: 900, fill: PALETTE.white }));
      // Top navigation breadcrumb (grey, muted, matches R79 gray-nav design!)
      svg.appendChild(el("text", {
        x: 42, y: 34, fill: PALETTE.muted, "font-size": 17, "font-weight": 600
      }, `强化学习交互动画  /  第 ${chapterNum} 章  ${chapterTitle}`));
      svg.appendChild(el("text", {
        x: 1558, y: 34, fill: PALETTE.muted, "font-size": 17, "font-weight": 600, "text-anchor": "end"
      }, `节拍 ${beatIdx + 1} / ${beatCount}`));

      // Beat type pill badge
      const tagColor = beatTag === "算法" ? PALETTE.teal : beatTag === "证明" ? PALETTE.gold : beatTag === "自测" ? PALETTE.purple : PALETTE.brand;
      svg.appendChild(el("rect", { x: 42, y: 50, width: 68, height: 30, rx: 6, fill: tagColor }));
      svg.appendChild(el("text", {
        x: 76, y: 71, fill: PALETTE.white, "font-size": 16, "font-weight": 700, "text-anchor": "middle"
      }, beatTag || "概念"));

      // Slide Title (supports inline $...$ KaTeX)
      if (String(beatTitle || "").indexOf("$") >= 0) {
        SVG.richText(svg, {
          x: 124, y: 42, w: 1420, h: 44, text: beatTitle,
          fontSize: 29, weight: 800, color: PALETTE.navy, align: "left", lineHeight: 1.2
        });
      } else {
        svg.appendChild(el("text", {
          x: 124, y: 74, fill: PALETTE.navy, "font-size": 30, "font-weight": 800
        }, beatTitle));
      }

      // Academic Blue hairline rule
      svg.appendChild(el("line", {
        x1: 42, y1: 92, x2: 1558, y2: 92, stroke: PALETTE.brand, "stroke-width": 2.2
      }));

      // \RLcore{} left-stripe callout bar (supports inline $...$ KaTeX)
      svg.appendChild(el("rect", { x: 42, y: 104, width: 6, height: 32, rx: 2, fill: PALETTE.brand }));
      if (String(coreLine || "").indexOf("$") >= 0) {
        SVG.richText(svg, {
          x: 60, y: 103, w: 1490, h: 38, text: coreLine,
          fontSize: 20, weight: 700, color: PALETTE.ink, align: "left", lineHeight: 1.25
        });
      } else {
        svg.appendChild(el("text", {
          x: 60, y: 127, fill: PALETTE.ink, "font-size": 21, "font-weight": 700
        }, coreLine || ""));
      }

      // Footer \src{}
      svg.appendChild(el("line", {
        x1: 42, y1: 850, x2: 1558, y2: 850, stroke: PALETTE.rule, "stroke-width": 1
      }));
      svg.appendChild(el("text", {
        x: 42, y: 877, fill: PALETTE.subtle, "font-size": 15.5, "font-style": "italic"
      }, footer || `第 ${chapterNum} 章交互动画 · 与 Slides v2.1 Academic Blue 风格及统一记号严格对齐`));
    },

    /* Academic Card Box (matches \RLcard / \RLthmBox / \RLeqBox) */
    card(parent, { x, y, w, h, title, badge, accent = PALETTE.brand, fill = PALETTE.white, headerFill }) {
      const g = el("g");
      g.appendChild(el("rect", {
        x, y, width: w, height: h, rx: 10, fill, stroke: "#CBD5E1", "stroke-width": 1.4
      }));
      // Left accent stripe or top bar
      g.appendChild(el("rect", { x, y, width: w, height: 8, rx: 4, fill: accent }));
      if (headerFill) {
        g.appendChild(el("rect", { x: x + 1, y: y + 8, width: w - 2, height: 38, fill: headerFill }));
      }
      let tx = x + 18;
      if (badge) {
        const bw = Math.max(48, badge.length * 16 + 18);
        g.appendChild(el("rect", { x: tx, y: y + 15, width: bw, height: 24, rx: 5, fill: accent }));
        g.appendChild(el("text", {
          x: tx + bw / 2, y: y + 32, fill: "#fff", "font-size": 14, "font-weight": 700, "text-anchor": "middle"
        }, badge));
        tx += bw + 10;
      }
      if (title) {
        g.appendChild(el("text", {
          x: tx, y: y + 34, fill: PALETTE.navy, "font-size": 19, "font-weight": 700
        }, title));
      }
      g.appendChild(el("line", {
        x1: x + 14, y1: y + 48, x2: x + w - 14, y2: y + 48, stroke: PALETTE.rule, "stroke-width": 1
      }));
      parent.appendChild(g);
      return g;
    },

    /* Formula Whisper Box (\RLeqBox inner) */
    eqBox(parent, { x, y, w, h, lines, accent = PALETTE.brand, bg = PALETTE.mathWhisper, fontSize = 19 }) {
      const g = el("g");
      g.appendChild(el("rect", {
        x, y, width: w, height: h, rx: 8, fill: bg, stroke: accent, "stroke-opacity": 0.35, "stroke-width": 1.3
      }));
      const arr = Array.isArray(lines) ? lines : [lines];
      const step = h / (arr.length + 0.6);
      arr.forEach((ln, i) => {
        g.appendChild(el("text", {
          x: x + w / 2, y: y + step * (i + 0.85),
          fill: PALETTE.navy, "font-size": fontSize, "font-weight": 700,
          "font-family": "ui-monospace, Menlo, Consolas, 'PingFang SC', serif",
          "text-anchor": "middle"
        }, ln));
      });
      parent.appendChild(g);
      return g;
    },

    /* Multi-line wrapped text block */
    textLines(parent, { x, y, lines, size = 17, lineHeight = 27, fill = PALETTE.ink, weight = 500, anchor = "start" }) {
      const g = el("g");
      lines.forEach((ln, i) => {
        const isObj = typeof ln === "object" && ln !== null;
        g.appendChild(el("text", {
          x, y: y + i * lineHeight,
          fill: isObj ? (ln.fill || fill) : fill,
          "font-size": isObj ? (ln.size || size) : size,
          "font-weight": isObj ? (ln.weight || weight) : weight,
          "text-anchor": anchor
        }, isObj ? ln.text : ln));
      });
      parent.appendChild(g);
      return g;
    },

    /* Arrow between two points (with optional progress 0..1 for draw-on animation!) */
    arrow(parent, { x1, y1, x2, y2, color = PALETTE.brand, width = 2.6, marker = "arr-brand", dashed = false, progress = 1, label, labelDx = 0, labelDy = -10 }) {
      const p = clamp(progress, 0, 1);
      if (p <= 0.01) return null;
      const cx = lerp(x1, x2, p), cy = lerp(y1, y2, p);
      const g = el("g");
      g.appendChild(el("line", {
        x1, y1, x2: cx, y2: cy,
        stroke: color, "stroke-width": width,
        "stroke-dasharray": dashed ? "7 5" : undefined,
        "marker-end": p > 0.25 ? `url(#${marker})` : undefined
      }));
      if (label && p > 0.65) {
        const mx = (x1 + x2) / 2 + labelDx, my = (y1 + y2) / 2 + labelDy;
        g.appendChild(el("text", {
          x: mx, y: my, fill: color, "font-size": 15.5, "font-weight": 700, "text-anchor": "middle",
          opacity: clamp((p - 0.65) / 0.35, 0, 1)
        }, label));
      }
      parent.appendChild(g);
      return g;
    },

    /* Curved Quadratic Bezier Arrow */
    curveArrow(parent, { x1, y1, qx, qy, x2, y2, color = PALETTE.brand, width = 2.5, marker = "arr-brand", dashed = false, label, lx, ly }) {
      const g = el("g");
      g.appendChild(el("path", {
        d: `M ${x1} ${y1} Q ${qx} ${qy} ${x2} ${y2}`,
        fill: "none", stroke: color, "stroke-width": width,
        "stroke-dasharray": dashed ? "7 5" : undefined,
        "marker-end": `url(#${marker})`
      }));
      if (label) {
        g.appendChild(el("text", {
          x: lx !== undefined ? lx : qx, y: ly !== undefined ? ly : qy - 8,
          fill: color, "font-size": 15.5, "font-weight": 700, "text-anchor": "middle"
        }, label));
      }
      parent.appendChild(g);
      return g;
    },

    /* Node (circle or rounded rect) */
    node(parent, { x, y, r = 32, w, h, label, sub, fill = PALETTE.pale, stroke = PALETTE.brand, textFill = PALETTE.navy, strokeWidth = 2.4, opacity = 1 }) {
      const g = el("g", { opacity });
      if (w && h) {
        g.appendChild(el("rect", {
          x: x - w / 2, y: y - h / 2, width: w, height: h, rx: 10,
          fill, stroke, "stroke-width": strokeWidth
        }));
      } else {
        g.appendChild(el("circle", { cx: x, cy: y, r, fill, stroke, "stroke-width": strokeWidth }));
      }
      if (label) {
        g.appendChild(el("text", {
          x, y: sub ? y - 4 : y + 6, fill: textFill, "font-size": 18, "font-weight": 800, "text-anchor": "middle"
        }, label));
      }
      if (sub) {
        g.appendChild(el("text", {
          x, y: y + 17, fill: PALETTE.muted, "font-size": 13.5, "font-weight": 600, "text-anchor": "middle"
        }, sub));
      }
      parent.appendChild(g);
      return g;
    },

    /* Clean Coordinate Plot with multiple animated curves */
    plot(parent, { x, y, w, h, xMin = 0, xMax = 1, yMin = 0, yMax = 1, xLabel = "", yLabel = "", title = "", series = [], vlines = [], hlines = [], progress = 1, xTicks = 5, yTicks = 4 }) {
      const g = el("g");
      const padL = 62, padR = 22, padT = title ? 38 : 18, padB = 46;
      const px = x + padL, py = y + padT, pw = w - padL - padR, ph = h - padT - padB;
      const sx = v => px + ((v - xMin) / (xMax - xMin || 1)) * pw;
      const sy = v => py + ph - ((v - yMin) / (yMax - yMin || 1)) * ph;

      g.appendChild(el("rect", { x, y, width: w, height: h, rx: 10, fill: PALETTE.white, stroke: "#CBD5E1", "stroke-width": 1.3 }));
      if (title) {
        g.appendChild(el("text", { x: x + w / 2, y: y + 25, fill: PALETTE.navy, "font-size": 17.5, "font-weight": 700, "text-anchor": "middle" }, title));
      }

      // Grid lines & ticks
      for (let i = 0; i <= yTicks; i++) {
        const frac = i / yTicks;
        const yv = lerp(yMin, yMax, frac);
        const yy = sy(yv);
        g.appendChild(el("line", { x1: px, y1: yy, x2: px + pw, y2: yy, stroke: "#E2E8F0", "stroke-width": 1 }));
        g.appendChild(el("text", { x: px - 8, y: yy + 5, fill: PALETTE.subtle, "font-size": 13, "text-anchor": "end" }, Number(yv.toFixed(2))));
      }
      for (let i = 0; i <= xTicks; i++) {
        const frac = i / xTicks;
        const xv = lerp(xMin, xMax, frac);
        const xx = sx(xv);
        g.appendChild(el("line", { x1: xx, y1: py, x2: xx, y2: py + ph, stroke: "#F1F5F9", "stroke-width": 1 }));
        g.appendChild(el("text", { x: xx, y: py + ph + 18, fill: PALETTE.subtle, "font-size": 13, "text-anchor": "middle" }, Number(xv.toFixed(2))));
      }

      // Axes
      g.appendChild(el("line", { x1: px, y1: py, x2: px, y2: py + ph, stroke: PALETTE.slate, "stroke-width": 1.6 }));
      g.appendChild(el("line", { x1: px, y1: py + ph, x2: px + pw, y2: py + ph, stroke: PALETTE.slate, "stroke-width": 1.6 }));
      if (xLabel) g.appendChild(el("text", { x: px + pw / 2, y: y + h - 8, fill: PALETTE.muted, "font-size": 14, "font-weight": 600, "text-anchor": "middle" }, xLabel));
      if (yLabel) g.appendChild(el("text", { x: x + 16, y: py + ph / 2, fill: PALETTE.muted, "font-size": 14, "font-weight": 600, "text-anchor": "middle", transform: `rotate(-90 ${x + 16} ${py + ph / 2})` }, yLabel));

      // Horizontal reference lines
      hlines.forEach(hl => {
        const yy = clamp(sy(hl.y), py, py + ph);
        g.appendChild(el("line", { x1: px, y1: yy, x2: px + pw, y2: yy, stroke: hl.color || PALETTE.gold, "stroke-width": 1.6, "stroke-dasharray": "6 4" }));
        if (hl.label) g.appendChild(el("text", { x: px + pw - 6, y: yy - 6, fill: hl.color || PALETTE.gold, "font-size": 13.5, "font-weight": 700, "text-anchor": "end" }, hl.label));
      });
      // Vertical reference lines
      vlines.forEach(vl => {
        const xx = clamp(sx(vl.x), px, px + pw);
        g.appendChild(el("line", { x1: xx, y1: py, x2: xx, y2: py + ph, stroke: vl.color || PALETTE.red, "stroke-width": 1.8, "stroke-dasharray": "6 4" }));
        if (vl.label) g.appendChild(el("text", { x: xx + 6, y: py + 16, fill: vl.color || PALETTE.red, "font-size": 13.5, "font-weight": 700 }, vl.label));
      });

      // Series paths clipped by progress
      const p = clamp(progress, 0.02, 1);
      series.forEach((s, si) => {
        const pts = s.points || [];
        const maxIdx = Math.max(1, Math.floor((pts.length - 1) * p));
        const slice = pts.slice(0, maxIdx + 1);
        if (slice.length >= 2) {
          const d = slice.map((pt, idx) => `${idx === 0 ? "M" : "L"} ${sx(pt[0]).toFixed(1)} ${clamp(sy(pt[1]), py, py + ph).toFixed(1)}`).join(" ");
          g.appendChild(el("path", {
            d, fill: "none", stroke: s.color || PALETTE.brand,
            "stroke-width": s.width || 3, "stroke-dasharray": s.dashed ? "7 5" : undefined,
            "stroke-linecap": "round", "stroke-linejoin": "round"
          }));
          const last = slice[slice.length - 1];
          g.appendChild(el("circle", {
            cx: sx(last[0]), cy: clamp(sy(last[1]), py, py + ph), r: 4.5, fill: s.color || PALETTE.brand
          }));
        }
        // Legend top-right stacked
        if (s.label) {
          const ly = py + 16 + si * 21;
          g.appendChild(el("line", { x1: px + pw - 165, y1: ly - 4, x2: px + pw - 140, y2: ly - 4, stroke: s.color || PALETTE.brand, "stroke-width": 3, "stroke-dasharray": s.dashed ? "5 3" : undefined }));
          g.appendChild(el("text", { x: px + pw - 134, y: ly + 1, fill: PALETTE.ink, "font-size": 13.5, "font-weight": 600 }, s.label));
        }
      });

      parent.appendChild(g);
      return { g, sx, sy, px, py, pw, ph };
    },

    /* Horizontal or vertical bar chart */
    bars(parent, { x, y, w, h, items = [], maxVal, title = "", progress = 1 }) {
      const g = el("g");
      g.appendChild(el("rect", { x, y, width: w, height: h, rx: 10, fill: PALETTE.white, stroke: "#CBD5E1", "stroke-width": 1.3 }));
      if (title) g.appendChild(el("text", { x: x + 18, y: y + 28, fill: PALETTE.navy, "font-size": 17.5, "font-weight": 700 }, title));
      const top = y + (title ? 46 : 18);
      const availH = h - (title ? 60 : 32);
      const rowH = availH / Math.max(1, items.length);
      const mVal = maxVal || Math.max(1e-6, ...items.map(it => Math.abs(it.value)));
      const barStart = x + 148, barMaxW = w - 235;
      const p = easeOut(progress);

      items.forEach((it, idx) => {
        const cy = top + idx * rowH + rowH * 0.5;
        const bh = Math.min(28, rowH * 0.62);
        const frac = clamp(Math.abs(it.value) / mVal, 0, 1) * p;
        g.appendChild(el("text", { x: barStart - 10, y: cy + 5, fill: PALETTE.ink, "font-size": 15, "font-weight": 600, "text-anchor": "end" }, it.label));
        g.appendChild(el("rect", { x: barStart, y: cy - bh / 2, width: barMaxW, height: bh, rx: 5, fill: "#F1F5F9" }));
        g.appendChild(el("rect", { x: barStart, y: cy - bh / 2, width: Math.max(2, barMaxW * frac), height: bh, rx: 5, fill: it.color || PALETTE.brand }));
        g.appendChild(el("text", { x: barStart + barMaxW + 10, y: cy + 5, fill: it.color || PALETTE.navy, "font-size": 14.5, "font-weight": 700, "font-family": "ui-monospace, Menlo, monospace" }, it.display !== undefined ? it.display : it.value.toFixed(3)));
      });
      parent.appendChild(g);
      return g;
    },

    /* GridWorld Heatmap with optional arrows / agent token */
    grid(parent, { x, y, cellSize = 72, rows, cols, values = [], labels = [], arrows = [], walls = [], goals = [], hazards = [], agentPos, title = "" }) {
      const g = el("g");
      if (title) {
        g.appendChild(el("text", { x: x + (cols * cellSize) / 2, y: y - 12, fill: PALETTE.navy, "font-size": 17, "font-weight": 700, "text-anchor": "middle" }, title));
      }
      const wallSet = new Set(walls.map(p => `${p[0]},${p[1]}`));
      const goalSet = new Set(goals.map(p => `${p[0]},${p[1]}`));
      const hazSet = new Set(hazards.map(p => `${p[0]},${p[1]}`));
      const nums = values.flat().filter(v => typeof v === "number" && isFinite(v));
      const vMin = nums.length ? Math.min(...nums) : 0;
      const vMax = nums.length ? Math.max(...nums) : 1;

      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const cx = x + c * cellSize, cy = y + r * cellSize;
          const key = `${r},${c}`;
          let fill = PALETTE.white;
          if (wallSet.has(key)) fill = "#334155";
          else if (goalSet.has(key)) fill = PALETTE.goldPale;
          else if (hazSet.has(key)) fill = PALETTE.redPale;
          else if (values[r] && typeof values[r][c] === "number") {
            const norm = vMax > vMin ? (values[r][c] - vMin) / (vMax - vMin) : 0.5;
            const alpha = (0.08 + norm * 0.42).toFixed(2);
            fill = values[r][c] >= 0 ? `rgba(30,64,175,${alpha})` : `rgba(185,28,28,${alpha})`;
          }
          g.appendChild(el("rect", { x: cx, y: cy, width: cellSize, height: cellSize, fill, stroke: "#94A3B8", "stroke-width": 1.2 }));
          if (labels[r] && labels[r][c]) {
            g.appendChild(el("text", { x: cx + 7, y: cy + 17, fill: wallSet.has(key) ? "#CBD5E1" : PALETTE.muted, "font-size": 12.5, "font-weight": 700 }, labels[r][c]));
          }
          if (!wallSet.has(key) && values[r] && typeof values[r][c] === "number") {
            g.appendChild(el("text", { x: cx + cellSize / 2, y: cy + cellSize * 0.62, fill: PALETTE.navy, "font-size": 15, "font-weight": 700, "text-anchor": "middle", "font-family": "ui-monospace, Menlo, monospace" }, values[r][c].toFixed(2)));
          }
          if (arrows[r] && arrows[r][c]) {
            g.appendChild(el("text", { x: cx + cellSize - 14, y: cy + cellSize - 10, fill: PALETTE.brand, "font-size": 16, "font-weight": 800, "text-anchor": "middle" }, arrows[r][c]));
          }
        }
      }
      if (agentPos) {
        const ax = x + (agentPos[1] + 0.5) * cellSize, ay = y + (agentPos[0] + 0.5) * cellSize;
        g.appendChild(el("circle", { cx: ax, cy: ay, r: cellSize * 0.22, fill: PALETTE.teal, stroke: "#fff", "stroke-width": 2.5 }));
      }
      parent.appendChild(g);
      return g;
    },

    /* ---------- v2.0 Explorable Math & Physics Primitives ---------- */

    /* Compact Hint / Status Pill */
    pill(parent, { x, y, text, color = PALETTE.brand, bg = PALETTE.pale, fontSize = 13.5, anchor = "start", padX = 11, h = 26 }) {
      const approxW = Math.max(54, String(text).length * fontSize * 0.78 + padX * 2);
      const rx = anchor === "middle" ? x - approxW / 2 : anchor === "end" ? x - approxW : x;
      const g = el("g");
      g.appendChild(el("rect", {
        x: rx, y: y - h / 2, width: approxW, height: h, rx: h / 2,
        fill: bg, stroke: color, "stroke-opacity": 0.4, "stroke-width": 1.2
      }));
      g.appendChild(el("text", {
        x: rx + approxW / 2, y: y + fontSize * 0.36, fill: color,
        "font-size": fontSize, "font-weight": 700, "text-anchor": "middle"
      }, text));
      parent.appendChild(g);
      return g;
    },

    /* Tactile Draggable Handle (direct stage manipulation) */
    draggable(parent, { id, x, y, r = 13, color = PALETTE.brand, label, sub, pulse = true, onDrag, ctx }) {
      const g = el("g", { class: "rlm-drag-handle", "data-drag-id": id });
      const tNow = (ctx && ctx.time) || 0;
      const pulseR = pulse ? r + 6 + 3.5 * Math.sin(tNow * 3.2) : r + 5;
      g.appendChild(el("circle", {
        cx: x, cy: y, r: pulseR, fill: color, "fill-opacity": 0.14,
        stroke: color, "stroke-opacity": 0.35, "stroke-width": 1.4
      }));
      g.appendChild(el("circle", {
        class: "rlm-drag-core", cx: x, cy: y, r, fill: color,
        stroke: PALETTE.white, "stroke-width": 3, filter: "url(#rlm-shadow)"
      }));
      g.appendChild(el("circle", { cx: x, cy: y, r: 3.5, fill: PALETTE.white }));
      if (label) {
        if (String(label).indexOf("$") >= 0) {
          SVG.richText(g, { x: x - 90, y: y - r - 34, w: 180, h: 28, text: label, fontSize: 14.5, weight: 700, color, align: "center", lineHeight: 1.2 });
        } else {
          g.appendChild(el("text", {
            x, y: y - r - 10, fill: color, "font-size": 14.5, "font-weight": 800, "text-anchor": "middle"
          }, label));
        }
      }
      if (sub) {
        if (String(sub).indexOf("$") >= 0) {
          SVG.richText(g, { x: x - 90, y: y + r + 4, w: 180, h: 26, text: sub, fontSize: 13, weight: 600, color: PALETTE.slate, align: "center", lineHeight: 1.2 });
        } else {
          g.appendChild(el("text", {
            x, y: y + r + 18, fill: PALETTE.slate, "font-size": 12.5, "font-weight": 700,
            "font-family": "ui-monospace, Menlo, monospace", "text-anchor": "middle"
          }, sub));
        }
      }
      if (ctx && ctx.registerDrag && onDrag) {
        ctx.registerDrag(id, onDrag);
      }
      parent.appendChild(g);
      return g;
    },

    /* Direct Canvas Click Zone */
    clickable(node, handler) {
      if (!node || !handler) return node;
      node.setAttribute("class", ((node.getAttribute("class") || "") + " rlm-clickable").trim());
      if (typeof node.addEventListener === "function") {
        node.addEventListener("click", ev => {
          ev.stopPropagation();
          handler(ev);
        });
      }
      return node;
    },

    /* Hover Linking (equation-to-geometry linked brushing) */
    hoverable(node, key, ctx) {
      if (!node || !ctx || !ctx.setHover) return node;
      if (typeof node.addEventListener === "function") {
        node.addEventListener("pointerenter", () => ctx.setHover(key));
        node.addEventListener("pointerleave", () => { if (ctx.hoverKey === key) ctx.setHover(null); });
      }
      return node;
    },

    /* ---------- v2.1 Authentic KaTeX Math Inside SVG ---------- */

    /* Pure LaTeX formula block rendered via local offline KaTeX inside SVG foreignObject */
    tex(parent, { x, y, w = 240, h = 44, tex = "", fontSize = 18, color = PALETTE.navy, align = "center", displayMode = false, bg, border, rx = 8, opacity = 1 }) {
      const g = el("g", { opacity });
      if (bg || border) {
        g.appendChild(el("rect", {
          x, y, width: w, height: h, rx,
          fill: bg || "none", stroke: border || "none", "stroke-width": border ? 1.2 : 0
        }));
      }
      const fo = el("foreignObject", { x, y, width: w, height: h });
      const div = document.createElementNS ? document.createElementNS(XHTML_NS, "div") : document.createElement("div");
      div.setAttribute("class", "rlm-fo-math");
      const justify = align === "left" ? "flex-start" : align === "right" ? "flex-end" : "center";
      div.setAttribute("style",
        `width:100%;height:100%;display:flex;align-items:center;justify-content:${justify};` +
        `font-size:${fontSize}px;color:${color};overflow:visible;white-space:nowrap;padding:0 4px;`
      );
      div.innerHTML = renderTeX(tex, displayMode);
      fo.appendChild(div);
      g.appendChild(fo);
      parent.appendChild(g);
      return g;
    },

    /* Mixed Chinese prose + inline $...$ KaTeX inside SVG foreignObject */
    richText(parent, { x, y, w = 400, h = 44, text = "", fontSize = 15.5, color = PALETTE.ink, align = "left", lineHeight = 1.42, weight = 500, bg, border, rx = 8, pad = 0, opacity = 1 }) {
      const g = el("g", { opacity });
      if (bg || border) {
        g.appendChild(el("rect", {
          x, y, width: w, height: h, rx,
          fill: bg || "none", stroke: border || "none", "stroke-width": border ? 1.2 : 0
        }));
      }
      const fo = el("foreignObject", { x: x + pad, y: y + pad, width: Math.max(10, w - pad * 2), height: Math.max(10, h - pad * 2) });
      const div = document.createElementNS ? document.createElementNS(XHTML_NS, "div") : document.createElement("div");
      div.setAttribute("class", "rlm-fo-math");
      div.setAttribute("style",
        `width:100%;height:100%;font-size:${fontSize}px;font-weight:${weight};color:${color};` +
        `text-align:${align};line-height:${lineHeight};overflow:visible;`
      );
      div.innerHTML = renderInlineTeX(text);
      fo.appendChild(div);
      g.appendChild(fo);
      parent.appendChild(g);
      return g;
    },

    /* Compact KaTeX point/axis/vector label centered around (x, y) */
    mathLabel(parent, { x, y, tex = "", size = 15.5, color = PALETTE.navy, anchor = "middle", w = 160, h = 34, bg, border, rx = 6, opacity = 1 }) {
      const rx0 = anchor === "start" ? x : anchor === "end" ? x - w : x - w / 2;
      const align = anchor === "start" ? "left" : anchor === "end" ? "right" : "center";
      return SVG.tex(parent, { x: rx0, y: y - h / 2, w, h, tex, fontSize: size, color, align, bg, border, rx, opacity });
    },

    /* Color-Coded Interactive Linked Equation Strip (KaTeX + Hover Linking) */
    linkedEq(parent, { x, y, w, h = 58, tokens = [], ctx, fontSize = 18.5, bg = PALETTE.mathWhisper, accent = PALETTE.brand }) {
      const g = el("g");
      g.appendChild(el("rect", {
        x, y, width: w, height: h, rx: 10, fill: bg, stroke: accent, "stroke-opacity": 0.32, "stroke-width": 1.3
      }));
      const useKaTeX = tokens.some(tk => tk.tex || String(tk.text || "").indexOf("$") >= 0);
      const widths = tokens.map(tk => {
        if (tk.w) return tk.w;
        const s = String(tk.tex || tk.text || "").replace(/\\[a-zA-Z]+/g, "x").replace(/[{}^_$]/g, "");
        let wEst = 0;
        for (let i = 0; i < s.length; i++) wEst += s.charCodeAt(i) > 255 ? fontSize * 0.98 : fontSize * 0.62;
        return Math.max(20, wEst + (tk.key ? 24 : 10));
      });
      const totalW = widths.reduce((a, b) => a + b, 0);
      const scale = totalW > w - 24 ? (w - 24) / totalW : 1;
      let cx = x + (w - totalW * scale) / 2;
      const cy = y + h / 2 + fontSize * 0.34;
      const activeKey = ctx ? ctx.hoverKey : null;

      tokens.forEach((tk, idx) => {
        const tw = widths[idx] * scale;
        const isHit = tk.key && activeKey === tk.key;
        const dimmed = activeKey && tk.key && activeKey !== tk.key;
        const tg = el("g", { class: tk.key ? "rlm-linked-tok" : undefined, opacity: dimmed ? 0.38 : 1 });
        if (tk.key) {
          tg.appendChild(el("rect", {
            x: cx + 2, y: y + 7, width: Math.max(12, tw - 4), height: h - 14, rx: 7,
            fill: tk.bg || (isHit ? PALETTE.white : "rgba(255,255,255,0.65)"),
            stroke: tk.color || accent,
            "stroke-opacity": isHit ? 0.95 : 0.38,
            "stroke-width": isHit ? 2.1 : 1.15
          }));
        }
        if (useKaTeX) {
          const fo = el("foreignObject", { x: cx, y: y + 4, width: tw, height: h - 8 });
          const div = document.createElementNS ? document.createElementNS(XHTML_NS, "div") : document.createElement("div");
          div.setAttribute("class", "rlm-fo-math");
          div.setAttribute("style",
            `width:100%;height:100%;display:flex;align-items:center;justify-content:center;` +
            `font-size:${Math.round(fontSize * Math.min(1, scale + 0.08))}px;font-weight:${tk.key ? 700 : 600};` +
            `color:${tk.color || PALETTE.navy};white-space:nowrap;overflow:visible;`
          );
          div.innerHTML = tk.tex ? renderTeX(tk.tex, false) : renderInlineTeX(tk.text || "");
          fo.appendChild(div);
          tg.appendChild(fo);
        } else {
          tg.appendChild(el("text", {
            x: cx + tw / 2, y: cy, fill: tk.color || PALETTE.navy,
            "font-size": fontSize, "font-weight": tk.key ? 800 : 700,
            "font-family": "ui-monospace, Menlo, Consolas, 'PingFang SC', serif",
            "text-anchor": "middle"
          }, tk.text));
        }
        if (tk.key && ctx) SVG.hoverable(tg, tk.key, ctx);
        g.appendChild(tg);
        cx += tw;
      });
      parent.appendChild(g);
      return g;
    },

    /* 2D Phase-Space Vector Field */
    vectorField(parent, { x, y, w, h, xMin, xMax, yMin, yMax, fn, cols = 13, rows = 9, colorFn, maxLen = 22 }) {
      const g = el("g");
      const sx = v => x + ((v - xMin) / (xMax - xMin || 1)) * w;
      const sy = v => y + h - ((v - yMin) / (yMax - yMin || 1)) * h;
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const vx = lerp(xMin, xMax, (c + 0.5) / cols);
          const vy = lerp(yMin, yMax, (r + 0.5) / rows);
          const d = fn(vx, vy);
          if (!d || !isFinite(d[0]) || !isFinite(d[1])) continue;
          const mag = Math.hypot(d[0], d[1]);
          if (mag < 1e-6) continue;
          const len = Math.min(maxLen, 5 + Math.log1p(mag * 4) * 8);
          const px = sx(vx), py = sy(vy);
          const dx = (d[0] / mag) * len;
          const dy = -(d[1] / mag) * len;
          const col = colorFn ? colorFn(vx, vy, d, mag) : "#94A3B8";
          g.appendChild(el("line", {
            x1: px - dx * 0.42, y1: py - dy * 0.42, x2: px + dx * 0.58, y2: py + dy * 0.58,
            stroke: col, "stroke-width": 1.6, "stroke-linecap": "round", opacity: 0.72
          }));
          // Tiny directional arrowhead
          const ang = Math.atan2(dy, dx);
          const ax = px + dx * 0.58, ay = py + dy * 0.58;
          const a1x = ax - 5 * Math.cos(ang - 0.55), a1y = ay - 5 * Math.sin(ang - 0.55);
          const a2x = ax - 5 * Math.cos(ang + 0.55), a2y = ay - 5 * Math.sin(ang + 0.55);
          g.appendChild(el("path", {
            d: `M ${a1x.toFixed(1)} ${a1y.toFixed(1)} L ${ax.toFixed(1)} ${ay.toFixed(1)} L ${a2x.toFixed(1)} ${a2y.toFixed(1)}`,
            fill: "none", stroke: col, "stroke-width": 1.5, opacity: 0.78
          }));
        }
      }
      parent.appendChild(g);
      return g;
    },

    /* Mechanical Impedance Spring Coil */
    spring(parent, { x1, y1, x2, y2, coils = 7, amp = 8, color = PALETTE.teal, width = 2.2 }) {
      const dx = x2 - x1, dy = y2 - y1;
      const L = Math.hypot(dx, dy) || 1;
      const ux = dx / L, uy = dy / L;
      const nx = -uy, ny = ux;
      const lead = Math.min(14, L * 0.14);
      const pts = [[x1, y1], [x1 + ux * lead, y1 + uy * lead]];
      const bodyL = Math.max(4, L - 2 * lead);
      for (let i = 0; i < coils; i++) {
        const f1 = (i + 0.25) / coils, f2 = (i + 0.75) / coils;
        pts.push([x1 + ux * (lead + f1 * bodyL) + nx * amp, y1 + uy * (lead + f1 * bodyL) + ny * amp]);
        pts.push([x1 + ux * (lead + f2 * bodyL) - nx * amp, y1 + uy * (lead + f2 * bodyL) - ny * amp]);
      }
      pts.push([x2 - ux * lead, y2 - uy * lead], [x2, y2]);
      const d = pts.map((p, i) => `${i === 0 ? "M" : "L"} ${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join(" ");
      const path = el("path", { d, fill: "none", stroke: color, "stroke-width": width, "stroke-linecap": "round", "stroke-linejoin": "round" });
      parent.appendChild(path);
      return path;
    },

    /* Minimal Frameless Sparkline Telemetry */
    sparkline(parent, { x, y, w, h, data = [], yMin, yMax, color = PALETTE.brand, refLine, refColor = PALETTE.gold, title = "" }) {
      const g = el("g");
      g.appendChild(el("rect", { x, y, width: w, height: h, rx: 8, fill: "#F8FAFC", stroke: "#E2E8F0", "stroke-width": 1.1 }));
      if (title) {
        g.appendChild(el("text", { x: x + 12, y: y + 18, fill: PALETTE.slate, "font-size": 12.5, "font-weight": 700 }, title));
      }
      const padT = title ? 26 : 10, padB = 10, padL = 10, padR = 10;
      const pw = w - padL - padR, ph = h - padT - padB;
      const lo = yMin !== undefined ? yMin : (data.length ? Math.min(...data) : 0);
      const hi = yMax !== undefined ? yMax : (data.length ? Math.max(...data) : 1);
      const span = Math.max(1e-6, hi - lo);
      const sy = v => y + padT + ph - clamp((v - lo) / span, 0, 1) * ph;
      if (refLine !== undefined) {
        const ry = sy(refLine);
        g.appendChild(el("line", { x1: x + padL, y1: ry, x2: x + padL + pw, y2: ry, stroke: refColor, "stroke-width": 1.3, "stroke-dasharray": "5 4" }));
      }
      if (data.length >= 2) {
        const pts = data.map((v, i) => [x + padL + (i / (data.length - 1)) * pw, sy(v)]);
        const d = pts.map((p, i) => `${i === 0 ? "M" : "L"} ${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join(" ");
        g.appendChild(el("path", { d, fill: "none", stroke: color, "stroke-width": 2.4, "stroke-linecap": "round" }));
        const last = pts[pts.length - 1];
        g.appendChild(el("circle", { cx: last[0], cy: last[1], r: 3.8, fill: color }));
      }
      parent.appendChild(g);
      return g;
    }
  };

  /* ---------- Progress Store ---------- */
  function loadProgress() {
    try { return JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}"); }
    catch (e) { return {}; }
  }
  function saveProgress(chId, patch) {
    const all = loadProgress();
    all[chId] = Object.assign({}, all[chId] || {}, patch, { updatedAt: new Date().toISOString() });
    try { localStorage.setItem(STORAGE_KEY, JSON.stringify(all)); } catch (e) {}
    return all[chId];
  }

  /* ---------- Chapter Player Runtime ---------- */
  function mountLesson(chapter) {
    const root = document.getElementById("rlm-app");
    if (!root) return;

    const totalChapters = 26;
    const prevNum = chapter.num > 1 ? String(chapter.num - 1).padStart(2, "0") : null;
    const nextNum = chapter.num < totalChapters ? String(chapter.num + 1).padStart(2, "0") : null;

    root.innerHTML = `
      <div class="rlm-topbar">
        <div class="rlm-topbar-left">
          <a class="rlm-brand-link" href="index.html"><span class="rlm-brand-dot"></span>RL 交互式动画书架</a>
          <span class="rlm-crumb">/ 第 ${chapter.num} 章 · ${chapter.title}</span>
        </div>
        <div class="rlm-topbar-right">
          <a class="rlm-nav-link" href="../reading/chapter-${String(chapter.num).padStart(2, "0")}.html">本章阅读稿</a>
          <a class="rlm-nav-link" href="../reader/index.html">全课课件</a>
          <a class="rlm-nav-link" href="index.html">全部 26 章</a>
        </div>
      </div>

      <div class="rlm-shell">
        <div class="rlm-stage-wrap" id="rlm-stage-wrap">
          <div class="rlm-stage-aspect">
            <svg id="rlm-svg" class="rlm-stage-svg" viewBox="0 0 1600 900" role="img" aria-label="第 ${chapter.num} 章交互动画舞台"></svg>
            <div id="rlm-quiz" class="rlm-quiz-overlay"></div>
          </div>
          <div id="rlm-step-bar" class="rlm-step-bar"></div>
          <div id="rlm-dock" class="rlm-controls-dock"></div>
          <div id="rlm-caption" class="rlm-caption-bar">
            <span class="rlm-cap-tag" id="rlm-cap-tag">讲解</span>
            <span id="rlm-cap-text"></span>
          </div>
          <div class="rlm-player-bar">
            <div id="rlm-beat-rail" class="rlm-beat-rail" style="grid-template-columns:repeat(${chapter.beats.length}, 1fr)"></div>
            <div class="rlm-transport">
              <div class="rlm-t-group">
                <button class="rlm-btn" id="btn-prev" title="上一节拍 (←)">◀ 上一步</button>
                <button class="rlm-btn primary" id="btn-play" title="播放或暂停 (Space)">▶ 播放</button>
                <button class="rlm-btn" id="btn-next" title="下一节拍 (→)">下一步 ▶</button>
                <button class="rlm-btn" id="btn-restart" title="重播本节拍 (R)">↺ 重播</button>
              </div>
              <div class="rlm-t-group">
                <button class="rlm-btn" id="btn-speed" title="切换播放倍速">1.0×</button>
                <button class="rlm-btn active" id="btn-cap" title="字幕开关 (C)">字幕</button>
                <button class="rlm-btn" id="btn-voice" title="中文语音朗读开关 (V)">朗读：关</button>
                <button class="rlm-btn" id="btn-fs" title="全屏 (F)">全屏</button>
                <button class="rlm-btn" id="btn-help" title="键盘快捷键 (?)">?</button>
              </div>
            </div>
          </div>
        </div>

        <div class="rlm-meta-cards">
          <div class="rlm-info-card">
            <h3>本章交互核心要点（与 Slides 同步）</h3>
            <p style="margin:0;color:var(--slate);">${chapter.takeaway || chapter.subtitle}</p>
          </div>
          <div class="rlm-info-card">
            <h3>本节操作提示</h3>
            <p style="margin:0;color:var(--muted);">点击「播放」观看动态演进，或随时拖动上方蓝色参数滑块与切换按钮直接改变数学条件，观察曲线、网格与公式读数如何同步重算；第 4 节拍内置数学随堂自测。</p>
          </div>
        </div>

        <div class="rlm-chap-nav">
          ${prevNum ? `<a class="rlm-btn" style="text-decoration:none" href="lesson.html?ch=${prevNum}">← 上一章：第 ${chapter.num - 1} 章</a>` : `<span></span>`}
          <a class="rlm-btn" style="text-decoration:none" href="index.html">返回 26 章动画书架</a>
          ${nextNum ? `<a class="rlm-btn primary" style="text-decoration:none" href="lesson.html?ch=${nextNum}">下一章：第 ${chapter.num + 1} 章 →</a>` : `<a class="rlm-btn primary" style="text-decoration:none" href="index.html">全部 26 章完成 · 返回书架</a>`}
        </div>
      </div>

      <div id="rlm-modal-bg" class="rlm-modal-bg">
        <div class="rlm-modal">
          <h3>键盘快捷键</h3>
          <div class="rlm-kbd-row"><span>播放 / 暂停</span><kbd>Space</kbd></div>
          <div class="rlm-kbd-row"><span>上一步 / 下一步节拍</span><span><kbd>←</kbd> <kbd>→</kbd></span></div>
          <div class="rlm-kbd-row"><span>跳至第 1–4 节拍</span><span><kbd>1</kbd>–<kbd>4</kbd></span></div>
          <div class="rlm-kbd-row"><span>重播当前节拍</span><kbd>R</kbd></div>
          <div class="rlm-kbd-row"><span>字幕开关 / 语音开关</span><span><kbd>C</kbd> / <kbd>V</kbd></span></div>
          <div class="rlm-kbd-row"><span>全屏演示</span><kbd>F</kbd></div>
          <div style="margin-top:14px;text-align:right;"><button class="rlm-btn primary" id="btn-close-help">关闭</button></div>
        </div>
      </div>
    `;

    const svgEl = document.getElementById("rlm-svg");
    const quizEl = document.getElementById("rlm-quiz");
    const stepBarEl = document.getElementById("rlm-step-bar");
    const dockEl = document.getElementById("rlm-dock");
    const capBar = document.getElementById("rlm-caption");
    const capTag = document.getElementById("rlm-cap-tag");
    const capText = document.getElementById("rlm-cap-text");
    const railEl = document.getElementById("rlm-beat-rail");

    const speeds = [0.5, 0.75, 1.0, 1.5];
    let speedIdx = 2; // 1.0x calm default
    let beatIdx = 0;
    let stepIdx = 0;
    let stepElapsed = 0;
    let playing = true;
    let progress = 0;
    let lastTs = null;
    let voiceOn = false;
    let beatParams = {};
    let simStates = {};
    let beatClock = 0;
    let hoverKey = null;
    let dragRegistry = {};
    let activeDragId = null;
    let quizState = { qIdx: 0, answers: {}, checked: {} };

    // Initialize default params & optional live simulation state per beat
    chapter.beats.forEach((b, i) => {
      beatParams[i] = {};
      (b.controls || []).forEach(c => { beatParams[i][c.id] = c.default; });
      if (b.sim && b.sim.init) {
        simStates[i] = b.sim.init(beatParams[i]);
      }
    });

    // Window-level pointer controller so 60 FPS SVG redraws never drop an active drag!
    function clientToSvg(ev) {
      if (!svgEl.getScreenCTM) return { x: 0, y: 0 };
      const ctm = svgEl.getScreenCTM();
      if (!ctm) return { x: 0, y: 0 };
      const pt = svgEl.createSVGPoint();
      pt.x = ev.clientX;
      pt.y = ev.clientY;
      const res = pt.matrixTransform(ctm.inverse());
      return { x: res.x, y: res.y };
    }
    svgEl.addEventListener("pointerdown", ev => {
      const target = ev.target && ev.target.closest ? ev.target.closest("[data-drag-id]") : null;
      if (!target) return;
      const id = target.getAttribute("data-drag-id");
      if (id && dragRegistry[id]) {
        ev.preventDefault();
        activeDragId = id;
        svgEl.classList.add("dragging");
        const pSvg = clientToSvg(ev);
        dragRegistry[id](pSvg.x, pSvg.y, "start");
        renderFrame();
      }
    });
    global.addEventListener("pointermove", ev => {
      if (!activeDragId || !dragRegistry[activeDragId]) return;
      const pSvg = clientToSvg(ev);
      dragRegistry[activeDragId](pSvg.x, pSvg.y, "move");
      renderFrame();
    });
    global.addEventListener("pointerup", () => {
      if (!activeDragId) return;
      activeDragId = null;
      svgEl.classList.remove("dragging");
    });

    function resetCurrentSim() {
      const b = chapter.beats[beatIdx];
      if (b.sim && b.sim.init) {
        simStates[beatIdx] = b.sim.init(beatParams[beatIdx]);
      }
      beatClock = 0;
    }

    function stepCurrentSim(n = 1) {
      const b = chapter.beats[beatIdx];
      if (!b.sim) return;
      const st = simStates[beatIdx];
      if (n > 1 && b.sim.runBatch) {
        b.sim.runBatch(st, n, beatParams[beatIdx]);
      } else if (b.sim.stepOnce) {
        for (let k = 0; k < n; k++) b.sim.stepOnce(st, beatParams[beatIdx]);
      } else if (b.sim.step) {
        for (let k = 0; k < n; k++) b.sim.step(st, 0.25, beatParams[beatIdx]);
      }
      renderFrame();
    }

    function buildRail() {
      railEl.innerHTML = chapter.beats.map((b, i) => `
        <button class="rlm-beat-seg ${i === beatIdx ? "active" : ""} ${i < beatIdx ? "done" : ""}" data-i="${i}">
          <div class="rlm-beat-k">${i + 1}. ${b.tag || "概念"}</div>
          <div class="rlm-beat-t">${renderInlineTeX(b.shortTitle || b.title)}</div>
          <div class="rlm-beat-prog" id="prog-${i}" style="width:${i < beatIdx ? 100 : i === beatIdx ? Math.round(progress * 100) : 0}%"></div>
        </button>
      `).join("");
      railEl.querySelectorAll(".rlm-beat-seg").forEach(btn => {
        btn.addEventListener("click", () => goToBeat(Number(btn.dataset.i), true));
      });
    }

    function speakCaption(text) {
      if (!voiceOn || !global.speechSynthesis) return;
      try {
        global.speechSynthesis.cancel();
        const u = new SpeechSynthesisUtterance(text);
        u.lang = "zh-CN";
        u.rate = speeds[speedIdx];
        global.speechSynthesis.speak(u);
      } catch (e) {}
    }

    function renderDock() {
      const b = chapter.beats[beatIdx];
      dockEl.innerHTML = "";
      const ctrls = b.controls || [];
      const st = beatParams[beatIdx];

      ctrls.forEach(c => {
        if (c.type === "slider") {
          const wrap = document.createElement("label");
          wrap.className = "rlm-ctrl";
          const valSpan = document.createElement("span");
          valSpan.className = "rlm-ctrl-val";
          const fmt = v => c.format ? c.format(v) : (Number.isInteger(c.step) ? String(v) : Number(v).toFixed(2));
          valSpan.textContent = fmt(st[c.id]);
          const inp = document.createElement("input");
          inp.type = "range";
          inp.min = c.min; inp.max = c.max; inp.step = c.step; inp.value = st[c.id];
          inp.addEventListener("input", () => {
            st[c.id] = Number(inp.value);
            valSpan.textContent = fmt(st[c.id]);
            if (b.sim && b.sim.onParamChange) b.sim.onParamChange(simStates[beatIdx], c.id, st);
            renderFrame();
          });
          const lblSpan = document.createElement("span");
          lblSpan.innerHTML = renderInlineTeX(c.label);
          wrap.append(lblSpan, inp, valSpan);
          dockEl.appendChild(wrap);
        } else if (c.type === "toggle") {
          const wrap = document.createElement("div");
          wrap.className = "rlm-ctrl";
          const lblSpan = document.createElement("span");
          lblSpan.innerHTML = renderInlineTeX(c.label);
          wrap.append(lblSpan);
          const seg = document.createElement("div");
          seg.className = "rlm-seg-group";
          c.options.forEach(opt => {
            const val = typeof opt === "object" ? opt.value : opt;
            const lbl = typeof opt === "object" ? opt.label : opt;
            const btn = document.createElement("button");
            btn.className = "rlm-seg-btn" + (st[c.id] === val ? " active" : "");
            btn.innerHTML = renderInlineTeX(lbl);
            btn.addEventListener("click", () => {
              st[c.id] = val;
              seg.querySelectorAll(".rlm-seg-btn").forEach(x => x.classList.remove("active"));
              btn.classList.add("active");
              if (b.sim && b.sim.onParamChange) b.sim.onParamChange(simStates[beatIdx], c.id, st);
              renderFrame();
            });
            seg.appendChild(btn);
          });
          wrap.appendChild(seg);
          dockEl.appendChild(wrap);
        } else if (c.type === "button") {
          const btn = document.createElement("button");
          btn.className = "rlm-action-pill" + (c.tone ? " " + c.tone : "");
          btn.innerHTML = renderInlineTeX(c.label);
          btn.addEventListener("click", () => {
            if (c.onClick) c.onClick(st, simStates[beatIdx], { step: stepCurrentSim, reset: resetCurrentSim, rerender: renderFrame, goStep });
            renderFrame();
          });
          dockEl.appendChild(btn);
        }
      });
    }

    function updateCaptionForStep() {
      const b = chapter.beats[beatIdx];
      const steps = b.steps || [];
      if (steps.length) {
        const cur = steps[clamp(stepIdx, 0, steps.length - 1)];
        capTag.innerHTML = renderInlineTeX(`步骤 ${stepIdx + 1}/${steps.length} · ${cur.short || b.tag || "讲解"}`);
        capText.innerHTML = renderInlineTeX(cur.caption || b.caption || b.core || "");
      } else {
        capTag.innerHTML = renderInlineTeX(`${beatIdx + 1}/${chapter.beats.length} · ${b.tag || "讲解"}`);
        capText.innerHTML = renderInlineTeX(b.caption || b.core || "");
      }
    }

    function renderStepBar() {
      const b = chapter.beats[beatIdx];
      const steps = b.steps || [];
      if (!steps.length) {
        stepBarEl.innerHTML = "";
        return;
      }
      const nums = ["①", "②", "③", "④", "⑤", "⑥"];
      stepBarEl.innerHTML = `
        <div class="rlm-step-pills">
          ${steps.map((st, idx) => `
            <button class="rlm-step-pill ${idx === stepIdx ? "active" : idx < stepIdx ? "done" : ""}" data-si="${idx}">
              <span>${nums[idx] || (idx + 1) + "."}</span>
              <span>${renderInlineTeX(st.short)}</span>
            </button>
          `).join("")}
        </div>
        <div class="rlm-step-nav">
          <button class="rlm-action-pill" id="btn-step-prev" ${stepIdx <= 0 ? "disabled style='opacity:0.45;cursor:default'" : ""}>◀ 上一步讲解</button>
          <button class="rlm-action-pill teal" id="btn-step-next" ${stepIdx >= steps.length - 1 ? "disabled style='opacity:0.45;cursor:default'" : ""}>下一步讲解 ▶</button>
        </div>
      `;
      stepBarEl.querySelectorAll(".rlm-step-pill").forEach(btn => {
        btn.addEventListener("click", () => goStep(Number(btn.dataset.si), false));
      });
      const bp = document.getElementById("btn-step-prev");
      const bn = document.getElementById("btn-step-next");
      if (bp) bp.addEventListener("click", () => goStep(stepIdx - 1, false));
      if (bn) bn.addEventListener("click", () => goStep(stepIdx + 1, false));
    }

    function goStep(idx, fromAuto) {
      const b = chapter.beats[beatIdx];
      const steps = b.steps || [];
      if (!steps.length) return;
      stepIdx = clamp(idx, 0, steps.length - 1);
      stepElapsed = 0;
      const cur = steps[stepIdx];
      if (cur && cur.onEnter && simStates[beatIdx]) {
        cur.onEnter(simStates[beatIdx], beatParams[beatIdx]);
      }
      renderStepBar();
      updateCaptionForStep();
      if (!fromAuto) {
        renderFrame();
      }
      if (voiceOn) speakCaption(stripTeXForSpeech(cur.caption || ""));
    }

    function renderQuiz(b) {
      const qs = b.questions || [];
      if (!qs.length) { quizEl.classList.remove("active"); return; }
      quizEl.classList.add("active");
      const qi = clamp(quizState.qIdx, 0, qs.length - 1);
      const q = qs[qi];
      const ans = quizState.answers[qi];
      const chk = quizState.checked[qi];

      let bodyHtml = "";
      if (q.type === "number") {
        bodyHtml = `<div class="rlm-q-num-row">
          <input id="q-num-inp" class="rlm-q-num-input" type="text" value="${ans !== undefined ? ans : ""}" placeholder="输入数值（如 0.37 或 10/9）">
          <span style="font-size:12.5px;color:var(--muted);">允许误差 ±${q.tol || 0.02}（支持小数或分数 a/b）</span>
        </div>`;
      } else {
        bodyHtml = `<div class="rlm-q-options">${q.options.map((opt, oi) => {
          let cls = "rlm-q-opt";
          if (chk) {
            if (oi === q.answer) cls += " correct";
            else if (oi === ans) cls += " wrong";
          } else if (oi === ans) cls += " selected";
          return `<button class="${cls}" data-oi="${oi}"><strong>${String.fromCharCode(65 + oi)}.</strong> ${renderInlineTeX(opt)}</button>`;
        }).join("")}</div>`;
      }

      const correctCount = qs.filter((_, idx) => quizState.checked[idx] === "ok").length;
      quizEl.innerHTML = `
        <div class="rlm-q-header">
          <span class="rlm-q-badge">随堂数学自测 · 第 ${qi + 1} / ${qs.length} 题</span>
          <span style="font-size:13px;color:var(--muted);font-weight:600;">已答对 ${correctCount} / ${qs.length}</span>
        </div>
        <div class="rlm-q-stem">${renderInlineTeX(q.prompt)}</div>
        ${bodyHtml}
        <div id="q-fb" class="rlm-q-feedback ${chk ? (chk === "ok" ? "ok" : "bad") : ""}">
          ${chk ? (chk === "ok" ? "<strong>回答正确。</strong> " : "<strong>尚未命中。</strong> ") + renderInlineTeX(q.explain) : ""}
        </div>
        <div class="rlm-q-actions">
          <button class="rlm-btn primary" id="q-check">检查答案</button>
          <button class="rlm-btn" id="q-show">显示解析</button>
          ${qi > 0 ? `<button class="rlm-btn" id="q-prev">上一题</button>` : ""}
          ${qi < qs.length - 1 ? `<button class="rlm-btn primary" id="q-next">下一题 →</button>` : `<button class="rlm-btn primary" id="q-finish">完成本章打卡</button>`}
        </div>
      `;

      quizEl.querySelectorAll(".rlm-q-opt").forEach(btn => {
        btn.addEventListener("click", () => {
          quizState.answers[qi] = Number(btn.dataset.oi);
          delete quizState.checked[qi];
          renderQuiz(b);
        });
      });

      const parseMathNum = s => {
        const str = String(s || "").trim().replace(/,/g, ".");
        if (!str) return NaN;
        if (/^-?\d+(\.\d+)?\s*\/\s*-?\d+(\.\d+)?$/.test(str)) {
          const [a, d] = str.split("/").map(Number);
          return d ? a / d : NaN;
        }
        return Number(str);
      };

      document.getElementById("q-check").addEventListener("click", () => {
        if (q.type === "number") {
          const raw = document.getElementById("q-num-inp").value;
          quizState.answers[qi] = raw;
          const val = parseMathNum(raw);
          const ok = isFinite(val) && Math.abs(val - q.answer) <= (q.tol || 0.02);
          quizState.checked[qi] = ok ? "ok" : "bad";
        } else {
          if (quizState.answers[qi] === undefined) return;
          quizState.checked[qi] = quizState.answers[qi] === q.answer ? "ok" : "bad";
        }
        const score = qs.filter((_, idx) => quizState.checked[idx] === "ok").length;
        saveProgress(chapter.id, { quizScore: score, quizTotal: qs.length, mastered: score === qs.length });
        renderQuiz(b);
      });
      document.getElementById("q-show").addEventListener("click", () => {
        quizState.checked[qi] = quizState.checked[qi] || "bad";
        renderQuiz(b);
      });
      const prevB = document.getElementById("q-prev");
      if (prevB) prevB.addEventListener("click", () => { quizState.qIdx--; renderQuiz(b); });
      const nextB = document.getElementById("q-next");
      if (nextB) nextB.addEventListener("click", () => { quizState.qIdx++; renderQuiz(b); });
      const finB = document.getElementById("q-finish");
      if (finB) finB.addEventListener("click", () => {
        const score = qs.filter((_, idx) => quizState.checked[idx] === "ok").length;
        saveProgress(chapter.id, { visited: true, quizScore: score, quizTotal: qs.length, mastered: score >= Math.ceil(qs.length * 0.5) });
        finB.textContent = `已记录：${score}/${qs.length} ✓`;
      });
    }

    function renderFrame() {
      const b = chapter.beats[beatIdx];
      svgEl.innerHTML = "";
      SVG.defs(svgEl);
      SVG.chrome(svgEl, {
        chapterNum: chapter.num,
        chapterTitle: chapter.title,
        beatIdx,
        beatCount: chapter.beats.length,
        beatTag: b.tag,
        beatTitle: b.title,
        coreLine: b.core,
        footer: b.footer || chapter.footer
      });

      const stageGroup = el("g", { id: "stage-body" });
      svgEl.appendChild(stageGroup);
      dragRegistry = {};
      const steps = b.steps || [];
      const curStep = steps.length ? steps[clamp(stepIdx, 0, steps.length - 1)] : null;
      const stepDur = curStep ? (curStep.duration || 6.5) : 6.5;
      const ctx = {
        sim: simStates[beatIdx],
        time: beatClock,
        stepIdx,
        stepT: clamp(stepElapsed / stepDur, 0, 1),
        stepFocus: curStep ? (curStep.focus || null) : null,
        stepsCount: steps.length,
        playing,
        hoverKey,
        setHover(k) {
          if (hoverKey !== k) {
            hoverKey = k;
            renderFrame();
          }
        },
        registerDrag(id, fn) { dragRegistry[id] = fn; },
        rerender() { renderFrame(); },
        resetSim() { resetCurrentSim(); renderFrame(); },
        stepOnce(n) { stepCurrentSim(n || 1); },
        goStep(idx) { goStep(idx, false); },
        isThumbnail: false
      };
      if (b.render) {
        try {
          b.render(stageGroup, progress, beatParams[beatIdx], SVG, ctx);
        } catch (err) {
          stageGroup.appendChild(el("text", { x: 80, y: 220, fill: PALETTE.red, "font-size": 20 }, "渲染异常：" + err.message));
        }
      }

      if (b.questions && b.questions.length) {
        if (!quizEl.classList.contains("active")) renderQuiz(b);
      } else {
        quizEl.classList.remove("active");
      }

      const pf = document.getElementById(`prog-${beatIdx}`);
      if (pf) pf.style.width = `${Math.round(progress * 100)}%`;
    }

    function goToBeat(idx, autoPlay) {
      beatIdx = clamp(idx, 0, chapter.beats.length - 1);
      const b = chapter.beats[beatIdx];
      stepIdx = 0;
      stepElapsed = 0;
      progress = (b.questions && b.questions.length) ? 1 : (b.sim ? (b.steps && b.steps.length ? 1 / b.steps.length : 1) : 0);
      playing = (b.questions && b.questions.length) ? false : !!autoPlay;
      beatClock = 0;
      hoverKey = null;
      activeDragId = null;
      if (b.sim && b.sim.init) {
        simStates[beatIdx] = b.sim.init(beatParams[beatIdx]);
      }
      if (b.steps && b.steps.length && b.steps[0].onEnter && simStates[beatIdx]) {
        b.steps[0].onEnter(simStates[beatIdx], beatParams[beatIdx]);
      }
      lastTs = null;
      quizEl.classList.remove("active");
      document.getElementById("btn-play").textContent = playing ? "❚❚ 暂停" : "▶ 播放";
      buildRail();
      renderStepBar();
      renderDock();
      updateCaptionForStep();
      renderFrame();
      const firstCap = (b.steps && b.steps.length && b.steps[0].caption) ? b.steps[0].caption : (b.caption || b.core || "");
      speakCaption(stripTeXForSpeech(firstCap));
      saveProgress(chapter.id, { visited: true, lastBeat: beatIdx });
    }

    function tick(ts) {
      if (playing) {
        if (lastTs !== null) {
          const rawDt = Math.min(0.08, (ts - lastTs) / 1000);
          const dt = rawDt * speeds[speedIdx];
          const b = chapter.beats[beatIdx];
          const steps = b.steps || [];
          beatClock += dt;
          if (steps.length) {
            const cur = steps[clamp(stepIdx, 0, steps.length - 1)];
            const dur = cur.duration || 6.5;
            stepElapsed += dt;
            if (b.sim && b.sim.step) {
              b.sim.step(simStates[beatIdx], dt, beatParams[beatIdx], {
                stepIdx, stepT: clamp(stepElapsed / dur, 0, 1), stepFocus: cur.focus || null
              });
            }
            progress = clamp((stepIdx + clamp(stepElapsed / dur, 0, 1)) / steps.length, 0, 1);
            if (stepElapsed >= dur && stepIdx < steps.length - 1) {
              goStep(stepIdx + 1, true);
            }
            renderFrame();
          } else if (b.sim) {
            if (b.sim.step) b.sim.step(simStates[beatIdx], dt, beatParams[beatIdx], { stepIdx: 0, stepT: 1, stepFocus: null });
            progress = clamp(progress + dt / 4.0, 0, 1);
            renderFrame();
          } else {
            const dur = (b.duration || 9.0);
            progress = clamp(progress + dt / dur, 0, 1);
            renderFrame();
            if (progress >= 1) {
              playing = false;
              document.getElementById("btn-play").textContent = "▶ 重播";
            }
          }
        }
        lastTs = ts;
      } else {
        lastTs = null;
      }
      global.requestAnimationFrame(tick);
    }

    // Wire buttons
    document.getElementById("btn-play").addEventListener("click", () => {
      const b = chapter.beats[beatIdx];
      if (!b.sim && progress >= 1) progress = 0;
      playing = !playing;
      document.getElementById("btn-play").textContent = playing ? "❚❚ 暂停" : "▶ 播放";
    });
    document.getElementById("btn-prev").addEventListener("click", () => goToBeat(beatIdx - 1, true));
    document.getElementById("btn-next").addEventListener("click", () => goToBeat(beatIdx + 1, true));
    document.getElementById("btn-restart").addEventListener("click", () => {
      const b = chapter.beats[beatIdx];
      stepIdx = 0;
      stepElapsed = 0;
      if (b.sim) {
        resetCurrentSim();
        if (b.steps && b.steps.length && b.steps[0].onEnter) b.steps[0].onEnter(simStates[beatIdx], beatParams[beatIdx]);
        progress = b.steps && b.steps.length ? 1 / b.steps.length : 1;
        renderStepBar();
        updateCaptionForStep();
      } else {
        progress = 0;
      }
      playing = true;
      document.getElementById("btn-play").textContent = "❚❚ 暂停";
      renderFrame();
    });
    document.getElementById("btn-speed").addEventListener("click", e => {
      speedIdx = (speedIdx + 1) % speeds.length;
      e.target.textContent = speeds[speedIdx].toFixed(2).replace(/\.00$/, ".0") + "×";
    });
    document.getElementById("btn-cap").addEventListener("click", e => {
      capBar.classList.toggle("hidden");
      e.target.classList.toggle("active");
    });
    document.getElementById("btn-voice").addEventListener("click", e => {
      voiceOn = !voiceOn;
      e.target.textContent = voiceOn ? "朗读：开" : "朗读：关";
      e.target.classList.toggle("active", voiceOn);
      if (voiceOn) speakCaption(chapter.beats[beatIdx].caption || "");
      else if (global.speechSynthesis) global.speechSynthesis.cancel();
    });
    document.getElementById("btn-fs").addEventListener("click", () => {
      const wrap = document.getElementById("rlm-stage-wrap");
      if (!document.fullscreenElement) wrap.requestFullscreen && wrap.requestFullscreen();
      else document.exitFullscreen && document.exitFullscreen();
    });
    const modal = document.getElementById("rlm-modal-bg");
    document.getElementById("btn-help").addEventListener("click", () => modal.classList.add("open"));
    document.getElementById("btn-close-help").addEventListener("click", () => modal.classList.remove("open"));
    modal.addEventListener("click", e => { if (e.target === modal) modal.classList.remove("open"); });

    // Keyboard shortcuts
    document.addEventListener("keydown", e => {
      if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA")) return;
      if (e.code === "Space") { e.preventDefault(); document.getElementById("btn-play").click(); }
      else if (e.key === "ArrowLeft") goToBeat(beatIdx - 1, true);
      else if (e.key === "ArrowRight") goToBeat(beatIdx + 1, true);
      else if (e.key === "r" || e.key === "R") document.getElementById("btn-restart").click();
      else if (e.key === "c" || e.key === "C") document.getElementById("btn-cap").click();
      else if (e.key === "v" || e.key === "V") document.getElementById("btn-voice").click();
      else if (e.key === "f" || e.key === "F") document.getElementById("btn-fs").click();
      else if (e.key === "?") modal.classList.toggle("open");
      else if (e.key === "Escape") modal.classList.remove("open");
      else if (/^[1-9]$/.test(e.key)) {
        const n = Number(e.key) - 1;
        if (n < chapter.beats.length) goToBeat(n, true);
      }
    });

    const initBeatRaw = parseInt(new URLSearchParams(global.location.search).get("beat") || "1", 10);
    const initBeat = isFinite(initBeatRaw) ? clamp(initBeatRaw - 1, 0, chapter.beats.length - 1) : 0;
    goToBeat(initBeat, true);
    global.requestAnimationFrame(tick);
  }

  /* ---------- Registry API ---------- */
  const REGISTRY = {};
  global.RLMorph = {
    SVG,
    PALETTE,
    loadProgress,
    saveProgress,
    register(chapter) {
      REGISTRY[chapter.id] = chapter;
    },
    get(id) { return REGISTRY[id]; },
    all() { return Object.values(REGISTRY).sort((a, b) => a.num - b.num); },
    mountByQuery() {
      const qs = new URLSearchParams(global.location.search);
      const raw = qs.get("ch") || "01";
      const id = "ch" + String(raw).replace(/^ch/i, "").padStart(2, "0");
      const ch = REGISTRY[id] || REGISTRY.ch01;
      if (!ch) {
        const r = document.getElementById("rlm-app");
        if (r) r.innerHTML = `<div style="padding:40px;font-size:16px;">未找到章节 ${id}，请返回 <a href="index.html">书架</a>。</div>`;
        return;
      }
      document.title = `第 ${ch.num} 章 ${ch.title} — 强化学习交互式动画`;
      mountLesson(ch);
    }
  };
})(window);
