/* ==========================================================================
   RL Interactive Lessons v3.0 — Living Microworld Engine (window.RLLab)
   Full-bleed HiDPI Canvas + retained overlay + reactive two-way dock +
   offline cached KaTeX + retained-DOM floating HUD metrics and formula pill.
   ========================================================================== */
(function (global) {
  "use strict";

  const DEFAULT_LAB_ID = "ch22-relu-plasticity";
  const MAX_DPR = 2;
  const MAX_DT = 0.05;
  const VALID_TONES = new Set(["brand", "teal", "gold", "red", "green", "muted"]);
  const VALID_BTN_TONES = new Set(["primary", "teal", "gold", "danger"]);
  const NAV_KEYS = new Set(["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", " "]);

  const PALETTE = Object.freeze({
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
    purple: "#6D28D9"
  });

  const registry = new Map();
  let activeSession = null;
  let globalPopstateBound = false;

  /* ------------------------------------------------------------------------
     Offline KaTeX rendering with Map cache
     ------------------------------------------------------------------------ */
  const texCache = new Map();

  function escHtml(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function renderTeX(src, displayMode) {
    const raw = String(src == null ? "" : src);
    const key = (displayMode ? "D:" : "I:") + raw;
    const cached = texCache.get(key);
    if (cached !== undefined) return cached;

    if (global.katex && typeof global.katex.renderToString === "function") {
      try {
        const html = global.katex.renderToString(raw, {
          throwOnError: false,
          displayMode: Boolean(displayMode),
          strict: false
        });
        if (texCache.size >= 4000) texCache.clear();
        texCache.set(key, html);
        return html;
      } catch (err) {
        if (global.console && console.warn) console.warn(err);
      }
    }
    return escHtml(raw);
  }

  function renderInlineTeX(str) {
    const s = String(str == null ? "" : str);
    if (s.indexOf("$") === -1) return escHtml(s);
    const parts = s.split(/(\$\$[\s\S]+?\$\$|\$[^$\n]+?\$)/g);
    let out = "";
    for (let i = 0; i < parts.length; i++) {
      const part = parts[i];
      if (!part) continue;
      if (part.startsWith("$$") && part.endsWith("$$") && part.length > 4) {
        out += renderTeX(part.slice(2, -2), true);
      } else if (part.startsWith("$") && part.endsWith("$") && part.length > 2) {
        out += renderTeX(part.slice(1, -1), false);
      } else {
        out += escHtml(part);
      }
    }
    return out;
  }

  function stripTeXPlain(str) {
    return String(str == null ? "" : str)
      .replace(/\$\$?([^$]+)\$\$?/g, function (_, inner) {
        return inner
          .replace(/\\(?:mathrm|text|mathbf|mathcal|mathbb|operatorname)\{([^}]*)\}/g, "$1")
          .replace(/\\[a-zA-Z]+/g, "")
          .replace(/[{}]/g, "");
      })
      .replace(/\s+/g, " ")
      .trim();
  }

  function unwrapFormulaDelimiters(str) {
    const s = str.trim();
    if (s.startsWith("$$") && s.endsWith("$$") && s.length > 4 && s.indexOf("$$", 2) === s.length - 2) {
      return s.slice(2, -2).trim();
    }
    if (s.startsWith("$") && s.endsWith("$") && s.length > 2 && s.indexOf("$", 1) === s.length - 1) {
      return s.slice(1, -1).trim();
    }
    return s;
  }

  function setTextOrInlineTeX(el, text) {
    const s = String(text == null ? "" : text);
    if (s.indexOf("$") === -1) {
      el.textContent = s;
    } else {
      el.innerHTML = renderInlineTeX(s);
    }
  }

  /* ------------------------------------------------------------------------
     Control formatting and normalization helpers
     ------------------------------------------------------------------------ */
  function stepDecimals(step) {
    const n = Number(step);
    if (!Number.isFinite(n) || n <= 0) return 2;
    if (Math.floor(n) === n) return 0;
    const str = String(n);
    const expIdx = str.indexOf("e-");
    if (expIdx !== -1) {
      return Math.min(6, parseInt(str.slice(expIdx + 2), 10) || 2);
    }
    const dotIdx = str.indexOf(".");
    return dotIdx === -1 ? 0 : Math.min(6, str.length - dotIdx - 1);
  }

  function defaultFormatNumber(v, step) {
    const num = Number(v);
    if (!Number.isFinite(num)) return String(v);
    const dec = stepDecimals(step);
    const fixed = num.toFixed(dec);
    return fixed === "-0" ? "0" : fixed;
  }

  function normalizeOptions(options) {
    if (!Array.isArray(options)) return [];
    const out = [];
    for (let i = 0; i < options.length; i++) {
      const opt = options[i];
      if (opt !== null && typeof opt === "object") {
        out.push({
          value: opt.value,
          label: opt.label !== undefined ? String(opt.label) : String(opt.value)
        });
      } else {
        out.push({ value: opt, label: String(opt) });
      }
    }
    return out;
  }

  function getCatalogEntries() {
    const map = new Map();
    const catalog = Array.isArray(global.RLLabCatalog) ? global.RLLabCatalog : [];
    for (let i = 0; i < catalog.length; i++) {
      const item = catalog[i];
      if (item && item.id) {
        map.set(item.id, Object.assign({}, item));
      }
    }
    registry.forEach(function (spec, id) {
      const prev = map.get(id) || {};
      map.set(id, {
        id: id,
        chapter: spec.chapter !== undefined ? spec.chapter : prev.chapter,
        title: spec.title || prev.title || id,
        subtitle: spec.subtitle || prev.subtitle || "",
        tag: spec.tag || prev.tag || "",
        file: prev.file || ""
      });
    });
    const list = Array.from(map.values());
    list.sort(function (a, b) {
      const ca = Number.isFinite(Number(a.chapter)) ? Number(a.chapter) : 999;
      const cb = Number.isFinite(Number(b.chapter)) ? Number(b.chapter) : 999;
      if (ca !== cb) return ca - cb;
      return String(a.id).localeCompare(String(b.id));
    });
    return list;
  }

  function isEditableTarget(target) {
    if (!target) return false;
    const tag = target.tagName ? String(target.tagName).toUpperCase() : "";
    return tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA" || Boolean(target.isContentEditable);
  }

  function createFallbackStore(initial, onSync) {
    const state = Object.assign({}, initial || {});
    const map = new Map();
    return {
      get: function (k) { return state[k]; },
      set: function (k, v, silent) {
        const prev = state[k];
        if (Object.is(prev, v)) return;
        state[k] = v;
        if (typeof onSync === "function") onSync(k, v, prev);
        if (silent) return;
        const set = map.get(k);
        if (set) set.forEach(function (fn) { fn(v, prev, k); });
        const wild = map.get("*");
        if (wild) wild.forEach(function (fn) { fn(v, prev, k); });
      },
      on: function (k, fn) {
        if (!map.has(k)) map.set(k, new Set());
        map.get(k).add(fn);
        return function () { map.get(k).delete(fn); };
      },
      all: function () { return Object.assign({}, state); }
    };
  }

  function resolveContainer(container) {
    if (container && container.nodeType === 1) return container;
    if (typeof container === "string") {
      const byId = document.getElementById(container);
      if (byId) return byId;
    }
    return document.getElementById("rll-app") || document.body;
  }

  function padChapter(ch) {
    const num = parseInt(String(ch), 10);
    if (!Number.isFinite(num) || num <= 0) return "01";
    return String(num).padStart(2, "0");
  }

  function updateUrlLabParam(labId, push) {
    try {
      if (!global.history || !global.location) return;
      const url = new URL(global.location.href);
      if (url.searchParams.get("lab") === labId) return;
      url.searchParams.set("lab", labId);
      if (push && typeof global.history.pushState === "function") {
        global.history.pushState({ lab: labId }, "", url.toString());
      } else if (typeof global.history.replaceState === "function") {
        global.history.replaceState({ lab: labId }, "", url.toString());
      }
    } catch (err) {
      // Ignore History API restrictions under local file origins.
    }
  }

  /* ------------------------------------------------------------------------
     Session lifecycle: mount, render loop, input forwarding, destroy
     ------------------------------------------------------------------------ */
  function unmountActive() {
    if (!activeSession) return;
    const prev = activeSession;
    activeSession = null;
    prev.destroy();
  }

  function renderEmptyState(container, title, desc) {
    container.textContent = "";
    const wrap = document.createElement("div");
    wrap.className = "rll-empty";

    const h = document.createElement("div");
    h.className = "rll-empty-title";
    h.textContent = title;
    wrap.appendChild(h);

    const p = document.createElement("div");
    p.className = "rll-empty-desc";
    p.textContent = desc;
    wrap.appendChild(p);

    const links = document.createElement("div");
    links.className = "rll-empty-links";

    const back = document.createElement("a");
    back.href = "index.html";
    back.textContent = "返回全部章节书架";
    links.appendChild(back);

    const entries = getCatalogEntries();
    for (let i = 0; i < entries.length; i++) {
      const entry = entries[i];
      if (!registry.has(entry.id)) continue;
      const a = document.createElement("a");
      a.href = "lab.html?lab=" + encodeURIComponent(entry.id);
      a.textContent = "第 " + entry.chapter + " 章 · " + stripTeXPlain(entry.title);
      links.appendChild(a);
    }

    wrap.appendChild(links);
    container.appendChild(wrap);
  }

  function loadCatalogScriptAndMount(entry, container, pushUrl) {
    if (!entry || !entry.file) {
      renderEmptyState(container, "未找到指定交互实验", "请从上方或书架中选择已注册的实验模块。");
      return;
    }
    const existing = document.querySelector('script[data-rll-lab-file="' + entry.file.replace(/"/g, "") + '"]');
    if (existing) {
      if (registry.has(entry.id)) {
        mount(entry.id, container, pushUrl);
      } else {
        renderEmptyState(container, "实验脚本未注册（" + entry.id + "）", "脚本文件 " + entry.file + " 未调用 window.RLLab.register。");
      }
      return;
    }
    const sc = document.createElement("script");
    sc.src = entry.file;
    sc.dataset.rllLabFile = entry.file;
    sc.onload = function () {
      if (registry.has(entry.id)) {
        mount(entry.id, container, pushUrl);
      } else {
        renderEmptyState(container, "实验脚本未注册（" + entry.id + "）", "脚本文件 " + entry.file + " 加载完成但未注册对应标识。");
      }
    };
    sc.onerror = function () {
      renderEmptyState(container, "实验脚本加载失败（" + entry.id + "）", "无法读取 " + entry.file + "，请确认文件存在后刷新页面。");
    };
    document.body.appendChild(sc);
  }

  function mountSpec(spec, container) {
    unmountActive();

    const root = document.createElement("div");
    root.className = "rll-root";

    /* --- Top Bar --- */
    const topbar = document.createElement("header");
    topbar.className = "rll-topbar";

    const topLeft = document.createElement("div");
    topLeft.className = "rll-top-left";

    const backLink = document.createElement("a");
    backLink.className = "rll-back";
    backLink.href = "index.html";
    backLink.textContent = "← 返回书架";
    topLeft.appendChild(backLink);

    if (spec.chapter !== undefined && spec.chapter !== null && spec.chapter !== "") {
      const sep1 = document.createElement("span");
      sep1.className = "rll-sep rll-sep-ch";
      sep1.textContent = "·";
      topLeft.appendChild(sep1);

      const chSpan = document.createElement("span");
      chSpan.className = "rll-ch";
      chSpan.textContent = "第 " + spec.chapter + " 章";
      topLeft.appendChild(chSpan);
    }

    const sep2 = document.createElement("span");
    sep2.className = "rll-sep";
    sep2.textContent = "·";
    topLeft.appendChild(sep2);

    const titleEl = document.createElement("h1");
    titleEl.className = "rll-title";
    const plainTitle = stripTeXPlain(spec.title || spec.id);
    setTextOrInlineTeX(titleEl, spec.title || spec.id);
    if (spec.subtitle) {
      titleEl.title = stripTeXPlain(spec.subtitle);
    }
    topLeft.appendChild(titleEl);

    if (spec.tag) {
      const tagEl = document.createElement("span");
      tagEl.className = "rll-tag";
      tagEl.textContent = String(spec.tag);
      topLeft.appendChild(tagEl);
    }

    const topRight = document.createElement("div");
    topRight.className = "rll-top-right";

    const switcher = document.createElement("select");
    switcher.className = "rll-switcher";
    switcher.setAttribute("aria-label", "切换交互实验");
    const entries = getCatalogEntries();
    for (let i = 0; i < entries.length; i++) {
      const entry = entries[i];
      const opt = document.createElement("option");
      opt.value = entry.id;
      const prefix = entry.chapter !== undefined && entry.chapter !== null ? "第 " + entry.chapter + " 章 · " : "";
      opt.textContent = prefix + stripTeXPlain(entry.title);
      if (entry.id === spec.id) opt.selected = true;
      switcher.appendChild(opt);
    }
    topRight.appendChild(switcher);

    if (spec.chapter !== undefined && spec.chapter !== null && spec.chapter !== "") {
      const lessonLink = document.createElement("a");
      lessonLink.className = "rll-lesson-link";
      lessonLink.href = "lesson.html?ch=" + padChapter(spec.chapter);
      lessonLink.textContent = "本章节拍页";
      topRight.appendChild(lessonLink);
    }

    const topFormulaBtn = document.createElement("button");
    topFormulaBtn.type = "button";
    topFormulaBtn.className = "rll-icon-btn";
    topFormulaBtn.textContent = "?";
    topFormulaBtn.setAttribute("aria-label", "显示或隐藏公式面板");
    topFormulaBtn.setAttribute("aria-pressed", "false");
    topFormulaBtn.title = "显示或隐藏公式面板";
    topFormulaBtn.disabled = true;
    topRight.appendChild(topFormulaBtn);

    topbar.appendChild(topLeft);
    topbar.appendChild(topRight);

    /* --- Main Stage --- */
    const stage = document.createElement("main");
    stage.className = "rll-stage";

    const canvas = document.createElement("canvas");
    canvas.className = "rll-canvas";
    const ctx = canvas.getContext("2d");

    const overlay = document.createElement("div");
    overlay.className = "rll-overlay";

    const metricsEl = document.createElement("div");
    metricsEl.className = "rll-metrics rll-is-hidden";
    metricsEl.setAttribute("aria-live", "polite");

    const formulaEl = document.createElement("div");
    formulaEl.className = "rll-formula rll-is-hidden";
    const formulaBody = document.createElement("div");
    formulaBody.className = "rll-formula-body";
    const formulaToggle = document.createElement("button");
    formulaToggle.type = "button";
    formulaToggle.className = "rll-formula-toggle";
    formulaToggle.textContent = "−";
    formulaToggle.setAttribute("aria-label", "折叠公式面板");
    formulaToggle.title = "折叠公式面板";
    formulaEl.appendChild(formulaBody);
    formulaEl.appendChild(formulaToggle);

    stage.appendChild(canvas);
    stage.appendChild(overlay);
    stage.appendChild(metricsEl);
    stage.appendChild(formulaEl);

    /* --- Bottom Slim Dock --- */
    const dock = document.createElement("footer");
    dock.className = "rll-dock";

    const controlsEl = document.createElement("div");
    controlsEl.className = "rll-controls";

    const hintEl = document.createElement("div");
    hintEl.className = "rll-hint rll-is-hidden";

    dock.appendChild(controlsEl);
    dock.appendChild(hintEl);

    root.appendChild(topbar);
    root.appendChild(stage);
    root.appendChild(dock);

    container.textContent = "";
    container.appendChild(root);

    if (typeof document !== "undefined") {
      const chPart = spec.chapter !== undefined && spec.chapter !== null ? " · 第 " + spec.chapter + " 章" : "";
      document.title = plainTitle + chPart + " · 强化学习交互实验台";
    }

    /* --- Reactive Store and Control Bindings --- */
    const controlSpecs = Array.isArray(spec.controls) ? spec.controls : [];
    const initialState = {};
    for (let i = 0; i < controlSpecs.length; i++) {
      const c = controlSpecs[i];
      if (!c || !c.id || c.type === "button") continue;
      if (c.type === "slider") {
        initialState[c.id] = c.default !== undefined ? Number(c.default) : Number(c.min || 0);
      } else if (c.type === "select") {
        const opts = normalizeOptions(c.options);
        initialState[c.id] = c.default !== undefined ? c.default : (opts.length > 0 ? opts[0].value : "");
      } else if (c.type === "toggle") {
        initialState[c.id] = Boolean(c.default);
      }
    }

    const controlUpdaters = new Map();
    let controller = null;
    let alive = true;

    function syncControlDom(k, v) {
      const updater = controlUpdaters.get(k);
      if (updater) updater(v);
    }

    const rawStore = global.RLSim && typeof global.RLSim.ReactiveStore === "function"
      ? global.RLSim.ReactiveStore(initialState, syncControlDom)
      : createFallbackStore(initialState, syncControlDom);

    rawStore.on("*", function (val, _prev, key) {
      if (!alive) return;
      if (controller && typeof controller.onParam === "function") {
        controller.onParam(key, val);
      }
    });

    const publicStore = {
      get: rawStore.get,
      set: rawStore.set,
      on: rawStore.on,
      all: rawStore.all
    };

    for (let i = 0; i < controlSpecs.length; i++) {
      const c = controlSpecs[i];
      if (!c || !c.id) continue;

      if (c.type === "slider") {
        const min = c.min !== undefined ? Number(c.min) : 0;
        const max = c.max !== undefined ? Number(c.max) : 1;
        const step = c.step !== undefined ? Number(c.step) : (max - min <= 2 ? 0.01 : 1);
        const fmt = typeof c.format === "function" ? c.format : function (v) { return defaultFormatNumber(v, step); };

        const wrap = document.createElement("div");
        wrap.className = "rll-ctrl rll-ctrl-slider";
        wrap.dataset.controlId = c.id;

        const head = document.createElement("div");
        head.className = "rll-slider-head";

        const labelEl = document.createElement("label");
        labelEl.className = "rll-ctrl-label";
        const inputId = "rll-ctrl-" + String(c.id).replace(/[^a-zA-Z0-9_-]/g, "_");
        labelEl.htmlFor = inputId;
        setTextOrInlineTeX(labelEl, c.label || c.id);

        const valEl = document.createElement("span");
        valEl.className = "rll-slider-val";

        head.appendChild(labelEl);
        head.appendChild(valEl);

        const input = document.createElement("input");
        input.type = "range";
        input.id = inputId;
        input.className = "rll-range";
        input.min = String(min);
        input.max = String(max);
        input.step = String(step);

        let lastText = null;
        let lastPct = null;
        function updateSlider(val) {
          const num = Number(val);
          const safe = Number.isFinite(num) ? num : min;
          if (Number(input.value) !== safe) {
            input.value = String(safe);
          }
          const span = max - min;
          const pct = span > 0 ? Math.max(0, Math.min(100, ((safe - min) / span) * 100)) : 0;
          const pctStr = pct.toFixed(2) + "%";
          if (pctStr !== lastPct) {
            input.style.setProperty("--pct", pctStr);
            lastPct = pctStr;
          }
          const txt = String(fmt(safe));
          if (txt !== lastText) {
            valEl.textContent = txt;
            lastText = txt;
          }
        }

        input.addEventListener("input", function () {
          rawStore.set(c.id, Number(input.value));
        });

        updateSlider(rawStore.get(c.id));
        controlUpdaters.set(c.id, updateSlider);

        wrap.appendChild(head);
        wrap.appendChild(input);
        controlsEl.appendChild(wrap);
      } else if (c.type === "select") {
        const opts = normalizeOptions(c.options);
        if (opts.length <= 5) {
          const wrap = document.createElement("div");
          wrap.className = "rll-ctrl rll-ctrl-seg";
          wrap.dataset.controlId = c.id;

          if (c.label) {
            const labelEl = document.createElement("span");
            labelEl.className = "rll-ctrl-label";
            setTextOrInlineTeX(labelEl, c.label);
            wrap.appendChild(labelEl);
          }

          const group = document.createElement("div");
          group.className = "rll-seg";
          group.setAttribute("role", "group");
          if (c.label) group.setAttribute("aria-label", stripTeXPlain(c.label));

          const btns = [];
          for (let j = 0; j < opts.length; j++) {
            const opt = opts[j];
            const btn = document.createElement("button");
            btn.type = "button";
            btn.className = "rll-seg-btn";
            setTextOrInlineTeX(btn, opt.label);
            btn.addEventListener("click", function () {
              rawStore.set(c.id, opt.value);
            });
            group.appendChild(btn);
            btns.push({ btn: btn, value: opt.value });
          }

          let lastActiveIdx = -1;
          function updateSeg(val) {
            let matchIdx = -1;
            for (let j = 0; j < btns.length; j++) {
              if (btns[j].value === val) {
                matchIdx = j;
                break;
              }
            }
            if (matchIdx === -1) {
              const sVal = String(val);
              for (let j = 0; j < btns.length; j++) {
                if (String(btns[j].value) === sVal) {
                  matchIdx = j;
                  break;
                }
              }
            }
            if (matchIdx === lastActiveIdx) return;
            lastActiveIdx = matchIdx;
            for (let j = 0; j < btns.length; j++) {
              const isAct = j === matchIdx;
              btns[j].btn.classList.toggle("is-active", isAct);
              btns[j].btn.setAttribute("aria-pressed", isAct ? "true" : "false");
            }
          }

          updateSeg(rawStore.get(c.id));
          controlUpdaters.set(c.id, updateSeg);

          wrap.appendChild(group);
          controlsEl.appendChild(wrap);
        } else {
          const wrap = document.createElement("div");
          wrap.className = "rll-ctrl rll-ctrl-dropdown";
          wrap.dataset.controlId = c.id;

          const selectId = "rll-ctrl-" + String(c.id).replace(/[^a-zA-Z0-9_-]/g, "_");
          if (c.label) {
            const labelEl = document.createElement("label");
            labelEl.className = "rll-ctrl-label";
            labelEl.htmlFor = selectId;
            setTextOrInlineTeX(labelEl, c.label);
            wrap.appendChild(labelEl);
          }

          const sel = document.createElement("select");
          sel.id = selectId;
          sel.className = "rll-select";
          for (let j = 0; j < opts.length; j++) {
            const optEl = document.createElement("option");
            optEl.value = String(j);
            optEl.textContent = stripTeXPlain(opts[j].label);
            sel.appendChild(optEl);
          }

          sel.addEventListener("change", function () {
            const idx = parseInt(sel.value, 10);
            if (idx >= 0 && idx < opts.length) {
              rawStore.set(c.id, opts[idx].value);
            }
          });

          function updateDropdown(val) {
            let matchIdx = opts.findIndex(function (o) { return o.value === val; });
            if (matchIdx === -1) {
              matchIdx = opts.findIndex(function (o) { return String(o.value) === String(val); });
            }
            if (matchIdx !== -1 && sel.selectedIndex !== matchIdx) {
              sel.selectedIndex = matchIdx;
            }
          }

          updateDropdown(rawStore.get(c.id));
          controlUpdaters.set(c.id, updateDropdown);

          wrap.appendChild(sel);
          controlsEl.appendChild(wrap);
        }
      } else if (c.type === "toggle") {
        const wrap = document.createElement("div");
        wrap.className = "rll-ctrl";
        wrap.dataset.controlId = c.id;

        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "rll-toggle";
        btn.setAttribute("role", "switch");

        const track = document.createElement("span");
        track.className = "rll-switch-track";
        const thumb = document.createElement("span");
        thumb.className = "rll-switch-thumb";
        track.appendChild(thumb);

        const textSpan = document.createElement("span");
        setTextOrInlineTeX(textSpan, c.label || c.id);

        btn.appendChild(track);
        btn.appendChild(textSpan);

        let lastOn = null;
        function updateToggle(val) {
          const on = Boolean(val);
          if (on === lastOn) return;
          lastOn = on;
          btn.classList.toggle("is-on", on);
          btn.setAttribute("aria-checked", on ? "true" : "false");
        }

        btn.addEventListener("click", function () {
          rawStore.set(c.id, !Boolean(rawStore.get(c.id)));
        });

        updateToggle(rawStore.get(c.id));
        controlUpdaters.set(c.id, updateToggle);

        wrap.appendChild(btn);
        controlsEl.appendChild(wrap);
      } else if (c.type === "button") {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "rll-btn";
        btn.dataset.controlId = c.id;
        if (c.tone && VALID_BTN_TONES.has(c.tone)) {
          btn.dataset.tone = c.tone;
        }
        setTextOrInlineTeX(btn, c.label || c.id);
        btn.addEventListener("click", function () {
          if (!alive) return;
          if (controller && typeof controller.onAction === "function") {
            controller.onAction(c.id);
          }
        });
        controlsEl.appendChild(btn);
      }
    }

    /* --- Retained-DOM HUD Helpers --- */
    const metricNodes = [];
    let metricsVisible = false;

    function setMetrics(items) {
      if (!alive) return;
      const list = Array.isArray(items) ? items : [];
      const count = list.length;

      if (count === 0) {
        if (metricsVisible) {
          metricsEl.classList.add("rll-is-hidden");
          metricsVisible = false;
        }
        while (metricNodes.length > 0) {
          const removed = metricNodes.pop();
          if (removed.el.parentNode) removed.el.parentNode.removeChild(removed.el);
        }
        return;
      }

      if (!metricsVisible) {
        metricsEl.classList.remove("rll-is-hidden");
        metricsVisible = true;
      }

      while (metricNodes.length < count) {
        const el = document.createElement("div");
        el.className = "rll-metric";
        const labelEl = document.createElement("span");
        labelEl.className = "rll-metric-label";
        const valueEl = document.createElement("span");
        valueEl.className = "rll-metric-value";
        el.appendChild(labelEl);
        el.appendChild(valueEl);
        metricsEl.appendChild(el);
        metricNodes.push({
          el: el,
          labelEl: labelEl,
          valueEl: valueEl,
          lastLabel: null,
          lastValue: null,
          lastTone: null
        });
      }

      while (metricNodes.length > count) {
        const removed = metricNodes.pop();
        if (removed.el.parentNode) removed.el.parentNode.removeChild(removed.el);
      }

      for (let i = 0; i < count; i++) {
        const item = list[i] || {};
        const node = metricNodes[i];
        const labelStr = String(item.label == null ? "" : item.label);
        const valueStr = String(item.value == null ? "" : item.value);
        const toneStr = item.tone && VALID_TONES.has(item.tone) ? item.tone : "";

        if (labelStr !== node.lastLabel) {
          setTextOrInlineTeX(node.labelEl, labelStr);
          node.lastLabel = labelStr;
        }
        if (valueStr !== node.lastValue) {
          node.valueEl.textContent = valueStr;
          node.lastValue = valueStr;
        }
        if (toneStr !== node.lastTone) {
          if (toneStr) {
            node.el.dataset.tone = toneStr;
          } else {
            delete node.el.dataset.tone;
          }
          node.lastTone = toneStr;
        }
      }
    }

    let lastFormula = null;
    let hasFormula = false;
    let formulaCollapsed = false;

    function syncFormulaChrome() {
      if (!hasFormula) {
        formulaEl.classList.add("rll-is-hidden");
        topFormulaBtn.disabled = true;
        topFormulaBtn.classList.remove("is-active");
        topFormulaBtn.setAttribute("aria-pressed", "false");
        return;
      }
      formulaEl.classList.remove("rll-is-hidden");
      formulaEl.classList.toggle("is-collapsed", formulaCollapsed);
      topFormulaBtn.disabled = false;
      topFormulaBtn.classList.toggle("is-active", !formulaCollapsed);
      topFormulaBtn.setAttribute("aria-pressed", formulaCollapsed ? "false" : "true");
      if (formulaCollapsed) {
        formulaToggle.textContent = "公式";
        formulaToggle.setAttribute("aria-label", "展开公式面板");
        formulaToggle.title = "展开公式面板";
      } else {
        formulaToggle.textContent = "−";
        formulaToggle.setAttribute("aria-label", "折叠公式面板");
        formulaToggle.title = "折叠公式面板";
      }
    }

    function setFormula(texStr) {
      if (!alive) return;
      const trimmed = String(texStr == null ? "" : texStr).trim();
      if (trimmed === lastFormula) return;
      lastFormula = trimmed;

      if (!trimmed) {
        hasFormula = false;
        syncFormulaChrome();
        return;
      }

      const cleaned = unwrapFormulaDelimiters(trimmed);
      formulaBody.innerHTML = renderTeX(cleaned, true);
      hasFormula = true;
      syncFormulaChrome();
    }

    function toggleFormula() {
      if (!hasFormula) return;
      formulaCollapsed = !formulaCollapsed;
      syncFormulaChrome();
    }

    formulaToggle.addEventListener("click", toggleFormula);
    topFormulaBtn.addEventListener("click", toggleFormula);

    let lastHint = null;
    function setHint(text) {
      if (!alive) return;
      const trimmed = String(text == null ? "" : text).trim();
      if (trimmed === lastHint) return;
      lastHint = trimmed;
      if (!trimmed) {
        hintEl.classList.add("rll-is-hidden");
        hintEl.textContent = "";
      } else {
        setTextOrInlineTeX(hintEl, trimmed);
        hintEl.classList.remove("rll-is-hidden");
      }
    }

    /* --- Host Object --- */
    const host = {
      canvas: canvas,
      ctx: ctx,
      overlay: overlay,
      store: publicStore,
      tex: renderTeX,
      inlineTex: renderInlineTeX,
      setFormula: setFormula,
      setMetrics: setMetrics,
      setMetric: setMetrics,
      setHint: setHint,
      P: PALETTE,
      sim: global.RLSim,
      width: 1,
      height: 1,
      dpr: 1
    };

    /* --- HiDPI Resize Handling --- */
    let prevW = 0;
    let prevH = 0;
    let prevDpr = 0;

    function syncSize(notify) {
      if (!alive) return false;
      const rect = stage.getBoundingClientRect();
      const cssW = Math.max(1, Math.round(rect.width));
      const cssH = Math.max(1, Math.round(rect.height));
      const dpr = Math.min(Math.max(global.devicePixelRatio || 1, 1), MAX_DPR);

      if (cssW === prevW && cssH === prevH && dpr === prevDpr) {
        return false;
      }
      prevW = cssW;
      prevH = cssH;
      prevDpr = dpr;

      canvas.width = Math.round(cssW * dpr);
      canvas.height = Math.round(cssH * dpr);
      if (ctx) ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      host.width = cssW;
      host.height = cssH;
      host.dpr = dpr;

      if (notify && controller) {
        if (typeof controller.resize === "function") {
          controller.resize(cssW, cssH, dpr);
        }
        if ((paused || hiddenPaused) && typeof controller.render === "function" && ctx) {
          ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
          controller.render(ctx, cssW, cssH);
        }
      }
      return true;
    }

    syncSize(false);

    if (spec.formula) setFormula(spec.formula);
    if (spec.hint) setHint(spec.hint);

    /* --- Mount User Controller --- */
    try {
      controller = typeof spec.mount === "function" ? (spec.mount(host) || {}) : {};
    } catch (err) {
      if (global.console && console.error) console.error(err);
      renderEmptyState(stage, "实验初始化失败（" + spec.id + "）", String(err && err.message ? err.message : err));
      controller = {};
    }

    if (controller && typeof controller.resize === "function") {
      try {
        controller.resize(host.width, host.height, host.dpr);
      } catch (err) {
        if (global.console && console.error) console.error(err);
      }
    }

    /* --- Pointer Forwarding (CSS pixels, setPointerCapture during drag) --- */
    let activePointerId = null;

    function emitPointer(type, ev) {
      if (!alive || !controller || typeof controller.onPointer !== "function") return;
      const rect = canvas.getBoundingClientRect();
      const x = ev.clientX - rect.left;
      const y = ev.clientY - rect.top;
      controller.onPointer(type, x, y, ev);
    }

    function onPointerDown(ev) {
      if (isEditableTarget(document.activeElement) && typeof document.activeElement.blur === "function") {
        document.activeElement.blur();
      }
      if (ev.button === 0 || ev.pointerType !== "mouse") {
        activePointerId = ev.pointerId;
        try {
          if (typeof canvas.setPointerCapture === "function") {
            canvas.setPointerCapture(ev.pointerId);
          }
        } catch (err) {
          // Ignore if synthetic event has no active pointer.
        }
      }
      emitPointer("down", ev);
    }

    function onPointerMove(ev) {
      if (activePointerId !== null && ev.pointerId !== activePointerId) return;
      emitPointer("move", ev);
    }

    function onPointerUp(ev) {
      if (activePointerId === ev.pointerId) {
        try {
          if (typeof canvas.hasPointerCapture === "function" && canvas.hasPointerCapture(ev.pointerId)) {
            canvas.releasePointerCapture(ev.pointerId);
          }
        } catch (err) {
          // Ignore release failures.
        }
        activePointerId = null;
      }
      emitPointer("up", ev);
    }

    function onPointerLeave(ev) {
      if (activePointerId !== null && ev.pointerId === activePointerId) return;
      emitPointer("leave", ev);
    }

    function onClick(ev) {
      emitPointer("click", ev);
    }

    canvas.addEventListener("pointerdown", onPointerDown);
    canvas.addEventListener("pointermove", onPointerMove);
    canvas.addEventListener("pointerup", onPointerUp);
    canvas.addEventListener("pointercancel", onPointerUp);
    canvas.addEventListener("pointerleave", onPointerLeave);
    canvas.addEventListener("click", onClick);

    /* --- Keyboard Forwarding --- */
    function handleKey(type, ev) {
      if (!alive) return;
      if (isEditableTarget(ev.target) || isEditableTarget(document.activeElement)) return;
      if (!ev.ctrlKey && !ev.metaKey && !ev.altKey && NAV_KEYS.has(ev.key)) {
        ev.preventDefault();
      }
      if (controller && typeof controller.onKey === "function") {
        controller.onKey(type, ev.key, ev);
      }
    }

    function onKeyDown(ev) { handleKey("down", ev); }
    function onKeyUp(ev) { handleKey("up", ev); }

    global.addEventListener("keydown", onKeyDown, { passive: false });
    global.addEventListener("keyup", onKeyUp, { passive: false });

    /* --- Lab Switcher --- */
    function onSwitchChange() {
      const nextId = switcher.value;
      if (!nextId || nextId === spec.id) return;
      mount(nextId, container, true);
    }
    switcher.addEventListener("change", onSwitchChange);

    /* --- ResizeObserver --- */
    let resizeObserver = null;
    function onWindowResize() {
      syncSize(true);
    }
    if (typeof global.ResizeObserver === "function") {
      resizeObserver = new global.ResizeObserver(function () {
        syncSize(true);
      });
      resizeObserver.observe(stage);
    }
    global.addEventListener("resize", onWindowResize);

    /* --- Animation Loop (dt clamped <= 0.05, clean pause/resume) --- */
    let rafId = 0;
    let lastTs = 0;
    let paused = false;
    let hiddenPaused = Boolean(document.hidden);

    function drawOnce() {
      if (!alive || !ctx || !controller || typeof controller.render !== "function") return;
      ctx.setTransform(host.dpr, 0, 0, host.dpr, 0, 0);
      controller.render(ctx, host.width, host.height);
    }

    function tick(ts) {
      rafId = 0;
      if (!alive || paused || hiddenPaused) return;

      const curDpr = Math.min(Math.max(global.devicePixelRatio || 1, 1), MAX_DPR);
      if (curDpr !== prevDpr) {
        syncSize(true);
      }

      const rawDt = lastTs > 0 ? (ts - lastTs) / 1000 : 0;
      lastTs = ts;
      const dt = rawDt < 0 ? 0 : rawDt > MAX_DT ? MAX_DT : rawDt;

      if (controller && typeof controller.update === "function") {
        controller.update(dt);
      }
      if (!alive) return;
      drawOnce();

      if (alive && !paused && !hiddenPaused) {
        rafId = global.requestAnimationFrame(tick);
      }
    }

    function startLoop() {
      if (!alive || paused || hiddenPaused || rafId !== 0) return;
      lastTs = 0;
      rafId = global.requestAnimationFrame(tick);
    }

    function stopLoop() {
      if (rafId !== 0) {
        global.cancelAnimationFrame(rafId);
        rafId = 0;
      }
      lastTs = 0;
    }

    function pause() {
      if (paused) return;
      paused = true;
      stopLoop();
    }

    function resume() {
      if (!paused) return;
      paused = false;
      startLoop();
    }

    function onVisibilityChange() {
      if (!alive) return;
      if (document.hidden) {
        hiddenPaused = true;
        stopLoop();
      } else {
        hiddenPaused = false;
        startLoop();
      }
    }
    document.addEventListener("visibilitychange", onVisibilityChange);

    // Paint initial frame synchronously, then start rAF loop.
    try {
      drawOnce();
    } catch (err) {
      if (global.console && console.error) console.error(err);
    }
    startLoop();

    function destroy() {
      if (!alive) return;
      alive = false;
      stopLoop();
      if (resizeObserver) {
        resizeObserver.disconnect();
        resizeObserver = null;
      }
      global.removeEventListener("resize", onWindowResize);
      global.removeEventListener("keydown", onKeyDown);
      global.removeEventListener("keyup", onKeyUp);
      document.removeEventListener("visibilitychange", onVisibilityChange);
      canvas.removeEventListener("pointerdown", onPointerDown);
      canvas.removeEventListener("pointermove", onPointerMove);
      canvas.removeEventListener("pointerup", onPointerUp);
      canvas.removeEventListener("pointercancel", onPointerUp);
      canvas.removeEventListener("pointerleave", onPointerLeave);
      canvas.removeEventListener("click", onClick);
      switcher.removeEventListener("change", onSwitchChange);
      formulaToggle.removeEventListener("click", toggleFormula);
      topFormulaBtn.removeEventListener("click", toggleFormula);

      if (controller && typeof controller.destroy === "function") {
        try {
          controller.destroy();
        } catch (err) {
          if (global.console && console.error) console.error(err);
        }
      }
      controller = null;
      controlUpdaters.clear();
      metricNodes.length = 0;
    }

    activeSession = {
      id: spec.id,
      spec: spec,
      host: host,
      container: container,
      pause: pause,
      resume: resume,
      isPaused: function () { return paused; },
      destroy: destroy
    };

    return activeSession;
  }

  /* ------------------------------------------------------------------------
     Public API (window.RLLab)
     ------------------------------------------------------------------------ */
  function register(spec) {
    if (!spec || typeof spec !== "object" || !spec.id) {
      throw new Error("RLLab.register requires a spec object with an id.");
    }
    registry.set(String(spec.id), spec);
    return spec;
  }

  function mount(idOrSpec, container, pushUrl) {
    const target = resolveContainer(container);
    if (idOrSpec && typeof idOrSpec === "object") {
      if (idOrSpec.id && !registry.has(idOrSpec.id)) {
        registry.set(String(idOrSpec.id), idOrSpec);
      }
      if (idOrSpec.id) updateUrlLabParam(String(idOrSpec.id), Boolean(pushUrl));
      return mountSpec(idOrSpec, target);
    }

    const id = String(idOrSpec || "");
    if (registry.has(id)) {
      updateUrlLabParam(id, Boolean(pushUrl));
      return mountSpec(registry.get(id), target);
    }

    const catalog = Array.isArray(global.RLLabCatalog) ? global.RLLabCatalog : [];
    const found = catalog.find(function (item) { return item && item.id === id; });
    if (found) {
      updateUrlLabParam(id, Boolean(pushUrl));
      loadCatalogScriptAndMount(found, target, Boolean(pushUrl));
      return null;
    }

    renderEmptyState(target, "未找到交互实验（" + id + "）", "请返回书架或选择下方已加载的实验。");
    return null;
  }

  function pickLabIdFromQuery() {
    let qs = null;
    try {
      qs = new URLSearchParams(global.location ? global.location.search : "");
    } catch (err) {
      qs = null;
    }

    const reqLab = qs ? (qs.get("lab") || "").trim() : "";
    if (reqLab && registry.has(reqLab)) return reqLab;

    const reqCh = qs ? (qs.get("ch") || "").trim() : "";
    if (reqCh) {
      const chNum = parseInt(reqCh.replace(/^ch/i, ""), 10);
      if (Number.isFinite(chNum)) {
        let matched = null;
        registry.forEach(function (spec, id) {
          if (matched === null && Number(spec.chapter) === chNum) matched = id;
        });
        if (matched) return matched;
      }
    }

    if (registry.has(DEFAULT_LAB_ID)) return DEFAULT_LAB_ID;

    const first = registry.keys().next();
    if (!first.done) return first.value;

    return reqLab || DEFAULT_LAB_ID;
  }

  function mountByQuery(container) {
    const target = resolveContainer(container);
    if (!globalPopstateBound && typeof global.addEventListener === "function") {
      globalPopstateBound = true;
      global.addEventListener("popstate", function () {
        const nextId = pickLabIdFromQuery();
        if (activeSession && activeSession.id === nextId) return;
        if (registry.has(nextId)) {
          mountSpec(registry.get(nextId), activeSession ? activeSession.container : target);
        }
      });
    }

    const id = pickLabIdFromQuery();
    if (registry.has(id)) {
      return mountSpec(registry.get(id), target);
    }

    renderEmptyState(
      target,
      "尚未加载可用的交互实验",
      "当前页面未检测到已注册的 v3.0 实验模块，请确认 labs 目录下的实验脚本已完成生成并刷新页面。"
    );
    return null;
  }

  function get(id) {
    return registry.get(String(id));
  }

  function list() {
    return Array.from(registry.values());
  }

  function current() {
    return activeSession ? activeSession.spec : null;
  }

  function pause() {
    if (activeSession) activeSession.pause();
  }

  function resume() {
    if (activeSession) activeSession.resume();
  }

  function isPaused() {
    return activeSession ? activeSession.isPaused() : false;
  }

  global.RLLab = Object.freeze({
    register: register,
    mount: mount,
    mountByQuery: mountByQuery,
    unmount: unmountActive,
    get: get,
    list: list,
    current: current,
    pause: pause,
    resume: resume,
    isPaused: isPaused,
    PALETTE: PALETTE
  });
})(typeof window !== "undefined" ? window : globalThis);
