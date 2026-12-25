/* Self-hosted PDF.js vector renderer for rl-course slides & textbook figures.
 * Renders vector pages directly from per-chapter slide PDFs and per-chapter figure-atlas PDFs
 * onto Retina-scaled <canvas> elements with synchronous single-request LRU document caching,
 * offscreen double-buffering, cancellation safety, offscreen memory eviction (CLS = 0),
 * 3x vector lightbox + PNG export, and zero external CDN dependencies.
 */
const MAX_DOCS = 6;
const MAX_CANVAS_DIM = 4096;

let pdfjsPromise = null;
const docCache = new Map();       // url -> { promise, doc, lastUsed }
const activeTasks = new WeakMap(); // canvas -> { task, token }
let nextToken = 1;

async function getPdfJs() {
  if (!pdfjsPromise) {
    const modUrl = new URL('./pdf.min.mjs', import.meta.url).href;
    const workerUrl = new URL('./pdf.worker.min.mjs', import.meta.url).href;
    pdfjsPromise = import(modUrl).then((lib) => {
      if (lib.GlobalWorkerOptions) {
        lib.GlobalWorkerOptions.workerSrc = workerUrl;
      }
      return lib;
    });
  }
  return pdfjsPromise;
}

export function readPdfMap() {
  if (window.SLIDE_PDF_MAP) return window.SLIDE_PDF_MAP;
  const el = document.getElementById('slide-pdf-map');
  if (!el) return null;
  try {
    const parsed = JSON.parse(el.textContent);
    window.SLIDE_PDF_MAP = parsed;
    return parsed;
  } catch {
    return null;
  }
}

export function resolveSlidePdf(map, globalPage) {
  const n = Number(globalPage);
  if (!map || !Number.isFinite(n) || n < 1) return null;
  const base = map.base || '';
  const chapters = map.chapters || [];
  for (let i = 0; i < chapters.length; i++) {
    const ch = chapters[i];
    if (ch.aligned && ch.pdf && n >= ch.start && n <= ch.end) {
      return {
        url: new URL(base + ch.pdf, location.href).href,
        localPage: n - ch.start + 1,
        isCourse: false,
      };
    }
  }
  if (map.coursePdf) {
    return {
      url: new URL(base + map.coursePdf, location.href).href,
      localPage: n,
      isCourse: true,
    };
  }
  return null;
}

function evictOldDocs(keepUrl) {
  if (docCache.size <= MAX_DOCS) return;
  const entries = [...docCache.entries()]
    .filter(([u]) => u !== keepUrl)
    .sort((a, b) => a[1].lastUsed - b[1].lastUsed);
  while (docCache.size > MAX_DOCS && entries.length) {
    const [url, entry] = entries.shift();
    docCache.delete(url);
    if (entry.doc) {
      try { entry.doc.destroy(); } catch {}
    } else if (entry.promise) {
      entry.promise.then((d) => { try { d.destroy(); } catch {} }).catch(() => {});
    }
  }
}

function openDoc(url, isCourse = false) {
  const cached = docCache.get(url);
  if (cached) {
    cached.lastUsed = performance.now();
    return cached.promise;
  }
  const entry = { promise: null, doc: null, lastUsed: performance.now() };
  // Register synchronously before awaiting getPdfJs() so concurrent callers share 1 single HTTP fetch!
  entry.promise = getPdfJs().then((pdfjs) => {
    const cMapUrl = new URL('./cmaps/', import.meta.url).href;
    const opts = {
      url,
      cMapUrl,
      cMapPacked: true,
      isEvalSupported: false,
      useSystemFonts: false,
    };
    if (isCourse) {
      opts.disableRange = false;
      opts.disableStream = false;
      opts.disableAutoFetch = true;
      opts.rangeChunkSize = 65536;
    } else {
      opts.disableRange = true;
      opts.disableStream = true;
    }
    return pdfjs.getDocument(opts).promise;
  }).then((doc) => {
    entry.doc = doc;
    entry.lastUsed = performance.now();
    return doc;
  }).catch((err) => {
    docCache.delete(url);
    throw err;
  });
  docCache.set(url, entry);
  evictOldDocs(url);
  return entry.promise;
}

export function cancelCanvasRender(canvas) {
  const prev = activeTasks.get(canvas);
  if (prev && prev.task) {
    try { prev.task.cancel(); } catch {}
  }
  activeTasks.delete(canvas);
}

/**
 * Core vector page renderer: renders (url, localPage) onto `canvas` at crisp Retina DPR
 * using offscreen double-buffering and cancellation safety.
 */
export async function renderPdfPageToCanvas(canvas, url, localPage, opts = {}) {
  const pageNum = Number(localPage);
  if (!canvas || !url || !Number.isFinite(pageNum) || pageNum < 1) return false;
  const absUrl = new URL(url, location.href).href;
  const cacheKey = opts.cacheKey != null ? String(opts.cacheKey) : `${absUrl}#${pageNum}`;

  const token = nextToken++;
  const prev = activeTasks.get(canvas);
  if (prev && prev.task) {
    try { prev.task.cancel(); } catch {}
  }
  const state = { task: null, token };
  activeTasks.set(canvas, state);

  const dpr = Math.min(window.devicePixelRatio || 1, opts.maxDpr || 3);
  const cssW = Math.max(64, opts.cssWidth || canvas.clientWidth || canvas.parentElement?.clientWidth || 720);
  const zoom = Math.max(0.5, opts.zoom || 1);
  let targetPxW = Math.round(cssW * dpr * zoom);
  if (targetPxW > MAX_CANVAS_DIM) targetPxW = MAX_CANVAS_DIM;

  if (
    !opts.force &&
    canvas.dataset.renderedKey === cacheKey &&
    Number(canvas.dataset.renderedPxW || 0) >= targetPxW - 4 &&
    canvas.width > 0
  ) {
    return true;
  }

  let doc;
  try {
    doc = await openDoc(absUrl, Boolean(opts.isCourse));
  } catch (err) {
    if (activeTasks.get(canvas)?.token === token) {
      activeTasks.delete(canvas);
      canvas.dataset.renderError = String(err?.message || err);
    }
    throw err;
  }
  if (activeTasks.get(canvas)?.token !== token) return false;

  const page = await doc.getPage(pageNum);
  if (activeTasks.get(canvas)?.token !== token) return false;

  const baseVp = page.getViewport({ scale: 1 });
  // Always sync canvas aspect-ratio to the actual rendered PDF page to guarantee zero distortion
  if (canvas.classList.contains('vec-fig-canvas') && baseVp.width > 0 && baseVp.height > 0) {
    canvas.style.aspectRatio = `${baseVp.width} / ${baseVp.height}`;
  }
  let scale = targetPxW / baseVp.width;
  if (baseVp.height * scale > MAX_CANVAS_DIM) {
    scale = MAX_CANVAS_DIM / baseVp.height;
  }
  const viewport = page.getViewport({ scale });
  const pw = Math.max(1, Math.round(viewport.width));
  const ph = Math.max(1, Math.round(viewport.height));

  const scratch = document.createElement('canvas');
  scratch.width = pw;
  scratch.height = ph;
  const sctx = scratch.getContext('2d', { alpha: false });
  sctx.fillStyle = '#ffffff';
  sctx.fillRect(0, 0, pw, ph);

  const renderTask = page.render({
    canvasContext: sctx,
    viewport,
    intent: 'display',
    background: '#ffffff',
  });
  state.task = renderTask;

  try {
    await renderTask.promise;
  } catch (err) {
    if (err && (err.name === 'RenderingCancelledException' || String(err).includes('RenderingCancelled'))) {
      return false;
    }
    throw err;
  } finally {
    if (activeTasks.get(canvas)?.token === token) {
      activeTasks.delete(canvas);
    }
  }

  if (canvas.width !== pw || canvas.height !== ph) {
    canvas.width = pw;
    canvas.height = ph;
  }
  const ctx = canvas.getContext('2d', { alpha: false });
  ctx.drawImage(scratch, 0, 0);
  canvas.dataset.renderedKey = cacheKey;
  if (opts.globalPage != null) canvas.dataset.renderedPage = String(opts.globalPage);
  canvas.dataset.renderedPxW = String(pw);
  delete canvas.dataset.renderError;
  return true;
}

export async function renderSlideToCanvas(canvas, map, globalPage, opts = {}) {
  const target = resolveSlidePdf(map, globalPage);
  if (!canvas || !target) return false;
  return renderPdfPageToCanvas(canvas, target.url, target.localPage, {
    ...opts,
    isCourse: target.isCourse,
    cacheKey: `slide:${globalPage}`,
    globalPage,
  });
}

export function prefetchSlide(map, globalPage) {
  const target = resolveSlidePdf(map, globalPage);
  if (!target) return;
  openDoc(target.url, target.isCourse)
    .then((doc) => doc.getPage(target.localPage))
    .catch(() => {});
}

// ============================================================================
// Reading-draft Vector Figure Engine (dual IntersectionObserver + 3x Lightbox)
// ============================================================================
let vecRenderIO = null;
let vecEvictIO = null;
let vecGlobalsBound = false;
let vecLightbox = null;
let vecLightboxState = null;

function captionForFigure(el) {
  const fig = el.closest('figure');
  const cap = fig?.querySelector('figcaption');
  if (cap) {
    const clone = cap.cloneNode(true);
    clone.querySelectorAll('.katex-mathml').forEach((n) => n.remove());
    return (clone.textContent || '').replace(/\s+/g, ' ').trim();
  }
  return el.getAttribute('aria-label') || '矢量插图';
}

function ensureLightbox() {
  if (vecLightbox && document.body.contains(vecLightbox)) return vecLightbox;
  const dlg = document.createElement('dialog');
  dlg.id = 'vec-lightbox';
  dlg.className = 'vec-lightbox';
  dlg.setAttribute('aria-label', '矢量插图放大查看');
  dlg.innerHTML =
    '<div class="vec-lb-bar">' +
      '<span class="vec-lb-title"></span>' +
      '<label class="vec-lb-zoom-lbl">倍率 <select class="vec-lb-scale" aria-label="放大倍率">' +
        '<option value="1.5">1.5×</option><option value="2">2×</option><option value="3" selected>3×</option>' +
      '</select></label>' +
      '<button type="button" class="vec-lb-dl">下载高清 PNG</button>' +
      '<button type="button" class="vec-lb-close" autofocus>关闭</button>' +
    '</div>' +
    '<div class="vec-lb-body"><div class="vec-lb-stage"><canvas class="vec-lb-canvas"></canvas></div></div>';
  document.body.appendChild(dlg);

  const scaleSel = dlg.querySelector('.vec-lb-scale');
  const dlBtn = dlg.querySelector('.vec-lb-dl');
  const closeBtn = dlg.querySelector('.vec-lb-close');
  const canvas = dlg.querySelector('.vec-lb-canvas');

  const drawLightbox = () => {
    if (!vecLightboxState || !dlg.open) return;
    const { pdf, page, wPt } = vecLightboxState;
    const scale = Number(scaleSel.value) || 3;
    const baseW = Math.min(Math.max(wPt * 1.6, 560), 1100);
    const stage = dlg.querySelector('.vec-lb-stage');
    const cssW = Math.round(baseW * (scale / 2));
    stage.style.width = cssW + 'px';
    canvas.style.width = '100%';
    canvas.style.height = 'auto';
    renderPdfPageToCanvas(canvas, pdf, page, {
      cssWidth: Math.round(baseW),
      zoom: scale,
      maxDpr: 2,
      force: true,
      cacheKey: `lb:${pdf}#${page}@${scale}`,
    }).catch((err) => console.error('lightbox render error:', err));
  };

  scaleSel.addEventListener('change', drawLightbox);
  closeBtn.addEventListener('click', () => dlg.close());
  dlg.addEventListener('click', (e) => {
    if (e.target === dlg) dlg.close();
  });
  dlBtn.addEventListener('click', () => {
    if (!vecLightboxState || !canvas.width) return;
    const baseName = (vecLightboxState.pdf.split('/').pop() || 'figure').replace(/\.pdf$/i, '');
    const filename = `${baseName}-fig-${vecLightboxState.page}.png`;
    canvas.toBlob((blob) => {
      if (!blob) return;
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      setTimeout(() => {
        URL.revokeObjectURL(a.href);
        a.remove();
      }, 1500);
    }, 'image/png');
  });

  dlg._drawLightbox = drawLightbox;
  vecLightbox = dlg;
  return dlg;
}

export function openVectorLightbox(el) {
  const pdf = el?.dataset?.figPdf;
  const page = Number(el?.dataset?.figPage);
  if (!pdf || !page) return;
  const dlg = ensureLightbox();
  const titleEl = dlg.querySelector('.vec-lb-title');
  const scaleSel = dlg.querySelector('.vec-lb-scale');
  scaleSel.value = '3';
  const cap = captionForFigure(el);
  titleEl.textContent = cap.length > 96 ? cap.slice(0, 96) + '…' : cap;
  titleEl.title = cap;
  vecLightboxState = {
    pdf,
    page,
    wPt: Number(el.dataset.figW) || 360,
    hPt: Number(el.dataset.figH) || 200,
  };
  if (!dlg.open) dlg.showModal();
  const body = dlg.querySelector('.vec-lb-body');
  if (body) body.scrollTo(0, 0);
  dlg._drawLightbox();
}

function renderVecFig(el, force = false) {
  const canvas = el.querySelector('.vec-fig-canvas');
  const pdf = el.dataset.figPdf;
  const page = Number(el.dataset.figPage);
  if (!canvas || !pdf || !page) return;
  const cssW = Math.max(120, Math.round(canvas.clientWidth || Math.max(0, (el.clientWidth || 0) - 28) || Number(el.dataset.figW) * 2.0 || 680));
  el.classList.add('vec-loading');
  renderPdfPageToCanvas(canvas, pdf, page, {
    cssWidth: cssW,
    maxDpr: 3,
    force,
    cacheKey: `fig:${pdf}#${page}`,
  }).then((ok) => {
    el.classList.remove('vec-loading');
    if (ok) {
      el.dataset.rendered = '1';
      el.dataset.renderedCssW = String(cssW);
    }
  }).catch((err) => {
    el.classList.remove('vec-loading');
    console.error('vector figure render error:', pdf, page, err);
  });
}

function evictVecFig(el) {
  const canvas = el.querySelector('.vec-fig-canvas');
  if (!canvas) return;
  cancelCanvasRender(canvas);
  if (canvas.width || canvas.height) {
    canvas.width = 0;
    canvas.height = 0;
  }
  delete canvas.dataset.renderedKey;
  delete canvas.dataset.renderedPxW;
  delete el.dataset.rendered;
  delete el.dataset.renderedCssW;
}

function bindVecGlobals() {
  if (vecGlobalsBound) return;
  vecGlobalsBound = true;

  vecRenderIO = new IntersectionObserver((entries) => {
    for (const e of entries) {
      if (e.isIntersecting) {
        renderVecFig(e.target, false);
      }
    }
  }, { rootMargin: '700px 0px' });

  vecEvictIO = new IntersectionObserver((entries) => {
    for (const e of entries) {
      if (!e.isIntersecting && e.target.dataset.rendered === '1') {
        evictVecFig(e.target);
      }
    }
  }, { rootMargin: '2600px 0px' });

  let rzTimer = 0;
  window.addEventListener('resize', () => {
    clearTimeout(rzTimer);
    rzTimer = setTimeout(() => {
      document.querySelectorAll('.vec-fig[data-rendered="1"]').forEach((el) => {
        const prevW = Number(el.dataset.renderedCssW || 0);
        const cv = el.querySelector('.vec-fig-canvas');
        const curW = Math.round((cv && cv.clientWidth) || el.clientWidth || 0);
        if (curW > 64 && Math.abs(curW - prevW) > 16) {
          renderVecFig(el, true);
        }
      });
    }, 180);
  }, { passive: true });

  window.addEventListener('beforeprint', () => {
    document.querySelectorAll('.vec-fig').forEach((el) => {
      if (el.dataset.rendered !== '1') renderVecFig(el, false);
    });
  });
}

export function initVectorFigures(rootEl = document) {
  const scope = rootEl && typeof rootEl.querySelectorAll === 'function' ? rootEl : document;
  const nodes = scope.querySelectorAll('.vec-fig[data-fig-pdf]');
  if (!nodes.length) return 0;
  bindVecGlobals();
  let added = 0;
  nodes.forEach((el) => {
    if (el.dataset.vecInit === '1') return;
    el.dataset.vecInit = '1';
    const cv = el.querySelector('.vec-fig-canvas');
    if (cv && el.dataset.rendered !== '1') {
      cv.width = 0;
      cv.height = 0;
    }
    added++;
    const btn = el.querySelector('.vec-fig-zoom');
    el.addEventListener('click', (ev) => {
      ev.preventDefault();
      openVectorLightbox(el);
    });
    if (btn) {
      btn.addEventListener('click', (ev) => {
        ev.preventDefault();
        ev.stopPropagation();
        openVectorLightbox(el);
      });
    }
    vecRenderIO.observe(el);
    vecEvictIO.observe(el);
  });
  return added;
}
