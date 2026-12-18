/* ==========================================================================
   RL Simulation Core (window.RLSim)
   Zero-dependency numerical, stochastic, spectral, and reactive helpers
   for Interactive Lessons v3.0 living microworlds.
   ========================================================================== */
(function (global) {
  "use strict";

  /**
   * Deterministic 32-bit PRNG returning uniform floats in [0, 1).
   * @param {number} seed
   * @returns {function(): number}
   */
  function mulberry32(seed) {
    let a = seed >>> 0;
    return function next() {
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  /**
   * Standard normal sample N(0, 1) via Box-Muller transform.
   * @param {function(): number} [rng]
   * @returns {number}
   */
  function randn(rng) {
    const r = typeof rng === "function" ? rng : Math.random;
    let u1 = r();
    while (u1 <= 1e-12) {
      u1 = r();
    }
    const u2 = r();
    return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
  }

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function lerp(a, b, t) {
    return a + (b - a) * t;
  }

  function sigmoid(x) {
    if (x >= 0) {
      const z = Math.exp(-x);
      return 1 / (1 + z);
    }
    const z = Math.exp(x);
    return z / (1 + z);
  }

  function tanh(x) {
    if (typeof Math.tanh === "function") {
      return Math.tanh(x);
    }
    if (x > 20) return 1;
    if (x < -20) return -1;
    const e2 = Math.exp(2 * x);
    return (e2 - 1) / (e2 + 1);
  }

  /**
   * Cyclic Jacobi eigendecomposition for an n-by-n real symmetric matrix
   * stored in flat row-major order. Does not mutate the input matrix.
   * Returns eigenvalues sorted descending and corresponding orthonormal
   * eigenvectors stored as columns of the flat row-major n-by-n matrix
   * (eigenvector k has components vectors[row * n + k]).
   *
   * @param {ArrayLike<number>} A
   * @param {number} n
   * @param {number} [maxIter=60] Maximum number of cyclic sweeps.
   * @returns {{ values: Float64Array, vectors: Float64Array }}
   */
  function jacobiEigenSym(A, n, maxIter) {
    const dim = Math.max(0, n | 0);
    if (dim === 0) {
      return { values: new Float64Array(0), vectors: new Float64Array(0) };
    }
    if (dim === 1) {
      const val = Number.isFinite(A[0]) ? A[0] : 0;
      const values = new Float64Array(1);
      const vectors = new Float64Array(1);
      values[0] = val;
      vectors[0] = 1;
      return { values: values, vectors: vectors };
    }

    const sweeps = maxIter === undefined ? 60 : Math.max(1, maxIter | 0);
    const a = new Float64Array(dim * dim);
    const v = new Float64Array(dim * dim);
    let maxDiag = 0;
    let maxOffInit = 0;

    for (let i = 0; i < dim; i++) {
      const dii = Number.isFinite(A[i * dim + i]) ? A[i * dim + i] : 0;
      a[i * dim + i] = dii;
      v[i * dim + i] = 1;
      const ad = Math.abs(dii);
      if (ad > maxDiag) maxDiag = ad;
      for (let j = i + 1; j < dim; j++) {
        const aij = A[i * dim + j];
        const aji = A[j * dim + i];
        const sym = 0.5 * ((Number.isFinite(aij) ? aij : 0) + (Number.isFinite(aji) ? aji : 0));
        a[i * dim + j] = sym;
        a[j * dim + i] = sym;
        const ao = Math.abs(sym);
        if (ao > maxOffInit) maxOffInit = ao;
      }
    }

    const scale = Math.max(maxDiag, maxOffInit);
    const tol = scale * 1e-13;

    if (scale > 0 && maxOffInit > tol) {
      for (let sweep = 0; sweep < sweeps; sweep++) {
        let maxOff = 0;
        for (let p = 0; p < dim - 1; p++) {
          for (let q = p + 1; q < dim; q++) {
            const apq = a[p * dim + q];
            const absApq = Math.abs(apq);
            if (absApq > maxOff) maxOff = absApq;
            if (absApq <= tol) continue;

            const app = a[p * dim + p];
            const aqq = a[q * dim + q];
            const diff = aqq - app;
            let t;
            if (Math.abs(diff) + 1e16 * absApq === Math.abs(diff)) {
              t = apq / diff;
            } else {
              const tau = diff / (2 * apq);
              t = tau >= 0
                ? 1 / (tau + Math.sqrt(1 + tau * tau))
                : -1 / (-tau + Math.sqrt(1 + tau * tau));
            }
            const c = 1 / Math.sqrt(1 + t * t);
            const s = t * c;
            const h = t * apq;

            a[p * dim + p] = app - h;
            a[q * dim + q] = aqq + h;
            a[p * dim + q] = 0;
            a[q * dim + p] = 0;

            for (let r = 0; r < p; r++) {
              const arp = a[r * dim + p];
              const arq = a[r * dim + q];
              const nrp = c * arp - s * arq;
              const nrq = s * arp + c * arq;
              a[r * dim + p] = nrp;
              a[p * dim + r] = nrp;
              a[r * dim + q] = nrq;
              a[q * dim + r] = nrq;
            }
            for (let r = p + 1; r < q; r++) {
              const apr = a[p * dim + r];
              const arq = a[r * dim + q];
              const npr = c * apr - s * arq;
              const nrq = s * apr + c * arq;
              a[p * dim + r] = npr;
              a[r * dim + p] = npr;
              a[r * dim + q] = nrq;
              a[q * dim + r] = nrq;
            }
            for (let r = q + 1; r < dim; r++) {
              const apr = a[p * dim + r];
              const aqr = a[q * dim + r];
              const npr = c * apr - s * aqr;
              const nqr = s * apr + c * aqr;
              a[p * dim + r] = npr;
              a[r * dim + p] = npr;
              a[q * dim + r] = nqr;
              a[r * dim + q] = nqr;
            }

            for (let r = 0; r < dim; r++) {
              const vrp = v[r * dim + p];
              const vrq = v[r * dim + q];
              v[r * dim + p] = c * vrp - s * vrq;
              v[r * dim + q] = s * vrp + c * vrq;
            }
          }
        }
        if (maxOff <= tol) break;
      }
    }

    const order = new Array(dim);
    for (let i = 0; i < dim; i++) order[i] = i;
    order.sort(function (i, j) {
      return a[j * dim + j] - a[i * dim + i];
    });

    const values = new Float64Array(dim);
    const vectors = new Float64Array(dim * dim);
    for (let k = 0; k < dim; k++) {
      const srcCol = order[k];
      values[k] = a[srcCol * dim + srcCol];
      for (let r = 0; r < dim; r++) {
        vectors[r * dim + k] = v[r * dim + srcCol];
      }
    }

    return { values: values, vectors: vectors };
  }

  /**
   * Computes singular values (sorted descending) of a real rows-by-cols matrix
   * stored in flat row-major order (or a 2D array of rows) via the smaller Gram
   * matrix and cyclic Jacobi eigendecomposition, with scaling against overflow.
   *
   * @param {ArrayLike<number> | Array<ArrayLike<number>>} M
   * @param {number} rows
   * @param {number} cols
   * @returns {Float64Array}
   */
  function singularValues(M, rows, cols) {
    const rCount = Math.max(0, rows | 0);
    const cCount = Math.max(0, cols | 0);
    if (rCount === 0 || cCount === 0 || !M) {
      return new Float64Array(0);
    }

    const total = rCount * cCount;
    let flat;
    if (Array.isArray(M) && Array.isArray(M[0])) {
      flat = new Float64Array(total);
      for (let r = 0; r < rCount; r++) {
        const row = M[r];
        const base = r * cCount;
        for (let c = 0; c < cCount; c++) {
          const val = row ? row[c] : 0;
          flat[base + c] = Number.isFinite(val) ? val : 0;
        }
      }
    } else {
      flat = M;
    }

    let maxAbs = 0;
    for (let i = 0; i < total; i++) {
      const val = flat[i];
      if (!Number.isFinite(val)) continue;
      const av = Math.abs(val);
      if (av > maxAbs) maxAbs = av;
    }

    const kCount = Math.min(rCount, cCount);
    const sv = new Float64Array(kCount);
    if (maxAbs === 0) {
      return sv;
    }

    const invScale = 1 / maxAbs;
    const scaled = new Float64Array(total);
    for (let i = 0; i < total; i++) {
      const val = flat[i];
      scaled[i] = Number.isFinite(val) ? val * invScale : 0;
    }

    const gram = new Float64Array(kCount * kCount);
    if (rCount <= cCount) {
      for (let i = 0; i < rCount; i++) {
        const bi = i * cCount;
        for (let j = i; j < rCount; j++) {
          const bj = j * cCount;
          let sum = 0;
          for (let k = 0; k < cCount; k++) {
            sum += scaled[bi + k] * scaled[bj + k];
          }
          gram[i * rCount + j] = sum;
          gram[j * rCount + i] = sum;
        }
      }
    } else {
      for (let i = 0; i < cCount; i++) {
        for (let j = i; j < cCount; j++) {
          let sum = 0;
          for (let k = 0; k < rCount; k++) {
            const bk = k * cCount;
            sum += scaled[bk + i] * scaled[bk + j];
          }
          gram[i * cCount + j] = sum;
          gram[j * cCount + i] = sum;
        }
      }
    }

    const eig = jacobiEigenSym(gram, kCount, 60);
    for (let i = 0; i < kCount; i++) {
      const ev = eig.values[i];
      sv[i] = ev > 0 ? Math.sqrt(ev) * maxAbs : 0;
    }
    return sv;
  }

  /**
   * Threshold effective rank srank_delta(Phi): smallest k >= 1 such that the
   * top-k singular values capture at least (1 - delta) of the nuclear norm.
   * Returns 0 for empty or all-zero singular-value spectra.
   *
   * @param {ArrayLike<number>} sv
   * @param {number} [delta=0.05]
   * @returns {number}
   */
  function effectiveRank(sv, delta) {
    if (!sv || sv.length === 0) return 0;
    const n = sv.length;
    const d = delta === undefined ? 0.05 : clamp(delta, 0, 1);

    let sorted = true;
    let total = 0;
    for (let i = 0; i < n; i++) {
      const val = Number.isFinite(sv[i]) && sv[i] > 0 ? sv[i] : 0;
      total += val;
      if (i > 0) {
        const prev = Number.isFinite(sv[i - 1]) && sv[i - 1] > 0 ? sv[i - 1] : 0;
        if (val > prev) sorted = false;
      }
    }
    if (total <= 1e-12) return 0;

    let vals = sv;
    if (!sorted) {
      vals = new Float64Array(n);
      for (let i = 0; i < n; i++) {
        vals[i] = Number.isFinite(sv[i]) && sv[i] > 0 ? sv[i] : 0;
      }
      vals.sort(function (a, b) {
        return b - a;
      });
    }

    const target = (1 - d) * total * (1 - 1e-12);
    let acc = 0;
    for (let i = 0; i < n; i++) {
      const val = Number.isFinite(vals[i]) && vals[i] > 0 ? vals[i] : 0;
      acc += val;
      if (acc >= target) return i + 1;
    }
    return n;
  }

  /**
   * Minimal reactive key-value store supporting callable and `new` invocation.
   * Optional `onSync` fires on every value change (including `silent = true`)
   * so UI controls stay synchronized without re-triggering user listeners.
   *
   * @param {Record<string, any>} [initial]
   * @param {function(string, any, any): void} [onSync]
   */
  function ReactiveStore(initial, onSync) {
    const state = Object.assign({}, initial || {});
    const listeners = new Map();
    const syncListeners = [];
    if (typeof onSync === "function") {
      syncListeners.push(onSync);
    }

    function get(k) {
      return state[k];
    }

    function set(k, v, silent) {
      const prev = state[k];
      if (Object.is(prev, v)) return;
      state[k] = v;

      for (let i = 0; i < syncListeners.length; i++) {
        try {
          syncListeners[i](k, v, prev);
        } catch (err) {
          if (global.console && console.error) console.error(err);
        }
      }

      if (silent) return;

      const bucket = listeners.get(k);
      if (bucket && bucket.size > 0) {
        bucket.forEach(function (fn) {
          try {
            fn(v, prev, k);
          } catch (err) {
            if (global.console && console.error) console.error(err);
          }
        });
      }

      const wild = listeners.get("*");
      if (wild && wild.size > 0) {
        wild.forEach(function (fn) {
          try {
            fn(v, prev, k);
          } catch (err) {
            if (global.console && console.error) console.error(err);
          }
        });
      }
    }

    function on(k, fn) {
      if (typeof fn !== "function") {
        return function noop() {};
      }
      let bucket = listeners.get(k);
      if (!bucket) {
        bucket = new Set();
        listeners.set(k, bucket);
      }
      bucket.add(fn);
      return function unsubscribe() {
        bucket.delete(fn);
        if (bucket.size === 0) listeners.delete(k);
      };
    }

    function all() {
      return Object.assign({}, state);
    }

    function _onSync(fn) {
      if (typeof fn !== "function") {
        return function noop() {};
      }
      syncListeners.push(fn);
      return function unsubscribeSync() {
        const idx = syncListeners.indexOf(fn);
        if (idx !== -1) syncListeners.splice(idx, 1);
      };
    }

    return {
      get: get,
      set: set,
      on: on,
      all: all,
      _onSync: _onSync
    };
  }

  global.RLSim = Object.freeze({
    mulberry32: mulberry32,
    randn: randn,
    clamp: clamp,
    lerp: lerp,
    sigmoid: sigmoid,
    tanh: tanh,
    jacobiEigenSym: jacobiEigenSym,
    singularValues: singularValues,
    effectiveRank: effectiveRank,
    ReactiveStore: ReactiveStore
  });
})(typeof window !== "undefined" ? window : globalThis);
