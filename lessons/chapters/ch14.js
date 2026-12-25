/* ==========================================================================
   Chapter 14: 具身操作、安全控制与物理操作边界
   v2.1 Interactive Lesson — Guided Micro-Steps & Offline KaTeX
   ========================================================================== */
(function () {
  "use strict";

  /* ---------- Utility Helpers ---------- */
  function clampVal(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }

  function syncDockToggle(groupIdx, optionIdx) {
    if (typeof document === "undefined") return;
    const dock = document.getElementById("rlm-dock");
    if (!dock || !dock.querySelectorAll) return;
    const groups = dock.querySelectorAll(".rlm-seg-group");
    const seg = groups[groupIdx];
    if (!seg || !seg.querySelectorAll) return;
    const btns = seg.querySelectorAll(".rlm-seg-btn");
    btns.forEach((b, i) => {
      if (b.classList) b.classList.toggle("active", i === optionIdx);
    });
  }

  function syncDockSlider(sliderIdx, value, formatted) {
    if (typeof document === "undefined") return;
    const dock = document.getElementById("rlm-dock");
    if (!dock || !dock.querySelectorAll) return;
    const inputs = dock.querySelectorAll('input[type="range"]');
    const inp = inputs[sliderIdx];
    if (!inp) return;
    inp.value = String(value);
    const parent = inp.parentElement;
    const valEl = parent && parent.querySelector ? parent.querySelector(".rlm-ctrl-val") : null;
    if (valEl) valEl.textContent = formatted !== undefined ? formatted : Number(value).toFixed(2);
  }

  function drawRichPill(parent, S, {
    x, y, w = 160, h = 28, text = "", color, bg, fontSize = 13,
    anchor = "start", weight = 700, dashed = false, opacity = 1
  }) {
    const rx = anchor === "middle" ? x - w / 2 : anchor === "end" ? x - w : x;
    const g = S.el("g", { opacity });
    g.appendChild(S.el("rect", {
      x: rx, y: y - h / 2, width: w, height: h, rx: h / 2,
      fill: bg, stroke: color, "stroke-opacity": 0.48, "stroke-width": 1.4,
      "stroke-dasharray": dashed ? "5 3" : undefined
    }));
    S.richText(g, {
      x: rx + 6, y: y - fontSize * 0.72, w: Math.max(20, w - 12), h: h - 2,
      text, fontSize, color, align: "center", weight, lineHeight: 1.2
    });
    parent.appendChild(g);
    return { g, x: rx, w };
  }

  function drawKaTeXMeter(parent, S, {
    x, y, w, label, valueTex, valueColor, frac, color,
    threshFrac, threshLabel, subLeft, subRight, highlight = false
  }) {
    const P = S.P;
    const g = S.el("g");
    if (highlight) {
      g.appendChild(S.el("rect", {
        x: x - 10, y: y - 6, width: w + 20, height: 78, rx: 10,
        fill: "#FFFBEB", "fill-opacity": 0.55, stroke: color, "stroke-width": 1.6, "stroke-dasharray": "5 3"
      }));
    }
    S.richText(g, {
      x, y: y - 1, w: w * 0.74, h: 26,
      text: label, fontSize: 14, color: P.navy, align: "left", weight: 700, lineHeight: 1.25
    });
    S.tex(g, {
      x: x + w * 0.72, y: y - 4, w: w * 0.28, h: 28,
      tex: valueTex, fontSize: 15, color: valueColor || color, align: "right"
    });

    const barY = y + 27, barH = 14;
    g.appendChild(S.el("rect", {
      x, y: barY, width: w, height: barH, rx: 7, fill: "#E2E8F0"
    }));
    const fillW = Math.max(4, w * S.clamp(frac, 0, 1));
    g.appendChild(S.el("rect", {
      x, y: barY, width: fillW, height: barH, rx: 7, fill: color
    }));

    if (threshFrac !== undefined) {
      const tx = x + w * S.clamp(threshFrac, 0.05, 0.95);
      g.appendChild(S.el("line", {
        x1: tx, y1: barY - 4, x2: tx, y2: barY + barH + 4,
        stroke: P.navy, "stroke-width": 2, "stroke-dasharray": "3 2"
      }));
      if (threshLabel) {
        S.richText(g, {
          x: S.clamp(tx - 72, x, x + w - 144), y: barY + barH + 4, w: 144, h: 22,
          text: threshLabel, fontSize: 11.8, color: P.slate, align: "center", weight: 700, lineHeight: 1.2
        });
      }
    }
    if (subLeft) {
      S.richText(g, {
        x, y: barY + barH + 4, w: w * 0.45, h: 22,
        text: subLeft, fontSize: 11.8, color: P.subtle, align: "left", weight: 600, lineHeight: 1.2
      });
    }
    if (subRight) {
      S.richText(g, {
        x: x + w * 0.55, y: barY + barH + 4, w: w * 0.45, h: 22,
        text: subRight, fontSize: 11.8, color: P.subtle, align: "right", weight: 600, lineHeight: 1.2
      });
    }
    parent.appendChild(g);
    return g;
  }

  function drawMathSparkline(parent, S, {
    x, y, w, h, data = [], yMin = 0, yMax = 120, color, refLine, refColor, refTex, title
  }) {
    const P = S.P;
    const g = S.el("g");
    g.appendChild(S.el("rect", {
      x, y, width: w, height: h, rx: 9, fill: "#F8FAFC", stroke: "#E2E8F0", "stroke-width": 1.2
    }));
    if (title) {
      S.richText(g, {
        x: x + 12, y: y + 7, w: w - 24, h: 24,
        text: title, fontSize: 13, color: P.navy, align: "left", weight: 700, lineHeight: 1.2
      });
    }
    const padT = title ? 34 : 12, padB = 14, padL = 14, padR = 14;
    const pw = w - padL - padR, ph = h - padT - padB;
    const span = Math.max(1e-6, yMax - yMin);
    const sy = v => y + padT + ph - S.clamp((v - yMin) / span, 0, 1) * ph;

    if (refLine !== undefined) {
      const ry = sy(refLine);
      g.appendChild(S.el("line", {
        x1: x + padL, y1: ry, x2: x + padL + pw, y2: ry,
        stroke: refColor || P.gold, "stroke-width": 1.5, "stroke-dasharray": "5 4"
      }));
      if (refTex) {
        S.mathLabel(g, {
          x: x + padL + pw - 2, y: ry - 11, tex: refTex,
          size: 11.5, color: refColor || P.gold, anchor: "end", w: 72, h: 22
        });
      }
    }
    if (data.length >= 2) {
      const pts = data.map((v, i) => [x + padL + (i / (data.length - 1)) * pw, sy(v)]);
      const d = pts.map((pt, i) => `${i === 0 ? "M" : "L"} ${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`).join(" ");
      g.appendChild(S.el("path", {
        d, fill: "none", stroke: color || P.brand, "stroke-width": 2.5, "stroke-linecap": "round"
      }));
      const last = pts[pts.length - 1];
      g.appendChild(S.el("circle", { cx: last[0], cy: last[1], r: 4, fill: color || P.brand }));
    }
    parent.appendChild(g);
    return g;
  }

  function drawSpotlightFrame(parent, S, { x, y, w, h, color, rx = 10, pulse = 0 }) {
    const g = S.el("g");
    g.appendChild(S.el("rect", {
      x, y, width: w, height: h, rx,
      fill: color, "fill-opacity": 0.05 + 0.03 * Math.sin(pulse * 2.4),
      stroke: color, "stroke-width": 2.2, "stroke-dasharray": "7 4"
    }));
    parent.appendChild(g);
    return g;
  }

  /* ==========================================================================
     BEAT 1: 刚性位置伺服的楔紧机理与阻抗柔顺控制
     ========================================================================== */
  const B1 = {
    holeCx: 486,
    mmScale: 22,
    pegHalfW: 54,
    pegH: 142,
    holeTopY: 538,
    chamferH: 38,
    chamferW: 48,
    boreFloorY: 688,
    blockLeft: 96,
    blockRight: 876,
    blockBotY: 718,
    wristBaseY: 256,
    wristStroke: 184,
    couplingH: 86
  };

  function createBeat1Sim(p) {
    return {
      t: 0,
      eGeom: 2.4,
      z: 0.28,
      phase: "descend",
      holdTimer: 0,
      pegOffPx: 2.4 * B1.mmScale,
      pegAngDeg: p.theta0,
      fJam: 0,
      fNormal: 0,
      fFriction: 0,
      jamRamp: 0,
      status: "approaching",
      contacts: [],
      forceHistory: new Array(24).fill(0),
      histAccum: 0,
      dragHoldUntil: -1
    };
  }

  function stepBeat1Sim(st, dt, p, stepCtx) {
    const safeDt = Math.min(0.05, Math.max(0.001, dt));
    const focus = (stepCtx && stepCtx.stepFocus) || "free";
    st.t += safeDt;

    const isImpedance = p.mode === "impedance";
    const dTol = p.dTol;
    const mu = p.mu;
    const theta0 = p.theta0;

    // Gentle servo tracking ripple epsilon_ctrl (~0.35 mm) slowed ~2.5x
    const eCtrlLive = 0.35 * Math.sin(st.t * 0.95);
    const wristOffPx = (st.eGeom + eCtrlLive) * B1.mmScale;
    const clearPx = dTol * B1.mmScale;
    const holeHalfW = B1.pegHalfW + clearPx;
    const chamferCatchPx = B1.chamferW * 0.88;

    const prevZ = st.z;
    const wristY = B1.wristBaseY + st.z * B1.wristStroke;
    const pegTopY = wristY + B1.couplingH;
    const pegBotY = pegTopY + B1.pegH;

    let envHalfW = 999;
    let inChamfer = false;
    let inBore = false;
    if (pegBotY >= B1.holeTopY && pegBotY <= B1.holeTopY + B1.chamferH) {
      inChamfer = true;
      const u = (pegBotY - B1.holeTopY) / B1.chamferH;
      envHalfW = holeHalfW + (1 - u) * B1.chamferW;
    } else if (pegBotY > B1.holeTopY + B1.chamferH) {
      inBore = true;
      envHalfW = holeHalfW;
    }

    // Slower, legible elastic compliance deflection (~2.5x calmer than v2.0)
    if (!isImpedance) {
      st.pegOffPx = wristOffPx;
      st.pegAngDeg = theta0;
    } else {
      const kSpring = 4.4;
      const kAng = 3.6;
      let targetOff = wristOffPx;
      let targetAng = theta0;
      if (inChamfer || inBore) {
        const maxAllowed = Math.max(0, envHalfW - B1.pegHalfW - 2);
        if (Math.abs(wristOffPx) <= holeHalfW + chamferCatchPx - B1.pegHalfW + 18) {
          targetOff = clampVal(wristOffPx, -maxAllowed, maxAllowed);
          const alignFactor = inBore ? 0.06 : 0.32;
          targetAng = theta0 * alignFactor;
        }
      }
      st.pegOffPx += (targetOff - st.pegOffPx) * (1 - Math.exp(-kSpring * safeDt));
      st.pegAngDeg += (targetAng - st.pegAngDeg) * (1 - Math.exp(-kAng * safeDt));
    }

    const pegCx = B1.holeCx + st.pegOffPx;
    const wallOuterL = B1.holeCx - (holeHalfW + B1.chamferW);
    const wallOuterR = B1.holeCx + (holeHalfW + B1.chamferW);
    const boreWallL = B1.holeCx - holeHalfW;
    const boreWallR = B1.holeCx + holeHalfW;

    const thetaCritDeg = Math.min(18, (Math.atan(dTol / Math.max(0.25, mu * 3.8)) * 180) / Math.PI + 1.8);
    const rigidExceedsTol = (Math.abs(st.eGeom) + 0.35) > dTol;
    const tiltJamRigid = Math.abs(theta0) > thetaCritDeg && mu >= 0.15;

    let blocked = false;
    let status = "approaching";
    let fNormal = 0;
    let fFriction = 0;
    let contacts = [];

    if (pegBotY >= B1.holeTopY - 2) {
      const missRight = (pegCx + B1.pegHalfW) > wallOuterR + 4 && (pegCx - B1.pegHalfW) > boreWallR - 14;
      const missLeft = (pegCx - B1.pegHalfW) < wallOuterL - 4 && (pegCx + B1.pegHalfW) < boreWallL + 14;
      const farOutside = Math.abs(wristOffPx) > (clearPx + B1.chamferW + 6);

      if (missRight || missLeft || (isImpedance && farOutside && !inBore)) {
        blocked = true;
        status = "collided";
        const side = pegCx >= B1.holeCx ? 1 : -1;
        const cxHit = side > 0
          ? Math.min(B1.blockRight - 22, pegCx + B1.pegHalfW * 0.5)
          : Math.max(B1.blockLeft + 22, pegCx - B1.pegHalfW * 0.5);
        st.jamRamp = Math.min(1, st.jamRamp + safeDt * 0.85);
        fNormal = (92 + 5 * Math.sin(st.t * 8)) * st.jamRamp;
        fFriction = mu * fNormal * 0.6;
        contacts.push({ x: cxHit, y: B1.holeTopY, nx: 0, ny: -1, fx: -side * 0.45, fy: 0 });
      } else if (!isImpedance && (rigidExceedsTol || tiltJamRigid)) {
        const hitDepth = rigidExceedsTol ? (B1.holeTopY + 18) : (B1.holeTopY + B1.chamferH + 30);
        if (pegBotY >= hitDepth) {
          blocked = true;
          status = "wedged";
          st.jamRamp = Math.min(1, st.jamRamp + safeDt * 0.72);
          const side = st.eGeom >= 0 ? 1 : -1;
          const excess = Math.max(0.3, Math.abs(st.eGeom) + 0.35 - dTol);
          const tiltTerm = Math.max(0, Math.abs(theta0) - thetaCritDeg) * 3.2;
          const fTarget = Math.min(116, 48 + excess * 22 + tiltTerm + mu * 42 + 3.2 * Math.sin(st.t * 9));
          fNormal = fTarget * st.jamRamp;
          fFriction = mu * fNormal;

          const rad = (st.pegAngDeg * Math.PI) / 180;
          const cosA = Math.cos(rad), sinA = Math.sin(rad);
          // Contact 1: strictly on peg bottom corner touching chamfer/bore wall
          const c1x = pegCx + side * B1.pegHalfW * cosA - B1.pegH * sinA;
          const c1y = pegTopY + B1.pegH * cosA + side * B1.pegHalfW * sinA;
          const hitX1 = side > 0
            ? clampVal(c1x, boreWallR - 4, wallOuterR - 4)
            : clampVal(c1x, wallOuterL + 4, boreWallL + 4);
          const hitY1 = clampVal(c1y, B1.holeTopY + 10, B1.holeTopY + B1.chamferH + 26);
          contacts.push({
            x: hitX1, y: hitY1,
            nx: -side * 0.72, ny: -0.69,
            fx: -side * 0.69, fy: 0.72
          });
          // Contact 2: opposing constraint reaction on opposite flank/neck creating wedging couple
          const c2y = pegTopY + 38;
          const c2x = pegCx - side * B1.pegHalfW * cosA - 38 * sinA;
          contacts.push({
            x: c2x, y: c2y,
            nx: side * 0.94, ny: -0.34,
            fx: 0, fy: 0
          });
        } else {
          status = "chamfer";
          st.jamRamp = Math.max(0, st.jamRamp - safeDt * 2);
          fNormal = 14;
          fFriction = mu * fNormal;
        }
      } else {
        st.jamRamp = Math.max(0, st.jamRamp - safeDt * 2);
        if (inChamfer) {
          status = "chamfer";
          const deflMm = Math.abs(wristOffPx - st.pegOffPx) / B1.mmScale;
          fNormal = 7 + deflMm * 5.8;
          fFriction = mu * fNormal;
          if (deflMm > 0.15) {
            const side = wristOffPx >= 0 ? 1 : -1;
            const uCh = clampVal((pegBotY - B1.holeTopY) / B1.chamferH, 0, 1);
            const wallX = side > 0
              ? boreWallR + (1 - uCh) * B1.chamferW
              : boreWallL - (1 - uCh) * B1.chamferW;
            contacts.push({
              x: wallX, y: pegBotY - 3,
              nx: -side * 0.71, ny: -0.70, fx: 0, fy: 0
            });
          }
        } else if (inBore) {
          const deflMm = Math.abs(wristOffPx - st.pegOffPx) / B1.mmScale;
          fNormal = 4 + deflMm * 4.5;
          fFriction = mu * fNormal;
          status = st.z >= 0.94 ? "inserted" : "chamfer";
        }
      }
    } else {
      st.jamRamp = Math.max(0, st.jamRamp - safeDt * 2.5);
    }

    st.status = status;
    st.fNormal = fNormal;
    st.fFriction = fFriction;
    st.fJam = blocked ? Math.hypot(fNormal, fFriction) : (fNormal + fFriction * 0.5);
    st.contacts = contacts;

    // Guided step-aware calm pacing (~2.5x slower than v2.0)
    if (st.t > st.dragHoldUntil) {
      if (focus === "gap") {
        // Step 1: slowly approach chamfer mouth and pause just before contact!
        const targetGapZ = 0.255;
        if (st.z < targetGapZ) {
          st.z = Math.min(targetGapZ, st.z + safeDt * 0.048);
        }
      } else if (focus === "wedge") {
        // Step 2: descend slowly into contact and hold cleanly at wedged depth
        if (!blocked) {
          st.z = Math.min(0.42, st.z + safeDt * 0.11);
        }
      } else if (focus === "compliance") {
        // Step 3: smoothly descend through chamfer to full insertion and hold seated
        if (!blocked && st.z < 1.0) {
          st.z = Math.min(1.0, st.z + safeDt * 0.155);
          if (st.z >= 0.995) {
            st.z = 1.0;
            st.status = "inserted";
          }
        }
      } else {
        // Step 4 (free exploration): calm, unhurried full cycle
        if (st.phase === "descend") {
          if (blocked) {
            st.phase = "hold";
            st.holdTimer = 0;
          } else {
            st.z = Math.min(1.0, st.z + safeDt * 0.15);
            if (st.z >= 0.995) {
              st.z = 1.0;
              st.status = "inserted";
              st.phase = "hold";
              st.holdTimer = 0;
            }
          }
        } else if (st.phase === "hold") {
          st.holdTimer += safeDt;
          if (!blocked && st.z < 0.96) {
            st.phase = "descend";
          } else if (st.holdTimer >= 3.4) {
            st.phase = "retract";
          }
        } else if (st.phase === "retract") {
          st.z = Math.max(0.06, st.z - safeDt * 0.34);
          if (st.z <= 0.065) {
            st.phase = "descend";
          }
        }
      }
    } else {
      if (blocked) {
        st.z = Math.min(prevZ, 0.42);
      } else {
        st.z = Math.min(0.96, Math.max(0.40, st.z + safeDt * 0.25));
      }
    }

    st.histAccum += safeDt;
    if (st.histAccum >= 0.12) {
      st.histAccum = 0;
      st.forceHistory.push(st.fJam);
      if (st.forceHistory.length > 48) st.forceHistory.shift();
    }
  }

  function renderBeat1(g, _t, p, S, ctx) {
    const P = S.P;
    const st = (ctx && ctx.sim) ? ctx.sim : createBeat1Sim(p);
    const isImpedance = p.mode === "impedance";
    const dTol = p.dTol;
    const mu = p.mu;
    const hover = ctx ? ctx.hoverKey : null;
    const focus = (ctx && ctx.stepFocus) || "free";
    const isFree = focus === "free";

    const eCtrlLive = 0.35 * Math.sin((st.t || 0) * 0.95);
    const eTotAbs = Math.abs(st.eGeom) + 0.35;
    const clearPx = dTol * B1.mmScale;
    const holeHalfW = B1.pegHalfW + clearPx;
    const chamferBonusMm = isImpedance ? (B1.chamferW * 0.82) / B1.mmScale : 0;
    const effTolMm = dTol + chamferBonusMm;
    const safetyRatio = effTolMm / Math.max(0.1, eTotAbs);
    const thetaCritDeg = Math.min(18, (Math.atan(dTol / Math.max(0.25, mu * 3.8)) * 180) / Math.PI + 1.8);

    // ===== LEFT MECHANICAL STAGE (x: 48..936, y: 156..756) =====
    const ax = 48, ay = 156, aw = 888, ah = 600;
    g.appendChild(S.el("rect", {
      x: ax, y: ay, width: aw, height: ah, rx: 12,
      fill: "#FAFBFD", stroke: "#CBD5E1", "stroke-width": 1.3
    }));

    // Subtle blueprint grid
    for (let gx = ax + 48; gx < ax + aw - 20; gx += 52) {
      g.appendChild(S.el("line", { x1: gx, y1: ay + 44, x2: gx, y2: ay + ah - 40, stroke: "#EEF2F7", "stroke-width": 1 }));
    }
    for (let gy = ay + 56; gy < ay + ah - 40; gy += 52) {
      g.appendChild(S.el("line", { x1: ax + 14, y1: gy, x2: ax + aw - 14, y2: gy, stroke: "#EEF2F7", "stroke-width": 1 }));
    }

    // Top apparatus title via KaTeX richText
    const headerPrompt = isFree
      ? "轴孔装配截面 · 左右拖拽蓝色腕部手轮调节 $\\varepsilon_{\\mathrm{geom}}$"
      : focus === "gap"
      ? "① 几何对准分析：比较重建误差 $|\\varepsilon_{\\mathrm{geom}}|$ 与容差 $\\delta_{\\mathrm{tol}}$"
      : focus === "wedge"
      ? "② 刚性接触分析：两点约束与库仑摩擦锥锁死"
      : "③ 阻抗柔顺引导：双弹簧偏转 $\\Delta x$ 沿 $45^\\circ$ 倒角自定心";
    S.richText(g, {
      x: ax + 18, y: ay + 12, w: isFree ? 580 : 840, h: 30,
      text: headerPrompt, fontSize: 15, color: P.navy, align: "left", weight: 700, lineHeight: 1.25
    });

    // Quick-test pills in free exploration step
    if (isFree) {
      const btnWedg = drawRichPill(g, S, {
        x: ax + aw - 148, y: ay + 24, w: 124, h: 25,
        text: "偏心 $2.4\\text{ mm}$", color: P.red, bg: P.redPale, fontSize: 12, anchor: "end"
      });
      S.clickable(btnWedg.g, () => {
        st.eGeom = 2.4; st.z = 0.14; st.phase = "descend"; st.dragHoldUntil = -1;
        if (ctx && ctx.rerender) ctx.rerender();
      });
      const btnCent = drawRichPill(g, S, {
        x: ax + aw - 16, y: ay + 24, w: 124, h: 25,
        text: "对中 $0.3\\text{ mm}$", color: P.green, bg: P.greenPale, fontSize: 12, anchor: "end"
      });
      S.clickable(btnCent.g, () => {
        st.eGeom = 0.3; st.z = 0.14; st.phase = "descend"; st.dragHoldUntil = -1;
        if (ctx && ctx.rerender) ctx.rerender();
      });
    }

    // Overhead millimeter gantry rail
    const railY = 212;
    const railL = B1.holeCx - 5.2 * B1.mmScale - 24;
    const railR = B1.holeCx + 5.2 * B1.mmScale + 24;
    g.appendChild(S.el("line", {
      x1: railL, y1: railY, x2: railR, y2: railY, stroke: "#94A3B8", "stroke-width": 2.8, "stroke-linecap": "round"
    }));
    for (let mm = -5; mm <= 5; mm++) {
      const tx = B1.holeCx + mm * B1.mmScale;
      const major = mm % 2 === 0 || mm === 0;
      g.appendChild(S.el("line", {
        x1: tx, y1: railY - (major ? 7 : 4), x2: tx, y2: railY + (major ? 7 : 4),
        stroke: mm === 0 ? P.teal : "#64748B", "stroke-width": mm === 0 ? 2.2 : 1.2
      }));
      if (major) {
        g.appendChild(S.el("text", {
          x: tx, y: railY - 10, fill: mm === 0 ? P.teal : P.subtle,
          "font-size": 11.5, "font-weight": mm === 0 ? 800 : 600, "text-anchor": "middle",
          "font-family": "ui-monospace, Menlo, monospace"
        }, mm === 0 ? "0" : (mm > 0 ? `+${mm}` : `${mm}`)));
      }
    }

    // Ideal hole centerline
    g.appendChild(S.el("line", {
      x1: B1.holeCx, y1: railY + 8, x2: B1.holeCx, y2: B1.boreFloorY,
      stroke: P.teal, "stroke-width": 1.5, "stroke-dasharray": "6 5", opacity: 0.65
    }));

    // Steel fixture cross-section with 45 deg chamfer funnel
    const holeL = B1.holeCx - holeHalfW;
    const holeR = B1.holeCx + holeHalfW;
    const mouthL = holeL - B1.chamferW;
    const mouthR = holeR + B1.chamferW;
    const chBotY = B1.holeTopY + B1.chamferH;

    const steelPath = [
      `M ${B1.blockLeft} ${B1.holeTopY}`,
      `L ${mouthL.toFixed(1)} ${B1.holeTopY}`,
      `L ${holeL.toFixed(1)} ${chBotY}`,
      `L ${holeL.toFixed(1)} ${B1.boreFloorY}`,
      `L ${holeR.toFixed(1)} ${B1.boreFloorY}`,
      `L ${holeR.toFixed(1)} ${chBotY}`,
      `L ${mouthR.toFixed(1)} ${B1.holeTopY}`,
      `L ${B1.blockRight} ${B1.holeTopY}`,
      `L ${B1.blockRight} ${B1.blockBotY}`,
      `L ${B1.blockLeft} ${B1.blockBotY} Z`
    ].join(" ");
    g.appendChild(S.el("path", {
      d: steelPath, fill: "#CBD5E1", stroke: P.slate, "stroke-width": 2.2, "stroke-linejoin": "round"
    }));

    for (let hx = B1.blockLeft + 18; hx < mouthL - 10; hx += 24) {
      g.appendChild(S.el("line", {
        x1: hx, y1: B1.holeTopY + 6, x2: Math.max(B1.blockLeft + 4, hx - 32), y2: Math.min(B1.blockBotY - 6, B1.holeTopY + 38),
        stroke: "#94A3B8", "stroke-width": 1.1, opacity: 0.5
      }));
    }
    for (let hx = mouthR + 28; hx < B1.blockRight - 6; hx += 24) {
      g.appendChild(S.el("line", {
        x1: hx, y1: B1.holeTopY + 6, x2: Math.max(mouthR + 8, hx - 32), y2: Math.min(B1.blockBotY - 6, B1.holeTopY + 38),
        stroke: "#94A3B8", "stroke-width": 1.1, opacity: 0.5
      }));
    }

    // Highlight chamfer walls in compliance step or impedance mode
    const chamferHot = hover === "spring" || isImpedance || focus === "compliance";
    g.appendChild(S.el("line", {
      x1: mouthL, y1: B1.holeTopY, x2: holeL, y2: chBotY,
      stroke: chamferHot ? P.teal : P.slate, "stroke-width": chamferHot ? 4.2 : 2.2
    }));
    g.appendChild(S.el("line", {
      x1: mouthR, y1: B1.holeTopY, x2: holeR, y2: chBotY,
      stroke: chamferHot ? P.teal : P.slate, "stroke-width": chamferHot ? 4.2 : 2.2
    }));
    S.richText(g, {
      x: B1.blockLeft + 10, y: B1.holeTopY + 12, w: Math.max(120, mouthL - B1.blockLeft - 20), h: 26,
      text: "$45^\\circ$ 倒角引导面", fontSize: 12.5, color: chamferHot ? P.teal : P.muted, align: "right", weight: 700
    });

    // Hover-linked Hole Clearance Gap Bracket (key: "tol")
    const tolSide = st.pegOffPx >= 0 ? -1 : 1;
    const tolDim = (hover && hover !== "tol") || (focus === "wedge" && !hover);
    const tolG = S.el("g", { opacity: tolDim ? 0.5 : 1 });
    const tolInnerX = tolSide > 0 ? (B1.holeCx + B1.pegHalfW) : (B1.holeCx - B1.pegHalfW);
    const tolOuterX = tolSide > 0 ? holeR : holeL;
    const tolY = 648;
    tolG.appendChild(S.el("rect", {
      x: Math.min(tolInnerX, tolOuterX), y: chBotY + 2,
      width: Math.abs(tolOuterX - tolInnerX), height: B1.boreFloorY - chBotY - 4,
      fill: P.green, "fill-opacity": (hover === "tol" || focus === "gap") ? 0.25 : 0.10
    }));
    tolG.appendChild(S.el("line", {
      x1: tolInnerX, y1: tolY, x2: tolOuterX, y2: tolY,
      stroke: P.green, "stroke-width": (hover === "tol" || focus === "gap") ? 3.6 : 2.4
    }));
    tolG.appendChild(S.el("line", { x1: tolInnerX, y1: tolY - 6, x2: tolInnerX, y2: tolY + 6, stroke: P.green, "stroke-width": 2 }));
    tolG.appendChild(S.el("line", { x1: tolOuterX, y1: tolY - 6, x2: tolOuterX, y2: tolY + 6, stroke: P.green, "stroke-width": 2 }));
    const tolLblX = tolSide > 0 ? Math.max(tolOuterX + 8, B1.holeCx + B1.pegHalfW + 10) : Math.min(tolOuterX - 8, B1.holeCx - B1.pegHalfW - 10);
    S.mathLabel(tolG, {
      x: tolLblX, y: tolY, tex: `\\delta_{\\mathrm{tol}} = ${dTol.toFixed(1)}\\text{ mm}`,
      size: 13.5, color: P.green, anchor: tolSide > 0 ? "start" : "end", w: 136, h: 28,
      bg: "rgba(255,255,255,0.88)", border: P.green, rx: 6
    });
    S.hoverable(tolG, "tol", ctx);
    g.appendChild(tolG);

    // ===== WRIST CARRIAGE, COUPLING & PEG =====
    const wristX = S.clamp(B1.holeCx + (st.eGeom + eCtrlLive) * B1.mmScale, B1.blockLeft + 86, B1.blockRight - 86);
    const wristY = B1.wristBaseY + st.z * B1.wristStroke;
    const pegCx = S.clamp(B1.holeCx + st.pegOffPx, B1.blockLeft + 74, B1.blockRight - 74);
    const pegTopY = wristY + B1.couplingH;
    const pegBotY = pegTopY + B1.pegH;

    // Step 1 Spotlight: Geometric Gap Comparison right above chamfer
    if (focus === "gap") {
      drawSpotlightFrame(g, S, {
        x: Math.min(B1.holeCx, pegCx) - 18, y: B1.holeTopY - 64,
        w: Math.abs(pegCx - B1.holeCx) + B1.pegHalfW + 46, h: 96,
        color: P.brand, rx: 10, pulse: st.t
      });
      drawRichPill(g, S, {
        x: B1.holeCx + 150, y: B1.holeTopY - 38, w: 286, h: 30,
        text: "$|\\varepsilon_{\\mathrm{geom}}| = 2.4\\text{ mm} > \\delta_{\\mathrm{tol}} = 1.6\\text{ mm}$",
        color: P.red, bg: P.redPale, fontSize: 12.8, anchor: "start"
      });
    }

    // Hover-linked Lateral Reconstruction Error Bracket (key: "geom")
    const geomG = S.el("g", { opacity: hover && hover !== "geom" ? 0.45 : 1 });
    const brY = 236;
    const rawGeomX = S.clamp(B1.holeCx + st.eGeom * B1.mmScale, B1.blockLeft + 86, B1.blockRight - 86);
    if (Math.abs(rawGeomX - B1.holeCx) > 4) {
      geomG.appendChild(S.el("line", {
        x1: B1.holeCx, y1: brY, x2: rawGeomX, y2: brY,
        stroke: P.brand, "stroke-width": (hover === "geom" || focus === "gap") ? 4.4 : 3.2
      }));
      geomG.appendChild(S.el("line", {
        x1: rawGeomX, y1: railY + 4, x2: rawGeomX, y2: Math.max(brY + 8, wristY - 22),
        stroke: P.brand, "stroke-width": 1.3, "stroke-dasharray": "4 3", opacity: 0.6
      }));
    }
    const errTextX = rawGeomX >= B1.holeCx ? rawGeomX + 10 : rawGeomX - 10;
    S.mathLabel(geomG, {
      x: errTextX, y: brY,
      tex: `\\varepsilon_{\\mathrm{geom}} = ${st.eGeom >= 0 ? "+" : ""}${st.eGeom.toFixed(1)}\\text{ mm}`,
      size: 13.5, color: P.brand, anchor: rawGeomX >= B1.holeCx ? "start" : "end", w: 162, h: 28,
      bg: focus === "gap" ? P.pale : "rgba(255,255,255,0.88)", border: P.brand, rx: 6
    });
    S.hoverable(geomG, "geom", ctx);
    g.appendChild(geomG);

    // Coupling Mechanism (Rigid Rod vs Dual Impedance Springs)
    const couplingG = S.el("g", { opacity: hover && hover !== "spring" && hover !== "ctrl" ? 0.45 : 1 });
    if (!isImpedance) {
      couplingG.appendChild(S.el("line", {
        x1: wristX, y1: wristY + 18, x2: pegCx, y2: pegTopY + 4,
        stroke: "#475569", "stroke-width": 18, "stroke-linecap": "butt"
      }));
      couplingG.appendChild(S.el("line", {
        x1: wristX, y1: wristY + 18, x2: pegCx, y2: pegTopY + 4,
        stroke: "#94A3B8", "stroke-width": 6
      }));
      couplingG.appendChild(S.el("rect", {
        x: wristX - 24, y: wristY + 26, width: 48, height: 14, rx: 3, fill: "#334155"
      }));
      S.richText(couplingG, {
        x: wristX + 34, y: (wristY + pegTopY) / 2 - 4, w: 160, h: 24,
        text: "刚性连杆（无侧向柔顺）", fontSize: 12.2, color: P.slate, align: "left", weight: 700
      });
    } else {
      const stretchPx = pegCx - wristX;
      const strain = S.clamp(Math.abs(stretchPx) / 36, 0, 1);
      const spColorL = stretchPx < -4 ? P.gold : P.teal;
      const spColorR = stretchPx > 4 ? P.gold : P.teal;
      const ampL = 7.5 + (stretchPx < 0 ? strain * 3.4 : 0);
      const ampR = 7.5 + (stretchPx > 0 ? strain * 3.4 : 0);

      if (focus === "compliance") {
        drawSpotlightFrame(couplingG, S, {
          x: Math.min(wristX, pegCx) - 54, y: wristY + 14,
          w: Math.abs(stretchPx) + 108, h: Math.max(46, pegTopY - wristY - 12),
          color: P.teal, rx: 10, pulse: st.t
        });
      }
      couplingG.appendChild(S.el("line", {
        x1: wristX, y1: wristY + 18, x2: pegCx, y2: pegTopY + 4,
        stroke: "#94A3B8", "stroke-width": 4, "stroke-dasharray": "5 3"
      }));
      S.spring(couplingG, {
        x1: wristX - 36, y1: wristY + 18, x2: pegCx - 28, y2: pegTopY + 2,
        coils: 7, amp: ampL, color: spColorL, width: (hover === "spring" || focus === "compliance") ? 3.4 : 2.6
      });
      S.spring(couplingG, {
        x1: wristX + 36, y1: wristY + 18, x2: pegCx + 28, y2: pegTopY + 2,
        coils: 7, amp: ampR, color: spColorR, width: (hover === "spring" || focus === "compliance") ? 3.4 : 2.6
      });
      const deflMm = Math.abs(stretchPx) / B1.mmScale;
      S.richText(couplingG, {
        x: Math.max(wristX, pegCx) + 46, y: (wristY + pegTopY) / 2 - 4, w: 196, h: 26,
        text: `阻抗弹簧偏转 $\\Delta x = ${deflMm.toFixed(1)}\\text{ mm}$`,
        fontSize: 12.5, color: deflMm > 0.25 ? P.gold : P.teal, align: "left", weight: 700
      });
    }
    S.hoverable(couplingG, "spring", ctx);
    g.appendChild(couplingG);

    // Wrist Carriage Block
    g.appendChild(S.el("rect", {
      x: wristX - 60, y: wristY - 18, width: 120, height: 36, rx: 8,
      fill: "#1E293B", stroke: P.brand, "stroke-width": 2, filter: "url(#rlm-shadow)"
    }));
    g.appendChild(S.el("text", {
      x: isFree ? wristX - 10 : wristX, y: wristY + 5, fill: "#E2E8F0",
      "font-size": 12.5, "font-weight": 700, "text-anchor": "middle"
    }, "机械臂腕部"));

    // Robotic Peg
    const isJammed = st.status === "wedged" || st.status === "collided";
    const shudderX = isJammed ? Math.sin((st.t || 0) * 18) * 1.0 : 0;
    const pegFill = isJammed ? "#FEE2E2" : (st.status === "inserted" ? "#DCFCE7" : "#DBEAFE");
    const pegStroke = isJammed ? P.red : (st.status === "inserted" ? P.green : P.brand);

    const pegG = S.el("g", {
      transform: `translate(${(pegCx + shudderX).toFixed(1)}, ${pegTopY.toFixed(1)}) rotate(${st.pegAngDeg.toFixed(2)})`
    });
    pegG.appendChild(S.el("rect", {
      x: -B1.pegHalfW - 8, y: -4, width: (B1.pegHalfW + 8) * 2, height: 14, rx: 4, fill: "#475569"
    }));
    pegG.appendChild(S.el("rect", {
      x: -B1.pegHalfW, y: 8, width: B1.pegHalfW * 2, height: B1.pegH - 8, rx: 6,
      fill: pegFill, stroke: pegStroke, "stroke-width": 2.6
    }));
    pegG.appendChild(S.el("rect", {
      x: -B1.pegHalfW + 10, y: 12, width: 14, height: B1.pegH - 16, rx: 3, fill: "#FFFFFF", opacity: 0.45
    }));
    pegG.appendChild(S.el("line", {
      x1: 0, y1: 14, x2: 0, y2: B1.pegH - 12,
      stroke: pegStroke, "stroke-width": 1.3, "stroke-dasharray": "4 4", opacity: 0.6
    }));
    pegG.appendChild(S.el("text", {
      x: 0, y: B1.pegH * 0.48, fill: P.navy, "font-size": 14.5, "font-weight": 800, "text-anchor": "middle"
    }, "刚体插销"));
    S.mathLabel(pegG, {
      x: 0, y: B1.pegH * 0.48 + 24, tex: `\\theta = ${st.pegAngDeg.toFixed(1)}^\\circ`,
      size: 13, color: pegStroke, anchor: "middle", w: 100, h: 24
    });
    g.appendChild(pegG);

    // Step 2 Spotlight around Contact / Wedging Zone
    if (focus === "wedge" && isJammed) {
      drawSpotlightFrame(g, S, {
        x: pegCx - B1.pegHalfW - 76, y: pegTopY + 16,
        w: B1.pegHalfW * 2 + 156, h: B1.pegH + 40,
        color: P.red, rx: 12, pulse: st.t
      });
    }

    // Contact Reaction Force Vectors (100% KaTeX mathLabel badges!)
    if (st.contacts && st.contacts.length) {
      st.contacts.forEach((ct, ci) => {
        const col = isJammed ? P.red : P.teal;
        const mkr = isJammed ? "arr-red" : "arr-teal";
        const vecLen = isJammed ? 58 : 36;
        g.appendChild(S.el("circle", {
          cx: ct.x, cy: ct.y, r: isJammed ? 15 : 9, fill: col, "fill-opacity": 0.22
        }));
        g.appendChild(S.el("circle", {
          cx: ct.x, cy: ct.y, r: isJammed ? 5.5 : 4, fill: col
        }));
        const tipX = ct.x + ct.nx * vecLen;
        const tipY = ct.y + ct.ny * vecLen;
        S.arrow(g, {
          x1: ct.x, y1: ct.y, x2: tipX, y2: tipY,
          color: col, width: isJammed ? 3.4 : 2.4, marker: mkr
        });
        const lblTex = isJammed ? (ci === 0 ? "N_1" : "N_2") : "F_n";
        const lblX = tipX + (ct.nx >= 0 ? 18 : -18);
        const lblY = tipY + (ct.ny < -0.25 ? -14 : 6);
        S.mathLabel(g, {
          x: lblX, y: lblY, tex: lblTex, size: 15, color: col,
          anchor: "middle", w: 46, h: 26, bg: "rgba(255,255,255,0.92)", border: col, rx: 6
        });

        if (isJammed && (Math.abs(ct.fx) > 0.1 || Math.abs(ct.fy) > 0.1)) {
          const fLen = clampVal(vecLen * mu * 1.45, 28, 52);
          const fx2 = ct.x + ct.fx * fLen;
          const fy2 = ct.y + ct.fy * fLen;
          S.arrow(g, {
            x1: ct.x, y1: ct.y, x2: fx2, y2: fy2,
            color: P.gold, width: 2.8, marker: "arr-gold", dashed: true
          });
          if (ci === 0) {
            S.mathLabel(g, {
              x: fx2 + (ct.fx >= 0 ? 22 : -22), y: fy2 + 12, tex: "\\mu N",
              size: 14, color: P.gold, anchor: "middle", w: 54, h: 26,
              bg: "rgba(255,255,255,0.92)", border: P.gold, rx: 6
            });
          }
        }
      });
    }

    // Unlock Draggable Wrist Handle in Step 4 (free exploration)
    if (isFree) {
      S.draggable(g, {
        id: "peg_offset_handle",
        x: wristX + 44,
        y: wristY,
        r: 12,
        color: P.brand,
        label: "左右拖拽 $\\varepsilon_{\\mathrm{geom}}$",
        pulse: !(ctx && ctx.isThumbnail),
        ctx,
        onDrag(svgX) {
          st.dragHoldUntil = st.t + 1.8;
          const newMm = clampVal((svgX - 44 - B1.holeCx) / B1.mmScale, -4.8, 4.8);
          st.eGeom = Math.round(newMm * 10) / 10;
          if (st.phase === "retract" || st.z < 0.34) {
            st.z = 0.40;
            st.phase = "descend";
          }
        }
      });
    }

    // Bottom status bar inside left apparatus (100% KaTeX via S.richText)
    const statusRich = st.status === "wedged"
      ? `两点接触诱发楔紧卡滞 · 刚性轨迹超差 $${Math.max(0, eTotAbs - dTol).toFixed(1)}\\text{ mm}$ 或倾角越出摩擦锥`
      : st.status === "collided"
      ? `超出倒角捕集范围（$|\\varepsilon_{\\mathrm{geom}}| = ${Math.abs(st.eGeom).toFixed(1)}\\text{ mm}$）· 端面直接撞击钢台`
      : st.status === "inserted"
      ? (isImpedance
        ? `阻抗弹簧沿 $45^\\circ$ 倒角柔顺自定心 · 低反力入孔（吸收重建偏差 $${Math.abs(st.eGeom).toFixed(1)}\\text{ mm}$）`
        : `误差落入容差内（$${eTotAbs.toFixed(1)} \\le ${dTol.toFixed(1)}\\text{ mm}$）且倾角在摩擦锥内 · 刚性直入成功`)
      : focus === "gap"
      ? `刚性伺服缓慢逼近孔口 · 几何偏差 $|\\varepsilon_{\\mathrm{geom}}| = ${Math.abs(st.eGeom).toFixed(1)}\\text{ mm}$ 超出容差 $\\delta_{\\mathrm{tol}} = ${dTol.toFixed(1)}\\text{ mm}$`
      : `插销缓慢下行接触探测中 · 底层跟踪误差 $\\varepsilon_{\\mathrm{ctrl}} \\approx \\pm 0.35\\text{ mm}$`;
    S.richText(g, {
      x: ax + 18, y: ay + ah - 32, w: aw - 36, h: 28,
      text: statusRich, fontSize: 13.4,
      color: isJammed ? P.red : (st.status === "inserted" ? P.green : P.slate),
      align: "center", weight: 700, lineHeight: 1.2
    });

    // ===== RIGHT TELEMETRY & FRICTION-CONE PANEL (x: 954..1552, y: 156..756) =====
    const rx = 954, ry = 156, rw = 598;
    const rightDim = focus === "gap" ? 0.78 : 1;
    const rightG = S.el("g", { opacity: rightDim });
    rightG.appendChild(S.el("rect", {
      x: rx, y: ry, width: rw, height: ah, rx: 12,
      fill: P.white, stroke: "#CBD5E1", "stroke-width": 1.3
    }));

    const verdict = st.status === "wedged"
      ? { txt: "刚性楔紧卡滞（两点约束自锁）", col: P.red, bg: P.redPale }
      : st.status === "collided"
      ? { txt: "越出倒角捕集区 · 端面硬撞击", col: P.red, bg: P.redPale }
      : st.status === "inserted"
      ? { txt: isImpedance ? "阻抗柔顺自定心 · 低反力入孔" : "容差可行 · 无楔紧入孔", col: P.green, bg: P.greenPale }
      : { txt: isImpedance ? "阻抗柔顺接触引导中" : "刚性位置伺服下行探测", col: P.brand, bg: P.pale };

    drawRichPill(rightG, S, {
      x: rx + rw / 2, y: ry + 28, w: 320, h: 32,
      text: verdict.txt, color: verdict.col, bg: verdict.bg, fontSize: 14, anchor: "middle"
    });

    // Gauge 1: Contact Force F_jam
    drawKaTeXMeter(rightG, S, {
      x: rx + 24, y: ry + 62, w: rw - 48,
      label: "接触卡滞反力 $F_{\\mathrm{jam}}$",
      valueTex: `${st.fJam.toFixed(1)}\\text{ N}`,
      frac: st.fJam / 120,
      color: st.fJam > 42 ? P.red : (st.fJam > 18 ? P.gold : P.teal),
      threshFrac: 42 / 120,
      threshLabel: "安全阈值 $42\\text{ N}$",
      subLeft: "$0\\text{ N}$",
      subRight: "$120\\text{ N}$",
      highlight: focus === "wedge" && isJammed
    });

    // Gauge 2: Effective Tolerance Ratio
    const ratioCol = safetyRatio >= 1.0 ? P.green : P.red;
    const ratioG = drawKaTeXMeter(rightG, S, {
      x: rx + 24, y: ry + 158, w: rw - 48,
      label: isImpedance
        ? "有效容差比 $(\\delta_{\\mathrm{tol}} + \\delta_{\\mathrm{ch}}) / (|\\varepsilon_{\\mathrm{geom}}| + \\varepsilon_{\\mathrm{ctrl}})$"
        : "刚性容差比 $\\delta_{\\mathrm{tol}} / (|\\varepsilon_{\\mathrm{geom}}| + \\varepsilon_{\\mathrm{ctrl}})$",
      valueTex: `${safetyRatio.toFixed(2)}\\times`,
      valueColor: ratioCol,
      frac: safetyRatio / 2.4,
      color: ratioCol,
      threshFrac: 1.0 / 2.4,
      threshLabel: "$1.0\\times$ 可行边界",
      subLeft: `总误差 $${eTotAbs.toFixed(1)}\\text{ mm}$`,
      subRight: `有效容差 $${effTolMm.toFixed(1)}\\text{ mm}$`,
      highlight: focus === "gap" || focus === "compliance"
    });
    S.hoverable(ratioG, "tol", ctx);

    // Compact 2-cell metric strip (Depth & Tilt vs Critical Angle)
    const depthPct = Math.round(S.clamp((st.z - 0.12) / 0.88, 0, 1) * 100);
    const stripY = ry + 256;
    rightG.appendChild(S.el("rect", {
      x: rx + 24, y: stripY, width: rw - 48, height: 42, rx: 8,
      fill: "#F8FAFC", stroke: "#E2E8F0", "stroke-width": 1.1
    }));
    S.richText(rightG, {
      x: rx + 36, y: stripY + 10, w: 230, h: 24,
      text: `入孔深度进度：$${depthPct}\\%$`,
      fontSize: 13.5, color: isJammed ? P.red : (depthPct >= 92 ? P.green : P.navy), align: "left", weight: 700
    });
    S.richText(rightG, {
      x: rx + rw - 310, y: stripY + 10, w: 274, h: 24,
      text: `倾角 $|\\theta| = ${Math.abs(st.pegAngDeg).toFixed(1)}^\\circ$ · 临界角 $\\theta_{\\mathrm{crit}} \\approx ${thetaCritDeg.toFixed(1)}^\\circ$`,
      fontSize: 13, color: P.slate, align: "right", weight: 600
    });

    // Divider before Friction Cone + Force Curve
    rightG.appendChild(S.el("line", {
      x1: rx + 20, y1: ry + 318, x2: rx + rw - 20, y2: ry + 318, stroke: P.rule, "stroke-width": 1.2
    }));

    // Left Mini-Instrument: Coulomb Friction Cone
    const fcx = rx + 146, fcy = ry + 498;
    const coneR = 112;
    const coneAng = Math.atan(mu);
    const coneX1 = fcx - coneR * Math.sin(coneAng), coneY1 = fcy - coneR * Math.cos(coneAng);
    const coneX2 = fcx + coneR * Math.sin(coneAng), coneY2 = fcy - coneR * Math.cos(coneAng);

    S.richText(rightG, {
      x: rx + 20, y: ry + 332, w: 256, h: 28,
      text: `库仑摩擦锥 $\\pm\\arctan\\mu = \\pm${(coneAng * 180 / Math.PI).toFixed(0)}^\\circ$`,
      fontSize: 13.5, color: P.navy, align: "center", weight: 700
    });

    rightG.appendChild(S.el("path", {
      d: `M ${fcx} ${fcy} L ${coneX1.toFixed(1)} ${coneY1.toFixed(1)} A ${coneR} ${coneR} 0 0 1 ${coneX2.toFixed(1)} ${coneY2.toFixed(1)} Z`,
      fill: P.goldPale, stroke: P.gold, "stroke-width": 1.8, "stroke-dasharray": "4 3"
    }));
    rightG.appendChild(S.el("line", { x1: fcx, y1: fcy, x2: fcx, y2: fcy - coneR - 10, stroke: "#94A3B8", "stroke-width": 1.2 }));
    rightG.appendChild(S.el("line", { x1: fcx - 86, y1: fcy, x2: fcx + 86, y2: fcy, stroke: P.slate, "stroke-width": 2 }));

    const forceAng = isJammed
      ? S.clamp((st.pegAngDeg * Math.PI) / 180, -coneAng * 0.78, coneAng * 0.78)
      : (isImpedance ? (st.eGeom >= 0 ? 1 : -1) * Math.min(1.12, coneAng + 0.34) : 0);
    const fVecLen = 92;
    S.arrow(rightG, {
      x1: fcx, y1: fcy,
      x2: fcx + fVecLen * Math.sin(forceAng), y2: fcy - fVecLen * Math.cos(forceAng),
      color: isJammed ? P.red : P.teal, width: 3.2, marker: isJammed ? "arr-red" : "arr-teal"
    });
    S.richText(rightG, {
      x: rx + 16, y: fcy + 14, w: 262, h: 40,
      text: isJammed ? "合力落入摩擦锥内 $\\Rightarrow$ 自锁楔紧" : "合力越出摩擦锥 $\\Rightarrow$ 顺倒角滑移",
      fontSize: 12.6, color: isJammed ? P.red : P.teal, align: "center", weight: 700
    });

    // Right Mini-Instrument: Live Contact Force Waveform
    drawMathSparkline(rightG, S, {
      x: rx + 286, y: ry + 336, w: rw - 308, h: 224,
      data: st.forceHistory,
      yMin: 0, yMax: 120,
      color: isJammed ? P.red : P.teal,
      refLine: 42,
      refColor: P.gold,
      refTex: "42\\text{ N}",
      title: "实时接触力波形 $F_{\\mathrm{jam}}(t)$"
    });

    g.appendChild(rightG);

    // ===== BOTTOM LINKED EQUATION STRIP (y: 772..834) =====
    S.linkedEq(g, {
      x: 48, y: 772, w: 1504, h: 62, ctx, fontSize: 19,
      tokens: [
        { tex: "\\delta_{\\mathrm{tol}}", key: "tol", color: P.green, bg: P.greenPale, w: 86 },
        { tex: "\\ge", w: 46 },
        { tex: "|\\varepsilon_{\\mathrm{geom}}|", key: "geom", color: P.brand, bg: P.pale, w: 118 },
        { tex: "+", w: 38 },
        { tex: "\\varepsilon_{\\mathrm{ctrl}}", key: "ctrl", color: P.gold, bg: P.goldPale, w: 86 },
        { tex: "\\iff", w: 58 },
        { text: "无楔紧入孔（阻抗弹簧 + $45^\\circ$ 倒角扩大有效容差）", key: "spring", color: P.teal, bg: P.tealPale, w: 496 }
      ]
    });
  }

  /* ==========================================================================
     BEAT 2: 三类控制带宽对比：时延窗口与触觉防滑
     ========================================================================== */
  const RACE_SPECS = [
    {
      id: "astra",
      title: "路径 A · Astra（重建 + 代码）",
      specRich: "$0.3\\text{ Hz} \\cdot \\tau = 2.5\\text{ s}$ · 显式重建写代码",
      freq: 0.3,
      clockSpeed: 0.22,
      delay: 2.50,
      delayTex: "2.5\\text{ s}",
      color: "#1E40AF",
      pale: "#EFF6FF",
      tactile: false,
      bayX: 48
    },
    {
      id: "skydive",
      title: "路径 A′ · Skydive（流式视觉伺服）",
      specRich: "$3\\text{ Hz} \\cdot \\tau = 330\\text{ ms}$ · 视频流离散步进",
      freq: 3.0,
      clockSpeed: 1.35,
      delay: 0.33,
      delayTex: "330\\text{ ms}",
      color: "#0F766E",
      pale: "#F0FDFA",
      tactile: false,
      bayX: 554
    },
    {
      id: "tactile",
      title: "路径 B/D · 触觉 RL + 柔顺控制",
      specRich: "$100\\text{ Hz} \\cdot \\tau = 10\\text{ ms}$ · 切向微滑力控",
      freq: 100.0,
      clockSpeed: 5.2,
      delay: 0.010,
      delayTex: "10\\text{ ms}",
      color: "#6D28D9",
      pale: "#F5F3FF",
      tactile: true,
      bayX: 1060
    }
  ];

  function createBeat2Sim(_p) {
    const bays = RACE_SPECS.map(sp => ({
      id: sp.id,
      fn: 6.4,
      fnCmd: 6.4,
      slipY: 0,
      velY: 0,
      dropped: false,
      dropVisY: 0,
      clockPhase: 0,
      detectedAt: null,
      reacted: false,
      shearSignal: 0,
      trace: new Array(72).fill(6.4)
    }));
    return {
      physT: 0,
      disturbAt: 0.24,
      disturbActive: false,
      muCurr: 0.50,
      fMinCurr: 4.91,
      fDistCurr: 0,
      bays,
      fMinTrace: new Array(72).fill(4.91),
      eventMarkers: [],
      sampleAccum: 0,
      cycleResetTimer: 0
    };
  }

  function resetBeat2Steady(st) {
    st.physT = 0;
    st.disturbAt = 999;
    st.disturbActive = false;
    st.muCurr = 0.50;
    st.fDistCurr = 0;
    st.fMinCurr = 4.905 / (2 * 0.50);
    st.cycleResetTimer = 0;
    st.eventMarkers = [];
    st.fMinTrace = new Array(72).fill(st.fMinCurr);
    st.bays.forEach(b => {
      b.fn = 6.4;
      b.fnCmd = 6.4;
      b.slipY = 0;
      b.velY = 0;
      b.dropped = false;
      b.dropVisY = 0;
      b.detectedAt = null;
      b.reacted = false;
      b.shearSignal = 0.12;
      b.trace = new Array(72).fill(6.4);
    });
  }

  function triggerBeat2Disturbance(st, startOffset) {
    st.physT = startOffset !== undefined ? startOffset : 0.18;
    st.disturbAt = 0.24;
    st.disturbActive = false;
    st.muCurr = 0.50;
    st.fDistCurr = 0;
    st.fMinCurr = 4.905 / (2 * 0.50);
    st.cycleResetTimer = 0;
    st.bays.forEach(b => {
      b.fn = 6.4;
      b.fnCmd = 6.4;
      b.slipY = 0;
      b.velY = 0;
      b.dropped = false;
      b.dropVisY = 0;
      b.detectedAt = null;
      b.reacted = false;
      b.shearSignal = 0.15;
    });
  }

  function stepBeat2Sim(st, dt, p, stepCtx) {
    const safeDt = Math.min(0.05, Math.max(0.001, dt));
    const focus = (stepCtx && stepCtx.stepFocus) || "free";
    const isSlow = p.regime === "slow";
    const isOccluded = p.occlusion === "occluded";

    // Calm visual clock motion proportional to real control bandwidth (zero frame aliasing)
    st.bays.forEach((b, idx) => {
      const sp = RACE_SPECS[idx];
      b.clockPhase = (b.clockPhase + safeDt * sp.clockSpeed) % 1;
    });

    // Step 1 ("clocks"): stay in calm steady hold while sampling clocks tick visibly
    if (focus === "clocks") {
      st.sampleAccum += safeDt;
      if (st.sampleAccum >= 0.08) {
        st.sampleAccum = 0;
        st.fMinTrace.push(st.fMinCurr);
        if (st.fMinTrace.length > 72) st.fMinTrace.shift();
        st.bays.forEach(b => {
          b.trace.push(b.fn);
          if (b.trace.length > 72) b.trace.shift();
        });
      }
      return;
    }

    // Slowed ~2.5x–4x compared to v2.0 so slip onset and corrective windows are unmistakable
    const timeScale = isSlow ? 0.38 : (focus === "slip" ? 0.058 : 0.082);
    const physDtTotal = safeDt * timeScale;
    const subSteps = 8;
    const h = physDtTotal / subSteps;

    const mass = 0.50;
    const weight = mass * 9.81;
    const dropLimit = 0.018;

    for (let s = 0; s < subSteps; s++) {
      st.physT += h;

      if (st.physT >= st.disturbAt) {
        if (!st.disturbActive) {
          st.disturbActive = true;
          st.eventMarkers.push(71);
        }
        const elapsed = st.physT - st.disturbAt;
        if (!isSlow) {
          const ramp = Math.min(1, elapsed / 0.018);
          st.muCurr = 0.50 - 0.28 * ramp;
          st.fDistCurr = 2.6 * ramp;
        } else {
          const ramp = Math.min(1, elapsed / 1.35);
          st.muCurr = 0.50 - 0.19 * ramp;
          st.fDistCurr = 1.9 * ramp;
        }
      } else {
        st.muCurr = 0.50;
        st.fDistCurr = 0;
      }

      const load = weight + st.fDistCurr;
      st.fMinCurr = load / (2 * st.muCurr);

      st.bays.forEach((b, idx) => {
        const sp = RACE_SPECS[idx];
        const slipNeed = isOccluded ? 0.0055 : 0.0004;
        const canSense = sp.tactile
          ? (st.disturbActive && (st.fMinCurr > b.fn * 0.85))
          : (st.disturbActive && (isSlow
            ? (b.slipY >= slipNeed || (!isOccluded && (st.physT - st.disturbAt) > 0.14))
            : (b.slipY >= slipNeed || (!isOccluded && st.physT > st.disturbAt + 0.005))));

        if (canSense && b.detectedAt === null) {
          b.detectedAt = st.physT;
        }

        if (b.detectedAt !== null && !b.dropped) {
          const sinceDet = st.physT - b.detectedAt;
          if (sp.tactile) {
            if (sinceDet >= sp.delay) {
              b.reacted = true;
              b.fnCmd = Math.max(b.fnCmd, st.fMinCurr + 2.8);
            }
          } else if (sinceDet >= sp.delay) {
            b.reacted = true;
            const kStep = Math.floor((sinceDet - sp.delay) * sp.freq) + 1;
            if (sp.id === "skydive") {
              const desiredCap = Math.min(20.0, st.fMinCurr + 3.2);
              const stepTarget = Math.min(desiredCap, 6.4 + kStep * 3.4);
              b.fnCmd = Math.max(b.fnCmd, stepTarget);
            } else {
              b.fnCmd = Math.max(b.fnCmd, st.fMinCurr + 2.5);
            }
          }
        }

        const tauAct = sp.tactile ? 0.012 : 0.045;
        b.fn += (b.fnCmd - b.fn) * (1 - Math.exp(-h / tauAct));

        if (!b.dropped) {
          const maxFriction = 2 * st.muCurr * b.fn;
          b.shearSignal = st.disturbActive ? Math.min(1, load / Math.max(1, maxFriction)) : 0.15;
          if (load > maxFriction) {
            const acc = (load - maxFriction) / mass;
            b.velY += acc * h;
            b.slipY += b.velY * h;
          } else if (b.velY > 0) {
            const brake = Math.max(8, (maxFriction - load) / mass + 14);
            b.velY = Math.max(0, b.velY - brake * h);
            b.slipY += b.velY * h;
          }
          if (b.slipY >= dropLimit) {
            b.dropped = true;
            b.slipY = dropLimit;
          }
        } else {
          b.dropVisY = Math.min(1, b.dropVisY + safeDt * 0.95);
          b.shearSignal = 0;
        }
      });
    }

    st.sampleAccum += safeDt;
    if (st.sampleAccum >= 0.085) {
      st.sampleAccum = 0;
      st.fMinTrace.push(st.fMinCurr);
      if (st.fMinTrace.length > 72) st.fMinTrace.shift();
      st.bays.forEach(b => {
        b.trace.push(b.dropped ? 0.4 : b.fn);
        if (b.trace.length > 72) b.trace.shift();
      });
      st.eventMarkers = st.eventMarkers.map(m => m - 1).filter(m => m >= 0);
    }

    // Only auto-replay in free exploration step (Steps 2 & 3 hold their clear verdict!)
    if (focus === "free") {
      const loopDur = isSlow ? 2.8 : 0.42;
      if (st.physT > loopDur) {
        st.cycleResetTimer += safeDt;
        if (st.cycleResetTimer > 3.2) {
          triggerBeat2Disturbance(st);
        }
      }
    }
  }

  function renderBeat2(g, _t, p, S, ctx) {
    const P = S.P;
    const st = (ctx && ctx.sim) ? ctx.sim : createBeat2Sim(p);
    const isSlow = p.regime === "slow";
    const isOccluded = p.occlusion === "occluded";
    const hover = ctx ? ctx.hoverKey : null;
    const focus = (ctx && ctx.stepFocus) || "free";
    const bayW = 488, bayY = 156, bayH = 374;

    // ===== TOP 3 PARALLEL GRIPPER BAYS (x: 48..1548, y: 156..530) =====
    st.bays.forEach((b, idx) => {
      const sp = RACE_SPECS[idx];
      const bx = sp.bayX;
      const cx = bx + bayW / 2;

      const hoverDim = (hover === "vision" && sp.tactile) || (hover === "tactile" && !sp.tactile);
      const stepFocusHighlight =
        (focus === "slow" && sp.id === "skydive") ||
        (focus === "slip" && sp.tactile);
      const stepDim =
        (focus === "slow" && sp.tactile) ||
        (focus === "slip" && !sp.tactile && !b.dropped);
      const bayG = S.el("g", { opacity: hoverDim ? 0.42 : (stepDim ? 0.80 : 1) });

      bayG.appendChild(S.el("rect", {
        x: bx, y: bayY, width: bayW, height: bayH, rx: 11,
        fill: b.dropped ? "#FFF7F7" : "#FAFBFD",
        stroke: b.dropped ? P.red : (stepFocusHighlight ? sp.color : "#CBD5E1"),
        "stroke-width": b.dropped || stepFocusHighlight ? 2.4 : 1.4
      }));
      bayG.appendChild(S.el("rect", { x: bx, y: bayY, width: bayW, height: 6, rx: 3, fill: sp.color }));

      // Header title & KaTeX spec
      bayG.appendChild(S.el("text", {
        x: bx + 16, y: bayY + 29, fill: P.navy, "font-size": 16, "font-weight": 800
      }, sp.title));
      S.richText(bayG, {
        x: bx + 16, y: bayY + 35, w: bayW - 76, h: 24,
        text: sp.specRich, fontSize: 12.6, color: sp.color, align: "left", weight: 700, lineHeight: 1.2
      });

      // Sampling Clock Dial (spotlighted in Step 1!)
      const clkX = bx + bayW - 34, clkY = bayY + 33, clkR = 16;
      const clkG = S.el("g", { opacity: hover && hover !== "delay" ? 0.55 : 1 });
      if (focus === "clocks") {
        clkG.appendChild(S.el("circle", {
          cx: clkX, cy: clkY, r: clkR + 7, fill: sp.color, "fill-opacity": 0.14,
          stroke: sp.color, "stroke-width": 1.4, "stroke-dasharray": "4 3"
        }));
      }
      clkG.appendChild(S.el("circle", {
        cx: clkX, cy: clkY, r: clkR, fill: sp.pale, stroke: sp.color,
        "stroke-width": (hover === "delay" || focus === "clocks") ? 2.6 : 1.8
      }));
      const clkAng = (b.clockPhase * Math.PI * 2) - Math.PI / 2;
      clkG.appendChild(S.el("line", {
        x1: clkX, y1: clkY,
        x2: clkX + (clkR - 3) * Math.cos(clkAng),
        y2: clkY + (clkR - 3) * Math.sin(clkAng),
        stroke: sp.color, "stroke-width": 2.4, "stroke-linecap": "round"
      }));
      if (sp.tactile) {
        clkG.appendChild(S.el("circle", {
          cx: clkX, cy: clkY, r: clkR + 4, fill: "none",
          stroke: sp.color, "stroke-width": 1.2, "stroke-dasharray": "3 3", opacity: 0.7
        }));
      }
      S.hoverable(clkG, "delay", ctx);
      bayG.appendChild(clkG);

      bayG.appendChild(S.el("line", {
        x1: bx + 12, y1: bayY + 60, x2: bx + bayW - 12, y2: bayY + 60, stroke: P.rule, "stroke-width": 1
      }));

      // Status Pill
      let stBadge;
      if (b.dropped) {
        stBadge = { txt: "脱手坠落", col: P.red, bg: P.redPale };
      } else if (st.disturbActive && b.reacted && b.fn >= st.fMinCurr * 0.96) {
        stBadge = { txt: sp.id === "skydive" ? "流式跟稳" : "触觉截停", col: P.green, bg: P.greenPale };
      } else if (st.disturbActive && b.slipY > 0.0005) {
        stBadge = { txt: "滑移中", col: P.gold, bg: P.goldPale };
      } else {
        stBadge = { txt: "稳态抓持", col: P.teal, bg: P.tealPale };
      }
      drawRichPill(bayG, S, {
        x: bx + 16, y: bayY + 82, w: 94, h: 24,
        text: stBadge.txt, color: stBadge.col, bg: stBadge.bg, fontSize: 12.2
      });

      // Sensing modality note
      if (sp.tactile) {
        S.richText(bayG, {
          x: bx + bayW - 246, y: bayY + 72, w: 230, h: 30,
          text: isOccluded ? "触觉微滑 · 遮挡免疫（$10\\text{ ms}$）" : "触觉切向微滑 · 直接测剪切力",
          fontSize: 11.8, color: P.purple, align: "right", weight: 700, lineHeight: 1.25
        });
      } else {
        S.richText(bayG, {
          x: bx + bayW - 246, y: bayY + 72, w: 230, h: 30,
          text: isOccluded ? "接触面遮挡 · 纯视觉信道盲区" : (sp.id === "skydive" ? "外部 RGB 流 · $40\\text{ mm}$ 步进" : "外部 RGB · 离线重建点云"),
          fontSize: 11.8, color: isOccluded ? P.red : sp.color, align: "right", weight: 700, lineHeight: 1.25
        });
      }

      // ===== TWO-FINGER MECHANICAL GRIPPER =====
      const railY = bayY + 110;
      bayG.appendChild(S.el("rect", {
        x: cx - 94, y: railY - 8, width: 188, height: 18, rx: 5, fill: "#334155"
      }));
      bayG.appendChild(S.el("line", {
        x1: cx - 82, y1: railY + 1, x2: cx + 82, y2: railY + 1, stroke: "#94A3B8", "stroke-width": 2, "stroke-dasharray": "5 3"
      }));

      const cylW = 70, cylH = 96;
      const squeezePx = S.clamp((b.fn - 6.0) * 0.45, 0, 6);
      const jawGapHalf = cylW / 2 + 2 - squeezePx * 0.45;
      const jawTopY = railY + 10;
      const jawBotY = railY + 114;

      [-1, 1].forEach(dir => {
        const innerX = cx + dir * jawGapHalf;
        const outerX = cx + dir * (jawGapHalf + 18);
        const padX = dir < 0 ? innerX - 6 : innerX;
        const bodyX = Math.min(innerX, outerX);
        bayG.appendChild(S.el("rect", {
          x: bodyX, y: jawTopY, width: 18, height: jawBotY - jawTopY, rx: 4,
          fill: "#64748B", stroke: "#334155", "stroke-width": 1.4
        }));
        const padHot = sp.tactile && st.disturbActive && !b.dropped;
        bayG.appendChild(S.el("rect", {
          x: padX, y: jawBotY - 56, width: 6, height: 52, rx: 2,
          fill: padHot ? P.purple : "#1E293B"
        }));
        if (sp.tactile) {
          for (let ri = 0; ri < 5; ri++) {
            bayG.appendChild(S.el("circle", {
              cx: padX + 3, cy: jawBotY - 50 + ri * 10, r: padHot ? 2.4 : 1.7,
              fill: padHot ? "#FDE047" : "#A78BFA"
            }));
          }
        }
      });

      // Cylindrical Object (clickable to re-inject disturbance)
      const baseCylY = railY + 24;
      const slipPix = (b.slipY / 0.018) * 34;
      const dropPix = b.dropped ? b.dropVisY * 82 : 0;
      const cylY = Math.min(bayY + 320 - cylH, baseCylY + slipPix + dropPix);
      const cylG = S.el("g");
      cylG.appendChild(S.el("rect", {
        x: cx - cylW / 2, y: cylY, width: cylW, height: cylH, rx: 8,
        fill: b.dropped ? "#FECACA" : "#E2E8F0",
        stroke: b.dropped ? P.red : sp.color, "stroke-width": 2.3
      }));
      for (let gi = 0; gi < 4; gi++) {
        const gy = cylY + 18 + gi * 20;
        cylG.appendChild(S.el("line", {
          x1: cx - cylW / 2 + 6, y1: gy, x2: cx + cylW / 2 - 6, y2: gy,
          stroke: b.dropped ? P.redLight : "#94A3B8", "stroke-width": 1.4, opacity: 0.75
        }));
      }
      if (b.dropped) {
        cylG.appendChild(S.el("text", {
          x: cx, y: cylY + cylH / 2 + 5, fill: P.red, "font-size": 12.5, "font-weight": 800, "text-anchor": "middle"
        }, "已脱手"));
      } else {
        S.mathLabel(cylG, {
          x: cx, y: cylY + cylH / 2, tex: "0.5\\text{ kg}", size: 12.5, color: P.navy, anchor: "middle", w: 66, h: 24
        });
      }
      S.clickable(cylG, () => {
        triggerBeat2Disturbance(st, 0.18);
        if (ctx && ctx.rerender) ctx.rerender();
      });
      bayG.appendChild(cylG);

      // Visual Occlusion Shroud on pure-vision bays
      if (isOccluded && !sp.tactile) {
        bayG.appendChild(S.el("rect", {
          x: cx - 54, y: jawBotY - 56, width: 108, height: 54, rx: 6,
          fill: "#0F172A", "fill-opacity": 0.16, stroke: P.gold, "stroke-width": 1.5, "stroke-dasharray": "5 3"
        }));
        bayG.appendChild(S.el("text", {
          x: cx, y: jawBotY - 24, fill: P.gold, "font-size": 11.8, "font-weight": 800, "text-anchor": "middle"
        }, "遮挡盲区"));
      }

      // Live Grip Force Arrows F_n with KaTeX mathLabel
      if (!b.dropped) {
        const fnLen = S.clamp(18 + b.fn * 1.85, 22, 54);
        const arrY = jawBotY - 28;
        const mkr = sp.id === "astra" ? "arr-brand" : sp.id === "skydive" ? "arr-teal" : "arr-purple";
        S.arrow(bayG, {
          x1: cx - jawGapHalf - 20 - fnLen, y1: arrY,
          x2: cx - jawGapHalf - 20, y2: arrY,
          color: sp.color, width: 2.8, marker: mkr
        });
        S.mathLabel(bayG, {
          x: cx - jawGapHalf - 22 - fnLen / 2, y: arrY - 18, tex: "F_n",
          size: 14, color: sp.color, anchor: "middle", w: 40, h: 24
        });
        S.arrow(bayG, {
          x1: cx + jawGapHalf + 20 + fnLen, y1: arrY,
          x2: cx + jawGapHalf + 20, y2: arrY,
          color: sp.color, width: 2.8, marker: mkr
        });
      }

      // Downward load vector
      if (st.disturbActive && cylY + cylH < bayY + 286) {
        S.arrow(bayG, {
          x1: cx, y1: cylY + cylH + 3, x2: cx, y2: cylY + cylH + 28,
          color: P.red, width: 2.6, marker: "arr-red"
        });
        S.mathLabel(bayG, {
          x: cx + 10, y: cylY + cylH + 17, tex: "mg + F_{\\mathrm{d}}",
          size: 12.5, color: P.red, anchor: "start", w: 96, h: 24
        });
      }

      // Catch Pad Deck
      const padY = bayY + 322;
      bayG.appendChild(S.el("rect", {
        x: bx + 28, y: padY, width: bayW - 56, height: 10, rx: 4,
        fill: b.dropped ? "#FCA5A5" : "#CBD5E1"
      }));

      // Bay Footer Telemetry (100% KaTeX)
      S.richText(bayG, {
        x: bx + 12, y: bayY + bayH - 31, w: bayW - 24, h: 26,
        text: `$F_n = ${b.fn.toFixed(1)}\\text{ N}$ · 滑移 $${(b.slipY * 1000).toFixed(1)}\\text{ mm}$ · $\\tau = ${sp.delayTex}$`,
        fontSize: 12.8, color: b.dropped ? P.red : P.slate, align: "center", weight: 700, lineHeight: 1.2
      });

      S.hoverable(bayG, sp.tactile ? "tactile" : "vision", ctx);
      g.appendChild(bayG);
    });

    // ===== BOTTOM-LEFT LIVE OSCILLOSCOPE (x: 48..1050, y: 542..758) =====
    const ox = 48, oy = 542, ow = 1002, oh = 216;
    g.appendChild(S.el("rect", {
      x: ox, y: oy, width: ow, height: oh, rx: 11,
      fill: P.white, stroke: focus === "slip" ? P.purple : "#CBD5E1", "stroke-width": focus === "slip" ? 2.0 : 1.3
    }));
    S.richText(g, {
      x: ox + 16, y: oy + 8, w: 446, h: 26,
      text: "实时夹持力 $F_n(t)$ 与防滑下限 $F_{\\min} = (mg + F_{\\mathrm{d}})/(2\\mu)$",
      fontSize: 13.4, color: P.navy, align: "left", weight: 700, lineHeight: 1.2
    });

    const legItems = [
      { x: 522, lbl: "$F_{\\min}$ 防滑界", col: P.red, dashed: true, w: 104 },
      { x: 644, lbl: "Astra $0.3\\text{ Hz}$", col: "#1E40AF", w: 112 },
      { x: 772, lbl: "Skydive $3\\text{ Hz}$", col: "#0F766E", w: 118 },
      { x: 904, lbl: "触觉 $100\\text{ Hz}$", col: "#6D28D9", w: 118 }
    ];
    legItems.forEach(it => {
      g.appendChild(S.el("line", {
        x1: it.x, y1: oy + 20, x2: it.x + 20, y2: oy + 20,
        stroke: it.col, "stroke-width": 2.8, "stroke-dasharray": it.dashed ? "5 3" : undefined
      }));
      S.richText(g, {
        x: it.x + 24, y: oy + 9, w: it.w, h: 24,
        text: it.lbl, fontSize: 11.8, color: P.slate, align: "left", weight: 700, lineHeight: 1.2
      });
    });

    const px = ox + 54, py = oy + 40, pw = ow - 72, ph = oh - 66;
    const maxF = 24;
    const sxO = i => px + (i / 71) * pw;
    const syO = v => py + ph - (S.clamp(v, 0, maxF) / maxF) * ph;

    [0, 8, 16, 24].forEach(fv => {
      const yy = syO(fv);
      g.appendChild(S.el("line", { x1: px, y1: yy, x2: px + pw, y2: yy, stroke: "#E2E8F0", "stroke-width": 1 }));
      g.appendChild(S.el("text", {
        x: px - 8, y: yy + 4, fill: P.subtle, "font-size": 11.5, "text-anchor": "end",
        "font-family": "ui-monospace, Menlo, monospace"
      }, `${fv} N`));
    });

    const minPts = st.fMinTrace.map((v, i) => [sxO(i), syO(v)]);
    const dangerPoly = minPts.map(pt => `${pt[0].toFixed(1)},${pt[1].toFixed(1)}`).join(" ")
      + ` ${(px + pw).toFixed(1)},${(py + ph).toFixed(1)} ${px.toFixed(1)},${(py + ph).toFixed(1)}`;
    g.appendChild(S.el("polygon", { points: dangerPoly, fill: P.red, "fill-opacity": 0.08 }));

    st.eventMarkers.forEach(mi => {
      const ex = sxO(mi);
      g.appendChild(S.el("line", {
        x1: ex, y1: py, x2: ex, y2: py + ph, stroke: P.gold, "stroke-width": 1.6, "stroke-dasharray": "4 3"
      }));
      if (mi > 6 && mi < 64) {
        g.appendChild(S.el("text", { x: ex + 5, y: py + 13, fill: P.gold, "font-size": 11.2, "font-weight": 800 }, "扰动注入"));
      }
    });

    const dMin = minPts.map((pt, i) => `${i === 0 ? "M" : "L"} ${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`).join(" ");
    g.appendChild(S.el("path", { d: dMin, fill: "none", stroke: P.red, "stroke-width": 2.2, "stroke-dasharray": "6 4" }));

    st.bays.forEach((b, idx) => {
      const sp = RACE_SPECS[idx];
      const dPath = b.trace.map((v, i) => `${i === 0 ? "M" : "L"} ${sxO(i).toFixed(1)} ${syO(v).toFixed(1)}`).join(" ");
      g.appendChild(S.el("path", {
        d: dPath, fill: "none", stroke: sp.color,
        "stroke-width": sp.tactile ? 3.2 : 2.5, "stroke-linecap": "round", "stroke-linejoin": "round"
      }));
      g.appendChild(S.el("circle", { cx: px + pw, cy: syO(b.trace[b.trace.length - 1]), r: 4, fill: sp.color }));
    });

    const oscFoot = focus === "clocks"
      ? "稳态阶段：三者均维持 $F_n = 6.4\\text{ N} > F_{\\min} = 4.9\\text{ N}$"
      : isSlow
      ? "慢偏移模式（宽窗口演示 · 点击任意圆柱可再次注入扰动）"
      : "突发滑移模式（慢动作展开 $25\\text{ ms}$ 窗口 · 点击任意圆柱可再次注入扰动）";
    S.richText(g, {
      x: px, y: oy + oh - 23, w: pw, h: 22,
      text: oscFoot, fontSize: 12, color: P.subtle, align: "center", weight: 600, lineHeight: 1.2
    });

    // ===== BOTTOM-RIGHT CLOSING TIME WINDOW BAR (x: 1068..1552, y: 542..758) =====
    const wx = 1068, wy = 542, ww = 484, wh = 216;
    const winHighlight = focus === "slow" || focus === "slip";
    g.appendChild(S.el("rect", {
      x: wx, y: wy, width: ww, height: wh, rx: 11,
      fill: P.white, stroke: winHighlight ? P.gold : "#CBD5E1", "stroke-width": winHighlight ? 2.0 : 1.3
    }));
    S.richText(g, {
      x: wx + 16, y: wy + 8, w: ww - 32, h: 26,
      text: "纠偏窗口 $T_{\\mathrm{win}}$ 与三层时延 $\\tau_{\\mathrm{delay}}$（对数标尺）",
      fontSize: 13.8, color: P.navy, align: "left", weight: 700, lineHeight: 1.2
    });

    const bx0 = wx + 106, bw0 = ww - 124, by0 = wy + 42, bh0 = 112;
    const logLo = Math.log10(5), logHi = Math.log10(4000);
    const sxLog = ms => bx0 + ((Math.log10(S.clamp(ms, 5, 4000)) - logLo) / (logHi - logLo)) * bw0;

    const tWinMs = isSlow ? (isOccluded ? 260 : 900) : 28;
    const winX = sxLog(tWinMs);

    g.appendChild(S.el("rect", { x: bx0, y: by0, width: Math.max(0, winX - bx0), height: bh0, fill: P.greenPale }));
    g.appendChild(S.el("rect", { x: winX, y: by0, width: Math.max(0, bx0 + bw0 - winX), height: bh0, fill: P.redPale }));
    g.appendChild(S.el("rect", { x: bx0, y: by0, width: bw0, height: bh0, fill: "none", stroke: "#CBD5E1", "stroke-width": 1.1 }));

    const rows = [
      { lbl: "触觉 RL", ms: 10, col: "#6D28D9", disp: "10 ms" },
      { lbl: "Skydive", ms: 330, col: "#0F766E", disp: "330 ms" },
      { lbl: "Astra", ms: 2500, col: "#1E40AF", disp: "2.5 s" }
    ];
    rows.forEach((r, ri) => {
      const ry = by0 + 21 + ri * 35;
      const ok = r.ms <= tWinMs;
      const endX = sxLog(r.ms);
      g.appendChild(S.el("text", {
        x: bx0 - 10, y: ry + 5, fill: P.navy, "font-size": 12.6, "font-weight": 800, "text-anchor": "end"
      }, r.lbl));
      g.appendChild(S.el("rect", {
        x: bx0 + 2, y: ry - 9, width: Math.max(10, endX - bx0 - 2), height: 18, rx: 4,
        fill: ok ? r.col : P.redLight, opacity: ok ? 0.92 : 0.80
      }));
      const inside = endX + 54 > bx0 + bw0;
      g.appendChild(S.el("text", {
        x: inside ? endX - 6 : endX + 6, y: ry + 4,
        fill: inside ? "#FFFFFF" : (ok ? r.col : P.red),
        "font-size": 11.5, "font-weight": 800, "text-anchor": inside ? "end" : "start",
        "font-family": "ui-monospace, Menlo, monospace"
      }, r.disp));
    });

    // Vertical T_win boundary wall with KaTeX badge
    const winG = S.el("g");
    winG.appendChild(S.el("line", {
      x1: winX, y1: by0 - 4, x2: winX, y2: by0 + bh0 + 4,
      stroke: P.gold, "stroke-width": (hover === "twin" || winHighlight) ? 3.8 : 2.8, "stroke-dasharray": "5 3"
    }));
    const winRightSpace = (bx0 + bw0) - winX;
    S.mathLabel(winG, {
      x: winRightSpace > 118 ? winX + 6 : winX - 6,
      y: by0 + 13,
      tex: `T_{\\mathrm{win}} = ${tWinMs}\\text{ ms}`,
      size: 11.8, color: P.gold, anchor: winRightSpace > 118 ? "start" : "end", w: 114, h: 22,
      bg: "rgba(255,255,255,0.92)", border: P.gold, rx: 5
    });
    S.hoverable(winG, "twin", ctx);
    g.appendChild(winG);

    [10, 100, 1000].forEach(ms => {
      const tx = sxLog(ms);
      g.appendChild(S.el("text", {
        x: tx, y: by0 + bh0 + 17, fill: P.subtle, "font-size": 11.5, "text-anchor": "middle",
        "font-family": "ui-monospace, Menlo, monospace"
      }, ms >= 1000 ? "1 s" : `${ms} ms`));
    });

    const winSummary = !isSlow
      ? "突发滑移 $T_{\\mathrm{win}} = 28\\text{ ms}$：仅 $100\\text{ Hz}$ 触觉 RL 落入可截停区"
      : isOccluded
      ? "遮挡缩窄有效窗口至 $260\\text{ ms}$：仅触觉 RL 免疫纯视觉盲区"
      : "慢偏移 $T_{\\mathrm{win}} = 900\\text{ ms}$：Skydive ($3\\text{ Hz}$) 与触觉 RL 均可稳住";
    S.richText(g, {
      x: wx + 12, y: wy + wh - 27, w: ww - 24, h: 24,
      text: winSummary, fontSize: 12.2, color: !isSlow || isOccluded ? P.red : P.teal,
      align: "center", weight: 700, lineHeight: 1.2
    });

    // ===== BOTTOM LINKED EQUATION STRIP (y: 772..834) =====
    S.linkedEq(g, {
      x: 48, y: 772, w: 1504, h: 62, ctx, fontSize: 18.5,
      tokens: [
        { tex: "T_{\\mathrm{win}}", key: "twin", color: P.gold, bg: P.goldPale, w: 94 },
        { tex: "<", w: 38 },
        { tex: "\\tau_{\\mathrm{delay}}", key: "delay", color: P.red, bg: P.redPale, w: 96 },
        { tex: "\\implies", w: 54 },
        { text: "纯视觉闭环必失稳", key: "vision", color: P.brand, bg: P.pale, w: 210 },
        { text: "｜", w: 28 },
        { text: "$100\\text{ Hz}$ 触觉闭环稳态截停", key: "tactile", color: P.purple, bg: P.purplePale, w: 284 },
        { text: "（Westling & Johansson 1984）", w: 274 }
      ]
    });
  }

  /* ==========================================================================
     BEAT 3: 控制障碍函数（CBF）：安全集前向不变性与 QP 投影
     ========================================================================== */
  const B3 = {
    ax: 48, ay: 156, aw: 934, ah: 600,
    cx: 482, cy: 456,
    scale: 196,
    R: 1.12,
    kp: 0.68,
    uMax: 0.54,      // ~2.5x slower than v2.0 so boundary deflection is effortless to follow
    vScale: 225,     // keeps velocity arrows crisp and clearly legible at slow motion
    x0: 0.10,
    y0: -0.52,
    gx0: 1.56,
    gy0: 0.84
  };

  function b3ComputeControl(x1, x2, gx, gy, alpha, cbfOn) {
    let ux = B3.kp * (gx - x1);
    let uy = B3.kp * (gy - x2);
    const nNom = Math.hypot(ux, uy);
    if (nNom > B3.uMax) {
      ux = (ux / nNom) * B3.uMax;
      uy = (uy / nNom) * B3.uMax;
    }
    const uNom = [ux, uy];
    const h = B3.R * B3.R - (x1 * x1 + x2 * x2);

    // Exact CBF-QP for h(x) = R^2 - ||x||^2: -2 x^T u + alpha * h >= 0
    const a1 = 2 * x1, a2 = 2 * x2;
    const aSq = a1 * a1 + a2 * a2;
    const b = alpha * h;
    const dotNom = a1 * ux + a2 * uy;
    const viol = dotNom - b;

    let uSafe = [ux, uy];
    let intervened = false;
    if (cbfOn && viol > 0 && aSq > 1e-8) {
      const lam = viol / aSq;
      uSafe = [ux - lam * a1, uy - lam * a2];
      intervened = true;
    }

    const uApplied = cbfOn ? uSafe : uNom;
    const hDot = -(a1 * uApplied[0] + a2 * uApplied[1]);
    const cbfMargin = hDot + alpha * h;
    const qpDiff = Math.hypot(uSafe[0] - uNom[0], uSafe[1] - uNom[1]);

    return { h, uNom, uSafe, uApplied, hDot, cbfMargin, qpDiff, intervened };
  }

  function createBeat3Sim(_p) {
    const h0 = B3.R * B3.R - (B3.x0 * B3.x0 + B3.y0 * B3.y0);
    return {
      t: 0,
      x: B3.x0,
      y: B3.y0,
      gx: B3.gx0,
      gy: B3.gy0,
      h0,
      trail: [[B3.x0, B3.y0]],
      hHist: [h0],
      boundHist: [h0],
      crossPoint: null,
      crossHistIdx: null,
      histAccum: 0
    };
  }

  function resetBeat3Robot(st, gx, gy) {
    st.t = 0;
    st.x = B3.x0;
    st.y = B3.y0;
    if (gx !== undefined) st.gx = gx;
    if (gy !== undefined) st.gy = gy;
    st.h0 = B3.R * B3.R - (st.x * st.x + st.y * st.y);
    st.trail = [[st.x, st.y]];
    st.hHist = [st.h0];
    st.boundHist = [st.h0];
    st.crossPoint = null;
    st.crossHistIdx = null;
    st.histAccum = 0;
  }

  function stepBeat3Sim(st, dt, p, stepCtx) {
    const safeDt = Math.min(0.05, Math.max(0.001, dt));
    const focus = (stepCtx && stepCtx.stepFocus) || "free";
    const cbfOn = p.cbfMode === "on";
    const alpha = p.alpha;

    // Step 1 ("setup"): keep robot calm near center to introduce safe set & u_nom cleanly
    if (focus === "setup") {
      st.t += safeDt;
      return;
    }

    const subSteps = 4;
    const hStep = safeDt / subSteps;

    for (let s = 0; s < subSteps; s++) {
      const prevH = B3.R * B3.R - (st.x * st.x + st.y * st.y);
      st.t += hStep;
      const ctrl = b3ComputeControl(st.x, st.y, st.gx, st.gy, alpha, cbfOn);
      st.x = clampVal(st.x + ctrl.uApplied[0] * hStep, -2.05, 2.38);
      st.y = clampVal(st.y + ctrl.uApplied[1] * hStep, -1.36, 1.36);
      const nextH = B3.R * B3.R - (st.x * st.x + st.y * st.y);
      if (prevH >= 0 && nextH < 0 && !st.crossPoint) {
        st.crossPoint = [st.x, st.y];
        st.crossHistIdx = st.hHist.length;
      }
    }

    st.histAccum += safeDt;
    if (st.histAccum >= 0.06) {
      st.histAccum = 0;
      st.trail.push([st.x, st.y]);
      if (st.trail.length > 145) st.trail.shift();

      const hCur = B3.R * B3.R - (st.x * st.x + st.y * st.y);
      st.hHist.push(hCur);
      st.boundHist.push(Math.max(0, st.h0) * Math.exp(-alpha * st.t));
      if (st.hHist.length > 135) {
        st.hHist.shift();
        st.boundHist.shift();
        if (st.crossHistIdx !== null) st.crossHistIdx = Math.max(0, st.crossHistIdx - 1);
      }
    }
  }

  function renderBeat3(g, _t, p, S, ctx) {
    const P = S.P;
    const st = (ctx && ctx.sim) ? ctx.sim : createBeat3Sim(p);
    const cbfOn = p.cbfMode === "on";
    const alpha = p.alpha;
    const hover = ctx ? ctx.hoverKey : null;
    const focus = (ctx && ctx.stepFocus) || "free";
    const isFree = focus === "free";

    const sx = wx => B3.cx + wx * B3.scale;
    const sy = wy => B3.cy - wy * B3.scale;
    const wxFromPx = px => (px - B3.cx) / B3.scale;
    const wyFromPx = py => (B3.cy - py) / B3.scale;

    const ctrl = b3ComputeControl(st.x, st.y, st.gx, st.gy, alpha, cbfOn);
    const safeNow = ctrl.h >= -1e-3;
    const rPx = B3.R * B3.scale;

    // ===== LEFT 2D STATE-SPACE ARENA (x: 48..982, y: 156..756) =====
    g.appendChild(S.el("rect", {
      x: B3.ax, y: B3.ay, width: B3.aw, height: B3.ah, rx: 12,
      fill: "#FFF1F2", stroke: "#CBD5E1", "stroke-width": 1.4
    }));

    const clipId = "b3-arena-clip";
    const cp = S.el("clipPath", { id: clipId });
    cp.appendChild(S.el("rect", { x: B3.ax + 1, y: B3.ay + 1, width: B3.aw - 2, height: B3.ah - 2, rx: 11 }));
    g.appendChild(cp);

    const arenaInner = S.el("g", { "clip-path": `url(#${clipId})` });
    for (let d = -620; d < 1050; d += 38) {
      arenaInner.appendChild(S.el("line", {
        x1: B3.ax + d, y1: B3.ay, x2: B3.ax + d + 600, y2: B3.ay + 600,
        stroke: P.redLight, "stroke-width": 1.1, opacity: 0.08
      }));
    }

    // Safe Disk C = {x : h(x) >= 0}
    const safeG = S.el("g", { opacity: hover && hover !== "hbar" ? 0.65 : 1 });
    safeG.appendChild(S.el("circle", {
      cx: B3.cx, cy: B3.cy, r: rPx,
      fill: "#F0FDFA", stroke: P.teal, "stroke-width": (hover === "hbar" || focus === "setup") ? 4.2 : 3.0
    }));
    [0.55, 0.85].forEach(frac => {
      safeG.appendChild(S.el("circle", {
        cx: B3.cx, cy: B3.cy, r: rPx * frac,
        fill: "none", stroke: P.tealLight, "stroke-width": 1.1, "stroke-dasharray": "5 5", opacity: 0.42
      }));
    });
    S.hoverable(safeG, "hbar", ctx);
    arenaInner.appendChild(safeG);

    arenaInner.appendChild(S.el("line", { x1: B3.ax, y1: B3.cy, x2: B3.ax + B3.aw, y2: B3.cy, stroke: "#CBD5E1", "stroke-width": 1.1 }));
    arenaInner.appendChild(S.el("line", { x1: B3.cx, y1: B3.ay, x2: B3.cx, y2: B3.ay + B3.ah, stroke: "#CBD5E1", "stroke-width": 1.1 }));

    // Calm, uncluttered 2D vector field
    const vfG = S.el("g", { opacity: focus === "setup" ? 0.35 : 0.68 });
    S.vectorField(vfG, {
      x: B3.ax + 16, y: B3.ay + 16, w: B3.aw - 32, h: B3.ah - 32,
      xMin: -2.13, xMax: 2.47, yMin: -1.45, yMax: 1.45,
      cols: 13, rows: 9, maxLen: 20,
      fn(vx, vy) {
        const res = b3ComputeControl(vx, vy, st.gx, st.gy, alpha, cbfOn);
        return res.uApplied;
      },
      colorFn(vx, vy) {
        const hv = B3.R * B3.R - (vx * vx + vy * vy);
        if (hv < 0) return cbfOn ? "#DC2626" : "#EF4444";
        return cbfOn ? "#0F766E" : "#3B82F6";
      }
    });
    arenaInner.appendChild(vfG);

    // Clean KaTeX Zone Pills (zero overlaps)
    drawRichPill(arenaInner, S, {
      x: B3.cx, y: B3.cy - rPx + 24, w: 238, h: 28,
      text: "安全集 $\\mathcal{C} = \\{x : h(x) \\ge 0\\}$",
      color: P.teal, bg: "rgba(240,253,250,0.92)", fontSize: 13, anchor: "middle"
    });
    drawRichPill(arenaInner, S, {
      x: B3.ax + B3.aw - 14, y: B3.ay + 24, w: 196, h: 28,
      text: "碰撞禁区 $h(x) < 0$",
      color: P.red, bg: "rgba(254,242,242,0.94)", fontSize: 13, anchor: "end"
    });
    const arenaHint = isFree
      ? "拖拽红靶 $x_{\\mathrm{goal}}$ 探索流场与投影"
      : focus === "setup"
      ? "① 标称指令 $u_{\\mathrm{nom}}$ 直指边界外侧"
      : focus === "unsafe"
      ? "② 无 CBF 护栏：轨迹穿透 $\\partial\\mathcal{C}$ 越界"
      : "③ CBF-QP 实时半平面投影：切向滑行保安全";
    drawRichPill(arenaInner, S, {
      x: B3.ax + 14, y: B3.ay + 24, w: 296, h: 28,
      text: arenaHint, color: P.navy, bg: "rgba(255,255,255,0.92)", fontSize: 12.6, anchor: "start"
    });

    // Trajectory trail
    if (st.trail.length >= 2) {
      const trD = st.trail.map((pt, i) => `${i === 0 ? "M" : "L"} ${sx(pt[0]).toFixed(1)} ${sy(pt[1]).toFixed(1)}`).join(" ");
      arenaInner.appendChild(S.el("path", {
        d: trD, fill: "none", stroke: safeNow ? P.teal : P.red,
        "stroke-width": 3.6, "stroke-linecap": "round", "stroke-linejoin": "round", opacity: 0.78
      }));
    }

    // Mark unsafe boundary crossing point clearly when CBF is OFF
    if (st.crossPoint && !cbfOn) {
      const cxP = sx(st.crossPoint[0]), cyP = sy(st.crossPoint[1]);
      arenaInner.appendChild(S.el("circle", { cx: cxP, cy: cyP, r: 14, fill: P.red, "fill-opacity": 0.20 }));
      arenaInner.appendChild(S.el("circle", { cx: cxP, cy: cyP, r: 5.5, fill: P.red, stroke: P.white, "stroke-width": 2 }));
      drawRichPill(arenaInner, S, {
        x: cxP - 14, y: cyP + 26, w: 146, h: 24,
        text: "越界点 $h(x)=0$", color: P.red, bg: "rgba(255,255,255,0.94)", fontSize: 11.8, anchor: "end"
      });
    }

    // Live Tangent Half-Space Barrier Line at Robot x(t) (shown in CBF step & free mode when CBF ON)
    const rxPx = sx(st.x), ryPx = sy(st.y);
    const rNorm = Math.hypot(st.x, st.y);
    const showBarrier = cbfOn && focus !== "setup" && rNorm > 0.14 && (ctrl.intervened || ctrl.h < 0.62);

    if (showBarrier) {
      const urx = st.x / rNorm, ury = st.y / rNorm;
      const utx = -ury, uty = urx;
      const uRadMax = (alpha * ctrl.h) / (2 * rNorm);
      const hpx = rxPx + urx * uRadMax * B3.vScale;
      const hpy = ryPx - ury * uRadMax * B3.vScale;
      const halfSpan = 160;
      const txScreen = utx * halfSpan, tyScreen = -uty * halfSpan;

      const barG = S.el("g", { opacity: hover && hover !== "hdot" ? 0.45 : 1 });
      barG.appendChild(S.el("line", {
        x1: hpx - txScreen, y1: hpy - tyScreen,
        x2: hpx + txScreen, y2: hpy + tyScreen,
        stroke: P.purple, "stroke-width": (hover === "hdot" || focus === "cbf") ? 3.8 : 2.8,
        "stroke-dasharray": "8 4"
      }));
      const lblPx = S.clamp(hpx - txScreen * 0.52, B3.ax + 128, B3.ax + B3.aw - 128);
      const lblPy = S.clamp(hpy - tyScreen * 0.52, B3.ay + 66, B3.ay + B3.ah - 62);
      drawRichPill(barG, S, {
        x: lblPx, y: lblPy, w: 236, h: 26,
        text: "切向半平面 $\\dot{h}(x,u) + \\alpha h(x) = 0$",
        color: P.purple, bg: "rgba(255,255,255,0.94)", fontSize: 12, anchor: "middle"
      });
      S.hoverable(barG, "hdot", ctx);
      arenaInner.appendChild(barG);
    }

    // Nominal Velocity Vector u_nom (Brand Blue)
    const nomEndX = rxPx + ctrl.uNom[0] * B3.vScale;
    const nomEndY = ryPx - ctrl.uNom[1] * B3.vScale;
    const nomG = S.el("g", { opacity: hover && hover !== "unom" ? 0.35 : 1 });
    if (Math.hypot(ctrl.uNom[0], ctrl.uNom[1]) > 0.03) {
      S.arrow(nomG, {
        x1: rxPx, y1: ryPx, x2: nomEndX, y2: nomEndY,
        color: P.brand, width: (hover === "unom" || focus === "setup") ? 4.4 : 3.2,
        marker: "arr-brand", dashed: cbfOn && focus !== "setup" && ctrl.intervened
      });
      S.mathLabel(nomG, {
        x: nomEndX + (ctrl.uNom[0] >= 0 ? 18 : -18),
        y: nomEndY - 14,
        tex: "u_{\\mathrm{nom}}", size: 15, color: P.brand, anchor: "middle", w: 62, h: 26,
        bg: "rgba(255,255,255,0.92)", border: P.brand, rx: 6
      });
    }
    S.hoverable(nomG, "unom", ctx);
    arenaInner.appendChild(nomG);

    // CBF-QP Projected Safe Vector u* + Orthogonal Projection Vector
    if (cbfOn && focus !== "setup") {
      const safeEndX = rxPx + ctrl.uSafe[0] * B3.vScale;
      const safeEndY = ryPx - ctrl.uSafe[1] * B3.vScale;

      if (ctrl.intervened && ctrl.qpDiff > 0.025) {
        const qpG = S.el("g", { opacity: hover && hover !== "qp" ? 0.45 : 1 });
        S.arrow(qpG, {
          x1: nomEndX, y1: nomEndY, x2: safeEndX, y2: safeEndY,
          color: P.gold, width: (hover === "qp" || focus === "cbf") ? 3.6 : 2.6,
          marker: "arr-gold", dashed: true
        });
        S.richText(qpG, {
          x: (nomEndX + safeEndX) / 2 - 44, y: (nomEndY + safeEndY) / 2 + 6, w: 88, h: 24,
          text: "QP 投影", fontSize: 12.2, color: P.gold, align: "center", weight: 700,
          bg: "rgba(255,255,255,0.90)", border: P.gold, rx: 5
        });
        S.hoverable(qpG, "qp", ctx);
        arenaInner.appendChild(qpG);
      }

      const safeVecG = S.el("g", { opacity: hover && hover !== "usafe" ? 0.35 : 1 });
      if (Math.hypot(ctrl.uSafe[0], ctrl.uSafe[1]) > 0.03) {
        S.arrow(safeVecG, {
          x1: rxPx, y1: ryPx, x2: safeEndX, y2: safeEndY,
          color: P.teal, width: (hover === "usafe" || focus === "cbf") ? 4.6 : 3.8,
          marker: "arr-teal"
        });
        S.mathLabel(safeVecG, {
          x: safeEndX + (ctrl.uSafe[0] >= 0 ? -16 : 16),
          y: safeEndY - 18,
          tex: "u^\\star", size: 15.5, color: P.teal, anchor: "middle", w: 46, h: 26,
          bg: "rgba(255,255,255,0.92)", border: P.teal, rx: 6
        });
      }
      S.hoverable(safeVecG, "usafe", ctx);
      arenaInner.appendChild(safeVecG);
    }

    // Robot End-Effector Particle x(t)
    if (!safeNow) {
      arenaInner.appendChild(S.el("circle", { cx: rxPx, cy: ryPx, r: 24, fill: P.red, "fill-opacity": 0.22 }));
    }
    arenaInner.appendChild(S.el("circle", {
      cx: rxPx, cy: ryPx, r: 11.5,
      fill: safeNow ? P.teal : P.red, stroke: P.white, "stroke-width": 3, filter: "url(#rlm-shadow)"
    }));
    S.richText(arenaInner, {
      x: rxPx - 64, y: ryPx + 14, w: 128, h: 26,
      text: safeNow ? "末端 $x(t)$" : "越界碰撞",
      fontSize: 12.8, color: safeNow ? P.navy : P.red, align: "center", weight: 700
    });

    // Target x_goal (draggable handle unlocked in Step 4; crisp marker in Steps 1–3)
    const gxPx = sx(st.gx), gyPx = sy(st.gy);
    const goalInside = (B3.R * B3.R - (st.gx * st.gx + st.gy * st.gy)) >= 0;
    if (isFree) {
      S.draggable(arenaInner, {
        id: "cbf_goal_handle",
        x: gxPx,
        y: gyPx,
        r: 13.5,
        color: goalInside ? P.brand : P.red,
        label: goalInside ? "目标 $x_{\\mathrm{goal}}$（安全区）" : "目标 $x_{\\mathrm{goal}}$（禁区）",
        pulse: !(ctx && ctx.isThumbnail),
        ctx,
        onDrag(svgX, svgY) {
          const clX = S.clamp(svgX, B3.ax + 44, B3.ax + B3.aw - 44);
          const clY = S.clamp(svgY, B3.ay + 54, B3.ay + B3.ah - 44);
          st.gx = wxFromPx(clX);
          st.gy = wyFromPx(clY);
        }
      });
    } else {
      arenaInner.appendChild(S.el("circle", {
        cx: gxPx, cy: gyPx, r: 19, fill: P.red, "fill-opacity": 0.14, stroke: P.red, "stroke-width": 1.4, "stroke-dasharray": "4 3"
      }));
      arenaInner.appendChild(S.el("circle", {
        cx: gxPx, cy: gyPx, r: 11, fill: P.red, stroke: P.white, "stroke-width": 2.6
      }));
      arenaInner.appendChild(S.el("circle", { cx: gxPx, cy: gyPx, r: 3.2, fill: P.white }));
      S.richText(arenaInner, {
        x: gxPx - 80, y: gyPx - 44, w: 160, h: 26,
        text: "目标 $x_{\\mathrm{goal}}$（禁区）", fontSize: 13.2, color: P.red, align: "center", weight: 700
      });
    }

    // Bottom live coordinate readout inside arena (100% KaTeX)
    arenaInner.appendChild(S.el("rect", {
      x: B3.ax + 12, y: B3.ay + B3.ah - 38, width: 540, height: 28, rx: 7,
      fill: "rgba(255,255,255,0.92)", stroke: "#E2E8F0"
    }));
    S.richText(arenaInner, {
      x: B3.ax + 22, y: B3.ay + B3.ah - 34, w: 520, h: 24,
      text: `$x = (${st.x.toFixed(2)},\\,${st.y.toFixed(2)})$ · $h(x) = ${ctrl.h >= 0 ? "+" : ""}${ctrl.h.toFixed(2)}$ · $\\dot{h} + \\alpha h = ${ctrl.cbfMargin >= 0 ? "+" : ""}${ctrl.cbfMargin.toFixed(2)}$`,
      fontSize: 12.6, color: P.navy, align: "left", weight: 700, lineHeight: 1.2
    });

    g.appendChild(arenaInner);

    // ===== RIGHT PROOF & TELEMETRY PANEL (x: 1002..1552, y: 156..756) =====
    const px0 = 1002, py0 = 156, pw0 = 550, ph0 = 600;
    g.appendChild(S.el("rect", {
      x: px0, y: py0, width: pw0, height: ph0, rx: 12,
      fill: P.white, stroke: "#CBD5E1", "stroke-width": 1.3
    }));

    const pBadge = !safeNow
      ? { txt: "安全破坏 · 轨迹越出 $\\mathcal{C}$（$h(x) < 0$）", col: P.red, bg: P.redPale }
      : (cbfOn && focus !== "setup" && ctrl.intervened)
      ? { txt: "CBF-QP 实时拦截 · 贴界切向滑行", col: P.teal, bg: P.tealPale }
      : cbfOn
      ? { txt: "CBF-QP 就绪 · 前向不变（$h(x) \\ge 0$）", col: P.green, bg: P.greenPale }
      : { txt: "CBF 已关闭 · 标称策略无护栏运行", col: P.gold, bg: P.goldPale };

    drawRichPill(g, S, {
      x: px0 + pw0 / 2, y: py0 + 28, w: 344, h: 32,
      text: pBadge.txt, color: pBadge.col, bg: pBadge.bg, fontSize: 13.6, anchor: "middle"
    });

    // Live Barrier Function Plot: h(x(t)) vs Theoretical Lower Bound h(x_0)e^{-alpha t}
    const hx = px0 + 18, hy = py0 + 54, hw = pw0 - 36, hh = 204;
    const plotHot = focus === "unsafe" || focus === "cbf";
    const hPlotG = S.el("g", { opacity: hover && hover !== "hbar" ? 0.55 : 1 });
    hPlotG.appendChild(S.el("rect", {
      x: hx, y: hy, width: hw, height: hh, rx: 10, fill: "#F8FAFC",
      stroke: plotHot ? (safeNow ? P.teal : P.red) : "#E2E8F0", "stroke-width": plotHot ? 1.8 : 1.2
    }));
    S.richText(hPlotG, {
      x: hx + 12, y: hy + 8, w: 380, h: 26,
      text: "障碍函数 $h(x(t))$ 与指数下界 $h(x_0)e^{-\\alpha t}$",
      fontSize: 13.6, color: P.navy, align: "left", weight: 700, lineHeight: 1.2
    });
    S.tex(hPlotG, {
      x: hx + hw - 118, y: hy + 6, w: 106, h: 28,
      tex: `h = ${ctrl.h >= 0 ? "+" : ""}${ctrl.h.toFixed(2)}`,
      fontSize: 14, color: safeNow ? P.teal : P.red, align: "right"
    });

    const inX = hx + 46, inY = hy + 38, inW = hw - 62, inH = hh - 56;
    const hMin = -0.9, hMax = 1.25;
    const syH = v => inY + inH - ((S.clamp(v, hMin, hMax) - hMin) / (hMax - hMin)) * inH;
    const yZero = syH(0);

    // Danger red band below h = 0
    hPlotG.appendChild(S.el("rect", {
      x: inX, y: yZero, width: inW, height: Math.max(0, inY + inH - yZero), fill: P.red, "fill-opacity": 0.10
    }));
    hPlotG.appendChild(S.el("line", {
      x1: inX, y1: yZero, x2: inX + inW, y2: yZero, stroke: P.red, "stroke-width": 1.8, "stroke-dasharray": "5 4"
    }));
    [-0.5, 0, 0.5, 1.0].forEach(hv => {
      const yy = syH(hv);
      hPlotG.appendChild(S.el("line", { x1: inX, y1: yy, x2: inX + inW, y2: yy, stroke: "#E2E8F0", "stroke-width": 0.9 }));
      hPlotG.appendChild(S.el("text", {
        x: inX - 6, y: yy + 4, fill: hv === 0 ? P.red : P.subtle, "font-size": 11, "text-anchor": "end",
        "font-family": "ui-monospace, Menlo, monospace"
      }, hv.toFixed(1)));
    });

    // Plot Gronwall theoretical envelope lightly across full horizon in CBF mode
    const horizPts = 115;
    const sxFix = i => inX + (i / Math.max(1, horizPts - 1)) * inW;
    if (cbfOn) {
      const envPts = [];
      for (let i = 0; i < horizPts; i++) {
        const ti = i * 0.065;
        const bv = Math.max(0, st.h0) * Math.exp(-alpha * ti);
        envPts.push(`${i === 0 ? "M" : "L"} ${sxFix(i).toFixed(1)} ${syH(bv).toFixed(1)}`);
      }
      hPlotG.appendChild(S.el("path", {
        d: envPts.join(" "), fill: "none", stroke: P.gold, "stroke-width": 2.0, "stroke-dasharray": "5 3", opacity: 0.85
      }));
      // Inline mini legend at top-right of plot area
      hPlotG.appendChild(S.el("line", { x1: inX + inW - 186, y1: inY + 12, x2: inX + inW - 166, y2: inY + 12, stroke: P.teal, "stroke-width": 2.8 }));
      S.mathLabel(hPlotG, { x: inX + inW - 162, y: inY + 12, tex: "h(x(t))", size: 11.4, color: P.teal, anchor: "start", w: 62, h: 20 });
      hPlotG.appendChild(S.el("line", { x1: inX + inW - 96, y1: inY + 12, x2: inX + inW - 76, y2: inY + 12, stroke: P.gold, "stroke-width": 2.0, "stroke-dasharray": "4 3" }));
      S.mathLabel(hPlotG, { x: inX + inW - 72, y: inY + 12, tex: "h(x_0)e^{-\\alpha t}", size: 11.4, color: P.gold, anchor: "start", w: 80, h: 20 });
    }

    // Actual h(x(t)) curve drawing smoothly left-to-right
    const nH = st.hHist.length;
    const denom = Math.max(horizPts - 1, nH - 1);
    const sxH = i => inX + (i / Math.max(1, denom)) * inW;
    if (nH >= 2) {
      const dActual = st.hHist.map((v, i) => `${i === 0 ? "M" : "L"} ${sxH(i).toFixed(1)} ${syH(v).toFixed(1)}`).join(" ");
      hPlotG.appendChild(S.el("path", {
        d: dActual, fill: "none", stroke: safeNow ? P.teal : P.red, "stroke-width": 3.0, "stroke-linecap": "round"
      }));
      const lastVal = st.hHist[nH - 1];
      hPlotG.appendChild(S.el("circle", { cx: sxH(nH - 1), cy: syH(lastVal), r: 4.5, fill: safeNow ? P.teal : P.red }));
    } else {
      hPlotG.appendChild(S.el("circle", { cx: sxH(0), cy: syH(st.h0), r: 4.8, fill: P.teal }));
    }

    // Mark crossing point on h(x(t)) curve when unsafe crossing happened!
    if (!cbfOn && st.crossHistIdx !== null && st.crossHistIdx < nH) {
      const cxH = sxH(st.crossHistIdx);
      hPlotG.appendChild(S.el("circle", { cx: cxH, cy: yZero, r: 9, fill: P.red, "fill-opacity": 0.22 }));
      hPlotG.appendChild(S.el("circle", { cx: cxH, cy: yZero, r: 4.5, fill: P.red, stroke: P.white, "stroke-width": 1.8 }));
      S.richText(hPlotG, {
        x: S.clamp(cxH + 8, inX + 80, inX + inW - 118), y: yZero + 6, w: 112, h: 22,
        text: "越界跌穿 $h=0$", fontSize: 11.4, color: P.red, align: "left", weight: 700
      });
    }

    S.richText(hPlotG, { x: inX + 6, y: yZero - 22, w: 110, h: 20, text: "安全区 $h \\ge 0$", fontSize: 11.4, color: P.teal, weight: 700 });
    S.richText(hPlotG, { x: inX + 6, y: yZero + 5, w: 110, h: 20, text: "越界区 $h < 0$", fontSize: 11.4, color: P.red, weight: 700 });
    S.hoverable(hPlotG, "hbar", ctx);
    g.appendChild(hPlotG);

    // Middle Decluttered Telemetry Strip (y: 428..518)
    const midY = py0 + 274;
    const qpActive = cbfOn && focus !== "setup";
    const qpGaugeG = drawKaTeXMeter(g, S, {
      x: px0 + 22, y: midY, w: 264,
      label: "QP 干预 $\\|u^\\star - u_{\\mathrm{nom}}\\|$",
      valueTex: `${(qpActive ? ctrl.qpDiff : 0).toFixed(2)}`,
      frac: (qpActive ? ctrl.qpDiff : 0) / 0.65,
      color: (qpActive && ctrl.intervened) ? P.gold : P.teal,
      subLeft: `$\\|u_{\\mathrm{nom}}\\| = ${Math.hypot(ctrl.uNom[0], ctrl.uNom[1]).toFixed(2)}$`,
      subRight: `$\\|u^\\star\\| = ${Math.hypot(ctrl.uApplied[0], ctrl.uApplied[1]).toFixed(2)}$`
    });
    S.hoverable(qpGaugeG, "qp", ctx);

    // Right compact margin & alpha box
    const boxX = px0 + 306, boxW = pw0 - 324;
    g.appendChild(S.el("rect", {
      x: boxX, y: midY - 2, width: boxW, height: 74, rx: 9,
      fill: "#F8FAFC", stroke: "#E2E8F0", "stroke-width": 1.1
    }));
    S.richText(g, {
      x: boxX + 12, y: midY + 8, w: boxW - 24, h: 26,
      text: `安全裕度 $\\dot{h} + \\alpha h = ${ctrl.cbfMargin >= 0 ? "+" : ""}${ctrl.cbfMargin.toFixed(2)}$`,
      fontSize: 13, color: ctrl.cbfMargin >= -1e-3 ? P.green : P.red, align: "left", weight: 700
    });
    S.richText(g, {
      x: boxX + 12, y: midY + 38, w: boxW - 24, h: 26,
      text: `衰减率 $\\alpha = ${alpha.toFixed(1)}$（越小越早减速）`,
      fontSize: 12.4, color: P.subtle, align: "left", weight: 600
    });

    // Bottom 3-Step Forward Invariance Proof Strip (y: 528..744)
    g.appendChild(S.el("line", {
      x1: px0 + 18, y1: py0 + 366, x2: px0 + pw0 - 18, y2: py0 + 366, stroke: P.rule, "stroke-width": 1.2
    }));
    const proofSteps = [
      {
        col: P.purple,
        active: focus === "cbf",
        title: "① 边界切向条件（Nagumo 定理）",
        desc: "当轨迹逼近边界 $\\partial\\mathcal{C}$（$h=0$），约束退化为 $\\dot{h}(x,u) \\ge 0$，速度矢量不指向集外。"
      },
      {
        col: P.teal,
        active: focus === "cbf" || focus === "unsafe",
        title: "② Gronwall 指数安全下界",
        desc: "由 $\\dot{h} \\ge -\\alpha h$ 积分得 $h(x(t)) \\ge h(x_0)e^{-\\alpha t} \\ge 0$，确保硬前向不变性。"
      },
      {
        col: P.gold,
        active: focus === "cbf" || focus === "free",
        title: "③ 最小干预二次规划（CBF-QP）",
        desc: "在安全半平面内求解距 $u_{\\mathrm{nom}}$ 最近的 $u^\\star$，兼顾任务性能与零越界底线。"
      }
    ];
    proofSteps.forEach((sp, si) => {
      const syItem = py0 + 382 + si * 70;
      if (sp.active && focus === "cbf") {
        g.appendChild(S.el("rect", {
          x: px0 + 16, y: syItem - 4, width: pw0 - 32, height: 60, rx: 8,
          fill: "#F8FAFC", stroke: sp.col, "stroke-opacity": 0.35, "stroke-width": 1.1
        }));
      }
      g.appendChild(S.el("rect", { x: px0 + 22, y: syItem + 2, width: 4.5, height: 48, rx: 2, fill: sp.col }));
      g.appendChild(S.el("text", { x: px0 + 36, y: syItem + 17, fill: P.navy, "font-size": 13.8, "font-weight": 800 }, sp.title));
      S.richText(g, {
        x: px0 + 36, y: syItem + 24, w: pw0 - 56, h: 36,
        text: sp.desc, fontSize: 12.6, color: P.muted, align: "left", weight: 500, lineHeight: 1.32
      });
    });

    // ===== BOTTOM LINKED EQUATION STRIP (y: 772..834) =====
    S.linkedEq(g, {
      x: 48, y: 772, w: 1504, h: 62, ctx, fontSize: 18.5,
      tokens: [
        { tex: "\\min_{u}\\;\\|u - u_{\\mathrm{nom}}\\|^2", key: "qp", color: P.gold, bg: P.goldPale, w: 236 },
        { tex: "\\text{s.t.}", w: 58 },
        { tex: "\\dot{h}(x,u)", key: "hdot", color: P.purple, bg: P.purplePale, w: 118 },
        { tex: "+", w: 36 },
        { tex: "\\alpha\\,h(x)", key: "hbar", color: P.green, bg: P.greenPale, w: 112 },
        { tex: "\\ge 0", w: 66 },
        { tex: "\\implies", w: 54 },
        { tex: "h(x(t)) \\ge h(x_0)e^{-\\alpha t} \\ge 0", key: "usafe", color: P.teal, bg: P.tealPale, w: 320 }
      ]
    });
  }

  /* ==========================================================================
     BEAT 4: 随堂数学自测背景帧
     ========================================================================== */
  function renderBeat4(g, _t, _p, S) {
    S.card(g, {
      x: 42, y: 156, w: 1516, h: 676,
      badge: "随堂自测", title: "第 14 章 具身物理边界与硬安全控制检验",
      accent: S.P.purple, headerFill: S.P.purplePale
    });
  }

  /* ==========================================================================
     REGISTER CHAPTER 14 LESSON
     ========================================================================== */
  window.RLMorph.register({
    id: "ch14",
    num: 14,
    title: "具身操作、安全控制与物理操作边界",
    subtitle: "轴孔楔紧与阻抗柔顺控制、三类控制带宽防滑对比（0.3 Hz / 3 Hz / 100 Hz）与控制障碍函数（CBF）安全集前向不变性",
    takeaway: "刚性视觉位置伺服受制于几何重建误差与跟踪误差之和不超过任务容差的硬约束，而阻抗柔顺可借助倒角漏斗实现自定心入孔；流式视觉伺服（3 Hz）适用于宽容差准静态任务，但面对 25 ms 突发滑移与接触面遮挡仍须 100 Hz 触觉闭环截停；CBF-QP 通过切向半平面约束严格守住前向不变安全集。",
    tags: ["插孔楔紧与阻抗", "三层控制带宽", "CBF 前向不变性", "物理操作边界"],
    footer: "第 14 章 · 具身操作、安全控制与物理操作边界 · Slides v2.1 Academic Blue 统一记号",
    beats: [
      /* ==================== BEAT 1: 概念 ==================== */
      {
        tag: "概念",
        shortTitle: "楔紧机理与阻抗柔顺",
        title: "刚性位置伺服的楔紧机理与阻抗柔顺控制（$\\delta_{\\mathrm{tol}}$ 与 $\\varepsilon_{\\mathrm{geom}}$）",
        core: "刚性位置伺服下，若 $|\\varepsilon_{\\mathrm{geom}}| + \\varepsilon_{\\mathrm{ctrl}} > \\delta_{\\mathrm{tol}}$ 或倾角落入摩擦锥即两点楔紧；阻抗柔顺弹簧借 $45^\\circ$ 倒角实现自定心入孔。",
        caption: "分步观察刚性位置伺服下的误差超差与两点楔紧机理，以及切换阻抗柔顺控制后的倒角自定心过程。",
        duration: 29.2,
        sim: {
          init: createBeat1Sim,
          step: stepBeat1Sim,
          onParamChange(st, id) {
            if (id === "mode" && st.phase === "hold") {
              st.phase = "descend";
            }
          }
        },
        steps: [
          {
            short: "重建误差超出几何容差",
            focus: "gap",
            duration: 7.0,
            onEnter(st, p) {
              p.mode = "rigid";
              p.dTol = 1.6;
              p.theta0 = 6;
              p.mu = 0.30;
              syncDockToggle(0, 0);
              syncDockSlider(0, 1.6, "1.60");
              syncDockSlider(1, 6, "6°");
              syncDockSlider(2, 0.30, "0.30");
              st.eGeom = 2.4;
              st.z = 0.04;
              st.phase = "descend";
              st.pegOffPx = 2.4 * B1.mmScale;
              st.pegAngDeg = 6;
              st.fJam = 0;
              st.jamRamp = 0;
              st.contacts = [];
              st.forceHistory = new Array(24).fill(0);
              st.dragHoldUntil = -1;
            },
            caption: "第一步（接触前几何错位）：在刚性位置伺服模式下，三维视觉重建误差 $\\varepsilon_{\\mathrm{geom}} = 2.4\\text{ mm}$ 已超过孔隙容差 $\\delta_{\\mathrm{tol}} = 1.6\\text{ mm}$。插销缓慢下行至孔口上方，注意倒角边缘处的横向错位缺口。"
          },
          {
            short: "两点接触诱发楔紧卡滞",
            focus: "wedge",
            duration: 7.2,
            onEnter(st, p) {
              p.mode = "rigid";
              syncDockToggle(0, 0);
              st.eGeom = 2.4;
              st.z = 0.255;
              st.phase = "descend";
              st.jamRamp = 0;
              st.dragHoldUntil = -1;
            },
            caption: "第二步（两点接触与楔紧锁死）：刚性插销继续下行撞击倒角与对侧壁面，激发对向法向反力 $N_1, N_2$ 与切向摩擦力 $\\mu N$。因合力落入库仑摩擦锥内，插销停滞卡死，右侧接触反力 $F_{\\mathrm{jam}}$ 持续上升并越过安全阈值。"
          },
          {
            short: "切换阻抗柔顺控制",
            focus: "compliance",
            duration: 7.5,
            onEnter(st, p) {
              p.mode = "impedance";
              syncDockToggle(0, 1);
              st.eGeom = 2.4;
              st.z = 0.08;
              st.phase = "descend";
              st.pegOffPx = 2.4 * B1.mmScale;
              st.pegAngDeg = p.theta0;
              st.jamRamp = 0;
              st.dragHoldUntil = -1;
            },
            caption: "第三步（切换阻抗柔顺控制）：自动切换至阻抗柔顺控制（Hogan 1985）并重新缓慢下插。保持相同的重建偏差 $\\varepsilon_{\\mathrm{geom}} = 2.4\\text{ mm}$，双侧弹性弹簧沿 $45^\\circ$ 倒角产生侧向偏转 $\\Delta x$ 并回正倾角 $\\theta$，使插销低反力平滑入孔。"
          },
          {
            short: "自由拖动偏差与参数",
            focus: "free",
            duration: 7.5,
            onEnter(st) {
              st.dragHoldUntil = -1;
              st.phase = "descend";
            },
            caption: "第四步（自由交互探索）：已解锁腕部蓝色手轮拖拽与下方全部参数滑块。左右拖动以调节重建误差 $\\varepsilon_{\\mathrm{geom}}$，并调整容差 $\\delta_{\\mathrm{tol}}$、初始倾角 $\\theta$ 与摩擦系数 $\\mu$，亲手检验楔紧与自定心边界。"
          }
        ],
        controls: [
          {
            type: "toggle", id: "mode", label: "控制模式",
            options: [
              { value: "rigid", label: "刚性位置伺服" },
              { value: "impedance", label: "阻抗柔顺控制（Hogan 1985）" }
            ],
            default: "rigid"
          },
          { type: "slider", id: "dTol", label: "任务容差 $\\delta_{\\mathrm{tol}}$ ($\\text{mm}$)", min: 0.5, max: 4.0, step: 0.1, default: 1.6 },
          { type: "slider", id: "theta0", label: "初始倾角 $\\theta$", min: -14, max: 14, step: 1, default: 6, format: v => `${v}°` },
          { type: "slider", id: "mu", label: "摩擦系数 $\\mu$", min: 0.10, max: 0.60, step: 0.05, default: 0.30 },
          {
            type: "button", id: "reinsert", label: "↺ 重新下插", tone: "teal",
            onClick(_p, st) {
              if (!st) return;
              st.z = 0.06;
              st.phase = "descend";
              st.jamRamp = 0;
              st.dragHoldUntil = -1;
            }
          }
        ],
        render: renderBeat1
      },

      /* ==================== BEAT 2: 算法 ==================== */
      {
        tag: "算法",
        shortTitle: "三类控制带宽对比",
        title: "三类控制带宽对比：时延窗口 $T_{\\mathrm{win}}$ 与触觉防滑",
        core: "流式视觉伺服（$3\\text{ Hz}$）可在慢偏移宽窗口中稳住物体，但面对 $25\\text{ ms}$ 突发滑移或接触面遮挡，仍须 $100\\text{ Hz}$ 触觉闭环在窗口内截停。",
        caption: "分步对比三层控制时钟在稳态持握、慢速偏移与突发微滑场景下的闭环响应与夹持力曲线。",
        duration: 28.7,
        sim: {
          init: createBeat2Sim,
          step: stepBeat2Sim,
          onParamChange(st) {
            triggerBeat2Disturbance(st, 0.18);
          }
        },
        steps: [
          {
            short: "稳态抓持与三层时钟",
            focus: "clocks",
            duration: 6.5,
            onEnter(st, p) {
              p.regime = "slow";
              p.occlusion = "clear";
              syncDockToggle(0, 1);
              syncDockToggle(1, 0);
              resetBeat2Steady(st);
            },
            caption: "第一步（稳态抓持与三层时钟）：同屏对比三套夹爪——路径 A（Astra，$0.3\\text{ Hz}$）、路径 A′（Skydive，$3\\text{ Hz}$）与路径 B/D（触觉 RL，$100\\text{ Hz}$）。观察右上角采样表盘转速差异；无扰动时三者夹持力 $F_n$ 均高于防滑下限 $F_{\\min}$，稳态持握圆柱。"
          },
          {
            short: "慢偏移场景：流式 3 Hz 可跟踪",
            focus: "slow",
            duration: 7.2,
            onEnter(st, p) {
              p.regime = "slow";
              p.occlusion = "clear";
              syncDockToggle(0, 1);
              syncDockToggle(1, 0);
              triggerBeat2Disturbance(st, 0.12);
            },
            caption: "第二步（慢偏移宽窗口）：注入温和的缓慢负载与摩擦偏移（$T_{\\mathrm{win}} = 900\\text{ ms}$）。中爪 Skydive（$3\\text{ Hz}$）及时离散步进抬高 $F_n(t)$ 稳住物体，说明准静态桌面演示（$66\\text{ s} / 40\\text{ mm}$）可成立；左爪 $0.3\\text{ Hz}$ 因时延过大滞后脱手。"
          },
          {
            short: "25 ms 突发滑移：触觉 100 Hz 截停",
            focus: "slip",
            duration: 7.5,
            onEnter(st, p) {
              p.regime = "slip";
              p.occlusion = "clear";
              syncDockToggle(0, 0);
              syncDockToggle(1, 0);
              triggerBeat2Disturbance(st, 0.19);
            },
            caption: "第三步（$25\\text{ ms}$ 突发滑移慢动作）：纠偏窗口收窄至 $T_{\\mathrm{win}} = 28\\text{ ms}$。下方对数条显示 $0.3\\text{ Hz}$（$\\tau = 2.5\\text{ s}$）与 $3\\text{ Hz}$（$\\tau = 330\\text{ ms}$）均错过窗口而脱手；仅右爪 $100\\text{ Hz}$ 触觉 RL（$\\tau = 10\\text{ ms}$）迅速将 $F_n(t)$ 抬升至 $F_{\\min}$ 之上实现稳态截停。"
          },
          {
            short: "自由切换遮挡与注入扰动",
            focus: "free",
            duration: 7.5,
            onEnter(st) {
              triggerBeat2Disturbance(st, 0.18);
            },
            caption: "第四步（自由实验与遮挡测试）：可自由切换“清晰 RGB”与“接触面遮挡（纯视觉信道盲区）”、切换扰动速度，或直接点击舞台上任意圆柱体再次注入滑移扰动。"
          }
        ],
        controls: [
          {
            type: "toggle", id: "regime", label: "扰动速度",
            options: [
              { value: "slip", label: "$25\\text{ ms}$ 突发滑移" },
              { value: "slow", label: "慢偏移（准静态宽窗口）" }
            ],
            default: "slip"
          },
          {
            type: "toggle", id: "occlusion", label: "传感视场",
            options: [
              { value: "clear", label: "清晰 RGB" },
              { value: "occluded", label: "接触面遮挡（纯视觉信道盲区）" }
            ],
            default: "clear"
          },
          {
            type: "button", id: "disturb", label: "↺ 注入滑移扰动", tone: "gold",
            onClick(_p, st) {
              if (st) triggerBeat2Disturbance(st, 0.18);
            }
          }
        ],
        render: renderBeat2
      },

      /* ==================== BEAT 3: 证明 ==================== */
      {
        tag: "证明",
        shortTitle: "CBF 安全集前向不变性",
        title: "控制障碍函数（CBF）：安全集 $\\mathcal{C}$ 前向不变性与 QP 投影",
        core: "CBF-QP 实时施加线性约束 $\\dot{h}(x,u) + \\alpha h(x) \\ge 0$，将越界标称指令投影至切向半平面，严格维持 $h(x(t)) \\ge h(x_0)e^{-\\alpha t} \\ge 0$。",
        caption: "分步演示安全集边界与标称指令、无滤波越界碰撞，以及开启 CBF-QP 后的切向偏转与指数安全下界证明。",
        duration: 28.7,
        sim: {
          init: createBeat3Sim,
          step: stepBeat3Sim,
          onParamChange(st, id) {
            if (id === "cbfMode") {
              st.crossPoint = null;
              st.crossHistIdx = null;
            }
          }
        },
        steps: [
          {
            short: "安全集边界与标称指令",
            focus: "setup",
            duration: 6.5,
            onEnter(st, p) {
              p.cbfMode = "on";
              p.alpha = 0.8;
              syncDockToggle(0, 0);
              syncDockSlider(0, 0.8, "0.80");
              resetBeat3Robot(st, B3.gx0, B3.gy0);
            },
            caption: "第一步（安全集与标称指令）：青色圆盘为安全不变集 $\\mathcal{C} = \\{x : h(x) \\ge 0\\}$，红色外域为碰撞禁区 $h(x) < 0$。目标点 $x_{\\mathrm{goal}}$ 位于禁区内，此时标称指令矢量 $u_{\\mathrm{nom}}$ 从圆内直指红色边界。"
          },
          {
            short: "无安全滤波：轨迹越界碰撞",
            focus: "unsafe",
            duration: 7.2,
            onEnter(st, p) {
              p.cbfMode = "off";
              syncDockToggle(0, 1);
              resetBeat3Robot(st, B3.gx0, B3.gy0);
            },
            caption: "第二步（关闭 CBF 滤波）：关闭安全滤波后，机器人直接沿标称指令 $u_{\\mathrm{nom}}$ 缓慢移动并穿透边界 $h(x) = 0$ 进入碰撞禁区。右侧曲线在越界点处清晰标记 $h(x(t))$ 跌入 $h(x) < 0$ 危险区。"
          },
          {
            short: "开启 CBF-QP：半平面切向约束",
            focus: "cbf",
            duration: 7.5,
            onEnter(st, p) {
              p.cbfMode = "on";
              p.alpha = 0.8;
              syncDockToggle(0, 0);
              syncDockSlider(0, 0.8, "0.80");
              resetBeat3Robot(st, B3.gx0, B3.gy0);
            },
            caption: "第三步（开启 CBF-QP 实时投影）：重置至安全集内部并开启 CBF-QP。逼近边界时，紫色切向半平面 $\\dot{h}(x,u) + \\alpha h(x) = 0$ 实时生效，金色 QP 投影将 $u_{\\mathrm{nom}}$ 偏转为贴界滑行的 $u^\\star$，右图验证 $h(x(t)) \\ge h(x_0)e^{-\\alpha t} \\ge 0$ 恒成立。"
          },
          {
            short: "拖动目标点与衰减率探索",
            focus: "free",
            duration: 7.5,
            onEnter(_st, p) {
              p.cbfMode = "on";
              syncDockToggle(0, 0);
            },
            caption: "第四步（自由交互探索）：现已解锁目标点 $x_{\\mathrm{goal}}$ 拖拽与参数调节。拖动红靶绕安全圆周移动或拖回安全区内，并调节衰减率 $\\alpha$（越小越早制动）或切换安全滤波，实时验证前向不变性。"
          }
        ],
        controls: [
          {
            type: "toggle", id: "cbfMode", label: "安全滤波",
            options: [
              { value: "on", label: "开启 CBF-QP 安全滤波" },
              { value: "off", label: "关闭 CBF（仅标称 $u_{\\mathrm{nom}}$）" }
            ],
            default: "on"
          },
          { type: "slider", id: "alpha", label: "安全衰减率 $\\alpha$", min: 0.2, max: 2.4, step: 0.1, default: 0.8 },
          {
            type: "button", id: "crashGoal", label: "目标置入禁区", tone: "gold",
            onClick(_p, st) {
              if (st) resetBeat3Robot(st, B3.gx0, B3.gy0);
            }
          },
          {
            type: "button", id: "resetBot", label: "↺ 重置机器人", tone: "teal",
            onClick(_p, st) {
              if (st) resetBeat3Robot(st);
            }
          }
        ],
        render: renderBeat3
      },

      /* ==================== BEAT 4: 自测 ==================== */
      {
        tag: "自测",
        shortTitle: "随堂数学自测",
        title: "第 14 章 随堂数学自测（容差判据、带宽窗口与 CBF 不变性）",
        core: "检验轴孔容差不等式 $\\delta_{\\mathrm{tol}} \\ge \\varepsilon_{\\mathrm{geom}} + \\varepsilon_{\\mathrm{ctrl}}$、三类控制带宽边界以及 CBF-QP 前向不变性证明。",
        caption: "完成三道随堂检验题，巩固具身容差力学、控制带宽窗口与硬安全滤波定理。",
        duration: 6.0,
        controls: [],
        render: renderBeat4,
        questions: [
          {
            type: "number",
            prompt: "某刚性轴孔装配任务的物理单侧间隙容差为 $\\delta_{\\mathrm{tol}} = 2.0\\text{ mm}$，底层机械臂控制跟踪误差为 $\\varepsilon_{\\mathrm{ctrl}} = 0.6\\text{ mm}$。若要求开环视觉到代码方案满足无楔紧可行判据 $\\delta_{\\mathrm{tol}} \\ge \\varepsilon_{\\mathrm{geom}} + \\varepsilon_{\\mathrm{ctrl}}$，则三维视觉重建误差 $\\varepsilon_{\\mathrm{geom}}$ 允许的最大上界是多少毫米（$\\text{mm}$）？",
            answer: 1.4,
            tol: 0.05,
            explain: "由无楔紧入孔判据 $\\delta_{\\mathrm{tol}} \\ge \\varepsilon_{\\mathrm{geom}} + \\varepsilon_{\\mathrm{ctrl}}$ 可得 $\\varepsilon_{\\mathrm{geom}} \\le \\delta_{\\mathrm{tol}} - \\varepsilon_{\\mathrm{ctrl}} = 2.0 - 0.6 = 1.4\\text{ mm}$。当重建误差超出该上界时，刚性位置伺服会在孔口发生撞击或两点楔紧卡滞，必须引入阻抗柔顺弹簧（配合 $45^\\circ$ 倒角扩大有效容差）或视触觉力控闭环。"
          },
          {
            type: "mcq",
            prompt: "关于流式视觉伺服路线（如 Skydive 在双臂遥操演示中展现的 $1\\text{--}5\\text{ Hz}$ 视觉闭环），以下哪项物理边界定位最为准确？",
            options: [
              "它彻底取代了底层力控与触觉传感，可直接以 $3\\text{ Hz}$ 频率稳定拦截 $25\\text{ ms}$ 突发滑移与灵巧手在手操作",
              "它在低频重建加代码路线（约 $0.3\\text{ Hz}$）与高频触觉 RL 之间开辟了免重建、免代码的中间路线（提速约 $10\\times$），适用于宽容差准静态任务，但仍受限于 $50\\text{--}500\\text{ Hz}$ 接触防滑带宽、纯 RGB 视场遮挡盲区以及 $3^m$ 多接触模态约束",
              "因为通过离散步进界面操作，它在宽容差准静态任务中也不具备任何闭环纠偏能力",
              "只要将视觉推理延迟降为零，纯 RGB 像素流即可无损观测被指尖遮挡接触面的静摩擦系数"
            ],
            answer: 1,
            explain: "流式视觉伺服带来了清晰的正向增量：无需显式三维重建或专用脚本即可在 $1\\text{--}5\\text{ Hz}$ 闭环完成宽容差准静态任务（如 $66\\text{ s} / 40\\text{ mm}$ 双臂演示）。但从力学与信息论看，$25\\text{ ms}$ 突发滑移窗口远小于 $330\\text{ ms}$ 视觉周期，纯 RGB 视频受数据处理不等式制约无法直接观测遮挡接触面的切向力与隐摩擦，离散步进亦难以覆盖 $3^m$ 非光滑接触模态，因此须与 $50\\text{--}500\\text{ Hz}$ 触觉柔顺底层构成三层时钟协同。"
          },
          {
            type: "mcq",
            prompt: "在控制障碍函数（CBF-QP）实时安全滤波器中，要求每步控制输入满足 $\\dot{h}(x,u) + \\alpha h(x) \\ge 0$（$\\alpha > 0$）。为何只要初始状态满足 $h(x_0) \\ge 0$，该条件就能保证轨迹始终留在安全集 $\\mathcal{C} = \\{x : h(x) \\ge 0\\}$ 内？",
            options: [
              "因为它在边界 $h(x) = 0$ 处强制 $\\dot{h}(x,u) \\ge 0$（速度绝不指向集外），且由 Gronwall 比较引理推出指数下界 $h(x(t)) \\ge h(x_0)e^{-\\alpha t} \\ge 0$，从而保证安全集 $\\mathcal{C}$ 具有逐时刻前向不变性",
              "因为它强行把标称策略输出 $u_{\\mathrm{nom}}$ 恒置为零，使机器人保持静止",
              "因为它将碰撞惩罚作为软奖励加权进累计回报，仅在多回合平均意义上减少越界",
              "因为它通过离线数据筛选剔除碰撞轨迹，在真机部署阶段不再干预动作"
            ],
            answer: 0,
            explain: "微分不等式 $\\dot{h}(x,u) \\ge -\\alpha h(x)$ 经 Gronwall 比较引理积分即得 $h(x(t)) \\ge h(x_0)e^{-\\alpha t}$。当 $h(x_0) \\ge 0$ 时右端恒非负，且到达边界 $h(x) = 0$ 时必有 $\\dot{h}(x,u) \\ge 0$，QP 投影将越界标称指令垂直拉回切向安全半平面，在最小改动 $\\|u - u_{\\mathrm{nom}}\\|^2$ 的同时实现硬前向不变性。"
          }
        ]
      }
    ]
  });
})();
