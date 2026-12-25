(() => {
  const darkMql = window.matchMedia("(prefers-color-scheme: dark)");

  function getPalette() {
    const dark = darkMql.matches;
    return {
      dark,
      bg: dark ? "#0f1117" : "#f8fafc",
      grid: dark ? "rgba(148,163,184,0.12)" : "#e2e8f0",
      axis: dark ? "#64748b" : "#94a3b8",
      boxEdge: dark ? "rgba(148,163,184,0.38)" : "#cbd5e1",
      boxBack: dark ? "rgba(148,163,184,0.18)" : "#e2e8f0",
      text: dark ? "#e2e8f0" : "#0f172a",
      textMuted: dark ? "#94a3b8" : "#475569",
      blue: dark ? "#60a5fa" : "#2563eb",
      teal: dark ? "#2dd4bf" : "#0d9488",
      tealFill: dark ? "rgba(45,212,191,0.18)" : "rgba(204,251,241,0.72)",
      orange: dark ? "#fb923c" : "#ea580c",
      orangeFill: dark ? "rgba(251,146,60,0.20)" : "rgba(255,237,213,0.78)",
      purple: dark ? "#c084fc" : "#7c3aed",
      green: dark ? "#4ade80" : "#16a34a",
      red: dark ? "#f87171" : "#dc2626",
      badgeBg: dark ? "rgba(22,27,36,0.9)" : "rgba(255,255,255,0.92)",
    };
  }

  function setupHiDPI(canvas, logicalW, logicalH) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = logicalW * dpr;
    canvas.height = logicalH * dpr;
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return ctx;
  }

  function drawArrow(ctx, x1, y1, x2, y2, color, width = 3, headLen = 11) {
    const dx = x2 - x1;
    const dy = y2 - y1;
    const len = Math.hypot(dx, dy);
    if (len < 2) return;
    const angle = Math.atan2(dy, dx);
    const ex = x2 - Math.cos(angle) * (headLen * 0.65);
    const ey = y2 - Math.sin(angle) * (headLen * 0.65);

    ctx.save();
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = width;
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(ex, ey);
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(x2, y2);
    ctx.lineTo(x2 - headLen * Math.cos(angle - Math.PI / 6), y2 - headLen * Math.sin(angle - Math.PI / 6));
    ctx.lineTo(x2 - headLen * Math.cos(angle + Math.PI / 6), y2 - headLen * Math.sin(angle + Math.PI / 6));
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  function drawBadge(ctx, text, x, y, color, bg) {
    ctx.save();
    ctx.font = '700 12.5px "JetBrains Mono", "IBM Plex Sans Thai", monospace';
    const w = ctx.measureText(text).width + 14;
    const h = 24;
    const bx = x - w / 2;
    const by = y - h / 2;
    ctx.fillStyle = bg;
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.roundRect(bx, by, w, h, 6);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = color;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(text, x, y + 0.5);
    ctx.restore();
  }

  // =========================================================================
  // 1. INTERACTIVE 3D VECTOR NORM (PYTHAGORAS IN 3D BOX)
  // =========================================================================
  function initVector3D() {
    const canvas = document.getElementById("vector3d-canvas");
    if (!canvas) return;

    const W = 740;
    const H = 430;
    const ctx = setupHiDPI(canvas, W, H);

    const state = {
      x: 3,
      y: 4,
      z: 12,
      yaw: -0.62,       // rotation around vertical Z axis
      pitch: 0.42,      // tilt angle
      step: 2,          // 0 = box only, 1 = floor triangle (d), 2 = full 3D vector
      animPhase: 1,     // 0..1 animation progress for current transition
      playing: false,
      autoRotate: false,
      dragging: false,
      lastX: 0,
      lastY: 0,
    };

    const sx = document.getElementById("v3-x");
    const sy = document.getElementById("v3-y");
    const sz = document.getElementById("v3-z");
    const lx = document.getElementById("v3-x-val");
    const ly = document.getElementById("v3-y-val");
    const lz = document.getElementById("v3-z-val");
    const readout = document.getElementById("v3-readout");
    const btnPlay = document.getElementById("v3-play");
    const btnStep1 = document.getElementById("v3-step1");
    const btnStep2 = document.getElementById("v3-step2");
    const btnAuto = document.getElementById("v3-autorotate");
    const btnReset = document.getElementById("v3-reset");

    function updateStepButtons() {
      btnStep1.classList.toggle("active", state.step === 1 && !state.playing);
      btnStep2.classList.toggle("active", state.step === 2 && !state.playing);
      btnAuto.classList.toggle("active", state.autoRotate);
    }

    // 3D -> 2D projection (math coords: x right-front, y depth, z up)
    function project(px, py, pz, cx, cy, scale) {
      // Center the box nicely around its midpoint
      const mx = state.x * 0.5;
      const my = state.y * 0.5;
      const mz = state.z * 0.5;
      const dx = px - mx;
      const dy = py - my;
      const dz = pz - mz;

      // Rotate around Z (yaw)
      const cosY = Math.cos(state.yaw);
      const sinY = Math.sin(state.yaw);
      const rx = dx * cosY - dy * sinY;
      const ry = dx * sinY + dy * cosY;

      // Tilt (pitch)
      const cosP = Math.cos(state.pitch);
      const sinP = Math.sin(state.pitch);
      const fy = ry * cosP - dz * sinP;
      const fz = ry * sinP + dz * cosP;

      // Subtle perspective
      const camDist = 42;
      const persp = camDist / (camDist + fy * 0.45);
      return {
        x: cx + rx * scale * persp,
        y: cy - fz * scale * persp,
        depth: fy,
      };
    }

    function lerpPt(a, b, t) {
      return {
        x: a.x + (b.x - a.x) * t,
        y: a.y + (b.y - a.y) * t,
      };
    }

    function render() {
      const p = getPalette();
      ctx.clearRect(0, 0, W, H);
      ctx.fillStyle = p.bg;
      ctx.fillRect(0, 0, W, H);

      const { x, y, z } = state;
      const d = Math.hypot(x, y);
      const norm = Math.hypot(x, y, z);

      // Dynamic scale so box always fits comfortably inside canvas
      const maxSpan = Math.max(x, y, z, 6);
      const scale = Math.min(220 / maxSpan, 24);
      const cx = W * 0.5;
      const cy = H * 0.53;

      const P = (vx, vy, vz) => project(vx, vy, vz, cx, cy, scale);

      const O   = P(0, 0, 0);
      const PX  = P(x, 0, 0);
      const PY  = P(0, y, 0);
      const PXY = P(x, y, 0);
      const PZ  = P(0, 0, z);
      const PXZ = P(x, 0, z);
      const PYZ = P(0, y, z);
      const PXYZ = P(x, y, z);

      // Extended axes
      const axisPad = Math.max(maxSpan * 0.25, 1.8);
      const AX = P(x + axisPad, 0, 0);
      const AY = P(0, y + axisPad, 0);
      const AZ = P(0, 0, z + axisPad);

      // Draw subtle floor grid
      ctx.save();
      ctx.strokeStyle = p.grid;
      ctx.lineWidth = 1;
      const gMax = Math.ceil(Math.max(x, y, 5)) + 1;
      for (let i = 0; i <= gMax; i += 2) {
        const a1 = P(i, 0, 0), a2 = P(i, gMax, 0);
        ctx.beginPath(); ctx.moveTo(a1.x, a1.y); ctx.lineTo(a2.x, a2.y); ctx.stroke();
        const b1 = P(0, i, 0), b2 = P(gMax, i, 0);
        ctx.beginPath(); ctx.moveTo(b1.x, b1.y); ctx.lineTo(b2.x, b2.y); ctx.stroke();
      }
      ctx.restore();

      // Draw 3D Axes
      drawArrow(ctx, O.x, O.y, AX.x, AX.y, p.axis, 1.5, 8);
      drawArrow(ctx, O.x, O.y, AY.x, AY.y, p.axis, 1.5, 8);
      drawArrow(ctx, O.x, O.y, AZ.x, AZ.y, p.axis, 1.5, 8);

      ctx.save();
      ctx.font = '700 13px "JetBrains Mono", monospace';
      ctx.fillStyle = p.textMuted;
      ctx.fillText("X", AX.x + 6, AX.y + 4);
      ctx.fillText("Y", AY.x + 6, AY.y + 4);
      ctx.fillText("Z", AZ.x - 4, AZ.y - 8);
      ctx.restore();

      // Draw 3D Box wireframe
      const edges = [
        [O, PX], [PX, PXY], [PXY, PY], [PY, O],
        [PZ, PXZ], [PXZ, PXYZ], [PXYZ, PYZ], [PYZ, PZ],
        [O, PZ], [PX, PXZ], [PY, PYZ], [PXY, PXYZ],
      ];
      ctx.save();
      ctx.strokeStyle = p.boxEdge;
      ctx.lineWidth = 1.4;
      ctx.setLineDash([4, 4]);
      for (const [a, b] of edges) {
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.stroke();
      }
      ctx.restore();

      // Determine animation progress for step 1 (floor) & step 2 (vertical)
      const t1 = state.step >= 2 ? 1 : (state.step === 1 ? state.animPhase : 0);
      const t2 = state.step >= 2 ? state.animPhase : 0;

      // STEP 1: Floor triangle O -> PX -> PXY
      if (t1 > 0.01) {
        ctx.save();
        ctx.fillStyle = p.tealFill;
        ctx.globalAlpha = Math.min(1, t1 * 1.4);
        ctx.beginPath();
        ctx.moveTo(O.x, O.y);
        ctx.lineTo(PX.x, PX.y);
        ctx.lineTo(PXY.x, PXY.y);
        ctx.closePath();
        ctx.fill();
        ctx.restore();

        // Blue legs x and y
        ctx.save();
        ctx.strokeStyle = p.blue;
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.moveTo(O.x, O.y);
        const pxEnd = lerpPt(O, PX, Math.min(1, t1 * 2));
        ctx.lineTo(pxEnd.x, pxEnd.y);
        ctx.stroke();

        if (t1 > 0.3) {
          const pyT = Math.min(1, (t1 - 0.3) / 0.4);
          const pxyEnd = lerpPt(PX, PXY, pyT);
          ctx.beginPath();
          ctx.moveTo(PX.x, PX.y);
          ctx.lineTo(pxyEnd.x, pxyEnd.y);
          ctx.stroke();
        }
        ctx.restore();

        // Floor right-angle marker at PX
        if (t1 > 0.55 && x > 0.4 && y > 0.4) {
          const rSize = Math.min(0.65, x * 0.25, y * 0.25);
          const ra1 = P(x - rSize, 0, 0);
          const ra2 = P(x - rSize, rSize, 0);
          const ra3 = P(x, rSize, 0);
          ctx.save();
          ctx.strokeStyle = p.blue;
          ctx.lineWidth = 1.8;
          ctx.beginPath();
          ctx.moveTo(ra1.x, ra1.y);
          ctx.lineTo(ra2.x, ra2.y);
          ctx.lineTo(ra3.x, ra3.y);
          ctx.stroke();
          ctx.restore();
        }

        // Floor diagonal d
        if (t1 > 0.5) {
          const dT = Math.min(1, (t1 - 0.5) / 0.5);
          const dEnd = lerpPt(O, PXY, dT);
          drawArrow(ctx, O.x, O.y, dEnd.x, dEnd.y, p.teal, 3.4, 11);
        }
      }

      // STEP 2: Vertical triangle O -> PXY -> PXYZ
      if (t2 > 0.01) {
        ctx.save();
        ctx.fillStyle = p.orangeFill;
        ctx.globalAlpha = Math.min(1, t2 * 1.3);
        ctx.beginPath();
        ctx.moveTo(O.x, O.y);
        ctx.lineTo(PXY.x, PXY.y);
        ctx.lineTo(PXYZ.x, PXYZ.y);
        ctx.closePath();
        ctx.fill();
        ctx.restore();

        // Vertical leg z
        const zEnd = lerpPt(PXY, PXYZ, Math.min(1, t2 * 1.6));
        ctx.save();
        ctx.strokeStyle = p.purple;
        ctx.lineWidth = 3.2;
        ctx.beginPath();
        ctx.moveTo(PXY.x, PXY.y);
        ctx.lineTo(zEnd.x, zEnd.y);
        ctx.stroke();
        ctx.restore();

        // Vertical right-angle marker at PXY
        if (t2 > 0.4 && d > 0.4 && z > 0.4) {
          const rSize = Math.min(0.75, d * 0.22, z * 0.22);
          const ux = -x / d, uy = -y / d;
          const va1 = P(x + ux * rSize, y + uy * rSize, 0);
          const va2 = P(x + ux * rSize, y + uy * rSize, rSize);
          const va3 = P(x, y, rSize);
          ctx.save();
          ctx.strokeStyle = p.purple;
          ctx.lineWidth = 1.8;
          ctx.beginPath();
          ctx.moveTo(va1.x, va1.y);
          ctx.lineTo(va2.x, va2.y);
          ctx.lineTo(va3.x, va3.y);
          ctx.stroke();
          ctx.restore();
        }

        // 3D Vector arrow O -> PXYZ
        if (t2 > 0.35) {
          const vT = Math.min(1, (t2 - 0.35) / 0.65);
          const vEnd = lerpPt(O, PXYZ, vT);
          drawArrow(ctx, O.x, O.y, vEnd.x, vEnd.y, p.orange, 4.2, 13);
        }
      }

      // Draw key vertex dots
      const dots = [
        [O, p.text, 4.5],
        [PXY, p.teal, 4.5],
        [PXYZ, p.orange, 5.5],
      ];
      for (const [pt, col, r] of dots) {
        ctx.beginPath();
        ctx.fillStyle = col;
        ctx.arc(pt.x, pt.y, r, 0, Math.PI * 2);
        ctx.fill();
      }

      // Crisp floating labels
      if (t1 > 0.7) {
        const midX = lerpPt(O, PX, 0.5);
        const midY = lerpPt(PX, PXY, 0.5);
        const midD = lerpPt(O, PXY, 0.52);
        drawBadge(ctx, `x = ${x}`, midX.x, midX.y + 16, p.blue, p.badgeBg);
        drawBadge(ctx, `y = ${y}`, midY.x + 18, midY.y + 14, p.blue, p.badgeBg);
        drawBadge(ctx, `d = ${d.toFixed(2).replace(/\.00$/, "")}`, midD.x, midD.y - 16, p.teal, p.badgeBg);
      }

      if (t2 > 0.75) {
        const midZ = lerpPt(PXY, PXYZ, 0.5);
        const midV = lerpPt(O, PXYZ, 0.48);
        drawBadge(ctx, `z = ${z}`, midZ.x + 34, midZ.y, p.purple, p.badgeBg);
        drawBadge(
          ctx,
          `||a|| = ${norm.toFixed(2).replace(/\.00$/, "")}`,
          midV.x - 16,
          midV.y - 22,
          p.orange,
          p.badgeBg
        );
      }

      // Coordinate label at tip
      ctx.save();
      ctx.font = '700 12px "JetBrains Mono", monospace';
      ctx.fillStyle = p.orange;
      ctx.fillText(`(${x}, ${y}, ${z})`, PXYZ.x + 10, PXYZ.y - 6);
      ctx.fillStyle = p.textMuted;
      ctx.fillText("(0, 0, 0)", O.x - 56, O.y + 16);
      ctx.restore();

      // Update live math readout
      const dStr = d.toFixed(2).replace(/\.00$/, "");
      const nStr = norm.toFixed(2).replace(/\.00$/, "");
      readout.innerHTML =
        `<div><strong>รอบที่ 1 (พื้น XY):</strong> d = √(${x}² + ${y}²) = √${x * x + y * y} = <span style="color:var(--teal);font-weight:700">${dStr}</span></div>` +
        `<div><strong>รอบที่ 2 (3D เต็ม):</strong> ||a|| = √(d² + ${z}²) = √(${x}² + ${y}² + ${z}²) = √${x * x + y * y + z * z} = <span style="color:var(--orange);font-weight:700">${nStr}</span></div>`;
    }

    // Animation loop
    let lastTs = 0;
    function tick(ts) {
      const dt = Math.min((ts - lastTs) / 1000 || 0.016, 0.05);
      lastTs = ts;
      let needsRender = false;

      if (state.autoRotate && !state.dragging) {
        state.yaw += dt * 0.45;
        needsRender = true;
      }

      if (state.playing) {
        state.animPhase += dt * 0.85;
        if (state.animPhase >= 1) {
          if (state.step === 1) {
            state.step = 2;
            state.animPhase = 0;
          } else {
            state.animPhase = 1;
            state.playing = false;
            updateStepButtons();
          }
        }
        needsRender = true;
      } else if (state.animPhase < 1) {
        state.animPhase = Math.min(1, state.animPhase + dt * 2.2);
        needsRender = true;
      }

      if (needsRender) render();
      requestAnimationFrame(tick);
    }

    // Pointer drag to rotate 3D
    canvas.addEventListener("pointerdown", (e) => {
      state.dragging = true;
      state.lastX = e.clientX;
      state.lastY = e.clientY;
      canvas.setPointerCapture(e.pointerId);
    });

    canvas.addEventListener("pointermove", (e) => {
      if (!state.dragging) return;
      const dx = e.clientX - state.lastX;
      const dy = e.clientY - state.lastY;
      state.lastX = e.clientX;
      state.lastY = e.clientY;
      state.yaw += dx * 0.008;
      state.pitch = Math.max(-1.25, Math.min(1.25, state.pitch + dy * 0.008));
      render();
    });

    const endDrag = () => { state.dragging = false; };
    canvas.addEventListener("pointerup", endDrag);
    canvas.addEventListener("pointercancel", endDrag);

    // Sliders
    function onSlider() {
      state.x = Number(sx.value);
      state.y = Number(sy.value);
      state.z = Number(sz.value);
      lx.textContent = state.x;
      ly.textContent = state.y;
      lz.textContent = state.z;
      render();
    }
    sx.addEventListener("input", onSlider);
    sy.addEventListener("input", onSlider);
    sz.addEventListener("input", onSlider);

    // Buttons
    btnPlay.addEventListener("click", () => {
      state.step = 1;
      state.animPhase = 0;
      state.playing = true;
      updateStepButtons();
    });

    btnStep1.addEventListener("click", () => {
      state.playing = false;
      state.step = 1;
      state.animPhase = 0;
      updateStepButtons();
    });

    btnStep2.addEventListener("click", () => {
      state.playing = false;
      state.step = 2;
      state.animPhase = 0;
      updateStepButtons();
    });

    btnAuto.addEventListener("click", () => {
      state.autoRotate = !state.autoRotate;
      updateStepButtons();
    });

    btnReset.addEventListener("click", () => {
      state.x = 3; state.y = 4; state.z = 12;
      sx.value = 3; sy.value = 4; sz.value = 12;
      lx.textContent = 3; ly.textContent = 4; lz.textContent = 12;
      state.yaw = -0.62;
      state.pitch = 0.42;
      state.step = 2;
      state.animPhase = 1;
      state.playing = false;
      updateStepButtons();
      render();
    });

    darkMql.addEventListener("change", render);
    updateStepButtons();
    render();
    requestAnimationFrame(tick);
  }

  // =========================================================================
  // 2. INTERACTIVE 2D COSINE SIMILARITY & NORMALIZATION CANVAS
  // =========================================================================
  function initCosine2D() {
    const canvas = document.getElementById("cosine-canvas");
    if (!canvas) return;

    const W = 740;
    const H = 360;
    const ctx = setupHiDPI(canvas, W, H);

    const state = {
      angleDeg: 28,
      scaleB: 1.5,
      dragging: false,
    };

    const readout = document.getElementById("cos-readout");
    const angleSlider = document.getElementById("cos-angle");
    const lenSlider = document.getElementById("cos-len");
    const angleVal = document.getElementById("cos-angle-val");
    const lenVal = document.getElementById("cos-len-val");

    const cx = W * 0.5;
    const cy = H * 0.54;
    const unitR = 92;

    function render() {
      const p = getPalette();
      ctx.clearRect(0, 0, W, H);
      ctx.fillStyle = p.bg;
      ctx.fillRect(0, 0, W, H);

      // Subtle axes
      ctx.save();
      ctx.strokeStyle = p.grid;
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(40, cy); ctx.lineTo(W - 40, cy);
      ctx.moveTo(cx, 28); ctx.lineTo(cx, H - 28);
      ctx.stroke();

      // Unit circle (r = 1.0)
      ctx.strokeStyle = p.axis;
      ctx.setLineDash([6, 4]);
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(cx, cy, unitR, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();

      // Reference vector A (angle = 0 deg, length = 1.0)
      const ax = 1, ay = 0;
      const rad = (state.angleDeg * Math.PI) / 180;
      const bx = Math.cos(rad) * state.scaleB;
      const by = Math.sin(rad) * state.scaleB;

      const cosVal = Math.cos(rad);
      const dotVal = ax * bx + ay * by;

      // Angle arc
      ctx.save();
      ctx.strokeStyle = cosVal > 0.25 ? p.green : (cosVal < -0.25 ? p.red : p.purple);
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      ctx.arc(cx, cy, 36, -rad, 0, rad < 0);
      ctx.stroke();
      ctx.restore();

      // Draw normalized ghost of B on unit circle
      if (Math.abs(state.scaleB - 1.0) > 0.05) {
        ctx.save();
        ctx.strokeStyle = p.green;
        ctx.globalAlpha = 0.35;
        ctx.setLineDash([4, 4]);
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(cx + Math.cos(rad) * unitR, cy - Math.sin(rad) * unitR);
        ctx.stroke();
        ctx.beginPath();
        ctx.fillStyle = p.green;
        ctx.arc(cx + Math.cos(rad) * unitR, cy - Math.sin(rad) * unitR, 4, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      }

      // Draw A and B
      const aEndX = cx + unitR;
      const aEndY = cy;
      const bEndX = cx + bx * unitR;
      const bEndY = cy - by * unitR;

      const bColor = cosVal > 0.25 ? p.green : (cosVal < -0.25 ? p.red : p.purple);
      drawArrow(ctx, cx, cy, aEndX, aEndY, p.blue, 3.6, 11);
      drawArrow(ctx, cx, cy, bEndX, bEndY, bColor, 3.8, 12);

      // Center & handle dots
      ctx.beginPath();
      ctx.fillStyle = p.text;
      ctx.arc(cx, cy, 4.5, 0, Math.PI * 2);
      ctx.fill();

      ctx.beginPath();
      ctx.fillStyle = bColor;
      ctx.arc(bEndX, bEndY, 6, 0, Math.PI * 2);
      ctx.fill();

      // Labels
      drawBadge(ctx, "a (อ้างอิง: ▁cat)", aEndX + 74, aEndY, p.blue, p.badgeBg);
      drawBadge(
        ctx,
        `b (ยาว ${state.scaleB.toFixed(1)}×)`,
        bEndX + (bx >= 0 ? 58 : -58),
        bEndY - (by >= 0 ? 18 : -18),
        bColor,
        p.badgeBg
      );

      ctx.save();
      ctx.font = '600 12px "JetBrains Mono", monospace';
      ctx.fillStyle = p.textMuted;
      ctx.fillText("วงกลมรัศมี = 1.0 (Normalized)", cx + 62, cy + unitR + 18);
      ctx.restore();

      const meaning =
        cosVal > 0.7 ? "คล้ายกันมาก (ทิศทางเกือบเดียวกัน)"
        : cosVal > 0.2 ? "ค่อนข้างใกล้เคียง"
        : cosVal > -0.2 ? "ตั้งฉาก / ไม่เกี่ยวข้องกัน"
        : "ชี้ไปคนละขั้ว (ความหมายตรงข้าม)";

      readout.innerHTML =
        `มุม θ = <strong>${Math.round(state.angleDeg)}°</strong> | ` +
        `dot(a,b) = <strong>${dotVal.toFixed(2)}</strong> | ` +
        `||a||×||b|| = <strong>${state.scaleB.toFixed(2)}</strong> → ` +
        `<strong>cos(a, b) = ${cosVal.toFixed(3)}</strong> (${meaning})`;
    }

    function updateFromPointer(e) {
      const rect = canvas.getBoundingClientRect();
      const px = ((e.clientX - rect.left) / rect.width) * W;
      const py = ((e.clientY - rect.top) / rect.height) * H;
      const dx = px - cx;
      const dy = cy - py;
      let deg = (Math.atan2(dy, dx) * 180) / Math.PI;
      if (deg < 0) deg += 360;
      if (deg > 180) deg = 360 - deg;
      state.angleDeg = Math.max(0, Math.min(180, deg));
      const dist = Math.hypot(dx, dy) / unitR;
      state.scaleB = Math.max(0.5, Math.min(1.8, Math.round(dist * 10) / 10));
      angleSlider.value = Math.round(state.angleDeg);
      lenSlider.value = state.scaleB;
      angleVal.textContent = `${Math.round(state.angleDeg)}°`;
      lenVal.textContent = `${state.scaleB.toFixed(1)}×`;
      render();
    }

    canvas.addEventListener("pointerdown", (e) => {
      state.dragging = true;
      canvas.setPointerCapture(e.pointerId);
      updateFromPointer(e);
    });
    canvas.addEventListener("pointermove", (e) => {
      if (state.dragging) updateFromPointer(e);
    });
    const endDrag = () => { state.dragging = false; };
    canvas.addEventListener("pointerup", endDrag);
    canvas.addEventListener("pointercancel", endDrag);

    angleSlider.addEventListener("input", () => {
      state.angleDeg = Number(angleSlider.value);
      angleVal.textContent = `${state.angleDeg}°`;
      render();
    });
    lenSlider.addEventListener("input", () => {
      state.scaleB = Number(lenSlider.value);
      lenVal.textContent = `${state.scaleB.toFixed(1)}×`;
      render();
    });

    darkMql.addEventListener("change", render);
    render();
  }

  // =========================================================================
  // 3. SIDEBAR MOBILE TOGGLE & SCROLL SPY
  // =========================================================================
  function initNav() {
    const sidebar = document.getElementById("book-sidebar");
    const backdrop = document.getElementById("sidebar-backdrop");
    const menuBtn = document.getElementById("mobile-menu-btn");

    const closeSidebar = () => {
      sidebar?.classList.remove("open");
      backdrop?.classList.remove("open");
    };

    menuBtn?.addEventListener("click", () => {
      sidebar?.classList.toggle("open");
      backdrop?.classList.toggle("open");
    });
    backdrop?.addEventListener("click", closeSidebar);

    document.querySelectorAll(".sidebar a").forEach((a) => {
      a.addEventListener("click", closeSidebar);
    });

    const chapters = Array.from(document.querySelectorAll("section.chapter[id]"));
    const tocLinks = new Map();
    document.querySelectorAll(".toc-link[href^='#']").forEach((link) => {
      tocLinks.set(link.getAttribute("href").slice(1), link);
    });

    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (entry.isIntersecting) {
            tocLinks.forEach((l) => l.classList.remove("active"));
            tocLinks.get(entry.target.id)?.classList.add("active");
          }
        }
      },
      { rootMargin: "-15% 0px -70% 0px", threshold: 0 }
    );

    chapters.forEach((sec) => observer.observe(sec));
  }

  // =========================================================================
  // 4. LIGHTWEIGHT SYNTAX HIGHLIGHTER (PYTHON + GEMMA CHAT TEMPLATE)
  // =========================================================================
  function escapeHtml(str) {
    return str
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  }

  function highlightPython(src) {
    const re = /(#[^\n]*)|((?:[fbr]|fr|rf)?(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'))|\b(import|from|def|return|while|if|elif|else|for|in|break|continue|and|or|not|as|with|class|pass|True|False|None)\b|\b(\d+(?:_\d+)*(?:\.\d+)?)\b|([A-Za-z_]\w*)(?=\s*\()/g;
    let out = "";
    let last = 0;
    let m;
    while ((m = re.exec(src)) !== null) {
      if (m.index > last) out += escapeHtml(src.slice(last, m.index));
      const text = escapeHtml(m[0]);
      if (m[1]) out += `<span class="tok-com">${text}</span>`;
      else if (m[2]) out += `<span class="tok-str">${text}</span>`;
      else if (m[3]) out += `<span class="tok-kw">${text}</span>`;
      else if (m[4]) out += `<span class="tok-num">${text}</span>`;
      else if (m[5]) out += `<span class="tok-fn">${text}</span>`;
      last = re.lastIndex;
    }
    if (last < src.length) out += escapeHtml(src.slice(last));
    return out;
  }

  function highlightTemplate(src) {
    const re = /(<\|[a-z_]+\|?>|<[a-z_]+\|>)|(\b(?:system|user|model|thought)\b)|(\*\*[^*]+\*\*)/g;
    let out = "";
    let last = 0;
    let m;
    while ((m = re.exec(src)) !== null) {
      if (m.index > last) out += escapeHtml(src.slice(last, m.index));
      const text = escapeHtml(m[0]);
      if (m[1]) out += `<span class="tok-ctrl">${text}</span>`;
      else if (m[2]) out += `<span class="tok-role">${text}</span>`;
      else if (m[3]) out += `<span class="tok-str">${text}</span>`;
      last = re.lastIndex;
    }
    if (last < src.length) out += escapeHtml(src.slice(last));
    return out;
  }

  function initSyntaxHighlight() {
    document.querySelectorAll("pre > code").forEach((el) => {
      const raw = el.textContent || "";
      if (raw.includes("<|turn>")) {
        el.innerHTML = highlightTemplate(raw);
      } else {
        el.innerHTML = highlightPython(raw);
      }
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    initNav();
    initSyntaxHighlight();
    initCosine2D();
    initVector3D();
  });
})();
