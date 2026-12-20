/* ==========================================================================
   WIZZA CYBER-OPTIC HALFTONE ASCII ENGINE
   Procedural 60fps/15fps stipple ASCII eye & radar core inspired by Ref #1
   ========================================================================== */
(function () {
  const PALETTE_IDLE = [" ", "·", ".", ":", "+", "x", "X", "#"];
  const PALETTE_HOT  = [" ", ".", ":", "+", "x", "*", "#", "@"];

  let phase = 0;
  let boost = 0; // 0 = idle breathing, 1 = active token generation overdrive

  function renderHeroEye(cols, rows, t, activeBoost) {
    const pal = activeBoost > 0.2 ? PALETTE_HOT : PALETTE_IDLE;
    const lines = [];
    // Iris gaze subtle cyber-tracking
    const lookX = Math.sin(t * (0.7 + activeBoost * 2.2)) * 0.11;
    const lookY = Math.cos(t * (0.5 + activeBoost * 1.8)) * 0.05;
    const blink = Math.pow(Math.sin(t * 0.28), 36) > 0.86 && activeBoost < 0.1 ? 0.18 : 1.0;

    for (let r = 0; r < rows; r++) {
      const ny = ((r / (rows - 1)) * 2 - 1) / 0.82; // -1.2 .. 1.2
      let rowStr = "";
      for (let c = 0; c < cols; c++) {
        const nx = (c / (cols - 1)) * 2 - 1; // -1 .. 1
        const ax = Math.abs(nx);

        // Almond cyber-eye lid contour
        const lidCurve = Math.max(0, (1.0 - nx * nx * 1.05)) * 0.72 * blink;
        const ay = Math.abs(ny);

        // Outer stipple halo field
        const haloDist = Math.sqrt(nx * nx * 0.78 + ny * ny * 1.45);

        if (ay <= lidCurve) {
          // Inside sclera + iris + pupil
          const ix = (nx - lookX) * 1.62;
          const iy = (ny - lookY) * 1.42;
          const ir = Math.sqrt(ix * ix + iy * iy);

          if (ir < 0.21) {
            // Core pupil with digital specular glint
            if (ix > -0.11 && ix < -0.02 && iy > -0.12 && iy < -0.02) {
              rowStr += "#";
            } else {
              const pulse = Math.sin(t * 5 - ir * 18) > 0.45 && activeBoost > 0.2 ? "+" : "·";
              rowStr += pulse;
            }
          } else if (ir < 0.56) {
            // Iris radial ASCII cross-hatch ring
            const angle = Math.atan2(iy, ix);
            const wave = 0.5 + 0.5 * Math.sin(angle * 12 + t * (1.2 + activeBoost * 4.0));
            const ring = 1.0 - Math.abs(ir - 0.39) * 2.8;
            const idx = Math.min(pal.length - 1, Math.max(2, Math.floor((0.45 + 0.35 * wave + 0.25 * ring) * (pal.length - 1))));
            rowStr += pal[idx];
          } else {
            // Sclera halftone dither shading (brighter near center, dithered near lid edges)
            const edgeFade = 1.0 - (ay / Math.max(0.05, lidCurve)) * 0.45 - ax * 0.35;
            const checker = ((r + c) & 1) * 0.14;
            const val = Math.max(0.15, Math.min(0.95, edgeFade + checker));
            const idx = Math.min(pal.length - 2, Math.max(1, Math.floor(val * (pal.length - 2))));
            rowStr += pal[idx];
          }
        } else if (haloDist < 1.12) {
          // Eyelid rim & outer cyber-stipple aura
          const rim = Math.abs(ay - lidCurve);
          if (rim < 0.09 && ax < 0.96) {
            rowStr += ((c + r) & 1) ? "x" : "+";
          } else {
            const density = (1.12 - haloDist) * 1.35;
            const dither = (((r * 3 + c * 5) % 7) / 7.0);
            rowStr += density > dither ? (density > 0.38 ? ":" : "·") : " ";
          }
        } else {
          rowStr += " ";
        }
      }
      lines.push(rowStr);
    }
    return lines.join("\n");
  }

  function renderMiniCore(t, activeBoost) {
    const W = 29, H = 9;
    const out = [];
    const speed = 1.4 + activeBoost * 5.0;
    for (let y = 0; y < H; y++) {
      const ny = (y / (H - 1)) * 2 - 1;
      let line = "";
      for (let x = 0; x < W; x++) {
        const nx = ((x / (W - 1)) * 2 - 1) * 1.35;
        const d = Math.sqrt(nx * nx + ny * ny * 1.5);
        const lid = Math.max(0, 1 - nx * nx * 0.65) * 0.85;
        if (Math.abs(ny) <= lid && d < 1.15) {
          if (d < 0.24) {
            line += activeBoost > 0.2 ? "@" : "■";
          } else if (d < 0.58) {
            const ang = Math.atan2(ny, nx);
            line += Math.sin(ang * 6 + t * speed) > 0 ? "x" : "+";
          } else {
            line += ((x + y) & 1) ? "·" : ".";
          }
        } else if (Math.abs(d - 0.95) < 0.09) {
          line += "·";
        } else {
          line += " ";
        }
      }
      out.push(line);
    }
    return out.join("\n");
  }

  window.WizzaAscii = {
    setStreaming(isStreaming) {
      boost = isStreaming ? 1.0 : 0.0;
    },
    start() {
      const heroEl = document.getElementById("asciiEyeCanvas");
      const miniEl = document.getElementById("miniAsciiCore");
      let currentBoost = 0;

      setInterval(() => {
        currentBoost += (boost - currentBoost) * 0.25;
        phase += 0.08 + currentBoost * 0.16;
        if (heroEl && heroEl.offsetParent !== null) {
          heroEl.textContent = renderHeroEye(55, 21, phase, currentBoost);
        }
        if (miniEl && miniEl.offsetParent !== null) {
          miniEl.textContent = renderMiniCore(phase, currentBoost);
        }
      }, 85);
    },
  };
})();
