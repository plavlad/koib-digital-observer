/**
 * Pure RAM-only Privacy-by-Design KOIB analytics engine for Android & iOS.
 * Zero media/PII disk writes. Works identically in browser/Capacitor WebView and Node tests.
 */

export function formatTimecode(seconds) {
  const total = Math.max(0, Math.round(seconds || 0));
  const h = String(Math.floor(total / 3600)).padStart(2, "0");
  const m = String(Math.floor((total % 3600) / 60)).padStart(2, "0");
  const s = String(total % 60).padStart(2, "0");
  return `${h}:${m}:${s}`;
}

export function formatLogTime(seconds, useWallClock = false) {
  if (useWallClock) {
    const d = new Date();
    const h = String(d.getHours()).padStart(2, "0");
    const m = String(d.getMinutes()).padStart(2, "0");
    const s = String(d.getSeconds()).padStart(2, "0");
    return `${h}.${m}.${s}`;
  }
  const total = Math.max(0, Math.round(seconds || 0));
  const h = String(Math.floor(total / 3600)).padStart(2, "0");
  const m = String(Math.floor((total % 3600) / 60)).padStart(2, "0");
  const s = String(total % 60).padStart(2, "0");
  return `${h}.${m}.${s}`;
}

export function downscaleRgbaToGray(rgba, srcW, srcH, dstW = 160, dstH = 120) {
  const out = new Uint8Array(dstW * dstH);
  const scaleX = srcW / dstW;
  const scaleY = srcH / dstH;
  for (let y = 0; y < dstH; y++) {
    const sy0 = Math.floor(y * scaleY);
    const sy1 = Math.min(srcH, Math.max(sy0 + 1, Math.floor((y + 1) * scaleY)));
    for (let x = 0; x < dstW; x++) {
      const sx0 = Math.floor(x * scaleX);
      const sx1 = Math.min(srcW, Math.max(sx0 + 1, Math.floor((x + 1) * scaleX)));
      let sum = 0;
      let cnt = 0;
      for (let sy = sy0; sy < sy1; sy++) {
        const rowOff = sy * srcW * 4;
        for (let sx = sx0; sx < sx1; sx++) {
          const i = rowOff + sx * 4;
          sum += 0.299 * rgba[i] + 0.587 * rgba[i + 1] + 0.114 * rgba[i + 2];
          cnt++;
        }
      }
      out[y * dstW + x] = Math.round(sum / Math.max(1, cnt));
    }
  }
  return out;
}

export function computeFrameHealth(rgba, width, height) {
  if (!rgba || rgba.length === 0) {
    return { meanBrightness: 0, stdDev: 0 };
  }
  const gray = downscaleRgbaToGray(rgba, width, height, 160, 120);
  const n = gray.length;
  let sum = 0;
  for (let i = 0; i < n; i++) sum += gray[i];
  const mean = sum / n;
  let sq = 0;
  for (let i = 0; i < n; i++) {
    const d = gray[i] - mean;
    sq += d * d;
  }
  return { meanBrightness: mean, stdDev: Math.sqrt(sq / n) };
}

export function anonymizeRgba(rgba, width, height, pixelWidth = 160, silhouetteMode = false) {
  const lowW = Math.max(32, Math.min(width, Math.round(pixelWidth)));
  const lowH = Math.max(24, Math.round((lowW * height) / width));
  const lowRgba = new Uint8ClampedArray(lowW * lowH * 4);
  const scaleX = width / lowW;
  const scaleY = height / lowH;

  for (let y = 0; y < lowH; y++) {
    const sy0 = Math.floor(y * scaleY);
    const sy1 = Math.min(height, Math.max(sy0 + 1, Math.floor((y + 1) * scaleY)));
    for (let x = 0; x < lowW; x++) {
      const sx0 = Math.floor(x * scaleX);
      const sx1 = Math.min(width, Math.max(sx0 + 1, Math.floor((x + 1) * scaleX)));
      let r = 0;
      let g = 0;
      let b = 0;
      let cnt = 0;
      for (let sy = sy0; sy < sy1; sy++) {
        const rowOff = sy * width * 4;
        for (let sx = sx0; sx < sx1; sx++) {
          const i = rowOff + sx * 4;
          r += rgba[i];
          g += rgba[i + 1];
          b += rgba[i + 2];
          cnt++;
        }
      }
      const d = (y * lowW + x) * 4;
      if (silhouetteMode) {
        const lum = Math.round((0.299 * r + 0.587 * g + 0.114 * b) / cnt);
        lowRgba[d] = lum;
        lowRgba[d + 1] = lum;
        lowRgba[d + 2] = lum;
        lowRgba[d + 3] = 255;
      } else {
        lowRgba[d] = Math.round(r / cnt);
        lowRgba[d + 1] = Math.round(g / cnt);
        lowRgba[d + 2] = Math.round(b / cnt);
        lowRgba[d + 3] = 255;
      }
    }
  }

  if (silhouetteMode) {
    // 3x3 box blur repeated twice for strong silhouette privacy
    let buf = new Uint8ClampedArray(lowRgba);
    for (let pass = 0; pass < 2; pass++) {
      const next = new Uint8ClampedArray(buf.length);
      for (let y = 0; y < lowH; y++) {
        for (let x = 0; x < lowW; x++) {
          let sum = 0;
          let cnt = 0;
          for (let dy = -1; dy <= 1; dy++) {
            const ny = Math.max(0, Math.min(lowH - 1, y + dy));
            for (let dx = -1; dx <= 1; dx++) {
              const nx = Math.max(0, Math.min(lowW - 1, x + dx));
              sum += buf[(ny * lowW + nx) * 4];
              cnt++;
            }
          }
          const v = Math.round(sum / cnt);
          const idx = (y * lowW + x) * 4;
          next[idx] = v;
          next[idx + 1] = v;
          next[idx + 2] = v;
          next[idx + 3] = 255;
        }
      }
      buf = next;
    }
    lowRgba.set(buf);
  }

  // Nearest-neighbor upscale back to frame resolution
  const out = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y++) {
    const ly = Math.min(lowH - 1, Math.floor((y * lowH) / height));
    for (let x = 0; x < width; x++) {
      const lx = Math.min(lowW - 1, Math.floor((x * lowW) / width));
      const src = (ly * lowW + lx) * 4;
      const dst = (y * width + x) * 4;
      out[dst] = lowRgba[src];
      out[dst + 1] = lowRgba[src + 1];
      out[dst + 2] = lowRgba[src + 2];
      out[dst + 3] = 255;
    }
  }
  return out;
}

function boxBlurGray(gray, w, h, radius) {
  const tmp = new Float32Array(w * h);
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const off = y * w;
    for (let x = 0; x < w; x++) {
      let s = 0;
      let c = 0;
      const x0 = Math.max(0, x - radius);
      const x1 = Math.min(w - 1, x + radius);
      for (let xx = x0; xx <= x1; xx++) {
        s += gray[off + xx];
        c++;
      }
      tmp[off + x] = s / c;
    }
  }
  for (let y = 0; y < h; y++) {
    const y0 = Math.max(0, y - radius);
    const y1 = Math.min(h - 1, y + radius);
    for (let x = 0; x < w; x++) {
      let s = 0;
      let c = 0;
      for (let yy = y0; yy <= y1; yy++) {
        s += tmp[yy * w + x];
        c++;
      }
      out[y * w + x] = s / c;
    }
  }
  return out;
}

function medianSorted(arr) {
  if (arr.length === 0) return 0;
  const copy = Float32Array.from(arr).sort();
  const mid = Math.floor(copy.length / 2);
  return copy.length % 2 === 0 ? 0.5 * (copy[mid - 1] + copy[mid]) : copy[mid];
}

function sobelMagnitude(arr, w, h) {
  const out = new Float32Array(w * h);
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      const gx =
        -arr[i - w - 1] +
        arr[i - w + 1] -
        2 * arr[i - 1] +
        2 * arr[i + 1] -
        arr[i + w - 1] +
        arr[i + w + 1];
      const gy =
        -arr[i - w - 1] -
        2 * arr[i - w] -
        arr[i - w + 1] +
        arr[i + w - 1] +
        2 * arr[i + w] +
        arr[i + w + 1];
      out[i] = Math.hypot(gx, gy);
    }
  }
  return out;
}

export class BaselineCalibrator {
  constructor(config = {}) {
    this.config = {
      calibrationDurationSec: 3.0,
      minCalibrationFrames: 5,
      maxCalibrationFrames: 60,
      diffPixelThreshold: 22,
      occupancyThresholdPct: 8.0,
      workWidth: 160,
      workHeight: 120,
      ignoreLightingChanges: true,
      stabilizeCameraShake: true,
      maxShakeShiftPx: 8,
      minObjectBlobPct: 3.0,
      structureReflThreshold: 16.0,
      structureGradThreshold: 18.0,
      ...config,
    };
    this.baselineGray = null;
    this.isCalibrating = false;
    this._samples = [];
    this._calibrationStartTs = null;
  }

  get isAllocated() {
    return this.baselineGray !== null;
  }

  get isCalibrated() {
    return this.baselineGray !== null;
  }

  startCalibration() {
    this._samples = [];
    this.baselineGray = null;
    this.isCalibrating = true;
    this._calibrationStartTs = null;
  }

  reset() {
    this._samples = [];
    this.baselineGray = null;
    this.isCalibrating = false;
    this._calibrationStartTs = null;
  }

  _prepareLowresGray(rgba, width, height) {
    const w = this.config.workWidth;
    const h = this.config.workHeight;
    const gray = downscaleRgbaToGray(rgba, width, height, w, h);
    return boxBlurGray(gray, w, h, 2);
  }

  _roiBounds(roiPct) {
    const [xp, yp, wp, hp] = roiPct;
    const wTot = this.config.workWidth;
    const hTot = this.config.workHeight;
    const rx1 = Math.max(0, Math.min(wTot - 1, Math.round((wTot * xp) / 100)));
    const ry1 = Math.max(0, Math.min(hTot - 1, Math.round((hTot * yp) / 100)));
    const rx2 = Math.max(
      rx1 + 1,
      Math.min(wTot, rx1 + Math.max(1, Math.round((wTot * wp) / 100)))
    );
    const ry2 = Math.max(
      ry1 + 1,
      Math.min(hTot, ry1 + Math.max(1, Math.round((hTot * hp) / 100)))
    );
    return [rx1, ry1, rx2, ry2];
  }

  _alignCameraShake(cur, base) {
    const w = this.config.workWidth;
    const h = this.config.workHeight;
    const maxShift = Math.max(0, Math.min(16, Math.round(this.config.maxShakeShiftPx || 0)));
    if (maxShift === 0 || w < 24 || h < 24) {
      return { aligned: cur, shiftPx: 0 };
    }

    const evalShift = (dx, dy) => {
      let sum = 0;
      let cnt = 0;
      for (let y = maxShift; y < h - maxShift; y += 2) {
        for (let x = maxShift; x < w - maxShift; x += 2) {
          const sx = x - dx;
          const sy = y - dy;
          if (sx >= 0 && sx < w && sy >= 0 && sy < h) {
            sum += Math.abs(cur[sy * w + sx] - base[y * w + x]);
            cnt++;
          }
        }
      }
      return cnt > 0 ? sum / cnt : 1e9;
    };

    const zeroMad = evalShift(0, 0);
    let bestDx = 0;
    let bestDy = 0;
    let bestMad = zeroMad;

    // Coarse-to-fine integer shift estimation (~1ms for 160x120)
    for (let dy = -maxShift; dy <= maxShift; dy += 2) {
      for (let dx = -maxShift; dx <= maxShift; dx += 2) {
        const mad = evalShift(dx, dy);
        if (mad < bestMad) {
          bestMad = mad;
          bestDx = dx;
          bestDy = dy;
        }
      }
    }
    const cDx = bestDx;
    const cDy = bestDy;
    for (let dy = Math.max(-maxShift, cDy - 1); dy <= Math.min(maxShift, cDy + 1); dy++) {
      for (let dx = Math.max(-maxShift, cDx - 1); dx <= Math.min(maxShift, cDx + 1); dx++) {
        const mad = evalShift(dx, dy);
        if (mad < bestMad) {
          bestMad = mad;
          bestDx = dx;
          bestDy = dy;
        }
      }
    }

    const shiftPx = Math.hypot(bestDx, bestDy);
    // Apply alignment when displacement is non-trivial and meaningfully reduces error
    if (shiftPx < 0.7 || bestMad > zeroMad * 0.92) {
      return { aligned: cur, shiftPx: 0 };
    }

    const aligned = new Float32Array(w * h);
    for (let y = 0; y < h; y++) {
      const sy = Math.max(0, Math.min(h - 1, y - bestDy));
      for (let x = 0; x < w; x++) {
        const sx = Math.max(0, Math.min(w - 1, x - bestDx));
        aligned[y * w + x] = cur[sy * w + sx];
      }
    }
    return { aligned, shiftPx };
  }

  _normalizeIllumination(cur, base, roiBounds) {
    const w = this.config.workWidth;
    const h = this.config.workHeight;
    const [rx1, ry1, rx2, ry2] = roiBounds;
    const curRef = [];
    const baseRef = [];
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        if (x < rx1 || x >= rx2 || y < ry1 || y >= ry2) {
          const i = y * w + x;
          curRef.push(cur[i]);
          baseRef.push(base[i]);
        }
      }
    }
    const useOutside = curRef.length >= 0.15 * w * h;
    const refC = useOutside ? Float32Array.from(curRef) : cur;
    const refB = useOutside ? Float32Array.from(baseRef) : base;

    const mCur = medianSorted(refC);
    const mBase = medianSorted(refB);
    const devC = new Float32Array(refC.length);
    const devB = new Float32Array(refB.length);
    for (let i = 0; i < refC.length; i++) {
      devC[i] = Math.abs(refC[i] - mCur);
      devB[i] = Math.abs(refB[i] - mBase);
    }
    const sCur = medianSorted(devC) * 1.4826;
    const sBase = medianSorted(devB) * 1.4826;

    const out = new Float32Array(w * h);
    if (sBase >= 3.0 && sCur >= 3.0) {
      const scale = sBase / sCur;
      for (let i = 0; i < out.length; i++) {
        out[i] = Math.max(0, Math.min(255, (cur[i] - mCur) * scale + mBase));
      }
    } else {
      const delta = mCur - mBase;
      for (let i = 0; i < out.length; i++) {
        out[i] = Math.max(0, Math.min(255, cur[i] - delta));
      }
    }
    return out;
  }

  processFrame(rgba, width, height, timestampSec, roiPct) {
    if (this.isCalibrating) {
      if (this._calibrationStartTs === null) this._calibrationStartTs = timestampSec;
      this._samples.push(this._prepareLowresGray(rgba, width, height));

      const elapsed = Math.max(0, timestampSec - this._calibrationStartTs);
      const minF = Math.max(1, this.config.minCalibrationFrames);
      const maxF = Math.max(minF, this.config.maxCalibrationFrames);
      const targetDur = Math.max(0.1, this.config.calibrationDurationSec);

      if (
        (elapsed >= targetDur && this._samples.length >= minF) ||
        this._samples.length >= maxF
      ) {
        const nPx = this.config.workWidth * this.config.workHeight;
        const med = new Float32Array(nPx);
        const col = new Float32Array(this._samples.length);
        for (let i = 0; i < nPx; i++) {
          for (let s = 0; s < this._samples.length; s++) col[s] = this._samples[s][i];
          med[i] = medianSorted(col);
        }
        this.baselineGray = med;
        this._samples = [];
        this.isCalibrating = false;
        return {
          isCalibrated: true,
          isCalibrating: false,
          calibrationProgress: 1.0,
          roiDiffPct: 0.0,
          meanAbsDiff: 0.0,
          isOccupied: false,
          diffMaskRoi: null,
          objectBlobCount: 0,
        };
      }

      const progress = Math.min(
        Math.min(1.0, elapsed / targetDur),
        Math.min(1.0, this._samples.length / minF)
      );
      return {
        isCalibrated: false,
        isCalibrating: true,
        calibrationProgress: progress,
        roiDiffPct: 0.0,
        meanAbsDiff: 0.0,
        isOccupied: false,
        diffMaskRoi: null,
        objectBlobCount: 0,
      };
    }

    if (!this.baselineGray) {
      return {
        isCalibrated: false,
        isCalibrating: false,
        calibrationProgress: 0.0,
        roiDiffPct: 0.0,
        meanAbsDiff: 0.0,
        isOccupied: false,
        diffMaskRoi: null,
        objectBlobCount: 0,
      };
    }

    const w = this.config.workWidth;
    const h = this.config.workHeight;
    const curRaw = this._prepareLowresGray(rgba, width, height);
    let curGray = curRaw;
    let shakeShiftPx = 0.0;
    if (this.config.stabilizeCameraShake) {
      const alignedRes = this._alignCameraShake(curRaw, this.baselineGray);
      curGray = alignedRes.aligned;
      shakeShiftPx = alignedRes.shiftPx;
    }
    const roiBounds = this._roiBounds(roiPct);
    const [rx1, ry1, rx2, ry2] = roiBounds;
    const curNorm = this.config.ignoreLightingChanges
      ? this._normalizeIllumination(curGray, this.baselineGray, roiBounds)
      : curGray;

    const roiW = rx2 - rx1;
    const roiH = ry2 - ry1;
    const roiArea = Math.max(1, roiW * roiH);

    let illumCur = null;
    let illumBase = null;
    let gradCur = null;
    let gradBase = null;
    if (this.config.ignoreLightingChanges) {
      illumCur = boxBlurGray(curNorm, w, h, 14);
      illumBase = boxBlurGray(this.baselineGray, w, h, 14);
      gradCur = sobelMagnitude(curNorm, w, h);
      gradBase = sobelMagnitude(this.baselineGray, w, h);
    }

    const roiBin = new Uint8Array(roiW * roiH);
    let diffSum = 0;
    const useShakeTolerance = Boolean(this.config.stabilizeCameraShake);
    for (let y = ry1; y < ry2; y++) {
      for (let x = rx1; x < rx2; x++) {
        const i = y * w + x;
        let absD = Math.abs(curNorm[i] - this.baselineGray[i]);
        if (useShakeTolerance && absD > 0) {
          for (let oy = -1; oy <= 1; oy++) {
            const ny = Math.max(0, Math.min(h - 1, y + oy));
            for (let ox = -1; ox <= 1; ox++) {
              const nx = Math.max(0, Math.min(w - 1, x + ox));
              const cand = Math.abs(curNorm[i] - this.baselineGray[ny * w + nx]);
              if (cand < absD) absD = cand;
            }
          }
        }
        diffSum += absD;
        let fg = absD >= this.config.diffPixelThreshold;
        if (fg && this.config.ignoreLightingChanges) {
          const rCur = Math.log1p(Math.max(0, curNorm[i])) - Math.log1p(Math.max(0, illumCur[i]));
          const rBase0 =
            Math.log1p(Math.max(0, this.baselineGray[i])) -
            Math.log1p(Math.max(0, illumBase[i]));
          let reflDiff = Math.abs(rCur - rBase0) * 255.0;
          let gradDiff = Math.abs(gradCur[i] - gradBase[i]);
          if (useShakeTolerance) {
            for (let oy = -1; oy <= 1; oy++) {
              const ny = Math.max(0, Math.min(h - 1, y + oy));
              for (let ox = -1; ox <= 1; ox++) {
                const nx = Math.max(0, Math.min(w - 1, x + ox));
                const nb = ny * w + nx;
                const rNb =
                  Math.log1p(Math.max(0, this.baselineGray[nb])) -
                  Math.log1p(Math.max(0, illumBase[nb]));
                reflDiff = Math.min(reflDiff, Math.abs(rCur - rNb) * 255.0);
                gradDiff = Math.min(gradDiff, Math.abs(gradCur[i] - gradBase[nb]));
              }
            }
          }
          fg =
            reflDiff >= this.config.structureReflThreshold ||
            gradDiff >= this.config.structureGradThreshold;
        }
        if (fg) roiBin[(y - ry1) * roiW + (x - rx1)] = 1;
      }
    }

    // 3x3 morphological open (erode -> dilate) then 5x5 close (dilate -> erode)
    const morph = (src, r, mode) => {
      const dst = new Uint8Array(roiW * roiH);
      for (let y = 0; y < roiH; y++) {
        for (let x = 0; x < roiW; x++) {
          let val = mode === "erode" ? 1 : 0;
          for (let dy = -r; dy <= r; dy++) {
            const ny = y + dy;
            if (ny < 0 || ny >= roiH) {
              if (mode === "erode") val = 0;
              continue;
            }
            for (let dx = -r; dx <= r; dx++) {
              const nx = x + dx;
              if (nx < 0 || nx >= roiW) {
                if (mode === "erode") val = 0;
                continue;
              }
              const v = src[ny * roiW + nx];
              if (mode === "erode" && v === 0) val = 0;
              if (mode === "dilate" && v === 1) val = 1;
            }
          }
          dst[y * roiW + x] = val;
        }
      }
      return dst;
    };

    const opened = morph(morph(roiBin, 1, "erode"), 1, "dilate");
    const closed = morph(morph(opened, 3, "dilate"), 3, "erode");

    // Connected components BFS
    const minBlobPx = Math.max(
      8,
      Math.round((roiArea * this.config.minObjectBlobPct) / 100)
    );
    const visited = new Uint8Array(roiW * roiH);
    const cleanMaskFull = new Uint8Array(w * h);
    let blobCount = 0;
    let validPx = 0;

    for (let idx = 0; idx < roiW * roiH; idx++) {
      if (closed[idx] === 0 || visited[idx] === 1) continue;
      const queue = [idx];
      visited[idx] = 1;
      let head = 0;
      while (head < queue.length) {
        const curIdx = queue[head++];
        const cy = Math.floor(curIdx / roiW);
        const cx = curIdx % roiW;
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            const ny = cy + dy;
            const nx = cx + dx;
            if (ny >= 0 && ny < roiH && nx >= 0 && nx < roiW) {
              const nIdx = ny * roiW + nx;
              if (closed[nIdx] === 1 && visited[nIdx] === 0) {
                visited[nIdx] = 1;
                queue.push(nIdx);
              }
            }
          }
        }
      }
      if (queue.length >= minBlobPx) {
        blobCount++;
        validPx += queue.length;
        for (const pIdx of queue) {
          const ry = Math.floor(pIdx / roiW) + ry1;
          const rx = (pIdx % roiW) + rx1;
          cleanMaskFull[ry * w + rx] = 255;
        }
      }
    }

    const roiDiffPct = (validPx / roiArea) * 100.0;
    return {
      isCalibrated: true,
      isCalibrating: false,
      calibrationProgress: 1.0,
      roiDiffPct,
      meanAbsDiff: diffSum / roiArea,
      isOccupied: blobCount > 0 && roiDiffPct >= this.config.occupancyThresholdPct,
      diffMaskRoi: cleanMaskFull,
      objectBlobCount: blobCount,
      shakeShiftPx,
    };
  }
}

function rgbToHsv(r, g, b) {
  const rf = r / 255;
  const gf = g / 255;
  const bf = b / 255;
  const max = Math.max(rf, gf, bf);
  const min = Math.min(rf, gf, bf);
  const d = max - min;
  let h = 0;
  if (d > 1e-6) {
    if (max === rf) h = ((gf - bf) / d) % 6;
    else if (max === gf) h = (bf - rf) / d + 2;
    else h = (rf - gf) / d + 4;
    h *= 30; // OpenCV hue range [0, 180)
    if (h < 0) h += 180;
  }
  const s = max <= 1e-6 ? 0 : (d / max) * 255;
  const v = max * 255;
  return [h, s, v];
}

function normVec(arr) {
  let sum = 0;
  for (let i = 0; i < arr.length; i++) sum += arr[i];
  if (sum > 1e-6) {
    for (let i = 0; i < arr.length; i++) arr[i] /= sum;
  }
  return arr;
}

function histIntersection(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += Math.min(a[i], b[i]);
  return s;
}

function smooth1dHist(arr) {
  const n = arr.length;
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const prev = i > 0 ? arr[i - 1] : arr[0];
    const next = i + 1 < n ? arr[i + 1] : arr[n - 1];
    out[i] = 0.2 * prev + 0.6 * arr[i] + 0.2 * next;
  }
  return normVec(out);
}

function smooth2dHsHist(arr, hBins, sBins) {
  const out = new Float32Array(hBins * sBins);
  for (let h = 0; h < hBins; h++) {
    const hPrev = (h - 1 + hBins) % hBins;
    const hNext = (h + 1) % hBins;
    for (let s = 0; s < sBins; s++) {
      const c = arr[h * sBins + s];
      const l = arr[hPrev * sBins + s];
      const r = arr[hNext * sBins + s];
      const d = s > 0 ? arr[h * sBins + (s - 1)] : c;
      const u = s + 1 < sBins ? arr[h * sBins + (s + 1)] : c;
      out[h * sBins + s] = 0.52 * c + 0.14 * l + 0.14 * r + 0.10 * d + 0.10 * u;
    }
  }
  return normVec(out);
}

export function extractSilhouetteSignature(rgba, width, height, x1, y1, x2, y2) {
  const cx1 = Math.max(0, Math.min(width - 1, Math.round(x1)));
  const cy1 = Math.max(0, Math.min(height - 1, Math.round(y1)));
  const cx2 = Math.max(cx1 + 1, Math.min(width, Math.round(x2)));
  const cy2 = Math.max(cy1 + 1, Math.min(height, Math.round(y2)));
  const bw = cx2 - cx1;
  const bh = cy2 - cy1;
  if (bw < 12 || bh < 24) return null;

  const sampleRegion = (rx1, ry1, rx2, ry2) => {
    const hs = new Float32Array(24); // 8 H x 3 S
    const vh = new Float32Array(4);
    let satSum = 0;
    let cnt = 0;
    for (let y = ry1; y < ry2; y++) {
      for (let x = rx1; x < rx2; x++) {
        const i = (y * width + x) * 4;
        const [h, s, v] = rgbToHsv(rgba[i], rgba[i + 1], rgba[i + 2]);
        const hb = Math.min(7, Math.floor((h / 180) * 8));
        const sb = Math.min(2, Math.floor((s / 256) * 3));
        const vb = Math.min(3, Math.floor((v / 256) * 4));
        hs[hb * 3 + sb] += 1;
        vh[vb] += 1;
        satSum += s;
        cnt++;
      }
    }
    return {
      hs: smooth2dHsHist(normVec(hs), 8, 3),
      v: smooth1dHist(normVec(vh)),
      meanSat: satSum / Math.max(1, cnt),
    };
  };

  // Top 25% head/face region excluded completely
  const ty1 = cy1 + Math.round(0.25 * bh);
  const ty2 = Math.max(ty1 + 1, cy1 + Math.round(0.62 * bh));
  const tx1 = cx1 + Math.round(0.15 * bw);
  const tx2 = Math.max(tx1 + 1, cx1 + Math.round(0.85 * bw));

  const ly1 = ty2;
  const ly2 = Math.max(ly1 + 1, cy1 + Math.round(0.95 * bh));
  const lx1 = cx1 + Math.round(0.2 * bw);
  const lx2 = Math.max(lx1 + 1, cx1 + Math.round(0.8 * bw));

  const torso = sampleRegion(tx1, ty1, tx2, ty2);
  const legs = sampleRegion(lx1, ly1, lx2, ly2);
  const isAchromatic = 0.5 * (torso.meanSat + legs.meanSat) < 30.0;

  return {
    torsoHs: torso.hs,
    torsoV: torso.v,
    legsHs: legs.hs,
    legsV: legs.v,
    relHeight: bh / Math.max(1, height),
    aspectRatio: bw / Math.max(1, bh),
    isAchromatic,
  };
}

export function signatureSimilarity(a, b) {
  const achrom = a.isAchromatic || b.isAchromatic;
  const hsW = achrom ? 0.45 : 0.65;
  const vW = achrom ? 0.55 : 0.35;
  const torsoSim =
    hsW * histIntersection(a.torsoHs, b.torsoHs) +
    vW * histIntersection(a.torsoV, b.torsoV);
  const legsSim =
    hsW * histIntersection(a.legsHs, b.legsHs) +
    vW * histIntersection(a.legsV, b.legsV);
  const heightSim = Math.max(
    0,
    1 - Math.abs(a.relHeight - b.relHeight) / Math.max(0.15, Math.max(a.relHeight, b.relHeight))
  );
  const aspectSim = Math.max(
    0,
    1 -
      Math.abs(a.aspectRatio - b.aspectRatio) /
        Math.max(0.30, Math.max(a.aspectRatio, b.aspectRatio))
  );
  return Math.min(
    1.0,
    0.50 * torsoSim + 0.25 * legsSim + 0.25 * (0.7 * heightSim + 0.3 * aspectSim)
  );
}

export class EphemeralSilhouetteMemory {
  constructor(config = {}) {
    this.config = {
      enabled: true,
      ttlSec: 600.0,
      repeatThreshold: 2,
      similarityThreshold: 0.68,
      minVisitGapSec: 1.5,
      ...config,
    };
    this._clusters = [];
    this._nextId = 1;
  }

  get activeClusterCount() {
    return this._clusters.length;
  }

  reset() {
    this._clusters = [];
    this._nextId = 1;
  }

  purgeExpired(nowTs) {
    const before = this._clusters.length;
    const ttl = Math.max(1, this.config.ttlSec);
    this._clusters = this._clusters.filter((c) => nowTs - c.lastVisitTs <= ttl);
    return before - this._clusters.length;
  }

  _blendSig(oldS, newS, newWeight = 0.25) {
    const oldWeight = 1.0 - newWeight;
    const blend = (oldArr, newArr) => {
      const out = new Float32Array(oldArr.length);
      for (let i = 0; i < out.length; i++) out[i] = oldWeight * oldArr[i] + newWeight * newArr[i];
      return normVec(out);
    };
    return {
      torsoHs: blend(oldS.torsoHs, newS.torsoHs),
      torsoV: blend(oldS.torsoV, newS.torsoV),
      legsHs: blend(oldS.legsHs, newS.legsHs),
      legsV: blend(oldS.legsV, newS.legsV),
      relHeight: oldWeight * oldS.relHeight + newWeight * newS.relHeight,
      aspectRatio: oldWeight * oldS.aspectRatio + newWeight * newS.aspectRatio,
      isAchromatic: oldS.isAchromatic && newS.isAchromatic,
    };
  }

  refineCluster(clusterId, signature) {
    for (const cluster of this._clusters) {
      if (cluster.clusterId === clusterId) {
        cluster.signature = this._blendSig(cluster.signature, signature, 0.35);
        return;
      }
    }
  }

  registerVisit(timestampSec, trackId, signature) {
    this.purgeExpired(timestampSec);
    let best = null;
    let bestSim = -1;
    for (const cluster of this._clusters) {
      const sim = signatureSimilarity(signature, cluster.signature);
      if (sim >= this.config.similarityThreshold && sim > bestSim) {
        best = cluster;
        bestSim = sim;
      }
    }

    if (best) {
      if (timestampSec - best.lastVisitTs < this.config.minVisitGapSec) {
        best.trackIds.add(trackId);
        return {
          clusterId: best.clusterId,
          visitCount: best.visitCount,
          similarity: bestSim,
          isNewVisit: false,
          isRepeatAlert: false,
          isAchromatic: signature.isAchromatic || best.signature.isAchromatic,
        };
      }
      best.visitCount += 1;
      best.lastVisitTs = timestampSec;
      best.trackIds.add(trackId);
      const oldAchrom = best.signature.isAchromatic;
      best.signature = this._blendSig(best.signature, signature, 0.25);

      const repeatThresh = Math.max(2, this.config.repeatThreshold);
      const isRepeatAlert =
        best.visitCount >= repeatThresh && best.visitCount > best.alertEmittedAtCount;
      if (isRepeatAlert) best.alertEmittedAtCount = best.visitCount;

      return {
        clusterId: best.clusterId,
        visitCount: best.visitCount,
        similarity: bestSim,
        isNewVisit: true,
        isRepeatAlert,
        isAchromatic: signature.isAchromatic || oldAchrom,
      };
    }

    const created = {
      clusterId: this._nextId++,
      signature,
      firstVisitTs: timestampSec,
      lastVisitTs: timestampSec,
      visitCount: 1,
      alertEmittedAtCount: 0,
      trackIds: new Set([trackId]),
    };
    this._clusters.push(created);
    return {
      clusterId: created.clusterId,
      visitCount: 1,
      similarity: 1.0,
      isNewVisit: true,
      isRepeatAlert: false,
      isAchromatic: signature.isAchromatic,
    };
  }
}

export function calculateReconciliation(observedApproaches, protocolBallots, ballotsPerVoter) {
  const bpv = Math.max(1, Math.round(ballotsPerVoter || 1));
  const ballots = Math.max(0, Math.round(protocolBallots || 0));
  const observed = Math.max(0, Math.round(observedApproaches || 0));
  const expectedVoters = ballots / bpv;

  if (ballots === 0 && observed === 0) {
    return {
      expectedVoters: 0,
      observedApproaches: 0,
      discrepancyPct: 0,
      statusLabel: "Ожидание данных",
      level: "neutral",
    };
  }
  if (ballots === 0 && observed > 0) {
    return {
      expectedVoters: 0,
      observedApproaches: observed,
      discrepancyPct: 0,
      statusLabel: "Введите данные протокола КОИБ",
      level: "neutral",
    };
  }
  const discrepancyPct = (Math.abs(expectedVoters - observed) / expectedVoters) * 100;
  let level = "ok";
  let statusLabel = `Норма (${discrepancyPct.toFixed(1)}%)`;
  if (discrepancyPct > 15.0) {
    level = "critical";
    statusLabel = `Критическое расхождение (${discrepancyPct.toFixed(1)}%)`;
  } else if (discrepancyPct > 5.0) {
    level = "warning";
    statusLabel = `Предупреждение (${discrepancyPct.toFixed(1)}%)`;
  }
  return {
    expectedVoters,
    observedApproaches: observed,
    discrepancyPct,
    statusLabel,
    level,
  };
}

export class SimpleIouTracker {
  constructor(maxMisses = 20, iouThresh = 0.25) {
    this.maxMisses = maxMisses;
    this.iouThresh = iouThresh;
    this._tracks = [];
    this._nextId = 1;
  }

  reset() {
    this._tracks = [];
    this._nextId = 1;
  }

  static _iou(a, b) {
    const ix1 = Math.max(a.x1, b.x1);
    const iy1 = Math.max(a.y1, b.y1);
    const ix2 = Math.min(a.x2, b.x2);
    const iy2 = Math.min(a.y2, b.y2);
    const iw = Math.max(0, ix2 - ix1);
    const ih = Math.max(0, iy2 - iy1);
    const inter = iw * ih;
    if (inter <= 0) return 0;
    const union =
      (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
    return union > 0 ? inter / union : 0;
  }

  update(rawBoxes) {
    const matched = new Set();
    const out = [];
    for (const box of rawBoxes) {
      let bestIdx = -1;
      let bestIou = this.iouThresh;
      for (let i = 0; i < this._tracks.length; i++) {
        if (matched.has(i)) continue;
        const iou = SimpleIouTracker._iou(box, this._tracks[i]);
        if (iou >= bestIou) {
          bestIou = iou;
          bestIdx = i;
        }
      }
      if (bestIdx >= 0) {
        matched.add(bestIdx);
        const tr = this._tracks[bestIdx];
        tr.x1 = box.x1;
        tr.y1 = box.y1;
        tr.x2 = box.x2;
        tr.y2 = box.y2;
        tr.conf = box.conf;
        tr.misses = 0;
        out.push({ ...box, trackId: tr.trackId });
      } else {
        const trackId = this._nextId++;
        this._tracks.push({ ...box, trackId, misses: 0 });
        matched.add(this._tracks.length - 1);
        out.push({ ...box, trackId });
      }
    }
    for (let i = 0; i < this._tracks.length; i++) {
      if (!matched.has(i)) this._tracks[i].misses += 1;
    }
    this._tracks = this._tracks.filter((t) => t.misses <= this.maxMisses);
    return out;
  }
}

export class YoloOnnxDetector {
  constructor() {
    this.session = null;
    this.tracker = new SimpleIouTracker();
    this.inputSize = 320;
    this.ready = false;
  }

  async init(ort, modelUrl = "./models/yolov8n.onnx", wasmPaths = "./vendor/") {
    if (!ort) return false;
    ort.env.wasm.wasmPaths = wasmPaths;
    ort.env.wasm.numThreads = 1;
    this.session = await ort.InferenceSession.create(modelUrl, {
      executionProviders: ["wasm"],
    });
    this.ready = true;
    return true;
  }

  resetTracker() {
    this.tracker.reset();
  }

  async detectAndTrack(ort, rgba, width, height, confThresh = 0.35) {
    if (!this.ready || !this.session) return [];
    const s = this.inputSize;
    const tensorData = new Float32Array(3 * s * s);
    const scaleX = width / s;
    const scaleY = height / s;
    const planeSize = s * s;

    for (let y = 0; y < s; y++) {
      const sy = Math.min(height - 1, Math.floor(y * scaleY));
      for (let x = 0; x < s; x++) {
        const sx = Math.min(width - 1, Math.floor(x * scaleX));
        const src = (sy * width + sx) * 4;
        const dst = y * s + x;
        tensorData[dst] = rgba[src] / 255.0;
        tensorData[planeSize + dst] = rgba[src + 1] / 255.0;
        tensorData[2 * planeSize + dst] = rgba[src + 2] / 255.0;
      }
    }

    const inputName = this.session.inputNames[0];
    const inputTensor = new ort.Tensor("float32", tensorData, [1, 3, s, s]);
    const results = await this.session.run({ [inputName]: inputTensor });
    const output = results[this.session.outputNames[0]];
    const data = output.data;
    const dims = output.dims; // [1, 84, 2100]
    const numBoxes = dims[2];

    const candidates = [];
    for (let i = 0; i < numBoxes; i++) {
      const personScore = data[4 * numBoxes + i];
      if (personScore < confThresh) continue;
      const cx = data[0 * numBoxes + i] * scaleX;
      const cy = data[1 * numBoxes + i] * scaleY;
      const bw = data[2 * numBoxes + i] * scaleX;
      const bh = data[3 * numBoxes + i] * scaleY;
      candidates.push({
        x1: Math.max(0, Math.round(cx - bw / 2)),
        y1: Math.max(0, Math.round(cy - bh / 2)),
        x2: Math.min(width, Math.round(cx + bw / 2)),
        y2: Math.min(height, Math.round(cy + bh / 2)),
        conf: personScore,
      });
    }

    // NMS
    candidates.sort((a, b) => b.conf - a.conf);
    const picked = [];
    for (const c of candidates) {
      let suppressed = false;
      for (const p of picked) {
        if (SimpleIouTracker._iou(c, p) > 0.45) {
          suppressed = true;
          break;
        }
      }
      if (!suppressed) picked.push(c);
    }

    return this.tracker.update(picked);
  }
}

export class KoibMonitor {
  constructor(config = {}) {
    this.config = {
      roiXPct: 0.0,
      roiYPct: 0.0,
      roiWPct: 100.0,
      roiHPct: 100.0,
      dwellThresholdSec: 15.0,
      occlusionDurationSec: 3.0,
      brightnessThreshold: 25.0,
      stdThreshold: 12.0,
      flickerGraceSec: 1.5,
      pixelWidth: 160,
      silhouetteMode: false,
      cameraName: "КОИБ-1",
      autoCalibrateOnStart: true,
      calibrationDurationSec: 3.0,
      baselineDiffPixelThreshold: 22,
      baselineOccupancyPct: 8.0,
      showDiffOverlay: false,
      boothLabel: "кабинка 1",
      ignoreLightingChanges: true,
      stabilizeCameraShake: true,
      useWallClockForLog: false,
      enableAppearanceCheck: true,
      appearanceTtlMin: 10,
      appearanceRepeatThreshold: 2,
      appearanceSimilarityThreshold: 0.68,
      cameraVfovDeg: 55.0,
      personHeightM: 1.7,
      maxInteractionDistanceM: 8.0,
      enableDropCounter: true,
      dropMotionThreshold: 14.0,
      maxDropsPerVisit: 2,
      ...config,
    };
    this.uniqueRoiIds = new Set();
    this.events = [];
    this.activityLog = [];
    this.calibrator = new BaselineCalibrator();
    this.appearanceMemory = new EphemeralSilhouetteMemory();
    this.lastBaselineResult = null;
    this.untrackedBaselineApproaches = 0;
    this.currentBaselineDwellSec = 0;
    this.totalDrops = 0;
    this.lastNearestDistanceM = null;
    this.lastDetMeta = new Map();
    this._visits = new Map();
    this._baselineEpisode = null;
    this._occlusionStartTs = null;
    this._activeOcclusionEvent = null;
    this.isCurrentlyOccluded = false;
    this.lastTimestampSec = 0;
    this._boothOccupied = false;
    this._boothEnterTs = null;
    this._boothLastSeenTs = null;
    this._boothHadAnomaly = false;
    this._boothVisitDrops = 0;
    this._boothMultiDropAlerted = false;
    this._prevMotionGray = null;
    this._dropPulseActive = false;
    this._lastDropTs = -999.0;
    this._wasCalibratedLogged = false;
    this.syncConfig();
  }

  get totalApproaches() {
    return this.uniqueRoiIds.size + this.untrackedBaselineApproaches;
  }

  syncConfig() {
    this.calibrator.config.calibrationDurationSec = this.config.calibrationDurationSec;
    this.calibrator.config.diffPixelThreshold = this.config.baselineDiffPixelThreshold;
    this.calibrator.config.occupancyThresholdPct = this.config.baselineOccupancyPct;
    this.calibrator.config.ignoreLightingChanges = this.config.ignoreLightingChanges;
    this.calibrator.config.stabilizeCameraShake = this.config.stabilizeCameraShake;

    this.appearanceMemory.config.enabled = this.config.enableAppearanceCheck;
    this.appearanceMemory.config.ttlSec = Math.max(1, this.config.appearanceTtlMin) * 60;
    this.appearanceMemory.config.repeatThreshold = Math.max(
      2,
      this.config.appearanceRepeatThreshold
    );
    this.appearanceMemory.config.similarityThreshold =
      this.config.appearanceSimilarityThreshold;
    this.appearanceMemory.config.minVisitGapSec = Math.min(
      1.5,
      Math.max(0.5, this.config.flickerGraceSec * 0.5)
    );
  }

  estimateDistanceM(det, frameW, frameH) {
    const vfov = Math.max(20.0, Math.min(110.0, Number(this.config.cameraVfovDeg) || 55.0));
    const fPx = (frameH * 0.5) / Math.tan(((vfov * 0.5) * Math.PI) / 180.0);
    const bw = Math.max(8.0, det.x2 - det.x1);
    const bh = Math.max(12.0, det.y2 - det.y1);
    const distH = ((Number(this.config.personHeightM) || 1.7) * fPx) / bh;
    let dist = distH;
    if (det.y2 >= frameH * 0.94) {
      const distW = (0.46 * fPx) / bw;
      dist = Math.min(distH, distW);
    }
    return Number(Math.max(0.3, Math.min(15.0, dist)).toFixed(2));
  }

  _updateDropCounter(
    timestampSec,
    frameW,
    frameH,
    anonRgba,
    roi,
    inRangeDetections,
    baselineOccupied
  ) {
    if (!this.config.enableDropCounter || !anonRgba) return;
    const raw = downscaleRgbaToGray(anonRgba, frameW, frameH, 160, 120);
    const gray = boxBlurGray(raw, 160, 120, 2);
    if (!this._prevMotionGray || this._prevMotionGray.length !== gray.length) {
      this._prevMotionGray = gray;
      return;
    }

    const prev = this._prevMotionGray;
    this._prevMotionGray = gray;

    if (inRangeDetections.length === 0 && !baselineOccupied) {
      this._dropPulseActive = false;
      return;
    }

    const sx = 160.0 / Math.max(1, frameW);
    const sy = 120.0 / Math.max(1, frameH);
    let ix1;
    let iy1;
    let ix2;
    let iy2;

    if (inRangeDetections.length > 0) {
      let bestDet = inRangeDetections[0];
      let bestArea = -1;
      for (const d of inRangeDetections) {
        const a = (d.x2 - d.x1) * (d.y2 - d.y1);
        if (a > bestArea) {
          bestArea = a;
          bestDet = d;
        }
      }
      const bh = bestDet.y2 - bestDet.y1;
      ix1 = Math.max(0, Math.min(159, Math.round(bestDet.x1 * sx)));
      ix2 = Math.max(ix1 + 1, Math.min(160, Math.round(bestDet.x2 * sx)));
      iy1 = Math.max(0, Math.min(119, Math.round((bestDet.y1 + 0.4 * bh) * sy)));
      iy2 = Math.max(iy1 + 1, Math.min(120, Math.round(bestDet.y2 * sy)));
    } else {
      const [rx1, ry1, rx2, ry2] = roi;
      ix1 = Math.max(0, Math.min(159, Math.round(rx1 * sx)));
      ix2 = Math.max(ix1 + 1, Math.min(160, Math.round(rx2 * sx)));
      iy1 = Math.max(0, Math.min(119, Math.round((ry1 + 0.35 * (ry2 - ry1)) * sy)));
      iy2 = Math.max(iy1 + 1, Math.min(120, Math.round(ry2 * sy)));
    }

    const vals = [];
    for (let y = iy1; y < iy2; y++) {
      for (let x = ix1; x < ix2; x++) {
        const idx = y * 160 + x;
        vals.push(Math.abs(gray[idx] - prev[idx]));
      }
    }
    if (vals.length === 0) return;
    vals.sort((a, b) => a - b);
    const pIdx = Math.min(vals.length - 1, Math.floor(vals.length * 0.92));
    const pulseEnergy = vals[pIdx];
    const thresh = Number(this.config.dropMotionThreshold) || 14.0;

    if (
      pulseEnergy >= thresh &&
      !this._dropPulseActive &&
      timestampSec - this._lastDropTs >= 0.9
    ) {
      this._dropPulseActive = true;
      this._lastDropTs = timestampSec;
      this.totalDrops += 1;
      this._boothVisitDrops += 1;
      for (const det of inRangeDetections) {
        const v = this._visits.get(det.trackId);
        if (v) v.dropCount += 1;
      }

      const maxNorm = Math.max(1, Math.round(this.config.maxDropsPerVisit || 2));
      if (this._boothVisitDrops > maxNorm && !this._boothMultiDropAlerted) {
        this._boothMultiDropAlerted = true;
        this._boothHadAnomaly = true;
        const distNote =
          this.lastNearestDistanceM !== null
            ? `, дистанция ~${this.lastNearestDistanceM.toFixed(1)} м`
            : "";
        const details = `За один подход зафиксировано ~${this._boothVisitDrops} опусканий при норме <= ${maxNorm}${distNote}`;
        const objId =
          inRangeDetections.length > 0 ? `ID-${inRangeDetections[0].trackId}` : "УРНА-ЗОНА";
        this.events.push({
          timecode: formatTimecode(timestampSec),
          timestampSec,
          anomalyType: "Множественное опускание в урну за подход",
          objectId: objId,
          durationSec: 0,
          details,
          cameraName: this.config.cameraName,
        });
        const tLbl = formatLogTime(timestampSec, this.config.useWallClockForLog);
        this._appendLog(
          timestampSec,
          `АНОМАЛИЯ — ${tLbl} ${this.config.boothLabel}: Множественное опускание в урну за подход (${details})`,
          true
        );
      }
    } else if (pulseEnergy <= thresh * 0.45) {
      this._dropPulseActive = false;
    }
  }

  startCalibration() {
    this.syncConfig();
    this.calibrator.startCalibration();
    this.lastBaselineResult = null;
    this._baselineEpisode = null;
    this.currentBaselineDwellSec = 0;
    this._wasCalibratedLogged = false;
  }

  evaluateBaseline(rgba, width, height, timestampSec) {
    this.syncConfig();
    const res = this.calibrator.processFrame(rgba, width, height, timestampSec, [
      this.config.roiXPct,
      this.config.roiYPct,
      this.config.roiWPct,
      this.config.roiHPct,
    ]);
    this.lastBaselineResult = res;
    return res;
  }

  getRoiRect(frameW, frameH) {
    const x1 = Math.max(
      0,
      Math.min(frameW - 1, Math.round((frameW * this.config.roiXPct) / 100))
    );
    const y1 = Math.max(
      0,
      Math.min(frameH - 1, Math.round((frameH * this.config.roiYPct) / 100))
    );
    const x2 = Math.max(
      x1 + 1,
      Math.min(frameW, x1 + Math.max(1, Math.round((frameW * this.config.roiWPct) / 100)))
    );
    const y2 = Math.max(
      y1 + 1,
      Math.min(frameH, y1 + Math.max(1, Math.round((frameH * this.config.roiHPct) / 100)))
    );
    return [x1, y1, x2, y2];
  }

  _appendLog(timestampSec, message, isAnomaly = false) {
    this.activityLog.push({
      timestampSec,
      timeLabel: formatLogTime(timestampSec, this.config.useWallClockForLog),
      cameraName: this.config.cameraName,
      message,
      isAnomaly,
    });
  }

  update(
    timestampSec,
    frameW,
    frameH,
    detections,
    meanBrightness,
    stdDev,
    baselineResult = null,
    anonRgba = null
  ) {
    this.lastTimestampSec = Math.max(this.lastTimestampSec, timestampSec);
    this.syncConfig();
    this.appearanceMemory.purgeExpired(timestampSec);
    if (baselineResult) this.lastBaselineResult = baselineResult;

    if (baselineResult && baselineResult.isCalibrating) {
      this._visits.clear();
      this.currentBaselineDwellSec = 0;
      this.lastNearestDistanceM = null;
      return new Map();
    }

    if (baselineResult && baselineResult.isCalibrated && !this._wasCalibratedLogged) {
      this._wasCalibratedLogged = true;
      const tLbl = formatLogTime(timestampSec, this.config.useWallClockForLog);
      this._appendLog(
        timestampSec,
        `${tLbl} ${this.config.boothLabel} калибровка пустой сцены завершена`,
        false
      );
    }

    const occludedNow =
      meanBrightness < this.config.brightnessThreshold ||
      stdDev < this.config.stdThreshold;

    const roi = this.getRoiRect(frameW, frameH);
    const [rx1, ry1, rx2, ry2] = roi;
    const activeDwells = new Map();
    const inRangeDetections = [];
    let nearestDist = null;
    this.lastDetMeta.clear();

    for (const det of detections) {
      const cx = (det.x1 + det.x2) / 2;
      const cy = (det.y1 + det.y2) / 2;
      if (cx < rx1 || cx > rx2 || cy < ry1 || cy > ry2) continue;

      const distM = this.estimateDistanceM(det, frameW, frameH);
      if (nearestDist === null || distM < nearestDist) nearestDist = distM;
      if (distM > (Number(this.config.maxInteractionDistanceM) || 8.0)) continue;

      inRangeDetections.push(det);
      this.uniqueRoiIds.add(det.trackId);
      let visit = this._visits.get(det.trackId);
      if (!visit || timestampSec - visit.lastSeenTs > this.config.flickerGraceSec) {
        visit = {
          visitStartTs: timestampSec,
          lastSeenTs: timestampSec,
          currentDwellSec: 0,
          activeEvent: null,
          appearanceRegistered: false,
          repeatCount: 0,
          repeatAlert: false,
          framesSeen: 0,
          clusterId: null,
          lastDistanceM: distM,
          dropCount: 0,
        };
        this._visits.set(det.trackId, visit);
      } else {
        visit.lastSeenTs = timestampSec;
        visit.currentDwellSec = Math.max(0, timestampSec - visit.visitStartTs);
      }

      visit.framesSeen += 1;
      visit.lastDistanceM = distM;
      activeDwells.set(det.trackId, visit.currentDwellSec);

      if (
        this.config.enableAppearanceCheck &&
        !this.config.silhouetteMode &&
        anonRgba
      ) {
        if (!visit.appearanceRegistered || visit.framesSeen === 5) {
          const sig = extractSilhouetteSignature(
            anonRgba,
            frameW,
            frameH,
            det.x1,
            det.y1,
            det.x2,
            det.y2
          );
          if (sig) {
            if (!visit.appearanceRegistered) {
              const match = this.appearanceMemory.registerVisit(
                timestampSec,
                det.trackId,
                sig
              );
              visit.appearanceRegistered = true;
              visit.clusterId = match.clusterId;
              visit.repeatCount = match.visitCount;
              visit.repeatAlert = match.isRepeatAlert;
              if (match.isRepeatAlert) {
                const achromNote = match.isAchromatic
                  ? "; тёмная/нейтральная одежда — требует проверки наблюдателем"
                  : "";
                const details =
                  `Схожий силуэт одежды/роста (сходство ${Math.round(match.similarity * 100)}%) ` +
                  `зафиксирован ${match.visitCount}-й раз за ${this.config.appearanceTtlMin} мин (без биометрии)${achromNote}`;
                this.events.push({
                  timecode: formatTimecode(timestampSec),
                  timestampSec,
                  anomalyType: "Повторный схожий силуэт у КОИБ",
                  objectId: `СИЛУЭТ-S${match.clusterId}`,
                  durationSec: 0,
                  details,
                  cameraName: this.config.cameraName,
                });
                this._boothHadAnomaly = true;
                const tLbl = formatLogTime(timestampSec, this.config.useWallClockForLog);
                this._appendLog(
                  timestampSec,
                  `АНОМАЛИЯ — ${tLbl} ${this.config.boothLabel}: Повторный схожий силуэт (${match.visitCount}-й подход, сходство ${Math.round(match.similarity * 100)}%)`,
                  true
                );
              }
            } else if (visit.framesSeen === 5 && visit.clusterId !== null) {
              this.appearanceMemory.refineCluster(visit.clusterId, sig);
            }
          }
        }
      }

      if (visit.currentDwellSec >= this.config.dwellThresholdSec) {
        if (!visit.activeEvent) {
          const ev = {
            timecode: formatTimecode(visit.visitStartTs),
            timestampSec: visit.visitStartTs,
            anomalyType: "Подозрение на вброс / затянувшийся подход",
            objectId: `ID-${det.trackId}`,
            durationSec: Number(visit.currentDwellSec.toFixed(1)),
            details: `Пребывание в зоне КОИБ превысило порог ${Math.round(this.config.dwellThresholdSec)} с`,
            cameraName: this.config.cameraName,
          };
          this.events.push(ev);
          visit.activeEvent = ev;
          this._boothHadAnomaly = true;
          const tLbl = formatLogTime(timestampSec, this.config.useWallClockForLog);
          this._appendLog(
            timestampSec,
            `АНОМАЛИЯ — ${tLbl} ${this.config.boothLabel}: ${ev.anomalyType} (${ev.objectId})`,
            true
          );
        } else {
          visit.activeEvent.durationSec = Number(visit.currentDwellSec.toFixed(1));
        }
      }

      this.lastDetMeta.set(det.trackId, {
        distanceM: distM,
        dropCount: visit.dropCount,
        repeatCount: visit.repeatCount,
        repeatAlert: visit.repeatAlert,
      });
    }

    this.lastNearestDistanceM = nearestDist;

    for (const [tid, v] of this._visits.entries()) {
      if (timestampSec - v.lastSeenTs > this.config.flickerGraceSec) {
        this._visits.delete(tid);
      }
    }

    let baselineOccupiedNow = false;
    if (!occludedNow && baselineResult && baselineResult.isCalibrated) {
      if (baselineResult.isOccupied) {
        baselineOccupiedNow = true;
        if (
          !this._baselineEpisode ||
          timestampSec - this._baselineEpisode.lastSeenTs > this.config.flickerGraceSec
        ) {
          this._baselineEpisode = {
            startTs: timestampSec,
            lastSeenTs: timestampSec,
            matchedByYolo: activeDwells.size > 0,
            countedUntracked: false,
            activeEvent: null,
          };
        } else {
          this._baselineEpisode.lastSeenTs = timestampSec;
          if (activeDwells.size > 0) this._baselineEpisode.matchedByYolo = true;
        }
        const dwell = Math.max(0, timestampSec - this._baselineEpisode.startTs);
        this.currentBaselineDwellSec = dwell;
        if (
          !this._baselineEpisode.matchedByYolo &&
          !this._baselineEpisode.countedUntracked &&
          dwell >= 0.5
        ) {
          this.untrackedBaselineApproaches += 1;
          this._baselineEpisode.countedUntracked = true;
        }
        if (
          !this._baselineEpisode.matchedByYolo &&
          dwell >= this.config.dwellThresholdSec
        ) {
          const details = `Отклонение от пустой сцены ${baselineResult.roiDiffPct.toFixed(1)}% превысило порог ${Math.round(this.config.dwellThresholdSec)} с`;
          if (!this._baselineEpisode.activeEvent) {
            const ev = {
              timecode: formatTimecode(this._baselineEpisode.startTs),
              timestampSec: this._baselineEpisode.startTs,
              anomalyType: "Подозрение на вброс / затянувшийся подход",
              objectId: "ФОН-ЗОНА",
              durationSec: Number(dwell.toFixed(1)),
              details,
              cameraName: this.config.cameraName,
            };
            this.events.push(ev);
            this._baselineEpisode.activeEvent = ev;
            this._boothHadAnomaly = true;
            const tLbl = formatLogTime(timestampSec, this.config.useWallClockForLog);
            this._appendLog(
              timestampSec,
              `АНОМАЛИЯ — ${tLbl} ${this.config.boothLabel}: ${ev.anomalyType} (${details})`,
              true
            );
          } else {
            this._baselineEpisode.activeEvent.durationSec = Number(dwell.toFixed(1));
            this._baselineEpisode.activeEvent.details = details;
          }
        }
      } else if (
        this._baselineEpisode &&
        timestampSec - this._baselineEpisode.lastSeenTs > this.config.flickerGraceSec
      ) {
        this._baselineEpisode = null;
        this.currentBaselineDwellSec = 0;
      }
    } else {
      this.currentBaselineDwellSec = 0;
    }

    const occupiedNow = activeDwells.size > 0 || baselineOccupiedNow;
    this._updateDropCounter(
      timestampSec,
      frameW,
      frameH,
      anonRgba,
      roi,
      inRangeDetections,
      baselineOccupiedNow
    );
    for (const d of inRangeDetections) {
      const m = this.lastDetMeta.get(d.trackId);
      const v = this._visits.get(d.trackId);
      if (m && v) m.dropCount = v.dropCount;
    }

    if (occupiedNow) {
      this._boothLastSeenTs = timestampSec;
      if (!this._boothOccupied) {
        this._boothOccupied = true;
        this._boothEnterTs = timestampSec;
        this._boothVisitDrops = 0;
        this._boothMultiDropAlerted = false;
        this._boothHadAnomaly =
          Array.from(activeDwells.values()).some(
            (d) => d >= this.config.dwellThresholdSec
          ) ||
          Array.from(this._visits.values()).some((v) => v.repeatAlert);
        const tLbl = formatLogTime(timestampSec, this.config.useWallClockForLog);
        this._appendLog(
          timestampSec,
          `${tLbl} ${this.config.boothLabel} человек зашёл`,
          false
        );
      }
    } else if (this._boothOccupied && this._boothLastSeenTs !== null) {
      if (timestampSec - this._boothLastSeenTs > this.config.flickerGraceSec) {
        const enterTs = this._boothEnterTs ?? this._boothLastSeenTs;
        const dwell = Math.max(0, this._boothLastSeenTs - enterTs);
        const tLbl = formatLogTime(timestampSec, this.config.useWallClockForLog);
        const dropNote =
          this.config.enableDropCounter && this._boothVisitDrops > 0
            ? `, опусканий в урну: ~${this._boothVisitDrops}`
            : "";
        this._appendLog(
          timestampSec,
          `${tLbl} ${this.config.boothLabel} человек вышел (в зоне ${dwell.toFixed(1)} с${dropNote})`,
          false
        );
        if (this._boothHadAnomaly) {
          this._appendLog(timestampSec, "АНОМАЛИЯ", true);
        }
        this._boothOccupied = false;
        this._boothEnterTs = null;
        this._boothLastSeenTs = null;
        this._boothHadAnomaly = false;
        this._boothVisitDrops = 0;
        this._boothMultiDropAlerted = false;
      }
    }

    if (occludedNow) {
      if (this._occlusionStartTs === null) this._occlusionStartTs = timestampSec;
      const occDur = Math.max(0, timestampSec - this._occlusionStartTs);
      if (occDur >= this.config.occlusionDurationSec) {
        this.isCurrentlyOccluded = true;
        const details = `Яркость=${meanBrightness.toFixed(1)} (<${Math.round(this.config.brightnessThreshold)}), СКО=${stdDev.toFixed(1)} (<${Math.round(this.config.stdThreshold)})`;
        if (!this._activeOcclusionEvent) {
          const ev = {
            timecode: formatTimecode(this._occlusionStartTs),
            timestampSec: this._occlusionStartTs,
            anomalyType: "Перекрытие обзора камеры",
            objectId: "КАМЕРА",
            durationSec: Number(occDur.toFixed(1)),
            details,
            cameraName: this.config.cameraName,
          };
          this.events.push(ev);
          this._activeOcclusionEvent = ev;
          const tLbl = formatLogTime(timestampSec, this.config.useWallClockForLog);
          this._appendLog(
            timestampSec,
            `АНОМАЛИЯ — ${tLbl} ${this.config.boothLabel}: ${ev.anomalyType} (${details})`,
            true
          );
        } else {
          this._activeOcclusionEvent.durationSec = Number(occDur.toFixed(1));
          this._activeOcclusionEvent.details = details;
        }
      }
    } else {
      this._occlusionStartTs = null;
      this._activeOcclusionEvent = null;
      this.isCurrentlyOccluded = false;
    }

    return activeDwells;
  }
}

export class DualKoibCoordinator {
  constructor(config = {}) {
    this.config = {
      linkMode: "two_koibs",
      imbalanceMinApproaches: 10,
      imbalanceShareThreshold: 0.8,
      angleMismatchDurationSec: 5.0,
      angleCountDiffPct: 25.0,
      ...config,
    };
    this.events = [];
    this.activityLog = [];
    this._bothOccludedEvent = null;
    this._bothOccludedStartTs = null;
    this._imbalanceEvent = null;
    this._mismatchStartTs = null;
    this._mismatchEvent = null;
    this._countDiffEvent = null;
  }

  _isOccupied(monitor, activeDwells) {
    return (
      activeDwells.size > 0 ||
      Boolean(monitor.lastBaselineResult && monitor.lastBaselineResult.isOccupied)
    );
  }

  _logCross(timestampSec, useWallClock, ev) {
    const tLbl = formatLogTime(timestampSec, useWallClock);
    this.activityLog.push({
      timestampSec,
      timeLabel: tLbl,
      cameraName: "СВЯЗКА КОИБ-1+2",
      message: `АНОМАЛИЯ — ${tLbl} связка камер: ${ev.anomalyType} (${ev.details})`,
      isAnomaly: true,
    });
  }

  evaluate(timestampSec, monitor1, monitor2, activeDwells1, activeDwells2) {
    const a1 = monitor1.totalApproaches;
    const a2 = monitor2.totalApproaches;
    const occ1 = this._isOccupied(monitor1, activeDwells1);
    const occ2 = this._isOccupied(monitor2, activeDwells2);
    const bothOccluded = monitor1.isCurrentlyOccluded && monitor2.isCurrentlyOccluded;
    const useWall = monitor1.config.useWallClockForLog;

    if (bothOccluded) {
      if (this._bothOccludedStartTs === null) this._bothOccludedStartTs = timestampSec;
      const dur = Math.max(0, timestampSec - this._bothOccludedStartTs);
      if (!this._bothOccludedEvent) {
        const ev = {
          timecode: formatTimecode(this._bothOccludedStartTs),
          timestampSec: this._bothOccludedStartTs,
          anomalyType: "Синхронное перекрытие обеих камер КОИБ",
          objectId: "КАМЕРЫ 1+2",
          durationSec: Number(dur.toFixed(1)),
          details: "Обе камеры одновременно потеряли обзор зоны КОИБ.",
          cameraName: "СВЯЗКА КОИБ-1+2",
        };
        this.events.push(ev);
        this._bothOccludedEvent = ev;
        this._logCross(timestampSec, useWall, ev);
      } else {
        this._bothOccludedEvent.durationSec = Number(dur.toFixed(1));
      }
    } else {
      this._bothOccludedStartTs = null;
      this._bothOccludedEvent = null;
    }

    if (this.config.linkMode === "dual_angle") {
      const combined = Math.max(a1, a2);
      const crossConfirmed = occ1 && occ2;
      if (occ1 !== occ2) {
        if (this._mismatchStartTs === null) this._mismatchStartTs = timestampSec;
        const dur = Math.max(0, timestampSec - this._mismatchStartTs);
        if (dur >= this.config.angleMismatchDurationSec) {
          const details = `Зона 1: ${occ1 ? "занята" : "пусто"}, Зона 2: ${occ2 ? "занята" : "пусто"}`;
          if (!this._mismatchEvent) {
            const ev = {
              timecode: formatTimecode(this._mismatchStartTs),
              timestampSec: this._mismatchStartTs,
              anomalyType: "Рассинхронизация камер одного КОИБ",
              objectId: "РАКУРСЫ 1+2",
              durationSec: Number(dur.toFixed(1)),
              details,
              cameraName: "СВЯЗКА КОИБ-1+2",
            };
            this.events.push(ev);
            this._mismatchEvent = ev;
            this._logCross(timestampSec, useWall, ev);
          } else {
            this._mismatchEvent.durationSec = Number(dur.toFixed(1));
            this._mismatchEvent.details = details;
          }
        }
      } else {
        this._mismatchStartTs = null;
        this._mismatchEvent = null;
      }

      const maxCount = Math.max(a1, a2);
      const countDiffPct = maxCount > 0 ? (Math.abs(a1 - a2) / maxCount) * 100 : 0;
      const hasCountMismatch =
        maxCount >= 5 && countDiffPct >= this.config.angleCountDiffPct;
      if (hasCountMismatch) {
        const details = `КОИБ-1=${a1}, КОИБ-2=${a2} (расхождение ${countDiffPct.toFixed(1)}%)`;
        if (!this._countDiffEvent) {
          const ev = {
            timecode: formatTimecode(timestampSec),
            timestampSec,
            anomalyType: "Расхождение счётчиков ракурсов КОИБ",
            objectId: "РАКУРСЫ 1+2",
            durationSec: 0,
            details,
            cameraName: "СВЯЗКА КОИБ-1+2",
          };
          this.events.push(ev);
          this._countDiffEvent = ev;
          this._logCross(timestampSec, useWall, ev);
        } else {
          this._countDiffEvent.details = details;
        }
      }

      let linkStatusLevel = "ok";
      let linkStatusLabel = `Синхронная работа двух ракурсов (К1=${a1}, К2=${a2})`;
      if (bothOccluded) {
        linkStatusLevel = "critical";
        linkStatusLabel = "Критично: синхронное перекрытие обеих камер";
      } else if (this._mismatchEvent || hasCountMismatch) {
        linkStatusLevel = "warning";
        linkStatusLabel = `Внимание: расхождение ракурсов (К1=${a1}, К2=${a2})`;
      } else if (crossConfirmed) {
        linkStatusLabel = "Подтверждено обеими зонами (присутствие у КОИБ)";
      }
      return {
        linkMode: this.config.linkMode,
        approachesCam1: a1,
        approachesCam2: a2,
        combinedApproaches: combined,
        linkStatusLabel,
        linkStatusLevel,
        bothOccluded,
        crossConfirmedOccupied: crossConfirmed,
      };
    }

    const combined = a1 + a2;
    let hasImbalance = false;
    if (combined >= this.config.imbalanceMinApproaches && combined > 0) {
      const share = Math.max(a1, a2) / combined;
      if (share >= this.config.imbalanceShareThreshold) {
        hasImbalance = true;
        const details = `Нагрузка смещена: КОИБ-1=${a1}, КОИБ-2=${a2} (доля ${(share * 100).toFixed(1)}%)`;
        if (!this._imbalanceEvent) {
          const ev = {
            timecode: formatTimecode(timestampSec),
            timestampSec,
            anomalyType: "Дисбаланс нагрузки между КОИБ-1 и КОИБ-2",
            objectId: "КОИБ-1+2",
            durationSec: 0,
            details,
            cameraName: "СВЯЗКА КОИБ-1+2",
          };
          this.events.push(ev);
          this._imbalanceEvent = ev;
          this._logCross(timestampSec, useWall, ev);
        } else {
          this._imbalanceEvent.details = details;
        }
      }
    }

    let linkStatusLevel = "ok";
    let linkStatusLabel = `Штатная связка КОИБ-1 + КОИБ-2 (итого ${combined})`;
    if (bothOccluded) {
      linkStatusLevel = "critical";
      linkStatusLabel = "Критично: синхронное перекрытие обеих камер";
    } else if (hasImbalance) {
      linkStatusLevel = "warning";
      linkStatusLabel = `Предупреждение: дисбаланс нагрузки (КОИБ-1=${a1}, КОИБ-2=${a2})`;
    } else if (combined === 0) {
      linkStatusLevel = "neutral";
      linkStatusLabel = `Ожидание потока (КОИБ-1=${a1}, КОИБ-2=${a2})`;
    }
    return {
      linkMode: this.config.linkMode,
      approachesCam1: a1,
      approachesCam2: a2,
      combinedApproaches: combined,
      linkStatusLabel,
      linkStatusLevel,
      bothOccluded,
      crossConfirmedOccupied: occ1 && occ2,
    };
  }

  mergedEvents(monitor1, monitor2) {
    return [...monitor1.events, ...monitor2.events, ...this.events].sort(
      (a, b) => a.timestampSec - b.timestampSec
    );
  }

  mergedActivityLog(monitor1, monitor2) {
    return [...monitor1.activityLog, ...monitor2.activityLog, ...this.activityLog].sort(
      (a, b) => a.timestampSec - b.timestampSec
    );
  }
}

export function formatActivityLogText(entries) {
  if (!entries || entries.length === 0) {
    return "События входа/выхода пока не зафиксированы.";
  }
  return entries.map((e) => e.message).join("\n");
}

export function buildFullEvents(events, reconciliation, lastTimecode) {
  const combined = [...events];
  if (reconciliation.level === "warning" || reconciliation.level === "critical") {
    combined.push({
      timecode: lastTimecode,
      timestampSec: 0,
      anomalyType: "Расхождение сверки явки",
      objectId: "ПРОТОКОЛ КОИБ",
      durationSec: 0,
      details: `${reconciliation.statusLabel}; ожидалось избирателей=${reconciliation.expectedVoters.toFixed(1)}, зафиксировано подходов=${reconciliation.observedApproaches}`,
      cameraName: "ПРОТОКОЛ КОИБ",
    });
  }
  return combined;
}

export function generateCsvReport(summary, events, reconciliation) {
  const lastTc = String(summary.lastTimecode || "00:00:00");
  const fullEvents = buildFullEvents(events, reconciliation, lastTc);
  const esc = (v) => `"${String(v).replaceAll('"', '""')}"`;
  const lines = [
    "# Автоматизированный акт видеоаналитики «Цифровой наблюдатель КОИБ»",
    `# Сформирован (UTC): ${new Date().toISOString().replace("T", " ").slice(0, 19)}`,
    "# Режим приватности: Privacy by Design (только ОЗУ, без сохранения кадров и ПДн)",
    `# Режим камер: ${summary.cameraMode || "1 камера"}`,
    `# Всего подходов к КОИБ: ${summary.approaches || 0}`,
    `# Зафиксировано опусканий в урну: ${summary.totalDrops || 0}`,
    `# Зафиксировано аномалий: ${fullEvents.length}`,
    `# Бюллетеней по протоколу КОИБ: ${summary.protocolBallots || 0}`,
    `# Бюллетеней на 1 избирателя: ${summary.ballotsPerVoter || 1}`,
    `# Ожидалось избирателей: ${reconciliation.expectedVoters.toFixed(1)}`,
    `# Статус сверки явки: ${reconciliation.statusLabel}`,
    "Таймкод,Камера,Тип аномалии,Объект,Длительность (с),Описание",
  ];
  for (const ev of fullEvents) {
    lines.push(
      [
        esc(ev.timecode),
        esc(ev.cameraName),
        esc(ev.anomalyType),
        esc(ev.objectId),
        ev.durationSec,
        esc(ev.details),
      ].join(",")
    );
  }
  return "\uFEFF" + lines.join("\n");
}

export function generateTxtReport(summary, events, reconciliation, activityLog = null) {
  const lastTc = String(summary.lastTimecode || "00:00:00");
  const fullEvents = buildFullEvents(events, reconciliation, lastTc);
  const lines = [
    "====================================================================",
    "        АВТОМАТИЗИРОВАННЫЙ АКТ ВИДЕОАНАЛИТИКИ КОИБ",
    "        Система: Цифровой наблюдатель КОИБ (Privacy by Design)",
    "====================================================================",
    `Дата формирования (UTC): ${new Date().toISOString().replace("T", " ").slice(0, 19)}`,
    `Источник видеопотока:    ${summary.sourceName || "Камера"}`,
    `Режим камер:             ${summary.cameraMode || "1 камера"}`,
    `Длительность анализа:    ${lastTc}`,
    "",
    "[ГАРАНТИЯ ПРИВАТНОСТИ]",
    "- Все видеокадры обрабатывались исключительно в ОЗУ с даунскейлингом.",
    "- Биометрические данные, лица, скриншоты и видеофайлы не сохранялись.",
    "",
    "[ИТОГОВАЯ СТАТИСТИКА]",
    `- Уникальных подходов к зоне КОИБ: ${summary.approaches || 0}`,
    `- Зафиксировано опусканий в урну:  ${summary.totalDrops || 0}`,
    `- Бюллетеней по протоколу КОИБ:    ${summary.protocolBallots || 0}`,
    `- Бюллетеней на 1 избирателя:      ${summary.ballotsPerVoter || 1}`,
    `- Расчётная явка (избирателей):    ${reconciliation.expectedVoters.toFixed(1)}`,
    `- Статус сверки явки:              ${reconciliation.statusLabel}`,
    `- Всего зафиксировано аномалий:    ${fullEvents.length}`,
    "",
    "[ЖУРНАЛ ОБЕЗЛИЧЕННЫХ АНОМАЛИЙ]",
  ];
  if (fullEvents.length === 0) {
    lines.push("Аномалии за период наблюдения не зафиксированы.");
  } else {
    fullEvents.forEach((ev, idx) => {
      lines.push(
        `${idx + 1}. [${ev.timecode}] (${ev.cameraName}) ${ev.anomalyType} | Объект: ${ev.objectId} | Длительность: ${ev.durationSec} с | ${ev.details}`
      );
    });
  }
  if (activityLog !== null) {
    lines.push("", "[ОБЩИЙ ЛОГ АКТИВНОСТИ]", formatActivityLogText(activityLog));
  }
  lines.push("====================================================================");
  return lines.join("\n");
}

export class LanNodeSync {
  constructor(config = {}) {
    this.config = {
      enabled: false,
      hostUrl: "http://192.168.1.50:8765",
      pin: "1234",
      nodeId: "mobile-node-1",
      nodeName: "МОБИЛЬНЫЙ-1",
      processingMode: "edge", // "edge" | "host_ai"
      ...config,
    };
    this._sentEvents = 0;
    this._sentLogs = 0;
  }

  resetCursors() {
    this._sentEvents = 0;
    this._sentLogs = 0;
  }

  baseUrl() {
    return String(this.config.hostUrl || "").trim().replace(/\/+$/, "");
  }

  buildTelemetryPayload(monitor, previewJpegB64 = null) {
    const newEvents = monitor.events.slice(this._sentEvents);
    const newLogs = monitor.activityLog.slice(this._sentLogs);
    const payload = {
      node_id: this.config.nodeId,
      node_name: this.config.nodeName,
      booth_label: monitor.config.boothLabel || this.config.nodeName,
      approaches: monitor.totalApproaches,
      is_occluded: monitor.isCurrentlyOccluded,
      is_calibrated: monitor.calibrator.isCalibrated,
      roi_diff_pct: monitor.lastBaselineResult ? monitor.lastBaselineResult.roiDiffPct : 0,
      events: newEvents.map((ev) => ({
        timecode: ev.timecode,
        timestamp_sec: ev.timestampSec,
        anomaly_type: ev.anomalyType,
        object_id: ev.objectId,
        duration_sec: ev.durationSec,
        details: ev.details,
        camera_name: ev.cameraName,
      })),
      activity_log: newLogs.map((entry) => ({
        timestamp_sec: entry.timestampSec,
        time_label: entry.timeLabel,
        camera_name: entry.cameraName,
        message: entry.message,
        is_anomaly: entry.isAnomaly,
      })),
    };
    if (previewJpegB64) payload.preview_jpeg_b64 = previewJpegB64;
    return {
      payload,
      eventCount: newEvents.length,
      logCount: newLogs.length,
    };
  }

  commitTelemetrySent(eventCount, logCount) {
    this._sentEvents += eventCount;
    this._sentLogs += logCount;
  }

  buildFramePayload(frameJpegB64, timestampSec, health, monitorConfig) {
    return {
      node_id: this.config.nodeId,
      node_name: this.config.nodeName,
      booth_label: monitorConfig.boothLabel || this.config.nodeName,
      timestamp_sec: timestampSec,
      mean_brightness: health.meanBrightness,
      std_dev: health.stdDev,
      roi_x_pct: monitorConfig.roiXPct,
      roi_y_pct: monitorConfig.roiYPct,
      roi_w_pct: monitorConfig.roiWPct,
      roi_h_pct: monitorConfig.roiHPct,
      dwell_threshold_sec: monitorConfig.dwellThresholdSec,
      pixel_width: monitorConfig.pixelWidth,
      silhouette_mode: monitorConfig.silhouetteMode,
      auto_calibrate_on_start: monitorConfig.autoCalibrateOnStart,
      use_wall_clock_for_log: monitorConfig.useWallClockForLog,
      show_diff_overlay: monitorConfig.showDiffOverlay,
      ignore_lighting_changes: monitorConfig.ignoreLightingChanges,
      stabilize_camera_shake: monitorConfig.stabilizeCameraShake,
      camera_vfov_deg: monitorConfig.cameraVfovDeg,
      max_interaction_distance_m: monitorConfig.maxInteractionDistanceM,
      enable_drop_counter: monitorConfig.enableDropCounter,
      max_drops_per_visit: monitorConfig.maxDropsPerVisit,
      frame_jpeg_b64: frameJpegB64,
    };
  }
}
