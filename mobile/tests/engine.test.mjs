import assert from "node:assert/strict";
import test from "node:test";

import {
  BaselineCalibrator,
  DualKoibCoordinator,
  KoibMonitor,
  LanNodeSync,
  anonymizeRgba,
  calculateReconciliation,
  computeFrameHealth,
  extractSilhouetteSignature,
  formatActivityLogText,
  generateCsvReport,
  generateTxtReport,
  signatureSimilarity,
} from "../www/engine.js";

function makeTexturedRgba(w = 320, h = 240, mult = 1.0, offset = 0.0) {
  const buf = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const base = 110 + 18 * Math.sin(x / 24) + 14 * Math.cos(y / 20);
      const v = Math.max(0, Math.min(255, Math.round(base * mult + offset)));
      const i = (y * w + x) * 4;
      buf[i] = v;
      buf[i + 1] = v;
      buf[i + 2] = v;
      buf[i + 3] = 255;
    }
  }
  return buf;
}

test("anonymizeRgba pixelates and supports silhouette B/W mode", () => {
  const raw = makeTexturedRgba(320, 240);
  const pix = anonymizeRgba(raw, 320, 240, 160, false);
  assert.equal(pix.length, raw.length);
  assert.equal(pix[0], pix[4]); // 2x2 NN block

  const bw = anonymizeRgba(raw, 320, 240, 160, true);
  assert.equal(bw[0], bw[1]);
  assert.equal(bw[1], bw[2]);
});

test("BaselineCalibrator ignores global lighting shifts and catches real objects", () => {
  const cal = new BaselineCalibrator({
    calibrationDurationSec: 1.0,
    minCalibrationFrames: 5,
    ignoreLightingChanges: true,
    occupancyThresholdPct: 8.0,
  });
  cal.startCalibration();

  const bg = makeTexturedRgba(320, 240);
  const roi = [20, 20, 60, 60];
  for (let i = 0; i < 6; i++) {
    cal.processFrame(bg, 320, 240, i * 0.25, roi);
  }
  assert.equal(cal.isCalibrated, true);

  const brightBg = makeTexturedRgba(320, 240, 1.4, 55);
  const resBright = cal.processFrame(brightBg, 320, 240, 2.0, roi);
  assert.equal(resBright.isOccupied, false);
  assert.equal(resBright.objectBlobCount, 0);

  // Place physical dark object inside ROI
  const objFrame = new Uint8ClampedArray(brightBg);
  for (let y = 70; y < 180; y++) {
    for (let x = 110; x < 210; x++) {
      const i = (y * 320 + x) * 4;
      objFrame[i] = 30;
      objFrame[i + 1] = 30;
      objFrame[i + 2] = 30;
    }
  }
  const resObj = cal.processFrame(objFrame, 320, 240, 2.5, roi);
  assert.equal(resObj.isOccupied, true);
  assert.ok(resObj.objectBlobCount >= 1);
});

test("KoibMonitor logs enter/exit/anomaly and repeat silhouette excluding head", () => {
  const makePersonRgba = (torsoRgb, headRgb) => {
    const w = 640;
    const h = 480;
    const buf = new Uint8ClampedArray(w * h * 4);
    buf.fill(230);
    for (let y = 100; y < 420; y++) {
      for (let x = 260; x < 380; x++) {
        const i = (y * w + x) * 4;
        const rgb = y < 180 ? headRgb : y < 300 ? torsoRgb : [40, 40, 40];
        buf[i] = rgb[0];
        buf[i + 1] = rgb[1];
        buf[i + 2] = rgb[2];
        buf[i + 3] = 255;
      }
    }
    return anonymizeRgba(buf, w, h, 160, false);
  };

  const blueA = makePersonRgba([20, 70, 200], [20, 20, 20]);
  const blueB = makePersonRgba([20, 70, 200], [240, 230, 220]);
  const sigA = extractSilhouetteSignature(blueA, 640, 480, 260, 100, 380, 420);
  const sigB = extractSilhouetteSignature(blueB, 640, 480, 260, 100, 380, 420);
  assert.ok(sigA && sigB);
  assert.ok(Math.abs(signatureSimilarity(sigA, sigB) - 1.0) < 1e-6);

  const monitor = new KoibMonitor({
    dwellThresholdSec: 5.0,
    boothLabel: "кабинка 3",
    appearanceRepeatThreshold: 3,
    appearanceTtlMin: 1,
  });

  // 3 visits by similar silhouette with different IDs; 1st visit also exceeds dwell threshold
  for (let t = 0; t <= 6; t++) {
    monitor.update(
      t,
      640,
      480,
      [{ trackId: 1, x1: 260, y1: 100, x2: 380, y2: 420, conf: 0.9 }],
      140,
      35,
      null,
      blueA
    );
  }
  monitor.update(8.5, 640, 480, [], 140, 35);
  monitor.update(10.0, 640, 480, [{ trackId: 2, x1: 260, y1: 100, x2: 380, y2: 420, conf: 0.9 }], 140, 35, null, blueA);
  monitor.update(12.5, 640, 480, [], 140, 35);
  monitor.update(15.0, 640, 480, [{ trackId: 3, x1: 260, y1: 100, x2: 380, y2: 420, conf: 0.9 }], 140, 35, null, blueA);
  monitor.update(17.5, 640, 480, [], 140, 35);

  const logTxt = formatActivityLogText(monitor.activityLog);
  assert.ok(logTxt.includes("кабинка 3 человек зашёл"));
  assert.ok(logTxt.includes("кабинка 3 человек вышел"));
  assert.ok(logTxt.includes("АНОМАЛИЯ"));
  assert.ok(monitor.events.some((e) => e.anomalyType === "Повторный схожий силуэт у КОИБ"));

  const rec = calculateReconciliation(3, 3, 1);
  assert.equal(rec.level, "ok");

  const coord = new DualKoibCoordinator();
  const m2 = new KoibMonitor({ cameraName: "КОИБ-2" });
  const sum = coord.evaluate(18, monitor, m2, new Map(), new Map());
  assert.equal(sum.combinedApproaches, 3);

  const csv = generateCsvReport({ approaches: 3, protocolBallots: 3, ballotsPerVoter: 1 }, monitor.events, rec);
  const txt = generateTxtReport({ approaches: 3, protocolBallots: 3, ballotsPerVoter: 1 }, monitor.events, rec, monitor.activityLog);
  assert.ok(csv.includes("Цифровой наблюдатель КОИБ"));
  assert.ok(txt.includes("[ОБЩИЙ ЛОГ АКТИВНОСТИ]"));
  assert.equal(computeFrameHealth(blueA, 640, 480).meanBrightness > 0, true);
});

test("LanNodeSync incrementally packages events/logs without duplicates", () => {
  const mon = new KoibMonitor({ cameraName: "ТЕЛЕФОН-1", boothLabel: "кабинка 7" });
  mon.update(
    0,
    640,
    480,
    [{ trackId: 1, x1: 260, y1: 160, x2: 380, y2: 320, conf: 0.9 }],
    120,
    35
  );
  const sync = new LanNodeSync({
    enabled: true,
    hostUrl: "http://192.168.1.50:8765/",
    pin: "1234",
    nodeId: "phone-1",
    nodeName: "ТЕЛЕФОН-1",
  });
  assert.equal(sync.baseUrl(), "http://192.168.1.50:8765");

  const first = sync.buildTelemetryPayload(mon, "abc123");
  assert.equal(first.logCount, 1);
  assert.equal(first.payload.approaches, 1);
  assert.equal(first.payload.preview_jpeg_b64, "abc123");
  sync.commitTelemetrySent(first.eventCount, first.logCount);

  // Second call without new events sends 0 duplicate logs
  const second = sync.buildTelemetryPayload(mon);
  assert.equal(second.logCount, 0);
  assert.equal(second.payload.activity_log.length, 0);

  const framePayload = sync.buildFramePayload("frameb64", 1.5, { meanBrightness: 120, stdDev: 30 }, mon.config);
  assert.equal(framePayload.frame_jpeg_b64, "frameb64");
  assert.equal(framePayload.booth_label, "кабинка 7");
  assert.equal(framePayload.stabilize_camera_shake, true);
});

test("Full-frame default, camera shake tolerance, distance estimate and multi-drop counter", () => {
  const mon = new KoibMonitor({
    maxDropsPerVisit: 1,
    dropMotionThreshold: 12,
    appearanceRepeatThreshold: 2,
    flickerGraceSec: 1.0,
  });
  assert.equal(mon.config.roiXPct, 0);
  assert.equal(mon.config.roiWPct, 100);
  assert.equal(mon.config.roiHPct, 100);

  // Camera shake tolerance on textured empty scene shifted by (4, 2) px
  const w = 320;
  const h = 240;
  const base = makeTexturedRgba(w, h, 1.0, 0.0);
  const shifted = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) {
    const sy = Math.max(0, Math.min(h - 1, y - 2));
    for (let x = 0; x < w; x++) {
      const sx = Math.max(0, Math.min(w - 1, x - 4));
      const si = (sy * w + sx) * 4;
      const di = (y * w + x) * 4;
      shifted[di] = base[si];
      shifted[di + 1] = base[si + 1];
      shifted[di + 2] = base[si + 2];
      shifted[di + 3] = 255;
    }
  }
  mon.startCalibration();
  for (const t of [0.0, 1.1, 2.2, 3.3]) {
    mon.evaluateBaseline(base, w, h, t);
  }
  const resShake = mon.evaluateBaseline(shifted, w, h, 4.0);
  assert.equal(resShake.isCalibrated, true);
  assert.equal(resShake.isOccupied, false);

  // Distance + drops + 2nd visit repeat alert
  const near = { trackId: 1, x1: 180, y1: 40, x2: 440, y2: 472, conf: 0.9 };
  const far = { trackId: 2, x1: 290, y1: 200, x2: 330, y2: 260, conf: 0.9 };
  assert.ok(mon.estimateDistanceM(near, 640, 480) < mon.estimateDistanceM(far, 640, 480));

  const frameA = new Uint8ClampedArray(640 * 480 * 4);
  frameA.fill(210);
  for (let y = 160; y < 460; y++) {
    for (let x = 240; x < 380; x++) {
      const i = (y * 640 + x) * 4;
      const rgb = y < 300 ? [40, 80, 210] : [45, 45, 55];
      frameA[i] = rgb[0];
      frameA[i + 1] = rgb[1];
      frameA[i + 2] = rgb[2];
      frameA[i + 3] = 255;
    }
  }
  const pulse = new Uint8ClampedArray(frameA);
  for (let y = 310; y < 430; y++) {
    for (let x = 250; x < 380; x++) {
      const i = (y * 640 + x) * 4;
      pulse[i] = 250;
      pulse[i + 1] = 250;
      pulse[i + 2] = 250;
    }
  }
  const det1 = [{ trackId: 11, x1: 230, y1: 100, x2: 390, y2: 465, conf: 0.9 }];
  mon.update(0.0, 640, 480, det1, 140, 35, null, frameA);
  mon.update(1.0, 640, 480, det1, 140, 35, null, pulse);
  mon.update(2.0, 640, 480, det1, 140, 35, null, frameA);
  mon.update(2.3, 640, 480, det1, 140, 35, null, frameA);
  mon.update(3.2, 640, 480, det1, 140, 35, null, pulse);

  assert.ok(mon.totalDrops >= 2);
  assert.ok(mon.events.some((e) => e.anomalyType.includes("Множественное опускание")));

  // Same clothing returns -> repeat on 2nd visit
  mon.update(6.0, 640, 480, [], 140, 10, null, frameA);
  const det2 = [{ trackId: 22, x1: 235, y1: 105, x2: 395, y2: 468, conf: 0.9 }];
  mon.update(8.0, 640, 480, det2, 140, 35, null, frameA);
  assert.ok(mon.events.some((e) => e.anomalyType.includes("Повторный схожий силуэт")));
});

