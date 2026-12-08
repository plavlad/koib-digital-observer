import { slotRect } from "./camera_observations.js";
import {
  DualKoibCoordinator,
  KoibMonitor,
  LanNodeSync,
  YoloOnnxDetector,
  anonymizeRgba,
  buildFullEvents,
  calculateReconciliation,
  computeFrameHealth,
  formatActivityLogText,
  formatTimecode,
  generateCsvReport,
  generateTxtReport,
} from "./engine.js";

const $ = (id) => document.getElementById(id);

const canvas = $("previewCanvas");
const ctx = canvas.getContext("2d", { willReadFrequently: true });
const video = $("hiddenVideo");

const offscreen = document.createElement("canvas");
const offCtx = offscreen.getContext("2d", { willReadFrequently: true });

let monitor1 = new KoibMonitor({ cameraName: "КОИБ-1" });
let monitor2 = new KoibMonitor({ cameraName: "КОИБ-2" });
let coordinator = new DualKoibCoordinator();
const yoloDetector = new YoloOnnxDetector();
const lanSync = new LanNodeSync();
const previewSendCanvas = document.createElement("canvas");
const previewSendCtx = previewSendCanvas.getContext("2d");

let running = false;
let mediaStream = null;
let fileUrl = null;
let rafId = null;
let startMs = 0;
let lastProcessMs = 0;
let lastLanSendMs = 0;
let lanInFlight = false;
let inferenceFailed = false;

function readSettings() {
  const camMode = $("camMode").value;
  const isDual = camMode !== "single";
  const linkMode = camMode === "dual_angle" ? "dual_angle" : "two_koibs";
  const sourceMode = $("sourceMode").value;

  const fullFrame = $("fullFrameMode").checked;
  const common = {
    dwellThresholdSec: Number($("dwellThreshold").value),
    occlusionDurationSec: Number($("occDuration").value),
    brightnessThreshold: Number($("brightThresh").value),
    stdThreshold: Number($("stdThresh").value),
    pixelWidth: Number($("pixelWidth").value),
    silhouetteMode: $("silhouetteMode").checked,
    autoCalibrateOnStart: $("autoCalibrate").checked,
    calibrationDurationSec: Number($("calibDuration").value),
    baselineDiffPixelThreshold: Number($("baselinePxThresh").value),
    baselineOccupancyPct: Number($("baselineOccPct").value),
    showDiffOverlay: $("showDiffOverlay").checked,
    ignoreLightingChanges: $("ignoreLighting").checked,
    stabilizeCameraShake: $("stabilizeShake").checked,
    useWallClockForLog: sourceMode !== "file",
    enableAppearanceCheck: $("enableAppearance").checked,
    appearanceRepeatThreshold: Number($("repeatThreshold").value),
    appearanceTtlMin: Number($("appearanceTtl").value),
    appearanceSimilarityThreshold: Number($("appearanceSim").value),
    cameraVfovDeg: Number($("cameraVfov").value),
    maxInteractionDistanceM: Number($("maxInteractionDist").value),
    enableDropCounter: $("enableDropCounter").checked,
    nearAtTop: $("nearAtTop").checked, slotReverse: $("slotReverse").checked,
    ...Object.fromEntries(["X","Y","W","H"].map(k => [`slot${k}Pct`, $(`slot${k}Pct`).valueAsNumber])),
  };

  Object.assign(monitor1.config, common, {
    cameraName: "КОИБ-1",
    boothLabel: $("booth1Label").value.trim() || "кабинка 1",
    roiXPct: fullFrame ? 0.0 : Number($("roi1X").value),
    roiYPct: fullFrame ? 0.0 : Number($("roi1Y").value),
    roiWPct: fullFrame ? 100.0 : Number($("roi1W").value),
    roiHPct: fullFrame ? 100.0 : Number($("roi1H").value),
  });
  Object.assign(monitor2.config, common, {
    cameraName: "КОИБ-2",
    boothLabel: $("booth2Label").value.trim() || "кабинка 2",
    roiXPct: Number($("roi2X").value),
    roiYPct: Number($("roi2Y").value),
    roiWPct: Number($("roi2W").value),
    roiHPct: Number($("roi2H").value),
  });
  monitor1.syncConfig();
  monitor2.syncConfig();
  coordinator.config.linkMode = linkMode;

  lanSync.config.enabled = $("lanEnabled").checked;
  lanSync.config.nodeName = $("lanNodeName").value.trim() || "ТЕЛЕФОН-1";
  lanSync.config.nodeId = lanSync.config.nodeName;
  lanSync.config.hostUrl = $("lanHostUrl").value.trim();
  lanSync.config.pin = $("lanPin").value.trim();
  lanSync.config.processingMode = $("lanProcMode").value;
  if (lanSync.config.enabled) {
    monitor1.config.cameraName = lanSync.config.nodeName;
  }

  return {
    isDual,
    linkMode,
    sourceMode,
    useYolo: $("useYolo").checked,
    yoloConf: Number($("yoloConf").value),
    protocolBallots: Number($("protocolBallots").value || 0),
    ballotsPerVoter: Math.max(1, Number($("ballotsPerVoter").value || 1)),
  };
}

function bindSliderLabels() {
  const pairs = [
    ["pixelWidth", "pixelWidthVal"],
    ["roi1X", "roi1XVal"],
    ["roi1Y", "roi1YVal"],
    ["roi1W", "roi1WVal"],
    ["roi1H", "roi1HVal"],
    ["roi2X", "roi2XVal"],
    ["roi2Y", "roi2YVal"],
    ["roi2W", "roi2WVal"],
    ["roi2H", "roi2HVal"],
    ["calibDuration", "calibDurationVal"],
    ["baselineOccPct", "baselineOccPctVal"],
    ["baselinePxThresh", "baselinePxThreshVal"],
    ["yoloConf", "yoloConfVal"],
    ["dwellThreshold", "dwellThresholdVal"],
    ["occDuration", "occDurationVal"],
    ["brightThresh", "brightThreshVal"],
    ["stdThresh", "stdThreshVal"],
    ["repeatThreshold", "repeatThresholdVal"],
    ["appearanceTtl", "appearanceTtlVal"],
    ["appearanceSim", "appearanceSimVal"],
    ["cameraVfov", "cameraVfovVal"],
    ["maxInteractionDist", "maxInteractionDistVal"],
  ];
  for (const [inputId, spanId] of pairs) {
    const el = $(inputId);
    const out = $(spanId);
    el.addEventListener("input", () => {
      out.textContent = el.value;
      readSettings();
      refreshAnalytics();
    });
  }
  $("fullFrameMode").addEventListener("change", () => {
    $("roi1SlidersWrap").classList.toggle("hidden", $("fullFrameMode").checked);
    readSettings();
    refreshAnalytics();
  });
  $("sourceMode").addEventListener("change", () => {
    $("filePickerWrap").classList.toggle("hidden", $("sourceMode").value !== "file");
  });
  $("camMode").addEventListener("change", () => {
    const isDual = $("camMode").value !== "single";
    $("booth2Wrap").classList.toggle("hidden", !isDual);
    $("roi2Wrap").classList.toggle("hidden", !isDual);
    if (isDual) {
      $("fullFrameMode").checked = false;
      $("roi1SlidersWrap").classList.remove("hidden");
      if (Number($("roi1W").value) === 100) {
        $("roi1X").value = "5";
        $("roi1W").value = "42";
        $("roi1XVal").textContent = "5";
        $("roi1WVal").textContent = "42";
      }
    }
    readSettings();
    refreshAnalytics();
  });
  ["protocolBallots", "ballotsPerVoter", "booth1Label", "booth2Label", "ignoreLighting", "stabilizeShake", "enableDropCounter", "useYolo", "nearAtTop", "slotReverse", "slotXPct", "slotYPct", "slotWPct", "slotHPct", "silhouetteMode", "showDiffOverlay", "enableAppearance", "lanEnabled", "lanNodeName", "lanHostUrl", "lanPin", "lanProcMode"].forEach((id) => {
    $(id).addEventListener("change", () => {
      readSettings();
      refreshAnalytics();
    });
  });
}

function setBanner(el, text, level) {
  el.textContent = text;
  el.className = `alert alert-${level === "critical" ? "error" : level === "warning" ? "warning" : level === "ok" ? "ok" : "info"}`;
}

function getSummaryAndState() {
  const s = readSettings();
  let dualSum = null;
  let observed = monitor1.totalApproaches;
  let events = monitor1.events;
  let logEntries = monitor1.activityLog;
  let lastTc = formatTimecode(monitor1.lastTimestampSec);

  if (s.isDual) {
    dualSum = coordinator.evaluate(
      Math.max(monitor1.lastTimestampSec, monitor2.lastTimestampSec),
      monitor1,
      monitor2,
      new Map(),
      new Map()
    );
    observed = dualSum.combinedApproaches;
    events = coordinator.mergedEvents(monitor1, monitor2);
    logEntries = coordinator.mergedActivityLog(monitor1, monitor2);
    lastTc = formatTimecode(
      Math.max(monitor1.lastTimestampSec, monitor2.lastTimestampSec)
    );
  }

  const reconciliation = calculateReconciliation(
    observed,
    s.protocolBallots,
    s.ballotsPerVoter
  );
  if (!s.useYolo || !yoloDetector.ready || inferenceFailed || (lanSync.config.enabled && lanSync.config.processingMode === "host_ai")) {
    reconciliation.level = "neutral";
    reconciliation.statusLabel = "Нет локальных данных детектора людей для сверки";
  }
  const fullEvents = buildFullEvents(events, reconciliation, lastTc);
  const summary = {
    sourceName:
      s.sourceMode === "file"
        ? "Локальный видеофайл"
        : s.sourceMode === "user"
        ? "Фронтальная камера"
        : "Тыльная камера",
    cameraMode: s.isDual ? "2 зоны (связка КОИБ-1 + КОИБ-2)" : "1 зона (КОИБ-1)",
    approaches: observed,
    totalDrops: s.isDual && coordinator.config.linkMode === "dual_angle" ? monitor1.totalDrops : monitor1.totalDrops + (s.isDual ? monitor2.totalDrops : 0),
    protocolBallots: s.protocolBallots,
    ballotsPerVoter: s.ballotsPerVoter,
    lastTimecode: lastTc,
  };
  return { s, dualSum, reconciliation, fullEvents, logEntries, summary };
}

function refreshAnalytics() {
  const { s, dualSum, reconciliation, fullEvents, logEntries, summary } = getSummaryAndState();
  const hostAi=lanSync.config.enabled && lanSync.config.processingMode === "host_ai";
  const ready=s.useYolo && yoloDetector.ready && !inferenceFailed;
  const dep=monitor1.crossings.departures+(s.isDual && coordinator.config.linkMode !== "dual_angle" ? monitor2.crossings.departures:0);
  $("kpiApproaches").textContent = hostAi || !ready ? "—" : `${summary.approaches} / ${dep}`;
  const slotStatus={off:"не настроена",tooSmall:"недостаточно пикселей: увеличьте зону или приблизьте камеру",calibrating:"калибровка: оставьте щель пустой",uncertain:"помеха, событие не подтверждено",candidate:"виден кандидат",ready:"наблюдение включено"};
  const slots=s.isDual && coordinator.config.linkMode !== "dual_angle" ? [monitor1,monitor2] : [monitor1];
  $("kpiDrops").textContent = !hostAi && slots.every(m=>m.config.enableDropCounter && ["ready","candidate","uncertain"].includes(m.slot.status)) ? String(summary.totalDrops) : "—";
  const observation=hostAi ? "Обработка на хосте. Смотрите показатели на компьютере." :
    `${!running ? "Камера остановлена." : !ready ? "Детектор людей недоступен или выключен. Изменения фона не считаются людьми." : monitor1.viewUncertain ? "Обзор ненадёжен; движение не подтверждается." : "Детектор людей включён."} Щель: ${slots.map(m=>slotStatus[m.slot.status]).join(" / ")}.`;
  $("observationBanner").textContent=observation;
  $("kpiDistance").textContent =
    monitor1.lastNearestDistanceM !== null
      ? `~${monitor1.lastNearestDistanceM.toFixed(1)} м`
      : "—";
  $("kpiAnomalies").textContent = String(fullEvents.length);
  $("kpiExpected").textContent = reconciliation.expectedVoters.toFixed(1);

  const b1 = monitor1.lastBaselineResult;
  if (b1 && b1.isCalibrating) {
    $("kpiDiff").textContent = `${Math.round(b1.calibrationProgress * 100)}%`;
  } else if (b1 && b1.isCalibrated) {
    $("kpiDiff").textContent = `${b1.roiDiffPct.toFixed(1)}%`;
  } else {
    $("kpiDiff").textContent = "—";
  }

  if (s.isDual && dualSum) {
    $("linkBanner").classList.remove("hidden");
    setBanner($("linkBanner"), `Связка камер: ${dualSum.linkStatusLabel}`, dualSum.linkStatusLevel);
  } else {
    $("linkBanner").classList.add("hidden");
  }

  setBanner(
    $("reconcileBanner"),
    `Сверка явки: ${reconciliation.statusLabel} (подходов: ${reconciliation.observedApproaches}, ожидалось: ${reconciliation.expectedVoters.toFixed(1)})`,
    reconciliation.level
  );

  const listEl = $("anomalyList");
  if (fullEvents.length === 0) {
    listEl.innerHTML = '<p class="subtitle">Аномалии пока не зафиксированы.</p>';
  } else {
    listEl.innerHTML = "";
    for (const ev of fullEvents) {
      const div = document.createElement("div");
      div.className = "anomaly-item";
      div.textContent = `[${ev.timecode}] (${ev.cameraName}) ${ev.anomalyType} · ${ev.objectId} · ${ev.durationSec} с — ${ev.details}`;
      listEl.appendChild(div);
    }
  }

  $("activityLogView").textContent = formatActivityLogText(logEntries.slice(-80));
}

function drawOverlay(anonRgba, w, h, monitor, detections, dwells, tsSec, isSecondary = false) {
  if (!isSecondary) {
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    const imgData = new ImageData(anonRgba, w, h);
    ctx.putImageData(imgData, 0, 0);
  }

  const baseRes = monitor.lastBaselineResult;
  if (monitor.config.showDiffOverlay && baseRes && baseRes.diffMaskRoi) {
    const mw = monitor.calibrator.config.workWidth;
    const mh = monitor.calibrator.config.workHeight;
    const maskCanvas = document.createElement("canvas");
    maskCanvas.width = mw;
    maskCanvas.height = mh;
    const mCtx = maskCanvas.getContext("2d");
    const mImg = mCtx.createImageData(mw, mh);
    for (let i = 0; i < mw * mh; i++) {
      if (baseRes.diffMaskRoi[i] > 0) {
        mImg.data[i * 4] = 255;
        mImg.data[i * 4 + 1] = 0;
        mImg.data[i * 4 + 2] = 220;
        mImg.data[i * 4 + 3] = 110;
      }
    }
    mCtx.putImageData(mImg, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(maskCanvas, 0, 0, w, h);
  }

  const [rx1, ry1, rx2, ry2] = monitor.getRoiRect(w, h);
  ctx.save(); ctx.lineWidth=1; ctx.strokeStyle="#38bdf8"; ctx.setLineDash([6,4]);
  for(const frac of [.42,.58]){const y=ry1+(ry2-ry1)*frac;ctx.beginPath();ctx.moveTo(rx1,y);ctx.lineTo(rx2,y);ctx.stroke();}
  const pane=slotRect([rx1,ry1,rx2,ry2],monitor.config);
  if(pane){ctx.setLineDash([]);ctx.strokeStyle="#f472b6";ctx.strokeRect(...pane);ctx.fillStyle="#f472b6";ctx.fillText("ЩЕЛЬ",pane[0],Math.max(14,pane[1]-3));}
  ctx.restore();
  let alert = monitor.isCurrentlyOccluded;
  for (const d of dwells.values()) {
    if (d >= monitor.config.dwellThresholdSec) alert = true;
  }
  const color = alert
    ? "#ef4444"
    : baseRes && baseRes.isOccupied
    ? "#f59e0b"
    : "#22c55e";

  const fullFrame =
    monitor.config.roiXPct <= 0.1 &&
    monitor.config.roiYPct <= 0.1 &&
    monitor.config.roiWPct >= 99.9 &&
    monitor.config.roiHPct >= 99.9;
  if (!fullFrame) {
    ctx.fillStyle = alert
      ? "rgba(239, 68, 68, 0.2)"
      : baseRes && baseRes.isOccupied
      ? "rgba(245, 158, 11, 0.2)"
      : "rgba(34, 197, 94, 0.2)";
    ctx.fillRect(rx1, ry1, rx2 - rx1, ry2 - ry1);
    ctx.strokeStyle = color;
    ctx.lineWidth = 3;
    ctx.strokeRect(rx1, ry1, rx2 - rx1, ry2 - ry1);
  } else {
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.strokeRect(2, 30, w - 4, h - 32);
  }

  ctx.font = "bold 14px sans-serif";
  ctx.fillStyle = color;
  const diffTxt =
    baseRes && baseRes.isCalibrated ? ` | ${baseRes.roiDiffPct.toFixed(1)}%` : "";
  const shakeTxt =
    baseRes && baseRes.shakeShiftPx && baseRes.shakeShiftPx >= 0.7
      ? ` · ↕${baseRes.shakeShiftPx.toFixed(1)}px`
      : "";
  ctx.fillText(
    `${fullFrame ? "ВЕСЬ КАДР" : monitor.config.cameraName}${diffTxt}${shakeTxt}`,
    fullFrame ? 10 : rx1 + 6,
    fullFrame ? 48 : Math.max(46, ry1 + 20)
  );

  if (!isSecondary) {
    for (const det of detections) {
      const inRoi = dwells.has(det.trackId);
      const dwell = dwells.get(det.trackId) || 0;
      const meta = monitor.lastDetMeta.get(det.trackId);
      const boxCol =
        dwell >= monitor.config.dwellThresholdSec || (meta && meta.repeatAlert)
          ? "#ef4444"
          : inRoi
          ? "#f59e0b"
          : "#94a3b8";
      ctx.strokeStyle = boxCol;
      ctx.lineWidth = 2;
      ctx.strokeRect(det.x1, det.y1, det.x2 - det.x1, det.y2 - det.y1);
      ctx.fillStyle = boxCol;
      const distTxt = meta && meta.distanceM ? ` ~${meta.distanceM.toFixed(1)}м` : "";
      const repTxt = meta && meta.repeatAlert ? ` [ПОВТОР x${meta.repeatCount}]` : "";
      const lbl = inRoi
        ? `ID:${det.trackId}${distTxt} ${dwell.toFixed(1)}s${repTxt}`
        : `ID:${det.trackId} >${monitor.config.maxInteractionDistanceM.toFixed(1)}м`;
      ctx.fillText(lbl, det.x1 + 4, Math.max(18, det.y1 - 6));
    }

    ctx.fillStyle = "rgba(15, 23, 42, 0.85)";
    ctx.fillRect(0, 0, w, 28);
    ctx.fillStyle = "#f8fafc";
    ctx.font = "13px monospace";
    const priv = monitor.config.silhouetteMode
      ? "SILHOUETTE B/W RAM"
      : `${monitor.config.pixelWidth}px RAM`;
    ctx.fillText(`TC ${formatTimecode(tsSec)} | ${priv}`, 10, 19);

    if (baseRes && baseRes.isCalibrating) {
      ctx.fillStyle = "rgba(2, 132, 199, 0.9)";
      ctx.fillRect(0, 28, w, 28);
      ctx.fillStyle = "#ffffff";
      ctx.fillText(
        `КАЛИБРОВКА НУЛЯ: ${Math.round(baseRes.calibrationProgress * 100)}% (ПУСТАЯ ЗОНА)`,
        10,
        47
      );
    } else if (monitor.isCurrentlyOccluded) {
      ctx.fillStyle = "rgba(220, 38, 38, 0.92)";
      ctx.fillRect(0, 28, w, 28);
      ctx.fillStyle = "#ffffff";
      ctx.fillText("ОБЗОР НЕНАДЁЖЕН: ПРОВЕРЬТЕ КАМЕРУ", 10, 47);
    }
  }
}

async function processLoop(nowMs) {
  if (!running) return;
  if (nowMs - lastProcessMs < 110 || video.readyState < 2) {
    rafId = requestAnimationFrame(processLoop);
    return;
  }
  lastProcessMs = nowMs;

  const s = readSettings();
  const scale = Math.min(1,640 / video.videoWidth,480 / video.videoHeight);
  const w = Math.max(1,Math.round(video.videoWidth*scale)), h=Math.max(1,Math.round(video.videoHeight*scale));
  if (offscreen.width !== w || offscreen.height !== h) {
    offscreen.width = w;
    offscreen.height = h;
  }

  offCtx.drawImage(video, 0, 0, w, h);
  const imgData = offCtx.getImageData(0, 0, w, h);
  const rawRgba = imgData.data;

  const tsSec =
    s.sourceMode === "file" ? video.currentTime : Math.max(0, (performance.now() - startMs) / 1000);

  const health = computeFrameHealth(rawRgba, w, h);
  const anonRgba = anonymizeRgba(
    rawRgba,
    w,
    h,
    monitor1.config.pixelWidth,
    monitor1.config.silhouetteMode
  );
  const useHostAi = lanSync.config.enabled && lanSync.config.processingMode === "host_ai";
  const base1 = useHostAi ? null : monitor1.evaluateBaseline(rawRgba, w, h, tsSec);
  const base2 = !useHostAi && s.isDual ? monitor2.evaluateBaseline(rawRgba, w, h, tsSec) : null;
  rawRgba.fill(0); // Immediately wipe raw frame bytes in RAM

  if (useHostAi) {
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    ctx.putImageData(new ImageData(anonRgba, w, h), 0, 0);
    if (!lanInFlight && nowMs - lastLanSendMs >= 500) {
      lastLanSendMs = nowMs;
      void pushToHost("host_ai", anonRgba, w, h, tsSec, health);
    }
  } else {
    let detections = [];
    if (s.useYolo && yoloDetector.ready && !base1.isCalibrating) {
      try {
        detections = await yoloDetector.detectAndTrack(
          window.ort,
          anonRgba,
          w,
          h,
          s.yoloConf
        );
        inferenceFailed = false;
      } catch {
        inferenceFailed = true; detections = [];
      }
    }

    const dwells1 = monitor1.update(
      tsSec,
      w,
      h,
      detections,
      health.meanBrightness,
      health.stdDev,
      base1,
      anonRgba
    );
    drawOverlay(anonRgba, w, h, monitor1, detections, dwells1, tsSec, false);

    if (s.isDual) {
      const dwells2 = monitor2.update(
        tsSec,
        w,
        h,
        detections,
        health.meanBrightness,
        health.stdDev,
        base2,
        anonRgba
      );
      drawOverlay(anonRgba, w, h, monitor2, detections, dwells2, tsSec, true);
      coordinator.evaluate(tsSec, monitor1, monitor2, dwells1, dwells2);
    }

    if (lanSync.config.enabled && !lanInFlight && nowMs - lastLanSendMs >= 900) {
      lastLanSendMs = nowMs;
      void pushToHost("edge", anonRgba, w, h, tsSec, health);
    }
  }

  refreshAnalytics();

  if (s.sourceMode === "file" && video.ended) {
    stopMonitoring();
    return;
  }

  rafId = requestAnimationFrame(processLoop);
}

async function startMonitoring() {
  $("errorBanner").classList.add("hidden");
  const s = readSettings();

  if (s.useYolo && !yoloDetector.ready && window.ort) {
    try {
      await yoloDetector.init(window.ort, "./models/yolov8n.onnx", "./vendor/");
    } catch (err) {
      console.warn("YOLO ONNX unavailable, using baseline object detector:", err);
    }
  }
  yoloDetector.resetTracker(); inferenceFailed = false;
  monitor1.resetObservationContinuity(); monitor2.resetObservationContinuity();

  if (s.sourceMode === "file") {
    const file = $("videoFileInput").files?.[0];
    if (!file) {
      setBanner($("errorBanner"), "Сначала выберите видеофайл в разделе «Настройки».", "critical");
      $("errorBanner").classList.remove("hidden");
      return;
    }
    if (fileUrl) URL.revokeObjectURL(fileUrl);
    fileUrl = URL.createObjectURL(file);
    video.srcObject = null;
    video.src = fileUrl;
    await video.play();
  } else {
    try {
      mediaStream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: s.sourceMode === "user" ? "user" : "environment" },
        audio: false,
      });
      video.srcObject = mediaStream;
      await video.play();
    } catch (err) {
      setBanner(
        $("errorBanner"),
        `Не удалось открыть камеру: ${err.message || err}. Проверьте разрешение камеры в настройках устройства.`,
        "critical"
      );
      $("errorBanner").classList.remove("hidden");
      return;
    }
  }

  if (monitor1.config.autoCalibrateOnStart && !monitor1.calibrator.isCalibrated) {
    monitor1.startCalibration();
  }
  if (s.isDual && monitor2.config.autoCalibrateOnStart && !monitor2.calibrator.isCalibrated) {
    monitor2.startCalibration();
  }

  startMs = performance.now();
  running = true;
  $("statusBadge").textContent = "Активно";
  $("statusBadge").className = "badge badge-live";
  $("videoPlaceholder").classList.add("hidden");
  rafId = requestAnimationFrame(processLoop);
}

function stopMonitoring() {
  running = false;
  if (rafId !== null) {
    cancelAnimationFrame(rafId);
    rafId = null;
  }
  if (mediaStream) {
    mediaStream.getTracks().forEach((t) => t.stop());
    mediaStream = null;
  }
  video.pause();
  $("statusBadge").textContent = "Остановлено";
  $("statusBadge").className = "badge badge-idle";
}

function encodeSmallJpegBase64(rgba, srcW, srcH, targetW = 160) {
  const tw = Math.max(64, Math.min(srcW, targetW));
  const th = Math.max(48, Math.round((tw * srcH) / Math.max(1, srcW)));
  previewSendCanvas.width = tw;
  previewSendCanvas.height = th;
  const tmp = document.createElement("canvas");
  tmp.width = srcW;
  tmp.height = srcH;
  tmp.getContext("2d").putImageData(new ImageData(rgba, srcW, srcH), 0, 0);
  previewSendCtx.drawImage(tmp, 0, 0, tw, th);
  const dataUrl = previewSendCanvas.toDataURL("image/jpeg", 0.72);
  return dataUrl.split(",")[1] || null;
}

async function pushToHost(mode, anonRgba, w, h, tsSec, health) {
  const baseUrl = lanSync.baseUrl();
  if (!baseUrl) return;
  lanInFlight = true;
  try {
    const b64 = encodeSmallJpegBase64(
      anonRgba,
      w,
      h,
      mode === "host_ai" ? monitor1.config.pixelWidth : 200
    );
    if (mode === "host_ai") {
      const payload = lanSync.buildFramePayload(b64, tsSec, health, monitor1.config);
      const res = await fetch(`${baseUrl}/api/node/frame`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-KOIB-PIN": lanSync.config.pin,
        },
        body: JSON.stringify(payload),
      });
      if (res.ok) {
        const data = await res.json();
        $("lanStatusMsg").textContent = `Host AI: подходов ${data.approaches ?? 0}`;
      }
    } else {
      const { payload, eventCount, logCount } = lanSync.buildTelemetryPayload(monitor1, b64);
      const res = await fetch(`${baseUrl}/api/node/telemetry`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-KOIB-PIN": lanSync.config.pin,
        },
        body: JSON.stringify(payload),
      });
      if (res.ok) {
        lanSync.commitTelemetrySent(eventCount, logCount);
        const data = await res.json();
        const cmds = data.commands || [];
        if (cmds.includes("calibrate_zero")) {
          monitor1.startCalibration();
          if (readSettings().isDual) monitor2.startCalibration();
        }
        if (cmds.includes("reset")) {
          resetSession();
        }
        $("lanStatusMsg").textContent = "Синхронизация с Хостом активна";
      }
    }
  } catch (err) {
    $("lanStatusMsg").textContent = `Ошибка связи с Хостом: ${err.message || err}`;
  } finally {
    lanInFlight = false;
  }
}

function resetSession() {
  stopMonitoring();
  monitor1 = new KoibMonitor({ cameraName: "КОИБ-1" });
  monitor2 = new KoibMonitor({ cameraName: "КОИБ-2" });
  coordinator = new DualKoibCoordinator();
  yoloDetector.resetTracker();
  lanSync.resetCursors();
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  $("videoPlaceholder").classList.remove("hidden");
  $("statusBadge").textContent = "Ожидание";
  readSettings();
  refreshAnalytics();
}

async function downloadOrShare(filename, content, mimeType) {
  const blob = new Blob([content], { type: mimeType });
  const file = new File([blob], filename, { type: mimeType });
  if (navigator.canShare && navigator.canShare({ files: [file] })) {
    try {
      await navigator.share({ files: [file], title: filename });
      return;
    } catch {
      // Fall back to anchor download
    }
  }
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

document.querySelectorAll(".nav-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const target = btn.dataset.tab;
    document.querySelectorAll(".nav-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    $(`tab-${target}`).classList.add("active");
  });
});

$("themeToggleBtn").addEventListener("click", () => {
  document.body.classList.toggle("dark");
});

$("startBtn").addEventListener("click", startMonitoring);
$("stopBtn").addEventListener("click", stopMonitoring);
$("calibrateBtn").addEventListener("click", () => {
  monitor1.startCalibration();
  monitor2.startCalibration();
  refreshAnalytics();
});
$("resetBtn").addEventListener("click", resetSession);

$("lanPingBtn").addEventListener("click", async () => {
  readSettings();
  const baseUrl = lanSync.baseUrl();
  $("lanStatusMsg").textContent = "Проверка связи...";
  try {
    const res = await fetch(`${baseUrl}/api/ping`, {
      headers: { "X-KOIB-PIN": lanSync.config.pin },
    });
    const data = await res.json();
    if (res.ok && data.ok) {
      $("lanStatusMsg").textContent = `Подключено к ${data.host_name} (узлов: ${data.nodes_count})`;
    } else {
      $("lanStatusMsg").textContent = `Ошибка: ${data.error || res.status}`;
    }
  } catch (err) {
    $("lanStatusMsg").textContent = `Нет ответа: ${err.message || err}`;
  }
});

$("exportCsvBtn").addEventListener("click", () => {
  const { summary, fullEvents, reconciliation } = getSummaryAndState();
  downloadOrShare(
    "koib_analytics_act.csv",
    generateCsvReport(summary, fullEvents, reconciliation),
    "text/csv;charset=utf-8"
  );
});
$("exportTxtBtn").addEventListener("click", () => {
  const { summary, fullEvents, reconciliation, logEntries } = getSummaryAndState();
  downloadOrShare(
    "koib_analytics_act.txt",
    generateTxtReport(summary, fullEvents, reconciliation, logEntries),
    "text/plain;charset=utf-8"
  );
});
$("exportLogBtn").addEventListener("click", () => {
  const { logEntries } = getSummaryAndState();
  downloadOrShare(
    "koib_activity_log.txt",
    formatActivityLogText(logEntries),
    "text/plain;charset=utf-8"
  );
});

bindSliderLabels();
readSettings();
refreshAnalytics();
