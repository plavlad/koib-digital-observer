"""Conservative, RAM-only observations from a fixed camera."""
from dataclasses import dataclass, replace

import cv2
import numpy as np

DIRECTIONAL_COUNT_VERSION = "directional-v1"
MAX_TRACK_FRAME_GAP_SEC = 0.75


@dataclass
class _Track:
    seen: float
    stable: int = 0
    candidate: int = 0
    frames: int = 0


class Crossings:
    """Commit a crossing only after the same ID is stable on both sides."""

    def __init__(self):
        self.tracks: dict[int, _Track] = {}
        self.last_ts = None

    def reset(self):
        self.tracks.clear()
        self.last_ts = None

    def update(self, ts, points, max_gap=MAX_TRACK_FRAME_GAP_SEC):
        # A codec or retransmitted packet can deliver the very same frame again.
        # Copies are not independent observations on either side of the line.
        if self.last_ts is not None:
            if ts == self.last_ts:
                return []
            if ts < self.last_ts:
                self.reset()  # A restarted clock has no continuity with old IDs.
        self.last_ts = ts
        self.tracks = {
            k: v for k, v in self.tracks.items() if 0 <= ts - v.seen <= max_gap
        }
        live = set(points)
        for k in set(self.tracks) - live:
            del self.tracks[k]  # Never infer movement through a tracker dropout.
        events = []
        for tid, rel in points.items():
            state = self.tracks.setdefault(tid, _Track(ts))
            state.seen = ts
            side = -1 if rel <= 0.42 else 1 if rel >= 0.58 else 0
            if side == 0:
                state.candidate, state.frames = 0, 0
                continue
            if side != state.candidate:
                state.candidate, state.frames = side, 1
            else:
                state.frames += 1
            if state.frames == 2 and side != state.stable:
                if state.stable:
                    events.append((tid, side))
                state.stable = side
        return events


class NodeBoxTracks:
    """Assign IDs to *one* node's detections without sharing a YOLO tracker.

    One-to-one geometric matches only. On occlusion, overlap ambiguity, a long
    gap or a restarted source, lose the ID instead of inventing a crossing.
    """

    def __init__(self):
        self.previous = []
        self.last_ts = None
        self.next_id = 1

    @staticmethod
    def _iou(a, b):
        iw = max(0, min(a.x2, b.x2) - max(a.x1, b.x1))
        ih = max(0, min(a.y2, b.y2) - max(a.y1, b.y1))
        inter = iw * ih
        union = (a.x2-a.x1)*(a.y2-a.y1) + (b.x2-b.x1)*(b.y2-b.y1) - inter
        return inter / max(1, union)

    def update(self, ts, boxes):
        if self.last_ts is None or not 0 < ts-self.last_ts <= MAX_TRACK_FRAME_GAP_SEC:
            self.previous = []
        self.last_ts = ts
        candidates = [
            [p.track_id for p in self.previous if self._iou(p, box) >= 0.30]
            for box in boxes
        ]
        counts = {}
        for match in candidates:
            for tid in match:
                counts[tid] = counts.get(tid, 0)+1
        result = []
        for box, match in zip(boxes, candidates):
            if len(match) == 1 and counts[match[0]] == 1:
                tid = match[0]
            else:
                tid, self.next_id = self.next_id, self.next_id+1
            result.append(replace(box, track_id=tid))
        self.previous = result
        return result


class FrameView:
    """Compare the perimeter of a known empty scene, not the objects in its middle."""

    def __init__(self):
        self.reference = None

    # Four corner anchors with a two-pixel search margin at thumbnail scale.
    _anchors = ((4, 4), (4, 54), (40, 4), (40, 54))
    _shift = 2
    _height, _width = 16, 22

    @staticmethod
    def signature(frame):
        gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (80, 60),
                          interpolation=cv2.INTER_AREA).astype(np.float32)
        return cv2.merge((cv2.Sobel(gray, -1, 1, 0), cv2.Sobel(gray, -1, 0, 1)))

    def check(self, frame, learn=False):
        if frame is None:
            return False
        current = self.signature(frame)
        m, h, w = self._shift, self._height, self._width
        if self.reference is None:
            if learn:
                refs = [current[y:y+h, x:x+w].copy() for y, x in self._anchors]
                self.reference = [
                    (y, x, patch, float(np.linalg.norm(patch)))
                    for (y, x), patch in zip(self._anchors, refs)
                    if float(np.linalg.norm(patch)) / np.sqrt(patch.size) >= 14
                ]
            return False
        if len(self.reference) < 2:
            return False
        changed = 0
        for y, x, expected, norm in self.reference:
            search = current[y-m:y+h+m, x-m:x+w+m]
            scores = cv2.matchTemplate(search, expected, cv2.TM_CCORR_NORMED)
            _, score, _, (dx, dy) = cv2.minMaxLoc(scores)
            actual_norm = float(np.linalg.norm(search[dy:dy+h, dx:dx+w]))
            changed += score < 0.32 or actual_norm < norm * 0.27
        return changed >= max(2, (len(self.reference) + 1) // 2)


class SlotPassage:
    """Experimental directional detector for one visible sheet and a fixed slot."""

    _kernel = np.ones((3, 3), np.uint8)

    def __init__(self):
        self.reset()

    def reset(self):
        self.key = None
        self.background = None
        self.samples = []
        self.calibrated_at = None
        self.start = 0.0
        self.observed_at = None
        self.blocked_patch = None
        self.status = "нужна калибровка пустой щели"
        self._clear()

    def _clear(self):
        self.stage, self.last, self.inner_frames, self.empty_since = 0, None, 0, None
        self.peak_y = None
        self.inner_patch = None

    @staticmethod
    def _key(frame, rect, reverse):
        return (None if frame is None else frame.shape[:2], tuple(rect), reverse)

    @staticmethod
    def _sample(frame, rect, reverse):
        x1, y1, x2, y2 = rect
        if (frame is None or x2 - x1 < 24 or y2 - y1 < 24
                or not (0 <= x1 < x2 <= frame.shape[1] and 0 <= y1 < y2 <= frame.shape[0])):
            return None
        scaled = cv2.resize(frame[y1:y2, x1:x2], (96, 96), interpolation=cv2.INTER_AREA)
        return scaled[::-1] if reverse else scaled

    @staticmethod
    def _gray(sample):
        return cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY).astype(np.int16)

    def seed(self, frame, rect, reverse=False):
        """Install an explicitly supplied empty reference (also used by offline tests)."""
        self.reset()
        self.key = self._key(frame, rect, reverse)
        sample = self._sample(frame, rect, reverse)
        if sample is not None:
            self.background = self._gray(sample)
            self.status = "готов"
        else:
            self.status = "слишком малая зона"

    def collect_calibration(self, ts, frame, rect, reverse=False):
        key = self._key(frame, rect, reverse)
        if key != self.key:
            self.reset()
            self.key = key
        sample = self._sample(frame, rect, reverse)
        if sample is None:
            self.status = "слишком малая зона"
            return
        if self.calibrated_at is None or ts > self.calibrated_at:
            self.samples.append(self._gray(sample))
            self.samples = self.samples[-9:]
            self.calibrated_at = ts
        self.status = "калибровка: оставьте щель пустой"

    def finish_calibration(self):
        if not self.samples:
            return
        if len(self.samples) >= 3:
            self.background = np.median(np.stack(self.samples), axis=0).astype(np.int16)
            self.status = "готов"
        else:
            self.status = "мало кадров: повторите калибровку пустой щели"
        self.samples.clear()

    def _mark_uncertain(self, reason):
        self.status = f"неопределённо: {reason}"
        self._clear()
        return False

    def update(self, ts, frame, rect, reverse=False):
        key = self._key(frame, rect, reverse)
        if key != self.key:
            self.reset()
            self.key = key
        sample = self._sample(frame, rect, reverse)
        if self.observed_at is not None and not 0 < ts-self.observed_at <= 0.80:
            self._clear()
        self.observed_at = ts
        if sample is None:
            self.status = "слишком малая зона"
            self._clear()
            return False
        self.finish_calibration()
        if self.background is None:
            return False
        self.status = "готов"
        gray = self._gray(sample)
        delta = gray - self.background
        level_shift = float(np.median(delta))
        if abs(level_shift) > 20:
            return self._mark_uncertain("освещение/помеха")
        delta = delta - int(round(level_shift))
        if self.blocked_patch is not None:
            xx1, yy1, xx2, yy2 = self.blocked_patch
            if (np.abs(delta[yy1:yy2, xx1:xx2]) > 23).mean() > 0.08:
                return self._mark_uncertain("щель не видна после кандидата")
            self.blocked_patch = None
            self.status = "готов"
            return False  # A previous ambiguous candidate is never resurrected.

        # Warm-coloured bare skin is not a white sheet. Preserve only a tiny
        # transient chroma mask, never raw crops or printed marks.
        chroma = sample.max(axis=2) - sample.min(axis=2)
        mask = ((gray >= 155) & (delta >= 34) & (chroma <= 32)).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)
        _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
        credible = []
        unclear = False
        for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
            if area < 75:
                continue
            if (area <= 2100 and w >= 11 and 5 <= h <= 55 and
                    area / (w*h) >= 0.62 and 0.55 <= w/h <= 12):
                credible.append((centers[i] / 96, (x, y, w, h)))
            else:
                unclear = True
        if unclear or len(credible) > 1 or (self.stage and ts - self.start > 2.5):
            return self._mark_uncertain("неоднозначная форма/пауза")
        if not credible:
            if self.stage == 3 and self.inner_frames >= 2 and self.last[1] >= 0.72:
                # The white object disappearing is NOT enough: a dark hand or
                # opaque obstacle could hide it. Confirm the inner path cleared.
                xx1, yy1, xx2, yy2 = self.inner_patch
                remaining = np.abs(delta[yy1:yy2, xx1:xx2]) > 23
                if remaining.mean() > 0.08:
                    self.blocked_patch = self.inner_patch
                    return self._mark_uncertain("щель не видна после кандидата")
                if self.empty_since is None:
                    self.empty_since = ts
                if ts - self.empty_since >= 0.12:
                    self._clear()
                    return True
                self.status = "кандидат: проверяется чистая зона щели"
            elif self.stage:
                self._clear()
            return False
        point, (cx, cy, cw, ch) = credible[0]
        px, py = map(float, point)
        self.empty_since = None
        if self.stage and (abs(px - self.last[0]) > 0.24 or py < self.peak_y - 0.10):
            return self._mark_uncertain("кандидат сместился обратно или вбок")
        if self.stage == 0 and py <= 0.38:
            self.stage, self.start = 1, ts
        elif self.stage == 1 and 0.39 <= py <= 0.61:
            self.stage = 2
        elif self.stage in (2, 3) and py >= 0.62:
            self.stage = 3
            self.inner_frames += 1
            if self.peak_y is None or py >= self.peak_y:
                self.inner_patch = (max(0, cx-4), max(57, cy-4), min(96, cx+cw+4), 96)
        if self.stage:
            self.peak_y = max(self.peak_y if self.peak_y is not None else py, py)
            self.status = "кандидат: проход ещё не подтверждён"
        self.last = (px, py)
        return False

    def interrupt(self):
        self._clear()
