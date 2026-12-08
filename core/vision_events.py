"""Conservative, RAM-only observations from a fixed camera."""
from dataclasses import dataclass, replace

import cv2
import numpy as np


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

    def reset(self):
        self.tracks.clear()

    def update(self, ts, points, max_gap=0.75):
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
        if self.last_ts is None or not 0 < ts-self.last_ts <= 0.75:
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

    @staticmethod
    def signature(frame):
        gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (80, 60),
                          interpolation=cv2.INTER_AREA).astype(np.float32)
        gx = cv2.Sobel(gray, -1, 1, 0)
        gy = cv2.Sobel(gray, -1, 0, 1)
        return tuple(np.stack((gx[y:y+18, x:x+24], gy[y:y+18, x:x+24])).ravel()
                     for y, x in ((2, 2), (2, 54), (40, 2), (40, 54)))

    def check(self, frame, learn=False):
        if frame is None:
            return False
        current = self.signature(frame)
        if self.reference is None:
            if learn:
                self.reference = current
            return False
        total = changed = 0
        for expected, actual in zip(self.reference, current):
            a = float(np.linalg.norm(expected))
            if a / np.sqrt(expected.size) < 14:
                continue
            total += 1
            b = float(np.linalg.norm(actual))
            similarity = float(np.dot(expected, actual)) / max(a * b, 1)
            changed += similarity < 0.25 or b < a * 0.27
        return total >= 2 and changed >= max(2, (total + 1) // 2)


class SlotPassage:
    """Experimental directional detector for one visible sheet and a fixed slot."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.key = None
        self.background = None
        self.stage = 0
        self.start = 0.0
        self.last = None
        self.inner_frames = 0
        self.empty_since = None
        self.observed_at = None
        self.status = "нужна калибровка пустой щели"

    def _clear(self):
        self.stage, self.last, self.inner_frames, self.empty_since = 0, None, 0, None

    def seed(self, frame, rect, reverse=False):
        """Learn while the operator is calibrating an empty scene."""
        self.key = (*rect, reverse)
        self.background = self._crop(frame, rect, reverse)
        self.status = "готов" if self.background is not None else "слишком малая зона"
        self._clear()

    @staticmethod
    def _crop(frame, rect, reverse):
        x1, y1, x2, y2 = rect
        if frame is None or x2 - x1 < 24 or y2 - y1 < 24:
            return None
        return cv2.resize(cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY),
                          (96, 96), interpolation=cv2.INTER_AREA)[::-1 if reverse else 1].astype(np.int16)

    def update(self, ts, frame, rect, reverse=False):
        key = (*rect, reverse)
        if key != self.key:
            self.reset()
            self.key = key
        gray = self._crop(frame, rect, reverse)
        if self.observed_at is not None and not 0 < ts-self.observed_at <= 0.80:
            self._clear()
        self.observed_at = ts
        if gray is None:
            self.status = "слишком малая зона"
            self._clear()
            return False
        if self.background is None:
            self.status = "нужна калибровка пустой щели"
            return False
        self.status = "готов"
        delta = gray - self.background
        if abs(float(np.median(delta))) > 20:
            self.status = "неопределённо: освещение/помеха"
            self._clear()
            return False
        # Warm-coloured bare skin is not a white sheet. Preserve only a tiny
        # transient chroma mask, never raw crops or printed marks.
        x1, y1, x2, y2 = rect
        small = cv2.resize(frame[y1:y2, x1:x2], (96, 96), interpolation=cv2.INTER_AREA)
        if reverse:
            small = small[::-1]
        chroma = small.max(axis=2) - small.min(axis=2)
        mask = ((gray >= 155) & (delta >= 34) & (chroma <= 32)).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
        credible = []
        unclear = False
        for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
            if area < 75:
                continue
            if (area <= 2100 and w >= 11 and 5 <= h <= 55 and
                    area / (w*h) >= 0.62 and 0.55 <= w/h <= 12):
                credible.append(centers[i] / 96)
            else:
                unclear = True
        if unclear or len(credible) > 1 or (self.stage and ts - self.start > 2.5):
            self.status = "неопределённо: неоднозначная форма"
            self._clear()
            return False
        if not credible:
            if self.stage == 3 and self.inner_frames >= 2 and self.last[1] >= 0.72:
                if self.empty_since is None:
                    self.empty_since = ts
                if ts - self.empty_since >= 0.12:
                    self._clear()
                    return True
            elif self.stage:
                self._clear()
            return False
        px, py = map(float, credible[0])
        self.empty_since = None
        if self.stage and (abs(px - self.last[0]) > 0.24 or py < self.last[1] - 0.09):
            self._clear()
        if self.stage == 0 and py <= 0.38:
            self.stage, self.start = 1, ts
        elif self.stage == 1 and 0.39 <= py <= 0.61:
            self.stage = 2
        elif self.stage in (2, 3) and py >= 0.62:
            self.stage = 3
            self.inner_frames += 1
        if self.stage:
            self.status = "кандидат: проход ещё не подтверждён"
        self.last = (px, py)
        return False

    def interrupt(self):
        self._clear()
