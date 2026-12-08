"""Ephemeral non-biometric clothing/height silhouette matching in RAM (no faces, TTL purge)."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class AppearanceConfig:
    """Configuration for ephemeral clothing/geometry repeat-visit detection."""

    enabled: bool = False
    ttl_sec: float = 600.0
    repeat_threshold: int = 2
    similarity_threshold: float = 0.68
    min_visit_gap_sec: float = 1.5


@dataclass
class SilhouetteSignature:
    """Numeric clothing & geometry vector excluding head/face (never stores images)."""

    torso_hs: np.ndarray
    torso_v: np.ndarray
    legs_hs: np.ndarray
    legs_v: np.ndarray
    rel_height: float
    aspect_ratio: float
    is_achromatic: bool


@dataclass
class AppearanceMatchResult:
    """Outcome of matching a person's silhouette against ephemeral RAM clusters."""

    cluster_id: int
    visit_count: int
    similarity: float
    is_new_visit: bool
    is_repeat_alert: bool
    is_achromatic: bool


@dataclass
class _SilhouetteCluster:
    """Internal ephemeral cluster evicted automatically after ttl_sec."""

    cluster_id: int
    signature: SilhouetteSignature
    first_visit_ts: float
    last_visit_ts: float
    visit_count: int = 1
    alert_emitted_at_count: int = 0
    track_ids: set[int] = field(default_factory=set)


def _norm_hist(hist: np.ndarray) -> np.ndarray:
    arr = hist.flatten().astype(np.float32)
    total = float(arr.sum())
    if total > 1e-6:
        arr /= total
    return arr


def _smooth_2d_hist(hist: np.ndarray) -> np.ndarray:
    """Apply gentle 3x3 smoothing so small white-balance hue/sat shifts still overlap."""
    smoothed = cv2.GaussianBlur(hist.astype(np.float32), (3, 3), 0.65)
    return _norm_hist(smoothed)


def _smooth_1d_hist(hist: np.ndarray) -> np.ndarray:
    arr = hist.flatten().astype(np.float32)
    kernel = np.array([0.2, 0.6, 0.2], dtype=np.float32)
    padded = np.pad(arr, (1, 1), mode="edge")
    smoothed = np.convolve(padded, kernel, mode="valid")
    return _norm_hist(smoothed)


def _hist_intersection(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.minimum(a, b).sum())


def extract_silhouette_signature(
    anon_frame_bgr: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
) -> SilhouetteSignature | None:
    """Extract non-biometric clothing + geometry vector from an anonymized frame.

    Works reliably for both close-up webcam upper-body crops and full-body views,
    while strictly excluding the top 25% of the bounding box (head/face region).
    """
    if anon_frame_bgr is None or anon_frame_bgr.size == 0:
        return None

    frame_h, frame_w = anon_frame_bgr.shape[:2]
    cx1 = max(0, min(frame_w - 1, int(x1)))
    cy1 = max(0, min(frame_h - 1, int(y1)))
    cx2 = max(cx1 + 1, min(frame_w, int(x2)))
    cy2 = max(cy1 + 1, min(frame_h, int(y2)))

    bw = cx2 - cx1
    bh = cy2 - cy1
    if bw < 12 or bh < 24:
        return None

    # Exclude top 25% (head/face region) completely
    ty1 = cy1 + int(round(0.25 * bh))
    ty2 = max(ty1 + 1, cy1 + int(round(0.62 * bh)))
    tx1 = cx1 + int(round(0.15 * bw))
    tx2 = max(tx1 + 1, cx1 + int(round(0.85 * bw)))

    ly1 = ty2
    ly2 = max(ly1 + 1, cy1 + int(round(0.95 * bh)))
    lx1 = cx1 + int(round(0.18 * bw))
    lx2 = max(lx1 + 1, cx1 + int(round(0.82 * bw)))

    torso_bgr = anon_frame_bgr[ty1:ty2, tx1:tx2]
    legs_bgr = anon_frame_bgr[ly1:ly2, lx1:lx2]
    if torso_bgr.size == 0 or legs_bgr.size == 0:
        return None

    torso_hsv = cv2.cvtColor(torso_bgr, cv2.COLOR_BGR2HSV)
    legs_hsv = cv2.cvtColor(legs_bgr, cv2.COLOR_BGR2HSV)

    torso_hs = _smooth_2d_hist(
        cv2.calcHist([torso_hsv], [0, 1], None, [8, 3], [0, 180, 0, 256])
    )
    torso_v = _smooth_1d_hist(cv2.calcHist([torso_hsv], [2], None, [4], [0, 256]))

    legs_hs = _smooth_2d_hist(
        cv2.calcHist([legs_hsv], [0, 1], None, [8, 3], [0, 180, 0, 256])
    )
    legs_v = _smooth_1d_hist(cv2.calcHist([legs_hsv], [2], None, [4], [0, 256]))

    mean_sat = float(
        0.5 * (float(torso_hsv[:, :, 1].mean()) + float(legs_hsv[:, :, 1].mean()))
    )
    is_achromatic = mean_sat < 30.0

    rel_height = float(bh) / float(max(1, frame_h))
    aspect_ratio = float(bw) / float(max(1, bh))

    return SilhouetteSignature(
        torso_hs=torso_hs,
        torso_v=torso_v,
        legs_hs=legs_hs,
        legs_v=legs_v,
        rel_height=rel_height,
        aspect_ratio=aspect_ratio,
        is_achromatic=is_achromatic,
    )


def signature_similarity(a: SilhouetteSignature, b: SilhouetteSignature) -> float:
    """Compute similarity in [0.0, 1.0] between two clothing/geometry signatures."""
    if a.is_achromatic and b.is_achromatic:
        torso_sim = 0.45 * _hist_intersection(
            a.torso_hs, b.torso_hs
        ) + 0.55 * _hist_intersection(a.torso_v, b.torso_v)
        legs_sim = 0.45 * _hist_intersection(
            a.legs_hs, b.legs_hs
        ) + 0.55 * _hist_intersection(a.legs_v, b.legs_v)
    else:
        torso_sim = 0.72 * _hist_intersection(
            a.torso_hs, b.torso_hs
        ) + 0.28 * _hist_intersection(a.torso_v, b.torso_v)
        legs_sim = 0.70 * _hist_intersection(
            a.legs_hs, b.legs_hs
        ) + 0.30 * _hist_intersection(a.legs_v, b.legs_v)

    height_sim = max(
        0.0,
        1.0 - abs(a.rel_height - b.rel_height) / max(0.15, max(a.rel_height, b.rel_height)),
    )
    aspect_sim = max(
        0.0,
        1.0
        - abs(a.aspect_ratio - b.aspect_ratio)
        / max(0.30, max(a.aspect_ratio, b.aspect_ratio)),
    )
    geom_sim = 0.65 * height_sim + 0.35 * aspect_sim

    return min(1.0, float(0.50 * torso_sim + 0.30 * legs_sim + 0.20 * geom_sim))


@dataclass
class EphemeralSilhouetteMemory:
    """RAM-only TTL store of recent clothing/height clusters."""

    config: AppearanceConfig = field(default_factory=AppearanceConfig)
    _clusters: list[_SilhouetteCluster] = field(default_factory=list)
    _next_cluster_id: int = 1

    @property
    def active_cluster_count(self) -> int:
        """Return number of currently retained ephemeral clusters in RAM."""
        return len(self._clusters)

    def reset(self) -> None:
        """Immediately erase all ephemeral clusters from RAM."""
        self._clusters.clear()
        self._next_cluster_id = 1

    def purge_expired(self, now_ts: float) -> int:
        """Evict clusters older than ttl_sec and return count removed."""
        before = len(self._clusters)
        ttl = max(1.0, float(self.config.ttl_sec))
        self._clusters = [
            c for c in self._clusters if (float(now_ts) - c.last_visit_ts) <= ttl
        ]
        return before - len(self._clusters)

    def refine_cluster(self, cluster_id: int, signature: SilhouetteSignature) -> None:
        """Refine an existing cluster signature once a person's framing settles."""
        for cluster in self._clusters:
            if cluster.cluster_id == cluster_id:
                old_s = cluster.signature
                cluster.signature = SilhouetteSignature(
                    torso_hs=_norm_hist(0.60 * old_s.torso_hs + 0.40 * signature.torso_hs),
                    torso_v=_norm_hist(0.60 * old_s.torso_v + 0.40 * signature.torso_v),
                    legs_hs=_norm_hist(0.60 * old_s.legs_hs + 0.40 * signature.legs_hs),
                    legs_v=_norm_hist(0.60 * old_s.legs_v + 0.40 * signature.legs_v),
                    rel_height=0.60 * old_s.rel_height + 0.40 * signature.rel_height,
                    aspect_ratio=0.60 * old_s.aspect_ratio + 0.40 * signature.aspect_ratio,
                    is_achromatic=old_s.is_achromatic and signature.is_achromatic,
                )
                return

    def register_visit(
        self,
        timestamp_sec: float,
        track_id: int,
        signature: SilhouetteSignature,
    ) -> AppearanceMatchResult:
        """Match a visit against ephemeral clusters and flag repeat appearances."""
        now_ts = float(timestamp_sec)
        self.purge_expired(now_ts)

        best_cluster: _SilhouetteCluster | None = None
        best_sim = -1.0
        for cluster in self._clusters:
            sim = signature_similarity(signature, cluster.signature)
            if sim >= float(self.config.similarity_threshold) and sim > best_sim:
                best_sim = sim
                best_cluster = cluster

        if best_cluster is not None:
            if (now_ts - best_cluster.last_visit_ts) < float(
                self.config.min_visit_gap_sec
            ):
                best_cluster.track_ids.add(int(track_id))
                return AppearanceMatchResult(
                    cluster_id=best_cluster.cluster_id,
                    visit_count=best_cluster.visit_count,
                    similarity=best_sim,
                    is_new_visit=False,
                    is_repeat_alert=False,
                    is_achromatic=signature.is_achromatic
                    or best_cluster.signature.is_achromatic,
                )

            best_cluster.visit_count += 1
            best_cluster.last_visit_ts = now_ts
            best_cluster.track_ids.add(int(track_id))

            # EMA update of clothing/geometry vector
            old_s = best_cluster.signature
            best_cluster.signature = SilhouetteSignature(
                torso_hs=_norm_hist(0.75 * old_s.torso_hs + 0.25 * signature.torso_hs),
                torso_v=_norm_hist(0.75 * old_s.torso_v + 0.25 * signature.torso_v),
                legs_hs=_norm_hist(0.75 * old_s.legs_hs + 0.25 * signature.legs_hs),
                legs_v=_norm_hist(0.75 * old_s.legs_v + 0.25 * signature.legs_v),
                rel_height=0.75 * old_s.rel_height + 0.25 * signature.rel_height,
                aspect_ratio=0.75 * old_s.aspect_ratio + 0.25 * signature.aspect_ratio,
                is_achromatic=old_s.is_achromatic and signature.is_achromatic,
            )

            repeat_thresh = max(2, int(self.config.repeat_threshold))
            is_repeat_alert = (
                best_cluster.visit_count >= repeat_thresh
                and best_cluster.visit_count > best_cluster.alert_emitted_at_count
            )
            if is_repeat_alert:
                best_cluster.alert_emitted_at_count = best_cluster.visit_count

            return AppearanceMatchResult(
                cluster_id=best_cluster.cluster_id,
                visit_count=best_cluster.visit_count,
                similarity=best_sim,
                is_new_visit=True,
                is_repeat_alert=is_repeat_alert,
                is_achromatic=signature.is_achromatic or old_s.is_achromatic,
            )

        new_cluster = _SilhouetteCluster(
            cluster_id=self._next_cluster_id,
            signature=signature,
            first_visit_ts=now_ts,
            last_visit_ts=now_ts,
            visit_count=1,
            alert_emitted_at_count=0,
            track_ids={int(track_id)},
        )
        self._next_cluster_id += 1
        self._clusters.append(new_cluster)
        return AppearanceMatchResult(
            cluster_id=new_cluster.cluster_id,
            visit_count=1,
            similarity=1.0,
            is_new_visit=True,
            is_repeat_alert=False,
            is_achromatic=signature.is_achromatic,
        )
