"""Seg2Track-SAM2 core algorithm with sliding-window streaming.

Implements the Addition/Removal/Reprompting object management strategy from
Seg2Track-SAM2 (https://github.com/hcmr-lab/Seg2Track-SAM2) on top of SAM2's
video predictor.  Produces fundamentally stable ``s2t_*`` track IDs.

Architecture::

    Seg2TrackSession  (one per tracking session)
      ├── SAM2 video predictor (shared, loaded lazily)
      ├── Grounding DINO detect (callback)
      ├── Sliding window (N frames per window)
      └── Track management: add / remove / reprompt
"""
from __future__ import annotations

import logging
import shutil
import tempfile
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class TrackInfo:
    """Metadata for a tracked object."""
    label: str
    score: float
    last_bbox: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
    last_mask_rle: str = ""
    consecutive_low_iou: int = 0


# ---------------------------------------------------------------------------
# Helpers (ported from Seg2Track-SAM2 aux_functions.py)
# ---------------------------------------------------------------------------

def _mask_to_bbox(mask: np.ndarray) -> list[float]:
    """Extract [x1, y1, x2, y2] bounding box from a binary mask."""
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return [0.0, 0.0, 0.0, 0.0]
    return [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]


def _calculate_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    intersection = np.logical_and(mask_a > 0, mask_b > 0).sum()
    union = np.logical_or(mask_a > 0, mask_b > 0).sum()
    if union == 0:
        return 0.0
    return float(intersection / union)


def _bbox_iou(a: list[float], b: list[float]) -> float:
    """Compute IoU between two [x1, y1, x2, y2] boxes."""
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    if union < 1e-6:
        return 0.0
    return inter / union


def generate_negative_mask(masks: dict[int, np.ndarray]) -> np.ndarray | None:
    """Union of all tracked masks (used to prevent overlapping additions)."""
    if not masks:
        return None
    combined = None
    for m in masks.values():
        if combined is None:
            combined = m.copy()
        else:
            combined = np.logical_or(combined, m > 0).astype(np.uint8)
    return combined


def check_new_objects(
    det_boxes: list[list[float]],
    det_labels: list[str],
    det_scores: list[float],
    negative_mask: np.ndarray | None,
    tracked_bboxes: dict[int, list[float]],
    new_object_threshold: float = 0.3,
) -> list[tuple[list[float], str, float]]:
    """Filter detection boxes that don't overlap significantly with existing tracks."""
    new_objects: list[tuple[list[float], str, float]] = []
    for i, box in enumerate(det_boxes):
        # Check IoU against all existing track bboxes
        max_iou = 0.0
        for _, tracked_box in tracked_bboxes.items():
            iou = _bbox_iou(box, tracked_box)
            max_iou = max(max_iou, iou)

        if max_iou < new_object_threshold:
            new_objects.append((box, det_labels[i], det_scores[i]))

    return new_objects


def match_detections_to_tracks(
    det_boxes: list[list[float]],
    det_labels: list[str],
    det_scores: list[float],
    tracked_bboxes: dict[int, list[float]],
    iou_threshold: float = 0.3,
) -> tuple[dict[int, int], list[int], list[int]]:
    """Hungarian matching between detections and tracked objects via bbox IoU.

    Returns (matched: {track_id: det_idx}, unmatched_dets, unmatched_tracks).
    """
    if not det_boxes or not tracked_bboxes:
        unmatched_dets = list(range(len(det_boxes)))
        unmatched_tracks = list(tracked_bboxes.keys())
        return {}, unmatched_dets, unmatched_tracks

    from scipy.optimize import linear_sum_assignment

    track_ids = list(tracked_bboxes.keys())
    n_dets = len(det_boxes)
    n_tracks = len(track_ids)

    # Build cost matrix (negative IoU for minimisation)
    cost = np.zeros((n_dets, n_tracks), dtype=np.float64)
    for i, det_box in enumerate(det_boxes):
        for j, tid in enumerate(track_ids):
            cost[i, j] = -_bbox_iou(det_box, tracked_bboxes[tid])

    row_ind, col_ind = linear_sum_assignment(cost)

    matched: dict[int, int] = {}  # track_id → det_idx
    matched_det_idxs: set[int] = set()
    matched_track_idxs: set[int] = set()

    for r, c in zip(row_ind, col_ind):
        iou = -cost[r, c]
        if iou >= iou_threshold:
            matched[track_ids[c]] = r
            matched_det_idxs.add(r)
            matched_track_idxs.add(c)

    unmatched_dets = [i for i in range(n_dets) if i not in matched_det_idxs]
    unmatched_tracks = [track_ids[j] for j in range(n_tracks) if j not in matched_track_idxs]

    return matched, unmatched_dets, unmatched_tracks


# ---------------------------------------------------------------------------
# Seg2TrackSession — one tracking session with sliding windows
# ---------------------------------------------------------------------------

class Seg2TrackSession:
    """Manages one tracking session with sliding-window streaming."""

    def __init__(
        self,
        session_id: str,
        video_predictor: Any,
        device: str,
        detect_interval: int = 5,
        window_size: int = 300,
        removal_patience: int = 15,
        removal_threshold: float = 0.1,
        reprompt_threshold: float = 0.5,
        new_object_threshold: float = 0.3,
    ) -> None:
        self.session_id = session_id
        self._predictor = video_predictor
        self._device = device
        self._inference_state: Any = None

        self.active_tracks: dict[int, TrackInfo] = {}
        self._next_object_id = 0

        self._window_frames_dir: Path | None = None
        self._window_frame_count = 0
        self._window_size = window_size
        self._total_frame_count = 0

        self._detect_interval = detect_interval
        self._removal_patience = removal_patience
        self._removal_threshold = removal_threshold
        self._reprompt_threshold = reprompt_threshold
        self._new_object_threshold = new_object_threshold

        # Masks from most recent propagation, keyed by ann_obj_id
        self._current_masks: dict[int, np.ndarray] = {}

    def _new_window_dir(self) -> Path:
        """Create a fresh temp directory for a new window's frames."""
        d = Path(tempfile.mkdtemp(prefix=f"s2t_{self.session_id}_"))
        return d

    def _init_window(self) -> None:
        """Initialise SAM2 for the current window."""
        self._inference_state = self._predictor.init_state(
            video_path=str(self._window_frames_dir),
        )

    def _seed_tracks(self, frame_idx: int = 0) -> None:
        """Seed existing tracks into the inference state at a specific frame."""
        import torch

        if not self.active_tracks or self._inference_state is None:
            return

        for obj_id, info in self.active_tracks.items():
            bbox = info.last_bbox
            if bbox == [0.0, 0.0, 0.0, 0.0]:
                continue
            box_tensor = np.array(bbox, dtype=np.float32)
            try:
                self._predictor.add_new_points_or_box(
                    inference_state=self._inference_state,
                    frame_idx=frame_idx,
                    obj_id=obj_id,
                    box=box_tensor,
                )
            except Exception as exc:
                logger.warning("Failed to seed track %d at frame %d: %s", obj_id, frame_idx, exc)

    def _append_frame_to_state(self, frame_path: str | Path) -> None:
        """Append one frame to inference_state without re-init.

        Loads the image as a tensor, applies ImageNet normalization (matching
        SAM2's ``load_video_frames_from_jpg_images``), and concatenates it to
        ``inference_state["images"]``.  Also bumps ``num_frames``.
        """
        import torch
        from sam2.utils.misc import _load_img_as_tensor

        state = self._inference_state
        img, _, _ = _load_img_as_tensor(str(frame_path), self._predictor.image_size)
        # ImageNet normalization (same as SAM2's frame loader)
        img_mean = torch.tensor([0.485, 0.456, 0.406], dtype=img.dtype)[:, None, None]
        img_std = torch.tensor([0.229, 0.224, 0.225], dtype=img.dtype)[:, None, None]
        img = (img - img_mean) / img_std
        img = img.unsqueeze(0)  # [1, 3, H, W]

        if state["offload_video_to_cpu"]:
            img = img.cpu()
        else:
            img = img.to(state["device"])

        state["images"] = torch.cat([state["images"], img], dim=0)
        state["num_frames"] += 1

    def _window_transition(self, current_frame_bytes: bytes) -> None:
        """Transition to a new window: write frame 0, re-init, seed tracks."""
        # Clean up old window dir
        old_dir = self._window_frames_dir

        # Create new window and write current frame as frame 0
        self._window_frames_dir = self._new_window_dir()
        frame0_path = self._window_frames_dir / "000000.jpg"
        frame0_path.write_bytes(current_frame_bytes)

        self._window_frame_count = 0
        self._init_window()
        self._seed_tracks(frame_idx=0)

        # Clean up old dir after successful transition
        if old_dir and old_dir.exists():
            try:
                shutil.rmtree(old_dir, ignore_errors=True)
            except Exception:
                pass

    def add_frame(
        self,
        frame_idx: int,
        image_bytes: bytes,
        text_prompt: str,
        detect_fn: Callable[[str, str, float, float], list[dict]],
        box_threshold: float = 0.3,
        text_threshold: float = 0.25,
    ) -> dict[str, Any]:
        """Process one frame through the Seg2Track pipeline.

        Algorithm:
          - Frame 0: init_state → detect → add_new_points_or_box → collect masks
          - Frame N>0: _append_frame_to_state → propagate_in_video(1 frame) →
            optionally detect + match + add/reprompt/remove

        Args:
            frame_idx: Global frame index.
            image_bytes: Raw JPEG bytes of the frame.
            text_prompt: Dot-separated Grounding DINO prompt.
            detect_fn: Callable(image_b64, text_prompt, box_th, txt_th) → detections.
            box_threshold: Grounding DINO box threshold.
            text_threshold: Grounding DINO text threshold.

        Returns:
            FrameBatch-like dict with stable s2t_* track_ids.
        """
        import base64
        import torch
        from zaiwu.services.common.rle import mask_to_rle, rle_to_mask

        image_b64 = base64.b64encode(image_bytes).decode("ascii")

        # --- Window management ---
        if self._window_frames_dir is None:
            self._window_frames_dir = self._new_window_dir()

        # Check if we need a window transition
        did_window_transition = False
        if self._window_frame_count >= self._window_size and self._window_size > 0:
            self._window_transition(current_frame_bytes=image_bytes)
            did_window_transition = True
            # _window_transition wrote frame 0, init'd state, seeded tracks.
            # We need to propagate at frame 0 to collect masks for seeded tracks.

        current_window_frame = self._window_frame_count
        current_frame_masks: dict[int, np.ndarray] = {}
        current_frame_scores: dict[int, float] = {}

        if current_window_frame == 0 and not did_window_transition and self._inference_state is None:
            # --- First frame in window (cold start): init_state + detect ---
            frame_path = self._window_frames_dir / f"{current_window_frame:06d}.jpg"
            frame_path.write_bytes(image_bytes)

            self._init_window()
            logger.info("init_state at global frame %d (window frame 0)", frame_idx)

            # Run detection on first frame unconditionally
            try:
                detections = detect_fn(image_b64, text_prompt, box_threshold, text_threshold)
            except Exception as exc:
                logger.warning("Detection failed at frame %d: %s", frame_idx, exc)
                detections = []

            # Add all detections as new tracks; collect masks from return values
            if detections:
                for det in detections:
                    self._next_object_id += 1
                    obj_id = self._next_object_id
                    box_arr = np.array(det["bbox"], dtype=np.float32)
                    try:
                        _, out_obj_ids, out_masks = self._predictor.add_new_points_or_box(
                            inference_state=self._inference_state,
                            frame_idx=0,
                            obj_id=obj_id,
                            box=box_arr,
                        )
                        self.active_tracks[obj_id] = TrackInfo(
                            label=det["label"], score=det["score"], last_bbox=det["bbox"],
                        )
                        # Collect mask from add_new_points_or_box return
                        mask_np = (out_masks[0, 0] > 0.0).cpu().numpy().astype(np.uint8)
                        current_frame_masks[obj_id] = mask_np
                        current_frame_scores[obj_id] = float(out_masks[0, 0].sigmoid().mean().cpu())
                        logger.debug("Added track s2t_%d (%s) at frame %d", obj_id, det["label"], frame_idx)
                    except Exception as exc:
                        logger.warning("Failed to add track %d: %s", obj_id, exc)

        else:
            # --- Subsequent frame (or post-window-transition): propagate ---
            # Write frame to disk (for bookkeeping / future window transitions)
            frame_path = self._window_frames_dir / f"{current_window_frame:06d}.jpg"
            if not frame_path.exists():
                frame_path.write_bytes(image_bytes)

            # Append frame tensor to inference state (skip if window transition
            # already loaded this frame via init_state)
            if self._inference_state is not None and not did_window_transition:
                self._append_frame_to_state(frame_path)

            # Propagate to get masks for the new frame
            if self._inference_state is not None and self.active_tracks:
                try:
                    with torch.inference_mode():
                        for out_frame_idx, out_obj_ids, out_masks in self._predictor.propagate_in_video(
                            self._inference_state,
                            start_frame_idx=current_window_frame,
                            max_frame_num_to_track=0,  # only current frame
                        ):
                            if out_frame_idx != current_window_frame:
                                continue
                            for i, obj_id in enumerate(out_obj_ids):
                                mask_np = (out_masks[i, 0] > 0.0).cpu().numpy().astype(np.uint8)
                                current_frame_masks[int(obj_id)] = mask_np
                                current_frame_scores[int(obj_id)] = float(out_masks[i, 0].sigmoid().mean().cpu())
                            break
                except Exception as exc:
                    logger.warning("SAM2 propagation failed at frame %d: %s", frame_idx, exc)

            # --- Detection at detect_interval ---
            if self._total_frame_count % self._detect_interval == 0:
                self._run_detection(
                    image_b64, text_prompt, box_threshold, text_threshold,
                    detect_fn, frame_idx, current_window_frame,
                    current_frame_masks, current_frame_scores,
                )

        self._current_masks = current_frame_masks

        # --- Build output ---
        instances: list[dict[str, Any]] = []
        for obj_id, info in self.active_tracks.items():
            mask = current_frame_masks.get(obj_id)
            mask_rle = ""
            bbox = info.last_bbox

            if mask is not None:
                try:
                    mask_rle = mask_to_rle(mask)
                    bbox = _mask_to_bbox(mask)
                    info.last_bbox = bbox
                    info.last_mask_rle = mask_rle
                except Exception:
                    pass
            elif info.last_mask_rle:
                mask_rle = info.last_mask_rle

            track_id = f"s2t_{obj_id}"
            instances.append({
                "mask_ref": f"mask://frame_{frame_idx:05d}/{track_id}",
                "bbox": bbox,
                "track_id": track_id,
                "concept_label": info.label,
                "segment_kind": _segment_kind(info.label),
                "score": info.score,
                "mask_rle": mask_rle,
            })

        self._window_frame_count += 1
        self._total_frame_count += 1

        return {
            "frame_idx": frame_idx,
            "timestamp": 0.0,  # caller sets real timestamp
            "instances": instances,
        }

    def _run_detection(
        self,
        image_b64: str,
        text_prompt: str,
        box_threshold: float,
        text_threshold: float,
        detect_fn: Callable[[str, str, float, float], list[dict]],
        frame_idx: int,
        window_frame_idx: int,
        current_frame_masks: dict[int, np.ndarray],
        current_frame_scores: dict[int, float],
    ) -> None:
        """Run Grounding DINO detection and match/add/reprompt/remove tracks."""
        try:
            detections = detect_fn(image_b64, text_prompt, box_threshold, text_threshold)
        except Exception as exc:
            logger.warning("Detection failed at frame %d: %s", frame_idx, exc)
            return

        if not detections:
            return

        det_boxes = [d["bbox"] for d in detections]
        det_labels = [d["label"] for d in detections]
        det_scores = [d["score"] for d in detections]

        # Build tracked bboxes: prefer mask-derived, fall back to last_bbox
        tracked_bboxes: dict[int, list[float]] = {}
        for obj_id, info in self.active_tracks.items():
            mask = current_frame_masks.get(obj_id)
            if mask is not None:
                tracked_bboxes[obj_id] = _mask_to_bbox(mask)
            elif info.last_bbox != [0.0, 0.0, 0.0, 0.0]:
                tracked_bboxes[obj_id] = info.last_bbox

        # --- Match detections to existing tracks ---
        matched, unmatched_dets, unmatched_tracks = match_detections_to_tracks(
            det_boxes, det_labels, det_scores,
            tracked_bboxes,
            iou_threshold=self._new_object_threshold,
        )

        # --- Reprompt low-IoU matches ---
        for track_id, det_idx in matched.items():
            info = self.active_tracks.get(track_id)
            if info is None:
                continue
            mask_iou = current_frame_scores.get(track_id, 1.0)
            if mask_iou < self._reprompt_threshold:
                # Reprompt with fresh detection box
                box = np.array(det_boxes[det_idx], dtype=np.float32)
                try:
                    self._predictor.add_new_points_or_box(
                        inference_state=self._inference_state,
                        frame_idx=window_frame_idx,
                        obj_id=track_id,
                        box=box,
                    )
                    info.consecutive_low_iou = 0
                    logger.debug("Reprompted track s2t_%d at frame %d", track_id, frame_idx)
                except Exception as exc:
                    logger.warning("Reprompt failed for track %d: %s", track_id, exc)
            else:
                info.consecutive_low_iou = 0

            # Update track info
            info.label = det_labels[det_idx]
            info.score = det_scores[det_idx]
            info.last_bbox = det_boxes[det_idx]

        # --- Add new objects ---
        new_objects = check_new_objects(
            [det_boxes[i] for i in unmatched_dets],
            [det_labels[i] for i in unmatched_dets],
            [det_scores[i] for i in unmatched_dets],
            generate_negative_mask(current_frame_masks),
            tracked_bboxes,
            new_object_threshold=self._new_object_threshold,
        )

        for box, label, score in new_objects:
            self._next_object_id += 1
            obj_id = self._next_object_id
            box_arr = np.array(box, dtype=np.float32)
            try:
                self._predictor.add_new_points_or_box(
                    inference_state=self._inference_state,
                    frame_idx=window_frame_idx,
                    obj_id=obj_id,
                    box=box_arr,
                )
                self.active_tracks[obj_id] = TrackInfo(
                    label=label, score=score, last_bbox=box,
                )
                logger.debug("Added new track s2t_%d (%s) at frame %d", obj_id, label, frame_idx)
            except Exception as exc:
                logger.warning("Failed to add new track %d: %s", obj_id, exc)

        # --- Remove stale tracks ---
        for track_id in unmatched_tracks:
            info = self.active_tracks.get(track_id)
            if info is None:
                continue
            info.consecutive_low_iou += 1
            if info.consecutive_low_iou >= self._removal_patience:
                logger.debug("Removing stale track s2t_%d at frame %d", track_id, frame_idx)
                del self.active_tracks[track_id]
                self._current_masks.pop(track_id, None)

    def close(self) -> None:
        """Clean up temporary directories."""
        if self._window_frames_dir and self._window_frames_dir.exists():
            try:
                shutil.rmtree(self._window_frames_dir, ignore_errors=True)
            except Exception:
                pass


_BODY_TERMS = frozenset({
    "person", "human", "body", "hand", "arm", "leg",
    "face", "head", "torso", "man", "woman", "boy", "girl",
})


def _segment_kind(label: str) -> str:
    return "body" if any(t in label for t in _BODY_TERMS) else "object"


# ---------------------------------------------------------------------------
# Seg2TrackRunner — model loading + session registry
# ---------------------------------------------------------------------------

class Seg2TrackRunner:
    """Manages SAM2 model loading and Seg2TrackSession lifecycle."""

    def __init__(
        self,
        sam2_model_cfg: str = "configs/sam2.1/sam2.1_hiera_l.yaml",
        sam2_checkpoint: str = "",
        device: str = "auto",
        detect_interval: int = 5,
        window_size: int = 300,
        removal_patience: int = 15,
        removal_threshold: float = 0.1,
        reprompt_threshold: float = 0.5,
        new_object_threshold: float = 0.3,
    ) -> None:
        self._sam2_model_cfg = sam2_model_cfg
        self._sam2_checkpoint = sam2_checkpoint
        if device == "auto":
            self._device = _select_device()
        else:
            self._device = device

        self._detect_interval = detect_interval
        self._window_size = window_size
        self._removal_patience = removal_patience
        self._removal_threshold = removal_threshold
        self._reprompt_threshold = reprompt_threshold
        self._new_object_threshold = new_object_threshold

        self._video_predictor = None
        self._lock = threading.RLock()
        self._sessions: dict[str, Seg2TrackSession] = {}

    @property
    def device(self) -> str:
        return self._device

    def _ensure_models(self) -> None:
        if self._video_predictor is not None:
            return
        from sam2.build_sam import build_sam2_video_predictor

        logger.info(
            "Loading SAM2 video predictor: cfg=%s ckpt=%s device=%s",
            self._sam2_model_cfg, self._sam2_checkpoint, self._device,
        )
        self._video_predictor = build_sam2_video_predictor(
            self._sam2_model_cfg, self._sam2_checkpoint, device=self._device,
        )
        logger.info("SAM2 video predictor ready on %s", self._device)

    def create_session(
        self,
        detect_interval: int | None = None,
        window_size: int | None = None,
        removal_patience: int | None = None,
        reprompt_threshold: float | None = None,
    ) -> str:
        """Create a new tracking session and return its session_id."""
        with self._lock:
            self._ensure_models()
            session_id = str(uuid.uuid4())[:8]
            session = Seg2TrackSession(
                session_id=session_id,
                video_predictor=self._video_predictor,
                device=self._device,
                detect_interval=detect_interval or self._detect_interval,
                window_size=window_size or self._window_size,
                removal_patience=removal_patience or self._removal_patience,
                removal_threshold=self._removal_threshold,
                reprompt_threshold=reprompt_threshold if reprompt_threshold is not None else self._reprompt_threshold,
                new_object_threshold=self._new_object_threshold,
            )
            self._sessions[session_id] = session
            logger.info("Created Seg2Track session %s", session_id)
            return session_id

    def get_session(self, session_id: str) -> Seg2TrackSession:
        sess = self._sessions.get(session_id)
        if sess is None:
            raise KeyError(f"Unknown session: {session_id}")
        return sess

    def close_session(self, session_id: str) -> None:
        sess = self._sessions.pop(session_id, None)
        if sess is not None:
            sess.close()
            logger.info("Closed Seg2Track session %s", session_id)


def _select_device() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return f"cuda:{torch.cuda.current_device()}"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"
