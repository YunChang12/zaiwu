"""
Grounding DINO + SAM2 MCP Server — continuous-ID open-vocabulary detection + tracking.

Pure orchestration service that delegates to the ``grounding_dino`` and ``sam2``
MCP services via MCP tool calls.  No models are loaded in this process.

Architecture::

    grounding_dino_sam2 MCP
      ├── MCP call → grounding_dino MCP (detect)
      ├── MCP call → sam2 MCP (segment_image / init_video / add_masks / propagate / reset_video)
      └── local: MaskDictionaryModel (IoU matching, ID assignment)

Usage::

    python -m zaiwu.services.grounding_dino_sam2.server \\
        --gdino-url http://127.0.0.1:19005/sse \\
        --sam2-url http://127.0.0.1:19006/sse \\
        [--port 19009]
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import logging
import tempfile
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np

from zaiwu.platform.jobs.manager import JobManager
from zaiwu.services.common import QueuedServiceRuntime

logger = logging.getLogger(__name__)

_BODY_TERMS = frozenset({
    "person", "human", "body", "hand", "arm", "leg",
    "face", "head", "torso", "man", "woman", "boy", "girl",
})


def _segment_kind(label: str) -> str:
    return "body" if any(t in label for t in _BODY_TERMS) else "object"


# ---------------------------------------------------------------------------
# MCP client helper — call a tool on a remote MCP service
# ---------------------------------------------------------------------------

async def _async_call(url: str, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Execute a single MCP tool via SSE."""
    from mcp.client.session import ClientSession
    from mcp.client.sse import sse_client

    async with sse_client(url, sse_read_timeout=1200) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(tool_name, arguments=args)
            if result.isError:
                err = ""
                if result.content:
                    err = getattr(result.content[0], "text", str(result.content))
                raise RuntimeError(f"MCP tool '{tool_name}' error: {err}")
            text = result.content[0].text if result.content else "{}"
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                return {"result": text}


def _call_mcp(url: str, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Synchronous wrapper for _async_call."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop is not None and loop.is_running():
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(asyncio.run, _async_call(url, tool_name, args))
            return future.result()
    return asyncio.run(_async_call(url, tool_name, args))


# ---------------------------------------------------------------------------
# MaskDictionaryModel — IoU-based ID coordinator
# ---------------------------------------------------------------------------

class MaskDictionaryModel:
    """Maintains a dictionary of tracked masks and coordinates IDs across
    detection windows using IoU matching.

    Ported from IDEA-Research/Grounded-SAM-2.
    """

    def __init__(self) -> None:
        # object_id → {mask: np.ndarray[H,W], label: str, score: float}
        self.labels: dict[int, dict[str, Any]] = {}

    @staticmethod
    def calculate_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
        intersection = np.logical_and(mask_a > 0, mask_b > 0).sum()
        union = np.logical_or(mask_a > 0, mask_b > 0).sum()
        if union == 0:
            return 0.0
        return float(intersection / union)

    def add_new_frame_annotation(
        self,
        masks: list[np.ndarray],
        labels: list[str],
        scores: list[float],
    ) -> None:
        """Register fresh detection results (before ID reconciliation)."""
        self.labels.clear()
        for i in range(len(masks)):
            self.labels[i] = {
                "mask": masks[i],
                "label": labels[i] if i < len(labels) else "object",
                "score": scores[i] if i < len(scores) else 0.0,
            }

    def update_masks(
        self,
        tracking_masks: dict[int, dict[str, Any]],
        iou_threshold: float = 0.8,
        objects_count: int = 0,
    ) -> int:
        """Match current frame annotations against propagated tracking masks.

        Returns the updated ``objects_count``.
        """
        new_labels: dict[int, dict[str, Any]] = {}
        used_tracking_ids: set[int] = set()

        for _tmp_id, info in self.labels.items():
            new_mask = info["mask"]
            best_iou = 0.0
            best_track_id: int | None = None

            for track_id, track_info in tracking_masks.items():
                if track_id in used_tracking_ids:
                    continue
                iou = self.calculate_iou(new_mask, track_info["mask"])
                if iou > best_iou:
                    best_iou = iou
                    best_track_id = track_id

            if best_iou >= iou_threshold and best_track_id is not None:
                new_labels[best_track_id] = info
                used_tracking_ids.add(best_track_id)
            else:
                objects_count += 1
                new_labels[objects_count] = info

        self.labels = new_labels
        return objects_count


# ---------------------------------------------------------------------------
# GroundedSAM2Orchestrator — pure MCP-call orchestration
# ---------------------------------------------------------------------------

class GroundedSAM2Orchestrator:
    """Orchestrates Grounding DINO and SAM 2 via MCP calls.
    No models are loaded in this process."""

    def __init__(
        self,
        gdino_url: str,
        sam2_url: str,
        step: int = 20,
        iou_threshold: float = 0.8,
        box_threshold: float = 0.3,
        text_threshold: float = 0.25,
    ) -> None:
        self._gdino_url = gdino_url
        self._sam2_url = sam2_url
        self.step = step
        self.iou_threshold = iou_threshold
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold

    # ------------------------------------------------------------------
    # MCP call wrappers
    # ------------------------------------------------------------------

    def _gdino_detect(self, image_b64: str, text_prompt: str, box_th: float, txt_th: float) -> list[dict]:
        res = _call_mcp(self._gdino_url, "detect", {
            "image_base64": image_b64,
            "text_prompt": text_prompt,
            "box_threshold": box_th,
            "text_threshold": txt_th,
        })
        return res.get("detections", [])

    def _sam2_segment(self, image_b64: str, boxes: list, labels: list) -> list[dict]:
        res = _call_mcp(self._sam2_url, "segment_image", {
            "image_base64": image_b64,
            "boxes": boxes,
            "labels": labels,
        })
        return res.get("masks", [])

    def _sam2_init_video(self, video_file_id: str) -> tuple[str, int]:
        res = _call_mcp(self._sam2_url, "init_video", {"video_file_id": video_file_id})
        return res["session_id"], res.get("frame_count", 0)

    def _sam2_add_masks(self, session_id: str, frame_idx: int, masks_rle: list[str], object_ids: list[int]) -> None:
        _call_mcp(self._sam2_url, "add_masks", {
            "session_id": session_id,
            "frame_idx": frame_idx,
            "masks_rle": masks_rle,
            "object_ids": object_ids,
        })

    def _sam2_propagate(self, session_id: str, start_frame: int, num_frames: int) -> list[dict]:
        res = _call_mcp(self._sam2_url, "propagate", {
            "session_id": session_id,
            "start_frame": start_frame,
            "num_frames": num_frames,
        })
        return res.get("frames", [])

    def _sam2_reset(self, session_id: str) -> None:
        _call_mcp(self._sam2_url, "reset_video", {"session_id": session_id})

    def _upload_video(self, url: str, video_path: Path) -> str:
        """Upload a video file to a MCP file service and return the file_id."""
        import httpx
        file_base_url = url.rstrip("/").removesuffix("/sse")
        upload_url = f"{file_base_url}/upload?filename={video_path.name}"
        with httpx.Client(verify=False, timeout=300.0) as client:
            resp = client.post(upload_url, content=video_path.read_bytes())
            resp.raise_for_status()
            return resp.json()["file_id"]

    # ------------------------------------------------------------------
    # Single-frame mode (no tracking)
    # ------------------------------------------------------------------

    def parse_frame(
        self,
        frame_idx: int,
        timestamp: float,
        image_b64: str,
        text_prompt: str,
    ) -> dict[str, Any]:
        """Detect + segment a single frame (no video tracking)."""
        from zaiwu.services.common.rle import mask_to_rle, rle_to_mask

        detections = self._gdino_detect(
            image_b64, text_prompt,
            box_th=self.box_threshold, txt_th=self.text_threshold,
        )
        if not detections:
            return {"frame_idx": frame_idx, "timestamp": timestamp, "instances": []}

        boxes = [d["bbox"] for d in detections]
        labels = [d["label"] for d in detections]
        scores = [d["score"] for d in detections]

        seg_results = self._sam2_segment(image_b64, boxes, labels)

        instances: list[dict[str, Any]] = []
        for i, seg in enumerate(seg_results):
            track_id = f"trk_f{frame_idx}_{i}"
            instances.append({
                "mask_ref": f"mask://frame_{frame_idx:05d}/{track_id}",
                "bbox": boxes[i] if i < len(boxes) else [0, 0, 0, 0],
                "track_id": track_id,
                "concept_label": labels[i] if i < len(labels) else "object",
                "segment_kind": _segment_kind(labels[i] if i < len(labels) else "object"),
                "score": scores[i] if i < len(scores) else 0.0,
                "mask_rle": seg.get("mask_rle", ""),
            })
        return {"frame_idx": frame_idx, "timestamp": timestamp, "instances": instances}

    # ------------------------------------------------------------------
    # Video mode — continuous ID
    # ------------------------------------------------------------------

    def parse_video(
        self,
        video_path: str,
        text_prompt: str,
        step: int | None = None,
        iou_threshold: float | None = None,
        box_threshold: float | None = None,
        text_threshold: float | None = None,
    ) -> list[dict[str, Any]]:
        """Run continuous-ID detection + tracking on a full video.

        Returns a list of FrameBatch dicts (one per frame).
        """
        import cv2
        from zaiwu.services.common.rle import mask_to_rle, rle_to_mask

        _step = step or self.step
        _iou = iou_threshold if iou_threshold is not None else self.iou_threshold
        _box_th = box_threshold if box_threshold is not None else self.box_threshold
        _txt_th = text_threshold if text_threshold is not None else self.text_threshold

        vp = Path(video_path).expanduser().resolve()
        if not vp.exists():
            raise FileNotFoundError(f"Video not found: {vp}")

        # Read video metadata locally for frame reading
        cap = cv2.VideoCapture(str(vp))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {vp}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if fps < 1e-6:
            fps = 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        if total_frames == 0:
            return []

        # Upload video to sam2 file service and init video session
        sam2_file_id = self._upload_video(self._sam2_url, vp)
        session_id, reported_count = self._sam2_init_video(sam2_file_id)
        if reported_count > 0:
            total_frames = reported_count
        logger.info("Video session %s: %d frames, fps=%.1f", session_id, total_frames, fps)

        # We need to read key frames locally for base64 encoding
        cap = cv2.VideoCapture(str(vp))

        results: list[dict[str, Any]] = []
        mask_dict = MaskDictionaryModel()
        objects_count = 0
        sam2_masks: dict[int, dict[str, Any]] | None = None

        for window_start in range(0, total_frames, _step):
            window_end = min(window_start + _step, total_frames)

            # --- 1. Read key frame as base64 ---
            cap.set(cv2.CAP_PROP_POS_FRAMES, window_start)
            ok, key_frame = cap.read()
            if not ok:
                for fi in range(window_start, window_end):
                    results.append({
                        "frame_idx": fi + 1, "timestamp": float(fi / fps), "instances": [],
                    })
                continue
            _, buf = cv2.imencode(".jpg", key_frame)
            key_b64 = base64.b64encode(buf).decode("ascii")

            # --- 2. Grounding DINO detect via MCP ---
            detections = self._gdino_detect(key_b64, text_prompt, _box_th, _txt_th)

            if not detections:
                for fi in range(window_start, window_end):
                    results.append({
                        "frame_idx": fi + 1, "timestamp": float(fi / fps), "instances": [],
                    })
                continue

            boxes = [d["bbox"] for d in detections]
            det_labels = [d["label"] for d in detections]
            det_scores = [d["score"] for d in detections]

            # --- 3. SAM 2 segment_image via MCP: boxes → masks ---
            seg_results = self._sam2_segment(key_b64, boxes, det_labels)
            masks_rle = [seg.get("mask_rle", "") for seg in seg_results]
            masks_np = [rle_to_mask(rle) for rle in masks_rle if rle]

            if not masks_np:
                for fi in range(window_start, window_end):
                    results.append({
                        "frame_idx": fi + 1, "timestamp": float(fi / fps), "instances": [],
                    })
                continue

            # --- 4. MaskDictionaryModel: IoU matching + ID assignment ---
            mask_dict.add_new_frame_annotation(masks_np, det_labels, det_scores)

            if sam2_masks is not None:
                objects_count = mask_dict.update_masks(sam2_masks, _iou, objects_count)
            else:
                # First window: assign initial IDs
                new_labels: dict[int, dict[str, Any]] = {}
                for tmp_id, info in mask_dict.labels.items():
                    objects_count += 1
                    new_labels[objects_count] = info
                mask_dict.labels = new_labels

            # --- 5. Reset video predictor, register reconciled masks via MCP ---
            self._sam2_reset(session_id)

            reconciled_rle: list[str] = []
            reconciled_ids: list[int] = []
            for obj_id, info in mask_dict.labels.items():
                reconciled_rle.append(mask_to_rle(info["mask"]))
                reconciled_ids.append(obj_id)

            self._sam2_add_masks(session_id, window_start, reconciled_rle, reconciled_ids)

            # --- 6. Propagate through window via MCP ---
            prop_frames = self._sam2_propagate(session_id, window_start, _step)

            # Index propagated masks by frame_idx
            prop_by_frame: dict[int, list[dict]] = {}
            for pf in prop_frames:
                prop_by_frame[pf["frame_idx"]] = pf.get("masks", [])

            # Build FrameBatch for each frame in window
            for fi in range(window_start, window_end):
                timestamp = float(fi / fps)
                frame_masks = prop_by_frame.get(fi, [])
                instances: list[dict[str, Any]] = []
                for m in frame_masks:
                    obj_id = m.get("object_id", 0)
                    mrle = m.get("mask_rle", "")
                    info = mask_dict.labels.get(obj_id, {})
                    label = info.get("label", "object")
                    score = info.get("score", 0.0)
                    track_id = f"trk_{obj_id}"

                    # Compute bbox from mask
                    bbox = [0.0, 0.0, 0.0, 0.0]
                    if mrle:
                        try:
                            binary = rle_to_mask(mrle)
                            bbox = _mask_to_bbox(binary)
                        except Exception:
                            pass

                    instances.append({
                        "mask_ref": f"mask://frame_{fi + 1:05d}/{track_id}",
                        "bbox": bbox,
                        "track_id": track_id,
                        "concept_label": label,
                        "segment_kind": _segment_kind(label),
                        "score": score,
                        "mask_rle": mrle,
                    })
                results.append({
                    "frame_idx": fi + 1,
                    "timestamp": timestamp,
                    "instances": instances,
                })

            # --- 7. Save last frame masks for next window matching ---
            last_frame = window_end - 1
            last_masks = prop_by_frame.get(last_frame, [])
            sam2_masks = {}
            for m in last_masks:
                obj_id = m.get("object_id", 0)
                mrle = m.get("mask_rle", "")
                if not mrle:
                    continue
                info = mask_dict.labels.get(obj_id, {})
                try:
                    sam2_masks[obj_id] = {
                        "mask": rle_to_mask(mrle),
                        "label": info.get("label", "object"),
                        "score": info.get("score", 0.0),
                    }
                except Exception:
                    pass

        cap.release()
        return results


def _mask_to_bbox(mask: np.ndarray) -> list[float]:
    """Extract bounding box [x1, y1, x2, y2] from a binary mask."""
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return [0.0, 0.0, 0.0, 0.0]
    return [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]


# ---------------------------------------------------------------------------
# MCP server
# ---------------------------------------------------------------------------

def create_mcp_server(
    gdino_url: str = "http://127.0.0.1:19005/sse",
    sam2_url: str = "http://127.0.0.1:19006/sse",
    step: int = 20,
    iou_threshold: float = 0.8,
    box_threshold: float = 0.3,
    text_threshold: float = 0.25,
    port: int | None = None,
    host: str = "127.0.0.1",
    storage_dir: str = "/tmp/zaiwu/files",
    max_upload_mb: int = 500,
    job_state_dir: str = "/tmp/zaiwu/jobs",
    job_poll_interval: float = 1.0,
    job_lease_seconds: float = 30.0,
) -> Any:
    from mcp.server.fastmcp import FastMCP
    from zaiwu.transports.file_service import FileService, register_file_tools, register_http_routes

    orchestrator = GroundedSAM2Orchestrator(
        gdino_url=gdino_url,
        sam2_url=sam2_url,
        step=step,
        iou_threshold=iou_threshold,
        box_threshold=box_threshold,
        text_threshold=text_threshold,
    )
    file_svc = FileService(storage_dir, max_upload_mb)
    queue_runtime: QueuedServiceRuntime | None = None

    kwargs: dict[str, Any] = {}
    if port is not None:
        kwargs["port"] = port
        kwargs["host"] = host

    mcp = FastMCP("grounded-sam2", **kwargs)
    http_url = f"http://{host}:{port}" if port is not None else None
    if port is not None:
        register_http_routes(mcp, file_svc)
    register_file_tools(mcp, file_svc, http_url)

    @mcp.tool()
    def gsam2_info() -> dict[str, Any]:
        """Return Grounded SAM 2 configuration and upstream service URLs."""
        payload = {
            "gdino_url": gdino_url,
            "sam2_url": sam2_url,
            "step": orchestrator.step,
            "iou_threshold": orchestrator.iou_threshold,
            "box_threshold": orchestrator.box_threshold,
            "text_threshold": orchestrator.text_threshold,
        }
        if queue_runtime is not None:
            payload["jobs"] = queue_runtime.worker_status()
        return payload

    @mcp.tool()
    def gsam2_parse_video(
        video_file_id: str,
        text_prompt: str,
        step: int = 20,
        iou_threshold: float = 0.8,
        box_threshold: float = 0.3,
        text_threshold: float = 0.25,
    ) -> dict[str, Any]:
        """Run continuous-ID detection + tracking on a full video.

        Upload the video via the file service first, then pass the file_id.

        Orchestrates Grounding DINO (detection every *step* frames) and SAM 2
        (segmentation + temporal propagation) via MCP calls.  IoU matching
        ensures objects maintain consistent track IDs across windows.

        Args:
            video_file_id: file_id of the uploaded video.
            text_prompt: Dot-separated labels, e.g. ``"cup. bottle. person."``.
            step: Re-detect every N frames.
            iou_threshold: IoU threshold for matching existing tracks.
            box_threshold: Grounding DINO box confidence threshold.
            text_threshold: Grounding DINO text confidence threshold.

        Returns:
            ``{frame_count: int, frames: [FrameBatch, ...]}``.
        """
        video_path = str(file_svc.resolve(video_file_id))
        frames = orchestrator.parse_video(
            video_path=video_path,
            text_prompt=text_prompt,
            step=step,
            iou_threshold=iou_threshold,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
        )
        return {
            "video_file_id": video_file_id,
            "frame_count": len(frames),
            "frames": frames,
        }

    @mcp.tool()
    def gsam2_parse_frame(
        frame_idx: int,
        timestamp: float,
        image_base64: str,
        text_prompt: str,
    ) -> dict[str, Any]:
        """Detect + segment objects in a single frame (no temporal tracking).

        Args:
            frame_idx: Frame index.
            timestamp: Frame timestamp in seconds.
            image_base64: Base-64 JPEG/PNG image.
            text_prompt: Dot-separated labels.

        Returns:
            FrameBatch dict with mask_rle per instance.
        """
        return orchestrator.parse_frame(frame_idx, timestamp, image_base64, text_prompt)

    queue_runtime = QueuedServiceRuntime(
        service_id="services.grounding_dino_sam2",
        jobs=JobManager(state_dir=job_state_dir),
        operations={
            "gsam2_parse_video": gsam2_parse_video,
            "gsam2_parse_frame": gsam2_parse_frame,
        },
        job_poll_interval=job_poll_interval,
        job_lease_seconds=job_lease_seconds,
    )

    return mcp


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    _pre = argparse.ArgumentParser(add_help=False)
    _pre.add_argument("--config", default=None)
    _pre_args, _ = _pre.parse_known_args()
    from zaiwu.services.common.config import load_service_config
    _cfg = load_service_config(_pre_args.config, "grounding_dino_sam2")

    parser = argparse.ArgumentParser(description="Grounding DINO + SAM2 MCP server.")
    parser.add_argument("--config", default=None, metavar="FILE")
    parser.add_argument("--gdino-url", type=str, default="http://127.0.0.1:19005/sse",
                        help="SSE URL of the grounding_dino MCP service.")
    parser.add_argument("--sam2-url", type=str, default="http://127.0.0.1:19006/sse",
                        help="SSE URL of the sam2 MCP service.")
    parser.add_argument("--step", type=int, default=20)
    parser.add_argument("--iou-threshold", type=float, default=0.8)
    parser.add_argument("--box-threshold", type=float, default=0.3)
    parser.add_argument("--text-threshold", type=float, default=0.25)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--storage-dir", type=str, default="/tmp/zaiwu/files")
    parser.add_argument("--max-upload-mb", type=int, default=500)
    if _cfg:
        parser.set_defaults(**_cfg)
    args, _ = parser.parse_known_args()
    return args


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    mcp_server = create_mcp_server(
        gdino_url=args.gdino_url,
        sam2_url=args.sam2_url,
        step=args.step,
        iou_threshold=args.iou_threshold,
        box_threshold=args.box_threshold,
        text_threshold=args.text_threshold,
        port=args.port,
        host=args.host,
        storage_dir=args.storage_dir,
        max_upload_mb=args.max_upload_mb,
        job_state_dir=getattr(args, "job_state_dir", "/tmp/zaiwu/jobs"),
        job_poll_interval=float(getattr(args, "job_poll_interval", 1.0)),
        job_lease_seconds=float(getattr(args, "job_lease_seconds", 30.0)),
    )
    if args.port is not None:
        mcp_server.run(transport="sse")
    else:
        mcp_server.run(transport="stdio")


if __name__ == "__main__":
    main()
