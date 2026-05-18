import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from zaiwu.services.wildgs_slam.server import (
    _export_depth_maps_for_frames,
    _expected_export_frames,
    _extract_frames,
    _resample_pose_records,
    _validate_contiguous_depth_files,
    _validate_pose_jsonl_frames,
    _video_npz_pose_records,
    _write_pose_records_jsonl,
    _write_runtime_config,
)


class WildGSDenseExportTests(unittest.TestCase):
    def test_depth_and_pose_can_be_resampled_to_every_frame(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "run"
            run_dir.mkdir()
            video_npz = run_dir / "video.npz"

            poses = np.repeat(np.eye(4, dtype=np.float32)[None, ...], 3, axis=0)
            poses[1, 0, 3] = 5.0
            poses[2, 0, 3] = 10.0
            depths = np.stack(
                [
                    np.full((2, 3), 1.0, dtype=np.float32),
                    np.full((2, 3), 6.0, dtype=np.float32),
                    np.full((2, 3), 11.0, dtype=np.float32),
                ],
                axis=0,
            )
            np.savez(
                video_npz,
                poses=poses,
                depths=depths,
                timestamps=np.array([0, 5, 10], dtype=np.float32),
            )

            intrinsics = {"fx": 10, "fy": 10, "cx": 1, "cy": 1, "width": 3, "height": 2}
            key_records = _video_npz_pose_records(video_npz, intrinsics, fps=10.0)
            dense_records, pose_meta = _resample_pose_records(
                key_records,
                frame_count=11,
                fps=10.0,
                intrinsics=intrinsics,
                pose_export_stride=1,
            )
            jsonl_path = run_dir / "camera_poses.jsonl"
            _write_pose_records_jsonl(dense_records, jsonl_path)

            depth_dir, depth_meta = _export_depth_maps_for_frames(
                run_dir,
                video_npz,
                run_dir / "depth_maps",
                frame_count=11,
                depth_export_stride=1,
            )

            self.assertEqual(len(dense_records), 11)
            self.assertEqual(pose_meta["failed_pose_frames"], [])
            self.assertEqual(pose_meta["pose_interpolated_frames"], [1, 2, 3, 4, 6, 7, 8, 9])
            self.assertEqual(depth_meta["depth_frame_count"], 11)
            self.assertEqual(depth_meta["failed_depth_frames"], [])
            self.assertEqual(sorted(p.name for p in Path(depth_dir).glob("*.npy")), [f"{i:05d}.npy" for i in range(11)])

            lines = [json.loads(line) for line in jsonl_path.read_text().splitlines()]
            self.assertEqual([rec["frame"] for rec in lines], list(range(11)))
            self.assertAlmostEqual(float(np.load(Path(depth_dir) / "00003.npy")[0, 0]), 4.0)
            self.assertEqual(lines[3]["source"], "wildgs_interpolated")


    def test_runtime_config_records_metric3d_repo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = _write_runtime_config(
                base_config_path="",
                input_folder=str(root / "input"),
                output_dir=str(root / "output"),
                intrinsics={"H": 4, "W": 6, "fx": 4.8, "fy": 4.8, "cx": 3.0, "cy": 2.0},
                droid_pretrained="/models/wildgs-slam/droid.pth",
                metric3d_repo_dir="/models/metric3d",
                metric3d_depth_model="metric3d_vit_large",
            )

            text = Path(cfg_path).read_text(encoding="utf-8")
            self.assertIn("metric3d_repo_dir: /models/metric3d", text)
            self.assertIn("metric3d_hub: /models/metric3d", text)
            self.assertIn("depth: metric3d_vit_large", text)

    def _require_cv2(self):
        try:
            return __import__("cv2")
        except ModuleNotFoundError as exc:
            self.skipTest(f"OpenCV is not installed in this Python environment: {exc}")

    def test_extract_every_input_frame_ignores_fps_override(self) -> None:
        cv2 = self._require_cv2()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video_path = root / "input.mp4"
            writer = cv2.VideoWriter(
                str(video_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                30.0,
                (4, 4),
            )
            for i in range(7):
                writer.write(np.full((4, 4, 3), i * 20, dtype=np.uint8))
            writer.release()

            count, height, width, metadata = _extract_frames(
                str(video_path),
                str(root / "frames"),
                fps=15.0,
                frame_stride=3,
                extract_every_input_frame=True,
            )

            self.assertEqual(count, 7)
            self.assertEqual((height, width), (4, 4))
            self.assertEqual(metadata["source_video_frame_count"], 7)
            self.assertEqual(metadata["slam_input_frame_count"], 7)
            self.assertEqual(metadata["frame_stride"], 1)
            self.assertIsNone(metadata["fps_override"])
            self.assertEqual(metadata["source_to_slam_frame_map"], {str(i): i for i in range(7)})
            self.assertEqual(
                sorted((root / "frames" / "rgb").glob("*.png")),
                [root / "frames" / "rgb" / f"frame{i:06d}.png" for i in range(7)],
            )

    def test_frame_stride_metadata_maps_source_to_slam_frames(self) -> None:
        cv2 = self._require_cv2()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video_path = root / "input.mp4"
            writer = cv2.VideoWriter(
                str(video_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                30.0,
                (4, 4),
            )
            for i in range(8):
                writer.write(np.full((4, 4, 3), i * 20, dtype=np.uint8))
            writer.release()

            count, _, _, metadata = _extract_frames(
                str(video_path),
                str(root / "frames"),
                fps=None,
                frame_stride=2,
                extract_every_input_frame=False,
            )

            self.assertEqual(count, 4)
            self.assertEqual(metadata["source_video_frame_count"], 8)
            self.assertEqual(metadata["slam_input_frame_count"], 4)
            self.assertEqual(metadata["frame_stride"], 2)
            self.assertEqual(metadata["source_to_slam_frame_map"], {"0": 0, "2": 1, "4": 2, "6": 3})

    def test_strict_validators_report_missing_dense_frames(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            depth_dir = root / "depth_maps"
            depth_dir.mkdir()
            np.save(depth_dir / "00000.npy", np.ones((1, 1), dtype=np.float32))
            np.save(depth_dir / "00002.npy", np.ones((1, 1), dtype=np.float32))
            expected = _expected_export_frames(3, 1)
            self.assertEqual(expected, [0, 1, 2])
            self.assertEqual(_validate_contiguous_depth_files(depth_dir, expected), [1])

            jsonl_path = root / "camera_poses.jsonl"
            records = [
                {"frame": 0, "T_world_from_cam": np.eye(4).tolist(), "intrinsics": {}},
                {"frame": 2, "T_world_from_cam": np.eye(4).tolist(), "intrinsics": {}},
            ]
            _write_pose_records_jsonl(records, jsonl_path)
            line_count, missing, unexpected = _validate_pose_jsonl_frames(jsonl_path, expected)
            self.assertEqual(line_count, 2)
            self.assertEqual(missing, [1])
            self.assertEqual(unexpected, [])


if __name__ == "__main__":
    unittest.main()
