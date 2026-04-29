import os
import shutil
import unittest
import uuid
from unittest import mock


class FaceTrackingPrescreenSceneDetectionTests(unittest.TestCase):
    def make_tempdir(self):
        base_dir = os.path.abspath(".tmp_test")
        os.makedirs(base_dir, exist_ok=True)
        tmpdir = os.path.join(base_dir, f"face_tracking_prescreen_scene_{uuid.uuid4().hex}")
        os.makedirs(tmpdir)
        self.addCleanup(shutil.rmtree, tmpdir, True)
        return tmpdir

    def test_build_scene_sample_id_uses_expected_suffix_format(self):
        from face_tracking_prescreen.scene_detection import build_scene_sample_id

        self.assertEqual(build_scene_sample_id("demo", 1), "demo__scene001")
        self.assertEqual(build_scene_sample_id("demo", 12), "demo__scene012")

    def test_expand_source_samples_to_scene_samples_keeps_valid_scenes(self):
        from face_tracking_prescreen.scene_detection import expand_source_samples_to_scene_samples

        tmpdir = self.make_tempdir()
        input_video = os.path.join(tmpdir, "demo.mp4")
        with open(input_video, "wb") as handle:
            handle.write(b"video")

        source_samples = [{"input": input_video, "sample_id": "demo"}]
        detect_result = {
            "source_path": os.path.abspath(input_video),
            "source_fps": 30.0,
            "scenes": [
                {
                    "scene_index": 1,
                    "scene_start_frame": 0,
                    "scene_end_frame": 149,
                    "scene_start_seconds": 0.0,
                    "scene_end_seconds": 5.0,
                    "scene_duration_seconds": 5.0,
                },
                {
                    "scene_index": 2,
                    "scene_start_frame": 150,
                    "scene_end_frame": 329,
                    "scene_start_seconds": 5.0,
                    "scene_end_seconds": 11.0,
                    "scene_duration_seconds": 6.0,
                },
            ],
        }

        with mock.patch(
            "face_tracking_prescreen.scene_detection.detect_scenes_for_video",
            return_value=detect_result,
        ) as detect_mock:
            result = expand_source_samples_to_scene_samples(
                source_samples,
                min_scene_duration_seconds=5.0,
            )

        detect_mock.assert_called_once_with(os.path.abspath(input_video))
        self.assertEqual(
            result["scene_samples"],
            [
                {
                    "input": os.path.abspath(input_video),
                    "sample_id": "demo__scene001",
                    "source_sample_id": "demo",
                    "scene_index": 1,
                    "scene_start_frame": 0,
                    "scene_end_frame": 149,
                    "scene_start_seconds": 0.0,
                    "scene_end_seconds": 5.0,
                    "scene_duration_seconds": 5.0,
                },
                {
                    "input": os.path.abspath(input_video),
                    "sample_id": "demo__scene002",
                    "source_sample_id": "demo",
                    "scene_index": 2,
                    "scene_start_frame": 150,
                    "scene_end_frame": 329,
                    "scene_start_seconds": 5.0,
                    "scene_end_seconds": 11.0,
                    "scene_duration_seconds": 6.0,
                },
            ],
        )
        self.assertEqual(result["dropped_scenes"], [])
        self.assertEqual(result["failed_sources"], [])
        self.assertEqual(result["source_video_count_total"], 1)
        self.assertEqual(result["source_video_count_failed_preprocess"], 0)
        self.assertEqual(result["scene_count_total"], 2)
        self.assertEqual(result["scene_count_processed"], 2)
        self.assertEqual(result["scene_count_dropped"], 0)

    def test_expand_source_samples_to_scene_samples_drops_short_scene_with_reason(self):
        from face_tracking_prescreen.scene_detection import expand_source_samples_to_scene_samples

        tmpdir = self.make_tempdir()
        input_video = os.path.join(tmpdir, "demo.mp4")
        with open(input_video, "wb") as handle:
            handle.write(b"video")

        source_samples = [{"input": input_video, "sample_id": "demo"}]
        detect_result = {
            "source_path": os.path.abspath(input_video),
            "source_fps": 24.0,
            "scenes": [
                {
                    "scene_index": 1,
                    "scene_start_frame": 0,
                    "scene_end_frame": 95,
                    "scene_start_seconds": 0.0,
                    "scene_end_seconds": 4.0,
                    "scene_duration_seconds": 4.0,
                }
            ],
        }

        with mock.patch(
            "face_tracking_prescreen.scene_detection.detect_scenes_for_video",
            return_value=detect_result,
        ):
            result = expand_source_samples_to_scene_samples(
                source_samples,
                min_scene_duration_seconds=5.0,
            )

        self.assertEqual(result["scene_samples"], [])
        self.assertEqual(
            result["dropped_scenes"],
            [
                {
                    "input": os.path.abspath(input_video),
                    "sample_id": "demo__scene001",
                    "source_sample_id": "demo",
                    "scene_index": 1,
                    "scene_start_frame": 0,
                    "scene_end_frame": 95,
                    "scene_start_seconds": 0.0,
                    "scene_end_seconds": 4.0,
                    "scene_duration_seconds": 4.0,
                    "reason": "shorter_than_min_scene_duration",
                }
            ],
        )
        self.assertEqual(result["failed_sources"], [])
        self.assertEqual(result["scene_count_total"], 1)
        self.assertEqual(result["scene_count_processed"], 0)
        self.assertEqual(result["scene_count_dropped"], 1)

    def test_expand_source_samples_to_scene_samples_records_failed_sources(self):
        from face_tracking_prescreen.scene_detection import expand_source_samples_to_scene_samples

        tmpdir = self.make_tempdir()
        input_video = os.path.join(tmpdir, "demo.mp4")
        with open(input_video, "wb") as handle:
            handle.write(b"video")

        source_samples = [{"input": input_video, "sample_id": "demo"}]

        with mock.patch(
            "face_tracking_prescreen.scene_detection.detect_scenes_for_video",
            side_effect=RuntimeError("detector boom"),
        ):
            result = expand_source_samples_to_scene_samples(
                source_samples,
                min_scene_duration_seconds=5.0,
            )

        self.assertEqual(result["scene_samples"], [])
        self.assertEqual(result["dropped_scenes"], [])
        self.assertEqual(
            result["failed_sources"],
            [
                {
                    "source_path": os.path.abspath(input_video),
                    "source_sample_id": "demo",
                    "reason": "scene_detection_failed",
                    "error": "detector boom",
                }
            ],
        )
        self.assertEqual(result["source_video_count_total"], 1)
        self.assertEqual(result["source_video_count_failed_preprocess"], 1)
        self.assertEqual(result["scene_count_total"], 0)
        self.assertEqual(result["scene_count_processed"], 0)
        self.assertEqual(result["scene_count_dropped"], 0)


if __name__ == "__main__":
    unittest.main()
