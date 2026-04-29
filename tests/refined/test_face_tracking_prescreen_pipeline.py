import json
import os
import shutil
import unittest
import uuid
from unittest import mock

import numpy as np


class FaceTrackingPrescreenPipelineTests(unittest.TestCase):
    def make_tempdir(self):
        base_dir = os.path.abspath(".tmp_test")
        os.makedirs(base_dir, exist_ok=True)
        tmpdir = os.path.join(base_dir, f"face_tracking_prescreen_pipeline_{uuid.uuid4().hex}")
        os.makedirs(tmpdir)
        self.addCleanup(shutil.rmtree, tmpdir, True)
        return tmpdir

    def test_build_face_clip_id_preserves_current_format(self):
        from face_tracking_prescreen.pipeline import build_face_clip_id

        self.assertEqual(
            build_face_clip_id("abc123", face_track_index=1, segment_index=1),
            "abc123_face01_seg001",
        )

    def test_extract_face_track_segments_keeps_continuous_track(self):
        from face_tracking_prescreen.pipeline import extract_face_track_segments

        detections_by_frame = [
            [{"bbox": [10.0, 10.0, 30.0, 30.0], "score": 0.95}],
            [{"bbox": [12.0, 10.0, 32.0, 30.0], "score": 0.96}],
            [{"bbox": [14.0, 10.0, 34.0, 30.0], "score": 0.97}],
        ]

        result = extract_face_track_segments(
            detections_by_frame,
            fps=2.0,
            min_clip_seconds=1.0,
        )

        self.assertEqual(result.dropped_segments, [])
        self.assertEqual(len(result.kept_segments), 1)
        self.assertEqual(result.kept_segments[0].face_track_index, 1)
        self.assertEqual(result.kept_segments[0].start_frame, 0)
        self.assertEqual(result.kept_segments[0].end_frame, 2)
        self.assertEqual(
            [record.frame_index_in_source for record in result.kept_segments[0].records],
            [0, 1, 2],
        )

    def test_extract_face_track_segments_drops_short_track(self):
        from face_tracking_prescreen.pipeline import extract_face_track_segments

        detections_by_frame = [
            [{"bbox": [5.0, 5.0, 25.0, 25.0], "score": 0.9}],
            [],
        ]

        result = extract_face_track_segments(
            detections_by_frame,
            fps=2.0,
            min_clip_seconds=1.0,
        )

        self.assertEqual(result.kept_segments, [])
        self.assertEqual(len(result.dropped_segments), 1)
        self.assertEqual(result.dropped_segments[0]["reason"], "shorter_than_min_duration")
        self.assertEqual(result.dropped_segments[0]["frame_count"], 1)

    def test_extract_face_clips_from_video_writes_clip_package_and_returns_summary(self):
        from face_tracking_prescreen.face_backend import FaceDetection
        from face_tracking_prescreen.pipeline import extract_face_clips_from_video

        tmpdir = self.make_tempdir()
        input_video = os.path.join(tmpdir, "input.mp4")
        output_root = os.path.join(tmpdir, "output")
        with open(input_video, "wb") as handle:
            handle.write(b"video")

        frames = [
            np.full((12, 12, 3), fill_value=25, dtype=np.uint8),
            np.full((12, 12, 3), fill_value=50, dtype=np.uint8),
            np.full((12, 12, 3), fill_value=75, dtype=np.uint8),
        ]
        detections_by_sample = {
            0: [FaceDetection(bbox=(1.0, 1.0, 10.0, 10.0), score=0.95)],
            1: [FaceDetection(bbox=(1.5, 1.0, 10.5, 10.0), score=0.96)],
            2: [FaceDetection(bbox=(2.0, 1.0, 11.0, 10.0), score=0.97)],
        }

        class FakeBackend:
            def detect(self, frame):
                return detections_by_sample[int(frame[0, 0, 0] / 25) - 1]

        class FakeCapture:
            def __init__(self, capture_frames):
                self._frames = [frame.copy() for frame in capture_frames]
                self._index = 0

            def isOpened(self):
                return True

            def read(self):
                if self._index >= len(self._frames):
                    return False, None
                frame = self._frames[self._index]
                self._index += 1
                return True, frame.copy()

            def get(self, prop_id):
                if prop_id == 5:
                    return 2.0
                if prop_id == 7:
                    return float(len(self._frames))
                return 0.0

            def release(self):
                return None

        def fake_write_mp4(path, clip_frames, fps):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as handle:
                handle.write(f"frames={len(clip_frames)},fps={fps}".encode("ascii"))

        def fake_write_json(path, payload, *, indent=2):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=indent)
                handle.write("\n")

        with mock.patch("face_tracking_prescreen.pipeline.cv2.VideoCapture", return_value=FakeCapture(frames)):
            with mock.patch("face_tracking_prescreen.pipeline.write_mp4", side_effect=fake_write_mp4):
                with mock.patch("face_tracking_prescreen.pipeline.write_json", side_effect=fake_write_json):
                    result = extract_face_clips_from_video(
                        input_video=input_video,
                        output_root=output_root,
                        sample_uuid="abc123",
                        face_backend=FakeBackend(),
                        sample_id="input",
                        min_clip_seconds=1.0,
                    )

        expected_clip_dir = os.path.join(output_root, "clips", "abc123_face01_seg001")
        self.assertEqual(result["clip_dirs"], [expected_clip_dir])
        self.assertEqual(
            result["summary_item"],
            {
                "sample_uuid": "abc123",
                "source_path": os.path.abspath(input_video),
                "status": "completed",
                "kept_clip_count": 1,
                "clip_ids": ["abc123_face01_seg001"],
                "dropped_segment_count": 0,
                "drop_reasons": [],
                "dropped_segments": [],
            },
        )

        self.assertTrue(os.path.isfile(os.path.join(expected_clip_dir, "clip.mp4")))
        self.assertTrue(os.path.isfile(os.path.join(expected_clip_dir, "track.json")))
        self.assertTrue(os.path.isfile(os.path.join(expected_clip_dir, "meta.json")))

        with open(os.path.join(expected_clip_dir, "track.json"), "r", encoding="utf-8") as handle:
            track_payload = json.load(handle)
        self.assertEqual(track_payload["clip_id"], "abc123_face01_seg001")
        self.assertEqual(track_payload["sample_uuid"], "abc123")
        self.assertEqual([item["frame_index_in_source"] for item in track_payload["records"]], [0, 1, 2])

        with open(os.path.join(expected_clip_dir, "meta.json"), "r", encoding="utf-8") as handle:
            meta_payload = json.load(handle)
        self.assertEqual(meta_payload["clip_id"], "abc123_face01_seg001")
        self.assertEqual(meta_payload["sample_uuid"], "abc123")
        self.assertEqual(meta_payload["source_path"], os.path.abspath(input_video))


if __name__ == "__main__":
    unittest.main()
