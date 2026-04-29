import json
import os
import shutil
import unittest
import uuid


class FaceTrackingPrescreenIoUtilsTests(unittest.TestCase):
    def make_tempdir(self):
        base_dir = os.path.abspath(".tmp_test")
        os.makedirs(base_dir, exist_ok=True)
        tmpdir = os.path.join(base_dir, f"face_tracking_prescreen_io_{uuid.uuid4().hex}")
        os.makedirs(tmpdir)
        self.addCleanup(shutil.rmtree, tmpdir, True)
        return tmpdir

    def test_resolve_or_create_sample_uuid_reuses_existing_source_path_and_writes_map(self):
        from face_tracking_prescreen.io_utils import (
            SOURCE_UUID_MAP_FILENAME,
            resolve_or_create_sample_uuid,
        )

        tmpdir = self.make_tempdir()
        source_path = os.path.join(tmpdir, "nested", "..", "clip.mp4")

        first_uuid = resolve_or_create_sample_uuid(
            tmpdir,
            source_path,
            sample_id="clip",
            working_output_dir=os.path.join(tmpdir, "work-a"),
        )
        second_uuid = resolve_or_create_sample_uuid(
            tmpdir,
            os.path.abspath(source_path),
            sample_id="clip-updated",
            working_output_dir=os.path.join(tmpdir, "work-b"),
        )

        self.assertEqual(first_uuid, second_uuid)

        map_path = os.path.join(tmpdir, SOURCE_UUID_MAP_FILENAME)
        with open(map_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)

        self.assertEqual(
            payload,
            {
                "items": [
                    {
                        "sample_uuid": first_uuid,
                        "sample_id": "clip-updated",
                        "source_path": os.path.abspath(source_path),
                        "working_output_dir": os.path.join(tmpdir, "work-b"),
                    }
                ]
            },
        )

    def test_resolve_or_create_sample_uuid_keeps_distinct_entries_for_same_source_path_with_different_scene_sample_ids(self):
        from face_tracking_prescreen.io_utils import (
            SOURCE_UUID_MAP_FILENAME,
            resolve_or_create_sample_uuid,
        )

        tmpdir = self.make_tempdir()
        source_path = os.path.join(tmpdir, "clip.mp4")

        first_uuid = resolve_or_create_sample_uuid(
            tmpdir,
            source_path,
            sample_id="clip__scene001",
            working_output_dir="",
        )
        second_uuid = resolve_or_create_sample_uuid(
            tmpdir,
            source_path,
            sample_id="clip__scene002",
            working_output_dir="",
        )
        repeated_first_uuid = resolve_or_create_sample_uuid(
            tmpdir,
            source_path,
            sample_id="clip__scene001",
            working_output_dir="",
        )

        self.assertEqual(first_uuid, repeated_first_uuid)
        self.assertNotEqual(first_uuid, second_uuid)

        map_path = os.path.join(tmpdir, SOURCE_UUID_MAP_FILENAME)
        with open(map_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)

        self.assertEqual(len(payload["items"]), 2)
        self.assertEqual(
            payload["items"],
            [
                {
                    "sample_uuid": first_uuid,
                    "sample_id": "clip__scene001",
                    "source_path": os.path.abspath(source_path),
                    "working_output_dir": "",
                },
                {
                    "sample_uuid": second_uuid,
                    "sample_id": "clip__scene002",
                    "source_path": os.path.abspath(source_path),
                    "working_output_dir": "",
                },
            ],
        )

    def test_read_json_dict_returns_empty_dict_for_missing_file(self):
        from face_tracking_prescreen.io_utils import read_json_dict

        tmpdir = self.make_tempdir()
        missing_path = os.path.join(tmpdir, "missing.json")

        self.assertEqual(read_json_dict(missing_path), {})

    def test_read_json_dict_returns_empty_dict_for_malformed_json(self):
        from face_tracking_prescreen.io_utils import read_json_dict

        tmpdir = self.make_tempdir()
        broken_path = os.path.join(tmpdir, "broken.json")
        with open(broken_path, "w", encoding="utf-8") as handle:
            handle.write("{not-json")

        self.assertEqual(read_json_dict(broken_path), {})

    def test_update_face_clip_batch_summary_replaces_matching_source_item_and_recomputes_totals(self):
        from face_tracking_prescreen.io_utils import (
            update_face_clip_batch_summary,
            write_json,
        )

        tmpdir = self.make_tempdir()
        input_video = os.path.join(tmpdir, "batch_input.jsonl")
        with open(input_video, "w", encoding="utf-8") as handle:
            handle.write("")

        source_a = os.path.abspath(os.path.join(tmpdir, "a.mp4"))
        source_b = os.path.abspath(os.path.join(tmpdir, "b.mp4"))
        summary_path = os.path.join(tmpdir, "batch_summary.json")
        write_json(
            summary_path,
            {
                "input_dir": tmpdir,
                "output_dir": os.path.abspath(tmpdir),
                "items": [
                    {
                        "sample_uuid": "uuid-a",
                        "source_path": source_a,
                        "status": "failed",
                        "kept_clip_count": 1,
                        "dropped_segment_count": 4,
                    },
                    {
                        "sample_uuid": "uuid-b",
                        "source_path": source_b,
                        "status": "completed_no_clips",
                        "kept_clip_count": 0,
                        "dropped_segment_count": 2,
                    },
                ],
                "video_count_total": 2,
                "video_count_completed": 1,
                "video_count_failed": 1,
                "clip_count_kept": 1,
                "clip_count_dropped": 6,
            },
        )

        update_face_clip_batch_summary(
            tmpdir,
            input_video=input_video,
            item={
                "sample_uuid": "uuid-c",
                "source_path": source_a,
                "status": "completed",
                "kept_clip_count": 3,
                "dropped_segment_count": 1,
            },
        )

        with open(summary_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)

        self.assertEqual(
            payload,
            {
                "input_dir": tmpdir,
                "output_dir": os.path.abspath(tmpdir),
                "items": [
                    {
                        "sample_uuid": "uuid-c",
                        "source_path": source_a,
                        "status": "completed",
                        "kept_clip_count": 3,
                        "dropped_segment_count": 1,
                    },
                    {
                        "sample_uuid": "uuid-b",
                        "source_path": source_b,
                        "status": "completed_no_clips",
                        "kept_clip_count": 0,
                        "dropped_segment_count": 2,
                    },
                ],
                "video_count_total": 2,
                "video_count_completed": 2,
                "video_count_failed": 0,
                "clip_count_kept": 3,
                "clip_count_dropped": 3,
            },
        )

    def test_update_face_clip_batch_summary_replaces_matching_sample_uuid(self):
        from face_tracking_prescreen.io_utils import (
            update_face_clip_batch_summary,
            write_json,
        )

        tmpdir = self.make_tempdir()
        input_video = os.path.join(tmpdir, "batch_input.jsonl")
        with open(input_video, "w", encoding="utf-8") as handle:
            handle.write("")

        source_a = os.path.abspath(os.path.join(tmpdir, "a.mp4"))
        source_b = os.path.abspath(os.path.join(tmpdir, "b.mp4"))
        source_c = os.path.abspath(os.path.join(tmpdir, "c.mp4"))
        summary_path = os.path.join(tmpdir, "batch_summary.json")
        write_json(
            summary_path,
            {
                "input_dir": tmpdir,
                "output_dir": os.path.abspath(tmpdir),
                "items": [
                    {
                        "sample_uuid": "uuid-a",
                        "source_path": source_a,
                        "status": "completed",
                        "kept_clip_count": 1,
                        "dropped_segment_count": 0,
                    },
                    {
                        "sample_uuid": "uuid-b",
                        "source_path": source_b,
                        "status": "failed",
                        "kept_clip_count": 0,
                        "dropped_segment_count": 2,
                    },
                ],
                "video_count_total": 2,
                "video_count_completed": 1,
                "video_count_failed": 1,
                "clip_count_kept": 1,
                "clip_count_dropped": 2,
            },
        )

        update_face_clip_batch_summary(
            tmpdir,
            input_video=input_video,
            item={
                "sample_uuid": "uuid-b",
                "source_path": source_c,
                "status": "completed_no_clips",
                "kept_clip_count": 0,
                "dropped_segment_count": 1,
            },
        )

        with open(summary_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)

        self.assertEqual(
            payload,
            {
                "input_dir": tmpdir,
                "output_dir": os.path.abspath(tmpdir),
                "items": [
                    {
                        "sample_uuid": "uuid-a",
                        "source_path": source_a,
                        "status": "completed",
                        "kept_clip_count": 1,
                        "dropped_segment_count": 0,
                    },
                    {
                        "sample_uuid": "uuid-b",
                        "source_path": source_c,
                        "status": "completed_no_clips",
                        "kept_clip_count": 0,
                        "dropped_segment_count": 1,
                    },
                ],
                "video_count_total": 2,
                "video_count_completed": 2,
                "video_count_failed": 0,
                "clip_count_kept": 1,
                "clip_count_dropped": 1,
            },
        )

    def test_update_face_clip_batch_summary_collapses_stale_rows_matching_both_identifiers(self):
        from face_tracking_prescreen.io_utils import (
            update_face_clip_batch_summary,
            write_json,
        )

        tmpdir = self.make_tempdir()
        input_video = os.path.join(tmpdir, "batch_input.jsonl")
        with open(input_video, "w", encoding="utf-8") as handle:
            handle.write("")

        source_a = os.path.abspath(os.path.join(tmpdir, "a.mp4"))
        source_b = os.path.abspath(os.path.join(tmpdir, "b.mp4"))
        source_c = os.path.abspath(os.path.join(tmpdir, "c.mp4"))
        source_d = os.path.abspath(os.path.join(tmpdir, "d.mp4"))
        summary_path = os.path.join(tmpdir, "batch_summary.json")
        write_json(
            summary_path,
            {
                "input_dir": tmpdir,
                "output_dir": os.path.abspath(tmpdir),
                "items": [
                    {
                        "sample_uuid": "uuid-stale-source",
                        "source_path": source_a,
                        "status": "failed",
                        "kept_clip_count": 0,
                        "dropped_segment_count": 4,
                    },
                    {
                        "sample_uuid": "uuid-target",
                        "source_path": source_b,
                        "status": "failed",
                        "kept_clip_count": 1,
                        "dropped_segment_count": 2,
                    },
                    {
                        "sample_uuid": "uuid-keep",
                        "source_path": source_d,
                        "status": "completed",
                        "kept_clip_count": 5,
                        "dropped_segment_count": 0,
                    },
                ],
                "video_count_total": 3,
                "video_count_completed": 1,
                "video_count_failed": 2,
                "clip_count_kept": 6,
                "clip_count_dropped": 6,
            },
        )

        update_face_clip_batch_summary(
            tmpdir,
            input_video=input_video,
            item={
                "sample_uuid": "uuid-target",
                "source_path": source_a,
                "status": "completed_no_clips",
                "kept_clip_count": 0,
                "dropped_segment_count": 1,
            },
        )

        with open(summary_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)

        self.assertEqual(
            payload,
            {
                "input_dir": tmpdir,
                "output_dir": os.path.abspath(tmpdir),
                "items": [
                    {
                        "sample_uuid": "uuid-target",
                        "source_path": source_a,
                        "status": "completed_no_clips",
                        "kept_clip_count": 0,
                        "dropped_segment_count": 1,
                    },
                    {
                        "sample_uuid": "uuid-keep",
                        "source_path": source_d,
                        "status": "completed",
                        "kept_clip_count": 5,
                        "dropped_segment_count": 0,
                    },
                ],
                "video_count_total": 2,
                "video_count_completed": 2,
                "video_count_failed": 0,
                "clip_count_kept": 5,
                "clip_count_dropped": 1,
            },
        )

    def test_rewrite_batch_summary_from_items_adds_scene_preprocess_metadata_without_changing_items_contract(self):
        from face_tracking_prescreen.io_utils import rewrite_batch_summary_from_items

        tmpdir = self.make_tempdir()
        output_root = os.path.join(tmpdir, "output")
        input_root = os.path.join(tmpdir, "inputs")
        os.makedirs(output_root, exist_ok=True)
        os.makedirs(input_root, exist_ok=True)

        source_a = os.path.join(input_root, "a.mp4")
        source_b = os.path.join(input_root, "nested", "b.mp4")
        os.makedirs(os.path.dirname(source_b), exist_ok=True)
        for path in (source_a, source_b):
            with open(path, "wb") as handle:
                handle.write(b"video")

        items = [
            {
                "sample_uuid": "uuid-a",
                "source_path": source_a,
                "status": "completed",
                "kept_clip_count": 2,
                "clip_ids": ["clip-a", "clip-b"],
                "dropped_segment_count": 1,
                "drop_reasons": ["shorter_than_min_duration"],
                "dropped_segments": [{"reason": "shorter_than_min_duration"}],
            },
            {
                "sample_uuid": "uuid-b",
                "source_path": source_b,
                "status": "failed",
                "error": "boom",
                "kept_clip_count": 0,
                "clip_ids": [],
                "dropped_segment_count": 0,
                "drop_reasons": [],
                "dropped_segments": [],
            },
        ]
        scene_summary = {
            "source_video_count_total": 2,
            "source_video_count_failed_preprocess": 1,
            "scene_count_total": 4,
            "scene_count_processed": 2,
            "scene_count_dropped": 2,
            "dropped_scenes": [
                {
                    "source_path": source_b,
                    "source_sample_id": "b",
                    "scene_index": 2,
                    "scene_start_frame": 10,
                    "scene_end_frame": 49,
                    "scene_start_seconds": 0.4,
                    "scene_end_seconds": 2.0,
                    "scene_duration_seconds": 1.6,
                    "reason": "shorter_than_min_scene_duration",
                }
            ],
            "failed_sources": [
                {
                    "source_path": source_a,
                    "source_sample_id": "a",
                    "reason": "scene_detection_failed",
                    "error": "scene boom",
                }
            ],
        }

        rewrite_batch_summary_from_items(
            output_root,
            input_root_hint=input_root,
            items=items,
            scene_summary=scene_summary,
        )

        with open(os.path.join(output_root, "batch_summary.json"), "r", encoding="utf-8") as handle:
            payload = json.load(handle)

        self.assertEqual(payload["input_dir"], os.path.abspath(input_root))
        self.assertEqual(payload["output_dir"], os.path.abspath(output_root))
        self.assertEqual(payload["video_count_total"], 2)
        self.assertEqual(payload["video_count_completed"], 1)
        self.assertEqual(payload["video_count_failed"], 1)
        self.assertEqual(payload["clip_count_kept"], 2)
        self.assertEqual(payload["clip_count_dropped"], 1)
        self.assertEqual(payload["source_video_count_total"], 2)
        self.assertEqual(payload["source_video_count_failed_preprocess"], 1)
        self.assertEqual(payload["scene_count_total"], 4)
        self.assertEqual(payload["scene_count_processed"], 2)
        self.assertEqual(payload["scene_count_dropped"], 2)
        self.assertEqual(payload["items"], items)
        self.assertEqual(
            payload["dropped_scenes"],
            [
                {
                    "source_path": os.path.abspath(source_b),
                    "source_sample_id": "b",
                    "scene_index": 2,
                    "scene_start_frame": 10,
                    "scene_end_frame": 49,
                    "scene_start_seconds": 0.4,
                    "scene_end_seconds": 2.0,
                    "scene_duration_seconds": 1.6,
                    "reason": "shorter_than_min_scene_duration",
                }
            ],
        )
        self.assertEqual(
            payload["failed_sources"],
            [
                {
                    "source_path": os.path.abspath(source_a),
                    "source_sample_id": "a",
                    "reason": "scene_detection_failed",
                    "error": "scene boom",
                }
            ],
        )


if __name__ == "__main__":
    unittest.main()
