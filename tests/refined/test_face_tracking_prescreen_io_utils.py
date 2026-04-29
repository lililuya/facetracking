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

    def test_update_face_clip_batch_summary_replaces_matching_item_and_recomputes_totals(self):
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
        summary_path = os.path.join(tmpdir, "face_clip_batches", "batch_summary.json")
        write_json(
            summary_path,
            {
                "input_video": os.path.abspath(input_video),
                "items": [
                    {
                        "sample_uuid": "uuid-a",
                        "source_path": source_a,
                        "status": "failed",
                        "clips_kept": 1,
                        "clips_dropped": 4,
                    },
                    {
                        "sample_uuid": "uuid-b",
                        "source_path": source_b,
                        "status": "completed_no_clips",
                        "clips_kept": 0,
                        "clips_dropped": 2,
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
                "clips_kept": 3,
                "clips_dropped": 1,
            },
        )

        with open(summary_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)

        self.assertEqual(
            payload,
            {
                "input_video": os.path.abspath(input_video),
                "items": [
                    {
                        "sample_uuid": "uuid-c",
                        "source_path": source_a,
                        "status": "completed",
                        "clips_kept": 3,
                        "clips_dropped": 1,
                    },
                    {
                        "sample_uuid": "uuid-b",
                        "source_path": source_b,
                        "status": "completed_no_clips",
                        "clips_kept": 0,
                        "clips_dropped": 2,
                    },
                ],
                "video_count_total": 2,
                "video_count_completed": 2,
                "video_count_failed": 0,
                "clip_count_kept": 3,
                "clip_count_dropped": 3,
            },
        )


if __name__ == "__main__":
    unittest.main()
