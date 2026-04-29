import json
import os
import shutil
import unittest
import uuid


class FaceTrackingPrescreenSampleDiscoveryTests(unittest.TestCase):
    def make_tempdir(self):
        base_dir = os.path.abspath(".tmp_test")
        os.makedirs(base_dir, exist_ok=True)
        tmpdir = os.path.join(base_dir, f"face_tracking_prescreen_{uuid.uuid4().hex}")
        os.makedirs(tmpdir)
        self.addCleanup(shutil.rmtree, tmpdir, True)
        return tmpdir

    def test_package_marker_exports_version(self):
        import face_tracking_prescreen

        self.assertEqual(face_tracking_prescreen.__all__, ["__version__"])
        self.assertEqual(face_tracking_prescreen.__version__, "0.1.0")

    def test_sample_id_from_input_uses_file_stem(self):
        from face_tracking_prescreen.sample_discovery import sample_id_from_input

        self.assertEqual(sample_id_from_input("nested/example.clip.mp4"), "example.clip")

    def test_discover_samples_from_single_video_returns_absolute_input_and_id(self):
        from face_tracking_prescreen.sample_discovery import discover_samples

        tmpdir = self.make_tempdir()
        video_path = os.path.join(tmpdir, "single.clip.mp4")
        with open(video_path, "w", encoding="utf-8") as handle:
            handle.write("x")

        records = discover_samples(input_video=video_path)

        self.assertEqual(
            records,
            [{"input": os.path.abspath(video_path), "sample_id": "single.clip"}],
        )

    def test_discover_samples_from_directory_uses_top_level_mp4_only(self):
        from face_tracking_prescreen.sample_discovery import discover_samples

        tmpdir = self.make_tempdir()
        keep_a = os.path.join(tmpdir, "alpha.mp4")
        keep_b = os.path.join(tmpdir, "beta.MP4")
        skip_text = os.path.join(tmpdir, "notes.txt")
        nested_dir = os.path.join(tmpdir, "nested")
        nested_mp4 = os.path.join(nested_dir, "gamma.mp4")

        os.makedirs(nested_dir)
        for path in (keep_a, keep_b, skip_text, nested_mp4):
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("x")

        records = discover_samples(input_root=tmpdir)

        self.assertEqual(
            records,
            [
                {"input": os.path.abspath(keep_a), "sample_id": "alpha"},
                {"input": os.path.abspath(keep_b), "sample_id": "beta"},
            ],
        )

    def test_load_input_list_supports_json_lines_and_dedupes_auto_ids(self):
        from face_tracking_prescreen.sample_discovery import load_input_list

        tmpdir = self.make_tempdir()
        first = os.path.join(tmpdir, "clips", "scene.mp4")
        second = os.path.join(tmpdir, "other", "scene.mp4")
        third = os.path.join(tmpdir, "manual.mp4")
        os.makedirs(os.path.dirname(first))
        os.makedirs(os.path.dirname(second))
        for path in (first, second, third):
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("x")

        input_list_path = os.path.join(tmpdir, "samples.jsonl")
        with open(input_list_path, "w", encoding="utf-8") as handle:
            handle.write(first + "\n")
            handle.write(json.dumps({"input": second}) + "\n")
            handle.write(json.dumps({"input": third, "sample_id": "manual-id"}) + "\n")

        records = load_input_list(input_list_path)

        self.assertEqual(
            records,
            [
                {"input": os.path.abspath(first), "sample_id": "scene"},
                {"input": os.path.abspath(second), "sample_id": "scene__2"},
                {"input": os.path.abspath(third), "sample_id": "manual-id"},
            ],
        )

    def test_load_input_list_resolves_relative_entries_from_list_file_directory(self):
        from face_tracking_prescreen.sample_discovery import load_input_list

        tmpdir = self.make_tempdir()
        list_dir = os.path.join(tmpdir, "lists")
        videos_dir = os.path.join(tmpdir, "videos")
        os.makedirs(list_dir)
        os.makedirs(videos_dir)

        relative_video = os.path.join(videos_dir, "relative.mp4")
        jsonl_video = os.path.join(videos_dir, "jsonl.mp4")
        for path in (relative_video, jsonl_video):
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("x")

        input_list_path = os.path.join(list_dir, "samples.txt")
        with open(input_list_path, "w", encoding="utf-8") as handle:
            handle.write("../videos/relative.mp4\n")
            handle.write(json.dumps({"input": "../videos/jsonl.mp4", "sample_id": "jsonl-id"}) + "\n")

        records = load_input_list(input_list_path)

        self.assertEqual(
            records,
            [
                {"input": os.path.abspath(relative_video), "sample_id": "relative"},
                {"input": os.path.abspath(jsonl_video), "sample_id": "jsonl-id"},
            ],
        )

    def test_load_input_list_rejects_duplicate_explicit_sample_ids(self):
        from face_tracking_prescreen.sample_discovery import load_input_list

        tmpdir = self.make_tempdir()
        first = os.path.join(tmpdir, "first.mp4")
        second = os.path.join(tmpdir, "second.mp4")
        for path in (first, second):
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("x")

        input_list_path = os.path.join(tmpdir, "duplicate_ids.jsonl")
        with open(input_list_path, "w", encoding="utf-8") as handle:
            handle.write(json.dumps({"input": first, "sample_id": "dup"}) + "\n")
            handle.write(json.dumps({"input": second, "sample_id": "dup"}) + "\n")

        with self.assertRaisesRegex(ValueError, "duplicate explicit sample_id"):
            load_input_list(input_list_path)

    def test_load_input_list_avoids_explicit_collision_with_earlier_auto_id(self):
        from face_tracking_prescreen.sample_discovery import load_input_list

        tmpdir = self.make_tempdir()
        first = os.path.join(tmpdir, "foo.mp4")
        second = os.path.join(tmpdir, "bar.mp4")
        for path in (first, second):
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("x")

        input_list_path = os.path.join(tmpdir, "mixed_collision.jsonl")
        with open(input_list_path, "w", encoding="utf-8") as handle:
            handle.write(first + "\n")
            handle.write(json.dumps({"input": second, "sample_id": "foo"}) + "\n")

        records = load_input_list(input_list_path)

        self.assertEqual(
            records,
            [
                {"input": os.path.abspath(first), "sample_id": "foo__2"},
                {"input": os.path.abspath(second), "sample_id": "foo"},
            ],
        )

    def test_load_input_list_avoids_explicit_suffixed_collision_with_auto_ids(self):
        from face_tracking_prescreen.sample_discovery import load_input_list

        tmpdir = self.make_tempdir()
        first = os.path.join(tmpdir, "foo.mp4")
        second = os.path.join(tmpdir, "other", "foo.mp4")
        third = os.path.join(tmpdir, "bar.mp4")
        os.makedirs(os.path.dirname(second))
        for path in (first, second, third):
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("x")

        input_list_path = os.path.join(tmpdir, "suffixed_collision.jsonl")
        with open(input_list_path, "w", encoding="utf-8") as handle:
            handle.write(first + "\n")
            handle.write(json.dumps({"input": third, "sample_id": "foo__2"}) + "\n")
            handle.write(second + "\n")

        records = load_input_list(input_list_path)

        self.assertEqual(
            records,
            [
                {"input": os.path.abspath(first), "sample_id": "foo"},
                {"input": os.path.abspath(third), "sample_id": "foo__2"},
                {"input": os.path.abspath(second), "sample_id": "foo__3"},
            ],
        )

    def test_discover_samples_requires_exactly_one_input_mode(self):
        from face_tracking_prescreen.sample_discovery import discover_samples

        with self.assertRaisesRegex(ValueError, "exactly one"):
            discover_samples()

        with self.assertRaisesRegex(ValueError, "exactly one"):
            discover_samples(input_video="video.mp4", input_root="root")


if __name__ == "__main__":
    unittest.main()
