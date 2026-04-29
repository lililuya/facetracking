import os
import queue
import shutil
import unittest
import uuid
from unittest import mock


class FaceTrackingPrescreenCliTests(unittest.TestCase):
    def make_tempdir(self):
        base_dir = os.path.abspath(".tmp_test")
        os.makedirs(base_dir, exist_ok=True)
        tmpdir = os.path.join(base_dir, f"face_tracking_prescreen_cli_{uuid.uuid4().hex}")
        os.makedirs(tmpdir)
        self.addCleanup(shutil.rmtree, tmpdir, True)
        return tmpdir

    def test_build_parser_uses_default_min_clip_seconds(self):
        from face_tracking_prescreen.run_face_tracking_prescreen import build_parser

        parser = build_parser()

        args = parser.parse_args(["--input_video", "video.mp4", "--output_root", "out"])

        self.assertEqual(args.input_video, "video.mp4")
        self.assertEqual(args.input_root, "")
        self.assertEqual(args.input_list, "")
        self.assertEqual(args.output_root, "out")
        self.assertEqual(args.min_clip_seconds, 0.2)
        self.assertIsNone(args.target_fps)
        self.assertEqual(args.provider, "buffalo_l")
        self.assertEqual(args.gpus, "0")
        self.assertEqual(args.workers_per_gpu, 1)
        self.assertIsNone(args.max_samples)
        self.assertFalse(args.continue_on_error)

    def test_build_parser_accepts_explicit_cli_options(self):
        from face_tracking_prescreen.run_face_tracking_prescreen import build_parser

        parser = build_parser()

        args = parser.parse_args(
            [
                "--input_video",
                "video.mp4",
                "--output_root",
                "out",
                "--min_clip_seconds",
                "1.5",
                "--target_fps",
                "12",
                "--provider",
                "antelopev2",
                "--gpus",
                "0,2",
                "--workers_per_gpu",
                "3",
                "--max_samples",
                "7",
                "--continue_on_error",
            ]
        )

        self.assertEqual(args.min_clip_seconds, 1.5)
        self.assertEqual(args.target_fps, 12.0)
        self.assertEqual(args.provider, "antelopev2")
        self.assertEqual(args.gpus, "0,2")
        self.assertEqual(args.workers_per_gpu, 3)
        self.assertEqual(args.max_samples, 7)
        self.assertTrue(args.continue_on_error)

    def test_run_serial_batch_processes_samples_and_updates_summary(self):
        from face_tracking_prescreen.run_face_tracking_prescreen import run_serial_batch

        tmpdir = self.make_tempdir()
        input_video = os.path.join(tmpdir, "video.mp4")
        output_root = os.path.join(tmpdir, "output")
        with open(input_video, "wb") as handle:
            handle.write(b"video")

        samples = [
            {
                "input": input_video,
                "sample_id": "video",
                "sample_uuid": "uuid-1",
            }
        ]
        extracted_result = {
            "clip_dirs": [os.path.join(output_root, "clips", "uuid-1_face01_seg001")],
            "summary_item": {
                "sample_uuid": "uuid-1",
                "source_path": os.path.abspath(input_video),
                "status": "completed",
                "kept_clip_count": 1,
                "clip_ids": ["uuid-1_face01_seg001"],
                "dropped_segment_count": 0,
                "drop_reasons": [],
                "dropped_segments": [],
            },
        }

        backend_factory = mock.Mock()
        backend_instance = backend_factory.return_value
        with mock.patch(
            "face_tracking_prescreen.run_face_tracking_prescreen.extract_face_clips_from_video",
            return_value=extracted_result,
        ) as extract_mock:
            with mock.patch(
                "face_tracking_prescreen.run_face_tracking_prescreen.rewrite_batch_summary_from_items"
            ) as rewrite_mock:
                result = run_serial_batch(
                    samples=samples,
                    output_root=output_root,
                    provider="buffalo_l",
                    ctx_id=0,
                    min_clip_seconds=1.25,
                    target_fps=15.0,
                    continue_on_error=False,
                    backend_factory=backend_factory,
                )

        self.assertEqual(result, [extracted_result["summary_item"]])
        backend_factory.assert_called_once_with(provider="buffalo_l", ctx_id=0)
        extract_mock.assert_called_once_with(
            input_video=input_video,
            output_root=output_root,
            sample_uuid="uuid-1",
            face_backend=backend_instance,
            sample_id="video",
            min_clip_seconds=1.25,
            target_fps=15.0,
        )
        rewrite_mock.assert_called_once_with(
            output_root,
            input_root_hint=tmpdir,
            items=[extracted_result["summary_item"]],
        )

    def test_run_serial_batch_passes_scene_metadata_to_pipeline_and_summary_rewrite(self):
        from face_tracking_prescreen.run_face_tracking_prescreen import run_serial_batch

        tmpdir = self.make_tempdir()
        input_video = os.path.join(tmpdir, "video.mp4")
        output_root = os.path.join(tmpdir, "output")
        with open(input_video, "wb") as handle:
            handle.write(b"video")

        scene_summary = {
            "source_video_count_total": 1,
            "source_video_count_failed_preprocess": 0,
            "scene_count_total": 1,
            "scene_count_processed": 1,
            "scene_count_dropped": 0,
            "dropped_scenes": [],
            "failed_sources": [],
        }
        samples = [
            {
                "input": input_video,
                "sample_id": "video__scene001",
                "source_sample_id": "video",
                "scene_index": 1,
                "scene_start_frame": 10,
                "scene_end_frame": 159,
                "scene_start_seconds": 0.4,
                "scene_end_seconds": 6.4,
                "scene_duration_seconds": 6.0,
                "sample_uuid": "uuid-scene-1",
            }
        ]
        extracted_result = {
            "clip_dirs": [os.path.join(output_root, "clips", "uuid-scene-1_face01_seg001")],
            "summary_item": {
                "sample_uuid": "uuid-scene-1",
                "source_path": os.path.abspath(input_video),
                "status": "completed",
                "kept_clip_count": 1,
                "clip_ids": ["uuid-scene-1_face01_seg001"],
                "dropped_segment_count": 0,
                "drop_reasons": [],
                "dropped_segments": [],
            },
        }

        backend_factory = mock.Mock()
        backend_instance = backend_factory.return_value
        with mock.patch(
            "face_tracking_prescreen.run_face_tracking_prescreen.extract_face_clips_from_video",
            return_value=extracted_result,
        ) as extract_mock:
            with mock.patch(
                "face_tracking_prescreen.run_face_tracking_prescreen.rewrite_batch_summary_from_items"
            ) as rewrite_mock:
                result = run_serial_batch(
                    samples=samples,
                    output_root=output_root,
                    provider="buffalo_l",
                    ctx_id=0,
                    min_clip_seconds=1.25,
                    target_fps=15.0,
                    continue_on_error=False,
                    scene_summary=scene_summary,
                    backend_factory=backend_factory,
                )

        self.assertEqual(result, [extracted_result["summary_item"]])
        backend_factory.assert_called_once_with(provider="buffalo_l", ctx_id=0)
        extract_mock.assert_called_once_with(
            input_video=input_video,
            output_root=output_root,
            sample_uuid="uuid-scene-1",
            face_backend=backend_instance,
            sample_id="video__scene001",
            source_sample_id="video",
            scene_index=1,
            scene_start_frame=10,
            scene_end_frame=159,
            scene_start_seconds=0.4,
            scene_end_seconds=6.4,
            scene_duration_seconds=6.0,
            min_clip_seconds=1.25,
            target_fps=15.0,
        )
        rewrite_mock.assert_called_once_with(
            output_root,
            input_root_hint=tmpdir,
            items=[extracted_result["summary_item"]],
            scene_summary=scene_summary,
        )

    def test_run_serial_batch_records_failed_item_and_reraises_by_default(self):
        from face_tracking_prescreen.run_face_tracking_prescreen import run_serial_batch

        tmpdir = self.make_tempdir()
        input_video = os.path.join(tmpdir, "video.mp4")
        output_root = os.path.join(tmpdir, "output")
        with open(input_video, "wb") as handle:
            handle.write(b"video")

        samples = [{"input": input_video, "sample_id": "video", "sample_uuid": "uuid-1"}]

        with mock.patch(
            "face_tracking_prescreen.run_face_tracking_prescreen.extract_face_clips_from_video",
            side_effect=RuntimeError("boom"),
        ):
            with mock.patch(
                "face_tracking_prescreen.run_face_tracking_prescreen.rewrite_batch_summary_from_items"
            ) as rewrite_mock:
                with self.assertRaisesRegex(RuntimeError, "boom"):
                    run_serial_batch(
                        samples=samples,
                        output_root=output_root,
                        provider="buffalo_l",
                        ctx_id=0,
                        min_clip_seconds=1.0,
                        target_fps=None,
                        continue_on_error=False,
                        backend_factory=mock.Mock(),
                    )

        summary_item = rewrite_mock.call_args.kwargs["items"][0]
        self.assertEqual(summary_item["sample_uuid"], "uuid-1")
        self.assertEqual(summary_item["source_path"], os.path.abspath(input_video))
        self.assertEqual(summary_item["status"], "failed")
        self.assertEqual(summary_item["error"], "boom")
        self.assertEqual(summary_item["kept_clip_count"], 0)
        self.assertEqual(summary_item["clip_ids"], [])
        self.assertEqual(summary_item["dropped_segment_count"], 0)
        self.assertEqual(summary_item["drop_reasons"], [])
        self.assertEqual(summary_item["dropped_segments"], [])

    def test_run_serial_batch_records_failed_item_and_continues_when_requested(self):
        from face_tracking_prescreen.run_face_tracking_prescreen import run_serial_batch

        tmpdir = self.make_tempdir()
        first_video = os.path.join(tmpdir, "first.mp4")
        second_video = os.path.join(tmpdir, "second.mp4")
        output_root = os.path.join(tmpdir, "output")
        for path in (first_video, second_video):
            with open(path, "wb") as handle:
                handle.write(b"video")

        samples = [
            {"input": first_video, "sample_id": "first", "sample_uuid": "uuid-1"},
            {"input": second_video, "sample_id": "second", "sample_uuid": "uuid-2"},
        ]
        second_result = {
            "clip_dirs": [os.path.join(output_root, "clips", "uuid-2_face01_seg001")],
            "summary_item": {
                "sample_uuid": "uuid-2",
                "source_path": os.path.abspath(second_video),
                "status": "completed_no_clips",
                "kept_clip_count": 0,
                "clip_ids": [],
                "dropped_segment_count": 1,
                "drop_reasons": ["shorter_than_min_duration"],
                "dropped_segments": [{"reason": "shorter_than_min_duration"}],
            },
        }

        with mock.patch(
            "face_tracking_prescreen.run_face_tracking_prescreen.extract_face_clips_from_video",
            side_effect=[RuntimeError("boom"), second_result],
        ):
            with mock.patch(
                "face_tracking_prescreen.run_face_tracking_prescreen.rewrite_batch_summary_from_items"
            ) as rewrite_mock:
                result = run_serial_batch(
                    samples=samples,
                    output_root=output_root,
                    provider="buffalo_l",
                    ctx_id=0,
                    min_clip_seconds=1.0,
                    target_fps=None,
                    continue_on_error=True,
                    backend_factory=mock.Mock(),
                )

        self.assertEqual(
            result,
            [
                {
                    "sample_uuid": "uuid-1",
                    "source_path": os.path.abspath(first_video),
                    "status": "failed",
                    "error": "boom",
                    "kept_clip_count": 0,
                    "clip_ids": [],
                    "dropped_segment_count": 0,
                    "drop_reasons": [],
                    "dropped_segments": [],
                },
                second_result["summary_item"],
            ],
        )
        rewrite_mock.assert_called_once_with(
            output_root,
            input_root_hint=tmpdir,
            items=result,
        )

    def test_run_serial_batch_records_backend_init_failure_for_all_samples_when_continue_on_error(self):
        from face_tracking_prescreen.run_face_tracking_prescreen import run_serial_batch

        tmpdir = self.make_tempdir()
        first_video = os.path.join(tmpdir, "first.mp4")
        second_video = os.path.join(tmpdir, "second.mp4")
        output_root = os.path.join(tmpdir, "output")
        for path in (first_video, second_video):
            with open(path, "wb") as handle:
                handle.write(b"video")

        samples = [
            {"input": first_video, "sample_id": "first", "sample_uuid": "uuid-1"},
            {"input": second_video, "sample_id": "second", "sample_uuid": "uuid-2"},
        ]
        backend_factory = mock.Mock(side_effect=RuntimeError("backend init failed"))

        with mock.patch(
            "face_tracking_prescreen.run_face_tracking_prescreen.rewrite_batch_summary_from_items"
        ) as rewrite_mock:
            result = run_serial_batch(
                samples=samples,
                output_root=output_root,
                provider="buffalo_l",
                ctx_id=0,
                min_clip_seconds=1.0,
                target_fps=None,
                continue_on_error=True,
                backend_factory=backend_factory,
            )

        self.assertEqual(
            result,
            [
                {
                    "sample_uuid": "uuid-1",
                    "source_path": os.path.abspath(first_video),
                    "status": "failed",
                    "error": "backend init failed",
                    "kept_clip_count": 0,
                    "clip_ids": [],
                    "dropped_segment_count": 0,
                    "drop_reasons": [],
                    "dropped_segments": [],
                },
                {
                    "sample_uuid": "uuid-2",
                    "source_path": os.path.abspath(second_video),
                    "status": "failed",
                    "error": "backend init failed",
                    "kept_clip_count": 0,
                    "clip_ids": [],
                    "dropped_segment_count": 0,
                    "drop_reasons": [],
                    "dropped_segments": [],
                },
            ],
        )
        backend_factory.assert_called_once_with(provider="buffalo_l", ctx_id=0)
        rewrite_mock.assert_called_once_with(
            output_root,
            input_root_hint=tmpdir,
            items=result,
        )

    def test_run_serial_batch_backend_init_failure_rewrites_summary_before_raising(self):
        from face_tracking_prescreen.run_face_tracking_prescreen import run_serial_batch

        tmpdir = self.make_tempdir()
        input_video = os.path.join(tmpdir, "video.mp4")
        output_root = os.path.join(tmpdir, "output")
        with open(input_video, "wb") as handle:
            handle.write(b"video")

        samples = [{"input": input_video, "sample_id": "video", "sample_uuid": "uuid-1"}]
        backend_factory = mock.Mock(side_effect=RuntimeError("backend init failed"))

        with mock.patch(
            "face_tracking_prescreen.run_face_tracking_prescreen.rewrite_batch_summary_from_items"
        ) as rewrite_mock:
            with self.assertRaisesRegex(RuntimeError, "backend init failed"):
                run_serial_batch(
                    samples=samples,
                    output_root=output_root,
                    provider="buffalo_l",
                    ctx_id=0,
                    min_clip_seconds=1.0,
                    target_fps=None,
                    continue_on_error=False,
                    backend_factory=backend_factory,
                )

        rewrite_mock.assert_called_once_with(
            output_root,
            input_root_hint=tmpdir,
            items=[
                {
                    "sample_uuid": "uuid-1",
                    "source_path": os.path.abspath(input_video),
                    "status": "failed",
                    "error": "backend init failed",
                    "kept_clip_count": 0,
                    "clip_ids": [],
                    "dropped_segment_count": 0,
                    "drop_reasons": [],
                    "dropped_segments": [],
                }
            ],
        )

    def test_main_preassigns_sample_uuids_then_runs_serial_batch_and_returns_zero(self):
        from face_tracking_prescreen.run_face_tracking_prescreen import main

        tmpdir = self.make_tempdir()
        input_video = os.path.join(tmpdir, "video.mp4")
        output_root = os.path.join(tmpdir, "output")
        with open(input_video, "wb") as handle:
            handle.write(b"video")

        discovered_samples = [{"input": input_video, "sample_id": "video"}]
        assigned_sample = {
            "input": input_video,
            "sample_id": "video__scene001",
            "source_sample_id": "video",
            "scene_index": 1,
            "scene_start_frame": 0,
            "scene_end_frame": 149,
            "scene_start_seconds": 0.0,
            "scene_end_seconds": 5.0,
            "scene_duration_seconds": 5.0,
            "sample_uuid": "uuid-1",
        }
        scene_expansion = {
            "scene_samples": [
                {
                    "input": input_video,
                    "sample_id": "video__scene001",
                    "source_sample_id": "video",
                    "scene_index": 1,
                    "scene_start_frame": 0,
                    "scene_end_frame": 149,
                    "scene_start_seconds": 0.0,
                    "scene_end_seconds": 5.0,
                    "scene_duration_seconds": 5.0,
                }
            ],
            "dropped_scenes": [],
            "failed_sources": [],
            "source_video_count_total": 1,
            "source_video_count_failed_preprocess": 0,
            "scene_count_total": 1,
            "scene_count_processed": 1,
            "scene_count_dropped": 0,
        }

        with mock.patch(
            "face_tracking_prescreen.run_face_tracking_prescreen.discover_samples",
            return_value=discovered_samples,
        ) as discover_mock:
            with mock.patch(
                "face_tracking_prescreen.run_face_tracking_prescreen.expand_source_samples_to_scene_samples",
                return_value=scene_expansion,
            ):
                with mock.patch(
                    "face_tracking_prescreen.run_face_tracking_prescreen.resolve_or_create_sample_uuid",
                    return_value="uuid-1",
                ) as uuid_mock:
                    with mock.patch(
                        "face_tracking_prescreen.run_face_tracking_prescreen.run_serial_batch"
                    ) as run_batch_mock:
                        result = main(
                            [
                                "--input_video",
                                input_video,
                                "--output_root",
                                output_root,
                                "--provider",
                                "antelopev2",
                                "--gpus",
                                "3,4",
                                "--target_fps",
                                "24",
                                "--continue_on_error",
                            ]
                        )

        self.assertEqual(result, 0)
        self.assertTrue(os.path.isdir(output_root))
        discover_mock.assert_called_once_with(
            input_video=input_video,
            input_root="",
            input_list="",
            max_samples=None,
        )
        uuid_mock.assert_called_once()
        self.assertEqual(uuid_mock.call_args.args, (output_root, input_video))
        self.assertEqual(uuid_mock.call_args.kwargs["sample_id"], "video__scene001")
        run_batch_mock.assert_called_once_with(
            [assigned_sample],
            output_root,
            "antelopev2",
            3,
            0.2,
            24.0,
            True,
            scene_summary={
                "source_video_count_total": 1,
                "source_video_count_failed_preprocess": 0,
                "scene_count_total": 1,
                "scene_count_processed": 1,
                "scene_count_dropped": 0,
                "dropped_scenes": [],
                "failed_sources": [],
            },
        )

    def test_main_uses_parallel_batch_when_multiple_samples_or_workers_requested(self):
        from face_tracking_prescreen.run_face_tracking_prescreen import main

        tmpdir = self.make_tempdir()
        first_video = os.path.join(tmpdir, "first.mp4")
        second_video = os.path.join(tmpdir, "second.mp4")
        output_root = os.path.join(tmpdir, "output")
        for path in (first_video, second_video):
            with open(path, "wb") as handle:
                handle.write(b"video")

        discovered_samples = [
            {"input": first_video, "sample_id": "first"},
            {"input": second_video, "sample_id": "second"},
        ]
        scene_expansion = {
            "scene_samples": [
                {
                    "input": first_video,
                    "sample_id": "first__scene001",
                    "source_sample_id": "first",
                    "scene_index": 1,
                    "scene_start_frame": 0,
                    "scene_end_frame": 149,
                    "scene_start_seconds": 0.0,
                    "scene_end_seconds": 5.0,
                    "scene_duration_seconds": 5.0,
                },
                {
                    "input": second_video,
                    "sample_id": "second__scene001",
                    "source_sample_id": "second",
                    "scene_index": 1,
                    "scene_start_frame": 0,
                    "scene_end_frame": 149,
                    "scene_start_seconds": 0.0,
                    "scene_end_seconds": 5.0,
                    "scene_duration_seconds": 5.0,
                },
            ],
            "dropped_scenes": [],
            "failed_sources": [],
            "source_video_count_total": 2,
            "source_video_count_failed_preprocess": 0,
            "scene_count_total": 2,
            "scene_count_processed": 2,
            "scene_count_dropped": 0,
        }

        def assign_uuid(output_root_arg, source_path, *, sample_id, working_output_dir):
            del output_root_arg, working_output_dir
            return f"uuid-{sample_id}"

        with mock.patch(
            "face_tracking_prescreen.run_face_tracking_prescreen.discover_samples",
            return_value=discovered_samples,
        ):
            with mock.patch(
                "face_tracking_prescreen.run_face_tracking_prescreen.expand_source_samples_to_scene_samples",
                return_value=scene_expansion,
            ):
                with mock.patch(
                    "face_tracking_prescreen.run_face_tracking_prescreen.resolve_or_create_sample_uuid",
                    side_effect=assign_uuid,
                ):
                    with mock.patch(
                        "face_tracking_prescreen.run_face_tracking_prescreen.run_serial_batch"
                    ) as serial_mock:
                        with mock.patch(
                            "face_tracking_prescreen.run_face_tracking_prescreen.run_parallel_batch"
                        ) as parallel_mock:
                            result = main(
                                [
                                    "--input_root",
                                    tmpdir,
                                    "--output_root",
                                    output_root,
                                    "--gpus",
                                    "2,5",
                                    "--workers_per_gpu",
                                    "3",
                                ]
                            )

        self.assertEqual(result, 0)
        serial_mock.assert_not_called()
        parallel_mock.assert_called_once_with(
            samples=[
                {
                    "input": first_video,
                    "sample_id": "first__scene001",
                    "source_sample_id": "first",
                    "scene_index": 1,
                    "scene_start_frame": 0,
                    "scene_end_frame": 149,
                    "scene_start_seconds": 0.0,
                    "scene_end_seconds": 5.0,
                    "scene_duration_seconds": 5.0,
                    "sample_uuid": "uuid-first__scene001",
                },
                {
                    "input": second_video,
                    "sample_id": "second__scene001",
                    "source_sample_id": "second",
                    "scene_index": 1,
                    "scene_start_frame": 0,
                    "scene_end_frame": 149,
                    "scene_start_seconds": 0.0,
                    "scene_end_seconds": 5.0,
                    "scene_duration_seconds": 5.0,
                    "sample_uuid": "uuid-second__scene001",
                },
            ],
            output_root=output_root,
            provider="buffalo_l",
            gpu_ids=[2, 5],
            workers_per_gpu=3,
            min_clip_seconds=0.2,
            target_fps=None,
            continue_on_error=False,
            scene_summary={
                "source_video_count_total": 2,
                "source_video_count_failed_preprocess": 0,
                "scene_count_total": 2,
                "scene_count_processed": 2,
                "scene_count_dropped": 0,
                "dropped_scenes": [],
                "failed_sources": [],
            },
        )

    def test_main_expands_scenes_before_allocating_sample_uuids(self):
        from face_tracking_prescreen.run_face_tracking_prescreen import main

        tmpdir = self.make_tempdir()
        input_video = os.path.join(tmpdir, "video.mp4")
        output_root = os.path.join(tmpdir, "output")
        with open(input_video, "wb") as handle:
            handle.write(b"video")

        discovered_samples = [{"input": input_video, "sample_id": "video"}]
        scene_expansion = {
            "scene_samples": [
                {
                    "input": input_video,
                    "sample_id": "video__scene001",
                    "source_sample_id": "video",
                    "scene_index": 1,
                    "scene_start_frame": 0,
                    "scene_end_frame": 149,
                    "scene_start_seconds": 0.0,
                    "scene_end_seconds": 5.0,
                    "scene_duration_seconds": 5.0,
                }
            ],
            "dropped_scenes": [],
            "failed_sources": [],
            "source_video_count_total": 1,
            "source_video_count_failed_preprocess": 0,
            "scene_count_total": 1,
            "scene_count_processed": 1,
            "scene_count_dropped": 0,
        }

        with mock.patch(
            "face_tracking_prescreen.run_face_tracking_prescreen.discover_samples",
            return_value=discovered_samples,
        ) as discover_mock:
            with mock.patch(
                "face_tracking_prescreen.run_face_tracking_prescreen.expand_source_samples_to_scene_samples",
                return_value=scene_expansion,
            ) as expand_mock:
                with mock.patch(
                    "face_tracking_prescreen.run_face_tracking_prescreen.resolve_or_create_sample_uuid",
                    return_value="scene-uuid-1",
                ) as uuid_mock:
                    with mock.patch(
                        "face_tracking_prescreen.run_face_tracking_prescreen.run_serial_batch"
                    ) as run_batch_mock:
                        result = main(
                            [
                                "--input_video",
                                input_video,
                                "--output_root",
                                output_root,
                            ]
                        )

        self.assertEqual(result, 0)
        discover_mock.assert_called_once_with(
            input_video=input_video,
            input_root="",
            input_list="",
            max_samples=None,
        )
        expand_mock.assert_called_once_with(
            discovered_samples,
            min_scene_duration_seconds=5.0,
        )
        uuid_mock.assert_called_once()
        self.assertEqual(uuid_mock.call_args.args, (output_root, input_video))
        self.assertEqual(uuid_mock.call_args.kwargs["sample_id"], "video__scene001")
        run_batch_mock.assert_called_once_with(
            [
                {
                    "input": input_video,
                    "sample_id": "video__scene001",
                    "source_sample_id": "video",
                    "scene_index": 1,
                    "scene_start_frame": 0,
                    "scene_end_frame": 149,
                    "scene_start_seconds": 0.0,
                    "scene_end_seconds": 5.0,
                    "scene_duration_seconds": 5.0,
                    "sample_uuid": "scene-uuid-1",
                }
            ],
            output_root,
            "buffalo_l",
            0,
            0.2,
            None,
            False,
            scene_summary={
                "source_video_count_total": 1,
                "source_video_count_failed_preprocess": 0,
                "scene_count_total": 1,
                "scene_count_processed": 1,
                "scene_count_dropped": 0,
                "dropped_scenes": [],
                "failed_sources": [],
            },
        )

    def test_main_rewrites_summary_when_scene_expansion_keeps_no_scene_samples(self):
        from face_tracking_prescreen.run_face_tracking_prescreen import main

        tmpdir = self.make_tempdir()
        input_video = os.path.join(tmpdir, "video.mp4")
        output_root = os.path.join(tmpdir, "output")
        with open(input_video, "wb") as handle:
            handle.write(b"video")

        discovered_samples = [{"input": input_video, "sample_id": "video"}]
        scene_expansion = {
            "scene_samples": [],
            "dropped_scenes": [
                {
                    "source_path": os.path.abspath(input_video),
                    "source_sample_id": "video",
                    "scene_index": 1,
                    "scene_start_frame": 0,
                    "scene_end_frame": 95,
                    "scene_start_seconds": 0.0,
                    "scene_end_seconds": 4.0,
                    "scene_duration_seconds": 4.0,
                    "reason": "shorter_than_min_scene_duration",
                }
            ],
            "failed_sources": [],
            "source_video_count_total": 1,
            "source_video_count_failed_preprocess": 0,
            "scene_count_total": 1,
            "scene_count_processed": 0,
            "scene_count_dropped": 1,
        }

        with mock.patch(
            "face_tracking_prescreen.run_face_tracking_prescreen.discover_samples",
            return_value=discovered_samples,
        ):
            with mock.patch(
                "face_tracking_prescreen.run_face_tracking_prescreen.expand_source_samples_to_scene_samples",
                return_value=scene_expansion,
            ):
                with mock.patch(
                    "face_tracking_prescreen.run_face_tracking_prescreen.resolve_or_create_sample_uuid"
                ) as uuid_mock:
                    with mock.patch(
                        "face_tracking_prescreen.run_face_tracking_prescreen.run_serial_batch"
                    ) as serial_mock:
                        with mock.patch(
                            "face_tracking_prescreen.run_face_tracking_prescreen.run_parallel_batch"
                        ) as parallel_mock:
                            with mock.patch(
                                "face_tracking_prescreen.run_face_tracking_prescreen.rewrite_batch_summary_from_items"
                            ) as rewrite_mock:
                                result = main(
                                    [
                                        "--input_video",
                                        input_video,
                                        "--output_root",
                                        output_root,
                                    ]
                                )

        self.assertEqual(result, 0)
        uuid_mock.assert_not_called()
        serial_mock.assert_not_called()
        parallel_mock.assert_not_called()
        rewrite_mock.assert_called_once_with(
            output_root,
            input_root_hint=tmpdir,
            items=[],
            scene_summary={
                "source_video_count_total": 1,
                "source_video_count_failed_preprocess": 0,
                "scene_count_total": 1,
                "scene_count_processed": 0,
                "scene_count_dropped": 1,
                "dropped_scenes": scene_expansion["dropped_scenes"],
                "failed_sources": [],
            },
        )

    def test_run_parallel_batch_rewrites_summary_once_from_parent_aggregated_items(self):
        from face_tracking_prescreen.run_face_tracking_prescreen import run_parallel_batch

        tmpdir = self.make_tempdir()
        first_video = os.path.join(tmpdir, "first.mp4")
        second_video = os.path.join(tmpdir, "second.mp4")
        output_root = os.path.join(tmpdir, "output")
        os.makedirs(output_root, exist_ok=True)
        for path in (first_video, second_video):
            with open(path, "wb") as handle:
                handle.write(b"video")

        samples = [
            {"input": first_video, "sample_id": "first", "sample_uuid": "uuid-1"},
            {"input": second_video, "sample_id": "second", "sample_uuid": "uuid-2"},
        ]
        aggregated_items = [
            {
                "sample_uuid": "uuid-1",
                "source_path": os.path.abspath(first_video),
                "status": "completed",
                "kept_clip_count": 1,
                "clip_ids": ["uuid-1_face01_seg001"],
                "dropped_segment_count": 0,
                "drop_reasons": [],
                "dropped_segments": [],
            },
            {
                "sample_uuid": "uuid-2",
                "source_path": os.path.abspath(second_video),
                "status": "completed_no_clips",
                "kept_clip_count": 0,
                "clip_ids": [],
                "dropped_segment_count": 1,
                "drop_reasons": ["shorter_than_min_duration"],
                "dropped_segments": [{"reason": "shorter_than_min_duration"}],
            },
        ]

        with mock.patch(
            "face_tracking_prescreen.run_face_tracking_prescreen._dispatch_parallel_jobs",
            return_value=aggregated_items,
        ) as dispatch_mock:
            with mock.patch(
                "face_tracking_prescreen.run_face_tracking_prescreen.rewrite_batch_summary_from_items"
            ) as rewrite_mock:
                result = run_parallel_batch(
                    samples=samples,
                    output_root=output_root,
                    provider="buffalo_l",
                    gpu_ids=[0, 1],
                    workers_per_gpu=2,
                    min_clip_seconds=0.5,
                    target_fps=12.0,
                    continue_on_error=False,
                )

        self.assertEqual(result, aggregated_items)
        dispatch_mock.assert_called_once_with(
            samples=samples,
            output_root=output_root,
            provider="buffalo_l",
            gpu_ids=[0, 1],
            workers_per_gpu=2,
            min_clip_seconds=0.5,
            target_fps=12.0,
            continue_on_error=False,
        )
        rewrite_mock.assert_called_once_with(
            output_root,
            input_root_hint=tmpdir,
            items=aggregated_items,
        )

    def test_run_parallel_batch_raises_after_parent_summary_rewrite_when_item_failed(self):
        from face_tracking_prescreen.run_face_tracking_prescreen import run_parallel_batch

        tmpdir = self.make_tempdir()
        input_video = os.path.join(tmpdir, "video.mp4")
        output_root = os.path.join(tmpdir, "output")
        with open(input_video, "wb") as handle:
            handle.write(b"video")

        samples = [{"input": input_video, "sample_id": "video", "sample_uuid": "uuid-1"}]
        aggregated_items = [
            {
                "sample_uuid": "uuid-1",
                "source_path": os.path.abspath(input_video),
                "status": "failed",
                "error": "boom",
                "kept_clip_count": 0,
                "clip_ids": [],
                "dropped_segment_count": 0,
                "drop_reasons": [],
                "dropped_segments": [],
            }
        ]

        with mock.patch(
            "face_tracking_prescreen.run_face_tracking_prescreen._dispatch_parallel_jobs",
            return_value=aggregated_items,
        ):
            with mock.patch(
                "face_tracking_prescreen.run_face_tracking_prescreen.rewrite_batch_summary_from_items"
            ) as rewrite_mock:
                with self.assertRaisesRegex(RuntimeError, "boom"):
                    run_parallel_batch(
                        samples=samples,
                        output_root=output_root,
                        provider="buffalo_l",
                        gpu_ids=[0],
                        workers_per_gpu=2,
                        min_clip_seconds=0.5,
                        target_fps=None,
                        continue_on_error=False,
                    )

        rewrite_mock.assert_called_once_with(
            output_root,
            input_root_hint=tmpdir,
            items=aggregated_items,
        )

    def test_dispatch_parallel_jobs_raises_and_cleans_up_when_worker_exits_without_result(self):
        from face_tracking_prescreen.run_face_tracking_prescreen import _dispatch_parallel_jobs

        class FakeJobQueue:
            def __init__(self):
                self.items = []

            def put(self, item):
                self.items.append(item)

        class FakeResultQueue:
            def __init__(self):
                self.calls = 0

            def get(self, timeout=None):
                self.calls += 1
                if timeout is None:
                    raise AssertionError("result_queue.get() must use a timeout while polling")
                raise queue.Empty()

        class FakeWorker:
            def __init__(self, pid, exitcode, *, alive):
                self.pid = pid
                self.exitcode = exitcode
                self._alive = alive
                self.started = False
                self.terminated = False
                self.join_calls = 0

            def start(self):
                self.started = True

            def is_alive(self):
                return self._alive

            def terminate(self):
                self.terminated = True
                self._alive = False

            def join(self, timeout=None):
                del timeout
                self.join_calls += 1

        class FakeContext:
            def __init__(self, workers):
                self._workers = list(workers)
                self.job_queue = FakeJobQueue()
                self.result_queue = FakeResultQueue()
                self.process_calls = []

            def Queue(self):
                if not hasattr(self, "_queue_count"):
                    self._queue_count = 0
                self._queue_count += 1
                return self.job_queue if self._queue_count == 1 else self.result_queue

            def Process(self, **kwargs):
                self.process_calls.append(kwargs)
                return self._workers[len(self.process_calls) - 1]

        samples = [
            {"input": "/tmp/a.mp4", "sample_id": "a", "sample_uuid": "uuid-a"},
            {"input": "/tmp/b.mp4", "sample_id": "b", "sample_uuid": "uuid-b"},
        ]
        crashed_worker = FakeWorker(pid=321, exitcode=17, alive=False)
        healthy_worker = FakeWorker(pid=654, exitcode=None, alive=True)
        fake_ctx = FakeContext([crashed_worker, healthy_worker])

        with mock.patch(
            "face_tracking_prescreen.run_face_tracking_prescreen.multiprocessing.get_context",
            return_value=fake_ctx,
        ):
            with self.assertRaisesRegex(RuntimeError, "parallel face tracking worker failed"):
                _dispatch_parallel_jobs(
                    samples=samples,
                    output_root="/tmp/out",
                    provider="buffalo_l",
                    gpu_ids=[0],
                    workers_per_gpu=2,
                    min_clip_seconds=0.5,
                    target_fps=None,
                    continue_on_error=False,
                )

        self.assertEqual(fake_ctx.result_queue.calls, 1)
        self.assertTrue(crashed_worker.started)
        self.assertTrue(healthy_worker.started)
        self.assertGreaterEqual(crashed_worker.join_calls, 1)
        self.assertGreaterEqual(healthy_worker.join_calls, 1)
        self.assertFalse(crashed_worker.terminated)
        self.assertTrue(healthy_worker.terminated)


if __name__ == "__main__":
    unittest.main()
