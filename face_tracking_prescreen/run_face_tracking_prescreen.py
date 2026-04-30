from __future__ import annotations

import argparse
import multiprocessing
import os
import queue
import sys


if __package__ is None or __package__ == "":
    _PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _PACKAGE_ROOT not in sys.path:
        sys.path.insert(0, _PACKAGE_ROOT)

    from face_tracking_prescreen.face_backend import InsightFaceBackend
    from face_tracking_prescreen.io_utils import (
        rewrite_batch_summary_from_items,
        resolve_or_create_sample_uuid,
    )
    from face_tracking_prescreen.pipeline import extract_face_clips_from_video
    from face_tracking_prescreen.sample_discovery import discover_samples
    from face_tracking_prescreen.scene_detection import (
        expand_source_samples_to_scene_samples,
        iter_source_samples_to_scene_expansions,
    )
else:
    from .face_backend import InsightFaceBackend
    from .io_utils import (
        resolve_or_create_sample_uuid,
        rewrite_batch_summary_from_items,
    )
    from .pipeline import extract_face_clips_from_video
    from .sample_discovery import discover_samples
    from .scene_detection import (
        expand_source_samples_to_scene_samples,
        iter_source_samples_to_scene_expansions,
    )


DEFAULT_MIN_SCENE_DURATION_SECONDS = 5.0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run face tracking prescreen extraction.")
    parser.add_argument("--input_video", default="")
    parser.add_argument("--input_root", default="")
    parser.add_argument("--input_list", default="")
    parser.add_argument("--output_root", required=True)
    parser.add_argument("--min_clip_seconds", type=float, default=0.2)
    parser.add_argument("--target_fps", type=float, default=None)
    parser.add_argument("--provider", default="buffalo_l")
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--workers_per_gpu", type=int, default=1)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--continue_on_error", action="store_true")
    return parser


def _resolve_ctx_id(gpus: str) -> int:
    return parse_gpu_ids(gpus)[0]


def parse_gpu_ids(raw_value) -> list[int]:
    tokens = [token.strip() for token in str(raw_value).split(",") if token.strip()]
    if not tokens:
        return [0]

    gpu_ids: list[int] = []
    for token in tokens:
        gpu_ids.append(int(token))
    return gpu_ids


def _build_failed_summary_item(*, sample_uuid: str, source_path: str, error: Exception) -> dict:
    return {
        "sample_uuid": sample_uuid,
        "source_path": os.path.abspath(source_path),
        "status": "failed",
        "error": str(error),
        "kept_clip_count": 0,
        "clip_ids": [],
        "dropped_segment_count": 0,
        "drop_reasons": [],
        "dropped_segments": [],
    }


def _infer_input_root_hint(samples) -> str:
    source_paths = [os.path.abspath(sample["input"]) for sample in samples if sample.get("input")]
    if not source_paths:
        return ""

    source_dirs = [os.path.dirname(source_path) for source_path in source_paths]
    try:
        return os.path.commonpath(source_dirs)
    except ValueError:
        return source_dirs[0]


def _build_scene_summary(scene_expansion: dict | None) -> dict | None:
    if not isinstance(scene_expansion, dict):
        return None
    return {
        "source_video_count_total": int(scene_expansion.get("source_video_count_total", 0) or 0),
        "source_video_count_failed_preprocess": int(
            scene_expansion.get("source_video_count_failed_preprocess", 0) or 0
        ),
        "scene_count_total": int(scene_expansion.get("scene_count_total", 0) or 0),
        "scene_count_processed": int(scene_expansion.get("scene_count_processed", 0) or 0),
        "scene_count_dropped": int(scene_expansion.get("scene_count_dropped", 0) or 0),
        "dropped_scenes": list(scene_expansion.get("dropped_scenes", []) or []),
        "failed_sources": list(scene_expansion.get("failed_sources", []) or []),
    }


def _rewrite_batch_summary(
    output_root: str,
    *,
    input_root_hint: str,
    items: list[dict],
    scene_summary: dict | None = None,
) -> None:
    kwargs = {
        "input_root_hint": input_root_hint,
        "items": items,
    }
    if scene_summary is not None:
        kwargs["scene_summary"] = scene_summary
    rewrite_batch_summary_from_items(output_root, **kwargs)


def _build_empty_scene_summary(*, source_video_count_total: int) -> dict:
    return {
        "source_video_count_total": int(source_video_count_total),
        "source_video_count_failed_preprocess": 0,
        "scene_count_total": 0,
        "scene_count_processed": 0,
        "scene_count_dropped": 0,
        "dropped_scenes": [],
        "failed_sources": [],
    }


def _build_pipeline_scene_kwargs(sample: dict) -> dict:
    scene_keys = (
        "source_sample_id",
        "scene_index",
        "scene_start_frame",
        "scene_end_frame",
        "scene_start_seconds",
        "scene_end_seconds",
        "scene_duration_seconds",
    )
    scene_kwargs = {}
    for key in scene_keys:
        value = sample.get(key)
        if value is None:
            continue
        if key == "source_sample_id" and value == "":
            continue
        scene_kwargs[key] = value
    return scene_kwargs


def run_serial_batch(
    samples,
    output_root,
    provider,
    ctx_id,
    min_clip_seconds,
    target_fps,
    continue_on_error,
    scene_summary=None,
    backend_factory=InsightFaceBackend,
) -> list[dict]:
    output_root = os.path.abspath(output_root)
    summary_items: list[dict] = []
    input_root_hint = _infer_input_root_hint(samples)

    try:
        backend = backend_factory(provider=provider, ctx_id=ctx_id)
    except Exception as exc:
        for sample in samples:
            summary_items.append(
                _build_failed_summary_item(
                    sample_uuid=sample["sample_uuid"],
                    source_path=sample["input"],
                    error=exc,
                )
            )
        _rewrite_batch_summary(
            output_root,
            input_root_hint=input_root_hint,
            items=summary_items,
            scene_summary=scene_summary,
        )
        if not continue_on_error and summary_items:
            raise
        return summary_items

    for sample in samples:
        source_path = sample["input"]
        sample_id = sample.get("sample_id", "")
        sample_uuid = sample["sample_uuid"]

        try:
            pipeline_kwargs = _build_pipeline_scene_kwargs(sample)
            result = extract_face_clips_from_video(
                input_video=source_path,
                output_root=output_root,
                sample_uuid=sample_uuid,
                face_backend=backend,
                sample_id=sample_id,
                min_clip_seconds=min_clip_seconds,
                target_fps=target_fps,
                **pipeline_kwargs,
            )
            summary_item = result["summary_item"]
        except Exception as exc:
            summary_item = _build_failed_summary_item(
                sample_uuid=sample_uuid,
                source_path=source_path,
                error=exc,
            )
            summary_items.append(summary_item)
            if not continue_on_error:
                _rewrite_batch_summary(
                    output_root,
                    input_root_hint=input_root_hint,
                    items=summary_items,
                    scene_summary=scene_summary,
                )
                raise
            continue

        summary_items.append(summary_item)

    _rewrite_batch_summary(
        output_root,
        input_root_hint=input_root_hint,
        items=summary_items,
        scene_summary=scene_summary,
    )
    return summary_items


def _worker_loop(
    job_queue,
    result_queue,
    *,
    provider,
    gpu_id,
    slot_index,
    output_root,
    min_clip_seconds,
    target_fps,
    backend_factory=InsightFaceBackend,
) -> None:
    del slot_index
    backend = None
    backend_error: Exception | None = None
    try:
        backend = backend_factory(provider=provider, ctx_id=gpu_id)
    except Exception as exc:
        backend_error = exc

    while True:
        job = job_queue.get()
        if job is None:
            return

        job_index = int(job["job_index"])
        sample = dict(job["sample"])
        source_path = sample["input"]
        sample_id = sample.get("sample_id", "")
        sample_uuid = sample["sample_uuid"]

        try:
            if backend_error is not None or backend is None:
                raise RuntimeError(str(backend_error) if backend_error is not None else "worker backend unavailable")

            pipeline_kwargs = _build_pipeline_scene_kwargs(sample)
            result = extract_face_clips_from_video(
                input_video=source_path,
                output_root=output_root,
                sample_uuid=sample_uuid,
                face_backend=backend,
                sample_id=sample_id,
                min_clip_seconds=min_clip_seconds,
                target_fps=target_fps,
                **pipeline_kwargs,
            )
            summary_item = result["summary_item"]
        except Exception as exc:
            summary_item = _build_failed_summary_item(
                sample_uuid=sample_uuid,
                source_path=source_path,
                error=exc,
            )

        result_queue.put({"job_index": job_index, "item": summary_item})


def _dispatch_parallel_jobs(
    *,
    samples,
    output_root,
    provider,
    gpu_ids,
    workers_per_gpu,
    min_clip_seconds,
    target_fps,
    continue_on_error,
) -> list[dict]:
    del continue_on_error
    if not samples:
        return []

    ctx = multiprocessing.get_context("spawn")
    job_queue = ctx.Queue()
    result_queue = ctx.Queue()
    worker_count = max(1, len(gpu_ids) * max(1, int(workers_per_gpu)))
    workers = []

    for gpu_id in gpu_ids:
        for _slot_index in range(max(1, int(workers_per_gpu))):
            worker = ctx.Process(
                target=_worker_loop,
                kwargs={
                    "job_queue": job_queue,
                    "result_queue": result_queue,
                    "provider": provider,
                    "gpu_id": int(gpu_id),
                    "slot_index": int(_slot_index),
                    "output_root": output_root,
                    "min_clip_seconds": min_clip_seconds,
                    "target_fps": target_fps,
                },
            )
            worker.start()
            workers.append(worker)

    for job_index, sample in enumerate(samples):
        job_queue.put({"job_index": job_index, "sample": dict(sample)})
    for _ in range(worker_count):
        job_queue.put(None)

    results_by_index: dict[int, dict] = {}

    def _cleanup_workers() -> None:
        for worker in workers:
            if worker.exitcode is None and worker.is_alive():
                worker.terminate()
        for worker in workers:
            worker.join(timeout=1.0)

    try:
        while len(results_by_index) < len(samples):
            try:
                result = result_queue.get(timeout=0.1)
            except queue.Empty:
                crashed_workers = [worker.pid for worker in workers if worker.exitcode not in (0, None)]
                if crashed_workers:
                    _cleanup_workers()
                    raise RuntimeError(f"parallel face tracking worker failed: {crashed_workers}")

                if all(worker.exitcode is not None or not worker.is_alive() for worker in workers):
                    _cleanup_workers()
                    raise RuntimeError("parallel face tracking worker exited before producing all results")
                continue

            results_by_index[int(result["job_index"])] = dict(result["item"])

        for worker in workers:
            worker.join(timeout=1.0)
    except Exception:
        _cleanup_workers()
        raise

    crashed_workers = [worker.pid for worker in workers if worker.exitcode not in (0, None)]
    if crashed_workers:
        _cleanup_workers()
        raise RuntimeError(f"parallel face tracking worker failed: {crashed_workers}")

    return [results_by_index[index] for index in range(len(samples))]


def run_parallel_batch(
    *,
    samples,
    output_root,
    provider,
    gpu_ids,
    workers_per_gpu,
    min_clip_seconds,
    target_fps,
    continue_on_error,
    scene_summary=None,
) -> list[dict]:
    output_root = os.path.abspath(output_root)
    summary_items = _dispatch_parallel_jobs(
        samples=samples,
        output_root=output_root,
        provider=provider,
        gpu_ids=gpu_ids,
        workers_per_gpu=workers_per_gpu,
        min_clip_seconds=min_clip_seconds,
        target_fps=target_fps,
        continue_on_error=continue_on_error,
    )

    input_root_hint = ""
    input_root_hint = _infer_input_root_hint(samples)

    _rewrite_batch_summary(
        output_root,
        input_root_hint=input_root_hint,
        items=summary_items,
        scene_summary=scene_summary,
    )

    if not continue_on_error:
        for item in summary_items:
            if item.get("status") == "failed":
                raise RuntimeError(item.get("error", "parallel face tracking batch failed"))

    return summary_items


def run_streaming_parallel_batch(
    *,
    source_samples,
    output_root,
    provider,
    gpu_ids,
    workers_per_gpu,
    min_clip_seconds,
    target_fps,
    continue_on_error,
    min_scene_duration_seconds=DEFAULT_MIN_SCENE_DURATION_SECONDS,
    backend_factory=InsightFaceBackend,
) -> list[dict]:
    output_root = os.path.abspath(output_root)
    input_root_hint = _infer_input_root_hint(source_samples)
    scene_summary = _build_empty_scene_summary(source_video_count_total=len(source_samples))
    if not source_samples:
        _rewrite_batch_summary(
            output_root,
            input_root_hint=input_root_hint,
            items=[],
            scene_summary=scene_summary,
        )
        return []

    ctx = multiprocessing.get_context("spawn")
    job_queue = ctx.Queue()
    result_queue = ctx.Queue()
    worker_count = max(1, len(gpu_ids) * max(1, int(workers_per_gpu)))
    workers = []

    for gpu_id in gpu_ids:
        for slot_index in range(max(1, int(workers_per_gpu))):
            worker = ctx.Process(
                target=_worker_loop,
                kwargs={
                    "job_queue": job_queue,
                    "result_queue": result_queue,
                    "provider": provider,
                    "gpu_id": int(gpu_id),
                    "slot_index": int(slot_index),
                    "output_root": output_root,
                    "min_clip_seconds": min_clip_seconds,
                    "target_fps": target_fps,
                    "backend_factory": backend_factory,
                },
            )
            worker.start()
            workers.append(worker)

    results_by_index: dict[int, dict] = {}
    expected_results = 0
    next_job_index = 0

    def _cleanup_workers() -> None:
        for worker in workers:
            if worker.exitcode is None and worker.is_alive():
                worker.terminate()
        for worker in workers:
            worker.join(timeout=1.0)

    def _raise_if_workers_crashed(*, allow_all_idle: bool) -> None:
        crashed_workers = [worker.pid for worker in workers if worker.exitcode not in (0, None)]
        if crashed_workers:
            _cleanup_workers()
            raise RuntimeError(f"parallel face tracking worker failed: {crashed_workers}")

        if allow_all_idle:
            return

        if all(worker.exitcode is not None or not worker.is_alive() for worker in workers):
            _cleanup_workers()
            raise RuntimeError("parallel face tracking worker exited before producing all results")

    def _drain_available_results() -> None:
        while True:
            try:
                result = result_queue.get_nowait()
            except queue.Empty:
                break
            results_by_index[int(result["job_index"])] = dict(result["item"])

    try:
        for source_result in iter_source_samples_to_scene_expansions(
            source_samples,
            min_scene_duration_seconds=min_scene_duration_seconds,
        ):
            _drain_available_results()
            _raise_if_workers_crashed(allow_all_idle=True)

            current_scene_samples = list(source_result.get("scene_samples", []) or [])
            current_dropped_scenes = list(source_result.get("dropped_scenes", []) or [])
            current_failed_source = source_result.get("failed_source")

            scene_summary["scene_count_total"] += len(current_scene_samples) + len(current_dropped_scenes)
            scene_summary["scene_count_processed"] += len(current_scene_samples)
            scene_summary["scene_count_dropped"] += len(current_dropped_scenes)
            scene_summary["dropped_scenes"].extend(current_dropped_scenes)
            if isinstance(current_failed_source, dict):
                scene_summary["failed_sources"].append(dict(current_failed_source))
                scene_summary["source_video_count_failed_preprocess"] += 1

            for sample in current_scene_samples:
                prepared_sample = dict(sample)
                source_path = prepared_sample["input"]
                sample_id = prepared_sample.get("sample_id", "")
                prepared_sample["sample_uuid"] = resolve_or_create_sample_uuid(
                    output_root,
                    source_path,
                    sample_id=sample_id,
                    working_output_dir="",
                )
                job_queue.put({"job_index": next_job_index, "sample": prepared_sample})
                next_job_index += 1
                expected_results += 1

        for _ in range(worker_count):
            job_queue.put(None)

        while len(results_by_index) < expected_results:
            try:
                result = result_queue.get(timeout=0.1)
            except queue.Empty:
                _raise_if_workers_crashed(allow_all_idle=False)
                continue

            results_by_index[int(result["job_index"])] = dict(result["item"])

        for worker in workers:
            worker.join(timeout=1.0)
    except Exception:
        _cleanup_workers()
        raise

    _raise_if_workers_crashed(allow_all_idle=True)
    summary_items = [results_by_index[index] for index in range(expected_results)]

    _rewrite_batch_summary(
        output_root,
        input_root_hint=input_root_hint,
        items=summary_items,
        scene_summary=scene_summary,
    )

    if not continue_on_error:
        for item in summary_items:
            if item.get("status") == "failed":
                raise RuntimeError(item.get("error", "parallel face tracking batch failed"))

    return summary_items


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    output_root = os.path.abspath(args.output_root)
    print(
        f"[face_tracking_prescreen] Starting run with input_video={bool(args.input_video)} "
        f"input_root={bool(args.input_root)} input_list={bool(args.input_list)} output_root={output_root}"
    )
    source_samples = discover_samples(
        input_video=args.input_video,
        input_root=args.input_root,
        input_list=args.input_list,
        max_samples=args.max_samples,
    )
    print(f"[face_tracking_prescreen] Discovered {len(source_samples)} source samples")
    os.makedirs(output_root, exist_ok=True)
    input_root_hint = _infer_input_root_hint(source_samples)
    prefer_streaming_parallel = bool(source_samples) and (
        len(source_samples) > 1 or int(args.workers_per_gpu) > 1
    )
    if prefer_streaming_parallel:
        gpu_ids = parse_gpu_ids(args.gpus)
        total_workers = max(1, len(gpu_ids) * max(1, int(args.workers_per_gpu)))
        print(
            f"[face_tracking_prescreen] Launching streaming parallel face tracking with {total_workers} "
            f"worker process(es) across gpu_ids={gpu_ids}"
        )
        run_streaming_parallel_batch(
            source_samples=source_samples,
            output_root=output_root,
            provider=args.provider,
            gpu_ids=gpu_ids,
            workers_per_gpu=args.workers_per_gpu,
            min_clip_seconds=args.min_clip_seconds,
            target_fps=args.target_fps,
            continue_on_error=args.continue_on_error,
            min_scene_duration_seconds=DEFAULT_MIN_SCENE_DURATION_SECONDS,
        )
        return 0

    print("[face_tracking_prescreen] Running scene detection and scene expansion")
    scene_expansion = expand_source_samples_to_scene_samples(
        source_samples,
        min_scene_duration_seconds=DEFAULT_MIN_SCENE_DURATION_SECONDS,
    )
    scene_summary = _build_scene_summary(scene_expansion)
    prepared_scene_samples = list(scene_expansion.get("scene_samples", []) or [])
    print(
        f"[face_tracking_prescreen] Scene expansion kept {len(prepared_scene_samples)} samples "
        f"(dropped={int(scene_summary.get('scene_count_dropped', 0) if scene_summary else 0)}, "
        f"failed_sources={int(scene_summary.get('source_video_count_failed_preprocess', 0) if scene_summary else 0)})"
    )

    prepared_samples = []
    for sample in prepared_scene_samples:
        prepared_sample = dict(sample)
        source_path = prepared_sample["input"]
        sample_id = prepared_sample.get("sample_id", "")
        prepared_sample["sample_uuid"] = resolve_or_create_sample_uuid(
            output_root,
            source_path,
            sample_id=sample_id,
            working_output_dir="",
        )
        prepared_samples.append(prepared_sample)

    if not prepared_samples:
        print("[face_tracking_prescreen] No scene samples remain after scene expansion; writing empty batch summary")
        _rewrite_batch_summary(
            output_root,
            input_root_hint=input_root_hint,
            items=[],
            scene_summary=scene_summary,
        )
        return 0

    gpu_ids = parse_gpu_ids(args.gpus)
    if len(prepared_samples) == 1 and int(args.workers_per_gpu) == 1:
        print(f"[face_tracking_prescreen] Launching serial face tracking on gpu={gpu_ids[0]}")
        run_serial_batch(
            prepared_samples,
            output_root,
            args.provider,
            gpu_ids[0],
            args.min_clip_seconds,
            args.target_fps,
            args.continue_on_error,
            scene_summary=scene_summary,
        )
    else:
        total_workers = max(1, len(gpu_ids) * max(1, int(args.workers_per_gpu)))
        print(
            f"[face_tracking_prescreen] Launching parallel face tracking with {total_workers} worker process(es) "
            f"across gpu_ids={gpu_ids}"
        )
        run_parallel_batch(
            samples=prepared_samples,
            output_root=output_root,
            provider=args.provider,
            gpu_ids=gpu_ids,
            workers_per_gpu=args.workers_per_gpu,
            min_clip_seconds=args.min_clip_seconds,
            target_fps=args.target_fps,
            continue_on_error=args.continue_on_error,
            scene_summary=scene_summary,
        )
    return 0


if __name__ == "__main__":
    main()
