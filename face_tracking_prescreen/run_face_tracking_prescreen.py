from __future__ import annotations

import argparse
import os
import sys


if __package__ is None or __package__ == "":
    _PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _PACKAGE_ROOT not in sys.path:
        sys.path.insert(0, _PACKAGE_ROOT)

    from face_tracking_prescreen.face_backend import InsightFaceBackend
    from face_tracking_prescreen.io_utils import (
        resolve_or_create_sample_uuid,
        update_face_clip_batch_summary,
    )
    from face_tracking_prescreen.pipeline import extract_face_clips_from_video
    from face_tracking_prescreen.sample_discovery import discover_samples
else:
    from .face_backend import InsightFaceBackend
    from .io_utils import resolve_or_create_sample_uuid, update_face_clip_batch_summary
    from .pipeline import extract_face_clips_from_video
    from .sample_discovery import discover_samples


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
    tokens = [token.strip() for token in str(gpus).split(",") if token.strip()]
    if not tokens:
        return 0
    try:
        return int(tokens[0])
    except ValueError:
        return 0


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


def run_serial_batch(
    samples,
    output_root,
    provider,
    ctx_id,
    min_clip_seconds,
    target_fps,
    continue_on_error,
    backend_factory=InsightFaceBackend,
) -> list[dict]:
    output_root = os.path.abspath(output_root)
    backend = backend_factory(provider=provider, ctx_id=ctx_id)
    summary_items: list[dict] = []
    for sample in samples:
        source_path = sample["input"]
        sample_id = sample.get("sample_id", "")
        sample_uuid = sample["sample_uuid"]
        sample_output_root = os.path.join(output_root, "samples", sample_uuid)

        try:
            result = extract_face_clips_from_video(
                input_video=source_path,
                output_root=sample_output_root,
                sample_uuid=sample_uuid,
                face_backend=backend,
                sample_id=sample_id,
                min_clip_seconds=min_clip_seconds,
                target_fps=target_fps,
            )
            summary_item = result["summary_item"]
        except Exception as exc:
            summary_item = _build_failed_summary_item(
                sample_uuid=sample_uuid,
                source_path=source_path,
                error=exc,
            )
            update_face_clip_batch_summary(
                output_root,
                input_video=source_path,
                item=summary_item,
            )
            summary_items.append(summary_item)
            if not continue_on_error:
                raise
            continue

        update_face_clip_batch_summary(
            output_root,
            input_video=source_path,
            item=summary_item,
        )
        summary_items.append(summary_item)

    return summary_items


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    output_root = os.path.abspath(args.output_root)
    samples = discover_samples(
        input_video=args.input_video,
        input_root=args.input_root,
        input_list=args.input_list,
        max_samples=args.max_samples,
    )
    os.makedirs(output_root, exist_ok=True)

    prepared_samples = []
    for sample in samples:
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

    run_serial_batch(
        prepared_samples,
        output_root,
        args.provider,
        _resolve_ctx_id(args.gpus),
        args.min_clip_seconds,
        args.target_fps,
        args.continue_on_error,
    )
    return 0


if __name__ == "__main__":
    main()
