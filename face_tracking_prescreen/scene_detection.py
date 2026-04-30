from __future__ import annotations

import os

try:
    import cv2
except ImportError:
    class _MissingCV2:
        CAP_PROP_FPS = 5
        CAP_PROP_FRAME_COUNT = 7

        @staticmethod
        def VideoCapture(*args, **kwargs):
            raise ImportError("cv2 is required for scene detection")

    cv2 = _MissingCV2()


def build_scene_sample_id(source_sample_id: str, scene_index: int) -> str:
    return f"{str(source_sample_id)}__scene{int(scene_index):03d}"


def _read_video_metadata(input_path: str) -> dict[str, float | int]:
    source_path = os.path.abspath(str(input_path))
    capture = cv2.VideoCapture(source_path)
    if not capture or not capture.isOpened():
        raise RuntimeError(f"failed to open video for scene detection: {source_path}")

    try:
        source_fps = float(capture.get(getattr(cv2, "CAP_PROP_FPS", 5)) or 0.0)
        frame_count = int(round(float(capture.get(getattr(cv2, "CAP_PROP_FRAME_COUNT", 7)) or 0.0)))
    finally:
        capture.release()

    if source_fps <= 0.0:
        source_fps = 25.0
    if frame_count <= 0:
        raise RuntimeError(f"failed to read frame count for scene detection: {source_path}")

    return {
        "source_path": source_path,
        "source_fps": float(source_fps),
        "source_frame_count": int(frame_count),
    }


def _scene_record_from_bounds(
    *,
    scene_index: int,
    start_frame: int,
    end_frame_inclusive: int,
    source_fps: float,
) -> dict[str, float | int]:
    if end_frame_inclusive < start_frame:
        end_frame_inclusive = start_frame
    duration_frames = int(end_frame_inclusive) - int(start_frame) + 1
    return {
        "scene_index": int(scene_index),
        "scene_start_frame": int(start_frame),
        "scene_end_frame": int(end_frame_inclusive),
        "scene_start_seconds": float(start_frame) / float(max(source_fps, 1e-6)),
        "scene_end_seconds": float(end_frame_inclusive + 1) / float(max(source_fps, 1e-6)),
        "scene_duration_seconds": float(duration_frames) / float(max(source_fps, 1e-6)),
    }


def _full_video_scene(source_fps: float, source_frame_count: int) -> list[dict[str, float | int]]:
    return [
        _scene_record_from_bounds(
            scene_index=1,
            start_frame=0,
            end_frame_inclusive=max(0, int(source_frame_count) - 1),
            source_fps=float(source_fps),
        )
    ]


def detect_scenes_for_video(input_path: str) -> dict[str, object]:
    metadata = _read_video_metadata(input_path)
    source_path = str(metadata["source_path"])
    source_fps = float(metadata["source_fps"])
    source_frame_count = int(metadata["source_frame_count"])

    try:
        from scenedetect import SceneManager, open_video
        from scenedetect.detectors import ContentDetector
    except ImportError as exc:
        raise RuntimeError(
            "PySceneDetect is required for scene splitting. Install face_tracking_prescreen/requirements.txt."
        ) from exc

    video = open_video(source_path)
    scene_manager = SceneManager()
    scene_manager.add_detector(ContentDetector())
    scene_manager.detect_scenes(video=video)
    scene_list = list(scene_manager.get_scene_list())
    if not scene_list:
        scenes = _full_video_scene(source_fps, source_frame_count)
        return {
            "source_path": source_path,
            "source_fps": source_fps,
            "source_frame_count": source_frame_count,
            "scenes": scenes,
        }

    scenes: list[dict[str, float | int]] = []
    for scene_index, (start_time, end_time) in enumerate(scene_list, start=1):
        start_frame = int(start_time.get_frames())
        end_frame_exclusive = int(end_time.get_frames())
        if end_frame_exclusive <= start_frame:
            end_frame_exclusive = start_frame + 1
        end_frame_inclusive = min(source_frame_count - 1, end_frame_exclusive - 1)
        scenes.append(
            _scene_record_from_bounds(
                scene_index=scene_index,
                start_frame=start_frame,
                end_frame_inclusive=end_frame_inclusive,
                source_fps=source_fps,
            )
        )

    return {
        "source_path": source_path,
        "source_fps": source_fps,
        "source_frame_count": source_frame_count,
        "scenes": scenes,
    }


def _expand_single_source_sample_to_scene_result(
    source_sample: dict,
    *,
    min_scene_duration_seconds: float = 5.0,
) -> dict[str, object]:
    source_path = os.path.abspath(str(source_sample["input"]))
    source_sample_id = str(source_sample.get("sample_id", ""))

    try:
        scene_result = detect_scenes_for_video(source_path)
    except Exception as exc:
        return {
            "source_path": source_path,
            "source_sample_id": source_sample_id,
            "scene_samples": [],
            "dropped_scenes": [],
            "failed_source": {
                "source_path": source_path,
                "source_sample_id": source_sample_id,
                "reason": "scene_detection_failed",
                "error": str(exc),
            },
        }

    scene_samples: list[dict] = []
    dropped_scenes: list[dict] = []
    for scene in scene_result.get("scenes", []):
        scene_sample = {
            "input": source_path,
            "sample_id": build_scene_sample_id(source_sample_id, int(scene["scene_index"])),
            "source_sample_id": source_sample_id,
            "scene_index": int(scene["scene_index"]),
            "scene_start_frame": int(scene["scene_start_frame"]),
            "scene_end_frame": int(scene["scene_end_frame"]),
            "scene_start_seconds": float(scene["scene_start_seconds"]),
            "scene_end_seconds": float(scene["scene_end_seconds"]),
            "scene_duration_seconds": float(scene["scene_duration_seconds"]),
        }
        if float(scene_sample["scene_duration_seconds"]) < float(min_scene_duration_seconds):
            dropped_scenes.append(
                {
                    **scene_sample,
                    "reason": "shorter_than_min_scene_duration",
                }
            )
            continue
        scene_samples.append(scene_sample)

    return {
        "source_path": source_path,
        "source_sample_id": source_sample_id,
        "scene_samples": scene_samples,
        "dropped_scenes": dropped_scenes,
        "failed_source": None,
    }


def iter_source_samples_to_scene_expansions(
    source_samples: list[dict],
    *,
    min_scene_duration_seconds: float = 5.0,
):
    for source_sample in source_samples:
        yield _expand_single_source_sample_to_scene_result(
            source_sample,
            min_scene_duration_seconds=min_scene_duration_seconds,
        )


def expand_source_samples_to_scene_samples(
    source_samples: list[dict],
    *,
    min_scene_duration_seconds: float = 5.0,
) -> dict[str, object]:
    scene_samples: list[dict] = []
    dropped_scenes: list[dict] = []
    failed_sources: list[dict] = []
    source_video_count_total = len(source_samples)
    scene_count_total = 0

    for source_result in iter_source_samples_to_scene_expansions(
        source_samples,
        min_scene_duration_seconds=min_scene_duration_seconds,
    ):
        current_scene_samples = list(source_result.get("scene_samples", []) or [])
        current_dropped_scenes = list(source_result.get("dropped_scenes", []) or [])
        current_failed_source = source_result.get("failed_source")

        scene_samples.extend(current_scene_samples)
        dropped_scenes.extend(current_dropped_scenes)
        scene_count_total += len(current_scene_samples) + len(current_dropped_scenes)
        if isinstance(current_failed_source, dict):
            failed_sources.append(dict(current_failed_source))

    return {
        "scene_samples": scene_samples,
        "dropped_scenes": dropped_scenes,
        "failed_sources": failed_sources,
        "source_video_count_total": int(source_video_count_total),
        "source_video_count_failed_preprocess": len(failed_sources),
        "scene_count_total": int(scene_count_total),
        "scene_count_processed": len(scene_samples),
        "scene_count_dropped": len(dropped_scenes),
    }
