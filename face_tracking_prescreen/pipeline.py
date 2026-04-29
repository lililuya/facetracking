from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field

try:
    import cv2
except ImportError:
    class _MissingCV2:
        CAP_PROP_FPS = 5
        CAP_PROP_FRAME_COUNT = 7

        @staticmethod
        def VideoCapture(*args, **kwargs):
            raise ImportError("cv2 is required for video extraction")

    cv2 = _MissingCV2()

import numpy as np

from face_tracking_prescreen.face_backend import FaceDetection, bbox_iou
from face_tracking_prescreen.io_utils import write_json, write_mp4


@dataclass(frozen=True)
class FaceClipRecord:
    frame_index_in_source: int
    bbox_xyxy: tuple[int, int, int, int]
    landmarks: np.ndarray
    score: float


@dataclass(frozen=True)
class FaceTrackSegment:
    face_track_index: int
    segment_index: int
    start_frame: int
    end_frame: int
    records: list[FaceClipRecord]


@dataclass(frozen=True)
class FaceClipExtractionResult:
    kept_segments: list[FaceTrackSegment]
    dropped_segments: list[dict]


@dataclass
class _LiveTrack:
    face_track_index: int
    records: list[FaceClipRecord] = field(default_factory=list)

    @property
    def last_record(self) -> FaceClipRecord:
        return self.records[-1]


def compute_sample_indices(
    num_frames: int,
    source_fps: float | None = None,
    target_fps: float | None = None,
    *,
    max_samples: int | None = None,
) -> list[int]:
    if num_frames <= 0:
        return []
    if target_fps is not None:
        if source_fps is None or source_fps <= 0 or target_fps <= 0:
            return list(range(int(num_frames)))
        target_num = int(float(num_frames) / float(source_fps) * float(target_fps))
        if target_num <= 0:
            return [0]
        times = np.arange(0, target_num, dtype=np.float32) / float(target_fps)
        indices = np.round(times * float(source_fps)).astype(np.int32)
        indices = np.clip(indices, 0, int(num_frames) - 1)
        return indices.tolist()

    if max_samples is None or max_samples >= num_frames:
        return list(range(int(num_frames)))
    if max_samples <= 1:
        return [0]

    step = (num_frames - 1) / float(max_samples - 1)
    indices = []
    for offset in range(max_samples):
        index = int(round(offset * step))
        if not indices or index != indices[-1]:
            indices.append(index)
    return indices


def build_face_clip_id(
    sample_uuid: str,
    track_index: int | None = None,
    segment_index: int | None = None,
    *,
    face_track_index: int | None = None,
) -> str:
    resolved_track_index = face_track_index if face_track_index is not None else track_index
    if resolved_track_index is None or segment_index is None:
        raise ValueError("face_track_index/track_index and segment_index are required")
    return f"{sample_uuid}_face{int(resolved_track_index):02d}_seg{int(segment_index):03d}"


def _normalize_detection(item) -> FaceDetection:
    if isinstance(item, FaceDetection):
        return item
    return FaceDetection(
        bbox=tuple(float(value) for value in item["bbox"]),
        score=float(item.get("score", 0.0)),
        landmarks=None if item.get("landmarks") is None else np.asarray(item["landmarks"], dtype=np.float32),
    )


def _bbox_center(bbox: tuple[int, int, int, int]) -> tuple[float, float]:
    return ((float(bbox[0]) + float(bbox[2])) / 2.0, (float(bbox[1]) + float(bbox[3])) / 2.0)


def _bbox_area(bbox: tuple[int, int, int, int]) -> float:
    return float(max(0, int(bbox[2]) - int(bbox[0])) * max(0, int(bbox[3]) - int(bbox[1])))


def _is_plausible_successor(
    previous_bbox: tuple[int, int, int, int],
    current_bbox: tuple[int, int, int, int],
    *,
    min_iou: float = 0.10,
    max_center_distance_ratio: float = 0.35,
    max_area_ratio: float = 1.8,
) -> bool:
    if bbox_iou(previous_bbox, current_bbox) >= float(min_iou):
        return True
    prev_center = _bbox_center(previous_bbox)
    curr_center = _bbox_center(current_bbox)
    prev_width = max(1.0, float(previous_bbox[2] - previous_bbox[0]))
    prev_height = max(1.0, float(previous_bbox[3] - previous_bbox[1]))
    norm = max(prev_width, prev_height)
    center_distance_ratio = float(np.hypot(curr_center[0] - prev_center[0], curr_center[1] - prev_center[1])) / norm
    if center_distance_ratio > float(max_center_distance_ratio):
        return False
    prev_area = max(1.0, _bbox_area(previous_bbox))
    curr_area = max(1.0, _bbox_area(current_bbox))
    area_ratio = max(curr_area / prev_area, prev_area / curr_area)
    return area_ratio <= float(max_area_ratio)


def _record_from_detection(frame_index: int, detection: FaceDetection) -> FaceClipRecord:
    return FaceClipRecord(
        frame_index_in_source=int(frame_index),
        bbox_xyxy=tuple(int(round(value)) for value in detection.bbox),
        landmarks=(
            np.asarray(detection.landmarks, dtype=np.float32).copy()
            if detection.landmarks is not None
            else np.zeros((0, 2), dtype=np.float32)
        ),
        score=float(detection.score),
    )


def _finalize_track(track: _LiveTrack) -> FaceTrackSegment:
    return FaceTrackSegment(
        face_track_index=int(track.face_track_index),
        segment_index=1,
        start_frame=int(track.records[0].frame_index_in_source),
        end_frame=int(track.records[-1].frame_index_in_source),
        records=list(track.records),
    )


def _source_frame_count(segment: FaceTrackSegment) -> int:
    return int(segment.end_frame) - int(segment.start_frame) + 1


def extract_face_track_segments(
    detections_by_frame: list[list[FaceDetection | dict]],
    *,
    fps: float,
    min_clip_seconds: float,
    min_bbox_iou: float = 0.10,
    source_frame_indices: list[int] | None = None,
) -> FaceClipExtractionResult:
    live_tracks: list[_LiveTrack] = []
    completed_segments: list[FaceTrackSegment] = []
    dropped_segments: list[dict] = []
    next_track_index = 1
    if source_frame_indices is None:
        source_frame_indices = list(range(len(detections_by_frame)))
    if len(source_frame_indices) != len(detections_by_frame):
        raise ValueError("source_frame_indices must match detections_by_frame length")

    for sampled_frame_index, frame_detections in enumerate(detections_by_frame):
        frame_index = int(source_frame_indices[sampled_frame_index])
        detections = [_normalize_detection(item) for item in frame_detections]
        if not live_tracks:
            for detection in detections:
                live_tracks.append(_LiveTrack(next_track_index, [_record_from_detection(frame_index, detection)]))
                next_track_index += 1
            continue

        candidate_map: dict[int, list[int]] = {}
        detection_claims: dict[int, list[int]] = {}
        for track in live_tracks:
            previous_bbox = track.last_record.bbox_xyxy
            candidate_indices: list[int] = []
            for detection_index, detection in enumerate(detections):
                current_bbox = tuple(int(round(value)) for value in detection.bbox)
                if _is_plausible_successor(previous_bbox, current_bbox, min_iou=min_bbox_iou):
                    candidate_indices.append(detection_index)
            candidate_map[track.face_track_index] = candidate_indices
            for candidate_index in candidate_indices:
                detection_claims.setdefault(candidate_index, []).append(track.face_track_index)

        finalizing_track_ids: set[int] = set()
        blocked_detection_indices: set[int] = set()
        continuing_assignments: dict[int, int] = {}

        for track in live_tracks:
            candidate_indices = candidate_map.get(track.face_track_index, [])
            if len(candidate_indices) == 0:
                finalizing_track_ids.add(track.face_track_index)
                continue
            if len(candidate_indices) > 1:
                finalizing_track_ids.add(track.face_track_index)
                blocked_detection_indices.update(candidate_indices)
                dropped_segments.append(
                    {
                        "reason": "ambiguous_face_assignment",
                        "frame_index": int(frame_index),
                        "face_track_index": int(track.face_track_index),
                    }
                )
                continue
            continuing_assignments[track.face_track_index] = candidate_indices[0]

        for detection_index, claiming_track_ids in detection_claims.items():
            if len(claiming_track_ids) <= 1:
                continue
            blocked_detection_indices.add(detection_index)
            for face_track_index in claiming_track_ids:
                finalizing_track_ids.add(face_track_index)
                continuing_assignments.pop(face_track_index, None)
                dropped_segments.append(
                    {
                        "reason": "track_conflict",
                        "frame_index": int(frame_index),
                        "face_track_index": int(face_track_index),
                    }
                )

        new_live_tracks: list[_LiveTrack] = []
        used_detection_indices: set[int] = set()
        for track in live_tracks:
            if track.face_track_index in finalizing_track_ids:
                completed_segments.append(_finalize_track(track))
                continue
            detection_index = continuing_assignments.get(track.face_track_index)
            if detection_index is None or detection_index in blocked_detection_indices:
                completed_segments.append(_finalize_track(track))
                continue
            track.records.append(_record_from_detection(frame_index, detections[detection_index]))
            used_detection_indices.add(detection_index)
            new_live_tracks.append(track)

        for detection_index, detection in enumerate(detections):
            if detection_index in used_detection_indices or detection_index in blocked_detection_indices:
                continue
            new_live_tracks.append(_LiveTrack(next_track_index, [_record_from_detection(frame_index, detection)]))
            next_track_index += 1

        live_tracks = new_live_tracks

    for track in live_tracks:
        completed_segments.append(_finalize_track(track))

    safe_fps = max(float(fps), 1e-6)
    kept_segments: list[FaceTrackSegment] = []
    for segment in completed_segments:
        duration_seconds = float(_source_frame_count(segment)) / safe_fps
        if duration_seconds >= float(min_clip_seconds):
            kept_segments.append(segment)
        else:
            dropped_segments.append(
                {
                    "reason": "shorter_than_min_duration",
                    "face_track_index": int(segment.face_track_index),
                    "start_frame": int(segment.start_frame),
                    "end_frame": int(segment.end_frame),
                    "frame_count": _source_frame_count(segment),
                    "duration_seconds": duration_seconds,
                }
            )

    kept_segments.sort(key=lambda item: (item.start_frame, item.face_track_index, item.segment_index))
    return FaceClipExtractionResult(kept_segments=kept_segments, dropped_segments=dropped_segments)


def _serialize_record(record: FaceClipRecord, *, clip_frame_index: int, fps: float) -> dict:
    return {
        "frame_index_in_source": int(record.frame_index_in_source),
        "frame_index_in_clip": int(clip_frame_index),
        "timestamp_seconds": float(clip_frame_index) / float(max(fps, 1e-6)),
        "bbox_xyxy": [int(value) for value in record.bbox_xyxy],
        "landmarks": np.asarray(record.landmarks, dtype=np.float32).tolist(),
        "score": float(record.score),
    }


def _resample_segment_records(
    records: list[FaceClipRecord],
    *,
    source_fps: float,
    target_fps: float | None,
) -> list[FaceClipRecord]:
    if not records:
        return []
    if target_fps is None or float(target_fps) <= 0 or abs(float(target_fps) - float(source_fps)) < 1e-6:
        return list(records)
    sampled_indices = compute_sample_indices(
        num_frames=len(records),
        source_fps=float(source_fps),
        target_fps=float(target_fps),
    )
    if not sampled_indices:
        return [records[0]]
    return [records[int(index)] for index in sampled_indices]


def _resample_segment_frames(
    frames: list[np.ndarray],
    *,
    source_fps: float,
    target_fps: float | None,
) -> list[np.ndarray]:
    if not frames:
        return []
    if target_fps is None or float(target_fps) <= 0 or abs(float(target_fps) - float(source_fps)) < 1e-6:
        return list(frames)
    sampled_indices = compute_sample_indices(
        num_frames=len(frames),
        source_fps=float(source_fps),
        target_fps=float(target_fps),
    )
    if not sampled_indices:
        return [frames[0]]
    return [frames[int(index)] for index in sampled_indices]


def _build_scene_metadata(
    *,
    source_sample_id: str = "",
    scene_index: int | None = None,
    scene_start_frame: int | None = None,
    scene_end_frame: int | None = None,
    scene_start_seconds: float | None = None,
    scene_end_seconds: float | None = None,
    scene_duration_seconds: float | None = None,
) -> dict:
    metadata = {}
    if source_sample_id:
        metadata["source_sample_id"] = str(source_sample_id)
    if scene_index is not None:
        metadata["scene_index"] = int(scene_index)
    if scene_start_frame is not None:
        metadata["scene_start_frame"] = int(scene_start_frame)
    if scene_end_frame is not None:
        metadata["scene_end_frame"] = int(scene_end_frame)
    if scene_start_seconds is not None:
        metadata["scene_start_seconds"] = float(scene_start_seconds)
    if scene_end_seconds is not None:
        metadata["scene_end_seconds"] = float(scene_end_seconds)
    if scene_duration_seconds is not None:
        metadata["scene_duration_seconds"] = float(scene_duration_seconds)
    return metadata


def extract_face_clips_from_video(
    *,
    input_video: str,
    output_root: str,
    sample_uuid: str,
    face_backend=None,
    backend=None,
    min_clip_seconds: float,
    sample_id: str = "",
    source_sample_id: str = "",
    scene_index: int | None = None,
    scene_start_frame: int | None = None,
    scene_end_frame: int | None = None,
    scene_start_seconds: float | None = None,
    scene_end_seconds: float | None = None,
    scene_duration_seconds: float | None = None,
    target_fps: float | None = None,
    max_samples: int | None = None,
    min_bbox_iou: float = 0.10,
) -> dict:
    source_path = os.path.abspath(input_video)
    output_root = os.path.abspath(output_root)
    face_backend = face_backend if face_backend is not None else backend
    if face_backend is None:
        raise ValueError("face_backend is required")

    capture = cv2.VideoCapture(source_path)
    if not capture or not capture.isOpened():
        raise RuntimeError(f"failed to open video: {source_path}")

    try:
        fps = float(capture.get(getattr(cv2, "CAP_PROP_FPS", 5)) or 0.0)
        frames = []
        source_frame_indices = []
        resolved_scene_start_frame = 0 if scene_start_frame is None else max(0, int(scene_start_frame))
        resolved_scene_end_frame = None if scene_end_frame is None else int(scene_end_frame)
        source_frame_index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if source_frame_index < resolved_scene_start_frame:
                source_frame_index += 1
                continue
            if resolved_scene_end_frame is not None and source_frame_index > resolved_scene_end_frame:
                break
            frames.append(frame)
            source_frame_indices.append(source_frame_index)
            source_frame_index += 1
    finally:
        capture.release()

    if fps <= 0.0:
        fps = 25.0
    if not frames:
        raise RuntimeError(f"no frames available in selected scene range for source video: {source_path}")

    clip_fps = float(target_fps) if target_fps is not None and float(target_fps) > 0 else float(fps)
    detections_by_frame = []
    sampled_frame_indices = compute_sample_indices(len(frames), max_samples=max_samples)
    sampled_source_frame_indices = [int(source_frame_indices[int(index)]) for index in sampled_frame_indices]
    for frame_index in sampled_frame_indices:
        if hasattr(face_backend, "detect"):
            detections = face_backend.detect(frames[int(frame_index)])
        else:
            detections = face_backend.detect_faces(frames[int(frame_index)])
        detections_by_frame.append(list(detections))

    extraction = extract_face_track_segments(
        detections_by_frame,
        fps=fps,
        min_clip_seconds=min_clip_seconds,
        min_bbox_iou=min_bbox_iou,
        source_frame_indices=sampled_source_frame_indices,
    )

    clip_dirs = []
    clip_ids = []
    source_frame_offset = int(source_frame_indices[0]) if source_frame_indices else 0
    scene_metadata = _build_scene_metadata(
        source_sample_id=source_sample_id,
        scene_index=scene_index,
        scene_start_frame=scene_start_frame,
        scene_end_frame=scene_end_frame,
        scene_start_seconds=scene_start_seconds,
        scene_end_seconds=scene_end_seconds,
        scene_duration_seconds=scene_duration_seconds,
    )
    for segment in extraction.kept_segments:
        clip_id = build_face_clip_id(sample_uuid, face_track_index=segment.face_track_index, segment_index=segment.segment_index)
        clip_dir = os.path.join(output_root, "clips", clip_id)
        source_frame_count = _source_frame_count(segment)
        segment_start_offset = int(segment.start_frame) - source_frame_offset
        segment_end_offset = int(segment.end_frame) - source_frame_offset + 1
        source_segment_frames = frames[segment_start_offset:segment_end_offset]
        clip_records = _resample_segment_records(
            segment.records,
            source_fps=float(fps),
            target_fps=target_fps,
        )
        clip_frames = _resample_segment_frames(
            source_segment_frames,
            source_fps=float(fps),
            target_fps=target_fps,
        )
        write_mp4(os.path.join(clip_dir, "clip.mp4"), clip_frames, clip_fps)
        clip_start_frame = int(clip_records[0].frame_index_in_source) if clip_records else int(segment.start_frame)
        clip_end_frame = int(clip_records[-1].frame_index_in_source) if clip_records else int(segment.end_frame)
        write_json(
            os.path.join(clip_dir, "track.json"),
            {
                "clip_id": clip_id,
                "sample_uuid": sample_uuid,
                "sample_id": sample_id,
                "source_path": source_path,
                "source_fps": float(fps),
                "source_frame_count": source_frame_count,
                "face_track_index": segment.face_track_index,
                "segment_index": segment.segment_index,
                "fps": clip_fps,
                "records": [
                    _serialize_record(record, clip_frame_index=index, fps=clip_fps)
                    for index, record in enumerate(clip_records)
                ],
                **scene_metadata,
            },
        )
        write_json(
            os.path.join(clip_dir, "meta.json"),
            {
                "clip_id": clip_id,
                "sample_uuid": sample_uuid,
                "sample_id": sample_id,
                "source_path": source_path,
                "source_start_frame": int(segment.records[0].frame_index_in_source),
                "source_end_frame": int(segment.records[-1].frame_index_in_source),
                "source_fps": float(fps),
                "source_frame_count": source_frame_count,
                "start_frame": clip_start_frame,
                "end_frame": clip_end_frame,
                "fps": clip_fps,
                "frame_count": len(clip_records),
                "duration_seconds": float(len(clip_records)) / float(max(clip_fps, 1e-6)),
                "clip_path": os.path.join(clip_dir, "clip.mp4"),
                "track_json_path": os.path.join(clip_dir, "track.json"),
                **scene_metadata,
            },
        )
        clip_dirs.append(clip_dir)
        clip_ids.append(clip_id)

    drop_reasons = [str(item.get("reason", "unknown")) for item in extraction.dropped_segments]
    status = "completed" if clip_ids else "completed_no_clips"
    summary_item = {
        "sample_uuid": sample_uuid,
        "source_path": source_path,
        "status": status,
        "kept_clip_count": len(clip_ids),
        "clip_ids": clip_ids,
        "dropped_segment_count": len(extraction.dropped_segments),
        "drop_reasons": drop_reasons,
        "dropped_segments": list(extraction.dropped_segments),
    }
    return asdict(_PipelineResult(clip_dirs=clip_dirs, summary_item=summary_item))


@dataclass(frozen=True)
class _PipelineResult:
    clip_dirs: list[str]
    summary_item: dict
