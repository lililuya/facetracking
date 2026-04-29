import json
import os
import uuid

import numpy as np


SOURCE_UUID_MAP_FILENAME = "source_uuid_map.json"
FACE_CLIP_BATCH_SUMMARY_FILENAME = "batch_summary.json"
COMPLETED_STATUSES = {"completed", "completed_no_clips"}


def read_json_dict(path: str) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {}

    if isinstance(payload, dict):
        return payload
    return {}


def write_json(path: str, payload, *, indent: int | None = 2) -> None:
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)

    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=indent)
        handle.write("\n")


def write_mp4(path: str, frames: list[np.ndarray], fps: float) -> None:
    import cv2

    if not frames:
        raise ValueError("frames must not be empty")

    height, width = frames[0].shape[:2]
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)

    writer = cv2.VideoWriter(
        path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    try:
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()


def get_source_uuid_map_path(output_root: str) -> str:
    return os.path.join(os.path.abspath(output_root), SOURCE_UUID_MAP_FILENAME)


def _is_scene_sample_id(sample_id: str | None) -> bool:
    return "__scene" in str(sample_id or "")


def resolve_or_create_sample_uuid(
    output_root: str,
    source_path: str,
    *,
    sample_id: str | None = None,
    working_output_dir: str | None = None,
) -> str:
    source_path = os.path.abspath(source_path)
    map_path = get_source_uuid_map_path(output_root)
    payload = read_json_dict(map_path)
    items = payload.get("items", [])
    if not isinstance(items, list):
        items = []

    matched_index = None
    sample_uuid = ""
    normalized_sample_id = sample_id if sample_id is not None else ""
    source_matches: list[tuple[int, dict]] = []

    for index, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        if os.path.abspath(item.get("source_path", "")) == source_path:
            source_matches.append((index, item))
            if normalized_sample_id and str(item.get("sample_id", "")) == str(normalized_sample_id):
                matched_index = index
                sample_uuid = item.get("sample_uuid", "")
                break

    if not sample_uuid and not _is_scene_sample_id(normalized_sample_id) and len(source_matches) == 1:
        index, item = source_matches[0]
        if not _is_scene_sample_id(item.get("sample_id", "")):
            matched_index = index
            sample_uuid = item.get("sample_uuid", "")

    if not sample_uuid:
        sample_uuid = uuid.uuid4().hex

    record = {
        "sample_uuid": sample_uuid,
        "sample_id": normalized_sample_id,
        "source_path": source_path,
        "working_output_dir": working_output_dir if working_output_dir is not None else "",
    }

    if matched_index is None:
        items.append(record)
    else:
        items[matched_index] = record

    write_json(map_path, {"items": items})
    return sample_uuid


def update_face_clip_batch_summary(output_root: str, *, input_video: str, item: dict) -> None:
    output_root = os.path.abspath(output_root)
    summary_path = os.path.join(output_root, FACE_CLIP_BATCH_SUMMARY_FILENAME)
    payload = read_json_dict(summary_path)
    items = payload.get("items", [])
    if not isinstance(items, list):
        items = []

    normalized_item = dict(item)
    if "source_path" in normalized_item:
        normalized_item["source_path"] = os.path.abspath(normalized_item["source_path"])

    filtered_items = []
    insert_index = None
    for existing in items:
        if not isinstance(existing, dict):
            filtered_items.append(existing)
            continue

        existing_source_path = os.path.abspath(existing.get("source_path", ""))
        existing_sample_uuid = existing.get("sample_uuid")
        matches_source_path = (
            bool(normalized_item.get("source_path"))
            and existing_source_path == normalized_item.get("source_path")
        )
        matches_sample_uuid = (
            bool(normalized_item.get("sample_uuid"))
            and existing_sample_uuid == normalized_item.get("sample_uuid")
        )

        if matches_source_path or matches_sample_uuid:
            if insert_index is None:
                insert_index = len(filtered_items)
            continue

        filtered_items.append(existing)

    items = filtered_items
    if insert_index is None:
        items.append(normalized_item)
    else:
        items.insert(insert_index, normalized_item)

    source_dirs = []
    for existing in items:
        if not isinstance(existing, dict):
            continue
        source_path = existing.get("source_path", "")
        if not source_path:
            continue
        source_dirs.append(os.path.dirname(os.path.abspath(source_path)))

    if source_dirs:
        try:
            input_dir = os.path.commonpath(source_dirs)
        except ValueError:
            input_dir = source_dirs[0]
    else:
        input_dir = os.path.dirname(os.path.abspath(input_video))

    summary = {
        "input_dir": input_dir,
        "output_dir": output_root,
        "items": items,
        "video_count_total": len(items),
        "video_count_completed": sum(
            1 for existing in items if isinstance(existing, dict) and existing.get("status") in COMPLETED_STATUSES
        ),
        "video_count_failed": sum(
            1 for existing in items if isinstance(existing, dict) and existing.get("status") == "failed"
        ),
        "clip_count_kept": sum(
            int(existing.get("kept_clip_count", 0) or 0) for existing in items if isinstance(existing, dict)
        ),
        "clip_count_dropped": sum(
            int(existing.get("dropped_segment_count", 0) or 0) for existing in items if isinstance(existing, dict)
        ),
    }
    write_json(summary_path, summary)


def _normalize_records_with_source_paths(records) -> list[dict]:
    normalized_records: list[dict] = []
    if not isinstance(records, list):
        return normalized_records

    for item in records:
        if not isinstance(item, dict):
            continue
        normalized_item = dict(item)
        source_path = normalized_item.get("source_path", "")
        if source_path:
            normalized_item["source_path"] = os.path.abspath(source_path)
        normalized_records.append(normalized_item)
    return normalized_records


def rewrite_batch_summary_from_items(
    output_root: str,
    *,
    input_root_hint: str,
    items: list[dict],
    scene_summary: dict | None = None,
) -> None:
    output_root = os.path.abspath(output_root)
    normalized_items: list[dict] = []
    source_dirs: list[str] = []

    for item in items:
        if not isinstance(item, dict):
            continue
        normalized_item = dict(item)
        source_path = normalized_item.get("source_path", "")
        if source_path:
            normalized_source_path = os.path.abspath(source_path)
            normalized_item["source_path"] = normalized_source_path
            source_dirs.append(os.path.dirname(normalized_source_path))
        normalized_items.append(normalized_item)

    if source_dirs:
        try:
            input_dir = os.path.commonpath(source_dirs)
        except ValueError:
            input_dir = source_dirs[0]
    else:
        input_dir = os.path.abspath(input_root_hint) if input_root_hint else ""

    summary = {
        "input_dir": input_dir,
        "output_dir": output_root,
        "items": normalized_items,
        "video_count_total": len(normalized_items),
        "video_count_completed": sum(
            1
            for existing in normalized_items
            if isinstance(existing, dict) and existing.get("status") in COMPLETED_STATUSES
        ),
        "video_count_failed": sum(
            1
            for existing in normalized_items
            if isinstance(existing, dict) and existing.get("status") == "failed"
        ),
        "clip_count_kept": sum(
            int(existing.get("kept_clip_count", 0) or 0)
            for existing in normalized_items
            if isinstance(existing, dict)
        ),
        "clip_count_dropped": sum(
            int(existing.get("dropped_segment_count", 0) or 0)
            for existing in normalized_items
            if isinstance(existing, dict)
        ),
    }
    if isinstance(scene_summary, dict) and scene_summary:
        normalized_scene_summary = dict(scene_summary)
        normalized_scene_summary["dropped_scenes"] = _normalize_records_with_source_paths(
            normalized_scene_summary.get("dropped_scenes", [])
        )
        normalized_scene_summary["failed_sources"] = _normalize_records_with_source_paths(
            normalized_scene_summary.get("failed_sources", [])
        )
        summary.update(normalized_scene_summary)
    write_json(os.path.join(output_root, FACE_CLIP_BATCH_SUMMARY_FILENAME), summary)
