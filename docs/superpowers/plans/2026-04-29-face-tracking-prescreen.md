# Face Tracking Prescreen Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a portable `face_tracking_prescreen/` package that can run outside this repository and produce the same `clip.mp4`, `track.json`, `meta.json`, `source_uuid_map.json`, and `batch_summary.json` outputs currently used as the SAM4D face-tracking prescreen input.

**Architecture:** Create a self-contained top-level package that embeds the minimum current face-prescreen logic: sample discovery, `InsightFace` backend, bbox-based track linking, UUID ledger handling, clip export, and a batch CLI. Keep per-video clip generation inside worker processes, but centralize `source_uuid_map.json` allocation and `batch_summary.json` aggregation in the parent process so multi-process and multi-GPU runs cannot corrupt shared root files.

**Tech Stack:** Python 3.12, `dataclasses`, `json`, `uuid`, `pathlib`/`os`, `multiprocessing`, `queue`, `opencv-python`, `numpy`, `insightface`, `onnxruntime-gpu`, `unittest`, `unittest.mock`.

---

## File Map

- Create: `face_tracking_prescreen/__init__.py`
  Responsibility: declare the portable package and expose a minimal version marker.

- Create: `face_tracking_prescreen/face_backend.py`
  Responsibility: define the face detection dataclass, `InsightFace` wrapper, and bbox IoU helper.

- Create: `face_tracking_prescreen/sample_discovery.py`
  Responsibility: handle `--input_video`, `--input_root`, `--input_list`, derive `sample_id`, and deduplicate auto-generated IDs.

- Create: `face_tracking_prescreen/io_utils.py`
  Responsibility: JSON read/write helpers, MP4 writing, UUID ledger handling, and batch summary rewriting.

- Create: `face_tracking_prescreen/pipeline.py`
  Responsibility: define clip record/track structures, build face tracks, resample frames and records, export clip packages, and return per-video summary payloads without touching the shared root summary files.

- Create: `face_tracking_prescreen/run_face_tracking_prescreen.py`
  Responsibility: parse CLI options, run serial or parallel batch processing, preassign `sample_uuid`, and aggregate results.

- Create: `face_tracking_prescreen/requirements.txt`
  Responsibility: list the minimum dependencies required to run the package on another machine.

- Create: `face_tracking_prescreen/README.md`
  Responsibility: explain installation, single-video usage, batch usage, and multi-GPU usage after copying the folder elsewhere.

- Create: `tests/refined/test_face_tracking_prescreen_sample_discovery.py`
  Responsibility: verify portable sample discovery and sample ID behavior.

- Create: `tests/refined/test_face_tracking_prescreen_io_utils.py`
  Responsibility: verify UUID reuse, summary replacement, and JSON-safe ledger behavior.

- Create: `tests/refined/test_face_tracking_prescreen_pipeline.py`
  Responsibility: verify track linking, short-segment filtering, clip ID formatting, and clip package export behavior with fake backends.

- Create: `tests/refined/test_face_tracking_prescreen_cli.py`
  Responsibility: verify CLI parsing, serial execution orchestration, and parallel summary aggregation behavior without requiring real GPUs.

## Implementation Notes

- Keep the package self-contained. Do not import `scripts.face_clip_pipeline`, `scripts.wan_face_export`, `scripts.offline_batch_helpers`, or any other repository `scripts/*` module at runtime.
- Preserve the current output names exactly. In particular, keep `track.json`, not `tracking.json`.
- Preserve `source_uuid_map.json` structure with a top-level `items` list containing `sample_uuid`, `sample_id`, `source_path`, and `working_output_dir`.
- Limit inputs to videos only. Directory mode should scan top-level `.mp4` files and skip frame folders.
- For direct portability, make the CLI runnable with `python face_tracking_prescreen/run_face_tracking_prescreen.py ...` by inserting the package directory into `sys.path` before local imports.
- Keep clip generation deterministic. Parent process allocates `sample_uuid` first, then workers write clip directories using that assigned UUID.
- Keep `pipeline.py` side-effect-light: it may write per-clip assets, but it must return a per-video `summary_item` instead of mutating `batch_summary.json` directly.
- Use `multiprocessing.get_context("spawn")` for cross-platform-safe worker startup.
- For parallel mode, use one long-lived worker process per `(gpu_id, slot_index)` pair. Each worker should instantiate one `InsightFaceBackend` and then process multiple videos assigned to that worker.

### Task 1: Create The Portable Package Skeleton And Sample Discovery

**Files:**
- Create: `face_tracking_prescreen/__init__.py`
- Create: `face_tracking_prescreen/sample_discovery.py`
- Create: `tests/refined/test_face_tracking_prescreen_sample_discovery.py`

- [ ] **Step 1: Write the failing sample discovery tests**

```python
import json
import os
import tempfile
import unittest


class FaceTrackingPrescreenSampleDiscoveryTests(unittest.TestCase):
    def test_sample_id_from_input_uses_stem_for_files(self):
        from face_tracking_prescreen.sample_discovery import sample_id_from_input

        self.assertEqual(sample_id_from_input("E:/clips/demo.mp4"), "demo")
        self.assertEqual(sample_id_from_input("E:/clips/demo_folder"), "demo_folder")

    def test_discover_samples_from_root_only_returns_top_level_mp4(self):
        from face_tracking_prescreen.sample_discovery import discover_samples

        with tempfile.TemporaryDirectory() as tmpdir:
            open(os.path.join(tmpdir, "a.mp4"), "wb").close()
            open(os.path.join(tmpdir, "b.MP4"), "wb").close()
            open(os.path.join(tmpdir, "notes.txt"), "w", encoding="utf-8").close()
            os.makedirs(os.path.join(tmpdir, "nested"), exist_ok=True)
            open(os.path.join(tmpdir, "nested", "c.mp4"), "wb").close()

            samples = discover_samples(input_root=tmpdir)

        self.assertEqual([item["sample_id"] for item in samples], ["a", "b"])
        self.assertTrue(all(item["input"].lower().endswith(".mp4") for item in samples))

    def test_discover_samples_from_input_list_supports_json_lines_and_dedupes_auto_ids(self):
        from face_tracking_prescreen.sample_discovery import discover_samples

        with tempfile.TemporaryDirectory() as tmpdir:
            input_list = os.path.join(tmpdir, "inputs.jsonl")
            with open(input_list, "w", encoding="utf-8") as handle:
                handle.write("C:/data/one.mp4\\n")
                handle.write("C:/other/one.mp4\\n")
                handle.write(json.dumps({"input": "C:/keep/two.mp4", "sample_id": "explicit_two"}) + "\\n")

            samples = discover_samples(input_list=input_list)

        self.assertEqual(
            [item["sample_id"] for item in samples],
            ["one", "one__2", "explicit_two"],
        )

    def test_discover_samples_requires_exactly_one_input_mode(self):
        from face_tracking_prescreen.sample_discovery import discover_samples

        with self.assertRaises(ValueError):
            discover_samples()

        with tempfile.TemporaryDirectory() as tmpdir:
            input_list = os.path.join(tmpdir, "inputs.txt")
            open(input_list, "w", encoding="utf-8").close()
            with self.assertRaises(ValueError):
                discover_samples(input_root=tmpdir, input_list=input_list)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run the new sample discovery tests and verify they fail because the package does not exist yet**

Run: `python -m unittest tests.refined.test_face_tracking_prescreen_sample_discovery -v`
Expected: `ModuleNotFoundError: No module named 'face_tracking_prescreen'`

- [ ] **Step 3: Create the package marker and sample discovery module**

```python
# face_tracking_prescreen/__init__.py
__all__ = ["__version__"]

__version__ = "0.1.0"
```

```python
# face_tracking_prescreen/sample_discovery.py
from __future__ import annotations

import json
import os
from collections import Counter


def sample_id_from_input(input_path: str) -> str:
    normalized = os.path.normpath(str(input_path))
    base_name = os.path.basename(normalized)
    stem, extension = os.path.splitext(base_name)
    return stem if extension else base_name


def _finalize_sample_ids(records: list[dict]) -> list[dict]:
    explicit_ids = [record["sample_id"] for record in records if record.get("_explicit_sample_id")]
    duplicate_explicit_ids = sorted(
        sample_id for sample_id, count in Counter(explicit_ids).items() if count > 1
    )
    if duplicate_explicit_ids:
        raise ValueError(
            "Duplicate explicit sample_id values are not allowed: " + ", ".join(duplicate_explicit_ids)
        )

    used_ids = set(explicit_ids)
    auto_counts: dict[str, int] = {}
    finalized: list[dict] = []
    for record in records:
        normalized = dict(record)
        sample_id = normalized["sample_id"]
        is_auto = normalized.pop("_auto_sample_id", False)
        normalized.pop("_explicit_sample_id", False)

        if is_auto:
            count = auto_counts.get(sample_id, 0)
            candidate = sample_id
            while candidate in used_ids:
                count += 1
                candidate = f"{sample_id}__{count + 1}"
            auto_counts[sample_id] = max(auto_counts.get(sample_id, 0), count)
            normalized["sample_id"] = candidate

        used_ids.add(normalized["sample_id"])
        finalized.append(normalized)
    return finalized


def load_input_list(input_list: str) -> list[dict]:
    records: list[dict] = []
    with open(input_list, "r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("{"):
                data = json.loads(line)
                input_path = str(data["input"])
                if "sample_id" in data:
                    records.append(
                        {"input": input_path, "sample_id": str(data["sample_id"]), "_explicit_sample_id": True}
                    )
                    continue
            else:
                input_path = line

            records.append(
                {"input": input_path, "sample_id": sample_id_from_input(input_path), "_auto_sample_id": True}
            )
    return _finalize_sample_ids(records)


def discover_samples(
    *,
    input_video: str = "",
    input_root: str = "",
    input_list: str = "",
    max_samples: int | None = None,
) -> list[dict]:
    selected_modes = [bool(input_video), bool(input_root), bool(input_list)]
    if sum(selected_modes) != 1:
        raise ValueError("Exactly one of input_video, input_root, or input_list must be provided")

    if input_video:
        samples = [
            {
                "input": os.path.abspath(str(input_video)),
                "sample_id": sample_id_from_input(input_video),
            }
        ]
    elif input_list:
        samples = load_input_list(input_list)
        for sample in samples:
            sample["input"] = os.path.abspath(str(sample["input"]))
    else:
        samples = []
        for entry in sorted(os.listdir(input_root)):
            full_path = os.path.join(input_root, entry)
            if os.path.isfile(full_path) and full_path.lower().endswith(".mp4"):
                samples.append(
                    {
                        "input": os.path.abspath(full_path),
                        "sample_id": sample_id_from_input(full_path),
                        "_auto_sample_id": True,
                    }
                )
        samples = _finalize_sample_ids(samples)

    if max_samples is not None:
        return samples[: int(max_samples)]
    return samples
```

- [ ] **Step 4: Run the sample discovery tests and verify they pass**

Run: `python -m unittest tests.refined.test_face_tracking_prescreen_sample_discovery -v`
Expected: `OK`

- [ ] **Step 5: Commit the package skeleton and sample discovery work**

```bash
git add face_tracking_prescreen/__init__.py face_tracking_prescreen/sample_discovery.py tests/refined/test_face_tracking_prescreen_sample_discovery.py
git commit -m "feat: add face tracking prescreen sample discovery"
```

### Task 2: Add UUID Ledger And Batch Summary Helpers

**Files:**
- Create: `face_tracking_prescreen/io_utils.py`
- Create: `tests/refined/test_face_tracking_prescreen_io_utils.py`

- [ ] **Step 1: Write failing tests for UUID reuse and batch summary replacement**

```python
import json
import os
import tempfile
import unittest


class FaceTrackingPrescreenIoUtilsTests(unittest.TestCase):
    def test_resolve_or_create_sample_uuid_reuses_existing_source_path(self):
        from face_tracking_prescreen.io_utils import resolve_or_create_sample_uuid

        with tempfile.TemporaryDirectory() as tmpdir:
            first = resolve_or_create_sample_uuid(tmpdir, "C:/data/demo.mp4", sample_id="demo")
            second = resolve_or_create_sample_uuid(tmpdir, "C:/data/demo.mp4", sample_id="demo")

            self.assertEqual(first, second)

            with open(os.path.join(tmpdir, "source_uuid_map.json"), "r", encoding="utf-8") as handle:
                payload = json.load(handle)

        self.assertEqual(len(payload["items"]), 1)
        self.assertEqual(payload["items"][0]["sample_id"], "demo")

    def test_update_batch_summary_replaces_matching_source_item(self):
        from face_tracking_prescreen.io_utils import update_face_clip_batch_summary

        with tempfile.TemporaryDirectory() as tmpdir:
            update_face_clip_batch_summary(
                tmpdir,
                input_video="C:/set/a.mp4",
                item={
                    "sample_uuid": "uuid_a",
                    "source_path": "C:/set/a.mp4",
                    "status": "completed_no_clips",
                    "kept_clip_count": 0,
                    "clip_ids": [],
                    "dropped_segment_count": 1,
                    "drop_reasons": ["shorter_than_min_duration"],
                    "dropped_segments": [{"reason": "shorter_than_min_duration"}],
                },
            )
            update_face_clip_batch_summary(
                tmpdir,
                input_video="C:/set/a.mp4",
                item={
                    "sample_uuid": "uuid_a",
                    "source_path": "C:/set/a.mp4",
                    "status": "completed",
                    "kept_clip_count": 2,
                    "clip_ids": ["clip_1", "clip_2"],
                    "dropped_segment_count": 0,
                    "drop_reasons": [],
                    "dropped_segments": [],
                },
            )

            with open(os.path.join(tmpdir, "batch_summary.json"), "r", encoding="utf-8") as handle:
                payload = json.load(handle)

        self.assertEqual(payload["video_count_total"], 1)
        self.assertEqual(payload["video_count_completed"], 1)
        self.assertEqual(payload["clip_count_kept"], 2)
        self.assertEqual(payload["items"][0]["clip_ids"], ["clip_1", "clip_2"])


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run the IO utility tests and verify they fail because the helper module does not exist yet**

Run: `python -m unittest tests.refined.test_face_tracking_prescreen_io_utils -v`
Expected: `ModuleNotFoundError` for `face_tracking_prescreen.io_utils`

- [ ] **Step 3: Implement JSON helpers, MP4 writer, UUID ledger, and batch summary**

```python
# face_tracking_prescreen/io_utils.py
from __future__ import annotations

import json
import os
import uuid

import cv2
import numpy as np


SOURCE_UUID_MAP_FILENAME = "source_uuid_map.json"


def read_json_dict(path: str) -> dict:
    if not os.path.isfile(path):
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        try:
            payload = json.load(handle)
        except json.JSONDecodeError:
            return {}
    return payload if isinstance(payload, dict) else {}


def write_json(path: str, payload, *, indent: int | None = 2) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=indent)


def write_mp4(path: str, frames: list[np.ndarray], fps: float) -> None:
    if not frames:
        raise ValueError("cannot write mp4 with no frames")
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (int(width), int(height)))
    if hasattr(writer, "isOpened") and not writer.isOpened():
        raise RuntimeError(f"failed to open clip writer: {path}")
    try:
        for frame in frames:
            writer.write(np.asarray(frame, dtype=np.uint8))
    finally:
        writer.release()


def get_source_uuid_map_path(output_root: str) -> str:
    return os.path.join(os.path.abspath(output_root), SOURCE_UUID_MAP_FILENAME)


def resolve_or_create_sample_uuid(
    output_root: str,
    source_path: str,
    *,
    sample_id: str | None = None,
    working_output_dir: str | None = None,
) -> str:
    output_root_abs = os.path.abspath(output_root)
    source_path_abs = os.path.abspath(source_path)
    mapping_path = get_source_uuid_map_path(output_root_abs)
    mapping = read_json_dict(mapping_path)
    items = mapping.get("items")
    if not isinstance(items, list):
        items = []

    for item in items:
        if not isinstance(item, dict):
            continue
        if os.path.abspath(str(item.get("source_path", ""))) != source_path_abs:
            continue
        sample_uuid = str(item.get("sample_uuid", "")).strip()
        if sample_uuid:
            return sample_uuid

    sample_uuid = uuid.uuid4().hex
    items.append(
        {
            "sample_uuid": sample_uuid,
            "sample_id": None if sample_id is None else str(sample_id),
            "source_path": source_path_abs,
            "working_output_dir": None if not working_output_dir else os.path.abspath(working_output_dir),
        }
    )
    mapping["items"] = items
    write_json(mapping_path, mapping)
    return sample_uuid


def update_face_clip_batch_summary(output_root: str, *, input_video: str, item: dict) -> None:
    summary_path = os.path.join(output_root, "batch_summary.json")
    current = read_json_dict(summary_path)
    items = [existing for existing in list(current.get("items") or []) if isinstance(existing, dict)]
    source_path = os.path.abspath(str(item.get("source_path") or input_video))
    sample_uuid = str(item.get("sample_uuid") or "").strip()

    updated_items: list[dict] = []
    replaced = False
    for existing in items:
        existing_source_path = os.path.abspath(str(existing.get("source_path") or ""))
        existing_sample_uuid = str(existing.get("sample_uuid") or "").strip()
        if existing_source_path == source_path or (sample_uuid and existing_sample_uuid == sample_uuid):
            updated_items.append(dict(item))
            replaced = True
            continue
        updated_items.append(existing)

    if not replaced:
        updated_items.append(dict(item))

    source_dirs = [
        os.path.dirname(os.path.abspath(str(existing.get("source_path") or "")))
        for existing in updated_items
        if str(existing.get("source_path") or "").strip()
    ]
    input_dir = source_dirs[0] if source_dirs else os.path.dirname(os.path.abspath(input_video))
    if source_dirs:
        try:
            input_dir = os.path.commonpath(source_dirs)
        except ValueError:
            input_dir = source_dirs[0]

    payload = {
        "input_dir": input_dir,
        "output_dir": os.path.abspath(output_root),
        "video_count_total": len(updated_items),
        "video_count_completed": sum(
            1 for existing in updated_items if str(existing.get("status") or "").strip() in {"completed", "completed_no_clips"}
        ),
        "video_count_failed": sum(
            1 for existing in updated_items if str(existing.get("status") or "").strip() == "failed"
        ),
        "clip_count_kept": sum(int(existing.get("kept_clip_count", 0) or 0) for existing in updated_items),
        "clip_count_dropped": sum(int(existing.get("dropped_segment_count", 0) or 0) for existing in updated_items),
        "items": updated_items,
    }
    write_json(summary_path, payload)
```

- [ ] **Step 4: Run the IO utility tests and verify they pass**

Run: `python -m unittest tests.refined.test_face_tracking_prescreen_io_utils -v`
Expected: `OK`

- [ ] **Step 5: Commit the UUID ledger and summary helper work**

```bash
git add face_tracking_prescreen/io_utils.py tests/refined/test_face_tracking_prescreen_io_utils.py
git commit -m "feat: add face tracking prescreen io helpers"
```

### Task 3: Port The Face Backend And Track Extraction Pipeline

**Files:**
- Create: `face_tracking_prescreen/face_backend.py`
- Create: `face_tracking_prescreen/pipeline.py`
- Create: `tests/refined/test_face_tracking_prescreen_pipeline.py`

- [ ] **Step 1: Write failing tests for track extraction, clip ID formatting, and export behavior**

```python
import os
import tempfile
import unittest
from dataclasses import dataclass
from unittest import mock

import numpy as np


@dataclass(frozen=True)
class FakeDetection:
    bbox: tuple[int, int, int, int]
    landmarks: np.ndarray
    score: float


class FaceTrackingPrescreenPipelineTests(unittest.TestCase):
    def test_build_face_clip_id_matches_current_format(self):
        from face_tracking_prescreen.pipeline import build_face_clip_id

        self.assertEqual(
            build_face_clip_id("abc123", face_track_index=1, segment_index=1),
            "abc123_face01_seg001",
        )

    def test_extract_face_track_segments_keeps_continuous_track(self):
        from face_tracking_prescreen.pipeline import extract_face_track_segments

        detections = [
            [FakeDetection((10, 10, 50, 50), np.zeros((5, 2), dtype=np.float32), 0.9)],
            [FakeDetection((12, 10, 52, 50), np.zeros((5, 2), dtype=np.float32), 0.8)],
            [FakeDetection((14, 10, 54, 50), np.zeros((5, 2), dtype=np.float32), 0.85)],
        ]

        result = extract_face_track_segments(detections, fps=25.0, min_clip_seconds=0.04)

        self.assertEqual(len(result.kept_segments), 1)
        self.assertEqual(result.kept_segments[0].start_frame, 0)
        self.assertEqual(result.kept_segments[0].end_frame, 2)

    def test_extract_face_track_segments_drops_short_track(self):
        from face_tracking_prescreen.pipeline import extract_face_track_segments

        detections = [
            [FakeDetection((10, 10, 50, 50), np.zeros((5, 2), dtype=np.float32), 0.9)],
        ]

        result = extract_face_track_segments(detections, fps=25.0, min_clip_seconds=0.20)

        self.assertEqual(len(result.kept_segments), 0)
        self.assertEqual(result.dropped_segments[0]["reason"], "shorter_than_min_duration")

    def test_extract_face_clips_from_video_writes_clip_track_and_meta(self):
        from face_tracking_prescreen.pipeline import extract_face_clips_from_video

        frames = [
            np.zeros((16, 16, 3), dtype=np.uint8),
            np.zeros((16, 16, 3), dtype=np.uint8),
        ]

        class FakeCapture:
            def __init__(self, payload):
                self._frames = [item.copy() for item in payload]
                self._index = 0

            def isOpened(self):
                return True

            def read(self):
                if self._index >= len(self._frames):
                    return False, None
                frame = self._frames[self._index]
                self._index += 1
                return True, frame

            def get(self, prop_id):
                import cv2

                if prop_id == cv2.CAP_PROP_FPS:
                    return 25.0
                return 0

            def release(self):
                return None

        class FakeBackend:
            def __init__(self):
                self._index = 0

            def detect(self, frame_bgr):
                detection = FakeDetection((1, 1, 8, 8), np.zeros((5, 2), dtype=np.float32), 0.9)
                return [detection]

        with tempfile.TemporaryDirectory() as tmpdir:
            with mock.patch("face_tracking_prescreen.pipeline.cv2.VideoCapture", return_value=FakeCapture(frames)):
                result = extract_face_clips_from_video(
                    input_video="C:/demo/input.mp4",
                    output_root=tmpdir,
                    min_clip_seconds=0.04,
                    face_backend=FakeBackend(),
                    sample_id="input",
                    sample_uuid="uuid_demo",
                )

            self.assertEqual(len(result["clip_dirs"]), 1)
            self.assertEqual(result["summary_item"]["status"], "completed")
            clip_dir = result["clip_dirs"][0]
            self.assertTrue(os.path.isfile(os.path.join(clip_dir, "track.json")))
            self.assertTrue(os.path.isfile(os.path.join(clip_dir, "meta.json")))


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run the pipeline tests and verify they fail because the backend and pipeline modules do not exist yet**

Run: `python -m unittest tests.refined.test_face_tracking_prescreen_pipeline -v`
Expected: `ModuleNotFoundError` for `face_tracking_prescreen.pipeline`

- [ ] **Step 3: Implement the face backend and track extraction pipeline**

```python
# face_tracking_prescreen/face_backend.py
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FaceDetection:
    bbox: tuple[int, int, int, int]
    landmarks: np.ndarray
    score: float


class InsightFaceBackend:
    def __init__(self, provider: str = "buffalo_l", ctx_id: int = 0):
        self.provider = str(provider)
        self.ctx_id = int(ctx_id)
        self._app = None

    def _ensure_app(self):
        if self._app is None:
            from insightface.app import FaceAnalysis

            self._app = FaceAnalysis(name=self.provider)
            self._app.prepare(ctx_id=self.ctx_id)
        return self._app

    def detect(self, frame_bgr) -> list[FaceDetection]:
        detections: list[FaceDetection] = []
        for face in self._ensure_app().get(frame_bgr):
            detections.append(
                FaceDetection(
                    bbox=tuple(int(value) for value in face.bbox.tolist()),
                    landmarks=np.asarray(face.kps, dtype=np.float32),
                    score=float(getattr(face, "det_score", 1.0)),
                )
            )
        return detections


def bbox_iou(lhs: tuple[int, int, int, int], rhs: tuple[int, int, int, int]) -> float:
    left = max(lhs[0], rhs[0])
    top = max(lhs[1], rhs[1])
    right = min(lhs[2], rhs[2])
    bottom = min(lhs[3], rhs[3])
    if right <= left or bottom <= top:
        return 0.0
    intersection = float((right - left) * (bottom - top))
    lhs_area = float(max(lhs[2] - lhs[0], 0) * max(lhs[3] - lhs[1], 0))
    rhs_area = float(max(rhs[2] - rhs[0], 0) * max(rhs[3] - rhs[1], 0))
    union = lhs_area + rhs_area - intersection
    return 0.0 if union <= 0 else intersection / union
```

```python
# face_tracking_prescreen/pipeline.py
from __future__ import annotations

from dataclasses import dataclass
import os

import cv2
import numpy as np

from face_tracking_prescreen.face_backend import FaceDetection, bbox_iou
from face_tracking_prescreen.io_utils import write_json, write_mp4


def compute_sample_indices(num_frames: int, source_fps: float, target_fps: float) -> list[int]:
    if num_frames <= 0:
        return []
    if source_fps <= 0 or target_fps <= 0:
        return list(range(int(num_frames)))
    target_num = int(float(num_frames) / float(source_fps) * float(target_fps))
    if target_num <= 0:
        return [0]
    times = np.arange(0, target_num, dtype=np.float32) / float(target_fps)
    indices = np.round(times * float(source_fps)).astype(np.int32)
    indices = np.clip(indices, 0, int(num_frames) - 1)
    return indices.tolist()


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
    records: list[FaceClipRecord]


def build_face_clip_id(sample_uuid: str, *, face_track_index: int, segment_index: int) -> str:
    return f"{str(sample_uuid)}_face{int(face_track_index):02d}_seg{int(segment_index):03d}"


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
```

```python
# continue in face_tracking_prescreen/pipeline.py
def _record_from_detection(frame_index: int, detection: FaceDetection) -> FaceClipRecord:
    return FaceClipRecord(
        frame_index_in_source=int(frame_index),
        bbox_xyxy=tuple(int(value) for value in detection.bbox),
        landmarks=np.asarray(detection.landmarks, dtype=np.float32).copy(),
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


def extract_face_track_segments(
    frame_detections: list[list[FaceDetection]],
    *,
    fps: float,
    min_clip_seconds: float,
) -> FaceClipExtractionResult:
    live_tracks: list[_LiveTrack] = []
    completed_segments: list[FaceTrackSegment] = []
    dropped_segments: list[dict] = []
    next_track_index = 1

    for frame_index, detections in enumerate(frame_detections):
        if not live_tracks:
            for detection in detections:
                live_tracks.append(_LiveTrack(next_track_index, [_record_from_detection(frame_index, detection)]))
                next_track_index += 1
            continue

        candidate_map: dict[int, list[int]] = {}
        detection_claims: dict[int, list[int]] = {}
        for track in live_tracks:
            previous_bbox = track.records[-1].bbox_xyxy
            candidate_indices: list[int] = []
            for detection_index, detection in enumerate(detections):
                if _is_plausible_successor(previous_bbox, detection.bbox):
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
        duration_seconds = float(len(segment.records)) / safe_fps
        if duration_seconds >= float(min_clip_seconds):
            kept_segments.append(segment)
        else:
            dropped_segments.append(
                {
                    "reason": "shorter_than_min_duration",
                    "face_track_index": int(segment.face_track_index),
                    "start_frame": int(segment.start_frame),
                    "end_frame": int(segment.end_frame),
                    "frame_count": len(segment.records),
                    "duration_seconds": duration_seconds,
                }
            )

    return FaceClipExtractionResult(kept_segments=kept_segments, dropped_segments=dropped_segments)
```

```python
# finish face_tracking_prescreen/pipeline.py
def _serialize_record(record: FaceClipRecord, *, clip_frame_index: int, fps: float) -> dict:
    return {
        "frame_index_in_source": int(record.frame_index_in_source),
        "frame_index_in_clip": int(clip_frame_index),
        "timestamp_seconds": float(clip_frame_index) / float(max(fps, 1e-6)),
        "bbox_xyxy": [int(value) for value in record.bbox_xyxy],
        "landmarks": np.asarray(record.landmarks, dtype=np.float32).tolist(),
        "score": float(record.score),
    }


def extract_face_clips_from_video(
    input_video: str,
    output_root: str,
    *,
    min_clip_seconds: float,
    face_backend,
    sample_id: str,
    sample_uuid: str,
    target_fps: float | None = None,
) -> dict:
    input_video = os.path.abspath(str(input_video))
    output_root = os.path.abspath(str(output_root))
    capture = cv2.VideoCapture(input_video)
    if not capture.isOpened():
        raise RuntimeError(f"failed to open video: {input_video}")

    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 0:
        fps = 25.0

    frames_bgr: list[np.ndarray] = []
    frame_detections: list[list[FaceDetection]] = []
    try:
        while True:
            ok, frame_bgr = capture.read()
            if not ok:
                break
            frames_bgr.append(np.asarray(frame_bgr, dtype=np.uint8).copy())
            frame_detections.append(list(face_backend.detect(frame_bgr)))
    finally:
        capture.release()

    extraction = extract_face_track_segments(
        frame_detections,
        fps=float(fps),
        min_clip_seconds=float(min_clip_seconds),
    )

    clip_dirs: list[str] = []
    for segment in extraction.kept_segments:
        clip_id = build_face_clip_id(sample_uuid, face_track_index=segment.face_track_index, segment_index=segment.segment_index)
        clip_dir = os.path.join(output_root, "clips", clip_id)
        clip_frames = frames_bgr[int(segment.start_frame) : int(segment.end_frame) + 1]
        clip_fps = float(target_fps) if target_fps is not None and float(target_fps) > 0 else float(fps)
        track_records = [_serialize_record(record, clip_frame_index=index, fps=clip_fps) for index, record in enumerate(segment.records)]
        meta = {
            "clip_id": clip_id,
            "sample_uuid": sample_uuid,
            "source_path": input_video,
            "source_start_frame": int(segment.records[0].frame_index_in_source),
            "source_end_frame": int(segment.records[-1].frame_index_in_source),
            "source_fps": float(fps),
            "source_frame_count": len(segment.records),
            "start_frame": int(segment.records[0].frame_index_in_source),
            "end_frame": int(segment.records[-1].frame_index_in_source),
            "fps": clip_fps,
            "frame_count": len(segment.records),
            "duration_seconds": float(len(segment.records)) / float(max(clip_fps, 1e-6)),
            "clip_path": os.path.join(clip_dir, "clip.mp4"),
            "track_json_path": os.path.join(clip_dir, "track.json"),
        }
        write_mp4(os.path.join(clip_dir, "clip.mp4"), clip_frames, fps=clip_fps)
        write_json(
            os.path.join(clip_dir, "track.json"),
            {
                "clip_id": clip_id,
                "sample_uuid": sample_uuid,
                "source_path": input_video,
                "source_fps": float(fps),
                "source_frame_count": len(segment.records),
                "fps": clip_fps,
                "records": track_records,
            },
        )
        write_json(os.path.join(clip_dir, "meta.json"), meta)
        clip_dirs.append(clip_dir)

    summary_item = {
        "sample_uuid": sample_uuid,
        "source_path": input_video,
        "status": "completed" if clip_dirs else "completed_no_clips",
        "kept_clip_count": len(extraction.kept_segments),
        "clip_ids": [os.path.basename(os.path.abspath(path)) for path in clip_dirs],
        "dropped_segment_count": len(extraction.dropped_segments),
        "drop_reasons": [str(item.get("reason", "unknown")) for item in extraction.dropped_segments],
        "dropped_segments": list(extraction.dropped_segments),
    }
    return {"clip_dirs": clip_dirs, "summary_item": summary_item}
```

- [ ] **Step 4: Run the pipeline tests and verify they pass**

Run: `python -m unittest tests.refined.test_face_tracking_prescreen_pipeline -v`
Expected: `OK`

- [ ] **Step 5: Commit the backend and pipeline work**

```bash
git add face_tracking_prescreen/face_backend.py face_tracking_prescreen/pipeline.py tests/refined/test_face_tracking_prescreen_pipeline.py
git commit -m "feat: port face tracking prescreen pipeline"
```

### Task 4: Build The CLI And Serial Batch Path

**Files:**
- Create: `face_tracking_prescreen/run_face_tracking_prescreen.py`
- Create: `tests/refined/test_face_tracking_prescreen_cli.py`

- [ ] **Step 1: Write failing CLI tests for argument parsing and serial orchestration**

```python
import argparse
import unittest
from unittest import mock


class FaceTrackingPrescreenCliTests(unittest.TestCase):
    def test_build_parser_accepts_single_input_modes(self):
        from face_tracking_prescreen.run_face_tracking_prescreen import build_parser

        parser = build_parser()
        args = parser.parse_args(["--input_video", "C:/demo.mp4", "--output_root", "C:/out"])

        self.assertEqual(args.input_video, "C:/demo.mp4")
        self.assertEqual(args.output_root, "C:/out")
        self.assertEqual(args.provider, "buffalo_l")

    def test_run_serial_batch_invokes_pipeline_for_each_sample(self):
        from face_tracking_prescreen.run_face_tracking_prescreen import run_serial_batch

        samples = [
            {"input": "C:/data/a.mp4", "sample_id": "a", "sample_uuid": "uuid_a"},
            {"input": "C:/data/b.mp4", "sample_id": "b", "sample_uuid": "uuid_b"},
        ]
        fake_backend = object()

        with mock.patch("face_tracking_prescreen.run_face_tracking_prescreen.extract_face_clips_from_video") as extract_mock:
            extract_mock.side_effect = [
                {
                    "clip_dirs": ["C:/out/clips/uuid_a_face01_seg001"],
                    "summary_item": {
                        "sample_uuid": "uuid_a",
                        "source_path": "C:/data/a.mp4",
                        "status": "completed",
                        "kept_clip_count": 1,
                        "clip_ids": ["uuid_a_face01_seg001"],
                        "dropped_segment_count": 0,
                        "drop_reasons": [],
                        "dropped_segments": [],
                    },
                },
                {
                    "clip_dirs": [],
                    "summary_item": {
                        "sample_uuid": "uuid_b",
                        "source_path": "C:/data/b.mp4",
                        "status": "completed_no_clips",
                        "kept_clip_count": 0,
                        "clip_ids": [],
                        "dropped_segment_count": 1,
                        "drop_reasons": ["shorter_than_min_duration"],
                        "dropped_segments": [{"reason": "shorter_than_min_duration"}],
                    },
                },
            ]
            items = run_serial_batch(
                samples=samples,
                output_root="C:/out",
                provider="buffalo_l",
                ctx_id=0,
                min_clip_seconds=0.2,
                target_fps=None,
                continue_on_error=False,
                backend_factory=lambda provider, ctx_id: fake_backend,
            )

        self.assertEqual(len(items), 2)
        self.assertEqual(items[0]["status"], "completed")
        self.assertEqual(items[1]["status"], "completed_no_clips")


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run the CLI tests and verify they fail because the runner module does not exist yet**

Run: `python -m unittest tests.refined.test_face_tracking_prescreen_cli -v`
Expected: `ModuleNotFoundError` for `face_tracking_prescreen.run_face_tracking_prescreen`

- [ ] **Step 3: Implement the parser, direct-run import shim, and serial execution path**

```python
# face_tracking_prescreen/run_face_tracking_prescreen.py
from __future__ import annotations

import argparse
import os
import sys


PACKAGE_ROOT = os.path.dirname(os.path.abspath(__file__))
if PACKAGE_ROOT not in sys.path:
    sys.path.append(PACKAGE_ROOT)

from face_tracking_prescreen.face_backend import InsightFaceBackend
from face_tracking_prescreen.io_utils import resolve_or_create_sample_uuid, update_face_clip_batch_summary
from face_tracking_prescreen.pipeline import extract_face_clips_from_video
from face_tracking_prescreen.sample_discovery import discover_samples


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Standalone face tracking prescreen that exports clip.mp4, track.json, meta.json, and batch_summary.json."
    )
    parser.add_argument("--input_video", type=str, default="")
    parser.add_argument("--input_root", type=str, default="")
    parser.add_argument("--input_list", type=str, default="")
    parser.add_argument("--output_root", type=str, required=True)
    parser.add_argument("--min_clip_seconds", type=float, default=0.2)
    parser.add_argument("--target_fps", type=float, default=None)
    parser.add_argument("--provider", type=str, default="buffalo_l")
    parser.add_argument("--gpus", type=str, default="0")
    parser.add_argument("--workers_per_gpu", type=int, default=1)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--continue_on_error", action="store_true")
    return parser


def run_serial_batch(
    *,
    samples: list[dict],
    output_root: str,
    provider: str,
    ctx_id: int,
    min_clip_seconds: float,
    target_fps: float | None,
    continue_on_error: bool,
    backend_factory=InsightFaceBackend,
) -> list[dict]:
    backend = backend_factory(provider=provider, ctx_id=ctx_id)
    items: list[dict] = []
    for sample in samples:
        try:
            result_payload = extract_face_clips_from_video(
                input_video=sample["input"],
                output_root=output_root,
                min_clip_seconds=min_clip_seconds,
                face_backend=backend,
                sample_id=sample["sample_id"],
                sample_uuid=sample["sample_uuid"],
                target_fps=target_fps,
            )
            item = dict(result_payload["summary_item"])
            update_face_clip_batch_summary(output_root, input_video=sample["input"], item=item)
            items.append(item)
        except Exception as exc:
            item = {
                "sample_uuid": sample["sample_uuid"],
                "source_path": sample["input"],
                "status": "failed",
                "kept_clip_count": 0,
                "clip_ids": [],
                "dropped_segment_count": 0,
                "drop_reasons": [type(exc).__name__],
                "dropped_segments": [{"reason": "failed", "error": f"{type(exc).__name__}: {exc}"}],
            }
            update_face_clip_batch_summary(output_root, input_video=sample["input"], item=item)
            items.append(item)
            if not continue_on_error:
                raise
    return items
```

```python
# continue in face_tracking_prescreen/run_face_tracking_prescreen.py
def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    samples = discover_samples(
        input_video=args.input_video,
        input_root=args.input_root,
        input_list=args.input_list,
        max_samples=args.max_samples,
    )
    os.makedirs(args.output_root, exist_ok=True)
    for sample in samples:
        sample["sample_uuid"] = resolve_or_create_sample_uuid(
            args.output_root,
            sample["input"],
            sample_id=sample["sample_id"],
            working_output_dir=None,
        )

    run_serial_batch(
        samples=samples,
        output_root=args.output_root,
        provider=args.provider,
        ctx_id=int(str(args.gpus).split(",")[0]),
        min_clip_seconds=float(args.min_clip_seconds),
        target_fps=args.target_fps,
        continue_on_error=bool(args.continue_on_error),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Run the CLI tests and verify they pass**

Run: `python -m unittest tests.refined.test_face_tracking_prescreen_cli -v`
Expected: `OK`

- [ ] **Step 5: Run the entry-point help and verify the CLI is wired correctly**

Run: `python face_tracking_prescreen/run_face_tracking_prescreen.py --help`
Expected: usage text showing `--input_video`, `--input_root`, `--input_list`, `--output_root`, `--gpus`, and `--workers_per_gpu`

- [ ] **Step 6: Commit the CLI and serial execution work**

```bash
git add face_tracking_prescreen/run_face_tracking_prescreen.py tests/refined/test_face_tracking_prescreen_cli.py
git commit -m "feat: add face tracking prescreen cli"
```

### Task 5: Add Parent-Coordinated Multi-Process Multi-GPU Batch Execution

**Files:**
- Modify: `face_tracking_prescreen/run_face_tracking_prescreen.py`
- Modify: `tests/refined/test_face_tracking_prescreen_cli.py`

- [ ] **Step 1: Extend the CLI tests with a parent-aggregated parallel batch case**

```python
    def test_run_parallel_batch_aggregates_results_in_parent_process(self):
        from face_tracking_prescreen.run_face_tracking_prescreen import run_parallel_batch

        samples = [
            {"input": "C:/data/a.mp4", "sample_id": "a", "sample_uuid": "uuid_a"},
            {"input": "C:/data/b.mp4", "sample_id": "b", "sample_uuid": "uuid_b"},
        ]
        fake_results = [
            {
                "sample_uuid": "uuid_a",
                "source_path": "C:/data/a.mp4",
                "status": "completed",
                "kept_clip_count": 1,
                "clip_ids": ["uuid_a_face01_seg001"],
                "dropped_segment_count": 0,
                "drop_reasons": [],
                "dropped_segments": [],
            },
            {
                "sample_uuid": "uuid_b",
                "source_path": "C:/data/b.mp4",
                "status": "completed_no_clips",
                "kept_clip_count": 0,
                "clip_ids": [],
                "dropped_segment_count": 1,
                "drop_reasons": ["shorter_than_min_duration"],
                "dropped_segments": [{"reason": "shorter_than_min_duration"}],
            },
        ]

        with mock.patch("face_tracking_prescreen.run_face_tracking_prescreen._dispatch_parallel_jobs", return_value=fake_results):
            results = run_parallel_batch(
                samples=samples,
                output_root="C:/out",
                provider="buffalo_l",
                gpu_ids=[0, 1],
                workers_per_gpu=1,
                min_clip_seconds=0.2,
                target_fps=None,
                continue_on_error=False,
            )

        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["status"], "completed")
        self.assertEqual(results[1]["status"], "completed_no_clips")
```

- [ ] **Step 2: Run the CLI tests and verify the new parallel test fails because the functions do not exist yet**

Run: `python -m unittest tests.refined.test_face_tracking_prescreen_cli -v`
Expected: `AttributeError` for `run_parallel_batch` or `_dispatch_parallel_jobs`

- [ ] **Step 3: Implement worker queues, GPU binding, and parent-side summary rewriting**

```python
# add to face_tracking_prescreen/io_utils.py
def rewrite_batch_summary_from_items(output_root: str, *, input_root_hint: str, items: list[dict]) -> None:
    source_dirs = [
        os.path.dirname(os.path.abspath(str(existing.get("source_path") or "")))
        for existing in items
        if str(existing.get("source_path") or "").strip()
    ]
    input_dir = input_root_hint
    if source_dirs:
        try:
            input_dir = os.path.commonpath(source_dirs)
        except ValueError:
            input_dir = source_dirs[0]

    payload = {
        "input_dir": input_dir,
        "output_dir": os.path.abspath(output_root),
        "video_count_total": len(items),
        "video_count_completed": sum(
            1 for existing in items if str(existing.get("status") or "").strip() in {"completed", "completed_no_clips"}
        ),
        "video_count_failed": sum(
            1 for existing in items if str(existing.get("status") or "").strip() == "failed"
        ),
        "clip_count_kept": sum(int(existing.get("kept_clip_count", 0) or 0) for existing in items),
        "clip_count_dropped": sum(int(existing.get("dropped_segment_count", 0) or 0) for existing in items),
        "items": items,
    }
    write_json(os.path.join(output_root, "batch_summary.json"), payload)
```

```python
# add to face_tracking_prescreen/run_face_tracking_prescreen.py
import multiprocessing as mp
import queue

from face_tracking_prescreen.io_utils import rewrite_batch_summary_from_items


def parse_gpu_ids(raw_value: str) -> list[int]:
    tokens = [item.strip() for item in str(raw_value).split(",") if item.strip()]
    return [int(token) for token in tokens] if tokens else [0]


def _worker_loop(task_queue, result_queue, *, provider: str, gpu_id: int, min_clip_seconds: float, target_fps: float | None):
    backend = InsightFaceBackend(provider=provider, ctx_id=gpu_id)
    while True:
        task = task_queue.get()
        if task is None:
            break
        sample, output_root = task
        try:
            result_payload = extract_face_clips_from_video(
                input_video=sample["input"],
                output_root=output_root,
                min_clip_seconds=min_clip_seconds,
                face_backend=backend,
                sample_id=sample["sample_id"],
                sample_uuid=sample["sample_uuid"],
                target_fps=target_fps,
            )
            result_queue.put(dict(result_payload["summary_item"]))
        except Exception as exc:
            result_queue.put(
                {
                    "sample_uuid": sample["sample_uuid"],
                    "source_path": sample["input"],
                    "status": "failed",
                    "kept_clip_count": 0,
                    "clip_ids": [],
                    "dropped_segment_count": 0,
                    "drop_reasons": [type(exc).__name__],
                    "dropped_segments": [{"reason": "failed", "error": f"{type(exc).__name__}: {exc}"}],
                }
            )
```

```python
# continue in face_tracking_prescreen/run_face_tracking_prescreen.py
def _dispatch_parallel_jobs(
    *,
    samples: list[dict],
    output_root: str,
    provider: str,
    gpu_ids: list[int],
    workers_per_gpu: int,
    min_clip_seconds: float,
    target_fps: float | None,
) -> list[dict]:
    ctx = mp.get_context("spawn")
    worker_specs = [(gpu_id, worker_index) for gpu_id in gpu_ids for worker_index in range(int(workers_per_gpu))]
    task_queues = []
    processes = []
    result_queue = ctx.Queue()
    for gpu_id, _worker_index in worker_specs:
        task_queue = ctx.Queue()
        process = ctx.Process(
            target=_worker_loop,
            kwargs={
                "task_queue": task_queue,
                "result_queue": result_queue,
                "provider": provider,
                "gpu_id": gpu_id,
                "min_clip_seconds": min_clip_seconds,
                "target_fps": target_fps,
            },
        )
        process.start()
        task_queues.append(task_queue)
        processes.append(process)

    try:
        for index, sample in enumerate(samples):
            task_queues[index % len(task_queues)].put((sample, output_root))

        for task_queue in task_queues:
            task_queue.put(None)

        results = []
        for _ in samples:
            results.append(result_queue.get())
        return results
    finally:
        for process in processes:
            process.join()


def run_parallel_batch(
    *,
    samples: list[dict],
    output_root: str,
    provider: str,
    gpu_ids: list[int],
    workers_per_gpu: int,
    min_clip_seconds: float,
    target_fps: float | None,
    continue_on_error: bool,
) -> list[dict]:
    results = _dispatch_parallel_jobs(
        samples=samples,
        output_root=output_root,
        provider=provider,
        gpu_ids=gpu_ids,
        workers_per_gpu=workers_per_gpu,
        min_clip_seconds=min_clip_seconds,
        target_fps=target_fps,
    )
    rewrite_batch_summary_from_items(
        output_root,
        input_root_hint=os.path.dirname(os.path.abspath(samples[0]["input"])) if samples else "",
        items=results,
    )
    if not continue_on_error:
        for item in results:
            if item["status"] == "failed":
                raise RuntimeError(f"Stopping batch on failed sample: {item['source_path']}")
    return results
```

```python
# update main() in face_tracking_prescreen/run_face_tracking_prescreen.py
    gpu_ids = parse_gpu_ids(args.gpus)
    if len(samples) == 1 and int(args.workers_per_gpu) == 1:
        run_serial_batch(
            samples=samples,
            output_root=args.output_root,
            provider=args.provider,
            ctx_id=gpu_ids[0],
            min_clip_seconds=float(args.min_clip_seconds),
            target_fps=args.target_fps,
            continue_on_error=bool(args.continue_on_error),
        )
    else:
        run_parallel_batch(
            samples=samples,
            output_root=args.output_root,
            provider=args.provider,
            gpu_ids=gpu_ids,
            workers_per_gpu=int(args.workers_per_gpu),
            min_clip_seconds=float(args.min_clip_seconds),
            target_fps=args.target_fps,
            continue_on_error=bool(args.continue_on_error),
        )
```

- [ ] **Step 4: Run the CLI tests and verify they pass, including the parallel aggregation case**

Run: `python -m unittest tests.refined.test_face_tracking_prescreen_cli -v`
Expected: `OK`

- [ ] **Step 5: Commit the parallel multi-GPU scheduling work**

```bash
git add face_tracking_prescreen/io_utils.py face_tracking_prescreen/run_face_tracking_prescreen.py tests/refined/test_face_tracking_prescreen_cli.py
git commit -m "feat: add face tracking prescreen multi gpu batching"
```

### Task 6: Add Portable Packaging Docs And Final Verification

**Files:**
- Create: `face_tracking_prescreen/requirements.txt`
- Create: `face_tracking_prescreen/README.md`

- [ ] **Step 1: Write the package dependency file**

```text
# face_tracking_prescreen/requirements.txt
numpy
opencv-python
insightface
onnxruntime-gpu
```

- [ ] **Step 2: Write the portable package README**

````markdown
# Face Tracking Prescreen

Portable standalone face-tracking prescreen for later SAM4D processing.

## Install

```bash
python -m pip install -r face_tracking_prescreen/requirements.txt
```

## Single Video

```bash
python face_tracking_prescreen/run_face_tracking_prescreen.py \
  --input_video "E:/videos/demo.mp4" \
  --output_root "E:/prescreen_out"
```

## Batch Root

```bash
python face_tracking_prescreen/run_face_tracking_prescreen.py \
  --input_root "E:/videos" \
  --output_root "E:/prescreen_out" \
  --min_clip_seconds 0.2 \
  --gpus 0,1 \
  --workers_per_gpu 2 \
  --continue_on_error
```

## Outputs

- `source_uuid_map.json`
- `batch_summary.json`
- `clips/<clip_id>/clip.mp4`
- `clips/<clip_id>/track.json`
- `clips/<clip_id>/meta.json`
````

- [ ] **Step 3: Run the focused standalone package tests**

Run: `python -m unittest tests.refined.test_face_tracking_prescreen_sample_discovery tests.refined.test_face_tracking_prescreen_io_utils tests.refined.test_face_tracking_prescreen_pipeline tests.refined.test_face_tracking_prescreen_cli -v`
Expected: all tests `OK`

- [ ] **Step 4: Run the entry-point help one more time from the portable package path**

Run: `python face_tracking_prescreen/run_face_tracking_prescreen.py --help`
Expected: usage text printed without import errors

- [ ] **Step 5: Commit the portable package docs and verification results**

```bash
git add face_tracking_prescreen/requirements.txt face_tracking_prescreen/README.md
git commit -m "docs: add face tracking prescreen usage"
```

## Self-Review

- Spec coverage: the plan covers the required standalone directory, matching output contract, serial and parallel batch paths, and portability docs.
- Placeholder scan: there are no `TODO`, `TBD`, or “implement later” placeholders in the plan tasks.
- Type consistency: the planned public names are consistent across tasks: `discover_samples`, `resolve_or_create_sample_uuid`, `update_face_clip_batch_summary`, `rewrite_batch_summary_from_items`, `extract_face_track_segments`, `extract_face_clips_from_video`, `run_serial_batch`, and `run_parallel_batch`. The per-video export contract is a dict with `clip_dirs` and `summary_item` in both serial and parallel paths.
