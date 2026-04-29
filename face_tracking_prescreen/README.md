# Face Tracking Prescreen

`face_tracking_prescreen` is a portable standalone package that scans one or more MP4 videos, runs InsightFace-based face detection and simple bbox-linked tracking, and exports per-face clip packages for downstream processing.

The package is designed to be copied out of this repository and run on another machine with:

- the `face_tracking_prescreen/` directory
- Python 3.12 or newer
- the dependencies listed in `requirements.txt`

The CLI entrypoint is:

```bash
python face_tracking_prescreen/run_face_tracking_prescreen.py ...
```

## What It Produces

Each run writes outputs under `output_root` with this contract:

- `output_root/source_uuid_map.json`
- `output_root/batch_summary.json`
- `output_root/clips/<clip_id>/clip.mp4`
- `output_root/clips/<clip_id>/track.json`
- `output_root/clips/<clip_id>/meta.json`

`source_uuid_map.json` stores the stable sample UUID assigned to each source video path.

`batch_summary.json` stores one summary item per processed source video plus aggregate counts such as completed videos, failed videos, kept clips, and dropped segments.

Each `clips/<clip_id>/` directory contains:

- `clip.mp4`: the exported face clip
- `track.json`: per-frame tracking records for the clip
- `meta.json`: clip-level metadata such as frame range, fps, and source path

## Installation

If you copied the package to another machine, install the package-local dependencies from the directory that contains `face_tracking_prescreen/`:

```bash
python -m pip install -r face_tracking_prescreen/requirements.txt
```

Notes:

- `insightface` uses ONNX Runtime under the hood. This package currently lists `onnxruntime-gpu` because the tested workflow uses GPU execution.
- If you need CPU-only execution on another machine, you may need to replace `onnxruntime-gpu` with a CPU-compatible ONNX Runtime package for that environment.

## Input Modes

Exactly one input mode must be provided per run:

- `--input_video`: process one MP4 file
- `--input_root`: process all top-level `.mp4` files in a directory
- `--input_list`: process inputs from a text or JSONL list

Useful flags currently supported by the CLI:

- `--output_root`
- `--min_clip_seconds`
- `--target_fps`
- `--provider`
- `--gpus`
- `--workers_per_gpu`
- `--max_samples`
- `--continue_on_error`

## Single-Video Usage

This mode processes one source video and writes results into one shared `output_root`:

```bash
python face_tracking_prescreen/run_face_tracking_prescreen.py --input_video "E:/videos/demo.mp4" --output_root "E:/prescreen_out"
```

Optional examples:

```bash
python face_tracking_prescreen/run_face_tracking_prescreen.py --input_video "E:/videos/demo.mp4" --output_root "E:/prescreen_out" --min_clip_seconds 0.5 --target_fps 12
```

Behavior notes:

- `--min_clip_seconds` defaults to `0.2`
- `--target_fps` is optional; if omitted, clips keep the source fps
- with one sample and `--workers_per_gpu 1`, the runner uses the serial path

## Batch Root Usage

This mode scans only top-level `.mp4` files under the given directory. It does not recurse into nested subdirectories.

```bash
python face_tracking_prescreen/run_face_tracking_prescreen.py --input_root "E:/videos" --output_root "E:/prescreen_out"
```

Example with additional controls:

```bash
python face_tracking_prescreen/run_face_tracking_prescreen.py --input_root "E:/videos" --output_root "E:/prescreen_out" --min_clip_seconds 0.3 --target_fps 10 --max_samples 100 --continue_on_error
```

Batch behavior notes:

- `source_uuid_map.json` is updated before worker execution so each source gets a stable `sample_uuid`
- `batch_summary.json` is rewritten from parent-owned results in parallel mode
- `--continue_on_error` keeps the batch moving when one source fails; otherwise the run stops on the first failure

## Input List Usage

`--input_list` accepts either plain text lines or JSON Lines entries.

Plain text example:

```text
E:/videos/a.mp4
E:/videos/b.mp4
```

JSONL example:

```json
{"input": "E:/videos/a.mp4", "sample_id": "clip_a"}
{"input": "E:/videos/b.mp4", "sample_id": "clip_b"}
```

Run it with:

```bash
python face_tracking_prescreen/run_face_tracking_prescreen.py --input_list "E:/videos/inputs.jsonl" --output_root "E:/prescreen_out"
```

## Multi-GPU Usage

Multi-GPU execution is controlled by `--gpus` and `--workers_per_gpu`.

- `--gpus` is a comma-separated list of GPU ids such as `0` or `0,1`
- `--workers_per_gpu` starts one long-lived worker process per `(gpu_id, slot)` pair
- when there is more than one sample or `workers_per_gpu` is greater than `1`, the runner uses the parallel path

Example:

```bash
python face_tracking_prescreen/run_face_tracking_prescreen.py --input_root "E:/videos" --output_root "E:/prescreen_out" --gpus 0,1 --workers_per_gpu 2 --continue_on_error
```

That configuration starts four worker processes total:

- GPU `0`: worker slots `0` and `1`
- GPU `1`: worker slots `0` and `1`

Each worker initializes one `InsightFaceBackend` instance bound to its assigned `ctx_id` and processes multiple videos over its lifetime.

## Output Details

### `source_uuid_map.json`

Root-level ledger with:

- `items`: a list of mappings

Each mapping includes:

- `sample_uuid`
- `sample_id`
- `source_path`
- `working_output_dir`

### `batch_summary.json`

Root-level batch summary with:

- `input_dir`
- `output_dir`
- `items`
- `video_count_total`
- `video_count_completed`
- `video_count_failed`
- `clip_count_kept`
- `clip_count_dropped`

Each item in `items` currently includes:

- `sample_uuid`
- `source_path`
- `status`
- `kept_clip_count`
- `clip_ids`
- `dropped_segment_count`
- `drop_reasons`
- `dropped_segments`

Failed items may also include:

- `error`: the exception message recorded for that failed sample

Typical `status` values are:

- `completed`
- `completed_no_clips`
- `failed`

### `clips/<clip_id>/clip.mp4`

The video clip for one kept face track segment.

### `clips/<clip_id>/track.json`

Per-frame tracking data for the exported clip. The payload currently includes:

- `clip_id`
- `sample_uuid`
- `sample_id`
- `source_path`
- `source_fps`
- `source_frame_count`
- `face_track_index`
- `segment_index`
- `fps`
- `records`

Each record includes:

- `frame_index_in_source`
- `frame_index_in_clip`
- `timestamp_seconds`
- `bbox_xyxy`
- `landmarks`
- `score`

### `clips/<clip_id>/meta.json`

Clip-level metadata. The payload currently includes:

- `clip_id`
- `sample_uuid`
- `sample_id`
- `source_path`
- `source_start_frame`
- `source_end_frame`
- `source_fps`
- `source_frame_count`
- `start_frame`
- `end_frame`
- `fps`
- `frame_count`
- `duration_seconds`
- `clip_path`
- `track_json_path`

## Portability Notes

- Keep the full `face_tracking_prescreen/` directory together when copying it to another machine.
- Run the CLI from a location where the relative path `face_tracking_prescreen/run_face_tracking_prescreen.py` exists.
- The package does not depend on other repository runtime modules.
