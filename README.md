# Facetracking

Portable face-tracking prescreen package for generating per-face clip exports before downstream SAM4D processing.

This repository contains the standalone [`face_tracking_prescreen/`](./face_tracking_prescreen) package extracted from the larger working repo. It supports:

- scene splitting with `PySceneDetect`
- InsightFace-based face detection
- simple bbox-linked face tracking
- per-face clip export for downstream processing
- serial, multi-process, and multi-GPU batch execution

## Install

```bash
python -m pip install -r requirements.txt
```

## Run

```bash
python face_tracking_prescreen/run_face_tracking_prescreen.py --input_video "E:/videos/demo.mp4" --output_root "E:/prescreen_out"
```

For detailed usage, output schema, and scene-splitting behavior, see [face_tracking_prescreen/README.md](./face_tracking_prescreen/README.md).

## Tests

```bash
pytest tests/refined/test_face_tracking_prescreen_scene_detection.py tests/refined/test_face_tracking_prescreen_sample_discovery.py tests/refined/test_face_tracking_prescreen_pipeline.py tests/refined/test_face_tracking_prescreen_io_utils.py tests/refined/test_face_tracking_prescreen_cli.py -v
```
