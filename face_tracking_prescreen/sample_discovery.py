import json
import os
from pathlib import Path


def sample_id_from_input(input_path: str) -> str:
    return Path(input_path).stem


def _finalize_sample_ids(records: list[dict]) -> list[dict]:
    explicit_ids = []
    explicit_id_set = set()
    finalized = []

    for record in records:
        sample_id = record.get("sample_id", "")
        if sample_id:
            if sample_id in explicit_id_set:
                raise ValueError(f"duplicate explicit sample_id: {sample_id}")
            explicit_id_set.add(sample_id)
            explicit_ids.append(sample_id)

    used_ids = {sample_id: 1 for sample_id in explicit_ids}

    for record in records:
        sample_id = record.get("sample_id", "")
        if sample_id:
            finalized.append({"input": record["input"], "sample_id": sample_id})
            continue

        base_id = sample_id_from_input(record["input"])
        count = used_ids.get(base_id, 0)
        finalized_id = base_id if count == 0 else f"{base_id}__{count + 1}"
        used_ids[base_id] = count + 1
        finalized.append({"input": record["input"], "sample_id": finalized_id})

    return finalized


def load_input_list(input_list: str) -> list[dict]:
    records = []

    with open(input_list, "r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue

            if line.startswith("{"):
                payload = json.loads(line)
                input_path = payload["input"]
                sample_id = payload.get("sample_id", "")
            else:
                input_path = line
                sample_id = ""

            records.append(
                {
                    "input": os.path.abspath(input_path),
                    "sample_id": sample_id,
                }
            )

    return _finalize_sample_ids(records)


def discover_samples(
    *,
    input_video: str = "",
    input_root: str = "",
    input_list: str = "",
    max_samples: int | None = None,
) -> list[dict]:
    modes = [bool(input_video), bool(input_root), bool(input_list)]
    if sum(modes) != 1:
        raise ValueError("exactly one input mode must be set")

    if input_video:
        records = _finalize_sample_ids(
            [
                {
                    "input": os.path.abspath(input_video),
                    "sample_id": "",
                }
            ]
        )
    elif input_root:
        root = os.path.abspath(input_root)
        records = _finalize_sample_ids(
            [
                {
                    "input": os.path.abspath(os.path.join(root, name)),
                    "sample_id": "",
                }
                for name in sorted(os.listdir(root))
                if name.lower().endswith(".mp4") and os.path.isfile(os.path.join(root, name))
            ]
        )
    else:
        records = load_input_list(input_list)

    if max_samples is not None:
        return records[:max_samples]
    return records
