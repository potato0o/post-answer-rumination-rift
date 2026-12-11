import json
from pathlib import Path
from typing import Dict, Iterable, Iterator


def read_jsonl(path: str) -> Iterator[Dict]:
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: str, records: Iterable[Dict]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=True, allow_nan=False) + "\n")


def append_jsonl(path: str, record: Dict) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=True, allow_nan=False) + "\n")


def write_json(path: str, data: Dict) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, sort_keys=True, allow_nan=False)


def read_json(path: str) -> Dict:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def assert_can_write(path: str, overwrite: bool = False) -> None:
    output = Path(path)
    if output.exists() and output.stat().st_size > 0 and not overwrite:
        raise FileExistsError("{} exists and is non-empty. Pass --overwrite to replace it.".format(output))
