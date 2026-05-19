#!/usr/bin/env python3
"""Prepare fracture/intact binary datasets in efficient NumPy format.

This script converts:
  1) real TXT samples under project/datasets/raw/fracture_real_txt/{No,Yes}; and
  2) COMSOL long CSV exports from fangzhen/mph/*.csv
into windowed `.npy` arrays plus metadata CSV files.

Label mapping:
  intact / No  -> 0
  fracture / Yes -> 1

Default window length is 7000 to match the real data2 TXT files.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np

LABEL_INTACT = 0
LABEL_FRACTURE = 1


@dataclass
class WindowRecord:
    x: np.ndarray
    label: int
    domain: str
    source_file: str
    source_group: str
    start_index: int
    end_index: int


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def read_real_txt_signal(path: Path) -> np.ndarray:
    """Read a real TXT file. Expected format: index value per line."""
    vals: List[float] = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            token = parts[1] if len(parts) >= 2 else parts[0]
            vals.append(float(token))
    return np.asarray(vals, dtype=np.float32)


def split_signal(signal: np.ndarray, window_len: int, stride: int, drop_last: bool = True) -> Iterator[Tuple[int, int, np.ndarray]]:
    n = int(signal.shape[0])
    if n < window_len:
        if not drop_last:
            out = np.zeros(window_len, dtype=np.float32)
            out[:n] = signal.astype(np.float32, copy=False)
            yield 0, window_len, out
        return
    for start in range(0, n - window_len + 1, stride):
        end = start + window_len
        yield start, end, signal[start:end].astype(np.float32, copy=False)


def write_dataset(out_dir: Path, name: str, records: Sequence[WindowRecord]) -> None:
    ensure_dir(out_dir)
    if records:
        X = np.stack([r.x for r in records]).astype(np.float32, copy=False)
        y = np.asarray([r.label for r in records], dtype=np.int64)
    else:
        X = np.empty((0, 0), dtype=np.float32)
        y = np.empty((0,), dtype=np.int64)

    np.save(out_dir / f"{name}_X.npy", X)
    np.save(out_dir / f"{name}_y.npy", y)

    meta_path = out_dir / f"{name}_metadata.csv"
    with meta_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "sample_index", "label", "label_name", "domain", "source_file", "source_group",
            "start_index", "end_index", "window_len",
        ])
        for i, r in enumerate(records):
            writer.writerow([
                i,
                r.label,
                "fracture" if r.label == LABEL_FRACTURE else "intact",
                r.domain,
                r.source_file,
                r.source_group,
                r.start_index,
                r.end_index,
                int(r.x.shape[0]),
            ])

    summary = {
        "name": name,
        "num_windows": int(len(records)),
        "shape": list(X.shape),
        "dtype": str(X.dtype),
        "label_counts": {
            "intact_0": int((y == LABEL_INTACT).sum()) if len(y) else 0,
            "fracture_1": int((y == LABEL_FRACTURE).sum()) if len(y) else 0,
        },
        "files": {
            "X": f"{name}_X.npy",
            "y": f"{name}_y.npy",
            "metadata": f"{name}_metadata.csv",
        },
    }
    (out_dir / f"{name}_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def prepare_real_data(data2_dir: Path, window_len: int, stride: int) -> List[WindowRecord]:
    records: List[WindowRecord] = []
    mapping = [("No", LABEL_INTACT), ("Yes", LABEL_FRACTURE)]
    for folder_name, label in mapping:
        folder = data2_dir / folder_name
        if not folder.exists():
            print(f"[WARN] Missing real folder: {folder}")
            continue
        files = sorted(folder.glob("*.txt"))
        print(f"[INFO] real {folder_name}: {len(files)} files")
        for path in files:
            sig = read_real_txt_signal(path)
            for start, end, win in split_signal(sig, window_len=window_len, stride=stride, drop_last=True):
                records.append(WindowRecord(
                    x=win,
                    label=label,
                    domain="real",
                    source_file=str(path.relative_to(data2_dir.parent.parent) if data2_dir.parent.parent in path.parents else path),
                    source_group=folder_name,
                    start_index=start,
                    end_index=end,
                ))
    return records


def find_header_and_indices(header: List[str]) -> Tuple[Optional[int], Optional[int]]:
    time_idx = None
    disp_idx = None
    for i, col in enumerate(header):
        c = col.strip()
        if c in {"t", "Time", "Time (s)"} or "Time" in c:
            time_idx = i
        if "solid.disp" in c or "Displacement" in c or "位移" in c or "浣" in c:
            disp_idx = i
    return time_idx, disp_idx


def iter_comsol_groups(csv_path: Path) -> Iterator[Tuple[str, np.ndarray]]:
    """Yield (group_key, signal) from a COMSOL CSV export.

    Supports both compact point tables and exported 3D cut point tables, as long as
    a time column and a displacement column are present. Assumes rows are grouped
    by parameter combination, which is how COMSOL writes parametric tables.
    """
    header: Optional[List[str]] = None
    time_idx: Optional[int] = None
    disp_idx: Optional[int] = None
    current_key: Optional[Tuple[str, ...]] = None
    current_vals: List[float] = []
    prev_time: Optional[float] = None
    group_counter = 0

    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue
            if row[0].startswith("%"):
                # COMSOL point-table header often starts with "% crack_z...".
                if len(row) > 1 and ("Time" in ",".join(row) or "solid.disp" in ",".join(row) or "位移" in ",".join(row) or "浣" in ",".join(row)):
                    first = row[0][2:] if row[0].startswith("% ") else row[0].lstrip("% ").strip()
                    header = [first] + row[1:]
                    time_idx, disp_idx = find_header_and_indices(header)
                continue

            if header is None:
                header = row
                time_idx, disp_idx = find_header_and_indices(header)
                continue

            if time_idx is None or disp_idx is None:
                raise ValueError(f"Cannot find time/displacement columns in {csv_path}. Header={header}")
            if len(row) <= max(time_idx, disp_idx):
                continue

            # Group key = all non-time, non-displacement columns.
            key = tuple(row[i] for i in range(len(header)) if i not in (time_idx, disp_idx) and i < len(row))
            try:
                t_value = float(row[time_idx])
                val = float(row[disp_idx])
            except ValueError:
                continue

            if current_key is None:
                current_key = key
            elif key != current_key or (current_vals and prev_time is not None and t_value <= prev_time):
                group_counter += 1
                yield f"group_{group_counter:04d}|" + "|".join(current_key), np.asarray(current_vals, dtype=np.float32)
                current_key = key
                current_vals = []
            current_vals.append(val)
            prev_time = t_value

    if current_key is not None:
        group_counter += 1
        yield f"group_{group_counter:04d}|" + "|".join(current_key), np.asarray(current_vals, dtype=np.float32)


def prepare_sim_data(fracture_csv: Optional[Path], intact_csv: Optional[Path], window_len: int, stride: int) -> List[WindowRecord]:
    records: List[WindowRecord] = []
    inputs: List[Tuple[Path, int, str]] = []
    if fracture_csv:
        inputs.append((fracture_csv, LABEL_FRACTURE, "fracture"))
    if intact_csv:
        inputs.append((intact_csv, LABEL_INTACT, "intact"))

    for csv_path, label, label_name in inputs:
        print(f"[INFO] sim {label_name}: {csv_path}")
        groups = 0
        for group_key, sig in iter_comsol_groups(csv_path):
            groups += 1
            for start, end, win in split_signal(sig, window_len=window_len, stride=stride, drop_last=True):
                records.append(WindowRecord(
                    x=win,
                    label=label,
                    domain="simulation",
                    source_file=str(csv_path),
                    source_group=group_key,
                    start_index=start,
                    end_index=end,
                ))
        print(f"[INFO] sim {label_name}: {groups} parameter groups")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare real/simulation fracture binary data as .npy arrays.")
    parser.add_argument("--root", type=Path, default=Path(r"F:\APG-Sim2Real-MTDNet"))
    parser.add_argument("--window-len", type=int, default=7000, help="Default 7000 to match fracture_real_txt samples.")
    parser.add_argument("--stride", type=int, default=7000, help="Use 7000 for non-overlap; smaller values produce more windows.")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--real", action="store_true", help="Process project/datasets/raw/fracture_real_txt real TXT data.")
    parser.add_argument("--sim", action="store_true", help="Process COMSOL CSV data.")
    parser.add_argument("--fracture-csv", type=Path, default=None)
    parser.add_argument("--intact-csv", type=Path, default=None)
    parser.add_argument("--combined", action="store_true", help="Also write combined real+simulation arrays when both are processed.")
    args = parser.parse_args()

    if not args.real and not args.sim:
        args.real = True
        args.sim = True

    out_dir = args.out or (args.root / "project" / "datasets" / "processed" / "fracture_binary" / f"fracture_binary_w{args.window_len}_s{args.stride}")
    ensure_dir(out_dir)

    all_records: List[WindowRecord] = []

    if args.real:
        real_records = prepare_real_data(args.root / "project" / "datasets" / "raw" / "fracture_real_txt", args.window_len, args.stride)
        write_dataset(out_dir, "real_data2", real_records)
        all_records.extend(real_records)
        print(f"[OK] wrote real_data2: {len(real_records)} windows")

    if args.sim:
        fracture_csv = args.fracture_csv or (args.root / "fangzhen" / "mph" / "实验数据.csv")
        intact_csv = args.intact_csv or (args.root / "fangzhen" / "mph" / "实验数据3.csv")
        sim_records = prepare_sim_data(fracture_csv, intact_csv, args.window_len, args.stride)
        write_dataset(out_dir, "sim_comsol", sim_records)
        all_records.extend(sim_records)
        print(f"[OK] wrote sim_comsol: {len(sim_records)} windows")

    if args.combined and all_records:
        write_dataset(out_dir, "combined_real_sim", all_records)
        print(f"[OK] wrote combined_real_sim: {len(all_records)} windows")

    print(f"[DONE] output directory: {out_dir}")
    print("Load example:")
    print(f"  X = np.load(r'{out_dir / 'sim_comsol_X.npy'}', mmap_mode='r')")
    print(f"  y = np.load(r'{out_dir / 'sim_comsol_y.npy'}', mmap_mode='r')")


if __name__ == "__main__":
    main()
