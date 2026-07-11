from __future__ import annotations

import argparse
import csv
from pathlib import Path


ALIASES = {
    "session_id": ["session_id", "session", "file_id", "audio_id"],
    "segment_id": ["segment_id", "seg_id", "id", "parent_sys_id", "parent_index"],
    "start_time": ["start_time", "start_sec", "begin", "onset", "start"],
    "end_time": ["end_time", "end_sec", "finish", "offset", "end"],
    "text": ["text", "transcript", "recognized_text", "target_text", "utterance", "content"],
    "gold_label": ["gold_label", "role_label", "gt_speaker", "speaker", "label", "adjudicated_label"],
}


def norm_label(x: str) -> str:
    y = (x or "").strip().upper()
    if y in {"A", "B", "D"}:
        return y
    if y in {"NON_ABD", "NON-ABD", "NONABD", "OTH", "OTHER"}:
        return "NON_ABD"
    if y in {"MULTI", "MULTI_OVERLAP"}:
        raise ValueError("MULTI_OVERLAP is excluded from primary single-label char GT")
    if not y:
        raise ValueError("empty label is INVALID_UNSCORED")
    if y == "C":
        raise ValueError("C is not part of the project label schema")
    raise ValueError(f"unsupported label for primary char GT: {y}")


def to_float(x: str, default: float = 0.0) -> float:
    try:
        return float(str(x).strip())
    except Exception:
        return default


def main() -> None:
    p = argparse.ArgumentParser(description="Convert segment-level manual GT CSV to char-level GT format.")
    p.add_argument("--manual_csv", required=True, help="Manual GT CSV.")
    p.add_argument("--output_char_gt", required=True, help="Output char GT CSV.")
    p.add_argument("--session_id", required=True, help="Session id to write if input does not contain one.")
    args = p.parse_args()
    in_path = Path(args.manual_csv)
    out_path = Path(args.output_char_gt)
    rows = []
    with in_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        low = {c.lower(): c for c in (reader.fieldnames or [])}
        col = {}
        for canon, names in ALIASES.items():
            for n in names:
                if n in low:
                    col[canon] = low[n]
                    break
        missing = [k for k in ["segment_id", "start_time", "end_time", "text", "gold_label"] if k not in col]
        if missing:
            raise SystemExit(f"Missing required columns or aliases: {missing}. Found: {reader.fieldnames}")
        for idx, r in enumerate(reader):
            text = str(r.get(col["text"], "") or "")
            start = to_float(r.get(col["start_time"], "0"))
            end = to_float(r.get(col["end_time"], "0"), start)
            seg_id = str(r.get(col["segment_id"], idx))
            session = str(r.get(col.get("session_id", ""), args.session_id) or args.session_id)
            label = norm_label(r.get(col["gold_label"], ""))
            chars = list(text)
            dur = max(0.0, end - start)
            step = dur / max(len(chars), 1)
            for ci, ch in enumerate(chars):
                c_start = start + ci * step
                c_end = start + (ci + 1) * step if chars else end
                rows.append(
                    {
                        "parent_sys_id": seg_id,
                        "parent_index": seg_id,
                        "char_index": ci,
                        "char": ch,
                        "start_sec": f"{c_start:.3f}",
                        "end_sec": f"{c_end:.3f}",
                        "align_op": "manual_segment_linear",
                        "parent_start_sec": f"{start:.3f}",
                        "parent_end_sec": f"{end:.3f}",
                        "recognized_text": text,
                        "target_text": text,
                        "gt_speaker": label,
                        "session_id": session,
                    }
                )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8-sig", newline="") as f:
        fieldnames = [
            "parent_sys_id",
            "parent_index",
            "char_index",
            "char",
            "start_sec",
            "end_sec",
            "align_op",
            "parent_start_sec",
            "parent_end_sec",
            "recognized_text",
            "target_text",
            "gt_speaker",
            "session_id",
        ]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"WROTE {out_path} rows={len(rows)}")


if __name__ == "__main__":
    main()
