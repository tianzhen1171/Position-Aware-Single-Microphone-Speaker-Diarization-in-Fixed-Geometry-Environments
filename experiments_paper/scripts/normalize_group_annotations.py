#!/usr/bin/env python
"""Normalize newly grouped annotation CSV files into the project manual-GT schema.

This script is intentionally conservative: it preserves raw source columns in a
separate provenance file, normalizes labels to A/B/D/NON_ABD, and reports rows
that cannot be mapped instead of silently guessing.
"""

from __future__ import annotations

import argparse
import csv
import os
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any


REQUIRED_OUTPUT_FIELDS = [
    "session_id",
    "segment_id",
    "start_time",
    "end_time",
    "text",
    "gold_label",
    "audio_file",
    "source_file",
    "source_row",
    "annotator_id",
    "notes",
]


TEXT_ALIASES = [
    "text",
    "transcript",
    "文本",
    "内容",
    "语音文本",
    "识别文本",
    "标注文本",
    "asr_text",
]

LABEL_ALIASES = [
    "gold_label",
    "role_label",
    "label",
    "speaker",
    "说话人",
    "角色",
    "标注",
    "人工标注",
    "corrected_label",
]

START_ALIASES = [
    "start_time",
    "start_sec",
    "start",
    "begin",
    "开始时间",
    "起始时间",
    "开始",
]

END_ALIASES = [
    "end_time",
    "end_sec",
    "end",
    "stop",
    "结束时间",
    "终止时间",
    "结束",
]

SEGMENT_ALIASES = [
    "segment_id",
    "sys_id",
    "id",
    "序号",
    "编号",
    "index",
]

SESSION_ALIASES = ["session_id", "session", "会话", "录音", "音频", "文件名"]


LABEL_MAP = {
    "A": "A",
    "PF": "A",
    "PFA": "A",
    "A/PF": "A",
    "B": "B",
    "PM": "B",
    "PMB": "B",
    "B/PM": "B",
    "D": "D",
    "EVALUATOR": "D",
    "ASSESSOR": "D",
    "SCORER": "D",
    "打分员": "D",
    "评分员": "D",
    "评估员": "D",
    "教员": "D",
    "OTHER": "NON_ABD",
    "OTH": "NON_ABD",
    "UNKNOWN": "INVALID_UNKNOWN_LABEL",
    "NON_ABD": "NON_ABD",
    "NON-ABD": "NON_ABD",
    "NONABD": "NON_ABD",
    "O": "NON_ABD",
    "MIX": "MULTI_OVERLAP",
    "MIXED": "MULTI_OVERLAP",
    "MULTI": "MULTI_OVERLAP",
    "混合": "MULTI_OVERLAP",
    "混杂": "MULTI_OVERLAP",
    "其他": "NON_ABD",
    "其他人": "NON_ABD",
    "噪声": "NON_ABD",
    "背景": "NON_ABD",
    "": "INVALID_UNSCORED",
    "C": "INVALID_UNKNOWN_LABEL",
}


@dataclass
class CsvFileInfo:
    path: Path
    encoding: str
    fields: list[str]
    row_count: int
    source_kind: str


def read_text_with_encoding(path: Path) -> tuple[str, str]:
    for enc in ("utf-8-sig", "utf-8", "gbk", "gb18030"):
        try:
            return path.read_text(encoding=enc), enc
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="replace"), "utf-8-replace"


def read_csv(path: Path) -> tuple[list[dict[str, str]], list[str], str]:
    text, enc = read_text_with_encoding(path)
    lines = text.splitlines()
    if not lines:
        return [], [], enc
    reader = csv.DictReader(lines)
    rows = [{k: (v or "").strip() for k, v in row.items()} for row in reader]
    return rows, [f or "" for f in (reader.fieldnames or [])], enc


def norm_key(s: str) -> str:
    return re.sub(r"\s+", "", (s or "").strip().lower())


def find_col(fields: list[str], aliases: list[str]) -> str | None:
    by_norm = {norm_key(f): f for f in fields}
    for alias in aliases:
        hit = by_norm.get(norm_key(alias))
        if hit:
            return hit
    for f in fields:
        nf = norm_key(f)
        for alias in aliases:
            if norm_key(alias) in nf:
                return f
    return None


def find_start_col(fields: list[str]) -> str | None:
    col = find_col(fields, START_ALIASES)
    if col:
        return col
    if fields and not fields[0].strip():
        return fields[0]
    return None


def parse_time(value: str) -> float | None:
    s = (value or "").strip()
    if not s:
        return None
    s = s.replace("，", ".")
    try:
        return float(s)
    except ValueError:
        pass
    m = re.match(r"^(?:(\d+):)?(\d+):(\d+(?:\.\d+)?)$", s)
    if m:
        h = float(m.group(1) or 0)
        mi = float(m.group(2))
        sec = float(m.group(3))
        return h * 3600 + mi * 60 + sec
    m = re.match(r"^(\d+(?:\.\d+)?)\s*(?:s|秒)$", s, re.I)
    if m:
        return float(m.group(1))
    return None


def normalize_label(raw: str) -> tuple[str, str]:
    original = (raw or "").strip()
    key = original.upper().replace(" ", "").replace("-", "_")
    if original in LABEL_MAP:
        return LABEL_MAP[original], ""
    if key in LABEL_MAP:
        return LABEL_MAP[key], ""
    if any(token in original for token in ("混合", "混杂")):
        return "MULTI_OVERLAP", ""
    if any(token in original for token in ("其他", "噪", "背景")):
        return "NON_ABD", ""
    return "INVALID_UNKNOWN_LABEL", f"unmapped_label:{original}"


def infer_session_id(path: Path, row: dict[str, str], session_col: str | None) -> str:
    raw = row.get(session_col or "", "").strip() if session_col else ""
    if raw:
        return sanitize_session_id(Path(raw).stem or raw)
    stem = path.stem
    explicit = explicit_session_id_from_source(stem)
    if explicit:
        return explicit
    return sanitize_session_id(stem.replace("_ssl8d_prelabel", ""))


def explicit_session_id_from_source(stem: str) -> str | None:
    s = stem.replace("_ssl8d_prelabel", "")
    mapping = {
        "PF_1_d73f18abbb": "第一组_PF_1",
        "PF_2_7f1e3e963f": "第二组_PF_2",
        "PF_3_38c864f7e0": "第三组_PF_3",
        "4": "第五组_机组失能_4",
        "5": "第五组_非指令打开_5",
        "5-3": "第五组_颠簸投水_3",
        "5-45": "第五组_机组失能_4_非指令打开_5",
    }
    return mapping.get(s)


def sanitize_session_id(s: str) -> str:
    s = s.strip()
    s = s.replace(" ", "_")
    s = s.replace("__", "_")
    return s


def candidate_audio_tokens(session_id: str, source_path: Path) -> list[str]:
    tokens = [session_id, source_path.stem]
    for part in source_path.parts:
        if part not in ("", ".", "分组标注结果"):
            tokens.append(part)
    expanded = []
    for t in tokens:
        for piece in re.split(r"[_\s-]+", t):
            if piece:
                expanded.append(piece)
    return list(dict.fromkeys(tokens + expanded))


def build_audio_index(root: Path) -> list[Path]:
    exts = {".wav", ".mp3", ".m4a", ".flac", ".aac", ".mp4"}
    skip_dirs = {
        ".git",
        ".agents",
        ".codex",
        "__pycache__",
        "_chunks",
        "diagnostics",
        "node_modules",
        "model_cache",
    }
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d.lower() not in skip_dirs]
        for name in filenames:
            p = Path(dirpath) / name
            if p.suffix.lower() in exts:
                out.append(p)
    return out


def match_audio(session_id: str, source_path: Path, audio_files: list[Path]) -> tuple[str, str]:
    explicit = explicit_audio_path(session_id)
    if explicit:
        return explicit, ""
    tokens = [t.lower() for t in candidate_audio_tokens(session_id, source_path) if len(t) >= 2]
    scored: list[tuple[int, Path]] = []
    for audio in audio_files:
        hay = str(audio).lower()
        score = 0
        for tok in tokens:
            if tok.lower() in hay:
                score += max(1, len(tok))
        if score:
            scored.append((score, audio))
    scored.sort(key=lambda x: (-x[0], len(str(x[1]))))
    if not scored:
        return "", "no_audio_match"
    best_score, best = scored[0]
    ties = [p for score, p in scored if score == best_score]
    if len(ties) > 1:
        return str(best), f"ambiguous_audio_match:{len(ties)}"
    return str(best), ""


def explicit_audio_path(session_id: str) -> str:
    configured = os.environ.get("COCKPIT_ANNOTATION_AUDIO_ROOT", "").strip()
    if not configured:
        return ""
    base = Path(configured).expanduser()
    mapping = {
        "第一组_PF_1": base / "第1份_第一组PF" / "第一组_PF_1.MP3",
        "第二组_PF_2": base / "第2份_第二组PF加短场景" / "第二组_PF_2.MP3",
        "第三组_PF_3": base / "第3份_第三组PF加短场景" / "第三组_PF_3.MP3",
        "第五组_机组失能_4": base / "第2份_第二组PF加短场景" / "第五组_机组失能_4.MP3",
        "第五组_非指令打开_5": base / "第2份_第二组PF加短场景" / "第五组_非指令打开_5.MP3",
        "第五组_正常投水_1": base / "第3份_第三组PF加短场景" / "第五组_正常投水_1.MP3",
        "第五组_目视投水_2": base / "第3份_第三组PF加短场景" / "第五组_目视投水_2.MP3",
        "第五组_颠簸投水_3": base / "第3份_第三组PF加短场景" / "第五组_颠簸投水_3.MP3",
    }
    p = mapping.get(session_id)
    return str(p) if p and p.exists() else ""


def classify_source(path: Path, fields: list[str]) -> str:
    stem = path.stem.lower()
    joined = ",".join(fields).lower()
    if "prelabel" in stem or "pred_label" in joined or "prob_" in joined:
        return "prelabel_or_model_output"
    return "manual_annotation_candidate"


def normalize_file(
    path: Path,
    workspace_root: Path,
    audio_files: list[Path],
    audio_match_cache: dict[tuple[str, str], tuple[str, str]],
) -> tuple[list[dict[str, str]], CsvFileInfo, Counter[str]]:
    rows, fields, enc = read_csv(path)
    kind = classify_source(path, fields)
    info = CsvFileInfo(path=path, encoding=enc, fields=fields, row_count=len(rows), source_kind=kind)
    counts: Counter[str] = Counter()
    if not rows:
        return [], info, counts

    text_col = find_col(fields, TEXT_ALIASES)
    label_col = find_col(fields, LABEL_ALIASES)
    start_col = find_start_col(fields)
    end_col = find_col(fields, END_ALIASES)
    segment_col = find_col(fields, SEGMENT_ALIASES)
    session_col = find_col(fields, SESSION_ALIASES)

    normalized: list[dict[str, str]] = []
    for idx, row in enumerate(rows, start=2):
        notes = []
        session_id = infer_session_id(path, row, session_col)
        segment_raw = row.get(segment_col or "", "").strip() if segment_col else ""
        segment_id = segment_raw or f"{session_id}_{idx-1:06d}"
        text = row.get(text_col or "", "").strip() if text_col else ""
        raw_label = row.get(label_col or "", "").strip() if label_col else ""
        gold_label, label_note = normalize_label(raw_label)
        if label_note:
            notes.append(label_note)
        start = parse_time(row.get(start_col or "", "")) if start_col else None
        end = parse_time(row.get(end_col or "", "")) if end_col else None
        if start is None:
            notes.append("missing_or_unparseable_start")
        if end is None:
            notes.append("missing_or_unparseable_end")
        if start is not None and end is not None and end < start:
            notes.append("end_before_start")
        if not text:
            notes.append("missing_text")
        overlap = row.get("overlap", "").strip()
        confidence = row.get("confidence", "").strip()
        if overlap:
            notes.append(f"overlap:{overlap}")
        if confidence:
            notes.append(f"confidence:{confidence}")
        cache_key = (session_id, str(path))
        if cache_key not in audio_match_cache:
            audio_match_cache[cache_key] = match_audio(session_id, path, audio_files)
        audio_path, audio_note = audio_match_cache[cache_key]
        if audio_note:
            notes.append(audio_note)

        counts[gold_label] += 1
        normalized.append(
            {
                "session_id": session_id,
                "segment_id": segment_id,
                "start_time": "" if start is None else f"{start:.3f}",
                "end_time": "" if end is None else f"{end:.3f}",
                "text": text,
                "gold_label": gold_label,
                "audio_file": audio_path,
                "source_file": str(path),
                "source_row": str(idx),
                "annotator_id": "",
                "notes": ";".join(notes),
            }
        )
    return normalized, info, counts


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-root", default=r"分组标注结果", help="Root folder containing grouped annotation CSV files.")
    ap.add_argument("--workspace-root", default=".", help="Project workspace root used for audio matching.")
    ap.add_argument("--output-dir", default=r"experiments_paper/annotations/new_gt_grouped_20260705")
    ap.add_argument("--inspect-only", action="store_true", help="Only inspect source schemas; do not write normalized GT.")
    ap.add_argument("--include-prelabel", action="store_true", help="Include files classified as prelabel/model output. Default skips them.")
    args = ap.parse_args()

    workspace_root = Path(args.workspace_root).resolve()
    input_root = (workspace_root / args.input_root).resolve()
    output_dir = (workspace_root / args.output_dir).resolve()
    files = sorted(input_root.rglob("*.csv"))
    audio_files = build_audio_index(workspace_root)

    all_rows: list[dict[str, str]] = []
    inventory: list[dict[str, Any]] = []
    session_counts: dict[str, Counter[str]] = defaultdict(Counter)
    skipped = []
    audio_match_cache: dict[tuple[str, str], tuple[str, str]] = {}

    for path in files:
        rows, fields, enc = read_csv(path)
        kind = classify_source(path, fields)
        if kind == "prelabel_or_model_output" and not args.include_prelabel:
            skipped.append({"source_file": str(path), "reason": "classified_as_prelabel_or_model_output"})
            inventory.append(
                {
                    "source_file": str(path),
                    "encoding": enc,
                    "source_kind": kind,
                    "row_count": len(rows),
                    "fields": "|".join(fields),
                    "included": "False",
                    "notes": "skipped unless --include-prelabel",
                }
            )
            continue
        normalized, info, counts = normalize_file(path, workspace_root, audio_files, audio_match_cache)
        inventory.append(
            {
                "source_file": str(path),
                "encoding": info.encoding,
                "source_kind": info.source_kind,
                "row_count": info.row_count,
                "fields": "|".join(info.fields),
                "included": "True",
                "notes": "",
            }
        )
        all_rows.extend(normalized)
        for row in normalized:
            session_counts[row["session_id"]][row["gold_label"]] += 1

    print(json.dumps({"input_root": str(input_root), "csv_files": len(files), "audio_files_indexed": len(audio_files), "normalized_rows": len(all_rows), "skipped_files": len(skipped)}, ensure_ascii=False, indent=2))
    if args.inspect_only:
        for item in inventory:
            print(json.dumps(item, ensure_ascii=False))
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "manual_gt_normalized_all.csv", all_rows, REQUIRED_OUTPUT_FIELDS)
    write_csv(output_dir / "source_file_inventory.csv", inventory, ["source_file", "encoding", "source_kind", "row_count", "fields", "included", "notes"])
    write_csv(output_dir / "skipped_files.csv", skipped, ["source_file", "reason"])

    per_session_rows = []
    for session_id, counts in sorted(session_counts.items()):
        session_rows = [r for r in all_rows if r["session_id"] == session_id]
        write_csv(output_dir / "sessions" / f"{session_id}.csv", session_rows, REQUIRED_OUTPUT_FIELDS)
        total = sum(counts.values())
        per_session_rows.append(
            {
                "session_id": session_id,
                "segments": total,
                "A": counts.get("A", 0),
                "B": counts.get("B", 0),
                "D": counts.get("D", 0),
                "NON_ABD": counts.get("NON_ABD", 0),
                "audio_files": "|".join(sorted({r["audio_file"] for r in session_rows if r["audio_file"]})),
                "rows_with_notes": sum(1 for r in session_rows if r["notes"]),
            }
        )
    write_csv(output_dir / "session_summary.csv", per_session_rows, ["session_id", "segments", "A", "B", "D", "NON_ABD", "audio_files", "rows_with_notes"])

    issue_counts = Counter()
    for row in all_rows:
        for note in row["notes"].split(";"):
            if note:
                issue_counts[note.split(":", 1)[0]] += 1
    issue_rows = [{"issue": k, "count": v} for k, v in sorted(issue_counts.items())]
    write_csv(output_dir / "normalization_issue_summary.csv", issue_rows, ["issue", "count"])

    readme = output_dir / "NORMALIZATION_README.md"
    readme.write_text(
        "# Grouped Annotation Normalization\n\n"
        "Status: generated from `分组标注结果` without modifying source annotation files.\n\n"
        "## Main outputs\n\n"
        "- `manual_gt_normalized_all.csv`: combined project-schema manual GT candidate.\n"
        "- `sessions/*.csv`: one normalized CSV per inferred session.\n"
        "- `session_summary.csv`: per-session label counts and matched audio paths.\n"
        "- `source_file_inventory.csv`: source files, encoding, fields, and inclusion status.\n"
        "- `normalization_issue_summary.csv`: rows requiring human review.\n\n"
        "## Schema\n\n"
        "`session_id, segment_id, start_time, end_time, text, gold_label, audio_file, source_file, source_row, annotator_id, notes`\n\n"
        "## Label normalization\n\n"
        "`PF -> A`, `PM -> B`, independent role D -> `D`, OTHER/OTH/noise -> `NON_ABD`, inseparable MIX/MULTI -> `MULTI_OVERLAP`, and empty/unknown/C -> invalid.\n\n"
        "Rows with unmapped labels or missing timestamps/text are preserved with notes for review.\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
