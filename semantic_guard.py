"""
关键指令语义校验 — 防定向错误
=============================
航空场景安全兜底: 对安全关键指令做语义校验, 不一致时拒识/报警。

规则引擎 (非ML, 零延迟):
  - 方向冲突检测: 上升↔下降, 左转↔右转
  - 数值合理性: 航向0-360, 高度范围, 频率范围
  - 上下文一致性: 同段内指令不应自相矛盾
  - 关键指令白名单: 未匹配到已知指令模式时降低置信度

用法:
  from semantic_guard import guard_lines
  result = guard_lines(transcript_lines)
  # result: {"safe_lines": [...], "flagged": [...], "stats": {...}}
"""

import re
from collections import defaultdict


# ============================================================
# 安全关键指令对 (一个方向正确, 另一个就是事故)
# ============================================================
DIRECTIONAL_PAIRS = [
    # (正向指令, 反向指令, 严重级别: critical/warning)
    ("上升", "下降", "critical"),
    ("爬升", "下降", "critical"),
    ("上高度", "下高度", "critical"),
    ("左转", "右转", "critical"),
    ("左盘旋", "右盘旋", "critical"),
    ("起飞", "着陆", "critical"),
    ("起飞", "落地", "critical"),
    ("投水", "灭火", "warning"),
    ("接通", "断开", "warning"),
    ("收起", "放下", "critical"),
    ("加速", "减速", "warning"),
    ("增大", "减小", "warning"),
    ("打开", "关闭", "warning"),
]

# 数值范围校验
NUMERIC_CHECKS = [
    # (pattern, min_val, max_val, unit, severity)
    (r"航向\s*(\d{3})", 0, 360, "度", "critical"),
    (r"高度\s*(\d{2,5})", 0, 20000, "米", "critical"),
    (r"速度\s*(\d{2,3})", 0, 350, "节", "warning"),
    (r"频率\s*(\d{2,3})[.。](\d{1,2})", 108, 137, "MHz", "warning"),
    (r"盲降.*?(\d{3})[.。](\d)", 108, 112, "MHz", "warning"),
    (r"襟翼\s*(\d{1,2})", 0, 40, "度", "warning"),
    (r"(?:幺|1)(\d)洞", 0, 0, "频率模式", "warning"),  # 频率格式检查
]

# 已知安全指令模式 (白名单)
SAFE_PATTERNS = [
    r"检查",
    r"证实",
    r"收到",
    r"好的?",
    r"OK",
    r"可以",
    r"继续",
    r"准备好?了?",
    r"完成",
    r"明白",
    r"稍等",
    r"申请",
    r"通过",
    r"保持",
    r"报告",
    r"重复",
    r"确认",
]


def _check_directional_conflicts(text):
    """检查单句内是否有方向冲突. 返回冲突列表."""
    conflicts = []
    for pos_word, neg_word, severity in DIRECTIONAL_PAIRS:
        has_pos = pos_word in text
        has_neg = neg_word in text
        if has_pos and has_neg:
            conflicts.append({
                "type": "directional_conflict",
                "severity": severity,
                "detail": f"同时包含'{pos_word}'和'{neg_word}'",
            })
    return conflicts


def _check_numeric_validity(text):
    """检查数值是否在合理范围内."""
    issues = []
    for pattern, min_v, max_v, unit, severity in NUMERIC_CHECKS:
        matches = re.findall(pattern, text)
        for m in matches:
            if isinstance(m, tuple):
                # 多捕获组(如频率"123.45"): 只验证整数部分
                val = int(str(m[0]))
            else:
                val = int(m)
            if val < min_v or val > max_v:
                issues.append({
                    "type": "numeric_out_of_range",
                    "severity": severity,
                    "detail": f"'{m}'={val} 超出{unit}范围 [{min_v}, {max_v}]",
                })
    return issues


def _check_confidence_patterns(text):
    """检查文本是否匹配已知安全指令模式. 未匹配 → 降低置信度."""
    text_clean = text.replace(" ", "").replace("，", "").replace("。", "")
    for pat in SAFE_PATTERNS:
        if re.search(pat, text_clean):
            return True
    return False


def guard_single(text, speaker=None):
    """
    对单条ASR输出做语义校验.
    Returns: {"safe": bool, "confidence": float, "issues": [...], "flags": [...]}
    """
    issues = []
    flags = []
    confidence = 1.0

    # 1. 方向冲突
    conflicts = _check_directional_conflicts(text)
    if conflicts:
        issues.extend(conflicts)
        for c in conflicts:
            if c["severity"] == "critical":
                confidence -= 0.4
                flags.append("DIRECTIONAL_CONFLICT")
            else:
                confidence -= 0.15

    # 2. 数值合理性
    num_issues = _check_numeric_validity(text)
    if num_issues:
        issues.extend(num_issues)
        for n in num_issues:
            if n["severity"] == "critical":
                confidence -= 0.3
                flags.append("NUMERIC_OUT_OF_RANGE")
            else:
                confidence -= 0.1

    # 3. 模式匹配检查
    if not _check_confidence_patterns(text) and len(text.strip()) > 20:
        # 长文本但未匹配任何已知安全模式 → 可能是ASR错误
        confidence -= 0.1
        flags.append("UNKNOWN_PATTERN")

    # 4. 空文本或极短文本 (可能VAD误检)
    if len(text.strip()) < 2:
        confidence -= 0.3
        flags.append("TOO_SHORT")

    confidence = max(0.0, confidence)

    return {
        "safe": confidence >= 0.5 and len([i for i in issues if i["severity"] == "critical"]) == 0,
        "confidence": confidence,
        "issues": issues,
        "flags": flags,
    }


def guard_lines(lines, confidence_threshold=0.5):
    """
    批量校验转录行.

    Args:
        lines: ["[Speaker A] [00:05.640 - 00:07.300] text", ...]
        confidence_threshold: 低于此置信度的行标记为REJECTED

    Returns:
        {
            "safe_lines": [...],      # 通过的
            "flagged": [...],         # 有警告但可用的
            "rejected": [...],        # 低于阈值的
            "stats": {...},
        }
    """
    safe_lines = []
    flagged = []
    rejected = []
    stats = defaultdict(int)

    for line in lines:
        # 跳过注释行和分隔线
        if line.startswith("#") or line.startswith("="):
            safe_lines.append(line)
            continue

        # 提取文本部分
        text = line
        speaker = None
        m = re.match(r'\[(Speaker [ABC])\]\s*\[[\d:.]+ - [\d:.]+\]\s*(.*)', line)
        if m:
            speaker = m.group(1)
            text = m.group(2)
        elif line.startswith("["):
            # 有标签但格式不同, 仍然检查
            pass

        result = guard_single(text, speaker)

        if result["safe"] and result["confidence"] >= confidence_threshold:
            safe_lines.append(line)
            stats["passed"] += 1
        elif result["confidence"] < 0.3:
            # 严重问题, 拒识
            rejected.append({
                "line": line,
                "speaker": speaker,
                "text": text,
                "confidence": result["confidence"],
                "issues": result["issues"],
                "flags": result["flags"],
            })
            stats["rejected"] += 1
        else:
            # 有警告但勉强可用
            flagged.append({
                "line": line,
                "speaker": speaker,
                "text": text,
                "confidence": result["confidence"],
                "issues": result["issues"],
                "flags": result["flags"],
            })
            stats["flagged"] += 1

    stats["total"] = len(lines)
    stats["safe_ratio"] = stats["passed"] / max(stats["total"], 1)

    return {
        "safe_lines": safe_lines,
        "flagged": flagged,
        "rejected": rejected,
        "stats": dict(stats),
    }


def check_cross_segment(text: str, speaker: str, context=None) -> dict:
    """
    跨段方向冲突检测。利用对话历史检查当前段是否与前序段存在逻辑矛盾。

    Args:
        text: 当前段文本
        speaker: 当前段说话人
        context: SegmentContext or None

    Returns:
        {"conflict": bool, "issues": list, "related_segment": SegmentInfo or None}
    """
    if context is None or context.is_empty:
        return {"conflict": False, "issues": [], "related_segment": None}

    issues = []
    related = None

    # 检查与前一段是否同说话人出现方向冲突
    prev = context.get_previous_segment(1)
    if prev and prev.speaker == speaker:
        # 同说话人短时间内的方向冲突
        cross_conflicts = _detect_cross_directional_conflict(prev.text, text)
        for pair in cross_conflicts:
            issues.append({
                "type": "cross_directional",
                "pair": pair,
                "prev_text": prev.text[:40],
                "curr_text": text[:40],
            })
            related = prev

    return {
        "conflict": len(issues) > 0,
        "issues": issues,
        "related_segment": related,
    }


def _detect_cross_directional_conflict(prev_text: str, curr_text: str) -> list:
    """
    检测两段文本之间是否存在方向冲突。
    返回冲突对列表，如 [("上升", "下降"), ...]

    与段内检测不同：跨段检测要求冲突词分别出现在前段和当前段。
    """
    conflicts = []
    for pos_word, neg_word, is_critical in DIRECTIONAL_PAIRS:
        pos_in_prev = pos_word in prev_text
        neg_in_prev = neg_word in prev_text
        pos_in_curr = pos_word in curr_text
        neg_in_curr = neg_word in curr_text

        # 前段有正向词、当前段有反向词（或反之）
        if (pos_in_prev and neg_in_curr) or (neg_in_prev and pos_in_curr):
            conflicts.append((pos_word, neg_word))

    return conflicts


def guard_and_format(lines, mark_inline=True, context=None):
    """
    校验并格式化输出. mark_inline=True 时在原行尾添加置信度标记.

    Args:
        lines: 转录文本行列表
        mark_inline: 是否在行尾添加标记
        context: SegmentContext or None, 跨段对话历史

    Returns: 格式化后的行列表 + 报告
    """
    result = guard_lines(lines)
    output = []
    report_lines = []
    cross_conflicts_found = 0

    for line_idx, line in enumerate(result["safe_lines"]):
        # 跨段检测（仅对 safe 行做，避免重复标记）
        if context is not None and not context.is_empty:
            # 解析当前行的说话人和文本
            m = re.match(r'\[(Speaker [ABC])\]\s*\[[\d:.]+ - [\d:.]+\]\s*(.*)', line)
            if m:
                spk, txt = m.group(1), m.group(2)
                cross = check_cross_segment(txt, spk, context)
                if cross["conflict"]:
                    cross_conflicts_found += 1
                    if mark_inline:
                        output.append(f"{line}  ⚠️ [CROSS-CONFLICT]")
                    else:
                        output.append(line)
                        for iss in cross["issues"]:
                            report_lines.append(
                                f"  CROSS-CONFLICT: {iss['pair']} | "
                                f"prev='{iss['prev_text']}' → curr='{iss['curr_text']}'"
                            )
                    continue
        output.append(line)

    for item in result["flagged"]:
        if mark_inline:
            flags_str = ",".join(item["flags"])
            output.append(f"{item['line']}  ⚠️ [{flags_str}] conf={item['confidence']:.2f}")
        else:
            output.append(item["line"])
            report_lines.append(f"  WARN: {item['flags']} | {item['text'][:60]}")

    for item in result["rejected"]:
        if mark_inline:
            output.append(f"# REJECTED (conf={item['confidence']:.2f}): {item['line']}")
        report_lines.append(f"  REJECT: {item['flags']} | {item['text'][:60]}")

    stats = result.get('stats', {})
    report = [
        "=" * 60,
        f"Semantic Guard Report: {stats.get('total', 0)} lines",
        f"  Passed:  {stats.get('passed', 0)}",
        f"  Flagged: {stats.get('flagged', 0)}",
        f"  Rejected:{stats.get('rejected', 0)}",
        f"  Cross-segment conflicts: {cross_conflicts_found}",
        f"  Safe ratio: {stats.get('safe_ratio', 0):.1%}",
        "=" * 60,
    ] + report_lines

    return output, "\n".join(report)
