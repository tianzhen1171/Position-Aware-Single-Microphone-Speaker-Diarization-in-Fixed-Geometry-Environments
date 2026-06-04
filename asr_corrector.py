"""
航空领域 ASR 输出后处理纠错模块
基于航空术语词典对识别结果进行保守纠错
"""

import re

# ============================================================
# 一、已知误识别精准替换（Section 7 中的错误模式）
# ============================================================
# 仅在完全匹配或高度确定时替换，避免过度纠正

TERM_CORRECTIONS = {
    # --- 襟翼相关 ---
    "襟续": "襟翼",
    "襟绪": "襟翼",
    "襟翼打八": "襟翼八",      # 操作指令
    "金翼": "襟翼",
    "禁翼": "襟翼",

    # --- 起落架 ---

    # --- 自动驾驶 ---
    "自动航向": "自动驾驶",
    "自动驾驾": "自动驾驶",
    "自动驾驶仪": "自动驾驶",

    # --- 高度/气压 ---
    "修正海它能面": "修正海压",
    "修正海压面": "修正海压",
    "修正海呀": "修正海压",
    "标准海呀": "标准海压",
    "标准海压面": "标准海压",
    "决断高": "决断高度",

    # --- 速度 ---
    "失速速度": "失速速度",     # 保留

    # --- 抬轮 ---
    "你塔伦": "抬轮",
    "塔伦": "抬轮",
    "抬前轮": "抬轮",
    "抬轮离地": "抬轮离地",
    "讨论": "抬轮",           # ASR音近误识: tǎolùn → táilún
    "讨论了": "抬轮了",
    "台轮": "抬轮",
    "太伦": "抬轮",

    # --- 重量/平衡 ---
    "从重失得": "总重数据",
    "从重": "总重",
    "从动死灯": "总重数据",     # 新增误识别

    # --- 进近 ---
    "进进": "进近",
    "进近进": "进近",

    # --- 扰流板 ---
    "扰流板升起": "扰流板升起",
    "扰流板打开": "扰流板打开",

    # --- 发动机 ---
    "发动机火警": "发动机火警",
    "引气活门": "引气活门",

    # --- 其他 ---
    "襟翼告警超控": "襟翼告警超控",
    "备份放起落架": "备份放起落架",
    "防冲击姿势": "防冲击姿势",   # 数据集中的写法
    "俯仰姿势": "俯仰姿态",       # 标准术语
    "袖珍海压": "修正海压",       # 新增误识别
    "袖珍海": "修正海压",         # 新增误识别
    "高启": "高铁",               # 新增：人名干扰纠正
    "放下毛": "放起落架",         # 新增
    "摇动摇动": "舷动摇动",       # 新增（候选）

    # --- ASR音近误识 ---
    "航水": "航向",               # shuǐ/xiàng 声母混淆
    "收嘞": "收轮",               # lei/lún n/l混淆
    "收来": "收轮",
    "四分定": "是",
    "V 一起飞起飞": "V1 起飞",  # V1合并（V空格+一起飞起飞）
    "飞一起飞": "V1 起飞",       # V1合并
    "一起飞起飞": "V1 起飞",     # V1合并（一起飞起飞→V1起飞）
    "V 一起飞": "V1",            # V1合并（V空格+一起飞）
    "摇动摇动": "舷动摇动",       # 新增（候选）
}


# ============================================================
# 二、数字读法标准化（航空数字读法 → 数值）
# ============================================================
# 民航标准：洞幺两三四五六拐八九
# 仅在明确是数字代码的上下文中转换

DIGIT_MAP = {
    "洞": "0",
    "零": "0",      # 口语中也说"零"
    "幺": "1",
    "两": "2",
    "三": "3",
    "四": "4",
    "五": "5",
    "六": "6",
    "拐": "7",
    "八": "8",
    "九": "9",
}

# 触发数字转换的关键词（后面跟数字代码时转换）
NUM_TRIGGER_PREFIX = [
    "航向", "跑道", "高度", "速度", "修正海压",
    "标准海压", "应答机", "频率", "风", "能见度",
    "温度", "露点", "高度层",
]

# 不需要数字转换的关键词（普通数量词保留中文读法）
NUM_SKIP_PATTERNS = [
    "一个", "两个", "三个", "四个", "五个",
    "六个", "七个", "八个", "九个", "十个",
    "一两", "两三", "三四", "五六", "七八",
    "我们两个", "他们俩", "俩人",
]

# 航空数字字符集合（构建字符类用）
_DIGIT_CLASS = "".join(DIGIT_MAP.keys())

# ============================================================
# 三、中英混杂清理
# ============================================================

# 常见的中英文混杂模式
ENGLISH_CORRECTIONS = {
    "flap": "襟翼",
    "gear": "起落架",
    "engine": "发动机",
    "apu": "APU",
}

# ============================================================
# 四、冗余/噪音过滤
# ============================================================

# 单字语气词过滤（保留在句子中间的）
FILLER_WORDS = {"啊", "呀", "嗯", "呃", "哎", "哦", "哈"}

# ============================================================
# 主纠错函数
# ============================================================


def correct_text(text: str) -> str:
    """对单句 ASR 识别文本进行航空术语纠错"""
    if not text:
        return text

    original = text

    # 4.1 精准术语替换（长词优先，避免部分替换）
    # 按长度降序排列，优先匹配长词
    sorted_terms = sorted(TERM_CORRECTIONS.items(), key=lambda x: -len(x[0]))
    for wrong, correct in sorted_terms:
        if wrong in text:
            text = text.replace(wrong, correct)

    # 4.2 数字读法标准化（仅在航空代码上下文中）
    text = _standardize_numbers(text)

    # 4.3 中英混杂清理
    text = _clean_mixed_lang(text)

    # 4.4 重复字清理（保留原有的 clean_line 逻辑互补）
    text = _clean_repeats(text)

    # 4.5 冗余语气词过滤（"嗯嗯嗯" → "嗯"，去掉句首尾孤立的语气词）
    text = _clean_filler_words(text)

    return text


def _standardize_numbers(text: str) -> str:
    """将航空数字读法转换为数值"""
    # 仅在触发前缀后转换
    # 处理模式："航向幺两洞" → "航向120"
    for prefix in NUM_TRIGGER_PREFIX:
        # 找到包含该前缀的位置
        idx = text.find(prefix)
        if idx == -1:
            continue
        # 提取前缀后面的内容
        after = text[idx + len(prefix):]
        # 检测数字读法序列（2-3个连续的数字字）
        digits = []
        i = 0
        while i < len(after) and after[i] in DIGIT_MAP:
            digits.append(DIGIT_MAP[after[i]])
            i += 1
        if 2 <= len(digits) <= 4:
            replacement = prefix + "".join(digits)
            old = prefix + after[:i]
            text = text.replace(old, replacement, 1)

    # 独立数字代码：3-4位纯航空数字读法
    # 例如 "幺两洞洞" → "1200"
    # 用正则找连续的航空数字
    # 只转换长度 >= 3 的数字序列（排除单个"幺""两"等）
    text = re.sub(
        rf"(?<!\w)([{_DIGIT_CLASS}]{{3,}})(?!\w)",
        lambda m: "".join(DIGIT_MAP.get(c, c) for c in m.group(1)),
        text
    )

    return text


def _clean_mixed_lang(text: str) -> str:
    """清理中英混杂"""
    # 简单的英文术语替换
    text_lower = text.lower()
    for eng, cn in ENGLISH_CORRECTIONS.items():
        if eng in text_lower:
            # 只替换独立英文词
            text = re.sub(rf"\b{eng}\b", cn, text, flags=re.IGNORECASE)
    return text


def _clean_repeats(text: str) -> str:
    """字符级重复清理（补充 clean_line）"""
    # 连续 4+ 相同字符 → 保留 2 个
    text = re.sub(r'(.)\1{3,}', r'\1\1', text)
    # 连续 2+ 重复二字词 → 保留 1 个
    text = re.sub(r'(.{2,}?)\1{2,}', r'\1', text)
    return text


def _clean_filler_words(text: str) -> str:
    """过滤冗余语气词（嗯啊呃等），避免一长串断开的影响阅读"""
    if not text:
        return text
    # 连续 3+ 相同语气词 → 保留 1 个（"嗯嗯嗯" → "嗯"）
    for ch in FILLER_WORDS:
        text = re.sub(rf'{re.escape(ch)}{{3,}}', ch, text)
    # 去掉句首和句尾的孤立语气词（保留句子中间的）
    # 如 "嗯 好的" → "好的"，"好的 嗯" → "好的"
    filler_pattern = r'[\s，。、；：]*[' + ''.join(re.escape(c) for c in FILLER_WORDS) + r']+[\s，。、；：]*'
    text = re.sub(f'^{filler_pattern}', '', text)
    text = re.sub(f'{filler_pattern}$', '', text)
    # 如果剩下纯语气词或空字符串，返回空
    text_stripped = text.strip(' 。，、；：！？')
    if not text_stripped or all(c in FILLER_WORDS | {' ', '　'} for c in text_stripped):
        return ''
    return text.strip()


def correct_lines(lines: list) -> list:
    """对 lines 列表（带或不带时间戳/说话人标签）进行批量纠错"""
    result = []
    for line in lines:
        if not line:
            continue
        # 匹配两种格式:
        #   [MM:SS.mmm - MM:SS.mmm] text
        #   [Speaker A] [MM:SS.mmm - MM:SS.mmm] text
        ts_match = re.match(r'^((?:\[Speaker [A-C]\]\s*)?\[[\d:. -]+\])\s*(.*)', line)
        if ts_match:
            prefix, content = ts_match.groups()
            corrected = correct_text(content)
            result.append(f"{prefix} {corrected}")
        else:
            result.append(correct_text(line))
    return result
