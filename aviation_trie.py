"""
航空术语 Trie 前缀树 + 软深度自适应偏置
=========================================
将 70+ 条硬编码正则规则升级为 Trie 前缀树约束。

核心创新："三态软约束"
  - 在 Trie 中且深度大 → 强 bonus（深节点=高确定性术语）
  - 在 Trie 中但深度浅 → 弱 bonus（浅节点=可能是术语前缀）
  - 不在 Trie 中 → 轻惩罚（非航空术语）

用法:
  from aviation_trie import AviationTrie, trie_correct_text
  trie = AviationTrie()
  corrected = trie.correct("襟续八，确认")  # → "襟翼八，确认"
"""

import re
from collections import defaultdict

import torch as _torch


# ============================================================
# 航空术语词表
# ============================================================
# 从 asr_corrector.py 和 航空术语词典_完整版.md 提取
AVIATION_TERMS = [
    '0<F≤1', '0<S<1', '10 kt', '1<F≤2', '2<F≤3', '500ft', 'ACTIVE', 'AP',
    'APU', 'APU FIRE', 'APU火警', 'ARM', 'AT', 'ATC', 'AUTOPILOT FAULT', 'BATT ONLY',
    'Briefing', 'CAS信息', 'CLOSE', 'CONFIGURATION', 'Check', 'Confirm', 'DISCH', 'DME',
    'Divert', 'ECAM', 'EICAS', 'EMER PWR ONLY', 'ENG FIRE', 'EXTEND', 'F=0', 'F=3',
    'FIRE SYS FAULT', 'FL100', 'FL180', 'FLAPS FAULT', 'FUEL IMBALANCE', 'GPS', 'HYD 1+2 PRESS LO', 'HYD 1+3 PRESS LO',
    'HYD 2 PRESS LO', 'HYD 2+3 PRESS LO', 'HYD 3 PRESS LO', 'Handle', 'ICE DETECTED', 'Monitor', 'NDB', 'OFF',
    'ON', 'OPEN', 'Press', 'Push', 'RETRACT', 'Release', 'Rotate', 'S=0',
    'S=1', 'SLATS FAULT', 'STALL ADVANCE', 'Select', 'Set', 'Shutdown', 'TCAS', 'V1',
    'V2', 'VFTO', 'VHF', 'VLS', 'VLS+10', 'VLS+15', 'VR', 'VREF',
    'VREF+25', 'VREF+35', 'VTO', 'Verify', '一万', '一千五', '一千六百', '三六洞',
    '三千', '上高度', '下滑道', '下降', '下降率', '下高度', '两五洞', '两六洞',
    '中央油箱泵', '中间进近', '主起落架', '五百英尺', '五边', '交叉检查', '交输供油阀', '交通系统',
    '人工修正', '仅电池供电', '侧滑', '侧滑指示器', '保持一边', '信标台', '修正海压', '俯仰姿态',
    '俯仰角', '停留刹车', '光洁构型', '光洁构型速度', '六千', '关车', '关闭', '再循环风扇',
    '决断高', '决断高度', '减速板', '初始爬升', '刹车', '刹车蓄压器', '前缘襟翼', '前货舱通风',
    '前起落架', '前轮转弯', '副翼', '加力', '加热', '加速高度', '动力转换装置', '升降舵',
    '压差', '双液压失效', '反推', '反推力杆', '反推装置', '发动机', '发动机停车', '发动机启动',
    '发动机失效', '发动机火警', '发动机防冰', '发电机', '可以起飞', '右转航向', '后缘襟翼', '后货舱通风',
    '喷洒泡沫', '地速', '地面扰流板', '地面扰流板升起', '场压', '坡度', '垂直速度', '增压',
    '增速', '处置', '备份刹车', '备份放开关', '备份放起落架', '备降', '复飞', '多功能扰流板',
    '失压', '失速速度', '好嘞', '好的', '客舱电源', '客舱通知', '导航', '巡航',
    '巡航高度', '左转航向', '幺两洞', '幺洞洞', '应急冲压空气', '应急撤离', '应急照明', '应急电源',
    '应答机', '应答机编码', '座舱增压', '座舱高度', '建议速度', '引气', '引气活门', '忽略告警',
    '总重', '总重数据', '恢复正常', '恢复设置', '我可以起飞吗', '打开', '执行', '执行程序',
    '扰流板', '扰流板升起', '扰流板打开', '抄收', '报告', '抬轮', '抬轮离地', '抬轮速度',
    '拉平', '指示空速', '按压', '接地', '接地速度', '接地高度', '接通', '控制保持',
    '推力', '推力杆', '推力调定', '推开', '收到', '收到进近', '收回', '收襟翼',
    '收襟翼速度', '改航', '放出', '放行', '放襟翼', '断开', '断开自动', '断路器',
    '方向舵', '无油重量', '无线电高度', '明白', '最低下降高度', '最后进近', '最大320kt', '最大350kt',
    '最大侧风', '最大连续推力', '最大飞行速度', '最小250kt', '最小飞行速度', '机场标高', '机翼油箱泵', '机翼防冰',
    '构型', '构型告警', '标准海压', '校准空速', '检查', '检查单', '检查单执行', '横滚',
    '正常刹车', '气压基准', '气源', '油量', '洞三六', '洞洞三', '液压', '液压压力低',
    '液压油温度', '液压油量', '液压电动泵', '液压系统', '滑行', '激活', '火警开关', '灭火剂释放',
    '灭火操作', '烟雾', '燃油', '燃油不平衡', '燃油控制开关', '燃油泄漏', '爬升', '爬升率',
    '甚高频全向信标', '电气', '电气应急构型', '电源', '监控', '盘旋等待', '目标速度', '目视进近',
    '盲降', '盲降进近', '盲降频率', '真空速', '着陆', '着陆构型', '着陆检查单', '着陆滑跑',
    '着陆距离修正', '着陆重量', '确认', '空调', '空调冒烟', '空调组件', '空速', '等待',
    '简令', '紧急情况宣布', '组件', '终止进近', '结冰', '缝翼', '缝翼操作', '联系',
    '能见度', '自动刹车', '自动油门', '自动油门接通', '自动油门断开', '自动驾驶', '自动驾驶仪', '自动驾驶接通',
    '自动驾驶断开', '航向', '航向选择', '航路', '航路点', '航道', '襟缝翼', '襟翼',
    '襟翼1', '襟翼FULL', '襟翼一', '襟翼三', '襟翼三卡位', '襟翼二', '襟翼五', '襟翼全',
    '襟翼八', '襟翼四', '襟翼操作', '襟翼收', '襟翼放', '解冻', '许可', '设置',
    '证实', '请求', '请求下', '请求优先落地', '请求等待', '调定', '起始进近', '起落架',
    '起落架告警超控', '起落架手柄', '起落架收', '起落架收上', '起落架放', '起落架放下', '起飞', '起飞构型',
    '起飞检查单', '起飞滑跑', '起飞重量', '超速', '超障高度', '跑道三五右', '跑道三六左', '跑道两两',
    '跑道入口', '跑道可以落地', '跑道幺八', '跑道末端', '转换高度', '过渡高度', '过渡高度层', '迎角',
    '进跑道', '进近', '进近检查单', '进近速度', '逆风', '通波', '通知', '通讯',
    '速度100kt', '速度150kt', '配平', '释压操作', '释放', '重力放起落架', '重心', '重心后移',
    '防冲击姿势', '防滑', '防火系统', '雷达', '雷达看到了', '需要改航', '顺风', '预位',
    '预位扰流板', '预位自动', '颠簸', '风切变', '飞行指引', '飞行控制', '飞行管理', '飞行高度层',
    '马赫数', '马赫数配平', '高度', '高度保持', '高度层',
]

# 音近/常见误识别 → 正确术语 (从 asr_corrector.py 融合)
PHONETIC_CORRECTIONS = {
    "襟续": "襟翼",
    "襟绪": "襟翼",
    "金翼": "襟翼",
    "禁翼": "襟翼",
    "修正海它能面": "修正海压",
    "修正海压面": "修正海压",
    "修正海呀": "修正海压",
    "袖珍海压": "修正海压",
    "袖珍海": "修正海压",
    "标准海呀": "标准海压",
    "标准海压面": "标准海压",
    "决断高": "决断高度",
    "自动航向": "自动驾驶",
    "自动驾驾": "自动驾驶",
    "自动驾驶仪": "自动驾驶",
    "抬前轮": "抬轮",
    "塔伦": "抬轮",
    "你塔伦": "抬轮",
    "进进": "进近",
    "进近进": "进近",
    "从重": "总重",
    "从重失得": "总重数据",
    "从动死灯": "总重数据",
    "俯仰姿势": "俯仰姿态",
    "放下毛": "放起落架",
    "摇动摇动": "舷动摇动",
    "高启": "高铁",
}


# ============================================================
# Trie 数据结构
# ============================================================
class TrieNode:
    __slots__ = ("children", "is_terminal", "depth", "term")

    def __init__(self, depth=0):
        self.children = {}        # char → TrieNode
        self.is_terminal = False  # 是否是一个完整术语的末尾
        self.depth = depth        # 当前节点深度（字符数）
        self.term = None          # 如果 is_terminal，记录术语字符串


class AviationTrie:
    """
    航空术语前缀树。

    特性：
      - 前缀查询 O(k)，k 为字符串长度
      - 返回匹配深度（用于深度自适应偏置强度）
      - 支持返回"下一个合法字符集"（用于 beam search biasing）
    """

    def __init__(self):
        self.root = TrieNode(depth=0)
        self.all_terms = set()
        self._build()

    def _build(self):
        """从词表构建 Trie"""
        for term in AVIATION_TERMS:
            self.insert(term)

    def insert(self, term: str):
        """插入一个术语"""
        term = term.strip()
        if not term:
            return
        self.all_terms.add(term)
        node = self.root
        for ch in term:
            if ch not in node.children:
                node.children[ch] = TrieNode(depth=node.depth + 1)
            node = node.children[ch]
        node.is_terminal = True
        node.term = term

    def search(self, text: str) -> dict:
        """
        在 Trie 中搜索前缀匹配。

        Returns:
            dict:
                "matched": bool — 是否完全匹配某个术语
                "partial": bool — 是否是某个术语的前缀但未完成
                "depth": int — 匹配到的最大深度
                "matched_terms": list — 匹配到的术语列表
                "next_chars": set — 如果是前缀，接下来哪些字符合法
        """
        node = self.root
        depth = 0
        matched_terms = []

        for i, ch in enumerate(text):
            if ch in node.children:
                node = node.children[ch]
                depth = i + 1
                if node.is_terminal:
                    matched_terms.append(node.term)
            else:
                break

        result = {
            "matched": len(matched_terms) > 0,
            "partial": depth > 0 and not (len(matched_terms) > 0 and depth == len(text)),
            "depth": depth,
            "matched_terms": matched_terms,
            "next_chars": set(node.children.keys()) if depth > 0 else set(),
        }
        return result

    def get_depth_bonus(self, text: str) -> float:
        """
        计算深度自适应偏置强度 ∈ [0, 1]。

        三态逻辑：
          - 完整匹配术语 → bonus = min(1.0, depth / min_term_len)
          - 前缀匹配中 → bonus = 0.3 * depth / max(1, len(text))
          - 无匹配 → bonus = 0
        """
        result = self.search(text)
        if result["matched"]:
            # 完整匹配：深度越深 bonus 越大
            min_len = min(len(t) for t in AVIATION_TERMS) if AVIATION_TERMS else 3
            return min(1.0, result["depth"] / max(1, min_len))
        elif result["partial"]:
            # 前缀匹配：部分 bonus
            return 0.3 * result["depth"] / max(1, len(text))
        return 0.0

    def correct_text(self, text: str) -> str:
        """
        用 Trie 对单句进行术语纠错（替换 asr_corrector.py 的 70 条规则）。

        策略：
          1. 先用音近表做快速替换
          2. 再滑动窗口查询 Trie，对不在 Trie 中的可疑片段标记
          3. 最大正向匹配分词 + Trie 验证
        """
        if not text:
            return text

        # Step 1: 音近替换（长词优先）
        sorted_phonetic = sorted(PHONETIC_CORRECTIONS.items(), key=lambda x: -len(x[0]))
        for wrong, correct in sorted_phonetic:
            if wrong in text:
                text = text.replace(wrong, correct)

        # Step 2: 正向最大匹配 + 重写
        result = self._max_forward_match(text)
        return result

    def _max_forward_match(self, text: str) -> str:
        """
        正向最大匹配分词 + Trie 验证。
        对不在 Trie 中的连续字符段保持原样，
        对在 Trie 中的术语段确保正确。
        """
        i = 0
        output_parts = []

        while i < len(text):
            # 跳过非中文字符
            if not ('一' <= text[i] <= '鿿' or '㐀' <= text[i] <= '䶿'):
                output_parts.append(text[i])
                i += 1
                continue

            # 最大正向匹配
            node = self.root
            best_match_len = 0
            j = i
            while j < len(text) and text[j] in node.children:
                node = node.children[text[j]]
                j += 1
                if node.is_terminal:
                    best_match_len = j - i

            if best_match_len > 0:
                output_parts.append(text[i:i + best_match_len])
                i += best_match_len
            else:
                # 无匹配，保留原字符（可能是语气词/非术语）
                output_parts.append(text[i])
                i += 1

        return "".join(output_parts)

    def tokenize(self, text: str) -> list:
        """Trie 分词"""
        tokens = []
        i = 0
        while i < len(text):
            ch = text[i]
            if not ('一' <= ch <= '鿿' or '㐀' <= ch <= '䶿'):
                tokens.append({"text": ch, "is_term": False, "depth": 0})
                i += 1
                continue

            node = self.root
            best_match_len = 0
            j = i
            while j < len(text) and text[j] in node.children:
                node = node.children[text[j]]
                j += 1
                if node.is_terminal:
                    best_match_len = j - i

            if best_match_len > 0:
                tokens.append({
                    "text": text[i:i + best_match_len],
                    "is_term": True,
                    "depth": best_match_len,
                })
                i += best_match_len
            else:
                tokens.append({"text": ch, "is_term": False, "depth": 0})
                i += 1
        return tokens


# ============================================================
# 与 ASR 置信度联动的软偏置
# ============================================================
def trie_bias_score(
    trie: AviationTrie,
    token: str,
    acoustic_confidence: float = 0.5,
    context_depth: int = 0,
) -> float:
    """
    计算 Trie 偏置分数（用于 ASR beam re-scoring）。

    核心创新：声学-先验互补
      - 声学置信度高 → Trie bonus 低（避免过度偏置）
      - 声学置信度低 → Trie bonus 高（术语先验补偿）

    Args:
        trie: AviationTrie 实例
        token: 当前 token 字符串
        acoustic_confidence: 声学模型对该 token 的置信度 [0,1]
        context_depth: 前缀上下文在 Trie 中的深度

    Returns:
        bias: 偏置分数（加到 logit 上）
    """
    # 深度自适应基础 bonus
    depth_bonus = trie.get_depth_bonus(token)

    # 声学-先验互补因子
    # 声学 confidence 低时，trie bonus 主导；高时，trust 声学
    complement_factor = 1.0 - acoustic_confidence

    # 上下文深度加权（前缀越深，当前 token 预期越明确）
    depth_weight = min(1.0, context_depth / 5.0)

    bias = depth_bonus * complement_factor * (0.5 + 0.5 * depth_weight)
    return bias


# ============================================================
# 便捷函数
# ============================================================
# 全局单例
_TRIE = None


def get_trie() -> AviationTrie:
    global _TRIE
    if _TRIE is None:
        _TRIE = AviationTrie()
    return _TRIE


def trie_correct_text(text: str) -> str:
    """Trie 术语纠错（便捷函数）"""
    return get_trie().correct_text(text)


def trie_correct_lines(lines: list) -> list:
    """对 lines 列表进行 Trie 纠错（支持带说话人标签的格式）"""
    result = []
    for line in lines:
        if not line:
            continue
        # 匹配: [Speaker A] [MM:SS.mmm - MM:SS.mmm] text
        ts_match = re.match(r'^((?:\[Speaker [A-C]\]\s*)?\[[\d:. -]+\])\s*(.*)', line)
        if ts_match:
            prefix, content = ts_match.groups()
            corrected = trie_correct_text(content)
            result.append(f"{prefix} {corrected}")
        else:
            result.append(trie_correct_text(line))
    return result


# ============================================================
# TrieLogitsProcessor — 解码时实时偏置航空术语
# ============================================================


class TrieLogitsProcessor:
    """
    HuggingFace LogitsProcessor: 在 ASR 模型 beam search 的每一步，
    用 token 级别的 Trie 前缀树给航空术语后继 token 加偏置。

    核心改进（v2）：
      - token 级别匹配：预编码所有术语为 token ID 序列，直接在 token
        空间做前缀匹配，消除字符→token 的不对齐问题
      - 更高偏置强度：bias_base=15.0, cap=30.0，足以影响 beam search
      - 405 条术语词汇（从完整航空词典提取）

    用法：
        trie = get_trie()
        processor = TrieLogitsProcessor(trie, tokenizer)
        model.generate(..., logits_processor=[processor])
    """

    def __init__(self, trie: AviationTrie, tokenizer,
                 bias_base: float = 8.0, bias_depth_scale: float = 1.0,
                 lookback_tokens: int = 40, bias_cap: float = 30.0):
        self.trie = trie
        self.tokenizer = tokenizer
        self.bias_base = bias_base
        self.bias_depth_scale = bias_depth_scale
        self.lookback_tokens = lookback_tokens
        self.bias_cap = bias_cap

        # 构建 token 级别 Trie: {token_id: {token_id: {...}, "__TERM__": True}}
        self._token_trie = {}
        self._build_token_trie()

    def _build_token_trie(self):
        """预编码所有术语为 token ID 序列，构建 token 级前缀树"""
        for term in self.trie.all_terms:
            token_ids = self.tokenizer.encode(term, add_special_tokens=False)
            if not token_ids:
                continue
            node = self._token_trie
            for tid in token_ids:
                if tid not in node:
                    node[tid] = {}
                node = node[tid]
            node["__TERM__"] = True

    @_torch.no_grad()
    def __call__(self, input_ids: _torch.LongTensor,
                 scores: _torch.FloatTensor) -> _torch.FloatTensor:
        """
        Args:
            input_ids: (batch_size, seq_len) 已生成的 token 序列（含 prompt）
            scores: (batch_size, vocab_size) 下一步的 logits
        Returns:
            scores: 修改后的 logits，航空术语后继 token 被加分
        """
        for batch_idx in range(input_ids.shape[0]):
            # 取最近 N 个 token
            seq = input_ids[batch_idx, -self.lookback_tokens:].tolist()

            valid_next_tokens = set()
            best_depth = 0

            # 从每个位置尝试匹配 token 前缀
            for start_pos in range(len(seq)):
                node = self._token_trie
                depth = 0
                for pos in range(start_pos, len(seq)):
                    tid = seq[pos]
                    if tid not in node:
                        break
                    node = node[tid]
                    depth += 1
                if depth > 0:
                    # 收集该节点下的合法后继 token
                    for next_tid in node:
                        if next_tid != "__TERM__":
                            valid_next_tokens.add(next_tid)
                    if depth > best_depth:
                        best_depth = depth

            if best_depth == 0 or not valid_next_tokens:
                continue

            # 声学置信度门控: 模型越确定，Trie 越不干预
            probs = _torch.softmax(scores[batch_idx], dim=-1)
            top1_prob = probs.max().item()
            confidence_scale = max(0.0, 1.0 - top1_prob)

            if confidence_scale <= 0.01:
                continue

            # 深度自适应偏置 × 声学不确定性
            bias = (self.bias_base + self.bias_depth_scale * best_depth) * confidence_scale
            bias = min(bias, self.bias_cap)

            for tid in valid_next_tokens:
                if tid < scores.shape[1]:
                    scores[batch_idx, tid] += bias

        return scores


def create_trie_logits_processor(tokenizer, bias_base: float = 8.0, bias_depth_scale: float = 1.0):
    """便捷工厂：创建绑定 tokenizer 的 TrieLogitsProcessor"""
    return TrieLogitsProcessor(get_trie(), tokenizer, bias_base, bias_depth_scale)
