# 高噪音场景长音频识别脚本
# 流程：MP3/WAV → ffmpeg降噪转换 → VAD分段 → Qwen3-ASR推理 → 时间戳断句 → 输出txt
# 输出：每个音频同目录同名 .txt，每句一行

import os
import sys
import subprocess
import tempfile
import warnings
from pathlib import Path

import numpy as np
import torch
import torchaudio
import soundfile as sf
import noisereduce as nr
from funasr import AutoModel
from tqdm import tqdm

warnings.filterwarnings("ignore")
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["TMPDIR"] = r"E:\voicehandle_app\tmp"
os.environ["TEMP"]   = r"E:\voicehandle_app\tmp"
os.environ["TMP"]    = r"E:\voicehandle_app\tmp"
os.makedirs(r"E:\voicehandle_app\tmp", exist_ok=True)

from qwen_asr import Qwen3ASRModel
from asr_corrector import correct_lines
from speaker_diarization import speaker_diarize, SpeakerEmbedder, correct_labels_by_role, correct_labels_by_text_score, split_embedded_pm_callouts
from aviation_trie import trie_correct_lines

# 导入统一配置
_VOICEHANDLE_DIR = r"E:\voicehandle_app"
if _VOICEHANDLE_DIR not in sys.path:
    sys.path.insert(0, _VOICEHANDLE_DIR)
from config import QWEN3_CHECKPOINT, FUNASR_VAD_MODEL, FUNASR_PUNC_MODEL

# ===================== 配置 =====================
AUDIO_ROOT   = Path(r"E:\Qwen3-ASR-main\aviation_test")
MODEL_PATH   = Path(QWEN3_CHECKPOINT)
INFERENCE_OUTPUT_DIR = Path(r"E:\Qwen3-ASR-main\aviation_test\微调后识别结果")  # None=与音频同目录
LANGUAGE     = "Chinese"
SR           = 16000

# VAD 参数
VAD_MODE          = 2       # 0-3，2更积极过滤噪音（原1会把背景噪声识别成语音）
FRAME_MS          = 30      # 每帧时长(ms)，webrtcvad支持10/20/30
MAX_SEG_SEC       = 25      # 单段最长秒数（防OOM）
MIN_SEG_SEC       = 0.3     # 单段最短秒数（降低以捕获B的短应答"四百""六百"）
SILENCE_THRESH_MS = 200     # 静音超过此时长则断句（ms），降到200ms分离快速对话
PAD_SEC           = 0.15    # 每段首尾填充秒数（降低以避免过度合并A/B交替）

# 能量过滤参数（去除背景噪音，保留主/副驾驶双人声）
ENERGY_PERCENTILE = 8       # 能量百分位：保留能量高于此百分位的段（8%=保留92%，捕获小声说话）
NOISE_FLOOR_RMS   = 0.003   # 绝对静音阈值(RMS)：低于此值直接丢弃（≈ -50 dBFS，捕获小声交叉语音）

# 段合并参数（解决自然停顿导致一句话被拆开的问题）
MERGE_GAP_SEC     = 0.10    # 相邻段间隔小于此值则合并（秒），极短以分离A/B快速交替

# FunASR 模型路径（从 config.py 读取）
VAD_MODEL_PATH  = Path(FUNASR_VAD_MODEL)
PUNC_MODEL_PATH = Path(FUNASR_PUNC_MODEL)

# ================================================

# FunASR 模型缓存（进程内单例）
_FUNASR_VAD  = None
_FUNASR_PUNC = None

# 声纹嵌入提取器（进程内单例，加载 CAM++ 需数秒）
_SPEAKER_EMBEDDER = None

def _get_speaker_embedder():
    global _SPEAKER_EMBEDDER
    if _SPEAKER_EMBEDDER is None:
        _SPEAKER_EMBEDDER = SpeakerEmbedder()
    return _SPEAKER_EMBEDDER

def _get_vad_model():
    global _FUNASR_VAD
    if _FUNASR_VAD is None:
        _FUNASR_VAD = AutoModel(model=str(VAD_MODEL_PATH), disable_update=True)
    return _FUNASR_VAD

def _get_punc_model():
    global _FUNASR_PUNC
    if _FUNASR_PUNC is None:
        _FUNASR_PUNC = AutoModel(model=str(PUNC_MODEL_PATH), disable_update=True)
    return _FUNASR_PUNC


def load_audio(path: Path) -> np.ndarray:
    """用 torchaudio 加载任意音频，返回 16kHz 单声道 float32"""
    audio, orig_sr = torchaudio.load(str(path))
    # 多声道 → 单声道
    if audio.shape[0] > 1:
        audio = audio.mean(dim=0, keepdim=True)
    # 重采样到目标采样率
    if orig_sr != SR:
        audio = torchaudio.functional.resample(audio, orig_sr, SR)
    return audio.squeeze(0).numpy().astype(np.float32)


def noisereduce_denoise(audio: np.ndarray) -> np.ndarray:
    """noisereduce 谱减法二次降噪（用前0.5s估计噪声基底）。
    prop_decrease=0.6 而非 0.8，避免过滤背景人声。"""
    noise_sample = audio[:SR // 2] if len(audio) > SR // 2 else audio
    return nr.reduce_noise(y=audio, sr=SR, y_noise=noise_sample, prop_decrease=0.6)


def float32_to_pcm16(audio: np.ndarray) -> bytes:
    audio_clipped = np.clip(audio, -1.0, 1.0)
    pcm = (audio_clipped * 32767).astype(np.int16)
    return pcm.tobytes()


def _vad_segments_from_numpy(audio: np.ndarray, model_path: str = None) -> list:
    """Run FunASR FSMN-VAD on numpy audio via Python 3.9 subprocess, return [(start_ms, end_ms), ...]."""
    import tempfile, json, subprocess
    fd, tmp_path = tempfile.mkstemp(suffix='.wav', dir=r"E:\voicehandle_app\tmp")
    os.close(fd)
    try:
        sf.write(tmp_path, audio, SR)
        py39 = r"C:\Users\dong423\AppData\Local\Programs\Python\Python39\python.exe"
        vad_script = r"E:\voicehandle_app\tmp\vad_helper.py"
        cmd = [py39, vad_script, tmp_path]
        if model_path:
            cmd.append(model_path)
        proc = subprocess.run(
            cmd,
            capture_output=True, text=True, timeout=120,
        )
        if proc.returncode != 0:
            print(f"  [VAD subprocess stderr]: {proc.stderr[:500]}")
            return []
        # Extract JSON from last line (skip funasr progress bar noise)
        lines = [l.strip() for l in proc.stdout.strip().splitlines() if l.strip()]
        if not lines:
            return []
        try:
            vals = json.loads(lines[-1])
        except json.JSONDecodeError:
            return []
        return [(int(s), int(e)) for s, e in vals]
    finally:
        try:
            os.unlink(tmp_path)
        except Exception:
            pass


def _energy_scan(audio, existing_segments, min_frames, pad_frames):
    """Scan audio for quiet speech regions missed by neural VAD.
    Uses RMS energy threshold to find low-energy but non-silent audio."""
    window_samples = int(0.1 * SR)  # 100ms windows
    hop_samples = window_samples // 2  # 50% overlap
    if len(audio) < window_samples:
        return []

    # Compute RMS in windows
    num_windows = (len(audio) - window_samples) // hop_samples + 1
    rms_vals = np.zeros(num_windows)
    for i in range(num_windows):
        start = i * hop_samples
        chunk = audio[start:start + window_samples]
        rms_vals[i] = np.sqrt(np.mean(chunk ** 2))

    # Build a mask of samples already covered by VAD segments
    covered = np.zeros(len(audio), dtype=bool)
    for seg_start, seg_end, _ in existing_segments:
        covered[seg_start:seg_end] = True

    # Find energy peaks in uncovered regions
    energy_thresh = max(NOISE_FLOOR_RMS, np.percentile(rms_vals, ENERGY_PERCENTILE))
    speech_mask = rms_vals > energy_thresh

    new_segments = []
    i = 0
    while i < num_windows:
        if speech_mask[i]:
            # Check if this window is mostly uncovered
            w_start = i * hop_samples
            w_end = min(len(audio), w_start + window_samples)
            coverage = np.mean(covered[w_start:w_end]) if w_end > w_start else 1.0
            if coverage < 0.5:  # less than 50% already covered by VAD
                # Expand to find full speech region
                j = i
                while j < num_windows and speech_mask[j]:
                    j += 1
                seg_start = max(0, i * hop_samples - pad_frames)
                seg_end = min(len(audio), (j - 1) * hop_samples + window_samples + pad_frames)
                # Merge any immediately adjacent existing segment
                chunk = audio[seg_start:seg_end]
                if len(chunk) >= min_frames:
                    new_segments.append((seg_start, seg_end, chunk))
                i = j
            else:
                i += 1
        else:
            i += 1

    return new_segments


def vad_split(audio: np.ndarray, sensitive: bool = True) -> list:
    """
    FunASR FSMN-VAD neural speech detection + energy fallback + post-processing.
    Returns [(start_sec, end_sec, audio_chunk), ...]

    sensitive=True: 使用高灵敏度模型捕获小声/远场说话 (PM通道等)
    """
    min_frames = int(MIN_SEG_SEC * SR)
    max_frames = int(MAX_SEG_SEC * SR)
    pad_frames = int(SR * PAD_SEC)

    # 1. Neural VAD
    from config import FUNASR_VAD_MODEL, FUNASR_VAD_MODEL_SENSITIVE
    model_path = FUNASR_VAD_MODEL_SENSITIVE if sensitive else FUNASR_VAD_MODEL
    raw_ms = _vad_segments_from_numpy(audio, model_path=model_path)
    if not raw_ms:
        return []

    # 2. Convert ms → samples, add padding, keep min-length chunks
    raw_segments = []
    for start_ms, end_ms in raw_ms:
        start_samp = max(0, int(start_ms / 1000 * SR) - pad_frames)
        end_samp = min(len(audio), int(end_ms / 1000 * SR) + pad_frames)
        chunk = audio[start_samp:end_samp]
        if len(chunk) >= min_frames:
            raw_segments.append((start_samp, end_samp, chunk))

    if not raw_segments:
        return []

    # 3. Merge close-adjacent segments (natural pause within a turn)
    merged = [list(raw_segments[0])]
    for start, end, chunk in raw_segments[1:]:
        prev_start, prev_end, prev_chunk = merged[-1]
        gap_sec = (start - prev_end) / SR
        if gap_sec < MERGE_GAP_SEC:
            merged_chunk = np.concatenate([prev_chunk, chunk])
            merged[-1] = [prev_start, end, merged_chunk]
        else:
            merged.append([start, end, chunk])

    # 4. Split overlong segments, output
    result = []
    for seg_start, seg_end, chunk in merged:
        for i in range(0, len(chunk), max_frames):
            sub = chunk[i:i + max_frames]
            if len(sub) < min_frames:
                continue
            abs_start = seg_start + i
            abs_end = abs_start + len(sub)
            result.append((abs_start / SR, abs_end / SR, sub))

    return result


# ===================== 标点恢复 =====================
_PUNC_MAP = {2: '，', 3: '。', 4: '？', 5: '、'}

def punctuate_text(text: str) -> str:
    """用 FunASR Punctor 给文本加中文标点。"""
    if not text or not text.strip():
        return text
    try:
        model = _get_punc_model()
        result = model.generate(input=text.strip())
        pa = result[0]['punc_array']
        # 保护：punc_array 比文本短时说明模型处理异常，返回原文避免截断
        if len(pa) != len(text.strip()):
            return text.strip()
        output = ''
        for ch, pid in zip(text.strip(), pa):
            output += ch
            pid_int = int(pid)
            if pid_int in _PUNC_MAP:
                output += _PUNC_MAP[pid_int]
        # 清理英文单词中间的误插标点（wat。er → water, tos，s → toss）
        import re
        output = re.sub(r'([a-zA-Z])[，。？、]([a-zA-Z])', r'\1\2', output)
        return output
    except Exception:
        return text


def punctuate_line(line: str) -> str:
    """对时间戳行（[MM:SS.mmm - MM:SS.mmm] text）中的文本部分加标点。"""
    import re
    m = re.match(r'^(\[[^\]]+\])\s*(.*)', line)
    if not m:
        return line
    text = m.group(2)
    if not text:
        return line
    punc_text = punctuate_text(text)
    return f"{m.group(1)} {punc_text}" if punc_text else line


# ===================================================

def segments_to_lines(all_results: list, speaker_labels: list = None,
                      confidences: list = None, confidence_tiers: list = None) -> list:
    """
    VAD 段带起止时间戳输出为一行。
    all_results: [(start_sec, end_sec, text), ...]
    speaker_labels: list of str like "Speaker A", "Speaker B"
    confidences: list of float, optional confidence scores
    confidence_tiers: list of str ("high"/"low"/"unknown"), optional
    输出格式: [Speaker A] [MM:SS.mmm - MM:SS.mmm] 文本 [LOW-CONF conf=0.45]
    """
    lines = []
    for i, (start_sec, end_sec, text) in enumerate(all_results):
        if not (text and text.strip()):
            continue
        start_mm = int(start_sec // 60)
        start_ss = start_sec % 60
        end_mm = int(end_sec // 60)
        end_ss = end_sec % 60
        ts = f"[{start_mm:02d}:{start_ss:06.3f} - {end_mm:02d}:{end_ss:06.3f}]"
        spk_tag = f"[{speaker_labels[i]}] " if speaker_labels and i < len(speaker_labels) else ""

        conf_suffix = ""
        if confidence_tiers and i < len(confidence_tiers):
            tier = confidence_tiers[i]
            conf = confidences[i] if confidences and i < len(confidences) else 0.0
            if tier == "unknown":
                conf_suffix = f" [REJECTED conf={conf:.2f}]"
            elif tier == "low":
                conf_suffix = f" [LOW-CONF conf={conf:.2f}]"

        lines.append(f"{spk_tag}{ts} {text.strip()}{conf_suffix}")
    return lines


def clean_line(text: str) -> str:
    import re
    text = re.sub(r'(.)\1{3,}', r'\1\1', text)
    text = re.sub(r'(\S{2,})\1{2,}', r'\1', text)
    # 冗余语气词：连续 3+ 相同 → 保留 1 个，不同语气词连续（"嗯嗯啊啊"）→ 压缩
    text = re.sub(r'(嗯|啊|呀|呃|哎|哦|哈){3,}', r'\1', text)
    text = re.sub(r'((?:嗯|啊|呀|呃|哎|哦|哈){2,})\1+', r'\1', text)
    text = re.sub(r'\s+', ' ', text).strip()
    # 检查语气词占比：如果超过 40% 则视为噪音段丢弃
    filler_set = set('嗯啊呀呃哎哦哈')
    chars = [c for c in text if '一' <= c <= '鿿']
    if chars:
        filler_count = sum(1 for c in chars if c in filler_set)
        if filler_count / len(chars) > 0.4:
            return ''
    # 如果只剩语气词则返回空
    text_stripped = text.strip(' 。，、；：！？[]-0123456789')
    if not text_stripped or all(c in filler_set for c in text_stripped):
        return ''
    return text


def process_audio(audio_path: Path, model) -> list:
    """处理单个音频文件，返回识别文本行列表"""
    print(f"  [process] Starting: {audio_path.name}", flush=True)
    with tempfile.TemporaryDirectory(dir=r"E:\voicehandle_app\tmp") as tmpdir:

        # 1. 加载音频
        print(f"  [process] Loading audio...", flush=True)
        audio_original = load_audio(audio_path)
        print(f"  [process] Audio loaded: {len(audio_original)/SR/60:.1f} min", flush=True)

        # 2. 对整体音频分段降噪（分块处理，避免 OOM）
        print(f"  [process] Denoising...", flush=True)
        chunk_sec = 60  # 每次降噪 60 秒
        denoised_parts = []
        for i in range(0, len(audio_original), int(chunk_sec * SR)):
            part = audio_original[i:i + int(chunk_sec * SR)]
            if len(part) < SR:  # 小于 1 秒跳过
                denoised_parts.append(part)
            else:
                denoised_parts.append(noisereduce_denoise(part))
        audio_denoised = np.concatenate(denoised_parts)
        print(f"  [process] Denoising done", flush=True)

        # 3. VAD 分段（用降噪音频检测语音边界）
        print(f"  [process] VAD splitting...", flush=True)
        segments = vad_split(audio_denoised)
        print(f"  [process] VAD found {len(segments)} segments", flush=True)
        if not segments:
            return []

        # 3.5 说话人归属 — 用原始音频提取声纹，保留说话人特征
        print(f"  [process] Speaker diarization ({len(segments)} segments)...", flush=True)
        embedder = _get_speaker_embedder()
        original_segments = []
        for seg_start_sec, seg_end_sec, _ in segments:
            start_samp = int(seg_start_sec * SR)
            end_samp = int(seg_end_sec * SR)
            original_chunk = audio_original[start_samp:end_samp]
            original_segments.append((seg_start_sec, seg_end_sec, original_chunk))
        diarization = speaker_diarize(audio_original, SR,
                                       original_segments,
                                       embedder=embedder)
        speaker_labels = diarization["labels"]
        k_speakers = diarization["k"]
        print(f"  [process] Diarization done: k={k_speakers}", flush=True)

        # 3.6 合并相邻同说话人片段，减少ASR调用次数
        merged_segments = []
        merged_labels = []
        for i, (seg_start, seg_end, chunk) in enumerate(segments):
            label = speaker_labels[i]
            if merged_segments and label == merged_labels[-1]:
                prev_start, prev_end, prev_chunk = merged_segments[-1]
                gap = seg_start - prev_end
                if gap < 1.5 and (seg_end - prev_start) < MAX_SEG_SEC:
                    merged_segments[-1] = (prev_start, seg_end,
                                           np.concatenate([prev_chunk, chunk]))
                    continue
            merged_segments.append((seg_start, seg_end, chunk))
            merged_labels.append(label)
        print(f"  [process] Merged {len(segments)} → {len(merged_segments)} segments", flush=True)

        # 4. 逐段推理（ASR 用降噪音频，音量归一化后识别，捕获小声说话）
        print(f"  [process] ASR inference on {len(merged_segments)} segments...", flush=True)
        all_results = []
        for idx, (seg_start_sec, seg_end_sec, chunk) in enumerate(merged_segments):
            print(f"  [process]   ASR {idx+1}/{len(merged_segments)}", flush=True)
            text = ""
            try:
                # 音量归一化：将峰值归一化到 -3dB，放大小声段
                peak = np.max(np.abs(chunk))
                if peak > 1e-6:
                    chunk = chunk / peak * 0.7
                seg_wav = Path(tmpdir) / "seg.wav"
                sf.write(str(seg_wav), chunk, SR)
                out = model.transcribe(
                    str(seg_wav),
                    language=LANGUAGE,
                )
                result = out[0] if isinstance(out, list) else out
                text = result.text if result else ""
            except Exception as e:
                print(f"  [WARN] 段 {seg_start_sec:.1f}s-{seg_end_sec:.1f}s 推理失败: {e}")

            all_results.append((seg_start_sec, seg_end_sec, text))

        # 5. 每段识别结果作为一行（带时间戳+说话人标签）
        lines = segments_to_lines(all_results, merged_labels)

        # 6. FunASR 标点恢复
        lines = [punctuate_line(l) for l in lines]

        # 7. 航空术语纠错（规则 + Trie双重纠错）
        lines = correct_lines(lines)
        lines = trie_correct_lines(lines)

        # 7.5. LLM 语义纠错 (Pass3): 修复非航空术语的通用错误
        # CPU推理可能失败（NaN/inf），出错则跳过，不阻塞pipeline
        try:
            from llm_corrector import get_llm_corrector
            lines = get_llm_corrector().correct_lines(lines)
        except Exception as e:
            print(f"  [WARN] LLM corrector failed (skipping): {e}", flush=True)

        # 7.5. 嵌入喊话拆分 (Pass5): 从A的长句中拆出B的短喊话
        # 必须在文本评分之前，这样拆分出的片段能被单独评分
        lines = split_embedded_pm_callouts(lines)

        # 7.6. 角色规则纠错 (Pass4): 利用PM/PF角色特征修正说话人标签
        lines = correct_labels_by_role(lines)

        # 7.65. 文本角色得分纠错 (Pass4.5): 文本PM/PF倾向得分辅助纠正聚类错误
        lines = correct_labels_by_text_score(lines)

        # 8. 清理重复 + 过滤空行
        lines = [clean_line(l) for l in lines]
        lines = [l for l in lines if l]

        print(f"  [process] Done: {len(lines)} output lines", flush=True)
        return lines


def main():
    # 找模型：优先用微调模型，不存在则用原始模型
    if MODEL_PATH.exists():
        model_dir = MODEL_PATH
        print(f"使用微调模型: {model_dir}")
    else:
        # fallback 到原始模型
        project_root = Path(__file__).parent
        model_dir = None
        for cfg in project_root.rglob("config.json"):
            if "qwen3" in cfg.parent.name.lower() and "asr" in cfg.parent.name.lower():
                model_dir = cfg.parent
                break
        if not model_dir:
            print("错误：未找到任何模型，请先完成微调或检查路径")
            sys.exit(1)
        print(f"微调模型不存在，使用原始模型: {model_dir}")

    print("加载模型...")
    model = Qwen3ASRModel.from_pretrained(
        str(model_dir),
        dtype=torch.bfloat16,
        device_map="auto",
    )

    # Inject TrieLogitsProcessor for real-time aviation term biasing
    from aviation_trie import get_trie, TrieLogitsProcessor
    trie = get_trie()
    tokenizer = model.processor.tokenizer
    model.logits_processor = TrieLogitsProcessor(trie, tokenizer)
    print("TrieLogitsProcessor injected.")

    # 找所有音频（去重）
    seen = set()
    audio_files = []
    for ext in ["*.mp3", "*.MP3", "*.wav", "*.WAV", "*.m4a", "*.M4A"]:
        for f in AUDIO_ROOT.rglob(ext):
            resolved = f.resolve()
            if resolved not in seen:
                seen.add(resolved)
                audio_files.append(f)
    audio_files.sort()

    if not audio_files:
        print(f"未找到音频文件: {AUDIO_ROOT}")
        sys.exit(1)

    print(f"找到 {len(audio_files)} 个音频，开始识别...\n")

    # 准备输出目录
    if INFERENCE_OUTPUT_DIR is not None:
        INFERENCE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        print(f"输出目录: {INFERENCE_OUTPUT_DIR}")

    success, failed = 0, []
    for audio_path in tqdm(audio_files, desc="识别进度", unit="个"):
        if INFERENCE_OUTPUT_DIR is not None:
            # 用相对路径避免同名覆盖（如不同组的 1.MP3）
            rel = audio_path.resolve().relative_to(AUDIO_ROOT.resolve())
            stem = "_".join(rel.with_suffix("").parts)
            txt_path = INFERENCE_OUTPUT_DIR / (stem + ".txt")
        else:
            txt_path = audio_path.with_suffix(".txt")
        try:
            lines = process_audio(audio_path, model)
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines))
            success += 1
        except Exception as e:
            failed.append((audio_path.name, str(e)))

    print(f"\n完成：{success} 个成功，{len(failed)} 个失败")
    if failed:
        for name, err in failed:
            print(f"  失败: {name} — {err}")


if __name__ == "__main__":
    main()
