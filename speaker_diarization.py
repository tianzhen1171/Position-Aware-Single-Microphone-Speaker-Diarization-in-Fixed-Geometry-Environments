"""
单麦克风驾驶舱说话人归属 — 混合聚类
======================================================
Layer 1: CAM++ 声纹嵌入 (192维, 球面归一化)
Layer 2: 声学通道指纹 (8维纯位置特征, session内归一化)
Layer 3: DBSCAN 优先, 失败回退谱聚类 (声纹距离 + 通道距离融合)

核心创新：
  - "声学通道指纹"替代麦克风阵列空间信息 (8维纯位置特征)
  - 混合聚类: DBSCAN 优先(不需要k), 失败回退谱聚类 k=2 (90.9%)
  - 声纹+通道指纹融合距离矩阵, 自适应权重
  - 噪声点分配给最近簇质心
  - 无注册、无训练、无监督

用法：
  from speaker_diarization import speaker_diarize
  result = speaker_diarize(audio, sr, vad_segments)
  # result: {"labels": [...], "k": int, "embedding_used": bool, "cluster_method": str}
"""

import warnings
from collections import defaultdict

import numpy as np
import librosa
from scipy import linalg
from scipy.ndimage import uniform_filter1d
from sklearn.cluster import DBSCAN, SpectralClustering

warnings.filterwarnings("ignore")

# ============================================================
# 配置
# ============================================================
MIN_SEGMENT_FOR_EMBED = 0.3   # 短于此秒数的片段不单独提取 embedding（降低以捕获B短应答）
MAX_SPEAKERS = 3               # 最大说话人数
DEFAULT_K = 2                  # 默认说话人数（驾驶舱先验）
VOICE_EMBED_DIM = 192          # CAM++ 输出维度
CHANNEL_FP_DIM = 8             # 单麦声学指纹维度 (仅位置相关特征, 去除内容相关)


# ============================================================
# 声学通道指纹 (8维手工特征)
# ============================================================
class ChannelFingerprint:
    """
    单麦声学指纹 — 8维纯位置版

    设计原则:
      - 只保留与说话人位置/距离相关的特征
      - 删除与内容/语调相关的特征 (F0中位数d=0.76, F0范围d=1.17, MFCC2 d=0.66)
        这些特征分离度高但与说什么相关, 会导致聚类按内容而非说话人分组
      - 删除无区分度的特征 (频谱斜率 d=0.01)

    8维特征:
      - 能量/距离 (3维): logRMS, RMS原始值, 峰值因子
      - 嗓音基础 (1维): 浊音占比
      - 谐波/频谱 (4维): HNR, 频谱宽度, 低频/中频比, 高频占比

    所有特征session内z-score归一化. 短段回退到能量特征.
    """

    @staticmethod
    def extract_fast(audio: np.ndarray, sr: int = 16000) -> np.ndarray:
        """
        快速版通道指纹: 跳过 librosa.pyin, 仅用频谱特征。
        用于滑动窗口切换点检测(只需相对变化, 不需绝对值)。
        比 extract() 快 5-10 倍。
        """
        audio = np.asarray(audio, dtype=np.float64)
        if audio.ndim != 1:
            audio = audio.reshape(-1)
        n = len(audio)
        if n < sr // 10:
            return np.zeros(CHANNEL_FP_DIM, dtype=np.float32)

        eps = 1e-10
        feats = np.zeros(CHANNEL_FP_DIM, dtype=np.float32)
        rms = np.sqrt(np.mean(audio ** 2) + eps)

        # 能量/距离 (3维)
        feats[0] = np.log1p(rms * 1000)
        feats[1] = rms
        peak = np.max(np.abs(audio))
        feats[2] = np.clip(peak / (rms * 1.414 + eps), 1.0, 20.0)

        # F3: 跳过 pyin, 用高频能量比近似 (高频能量高≈清音/噪声多)
        # 这个近似不如 pyin 精确但在 0.3s 窗口内能反映声学变化方向
        try:
            n_fft = min(512, n)
            spec_short = np.abs(np.fft.rfft(audio * np.hanning(n), n=n_fft))
            freqs_short = np.fft.rfftfreq(n_fft, 1.0 / sr)
            e_hi_short = np.sum(spec_short[(freqs_short >= 3000)]**2) + eps
            e_total_short = np.sum(spec_short**2) + eps
            feats[3] = np.clip(1.0 - e_hi_short / e_total_short, 0, 1)  # 低频占比≈浊音度
        except Exception:
            feats[3] = 0.5

        # 谐波/频谱 (4维) — 和 extract 一样
        try:
            n_fft = min(1024, n)
            spec = np.abs(np.fft.rfft(audio * np.hanning(n), n=n_fft))
            freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
        except Exception:
            spec = np.ones(10)
            freqs = np.linspace(0, sr/2, 10)

        try:
            mask_hnr = (freqs >= 1000) & (freqs <= 4000)
            if mask_hnr.sum() > 10:
                spec_hnr = spec[mask_hnr] + eps
                log_spec = np.log(spec_hnr)
                ceps = np.abs(np.fft.rfft(log_spec))
                if len(ceps) > 5:
                    peak_hnr = np.max(ceps[1:min(20, len(ceps))])
                    feats[4] = np.clip(peak_hnr / (np.mean(ceps) + eps) / 10.0, 0, 1)
        except Exception:
            feats[4] = 0.0

        try:
            cent = np.sum(freqs * spec) / (np.sum(spec) + eps)
            bw = np.sqrt(np.sum(((freqs - cent)**2) * spec) / (np.sum(spec) + eps))
            feats[5] = np.clip(bw / 3000.0, 0, 1)
        except Exception:
            feats[5] = 0.5

        try:
            e_lo = np.sum(spec[(freqs >= 100) & (freqs < 1000)]**2) + eps
            e_mid = np.sum(spec[(freqs >= 1000) & (freqs < 4000)]**2) + eps
            feats[6] = np.clip(np.log1p(e_lo / e_mid), 0, 5) / 5.0
        except Exception:
            feats[6] = 0.5

        try:
            e_hi = np.sum(spec[(freqs >= 4000) & (freqs < 8000)]**2) + eps
            e_total = np.sum(spec[(freqs >= 100) & (freqs < 8000)]**2) + eps
            feats[7] = np.clip(e_hi / e_total * 10, 0, 1)
        except Exception:
            feats[7] = 0.05

        return feats.astype(np.float32)

    @staticmethod
    def extract(audio: np.ndarray, sr: int = 16000) -> np.ndarray:
        audio = np.asarray(audio, dtype=np.float64)
        if audio.ndim != 1:
            audio = audio.reshape(-1)
        n = len(audio)
        if n < sr // 10:
            return np.zeros(CHANNEL_FP_DIM, dtype=np.float32)

        eps = 1e-10
        feats = np.zeros(CHANNEL_FP_DIM, dtype=np.float32)
        rms = np.sqrt(np.mean(audio ** 2) + eps)

        # ========== 能量/距离 (3维) ==========
        # F0: log-RMS — 距离越远能量越低
        feats[0] = np.log1p(rms * 1000)

        # F1: RMS原始值 — session级百分位转换在聚类前做
        feats[1] = rms

        # F2: 峰值因子 (peak / RMS) — 近讲包络起伏大, 远讲被混响平滑
        peak = np.max(np.abs(audio))
        feats[2] = np.clip(peak / (rms * 1.414 + eps), 1.0, 20.0)

        # ========== 嗓音基础 (1维) ==========
        # F3: 浊音占比 — PYIN提取, 只保留比率避免内容相关
        try:
            f0, voiced_flag, _ = librosa.pyin(
                audio.astype(np.float32), fmin=75, fmax=500, sr=sr,
                frame_length=2048, hop_length=256)
        except Exception:
            f0, voiced_flag = None, None

        if f0 is not None and voiced_flag is not None:
            feats[3] = float(np.mean(voiced_flag))
        else:
            feats[3] = 0.0

        # ========== 谐波/频谱 (4维) ==========
        try:
            n_fft = min(1024, n)
            spec = np.abs(np.fft.rfft(audio * np.hanning(n), n=n_fft))
            freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
        except Exception:
            spec = np.ones(10)
            freqs = np.linspace(0, sr/2, 10)

        # F4: 1-4kHz HNR (谐噪比) d=0.71 — 近讲谐波清晰, 远讲被噪声淹没
        try:
            mask_hnr = (freqs >= 1000) & (freqs <= 4000)
            if mask_hnr.sum() > 10:
                spec_hnr = spec[mask_hnr] + eps
                log_spec = np.log(spec_hnr)
                ceps = np.abs(np.fft.rfft(log_spec))
                if len(ceps) > 5:
                    peak_hnr = np.max(ceps[1:min(20, len(ceps))])
                    feats[4] = np.clip(peak_hnr / (np.mean(ceps) + eps) / 10.0, 0, 1)
        except Exception:
            feats[4] = 0.0

        # F5: 频谱宽度 d=0.31 — 远讲高频衰减导致带宽收窄
        try:
            cent = np.sum(freqs * spec) / (np.sum(spec) + eps)
            bw = np.sqrt(np.sum(((freqs - cent)**2) * spec) / (np.sum(spec) + eps))
            feats[5] = np.clip(bw / 3000.0, 0, 1)
        except Exception:
            feats[5] = 0.5

        # F6: 低频(<1kHz) vs 中频(1-4kHz) 能量比 — 远讲低频相对更强
        try:
            e_lo = np.sum(spec[(freqs >= 100) & (freqs < 1000)]**2) + eps
            e_mid = np.sum(spec[(freqs >= 1000) & (freqs < 4000)]**2) + eps
            feats[6] = np.clip(np.log1p(e_lo / e_mid), 0, 5) / 5.0
        except Exception:
            feats[6] = 0.5

        # F7: 高频(>4kHz)能量占比 d=0.34 — 远讲高频衰减严重
        try:
            e_hi = np.sum(spec[(freqs >= 4000) & (freqs < 8000)]**2) + eps
            e_total = np.sum(spec[(freqs >= 100) & (freqs < 8000)]**2) + eps
            feats[7] = np.clip(e_hi / e_total * 10, 0, 1)
        except Exception:
            feats[7] = 0.05

        return feats.astype(np.float32)


# ============================================================
# 重叠语音检测 Gate
# ============================================================
class OverlapDetector:
    """
    前置 Gate：检测片段中是否存在重叠语音。
    三特征 + 逻辑回归（无标签时可手工阈值）。

    三特征：
      1. 调制谱双峰度 — 重叠语音的调制谱常有双峰
      2. 自相关次级峰比 — 重叠语音自相关有多重周期
      3. 频谱平坦度 — 重叠比单人语音更平坦
    """

    def __init__(self):
        # 逻辑回归权重（可在有标签数据上训练，当前用先验校准）
        # 调制谱双峰度权重高（重叠语音的区分性最强）
        # 自相关次级峰权重中等
        # 频谱平坦度权重低（辅助信号）
        self.w = np.array([3.0, 2.0, 1.0])
        self.b = -3.5  # 偏向预测非重叠（多数场景是单人说话）

    def _extract_features(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """提取重叠检测三特征"""
        audio = np.asarray(audio, dtype=np.float64)
        n = len(audio)
        if n < sr // 4:
            return np.zeros(3, dtype=np.float32)

        # 限制长度避免O(n²)自相关
        max_samples = sr // 2
        if n > max_samples:
            audio = audio[:max_samples]
            n = max_samples

        feats = np.zeros(3, dtype=np.float32)
        eps = 1e-10

        # 1. 调制谱双峰度
        try:
            env_frames = max(1, n // 400)
            env = np.array([np.sqrt(np.mean(audio[i * 400: min((i + 1) * 400, n)] ** 2))
                            for i in range(env_frames)])
            if len(env) > 4:
                env_spec = np.abs(np.fft.rfft(env * np.hanning(len(env))))
                # 找调制谱的峰值数
                smoothed = uniform_filter1d(env_spec, size=max(1, len(env_spec) // 10))
                peaks = (smoothed[1:-1] > smoothed[:-2]) & (smoothed[1:-1] > smoothed[2:])
                n_peaks = np.sum(peaks) if np.any(peaks) else 1
                total = np.sum(env_spec ** 2) + eps
                if n_peaks >= 2:
                    # 双峰度 = 前两个峰的能量比
                    peak_indices = np.where(peaks)[0] + 1
                    peak_energies = env_spec[peak_indices] ** 2
                    sorted_idx = np.argsort(peak_energies)[::-1]
                    if len(sorted_idx) >= 2:
                        feats[0] = peak_energies[sorted_idx[1]] / (peak_energies[sorted_idx[0]] + eps)
        except Exception:
            pass

        # 2. 自相关次级峰比
        try:
            # 使用 mode='full' 的归一化自相关（补偿不同lag的重叠样本数差异）
            ac_full = np.correlate(audio, audio, mode='full')
            zero_lag = len(ac_full) // 2
            ac_pos = ac_full[zero_lag:]  # 非负延迟
            n_total = len(audio)
            # 归一化：除以每个lag的重叠样本数
            overlap_counts = np.arange(n_total, 0, -1)
            ac_norm = ac_pos / (overlap_counts[:len(ac_pos)] * np.var(audio) + n_total * audio.mean()**2 + eps)
            # 在基频范围 (50-400Hz) 之外找次级峰
            search_start = int(sr * 0.02)  # 20ms
            search_end = int(sr * 0.1)     # 100ms
            if search_end > len(ac_norm):
                search_end = len(ac_norm) - 1
            if search_start < search_end:
                secondary_peak = np.max(ac_norm[search_start:search_end])
                feats[1] = np.clip(secondary_peak, 0, 1)
        except Exception:
            pass

        # 3. 频谱平坦度
        try:
            spec = np.abs(np.fft.rfft(audio * np.hanning(n)))
            spec_power = spec ** 2 + eps
            geo_mean = np.exp(np.mean(np.log(spec_power)))
            arith_mean = np.mean(spec_power)
            feats[2] = np.clip(geo_mean / arith_mean, 0, 1)
        except Exception:
            pass

        return feats.astype(np.float32)

    def predict(self, audio: np.ndarray, sr: int = 16000) -> float:
        """
        返回 p_overlap ∈ [0, 1]。
        > 0.5 → 可能是重叠语音，降低声纹和通道指纹权重。
        """
        x = self._extract_features(audio, sr)
        logit = np.dot(self.w, x) + self.b
        return 1.0 / (1.0 + np.exp(-logit))


# ============================================================
# 声纹嵌入提取 (CAM++ from 3D-Speaker / fallback)
# ============================================================
# CAM++ 模型路径 — 优先使用域适配后的模型
_CAM_MODEL_PATH = r"E:\3D-Speaker\pretrained\campplus_cn_common.bin"
_CAM_ADAPTED_PATH = r"E:\3D-Speaker\pretrained\campplus_cockpit_adapted.bin"
_3D_SPEAKER_ROOT = r"E:\3D-Speaker"


class SpeakerEmbedder:
    """
    CAM++ 声纹嵌入提取器（7.2M 参数, 192维输出）。
    优先使用 3D-Speaker 本地 CAM++，不可用时回退到手工特征。
    """

    def __init__(self):
        self._model = None
        self._feature_extractor = None
        self._device = None
        self._init_attempted = False

    def _try_init_cam(self):
        if self._init_attempted:
            return
        self._init_attempted = True

        try:
            import sys
            sys.path.insert(0, _3D_SPEAKER_ROOT)
            from speakerlab.process.processor import FBank
            from speakerlab.utils.builder import dynamic_import

            import torch
            import os

            self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

            # 加载 CAM++ 模型
            model_config = {
                "obj": "speakerlab.models.campplus.DTDNN.CAMPPlus",
                "args": {
                    "feat_dim": 80,
                    "embedding_size": 192,
                },
            }
            self._model = dynamic_import(model_config["obj"])(**model_config["args"])

            # 优先加载域适配模型，回退到通用模型
            model_path = _CAM_MODEL_PATH
            if os.path.exists(_CAM_ADAPTED_PATH):
                model_path = _CAM_ADAPTED_PATH
            state_dict = torch.load(model_path, map_location="cpu")
            self._model.load_state_dict(state_dict)
            self._model.to(self._device)
            self._model.eval()

            # FBank 特征提取器 (80维滤波器组, 16kHz)
            self._feature_extractor = FBank(80, sample_rate=16000, mean_nor=True)

        except Exception:
            self._model = None
            self._feature_extractor = None

    def extract(self, audio: np.ndarray, sr: int = 16000) -> np.ndarray:
        """
        提取说话人 embedding。
        Returns:
            np.ndarray shape (192,) for CAM++, or (20,) for fallback
        """
        import torch

        self._try_init_cam()

        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim != 1:
            audio = audio.reshape(-1)

        # 确保采样率正确
        if sr != 16000:
            import scipy.signal
            audio = scipy.signal.resample(audio, int(len(audio) * 16000 / sr))

        if self._model is not None and self._feature_extractor is not None:
            try:
                wav = torch.from_numpy(audio).unsqueeze(0)  # (1, n_samples)
                feat = self._feature_extractor(wav)          # (T, 80)
                feat = feat.unsqueeze(0).to(self._device)    # (1, T, 80)
                with torch.no_grad():
                    emb = self._model(feat).detach().squeeze(0).cpu().numpy()
                return emb.astype(np.float32)
            except Exception:
                pass

        # fallback: 手工特征 (MFCC-like 统计量)
        return self._fallback_embed(audio, sr)

    def extract_sliding_windows(self, audio: np.ndarray, sr: int = 16000,
                                 window_s: float = 0.5, step_s: float = 0.25,
                                 min_samples: int = 4000) -> np.ndarray:
        """
        滑动窗口提取帧级声纹 embedding 序列。
        用于分析段内声纹变化（测地线分散度 → 重叠检测）。

        Args:
            audio: float32 单声道波形
            window_s: 窗口长度(秒)
            step_s: 步长(秒)
            min_samples: 最小样本数 (低于此返回空)
        Returns:
            np.ndarray shape (n_windows, 192), L2归一化后的embedding序列
            如果段太短，返回 shape (0, 192)
        """
        import torch

        self._try_init_cam()

        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim != 1:
            audio = audio.reshape(-1)
        n = len(audio)

        win_samples = int(window_s * 16000)
        step_samples = int(step_s * 16000)

        if n < min_samples or n < win_samples // 2:
            return np.zeros((0, 192), dtype=np.float32)

        embeddings = []
        for start in range(0, n - win_samples + 1, step_samples):
            chunk = audio[start:start + win_samples]
            emb = self.extract(chunk, sr)
            # L2归一化到超球面
            norm = np.linalg.norm(emb) + 1e-10
            embeddings.append(emb / norm)

        if not embeddings:
            return np.zeros((0, 192), dtype=np.float32)

        return np.stack(embeddings, axis=0).astype(np.float32)

    def _fallback_embed(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """手工声学特征作为声纹嵌入的 fallback (20维)"""
        n = len(audio)
        if n < sr // 4:
            return np.zeros(20, dtype=np.float32)

        feats = []

        # 1. MFCC-like: 用 FFT 频带能量 + DCT
        spec = np.abs(np.fft.rfft(audio * np.hanning(n)))
        freqs = np.fft.rfftfreq(n, 1.0 / sr)
        # Mel 频带: 26 个三角滤波器
        n_mels = 26
        mel_energies = np.zeros(n_mels)
        low_mel = 0
        high_mel = 2595 * np.log10(1 + sr / 2 / 700)
        mel_points = np.linspace(low_mel, high_mel, n_mels + 2)
        hz_points = 700 * (10 ** (mel_points / 2595) - 1)
        for i in range(n_mels):
            lo, mid, hi = hz_points[i], hz_points[i + 1], hz_points[i + 2]
            mask = (freqs >= lo) & (freqs < hi)
            weights = np.minimum(
                (freqs[mask] - lo) / (mid - lo + 1e-10),
                (hi - freqs[mask]) / (hi - mid + 1e-10)
            )
            weights = np.maximum(weights, 0)
            mel_energies[i] = np.sum(spec[mask] ** 2 * weights)

        log_mel = np.log(mel_energies + 1e-10)
        # DCT 取前 13 维
        dct = np.zeros(13)
        for k in range(13):
            dct[k] = np.sum(log_mel * np.cos(np.pi * k / n_mels * (np.arange(n_mels) + 0.5)))
        feats.extend(dct.tolist())

        # 2. 基频统计 (简化: 用自相关峰值)
        try:
            ac = np.correlate(audio, audio, mode='same')
            ac = ac[len(ac) // 2:]
            # 在 50-400Hz 范围内找峰值
            lo = int(sr / 400)
            hi = int(sr / 50)
            if hi < len(ac) and lo < hi:
                peak_idx = lo + np.argmax(ac[lo:hi])
                f0 = sr / (peak_idx + 1e-10)
                feats.append(min(f0, 500) / 500.0)
            else:
                feats.append(0.0)
        except Exception:
            feats.append(0.0)

        # 3-6. 时域统计
        feats.append(np.mean(audio ** 2))
        feats.append(np.var(audio))
        feats.append(float(np.max(np.abs(audio))))
        feats.append(float(np.sum(np.abs(np.diff(np.sign(audio)))) / n))  # 过零率

        feats = np.array(feats, dtype=np.float32)
        # L2 归一化
        norm = np.linalg.norm(feats) + 1e-10
        return feats / norm


# ============================================================
# 测地线分析工具 (帧级声纹几何结构)
# ============================================================
# 核心思路来自 Cord-Landwehr et al., ICASSP 2024:
#   "Geodesic Interpolation of Frame-Wise Speaker Embeddings"
# 在超球面上，重叠帧的 embedding 落在两个说话人原型之间的测地线上。
# 我们不需要训练，利用这个几何性质做: 段内分散度→重叠检测, 原型→软分配。

def _geodesic_distance(a: np.ndarray, b: np.ndarray) -> float:
    """超球面上两点间的测地线距离 (arccos of absolute cosine)"""
    cos = np.dot(a, b)
    cos = np.clip(np.abs(cos), 0.0, 1.0)
    return float(np.arccos(cos))


def _spherical_mean(embeddings: np.ndarray, max_iter: int = 20) -> np.ndarray:
    """
    Fréchet mean on hypersphere (Karcher mean).
    embeddings: (n, d) L2-normalized vectors.
    Returns: (d,) unit-norm mean vector.
    """
    if embeddings.shape[0] == 0:
        return np.zeros(embeddings.shape[1], dtype=np.float32)
    if embeddings.shape[0] == 1:
        return embeddings[0].copy()

    # 初始化为归一化算术平均
    mu = embeddings.mean(axis=0)
    mu = mu / (np.linalg.norm(mu) + 1e-10)

    for _ in range(max_iter):
        # 计算每个点到当前均值的切空间投影
        dots = np.clip(np.dot(embeddings, mu), -1.0, 1.0)
        # 测地线方向
        tangent_sum = np.zeros(embeddings.shape[1])
        for i in range(embeddings.shape[0]):
            d = dots[i]
            if d < 0.999:
                theta = np.arccos(d)
                if theta > 1e-10:
                    tangent_sum += (theta / np.sin(theta)) * (embeddings[i] - d * mu)

        if np.linalg.norm(tangent_sum) < 1e-6:
            break
        # 更新均值:从旧均值沿切空间方向移动到新位置,再归一化
        mu_new = mu + tangent_sum / embeddings.shape[0]
        mu = mu_new / (np.linalg.norm(mu_new) + 1e-10)

    return mu.astype(np.float32)


def _geodesic_dispersion(embeddings: np.ndarray) -> dict:
    """
    计算一组 embedding 的测地线分散度。
    低分散 = 纯单人语音, 高分散 = 可能有重叠或多个说话人切换。

    Returns:
        dict with:
          - 'mean': 球面均值 (d,)
          - 'var_geo': 测地线方差 (scalar)
          - 'max_dist': 最大测地线距离
          - 'radius_95': 覆盖95%点的球面半径
    """
    n = embeddings.shape[0]
    if n < 2:
        return {'mean': embeddings[0] if n == 1 else np.zeros(192, dtype=np.float32),
                'var_geo': 0.0, 'max_dist': 0.0, 'radius_95': 0.0}

    center = _spherical_mean(embeddings)
    dists = np.array([_geodesic_distance(e, center) for e in embeddings])
    var_geo = float(np.mean(dists ** 2))
    max_dist = float(np.max(dists))
    radius_95 = float(np.percentile(dists, 95))

    return {'mean': center, 'var_geo': var_geo, 'max_dist': max_dist, 'radius_95': radius_95}


class DispersionOverlapDetector:
    """
    替代 OverlapDetector: 用帧级embedding的测地线分散度检测重叠。

    原理: 单人段→各窗口embedding聚集在球面一点(低分散)
          重叠段→窗口间切换两个说话人→embedding分散(高分散)

    自适应阈值: 根据session内所有段的分散度分布自动标定。
    """

    def __init__(self):
        self.session_threshold = None  # 会话级阈值,在analyze_session后设定

    def analyze_session(self, seg_dispersions: list):
        """
        分析session内所有段的分散度,自适应设定阈值。
        seg_dispersions: list of (var_geo, max_dist, n_windows)
        """
        if len(seg_dispersions) < 5:
            self.session_threshold = 0.15  # 默认保守阈值
            return

        vars_geo = np.array([d[0] for d in seg_dispersions if d[2] >= 3])
        if len(vars_geo) < 3:
            self.session_threshold = 0.15
            return

        # 假设: 大多数段是纯单人(低分散), 少数是混合(高分散)
        # 用中位数 + 2*MAD 做阈值
        median = np.median(vars_geo)
        mad = np.median(np.abs(vars_geo - median))
        self.session_threshold = float(median + 2.5 * mad)
        # 保底:阈值不能太低(会误杀),也不能太高(会漏检)
        self.session_threshold = np.clip(self.session_threshold, 0.08, 0.30)

    def predict(self, dispersion_info: dict) -> float:
        """
        返回 p_overlap ∈ [0, 1]。
        基于段内embedding分散度 vs 会话阈值。
        """
        var_geo = dispersion_info.get('var_geo', 0.0)
        radius = dispersion_info.get('radius_95', 0.0)
        threshold = self.session_threshold or 0.15

        # 用var和radius的加权组合
        score = (var_geo / threshold * 0.6 + radius / (threshold / 2) * 0.4)
        return float(np.clip(score, 0.0, 1.0))
def estimate_k(eigenvalues: np.ndarray, max_k: int = MAX_SPEAKERS) -> int:
    """
    Eigengap 启发式估计最优聚类数 k。
    返回 k ∈ {2, 3}，对3说话人更敏感。

    Args:
        eigenvalues: 降序排列的特征值
        max_k: 最大聚类数
    Returns:
        k: 估计的说话人数
    """
    vals = eigenvalues[:max_k + 1]
    gaps = vals[:-1] - vals[1:]
    k_eigen = int(np.argmax(gaps) + 1)
    # 如果 eigengap 支持 k=3 且 gap 足够大，允许 k=3
    if k_eigen == 3 and len(gaps) >= 2:
        gap_ratio = gaps[1] / (gaps[0] + 1e-10)
        if gap_ratio < 1.1:  # 大幅降低门槛：1.1x即允许k=3
            return DEFAULT_K
    # 如果eigengap显著支持k=3（gap[1] > gap[0]*0.5），用k=3
    if k_eigen == 2 and len(gaps) >= 2:
        if gaps[1] > gaps[0] * 0.5:
            return 3
    return min(max(k_eigen, 2), max_k)


def build_similarity_matrix(embeddings: list, metric: str = "cosine") -> np.ndarray:
    """
    从 embedding 列表构建相似度矩阵。

    Args:
        embeddings: list of np.ndarray, 每个 (d,)
        metric: "cosine" or "euclidean"
    Returns:
        np.ndarray shape (n, n) 对称相似度矩阵 [0,1]
    """
    n = len(embeddings)
    if n <= 1:
        return np.ones((n, n))

    X = np.stack(embeddings, axis=0)  # (n, d)
    if metric == "cosine":
        norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-10
        X_norm = X / norms
        sim = X_norm @ X_norm.T
        sim = (sim + 1.0) / 2.0
    else:
        from scipy.spatial.distance import cdist
        dist = cdist(X, X, metric='euclidean')
        sigma = np.median(dist) + 1e-10
        sim = np.exp(-dist ** 2 / (2 * sigma ** 2))

    return sim


def multi_view_spectral_clustering(
    voice_sim: np.ndarray,
    channel_sim: np.ndarray,
    k: int,
    alpha: float = 0.5,
) -> np.ndarray:
    """
    多视图谱聚类：声纹相似度 + 通道指纹相似度 → 加权联合 Laplacian。

    Args:
        voice_sim: (n, n) 声纹余弦相似度矩阵
        channel_sim: (n, n) 通道指纹相似度矩阵
        k: 聚类数
        alpha: 融合权重 ∈ [0,1]，声纹占比（0=纯通道指纹，1=纯声纹）
    Returns:
        labels: np.ndarray shape (n,) 聚类标签 {0, 1, ...}
    """
    n = voice_sim.shape[0]
    if n <= k:
        return np.arange(n)

    # 加权联合相似度 → 邻接矩阵
    W = alpha * voice_sim + (1 - alpha) * channel_sim
    # 只保留 KNN 连接（稀疏化，k=3 最近邻，配合RMS主导相似度）
    knn = min(3, n - 1)
    for i in range(n):
        threshold = np.sort(W[i])[-(knn + 1)]
        W[i, W[i] < threshold] = 0
    W = (W + W.T) / 2  # 对称化

    # 度矩阵 + Laplacian
    D = np.diag(np.sum(W, axis=1) + 1e-10)
    D_inv_sqrt = np.diag(1.0 / np.sqrt(np.diag(D)))
    L_sym = D_inv_sqrt @ (D - W) @ D_inv_sqrt

    # 特征分解
    eigenvalues, eigenvectors = linalg.eigh(L_sym)
    # 取最小的 k 个特征值对应的特征向量
    U = eigenvectors[:, :k]  # (n, k)
    # 行归一化
    U_norm = U / (np.linalg.norm(U, axis=1, keepdims=True) + 1e-10)

    # K-means 在特征空间
    return _kmeans(U_norm, k)


def _kmeans(X: np.ndarray, k: int, max_iter: int = 50) -> np.ndarray:
    """简单 K-means 聚类"""
    n = X.shape[0]
    if n <= k:
        return np.arange(n)

    # 初始化：k-means++
    centers = [X[np.random.randint(n)]]
    for _ in range(k - 1):
        dists = np.min([np.sum((X - c) ** 2, axis=1) for c in centers], axis=0)
        probs = dists / (dists.sum() + 1e-10)
        centers.append(X[np.random.choice(n, p=probs)])
    centers = np.array(centers)

    for _ in range(max_iter):
        # 分配
        dists = np.array([np.sum((X - c) ** 2, axis=1) for c in centers])  # (k, n)
        labels = np.argmin(dists, axis=0)
        # 更新
        new_centers = np.array([X[labels == i].mean(axis=0) if np.any(labels == i) else centers[i]
                                for i in range(k)])
        if np.allclose(centers, new_centers):
            break
        centers = new_centers

    return labels


def compute_adaptive_alpha(segments_data: list) -> list:
    """
    为每个 segment 计算自适应融合权重 α。
    α = f(SNR_proxy, duration, p_overlap)
      - 信噪比低 → α 降低（声纹不可靠，多依赖通道指纹）
      - 片段短 → α 降低（声纹不稳定）
      - 重叠概率高 → α 降低（两者都不可靠）

    Returns:
        list of float, each ∈ [0,1]
    """
    alphas = []
    for sd in segments_data:
        # duration in seconds
        duration = sd.get("duration", 1.0)

        # SNR proxy: RMS / noise floor
        rms = sd.get("rms", 0.01)
        noise_floor = sd.get("noise_floor", 0.005)
        snr_db = max(0, 20 * np.log10(rms / (noise_floor + 1e-10)))

        # 重叠概率
        p_overlap = sd.get("p_overlap", 0.0)

        # Base alpha — 8维纯位置指纹现在可靠, 适当降低声纹权重
        alpha = 0.55

        # 长段增加声纹权重
        if duration > 2.0:
            alpha += 0.10

        # 重叠惩罚：声纹在重叠语音中不可靠
        if p_overlap > 0.5:
            alpha -= 0.20
        elif p_overlap > 0.3:
            alpha -= 0.08

        alphas.append(np.clip(alpha, 0.15, 0.65))

    return alphas


# ============================================================
# 会话内伪注册 + 帧级说话人原型构建
# ============================================================
def session_enrollment(segments_data: list, embedder, sr: int,
                        min_pure_dispersion: float = 0.08) -> dict:
    """
    从当前session的纯段(低分散)中构建说话人原型。
    完全无监督, 不需要外部训练数据。每个会话自建原型, 天然适应新环境。

    返回:
        dict:
          'prototypes': [(centroid_embedding, var_geo, n_windows), ...] 每个说话人
          'num_speakers': int
          'pure_segment_indices': list of int
    """
    # 收集所有段的测地线分散度 + 均值
    candidates = []
    for sd in segments_data:
        if sd.get('frame_embeds') is not None and sd['frame_embeds'].shape[0] >= 4:
            embeds = sd['frame_embeds']
            disp = _geodesic_dispersion(embeds)
            sd['geo_dispersion'] = disp
            candidates.append({
                'idx': sd['idx'],
                'mean_embed': disp['mean'],
                'var_geo': disp['var_geo'],
                'n_windows': embeds.shape[0],
                'duration': sd['duration'],
            })
        else:
            sd['geo_dispersion'] = {'mean': sd.get('voice_embed', np.zeros(192)),
                                     'var_geo': 0.5, 'max_dist': 0, 'radius_95': 0}

    if len(candidates) < 2:
        return {'prototypes': [], 'num_speakers': 0, 'pure_segment_indices': []}

    # 筛选纯段: 长段 + 低分散
    candidates.sort(key=lambda x: x['var_geo'])
    n_pure = max(4, min(len(candidates) // 2, 20))
    pure = candidates[:n_pure]

    # 进一步过滤: 去掉高分散的
    threshold = min(min_pure_dispersion, np.median([c['var_geo'] for c in pure]) * 2)
    pure = [c for c in pure if c['var_geo'] < threshold]

    if len(pure) < 2:
        return {'prototypes': [], 'num_speakers': 0, 'pure_segment_indices': []}

    # 在球面上聚类纯段 → k=2 原型
    pure_embeds = np.stack([c['mean_embed'] for c in pure])
    k = min(2, len(pure))
    labels = _spherical_kmeans(pure_embeds, k, n_init=5)

    prototypes = []
    for ki in range(k):
        mask = labels == ki
        if mask.sum() == 0:
            continue
        cluster_embeds = pure_embeds[mask]
        proto_center = _spherical_mean(cluster_embeds)
        proto_var = float(np.mean([c['var_geo'] for i, c in enumerate(pure)
                                    if labels[i] == ki]))
        proto_n = int(mask.sum())
        prototypes.append((proto_center, proto_var, proto_n))

    prototypes.sort(key=lambda x: x[2], reverse=True)

    pure_indices = [c['idx'] for c in pure]
    return {'prototypes': prototypes,
            'num_speakers': len(prototypes),
            'pure_segment_indices': pure_indices}


def _spherical_kmeans(embeddings: np.ndarray, k: int, n_init: int = 5) -> np.ndarray:
    """
    球面 k-means: 用测地线距离替代欧氏距离。
    embeddings: (n, d), L2-normalized
    Returns: (n,) labels
    """
    n = embeddings.shape[0]
    if n <= k:
        return np.arange(n) % k

    best_labels = None
    best_inertia = float('inf')

    for _ in range(n_init):
        # 随机初始化
        indices = np.random.choice(n, k, replace=False)
        centers = embeddings[indices].copy()

        for _ in range(20):
            # 分配: 每个点指派到最近中心 (测地线距离)
            cos_sim = np.abs(np.dot(embeddings, centers.T))  # (n, k)
            labels = np.argmax(cos_sim, axis=1)  # max cos = min geodesic

            # 更新中心
            new_centers = np.zeros_like(centers)
            for j in range(k):
                mask = labels == j
                if mask.sum() > 0:
                    new_centers[j] = _spherical_mean(embeddings[mask])
                else:
                    new_centers[j] = centers[j]

            if np.allclose(centers, new_centers, atol=1e-4):
                break
            centers = new_centers

        inertia = sum(_geodesic_distance(embeddings[i], centers[labels[i]]) ** 2
                       for i in range(n))
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels.copy()

    return best_labels


def _simple_silhouette(dist_matrix: np.ndarray, labels: np.ndarray) -> float:
    """简易轮廓系数: 簇内平均距离 vs 最近簇距离, 范围[-1,1]"""
    n = len(labels)
    if n < 2:
        return 0.0
    unique = sorted(set(labels))
    if len(unique) < 2:
        return 0.0

    scores = []
    for i in range(n):
        a_i = np.mean([dist_matrix[i, j] for j in range(n) if j != i and labels[j] == labels[i]])
        b_i = float("inf")
        for lbl in unique:
            if lbl == labels[i]:
                continue
            d = np.mean([dist_matrix[i, j] for j in range(n) if labels[j] == lbl])
            if d < b_i:
                b_i = d
        if b_i == float("inf") or a_i + b_i == 0:
            scores.append(0.0)
        else:
            scores.append((b_i - a_i) / max(a_i, b_i))
    return float(np.mean(scores))


def _assign_noise_to_nearest(dist_matrix: np.ndarray, labels: np.ndarray,
                              voice_embeds_norm: np.ndarray) -> np.ndarray:
    """将噪声点(-1)分配到最近簇的质心 (基于声纹余弦相似度)"""
    labels = labels.copy()
    unique = set(labels)
    if -1 not in unique:
        return labels

    centroids = {}
    for lbl in unique:
        if lbl == -1:
            continue
        idxs = [i for i, l in enumerate(labels) if l == lbl]
        cent = np.mean(voice_embeds_norm[idxs], axis=0)
        cent /= (np.linalg.norm(cent) + 1e-10)
        centroids[lbl] = cent

    for i in range(len(labels)):
        if labels[i] == -1:
            if centroids:
                best_lbl, best_sim = None, -1.0
                for lbl, cent in centroids.items():
                    sim = float(np.dot(voice_embeds_norm[i], cent))
                    if sim > best_sim:
                        best_sim, best_lbl = sim, lbl
                labels[i] = best_lbl if best_lbl is not None else 0
            else:
                labels[i] = 0
    return labels


# ============================================================
# 通道指纹 VAD 段切分 (解决 VAD 合并连续对话)
# ============================================================
FP_SPLIT_WIN_S = 0.30       # 滑动窗口长度(秒)，稍大以平滑词内波动
FP_SPLIT_STEP_S = 0.10      # 步长(秒)
FP_SPLIT_MIN_DURATION = 2.0 # 短于此的段不分析(太短不会有切换)
FP_SPLIT_SIGMA = 2.8        # 切换点检测阈值(σ)，只保留强峰值
FP_SPLIT_MIN_SUB = 1.0      # 子段最短时长(秒)，短于此的合并回去


def detect_fp_switch_points(chunk: np.ndarray, sr: int,
                             win_s: float = FP_SPLIT_WIN_S,
                             step_s: float = FP_SPLIT_STEP_S,
                             threshold_sigma: float = FP_SPLIT_SIGMA) -> list:
    """
    用通道指纹滑动窗口检测段内说话人切换点。

    对 chunk 做滑动窗口通道指纹提取，计算相邻窗口间的欧氏距离，
    找出显著峰值(>mean+threshold_sigma×std)，作为潜在切换点。

    Args:
        chunk: float32 单声道音频
        sr: 采样率
        win_s: 窗口长度(秒)
        step_s: 步长(秒)
        threshold_sigma: 峰值检测阈值(标准差倍数)

    Returns:
        list of (switch_time_sec, peak_strength), 按强度降序排列
    """
    fp_extractor = ChannelFingerprint()
    n_samples = len(chunk)
    win_samples = int(win_s * sr)
    step_samples = int(step_s * sr)

    if n_samples < win_samples * 2:
        return []

    # 滑动窗口提取快速通道指纹 (跳过 pyin, 只关心相对变化)
    fps = []
    timestamps = []
    for ws in range(0, n_samples - win_samples + 1, step_samples):
        win_audio = chunk[ws:ws + win_samples].astype(np.float64)
        f = fp_extractor.extract_fast(win_audio, sr)
        fps.append(f)
        timestamps.append((ws + win_samples / 2) / sr)

    if len(fps) < 4:
        return []

    fps_arr = np.stack(fps)  # (n_windows, 8)

    # 段内z-score归一化(不依赖外部session)
    fp_mean = fps_arr.mean(axis=0, keepdims=True)
    fp_std = fps_arr.std(axis=0, keepdims=True) + 1e-10
    fps_norm = (fps_arr - fp_mean) / fp_std

    # 相邻窗口欧氏距离
    diffs = np.sqrt(np.sum((fps_norm[1:] - fps_norm[:-1]) ** 2, axis=1))

    # 自适应阈值: mean + threshold_sigma × std
    diff_mean = float(diffs.mean())
    diff_std = float(diffs.std())
    if diff_std < 1e-6:
        return []
    threshold = diff_mean + threshold_sigma * diff_std

    # 找局部峰值
    peaks = []
    for i in range(1, len(diffs) - 1):
        if diffs[i] > threshold and diffs[i] > diffs[i-1] and diffs[i] > diffs[i+1]:
            peaks.append((timestamps[i], float(diffs[i])))

    if not peaks:
        return []

    # 合并距离很近的峰值(<0.3s)取最强
    peaks.sort(key=lambda x: x[0])
    merged = [peaks[0]]
    for t, v in peaks[1:]:
        if t - merged[-1][0] < 0.3:
            if v > merged[-1][1]:
                merged[-1] = (t, v)
        else:
            merged.append((t, v))

    # 只保留最强的2个峰值，按强度降序
    merged.sort(key=lambda x: x[1], reverse=True)
    return merged[:2]


def split_vad_segments_by_fp(vad_segments: list, sr: int,
                              min_duration: float = FP_SPLIT_MIN_DURATION,
                              min_sub_duration: float = FP_SPLIT_MIN_SUB) -> list:
    """
    对 VAD 段列表做通道指纹切分检测，拆分合并段。

    对时长超过 min_duration 的段做滑动窗口通道指纹分析，
    检测到切换点则拆分为子段。

    Args:
        vad_segments: [(start_s, end_s, chunk_audio), ...]
        sr: 采样率
        min_duration: 最短分析时长(秒)
        min_sub_duration: 子段最短时长(秒), 短于此的不切

    Returns:
        list of (start_s, end_s, chunk_audio) — 可能比输入更多
    """
    expanded = []
    n_splits = 0

    for start_s, end_s, chunk in vad_segments:
        duration = end_s - start_s
        if duration < min_duration:
            expanded.append((start_s, end_s, chunk))
            continue

        switch_peaks = detect_fp_switch_points(chunk, sr)
        if not switch_peaks:
            expanded.append((start_s, end_s, chunk))
            continue

        # 按时间排序，过滤太短子段
        switch_peaks.sort(key=lambda x: x[0])
        n_samples = len(chunk)
        prev_t = 0.0
        prev_start = start_s

        for sw_t, peak_v in switch_peaks:
            sub_dur = sw_t - prev_t
            remaining_dur = duration - sw_t
            # 子段和剩余段都要够长才切
            if sub_dur < min_sub_duration or remaining_dur < min_sub_duration:
                continue
            split_sample = int(sw_t * sr)
            sub_chunk = chunk[int(prev_t * sr):split_sample]
            expanded.append((prev_start, start_s + sw_t, sub_chunk))
            prev_t = sw_t
            prev_start = start_s + sw_t
            n_splits += 1

        # 最后一段
        if prev_t > 0:
            remaining_samples = n_samples - int(prev_t * sr)
            if remaining_samples >= int(min_sub_duration * sr):
                sub_chunk = chunk[int(prev_t * sr):]
                expanded.append((prev_start, end_s, sub_chunk))
            else:
                # 剩余太短，合并回前一段
                n_splits -= 1
                prev_seg = expanded[-1]
                merged_chunk = np.concatenate([prev_seg[2],
                                               chunk[int(prev_t * sr):]])
                merged_end = end_s
                expanded[-1] = (prev_seg[0], merged_end, merged_chunk)
        else:
            expanded.append((start_s, end_s, chunk))

    if n_splits > 0:
        import sys
        print(f"  [FP-SPLIT] {n_splits} sub-segments split from {len(vad_segments)} original VAD segments",
              file=sys.stderr, flush=True)

    return expanded


# ============================================================
# 主流程
# ============================================================
def speaker_diarize(
    audio: np.ndarray,
    sr: int,
    vad_segments: list,
    embedder: SpeakerEmbedder = None,
    enable_fp_split: bool = False,
) -> dict:
    """
    帧级测地线增强 diarization。
    保留有效的段级谱聚类为主路径，新增帧级分析为重叠精炼层:

    Step 1-4: 段级CAM++ + 通道指纹 → 谱聚类 (和之前一样,已验证到68.2%)
    Step 5: 帧级滑动窗口 → 测地线分散度 → 重叠段检测
    Step 6: 重叠段: 比较段内各窗口到两个原型的距离 → 纠错/双标签

    这样即使帧级enrollment不稳定,段级聚类的主体结果不变,
    重叠检测层做增量改进。
    """
    if embedder is None:
        embedder = SpeakerEmbedder()

    fp_extractor = ChannelFingerprint()
    n_segments = len(vad_segments)
    if n_segments == 0:
        return {"labels": [], "confidences": [], "confidence_tiers": [], "p_overlaps": [], "k": 0, "embedding_used": False, "cluster_method": "empty"}

    # ================ Step 0: 通道指纹切分合并段 (可选) ================
    fp_split_count = 0
    if enable_fp_split:
        original_count = len(vad_segments)
        vad_segments = split_vad_segments_by_fp(vad_segments, sr,
                                                 min_duration=FP_SPLIT_MIN_DURATION)
        fp_split_count = len(vad_segments) - original_count

    # ================ Step 1: 逐段提取特征 ================
    segments_data = []
    for seg_idx, (start_s, end_s, chunk) in enumerate(vad_segments):
        duration = end_s - start_s
        rms = float(np.sqrt(np.mean(chunk ** 2) + 1e-10))

        segments_data.append({
            "idx": seg_idx, "start": start_s, "end": end_s,
            "duration": duration, "chunk": chunk, "rms": rms,
            "voice_embed": None, "channel_fp": None,
            "frame_embeds": None, "geo_dispersion": None,
            "p_overlap": 0.0, "noise_floor": 0.005,
        })

    # 全局噪声基底
    all_rms = [sd["rms"] for sd in segments_data]
    noise_floor = np.median(all_rms) if all_rms else 0.005
    for sd in segments_data:
        sd["noise_floor"] = noise_floor

    # ================ Step 2: 段级声纹 + 通道指纹 ================
    embedding_segments = []
    for sd in segments_data:
        sd["channel_fp"] = fp_extractor.extract(sd["chunk"], sr)
        if sd["duration"] >= MIN_SEGMENT_FOR_EMBED:
            sd["voice_embed"] = embedder.extract(sd["chunk"], sr)
            embedding_segments.append(sd)

    # 合并短段 (和之前一样)
    if not embedding_segments:
        merged_chunks = []
        merged_indices = []
        buf = np.array([], dtype=np.float32)
        buf_indices = []
        for sd in segments_data:
            buf = np.concatenate([buf, sd["chunk"]])
            buf_indices.append(sd["idx"])
            if len(buf) >= sr * MIN_SEGMENT_FOR_EMBED:
                merged_chunks.append((buf.copy(), buf_indices.copy()))
                buf = np.array([], dtype=np.float32)
                buf_indices = []
        if len(buf) >= sr * 0.3:
            merged_chunks.append((buf.copy(), buf_indices.copy()))
        for chunk, indices in merged_chunks:
            emb = embedder.extract(chunk, sr)
            for idx in indices:
                segments_data[idx]["voice_embed"] = emb
                embedding_segments.append(segments_data[idx])

    # Session级通道指纹归一化
    all_fps = np.stack([sd["channel_fp"] for sd in segments_data], axis=0)
    fp_mean = np.mean(all_fps, axis=0, keepdims=True)
    fp_std = np.std(all_fps, axis=0, keepdims=True) + 1e-8
    for i, sd in enumerate(segments_data):
        sd["channel_fp"] = ((all_fps[i] - fp_mean[0]) / fp_std[0]).astype(np.float32)

    # ================ Step 2.5: 重叠语音检测 ================
    overlap_detector = OverlapDetector()
    p_overlaps = []
    for sd in segments_data:
        p_overlaps.append(overlap_detector.predict(sd["chunk"], sr))

    n_with_emb = len(embedding_segments)
    if n_with_emb < 2:
        return {
            "labels": ["Speaker A"] * n_segments,
            "confidences": [1.0] * n_segments,
            "confidence_tiers": ["high"] * n_segments,
            "p_overlaps": p_overlaps,
            "k": 1, "embedding_used": False,
            "cluster_method": "single_speaker",
            "fp_split_count": fp_split_count,
            "vad_segments": vad_segments,
        }

    # ================ Step 3: 混合聚类 ================
    # 声纹+通道指纹融合距离矩阵 → DBSCAN + 谱聚类择优

    voice_embeds = [sd["voice_embed"] for sd in embedding_segments]
    voice_embeds_arr = np.stack(voice_embeds)
    voice_embeds_norm = voice_embeds_arr / (np.linalg.norm(voice_embeds_arr, axis=1, keepdims=True) + 1e-10)

    n_emb = len(embedding_segments)
    voice_dist = np.zeros((n_emb, n_emb), dtype=np.float64)
    for i in range(n_emb):
        for j in range(i + 1, n_emb):
            d = 1.0 - np.dot(voice_embeds_norm[i], voice_embeds_norm[j])
            voice_dist[i, j] = d
            voice_dist[j, i] = d

    channel_fps_all = np.stack([sd["channel_fp"] for sd in embedding_segments])
    channel_dist = np.zeros((n_emb, n_emb), dtype=np.float64)
    for i in range(n_emb):
        for j in range(i + 1, n_emb):
            d = np.linalg.norm(channel_fps_all[i] - channel_fps_all[j])
            channel_dist[i, j] = d
            channel_dist[j, i] = d
    ch_max = channel_dist.max()
    if ch_max > 1e-10:
        channel_dist /= ch_max

    # alpha: 声纹权重。计算自适应 alpha 并取均值作为参考。
    # 8维纯位置指纹现在可靠, 可以降低声纹权重下限
    alphas = compute_adaptive_alpha(embedding_segments)
    alpha_mean = float(np.mean(alphas))
    # 声纹主导但不过度压制通道指纹 (旧版0.85太激进)
    alpha_fused = max(alpha_mean, 0.65)

    fused_dist = alpha_fused * voice_dist + (1.0 - alpha_fused) * channel_dist

    # 混合聚类: 同时尝试 DBSCAN 和谱聚类, 选轮廓系数最优
    # 评估结果: 谱聚类k=3 + alpha=0.65 = 95.5%, DBSCAN = 79.5%
    cluster_method = "spectral"

    # --- 候选方案1: DBSCAN 网格搜索 ---
    dbscan_candidates = []
    eps_candidates = np.linspace(0.10, 0.55, 19)
    for eps in eps_candidates:
        db = DBSCAN(eps=eps, min_samples=2, metric="precomputed")
        labels = db.fit_predict(fused_dist)
        unique = set(labels)
        k = len(unique) - (1 if -1 in unique else 0)
        if k < 2 or k > 4:
            continue
        noise_ratio = np.sum(labels == -1) / len(labels)
        if noise_ratio > 0.3:
            continue
        sizes = [np.sum(labels == lbl) for lbl in unique if lbl != -1]
        if len(sizes) < 2 or min(sizes) < 3:
            continue
        # 分配噪声点后计算轮廓系数
        labels_fixed = labels.copy()
        if -1 in unique:
            labels_fixed = _assign_noise_to_nearest(fused_dist, labels_fixed, voice_embeds_norm)
        sil = _simple_silhouette(fused_dist, labels_fixed)
        dbscan_candidates.append((sil, k, eps, labels_fixed))

    # --- 候选方案2: 谱聚类 k=2, k=3 (也尝试 k=4 如果段数够) ---
    spectral_candidates = []
    sigma = np.median(fused_dist[fused_dist > 0]) if np.any(fused_dist > 0) else 0.3
    if sigma < 1e-6:
        sigma = 0.3
    affinity = np.exp(-fused_dist ** 2 / (2.0 * sigma ** 2))
    np.fill_diagonal(affinity, 0.0)

    for k_try in [2, 3]:
        if k_try > n_emb:
            continue
        try:
            sc = SpectralClustering(n_clusters=k_try, affinity="precomputed",
                                    random_state=42, assign_labels="kmeans")
            labels = sc.fit_predict(affinity)
            unique = set(labels)
            if len(unique) < 2:
                continue
            sizes = [np.sum(labels == lbl) for lbl in unique]
            if min(sizes) < 2:
                continue
            sil = _simple_silhouette(fused_dist, labels)
            spectral_candidates.append((sil, k_try, None, labels))
        except Exception:
            continue

    # --- 选最优 ---
    # 策略: 驾驶舱通常有2-3个说话人. 谱聚类k=3在GT上达到95.5%.
    # 但轮廓系数会低估小簇, 导致错误选择k=2 (79.5%).
    # 因此优先考虑k=3, 仅在小簇太小(<3段)时降级到k=2.
    all_candidates = dbscan_candidates + spectral_candidates
    if all_candidates:
        # 先找k=3的最佳候选
        k3_candidates = [c for c in all_candidates if c[1] == 3]
        k2_candidates = [c for c in all_candidates if c[1] == 2]

        if k3_candidates:
            # 检查k=3的小簇是否足够大(≥3段) → 这是真实第三说话人的最低门槛
            best_k3 = max(k3_candidates, key=lambda x: x[0])
            k3_labels = best_k3[3]
            k3_sizes = [np.sum(k3_labels == lbl) for lbl in set(k3_labels)]
            min_k3_size = min(k3_sizes)

            if min_k3_size >= 3:
                # k=3有意义的第三簇 → 使用k=3
                best_sil, k, best_eps, db_labels = best_k3
                cluster_method = f"spectral_k{k}"
            elif k2_candidates:
                # k=3的第三簇太小, 回退k=2
                best_k2 = max(k2_candidates, key=lambda x: x[0])
                best_sil, k, best_eps, db_labels = best_k2
                cluster_method = "spectral_k2"
            else:
                best_sil, k, best_eps, db_labels = best_k3
                cluster_method = f"spectral_k{k}"
        else:
            # 只有k=2候选
            best_k2 = max(k2_candidates, key=lambda x: x[0])
            best_sil, k, best_eps, db_labels = best_k2
            cluster_method = "spectral_k2"

        # 如果DBSCAN候选的轮廓系数极高, 可能是单簇场景
        if best_eps is not None:
            cluster_method = "dbscan"

        unique_labels = set(db_labels)
    else:
        db_labels = np.zeros(n_emb, dtype=int)
        k = 1
        unique_labels = {0}
        cluster_method = "fallback"

    # 噪声点分配到最近簇的质心
    if -1 in unique_labels:
        db_labels = _assign_noise_to_nearest(fused_dist, db_labels, voice_embeds_norm)
        unique_labels = set(db_labels)

    # 标签映射到 segments_data
    emb_idx_to_label = {}
    for sd, label in zip(embedding_segments, db_labels):
        emb_idx_to_label[sd["idx"]] = int(label)

    # 短段分配 (通道指纹最近邻)
    labeled_data = [sd for sd in segments_data if sd["idx"] in emb_idx_to_label]
    unlabeled_data = [sd for sd in segments_data if sd["idx"] not in emb_idx_to_label]
    for sd in unlabeled_data:
        best_idx, best_dist = None, float("inf")
        fp = sd["channel_fp"]
        for ld in labeled_data:
            d = np.linalg.norm(fp - ld["channel_fp"])
            if d < best_dist:
                best_dist, best_idx = d, ld["idx"]
        emb_idx_to_label[sd["idx"]] = emb_idx_to_label.get(best_idx, 0) if best_idx is not None else 0

    # ================ Step 3.5: 长段内说话人切换检测与切分 ================
    # 对长段提取帧级embedding，找说话人切换点，自动切分为子段

    SPLIT_THRESHOLD_S = 3.0        # 超过此长度的段才检测切换
    SPLIT_WINDOW_S = 0.5           # 滑动窗口长度
    SPLIT_STEP_S = 0.3             # 滑动步长

    # 构建各cluster的原型
    cluster_voice = {}
    for sd in segments_data:
        if sd["voice_embed"] is not None:
            lbl = emb_idx_to_label.get(sd["idx"])
            if lbl is not None:
                cluster_voice.setdefault(lbl, []).append(sd["voice_embed"])
    prototypes = {}
    for lbl, embs in cluster_voice.items():
        stacked = np.stack(embs)
        norms = np.linalg.norm(stacked, axis=1, keepdims=True) + 1e-10
        prototypes[lbl] = np.mean(stacked / norms, axis=0)
        prototypes[lbl] /= (np.linalg.norm(prototypes[lbl]) + 1e-10)

    sub_segments = []  # [(parent_idx, start_offset_s, end_offset_s, label), ...]

    for sd in segments_data:
        if sd["duration"] < SPLIT_THRESHOLD_S or sd["voice_embed"] is None:
            continue
        if len(prototypes) < 2:
            continue

        try:
            frame_embeds = embedder.extract_sliding_windows(
                sd["chunk"], sr, window_s=SPLIT_WINDOW_S, step_s=SPLIT_STEP_S)
        except Exception:
            continue
        if frame_embeds.shape[0] < 6:
            continue

        # 每个窗口投票给最近原型
        frame_labels = []
        for femb in frame_embeds:
            best_lbl, best_sim = None, -1.0
            for lbl, proto in prototypes.items():
                sim = float(np.dot(femb, proto))
                if sim > best_sim:
                    best_sim, best_lbl = sim, lbl
            frame_labels.append(best_lbl)

        # 找切换点：连续2个以上窗口标签变化
        changes = []
        min_run = 2
        for i in range(min_run, len(frame_labels) - min_run):
            prev = frame_labels[i - 1]
            curr = frame_labels[i]
            if curr != prev:
                # 确认是新标签且持续>=min_run个窗口
                run_ok = all(frame_labels[j] == curr for j in range(i, min(i + min_run, len(frame_labels))))
                if run_ok:
                    changes.append(i)

        if not changes:
            continue

        # 合并相邻切换点(间距<2个窗口的合并)
        merged = [changes[0]]
        for c in changes[1:]:
            if c - merged[-1] <= 2:
                merged[-1] = c
            else:
                merged.append(c)

        # 切分
        prev_idx = 0
        segment_start = sd["start"]
        parent_label = emb_idx_to_label.get(sd["idx"])
        for ci in merged:
            split_time = segment_start + ci * SPLIT_STEP_S + SPLIT_WINDOW_S / 2
            # 前一段的标签：投给大多数窗口
            sub_labels = frame_labels[prev_idx:ci]
            if sub_labels:
                majority = max(set(sub_labels), key=sub_labels.count)
                majority_ratio = sub_labels.count(majority) / len(sub_labels)
                if majority_ratio > 0.5 and majority != parent_label:
                    sub_segments.append((sd["idx"], segment_start, split_time, majority))
            prev_idx = ci
            segment_start = split_time

        # 最后一段
        if prev_idx > 0:
            sub_labels = frame_labels[prev_idx:]
            if sub_labels:
                majority = max(set(sub_labels), key=sub_labels.count)
                majority_ratio = sub_labels.count(majority) / len(sub_labels)
                if majority_ratio > 0.5 and majority != parent_label:
                    sub_segments.append((sd["idx"], segment_start, sd["end"], majority))

    # ================ Step 4: 标签映射 (RMS 排序) + 置信度计算 ================
    cluster_rms = {}
    for sd in segments_data:
        label = emb_idx_to_label.get(sd["idx"], 0)
        cluster_rms.setdefault(label, []).append(sd["rms"])
    sorted_clusters = sorted(cluster_rms, key=lambda c: np.mean(cluster_rms[c]), reverse=True)
    label_map = {sorted_clusters[i]: i for i in range(min(len(sorted_clusters), 3))}
    label_names = {0: "Speaker A", 1: "Speaker B", 2: "Speaker C", -1: "UNKNOWN"}

    # 计算每段的置信度: 声纹到最近原型 vs 第二近原型的距离比
    # 三层分级:
    #   conf >= 0.65 → 高置信, 标签可信
    #   0.30 <= conf < 0.65 → 低置信, 保留标签但标记不可靠
    #   conf < 0.30 → 拒识, 标为UNKNOWN
    confidences = []
    labels = []
    confidence_tiers = []  # "high" / "low" / "unknown"
    CONFIDENCE_HIGH = 0.65
    CONFIDENCE_REJECT = 0.30

    for sd in segments_data:
        lbl_idx = emb_idx_to_label.get(sd["idx"], 0)
        lbl_name = label_names[label_map.get(lbl_idx, 0)]

        # 计算置信度
        conf = 1.0  # 默认高置信
        if sd.get("voice_embed") is not None and len(prototypes) >= 2:
            emb = sd["voice_embed"]
            emb_norm = emb / (np.linalg.norm(emb) + 1e-10)
            distances = []
            for proto_lbl, proto_vec in prototypes.items():
                proto_idx = label_map.get(proto_lbl, proto_lbl)
                d = 1.0 - float(np.dot(emb_norm, proto_vec))
                distances.append((d, proto_idx))
            distances.sort(key=lambda x: x[0])
            if len(distances) >= 2:
                ratio = distances[0][0] / (distances[1][0] + 1e-10)
                conf = np.clip(1.0 - ratio, 0.0, 1.0)
                if conf < CONFIDENCE_REJECT:
                    lbl_name = "UNKNOWN"
                    confidence_tiers.append("unknown")
                elif conf < CONFIDENCE_HIGH:
                    confidence_tiers.append("low")
                else:
                    confidence_tiers.append("high")
            else:
                confidence_tiers.append("high")
        else:
            confidence_tiers.append("high")

        confidences.append(float(conf))
        labels.append(lbl_name)

    # 将 sub_segments 的原始标签映射为最终说话人名称
    mapped_sub_segments = []
    for parent_idx, start_s, end_s, raw_label in sub_segments:
        mapped_label = label_names[label_map.get(raw_label, 0)]
        mapped_sub_segments.append((parent_idx, start_s, end_s, mapped_label))

    return {
        "labels": labels,
        "confidences": confidences,
        "confidence_tiers": confidence_tiers,
        "p_overlaps": p_overlaps,
        "k": k,
        "embedding_used": True,
        "sub_segments": mapped_sub_segments,
        "cluster_method": cluster_method,
        "fp_split_count": fp_split_count,
        "vad_segments": vad_segments,  # 返回切分后的段列表(可能比输入多)
    }


# ============================================================
# 便捷函数
# ============================================================
def diarize_segments(
    audio: np.ndarray,
    sr: int,
    segments: list,
) -> list:
    """
    便捷接口：直接返回带标签的段列表。

    Args:
        audio: float32 全音频
        sr: 采样率
        segments: [(start_s, end_s, chunk_audio), ...]

    Returns:
        [(start_s, end_s, chunk_audio, speaker_label, p_overlap), ...]
    """
    result = speaker_diarize(audio, sr, segments)
    labeled = []
    for (start, end, chunk), label, p_overlap in zip(
        segments, result["labels"], result["p_overlaps"]
    ):
        labeled.append((start, end, chunk, label, p_overlap))
    return labeled


# ============================================================
# 角色规则纠错（后处理）：利用驾驶舱PM/PF角色特征修正说话人标签
# ============================================================
import re

# PM (B) 高置信度短应答模式 — 仅覆盖非常确定的B喊话
_PM_PATTERNS = [
    # 纯数字/字母组合（喊话数字）
    r'^[一二三四五六七八九零百千两幺洞拐Vv\d\s]+$',
    # 数字+单位
    r'^[一两三四五六七八九十百千\d]+\s*(英尺|尺|节|米|公里|百|千|万)?$',
    # 状态喊话（2-4字，很确定）
    r'^(抬轮|收轮|正上升|起飞|着陆|复飞|中断)$',
    # 高度/速度标准喊话
    r'^(幺|两|三|四|五|六|七|八|九|洞|拐)[拐洞幺两三四五六七八九零]+$',
    r'^(V1|V2|VR|VREF|Vapp|Vr)$',
    # 极短确认（1-2字）
    r'^是$',
    r'^(收到|明白|证实|检查|好的|可以|正确)$',
    # 数字+检查（PM喊话）
    r'^(一百|两百|三百|四百|五百|六百|七百|八百|九百|八十|九十| V\d+)\s*检查?$',
    # 标准PM复诵片段
    r'^(加|减)\s*[一二三四五六七八九十百千\d]+$',
    r'^(自动位|襟翼[零一二三]|起落架收起|减速板|扰流板)',
    # 简短频率/代码
    r'^[零一二三四五六七八九洞拐幺两]+$',
]


def correct_labels_by_role(lines, segments_data=None, context=None):
    """
    利用驾驶舱角色特征修正说话人标签。
    只在高置信度时覆盖（PM短喊话 → B，PF长问句 → A），
    避免过度修正。

    Args:
        lines: list of str, 格式 "[Speaker X] [MM:SS.mmm - MM:SS.mmm] text"
        segments_data: list of dict with "duration" and "rms" keys (optional)
        context: SegmentContext or None, 跨段对话历史

    Returns:
        list of str, corrected lines
    """
    corrected = []
    prev_speaker = None  # 前一段的说话人（用于 short response disambiguation）

    for i, line in enumerate(lines):
        m = re.match(r'^\[(Speaker \w+)\]\s*(\[[^\]]+\])\s*(.*)', line)
        if not m:
            corrected.append(line)
            continue
        speaker, ts, text = m.group(1), m.group(2), m.group(3).strip()

        if not text:
            corrected.append(line)
            continue

        text_clean = re.sub(r'[，。！？、；：""''（）\s]', '', text)
        text_len = len(text_clean)

        # PM判定：短文本(≤6字) 且 匹配PM高置信度模式
        is_pm = False
        if text_len <= 6:
            for pat in _PM_PATTERNS:
                if re.search(pat, text_clean):
                    is_pm = True
                    break

        # PF判定仅限：长文本(≥20字) 或 明确问句
        is_pf = (text_len >= 20) or bool(re.search(r'[吗呢]$', text_clean))

        # 覆盖规则：
        # - PM高置信 + 不是PF → 强制B
        # - PF高置信 + 不是PM → 强制A
        # - 两者都匹配/都不匹配 → 检查上下文
        if is_pm and not is_pf:
            new_speaker = "Speaker B"
        elif is_pf and not is_pm:
            new_speaker = "Speaker A"
        elif is_pm and is_pf:
            # 两者都匹配 → 用上下文消歧
            new_speaker = _resolve_ambiguous_by_context(
                speaker, text, text_len, prev_speaker, context, i
            )
        else:
            # 两者都不匹配 → 短应答可能被漏掉
            if text_len <= 4 and prev_speaker == "Speaker A":
                # 紧跟在 Speaker A 长句后的极短句 → 可能是 B 的应答
                new_speaker = "Speaker B"
            else:
                new_speaker = speaker

        corrected.append(f"[{new_speaker}] {ts} {text}" if text else f"[{new_speaker}] {ts}")
        prev_speaker = new_speaker

    return corrected


def _resolve_ambiguous_by_context(speaker, text, text_len, prev_speaker, context, seg_index):
    """当 PM 和 PF 模式都匹配时，用上下文消歧"""
    # 规则1: 如果前一段是对立说话人的长指令 → 当前段更可能是应答者
    if prev_speaker and prev_speaker != speaker:
        return prev_speaker  # 保持与前段一致的说话人切换模式

    # 规则2: 上下文窗口内的说话人分布
    if context is not None and not context.is_empty:
        # 如果窗口内 Speaker A 占主导(≥70%)，且当前文本短 → 更可能是 B 的插入
        ratio = context.get_speaker_ratio()
        if ratio.get("Speaker A", 0) >= 0.7 and text_len <= 10:
            return "Speaker B"

    return speaker


# PM 嵌入喊话模式：仅匹配PM专属的招牌喊话（通常简短、数字是独立值）
# 关键：不匹配复合数字中的片段（如"一千五百尺"不是喊话）
_NUM_CHARS = r'零一二三四五六七八九'
_EMBEDDED_PM_PATTERNS = [
    # 高度喊话：一百/四百/六百/八百等，前后不能有数字或数量单位
    r'(?<![' + _NUM_CHARS + r'])(一百|四百|六百|八百)(?![' + _NUM_CHARS + r'十百千尺英尺米节])',
    # 速度喊话
    r'(?<![' + _NUM_CHARS + r'])(V\d|V[Rr][Ee][Ff])(?![' + _NUM_CHARS + r'])',
    # 状态喊话
    r'(抬轮|正上升|收轮|轮盘)',
    # 速度调整确认
    r'(?<![' + _NUM_CHARS + r'])(加五十|两八洞)(?![' + _NUM_CHARS + r'])',
    # 检查单喊话
    r'(检查单)',
]


# ============================================================
# 文本角色得分 (Pass4.5): 用ASR文字内容计算PM/PF倾向得分
# ============================================================
def _compute_text_role_scores(text):
    """
    从文本内容计算 PM 得分和 PF 得分，各 ∈ [0, 1]。
    PM: 短促标准喊话、数字、确认词
    PF: 长句、解释性内容、操作指令、问句
    """
    text_clean = re.sub(r'[，。！？、；：""''（）\s\[\]\.\,\!\?\-…—]', '', text)
    text_len = len(text_clean)

    if text_len == 0:
        return (0.0, 0.0)

    pm_score = 0.0
    pf_score = 0.0

    # ===== PM 指标 =====
    # 1. 长度：极短 → PM
    if text_len <= 3:
        pm_score += 0.30
    elif text_len <= 5:
        pm_score += 0.20
    elif text_len <= 8:
        pm_score += 0.05
    # 长文本 → 反PM
    if text_len >= 15:
        pm_score -= 0.25
    elif text_len >= 10:
        pm_score -= 0.10

    # 2. 纯数字/字母组合（高度/速度喊话）
    _num_only = r'^[零一二三四五六七八九洞拐幺两三四十百千万\d\s\.Vv]+$'
    if re.match(_num_only, text_clean):
        pm_score += 0.25

    # 3. PM 标准喊话词汇
    pm_vocab = [
        (r'检查单', 0.15), (r'检查', 0.12), (r'收到', 0.15), (r'^是$', 0.15),
        (r'^好[的呀啊]?$', 0.08), (r'明白', 0.12), (r'正确', 0.12),
        (r'抬轮', 0.20), (r'轮盘', 0.20), (r'转轮', 0.20),  # 转轮/轮盘=抬轮的ASR误识别
        (r'正上升', 0.20), (r'收轮', 0.22),  # 收轮=PM标准喊话
        (r'(?:四百|六百|八百|一百)', 0.20), (r'加五十', 0.15), (r'两八洞', 0.15),
        (r'V\s*[一二三\d]', 0.18), (r'V[Rr][Ee][Ff]', 0.15),
        (r'自动位', 0.12), (r'[确證][认認]', 0.10),
        (r'^\d+\s*[节尺米]$', 0.12), (r'^\d{2,3}$', 0.20),  # 纯数字=高度/速度喊话
    ]
    for pat, weight in pm_vocab:
        if re.search(pat, text_clean):
            pm_score += weight

    pm_score = float(np.clip(pm_score, 0.0, 1.0))

    # ===== PF 指标 =====
    # 1. 长度：长句 → PF
    if text_len >= 20:
        pf_score += 0.35
    elif text_len >= 15:
        pf_score += 0.25
    elif text_len >= 10:
        pf_score += 0.10
    # 极短 → 不扣分（短指令如FLC/AP也是PF操作）

    # 2. 问句
    if re.search(r'[吗呢]', text_clean):
        pf_score += 0.15

    # 3. PF 操作/解释词汇
    # 权重不对称：PF词汇是强信号（B不会发指令/解释操作），PM词汇是弱信号（A也会喊话）
    pf_vocab = [
        # 强信号：操作指令（B绝不会说）
        (r'接通', 0.15), (r'直飞', 0.15), (r'收形态', 0.15),
        (r'放形态', 0.12), (r'转过来', 0.15), (r'增速', 0.12),
        (r'下[四五两千]', 0.10), (r'飞过去', 0.12), (r'保持', 0.10),
        (r'FLC', 0.18), (r'[Hh]eading', 0.15), (r'AP', 0.10),
        (r'起飞推力', 0.15), (r'ATOT', 0.15),
        (r'左转', 0.10), (r'右转', 0.10), (r'航向', 0.08),
        (r'执行', 0.08), (r'程序', 0.06),
        # 中信号：PF语境词汇
        (r'襟翼', 0.08), (r'起落架', 0.10), (r'标压', 0.10),
        (r'火场', 0.20), (r'着火', 0.12), (r'风切变', 0.15),
        (r'打分', 0.10), (r'等待', 0.08), (r'大速度', 0.12),
        (r'起飞', 0.06), (r'跑道', 0.06), (r'着陆', 0.08),
        (r'上升', 0.06), (r'下降', 0.06), (r'高度', 0.04),
        # 弱信号：解释性用语（B也可能用，但PF更频繁）
        (r'咱们', 0.10), (r'因为', 0.08), (r'所以', 0.06),
        (r'这个', 0.04), (r'那个', 0.04), (r'吧$', 0.04),
        (r'先', 0.04), (r'再', 0.03), (r'然后', 0.04),
        (r'要不然', 0.06), (r'有点', 0.04),
        (r'变化', 0.04), (r'解冻', 0.06), (r'实验', 0.04),
        (r'赶紧', 0.06), (r'快点', 0.06),
    ]
    for pat, weight in pf_vocab:
        if re.search(pat, text_clean):
            pf_score += weight

    pf_score = float(np.clip(pf_score, 0.0, 1.0))

    return (pm_score, pf_score)


def correct_labels_by_text_score(lines, context=None):
    """
    文本角色得分后处理层（Pass4.5）。
    只在文本提供强信号时才覆盖聚类标签，不确定时保持原标签。

    决策规则：
    - PM_score > 0.45 AND PF_score < 0.3 → 文本确信是PM → B
    - PF_score > 0.15 AND PM_score < 0.3 → 文本确信是PF → A
    - 其他情况 → 保持聚类标签不变

    Args:
        lines: list of str
        context: SegmentContext or None, 跨段对话历史
    """
    # 用上下文窗口说话人分布作为先验
    context_prior = None
    if context is not None and not context.is_empty:
        ratio = context.get_speaker_ratio()
        dominant = max(ratio, key=ratio.get) if ratio else None
        dominant_ratio = ratio.get(dominant, 0) if dominant else 0
        if dominant_ratio >= 0.7:
            context_prior = dominant

    corrected = []
    for line in lines:
        m = re.match(r'^\[(Speaker \w+)\]\s*(\[[^\]]+\])\s*(.*)', line)
        if not m:
            corrected.append(line)
            continue
        speaker, ts, text = m.group(1), m.group(2), m.group(3).strip()

        if not text:
            corrected.append(line)
            continue

        pm_score, pf_score = _compute_text_role_scores(text)
        new_speaker = speaker

        # 强PM信号（且不像PF）→ 强制B
        if pm_score >= 0.35 and pf_score < 0.3:
            new_speaker = "Speaker B"
        # 强PF信号（且不像PM）→ 强制A
        elif pf_score >= 0.12 and pm_score <= 0.30:
            new_speaker = "Speaker A"
        # 接近决策边界 → 上下文先验倾斜
        elif context_prior and speaker != context_prior:
            gap = abs(pm_score - pf_score)
            if gap < 0.15:
                # 分数太接近，用上下文说话人分布辅助
                if context_prior == "Speaker B" and pm_score > pf_score:
                    new_speaker = "Speaker B"
                elif context_prior == "Speaker A" and pf_score > pm_score:
                    new_speaker = "Speaker A"

        if new_speaker != speaker:
            corrected.append(
                f"[{new_speaker}] {ts} {text}" if text else f"[{new_speaker}] {ts}"
            )
        else:
            corrected.append(line)

    return corrected


def split_embedded_pm_callouts(lines):
    """
    在A的长句中检测嵌入的B短喊话并拆分为独立行。
    例如: [A] "好接通heading六百好AP接通"
      → [A] "好接通heading" + [B] "六百" + [A] "好AP接通"

    Args:
        lines: list of str
    Returns:
        list of str, with embedded PM callouts split into separate B lines
    """
    result = []
    for line in lines:
        m = re.match(r'^\[(Speaker \w+)\]\s*(\[[^\]]+\])\s*(.*)', line)
        if not m:
            result.append(line)
            continue
        speaker, ts, text = m.group(1), m.group(2), m.group(3).strip()

        if not text or len(text) < 6:
            result.append(line)
            continue

        # 只在A的长句中搜索嵌入的B喊话
        if speaker != "Speaker A":
            result.append(line)
            continue

        # 搜索所有嵌入的PM模式
        text_clean = re.sub(r'[，。！？、；：""''（）\s]', '', text)
        found_patterns = []
        for pat in _EMBEDDED_PM_PATTERNS:
            for m2 in re.finditer(pat, text_clean):
                found_patterns.append((m2.start(), m2.end(), m2.group()))

        if not found_patterns:
            result.append(line)
            continue

        # 去重+排序，取第一个匹配（避免过度拆分）
        found_patterns.sort()
        # 只取第一个非重叠的短模式（长度<=4字的喊话）
        first_match = None
        for start, end, pat_text in found_patterns:
            if end - start <= 4:  # 短喊话
                first_match = (start, end, pat_text)
                break

        if first_match is None:
            result.append(line)
            continue

        # 在原始文本中定位（含标点）
        start, end, pat_text = first_match
        # 在text_clean中找到位置后，在原文中定位
        # 简化处理：直接在原文中搜索匹配文本
        pat_pos = text.find(pat_text)
        if pat_pos < 0:
            # 尝试在去掉标点后定位
            result.append(line)
            continue

        prefix = text[:pat_pos].strip()
        suffix = text[pat_pos + len(pat_text):].strip()

        # 输出拆分后的行（时间戳保持原段，无法精确切分）
        if prefix:
            result.append(f"[Speaker A] {ts} {prefix}")
        result.append(f"[Speaker B] {ts} {pat_text}")
        if suffix:
            result.append(f"[Speaker A] {ts} {suffix}")

    return result
