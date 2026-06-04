"""
Embedding Baseline Runner
==========================
Runs alternative speaker embedding extractors + spectral clustering
as diarization baselines. Uses the same clustering pipeline as our method,
only swapping the embedding source.

Baselines:
    B1: speechbrain ECAPA-TDNN (192-dim, 2nd-gen x-vector)
    B2: speechbrain X-vector (512-dim, classic TDNN)
    B3: WavLM Base+ SV (microsoft/wavlm-base-plus-sv via HuggingFace)

Each extracts segment-level embeddings, then uses our spectral clustering.

Usage:
    python run_embedding_baselines.py --audio test.wav --baseline ecapa
    python run_embedding_baselines.py --audio test.wav --all
"""
import sys, os, argparse, csv, json, warnings
from pathlib import Path
import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, r'E:\Qwen3-ASR-main')
from noise_robust_asr import vad_split
from speaker_diarization import ChannelFingerprint
from sklearn.cluster import SpectralClustering

warnings.filterwarnings('ignore')
SR = 16000


# ============================================================
# Embedding extractors
# ============================================================

class ECAPAEmbedder:
    """ECAPA-TDNN via speechbrain (192-dim)."""
    def __init__(self, device='cpu'):
        from speechbrain.inference.speaker import EncoderClassifier
        self.model = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir="pretrained_models/ecapa",
            run_opts={"device": device},
        )

    def extract(self, audio, sr=16000):
        audio = torch.from_numpy(audio).float().unsqueeze(0)
        with torch.no_grad():
            emb = self.model.encode_batch(audio).squeeze(0).cpu().numpy()
        emb = emb / (np.linalg.norm(emb) + 1e-10)
        return emb.astype(np.float32)


class XVectorEmbedder:
    """X-vector via speechbrain (512-dim)."""
    def __init__(self, device='cpu'):
        from speechbrain.inference.speaker import EncoderClassifier
        self.model = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-xvect-voxceleb",
            savedir="pretrained_models/xvector",
            run_opts={"device": device},
        )

    def extract(self, audio, sr=16000):
        audio = torch.from_numpy(audio).float().unsqueeze(0)
        with torch.no_grad():
            emb = self.model.encode_batch(audio).squeeze(0).cpu().numpy()
        emb = emb / (np.linalg.norm(emb) + 1e-10)
        return emb.astype(np.float32)


class WavLMEmbedder:
    """WavLM Base+ SV via HuggingFace transformers (512-dim)."""
    def __init__(self, device='cpu'):
        from transformers import WavLMForXVector, Wav2Vec2FeatureExtractor
        self.model = WavLMForXVector.from_pretrained(
            "microsoft/wavlm-base-plus-sv"
        ).to(device)
        self.feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(
            "microsoft/wavlm-base-plus-sv"
        )
        self.device = device

    def extract(self, audio, sr=16000):
        if sr != 16000:
            import scipy.signal
            audio = scipy.signal.resample(audio, int(len(audio) * 16000 / sr))
        inputs = self.feature_extractor(
            audio, sampling_rate=16000, return_tensors="pt"
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            emb = self.model(**inputs).embeddings
            emb = emb.squeeze(0).cpu().numpy()
        emb = emb / (np.linalg.norm(emb) + 1e-10)
        return emb.astype(np.float32)


# ============================================================
# Simple spectral clustering (same as our method)
# ============================================================
def spectral_cluster(embeddings, k=2):
    """Spectral clustering on cosine affinity matrix."""
    n = len(embeddings)
    if n <= k:
        return np.arange(n) % k

    X = np.stack(embeddings)
    # Cosine similarity -> affinity
    sim = X @ X.T
    sim = (sim + 1.0) / 2.0

    sc = SpectralClustering(n_clusters=k, affinity="precomputed",
                            random_state=42, assign_labels="kmeans")
    return sc.fit_predict(sim)


# ============================================================
# Diarization with custom embedder
# ============================================================
def diarize_with_embedder(audio, sr, vad_segments, embedder, use_channel=True):
    """
    Run diarization using a custom embedder + optional channel fingerprint.
    Uses same clustering pipeline as our method.
    """
    from speaker_diarization import ChannelFingerprint as CF
    fp_extractor = CF()

    n_seg = len(vad_segments)
    if n_seg < 2:
        return {"labels": ["Speaker A"] * n_seg, "k": 1}

    # Extract embeddings
    embeddings = []
    channel_fps = []
    for start, end, chunk in vad_segments:
        dur = end - start
        if dur >= 0.3:
            emb = embedder.extract(chunk, sr)
        else:
            emb = np.zeros(192, dtype=np.float32)  # fallback
        embeddings.append(emb)
        if use_channel:
            cfp = fp_extractor.extract(chunk, sr)
            channel_fps.append(cfp)

    X = np.stack(embeddings)
    X_norm = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-10)

    # Build distance matrix
    n = len(embeddings)
    voice_dist = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            d = 1.0 - np.dot(X_norm[i], X_norm[j])
            voice_dist[i, j] = voice_dist[j, i] = d

    if use_channel and channel_fps:
        cfp_arr = np.stack(channel_fps)
        # Session normalization
        cfp_mean = cfp_arr.mean(axis=0, keepdims=True)
        cfp_std = cfp_arr.std(axis=0, keepdims=True) + 1e-8
        cfp_arr = (cfp_arr - cfp_mean) / cfp_std

        ch_dist = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                d = np.linalg.norm(cfp_arr[i] - cfp_arr[j])
                ch_dist[i, j] = ch_dist[j, i] = d
        ch_max = ch_dist.max()
        if ch_max > 1e-10:
            ch_dist /= ch_max

        fused_dist = 0.65 * voice_dist + 0.35 * ch_dist
    else:
        fused_dist = voice_dist

    # Spectral clustering k=2,3
    labels_k2 = spectral_cluster(embeddings, k=2)
    labels_k3 = spectral_cluster(embeddings, k=3) if n >= 3 else labels_k2

    # Use k=2 as default for baseline comparison
    labels = labels_k2

    # Map labels to Speaker A/B by RMS
    rms_vals = [np.sqrt(np.mean(chunk ** 2) + 1e-10) for _, _, chunk in vad_segments]
    cluster_rms = {}
    for i, lbl in enumerate(labels):
        cluster_rms.setdefault(lbl, []).append(rms_vals[i])
    sorted_clusters = sorted(cluster_rms, key=lambda c: np.mean(cluster_rms[c]), reverse=True)
    label_map = {sorted_clusters[i]: i for i in range(len(sorted_clusters))}
    label_names = {0: "Speaker A", 1: "Speaker B", 2: "Speaker C"}

    speaker_labels = []
    for lbl in labels:
        mapped = label_map.get(lbl, 0)
        speaker_labels.append(label_names.get(mapped, f"Speaker {chr(65+mapped)}"))

    return {
        "labels": speaker_labels,
        "k": len(set(labels)),
        "embedding_used": True,
    }


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--audio', required=True, help='Audio file path')
    parser.add_argument('--baseline', choices=['ecapa', 'xvector', 'wavlm'],
                        help='Single baseline to run')
    parser.add_argument('--all', action='store_true', help='Run all baselines')
    parser.add_argument('--output', default='experiments_paper/baselines',
                        help='Output directory')
    parser.add_argument('--no-channel', action='store_true',
                        help='Disable channel fingerprint (pure embedding)')
    parser.add_argument('--device', default='cpu', help='cpu or cuda')
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    # Load audio
    print(f"Loading: {args.audio}")
    audio, sr = sf.read(args.audio)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SR:
        import scipy.signal
        audio = scipy.signal.resample(audio, int(len(audio) * SR / sr))
    audio = audio.astype(np.float32)

    # VAD
    print("Running VAD...")
    vad_segments = vad_split(audio, sensitive=True)
    print(f"Segments: {len(vad_segments)}")

    baselines = ['ecapa', 'xvector', 'wavlm'] if args.all else [args.baseline]

    results = []
    for name in baselines:
        print(f"\n{'='*50}")
        print(f"Baseline: {name}")
        print('='*50)

        try:
            if name == 'ecapa':
                embedder = ECAPAEmbedder(args.device)
            elif name == 'xvector':
                embedder = XVectorEmbedder(args.device)
            elif name == 'wavlm':
                embedder = WavLMEmbedder(args.device)
        except Exception as e:
            print(f"  SKIP: {e}")
            results.append({'baseline': name, 'status': 'error', 'error': str(e)})
            continue

        result = diarize_with_embedder(
            audio, SR, vad_segments, embedder,
            use_channel=not args.no_channel
        )

        label_counts = {}
        for lbl in result['labels']:
            label_counts[lbl] = label_counts.get(lbl, 0) + 1

        results.append({
            'baseline': name,
            'status': 'ok',
            'k': result['k'],
            'num_segments': len(result['labels']),
            'speaker_distribution': str(label_counts),
            'with_channel': not args.no_channel,
        })

        print(f"  k={result['k']}, distribution={label_counts}")

    # Save
    basename = Path(args.audio).stem
    output_csv = os.path.join(args.output, f'{basename}_embedding_baselines.csv')
    with open(output_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    print(f"\nSaved: {output_csv}")


if __name__ == '__main__':
    main()
