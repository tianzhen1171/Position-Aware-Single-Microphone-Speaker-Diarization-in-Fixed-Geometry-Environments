"""
Ablation Experiment Runner
===========================
Runs diarization with different feature set configurations without modifying
the main speaker_diarization.py source code.

Configurations:
    position_8d              — F0-F7 only (our method)
    position_8d_plus_f0      — 8D + F0 median + F0 range (adds prosody)
    position_8d_plus_mfcc2   — 8D + MFCC2 (adds phonetics)
    all_handcrafted          — all 11 features (8D + F0 median/range + MFCC2)
    campp_only               — voice embedding only (alpha=1.0)
    channel_only              — channel fingerprint only (alpha=0.0)

Usage:
    python run_ablation.py --audio aviation_test/第二组/PF/2_test.wav --output ablations/
    python run_ablation.py --all  # run all configs
"""
import sys, os, argparse, json, csv, warnings
from pathlib import Path
import numpy as np
import librosa
import soundfile as sf

sys.path.insert(0, r'E:\Qwen3-ASR-main')
from noise_robust_asr import vad_split
from speaker_diarization import (
    speaker_diarize, SpeakerEmbedder, ChannelFingerprint, CHANNEL_FP_DIM
)

warnings.filterwarnings('ignore')
SR = 16000

# ============================================================
# Extended channel fingerprint with extra features
# ============================================================
def extract_extended_fingerprint(audio, sr, base_extract_fn, extra_features=None):
    """
    Extract 8D position fingerprint + optional extra features.
    extra_features: subset of {'f0_median', 'f0_range', 'mfcc2'}
    Returns extended feature vector.
    """
    base_fp = base_extract_fn(audio, sr)
    extras = []

    if extra_features is None:
        return base_fp

    n = len(audio)
    eps = 1e-10

    for feat in extra_features:
        if feat == 'f0_median':
            try:
                f0, voiced_flag, _ = librosa.pyin(
                    audio.astype(np.float64), fmin=75, fmax=500, sr=sr,
                    frame_length=2048, hop_length=256
                )
                if f0 is not None:
                    f0_voiced = f0[voiced_flag] if voiced_flag is not None else np.array([])
                    extras.append(float(np.median(f0_voiced)) / 500.0 if len(f0_voiced) > 0 else 0.0)
                else:
                    extras.append(0.0)
            except Exception:
                extras.append(0.0)

        elif feat == 'f0_range':
            try:
                f0, voiced_flag, _ = librosa.pyin(
                    audio.astype(np.float64), fmin=75, fmax=500, sr=sr,
                    frame_length=2048, hop_length=256
                )
                if f0 is not None:
                    f0_voiced = f0[voiced_flag] if voiced_flag is not None else np.array([])
                    if len(f0_voiced) > 1:
                        extras.append(float(np.ptp(f0_voiced)) / 500.0)
                    else:
                        extras.append(0.0)
                else:
                    extras.append(0.0)
            except Exception:
                extras.append(0.0)

        elif feat == 'mfcc2':
            try:
                mfcc = librosa.feature.mfcc(y=audio.astype(np.float64), sr=sr,
                                            n_mfcc=13, n_fft=1024, hop_length=256)
                extras.append(float(np.mean(mfcc[2])) / 100.0)  # MFCC2, scaled
            except Exception:
                extras.append(0.0)

    if extras:
        return np.concatenate([base_fp, np.array(extras, dtype=np.float32)])
    return base_fp


# ============================================================
# Monkey-patch ChannelFingerprint for ablation
# ============================================================
def run_with_feature_set(audio, sr, vad_segments, feature_set, embedder):
    """
    Run diarization with a specific feature set by temporarily
    overriding ChannelFingerprint.extract.
    """
    # Map feature_set to extra_features list
    feature_configs = {
        'position_8d': [],
        'position_8d_plus_f0': ['f0_median', 'f0_range'],
        'position_8d_plus_mfcc2': ['mfcc2'],
        'all_handcrafted': ['f0_median', 'f0_range', 'mfcc2'],
    }

    extra = feature_configs.get(feature_set, [])

    # Save original function from the staticmethod descriptor
    # (ChannelFingerprint.extract is @staticmethod; unwrap via a temp instance)
    _tmp = ChannelFingerprint()
    _orig_fn = _tmp.extract  # unwrapped underlying function

    def patched_extract(audio_in, sr_in=SR):
        return extract_extended_fingerprint(audio_in, sr_in, _orig_fn, extra_features=extra)

    ChannelFingerprint.extract = staticmethod(patched_extract)

    # Update CHANNEL_FP_DIM temporarily
    import speaker_diarization as sd
    original_dim = sd.CHANNEL_FP_DIM
    sd.CHANNEL_FP_DIM = CHANNEL_FP_DIM + len(extra)

    try:
        result = speaker_diarize(audio, sr, vad_segments, embedder)
    finally:
        # Restore original staticmethod
        ChannelFingerprint.extract = staticmethod(_orig_fn)
        sd.CHANNEL_FP_DIM = original_dim

    return result


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser(description='Ablation experiment runner')
    parser.add_argument('--audio', help='Path to audio file')
    parser.add_argument('--output', default='experiments_paper/ablations',
                        help='Output directory')
    parser.add_argument('--feature_set', choices=[
        'position_8d', 'position_8d_plus_f0', 'position_8d_plus_mfcc2',
        'all_handcrafted', 'campp_only', 'channel_only'
    ], help='Single feature set to run')
    parser.add_argument('--all', action='store_true',
                        help='Run all feature sets')
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    # Default test audio
    audio_path = args.audio or r'E:\Qwen3-ASR-main\aviation_test\第二组\PF\2_test.wav'
    print(f"Audio: {audio_path}")

    audio, sr = sf.read(audio_path)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SR:
        import scipy.signal
        audio = scipy.signal.resample(audio, int(len(audio) * SR / sr))
    audio = audio.astype(np.float32)

    print("Running VAD...")
    vad_segments = vad_split(audio, sensitive=True)

    embedder = SpeakerEmbedder()

    feature_sets = ['position_8d', 'position_8d_plus_f0', 'position_8d_plus_mfcc2',
                    'all_handcrafted', 'campp_only', 'channel_only'] if args.all else [args.feature_set]

    results = []
    for fs in feature_sets:
        print(f"\n{'='*50}")
        print(f"Feature set: {fs}")
        print('='*50)

        if fs == 'campp_only':
            # Pure voice embedding: temporarily set alpha to 1.0
            import speaker_diarization as sd
            original_compute = sd.compute_adaptive_alpha
            def fixed_alpha(seg_data):
                return [1.0] * len(seg_data)
            sd.compute_adaptive_alpha = fixed_alpha
            result = speaker_diarize(audio, SR, vad_segments, embedder)
            sd.compute_adaptive_alpha = original_compute
        elif fs == 'channel_only':
            import speaker_diarization as sd
            original_compute = sd.compute_adaptive_alpha
            def fixed_alpha(seg_data):
                return [0.0] * len(seg_data)
            sd.compute_adaptive_alpha = fixed_alpha
            result = speaker_diarize(audio, SR, vad_segments, embedder)
            sd.compute_adaptive_alpha = original_compute
        else:
            result = run_with_feature_set(audio, SR, vad_segments, fs, embedder)

        results.append({
            'feature_set': fs,
            'k': result.get('k', 0),
            'cluster_method': result.get('cluster_method', ''),
            'num_segments': len(result.get('labels', [])),
            'speaker_distribution': str(dict(
                (lbl, result.get('labels', []).count(lbl))
                for lbl in set(result.get('labels', []))
            )),
            'n_high_conf': result.get('confidence_tiers', []).count('high'),
            'n_low_conf': result.get('confidence_tiers', []).count('low'),
            'n_unknown': result.get('confidence_tiers', []).count('unknown'),
        })
        print(f"  k={result.get('k')}, method={result.get('cluster_method')}")
        print(f"  High:{results[-1]['n_high_conf']} "
              f"Low:{results[-1]['n_low_conf']} "
              f"Unknown:{results[-1]['n_unknown']}")

    # Save results
    output_csv = os.path.join(args.output, 'feature_ablation.csv')
    with open(output_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    print(f"\nResults saved to: {output_csv}")

    # Save config snapshot
    config = {
        'audio': audio_path,
        'feature_sets': feature_sets,
        'vad_sensitive': True,
        'sr': SR,
        'n_vad_segments': len(vad_segments),
    }
    config_path = os.path.join(args.output, 'feature_ablation_config.json')
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    print(f"Config saved to: {config_path}")


if __name__ == '__main__':
    main()
