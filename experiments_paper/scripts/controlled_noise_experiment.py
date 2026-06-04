"""
Controlled Noise Experiment
============================
Adds real cockpit background noise to clean speech segments at graded SNR levels
and measures voice embedding vs position fingerprint discriminability.

Phase A (annotation not complete): uses 44-segment GT to select clean segments.
Phase B (700-min annotation complete): balanced sampling from full data.

Output: controlled_noise/snr_sweep.csv with columns:
    snr, method, speaker_pair, within_distance, between_distance, separability

Usage:
    python controlled_noise_experiment.py --gt annotations/csv/ --audio_dir aviation_test/
"""
import sys, os, argparse, json
from pathlib import Path
import numpy as np
import soundfile as sf

sys.path.insert(0, r'E:\Qwen3-ASR-main')
sys.path.insert(0, r'E:\3D-Speaker')

from speaker_diarization import SpeakerEmbedder, ChannelFingerprint

SR = 16000
SNR_LEVELS = [20, 15, 10, 5, 0, -5, -10]  # dB


def extract_noise_sample(audio, sr, noise_start_s=0, noise_dur_s=2.0):
    """Extract a segment of background noise from a known silent region."""
    start_sample = int(noise_start_s * sr)
    dur_samples = int(noise_dur_s * sr)
    if start_sample + dur_samples > len(audio):
        dur_samples = len(audio) - start_sample
    noise = audio[start_sample:start_sample + dur_samples].copy()
    return noise


def add_noise_at_snr(clean, noise, snr_db):
    """Mix clean speech with noise at specified SNR (dB)."""
    clean_rms = np.sqrt(np.mean(clean ** 2) + 1e-10)
    noise_rms = np.sqrt(np.mean(noise ** 2) + 1e-10)

    # Scale noise to achieve target SNR
    target_noise_rms = clean_rms / (10 ** (snr_db / 20))
    if noise_rms > 1e-10:
        scaled_noise = noise * (target_noise_rms / noise_rms)
    else:
        scaled_noise = np.zeros_like(noise)

    # Repeat or truncate noise to match clean length
    if len(scaled_noise) < len(clean):
        repeats = int(np.ceil(len(clean) / len(scaled_noise)))
        scaled_noise = np.tile(scaled_noise, repeats)
    noisy = clean + scaled_noise[:len(clean)]
    return noisy.astype(np.float32)


def compute_within_between(embeddings, labels):
    """
    Compute mean within-class distance and mean between-class distance.
    embeddings: (n, d) array
    labels: list of n class labels
    """
    n = len(labels)
    unique_labels = sorted(set(labels))
    if len(unique_labels) < 2:
        return 0, 0, 0

    within_dists = []
    between_dists = []

    for i in range(n):
        for j in range(i + 1, n):
            dist = 1.0 - float(np.dot(embeddings[i], embeddings[j]))  # cosine distance
            if labels[i] == labels[j]:
                within_dists.append(dist)
            else:
                between_dists.append(dist)

    mean_within = np.mean(within_dists) if within_dists else 0
    mean_between = np.mean(between_dists) if between_dists else 0
    separability = mean_between / (mean_within + 1e-10)

    return mean_within, mean_between, separability


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gt', help='Path to GT CSV (Phase B) or 44-segment manual list')
    parser.add_argument('--audio_dir', default=r'E:\Qwen3-ASR-main\aviation_test',
                        help='Root directory for audio files')
    parser.add_argument('--noise_audio', help='Path to audio used for noise extraction')
    parser.add_argument('--noise_start', type=float, default=0,
                        help='Start time (s) of noise-only region')
    parser.add_argument('--output', default='experiments_paper/controlled_noise',
                        help='Output directory')
    parser.add_argument('--phase', choices=['A', 'B'], default='A',
                        help='Phase A: 44-seg GT pilot. Phase B: full annotation.')
    args = parser.parse_args()
    os.makedirs(args.output, exist_ok=True)

    print(f"Phase {args.phase}: Controlled Noise Experiment")
    print(f"SNR levels: {SNR_LEVELS} dB")

    # Load embedder
    embedder = SpeakerEmbedder()
    fp_extractor = ChannelFingerprint()

    # ---- Phase A: use existing 44-seg GT ----
    # We manually select clean segments from the evaluation test file.
    # 2_test.wav is the only file with GT, we know PF=Speaker A, PM=Speaker B.
    if args.phase == 'A':
        test_wav = r'E:\Qwen3-ASR-main\aviation_test\第二组\PF\2_test.wav'
        if not os.path.exists(test_wav):
            print(f"ERROR: Test audio not found at {test_wav}")
            sys.exit(1)

        audio, sr = sf.read(test_wav)
        if sr != SR:
            import scipy.signal
            audio = scipy.signal.resample(audio, int(len(audio) * SR / sr))
            sr = SR
        audio = audio.astype(np.float32)

        # Parse GT from evaluation file to get segment boundaries
        gt_path = r'E:\Qwen3-ASR-main\aviation_test\第二组\PF\2_test_diarized（订正）.txt'
        gt_segments = []
        import re
        pattern = re.compile(
            r'\[(Speaker [ABC])\]\s*\[(\d+):(\d+)\.(\d+)\s*-\s*(\d+):(\d+)\.(\d+)\]'
        )
        with open(gt_path, 'r', encoding='utf-8') as f:
            for line in f:
                m = pattern.search(line)
                if m:
                    speaker = m.group(1)
                    start_s = (int(m.group(2)) * 60 + int(m.group(3)) +
                               int(m.group(4)) / 1000.0)
                    end_s = (int(m.group(5)) * 60 + int(m.group(6)) +
                             int(m.group(7)) / 1000.0)
                    if end_s > start_s:
                        gt_segments.append((start_s, end_s, speaker))

        # Select clean segments: duration > 1s, relatively high RMS
        # Sort by RMS and take top N per speaker (avoids arbitrary SNR threshold)
        scored_segments = []
        for ss, ee, spk in gt_segments:
            chunk = audio[int(ss * sr):int(ee * sr)]
            dur = ee - ss
            rms = np.sqrt(np.mean(chunk ** 2) + 1e-10)
            if dur > 1.0:
                scored_segments.append((ss, ee, spk, chunk.copy(), rms))

        # Take top 5 per speaker by RMS (cleanest = highest RMS relative to noise)
        pf_candidates = sorted(
            [(s, e, spk, c, r) for s, e, spk, c, r in scored_segments if spk == 'Speaker A'],
            key=lambda x: -x[4]
        )
        pm_candidates = sorted(
            [(s, e, spk, c, r) for s, e, spk, c, r in scored_segments if spk == 'Speaker B'],
            key=lambda x: -x[4]
        )
        pf_segs = [(s, e, c) for s, e, spk, c, r in pf_candidates[:5]]
        pm_segs = [(s, e, c) for s, e, spk, c, r in pm_candidates[:5]]

        print(f"Phase A: Selected {len(pf_segs)} PF (A) + {len(pm_segs)} PM (B) clean segments "
              f"(top RMS, dur>1s from {len(pf_candidates)} A / {len(pm_candidates)} B candidates)")
        selected = pf_segs + pm_segs
        labels = ['A'] * len(pf_segs) + ['B'] * len(pm_segs)

        print(f"Phase A: Selected {len(pf_segs)} PF (A) + {len(pm_segs)} PM (B) clean segments")

        # Extract noise: use lowest-RMS region of audio as noise sample
        n_fft = 2048
        hop = 512
        rms_frames = []
        for i in range(0, len(audio) - n_fft, hop):
            frame = audio[i:i+n_fft]
            rms_frames.append(np.sqrt(np.mean(frame ** 2)))
        rms_frames = np.array(rms_frames)
        # Use the quietest 5% as noise sample
        quiet_thresh = np.percentile(rms_frames, 5)
        quiet_indices = np.where(rms_frames <= quiet_thresh)[0]

        if len(quiet_indices) > 0:
            # Take up to 60s of noise
            noise_samples = []
            for idx in quiet_indices[:min(len(quiet_indices), 100)]:
                start = idx * hop
                end = min(start + n_fft, len(audio))
                noise_samples.append(audio[start:end])
            noise = np.concatenate(noise_samples)
            noise = noise[:min(len(noise), SR * 60)]  # cap at 60s
        else:
            # Fallback: use the quietest consecutive 2s
            noise_start = int(np.argmin(rms_frames) * hop)
            noise = audio[noise_start:noise_start + SR * 2]

        print(f"Noise sample: {len(noise)/SR:.1f}s extracted from quietest regions")

        # ---- Run SNR sweep ----
        results = []
        for snr in SNR_LEVELS:
            voice_embs = []
            channel_fps = []
            for _, _, clean in selected:
                noisy = add_noise_at_snr(clean, noise, snr)
                # Voice embedding
                vemb = embedder.extract(noisy, SR)
                vemb = vemb / (np.linalg.norm(vemb) + 1e-10)
                voice_embs.append(vemb)
                # Channel fingerprint
                cfp = fp_extractor.extract(noisy, SR)
                channel_fps.append(cfp)

            voice_embs = np.stack(voice_embs)
            channel_fps = np.stack(channel_fps)

            # Compute separability
            v_within, v_between, v_sep = compute_within_between(voice_embs, labels)
            c_within, c_between, c_sep = compute_within_between(channel_fps, labels)

            results.append({
                'snr': snr,
                'voice_within': round(v_within, 4),
                'voice_between': round(v_between, 4),
                'voice_separability': round(v_sep, 4),
                'channel_within': round(c_within, 4),
                'channel_between': round(c_between, 4),
                'channel_separability': round(c_sep, 4),
                'n_pf': len(pf_segs),
                'n_pm': len(pm_segs),
            })
            print(f"  SNR={snr:+3d}dB | voice sep={v_sep:.3f} | channel sep={c_sep:.3f}")

        # Save
        import csv
        output_csv = os.path.join(args.output, 'snr_sweep_phaseA.csv')
        with open(output_csv, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
        print(f"\nResults saved to: {output_csv}")

        # Find crossover point
        for r in results:
            if r['channel_separability'] > r['voice_separability']:
                print(f"\n★ Crossover: channel fingerprint exceeds voice "
                      f"at SNR={r['snr']:+d}dB")
                break

    else:
        # Phase B: from full annotation
        print("Phase B not yet implemented — needs 700-min annotation CSV.")
        print("Will sample balanced A/B segments from full data with SNR stratification.")


if __name__ == '__main__':
    main()
