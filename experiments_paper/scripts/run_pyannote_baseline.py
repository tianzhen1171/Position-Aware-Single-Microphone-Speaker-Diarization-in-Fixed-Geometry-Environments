"""
PyAnnote 3.1 Baseline Runner
=============================
Runs pyannote/speaker-diarization-3.1 on cockpit audio, converts RTTM to
the system output format for DER evaluation.

Requirements:
    pip install pyannote.audio
    HuggingFace token with access to pyannote/speaker-diarization-3.1
    (accept model terms at https://hf.co/pyannote/speaker-diarization-3.1)

Usage:
    python run_pyannote_baseline.py --input audio.wav --output results/
    python run_pyannote_baseline.py --input aviation_test/第二组/PF/2_test.wav --output baselines/pyannote/
"""
import sys, os, argparse, json
from pathlib import Path
import numpy as np

SR = 16000


def load_audio(path):
    """Load audio, resample to 16kHz mono if needed."""
    import soundfile as sf
    audio, sr = sf.read(path)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SR:
        import scipy.signal
        audio = scipy.signal.resample(audio, int(len(audio) * SR / sr))
    return audio.astype(np.float32)


def run_pyannote(audio_path, hf_token=None, device=None):
    """
    Run pyannote 3.1 pipeline.
    Returns pyannote Annotation object.
    """
    from pyannote.audio import Pipeline

    # Use token from env var or argument
    token = hf_token or os.environ.get('HF_TOKEN')
    if not token:
        raise RuntimeError(
            "HuggingFace token required. Set HF_TOKEN env var or pass --hf-token.\n"
            "Get token at: https://hf.co/settings/tokens\n"
            "Accept model terms at: https://hf.co/pyannote/speaker-diarization-3.1"
        )

    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        use_auth_token=token,
    )

    if device:
        pipeline.to(device)

    diarization = pipeline(audio_path)
    return diarization


def rttm_to_segments(diarization):
    """
    Convert pyannote Annotation to list of (start, end, speaker_label).
    pyannote outputs segments with speaker labels like 'SPEAKER_00'.
    We remap to Speaker A / Speaker B / Speaker C by temporal order.
    """
    segments = []
    for segment, _, speaker in diarization.itertracks(yield_label=True):
        start = segment.start
        end = segment.end
        segments.append((start, end, speaker))

    # Remap pyannote labels to A/B/C by order of first appearance
    label_order = []
    seen = set()
    for _, _, spk in segments:
        if spk not in seen:
            label_order.append(spk)
            seen.add(spk)

    label_map = {}
    for i, spk in enumerate(label_order):
        label_map[spk] = f"Speaker {chr(ord('A') + i)}" if i < 3 else f"Speaker {chr(ord('A') + i)}"

    remapped = [(s, e, label_map[spk]) for s, e, spk in segments]
    return remapped


def segments_to_transcript(segments, output_path):
    """
    Write segments to transcript format matching your existing output:
    [Speaker A] [MM:SS.mmm - MM:SS.mmm] <empty or placeholder>
    """
    lines = []
    for start, end, speaker in segments:
        start_m = int(start // 60)
        start_s = start % 60
        end_m = int(end // 60)
        end_s = end % 60
        ts = f"[{start_m:02d}:{start_s:06.3f} - {end_m:02d}:{end_s:06.3f}]"
        lines.append(f"[{speaker}] {ts}")

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))

    return output_path


def main():
    parser = argparse.ArgumentParser(description='Run pyannote 3.1 baseline')
    parser.add_argument('--input', required=True, help='Path to audio file (.wav)')
    parser.add_argument('--output', default='experiments_paper/baselines/pyannote',
                        help='Output directory for transcript files')
    parser.add_argument('--hf-token', help='HuggingFace token (or set HF_TOKEN env var)')
    parser.add_argument('--device', default=None, help='Device: cuda or cpu')
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    print(f"Loading audio: {args.input}")
    audio_path = args.input

    print("Running pyannote 3.1...")
    diarization = run_pyannote(audio_path, args.hf_token, args.device)

    segments = rttm_to_segments(diarization)
    print(f"PyAnnote found {len(set(s for _,_,s in segments))} speakers, {len(segments)} segments")

    # Save as transcript format
    basename = Path(args.input).stem
    output_path = os.path.join(args.output, f"{basename}_pyannote_transcript.txt")
    segments_to_transcript(segments, output_path)
    print(f"Saved to: {output_path}")

    # Save RTTM for record
    rttm_path = os.path.join(args.output, f"{basename}_pyannote.rttm")
    with open(rttm_path, 'w') as f:
        for start, end, speaker in segments:
            dur = end - start
            f.write(f"SPEAKER {basename} 1 {start:.3f} {dur:.3f} <NA> <NA> {speaker} <NA> <NA>\n")
    print(f"RTTM saved to: {rttm_path}")

    # Save metadata
    meta = {
        'audio': str(args.input),
        'pipeline': 'pyannote/speaker-diarization-3.1',
        'num_speakers': len(set(s for _,_,s in segments)),
        'num_segments': len(segments),
        'total_speech_dur': sum(e - s for s, e, _ in segments),
    }
    meta_path = os.path.join(args.output, f"{basename}_pyannote_meta.json")
    with open(meta_path, 'w') as f:
        json.dump(meta, f, indent=2)


if __name__ == '__main__':
    main()
