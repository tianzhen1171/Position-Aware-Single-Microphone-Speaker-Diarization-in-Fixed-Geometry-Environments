"""
Batch Experiment Runner
=======================
Master script that runs the full experiment suite once annotation is complete.
Run section by section; each section can be executed independently.

Usage:
    python run_all_experiments.py --step validate     # Validate all annotation CSVs
    python run_all_experiments.py --step baselines    # Run all baselines
    python run_all_experiments.py --step ablation     # Run all ablations
    python run_all_experiments.py --step noise        # Controlled noise experiment
    python run_all_experiments.py --step eval         # DER evaluation on all outputs
    python run_all_experiments.py --all               # Run everything in order
"""
import sys, os, subprocess, argparse, json, csv
from pathlib import Path

PROJECT_ROOT = Path(r'E:\Qwen3-ASR-main')
EXPERIMENTS_DIR = PROJECT_ROOT / 'experiments_paper'
SCRIPTS_DIR = EXPERIMENTS_DIR / 'scripts'
ANNOTATIONS_DIR = EXPERIMENTS_DIR / 'annotations' / 'csv'
AUDIO_ROOT = PROJECT_ROOT / 'aviation_test'

# Test audio (for Phase A / pilot experiments before full annotation)
TEST_AUDIO = r'E:\Qwen3-ASR-main\aviation_test\第二组\PF\2_test.wav'


def run_step(name, cmd):
    print(f"\n{'='*70}")
    print(f"STEP: {name}")
    print(f"CMD:  {' '.join(cmd)}")
    print('='*70)
    result = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    if result.returncode != 0:
        print(f"  ❌ FAILED (exit code {result.returncode})")
    else:
        print(f"  ✅ DONE")
    return result.returncode == 0


def step_validate():
    """Validate all annotation CSV files."""
    csv_dir = str(ANNOTATIONS_DIR)
    if not os.path.isdir(csv_dir):
        print(f"WARNING: Annotation directory not found: {csv_dir}")
        print("Skipping validation — no annotation files yet.")
        return True
    return run_step("Validate annotations", [
        'python', str(SCRIPTS_DIR / 'validate_annotations.py'), csv_dir
    ])


def step_pyannote():
    """Run pyannote 3.1 on test audio (pilot)."""
    output_dir = str(EXPERIMENTS_DIR / 'baselines' / 'pyannote')
    os.makedirs(output_dir, exist_ok=True)
    return run_step("pyannote 3.1", [
        'python', str(SCRIPTS_DIR / 'run_pyannote_baseline.py'),
        '--input', TEST_AUDIO,
        '--output', output_dir,
    ])


def step_embedding_baselines():
    """Run ECAPA / X-vector / WavLM baselines on test audio."""
    output_dir = str(EXPERIMENTS_DIR / 'baselines')
    os.makedirs(output_dir, exist_ok=True)
    return run_step("Embedding baselines", [
        'python', str(SCRIPTS_DIR / 'run_embedding_baselines.py'),
        '--audio', TEST_AUDIO,
        '--all',
        '--output', output_dir,
    ])


def step_controlled_noise():
    """Run controlled noise experiment (Phase A)."""
    output_dir = str(EXPERIMENTS_DIR / 'controlled_noise')
    os.makedirs(output_dir, exist_ok=True)
    return run_step("Controlled noise", [
        'python', str(SCRIPTS_DIR / 'controlled_noise_experiment.py'),
        '--phase', 'A',
        '--output', output_dir,
    ])


def step_ablation():
    """Run all ablation feature sets on test audio."""
    output_dir = str(EXPERIMENTS_DIR / 'ablations')
    os.makedirs(output_dir, exist_ok=True)
    return run_step("Feature ablation", [
        'python', str(SCRIPTS_DIR / 'run_ablation.py'),
        '--audio', TEST_AUDIO,
        '--all',
        '--output', output_dir,
    ])


def step_eval():
    """Run DER evaluation on all baseline outputs against GT."""
    gt_dir = str(ANNOTATIONS_DIR)
    baselines_dir = str(EXPERIMENTS_DIR / 'baselines')
    output_file = str(EXPERIMENTS_DIR / 'tables' / 'main_results.json')

    if not os.path.isdir(gt_dir):
        print(f"WARNING: GT directory not found: {gt_dir}")
        print("Skipping evaluation — no GT available.")
        return True

    os.makedirs(str(EXPERIMENTS_DIR / 'tables'), exist_ok=True)

    all_ok = True
    for baseline_dir in Path(baselines_dir).iterdir():
        if not baseline_dir.is_dir():
            continue
        for transcript_file in baseline_dir.glob('*_transcript.txt'):
            ok = run_step(
                f"Eval: {transcript_file.name}",
                ['python', str(SCRIPTS_DIR / 'eval_der.py'),
                 '--gt', gt_dir,
                 '--sys', str(transcript_file),
                 '--all',
                 '--output', str(EXPERIMENTS_DIR / 'tables' /
                                f'{transcript_file.stem}_der.json')]
            )
            all_ok = all_ok and ok
    return all_ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--step', choices=['validate', 'pyannote', 'baselines',
                                           'noise', 'ablation', 'eval'],
                        help='Single step to run')
    parser.add_argument('--all', action='store_true', help='Run all steps')
    args = parser.parse_args()

    steps = []
    if args.all:
        steps = [
            ('validate', step_validate),
            ('pyannote', step_pyannote),
            ('baselines', step_embedding_baselines),
            ('noise', step_controlled_noise),
            ('ablation', step_ablation),
            ('eval', step_eval),
        ]
    elif args.step:
        step_map = {
            'validate': step_validate,
            'pyannote': step_pyannote,
            'baselines': step_embedding_baselines,
            'noise': step_controlled_noise,
            'ablation': step_ablation,
            'eval': step_eval,
        }
        steps = [(args.step, step_map[args.step])]

    results = {}
    for name, fn in steps:
        results[name] = fn()

    print(f"\n{'='*70}")
    print("SUMMARY")
    print('='*70)
    for name, ok in results.items():
        status = "✅" if ok else "❌"
        print(f"  {status} {name}")

    all_ok = all(results.values())
    if all_ok:
        print("\nAll steps passed.")
    else:
        print("\nSome steps failed. Check logs above.")
        sys.exit(1)


if __name__ == '__main__':
    main()
