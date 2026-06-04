# Experiments — Fixed-Geometry Position Fingerprint Paper

## Directory Structure

```
experiments_paper/
├── README.md
├── configs/
│   └── eval.yaml                      # DER/ARI evaluation protocol (FIXED)
├── scripts/
│   ├── validate_annotations.py        # Annotation CSV validator
│   ├── eval_der.py                    # DER/ARI computation
│   ├── run_pyannote_baseline.py       # pyannote 3.1 baseline
│   ├── controlled_noise_experiment.py # SNR sweep experiment
│   └── run_ablation.py               # Feature set ablation runner
├── annotations/                       # GT annotation CSVs
├── baselines/                         # Baseline outputs
├── controlled_noise/                  # SNR sweep results
├── ablations/                         # Ablation results
├── figures/                           # Paper figures
├── tables/                            # Paper tables (CSV)
└── logs/                              # Experiment logs
```

## Scripts

### Annotation Validation (run FIRST after each session is annotated)
```bash
python scripts/validate_annotations.py path/to/session_01.csv
```

### DER/ARI Evaluation
```bash
python scripts/eval_der.py --gt annotations/csv/ --sys transcript_output/ --all
```

### pyannote 3.1 Baseline
```bash
export HF_TOKEN=your_token
python scripts/run_pyannote_baseline.py --input audio.wav --output baselines/pyannote/
```

### Controlled Noise Experiment (Phase A — 44-seg GT)
```bash
python scripts/controlled_noise_experiment.py --phase A --output controlled_noise/
```

### Ablation Runner
```bash
# Run all feature sets
python scripts/run_ablation.py --audio test.wav --all

# Run single config
python scripts/run_ablation.py --audio test.wav --feature_set position_8d
```

## Scripts (7 total)

| Script | Purpose | Status |
|--------|---------|--------|
| `validate_annotations.py` | CSV format checker | ✅ |
| `eval_der.py` | DER/ARI with Hungarian matching | ✅ |
| `run_pyannote_baseline.py` | pyannote 3.1 zero-shot | ✅ |
| `controlled_noise_experiment.py` | SNR sweep (Phase A: 44-seg GT) | ✅ |
| `run_ablation.py` | 6 feature set configs | ✅ |
| `run_embedding_baselines.py` | ECAPA/X-vector/WavLM baselines | ✅ |
| `run_all_experiments.py` | Master runner (--step or --all) | ✅ |

## Paper Draft

| Section | Status |
|---------|--------|
| `introduction.tex` | ✅ Draft |
| `related_work.tex` | ✅ Draft |
| `method.tex` | ✅ Draft (Section 3 + 4) |
| `experimental_setup.tex` | ✅ Draft |
| `results.tex` | ⬜ Pending experiments |
| `discussion.tex` | ⬜ Pending results |
| `conclusion.tex` | ⬜ Pending results |

## Status

- [x] Directory structure + eval protocol
- [x] All 7 experiment scripts
- [x] Introduction + Related Work + Method + Experimental Setup drafts
- [ ] pyannote 3.1 installed and verified
- [ ] 700-min annotation (user side)
- [ ] Experiments executed (annotation + pyannote are blockers)
