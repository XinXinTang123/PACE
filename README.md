# PACE

PACE is a lightweight speech enhancement model for training, checkpoint-based reproduction, and inference on VoiceBank+DEMAND-style data.

## Repository Layout

- `train.py`: train PACE and manage `g_best_pesq_*` / `g_latest_pesq_*` checkpoints.
- `inference.py`: run waveform enhancement from a trained checkpoint.
- `paper_result/`: released final paper checkpoint and its matching `config.json`.
- `cal_metrics/`: objective evaluation scripts.

## Environment

1. Create the conda environment:
```bash
conda env create -f environment.yml
```
2. Activate it:
```bash
conda activate imse
```
3. If `librosa` or `numba` raises a cache-related error, set a writable cache directory before running the scripts:
```bash
export NUMBA_CACHE_DIR=/tmp/numba
```

## Data Preparation

1. Download and extract [VoiceBank-DEMAND-16k](https://huggingface.co/datasets/JacobLinCool/VoiceBank-DEMAND-16k).
2. Edit the dataset paths inside `downsampling.py`, then run:
```bash
python downsampling.py
```
3. Generate training and test file lists:
```bash
python make_file_list.py \
  --train_clean_path "your_train_clean_path" \
  --train_noisy_path "your_train_noisy_path" \
  --test_clean_path "your_test_clean_path" \
  --test_noisy_path "your_test_noisy_path"
```

## Training

Single-GPU example:
```bash
NUMBA_CACHE_DIR=/tmp/numba CUDA_VISIBLE_DEVICES=0 python train.py \
  --config config.json \
  --input_training_file training.txt \
  --input_validation_file test.txt \
  --checkpoint_path PACE
```

To resume from an existing checkpoint directory:
```bash
NUMBA_CACHE_DIR=/tmp/numba CUDA_VISIBLE_DEVICES=0 python train.py \
  --config config.json \
  --input_training_file training.txt \
  --input_validation_file test.txt \
  --checkpoint_path PACE \
  --ckpt_dir PACE
```

## Inference

Enhance noisy wavs with a checkpoint:
```bash
NUMBA_CACHE_DIR=/tmp/numba python inference.py \
  --input_clean_wavs_dir "your_clean_test_path" \
  --input_noisy_wavs_dir "your_noisy_test_path" \
  --output_dir "your_generated_files" \
  --checkpoint_file "paper_result/g_best_pesq_3.422"
```

The released paper checkpoint is:

- `paper_result/config.json`
- `paper_result/g_best_pesq_3.422`

## Metric Evaluation

1. Generate the output file list:
```bash
NUMBA_CACHE_DIR=/tmp/numba python create_test_list.py --test_dir_to_scan "your_generated_files"
```
2. Compute objective metrics:
```bash
cd cal_metrics
NUMBA_CACHE_DIR=/tmp/numba python cal_metrics.py \
  --clean_wav_dir "your_clean_test_path" \
  --noisy_wav_dir "your_generated_files" \
  --input_test_file "your_test_final.txt"
```

## Acknowledgements

This codebase builds on ideas and/or reference implementations from:

- [MP-SENet](https://github.com/yxlu-0102/MP-SENet)
- [MB-TaylorFormer](https://github.com/FVL2020/ICCV-2023-MB-TaylorFormer)
- [MUSE-Speech-Enhancement](https://github.com/huaidanquede/MUSE-Speech-Enhancement)
- [Restormer](https://github.com/swz30/Restormer)

See `NOTICE` for attribution notes. Review upstream licenses before redistributing derived work outside this repository.
