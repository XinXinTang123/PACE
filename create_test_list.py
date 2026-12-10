#!/usr/bin/env python

import argparse
import os

from tqdm import tqdm


parser = argparse.ArgumentParser(description="make test file list")
parser.add_argument(
    '--test_dir_to_scan',
    type=str,
    default='./VB_DEMAND_16K/noisy_test',
    help='Path to a test directory to scan for wav filenames.',
)
args = parser.parse_args()

print(f"Scanning directory: {args.test_dir_to_scan}")

try:
    test_file_names = sorted([f for f in os.listdir(args.test_dir_to_scan) if f.endswith('.wav')])
except FileNotFoundError:
    print(f"Error: Directory not found at {args.test_dir_to_scan}")
    print("Please check the --test_dir_to_scan path.")
    raise SystemExit(1)

if not test_file_names:
    print(f"Warning: No .wav files found in {args.test_dir_to_scan}")
else:
    print(f"Found {len(test_file_names)} .wav files. Generating test_final.txt...")

with open('./test_final.txt', 'w') as test_txt:
    for file_name in tqdm(test_file_names):
        file_id = file_name.split('.')[0]
        test_txt.write(file_id + '|\n')

print("Successfully created test_final.txt.")
