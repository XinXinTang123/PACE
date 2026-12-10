from __future__ import absolute_import, division, print_function, unicode_literals

import argparse
import glob
import json
import os

import librosa
import soundfile as sf
import torch

from env import AttrDict
from datasets.dataset import mag_pha_stft, mag_pha_istft
from models.generator import PACE

h = None
device = None


def load_checkpoint(filepath, device):
    assert os.path.isfile(filepath)
    print("Loading '{}'".format(filepath))
    checkpoint_dict = torch.load(filepath, map_location=device)
    print("Complete.")
    return checkpoint_dict


def scan_checkpoint(cp_dir, prefix):
    pattern = os.path.join(cp_dir, prefix + '*')
    cp_list = glob.glob(pattern)
    if len(cp_list) == 0:
        return ''
    return sorted(cp_list)[-1]


def process_audio_segment(noisy_wav, model, h, device):
    segment_size = h.segment_size
    n_fft = h.n_fft
    hop_size = h.hop_size
    win_size = h.win_size
    compress_factor = h.compress_factor

    norm_factor = torch.sqrt(len(noisy_wav) / torch.sum(noisy_wav ** 2.0)).to(device)
    noisy_wav = (noisy_wav * norm_factor).unsqueeze(0)
    orig_size = noisy_wav.size(1)

    if noisy_wav.size(1) >= segment_size:
        last_segment_size = noisy_wav.size(1) % segment_size
        if last_segment_size > 0:
            last_segment = noisy_wav[:, -segment_size:]
            noisy_wav = noisy_wav[:, :-last_segment_size]
            segments = list(torch.split(noisy_wav, segment_size, dim=1))
            segments.append(last_segment)
            reshapelast = 1
        else:
            segments = torch.split(noisy_wav, segment_size, dim=1)
            reshapelast = 0
    else:
        padded_zeros = torch.zeros(1, segment_size - noisy_wav.size(1)).to(device)
        noisy_wav = torch.cat((noisy_wav, padded_zeros), dim=1)
        segments = [noisy_wav]
        reshapelast = 0

    processed_segments = []
    for i, segment in enumerate(segments):
        noisy_amp, noisy_pha, _ = mag_pha_stft(segment, n_fft, hop_size, win_size, compress_factor)
        amp_g, pha_g, _ = model(
            noisy_amp.to(device, non_blocking=True),
            noisy_pha.to(device, non_blocking=True)
        )
        audio_g = mag_pha_istft(amp_g, pha_g, n_fft, hop_size, win_size, compress_factor)
        audio_g = (audio_g / norm_factor).squeeze()
        if reshapelast == 1 and i == len(segments) - 2:
            audio_g = audio_g[:-(segment_size - last_segment_size)]
        processed_segments.append(audio_g)

    processed_audio = torch.cat(processed_segments, dim=-1)
    return processed_audio[:orig_size]


def inference(a):
    model = PACE(h).to(device)
    state_dict = load_checkpoint(a.checkpoint_file, device)
    model.load_state_dict(state_dict['generator'])

    os.makedirs(a.output_dir, exist_ok=True)
    model.eval()

    with torch.no_grad():
        for file_name in os.listdir(a.input_noisy_wavs_dir):
            if file_name.lower().endswith('.wav'):
                print(os.path.splitext(file_name)[0])
                noisy_wav, _ = librosa.load(
                    os.path.join(a.input_noisy_wavs_dir, file_name),
                    h.sampling_rate
                )
                noisy_wav = torch.FloatTensor(noisy_wav).to(device, non_blocking=True)
                output_audio = process_audio_segment(noisy_wav, model, h, device)
                output_file = os.path.join(a.output_dir, file_name)
                sf.write(output_file, output_audio.cpu().numpy(), h.sampling_rate, 'PCM_16')


def main():
    print('Initializing Inference Process..')

    parser = argparse.ArgumentParser()
    parser.add_argument('--input_clean_wavs_dir', default='./VB_DEMAND_16K/clean_train')
    parser.add_argument('--input_noisy_wavs_dir', default='./VB_DEMAND_16K/noisy_train')
    parser.add_argument('--output_dir', default='generated_files')
    parser.add_argument('--checkpoint_file', required=True)
    a = parser.parse_args()

    config_file = os.path.join(os.path.split(a.checkpoint_file)[0], 'config.json')
    with open(config_file) as f:
        data = f.read()

    global h
    json_config = json.loads(data)
    h = AttrDict(json_config)

    torch.manual_seed(h.seed)
    global device
    if torch.cuda.is_available():
        torch.cuda.manual_seed(h.seed)
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    inference(a)


if __name__ == '__main__':
    main()
