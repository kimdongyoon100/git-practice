# beam_demo_3d.py
# -*- coding: utf-8 -*-
from __future__ import annotations
import os
import numpy as np
import pyroomacoustics as pra
from scipy.io import wavfile

# local modules
from beam3d_config import (
    FS, ABSORPTION, MAX_ORDER_SIM, SIGMA2_N,
    MICS_M, MICS_D, MIC_CENTER, LG, DELAY, N_FFT,
    ARRAY_TYPE, FIGSIZE, FFT_SIZE, FFT_HOP, FFT_ZP, ANALYSIS_WINDOW, T_CUT,
    INPUT_REL, OUTPUT_REL, FIG_REL, RAW_REL,
    SRC_DESIRED_NAME, SRC_INTERF_NAME,
)

from arrays_3d import make_array_R
from audio_io import ensure_dir, load_wav_mono, save_wav32
from plots_3d import compute_stft, save_main_spectrograms, save_mic_grid_spectrograms

def rms(x):
    x = np.asarray(x, dtype=np.float32)
    return np.sqrt(np.mean(x**2) + 1e-12)

def main():
    # ---- Paths ----
    base = os.path.dirname(__file__)
    in_dir   = ensure_dir(base, *INPUT_REL)
    out_dir  = ensure_dir(base, *OUTPUT_REL)
    fig_dir  = ensure_dir(base, *FIG_REL)
    raw_dir  = ensure_dir(base, *RAW_REL)

    # ---- Load sources (16 kHz mono float) ----
    rate1, signal1 = load_wav_mono(os.path.join(in_dir, SRC_DESIRED_NAME), FS)
    rate2, signal2 = load_wav_mono(os.path.join(in_dir, SRC_INTERF_NAME),  FS)

    save_wav32(os.path.join(in_dir, "pra_Desired_Source.wav"), signal1, FS) 
    save_wav32(os.path.join(in_dir, "pra_Interference.wav"), signal2, FS)  

    # === (B) 목표 SIR로 스케일: 예) target_sir_db = +3 dB ===
    target_sir_db = -2  # (원하는 값으로 바꾸세요)
    r1 = rms(signal1)
    r2 = rms(signal2)
    alpha = (r1 / r2) * 10**(-target_sir_db / 20.0)  # signal2에 곱할 배율
    signal2 = alpha * signal2

    # ---- Room & sources ----
    room_dim = [4.0, 6.0, 3.0]
    room = pra.ShoeBox(
        room_dim,
        absorption=ABSORPTION,
        fs=FS,
        max_order=MAX_ORDER_SIM,
        sigma2_awgn=SIGMA2_N
    )

    good_source        = np.array([0.5, 4.5, 1.3])
    normal_interferer  = np.array([3.0, 4.5, 1.3])
    delay1, delay2 = 0.0, 1.0

    room.add_source(good_source,       signal=signal1, delay=delay1)
    room.add_source(normal_interferer, signal=signal2, delay=delay2)

    # ---- Microphone array ----
    R = make_array_R()
    mics = pra.Beamformer(R, FS, N=N_FFT, Lg=LG)
    room.add_microphone_array(mics)

    # ---- Direct-path MVDR ----
    room.compute_rir()
    room.simulate()

    mics.rake_mvdr_filters(
        room.sources[0][0:1],
        room.sources[1][0:1],
        SIGMA2_N * np.eye(mics.Lg * mics.M),
        delay=DELAY,
    )
    y_direct = mics.process()

    input_mic = pra.normalize(pra.highpass(mics.signals[mics.M // 2], FS))
    save_wav32(os.path.join(out_dir, "input.wav"), mics.signals[mics.M // 2], FS)

    out_direct_mvdr = pra.normalize(pra.highpass(y_direct, FS))
    save_wav32(os.path.join(out_dir, "output_DirectMVDR.wav"), out_direct_mvdr, FS)

    # ---- Rake MVDR (with image sources) ----
    mics2 = pra.Beamformer(R, FS, N_FFT, Lg=LG)
    room.mic_array = mics2
    room.compute_rir()
    room.simulate()

    good_sources = room.sources[0][: 1 + 1]
    bad_sources  = room.sources[1][: 1 + 1]

    mics2.rake_mvdr_filters(
        good_sources, bad_sources,
        SIGMA2_N * np.eye(mics2.Lg * mics2.M),
        delay=DELAY
    )
    y_rake = mics2.process()
    out_rake_mvdr = pra.normalize(pra.highpass(y_rake, FS))
    save_wav32(os.path.join(out_dir, "output_RakeMVDR.wav"), out_rake_mvdr, FS) 


    # ---- Plots & Metrics ----
    dSNR = pra.dB(room.direct_snr(mics.center[:, 0], source=0), power=True)
    print(f"The direct SNR for good source is {dSNR:.2f} dB")

    n_lim = int(np.ceil(len(input_mic) - T_CUT * FS))
    n_lim = max(n_lim, 0)

    input_clean    = signal1[:n_lim]
    input_mic_cut  = input_mic[:n_lim]
    out_direct_cut = out_direct_mvdr[:n_lim]
    out_rake_cut   = out_rake_mvdr[:n_lim]

    

    F0 = compute_stft(input_clean,   FS, FFT_SIZE, FFT_HOP, FFT_ZP, ANALYSIS_WINDOW)
    F1 = compute_stft(input_mic_cut, FS, FFT_SIZE, FFT_HOP, FFT_ZP, ANALYSIS_WINDOW)
    F2 = compute_stft(out_direct_cut,FS, FFT_SIZE, FFT_HOP, FFT_ZP, ANALYSIS_WINDOW)
    F3 = compute_stft(out_rake_cut,  FS, FFT_SIZE, FFT_HOP, FFT_ZP, ANALYSIS_WINDOW)

    save_main_spectrograms(
        os.path.join(fig_dir, "spectrograms_3d.png"),
        FS, FIGSIZE, F0, F1, F2, F3
    )


if __name__ == "__main__":
    main()
