"""
The model was trained on voice measurements, but a clinician in a normal
consultation has no voice recording. This file turns the 0-5 symptom ratings
into estimated voice measurements so the model still gets the 16 inputs it
expects.

The base values are close to the typical values in the telemonitoring dataset.
Worse symptoms move each value in the direction seen in Parkinson's patients
(more jitter and shimmer, more noise, less harmonic content).

These are estimates, not real measurements.
"""
import numpy as np


def generate_voice_features(data, seed=None):
    rng = np.random.default_rng(seed)

    def noise(size):
        # tiny random wobble so two patients with identical ratings
        # do not end up with exactly the same feature vector
        return rng.uniform(0, size)

    speech = int(data["speech_problem"])
    tremor = int(data["tremor"])
    bradykinesia = int(data["bradykinesia"])
    balance = int(data["balance"])
    walking = int(data["walking_difficulty"])

    # how disturbed the voice is, 0 to 1. Speech problems matter most.
    voice_load = (0.7 * speech + 0.3 * tremor) / 5

    # jitter: variation in pitch from one cycle to the next
    jitter_pct = 0.0035 + 0.0120 * voice_load + noise(0.0005)
    jitter_abs = 2.0e-5 + 5.0e-5 * voice_load + noise(2.0e-6)
    jitter_rap = 0.0016 + 0.0055 * voice_load + noise(0.0002)
    jitter_ppq5 = 0.0018 + 0.0060 * voice_load + noise(0.0002)
    jitter_ddp = 3 * jitter_rap  # DDP is defined as 3 x RAP

    # shimmer: variation in loudness
    shimmer = 0.020 + 0.060 * voice_load + noise(0.003)
    shimmer_db = 0.18 + 0.55 * voice_load + noise(0.03)
    shimmer_apq3 = 0.010 + 0.032 * voice_load + noise(0.002)
    shimmer_apq5 = 0.012 + 0.036 * voice_load + noise(0.002)
    shimmer_apq11 = 0.016 + 0.050 * voice_load + noise(0.003)
    shimmer_dda = 3 * shimmer_apq3  # DDA is defined as 3 x APQ3

    # noise versus tone in the voice
    nhr = 0.012 + 0.060 * voice_load + noise(0.004)
    hnr = 26.0 - 9.0 * voice_load - noise(1.0)

    # non-linear measures, each tied to one motor symptom
    rpde = 0.45 + 0.17 * (bradykinesia / 5) + noise(0.02)
    dfa = 0.58 + 0.15 * (balance / 5) + noise(0.02)
    ppe = 0.15 + 0.20 * (walking / 5) + noise(0.02)

    return {
        "Jitter(%)": jitter_pct,
        "Jitter(Abs)": jitter_abs,
        "Jitter:RAP": jitter_rap,
        "Jitter:PPQ5": jitter_ppq5,
        "Jitter:DDP": jitter_ddp,
        "Shimmer": shimmer,
        "Shimmer(dB)": shimmer_db,
        "Shimmer:APQ3": shimmer_apq3,
        "Shimmer:APQ5": shimmer_apq5,
        "Shimmer:APQ11": shimmer_apq11,
        "Shimmer:DDA": shimmer_dda,
        "NHR": nhr,
        "HNR": hnr,
        "RPDE": rpde,
        "DFA": dfa,
        "PPE": ppe,
    }
