import wfdb
import numpy as np
from scipy.signal import butter, filtfilt, iirnotch
import os
import json

DATA_DIR = 'european-st-t-database-1.0.0'

# ════════════════════════════════════════
#  FONCTIONS DE NORMALISATION
# ════════════════════════════════════════

def handle_missing(signal):
    for ch in range(signal.shape[1]):
        nans = np.isnan(signal[:, ch])
        if nans.any():
            idx = np.arange(len(signal))
            signal[nans, ch] = np.interp(idx[nans], idx[~nans], signal[~nans, ch])
            print(f"  ✓ Canal {ch+1} : {nans.sum()} NaN corrigés")
    return signal

def remove_baseline(signal, fs):
    b, a = butter(4, 0.5 / (fs / 2), btype='high')
    print(f"  ✓ Baseline wander supprimé")
    return filtfilt(b, a, signal, axis=0)

def remove_powerline(signal, fs):
    b, a = iirnotch(50 / (fs / 2), Q=30)
    print(f"  ✓ Bruit 50 Hz supprimé")
    return filtfilt(b, a, signal, axis=0)

def zscore_normalize(signal):
    mean = np.mean(signal, axis=0)
    std  = np.std(signal, axis=0)
    std[std == 0] = 1
    normalized = (signal - mean) / std
    print(f"  ✓ Z-score → Mean≈{normalized.mean():.4f}, Std≈{normalized.std():.4f}")
    return normalized

def normalize_signal(signal, fs):
    signal = handle_missing(signal)
    signal = remove_baseline(signal, fs)
    signal = remove_powerline(signal, fs)
    signal = zscore_normalize(signal)
    return signal

# ════════════════════════════════════════
#  SCRIPT PRINCIPAL
# ════════════════════════════════════════

def run():
    os.makedirs("output_normalized", exist_ok=True)
    transformation_log = []

    all_files = [f.split('.')[0] for f in os.listdir(DATA_DIR) if f.endswith('.dat')]
    record_names = sorted(list(set(all_files)))

    for name in record_names:
        print(f"\n{'='*45}")
        print(f"▶ Traitement de {name}")
        path = os.path.join(DATA_DIR, name)

        record = wfdb.rdrecord(path)
        signal_raw = record.p_signal.copy()
        fs = record.fs

        print(f"  Signal brut  → Mean: {signal_raw.mean():.2f}, Std: {signal_raw.std():.2f}")

        # ← TA NORMALISATION
        signal_clean = normalize_signal(record.p_signal, fs)

        # Sauvegarder en fichier .npy (pour Sarah)
        out_path = f"output_normalized/{name}_clean.npy"
        np.save(out_path, signal_clean)
        print(f"  💾 Sauvegardé → {out_path}")

        # Logger
        transformation_log.append({
            "record": name,
            "fs": fs,
            "raw_mean":   round(float(signal_raw.mean()), 4),
            "raw_std":    round(float(signal_raw.std()), 4),
            "clean_mean": round(float(signal_clean.mean()), 4),
            "clean_std":  round(float(signal_clean.std()), 4),
            "steps": [
                "Interpolation linéaire des NaN",
                "Filtre Butterworth passe-haut ordre 4, coupure 0.5 Hz",
                "Filtre Notch Q=30 à 50 Hz",
                "Z-score normalisation par enregistrement"
            ]
        })

    # Sauvegarder le log
    with open("transformation_log.json", "w", encoding="utf-8") as f:
        json.dump(transformation_log, f, indent=2, ensure_ascii=False)

    print("\n✅ Tous les fichiers traités !")
    print("📄 transformation_log.json sauvegardé")
    print("📁 Fichiers propres dans → output_normalized/")

if __name__ == "__main__":
    run()