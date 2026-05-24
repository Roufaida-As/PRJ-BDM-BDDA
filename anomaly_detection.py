"""
anomaly_detection.py — Anomaly Detection with Attention Maps
MedAttnAID · Sprint 3 · Algorithm 4

Performs three-step anomaly detection:
  1. Compute anomaly threshold using 85th percentile of healthy validation losses
  2. Detect anomalies per window and generate saliency maps
  3. Aggregate results per individual for patient-level classification

Algorithm 4 Implementation
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from model import TAAE
from loss import CPLoss


# ────────────────────────────────────────────────────────────────────────────
# STEP 1: COMPUTE ANOMALY THRESHOLD (85th percentile of validation losses)
# ────────────────────────────────────────────────────────────────────────────

def compute_anomaly_threshold(
    model: TAAE,
    val_loader: DataLoader,
    device: torch.device,
    percentile: float = 85.0,
) -> float:
    """
    Compute MSE reconstruction error threshold from healthy validation windows.
    
    Parameters
    ----------
    model : TAAE
        Trained model
    val_loader : DataLoader
        Validation data (assumed to be healthy/normal)
    device : torch.device
        Device to compute on
    percentile : float
        Percentile to use as threshold (default 85)
    
    Returns
    -------
    threshold : float
        Anomaly threshold τ
    """
    model.eval()
    losses = []
    
    print(f"[Anomaly Detection] Computing {percentile}th percentile threshold ...")
    
    with torch.no_grad():
        for batch in val_loader:
            if isinstance(batch, (list, tuple)):
                x = batch[0]
            else:
                x = batch
            x = x.to(device)
            
            x_hat, _ = model(x)
            
            # Compute MSE reconstruction error per sample
            mse = ((x - x_hat) ** 2).mean(dim=(1, 2))  # (B,)
            losses.extend(mse.cpu().numpy().tolist())
    
    losses = np.array(losses)
    threshold = np.percentile(losses, percentile)
    
    print(f"[Anomaly Detection] Threshold τ = {threshold:.6f}")
    print(f"[Anomaly Detection] Loss stats: min={losses.min():.6f}, "
          f"max={losses.max():.6f}, mean={losses.mean():.6f}, std={losses.std():.6f}")
    
    return threshold


# ────────────────────────────────────────────────────────────────────────────
# STEP 2: DETECT ANOMALIES PER WINDOW & GENERATE SALIENCY MAPS
# ────────────────────────────────────────────────────────────────────────────

def detect_anomalies_per_window(
    model: TAAE,
    test_loader: DataLoader,
    threshold: float,
    device: torch.device,
    window_ids: List[int] = None,
) -> List[Dict]:
    """
    Detect anomalies per window and generate temporal saliency maps.
    
    Parameters
    ----------
    model : TAAE
        Trained model
    test_loader : DataLoader
        Test data (mix of healthy and anomalous)
    threshold : float
        Anomaly threshold τ
    device : torch.device
        Device to compute on
    window_ids : List[int], optional
        Window IDs for tracking. If None, auto-generates indices.
    
    Returns
    -------
    results : List[Dict]
        Per-window detection results with keys:
        - window_id: identifier
        - reconstruction_error: MSE loss
        - is_anomaly: bool
        - attention_weights: numpy array (L,)
        - saliency_map: numpy array (L,)
    """
    model.eval()
    results = []
    window_idx = 0
    
    print(f"[Anomaly Detection] Detecting anomalies per window (threshold={threshold:.6f}) ...")
    
    with torch.no_grad():
        for batch in test_loader:
            if isinstance(batch, (list, tuple)):
                x = batch[0]
            else:
                x = batch
            x = x.to(device)
            batch_size = x.shape[0]
            
            x_hat, alpha = model(x)  # alpha: (B, L)
            
            # MSE per sample
            mse_per_sample = ((x - x_hat) ** 2).mean(dim=(1, 2))  # (B,)
            
            for b in range(batch_size):
                rec_error = mse_per_sample[b].item()
                is_anomaly = rec_error > threshold
                
                # Attention weights for this sample
                alpha_sample = alpha[b].cpu().numpy()  # (L,)
                
                # Temporal saliency map (Equation 16)
                if is_anomaly:
                    alpha_max = alpha_sample.max()
                    if alpha_max > 0:
                        s_temp = alpha_sample / alpha_max  # normalize to [0,1]
                    else:
                        s_temp = np.zeros_like(alpha_sample)
                else:
                    s_temp = np.zeros_like(alpha_sample)
                
                results.append({
                    "window_id": window_ids[window_idx] if window_ids else window_idx,
                    "reconstruction_error": rec_error,
                    "is_anomaly": is_anomaly,
                    "attention_weights": alpha_sample,
                    "saliency_map": s_temp,
                })
                
                window_idx += 1
    
    print(f"[Anomaly Detection] Processed {len(results)} windows "
          f"({sum(1 for r in results if r['is_anomaly'])} anomalies detected)")
    
    return results


# ────────────────────────────────────────────────────────────────────────────
# STEP 3: AGGREGATE PER INDIVIDUAL & PATIENT-LEVEL CLASSIFICATION
# ────────────────────────────────────────────────────────────────────────────

def find_optimal_individual_threshold(
    healthy_percentages: np.ndarray,
    pathological_percentages: np.ndarray,
) -> float:
    """
    Find optimal threshold that maximizes separation between groups.
    Uses maximum Youden's index (TPR - FPR).
    
    Parameters
    ----------
    healthy_percentages : np.ndarray
        Anomaly percentages for healthy subjects
    pathological_percentages : np.ndarray
        Anomaly percentages for pathological subjects
    
    Returns
    -------
    optimal_threshold : float
        Threshold that best separates the two groups
    """
    # Combine all percentages and sort
    all_percentages = np.concatenate([healthy_percentages, pathological_percentages])
    thresholds = np.percentile(all_percentages, np.linspace(0, 100, 101))
    
    best_youdens = -1
    best_threshold = 0
    
    for thresh in thresholds:
        tp = (pathological_percentages > thresh).sum()
        fp = (healthy_percentages > thresh).sum()
        tn = (healthy_percentages <= thresh).sum()
        fn = (pathological_percentages <= thresh).sum()
        
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        
        youdens = tpr - fpr
        if youdens > best_youdens:
            best_youdens = youdens
            best_threshold = thresh
    
    print(f"[Aggregation] Optimal individual threshold: {best_threshold:.2f}% "
          f"(Youden's J={best_youdens:.4f})")
    
    return best_threshold


def aggregate_per_individual(
    window_results: List[Dict],
    subject_labels: Dict[int, str] = None,
) -> Dict:
    """
    Aggregate window-level results to subject level.
    
    Parameters
    ----------
    window_results : List[Dict]
        Per-window detection results from detect_anomalies_per_window()
    subject_labels : Dict[int, str], optional
        Map of subject_id → "healthy" or "pathological"
        If provided, uses ground truth for threshold finding.
    
    Returns
    -------
    aggregation_result : Dict containing:
        - individual_predictions: List[Dict] with subject-level results
        - optimal_threshold: float
        - healthy_percentages: np.ndarray
        - pathological_percentages: np.ndarray
    """
    print("[Aggregation] Aggregating results per individual ...")
    
    # Group by subject_id (assuming window_id encodes subject)
    # For now, we'll group sequentially or by explicit subject mapping
    subjects = {}
    
    for result in window_results:
        wid = result["window_id"]
        # Extract subject_id from window_id (format: subject_index or explicit mapping)
        subject_id = wid if isinstance(wid, int) else int(str(wid).split("_")[0])
        
        if subject_id not in subjects:
            subjects[subject_id] = []
        subjects[subject_id].append(result["is_anomaly"])
    
    # Calculate anomaly percentages
    healthy_percentages = []
    pathological_percentages = []
    
    for subject_id, anomalies in subjects.items():
        anomaly_count = sum(anomalies)
        total_count = len(anomalies)
        anomaly_percentage = (anomaly_count / total_count) * 100
        
        if subject_labels and subject_id in subject_labels:
            label = subject_labels[subject_id]
            if label == "healthy":
                healthy_percentages.append(anomaly_percentage)
            else:
                pathological_percentages.append(anomaly_percentage)
    
    healthy_percentages = np.array(healthy_percentages)
    pathological_percentages = np.array(pathological_percentages)
    
    # Find optimal threshold
    if len(healthy_percentages) > 0 and len(pathological_percentages) > 0:
        optimal_threshold = find_optimal_individual_threshold(
            healthy_percentages, pathological_percentages
        )
    else:
        print("[Aggregation] WARNING: Insufficient labeled data, using 50% as threshold")
        optimal_threshold = 50.0
    
    # Generate individual predictions
    individual_predictions = []
    
    for subject_id, anomalies in subjects.items():
        anomaly_count = sum(anomalies)
        total_count = len(anomalies)
        anomaly_percentage = (anomaly_count / total_count) * 100
        
        prediction = "PATHOLOGICAL" if anomaly_percentage > optimal_threshold else "HEALTHY"
        
        result = {
            "subject_id": int(subject_id),
            "anomaly_percentage": round(float(anomaly_percentage), 2),
            "prediction": prediction,
            "window_count": int(total_count),
            "anomalous_windows": int(anomaly_count),
        }
        
        if subject_labels and subject_id in subject_labels:
            result["ground_truth"] = subject_labels[subject_id]
            result["correct"] = (result["prediction"] == subject_labels[subject_id].upper())
        
        individual_predictions.append(result)
    
    print(f"[Aggregation] Classified {len(individual_predictions)} subjects")
    
    return {
        "individual_predictions": individual_predictions,
        "optimal_threshold": optimal_threshold,
        "healthy_percentages": healthy_percentages.tolist(),
        "pathological_percentages": pathological_percentages.tolist(),
    }


# ────────────────────────────────────────────────────────────────────────────
# MAIN INFERENCE PIPELINE
# ────────────────────────────────────────────────────────────────────────────

def run_anomaly_detection(args):
    """
    Full anomaly detection pipeline following Algorithm 4.
    
    Parameters
    ----------
    args : argparse.Namespace
        Command-line arguments with:
        - model_path: path to trained TAAE checkpoint
        - val_data_path: path to validation data (.npy or directory)
        - test_data_path: path to test data
        - output_dir: where to save results
        - batch_size: batch size for inference
        - device: 'cuda' or 'cpu'
    """
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[Anomaly Detection] Device: {device}")
    
    # ── Load model ────────────────────────────────────────────────────────────
    print("[Anomaly Detection] Loading model ...")
    model = TAAE(
        input_dim=args.input_dim,
        window_len=args.window_len,
        d_latent=args.d_latent,
        d_attn=args.d_attn,
    ).to(device)
    
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    print(f"[Anomaly Detection] Loaded model from {args.model_path}")
    
    # ── Load validation data (for threshold) ───────────────────────────────────
    print("[Anomaly Detection] Loading validation data ...")
    if args.val_data_path.endswith(".npy"):
        val_data = np.load(args.val_data_path).astype(np.float32)
        if val_data.ndim == 2:
            val_data = val_data[:, :, np.newaxis]
    else:
        val_files = sorted(Path(args.val_data_path).glob("*.npy"))
        arrays = []
        for fp in val_files:
            arr = np.load(fp).astype(np.float32)
            if arr.ndim == 2:
                arr = arr[:, :, np.newaxis]
            arrays.append(arr)
        val_data = np.concatenate(arrays, axis=0)
    
    val_data = torch.from_numpy(val_data)
    val_loader = DataLoader(
        TensorDataset(val_data),
        batch_size=args.batch_size,
        shuffle=False,
    )
    
    # ── Load test data ────────────────────────────────────────────────────────
    print("[Anomaly Detection] Loading test data ...")
    if args.test_data_path.endswith(".npy"):
        test_data = np.load(args.test_data_path).astype(np.float32)
        if test_data.ndim == 2:
            test_data = test_data[:, :, np.newaxis]
    else:
        test_files = sorted(Path(args.test_data_path).glob("*.npy"))
        arrays = []
        for fp in test_files:
            arr = np.load(fp).astype(np.float32)
            if arr.ndim == 2:
                arr = arr[:, :, np.newaxis]
            arrays.append(arr)
        test_data = np.concatenate(arrays, axis=0)
    
    test_data = torch.from_numpy(test_data)
    test_loader = DataLoader(
        TensorDataset(test_data),
        batch_size=args.batch_size,
        shuffle=False,
    )
    
    # ── STEP 1: Compute threshold ─────────────────────────────────────────────
    threshold = compute_anomaly_threshold(
        model, val_loader, device, percentile=args.percentile
    )
    
    # ── STEP 2: Detect anomalies per window ────────────────────────────────────
    window_results = detect_anomalies_per_window(
        model, test_loader, threshold, device
    )
    
    # ── STEP 3: Aggregate per individual ──────────────────────────────────────
    aggregation = aggregate_per_individual(window_results)
    
    # ── Save results ──────────────────────────────────────────────────────────
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Save window-level results
    window_results_serializable = []
    for result in window_results:
        window_results_serializable.append({
            "window_id": result["window_id"],
            "reconstruction_error": float(result["reconstruction_error"]),
            "is_anomaly": bool(result["is_anomaly"]),
            "attention_weights": result["attention_weights"].tolist(),
            "saliency_map": result["saliency_map"].tolist(),
        })
    
    with open(out_dir / "window_results.json", "w") as f:
        json.dump(window_results_serializable, f, indent=2)
    print(f"[Anomaly Detection] Saved window results → {out_dir / 'window_results.json'}")
    
    # Save individual predictions
    with open(out_dir / "individual_predictions.json", "w") as f:
        json.dump(aggregation["individual_predictions"], f, indent=2)
    print(f"[Anomaly Detection] Saved individual predictions → {out_dir / 'individual_predictions.json'}")
    
    # Save summary
    summary = {
        "threshold": float(threshold),
        "optimal_individual_threshold": float(aggregation["optimal_threshold"]),
        "total_windows": len(window_results),
        "anomalous_windows": sum(1 for r in window_results if r["is_anomaly"]),
        "total_subjects": len(aggregation["individual_predictions"]),
        "pathological_predictions": sum(
            1 for p in aggregation["individual_predictions"] if p["prediction"] == "PATHOLOGICAL"
        ),
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[Anomaly Detection] Saved summary → {out_dir / 'summary.json'}")
    
    print("\n[Anomaly Detection] ✓ Detection complete!")
    print(f"Summary: {summary}")
    
    return window_results, aggregation


# ────────────────────────────────────────────────────────────────────────────
# CLI
# ────────────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="MedAttnAID — Anomaly Detection (Algorithm 4)")
    
    # Paths
    parser.add_argument("--model_path", required=True, help="Path to trained TAAE model (.pt)")
    parser.add_argument("--val_data_path", required=True, help="Path to validation data (.npy or directory)")
    parser.add_argument("--test_data_path", required=True, help="Path to test data (.npy or directory)")
    parser.add_argument("--output_dir", default="anomaly_results", help="Output directory for results")
    
    # Model architecture
    parser.add_argument("--input_dim", type=int, default=2, help="ECG channels")
    parser.add_argument("--window_len", type=int, default=100, help="Window length")
    parser.add_argument("--d_latent", type=int, default=16, help="Latent dimension")
    parser.add_argument("--d_attn", type=int, default=32, help="Attention dimension")
    
    # Inference
    parser.add_argument("--batch_size", type=int, default=80, help="Batch size")
    parser.add_argument("--device", default="cuda", help="Device (cuda or cpu)")
    parser.add_argument("--percentile", type=float, default=85.0, help="Percentile for threshold")
    
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_anomaly_detection(args)
