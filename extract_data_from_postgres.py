"""
extract_data_from_postgres.py — Extract ECG data from PostgreSQL to .npy files
Sprint 3 · Data Pipeline

Connects to your Supabase PostgreSQL database (European ST-T Database)
and extracts signal windows as .npy files for training, validation, and testing.

Usage:
    python extract_data_from_postgres.py --supabase  # Extract from Supabase
    python extract_data_from_postgres.py --timescale # Extract from TimescaleDB
    
After extraction:
    - data/train/*.npy — training windows (healthy)
    - data/val/*.npy — validation windows (healthy)
    - data/test/*.npy — test windows (mix of healthy + anomalous)
"""

import argparse
import os
from pathlib import Path
from typing import Tuple, List, Dict

import numpy as np
import psycopg2
from psycopg2.extras import execute_batch


# ────────────────────────────────────────────────────────────────────────────
# DATABASE CONFIGURATION
# ────────────────────────────────────────────────────────────────────────────

SUPABASE_CONFIG = {
    "host": "aws-0-eu-west-1.pooler.supabase.com",
    "port": 6543,
    "database": "postgres",
    "user": "postgres.yenjfgkgnyzvmqayptqo",
    "password": "sk,!9mjZsTj9Pya",
}

TIMESCALE_CONFIG = {
    "host": "ptcr198v53.x2rzbxcsip.tsdb.cloud.timescale.com",
    "port": 39409,
    "database": "tsdb",
    "user": "tsdbadmin",
    "password": "alwayslovingyoutmnt1234**SID",
    "sslmode": "require",
}


# ────────────────────────────────────────────────────────────────────────────
# DATA EXTRACTION FROM SUPABASE
# ────────────────────────────────────────────────────────────────────────────

def connect_to_supabase():
    """Connect to Supabase PostgreSQL database."""
    try:
        # Add connection timeout (30 seconds) and statement timeout
        conn = psycopg2.connect(
            **SUPABASE_CONFIG,
            connect_timeout=30,
            options="-c statement_timeout=600000"  # 10 minutes for each statement
        )
        print("Connected to Supabase PostgreSQL")
        return conn
    except psycopg2.Error as e:
        print(f"Failed to connect to Supabase: {e}")
        raise


def connect_to_timescale():
    """Connect to TimescaleDB."""
    try:
        conn = psycopg2.connect(
            **TIMESCALE_CONFIG,
            connect_timeout=30,
            options="-c statement_timeout=600000"  # 10 minutes
        )
        print("Connected to TimescaleDB")
        return conn
    except psycopg2.Error as e:
        print(f"Failed to connect to TimescaleDB: {e}")
        raise


def get_supabase_windows_by_subject(conn) -> Dict[int, Tuple[List, str]]:
    """
    Query Supabase signal_windows table with intelligent sampling.
    Since the database is huge, we sample windows per subject to avoid timeouts.
    
    Strategy:
    - Fetch ~50 windows per subject
    - This gives ~1500 windows total (30 subjects × 50)
    - Same split: 80% train, 10% val, 10% test
    
    Returns
    -------
    Dict[subject_id, (windows_list, label)]
        - windows_list: List of windows, each is numpy array (L, 2)
        - label: "healthy" or "ischemic"
    """
    cursor = conn.cursor()
    
    print("[Supabase] Querying signal windows with sampling...")
    
    # STEP 1: Get all annotations once (load into memory)
    print("  [1/4] Loading annotations...")
    query_annotations = """
        SELECT recording_id, type, time
        FROM annotations
        WHERE type IN ('~', 'T', '(', ')', 'stch')
    """
    
    cursor.execute(query_annotations)
    annotations_data = cursor.fetchall()
    
    # Build annotation map
    annotation_map = {}
    for rec_id, ann_type, ann_time in annotations_data:
        if rec_id not in annotation_map:
            annotation_map[rec_id] = []
        annotation_map[rec_id].append((ann_type, ann_time))
    
    print(f"    Loaded {len(annotations_data)} annotations")
    
    # STEP 2: Get unique subject IDs
    print("  [2/4] Getting subject IDs...")
    query_subjects = """
        SELECT DISTINCT r.subject_id
        FROM signal_windows sw
        JOIN recordings r ON sw.recording_id = r.id
        ORDER BY r.subject_id
    """
    
    cursor.execute(query_subjects)
    subjects = [row[0] for row in cursor.fetchall()]
    print(f"    Found {len(subjects)} subjects")
    
    # STEP 3: Sample windows per subject
    print(f"  [3/4] Sampling ~50 windows per subject...")
    subject_windows = {}
    
    for subject_id in subjects:
        # Get sample of windows for this subject
        query_sample = f"""
            SELECT 
                sw.id,
                sw.recording_id,
                sw.signal_1,
                sw.signal_2,
                sw.start_time,
                sw.end_time
            FROM signal_windows sw
            JOIN recordings r ON sw.recording_id = r.id
            WHERE r.subject_id = {subject_id}
            ORDER BY RANDOM()
            LIMIT 50
        """
        
        cursor.execute(query_sample)
        batch = cursor.fetchall()
        
        print(f"    Subject {subject_id}: {len(batch)} windows")
        
        # Process windows
        subject_windows[subject_id] = ([], None)  # Will determine label from data
        
        for sw_id, recording_id, signal_1, signal_2, start_time, end_time in batch:
            # Check for noise and ischemic markers
            has_noise = False
            has_ischemic = False
            
            if recording_id in annotation_map:
                for ann_type, ann_time in annotation_map[recording_id]:
                    if start_time <= ann_time < end_time:
                        if ann_type == '~':
                            has_noise = True
                            break
                        elif ann_type in ('T', '(', ')', 'stch'):
                            has_ischemic = True
            
            if has_noise:
                continue
            
            # Set subject label from first window
            label = "ischemic" if has_ischemic else "healthy"
            if subject_windows[subject_id][1] is None:
                subject_windows[subject_id] = (subject_windows[subject_id][0], label)
            
            # Add window
            window = np.column_stack([signal_1, signal_2]).astype(np.float32)
            subject_windows[subject_id][0].append(window)
    
    # STEP 4: Summary
    print(f"  [4/4] Summary")
    total_windows = sum(len(windows[0]) for windows in subject_windows.values())
    print(f"    Total windows sampled: {total_windows}")
    print(f"    Subjects: {len(subject_windows)}")
    
    healthy_count = sum(1 for _, (_, label) in subject_windows.items() if label == "healthy")
    ischemic_count = len(subject_windows) - healthy_count
    print(f"    Healthy subjects: {healthy_count}")
    print(f"    Ischemic subjects: {ischemic_count}")
    
    cursor.close()
    return subject_windows


def get_timescale_windows_by_subject(conn) -> Dict[int, Tuple[List, str]]:
    """
    Query TimescaleDB ecg_samples and create windows.
    
    Returns
    -------
    Dict[subject_id, (windows_list, label)]
    """
    cursor = conn.cursor()
    
    print("[TimescaleDB] Querying ECG samples...")
    
    # Query samples ordered by time
    query = """
        SELECT 
            r.subject_id,
            s.time,
            s.lead_1,
            s.lead_2,
            r.sampling_rate
        FROM ecg_samples s
        JOIN recordings r ON s.recording_id = r.id
        ORDER BY r.subject_id, s.time
    """
    
    cursor.execute(query)
    
    subject_windows = {}
    current_subject = None
    current_buffer = []
    last_recording = None
    
    for subject_id, time, lead_1, lead_2, fs in cursor:
        # If subject changed, process previous buffer
        if current_subject != subject_id and current_buffer:
            if current_subject not in subject_windows:
                subject_windows[current_subject] = ([], "healthy")  # Default label
            subject_windows[current_subject][0].extend(current_buffer)
            current_buffer = []
        
        current_subject = subject_id
        
        # Create 10-second windows (2500 samples at 250 Hz)
        window_size = int(10 * fs)
        current_buffer.append((lead_1, lead_2))
        
        if len(current_buffer) >= window_size:
            # Create window from buffer
            leads_1 = np.array([x[0] for x in current_buffer[:window_size]])
            leads_2 = np.array([x[1] for x in current_buffer[:window_size]])
            window = np.column_stack([leads_1, leads_2]).astype(np.float32)
            
            if current_subject not in subject_windows:
                subject_windows[current_subject] = ([], "healthy")
            subject_windows[current_subject][0].append(window)
            
            current_buffer = current_buffer[window_size:]
    
    # Process remaining buffer
    if current_subject and current_buffer:
        if current_subject not in subject_windows:
            subject_windows[current_subject] = ([], "healthy")
        subject_windows[current_subject][0].extend(current_buffer)
    
    print(f"Created {sum(len(w[0]) for w in subject_windows.values())} windows from {len(subject_windows)} subjects")
    
    cursor.close()
    return subject_windows


def normalize_windows(windows: np.ndarray) -> np.ndarray:
    """
    Normalize windows using Z-score normalization per channel.
    
    Parameters
    ----------
    windows : np.ndarray
        Shape: (N, L, 2) where N=num windows, L=window length, 2=channels
    
    Returns
    -------
    normalized : np.ndarray
        Z-score normalized windows
    """
    # Compute mean and std per channel across all windows
    mean = windows.mean(axis=(0, 1))  # (2,)
    std = windows.std(axis=(0, 1))  # (2,)
    std[std == 0] = 1  # Avoid division by zero
    
    # Apply normalization
    normalized = (windows - mean) / std
    return normalized.astype(np.float32)


def split_and_save_data(
    subject_windows: Dict[int, Tuple[List, str]],
    output_dir: str = "data",
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
):
    """
    Split data into train/val/test and save as .npy files.
    
    Parameters
    ----------
    subject_windows : Dict
        Dictionary of subject_id → (windows_list, label)
    output_dir : str
        Where to save .npy files
    train_ratio, val_ratio, test_ratio : float
        Split ratios (should sum to 1.0)
    """
    # Create directories
    train_dir = Path(output_dir) / "train"
    val_dir = Path(output_dir) / "val"
    test_dir = Path(output_dir) / "test"
    
    for d in [train_dir, val_dir, test_dir]:
        d.mkdir(parents=True, exist_ok=True)
    
    # Separate healthy and ischemic subjects
    healthy_subjects = []
    ischemic_subjects = []
    
    for subject_id, (windows, label) in subject_windows.items():
        if label == "healthy":
            healthy_subjects.append((subject_id, windows))
        else:
            ischemic_subjects.append((subject_id, windows))
    
    print(f"\n[Split] Healthy: {len(healthy_subjects)}, Ischemic: {len(ischemic_subjects)}")
    
    # Split healthy subjects
    n_healthy = len(healthy_subjects)
    n_train_healthy = int(n_healthy * train_ratio)
    n_val_healthy = int(n_healthy * val_ratio)
    
    train_healthy = healthy_subjects[:n_train_healthy]
    val_healthy = healthy_subjects[n_train_healthy:n_train_healthy + n_val_healthy]
    test_healthy = healthy_subjects[n_train_healthy + n_val_healthy:]
    
    # Put ischemic in test set
    test_ischemic = ischemic_subjects
    
    print(f"[Split] Train: {len(train_healthy)} healthy")
    print(f"[Split] Val: {len(val_healthy)} healthy")
    print(f"[Split] Test: {len(test_healthy)} healthy + {len(test_ischemic)} ischemic")
    
    # Save training data
    if train_healthy:
        train_data = np.concatenate(
            [np.array(windows) for _, windows in train_healthy],
            axis=0
        )
        train_data = normalize_windows(train_data)
        np.save(train_dir / "ecg_train.npy", train_data)
        print(f"✓ Saved training data: {train_data.shape}")
    
    # Save validation data
    if val_healthy:
        val_data = np.concatenate(
            [np.array(windows) for _, windows in val_healthy],
            axis=0
        )
        val_data = normalize_windows(val_data)
        np.save(val_dir / "ecg_val.npy", val_data)
        print(f"✓ Saved validation data: {val_data.shape}")
    
    # Save test data (healthy)
    if test_healthy:
        test_healthy_data = np.concatenate(
            [np.array(windows) for _, windows in test_healthy],
            axis=0
        )
        test_healthy_data = normalize_windows(test_healthy_data)
        np.save(test_dir / "ecg_test_healthy.npy", test_healthy_data)
        print(f"✓ Saved test (healthy) data: {test_healthy_data.shape}")
    
    # Save test data (ischemic/anomalous)
    if test_ischemic:
        test_ischemic_data = np.concatenate(
            [np.array(windows) for _, windows in test_ischemic],
            axis=0
        )
        test_ischemic_data = normalize_windows(test_ischemic_data)
        np.save(test_dir / "ecg_test_ischemic.npy", test_ischemic_data)
        print(f"✓ Saved test (ischemic) data: {test_ischemic_data.shape}")
    
    # Combine all test data
    test_parts = []
    if test_healthy:
        test_parts.append(test_healthy_data)
    if test_ischemic:
        test_parts.append(test_ischemic_data)
    
    if test_parts:
        test_all = np.concatenate(test_parts, axis=0)
        np.save(test_dir / "ecg_test.npy", test_all)
        print(f"✓ Saved combined test data: {test_all.shape}")


def extract_from_supabase(output_dir: str = "data"):
    """Complete extraction pipeline from Supabase."""
    print("\n" + "="*70)
    print("EXTRACTING DATA FROM SUPABASE")
    print("="*70)
    
    conn = connect_to_supabase()
    
    try:
        subject_windows = get_supabase_windows_by_subject(conn)
        split_and_save_data(subject_windows, output_dir=output_dir)
    finally:
        conn.close()
    
    print("\n Supabase extraction complete!")


def extract_from_timescale(output_dir: str = "data"):
    """Complete extraction pipeline from TimescaleDB."""
    print("\n" + "="*70)
    print("EXTRACTING DATA FROM TIMESCALEDB")
    print("="*70)
    
    conn = connect_to_timescale()
    
    try:
        subject_windows = get_timescale_windows_by_subject(conn)
        split_and_save_data(subject_windows, output_dir=output_dir)
    finally:
        conn.close()
    
    print("\n TimescaleDB extraction complete!")


def main(args):
    print("\n" + "█" * 70)
    print("█" + " ECG Data Extraction from PostgreSQL Databases".center(68) + "█")
    print("█" * 70)
    
    output_dir = args.output_dir or "data"
    
    if args.supabase:
        extract_from_supabase(output_dir)
    elif args.timescale:
        extract_from_timescale(output_dir)
    else:
        print("\n[Info] Attempting Supabase first (default)...")
        try:
            extract_from_supabase(output_dir)
        except Exception as e:
            print(f"\n[Warning] Supabase failed: {e}")
            print("[Info] Falling back to TimescaleDB...")
            try:
                extract_from_timescale(output_dir)
            except Exception as e2:
                print(f"\n✗ Both databases failed:")
                print(f"  Supabase: {e}")
                print(f"  TimescaleDB: {e2}")
                raise
    
    print("\nNext steps:")
    print(f"  1. Verify data was created: ls -la {output_dir}/")
    print("  2. Train model: python train.py --train_dir data/train --val_dir data/val")
    print("  3. Run anomaly detection: python anomaly_detection.py --model_path outputs/best_model.pt --val_data_path data/val --test_data_path data/test")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Extract ECG data from PostgreSQL databases to .npy files"
    )
    parser.add_argument("--supabase", action="store_true", help="Extract from Supabase")
    parser.add_argument("--timescale", action="store_true", help="Extract from TimescaleDB")
    parser.add_argument("--output_dir", default="data", help="Output directory (default: data)")
    
    args = parser.parse_args()
    main(args)
