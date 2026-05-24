import wfdb, os, psycopg2, numpy as np, sys
from psycopg2.extras import execute_values
from datetime import datetime, timedelta

# --- CONFIGURATION ---
TS_CONFIG = {"host": "timescale-host", "user": "postgres", "password": "password", "database": "postgres"}
SB_CONFIG = {"host": "supabase-host", "user": "postgres", "password": "password", "database": "postgres"}

DATA_DIR = 'european-st-t-database-1.0.0'
WINDOW_SECONDS = 10 
LIMIT_RECORDS = 30

def run_dual_ingestion():
    try:
        ts_conn = psycopg2.connect(**TS_CONFIG)
        sb_conn = psycopg2.connect(**SB_CONFIG)
        ts_cur = ts_conn.cursor()
        sb_cur = sb_conn.cursor()

        record_names = sorted(list(set([f.split('.')[0] for f in os.listdir(DATA_DIR) if f.endswith('.dat')])))[:LIMIT_RECORDS]

        for idx, name in enumerate(record_names):
            print(f"\n📦 [{idx+1}/{LIMIT_RECORDS}] Processing: {name}")
            path = os.path.join(DATA_DIR, name)
            record = wfdb.rdrecord(path)
            ann = wfdb.rdann(path, 'atr')
            base_date = datetime(2026, 5, 1, 0, 0, 0)

            # 1. METADATA SYNC (Both DBs)
            for cur, conn in [(ts_cur, ts_conn), (sb_cur, sb_conn)]:
                cur.execute("INSERT INTO subjects (subject_code) VALUES (%s) RETURNING id", (name[:5],))
                sid = cur.fetchone()[0]
                cur.execute("INSERT INTO recordings (subject_id, record_name, sampling_rate) VALUES (%s,%s,%s) RETURNING id", (sid, name, record.fs))
                # Store IDs in a dict to keep track
                if cur == ts_cur: ts_rec_id = cur.fetchone()[0]
                else: sb_rec_id = cur.fetchone()[0]
                conn.commit()

            # 2. SIGNAL PROCESSING
            samples_per_window = int(WINDOW_SECONDS * record.fs)
            total_samples = record.sig_len
            
            ts_batch = []
            
            # Iterate through the record
            for i in range(0, total_samples):
                ts = base_date + timedelta(seconds=float(i/record.fs))
                val1, val2 = float(record.p_signal[i, 0]), float(record.p_signal[i, 1])
                
                # A. TIMESCALE STRATEGY: Row-by-Row
                ts_batch.append((ts, ts_rec_id, val1, val2, 1))
                
                if len(ts_batch) >= 20000:
                    execute_values(ts_cur, "INSERT INTO ecg_samples (time, recording_id, lead_1, lead_2, quality_flag) VALUES %s", ts_batch)
                    ts_conn.commit()
                    ts_batch = []

                # B. SUPABASE STRATEGY: 10s Windows (Only at the end of a window)
                if i > 0 and i % samples_per_window == 0:
                    start_idx = i - samples_per_window
                    window_ts = base_date + timedelta(seconds=float(start_idx/record.fs))
                    
                    # Extract arrays for the window
                    lead1_arr = record.p_signal[start_idx:i, 0].tolist()
                    lead2_arr = record.p_signal[start_idx:i, 1].tolist()
                    
                    sb_cur.execute("""
                        INSERT INTO ecg_windows (time, recording_id, lead_1_data, lead_2_data, duration_seconds)
                        VALUES (%s, %s, %s, %s, %s)
                    """, (window_ts, sb_rec_id, lead1_arr, lead2_arr, WINDOW_SECONDS))
                    sb_conn.commit()

                # Progress Update
                if i % 50000 == 0:
                    sys.stdout.write(f"\r   ↳ Progress: {i}/{total_samples} samples")
                    sys.stdout.flush()

            # Final Timescale Batch
            if ts_batch:
                execute_values(ts_cur, "INSERT INTO ecg_samples (time, recording_id, lead_1, lead_2, quality_flag) VALUES %s", ts_batch)
                ts_conn.commit()

            print(f"\r   ↳ {name} Ingested Successfully in both DBs. ✅")

    except Exception as e:
        print(f"\n🛑 FATAL ERROR: {e}")
    finally:
        if ts_conn: ts_conn.close()
        if sb_conn: sb_conn.close()

if __name__ == "__main__":
    run_dual_ingestion()