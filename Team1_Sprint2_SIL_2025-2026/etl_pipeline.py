"""
Reproducible ETL Pipeline — PhysioNet European ST-T Database
Sprint 1 · Parallel ECG ingestion into Supabase (PostgreSQL) + TimescaleDB

Pipeline Hardening:
  1. Structured logging  — rotating file log + console, timestamps, log levels
  2. Config validation   — fail fast if credentials or paths are wrong
  3. Missing-file guard  — skip records whose .hea / .dat / .atr are absent
  4. NaN / Inf handling  — detect and replace bad signal samples before insert
  5. Error isolation     — DB errors and data errors caught separately; rollback
                           per record so one bad record never poisons the run
  6. Batch inserts       — execute_batch() / COPY for fast bulk loading
  7. Parallel ETL        — files read ONCE, written to both databases per record
  8. Run summary         — printed and logged at the end of every execution
"""

import csv
import io
import os
import math
import logging
import logging.handlers
from datetime import datetime

import pandas as pd
import wfdb
import psycopg2
from psycopg2.extras import execute_batch

# ---------------------------------------------------------------------------
# CONFIGURATION  — edit only this section
# ---------------------------------------------------------------------------

# Supabase / PostgreSQL
DB_CONFIG = {
    "host":     "aws-0-eu-west-1.pooler.supabase.com",
    "port":     6543,
    "database": "postgres",
    "user":     "postgres.yenjfgkgnyzvmqayptqo",
    "password": "sk,!9mjZsTj9Pya",
}

# TimescaleDB (Timescale Cloud)
TS_CONFIG = {
    "host":     "ptcr198v53.x2rzbxcsip.tsdb.cloud.timescale.com",
    "port":     39409,
    "database": "tsdb",
    "user":     "tsdbadmin",
    "password": "alwayslovingyoutmnt1234**SID",
    "sslmode":  "require",          # Timescale Cloud requires SSL
}

DATA_DIR        = "european-st-t-database-1.0.0"
LIMIT_RECORDS   = 10          # max NEW records to ingest per run (0 = unlimited)
WINDOW_SECONDS  = 10          # window length in seconds
TS_STEP_SECONDS = 5           # TimescaleDB window step (50 % overlap)
NAN_FILL        = 0.0         # replacement for NaN / Inf signal samples
REF_EPOCH       = pd.Timestamp("2000-01-01")   # fixed reference for TIMESTAMPTZ

LOG_DIR  = "logs"
LOG_FILE = os.path.join(LOG_DIR, "etl_pipeline.log")

# ---------------------------------------------------------------------------
# LOGGING SETUP
# ---------------------------------------------------------------------------

def _setup_logging() -> logging.Logger:
    """Configure a logger that writes to both console (INFO+) and a rotating
    file (DEBUG+).  Returns the configured logger instance."""
    os.makedirs(LOG_DIR, exist_ok=True)

    logger = logging.getLogger("etl_pipeline")
    logger.setLevel(logging.DEBUG)
    # Prevent duplicate handlers when the module is reloaded in notebooks
    if logger.handlers:
        return logger

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console — INFO and above
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)

    # Rotating file — DEBUG and above; keeps the last 3 × 5 MB log files
    fh = logging.handlers.RotatingFileHandler(
        LOG_FILE, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
    )
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)

    logger.addHandler(ch)
    logger.addHandler(fh)
    return logger


# ---------------------------------------------------------------------------
# CONFIG VALIDATION
# ---------------------------------------------------------------------------

_REQUIRED_DB_KEYS = {"host", "port", "database", "user", "password"}


def _validate_config(logger: logging.Logger) -> bool:
    """Return True if all required config values are present and sane."""
    ok = True

    for label, cfg in (("DB_CONFIG (Supabase)", DB_CONFIG), ("TS_CONFIG (TimescaleDB)", TS_CONFIG)):
        missing = _REQUIRED_DB_KEYS - set(cfg.keys())
        if missing:
            logger.error("%s is missing keys: %s", label, missing)
            ok = False
        if not cfg.get("password"):
            logger.error("%s password is empty.", label)
            ok = False

    if not os.path.isdir(DATA_DIR):
        logger.error("DATA_DIR does not exist: %s", os.path.abspath(DATA_DIR))
        ok = False

    if WINDOW_SECONDS <= 0:
        logger.error("WINDOW_SECONDS must be a positive number, got %s.", WINDOW_SECONDS)
        ok = False

    return ok


# ---------------------------------------------------------------------------
# MISSING FILE GUARD
# ---------------------------------------------------------------------------

def _files_present(base_path: str, logger: logging.Logger) -> bool:
    """Return True only when .hea, .dat, and .atr all exist for *base_path*."""
    all_present = True
    for ext in (".hea", ".dat", ".atr"):
        fp = base_path + ext
        if not os.path.isfile(fp):
            logger.warning("Missing file: %s", fp)
            all_present = False
    return all_present


# ---------------------------------------------------------------------------
# NaN / Inf HANDLING
# ---------------------------------------------------------------------------

def _clean_signal(samples: list, label: str, logger: logging.Logger) -> list:
    """Replace NaN / Inf values with NAN_FILL and return a clean float list.

    *label* is used only for the warning message so the problematic window
    and channel can be identified in the log.
    """
    cleaned = []
    bad = 0
    for v in samples:
        if v is None or not math.isfinite(float(v)):
            cleaned.append(NAN_FILL)
            bad += 1
        else:
            cleaned.append(float(v))
    if bad:
        logger.warning("  [NaN] %s — replaced %d bad sample(s) with %.1f",
                       label, bad, NAN_FILL)
    return cleaned


# ---------------------------------------------------------------------------
# EXTRACT
# ---------------------------------------------------------------------------

def _extract(base_path: str, logger: logging.Logger):
    """Read WFDB files and validate the result.

    Returns (record, ann).  Raises ValueError on bad data so the caller can
    skip this record without crashing the whole pipeline.
    """
    record = wfdb.rdrecord(base_path)
    ann    = wfdb.rdann(base_path, "atr")

    # Guard: signal array must exist
    if record.p_signal is None:
        raise ValueError("p_signal is None — signal file may be corrupt.")

    # Guard: need at least 2 channels
    if record.p_signal.ndim != 2 or record.p_signal.shape[1] < 2:
        raise ValueError(
            f"Unexpected signal shape {record.p_signal.shape}; expected (N, ≥2)."
        )

    logger.debug(
        "  Extracted: %d samples × %d channels @ %d Hz, %d annotations",
        record.sig_len, record.n_sig, int(record.fs), len(ann.sample),
    )
    return record, ann


# ---------------------------------------------------------------------------
# TRANSFORM + LOAD — PostgreSQL / Supabase
# ---------------------------------------------------------------------------

def _load_postgres(
    name: str,
    record,
    ann,
    cur,
    logger: logging.Logger,
) -> None:
    """Insert one recording into Supabase.

    Execution order:
      1. subjects row         → sub_id
      2. recordings row       → rec_id
      3. annotations rows     (batch insert)
      4. signal_windows rows  (batch insert, NaN-cleaned)

    Nothing is committed here; the caller commits after this function returns
    so that a failure can roll back the entire recording atomically.
    """

    # 1. Subject ---------------------------------------------------------------
    cur.execute(
        "INSERT INTO subjects (subject_code) VALUES (%s) RETURNING id",
        (name[:5],),
    )
    sub_id = cur.fetchone()[0]
    logger.debug("  subject '%s' → id=%s", name[:5], sub_id)

    # 2. Recording metadata ----------------------------------------------------
    duration_sec = record.sig_len / record.fs
    cur.execute(
        """
        INSERT INTO recordings
            (subject_id, record_name, sampling_rate, n_channels, duration_seconds)
        VALUES (%s, %s, %s, %s, %s)
        RETURNING id
        """,
        (sub_id, name, int(record.fs), record.n_sig, duration_sec),
    )
    rec_id = cur.fetchone()[0]
    logger.debug("  recording '%s' → id=%s (%.1f s)", name, rec_id, duration_sec)

    # 3. Annotations -----------------------------------------------------------
    ann_rows = []
    for i in range(len(ann.sample)):
        sym = ann.symbol[i]
        if not sym:                              # missing / empty symbol
            logger.warning("  Annotation %d has no symbol; stored as '?'.", i)
            sym = "?"
        ann_rows.append((rec_id, float(ann.sample[i] / record.fs), sym))

    execute_batch(
        cur,
        "INSERT INTO annotations (recording_id, time, type) VALUES (%s, %s, %s)",
        ann_rows,
        page_size=1000,
    )
    logger.debug("  Inserted %d annotation(s).", len(ann_rows))

    # 4. Signal windows --------------------------------------------------------
    samples_per_win = int(WINDOW_SECONDS * record.fs)
    win_rows   = []
    tail_skips = 0
    nan_wins   = 0

    for start in range(0, record.sig_len, samples_per_win):
        end = start + samples_per_win
        if end > record.sig_len:          # discard incomplete tail window
            tail_skips += 1
            continue

        raw1 = record.p_signal[start:end, 0].tolist()
        raw2 = record.p_signal[start:end, 1].tolist()

        # Detect NaN before cleaning so we can count affected windows
        has_bad = any(
            v is None or not math.isfinite(float(v)) for v in raw1 + raw2
        )
        win_label = f"window@{start / record.fs:.1f}s"
        sig1 = _clean_signal(raw1, f"{win_label}/lead_1", logger)
        sig2 = _clean_signal(raw2, f"{win_label}/lead_2", logger)

        if has_bad:
            nan_wins += 1

        win_rows.append((rec_id, start / record.fs, end / record.fs, sig1, sig2))

    execute_batch(
        cur,
        """
        INSERT INTO signal_windows
            (recording_id, start_time, end_time, signal_1, signal_2)
        VALUES (%s, %s, %s, %s, %s)
        """,
        win_rows,
        page_size=100,
    )
    logger.info(
        "  Windows: %d inserted | %d tail-skipped | %d contained NaN/Inf",
        len(win_rows), tail_skips, nan_wins,
    )


# ---------------------------------------------------------------------------
# TIMESCALEDB — SYMBOL CLASSIFIER
# ---------------------------------------------------------------------------

_EPISODE_MAP = {
    "N":    "NORMAL",
    "V":    "ANOMALY",
    "S":    "ANOMALY",
    "T":    "ISCHEMIA",
    "st":   "ISCHEMIA",
    "ch":   "ISCHEMIA",
    "(":    "ISCHEMIA_BOUNDARY",
    ")":    "ISCHEMIA_BOUNDARY",
    "+":    "CONTEXT",
}


def _classify_symbol(sym: str) -> str:
    return _EPISODE_MAP.get(sym, "OTHER")


# ---------------------------------------------------------------------------
# TRANSFORM + LOAD — TimescaleDB
# ---------------------------------------------------------------------------

def _load_timescale(
    name: str,
    record,
    ann,
    recording_db_id: int,
    cur_ts,
    logger: logging.Logger,
) -> None:
    """Insert one recording into TimescaleDB.

    Tables written:
      ecg_samples      — one row per raw sample (COPY for speed)
      ecg_annotations  — one row per annotation event (execute_batch)
      ecg_windows      — boundary rows only, 50 % overlap (execute_batch)

    The recording row is NOT inserted here — caller is responsible for
    creating it in TimescaleDB's recordings table and passing its id.
    """
    fs     = int(record.fs)
    dt_us  = 1_000_000 // fs          # microseconds per sample (4 000 at 250 Hz)

    # Build set of noise sample indices so we can set quality_flag = 0
    noise_indices = {
        int(ann.sample[i])
        for i, sym in enumerate(ann.symbol)
        if sym == "~"
    }

    lead_1 = record.p_signal[:, 0]
    lead_2 = record.p_signal[:, 1]

    # ------------------------------------------------------------------
    # ecg_samples via COPY  (fastest bulk insert method)
    # ------------------------------------------------------------------
    buf = io.StringIO()
    writer = csv.writer(buf)
    nan_count = 0

    for idx in range(record.sig_len):
        v1 = float(lead_1[idx])
        v2 = float(lead_2[idx])

        if not math.isfinite(v1):
            v1 = NAN_FILL
            nan_count += 1
        if not math.isfinite(v2):
            v2 = NAN_FILL
            nan_count += 1

        ts = REF_EPOCH + pd.Timedelta(microseconds=idx * dt_us)
        quality = 0 if idx in noise_indices else 1
        writer.writerow([ts.isoformat(), recording_db_id, v1, v2, quality])

    if nan_count:
        logger.warning("  [NaN/TimescaleDB] replaced %d bad sample value(s).", nan_count)

    buf.seek(0)
    cur_ts.copy_expert(
        "COPY ecg_samples (time, recording_id, lead_1, lead_2, quality_flag) "
        "FROM STDIN WITH CSV",
        buf,
    )
    logger.debug("  [TS] Copied %d ecg_samples rows.", record.sig_len)

    # ------------------------------------------------------------------
    # ecg_annotations via execute_batch  (skip noise ~ — handled above)
    # ------------------------------------------------------------------
    ann_rows = []
    for i, sym in enumerate(ann.symbol):
        if sym == "~":
            continue
        if not sym:
            sym = "?"
        sample_idx = int(ann.sample[i])
        ts = REF_EPOCH + pd.Timedelta(microseconds=sample_idx * dt_us)
        ann_rows.append({
            "time":         ts.isoformat(),
            "recording_id": recording_db_id,
            "ann_symbol":   sym,
            "episode_type": _classify_symbol(sym),
        })

    execute_batch(
        cur_ts,
        """
        INSERT INTO ecg_annotations (time, recording_id, ann_symbol, episode_type)
        VALUES (%(time)s, %(recording_id)s, %(ann_symbol)s, %(episode_type)s)
        """,
        ann_rows,
        page_size=1000,
    )
    logger.debug("  [TS] Inserted %d ecg_annotations rows.", len(ann_rows))

    # ------------------------------------------------------------------
    # ecg_windows via execute_batch  (50 % overlap, boundary rows only)
    # ------------------------------------------------------------------
    duration_sec = record.sig_len / fs
    win_rows = []
    offset = 0
    while offset + WINDOW_SECONDS <= duration_sec:
        start_t = REF_EPOCH + pd.Timedelta(seconds=offset)
        end_t   = start_t   + pd.Timedelta(seconds=WINDOW_SECONDS)
        win_rows.append({
            "recording_id": recording_db_id,
            "start_time":   start_t.isoformat(),
            "end_time":     end_t.isoformat(),
            "label":        None,           # assigned in Sprint 2
        })
        offset += TS_STEP_SECONDS

    execute_batch(
        cur_ts,
        """
        INSERT INTO ecg_windows (recording_id, start_time, end_time, label)
        VALUES (%(recording_id)s, %(start_time)s, %(end_time)s, %(label)s)
        """,
        win_rows,
        page_size=1000,
    )
    logger.info(
        "  [TS] ecg_samples=%d | ecg_annotations=%d | ecg_windows=%d",
        record.sig_len, len(ann_rows), len(win_rows),
    )


# ---------------------------------------------------------------------------
# MAIN PIPELINE
# ---------------------------------------------------------------------------

def run_pipeline() -> None:
    logger    = _setup_logging()
    run_start = datetime.now()

    logger.info("=" * 65)
    logger.info("ETL pipeline started  —  %s", run_start.isoformat(sep=" "))
    logger.info("Config: DATA_DIR=%s | LIMIT=%s | WINDOW=%ds | TS_STEP=%ds",
                DATA_DIR,
                LIMIT_RECORDS if LIMIT_RECORDS else "unlimited",
                WINDOW_SECONDS, TS_STEP_SECONDS)

    # --- 1. Validate config before touching any database --------------------
    if not _validate_config(logger):
        logger.critical("Config validation failed. Pipeline aborted.")
        return

    stats = {"processed": 0, "failed": 0, "skipped": 0}
    conn    = None
    conn_ts = None

    try:
        # --- 2. Connect to both databases -----------------------------------
        try:
            conn = psycopg2.connect(**DB_CONFIG)
            cur  = conn.cursor()
            logger.info("Connected to Supabase / PostgreSQL.")
        except psycopg2.OperationalError as exc:
            logger.critical("Cannot connect to Supabase: %s", exc)
            return

        try:
            conn_ts = psycopg2.connect(**TS_CONFIG)
            cur_ts  = conn_ts.cursor()
            logger.info("Connected to TimescaleDB.")
        except psycopg2.OperationalError as exc:
            logger.critical("Cannot connect to TimescaleDB: %s", exc)
            return

        # --- 3. Idempotency check — use Supabase as the source of truth ----
        cur.execute("SELECT record_name FROM recordings")
        already_ingested = {row[0] for row in cur.fetchall()}
        logger.info("Supabase already contains %d record(s).", len(already_ingested))

        # --- 4. Discover local .dat files -----------------------------------
        try:
            all_names = sorted({
                f.rsplit(".", 1)[0]
                for f in os.listdir(DATA_DIR)
                if f.endswith(".dat")
            })
        except OSError as exc:
            logger.error("Cannot list DATA_DIR: %s", exc)
            return

        new_names = [n for n in all_names if n not in already_ingested]
        if LIMIT_RECORDS:
            new_names = new_names[:LIMIT_RECORDS]

        if not new_names:
            logger.info("Nothing new to process. Pipeline is up to date.")
            return

        logger.info("Queued %d record(s): %s", len(new_names), new_names)

        # --- 5. Process each record — read once, write to both DBs ----------
        for name in new_names:
            logger.info("--- %s ---", name)
            base_path = os.path.join(DATA_DIR, name)

            # Pre-flight: all three source files must exist
            if not _files_present(base_path, logger):
                logger.error("  Skipping %s — required files missing.", name)
                stats["skipped"] += 1
                continue

            try:
                # EXTRACT — shared read (files read exactly once)
                record, ann = _extract(base_path, logger)

                # LOAD A — Supabase / PostgreSQL
                _load_postgres(name, record, ann, cur, logger)

                # Retrieve the recording id just created in Supabase so
                # TimescaleDB can use it as a shared foreign key
                cur.execute(
                    "SELECT id FROM recordings WHERE record_name = %s", (name,)
                )
                row = cur.fetchone()
                if row is None:
                    raise ValueError("Recording row not found after insert.")
                rec_id = row[0]

                # LOAD B — TimescaleDB  (uses same rec_id as shared FK)
                # Insert matching recording row in TimescaleDB first
                cur_ts.execute(
                    """
                    INSERT INTO recordings
                        (id, record_name, sampling_rate, n_channels, duration_seconds)
                    VALUES (%s, %s, %s, %s, %s)
                    ON CONFLICT (id) DO NOTHING
                    """,
                    (rec_id, name, int(record.fs), record.n_sig,
                     record.sig_len / record.fs),
                )
                _load_timescale(name, record, ann, rec_id, cur_ts, logger)

                # Commit both connections atomically per record
                conn.commit()
                conn_ts.commit()
                logger.info("  [OK] %s committed to both databases.", name)
                stats["processed"] += 1

            except psycopg2.Error as db_err:
                conn.rollback()
                conn_ts.rollback()
                logger.error("  [DB ERROR] %s — %s", name, db_err)
                stats["failed"] += 1

            except (ValueError, OSError) as data_err:
                conn.rollback()
                conn_ts.rollback()
                logger.error("  [DATA ERROR] %s — %s", name, data_err)
                stats["failed"] += 1

            except Exception:
                conn.rollback()
                conn_ts.rollback()
                logger.exception("  [UNEXPECTED ERROR] %s", name)
                stats["failed"] += 1

    finally:
        for label, c in (("Supabase", conn), ("TimescaleDB", conn_ts)):
            if c:
                try:
                    c.close()
                    logger.info("%s connection closed.", label)
                except Exception:
                    pass

    # --- 6. Run summary ------------------------------------------------------
    elapsed = (datetime.now() - run_start).total_seconds()
    logger.info("=" * 65)
    logger.info("Pipeline finished in %.1f s", elapsed)
    logger.info(
        "Summary → processed: %d | failed: %d | skipped: %d",
        stats["processed"], stats["failed"], stats["skipped"],
    )
    logger.info("Full log: %s", os.path.abspath(LOG_FILE))
    logger.info("=" * 65)


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    run_pipeline()
