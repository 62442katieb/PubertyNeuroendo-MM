"""
Salivary hormone quality control (ABCD tabulated data).


Adapted from code from Herting et al., 2021 (DOI: 10.3389/fendo.2020.549928)
Revised: Katherine Bottenhorn (2026-12-4), coauthor: Claude Sonnet 5.5
"""
import numpy as np
import pandas as pd
from pathlib import Path
import polars as pl
from nbdctools import download_metadata, load_metadata, create_dataset_py

HORMONES = ["dhea", "ert", "hse"]
LIMITS = {"dhea": (5, 1000), "ert": (1, 600), "hse": (0.1, 32)}

SEX = "ab_g_stc__cohort_sex"          # sex variable
TUBE = None        # saliva collection sex/status code, holdover from 5.1
NOTE_COLS = [ # collection-note checkboxes that raise concerns
    "ph_y_phs_005___2", # contamination
    "ph_y_phs_005___3", # discoloration
    "ph_y_phs_005___4", # excessive bubbles
    "ph_y_phs_005___5", # very little saliva
    "ph_y_phs_005___6", # other
]  

def rep_cols(h, rep):
    return {k: f"ph_y_phs__{h}__r0{rep}_{k}" for k in ["qnt", "insuff", "low", "null"]}


def hormone_vars():
    """Variable names to request from nbdctools."""
    reps = [c for h in HORMONES for r in (1, 2) for c in rep_cols(h, r).values()]
    return reps + [SEX] + ([TUBE] if TUBE else []) + NOTE_COLS


def number(s):
    return pd.to_numeric(s.astype("string"), errors="coerce").astype(float)


def flag(s):
    """True where a 0/1 flag is set. Stops on unexpected coding."""
    s = s.astype("string").str.strip().fillna("")
    odd = set(s.unique()) - {"", "0", "1"}
    assert not odd, f"unexpected values in {s.name}: {odd}"
    return s.eq("1")


def qc_hormones(df, session=None):
    """
    df: pandas table with participant_id, session_id and hormone_vars().
    session: one session_id to keep, or None for all.
    Returns (cleaned table, QC counts).
    """
    if session is not None:
        df = df[df["session_id"] == session]
    df = df.reset_index(drop=True).copy()
    assert not df.duplicated(["participant_id", "session_id"]).any()

    sex = number(df[SEX])   # confirm coding: 1 = male, 2 = female
    assert sex.notna().any() and set(sex.dropna()) <= {1, 2, 3}, "check sex coding"
    counts = {}
    if TUBE:
        tube = number(df[TUBE])
        mismatch = (tube.eq(2) & sex.ne(1)) | (tube.eq(1) & sex.ne(2))
        not_collected = tube.isin(range(3, 10))
        counts = {"sex_mismatch": int(mismatch.sum()),
                  "not_collected": int(not_collected.sum())}
        df = df[~(mismatch | not_collected)].copy()

    noted = pd.concat([flag(df[c]) for c in NOTE_COLS], axis=1).any(axis=1)

    for h in HORMONES:
        low, high = LIMITS[h]
        reps, insufficient = [], pd.Series(False, index=df.index)
        for r in (1, 2):
            c = rep_cols(h, r)
            raw = number(df[c["qnt"]])
            insufficient |= flag(df[c["insuff"]])
            contaminated = noted & ((raw < low) | (raw > high))
            keep = (raw > 0) & ~flag(df[c["null"]]) & ~contaminated
            reps.append(raw.where(keep))
            counts[f"{h}_r{r}_contaminated"] = int(contaminated.sum())
            counts[f"{h}_r{r}_below_sensitivity"] = int(flag(df[c["low"]]).sum())
        value = pd.concat(reps, axis=1).mean(axis=1)    # uses available reps
        df[f"filtered_{h}"] = value.mask(insufficient)  # either rep insufficient
        counts[f"{h}_insufficient"] = int(insufficient.sum())
        counts[f"{h}_usable"] = int(df[f"filtered_{h}"].notna().sum())

    return df, pd.Series(counts, name="n")

# === settings for dnn_hormones project ===
DATA_DIR = "/home/data/nbc/Laird_ABCD/7_0_data/tabulated/release_abcd"
OUT_DIR = Path("/home/kbottenh/dnn_hormones/data")
RELEASE = "7.1"            # match the release you downloaded
FORMAT = "parquet"         # or "tsv"
SESSION = None        # verify this is your wave

def load_raw():
    path = download_metadata(type="dds", path="./metadata", progress=True)
    dd = load_metadata(path, progress=False)["abcd"][RELEASE]
    raw = create_dataset_py(dir_data=DATA_DIR, dd=dd, vars=hormone_vars(),
                            format=FORMAT, categ_to_factor=False)
    return raw.to_pandas() if isinstance(raw, pl.DataFrame) else raw


def main():
    raw = load_raw()
    print(raw["session_id"].value_counts())
    print(raw[SEX].value_counts(dropna=False))   # confirm the coding

    hormones, counts = qc_hormones(raw, session=SESSION)
    print(counts)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    hormones.to_pickle(OUT_DIR / "qcd_hormones_all.pkl")
    counts.to_csv(OUT_DIR / "hormone_qc_stats_all.csv")


if __name__ == "__main__":
    main()