"""Merge QC'd hormones with sMRI features into one table per sex."""
from pathlib import Path
import pandas as pd

OUT_DIR = Path("/home/kbottenh/dnn_hormones/data")   # same folder for both inputs
KEYS = ["participant_id", "session_id"]
SEX = "ab_g_stc__cohort_sex"
SEXES = {"M": (1, ["filtered_dhea", "filtered_ert"]),     # verify 1 = male
         "F": (2, ["filtered_dhea", "filtered_ert", "filtered_hse"])}


def main():
    smri = pd.read_pickle(OUT_DIR / "smri_features_all.pkl")
    horm = pd.read_pickle(OUT_DIR / "qcd_hormones_all.pkl")
    features = pd.read_csv(OUT_DIR / "feature_crosswalk.csv")["new"].tolist()

    df = smri.merge(horm, on=KEYS, how="inner", validate="one_to_one")
    print("merged rows:", len(df))

    for label, (code, hormones) in SEXES.items():
        d = df[pd.to_numeric(df[SEX]) == code]
        n0 = len(d)
        d = d.dropna(subset=features + ["family_id"])
        n1 = len(d)
        d = d.dropna(subset=hormones, how="all").reset_index(drop=True)
        print(f"{label}: start {n0}, lost to features/family {n0 - n1}, "
              f"no hormones {n1 - len(d)}, final {len(d)}, "
              f"families {d['family_id'].nunique()}")
        print(d[hormones].count())
        d.to_pickle(OUT_DIR / f"dset_clean-{label}.pkl")


if __name__ == "__main__":
    main()