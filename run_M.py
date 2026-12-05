"""
Nested, family-grouped cross-validation for the hormone prediction models.
Female and male participants are modeled separately.

Original author: Jinyao Tian (2025-04-28)
Revised: Katherine Bottenhorn (2026-12-4), coauthor: Claude Sonnet 5.5
"""
from pathlib import Path
import numpy as np
import pandas as pd
import model

DATA = {  # EDIT: paths to the tables at your new institution
    "F": "/home/kbottenh/dnn_hormones/data/dset_clean-F.pkl",
    "M": "/home/kbottenh/dnn_hormones/data/dset_clean-M.pkl",
}


def read_list(content, name):
    for block in content.split("\n\n"):
        if f"{name} = [" in block:
            items = block.split("[")[1].split("]")[0]
            return [x.strip(" \",'") for x in items.split("\n") if x.strip(" \",'")]
    raise ValueError(f"{name} not found in variable_names.txt")


def main():
    content = Path("variable_names.txt").read_text()
    features = pd.read_csv("/home/kbottenh/dnn_hormones/data/feature_crosswalk.csv")["new"].tolist()
    assert len(features) == 155, f"expected 155 features, got {len(features)}"

    # check both datasets BEFORE any long training starts
    jobs = []
    for sex, path in DATA.items():
        dset = pd.read_pickle(path)
        hormones = read_list(content, f"hormones-{sex}")
        inputs = features + [AGE]            # 155 brain + age

        dset = dset.dropna(subset=inputs + ["family_id"]).reset_index(drop=True)
        dset[inputs] = dset[inputs].astype(float)
        assert dset.groupby("participant_id")["family_id"].nunique().max() == 1

        y = dset[hormones].astype(float)
        assert not (y <= 0).any().any(), "log needs positive values"
        dset[hormones] = np.log(y)           # row-wise, so no leakage
        print(sex, "rows:", len(dset), "kids:", dset["participant_id"].nunique())
        jobs.append((sex, dset, hormones, inputs))

    for sex, dset, hormones, inputs in jobs:
        out = Path(f"./cv_output_mw_log_{sex}")
        out.mkdir(exist_ok=True)
        dset.to_pickle(out / "dset_used.pkl")
        oof = model.run_cv(dset, inputs, hormones, out_dir=str(out), seed=42)
        np.save(out / "oof_errors.npy", oof - dset[hormones].to_numpy(float))

if __name__ == "__main__":
    main()