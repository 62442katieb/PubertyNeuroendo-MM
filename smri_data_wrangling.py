"""
Pull structural MRI features from ABCD tabulated data (release 7.0).

Maps the previous variable names to current names, saves the crosswalk,
and saves a table of features for the selected session.
"""
from pathlib import Path

import polars as pl
from nbdctools import create_dataset_py, load_metadata

# === settings: check these ===
DATA_DIR = "/home/data/nbc/Laird_ABCD/7_0_data/tabulated/release_abcd"
DICT_PATH = "./metadata/lst_dds.rda"
RELEASE = "7.0"
FORMAT = "parquet"          # match your hormone script
SESSION = None #"ses-00A"         # None keeps all sessions
OUT_DIR = Path("/home/kbottenh/dnn_hormones/data")
QC_VAR = "mr_y_qc__incl__smri__t1_indicator"
ICV_VAR = "mr_y_smri__vol__aseg__icv_sum"
FAM_VAR = "ab_g_stc__design_id__fam"
EXTRA_VARS = [QC_VAR, ICV_VAR, FAM_VAR, "ab_g_dyn__visit_age", "ab_g_dyn__design_site"]

CORTICAL = dict(pair.split(":") for pair in """
bankssts:bstmps cdacate:cac cdmdfr:cmfrt cuneus:cn ehinal:er fusiform:ff
ifpl:iprt iftm:itmp ihcate:ic locc:locc lobfr:lobfrt lingual:lg
mobfr:mobfrt mdtm:mtmp parahpal:ph paracn:pactr parsopc:pop parsobis:pob
parstgris:ptg pericc:pcc postcn:poctr ptcate:pcg precn:prctr pc:prcn
rracate:rac rrmdfr:rmfrt sufr:sfrt supl:sprt sutm:stmp sm:sm
frpole:pfrt tmpole:ptmp trvtm:ttmp insula:ins
""".split())

SUBCORTICAL = {"crbcortex": "cbc", "tp": "th", "caudate": "cd",
               "putamen": "pt", "pallidum": "pl", "hpus": "hc",
               "amygdala": "ag", "aa": "ab", "vedc": "vdc"}


def read_old_names(path="variable_names.txt"):
    content = Path(path).read_text()
    block = next(b for b in content.split("\n\n") if "input_features = [" in b)
    items = block.split("[")[1].split("]")[0].split("\n")
    return [x.strip(" \",'") for x in items if x.strip(" \",'")]


def new_name(old):
    if old.startswith("smri_vol_scs_"):
        rest = old.removeprefix("smri_vol_scs_")
        if rest == "bstem":
            return "mr_y_smri__vol__aseg__bs_sum"
        if rest.endswith(("lh", "rh")):
            region, side = rest[:-2], rest[-2:]
        else:                                   # aal, aar
            region, side = rest[:-1], rest[-1] + "h"
        return f"mr_y_smri__vol__aseg__{SUBCORTICAL[region]}__{side}_sum"

    _, measure, _, rest = old.split("_")
    m, stat = {"area": ("area", "sum"), "thick": ("thk", "mean")}[measure]
    return f"mr_y_smri__{m}__dsk__{CORTICAL[rest[:-2]]}__{rest[-2:]}_{stat}"


def main():
    dd = load_metadata(DICT_PATH, progress=False)["abcd"][RELEASE]

    old = read_old_names()
    features = [new_name(v) for v in old]
    assert len(features) == len(set(features)) == 155
    missing = set(features) - set(dd["name"].to_list())
    assert not missing, f"not in dictionary: {missing}"

    df = create_dataset_py(dir_data=DATA_DIR, dd=dd,
                           vars=features + EXTRA_VARS,
                           format=FORMAT, categ_to_factor=False)
    df = df.to_pandas() if isinstance(df, pl.DataFrame) else df

    if SESSION:
        df = df[df["session_id"] == SESSION].reset_index(drop=True)
    assert len(df), "no rows: check SESSION"
    assert not df.duplicated(["participant_id", "session_id"]).any()
     # imaging QC: assumes 1 = recommended for inclusion (verify)
    qc = df[QC_VAR].astype("string").str.strip()
    print(qc.value_counts(dropna=False))
    include = qc.isin(["1", "1.0"]).fillna(False).to_numpy(dtype=bool)
    print("excluded by T1 QC:", int((~include).sum()))
    df = df[include].reset_index(drop=True)
    assert len(df), "QC removed everything: check the coding"

    print("rows with missing or nonpositive ICV:",
          int((~(df[ICV_VAR].astype(float) > 0)).sum()))

    print("rows:", len(df))
    print("rows with any missing feature:",
          int(df[features].isna().any(axis=1).sum()))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"old": old, "new": features}).write_csv(
        OUT_DIR / "feature_crosswalk.csv")
    df = df.rename(columns={FAM_VAR: "family_id"})
    df.to_pickle(OUT_DIR / "smri_features_all.pkl")


if __name__ == "__main__":
    main()