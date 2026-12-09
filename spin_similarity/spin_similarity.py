"""
Are the female and male integrated-gradients (IG) maps more similar than
expected given spatial autocorrelation?

For each hormone modeled in BOTH sexes (DHEA, testosterone; estradiol is
female-only and is skipped), this correlates the female and male fold-averaged
IG maps across brain regions and tests the correlation against nulls that keep
spatial structure:

  * Cortex (Desikan-Killiany, 34 regions per hemisphere): spin test
    (Alexander-Bloch et al. 2018, NeuroImage 178:540-551). Parcel centroids on
    the fsaverage5 sphere are rotated at random (the right hemisphere gets the
    mirrored rotation), and each rotated centroid is assigned to an original
    parcel by the Hungarian algorithm so that every null map is a true
    permutation of the observed values (Vasa et al. 2018, Cereb Cortex
    28:281-294; see Markello & Misic 2021, NeuroImage 236:118052).
    Blocks: thickness (68), area (68), and both together (136, with the SAME
    rotation applied to the thickness and area values of a region).
  * Subcortical + cerebellar volumes (19): these cannot be spun. With 19
    regions, variogram-matching (Burt et al. 2020) or Moran spectral nulls are
    poorly estimated, so the null here is a HOMOLOG-PRESERVING permutation: the
    9 bilateral structures are shuffled as left/right pairs (the same shuffle
    in both hemispheres) and the unpaired brainstem stays in place. This keeps
    the strongest dependency in these maps (correlated left/right homologs
    sharing IG credit) and is more conservative than a naive shuffle, which is
    also reported for transparency. With 9 exchangeable units this test has
    little power; treat it as descriptive.

The female map is permuted and the male map is held fixed. The primary
statistic is Spearman's rho on mean |IG| (|IG| is skewed and mean signed IG is
near zero). Pearson and signed IG are reported as secondary rows.

A significant result means the maps are MORE SIMILAR THAN CHANCE. It does NOT
test whether the maps differ by sex, and a non-significant result is not
evidence that they differ.

Also written: fold-level similarity. For every block, the mean pairwise
Spearman between folds within each sex (how stable each sex's map is) and
between female and male folds, plus the ratio
    cross_sex / sqrt(within_F * within_M),
a descriptive similarity relative to each map's own stability. Within-sex
folds share most of their training participants, so within-sex stability is
overestimated and the ratio is conservative (biased low).

Usage (on the HPC, after `python run_ig.py <tag>` has run for that tag):
    python spin_similarity.py \
        --ig-f cv_output_mw_log_noage_icv_F/ig_noage_icv.npz \
        --ig-m cv_output_mw_log_noage_icv_M/ig_noage_icv.npz \
        --tag noage_icv --out spin_output --n-perm 10000 --seed 42

Outputs in --out:
    spin_similarity_{tag}.csv   one row per hormone x block x IG statistic x correlation
    fold_similarity_{tag}.csv   fold-level within/cross-sex similarity
    spin_nulls_{tag}.npz        the permutation indices used (reproducibility)
"""
import argparse
import math
import re
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
CENTROIDS = HERE / "dk_fsa5_sphere_centroids.csv"

# --- feature names -> (measure, region, hemisphere) -----------------------
# ABCD 7.0 Desikan codes, as mapped in smri_data_wrangling.py (CORTICAL dict),
# to FreeSurfer aparc names. NOTE: this inherits that crosswalk. If a code is
# wrong there (e.g. pcc/pcg for pericalcarine/posterior cingulate), it is wrong
# everywhere in the pipeline, not only here; check against the 7.0 dictionary.
DSK_NEW = {
    "bstmps": "bankssts", "cac": "caudalanteriorcingulate", "cmfrt": "caudalmiddlefrontal",
    "cn": "cuneus", "er": "entorhinal", "ff": "fusiform", "iprt": "inferiorparietal",
    "itmp": "inferiortemporal", "ic": "isthmuscingulate", "locc": "lateraloccipital",
    "lobfrt": "lateralorbitofrontal", "lg": "lingual", "mobfrt": "medialorbitofrontal",
    "mtmp": "middletemporal", "ph": "parahippocampal", "pactr": "paracentral",
    "pop": "parsopercularis", "pob": "parsorbitalis", "ptg": "parstriangularis",
    "pcc": "pericalcarine", "poctr": "postcentral", "pcg": "posteriorcingulate",
    "prctr": "precentral", "prcn": "precuneus", "rac": "rostralanteriorcingulate",
    "rmfrt": "rostralmiddlefrontal", "sfrt": "superiorfrontal", "sprt": "superiorparietal",
    "stmp": "superiortemporal", "sm": "supramarginal", "pfrt": "frontalpole",
    "ptmp": "temporalpole", "ttmp": "transversetemporal", "ins": "insula",
}
# old ABCD (<= 5.x) names, so the synthetic data in the repo also parse
DSK_OLD = {
    "bankssts": "bankssts", "cdacate": "caudalanteriorcingulate", "cdmdfr": "caudalmiddlefrontal",
    "cuneus": "cuneus", "ehinal": "entorhinal", "fusiform": "fusiform", "ifpl": "inferiorparietal",
    "iftm": "inferiortemporal", "ihcate": "isthmuscingulate", "locc": "lateraloccipital",
    "lobfr": "lateralorbitofrontal", "lingual": "lingual", "mobfr": "medialorbitofrontal",
    "mdtm": "middletemporal", "parahpal": "parahippocampal", "paracn": "paracentral",
    "parsopc": "parsopercularis", "parsobis": "parsorbitalis", "parstgris": "parstriangularis",
    "pericc": "pericalcarine", "postcn": "postcentral", "ptcate": "posteriorcingulate",
    "precn": "precentral", "pc": "precuneus", "rracate": "rostralanteriorcingulate",
    "rrmdfr": "rostralmiddlefrontal", "sufr": "superiorfrontal", "supl": "superiorparietal",
    "sutm": "superiortemporal", "sm": "supramarginal", "frpole": "frontalpole",
    "tmpole": "temporalpole", "trvtm": "transversetemporal", "insula": "insula",
}
ASEG_NEW = {"cbc": "cerebellumcortex", "th": "thalamus", "cd": "caudate", "pt": "putamen",
            "pl": "pallidum", "hc": "hippocampus", "ag": "amygdala", "ab": "accumbens",
            "vdc": "ventraldc"}
ASEG_OLD = {"crbcortex": "cerebellumcortex", "tp": "thalamus", "caudate": "caudate",
            "putamen": "putamen", "pallidum": "pallidum", "hpus": "hippocampus",
            "amygdala": "amygdala", "aa": "accumbens", "vedc": "ventraldc"}


def parse_feature(name):
    """Return (measure, region, hemi) with measure in {thickness, area, volume},
    or None for non-brain inputs such as age."""
    m = re.fullmatch(r"mr_y_smri__(thk|area)__dsk__(\w+?)__(lh|rh)_(mean|sum)", name)
    if m:
        return ({"thk": "thickness", "area": "area"}[m[1]], DSK_NEW[m[2]], m[3])
    m = re.fullmatch(r"smri_(thick|area)_cdk_(\w+)(lh|rh)", name)
    if m:
        return ({"thick": "thickness", "area": "area"}[m[1]], DSK_OLD[m[2]], m[3])
    if name in ("mr_y_smri__vol__aseg__bs_sum", "smri_vol_scs_bstem"):
        return ("volume", "brainstem", "bilateral")
    m = re.fullmatch(r"mr_y_smri__vol__aseg__(\w+?)__(lh|rh)_sum", name)
    if m:
        return ("volume", ASEG_NEW[m[1]], m[2])
    m = re.fullmatch(r"smri_vol_scs_(\w+?)(lh|rh|l|r)", name)
    if m:
        return ("volume", ASEG_OLD[m[1]], m[2] if len(m[2]) == 2 else m[2] + "h")
    return None


# --- null generators --------------------------------------------------------
def random_rotation(rng):
    """Uniform random rotation in SO(3) (QR of a Gaussian matrix, sign-corrected)."""
    q, r = np.linalg.qr(rng.standard_normal((3, 3)))
    q = q @ np.diag(np.sign(np.diag(r)))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def spin_permutations(coords_lh, coords_rh, n_perm, rng):
    """Alexander-Bloch spins with Hungarian reassignment.

    Returns an (n_perm, n_lh + n_rh) int array; row k maps each region (lh
    first, then rh) to the region whose value it takes in spin k. Every row is a
    permutation that keeps regions within their hemisphere.
    """
    n_lh = len(coords_lh)
    reflect = np.diag([-1.0, 1.0, 1.0])            # mirror across the midline (x)
    out = np.empty((n_perm, n_lh + len(coords_rh)), dtype=int)
    for k in range(n_perm):
        rot = random_rotation(rng)
        for coords, rot_h, offset in ((coords_lh, rot, 0),
                                      (coords_rh, reflect @ rot @ reflect, n_lh)):
            rotated = coords @ rot_h.T
            # cost: distance between original parcel i and rotated parcel j
            cost = np.linalg.norm(coords[:, None, :] - rotated[None, :, :], axis=-1)
            rows, cols = linear_sum_assignment(cost)
            # original parcel i now holds the value of the parcel that rotated onto it
            perm = np.empty(len(coords), dtype=int)
            perm[rows] = cols
            out[k, offset:offset + len(coords)] = perm + offset
    return out


def homolog_permutations(regions, hemis, n_perm, rng):
    """Shuffle bilateral structures as left/right pairs; unpaired regions stay put.
    If the number of distinct shuffles is <= n_perm, all of them are enumerated."""
    regions, hemis = np.asarray(regions), np.asarray(hemis)
    paired = [r for r in dict.fromkeys(regions)
              if {"lh", "rh"} <= set(hemis[regions == r])]
    idx = {(r, h): i for i, (r, h) in enumerate(zip(regions, hemis))}
    n_units = len(paired)
    if math.factorial(n_units) <= n_perm:
        orders = [np.array(p) for p in permutations(range(n_units))]
        exhaustive = True
    else:
        orders = [rng.permutation(n_units) for _ in range(n_perm)]
        exhaustive = False
    out = np.tile(np.arange(len(regions)), (len(orders), 1))
    for k, order in enumerate(orders):
        for dst, src in enumerate(order):
            for h in ("lh", "rh"):
                out[k, idx[(paired[dst], h)]] = idx[(paired[src], h)]
    return out, exhaustive


def naive_permutations(n, n_perm, rng):
    return np.array([rng.permutation(n) for _ in range(n_perm)])


# --- statistics -------------------------------------------------------------
def _corr_rows(A, b):
    """Pearson correlation of each row of A with vector b."""
    A = A - A.mean(1, keepdims=True)
    b = b - b.mean()
    return (A @ b) / (np.linalg.norm(A, axis=1) * np.linalg.norm(b))


def correlate(x, y, method):
    if method == "spearman":
        x, y = rankdata(x), rankdata(y)
    return float(_corr_rows(x[None, :], y)[0])


def null_correlations(x, y, perms, method):
    """Correlation of y with x permuted by each row of perms. Ranks are taken
    once, which is exact for Spearman because permuting values permutes ranks."""
    if method == "spearman":
        x, y = rankdata(x), rankdata(y)
    return _corr_rows(x[perms], y)


def perm_p(r_obs, null):
    """Phipson & Smyth (2010) style p values, counting the observed statistic."""
    n = len(null)
    greater = (1 + np.sum(null >= r_obs - 1e-12)) / (n + 1)
    two_sided = (1 + np.sum(np.abs(null - null.mean()) >= abs(r_obs - null.mean()) - 1e-12)) / (n + 1)
    return greater, two_sided


def exact_p(r_obs, null):
    """For an exhaustive null (the observed arrangement is one of its members)."""
    greater = np.mean(null >= r_obs - 1e-12)
    two_sided = np.mean(np.abs(null - null.mean()) >= abs(r_obs - null.mean()) - 1e-12)
    return greater, two_sided


def bh_fdr(p):
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    q = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(q, 1)
    return out


# --- loading ----------------------------------------------------------------
def load_ig(path):
    z = np.load(path, allow_pickle=False)
    return {"mean_abs": z["mean_abs"], "mean_signed": z["mean_signed"],
            "inputs": [str(s) for s in z["inputs"]], "hormones": [str(s) for s in z["hormones"]]}


def region_table(inputs, centroids):
    """One row per brain input: measure, region, hemi, block, and the column in the npz."""
    rows = []
    for j, name in enumerate(inputs):
        p = parse_feature(name)
        if p is None:
            continue                                        # age, etc.
        measure, region, hemi = p
        rows.append({"input": name, "col": j, "measure": measure, "region": region, "hemi": hemi})
    t = pd.DataFrame(rows)
    ctx = t[t.measure != "volume"]
    for meas, g in ctx.groupby("measure"):
        assert len(g) == 68 and not g.duplicated(["region", "hemi"]).any(), \
            f"{meas}: expected 68 unique Desikan regions, found {len(g)}"
    known = set(zip(centroids.region, centroids.hemi))
    missing = set(zip(ctx.region, ctx.hemi)) - known
    assert not missing, f"no sphere centroid for {missing}"
    return t


# --- main analysis ------------------------------------------------------------
def build_blocks(table, centroids):
    """Each block: the npz columns (in a fixed region order) and a factory for its nulls.
    Cortical blocks are ordered as the centroid file (lh then rh)."""
    order = list(zip(centroids.region, centroids.hemi))
    cols = {}
    for meas in ("thickness", "area"):
        g = table[table.measure == meas].set_index(["region", "hemi"])
        cols[meas] = g.loc[order, "col"].to_numpy()
    vol = table[table.measure == "volume"].reset_index(drop=True)
    return cols, vol


def run(ig_f, ig_m, tag, n_perm=10000, seed=42, centroids_path=CENTROIDS):
    rng = np.random.default_rng(seed)
    cent = pd.read_csv(centroids_path)
    F, M = load_ig(ig_f), load_ig(ig_m)
    assert sorted(F["inputs"]) == sorted(M["inputs"]), "female and male models have different inputs"

    tF = region_table(F["inputs"], cent)
    tM = region_table(M["inputs"], cent).set_index("input")
    # align male columns to the female table by input NAME, never by position
    tF["col_m"] = tM.loc[tF["input"], "col"].to_numpy()
    colF = dict(zip(tF.col, tF.col_m))

    cols, vol = build_blocks(tF, cent)
    lh = cent[cent.hemi == "lh"][["x", "y", "z"]].to_numpy()
    rh = cent[cent.hemi == "rh"][["x", "y", "z"]].to_numpy()

    spins = spin_permutations(lh, rh, n_perm, rng)                    # (n_perm, 68)
    homolog, exhaustive = homolog_permutations(vol.region, vol.hemi, n_perm, rng)
    naive_ctx = naive_permutations(68, n_perm, rng)
    naive_vol = naive_permutations(len(vol), n_perm, rng)

    # block -> (female cols, null perms, naive perms, null name, exhaustive?)
    blocks = {
        "cortex_thickness": (cols["thickness"], spins, naive_ctx, "spin", False),
        "cortex_area": (cols["area"], spins, naive_ctx, "spin", False),
        # one rotation moves a region's thickness AND area values together
        "cortex_all": (np.concatenate([cols["thickness"], cols["area"]]),
                       np.hstack([spins, spins + 68]),
                       np.hstack([naive_ctx, naive_ctx + 68]), "spin", False),
    }
    if len(vol):
        blocks["subcortical_cerebellar"] = (vol.col.to_numpy(), homolog, naive_vol,
                                            "homolog_permutation", exhaustive)

    shared = [h for h in F["hormones"] if h in M["hormones"]]
    skipped = [h for h in F["hormones"] + M["hormones"] if h not in shared]
    if skipped:
        print("modeled in one sex only, skipped:", sorted(set(skipped)))

    rows, fold_rows = [], []
    for h in shared:
        tf, tm = F["hormones"].index(h), M["hormones"].index(h)
        for stat in ("mean_abs", "mean_signed"):
            mapF = np.nanmean(F[stat][:, tf, :], axis=0)
            mapM = np.nanmean(M[stat][:, tm, :], axis=0)
            for block, (cF, perms, naive, null_name, exh) in blocks.items():
                x = mapF[cF]
                y = mapM[[colF[c] for c in cF]]
                for method in ("spearman", "pearson"):
                    r = correlate(x, y, method)
                    null = null_correlations(x, y, perms, method)
                    nnull = null_correlations(x, y, naive, method)
                    p_g, p_2 = (exact_p if exh else perm_p)(r, null)
                    pn_g, pn_2 = perm_p(r, nnull)
                    rows.append({
                        "tag": tag, "hormone": h, "block": block, "n_regions": len(x),
                        "ig_stat": stat, "method": method, "r_obs": r,
                        "null_type": null_name, "n_null": len(null), "null_exhaustive": exh,
                        "null_mean": null.mean(), "null_sd": null.std(ddof=1),
                        "null_q025": np.quantile(null, .025), "null_q975": np.quantile(null, .975),
                        "p_greater": p_g, "p_two_sided": p_2,
                        "p_naive_greater": pn_g, "p_naive_two_sided": pn_2,
                        "primary": stat == "mean_abs" and method == "spearman"
                                   and block != "cortex_all",
                    })
            if stat == "mean_abs":
                fold_rows += fold_similarity(F[stat][:, tf, :], M[stat][:, tm, :],
                                             blocks, colF, tag, h)

    res = pd.DataFrame(rows)
    prim = res.primary.to_numpy()
    res["q_fdr_primary"] = np.nan
    res.loc[prim, "q_fdr_primary"] = bh_fdr(res.loc[prim, "p_greater"])
    nulls = {"spin_perms": spins, "homolog_perms": homolog, "seed": seed,
             "cortex_region_order": np.array([f"{h}_{r}" for r, h in zip(cent.region, cent.hemi)]),
             "subcortical_order": np.array([f"{h}_{r}" for r, h in zip(vol.region, vol.hemi)])}
    return res, pd.DataFrame(fold_rows), nulls


def fold_similarity(AF, AM, blocks, colF, tag, hormone):
    """Mean pairwise Spearman between fold-level |IG| maps, within and across sex."""
    def mean_rho(P, Q, same):
        rs = [correlate(P[a], Q[b], "spearman")
              for a in range(len(P)) for b in range(len(Q)) if not same or a < b]
        return float(np.mean(rs)), float(np.min(rs)), float(np.max(rs)), len(rs)

    out = []
    for block, (cF, *_rest) in blocks.items():
        PF = AF[:, cF]
        PM = AM[:, [colF[c] for c in cF]]
        wF, wM, x = mean_rho(PF, PF, True), mean_rho(PM, PM, True), mean_rho(PF, PM, False)
        ratio = x[0] / np.sqrt(wF[0] * wM[0]) if wF[0] > 0 and wM[0] > 0 else np.nan
        for kind, v in (("within_F", wF), ("within_M", wM), ("cross_sex", x)):
            out.append({"tag": tag, "hormone": hormone, "block": block, "comparison": kind,
                        "mean_spearman": v[0], "min_spearman": v[1], "max_spearman": v[2],
                        "n_pairs": v[3],
                        "cross_over_sqrt_within": ratio if kind == "cross_sex" else np.nan})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ig-f", required=True, help="female ig_{tag}.npz from run_ig.py")
    ap.add_argument("--ig-m", required=True, help="male ig_{tag}.npz from run_ig.py")
    ap.add_argument("--tag", required=True, help="label for the output files, e.g. noage_icv")
    ap.add_argument("--out", default="spin_output")
    ap.add_argument("--n-perm", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--centroids", default=str(CENTROIDS))
    a = ap.parse_args(argv)

    res, folds, nulls = run(a.ig_f, a.ig_m, a.tag, a.n_perm, a.seed, a.centroids)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / f"spin_similarity_{a.tag}.csv", index=False, float_format="%.5g")
    folds.to_csv(out / f"fold_similarity_{a.tag}.csv", index=False, float_format="%.5g")
    np.savez_compressed(out / f"spin_nulls_{a.tag}.npz", **nulls)
    cols = ["hormone", "block", "n_regions", "r_obs", "null_mean", "p_greater",
            "p_naive_greater", "q_fdr_primary"]
    print(res.loc[res.primary, cols].to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    main()
