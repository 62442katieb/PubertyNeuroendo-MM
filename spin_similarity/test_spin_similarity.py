"""Unit tests on synthetic data. Run: python -m pytest -q test_spin_similarity.py"""
import numpy as np
import pandas as pd
import pytest

import spin_similarity as ss

CENT = pd.read_csv(ss.CENTROIDS)
LH = CENT[CENT.hemi == "lh"][["x", "y", "z"]].to_numpy()
RH = CENT[CENT.hemi == "rh"][["x", "y", "z"]].to_numpy()
DSK_CODES = list(ss.DSK_NEW)              # 34, in ABCD order
ASEG = ["cbc", "th", "cd", "pt", "pl", "hc", "ag", "ab", "vdc"]


def feature_names(with_age=False):
    names = [f"mr_y_smri__area__dsk__{c}__{h}_sum" for h in ("lh", "rh") for c in DSK_CODES]
    names += [f"mr_y_smri__thk__dsk__{c}__{h}_mean" for h in ("lh", "rh") for c in DSK_CODES]
    names += [f"mr_y_smri__vol__aseg__{c}__{h}_sum" for h in ("lh", "rh") for c in ASEG]
    names.insert(140, "mr_y_smri__vol__aseg__bs_sum")
    return names + (["ab_g_dyn__visit_age"] if with_age else [])


def smooth_map(rng, kappa=4.0):
    """A spatially smooth field on the sphere: a von Mises-Fisher bump at a random
    direction, mirrored across hemispheres so homologs are similar (as in real data)."""
    u = rng.standard_normal(3); u /= np.linalg.norm(u)
    f = lambda c: np.exp(kappa * c @ u)
    mirror = np.diag([-1.0, 1.0, 1.0])
    return np.concatenate([f(LH), f(RH @ mirror)])     # 68, centroid order


def cortex_vector_to_inputs(names, area, thick, vol):
    """Place centroid-ordered 68-vectors into input order."""
    order = {(r, h): i for i, (r, h) in enumerate(zip(CENT.region, CENT.hemi))}
    out = np.zeros(len(names))
    vi = 0
    for j, n in enumerate(names):
        p = ss.parse_feature(n)
        if p is None:
            out[j] = 0.01
        elif p[0] == "area":
            out[j] = area[order[(p[1], p[2])]]
        elif p[0] == "thickness":
            out[j] = thick[order[(p[1], p[2])]]
        else:
            out[j] = vol[vi]; vi += 1
    return out


def write_npz(path, names, hormones, maps, rng, n_folds=5, noise=0.05):
    """maps: hormone -> input-ordered vector. Folds = map + noise."""
    A = np.stack([np.stack([np.abs(maps[h] + noise * rng.standard_normal(len(names)))
                            for h in hormones]) for _ in range(n_folds)])
    S = A * rng.choice([-1, 1], size=A.shape) * 0.1
    np.savez(path, mean_abs=A, mean_signed=S, inputs=np.array(names), hormones=np.array(hormones))


# --- parsing ---------------------------------------------------------------
def test_parse_all_155_new_names_and_skip_age():
    names = feature_names(with_age=True)
    parsed = [ss.parse_feature(n) for n in names]
    assert parsed[-1] is None
    assert sum(p is not None for p in parsed) == 155
    t = ss.region_table(names, CENT)
    assert (t.measure.value_counts() == pd.Series({"area": 68, "thickness": 68, "volume": 19})).all()


def test_parse_old_names_from_repo():
    txt = open(ss.HERE / "test_old_names.txt").read().split()
    t = ss.region_table(txt, CENT)
    assert len(t) == 155
    assert ss.parse_feature("smri_vol_scs_aal") == ("volume", "accumbens", "lh")
    assert ss.parse_feature("smri_thick_cdk_pericclh") == ("thickness", "pericalcarine", "lh")


# --- null generators ----------------------------------------------------------
def test_spins_are_hemisphere_preserving_permutations():
    P = ss.spin_permutations(LH, RH, 200, np.random.default_rng(0))
    assert P.shape == (200, 68)
    for row in P:
        assert sorted(row[:34]) == list(range(34))
        assert sorted(row[34:]) == list(range(34, 68))
    assert (P != np.arange(68)).any(1).mean() > 0.95      # almost never the identity


def test_identity_rotation_gives_identity():
    class R:  # fake rng whose rotation is the identity
        def standard_normal(self, shape):
            return np.eye(3)
    P = ss.spin_permutations(LH, RH, 1, R())
    assert (P[0] == np.arange(68)).all()


def test_spin_keeps_neighbors_together():
    """Spatial structure survives a spin: regions near each other stay near."""
    rng = np.random.default_rng(1)
    P = ss.spin_permutations(LH, RH, 300, rng)
    D = np.linalg.norm(LH[:, None] - LH[None], axis=-1)
    near = D < np.quantile(D[D > 0], 0.1)
    np.fill_diagonal(near, False)
    i, j = np.where(near)
    d_spin = np.mean([D[row[i], row[j]].mean() for row in P[:, :34]])
    d_naive = np.mean([D[p[i], p[j]].mean() for p in (rng.permutation(34) for _ in range(300))])
    assert d_spin < 0.6 * d_naive


def test_homolog_permutations_move_pairs_together():
    regions = ["a", "b", "c", "bs", "a", "b", "c"]
    hemis = ["lh", "lh", "lh", "bilateral", "rh", "rh", "rh"]
    P, exhaustive = ss.homolog_permutations(regions, hemis, 100, np.random.default_rng(0))
    assert exhaustive and len(P) == 6                     # 3! enumerated
    for row in P:
        assert row[3] == 3                                # brainstem fixed
        lh_src = [regions[k] for k in row[:3]]
        rh_src = [regions[k] for k in row[4:]]
        assert lh_src == rh_src                           # same shuffle both sides
        assert all(hemis[k] == "lh" for k in row[:3])


# --- statistics -------------------------------------------------------------
def test_null_spearman_matches_scipy():
    from scipy.stats import spearmanr
    rng = np.random.default_rng(2)
    x, y = rng.random(68), rng.random(68)
    P = np.array([rng.permutation(68) for _ in range(20)])
    got = ss.null_correlations(x, y, P, "spearman")
    want = [spearmanr(x[p], y)[0] for p in P]
    assert np.allclose(got, want)


def test_bh_fdr():
    from statsmodels.stats.multitest import multipletests
    p = np.array([0.001, 0.02, 0.03, 0.5, 0.04, 0.2])
    assert np.allclose(ss.bh_fdr(p), multipletests(p, method="fdr_bh")[1])


def test_spin_controls_false_positives_where_naive_does_not():
    """Two INDEPENDENT smooth maps: naive permutation is anticonservative, spin is not."""
    rng = np.random.default_rng(3)
    P = ss.spin_permutations(LH, RH, 500, rng)
    N = np.array([rng.permutation(68) for _ in range(500)])
    hits_spin = hits_naive = 0
    n_sim = 200
    for _ in range(n_sim):
        x, y = smooth_map(rng), smooth_map(rng)
        r = ss.correlate(x, y, "spearman")
        hits_spin += ss.perm_p(r, ss.null_correlations(x, y, P, "spearman"))[0] < 0.05
        hits_naive += ss.perm_p(r, ss.null_correlations(x, y, N, "spearman"))[0] < 0.05
    fpr_spin, fpr_naive = hits_spin / n_sim, hits_naive / n_sim
    print(f"one-sided FPR at .05: spin {fpr_spin:.3f}, naive {fpr_naive:.3f}")
    assert fpr_spin <= 0.09                     # nominal .05, binomial slack for 200 sims
    assert fpr_naive > 2 * fpr_spin


# --- end to end ---------------------------------------------------------------
@pytest.fixture
def synthetic_npz(tmp_path):
    rng = np.random.default_rng(4)
    names = feature_names()
    shared = {"area": smooth_map(rng), "thick": smooth_map(rng)}
    vol = rng.random(19)
    mapsF, mapsM = {}, {}
    for h in ("filtered_dhea", "filtered_ert", "filtered_hse"):
        mapsF[h] = cortex_vector_to_inputs(names, shared["area"], shared["thick"], vol)
    # males: DHEA shares the female pattern; testosterone is an unrelated smooth map
    mapsM["filtered_dhea"] = cortex_vector_to_inputs(names, shared["area"], shared["thick"], vol)
    mapsM["filtered_ert"] = cortex_vector_to_inputs(names, smooth_map(rng), smooth_map(rng),
                                                    rng.random(19))
    write_npz(tmp_path / "F.npz", names, list(mapsF), mapsF, rng)
    # male inputs in a different order: alignment must be by name
    perm = rng.permutation(len(names))
    namesM = [names[i] for i in perm]
    mapsM = {h: v[perm] for h, v in mapsM.items()}
    write_npz(tmp_path / "M.npz", namesM, list(mapsM), mapsM, rng)
    return tmp_path


def test_end_to_end(synthetic_npz, capsys):
    d = synthetic_npz
    ss.main(["--ig-f", str(d / "F.npz"), "--ig-m", str(d / "M.npz"), "--tag", "syn",
             "--out", str(d / "out"), "--n-perm", "1000", "--seed", "1"])
    res = pd.read_csv(d / "out" / "spin_similarity_syn.csv")
    folds = pd.read_csv(d / "out" / "fold_similarity_syn.csv")
    assert (d / "out" / "spin_nulls_syn.npz").exists()

    assert set(res.hormone) == {"filtered_dhea", "filtered_ert"}      # hse skipped
    assert set(res.block) == {"cortex_thickness", "cortex_area", "cortex_all",
                              "subcortical_cerebellar"}
    assert len(res) == 2 * 2 * 4 * 2
    prim = res[res.primary]
    assert len(prim) == 6 and prim.q_fdr_primary.notna().all()

    dhea = prim[prim.hormone == "filtered_dhea"].set_index("block")
    # same underlying map -> near-perfect correlation, significant against the spin
    assert (dhea.r_obs > 0.9).all()
    assert (dhea.loc[["cortex_thickness", "cortex_area"], "p_greater"] < 0.01).all()

    # every null has spread and the spin null is centered near zero
    assert (res.null_sd > 0).all()
    assert (res.null_mean[res.null_type == "spin"].abs() < 0.1).all()

    # fold table
    x = folds[(folds.comparison == "cross_sex") & (folds.hormone == "filtered_dhea")]
    assert (x.cross_over_sqrt_within > 0.8).all()
    assert (folds.n_pairs[folds.comparison == "within_F"] == 10).all()
    assert (folds.n_pairs[folds.comparison == "cross_sex"] == 25).all()


def test_mismatched_inputs_raise(tmp_path):
    rng = np.random.default_rng(5)
    names = feature_names()
    m = {"filtered_dhea": rng.random(len(names))}
    write_npz(tmp_path / "F.npz", names, ["filtered_dhea"], m, rng)
    write_npz(tmp_path / "M.npz", names[:-1] + ["something_else"], ["filtered_dhea"], m, rng)
    with pytest.raises(AssertionError, match="different inputs"):
        ss.run(tmp_path / "F.npz", tmp_path / "M.npz", "x", n_perm=10)
