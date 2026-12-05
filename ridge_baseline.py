"""Ridge and covariate baselines on the DNN's folds, with family bootstrap CIs."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from model import grouped_train_val_test_split

OUT_DIR = Path("/home/kbottenh/dnn_hormones/baseline_output_mw_log")
CV_DIR = "cv_output_mw_log_{sex}"        # DNN results (run from code folder)
CROSSWALK = "/home/kbottenh/dnn_hormones/data/feature_crosswalk.csv"

AGE, SITE = "ab_g_dyn__visit_age", "ab_g_dyn__design_site"
H = {"F": ["filtered_dhea", "filtered_ert", "filtered_hse"],
     "M": ["filtered_dhea", "filtered_ert"]}      # already ln-transformed
ALPHAS = np.logspace(-1, 5, 25)


def ridge_oof(X, Y, groups):
    oof = np.full(Y.shape, np.nan)
    for _, tr, val, test in grouped_train_val_test_split(groups, seed=42):
        sc = StandardScaler().fit(X[tr])
        a, b, c = (sc.transform(X[i]) for i in (tr, val, test))
        for j in range(Y.shape[1]):
            yt, yv = Y[tr, j], Y[val, j]
            kt, kv = ~np.isnan(yt), ~np.isnan(yv)
            fits = [Ridge(alpha=al).fit(a[kt], yt[kt]) for al in ALPHAS]
            best = min(fits, key=lambda m: np.mean((m.predict(b[kv]) - yv[kv])**2))
            oof[test, j] = best.predict(c)
    return oof


def scores(t, p):
    return np.array([np.corrcoef(t, p)[0, 1],
                     1 - np.sum((t - p)**2) / np.sum((t - t.mean())**2)])


def bootstrap(y, p, refs, fam, n=1000):
    """95% CIs for r, R2, and R2 differences (model minus each reference)."""
    rng = np.random.default_rng(0)
    rows = list(pd.Series(np.arange(len(y))).groupby(fam).indices.values())
    out = []
    for _ in range(n):
        i = np.concatenate([rows[k] for k in rng.integers(0, len(rows), len(rows))])
        s = scores(y[i], p[i])
        out.append([*s, *(s[1] - scores(y[i], ref[i])[1] for ref in refs)])
    return np.percentile(out, [2.5, 97.5], axis=0)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    features = pd.read_csv(CROSSWALK)["new"].tolist()

    results = []
    for sex, hormones in H.items():
        cv = Path(CV_DIR.format(sex=sex))
        d = pd.read_pickle(cv / "dset_used.pkl")     # same rows as the DNN
        assert d[[AGE, SITE]].notna().all().all(), "missing age or site"

        brain = d[features].to_numpy(float)
        age = d[[AGE]].to_numpy(float)
        site = pd.get_dummies(d[SITE].astype(str)).to_numpy(float)
        Y, fam = d[hormones].to_numpy(float), d["family_id"].to_numpy()

        preds = {"dnn": np.load(cv / "oof_predictions.npy")}
        for name, X in {"ridge_brain": brain,
                        "age": age,
                        "brain_age": np.hstack([brain, age]),
                        "age_site": np.hstack([age, site]),
                        "brain_age_site": np.hstack([brain, age, site])}.items():
            preds[name] = ridge_oof(X, Y, fam)
        np.savez(OUT_DIR / f"baseline_oof_{sex}.npz", **preds)

        for j, h in enumerate(hormones):
            ok = ~np.isnan(Y[:, j])
            for name, p in preds.items():
                # covariate-only comparison: with site only if the model has site
                cov = "age_site" if name == "brain_age_site" else "age"
                refs = [preds["dnn"][ok, j], preds[cov][ok, j]]
                r, r2 = scores(Y[ok, j], p[ok, j])
                lo, hi = bootstrap(Y[ok, j], p[ok, j], refs, fam[ok])
                results.append(dict(
                    sex=sex, hormone=h, model=name, n=int(ok.sum()),
                    r=r, r_lo=lo[0], r_hi=hi[0],
                    r2=r2, r2_lo=lo[1], r2_hi=hi[1],
                    dr2_vs_dnn_lo=lo[2], dr2_vs_dnn_hi=hi[2],
                    cov_ref=cov, dr2_vs_cov_lo=lo[3], dr2_vs_cov_hi=hi[3]))

    out = pd.DataFrame(results)
    out.to_csv(OUT_DIR / "baseline_results.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()