# Female vs. male IG map similarity (spin test)

**Question:** are the female and male integrated-gradients (IG) maps for the same
hormone more similar than expected by chance, once spatial autocorrelation is
accounted for?

**What this does NOT test:** whether the maps *differ* by sex. A significant
result means "more similar than chance"; a null result is not evidence of a sex
difference. The models were fit separately per sex, and the IG values are in
each sex's own z-scored units (Spearman is scale-free, so this does not matter
for the primary statistic).

## Run (on the HPC, after `run_ig.py`)

```bash
source setup.sh
python run_ig.py noage_icv              # if not already done
python spin_similarity/spin_similarity.py \
    --ig-f cv_output_mw_log_noage_icv_F/ig_noage_icv.npz \
    --ig-m cv_output_mw_log_noage_icv_M/ig_noage_icv.npz \
    --tag noage_icv --out spin_output --n-perm 10000 --seed 42
```

Repeat with other tags (`noage`, `age_icv`, `age`) for sensitivity analyses.
Non-brain inputs (age) are ignored. Runtime is seconds; needs numpy, scipy,
pandas (no netneurotools/neuromaps). Tests: `python -m pytest -q test_spin_similarity.py`.

## Design

| Block | Regions | Null |
|---|---|---|
| `cortex_thickness` | 68 Desikan-Killiany | Spin (Alexander-Bloch 2018), Hungarian reassignment (Váša 2018) |
| `cortex_area` | 68 | Same spins |
| `cortex_all` | 136 (thickness + area) | Same rotation moves a region's thickness and area together |
| `subcortical_cerebellar` | 19 aseg volumes | Homolog-preserving permutation (see below) |

* **Maps:** fold-averaged mean |IG| (primary) and mean signed IG (secondary),
  per hormone modeled in both sexes (DHEA, testosterone; estradiol skipped).
* **Statistic:** Spearman's rho (primary), Pearson (secondary).
* **Spins:** fsaverage5 Desikan centroids (`dk_fsa5_sphere_centroids.csv`, built by
  `make_dk_centroids.py` from the ENIGMA Toolbox's fsaverage5 sphere and aparc
  annotation). Random rotations of the left hemisphere; the right hemisphere gets
  the mirrored rotation. The female map is spun, the male map is fixed.
* **Subcortex/cerebellum:** volumes can't be spun. With only 19 regions,
  variogram-matched (Burt 2020) or Moran spectral nulls are poorly estimated, so
  the 9 bilateral structures are shuffled as left/right *pairs* (same shuffle in
  both hemispheres); the brainstem stays in place. This preserves the strong
  left/right homolog similarity in IG maps and is more conservative than a naive
  shuffle (`p_naive_*` columns report the naive version for transparency). With
  9 exchangeable units, power is low: treat this block as descriptive.
* **p values:** one-sided "more similar than chance" (`p_greater`, the
  pre-specified test) and two-sided, as (1 + #null ≥ obs) / (N + 1).
* **Multiple comparisons:** BH-FDR across the 6 primary tests
  (2 hormones × thickness/area/subcortical; |IG|, Spearman). `cortex_all`,
  Pearson, and signed IG are secondary and uncorrected.

## Outputs

* `spin_similarity_{tag}.csv`: one row per hormone × block × IG statistic × correlation.
  Columns: `r_obs`, null mean/SD/2.5%/97.5%, `p_greater`, `p_two_sided`,
  `p_naive_greater`, `p_naive_two_sided`, `primary`, `q_fdr_primary`.
* `fold_similarity_{tag}.csv`: mean pairwise Spearman of fold-level |IG| maps
  within F (10 pairs), within M (10), and across sex (25), plus
  `cross_over_sqrt_within` = cross / sqrt(within_F × within_M). Within-sex folds
  share most training participants, so within-sex stability is inflated and this
  ratio is conservative (biased low). Descriptive only.
* `spin_nulls_{tag}.npz`: the spin and homolog permutation indices (reproducibility).

## Validation (synthetic)

`test_spin_similarity.py` checks that spins are hemisphere-preserving
permutations, that an identity rotation gives the identity, that spins keep
neighbouring regions together, that homolog shuffles move L/R pairs together,
that the fast Spearman matches scipy, that BH matches statsmodels, that
male inputs are aligned to female inputs by name, and end to end on synthetic
`ig_*.npz` files. In 200 simulations of two *independent* smooth maps, the
one-sided false-positive rate at α = .05 was **.06 for the spin test vs. .40 for
naive permutation**, which is exactly why the spin is needed.

## Caveats to state in the paper

1. Similarity can reflect shared feature properties that are not hormone
   specific (for example, regions whose morphology changes most with age in
   both sexes). The summary already notes that the three hormones get
   near-identical IG rankings within a sex, so similarity across sexes likely
   reflects a shared maturation axis.
2. Puberty timing differs by sex; similar maps across sexes at different
   pubertal stages are not "the same effect".
3. Region labels depend on the Desikan code crosswalk in
   `smri_data_wrangling.py` (e.g. `pcc` = pericalcarine, `pcg` = posterior
   cingulate). Verify those codes against the ABCD 7.0 data dictionary; an error
   there would misplace regions for the spin.
4. Centroids are on fsaverage5, a standard approximation for parcel-level spins.

## References

* Alexander-Bloch et al. (2018) NeuroImage 178:540-551.
* Váša et al. (2018) Cerebral Cortex 28:281-294.
* Markello & Mišić (2021) NeuroImage 236:118052.
* Burt et al. (2020) NeuroImage 220:117038.
* Larivière et al. (2021) Nature Methods 18:698-700 (ENIGMA Toolbox; source of the fsaverage5 files).
* Phipson & Smyth (2010) Stat Appl Genet Mol Biol 9:39.
