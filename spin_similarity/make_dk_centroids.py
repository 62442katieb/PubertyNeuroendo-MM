"""
Build the Desikan-Killiany parcel centroids on the fsaverage5 sphere that
spin_similarity.py uses. Run once; the output CSV is committed next to it.

Source files (FreeSurfer fsaverage5 sphere and aparc annotation, as shipped by
the ENIGMA Toolbox, BSD-3; Lariviere et al. 2021, Nat Methods 18:698-700):
  enigmatoolbox/datasets/surfaces/fsa5_sphere_{lh,rh}.gii
  enigmatoolbox/permutation_testing/annot/fsa5_{lh,rh}_aparc.annot
If FreeSurfer is installed you can instead point this at
$FREESURFER_HOME/subjects/fsaverage5/surf/?h.sphere and label/?h.aparc.annot.

Centroid = mean of the parcel's vertex coordinates, projected back onto the
unit sphere (the standard choice; Alexander-Bloch et al. 2018; Vasa et al. 2018).

Usage:
    python make_dk_centroids.py SPHERE_LH SPHERE_RH ANNOT_LH ANNOT_RH OUT.csv
"""
import sys

import nibabel as nb
import numpy as np
import pandas as pd

SKIP = {"unknown", "corpuscallosum", "medialwall"}


def read_sphere(path):
    if path.endswith(".gii"):
        return nb.load(path).darrays[0].data.astype(float)
    return nb.freesurfer.read_geometry(path)[0].astype(float)


def centroids(sphere, annot, hemi):
    labels, _, names = nb.freesurfer.read_annot(annot)
    names = [n.decode() for n in names]
    assert len(labels) == len(sphere), "annotation and sphere have different vertex counts"
    rows = []
    for i, name in enumerate(names):
        if name in SKIP:
            continue
        xyz = sphere[labels == i].mean(0)
        assert np.isfinite(xyz).all(), f"{hemi} {name} has no vertices"
        xyz /= np.linalg.norm(xyz)
        rows.append({"hemi": hemi, "region": name, "x": xyz[0], "y": xyz[1], "z": xyz[2]})
    return rows


if __name__ == "__main__":
    s_lh, s_rh, a_lh, a_rh, out = sys.argv[1:6]
    df = pd.DataFrame(centroids(read_sphere(s_lh), a_lh, "lh")
                      + centroids(read_sphere(s_rh), a_rh, "rh"))
    assert len(df) == 68, len(df)
    df.to_csv(out, index=False, float_format="%.6f")
    print(df.groupby("hemi").size())
