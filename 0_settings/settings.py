r"""
settings.py  --  the ONE place for the shared settings of op_pipeline
=====================================================================
Edit the values below, save, and run the scripts.  Nothing else to change.

Paths:  either a full path, or a path relative to this op_pipeline folder.
        Write Windows paths with /  ("C:/Users/...")  or as a raw string  (r"C:\Users\...").
"""

# =====================================================================
# GENERAL  (used by every section)
# =====================================================================
CR_TYPE = 2                 # LAMMPS atom type of Cr
RCUT = 4.2                  # Cr-Cr neighbour cutoff in Angstrom.
                            # If you change it, rerun sections 1, 2 and 3.
NUMBER_FORMAT = "fortran"   # order-parameter CSV files:
                            #   "fortran" = 5 significant digits, exactly like crcrop.f90
                            #   "full"    = all 17 digits


# =====================================================================
# SECTION 1: reference simulations
# ---------------------------------------------------------------------
#   one entry per phase:   "name": {"trajectory": path, "frames": selection}
#   * "name" becomes the 'Class' label in combined.csv
#   * the phases are stacked in the order written here
#   * frames: "all" | "last N" | "first N" | "range A B" | "range A B step"
#             (1-based frame numbers in the dump file)
#   After the 900 K reruns, point the paths to the new 3_nvt / 3_npt files.
# =====================================================================
REFERENCES = {
    "chain": {
        "trajectory": "C:/Users/Time Machine/Desktop/new_classification/reference_simulations/chain/3_nvt.lammpstrj",
        "frames": "last 500",
    },
    "connected_chains": {
        "trajectory": "C:/Users/Time Machine/Desktop/new_classification/reference_simulations/connected_chain_3/3_nvt.lammpstrj",
        "frames": "last 500",
    },
    "sheet": {
        "trajectory": "C:/Users/Time Machine/Desktop/new_classification/reference_simulations/sheet/3_npt.lammpstrj",
        "frames": "last 500",
    },
}


# =====================================================================
# SECTION 2: classification (UMAP + GMM + XGBoost)
# =====================================================================
INIT_K = 6          # GMM components to fit (elbow of artifacts/aic-bic.png)
K_FINAL = "auto"    # clusters kept after entropy merging:
                    #   "auto" = the largest number of clusters that do not overlap at all
                    #            (normalised entropy still below ENTROPY_TOL)
                    #   or a number, e.g. 3
ENTROPY_TOL = 0.001


# =====================================================================
# SECTION 3: testing (colour new trajectories)
# =====================================================================
MODEL = "2_classification/output/XgbCrCr_3class_3feat_bundle.pkl"   # a *_bundle.pkl

# What each model cluster means.  Check 2_classification/output/cluster_composition.csv
# after every re-training: the numbering can change.
# Allowed roles: "chain_segment", "sheet", "junction"
CLUSTER_ROLES = {
    "c0": "chain_segment",
    "c1": "sheet",
    "c2": "junction",
}

TEST_FRAMES = "all"   # frames to analyse in a new trajectory (same choices as above)
GAS_ONSET = True      # label frames before nucleation as gas ('unstructured')
