"""
Registry entries for the native Python algorithms.

Kept in its own module and pulled into registry.py with a single import, so
adding this set touches one line of the shared registry. Four of these
(PIDC, PUC, PLSNET, NONLINEARODES) supersede the old container-only entries:
same algorithm, now runnable in-process.
"""
from __future__ import annotations

from ...params import ParamSpec
from ...registry import (ALGORITHMS, AlgorithmSpec, DataRequirement,
                         Orientation, Runtime)

_SCRIPT = "python/native.py"


def _native(name, family, requires, prefix, params, library, notes):
    """Register (or replace) a native algorithm."""
    ALGORITHMS[name] = AlgorithmSpec(
        name=name,
        runtime=Runtime.PYTHON,
        script=_SCRIPT,
        library=library,
        install="included - native Python",
        orientation=Orientation.SAMPLES_ROWS,
        family=family,
        extra_args=[name],
        requires=requires,
        param_prefix=prefix,
        params=params,
        vendored=False,
        notes=notes,
    )


_SS = DataRequirement.STEADY_STATE
_TS = DataRequirement.TIME_SERIES

_JOBS = ParamSpec("n_jobs", -1, int, help="Parallel workers; -1 = all cores.")
_SEED = ParamSpec("seed", 777, int, help="Random seed.")

# --- co-expression -----------------------------------------------------------
_native("PEARSON", "correlation", _SS, "pearson", {
    "method": ParamSpec("method", "pearson", str, choices=["pearson", "spearman"]),
}, "numpy", "Absolute correlation. The baseline every comparison needs.")

_native("WGCNA", "correlation", _SS, "wgcna", {
    "beta": ParamSpec("beta", 0, int, minimum=0,
                      help="Soft-threshold power; 0 = pick automatically "
                           "(WGCNA pickSoftThreshold rule)."),
    "network_type": ParamSpec("network_type", "unsigned", str,
                              choices=["unsigned", "signed"]),
    "rsquared_cut": ParamSpec("rsquared_cut", 0.85, float, minimum=0.0, maximum=1.0),
}, "numpy (WGCNA adjacency + TOM)",
   "Topological overlap of the soft-thresholded co-expression network.")

# --- conditional dependence --------------------------------------------------
_native("GLASSO", "partial_correlation", _SS, "glasso", {
    "n_alphas": ParamSpec("n_alphas", 12, int, minimum=2),
    "alpha_min_ratio": ParamSpec("alpha_min_ratio", 0.05, float,
                                 minimum=1e-4, maximum=1.0),
    "max_iter": ParamSpec("max_iter", 200, int, minimum=10),
}, "scikit-learn", "Graphical lasso partial correlations integrated over the "
                   "penalty path, so every pair gets a continuous score.")

# --- regression --------------------------------------------------------------
_native("ELASTICNET", "regression", _SS, "elasticnet", {
    "l1_ratio": ParamSpec("l1_ratio", 0.5, float, minimum=0.0, maximum=1.0),
    "n_alphas": ParamSpec("n_alphas", 50, int, minimum=2),
    "eps": ParamSpec("eps", 1e-3, float, minimum=1e-6, maximum=0.5),
    "n_jobs": _JOBS,
}, "scikit-learn", "Per-target elastic net, mean |coefficient| over the path.")

_native("PLSNET", "regression", _SS, "plsnet", {
    "n_components": ParamSpec("n_components", 5, int, minimum=1),
    "n_iter": ParamSpec("n_iter", 1000, int, minimum=1,
                        help="Bootstrap rounds (reference: 1000)."),
    "seed": _SEED, "n_jobs": _JOBS,
}, "numpy (SIMPLS)", "Port of the reference MATLAB: bootstrap SIMPLS VIP + "
                     "variance refinement. Previously container-only.")

_native("NONLINEARODES", "tree_ensemble", _SS, "nonlinearodes", {
    "n_estimators": ParamSpec("n_estimators", 0, int, minimum=0,
                              help="0 = GENECI rule round(10 n / log10 n)."),
    "max_depth": ParamSpec("max_depth", 5, int, minimum=1),
    "learning_rate": ParamSpec("learning_rate", 0.1, float, minimum=1e-4, maximum=1.0,
                               help="0.1 = xgboost 0.82 default, as GENECI pinned."),
    "tree_method": ParamSpec("tree_method", "exact", str,
                             choices=["exact", "approx", "hist"]),
    "seed": _SEED, "n_jobs": _JOBS,
}, "xgboost if installed, else scikit-learn",
   "Boosted-tree split-count importance, as GENECI ran it (no ODE fitting). "
   "Output orientation corrected relative to GENECI. Previously container-only.")

# --- information decomposition ----------------------------------------------
_PID = {
    "discretizer": ParamSpec("discretizer", "uniform_count", str,
                             choices=["uniform_count", "bayesian_blocks"],
                             help="uniform_count (equal-frequency bins) is the "
                                  "default; bayesian_blocks is NetworkInference.jl's "
                                  "default, see information.py for why it was not kept."),
    "n_bins": ParamSpec("n_bins", 0, int, minimum=0,
                        help="uniform_count only; 0 = N^(1/3)."),
}
_native("PIDC", "information_decomposition", _SS, "pidc", dict(_PID),
        "numpy (Williams-Beer PID)",
        "PUC in per-gene CDF context (Williams-Beer PID). "
        "Previously container-only (Julia).")
_native("PUC", "information_decomposition", _SS, "pidc", dict(_PID),
        "numpy (Williams-Beer PID)",
        "Proportional unique contribution. Shares the pidc_ parameters. "
        "Previously container-only (Julia).")

# --- conditional mutual information (path consistency) ------------------------
_CMI = {
    "lamda": ParamSpec("lamda", 0.03, float, minimum=0.0,
                       help="Dependence threshold (authors' default 0.03)."),
    "order0": ParamSpec("order0", 0, int, minimum=0,
                        help="Highest conditioning order; 0 = round(100 / genes + 1) as in the authors' code."),
    "max_subsets": ParamSpec("max_subsets", 5000, int, minimum=1,
                             help="Conditioning subsets per edge at order >= 2."),
    "exact_below": ParamSpec("exact_below", 2000, int, minimum=0,
                             help="Up to this many genes: the authors' exact sequential loop; "
                                  "above: vectorised PC-stable blocks."),
}
_native("PCACMI", "conditional_mutual_information", _SS, "pcacmi", dict(_CMI), "numpy",
        "PCA-CMI (Zhang et al. 2012): path-consistency algorithm on Gaussian conditional "
        "mutual information. Port of the authors' MATLAB; identical scores. "
        "Previously container-only (MATLAB). Takes infer(regulators=...).")
_native("CMI2NI", "conditional_mutual_information", _SS, "cmi2ni", dict(_CMI), "numpy",
        "CMI2NI (Zhang et al. 2015): PCA-CMI with conditional mutual inclusive "
        "information. Port of the authors' MATLAB; identical scores. "
        "Previously container-only (MATLAB). Takes infer(regulators=...).")

_native("NARROMI", "mutual_information", _SS, "narromi", {
    "lamda": ParamSpec("lamda", 1.0, float, minimum=0.0, help="L1 penalty of the recursive optimisation."),
    "alpha": ParamSpec("alpha", 0.05, float, minimum=0.0, help="MI filter before optimisation."),
    "beta": ParamSpec("beta", 0.05, float, minimum=0.0, help="Coefficient cut in the recursive optimisation."),
    "t": ParamSpec("t", 0.6, float, minimum=0.0, maximum=1.0, help="Weight of the optimisation score vs MI."),
    "significance": ParamSpec("significance", 0.0, float, minimum=0.0, maximum=1.0,
                              help="0 = full ranking; 0.05 = GENECI's significance cut."),
    "n_jobs": _JOBS,
}, "numpy + scipy (HiGHS LP)",
   "NARROMI (Zhang et al. 2013): MI filter, then recursive L1 optimisation (LP); "
   "strength = 0.6 |coefficient| + 0.4 MI. Port of the authors' MATLAB. "
   "Previously container-only (MATLAB). Takes infer(regulators=...).")

_native("RTPSTAR", "tree_ensemble", _SS, "rtpstar", {
    "iterations": ParamSpec("iterations", 10, int, minimum=1, help="Rounds of random clustering; weight = share of rounds."),
    "n_trees": ParamSpec("n_trees", 1000, int, minimum=10, help="Trees per random forest (TuxNet: 10000)."),
    "connect_hubs": ParamSpec("connect_hubs", True, bool, help="Link the cluster hubs with one more GENIE3 run."),
    "seed": ParamSpec("seed", 1, int, help="Random seed."),
    "n_jobs": _JOBS,
}, "scikit-learn",
   "RTP-STAR from TuxNet (Clark et al.; Spurney et al. 2020): k-means clusters (silhouette), "
   "GENIE3 random forest inside each cluster with its regulators, strongest edges kept, "
   "cluster hubs linked; repeated, weight = share of rounds. Port of the MATLAB. "
   "Scores only same-cluster and hub pairs. Takes infer(regulators=...).")

# --- time series ---------------------------------------------------------------
_native("SINCERITIES", "dynamic_regression", _TS, "sincerities", {
    "normalize_dt": ParamSpec("normalize_dt", True, bool),
    "n_lambdas": ParamSpec("n_lambdas", 20, int, minimum=2),
    "n_jobs": _JOBS,
}, "scipy", "KS distribution shifts between time points + non-negative ridge. "
            "Samples at the same time point across experiments act as the cells.")

_native("SCODE", "ode", _TS, "scode", {
    "n_latent": ParamSpec("n_latent", 4, int, minimum=1),
    "n_iter": ParamSpec("n_iter", 100, int, minimum=1),
    "n_runs": ParamSpec("n_runs", 20, int, minimum=1),
    "b_min": ParamSpec("b_min", -10.0, float),
    "b_max": ParamSpec("b_max", 2.0, float),
    "seed": _SEED,
}, "numpy", "Linear ODE through a latent trajectory, averaged over runs.")


# --- knockout experiments ----------------------------------------------------
_native("PORTIA", "precision_matrix", _SS, "portia", {
    "method": ParamSpec("method", "fast", str, choices=["fast", "no-transform"],
                        help="fast = Box-Cox power transform (the paper's PORTIA)."),
    "lambda1": ParamSpec("lambda1", 0.8, float, minimum=0.0, maximum=1.0,
                         help="Covariance shrinkage (paper: 0.8)."),
    "normalize": ParamSpec("normalize", True, bool),
}, "portia-grn", "Robust precision-matrix estimation (Passemiers et al. 2022). "
                 "Uses knockout experiments when infer(knockouts=...) is given; "
                 "runs on expression alone otherwise.")

_native("KO_ZSCORE", "perturbation", DataRequirement.KNOCKOUT, "ko_zscore", {
    "signed": ParamSpec("signed", False, bool,
                        help="Average signed shifts before taking |.|; "
                             "default |shift| per experiment."),
}, "numpy", "Null-mutant Z-score: how far knocking out gene i moves gene j. "
            "Needs infer(knockouts=...).")


# --- stability selection / ANOVA -----------------------------------------------
_native("TIGRESS_LITE", "regression", _SS, "tigresslite", {
    "n_runs": ParamSpec("n_runs", 50, int, minimum=2,
                        help="Random sample halves (TIGRESS used 1000)."),
    "n_steps": ParamSpec("n_steps", 5, int, minimum=1, help="LARS steps L."),
    "alpha": ParamSpec("alpha", 0.2, float, minimum=0.0, maximum=1.0,
                       help="Randomised-lasso weights drawn from [alpha, 1]."),
    "seed": _SEED, "n_jobs": _JOBS,
}, "scikit-learn (lars_path_gram)",
   "TIGRESS (stability selection with randomised LARS), Gram-matrix form so it "
   "runs at thousands of genes. Takes infer(regulators=...).")

_native("ANOVA", "anova", _SS, "anova", {
    "n_bins": ParamSpec("n_bins", 0, int, minimum=0, help="0 = N^(1/3)."),
}, "numpy", "eta^2 of each gene grouped by a regulator's expression level "
            "(ANOVerence-style): non-linear dependence. Takes infer(regulators=...).")


NATIVE_NAMES = ["PEARSON", "WGCNA", "GLASSO", "ELASTICNET", "PLSNET",
                "NONLINEARODES", "PIDC", "PUC", "SINCERITIES", "SCODE",
                "PORTIA", "KO_ZSCORE", "TIGRESS_LITE", "ANOVA", "PCACMI", "CMI2NI", "NARROMI", "RTPSTAR"]
