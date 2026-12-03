"""Top-level Corgi pipeline."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
from scipy import sparse

from .config import Config
from .data.loaders import (DataError, load_algorithm_matrices, load_edge_list,
                           load_prior_network, read_expression)
from .evaluation.metrics import binary_metrics, ranking_metrics
from .fusion.combine import (acat_combine, agreement_weights, blend_with_inputs,
                             continuous_average, fuse, rank_vote)
from .inference.runners import get_runner
from .postprocessing.tukey import tukey_cutoff
from .params import ParamError, describe, resolved_for, route
from .registry import ALGORITHMS, AlgorithmSpec, DataRequirement, resolve
from .topology.threshold import (density, edge_index_from_adj,
                                normalized_laplacian_edge_index,
                                top_x_percent_edges)


class Corgi:
    """
    Combine many GRN inference algorithms through a GCN graph autoencoder.

        model = Corgi(methods=["GENIE3_ET", "CLR", "ARACNE"], top_x=0.10)
        model.infer("expression.csv")          # run the algorithms
        scores = model.fit_predict()           # train + fuse
        model.evaluate("gold_standard.tsv")

    Or, for everything:

        model = Corgi(all_methods=True)
    """

    def __init__(
        self,
        methods: Optional[Union[str, List[str]]] = None,
        all_methods: bool = False,
        config: Optional[Config] = None,
        allow_slow: bool = False,
        **kwargs,
    ):
        self.config = config or Config()
        self.specs: List[AlgorithmSpec] = resolve(methods, all_methods, allow_slow)

        # Split <package>_<param> kwargs from Config kwargs, validating as we go.
        self.algorithm_params, config_kwargs = route(kwargs, self.specs)
        for k, v in config_kwargs.items():
            if not hasattr(self.config, k):
                raise TypeError(
                    f"Unknown option {k!r}. Algorithm parameters must be "
                    f"prefixed with their package, e.g. genie3_ntrees=1000."
                )
            setattr(self.config, k, v)

        self.time_series: Optional[Path] = None
        self.knockouts: Optional[Path] = None
        self.regulators: Optional[Path] = None
        self.priors: Dict[str, np.ndarray] = {}

        self.genes: Optional[List[str]] = None
        self.matrices: Dict[str, np.ndarray] = {}
        self.reconstructions: Dict[str, Dict[str, List[np.ndarray]]] = {}
        self.fused: Optional[np.ndarray] = None
        self.model_output: Optional[np.ndarray] = None   # before the input blend
        self.weights: Optional[Dict[str, float]] = None

        self.output_dir = Path(self.config.output_dir)
        self.lists_dir = self.output_dir / "lists"

    # -- reporting ---------------------------------------------------------
    def _log(self, msg: str) -> None:
        if self.config.verbose:
            print(msg)

    @property
    def method_names(self) -> List[str]:
        return [s.name for s in self.specs] + list(self.priors)

    def params_for(self, name: str) -> Dict:
        """Resolved parameters (defaults + user overrides) for one algorithm."""
        return resolved_for(ALGORITHMS[name], self.algorithm_params)

    def describe_params(self) -> str:
        """Every tunable parameter of every selected algorithm."""
        blocks = [describe(s) for s in self.specs if s.tunable]
        untunable = [s.name for s in self.specs if not s.tunable]
        if untunable:
            blocks.append(
                "No tunable parameters (GENECI wrappers hardcode their settings): "
                + ", ".join(untunable))
        return "\n\n".join(blocks)

    def plan(self) -> str:
        """Human-readable summary of what will run, and with which runtime."""
        lines = [f"CORGI: {len(self.specs)} algorithm(s)"]
        for s in self.specs:
            runner = get_runner(s, self.config.prefer_docker)
            ok = "ok" if runner.available() else "UNAVAILABLE"
            need = "" if s.requires is DataRequirement.STEADY_STATE \
                else f"  <needs {s.requires.value}>"
            over = self.algorithm_params.get(s.param_prefix or "", {})
            tuned = f"  ({', '.join(f'{k}={v}' for k, v in over.items())})" if over else ""
            lines.append(
                f"  {s.name:<14} {s.runtime.value:<16} {s.library:<12} [{ok}]{need}{tuned}")
        for name in self.priors:
            lines.append(f"  {name:<14} {'prior':<16} {'(curated)':<12} [ok]")
        return "\n".join(lines)

    # -- step 1: inference -------------------------------------------------
    def infer(self, expression_file, time_series=None, knockouts=None,
              regulators=None, skip_failures: bool = False) -> Path:
        """
        Run each selected algorithm, writing GRN_<NAME>.csv into lists/.

        time_series: optional CSV whose first column is 'time'. Required by
        DYNGENIE3 and NETWORKBMA; optional for DYNUGENE (switches it from
        steady-state to time-series mode).

        knockouts: optional single-gene knockout experiments, one row per
        experiment (DREAM layout, or a first column 'knockout' naming the gene).
        Required by KO_ZSCORE; used by PORTIA when given. Keep knockout samples
        OUT of expression_file - they are passed separately so the algorithms
        that understand them know which gene was knocked out.

        regulators: optional list of candidate regulators (e.g. transcription
        factors), one gene id per line. GENIE3_RF/ET, GRNBOOST2, ELASTICNET and
        PORTIA then use only those genes as predictors - on DREAM5 E. coli
        (334 TFs, 4,511 genes) about 13x less work. Other algorithms ignore it.
        """
        from .inference.native import NATIVE
        from .registry import REGULATOR_AWARE
        expression_file = Path(expression_file)
        self.time_series = Path(time_series) if time_series else None
        self.knockouts = Path(knockouts).resolve() if knockouts else None
        self.regulators = Path(regulators).resolve() if regulators else None

        needs_ko = [s.name for s in self.specs
                    if s.requires is DataRequirement.KNOCKOUT]
        if needs_ko and not self.knockouts:
            raise ValueError(
                f"{', '.join(needs_ko)} require knockout experiments. Pass "
                f"knockouts='...tsv', or drop them from the method list.")

        needs_ts = [s.name for s in self.specs
                    if s.requires is DataRequirement.TIME_SERIES]
        if needs_ts and not self.time_series:
            raise ValueError(
                f"{', '.join(needs_ts)} require time-series data. "
                f"Pass time_series='...csv' (first column 'time'), or drop them "
                f"from the method list."
            )
        expr = read_expression(expression_file)
        self.genes = list(expr.index)
        self._log(f"Expression: {len(self.genes)} genes x {expr.shape[1]} samples")
        self.lists_dir.mkdir(parents=True, exist_ok=True)

        failures = {}
        for spec in self.specs:
            params = resolved_for(spec, self.algorithm_params)
            native = NATIVE.get(spec.name)
            if self.knockouts and native is not None and native.knockouts != "no":
                params = {**params, "knockouts": str(self.knockouts)}
            if self.regulators and spec.name in REGULATOR_AWARE:
                params = {**params, "regulators": str(self.regulators)}
            runner = get_runner(
                spec, self.config.prefer_docker,
                params=params,
                time_series=self.time_series,
                docker_platform=self.config.docker_platform,
            )
            # Say plainly whether this is real work or a cache hit. Printing
            # "running" for an instant cache reuse makes a 20-minute run and a
            # 2-second one look identical in the log.
            cached = (self.lists_dir / spec.output_filename).exists()
            if cached and not self.config.overwrite_inference:
                self._log(f"  {spec.name}: cached, reusing")
            else:
                self._log(f"  running {spec.name} ({spec.runtime.value}) ...")
            try:
                runner.run(expression_file, self.lists_dir,
                           overwrite=self.config.overwrite_inference)
            except Exception as e:
                if not skip_failures:
                    raise
                failures[spec.name] = str(e)
                self._log(f"    FAILED: {e}")

        if failures:
            self.specs = [s for s in self.specs if s.name not in failures]
            self._log(f"  continuing with {len(self.specs)} algorithm(s); "
                      f"failed: {', '.join(failures)}")
        return self.lists_dir

    def add_prior(self, name: str, path, symmetric: bool = False) -> None:
        """
        Add a known/curated network as an extra input channel.

        Keep the source distinct from your evaluation ground truth, or you are
        feeding the answer into the input.
        """
        if self.genes is None:
            raise RuntimeError("Call infer() or load() first so gene order is known.")
        if name in ALGORITHMS:
            raise ValueError(f"{name!r} collides with a registered algorithm name.")
        self.priors[name] = load_prior_network(path, self.genes, symmetric)

    # -- step 2: load ------------------------------------------------------
    def load(self, lists_dir=None, expression_file=None,
             regulators=None) -> Dict[str, np.ndarray]:
        """Load precomputed edge lists, skipping inference entirely.

        regulators: optional candidate-regulator list (e.g. TFs) for
        directed=True, when the lists were not produced by infer(regulators=).
        """
        if regulators is not None:
            self.regulators = Path(regulators).resolve()
        if expression_file is not None:
            self.genes = list(read_expression(expression_file).index)
        if self.genes is None:
            raise RuntimeError("Gene order unknown - pass expression_file=.")

        requested = [s.name for s in self.specs]
        lists_dir = Path(lists_dir or self.lists_dir)

        # Load one file at a time. A single malformed edge list must not
        # discard an entire inference run that may have taken hours - but it
        # must also never be swallowed silently, so each rejection is reported
        # by name and reason.
        self.matrices = {}
        rejected = {}
        for name in requested:
            path = lists_dir / f"GRN_{name}.csv"
            if not path.exists():
                rejected[name] = "no edge list produced"
                continue
            try:
                # float32: 15 algorithms x 4,511^2 genes is 2.4 GB in float64
                self.matrices[name] = load_edge_list(path, self.genes).astype(np.float32)
            except DataError as exc:
                rejected[name] = str(exc).split(". ")[0]

        if rejected:
            self._log("  excluded from fusion:")
            for name, why in rejected.items():
                self._log(f"    {name}: {why}")

        if not self.matrices:
            raise DataError(
                f"No usable edge lists in {lists_dir}. "
                f"Rejected: {', '.join(rejected) or 'none found'}"
            )

        self.matrices.update(self.priors)
        return self.matrices

    # -- steps 3-6: train and fuse ----------------------------------------
    def fit_predict(self) -> np.ndarray:
        """
        Train and fuse.

        model="joint" (default): one multi-relational GAE over every
        algorithm's top-x graph. model="separate": one GAE per algorithm.
        combine="acat" (default): every algorithm's raw scores and its
        reconstruction enter an ACAT (Cauchy) combination as separate members.
        combine="blend" (previous default): reconstructions combined with
        agreement weights (or flat), blended with the rank-average of the raw
        scores (input_blend).
        """
        from .training.train import train_gae, train_joint  # lazy: torch only
        # Canonical algorithm order: the order decides which random initial
        # weights each relation gets, so without this the result would depend
        # on how the algorithms were listed.
        self.matrices = {k: self.matrices[k] for k in sorted(self.matrices)}

        if not self.matrices:
            self.load()
        cfg = self.config
        if cfg.model not in ("joint", "separate", "vote"):
            raise ValueError(f"model must be 'joint', 'separate' or 'vote', got {cfg.model!r}")
        if cfg.combine not in ("acat", "blend"):
            raise ValueError(f"combine must be 'acat' or 'blend', got {cfg.combine!r}")
        if cfg.fusion_weights not in ("agreement", "flat"):
            raise ValueError("fusion_weights must be 'agreement' or 'flat'")
        n = len(self.genes)

        top_x = cfg.top_x if cfg.degree is None else min(1.0, cfg.degree / (n - 1))
        directed = cfg.directed
        if directed and cfg.model == "separate":
            raise ValueError("directed=True needs model='joint' or 'vote'")
        sym = cfg.symmetric and not directed

        # Candidate pairs. Directed: regulator rows of the max-symmetrised
        # scores (every row if no regulator list), so undirected and directed
        # algorithms are read alike and only regulator -> gene pairs compete.
        reg_idx = None
        if directed and self.regulators is not None:
            from .inference.native._io import read_regulators
            reg_idx = read_regulators(self.regulators, self.genes)
        if directed:
            rows = np.ones(n, dtype=bool)
            if reg_idx is not None:
                rows[:] = False; rows[reg_idx] = True
            cand = {}
            for name, mat in self.matrices.items():
                C = np.maximum(mat, mat.T); C[~rows] = 0; np.fill_diagonal(C, 0)
                cand[name] = C
            n_cand = int(rows.sum()) * (n - 1)
        else:
            cand = self.matrices
            n_cand = n * (n - 1) // 2 if sym else n * (n - 1)

        # Near-empty algorithms (a few hundred scored pairs) carry almost no
        # ranking and drag the average down: dropped on DREAM4 and E. coli alike.
        self.dropped = []
        if cfg.min_coverage > 0 and len(cand) > 2:
            for name, C in list(cand.items()):
                nz = (np.count_nonzero(np.triu(np.maximum(C, C.T), 1)) if sym
                      else np.count_nonzero(C) - np.count_nonzero(np.diag(C)))
                if nz / max(n_cand, 1) < cfg.min_coverage:
                    self.dropped.append(name)
            if self.dropped:
                self._log(f"  dropping near-empty: {', '.join(self.dropped)} "
                          f"(< {cfg.min_coverage:.0%} of candidate pairs scored)")
                cand = {a: C for a, C in cand.items() if a not in self.dropped}

        self.reconstructions = {}
        if cfg.model == "vote":
            self.weights, self.model_output = None, None
            self._log(f"  voting: {len(cand)} algorithms x top "
                      f"{max(1, int(round(cfg.vote_depth * n)))} pairs each")
            self.fused = rank_vote(cand, cfg.vote_depth, symmetric=sym)
            if directed and reg_idx is not None:
                keep = np.zeros(n, dtype=bool); keep[reg_idx] = True
                self.fused[~keep] = 0.0
            return self.fused

        adjs = {}
        k_dir = max(1, int(round(top_x * n * (n - 1) / 2)))
        for name, C in cand.items():
            if directed:                   # same edge budget as the undirected graph
                flat = C.ravel()
                kk = min(k_dir, int(np.count_nonzero(flat)))
                idx = np.argpartition(flat, -kk)[-kk:]
                i, j = np.unravel_index(idx, C.shape)
                adjs[name] = sparse.csr_matrix((np.ones(len(i), np.float32), (i, j)), shape=C.shape)
                self._log(f"  {name:<14} input edges {len(i)}")
                continue
            adj = top_x_percent_edges(C, top_x, cfg.keep_weights, symmetric=cfg.symmetric)
            self._log(f"  {name:<14} input density {density(adj)*100:5.2f}%")
            # the joint model only needs the edge list; a dense float n x n per
            # algorithm is 2.4 GB for 15 algorithms at 4,511 genes
            adjs[name] = sparse.csr_matrix(adj) if cfg.model == "joint" else adj
            del adj

        self.reconstructions = {}
        if cfg.model == "joint":
            if not cfg.symmetric:
                raise ValueError("model='joint' scores undirected pairs; "
                                 "use symmetric=True or model='separate'.")
            self._log(f"  training one joint model over {len(adjs)} algorithms "
                      f"x {cfg.iterations} seed(s)")
            feats, use_id = None, True
            if cfg.feature_mode != "identity":
                if cfg.feature_mode not in ("features", "both"):
                    raise ValueError("feature_mode must be identity, features or both")
                if not cfg.node_features:
                    raise ValueError(f"feature_mode={cfg.feature_mode!r} needs node_features")
                from .features.sequence import load_features
                feats = load_features(cfg.node_features, self.genes)
                use_id = cfg.feature_mode == "both"
                self._log(f"  gene features: {feats.shape[1]} columns from {cfg.node_features}")
            # Seeds are averaged as they finish: keeping every seed's R dense
            # n x n matrices does not fit in memory at thousands of genes.
            mean = None
            for it in range(cfg.iterations):
                seed = None if cfg.seed is None else cfg.seed + it
                run = train_joint(
                    adjs, epochs=cfg.epochs, lr=cfg.lr,
                    weight_decay=cfg.weight_decay, dim=cfg.embedding_dim,
                    num_bases=cfg.joint_bases, dropout=cfg.dropout,
                    seed=seed, device=cfg.device,
                    directed=directed, regulators=reg_idx,
                    node_features=feats, use_identity=use_id)
                if mean is None:
                    mean = run
                else:
                    for a in mean:
                        mean[a] += run[a]
                del run
            for a in mean:
                mean[a] /= cfg.iterations
            self.reconstructions = {a: {"joint": [mean[a]]} for a in adjs}
        else:
            for name, adj in adjs.items():
                edge_index = (normalized_laplacian_edge_index(adj) if cfg.laplacian
                              else edge_index_from_adj(adj))
                self.reconstructions[name] = {}
                for dec in cfg.decoders:
                    runs = []
                    for it in range(cfg.iterations):
                        seed = None if cfg.seed is None else cfg.seed + it
                        runs.append(train_gae(
                            edge_index, n, decoder=dec, epochs=cfg.epochs,
                            lr=cfg.lr, weight_decay=cfg.weight_decay,
                            hidden=cfg.hidden, out_channels=cfg.embedding_dim,
                            dropout=cfg.dropout, seed=seed, device=cfg.device))
                    self.reconstructions[name][dec] = runs

        if cfg.combine == "acat":
            self.weights = None
            rec = {a: continuous_average(m for runs in d.values() for m in runs)
                   for a, d in self.reconstructions.items()}
            self._log(f"  ACAT over {len(cand)} raw + {len(rec)} reconstructed members")
            rows_mask = None
            if directed:
                rows_mask = np.ones(n, dtype=bool)
                if reg_idx is not None:
                    rows_mask[:] = False; rows_mask[reg_idx] = True
            self.model_output = fuse(self.reconstructions)
            self.fused = acat_combine(cand, rec, symmetric=sym, rows=rows_mask)
            return self.fused

        self.weights = (agreement_weights(cand, cfg.agreement_power, symmetric=sym)
                        if cfg.fusion_weights == "agreement" else None)
        total = sum(len(r) for d in self.reconstructions.values() for r in d.values())
        self._log(f"  fusing {total} reconstructions ({cfg.fusion_weights} weights"
                  f"{f', {cfg.input_blend:.0%} rank-average blend' if cfg.input_blend else ''})")
        self.model_output = fuse(self.reconstructions, self.weights)
        self.fused = blend_with_inputs(self.model_output, cand,
                                       cfg.input_blend, self.weights,
                                       symmetric=sym)
        if directed and reg_idx is not None:      # only regulator rows are predictions
            keep = np.zeros(n, dtype=bool); keep[reg_idx] = True
            self.fused[~keep] = 0.0
        return self.fused

    # -- step 7: optional extraction --------------------------------------
    def extract_network(self, k: float = 1.5) -> np.ndarray:
        if self.fused is None:
            raise RuntimeError("Call fit_predict() first.")
        return tukey_cutoff(self.fused, k=k)

    # -- evaluation --------------------------------------------------------
    def evaluate(self, gold_standard, k: Optional[float] = None) -> Dict[str, float]:
        from .evaluation.metrics import load_gold_standard
        if self.fused is None:
            raise RuntimeError("Call fit_predict() first.")
        truth = load_gold_standard(gold_standard, self.genes)
        results = ranking_metrics(self.fused, truth,
                                  undirected=self.config.undirected_eval)
        if k is not None:
            results.update(binary_metrics(
                self.extract_network(k), truth,
                undirected=self.config.undirected_eval))
        return results

    def save(self, path=None) -> Path:
        if self.fused is None:
            raise RuntimeError("Nothing to save - call fit_predict() first.")
        path = Path(path or self.output_dir / "fused_network.csv")
        path.parent.mkdir(parents=True, exist_ok=True)
        import pandas as pd
        pd.DataFrame(self.fused, index=self.genes, columns=self.genes).to_csv(path)
        return path

    def edges(self, top: Optional[int] = None):
        """Ranked edge list of the fused network: regulator, target, score,
        rank. Undirected runs list each pair once (upper triangle); directed
        runs list regulator -> target. Pairs scored 0 are left out."""
        import pandas as pd
        if self.fused is None:
            raise RuntimeError("Nothing to list - call fit_predict() first.")
        F = self.fused
        sym = self.config.symmetric and not self.config.directed
        if sym:
            i, j = np.triu_indices(F.shape[0], 1)
        else:
            i, j = np.nonzero(~np.eye(F.shape[0], dtype=bool))
        v = F[i, j]
        keep = v > 0
        i, j, v = i[keep], j[keep], v[keep]
        order = np.argsort(-v, kind="stable")
        if top is not None:
            order = order[:top]
        g = np.asarray(self.genes)
        return pd.DataFrame({"regulator": g[i[order]], "target": g[j[order]],
                             "score": v[order], "rank": np.arange(1, len(order) + 1)})

    def save_edges(self, path=None, top: Optional[int] = None) -> Path:
        path = Path(path or self.output_dir / "fused_edges.csv")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.edges(top).to_csv(path, index=False)
        return path

    def save_matrices(self, directory=None, include_reconstructions: bool = True):
        """
        Write one weight matrix per algorithm as a labelled genes x genes CSV.

        Two kinds of matrix are produced, and they are not interchangeable:

          matrices/input/<ALGO>.csv
              the algorithm's own raw confidence scores, before any
              thresholding - what that algorithm alone believes

          matrices/reconstructed/<ALGO>__<decoder>.csv
              the GCN's reconstruction after training on that algorithm's
              top-X%% topology - what the model believes having seen it

        Comparing the two is how you see what the GCN actually added.
        """
        import numpy as np
        import pandas as pd

        if not self.matrices:
            raise RuntimeError("No matrices loaded - call load() or infer() first.")

        root = Path(directory or self.output_dir / "matrices")
        (root / "input").mkdir(parents=True, exist_ok=True)
        written = []

        for name, mat in self.matrices.items():
            p = root / "input" / f"{name}.csv"
            pd.DataFrame(mat, index=self.genes, columns=self.genes).to_csv(p)
            written.append(p)

        if include_reconstructions and self.reconstructions:
            (root / "reconstructed").mkdir(parents=True, exist_ok=True)
            for name, per_decoder in self.reconstructions.items():
                for decoder, runs in per_decoder.items():
                    # Average the iterations so one file = one (algorithm, decoder).
                    avg = np.mean(np.stack(runs, axis=0), axis=0)
                    p = root / "reconstructed" / f"{name}__{decoder}.csv"
                    pd.DataFrame(avg, index=self.genes,
                                 columns=self.genes).to_csv(p)
                    written.append(p)

        if self.fused is not None:
            p = root / "fused.csv"
            pd.DataFrame(self.fused, index=self.genes,
                         columns=self.genes).to_csv(p)
            written.append(p)

        self._log(f"  wrote {len(written)} matrices to {root}")
        return written

    def per_algorithm_scores(self, gold_standard):
        """
        AUROC/AUPR for each algorithm's raw output and for the fused network,
        as a tidy DataFrame. This is the table that shows whether the ensemble
        actually beat its inputs.
        """
        import pandas as pd

        from .evaluation.metrics import load_gold_standard, ranking_metrics

        truth = load_gold_standard(gold_standard, self.genes)
        und = self.config.undirected_eval
        rows = []
        for name, mat in self.matrices.items():
            r = ranking_metrics(mat, truth, undirected=und)
            rows.append({"method": name, "stage": "input", **r})
        for name, per_decoder in self.reconstructions.items():
            import numpy as np
            for decoder, runs in per_decoder.items():
                avg = np.mean(np.stack(runs, axis=0), axis=0)
                r = ranking_metrics(avg, truth, undirected=und)
                rows.append({"method": f"{name}__{decoder}",
                             "stage": "reconstructed", **r})
        if self.model_output is not None and (self.config.input_blend or self.config.combine == "acat"):
            rows.append({"method": "Corgi_model_only", "stage": "fused",
                         **ranking_metrics(self.model_output, truth, undirected=und)})
        if self.fused is not None:
            rows.append({"method": "Corgi_fused", "stage": "fused",
                         **ranking_metrics(self.fused, truth, undirected=und)})
        return pd.DataFrame(rows).sort_values("aupr", ascending=False)
