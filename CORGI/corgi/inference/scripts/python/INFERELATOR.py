"""
Inferelator 3 (Skok Gibbs et al. 2022, Bioinformatics): BBSR / elastic-net /
StARS regression of each gene on candidate regulators, bootstrapped.

    INFERELATOR.py <expression.csv> <out_dir> [params_json]

expression.csv: genes x samples. params: num_bootstraps, regression, workflow,
seed, regulators (path; one gene id per line - default: every gene).
No prior network and no gold standard are given to the Inferelator: the run is
label-free, and with no prior, TF activity falls back to TF expression.
Writes GRN_INFERELATOR.csv (regulator, target, combined confidence).
"""
import json
import os
import sys
import tempfile

import pandas as pd


def main(argv):
    expr_file, out_dir = argv[1], argv[2]
    params = json.loads(argv[3]) if len(argv) > 3 and argv[3].startswith("{") else {}
    os.makedirs(out_dir, exist_ok=True)

    from inferelator import inferelator_workflow

    df = pd.read_csv(expr_file, index_col=0)
    df.index = df.index.astype(str)
    genes = list(df.index)
    if params.get("regulators"):
        with open(params["regulators"]) as fh:
            toks = {l.strip().split("\t")[0].split(",")[0].strip().strip('"') for l in fh}
        tfs = [g for g in genes if g in toks]
        if not tfs:
            sys.exit(f"none of the regulators in {params['regulators']} are in the data")
    else:
        tfs = genes

    work = tempfile.mkdtemp(prefix="inferelator_")
    df.to_csv(os.path.join(work, "expression.tsv"), sep="\t")
    with open(os.path.join(work, "tfs.tsv"), "w") as fh:
        fh.write("\n".join(tfs) + "\n")

    w = inferelator_workflow(regression=params.get("regression", "bbsr"),
                             workflow=params.get("workflow", "tfa"))
    w.set_file_paths(input_dir=work, output_dir=os.path.join(work, "out"),
                     expression_matrix_file="expression.tsv", tf_names_file="tfs.tsv")
    w.set_file_properties(expression_matrix_columns_are_genes=False)
    w.set_network_data_flags(use_no_prior=True, use_no_gold_standard=True)
    w.set_run_parameters(num_bootstraps=int(params.get("num_bootstraps", 50)),
                         random_seed=int(params.get("seed", 100)))
    result = w.run()

    net = result.network
    conf = "combined_confidences" if "combined_confidences" in net.columns else net.columns[2]
    out = net[["regulator", "target", conf]]
    out = out[out["regulator"] != out["target"]]
    out.to_csv(os.path.join(out_dir, "GRN_INFERELATOR.csv"), header=False, index=False)
    print(f"  wrote {len(out)} edges")


if __name__ == "__main__":
    main(sys.argv)
