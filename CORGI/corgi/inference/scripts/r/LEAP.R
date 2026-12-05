# LEAP: lagged association on explicit ordered trajectories, never sample order.
# Adapted from GENECI (MIT, (c) 2022 Adrian Segura Ortiz).
local({
  a <- commandArgs(trailingOnly = FALSE)
  self <- sub("^--file=", "", a[grep("^--file=", a)])
  source(file.path(dirname(self), "_corgi_common.R"))
  source(file.path(dirname(self), "_leap_input.R"))
}, envir = globalenv())

args <- ParseArgs()
p <- args$params
genes <- rownames(ReadExpression(args$in_file, samples_as_rows = FALSE))
trajectories <- ReadLeapTrajectories(args$ts_file, genes)
RequirePackage("LEAP", "install.packages('LEAP')")
suppressMessages(library(LEAP))

# Never correlate across perturbation/trajectory boundaries. Combine each
# trajectory's unscaled absolute edge scores with equal weight; absent scores
# count as zero. Scale once after combining, preserving the wrapper convention.
scores <- matrix(0, length(genes), length(genes), dimnames = list(genes, genes))
for (ex in trajectories) {
  rownames(ex) <- NULL
  call_args <- list(data = ex)
  call_args <- AddIfSet(call_args, p, "max_lag_prop", cast = as.numeric)
  call_args <- AddIfSet(call_args, p, "MAC_cutoff", cast = as.numeric)
  tab <- do.call(MAC_counter, call_args)
  values <- matrix(0, length(genes), length(genes))
  if (nrow(tab)) {
    for (k in seq_len(nrow(tab))) {
      i <- as.integer(tab[k, 3]); j <- as.integer(tab[k, 4])
      value <- abs(as.numeric(tab[k, 1]))
      if (is.finite(value)) values[i, j] <- max(values[i, j], value)
    }
  }
  scores <- scores + values / length(trajectories)
}
conf <- expand.grid(source = genes, target = genes, stringsAsFactors = FALSE)
conf$conf <- as.vector(scores)
WriteList(ProcessList(conf), args$output_folder, "LEAP")
writeLines("ordered-trajectories-v1", file.path(args$output_folder, "GRN_LEAP.input_contract.txt"))
cat("LEAP:", length(genes), "genes,", length(trajectories), "separate ordered trajectories\n")
