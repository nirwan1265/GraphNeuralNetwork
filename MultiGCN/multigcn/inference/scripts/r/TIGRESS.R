# TIGRESS - stability selection on LARS regressions (Haury et al. 2012).
# Wraps the authors' R package (github.com/jpvert/tigress).
# TIGRESS is unstable run to run: the per-edge median over `replicates` runs
# is written (default 5).

local({
  a <- commandArgs(trailingOnly = FALSE)
  self <- sub("^--file=", "", a[grep("^--file=", a)])
  source(file.path(dirname(self), "_multigcn_common.R"))
}, envir = globalenv())

args <- ParseArgs()
p <- args$params
RequirePackage("tigress", "remotes::install_github('jpvert/tigress')")
suppressMessages(library(tigress))

ex <- ReadExpression(args$in_file, samples_as_rows = TRUE)
cat("TIGRESS:", nrow(ex), "samples x", ncol(ex), "genes\n")

reps  <- if (!is.null(p$replicates)) as.integer(p$replicates) else 5L
tfs   <- colnames(ex)
if (!is.null(p$regulators) && file.exists(p$regulators)) {
  r <- trimws(readLines(p$regulators))
  r <- r[r %in% tfs]
  if (length(r) > 0) tfs <- r
}
call_args <- list(expdata = ex, tflist = tfs, targetlist = colnames(ex),
                  allsteps = FALSE, usemulticore = FALSE)
call_args <- AddIfSet(call_args, p, "alpha", cast = as.numeric)
call_args <- AddIfSet(call_args, p, "nstepsLARS", cast = as.integer)
call_args <- AddIfSet(call_args, p, "nsplit", cast = as.integer)
if (!is.null(p$seed)) set.seed(as.integer(p$seed)) else set.seed(1L)

runs <- lapply(seq_len(reps), function(i) {
  m <- do.call(tigress, call_args)
  as.matrix(m)
})
network <- if (reps == 1) runs[[1]] else apply(simplify2array(runs), c(1, 2), median)
rownames(network) <- tfs
colnames(network) <- colnames(ex)
WriteList(ProcessList(GetConfList(network)), args$output_folder, "TIGRESS")
