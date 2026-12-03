# MultiGCN wrapper for GRENITS (Morrissey et al. 2011): Bayesian variable
# selection on a linear time-series model, fitted by MCMC; the score of an edge
# is its posterior probability of being in the network.
#
# TIME SERIES REQUIRED. GRENITS models one time course. With several courses
# (a 'time' column that restarts), each course is fitted on its own and the
# link probabilities are averaged, so no false jump links one course to the next.
# Default MCMC is shorter than the package's (1e5 samples): samples=20000,
# burn_in=2000, thin=10, chains=2. Change with grenits_samples etc.

local({
  a <- commandArgs(trailingOnly = FALSE)
  self <- sub("^--file=", "", a[grep("^--file=", a)])
  source(file.path(dirname(self), "_multigcn_common.R"))
}, envir = globalenv())

args <- ParseArgs()
p <- args$params
RequirePackage("GRENITS", "BiocManager::install('GRENITS')")
suppressMessages(library(GRENITS))
if (is.null(args$ts_file))
  stop("GRENITS requires time-series data. Pass time_series='...csv'.", call. = FALSE)

raw <- read.csv(args$ts_file, check.names = FALSE)
tcol <- grep("^time$", tolower(names(raw)))[1]
if (is.na(tcol)) stop(paste("Expected a 'time' column in", args$ts_file), call. = FALSE)
t <- raw[[tcol]]
ex <- as.matrix(raw[, -tcol, drop = FALSE])
genes <- colnames(ex)
course <- cumsum(c(TRUE, diff(t) <= 0))           # a new course starts when time resets
cat("GRENITS:", length(genes), "genes,", max(course), "time courses\n")

params <- mcmc.defaultParams_Linear()
params["samples"] <- if (!is.null(p$samples)) as.numeric(p$samples) else 20000
params["burn.in"] <- if (!is.null(p$burn_in)) as.numeric(p$burn_in) else 2000
params["thin"]    <- if (!is.null(p$thin)) as.numeric(p$thin) else 10
chains <- if (!is.null(p$chains)) as.integer(p$chains) else 2L
set.seed(if (!is.null(p$seed)) as.integer(p$seed) else 1L)

total <- matrix(0, length(genes), length(genes), dimnames = list(genes, genes))   # [regulator, target]
used <- 0
for (k in unique(course)) {
  X <- t(ex[course == k, , drop = FALSE])            # genes x time points
  if (ncol(X) < 4) next
  rownames(X) <- genes
  out <- file.path(tempdir(), sprintf("grenits_course%d", k))
  unlink(out, recursive = TRUE)
  invisible(capture.output(suppressMessages({
    LinearNet(out, X, ParamVec = params, chains = chains)
    analyse.output(out)
  })))
  L <- read.table(file.path(out, "NetworkProbability_List.txt"), header = TRUE,
                  stringsAsFactors = FALSE)
  # columns: From, To, Probability
  total[cbind(match(L[[1]], genes), match(L[[2]], genes))] <-
    total[cbind(match(L[[1]], genes), match(L[[2]], genes))] + L[[3]]
  used <- used + 1
  cat(sprintf("  course %d/%d done\n", k, max(course)))
}
if (used == 0) stop("No time course with at least 4 time points.", call. = FALSE)
total <- total / used
diag(total) <- 0
conf <- expand.grid(source = genes, target = genes, stringsAsFactors = FALSE)
conf$conf <- as.vector(total)                       # expand.grid: source varies fastest = rows
WriteList(ProcessList(conf), args$output_folder, "GRENITS")
