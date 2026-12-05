# Input contract for LEAP: rows are ordered measurements, columns time + genes.
# A non-increasing time value starts a new trajectory (CORGI/DREAM convention).
ReadLeapTrajectories <- function(path, genes) {
  if (is.null(path)) stop("LEAP requires an explicit ordered time-series file.", call. = FALSE)
  raw <- read.csv(path, check.names = FALSE)
  tcol <- which(tolower(names(raw)) == "time")
  if (length(tcol) != 1L) stop("LEAP requires one 'time' column.", call. = FALSE)
  if (anyDuplicated(names(raw)) || !setequal(names(raw)[-tcol], genes))
    stop("LEAP time-series genes must match the expression genes.", call. = FALSE)
  times <- raw[[tcol]]
  if (!is.numeric(times) || any(!is.finite(times)) || length(times) < 4L)
    stop("LEAP needs finite numeric times and at least four points per trajectory.", call. = FALSE)
  ex <- raw[, genes, drop = FALSE]
  if (!all(vapply(ex, is.numeric, logical(1))) || any(!is.finite(as.matrix(ex))))
    stop("LEAP expression values must be finite numeric values.", call. = FALSE)
  blocks <- split(seq_along(times), cumsum(c(TRUE, diff(times) <= 0)))
  if (any(lengths(blocks) < 4L))
    stop("LEAP needs at least four points in each trajectory; check time resets.", call. = FALSE)
  lapply(blocks, function(i) as.data.frame(t(as.matrix(ex[i, , drop = FALSE]))))
}
