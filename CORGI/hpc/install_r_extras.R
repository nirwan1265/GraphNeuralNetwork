# R packages that are not on conda (or not for this R version).
# Run once on a login node with internet: Rscript hpc/install_r_extras.R
repos <- "https://cloud.r-project.org"
options(repos = repos, Ncpus = 4)
ok <- function(p) requireNamespace(p, quietly = TRUE)
try_install <- function(pkg, ...) {
  if (ok(pkg)) return(invisible(TRUE))
  for (f in list(...)) { try(f(), silent = FALSE); if (ok(pkg)) return(invisible(TRUE)) }
  invisible(FALSE)
}
# Bioconductor packages that come from conda but can fail to load if one of
# their data dependencies did not download (GenomeInfoDbData) - repaired here.
bioc <- function(p) function() BiocManager::install(p, update = FALSE, ask = FALSE)
try_install("GenomeInfoDbData", bioc("GenomeInfoDbData"))
try_install("CeTF", bioc("CeTF"))
try_install("GRENITS", bioc("GRENITS"), function() remotes::install_github("bioc/GRENITS", upgrade = "never"))
try_install("LEAP",  function() install.packages("LEAP"),
                     function() remotes::install_github("cran/LEAP", upgrade = "never"))
try_install("G1DBN", function() install.packages("G1DBN"),
                     function() remotes::install_github("cran/G1DBN", upgrade = "never"))
try_install("networkBMA", function() BiocManager::install("networkBMA", update = FALSE, ask = FALSE),
                          function() remotes::install_github("bioc/networkBMA", upgrade = "never"))
try_install("tigress", function() remotes::install_github("jpvert/tigress", upgrade = "never"))
try_install("ramify", function() install.packages("ramify"),
                      function() remotes::install_github("cran/ramify", upgrade = "never"))
try_install("grndata", function() BiocManager::install("grndata", update = FALSE, ask = FALSE),
                       function() remotes::install_github("bioc/grndata", upgrade = "never"))
try_install("dynUGENE", function() remotes::install_github("tianyu-lu/dynUGENE", upgrade = "never",
                                                           dependencies = FALSE),
                        function() remotes::install_github("tianyu-lu/dynUGENE", upgrade = "never",
                                                           dependencies = TRUE))

pkgs <- c(minet = "ARACNE CLR MRNET MRNETB", c3net = "C3NET", bc3net = "BC3NET",
          CeTF = "PCIT", KBoost = "KBOOST", LEAP = "LEAP", tigress = "TIGRESS",
          bnlearn = "BNLEARN", ppcor = "PPCOR", GeneNet = "GENENET", G1DBN = "G1DBN",
          networkBMA = "NETWORKBMA SCANBMA", TDARACNE = "TDARACNE", GRENITS = "GRENITS", dynUGENE = "DYNUGENE")
cat("\nR algorithms:\n")
why <- function(p) {
  e <- tryCatch({ loadNamespace(p); NULL }, error = function(e) conditionMessage(e))
  if (is.null(e)) "ok" else paste("MISSING -", if (nzchar(system.file(package = p)))
    paste("installed, fails to load:", strsplit(e, "\n")[[1]][1]) else "not installed")
}
for (p in names(pkgs)) cat(sprintf("  %-11s %-22s %s\n", p, pkgs[[p]], why(p)))
