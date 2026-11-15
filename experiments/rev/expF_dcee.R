# EXP-F (REV-024): marginal distal causal excursion effect (Qian 2025) with MRTAnalysis::dcee,
# on the data prepared by expF_score.py prepare. Not in ANALYSIS_PLAN.md; chosen in revision.
# Usage: Rscript expF_dcee.R <data_dir> <session_log>
args <- commandArgs(trailingOnly = TRUE)
dir <- args[1]; session_log <- args[2]
suppressPackageStartupMessages(library(MRTAnalysis))
suppressPackageStartupMessages(library(jsonlite))
set.seed(20261115)
d <- read.csv(file.path(dir, "decisions.csv"))
d$p <- 0.6
fit_one <- function(dat) {
  dcee(data = dat, id = "id", outcome = "Y_dist", treatment = "A", rand_prob = "p",
       moderator_formula = ~1, control_formula = ~ dec + prev_log30,
       availability = "avail", control_reg_method = "lm", verbose = FALSE)
}
fit <- fit_one(d)
s <- summary(fit)
sink(session_log)
cat("== dcee fit: outcome Y_dist (mean log daily Jawbone steps + 0.5, study days 36-42),\n")
cat("== decisions on study days 1-35, rand_prob 0.6, moderator ~1, control ~ dec + prev_log30, lm\n")
print(s)
cat("\n== sessionInfo()\n")
print(sessionInfo())
sink()
est <- unname(fit$fit$beta_hat["Intercept"]); se <- unname(fit$fit$beta_se["Intercept"])
# dcee's default weight is omega_t = 1 / Tbar with Tbar = rows per person (all decision rows,
# available or not), so beta estimates Tbar^-1 sum_t E[I_t tau_t] and V' = Tbar * beta.
tbar <- nrow(d) / length(unique(d$id))
boot <- as.matrix(read.csv(file.path(dir, "boot_ids.csv")))
t0 <- Sys.time()
bb <- rep(NA_real_, nrow(boot))
for (b in seq_len(nrow(boot))) {
  ids <- boot[b, ]
  parts <- lapply(seq_along(ids), function(j) { x <- d[d$id == ids[j], ]; x$id <- j; x })
  db <- do.call(rbind, parts)
  bb[b] <- tryCatch(unname(fit_one(db)$fit$beta_hat["Intercept"]) * nrow(db) / length(ids),
                    error = function(e) NA_real_)
  if (b == 20 && as.numeric(difftime(Sys.time(), t0, units = "secs")) > 20 * 0.6) {
    message("bootstrap too slow; stopping after 20 replicates"); bb <- numeric(0); break
  }
}
out <- list(fit = list(beta = est, beta_se = se, tbar_rows = tbar, estimate = est * tbar, se = se * tbar,
                       ci_t = as.numeric(fit$fit$conf_int_tquantile[1, ]) * tbar, df = fit$df),
            boot_V = bb,
            weighting_note = paste("dcee default omega_t = 1/Tbar, Tbar = rows per person (all decision rows);",
                                   "beta = Tbar^-1 sum_t E[I_t tau_t]; V' = Tbar * beta (Tbar recomputed per bootstrap sample)"), boot_seconds = as.numeric(difftime(Sys.time(), t0, units = "secs")),
            versions = list(R = R.version.string, MRTAnalysis = as.character(packageVersion("MRTAnalysis"))))
write(toJSON(out, auto_unbox = TRUE, digits = NA, na = "null"), file.path(dir, "dcee_out.json"))
cat("beta", est, "se", se, "Tbar", tbar, "V", est * tbar, "boot reps", sum(is.finite(bb)), "\n")
