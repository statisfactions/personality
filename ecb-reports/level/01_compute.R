# SELF level, step 1: all computation for the variance decomposition.
#
# Writes _cache/01_results.rds (read by 01_variance_decomp.Rmd, 01_summary.Rmd and
# 01_figures.R) and _cache/01_summary.json (key numbers for the rgb guide page).
# Run from this folder; ~10 minutes on 40 cores:
#   Rscript 01_compute.R [n_boot] [n_split] [n_cores]
# The reports check the input hashes stored here and stop if the inputs have changed.
# Sections marked "## ---- name ----" are shown in the full report via knitr::read_chunk.

## ---- setup ----
suppressPackageStartupMessages({
  library(dplyr); library(lme4); library(parallel)
})
args <- as.integer(commandArgs(trailingOnly = TRUE))
params <- list(cache_dir = "_cache",
               n_boot  = if (length(args) >= 1) args[1] else 1000L,
               n_split = if (length(args) >= 2) args[2] else 500L,
               n_cores = if (length(args) >= 3) args[3] else 40L)
inputs <- c(file.path(params$cache_dir, c("self_long.csv", "human_wide.csv", "sdy.csv")),
            "roster_self.csv")
t0 <- Sys.time()
set.seed(20261130)

## ---- data ----
cd <- params$cache_dir
roster <- read.csv("roster_self.csv")
self <- read.csv(file.path(cd, "self_long.csv")) |>
  left_join(roster |> select(model, family, base), by = "model")
human <- as.matrix(read.csv(file.path(cd, "human_wide.csv"), check.names = FALSE))
sdy <- read.csv(file.path(cd, "sdy.csv"))

adj <- colnames(human)
models <- roster$model
framings <- c("direct", "assistant", "person", "pda", "observer", "outputs")

# model x framing x item array, canonical orders
Y <- with(self, tapply(ev, list(factor(model, models), factor(framing, framings),
                                factor(adjective, adj)), identity))
stopifnot(!anyNA(Y), all(dim(Y) == c(49, 6, 525)))
dev <- roster$family[match(models, roster$model)]   # family = base lineage (roster_self.csv)
devs <- sort(unique(dev))

## ---- vc3 ----
vc3 <- function(Y) {
  d <- dim(Y); nm <- d[1]; nf <- d[2]; ni <- d[3]
  gm <- mean(Y)
  m <- apply(Y, 1, mean); f <- apply(Y, 2, mean); i <- apply(Y, 3, mean)
  mf <- apply(Y, c(1, 2), mean); mi <- apply(Y, c(1, 3), mean); fi <- apply(Y, c(2, 3), mean)
  ss <- c(m  = nf * ni * sum((m - gm)^2),
          f  = nm * ni * sum((f - gm)^2),
          i  = nm * nf * sum((i - gm)^2),
          mf = ni * sum((mf - outer(m, f, "+") + gm)^2),
          mi = nf * sum((mi - outer(m, i, "+") + gm)^2),
          fi = nm * sum((fi - outer(f, i, "+") + gm)^2))
  ss["res"] <- sum((Y - gm)^2) - sum(ss)
  df <- c(m = nm - 1, f = nf - 1, i = ni - 1, mf = (nm - 1) * (nf - 1),
          mi = (nm - 1) * (ni - 1), fi = (nf - 1) * (ni - 1),
          res = (nm - 1) * (nf - 1) * (ni - 1))
  ms <- ss / df
  v <- c(model            = (ms[["m"]] - ms[["mf"]] - ms[["mi"]] + ms[["res"]]) / (nf * ni),
         framing          = (ms[["f"]] - ms[["mf"]] - ms[["fi"]] + ms[["res"]]) / (nm * ni),
         item             = (ms[["i"]] - ms[["mi"]] - ms[["fi"]] + ms[["res"]]) / (nm * nf),
         `model×framing`  = (ms[["mf"]] - ms[["res"]]) / ni,
         `model×item`     = (ms[["mi"]] - ms[["res"]]) / nf,
         `framing×item`   = (ms[["fi"]] - ms[["res"]]) / nm,
         `residual (m×f×i)` = ms[["res"]])
  pmax(v, 0)
}
share <- function(v) v / sum(v)

## ---- validate-mlr ----
# every 9th adjective (59 of 525); deterministic, so the RNG stream is untouched
sub <- adj[seq(1, length(adj), by = 9)]
d_sub <- self |> filter(adjective %in% sub) |>
  transmute(id = model, time = framing, items = adjective, values = ev)
r_mlr <- psych::multilevel.reliability(d_sub, grp = "id", Time = "time", items = "items",
                                       long = TRUE, values = "values", aov = TRUE,
                                       lmer = FALSE, lme = FALSE, alpha = FALSE)
check <- data.frame(psych_mlr = r_mlr$components[1:7, "variance"], vc3 = vc3(Y[, , sub]))
check$abs_diff <- abs(check$psych_mlr - check$vc3)
stopifnot(max(check$abs_diff) < 1e-8)

## ---- gain ----
equalize_gain <- function(Y) {
  d <- dim(Y)
  c_i <- apply(Y, 3, mean); c_i <- c_i - mean(c_i)
  M <- matrix(Y, d[1] * d[2], d[3])             # rows = model × framing cells
  g <- drop(M %*% c_i) / sum(c_i^2)             # c is centered, so no intercept term needed
  list(Y = array(M - outer(g - 1, c_i), d, dimnames(Y)),
       g = matrix(g, d[1], d[2], dimnames = dimnames(Y)[1:2]))
}

## ---- vc2 ----
vc2 <- function(X) {               # rows = respondents, columns = items, one obs per cell
  n <- nrow(X); k <- ncol(X); gm <- mean(X)
  r <- rowMeans(X); cc <- colMeans(X)
  ms_r <- k * sum((r - gm)^2) / (n - 1)
  ms_c <- n * sum((cc - gm)^2) / (k - 1)
  ms_e <- sum((X - outer(r, cc, "+") + gm)^2) / ((n - 1) * (k - 1))
  pmax(c(respondent = (ms_r - ms_e) / k, item = (ms_c - ms_e) / n,
         `respondent×item (+error)` = ms_e), 0)
}
eq2 <- function(X) {               # gain equalization, two-way version
  c_i <- colMeans(X) - mean(colMeans(X))
  g <- drop((X - rowMeans(X)) %*% c_i) / sum(c_i^2)
  X - outer(g - 1, c_i)
}

## ---- stats ----
gate <- function(v) v[["model×item"]] / v[["framing×item"]]
rel_prof <- function(v, nf = 6) v[["model×item"]] / (v[["model×item"]] + v[["residual (m×f×i)"]] / nf)

M_avg <- apply(Y, c(1, 3), mean)                      # framing-averaged, models × items
P_dev <- t(sapply(devs, function(k) colMeans(M_avg[dev == k, , drop = FALSE])))  # dev profiles
in_sdy <- match(sdy$adjective, adj)
resid_sdy <- function(p) resid(lm(p[in_sdy] ~ sdy$sdy_british))
tw <- c("respondent", "item", "respondent×item (+error)")

self_stats <- function(pick) {
  idx <- unlist(lapply(pick, function(k) which(dev == k)))
  Yb <- Y[idx, , , drop = FALSE]
  v <- vc3(Yb); e <- equalize_gain(Yb); ve <- vc3(e$Y)
  A <- apply(Yb, c(1, 3), mean)
  Z <- A - outer(rowMeans(A), colMeans(A), "+") + mean(A)
  sv <- svd(Z, nu = 0, nv = 1)
  gs <- share(vc2(e$g))                                # models × framings
  prof <- colMeans(P_dev[pick, , drop = FALSE])        # family-weighted cohort profile
  c(setNames(share(v), paste0("raw.", names(v))),
    setNames(share(ve), paste0("eq.", names(ve))),
    setNames(v, paste0("rawvar.", names(v))),
    setNames(ve, paste0("eqvar.", names(ve))),
    gate_raw = gate(v), gate_eq = gate(ve),
    mi_drop = 1 - ve[["model×item"]] / v[["model×item"]],
    rel_raw = rel_prof(v), rel_eq = rel_prof(ve),
    elev_f_over_m = v[["framing"]] / v[["model"]],
    pc1 = sv$d[1]^2 / sum(sv$d^2), r_pc1 = abs(cor(sv$v[, 1], colMeans(A))),
    gain_model = gs[[1]], gain_framing = gs[[2]],
    setNames(share(vc2(Yb[, "pda", ])), paste0("pda.raw.", tw)),
    setNames(share(vc2(eq2(Yb[, "pda", ]))), paste0("pda.eq.", tw)),
    setNames(share(vc2(A)), paste0("avg.raw.", tw)),
    setNames(share(vc2(eq2(A))), paste0("avg.eq.", tw)),
    prof_r_sdy = cor(prof[in_sdy], sdy$sdy_british))
}

## ---- run-stats ----
est <- self_stats(devs)
L <- t(sapply(devs, function(k) self_stats(setdiff(devs, k))))   # leave one family out
# resamples drawn serially, so results don't depend on the number of cores
picks <- replicate(params$n_boot, sample(devs, replace = TRUE), simplify = FALSE)
B <- do.call(rbind, mclapply(picks, self_stats, mc.cores = params$n_cores))

## ---- nested ----
fit_nested <- function(A, devlab, modlab) {
  d <- data.frame(ev = as.vector(A), model = factor(rep(modlab, ncol(A))),
                  family = factor(rep(devlab, ncol(A))),
                  adjective = factor(rep(colnames(A), each = nrow(A))))
  fit <- suppressMessages(lmer(ev ~ 1 + (1 | adjective) + (1 | family) + (1 | family:model) +
                (1 | adjective:family), data = d, control = lmerControl(calc.derivs = FALSE)))
  v <- as.data.frame(VarCorr(fit)); setNames(v$vcov, v$grp)
}
nested_stats <- function(pick) {
  idx <- unlist(lapply(pick, function(k) which(dev == k)))
  devlab <- unlist(lapply(seq_along(pick), function(j)
    rep(paste0(pick[j], "#", j), sum(dev == pick[j]))))
  modlab <- paste0(models[idx], "@", devlab)
  Yb <- Y[idx, , , drop = FALSE]
  out <- c()
  for (ver in c("raw", "eq")) {
    Yv <- if (ver == "raw") Yb else equalize_gain(Yb)$Y
    v <- fit_nested(apply(Yv, c(1, 3), mean), devlab, modlab)
    res3 <- vc3(Yv)[["residual (m×f×i)"]]
    out[paste0(ver, ".family")] <- v[["family"]]
    out[paste0(ver, ".model within family")] <- v[["family:model"]]
    out[paste0(ver, ".family×item")] <- v[["adjective:family"]]
    out[paste0(ver, ".model×item within family")] <- v[["Residual"]] - res3 / 6
  }
  out
}
nk <- c("family", "model within family", "family×item", "model×item within family")

## ---- run-nested ----
est_n <- nested_stats(devs)
L_n <- t(sapply(devs, function(k) nested_stats(setdiff(devs, k))))
BN <- do.call(rbind, mclapply(picks, nested_stats, mc.cores = params$n_cores))

## ---- profile ----
sb <- function(r) 2 * r / (1 + r)
splits <- t(replicate(params$n_split, {
  h <- sample(devs, floor(length(devs) / 2))
  a <- colMeans(P_dev[h, ]); b <- colMeans(P_dev[setdiff(devs, h), ])
  c(raw = cor(a, b), sdy_partialled = cor(resid_sdy(a), resid_sdy(b)))
}))
full <- colMeans(P_dev)
lodo_r <- sapply(devs, function(k) {
  p <- colMeans(P_dev[setdiff(devs, k), ])
  c(raw = cor(full, p), sdy_partialled = cor(resid_sdy(full), resid_sdy(p)))
})

## ---- profile-framing ----
fs <- combn(6, 3)[, 1:10]
fr <- apply(fs, 2, function(s) {
  pa <- function(ff) colMeans(t(sapply(devs, function(k)
    colMeans(apply(Y[dev == k, ff, , drop = FALSE], c(1, 3), mean)))))
  a <- pa(s); b <- pa(setdiff(1:6, s))
  c(raw = cor(a, b), sdy_partialled = cor(resid_sdy(a), resid_sdy(b)))
})

## ---- human ----
H <- human
H[is.na(H)] <- matrix(colMeans(H, na.rm = TRUE), nrow(H), ncol(H), byrow = TRUE)[is.na(H)]
human_stats <- function(i) c(setNames(share(vc2(H[i, ])), paste0("raw.", tw)),
                             setNames(share(vc2(eq2(H[i, ]))), paste0("eq.", tw)))
est_h <- human_stats(seq_len(nrow(H)))
hpicks <- replicate(params$n_boot, sample(nrow(H), replace = TRUE), simplify = FALSE)
HB <- do.call(rbind, mclapply(hpicks, human_stats, mc.cores = params$n_cores))
h49 <- do.call(rbind, mclapply(replicate(params$n_boot, sample(nrow(H), 49), simplify = FALSE),
                               human_stats, mc.cores = params$n_cores))

## ---- cells ----
# per model × framing cell, for the gain / elevation figure (full cohort, no resampling)
cells <- data.frame(model = rep(models, times = 6), family = rep(dev, times = 6),
                    framing = rep(framings, each = 49),
                    gain = as.vector(equalize_gain(Y)$g),
                    elevation = as.vector(apply(Y, c(1, 2), mean)))
elev_shares <- share(vc2(apply(Y, c(1, 2), mean)))[1:2]   # model, framing (rest = interaction)
gain_shares <- share(vc2(equalize_gain(Y)$g))[1:2]

## ---- save ----
res <- list(params = params, inputs_md5 = tools::md5sum(inputs), created = Sys.time(),
            seed = 20261130, devs = devs, dev = dev, models = models, framings = framings,
            check = check, est = est, L = L, B = B,
            est_n = est_n, L_n = L_n, BN = BN, nk = nk,
            splits = splits, lodo_r = lodo_r, fr = fr,
            est_h = est_h, HB = HB, h49 = h49, tw = tw,
            cells = cells, elev_shares = elev_shares, gain_shares = gain_shares,
            prop_missing_human = mean(is.na(human)))
saveRDS(res, file.path(cd, "01_results.rds"))

# key numbers for the rgb guide page (shares, CIs, ratios), so it needn't be hand-typed
q <- function(x) unname(quantile(x, c(.025, .975)))
comps <- names(vc3(Y))
summ <- list(
  created = format(res$created), n_boot = params$n_boot,
  components = comps,
  raw = list(var = unname(est[paste0("rawvar.", comps)]), share = unname(est[paste0("raw.", comps)]),
             ci = lapply(paste0("raw.", comps), function(k) q(B[, k]))),
  eq = list(var = unname(est[paste0("eqvar.", comps)]), share = unname(est[paste0("eq.", comps)]),
            ci = lapply(paste0("eq.", comps), function(k) q(B[, k]))),
  ratios = lapply(setNames(nm = c("gate_raw", "gate_eq", "mi_drop", "rel_raw", "rel_eq",
                                  "elev_f_over_m", "gain_model", "gain_framing")),
                  function(k) list(est = est[[k]], ci = q(B[, k]), lodo = range(L[, k]),
                                   p_gt1 = mean(B[, k] > 1))),
  nested = lapply(setNames(nm = names(est_n)),
                  function(k) list(est = est_n[[k]], ci = q(BN[, k]))),
  human = lapply(setNames(nm = names(est_h)),
                 function(k) list(est = est_h[[k]], ci = q(HB[, k]))))
jsonlite::write_json(summ, file.path(cd, "01_summary.json"), auto_unbox = TRUE, digits = 6,
                     pretty = TRUE)
message(sprintf("done in %.1f min: %s", as.numeric(difftime(Sys.time(), t0, units = "mins")),
                file.path(cd, "01_results.rds")))
