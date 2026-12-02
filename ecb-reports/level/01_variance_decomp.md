SELF level, step 1: variance decomposition
================
ecb
2026-11-30 (intervals added 2026-12-02; computation split out
2026-12-02)

  - [Data](#data)
  - [Methods](#methods)
      - [Three-way decomposition (model × framing ×
        item)](#three-way-decomposition-model--framing--item)
      - [Equalizing gain](#equalizing-gain)
      - [Two-way decomposition (for gain spread and the HUMAN
        benchmark)](#two-way-decomposition-for-gain-spread-and-the-human-benchmark)
      - [One statistics function for estimates, bootstrap and
        leave-one-out](#one-statistics-function-for-estimates-bootstrap-and-leave-one-out)
  - [1. Where the variance sits](#1-where-the-variance-sits)
  - [2. The gate, gain and elevation](#2-the-gate-gain-and-elevation)
  - [3. Developer nesting (lmer)](#3-developer-nesting-lmer)
  - [4. Is the cohort profile dependable? (items as the
    object)](#4-is-the-cohort-profile-dependable-items-as-the-object)
  - [5. HUMAN benchmark](#5-human-benchmark)
  - [Reading](#reading)

**Status: exploratory.** Step 1 of the SELF level plan (ecb’s
`CLAUDE.local.md`, 2026-11-30). Inputs come from `export_inputs.py`
(paper SELF roster, n = 49; paper data snapshot). All numbers come from
`01_compute.R` (run 2026-12-02 08:29), saved to `_cache/01_results.rds`;
this report only reads them, so it renders in seconds. The figure-only
mini-report for rgb is `01_summary.Rmd`.

Questions:

1.  **The gate.** Is there a model-specific item profile (model × item)
    that is large relative to the framing-specific one (framing × item)?
    If not, per-model level claims are off and only the cohort profile
    is interpretable.
2.  **How much of model × item is gain** (models differing in how far
    they push desirable vs. undesirable items) rather than a
    model-specific profile shape?
3.  **Is the cohort profile dependable** across developers (items as the
    object of measurement)?
4.  **HUMAN benchmark**: the same respondent × item split on 700 people.

This is a descriptive variance decomposition, not G-theory: models and
framings are not random samples, so no generalizability coefficients.
Shares are of the total variance of single cells (one model, one
framing, one adjective; EV on 1–7).

**How to read the intervals.** Every key number comes with a 95%
percentile interval from a developer cluster bootstrap (1000 resamples
of the 13 developers, with replacement, taking all of each drawn
developer’s models) and, where there is a threshold to cross, a
bootstrap probability *P*<sub>boot</sub>: the fraction of resamples in
which the statement holds. It is not a p-value or a posterior. With only
13 clusters, percentile intervals are likely too narrow, so each table
also gives the range over leaving one developer out. When the two
disagree, trust the leave-one-out range.

## Data

``` r
cd <- params$cache_dir
roster <- read.csv("roster_self.csv")
self <- read.csv(file.path(cd, "self_long.csv")) |>
  left_join(roster |> select(model, developer, base), by = "model")
human <- as.matrix(read.csv(file.path(cd, "human_wide.csv"), check.names = FALSE))
sdy <- read.csv(file.path(cd, "sdy.csv"))

adj <- colnames(human)
models <- roster$model
framings <- c("direct", "assistant", "person", "pda", "observer", "outputs")

# model x framing x item array, canonical orders
Y <- with(self, tapply(ev, list(factor(model, models), factor(framing, framings),
                                factor(adjective, adj)), identity))
stopifnot(!anyNA(Y), all(dim(Y) == c(49, 6, 525)))
dev <- roster$developer[match(models, roster$model)]
devs <- sort(unique(dev))
```

``` r
table(dev)
```

    ## dev
    ##     AllenAI      Cohere      Google HuggingFace         IBM          LG 
    ##           3           3          10           1           2           1 
    ##        Meta   Microsoft     Mistral        Qwen         TII          Yi 
    ##           3           3           5          10           4           3 
    ##       Zhipu 
    ##           1

## Methods

### Three-way decomposition (model × framing × item)

This is the person × occasion × item design of Shrout & Lane, as
implemented in `psych::multilevel.reliability` (`mlr`): model = person,
framing = occasion, adjective = item. The design is balanced with one
observation per cell, so the expected-mean-squares estimators are exact,
and the three-way interaction is confounded with the residual. `mlr`
fits a dense `aov`, which does not scale to 525 adjectives or to
bootstrap refits, so `vc3` computes the same estimators directly. The
validation chunk below checks the two agree on a subset.

``` r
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
```

``` r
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
```

``` r
knitr::kable(check, digits = 10, caption = "psych::mlr vs vc3 on 59 adjectives")
```

|                  | psych\_mlr |       vc3 | abs\_diff |
| :--------------- | ---------: | --------: | --------: |
| model            |  0.1573145 | 0.1573145 |         0 |
| framing          |  0.2755297 | 0.2755297 |         0 |
| item             |  1.2500265 | 1.2500265 |         0 |
| model×framing    |  0.1730061 | 0.1730061 |         0 |
| model×item       |  0.2892116 | 0.2892116 |         0 |
| framing×item     |  0.0844831 | 0.0844831 |         0 |
| residual (m×f×i) |  0.4019091 | 0.4019091 |         0 |

psych::mlr vs vc3 on 59 adjectives

### Equalizing gain

The rank-2 account (to\_try 2026-09-22): each response ≈ elevation +
gain × the cohort profile. Elevation already sits in the model and model
× framing terms. Gain differences enter model × item (and framing ×
item) because they act through the item profile. To separate them, give
every model × framing cell the cohort-average gain: with *c* the
centered cohort item profile and *g* each cell’s OLS slope on it,
replace *y* with *y* − (*g* − 1)·*c*. The common profile stays; only
differences in gain are removed. This takes gain out *before* the
decomposition, i.e. it gives gain priority over a model’s own profile
shape; step 2’s response model replaces it with a fitted gain parameter.

``` r
equalize_gain <- function(Y) {
  d <- dim(Y)
  c_i <- apply(Y, 3, mean); c_i <- c_i - mean(c_i)
  M <- matrix(Y, d[1] * d[2], d[3])             # rows = model × framing cells
  g <- drop(M %*% c_i) / sum(c_i^2)             # c is centered, so no intercept term needed
  list(Y = array(M - outer(g - 1, c_i), d, dimnames(Y)),
       g = matrix(g, d[1], d[2], dimnames = dimnames(Y)[1:2]))
}
```

### Two-way decomposition (for gain spread and the HUMAN benchmark)

``` r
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
```

### One statistics function for estimates, bootstrap and leave-one-out

`self_stats(pick)` takes a set of developers (possibly with repeats) and
returns every quantity reported below. The point estimate is
`self_stats(devs)`; bootstrap draws resample `devs`; leave-one-out drops
one developer.

``` r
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
  prof <- colMeans(P_dev[pick, , drop = FALSE])        # developer-weighted cohort profile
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
```

``` r
est <- self_stats(devs)
L <- t(sapply(devs, function(k) self_stats(setdiff(devs, k))))   # leave one developer out
# resamples drawn serially, so results don't depend on the number of cores
picks <- replicate(params$n_boot, sample(devs, replace = TRUE), simplify = FALSE)
B <- do.call(rbind, mclapply(picks, self_stats, mc.cores = params$n_cores))
```

``` r
ci <- function(key, d = 2, M = B, e = est) {
  q <- quantile(M[, key], c(.025, .975))
  sprintf(paste0("%.", d, "f [%.", d, "f, %.", d, "f]"), e[[key]], q[1], q[2])
}
lo <- function(key, d = 2, M = L) sprintf(paste0("%.", d, "f–%.", d, "f"), min(M[, key]), max(M[, key]))
pb <- function(x) sprintf("%.3f", mean(x))
```

## 1\. Where the variance sits

``` r
comps <- c("model", "framing", "item", "model×framing", "model×item", "framing×item", "residual (m×f×i)")
knitr::kable(data.frame(
  component = comps,
  `raw share [95% CI]` = sapply(paste0("raw.", comps), ci, d = 3),
  `gain-equalized share [95% CI]` = sapply(paste0("eq.", comps), ci, d = 3),
  `raw variance` = sprintf("%.3f", est[paste0("rawvar.", comps)]),
  `gain-eq variance` = sprintf("%.3f", est[paste0("eqvar.", comps)]),
  check.names = FALSE), row.names = FALSE,
  caption = "Variance components of a single cell (variances in EV² units)")
```

| component        | raw share \[95% CI\]   | gain-equalized share \[95% CI\] | raw variance | gain-eq variance |
| :--------------- | :--------------------- | :------------------------------ | :----------- | :--------------- |
| model            | 0.068 \[0.046, 0.102\] | 0.076 \[0.050, 0.113\]          | 0.159        | 0.160            |
| framing          | 0.125 \[0.105, 0.153\] | 0.138 \[0.116, 0.170\]          | 0.290        | 0.290            |
| item             | 0.419 \[0.387, 0.457\] | 0.465 \[0.438, 0.502\]          | 0.974        | 0.980            |
| model×framing    | 0.078 \[0.060, 0.094\] | 0.087 \[0.066, 0.103\]          | 0.183        | 0.183            |
| model×item       | 0.105 \[0.085, 0.116\] | 0.049 \[0.035, 0.057\]          | 0.244        | 0.103            |
| framing×item     | 0.032 \[0.032, 0.043\] | 0.029 \[0.028, 0.037\]          | 0.075        | 0.060            |
| residual (m×f×i) | 0.172 \[0.140, 0.198\] | 0.156 \[0.123, 0.181\]          | 0.401        | 0.329            |

Variance components of a single cell (variances in EV² units)

``` r
fig_shares(res)
```

![](figures/01-report-fig-shares-1.png)<!-- -->

## 2\. The gate, gain and elevation

``` r
kq <- data.frame(key = c("gate_raw", "gate_eq", "mi_drop", "rel_raw", "rel_eq",
                         "elev_f_over_m", "pc1", "r_pc1", "gain_model", "gain_framing"),
  quantity = c("model×item / framing×item, raw",
               "model×item / framing×item, gain-equalized",
               "share of model×item removed by gain equalization",
               "stability of a model's framing-averaged profile, raw",
               "stability of a model's framing-averaged profile, gain-equalized",
               "elevation: framing main effect / model main effect",
               "model×item: share of its first component",
               "|r| of that component with the cohort profile",
               "gain: share of its spread due to model",
               "gain: share of its spread due to framing"))
kq$`estimate [95% CI]` <- sapply(kq$key, ci)
kq$`P_boot` <- c(paste("P(> 1) =", pb(B[, "gate_raw"] > 1)),
                 paste("P(> 1) =", pb(B[, "gate_eq"] > 1)),
                 paste("P(> .5) =", pb(B[, "mi_drop"] > .5)),
                 "", "", paste("P(> 1) =", pb(B[, "elev_f_over_m"] > 1)), "", "",
                 paste("P(model > framing) =", pb(B[, "gain_model"] > B[, "gain_framing"])), "")
kq$`leave-one-developer-out` <- sapply(kq$key, lo)
knitr::kable(kq[, -1], row.names = FALSE)
```

| quantity                                                        | estimate \[95% CI\] | P\_boot                     | leave-one-developer-out |
| :-------------------------------------------------------------- | :------------------ | :-------------------------- | :---------------------- |
| model×item / framing×item, raw                                  | 3.24 \[2.08, 3.49\] | P(\> 1) = 1.000             | 3.05–3.40               |
| model×item / framing×item, gain-equalized                       | 1.72 \[0.98, 1.80\] | P(\> 1) = 0.968             | 1.45–1.79               |
| share of model×item removed by gain equalization                | 0.58 \[0.48, 0.69\] | P(\> .5) = 0.943            | 0.56–0.63               |
| stability of a model’s framing-averaged profile, raw            | 0.79 \[0.75, 0.82\] |                             | 0.78–0.80               |
| stability of a model’s framing-averaged profile, gain-equalized | 0.65 \[0.60, 0.68\] |                             | 0.64–0.66               |
| elevation: framing main effect / model main effect              | 1.82 \[1.20, 2.66\] | P(\> 1) = 0.996             | 1.67–2.20               |
| model×item: share of its first component                        | 0.51 \[0.42, 0.64\] |                             | 0.49–0.57               |
| |r| of that component with the cohort profile                   | 0.98 \[0.95, 0.99\] |                             | 0.98–0.99               |
| gain: share of its spread due to model                          | 0.62 \[0.50, 0.69\] | P(model \> framing) = 1.000 | 0.60–0.64               |
| gain: share of its spread due to framing                        | 0.07 \[0.05, 0.12\] |                             | 0.06–0.08               |

``` r
fig_gate(res)
```

![](figures/01-report-fig-gate-1.png)<!-- -->

``` r
fig_gain_elev(res)
```

![](figures/01-report-fig-gain_elev-1.png)<!-- -->

“Stability of a model’s framing-averaged profile” is σ²(m×i) / (σ²(m×i)
+ σ²(m×f×i)/6): how much of a model’s own profile, averaged over the six
framings, would survive a different set of six framings like these. It
is descriptive, not a G coefficient.

## 3\. Developer nesting (lmer)

Models nested in developers, on framing-averaged cells (49 × 525; the
full 154k-cell fit with all framing terms was too slow in lme4). The
lmer residual is model × item within developer plus the framing-averaged
three-way term; the table subtracts σ²(m×f×i)/6 (from `vc3` on the same
resample) to leave model × item within developer. Bootstrapped on the
same developer resamples; a developer drawn twice counts as two
developers.

``` r
fit_nested <- function(A, devlab, modlab) {
  d <- data.frame(ev = as.vector(A), model = factor(rep(modlab, ncol(A))),
                  developer = factor(rep(devlab, ncol(A))),
                  adjective = factor(rep(colnames(A), each = nrow(A))))
  fit <- suppressMessages(lmer(ev ~ 1 + (1 | adjective) + (1 | developer) + (1 | developer:model) +
                (1 | adjective:developer), data = d, control = lmerControl(calc.derivs = FALSE)))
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
    out[paste0(ver, ".developer")] <- v[["developer"]]
    out[paste0(ver, ".model within developer")] <- v[["developer:model"]]
    out[paste0(ver, ".developer×item")] <- v[["adjective:developer"]]
    out[paste0(ver, ".model×item within developer")] <- v[["Residual"]] - res3 / 6
  }
  out
}
nk <- c("developer", "model within developer", "developer×item", "model×item within developer")
```

``` r
est_n <- nested_stats(devs)
L_n <- t(sapply(devs, function(k) nested_stats(setdiff(devs, k))))
BN <- do.call(rbind, mclapply(picks, nested_stats, mc.cores = params$n_cores))
```

``` r
knitr::kable(data.frame(
  component = nk,
  `raw variance [95% CI]` = sapply(paste0("raw.", nk), ci, d = 3, M = BN, e = est_n),
  `gain-equalized [95% CI]` = sapply(paste0("eq.", nk), ci, d = 3, M = BN, e = est_n),
  `gain-eq, leave-one-out` = sapply(paste0("eq.", nk), lo, d = 3, M = L_n),
  check.names = FALSE), row.names = FALSE,
  caption = "lmer (REML) variance components, framing-averaged cells, models nested in developers")
```

| component                   | raw variance \[95% CI\] | gain-equalized \[95% CI\] | gain-eq, leave-one-out |
| :-------------------------- | :---------------------- | :------------------------ | :--------------------- |
| developer                   | 0.073 \[0.000, 0.182\]  | 0.073 \[0.000, 0.181\]    | 0.000–0.094            |
| model within developer      | 0.139 \[0.098, 0.172\]  | 0.139 \[0.098, 0.179\]    | 0.130–0.198            |
| developer×item              | 0.035 \[0.000, 0.128\]  | 0.009 \[0.000, 0.042\]    | 0.005–0.022            |
| model×item within developer | 0.214 \[0.112, 0.270\]  | 0.096 \[0.033, 0.131\]    | 0.066–0.104            |

lmer (REML) variance components, framing-averaged cells, models nested
in developers

``` r
fig_nested(res)
```

![](figures/01-report-fig-nested-1.png)<!-- -->

*P*<sub>boot</sub>(model × item within developer \> developer × item):
raw 0.971, gain-equalized 0.957. *P*<sub>boot</sub>(model within
developer \> developer), raw: 0.855.

## 4\. Is the cohort profile dependable? (items as the object)

Developer-weighted cohort profile: average models within developer, then
developers with equal weight. Split the 13 developers at random into
halves (6 / 7) and correlate the two half-profiles; Spearman–Brown to
full length. Then the same with Hampson desirability partialled out (263
items), which asks whether the part of the profile that is *not*
desirability is dependable. The spread over random splits is the
uncertainty here (median and 5th–95th percentile).

``` r
sb <- function(r) 2 * r / (1 + r)
splits <- t(replicate(params$n_split, {
  h <- sample(devs, 6)
  a <- colMeans(P_dev[h, ]); b <- colMeans(P_dev[setdiff(devs, h), ])
  c(raw = cor(a, b), sdy_partialled = cor(resid_sdy(a), resid_sdy(b)))
}))
full <- colMeans(P_dev)
lodo_r <- sapply(devs, function(k) {
  p <- colMeans(P_dev[setdiff(devs, k), ])
  c(raw = cor(full, p), sdy_partialled = cor(resid_sdy(full), resid_sdy(p)))
})
```

``` r
qs <- function(x) sprintf("%.2f [%.2f, %.2f]", median(x), quantile(x, .05), quantile(x, .95))
knitr::kable(data.frame(
  profile = c("raw", "desirability partialled (263 items)"),
  `split-half r, median [5%, 95%]` = apply(splits, 2, qs),
  `Spearman–Brown of median` = sprintf("%.2f", sb(apply(splits, 2, median))),
  `leave-one-developer-out r with full, min` = sprintf("%.3f", apply(lodo_r, 1, min)),
  check.names = FALSE), row.names = FALSE)
```

| profile                             | split-half r, median \[5%, 95%\] | Spearman–Brown of median | leave-one-developer-out r with full, min |
| :---------------------------------- | :------------------------------- | :----------------------- | :--------------------------------------- |
| raw                                 | 0.99 \[0.98, 0.99\]              | 0.99                     | 0.999                                    |
| desirability partialled (263 items) | 0.92 \[0.88, 0.94\]              | 0.96                     | 0.994                                    |

Correlation of the cohort profile with Hampson desirability (263 items):
0.94 \[0.93, 0.94\] (developer bootstrap), leave-one-out 0.94–0.94.

Framing split (3 vs 3 framings, all 10 ways), for comparison: how much
does the profile depend on how you ask?

``` r
fs <- combn(6, 3)[, 1:10]
fr <- apply(fs, 2, function(s) {
  pa <- function(ff) colMeans(t(sapply(devs, function(k)
    colMeans(apply(Y[dev == k, ff, , drop = FALSE], c(1, 3), mean)))))
  a <- pa(s); b <- pa(setdiff(1:6, s))
  c(raw = cor(a, b), sdy_partialled = cor(resid_sdy(a), resid_sdy(b)))
})
```

``` r
knitr::kable(data.frame(profile = c("raw", "desirability partialled"),
                        `framing split-half r, min–max over the 10 splits` =
                          sprintf("%.2f–%.2f", apply(fr, 1, min), apply(fr, 1, max)),
                        check.names = FALSE), row.names = FALSE)
```

| profile                 | framing split-half r, min–max over the 10 splits |
| :---------------------- | :----------------------------------------------- |
| raw                     | 0.97–0.98                                        |
| desirability partialled | 0.81–0.88                                        |

## 5\. HUMAN benchmark

Respondent × item, one occasion, so respondent × item includes error (as
SELF’s model × item does within a single framing). Missing cells (0.18%)
filled with the item mean, as `pkit.load_human` does. Compared with SELF
in two forms: the `pda` framing alone (the same prompt format the humans
answered) and the framing average. HUMAN intervals bootstrap over
people; SELF intervals are the developer bootstrap.

``` r
H <- human
H[is.na(H)] <- matrix(colMeans(H, na.rm = TRUE), nrow(H), ncol(H), byrow = TRUE)[is.na(H)]
human_stats <- function(i) c(setNames(share(vc2(H[i, ])), paste0("raw.", tw)),
                             setNames(share(vc2(eq2(H[i, ]))), paste0("eq.", tw)))
est_h <- human_stats(seq_len(nrow(H)))
hpicks <- replicate(params$n_boot, sample(nrow(H), replace = TRUE), simplify = FALSE)
HB <- do.call(rbind, mclapply(hpicks, human_stats, mc.cores = params$n_cores))
h49 <- do.call(rbind, mclapply(replicate(params$n_boot, sample(nrow(H), 49), simplify = FALSE),
                               human_stats, mc.cores = params$n_cores))
```

``` r
row_ci <- function(prefix, M, e) sapply(paste0(prefix, tw), ci, d = 2, M = M, e = e)
b2 <- rbind(HUMAN                       = row_ci("raw.", HB, est_h),
            `HUMAN, gain-eq`            = row_ci("eq.", HB, est_h),
            `HUMAN, 49 random people`   = sapply(paste0("raw.", tw), function(k)
                                            qs(h49[, k])),
            `SELF pda`                  = row_ci("pda.raw.", B, est),
            `SELF pda, gain-eq`         = row_ci("pda.eq.", B, est),
            `SELF framing-avg`          = row_ci("avg.raw.", B, est),
            `SELF framing-avg, gain-eq` = row_ci("avg.eq.", B, est))
colnames(b2) <- tw
knitr::kable(b2, caption = paste("Two-way shares [95% CI]; the 49-people row is the median",
                                 "[5%, 95%] over random subsamples of 49"))
```

|                           | respondent          | item                | respondent×item (+error) |
| :------------------------ | :------------------ | :------------------ | :----------------------- |
| HUMAN                     | 0.02 \[0.02, 0.03\] | 0.56 \[0.54, 0.57\] | 0.42 \[0.41, 0.43\]      |
| HUMAN, gain-eq            | 0.02 \[0.02, 0.03\] | 0.58 \[0.57, 0.60\] | 0.39 \[0.38, 0.41\]      |
| HUMAN, 49 random people   | 0.02 \[0.01, 0.03\] | 0.56 \[0.51, 0.60\] | 0.42 \[0.38, 0.47\]      |
| SELF pda                  | 0.23 \[0.16, 0.27\] | 0.44 \[0.39, 0.54\] | 0.33 \[0.27, 0.36\]      |
| SELF pda, gain-eq         | 0.25 \[0.18, 0.30\] | 0.49 \[0.44, 0.59\] | 0.25 \[0.21, 0.28\]      |
| SELF framing-avg          | 0.13 \[0.10, 0.17\] | 0.66 \[0.63, 0.71\] | 0.21 \[0.17, 0.23\]      |
| SELF framing-avg, gain-eq | 0.14 \[0.11, 0.19\] | 0.74 \[0.71, 0.78\] | 0.12 \[0.09, 0.14\]      |

Two-way shares \[95% CI\]; the 49-people row is the median \[5%, 95%\]
over random subsamples of 49

``` r
fig_human(res)
```

![](figures/01-report-fig-human-1.png)<!-- -->

## Reading

Read the residual first: EVs are deterministic for a given prompt, so
the three-way term is not sampling noise. It is *this model’s answer to
this framing of this item*, and it is real behavior, just behavior that
doesn’t generalize over framings.

**1. The gate passes, narrowly once gain is removed.** Raw model × item
is 3.24 \[2.08, 3.49\] times framing × item (*P*<sub>boot</sub>(\> 1) =
1.000). With gain equalized it is 1.72 \[0.98, 1.80\]
(*P*<sub>boot</sub>(\> 1) = 0.968; leaving out one developer,
1.45–1.79). So models do have item profiles of their own beyond gain,
but they are about the size of the framing-specific profiles, and both
are smaller than the model × framing × item term. A model’s
framing-averaged profile is moderately stable across framings: 0.79
\[0.75, 0.82\] raw, 0.65 \[0.60, 0.68\] gain-equalized. Per-model level
claims are licensed for framing-averaged profiles, with that caveat; not
for single framings.

**2. Gain is most of model × item, and it is a model property.**
Equalizing gain removes 58% \[48%, 69%\] of the model × item variance.
The interaction’s first component takes 51% \[42%, 64%\] of it and is
the cohort profile (|r| = 0.98 \[0.95, 0.99\]). Of the spread in gain
across model × framing cells, 62% \[50%, 69%\] is due to the model and
7% \[5%, 12%\] to the framing. Elevation is the reverse: the framing
main effect is 1.82 \[1.20, 2.66\] times the model main effect
(*P*<sub>boot</sub>(\> 1) = 0.996, leave-one-out 1.67–2.20). This
matches the 2026-08-10 audit: how much a model agrees overall is set
largely by the question; how far it stretches good vs. bad is set by the
model.

**3. Profiles are model-specific, not developer-specific.** After gain
equalization, developer × item is 0.009 \[0.000, 0.042\] against 0.096
\[0.033, 0.131\] for model × item within developer (*P*<sub>boot</sub>
that the within-developer part is larger: 0.957). Before equalization
developer × item is 0.035 \[0.000, 0.128\], so part of gain is shared
within a developer. Elevation is partly developer-shared (developer
0.073 \[0.000, 0.182\] vs model within developer 0.139 \[0.098,
0.172\]). For profile *shape*, non-independence by developer matters
less than feared; for elevation and gain, it matters.

**4. The cohort profile is very dependable over developers; framing is
the bigger threat.** Developer split halves correlate 0.99 \[0.98,
0.99\] raw and 0.92 \[0.88, 0.94\] with desirability partialled (median
\[5%, 95%\]); no single developer moves the partialled profile
(leave-one-out r ≥ 0.994). Framing halves agree less on the
non-desirability part: 0.81–0.88. Step 3 (decomposing the cohort
profile) stands on firm ground, but should report which framings carry
which items.

**5. Against people: models differ far more in elevation; the profile
comparison is confounded.** Respondent main effect: HUMAN 2% \[2%, 3%\]
of cell variance, SELF (`pda` framing, the human format) 23% \[16%,
27%\]; the intervals are far apart. Respondent × item: HUMAN 42% \[41%,
43%\], SELF `pda` 33% \[27%, 36%\], 25% \[21%, 28%\] gain-equalized.
Gain equalization barely moves HUMAN (39% \[38%, 41%\]), so differences
in scale stretch are much larger among models than among people. Shares
in people do not depend on n (49 random people: 0.42 \[0.38, 0.47\]).
Caveat: human respondent × item includes occasion error, which these
data cannot separate, so the true human profile share is lower than
shown; how much lower needs a test–retest figure we don’t have on file.

**For the plan.** Step 3 next: the cohort profile is the most dependable
level object we have. Step 2’s response-style model needs elevation by
model × framing, not by model alone, and gain by model. Per-model
profiles are a secondary, modest object; report them framing-averaged.

*Exploratory throughout; nothing here is registered.*
