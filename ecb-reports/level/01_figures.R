# Figures for SELF level step 1, drawn from _cache/01_results.rds (made by 01_compute.R).
# Sourced by 01_summary.Rmd and 01_variance_decomp.Rmd; run directly to write
# figures/01-*.png and .svg without rendering a report:
#   Rscript 01_figures.R
suppressPackageStartupMessages({
  library(ggplot2); library(ggdist); library(patchwork)
})

load_results <- function(cache_dir = "_cache") {
  res <- readRDS(file.path(cache_dir, "01_results.rds"))
  now <- tools::md5sum(names(res$inputs_md5))
  if (!identical(unname(now), unname(res$inputs_md5)))
    stop("Inputs changed since 01_results.rds was made: rerun `Rscript 01_compute.R`.")
  res
}

# reference palette, categorical slots 1-3 (validated all-pairs, light surface)
col_ver <- c(raw = "#2a78d6", `gain-equalized` = "#eb6834")
col_human <- "#1baf7a"
ink2 <- "#52514e"; grid_col <- "#e6e5e1"

theme_lv <- function(base = 11) {
  theme_minimal(base_size = base) +
    theme(panel.grid.minor = element_blank(),
          panel.grid.major.y = element_blank(),
          panel.grid.major.x = element_line(colour = grid_col, linewidth = .4),
          axis.text = element_text(colour = ink2), axis.title = element_text(colour = ink2),
          plot.title = element_text(face = "bold", size = base + 1),
          plot.title.position = "plot",
          plot.subtitle = element_text(colour = ink2),
          plot.caption = element_text(colour = ink2, hjust = 0, size = base - 2),
          plot.caption.position = "plot",
          strip.text = element_text(face = "bold", hjust = 0),
          legend.position = "top", legend.justification = "left",
          legend.title = element_blank())
}

qlo <- function(x) quantile(x, .025, names = FALSE)
qhi <- function(x) quantile(x, .975, names = FALSE)
pct <- function(x) sprintf("%.0f%%", 100 * x)

comp_lab <- c(model = "model", framing = "framing", item = "adjective",
              `model×framing` = "model × framing", `model×item` = "model × adjective",
              `framing×item` = "framing × adjective",
              `residual (m×f×i)` = "model × framing × adjective")
comps <- names(comp_lab)

# shares from variance columns; framing fixed adds σ²mf/nf to model and σ²fi/nm to item
shares_from <- function(V, fixed, nf = 6, nm = 49) {
  V <- as.matrix(V); colnames(V) <- sub("^[a-z]+var\\.", "", colnames(V))
  if (fixed) {
    V[, "model"] <- V[, "model"] + V[, "model×framing"] / nf
    V[, "item"] <- V[, "item"] + V[, "framing×item"] / nm
  }
  V / rowSums(V)
}

## 1. Where the variance goes -------------------------------------------------------------
fig_shares <- function(res) {
  out <- list()
  for (ver in c("raw", "eq")) for (fixed in c(FALSE, TRUE)) {
    k <- paste0(ver, "var.", comps)
    e <- shares_from(t(res$est[k]), fixed); b <- shares_from(res$B[, k], fixed)
    colnames(e) <- colnames(b) <- comps
    out[[length(out) + 1]] <- data.frame(
      component = comps, est = e[1, ], lo = apply(b, 2, qlo), hi = apply(b, 2, qhi),
      version = if (ver == "raw") "raw" else "gain-equalized",
      framing = if (fixed) "framing treated as fixed" else "framing treated as random")
  }
  d <- do.call(rbind, out)
  d$component <- factor(comp_lab[d$component], rev(comp_lab))
  d$version <- factor(d$version, names(col_ver))
  d$framing <- factor(d$framing, c("framing treated as random", "framing treated as fixed"))
  ggplot(d, aes(est, component, colour = version)) +
    geom_linerange(aes(xmin = lo, xmax = hi), linewidth = 1.1,
                   position = position_dodge(width = .6)) +
    geom_point(size = 2.4, position = position_dodge(width = .6)) +
    facet_wrap(~framing) +
    scale_colour_manual(values = col_ver, guide = guide_legend(reverse = TRUE)) +
    scale_x_continuous(labels = function(x) pct(x), limits = c(0, NA),
                       expand = expansion(mult = c(0, .05))) +
    labs(title = "Where the variance of a single SELF answer goes",
         subtitle = "Share of cell variance (49 models × 6 framings × 525 adjectives, EV on 1–7)",
         x = "share of variance (95% family-bootstrap interval)", y = NULL,
         caption = paste0("Treating framing as fixed moves only the model and adjective rows; ",
                          "the interactions and the gate are unchanged.")) +
    theme_lv()
}

## 2. The gate ---------------------------------------------------------------------------
fig_gate <- function(res) {
  pg <- colMeans(res$B[, c("gate_raw", "gate_eq")] > 1)
  vers <- c(gate_raw = sprintf("raw\n%.2f, P(>1) = %.2f", res$est[["gate_raw"]], pg[[1]]),
            gate_eq = sprintf("gain-equalized\n%.2f, P(>1) = %.2f", res$est[["gate_eq"]], pg[[2]]))
  cols <- setNames(unname(col_ver), vers)
  d <- do.call(rbind, lapply(names(vers), function(k)
    data.frame(version = vers[[k]], value = res$B[, k])))
  e <- data.frame(version = vers, value = res$est[names(vers)])
  l <- do.call(rbind, lapply(names(vers), function(k)
    data.frame(version = vers[[k]], value = res$L[, k])))
  lv <- rev(unname(vers))            # raw on top
  d$version <- factor(d$version, lv); e$version <- factor(e$version, lv)
  l$version <- factor(l$version, lv)
  ggplot(d, aes(value, version, fill = version, colour = version)) +
    geom_vline(xintercept = 1, colour = ink2, linetype = 2) +
    stat_slab(alpha = .35, colour = NA, height = .8, normalize = "groups") +
    geom_point(data = l, aes(y = version), shape = 124, size = 4, alpha = .8,
               position = position_nudge(y = -.12)) +
    geom_point(data = e, size = 3.5, shape = 21, fill = "white", stroke = 1.4) +
    scale_fill_manual(values = cols, guide = "none") +
    scale_colour_manual(values = cols, guide = "none") +
    scale_x_log10(breaks = c(.5, 1, 1.5, 2, 3, 4, 6)) +
    annotate("text", x = .97, y = Inf, vjust = 1.5, hjust = 1, size = 3, colour = ink2,
             label = "models differ\nless than framings") +
    labs(title = "The gate: do models have item profiles of their own?",
         subtitle = "σ²(model × adjective) / σ²(framing × adjective); above 1, models differ more than framings",
         x = "ratio (log scale)", y = NULL,
         caption = paste0("Open circle: estimate on all ", length(res$devs), " families. Shaded: 1,000 family-bootstrap",
                         " ratios. Ticks: leaving out\none family at a time. With ", length(res$devs), " clusters the bootstrap ",
                         "is skewed against the estimate; trust the ticks.")) +
    theme_lv() + theme(axis.text.y = element_text(hjust = 0, colour = "black"))
}

## 3. Gain belongs to the model, elevation to the framing ---------------------------------
fig_gain_elev <- function(res) {
  d <- res$cells
  d$framing <- factor(d$framing, res$framings)
  one <- function(var, ylab, title, sh) {
    m <- aggregate(d[[var]], list(framing = d$framing), mean)
    d$rank <- ave(d[[var]], d$model, FUN = mean)
    ggplot(d, aes(framing, .data[[var]], group = model, colour = rank)) +
      geom_line(alpha = .7, linewidth = .45) +
      geom_point(alpha = .7, size = .8) +
      scale_colour_gradient(low = "#c6dbf5", high = "#0d3f80", guide = "none") +
      geom_line(data = m, aes(framing, x, group = 1), colour = "black", linewidth = 1.1,
                inherit.aes = FALSE) +
      geom_point(data = m, aes(framing, x), colour = "black", size = 2.2, inherit.aes = FALSE) +
      labs(title = title, x = NULL, y = ylab,
           subtitle = sprintf("of its spread: model %s, framing %s, the rest model × framing",
                              pct(sh[1]), pct(sh[2]))) +
      theme_lv(10) +
      theme(panel.grid.major.y = element_line(colour = grid_col, linewidth = .4),
            panel.grid.major.x = element_blank(),
            axis.text.x = element_text(angle = 30, hjust = 1))
  }
  (one("gain", "gain (slope on the cohort profile)", "Gain: models keep their rank",
       res$gain_shares) |
     one("elevation", "elevation (mean EV over 525 adjectives)", "Elevation: framing moves every model",
         res$elev_shares)) +
    plot_annotation(
      title = "Gain is a property of the model; elevation mostly of the question",
      caption = paste("One line per model across the six framings, shaded by that model's mean",
                      "(light = low, dark = high). Black: cohort mean.\nIf a quantity belongs to",
                      "the model, the shades stay sorted from bottom to top in every framing."),
      theme = theme_lv())
}

## 4. Family nesting ------------------------------------------------------------------
fig_nested <- function(res) {
  d <- do.call(rbind, lapply(c("raw", "eq"), function(ver) {
    k <- paste0(ver, ".", res$nk)
    data.frame(component = res$nk, est = res$est_n[k], lo = apply(res$BN[, k], 2, qlo),
               hi = apply(res$BN[, k], 2, qhi),
               version = if (ver == "raw") "raw" else "gain-equalized")
  }))
  d$component <- factor(gsub("item", "adjective", gsub("×", " × ", d$component)),
                        rev(gsub("item", "adjective", gsub("×", " × ", res$nk))))
  d$version <- factor(d$version, names(col_ver))
  ggplot(d, aes(est, component, colour = version)) +
    geom_linerange(aes(xmin = pmax(lo, 0), xmax = hi), linewidth = 1.1,
                   position = position_dodge(width = .6)) +
    geom_point(size = 2.4, position = position_dodge(width = .6)) +
    scale_colour_manual(values = col_ver, guide = guide_legend(reverse = TRUE)) +
    scale_x_continuous(limits = c(0, NA), expand = expansion(mult = c(0, .05))) +
    labs(title = "Profiles are model-specific, not family-specific",
         subtitle = paste("Models nested in", length(res$devs), "families (lmer, framing-averaged answers)"),
         x = "variance (EV², 95% family-bootstrap interval)", y = NULL,
         caption = paste("Bottom two rows: item profiles. After gain is equalized, models from the",
                         "same family share little profile.\nTop two rows: elevation, which",
                         "families do partly share.")) +
    theme_lv()
}

## 5. Against people ---------------------------------------------------------------------
fig_human <- function(res) {
  tw <- res$tw
  mk <- function(set, M, e, pre, ver) data.frame(
    set = set, version = ver, component = tw, est = e[paste0(pre, tw)],
    lo = apply(M[, paste0(pre, tw)], 2, qlo), hi = apply(M[, paste0(pre, tw)], 2, qhi))
  d <- rbind(mk("HUMAN (700 people)", res$HB, res$est_h, "raw.", "raw"),
             mk("HUMAN (700 people)", res$HB, res$est_h, "eq.", "gain-equalized"),
             mk("SELF, pda framing", res$B, res$est, "pda.raw.", "raw"),
             mk("SELF, pda framing", res$B, res$est, "pda.eq.", "gain-equalized"),
             mk("SELF, framing average", res$B, res$est, "avg.raw.", "raw"),
             mk("SELF, framing average", res$B, res$est, "avg.eq.", "gain-equalized"))
  lab <- c(respondent = "respondent (elevation)", item = "adjective",
           `respondent×item (+error)` = "respondent × adjective (+ error)")
  d$component <- factor(lab[d$component], lab)
  d$set <- factor(d$set, rev(unique(d$set)))
  d$version <- factor(d$version, names(col_ver))
  ggplot(d, aes(est, set, colour = version)) +
    geom_linerange(aes(xmin = lo, xmax = hi), linewidth = 1.1,
                   position = position_dodge(width = .6)) +
    geom_point(size = 2.4, position = position_dodge(width = .6)) +
    facet_wrap(~component, nrow = 1) +
    scale_colour_manual(values = col_ver, guide = guide_legend(reverse = TRUE)) +
    scale_x_continuous(labels = function(x) pct(x), limits = c(0, NA),
                       expand = expansion(mult = c(0, .08))) +
    labs(title = "Against people: models differ far more in elevation and in gain",
         subtitle = "Same two-way split (respondent × adjective) for people and for models",
         x = "share of variance (95% bootstrap interval: people for HUMAN, families for SELF)",
         y = NULL,
         caption = paste("Human respondent × adjective includes occasion error, which these data",
                         "cannot separate, so the human profile share is an upper bound.")) +
    theme_lv() + theme(panel.spacing.x = unit(1.2, "lines"))
}

fig_sizes <- list(shares = c(9, 4.6), gate = c(8, 3.6), gain_elev = c(9, 4.4),
                  nested = c(8, 3.4), human = c(10, 3.4))

if (sys.nframe() == 0) {          # run as a script: write all figures
  res <- load_results()
  dir.create("figures", showWarnings = FALSE)
  figs <- list(shares = fig_shares, gate = fig_gate, gain_elev = fig_gain_elev,
               nested = fig_nested, human = fig_human)
  for (n in names(figs)) for (ext in c("png", "svg")) {
    ggsave(sprintf("figures/01-%s.%s", n, ext), figs[[n]](res),
           width = fig_sizes[[n]][1], height = fig_sizes[[n]][2], dpi = 200, bg = "white")
  }
  message("wrote figures/01-*.png and .svg")
}
