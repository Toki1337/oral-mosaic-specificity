options(bitmapType = "cairo")
suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(tidyr)
  library(readr)
  library(ggrepel)
  library(cowplot)
  library(grid)
})

# Resolve repository root from script path or working directory
args_all <- commandArgs(trailingOnly = FALSE)
file_arg <- grep("^--file=", args_all, value = TRUE)
if (length(file_arg) > 0) {
  script_dir <- dirname(normalizePath(sub("^--file=", "", file_arg[1]), mustWork = TRUE))
  ROOT_DIR <- normalizePath(file.path(script_dir, ".."), mustWork = TRUE)
} else {
  ROOT_DIR <- normalizePath(getwd(), mustWork = TRUE)
}
RES_DIR <- file.path(ROOT_DIR, "results")
FIG_DIR <- file.path(ROOT_DIR, "figures")

dir.create(FIG_DIR, showWarnings = FALSE, recursive = TRUE)

W_MM <- 170.0
W_IN <- W_MM / 25.4
grDevices::pdf(NULL)

PAL <- c(
  "Naive all reportable" = "#4D4D4D",
  "Naive core-7" = "#D95F02",
  "Tier A + TP53" = "#7570B3",
  "TP53 only" = "#E6AB02",
  "Background-aware Tier A" = "#1B9E77",
  "Optimised (FP \u2264 5%)" = "#2A78D6",
  "Optimised (FP \u2264 1%)" = "#1B9E77"
)

PAL_LABS <- c(
  "Naive all reportable" = "Naive all reportable",
  "Naive core-7" = "Naive core-7",
  "Tier A + TP53" = expression("Tier A + " * italic("TP53")),
  "TP53 only" = expression(italic("TP53") * " only"),
  "Background-aware Tier A" = "Background-aware Tier A",
  "Optimised (FP \u2264 5%)" = "Optimised (FP \u2264 5%)",
  "Optimised (FP \u2264 1%)" = "Optimised (FP \u2264 1%)"
)

to_sup_int <- function(n) {
  sup_map <- c("-" = "\u207b", "0" = "\u2070", "1" = "\u00b9", "2" = "\u00b2", "3" = "\u00b3",
               "4" = "\u2074", "5" = "\u2075", "6" = "\u2076", "7" = "\u2077", "8" = "\u2078", "9" = "\u2079")
  chars <- strsplit(as.character(n), "")[[1]]
  paste0(sup_map[chars], collapse = "")
}

theme_pub <- function(base_size = 8.2) {
  theme_minimal(base_size = base_size, base_family = "sans") +
    theme(
      panel.background = element_rect(fill = "#FFFFFF", color = NA),
      plot.background = element_rect(fill = "#FFFFFF", color = NA),
      panel.grid.major = element_line(color = "#E8E8E4", linewidth = 0.28),
      panel.grid.minor = element_blank(),
      axis.line = element_line(color = "#52514E", linewidth = 0.36),
      axis.ticks = element_line(color = "#52514E", linewidth = 0.32),
      axis.ticks.length = unit(2.2, "pt"),
      axis.title = element_text(color = "#0B0B0B", size = 8.8, lineheight = 1.05),
      axis.text = element_text(color = "#282828", size = 7.2, lineheight = 1.02),
      plot.title.position = "plot",
      plot.title = element_text(color = "#0B0B0B", size = 8.5, face = "bold", hjust = 0,
                                lineheight = 1.08, margin = margin(b = 3.5)),
      plot.subtitle = element_text(color = "#333333", size = 6.9, hjust = 0,
                                   lineheight = 1.08, margin = margin(b = 3.5)),
      legend.background = element_blank(),
      legend.key = element_blank(),
      legend.title = element_text(size = 7.2, face = "bold", color = "#111111"),
      legend.text = element_text(size = 7.0, color = "#222222", lineheight = 1.04),
      plot.margin = margin(5.5, 7.5, 5.0, 6.5)
    )
}

save_fig <- function(p, fig_num, h_mm) {
  pdf_path <- file.path(FIG_DIR, sprintf("Figure%d.pdf", fig_num))
  grDevices::cairo_pdf(pdf_path, width = W_IN, height = h_mm / 25.4,
                       family = "sans", bg = "#FFFFFF")
  print(p)
  grDevices::dev.off()
}

# Figure 1: Buccal swab and single-molecule specificity ceiling
f1 <- read_tsv(file.path(RES_DIR, "swab_fp_vs_lod.tsv"), show_col_types = FALSE) %>%
  filter(specimen_k == 1) %>%
  mutate(panel = factor(panel, levels = c(
    "Naive all reportable", "Naive core-7", "Tier A + TP53", "TP53 only", "Background-aware Tier A"
  )))

p1a <- ggplot(f1, aes(x = LoD * 100, y = FP * 100, color = panel, fill = panel)) +
  geom_ribbon(aes(ymin = FP_lo * 100, ymax = FP_hi * 100), alpha = 0.14, color = NA) +
  geom_line(linewidth = 0.80) +
  geom_point(shape = 16, size = 1.75) +
  scale_x_log10(breaks = c(0.1, 0.2, 0.5, 1, 2, 5),
                labels = c("0.1", "0.2", "0.5", "1", "2", "5")) +
  scale_y_continuous(limits = c(0, 102), breaks = seq(0, 100, 20)) +
  scale_color_manual(values = PAL, guide = "none") +
  scale_fill_manual(values = PAL, guide = "none") +
  labs(
    title = "A  Buccal swab/brush false-positive rate",
    x = "Assay limit of detection (VAF, %)",
    y = "Healthy adults positive (%)"
  ) +
  theme_pub()

sm1 <- read_tsv(file.path(RES_DIR, "single_molecule_fp.tsv"), show_col_types = FALSE)
Ds <- 10^seq(log10(30), log10(15000), length.out = 100)
sm_curve <- sm1 %>%
  rowwise() %>%
  do(tibble(
    panel = .$panel,
    D = Ds,
    pos_pct = 100 * (1 - exp(-Ds * (.$mutant_molecules_per_1000GE / 1000)))
  )) %>%
  ungroup() %>%
  mutate(panel = factor(panel, levels = levels(f1$panel)))

p1b <- ggplot(sm_curve, aes(x = D, y = pos_pct, color = panel)) +
  geom_line(linewidth = 0.80) +
  scale_x_log10(
    breaks = c(30, 100, 300, 1000, 3000, 10000),
    labels = c("30", "100", "300", "1,000", "3,000", "10,000")
  ) +
  scale_y_continuous(limits = c(0, 102), breaks = seq(0, 100, 20)) +
  scale_color_manual(values = PAL, guide = "none") +
  labs(
    title = "B  Single-molecule sensitivity regime",
    x = "Genome equivalents interrogated (GE)",
    y = "Healthy adults with \u22651 mut. mol. (%)"
  ) +
  theme_pub()

site_df <- read_tsv(file.path(RES_DIR, "single_site_overdispersion.tsv"), show_col_types = FALSE) %>%
  mutate(
    lbl = case_when(
      key %in% c("17:7578406:C>T", "17:7577120:C>T", "17:7577094:G>A",
                 "5:1295250:G>A", "5:1295228:G>A", "3:178952085:A>G",
                 "9:139412282:C>T", "7:6441974:C>T") ~ sprintf("italic('%s')~'%s'", gene, ifelse(is.na(aa), key, aa)),
      TRUE ~ NA_character_
    ),
    site_grp = factor(
      ifelse(!is.na(lbl), "Highlighted driver / hotspot site", "Other recurrent site (\u22655 donors)"),
      levels = c("Highlighted driver / hotspot site", "Other recurrent site (\u22655 donors)")
    ),
    nx = case_when(
      key == "5:1295228:G>A" ~ 4.6,
      key == "5:1295250:G>A" ~ 5.0,
      key == "3:178952085:A>G" ~ -1.2,
      key == "17:7577094:G>A" ~ -3.4,
      key == "17:7578406:C>T" ~ -6.2,
      key == "17:7577120:C>T" ~ 3.8,
      key == "7:6441974:C>T" ~ -2.0,
      key == "9:139412282:C>T" ~ -6.8,
      TRUE ~ 0
    ),
    ny = case_when(
      key == "5:1295228:G>A" ~ -1.8,
      key == "5:1295250:G>A" ~ -0.8,
      key == "3:178952085:A>G" ~ 4.0,
      key == "17:7577094:G>A" ~ 3.4,
      key == "17:7578406:C>T" ~ 3.8,
      key == "17:7577120:C>T" ~ -2.6,
      key == "7:6441974:C>T" ~ -3.4,
      key == "9:139412282:C>T" ~ 6.2,
      TRUE ~ 0
    )
  )
med_ratio <- median(site_df$obs_over_pois)

p1c <- ggplot(site_df, aes(x = pois_prev * 100, y = obs_prev * 100)) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "#52514E", linewidth = 0.50) +
  geom_point(data = filter(site_df, is.na(lbl)), color = "#8DA0CB", alpha = 0.60, shape = 16, size = 1.50) +
  geom_point(data = filter(site_df, !is.na(lbl)), color = "#D95F02", alpha = 1.0, shape = 16, size = 2.15) +
  geom_text_repel(
    data = filter(site_df, !is.na(lbl)),
    aes(label = lbl),
    parse = TRUE,
    nudge_x = filter(site_df, !is.na(lbl))$nx,
    nudge_y = filter(site_df, !is.na(lbl))$ny,
    size = 2.40, color = "#0B0B0B", box.padding = 0.42, point.padding = 0.24,
    force = 3.0, force_pull = 0.35, max.overlaps = Inf, seed = 42,
    min.segment.length = 0, segment.color = "#4A4945", segment.size = 0.30
  ) +
  annotate(
    "text", x = 0.8, y = 28.8, hjust = 0, vjust = 1, size = 2.50, color = "#222222",
    label = sprintf("n = %s sites (\u22655 donors)\nWithin-site obs/Poisson = %.3f",
                    format(nrow(site_df), big.mark = ","), med_ratio)
  ) +
  scale_x_continuous(breaks = seq(0, 30, 5)) +
  scale_y_continuous(breaks = seq(0, 30, 5)) +
  coord_cartesian(xlim = c(0, 30), ylim = c(0, 30)) +
  labs(
    title = "C  Single-site carrier vs molecule Poisson",
    x = "Single-molecule Poisson expectation (%)",
    y = "Observed donor carrier rate (%)"
  ) +
  theme_pub()

p1_leg_ab <- get_legend(
  ggplot(f1, aes(x = LoD * 100, y = FP * 100, color = panel, fill = panel)) +
    geom_ribbon(aes(ymin = FP_lo * 100, ymax = FP_hi * 100), alpha = 0.18, color = NA) +
    geom_line(linewidth = 0.85) +
    geom_point(shape = 16, size = 1.9) +
    scale_color_manual(values = PAL, labels = PAL_LABS[levels(f1$panel)], name = "Panels A\u2013B: Assay reporting rule") +
    scale_fill_manual(values = PAL, labels = PAL_LABS[levels(f1$panel)], name = "Panels A\u2013B: Assay reporting rule") +
    theme_pub() +
    theme(legend.position = "right", legend.key.height = unit(0.42, "cm"),
          legend.key.width = unit(0.65, "cm"), legend.margin = margin(2, 4, 4, 4),
          legend.text = element_text(hjust = 0, size = 7.0))
)

p1_leg_c <- get_legend(
  ggplot(site_df, aes(x = pois_prev * 100, y = obs_prev * 100, color = site_grp)) +
    geom_point(shape = 16, size = 2.2) +
    scale_color_manual(
      values = c(
        "Highlighted driver / hotspot site" = "#D95F02",
        "Other recurrent site (\u22655 donors)" = "#8DA0CB"
      ),
      name = "Panel C: Recurrent SNV sites (dashed = 1:1)"
    ) +
    theme_pub() +
    theme(legend.position = "right", legend.key.height = unit(0.40, "cm"),
          legend.key.width = unit(0.50, "cm"), legend.margin = margin(2, 4, 2, 4))
)

p1_leg_box <- ggdraw() +
  draw_grob(
    grid::roundrectGrob(x = 0.50, y = 0.50, width = 0.94, height = 0.90,
                        r = unit(4, "pt"),
                        gp = grid::gpar(fill = "#FAFAFA", col = "#DCDCDC", lwd = 0.65))
  ) +
  draw_plot(plot_grid(p1_leg_ab, p1_leg_c, ncol = 1, align = "v", rel_heights = c(1.45, 1.0)),
            x = 0.05, y = 0.06, width = 0.90, height = 0.88)

fig1 <- plot_grid(
  plot_grid(p1a, p1b, ncol = 2, rel_widths = c(1.0, 1.0), align = "hv", axis = "tblr"),
  plot_grid(p1c, p1_leg_box, ncol = 2, rel_widths = c(1.14, 0.86)),
  ncol = 1, rel_heights = c(1.0, 1.04)
)
save_fig(fig1, 1, 148.0)

# Figure 2: Signal-to-background map and marker-unit tiering
tu <- read_tsv(file.path(RES_DIR, "unit_likelihood_ratios.tsv"), show_col_types = FALSE)
tu <- tu %>%
  mutate(
    tier_lbl = case_when(
      tier == "Tier A" ~ "Tier A: High signal-to-background",
      tier == "Tier B" ~ "Tier B: Threshold-dependent",
      TRUE ~ "Tier C: Background-dominated"
    ),
    tier_lbl = factor(tier_lbl, levels = c(
      "Tier A: High signal-to-background",
      "Tier B: Threshold-dependent",
      "Tier C: Background-dominated"
    )),
    bg_plot = pmax(molec_per_1000GE, 0.008),
    prev_pct = prev * 100
  )

extra_c <- c("PPM1D:trunc", "CHEK2:trunc", "ATM:trunc", "NOTCH1:hotspot", "RAC1:hotspot", "NOTCH2:trunc")
d2 <- tu %>%
  filter(prev >= 0.02 | unit %in% extra_c) %>%
  mutate(
    clean_lbl = sub("^([^:]+):(.*)$", "italic('\\1')~'\\2'", unit),
    nx = case_when(
      unit == "TERT:promoter" ~ -0.06,
      unit == "PIK3CA:hotspot" ~ -0.34,
      unit == "FAT1:trunc" ~ 0.24,
      unit == "TP53:trunc" ~ -0.18,
      unit == "TP53:mis" ~ -0.18,
      unit == "NOTCH1:trunc" ~ -0.06,
      unit == "EPHA2:trunc" ~ 0.10,
      unit == "AJUBA:trunc" ~ 0.24,
      unit == "NSD1:trunc" ~ -0.22,
      unit == "RASA1:trunc" ~ -0.22,
      unit == "FAT2:trunc" ~ -0.10,
      unit == "EP300:trunc" ~ 0.14,
      unit == "FBXW7:hotspot" ~ -0.20,
      unit == "TGFBR2:trunc" ~ -0.26,
      unit == "FBXW7:trunc" ~ 0.30,
      TRUE ~ 0
    ),
    ny = case_when(
      unit == "TERT:promoter" ~ 0.18,
      unit == "PIK3CA:hotspot" ~ 0.14,
      unit == "FAT1:trunc" ~ 0.22,
      unit == "TP53:trunc" ~ 0.16,
      unit == "TP53:mis" ~ 0.14,
      unit == "NOTCH1:trunc" ~ -0.20,
      unit == "EPHA2:trunc" ~ 0.14,
      unit == "AJUBA:trunc" ~ -0.10,
      unit == "NSD1:trunc" ~ 0.22,
      unit == "RASA1:trunc" ~ 0.05,
      unit == "FAT2:trunc" ~ -0.18,
      unit == "EP300:trunc" ~ -0.18,
      unit == "FBXW7:hotspot" ~ -0.16,
      unit == "TGFBR2:trunc" ~ 0.14,
      unit == "FBXW7:trunc" ~ -0.03,
      TRUE ~ 0
    )
  )
d2_bg <- tu %>%
  filter(prev > 0 & !(prev >= 0.02 | unit %in% extra_c))

bg_seq <- 10^seq(log10(0.008), log10(30), length.out = 100)
iso_df <- bind_rows(
  tibble(bg = bg_seq, prev_pct = 100 * 1.0 * (1 - exp(-bg_seq - 1 / 1042)), lr_lab = "LR = 1"),
  tibble(bg = bg_seq, prev_pct = 100 * 0.15 * (1 - exp(-bg_seq - 1 / 1042)), lr_lab = "LR = 0.15")
) %>% filter(prev_pct <= 82 & prev_pct >= 0.18)

p2a <- ggplot(d2, aes(x = bg_plot, y = prev_pct, color = tier_lbl)) +
  geom_line(data = iso_df, aes(x = bg, y = prev_pct, group = lr_lab),
            inherit.aes = FALSE, linetype = "dashed", color = "#B5B3AB", linewidth = 0.45) +
  annotate("text", x = 1.65, y = 66, label = "LR = 1", size = 2.45, color = "#66645E", angle = 14) +
  annotate("text", x = 16.5, y = 4.6, label = "LR = 0.15", size = 2.45, color = "#66645E", angle = 0) +
  geom_point(data = d2_bg, shape = 16, size = 1.50, alpha = 0.32, show.legend = FALSE) +
  geom_point(shape = 16, size = 2.50) +
  geom_text_repel(
    aes(label = clean_lbl),
    parse = TRUE,
    nudge_x = d2$nx,
    nudge_y = d2$ny,
    size = 2.40, color = "#0B0B0B",
    box.padding = 0.30, point.padding = 0.20,
    max.overlaps = Inf, force = 2.1, seed = 42,
    min.segment.length = 0, segment.color = "#5E5C56", segment.size = 0.30,
    show.legend = FALSE
  ) +
  scale_x_log10(
    breaks = c(0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30),
    labels = c("0.01", "0.03", "0.1", "0.3", "1", "3", "10", "30")
  ) +
  scale_y_log10(
    limits = c(0.17, 88),
    breaks = c(0.2, 0.5, 1, 2, 5, 10, 20, 50),
    labels = c("0.2", "0.5", "1", "2", "5", "10", "20", "50")
  ) +
  scale_color_manual(
    breaks = levels(tu$tier_lbl),
    values = c(
      "Tier A: High signal-to-background" = "#1B9E77",
      "Tier B: Threshold-dependent" = "#2A78D6",
      "Tier C: Background-dominated" = "#D95F02"
    ),
    name = NULL,
    guide = guide_legend(override.aes = list(size = 2.6))
  ) +
  labs(
    title = "A  OSCC prevalence vs normal-epithelium background",
    x = "Normal oral background (mutant molecules per 1,000 GE)",
    y = "OSCC carrying marker (%)"
  ) +
  theme_pub() +
  theme(legend.position = c(0.19, 0.88), legend.key.height = unit(0.35, "cm"))

key_units <- c(
  "CDKN2A:trunc", "NFE2L2:hotspot", "HRAS:hotspot", "FBXW7:hotspot", "TERT:promoter",
  "PIK3CA:hotspot", "CASP8:trunc", "CDKN2A:mis", "TP53:mis", "TP53:trunc",
  "FAT1:trunc", "KMT2D:trunc", "NOTCH1:trunc", "NOTCH2:trunc", "PPM1D:trunc", "CHEK2:trunc"
)
d2b <- tu %>%
  filter(unit %in% key_units) %>%
  select(unit, tier_lbl, LR_single_mol_1000GE, `LR@0.2%`, `LR@1%`) %>%
  pivot_longer(cols = c(LR_single_mol_1000GE, `LR@0.2%`, `LR@1%`),
               names_to = "regime", values_to = "LR") %>%
  mutate(
    regime = recode(regime,
      "LR_single_mol_1000GE" = "Single-molecule (1,000 GE)",
      "LR@0.2%" = "Swab LoD 0.2% VAF",
      "LR@1%" = "Swab LoD 1.0% VAF"
    ),
    regime = factor(regime, levels = c("Single-molecule (1,000 GE)", "Swab LoD 0.2% VAF", "Swab LoD 1.0% VAF")),
    clean_lbl = factor(gsub(":", " ", unit), levels = rev(gsub(":", " ", key_units)))
  )

p2b <- ggplot(d2b, aes(x = LR, y = clean_lbl, color = regime, shape = regime)) +
  geom_vline(xintercept = 1, linetype = "dashed", color = "#52514E", linewidth = 0.50) +
  geom_line(aes(group = clean_lbl), color = "#D0CEC7", linewidth = 0.60) +
  geom_point(size = 2.25) +
  scale_x_log10(
    breaks = c(0.003, 0.01, 0.1, 1, 10, 100),
    labels = c("0.003", "0.01", "0.1", "1", "10", "100")
  ) +
  scale_y_discrete(labels = function(x) parse(text = sub("^(\\S+)\\s+(.*)$", "italic('\\1')~'\\2'", x))) +
  scale_color_manual(
    values = c(
      "Single-molecule (1,000 GE)" = "#D95F02",
      "Swab LoD 0.2% VAF" = "#2A78D6",
      "Swab LoD 1.0% VAF" = "#1B9E77"
    ),
    name = NULL
  ) +
  scale_shape_manual(
    values = c("Single-molecule (1,000 GE)" = 16, "Swab LoD 0.2% VAF" = 17, "Swab LoD 1.0% VAF" = 15),
    name = NULL
  ) +
  labs(
    title = "B  Likelihood-ratio rescue across VAF thresholds",
    x = "Positive likelihood ratio (OSCC prevalence / normal FP)",
    y = NULL
  ) +
  theme_pub() +
  theme(legend.position = c(0.22, 0.84), legend.key.height = unit(0.36, "cm"),
        axis.text.y = element_text(size = 7.1))

fig2 <- plot_grid(p2a, p2b, ncol = 1, rel_heights = c(1.12, 1.0))
save_fig(fig2, 2, 164.0)

# Figure 3: Whole-mouth oral-rinse dilution frontier
rinse_df <- read_tsv(file.path(RES_DIR, "rinse_frontier.tsv"), show_col_types = FALSE) %>%
  filter(k == 30) %>%
  mutate(
    panel_short = recode(panel,
      "Naive core-7" = "Naive core-7",
      "TP53 only" = "TP53 only",
      "Optimised (FP<=0.05; trained MSK)" = "Optimised (FP \u2264 5%)",
      "Optimised (FP<=0.01; trained MSK)" = "Optimised (FP \u2264 1%)"
    )
  ) %>%
  filter(panel_short %in% c("Naive core-7", "TP53 only", "Optimised (FP \u2264 5%)", "Optimised (FP \u2264 1%)")) %>%
  mutate(panel_short = factor(panel_short, levels = c(
    "Naive core-7", "TP53 only", "Optimised (FP \u2264 5%)", "Optimised (FP \u2264 1%)"
  )))

rinse_long <- rinse_df %>%
  select(LoD, cohort, panel_short, sens, FP) %>%
  pivot_longer(cols = c(sens, FP), names_to = "metric", values_to = "val") %>%
  mutate(metric = factor(
    recode(metric, "sens" = "Tumour sensitivity", "FP" = "Healthy false positives"),
    levels = c("Tumour sensitivity", "Healthy false positives")
  ))

plot_rinse_panel <- function(coh, title_txt, sub_txt, show_y = TRUE) {
  ggplot(filter(rinse_long, cohort == coh),
         aes(x = LoD * 100, y = val * 100, color = panel_short, linetype = metric)) +
    geom_line(linewidth = 0.80) +
    geom_point(aes(shape = metric), size = 1.75) +
    scale_x_log10(breaks = c(0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1),
                  labels = c("0.01", "0.02", "0.05", "0.1", "0.2", "0.5", "1")) +
    scale_y_continuous(limits = c(0, 102), breaks = seq(0, 100, 20)) +
    scale_color_manual(values = PAL, guide = "none") +
    scale_linetype_manual(values = c("Tumour sensitivity" = "solid", "Healthy false positives" = "dashed"), guide = "none") +
    scale_shape_manual(values = c("Tumour sensitivity" = 16, "Healthy false positives" = 15), guide = "none") +
    labs(
      title = title_txt,
      subtitle = sub_txt,
      x = "Oral rinse LoD (VAF, %)",
      y = if (show_y) "Sensitivity / healthy FP (%)" else NULL
    ) +
    theme_pub()
}

p3a <- plot_rinse_panel("MSK", "A  MSK OSCC (n = 182)", expression("Training cohort (thresholds optimised here)"), TRUE)
p3b <- plot_rinse_panel("TCGA", "B  TCGA OSCC (n = 310)", expression("Held-out exomes (" * italic("TERT") * " promoter unassayed)"), FALSE)

rinse_j <- rinse_df %>% mutate(cohort_lbl = factor(
  ifelse(cohort == "MSK", "MSK (training)", "TCGA (held-out)"),
  levels = c("MSK (training)", "TCGA (held-out)")
))
p3c <- ggplot(rinse_j, aes(x = LoD * 100, y = youden_J * 100, color = panel_short, linetype = cohort_lbl)) +
  geom_line(linewidth = 0.80) +
  geom_point(shape = 16, size = 1.65) +
  scale_x_log10(breaks = c(0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1),
                labels = c("0.01", "0.02", "0.05", "0.1", "0.2", "0.5", "1")) +
  scale_y_continuous(limits = c(0, 82), breaks = seq(0, 80, 20)) +
  scale_color_manual(values = PAL, guide = "none") +
  scale_linetype_manual(values = c("MSK (training)" = "solid", "TCGA (held-out)" = "dotted"), guide = "none") +
  labs(
    title = "C  Net discrimination (Youden's J =\n    tumour sensitivity \u00d7 specificity)",
    x = "Oral rinse LoD (VAF, %)",
    y = "Youden's J (%)"
  ) +
  theme_pub()

p3_leg_panel <- get_legend(
  ggplot(rinse_long, aes(x = LoD, y = val, color = panel_short)) +
    geom_line(linewidth = 0.9) + geom_point(shape = 16, size = 2.0) +
    scale_color_manual(values = PAL, labels = PAL_LABS[levels(rinse_long$panel_short)], name = "Panel reporting rule") +
    theme_pub() +
    theme(legend.position = "right", legend.key.height = unit(0.40, "cm"),
          legend.key.width = unit(0.65, "cm"), legend.margin = margin(1, 2, 2, 2),
          legend.text = element_text(hjust = 0, size = 7.0))
)
p3_leg_ab <- get_legend(
  ggplot(rinse_long, aes(x = LoD, y = val, linetype = metric, shape = metric)) +
    geom_line(linewidth = 0.85, color = "#333333") + geom_point(size = 1.9, color = "#333333") +
    scale_linetype_manual(values = c("Tumour sensitivity" = "solid", "Healthy false positives" = "dashed"),
                          name = "Panels A\u2013B metric") +
    scale_shape_manual(values = c("Tumour sensitivity" = 16, "Healthy false positives" = 15),
                       name = "Panels A\u2013B metric") +
    theme_pub() +
    theme(legend.position = "right", legend.key.height = unit(0.38, "cm"),
          legend.key.width = unit(0.80, "cm"), legend.margin = margin(1, 2, 2, 2))
)
p3_leg_c <- get_legend(
  ggplot(rinse_j, aes(x = LoD, y = youden_J, linetype = cohort_lbl)) +
    geom_line(linewidth = 0.85, color = "#333333") +
    scale_linetype_manual(values = c("MSK (training)" = "solid", "TCGA (held-out)" = "dotted"),
                          name = "Panel C cohort") +
    theme_pub() +
    theme(legend.position = "right", legend.key.height = unit(0.38, "cm"),
          legend.key.width = unit(0.80, "cm"), legend.margin = margin(1, 2, 1, 2))
)

p3_leg_box <- ggdraw() +
  draw_grob(
    grid::roundrectGrob(x = 0.50, y = 0.50, width = 0.94, height = 0.90,
                        r = unit(4, "pt"),
                        gp = grid::gpar(fill = "#FAFAFA", col = "#DCDCDC", lwd = 0.65))
  ) +
  draw_plot(plot_grid(p3_leg_panel, p3_leg_ab, p3_leg_c, ncol = 1, align = "v",
                      rel_heights = c(1.38, 0.88, 0.84)),
            x = 0.06, y = 0.06, width = 0.88, height = 0.88)

fig3 <- plot_grid(
  plot_grid(p3a, p3b, ncol = 2, rel_widths = c(1.06, 0.94), align = "h", axis = "tb"),
  plot_grid(p3c, p3_leg_box, ncol = 2, rel_widths = c(1.06, 0.94)),
  ncol = 1, rel_heights = c(1.0, 1.02)
)
save_fig(fig3, 3, 150.0)

# Figure 4: Normal-epithelium selection, mutational context, and Bayesian LLR
fmt_sci_p <- function(p) {
  ex <- floor(log10(p))
  sprintf("%.1f \u00d7 10%s", p / (10^ex), to_sup_int(ex))
}

sel_raw <- read_tsv(file.path(RES_DIR, "normal_vs_oscc_selection.tsv"), show_col_types = FALSE) %>%
  filter(!is.na(dnds_normal_unit))
ta_dnds <- filter(sel_raw, tier == "Tier A")$dnds_normal_unit
tc_dnds <- filter(sel_raw, tier == "Tier C", normal_molec_per_1000GE >= 1.0)$dnds_normal_unit
mw_tc <- wilcox.test(ta_dnds, tc_dnds)
sp_lr <- suppressWarnings(cor.test(sel_raw$dnds_normal_unit, sel_raw$LR_single_mol_1000GE, method = "spearman"))
sp_bg <- suppressWarnings(cor.test(sel_raw$dnds_normal_unit, sel_raw$normal_molec_per_1000GE, method = "spearman"))
sel_ann_lbl <- sprintf(
  "Coding Tier A dN/dS = %.2f vs Tier C %.2f (P = %s)\n\u03c1(dN/dS, LR) = \u2212%.3f (P = %s)\n\u03c1(dN/dS, bg) = %.3f (P = %s)",
  median(ta_dnds), median(tc_dnds), fmt_sci_p(mw_tc$p.value),
  abs(unname(sp_lr$estimate)), fmt_sci_p(sp_lr$p.value),
  unname(sp_bg$estimate), fmt_sci_p(sp_bg$p.value)
)

sel_df <- sel_raw %>%
  filter(LR_single_mol_1000GE > 0) %>%
  mutate(
    tier_lbl = factor(tier, levels = c("Tier A", "Tier B", "Tier C")),
    clean_lbl = ifelse(
      unit %in% c(
        "CDKN2A:trunc", "NFE2L2:hotspot", "HRAS:hotspot", "FBXW7:hotspot",
        "PIK3CA:hotspot", "CASP8:trunc", "CDKN2A:mis", "TP53:mis", "TP53:trunc",
        "FAT1:trunc", "KMT2D:trunc", "NOTCH1:trunc", "NOTCH2:trunc",
        "PPM1D:trunc", "CHEK2:trunc", "ATM:trunc", "RAC1:hotspot"
      ),
      sub("^([^:]+):(.*)$", "italic('\\1')~'\\2'", unit),
      NA_character_
    ),
    nx = case_when(
      unit == "CDKN2A:trunc" ~ -0.28,
      unit == "HRAS:hotspot" ~ -0.28,
      unit == "FBXW7:hotspot" ~ 0.22,
      unit == "NFE2L2:hotspot" ~ 0.22,
      unit == "PIK3CA:hotspot" ~ -0.38,
      unit == "CASP8:trunc" ~ 0.26,
      unit == "CDKN2A:mis" ~ -0.24,
      unit == "KMT2D:trunc" ~ -0.22,
      unit == "FAT1:trunc" ~ -0.20,
      unit == "TP53:mis" ~ -0.18,
      unit == "TP53:trunc" ~ -0.16,
      unit == "NOTCH1:trunc" ~ -0.20,
      unit == "PPM1D:trunc" ~ -0.22,
      unit == "CHEK2:trunc" ~ -0.22,
      unit == "ATM:trunc" ~ -0.20,
      unit == "NOTCH2:trunc" ~ 0.26,
      unit == "RAC1:hotspot" ~ 0.20,
      TRUE ~ 0
    ),
    ny = case_when(
      unit == "CDKN2A:trunc" ~ 0.06,
      unit == "HRAS:hotspot" ~ 0.14,
      unit == "FBXW7:hotspot" ~ 0.08,
      unit == "NFE2L2:hotspot" ~ 0.12,
      unit == "PIK3CA:hotspot" ~ 0.10,
      unit == "CASP8:trunc" ~ 0.18,
      unit == "CDKN2A:mis" ~ -0.15,
      unit == "KMT2D:trunc" ~ -0.12,
      unit == "FAT1:trunc" ~ -0.14,
      unit == "TP53:mis" ~ 0.24,
      unit == "TP53:trunc" ~ 0.34,
      unit == "NOTCH1:trunc" ~ 0.16,
      unit == "PPM1D:trunc" ~ 0.12,
      unit == "CHEK2:trunc" ~ -0.10,
      unit == "ATM:trunc" ~ -0.14,
      unit == "NOTCH2:trunc" ~ -0.22,
      unit == "RAC1:hotspot" ~ 0.14,
      TRUE ~ 0
    )
  )

sel_bg <- filter(sel_df, is.na(clean_lbl))
sel_fg <- filter(sel_df, !is.na(clean_lbl))

p4a <- ggplot(sel_df, aes(x = pmax(dnds_normal_unit, 0.3), y = LR_single_mol_1000GE, color = tier_lbl)) +
  geom_vline(xintercept = 1.0, linetype = "dashed", color = "#888680", linewidth = 0.45) +
  geom_hline(yintercept = 0.50, linetype = "dotted", color = "#1B9E77", linewidth = 0.50) +
  geom_point(data = sel_bg, shape = 16, size = 1.50, alpha = 0.32, show.legend = FALSE) +
  geom_point(data = sel_fg, aes(size = pmax(oscc_prev * 100, 1.2)), shape = 16, alpha = 0.95) +
  geom_text_repel(
    data = sel_fg,
    aes(label = clean_lbl),
    parse = TRUE,
    nudge_x = sel_fg$nx,
    nudge_y = sel_fg$ny,
    size = 2.40, color = "#0B0B0B", box.padding = 0.28, point.padding = 0.18,
    max.overlaps = Inf, force = 2.1, seed = 42,
    min.segment.length = 0, segment.color = "#5E5C56", segment.size = 0.28,
    show.legend = FALSE
  ) +
  scale_x_log10(limits = c(0.32, 115), breaks = c(0.5, 1, 3, 10, 30, 80),
                labels = c("0.5", "1", "3", "10", "30", "80")) +
  scale_y_log10(breaks = c(0.003, 0.01, 0.05, 0.5, 2, 10),
                labels = c("0.003", "0.01", "0.05", "0.5", "2", "10")) +
  scale_color_manual(
    breaks = c("Tier A", "Tier B", "Tier C"),
    values = c("Tier A" = "#1B9E77", "Tier B" = "#2A78D6", "Tier C" = "#D95F02"),
    name = "Assigned tier",
    guide = guide_legend(order = 1, override.aes = list(size = 2.4, alpha = 1))
  ) +
  scale_size_continuous(
    name = "OSCC prev. (%)",
    breaks = c(5, 20, 45),
    labels = c("5", "20", "45"),
    range = c(1.9, 4.1),
    guide = guide_legend(order = 2, override.aes = list(color = "#444444", alpha = 0.9))
  ) +
  annotate("text", x = 112, y = 11.8, hjust = 1, vjust = 1, size = 2.32, lineheight = 0.95, color = "#222222",
           label = sel_ann_lbl) +
  labs(
    title = "A  Normal-epithelium selection vs OSCC likelihood ratio across 106 coding units",
    x = "Normal epithelium positive selection (dN/dS)",
    y = "OSCC single-molecule LR (1,000 GE)"
  ) +
  theme_pub() +
  theme(legend.position = "top", legend.box = "horizontal",
        legend.justification = "left",
        legend.key.height = unit(0.28, "cm"), legend.spacing.x = unit(5, "pt"),
        legend.margin = margin(t = -1, b = -2),
        legend.title = element_text(size = 6.8, face = "bold"),
        legend.text = element_text(size = 6.7))

ctx_raw <- read_tsv(file.path(RES_DIR, "context_motif_summary.tsv"), show_col_types = FALSE)
pik_apobec <- filter(ctx_raw, scope == "PIK3CA reportable SNVs", motif_group == "APOBEC (TCW>T/G)")
all_apobec <- filter(ctx_raw, scope == "All nonsynonymous SNVs", motif_group == "APOBEC (TCW>T/G)")
pik_p_exp <- floor(log10(pik_apobec$fisher_p))
pik_p_mant <- pik_apobec$fisher_p / (10^pik_p_exp)
pik_lbl <- sprintf("OR = %.2f\nP = %.1f \u00d7 10%s", pik_apobec$odds_ratio, pik_p_mant, to_sup_int(pik_p_exp))

ctx_df <- ctx_raw %>%
  filter(
    scope %in% c("All nonsynonymous SNVs", "All reportable SNVs", "PIK3CA reportable SNVs", "TP53 reportable SNVs"),
    motif_group %in% c("APOBEC (TCW>T/G)", "Aging CpG>TpG (NCG>T)")
  ) %>%
  mutate(
    scope_short = recode(scope,
      "All nonsynonymous SNVs" = "All nonsyn.\nSNVs",
      "All reportable SNVs" = "All report.\nSNVs",
      "PIK3CA reportable SNVs" = "PIK3CA\nhotspots",
      "TP53 reportable SNVs" = "TP53\nreportable"
    ),
    scope_short = factor(scope_short, levels = c("PIK3CA\nhotspots", "All nonsyn.\nSNVs", "All report.\nSNVs", "TP53\nreportable"))
  ) %>%
  select(scope_short, motif_group, OSCC = oscc_pct, `Normal epithelium` = normal_pct) %>%
  pivot_longer(cols = c(OSCC, `Normal epithelium`), names_to = "tissue", values_to = "pct") %>%
  mutate(
    grp_tissue = paste0(gsub("Aging", "Ageing", gsub(" \\(.*\\)", "", motif_group)), " \u2014 ", tissue),
    grp_tissue = factor(grp_tissue, levels = c(
      "APOBEC \u2014 OSCC", "APOBEC \u2014 Normal epithelium",
      "Ageing CpG>TpG \u2014 OSCC", "Ageing CpG>TpG \u2014 Normal epithelium"
    ))
  )

p4b <- ggplot(ctx_df, aes(x = scope_short, y = pct * 100, fill = grp_tissue)) +
  geom_col(position = position_dodge(width = 0.78), width = 0.70) +
  scale_x_discrete(labels = c(
    "PIK3CA\nhotspots" = expression(atop(italic("PIK3CA"), "hotspots")),
    "All nonsyn.\nSNVs" = expression(atop("All nonsyn.", "SNVs")),
    "All report.\nSNVs" = expression(atop("All report.", "SNVs")),
    "TP53\nreportable" = expression(atop(italic("TP53"), "reportable"))
  )) +
  scale_fill_manual(
    values = c(
      "APOBEC \u2014 OSCC" = "#D95F02",
      "APOBEC \u2014 Normal epithelium" = "#FDB863",
      "Ageing CpG>TpG \u2014 OSCC" = "#2A78D6",
      "Ageing CpG>TpG \u2014 Normal epithelium" = "#9ECAE1"
    ),
    name = NULL
  ) +
  scale_y_continuous(limits = c(0, 66), breaks = seq(0, 60, 15)) +
  annotate("text", x = 0.96, y = 60.5, size = 2.38, color = "#222222", label = pik_lbl) +
  annotate("text", x = 1.76, y = 25.0, size = 2.38, color = "#222222", label = sprintf("%.2f\u00d7", all_apobec$fold_enrichment)) +
  labs(
    title = "B  Trinucleotide mutational context shift",
    x = NULL,
    y = "SNVs in trinucleotide motif (%)"
  ) +
  theme_pub() +
  theme(legend.position = c(0.62, 0.80), legend.key.size = unit(0.32, "cm"),
        legend.text = element_text(size = 6.8), axis.text.x = element_text(size = 7.0))

llr_roc <- read_tsv(file.path(RES_DIR, "bayesian_llr_roc.tsv"), show_col_types = FALSE) %>%
  filter(FP <= 0.155) %>%
  mutate(
    m_lbl = recode(method,
      "Bayesian composite LLR (trained MSK)" = "Bayesian LLR",
      "Discrete greedy VAF gating (trained MSK)" = "Discrete greedy VAF gating",
      "Background-aware Tier A (uniform gate)" = "Background-aware Tier A",
      "Naive core-7 (uniform gate)" = "Naive core-7"
    ),
    m_lbl = factor(m_lbl, levels = c(
      "Bayesian LLR", "Discrete greedy VAF gating", "Background-aware Tier A", "Naive core-7"
    ))
  )

llr_sum <- read_tsv(file.path(RES_DIR, "bayesian_llr_summary.tsv"), show_col_types = FALSE)
multi_row <- filter(llr_sum, model == "Multimodal Bayesian LLR + paired lcWGS CNA (total FP <= 5%, trained MSK)")
cna_lbl_str <- sprintf("+ lcWGS CNA (%.1f%%)", multi_row$sens_TCGA * 100)
pauc_b <- filter(llr_sum, model == "Bayesian composite LLR (VAF + context; FP <= 5%, trained MSK)")$pAUC5_TCGA
pauc_d <- filter(llr_sum, model == "Discrete greedy VAF gating (FP <= 5%, trained MSK reference)")$pAUC5_TCGA
pauc_a <- filter(llr_sum, model == "Background-aware Tier A (uniform gate pAUC reference)")$pAUC5_TCGA
pauc_lbl <- sprintf("pAUC (\u22645%% FP): Bayesian LLR %.3f\nDiscrete %.3f | Tier A %.3f", pauc_b, pauc_d, pauc_a)

llr_disc <- filter(llr_roc, m_lbl == "Discrete greedy VAF gating") %>%
  arrange(FP) %>%
  mutate(sens_env = cummax(sens_TCGA))

p4c <- ggplot(llr_roc, aes(x = FP * 100, y = sens_TCGA * 100, color = m_lbl)) +
  geom_vline(xintercept = c(1, 5), linetype = "dotted", color = "#888680", linewidth = 0.42) +
  geom_line(data = filter(llr_roc, m_lbl != "Discrete greedy VAF gating"), linewidth = 0.85) +
  geom_step(data = llr_disc, aes(x = FP * 100, y = sens_env * 100, color = m_lbl),
            direction = "hv", linewidth = 0.78, linetype = "dashed") +
  geom_point(data = llr_disc, shape = 16, size = 1.65) +
  geom_point(data = multi_row, aes(x = FP * 100, y = sens_TCGA * 100),
             inherit.aes = FALSE, shape = 18, size = 3.2, color = "#0B0B0B") +
  annotate("text", x = multi_row$FP * 100 + 0.45, y = multi_row$sens_TCGA * 100 + 4.8,
           hjust = 0, size = 2.40, color = "#0B0B0B", label = cna_lbl_str) +
  annotate("text", x = 15.4, y = 8.0, hjust = 1, size = 2.28, color = "#222222",
           label = pauc_lbl) +
  scale_x_continuous(limits = c(0, 15.5), breaks = c(0, 1, 5, 10, 15)) +
  scale_y_continuous(limits = c(0, 93), breaks = seq(0, 80, 20)) +
  scale_color_manual(
    breaks = levels(llr_roc$m_lbl),
    values = c(
      "Bayesian LLR" = "#2A78D6",
      "Discrete greedy VAF gating" = "#7570B3",
      "Background-aware Tier A" = "#1B9E77",
      "Naive core-7" = "#D95F02"
    ),
    name = NULL
  ) +
  labs(
    title = "C  Held-out TCGA low-FP ROC frontier",
    x = "Healthy oral-rinse FP (%, k = 30)",
    y = "Held-out TCGA sensitivity (%)"
  ) +
  theme_pub() +
  theme(legend.position = c(0.66, 0.32), legend.key.height = unit(0.30, "cm"),
        legend.text = element_text(size = 6.8))

fig4 <- plot_grid(
  p4a,
  plot_grid(p4b, p4c, ncol = 2, rel_widths = c(0.98, 1.02), align = "h", axis = "tb"),
  ncol = 1, rel_heights = c(1.02, 1.00)
)
save_fig(fig4, 4, 158.0)

while (grDevices::dev.cur() > 1L) grDevices::dev.off()
cat("Saved Figure1-Figure4 PDFs in figures/.\n")
