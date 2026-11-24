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

# Figure 5: Japanese swab replication, control benchmarks, and MRD site risk
yok_df <- read_tsv(file.path(RES_DIR, "yokoyama_gene_validation.tsv"), show_col_types = FALSE) %>%
  mutate(
    lbl = ifelse(per_swab > 0.25 | Gene %in% c("PIK3CA", "CDKN2A", "NFE2L2", "RB1", "PTEN", "FBXW7"),
                 Gene, NA_character_),
    nx = case_when(
      Gene == "CDKN2A" ~ 0.22,
      Gene == "RB1" ~ -0.20,
      Gene == "PTEN" ~ 0.28,
      Gene == "FBXW7" ~ 0.26,
      Gene == "PIK3CA" ~ -0.34,
      Gene == "NFE2L2" ~ 0.26,
      Gene == "KDM6A" ~ -0.26,
      Gene == "CREBBP" ~ -0.22,
      Gene == "ARID1A" ~ -0.28,
      Gene == "EP300" ~ 0.18,
      Gene == "KMT2D" ~ 0.22,
      Gene == "NOTCH2" ~ -0.28,
      Gene == "CHEK2" ~ -0.22,
      Gene == "PPM1D" ~ 0.22,
      Gene == "ZFP36L2" ~ 0.24,
      Gene == "FAT1" ~ 0.24,
      Gene == "TP53" ~ -0.20,
      Gene == "NOTCH1" ~ -0.18,
      TRUE ~ 0
    ),
    ny = case_when(
      Gene == "CDKN2A" ~ -0.06,
      Gene == "RB1" ~ 0.10,
      Gene == "PTEN" ~ -0.24,
      Gene == "FBXW7" ~ -0.10,
      Gene == "PIK3CA" ~ 0.16,
      Gene == "NFE2L2" ~ -0.15,
      Gene == "KDM6A" ~ 0.06,
      Gene == "CREBBP" ~ 0.22,
      Gene == "ARID1A" ~ 0.26,
      Gene == "EP300" ~ 0.28,
      Gene == "KMT2D" ~ -0.12,
      Gene == "NOTCH2" ~ 0.10,
      Gene == "CHEK2" ~ 0.10,
      Gene == "PPM1D" ~ -0.08,
      Gene == "ZFP36L2" ~ -0.06,
      Gene == "FAT1" ~ -0.12,
      Gene == "TP53" ~ 0.04,
      Gene == "NOTCH1" ~ 0.08,
      TRUE ~ 0
    )
  )

r_pear <- cor(log10(yok_df$lawson_ge0.16), log10(yok_df$per_swab), method = "pearson")
r_spear <- cor(yok_df$lawson_ge0.16, yok_df$per_swab, method = "spearman")

yok_lbl <- filter(yok_df, !is.na(lbl))
p5a <- ggplot(yok_df, aes(x = lawson_ge0.16, y = per_swab)) +
  geom_smooth(method = "lm", formula = y ~ x, se = TRUE, color = "#2A78D6",
              fill = "#2A78D6", alpha = 0.14, linewidth = 0.75) +
  geom_point(color = "#2A78D6", shape = 16, size = 2.0) +
  geom_text_repel(
    data = yok_lbl,
    aes(label = lbl),
    fontface = "italic",
    nudge_x = yok_lbl$nx,
    nudge_y = yok_lbl$ny,
    size = 2.35, color = "#0B0B0B", box.padding = 0.28, point.padding = 0.16,
    max.overlaps = Inf, force = 2.1, force_pull = 0.45, seed = 7,
    min.segment.length = 0, segment.color = "#4A4945", segment.size = 0.28
  ) +
  scale_x_log10(breaks = c(0.003, 0.01, 0.03, 0.1, 0.3, 1),
                labels = c("0.003", "0.01", "0.03", "0.1", "0.3", "1")) +
  scale_y_log10(breaks = c(0.03, 0.1, 0.3, 1, 3, 10),
                labels = c("0.03", "0.1", "0.3", "1", "3", "10")) +
  annotate("text", x = 0.0028, y = 12.2, hjust = 0, vjust = 1, size = 2.35, color = "#222222",
           parse = TRUE,
           label = sprintf("'%d shared genes (incl. '*italic('CDKN2A')*')'", nrow(yok_df))) +
  annotate("text", x = 0.0028, y = 7.4, hjust = 0, vjust = 1, size = 2.35, color = "#222222",
           label = sprintf("Pearson log-log r = %.3f\nSpearman \u03c1 = %.3f\nExposure-std. ratio = 2.19\u00d7",
                           r_pear, r_spear)) +
  labs(
    title = "A  Japanese buccal swab replication",
    x = "Predicted clones/person \u22650.16% VAF (UK)",
    y = "Mutations/swab \u22650.16% VAF (Japan)"
  ) +
  theme_pub()

ctrl_df <- read_tsv(file.path(RES_DIR, "control_positivity.tsv"), show_col_types = FALSE) %>%
  filter((effective_dilution_k == 1) | (effective_dilution_k == 30)) %>%
  mutate(
    spec_short = ifelse(effective_dilution_k == 1, "Brush (k=1)",
                 ifelse(grepl("saliva", setting), "Saliva (k=30)", "Rinse (k=30)")),
    study_clean = case_when(
      study == "Berger 2026 (brush)" ~ "Berger 2026",
      study == "Berger 2026 (saliva)" ~ "Berger 2026",
      study == "Shanmugam 2021 (confirmed)" ~ "Shanmugam 2021 (conf.)",
      study == "Shanmugam 2021 (>=0.1%, 1 rep)" ~ "Shanmugam 2021 (1 rep)",
      study == "Shanmugam 2021 (>0.2%, 1 rep)" ~ "Shanmugam 2021 (1 rep)",
      TRUE ~ study
    ),
    cutoff_lbl = ifelse(grepl(">0.2%", study),
                        sprintf(">%g%% VAF LoD", LoD * 100),
                        sprintf("\u2265%g%% VAF LoD", LoD * 100)),
    row_lbl = sprintf("%s\n%s, %s (%s)", study_clean, spec_short, cutoff_lbl, observed),
    row_lbl = factor(row_lbl, levels = rev(row_lbl))
  )

p5b <- ggplot(ctrl_df, aes(y = row_lbl)) +
  geom_segment(aes(x = obs_lo * 100, xend = obs_hi * 100, yend = row_lbl),
               color = "#52514E", linewidth = 0.75) +
  geom_point(aes(x = obs_rate * 100, color = "Observed (95% CI)", shape = "Observed (95% CI)"), size = 2.35) +
  geom_point(aes(x = predicted_positive * 100, color = "Model prediction", shape = "Model prediction"), size = 2.50) +
  scale_color_manual(values = c("Observed (95% CI)" = "#52514E", "Model prediction" = "#D95F02"), name = NULL) +
  scale_shape_manual(values = c("Observed (95% CI)" = 16, "Model prediction" = 18), name = NULL) +
  scale_x_continuous(limits = c(0, 56), breaks = seq(0, 50, 10)) +
  labs(
    title = "B  Non-cancer control positivity",
    subtitle = "Joint rinse/saliva profile-likelihood k = 57 (95% CI 23\u2013202)",
    x = "Controls testing positive (%)",
    y = NULL
  ) +
  theme_pub() +
  theme(legend.position = c(0.67, 0.88), legend.key.height = unit(0.36, "cm"),
        axis.text.y = element_text(size = 6.9, lineheight = 0.96))

mrd_gene <- read_tsv(file.path(RES_DIR, "mrd_gene_coincidence.tsv"), show_col_types = FALSE) %>%
  filter(gene != "ALL panel genes") %>%
  arrange(desc(frac_Pcoinc_gt5pct_at_3000GE), desc(frac_seen_in_normal)) %>%
  mutate(gene = factor(gene, levels = gene))

mrd_gene_long <- mrd_gene %>%
  select(gene, frac_seen_in_normal, frac_Pcoinc_gt5pct_at_3000GE) %>%
  pivot_longer(-gene, names_to = "metric", values_to = "val") %>%
  mutate(metric = factor(
    recode(metric,
      "frac_seen_in_normal" = "Seen in normal oral epithelium (Lawson NanoSeq)",
      "frac_Pcoinc_gt5pct_at_3000GE" = ">5% background coincidence at 3,000 GE (~10 ng DNA)"
    ),
    levels = c("Seen in normal oral epithelium (Lawson NanoSeq)",
               ">5% background coincidence at 3,000 GE (~10 ng DNA)")
  ))

p5c <- ggplot(mrd_gene_long, aes(x = gene, y = val * 100, fill = metric)) +
  geom_col(position = position_dodge(width = 0.76), width = 0.68) +
  geom_text(
    aes(label = sprintf("%.0f%%", val * 100)),
    position = position_dodge(width = 0.76),
    vjust = -0.32, size = 2.35, color = "#222222"
  ) +
  scale_fill_manual(
    values = c(
      "Seen in normal oral epithelium (Lawson NanoSeq)" = "#8DA0CB",
      ">5% background coincidence at 3,000 GE (~10 ng DNA)" = "#D95F02"
    ),
    name = NULL
  ) +
  scale_y_continuous(limits = c(0, 112), breaks = seq(0, 100, 20)) +
  labs(
    title = "C  Tumour-informed MRD site risk across 2,551 OSCC nonsynonymous SNVs (492 tumours; 3,000 GE)",
    x = NULL,
    y = "OSCC SNVs affected (%)"
  ) +
  theme_pub() +
  theme(
    legend.position = c(0.68, 0.86),
    legend.key.size = unit(0.34, "cm"),
    axis.text.x = element_text(face = "italic", size = 7.6)
  )

fig5 <- plot_grid(
  plot_grid(p5a, p5b, ncol = 2, rel_widths = c(0.95, 1.05)),
  p5c,
  ncol = 1, rel_heights = c(1.16, 0.90)
)
save_fig(fig5, 5, 158.0)

# Figure 6: Oral leukoplakia brush concordance, multi-locus MRD, and clinical strata
opmd_raw <- read_tsv(file.path(RES_DIR, "opmd_and_fa_triage.tsv"), show_col_types = FALSE) %>%
  filter(cohort == "Poell 2023 (paired leukoplakia brush vs biopsy)")
ta_conc_pct <- filter(opmd_raw, grepl("^Tier A", category))$concordant_rate * 100
fc_conc_pct <- filter(opmd_raw, grepl("NOTCH1", category))$concordant_rate * 100
opmd_df <- opmd_raw %>%
  mutate(
    grp_short = case_when(
      grepl("^Tier A", category) ~ "Tier A\n(CDKN2A/CASP8/\nHRAS/FBXW7/\nPIK3CA; n = 15)",
      grepl("^Intermediate", category) ~ "Intermediate\n(TP53/KMT2D/\nPTEN;\nn = 16)",
      TRUE ~ "High-background\n(NOTCH1/\nFAT1;\nn = 18)"
    ),
    grp_short = factor(grp_short, levels = c(
      "Tier A\n(CDKN2A/CASP8/\nHRAS/FBXW7/\nPIK3CA; n = 15)",
      "Intermediate\n(TP53/KMT2D/\nPTEN;\nn = 16)",
      "High-background\n(NOTCH1/\nFAT1;\nn = 18)"
    ))
  ) %>%
  select(grp_short, `Matched dysplastic biopsy` = concordant_rate,
         `Not detected in paired biopsy` = discordant_field_rate) %>%
  pivot_longer(-grp_short, names_to = "origin", values_to = "prop") %>%
  mutate(origin = factor(origin, levels = c("Not detected in paired biopsy", "Matched dysplastic biopsy")))

p6a <- ggplot(opmd_df, aes(x = grp_short, y = prop * 100, fill = origin)) +
  geom_col(width = 0.56) +
  geom_hline(yintercept = 0, color = "#52514E", linewidth = 0.36) +
  scale_x_discrete(labels = c(
    "Tier A\n(CDKN2A/CASP8/\nHRAS/FBXW7/\nPIK3CA; n = 15)" = "Tier A\n(n = 15)",
    "Intermediate\n(TP53/KMT2D/\nPTEN;\nn = 16)" = "Intermediate\n(n = 16)",
    "High-background\n(NOTCH1/\nFAT1;\nn = 18)" = "High-background\n(n = 18)"
  )) +
  scale_fill_manual(
    values = c("Matched dysplastic biopsy" = "#1B9E77", "Not detected in paired biopsy" = "#D95F02"),
    breaks = c("Matched dysplastic biopsy", "Not detected in paired biopsy"),
    name = NULL
  ) +
  scale_y_continuous(limits = c(-21, 120), breaks = seq(0, 100, 20)) +
  annotate("text", x = 1, y = -10.5, size = 2.22, fontface = "italic", lineheight = 0.94, color = "#282828",
           label = "CDKN2A, CASP8,\nHRAS, FBXW7, PIK3CA") +
  annotate("text", x = 2, y = -10.5, size = 2.22, fontface = "italic", lineheight = 0.94, color = "#282828",
           label = "TP53, KMT2D,\nPTEN") +
  annotate("text", x = 3, y = -10.5, size = 2.22, fontface = "italic", lineheight = 0.94, color = "#282828",
           label = "NOTCH1,\nFAT1") +
  annotate("text", x = 2, y = 114.5, size = 2.34, color = "#222222", parse = TRUE,
           label = sprintf("'Tier A vs '*italic('NOTCH1')*'/'*italic('FAT1')*': %.1f%% vs %.1f%%'", ta_conc_pct, fc_conc_pct)) +
  annotate("text", x = 2, y = 105.5, size = 2.34, color = "#222222",
           label = "lesion-concordant (OR = 13.0, P = 0.0040)") +
  labs(
    title = "A  Leukoplakia brush clonal origin\n    (Poell 2023)",
    x = NULL,
    y = "Leukoplakia brush calls (%)"
  ) +
  theme_pub() +
  theme(legend.position = "bottom", legend.direction = "vertical",
        legend.key.size = unit(0.32, "cm"), legend.margin = margin(t = 0),
        axis.line.x = element_blank(), axis.ticks.x = element_blank(),
        axis.text.x = element_text(size = 7.1, face = "bold", lineheight = 0.96, margin = margin(t = 1)))

mrd_df <- read_tsv(file.path(RES_DIR, "multilocus_mrd_design.tsv"), show_col_types = FALSE) %>%
  filter(
    input_GE %in% c(3000, 10000),
    (cohort == "All OSCC (274-gene panel, n=492)" & strategy %in% c(
      "1-locus: highest-background driver SNV (worst-case)",
      "1-locus: most recurrent OSCC hotspot SNV (background-naive)",
      "1-locus: background-minimised panel SNV",
      "2-of-2 co-detection: background-minimised panel SNVs"
    )) | (cohort == "TCGA full WES bespoke (panel + private coding SNVs, n=310)" &
          strategy == "2-of-8 co-detection: exome-wide background-minimised SNVs")
  ) %>%
  mutate(
    strat_lbl = case_when(
      grepl("highest-background", strategy) ~ "1-locus worst-case\ndriver SNV (n = 468)",
      grepl("most recurrent", strategy) ~ "1-locus recurrent\nhotspot SNV (n = 468)",
      grepl("1-locus: background", strategy) ~ "1-locus lowest-background\npanel SNV (n = 468)",
      grepl("2-of-2", strategy) ~ "2-of-2 lowest-background\npanel SNVs (n = 433)",
      TRUE ~ "2-of-8 bespoke WES\n(TCGA, n = 310)"
    ),
    strat_lbl = factor(strat_lbl, levels = rev(c(
      "1-locus worst-case\ndriver SNV (n = 468)",
      "1-locus recurrent\nhotspot SNV (n = 468)",
      "1-locus lowest-background\npanel SNV (n = 468)",
      "2-of-2 lowest-background\npanel SNVs (n = 433)",
      "2-of-8 bespoke WES\n(TCGA, n = 310)"
    ))),
    ge_lbl = factor(ifelse(input_GE == 3000, "3,000 GE (~10 ng)", "10,000 GE (~33 ng)"),
                    levels = c("10,000 GE (~33 ng)", "3,000 GE (~10 ng)"))
  )

p6b <- ggplot(mrd_df, aes(x = strat_lbl, y = frac_FP_gt_5pct * 100, fill = ge_lbl)) +
  geom_col(position = position_dodge(width = 0.76), width = 0.68) +
  geom_text(aes(label = sprintf("%.1f%%", frac_FP_gt_5pct * 100)),
            position = position_dodge(width = 0.76), hjust = -0.10, size = 2.32, color = "#222222") +
  coord_flip() +
  scale_fill_manual(
    values = c("3,000 GE (~10 ng)" = "#2A78D6", "10,000 GE (~33 ng)" = "#D95F02"),
    breaks = c("3,000 GE (~10 ng)", "10,000 GE (~33 ng)"),
    name = NULL
  ) +
  scale_y_continuous(limits = c(0, 102), breaks = seq(0, 80, 20)) +
  labs(
    title = "B  Multi-locus MRD coincidence\n    suppression",
    subtitle = "Cui 2021 filter: 7/7 removed; 2-of-8 WES (3,000\u201310,000 GE):\n93.5%\u201399.9% sens. at 0.02% ctDNA",
    x = NULL,
    y = "Patients with >5% MRD coincidence (%)"
  ) +
  theme_pub() +
  theme(axis.text.y = element_text(size = 6.9, lineheight = 0.96),
        legend.position = "bottom", legend.key.size = unit(0.32, "cm"),
        legend.margin = margin(t = 0))

exp_prof <- read_tsv(file.path(RES_DIR, "gene_exposure_profiles.tsv"), show_col_types = FALSE) %>%
  filter(unmodelled_gene_assumption == "unmodelled=1.0x" & !grepl("^TwinsUK", profile)) %>%
  transmute(
    s_clean = ifelse(grepl("^Heavy smoker", profile),
                     "Gene-specific recal.: 40 py smoker (MSK)",
                     "Gene-specific recal.: ALDH2 + 30 u/wk (MSK)"),
    `Tumour sensitivity` = rinse_MSK_sens_recalibrated,
    `Net Youden's J` = rinse_MSK_youdenJ_recalibrated
  )

adap_df <- read_tsv(file.path(RES_DIR, "adaptive_rinse_gating.tsv"), show_col_types = FALSE) %>%
  filter(!grepl("1\\.4x", exposure_profile) & !grepl("1\\.8x", exposure_profile)) %>%
  transmute(
    s_clean = recode(exposure_profile,
      "Young never-smoker (0.6x background; adaptive gate)" = "Adaptive gate: 0.6\u00d7 background (MSK)",
      "Population baseline (1.0x background; adaptive gate)" = "Baseline gate: 1.0\u00d7 background (MSK)"
    ),
    `Tumour sensitivity` = rinse_MSK_sens,
    `Net Youden's J` = rinse_MSK_youdenJ
  )

sub_df <- read_tsv(file.path(RES_DIR, "clinical_subgroups.tsv"), show_col_types = FALSE) %>%
  filter(!grepl("NOS", stratum)) %>%
  mutate(
    s_clean = recode(stratum,
      "TCGA Oral Tongue" = "TCGA Oral Tongue (n = 128)",
      "TCGA Floor of Mouth" = "TCGA Floor of Mouth (n = 62)",
      "TCGA Buccal / Alveolar / Palate / Lip" = "TCGA Buccal/Alveolar/Palate/Lip (n = 51)",
      "TCGA Lifelong Never-Smokers" = "TCGA Never-Smokers (n = 86)",
      "TCGA Ever-Smokers (current/reformed)" = "TCGA Ever-Smokers (n = 217)",
      "TCGA Young Never-Smoking Tongue (<60 yr)" = "TCGA Young Never-Smoking Tongue (n = 23)",
      "MSK Primary OSCC" = "MSK Primary OSCC (n = 101)",
      "MSK Recurrent/Metastatic OSCC" = "MSK Recurrent/Metastatic OSCC (n = 81)"
    )
  ) %>%
  select(s_clean, `Tumour sensitivity` = rinse_sens_opt5, `Net Youden's J` = rinse_youdenJ_opt5) %>%
  bind_rows(adap_df, exp_prof) %>%
  mutate(s_clean = factor(s_clean, levels = rev(s_clean))) %>%
  pivot_longer(-s_clean, names_to = "metric", values_to = "val")

p6c_ylabs <- c(
  "Gene-specific recal.: ALDH2 + 30 u/wk (MSK)" = expression("Gene-specific recal.: " * italic("ALDH2") * " + 30 u/wk (MSK)"),
  "Gene-specific recal.: 40 py smoker (MSK)" = "Gene-specific recal.: 40 py smoker (MSK)",
  "Baseline gate: 1.0\u00d7 background (MSK)" = "Baseline gate: 1.0\u00d7 background (MSK)",
  "Adaptive gate: 0.6\u00d7 background (MSK)" = "Adaptive gate: 0.6\u00d7 background (MSK)",
  "MSK Recurrent/Metastatic OSCC (n = 81)" = "MSK Recurrent/Metastatic OSCC (n = 81)",
  "MSK Primary OSCC (n = 101)" = "MSK Primary OSCC (n = 101)",
  "TCGA Young Never-Smoking Tongue (n = 23)" = "TCGA Young Never-Smoking Tongue (n = 23)",
  "TCGA Ever-Smokers (n = 217)" = "TCGA Ever-Smokers (n = 217)",
  "TCGA Never-Smokers (n = 86)" = "TCGA Never-Smokers (n = 86)",
  "TCGA Buccal/Alveolar/Palate/Lip (n = 51)" = "TCGA Buccal/Alveolar/Palate/Lip (n = 51)",
  "TCGA Floor of Mouth (n = 62)" = "TCGA Floor of Mouth (n = 62)",
  "TCGA Oral Tongue (n = 128)" = "TCGA Oral Tongue (n = 128)"
)

p6c <- ggplot(sub_df, aes(x = val * 100, y = s_clean, color = metric, shape = metric)) +
  geom_hline(yintercept = 6.5, linetype = "dashed", color = "#9E9B93", linewidth = 0.42) +
  geom_line(aes(group = s_clean), color = "#D0CEC7", linewidth = 0.60) +
  geom_point(size = 2.25) +
  annotate("text", x = 55.3, y = 6.95, hjust = 0, size = 2.35, parse = TRUE,
           color = "#555555", label = "'TCGA WES (no '*italic('TERT')*'p)'") +
  annotate("text", x = 55.3, y = 6.05, hjust = 0, size = 2.35, parse = TRUE,
           color = "#555555", label = "'MSK-IMPACT (incl. '*italic('TERT')*'p)'") +
  scale_x_continuous(limits = c(55, 88.5), breaks = seq(60, 85, 5)) +
  scale_y_discrete(labels = p6c_ylabs) +
  scale_color_manual(
    breaks = c("Tumour sensitivity", "Net Youden's J"),
    values = c("Tumour sensitivity" = "#2A78D6", "Net Youden's J" = "#1B9E77"),
    name = NULL
  ) +
  scale_shape_manual(
    breaks = c("Tumour sensitivity", "Net Youden's J"),
    values = c("Tumour sensitivity" = 16, "Net Youden's J" = 17),
    name = NULL
  ) +
  labs(
    title = "C  Subsite, smoking & adaptive gating across anatomical and exposure strata",
    x = "Oral rinse performance at FP \u2264 5% (%)",
    y = NULL
  ) +
  theme_pub() +
  theme(legend.position = c(0.20, 0.20), legend.key.size = unit(0.34, "cm"),
        axis.text.y = element_text(size = 7.1))

fig6 <- plot_grid(
  plot_grid(p6a, p6b, ncol = 2, rel_widths = c(0.95, 1.05)),
  p6c,
  ncol = 1, rel_heights = c(1.06, 0.98)
)
save_fig(fig6, 6, 164.0)

# Figure 7: Peripheral-blood CH burden, external cohorts, decision curves, and two-step triage
hs_oncogenes <- c("HRAS", "PIK3CA", "NFE2L2", "FBXW7")
blood_df <- read_tsv(file.path(RES_DIR, "blood_ch_burden.tsv"), show_col_types = FALSE) %>%
  filter(gene != "KMT2D") %>%
  mutate(
    w_oral_rep = ifelse(gene %in% hs_oncogenes, oral_wmis, pmax(oral_wmis, oral_wnon)),
    w_blood_rep = ifelse(gene %in% hs_oncogenes, blood_wmis, pmax(blood_wmis, blood_wnon)),
    grp_col = case_when(
      compartment_category == "Tier A coding OSCC gene" ~ "Tier A coding (low selection)",
      compartment_category == "Canonical CH gene" ~ "Canonical blood CH",
      TRUE ~ "Oral Tier C/B (field-selected)"
    ),
    grp_col = factor(grp_col, levels = c(
      "Tier A coding (low selection)",
      "Canonical blood CH",
      "Oral Tier C/B (field-selected)"
    )),
    nx = case_when(
      gene == "DNMT3A" ~ -0.32,
      gene == "TET2" ~ 0.30,
      gene == "PPM1D" ~ -0.26,
      gene == "ASXL1" ~ 0.24,
      gene == "CHEK2" ~ 0.22,
      gene == "TP53" ~ 0.20,
      gene == "ATM" ~ 0.28,
      gene == "NFE2L2" ~ 0.30,
      gene == "HRAS" ~ -0.34,
      gene == "PIK3CA" ~ -0.36,
      gene == "CASP8" ~ 0.36,
      gene == "CDKN2A" ~ 0.44,
      gene == "FBXW7" ~ 0.26,
      gene == "CBL" ~ -0.34,
      gene == "NOTCH1" ~ -0.10,
      gene == "FAT1" ~ 0.14,
      gene == "NOTCH2" ~ 0.22,
      gene == "AJUBA" ~ -0.10,
      TRUE ~ 0.0
    ),
    ny = case_when(
      gene == "DNMT3A" ~ 0.14,
      gene == "TET2" ~ 0.10,
      gene == "PPM1D" ~ 0.14,
      gene == "ASXL1" ~ 0.12,
      gene == "CHEK2" ~ 0.10,
      gene == "TP53" ~ 0.08,
      gene == "ATM" ~ 0.08,
      gene == "NFE2L2" ~ 0.56,
      gene == "CASP8" ~ 0.54,
      gene == "CDKN2A" ~ 0.36,
      gene == "HRAS" ~ 0.20,
      gene == "FBXW7" ~ -0.44,
      gene == "PIK3CA" ~ -0.32,
      gene == "CBL" ~ 0.14,
      gene == "NOTCH1" ~ -0.34,
      gene == "FAT1" ~ -0.34,
      gene == "NOTCH2" ~ 0.26,
      gene == "AJUBA" ~ -0.34,
      TRUE ~ 0.0
    )
  )

p7a <- ggplot(blood_df, aes(x = w_oral_rep, y = w_blood_rep, color = grp_col)) +
  annotate("rect", xmin = 0.80, xmax = 3.20, ymin = 0.48, ymax = 1.78,
           fill = "#1B9E77", alpha = 0.10, color = "#1B9E77", linetype = "dotted", linewidth = 0.40) +
  geom_vline(xintercept = 1.0, linetype = "dashed", color = "#8C8980", linewidth = 0.42) +
  geom_hline(yintercept = 1.0, linetype = "dashed", color = "#8C8980", linewidth = 0.42) +
  geom_point(aes(size = pmax(blood_reportable_per_1000GE, 0.02)), shape = 16, alpha = 0.92) +
  geom_text_repel(
    aes(label = gene),
    nudge_x = blood_df$nx,
    nudge_y = blood_df$ny,
    size = 2.34,
    fontface = "italic",
    box.padding = 0.22,
    point.padding = 0.22,
    force = 1.9,
    max.overlaps = Inf,
    min.segment.length = 0,
    segment.size = 0.28,
    segment.color = "#6E6C66",
    seed = 7,
    show.legend = FALSE
  ) +
  annotate("text", x = 112, y = 205, hjust = 1, vjust = 1, size = 2.28, fontface = "bold", color = "#137557",
           label = "Tier A coding (6/6 blood q \u2265 0.76)\n31\u00d7 lower blood burden") +
  scale_x_log10(limits = c(0.35, 115), breaks = c(0.5, 1, 3, 10, 30, 80),
                labels = c("0.5", "1", "3", "10", "30", "80")) +
  scale_y_log10(limits = c(0.24, 215), breaks = c(0.5, 1, 3, 10, 30, 100),
                labels = c("0.5", "1", "3", "10", "30", "100")) +
  scale_color_manual(
    values = c(
      "Tier A coding (low selection)" = "#1B9E77",
      "Canonical blood CH" = "#D95F02",
      "Oral Tier C/B (field-selected)" = "#7570B3"
    ),
    name = NULL,
    guide = guide_legend(order = 1, nrow = 2, override.aes = list(size = 2.2))
  ) +
  scale_size_continuous(
    name = "Blood/1,000 GE",
    breaks = c(0.1, 1.0, 2.5),
    labels = c("0.1", "1", "2.5"),
    range = c(1.8, 4.1),
    guide = guide_legend(order = 2, nrow = 1, override.aes = list(color = "#444444", alpha = 0.9))
  ) +
  labs(
    title = "A  Oral vs leukocyte CH selection\n    (Lawson NanoSeq)",
    x = "Normal oral reportable dN/dS (n = 1,042)",
    y = "Matched blood dN/dS (n = 371)"
  ) +
  theme_pub() +
  theme(legend.position = "bottom", legend.box = "vertical",
        legend.key.size = unit(0.25, "cm"), legend.spacing.y = unit(1, "pt"),
        legend.title = element_text(size = 6.6, face = "bold"),
        legend.text = element_text(size = 6.6), legend.margin = margin(t = 0),
        plot.margin = margin(4.5, 6.5, 3.5, 6.0))

ext_base <- read_tsv(file.path(RES_DIR, "external_tertp_cna_and_stage.tsv"), show_col_types = FALSE) %>%
  filter(cohort_stratum %in% c(
    "Barthel 2017 TCGA Oral Cavity WGS-complete (+ TERT promoter)",
    "Muijlwijk 2024 Primary OCSCC: CNA-quiet diploid census (lcWGS CNA = 0%)",
    "Muijlwijk 2024 Primary OCSCC: IPW population estimate across all 802 screened cases",
    "Muijlwijk 2024 Primary OCSCC: AJCC8 Stage I IPW estimate (26 CNA-quiet, 209 CNA-other)",
    "TCGA HPV-neg Oral Cavity: CNA-quiet diploid stratum (measured CNA = 0%)",
    "TCGA Oral Cavity: AJCC Stage I (standard shedding 0.65%)",
    "TCGA Oral Cavity: AJCC Stage I-II early node-negative (standard 0.65%)",
    "MSK Oral Cavity: Primary tumours (TERTp assayed, standard 0.65%)"
  )) %>%
  mutate(
    s_lbl = case_when(
      grepl("Barthel", cohort_stratum) ~ "TCGA WGS + TERTp (n = 32)",
      grepl("CNA-quiet diploid census", cohort_stratum) ~ "Muijlwijk CNA-quiet (n = 73)*",
      grepl("all 802", cohort_stratum) ~ "Muijlwijk OSCC IPW (n = 802)",
      grepl("AJCC8 Stage I IPW", cohort_stratum) ~ "Muijlwijk stage I IPW (n = 235)",
      grepl("TCGA HPV-neg.*CNA-quiet", cohort_stratum) ~ "TCGA CNA-quiet (n = 64)*",
      grepl("TCGA Oral Cavity: AJCC Stage I \\(", cohort_stratum) ~ "TCGA AJCC stage I (n = 19)",
      grepl("TCGA Oral Cavity: AJCC Stage I-II", cohort_stratum) ~ "TCGA AJCC stage I\u2013II (n = 78)",
      TRUE ~ "MSK primary + TERTp (n = 101)"
    ),
    s_lbl = factor(s_lbl, levels = rev(c(
      "MSK primary + TERTp (n = 101)",
      "TCGA WGS + TERTp (n = 32)",
      "Muijlwijk OSCC IPW (n = 802)",
      "Muijlwijk stage I IPW (n = 235)",
      "Muijlwijk CNA-quiet (n = 73)*",
      "TCGA CNA-quiet (n = 64)*",
      "TCGA AJCC stage I (n = 19)",
      "TCGA AJCC stage I\u2013II (n = 78)"
    ))),
    close_pair = abs(multimodal_LLR_CNA_sens_FP5pct - bayes_LLR_sens_FP5pct) < 0.015
  )

ext_df <- ext_base %>%
  select(
    s_lbl, close_pair,
    "Discrete (FP \u2264 1%)" = discrete_sens_FP1pct,
    "Bayesian LLR (FP \u2264 1%)" = bayes_LLR_sens_FP1pct,
    "Bayesian LLR (FP \u2264 5%)" = bayes_LLR_sens_FP5pct,
    "LLR + CNA (FP \u2264 5%)" = multimodal_LLR_CNA_sens_FP5pct
  ) %>%
  pivot_longer(-c(s_lbl, close_pair), names_to = "rule", values_to = "sens") %>%
  mutate(
    rule = factor(rule, levels = c(
      "Discrete (FP \u2264 1%)",
      "Bayesian LLR (FP \u2264 1%)",
      "Bayesian LLR (FP \u2264 5%)",
      "LLR + CNA (FP \u2264 5%)"
    )),
    y_num = as.numeric(s_lbl) + case_when(
      close_pair & rule == "Bayesian LLR (FP \u2264 5%)" ~ -0.15,
      close_pair & rule == "LLR + CNA (FP \u2264 5%)" ~ +0.15,
      TRUE ~ 0.0
    )
  )

ext_seg <- ext_df %>%
  group_by(s_lbl) %>%
  summarise(y_row = first(as.numeric(s_lbl)), xmin = min(sens) * 100, xmax = max(sens) * 100, .groups = "drop")

p7b_ylabs <- expression(
  "TCGA AJCC stage I\u2013II (n = 78)",
  "TCGA AJCC stage I (n = 19)",
  "TCGA CNA-quiet (n = 64)*",
  "Muijlwijk CNA-quiet (n = 73)*",
  "Muijlwijk stage I IPW (n = 235)",
  "Muijlwijk OSCC IPW (n = 802)",
  "TCGA WGS + " * italic("TERT") * "p (n = 32)",
  "MSK primary + " * italic("TERT") * "p (n = 101)"
)

p7b <- ggplot(ext_df, aes(x = sens * 100, y = y_num, color = rule, shape = rule)) +
  geom_segment(data = ext_seg, aes(x = xmin, xend = xmax, y = y_row, yend = y_row),
               inherit.aes = FALSE, color = "#D5D3CC", linewidth = 0.60) +
  geom_point(size = 2.15) +
  scale_x_continuous(limits = c(35, 92), breaks = seq(40, 90, 10)) +
  scale_y_continuous(breaks = seq_along(levels(ext_base$s_lbl)),
                     labels = p7b_ylabs, expand = expansion(add = 0.55)) +
  scale_color_manual(
    values = c(
      "Discrete (FP \u2264 1%)" = "#7570B3",
      "Bayesian LLR (FP \u2264 1%)" = "#1B9E77",
      "Bayesian LLR (FP \u2264 5%)" = "#2A78D6",
      "LLR + CNA (FP \u2264 5%)" = "#111111"
    ),
    name = NULL
  ) +
  scale_shape_manual(
    values = c(
      "Discrete (FP \u2264 1%)" = 15,
      "Bayesian LLR (FP \u2264 1%)" = 17,
      "Bayesian LLR (FP \u2264 5%)" = 16,
      "LLR + CNA (FP \u2264 5%)" = 18
    ),
    name = NULL
  ) +
  labs(
    title = expression(bold("B  External " * bolditalic("TERT") * " promoter & stage I\u2013II")),
    subtitle = "Tier A + CNA: 97.6% (stage I 95.3%); *diploid CNA = 0%",
    x = "MSK-trained oral-rinse sensitivity (%)",
    y = NULL
  ) +
  theme_pub() +
  theme(legend.position = "bottom", legend.justification = c(0.85, 0.5),
        legend.key.size = unit(0.27, "cm"), legend.spacing.x = unit(3, "pt"),
        legend.text = element_text(size = 6.7), legend.margin = margin(t = 0),
        axis.text.y = element_text(size = 6.8),
        plot.margin = margin(4.5, 8.5, 3.5, 5.5)) +
  guides(color = guide_legend(nrow = 2), shape = guide_legend(nrow = 2))

dca_df <- read_tsv(file.path(RES_DIR, "decision_curve_analysis.tsv"), show_col_types = FALSE) %>%
  filter(
    prevalence == 0.01,
    model %in% c(
      "Treat all (biopsy everyone)",
      "Naive core-7",
      "Background-aware Tier A",
      "Discrete VAF-gated (FP <= 5%)",
      "Bayesian composite LLR (FP <= 1%)",
      "Multimodal Bayesian LLR + lcWGS CNA (FP <= 5%)"
    )
  ) %>%
  mutate(
    m_lbl = recode(model,
      "Treat all (biopsy everyone)" = "Biopsy all",
      "Naive core-7" = "Naive core-7",
      "Background-aware Tier A" = "Tier A (fixed)",
      "Discrete VAF-gated (FP <= 5%)" = "Discrete (FP \u2264 5%)",
      "Bayesian composite LLR (FP <= 1%)" = "Bayesian LLR (FP \u2264 1%)",
      "Multimodal Bayesian LLR + lcWGS CNA (FP <= 5%)" = "LLR + CNA (FP \u2264 5%)"
    ),
    m_lbl = factor(m_lbl, levels = c(
      "LLR + CNA (FP \u2264 5%)",
      "Bayesian LLR (FP \u2264 1%)",
      "Discrete (FP \u2264 5%)",
      "Tier A (fixed)",
      "Naive core-7",
      "Biopsy all"
    ))
  )

c7_neg_thr_pct <- dca_df %>%
  filter(m_lbl == "Naive core-7", NB_TCGA_per_1000 < 0) %>%
  summarise(min_pt = min(threshold_prob_pt) * 100) %>%
  pull(min_pt)

p7c <- ggplot(dca_df, aes(x = threshold_prob_pt * 100, y = NB_TCGA_per_1000, color = m_lbl, linetype = m_lbl)) +
  geom_hline(yintercept = 0, color = "#666666", linewidth = 0.50, linetype = "dotted") +
  geom_line(linewidth = 0.80) +
  geom_point(shape = 16, size = 1.60) +
  annotate("text", x = 1.55, y = -2.50, hjust = 0, size = 2.30, color = "#333333",
           label = sprintf("Biopsy-none (NB = 0);\nNaive core-7 < 0 from %.1f%% threshold", c7_neg_thr_pct)) +
  scale_x_continuous(breaks = c(0.5, 1, 2, 3, 4, 5)) +
  scale_y_continuous(breaks = seq(-2, 8, 2)) +
  coord_cartesian(xlim = c(0.45, 5.15), ylim = c(-3.8, 8.6)) +
  scale_color_manual(
    values = c(
      "LLR + CNA (FP \u2264 5%)" = "#111111",
      "Bayesian LLR (FP \u2264 1%)" = "#1B9E77",
      "Discrete (FP \u2264 5%)" = "#2A78D6",
      "Tier A (fixed)" = "#7570B3",
      "Naive core-7" = "#D95F02",
      "Biopsy all" = "#888888"
    ),
    name = NULL
  ) +
  scale_linetype_manual(
    values = c(
      "LLR + CNA (FP \u2264 5%)" = "solid",
      "Bayesian LLR (FP \u2264 1%)" = "solid",
      "Discrete (FP \u2264 5%)" = "dashed",
      "Tier A (fixed)" = "dotdash",
      "Naive core-7" = "longdash",
      "Biopsy all" = "twodash"
    ),
    name = NULL
  ) +
  labs(
    title = "C  Decision curve net benefit\n    (1% prevalence, held-out TCGA)",
    x = expression("Referral threshold " * italic(p)[t] * " (%)"),
    y = "Net OSCCs per 1,000 screenees"
  ) +
  theme_pub() +
  theme(legend.position = "bottom", legend.key.size = unit(0.28, "cm"),
        legend.key.width = unit(0.48, "cm"),
        legend.text = element_text(size = 6.6), legend.margin = margin(t = 0),
        plot.margin = margin(4.5, 9.0, 4.0, 6.0)) +
  guides(color = guide_legend(nrow = 3), linetype = guide_legend(nrow = 3))

triage_df <- read_tsv(file.path(RES_DIR, "two_step_sequential_pathway.tsv"), show_col_types = FALSE)
r_mm_25 <- triage_df %>% filter(grepl("^Multimodal", step1_rinse_rule) & grepl("Poell clinical threshold", step2_reflex_brush_rule))
r_b1_25 <- triage_df %>% filter(grepl("FP <= 1%", step1_rinse_rule) & grepl("Poell clinical threshold", step2_reflex_brush_rule))

ppv_df <- bind_rows(
  tibble(
    pathway = "1-step: Multimodal rinse (FP 4.6%)",
    "0.3% Smokers\n\u226550 yr" = r_mm_25$step1_PPV_MSK_prev_0p3pct * 100,
    "1.0% High-risk\nclinic" = r_mm_25$step1_PPV_MSK_prev_1pct * 100,
    "5.0% Symptomatic\nreferral" = r_mm_25$step1_PPV_MSK_prev_5pct * 100
  ),
  tibble(
    pathway = "1-step: Bayesian LLR rinse (FP 0.9%)",
    "0.3% Smokers\n\u226550 yr" = r_b1_25$step1_PPV_MSK_prev_0p3pct * 100,
    "1.0% High-risk\nclinic" = r_b1_25$step1_PPV_MSK_prev_1pct * 100,
    "5.0% Symptomatic\nreferral" = r_b1_25$step1_PPV_MSK_prev_5pct * 100
  ),
  tibble(
    pathway = "2-step: Multimodal \u2192 Brush (\u22652.5%)",
    "0.3% Smokers\n\u226550 yr" = r_mm_25$joint_PPV_MSK_prev_0p3pct * 100,
    "1.0% High-risk\nclinic" = r_mm_25$joint_PPV_MSK_prev_1pct * 100,
    "5.0% Symptomatic\nreferral" = r_mm_25$joint_PPV_MSK_prev_5pct * 100
  ),
  tibble(
    pathway = "2-step: Bayesian LLR (\u22641%) \u2192 Brush (\u22652.5%)",
    "0.3% Smokers\n\u226550 yr" = r_b1_25$joint_PPV_MSK_prev_0p3pct * 100,
    "1.0% High-risk\nclinic" = r_b1_25$joint_PPV_MSK_prev_1pct * 100,
    "5.0% Symptomatic\nreferral" = r_b1_25$joint_PPV_MSK_prev_5pct * 100
  )
) %>%
  pivot_longer(-pathway, names_to = "setting", values_to = "ppv") %>%
  mutate(
    setting = factor(setting, levels = c(
      "0.3% Smokers\n\u226550 yr", "1.0% High-risk\nclinic", "5.0% Symptomatic\nreferral"
    )),
    pathway = factor(pathway, levels = c(
      "1-step: Multimodal rinse (FP 4.6%)",
      "1-step: Bayesian LLR rinse (FP 0.9%)",
      "2-step: Multimodal \u2192 Brush (\u22652.5%)",
      "2-step: Bayesian LLR (\u22641%) \u2192 Brush (\u22652.5%)"
    ))
  )

p7d <- ggplot(ppv_df, aes(x = setting, y = ppv, fill = pathway)) +
  geom_col(position = position_dodge(width = 0.82), width = 0.74) +
  geom_text(
    aes(label = sprintf("%.1f%%", ppv)),
    position = position_dodge(width = 0.82),
    angle = 90,
    hjust = -0.10,
    vjust = 0.50,
    size = 2.30,
    color = "#222222"
  ) +
  scale_y_continuous(limits = c(0, 138), breaks = seq(0, 100, 25)) +
  scale_fill_manual(
    values = c(
      "1-step: Multimodal rinse (FP 4.6%)" = "#D95F02",
      "1-step: Bayesian LLR rinse (FP 0.9%)" = "#7570B3",
      "2-step: Multimodal \u2192 Brush (\u22652.5%)" = "#2A78D6",
      "2-step: Bayesian LLR (\u22641%) \u2192 Brush (\u22652.5%)" = "#1B9E77"
    ),
    name = NULL
  ) +
  labs(
    title = "D  Two-step sequential triage\n    (rinse \u2192 focal brush)",
    subtitle = "Step 1 discharges 95.4%\u201399.1%; 2-step spec. 99.95%\u201399.99%",
    x = NULL,
    y = "Positive predictive value (%)"
  ) +
  theme_pub() +
  theme(legend.position = "bottom", legend.direction = "vertical",
        legend.key.size = unit(0.25, "cm"), legend.spacing.y = unit(0.5, "pt"),
        legend.text = element_text(size = 6.5), legend.margin = margin(t = 0),
        axis.text.x = element_text(size = 6.8, lineheight = 0.96),
        plot.margin = margin(4.5, 9.0, 4.0, 5.5)) +
  guides(fill = guide_legend(ncol = 1))

fig7 <- plot_grid(
  plot_grid(p7a, p7b, ncol = 2, rel_widths = c(0.96, 1.04)),
  plot_grid(p7c, p7d, ncol = 2, rel_widths = c(0.96, 1.04)),
  ncol = 1, rel_heights = c(1.0, 1.02)
)
save_fig(fig7, 7, 158.0)


while (grDevices::dev.cur() > 1L) grDevices::dev.off()
cat("Saved Figure1-Figure7 PDFs in figures/.\n")
