suppressPackageStartupMessages({ library(dplyr); library(tidyr); library(readr); library(ggplot2) })

root   <- "/Users/xiulinyang/Desktop/TODO/parallel-finetune/"
gb_tsv <- paste0(root, "grambank_scores_with_DE.tsv")
ex_tsv <- paste0(root, "grambank/lang_features.tsv")
EXTRA  <- c("ttr")
FEATS  <- c("word_order", "fusion", "flexivity", "gender_nc", "locus_of_marking", EXTRA)
LABEL  <- c(word_order = "Word order", fusion = "Fusion", flexivity = "Flexivity",
            gender_nc = "Gender / NC", locus_of_marking = "Locus of marking",
            ttr = "TTR", word_entropy = "Word entropy", markedness = "Markedness")
out <- "feature_pairs"

lang_name <- c(EN = "English", FR = "French", DE = "German", RU = "Russian", FI = "Finnish",
               PL = "Polish", ZH = "Chinese", AR = "Arabic", TR = "Turkish", KO = "Korean")
pal <- setNames(RColorBrewer::brewer.pal(10, "Paired"), names(lang_name))

gb <- read_tsv(gb_tsv, show_col_types = FALSE) %>%
  inner_join(read_tsv(ex_tsv, show_col_types = FALSE) %>% mutate(language = toupper(language)) %>%
               select(language, all_of(EXTRA)), by = "language") %>%
  select(language, all_of(FEATS))
stopifnot(nrow(gb) == 10)
en <- gb %>% filter(language == "EN")
versions <- list(
  raw  = gb,
  dist = gb %>% filter(language != "EN") %>% mutate(across(all_of(FEATS), ~ abs(.x - en[[cur_column()]]))))

lv <- unname(LABEL[FEATS])
for (v in names(versions)) {
  d <- versions[[v]]
  pairs <- expand_grid(i = seq_along(FEATS), j = seq_along(FEATS))
  
  # lower triangle: x = column feature, y = row feature, one point per language
  pts <- pairs %>% filter(i > j) %>% rowwise() %>%
    do(tibble(language = d$language, x = d[[FEATS[.$j]]], y = d[[FEATS[.$i]]],
              row = LABEL[FEATS[.$i]], col = LABEL[FEATS[.$j]])) %>% ungroup()
  # upper triangle: rho text
  txt <- pairs %>% filter(i < j) %>% rowwise() %>%
    mutate(rho = cor(d[[FEATS[i]]], d[[FEATS[j]]], method = "spearman"),
           p = suppressWarnings(cor.test(d[[FEATS[i]]], d[[FEATS[j]]], method = "spearman", exact = FALSE)$p.value),
           row = LABEL[FEATS[i]], col = LABEL[FEATS[j]]) %>% ungroup()
  # each upper panel shares its column's x range and row's y range (facet scales), so put the
  # text in the middle of those ranges
  rng <- function(f) range(d[[f]])
  txt <- txt %>% rowwise() %>%
    mutate(x = mean(rng(FEATS[j])), y = mean(rng(FEATS[i]))) %>% ungroup()
  diag <- tibble(row = lv, col = lv) %>%
    mutate(x = sapply(FEATS, function(f) mean(rng(f))), y = x)
  
  fix <- function(df) mutate(df, row = factor(row, levels = lv), col = factor(col, levels = lv))
  g <- ggplot() +
    geom_tile(data = fix(txt), aes(x, y, fill = rho), width = Inf, height = Inf, alpha = 0.55) +
    geom_text(data = fix(txt), aes(x, y, label = sprintf("%.2f%s", rho, ifelse(p < .05, "*", ""))),
              size = 4.2) +
    geom_smooth(data = fix(pts), aes(x, y), method = "lm", formula = y ~ x, se = FALSE,
                colour = "grey50", linewidth = 0.4) +
    geom_point(data = fix(pts), aes(x, y, colour = language), size = 2) +
    geom_text(data = fix(pts), aes(x, y, label = language), size = 2.2, vjust = -0.9, colour = "grey25") +
    geom_text(data = fix(diag), aes(x, y, label = row), size = 3.6, fontface = "bold") +
    facet_grid(row ~ col, scales = "free") +
    scale_x_continuous(expand = expansion(mult = 0.12)) +
    scale_y_continuous(expand = expansion(mult = 0.18)) +
    scale_colour_manual(values = pal, guide = "none") +
    scale_fill_gradientn(colours = c("#2166AC", "#92C5DE", "#F7F7F7", "#F4A582", "#B2182B"),
                         limits = c(-1, 1), name = "Spearman") +
    labs(x = NULL, y = NULL,
         title = if (v == "raw") "Feature values (10 languages)" else "|value - English| (9 languages)",
         caption = "lower: one point per language; upper: Spearman rho (* uncorrected p < .05)") +
    theme_bw(base_size = 9) +
    theme(strip.text = element_blank(), strip.background = element_blank(),
          panel.grid = element_blank(), axis.text = element_text(size = 6.5))
  print(g)
}
