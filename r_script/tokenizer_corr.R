library(dplyr); library(tidyr); library(readr); library(ggplot2)

# ---------------------------------------------------------------- paths
comp_tsv  <- "composite_rank_withud.tsv"   # z_* per model
ctc_tsv   <- "token_features/ctc_test.tsv"
renyi_tsv <- "token_features/rentropy_test.tsv"
zipf_tsv  <- "token_features/zipf_alpha_results_test.tsv"
dir.create("vis", showWarnings = FALSE)

LANG_ORDER    <- c("FR", "EN", "DE", "RU", "PL", "ZH","FI",  "KO", "TR","AR")
LANG_ENCODING <- c("French", "English", "German", "Russian", "Polish", "Chinese",
                   "Finnish", "Korean", "Turkish", "Arabic")
task_labels <- c(nll = "NLL", ks = "KS", blimp = "MultiBLiMP", xnli = "XNLI",
                 massive_data = "MASSIVE", `sib-200` = "SIB-200", ud = "UD POS", ud_parsing = "UD parsing")

# ---------------------------------------------------------------- performance (already z-scored, higher = better)
comp <- read_tsv(comp_tsv, show_col_types = FALSE) %>%
  mutate(language = toupper(language), tokenization = tolower(tokenization),
         vocab_size = as.numeric(vocab_size))
zcols <- grep("^z_", names(comp), value = TRUE)
zcols <- zcols[!grepl("^z_(nll|ks)_", zcols)]          # z_nll / z_ks = data sets already averaged
model_data <- comp %>%
  select(language, tokenization, vocab_size, all_of(zcols)) %>%
  pivot_longer(all_of(zcols), names_to = "EvalMetric", values_to = "z", names_prefix = "z_") %>%
  filter(!is.na(z)) %>%
  mutate(tokenization = factor(tokenization, levels = c("bpe", "unigram", "superbpe")))
cat("tasks:", paste(unique(model_data$EvalMetric), collapse = ", "), "\n")

# ---------------------------------------------------------------- tokenizer measures
read_measure <- function(path, col) {
  read_tsv(path, show_col_types = FALSE) %>% rename_with(tolower) %>%
    rename(any_of(c(language = "lang", tokenization = "tokalg", tokenization = "tokenizer",
                    vocab_size = "vocabsize"))) %>%
    transmute(language = toupper(language), tokenization = tolower(tokenization),
              vocab_size = as.numeric(vocab_size), !!col := .data[[col]])
}
measures <- read_measure(ctc_tsv, "ctc") %>%
  full_join(read_measure(renyi_tsv, "renyi"), by = c("language", "tokenization", "vocab_size")) %>%
  full_join(read_measure(zipf_tsv, "alpha"), by = c("language", "tokenization", "vocab_size")) %>%
  full_join(read_measure(zipf_tsv, "r2"),    by = c("language", "tokenization", "vocab_size"))

R2_MIN <- 0.9
low_r2 <- measures %>% filter(!is.na(r2), r2 < R2_MIN)
if (nrow(low_r2)) { cat("R² <", R2_MIN, "-> excluded from the R² analyses:\n"); print(low_r2) }
# measures <- measures %>% mutate(r2 = ifelse(!is.na(r2) & r2 < R2_MIN, NA, r2))

measures <- measures %>% mutate(bad = !is.na(r2) & r2 < R2_MIN,
                                r2 = ifelse(bad, NA, r2), alpha = ifelse(bad, NA, alpha)) %>% select(-bad)


model_data2 <- model_data %>%
  left_join(measures, by = c("language", "tokenization", "vocab_size"))
miss <- model_data2 %>% filter(is.na(ctc) | is.na(renyi) | is.na(alpha) | is.na(r2)) %>%
  distinct(language, tokenization, vocab_size)
if (nrow(miss)) { cat("models without a tokenizer measure:\n"); print(miss, n = Inf) }

MEASURE_LABEL <- c(ctc = "CTC", renyi = "Rényi Entropy", alpha = "Zipfian alpha", r2 = "Zipfian R²")

# ---------------------------------------------------------------- 1) mean z per model vs measure
mean_z_cor <- model_data2 %>%
  group_by(language, tokenization, vocab_size, ctc, renyi, alpha, r2) %>%
  summarise(mean_z = mean(z, na.rm = TRUE), .groups = "drop") %>%
  mutate(LanguageName = factor(language, levels = LANG_ORDER, labels = LANG_ENCODING))

cor_long <- mean_z_cor %>%
  pivot_longer(c(ctc, renyi, alpha, r2), names_to = "measure", values_to = "value") %>%
  mutate(value = if_else(measure == "renyi", value, value),
         measure = factor(MEASURE_LABEL[measure], levels = MEASURE_LABEL))

stars <- function(p) ifelse(p < .001, "***", ifelse(p < .01, "**", ifelse(p < .05, "*", "")))
cor_labels <- cor_long %>% filter(!is.na(value)) %>% group_by(measure) %>%
  summarise(rho = cor(value, mean_z, method = "spearman"),
            p_val = cor.test(value, mean_z, method = "spearman", exact = FALSE)$p.value, .groups = "drop") %>%
  mutate(label = paste0("rho = ", round(rho, 3), stars(p_val)))
print(cor_labels)

ggplot(cor_long %>% filter(!is.na(value)), aes(value, mean_z)) +
  geom_smooth(method = "lm", se = TRUE, color = "black", linewidth = 0.6, fill = "grey80", alpha = 0.3) +
  geom_point(aes(color = LanguageName, shape = tokenization), size = 1.5, alpha = 0.8) +
  geom_text(data = cor_labels, aes(x = -Inf, y = Inf, label = label),
            hjust = -0.1, vjust = 1.5, inherit.aes = FALSE, size = 4) +
  facet_wrap(~ measure, scales = "free_x", nrow = 1) +
  scale_color_brewer(palette = "Paired") +
  scale_shape_manual(values = c(bpe = 16, unigram = 17, superbpe = 15)) +
  guides(shape = guide_legend(order = 1, nrow = 1),
         color = guide_legend(order = 2, nrow = 1)) +
  labs(x = "Measure Value", y = "Mean Z-Score", color = "Language", shape = "Tokenization") +
  theme_bw(base_size = 11) +
  theme(strip.background = element_rect(fill = "grey92", colour = NA),
        legend.position = "bottom", legend.box = "vertical",
        legend.key.size = grid::unit(0.1, "cm"), legend.text = element_text(size = 12),
        legend.title = element_text(size = 12), legend.spacing.y = grid::unit(0.03, "cm"),
        strip.text = element_text(size = 12), legend.key.width = grid::unit(0, "cm"),
        legend.box.margin = margin(t = -10))
ggsave("vis/correlation_tokenizer.pdf", width = 9.3, height = 3.7)

# ---------------------------------------------------------------- 2) per task x language
task_level <- model_data2 %>%
  filter(EvalMetric %in% names(task_labels)) %>%
  mutate(TaskLabel = factor(task_labels[EvalMetric], levels = task_labels),
         LanguageName = factor(language, levels = LANG_ORDER, labels = LANG_ENCODING),
         ctc = log10(ctc), renyi = renyi)

make_plot <- function(data, metric_col, metric_name, filename) {
  plot_df <- data %>% rename(metric_value = !!sym(metric_col)) %>% filter(!is.na(metric_value))
  labs_df <- plot_df %>% group_by(TaskLabel, LanguageName) %>%
    summarise(rho = cor(metric_value, z, method = "spearman"),
              p_val = cor.test(metric_value, z, method = "spearman", exact = FALSE)$p.value,
              .groups = "drop") %>%
    mutate(label = paste0("ρ=", round(rho, 2), stars(p_val)))
  ggplot(plot_df, aes(metric_value, z)) +
    geom_smooth(method = "lm", se = TRUE, color = "black", linewidth = 0.5, fill = "grey80", alpha = 0.3) +
    geom_point(aes(color = LanguageName, shape = tokenization), size = 1.2, alpha = 0.8) +
    geom_text(data = labs_df, aes(x = -Inf, y = Inf, label = label),
              hjust = -0.05, vjust = 1.5, inherit.aes = FALSE, size = 2.5) +
    facet_grid(TaskLabel ~ LanguageName, scales = "free") +
    scale_color_brewer(palette = "Paired") +
    scale_shape_manual(values = c(bpe = 16, unigram = 17, superbpe = 15)) +
    labs(x = metric_name, y = "Z-Score", color = "Language", shape = "Tokenization") +
    theme_bw(base_size = 9) +
    theme(strip.background = element_rect(fill = "grey92", colour = NA),
          strip.text.x = element_text(size = 8), strip.text.y = element_text(size = 7, angle = 0),
          legend.position = "bottom", panel.grid.minor = element_blank(),
          axis.text.x = element_text(angle = 45, hjust = 1))
  ggsave(filename, width = 12, height = 1.35 * nlevels(droplevels(plot_df$TaskLabel)) + 2)
}
make_plot(task_level, "ctc",   "Log10 Corpus Token Count", "vis/task_ctc.pdf")
make_plot(task_level, "renyi", "Rényi Entropy",  "vis/task_renyi.pdf")
make_plot(task_level, "alpha", "Zipfian Alpha",            "vis/task_zipf.pdf")
make_plot(task_level, "r2",    "Zipfian R²",               "vis/task_zipf_r2.pdf")