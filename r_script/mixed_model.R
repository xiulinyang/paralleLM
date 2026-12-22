suppressPackageStartupMessages({
  library(dplyr); library(tidyr); library(readr); library(tibble)
  library(lme4); library(lmerTest)
})

args <- commandArgs(trailingOnly = TRUE)
tsv  <- "/Users/xiulinyang/parallel-finetune/composite_rank_withud.tsv"


model_data <- read_tsv(tsv, show_col_types = FALSE) %>%
  select(language, tokenization, vocab_size, starts_with("z_")) %>%
  pivot_longer(starts_with("z_"), names_to = "EvalMetric", values_to = "z",
               names_prefix = "z_") %>%
  filter(!is.na(z)) %>%                     
  mutate(language       = toupper(language),
         tokenization   = factor(tokenization, levels = c("bpe", "unigram", "superbpe")),
         
         EvalMetric     = factor(EvalMetric),
         vocab_size_log = as.numeric(scale(log2(vocab_size), scale = FALSE)), 
         tok_unigram    = as.numeric(tokenization == "unigram"),
         tok_superbpe   = as.numeric(tokenization == "superbpe"))


df_morph <- tribble(
  ~language, ~ttr,                 ~word_entropy,
  "KO", 0.2698365022243632,  14.510381020142816,
  "FI", 0.25529278513318093, 13.532797890828174,
  "PL", 0.1766043859571336,  12.658343884537022,
  "TR", 0.17022650286997976, 13.561676915921366,
  "AR", 0.10984028924443433, 11.160923859026532,
  "RU", 0.08521017094805157, 13.20349657166333,
  "FR", 0.08477032467436306, 10.923495145712018,
  "DE", 0.06477062191463166, 11.563690980092996,
  "ZH", 0.058693340107905154,11.16001245566799,
  "EN", 0.03989490592111807, 10.151326224469495)

df_dist <- tribble(
  ~language, ~dist_en,
  "ZH", 0.4899, "FR", 0.4542, "DE", 0.4033, "RU", 0.4975, "AR", 0.4914,
  "PL", 0.5117, "TR", 0.5712, "FI", 0.4675, "KO", 0.5305, "EN", 0)


df_speakers <- tibble::tribble(
  ~language,  ~speakers_M,
  "EN",   1500.0,
  "ZH",   1200.0,
  "AR",     334.9,
  "FR",     333.5,
  "RU",    210.3,
  "DE",     133.4,
  "TR",     93.7,
  "KO",      82.2,
  "PL",      45.5,
  "FI",      5.6
)


df_typo <- tribble(
  ~language, ~markedness,
  "ZH", 0.5835085154692192, "FR", 0.5912192911048656, "DE", 0.6605852041249318,
  "RU", 0.5712968643397408, "AR", 0.5889833581241402, "TR", 0.5666405000699193,
  "FI", 0.5779488471888592, "KO", 0.5591333185257312, "EN", 0.6025386649821967,
  "PL", 0.6031047623241095)

df_lang_features <- df_morph %>%
  left_join(df_dist, by = "language") %>%
  left_join(df_speakers, by = "language") %>%
  left_join(df_typo, by = "language") %>%

  mutate(ttr_z          = as.numeric(scale(ttr)),
         word_entropy_z = as.numeric(scale(word_entropy)),
         dist_en_z      = as.numeric(scale(dist_en)),
         speakers_z     = as.numeric(scale(log(speakers_M))))
         # markedness_z   = as.numeric(scale(markedness)))


# ---------------------------------------------------------------- language-level performance
# mean over tasks of the language mean (each task counts once); NLL/KS per-dataset columns excluded
lang_perf <- model_data %>%
  filter(!grepl("^(nll|ks)_", EvalMetric)) %>%
  group_by(language, EvalMetric) %>% summarise(z = mean(z), .groups = "drop") %>%
  group_by(language) %>% summarise(score = mean(z), .groups = "drop")

# ---------------------------------------------------------------- correlations
FEATS <- c(ttr = "TTR", word_entropy = "Word entropy", dist_en = "Distance to English (URIEL+)",
           speakers_M = "Speakers (M, log)")
FEATS <- FEATS[names(FEATS) %in% names(df_lang_features)]       # skip features that are not defined
dat <- df_lang_features %>% inner_join(lang_perf, by = "language") %>%
  mutate(across(any_of("speakers_M"), log))

set.seed(1)
perm_p <- function(x, y, n = 10000) {
  obs <- cor(x, y, method = "spearman")
  null <- replicate(n, cor(sample(x), y, method = "spearman"))
  (sum(abs(null) >= abs(obs) - 1e-12) + 1) / (n + 1)
}
stats <- tibble(feature = names(FEATS)) %>% rowwise() %>%
  mutate(d = list(if (feature == "dist_en") filter(dat, language != "EN") else dat),  # EN is the reference
         n = nrow(d),
         rho = cor(d[[feature]], d$score, method = "spearman"),
         p = perm_p(d[[feature]], d$score)) %>% ungroup() %>% select(-d) %>%
  mutate(p_adj = p.adjust(p, "BH"),
         stars = ifelse(p_adj < .001, "***", ifelse(p_adj < .01, "**",
                                                    ifelse(p_adj < .05, "*", ifelse(p_adj < .10, "\u2020", "")))),
         panel = factor(FEATS[feature], levels = FEATS),
         lab = sprintf("rho == '%.2f%s'", rho, stars),
         hx = ifelse(rho >= 0, -Inf, Inf), hj = ifelse(rho >= 0, -0.08, 1.08))
print(stats %>% select(feature, n, rho, p, p_adj) %>% mutate(across(where(is.double), ~ round(.x, 3))))

# ---------------------------------------------------------------- figure
library(ggplot2); library(ggrepel)
LANG_COL <- setNames(RColorBrewer::brewer.pal(10, "Paired"),
                     c("FR", "EN", "DE", "RU", "FI", "PL", "ZH", "AR", "TR", "KO"))
pd <- dat %>% pivot_longer(all_of(names(FEATS)), names_to = "feature", values_to = "x") %>%
  filter(!(feature == "dist_en" & language == "EN")) %>%
  mutate(panel = factor(FEATS[feature], levels = FEATS))
# g <- ggplot(pd, aes(x, score)) +
#   geom_smooth(method = "lm", formula = y ~ x, colour = "grey30", fill = "grey80", alpha = 0.35, linewidth = 0.6) +
#   geom_point(aes(colour = language), size = 3.2) +
#   geom_text_repel(aes(label = language, colour = language), size = 4, seed = 1,
#                   min.segment.length = 0, segment.colour = "grey70", show.legend = FALSE) +
#   geom_text(data = stats, aes(x = hx, y = Inf, label = lab, hjust = hj), vjust = 1.5,
#             parse = TRUE, size = 5.2, inherit.aes = FALSE) +
#   facet_wrap(~ panel, nrow = 1, scales = "free_x") +
#   scale_y_continuous(expand = expansion(mult = c(0.05, 0.18))) +
#   scale_colour_manual(values = LANG_COL, guide = "none") +
#   labs(x = NULL, y = "Mean z-score") +
#   theme_bw(base_size = 15) +
#   theme(strip.background = element_rect(fill = "grey92", colour = NA),
#         strip.text = element_text(size = 13), panel.grid.minor = element_blank())
# print(g)
# 
# ggsave('preregister_corr.pdf', g)

# 
model_data2 <- model_data %>% left_join(df_lang_features, by = "language")
stopifnot(!anyNA(model_data2$ttr_z))

cat(sprintf("rows=%d  LMs=%d  languages=%d  metrics=%s\n\n", nrow(model_data2),
            n_distinct(paste(model_data2$language, model_data2$tokenization, model_data2$vocab_size)),
            n_distinct(model_data2$language), paste(levels(model_data2$EvalMetric), collapse = ",")))

cat("== correlations among language-level predictors (n = 10 languages) ==\n")
print(round(cor(df_lang_features %>% select(ends_with("_z"))), 2))


m2 <- lmer(
  z ~ tokenization + vocab_size_log + ttr_z + dist_en_z + 
    (tok_unigram + tok_superbpe + vocab_size_log + dist_en_z + ttr_z|| EvalMetric) + (1|language),
  data = model_data2)

summary(m2)




name_sum <- function(f) {
  cs <- contr.sum(nlevels(f))
  colnames(cs) <- levels(f)[-nlevels(f)]
  cs
}

model_data3 <- model_data3 %>%
  mutate(
    language = factor(language)
  )

class(model_data3$language)
class(model_data3$tokenization)

nlevels(model_data3$language)
nlevels(model_data3$tokenization)

table(model_data3$language)
table(model_data3$tokenization)

contrasts(model_data3$language) <-
  name_sum(model_data3$language)

contrasts(model_data3$tokenization) <-
  name_sum(model_data3$tokenization)


S <- contrasts(model_data3$tokenization)


L <- contrasts(model_data3$language)
lang_cols <- paste0("lang_s", seq_len(ncol(L)))

model_data3[lang_cols] <- as.data.frame(
  L[as.character(model_data3$language), , drop = FALSE]
)



model_data3 <- model_data3 %>%
  mutate(
    tok_s1 = S[as.character(tokenization), 1],
    tok_s2 = S[as.character(tokenization), 2]
  )



model_data3$vocab_size_log_c <-
  model_data3$vocab_size_log -
  mean(model_data3$vocab_size_log, na.rm = TRUE)


m_with_lang <- lmer(
  z ~ tokenization * language +
    vocab_size_log_c * language +
    (tok_s1 + tok_s2 + vocab_size_log_c +
       lang_s1 + lang_s2 + lang_s3 + lang_s4 + lang_s5 +
       lang_s6 + lang_s7 + lang_s8 + lang_s9|| EvalMetric),
  data = model_data3,
  control = lmerControl(optimizer = "bobyqa",optCtrl = list(maxfun = 200000))
)

b <- fixef(m_with_lang)

summary(m_with_lang)
library(emmeans)
emm_options(lmer.df = "satterthwaite")
contrast(emmeans(m_with_lang, ~ language), "eff")                                   # language main effects, all 10
contrast(emmeans(m_with_lang, ~ tokenization), "eff")                               # tokenizer main effects, all 3
contrast(emmeans(m_with_lang, ~ tokenization * language), interaction = c("eff", "eff"))  # all 30 interaction terms
contrast(emtrends(m_with_lang, ~ language, var = "vocab_size_log_c"), "eff")        # vocab x language, all 10
# 

m_no_lang <- lmer(
  z ~ tokenization * language +
    vocab_size_log * language +
    (tok_s1 + tok_s2 + vocab_size_log || EvalMetric),
  data = model_data3,
  control = lmerControl(optimizer = "bobyqa",optCtrl = list(maxfun = 200000))
)

summary(m_with_lang)

coef(summary(m_with_lang))

m1_ml <- update(m_with_lang, REML = FALSE)

library(emmeans); library(ggplot2); library(patchwork); library(dplyr)
emm_options(lmer.df = "satterthwaite")
m <- m_with_lang
VAR <- "vocab_size_log_c"

LANG_NAME <- c(EN = "English", FR = "French", DE = "German", RU = "Russian", FI = "Finnish",
               PL = "Polish", ZH = "Chinese", AR = "Arabic", TR = "Turkish", KO = "Korean")
LANG_COL  <- setNames(RColorBrewer::brewer.pal(10, "Paired"),
                      c("FR", "EN", "DE", "RU", "FI", "PL", "ZH", "AR", "TR", "KO"))
TOK_COLOR <- c(bpe = "#F5B731", unigram = "#5B6FD6", superbpe = "#7F7F7F")
TOK_NAME  <- c(bpe = "BPE", unigram = "Unigram", superbpe = "SuperBPE")
th <- theme_bw(base_size = 12) +
  theme(strip.background = element_rect(fill = "grey92", colour = NA),
        panel.grid.minor = element_blank(), plot.title = element_text(face = "bold"))
stars <- function(p) case_when(p < .001 ~ "***", p < .01 ~ "**", p < .05 ~ "*", TRUE ~ "")

# omnibus F tests for the panel titles
av <- anova(m); print(av)
term_of <- function(pattern) grep(pattern, rownames(av), value = TRUE)[1]
ttl <- function(txt, pattern) {
  p <- av[term_of(pattern), "Pr(>F)"]
  sprintf("%s  (F test: %s)", txt, ifelse(p < .001, "p < .001", sprintf("p = %.3f", p)))
}

# ================================================================ Figure 1: main effects
lang <- as.data.frame(contrast(emmeans(m, ~ language), "eff", adjust = "none"))
lang <- lang %>% mutate(language = sub(" effect", "", contrast)) %>%
  left_join(as.data.frame(confint(contrast(emmeans(m, ~ language), "eff", adjust = "none"))) %>%
              transmute(language = sub(" effect", "", contrast), lo = lower.CL, hi = upper.CL), by = "language") %>%
  mutate(lab = paste0(LANG_NAME[language], " ", stars(p.value)),
         language = factor(language, levels = language[order(estimate)]))

tok <- contrast(emmeans(m, ~ tokenization), "eff", adjust = "none")
tok <- as.data.frame(tok) %>% bind_cols(as.data.frame(confint(tok))[, c("lower.CL", "upper.CL")]) %>%
  mutate(tokenization = sub(" effect", "", contrast),
         lab = paste0(TOK_NAME[tokenization], " ", stars(p.value)),
         tokenization = factor(tokenization, levels = rev(c("bpe", "unigram", "superbpe"))))

voc <- emtrends(m, ~ 1, var = VAR)
voc <- as.data.frame(test(voc)) %>% bind_cols(as.data.frame(confint(voc))[, c("lower.CL", "upper.CL")]) %>%
  mutate(term = paste("Vocab\nsize", stars(p.value)))

XL <- range(c(lang$lo, lang$hi, tok$lower.CL, tok$upper.CL))
pA <- ggplot(lang, aes(estimate, language, colour = language)) +
  geom_vline(xintercept = 0, colour = "grey60", linetype = "dashed") +
  geom_errorbarh(aes(xmin = lo, xmax = hi), height = 0, linewidth = 0.8) + geom_point(size = 3) +
  scale_y_discrete(labels = setNames(lang$lab, lang$language)) +
  scale_colour_manual(values = LANG_COL, guide = "none") + coord_cartesian(xlim = XL) +
  labs(x = "Deviation from grand mean (95% CI)", y = NULL, title = ttl("A. Language", "^language$")) + th
pB <- ggplot(tok, aes(estimate, tokenization, colour = tokenization)) +
  geom_vline(xintercept = 0, colour = "grey60", linetype = "dashed") +
  geom_errorbarh(aes(xmin = lower.CL, xmax = upper.CL), height = 0, linewidth = 0.8) + geom_point(size = 3) +
  scale_y_discrete(labels = setNames(tok$lab, tok$tokenization)) +
  scale_colour_manual(values = TOK_COLOR, guide = "none") + coord_cartesian(xlim = XL) +
  labs(x = "Deviation from grand mean (95% CI)", y = NULL, title = ttl("B. Tokenizer", "^tokenization$")) + th
pC <- ggplot(voc, aes(.data[[paste0(VAR, ".trend")]], term)) +
  geom_vline(xintercept = 0, colour = "grey60", linetype = "dashed") +
  geom_errorbarh(aes(xmin = lower.CL, xmax = upper.CL), height = 0, linewidth = 0.8) + geom_point(size = 3) +
  labs(x = "Slope (95% CI)", y = NULL, title = ttl("C. Vocab size", paste0("^", VAR, "$"))) + th
g1 <- pA | (pB / pC + plot_layout(heights = c(3, 1)))
ggsave("mixed_main_effects.pdf", g1 + plot_layout(widths = c(1.1, 1)), width =5.29, height = 6.14)

# ================================================================ Figure 2: tokenizer x language
# within each language: each tokenizer's deviation from that language's mean (language main effect removed)
lang_levels <- levels(lang$language)
tl <- contrast(emmeans(m, ~ tokenization | language), "eff", adjust = "none")
tl <- as.data.frame(tl) %>% bind_cols(as.data.frame(confint(tl))[, c("lower.CL", "upper.CL")]) %>%
  mutate(tokenization = factor(sub(" effect", "", contrast), levels = c("superbpe", "unigram", "bpe")),
         language = factor(language, levels = lang_levels))
g2 <- ggplot(tl, aes(estimate, language, colour = tokenization)) +
  geom_vline(xintercept = 0, colour = "grey60", linetype = "dashed") +
  geom_errorbarh(aes(xmin = lower.CL, xmax = upper.CL), height = 0, linewidth = 0.7,
                 position = position_dodge(width = 0.6)) +
  geom_point(size = 2.4, position = position_dodge(width = 0.6)) +
  scale_y_discrete(labels = LANG_NAME) +
  scale_colour_manual(values = TOK_COLOR, labels = TOK_NAME, breaks = c("bpe", "unigram", "superbpe"), name = NULL) +
  labs(x = "Tokenizer effect within language (95% CI)", y = NULL,
       title = ttl("Tokenizer \u00d7 language", "tokenization:language")) +
  th + theme(legend.position = "bottom")
ggsave("mixed_tokenizer_x_language.pdf", g2, width = 5.29, height = 6.14)

# ================================================================ Figure 3: vocabulary size x language
vt <- emtrends(m, ~ language, var = VAR)
vt <- as.data.frame(test(vt)) %>% bind_cols(as.data.frame(confint(vt))[, c("lower.CL", "upper.CL")]) %>%
  rename(slope = !!paste0(VAR, ".trend")) %>%
  mutate(lab = paste0(LANG_NAME[as.character(language)], " ", stars(p.value)),
         language = factor(language, levels = language[order(slope)]))
g3 <- ggplot(vt, aes(slope, language, colour = language)) +
  geom_vline(xintercept = 0, colour = "grey60", linetype = "dashed") +
  geom_vline(xintercept = voc[[paste0(VAR, ".trend")]], colour = "black", linetype = "dotted") +
  geom_errorbarh(aes(xmin = lower.CL, xmax = upper.CL), height = 0, linewidth = 0.8) + geom_point(size = 3) +
  scale_y_discrete(labels = setNames(vt$lab, vt$language)) +
  scale_colour_manual(values = LANG_COL, guide = "none") +
  labs(x = "Slope of vocabulary size (95% CI); dotted = average slope", y = NULL,
       title = ttl("Vocabulary size \u00d7 language", paste0("language:", VAR, "|", VAR, ":language"))) + th
ggsave("mixed_vocab_x_language.pdf", g3, width = 5.29, height = 6.14)

library(patchwork)

lang_levels <- levels(lang$language)         
no_y <- theme(axis.text.y = element_blank(), axis.ticks.y = element_blank())

FIG_W <- 6.0   
BASE  <- 15
th_paper <- theme(text = element_text(size = BASE),
                  plot.title = element_text(size = BASE, face = "bold"),
                  axis.text = element_text(size = BASE - 1),
                  axis.title.x = element_text(size = BASE - 1),
                  legend.text = element_text(size = BASE - 1),
                  plot.margin = margin(2, 3, 2, 3))

# A: language main effect (language names + stars on the y axis)
pA2 <- pA + labs(title = "Language", x = "Deviation (z)")

# B: tokenizer x language, same language order, no y labels
pB2 <- g2 + aes(y = factor(language, levels = lang_levels)) + no_y +
  labs(title = "Tokenizer \u00d7 language", x = "Deviation within language (z)") +
  theme(legend.position = "none", legend.margin = margin(0, 0, 0, 0),
        legend.key.size = grid::unit(0.3, "cm"))

# C: vocab x language, same language order; stars as text next to the points
vt2 <- vt %>% mutate(language = factor(as.character(language), levels = lang_levels),
                     star = stars(p.value))
pC2 <- ggplot(vt2, aes(slope, language, colour = language)) +
  geom_vline(xintercept = 0, colour = "grey60", linetype = "dashed") +
  geom_vline(xintercept = voc[[paste0(VAR, ".trend")]], colour = "black", linetype = "dotted") +
  geom_errorbarh(aes(xmin = lower.CL, xmax = upper.CL), height = 0, linewidth = 0.7) +
  geom_point(size = 2) +
  geom_text(aes(x = upper.CL, label = star), hjust = -0.2, size = BASE / 3, colour = "black") +
  scale_colour_manual(values = LANG_COL, guide = "none") +
  scale_x_continuous(expand = expansion(mult = c(0.05, 0.15))) +
  labs(title = "Vocabulary \u00d7 language", x = "Slope per doubling (z)", y = NULL) + th + no_y

# D, E: tokenizer and vocab main effects, stacked
pD2 <- pB + labs(title = "Tokenizer", x = "Deviation (z)")
pE2 <- pC + labs(title = "Vocabulary size", x = "Slope per doubling (z)")
  # theme(axis.text.y = element_blank(), axis.ticks.y = element_blank())

fig <- (pA2 | pB2 | pC2 | (pD2 / pE2 + plot_layout(heights = c(3, 1)))) +
  plot_layout(widths = c(1.15, 1, 0.9, 0.9)) +
  plot_annotation(tag_levels = "A") & th_paper &
  theme(plot.tag = element_text(size = BASE + 2, face = "bold"))

ggsave("mixed_effects.pdf", fig, width = 12.8, height = 3.84)

fig

library(emmeans)

emm_options(lmer.df = "satterthwaite")

m <- m_with_lang

# Intercept
summary(m)$coefficients["(Intercept)", ]

# Language main effects
lang <- contrast(
  emmeans(m, ~ language),
  "eff",
  adjust = "none"
)

# Tokenization main effects
tok <- contrast(
  emmeans(m, ~ tokenization),
  "eff",
  adjust = "none"
)

# Vocabulary size main effect
voc <- emtrends(
  m, ~ 1,
  var = "vocab_size_log_c"
)

# Tokenization × Language
tok_lang <- contrast(
  emmeans(m, ~ tokenization * language),
  interaction = c("eff", "eff"),
  adjust = "none"
)

# Vocabulary size × Language
voc_lang <- contrast(
  emtrends(m, ~ language, var = "vocab_size_log_c"),
  "eff",
  adjust = "none"
)

print(as.data.frame(test(tok)))
print(as.data.frame(test(lang)))
print(as.data.frame(test(voc)))
print(as.data.frame(test(tok_lang)))
print(as.data.frame(test(voc_lang)))
# ggsave("mixed_effects_all.pdf", fig, width = FIG_W, height = 8.5)