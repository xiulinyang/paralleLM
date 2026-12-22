
suppressPackageStartupMessages({
  library(dplyr); library(tidyr); library(readr); library(ggplot2); library(ggrepel)
  library(lme4); library(lmerTest)
})

# ---------------------------------------------------------------- config
root <- file.path(Sys.getenv("PARALLELM_ROOT", "/Users/xiulinyang/parallel-finetune"), "")
tsv    <- paste0(root, "composite_rank_withud.tsv")              # z_* columns per LM
gb_dir <- paste0(root, "grambank")                               # verified feature matrix
out    <- "typology"
N_PERM <- 10000L
CTRL   <- lmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))
set.seed(1)

DOMAIN_COL <- c(word_order = "Word_Order", locus_of_marking = "Locus_of_Marking",
                fusion = "Boundness", flexivity = "Flexivity")
LABEL <- c(word_order = "Word order", locus_of_marking = "Locus of marking", fusion = "Fusion",
           flexivity = "Flexivity", all = "All features")
LANG_NAME <- c(EN = "English", FR = "French", DE = "German", RU = "Russian", FI = "Finnish",
               PL = "Polish", ZH = "Chinese", AR = "Arabic", TR = "Turkish", KO = "Korean")
LANG_COL  <- setNames(RColorBrewer::brewer.pal(10, "Paired"),
                      c("FR", "EN", "DE", "RU", "FI", "PL", "ZH", "AR", "TR", "KO"))
th <- theme_bw(base_size = 17) +
  theme(strip.background = element_rect(fill = "grey92", colour = NA), panel.grid.minor = element_blank())

# ---------------------------------------------------------------- predictors
# Use the verified German column in the complete 10-language matrix.
gb_path <- file.path(gb_dir,"grambank_with_german_updated.tsv")
if (!file.exists(gb_path)) gb_path <- basename(gb_path)
gb <- read_tsv(gb_path,
               col_types=cols(.default="c"))
W <- gb %>% transmute(ID=Parameter_ID, EN, FR, RU, PL, FI, ZH, AR, TR, KO,
                      DE=DE_verified) %>% tibble::column_to_rownames("ID") %>%
  as.matrix() %>% t()
stopifnot(ncol(W)==161, all(W %in% as.character(0:3)))
# Frozen coding metadata for the 161 shared features, NOT language scores.
# https://github.com/grambank/grambank/wiki/Aggregate-metrics-derived-from-Grambank-data
# Tables 1-4 and 6. Original multi-state codes are handled separately below.
meta <- "ID	Word_Order	Locus_of_Marking	Boundness	Flexivity	Informativity
GB020					definitearticles
GB021					indef
GB022	0
GB023	1
GB024
GB025
GB027					comitative
GB028					clusivity
GB030				1	pronoungender3
GB031					pronoundualaug
GB035					demonstartivedistance
GB036					demonstrativeelevation
GB037					demonstrativevisibility
GB038				1	demonstrative classifiers
GB041				1
GB042		1	1		singular
GB043		1	1		dual
GB044		1	1		plural
GB046					assocplural
GB047			0.5
GB048			0.5
GB049			0.5
GB051				1	gendersex
GB052				1	gendershape
GB053				1	genderanimacy
GB054				1	genderplant
GB057				1	numera classifers
GB058				1	possessive classifiers
GB059					alienability
GB065
GB069
GB070		0	1
GB071		0	0.5
GB072		0	1
GB074	1		0
GB075	0		0
GB079			1
GB080			1
GB081			1
GB082			1		tense
GB083			1		tense
GB084			1		tense
GB089		1	1
GB090		1	1
GB091		1	1
GB092		1	1
GB093		1	1
GB094		1	1
GB095				1
GB096				1
GB098				1
GB099		1		1
GB103			1		benefactive
GB104			1		instrumental
GB107			1
GB108			1		directional
GB111				1
GB113			1
GB114		1	1		reflexivity
GB115		1	1		reciprocity
GB116				1	verbclassify
GB118
GB122
GB123
GB124
GB126					existentialverb
GB129
GB130
GB131	1
GB132
GB133	0
GB134
GB135
GB136
GB137
GB138
GB139					prohibitive
GB140					differentneg
GB146			0.5		control
GB147			1		passive
GB148			1		antipassive
GB149			1		inverse
GB150
GB151			1		switch reference
GB152			1		simultanseq
GB155			1
GB156
GB158
GB159
GB160
GB165		1	1		trial
GB166		1	1		paucal
GB167					pronounlog
GB170		0	1	1
GB171		0	1	1
GB172		0	1	1
GB177		1	1	1	verb_animacy
GB184		0	1
GB185		0	1
GB186		0	1
GB187			1	1	diminutive
GB188			1	1	augmentative
GB192				1
GB193
GB196					pronoungender2
GB197					pronoungender1
GB198		0	1	1
GB203
GB204
GB250
GB252
GB253
GB254
GB256
GB257
GB260
GB262	1		0
GB263			0
GB264			0
GB265
GB266
GB270
GB273
GB275			1
GB276
GB285			1
GB286			1
GB291
GB297
GB298			1
GB299			0
GB302			0		passive
GB303			0		antipassive
GB304
GB305					reflexivity
GB306					reciprocity
GB309					multipletense
GB312			1		mood
GB313
GB314					augmentative
GB315					diminutive
GB316			0		singular
GB317			0		dual
GB318			0		plural
GB319			0		trial
GB320			0		paucal
GB321				1
GB322					evidentiality_direct
GB323					evidentiality_indirect
GB324
GB325					count_mass
GB326
GB327	1
GB328	0
GB329
GB330
GB331
GB333
GB334
GB335
GB336					"
params <- read_tsv(I(meta), col_types=cols(.default="c"), show_col_types=FALSE)
stopifnot(setequal(params$ID,colnames(W)))
params$Name <- gb$Name[match(params$ID,gb$Parameter_ID)]
members <- lapply(DOMAIN_COL, function(col) {
  v <- params[[col]]; intersect(params$ID[!is.na(v) & v != ""], colnames(W))
})
members$all <- colnames(W)
# Include the original multistate word-order features
members$word_order <- union(
  members$word_order,
  c("GB024", "GB025", "GB065", "GB193", "GB203")
)


# Include all non-empty Boundness annotations, including zero.
stopifnot(!anyDuplicated(params$ID), all(unlist(members) %in% colnames(W)),
          all(lengths(members)==c(14,25,65,24,161)))
info_map <- params %>% mutate(Informativity=trimws(Informativity)) %>%
  filter(ID %in% colnames(W), !is.na(Informativity), Informativity!="") %>%
  select(ID,Name,Informativity)
info_groups <- split(info_map$ID,info_map$Informativity)
W_info <- W[, info_map$ID, drop=FALSE]
stopifnot(length(info_groups)>1,all(W_info %in% c("0","1")))
storage.mode(W_info) <- "numeric"
if ("GB140" %in% colnames(W_info)) W_info[,"GB140"] <- 1-W_info[,"GB140"]
W_info_grouped <- vapply(info_groups,function(f)
  as.integer(rowSums(W_info[,f,drop=FALSE])>0),integer(nrow(W)))
rownames(W_info_grouped) <- rownames(W)
print(lengths(members))
message(nrow(info_map)," Informativity features in ",length(info_groups)," functions")
write_tsv(info_map,"informativity_features.tsv")
write_tsv(tibble::as_tibble(W_info_grouped,rownames="language"),"informativity_functions.tsv")

# Recompute every raw score from W. Do not change W for Hamming distances.
binary <- function(ids) {
  X <- W[,ids,drop=FALSE]
  stopifnot(all(X %in% c("0","1")))
  storage.mode(X) <- "numeric"
  X
}
weights_for <- function(ids,col) as.numeric(params[[col]][match(ids,params$ID)])
oriented <- function(ids,col) {
  X <- binary(ids)
  key <- weights_for(ids,col)
  stopifnot(all(key %in% 0:1))
  X[,key==0] <- 1-X[,key==0,drop=FALSE]
  X
}
multi <- c("GB024","GB025","GB065","GB193","GB203")
wo <- oriented(setdiff(members$word_order,multi),"Word_Order")
# Wiki v1 rule: 1 -> 0, 2 or 3 -> 1. No absent construction in this dataset.
M <- W[,multi,drop=FALSE]
stopifnot(all(M %in% c("1","2","3")))
wo <- cbind(wo,1L*(M=="2" | M=="3"))
lm <- oriented(members$locus_of_marking,"Locus_of_Marking")
fl <- binary(members$flexivity)
fu <- binary(members$fusion)
b <- weights_for(colnames(fu),"Boundness")
stopifnot(all(b %in% c(0,0.5,1)),sum(b>0)==52)
# Explicit weighted means on a 0-1 scale. The 65-item alternative
# gives reverse-coded free markers weight 1. All distance weights stay equal.
fusion52 <- drop(fu %*% b)/sum(b)
fu65 <- fu
fu65[,b==0] <- 1-fu[,b==0,drop=FALSE]
w65 <- ifelse(b==0,1,b)
fusion65 <- drop(fu65 %*% w65)/sum(w65)
write_tsv(tibble(language=rownames(W),weighted52=fusion52,weighted65=fusion65,
                 bound_only47=rowMeans(fu[,b==1,drop=FALSE])),
          "fusion_sensitivity.tsv")
raw_pred <- tibble(language=rownames(W),word_order=rowMeans(wo),
                   locus_of_marking=rowMeans(lm),fusion=fusion52,
                   flexivity=rowMeans(fl),informativity=rowMeans(W_info_grouped))
stopifnot(all(as.matrix(raw_pred[,-1])>=0), all(as.matrix(raw_pred[,-1])<=1))
print(raw_pred)
# Each original feature counts once overall. Each function counts once for IN.
distance_en <- function(M) rowMeans(sweep(M,2,M["EN",],FUN="!="))
dist_pred <- as_tibble(sapply(members,function(f) distance_en(W[,f,drop=FALSE])),
                       rownames="language") %>%
  left_join(tibble(language=rownames(W),informativity=distance_en(W_info_grouped)),
            by="language")
PREDICTORS <- c(names(DOMAIN_COL),"informativity")
LABEL <- c(LABEL,informativity="Informativity")
stopifnot(nrow(raw_pred)==10,setequal(raw_pred$language,rownames(W)),
          !anyNA(raw_pred),!anyNA(dist_pred),
          all(unlist(dist_pred[dist_pred$language=="EN",-1])==0))
write_tsv(raw_pred,"raw_predictors.tsv")
write_tsv(dist_pred,"distance_predictors.tsv")
SETS <- list(
  raw=list(pred=raw_pred,preds=PREDICTORS,langs=raw_pred$language,xlab="Grambank score"),
  dist=list(pred=dist_pred,preds=c(PREDICTORS,"all"),langs=setdiff(dist_pred$language,"EN"),xlab="Normalized Hamming distance to English")
)

# ---------------------------------------------------------------- performance
if (file.exists(tsv)) {
  raw <- read_tsv(tsv, show_col_types = FALSE) %>% mutate(language = toupper(language))
  zcols <- grep("^z_", names(raw), value = TRUE)
  zcols <- zcols[!grepl("^z_(nll|ks)_", zcols)]                     # z_nll / z_ks already averaged
  md <- raw %>% select(language, tokenization, vocab_size, all_of(zcols)) %>%
    pivot_longer(all_of(zcols), names_to = "EvalMetric", values_to = "z", names_prefix = "z_") %>%
    filter(!is.na(z)) %>%
    mutate(vocab_size_log = log2(vocab_size),
           tokenization = factor(tokenization, levels = c("bpe", "unigram", "superbpe")),
           tok_unigram = as.numeric(tokenization == "unigram"),
           tok_superbpe = as.numeric(tokenization == "superbpe"))
  # language score = mean over metrics of the language mean (each metric counts once); rank 1 = best
  perf <- md %>% group_by(language, EvalMetric) %>% summarise(z = mean(z), .groups = "drop") %>%
    group_by(language) %>% summarise(score = mean(z), .groups = "drop") %>%
    mutate(rank = rank(-score, ties.method = "min"))
  cat("metrics:", paste(sub("^z_", "", zcols), collapse = ", "), "\n")

  # ================================================================ 1. ranking correlation
  perm_p <- function(x, y) {
    obs <- cor(x, y, method = "spearman")
    null <- replicate(N_PERM, cor(sample(x), y, method = "spearman"))
    (sum(abs(null) >= abs(obs) - 1e-12) + 1) / (N_PERM + 1)
  }
  rank_cor <- function(s) {
    dat <- s$pred %>% filter(language %in% s$langs) %>% inner_join(perf, by = "language")
    # rho with the score: > 0 = higher predictor value -> better performance
    st <- tibble(predictor = s$preds) %>% rowwise() %>%
      mutate(rho = cor(dat[[predictor]], dat$score, method = "spearman"),
             p = perm_p(dat[[predictor]], dat$score)) %>% ungroup() %>%
      mutate(n = nrow(dat),
             p_adj = p.adjust(p, "BH"),
             stars = ifelse(p_adj < .001, "***", ifelse(p_adj < .01, "**",
                                                        ifelse(p_adj < .05, "*", ifelse(p_adj < .10, "\u2020", "")))),
             panel = factor(LABEL[predictor], levels = LABEL[s$preds]),
             lab = sprintf(
               "atop(rho == '%.2f%s', italic(p)[adj] == '%.3f')",
               rho, stars, p_adj
             ),
             # label in the corner the points leave empty: top-left if rho > 0, top-right if rho < 0
             hx = ifelse(rho >= 0, -Inf, Inf), hj = ifelse(rho >= 0, -0.08, 1.08))
    pd <- dat %>% pivot_longer(all_of(s$preds), names_to = "predictor", values_to = "x") %>%
      mutate(panel = factor(LABEL[predictor], levels = LABEL[s$preds]))
    panel_labels <- setNames(
      sprintf(
        "%s<br><span style='font-size:11pt'>ρ = %.2f | <i>p</i><sub>adj</sub> = %.3f</span>",
        st$panel, st$rho, st$p_adj
      ),
      st$panel
    )
    g <- ggplot(pd, aes(x, score)) +
      geom_smooth(method = "lm", formula = y ~ x, colour = "grey30", fill = "grey80", alpha = 0.35, linewidth = 0.6) +
      geom_point(aes(colour = language), size = 3.2) +
      geom_text_repel(aes(label = language, colour = language), size = 4, seed = 1,
                      min.segment.length = 0, segment.colour = "grey70", show.legend = FALSE) +
      facet_wrap(
        ~ panel, nrow = 1, scales = "free_x",
        labeller = as_labeller(panel_labels)
      ) +

      scale_y_continuous(expand = expansion(mult = c(0.05, 0.18))) +   # headroom for the label
      scale_colour_manual(values = LANG_COL, guide = "none") +
      labs(x = s$xlab, y = "Mean Z-score", title = s$title) +
      theme_bw(base_size = 15) +
      theme(
        strip.background = element_rect(fill = "grey92", colour = NA),
        strip.text = ggtext::element_markdown(
          size = 15,
          lineheight = 0.95,
          margin = margin(t = 3, b = 3)
        ),
        panel.grid.minor = element_blank()
      )
    list(stats = st, plot = g)
  }
  stopifnot(all(rownames(W) %in% perf$language), !anyNA(md), all(is.finite(md$vocab_size_log)))
  rc <- lapply(SETS, rank_cor)
  for (n in names(rc)) {
    cat(sprintf("\n== ranking correlation: %s ==\n", SETS[[n]]$title))
    print(rc[[n]]$stats %>% mutate(across(where(is.double), ~ round(.x, 3))))
    write_tsv(rc[[n]]$stats, sprintf("%s_rankcor_%s.tsv", out, n))
  }
  if (interactive()) { print(rc$raw$plot); print(rc$dist$plot) }
  ggsave('raw_correlation.pdf', rc$raw$plot, width=2.4 * length(SETS$raw$preds), height = 3.4,device = cairo_pdf)
  ggsave('dist_correlation.pdf', rc$dist$plot, width=2.4 * length(SETS$dist$preds), height = 3.4,device = cairo_pdf)

  # ================================================================ 2. mixed model + LOO
  # z ~ tokenization + vocab_size_log + X + (1|language) + (tok + vocab + X || EvalMetric), one X at a time.
  # Predictors are z-scored over the languages in each fold. "none" = all languages.
  fit_x <- function(s, p, drop = "none") {
    langs <- setdiff(s$langs, drop)
    pz <- s$pred %>% filter(language %in% langs) %>% transmute(language, x = as.numeric(scale(.data[[p]])))
    d <- md %>% filter(language %in% langs) %>% left_join(pz, by = "language")
    m <- lmer(z ~ tokenization + vocab_size_log + x + (1 | language) +
                (tok_unigram + tok_superbpe + vocab_size_log + x || EvalMetric), data = d, control = CTRL)
    co <- summary(m)$coefficients["x", ]
    tibble(predictor = p, dropped = drop, n_lang = length(langs), est = co[["Estimate"]],
           se = co[["Std. Error"]], df = co[["df"]], p = co[["Pr(>|t|)"]], singular = isSingular(m))
  }
  run_mixed <- function(s) {
    res <- bind_rows(lapply(c("none", s$langs), function(dl) bind_rows(lapply(s$preds, fit_x, s = s, drop = dl)))) %>%
      mutate(lo = est - qt(.975, df) * se, hi = est + qt(.975, df) * se)
    full <- res %>% filter(dropped == "none") %>% mutate(p_fdr = p.adjust(p, "BH"))
    res <- res %>% left_join(full %>% select(predictor, est_all = est, lo_all = lo, hi_all = hi), by = "predictor") %>%
      mutate(in_ci = est >= lo_all & est <= hi_all, same_sign = sign(est) == sign(est_all))
    loo_sum <- res %>% filter(dropped != "none") %>% group_by(predictor) %>%
      summarise(all_same_sign = all(same_sign), n_in_ci = sum(in_ci), n_folds = n(),
                est_mean = mean(est), est_min = min(est), est_max = max(est),
                most_influential = dropped[which.max(abs(est - est_all))], .groups = "drop")
    summ <- full %>% select(predictor, n_lang, est, se, df, p, p_fdr, singular) %>%
      left_join(loo_sum, by = "predictor") %>%
      mutate(predictor = factor(predictor, levels = s$preds)) %>% arrange(predictor)
    list(res = res, summary = summ)
  }
  plot_loo <- function(r, s) {
    lab_drop <- c(none = "None (all)", setNames(paste0("- ", LANG_NAME[s$langs]), s$langs))
    pd <- r$res %>%
      mutate(row = factor(lab_drop[dropped], levels = rev(lab_drop[c("none", s$langs)])),
             panel = factor(LABEL[predictor], levels = LABEL[s$preds]),
             direction = factor(ifelse(est > 0, "Positive", "Negative"), levels = c("Positive", "Negative")),
             kind = case_when(dropped == "none" ~ "All languages", in_ci ~ "Within full-data CI",
                              TRUE ~ "Outside full-data CI"))
    fd <- pd %>% filter(dropped == "none")
    ggplot(pd, aes(est, row)) +
      geom_rect(data = fd, aes(xmin = lo_all, xmax = hi_all, ymin = -Inf, ymax = Inf),
                inherit.aes = FALSE, fill = "grey90") +
      geom_vline(xintercept = 0, colour = "grey30", linewidth = 0.4) +
      geom_vline(data = fd, aes(xintercept = est_all), colour = "grey45", linetype = "dashed", linewidth = 0.4) +
      geom_errorbar(aes(xmin = lo, xmax = hi, colour = direction), orientation = "y", width = 0, linewidth = 0.5) +
      geom_point(aes(colour = direction, shape = kind), size = 2.3, fill = "white", stroke = 0.9) +
      facet_wrap(~ panel, nrow = 1) +

      scale_colour_manual(values = c(Positive = "#5D8CA8", Negative = "#D5695D"), name = "Direction", drop = FALSE) +
      scale_shape_manual(values = c("All languages" = 18, "Within full-data CI" = 16, "Outside full-data CI" = 21),
                         name = NULL, drop = FALSE) +
      labs(x = "Estimate (per SD of predictor) with 95% CI; > 0 = higher value, better performance",
           y = "Language left out", title = s$title) +
      th + theme(legend.position = "bottom")
  }
  mx <- lapply(SETS, run_mixed)
  for (n in names(mx)) {
    write_tsv(mx[[n]]$summary, paste0(n,"_mixed.tsv"))
    write_tsv(mx[[n]]$res, paste0(n,"_loo.tsv"))
    cat(sprintf("\n== mixed model + LOO: %s ==\n", SETS[[n]]$title))
    print(mx[[n]]$summary %>% mutate(across(where(is.double), ~ round(.x, 3))), width = Inf)
  }


  ggsave("raw_loo.pdf", plot_loo(mx$raw, SETS$raw), width = 2.3 * length(SETS$raw$preds), height = 4.3)
  ggsave("dist_loo.pdf", plot_loo(mx$dist, SETS$dist), width = 2.3 * length(SETS$dist$preds), height = 4.3)

  if (interactive()) { print(plot_loo(mx$raw,SETS$raw)); print(plot_loo(mx$dist,SETS$dist)) }

} else message("Scores saved. Performance analysis skipped: missing ",tsv)




