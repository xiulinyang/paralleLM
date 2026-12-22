suppressPackageStartupMessages({
  library(dplyr); library(tidyr); library(readr); library(ggplot2)
  library(lme4); library(lmerTest)
})

# ---------------------------------------------------------------- config
args <- commandArgs(trailingOnly = TRUE)
ROOT <- "paralleLM"
GF_DIR     <- file.path(ROOT, "nll/nll_goldfish_all")
GB_DIR     <- file.path(ROOT, "grambank/")
GLOTTO_CSV <- file.path(ROOT, "grambank/languages.csv")
DE_TSV     <- file.path(ROOT, "grambank/grambank_with_german_updated.tsv")
NGRAM_TSV  <- file.path(ROOT, "flores_perplexities.tsv")
WIKI_TSV   <- file.path(ROOT, "grambank/wiki_sizes.tsv")
ISO_WIKI   <- file.path(ROOT, "grambank/iso_wiki.tsv")
OUT <- "goldfish"
TIERS      <- c("5mb", "10mb", "100mb", "1000mb")
TIER_LAB   <- c("5mb" = "5MB", "10mb" = "10MB", "100mb" = "100MB", "1000mb" = "1GB")
CTRL <- lmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))

DROP_ISO    <- c("epo")                  # constructed language: no family, no Grambank entry
DROP_MODELS <- c("zho_hant", "knc_arab") # second script of a language already in (zho_hans, knc_latn)
ISO_FIX     <- c(zho = "mand1415", bos = "sout1528", hrv = "sout1528", srp = "sout1528")
# Match ParalleLM: GB130 contributes only to all-feature distance.
MULTI  <- c("GB024", "GB025", "GB065", "GB193", "GB203")
DOMAIN_COL  <- c(word_order = "Word_Order", locus_of_marking = "Locus_of_Marking",
                 fusion = "Boundness", flexivity = "Flexivity")
DOM <- c(names(DOMAIN_COL),"informativity")
DOM_LAB  <- c(word_order = "Word order", locus_of_marking = "Locus of\n marking", fusion = "Fusion", flexivity = "Flexivity", informativity="Informativity")
TERMS <- tibble(term  = c(paste0(DOM, "_raw"), DOM, "w", "b"),
                type  = c(rep("Raw value", 5), rep("Distance to English", 5), rep("Covariate", 2)),
                label = c(DOM_LAB, DOM_LAB, "Resource level\n(Wiki active users)", "Data-test mismatch\n(bigram PPL)"))

# ---------------------------------------------------------------- Goldfish results
res <- bind_rows(lapply(TIERS, function(t) {
  f <- file.path(GF_DIR, sprintf("results_flores_plus_goldfish_%s.csv", t))
  if (!file.exists(f)) { message("missing: ", f); return(NULL) }
  read_csv(f, show_col_types = FALSE) %>% mutate(tier = t)
})) %>%
  mutate(lang = sub("_[0-9]+mb$", "", model_name), iso = sub("_.*", "", lang),
         script = sub("^[a-z]+_", "", lang)) %>%
  filter(!iso %in% DROP_ISO, !lang %in% DROP_MODELS)

gl <- read_csv(GLOTTO_CSV, col_types = cols(.default = "c")) %>%
  filter(!is.na(ISO639P3code), ISO639P3code != "") %>%
  distinct(ISO639P3code, .keep_all = TRUE) %>%
  select(iso = ISO639P3code, glottocode = ID)

res <- res %>% left_join(gl, by = "iso") %>%
  mutate(glottocode = ifelse(iso %in% names(ISO_FIX), ISO_FIX[iso], glottocode),
         glottocode = ifelse(iso == "deu", "stan1295", glottocode))

# ---------------------------------------------------------------- Grambank: distances + raw scores
params  <- read_csv(file.path(GB_DIR, "parameters.csv"), show_col_types = FALSE, col_types = cols(.default = "c"))
glotto  <- read_csv(GLOTTO_CSV, col_types = cols(.default = "c"))
gb_lang <- glotto %>%
  left_join(glotto %>% select(Family_ID = ID, family = Name), by = "Family_ID") %>%
  select(glottocode = ID, family, macroarea = Macroarea)
vals <- read_csv(file.path(GB_DIR, "values.csv"), show_col_types = FALSE, col_types = cols(.default = "c")) %>%
  filter(Language_ID %in% c(res$glottocode, "stan1293")) %>% select(Language_ID, Parameter_ID, Value)
de <- read_tsv(DE_TSV, col_types=cols(.default="c"),show_col_types=FALSE) %>%
  transmute(Language_ID="stan1295", Parameter_ID, Value=trimws(DE_verified))
stopifnot(nrow(de)==161, !anyDuplicated(de$Parameter_ID),all(de$Value %in% as.character(0:3)),
          all(de$Parameter_ID %in% params$ID))
vals <- bind_rows(filter(vals,Language_ID!="stan1295"),de)
if (!"stan1295" %in% gb_lang$glottocode)
  gb_lang <- bind_rows(gb_lang, tibble(glottocode = "stan1295", family = "Indo-European", macroarea = "Eurasia"))
gb_lang <- gb_lang %>% distinct(glottocode, .keep_all = TRUE)
W <- vals %>% mutate(Value = na_if(Value, "?")) %>%
  pivot_wider(names_from = Parameter_ID, values_from = Value) %>%
  tibble::column_to_rownames("Language_ID") %>% as.matrix()
stopifnot(sum(!is.na(W["stan1295",]))==161,all(MULTI %in% colnames(W)),
          !anyDuplicated(params$ID))
members <- lapply(DOMAIN_COL, function(col) {
  v <- params[[col]]; intersect(params$ID[!is.na(v) & v != ""], colnames(W))
})
members$word_order <- union(members$word_order,MULTI)
members$all <- colnames(W)
ids <- function(k) members[[k]]
X <- matrix(as.numeric(W),nrow(W),dimnames=dimnames(W))
stopifnot(identical(is.na(X),is.na(W)))
avg <- function(x) {z <- rowMeans(x,na.rm=TRUE); z[is.nan(z)] <- NA_real_; z}
key <- function(k) as.numeric(params[[DOMAIN_COL[k]]][match(ids(k),params$ID)])
raw_m <- lapply(names(DOMAIN_COL), function(k){
  x <- X[,ids(k),drop=FALSE]
  w <- key(k)
  multi <- colnames(x) %in% MULTI
  stopifnot(all(na.omit(as.vector(x[,!multi,drop=FALSE])) %in% 0:1))
  if(k=="word_order"){
    v <- x[,multi,drop=FALSE]
    stopifnot(all(na.omit(as.vector(v)) %in% 0:3))
    v[!is.na(v) & v==0] <- NA
    x[,multi] <- 1*(v>=2)
  }
  if(k %in% c("word_order","locus_of_marking")){
    stopifnot(all(w[!multi] %in% 0:1))
    rev <- !multi & w==0
    x[,rev] <- 1-x[,rev,drop=FALSE]
  }
  if(k=="fusion") {
    stopifnot(all(w %in% c(0,.5,1)))
    x <- x[,w>0,drop=FALSE]
  }
  x
})
names(raw_m) <- names(DOMAIN_COL)
# Group observed markers by function. All missing stays unknown.
im <- params %>% mutate(fn=trimws(Informativity)) %>% filter(ID %in% colnames(X), !is.na(fn),fn!="")
groups <- split(im$ID,im$fn)
I0 <- X[,im$ID,drop=FALSE]
stopifnot(all(na.omit(as.vector(I0)) %in% 0:1))
I0[,"GB140"] <- 1-I0[,"GB140"]
func <- function(x) sapply(groups,function(f){
  a <- x[,f,drop=FALSE]
  ifelse(rowSums(!is.na(a))==0,NA_real_,1*(rowSums(a,na.rm=TRUE)>0))
})
raw_m$informativity <- func(I0)
raw <- as_tibble(sapply(raw_m,avg),rownames="glottocode")
b <- key("fusion"); b <- b[b>0]
fu <- raw_m$fusion
den <- drop((!is.na(fu)) %*% b)
raw$fusion <- rowSums(sweep(fu,2,b,"*"),na.rm=TRUE)/ifelse(den>0,den,NA)
raw <- rename_with(raw,~paste0(.x,"_raw"),-glottocode)
# Pairwise Hamming on original codes. Use the same observed markers on both sides for each function.
diff_m <- lapply(members,function(f) sweep(W[,f,drop=FALSE],2,W["stan1293",f],"!="))
en <- I0[rep("stan1293",nrow(I0)),,drop=FALSE]
rownames(en) <- rownames(I0)
miss <- is.na(en)|is.na(I0)
en[miss] <- I0[miss] <- NA
diff_m$informativity <- func(I0)!=func(en)
dist <- as_tibble(sapply(diff_m,avg),rownames="glottocode")
audit <- function(m,kind) bind_rows(lapply(names(m),function(k){
  x <- m[[k]]
  tibble(glottocode=rownames(x),measure=kind,domain=k,observed=rowSums(!is.na(x)),total=ncol(x))
}))
write_tsv(bind_rows(audit(raw_m,"raw"),audit(diff_m,"distance")),paste0(OUT,"_coverage.tsv"))

# ---------------------------------------------------------------- bigram baseline (one value per language)
ngram <- read_tsv(NGRAM_TSV, show_col_types = FALSE, guess_max = Inf) %>% filter(flores_lang == goldfish_used) %>%
  select(lang = flores_lang, bigram = ngram2)

# ---------------------------------------------------------------- Wikipedia size (resource level)
# languages without a Wikipedia edition get 0 active users (log10(x + 1) = 0)
wiki <- read_tsv(WIKI_TSV, col_types = cols(.default = "c")) %>%
  transmute(wiki, active_users = parse_number(active_users)) %>%
  filter(!is.na(active_users)) %>% distinct(wiki, .keep_all = TRUE)
iso_wiki <- read_tsv(ISO_WIKI, col_types = cols(.default = "c")) %>% select(iso, wiki)

# ---------------------------------------------------------------- analysis table
d_all <- res %>% inner_join(dist, by = "glottocode") %>% inner_join(raw, by = "glottocode") %>%
  left_join(gb_lang, by = "glottocode") %>% left_join(ngram, by = "lang") %>%
  left_join(iso_wiki, by = "iso") %>% left_join(wiki, by = "wiki") %>%
  mutate(family = ifelse(is.na(family), paste0("isolate_", glottocode), family),
         log_active = log10(coalesce(active_users, 0) + 1))
stopifnot(!any(duplicated(d_all[c("tier", "lang")])))   # one row per model
same_langs <- d_all %>% filter(tier == "1000mb") %>% pull(iso)
cat("languages with Grambank data per tier (incl. EN):\n"); print(table(d_all$tier)[TIERS])
cat("not matched to Grambank:", paste(sort(setdiff(unique(res$iso), d_all$iso)), collapse = ", "), "\n")
cat("without bigram baseline:", paste(sort(unique(d_all$iso[is.na(d_all$bigram)])), collapse = ", "), "\n")
cat("without Wikipedia match (set to 0):", paste(sort(unique(d_all$iso[is.na(d_all$active_users)])), collapse = ", "), "\n")
write_tsv(d_all, paste0(OUT, "_data.tsv"))

# ---------------------------------------------------------------- per data size: all 10 predictors + covariates
zs <- function(x) as.numeric(scale(x))
star <- function(p) ifelse(p < .001, "***", ifelse(p < .01, "**", ifelse(p < .05, "*", "")))
PREDS <- c(paste0(DOM, "_raw"), DOM)
d_mod <- d_all %>% filter(iso != "eng", iso %in% same_langs, !is.na(bigram)) %>%
  filter(if_all(all_of(PREDS), ~ !is.na(.x)))
cat("\nlanguages in the models (EN excluded):", n_distinct(d_mod$iso), "\n")

fit_tier <- function(tr) {
  d <- d_mod %>% filter(tier == tr) %>%
    mutate(y = zs(-nll), b = zs(bigram), w = zs(log_active), across(all_of(PREDS), zs))
  f <- paste("y ~", paste(c(PREDS, "w", "b"), collapse = " + "), "+ (1 | family) + (1 | macroarea)")
  m <- withCallingHandlers(suppressMessages(lmer(as.formula(f), data = d, control = CTRL)),
                           warning = function(w) { message("[", tr, "] ", conditionMessage(w)); invokeRestart("muffleWarning") })
  co <- summary(m)$coefficients[-1, , drop = FALSE]
  print(f)
  print(summary(m))
  v <- as.matrix(vcov(m))[-1, -1]; vif <- diag(solve(cov2cor(v)))
  tibble(tier = tr, term = rownames(co), n = nrow(d), est = co[, "Estimate"], se = co[, "Std. Error"],
         df = co[, "df"], p = co[, "Pr(>|t|)"], vif = vif[rownames(co)], singular = isSingular(m))
}
tab <- bind_rows(lapply(TIERS, fit_tier)) %>%
  left_join(TERMS, by = "term") %>%
  group_by(tier, is_gb = type != "Covariate") %>%
  mutate(p_fdr = if (first(is_gb)) p.adjust(p, "BH") else p) %>% ungroup() %>% select(-is_gb) %>%
  mutate(lo = est - qt(.975, df) * se, hi = est + qt(.975, df) * se)
write_tsv(tab, paste0(OUT, "_models.tsv"))

cat("\n== -nll_z ~ 5 raw + 5 distances + Wikipedia + bigram, per data size; est > 0 = better ==\n")
cat("cells: estimate, stars and (q) = BH-FDR over the 10 Grambank terms (covariates: uncorrected p); [VIF]\n")
print(tab %>% mutate(cell = sprintf("%+.2f%s (q=%s) [%.1f]", est, star(p_fdr),
                                    sub("^0", "", formatC(p_fdr, format = "f", digits = 3)), vif),
                     tier = TIER_LAB[tier],
                     type = factor(type, levels = c("Distance to English", "Raw value", "Covariate"))) %>%
        select(type, label, tier, cell) %>% pivot_wider(names_from = tier, values_from = cell) %>%
        arrange(type), n = Inf, width = Inf)
print(tab %>% distinct(tier, n, singular))


# ---------------------------------------------------------------- pooled across data sizes: distance x log10(MB)
# data size = fixed effect (4 levels, the variable of interest); by-language random intercept and slope
# (uncorrelated) since languages repeat across sizes; NLL z-scored within size; covariates also x log10(MB)
dp <- d_all %>% filter(iso != "eng", iso %in% same_langs, !is.na(bigram), !is.na(all), !is.na(word_order)) %>%
  group_by(tier) %>% mutate(y = zs(-nll), b = zs(bigram), w = zs(log_active),
                            x_all = zs(all), x_wo = zs(word_order)) %>% ungroup() %>%
  mutate(log_mb = log10(as.numeric(sub("mb", "", tier))), log_mb = log_mb - mean(unique(log_mb)))
pooled <- list()
for (pr in c("x_all", "x_wo")) {
  f <- paste("y ~", pr, "* log_mb + w * log_mb + b * log_mb + (log_mb || iso) + (1 | family) + (1 | macroarea)")
  m <- withCallingHandlers(suppressMessages(lmer(as.formula(f), data = dp, control = CTRL)),
                           warning = function(w) { message("[pooled ", pr, "] ", conditionMessage(w)); invokeRestart("muffleWarning") })
  co <- summary(m)$coefficients
  pooled[[pr]] <- tibble(distance = ifelse(pr == "x_all", "All features", "Word order"),
                         term = sub("x_all|x_wo", "distance", rownames(co)),
                         est = co[, 1], se = co[, 2], p = co[, 5], singular = isSingular(m))
}
pooled <- bind_rows(pooled)
write_tsv(pooled, paste0(OUT, "_pooled.tsv"))
cat(sprintf("\n== pooled over sizes (%d obs / %d languages): -nll_z ~ (distance + Wikipedia + bigram) x log10(MB) ==\n",
            nrow(dp), n_distinct(dp$iso)))
cat("distance = effect at the mean log size (~31MB); distance:log_mb = change per 10x more data\n")
print(pooled %>% filter(!term %in% c("(Intercept)", "log_mb")) %>%
        mutate(cell = sprintf("%+.2f%s", est, star(p))) %>%
        select(distance, term, cell) %>% pivot_wider(names_from = distance, values_from = cell), n = Inf)

# ---------------------------------------------------------------- figure: coefficients per data size
pd <- tab %>%
  mutate(tier_lab = factor(TIER_LAB[tier], levels = TIER_LAB[TIERS]),
         type = factor(type, levels = c("Distance to English", "Raw value", "Covariate")),
         label = factor(label, levels = rev(unique(TERMS$label))),
         sig = ifelse(p_fdr < .05, "p < .05", "n.s."))
g <- ggplot(pd, aes(est, label, colour = tier_lab, group = tier_lab)) +
  geom_vline(xintercept = 0, colour = "grey50", linetype = "dashed") +
  geom_errorbar(aes(xmin = lo, xmax = hi), orientation="y", width = 0, linewidth = 0.6, position = position_dodge(width = 0.65)) +
  geom_point(aes(shape = sig), size = 2.4, fill = "white", stroke = 0.9, position = position_dodge(width = 0.65)) +
  facet_grid(type ~ ., scales = "free_y", space = "free_y") +
  scale_colour_manual(values = c("1GB" = "#08519C", "100MB" = "#3182BD", "10MB" = "#9ECAE1", "5MB" = "#C6DBEF"),
                      name = "Goldfish data", guide = guide_legend(reverse = TRUE)) +
  scale_shape_manual(values = c("p < .05" = 16, "n.s." = 21), name = NULL,
                     labels = c("p < .05" = "p < .05 (BH corrected for Grambank terms)", "n.s." = "n.s.")) +
  labs(x = "Effect on negative Sent-NLL (SD per SD of predictor, 95% CI)", y = NULL) +
  theme_bw(base_size = 22) +
  theme(strip.background = element_rect(fill = "grey92", colour = NA), strip.text.y = element_text(angle = -90),
        panel.grid.minor = element_blank(), legend.position = "bottom", legend.box = "vertical",
        legend.spacing.y = grid::unit(0, "pt"),
        legend.margin = margin(0, 0, 0, 0),
        legend.box.margin = margin(-6, 0, 0, 0),
        legend.box.spacing = grid::unit(4, "pt"),
        legend.spacing.x = grid::unit(2, "pt"),
        legend.key.height = grid::unit(10, "pt"))

g
ggsave(paste0(OUT,"_mixed_model.pdf"),g,width=12,height=8)
