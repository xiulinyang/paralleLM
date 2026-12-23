# paralleLM

Code for the paper **ParalleLM: Parallel Training Does Not Guarantee Parallel Learning Across Languages** by Xiulin Yang, Catherine Arnett, and Ethan Gotlieb Wilcox.

This repository includes code for model evaluation, task fine-tuning, language-level analyses, and visualizations.

- The training data, German grambank features, and preregistration can be found at [OSF](https://osf.io/xh2bv/overview)
- Models are available on [🤗Hugging Face](https://huggingface.co/parallelm).

⚠️ **Note:** When loading tokenizers, use `PreTrainedTokenizerFast` rather than `AutoTokenizer`.

## Experiments

- **Zero-shot evaluation:** NLL, KS distance, and MultiBLiMP.
- **Task fine-tuning:** MASSIVE, SIB-200, UD POS tagging, UD dependency parsing, and XNLI.
- **Language analysis:** Grambank features, tokenizer statistics, mixed-effects models, metric correlations, and model rankings.

## Repository layout

~~~text
grambank/                 Grambank and language-level feature processing
r_script/                 R analyses
results/                  Aggregated evaluation results (if you want raw results including the hyperparameter searching results, feel free to contact me!)
task-zero-shot/           Zero-shot evaluation scripts
task-fine-tune/           Fine-tuning scripts and task data
vis/                      Visualization and ranking scripts
~~~

## Installation

~~~bash
git clone https://github.com/xiulinyang/paralleLM.git
cd paralleLM

conda create -n parallel python=3.12
conda activate parallel

pip install -r requirements.txt
~~~

Most scripts use relative paths, so run them from the directory containing the script.

## Model naming convention

Models follow this naming pattern:

~~~text
gpt2_{size}_{LANG}_{tokenizer}_{vocab_size}_{data_size}_42
~~~

For example:

~~~text
parallelm/gpt2_small_EN_unigram_32768_parallel10_42
~~~

## Running experiments

Each fine-tuning task includes Bash scripts for training and parameter search.

For zero-shot evaluation, run the corresponding script from its directory:

~~~bash
cd task-zero-shot/nll
python nll.py

cd ../ks
python ks_new.py

cd ../multiblimp
python score_multiblimp.py
~~~

Before running an experiment, check the model, language, and dataset settings at the top of the script.

## Results and visualization

Aggregated results are available in the `results/` directory. Visualization and ranking scripts are in `vis/`.

## Citation

Citation information will be added soon.
