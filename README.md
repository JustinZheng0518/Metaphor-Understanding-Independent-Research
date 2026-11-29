# Metaphor Understanding — VUA Verb Classification

This project studies whether the choice of training pairs helps a model distinguish literal and metaphorical uses of a target verb. The current experiments use a cleaned UTF-8 VUA-Verb split. They compare pairing rules while holding the training examples fixed, and track both classification and score ranking. Historical experiments on the original Gao-style data are documented separately below.

## Cleaned data

| Dataset | Train | Dev | Test | Role |
|---|---:|---:|---:|---|
| VUA-Verb | 15,404 | 1,713 | 5,873 | Main benchmark. Test follows the official verb targets. |
| VUA-AllPOS | 64,652 | 7,190 | 22,196 | Prepared for future experiments. Test includes the VUA-Verb targets. |
| TroFi | 2,914 | 364 | 364 | Prepared for external evaluation of literal and nonliteral uses. |
| MOH-X | 511 | 64 | 64 | Prepared for external evaluation. |

- **VUA.** Sentence text comes from the DeepMet release, with target IDs and labels checked against the ETS shared-task labels. The VUA-Verb pipeline starts with 17,240 official training targets, removes 77 training rows whose normalized sentence occurs in the test set and 46 duplicate training rows, then makes a sentence-disjoint train and dev partition. VUA-AllPOS uses the same procedure on 72,611 official training targets, removing 510 rows with test-sentence overlap and 259 duplicate training rows. The official test targets and labels are retained in both exports. [DeepMet data](https://github.com/YU-NLPLab/DeepMet/tree/732ebd6c53f2b9b78ee97ca93e3333ebb89425b2/data/VUA) · [ETS shared-task documentation](https://github.com/EducationalTestingService/metaphor/tree/master/VUA-shared-task)
- **TroFi and MOH-X.** The TroFi pipeline corrects 17 target offsets and removes 95 duplicate rows. The MOH-X pipeline uses the cleaned source CSV, removes five same-label duplicates and two conflicting-label rows, and excludes one ambiguous target. Both use sentence-grouped splits. The retained TroFi split has one identified train/test near-duplicate containing the same target, where the sentence differs by the word `passenger` versus `customer`.
- **Lemma annotation.** `data/metaphor_cleaned/VUA-Lemma/` keeps the VUA-Verb splits and adds `lemma` from the VU Amsterdam Metaphor Corpus XML and a stable `row_id` for pairing. The training pair file, `train_pairs.csv`, references training rows by ID. [VUAMC XML used for annotation](https://github.com/YU-NLPLab/DeepMet/blob/732ebd6c53f2b9b78ee97ca93e3333ebb89425b2/data/VUA/raw/VUAMC.xml)

The audited exports use UTF-8, binary labels (`0` for literal and `1` for metaphorical or nonliteral), and zero-based target positions in whitespace-tokenized sentences. Normalized sentence text is disjoint across train, dev, and test within each export. VUA-AllPOS and VUA-Verb share test examples, so a comparison between them uses overlapping data.

## RoBERTa and training pairs

The baseline fine-tunes RoBERTa-base, mean-pools the target subwords from the last encoder layer, and applies dropout and a two-class linear head. The pairwise runs use the same classifier with an additional ranking loss. For a pair with a literal and a metaphorical occurrence, the score is the difference between the metaphor and literal logits. The loss combines cross-entropy with a weighted ranking term.

```text
score(x) = logit_metaphor(x) - logit_literal(x)
loss = cross_entropy + 0.1 * softplus(score(literal) - score(metaphor))
```

Every run uses all training rows for cross-entropy. Each ranking run additionally scores its training pairs once per epoch. Prediction takes a single sentence and target position.

### Pairing comparisons

1. **Cross-lemma random vs. within-lemma pairing.** Both modes use the same 2,100 literal occurrences and 2,100 metaphorical occurrences. Within-lemma pairs share a target lemma. The random control shuffles metaphorical partners while ensuring that the two lemmas in each pair differ. The within-lemma table is sampled with seed 42, capped at 20 pairs per lemma, and reused across training seeds. Each occurrence is used once in the pair table. The cross-lemma partner permutation uses the corresponding run seed.
2. **Same-form random vs. context matching.** Both modes use the same 1,973 pairs' worth of endpoints from 358 lemma and surface-form groups, for 3,946 distinct training rows. Each pair has the same target lemma and surface form. To create the matched table, a frozen RoBERTa-base encodes each sentence with the target token replaced by `<mask>`. We use the contextual vector at the mask position and find a one-to-one assignment that maximizes total cosine similarity within each group. The random control shuffles partners within those same groups. The original sentences are used for training. Mean pair similarity is 0.8420 in the random table and 0.8654 in the matched table. The two tables share 378 pairs and are reused across training seeds.

CATE and CLCL provide prior contrastive-learning approaches to metaphor detection. This project tests the effect of changing partners while holding both sets of training occurrences fixed. Strict lexical hold-out is a separate evaluation protocol described in prior work and planned here. [CATE](https://aclanthology.org/2021.emnlp-main.316/) · [CLCL](https://aclanthology.org/2023.acl-long.43/) · [Prior VUA lexical hold-out study](https://aclanthology.org/2026.emnlp-main.136/)

### Evaluation protocol

Training uses a maximum length of 256 tokens, a classification batch size of 16, AdamW at `2e-5`, and at most four epochs. Checkpoints are selected by metaphor-class Dev F1 under the default argmax rule. The tables report F1, average precision (AP), and within-lemma ranking where available. Within-lemma ranking is the fraction of literal–metaphorical comparisons in which the metaphorical occurrence receives the higher score, with half credit for ties. It is averaged with equal weight over the 81 Dev lemmas with both labels, which collectively contribute 3,554 comparisons.

**All results in this section are development-set results. The official test set has not been evaluated for these runs.** The means below are descriptive across training seeds on the same Dev split.

## Results on cleaned VUA-Verb

### Within-lemma pairing

| Seed | Random F1 | Within-lemma F1 | Random AP | Within-lemma AP | Random within-lemma ranking | Within-lemma pairing ranking |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 0.7451 | 0.7590 | 0.8054 | 0.8099 | 0.8106 | 0.8339 |
| 43 | 0.7303 | 0.7374 | 0.7970 | 0.7995 | 0.8043 | 0.7884 |
| 44 | 0.7323 | 0.7331 | 0.7996 | 0.8013 | 0.7951 | 0.8077 |
| **Mean** | **0.7359** | **0.7432** | **0.8007** | **0.8036** | **0.8033** | **0.8100** |

Within-lemma pairing increases Dev F1 and AP over the cross-lemma random control in all three runs. Mean differences are **+0.73 F1 points** and **+0.29 AP points**. Within-lemma ranking is higher in two of the three runs, with a mean difference of **+0.67 points**. The plain RoBERTa baseline reaches **0.7497 Dev F1** at seed 42, giving a single-seed difference of **+0.93 F1 points** for within-lemma pairing.

### Context matching within the same surface form

| Seed | Random F1 | Matched F1 | Random AP | Matched AP | Random within-lemma ranking | Matched within-lemma ranking |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 0.7447 | 0.7422 | 0.8006 | 0.8125 | 0.8217 | 0.8296 |
| 43 | 0.7324 | 0.7309 | 0.7974 | 0.8178 | 0.7895 | 0.8156 |
| 44 | 0.7275 | 0.7294 | 0.7955 | 0.7985 | 0.7947 | 0.7813 |
| **Mean** | **0.7349** | **0.7342** | **0.7978** | **0.8096** | **0.8020** | **0.8088** |

Context matching improves Dev AP in all three runs, with a mean difference of **+1.18 points**. Default F1 is nearly unchanged on average (**−0.07 points**). Within-lemma ranking improves in two runs and declines in one. This comparison uses a different set of training endpoints from the 2,100-pair experiment.

### Development threshold analysis

For each fixed checkpoint, we select the threshold that maximizes metaphor F1 on Dev. Ties are resolved in favor of the threshold closest to 0.5. A score at or above the chosen threshold is classified as metaphorical.

| Seed | Random threshold | Matched threshold | Random tuned Dev F1 | Matched tuned Dev F1 |
|---|---:|---:|---:|---:|
| 42 | 0.0935286059975624 | 0.1636938005685806 | 0.7598 | 0.7596 |
| 43 | 0.1410522758960724 | 0.095851793885231 | 0.7518 | 0.7622 |
| 44 | 0.0610451139509677 | 0.1508989036083221 | 0.7438 | 0.7487 |
| **Mean** | — | — | **0.7518** | **0.7568** |

The tuned Dev difference is **+0.50 F1 points** on average. The thresholds and the scores in this table were obtained on the same Dev examples. The next evaluation will apply those fixed thresholds to the official test set and report the default classification scores alongside them.

### Layer fusion ablations

| Configuration (seed 42) | Best Dev F1 | Best epoch |
|---|---:|---:|
| Last-layer RoBERTa baseline | 0.7497 | 4 |
| Learned fusion of the last four layers | 0.7364 | 4 |
| Last-four-layer fusion with a higher learning rate for layer weights | 0.7441 | 4 |
| Last layer + same-lemma ranking | **0.7590** | 4 |
| Higher-LR fusion + same-lemma ranking | 0.7407 | 4 |

The fusion weights start uniform and are learned through a softmax over four trainable logits. Raising the learning rate for these logits from `2e-5` to `1e-3` moved the final layer from about 25% weight to 33.3% and improved Dev F1 over the original fusion run. Earlier metaphor-detection work investigated trainable layer weighting for target representations. [ACL 2022 layer probing study](https://aclanthology.org/2022.acl-long.144/)

### Running the current experiments

The commands below assume the cleaned CSVs and official ETS training verb labels are in the paths expected by the scripts. To generate `VUA-Lemma`, the lemma preparation script also reads the DeepMet VUA source tables and `data_new/VUA/raw/VUAMC.xml`.

```powershell
python .\creativity\prepare_vua_lemmas.py
python .\creativity\train_roberta_baseline.py

foreach ($seed in @(42, 43, 44)) {
    python .\creativity\train_roberta_pair_ranking.py --mode random --seed $seed
    python .\creativity\train_roberta_pair_ranking.py --mode same_lemma --seed $seed
}

python .\creativity\build_vua_context_pairs.py
foreach ($seed in @(42, 43, 44)) {
    python .\creativity\train_roberta_context_pairs.py --mode same_form_random --seed $seed
    python .\creativity\train_roberta_context_pairs.py --mode context_matched --seed $seed
}
```

The context pair tables and their audit report are saved under `results/vua_context_pairs_seed42/`. Training runs identify the pairing mode and seed in filenames and save configuration, Dev predictions, epoch history, and the best checkpoint under `results/` and `checkpoints/`.

### Pending evaluation

Evaluate the selected checkpoints on the official VUA-Verb test set with the default argmax rule and with thresholds fixed from Dev. Report F1, AP, and within-lemma ranking. In a separate experiment, exclude a predeclared set of target lemmas from fine-tuning, rebuild pairs from the remaining training rows, and compare the model variants on those held-out lemmas.

---

## Historical experiments on the original Gao-style VUA split

> **Archived experiment log (2026-11-10).** The numbers below were recorded on the **original Gao-style formatted VUA files as read by the experiment scripts**, which contain mixed text encodings and known mojibake. These runs are retained for traceability. The UTF-8 follow-up uses the documented split above.

### Data and evaluation protocol

- Original project split: **15,516 Train / 1,724 Dev / 5,873 Test**; label 1 = metaphor, label 0 = literal.
- The Gao-style formatted CSV files are not uniformly UTF-8. A number of examples contain pre-existing garbled punctuation; some scripts additionally read them using `latin1`. This permits tokenization and training but may change model inputs.
- A prior split audit also reported repeated examples and overlap across some split identifiers; preserve original split for reproduction, but acknowledge limitations in generalization claims.
- The BERT/RoBERTa results below come from **one run per model (seed 42)**. Models were chosen by Dev F1; Test was evaluated once after selection. Do not tune on Test errors.
- Do **not** compare these results to newly cleaned data without recording a new dataset version, rechecking target-word alignment, and rerunning training and evaluation.

---

### Baseline Results

The following experiments establish a progression from simple non-contextual baselines to contextual neural models on the VUA verb-classification task.

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Majority | 0.700 | 0.000 | 0.000 | 0.000 |
| Lexical (train only) | 0.764 | 0.665 | 0.429 | 0.522 |
| Gao 2018 Lexical | 0.765 | 0.679 | 0.407 | 0.509 |
| BiLSTM + GloVe + Target Indicator | 0.7572 | 0.6139 | 0.5128 | 0.5588 |
| BiLSTM + GloVe + ELMo + Target Indicator | 0.8027 | 0.6783 | 0.6502 | 0.6640 |
| BERT-base + Target Mean Pooling | 0.8435 | 0.7638 | 0.6922 | 0.7262 |
| RoBERTa-base + Target Mean Pooling | 0.8578 | 0.8038 | 0.6956 | 0.7458 |

#### Majority Baseline

The majority baseline always predicts the most frequent class in the training data.

Because literal usages are more common than metaphorical usages in the VUA verb-classification dataset, this model predicts every example as literal.

Although the model achieves an accuracy of 0.700, its metaphor precision, recall, and F1 are all 0.000. This illustrates why accuracy alone can be misleading for an imbalanced classification task.

#### Lexical Baseline (Train Only)

The lexical baseline uses only the identity of the target verb and does not use sentence context.

For each verb, the proportion of metaphorical occurrences in the training set is calculated. A verb is predicted as metaphorical when at least half of its observed training occurrences are metaphorical; otherwise, it is predicted as literal.

This version constructs the lexical statistics using only the training split.

The model achieves an F1 score of 0.522, showing that lexical identity alone contains useful information for metaphor classification. However, it cannot distinguish between literal and metaphorical uses of the same verb in different contexts.

#### Gao 2018 Lexical Baseline

This baseline follows the lexical-baseline setup used in Gao et al. (2018) more closely.

Like the train-only lexical baseline, prediction is based on the historical metaphor rate of the target verb rather than on the sentence context.

The Gao-style setup uses the available training and validation data to construct the lexical statistics before evaluation on the test set.

The resulting F1 score of 0.509 provides a historical reference point for the contextual neural models reproduced later in the project.

---

### Gao et al. (2018) Reproduction

We reproduced Gao et al. (2018)-style neural metaphor classification models on the VUA verb-classification dataset.

The purpose of this stage is to study the transition from static word embeddings to contextualized word representations before moving to modern Transformer-based models.

#### BiLSTM + GloVe + Target Indicator

The first neural model introduces sentence context through a bidirectional LSTM.

Each token is represented using:

- a 300-dimensional pretrained GloVe embedding;
- a 50-dimensional target indicator identifying the verb being classified.

These representations are concatenated to form a 350-dimensional input vector for each token.

The sequence is then processed by:

1. a bidirectional LSTM;
2. an attention mechanism;
3. a binary classifier predicting literal or metaphorical usage.

Unlike the lexical baselines, this model can use information from surrounding words when classifying the target verb.

Test performance:

- Accuracy: 0.7572
- Precision: 0.6139
- Recall: 0.5128
- F1: **0.5588**

#### BiLSTM + GloVe + ELMo + Target Indicator

The second neural model extends the previous architecture by adding pretrained ELMo contextual representations.

Each token is represented using:

- a 300-dimensional GloVe embedding;
- a 1024-dimensional ELMo contextual embedding;
- a 50-dimensional target indicator.

These features are concatenated into a 1374-dimensional representation:

`300 + 1024 + 50 = 1374`

The same BiLSTM, attention, and classification architecture is then used.

Test performance:

- Accuracy: 0.8027
- Precision: 0.6783
- Recall: 0.6502
- F1: **0.6640**

Adding ELMo improves test F1 from **0.5588** to **0.6640**, an absolute improvement of **10.52 F1 points**.

The largest improvement is also visible in recall:

`0.5128 → 0.6502`

This suggests that contextualized representations help the model identify substantially more metaphorical usages than static GloVe representations alone.

#### Reproduction Summary

The experiments show a clear progression:

`Lexical information → sentence context → contextualized representations`

The lexical baselines demonstrate that target-word identity alone contains useful information about metaphor usage.

The GloVe BiLSTM introduces sentence context and improves over the Gao lexical baseline.

Adding ELMo produces a substantially larger improvement, supporting the importance of contextualized word representations for metaphor identification.

These experiments establish the historical baseline for the Transformer-based BERT and RoBERTa results recorded below.

#### Reproduction Pipeline

- `src/04_prepare_gao2018_inputs.py` — builds the vocabulary and prepares GloVe and target-indicator inputs.
- `src/05_train_gao2018_bilstm.py` — trains the BiLSTM + GloVe + Target Indicator model.
- `src/06_check_elmo_alignment.py` — verifies alignment between VUA sentences and the precomputed Gao 2018 ELMo representations.
- `src/07_train_gao2018_elmo.py` — trains the BiLSTM + GloVe + ELMo + Target Indicator model.

#### Generated Results

The main experiment outputs are stored in the `results/` directory:

- `gao2018_bilstm_no_elmo_history.csv`
- `gao2018_bilstm_no_elmo_test.csv`
- `gao2018_bilstm_elmo_history.csv`
- `gao2018_bilstm_elmo_test.csv`
- `baseline_results.csv` — consolidated legacy-format VUA test results
- `vua_seen_unseen_comparison.csv` — Experiment 12.1 subgroup metrics
- `vua_unseen_error_agreement.csv` — Experiment 12.2 agreement counts

Large pretrained embeddings and model checkpoints are excluded from version control through `.gitignore`.

---

### Transformer Baselines — Experiments 10 and 11

Both models fine-tune the entire pretrained encoder, mean-pool the target verb's subword hidden states from the final layer, and apply dropout plus a 2-way linear classifier. Configuration: 256-token maximum, batch size 16, learning rate 2e-5, up to 4 epochs, seed 42, checkpoint selected by **Dev F1**. These are historical results on the original formatted dataset, **not encoding-repaired runs**.

| Model | Best epoch | Best Dev F1 | Test Accuracy | Test Precision | Test Recall | Test F1 |
|---|---:|---:|---:|---:|---:|---:|
| BERT-base (target mean) | 3 | 0.7544 | 0.8435 | 0.7638 | 0.6922 | 0.7262 |
| RoBERTa-base (target mean) | 4 | 0.7586 | 0.8578 | 0.8038 | 0.6956 | 0.7458 |

BERT Test confusion matrix: TN=3,735, FP=377, FN=542, TP=1,219. RoBERTa Test confusion matrix: TN=3,813, FP=299, FN=536, TP=1,225. The Test set contains 5,873 examples (1,761 metaphors). Differences are **descriptive**, not significance-tested or averaged across seeds.

The experiment scripts produced `results/bert_base_targetmean_test_metrics.json`, `results/roberta_base_targetmean_test_metrics.json`, and per-example prediction CSVs in `results/`. The aggregate scores in `results/baseline_results.csv` are transcribed from the verified run logs.

### Seen vs Unseen Verb Analysis — Experiment 12

Seen/unseen membership is based on case-normalized, whitespace-stripped **target verb lemma** in Train. Of 5,873 Test examples, 5,546 are seen and 327 are unseen (256 unique unseen lemmas). This is an observational subgroup analysis on the original split, not an independent held-out-verb training protocol.

| Model | Group | Samples | Metaphors | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|
| BERT | Seen | 5,546 | 1,660 | 0.7803 | 0.6952 | 0.7353 |
| BERT | Unseen | 327 | 101 | 0.5556 | 0.6436 | 0.5963 |
| RoBERTa | Seen | 5,546 | 1,660 | 0.8141 | 0.7018 | 0.7538 |
| RoBERTa | Unseen | 327 | 101 | 0.6452 | 0.5941 | 0.6186 |

Unseen agreement (327 examples): both correct **217**, both wrong **52**, BERT-only correct **22**, RoBERTa-only correct **36**. Unseen confusion matrix: BERT TN=174, FP=52, FN=36, TP=65; RoBERTa TN=193, FP=33, FN=41, TP=60. These observations are exploratory; Test errors must not drive subsequent hyperparameter selection.

### Historical data quality notes

- The original Gao-style VUA CSV files contain mixed encoding and mojibake, including corrupted punctuation in VUA Test. Re-downloading the same Gao data bundle preserves that text.
- A separate MelBERT data package also includes some garbled VUA-Verb text. Its VUA-20 material may differ in formatting, target definitions, and splits.
- Retain the original inputs and checkpoints for historical reproduction. Report the UTF-8 follow-up under its own data protocol.
