# Decisions

- [Setup](#setup)
- [Strategic approach](#strategic-approach)
- [Paper approach](#paper-approach)
  - [Matching](#matching)
  - [Results (recorded run)](#results-recorded-run)

## Setup

```bash
conda activate decisions_env   # python 3.12, pandas, scikit-learn
python logistic_initial.py        # strategic approach: UK_clean.csv -> output.csv
python compare_matched_pairs.py   # paper approach: UK_clean.csv + output.csv -> matched_pairs.csv
```

Paths and settings are constants at the top of each script (no CLI args).

- `UK_clean.csv`: original data, one row per woman. `row_index` in the outputs is its zero-based row position, so don't re-sort or edit it.
- `bulgaria_clean.csv`, `twin_clean.csv`: not used by the scripts.

---

## Strategic approach

**Script:** `logistic_initial.py`

**Model:** logistic regression for `pe`.
- Stratified 80/20 split on `pe` (seed 42).
- Features are all columns except `aspirin`, `pe`, `pe_preterm`, `ga_delivery`.
- Preprocessing is fit on train only.

**Strategies on the test set:**
- treat none: `treat_none` = 0
- treat all: `treat_all` = 1
- treat if `pred_prob > 0.10`: `treat_threshold`

**Output:** `output.csv` with columns `row_index, pe, pred_prob, treat_none, treat_all, treat_threshold`.

---

**Script:** `compare_matched_pairs.py`. It needs `output.csv` from the strategic approach.

### Matching

1:1 pairs, each with one test woman who took aspirin and one who didn't.

- **Exact match:** `cohort, twin, nullip, prev_pe, chronic_ht, diabetes`
- **Max difference:** `age` ±5, `bmi` ±3, `map` ±5, `ga_days` ±7
- **Order:** aspirin women in shuffled order (seeds 42/43), each paired with the closest unused eligible woman without aspirin.
- **Distance:** sum of |diff| / allowed max over the numeric columns.
- **Not used for pairing:** `pe`, `pred_prob`, `treat_threshold`.
- **Excluded:** women with missing values in any matching column.

**Output:** `matched_pairs.csv`, one row per pair. Columns: both row indices, both `pe`, both decisions, `pe_group`, `decision_result`.

### Results (recorded run)

12,158 test women, 260 with aspirin, 240 of those matched (240 pairs).

| `pe_group` | Pairs |
|---|---:|
| treated only | 17 |
| untreated only | 11 |
| both | 3 |
| neither | 209 |

PE rate: aspirin 20/240 (8.3%), no aspirin 14/240 (5.8%).

**Scoring:** if both women in a pair get the same decision, it picks the woman whose actual treatment agrees with it (1 picks the aspirin woman, 0 the other).

- **better:** she had no PE and her partner did.
- **worse:** the reverse.
- **tie:** same outcome.
- **mixed:** the two women got different decisions, so the pair isn't scored.

| `decision_result` | Pairs |
|---|---:|
| better | 12 |
| worse | 11 |
| tie | 193 |
| mixed | 24 |

These are observed comparisons within pairs, not a causal effect of aspirin. Aspirin wasn't randomized, there's confounding by indication, the counts are small, and there are no CIs.

---

## Paper approach

### Ross's Mutual Information Estimator
[Ross (2014), *Mutual Information between Discrete and Continuous Data Sets*](https://doi.org/10.1371/journal.pone.0087357) estimates mutual information between a discrete label \(D\) and a continuous feature vector \(X\) using a nearest-neighbor method (Equation 2).


1. For each observation \(i\), find its \(k\)-th nearest neighbor among observations with the same label \(d_i\), using Euclidean distance on the standardized features.
2. Use the distance to that neighbor as the radius. Count all observations within or on the boundary of that radius, across all labels, excluding observation \(i\) itself.
3. Combine the counts using the digamma function \(\psi\) and average across observations.

For a fixed \(k\), the estimator in bits is

$$
\widehat I_{\mathrm{Ross}}(D;X)
=
\frac{1}{\ln 2}
\left[
\psi(n)+\psi(k)
-\frac{1}{n}\sum_{i=1}^{n}
\left(\psi(n_{d_i})+\psi(m_i)\right)
\right],
$$

where \(n\) is the sample size, \(n_{d_i}\) is the number of observations with label \(d_i\), and \(m_i\) is the neighbor count from step 2.

We applied Ross's estimator three times using the same \(X\), with \(D=A\), \(D=Y\), and \(D=(A,Y)\) as a single label with four possible values. We estimated \(I(A;Y)\) from the \(2\times2\) contingency table and combined the estimates using the chain-rule identity

$$
I(Y;A\mid X)
=
I(A;Y)+I((A,Y);X)-I(A;X)-I(Y;X).
$$

### Conditional Mutual Information Results

The analysis used 60,789 observations from the UK dataset. Here, \(Y\) is preeclampsia, \(A\) is observed aspirin use, and \(X\) contains seven standardized features (`age`, `ga_days`, `map`, `utpi`, `bmi`, `plgf`, and `pappa`).

| Number of neighbors (\(k\)) | Estimated conditional MI (bits) |
|---:|---:|
| 3 | 0.000473 |
| 5 | 0.000443 |
| 10 | 0.000077 |

The unconditional mutual information was 0.000958 bits. After accounting for the seven features, observed aspirin use added almost no information about preeclampsia. The conditional estimate was below 0.0005 bits for all three values of \(k\).