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

All eligible pairs: each aspirin woman is paired with every non-aspirin woman who meets the criteria.

- **Exact match:** `cohort, twin, nullip, prev_pe, chronic_ht, diabetes`
- **Max difference:** `age` ±5, `bmi` ±3, `map` ±5, `ga_days` ±7
- **Not used for pairing:** `pe`, `pred_prob`, `treat_threshold`.
- **Self-check:** the script stops if a pair breaks the criteria, is duplicated, or is missing.

**Output:** `matched_pairs.csv`, one row per pair. Includes `treated_times_used` and `untreated_times_used`.

### Results (recorded run)

- **Eligible pairs:** 43,320
- **Treated women:** 260, of whom 240 have ≥1 match and 20 are unmatched.
- **Untreated women:** 9,800 of 11,898 used.

- **Different recommendations:** 1,381 pairs, excluded from both groups below.

**Scoring:** when both women get the same recommendation, it picks the woman whose actual treatment agrees with it (aspirin picks the treated woman, no aspirin the untreated one).
- **better:** she had no PE and her partner did.
- **worse:** the reverse.
- **tie:** same outcome.

Results by group (n = pairs, % of the group):

| Outcome  | Both recommended aspirin (n = 99) | Both recommended no aspirin (n = 41,840) |
|---|---:|---:|
| Better | 16 (16.2%) | 1,574 (3.8%) |
| Worse | 13 (13.1%) | 669 (1.6%) |
| Tie | 70 (70.7%) | 39,597 (94.6%) |

Better and worse refer to the observed outcome of the woman whose actual treatment matched the recommendation, compared with her partner. A tie means both women had the same outcome.

**Caveats:**
- **Uneven weight:** treated women with many matches dominate the counts. Weighting is still to do.
- **Not independent:** pairs share women, so any future CI or test must allow for that.
- **Not causal:** these are observed comparisons, not a causal effect of aspirin.
- **"Better" may reflect confounding:** it may reflect confounding by indication rather than the rule's quality.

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