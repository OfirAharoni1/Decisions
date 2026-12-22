# Decisions

Logistic regression for `pe` (no `aspirin`), then three strategies on the test set: treat none, treat all, treat if `pred_prob > 0.10`.

## Run

```bash
conda activate decisions_env   # python 3.12, pandas, scikit-learn
python logistic_initial.py        # UK_clean.csv -> output.csv
python compare_matched_pairs.py   # UK_clean.csv + output.csv -> matched_pairs.csv
```

Paths and settings are constants at the top of each script (no CLI args).

## Files

- `logistic_initial.py`: stratified 80/20 split on `pe` (seed 42). Features are all columns except `aspirin`, `pe`, `pe_preterm`, `ga_delivery`. Preprocessing is fit on train only.
- `compare_matched_pairs.py`: 1:1 aspirin vs no-aspirin pairs among test women, then compares outcomes and decisions within each pair.
- `UK_clean.csv`: original data, one row per woman.
- `output.csv`: test set. Columns: `row_index, pe, pred_prob, treat_none, treat_all, treat_threshold`.
- `matched_pairs.csv`: one row per pair. Columns: both row indices, both `pe`, both decisions, `pe_group`, `decision_result`.
- `bulgaria_clean.csv`, `twin_clean.csv`: not used by the scripts.

`row_index` is the zero-based row position in `UK_clean.csv`. Don't re-sort or edit that file.

## Matching

- **Exact match:** `cohort, twin, nullip, prev_pe, chronic_ht, diabetes`
- **Max difference:** `age` ±5, `bmi` ±3, `map` ±5, `ga_days` ±7
- **Order:** aspirin women in shuffled order (seeds 42/43), each paired with the closest unused eligible woman without aspirin.
- **Distance:** sum of |diff| / allowed max over the numeric columns.
- **Not used for pairing:** `pe`, `pred_prob`, `treat_threshold`.
- **Excluded:** women with missing values in any matching column.

## Results (recorded run)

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
