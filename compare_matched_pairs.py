"""
Pair each aspirin-treated test-set woman in output.csv with every untreated
woman who meets the matching criteria (all eligible pairs), then compare
observed pre-eclampsia and the threshold decisions.

Edit the settings below, then run the script with no arguments.
"""

# ---- Edit these before running ----
ORIGINAL_CSV = "/home/aharonox/Decisions/UK_clean.csv"  # original dataset, used to get baseline columns
OUTPUT_CSV = "/home/aharonox/Decisions/output.csv"           # written by logistic_initial.py
PAIRS_CSV = "/home/aharonox/Decisions/matched_pairs.csv"     # one row per matched pair

# Baseline columns that must be identical within a pair
EXACT_MATCH_COLS = ["cohort", "twin", "nullip", "prev_pe", "chronic_ht", "diabetes"]

# Baseline numeric columns and the maximum allowed absolute difference within a pair
NUMERIC_MAX_DIFF = {
    "age": 5,       # years
    "bmi": 3,       # kg/m2
    "map": 5,       # mmHg
    "ga_days": 7,   # days
}
# -----------------------------------

import pandas as pd


def load_data():
    original = pd.read_csv(ORIGINAL_CSV)
    original["row_index"] = range(len(original))  # zero-based row position

    output = pd.read_csv(OUTPUT_CSV)[["row_index", "treat_threshold"]]
    if not output["row_index"].isin(original["row_index"]).all():
        raise ValueError("Some row_index values in output.csv are not in the original CSV")

    keep = ["row_index", "aspirin", "pe"] + EXACT_MATCH_COLS + list(NUMERIC_MAX_DIFF)
    data = output.merge(original[keep], on="row_index", how="left", validate="one_to_one")
    return data.set_index("row_index")


def match_pairs(data):
    """All eligible pairs.

    Each treated woman is paired with every untreated woman who matches exactly
    on EXACT_MATCH_COLS and is within NUMERIC_MAX_DIFF on every numeric column.
    A woman can be in several pairs on either side; each treated-untreated
    combination appears once. A treated woman with no eligible untreated woman
    stays unmatched. Pairs are ordered by treated, then untreated row_index.
    """
    treated = data[data["aspirin"] == 1].sort_index()
    control = data[data["aspirin"] == 0].sort_index()

    pairs = []
    for t_idx, t in treated.iterrows():
        ok = pd.Series(True, index=control.index)
        for col in EXACT_MATCH_COLS:
            ok &= control[col] == t[col]
        for col, max_diff in NUMERIC_MAX_DIFF.items():
            ok &= (control[col] - t[col]).abs() <= max_diff
        pairs.extend((t_idx, c_idx) for c_idx in control.index[ok])
    return pairs


def check_pairs(pairs, data):
    """Stop with an error unless `pairs` is exactly the set of eligible pairs:
    no duplicates, every pair meets the criteria, and no eligible pair is missing.
    Completeness is checked with an independent method (merge on the exact-match
    columns, then filter by the numeric limits)."""
    if len(set(pairs)) != len(pairs):
        raise AssertionError("Duplicate treated-untreated pairs found")

    t = data.loc[[p[0] for p in pairs]].reset_index(drop=True)
    c = data.loc[[p[1] for p in pairs]].reset_index(drop=True)
    if not ((t["aspirin"] == 1).all() and (c["aspirin"] == 0).all()):
        raise AssertionError("A pair does not have one treated and one untreated woman")
    for col in EXACT_MATCH_COLS:
        if not (t[col] == c[col]).all():
            raise AssertionError(f"A pair differs on exact-match column {col}")
    for col, max_diff in NUMERIC_MAX_DIFF.items():
        if not ((t[col] - c[col]).abs() <= max_diff).all():
            raise AssertionError(f"A pair exceeds the {col} limit")

    treated = data[data["aspirin"] == 1].reset_index()
    control = data[data["aspirin"] == 0].reset_index()
    both = treated.merge(control, on=EXACT_MATCH_COLS, suffixes=("_t", "_c"))
    for col, max_diff in NUMERIC_MAX_DIFF.items():
        both = both[(both[f"{col}_t"] - both[f"{col}_c"]).abs() <= max_diff]
    expected = set(zip(both["row_index_t"], both["row_index_c"]))
    if expected != set(pairs):
        raise AssertionError(
            f"Pair set mismatch: {len(expected - set(pairs))} eligible pairs missing, "
            f"{len(set(pairs) - expected)} unexpected"
        )


def pe_group(treated_pe, untreated_pe):
    if treated_pe == 1 and untreated_pe == 1:
        return "both"
    if treated_pe == 1:
        return "treated only"
    if untreated_pe == 1:
        return "untreated only"
    return "neither"


def decision_result(treated_dec, untreated_dec, treated_pe, untreated_pe):
    """Same decision for both women -> the rule 'selects' the woman whose actual
    aspirin status matches it (decision 1 -> treated woman, 0 -> untreated woman).
    Result is 'better' if she had pe=0 and the other pe=1, 'worse' if the
    reverse, 'tie' if both had the same outcome."""
    if treated_dec != untreated_dec:
        return "mixed"
    if treated_dec == 1:
        selected_pe, other_pe = treated_pe, untreated_pe
    else:
        selected_pe, other_pe = untreated_pe, treated_pe
    if selected_pe == other_pe:
        return "tie"
    return "better" if selected_pe == 0 else "worse"


def print_counts(title, series, order, total):
    print(f"\n{title} (denominator: {total} pairs)")
    counts = series.value_counts()
    for label in order:
        n = int(counts.get(label, 0))
        pct = 100 * n / total if total else 0.0
        print(f"  {label:<15} {n:>6}  {pct:5.1f}%")


def main():
    data = load_data()
    n_women = len(data)

    match_cols = ["aspirin", "pe"] + EXACT_MATCH_COLS + list(NUMERIC_MAX_DIFF)
    eligible = data.dropna(subset=match_cols)
    n_missing = n_women - len(eligible)

    pairs = match_pairs(eligible)
    check_pairs(pairs, eligible)

    # One row per eligible pair; no deduplication by woman
    t = eligible.loc[[p[0] for p in pairs]]
    c = eligible.loc[[p[1] for p in pairs]]
    t_pe, c_pe = t["pe"].astype(int).to_numpy(), c["pe"].astype(int).to_numpy()
    t_dec = t["treat_threshold"].astype(int).to_numpy()
    c_dec = c["treat_threshold"].astype(int).to_numpy()

    result = pd.DataFrame({
        "pair_id": range(1, len(pairs) + 1),
        "treated_row_index": [p[0] for p in pairs],
        "untreated_row_index": [p[1] for p in pairs],
        "treated_pe": t_pe,
        "untreated_pe": c_pe,
        "treated_decision": t_dec,
        "untreated_decision": c_dec,
        "pe_group": [pe_group(a, b) for a, b in zip(t_pe, c_pe)],
        "decision_result": [
            decision_result(td, cd, tp, cp)
            for td, cd, tp, cp in zip(t_dec, c_dec, t_pe, c_pe)
        ],
    })
    # How many pairs each woman appears in
    result["treated_times_used"] = (
        result.groupby("treated_row_index")["pair_id"].transform("count")
    )
    result["untreated_times_used"] = (
        result.groupby("untreated_row_index")["pair_id"].transform("count")
    )
    result.to_csv(PAIRS_CSV, index=False)

    # ---- Summary ----
    n_pairs = len(result)
    n_treated = int((eligible["aspirin"] == 1).sum())
    n_untreated = int((eligible["aspirin"] == 0).sum())
    n_matched_treated = result["treated_row_index"].nunique()
    n_unique_untreated = result["untreated_row_index"].nunique()

    print(f"Women in output.csv:              {n_women}")
    print(f"  excluded (missing match data):  {n_missing}")
    print(f"  eligible for matching:          {len(eligible)}"
          f"  (aspirin=1: {n_treated}, aspirin=0: {n_untreated})")
    print(f"Eligible pairs:                   {n_pairs}")
    print(f"Treated women with >=1 match:     {n_matched_treated}")
    print(f"Unmatched treated women:          {n_treated - n_matched_treated}")
    print(f"Unique untreated women used:      {n_unique_untreated}")
    print("Check passed: every pair meets the criteria, none missing or duplicated")

    # ---- Results split by the two women's recommendations ----
    agree = result["treated_decision"] == result["untreated_decision"]
    print(f"\nPairs with different recommendations (excluded below): {int((~agree).sum())}")

    n_agree_mixed = int((agree & (result["decision_result"] == "mixed")).sum())
    if n_agree_mixed:
        print(f"Diagnostic: {n_agree_mixed} pairs with agreeing recommendations "
              f"are classified as 'mixed' (left unchanged, not shown below)")

    groups = [
        ("Both recommended aspirin", 1),
        ("Both recommended no aspirin", 0),
    ]
    for name, rec in groups:
        group = result[agree & (result["treated_decision"] == rec)]
        print(f"\n=== {name}: {len(group)} pairs ===")

        print_counts("Observed pre-eclampsia", group["pe_group"],
                     ["treated only", "untreated only", "both", "neither"], len(group))

        scored = group[group["decision_result"].isin(["better", "worse", "tie"])]
        print_counts("Threshold decision vs observed outcome", scored["decision_result"],
                     ["better", "worse", "tie"], len(scored))

    print(f"\nSaved pairs to {PAIRS_CSV}")


if __name__ == "__main__":
    main()
