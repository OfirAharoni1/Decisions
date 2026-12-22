"""
Form 1:1 matched pairs (aspirin=1 vs aspirin=0) among the test-set women in
output.csv, then compare observed pre-eclampsia and the threshold decisions.

Edit the settings below, then run the script with no arguments.
"""

# ---- Edit these before running ----
ORIGINAL_CSV = "/home/aharonox/Decisions/UK_clean.csv"  # original dataset, used to get baseline columns
OUTPUT_CSV = "/home/aharonox/Decisions/output.csv"           # written by logistic_initial.py
PAIRS_CSV = "/home/aharonox/Decisions/matched_pairs.csv"     # one row per matched pair

RANDOM_SEED = 42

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
    """Greedy 1:1 matching without reuse, in a reproducible random order.

    Each treated woman (in shuffled order) is paired with the closest available
    untreated woman who matches exactly on EXACT_MATCH_COLS and is within
    NUMERIC_MAX_DIFF on every numeric column. Closeness is the sum of the
    numeric differences, each divided by its maximum allowed difference.
    Ties go to whichever untreated woman comes first in the shuffled order.
    """
    treated = data[data["aspirin"] == 1].sample(frac=1, random_state=RANDOM_SEED)
    control = data[data["aspirin"] == 0].sample(frac=1, random_state=RANDOM_SEED + 1)
    available = pd.Series(True, index=control.index)

    pairs = []
    for t_idx, t in treated.iterrows():
        ok = available.copy()
        for col in EXACT_MATCH_COLS:
            ok &= control[col] == t[col]

        distance = pd.Series(0.0, index=control.index)
        for col, max_diff in NUMERIC_MAX_DIFF.items():
            diff = (control[col] - t[col]).abs()
            ok &= diff <= max_diff
            distance += diff / max_diff if max_diff > 0 else diff

        if ok.any():
            c_idx = distance[ok].idxmin()
            available[c_idx] = False
            pairs.append((t_idx, c_idx))
    return pairs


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
    print(f"\n{title} (n={total} pairs)")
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

    rows = []
    for pair_id, (t_idx, c_idx) in enumerate(pairs, start=1):
        t, c = eligible.loc[t_idx], eligible.loc[c_idx]
        t_pe, c_pe = int(t["pe"]), int(c["pe"])
        t_dec, c_dec = int(t["treat_threshold"]), int(c["treat_threshold"])
        rows.append({
            "pair_id": pair_id,
            "treated_row_index": t_idx,
            "untreated_row_index": c_idx,
            "treated_pe": t_pe,
            "untreated_pe": c_pe,
            "treated_decision": t_dec,
            "untreated_decision": c_dec,
            "pe_group": pe_group(t_pe, c_pe),
            "decision_result": decision_result(t_dec, c_dec, t_pe, c_pe),
        })
    result = pd.DataFrame(rows, columns=[
        "pair_id", "treated_row_index", "untreated_row_index",
        "treated_pe", "untreated_pe", "treated_decision", "untreated_decision",
        "pe_group", "decision_result",
    ])
    result.to_csv(PAIRS_CSV, index=False)

    # ---- Summary ----
    n_pairs = len(result)
    matched = set(result["treated_row_index"]) | set(result["untreated_row_index"])
    unmatched = eligible[~eligible.index.isin(matched)]

    print(f"Women in output.csv:              {n_women}")
    print(f"  excluded (missing match data):  {n_missing}")
    print(f"  eligible for matching:          {len(eligible)}"
          f"  (aspirin=1: {int((eligible['aspirin'] == 1).sum())},"
          f" aspirin=0: {int((eligible['aspirin'] == 0).sum())})")
    print(f"Matched pairs:                    {n_pairs}  ({2 * n_pairs} women)")
    print(f"Unmatched eligible women:         {len(unmatched)}"
          f"  (aspirin=1: {int((unmatched['aspirin'] == 1).sum())},"
          f" aspirin=0: {int((unmatched['aspirin'] == 0).sum())})")
    print(f"Unmatched in total (incl. excluded): {n_women - 2 * n_pairs}"
          f"  ({100 * (n_women - 2 * n_pairs) / n_women:.1f}% of {n_women})")

    print_counts("Observed pre-eclampsia", result["pe_group"],
                 ["treated only", "untreated only", "both", "neither"], n_pairs)
    print_counts("Threshold decision vs observed outcome", result["decision_result"],
                 ["better", "worse", "tie", "mixed"], n_pairs)

    print(f"\nSaved pairs to {PAIRS_CSV}")


if __name__ == "__main__":
    main()
