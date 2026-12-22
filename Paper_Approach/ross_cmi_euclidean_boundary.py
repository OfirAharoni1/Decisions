"""Estimate I(Y; A | X_continuous) in bits via Ross (2014), Eq. 2."""
import argparse

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.special import digamma, xlogy

DEFAULT_FEATURES = ("age", "ga_days", "map", "utpi", "bmi", "plgf", "pappa")


def ross_mi(labels, features, k):
    """Return raw mixed discrete-continuous MI and zero-radius counts."""
    tree = cKDTree(features)
    terms = np.empty(len(labels))
    zero_radii = 0
    for label in np.unique(labels):
        mask = labels == label
        points = features[mask]
        if len(points) <= k:
            raise ValueError(f"Label {label} has {len(points)} rows. Need more than k={k}.")
        distances = cKDTree(points).query(points, k=[k + 1], p=2)[0][:, 0]
        # Include the radius boundary and exclude the query point.
        counts = tree.query_ball_point(points, distances + 8 * np.spacing(distances), p=2, return_length=True) - 1
        terms[mask] = digamma(len(labels)) - digamma(len(points)) + digamma(k) - digamma(counts)
        zero_radii += np.count_nonzero(distances == 0)
    return terms.mean() / np.log(2), zero_radii


def discrete_mi(treatment, outcome):
    counts = np.bincount(2 * treatment + outcome, minlength=4).reshape(2, 2)
    joint = counts / counts.sum()
    expected = joint.sum(axis=1, keepdims=True) * joint.sum(axis=0, keepdims=True)
    observed = joint > 0
    return xlogy(joint[observed], joint[observed] / expected[observed]).sum() / np.log(2)


def run(data, columns, neighbors):
    selected = data[["aspirin", "pe", *columns]].apply(pd.to_numeric, errors="raise")
    clean = selected.replace([np.inf, -np.inf], np.nan).dropna()
    if clean.empty:
        raise ValueError("No complete rows for the selected features.")
    labels = clean[["aspirin", "pe"]].to_numpy()
    if not np.isin(labels, [0, 1]).all() or any(len(np.unique(col)) < 2 for col in labels.T):
        raise ValueError("aspirin and pe must both contain binary values 0 and 1.")
    treatment, outcome = labels.astype(int).T
    features = clean[columns].to_numpy(dtype=float)
    scale = features.std(axis=0)
    varying = scale > 0
    if not varying.any():
        raise ValueError("At least one conditioning feature must vary.")
    features = (features[:, varying] - features[:, varying].mean(axis=0)) / scale[varying]
    joint_label = 2 * treatment + outcome
    marginal = discrete_mi(treatment, outcome)
    print(f"Complete rows: {len(clean)}/{len(data)}")
    print("Conditioning features:", ", ".join(np.array(columns)[varying]))
    print("(A,Y) counts in 00,01,10,11 order:", np.bincount(joint_label, minlength=4))
    print(f"I(A;Y): {marginal:.6f} bits")
    print("k  I((A,Y);X)   I(A;X)      I(Y;X)      I(A;Y|X)    zero radii")
    for k in neighbors:
        joint, treatment_mi, outcome_mi = (
            ross_mi(discrete, features, k) for discrete in (joint_label, treatment, outcome)
        )
        estimate = marginal + joint[0] - treatment_mi[0] - outcome_mi[0]
        zeros = (joint[1], treatment_mi[1], outcome_mi[1])
        print(f"{k:<2d} {joint[0]:11.6f} {treatment_mi[0]:11.6f} "
              f"{outcome_mi[0]:11.6f} {estimate:11.6f}    {zeros}")


def demo():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(12000, 7))
    propensity = np.where(x[:, 0] > 0, 0.8, 0.2)
    treatment = rng.random(len(x)) < propensity
    noise = rng.random(len(x)) < 0.2
    linked_outcome = treatment ^ noise
    independent_outcome = rng.random(len(x)) < np.where(x[:, 0] > 0, 0.68, 0.32)
    data = pd.DataFrame(x, columns=DEFAULT_FEATURES)
    data["aspirin"] = treatment.astype(int)
    for outcome, truth in ((independent_outcome, 0.0), (linked_outcome, 0.182453)):
        data["pe"] = outcome.astype(int)
        print(f"Population CMI: {truth:.6f} bits")
        run(data, list(DEFAULT_FEATURES), [3, 5, 10])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?")
    parser.add_argument("--features", nargs="+", default=list(DEFAULT_FEATURES))
    parser.add_argument("--k", nargs="+", type=int, default=[3, 5, 10])
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()
    if args.demo:
        demo()
    elif args.csv and min(args.k) >= 1:
        forbidden = {"aspirin", "pe", "pe_preterm", "ga_delivery"}
        if forbidden.intersection(args.features) or len(set(args.features)) != len(args.features):
            parser.error("Use distinct pre-treatment continuous features.")
        run(pd.read_csv(args.csv), args.features, args.k)
    else:
        parser.error("Provide a CSV with positive k values, or use --demo.")


if __name__ == "__main__":
    main()
