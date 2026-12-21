"""
Gradient Boosted Trees from Scratch: AdaBoost, LogitBoost and XGBoost

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - fit_bins
import numpy as np


def fit_bins(X, max_bins=64):
    # TODO: Return a list with one sorted array of cuts per column (midpoints between
    #       distinct values, or distinct quantiles when there are more than max_bins values).
    edges = []
    for j in range(X.shape[1]):
        col = X[:, j]
        unique_values = np.unique(col)
        if len(unique_values) <= max_bins:
            cuts = (unique_values[:-1] + unique_values[1:]) * 0.5
        else:
            levels = np.linspace(0, 1, max_bins + 1)[1: -1]
            cuts = np.quantile(col, levels)
            cuts = np.unique(cuts)
            cuts = cuts[cuts < max(col)]
        edges.append(cuts)

    return edges


def apply_bins(X, edges):
    # TODO: Return integer codes shaped like X: the number of cuts strictly below each value.
    codes = np.empty(X.shape, dtype=int)
    for j, cuts in enumerate(edges):
        col_codes = np.searchsorted(cuts, X[:, j], side="left")
        codes[:, j] = col_codes
    
    return codes


def n_bins_of(edges):
    # TODO: Return 1 + the length of the longest cut array.
    return 1 + max(len(e) for e in edges)

# Step 2 - split_gain
import numpy as np


def leaf_weight(G, H, lam=0.0):
    # TODO: eq 18.54
    return - G / (H + lam)


def structure_score(G, H, lam=0.0, gamma=0.0):
    # TODO: one leaf's term of eq 18.55
    return - 0.5 * G ** 2 / (H + lam) + gamma


def split_gain(GL, HL, GR, HR, lam=0.0, gamma=0.0):
    # TODO: eq 18.56
    parent_score = structure_score(GL + GR, HL + HR, lam, gamma)
    left_score = structure_score(GL, HL, lam, gamma)
    right_score = structure_score(GR, HR, lam, gamma)
    return parent_score - left_score - right_score

# Step 3 - gradient_histograms
import numpy as np


def gradient_histograms(codes, g, h, n_bins):
    # TODO: Return float arrays G, H of shape (p, n_bins) with the sums of g and h per feature and bin.
    n, p = codes.shape
    shifted = codes + np.arange(p) * n_bins
    flat = shifted.ravel()
    weights_g = np.repeat(g, p)
    weights_h = np.repeat(h, p)
    G = np.bincount(flat, weights=weights_g, minlength=p * n_bins).reshape(p, n_bins)
    H = np.bincount(flat, weights=weights_h, minlength=p * n_bins).reshape(p, n_bins)

    return G, H

