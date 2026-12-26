"""
Gradient Boosted Trees from Scratch: AdaBoost, LogitBoost and XGBoost

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - fit_bins
import numpy as np


def fit_bins(X, max_bins=64):
    """Return a list with one sorted array of cuts per column.

    Cuts are midpoints between distinct values, or distinct quantiles
    when a column has more than max_bins distinct values.
    """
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
    """Return integer codes shaped like X: the number of cuts strictly below each value."""
    codes = np.empty(X.shape, dtype=int)
    for j, cuts in enumerate(edges):
        col_codes = np.searchsorted(cuts, X[:, j], side="left")
        codes[:, j] = col_codes
    
    return codes


def n_bins_of(edges):
    """Return the number of bins: 1 + the length of the longest cut array."""
    return 1 + max(len(e) for e in edges)

# Step 2 - split_gain
import numpy as np


def leaf_weight(G, H, lam=0.0):
    """Return the optimal leaf weight -G / (H + lam) (Murphy, eq. 18.54)."""
    return - G / (H + lam)


def structure_score(G, H, lam=0.0, gamma=0.0):
    """Return the contribution of one leaf to the regularized objective (Murphy, eq. 18.55)."""
    return - 0.5 * G ** 2 / (H + lam) + gamma


def split_gain(GL, HL, GR, HR, lam=0.0, gamma=0.0):
    """Return the reduction in the objective from splitting a node (Murphy, eq. 18.56)."""
    parent_score = structure_score(GL + GR, HL + HR, lam, gamma)
    left_score = structure_score(GL, HL, lam, gamma)
    right_score = structure_score(GR, HR, lam, gamma)
    return parent_score - left_score - right_score

# Step 3 - gradient_histograms
import numpy as np


def gradient_histograms(codes, g, h, n_bins):
    """Return arrays G, H of shape (p, n_bins) with the sums of g and h per feature and bin."""
    n, p = codes.shape
    shifted = codes + np.arange(p) * n_bins
    flat = shifted.ravel()
    weights_g = np.repeat(g, p)
    weights_h = np.repeat(h, p)
    G = np.bincount(flat, weights=weights_g, minlength=p * n_bins).reshape(p, n_bins)
    H = np.bincount(flat, weights=weights_h, minlength=p * n_bins).reshape(p, n_bins)

    return G, H

# Step 4 - best_split
import numpy as np


def best_split(G, H, lam=0.0, gamma=0.0, min_child_weight=1e-3):
    """Return (feature, t, gain) for the best allowed split, or None if there is none.

    Bins 0..t go left. Both children need a total Hessian of at least min_child_weight.
    """
    if G.shape[1] == 1: return None
    G_cum = np.cumsum(G, axis=1)
    H_cum = np.cumsum(H, axis=1)
    GL = G_cum[:, :-1]
    GR = G_cum[:, -1:] - GL
    HL = H_cum[:, :-1]
    HR = H_cum[:, -1:] - HL

    gain = np.full(GL.shape, -np.inf)
    allowed = (HL >= min_child_weight) & (HR >= min_child_weight)
    gain[allowed] = split_gain(GL[allowed], HL[allowed], GR[allowed], HR[allowed], lam, gamma)
    k = np.argmax(gain)
    j, t = np.unravel_index(k, gain.shape)
    best_gain = gain[j, t]
    
    if best_gain <= 1e-12: return None
    return int(j), int(t), float(best_gain)

# Step 5 - tree_predict
import numpy as np


def tree_apply(tree, codes):
    """Return the leaf id reached by each row of codes."""
    node = np.zeros(codes.shape[0], dtype=int)
    
    while True:
        rows = np.flatnonzero(tree["feature"][node] >= 0)
        if len(rows) == 0:
            return node
        current = node[rows]
        features = tree["feature"][current]
        go_left = codes[rows, features] <= tree["bin"][current]
        node[rows] = np.where(go_left, tree["left"][current], tree["right"][current])


def tree_predict(tree, codes):
    """Return the value of the leaf reached by each row of codes."""
    leaves = tree_apply(tree, codes)
    return tree["value"][leaves]

# Step 6 - grow_tree
import numpy as np


def grow_tree(codes, g, h, n_bins, max_depth=3, lam=0.0, gamma=0.0, min_child_weight=1e-3, max_features=None, rng=None):
    """Grow a tree greedily from the gradient statistics and return the dict of arrays
    with keys feature, bin, left, right, value, gain, cover."""
    
    tree = {k: [] for k in ("feature", "bin", "left", "right", "value", "gain", "cover")}
    rows = np.arange(len(g))

    def new_node(rows):
        G = np.sum(g[rows])
        H = np.sum(h[rows])
        value = leaf_weight(G, H, lam)
        tree["feature"].append(-1)
        tree["bin"].append(-1)
        tree["left"].append(-1)
        tree["right"].append(-1)
        tree["value"].append(value)
        tree["gain"].append(0.0)
        tree["cover"].append(H)

        return len(tree["value"]) - 1

    stack = [(new_node(rows), rows, 0)]

    while stack:
        node, rows, depth = stack.pop()

        if depth >= max_depth:
            continue
        
        p = codes.shape[1]
        if max_features is None:
            cols = np.arange(p)
        else:
            cols = rng.choice(p, size=max_features, replace=False)

        G, H = gradient_histograms(codes[np.ix_(rows, cols)], g[rows], h[rows], n_bins)

        split = best_split(G, H, lam, gamma, min_child_weight)
        if split is None:
            continue
        j, t, gain = split
        f = cols[j]

        mask = codes[rows, f] <= t
        left_rows = rows[mask]
        right_rows = rows[~mask]

        left_id = new_node(left_rows)
        right_id = new_node(right_rows)

        tree["feature"][node] = f
        tree["bin"][node] = t
        tree["left"][node] = left_id
        tree["right"][node] = right_id
        tree["gain"][node] = gain

        stack.append((left_id, left_rows, depth + 1))
        stack.append((right_id, right_rows, depth + 1))

    return {k: np.array(v) for k, v in tree.items()}

# Step 7 - prune_tree
import numpy as np


def prune_tree(tree, gamma):
    """Collapse, bottom-up, every internal node whose children are both leaves and whose
    gain is below gamma. Return a new tree holding only the reachable nodes."""
    
    collapsed = set()
    order = []
    new_id = {}
    new_tree = {}

    def ends_as_leaf(i):
        if tree["feature"][i] < 0:
            return True
        
        left_leaf = ends_as_leaf(tree["left"][i])
        right_leaf = ends_as_leaf(tree["right"][i])

        if left_leaf and right_leaf and tree["gain"][i] < gamma:
            collapsed.add(i)
            return True
        return False

    def collect(i):
        order.append(i)
        if tree["feature"][i] >= 0 and i not in collapsed:
            collect(tree["left"][i])
            collect(tree["right"][i])

    ends_as_leaf(0)
    collect(0)
    
    new_id = {old: new for new, old in enumerate(order)}
    new_tree = {key: values[order] for key, values in tree.items()}

    for new, old in enumerate(order):
        if old in collapsed:
            new_tree["feature"][new] = -1
            new_tree["bin"][new] = -1
            new_tree["left"][new] = -1
            new_tree["right"][new] = -1
            new_tree["gain"][new] = 0
        elif tree["feature"][old] >= 0:
            new_tree["left"][new] = new_id[tree["left"][old]]
            new_tree["right"][new] = new_id[tree["right"][old]]

    return new_tree

# Step 8 - additive_predict
import numpy as np


def additive_predict(model, X, n_trees=None):
    """Return f0 + the sum of scale[m] * F_m(X) over the first n_trees trees."""
    codes = apply_bins(X, model["edges"])
    pred = np.full(X.shape[0], float(model["f0"]))

    for tree, scale in zip(model["trees"][:n_trees], model["scale"][:n_trees]):
        pred += scale * tree_predict(tree, codes)
    return pred 


def staged_predict(model, X):
    """Return an (M + 1, n) array whose row m is the prediction after m trees."""
    codes = apply_bins(X, model["edges"])
    stages = np.full((len(model["trees"]) + 1, X.shape[0]), float(model["f0"]))

    for m, (tree, scale) in enumerate(zip(model["trees"], model["scale"]), start=1):
        stages[m] = scale * tree_predict(tree, codes) + stages[m-1]
    return stages

