import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap, LinearSegmentedColormap, BoundaryNorm
from scipy.ndimage import gaussian_filter

DEFAULT_CLASS_COLORS = ["red", "blue", "orange", "green", "brown", "black"]


def _to_1d_labels(y, classes=None):
    arr = np.asarray(y)
    if arr.ndim == 2 and arr.shape[1] > 1:
        idx = np.argmax(arr, axis=1)
        return classes[idx] if classes is not None else idx
    return arr.ravel()


def _compute_accuracy(clf, X, y, classes):
    y_true_idx = np.searchsorted(classes, _to_1d_labels(y, classes))
    if hasattr(clf, "predict"):
        y_pred_idx = np.searchsorted(classes, _to_1d_labels(clf.predict(X), classes))
        return float(np.mean(y_pred_idx == y_true_idx))
    return float(clf.score(X, y))


def _get_continuous_scores(clf, X, classes):
    n_cls = len(classes)

    # Prefer continuous expectation values for 1D-output Qiskit QNNs when available
    if n_cls == 2 and hasattr(clf, "neural_network") and hasattr(clf, "weights"):
        nn_out = np.asarray(clf.neural_network.forward(X, clf.weights), dtype=float)
        if nn_out.ndim == 1 or (nn_out.ndim == 2 and nn_out.shape[1] == 1):
            return nn_out.ravel()

    if hasattr(clf, "decision_function"):
        scores = np.asarray(clf.decision_function(X), dtype=float)
        if n_cls == 2:
            if scores.ndim == 2 and scores.shape[1] == 1:
                return scores[:, 0].ravel()
            return scores.ravel()
        if scores.ndim == 1 or (scores.ndim == 2 and scores.shape[1] == 1):
            margin = scores.ravel()
            return np.column_stack([-margin, margin])
        return scores

    if hasattr(clf, "predict_proba"):
        proba = np.asarray(clf.predict_proba(X), dtype=float)
        if proba.ndim == 1:
            proba = np.column_stack([1.0 - proba, proba])
        elif proba.ndim == 2 and proba.shape[1] == 1:
            p1 = np.clip(proba[:, 0], 0.0, 1.0)
            proba = np.column_stack([1.0 - p1, p1])

        if n_cls == 2:
            return (proba[:, 1] - proba[:, 0]).ravel()
        return np.log(np.clip(proba, 1e-12, 1.0))

    if hasattr(clf, "predict"):
        preds = _to_1d_labels(clf.predict(X), classes)
        pred_idx = np.searchsorted(classes, preds)
        if n_cls == 2:
            return np.where(pred_idx == 1, 1.0, -1.0)
        one_hot = np.zeros((len(pred_idx), n_cls), dtype=float)
        one_hot[np.arange(len(pred_idx)), pred_idx] = 1.0
        return one_hot

    raise AttributeError(
        f"Model {type(clf).__name__} must implement decision_function, predict_proba, or predict."
    )


def plot_decision_boundaries(
    models,
    X_train,
    y_train,
    X_test,
    y_test,
    kernel_fn=None,
    K_train=None,
    K_test=None,
    feature_axes=(0, 1),
    feature_names=("X1", "X2", "X3", "X4"),
    class_colors=DEFAULT_CLASS_COLORS,
    grid_res=45,
    pad=0.2,
    smooth_sigma=0.0,
    suptitle=None,
    save_path=None,
):
    ax_x, ax_y = feature_axes
    X_train = np.asarray(X_train)
    X_test = np.asarray(X_test)
    n_dims = X_train.shape[1]

    y_train_1d = _to_1d_labels(y_train)
    y_test_1d = _to_1d_labels(y_test)
    classes = np.unique(np.concatenate([y_train_1d, y_test_1d]))
    y_train_idx = np.searchsorted(classes, y_train_1d)
    y_test_idx = np.searchsorted(classes, y_test_1d)

    n_cls = len(classes)
    active_colors = class_colors[:n_cls]

    point_cmap = ListedColormap(active_colors)
    point_norm = BoundaryNorm(np.arange(n_cls + 1) - 0.5, n_cls)
    binary_cmap = (
        LinearSegmentedColormap.from_list(
            "binary_match", [active_colors[0], "white", active_colors[1]]
        )
        if n_cls == 2
        else None
    )

    X_all = np.vstack([X_train, X_test])
    xx, yy = np.meshgrid(
        np.linspace(X_all[:, ax_x].min() - pad, X_all[:, ax_x].max() + pad, grid_res),
        np.linspace(X_all[:, ax_y].min() - pad, X_all[:, ax_y].max() + pad, grid_res),
    )

    grid_full = np.tile(np.median(X_train, axis=0), (xx.size, 1))
    grid_full[:, ax_x] = xx.ravel()
    grid_full[:, ax_y] = yy.ravel()

    normalized_models = [
        item if len(item) == 3 else (item[0], item[1], False) for item in models
    ]

    K_grid = None
    if any(is_precomputed for _, _, is_precomputed in normalized_models):
        if kernel_fn is None:
            raise ValueError("`kernel_fn` must be provided when using a precomputed-kernel model.")
        K_grid = kernel_fn(grid_full)
        if K_train is None:
            K_train = kernel_fn(X_train)
        if K_test is None:
            K_test = kernel_fn(X_test)

    fig, axes = plt.subplots(
        1, len(normalized_models), figsize=(5 * len(normalized_models), 4.6), dpi=180, sharex=True, sharey=True
    )
    if len(normalized_models) == 1:
        axes = [axes]

    for ax, (title, clf, is_precomputed) in zip(axes, normalized_models):
        Z_input = K_grid if is_precomputed else grid_full
        train_eval_X = K_train if is_precomputed else X_train
        test_eval_X = K_test if is_precomputed else X_test

        train_acc = _compute_accuracy(clf, train_eval_X, y_train, classes)
        test_acc = _compute_accuracy(clf, test_eval_X, y_test, classes)

        if n_cls == 2:
            Z = _get_continuous_scores(clf, Z_input, classes).reshape(xx.shape)
            if smooth_sigma > 0:
                Z = gaussian_filter(Z, sigma=smooth_sigma)

            lim = max(float(np.abs(Z).max()), 1e-6)
            levels = np.linspace(-lim, lim, 21)

            ax.contourf(
                xx, yy, Z, levels=levels, cmap=binary_cmap,
                vmin=-lim, vmax=lim, alpha=0.45,
            )
            ax.contour(xx, yy, Z, levels=[0], colors="#111111", linewidths=2.0)
        else:
            scores = _get_continuous_scores(clf, Z_input, classes)
            sorted_scores = np.sort(scores, axis=1)
            max_margin = max(float((sorted_scores[:, -1] - sorted_scores[:, -2]).max()), 1e-6)
            levels = np.linspace(0.0, max_margin, 10)

            for c in range(n_cls):
                other_max = np.max(np.delete(scores, c, axis=1), axis=1)
                M_c = (scores[:, c] - other_max).reshape(xx.shape)
                if smooth_sigma > 0:
                    M_c = gaussian_filter(M_c, sigma=smooth_sigma)
                if M_c.max() <= 0:
                    continue

                cls_cmap = LinearSegmentedColormap.from_list(
                    f"cls_{c}", ["white", active_colors[c]]
                )
                ax.contourf(xx, yy, M_c, levels=levels, cmap=cls_cmap, alpha=0.55)
                ax.contour(
                    xx, yy, M_c, levels=levels[1:],
                    colors=active_colors[c], linewidths=0.5, alpha=0.45,
                )
                ax.contour(xx, yy, M_c, levels=[0.0], colors="#111111", linewidths=1.0)

        ax.scatter(
            X_train[:, ax_x], X_train[:, ax_y], c=y_train_idx,
            cmap=point_cmap, norm=point_norm,
            edgecolors="#222222", s=45, label="Train",
        )
        ax.scatter(
            X_test[:, ax_x], X_test[:, ax_y], c=y_test_idx,
            cmap=point_cmap, norm=point_norm,
            marker="s", edgecolors="#000000", linewidths=1.2, s=55, label="Test",
        )

        ax.set_title(
            f"{title}\nTrain: {train_acc:.1%} | Test: {test_acc:.1%}",
            fontsize=12, fontweight="bold",
        )
        ax.set_xlabel(feature_names[ax_x])

    axes[0].set_ylabel(feature_names[ax_y])
    #axes[-1].legend(loc="lower right", frameon=True, fontsize=9)
    legend_handles = [
        Line2D(
            [0], [0],
            marker="o", color="none", label="Train",
            markerfacecolor="white", markeredgecolor="#222222", markersize=7,
        ),
        Line2D(
            [0], [0],
            marker="s", color="none", label="Test",
            markerfacecolor="white", markeredgecolor="#000000", markeredgewidth=1.2, markersize=8,
        ),
    ]
    axes[-1].legend(handles=legend_handles, loc="lower right", frameon=True, fontsize=9)

    if suptitle is None:
        slice_note = (
            f"2D slice ({feature_names[ax_x]} vs {feature_names[ax_y]}, others at median)"
            if n_dims > 2 else ""
        )
        suptitle = f"Decision Boundaries (n={n_dims}, cl={n_cls})\n{slice_note}"

    fig.suptitle(suptitle, fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()