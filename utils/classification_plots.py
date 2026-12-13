import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LinearSegmentedColormap, BoundaryNorm

DEFAULT_CLASS_COLORS = ["red", "blue", "orange", "green", "brown", "black"]

def plot_decision_boundaries(
    models,
    X_train,
    y_train,
    X_test,
    y_test,
    kernel_fn=None,
    K_train=None,
    K_test=None,
    feature_axes=(0, 2),
    feature_names=("X (spiral)", "Y (width)", "Z (spiral)"),
    class_colors=DEFAULT_CLASS_COLORS,
    grid_res=45,
    pad=0.2,
    suptitle=None,
    save_path=None,
):
    ax_x, ax_y = feature_axes
    n_dims = X_train.shape[1]
    classes = np.unique(np.concatenate([y_train, y_test]))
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

    # Compute kernel matrix on the grid via the injected callback (zero Qiskit dependency)
    K_grid = None
    if any(is_precomputed for _, _, is_precomputed in models):
        if kernel_fn is None:
            raise ValueError("`kernel_fn` must be provided when using a precomputed-kernel model.")
        K_grid = kernel_fn(grid_full)
        if K_train is None:
            K_train = kernel_fn(X_train)
        if K_test is None:
            K_test = kernel_fn(X_test)

    fig, axes = plt.subplots(
        1, len(models), figsize=(5 * len(models), 4.6), dpi=180, sharex=True, sharey=True
    )
    if len(models) == 1:
        axes = [axes]

    for ax, (title, clf, is_precomputed) in zip(axes, models):
        Z_input = K_grid if is_precomputed else grid_full
        train_acc = clf.score(K_train if is_precomputed else X_train, y_train)
        test_acc = clf.score(K_test if is_precomputed else X_test, y_test)

        if n_cls == 2:
            Z = clf.decision_function(Z_input).reshape(xx.shape)
            lim = max(np.abs(Z).max(), 1e-6)
            levels = np.linspace(-lim, lim, 21)

            ax.contourf(
                xx, yy, Z, levels=levels, cmap=binary_cmap,
                vmin=-lim, vmax=lim, alpha=0.45,
            )
            ax.contour(xx, yy, Z, levels=[0], colors="#111111", linewidths=2.0)
        else:
            scores = clf.decision_function(Z_input)
            sorted_scores = np.sort(scores, axis=1)
            max_margin = max((sorted_scores[:, -1] - sorted_scores[:, -2]).max(), 1e-6)
            levels = np.linspace(0.0, max_margin, 10)

            for c in range(n_cls):
                other_max = np.max(np.delete(scores, c, axis=1), axis=1)
                M_c = (scores[:, c] - other_max).reshape(xx.shape)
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
            X_train[:, ax_x], X_train[:, ax_y], c=y_train,
            cmap=point_cmap, norm=point_norm,
            edgecolors="#222222", s=45, label="Train",
        )
        ax.scatter(
            X_test[:, ax_x], X_test[:, ax_y], c=y_test,
            cmap=point_cmap, norm=point_norm,
            marker="s", edgecolors="#000000", linewidths=1.2, s=55, label="Test",
        )

        ax.set_title(
            f"{title}\nTrain: {train_acc:.1%} | Test: {test_acc:.1%}",
            fontsize=12, fontweight="bold",
        )
        ax.set_xlabel(feature_names[ax_x])

    axes[0].set_ylabel(feature_names[ax_y])
    axes[-1].legend(loc="lower right", frameon=True, fontsize=9)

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