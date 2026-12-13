"""
pca_classification_plots.py
---------------------------
A self-contained utility library for visualizing decision boundaries of high-dimensional
classifiers (including Qiskit/PennyLane quantum models and scikit-learn estimators)
projected onto any pair of Principal Components.
"""

from itertools import combinations
from typing import Callable, Optional, Sequence, Tuple, Union
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.colors import BoundaryNorm, Colormap, ListedColormap
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def _resolve_colormap(
    cmap: Union[str, Colormap, Sequence[str]],
    n_classes: Optional[int] = None,
) -> Colormap:
    """
    Converts a string name, Colormap, or list/tuple of colors into a valid Matplotlib Colormap.
    """
    if isinstance(cmap, (list, tuple)):
        return ListedColormap(cmap)
    if isinstance(cmap, str):
        base_cmap = plt.get_cmap(cmap)
        if n_classes is not None and isinstance(base_cmap, ListedColormap):
            return ListedColormap(base_cmap.colors[:n_classes])
        return base_cmap
    if isinstance(cmap, Colormap):
        return cmap
    raise TypeError(f"Unsupported colormap type: {type(cmap)}")


def _predict_grid(
    model: Union[object, Callable],
    grid_points: np.ndarray,
    use_proba: bool = False,
) -> np.ndarray:
    """
    Safely queries a scikit-learn, Qiskit VQC/NeuralNetworkClassifier, or custom callable
    over a 2D array of grid points.
    """
    if use_proba and hasattr(model, "predict_proba"):
        probs = model.predict_proba(grid_points)
        if probs.ndim == 2 and probs.shape[1] == 2:
            return probs[:, 1]
        return np.max(probs, axis=1)

    if hasattr(model, "predict"):
        preds = model.predict(grid_points)
    elif callable(model):
        preds = model(grid_points)
    else:
        raise TypeError("Model must implement `.predict()`, `.predict_proba()`, or be callable.")

    preds = np.asarray(preds)
    # Handle one-hot or multi-output QNN arrays if returned
    if preds.ndim == 2 and preds.shape[1] > 1:
        return np.argmax(preds, axis=1)
    return preds.ravel()


def plot_pca_decision_boundaries(
    model: Union[object, Callable],
    X: np.ndarray,
    y: np.ndarray,
    feature_axes: Tuple[int, int] = (0, 1),
    feature_names: Optional[Sequence[str]] = None,
    pca: Optional[PCA] = None,
    standardize: bool = False,
    grid_resolution: int = 100,
    padding: float = 0.5,
    use_proba: bool = False,
    show_explained_variance: bool = True,
    cmap_background: Union[str, Colormap, Sequence[str]] = "RdBu",
    cmap_points: Union[str, Colormap, Sequence[str]] = "RdBu",
    alpha_background: float = 0.35,
    point_size: int = 45,
    class_labels: Optional[Sequence[str]] = None,
    title: Optional[str] = None,
    ax: Optional[Axes] = None,
    figsize: Tuple[float, float] = (8, 6),
    colorbar: bool = True,
) -> Tuple[Figure, Axes, PCA]:
    """
    Projects data into PCA space, builds a 2D meshgrid along `feature_axes` (holding
    non-selected PCs at 0, which corresponds to the dataset mean), inverse-transforms
    the grid back to the original feature space, and plots the model's decision boundaries.
    """
    X = np.asarray(X)
    y = np.asarray(y).ravel()
    n_samples, n_features = X.shape

    ax_x, ax_y = feature_axes
    if max(ax_x, ax_y) >= n_features or min(ax_x, ax_y) < 0:
        raise ValueError(
            f"feature_axes {feature_axes} out of bounds for dataset with {n_features} features."
        )

    # 1. Optional standardization before PCA
    scaler = None
    X_for_pca = X
    if standardize:
        scaler = StandardScaler()
        X_for_pca = scaler.fit_transform(X)

    # 2. Fit or transform using PCA
    if pca is None:
        pca = PCA(n_components=n_features)
        X_pca = pca.fit_transform(X_for_pca)
    else:
        X_pca = pca.transform(X_for_pca)

    n_components = X_pca.shape[1]
    if feature_names is None:
        feature_names = [f"PC{i + 1}" for i in range(n_components)]
    elif len(feature_names) <= max(ax_x, ax_y):
        raise ValueError("`feature_names` must cover all indices specified in `feature_axes`.")

    # 3. Build 2D meshgrid along the chosen PCs
    x_min, x_max = X_pca[:, ax_x].min() - padding, X_pca[:, ax_x].max() + padding
    y_min, y_max = X_pca[:, ax_y].min() - padding, X_pca[:, ax_y].max() + padding

    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, grid_resolution),
        np.linspace(y_min, y_max, grid_resolution),
    )

    # Non-selected PCs default to 0.0 (the mean of the centered data)
    grid_pca = np.zeros((xx.size, n_components))
    grid_pca[:, ax_x] = xx.ravel()
    grid_pca[:, ax_y] = yy.ravel()

    # 4. Inverse-transform back to original model input space
    grid_original = pca.inverse_transform(grid_pca)
    if scaler is not None:
        grid_original = scaler.inverse_transform(grid_original)

    # 5. Query model predictions
    Z = _predict_grid(model, grid_original, use_proba=use_proba)
    Z = Z.reshape(xx.shape)

    # 6. Prepare figure and colormaps
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    unique_labels = np.sort(np.unique(y))
    n_classes = len(unique_labels)

    resolved_bg_cmap = _resolve_colormap(cmap_background, n_classes=n_classes)
    resolved_pt_cmap = _resolve_colormap(cmap_points, n_classes=n_classes)

    if use_proba:
        contour = ax.contourf(
            xx, yy, Z, levels=25, cmap=resolved_bg_cmap, alpha=alpha_background, vmin=0, vmax=1
        )
        ax.contour(xx, yy, Z, levels=[0.5], colors="k", linestyles="--", linewidths=1.2)
        if colorbar:
            cbar = fig.colorbar(contour, ax=ax)
            cbar.set_label("Predicted Probability (Class 1)")

        pt_midpoints = (unique_labels[:-1] + unique_labels[1:]) / 2.0
        pt_levels = np.concatenate([
            [unique_labels[0] - 0.5],
            pt_midpoints,
            [unique_labels[-1] + 0.5],
        ])
        pt_norm = BoundaryNorm(pt_levels, ncolors=resolved_pt_cmap.N, clip=True)

        scatter = ax.scatter(
            X_pca[:, ax_x],
            X_pca[:, ax_y],
            c=y,
            cmap=resolved_pt_cmap,
            norm=pt_norm,
            s=point_size,
            edgecolors="k",
            linewidths=0.8,
            zorder=3,
        )
    else:
        all_classes = np.sort(np.unique(np.concatenate([y, Z.ravel()])))
        midpoints = (all_classes[:-1] + all_classes[1:]) / 2.0
        levels = np.concatenate([
            [all_classes[0] - 0.5],
            midpoints,
            [all_classes[-1] + 0.5],
        ])

        bg_norm = BoundaryNorm(levels, ncolors=resolved_bg_cmap.N, clip=True)
        pt_norm = BoundaryNorm(levels, ncolors=resolved_pt_cmap.N, clip=True)

        ax.contourf(
            xx, yy, Z, levels=levels, cmap=resolved_bg_cmap, norm=bg_norm, alpha=alpha_background
        )
        ax.contour(
            xx, yy, Z, levels=midpoints, colors="k", linestyles="-", linewidths=0.8, alpha=0.6
        )

        scatter = ax.scatter(
            X_pca[:, ax_x],
            X_pca[:, ax_y],
            c=y,
            cmap=resolved_pt_cmap,
            norm=pt_norm,
            s=point_size,
            edgecolors="k",
            linewidths=0.8,
            zorder=3,
        )

    # Build legend for discrete classes
    handles, _ = scatter.legend_elements()
    legend_texts = (
        list(class_labels)
        if class_labels is not None
        else [f"Class {lbl}" for lbl in unique_labels]
    )
    ax.legend(handles, legend_texts, title="Classes", loc="best")

    # Axis labels with optional explained variance
    x_label = feature_names[ax_x]
    y_label = feature_names[ax_y]
    if show_explained_variance and hasattr(pca, "explained_variance_ratio_"):
        var_x = pca.explained_variance_ratio_[ax_x] * 100
        var_y = pca.explained_variance_ratio_[ax_y] * 100
        x_label += f" ({var_x:.1f}% var)"
        y_label += f" ({var_y:.1f}% var)"

    ax.set_xlabel(x_label, fontsize=11)
    ax.set_ylabel(y_label, fontsize=11)
    ax.set_title(
        title or f"Decision Boundaries ({feature_names[ax_x]} vs. {feature_names[ax_y]})",
        fontsize=13,
        pad=10,
    )
    ax.grid(True, linestyle=":", alpha=0.4)

    return fig, ax, pca


def plot_all_pca_pairs(
    model: Union[object, Callable],
    X: np.ndarray,
    y: np.ndarray,
    n_components_to_plot: int = 3,
    pairs: Optional[Sequence[Tuple[int, int]]] = None,
    feature_names: Optional[Sequence[str]] = None,
    suptitle = None,
    ncols: int = 3,
    figsize_per_plot: Tuple[float, float] = (5.5, 4.5),
    **kwargs,
) -> Tuple[Figure, np.ndarray, PCA]:
    """
    Convenience wrapper that plots decision boundaries for all pairwise combinations
    of the top `n_components_to_plot` principal components using a single fitted PCA.
    """
    if pairs is None:
        pairs = list(combinations(range(n_components_to_plot), 2))
    n_plots = len(pairs)
    nrows = int(np.ceil(n_plots / ncols))

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(figsize_per_plot[0] * ncols, figsize_per_plot[1] * nrows),
        squeeze=False,
    )
    axes_flat = axes.ravel()

    fitted_pca = kwargs.pop("pca", None)
    for idx, pair in enumerate(pairs):
        _, _, fitted_pca = plot_pca_decision_boundaries(
            model=model,
            X=X,
            y=y,
            feature_axes=pair,
            feature_names=feature_names,
            pca=fitted_pca,
            ax=axes_flat[idx],
            **kwargs,
        )

    # Hide unused subplots
    for idx in range(n_plots, len(axes_flat)):
        axes_flat[idx].set_visible(False)

    # Add suptitle
    fig.canvas.draw()
    visible_axes = [ax for ax in axes_flat if ax.get_visible()]
    left = min(ax.get_position().x0 for ax in visible_axes)
    right = max(ax.get_position().x1 for ax in visible_axes)
    mid = (left + right) / 2

    if suptitle is None:
        suptitle = f"Decision Boundaries"
    fig.suptitle(suptitle, fontsize=14, fontweight="bold", y=1.0, x=mid)
    
    plt.tight_layout()
    return fig, axes, fitted_pca
