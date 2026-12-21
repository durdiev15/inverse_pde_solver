"""Publication-quality plotting utilities with multi-format saving for invheat."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union
import numpy as np

from .solver import InverseResult

PathLike = Union[str, Path]
SaveTarget = Optional[Union[PathLike, Sequence[PathLike]]]
Exact1D = Optional[Union[float, int, np.ndarray, Any]]

# Colorblind-safe Okabe-Ito academic palette
PUB_COLORS = [
    "#0072B2",  # blue
    "#D55E00",  # vermilion / red-orange
    "#009E73",  # bluish green
    "#CC79A7",  # reddish purple
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
]
PUB_MARKERS = ["o", "s", "^", "D", "v", "P"]


def _import_plt():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required for invheat.plotting. Install it via: pip install matplotlib"
        ) from exc
    return plt


@contextmanager
def publication_style(
    font_size: float = 22.0,
    serif: bool = True,
    use_tex: bool = False,
    legend_frame: bool = False,
):
    """Context manager applying clean journal-ready Matplotlib typography and axes styling."""
    plt = _import_plt()
    rc: Dict[str, Any] = {
        "font.size": font_size,
        "axes.titlesize": max(11.0, font_size - 2.0),
        "axes.labelsize": font_size,
        "xtick.labelsize": font_size,
        "ytick.labelsize": font_size,
        "legend.fontsize": max(9.5, font_size - 7.0),
        "axes.linewidth": 1.0,
        "grid.linewidth": 0.6,
        "grid.linestyle": "--",
        "grid.alpha": 0.30,
        "lines.linewidth": 2.2,
        "lines.markersize": 5.5,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 5.0,
        "ytick.major.size": 5.0,
        "legend.frameon": bool(legend_frame),
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#cccccc",
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "text.usetex": bool(use_tex),
    }
    if serif:
        rc.update(
            {
                "font.family": "serif",
                "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
                "mathtext.fontset": "stix",
            }
        )
    with plt.rc_context(rc):
        yield plt


def _save_and_finalize(
    plt,
    fig,
    save_path: SaveTarget = None,
    formats: Optional[Sequence[str]] = None,
    dpi: int = 300,
    transparent: bool = False,
    pad_inches: float = 0.04,
    show: bool = False,
    close: bool = False,
) -> List[Path]:
    """Save a figure to one or more vector/raster paths and optionally show/close it."""
    saved: List[Path] = []
    if save_path is not None:
        targets: List[Path] = []
        if isinstance(save_path, (list, tuple)):
            targets = [Path(p) for p in save_path]
        else:
            p = Path(save_path)
            if formats is not None:
                stem = p.with_suffix("") if p.suffix else p
                targets = [stem.with_suffix(f".{ext.lstrip('.')}") for ext in formats]
            elif p.suffix:
                targets = [p]
            else:
                targets = [p.with_suffix(".pdf"), p.with_suffix(".png")]

        for target in targets:
            target.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(
                target,
                dpi=dpi,
                bbox_inches="tight",
                pad_inches=pad_inches,
                transparent=transparent,
            )
            saved.append(target)

    fig.saved_paths = saved  # type: ignore[attr-defined]
    if show:
        plt.show()
    if close:
        plt.close(fig)
    return saved


def _eval_1d_exact(exact: Exact1D, grid: np.ndarray) -> Optional[np.ndarray]:
    if exact is None:
        return None
    if callable(exact):
        arr = np.asarray(exact(grid), dtype=float)
        return np.full_like(grid, float(arr)) if arr.shape == () else arr
    if np.ndim(exact) == 0:
        return np.full_like(grid, float(exact), dtype=float)
    arr = np.asarray(exact, dtype=float)
    if arr.shape != grid.shape:
        raise ValueError(f"Expected exact array of shape {grid.shape}, got {arr.shape}.")
    return arr


def _resolve_var(result: InverseResult, var: str) -> Tuple[np.ndarray, np.ndarray, str, str]:
    choice = var.strip().lower()
    if choice == "auto":
        if result.qx is not None:
            choice = "qx"
        elif np.ptp(result.f) > 1e-12 and np.ptp(result.q) <= 1e-12:
            choice = "f"
        else:
            choice = "q"

    if choice == "qx":
        if result.qx is None:
            raise ValueError("result.qx is None; run prob.solve_qx(...) or choose var='q'/'f'.")
        return result.x, result.qx, r"$x$", r"$q(x)$"
    if choice == "f":
        return result.t, result.f, r"$t$", r"$f(t)$"
    if choice == "q":
        return result.t, result.q, r"$t$", r"$q(t)$"
    raise ValueError(f"Unknown variable '{var}'. Choose 'auto', 'q', 'f', or 'qx'.")


def _compute_errors(num: np.ndarray, ref: np.ndarray) -> Tuple[float, float]:
    diff = num - ref
    max_err = float(np.max(np.abs(diff)))
    denom = float(np.linalg.norm(ref))
    rel_l2 = float(np.linalg.norm(diff)) / denom if denom > 1e-15 else float(np.sqrt(np.mean(diff**2)))
    return rel_l2, max_err


def _annotate_metrics(ax, rel_l2: float, max_err: float, loc: str = "lower right", font_size: float = 14.0) -> None:
    text = f"$L^2$: {rel_l2:.2e}\nMax: {max_err:.2e}"
    pos = {
        "upper left": (0.04, 0.95, "left", "top"),
        "upper right": (0.96, 0.95, "right", "top"),
        "lower left": (0.04, 0.05, "left", "bottom"),
        "lower right": (0.96, 0.05, "right", "bottom"),
    }.get(loc, (0.96, 0.05, "right", "bottom"))
    ax.text(
        pos[0],
        pos[1],
        text,
        transform=ax.transAxes,
        ha=pos[2],
        va=pos[3],
        fontsize=font_size,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.92},
    )


def _draw_coefficient_ax(
    ax,
    grid: np.ndarray,
    num: np.ndarray,
    exact_arr: Optional[np.ndarray],
    xlabel: str,
    ylabel: str,
    title: Optional[str],
    num_label: str,
    exact_label: str,
    markevery: Optional[int],
    show_metrics: bool,
    metrics_loc: str,
) -> None:
    stride = markevery if markevery is not None else max(1, len(grid) // 22)
    if exact_arr is not None:
        ax.plot(grid, exact_arr, color="#000000", linewidth=2.1, label=exact_label, zorder=2)
    ax.plot(
        grid,
        num,
        color=PUB_COLORS[1],
        linestyle="--" if exact_arr is not None else "-",
        marker="o",
        markevery=stride,
        markersize=4.8,
        markerfacecolor="white",
        markeredgewidth=1.4,
        linewidth=1.6,
        label=num_label,
        zorder=3,
    )
    if exact_arr is not None and show_metrics:
        rel_l2, max_err = _compute_errors(num, exact_arr)
        _annotate_metrics(ax, rel_l2, max_err, loc=metrics_loc)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, pad=8)
    ax.grid(True)
    ax.legend(loc="best", frameon=False)


def plot_coefficient(
    result: InverseResult,
    exact: Exact1D = None,
    var: str = "auto",
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    title: Optional[str] = None,
    num_label: str = "Recovered",
    exact_label: str = "Exact",
    markevery: Optional[int] = None,
    show_metrics: bool = True,
    metrics_loc: str = "lower right",
    figsize: Tuple[float, float] = (6.6, 4.6),
    font_size: float = 22.0,
    use_tex: bool = False,
    save_path: SaveTarget = None,
    formats: Optional[Sequence[str]] = None,
    dpi: int = 300,
    transparent: bool = False,
    show: bool = False,
    close: bool = False,
):
    """Plot a single recovered 1D coefficient q(t), f(t), or q(x) against an optional exact curve."""
    grid, num, def_x, def_y = _resolve_var(result, var)
    exact_arr = _eval_1d_exact(exact, grid)

    with publication_style(font_size=font_size, use_tex=use_tex) as plt:
        fig, ax = plt.subplots(figsize=figsize)
        _draw_coefficient_ax(
            ax=ax,
            grid=grid,
            num=num,
            exact_arr=exact_arr,
            xlabel=xlabel or def_x,
            ylabel=ylabel or def_y,
            title=title,
            num_label=num_label,
            exact_label=exact_label,
            markevery=markevery,
            show_metrics=show_metrics,
            metrics_loc=metrics_loc,
        )
        fig.tight_layout()
        _save_and_finalize(
            plt, fig, save_path=save_path, formats=formats, dpi=dpi,
            transparent=transparent, show=show, close=close,
        )
    return fig, ax


def plot_comparison(
    grid: np.ndarray,
    curves: Sequence[Tuple[str, np.ndarray]],
    exact: Exact1D = None,
    exact_label: str = "Exact",
    xlabel: str = r"$t$",
    ylabel: str = r"$q(t)$",
    title: Optional[str] = None,
    markevery: Optional[int] = None,
    figsize: Tuple[float, float] = (6.8, 4.7),
    font_size: float = 22.0,
    use_tex: bool = False,
    save_path: SaveTarget = None,
    formats: Optional[Sequence[str]] = None,
    dpi: int = 300,
    transparent: bool = False,
    show: bool = False,
    close: bool = False,
):
    """Plot multiple numerical curves (e.g., regularization levels or memory kernels) on one axes."""
    exact_arr = _eval_1d_exact(exact, grid)
    stride = markevery if markevery is not None else max(1, len(grid) // 18)
    linestyles = ["--", "-.", ":", (0, (5, 1.5))]

    with publication_style(font_size=font_size, use_tex=use_tex) as plt:
        fig, ax = plt.subplots(figsize=figsize)
        if exact_arr is not None:
            ax.plot(grid, exact_arr, color="#000000", linewidth=2.2, label=exact_label, zorder=2)

        for idx, (label, vals) in enumerate(curves):
            color = PUB_COLORS[idx % len(PUB_COLORS)]
            marker = PUB_MARKERS[idx % len(PUB_MARKERS)]
            ls = linestyles[idx % len(linestyles)]
            ax.plot(
                grid,
                vals,
                color=color,
                linestyle=ls,
                marker=marker,
                markevery=stride,
                markersize=4.5,
                markerfacecolor="white",
                markeredgewidth=1.3,
                linewidth=1.65,
                label=label,
                zorder=3 + idx,
            )

        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        if title:
            ax.set_title(title, pad=8)
        ax.grid(True)
        ax.legend(loc="best", frameon=False)
        fig.tight_layout()
        _save_and_finalize(
            plt, fig, save_path=save_path, formats=formats, dpi=dpi,
            transparent=transparent, show=show, close=close,
        )
    return fig, ax


def plot_observations(
    result: InverseResult,
    obs_index: int = 0,
    exact_data: Exact1D = None,
    xlabel: Optional[str] = None,
    ylabel: str = r"Sensor value $h$",
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (6.8, 5.2),
    font_size: float = 22.0,
    use_tex: bool = False,
    save_path: SaveTarget = None,
    formats: Optional[Sequence[str]] = None,
    dpi: int = 300,
    transparent: bool = False,
    show: bool = False,
    close: bool = False,
):
    """Plot measured vs. predicted observation data and its pointwise residual."""
    if not result.obs_pred:
        raise ValueError("InverseResult contains no observations.")
    pred = result.obs_pred[obs_index]
    data = result.obs_data[obs_index]
    is_spatial = pred.shape == result.x.shape and pred.shape != result.t.shape
    grid = result.x if is_spatial else result.t
    x_lbl = xlabel or (r"$x$" if is_spatial else r"$t$")
    ex_arr = _eval_1d_exact(exact_data, grid)

    with publication_style(font_size=font_size, use_tex=use_tex) as plt:
        fig, (ax_top, ax_bot) = plt.subplots(
            2, 1, figsize=figsize, sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]}, layout="constrained"
        )
        stride = max(1, len(grid) // 35)
        ax_top.plot(
            grid[::stride], data[::stride], "o", color="#555555", markersize=3.8,
            markerfacecolor="#888888", alpha=0.85, label="Measured data", zorder=2,
        )
        if ex_arr is not None:
            ax_top.plot(grid, ex_arr, color="#000000", linewidth=1.6, linestyle=":", label="Noise-free exact", zorder=3)
        ax_top.plot(grid, pred, color=PUB_COLORS[0], linewidth=2.0, label="Model fit", zorder=4)
        ax_top.set_ylabel(ylabel)
        if title:
            ax_top.set_title(title)
        ax_top.grid(True)
        ax_top.legend(loc="best", frameon=False)

        residual = pred - data
        ax_bot.axhline(0.0, color="#000000", linewidth=0.8, linestyle="-")
        ax_bot.plot(grid, residual, color=PUB_COLORS[1], linewidth=1.4)
        ax_bot.fill_between(grid, residual, 0.0, color=PUB_COLORS[1], alpha=0.18)
        ax_bot.set_xlabel(x_lbl)
        ax_bot.set_ylabel("Residual")
        ax_bot.grid(True)

        _save_and_finalize(
            plt, fig, save_path=save_path, formats=formats, dpi=dpi,
            transparent=transparent, show=show, close=close,
        )
    return fig, (ax_top, ax_bot)


def _eval_u_exact(u_exact, x: np.ndarray, t: np.ndarray) -> Optional[np.ndarray]:
    if u_exact is None:
        return None
    if callable(u_exact):
        X, T_grid = np.meshgrid(x, t)
        arr = np.asarray(u_exact(X, T_grid), dtype=float)
    else:
        arr = np.asarray(u_exact, dtype=float)
    expected = (t.shape[0], x.shape[0])
    if arr.shape != expected:
        raise ValueError(f"Expected u_exact of shape {expected}, got {arr.shape}.")
    return arr


def _draw_field_slices(
    ax,
    x: np.ndarray,
    t: np.ndarray,
    u: np.ndarray,
    u_ex_arr: Optional[np.ndarray],
    times: Sequence[float],
    title: Optional[str],
) -> None:
    stride = max(1, len(x) // 20)
    for k, frac in enumerate(times):
        t_target = frac * t[-1] if (0.0 <= frac <= 1.0 and t[-1] > 1.0) else frac
        idx = int(np.argmin(np.abs(t - t_target))) if frac > 1.0 else int(round(frac * (len(t) - 1)))
        idx = max(0, min(len(t) - 1, idx))
        c = PUB_COLORS[k % len(PUB_COLORS)]
        mk = PUB_MARKERS[k % len(PUB_MARKERS)]
        t_lbl = f"$t={t[idx]:.2g}$"
        if u_ex_arr is not None:
            ax.plot(x, u_ex_arr[idx], color=c, linewidth=1.9, label=f"{t_lbl} exact")
            ax.plot(
                x[::stride], u[idx, ::stride], linestyle="none", marker=mk,
                color=c, markersize=4.6, markerfacecolor="white", markeredgewidth=1.3,
                label=f"{t_lbl} num",
            )
        else:
            ax.plot(x, u[idx], color=c, linewidth=1.9, label=t_lbl)

    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$u(x, t)$")
    ax.set_title(title or r"Temperature field $u(x, t)$", pad=8)
    ax.grid(True)
    ax.legend(
        ncol=2 if u_ex_arr is not None else 1,
        fontsize=13.0,
        frameon=False,
        loc="best",
        columnspacing=0.8,
        handletextpad=0.35,
    )


def plot_field(
    result: InverseResult,
    u_exact=None,
    times: Sequence[float] = (0.0, 0.25, 0.5, 1.0),
    kind: str = "slices",
    cmap: str = "inferno",
    title: Optional[str] = None,
    figsize: Optional[Tuple[float, float]] = None,
    font_size: float = 22.0,
    use_tex: bool = False,
    save_path: SaveTarget = None,
    formats: Optional[Sequence[str]] = None,
    dpi: int = 300,
    transparent: bool = False,
    show: bool = False,
    close: bool = False,
):
    """Plot reconstructed state u(x, t) as time slices, space-time heatmap(s), or both."""
    u_ex_arr = _eval_u_exact(u_exact, result.x, result.t)
    kind_l = kind.strip().lower()
    if kind_l not in ("slices", "heatmap", "both"):
        raise ValueError("kind must be 'slices', 'heatmap', or 'both'.")

    with publication_style(font_size=font_size, use_tex=use_tex) as plt:
        if kind_l == "slices":
            fig, ax = plt.subplots(figsize=figsize or (6.8, 4.7))
            _draw_field_slices(ax, result.x, result.t, result.u, u_ex_arr, times, title)
            axes_out = ax
        elif kind_l == "heatmap":
            ncols = 2 if u_ex_arr is not None else 1
            fig, axes = plt.subplots(1, ncols, figsize=figsize or (6.2 * ncols, 4.7))
            ax0 = axes[0] if ncols == 2 else axes
            im0 = ax0.pcolormesh(result.x, result.t, result.u, shading="auto", cmap=cmap)
            fig.colorbar(im0, ax=ax0, label=r"$u(x, t)$")
            ax0.set_xlabel(r"$x$")
            ax0.set_ylabel(r"$t$")
            ax0.set_title(title or r"Reconstructed $u(x, t)$", pad=8)
            if u_ex_arr is not None:
                ax1 = axes[1]
                im1 = ax1.pcolormesh(result.x, result.t, np.abs(result.u - u_ex_arr), shading="auto", cmap="magma")
                fig.colorbar(im1, ax=ax1, label=r"$|u - u_{\mathrm{exact}}|$")
                ax1.set_xlabel(r"$x$")
                ax1.set_ylabel(r"$t$")
                ax1.set_title(r"Pointwise absolute error", pad=8)
            axes_out = axes
        else:
            fig, (ax0, ax1) = plt.subplots(1, 2, figsize=figsize or (13.4, 4.8))
            _draw_field_slices(ax0, result.x, result.t, result.u, u_ex_arr, times, title)
            im = ax1.pcolormesh(result.x, result.t, result.u, shading="auto", cmap=cmap)
            fig.colorbar(im, ax=ax1, label=r"$u(x, t)$")
            ax1.set_xlabel(r"$x$")
            ax1.set_ylabel(r"$t$")
            ax1.set_title(r"Space-time evolution $u(x, t)$", pad=8)
            axes_out = (ax0, ax1)

        fig.tight_layout()
        _save_and_finalize(
            plt, fig, save_path=save_path, formats=formats, dpi=dpi,
            transparent=transparent, show=show, close=close,
        )
    return fig, axes_out


def plot_summary(
    result: InverseResult,
    q_exact: Exact1D = None,
    f_exact: Exact1D = None,
    qx_exact: Exact1D = None,
    u_exact=None,
    times: Sequence[float] = (0.0, 0.5, 1.0),
    figsize: Optional[Tuple[float, float]] = None,
    font_size: float = 22.0,
    use_tex: bool = False,
    save_path: SaveTarget = None,
    formats: Optional[Sequence[str]] = None,
    dpi: int = 300,
    transparent: bool = False,
    show: bool = False,
    close: bool = False,
):
    """Create a multi-panel publication summary figure for any InverseResult."""
    u_ex_arr = _eval_u_exact(u_exact, result.x, result.t)

    panels: List[Tuple[str, np.ndarray, np.ndarray, Optional[np.ndarray], str, str, str]] = []
    if result.qx is not None:
        panels.append(("coef", result.x, result.qx, _eval_1d_exact(qx_exact, result.x), r"$x$", r"$q(x)$", r"Recovered $q(x)$"))
    elif q_exact is not None or np.ptp(result.q) > 1e-12 or (f_exact is None and np.ptp(result.f) <= 1e-12):
        panels.append(("coef", result.t, result.q, _eval_1d_exact(q_exact, result.t), r"$t$", r"$q(t)$", r"Recovered $q(t)$"))

    if f_exact is not None or np.ptp(result.f) > 1e-12:
        panels.append(("coef", result.t, result.f, _eval_1d_exact(f_exact, result.t), r"$t$", r"$f(t)$", r"Recovered $f(t)$"))

    include_obs = len(result.obs_pred) > 0 and len(panels) == 1
    ncols = (1 if include_obs else 0) + len(panels) + 1

    with publication_style(font_size=font_size, use_tex=use_tex) as plt:
        fig, axes = plt.subplots(1, ncols, figsize=figsize or (5.6 * ncols, 4.7))
        if ncols == 1:
            axes = [axes]
        ax_i = 0

        if include_obs:
            ax = axes[ax_i]
            ax_i += 1
            pred, data = result.obs_pred[0], result.obs_data[0]
            is_sp = pred.shape == result.x.shape and pred.shape != result.t.shape
            g = result.x if is_sp else result.t
            st = max(1, len(g) // 35)
            ax.plot(g[::st], data[::st], "o", color="#666666", markersize=4.2, label="Measured")
            ax.plot(g, pred, color=PUB_COLORS[0], linewidth=2.2, label="Model fit")
            ax.set_xlabel(r"$x$" if is_sp else r"$t$")
            ax.set_ylabel("Observation")
            ax.set_title("Sensor data fit", pad=8)
            ax.grid(True)
            ax.legend(loc="best", frameon=False)

        for _, g, val, ex_arr, xl, yl, ttl in panels:
            _draw_coefficient_ax(
                ax=axes[ax_i],
                grid=g,
                num=val,
                exact_arr=ex_arr,
                xlabel=xl,
                ylabel=yl,
                title=ttl,
                num_label="Recovered",
                exact_label="Exact",
                markevery=None,
                show_metrics=True,
                metrics_loc="lower right",
            )
            ax_i += 1

        _draw_field_slices(axes[ax_i], result.x, result.t, result.u, u_ex_arr, times, r"State $u(x, t)$")
        fig.tight_layout()
        _save_and_finalize(
            plt, fig, save_path=save_path, formats=formats, dpi=dpi,
            transparent=transparent, show=show, close=close,
        )
    return fig, axes


def plot_convergence(
    step_sizes: Sequence[float],
    errors: Union[Sequence[float], Dict[str, Sequence[float]]],
    orders: Sequence[float] = (1.0, 2.0),
    xlabel: str = r"Grid step ($\Delta x$ or $\Delta t$)",
    ylabel: str = r"Error",
    title: str = "Convergence order",
    figsize: Tuple[float, float] = (6.6, 4.7),
    font_size: float = 22.0,
    use_tex: bool = False,
    save_path: SaveTarget = None,
    formats: Optional[Sequence[str]] = None,
    dpi: int = 300,
    transparent: bool = False,
    show: bool = False,
    close: bool = False,
):
    """Plot log-log error convergence curves with reference O(h^p) slope lines."""
    h = np.asarray(step_sizes, dtype=float)
    order_idx = np.argsort(h)[::-1]
    h = h[order_idx]

    series = {"Numerical error": np.asarray(errors, dtype=float)} if not isinstance(errors, dict) else {
        k: np.asarray(v, dtype=float) for k, v in errors.items()
    }

    with publication_style(font_size=font_size, use_tex=use_tex) as plt:
        fig, ax = plt.subplots(figsize=figsize)
        first_err = None
        for idx, (lbl, err_arr) in enumerate(series.items()):
            e_sorted = err_arr[order_idx]
            if first_err is None:
                first_err = e_sorted
            ax.loglog(
                h, e_sorted,
                color=PUB_COLORS[idx % len(PUB_COLORS)],
                marker=PUB_MARKERS[idx % len(PUB_MARKERS)],
                markersize=5.2,
                markerfacecolor="white",
                markeredgewidth=1.4,
                label=lbl,
            )

        if first_err is not None and len(h) >= 2:
            for j, p in enumerate(orders):
                ref = first_err[0] * (h / h[0]) ** p * (0.65 if j == 0 else 0.45)
                ax.loglog(h, ref, linestyle=":", color="#444444", linewidth=1.3, label=rf"$\mathcal{{O}}(h^{{{p:g}}})$")

        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        if title:
            ax.set_title(title, pad=8)
        ax.grid(True, which="both")
        ax.legend(loc="best", frameon=False)
        fig.tight_layout()
        _save_and_finalize(
            plt, fig, save_path=save_path, formats=formats, dpi=dpi,
            transparent=transparent, show=show, close=close,
        )
    return fig, ax
