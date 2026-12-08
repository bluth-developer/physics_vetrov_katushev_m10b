"""Запуск всех экспериментов: печатает ключевые числа и сохраняет 3 графика
в docs/img.  Запуск из корня репозитория:  python src/main.py  (~1 мин)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np

import config as C
import experiments as E
import spins
import theory as T

IMG = Path(__file__).resolve().parent.parent / "docs" / "img"
COLORS = ["#2a78d6", "#eb6834", "#1a9e6e"]
GRAY = "#8a8984"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 130, "font.size": 10,
    "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(IMG / name)
    plt.close(fig)
    print(f"  -> docs/img/{name}")


def experiment_magnetization():
    """Рис. 1: намагниченность и энтропия в равновесии при разных T и B."""
    print("\n[1] Равновесная намагниченность M(T)")
    temps = np.array(C.T_LIST)
    fine = np.geomspace(temps.min(), temps.max(), 300)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.3))

    for B, color in zip(C.B_LIST, COLORS):
        m, m_err, s = E.magnetization_curve(B)
        m_theory = T.magnetization(1, B, temps)
        print(f"  B = {B}:  макс. |m - th(B/T)| = {np.abs(m - m_theory).max():.4f},"
              f"  макс. ошибка Монте-Карло = {m_err.max():.4f}")
        if B == C.B:
            print("     T      m (модель)       th(B/T)    S/N (модель)  S/N (теория)")
            for row in zip(temps, m, m_err, m_theory, s, T.entropy(1, B, temps)):
                print("  {:5.2f}   {:.4f} ± {:.4f}   {:.4f}      {:.4f}        {:.4f}".format(*row))
        ax1.errorbar(temps, m, m_err, fmt="o", ms=4, color=color, label=f"модель, B = {B:g}")
        ax1.plot(fine, T.magnetization(1, B, fine), color=color, lw=1.2)
        ax2.plot(B / temps, m, "o", ms=4, color=color, label=f"модель, B = {B:g}")
        ax3.plot(temps, s, "o", ms=4, color=color, label=f"модель, B = {B:g}")
        ax3.plot(fine, T.entropy(1, B, fine), color=color, lw=1.2)

    ax1.set(xscale="log", xlabel="температура T", ylabel="m = M / N",
            title="(а) Намагниченность; линии — N·th(B/T)")
    ax1.legend(fontsize=8)
    x = np.geomspace(0.02, 30, 300)
    ax2.plot(x, np.tanh(x), color=GRAY, lw=1.5, label="теория: th(B/T)")
    ax2.plot(x[x < 1.2], x[x < 1.2], "--", color="k", lw=1, label="высокие T: m ≈ B/T")
    ax2.axhline(1, ls=":", color="k", lw=1, label="насыщение: m = 1")
    ax2.set(xscale="log", ylim=(0, 1.08), xlabel="B / T", ylabel="m = M / N",
            title="(б) Все точки ложатся на одну кривую th(B/T)")
    ax2.legend(fontsize=8)
    ax3.axhline(np.log(2), ls=":", color="k", lw=1, label="максимум: ln 2")
    ax3.set(xscale="log", xlabel="температура T", ylabel="S / N",
            title="(в) Энтропия на спин; линии — теория")
    ax3.legend(fontsize=8)
    save(fig, "1_magnetization.png")


def experiment_equilibration():
    """Рис. 2: переход к равновесию и рост энтропии до максимума."""
    n, B, temp = C.N, C.B, C.T_RELAX
    print(f"\n[2] Установление равновесия: N = {n}, B = {B}, T = {temp}")
    m_eq = T.magnetization(n, B, temp)
    k = np.arange(n + 1)
    s_total_theory = spins.total_entropy(2 * k - n, n, B, temp)
    s_max = s_total_theory.max()
    k_best = k[s_total_theory.argmax()]
    print(f"  скорость релаксации (теория) = {T.relaxation_rate(B, temp):.3f} 1/проход")
    print(f"  максимум S_полн при N_up = {k_best}, равновесие по Больцману "
          f"N*p_up = {n * T.p_up(B, temp):.1f}")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.3))
    for start, color, label in [("up", COLORS[0], "все вверх"), ("down", COLORS[1], "все вниз")]:
        t, M = E.relaxation(start)
        fine = np.linspace(0, t[-1], 200)
        ax1.plot(t, M / n, "o", ms=3, color=color, label=f"модель: в начале {label}")
        ax1.plot(fine, T.relaxation(M[0], n, B, temp, fine) / n, color=color, lw=1.2)
        s_total = spins.total_entropy(M, n, B, temp)
        ax2.plot(t, s_total, "o-", ms=3, lw=1, color=color, label=f"в начале {label}")
        ax3.plot(spins.n_up(M, n), s_total, "o", ms=3, color=color,
                 label=f"модель: в начале {label}")
        print(f"  старт '{start}': S_полн {s_total[0]:.1f} -> {s_total[-1]:.1f}"
              f" (максимум {s_max:.1f})")
    ax1.axhline(m_eq / n, ls=":", color="k", lw=1, label="равновесие th(B/T)")
    ax1.set(xlabel="время t, проходы", ylabel="m = M / N",
            title="(а) Переход к равновесию; линии — теория")
    ax1.legend(fontsize=8)
    ax2.axhline(s_max, ls=":", color="k", lw=1, label="максимум S_полн")
    ax2.set(xlabel="время t, проходы", ylabel="S_полн = S_спинов − E/T",
            title="(б) Энтропия «спины + термостат» растёт до максимума")
    ax2.legend(fontsize=8)

    M = E.equilibrium(B, temp)
    print(f"  в равновесии среднее N_up = {spins.n_up(M, n).mean():.1f}")
    ax3.plot(k, s_total_theory, color="k", lw=1.5, label="S_полн(N_up) — формула")
    ax3.axvline(k_best, ls=":", color="k", lw=1, label=f"максимум: N_up = {k_best}")
    ax3.set(xlabel="число спинов вверх N_up", ylabel="S_полн = ln C(N, N_up) + B·M/T",
            title="(в) Система идёт к максимуму S_полн")
    ax3.legend(fontsize=8)
    save(fig, "2_equilibration.png")


def experiment_snapshots():
    """Рис. 3: как выглядят спины при разных температурах."""
    print("\n[3] Картинки спинов")
    side = int(np.sqrt(C.N))
    fig, axes = plt.subplots(1, len(C.T_SNAPSHOTS), figsize=(3.6 * len(C.T_SNAPSHOTS), 4.2))
    cmap = ListedColormap([COLORS[1], COLORS[0]])   # вниз — оранжевый, вверх — синий
    for ax, temp in zip(axes, C.T_SNAPSHOTS):
        state = E.snapshot(temp)
        ax.imshow(state[:side * side].reshape(side, side), cmap=cmap, vmin=-1, vmax=1)
        ax.set(xticks=[], yticks=[],
               title=f"T = {temp:g}: m = {state.mean():.2f} (теория {np.tanh(C.B / temp):.2f})")
        ax.grid(False)
    fig.supxlabel(f"Синий — спин вверх (по полю), оранжевый — вниз. B = {C.B:g}."
                  " Положение квадратика ничего не значит: спины не взаимодействуют")
    save(fig, "3_snapshots.png")


def experiment_errors():
    """Таблица: как ошибка Монте-Карло зависит от N и N_MEASURE (без графика)."""
    print(f"\n[4] Ошибка Монте-Карло, B = {C.B}, T = {C.T_RELAX}")
    print("      N  N_MEASURE   ошибка m   1/sqrt(N*N_MEASURE)   m - th(B/T)")
    for row in E.error_table():
        print("  {:5d}  {:8d}     {:.4f}      {:.4f}              {:+.4f}".format(*row))


if __name__ == "__main__":
    IMG.mkdir(parents=True, exist_ok=True)
    experiment_magnetization()
    experiment_equilibration()
    experiment_snapshots()
    experiment_errors()
