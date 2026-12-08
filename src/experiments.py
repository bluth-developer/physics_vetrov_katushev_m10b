"""Численные эксперименты над моделью спинов (расчёты без рисования)."""
import numpy as np

import config as C
import spins


def equilibrium(B, T, n=C.N, n_equil=C.N_EQUIL, n_measure=C.N_MEASURE, seed=C.SEED):
    """Равновесное состояние при температуре T.

    Начинаем со случайного состояния, n_equil проходов ждём установления
    равновесия, затем n_measure проходов записываем M после каждого прохода.
    Возвращает массив M в равновесии.
    """
    history, _ = spins.simulate(n, B, T, n_equil + n_measure, seed=seed)
    return history[n_equil + 1:]


def mean_and_error(values, n_blocks=10):
    """Среднее и его ошибка.

    Соседние проходы немного зависимы, поэтому делим ряд на n_blocks кусков:
    средние по кускам уже почти независимы, ошибка = их разброс / sqrt(n_blocks).
    """
    usable = len(values) // n_blocks * n_blocks
    block_means = values[:usable].reshape(n_blocks, -1).mean(axis=1)
    return values.mean(), block_means.std(ddof=1) / np.sqrt(n_blocks)


def magnetization_curve(B, temperatures=C.T_LIST, n=C.N):
    """Средняя намагниченность на спин m = M/N, её ошибка и средняя энтропия
    на спин S/N при каждой температуре. Возвращает три массива."""
    m, m_err, s = [], [], []
    for T in temperatures:
        M = equilibrium(B, T, n=n)
        mean, err = mean_and_error(M)
        m.append(mean / n)
        m_err.append(err / n)
        s.append(spins.entropy(M, n).mean() / n)
    return np.array(m), np.array(m_err), np.array(s)


def relaxation(start, B=C.B, T=C.T_RELAX, n=C.N, n_sweeps=C.N_SWEEPS_RELAX,
               records=C.RECORDS_PER_SWEEP, seed=C.SEED):
    """Установление равновесия из неравновесного начального состояния
    start = 'up' или 'down'. Возвращает время t (в проходах) и M(t)."""
    history, _ = spins.simulate(n, B, T, n_sweeps, start=start,
                                records_per_sweep=records, seed=seed)
    t = np.arange(len(history)) / records
    return t, history


def snapshot(T, B=C.B, n=C.N, seed=C.SEED):
    """Состояние спинов после установления равновесия (для картинки)."""
    _, state = spins.simulate(n, B, T, C.N_EQUIL, seed=seed)
    return state


def error_table(B=C.B, T=C.T_RELAX, sizes=(256, 1024, 4096), measures=(100, 500, 2000)):
    """Ошибка Монте-Карло для m при разном числе спинов N и проходов N_MEASURE.
    Возвращает строки (N, N_MEASURE, ошибка, 1/sqrt(N*N_MEASURE), m - th(B/T))."""
    rows = []
    for n in sizes:
        for n_measure in measures:
            mean, err = mean_and_error(equilibrium(B, T, n=n, n_measure=n_measure))
            rows.append((n, n_measure, err / n, 1 / np.sqrt(n * n_measure),
                         mean / n - np.tanh(B / T)))
    return rows
