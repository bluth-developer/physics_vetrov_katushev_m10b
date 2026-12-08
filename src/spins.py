"""Модель: N невзаимодействующих спинов во внешнем поле, метод Монте-Карло.

Каждый спин s_i = +1 или -1. Намагниченность M = sum(s_i) = N_up - N_down.
Энергия E = -B*M.
"""
import math

import numpy as np


def check_parameters(n, temperature):
    """Проверка входных данных (обоснование ограничений — docs/report.md, раздел 4)."""
    if int(n) != n or n < 100:
        raise ValueError(f"N = {n}: нужно целое N >= 100 (по условию N >> 1)")
    if not temperature > 0:
        raise ValueError(f"T = {temperature}: нужна T > 0 (при T = 0 вероятность exp(-dE/T) не определена)")


def initial_state(n, start, rng):
    """Начальное состояние: 'up' — все вверх, 'down' — все вниз,
    'random' — каждый спин вверх или вниз с вероятностью 1/2."""
    if start == "up":
        return np.ones(n, dtype=int)
    if start == "down":
        return -np.ones(n, dtype=int)
    return rng.choice([-1, 1], size=n)


def metropolis(spins, B, temperature, n_attempts, rng):
    """n_attempts раз: выбираем случайный спин и пробуем его перевернуть.

    Правило Метрополиса: при перевороте s -> -s энергия меняется на
    dE = (-B*(-s)) - (-B*s) = 2*B*s. Если dE <= 0 — переворачиваем всегда,
    если dE > 0 — с вероятностью exp(-dE/T).
    Массив spins меняется на месте.
    """
    picks = rng.integers(len(spins), size=n_attempts)
    randoms = rng.random(n_attempts)
    for i, r in zip(picks, randoms):
        dE = 2 * B * spins[i]
        if dE <= 0 or r < math.exp(-dE / temperature):
            spins[i] = -spins[i]


def simulate(n, B, temperature, n_sweeps, start="random", records_per_sweep=1, seed=None):
    """Считаем n_sweeps проходов (проход = n попыток). Возвращаем намагниченность
    M после каждой 1/records_per_sweep части прохода (первое значение — начальное)
    и конечное состояние спинов."""
    check_parameters(n, temperature)
    rng = np.random.default_rng(seed)
    spins = initial_state(n, start, rng)
    step = n // records_per_sweep
    history = [spins.sum()]
    for _ in range(n_sweeps * records_per_sweep):
        metropolis(spins, B, temperature, step, rng)
        history.append(spins.sum())
    return np.array(history), spins


def energy(M, B):
    return -B * M


def n_up(M, n):
    """Число спинов вверх: N_up - N_down = M, N_up + N_down = n."""
    return np.round((n + M) / 2).astype(int)


def entropy(M, n):
    """Статистическая энтропия S = ln(число микросостояний) = ln C(n, N_up).

    C(n, N_up) — сколькими способами можно выбрать, какие N_up спинов из n
    смотрят вверх. math.comb считает это число точно (целым), а math.log берёт
    от него логарифм. Работает и для массива M.
    """
    return np.array([math.log(math.comb(n, k)) for k in np.atleast_1d(n_up(M, n))])


def total_entropy(M, n, B, temperature):
    """Энтропия «спины + термостат» (с точностью до постоянной).

    Если спины получили от термостата энергию dE, термостат её потерял, и его
    энтропия изменилась на -dE/T. Поэтому S_полн = S_спинов - E/T + const.
    Именно она растёт и максимальна в равновесии (система не изолирована).
    """
    return entropy(M, n) - energy(M, B) / temperature
