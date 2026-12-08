"""Теоретические формулы для N невзаимодействующих спинов в поле.

У спина два уровня энергии: -B (вверх) и +B (вниз). По Больцману вероятность
уровня пропорциональна exp(-E/T).
"""
import math

import numpy as np


def p_up(B, T):
    """Вероятность спину смотреть вверх: e^(B/T) / (e^(B/T) + e^(-B/T)).

    Делим числитель и знаменатель на e^(B/T) — получаем 1 / (1 + e^(-2B/T)),
    так не бывает переполнения при маленьких T.
    """
    return 1.0 / (1.0 + np.exp(-2.0 * B / T))


def magnetization(n, B, T):
    """Средняя намагниченность M = N*(p_up - p_down) = N*th(B/T).
    Пределы: T << B — M -> N (все по полю); T >> B — th(x) ≈ x, M ≈ N*B/T."""
    return n * np.tanh(B / T)


def entropy(n, B, T):
    """Равновесная энтропия по формуле Стирлинга (ln k! ≈ k ln k - k):
    S = -N*(p ln p + q ln q), p = p_up, q = 1 - p.
    Предельные значения: T -> 0: S -> 0; T -> бесконечности: S -> N ln 2."""
    p = p_up(B, T)
    q = 1.0 - p
    with np.errstate(divide="ignore", invalid="ignore"):
        s = -(p * np.log(p) + q * np.log(q))
    return n * np.nan_to_num(s)   # 0*ln(0) = 0


def relaxation_rate(B, T):
    """Скорость установления равновесия, 1/проход.

    За проход каждый спин в среднем выбирается 1 раз. Спин вниз
    переворачивается с вероятностью w_up = min(1, e^(2B/T)), спин вверх —
    с вероятностью w_down = min(1, e^(-2B/T)). Для среднего числа спинов вверх
    dN_up/dt = N_down*w_up - N_up*w_down, отклонение от равновесия убывает как
    exp(-(w_up + w_down)*t), t — в проходах.
    """
    # min(1, e^x) = e^min(0, x) — так при маленьких T нет переполнения
    return math.exp(min(0.0, 2 * B / T)) + math.exp(min(0.0, -2 * B / T))


def relaxation(m0, n, B, T, t):
    """Средняя намагниченность через t проходов, если в начале было M = m0."""
    m_eq = magnetization(n, B, T)
    return m_eq + (m0 - m_eq) * np.exp(-relaxation_rate(B, T) * t)
