"""Аналитические тесты модели и unit-тесты отдельных функций.

Запуск из корня репозитория:  pytest
"""
import math

import numpy as np
import pytest

import experiments as E
import spins
import theory as T

N = 1024


# ---------------- unit-тесты ----------------

def test_energy_is_minus_B_times_M():
    assert spins.energy(10, 2.0) == -20.0


def test_n_up_from_magnetization():
    """M = N_up - N_down: все вверх -> N_up = N, все вниз -> 0, M = 0 -> N/2."""
    assert list(spins.n_up(np.array([N, -N, 0]), N)) == [N, 0, N // 2]


def test_entropy_of_simple_states():
    """S = ln C(N, N_up): одно микросостояние (все вверх) -> S = 0;
    один спин вниз -> N способов -> S = ln N; S(N_up) = S(N - N_up)."""
    assert spins.entropy(N, N)[0] == 0.0
    assert spins.entropy(N - 2, N)[0] == pytest.approx(math.log(N))
    assert spins.entropy(100, N)[0] == pytest.approx(spins.entropy(-100, N)[0])


def test_bad_parameters_are_rejected():
    with pytest.raises(ValueError):
        spins.simulate(10, 1.0, 1.0, 1)          # N < 100
    with pytest.raises(ValueError):
        spins.simulate(N, 1.0, 0.0, 1)           # T = 0
    with pytest.raises(ValueError):
        spins.simulate(N, 1.0, -1.0, 1)          # T < 0


def test_flip_along_field_is_always_accepted():
    """При очень низкой T спин против поля переворачивается всегда (dE < 0),
    а обратно — никогда (exp(-dE/T) = 0). Из «все вниз» получаем «все вверх»."""
    M, _ = spins.simulate(N, 1.0, 0.01, 20, start="down", seed=1)
    assert M[-1] == N


# ---------------- аналитические тесты модели ----------------

@pytest.mark.parametrize("temp", [0.5, 1.0, 2.0, 5.0])
def test_magnetization_is_tanh(temp):
    """Главный результат: в равновесии M = N*th(B/T)."""
    mean, _ = E.mean_and_error(E.equilibrium(1.0, temp))
    assert mean / N == pytest.approx(np.tanh(1.0 / temp), abs=0.01)


def test_saturation_at_low_temperature():
    """T << B: все спины по полю, M = N."""
    assert E.equilibrium(1.0, 0.1).mean() / N > 0.999


def test_high_temperature_limit():
    """T >> B: th(x) ≈ x, поэтому M ≈ N*B/T. При T = 20 B/T = 0.05."""
    mean, _ = E.mean_and_error(E.equilibrium(1.0, 20.0, n_measure=2000))
    assert mean / N == pytest.approx(0.05, abs=0.003)


def test_only_ratio_B_over_T_matters():
    """Поле и температура вдвое больше -> намагниченность та же."""
    m1 = E.equilibrium(1.0, 2.0).mean()
    m2 = E.equilibrium(2.0, 4.0).mean()
    assert m1 / N == pytest.approx(m2 / N, abs=0.01)


def test_no_field_no_magnetization_max_entropy():
    """B = 0: оба направления равновероятны, M ≈ 0, S ≈ N ln 2 (максимум)."""
    M = E.equilibrium(0.0, 1.0)
    assert abs(M.mean()) / N < 0.01
    assert spins.entropy(M, N).mean() / N == pytest.approx(math.log(2), rel=0.01)


def test_equilibrium_entropy_matches_theory():
    """S/N = -(p ln p + q ln q); разница с точной ln C — порядка ln(N)/N."""
    M = E.equilibrium(1.0, 1.0)
    assert spins.entropy(M, N).mean() / N == pytest.approx(T.entropy(1, 1.0, 1.0), abs=0.01)


def test_relaxation_is_exponential():
    """Из «все вниз» среднее M приближается к равновесию как
    exp(-(w_up + w_down)*t). Берём много спинов, чтобы шум был мал."""
    n = 20000
    t, M = E.relaxation("down", n=n, n_sweeps=3, records=10)
    expected = T.relaxation(-n, n, 1.0, 2.0, t)
    assert np.max(np.abs(M - expected)) / n < 0.02


def test_total_entropy_is_maximal_at_boltzmann_equilibrium():
    """Максимум S_полн(N_up) = ln C(N, N_up) + B*M/T находится там, где
    N_up/N_down = e^(2B/T), то есть при N_up = N*p_up (Больцман)."""
    k = np.arange(N + 1)
    s_total = spins.total_entropy(2 * k - N, N, 1.0, 2.0)
    assert abs(k[s_total.argmax()] - N * T.p_up(1.0, 2.0)) <= 1


def test_total_entropy_grows_to_maximum():
    """Из неравновесного начала S_полн растёт и подходит к максимуму."""
    k = np.arange(N + 1)
    s_max = spins.total_entropy(2 * k - N, N, 1.0, 2.0).max()
    _, M = E.relaxation("down")
    s_total = spins.total_entropy(M, N, 1.0, 2.0)
    assert s_total[0] < s_max - 1000
    assert s_total[-1] > s_max - 5
