"""
Лабораторна робота №3, задача 1, варіант 9.
Лінійна однорідна система:
    x' = x + 4y,
    y' = x + y.
Аналітичний розв'язок (власні значення / вектори, загальний розв'язок,
матрична експонента, задача Коші) та чисельна перевірка.

Запуск:  python3 t1.py          (показати графік)
         python3 t1.py --save   (зберегти у t1.png)
"""
import sys
import numpy as np
import matplotlib
if "--save" in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.linalg import expm

A = np.array([[1.0, 4.0],
              [1.0, 1.0]])


def rhs(t, z):
    return A @ z


def expAt(t):
    """Матрична експонента, знайдена аналітично."""
    e3, em = np.exp(3 * t), np.exp(-t)
    return np.array([[(e3 + em) / 2, e3 - em],
                     [(e3 - em) / 4, (e3 + em) / 2]])


def exact(t, x0, y0):
    """Розв'язок задачі Коші x(0) = x0, y(0) = y0."""
    t = np.asarray(t, dtype=float)
    e3, em = np.exp(3 * t), np.exp(-t)
    x = x0 * (e3 + em) / 2 + y0 * (e3 - em)
    y = x0 * (e3 - em) / 4 + y0 * (e3 + em) / 2
    return x, y


def print_analysis():
    print("=" * 72)
    print("ЗАДАЧА 1, варіант 9:   x' = x + 4y,   y' = x + y")
    print("=" * 72)
    print("Матриця системи A = [[1, 4], [1, 1]]")
    print(f"   tr A = {np.trace(A):g},  det A = {np.linalg.det(A):g}\n")

    print("1) Характеристичне рівняння: det(A - λE) = (1 - λ)^2 - 4 = λ^2 - 2λ - 3 = 0")
    print("   λ1 = 3,  λ2 = -1  (дійсні, різних знаків)")
    lam, vec = np.linalg.eig(A)
    print(f"   numpy.linalg.eig: λ = {np.round(lam, 10)}\n")

    print("2) Власні вектори:")
    print("   λ1 = 3:  (A - 3E)h = 0:  -2h1 + 4h2 = 0  =>  h1 = (2, 1)")
    print("   λ2 = -1: (A + E)h = 0:   2h1 + 4h2 = 0   =>  h2 = (2, -1)")
    for l, h in ((3, np.array([2, 1])), (-1, np.array([2, -1]))):
        print(f"   перевірка: A·({h[0]}, {h[1]}) = ({(A @ h)[0]:g}, {(A @ h)[1]:g}) = {l}·({h[0]}, {h[1]})")
    print()

    print("3) Загальний розв'язок:")
    print("   x(t) = 2C1·e^{3t} + 2C2·e^{-t}")
    print("   y(t) =  C1·e^{3t} -  C2·e^{-t}\n")

    print("4) Фундаментальна матриця e^{At} = P·diag(e^{3t}, e^{-t})·P^{-1},  P = [[2, 2], [1, -1]]:")
    print("   e^{At} = [[ (e^{3t}+e^{-t})/2,   e^{3t}-e^{-t}     ],")
    print("             [ (e^{3t}-e^{-t})/4,  (e^{3t}+e^{-t})/2  ]]")
    err = max(np.max(np.abs(expAt(t) - expm(A * t))) / np.max(np.abs(expm(A * t)))
              for t in np.linspace(-2, 2, 41))
    print(f"   порівняння з scipy.linalg.expm на t ∈ [-2, 2]: відн. похибка {err:.1e}\n")

    print("5) Задача Коші x(0) = 1, y(0) = 0  (C1 = C2 = 1/4):")
    print("   x(t) = (e^{3t} + e^{-t})/2,   y(t) = (e^{3t} - e^{-t})/4")
    sol = solve_ivp(rhs, (0, 1.5), [1, 0], rtol=1e-12, atol=1e-14, dense_output=True)
    ts = np.linspace(0, 1.5, 301)
    xe, ye = exact(ts, 1, 0)
    xn, yn = sol.sol(ts)
    rel = max(np.max(np.abs(xn - xe) / np.abs(xe)), np.max(np.abs(yn[1:] - ye[1:]) / np.abs(ye[1:])))
    print(f"   відхилення від solve_ivp (RK45) на [0, 1.5]: відн. {rel:.1e}\n")

    print("6) Тип точки спокою (0, 0): λ1·λ2 = det A = -3 < 0  =>  СІДЛО, НЕСТІЙКА.")
    print("   Сепаратриси (власні прямі): y = x/2 (λ = 3, рух від O),")
    print("                               y = -x/2 (λ = -1, рух до O).\n")
    return sol


def main():
    sol = print_analysis()
    fig, axs = plt.subplots(1, 2, figsize=(15, 6))

    # ---- (а) x(t), y(t) для задачі Коші: точний vs чисельний ----
    ax = axs[0]
    ts = np.linspace(-1.5, 1.2, 600)
    xe, ye = exact(ts, 1, 0)
    ax.plot(ts, xe, color="#1f77b4", lw=2.5, label="x(t) = (e³ᵗ + e⁻ᵗ)/2")
    ax.plot(ts, ye, color="#d62728", lw=2.5, label="y(t) = (e³ᵗ − e⁻ᵗ)/4")
    tn = np.linspace(0, 1.2, 13)
    xn, yn = sol.sol(tn)
    ax.plot(tn, xn, "o", color="#1f77b4", mec="black", ms=6, label="solve_ivp: x")
    ax.plot(tn, yn, "s", color="#d62728", mec="black", ms=6, label="solve_ivp: y")
    ax.axhline(0, color="gray", lw=0.6)
    ax.axvline(0, color="gray", lw=0.6)
    ax.set_ylim(-3, 10)
    ax.set_xlabel("t")
    ax.set_title("Задача Коші x(0) = 1, y(0) = 0: точний і чисельний розв'язки")
    ax.legend(loc="upper left", fontsize=9)

    # ---- (б) базисні розв'язки ----
    ax = axs[1]
    ts = np.linspace(-1.5, 1.2, 600)
    ax.plot(ts, 2 * np.exp(3 * ts), color="#ff7f0e", lw=2.3, label="x₁ = 2e³ᵗ  (λ = 3)")
    ax.plot(ts, np.exp(3 * ts), color="#ff7f0e", lw=2.3, ls="--", label="y₁ = e³ᵗ")
    ax.plot(ts, 2 * np.exp(-ts), color="#2ca02c", lw=2.3, label="x₂ = 2e⁻ᵗ  (λ = −1)")
    ax.plot(ts, -np.exp(-ts), color="#2ca02c", lw=2.3, ls="--", label="y₂ = −e⁻ᵗ")
    ax.axhline(0, color="gray", lw=0.6)
    ax.axvline(0, color="gray", lw=0.6)
    ax.set_ylim(-6, 10)
    ax.set_xlabel("t")
    ax.set_title("Фундаментальна система розв'язків")
    ax.legend(loc="upper left", fontsize=9)

    fig.suptitle("Задача 1, варіант 9:  x' = x + 4y,  y' = x + y", fontsize=14)
    fig.tight_layout()
    if "--save" in sys.argv:
        fig.savefig("t1.png", dpi=150, bbox_inches="tight")
        print("Графік збережено у t1.png")
    else:
        plt.show()


if __name__ == "__main__":
    main()
