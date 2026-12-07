"""
Лабораторна робота №4, варіант 9, частина 1.
Теорема Пеано: існування та неєдиність розв'язку задачі Коші
    y' = g(y) = -sqrt(-y),   y(0) = 0,   K = {x^2 + y^2 <= 8}.
Умови теорем Пеано / Пікара, сім'я розв'язків y_c, перевірка підстановкою.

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

R = np.sqrt(8.0)


def g(y):
    return -np.sqrt(-np.minimum(y, 0.0))


def g_prime(y):
    return 1 / (2 * np.sqrt(-y))


def y_branch(x, c):
    """y = 0 при x <= c,  y = -(x - c)^2 / 4 при x > c."""
    x = np.asarray(x, dtype=float)
    return np.where(x <= c, 0.0, -(x - c) ** 2 / 4)


def print_analysis():
    print("=" * 72)
    print("ВАРІАНТ 9:  y' = g(y) = -sqrt(-y),  K: x^2 + y^2 <= 8,  x0 = 0, y0 = 0")
    print("=" * 72)

    print("1) Область визначення: g визначена при y <= 0.")
    print("   Робоча область K0 = K ∩ {y <= 0} — замкнений обмежений півкруг радіуса 2√2.")
    print("   g неперервна на K0 (композиція неперервних функцій).")
    M = np.sqrt(R)
    print(f"   M = max |g| = max sqrt(-y) = sqrt(2√2) = 2^(3/4) ≈ {M:.6f} (при y = -2√2).")
    print("   => умови теореми Пеано виконано, розв'язок задачі Коші ІСНУЄ.\n")

    print("2) Умова Ліпшиця за y:")
    print("   g'(y) = 1 / (2 sqrt(-y))  →  +∞  при y → 0-.")
    for y in (-1e-1, -1e-2, -1e-4, -1e-6):
        print(f"   y = {y:.0e}:  g'(y) = {g_prime(y):10.2f}")
    print("   Для y1 = 0, y2 = -δ: |g(y1) - g(y2)| / |y1 - y2| = 1/sqrt(δ) → ∞,")
    print("   тобто жодна стала L не підходить: теорема Пікара в (0, 0) НЕ застосовна.\n")

    print("3) Розв'язки:")
    print("   а) y ≡ 0 — очевидний (особливий) розв'язок, g(0) = 0.")
    print("   б) y < 0: dy / sqrt(-y) = -dx  =>  -2 sqrt(-y) = -x + C")
    print("      sqrt(-y) = (x - c)/2 >= 0  =>  y = -(x - c)^2 / 4,  x >= c.")
    print("   Розв'язки задачі Коші y(0) = 0 (c >= 0):")
    print("      y_c(x) = 0,              x <= c,")
    print("      y_c(x) = -(x - c)^2/4,   x >  c.")
    print("   Їх НЕСКІНЧЕННО багато (для кожного c >= 0) — неєдиність.")
    print("   При x < 0 розв'язок єдиний: g <= 0 => y спадає => y(x) >= y(0) = 0,")
    print("   а y <= 0, тож y ≡ 0 при x <= 0.\n")

    print("4) Перевірка підстановкою (y' — центральна різниця, крок 1e-6):")
    xs = np.linspace(-2.5, 2.5, 5001)
    h = 1e-6
    for c in (0.0, 0.5, 1.0, 1.5, 2.0):
        dy = (y_branch(xs + h, c) - y_branch(xs - h, c)) / (2 * h)
        err = np.max(np.abs(dy - g(y_branch(xs, c))))
        print(f"   c = {c:.1f}:  max |y' - g(y)| = {err:.1e}")
    print()

    print("5) Чисельний метод (solve_ivp, RK45) з y(0) = 0 дає лише y ≡ 0:")
    sol = solve_ivp(lambda x, y: [g(y[0])], (0, 2.4), [0.0], rtol=1e-10, atol=1e-12)
    print(f"   max |y| на [0, 2.4] = {np.max(np.abs(sol.y[0])):.1e}")
    sol2 = solve_ivp(lambda x, y: [g(y[0])], (0, 2.4), [-1e-8], rtol=1e-10, atol=1e-12,
                     dense_output=True)
    xt = np.linspace(0.5, 2.4, 50)
    print(f"   а з y(0) = -1e-8 — крива, близька до y_min = -x^2/4: "
          f"max відхилення {np.max(np.abs(sol2.sol(xt)[0] - y_branch(xt, 0))):.1e}")
    print("   Тобто чисельний метод «вибирає» один розв'язок і неєдиності не бачить.\n")


def main():
    print_analysis()
    fig, axs = plt.subplots(1, 2, figsize=(15, 6.2))

    # ---- (а) g(y) і g'(y) ----
    ax = axs[0]
    ys = np.linspace(-2.9, -1e-4, 2000)
    ax.plot(ys, g(ys), color="#1f77b4", lw=2.5, label="g(y) = −√(−y)")
    ax.plot(ys, g_prime(ys), color="#d62728", lw=2.5, label="g′(y) = 1 / (2√(−y))")
    ax.axvline(0, color="gray", lw=0.8)
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xlim(-3, 0.3)
    ax.set_ylim(-2.5, 6)
    ax.set_xlabel("y")
    ax.set_title("g неперервна при y ≤ 0, але g′(y) → +∞ при y → 0⁻\n(умова Ліпшиця порушується)")
    ax.legend(loc="upper left", fontsize=10)
    ax.grid(True, ls=":", lw=0.6)

    # ---- (б) сім'я розв'язків y_c ----
    ax = axs[1]
    x = np.linspace(-1.5, 3, 1000)
    cols = plt.cm.viridis(np.linspace(0, 0.85, 6))
    for c, col in zip((0.0, 0.4, 0.8, 1.2, 1.6, 2.0), cols):
        ax.plot(x, y_branch(x, c), color=col, lw=2.2, label=f"c = {c:.1f}")
        ax.plot(c, 0, "o", color=col, ms=6)
    ax.plot(x, np.zeros_like(x), color="black", lw=1.2, ls="--", label="y ≡ 0")
    ax.plot(0, 0, "o", color="black", ms=9, zorder=5)
    ax.set_xlim(-1.5, 3)
    ax.set_ylim(-2.3, 0.5)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Розв'язки задачі Коші y(0) = 0:\ny_c = 0 (x ≤ c), −(x − c)²/4 (x > c)")
    ax.legend(loc="lower left", fontsize=9)
    ax.grid(True, ls=":", lw=0.6)

    fig.suptitle("Варіант 9:  y′ = −√(−y),  y(0) = 0 — існування та неєдиність", fontsize=14)
    fig.tight_layout()
    if "--save" in sys.argv:
        fig.savefig("t1.png", dpi=150, bbox_inches="tight")
        print("Графік збережено у t1.png")
    else:
        plt.show()


if __name__ == "__main__":
    main()
