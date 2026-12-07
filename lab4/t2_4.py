"""
Лабораторна робота №4, варіант 9, частина 2.
Теорема Пеано та інтегральна воронка.
    y' = g(y) = -sqrt(-y),   K = {(x, y): x^2 + y^2 <= 8},   x0 = 0, y0 = 0.

Запуск:  python3 t2.py          (показати графік)
         python3 t2.py --save   (зберегти у t2.png)
"""
import sys
import numpy as np
import matplotlib
if "--save" in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Patch
from matplotlib.lines import Line2D

R = np.sqrt(8.0)                       # радіус круга K
X_HIT = np.sqrt(8 * np.sqrt(3) - 8)    # де y_min виходить на межу K
Y_HIT = -X_HIT**2 / 4


def g(y):
    return -np.sqrt(-y)


def y_branch(x, c):
    """Розв'язок, «зшитий» з y = 0 (x <= c) і y = -(x - c)^2 / 4 (x > c)."""
    x = np.asarray(x, dtype=float)
    return np.where(x <= c, 0.0, -(x - c) ** 2 / 4)


def y_max(x):
    return np.zeros_like(np.asarray(x, dtype=float))


def y_min(x):
    return y_branch(x, 0.0)


def print_analysis():
    print("=" * 72)
    print("ВАРІАНТ 9:  y' = -sqrt(-y),  K: x^2 + y^2 <= 8,  y(0) = 0")
    print("=" * 72)

    print("1) Умови теореми Пеано.")
    print("   g(y) = -sqrt(-y) визначена й неперервна при y <= 0.")
    print("   Робоча область: K0 = K ∩ {y <= 0} — замкнений нижній півкруг радіуса 2√2,")
    print("   обмежена й замкнена; M = max |g| на K0 = sqrt(2√2) ≈ "
          f"{np.sqrt(R):.4f}.")
    print("   Отже, умови теореми Пеано виконано — розв'язок задачі Коші існує.\n")

    print("2) Умова Ліпшиця порушується:")
    print("   g'(y) = 1 / (2 sqrt(-y)) → +∞ при y → 0-,")
    print("   тобто теорема Пікара в околі (0, 0) не застосовна.")
    for y in (-1e-2, -1e-4, -1e-6):
        print(f"   y = {y:.0e}: g'(y) = {1 / (2 * np.sqrt(-y)):.1f}")
    print()

    print("3) Розв'язки. Очевидний (особливий) розв'язок: y ≡ 0.")
    print("   При y < 0 відокремлюємо змінні: dy / sqrt(-y) = -dx")
    print("   -2 sqrt(-y) = -x + C  =>  sqrt(-y) = (x - c)/2,  x >= c")
    print("   y = -(x - c)^2 / 4,  x >= c.")
    print("   Розв'язки через (0, 0):")
    print("      y_c(x) = 0 при x <= c,   y_c(x) = -(x - c)^2/4 при x > c,   c >= 0.")
    print("   Ліворуч від 0 розв'язок єдиний: y' <= 0, тож y(x) >= y(0) = 0 при x < 0,")
    print("   а y <= 0, отже y ≡ 0 при x <= 0.\n")

    print("4) Межі інтегральної воронки:")
    print("   y_max(x) = 0                         (усі x)")
    print("   y_min(x) = 0 при x <= 0,  -x^2/4 при x > 0")
    print("   Фігура G = {(x, y) ∈ K: x >= 0, -x^2/4 <= y <= 0} ∪ {(x, 0): x < 0}.\n")

    print("5) Вихід y_min на межу K: x^2 + x^4/16 = 8  <=>  x^4 + 16x^2 - 128 = 0")
    print(f"   x^2 = -8 + 8√3  =>  x = {X_HIT:.6f},  y = -x^2/4 = 2 - 2√3 = {Y_HIT:.6f}")
    print(f"   Перевірка: x^2 + y^2 = {X_HIT**2 + Y_HIT**2:.10f}\n")

    # перевірка: кожна гілка задовольняє рівняння
    xs = np.linspace(-2.5, 2.5, 5001)
    h = 1e-6
    for c in (0.0, 0.5, 1.0, 1.5):
        dy = (y_branch(xs + h, c) - y_branch(xs - h, c)) / (2 * h)
        err = np.max(np.abs(dy - g(y_branch(xs, c))))
        print(f"   c = {c:.1f}: max |y' - g(y)| на [-2.5, 2.5] = {err:.1e}")
    print()


def main():
    print_analysis()
    fig, ax = plt.subplots(figsize=(11, 9))

    # область K і робоча частина K0
    ax.add_patch(Circle((0, 0), R, fill=False, ls="--", lw=1.6, color="black", zorder=2))
    th = np.linspace(np.pi, 2 * np.pi, 400)
    ax.fill(np.r_[R * np.cos(th)], np.r_[R * np.sin(th)], color="#f3f1ea", zorder=0)

    # фігура G (воронка) всередині K
    xs = np.linspace(0, X_HIT, 600)
    xr = np.linspace(X_HIT, R, 200)
    gx = np.r_[xs, xr, xr[::-1], xs[::-1]]
    gy = np.r_[y_min(xs), -np.sqrt(R**2 - xr**2), np.zeros_like(xr), np.zeros_like(xs)]
    ax.fill(gx, gy, color="#9ecae1", alpha=0.6, zorder=1)

    # проміжні розв'язки
    for c in (0.5, 1.0, 1.5, 2.0):
        x = np.linspace(-R, R, 1000)
        y = y_branch(x, c)
        m = x**2 + y**2 <= R**2
        ax.plot(x[m & (x > c)], y[m & (x > c)], color="#2ca02c", lw=1.4, ls="-", zorder=3)
        ax.plot(c, 0, "o", color="#2ca02c", ms=5, zorder=4)

    # максимальний і мінімальний розв'язки
    x = np.linspace(-R, R, 1000)
    ax.plot(x, y_max(x), color="#1f77b4", lw=3, zorder=4)
    xm = np.linspace(0, X_HIT, 500)
    ax.plot(xm, y_min(xm), color="#d62728", lw=3, zorder=5)
    ax.plot(X_HIT, Y_HIT, "s", color="#d62728", mec="black", ms=7, zorder=6)
    ax.annotate(f"({X_HIT:.3f}, {Y_HIT:.3f})", (X_HIT, Y_HIT), xytext=(10, -15),
                textcoords="offset points", fontsize=9)
    ax.plot(0, 0, "o", color="black", ms=8, zorder=6)

    ax.set_xlim(-3.2, 3.2)
    ax.set_ylim(-3.2, 3.2)
    ax.set_aspect("equal")
    ax.axhline(0, color="gray", lw=0.6, zorder=0)
    ax.axvline(0, color="gray", lw=0.6, zorder=0)
    ax.grid(True, ls=":", lw=0.6)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Варіант 9:  y' = −√(−y),  y(0) = 0 — інтегральна воронка в K", fontsize=13)
    ax.legend(handles=[
        Line2D([], [], color="black", ls="--", lw=1.6, label="межа K: x² + y² = 8"),
        Patch(color="#f3f1ea", label="K ∩ {y ≤ 0} — область визначення g"),
        Patch(color="#9ecae1", alpha=0.6, label="фігура G (інтегральна воронка)"),
        Line2D([], [], color="#1f77b4", lw=3, label="y_max(x) = 0"),
        Line2D([], [], color="#d62728", lw=3, label="y_min: 0 (x ≤ 0), −x²/4 (x > 0)"),
        Line2D([], [], color="#2ca02c", lw=1.4, marker="o", ms=5,
               label="y_c: 0 (x ≤ c), −(x − c)²/4 (x > c)"),
    ], loc="upper left", fontsize=9.5, framealpha=0.95)
    fig.tight_layout()
    if "--save" in sys.argv:
        fig.savefig("t2.png", dpi=150, bbox_inches="tight")
        print("Графік збережено у t2.png")
    else:
        plt.show()


if __name__ == "__main__":
    main()
