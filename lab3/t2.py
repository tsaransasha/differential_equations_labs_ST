"""
Лабораторна робота №3, задача 2, варіант 9.
Фазовий портрет системи
    x' = x + 4y,
    y' = x + y
(особлива точка — сідло).

Запуск:  python3 t2.py          (показати графік)
         python3 t2.py --save   (зберегти у t2.png)
"""
import sys
import numpy as np
import matplotlib
if "--save" in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.integrate import solve_ivp

A = np.array([[1.0, 4.0],
              [1.0, 1.0]])
R = 4.0          # межа вікна [-R, R]^2


def field(x, y):
    return x + 4 * y, x + y


def first_integral(x, y):
    """H(x, y) = (x + 2y)(x - 2y)^3 — стала вздовж траєкторій."""
    return (x + 2 * y) * (x - 2 * y) ** 3


def print_analysis():
    print("=" * 72)
    print("ЗАДАЧА 2, варіант 9: фазовий портрет  x' = x + 4y,  y' = x + y")
    print("=" * 72)
    print("1) Особлива точка: x + 4y = 0, x + y = 0  =>  (0, 0) (det A = -3 ≠ 0, єдина).")
    print("   λ1 = 3 > 0, λ2 = -1 < 0  =>  СІДЛО (нестійке).\n")

    print("2) Сепаратриси — прямі вздовж власних векторів:")
    print("   h1 = (2, 1), λ = 3:   y =  x/2 — нестійкий многовид (рух від O)")
    print("   h2 = (2, -1), λ = -1: y = -x/2 — стійкий многовид (рух до O)\n")

    print("3) Головні ізокліни:")
    print("   x' = 0 (вертикальні дотичні):   y = -x/4")
    print("   y' = 0 (горизонтальні дотичні): y = -x\n")

    print("4) Рівняння траєкторій. З загального розв'язку")
    print("   x + 2y = 4C1·e^{3t},  x - 2y = 4C2·e^{-t}")
    print("   => (x + 2y)(x - 2y)^3 = 256·C1·C2^3 = const.")
    print("   Перший інтеграл H(x, y) = (x + 2y)(x - 2y)^3.")
    # перевірка: dH/dt = H_x x' + H_y y' = 0
    xs, ys = np.random.default_rng(0).uniform(-3, 3, (2, 1000))
    u, v = xs + 2 * ys, xs - 2 * ys
    Hx = v**3 + 3 * u * v**2
    Hy = 2 * v**3 - 6 * u * v**2
    fx, fy = field(xs, ys)
    print(f"   перевірка: max |dH/dt| у 1000 випадкових точках = {np.max(np.abs(Hx*fx + Hy*fy)):.1e}")
    sol = solve_ivp(lambda t, z: A @ z, (0, 1), [1, 0.3], rtol=1e-12, atol=1e-14)
    H = first_integral(*sol.y)
    print(f"   уздовж чисельної траєкторії з (1, 0.3): H змінюється на {np.ptp(H)/abs(H[0]):.1e} (відн.)\n")

    print("5) Напрям руху: у точці (1, 0) вектор (1, 1); у точці (0, 1) вектор (4, 1).")
    print("   При t → +∞ траєкторії притискаються до y = x/2, при t → -∞ — до y = -x/2.\n")


def leave_box(t, z):
    return max(abs(z[0]), abs(z[1])) - 1.6 * R
leave_box.terminal = True


def trajectory(p):
    f = lambda t, z: A @ z
    fwd = solve_ivp(f, (0, 10), p, events=leave_box, max_step=0.02, rtol=1e-9)
    bwd = solve_ivp(f, (0, -10), p, events=leave_box, max_step=0.02, rtol=1e-9)
    return np.hstack([bwd.y[:, ::-1], fwd.y[:, 1:]])


def arrow_on(ax, xy, color):
    """Стрілка напрямку руху посередині траєкторії."""
    i = xy.shape[1] // 2
    inside = np.where(np.max(np.abs(xy), axis=0) < 0.85 * R)[0]
    if inside.size:
        i = inside[inside.size // 2]
    x0, y0 = xy[:, i]
    dx, dy = field(x0, y0)
    n = np.hypot(dx, dy)
    if n == 0:
        return
    ax.annotate("", xy=(x0 + 0.25 * dx / n, y0 + 0.25 * dy / n), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.5, mutation_scale=14),
                zorder=6)


def main():
    print_analysis()
    fig, ax = plt.subplots(figsize=(12, 10))

    # ---- поле напрямків ----
    gx, gy = np.meshgrid(np.linspace(-R, R, 23), np.linspace(-R, R, 23))
    u, v = field(gx, gy)
    n = np.hypot(u, v)
    n[n == 0] = 1
    ax.quiver(gx, gy, u / n, v / n, color="#9a9a9a", angles="xy",
              scale=34, width=0.0025, zorder=1)

    # ---- траєкторії ----
    starts = []
    for c in (0.3, 0.8, 1.5, 2.5):
        for s1 in (1, -1):
            for s2 in (1, -1):
                # точки на стійкій сепаратрисі, трохи зсунуті вбік
                starts.append(np.array([s1 * 2 * c * 1.4, -s1 * c * 1.4]) + s2 * 0.15 * np.array([2, 1]))
    for p in starts:
        xy = trajectory(p)
        ax.plot(xy[0], xy[1], color="#1f77b4", lw=1.4, zorder=3)
        arrow_on(ax, xy, "#1f77b4")

    # ---- сепаратриси ----
    t = np.linspace(-1.6 * R, 1.6 * R, 2)
    ax.plot(t, t / 2, color="#d62728", lw=2.8, zorder=4)
    ax.plot(t, -t / 2, color="#2ca02c", lw=2.8, zorder=4)
    for s in (1, -1):
        p = np.array([2.6 * s, 1.3 * s])           # нестійка: від O
        ax.annotate("", xy=p + 0.35 * p / np.hypot(*p), xytext=p,
                    arrowprops=dict(arrowstyle="-|>", color="#d62728", lw=2, mutation_scale=18), zorder=6)
        p = np.array([2.6 * s, -1.3 * s])          # стійка: до O
        ax.annotate("", xy=p - 0.35 * p / np.hypot(*p), xytext=p,
                    arrowprops=dict(arrowstyle="-|>", color="#2ca02c", lw=2, mutation_scale=18), zorder=6)

    # ---- головні ізокліни ----
    ax.plot(t, -t / 4, color="#9b30ff", lw=1.6, ls="--", zorder=2)
    ax.plot(t, -t, color="#ff7f0e", lw=1.6, ls="--", zorder=2)

    ax.plot(0, 0, "o", color="black", ms=9, zorder=7)
    ax.set_xlim(-R, R)
    ax.set_ylim(-R, R)
    ax.set_aspect("equal")
    ax.axhline(0, color="gray", lw=0.5, zorder=0)
    ax.axvline(0, color="gray", lw=0.5, zorder=0)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Задача 2, варіант 9: фазовий портрет  x' = x + 4y,  y' = x + y  (сідло)", fontsize=13)
    ax.legend(handles=[
        Line2D([], [], color="#9a9a9a", lw=1.2, label="поле напрямків"),
        Line2D([], [], color="#1f77b4", lw=1.4, label="фазові траєкторії: (x+2y)(x−2y)³ = C"),
        Line2D([], [], color="#d62728", lw=2.8, label="сепаратриса y = x/2 (λ = 3, від O)"),
        Line2D([], [], color="#2ca02c", lw=2.8, label="сепаратриса y = −x/2 (λ = −1, до O)"),
        Line2D([], [], color="#9b30ff", lw=1.6, ls="--", label="ізокліна x' = 0: y = −x/4"),
        Line2D([], [], color="#ff7f0e", lw=1.6, ls="--", label="ізокліна y' = 0: y = −x"),
        Line2D([], [], marker="o", color="black", ls="", ms=8, label="сідло (0, 0)"),
    ], loc="upper left", fontsize=9.5, framealpha=0.95)
    fig.tight_layout()
    if "--save" in sys.argv:
        fig.savefig("t2.png", dpi=150, bbox_inches="tight")
        print("Графік збережено у t2.png")
    else:
        plt.show()


if __name__ == "__main__":
    main()
