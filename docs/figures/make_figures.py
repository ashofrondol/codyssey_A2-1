"""docs/ 공부용 문서의 개념 설명용 그림을 생성하는 스크립트.

과제 결과물(outputs/)과는 별개다. 개념을 보여 주기 위해
과제에서 요구하는 실험과는 **다른 함수/값**을 일부러 사용한다.

실행:
    uv run python docs/figures/make_figures.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

np.random.seed(42)

OUT = Path(__file__).resolve().parent
_installed = {f.name for f in font_manager.fontManager.ttflist}
KOREAN_FONT = next(
    (f for f in ("AppleGothic", "NanumGothic", "Malgun Gothic") if f in _installed),
    "DejaVu Sans",
)
plt.rcParams.update(
    {
        "font.family": KOREAN_FONT,
        "axes.unicode_minus": False,
        "mathtext.fontset": "dejavusans",
        "figure.dpi": 130,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

BLUE, RED, GREEN, ORANGE, GRAY = "#378ADD", "#E24B4A", "#1D9E75", "#BA7517", "#888780"
PURPLE_ = "#7F77DD"


def save(fig, name):
    """그림을 docs/figures/<name>.png 로 저장하고 닫는다."""
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


def f_sq(x):
    """f(x) = x²"""
    return x**2


def fig_terrain():
    """2변수 함수를 '지형'으로 보는 법: 옆에서 본 3D 모습과 위에서 본 등고선 지도."""
    g = np.linspace(-3, 3, 80)
    X, Y = np.meshgrid(g, g)
    Z = X**2 + 3 * Y**2
    px, py = 2.0, 1.0
    pz = px**2 + 3 * py**2
    fig = plt.figure(figsize=(11, 4.4))
    a1 = fig.add_subplot(1, 2, 1, projection="3d", computed_zorder=False)
    a1.plot_surface(X, Y, Z, cmap="viridis", alpha=0.55, linewidth=0, zorder=1)
    a1.contour(X, Y, Z, levels=[1, 3, 6, 10, 15], zdir="z", offset=0, colors=GRAY, linewidths=0.8)
    a1.plot([px, px], [py, py], [0, pz], color=RED, lw=1.5, ls="--", zorder=3)
    a1.scatter([px], [py], [pz], color=RED, s=45, depthshade=False, zorder=4)
    a1.scatter([0], [0], [0], color="black", s=30, depthshade=False, zorder=4)
    a1.text2D(0.02, 0.95, f"빨간 점: 위치 ({px:.0f}, {py:.0f})의 높이 = {pz:.0f}\n검은 점: 가장 낮은 바닥 (0, 0)",
              transform=a1.transAxes, fontsize=9, color=RED, va="top")
    a1.set(xlabel="x (동서)", ylabel="y (남북)", zlabel="높이 f(x, y)",
           title="옆에서 본 모습: 그릇 모양의 지형")
    a1.view_init(elev=28, azim=-60)
    a2 = fig.add_subplot(1, 2, 2)
    cs = a2.contour(X, Y, Z, levels=[1, 3, 6, 10, 15], colors=GRAY, linewidths=1)
    a2.clabel(cs, fontsize=8, fmt="높이 %d")
    a2.plot(px, py, "o", color=RED)
    a2.annotate(f"위치 ({px:.0f}, {py:.0f})\n높이 {pz:.0f}", (px, py), xytext=(8, -26),
                textcoords="offset points", color=RED, fontsize=9)
    a2.plot(0, 0, "o", color="black")
    a2.annotate("바닥", (0, 0), xytext=(6, -12), textcoords="offset points", fontsize=9)
    a2.set_aspect("equal")
    a2.set(xlabel="x (동서)", ylabel="y (남북)",
           title="위에서 내려다본 지도: 등고선 = 높이가 같은 점을 이은 선")
    fig.suptitle("$f(x, y) = x^2 + 3y^2$ : (x, y)를 넣으면 높이 하나가 나오는 함수 = 지형", y=1.0)
    save(fig, "fig00a_terrain")


def _arrow(ax, x0, y0, dx, dy, color, label=None, lw=2.2):
    """원점 (x0, y0)에서 (dx, dy)만큼 가는 화살표를 그린다."""
    ax.annotate("", xy=(x0 + dx, y0 + dy), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=14))
    if label:
        ax.text(x0 + dx * 0.55, y0 + dy * 0.55, label, color=color, fontsize=10,
                ha="right", va="bottom")


def _grid_axes(ax, lim):
    """모눈과 x, y축이 있는 정사각형 좌표평면을 만든다."""
    ax.set(xlim=lim, ylim=lim, xticks=range(int(lim[0]), int(lim[1]) + 1),
           yticks=range(int(lim[0]), int(lim[1]) + 1))
    ax.grid(color="#dddddd", lw=0.6)
    ax.axhline(0, color=GRAY, lw=1)
    ax.axvline(0, color=GRAY, lw=1)
    ax.set_aspect("equal")


def fig_vector_basics():
    """벡터 = 화살표, 길이(norm), 단위벡터와 정규화, 벡터 덧셈."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
    a = axes[0]
    _grid_axes(a, (-0.5, 5))
    a.plot([0, 3], [0, 0], color=BLUE, ls="--", lw=1.4)
    a.plot([3, 3], [0, 4], color=GREEN, ls="--", lw=1.4)
    a.text(1.5, -0.35, "가로 성분 3", color=BLUE, ha="center", fontsize=9)
    a.text(3.15, 2, "세로 성분 4", color=GREEN, fontsize=9)
    _arrow(a, 0, 0, 3, 4, RED)
    a.text(1.0, 2.2, r"길이 = $\sqrt{3^2 + 4^2}$ = 5", color=RED, fontsize=10, ha="center", rotation=53)
    a.set_title("벡터 (3, 4) = 오른쪽 3, 위로 4 가는 화살표")

    a = axes[1]
    _grid_axes(a, (-1.5, 4.5))
    t = np.linspace(0, 2 * np.pi, 200)
    a.plot(np.cos(t), np.sin(t), color=GRAY, ls=":", lw=1.2)
    a.text(-1.35, -1.35, "길이 1인 원", color=GRAY, fontsize=9)
    _arrow(a, 0, 0, 3, 4, RED, lw=1.4)
    a.text(3.05, 4.05, "(3, 4)  길이 5", color=RED, fontsize=9)
    _arrow(a, 0, 0, 0.6, 0.8, ORANGE, lw=2.6)
    a.text(0.75, 0.55, "(0.6, 0.8)\n길이 1", color=ORANGE, fontsize=9)
    _arrow(a, 0, 0, 1, 0, BLUE, lw=2)
    a.text(1.05, -0.4, r"$\hat{\imath}$ = (1, 0)", color=BLUE, fontsize=9)
    _arrow(a, 0, 0, 0, 1, GREEN, lw=2)
    a.text(-1.35, 1.1, r"$\hat{\jmath}$ = (0, 1)", color=GREEN, fontsize=9)
    a.set_title("단위벡터 = 길이가 1인 화살표\n정규화: (3, 4) ÷ 5 = (0.6, 0.8), 방향은 그대로")

    a = axes[2]
    _grid_axes(a, (-0.5, 5))
    _arrow(a, 0, 0, 1, 2, BLUE, "(1, 2)  ")
    _arrow(a, 1, 2, 3, 1, GREEN)
    a.text(2.6, 2.75, "(3, 1)", color=GREEN, fontsize=10)
    _arrow(a, 0, 0, 4, 3, RED)
    a.text(2.6, 1.3, "(4, 3)", color=RED, fontsize=10)
    a.set_title("벡터 덧셈 = 화살표 이어 붙이기\n(1, 2) + (3, 1) = (4, 3)")
    save(fig, "fig00b_vector_basics")


def fig_dot_product():
    """내적 = (a의 길이) × (b의 그림자 길이). 각도에 따라 양수, 0, 음수가 된다."""
    a_vec = np.array([3.0, 0.0])
    cases = [(30, "같은 쪽 → 양수"), (90, "직각 → 0"), (150, "반대쪽 → 음수")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    for ax, (deg, desc) in zip(axes, cases):
        th = np.deg2rad(deg)
        b_vec = 2 * np.array([np.cos(th), np.sin(th)])
        dot = a_vec @ b_vec
        shadow = b_vec[0]  # a가 x축 방향이므로 그림자는 b의 x 성분
        ax.set(xlim=(-2.2, 3.6), ylim=(-0.9, 2.4), xticks=[], yticks=[])
        ax.set_aspect("equal")
        ax.axhline(0, color="#dddddd", lw=0.8)
        ax.plot([b_vec[0], b_vec[0]], [0, b_vec[1]], color=GRAY, ls=":", lw=1.2)
        ax.plot([0, shadow], [-0.25, -0.25], color=ORANGE, lw=5, solid_capstyle="butt")
        ax.text(shadow / 2, -0.6, f"그림자 {shadow:.2f}", color=ORANGE, ha="center", fontsize=9)
        _arrow(ax, 0, 0, *a_vec, BLUE)
        ax.text(3.0, 0.12, "a = (3, 0)", color=BLUE, ha="right", fontsize=9)
        _arrow(ax, 0, 0, *b_vec, RED)
        ax.text(b_vec[0], b_vec[1] + 0.12, f"b (길이 2, {deg}도)", color=RED, ha="left" if deg < 90 else ("center" if deg == 90 else "left"), fontsize=9)
        ax.set_title(f"{desc}\na · b = 3 × {shadow:.2f} = {dot:.2f}", fontsize=10)
    fig.suptitle("내적 = a의 길이 × (b가 a 방향에 드리운 그림자 길이)", fontsize=11)
    save(fig, "fig00d_dot_product")


def fig_trig():
    """삼각함수: 반지름 1인 원 위의 점 (cos θ, sin θ), 기울기 tan θ, 각도에 따른 그래프."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1, 1.4]})
    th = np.deg2rad(30)
    c, s = np.cos(th), np.sin(th)
    t = np.linspace(0, 2 * np.pi, 300)
    a1.plot(np.cos(t), np.sin(t), color=GRAY, ls=":", lw=1.2)
    a1.axhline(0, color=GRAY, lw=0.8)
    a1.axvline(0, color=GRAY, lw=0.8)
    a1.plot([0, c], [0, s], color="black", lw=2)
    a1.plot([0, c], [0, 0], color=BLUE, lw=5, solid_capstyle="butt")
    a1.plot([c, c], [0, s], color=ORANGE, lw=5, solid_capstyle="butt")
    a1.plot(c, s, "o", color="black", ms=7)
    a1.plot([0, 1.3], [0, 1.3 * np.tan(th)], color=GREEN, ls="--", lw=1.2)
    ts = np.linspace(0, th, 30)
    a1.plot(0.25 * np.cos(ts), 0.25 * np.sin(ts), color="black", lw=1)
    a1.text(0.28, 0.06, "θ = 30도", fontsize=9)
    a1.text(c / 2, -0.13, f"cos θ = {c:.3f}", color=BLUE, ha="center", fontsize=10)
    a1.text(c + 0.05, s / 2, f"sin θ = {s:.1f}", color=ORANGE, fontsize=10)
    a1.text(c + 0.03, s + 0.07, f"({c:.3f}, {s:.1f})", fontsize=9)
    a1.text(0.55, 0.82, f"tan θ = sin ÷ cos\n= {np.tan(th):.3f} (기울기)", color=GREEN, fontsize=9)
    a1.text(0.62, -0.62, "반지름 1", color=GRAY, fontsize=9)
    a1.set(xlim=(-1.25, 1.45), ylim=(-1.25, 1.25), xticks=[-1, 0, 1], yticks=[-1, 0, 1],
           title="반지름 1인 원 위의 점 = (cos θ, sin θ)")
    a1.set_aspect("equal")

    deg = np.linspace(0, 360, 361)
    a2.plot(deg, np.cos(np.deg2rad(deg)), color=BLUE, lw=2, label="cos θ (가로 위치)")
    a2.plot(deg, np.sin(np.deg2rad(deg)), color=ORANGE, lw=2, label="sin θ (세로 위치)")
    a2.axhline(0, color=GRAY, lw=0.8)
    for d in (30, 90, 180, 270):
        a2.axvline(d, color=GRAY, lw=0.6, ls=":")
    a2.plot(30, c, "o", color=BLUE)
    a2.plot(30, s, "o", color=ORANGE)
    a2.set(xticks=[0, 30, 90, 180, 270, 360], xlabel="각도 θ (도)", ylim=(-1.2, 1.2),
           title="각도를 바꾸면: 항상 -1 ~ 1 사이를 오르내린다")
    a2.legend(loc="lower left", fontsize=9)
    save(fig, "fig00g_trig")


def fig_trig_why():
    """삼각함수 값과 회전 행렬은 어디서 나오나: 특수 삼각형, 라디안, 기저 회전."""
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 10))

    # ① 정삼각형을 반으로 접기 -> 30도, 60도
    ax = axes[0, 0]
    h = np.sqrt(3) / 2
    ax.fill([0, 1, 0.5], [0, 0, h], color=GRAY, alpha=0.12)
    ax.plot([0, 1, 0.5, 0], [0, 0, h, 0], color=GRAY, lw=1.2, ls=":")
    ax.plot([0, 0.5, 0.5, 0], [0, 0, h, 0], color="black", lw=2)
    ax.plot([0.5, 0.5], [0, h], color=ORANGE, lw=4)
    ax.plot([0, 0.5], [0, 0], color=BLUE, lw=4)
    ax.plot([0.46, 0.46, 0.5], [0, 0.04, 0.04], color="black", lw=1)
    ax.text(0.15, h / 2 + 0.06, "빗변 1", fontsize=10, rotation=60, ha="center")
    ax.text(0.25, -0.08, "밑변 0.5", color=BLUE, ha="center", fontsize=10)
    ax.text(0.53, 0.28, "높이\n= √(1 - 0.25)\n= √0.75\n≈ 0.866", color=ORANGE, fontsize=10)
    ax.text(0.09, 0.03, "60도", fontsize=9)
    ax.text(0.42, h - 0.2, "30도", fontsize=9)
    ax.text(0.72, 0.62, "변이 모두 1인\n정삼각형의 절반", color=GRAY, fontsize=9)
    ax.set(xlim=(-0.1, 1.15), ylim=(-0.15, 1.0), xticks=[], yticks=[],
           title="① 정삼각형을 반으로 접으면\ncos 60도 = sin 30도 = 0.5, sin 60도 = cos 30도 = 0.866")
    ax.set_aspect("equal")
    ax.axis("off")

    # ② 직각이등변삼각형 -> 45도
    ax = axes[0, 1]
    a = 1 / np.sqrt(2)
    ax.fill([0, a, a], [0, 0, a], color=GRAY, alpha=0.12)
    ax.plot([0, a, a, 0], [0, 0, a, 0], color="black", lw=2)
    ax.plot([0, a], [0, 0], color=BLUE, lw=4)
    ax.plot([a, a], [0, a], color=ORANGE, lw=4)
    ax.plot([a - 0.04, a - 0.04, a], [0, 0.04, 0.04], color="black", lw=1)
    ax.text(0.27, 0.4, "빗변 1", fontsize=10, rotation=45, ha="center")
    ax.text(a / 2, -0.08, "a", color=BLUE, ha="center", fontsize=11)
    ax.text(a + 0.03, a / 2, "a", color=ORANGE, fontsize=11)
    ax.text(0.12, 0.03, "45도", fontsize=9)
    ax.text(0.02, 0.78, "두 변이 같다\n$a^2 + a^2 = 1^2$\n$2a^2 = 1$  →  a = √(1/2) ≈ 0.707",
            fontsize=10)
    ax.set(xlim=(-0.1, 1.15), ylim=(-0.15, 1.0), xticks=[], yticks=[],
           title="② 직각이등변삼각형이면\ncos 45도 = sin 45도 = 0.707")
    ax.set_aspect("equal")
    ax.axis("off")

    # ③ 라디안 = 반지름 1인 원의 호의 길이
    ax = axes[1, 0]
    t = np.linspace(0, 2 * np.pi, 300)
    ax.plot(np.cos(t), np.sin(t), color=GRAY, ls=":", lw=1.2)
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.axvline(0, color=GRAY, lw=0.8)
    ts = np.linspace(0, np.pi, 100)
    ax.plot(np.cos(ts), np.sin(ts), color=RED, lw=3)
    t1 = np.linspace(0, 1, 50)
    ax.plot(np.cos(t1), np.sin(t1), color=GREEN, lw=5)
    ax.plot([0, 1], [0, 0], color=GREEN, lw=2)
    ax.plot([0, np.cos(1)], [0, np.sin(1)], color=GREEN, lw=2)
    ax.text(0.5, -0.12, "반지름 1", color=GREEN, ha="center", fontsize=9)
    ax.text(1.0, 0.55, "호의 길이 1\n= 1 라디안 (≈ 57.3도)", color=GREEN, fontsize=9)
    ax.text(-1.25, 0.8, "반 바퀴의 호 길이\n= 둘레 2π의 절반 = π ≈ 3.14\n→ 180도 = π 라디안", color=RED, fontsize=9)
    ax.set(xlim=(-1.4, 1.9), ylim=(-1.25, 1.25), xticks=[-1, 0, 1], yticks=[-1, 0, 1],
           title="③ 라디안: 각도를 \"원 위를 걸은 거리\"로 잰다")
    ax.set_aspect("equal")

    # ④ 회전 행렬 = 돌린 î, ĵ
    ax = axes[1, 1]
    th = np.deg2rad(30)
    c, s_ = np.cos(th), np.sin(th)
    ax.plot(np.cos(t), np.sin(t), color=GRAY, ls=":", lw=1.2)
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.axvline(0, color=GRAY, lw=0.8)
    for (x, y), col, ls in [((1, 0), BLUE, ":"), ((0, 1), ORANGE, ":"), ((c, s_), BLUE, "-"), ((-s_, c), ORANGE, "-")]:
        ax.annotate("", (x, y), (0, 0), arrowprops=dict(arrowstyle="-|>", color=col, lw=2.2 if ls == "-" else 1.2,
                                                         ls=ls, alpha=1 if ls == "-" else 0.6))
    ax.text(1.03, -0.12, "$\\hat{i}$ = (1, 0)", color=BLUE, fontsize=9, alpha=0.8)
    ax.text(0.05, 1.08, "$\\hat{j}$ = (0, 1)", color=ORANGE, fontsize=9, alpha=0.8)
    ax.text(c + 0.04, s_ + 0.02, f"돌린 $\\hat{{i}}$ = (cos θ, sin θ)\n= ({c:.3f}, {s_:.1f})", color=BLUE, fontsize=9)
    ax.text(-s_ - 1.0, c + 0.12, f"돌린 $\\hat{{j}}$ = (-sin θ, cos θ)\n= (-{s_:.1f}, {c:.3f})", color=ORANGE, fontsize=9)
    ax.text(-1.4, -1.55, "R(θ)의 첫째 열 = 돌린 $\\hat{i}$, 둘째 열 = 돌린 $\\hat{j}$\n"
            "R(30도) = [[0.866, -0.5], [0.5, 0.866]]", fontsize=9.5)
    ax.set(xlim=(-1.45, 1.75), ylim=(-1.7, 1.35), xticks=[-1, 0, 1], yticks=[-1, 0, 1],
           title="④ 회전 행렬: 두 기저벡터를 θ = 30도 돌린 결과가 열이 된다")
    ax.set_aspect("equal")
    save(fig, "fig00i_trig_why")


def fig_e_number():
    """e가 나오는 곳: ① 복리 (1 + 1/n)^n의 극한 ② e^x는 높이와 기울기가 같다."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4))
    n = np.unique(np.logspace(0, 4, 60).astype(int))
    a1.plot(n, (1 + 1 / n) ** n, "o-", color=BLUE, ms=3, lw=1.5)
    a1.axhline(np.e, color=RED, ls="--", lw=1.2)
    a1.text(1.2, np.e + 0.03, "e = 2.71828...", color=RED, fontsize=10)
    for k in (1, 2, 12, 365):
        a1.annotate(f"n={k}: {(1 + 1 / k) ** k:.3f}", xy=(k, (1 + 1 / k) ** k),
                    xytext=(k * 2.2, (1 + 1 / k) ** k - 0.15), fontsize=8, color=GRAY,
                    arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.6))
    a1.set_xscale("log")
    a1.set(xlabel="1년을 몇 번으로 나눠 이자를 붙이나 (n)", ylabel="1년 뒤 금액 (원금 1)",
           ylim=(1.8, 2.85), title="연 100% 이자를 잘게 나눠 붙이면 e에 다가간다")

    x = np.linspace(-2, 2, 200)
    a2.plot(x, np.exp(x), color=BLUE, lw=2.2, label="$e^x$")
    for x0, c in [(0, GREEN), (1, ORANGE)]:
        y0 = np.exp(x0)
        xs = np.linspace(x0 - 1, x0 + 0.8, 10)
        a2.plot(xs, y0 + y0 * (xs - x0), color=c, ls="--", lw=1.4)
        a2.plot(x0, y0, "o", color=c)
        a2.text(x0 - 0.15, y0 + 0.35, f"x={x0}: 높이 {y0:.2f}, 기울기 {y0:.2f}", color=c,
                fontsize=9, ha="right")
    a2.set(xlabel="x", ylabel="y", ylim=(-0.5, 7.4),
           title="$e^x$는 어느 점에서나 높이 = 기울기\n→ 미분해도 자기 자신 ($(e^x)' = e^x$)")
    a2.legend(loc="upper left")
    save(fig, "fig00e_e_number")


def fig_mse():
    """MSE = 오차를 한 변으로 하는 정사각형 넓이의 평균."""
    x = np.array([1.0, 2.0, 3.0])
    y = np.array([4.0, 4.0, 9.0])
    y_hat = 2 * x + 1
    err = y - y_hat
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 4.6))
    xs = np.linspace(0.5, 3.8, 50)
    for ax in (a1, a2):
        ax.plot(xs, 2 * xs + 1, color=BLUE, lw=2, label=r"예측 $\hat{y}$ = 2x + 1")
        ax.plot(x, y, "o", color=RED, ms=7, label="정답 y", zorder=5)
        ax.set(xlim=(0.4, 5.0), ylim=(1.5, 10), xlabel="x", ylabel="y")
        ax.set_aspect("equal")
    for xi, yi, yh, e in zip(x, y, y_hat, err):
        a1.plot([xi, xi], [yh, yi], color=ORANGE, lw=2)
        a1.text(xi + 0.1, (yi + yh) / 2, f"오차 {e:+.0f}", color=ORANGE, fontsize=9, va="center")
        a2.add_patch(plt.Rectangle((xi, min(yi, yh)), abs(e), abs(e), color=ORANGE, alpha=0.35))
        a2.text(xi + abs(e) + 0.08, (yi + yh) / 2, f"넓이 {e**2:.0f}", color=ORANGE, fontsize=9,
                va="center")
    a1.set_title(f"오차 = 정답 - 예측: {err[0]:+.0f}, {err[1]:+.0f}, {err[2]:+.0f}\n"
                 "그냥 더하면 +1과 -1이 지워진다")
    a2.set_title(f"제곱 = 오차를 한 변으로 하는 정사각형 넓이\n"
                 f"MSE = (1 + 1 + 4) ÷ 3 = {np.mean(err**2):.0f}")
    a1.legend(loc="lower right", fontsize=9)
    save(fig, "fig00f_mse")


def fig_secant_tangent():
    """할선이 h → 0 일 때 접선에 다가가는 모습."""
    x = np.linspace(-0.3, 4.8, 300)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(x, f_sq(x), color="black", lw=2, label="곡선 $y=x^2$")
    xs = np.linspace(1.5, 4.8, 2)
    ax.plot(xs, 9 + 6 * (xs - 3), color=BLUE, lw=2, label="접선 (기울기 6)")
    for h, a in [(1.0, 1.0), (0.5, 0.6), (0.1, 0.35)]:
        s = (f_sq(3 + h) - 9) / h
        ax.plot(xs, 9 + s * (xs - 3), color=RED, lw=1.5, alpha=a,
                label=f"할선 h={h} (기울기 {s:.1f})")
        ax.plot(3 + h, f_sq(3 + h), "o", color=RED, alpha=a)
    ax.plot(3, 9, "o", color="black")
    ax.annotate("(3, 9)", (3, 9), xytext=(-42, 8), textcoords="offset points")
    ax.set(xlim=(-0.3, 4.8), ylim=(-1, 24), xlabel="x", ylabel="y",
           title="h를 줄이면 할선(빨강)이 접선(파랑)에 다가간다")
    ax.legend(fontsize=9, loc="upper left")
    save(fig, "fig01_secant_tangent")


def fig_zoom_tangent():
    """곡선을 한 점 주변으로 확대할수록 직선(접선)처럼 보인다."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0))
    for ax, w in zip(axes, [2.0, 0.5, 0.05]):
        x = np.linspace(3 - w, 3 + w, 300)
        ax.plot(x, f_sq(x), color="black", lw=2.5, label="곡선 $y=x^2$")
        ax.plot(x, 9 + 6 * (x - 3), color=BLUE, lw=1.5, ls="--", label="기울기 6인 직선")
        ax.plot(3, 9, "o", color=RED, zorder=5)
        ax.set(xlim=(3 - w, 3 + w), xlabel="x", ylabel="y",
               title=f"x = {3 - w:g} ~ {3 + w:g} 구간을 확대")
        ax.legend(fontsize=9, loc="upper left")
    axes[2].annotate("곡선과 직선이\n거의 구별되지 않는다", (3.02, 9.12), xytext=(3.005, 8.75),
                     fontsize=9, color=RED, arrowprops=dict(arrowstyle="->", color=RED))
    fig.suptitle("점 (3, 9) 주변을 확대할수록 곡선이 기울기 6인 직선처럼 보인다 "
                 "= 한 점에서의 기울기", y=1.03)
    save(fig, "fig01b_zoom_tangent")


def fig_three_differences():
    """전방·후방·중심차분 할선을 접선과 비교."""
    x = np.linspace(1.2, 4.6, 300)
    xs = np.array([1.4, 4.6])
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(x, f_sq(x), color="black", lw=2, label="곡선 $y=x^2$")
    ax.plot(xs, 9 + 6 * (xs - 3), color=BLUE, lw=3, alpha=0.5, label="접선: 기울기 6")
    ax.plot([3, 4], [9, 16], "-o", color=RED, lw=2, label="전방차분 (3→4): 기울기 7")
    ax.plot([2, 3], [4, 9], "-o", color=GREEN, lw=2, label="후방차분 (2→3): 기울기 5")
    ax.plot([2, 4], [4, 16], "--o", color=ORANGE, lw=2, label="중심차분 (2→4): 기울기 6")
    ax.set(xlabel="x", ylabel="y", title="x=3, h=1 일 때 세 가지 차분")
    ax.legend(fontsize=9, loc="upper left")
    save(fig, "fig02_three_differences")


def fig_h_error():
    """h 크기에 따른 오차: 절단 오차 vs 반올림 오차 (f = sin, x = 1)."""
    hs = np.logspace(-16, 0, 200)
    x0, true = 1.0, np.cos(1.0)
    fwd = np.abs((np.sin(x0 + hs) - np.sin(x0)) / hs - true)
    cen = np.abs((np.sin(x0 + hs) - np.sin(x0 - hs)) / (2 * hs) - true)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.loglog(hs, fwd + 1e-18, color=RED, label="전방차분 오차")
    ax.loglog(hs, cen + 1e-18, color=ORANGE, label="중심차분 오차")
    ax.set(xlabel="h (로그 스케일)", ylabel="|근사값 - 정답| (로그 스케일)",
           title="h가 너무 커도, 너무 작아도 오차가 커진다  ($f(x)=\\sin x$, x=1)")
    ax.text(1e-15, 1e-11, "반올림 오차 구간\n(너무 작은 h)", fontsize=9, color=GRAY)
    ax.text(2e-3, 1e-10, "절단 오차 구간\n(너무 큰 h)", fontsize=9, color=GRAY)
    ax.set_ylim(1e-13, 10)
    exp_fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"1e{int(round(np.log10(v)))}")
    ax.xaxis.set_major_formatter(exp_fmt)
    ax.yaxis.set_major_formatter(exp_fmt)
    ax.legend(fontsize=9, loc="upper center")
    save(fig, "fig03_h_error")


def fig_gradient_contour():
    """f(x,y) = x² + 3y² 의 등고선과 gradient 화살표 (등고선에 수직)."""
    g = np.linspace(-3, 3, 200)
    X, Y = np.meshgrid(g, g)
    Z = X**2 + 3 * Y**2
    fig, ax = plt.subplots(figsize=(5.4, 5.0))
    cs = ax.contour(X, Y, Z, levels=[1, 3, 6, 10, 15], colors=GRAY, linewidths=1)
    ax.clabel(cs, fontsize=8)
    pts = []
    for c, ts in [(3, [0.3, 1.9, 3.6, 5.2]), (6, [1.0, 2.7, 4.4, 5.9])]:
        for t in ts:
            pts.append([np.sqrt(c) * np.cos(t), np.sqrt(c / 3) * np.sin(t)])
    pts = np.array(pts)
    gx, gy = 2 * pts[:, 0], 6 * pts[:, 1]
    norm = np.hypot(gx, gy)
    ax.quiver(pts[:, 0], pts[:, 1], gx / norm, gy / norm, color=RED, scale=8, width=0.008)
    ax.plot(pts[:, 0], pts[:, 1], "o", color=RED, ms=4)
    ax.set_aspect("equal")
    ax.set(xlabel="x", ylabel="y",
           title="$f(x,y)=x^2+3y^2$ 의 gradient(빨강)\n등고선에 수직 = 가장 가파르게 오르는 방향")
    save(fig, "fig04_gradient_contour")


def fig_linear_transform():
    """격자와 단위 정사각형이 행렬에 의해 어떻게 변하는지."""
    th = np.deg2rad(30)
    mats = [
        ("변환 없음 (I)", np.eye(2)),
        ("회전 30°", np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])),
        ("스케일 (1.5, 0.5)", np.array([[1.5, 0], [0, 0.5]])),
        ("전단 k=1", np.array([[1, 1], [0, 1]])),
    ]
    sq = np.array([[0, 1, 1, 0, 0], [0, 0, 1, 1, 0]], dtype=float)
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.4))
    for ax, (name, A) in zip(axes, mats):
        for t in np.linspace(-2, 2, 9):
            for line in (np.array([[t, t], [-2, 2]]), np.array([[-2, 2], [t, t]])):
                l2 = A @ line
                ax.plot(l2[0], l2[1], color=GRAY, lw=0.6, alpha=0.6)
        s2 = A @ sq
        ax.fill(s2[0], s2[1], color=BLUE, alpha=0.35)
        ax.plot(s2[0], s2[1], color=BLUE, lw=1.5)
        ax.annotate("", A[:, 0], (0, 0), arrowprops=dict(arrowstyle="->", color=RED, lw=2))
        ax.annotate("", A[:, 1], (0, 0), arrowprops=dict(arrowstyle="->", color=GREEN, lw=2))
        ax.set(xlim=(-2.2, 2.2), ylim=(-2.2, 2.2), title=f"{name}\ndet = {np.linalg.det(A):.2f}")
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.suptitle("행렬은 공간 전체를 변형한다 — 파란 정사각형(넓이 1)의 새 넓이 = |det|", y=1.02)
    save(fig, "fig05_linear_transform")


def fig_eigenvectors():
    """A=[[2,1],[1,2]] 에서 대부분의 벡터는 방향이 바뀌지만 고유벡터는 그대로."""
    A = np.array([[2.0, 1.0], [1.0, 2.0]])
    angs = np.deg2rad(np.arange(0, 180, 22.5))
    fig, ax = plt.subplots(figsize=(5.4, 5.0))
    for a in angs:
        v = np.array([np.cos(a), np.sin(a)])
        Av = A @ v
        eig = np.isclose(abs(np.cos(a - np.pi / 4)), 1) or np.isclose(abs(np.cos(a + np.pi / 4)), 1)
        c = RED if eig else GRAY
        ax.annotate("", v, (0, 0), arrowprops=dict(arrowstyle="->", color=c, lw=1.2, alpha=0.6))
        ax.annotate("", Av, (0, 0), arrowprops=dict(arrowstyle="->", color=c, lw=2 if eig else 1))
    for d, lam in [((1, 1), 3), ((-1, 1), 1)]:
        d = np.array(d) / np.sqrt(2)
        ax.plot([-3.2 * d[0], 3.2 * d[0]], [-3.2 * d[1], 3.2 * d[1]], ":", color=RED, lw=1)
        ax.text(*(d * 2.25 * (1 if lam == 3 else 1.6)), f"λ={lam}", color=RED)
    ax.set(xlim=(-3.3, 3.3), ylim=(-0.5, 3.3),
           title="$A=[[2,1],[1,2]]$: 얇은 화살표 v → 굵은 화살표 Av\n빨강(고유벡터)만 같은 직선 위에 남는다")
    ax.set_aspect("equal")
    save(fig, "fig06_eigenvectors")


def fig_eigen_uses():
    """고유값이 쓰이는 곳: 반복의 운명(λ^n), 장기 비율(마르코프 체인), 데이터의 주된 방향(PCA)."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))

    a = axes[0]
    n = np.arange(0, 21)
    for lam, c in [(1.2, RED), (1.0, GRAY), (0.8, BLUE)]:
        a.plot(n, lam**n, "-o", ms=3, color=c, label=f"λ = {lam}: " + ("폭발" if lam > 1 else "유지" if lam == 1 else "소멸"))
    a.set(xlabel="곱한 횟수 n", ylabel="길이 배율 $\\lambda^n$", ylim=(0, 10),
          title="같은 행렬을 n번 곱하면\n고유벡터 방향은 $\\lambda^n$ 배가 된다")
    a.legend(fontsize=9)

    a = axes[1]
    P = np.array([[0.9, 0.5], [0.1, 0.5]])
    for v0, c, lab in [((1.0, 0.0), ORANGE, "첫날 맑음"), ((0.0, 1.0), BLUE, "첫날 비")]:
        v = np.array(v0)
        ys = [v[0]]
        for _ in range(12):
            v = P @ v
            ys.append(v[0])
        a.plot(range(13), ys, "-o", ms=3, color=c, label=lab)
    a.axhline(5 / 6, color=RED, ls="--", lw=1.2, label="고유값 1의 고유벡터: 5/6")
    a.set(xlabel="날짜", ylabel="맑을 확률", ylim=(0, 1.05),
          title="날씨 모델: 출발이 달라도\n결국 같은 비율(고유벡터)에 도착한다")
    a.legend(fontsize=9, loc="lower right")

    a = axes[2]
    h = np.random.normal(170, 7, 200)
    w = 0.9 * (h - 170) + 65 + np.random.normal(0, 4, 200)
    X = np.c_[h, w]
    m = X.mean(axis=0)
    lam, U = np.linalg.eigh(np.cov(X.T))
    a.scatter(X[:, 0], X[:, 1], s=8, color=GRAY, alpha=0.6)
    for i, c in [(1, RED), (0, GREEN)]:
        d = U[:, i] * 2 * np.sqrt(lam[i])
        a.annotate("", m + d, m, arrowprops=dict(arrowstyle="-|>", color=c, lw=2.5))
    ratio = lam[1] / lam.sum()
    a.text(0.03, 0.97, f"빨강: 가장 큰 고유값 방향 (퍼짐의 {ratio:.0%})\n초록: 두 번째 방향 (퍼짐의 {1 - ratio:.0%})",
           transform=a.transAxes, va="top", fontsize=9)
    a.set(xlabel="키 (cm)", ylabel="몸무게 (kg)",
          title="PCA: 데이터가 가장 많이 퍼진 방향\n= 가장 큰 고유값의 고유벡터")
    a.set_aspect("equal")
    save(fig, "fig07_eigen_uses")


def fig_svd_rank():
    """합성 이미지의 rank-k 근사와 특이값 크기."""
    n = 48
    yy, xx = np.mgrid[0:n, 0:n] / n
    img = 0.5 * xx + 0.3 * np.sin(6 * yy)
    img += ((xx - 0.6) ** 2 + (yy - 0.4) ** 2 < 0.04) * 0.6
    img += np.random.rand(n, n) * 0.05
    U, S, Vt = np.linalg.svd(img, full_matrices=False)
    fig, axes = plt.subplots(1, 5, figsize=(13, 2.9))
    for ax, k in zip(axes[:4], [1, 3, 8, n]):
        rec = U[:, :k] @ np.diag(S[:k]) @ Vt[:k]
        ax.imshow(rec, cmap="gray")
        ax.set_title(f"k = {k}" + (" (원본)" if k == n else ""))
        ax.axis("off")
    axes[4].bar(np.arange(1, 16), S[:15], color=BLUE)
    axes[4].set(title="특이값 $\\sigma$ (앞의 15개)", xlabel="순서")
    fig.suptitle("SVD: 큰 특이값 몇 개만 남겨도 이미지의 대부분이 복원된다 (48×48 합성 이미지)", y=1.04)
    save(fig, "fig08_svd_rank")


def fig_lr_1d():
    """1차원 f(x)=x² 에서 학습률에 따른 경사하강 경로."""
    x = np.linspace(-5, 5, 300)
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2), sharey=True)
    for ax, lr in zip(axes, [0.05, 0.3, 0.9, 1.05]):
        ax.plot(x, x**2, color="black", lw=1.5)
        p = [4.0]
        for _ in range(8):
            p.append(p[-1] - lr * 2 * p[-1])
        p = np.array(p)
        ax.plot(p, p**2, "-o", color=RED, ms=4, lw=1)
        state = {0.05: "느리게 수렴", 0.3: "빠르게 수렴", 0.9: "진동하며 수렴", 1.05: "발산"}[lr]
        ax.set(title=f"lr = {lr}: {state}", xlim=(-5.5, 5.5), ylim=(-1, 30), xlabel="x")
    axes[0].set_ylabel("f(x) = x²")
    fig.suptitle("학습률(lr)에 따라 같은 출발점(x=4)에서도 결과가 완전히 달라진다 (8번 이동)", y=1.04)
    save(fig, "fig09_lr_1d")


def fig_network():
    """2-2-1 신경망 구조도."""
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    L = {"x1": (0, 1.6), "x2": (0, 0.4), "h1": (2.4, 1.6), "h2": (2.4, 0.4), "y": (4.8, 1.0)}
    for a in ("x1", "x2"):
        for b in ("h1", "h2"):
            ax.plot(*zip(L[a], L[b]), color=BLUE, lw=1.2)
    for b in ("h1", "h2"):
        ax.plot(*zip(L[b], L["y"]), color=ORANGE, lw=1.2)
    labels = {"x1": "$x_1$", "x2": "$x_2$", "h1": "$z^{(1)}_1 \\to a_1$",
              "h2": "$z^{(1)}_2 \\to a_2$", "y": "$z_2 \\to \\hat{y}$"}
    for k, (px, py) in L.items():
        ax.add_patch(plt.Circle((px, py), 0.28, color="white", ec="black", zorder=3))
        ax.text(px, py - 0.5, labels[k], ha="center", fontsize=10)
    ax.text(1.2, 2.05, "$W_1$ (2×2), $b_1$", ha="center", color=BLUE)
    ax.text(3.6, 1.75, "$W_2$ (2,), $b_2$", ha="center", color=ORANGE)
    for px, t in [(0, "입력층 x\nshape (2,)"), (2.4, "은닉층 (sigmoid)\nshape (2,)"),
                  (4.8, "출력층 (sigmoid)\nscalar")]:
        ax.text(px, -0.65, t, ha="center", fontsize=9, color=GRAY)
    ax.set(xlim=(-0.8, 5.6), ylim=(-1.1, 2.4))
    ax.axis("off")
    ax.set_title("2층 신경망: 입력 2개 → 은닉 2개 → 출력 1개")
    save(fig, "fig11_network")


def fig_sigmoid_bce():
    """sigmoid와 그 도함수, BCE 손실 곡선."""
    z = np.linspace(-6, 6, 300)
    s = 1 / (1 + np.exp(-z))
    p = np.linspace(0.01, 0.99, 300)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
    a1.plot(z, s, color=BLUE, lw=2, label="$\\sigma(z)$")
    a1.plot(z, s * (1 - s), color=ORANGE, lw=2, label="$\\sigma'(z)=\\sigma(1-\\sigma)$")
    a1.set(xlabel="z", title="sigmoid: 어떤 수든 0~1 사이로 눌러 준다")
    a1.legend()
    a2.plot(p, -np.log(p), color=GREEN, lw=2, label="정답 y=1 일 때: $-\\log\\hat{y}$")
    a2.plot(p, -np.log(1 - p), color=RED, lw=2, label="정답 y=0 일 때: $-\\log(1-\\hat{y})$")
    a2.set(xlabel="예측 확률 $\\hat{y}$", ylabel="손실 L", ylim=(0, 4.7),
           title="BCE: 틀린 쪽으로 확신할수록 손실이 폭발한다")
    a2.legend()
    save(fig, "fig12_sigmoid_bce")


def fig_normal_mse():
    """정규분포 PDF와, 음의 로그우도가 오차의 제곱(포물선)이 되는 모습."""
    e = np.linspace(-4, 4, 300)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
    for sig, c in [(1, BLUE), (2, ORANGE)]:
        pdf = np.exp(-(e**2) / (2 * sig**2)) / np.sqrt(2 * np.pi * sig**2)
        a1.plot(e, pdf, color=c, lw=2, label=f"$\\sigma$ = {sig}")
        a2.plot(e, -np.log(pdf), color=c, lw=2, label=f"$\\sigma$ = {sig}")
    a1.set(xlabel="오차 $\\varepsilon = y - f(x)$", ylabel="확률밀도 $p(\\varepsilon)$",
           title="오차가 정규분포를 따른다고 가정하면")
    a2.set(xlabel="오차 $\\varepsilon = y - f(x)$", ylabel="$-\\log p(\\varepsilon)$",
           title="$-\\log$ 확률은 $\\varepsilon^2$ 모양(포물선) → MSE")
    a1.legend()
    a2.legend()
    save(fig, "fig13_normal_mse")


def fig_softmax():
    """점수(logit)가 softmax를 거쳐 확률로 바뀌는 모습."""
    z = np.array([2.0, 1.0, 0.1])
    p = np.exp(z - z.max())
    p /= p.sum()
    names = ["고양이", "개", "새"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.2))
    a1.bar(names, z, color=GRAY)
    a1.set(title="모델의 원점수 z (아무 실수)")
    a2.bar(names, p, color=BLUE)
    for i, v in enumerate(p):
        a2.text(i, v + 0.02, f"{v:.2f}", ha="center")
    a2.set(title=f"softmax(z): 모두 양수, 합 = {p.sum():.1f}", ylim=(0, 1))
    save(fig, "fig14_softmax")



def fig_landscape_problems():
    """경사하강법이 어려워하는 지형: 지역 최솟값, 안장점, 그 근처의 평탄 구간."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    a = axes[0]
    f = lambda x: x**4 - 3 * x**2 + x
    g = lambda x: 4 * x**3 - 6 * x + 1
    xs = np.linspace(-2.1, 2.1, 400)
    a.plot(xs, f(xs), color="black", lw=2)
    for x0, c in [(2.0, RED), (-2.0, BLUE)]:
        x, path = x0, [x0]
        for _ in range(60):
            x -= 0.02 * g(x)
            path.append(x)
        path = np.array(path)
        a.plot(path, f(path), "o-", color=c, ms=3, lw=1, label=f"시작 x = {x0:+.0f} → x = {x:.2f}")
    a.annotate("지역 최솟값\n(local minimum)", (1.13, f(1.13)), xytext=(0.3, 2.5), fontsize=9,
               arrowprops=dict(arrowstyle="->", color=RED), color=RED)
    a.annotate("전역 최솟값\n(global minimum)", (-1.30, f(-1.30)), xytext=(-1.0, 1.5), fontsize=9,
               arrowprops=dict(arrowstyle="->", color=BLUE), color=BLUE)
    a.set(xlabel="x", ylabel="f(x)", ylim=(-4.5, 6),
          title="지역 최솟값: 출발점에 따라 다른 골짜기에 갇힌다")
    a.legend(fontsize=8, loc="upper center")

    h = lambda p: p[0] ** 2 + p[1] ** 4 / 4 - p[1] ** 2 / 2
    dh = lambda p: np.array([2 * p[0], p[1] ** 3 - p[1]])
    rng = np.random.RandomState(0)
    runs = []
    for label, start, noise, c in [("GD, 시작 y = 0", (2.0, 0.0), 0.0, GRAY),
                                   ("GD, 시작 y = 0.0001", (2.0, 1e-4), 0.0, BLUE),
                                   ("잡음 있는 GD (SGD 흉내)", (2.0, 0.0), 0.05, GREEN)]:
        p = np.array(start)
        path = [p.copy()]
        for _ in range(120):
            p = p - 0.1 * (dh(p) + noise * rng.randn(2))
            path.append(p.copy())
        runs.append((label, np.array(path), c))
    a = axes[1]
    gx, gy = np.meshgrid(np.linspace(-2.2, 2.2, 300), np.linspace(-1.6, 1.6, 300))
    a.contour(gx, gy, h(np.array([gx, gy])), levels=15, colors=GRAY, linewidths=0.6, alpha=0.7)
    for label, path, c in runs:
        a.plot(path[:, 0], path[:, 1], "-", color=c, lw=1.6, label=label)
    a.plot(0, 0, "X", color=RED, ms=10)
    a.annotate("안장점 (saddle point)\n기울기 0이지만 최솟값이 아님", (0, 0), xytext=(-2.1, -1.45),
               fontsize=9, color=RED, arrowprops=dict(arrowstyle="->", color=RED))
    a.plot([0, 0], [-1, 1], "*", color="black", ms=10)
    a.set(xlabel="x", ylabel="y", title=r"$f = x^2 + y^4/4 - y^2/2$: 안장점 (0, 0), 최솟값 (0, ±1)")
    a.set_aspect("equal")
    a.legend(fontsize=8, loc="upper left")

    a = axes[2]
    for label, path, c in runs:
        a.plot([h(p) for p in path], color=c, lw=1.6, label=label)
    a.axhline(0, color=RED, ls=":", lw=1)
    a.text(60, 0.08, "안장점의 높이 0에서 오래 머무는 구간\n= 평탄 구간 (plateau)", color=RED, fontsize=9)
    a.axhline(-0.25, color="black", ls=":", lw=1)
    a.text(2, -0.23, "최솟값 -0.25", fontsize=9)
    a.set(xlabel="걸음 수", ylabel="f", ylim=(-0.3, 1.2),
          title="손실 그래프: 멈춘 것처럼 보이다가 갑자기 떨어진다")
    a.legend(fontsize=8)
    save(fig, "fig10_landscape_problems")


def fig_xor():
    """XOR: 직선 하나로는 못 나누지만, 은닉층이 공간을 바꾸면 직선 하나로 나눌 수 있다."""
    sig = lambda z: 1 / (1 + np.exp(-z))
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    y = np.array([0, 1, 1, 0])
    W1 = np.array([[20.0, 20.0], [-20.0, -20.0]])  # h1 ≈ OR, h2 ≈ NAND
    b1 = np.array([-10.0, 30.0])
    W2 = np.array([20.0, 20.0])                     # 출력 ≈ AND(h1, h2)
    b2 = -30.0
    H = sig(X @ W1.T + b1)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

    def points(ax, P, title, xl, yl):
        for (px, py), t in zip(P, y):
            ax.scatter(px, py, s=160, marker="o" if t else "X", color=RED if t else BLUE,
                       edgecolor="black", zorder=3)
        ax.set(xlim=(-0.4, 1.4), ylim=(-0.4, 1.4), xlabel=xl, ylabel=yl, title=title)
        ax.set_aspect("equal")

    a = axes[0]
    points(a, X, "입력 공간: 직선 하나로는 못 나눈다", "$x_1$", "$x_2$")
    xs = np.linspace(-0.4, 1.4, 2)
    for k, (m, c) in enumerate([(-1, 0.5), (-1, 1.5), (1, 0.5)]):
        a.plot(xs, m * xs + c, "--", color=GRAY, lw=1, label="어떤 직선을 그어도 실패" if k == 0 else None)
    for (px, py), t in zip(X, y):
        a.annotate(f"({px:.0f},{py:.0f}) → {t}", (px, py), xytext=(8, -14), textcoords="offset points", fontsize=8)
    a.legend(fontsize=8, loc="upper center")

    a = axes[1]
    points(a, H, "은닉층이 바꾼 공간: 직선 하나로 나뉜다", "$h_1$ (OR처럼 동작)", "$h_2$ (NAND처럼 동작)")
    a.plot(xs, 1.5 - xs, "-", color=GREEN, lw=2, label="$h_1 + h_2 = 1.5$")
    a.annotate("(0,1)과 (1,0)이\n같은 점 (1, 1)로 모인다", (1, 1), xytext=(-0.35, 0.45), fontsize=8,
               arrowprops=dict(arrowstyle="->", color=RED), color=RED)
    a.legend(fontsize=8, loc="lower left")

    a = axes[2]
    g = np.linspace(-0.4, 1.4, 300)
    gx, gy = np.meshgrid(g, g)
    G = np.stack([gx.ravel(), gy.ravel()], axis=1)
    out = sig(sig(G @ W1.T + b1) @ W2 + b2).reshape(gx.shape)
    a.contourf(gx, gy, out, levels=[0, 0.5, 1], colors=["#E6F1FB", "#FCEBEB"])
    a.contour(gx, gy, out, levels=[0.5], colors=[GREEN], linewidths=2)
    points(a, X, "2층 신경망 (2 → 2 → 1)의 결정 영역", "$x_1$", "$x_2$")
    fig.suptitle("XOR 문제: 1969년 단층 퍼셉트론의 한계로 지적되었고, 은닉층과 역전파로 풀렸다 "
                 "(빨간 원 = 1, 파란 X = 0)", y=1.03)
    save(fig, "fig00c_xor")


def fig_activations():
    """활성화 함수의 변천: 계단 → sigmoid → tanh → ReLU. 실선은 함수, 점선은 그 기울기(미분)."""
    z = np.linspace(-5, 5, 1001)
    sig = 1 / (1 + np.exp(-z))
    funcs = [
        ("계단 함수 (1958, 퍼셉트론)", (z >= 0).astype(float), np.zeros_like(z),
         "기울기가 모든 곳에서 0\n(0에서는 정의 안 됨)\n→ 경사하강법 불가"),
        ("sigmoid (1980년대)", sig, sig * (1 - sig), "매끄러워서 미분 가능\n기울기 최대 0.25\n→ 층이 깊으면 기울기 소실"),
        ("tanh", np.tanh(z), 1 - np.tanh(z) ** 2, "sigmoid를 -1~1로 늘린 모양\n기울기 최대 1\n양 끝은 여전히 0"),
        ("ReLU (2010년대)", np.maximum(z, 0), (z > 0).astype(float), "양수에서 기울기가 항상 1\n→ 깊은 신경망도 학습\n계산도 가장 간단"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
    for ax, (title, f, d, note) in zip(axes, funcs):
        if "계단" in title:
            ax.plot(z[z < 0], f[z < 0], color=BLUE, lw=2.5, label="함수")
            ax.plot(z[z >= 0], f[z >= 0], color=BLUE, lw=2.5)
            ax.plot([0], [1], "o", color=BLUE)
            ax.plot([0], [0], "o", color=BLUE, mfc="white")
        else:
            ax.plot(z, f, color=BLUE, lw=2.5, label="함수")
        ax.plot(z, d, "--", color=RED, lw=2, label="기울기 (미분)")
        ax.axhline(0, color=GRAY, lw=0.6)
        ax.axvline(0, color=GRAY, lw=0.6)
        ax.set(xlabel="z (가중합)", title=title, ylim=(-1.2, 2.2))
        ax.text(-4.8, 1.25, note, fontsize=8.5, va="bottom")
        ax.legend(fontsize=8, loc="lower right")
    fig.suptitle("은닉층 활성화 함수의 변천: 실선 = 함수, 빨간 점선 = 기울기 (역전파에 곱해지는 값)", y=1.03)
    save(fig, "fig11b_activations")

def _fit_line(x, y, loss, n_iter=20000, lr=0.01, delta=1.0):
    """직선 y = w x + b 를 주어진 손실로 경사하강법 학습한다 (그림용)."""
    w = b = 0.0
    for _ in range(n_iter):
        e = (w * x + b) - y
        if loss == "MSE":
            g = 2 * e
        elif loss == "MAE":
            g = np.sign(e)
        else:  # Huber
            g = np.clip(e, -delta, delta)
        w -= lr * np.mean(g * x)
        b -= lr * np.mean(g)
    return w, b


def fig_regression_losses():
    """회귀 손실 MSE, MAE, Huber: 오차에 매기는 벌점과, 이상치가 있을 때 학습된 직선."""
    rng = np.random.default_rng(7)
    e = np.linspace(-3, 3, 400)
    huber = np.where(np.abs(e) <= 1, 0.5 * e ** 2, np.abs(e) - 0.5)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.3))
    a1.plot(e, e ** 2, color=RED, lw=2, label="MSE: 오차²")
    a1.plot(e, np.abs(e), color=BLUE, lw=2, label="MAE: |오차|")
    a1.plot(e, huber, color=GREEN, lw=2, ls="--", label="Huber (δ=1): 작으면 ½오차², 크면 직선")
    a1.set(xlabel="오차 (예측 - 정답)", ylabel="벌점 (손실)", ylim=(0, 6),
           title="오차가 커질수록 MSE의 벌점은 제곱으로 커진다")
    a1.legend(fontsize=9)

    x = np.sort(rng.uniform(0, 10, 40))
    y = 2 * x + 1 + rng.normal(0, 1, 40)
    xo = np.array([8.0, 8.5, 9.0, 9.5])
    yo = np.array([-8.0, -10.0, -9.0, -11.0])
    X, Y = np.r_[x, xo], np.r_[y, yo]
    a2.scatter(x, y, s=14, color=GRAY, label="정상 데이터 (y = 2x + 1 근처)")
    a2.scatter(xo, yo, s=40, color=ORANGE, marker="x", label="이상치 4개")
    xs = np.linspace(0, 10, 2)
    for loss, c in [("MSE", RED), ("MAE", BLUE), ("Huber", GREEN)]:
        w, b = _fit_line(X, Y, loss)
        a2.plot(xs, w * xs + b, color=c, lw=2, label=f"{loss}로 학습: 기울기 {w:.2f}")
    a2.set(xlabel="x", ylabel="y", title="이상치 4개가 섞였을 때 학습된 직선 (정답 기울기 2)")
    a2.legend(fontsize=8)
    save(fig, "fig15_regression_losses")


def fig_classification_losses():
    """정답이 1일 때 BCE와 MSE: 손실 값과, sigmoid 앞 점수 z에 대한 기울기."""
    p = np.linspace(0.001, 0.999, 400)
    z = np.linspace(-8, 4, 400)
    s = 1 / (1 + np.exp(-z))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.3))
    a1.plot(p, -np.log(p), color=PURPLE_, lw=2, label="BCE: -log($\\hat{y}$)")
    a1.plot(p, (1 - p) ** 2, color=RED, lw=2, label="MSE: (1 - $\\hat{y}$)²")
    a1.set(xlabel="예측 확률 $\\hat{y}$ (정답은 1)", ylabel="손실", ylim=(0, 5),
           title="틀린 쪽으로 확신할수록($\\hat{y}$ → 0) BCE는 끝없이 커지고, MSE는 1에서 멈춘다")
    a1.legend()
    a2.plot(z, np.abs(s - 1), color=PURPLE_, lw=2, label="BCE의 기울기 크기 |$\\hat{y}$ - 1|")
    a2.plot(z, np.abs(2 * (s - 1) * s * (1 - s)), color=RED, lw=2, label="MSE의 기울기 크기 |2($\\hat{y}$ - 1)·$\\hat{y}$(1 - $\\hat{y}$)|")
    a2.axvline(-5, color=GRAY, ls=":")
    a2.text(-4.8, 0.72, "z = -5에서\nBCE 기울기 0.99\nMSE 기울기 0.013 (75배 작음)", fontsize=9, color=GRAY)
    a2.set(xlabel="sigmoid에 들어가는 점수 z (작을수록 틀린 쪽으로 확신)", ylabel="기울기 크기", ylim=(-0.03, 1.35),
           title="크게 틀렸을 때 MSE는 기울기가 사라져 학습이 멈춘다")
    a2.legend(fontsize=9, loc="upper right")
    save(fig, "fig16_classification_losses")


def fig_basis_columns():
    """기저 벡터로 점을 만드는 레시피와, 행렬이 기저를 옮기면 같은 레시피로 점이 옮겨지는 모습."""
    A = np.array([[2, 1], [1, 3]])
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    a = axes[0]
    _grid_axes(a, (-0.5, 5))
    for k in range(3):
        _arrow(a, k, 0, 1, 0, BLUE, lw=1.8)
    _arrow(a, 3, 0, 0, 4, GREEN, lw=1.0)
    for k in range(4):
        _arrow(a, 3, k, 0, 1, GREEN, lw=1.8)
    _arrow(a, 0, 0, 3, 4, RED, lw=2.4)
    a.text(1.5, -0.4, r"$\hat{\imath}$ 3개", color=BLUE, ha="center", fontsize=10)
    a.text(3.15, 2.0, r"$\hat{\jmath}$ 4개", color=GREEN, fontsize=10)
    a.text(0.6, 2.4, r"(3, 4) = 3$\hat{\imath}$ + 4$\hat{\jmath}$", color=RED, fontsize=11, rotation=53)
    a.set_title(r"기저 벡터 $\hat{\imath}$, $\hat{\jmath}$: (3, 4)는 $\hat{\imath}$ 3개 + $\hat{\jmath}$ 4개라는 레시피")

    a = axes[1]
    a.set(xlim=(-0.5, 16), ylim=(-0.5, 16))
    a.set_aspect("equal")
    a.grid(color="#eeeeee", lw=0.6)
    for t in range(0, 6):
        for line in (np.array([[t, t], [0, 5]]), np.array([[0, 5], [t, t]])):
            l2 = A @ line
            a.plot(l2[0], l2[1], color=GRAY, lw=0.6, alpha=0.6)
    c1, c2 = A[:, 0], A[:, 1]
    for k in range(3):
        _arrow(a, *(k * c1), *c1, BLUE, lw=1.8)
    for k in range(4):
        _arrow(a, *(3 * c1 + k * c2), *c2, GREEN, lw=1.8)
    _arrow(a, 0, 0, 10, 15, RED, lw=2.4)
    a.text(3.2, 1.0, "첫째 열 (2, 1) × 3", color=BLUE, fontsize=10)
    a.text(8.6, 6.0, "둘째 열 (1, 3) × 4", color=GREEN, fontsize=10)
    a.text(10.3, 15.2, "A(3, 4) = (10, 15)", color=RED, fontsize=11)
    a.set_title("A = [[2, 1], [1, 3]]: " + r"$\hat{\imath}$ → 첫째 열, $\hat{\jmath}$ → 둘째 열" + "\n레시피(3개, 4개)는 그대로, 재료만 바뀐다")
    save(fig, "fig05a_basis_columns")


def fig_det_parallelogram():
    """단위 정사각형이 평행사변형이 되고, 그 넓이가 ad - bc인 이유(직사각형에서 조각 빼기)."""
    a_, b_, c_, d_ = 3, 1, 1, 2
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    ax = axes[0]
    _grid_axes(ax, (-0.5, 4.5))
    sq = np.array([[0, 1, 1, 0], [0, 0, 1, 1]])
    ax.fill(sq[0], sq[1], color=GRAY, alpha=0.25)
    P = np.array([[0, a_, a_ + b_, b_], [0, c_, c_ + d_, d_]])
    ax.fill(P[0], P[1], color=BLUE, alpha=0.3)
    ax.plot(np.r_[P[0], 0], np.r_[P[1], 0], color=BLUE, lw=1.5)
    _arrow(ax, 0, 0, a_, c_, RED)
    _arrow(ax, 0, 0, b_, d_, GREEN)
    ax.text(a_ + 0.1, c_ - 0.35, "첫째 열 (a, c) = (3, 1)", color=RED, fontsize=10)
    ax.text(b_ - 0.95, d_ + 0.2, "둘째 열 (b, d) = (1, 2)", color=GREEN, fontsize=10)
    ax.text(0.15, 0.35, "넓이 1", fontsize=9, color=GRAY)
    ax.set_title("넓이 1인 정사각형 → 두 열이 만드는 평행사변형")

    ax = axes[1]
    W, H = a_ + b_, c_ + d_
    ax.set(xlim=(-0.3, W + 0.3), ylim=(-0.3, H + 0.3))
    ax.set_aspect("equal")
    ax.plot([0, W, W, 0, 0], [0, 0, H, H, 0], color="#444", lw=1.2)
    pieces = [
        ([0, a_, a_], [0, 0, c_], ORANGE), ([W, b_, b_], [H, H, d_], ORANGE),
        ([0, b_, 0], [0, d_, d_], PURPLE_), ([W, a_, W], [H, c_, c_], PURPLE_),
        ([a_, W, W, a_], [0, 0, c_, c_], GRAY), ([0, b_, b_, 0], [d_, d_, H, H], GRAY),
    ]
    for xs, ys, col in pieces:
        ax.fill(xs, ys, color=col, alpha=0.35, lw=0)
    ax.fill(P[0], P[1], color=BLUE, alpha=0.35)
    ax.plot(np.r_[P[0], 0], np.r_[P[1], 0], color=BLUE, lw=1.5)
    ax.text(1.9, 0.25, "ac/2", color=ORANGE, fontsize=10)
    ax.text(2.0, 2.78, "ac/2", color=ORANGE, fontsize=10)
    ax.text(0.15, 1.3, "bd/2", color=PURPLE_, fontsize=10)
    ax.text(3.45, 1.5, "bd/2", color=PURPLE_, fontsize=10)
    ax.text(3.2, 0.4, "bc", color="#555", fontsize=10)
    ax.text(0.3, 2.4, "bc", color="#555", fontsize=10)
    ax.set_xticks(range(0, W + 1))
    ax.set_yticks(range(0, H + 1))
    ax.set_title("(a+b)(c+d) - 2·ac/2 - 2·bd/2 - 2·bc = ad - bc\n4 × 3 - 3 - 2 - 2 = 5 = 3·2 - 1·1")
    save(fig, "fig05b_det_parallelogram")


def fig_jacobian_local():
    """휘어진 변환도 한 점 근처를 확대하면 행렬(야코비안)로 옮긴 것처럼 보인다."""
    F = lambda x, y: (x ** 2, x + y)
    x0, y0, s = 2.0, 1.0, 0.25
    J = np.array([[2 * x0, 0], [1, 1]])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    ax = axes[0]
    for t in np.linspace(1, 3, 9):
        ax.plot([t, t], [0, 2], color=GRAY, lw=0.6)
    for t in np.linspace(0, 2, 9):
        ax.plot([1, 3], [t, t], color=GRAY, lw=0.6)
    ax.fill([x0, x0 + s, x0 + s, x0], [y0, y0, y0 + s, y0 + s], color=BLUE, alpha=0.5)
    ax.plot(x0, y0, "o", color=RED)
    ax.text(x0 - 0.05, y0 - 0.2, "(2, 1)", color=RED, fontsize=10, ha="right")
    ax.text(x0 + s + 0.05, y0 + 0.08, "작은 정사각형\n넓이 0.0625", color=BLUE, fontsize=9)
    ax.set(xlim=(0.9, 3.1), ylim=(-0.1, 2.1), xlabel="x", ylabel="y", title="입력 공간 (x, y)")
    ax.set_aspect("equal")
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    tt = np.linspace(0, 1, 60)
    for t in np.linspace(1, 3, 9):
        u, v = F(np.full_like(tt, t), tt * 2)
        ax.plot(u, v, color=GRAY, lw=0.6)
    for t in np.linspace(0, 2, 9):
        u, v = F(1 + tt * 2, np.full_like(tt, t))
        ax.plot(u, v, color=GRAY, lw=0.6)
    bx = np.r_[x0 + s * tt, np.full(60, x0 + s), x0 + s - s * tt, np.full(60, x0)]
    by = np.r_[np.full(60, y0), y0 + s * tt, np.full(60, y0 + s), y0 + s - s * tt]
    u, v = F(bx, by)
    ax.fill(u, v, color=BLUE, alpha=0.5, label="실제로 옮겨진 조각")
    u0, v0 = F(x0, y0)
    corners = np.array([[0, s, s, 0, 0], [0, 0, s, s, 0]])
    pj = J @ corners
    ax.plot(u0 + pj[0], v0 + pj[1], color=RED, lw=1.6, ls="--", label="야코비안 J로 옮긴 평행사변형")
    ax.plot(u0, v0, "o", color=RED)
    ax.text(u0 + 0.1, v0 - 0.35, "(4, 3)", color=RED, fontsize=10)
    ax.set(xlabel="u = x²", ylabel="v = x + y",
           title="F(x, y) = (x², x + y)로 옮긴 공간\nJ = [[4, 0], [1, 1]], det J = 4 → 조각 넓이 약 4배")
    ax.set_aspect("equal")
    ax.legend(fontsize=8, loc="upper left")
    save(fig, "fig05c_jacobian_local")


def fig_hessian():
    """Hessian: 2차 미분 = 기울기의 기울기, 대각선 밖 칸, 고유값 부호, Newton의 포물선 점프."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10.5))

    # ① 1변수: 기울기의 기울기와 부호
    ax = axes[0, 0]
    x = np.linspace(-3.3, 3.3, 200)
    ax.plot(x, x**2, color=BLUE, lw=2, label="$f = x^2$: 2차 미분 +2 (그릇, 바닥이 있다)")
    ax.plot(x, -0.5 * x**2 + 9, color=RED, lw=2, label="$f = -x^2/2 + 9$: 2차 미분 -1 (꼭대기)")
    ax.plot(x, 1.2 * x + 3, color=GRAY, lw=2, ls="--", label="f = 1.2x + 3: 2차 미분 0 (곧은 직선)")
    for x0 in (1, 2, 3):
        d = np.array([-0.6, 0.6])
        ax.plot(x0 + d, x0**2 + 2 * x0 * d, color="black", lw=1.5)
        ax.plot(x0, x0**2, "o", color="black", ms=4)
        ax.text(x0 + 0.1, x0**2 - 1.3, f"기울기 {2 * x0}", fontsize=9)
    ax.text(-1.9, 10.0, "x = 1, 2, 3에서 기울기 2, 4, 6\n→ 기울기가 매번 2씩 는다\n→ 2차 미분(휘어진 정도) = 2", fontsize=9.5, bbox=dict(facecolor="white", edgecolor="none", alpha=0.85))
    ax.set(xlim=(-3.4, 3.6), ylim=(-1, 15), xlabel="x", ylabel="f(x)", title="① 2차 미분 = 기울기의 기울기")
    ax.legend(fontsize=8.5, loc="upper left")

    g = np.linspace(-2.2, 2.2, 200)
    X, Y = np.meshgrid(g, g)

    # ② 대각선 밖 칸이 있는 그릇: f = x² + xy + y²
    ax = axes[0, 1]
    Z = X**2 + X * Y + Y**2
    ax.contour(X, Y, Z, levels=[0.25, 1, 2, 3.5, 5.5, 8], colors=BLUE, linewidths=1)
    v1 = np.array([1, 1]) / np.sqrt(2)
    v2 = np.array([1, -1]) / np.sqrt(2)
    ax.annotate("", 1.4 * v1, (0, 0), arrowprops=dict(arrowstyle="-|>", color=RED, lw=2))
    ax.annotate("", 1.4 * v2, (0, 0), arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=2))
    ax.text(1.05, 1.15, "고유값 3\n(가파르게 휨)", color=RED, fontsize=9)
    ax.text(1.05, -1.25, "고유값 1\n(완만하게 휨)", color=GREEN, fontsize=9)
    ax.text(-2.1, 1.55, "H = [[2, 1], [1, 2]]\n대각선 밖 1 = x로 한 걸음 가면\ny 방향 기울기가 1 는다\n→ 골짜기가 비스듬히 놓인다", fontsize=9, bbox=dict(facecolor="white", edgecolor="none", alpha=0.85))
    ax.set(xlim=(-2.2, 2.2), ylim=(-2.2, 2.2), xlabel="x", ylabel="y",
           title="② $f = x^2 + xy + y^2$: 고유값이 모두 양수 → 그릇 (최솟값)")
    ax.set_aspect("equal")

    # ③ 안장점: 고유값 부호가 섞임
    ax = axes[1, 0]
    Z = X**2 - Y**2
    cs = ax.contour(X, Y, Z, levels=np.arange(-4, 4.5, 0.75), cmap="coolwarm", linewidths=1)
    ax.annotate("", (1.4, 0), (0, 0), arrowprops=dict(arrowstyle="-|>", color=RED, lw=2))
    ax.annotate("", (0, 1.4), (0, 0), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2))
    ax.text(1.0, 0.15, "x 방향 +2\n(그릇: 올라감)", color=RED, fontsize=9, bbox=dict(facecolor="white", edgecolor="none", alpha=0.85))
    ax.text(0.12, 1.5, "y 방향 -2 (꼭대기: 내려감)", color=BLUE, fontsize=9, bbox=dict(facecolor="white", edgecolor="none", alpha=0.85))
    ax.plot(0, 0, "o", color="black")
    ax.text(-2.1, -2.0, "H = [[2, 0], [0, -2]]\n기울기는 0이지만 최솟값이 아니다", fontsize=9, bbox=dict(facecolor="white", edgecolor="none", alpha=0.85))
    ax.set(xlim=(-2.2, 2.2), ylim=(-2.2, 2.2), xlabel="x", ylabel="y",
           title="③ $f = x^2 - y^2$: 고유값 +2, -2 (부호가 섞임) → 안장점")
    ax.set_aspect("equal")

    # ④ Newton: 포물선을 맞춰 그 바닥으로 점프
    ax = axes[1, 1]
    f = lambda t: t**4 / 4 + t**2 / 2
    df = lambda t: t**3 + t
    d2f = lambda t: 3 * t**2 + 1
    t = np.linspace(-0.6, 2.4, 300)
    ax.plot(t, f(t), color="black", lw=2.2, label="진짜 함수 $f = x^4/4 + x^2/2$")
    xs = [2.0]
    for _ in range(3):
        xs.append(xs[-1] - df(xs[-1]) / d2f(xs[-1]))
    for k, col in zip(range(2), (ORANGE, GREEN)):
        x0 = xs[k]
        q = f(x0) + df(x0) * (t - x0) + 0.5 * d2f(x0) * (t - x0) ** 2
        ax.plot(t, q, color=col, lw=1.6, ls="--",
                label=f"x = {x0:.2f}에서 맞춘 포물선 (기울기 {df(x0):.2f}, 휘어짐 {d2f(x0):.2f})")
        ax.plot(x0, f(x0), "o", color=col, ms=7)
        xb = xs[k + 1]
        qb = f(x0) + df(x0) * (xb - x0) + 0.5 * d2f(x0) * (xb - x0) ** 2
        ax.plot(xb, qb, "v", color=col, ms=8)
        ax.annotate("", (xb, f(xb)), (xb, qb), arrowprops=dict(arrowstyle="->", color=col, lw=1.2, ls=":"))
    ax.text(-0.55, 2.4, "x = 2 - 10 ÷ 13 = 1.23\nx = 1.23 - 3.10 ÷ 5.54 = 0.67\n→ 0.26 → 0.03 → 바닥 0", fontsize=9.5, bbox=dict(facecolor="white", edgecolor="none", alpha=0.85))
    ax.set(xlim=(-0.6, 2.4), ylim=(-0.8, 7), xlabel="x", ylabel="f(x)",
           title="④ Newton: 포물선을 맞추고 그 바닥(▼)으로 점프한다")
    ax.legend(fontsize=8, loc="upper left")
    save(fig, "fig04e_hessian")


def fig_riemann_sum():
    """적분 = 잘게 나눈 직사각형 넓이의 합. 높이를 왼쪽 끝, 오른쪽 끝, 가운데 중 어디로 잡아도 같은 값(9)에 다가간다."""
    x = np.linspace(0, 3, 300)
    rules = [("왼쪽 끝", 0.0, GREEN, "곡선 아래에 받친다 (작게)"),
             ("오른쪽 끝", 1.0, ORANGE, "곡선 위로 넘친다 (크게)"),
             ("가운데", 0.5, BLUE, "넘침과 모자람이 상쇄")]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.2), sharex=True, sharey=True)
    for row, n in enumerate([6, 30]):
        w = 3 / n
        left = np.arange(n) * w
        for col, (name, frac, color, note) in enumerate(rules):
            ax = axes[row, col]
            h = (left + frac * w) ** 2
            ax.bar(left, h, width=w, align="edge", color=color, alpha=0.35, edgecolor=color, lw=0.6)
            ax.plot(x, x ** 2, color=RED, lw=2)
            if n <= 6:
                ax.plot(left + frac * w, h, "o", color=color, ms=4)
            total = (w * h).sum()
            ax.set(xlim=(0, 3.05), ylim=(0, 9.5))
            ax.set_title(f"{name}, {n}개: 넓이 합 = {total:.3f}" + (f"\n{note}" if row == 0 else ""), fontsize=10)
            if col == 0:
                ax.set_ylabel("f(x) = x²")
            if row == 1:
                ax.set_xlabel("x")
    fig.suptitle("적분: 높이를 어디서 재든 직사각형을 늘리면 넓이 합이 9에 다가간다 " + r"($\int_0^3 x^2\,dx = 9$)", y=1.0)
    save(fig, "fig04b_riemann_sum")

def fig_change_of_variables():
    """변수를 바꾸면(늘이면) 밀도는 그만큼 낮아져 넓이 1이 유지된다."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.9))
    ax = axes[0]
    ax.fill_between([0, 1], 0, 1, color=BLUE, alpha=0.35, label="X: 0~1 균등, 밀도 1")
    ax.fill_between([0, 2], 0, 0.5, color=ORANGE, alpha=0.35, label="Y = 2X: 0~2, 밀도 0.5")
    ax.plot([0, 1, 1], [1, 1, 0], color=BLUE, lw=2)
    ax.plot([0, 2, 2], [0.5, 0.5, 0], color=ORANGE, lw=2)
    ax.text(0.5, 0.75, "넓이 1 × 1 = 1", ha="center", color=BLUE)
    ax.text(1.5, 0.22, "넓이 2 × 0.5 = 1", ha="center", color=ORANGE)
    ax.set(xlim=(-0.1, 2.3), ylim=(0, 1.25), xlabel="값", ylabel="확률 밀도",
           title="2배로 늘이면 밀도는 1/2: p_Y(y) = p_X(x) ÷ |dy/dx|")
    ax.legend(fontsize=9, loc="upper right")

    ax = axes[1]
    x = np.linspace(-6, 6, 400)
    for sig, col in [(1, BLUE), (2, ORANGE)]:
        pdf = np.exp(-x ** 2 / (2 * sig ** 2)) / np.sqrt(2 * np.pi * sig ** 2)
        ax.plot(x, pdf, color=col, lw=2, label=f"N(0, {sig}²): 꼭대기 {pdf.max():.3f}")
        ax.fill_between(x, pdf, color=col, alpha=0.15)
    ax.set(xlabel="x", ylabel="확률 밀도", title="x = σz: 폭이 σ배면 높이는 1/σ배 (넓이는 둘 다 1)")
    ax.legend(fontsize=9)
    save(fig, "fig13b_change_of_variables")




def _plain(ax, lim=2.6):
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim))
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.axvline(0, color=GRAY, lw=0.8)


def _draw_grid(ax, M, n=5, color=GRAY, lw=0.7, alpha=0.7, f=None):
    t = np.linspace(-n, n, 2 * n + 1)
    s = np.linspace(-n, n, 200)
    for v in t:
        for xs, ys in ((np.full_like(s, v), s), (s, np.full_like(s, v))):
            pts = np.vstack([xs, ys])
            if f is not None:
                pts = f(pts)
            else:
                pts = M @ pts
            ax.plot(pts[0], pts[1], color=color, lw=lw, alpha=alpha)


F_SHAPE = np.array([[0, 0, 1, 1, 0.35, 0.35, 0.8, 0.8, 0.35, 0.35, 0],
                    [0, 1.5, 1.5, 1.15, 1.15, 0.85, 0.85, 0.55, 0.55, 0, 0]])


def fig_three_views():
    """벡터를 보는 세 관점: 물리학(화살표), 컴퓨터공학(숫자 목록), 수학(더하고 늘일 수 있는 것)."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    ax = axes[0]
    ax.set(xlim=(-0.5, 6), ylim=(-0.5, 5))
    ax.set_aspect("equal")
    ax.grid(color="#eeeeee")
    for x0, y0 in [(0, 0), (2.5, 0.6), (1.0, 2.2)]:
        _arrow(ax, x0, y0, 3, 2, RED, lw=2.2)
    ax.text(0.2, 4.3, "같은 크기, 같은 방향이면\n어디에 그려도 같은 벡터", fontsize=10)
    ax.text(3.6, 0.2, "힘 · 속도 · 이동", color=RED, fontsize=10)
    ax.set_title("물리학: 크기와 방향을 가진 화살표")

    ax = axes[1]
    ax.axis("off")
    ax.set(xlim=(0, 10), ylim=(0, 10))
    rows = [("키", "170"), ("몸무게", "65"), ("나이", "25")]
    ax.text(0.3, 8.8, "고객 한 명의 데이터", fontsize=11)
    for k, (name, val) in enumerate(rows):
        y = 7.4 - k * 1.3
        ax.add_patch(plt.Rectangle((0.3, y - 0.5), 2.4, 1.0, fill=False, ec=GRAY))
        ax.add_patch(plt.Rectangle((2.7, y - 0.5), 1.6, 1.0, fill=False, ec=GRAY))
        ax.text(1.5, y, name, ha="center", va="center", fontsize=11)
        ax.text(3.5, y, val, ha="center", va="center", fontsize=11)
    ax.annotate("", xy=(6.0, 6.1), xytext=(4.6, 6.1), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2))
    ax.text(6.2, 6.1, "[170, 65, 25]", fontsize=13, color=BLUE, va="center", family="monospace")
    ax.text(0.3, 2.6, "순서가 정해진 숫자 목록 = 배열\nNumPy: np.array([170, 65, 25])\n이미지 28×28 → 숫자 784개짜리 벡터", fontsize=10)
    ax.set_title("컴퓨터공학: 순서가 있는 숫자 목록")

    ax = axes[2]
    x = np.linspace(0, 2 * np.pi, 200)
    f, g = np.sin(x), 0.3 * x
    ax.plot(x, f, color=BLUE, lw=1.8, label="f(x) = sin x")
    ax.plot(x, g, color=GREEN, lw=1.8, label="g(x) = 0.3x")
    ax.plot(x, f + g, color=RED, lw=2.4, label="f + g")
    ax.plot(x, 2 * f, color=ORANGE, lw=1.4, ls="--", label="2 × f")
    ax.legend(fontsize=9, loc="upper left")
    ax.set(xlabel="x", title="수학: 더하고 늘일 수 있는 모든 것\n(함수도 벡터처럼 더하고 늘일 수 있다)")
    save(fig, "fig00h_three_views")


def fig_linearity_rules():
    """선형 변환의 세 조건: 직선은 직선, 평행·등간격 유지, 원점 고정."""
    A = np.array([[1.2, 0.6], [0.2, 0.9]])
    bend = lambda p: np.vstack([p[0] + 0.35 * np.sin(p[1]), p[1] + 0.35 * np.sin(p[0])])
    shift = lambda p: A @ p + np.array([[0.9], [0.6]])
    cases = [("변환 전", None, None, True), ("선형: 원점 고정, 격자는 곧고 평행하고 등간격", A, None, True),
             ("선형 아님: 격자가 휜다", None, bend, False), ("선형 아님: 원점이 움직인다 (평행이동)", None, shift, False)]
    fig, axes = plt.subplots(1, 4, figsize=(15, 4))
    for ax, (title, M, fn, ok) in zip(axes, cases):
        _plain(ax, 3.2)
        if M is None and fn is None:
            _draw_grid(ax, np.eye(2), n=3)
            img = np.eye(2)
            o = np.zeros(2)
        else:
            _draw_grid(ax, M, n=3, f=fn)
            if fn is None:
                img, o = M, np.zeros(2)
            else:
                o = fn(np.zeros((2, 1)))[:, 0]
                img = np.column_stack([fn(np.array([[1.0], [0.0]]))[:, 0] - o, fn(np.array([[0.0], [1.0]]))[:, 0] - o])
        ax.annotate("", o + img[:, 0], o, arrowprops=dict(arrowstyle="-|>", color=RED, lw=2))
        ax.annotate("", o + img[:, 1], o, arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=2))
        ax.plot(*o, "o", color="black", ms=5)
        ax.set_title(("○ " if ok else "X ") + title, fontsize=10, color=("black" if ok else RED))
    save(fig, "fig05d_linearity_rules")


def fig_span_rank():
    """span: 두 화살표를 섞어 닿는 곳. 같은 직선 위면 직선뿐. det 0 행렬은 평면을 선으로 누른다."""
    rng_ = np.random.default_rng(3)
    a, b = rng_.uniform(-2.2, 2.2, 400), rng_.uniform(-2.2, 2.2, 400)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    ax = axes[0]
    _plain(ax, 3)
    v, w = np.array([1, 0.4]), np.array([0.3, 1])
    pts = np.outer(a, v) + np.outer(b, w)
    ax.scatter(pts[:, 0], pts[:, 1], s=6, color=BLUE, alpha=0.4)
    ax.annotate("", v, (0, 0), arrowprops=dict(arrowstyle="-|>", color=RED, lw=2.2))
    ax.annotate("", w, (0, 0), arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=2.2))
    ax.set_title("방향이 다른 두 화살표: a·v + b·w로\n평면 전체에 닿는다 (span = 평면, rank 2)", fontsize=10)

    ax = axes[1]
    _plain(ax, 3)
    v, w = np.array([1, 0.5]), np.array([-1.6, -0.8])
    pts = np.outer(a, v) + np.outer(b, w) * 0.5
    ax.scatter(pts[:, 0], pts[:, 1], s=6, color=BLUE, alpha=0.4)
    ax.annotate("", v, (0, 0), arrowprops=dict(arrowstyle="-|>", color=RED, lw=2.2))
    ax.annotate("", w, (0, 0), arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=2.2))
    ax.set_title("같은 직선 위의 두 화살표: 아무리 섞어도\n그 직선 위에만 닿는다 (span = 직선, rank 1)", fontsize=10)

    ax = axes[2]
    _plain(ax, 3)
    M = np.array([[1, 2], [0.5, 1]])
    _draw_grid(ax, np.eye(2), n=3, alpha=0.25)
    t = np.linspace(-3, 3, 50)
    ax.plot(t, 0.5 * t, color=BLUE, lw=3, label="변환 후 모든 점이 모이는 직선 (열공간)")
    ax.plot(t, -0.5 * t, color=ORANGE, lw=2, ls="--", label="(0, 0)으로 사라지는 점들 (영공간)")
    ax.annotate("", M[:, 0], (0, 0), arrowprops=dict(arrowstyle="-|>", color=RED, lw=2.2))
    ax.annotate("", M[:, 1], (0, 0), arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=2.2))
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title("A = [[1, 2], [0.5, 1]], det = 0:\n평면이 직선 하나로 눌린다", fontsize=10)
    save(fig, "fig05e_span_rank")


def fig_composition():
    """행렬 곱 = 변환을 이어 붙이기. 순서를 바꾸면 결과가 다르다."""
    R = np.array([[0, -1], [1, 0]])
    S = np.array([[1, 1], [0, 1]])
    cases = [("원래 모양", np.eye(2)), ("회전 R 다음 전단 S\n= S R", S @ R), ("전단 S 다음 회전 R\n= R S", R @ S)]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    for ax, (title, M) in zip(axes, cases):
        _plain(ax, 2.8)
        _draw_grid(ax, M, n=3, alpha=0.35)
        shp = M @ F_SHAPE
        ax.fill(shp[0], shp[1], color=BLUE, alpha=0.45)
        ax.plot(shp[0], shp[1], color=BLUE, lw=1.4)
        ax.annotate("", M[:, 0], (0, 0), arrowprops=dict(arrowstyle="-|>", color=RED, lw=2))
        ax.annotate("", M[:, 1], (0, 0), arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=2))
        mt = "" if title == "원래 모양" else f"\n행렬 [[{M[0, 0]:g}, {M[0, 1]:g}], [{M[1, 0]:g}, {M[1, 1]:g}]]"
        ax.set_title(title + mt, fontsize=10)
    fig.suptitle("행렬 곱은 변환을 이어 붙인 것: 오른쪽 행렬이 먼저 적용되고, 순서를 바꾸면 결과가 다르다", y=1.04)
    save(fig, "fig05f_composition")


def fig_inverse():
    """역행렬 = 변환을 되돌리기. det = 0이면 되돌릴 수 없다."""
    A = np.array([[1.5, 0.5], [0.3, 1.0]])
    Ai = np.linalg.inv(A)
    Z = np.array([[1, 2], [0.5, 1]])
    fig, axes = plt.subplots(1, 4, figsize=(15, 4))
    items = [("원래 모양", np.eye(2)), ("A로 변환", A), (r"$A^{-1}$로 되돌림: $A^{-1}A = I$", Ai @ A), ("det = 0인 행렬: 납작해져\n되돌릴 수 없다", Z)]
    for ax, (title, M) in zip(axes, items):
        _plain(ax, 2.8)
        _draw_grid(ax, M, n=3, alpha=0.35)
        shp = M @ F_SHAPE
        ax.fill(shp[0], shp[1], color=BLUE if title != items[3][0] else RED, alpha=0.45)
        ax.plot(shp[0], shp[1], color=BLUE if title != items[3][0] else RED, lw=1.6)
        ax.set_title(title, fontsize=10)
    save(fig, "fig05g_inverse")


def fig_svd_geometry():
    """SVD의 기하학: 돌리고(Vᵀ) → 축 방향으로 늘이고(Σ) → 돌린다(U). 원이 타원이 된다."""
    A = np.array([[2.0, 1.0], [0.5, 1.5]])
    U, s, Vt = np.linalg.svd(A)
    if np.linalg.det(U) < 0:
        U[:, 1] *= -1
        Vt[1, :] *= -1
    if np.linalg.det(Vt) < 0:
        Vt[0, :] *= -1
        U[:, 0] *= -1
    t = np.linspace(0, 2 * np.pi, 200)
    circ = np.vstack([np.cos(t), np.sin(t)])
    v1, v2 = Vt[0], Vt[1]
    stages = [(r"① 원과 두 방향 $v_1$, $v_2$", np.eye(2)), (r"② $V^T$: 회전" + "\n" + r"($v_1$, $v_2$를 x, y축으로)", Vt),
              (r"③ $\Sigma$: 축 방향으로 늘이기" + "\n" + rf"($\sigma_1$ = {s[0]:.2f}, $\sigma_2$ = {s[1]:.2f})", np.diag(s) @ Vt),
              (r"④ $U$: 다시 회전 = A × 원" + "\n" + r"(타원의 축 = $\sigma_1 u_1$, $\sigma_2 u_2$)", U @ np.diag(s) @ Vt)]
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.2))
    for ax, (title, M) in zip(axes, stages):
        _plain(ax, 3)
        c = M @ circ
        ax.fill(c[0], c[1], color=BLUE, alpha=0.18)
        ax.plot(c[0], c[1], color=BLUE, lw=1.6)
        ax.annotate("", M @ v1, (0, 0), arrowprops=dict(arrowstyle="-|>", color=RED, lw=2.2))
        ax.annotate("", M @ v2, (0, 0), arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=2.2))
        ax.set_title(title, fontsize=10)
    fig.suptitle("SVD " + r"$A = U\Sigma V^T$" + ": 어떤 행렬이든 회전 → 늘이기 → 회전, 단위 원은 항상 타원이 된다", y=1.04)
    save(fig, "fig08b_svd_geometry")



def fig_curse_of_dimensionality():
    """차원의 저주: 칸 수 폭발, 거리의 집중, 구의 부피가 사라짐."""
    import math
    r = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    ax = axes[0]
    d = np.arange(1, 11)
    ax.semilogy(d, 10.0 ** d, "o-", color=RED)
    ax.set(xlabel="차원 수 d", ylabel="칸 수 (로그 축)", title="축마다 10칸으로 나누면 칸이 10^d개\n10차원이면 100억 칸")
    ax.set_xticks(d)

    ax = axes[1]
    dims = [1, 2, 3, 5, 10, 30, 100, 300, 1000]
    ratio = []
    for k in dims:
        X = r.random((2000, k))
        q = r.random(k)
        dist = np.linalg.norm(X - q, axis=1)
        ratio.append(dist.max() / dist.min())
    ax.loglog(dims, ratio, "o-", color=BLUE)
    ax.axhline(1, color=GRAY, ls="--", lw=1)
    ax.set(xlabel="차원 수 d (로그 축)", ylabel="가장 먼 거리 ÷ 가장 가까운 거리",
           title="점 2,000개까지의 거리: 차원이 크면\n가장 가까운 점과 가장 먼 점이 비슷해진다")

    ax = axes[2]
    dd = np.arange(1, 21)
    vol = [math.pi ** (k / 2) / math.gamma(k / 2 + 1) * 0.5 ** k for k in dd]
    ax.bar(dd, vol, color=ORANGE, alpha=0.8)
    ax.set(xlabel="차원 수 d", ylabel="정육면체 부피 중 안쪽 구의 비율",
           title="정육면체에 꼭 맞는 구의 부피 비율\n2차원 79% → 10차원 0.25% → 20차원 거의 0")
    ax.set_xticks(dd[::2])
    save(fig, "fig17_curse_of_dimensionality")


def fig_deep_features():
    """직선으로 못 나누는 데이터: 사람이 만든 피처(r²) vs 신경망이 스스로 배운 피처."""
    r = np.random.default_rng(1)
    n = 200
    ang = r.uniform(0, 2 * np.pi, 2 * n)
    rad = np.r_[r.normal(0.8, 0.12, n), r.normal(2.0, 0.15, n)]
    X = np.c_[rad * np.cos(ang), rad * np.sin(ang)]
    y = np.r_[np.zeros(n), np.ones(n)]

    # 작은 신경망 2 → 8(tanh) → 1(sigmoid), 경사하강법 (3장, 4장의 계산 그대로)
    W1 = r.normal(0, 1, (8, 2)); b1 = np.zeros(8)
    W2 = r.normal(0, 1, 8); b2 = 0.0
    lr = 0.5
    for _ in range(3000):
        H = np.tanh(X @ W1.T + b1)
        p = 1 / (1 + np.exp(-(H @ W2 + b2)))
        g = (p - y) / len(y)
        gW2 = H.T @ g; gb2 = g.sum()
        gH = np.outer(g, W2) * (1 - H ** 2)
        gW1 = gH.T @ X; gb1 = gH.sum(0)
        W2 -= lr * gW2; b2 -= lr * gb2; W1 -= lr * gW1; b1 -= lr * gb1
    acc = ((p > 0.5) == y).mean()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    cols = np.where(y == 0, BLUE, RED)
    ax = axes[0]
    ax.scatter(X[:, 0], X[:, 1], c=cols, s=10, alpha=0.7)
    t = np.linspace(-2.6, 2.6, 2)
    ax.plot(t, 0.3 * t + 0.2, color="black", lw=1.5, ls="--")
    ax.set(xlim=(-2.6, 2.6), ylim=(-2.6, 2.6), title="원래 공간 (x, y): 어떤 직선으로도\n안쪽(파랑)과 바깥(빨강)을 못 나눈다")
    ax.set_aspect("equal")

    ax = axes[1]
    r2 = X[:, 0] ** 2 + X[:, 1] ** 2
    ax.scatter(X[:, 0], r2, c=cols, s=10, alpha=0.7)
    ax.axhline(1.9, color="black", lw=1.5, ls="--")
    ax.set(xlabel="x", ylabel="새 피처 r² = x² + y²",
           title="사람이 만든 피처 r²를 더하면\n직선(가로선) 하나로 나뉜다")

    ax = axes[2]
    gx, gy = np.meshgrid(np.linspace(-2.6, 2.6, 200), np.linspace(-2.6, 2.6, 200))
    G = np.c_[gx.ravel(), gy.ravel()]
    pg = 1 / (1 + np.exp(-(np.tanh(G @ W1.T + b1) @ W2 + b2)))
    ax.contourf(gx, gy, pg.reshape(gx.shape), levels=[0, 0.5, 1], colors=["#d6e6f7", "#f8d9d8"])
    ax.contour(gx, gy, pg.reshape(gx.shape), levels=[0.5], colors="black", linewidths=1.5)
    ax.scatter(X[:, 0], X[:, 1], c=cols, s=10, alpha=0.7)
    ax.set(xlim=(-2.6, 2.6), ylim=(-2.6, 2.6),
           title=f"신경망 2→8→1이 스스로 피처를 배워\n원 모양 경계를 만든다 (정확도 {acc:.0%})")
    ax.set_aspect("equal")
    save(fig, "fig18_deep_features")



def fig_gradient_directions():
    """(2, 1)에서 여러 방향으로 0.01씩 걸어 보면, gradient 방향에서 높이가 가장 많이 오른다."""
    f = lambda x, y: x ** 2 + 3 * y ** 2
    x0, y0, h = 2.0, 1.0, 0.01
    g = np.array([2 * x0, 6 * y0])
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1, 1.25]})

    ax = axes[0]
    X, Y = np.meshgrid(np.linspace(0.6, 3.4, 200), np.linspace(-0.4, 2.4, 200))
    cs = ax.contour(X, Y, f(X, Y), levels=[3, 5, 7, 9, 11, 13, 15], colors=GRAY, linewidths=0.8)
    ax.clabel(cs, fontsize=8, fmt="%d")
    angles = np.deg2rad(np.arange(0, 360, 22.5))
    deltas = np.array([f(x0 + h * np.cos(t), y0 + h * np.sin(t)) - f(x0, y0) for t in angles])
    cmap = plt.get_cmap("coolwarm")
    for t, d in zip(angles, deltas):
        c = cmap(0.5 + d / (2 * np.abs(deltas).max()))
        ax.annotate("", (x0 + 0.55 * np.cos(t), y0 + 0.55 * np.sin(t)), (x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=c, lw=1.6))
    u = g / np.linalg.norm(g)
    ax.annotate("", (x0 + 1.0 * u[0], y0 + 1.0 * u[1]), (x0, y0),
                arrowprops=dict(arrowstyle="-|>", color="black", lw=2.6))
    ax.text(x0 + 1.0 * u[0] + 0.05, y0 + 1.0 * u[1], "∇f = (4, 6)\n가장 많이 오름", fontsize=10)
    tang = np.array([u[1], -u[0]])
    ax.plot([x0 - 0.9 * tang[0], x0 + 0.9 * tang[0]], [y0 - 0.9 * tang[1], y0 + 0.9 * tang[1]],
            color=GREEN, lw=1.6, ls="--")
    ax.text(x0 + 0.9 * tang[0] - 0.2, y0 + 0.9 * tang[1] - 0.22, "등고선 방향\n(높이 변화 0)", color=GREEN, fontsize=9)
    ax.plot(x0, y0, "o", color="black")
    ax.set(xlim=(0.6, 3.4), ylim=(-0.4, 2.4), xlabel="x (동쪽)", ylabel="y (북쪽)",
           title="f(x, y) = x² + 3y², 점 (2, 1)에서 16방향으로 걸어 보기\n빨강 = 높이가 오름, 파랑 = 내려감")
    ax.set_aspect("equal")

    ax = axes[1]
    tt = np.linspace(0, 360, 721)
    real = [f(x0 + h * np.cos(np.deg2rad(t)), y0 + h * np.sin(np.deg2rad(t))) - f(x0, y0) for t in tt]
    pred = h * (g[0] * np.cos(np.deg2rad(tt)) + g[1] * np.sin(np.deg2rad(tt)))
    ax.plot(tt, real, color=RED, lw=2.4, label="실제 높이 변화")
    ax.plot(tt, pred, color="black", lw=1.2, ls="--", label="내적 예측 0.01 × (4cos θ + 6sin θ)")
    best = np.degrees(np.arctan2(g[1], g[0]))
    for t, txt, col in [(best, f"{best:.1f}°: 최대 +0.072\n(∇f 방향)", RED), (best + 180, f"{best + 180:.1f}°: 최소 -0.072\n(-∇f, 가장 빨리 내려감)", BLUE),
                        (best - 90 + 360, f"{best - 90 + 360:.1f}°: 0\n(등고선 방향)", GREEN), (best + 90, f"{best + 90:.1f}°: 0", GREEN)]:
        ax.axvline(t, color=col, lw=1, ls=":")
        ax.text(t + 4, (0.022 if col == RED else (-0.035 if col == BLUE else 0.006)), txt, color=col, fontsize=9, zorder=5,
                bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.set(xlim=(0, 360), xticks=range(0, 361, 45), xlabel="걷는 방향 θ (도, 0 = 동쪽, 90 = 북쪽)",
           ylabel="0.01 걸었을 때 높이 변화", title="방향에 따른 높이 변화: 코사인 모양\n최대는 gradient 방향, 직각 방향은 0")
    ax.legend(fontsize=9, loc="lower left")
    save(fig, "fig04c_gradient_directions")


def fig_gradient_field():
    """지형 전체의 gradient 화살표와, -gradient를 따라 내려가는 길 (경사하강법)."""
    f = lambda x, y: x ** 2 + 3 * y ** 2
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    X, Y = np.meshgrid(np.linspace(-3, 3, 300), np.linspace(-2, 2, 300))
    for ax, sign, title in [(axes[0], 1, "∇f: 모든 지점의 오르막 화살표\n바깥으로 갈수록 길다 (더 가파르다)"),
                            (axes[1], -1, "-∇f: 내리막 화살표와, 그것을 따라 내려가는 길\n= 경사하강법 (3장)")]:
        ax.contour(X, Y, f(X, Y), levels=[0.5, 1.5, 3, 5, 7.5, 10.5, 14], colors=GRAY, linewidths=0.8)
        qx, qy = np.meshgrid(np.linspace(-2.6, 2.6, 11), np.linspace(-1.6, 1.6, 9))
        ax.quiver(qx, qy, sign * 2 * qx, sign * 6 * qy, color=RED if sign > 0 else BLUE,
                  angles="xy", scale_units="xy", scale=12, width=0.004)
        ax.set(xlim=(-3, 3), ylim=(-2, 2), xlabel="x", ylabel="y", title=title)
        ax.set_aspect("equal")
    p = np.array([2.6, 1.5])
    path = [p.copy()]
    for _ in range(40):
        p = p - 0.06 * np.array([2 * p[0], 6 * p[1]])
        path.append(p.copy())
    path = np.array(path)
    axes[1].plot(path[:, 0], path[:, 1], "o-", color="black", ms=3, lw=1.4)
    axes[1].text(2.0, 1.75, "출발 (2.6, 1.5)", fontsize=9)
    axes[1].text(0.1, -0.35, "바닥 (0, 0)", fontsize=9)
    save(fig, "fig04d_gradient_field")



def fig_bias():
    """편향 b: 회귀선을 원점에서 떼고, 분류 경계를 평행이동하고, sigmoid를 좌우로 옮긴다."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    ax = axes[0]
    x = np.arange(1, 6.0)
    y = 2 * x + 1
    w0 = (x * y).sum() / (x * x).sum()
    xx = np.linspace(0, 5.6, 50)
    ax.plot(x, y, "o", color="black", ms=6, label="데이터 (y = 2x + 1 위의 점)")
    ax.plot(xx, 2 * xx + 1, color=BLUE, lw=2, label="편향 있음: y = 2x + 1 (MSE 0)")
    ax.plot(xx, w0 * xx, color=RED, lw=2, ls="--", label=f"편향 없음: y = {w0:.2f}x (MSE {((y - w0 * x) ** 2).mean():.2f})")
    ax.plot(0, 0, "s", color=RED, ms=6)
    ax.plot(0, 1, "o", color=BLUE, ms=6)
    ax.annotate("편향 없으면\n원점을 꼭 지난다", (0, 0), (0.6, -2.2), fontsize=9, color=RED,
                arrowprops=dict(arrowstyle="->", color=RED))
    ax.annotate("b = 1: y절편", (0, 1), (0.4, 4.5), fontsize=9, color=BLUE,
                arrowprops=dict(arrowstyle="->", color=BLUE))
    ax.set(xlim=(-0.3, 5.8), ylim=(-3, 13), xlabel="x", ylabel="y", title="회귀: 편향은 직선을 원점에서 떼어 낸다")
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.axvline(0, color=GRAY, lw=0.8)
    ax.legend(fontsize=8, loc="upper left")

    ax = axes[1]
    r = np.random.default_rng(2)
    A = r.normal([0.8, 0.8], 0.35, (30, 2))
    B = r.normal([2.4, 2.4], 0.35, (30, 2))
    ax.scatter(*A.T, color=BLUE, s=14, label="클래스 0")
    ax.scatter(*B.T, color=RED, s=14, label="클래스 1")
    t = np.linspace(-0.5, 3.5, 2)
    for b, col, ls in [(0, GRAY, ":"), (-1.5, ORANGE, "--"), (-3.2, "black", "-")]:
        ax.plot(t, -t - b, color=col, ls=ls, lw=1.8, label=f"b = {b:g}")
    ax.annotate("", (1.6 + 0.5, 1.6 + 0.5), (1.6, 1.6), arrowprops=dict(arrowstyle="-|>", color="black", lw=2))
    ax.text(2.12, 1.92, "w", fontsize=11, fontweight="bold")
    ax.set(xlim=(-0.5, 3.5), ylim=(-0.5, 3.5), xlabel=r"$x_1$", ylabel=r"$x_2$",
           title="분류: 경계 " + r"$x_1 + x_2 + b = 0$" + ", w = (1, 1) 고정\nw는 경계의 방향, b는 경계의 위치 (b = 0이면 못 나눈다)")
    ax.set_aspect("equal")
    ax.legend(fontsize=8.5, loc="lower right")

    ax = axes[2]
    z = np.linspace(-6, 6, 300)
    for b, col in [(-2, BLUE), (0, GRAY), (2, RED)]:
        ax.plot(z, 1 / (1 + np.exp(-(z + b))), color=col, lw=2, label=f"σ(x + ({b:g})), 0.5가 되는 x = {-b:g}")
        ax.axvline(-b, color=col, lw=0.8, ls=":")
    ax.axhline(0.5, color=GRAY, lw=0.8, ls="--")
    ax.set(xlabel="입력 x (w = 1)", ylabel="출력", title="활성화: b는 \"켜지는 지점\"(문턱값)을 옮긴다\n0.5가 되는 곳 = -b ÷ w")
    ax.legend(fontsize=8, loc="upper left")
    save(fig, "fig11c_bias")

if __name__ == "__main__":
    fig_terrain()
    fig_vector_basics()
    fig_three_views()
    fig_trig()
    fig_trig_why()
    fig_dot_product()
    fig_e_number()
    fig_mse()
    fig_xor()
    fig_secant_tangent()
    fig_zoom_tangent()
    fig_three_differences()
    fig_h_error()
    fig_gradient_contour()
    fig_gradient_directions()
    fig_gradient_field()
    fig_hessian()
    fig_riemann_sum()
    fig_linear_transform()
    fig_basis_columns()
    fig_det_parallelogram()
    fig_linearity_rules()
    fig_span_rank()
    fig_composition()
    fig_inverse()
    fig_jacobian_local()
    fig_eigenvectors()
    fig_eigen_uses()
    fig_svd_rank()
    fig_svd_geometry()
    fig_lr_1d()
    fig_landscape_problems()
    fig_network()
    fig_activations()
    fig_bias()
    fig_sigmoid_bce()
    fig_normal_mse()
    fig_change_of_variables()
    fig_softmax()
    fig_regression_losses()
    fig_classification_losses()
    fig_curse_of_dimensionality()
    fig_deep_features()
