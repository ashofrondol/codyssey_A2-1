"""docs/ 공부용 문서의 '계보' 절에 쓰는 그림 3장을 만드는 스크립트.

- fig19_lineage_gradient.png : 기울기를 구하는 방법의 계보 (1장)
- fig20_lineage_loss.png     : 파라미터 추정과 손실 함수의 계보 (5장)
- fig21_lineage_eigen.png    : 고유값·SVD 계산법의 계보 (6장)

빨간 굵은 테두리 + 굵은 글씨 = 이 과제가 직접 구현한 것,
주황 점선 테두리 = 8장에서 비교한 실제 라이브러리.
가로 위치는 시간 순서만 나타내고, 간격은 실제 연도 비율이 아니다.
연도는 각 장의 계보 절에 적은 원문 또는 참고문헌에서 확인한 것만 적었다.

실행:
    uv run python docs/figures/make_lineage.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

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
        "figure.dpi": 130,
    }
)

RED, ORANGE, GRAY, INK = "#E24B4A", "#BA7517", "#888780", "#2C2C2A"
LANE_COLORS = ["#E6F1FB", "#E1F5EE", "#FBEAF0", "#F1EFE8", "#EEEDFE"]


def draw_lineage(name, title, lanes, columns, nodes, edges, figsize=(14, 6.4)):
    """계보 그림 하나를 그린다.

    lanes   : 위에서부터 갈래 이름 목록
    columns : 가로 칸마다 붙일 시대 이름 (아래 눈금)
    nodes   : {key: (칸 번호, 갈래 번호, 글, 종류)}  종류 = "ours" | "lib" | "plain"
    edges   : [(시작 key, 끝 key, 점선 여부[, 휘는 정도])]
    """
    fig, ax = plt.subplots(figsize=figsize)
    n_lane, n_col = len(lanes), len(columns)
    ax.set_xlim(-1.35, n_col - 0.2)
    ax.set_ylim(-0.6, n_lane - 0.25)
    ax.axis("off")

    for i, lane in enumerate(lanes):
        y = n_lane - 1 - i
        ax.axhspan(y - 0.47, y + 0.47, color=LANE_COLORS[i % len(LANE_COLORS)], zorder=0)
        ax.text(-1.3, y, lane, va="center", ha="left", fontsize=10.5, fontweight="bold", color=INK)
    for c, label in enumerate(columns):
        ax.text(c, -0.55, label, ha="center", va="center", fontsize=9, color=GRAY)

    artists = {}
    for key, (c, lane_idx, text, kind) in nodes.items():
        y = n_lane - 1 - lane_idx
        if kind == "ours":
            box = dict(boxstyle="round,pad=0.35", fc="white", ec=RED, lw=2.6)
            t = ax.text(c, y, text, ha="center", va="center", fontsize=9.2,
                        fontweight="bold", color=RED, bbox=box, zorder=3)
        elif kind == "lib":
            box = dict(boxstyle="round,pad=0.35", fc="white", ec=ORANGE, lw=1.6, ls="--")
            t = ax.text(c, y, text, ha="center", va="center", fontsize=8.8,
                        color=INK, bbox=box, zorder=3)
        else:
            box = dict(boxstyle="round,pad=0.35", fc="white", ec=GRAY, lw=1.0)
            t = ax.text(c, y, text, ha="center", va="center", fontsize=8.8,
                        color=INK, bbox=box, zorder=3)
        artists[key] = t

    fig.canvas.draw()  # 글상자 크기를 확정해야 화살표가 상자 가장자리에서 멈춘다
    for edge in edges:
        a, b, dashed = edge[:3]
        rad = edge[3] if len(edge) > 3 else 0.0
        ax.annotate(
            "", xy=artists[b].get_position(), xytext=artists[a].get_position(),
            arrowprops=dict(
                arrowstyle="-|>", color=GRAY if dashed else INK, lw=1.1,
                ls="--" if dashed else "-", mutation_scale=12,
                patchA=artists[a].get_bbox_patch(), patchB=artists[b].get_bbox_patch(),
                connectionstyle=f"arc3,rad={rad}",
            ),
            zorder=2,
        )

    handles = [
        plt.Line2D([], [], color=RED, lw=2.6, label="이 과제가 직접 구현"),
        plt.Line2D([], [], color=ORANGE, lw=1.6, ls="--", label="8장에서 비교한 라이브러리"),
        plt.Line2D([], [], color=INK, lw=1.1, label="앞 방법을 직접 고치거나 넓힘"),
        plt.Line2D([], [], color=GRAY, lw=1.1, ls="--", label="아이디어를 물려받음 / 검산에 씀"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=4,
              fontsize=9, frameon=False)
    ax.set_title(title, fontsize=13, fontweight="bold", color=INK, pad=10)
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


def fig_lineage_gradient():
    lanes = ["수치 미분\n(값 차이로 근사)", "손·기호 미분\n(공식)",
             "자동 미분\nforward mode", "자동 미분 reverse\nmode = 역전파"]
    columns = ["고전 수치해석", "1950년대", "1964", "1970", "1974", "1980", "1986", "1989", "2010년대 후반"]
    nodes = {
        "fd": (0, 0, "중심차분\n(유한 차분)\n이 과제 calculus.py", "ours"),
        "hand": (0, 1, "손으로 공식 유도\n(해석적 미분)\n이 과제 backprop.py ①~⑥", "ours"),
        "sym": (4, 1, "기호 미분\n컴퓨터 대수 시스템\n(식이 너무 길어짐)", "plain"),
        "idea": (1, 2, "자동 미분 아이디어\nNolan 1953\nBeda 외 1959", "plain"),
        "wengert": (2, 2, "forward mode\nWengert 1964", "plain"),
        "griewank": (7, 2, "자동 미분 부활\nGriewank 1989", "plain"),
        "linn": (3, 3, "reverse mode\n첫 기술\nLinnainmaa 1970", "plain"),
        "werbos": (4, 3, "역전파의\n초기 사례\nWerbos 1974", "plain"),
        "speel": (5, 3, "첫 자동 구현\nSpeelpenning 1980", "plain"),
        "rumel": (6, 3, "역전파 대중화\nRumelhart 외 1986\n이 과제 backprop.py", "ours"),
        "fw": (8, 3, "PyTorch autograd\nJAX grad\n(8장 비교)", "lib"),
    }
    edges = [
        ("hand", "sym", False),
        ("idea", "wengert", False),
        ("wengert", "griewank", False),
        ("linn", "werbos", False),
        ("werbos", "speel", False),
        ("speel", "rumel", True),
        ("rumel", "fw", False),
        ("griewank", "fw", True),
        ("hand", "rumel", True),
        ("fd", "rumel", True),
    ]
    draw_lineage("fig19_lineage_gradient", "기울기를 구하는 방법의 계보: 이 과제는 어디쯤인가",
                 lanes, columns, nodes, edges)


def fig_lineage_loss():
    lanes = ["회귀 손실\n(숫자 맞히기)", "최대우도\n(MLE)", "분류 손실\n(확률 맞히기)", "정보 이론"]
    columns = ["1805", "1809", "1922", "1944", "1948", "1951", "1964", "이 과제"]
    nodes = {
        "legendre": (0, 0, "최소제곱법\nLegendre 1805", "plain"),
        "gauss": (1, 0, "최소제곱 + 정규분포\nGauss 1809", "plain"),
        "huber": (6, 0, "강건 추정\n(이상치에 덜 민감)\nHuber 1964", "plain"),
        "mse": (7, 0, "MSE = 정규분포 MLE\n④ w = 2.055", "ours"),
        "fisher": (2, 1, "최대우도법\nFisher 1922\n(동전 예: p = x/n)", "plain"),
        "bce": (7, 1, "BCE = 베르누이 MLE\n⑤ p = 0.70", "ours"),
        "logit": (3, 2, "logit\nBerkson 1944", "plain"),
        "softce": (7, 2, "softmax + CE\n= 카테고리 MLE\n기울기 = 예측 - 정답", "ours"),
        "shannon": (4, 3, "엔트로피 H\nShannon 1948", "plain"),
        "kl": (5, 3, "KL 발산\nKullback·Leibler 1951", "plain"),
        "info": (7, 3, "CE = H + KL\n⑥ 보너스", "ours"),
    }
    edges = [
        ("legendre", "gauss", False),
        ("gauss", "mse", False),
        ("fisher", "mse", False, 0.25),
        ("fisher", "bce", False),
        ("logit", "softce", True),
        ("bce", "softce", False),
        ("shannon", "kl", False),
        ("kl", "info", False),
        ("gauss", "fisher", True),
        ("huber", "mse", True),
    ]
    draw_lineage("fig20_lineage_loss", "파라미터 추정과 손실 함수의 계보: 이 과제는 어디쯤인가",
                 lanes, columns, nodes, edges)


def fig_lineage_eigen():
    lanes = ["반복법\n(행렬 × 벡터만 씀)", "전체 고유값 분해", "SVD", "무작위 근사"]
    columns = ["1873–74", "1929", "1936", "1950", "1961", "1965–70", "1998", "2011", "이 과제 / 라이브러리"]
    nodes = {
        "power": (1, 0, "Power Iteration\nvon Mises ·\nPollaczek-Geiringer 1929", "plain"),
        "lanczos": (3, 0, "Lanczos 1950\n(큰 희소 행렬)", "plain"),
        "pagerank": (6, 0, "PageRank\nBrin · Page 1998", "plain"),
        "ours_power": (8, 0, "power_iteration\n이 과제 (21회, 오차 2.3e-13)", "ours"),
        "qr": (4, 1, "QR 알고리즘\nFrancis 1961\nKublanovskaya 1961", "plain"),
        "lapack": (8, 1, "LAPACK\nnp.linalg.eig / eigh / svd\n(8장 비교)", "lib"),
        "beltrami": (0, 2, "SVD 발견\nBeltrami 1873\nJordan 1874", "plain"),
        "ey": (2, 2, "최적 저랭크 근사\nEckart · Young 1936", "plain"),
        "gk": (5, 2, "SVD 계산법\nGolub · Kahan 1965\nGolub · Reinsch 1970", "plain"),
        "ours_svd": (8, 2, "svd_compress (rank-k)\n이 과제 k = 10: 오차 18.3%", "ours"),
        "halko": (7, 3, "무작위 SVD\nHalko 외 2011", "plain"),
        "lowrank": (8, 3, "torch.svd_lowrank\n(8장 비교, 34배 빠름)", "lib"),
    }
    edges = [
        ("power", "lanczos", False),
        ("lanczos", "pagerank", True),
        ("power", "ours_power", True, -0.1),
        ("power", "qr", True),
        ("qr", "lapack", False),
        ("beltrami", "ey", False),
        ("ey", "gk", True),
        ("gk", "lapack", False),
        ("ey", "ours_svd", True),
        ("lapack", "ours_svd", True),
        ("halko", "lowrank", False),
    ]
    draw_lineage("fig21_lineage_eigen", "고유값·SVD 계산법의 계보: 이 과제는 어디쯤인가",
                 lanes, columns, nodes, edges, figsize=(15, 6.4))


if __name__ == "__main__":
    fig_lineage_gradient()
    fig_lineage_loss()
    fig_lineage_eigen()
