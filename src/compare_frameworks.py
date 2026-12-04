"""직접 구현한 코드와 실제 라이브러리(NumPy LAPACK, PyTorch, JAX)를 같은 입력으로 비교한다.

README의 "8. 실제 프레임워크와 비교" 절에 적은 숫자를 만드는 스크립트다.
과제 코드(src/의 다른 모듈)는 바꾸지 않고, 불러와서 같은 입력을 넣기만 한다.

비교하는 것
    1. 옵티마이저: optimizer.py의 GD, Momentum, Nesterov, AdaGrad, RMSProp, Adam
       vs torch.optim (같은 시작점, 같은 학습률, 같은 gradient를 넣고 경로 비교)
       + PyTorch 옵션(dampening, weight_decay, AdamW 기본값)과 Keras식 Adam ε 위치의 차이
    2. 기울기: backprop.py의 손으로 유도한 역전파, calculus.py의 중심차분
       vs torch.autograd, jax.grad (값과 시간)
    3. 고유값: linear_algebra.py의 Power Iteration vs np.linalg.eigh (LAPACK, 값과 시간)
    4. SVD: np.linalg.svd vs torch.linalg.svd, torch.svd_lowrank (무작위 근사)
    5. 수치 안정성: sigmoid 뒤 log를 따로 계산 vs torch의 BCEWithLogitsLoss

비교용 라이브러리는 프로젝트 의존성(pyproject.toml)에 넣지 않았다. 임시 환경으로 실행한다.
    uv run --no-project --python 3.12 --with torch --with "numpy<2" --with matplotlib \\
        --with jax python src/compare_frameworks.py
    (Intel Mac용 PyTorch 마지막 버전이 2.2.2라서 Python 3.12, NumPy 1.x 조합을 쓴다.
     Apple Silicon, Linux, Windows에서는 --python 3.12와 "numpy<2" 없이도 된다.)
torch나 jax가 없으면 그 부분만 건너뛰고 NumPy 비교만 한다:
    uv run python src/compare_frameworks.py

출력은 화면과 outputs/compare_frameworks.txt 에 같이 남긴다. 시간은 컴퓨터마다 다르다.
"""

import io
import platform
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backprop import B1, B2, W1, W2, X, Y_TRUE, flatten_params, loss_of, run_fixed_example, sigmoid  # noqa: E402
from calculus import numerical_gradient  # noqa: E402
from linear_algebra import load_grayscale_image, power_iteration, svd_compress  # noqa: E402
from optimizer import (START, AdaGrad, Adam, Momentum, Nesterov, RMSProp, VanillaGD,  # noqa: E402
                       ellipse_grad, iterations_to_reach, optimize, rosenbrock_grad)
from plot_style import OUTPUTS, ROOT  # noqa: E402

try:
    import torch
except ImportError:
    torch = None

try:
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
except ImportError:
    jax = None

SEED = 42


def best_time(fn, repeat=5, number=1):
    """fn을 number번 실행하는 시간을 repeat번 재서 가장 짧은 값(초, 1회당)을 돌려준다."""
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        for _ in range(number):
            fn()
        best = min(best, (time.perf_counter() - t0) / number)
    return best


def fmt_time(sec):
    """초를 µs / ms / s 중 읽기 쉬운 단위로 바꾼다."""
    if sec < 1e-3:
        return f"{sec * 1e6:.1f} µs"
    if sec < 1:
        return f"{sec * 1e3:.2f} ms"
    return f"{sec:.2f} s"


def header(title):
    print()
    print("=" * 72)
    print(title)
    print("=" * 72)


# ---------------------------------------------------------------------------
# 1. 옵티마이저 vs torch.optim
# ---------------------------------------------------------------------------

def torch_path(make_opt, grad_fn, start, n_iters):
    """torch 옵티마이저로 n_iters걸음 이동한 경로. gradient는 grad_fn(NumPy)을 그대로 넣는다.

    autograd를 쓰지 않고 같은 gradient를 넣어서, 업데이트 규칙의 차이만 남긴다.
    """
    p = torch.tensor(list(start), dtype=torch.float64, requires_grad=True)
    opt = make_opt([p])
    path = [np.array(start, dtype=float)]
    for _ in range(n_iters):
        opt.zero_grad()
        g = grad_fn(np.array(p.detach().tolist()))
        p.grad = torch.tensor(g.tolist(), dtype=torch.float64)
        opt.step()
        path.append(np.array(p.detach().tolist()))
    return np.array(path)


def compare_optimizers():
    header("1. 직접 만든 옵티마이저 vs torch.optim (float64, 같은 시작점·학습률·gradient)")
    if torch is None:
        print("torch가 없어 건너뛴다.")
        return
    opt = torch.optim
    n = 200
    cases = [
        ("Vanilla GD (lr=0.05)", VanillaGD(lr=0.05), lambda ps: opt.SGD(ps, lr=0.05)),
        ("Momentum (lr=0.01, β=0.9)", Momentum(lr=0.01, beta=0.9),
         lambda ps: opt.SGD(ps, lr=0.01, momentum=0.9)),
        ("Nesterov (lr=0.01, β=0.9)", Nesterov(lr=0.01, beta=0.9),
         lambda ps: opt.SGD(ps, lr=0.01, momentum=0.9, nesterov=True)),
        ("AdaGrad (lr=0.5, ε=1e-8)", AdaGrad(lr=0.5, eps=1e-8),
         lambda ps: opt.Adagrad(ps, lr=0.5, eps=1e-8)),
        ("RMSProp (lr=0.01, ρ=0.9, ε=1e-8)", RMSProp(lr=0.01, rho=0.9, eps=1e-8),
         lambda ps: opt.RMSprop(ps, lr=0.01, alpha=0.9, eps=1e-8)),
        ("Adam (lr=0.1)", Adam(lr=0.1), lambda ps: opt.Adam(ps, lr=0.1)),
    ]
    print(f"지형 x² + 10y², 시작점 {START.tolist()}, {n}걸음. 차이 = 모든 걸음 중 두 위치 차이의 최댓값")
    for name, mine, make in cases:
        a = optimize(ellipse_grad, START, mine, n_iters=n)
        b = torch_path(make, ellipse_grad, START, n)
        print(f"  {name:<34} 최대 차이 {np.max(np.abs(a - b)):.1e}   마지막 위치 {np.round(a[-1], 6).tolist()}")

    start_r = np.array([-1.5, 2.0])
    a = optimize(rosenbrock_grad, start_r, Adam(lr=0.01), n_iters=5000)
    b = torch_path(lambda ps: opt.Adam(ps, lr=0.01), rosenbrock_grad, start_r, 5000)
    print(f"  로젠브록, Adam(lr=0.01), 시작 {start_r.tolist()}, 5000걸음: 최대 차이 {np.max(np.abs(a - b)):.1e}")

    print("\n같은 이름, 다른 설정: torch 옵션을 켜면 직접 만든 식과 달라진다 (x² + 10y², 200걸음)")
    base = optimize(ellipse_grad, START, Momentum(lr=0.01, beta=0.9), n_iters=n)
    damp = torch_path(lambda ps: opt.SGD(ps, lr=0.01, momentum=0.9, dampening=0.9), ellipse_grad, START, n)
    reach = iterations_to_reach(damp)
    print(f"  Momentum vs SGD(momentum=0.9, dampening=0.9): 최대 차이 {np.max(np.abs(base - damp)):.2f}, "
          f"원점 반경 0.001 도달 {iterations_to_reach(base)}걸음 vs "
          f"{f'{reach}걸음' if reach is not None else f'{n}걸음 안에 도달 못 함'}")

    mine_adam = optimize(ellipse_grad, START, Adam(lr=0.1), n_iters=n)
    adamw_default = torch_path(lambda ps: opt.AdamW(ps, lr=0.1), ellipse_grad, START, n)
    adam_l2 = torch_path(lambda ps: opt.Adam(ps, lr=0.1, weight_decay=0.1), ellipse_grad, START, n)
    adamw = torch_path(lambda ps: opt.AdamW(ps, lr=0.1, weight_decay=0.1), ellipse_grad, START, n)
    print(f"  Adam vs AdamW(기본 weight_decay=0.01): 최대 차이 {np.max(np.abs(mine_adam - adamw_default)):.1e}")
    print(f"  Adam(weight_decay=0.1, L2) vs AdamW(weight_decay=0.1): 최대 차이 {np.max(np.abs(adam_l2 - adamw)):.2f}")

    print("\nMomentum 식의 두 가지 쓰는 법 (NumPy로 계산, 50걸음째에 학습률을 0.01 → 0.005로 낮춤)")
    p_torch, v_torch = START.copy(), np.zeros(2)   # PyTorch식: v = βv + g,  θ -= lr·v (직접 만든 식과 같다)
    p_book, v_book = START.copy(), np.zeros(2)     # 교과서·Keras식: v = βv - lr·g,  θ += v
    gap_fixed = gap_sched = 0.0
    for t in range(n):
        lr = 0.01 if t < 50 else 0.005
        v_torch = 0.9 * v_torch + ellipse_grad(p_torch)
        p_torch = p_torch - lr * v_torch
        v_book = 0.9 * v_book - lr * ellipse_grad(p_book)
        p_book = p_book + v_book
        gap = np.max(np.abs(p_torch - p_book))
        if t < 50:
            gap_fixed = max(gap_fixed, gap)
        else:
            gap_sched = max(gap_sched, gap)
    print(f"  학습률이 같은 동안(0~49걸음) 최대 차이 {gap_fixed:.1e}, 학습률을 바꾼 뒤 최대 차이 {gap_sched:.1e}")

    print("\nAdam의 ε 위치 (torch식 = 직접 만든 식: √ŝ + ε / Keras식: √s + ε̂, 학습률 쪽에서 보정)")
    for g in (1.0, 1e-4, 1e-8):
        torch_like = Adam(lr=1.0).step(np.array([0.0]), np.array([g]))[0]
        m, s = 0.1 * g, 0.001 * g**2
        alpha = 1.0 * np.sqrt(1 - 0.999) / (1 - 0.9)
        keras_like = -alpha * m / (np.sqrt(s) + 1e-7)
        print(f"  첫 걸음, g = {g:g}, lr = 1: 직접 만든 식(torch, ε=1e-8) 이동 {-torch_like:.4f}, "
              f"Keras식(ε=1e-7) 이동 {-keras_like:.4f}")


# ---------------------------------------------------------------------------
# 2. 기울기: 직접 유도한 역전파, 중심차분 vs autograd
# ---------------------------------------------------------------------------

def torch_backprop_grads():
    """backprop.py와 같은 2층 신경망을 torch로 만들고 autograd로 9개 기울기를 구한다."""
    W1t = torch.tensor(W1.tolist(), dtype=torch.float64, requires_grad=True)
    b1t = torch.tensor(B1.tolist(), dtype=torch.float64, requires_grad=True)
    W2t = torch.tensor(W2.tolist(), dtype=torch.float64, requires_grad=True)
    b2t = torch.tensor(float(B2), dtype=torch.float64, requires_grad=True)
    x = torch.tensor(X.tolist(), dtype=torch.float64)
    y_pred = torch.sigmoid(W2t @ torch.sigmoid(W1t @ x + b1t) + b2t)
    loss = -(Y_TRUE * torch.log(y_pred) + (1 - Y_TRUE) * torch.log(1 - y_pred))
    loss.backward()
    return np.concatenate([np.ravel(W1t.grad.tolist()), b1t.grad.tolist(), W2t.grad.tolist(), [b2t.grad.item()]])


def jax_loss(params):
    """backprop.loss_of 와 같은 계산을 jax.numpy로 쓴 것."""
    W1j, b1j, W2j, b2j = params[:4].reshape(2, 2), params[4:6], params[6:8], params[8]
    y_pred = jax.nn.sigmoid(W2j @ jax.nn.sigmoid(W1j @ jnp.array(X) + b1j) + b2j)
    return -(Y_TRUE * jnp.log(y_pred) + (1 - Y_TRUE) * jnp.log(1 - y_pred))


def compare_gradients():
    header("2. 기울기: 직접 유도한 역전파 / 중심차분 vs torch.autograd / jax.grad (float64)")
    _, grads = run_fixed_example(verbose=False)
    g_hand = flatten_params(grads["dL/dW1"], grads["dL/db1"], grads["dL/dW2"], grads["dL/db2"])
    theta = flatten_params(W1, B1, W2, B2)
    g_num = numerical_gradient(loss_of, theta)
    print("2층 신경망 고정 예제(backprop.py), 파라미터 9개")
    print(f"  역전파(손 유도) vs 중심차분 : 최대 차이 {np.max(np.abs(g_hand - g_num)):.1e}")
    if torch is not None:
        g_t = torch_backprop_grads()
        print(f"  역전파(손 유도) vs torch    : 최대 차이 {np.max(np.abs(g_hand - g_t)):.1e}")
    if jax is not None:
        g_j = np.array(jax.grad(jax_loss)(jnp.array(theta)))
        print(f"  역전파(손 유도) vs jax.grad : 최대 차이 {np.max(np.abs(g_hand - g_j)):.1e}")

    print("\n파라미터 개수에 따른 시간: f(θ) = Σ (θᵢ² + sin θᵢ), 기울기 한 번 구하는 데 걸린 시간")

    def f_np(t):
        return np.sum(t**2 + np.sin(t))

    rng = np.random.RandomState(SEED)
    for n in (10, 1_000, 10_000):
        t = rng.randn(n)
        exact = 2 * t + np.cos(t)
        g = numerical_gradient(f_np, t)
        row = (f"  n = {n:>6,}: 중심차분 {fmt_time(best_time(lambda: numerical_gradient(f_np, t), repeat=3))}"
               f" (함수 {2 * n:,}번 계산, 오차 {np.max(np.abs(g - exact)):.0e})")
        if torch is not None:
            tt = torch.tensor(t.tolist(), dtype=torch.float64)

            def torch_grad():
                p = tt.clone().requires_grad_(True)
                torch.sum(p**2 + torch.sin(p)).backward()
                return p.grad

            err = np.max(np.abs(np.array(torch_grad().tolist()) - exact))
            row += f" | torch {fmt_time(best_time(torch_grad, number=20))} (오차 {err:.0e})"
        if jax is not None:
            gj = jax.jit(jax.grad(lambda p: jnp.sum(p**2 + jnp.sin(p))))
            tj = jnp.array(t)
            gj(tj).block_until_ready()
            err = np.max(np.abs(np.array(gj(tj)) - exact))
            row += f" | jax(jit) {fmt_time(best_time(lambda: gj(tj).block_until_ready(), number=20))} (오차 {err:.0e})"
        print(row)

    print("\nfloat32(딥러닝 기본 자료형)에서 중심차분: f(x) = x², x = 3, 정답 6")
    for h in (1e-2, 1e-3, 1e-5):
        x32, h32 = np.float32(3.0), np.float32(h)
        d32 = ((x32 + h32) ** 2 - (x32 - h32) ** 2) / (np.float32(2) * h32)
        d64 = ((3.0 + h) ** 2 - (3.0 - h) ** 2) / (2 * h)
        print(f"  h = {h:g}: float64 → {d64:.10f} (오차 {abs(d64 - 6):.0e}), "
              f"float32 → {float(d32):.6f} (오차 {abs(float(d32) - 6):.0e})")


# ---------------------------------------------------------------------------
# 3. 고유값: Power Iteration vs LAPACK
# ---------------------------------------------------------------------------

def compare_eigen():
    header("3. 고유값: 직접 만든 Power Iteration vs np.linalg.eigh (LAPACK)")
    rng = np.random.RandomState(SEED)
    A = np.array([[4.0, 1.0], [1.0, 3.0]])
    R = rng.randn(200, 200)
    S = R @ R.T / 200
    Q, _ = np.linalg.qr(rng.randn(2, 2))
    close = Q @ np.diag([1.0, 0.99]) @ Q.T
    for name, M in (("[[4, 1], [1, 3]]", A), ("무작위 대칭 200×200", S), ("고유값 1과 0.99 (2×2)", close)):
        np.random.seed(SEED)
        lam, v, iters, _ = power_iteration(M)
        vals, vecs = np.linalg.eigh(M)
        ref = vals[np.argmax(np.abs(vals))]
        np.random.seed(SEED)
        t_pi = best_time(lambda: power_iteration(M))
        t_eigh = best_time(lambda: np.linalg.eigh(M), number=20)
        print(f"  {name:<22} Power Iteration λ = {lam:.6f} ({iters}회, {fmt_time(t_pi)}) | "
              f"eigh λ = {ref:.6f} ({fmt_time(t_eigh)}, 고유값 {len(vals)}개 전부) | 상대 오차 {abs(lam - ref) / abs(ref):.1e}")


# ---------------------------------------------------------------------------
# 4. SVD
# ---------------------------------------------------------------------------

def compare_svd():
    header("4. SVD: np.linalg.svd (LAPACK gesdd) vs torch.linalg.svd / torch.svd_lowrank")
    img = load_grayscale_image(64)
    S_np = np.linalg.svd(img, compute_uv=False)
    exact10 = svd_compress(img, 10)["rel_error"]
    print(f"  64×64 사진, rank-10 근사 상대 오차 (svd_compress, 정확한 SVD): {exact10:.4f}")
    if torch is None:
        print("  torch가 없어 나머지는 건너뛴다.")
        return
    T = torch.tensor(img.tolist(), dtype=torch.float64)
    S_t = np.array(torch.linalg.svdvals(T).tolist())
    print(f"  특이값 64개, NumPy vs torch 최대 차이: {np.max(np.abs(S_np - S_t)):.1e}")
    torch.manual_seed(SEED)
    U, S, V = torch.svd_lowrank(T, q=10, niter=2)
    approx = np.array((U @ torch.diag(S) @ V.T).tolist())
    print(f"  torch.svd_lowrank(q=10, niter=2) rank-10 상대 오차: "
          f"{np.linalg.norm(img - approx) / np.linalg.norm(img):.4f} (무작위 근사)")

    rng = np.random.RandomState(SEED)
    big = rng.randn(1000, 30) @ rng.randn(30, 1000) + 0.01 * rng.randn(1000, 1000)
    Tb = torch.tensor(big.tolist(), dtype=torch.float64)
    t_full = best_time(lambda: np.linalg.svd(big, full_matrices=False), repeat=3)
    torch.manual_seed(SEED)
    t_low = best_time(lambda: torch.svd_lowrank(Tb, q=30, niter=2), repeat=3)
    U, S, V = torch.svd_lowrank(Tb, q=30, niter=2)
    approx = np.array((U @ torch.diag(S) @ V.T).tolist())
    print(f"  1000×1000 (거의 rank 30): 전체 SVD {fmt_time(t_full)} vs svd_lowrank(q=30) {fmt_time(t_low)}, "
          f"근사 상대 오차 {np.linalg.norm(big - approx) / np.linalg.norm(big):.4f}")


# ---------------------------------------------------------------------------
# 5. 수치 안정성: 확률을 거쳐 log vs logit에서 바로
# ---------------------------------------------------------------------------

def compare_stability():
    header("5. 수치 안정성: sigmoid → log 따로 계산(backprop.py 방식) vs torch BCEWithLogitsLoss")
    cache, _ = run_fixed_example(verbose=False)
    for z, y in ((float(cache["z2"]), 1.0), (40.0, 0.0), (-800.0, 1.0)):
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            p = sigmoid(z)
            naive = -(y * np.log(p) + (1 - y) * np.log(1 - p))
        row = f"  z = {z:>9.4f}, 정답 y = {y:.0f}: 직접 계산 BCE = {naive:.4f}"
        if torch is not None:
            stable = torch.nn.functional.binary_cross_entropy_with_logits(
                torch.tensor(z, dtype=torch.float64), torch.tensor(y, dtype=torch.float64)).item()
            row += f" | BCEWithLogitsLoss = {stable:.4f}"
        print(row)


def main():
    buf = io.StringIO()

    class Tee:
        def write(self, s):
            sys.__stdout__.write(s)
            buf.write(s)

        def flush(self):
            sys.__stdout__.flush()

    with redirect_stdout(Tee()):
        print(f"Python {platform.python_version()}, NumPy {np.__version__}, "
              f"PyTorch {torch.__version__ if torch else '없음'}, JAX {jax.__version__ if jax else '없음'}, "
              f"{platform.system()} {platform.machine()}")
        compare_optimizers()
        compare_gradients()
        compare_eigen()
        compare_svd()
        compare_stability()
    OUTPUTS.mkdir(exist_ok=True)
    path = OUTPUTS / "compare_frameworks.txt"
    path.write_text(buf.getvalue(), encoding="utf-8")
    print(f"\n[저장] {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
