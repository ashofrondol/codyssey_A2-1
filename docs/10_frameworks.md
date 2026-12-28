# 8장. 실제 프레임워크와 비교: 직접 만든 것과 무엇이 다른가

직접 만든 코드와 PyTorch·JAX·LAPACK을 같은 입력으로 비교해, 무엇이 같고 무엇이 다른지 알 수 있다.

[← 이전: 7장 차원의 저주](09_high_dimensions.md) · [README](../README.md) · [다음: 용어 사전 →](11_glossary.md)

## 목차

- [한눈에 보기](#한눈에-보기)
- [직접 만든 것과 실제 라이브러리 짝 맞추기](#직접-만든-것과-실제-라이브러리-짝-맞추기)
- [비교 실험은 어떻게 했나](#비교-실험은-어떻게-했나)
- [옵티마이저: 식은 같고, 이름과 기본값이 다르다](#옵티마이저-식은-같고-이름과-기본값이-다르다)
- [기울기: 수치 미분, 손으로 유도한 역전파, 자동 미분](#기울기-수치-미분-손으로-유도한-역전파-자동-미분)
- [고유값과 SVD: Power Iteration vs LAPACK](#고유값과-svd-power-iteration-vs-lapack)
- [수치 안정성: 라이브러리가 몰래 해 주는 일](#수치-안정성-라이브러리가-몰래-해-주는-일)
- [정리: 직접 만들기와 라이브러리 쓰기](#정리-직접-만들기와-라이브러리-쓰기)

---

## 한눈에 보기

이 과제에서는 미분, 옵티마이저, 역전파, 고유값을 NumPy로 **직접** 만들었다. 실제 일에서는 PyTorch, JAX, NumPy의 `np.linalg` 같은 라이브러리가 이 일을 대신한다. 그렇다면 우리가 만든 것과 라이브러리는 얼마나 같고, 무엇이 다를까? **같은 입력을 넣고 숫자로 비교했다** (`src/compare_frameworks.py`).

결론부터 말하면 세 가지다.

1. **식이 같으면 결과도 같다.** 직접 만든 GD, Momentum, Nesterov, AdaGrad, RMSProp은 `torch.optim`과 200걸음 동안 위치가 **완전히 같았고**(차이 0), Adam은 차이가 0.0000000000000009(8.9e-16) 정도였다. 직접 유도한 역전파 기울기 9개도 PyTorch autograd와 **차이 0**이었다.
2. **같은 이름이어도 식과 기본값이 다를 수 있다.** "Momentum"을 쓰는 방법이 라이브러리마다 다르고, Adam의 ε(엡실론)을 더하는 자리도 다르다. 옵션 하나(`dampening`, `weight_decay`)로 경로가 크게 바뀐다.
3. **차이는 속도, 수치 안정성, 기능 범위에서 난다.** 파라미터 10,000개의 기울기를 구할 때 중심차분은 3.48초, PyTorch autograd는 0.0002초였다. 라이브러리는 아주 큰 수나 아주 작은 수에서도 `inf`가 나오지 않게 계산 순서를 바꿔 두고, GPU, 학습률 스케줄러, 저장·불러오기 같은 기능을 함께 준다.

## 직접 만든 것과 실제 라이브러리 짝 맞추기

| 직접 만든 것 | 파일 | 실제로 쓰는 라이브러리 | 계산 방식의 차이 |
|---|---|---|---|
| 회전·스케일·전단 행렬 | `src/linear_algebra.py` | `scipy.ndimage.affine_transform`, `torchvision.transforms.functional.affine` | 식(2×2 행렬 곱)은 같다. 라이브러리는 사진 픽셀을 옮길 때 빈칸을 채우는 보간까지 해 준다 |
| 넓이 비율로 det 확인 (신발끈 공식) | `src/linear_algebra.py` | `np.linalg.det` | 라이브러리는 넓이를 재지 않고, 행렬을 삼각형 모양으로 바꾼 뒤(LU 분해) 대각선 숫자를 곱한다 |
| Power Iteration | `src/linear_algebra.py` | `np.linalg.eigh`, `np.linalg.eig` (안에서 LAPACK 호출) | 곱하고 길이 맞추기를 반복하는 대신, 행렬을 거의 대각선 모양으로 바꾸는 방법(QR 알고리즘 계열)으로 **모든** 고유값을 한 번에 구한다 |
| SVD 압축 (큰 특이값 k개만 남기기) | `src/linear_algebra.py` | `np.linalg.svd`, `torch.svd_lowrank`, scikit-learn `TruncatedSVD` | SVD 자체는 원래도 `np.linalg.svd`(LAPACK)를 썼다. 큰 행렬에서는 무작위 근사로 앞쪽 k개만 빠르게 구하는 방법을 쓴다 |
| 중심차분 미분, gradient | `src/calculus.py` | PyTorch `autograd`, `jax.grad` | 두 점의 차이로 근사하지 않고, 계산 과정을 기록해 연쇄 법칙으로 정확한 기울기를 구한다 (자동 미분) |
| 적분 (`np.trapezoid`, 사다리꼴 합) | `src/probability.py` | `scipy.integrate.quad` | 칸을 똑같이 나누지 않고, 곡선이 많이 휘는 곳만 더 잘게 나눈다 |
| GD, SGD, Momentum, Nesterov, AdaGrad, RMSProp, Adam | `src/optimizer.py` | `torch.optim.SGD`, `Adagrad`, `RMSprop`, `Adam`, `AdamW` | 식은 같다(아래 실험). 기본값과 옵션이 다르다 |
| Newton, Levenberg–Marquardt 방식 | `src/optimizer.py` | `torch.optim.LBFGS`, `scipy.optimize.minimize` | Hessian을 직접 구하지 않고, 지나온 gradient 몇 개로 휜 정도를 짐작한다 (준-Newton) |
| 손으로 유도한 역전파 ①\~⑥ | `src/backprop.py` | `loss.backward()` (autograd) | 같은 연쇄 법칙이다. 사람이 단계마다 식을 쓰는 대신 프로그램이 계산 그래프를 따라 자동으로 거꾸로 곱한다 |
| sigmoid, BCE, softmax, Cross-Entropy | `src/backprop.py`, `src/probability.py` | `BCEWithLogitsLoss`, `CrossEntropyLoss` | 라이브러리는 확률로 바꾸기 전 점수(logit)를 받아, 큰 수에서도 넘치지 않는 순서로 계산한다 |
| 정규분포, 베르누이 분포 | `src/probability.py` | `torch.distributions`, `scipy.stats` | 확률 대신 log 확률(`log_prob`)을 바로 돌려줘서 아주 작은 확률도 0이 되지 않는다 |

## 비교 실험은 어떻게 했나

```bash
uv run --no-project --python 3.12 --with torch --with "numpy<2" --with matplotlib \
    --with jax python src/compare_frameworks.py
```

- 비교용 라이브러리(PyTorch, JAX)는 과제 의존성(`pyproject.toml`)에 넣지 않고, 위처럼 **임시 환경**으로만 설치해 실행했다. torch, jax가 없으면 `uv run python src/compare_frameworks.py`로 NumPy 비교만 실행된다.
- 실행 환경: Python 3.12, NumPy 1.26.4, PyTorch 2.2.2, JAX 0.4.38, Intel Mac (x86_64). Intel Mac용 PyTorch는 2.2.2가 마지막 버전이라서 Python 3.12와 NumPy 1.x 조합을 썼다. 다른 컴퓨터에서는 `--python 3.12`와 `"numpy<2"`가 없어도 된다.
- 공정하게 비교하려고 PyTorch도 **float64**(소수점 약 16자리)로 계산했다. 옵티마이저 비교에서는 autograd를 쓰지 않고 **같은 gradient 함수**(`ellipse_grad` 등)의 값을 그대로 넣어, 업데이트 식의 차이만 남겼다.
- 전체 출력은 `outputs/compare_frameworks.txt`에 저장했다. 시간은 컴퓨터와 실행할 때마다 조금씩 다르다.

## 옵티마이저: 식은 같고, 이름과 기본값이 다르다

**1) 같은 설정이면 경로가 같다**

지형 x² + 10y², 시작점 (5, 5), 200걸음. "최대 차이"는 200걸음 중 두 위치가 가장 많이 벌어진 값이다.

| 직접 만든 것 | 같은 설정의 PyTorch | 최대 차이 |
|---|---|---|
| `VanillaGD(lr=0.05)` | `SGD(lr=0.05)` | 0 |
| `Momentum(lr=0.01, beta=0.9)` | `SGD(lr=0.01, momentum=0.9)` | 0 |
| `Nesterov(lr=0.01, beta=0.9)` | `SGD(lr=0.01, momentum=0.9, nesterov=True)` | 0 |
| `AdaGrad(lr=0.5, eps=1e-8)` | `Adagrad(lr=0.5, eps=1e-8)` | 0 |
| `RMSProp(lr=0.01, rho=0.9, eps=1e-8)` | `RMSprop(lr=0.01, alpha=0.9, eps=1e-8)` | 0 |
| `Adam(lr=0.1)` | `Adam(lr=0.1)` | 8.9e-16 |
| `Adam(lr=0.01)`, 로젠브록, 5000걸음 | `Adam(lr=0.01)` | 3.1e-15 |

Adam만 아주 작은 차이가 나는 이유는 **같은 식을 다른 순서로 계산**하기 때문이다. 직접 만든 코드는 m̂ = m ÷ (1 − β₁ᵗ)를 먼저 구하고, PyTorch는 (학습률 ÷ (1 − β₁ᵗ)) × m처럼 묶는 순서가 다르다. 수학으로는 같지만, 컴퓨터는 소수점 16자리쯤에서 반올림을 하므로 끝자리가 달라진다. 5000걸음을 가도 0.000000000000003 정도라서 같은 결과로 봐도 된다.

**2) 기본값이 다르다**

라이브러리를 숫자 없이 `torch.optim.Adam(params)`처럼 부르면 아래 기본값이 들어간다. 이 과제의 실험값과 다르므로, 같은 결과를 원하면 숫자를 꼭 적어 줘야 한다.

| 알고리즘 | 직접 만든 클래스의 기본값 (`src/optimizer.py`) | PyTorch 기본값 | 다른 점 |
|---|---|---|---|
| GD, SGD | `VanillaGD` lr = 0.1, `SGD` lr = 0.05 | `SGD`: lr = 0.001, momentum = 0 | PyTorch는 클래스 하나(`SGD`)에 `momentum`을 주면 Momentum, `nesterov=True`면 Nesterov가 된다 |
| Momentum | lr = 0.1, β = 0.9 | (`SGD`에 `momentum=0.9`를 직접 준다) | 아래 3)처럼 식을 쓰는 법이 여러 가지다 |
| AdaGrad | lr = 0.5, ε = 1e-8 | lr = 0.01, ε = 1e-10 | ε이 100배 작다 |
| RMSProp | lr = 0.01, ρ = 0.9, ε = 1e-8 | lr = 0.01, alpha(= ρ) = 0.99, ε = 1e-8 | PyTorch는 ρ를 `alpha`라고 부르고, 기본값이 0.99라서 더 오래된 gradient까지 기억한다 |
| Adam | lr = 0.1, β₁ = 0.9, β₂ = 0.999, ε = 1e-8 | lr = 0.001, 나머지 같음 | 학습률 기본값이 100배 작다. 신경망에서는 0.001이 무난한 출발점이다 |
| AdamW | (직접 만들지 않음) | lr = 0.001, weight_decay = 0.01 | 기본값부터 weight decay가 켜져 있다 |
| Keras Adam (참고) | | lr = 0.001, ε = 1e-7 | ε 기본값과 ε을 더하는 자리가 다르다 (아래 4) |

**3) Momentum은 쓰는 법이 세 가지다**

| 이름 | 식 | 어디서 쓰나 |
|---|---|---|
| ① 이 과제와 PyTorch | v ← βv + g, θ ← θ − lr·v | `src/optimizer.py`, `torch.optim.SGD(momentum=...)` |
| ② 교과서식 | v ← βv − lr·g, θ ← θ + v | Sutskever 외(2013) 논문, Keras `SGD(momentum=...)` |
| ③ 평균식 (dampening) | v ← βv + (1 − β)g, θ ← θ − lr·v (첫 걸음만 v = g) | PyTorch `SGD(momentum=0.9, dampening=0.9)` |

- ①과 ②는 학습률이 **바뀌지 않는 동안에는 완전히 같은 경로**다. ②의 v는 ①의 v에 −lr을 곱해 둔 것뿐이기 때문이다. 실제로 50걸음 동안 차이는 6.7e-16이었다.
- 그런데 50걸음째에 학습률을 0.01 → 0.005로 낮추면 달라진다(최대 차이 0.17). ①은 지금까지 모은 속도 v 전체에 새 학습률을 곱하고, ②는 이미 이전 학습률이 곱해진 속도를 그대로 들고 간다. 학습 중에 학습률을 바꾸는 스케줄러를 쓸 때 이 차이가 드러난다.
- ③은 gradient에 (1 − β) = 0.1을 곱해서 넣으므로, 같은 학습률에서 보폭이 약 10분의 1이 된다. 직접 만든 Momentum은 153걸음 만에 원점 반경 0.001에 들어갔지만, ③은 200걸음 안에 들어가지 못했다(두 경로의 최대 차이 5.68).

**4) Adam의 ε은 어디에 더하나**

ε은 "0으로 나누기"를 막는 아주 작은 수다. 어디에 더하느냐에 따라, gradient가 아주 작을 때 보폭이 달라진다.

- 직접 만든 식 = PyTorch: θ ← θ − lr × m̂ ÷ (√ŝ + ε), ε = 1e-8. 보정한 값(ŝ)의 제곱근에 ε을 더한다.
- Keras(TensorFlow): θ ← θ − (lr × √(1 − β₂ᵗ) ÷ (1 − β₁ᵗ)) × m ÷ (√s + ε), ε = 1e-7. 보정을 학습률 쪽으로 옮기고, 보정 **전** 값(s)의 제곱근에 ε을 더한다. Adam 논문이 "더 빠른 계산 순서"로 소개한 방식이다.

> "Note that the efficiency of algorithm 1 can, at the expense of clarity, be improved upon by changing the order of computation, e.g. by replacing the last three lines in the loop with the following lines: αt = α · √(1 − β2^t)/(1 − β1^t) and θt ← θt−1 − αt · mt/(√vt + ε̂)." (Adam 논문 Section 2. 추출본에서 식의 배치가 깨져 원래 모양으로 옮김)

논문은 이 순서를 "알아보기는 어렵지만 더 효율적"이라고만 했다. ε에 모자(ε̂)를 씌운 것은 원래 식의 ε과 **다른 값**이라는 뜻이고, 그래서 아래처럼 gradient가 아주 작을 때 두 방식의 보폭이 달라진다.

lr = 1로 첫 걸음을 비교하면 (Keras식은 식을 NumPy로 옮겨 계산했다):

| gradient 크기 g | 직접 만든 식 (= PyTorch) 이동 거리 | Keras식 이동 거리 |
|---|---|---|
| 1 | 1.0000 | 1.0000 |
| 0.0001 | 0.9999 | 0.9693 |
| 0.00000001 (1e-8) | 0.5000 | 0.0032 |

gradient가 보통 크기면 차이가 없다. gradient가 ε만큼 작아지면 ε이 분모를 차지해 보폭이 줄어드는데, Keras식은 ε이 더 크고(1e-7) 더 작은 값(√s)에 더해져서 훨씬 일찍, 훨씬 많이 줄어든다. 같은 "Adam"이라도 라이브러리를 바꾸면 결과가 조금 달라지는 이유 중 하나다.

**5) weight decay: Adam의 옵션과 AdamW는 다르다**

weight decay는 "파라미터가 너무 커지지 않게 매 걸음 0 쪽으로 조금 당기는 것"이다. 당기는 방법이 두 가지다.

- `Adam(weight_decay=0.1)`: gradient에 0.1 × θ를 **더한 뒤** Adam 계산을 한다 (L2 정규화). 그런데 Adam은 gradient를 √ŝ로 나누므로, gradient가 큰 방향에서는 당기는 힘도 같이 나눠져 약해진다.
- `AdamW(weight_decay=0.1)`: Adam 계산과 **따로**, θ ← θ − lr × 0.1 × θ로 직접 당긴다 (Loshchilov & Hutter, 2019). 방향마다 똑같은 비율로 당긴다.

같은 0.1인데도 두 경로의 최대 차이는 0.82였다. 또 `AdamW`를 숫자 없이 부르면 weight_decay = 0.01이 켜져 있어서, 직접 만든 Adam과 경로가 0.099까지 벌어졌다. 지금 큰 모델 학습에서는 대부분 AdamW를 쓴다.

**이 방법은 어디서 왔나** (원 논문에서: Loshchilov & Hutter 2019, *Decoupled Weight Decay Regularization*. 2장 [연표](04_optimizers.md#연표)의 AdamW)

> "L2 regularization and weight decay regularization are equivalent for standard stochastic gradient descent (when rescaled by the learning rate), but as we demonstrate this is not the case for adaptive gradient algorithms, such as Adam." (Abstract)

SGD에서는 L2 정규화와 weight decay가 같은 것이지만, Adam처럼 방향마다 보폭을 바꾸는 알고리즘에서는 **같지 않다**. 그래서 weight decay를 gradient 계산에서 떼어 내(decoupling) 따로 적용한 것이 AdamW다. 위 실험에서 같은 0.1인데도 두 경로가 최대 0.82 벌어진 것이 이 차이다.

**6) 그 밖에 라이브러리에만 있는 것**

| 기능 | 뜻 | 직접 만든 코드 |
|---|---|---|
| `amsgrad=True` | Adam에서 ŝ의 지금까지 최댓값을 써서, 보폭이 갑자기 커지지 않게 한다 | 없음 |
| `centered=True` (RMSprop) | gradient 제곱의 평균 대신 분산(평균을 뺀 흩어짐)으로 나눈다 | 없음 |
| 파라미터 그룹 | 층마다 다른 학습률, weight decay를 준다 | 파라미터가 벡터 하나 |
| 학습률 스케줄러 | `torch.optim.lr_scheduler`로 학습 중에 학습률을 줄이거나 늘린다 | 학습률 고정 |
| `state_dict()` | m, s 같은 옵티마이저 상태를 저장하고 이어서 학습한다 | 없음 |
| GPU, `foreach`, `fused` | 수백만 개 파라미터를 한꺼번에(병렬로) 갱신한다 | NumPy, CPU |
| `LBFGS` | Hessian 없이 지나온 gradient로 Newton을 흉내 낸다 | Hessian을 직접 넣는 Newton |

## 기울기: 수치 미분, 손으로 유도한 역전파, 자동 미분

**1) 값: 손 유도 역전파 = autograd**

4장의 2층 신경망 고정 예제(파라미터 9개)에서 기울기를 세 방법으로 구해 비교했다.

| 비교 | 9개 기울기의 최대 차이 |
|---|---|
| 손으로 유도한 역전파 vs 중심차분 (`src/calculus.py`) | 1.1e-11 |
| 손으로 유도한 역전파 vs PyTorch `loss.backward()` | 0 |
| 손으로 유도한 역전파 vs `jax.grad` | 5.6e-17 |

손으로 유도한 ①\~⑥과 autograd가 하는 일은 **같은 연쇄 법칙**이라서 끝자리까지 같다. 중심차분만 0.00000000001 정도 다른데, 이것은 차분이 근사값이라서 생기는 오차다([1장의 "h는 작을수록 좋을까?"](02_calculus.md#h는-작을수록-좋을까)).

autograd가 하는 일을 이 과제의 말로 바꾸면 이렇다.

1. **순전파 때 기록한다.** `W1 @ x + b1`, `sigmoid`, `log`를 계산할 때마다, 무엇과 무엇으로 무엇을 만들었는지(계산 그래프)와 그 단계의 기울기 규칙을 적어 둔다.
2. **`backward()`가 거꾸로 곱한다.** 손실에서 출발해 기록을 뒤에서부터 따라가며 기울기를 곱하고, 한 변수가 여러 곳에 쓰였으면 더한다. [4장 "역전파 유도: 단계별로"](06_backprop.md#역전파-유도-단계별로)의 ①\~⑥을 프로그램이 대신 쓰는 것이다.
3. JAX의 `jax.grad(f)`는 기록 대신 **함수 f를 받아 "기울기를 돌려주는 새 함수"를 만든다.** `jax.jit`을 붙이면 그 함수를 미리 컴파일해 더 빨라진다.

**2) 속도: 파라미터가 많아지면 차이가 폭발한다**

f(θ) = Σ (θᵢ² + sin θᵢ)의 기울기를 한 번 구하는 데 걸린 시간 (오차는 정확한 답 2θ + cos θ와의 최대 차이):

| 파라미터 개수 | 중심차분 (직접 구현) | PyTorch autograd | JAX `grad` + `jit` |
|---|---|---|---|
| 10 | 221.1 µs (함수 20번, 오차 1e-10) | 123.9 µs (오차 0) | 14.1 µs (오차 0) |
| 1,000 | 45.25 ms (함수 2,000번, 오차 1e-8) | 133.7 µs (오차 9e-16) | 42.4 µs (오차 0) |
| 10,000 | **3.48 s** (함수 20,000번, 오차 1e-7) | **221.1 µs** (오차 9e-16) | **168.7 µs** (오차 0) |

(µs는 100만 분의 1초, ms는 1000분의 1초다.)

- 중심차분은 파라미터가 1,000개에서 10,000개로 10배 늘자 시간이 약 77배 늘었다. 파라미터마다 함수를 2번씩 계산하고, 그 함수 한 번 계산도 파라미터 수만큼 일을 하기 때문이다(10배 × 10배에 가깝다).
- PyTorch autograd는 파라미터가 1,000배(10개 → 10,000개) 늘어도 시간이 2배도 안 늘었다. [1장 "기울기를 구하는 다른 방법들"](02_calculus.md#기울기를-구하는-다른-방법들)에서 말한 "순전파 1번 + 역전파 1번"이 실제 숫자로 나타난 것이다.
- 파라미터가 10개일 때는 차이가 작다. 아주 작은 계산에서는 라이브러리를 부르는 준비 시간이 대부분이라서다.

**3) float32에서는 중심차분이 더 나빠진다**

딥러닝 라이브러리는 속도와 메모리 때문에 기본으로 **float32**(소수점 약 7자리)를 쓴다. f(x) = x², x = 3에서 중심차분(정답 6)을 두 자료형으로 계산하면:

| h | float64 (이 과제) | float32 (딥러닝 기본) |
|---|---|---|
| 0.01 | 6.0000000000 (오차 1e-13) | 5.999994 (오차 6e-6) |
| 0.001 | 6.0000000000 (오차 7e-13) | 5.999565 (오차 4e-4) |
| 0.00001 (이 과제의 기본 h) | 6.0000000000 (오차 4e-11) | 6.008148 (오차 8e-3) |

float32에서 h = 0.00001을 쓰면 오차가 0.008로, 과제 기준(1e-4)을 넘는다. 1장의 "h가 너무 작으면 반올림 오차가 커진다"가 float32에서는 훨씬 일찍 일어난다. 그래서 PyTorch의 기울기 검증 도구 `torch.autograd.gradcheck`도 float64로 검사하도록 권한다.

## 고유값과 SVD: Power Iteration vs LAPACK

**1) 고유값**

`np.linalg.eigh`(대칭 행렬용)와 `np.linalg.eig`(일반 행렬용)는 수십 년 동안 다듬어진 Fortran 라이브러리 **LAPACK**을 부른다. 행렬에 특별한 행렬을 앞뒤로 곱해 거의 대각선만 남는 모양으로 바꾸는 방법(QR 알고리즘과 그 개량판)으로, 고유값을 **모두** 한꺼번에 구한다.

| 행렬 | Power Iteration (직접 구현) | `np.linalg.eigh` | 상대 오차 |
|---|---|---|---|
| [[4, 1], [1, 3]] | λ = 4.618034, 21회, 344.8 µs | λ = 4.618034, 9.7 µs (2개 전부) | 2.3e-13 |
| 무작위 대칭 200×200 | λ = 3.837823, 305회, 10.29 ms | λ = 3.837823, 4.58 ms (200개 전부) | 2.5e-11 |
| 고유값이 1과 0.99인 2×2 | λ = 1.000000, 920회, 14.47 ms | λ = 1.000000, 9.7 µs (2개 전부) | 9.8e-11 |

- 값은 소수점 10자리 이상 같다.
- 속도는 LAPACK이 2×2에서 약 35배, 200×200에서도 약 2배 빨랐고, 그러면서 **가장 큰 것 하나가 아니라 전부**를 구했다.
- Power Iteration은 가장 큰 고유값과 두 번째 고유값의 비율이 1에 가까우면 느려진다. 1과 0.99(비율 0.99)에서는 920번이나 곱해야 했다. 한 번 곱할 때마다 두 번째 방향이 0.99배씩밖에 줄지 않기 때문이다. LAPACK은 이런 행렬에서도 시간이 거의 같다.
- 그래도 Power Iteration이 쓰이는 곳이 있다. 행렬이 너무 커서 통째로 메모리에 올릴 수 없고 "행렬 × 벡터"만 계산할 수 있을 때(예: 웹페이지 연결로 만든 PageRank), 가장 큰 고유값 몇 개만 필요할 때다. 이런 경우를 위한 라이브러리 함수(`scipy.sparse.linalg.eigsh`, Lanczos 방법)도 Power Iteration을 발전시킨 것이다.

**2) SVD**

이 과제의 SVD 압축(`svd_compress`)은 분해 자체는 처음부터 `np.linalg.svd`(LAPACK의 `gesdd`)를 쓰고, 직접 만든 부분은 "큰 특이값 k개만 남겨 다시 곱하기"다.

| 비교 | 결과 |
|---|---|
| 64×64 사진의 특이값 64개, NumPy vs `torch.linalg.svd` | 최대 차이 2.2e-15 (같다) |
| rank-10 근사 오차: 정확한 SVD (`svd_compress`) | 18.33% |
| rank-10 근사 오차: `torch.svd_lowrank(q=10)` (무작위 근사) | 18.62% |
| 1000×1000 행렬(거의 rank 30): 전체 SVD vs `svd_lowrank(q=30)` | 308.75 ms vs 9.11 ms (약 34배), 근사 오차 0.18% |

`svd_lowrank`는 행렬에 무작위 벡터 몇 개를 곱해 "중요한 방향이 대략 어디쯤인지"를 먼저 찾고, 그 좁은 공간에서만 SVD를 한다. 앞쪽 k개만 필요할 때는 조금 덜 정확한 대신 훨씬 빠르다. scikit-learn의 `PCA`, `TruncatedSVD`도 큰 데이터에서는 이 방법을 쓴다.

> "These methods use random sampling to identify a subspace that captures most of the action of a matrix. The input matrix is then compressed—either explicitly or implicitly—to this subspace, and the reduced matrix is manipulated deterministically to obtain the desired low-rank factorization." (Halko, Martinsson, Tropp 2011, Abstract)

무작위 표본으로 행렬이 하는 일의 대부분을 담는 **좁은 공간**을 먼저 찾고, 행렬을 그 공간으로 줄인 뒤 줄어든 행렬로 정확한 분해를 한다. 위 실험에서 1000×1000 행렬을 약 34배 빨리 분해한 이유다.

## 수치 안정성: 라이브러리가 몰래 해 주는 일

**1) softmax: 이 과제도 이미 같은 방법을 쓴다**

`src/probability.py`의 `softmax`는 가장 큰 점수를 먼저 빼서 [1000, 1001, 1002]에서도 nan이 나오지 않게 했다([5장 "결과와 해석"](07_probability_loss.md#결과와-해석)). PyTorch의 `torch.softmax`, `CrossEntropyLoss`도 같은 방법을 쓴다. 다만 `CrossEntropyLoss`는 확률이 아니라 **점수(logit)** 를 받아서, softmax와 log를 한 식(log-sum-exp)으로 합쳐 계산한다. 그래서 확률이 0으로 반올림된 뒤 log(0)을 계산하는 일이 생기지 않는다.

**2) BCE: 확률을 거치면 inf가 나온다**

`src/backprop.py`는 ŷ = σ(z)를 먼저 구하고 −log(ŷ)를 계산한다. 과제 예제에서는 문제가 없지만, 점수 z가 크면 문제가 생긴다.

| 점수 z | 정답 y | 직접 계산 (σ 먼저, log 나중) | `BCEWithLogitsLoss` (z를 바로 받음) |
|---|---|---|---|
| 0.6072 (과제 예제의 z₂) | 1 | 0.4350 | 0.4350 |
| 40 | 0 | **inf** | 40.0000 |
| −800 | 1 | **inf** | 800.0000 |

z = 40이면 σ(40) = 0.99999999999999999...인데, float64는 이것을 1.0으로 반올림한다. 그러면 1 − ŷ = 0이고 log(0) = −∞가 된다. `BCEWithLogitsLoss`는 −log σ(z) = log(1 + e^(−z))처럼 식을 바꿔서, 반올림으로 0이 되는 값을 거치지 않고 바로 계산한다. 그래서 신경망 마지막 층에 sigmoid를 따로 붙이지 말고 `BCEWithLogitsLoss`에 점수를 넘기라고 권한다.

## 정리: 직접 만들기와 라이브러리 쓰기

| 관점 | 직접 만든 코드 (이 과제) | 실제 프레임워크 |
|---|---|---|
| 목적 | 식이 어떻게 움직이는지 보고 이해하기 | 큰 모델을 빠르고 안전하게 학습하기 |
| 기울기 | 중심차분 또는 손으로 유도 | 자동 미분 (autograd, `jax.grad`) |
| 정확도 | 식이 같으면 같다 (차이 0 \~ 1e-15) | 같음 |
| 속도 | 파이썬 반복문, CPU | 컴파일된 코드(C++, Fortran), GPU, 병렬 계산 |
| 수치 안정성 | softmax만 직접 처리 | logit을 바로 받는 손실, log 확률, 섞어 쓰는 자료형 등 |
| 기능 범위 | 2차원 지형, 파라미터 9개 | 파라미터 수십억 개, 스케줄러, 저장·불러오기, 분산 학습 |

실제 일에서는 라이브러리를 쓰는 것이 맞다. 그래도 직접 만들어 본 덕분에 라이브러리의 옵션 하나(`dampening`, `weight_decay`, `eps`, `alpha`)가 **식의 어느 부분을 바꾸는지** 읽을 수 있고, 결과가 이상할 때 이 자료처럼 같은 입력을 넣어 한 줄씩 비교해 볼 수 있다.

---

[← 이전: 7장 차원의 저주](09_high_dimensions.md) · [README](../README.md) · [다음: 용어 사전 →](11_glossary.md)
