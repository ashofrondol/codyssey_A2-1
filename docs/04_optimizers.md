# 2장(이어서). 옵티마이저: 수식, 역사, 실험 결과

2장의 뒷부분이다. 알고리즘별 수식을 손으로 계산해 보고, 과제의 실험 결과, 학습률과 알고리즘을 고르는 법, 나온 순서를 알 수 있다. 원리는 [2장 앞부분](03_gradient_descent.md)에 있다.

[← 이전: 2장 경사하강법](03_gradient_descent.md) · [README](../README.md) · [다음: 3장 선형대수 기초 →](05_linear_algebra.md)

## 목차

- [알고리즘별 수식 정리: GD, SGD, Momentum, RMSProp, Adam, Newton](#알고리즘별-수식-정리-gd-sgd-momentum-rmsprop-adam-newton)
  - [1) Vanilla GD (경사하강법)](#1-vanilla-gd-경사하강법)
  - [2) SGD (확률적 경사하강법)](#2-sgd-확률적-경사하강법)
  - [3) Momentum](#3-momentum)
  - [4) RMSProp (Root Mean Square Propagation)](#4-rmsprop-root-mean-square-propagation)
  - [5) Adam (Adaptive Moment Estimation, 보너스)](#5-adam-adaptive-moment-estimation-보너스)
  - [6) Newton Method (보너스)](#6-newton-method-보너스)
  - [한눈에 비교](#한눈에-비교)
- [과제에서 할 일 (`src/optimizer.py`)](#과제에서-할-일-srcoptimizerpy)
- [결과와 해석](#결과와-해석)
- [학습률은 어떻게 고르고, 어떤 알고리즘을 쓰나](#학습률은-어떻게-고르고-어떤-알고리즘을-쓰나)
  - [1) 이론: 2차 함수에서 학습률의 한계](#1-이론-2차-함수에서-학습률의-한계)
  - [2) 실험: 학습률 탐색 (learning rate sweep)](#2-실험-학습률-탐색-learning-rate-sweep)
  - [3) 실무에서 학습률을 정하는 방법](#3-실무에서-학습률을-정하는-방법)
  - [4) 어떤 상황에 어떤 알고리즘을 쓰나 (경험칙)](#4-어떤-상황에-어떤-알고리즘을-쓰나-경험칙)
- [옵티마이저의 역사: 각 알고리즘은 무엇을 고치려고 나왔나](#옵티마이저의-역사-각-알고리즘은-무엇을-고치려고-나왔나)
  - [연표](#연표)
  - [두 갈래의 계보](#두-갈래의-계보)
  - [차이를 수식으로: 직전 방법에서 무엇이 바뀌었나](#차이를-수식으로-직전-방법에서-무엇이-바뀌었나)
  - [원 논문에서: 각 단계의 발췌가 있는 곳](#원-논문에서-각-단계의-발췌가-있는-곳)
  - [실험: 같은 학습률에서 계보를 따라가 보기](#실험-같은-학습률에서-계보를-따라가-보기)
- [여러 옵티마이저를 함께 쓰는 방법](#여러-옵티마이저를-함께-쓰는-방법)
- [공식 정리와 손 계산](#공식-정리와-손-계산)

---

## 알고리즘별 수식 정리: GD, SGD, Momentum, RMSProp, Adam, Newton

여섯 알고리즘은 모두 "**다음 위치 = 지금 위치 − (얼마나) × (어느 방향으로)**" 라는 같은 틀을 가진다. 차이는 **방향과 보폭을 무엇으로 정하느냐** 뿐이다. 각 수식이 실제로 무엇을 하는지 보기 위해, 모두 같은 문제에서 한두 걸음을 손으로 계산해 본다.

> **공통 예제**: $f(x, y) = x^2 + 10y^2$, 시작점 $\theta_0 = (5, 5)$
>
> gradient는 $\nabla f = (2x, 20y)$ 이므로 시작점에서 $g_0 = (10, 100)$ 이다. y 방향이 x 방향보다 10배 가파르다.

### 1) Vanilla GD (경사하강법)

```math
\theta_{t+1} = \theta_t - \eta \, \nabla f(\theta_t)
```

| 기호 | 뜻 |
|---|---|
| $\theta_t$ | t번째 걸음의 위치 (파라미터) |
| $\nabla f(\theta_t)$ | 그 위치의 gradient. **데이터 전체**로 계산한다 |
| $\eta$ | 학습률 (보폭) |

**계산 (η = 0.01)**

- 1걸음: $(5, 5) - 0.01 \times (10, 100) = (5 - 0.1,\ 5 - 1) = (4.9,\ 4.0)$
- 2걸음: gradient $(9.8, 80)$ → $(4.9 - 0.098,\ 4.0 - 0.8) = (4.802,\ 3.2)$

gradient가 큰 y 방향으로는 크게(1.0), 작은 x 방향으로는 조금만(0.1) 움직인다. **보폭이 gradient 크기에 그대로 비례**한다.

### 2) SGD (확률적 경사하강법)

```math
\theta_{t+1} = \theta_t - \eta \, \underbrace{\frac{1}{B} \sum_{i \in \mathcal{B}_t} \nabla \ell_i(\theta_t)}_{\text{미니배치로 추정한 gradient}}
```

| 기호 | 뜻 |
|---|---|
| $\ell_i$ | i번째 데이터 하나의 손실. 전체 손실은 $`L = \frac{1}{N}\sum_i \ell_i`$ |
| $\mathcal{B}_t$ | t번째 걸음에서 무작위로 뽑은 데이터 묶음 (미니배치) |
| $B$ | 미니배치 크기 |

업데이트 식은 GD와 같고, **gradient를 구하는 방법만** 다르다.

**계산 (데이터 4개, B = 2)**: 데이터 4개의 gradient가 각각 2, 4, 6, 8이라 하자 (1변수).

| 사용한 데이터 | gradient |
|---|---|
| GD: 4개 전부 | (2 + 4 + 6 + 8) / 4 = **5** (정확한 값) |
| SGD: {2, 8}을 뽑음 | (2 + 8) / 2 = 5 |
| SGD: {2, 4}를 뽑음 | (2 + 4) / 2 = 3 |
| SGD: {6, 8}을 뽑음 | (6 + 8) / 2 = 7 |

뽑을 때마다 값이 3, 5, 7처럼 **흔들리지만 평균은 정확한 값 5**다. 계산은 절반만 했다. 이 흔들림이 SGD 경로가 흔들리는 이유다.

### 3) Momentum

```math
v_{t+1} = \beta \, v_t + \nabla f(\theta_t), \qquad \theta_{t+1} = \theta_t - \eta \, v_{t+1}
```

| 기호 | 뜻 |
|---|---|
| $v_t$ | 속도. 지난 gradient들을 쌓은 값. 처음에는 0 |
| $\beta$ | 관성 계수 (보통 0.9). 이전 속도를 몇 % 유지할지 |

**계산 (η = 0.01, β = 0.9)**

- 1걸음: $v_1 = 0.9 \times (0, 0) + (10, 100) = (10, 100)$, 위치 $(5, 5) - 0.01 \times (10, 100) = (4.9,\ 4.0)$ → 처음에는 GD와 같다.
- 2걸음: gradient $(9.8, 80)$, $v_2 = 0.9 \times (10, 100) + (9.8, 80) = (18.8,\ 170)$, 위치 $(4.9 - 0.188,\ 4.0 - 1.7) = (4.712,\ 2.3)$

같은 2걸음에서 GD는 (4.802, 3.2), Momentum은 (4.712, 2.3)이다. 지난 속도가 더해져서 **같은 방향으로 계속 가면 점점 빨라진다.** 반대로 gradient 부호가 바뀌면(지그재그) 지난 속도와 상쇄되어 흔들림이 줄어든다.

### 4) RMSProp (Root Mean Square Propagation)

```math
s_t = \rho\, s_{t-1} + (1 - \rho)\, g_t^2, \qquad \theta_{t+1} = \theta_t - \eta \, \frac{g_t}{\sqrt{s_t} + \epsilon}
```

| 기호 | 뜻 |
|---|---|
| $g_t$ | t번째 걸음의 gradient |
| $s_t$ | gradient **제곱**의 이동 평균. "이 방향의 기울기가 **최근에** 평소 얼마나 컸나". 처음에는 0 |
| $\rho$ | 이동 평균 계수 (보통 0.9). 지난 평균을 90% 남기고 새 값을 10% 섞는다 |
| $\epsilon$ | 0으로 나누지 않도록 더하는 아주 작은 수 (1e-8) |
| $g_t^2$, $\sqrt{\cdot}$, ÷ | 모두 **성분별로**(방향마다 따로) 계산한다 |

**무엇을 고치려고 나왔나**: 위 예제 x² + 10y²에서 gradient는 (10, 100)으로 y 방향이 10배 크다. GD는 모든 방향에 같은 학습률을 곱하므로 y 방향으로 10배 크게 움직인다. 그래서 y 방향은 튕기고 x 방향은 기어간다([길쭉한 골짜기 문제](03_gradient_descent.md#길쭉한-골짜기-문제-ravine-ill-conditioning)). Momentum은 관성으로 이 흔들림을 줄였지만, RMSProp은 다른 방법을 쓴다. **각 방향의 gradient를 그 방향의 평소 크기로 나눈다.** 그러면 가파른 방향은 보폭이 줄고 완만한 방향은 보폭이 커져서 두 방향이 비슷한 보폭으로 움직인다.

**이름의 뜻: RMS = 제곱 → 평균 → 제곱근**: "평소 크기"를 재려면 부호를 없애야 한다. 기울기가 +3, −4로 번갈아 나오면 그냥 평균은 −0.5라서 크기를 알 수 없다. 제곱하면 9, 16, 평균은 12.5, 제곱근은 √12.5 ≈ 3.54로 "평소 크기 3.5 정도"가 나온다. 이것이 RMS(Root Mean Square, 제곱 평균의 제곱근)다. 식의 $s_t$ 가 "제곱의 평균"이고, $\sqrt{s_t}$ 가 RMS다.

**계산 (η = 0.1, ρ = 0.9)**

| 걸음 | gradient (x, y) | $s$ (x, y) | $\sqrt{s}$ (x, y) | gradient ÷ $\sqrt{s}$ | 새 위치 |
|---|---|---|---|---|---|
| 1 | (10, 100) | 0.1 × (100, 10000) = (10, 1000) | (3.16, 31.6) | **(3.16, 3.16)** | (5 − 0.316, 5 − 0.316) = (4.684, 4.684) |
| 2 | (9.37, 93.7) | 0.9 × (10, 1000) + 0.1 × (87.8, 8775) = (17.8, 1778) | (4.22, 42.2) | **(2.22, 2.22)** | (4.462, 4.462) |
| 3 | (8.92, 89.2) | (24.0, 2396) | (4.90, 49.0) | **(1.82, 1.82)** | (4.279, 4.279) |

gradient는 y가 x보다 10배 크지만, 나눈 뒤에는 **두 방향이 똑같다.** 그래서 (5, 5)에서 원점을 향해 대각선으로 곧게 내려간다. 같은 학습률 0.1로 GD를 돌리면 y 방향에 매 걸음 1 − 0.1 × 20 = −1이 곱해져 5, −5, 5, …로 영원히 튕긴다(학습률 한계 η < 2/20 = 0.1에 걸린다). RMSProp은 y 방향 보폭을 스스로 줄여서 같은 학습률에서도 튕기지 않는다.

**왜 "이동 평균"인가: AdaGrad와의 차이**: 바로 앞 방법인 AdaGrad(2011)는 $s$ 대신 지금까지의 gradient 제곱을 **모두 더한 값**(누적합)으로 나눴다. 누적합은 걸음마다 커지기만 하므로, 오래 학습하면 분모가 너무 커져 보폭이 0으로 줄고 학습이 멈춘다. RMSProp은 이동 평균을 써서 **오래된 기울기는 잊는다**(ρ = 0.9면 10걸음 전 값은 0.9¹⁰ ≈ 0.35배로 줄어든다). 그래서 분모가 "최근 기울기 크기" 수준에 머물고 보폭이 0으로 줄지 않는다. 로젠브록에서 AdaGrad는 골짜기 중간에서 멈췄지만 RMSProp은 골짜기를 따라 훨씬 멀리 갔다([계보 실험](#실험-같은-학습률에서-계보를-따라가-보기)).

**약점: 관성이 없다**: RMSProp은 매 걸음 그 순간의 gradient 방향으로만 간다. 좁은 골짜기에서는 양쪽 벽 사이를 왔다 갔다 하는 흔들림을 줄이지 못한다. 또 바닥 근처에서도 한 걸음 크기가 대략 학습률 정도로 유지되어 최솟값 주변을 맴돈다. 실험에서 x² + 10y²의 최종 거리가 학습률에 정확히 비례했다(아래 결과와 해석의 ⑦). 이 두 약점을 Momentum으로 메운 것이 다음 Adam이다.

**이 방법은 어디서 왔나** (원 자료에서: Tieleman & Hinton 2012, Coursera *Neural Networks for Machine Learning* 강의 슬라이드. 논문이 아니라 강의로 처음 나왔다)

> "rmsprop: Divide the learning rate for a weight by a running average of the magnitudes of recent gradients for that weight." (Lecture 6 슬라이드 묶음 15쪽, "Four ways to speed up mini-batch learning")
>
> "MeanSquare(w, t) = 0.9 MeanSquare(w, t−1) + 0.1 (∂E/∂w (t))²" (Lecture 6e, 29쪽 "rmsprop: A mini-batch version of rprop". 추출본에서 식의 배치가 깨져 원래 모양으로 옮김)

가중치마다 **최근 gradient 크기의 이동 평균**으로 학습률을 나눈다. 슬라이드의 0.9와 0.1이 위 RMSProp 식의 ρ = 0.9, 1 − ρ = 0.1이다.

코드는 `src/optimizer.py`의 `RMSProp` 클래스다. 이 방법이 나온 배경은 아래 [옵티마이저의 역사](#옵티마이저의-역사-각-알고리즘은-무엇을-고치려고-나왔나)에 있다.

### 5) Adam (Adaptive Moment Estimation, 보너스)

**Adam = Momentum + RMSProp + 치우침 보정**: 아래 식의 첫 줄 $m_t$ 는 Momentum의 속도(방향을 평균 내기)이고, 둘째 줄 $s_t$ 는 바로 위 RMSProp의 $s_t$ 와 같다(크기를 평균 내기). 셋째 줄은 둘 다 0에서 시작해서 생기는 치우침을 고친다. 그리고 마지막 줄에서 "Momentum의 방향 ÷ RMSProp의 크기"만큼 이동한다.

```math
\begin{aligned}
m_t &= \beta_1 m_{t-1} + (1 - \beta_1)\, g_t && \text{(gradient의 평균 = 방향, Momentum 역할)} \\
s_t &= \beta_2 s_{t-1} + (1 - \beta_2)\, g_t^2 && \text{(gradient 제곱의 평균 = 방향별 크기)} \\
\hat{m}_t &= \frac{m_t}{1 - \beta_1^t}, \quad \hat{s}_t = \frac{s_t}{1 - \beta_2^t} && \text{(처음에 0에서 시작한 치우침 보정)} \\
\theta_{t+1} &= \theta_t - \eta \, \frac{\hat{m}_t}{\sqrt{\hat{s}_t} + \epsilon}
\end{aligned}
```

| 기호 | 뜻 |
|---|---|
| $g_t$ | t번째 걸음의 gradient |
| $m_t$ | gradient의 이동 평균 (1차 모멘트). "평균적으로 어느 쪽인가" |
| $s_t$ | gradient **제곱**의 이동 평균 (2차 모멘트). "그 방향의 기울기가 평소에 얼마나 큰가" |
| $`\beta_1, \beta_2`$ | 이동 평균의 관성 (보통 0.9, 0.999) |
| $\epsilon$ | 0으로 나누지 않도록 더하는 아주 작은 수 (1e-8) |
| $g_t^2$, $\sqrt{\cdot}$, ÷ | 모두 **성분별로** 계산한다 |

**계산 (η = 0.5, 첫 걸음 t = 1)**

| 단계 | x 방향 | y 방향 |
|---|---|---|
| gradient $g_1$ | 10 | 100 |
| $`m_1 = 0.1 \times g_1`$ | 1 | 10 |
| $`s_1 = 0.001 \times g_1^2`$ | 0.1 | 10 |
| $`\hat{m}_1 = m_1 / (1 - 0.9)`$ | 10 | 100 |
| $`\hat{s}_1 = s_1 / (1 - 0.999)`$ | 100 | 10000 |
| $\sqrt{\hat{s}_1}$ | 10 | 100 |
| $`\hat{m}_1 / \sqrt{\hat{s}_1}`$ | **1** | **1** |
| 이동량 $0.5 \times 1$ | 0.5 | 0.5 |

새 위치는 $(5 - 0.5,\ 5 - 0.5) = (4.5,\ 4.5)$ 이다. GD는 gradient가 10배 큰 y 방향으로 10배 크게 움직였지만, Adam은 **각 방향의 gradient를 그 방향의 평소 크기로 나누므로** 두 방향 모두 같은 0.5만큼 움직인다. 가파른 방향은 보폭을 줄이고 완만한 방향은 키우는 셈이라, 길쭉한 골짜기에서 원점을 향해 거의 곧게 내려간다. 이렇게 방향마다 보폭을 따로 조절하는 것을 **적응적 학습률(adaptive learning rate)** 이라 한다. RMSProp의 첫 걸음은 (3.16, 3.16) × η였는데, Adam은 치우침 보정 덕분에 첫 걸음부터 정확히 (1, 1) × η만큼 움직인다.

**이 방법은 어디서 왔나** (원 논문에서: Kingma & Ba 2015, *Adam: A Method for Stochastic Optimization*)

> "The method computes individual adaptive learning rates for different parameters from estimates of first and second moments of the gradients; the name Adam is derived from adaptive moment estimation. Our method is designed to combine the advantages of two recently popular methods: AdaGrad (Duchi et al., 2011), which works well with sparse gradients, and RMSProp (Tieleman & Hinton, 2012), which works well in on-line and non-stationary settings" (Abstract)

파라미터마다 따로 학습률을 정하는데, gradient의 **1차 모멘트(평균)와 2차 모멘트(제곱의 평균)** 추정값으로 정한다. 이름도 "adaptive moment estimation"에서 왔다. 희소한 gradient에 강한 AdaGrad와 변하는 상황에 강한 RMSProp의 장점을 합치려 했다. 아래 [두 갈래의 계보](#두-갈래의-계보) 그림에서 두 갈래가 Adam에서 만나는 이유다.

> "However, these moving averages are initialized as (vectors of) 0's, leading to moment estimates that are biased towards zero, especially during the initial timesteps, and especially when the decay rates are small (i.e. the βs are close to 1). The good news is that this initialization bias can be easily counteracted, resulting in bias-corrected estimates m̂t and v̂t." (Section 2)

이동 평균을 0에서 시작하므로 **처음 몇 걸음은 값이 0 쪽으로 치우친다**. β가 1에 가까울수록 심하다. 이를 되돌린 것이 m̂, v̂(이 자료의 ŝ)의 치우침 보정이다.

### 6) Newton Method (보너스)

```math
\theta_{t+1} = \theta_t - H(\theta_t)^{-1} \, \nabla f(\theta_t), \qquad
H = \begin{bmatrix} \frac{\partial^2 f}{\partial x^2} & \frac{\partial^2 f}{\partial x \partial y} \\ \frac{\partial^2 f}{\partial y \partial x} & \frac{\partial^2 f}{\partial y^2} \end{bmatrix}
```

| 기호 | 뜻 |
|---|---|
| $H$ | **Hessian**. 2차 미분(기울기의 기울기)을 모은 행렬. 지형이 방향별로 **얼마나 휘었는지** 나타낸다. 자세한 뜻은 [2장 앞부분의 Hessian 절](03_gradient_descent.md#hessian-지형이-얼마나-휘었나-2차-미분) |
| $H^{-1}$ | H의 [역행렬](05_linear_algebra.md#역행렬-변환을-되돌리기)(3장). 코드에서는 역행렬을 직접 구하지 않고 연립방정식 $H d = -\nabla f$ 를 풀어 θ에 $d$ 를 더한다 |

학습률 η가 없다. 휘어진 정도로 보폭을 자동으로 정하기 때문이다. [2장 앞부분의 Hessian 절](03_gradient_descent.md#hessian-지형이-얼마나-휘었나-2차-미분)에 나온 "포물선을 맞추고 그 바닥으로 점프한다"가 이 식의 뜻이다.

**계산**: $f = x^2 + 10y^2$ 는 $\frac{\partial^2 f}{\partial x^2} = 2$, $\frac{\partial^2 f}{\partial y^2} = 20$, 나머지는 0이라 $`H = \begin{bmatrix} 2 & 0 \\ 0 & 20 \end{bmatrix}`$ 이다.

```math
H^{-1} \nabla f = \left( \frac{10}{2},\ \frac{100}{20} \right) = (5,\ 5), \qquad \theta_1 = (5, 5) - (5, 5) = (0,\ 0)
```

**한 걸음 만에 최솟값**에 도착했다. gradient(기울기)를 휘어진 정도(2차 미분)로 나누면 "이 기울기가 0이 되려면 얼마나 가야 하는가"가 나오기 때문이다. 1변수로 보면 $x^2$ 에서 x = 5의 기울기는 10, 휘어진 정도는 2이므로 10 ÷ 2 = 5만큼 가면 바닥이다. 2차 함수에서는 항상 한 걸음에 끝나고, 일반 함수에서도 최솟값 근처에서는 매우 빠르다. 대신 파라미터가 n개면 Hessian이 n × n개라서 계산이 매우 비싸다.

**Hessian 비용 문제를 푼 후손: L-BFGS** (원 논문에서: Liu & Nocedal 1989, *On the Limited Memory BFGS Method for Large Scale Optimization*) (*Mathematical Programming* 45, 503–528. 확인한 사본: 저자가 올린 기술 보고서판 [PDF](https://users.iems.northwestern.edu/~nocedal/PDFfiles/limited-memory.pdf))

> "We study the numerical performance of a limited memory quasi-Newton method for large scale optimization, which we call the L-BFGS method." (Abstract)

> "They are suitable for large scale problems because the amount of storage required by the algorithms (and thus the cost of the iteration) can be controlled by the user." (Section 1)

변수가 아주 많은 문제를 위한 "기억을 줄인(limited memory)" 준뉴턴법을 L-BFGS라고 부르고, **저장량(따라서 한 걸음의 비용)을 사용자가 정할 수 있어서** 큰 문제에 맞는다는 뜻이다. 이 과제의 Newton은 2×2 Hessian을 직접 구해 `np.linalg.solve`로 풀었는데, 변수가 100만 개면 Hessian 칸이 10¹²개라 불가능하다. L-BFGS는 Hessian을 만들지 않고 최근 gradient 몇 쌍만 저장해 그 문제를 피한다. 같은 논문 1절은 이런 "limited memory" 방법이 Perry(1977)와 Shanno(1978)에서 시작되었다고 적었다. BFGS 자체의 원 논문(Broyden, Fletcher, Goldfarb, Shanno, 1970)은 구하지 못했다.

### 한눈에 비교

| 알고리즘 | 업데이트 식 | 기억하는 상태 | 하이퍼파라미터 | 한 걸음 비용 | 위 예제의 첫 걸음 |
|---|---|---|---|---|---|
| Vanilla GD | $\theta - \eta \nabla f$ | 없음 | η | gradient 1번 (데이터 전체) | (4.9, 4.0) |
| SGD | $\theta - \eta \nabla f_{\mathcal{B}}$ | 없음 | η, B | gradient 1번 (데이터 B개) | 미니배치에 따라 흔들림 |
| Momentum | $v \leftarrow \beta v + \nabla f$, $\theta - \eta v$ | 속도 v | η, β | gradient 1번 | (4.9, 4.0), 이후 가속 |
| RMSProp | $`s \leftarrow \rho s + (1 - \rho) g^2`$, $`\theta - \eta\, g / (\sqrt{s} + \epsilon)`$ | 제곱 평균 s | η, ρ, ε | gradient 1번 + 성분별 계산 | (4.684, 4.684) (η = 0.1) |
| Adam | $`\theta - \eta\, \hat{m} / (\sqrt{\hat{s}} + \epsilon)`$ | m, s, 걸음 수 t | η, β₁, β₂, ε | gradient 1번 + 성분별 계산 | (4.5, 4.5) |
| Newton | $\theta - H^{-1} \nabla f$ | 없음 | 없음 | gradient + **Hessian + 연립방정식** | (0, 0) |

코드는 `src/optimizer.py`의 `VanillaGD`, `SGD`, `Momentum`, `RMSProp`, `Adam`, `Newton` 클래스에 있고, 각 클래스의 `step()` 메서드가 위 업데이트 식을 그대로 옮긴 것이다.

## 과제에서 할 일 (`src/optimizer.py`)

- [x] `VanillaGD`, `Momentum` 클래스를 구현한다.
- [x] (추가) `SGD` 클래스를 구현하고, 선형 회귀에서 GD, SGD, Momentum을 비교한다.
- [x] (보너스) `Adam`, `Newton` 클래스를 구현하고 GD, Momentum과 수렴 속도를 비교한다.
- [x] (추가) 학습률 탐색으로 알고리즘별 수렴 범위를 재고, 이론적 한계(2/λmax 등)와 비교한다.
- [x] (추가) `Nesterov`, `AdaGrad`, `RMSProp`을 구현하고, 역사 순서대로 직전 방법과 비교한다.
- [x] (추가) 여러 옵티마이저 조합(`Lookahead`, `LevenbergMarquardt`, `SwitchOptimizer`)을 구현하고 단독 사용과 비교한다.
- [x] f(x, y) = x² + y²에 lr = 0.1로 100회 반복해 원점 근처(반경 0.1 이내)에 도달하는지 확인한다. (판정 반경은 `experiment_vanilla_bowl(radius=1.0, spec_radius=0.1)` 인자로 바꿀 수 있고, 넉넉한 기준 반경 1과 명세 반경 0.1을 모두 출력한다.)
- [x] 수렴 경로를 등고선 위에 점선으로 그린다.
- [x] lr = 0.5 이상에서 경로가 발산하는지 그래프로 확인한다.
- [x] Momentum(β = 0.9)과 Vanilla GD의 경로를 하나의 Figure에 겹쳐 그린다.
- [x] f(x, y) = x² + 10y²에서 두 옵티마이저를 비교해 Momentum의 이점을 확인한다.

> [!WARNING]
> **직접 확인해 볼 것**
> - [학습률 표](03_gradient_descent.md#학습률lr-보폭이-결과를-바꾼다)의 "곱해지는 수 (1 − 2η)"에 η = 0.5를 넣으면 얼마인가? 그렇다면 x² + y²에서 lr = 0.5일 때 정말 발산할까? 발산이 시작되는 lr은 어디부터인가? 이론값과 실험 결과를 함께 적는다.
> - x² + 10y²에서 지그재그를 보려면 lr이 어떤 범위여야 할까? y 방향의 곱해지는 수 (1 − 20η)로 계산해 보고, 실험에 쓸 lr을 고른 이유를 적는다.
> - x² + y²에서 Vanilla GD와 Momentum 중 어느 쪽이 100회 후 원점에 더 가까운가? 결과가 예상과 다르다면 그 이유는?

## 결과와 해석

실행: `uv run python src/optimizer.py` (시작점은 모두 (5, 5))

**① Vanilla GD, f = x² + y², lr = 0.1, 100회**

![Vanilla GD 경로](../outputs/optimizer_vanilla_bowl.png)

최종 위치는 (1.02e-9, 1.02e-9), 원점까지 거리 **1.4e-9**로 넉넉한 기준(반경 1)과 과제 명세 기준(반경 0.1)을 모두 통과했다. 매 걸음 좌표에 1 − 2 × 0.1 = 0.8이 곱해지므로 100회 후 5 × 0.8¹⁰⁰ ≈ 1e-9이 되어 이론값과 같다. 반경 1e-3 안에는 40회 만에 들어갔다.

**② 학습률에 따른 수렴과 발산 (20회)**

![학습률 비교](../outputs/optimizer_learning_rates.png)

| lr | 곱해지는 수 (1 − 2·lr) | 20회 후 원점까지 거리 | 결과 |
|---|---|---|---|
| 0.1 | +0.8 | 0.0815 | 같은 쪽에서 부드럽게 수렴 |
| 0.5 | **0.0** | 0 | **한 걸음 만에 원점 도착** |
| 0.9 | −0.8 | 0.0815 | 원점을 넘나들며 수렴 |
| 1.0 | −1.0 | 7.07 (처음과 같음) | (5, 5)와 (−5, −5)를 영원히 왕복 |
| 1.05 | −1.1 | 47.6 | 넘나들며 점점 멀어짐 → **발산** |

- **이론**: |1 − 2·lr| < 1, 즉 **0 < lr < 1**이면 수렴하고, lr = 1이면 제자리 진동, **lr > 1이면 발산**한다.
- **과제 명세와 다른 점**: 명세는 "lr = 0.5 이상에서 발산"이라고 하지만, x² + y²에서 lr = 0.5는 곱해지는 수가 0이라 오히려 **가장 빠른** 학습률이다. 실험에서도 한 걸음 만에 원점에 도착했다. 발산은 lr > 1부터 시작하며, lr = 1.05로 확인했다. (손실을 ½(x² + y²)로 정의해 gradient가 (x, y)인 경우라면 경계가 lr = 2로 바뀐다.)
- lr = 0.1과 0.9는 곱해지는 수의 크기가 0.8로 같아서 거리는 똑같이 줄지만, 0.9는 원점을 넘나든다.

**애니메이션**: 다섯 학습률을 한 그림에 겹치면 번잡해서 학습률마다 칸을 나눴다. 모두 같은 점 (5, 5)에서 출발하고, 발산하는 1.05만 멀리 나가므로 칸마다 축 범위를 경로에 맞췄다. 0.5(초록)는 한 걸음에 원점에 도착하고, 0.9(주황)는 원점을 넘나들며 줄고, 1.0(회색)은 같은 두 점을 영원히 왕복하고, 1.05(빨강)는 넘나들 때마다 멀어진다.

![학습률 비교 애니메이션](../outputs/optimizer_learning_rates_anim.gif)

**③ Momentum vs Vanilla GD, f = x² + y², lr = 0.1, 100회**

![Momentum 비교 (원형)](../outputs/optimizer_momentum_bowl.png)

| 옵티마이저 | 100회 후 위치 | 원점까지 거리 |
|---|---|---|
| Vanilla GD | (1.0e-9, 1.0e-9) | 1.4e-9 |
| Momentum (β = 0.9) | (−0.0143, −0.0143) | 2.0e-2 |

두 경로는 모두 (5, 5)와 원점을 잇는 대각선 위에 있어서 한 그림에 그리면 겹친다. 그래서 경로를 칸으로 나누고, 세 번째 칸에 **걸음에 따른 x 좌표**를 따로 그렸다. Vanilla GD(파랑)는 0으로 곧게 줄어들고, Momentum(빨강)은 0을 지나쳐 음수로 갔다가 돌아오기를 반복하며 줄어든다.

둥근 그릇에서는 **Vanilla GD가 훨씬 더 가깝다.** Momentum은 속도가 쌓여 실효 보폭이 최대 lr / (1 − β) = 1.0까지 커지므로, 원점을 지나쳐 반대편으로 갔다가 돌아오는 출렁임이 생긴다. 이 출렁임은 한 걸음에 약 √β ≈ 0.95배씩만 줄어서, 매 걸음 0.8배씩 줄어드는 Vanilla보다 느리다. Momentum은 모든 경우에 빠른 방법이 아니라, 아래처럼 **길쭉한 골짜기에서 작은 학습률을 쓸 수밖에 없을 때** 이점이 있다.

**④ 타원형 함수 f = x² + 10y² (반경 1e-3 도달 반복 수)**

![타원형 함수 비교](../outputs/optimizer_ellipse.png)

**애니메이션** (경로가 겹치지 않도록 방법마다 칸을 나눴다. 네 칸은 같은 지형, 같은 축 범위다): 같은 학습률(0.01)에서 Vanilla GD(파랑)는 완만한 x 방향으로 느리게 기어가고, Momentum(빨강)은 크게 출렁이면서도 먼저 원점에 도착한다. Adam(초록, lr 0.5)은 방향별로 보폭을 맞춰 원점을 향해 거의 직선으로 내려가고, Newton(주황)은 2차 함수의 바닥을 계산해 한 걸음 만에 원점으로 뛴다.

![x² + 10y² 수렴 애니메이션](../outputs/optimizer_ellipse_anim.gif)

| lr | x 곱해지는 수 | y 곱해지는 수 | Vanilla GD | Momentum | 빠른 쪽 |
|---|---|---|---|---|---|
| 0.01 | 0.98 | 0.80 | 422회 | **153회** | Momentum (2.8배) |
| 0.05 (명세 예시) | 0.90 | **0.00** | **81회** | 141회 | Vanilla |
| 0.09 | 0.82 | −0.80 | **44회** | 133회 | Vanilla |

- **지그재그가 생기는 lr 범위**: y 방향 곱해지는 수 1 − 20·lr이 음수이면서 절댓값이 1보다 작아야 하므로 **0.05 < lr < 0.1**이다. 그래서 지그재그를 보기 위해 lr = 0.09를 골랐고, 그림 오른쪽 위에서 Vanilla(파랑)가 y 방향으로 왔다 갔다 하는 것을 확인했다.
- **명세 예시(lr = 0.05)와 다른 점**: lr = 0.05에서는 y 방향 곱해지는 수가 정확히 0이라 y가 첫 걸음에 0이 된다. 그래서 지그재그가 생기지 않고, Vanilla는 x축을 따라 곧게 내려간다.
- **Momentum의 이점이 드러나는 경우 (lr = 0.01)**: 가파른 y 방향 때문에 학습률을 작게 잡으면 완만한 x 방향이 매 걸음 0.98배밖에 줄지 않아 Vanilla는 422회가 걸린다. Momentum은 같은 방향의 gradient를 누적해 x 방향으로 가속하므로 153회 만에 도착한다.
- **결론**: 실제 딥러닝처럼 가파른 방향 때문에 학습률을 크게 올릴 수 없는 상황에서 Momentum이 유리하다. β = 0.9일 때 학습률이 이미 충분히 크면, 관성이 만드는 출렁임 때문에 오히려 느려질 수 있다.

여기부터는 보너스와 추가 실험이다. 필수 내용은 ④에서 끝났다.

**⑤ (추가) GD vs SGD vs Momentum (+ Adam, Newton): 데이터가 있는 문제**

x² + y² 같은 함수에는 "데이터"가 없어서 SGD를 비교할 수 없다. 그래서 **선형 회귀** y = 2x + 1 + 잡음(N = 200개, x는 0\~4)을 만들고, 기울기 w와 절편 b를 MSE([수학 준비 10)](01_math_basics.md#10-손실-함수-mse부터))로 학습했다. x가 0을 중심으로 하지 않아서 w와 b가 서로 얽히고, 손실 지형은 비스듬한 **길쭉한 골짜기**가 된다. 시작점은 (w, b) = (0, 4), 300걸음이다. 정답(최소제곱 해)은 (1.9902, 1.0526)이다.

![GD, SGD, Momentum 비교](../outputs/optimizer_gd_sgd_momentum.png)

**애니메이션** (방법마다 칸을 나눴다): GD(파랑)는 매끄럽게, SGD(초록, 주황)는 미니배치마다 방향이 조금씩 달라 흔들리며(배치 1인 주황이 가장 심하다), Momentum(빨강)은 관성으로 골짜기를 크게 휘돌며 내려간다. Adam(보라)은 처음에 두 방향으로 같은 보폭을 내딛어 위로 둥글게 돌아간 뒤 골짜기를 따라 내려가고, Newton(회색)은 첫 걸음에 바로 ★로 뛴다.

![GD, SGD, Momentum, Adam, Newton 수렴 애니메이션](../outputs/optimizer_gd_sgd_momentum_anim.gif)

| 옵티마이저 | 초과 손실 < 0.01 도달 | 그때까지 사용한 데이터 | 300걸음 후 초과 손실 |
|---|---|---|---|
| GD (lr = 0.05, 매 걸음 200개 전부) | 119걸음 | 23,800개 | 1.8e-6 |
| SGD (lr = 0.05, 미니배치 16) | 124걸음 | **1,984개** | 9.6e-3 (흔들림) |
| SGD (lr = 0.02, 미니배치 1) | 300걸음 안에 도달 못 함 | - | 2.8e-2 (흔들림 큼) |
| Momentum (lr = 0.05, β = 0.9, 전부 사용) | 52걸음 | 10,400개 | 7.4e-14 |
| Adam (lr = 0.1, 전부 사용) | 63걸음 | 12,600개 | 6.3e-14 |
| Newton (Hessian 사용, 전부 사용) | **1걸음** | 200개 | 0 |

- **걸음 수 기준(아래 왼쪽 그래프)**: MSE는 θ에 대한 2차 함수라 Newton이 한 걸음에 정답에 도착한다. 1차 방법 중에서는 Momentum(52걸음)이 GD(119걸음)보다 두 배 이상, Adam(63걸음)이 약 1.9배 빠르다. 비스듬한 골짜기에서 Momentum은 관성으로, Adam은 방향별 보폭 조절로 지그재그를 줄이기 때문이다.
- **계산량 기준(아래 오른쪽 그래프)**: 미니배치 16인 SGD는 GD와 걸음 수가 비슷하지만, 한 걸음에 데이터 16개만 쓰므로 **계산량은 약 12분의 1**이다. 데이터가 수백만 개인 실제 딥러닝에서 SGD를 쓰는 이유가 이것이다.
- **SGD의 대가**: gradient가 추정값이라 경로가 흔들리고(위쪽 SGD 칸), 학습률이 고정이면 정답 근처에서 멈추지 못하고 계속 흔들린다. 미니배치가 작을수록(배치 1) 더 크게 흔들린다. 실제로는 학습이 진행될수록 학습률을 줄이는 **학습률 스케줄**을 함께 쓴다.

**⑥ (보너스) Adam, Newton Method**

![Adam, Newton 비교](../outputs/optimizer_bonus_adam_newton.png)

| 함수 (시작점) | Vanilla GD | Momentum | Adam | Newton |
|---|---|---|---|---|
| x² + 10y² (5, 5) | 81회 (lr 0.05) | 153회 (lr 0.01) | 82회 (lr 0.5) | **1회** |
| 로젠브록 (−1.5, 2) | 5000회 안에 도달 못 함 (lr 0.001) | 3458회 (lr 0.0005) | 1050회 (lr 0.1) | **5회** |

(최솟값에서 반경 1e-3 안에 처음 들어간 반복 수. 학습률은 각 방법이 발산하지 않는 범위에서 골랐다.)

- **로젠브록 함수** $(1-x)^2 + 100(y - x^2)^2$ 는 바나나처럼 **휘어진** 좁은 골짜기다. 골짜기 바닥이 매우 평평해서 GD는 바닥에 내려온 뒤 거의 움직이지 못한다(5000회 후 (0.919, 0.845)). 골짜기 벽은 가파르기 때문에 학습률을 키우면 발산한다. 길쭉한 골짜기 문제의 극단적인 예다.
- **Adam**은 방향마다 gradient 크기로 나눠 보폭을 맞추므로, 가파른 벽 방향과 평평한 바닥 방향의 속도가 비슷해진다. 그래서 학습률을 GD보다 100배 크게 쓰고도 발산하지 않고 1050회 만에 도착했다. 다만 학습률이 고정이라 최솟값 근처에서 조금씩 흔들리는 모습도 보인다(아래 줄 오른쪽 거리 그래프의 톱니).
- **Newton**은 2차 미분(Hessian)으로 지형의 휘어진 정도를 알고 있어서, 2차 함수에서는 1걸음, 로젠브록에서도 5걸음 만에 도착했다. 대신 한 걸음마다 n×n Hessian을 계산하고 연립방정식을 풀어야 한다. 파라미터가 2개면 쉽지만, 100만 개면 Hessian 칸이 1조 개라 신경망에는 쓰기 어렵다. 또 첫 걸음에서 그림 밖(y < −1)까지 크게 뛰었다가 돌아오는 것처럼, 최솟값에서 먼 곳에서는 엉뚱한 방향으로 갈 수 있다.
- **정리**: 1차 방법(GD, Momentum, Adam)은 한 걸음이 싸지만 걸음 수가 많고, 2차 방법(Newton)은 걸음 수가 적지만 한 걸음이 매우 비싸다. 딥러닝이 1차 방법, 특히 Adam과 미니배치 SGD를 주로 쓰는 이유다.

**애니메이션 (로젠브록)**: 5000걸음을 그대로 넣으면 GIF가 너무 커져서, 걸음 번호를 1, 2, 3, …, 5000까지 **로그 간격**으로 골라 보여 준다(제목의 걸음 수가 점점 빠르게 늘어난다). 1차 방법들은 같은 골짜기 바닥을 지나가서 한 그림에서는 겹치므로, 방법마다 칸을 나눴다. 세 1차 방법은 처음에 골짜기 벽을 따라 바닥으로 내려온 뒤 휘어진 바닥을 따라 아주 천천히 (1, 1)로 기어가고, Newton(주황)은 몇 번 크게 뛰어 5걸음 만에 도착한다.

![로젠브록 함수 수렴 애니메이션](../outputs/optimizer_rosenbrock_anim.gif)

**⑦ (추가) 모든 경사하강법을 두 지형에서 비교하기**

다른 실험들은 방법을 3\~4개씩 골라 비교했다(①\~③은 x² + y², ④는 x² + 10y², ⑥은 4가지 방법, 아래 [계보 실험](#실험-같은-학습률에서-계보를-따라가-보기)은 관성 계열과 적응적 계열을 각각 다른 지형에). 여기서는 **Vanilla GD, Momentum, Nesterov, AdaGrad, RMSProp, Adam, Newton 7가지를 x² + 10y²와 로젠브록 두 지형 모두에서** 돌렸다. 코드는 `src/optimizer.py`의 `experiment_all_optimizers`다. SGD는 데이터가 없는 함수라서 뺐다(⑤에서 비교). Nesterov와 AdaGrad의 식은 아래 [차이를 수식으로](#차이를-수식으로-직전-방법에서-무엇이-바뀌었나)에 있다.

**공정하게 비교하는 방법**: 로젠브록은 시작점 근처가 매우 가팔라서, GD는 lr 0.002보다 크면 발산하고(lr 0.005에서 이미 nan) Adam은 lr 0.001 이하에서는 너무 느리다. 학습률을 하나로 맞추면 어떤 방법은 발산하고 어떤 방법은 멈춰서 비교가 안 된다. 그래서 **방법마다 학습률 13개(0.0001 \~ 1)를 모두 시험해, 가장 빨리 수렴한 학습률로** 비교했다. "각 방법이 최선을 다했을 때"의 비교다.

**수렴의 기준**: 최솟값 반경 1e-3 안에 **들어간 뒤 끝까지 머문** 첫 걸음이다. ①\~⑥은 "처음 들어간 걸음"을 셌는데, 학습률이 크면 최솟값을 스쳐 지나갔다가 다시 멀어지는 경우가 있어서 여기서는 더 엄격한 기준을 썼다. 그래서 ⑥과 숫자가 다를 수 있다. 예를 들어 Adam은 로젠브록에서 lr 0.1로 1050걸음에 반경 안을 지나가지만, 그 뒤 계속 머물지는 못한다.

![모든 경사하강법 비교](../outputs/optimizer_all_methods.png)

| 방법 | x² + 10y² (최대 3000걸음) | | | 로젠브록 (최대 10000걸음) | | |
|---|---|---|---|---|---|---|
| | 최적 lr | 수렴 걸음 | 수렴한 lr 개수 | 최적 lr | 수렴 걸음 | 수렴한 lr 개수 |
| Vanilla GD | 0.05 | 81 | 5 / 13 | 0.002 | 5387 | 1 / 13 |
| Momentum (β 0.9) | 0.005 | 160 | **9 / 13** | 0.002 | **647** | 4 / 13 |
| Nesterov (β 0.9) | 0.05 | 81 | 8 / 13 | 0.001 | 1573 | 3 / 13 |
| AdaGrad | 1 | 78 | 3 / 13 | - | 수렴 못 함 (최종 거리 5.5e-3) | 0 / 13 |
| RMSProp | - | 수렴 못 함 (최종 거리 1.4e-3) | 0 / 13 | - | 수렴 못 함 (최종 거리 1.1e-3) | 0 / 13 |
| Adam | 0.5 | 162 | 7 / 13 | 0.005 | 5003 | 5 / 13 |
| Newton | (학습률 없음) | **1** | - | (학습률 없음) | **5** | - |

"수렴한 lr 개수"는 13개 후보 중 몇 개로 수렴했는지다. 많을수록 **학습률을 대충 골라도 된다**는 뜻이다. 아래 그림은 학습률마다 수렴 걸음 수를 칸으로 그린 것이다(회색 = 수렴 못 함).

![학습률별 수렴 걸음 수](../outputs/optimizer_all_methods_lr_grid.png)

**해석**

- **Newton이 압도적이다 (1걸음, 5걸음).** 지형의 휘어짐(Hessian)을 직접 계산해서 보폭을 정하기 때문이다. 하지만 변수가 n개면 n×n 행렬을 계산하고 풀어야 해서, 변수가 수백만 개인 딥러닝에서는 쓸 수 없다. 1차 방법들과는 체급이 다른 비교다.
- **x² + 10y²처럼 단순한 2차 지형에서는, 학습률만 잘 고르면 Vanilla GD도 빠르다 (81걸음).** 최적 학습률에서는 GD와 Nesterov가 같고, Momentum과 Adam은 오히려 두 배쯤 느리다. Momentum은 lr 0.002 \~ 0.1 넓은 범위에서 160\~171걸음으로 거의 일정했다(9 / 13).
  - β = 0.9로 고정한 Momentum은 이 쉬운 문제(조건수 10)에서 관성이 너무 커 GD보다 느리다. 대신 **학습률을 대충 골라도 잘 된다.** Adam도 학습률에 덜 민감하다.
  - β까지 문제에 맞추면 순서가 바뀐다. 따로 계산해 보면 β = 0.3에서 약 15걸음으로, 가장 좋은 학습률의 GD(44걸음)보다 약 3배 빠르다.
  - 조건수를 κ라 하면, 가장 좋은 값을 골랐을 때 한 걸음에 거리에 곱해지는 비율이 GD는 (κ − 1)/(κ + 1), Momentum은 (√κ − 1)/(√κ + 1)이다. κ = 10이면 0.82와 0.52다. 그래서 골짜기가 길쭉할수록 Momentum의 이점이 커진다.
- **로젠브록처럼 휘어진 좁은 골짜기에서는 관성이 결정적이다.** Momentum이 647걸음으로 1차 방법 중 가장 빨랐고, Vanilla GD(5387걸음)보다 8배 빨랐다. 골짜기 바닥이 아주 완만해서 기울기가 작은데, 관성이 속도를 쌓아 그 구간을 빠르게 지나가기 때문이다. GD는 13개 학습률 중 **딱 하나(0.002)** 에서만 수렴했다. 그보다 크면 발산하고, 작으면 10000걸음 안에 도착하지 못한다.
- **Nesterov가 Momentum보다 느린 경우도 있다.** x² + 10y²에서는 Nesterov가 2배 빨랐지만, 로젠브록에서는 Momentum이 더 빨랐다(647 vs 1573). Nesterov는 출렁임을 줄이는 대신 그만큼 속도도 덜 쌓인다. 어느 쪽이 빠른지는 지형에 따라 다르다.
- **RMSProp은 두 지형 모두 반경 1e-3 안에 머물지 못했다.** RMSProp은 기울기를 "최근 기울기 크기"로 나누므로, 바닥 근처에서도 한 걸음의 크기가 대략 학습률만큼으로 유지된다. 그래서 최솟값 주변을 학습률 크기의 진폭으로 계속 맴돈다. 실제로 x² + 10y²에서 최종 거리가 lr 0.002일 때 1.4e-3, lr 0.02일 때 1.4e-2, lr 0.2일 때 0.14로 **학습률에 정확히 비례**했다. 더 작은 학습률은 바닥까지 가는 데 걸음이 너무 많이 든다. 실무에서 학습률을 점점 줄이는 **학습률 스케줄**을 함께 쓰는 이유다.
- **AdaGrad는 지형에 따라 극과 극이다.** x² + 10y²에서는 lr 1로 78걸음, 1차 방법 중 가장 빨랐다. 짧은 거리라 누적값이 덜 쌓였기 때문이다. 반면 로젠브록에서는 긴 골짜기를 지나는 동안 누적값이 계속 커져 실제 보폭이 0에 가까워졌고, 가장 나은 lr 1에서도 10000걸음 뒤 (0.9975, 0.9951), 최솟값에서 5.5e-3 떨어진 곳에서 거의 멈춰 있었다. [계보 실험](#실험-같은-학습률에서-계보를-따라가-보기)(lr 0.03)에서는 골짜기 중간에서 멈췄다. 정도는 다르지만 "AdaGrad는 오래 학습하면 멈춘다"는 같은 원인이다.
- **학습률을 고르기 가장 쉬운 것은 Momentum, 그다음이 Adam이었다.** 수렴한 학습률 개수를 두 지형에서 합치면 Momentum 13개(9 + 4), Adam 12개(7 + 5), Nesterov 11개, GD 6개, AdaGrad 3개, RMSProp 0개다. Adam은 어느 지형에서도 가장 빠르지는 않지만, 적응적 학습률 계열 중 **두 지형 모두에서 수렴한 유일한 방법**이다. 특히 lr 0.01 \~ 1처럼 큰 학습률에서도 x² + 10y²를 안정적으로 풀었다. "처음 시도할 때 Adam"이라는 경험칙([어떤 상황에 어떤 알고리즘을 쓰나](#4-어떤-상황에-어떤-알고리즘을-쓰나-경험칙))은 이런 무난함에서 나온다.

**한계**: 학습률 후보가 0.05 다음이 0.1처럼 듬성듬성해서 진짜 최적 학습률은 그 사이에 있을 수 있다. 또 시작점 하나, 함수 두 개에서의 결과라서 모든 문제에 일반화할 수는 없다. 다른 하이퍼파라미터(β, Adam의 β₁·β₂)는 기본값으로 고정했다.

## 학습률은 어떻게 고르고, 어떤 알고리즘을 쓰나

> [!IMPORTANT]
> **모든 문제에 통하는 "좋은 학습률"이나 "가장 좋은 알고리즘"은 없다.** 학습률을 수식으로 정확히 구할 수 있는 것은 이 과제처럼 손실이 2차 함수일 때뿐이다. 실제 신경망에서는 아래의 이론을 감으로 삼고, **실험(학습률 탐색)으로 찾는다.** 아래의 알고리즘 선택표도 정답이 아니라 널리 쓰이는 경험칙이다.

### 1) 이론: 2차 함수에서 학습률의 한계

1변수 $f(x) = x^2$ 에서 GD는 매 걸음 x에 $(1 - 2\eta)$ 를 곱했다. 여기서 2는 $x^2$ 의 **휘어진 정도**(2차 미분)다. 일반적으로 휘어진 정도가 $\lambda$ 인 방향에서는 매 걸음 $(1 - \eta\lambda)$ 가 곱해진다. 변수가 여러 개면 방향마다 휘어진 정도가 다르고, 그 값들이 Hessian의 **고유값** $`\lambda_{\min}, \dots, \lambda_{\max}`$ 다(6장의 고유값이 여기서 다시 나온다).

모든 방향에서 $`|1 - \eta\lambda| < 1`$ 이어야 수렴하므로, 결국 **가장 가파른 방향($\lambda_{\max}$)이 학습률의 상한을 정한다.**

| 알고리즘 | 수렴 조건 (2차 함수) | 의미 |
|---|---|---|
| Vanilla GD / SGD | $`0 < \eta < \dfrac{2}{\lambda_{\max}}`$ | 가장 가파른 방향에서 튕겨 나가지 않을 만큼 |
| Vanilla GD 최적값 | $`\eta^* = \dfrac{2}{\lambda_{\min} + \lambda_{\max}}`$ | 가장 완만한 방향과 가장 가파른 방향의 줄어드는 속도를 맞춘 값 |
| Momentum (β) | $`0 < \eta < \dfrac{2(1 + \beta)}{\lambda_{\max}}`$ | 관성 때문에 GD보다 더 큰 학습률까지 버틴다 (β = 0.9면 약 1.9배) |
| Adam | 이런 식의 경계가 없다 | 한 걸음의 크기가 대략 η로 제한되어 쉽게 발산하지 않는다. 대신 η가 크면 최솟값 근처에서 η 크기로 계속 흔들린다 |
| Newton | 학습률이 없다 | 휘어진 정도로 보폭을 스스로 정한다 |

이 과제의 두 문제에 대입하면 다음과 같다.

| 문제 | Hessian 고유값 | 조건수 | GD 한계 | GD 최적 | Momentum 한계 |
|---|---|---|---|---|---|
| $x^2 + 10y^2$ | 2, 20 | 10 | 0.1 | 0.0909 | 0.19 |
| 선형 회귀 (x는 0\~4) | 0.469, 11.80 | 25.1 | 0.170 | 0.163 | 0.322 |

위 결과와 해석 ②의 "x² + y²에서 lr > 1이면 발산"도 같은 식이다. x² + y²의 고유값은 2, 2이므로 한계는 2/2 = 1이다.

### 2) 실험: 학습률 탐색 (learning rate sweep)

학습률을 로그 간격으로 40\~50개 바꿔 가며, 각 알고리즘이 수렴할 때까지 몇 걸음이 걸리는지 쟀다. 세로 점선은 위 표의 이론값이다.

![학습률 탐색](../outputs/optimizer_lr_sweep.png)

| 문제 | 알고리즘 | 수렴한 학습률 범위 | 가장 빠른 학습률 (걸음 수) |
|---|---|---|---|
| $x^2 + 10y^2$ | Vanilla GD | 0.0015 \~ 0.084 | 0.084 (47걸음) |
| | Momentum (β = 0.9) | 0.0002 \~ 0.158 | 넓은 범위에서 약 120\~150걸음으로 비슷함 |
| | Adam | 0.0054 \~ 3 (탐색 끝까지) | 0.56 (46걸음) |
| 선형 회귀 | Vanilla GD | 0.0034 \~ 0.169 | 0.138 (43걸음) |
| | SGD (미니배치 16) | 0.0034 \~ 0.169 | 0.138 (42걸음) |
| | Momentum (β = 0.9) | 0.001 \~ 0.314 | 0.018 (30걸음) |
| | Adam | 0.0028 \~ 3 (탐색 끝까지) | 0.31 (24걸음) |

(범위의 아래쪽 끝은 "최대 걸음 수 안에 도착하지 못한" 경계라서, 걸음을 더 주면 더 작은 학습률도 결국 수렴한다. 위쪽 끝은 발산 경계다.)

- **GD의 실험 결과가 이론과 일치한다.** 발산 경계는 이론값(0.1, 0.170) 바로 아래에서 끝났다. 가장 빠른 학습률도 경계 근처, 즉 이론 최적값(0.091, 0.163) 근처였다. 선형 회귀에서 경계에 너무 가까운 0.169는 오히려 진동이 오래 남아 느려졌다(오른쪽 그래프의 위로 솟은 점).
- **GD와 SGD는 곡선이 거의 같다.** 같은 학습률이면 걸음 수가 비슷하다. 차이는 한 걸음의 비용(데이터 200개와 16개)이다.
- **Momentum은 학습률에 덜 민감하다.** 작은 학습률에서 GD보다 훨씬 빠르고, 넓은 범위에서 걸음 수가 비슷하다. 대신 가장 빠른 경우만 비교하면 x² + 10y²에서는 오히려 GD(47걸음)가 β = 0.9일 때의 Momentum(120\~150걸음)보다 약 3배 빨랐고, 선형 회귀에서는 Momentum(30걸음)이 GD(43걸음)보다 조금 빨랐다. β = 0.9는 조건수가 수백\~수천인 실제 신경망을 기준으로 정한 값이라, 이렇게 쉬운 문제에서는 관성이 너무 커서 출렁임이 생긴다.
- **Adam은 수렴 범위가 가장 넓다.** 탐색한 가장 큰 학습률(3)까지 발산하지 않아서, 수렴 범위가 수백 배에 걸친다. "학습률을 대충 정해도 일단 학습은 된다"는 점이 실무에서 Adam을 기본값으로 많이 쓰는 이유다.

### 3) 실무에서 학습률을 정하는 방법

1. **시작값**: 아래 표의 흔한 기본값에서 시작한다.
2. **로그 간격으로 탐색**: 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, … 처럼 몇 배씩 바꿔 가며 짧게 학습해 본다. 학습률은 "0.01과 0.02"보다 "0.01과 0.1"의 차이가 의미 있으므로 **곱하기 간격**으로 찾는다.
3. **손실 곡선으로 판단**: 손실이 커지거나 `nan`이 되면 → 줄인다(발산). 손실이 아주 천천히 줄면 → 키운다. 손실이 내려가다 들쭉날쭉 멈추면 → 학습률을 점점 줄인다.
4. **학습률 스케줄**: 처음에는 크게, 나중에는 작게 쓴다(step decay, cosine decay). 처음 몇 걸음은 작게 시작해 키우는 **warmup**도 많이 쓴다. SGD와 Adam이 최솟값 근처에서 흔들리던 문제(위 결과 ⑤, ⑥)를 줄여 준다.

| 알고리즘 | 흔한 시작 학습률 | 다른 하이퍼파라미터 |
|---|---|---|
| SGD | 0.01 \~ 0.1 | 미니배치 32 \~ 256 |
| SGD + Momentum | 0.01 \~ 0.1 | β = 0.9 |
| Adam | 0.001 (1e-3), 또는 3e-4 | β₁ = 0.9, β₂ = 0.999, ε = 1e-8 |
| Newton (소규모 문제) | 없음 | 필요하면 감쇠(damping) |

> [!TIP]
> **학습률보다 먼저 데이터를 정규화하자.** 위 선형 회귀에서 x(0\~4)를 평균 0으로 옮기기만 해도 조건수가 25.1에서 1.38로, 표준화(평균 0, 표준편차 1)하면 1.0이 된다. 지형이 둥근 그릇이 되면 어떤 알고리즘이든 큰 학습률로 빨리 수렴한다. 입력 특성들의 크기와 위치가 제각각이면 손실 지형이 길쭉해지기 때문이다. 딥러닝에서 입력 정규화와 Batch Normalization을 쓰는 이유 중 하나다.

### 4) 어떤 상황에 어떤 알고리즘을 쓰나 (경험칙)

| 상황 | 자주 쓰는 선택 | 이유 |
|---|---|---|
| 데이터가 적고(수천 개 이하) 파라미터도 적은 매끄러운 문제 (예: 작은 선형·로지스틱 회귀) | 전체 데이터 GD, 또는 Newton 계열(L-BFGS 등 준뉴턴법) | 한 걸음이 싸고, 2차 정보를 쓰면 몇 걸음에 끝난다 |
| 데이터가 매우 많음 (수십만 개 이상) | 미니배치 SGD 계열 | 한 걸음마다 전체를 볼 수 없다 |
| 딥러닝, 처음 시도할 때 | **Adam** (또는 AdamW), lr = 1e-3 | 학습률에 덜 민감하고 대부분의 문제에서 무난하게 학습된다 |
| 이미지 분류 CNN처럼 최종 성능(일반화)이 중요한 큰 모델 | **SGD + Momentum** (β = 0.9) + 학습률 스케줄 | 잘 조정하면 Adam보다 시험 데이터 성능이 좋은 경우가 많다고 알려져 있다 |
| 텍스트, 추천처럼 대부분이 0인 희소(sparse) 특성 | Adam, AdaGrad | 드물게 나오는 특성은 gradient를 받을 기회가 적다. 방향별로 보폭을 키워 주는 적응적 방법이 유리하다 |
| 특성마다 크기가 크게 다름 (길쭉한 지형) | 먼저 정규화, 그다음 Momentum 또는 Adam | 지형 자체를 둥글게 만드는 것이 가장 효과적이다 |
| 파라미터 수가 매우 큼 (수백만 이상) | 1차 방법 (SGD, Momentum, Adam) | Newton은 Hessian이 너무 크다 (n²개) |

이 과제의 실험도 같은 결론을 보여 준다. 둥근 그릇에서는 Vanilla GD로 충분했다(결과 ③). 휘어진 골짜기(로젠브록)에서는 Momentum과 Adam이 유리했고, 길쭉한 골짜기(x² + 10y²)에서는 β = 0.9일 때 학습률이 작은 경우에만 Momentum이 유리했다(결과 ④, ⑥). 데이터가 많을 때는 SGD가 계산량을 크게 줄였다(결과 ⑤). 파라미터가 2개뿐일 때는 Newton이 압도적이었다.

## 옵티마이저의 역사: 각 알고리즘은 무엇을 고치려고 나왔나

위에서는 알고리즘을 하나씩 따로 봤다. 실제로는 **앞선 방법의 문제를 다음 방법이 고치는** 순서로 발전했다. 순서를 알면 Adam 같은 식이 왜 그렇게 생겼는지 이해할 수 있다.

### 연표

| 연도 | 알고리즘 | 제안자 | 직전 방법의 무엇을 고쳤나 | 남긴 문제 |
|---|---|---|---|---|
| 1847 | **경사하강법 (GD)** | 코시 (Cauchy) | 기울기 반대 방향으로 내려가는 기본 아이디어 | 길쭉한 골짜기에서 지그재그, 학습률 하나로 모든 방향을 다뤄야 함 |
| 1951 | **확률적 근사 → SGD** | 로빈스, 먼로 (Robbins, Monro) | 정확한 gradient 대신 잡음 섞인 추정값으로도 수렴함을 보임 | 경로가 흔들림 |
| 1964 | **Momentum** (heavy ball) | 폴랴크 (Polyak) | 관성으로 지그재그를 줄이고 꾸준한 방향은 가속 | 관성 때문에 바닥을 지나쳐 출렁임 |
| 1983 | **Nesterov 가속** | 네스테로프 (Nesterov) | "갈 곳을 미리 보고" gradient를 계산해 덜 지나침 | 학습률은 여전히 모든 방향에 하나 |
| 2011 | **AdaGrad** | 두치, 해잔, 싱어 (Duchi, Hazan, Singer) | 방향마다 보폭을 따로: 지금까지 gradient가 컸던 방향은 작게 | 누적합이 계속 커져 보폭이 0으로 줄어들고 학습이 멈춤 |
| 2012 | **RMSProp** | 틸먼, 힌튼 (Tieleman, Hinton) | 누적합 대신 **최근 평균(이동 평균)** 을 써서 보폭이 0으로 줄지 않게 함 | 관성이 없어 좁은 골짜기에서 흔들림 |
| 2014 | **Adam** | 킹마, 바 (Kingma, Ba) | RMSProp + Momentum + 치우침 보정 | 일부 문제에서 일반화 성능이 SGD보다 낮고, 수렴이 보장되지 않는 예가 있음 |
| 2017\~2019 | **AMSGrad, AdamW** | Reddi 외 / Loshchilov, Hutter | Adam의 수렴 문제 보완 / 가중치 감쇠(weight decay)를 Adam과 분리 | |
| 2019 이후 | Lookahead, RAdam, Muon 등 | | 조합, 초기 안정화, 행렬 구조 활용 | 지금도 연구 중 |

뉴턴법은 이 계보와 따로, 17세기 뉴턴·랩슨의 방정식 풀이법에서 왔다. 아래 [여러 옵티마이저를 함께 쓰는 방법](#여러-옵티마이저를-함께-쓰는-방법)에서 볼 Levenberg–Marquardt(1944, 1963)는 GD와 뉴턴법을 섞은 방법이다. 뉴턴법 쪽에도 자기 계보가 있다. Hessian을 매번 구하지 않고 지나온 gradient로 휜 정도를 흉내 내는 **준뉴턴법**(BFGS 등)이 나왔고, Liu & Nocedal(1989)은 최근 몇 걸음의 정보만 저장하는 **L-BFGS**를 시험해 변수가 아주 많은 문제에도 쓸 수 있게 했다. 8장에서 짝지은 `torch.optim.LBFGS`가 이것이다.

> [!NOTE]
> RMSProp은 논문이 아니라 2012년 힌튼의 온라인 강의(Coursera, Lecture 6.5) 슬라이드로 처음 소개되었고, 보통 "Tieleman & Hinton (2012)"로 인용된다. 슬라이드 원본에는 "Lecture 6e"(6주차 다섯 번째 강의)로 적혀 있고, 이동 평균으로 나누는 아이디어는 "(Tijmen Tieleman, unpublished)"라고 밝혀 두었다. 코시의 1847년은 강의 자료 등에서 흔히 인용되는 연도다.

### 두 갈래의 계보

```mermaid
flowchart LR
    GD["GD<br/>1847"] --> SGD["SGD<br/>1951"]
    GD --> M["Momentum<br/>1964"]
    M --> N["Nesterov<br/>1983"]
    GD --> AG["AdaGrad<br/>2011"]
    AG --> RMS["RMSProp<br/>2012"]
    RMS --> ADAM["Adam<br/>2014"]
    M --> ADAM
    ADAM --> AW["AdamW, AMSGrad<br/>2017~2019"]
    NT["Newton<br/>17세기"] --> QN["준뉴턴법<br/>(BFGS 등)"]
    QN --> LB["L-BFGS<br/>1989"]
    NT --> LM["Levenberg–Marquardt<br/>1944, 1963"]
    GD -.-> LM
```

- **관성 계열** (Momentum → Nesterov): "지난 이동 방향을 기억해서" 지그재그를 줄인다.
- **적응적 학습률 계열** (AdaGrad → RMSProp): "방향마다 보폭을 다르게" 해서 길쭉한 골짜기를 다룬다.
- **Adam**은 두 갈래가 만난 지점이다. RMSProp의 방향별 보폭에 Momentum의 관성을 더했다.
- **2차(휜 정도) 계열** (Newton → 준뉴턴법 → L-BFGS): 위 두 갈래와 따로 자랐다. gradient만이 아니라 지형이 얼마나 휘었는지(Hessian)까지 써서 몇 걸음 만에 끝내려 한다. Hessian은 변수가 n개면 n × n개라 너무 크므로, 준뉴턴법은 지나온 gradient로 그것을 흉내 내고, L-BFGS는 그 기록마저 최근 몇 개만 남긴다. Levenberg–Marquardt는 GD와 Newton 사이를 오가는 다리다(점선).

### 차이를 수식으로: 직전 방법에서 무엇이 바뀌었나

**Momentum → Nesterov**: gradient를 구하는 **위치**만 다르다.

```math
\text{Momentum: } v \leftarrow \beta v + \nabla f(\theta), \qquad
\text{Nesterov: } v \leftarrow \beta v + \nabla f(\underbrace{\theta - \eta\beta v}_{\text{관성으로 갈 곳}})
```

Momentum은 "지금 위치"의 기울기를 보고, Nesterov는 "관성으로 어차피 갈 곳"의 기울기를 미리 본다. 바닥을 지나칠 것 같으면 그곳의 기울기가 이미 반대를 가리키므로 **미리 브레이크**를 건다. (코드는 같은 효과를 내면서 현재 위치의 gradient만 쓰는 형태로 구현했다. 먼저 $v \leftarrow \beta v + g$ 로 속도를 갱신하고, 그 **갱신된** v로 $\theta \leftarrow \theta - \eta(g + \beta v)$ 만큼 이동한다.)

**이 방법은 어디서 왔나** (원 논문에서: Sutskever 외 2013. 네스테로프(1983)의 원문은 구하지 못해, 위 Momentum과 같은 논문의 정리를 옮겼다)

> "While NAG is not typically thought of as a type of momentum, it indeed turns out to be closely related to classical momentum, differing only in the precise update of the velocity vector v" (Section 2)
>
> "But while CM computes the gradient update from the current position θt, NAG first performs a partial update to θt, computing θt + μvt, which is similar to θt+1, but missing the as yet unknown correction." (Section 2.1)

Nesterov(NAG)도 Momentum의 한 종류이고, 다른 점은 **속도를 갱신하는 식 하나**뿐이다. NAG의 식은 v_{t+1} = μv_t − ε∇f(θ_t + μv_t)다(표준 표기로 옮김). Momentum은 지금 위치 θ_t에서 gradient를 구하고, NAG는 관성으로 갈 곳 θ_t + μv_t에서 구한다. 위 "Momentum → Nesterov" 식에서 gradient를 구하는 **위치만** 다르다고 한 것과 같다.

**GD → AdaGrad**: 방향마다 지금까지 gradient 제곱의 **누적합** $G$ 로 나눈다.

```math
G \leftarrow G + g^2, \qquad \theta \leftarrow \theta - \eta \frac{g}{\sqrt{G} + \epsilon}
```

자주 크게 움직인 방향은 G가 커서 보폭이 작아지고, 드물게 움직인 방향은 보폭이 크다. 그래서 드물게 나오는 특성(희소 데이터)에 강하다. 하지만 G는 **더하기만 하므로 계속 커지고**, 보폭 $\eta/\sqrt{G}$ 는 결국 0에 가까워진다.

**이 방법은 어디서 왔나** (원 논문에서: Duchi, Hazan, Singer 2011, *Adaptive Subgradient Methods for Online Learning and Stochastic Optimization*)

> "In contrast, our algorithms dynamically incorporate knowledge of the geometry of the data observed in earlier iterations to perform more informative gradient-based learning." (Section 1, p. 2122)
>
> "Informally, our procedures give frequently occurring features very low learning rates and infrequent features high learning rates" (Section 1, p. 2122)

지금까지 본 데이터의 모양(geometry)을 학습률에 반영한다. **자주 나오는 특성은 학습률을 아주 작게, 드물게 나오는 특성은 크게** 준다. 위에서 "자주 크게 움직인 방향은 G가 커서 보폭이 작아지고, 드물게 움직인 방향은 보폭이 크다"고 한 것이 이 문장이다.

**AdaGrad → RMSProp**: 누적합을 **이동 평균**으로 바꾼 것 하나뿐이다.

```math
\text{AdaGrad: } G \leftarrow G + g^2, \qquad
\text{RMSProp: } s \leftarrow \rho\, s + (1 - \rho)\, g^2 \quad (\rho = 0.9)
```

이동 평균은 오래된 값을 점점 잊으므로(매 걸음 0.9배) 커지기만 하지 않는다. 그래서 보폭이 0으로 줄어들지 않는다. 이름의 RMS(Root Mean Square)는 "제곱의 평균에 제곱근"이라는 뜻으로, 분모 $\sqrt{s}$ 를 가리킨다.

**RMSProp → Adam**: 분자의 $g$ 를 Momentum처럼 **이동 평균 $m$** 으로 바꾸고, 처음 몇 걸음의 치우침을 보정한다.

```math
\text{RMSProp: } \theta \leftarrow \theta - \eta \frac{g}{\sqrt{s} + \epsilon}, \qquad
\text{Adam: } \theta \leftarrow \theta - \eta \frac{\hat{m}}{\sqrt{\hat{s}} + \epsilon}
```

이름 Adam(Adaptive **Moment** estimation)의 "모멘트"가 바로 이 $m$(1차 모멘트, 평균)과 $s$(2차 모멘트, 제곱의 평균)다.

### 원 논문에서: 각 단계의 발췌가 있는 곳

위 표와 식이 원문에서 어떻게 쓰였는지는, 각 알고리즘을 처음 설명하는 자리에 옮겨 두었다. 따옴표 안은 원문 그대로, 괄호 안은 위치다. PDF에서 수식 기호가 깨진 곳은 표준 표기로 옮겼다고 따로 적었다. 코시(1847), 로빈스·먼로(1951), 폴랴크(1964), 네스테로프(1983)는 원문을 구하지 못해 인용하지 않았다.

| 단계 | 원 논문 | 발췌가 있는 곳 |
|---|---|---|
| Momentum | Sutskever 외 (2013) | [Momentum: 관성을 가진 공](03_gradient_descent.md#momentum-관성을-가진-공) |
| Nesterov | Sutskever 외 (2013) | 위 [차이를 수식으로](#차이를-수식으로-직전-방법에서-무엇이-바뀌었나)의 "Momentum → Nesterov" |
| AdaGrad | Duchi, Hazan, Singer (2011) | 위 [차이를 수식으로](#차이를-수식으로-직전-방법에서-무엇이-바뀌었나)의 "GD → AdaGrad" |
| RMSProp | Tieleman & Hinton (2012) | [4) RMSProp](#4-rmsprop-root-mean-square-propagation) |
| Adam | Kingma & Ba (2015) | [5) Adam](#5-adam-adaptive-moment-estimation-보너스) |
| L-BFGS | Liu & Nocedal (1989) | [6) Newton Method](#6-newton-method-보너스) |
| AdamW | Loshchilov & Hutter (2019) | 8장 [옵티마이저: 식은 같고, 이름과 기본값이 다르다](10_frameworks.md#옵티마이저-식은-같고-이름과-기본값이-다르다)의 "5) weight decay" (AdamW를 실험으로 설명하는 곳) |

### 실험: 같은 학습률에서 계보를 따라가 보기

같은 행에서는 같은 학습률을 써서, 알고리즘의 차이만 보이게 했다.

![옵티마이저의 계보](../outputs/optimizer_history.png)

| 계열 | 문제 (학습률) | 알고리즘 | 목표 반경 1e-3 도달 |
|---|---|---|---|
| 관성 | x² + 10y² (lr 0.02) | Vanilla GD | 209걸음 |
| | | Momentum (1964) | 150걸음 |
| | | Nesterov (1983) | **73걸음** |
| 적응적 학습률 | 로젠브록 (lr 0.03) | AdaGrad (2011) | 5000걸음 안에 도달 못 함 (골짜기 중간 (−0.18, 0.03)에서 멈춤) |
| | | RMSProp (2012) | 도달 못 함 (골짜기를 따라 (0.89, 0.75)까지 갔지만 그 근처에서 멈춤) |
| | | Adam (2014) | **1938걸음** |

- **Momentum → Nesterov**: Momentum은 원점을 크게 지나쳐 출렁였다. Nesterov는 미리 브레이크를 걸어 출렁임이 훨씬 작고, 절반의 걸음으로 도착했다.
- **AdaGrad → RMSProp**: 오른쪽 아래 그래프가 핵심이다. AdaGrad의 실제 보폭(η/√G)은 걸음마다 **계속 줄어들어**, 골짜기 바닥을 반도 못 가고 거의 멈췄다. RMSProp은 보폭이 일정한 수준에서 유지되어 골짜기를 따라 훨씬 멀리 갔다.
- **RMSProp → Adam**: RMSProp은 관성이 없어서, 좁은 골짜기의 양쪽 벽 사이를 매 걸음 왔다 갔다 하며 (0.89, 0.75) 근처에서 더 나아가지 못했다. Adam은 분자의 이동 평균 $m$ 이 이 왕복을 상쇄하고 골짜기 방향의 꾸준한 기울기만 남겨, 끝까지 도착했다. **"RMSProp에 Momentum을 더한다"는 Adam의 설계 이유**가 그대로 보인다.

> [!NOTE]
> 이 결과는 "나중에 나온 방법이 항상 더 좋다"는 뜻이 아니다. 위 결과 ③처럼 둥근 그릇에서는 Vanilla GD가 Momentum보다 빨랐고, 학습률을 각자에게 맞게 따로 고르면 순위가 바뀌기도 한다. 각 방법은 **특정한 문제**를 고치려고 나왔고, 그 문제가 있는 지형에서 효과가 드러난다.

## 여러 옵티마이저를 함께 쓰는 방법

앞에서 본 것처럼 한 알고리즘이 모든 지형, 모든 단계에서 가장 좋지는 않다. 그래서 **여러 옵티마이저를 조합하는 방법**도 연구되어 왔다. 크게 네 가지 방식이 있다.

| 방식 | 대표 방법 | 어떻게 하나 |
|---|---|---|
| **바꾸기** (순서대로) | SWATS (Keskar & Socher, 2017) | Adam으로 시작해서, 조건이 맞으면 SGD로 갈아탄다. "Adam은 초반에 빠르지만 후반에는 SGD가 일반화를 더 잘한다"는 관찰에서 나왔다 |
| | AdaBound (Luo et al., ICLR 2019) | Adam의 방향별 학습률에 위아래 한계를 두고 그 한계를 점점 좁혀서, Adam에서 SGD로 **부드럽게** 넘어간다 |
| | Adam → L-BFGS (과학 계산용 신경망, PINN) | Adam으로 대략 내려간 뒤, 휘어진 정도를 쓰는 준뉴턴법 L-BFGS로 정밀하게 마무리한다 |
| **감싸기** | Lookahead (Zhang, Lucas, Hinton, Ba, NeurIPS 2019) | 아무 옵티마이저나 안쪽에서 k걸음 먼저 가 보게 하고, 바깥의 "느린 가중치"가 그 도착점 쪽으로 일부만 따라간다. "k steps forward, 1 step back" |
| | Ranger (2019) | RAdam(Adam의 변형)을 Lookahead로 감싼 것 |
| | SWA (Izmailov et al., 2018) | SGD가 지나간 여러 지점의 가중치를 평균 낸다 |
| **나누기** (동시에) | Muon + AdamW (Jordan et al., 2024) | 은닉층의 가중치 행렬에는 Muon, 임베딩·출력층·편향에는 AdamW를 쓴다. 최근 대형 언어 모델 학습에서 쓰인다 |
| **섞기** (한 식 안에서) | Levenberg–Marquardt (고전적 방법) | 감쇠값 λ로 GD와 Newton 사이를 오간다. 손실이 잘 줄면 Newton 쪽으로, 안 줄면 GD 쪽으로 간다 |
| | Adam 자체 | Momentum(관성)과 RMSProp(방향별 보폭)을 합친 것이다 |

위 연구들이 보고한 성능 향상은 각 논문의 주장이다. 이 과제에서는 그중 세 가지를 단순한 형태로 직접 구현해, 지금까지 쓴 함수들에서 확인했다.

| 클래스 (`src/optimizer.py`) | 방식 | 업데이트 |
|---|---|---|
| `Lookahead(inner, k, α)` | 감싸기 | 안쪽 옵티마이저로 매 걸음 이동하고, k걸음마다 $`\theta_{\text{slow}} \leftarrow \theta_{\text{slow}} + \alpha(\theta_{\text{fast}} - \theta_{\text{slow}})`$, $`\theta_{\text{fast}} \leftarrow \theta_{\text{slow}}`$ |
| `LevenbergMarquardt(f, λ)` | 섞기 | $d = (H + \lambda I)^{-1} \nabla f$ 를 시도해서, 손실이 줄면 받아들이고 λ ÷ 10 (Newton 쪽), 늘면 버리고 λ × 10 (GD 쪽) |
| `SwitchOptimizer(first, second, n)` | 바꾸기 | 처음 n걸음은 first로, 그 뒤는 second로 이동 |

`LevenbergMarquardt`가 왜 GD와 Newton 사이인지는 식에서 바로 보인다. λ가 0이면 $d = H^{-1}\nabla f$ 로 Newton이고, λ가 아주 크면 $H$ 는 무시되어 $d \approx \nabla f / \lambda$, 즉 **학습률이 1/λ인 GD**가 된다. 원래 Levenberg–Marquardt는 최소제곱 문제에서 Gauss–Newton과 GD를 섞는 방법이고, 여기서는 같은 아이디어를 일반 Hessian에 적용했다.

![여러 옵티마이저 함께 쓰기](../outputs/optimizer_combinations.png)

**A. 감싸기: Lookahead** (x² + 10y², 시작 (5, 5), 목표 반경 1e-3)

| 옵티마이저 | 도달 걸음 | Lookahead로 감쌌을 때 |
|---|---|---|
| Momentum (lr 0.05, β 0.9) | 141 | **80** (빨라짐) |
| Adam (lr 0.5) | 82 | 103 (느려짐) |

Lookahead는 안쪽 옵티마이저가 **흔들릴 때** 그 흔들림의 평균 쪽으로 끌어당겨 도움이 된다. Momentum은 원점 주변을 크게 출렁였기 때문에 효과가 컸다. 반대로 Adam은 이미 원점을 향해 곧게 내려가고 있었다. 이런 경우에는 k걸음마다 절반만 따라가는 것이 그냥 브레이크가 되어 느려졌다. 로젠브록 함수에서도 Adam을 감싸면 1050걸음에서 1588걸음으로 느려졌다. 즉 Lookahead는 **흔들림을 줄이는 대신 꾸준한 이동은 늦추는** 거래다.

**B. 섞기: Levenberg–Marquardt, C. 바꾸기: Adam → Newton** (안장점 함수 $f = x^2 + y^4/4 - y^2/2$, 시작 (2, 0.3), 목표 최솟값 (0, 1))

| 옵티마이저 | 결과 |
|---|---|
| 순수 Newton | **안장점 (0, 0)으로 가서 멈춤** (최솟값 도달 못 함) |
| Levenberg–Marquardt 방식 Newton | **5걸음** 만에 (0, 1) |
| Adam 20걸음 → Newton | 22걸음 만에 (0, 1) |
| Adam 단독 (lr 0.1) | 128걸음 |

이 실험이 조합의 이유를 가장 잘 보여 준다. **Newton은 "기울기가 0인 곳"을 찾아가는 방법이라, 그곳이 최솟값인지 안장점인지 구별하지 못한다.** 시작점 근처에서는 y 방향 Hessian 값(3y² − 1)이 음수, 즉 위로 볼록한 꼭대기 모양이다. 그래서 Newton은 오히려 그 꼭대기 쪽인 안장점으로 한 번에 뛰어들었다.
- **Levenberg–Marquardt**는 손실이 늘어나는 걸음을 거절하고 λ를 키워 GD처럼 내리막으로 간다. 바닥 근처에 오면 λ를 줄여 Newton의 속도로 마무리한다.
- **Adam → Newton**은 Adam이 먼저 안장점에서 먼, 최솟값 근처의 골짜기까지 데려다준다. 그 뒤 Newton이 2걸음 만에 끝낸다.

**로젠브록 함수** (시작 (−1.5, 2))에서는 Adam 단독 1050걸음, Adam 50걸음 → Newton 56걸음, Levenberg–Marquardt 41걸음, 순수 Newton 5걸음이었다. 이 함수는 안장점이 없어서 순수 Newton도 잘 동작했고, 가장 빨랐다. 하지만 첫 걸음에 그림 밖까지 크게 뛰었다가 돌아왔다. Levenberg–Marquardt는 걸음 수가 더 많은 대신 손실이 늘어나는 걸음을 하지 않아서, 골짜기를 벗어나지 않고 안전하게 내려갔다.

**정리**

- 조합은 "각 알고리즘의 약점을 다른 알고리즘이 메우는 것"이다. Newton의 약점(먼 곳, 안장점)은 GD나 Adam이 메우고, GD·Adam의 약점(바닥 근처에서 느림, 흔들림)은 Newton이나 평균 내기가 메운다.
- 하지만 공짜는 아니다. Lookahead가 Adam을 느리게 만든 것처럼, 조합이 항상 더 좋지는 않다. 바꾸는 시점(n), 감싸는 비율(k, α), λ 같은 **새 하이퍼파라미터**도 생긴다.

---

## 공식 정리와 손 계산

이 장의 공식을 한곳에 모았다. 뜻을 말로 읽고 숫자 예시를 직접 계산해 본다([공부하는 방법](00_overview.md#공부하는-방법-공식-하나에-4단계)).

코드: `src/optimizer.py`

| 공식 | 뜻 | 숫자 예시 |
|---|---|---|
| GD θ ← θ − η∇f | 오르막의 반대로 학습률 × 기울기만큼 이동 | f = x², x = 5, η = 0.1: 5 → 4 → 3.2 |
| x²에서 x ← (1 − 2η)x | 매 걸음 같은 수를 곱한다 | \|1 − 2η\| < 1이면 수렴 → 0 < η < 1 |
| 2차 미분 = 기울기의 기울기 | 휘어진 정도. 양수면 그릇, 음수면 꼭대기 | x²: 기울기 2, 4, 6 (x = 1, 2, 3) → 매번 +2 → 2차 미분 2 |
| Hessian H = 2차 편미분을 모은 대칭 행렬 | 방향별로 휜 정도. 대각선 밖 = x로 가면 y 기울기가 바뀌는 정도 | x² + xy + y² → [[2, 1], [1, 2]], 고유값 3, 1 (모두 양수 → 최솟값) |
| Newton d = −g ÷ h (여러 변수: H d = −∇f) | 포물선을 맞추고 그 바닥으로 점프 | x⁴/4 + x²/2, x = 2: 2 − 10 ÷ 13 = 1.23 → 0.67 → 0.26 → 0.03 |
| 학습률 한계 η < 2/λ_max | 가장 가파른 방향이 학습률을 제한 (λ는 6장의 고유값) | x² + 10y²: λ = 2, 20 → η < 0.1 |
| Momentum v ← βv + ∇f, θ ← θ − ηv | 지난 속도를 이어받는다 | β = 0.9: 같은 방향이면 점점 빨라짐 |
| RMSProp s ← ρs + (1 − ρ)g², θ ← θ − η g / √s | 방향마다 gradient를 최근 평소 크기(RMS)로 나눔 | ρ = 0.9, s 시작값 0: gradient (10, 100) → s = 0.1 × g² = (10, 1000), √s = (3.16, 31.6) → 나누면 (3.16, 3.16): 두 방향 보폭이 같아진다 |
| Adam = Momentum(m) + RMSProp(s) + 치우침 보정 | 방향별로 보폭을 자동 조절 | 첫 걸음은 방향마다 정확히 η만큼 이동 |

**공부 포인트**: x²에서 (1 − 2η)를 직접 계산해 보면 "왜 학습률이 너무 크면 발산하는가"가 숫자로 보인다. η = 0.3, 0.9, 1.05를 넣어 x가 어떻게 되는지 세 걸음씩 손으로 계산하고, `outputs/optimizer_learning_rates.png`와 비교한다. 학습률 한계의 λ는 Hessian의 고유값, 즉 "그 방향으로 휜 정도"다. x² + xy + y²의 Hessian을 손으로 구하고, (1, 1) 방향으로 길이 1씩 걸을 때(x = y = t/√2) f = 1.5t², 즉 2차 미분 3 = 고유값이 되는 것을 확인해 보자. 고유값은 6장에서 다시 본다.

---

[← 이전: 2장 경사하강법](03_gradient_descent.md) · [README](../README.md) · [다음: 3장 선형대수 기초 →](05_linear_algebra.md)
