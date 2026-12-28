# A2-1 : AI가 어떻게 학습하는지 수학으로 직접 풀어보기

## 목차

- [프로젝트 개요](#프로젝트-개요)
- [큰 그림: AI는 어떻게 학습하는가](#큰-그림-ai는-어떻게-학습하는가)
- [결과 요약](#결과-요약)
- [핵심 결과와 해석](#핵심-결과와-해석)
- [공부용 문서](#공부용-문서)
- [요구 사항별 코드·결과 위치](#요구-사항별-코드결과-위치)
- [프로젝트 구조](#프로젝트-구조)
- [실행 방법](#실행-방법)

## 프로젝트 개요

이 프로젝트는 AI가 어떻게 학습하고 동작하는지를 개념부터 이해한 뒤, PyTorch·TensorFlow 같은 이미 만들어진 AI 프레임워크를 쓰지 않고 **NumPy만으로** AI 학습의 핵심 함수와 알고리즘을 직접 구현한다.

계산은 NumPy로, 시각화는 Matplotlib과 Seaborn으로 진행한다. 결과 그래프는 `outputs/`에 저장한다.

## 큰 그림: AI는 어떻게 학습하는가

AI 모델의 학습은 아래 과정을 수천, 수만 번 반복하는 것이다.

```mermaid
flowchart LR
    D["데이터 x"] --> F["① 순전파<br/>행렬 곱 + 활성화 함수"]
    F --> P["예측값 ŷ"]
    P --> L["② 손실 계산<br/>얼마나 틀렸나?"]
    L --> B["③ 역전파<br/>누가 얼마나 잘못했나?"]
    B --> U["④ 업데이트<br/>가중치를 조금 고친다"]
    U --> F
```

| 단계 | 하는 일 | 필요한 수학 | 배우는 곳 |
|---|---|---|---|
| ① 순전파 | 입력에 가중치를 곱해 예측을 만든다 | 선형대수 (행렬 곱) | [3장](docs/05_linear_algebra.md), [4장](docs/06_backprop.md) |
| ② 손실 계산 | 예측이 정답과 얼마나 다른지 숫자 하나로 나타낸다 | 확률·통계 (MLE) | [5장](docs/07_probability_loss.md) |
| ③ 역전파 | 각 가중치가 손실에 얼마나 영향을 줬는지 계산한다 | 미적분 (미분, 연쇄 법칙) | [1장](docs/02_calculus.md), [4장](docs/06_backprop.md) |
| ④ 업데이트 | 손실이 줄어드는 방향으로 가중치를 움직인다 | 최적화 (경사하강법) | [2장](docs/03_gradient_descent.md) |

## 결과 요약

과제의 검증 기준과 실제 결과를 정리한다. 자세한 내용은 [공부용 문서](#공부용-문서) 각 장의 "결과와 해석"에 있다.

| 항목 | 기준 | 결과 | 통과 |
|---|---|---|---|
| 수치 미분 f'(3) (f = x²) | 오차 ≤ 1e-4 | 6.0000000000, 오차 3.9e-11 (h = 1e-5) | ✅ |
| Gradient ⟂ 등고선 (x² + y²) | 시각적 확인 | 16개 점, 최대 \|cos\| = 7.1e-12 | ✅ |
| det(A)와 넓이 비율 | 오차 ≤ 1% | 회전, 스케일링, 전단, 일반 행렬(det 3) 모두 오차 0.00% | ✅ |
| Power Iteration vs `np.linalg.eig` | 오차 ≤ 5% | [[4, 1], [1, 3]]: λ = 4.6180 (21회), 오차 2.3e-13 | ✅ |
| SVD 압축 (k = 10, 50, 100) | Figure 비교 | 오차 18.3%, 0.66%, 0% (k = 100은 rank 64로 제한) | ✅ |
| Vanilla GD (x² + y², lr = 0.1, 100회) | 원점 반경 1 이내 (명세: 0.1) | 거리 1.4e-9, 두 기준 모두 통과 | ✅ |
| lr 증가 시 발산 | 그래프 확인 | lr = 0.5는 1회 만에 수렴, lr = 1.0 진동, lr = 1.05 발산 (이론 경계 lr = 1) | ✅ (명세와 차이 설명) |
| Momentum vs Vanilla GD (x² + y²) | 한 Figure에 비교 | Vanilla 1.4e-9, Momentum 2.0e-2 (원형 함수에서는 Vanilla가 유리) | ✅ |
| Momentum vs Vanilla GD (x² + 10y²) | 이점 확인 | lr = 0.01에서 422회 → 153회 (2.8배 빠름), lr = 0.05·0.09에서는 Vanilla가 빠름 | ✅ |
| (추가) GD vs SGD vs Momentum vs Adam vs Newton (선형 회귀) | 비교 | 초과 손실 0.01까지 GD 23,800개, SGD(배치 16) 1,984개 데이터 사용, 걸음 수는 Newton 1, Momentum 52, Adam 63, GD 119 | ✅ |
| (보너스) Adam, Newton | 수렴 속도 비교 | 로젠브록: GD 도달 못 함, Momentum 3458회, Adam 1050회, Newton 5회 | ✅ |
| (추가) 학습률 탐색 | 이론과 비교 | GD 발산 경계가 이론값 2/λmax(0.1, 0.170)와 일치, Adam은 약 0.003 \~ 0.005부터 탐색 끝(3)까지 수렴(탐색 범위 안에서는 발산하지 않음) | ✅ |
| (추가) 옵티마이저 계보 | 직전 방법과 비교 | x²+10y²: GD 209 → Momentum 150 → Nesterov 73걸음 / 로젠브록: AdaGrad·RMSProp 도달 못 함, Adam 1938걸음 | ✅ |
| (추가) 모든 경사하강법, 두 지형 | 각자 최적 lr로 비교 | x²+10y²: Newton 1, AdaGrad 78, GD·Nesterov 81, Momentum 160, Adam 162, RMSProp 수렴 못 함 / 로젠브록: Newton 5, Momentum 647, Nesterov 1573, Adam 5003, GD 5387, AdaGrad·RMSProp 수렴 못 함 | ✅ |
| (추가) 옵티마이저 조합 | 단독과 비교 | 안장점 함수: 순수 Newton은 안장점에 멈춤, Levenberg–Marquardt 5걸음, Adam→Newton 22걸음 / Lookahead: Momentum 141→80, Adam 82→103 | ✅ |
| 역전파 NumPy 검증 | 손계산과 소수점 4자리 일치 | 13개 값 모두 일치, 중심차분 검증 상대 오차 2.0e-11 | ✅ |
| 정규분포·베르누이 시각화 | Figure 비교 | N(2, 0.5)는 분산 0.5로 해석, 곡선 넓이 1.0000 | ✅ |
| Softmax 합 | \|합 − 1\| ≤ 1e-6 | 최대 1.1e-16 ([1000, 1001, 1002] 포함) | ✅ |
| MSE = 정규분포 MLE | 수식 유도 | 유도 + 수치 확인 (두 최솟값 모두 w = 2.055) | ✅ |
| CE = 베르누이/카테고리 MLE | 수식 유도 | 유도 + 수치 확인 (두 최적값 모두 p = 0.70) | ✅ |
| (보너스) 엔트로피, KL, Cross-Entropy | 직접 구현 | 3가지 q에서 모두 CE = H + KL 성립 | ✅ |
| (추가) 실제 프레임워크와 비교 | 같은 입력으로 비교 | 옵티마이저 6종 vs `torch.optim` 경로 차이 0 \~ 8.9e-16, 역전파 vs autograd 차이 0, 파라미터 1만 개 기울기 중심차분 3.48 s vs autograd 221 µs | ✅ |

**과제 명세와 실제 결과가 다른 점** (각 장에서 근거를 설명했다)

- 역전파 예시의 z₂는 0.6072, ∂L/∂z₁의 두 번째 값은 −0.0517이다 (명세: 0.6071, −0.0513).
- x² + y²에서 lr = 0.5는 발산하지 않고 한 걸음 만에 수렴한다. 발산은 lr > 1부터다.
- x² + 10y², lr = 0.05에서는 y 방향이 첫 걸음에 0이 되어 지그재그가 생기지 않는다. 지그재그는 0.05 < lr < 0.1에서 생긴다.
- 64×64 이미지에서 k = 100은 불가능해 rank 64로 제한했다. 또 저장량이 원본보다 작아지는 것은 k ≤ 31일 때뿐이다.

## 핵심 결과와 해석

### 미분: gradient는 등고선에 수직이다

![gradient 화살표](outputs/calculus_gradient_field.png)

- 중심차분으로 구한 f'(3)은 6.0000000000, 해석해와의 오차는 **3.9e-11**이다(기준 1e-4).
- 등고선 위 16개 점에서 gradient와 접선 방향의 cos가 최대 7.1e-12로 사실상 0이다. 즉 gradient는 등고선과 직각이고, 가장 가파른 오르막을 가리킨다. 자세히: [1장](docs/02_calculus.md#결과와-해석)

### 최적화: 학습률이 너무 크면 발산하고, Momentum은 골짜기에서 유리하다

| 학습률에 따른 수렴과 발산 | 타원형 함수 x² + 10y² |
|---|---|
| ![학습률 비교](outputs/optimizer_learning_rates.png) | ![타원형 함수 비교](outputs/optimizer_ellipse.png) |

- x² + y²에서는 매 걸음 좌표에 (1 − 2·lr)이 곱해진다. 그 크기가 1보다 작은 0 < lr < 1에서 수렴하고, lr = 1.05에서는 원점을 넘나들며 멀어진다. 명세의 "lr 0.5 이상에서 발산"과 달리 lr = 0.5는 한 걸음 만에 도착하는 가장 빠른 학습률이다.
- x² + 10y²에서는 가파른 y 방향 때문에 학습률을 크게 올릴 수 없다. lr = 0.01에서 Vanilla GD는 완만한 x 방향으로 기어가 **422회**, Momentum은 같은 방향의 gradient를 쌓아 가속해 **153회** 만에 도착했다.
- Momentum이 항상 빠른 것은 아니다. β = 0.9일 때 둥근 x² + y²나 학습률이 이미 큰 경우에는 관성이 만드는 출렁임 때문에 Vanilla GD가 더 빨랐다. 자세히: [2장](docs/04_optimizers.md#결과와-해석)

### 선형대수: det은 넓이 배율, 고유벡터는 방향이 안 바뀌는 화살표

| 회전 | 스케일링 | 전단 |
|---|---|---|
| ![회전](outputs/linalg_rotation.png) | ![스케일링](outputs/linalg_scaling.png) | ![전단](outputs/linalg_shear.png) |

- 과제의 세 변환은 모두 det = 1이라 넓이가 그대로다. 그래서 det = 3인 행렬을 하나 더 넣어 넓이가 정확히 3배가 되는 것까지 확인했다(오차 0.00%). 자세히: [3장](docs/05_linear_algebra.md#결과와-해석)
- 행렬 [[4, 1], [1, 3]]의 가장 큰 고유값을 Power Iteration으로 21회 만에 4.6180으로 구했고, `np.linalg.eig`와 2.3e-13 차이였다. 멈추는 기준은 벡터의 변화량(1e-6)이다. 고유값 변화를 기준으로 하면 고유벡터가 4번째 자리에서 틀린 채로 멈췄다.

![SVD 압축](outputs/linalg_svd_compression.png)

- SVD로 64×64 사진의 조각 10개만 남겨도 얼굴 윤곽이 보인다(오차 18.3%, 저장량 31.5%). 특이값 앞쪽 몇 개가 압도적으로 커서 에너지의 96.6%가 남기 때문이다. 자세히: [6장](docs/08_eigen_svd.md#결과와-해석)

### 역전파: 손계산과 코드가 4자리까지 같다

- 고정 예제(x = [1, 0], y = 1)에서 손계산과 NumPy의 13개 값이 소수점 4자리까지 모두 일치했다. 예측은 0.6473, ∂L/∂z₂ = ŷ − y = −0.3527이다.
- 역전파 공식을 쓰지 않는 중심차분으로 9개 파라미터의 기울기를 따로 구해도 상대 오차가 2.0e-11이었다. 공식이 맞다는 독립적인 증거다. 유도와 전체 표: [4장](docs/06_backprop.md#결과와-해석)

### 확률: MSE와 Cross-Entropy는 우도를 최대화한 결과다

| 정규분포 PDF | 베르누이 PMF |
|---|---|
| ![정규분포](outputs/prob_normal_pdf.png) | ![베르누이](outputs/prob_bernoulli_pmf.png) |

- 오차가 정규분포라고 가정하고 우도에 −log를 씌우면 제곱 오차만 남는다. 실제로 MSE가 최소인 기울기와 우도가 최대인 기울기가 둘 다 w = 2.055였다.
- 정답이 베르누이 분포라고 가정하면 같은 방법으로 Cross-Entropy가 나온다. 두 최적값 모두 p = 0.70이었다.
- softmax 출력의 합은 [1000, 1001, 1002] 같은 큰 입력에서도 1과 최대 1.1e-16 차이다. 유도: [MSE와 MLE](docs/07_probability_loss.md#mse-최소화--정규분포-가정-하의-mle), [Cross-Entropy와 MLE](docs/07_probability_loss.md#cross-entropy-최소화--베르누이카테고리-분포-가정-하의-mle)

## 공부용 문서

위에서 아래로 읽으면 앞에서 배운 것이 뒤의 재료가 된다. 장마다 끝에 공식과 숫자 예시를 모은 "공식 정리와 손 계산"이 있다(8장 제외).

| 파트 | 무엇을 알 수 있나 | 언제 읽나 |
|---|---|---|
| [큰 그림과 공부 순서](docs/00_overview.md) | 학습 과정 전체, 기호주의와 연결주의, 공부하는 방법 | 맨 처음 |
| [수학 준비](docs/01_math_basics.md) | 함수, 기울기, 벡터, 삼각함수, 내적, 행렬, e와 로그, 손실 함수, 기호 읽는 법 | 수식이 낯설 때 |
| [1장. 미분](docs/02_calculus.md) | 수치 미분, 중심차분이 정확한 이유, gradient가 가장 가파른 방향인 이유 | 수학 준비 다음 |
| [2장. 경사하강법](docs/03_gradient_descent.md) | 학습률, 미니배치, Momentum, 안장점, Hessian | 1장 다음 |
| [2장(이어서). 옵티마이저](docs/04_optimizers.md) | GD \~ Adam·Newton의 수식, 실험 결과, 학습률 고르는 법, 역사 | 알고리즘을 비교할 때 |
| [3장. 선형대수 기초](docs/05_linear_algebra.md) | 행렬 = 공간의 변형, 행렬식, 행렬 곱, 랭크, 역행렬 | 4장을 읽기 전 |
| [4장. 역전파](docs/06_backprop.md) | 퍼셉트론, 활성화 함수, 연쇄 법칙, 야코비안, 단계별 유도 | 1 \~ 3장 다음 |
| [5장. 확률과 손실 함수](docs/07_probability_loss.md) | 적분, 우도와 MLE, MSE·Cross-Entropy의 유도, 손실 함수 고르는 법 | 4장 다음 |
| [6장. 고유값과 SVD](docs/08_eigen_svd.md) | 고유값의 뜻과 쓰임, Power Iteration, SVD | 3장 다음(과제 필수) |
| [7장. 차원의 저주와 딥러닝](docs/09_high_dimensions.md) | 차원이 커지면 생기는 문제와 딥러닝의 핵심 직관 | 과제를 마친 뒤 |
| [8장. 프레임워크 비교](docs/10_frameworks.md) | 직접 만든 코드와 PyTorch·JAX·LAPACK의 차이 | 실제 라이브러리가 궁금할 때 |
| [용어 사전](docs/11_glossary.md) | 주제별 용어 설명 | 모르는 말이 나올 때 |
| [참고 자료](docs/12_references.md) | 책, 논문, 영상 | 더 찾아볼 때 |

## 요구 사항별 코드·결과 위치

각 요구사항을 어느 파일의 어느 함수가 처리하는지, 결과가 어디에 있는지 정리한다. 노트북의 계산 코드는 `src/backprop.py`, `src/probability.py`에도 그대로 있어서 노트북 없이 `.py`만으로도 확인할 수 있다.

| 요구사항 | 코드 (파일 → 함수) | 노트북 위치 | 결과 |
|---|---|---|---|
| 중심차분 수치 미분, f'(3) 오차 ≤ 1e-4 | `src/calculus.py` → `numerical_derivative`, `check_derivative_at_3` | - | 오차 3.9e-11 |
| Gradient 시각화 (등고선 ⟂) | `src/calculus.py` → `numerical_gradient`, `plot_gradient_field` | - | `outputs/calculus_gradient_field.png` |
| 선형 변환과 det, 넓이 비율 오차 ≤ 1% | `src/linear_algebra.py` → `plot_transform`, `check_area_ratio` | - | 오차 0.00% |
| Power Iteration vs `np.linalg.eig` | `src/linear_algebra.py` → `power_iteration`, `verify_with_eig` | - | λ = 4.6180 |
| SVD 압축 (k = 10, 50, 100) | `src/linear_algebra.py` → `svd_compress`, `plot_svd_compression` | - | `outputs/linalg_svd_compression.png` |
| Vanilla GD lr 0.1, 100회, 원점 근처 도달 | `src/optimizer.py` → `experiment_vanilla_bowl(radius=1.0, spec_radius=0.1)` | - | 거리 1.4e-9, 반경 1·0.1 모두 통과 |
| 학습률별 수렴·발산, Momentum 비교 | `src/optimizer.py` → `experiment_learning_rates`, `experiment_momentum_bowl`, `experiment_ellipse` | - | [2장 결과와 해석](docs/04_optimizers.md#결과와-해석) |
| 역전파 고정 예제와 손계산 기록 | `src/backprop.py` → 모듈 docstring(손계산 기록), `X`, `W1`, `B1`, `W2`, `B2`, `Y_TRUE`, `HAND_RESULTS` | `backprop_derivation.ipynb` 2절(유도), 3절(손계산 표) | 중간값 6자리, 결과 4자리 |
| 손계산 vs NumPy 소수 4자리 비교 | `src/backprop.py` → `forward`, `backward`, `compare_with_hand(decimals=4)` | 4절 "손계산과 비교 (소수점 4자리)" | 13개 값 모두 일치 |
| 역전파 중심차분 검증 | `src/backprop.py` → `gradient_check` | 5절 | 상대 오차 2.0e-11 |
| 정규분포 PDF 2종 비교 그림 | `src/probability.py` → `normal_pdf`, `plot_normal_pdfs` | `probability_loss.ipynb` 1절 | `outputs/prob_normal_pdf.png` |
| 베르누이 PMF 2종 비교 그림 | `src/probability.py` → `bernoulli_pmf`, `plot_bernoulli_pmfs` | 2절 | `outputs/prob_bernoulli_pmf.png` |
| softmax 구현, 합 = 1 (허용 오차 1e-6) | `src/probability.py` → `softmax`, `check_softmax_sum(tol=1e-6)` | 3절 | 최대 \|합 − 1\| = 1.1e-16 |
| MSE 최소화 = 정규분포 MLE 유도와 확인 | `src/probability.py` → 모듈 docstring(유도 1), `check_mse_mle` | 4절 | 두 최솟값 모두 w = 2.055 |
| CE 최소화 = 베르누이/카테고리 MLE 유도와 확인 | `src/probability.py` → 모듈 docstring(유도 2, 3), `check_bce_mle`, `check_softmax_ce_grad` | 5절 | p = 0.70, 기울기 차이 6.9e-12 |

## 프로젝트 구조

```
codyssey_A2-1/
├── src/
│   ├── linear_algebra.py        # 행렬 변환 시각화, Power Iteration, SVD 이미지 압축
│   ├── calculus.py              # 중심차분 수치 미분, Gradient 시각화
│   ├── optimizer.py             # GD, SGD, Momentum, Nesterov, AdaGrad, RMSProp, Adam, Newton, 조합, 시각화
│   ├── backprop.py              # 역전파 고정 예제, 손계산 기록, NumPy 4자리 비교, 중심차분 검증
│   ├── probability.py           # 정규·베르누이 분포 그림, softmax 합 검증, MSE·CE와 MLE 확인
│   ├── compare_frameworks.py    # 직접 구현 vs PyTorch·JAX·LAPACK 비교 (8장, 선택 실행)
│   └── plot_style.py            # 공통 그림 설정 (한글 글꼴, outputs/ 저장)
├── notebooks/
│   ├── backprop_derivation.ipynb  # 역전파 수식 유도와 손계산 (계산 코드는 src/backprop.py)
│   └── probability_loss.ipynb     # 분포, softmax, MLE 유도 (계산 코드는 src/probability.py)
├── outputs/                     # 과제 실험 결과 그래프 (PNG)와 수렴 애니메이션 (GIF), 프레임워크 비교 출력 (TXT)
├── docs/
│   ├── 00_overview.md ~ 12_references.md  # 공부용 문서 13개 (위의 "공부용 문서" 표)
│   └── figures/                 # 공부용 문서의 개념 그림과 생성 스크립트 (계보 그림은 make_lineage.py)
├── setup.sh                     # 준비 스크립트 (source ./setup.sh)
├── pyproject.toml               # uv 프로젝트 설정
├── uv.lock
├── requirements.txt             # pip 사용자용 의존성 목록
└── README.md
```

**나눈 기준**: 수학 주제 하나에 파일 하나를 뒀다. `linear_algebra.py`는 행렬(변환, 고유값, SVD), `calculus.py`는 수치 미분, `optimizer.py`는 기울기로 파라미터를 옮기는 규칙과 그 비교 실험을 맡는다. 중심차분은 `calculus.py`에만 두고 `backprop.py`와 `probability.py`가 불러 써서, 유도한 기울기를 다른 방법으로 검산한다. 계산은 `src/`에, 유도와 해석은 노트북에 있다. 공식은 docstring에 적었다. 예: `power_iteration`의 1\~5단계 식, `backprop.py` 첫머리의 손계산과 shape.

> [!NOTE]
> 실제 구조는 `tree -I '.venv|__pycache__|.git|.ipynb_checkpoints' --dirsfirst`로 확인할 수 있다 (macOS: `sudo port install tree`).

## 실행 방법

**1. 환경 준비** (Python 3.12, [uv](https://docs.astral.sh/uv/) 사용)

**한 번에 준비하기 (Mac의 zsh·bash)**: 저장소 맨 위 폴더에서 실행한다.

```bash
source ./setup.sh
```

[setup.sh](setup.sh)는 [CabinMacSetupFile](https://github.com/Rara-rookie/CabinMacSetupFile)을 `~/.cache/codyssey`에 클론하고, 그 안의 `uv.sh`로 [uv](https://docs.astral.sh/uv/)를 활성화한 뒤 `uv sync --locked`로 라이브러리를 설치한다. uv가 없으면 관리자 권한 없이 `~/.local/bin`에 설치한다. Python은 `.python-version`에 적힌 버전을 uv가 받는다. 터미널 설정을 바꾸므로 `bash`가 아니라 `source`로 실행한다. 준비가 끝나면 이 문서의 `uv run ...` 명령을 그대로 쓴다. 새 터미널을 열어 `uv`를 찾지 못하면 같은 명령을 다시 실행한다.

`uv.sh`는 Python 3.12와 그 pip도 준비하고, 현재 터미널에 바탕 화면으로 가는 별칭 `d`를 만든다. 잠시 꺼 둔 `python`·`pip` 별칭은 `source ./setup.sh off`로 되돌린다.

uv가 이미 있으면 아래 명령만 실행해도 된다.

```bash
uv sync
```

**Ubuntu 24.04 LTS (OrbStack 등 리눅스)**: 시스템 패키지와 uv를 먼저 설치하고 `uv sync --locked`를 쓴다. `fonts-nanum`은 그림의 한글(NanumGothic), `libgomp1`은 병렬 계산용이다. Jupyter는 `uv run jupyter lab --no-browser --ip 0.0.0.0`로 띄운다. 선택 비교에서 PyTorch를 받을 때는 `--index https://download.pytorch.org/whl/cpu`를 붙여야 GPU용 패키지를 받지 않는다.

```bash
sudo apt-get update && sudo apt-get install -y git curl ca-certificates fontconfig fonts-nanum libgomp1
```

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh && source ~/.local/bin/env && uv sync --locked
```

**OrbStack으로 자동 시연 (Mac)**: [OrbStack](https://orbstack.dev/download)을 설치하고 앱을 한 번 실행해 두면, 이 폴더에서 아래 한 줄로 Ubuntu 24.04 LTS 머신 `codyssey`를 만들고(처음 한 번), 이 저장소를 머신 안 `~/codyssey/` 아래로 복사해 위의 설치와 시연을 차례로 한다. Mac 쪽 파일은 바꾸지 않고, 끝나면 머신 안 결과 폴더를 Finder로 연다(`~/OrbStack/codyssey/home/<사용자>/codyssey/codyssey_A2-1`). 이 저장소를 만든 Mac에서 설치를 뺀 시연 시간은 약 3.5분이었다(대부분 최적화 그림 약 3분). `--full`은 나머지 실험까지 전체를 다시 만든다. `--serve`를 붙이면 시연 뒤 Jupyter Lab를 띄우고 Mac 브라우저로 `http://localhost:8888`을 연다(끝내려면 Ctrl+C).

```bash
bash scripts/orbstack_demo.sh
```

시연 단계 ([scripts/orbstack_demo.sh](scripts/orbstack_demo.sh)):

1. 미분: 수치 미분과 Gradient
2. 선형대수: 변환, 고유값, SVD
3. 최적화: 경사 하강법 5종
4. 역전파 검증
5. 확률과 손실 함수 검증

uv가 없다면 pip으로도 설치할 수 있다.

```bash
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
```

**2. 모듈 실행** (각 모듈은 실행하면 결과 그래프를 `outputs/`에 저장한다)

```bash
uv run python src/calculus.py
uv run python src/linear_algebra.py
uv run python src/optimizer.py
uv run python src/backprop.py      # 노트북과 같은 역전파 검증을 터미널에서 실행
uv run python src/probability.py   # 노트북과 같은 확률·손실 검증을 터미널에서 실행
```

**3. 노트북 실행**

```bash
uv run jupyter lab
```

VS Code에서 `.ipynb`를 열고 커널로 `.venv/bin/python`을 선택해도 된다.

**4. 공부용 문서의 개념 그림 다시 만들기** (선택)

```bash
uv run python docs/figures/make_figures.py
uv run python docs/figures/make_lineage.py   # 1·5·6장의 계보 그림 3장
```

**5. 실제 프레임워크와 비교** (선택, [8장](docs/10_frameworks.md#8장-실제-프레임워크와-비교-직접-만든-것과-무엇이-다른가))

PyTorch와 JAX는 과제 의존성에 넣지 않았으므로 임시 환경으로 실행한다. 결과는 `outputs/compare_frameworks.txt`에 저장된다.

```bash
uv run --no-project --python 3.12 --with torch --with "numpy<2" --with matplotlib \
    --with jax python src/compare_frameworks.py
uv run python src/compare_frameworks.py   # torch, jax 없이 NumPy 비교만
```

> [!NOTE]
> 재현성을 위해 `src/`의 모든 모듈은 시드 42로 고정한다(`np.random.seed(42)` 또는 `np.random.RandomState(42)`). `docs/figures/`의 개념 그림도 그림마다 고정 시드를 써서, 다시 그려도 같은 그림이 나온다.
