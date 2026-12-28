# 참고 자료

모든 파트에서 참고한 책, 논문, 영상, 문서 목록이다.

[← 이전: 용어 사전](11_glossary.md) · [README](../README.md)

- 3Blue1Brown, [Essence of Calculus](https://www.youtube.com/playlist?list=PLZHQObOWTQDMsr9K-rj53DwVRMYO3t5Yr) — 미분, 테일러 전개를 그림으로 이해
- 3Blue1Brown, [Essence of Linear Algebra](https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab) — 행렬 = 공간 변환, 기저와 span, 행렬식, 역행렬과 랭크, 고유벡터. 벡터를 물리학·컴퓨터공학·수학 세 관점으로 보는 설명의 출발점
- 3Blue1Brown, [Neural Networks](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi) — 경사하강법과 역전파
- Gilbert Strang, *Introduction to Linear Algebra* — SVD와 고유값 분해
- Ian Goodfellow et al., [*Deep Learning*](https://www.deeplearningbook.org/) 4장(수치 계산), 5장(MLE), 6장(역전파)
- David E. Rumelhart, Geoffrey E. Hinton, Ronald J. Williams, "Learning representations by back-propagating errors", *Nature* 323 (1986) — 역전파
- Marvin Minsky, Seymour Papert, *Perceptrons* (1969) — 단층 퍼셉트론의 한계 (XOR)
- [Neurosymbolic AI — Why, What, and How](https://arxiv.org/abs/2305.00813) (2023) — 신경-기호 AI 개관
- Sebastian Ruder, [An overview of gradient descent optimization algorithms](https://arxiv.org/abs/1609.04747) (2016) — GD, SGD, Momentum, Adam 등 비교
- Boris T. Polyak, "Some methods of speeding up the convergence of iteration methods" (1964) — Momentum (heavy ball)
- Yurii Nesterov, "A method for solving the convex programming problem with convergence rate O(1/k²)" (1983)
- John Duchi, Elad Hazan, Yoram Singer, ["Adaptive Subgradient Methods for Online Learning and Stochastic Optimization"](https://www.jmlr.org/papers/volume12/duchi11a/duchi11a.pdf), *JMLR* 12, 2121–2159 (2011) — AdaGrad
- Tijmen Tieleman, Geoffrey Hinton, [Lecture 6.5 — RMSProp: Divide the gradient by a running average of its recent magnitude](https://cir.nii.ac.jp/crid/1370017282431050757), Coursera: Neural Networks for Machine Learning (2012) ([슬라이드 PDF](https://www.cs.toronto.edu/~tijmen/csc321/slides/lecture_slides_lec6.pdf), 슬라이드에는 Lecture 6e)
- Diederik P. Kingma, Jimmy Ba, [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980) (arXiv 2014, ICLR 2015)
- Ilya Loshchilov, Frank Hutter, [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101) (ICLR 2019) — AdamW
- Ilya Sutskever et al., [On the importance of initialization and momentum in deep learning](https://proceedings.mlr.press/v28/sutskever13.html) (ICML 2013, [PDF](https://proceedings.mlr.press/v28/sutskever13.pdf)) — 교과서식 Momentum, Nesterov
- [PyTorch `torch.optim` 문서](https://pytorch.org/docs/stable/optim.html) — SGD, Adam, AdamW 등의 실제 업데이트 식과 기본값
- [PyTorch Autograd mechanics](https://pytorch.org/docs/stable/notes/autograd.html), [JAX Automatic differentiation](https://docs.jax.dev/en/latest/automatic-differentiation.html) — 자동 미분
- [LAPACK Users' Guide](https://www.netlib.org/lapack/lug/) — `np.linalg.eig`, `eigh`, `svd`, `det`이 부르는 라이브러리
- Nathan Halko, Per-Gunnar Martinsson, Joel A. Tropp, [Finding structure with randomness](https://arxiv.org/abs/0909.4061) (2011) — 무작위 SVD (`svd_lowrank`, `TruncatedSVD`)
- Yann Dauphin et al., [Identifying and attacking the saddle point problem in high-dimensional non-convex optimization](https://arxiv.org/abs/1406.2572) (2014) — 고차원에서는 지역 최솟값보다 안장점이 문제
- Nitish Shirish Keskar, Richard Socher, [Improving Generalization Performance by Switching from Adam to SGD](https://arxiv.org/abs/1712.07628) (2017) — SWATS
- Liangchen Luo et al., [Adaptive Gradient Methods with Dynamic Bound of Learning Rate](https://arxiv.org/abs/1902.09843) (ICLR 2019) — AdaBound
- Michael R. Zhang et al., [Lookahead Optimizer: k steps forward, 1 step back](https://arxiv.org/abs/1907.08610) (NeurIPS 2019)
- Pavel Izmailov et al., [Averaging Weights Leads to Wider Optima and Better Generalization](https://arxiv.org/abs/1803.05407) (UAI 2018) — SWA
- Keller Jordan et al., [Muon: An optimizer for the hidden layers of neural networks](https://github.com/KellerJordan/Muon) (2024)
- [Levenberg–Marquardt algorithm](https://en.wikipedia.org/wiki/Levenberg%E2%80%93Marquardt_algorithm) (Wikipedia)
- Richard Bellman, *Dynamic Programming* (Princeton University Press, 1957) — "차원의 저주"라는 이름
- Ian Goodfellow et al., [*Deep Learning*](https://www.deeplearningbook.org/) 5.11절 — 차원의 저주, 국소 일관성, 다양체 학습
- Guido Montúfar et al., [On the Number of Linear Regions of Deep Neural Networks](https://arxiv.org/abs/1402.1869) (NeurIPS 2014) — 깊이에 따라 직선 조각 수가 늘어남
- Matthew D. Zeiler, Rob Fergus, [Visualizing and Understanding Convolutional Networks](https://arxiv.org/abs/1311.2901) (ECCV 2014) — 층마다 엣지 → 모양 → 물체 피처를 배우는 모습

계보 절(1·5·6장)과 L-BFGS에서 추가로 참고한 문헌. "원문 확인"은 원문 텍스트에서 인용문을 직접 확인했다는 뜻이고, "원문 확인 못 함"은 서지 정보와 연도만 2차 자료로 확인했다는 뜻이다.

- Atılım Güneş Baydin, Barak A. Pearlmutter, Alexey Andreyevich Radul, Jeffrey Mark Siskind, [Automatic Differentiation in Machine Learning: a Survey](https://arxiv.org/abs/1502.05767), *JMLR* 18(153), 1–43 (2018) — 기울기 계산법 네 갈래, 수치 미분의 두 오차, 자동 미분과 역전파의 역사 (원문 확인)
- R. E. Wengert, "A simple automatic derivative evaluation program", *Communications of the ACM* 7(8) (1964) — forward mode 자동 미분 (원문 확인 못 함)
- Seppo Linnainmaa (1970 석사 논문, 1976 *BIT*), Bert Speelpenning (1980 박사 논문) — reverse mode 자동 미분 (원문 확인 못 함)
- Dong C. Liu, Jorge Nocedal, ["On the Limited Memory BFGS Method for Large Scale Optimization"](https://users.iems.northwestern.edu/~nocedal/PDFfiles/limited-memory.pdf), *Mathematical Programming* 45, 503–528 (1989) — L-BFGS (원문 확인)
- R. A. Fisher, ["On the Mathematical Foundations of Theoretical Statistics"](https://doi.org/10.1098/rsta.1922.0009), *Phil. Trans. R. Soc. A* 222, 309–368 (1922) — 최대우도법 (원문 확인)
- C. E. Shannon, ["A Mathematical Theory of Communication"](https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf), *Bell System Technical Journal* 27, 379–423, 623–656 (1948) — 엔트로피 (원문 확인)
- A.-M. Legendre (1805), C. F. Gauss (1809) — 최소제곱법과 정규분포 (원문 확인 못 함)
- Joseph Berkson, "Application of the Logistic Function to Bio-Assay", *JASA* 39 (1944) — logit (원문 확인 못 함)
- S. Kullback, R. A. Leibler, ["On Information and Sufficiency"](https://doi.org/10.1214/aoms/1177729694), *Ann. Math. Statist.* 22(1), 79–86 (1951) — KL 발산 (원문 확인 못 함)
- Peter J. Huber, ["Robust Estimation of a Location Parameter"](https://doi.org/10.1214/aoms/1177703732), *Ann. Math. Statist.* 35(1), 73–101 (1964) — Huber 손실 (원문 확인 못 함)
- R. von Mises, H. Pollaczek-Geiringer, "Praktische Verfahren der Gleichungsauflösung", *ZAMM* 9, 152–164 (1929) — Power Iteration (원문 확인 못 함)
- Cornelius Lanczos, "An iteration method for the solution of the eigenvalue problem of linear differential and integral operators", *J. Res. Natl. Bur. Stand.* 45(4), 255–282 (1950) (원문 확인 못 함)
- J. G. F. Francis, ["The QR Transformation, I"](https://doi.org/10.1093/comjnl/4.3.265), *The Computer Journal* 4(3), 265–271 (1961); V. N. Kublanovskaya (1961) — QR 알고리즘 (원문 확인 못 함)
- Carl Eckart, Gale Young, "The approximation of one matrix by another of lower rank", *Psychometrika* 1 (1936) — 최적 저랭크 근사 (원문 확인 못 함)
- Gene Golub, William Kahan, ["Calculating the Singular Values and Pseudo-Inverse of a Matrix"](https://doi.org/10.1137/0702016), *SIAM J. Numer. Anal. Ser. B* 2 (1965); Golub, Reinsch (1970) — SVD 계산법 (원문 확인 못 함)
- Sergey Brin, Lawrence Page, "The Anatomy of a Large-Scale Hypertextual Web Search Engine", *Computer Networks and ISDN Systems* 30, 107–117 (1998) — PageRank (원문 확인: *Computer Networks* 56 (2012) 재수록본)

---

[← 이전: 용어 사전](11_glossary.md) · [README](../README.md)
