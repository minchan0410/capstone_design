# 3D LIS Communication Mode Search with AI + Greedy

근접장 환경의 Large Intelligent Surface(LIS)에서 3D Rx 위치에 따라 최적의 focusing mode 조합을 빠르게 찾기 위한 프로젝트입니다. 기준 논문인 *Communication Modes With Large Intelligent Surfaces in the Near Field*는 대형 안테나의 near-field focusing 특성을 이용하면 LOS 환경에서도 quasi-orthogonal communication mode를 만들 수 있고, 이를 통해 채널 용량을 높일 수 있음을 보입니다.

이 프로젝트의 목표는 그 communication mode를 3D planar Rx 환경에서 매번 무거운 탐색으로 구하지 않고, AI 모델이 후보 영역을 제안하고 작은 greedy search가 최종 조합을 고르는 방식으로 계산량을 줄이는 것입니다.

## 3D에서 생기는 문제

2D/1D Rx에서는 한 지점에 focusing을 유지했을 때 다음 mode 후보가 되는 null point를 비교적 명확하게 찾을 수 있습니다. 하지만 3D 공간의 2D Rx에서는 null이 하나의 점으로 떨어지지 않고 Rx 평면 위의 폐곡선/폐곡면 형태로 나타납니다. 따라서 다음 focusing 위치를 닫힌 형태의 공식으로 바로 정하기 어렵습니다.

![2D Rx에서 나타나는 closed null curve](docs/assets/null_closed_curve.png)

또한 Rx 위치가 아주 조금만 움직여도 최적 focusing index 조합이 불연속적으로 바뀝니다. 아래 예시는 Rx를 1 cm 간격으로 움직였을 때 선택된 focusing 위치가 크게 튀는 모습을 보여줍니다.

![Rx 이동에 따른 focusing index 불연속 변화](docs/assets/focus_discontinuity.png)

이 때문에 3D에서는 단순 지도학습으로 `x, y, z -> 정답 focusing index`를 외우게 만드는 방식이 잘 맞지 않습니다. 모든 조합을 평가해 정답 데이터셋을 만드는 비용도 크고, 만들어진 label 자체도 작은 위치 변화에 급격히 바뀝니다. 5x5 Rx만 해도 가능한 focusing 조합은 `2^25 - 1 = 33,554,431`개입니다.

## 제안 방법

제안하는 구조는 `AI model + Greedy refinement`입니다. AI가 최종 정답을 직접 찍는 것이 아니라, 어떤 Rx grid index가 유망한지와 몇 개의 mode를 사용할지를 점수로 제안합니다. 이후 greedy search는 AI가 제안한 좁은 후보 영역 안에서만 sum-rate를 다시 계산해 최종 조합을 선택합니다.

![AI model architecture](docs/assets/model_architecture.png)

모델 입력은 Rx 중심 위치 `(x, y, z)` 3개 feature입니다. MLP trunk는 hidden size 512의 fully connected layer 4개로 구성되고, 출력은 두 head로 나뉩니다.

| Head | 출력 의미 |
| --- | --- |
| Mode head | 5x5 Rx grid의 각 index가 focusing 후보로 얼마나 좋은지 나타내는 점수 |
| Count head | 총 몇 개의 focusing mode를 사용할지 나타내는 점수 |

추론 단계에서는 Count head가 예측한 mode 수 `K` 주변의 count 범위만 봅니다. 각 `K`에 대해 Mode 점수 상위 `K`개를 기본 조합으로 만들고, 하위 선택 후보와 상위 미선택 후보를 일부 교체해 작은 후보 집합을 구성합니다. 이 후보들에 대해서만 실제 channel correlation 기반 sum-rate를 계산하고 가장 큰 조합을 선택합니다.

5x5 Rx 기준 전체 탐색은 33,554,431개 조합을 확인해야 하지만, AI+Greedy는 평균 약 71개 후보만 평가합니다. 전체 탐색 영역의 약 0.0002%만 보는 셈입니다.

## Loss 설계

정답 focusing 조합을 미리 만들지 않고, sum-rate 자체를 목적 함수로 사용하는 self-supervised 방식으로 학습합니다.

각 학습 sample에서 물리 모델로 focusing correlation matrix를 만들고, 가능한 mode count `K = 1, 2, ..., 12`에 대해 Mode head의 top-k 선택을 수행합니다. 선택된 조합의 SINR과 sum-rate는 다음 흐름으로 계산합니다.

```text
SINR_i = (SNR / K) / (1 + (SNR / K) * interference_i)
R_K = sum_i log2(1 + SINR_i)
```

Mode loss는 count별 sum-rate로 만든 soft target을 이용해 expected sum-rate를 최대화하도록 둡니다.

```text
w_K = softmax(R_K / T_target)
L_mode = - sum_K w_K * R_K
```

Count loss는 Count head가 높은 sum-rate를 낸 `K`에 더 큰 확률을 주도록 distillation 형태로 설계합니다.

```text
p_K = softmax(count_logits / T_count)
L_count = - sum_K w_K * log(p_K)
```

최종 loss는 sum-rate 최대화, count 분포 학습, 출력 안정화를 함께 반영합니다.

```text
L_total =
  - lambda_rate * expected_sum_rate
  + lambda_count * L_count
  + lambda_sinr * SINR_penalty
  + lambda_l2 * output_l2
```

현재 실험에서는 `lambda_rate = 1.0`, `lambda_count = 1.0`, `lambda_l2 = 0.1`, `lambda_sinr = 0.0`을 사용했습니다.

## 시뮬레이션 조건

| 항목 | 값 |
| --- | --- |
| Carrier frequency | 28 GHz |
| Tx size / resolution | 1 m x 1 m / 100 x 100 |
| Rx size / resolution | 0.05 m x 0.05 m / 5 x 5 |
| Rx search area | x: -0.25~0.25 m, y: -0.25~0.25 m, z: 1.0~1.5 m |
| Rotation | roll/pitch/yaw = 0 |
| Total SNR | 40 dB |
| Train samples | 10,000 |
| Eval samples | 1,000 |
| Optimizer | AdamW |
| Batch size / learning rate | 256 / 0.0002 |

## 시뮬레이션 결과

`3d/eval.csv`의 1,000개 평가 sample과 `3d/model.pt` 체크포인트를 기준으로 재평가했습니다.

| Metric | Greedy reference | AI + Greedy |
| --- | ---: | ---: |
| Average sum-rate | 34.15 b/s/Hz | 33.26 b/s/Hz |
| Average runtime per sample | 57.299 s | 36.709 ms |
| Runtime breakdown | - | AI 0.948 ms + local greedy 35.761 ms |
| Exact focusing match rate | 100% | 49.70% |

AI+Greedy의 평균 sum-rate는 greedy reference의 약 97.4% 수준을 유지했습니다. 수행 시간은 평균 기준으로 약 1,561배 줄었습니다.

![Sum-rate distribution](docs/assets/sum_rate_distribution.png)

아래는 AI+Greedy가 greedy reference와 동일한 focusing index 조합을 찾은 예시입니다.

![Exact focusing match example](docs/assets/exact_match_example.png)

## 실행

```powershell
cd 3d
python run_model.py
```

평가 reference를 새로 만들거나 모델을 다시 학습하려면 아래 순서로 실행합니다.

```powershell
cd 3d
python make_eval_ref.py
python train.py
python run_model.py
```
