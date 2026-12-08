# PI-GRPO: Privileged Information으로 GRPO의 Credit Assignment 개선

서강대학교 강화학습개론 기말 프로젝트 (2026-2)

critic이 없는 GRPO는 그룹 평균 보상을 baseline으로 쓰기 때문에, 그룹 구성원마다 카드와 상대가 다르면 운에 의한 변동이 advantage에 그대로 남는다. 이 프로젝트는 학습 중 시뮬레이터에서만 얻을 수 있는 **Privileged Information (PI: 모든 카드, 상대 정책)** 을 정책 입력이 아니라 **advantage 계산에만** 사용해 이 변동을 줄이는 PI-GRPO를 제안한다.

- **SS-GRPO** (Shared-Seed): 그룹의 매치가 같은 상대, 같은 카드 순서, 같은 좌석을 공유한다.
- **CV-GRPO** (Control-Variate, 제안 방법): 핸드마다 카드 운(chance luck)과 상대 행동 운(opponent-action luck)을 PI로 계산해 보상에서 뺀다. luck 항의 기댓값이 0이므로 gradient의 기댓값은 바뀌지 않는다.

발표 자료: [report/PI-GRPO_report.pdf](report/PI-GRPO_report.pdf)

## 주요 결과

숨겨진 상대 유형과 20핸드 매치를 치는 Heads-up Limit Hold'em, 상호작용 300만 회, seed 10개. 상호작용 1회는 학습자가 행동을 한 번 고르는 것(환경 step 1회)이다.

| 방법 | 최종 (학습 상대) | 최종 (held-out 상대) | 1.8칩/핸드 도달 상호작용 수 |
|---|---|---|---|
| GRPO | 1.93 | 0.59 | 158만 |
| SS-GRPO | 1.97 | 0.77 | 128만 |
| **CV-GRPO** | **2.19** | **0.87** | **101만 (−36%)** |
| **SS+CV-GRPO** | **2.33** | **0.93** | **70만 (−55%)** |

GRPO 대비 차이 (같은 seed끼리 짝지은 평균 ± 95% 신뢰구간, 칩/핸드):

| 방법 | 최종 (학습 상대) | 최종 (held-out) |
|---|---|---|
| CV-GRPO | +0.26 ± 0.09 | +0.28 ± 0.09 |
| SS+CV-GRPO | +0.40 ± 0.12 | +0.34 ± 0.06 |
| Oracle guiding (PI를 정책 입력으로) | −0.04 ± 0.15 | +0.03 ± 0.14 |

![학습 곡선](figures/match_v2main.png)

- 축소형 포커인 Leduc Hold'em에서 정확한 policy gradient와 비교한 결과, 운 보정은 **편향 없이 gradient 오차를 1.7–13배 줄였다** ([figures/leduc_luck_grad.png](figures/leduc_luck_grad.png)).
- 상대 정책을 모를 때는 틀린 상대 모델이 편향을 만든다. 이 경우 카드 운만 빼거나(chance only), 근사 모델에 자기 보정(calibrated)을 함께 쓰는 것이 안전했다.
- 한계: 승률 계산 때문에 상호작용당 계산 시간이 약 4.5배 늘어, 1.8칩 도달까지의 계산 시간은 GRPO의 약 2.8배다. 상호작용 한 번이 비싼 환경에 적합하다.

| CV-GRPO의 운 보정 예시 | 학습된 정책의 상대 적응 |
|---|---|
| ![hand replay](figures/hand_replay.gif) | ![adaptation](figures/adaptation.gif) |

## 설치

Python 3.11, macOS (Apple M5)에서 테스트했다. GPU는 필요 없다.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -q          # 14 passed
```

`open_spiel`은 OpenSpiel과 규칙·보상이 일치하는지 확인하는 테스트(`tests/test_*openspiel*.py`, `tests/test_evaluate.py`)에만 쓴다.

## 학습된 모델 다운로드

보고서의 모든 학습된 정책(PyTorch `state_dict`, 각 약 200KB)은 저장소에 포함되어 있다. 경로는 `results/<실험>/<방법>_s<seed>/policy.pt`이고, 같은 폴더의 `config.json`에 학습 설정, `log.csv`에 학습 로그가 있다.

| 모델 | 다운로드 |
|---|---|
| CV-GRPO (제안 방법, 브라우저 대전 기본값) | [B_s8/policy.pt](https://github.com/jhwoo582/PI_GRPO/raw/main/results/match_v2main/B_s8/policy.pt) |
| SS+CV-GRPO (최고 성능) | [AB_s3/policy.pt](https://github.com/jhwoo582/PI_GRPO/raw/main/results/match_v2main/AB_s3/policy.pt) |
| 주요 결과 전체 (15개 방법 × seed 10) | [results/match_v2main/](https://github.com/jhwoo582/PI_GRPO/tree/main/results/match_v2main) |
| 엔트로피 실험 | [results/match_v2ent/](https://github.com/jhwoo582/PI_GRPO/tree/main/results/match_v2ent) |
| Leduc 실험 (tabular 정책) | [results/leduc_ckpt/](https://github.com/jhwoo582/PI_GRPO/tree/main/results/leduc_ckpt) |
| 저장소 전체 (zip) | [main.zip](https://github.com/jhwoo582/PI_GRPO/archive/refs/heads/main.zip) |

폴더 이름의 방법 코드는 아래 [방법 이름 대응](#방법-이름-대응) 표를 참고한다.

```python
from holdem.match import load_policy
policy = load_policy("results/match_v2main/B_s8/policy.pt")
```

## 학습된 모델로 바로 해 보기

```bash
# 브라우저에서 학습된 봇과 대전 (http://localhost:8765)
python scripts/play_server.py --policy results/match_v2main/B_s0/policy.pt

# 학습된 정책의 핸드 몇 개와 핸드별 luck 항 출력
python scripts/replay.py --policy results/match_v2main/B_s0/policy.pt --opponent trapper --hands 3
```

봇은 학습 때와 같은 정보(자기 카드, 보드, 베팅, 이번 매치에서 관찰한 상대 통계)만 보고, 상대의 카드는 보지 않는다.

## 실험 재현

실행 시간은 학습 로그 기준 run 하나(상호작용 300만 회)에 GRPO 약 1.5분, CV-GRPO 약 6분이다 (Apple M5). `sweep_match.py`는 여러 run을 병렬로 실행하며(`--jobs`, 기본 8), `--` 뒤의 인자는 `train_match.py`로 전달된다.

### 1. 주요 비교 (결과 1–5)

```bash
python scripts/sweep_match.py --methods grpo,A,B,AB,B_cards,opp,pi_input,grpo_episode \
    --seeds 0-9 --tag v2main -- --pool v2 --eval_every 250000 --eval_matches 100

python scripts/plot_match.py --tag v2main                       # 학습 곡선 → figures/
python scripts/analyze_match.py --tag v2main --horizon 3e6 --target 1.8             # GRPO 대비
python scripts/analyze_match.py --tag v2main --horizon 3e6 --target 1.8 --ref A     # SS-GRPO 대비
python scripts/analyze_match.py --tag v2main --horizon 3e6 --target 1.8 --col heldout
```

### 2. 그룹 크기 G (결과 6)

```bash
for G in 2 8; do
  python scripts/sweep_match.py --methods A,B --seeds 0-9 --tag v2main --label G$G -- \
      --pool v2 --eval_every 250000 --eval_matches 100 --group_size $G
done
```

### 3. 엔트로피 계수 β (결과 7)

```bash
python scripts/sweep_match.py --methods grpo,B --seeds 0-2 --tag v2ent --label e05 -- \
    --pool v2 --eval_every 250000 --eval_matches 100 --ent_coef 0.05
python scripts/sweep_match.py --methods grpo,B --seeds 0-2 --tag v2ent --label anneal -- \
    --pool v2 --eval_every 250000 --eval_matches 100 --ent_coef 0.05 --ent_coef_end 0.005
```

### 4. 불완전한 PI (결과 10)

```bash
python scripts/sweep_match.py --methods B_cal,B_avg,B_avg_cal --seeds 0-9 --tag v2main -- \
    --pool v2 --eval_every 250000 --eval_matches 100
```

### 5. Leduc Hold'em gradient 오차 (결과 8–9)

```bash
# 학습 단계별 tabular 정책 (10만, 100만 상호작용)
for opp in calling_station rock maniac; do
  for b in 100000 1000000; do
    python scripts/train.py --method grpo --policy tabular --opponent $opp --budget $b \
        --eval_every $b --out results/leduc_ckpt --name ${opp}_$b
  done
done
python scripts/leduc_luck_grad.py --batches 300                                  # 결과 8
python scripts/plot_leduc_grad.py                                                # → figures/leduc_luck_grad.png
python scripts/leduc_luck_grad.py --batches 200 --out figures/leduc_luck_grad_robust.json  # 결과 9
```

### 6. 그림 (운 보정 예시, 상대 적응)

```bash
python scripts/visualize_hand.py --policy results/match_main/B_s0/policy.pt --opponent calling_station
python scripts/adaptation_probe.py --runs results/match_v2main --method B --seeds 0-9
python scripts/adaptation_gif.py --method B --label CV-GRPO
```

## 방법 이름 대응

| 보고서 | 코드 (`--method`) | 그룹이 공유하는 것 | 보상에서 빼는 것 |
|---|---|---|---|
| GRPO | `grpo` | 없음 | 없음 |
| GRPO (episode return) | `grpo_episode` | 없음 | 없음 (credit = 매치 총합) |
| GRPO (same opponent) | `opp` | 상대 | 없음 |
| SS-GRPO | `A` | 상대, 카드, 좌석 | 없음 |
| CV-GRPO (chance only) | `B_cards` | 상대 | 카드 운 |
| **CV-GRPO** | `B` | 상대 | 카드 운 + 상대 행동 운 |
| SS+CV-GRPO | `AB` | 상대, 카드, 좌석 | 카드 운 + 상대 행동 운 |
| Oracle guiding | `pi_input` | 없음 | 없음 (PI를 정책 입력으로 주고 학습 중 제거) |
| CV-GRPO (calibrated) | `B_cal` | 상대 | 두 운 × 자기 보정 계수 |
| CV-GRPO (wrong model) | `B_avg` | 상대 | 두 운 (상대 모델 = 학습 상대 평균) |
| CV-GRPO (wrong, calibrated) | `B_avg_cal` | 상대 | 위 + 자기 보정 |

## 저장소 구조

```
holdem/      Heads-up Limit Hold'em 규칙(game.py), 매치·상대 유형·luck·advantage(match.py), 정책과 PPO-clip 업데이트(rl.py)
leduc/       Leduc Hold'em 규칙, 상대, 정확한 policy gradient 계산(exact_grad.py)
scripts/     학습, sweep, 분석, 그림, 브라우저 대전 서버
tests/       pytest (규칙, luck 항 평균 0, OpenSpiel 교차 검증 등)
web/         브라우저 대전 화면
opponents/   Leduc CFR+ 상대 테이블
results/     학습 로그(log.csv), 설정(config.json), 학습된 정책(policy.pt), 요약(*.txt)
  match_v2main/   보고서의 주요 결과 (현재 상대 유형 v2)
  match_v2ent/    엔트로피 실험
  match_main/     첫 상대 유형(v1) 결과 (상대 유형 재설계 근거, 운 보정 예시 핸드)
  leduc_ckpt/     Leduc 실험의 tabular 정책
figures/     보고서 그림
report/      발표 자료 (PDF, PPTX)
```

## 참고문헌

- Shao et al. (2024). DeepSeekMath (GRPO).
- Burch et al. (2018). AIVAT: A new variance reduction technique for agent evaluation in imperfect information games.
- Schulman et al. (2017). Proximal policy optimization algorithms.
- Southey et al. (2005). Bayes' bluff: Opponent modelling in poker (Leduc Hold'em).
- Lanctot et al. (2019). OpenSpiel.

전체 목록은 발표 자료 부록 A3에 있다.
