# 마케팅 이메일을 고객마다 다르게 보낼 가치가 있을까?

**발송은 효과가 있었지만, 이 개인화 방식의 추가 이득은 불확실했다.** Hillstrom의 3군 무작위 실험에서 학습 표본으로 고른 고정 전략은 미발송 대비 대상 고객당 2주 매출을 0.703달러 높였다. 그 위에 개인화를 적용한 추가 매출은 고객당 0.042달러로 추정했다.

[실행 결과가 포함된 영문 노트북](research.ipynb) · [정책별 추정치](results/policies.csv) · [정책 간 차이](results/contrasts.csv) · [데이터](https://www.kaggle.com/datasets/bofulee/kevin-hillstrom-minethatdata-e-mailanalytics)

![고객당 추정 매출과 주요 비교 세 가지의 95% 신뢰구간](results/comparison.png)

## 어떤 결정을 바꿀 수 있을까?

이 실험에서 메일 한 종류를 보낸다면 학습 고객의 평균 매출이 가장 높았던 남성 상품 광고를 선택한다. 남성·여성은 광고에 등장하는 상품군을 가리킨다. 모든 고객에게 같은 소재를 보내는 전략보다 개인화가 낫다고 판단하려면 추가 검증이 필요하다.

| 평가 고객 32,000명에서의 비교 | 고객당 2주 매출 차이(USD) | 95% 신뢰구간 |
|---|---:|---:|
| 개인화 − 학습에서 선택한 고정 전략 | +0.042 | −0.157 ~ +0.241 |
| 개인화 − 미발송 | +0.745 | +0.313 ~ +1.177 |
| 고정 전략 − 미발송 | +0.703 | +0.274 ~ +1.132 |

첫 행이 주 비교다. 같은 고객에 대한 두 전략의 추정 기여도를 뺀 후 표준오차를 계산했다. 개인화와 고정 전략의 차이를 역확률 가중법으로 다시 추정해도 +0.050달러(−0.149 ~ +0.249)였다. 표본이 허용하는 범위에는 손실도 이득도 포함된다.

## 실험 설계

1. 실험에서는 64,000명을 미발송, 남성 상품, 여성 상품 메일에 각 1/3 확률로 배정했다. 결과는 발송 후 2주 지출액이다. [전체 표본 집계](results/arms.csv)는 각 무작위 집단의 관측 평균을 보여 준다. 위 표는 별도의 평가 표본에서 얻은 정책 간 차이다.
2. 난수 시드 20261230으로 고객을 학습과 평가에 절반씩 나눴다. 이전 구매 시점·금액·상품군, 지역 유형, 신규 여부, 채널만 입력으로 사용했다. 캠페인 후 방문·전환·매출을 타기팅 입력에서 제외했다.
3. 각 실험군별로 구매 확률은 로지스틱 회귀, 구매 시 금액은 감마 회귀로 추정하고 두 예측값을 곱했다. 고정 전략은 학습 표본에서 평균 매출이 가장 높은 행동을, 개인화 전략은 고객별 예측 매출이 가장 높은 행동을 고른다. 두 정책 모두 미발송을 선택할 수 있다.
4. 이중강건 추정은 정책이 선택한 행동의 예측값을 출발점으로 삼는다. 실제 배정이 그 행동과 같을 때만 관측 매출과 예측값의 차이를 배정 확률로 나눠 보정한다. 고객별 기여도의 평균으로 전략 가치를 추정한다. 구간은 해당 학습 결과를 고정한 채 평가 고객들이 독립이라는 가정에서 구한 개별 95% 정규근사 구간이다.

## 민감도와 한계

개인화 전략도 99.53%에 메일을 보냈다. 주된 차이는 소재 선택이다. [메일당 비용을 0.01·0.05·0.10·0.25달러로 가정한 분석](results/sensitivity.csv)에서도 주 비교의 신뢰구간은 모두 0을 포함했다. 마진이나 장기 수신 거부 영향이 없어 실제 순이익을 추정할 수는 없다.

구매가 드물고 단일 학습 분할을 사용했다. 2008년 캠페인의 추정치를 현재 고객에게 그대로 적용하기 어렵다. 다음 실험에서는 독립적인 신규 표본에 고정 전략과 개인화 전략을 무작위 배정하고 기여이익과 수신 거부율을 함께 측정하는 것이 좋다.

## 재현 방법

2026년 12월 30일에 [이 노트북](research.ipynb)의 저장된 출력을 지우고 Kaggle CPU 환경에서 Hillstrom v1을 연결해 처음부터 실행했다. 고정 전략 대비 개인화의 추가 매출은 고객당 +0.0421달러, 95% 신뢰구간은 −0.1566~+0.2408달러로 로컬 결과와 소수점 넷째 자리까지 일치했다.

[이 저장소](https://github.com/sunlee334/kaggle-hillstrom-email-policy) 루트에서 Python 3.12와 curl을 사용한다.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q -W error
python reproduce.py
python build_notebook.py
```

- [inputs.py](inputs.py)는 Kaggle `bofulee/kevin-hillstrom-minethatdata-e-mailanalytics` v1 공개 ZIP에서 필요한 파일만 읽고 각 파일의 SHA-256을 검증한다. 직접 내려받은 원본 ZIP도 `data/raw.zip`에 둘 수 있다. 원본과 개인 단위 자료는 Git에 포함하지 않는다.
- [study.py](study.py)가 분석 로직과 비교를 정의한다. [reproduce.py](reproduce.py)는 집계 CSV와 그림을 다시 만들고 [build_notebook.py](build_notebook.py)는 분석 코드와 해설을 한 파일에 넣어 처음부터 실행한다. 다른 운영체제와 수치 라이브러리에서는 마지막 자릿수가 달라질 수 있다.
- Kaggle에서는 원본 데이터셋을 **Add Input**으로 연결하고 [research.ipynb](research.ipynb)를 가져와 **Run All**로 실행하면 된다. 네트워크나 GPU가 필요하지 않다.

## 출처

Kevin Hillstrom, [MineThatData E-Mail Analytics and Data Mining Challenge](https://blog.minethatdata.com/2008/03/), 2008. [Kaggle 사본](https://www.kaggle.com/datasets/bofulee/kevin-hillstrom-minethatdata-e-mailanalytics)은 bofulee가 제공했다. [원저자의 분석](https://blog.minethatdata.com/2008/05/best-answer-e-mail-analytics-challenge.html)은 실험 배경을 설명한다.
