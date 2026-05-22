# CFG-CFM 実装・実験計画書

## 過去文脈で条件づけた現在全身骨格グラフのFlow Matching尤度推定

以下では、現在の本命案を **Causal Frame-wise Graph Conditional Flow Matching** と呼びます。略称は仮に **CFG-CFM** とします。
**過去の全身骨格系列を条件として、現在フレームの全身骨格グラフ全体の条件付き尤度をFlow Matchingで評価する。**

最終的な異常スコアは

\[
S_t = - \log p_\theta(Y_t \mid X_{t-L:t-1})
\]

です。

ここで、

\[
X_{t-L:t-1}
\]

は過去 \(L\) フレームの全身骨格系列、

\[
Y_t
\]

は現在フレームの全身骨格です。

STG-NFは、人物pose sequenceを時空間グラフとして扱い、Normalizing Flowでpose分布をGaussian分布へ写像して尤度を出す先行研究です。STG-NFでは、AlphaPose、YOLOX、PoseFlowを用いた骨格抽出・追跡、固定長pose segment、pose graphへのNormalizing Flow適用が使われています。

また、MSG-FlowはVQ-VAEによるmotion primitive、autoregressive Transformer、conditional NFを組み合わせています。

したがって、あなたの主張は **motion primitive化** でも **単なるST-GCN化** でもなく、

> **過去文脈で条件づけた現在全身骨格グラフのFlow Matching尤度推定**

に置くのが最も安全です。

---

# 0. 研究アーキテクチャ

\[
p(Y_t \mid X_{t-L:t-1})
\]

を直接モデル化します。

つまり、

```text
過去の全身骨格の流れから見て、
現在の全身骨格がどれくらい自然か
```

を評価します。

---

## 0.2 修正後のアーキテクチャ名

候補名は以下です。

```text
Causal Frame-wise Graph Conditional Flow Matching
CFG-CFM
```

または論文タイトル風には、

```text
Spatio-Temporal Graph Conditional Flow Matching for Skeleton-Based Video Anomaly Detection
```

がよいです。

---

## 0.3 モデルの中心式

本研究の中心式はこれです。

\[
S_{p,t}
=
-\frac{1}{2J}
\log p_\theta(Y_{p,t} \mid X_{p,t-L:t-1})
\]

ここで、

```text
p: person track id
t: target frame
J: number of joints
X_{p,t-L:t-1}: 過去Lフレームの骨格系列
Y_{p,t}: 現在フレームの全身骨格
```

です。

COCO 17関節なら、

\[
Y_{p,t} \in \mathbb{R}^{17 \times 2}
\]

なので、Flowの対象次元は34次元です。

これは重要です。

全24フレーム全体をFlow対象にすると、

\[
24 \times 17 \times 2 = 816
\]

次元になります。

CNF尤度計算ではdivergenceが必要なので、816次元はかなり重いです。

一方、現在フレームだけをFlow対象にすれば34次元です。

過去情報は条件 \(h_t\) として入れるので、時間文脈は使えます。

---

# 1. 全体像

## 1.1 入力と出力

入力は、人物trackごとの骨格系列です。

```text
raw input:
  P_{p,t,j} = (u_{p,t,j}, v_{p,t,j})
  q_{p,t,j}

where:
  p: person track
  t: frame
  j: joint
  u, v: pixel coordinates
  q: keypoint confidence
```

モデルへの入力は、

```text
past skeleton:
  X_{t-L:t-1} ∈ R^{L × J × C}

target skeleton:
  Y_t ∈ R^{J × 2}
```

です。

推奨設定は、

```text
L = 24
J = 17
C = 6
```

です。

過去入力のチャンネルは、

```text
x
y
dx
dy
confidence
valid_mask
```

です。

target \(Y_t\) は、現在フレームの正規化済み全身骨格座標です。

---

## 1.2 全体アーキテクチャ

```text
過去Lフレームの全身骨格
X_{t-L:t-1}
        │
        ▼
Causal Spatio-Temporal Graph Encoder
        │
        ▼
過去文脈 h_t
        │
        ▼
現在フレームのnoisy skeleton graph
Y_λ = (1-λ)Z + λY_t
        │
        ▼
Graph Vector Field
v_θ(Y_λ, λ, h_t)
        │
        ▼
Flow Matching学習
        │
        ▼
推論時:
CNFとして log p_θ(Y_t | X_{t-L:t-1}) を計算
        │
        ▼
異常スコア
S_t = - log likelihood
```

---

# 2. 実装で絶対に守るべき原則

このモデルで実装ミスが起きやすい点は以下です。

```text
1. target frameを正規化基準に使わない
2. future frameをcontext encoderに入れない
3. target frameをcondition側に混ぜない
4. Flow Matchingの学習損失とCNF likelihoodを混同しない
5. likelihood計算時に torch.no_grad() を使わない
6. Flow対象を長いwindow全体にして高次元化しない
7. BatchNormやDropoutをFlow vector field内に入れない
8. target座標をclipして異常の大きさを潰さない
9. confidenceが低いposeを通常poseと同じ重みで評価しない
10. test dataでnormalizationやcalibrationの統計量を計算しない
```

特に重要なのは、**Flow vector field内にBatchNormを入れない**ことです。

CNFの尤度計算では、入力 \(Y_\lambda\) に対するベクトル場

\[
v_\theta(Y_\lambda,\lambda,h_t)
\]

が、各サンプルごとに決まる必要があります。

BatchNormを入れると、同じ入力でもbatch内の他サンプルに依存して出力が変わるため、密度モデルとして扱いにくくなります。

したがって、Flow field側では、

```text
使ってよい:
  LayerNorm
  RMSNorm
  SiLU
  Tanh
  residual connection

避ける:
  BatchNorm
  Dropout
  hard kNN
  non-differentiable graph construction
```

です。

---

# 3. データ形式

## 3.1 保存形式

pose extraction後は、track単位で以下の形式に統一します。

```text
video_id
track_id
frame_idx: [T]
xy:        [T, J, 2]
conf:      [T, J]
image_width
image_height
```

COCO 17関節の場合、関節順は必ず固定します。

```text
0  nose
1  left_eye
2  right_eye
3  left_ear
4  right_ear
5  left_shoulder
6  right_shoulder
7  left_elbow
8  right_elbow
9  left_wrist
10 right_wrist
11 left_hip
12 right_hip
13 left_knee
14 right_knee
15 left_ankle
16 right_ankle
```

これは最初に必ず可視化してください。

関節順のミスは、モデルの性能以前に研究全体を壊します。

---

## 3.2 グラフ構造

COCO 17関節の基本骨格edgeは以下です。

```text
head:
  nose-left_eye
  nose-right_eye
  left_eye-left_ear
  right_eye-right_ear

upper body:
  left_shoulder-right_shoulder
  left_shoulder-left_elbow
  left_elbow-left_wrist
  right_shoulder-right_elbow
  right_elbow-right_wrist

torso:
  left_shoulder-left_hip
  right_shoulder-right_hip
  left_hip-right_hip

lower body:
  left_hip-left_knee
  left_knee-left_ankle
  right_hip-right_knee
  right_knee-right_ankle

optional:
  nose-left_shoulder
  nose-right_shoulder
```

実装では、無向グラフとして扱います。

\[
A = A^\top
\]

にし、self-loopを追加します。

\[
\tilde{A} = A + I
\]

正規化は、

\[
\hat{A}
=
D^{-\frac12}
\tilde{A}
D^{-\frac12}
\]

を使います。

最初は固定隣接行列で十分です。

learnable adjacencyやattention edgeは後のablationに回します。

---

# 4. 正規化設計

ここが最重要です。

## 4.1 なぜSTG-NF風segment z-scoreをdefaultにしないか

STG-NFでは、pose segmentを固定長に切り出したあと、zero mean / unit varianceに正規化しています。

これはSTG-NF再現には必要ですが、今回のCFG-CFMのdefaultにはしない方がよいです。

理由は、segment単位の平均・分散を使うと、

```text
急に走る
転倒で身体が沈む
大きく腕を振る
異常に速く移動する
```

といった異常情報が正規化で弱まる可能性があるからです。

CFG-CFMでは、target frame \(t\) を評価するとき、**過去フレームだけ**から正規化基準を作ります。

---

## 4.2 target-specific past-reference normalization

target frameを \(t\) とします。

正規化基準は、以下だけから作ります。

```text
使ってよい:
  frame t-L, ..., t-1

使ってはいけない:
  frame t
  frame t+1以降
```

つまり、現在フレームの姿勢や異常動作は、正規化基準に混ぜません。

---

## 4.3 各フレームの人物中心

各フレーム \(\tau\) について、人物中心 \(\rho_\tau\) を計算します。

優先順位は以下です。

```text
1. left_hip と right_hip が信頼できる場合:
   rho_tau = (left_hip + right_hip) / 2

2. shoulder / hip のうち2点以上が信頼できる場合:
   rho_tau = 有効な torso joints の平均

3. 有効関節が5点以上ある場合:
   rho_tau = 有効関節bboxの中心

4. それも無理な場合:
   直前の有効な rho を使う

5. 直前もない場合:
   そのtrackの最初の有効bbox中心を使う
   それも無理なら、そのsampleは使わない
```

信頼できる関節は、

\[
q_{\tau,j} \geq q_{\min}
\]

で定義します。

初期値は、

```text
q_min = 0.2
```

でよいです。

---

## 4.4 各フレームの人物スケール

各フレーム \(\tau\) について、有効関節のbboxを作ります。

\[
a_\tau =
\max(x_{\max}-x_{\min}, y_{\max}-y_{\min})
\]

ただし、小さすぎる値は不安定なので、

\[
a_\tau \leftarrow \max(a_\tau, a_{\min})
\]

とします。

初期値は、

```text
a_min = 20 pixels
```

です。

低解像度データでは調整が必要です。

---

## 4.5 target frame \(t\) 用の基準中心

target frame \(t\) 用の基準中心は、直前フレームの人物中心を基本にします。

\[
c_t = \rho_{t-1}
\]

ただし、より安定させる場合は、直前3フレームの中央値を使います。

\[
c_t = \mathrm{median}(\rho_{t-3}, \rho_{t-2}, \rho_{t-1})
\]

defaultは以下を推奨します。

```text
center:
  median of valid rho from t-3 to t-1
```

これにより、1フレームだけposeが崩れた場合の影響を減らせます。

---

## 4.6 target frame \(t\) 用の基準スケール

基準スケールは、過去 \(L\) フレームの人物スケール中央値を使います。

\[
s_t = \mathrm{median}(a_{t-L}, \ldots, a_{t-1})
\]

これもtarget frame \(t\) を使いません。

転倒や急な姿勢変化でbboxが大きくなっても、それが正規化に混入しません。

---

## 4.7 座標正規化

過去フレームと現在フレームを、同じ \(c_t, s_t\) で正規化します。

\[
\tilde{P}^{(t)}_{\tau,j}
=
\frac{
P_{\tau,j} - c_t
}{
s_t + \epsilon
}
\]

ここで、

\[
\tau \in \{t-L, \ldots, t\}
\]

です。

重要なのは、

> **過去フレームもtarget frameも、target frame \(t\) 用の同じ基準で正規化する**

ことです。

これにより、target frameのroot displacementも残ります。

たとえば、現在フレームで急に走り出した場合、

```text
target torsoが、直前中心から大きく移動する
```

ので、異常情報が残ります。

---

## 4.8 velocity特徴

context encoderには速度も入れます。

正規化後座標を用いて、

\[
\tilde{V}^{(t)}_{\tau,j}
=
\tilde{P}^{(t)}_{\tau,j}
-
\tilde{P}^{(t)}_{\tau-1,j}
\]

とします。

ただし、contextに入れるのは過去だけです。

```text
context input:
  frames t-L, ..., t-1

target:
  frame t
```

target frameのvelocityはcondition側には入れません。

入れるとtarget情報の漏洩になります。

---

## 4.9 dataset-level standardization

past-reference normalization後、training normal dataだけから統計量を計算します。

位置座標について、

\[
X_{\tau,j,c}
=
\frac{
\tilde{P}_{\tau,j,c} - \mu^{pos}_{j,c}
}{
\sigma^{pos}_{j,c} + \epsilon
}
\]

速度について、

\[
V_{\tau,j,c}
=
\frac{
\tilde{V}_{\tau,j,c} - \mu^{vel}_{j,c}
}{
\sigma^{vel}_{j,c} + \epsilon
}
\]

とします。

統計量は必ずtraining normal dataのみから計算します。

```text
禁止:
  test dataを使ってmean/stdを計算
  validation anomalyを使ってcalibration
  target frameを使ってcenter/scaleを計算
```

保存する統計ファイルは以下です。

```json
{
  "joint_order": "COCO17",
  "q_min": 0.2,
  "pos_mean": "[J,2]",
  "pos_std": "[J,2]",
  "vel_mean": "[J,2]",
  "vel_std": "[J,2]",
  "normalization": "past_reference",
  "center": "median_t-3_to_t-1",
  "scale": "median_bbox_t-L_to_t-1"
}
```

標準偏差が小さすぎる場合は、

\[
\sigma \leftarrow \max(\sigma, 10^{-3})
\]

とします。

---

## 4.10 target座標はclipしない

これは重要です。

context入力は、数値安定化のために

```text
[-8, 8]
```

などにclipしてもよいです。

しかし、**target \(Y_t\) はclipしない**方がよいです。

targetをclipすると、

```text
極端に異常な姿勢
極端に大きな移動
転倒時の大きな変化
```

が飽和してしまい、異常スコアが上がりにくくなります。

したがって、

```text
context features:
  必要ならclip可

target Y_t:
  原則clipしない
```

とします。

---

## 4.11 raw pixel likelihoodではなくnormalized skeleton likelihood

このモデルが計算するのは、

\[
p(Y_t \mid X_{t-L:t-1})
\]

です。

ここで \(Y_t\) はraw pixel座標ではなく、正規化後の骨格特徴です。

したがって論文では、

```text
raw image-coordinate likelihood
```

ではなく、

```text
normalized skeleton-space likelihood
```

または

```text
pose-feature likelihood
```

と書くのが安全です。

正規化のJacobian項まで含めてraw座標空間の厳密な密度を主張する必要はありません。

異常検知では、正規化骨格空間での尤度をスコアとして使う、と明記します。

---

# 5. 欠損関節とconfidenceの扱い

## 5.1 基本方針

pose estimatorのconfidenceが低い関節は、異常ではなく推定失敗の可能性があります。

そのため、

```text
1. 座標は数値的に埋める
2. confidenceとvalid_maskは保持する
3. reliabilityが低いsampleはスコアを信用しない
```

という方針にします。

---

## 5.2 valid mask

\[
m_{\tau,j}
=
\mathbb{1}[q_{\tau,j} \geq q_{\min}]
\]

とします。

defaultは、

```text
q_min = 0.2
```

です。

---

## 5.3 欠損補完

causalな異常検知を主張するなら、欠損補完もfutureを使わない方が安全です。

defaultは以下です。

```text
1. 過去に有効値がある:
   直近の有効関節座標でforward fill

2. 直近2点以上が有効:
   constant velocity extrapolationも可

3. 過去に有効値がない:
   そのsampleを使わない、またはtrack開始を遅らせる

4. target frameの有効関節数が少なすぎる:
   その人物scoreを無効にする
```

offline評価として線形補間を使うこともできますが、future情報を使うため、使う場合は明示的に

```text
offline interpolation
```

としてablationに回します。

---

## 5.4 target reliability

target frameの信頼度を、

\[
r_{p,t}
=
\frac{1}{J}
\sum_{j=1}^{J}
m_{p,t,j}
\]

または、

\[
r_{p,t}
=
\frac{1}{J}
\sum_{j=1}^{J}
q_{p,t,j}
\]

で定義します。

defaultは、

```text
valid joint ratio
```

でよいです。

たとえば、

```text
valid joints < 10 / 17
```

なら、その人物のスコアは無効にします。

```text
if valid_joint_count < 10:
    person_score = invalid
```

そのフレームに有効人物がいなければ、

```text
frame_score = normal baseline score
```

つまりcalibration後の0などにします。

---

## 5.5 current confidenceをFlowのconditionに入れるか

基本的には、**target frameのconfidenceをFlow fieldのconditionには入れない**方がよいです。

理由は、target confidenceは現在フレーム由来の情報であり、異常時のpose崩れと相関する可能性があるからです。

これをconditionに入れると、モデルが

```text
confidenceが低いから分布を広げる
```

ように学習し、異常を説明してしまう危険があります。

推奨は以下です。

```text
past confidence:
  context encoder入力に入れる

target confidence:
  score reliability / sample filteringに使う

Flow field condition:
  target confidenceは原則入れない
```

---

# 6. Datasetクラス設計

## 6.1 1サンプルの定義

1サンプルは、ある人物trackのtarget frame \(t\) です。

```python
sample = {
    "x_past":      FloatTensor[L, J, 6],
    "y_target":    FloatTensor[J, 2],
    "past_conf":   FloatTensor[L, J],
    "target_conf": FloatTensor[J],
    "target_mask": BoolTensor[J],
    "reliability": float,
    "video_id":    str,
    "track_id":    int,
    "frame_idx":   int,
    "center":      FloatTensor[2],
    "scale":       float
}
```

---

## 6.2 sample作成条件

target frame \(t\) は、少なくとも過去 \(L\) フレームの文脈がある必要があります。

```text
t >= L
```

また、trackが途中で切れている場合は、連続性を確認します。

```text
frame_idx[t] - frame_idx[t-L] == L
```

が理想です。

途中欠損がある場合は、forward fillしつつ、valid_maskで保持します。

---

## 6.3 train / validation split

training normal dataから、validation normalを分けます。

```text
train_normal:
  model training

val_normal:
  early stopping
  score calibration
  hyperparameter selection
```

test setは、最後の評価まで使いません。

calibrationにも使いません。

---

# 7. モデル設計

## 7.1 全体構成

```text
CFG-CFM
├── PastEncoder
│   └── Causal Spatio-Temporal GNN
│
├── FlowVectorField
│   └── Current-frame Graph Neural Vector Field
│
└── CNF likelihood module
    ├── ODE solver
    ├── exact divergence
    └── standard normal base logprob
```

---

# 8. PastEncoder

## 8.1 入力

\[
X_{past}
\in
\mathbb{R}^{B \times L \times J \times C}
\]

defaultでは、

```text
C = 6
```

です。

チャンネルは、

```text
x
y
dx
dy
confidence
valid_mask
```

です。

---

## 8.2 出力

PastEncoderは、関節ごとの文脈を出します。

\[
h_t
\in
\mathbb{R}^{B \times J \times D}
\]

defaultは、

```text
D = 128
```

です。

さらに、全身文脈としてglobal contextも作ります。

\[
g_t
\in
\mathbb{R}^{B \times D}
\]

これは、関節・時間方向のconfidence-weighted poolingで作ります。

Flow fieldでは、各関節に

\[
[h_{t,j}, g_t]
\]

を渡します。

---

## 8.3 推奨PastEncoder構造

```text
Input: [B, L, J, 6]

Linear embedding:
  6 -> D

Causal ST-GCN block × 4:
  1. Spatial graph convolution over joints
  2. Causal temporal convolution over time
  3. SiLU
  4. LayerNorm
  5. Residual connection

Temporal dilations:
  [1, 2, 4, 8]

Output:
  last hidden state at frame t-1
  h_t: [B, J, D]
```

---

## 8.4 causal temporal convolution

temporal convolutionでは必ずleft paddingを使います。

```text
禁止:
  same padding
  symmetric padding
  future frameを含むattention

推奨:
  left padding only
```

frame \(t-1\) のhiddenが、\(t\) 以降の情報を見てはいけません。

---

# 9. FlowVectorField

## 9.1 入力と出力

Flow Matchingの時刻を \(\lambda\) とします。

入力は、

\[
Y_\lambda \in \mathbb{R}^{B \times J \times 2}
\]

です。

出力は、

\[
v_\theta(Y_\lambda, \lambda, h_t)
\in
\mathbb{R}^{B \times J \times 2}
\]

です。

つまり、各関節の座標がどちらへ流れるべきかを出します。

---

## 9.2 node feature

各関節 \(j\) のnode featureは以下です。

```text
y_lambda[j]        : 2 dim
joint_embedding[j] : D_j dim
time_embedding(λ)  : D_t dim
past_context h[j]  : D dim
global_context g   : D dim
```

結合してMLPに入れます。

\[
a_j^{(0)}
=
\mathrm{MLP}_{in}
(
[
Y_{\lambda,j},
e_j,
\gamma(\lambda),
h_{t,j},
g_t
]
)
\]

---

## 9.3 time embedding

\(\lambda\) はsinusoidal embeddingにします。

```text
time_embedding_dim = 64
```

で十分です。

---

## 9.4 Graph Vector Field層

Graph layerは、最初は固定隣接行列によるmessage passingでよいです。

例：

\[
m_j^{(k)}
=
\sum_{i \in \mathcal{N}(j)}
\hat{A}_{ji}
\,
\mathrm{MLP}_m
(
[
a_j^{(k)},
a_i^{(k)},
Y_{\lambda,j} - Y_{\lambda,i}
]
)
\]

\[
a_j^{(k+1)}
=
\mathrm{LayerNorm}
\left(
a_j^{(k)}
+
\mathrm{MLP}_u([a_j^{(k)}, m_j^{(k)}])
\right)
\]

これを4層程度重ねます。

```text
GraphVectorBlock × 4
hidden_dim = 256
activation = SiLU
normalization = LayerNorm
dropout = 0
```

最後に、

\[
v_{\theta,j}
=
\mathrm{Linear}(a_j^{(K)})
\in
\mathbb{R}^2
\]

とします。

---

## 9.5 Flow fieldで避けるもの

CNF尤度計算をするので、Flow fieldには以下を入れない方が安全です。

```text
BatchNorm
Dropout
random augmentation
non-differentiable operation
hard top-k attention
coordinate clipping
detach on Y_lambda
```

特に、\(Y_\lambda\) からのgradientが必要です。

途中でdetachするとdivergence計算が壊れます。

---

# 10. Flow Matching学習

## 10.1 target

targetは現在フレームの全身骨格です。

\[
Y_t \in \mathbb{R}^{J \times 2}
\]

flattenすれば、

\[
Y_t \in \mathbb{R}^{2J}
\]

です。

COCO 17関節なら34次元です。

---

## 10.2 base distribution

base distributionは標準ガウスです。

\[
Z \sim \mathcal{N}(0,I)
\]

\[
Z \in \mathbb{R}^{J \times 2}
\]

です。

---

## 10.3 linear probability path

最初の実装ではlinear pathを使います。

\[
Y_\lambda
=
(1-\lambda)Z + \lambda Y_t
\]

\[
\lambda \sim U(0,1)
\]

target velocityは、

\[
u_\lambda
=
Y_t - Z
\]

です。

---

## 10.4 Flow Matching loss

モデルは、

\[
v_\theta(Y_\lambda,\lambda,h_t)
\]

を出します。

損失は、

\[
\mathcal{L}_{FM}
=
\mathbb{E}
\left[
\left\|
v_\theta(Y_\lambda,\lambda,h_t)
-
(Y_t-Z)
\right\|^2
\right]
\]

です。

confidenceで重み付けする場合は、

\[
\mathcal{L}_{FM}
=
\frac{
\sum_{j=1}^{J}
m_{t,j}
\left\|
v_{\theta,j} - u_j
\right\|^2
}{
2\sum_{j=1}^{J}m_{t,j}+\epsilon
}
\]

とします。

ここで \(m_{t,j}\) はtarget jointのvalid maskです。

ただし、target maskを多用しすぎると、欠損関節に対するdensity学習が弱くなります。

そのため、target有効関節数が少ないsampleはそもそも学習から外す方がよいです。

---

## 10.5 学習時の疑似コード

```python
for batch in loader:
    x_past = batch["x_past"]       # [B, L, J, 6]
    y = batch["y_target"]          # [B, J, 2]
    mask = batch["target_mask"]    # [B, J]

    h, g = past_encoder(x_past)

    z = torch.randn_like(y)
    lam = torch.rand(B, 1, 1, device=y.device)

    y_lam = (1.0 - lam) * z + lam * y
    target_v = y - z

    pred_v = flow_field(y_lam, lam, h, g)

    loss_per_joint = ((pred_v - target_v) ** 2).sum(dim=-1)
    loss = (loss_per_joint * mask.float()).sum() / (
        2.0 * mask.float().sum() + 1e-8
    )

    loss.backward()
    optimizer.step()
```

---

# 11. CNF likelihood計算

## 11.1 注意

Flow Matchingの学習損失が下がることと、尤度計算が正しいことは別です。

推論時には、学習済みベクトル場をCNFとして使います。

\[
\frac{dY_\lambda}{d\lambda}
=
v_\theta(Y_\lambda,\lambda,h_t)
\]

---

## 11.2 reverse ODE

観測された現在骨格 \(Y_t\) は \(\lambda=1\) にあると考えます。

これを \(\lambda=0\) まで逆向きに積分します。

\[
Y_1 = Y_t
\]

\[
Y_0 = Z_0
\]

を求めます。

---

## 11.3 log-likelihood式

CNFのchange-of-variablesより、

\[
\log p_\theta(Y_t \mid h_t)
=
\log p_0(Z_0)
-
\int_0^1
\nabla_Y \cdot v_\theta(Y_\lambda,\lambda,h_t)
d\lambda
\]

です。

逆向きに積分するときは、以下のように実装すると符号を間違えにくいです。

```python
y = observed_y
delta = 0

for k in reversed(range(N)):
    lam = (k + 1) / N
    dt = -1.0 / N

    v = flow_field(y, lam, h, g)
    div = exact_divergence(v, y)

    y = y + dt * v
    delta = delta + dt * div

z0 = y
logp = standard_normal_logprob(z0) + delta
```

ここで、`dt` は負です。

そのため、

\[
\delta
=
-\int_0^1
\nabla_Y \cdot v_\theta
d\lambda
\]

になります。

---

## 11.4 exact divergence

target次元は34次元なので、まずはexact divergenceを使います。

\[
\nabla_Y \cdot v
=
\sum_{i=1}^{2J}
\frac{\partial v_i}{\partial Y_i}
\]

疑似コードは以下です。

```python
def exact_divergence(v, y):
    # v: [B, J, 2]
    # y: [B, J, 2], requires_grad=True

    B = y.shape[0]
    v_flat = v.reshape(B, -1)
    y_flat = y.reshape(B, -1)
    d = y_flat.shape[1]

    div = torch.zeros(B, device=y.device, dtype=y.dtype)

    for i in range(d):
        grad_i = torch.autograd.grad(
            v_flat[:, i].sum(),
            y,
            create_graph=False,
            retain_graph=True,
            allow_unused=False
        )[0].reshape(B, -1)[:, i]

        div = div + grad_i

    return div
```

---

## 11.5 likelihood計算時の注意

```text
必要:
  torch.enable_grad()
  y.requires_grad_(True)
  model.eval()
  AMP off
  Flow field内にBatchNorm/Dropoutなし

禁止:
  torch.no_grad()
  y.detach()したままdivergence計算
  mixed precisionでdivergence計算
```

評価時にはmodel parameterのgradientは不要なので、以下のようにしてもよいです。

```python
for p in model.parameters():
    p.requires_grad_(False)
```

ただし、入力 \(y\) にはgradientが必要です。

---

## 11.6 ODE solver

最初は以下の順で実装します。

```text
1. Euler, NFE=8
2. Heun, NFE=8
3. RK4, NFE=8
4. RK4, NFE=16
```

本命は、

```text
RK4, NFE=8
```

です。

NFEを増やしてAUCがほとんど変わらないなら、実用性の主張になります。

---

# 12. 異常スコア

## 12.1 person-level score

人物 \(p\)、frame \(t\) のscoreは、

\[
s_{p,t}
=
-\frac{1}{2J}
\log p_\theta(Y_{p,t}\mid X_{p,t-L:t-1})
\]

です。

次元で割る理由は、異なるjoint設定やtarget次元の比較をしやすくするためです。

---

## 12.2 calibration

validation normal dataでscore分布をcalibrationします。

中央値とMADを使います。

\[
m =
\mathrm{median}(s_{val})
\]

\[
\mathrm{MAD}
=
\mathrm{median}(|s_{val}-m|)
\]

\[
\hat{s}_{p,t}
=
\frac{
s_{p,t} - m
}{
1.4826 \cdot \mathrm{MAD} + \epsilon
}
\]

これを最終的なperson scoreにします。

scene IDが使える場合は、scene-wise calibrationもablationとして試します。

```text
default:
  global calibration using validation normal

ablation:
  scene-wise calibration using train/val normal of same scene
```

test dataを使ったmin-max normalizationは、使う場合は必ずpost-processingとして明記します。

主結果は、train/val統計のみで出す方が安全です。

---

## 12.3 reliability gating

target reliabilityが低い場合は、そのperson scoreを無効にします。

```python
if valid_joint_count < 10:
    person_score = invalid
else:
    person_score = calibrated_nll
```

confidenceでスコアを単純に掛け算する方法もありますが、異常なposeほどconfidenceが落ちる場合があるため、defaultはgatingにします。

---

## 12.4 frame-level score

1フレームに複数人物がいる場合、最も異常な人物を採用します。

\[
S_t = \max_p \hat{s}_{p,t}
\]

有効人物がいない場合は、

```text
S_t = 0
```

つまりnormal baseline scoreにします。

これはhuman-related anomaly detectionの範囲では妥当です。

ただし、骨格が検出できない異常、物体依存の異常、火事や煙のような異常は対象外であると明記します。

STG-NFでも、poseのみでは非人物異常や物体を引きずるようなケースが失敗例になることが説明されています。

---

## 12.5 temporal smoothing

主結果はまずsmoothingなしで出します。

その上で、ablationとして以下を試します。

```text
no smoothing
causal EMA
causal median filter
non-causal Gaussian smoothing
```

モデル本体はcausalにし、non-causal smoothingを使う場合はpost-processingとして分けます。

---

# 13. 実装ディレクトリ構成

```text
project/
  configs/
    
    _cfm_shanghai.yaml
    cfg_cfm_ubnormal.yaml
    gaussian_shanghai.yaml
    mdn_shanghai.yaml

  src/
    data/
      pose_io.py
      coco17.py
      graph.py
      track.py
      imputation.py
      normalization.py
      dataset.py
      stats.py

    models/
      stgcn_blocks.py
      past_encoder.py
      graph_vector_field.py
      cfg_cfm.py
      gaussian_conditional.py
      mdn_conditional.py

    fm/
      time_embedding.py
      flow_matching_loss.py

    cnf/
      divergence.py
      ode_solvers.py
      logprob.py
      toy_tests.py

    scoring/
      calibration.py
      reliability.py
      frame_aggregation.py
      smoothing.py

    eval/
      auc.py
      ap.py
      rbdc_tbdc.py
      protocol.py

    utils/
      seed.py
      logging.py
      checkpoint.py
      visualization.py

  scripts/
    preprocess_pose.py
    fit_normalization_stats.py
    train_gaussian.py
    train_mdn.py
    train_cfg_cfm.py
    eval_cfg_cfm.py
    visualize_pose_norm.py
    visualize_scores.py
    run_ablation.py

  tests/
    test_joint_order.py
    test_graph_edges.py
    test_normalization_causal.py
    test_encoder_causal.py
    test_no_target_leakage.py
    test_divergence.py
    test_ode_logprob_sign.py
    test_score_alignment.py

  outputs/
    pose_cache/
    stats/
    checkpoints/
    logs/
    scores/
    figures/
```

---

# 14. 必須ユニットテスト

## 14.1 joint order test

1サンプルを描画し、COCO17の関節順が正しいか確認します。

```text
left/rightが逆でないか
x/yが逆でないか
shoulder/elbow/wristが正しいか
hip/knee/ankleが正しいか
```

---

## 14.2 graph edge test

隣接行列が対称か確認します。

```python
assert torch.allclose(A, A.T)
assert torch.diag(A).sum() == J
```

self-loopがあることも確認します。

---

## 14.3 causal normalization test

target frame \(t\) の座標を大きく変えても、正規化基準 \(c_t, s_t\) が変わらないことを確認します。

```text
target Y_tを人工的に大きく変更
↓
c_t, s_t が同じ
```

これが壊れていると、target情報が正規化に漏れています。

---

## 14.4 no future imputation test

欠損補完でfuture frameを使っていないことを確認します。

```text
future frameを変更
↓
past inputとtarget補完値が変わらない
```

causal設定を主張するなら必須です。

---

## 14.5 causal encoder test

future frameを変更しても、\(h_t\) が変わらないことを確認します。

```text
X_{t+1}, X_{t+2}, ... を変更
↓
h_t が同じ
```

temporal convolutionのpaddingミスを検出します。

---

## 14.6 no target leakage test

Flow fieldのcondition \(h_t, g_t\) がtarget \(Y_t\) に依存していないことを確認します。

```text
target Y_tを変更
↓
h_t, g_t は変わらない
```

ただし、Flow input \(Y_\lambda\) はtarget由来なので変わって当然です。

---

## 14.7 divergence test

既知の線形ベクトル場を使います。

\[
v(y)=Ay+b
\]

なら、

\[
\nabla\cdot v = \mathrm{trace}(A)
\]

です。

autograd divergenceがtraceと一致するか確認します。

---

## 14.8 ODE logprob sign test

scaling flowを使います。

\[
\frac{dy}{d\lambda}=ay
\]

なら、

\[
y_1=e^a y_0
\]

です。

このとき、

\[
\log p(y_1)
=
\log p_0(e^{-a}y_1)
-
ad
\]

になります。

実装したCNF logprobがこの解析解と一致するか確認します。

これを通さずに本実験へ進まないでください。

---

## 14.9 score alignment test

target frame \(t\) のスコアが、正しくframe \(t\) に割り当てられているか確認します。

window-based実装では、スコアが \(t-1\) やwindow中心にずれるバグが起きやすいです。

```text
input past: t-L ... t-1
target: t
score assigned to: t
```

です。

---

# 15. 学習設定

## 15.1 default hyperparameters

```yaml
data:
  num_joints: 17
  context_length: 24
  q_min: 0.2
  min_valid_target_joints: 10
  min_track_length: 25
  min_scale_px: 20

normalization:
  type: past_reference
  center: median_t_minus_3_to_t_minus_1
  scale: median_bbox_t_minus_L_to_t_minus_1
  dataset_standardization: true
  clip_context: 8.0
  clip_target: false

graph:
  adjacency: coco17_anatomical
  self_loop: true
  normalize_adjacency: true
  learnable_adjacency: false

past_encoder:
  hidden_dim: 128
  num_layers: 4
  temporal_kernel_size: 3
  dilations: [1, 2, 4, 8]
  activation: silu
  norm: layernorm
  causal: true

flow_field:
  hidden_dim: 256
  num_graph_layers: 4
  time_embedding_dim: 64
  joint_embedding_dim: 64
  activation: silu
  norm: layernorm
  dropout: 0.0
  batchnorm: false
  final_layer_init: small

training:
  optimizer: adamw
  lr: 0.0003
  weight_decay: 0.0001
  batch_size: 256
  epochs: 50
  grad_clip: 1.0
  amp: true
  ema: true
  ema_decay: 0.999

likelihood:
  solver: rk4
  n_steps: 8
  exact_divergence: true
  amp: false
  batch_size_eval: 16

scoring:
  nll_per_dim: true
  calibration: median_mad
  reliability_gating: true
  frame_aggregation: max_person
  smoothing: none
```

---

## 15.2 trainingでAMPを使うか

Flow Matching学習ではdivergenceを計算しないため、AMPを使ってよいです。

```text
training:
  AMP OK

likelihood evaluation:
  AMP off
```

です。

---

## 15.3 EMA

EMAは使う価値があります。

Flow Matchingのvector fieldは、学習後半で少し揺れることがあるため、評価にはEMA重みを使うと安定しやすいです。

```text
ema_decay = 0.999
```

を初期値にします。

---

# 16. 実装フェーズ

## Phase 1: 前処理と正規化の完成

最初にモデルを書かず、以下を完成させます。

```text
1. pose file読み込み
2. COCO17描画
3. track単位整理
4. confidence mask作成
5. causal imputation
6. past-reference center / scale計算
7. normalized past / target生成
8. 正規化後骨格の可視化
```

この段階で確認することです。

```text
歩行:
  過去フレームが自然につながっているか

走行:
  target torsoが直前中心から大きく移動しているか

転倒:
  身体が下に崩れる情報が残っているか

遠方人物:
  scaleが小さすぎて数値爆発していないか

欠損pose:
  forward fillが異常スコアを壊しそうにないか
```

---

## Phase 2: Gaussian conditional baseline

Flow Matchingの前に、Gaussian baselineを作ります。

同じPastEncoderを使い、

\[
\mu_t,\log\sigma_t
=
f_\theta(X_{t-L:t-1})
\]

を出します。

\[
p(Y_t \mid X_{t-L:t-1})
=
\mathcal{N}
(
\mu_t,
\mathrm{diag}(\sigma_t^2)
)
\]

です。

これで以下を確認します。

```text
data loader
normalization
causal encoder
score assignment
calibration
AUROC計算
frame aggregation
```

Gaussian baselineが動かない場合、Flow Matchingに進んでも失敗します。

---

## Phase 3: MDN baseline

次にMixture Density Networkを作ります。

\[
p(Y_t \mid X_{past})
=
\sum_{k=1}^{K}
\pi_k
\mathcal{N}
(
\mu_k,
\mathrm{diag}(\sigma_k^2)
)
\]

初期値は、

```text
K = 5
```

でよいです。

これにより、Flow Matchingが単なる「非ガウス性」の恩恵を受けているのか、Gaussian mixtureでも十分なのかを比較できます。

---

## Phase 4: Flow Matching training

次にCFG-CFMを学習します。

この段階では、まだCNF likelihoodを使わず、FM lossだけを見ます。

確認項目は以下です。

```text
FM lossが下がる
小さいsubsetにoverfitできる
NaNが出ない
target reliabilityが低いsampleでlossが暴れない
各jointのlossが極端に偏らない
```

まず1000サンプル程度にoverfitできるか確認してください。

---

## Phase 5: toy CNF likelihood test

骨格データでlikelihoodを計算する前に、必ずtoy testを通します。

```text
linear vector field divergence test
scaling flow logprob sign test
Euler / RK4 consistency test
```

ここを飛ばすと、log-likelihoodの符号ミスに気づけません。

---

## Phase 6: CFG-CFM likelihood evaluation

最初は小さく始めます。

```text
dataset subset
Euler
NFE=4
batch_eval=4
```

その後、

```text
RK4
NFE=8
batch_eval=16
full test set
```

へ拡張します。

---

# 17. 実験計画

## 17.1 データセット

まず以下を使います。

```text
HR-ShanghaiTech
HR-UBnormal
```

STG-NFはShanghaiTech-HRやUBnormalでframe-level AUC、RBDC、TBDCを報告しており、pose-only異常検知の強力な比較対象です。

MSG-FlowもHR-ShanghaiTechとHR-UBnormalを使っており、階層的なmotion semantic modelingとconditional NFを組み合わせています。

公平性のため、可能であればSTG-NFと同じpose extraction / trackingを使います。

```text
pose estimator:
  AlphaPose

detector:
  YOLOX

tracker:
  PoseFlow
```

または、既存のpose cacheがある場合は、すべての手法で同じpose cacheを使います。

---

## 17.2 評価指標

最低限、以下を出します。

```text
frame-level micro AUROC
Average Precision
RBDC
TBDC
inference FPS
parameters
NFE
```

RBDC/TBDCは、異常領域やtrack localizationの評価に使います。

pose-onlyの場合は、人物poseからbboxを作ってregionとして扱います。

---

## 17.3 比較手法

最低限、以下を比較します。

```text
1. Prediction error baseline
   過去から現在骨格を予測し、L2 errorで異常検知

2. Gaussian Conditional ST-GNN
   p(Y_t | X_{t-L:t-1}) を対角Gaussianでモデル化

3. MDN Conditional ST-GNN
   p(Y_t | X_{t-L:t-1}) をGaussian mixtureでモデル化

4. CFG-CFM
   提案手法

5. STG-NF
   公式実装または報告値比較

6. Block-Autoregressive FM
   旧案。ablationとして使用

7. MSG-Flow
   可能なら報告値比較
```

最重要比較は、

```text
Gaussian Conditional ST-GNN
vs
CFG-CFM
```

です。

ここで勝てると、

> Flow Matchingによる非線形・非ガウス条件付き密度推定が有効

と言えます。

---

# 18. 主実験

## 18.1 Main Table

以下のような表を作ります。

| Method | Input | Density | HR-STC AUC | HR-UBnormal AUC | AP | RBDC | TBDC |
|---|---|---|---:|---:|---:|---:|---:|
| Prediction Error | skeleton | none | | | | | |
| Gaussian Cond. ST-GNN | skeleton | Gaussian | | | | | |
| MDN Cond. ST-GNN | skeleton | MoG | | | | | |
| STG-NF | skeleton | NF | | | | | |
| CFG-CFM | skeleton | FM-CNF | | | | | |

この表で、CFG-CFMがGaussianとMDNを上回るかが重要です。

---

## 18.2 Raw score vs calibrated score

以下を比較します。

```text
raw NLL per dim
median/MAD calibrated NLL
scene-wise calibrated NLL
```

主結果は、

```text
global median/MAD calibration
```

でよいです。

---

# 19. Ablation計画

## 19.1 context length

\[
L \in \{8, 16, 24, 48, 64\}
\]

を比較します。

仮説は、

```text
L=8:
  短すぎて動作文脈が不足

L=24:
  バランスが良い

L=48,64:
  一部改善するが計算増
```

です。

---

## 19.2 target表現

以下を比較します。

```text
A. current coordinates Y_t
B. displacement ΔY_t = Y_t - Y_{t-1}
C. coordinates + displacement
```

defaultは、

```text
current coordinates Y_t
```

です。

理由は、現在姿勢とroot displacementの両方が含まれるためです。

特にpast-reference centerを使うので、\(Y_t\) 自体に直前中心からの移動が残ります。

---

## 19.3 normalization

以下を比較します。

```text
A. STG-NF-style segment z-score
B. root-centered per-frame normalization
C. past-reference normalization
D. past-reference + train-only dataset standardization
E. current-frame bbox normalization
```

Eは本来避けるべきですが、ablationとして入れると、

```text
target frameを正規化基準に使うと異常情報が弱まる
```

ことを示せる可能性があります。

主張として重要なのは、

```text
past-reference normalizationがmotion anomalyを保持する
```

ことです。

---

## 19.4 graph構造

以下を比較します。

```text
A. no graph, MLP only
B. temporal TCN only
C. spatial GCN only
D. ST-GCN encoder + graph flow field
E. ST-GCN encoder + MLP flow field
F. ST-GCN encoder + graph flow field + global node
```

これにより、GNNが本当に効いているか確認できます。

---

## 19.5 density model

以下を比較します。

```text
A. diagonal Gaussian
B. Gaussian mixture
C. CFG-CFM with exact likelihood
D. CFG-CFM without divergence, base logprob only
E. CFG-CFM path energy score
```

DとEは、Flow Matchingのベクトル場だけではなく、CNF likelihoodのdivergence項が必要かを見るためです。

---

## 19.6 ODE solver and NFE

以下を比較します。

```text
Euler NFE=4
Euler NFE=8
Heun NFE=8
RK4 NFE=4
RK4 NFE=8
RK4 NFE=16
```

AUC、AP、FPSを同時に報告します。

目標は、

```text
RK4 NFE=8 で性能がほぼ飽和
```

です。

---

## 19.7 divergence

以下を比較します。

```text
exact divergence
Hutchinson, 1 sample
Hutchinson, 4 samples
no divergence
```

34次元ならexact divergenceが現実的なので、主結果はexactでよいです。

ここでexactが安定して強ければ、

> 骨格の低次元性により、画像では重いCNF尤度を正確に評価できる

という主張ができます。

---

## 19.8 confidence handling

以下を比較します。

```text
A. confidenceを使わない
B. past confidenceのみ入力
C. target reliability gating
D. training loss confidence weighting
E. target confidenceをFlow conditionに入れる
```

defaultは、

```text
B + C + 必要ならD
```

です。

Eは異常を説明してしまう可能性があるので、主設定にはしません。

ablationで確認する程度にします。

---

## 19.9 smoothing

以下を比較します。

```text
no smoothing
causal EMA
causal median
non-causal Gaussian
```

主結果はno smoothingまたはcausal smoothingで出し、non-causalは参考値にします。

---

# 20. 可視化計画

## 20.1 score curve

動画ごとに、

```text
frame score
ground truth abnormal interval
```

を重ねます。

転倒、走行、喧嘩、スケートなどで例を出します。

---

## 20.2 pose overlay

異常スコアが高いフレームに骨格を重ねます。

```text
green: low score
yellow: medium score
red: high score
```

---

## 20.3 joint contribution visualization

モデルの判断は全身スコアですが、説明用にjoint-levelの寄与を可視化します。

ただし、これは主スコアではありません。

方法は以下です。

### 方法A: velocity residual

\[
\|v_{\theta,j}(Y_\lambda,\lambda,h_t)-u_j\|
\]

を関節ごとに表示します。

### 方法B: leave-one-joint imputation

関節 \(j\) を過去からの予測値や平均値に置き換えて、log-likelihoodがどれだけ改善するかを見る。

\[
\Delta_j
=
\log p(Y_t^{replace(j)} \mid past)
-
\log p(Y_t \mid past)
\]

ただし、これは計算が重いので可視化用です。

### 方法C: gradient saliency

\[
\left\|
\frac{\partial s_t}{\partial Y_{t,j}}
\right\|
\]

を可視化します。

これは説明用であり、主評価には使いません。

---

# 21. 失敗例分析

必ず失敗例を整理してください。

想定される失敗は以下です。

```text
1. pose estimatorが崩れてfalse positive
2. 物体依存異常を検出できない
3. 自転車・荷物・煙・火など骨格だけでは見えない異常
4. カメラ角度により歩行とスケートが似る
5. 長く続く異常がcontextに入り、後半スコアが下がる
6. crowdでtrack IDが入れ替わる
```

これらは骨格ベースVADの限界として正直に書くべきです。

STG-NFでも、poseのみでは非人物異常や物体を伴う異常が難しいことが失敗例として示されています。

---

# 22. 論文上の貢献の書き方

最終的な貢献は以下の3つにするとよいです。

## Contribution 1

> We formulate skeleton-based video anomaly detection as causal conditional density estimation of the current full-body pose graph given past spatio-temporal pose graphs.

日本語：

> 骨格ベース異常検知を、過去の時空間骨格グラフを条件とした現在全身骨格グラフの条件付き密度推定として定式化する。

---

## Contribution 2

> We introduce a graph-conditioned Flow Matching model that learns a continuous-time vector field over the current skeleton graph while preserving causal temporal conditioning.

日本語：

> 現在骨格グラフ上の連続時間ベクトル場を、過去文脈で条件づけて学習するGraph Conditional Flow Matchingを提案する。

---

## Contribution 3

> By modeling only the current frame as the flow variable and using the past sequence as condition, our method enables tractable exact CNF likelihood computation in low-dimensional skeleton space.

日本語：

> Flow対象を現在フレームの全身骨格34次元に限定し、過去系列は条件として扱うことで、骨格空間におけるexact CNF likelihoodを現実的に計算可能にする。

---

# 23. 教授への説明用要約

次回、教授には以下のように説明するとよいです。

> 前回のご指摘を受けて、身体部位ごとに異常を判断する設計は主案から外しました。現在は、人間の骨格全体を時空間グラフとして扱い、過去の全身骨格系列から現在の全身骨格がどれくらい自然かを条件付き尤度で評価する方向に変更しています。具体的には、過去24フレームをcausal ST-GCNで文脈化し、その文脈のもとで現在フレームの17関節2次元、計34次元の骨格グラフの分布 \(p(Y_t|X_{t-24:t-1})\) をFlow Matchingで学習します。異常スコアは身体部位別ではなく、現在の全身骨格グラフ全体のnegative log-likelihoodです。

さらに、

> 全24フレームをFlow対象にすると816次元となりCNF尤度計算が重いため、過去系列は条件として使い、Flow対象は現在フレーム34次元に限定します。これにより、時間文脈を使いつつexact divergenceによる尤度計算が可能になります。

と説明すると、かなり通りやすいです。

---

# 24. 最終チェックリスト

実装前にREADMEの最初に書いてください。

```text
[ ] joint order is COCO17
[ ] graph adjacency is symmetric and has self-loops
[ ] target frame is not used for center/scale normalization
[ ] future frames are not used for context
[ ] future frames are not used for default imputation
[ ] train normalization stats are computed only from training normal data
[ ] target Y_t is not clipped
[ ] context encoder is causal
[ ] target Y_t is not included in condition h_t
[ ] Flow vector field has no BatchNorm
[ ] Flow vector field has no Dropout
[ ] likelihood is not computed under torch.no_grad
[ ] y.requires_grad_(True) during divergence computation
[ ] ODE logprob sign test passes
[ ] score for target frame t is assigned to frame t
[ ] person scores are aggregated by max over persons
[ ] reliability gating is applied for low-confidence poses
[ ] all baselines use the same pose cache and evaluation protocol
```

---

# 25. 最終判断

研究者として判断すると、現在の方向性はかなり良いです。

特に、

\[
p(Y_t \mid X_{t-L:t-1})
\]

という定式化は、教授の指摘に強いです。

Blockごとに異常判断するのではなく、

```text
過去の全身運動文脈から見て、
現在の全身骨格グラフが正常分布に属するか
```

を見ます。

また、STG-NFとの差分も明確です。

```text
STG-NF:
  固定長pose sequence全体をNormalizing Flowでモデル化

CFG-CFM:
  過去pose sequenceを条件として、
  現在frameの全身骨格グラフの条件付き分布を
  Flow Matchingで学習し、CNF尤度で評価
```

この方向で実装するのが、現時点では最も妥当です。

