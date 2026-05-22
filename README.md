# CFG-CFM: Causal Frame-wise Graph Conditional Flow Matching

骨格ベース異常検知のための、過去文脈で条件づけた現在全身骨格グラフのFlow Matching尤度推定。

実装は [`documents/cfg_cfm実装・実験計画書_過去文脈条件付き現在全身骨格グラフflow_matching.md`](documents/cfg_cfm%E5%AE%9F%E8%A3%85%E3%83%BB%E5%AE%9F%E9%A8%93%E8%A8%88%E7%94%BB%E6%9B%B8_%E9%81%8E%E5%8E%BB%E6%96%87%E8%84%88%E6%9D%A1%E4%BB%B6%E4%BB%98%E3%81%8D%E7%8F%BE%E5%9C%A8%E5%85%A8%E8%BA%AB%E9%AA%A8%E6%A0%BC%E3%82%B0%E3%83%A9%E3%83%95flow_matching.md) に基づく。

## 環境

すでに整備済みの conda env `fm_env` を使用する:

```bash
source /home/takai_25/anaconda3/etc/profile.d/conda.sh
conda activate fm_env  # torch 2.5.1+cu121, flow_matching, torchdiffeq
```

## ディレクトリ構成

```
.
├── configs/                 # YAML 設定 (CFG-CFM / Gaussian / MDN, ShanghaiTech / UBnormal)
├── data/                    # ShanghaiTech, UBnormal pose & GT
├── documents/               # 実装・実験計画書
├── outputs/                 # cache, stats, checkpoints, scores, figures, logs
├── scripts/                 # 学習 / 評価 / 統計量フィットのCLI
├── src/
│   ├── data/                # pose IO, COCO17 定義, graph, 因果正規化, dataset
│   ├── models/              # ST-GCN encoder, Gaussian / MDN, Graph Vector Field, CFG-CFM
│   ├── fm/                  # Flow Matching loss と時刻 embedding
│   ├── cnf/                 # divergence, ODE solver, log p, toy tests
│   ├── scoring/             # calibration, reliability gating, smoothing, aggregation
│   ├── eval/                # AUROC / AP / RBDC-TBDC, GT loader
│   └── utils/               # seed, logger, checkpoint, EMA
└── tests/                   # 計画書 §14 の必須ユニットテスト
```

## wandb (Weights & Biases) 統合

学習・評価スクリプトはすべて `src/utils/wandb_logger.py` 経由でwandbにメトリクスを送る。

### 設定

各 config の `wandb` ブロックで切り替える。

```yaml
wandb:
  enabled: true            # false にすると wandb を呼び出さない
  project: cfg-cfm
  entity: null             # 自分のentity名（例: my-team）に変えても良い
  run_name: null           # null なら config の name フィールドを使用
  group: shanghaitech
  tags: [cfg_cfm, shanghaitech]
  mode: online             # online / offline / disabled
  dir: outputs/logs/wandb
  log_every: 10            # step毎ロギングの間隔
  watch_model: false       # gradient histogram を残したいとき true
```

初回は `wandb login` で APIキー認証を済ませておく。オフラインで動かしたいときは `mode: offline` か環境変数 `WANDB_MODE=offline` を併用 (yamlの`mode`を `null` にすると env が優先される)。

### CLI

```bash
# wandb を完全に無効化
python scripts/train_cfg_cfm.py --config configs/cfg_cfm_shanghai.yaml --no_wandb

# run 名やタグを上書き
python scripts/train_cfg_cfm.py --config configs/cfg_cfm_shanghai.yaml \
  --wandb_run_name cfg_cfm_L24_ema --wandb_tags ablation,L24
```

### 取得できる主なメトリクス

学習スクリプト (`train_cfg_cfm.py` / `train_gaussian.py` / `train_mdn.py`)
- `train/fm_loss_step` または `train/nll_step` — step毎の loss
- `train/lr` — 現在の学習率
- `train/fm_loss_epoch` / `train/nll_epoch` — エポック平均
- `train/epoch_time_sec`
- `val/fm_loss` / `val/nll` — validation 評価値（あるとき）
- `best_val_*`（summary）— ベスト validation スコア

評価スクリプト (`eval_cfg_cfm.py`)
- `eval/AUROC`, `eval/AP`, `eval/RBDC`, `eval/TBDC`
- `eval/calibration_median`, `eval/calibration_mad`
- 同名のキーを `summary` にも書き込む

## 一発スモークテスト

GPU の空き状況を確認してから:

```bash
# 1. 正規化統計量を train-normal だけから計算
python scripts/fit_normalization_stats.py \
  --pose_dir data/ShanghaiTech/pose/train \
  --output outputs/stats/shanghaitech_train.json \
  --context_length 24 --max_samples 20000 \
  --cache_path outputs/pose_cache/shanghaitech/train.pkl

# 2. CFG-CFM 学習 (1 epoch / 2000 sample で配管確認)
CUDA_VISIBLE_DEVICES=2 python scripts/train_cfg_cfm.py \
  --config configs/cfg_cfm_shanghai.yaml \
  --epochs 1 --batch_size 128 --limit_train 2000

# 3. CNF 尤度ベースの評価 (小ターゲットで配管確認)
CUDA_VISIBLE_DEVICES=2 python scripts/eval_cfg_cfm.py \
  --config configs/cfg_cfm_shanghai.yaml \
  --checkpoint outputs/checkpoints/cfg_cfm_shanghai/last.pt \
  --model_type cfg_cfm --limit_test 200 --limit_val 200
```

## 本番学習・評価

```bash
# Phase 2 baseline
CUDA_VISIBLE_DEVICES=<id> python scripts/train_gaussian.py --config configs/gaussian_shanghai.yaml

# Phase 4 提案手法
CUDA_VISIBLE_DEVICES=<id> python scripts/train_cfg_cfm.py --config configs/cfg_cfm_shanghai.yaml

# Phase 6 評価
CUDA_VISIBLE_DEVICES=<id> python scripts/eval_cfg_cfm.py \
  --config configs/cfg_cfm_shanghai.yaml \
  --checkpoint outputs/checkpoints/cfg_cfm_shanghai/best.pt \
  --model_type cfg_cfm --use_ema
```

UBnormal は `configs/cfg_cfm_ubnormal.yaml` を指定。

## 計画書 §24 の最終チェックリスト

| 項目 | 実装位置 |
|---|---|
| joint order is COCO17 | [`src/data/coco17.py`](src/data/coco17.py), [`tests/test_joint_order.py`](tests/test_joint_order.py) |
| graph adjacency is symmetric and has self-loops | [`src/data/graph.py`](src/data/graph.py), [`tests/test_graph_edges.py`](tests/test_graph_edges.py) |
| target frame is not used for center/scale | [`src/data/normalization.py`](src/data/normalization.py), [`tests/test_normalization_causal.py`](tests/test_normalization_causal.py) |
| future frames are not used for context | [`src/models/stgcn_blocks.py`](src/models/stgcn_blocks.py) (left-pad), [`tests/test_encoder_causal.py`](tests/test_encoder_causal.py) |
| future frames are not used for default imputation | [`src/data/imputation.py`](src/data/imputation.py), [`tests/test_no_future_imputation.py`](tests/test_no_future_imputation.py) |
| stats are computed only from training normal | [`scripts/fit_normalization_stats.py`](scripts/fit_normalization_stats.py) |
| target Y_t is not clipped | [`src/data/dataset.py`](src/data/dataset.py) (`clip_target=false`) |
| context encoder is causal | [`src/models/stgcn_blocks.py`](src/models/stgcn_blocks.py) |
| target Y_t not in condition h_t | [`src/models/cfg_cfm.py`](src/models/cfg_cfm.py), [`tests/test_no_target_leakage.py`](tests/test_no_target_leakage.py) |
| Flow field has no BatchNorm / Dropout | [`src/models/graph_vector_field.py`](src/models/graph_vector_field.py) |
| likelihood not under torch.no_grad | [`scripts/eval_cfg_cfm.py`](scripts/eval_cfg_cfm.py) (`torch.enable_grad()`) |
| y.requires_grad_(True) during divergence | [`src/cnf/ode_solvers.py`](src/cnf/ode_solvers.py) (`_ensure_grad`) |
| ODE logprob sign test passes | [`tests/test_ode_logprob_sign.py`](tests/test_ode_logprob_sign.py) |
| score for target frame t assigned to frame t | [`src/data/dataset.py`](src/data/dataset.py), [`tests/test_score_alignment.py`](tests/test_score_alignment.py) |
| max-over-persons frame aggregation | [`src/scoring/frame_aggregation.py`](src/scoring/frame_aggregation.py) |
| reliability gating | [`src/scoring/reliability.py`](src/scoring/reliability.py) |
| all baselines share pose cache | `cache_dir` in configs |

## 全ユニットテスト

```bash
for f in tests/test_*.py; do echo "===$f==="; python "$f"; done
```

すべて `OK` で抜けることを学習・評価前に確認すること。
