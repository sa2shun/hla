# RetNet Experimental Framework

深層学習フレームワーク（PyTorch 2.x、PyTorch Lightning 2.x）を使用した言語モデルの実験フレームワークです。
Transformer、RetNet、HGRN、DeltaNet、Gated DeltaNet を同一インターフェースで実装し、比較実験を行えます。

## プロジェクト構造

```
retnet-exp/
├── configs/              # 設定ファイル（YAML）
│   ├── transformer_1.3B.yaml
│   ├── retnet_1.3B.yaml
│   ├── hgrn_1.3B.yaml
│   ├── deltanet_1.3B.yaml
│   ├── gated_deltanet_1.3B.yaml
│   └── dclm_dataset.yaml
├── data/                 # データセット
├── src/
│   ├── models/           # モデル実装
│   │   ├── transformer_lm.py
│   │   ├── retnet_lm.py
│   │   ├── hgrn_lm.py
│   │   ├── deltanet_lm.py
│   │   └── gated_deltanet_lm.py
│   ├── datamodules/      # データモジュール
│   │   └── dclm_datamodule.py
│   ├── modules/          # Lightning モジュール
│   │   └── lm_module.py
│   └── utils/           # ユーティリティ
│       ├── tokenizer.py
│       ├── metrics.py
│       └── abci_env.py
├── scripts/             # スクリプト
│   ├── train.py
│   └── abci_submit.sh
└── logs/                # ログとチェックポイント
```

## セットアップ

### 1. 依存関係のインストール

```bash
pip install -r requirements.txt
```

### 2. データの準備

DCLM などのデータセットを `data/` ディレクトリに配置し、前処理済みのトークン化データを準備します。

### 3. 設定ファイルの編集

`configs/` ディレクトリ内の設定ファイルを編集して、モデルパラメータや学習設定を調整します。

## 使用方法

### ローカルでの学習

```bash
python scripts/train.py \
    --config configs/transformer_1.3B.yaml \
    --data_config configs/dclm_dataset.yaml \
    --output_dir logs \
    --name transformer_1.3B
```

### ABCI での学習

1. `scripts/abci_submit.sh` を編集して、パスや設定を調整
2. ジョブを投入：

```bash
pjsub scripts/abci_submit.sh
```

## 実装されているモデル

### 1. Transformer (Baseline)
- 標準的な Transformer Decoder アーキテクチャ
- Pre-norm アーキテクチャ
- Multi-head self-attention

### 2. RetNet
- Retention mechanism を使用
- 並列計算可能な retention
- Gating オプション

### 3. HGRN (Hungry Hungry RetNet)
- RetNet の変種
- 異なる retention メカニズム

### 4. DeltaNet
- Delta retention メカニズム
- シンプルな decay パターン

### 5. Gated DeltaNet
- DeltaNet に gating を追加
- より表現力の高い retention

## 設定ファイル

### モデル設定

各モデルの設定ファイル（例: `configs/transformer_1.3B.yaml`）には以下が含まれます：

- モデルパラメータ（vocab_size, hidden_size, num_layers など）
- 学習設定（batch_size, learning_rate, max_steps など）
- 分散学習設定（strategy, num_nodes, devices など）

### データセット設定

`configs/dclm_dataset.yaml` には以下が含まれます：

- データパス
- トークナイザー設定
- シーケンス長
- データ分割比率

## 特徴

- **統一インターフェース**: すべてのモデルが同じ `forward(input_ids, attention_mask, ...)` インターフェースを実装
- **分散学習対応**: PyTorch Lightning の Trainer を使用して DDP や DeepSpeed をサポート
- **柔軟な設定**: YAML ファイルでモデルとデータの設定を管理
- **ABCI 対応**: ABCI 環境での実行を想定したユーティリティ

## 注意事項

- モデルの実装は簡略化されており、論文の完全な実装ではない場合があります
- RetNet の retention メカニズムは並列計算の最適化が必要な場合があります
- データの前処理は実装例であり、実際のデータ形式に合わせて調整が必要です

## ライセンス

（適切なライセンスを記載してください）

