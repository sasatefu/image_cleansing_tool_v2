# Interactive Image Cleansing Tool

ノイズ画像を視覚的に抽出・除外するためのワークフローです。特徴量抽出スクリプトと Dash UI の 2 ステップで再現できます。

---

## 1. セットアップ

1. Python 3.8 以上（GPU があれば CUDA 対応環境を推奨）
2. 仮想環境と依存インストール
   ```bash
   python -m venv .venv
   source .venv/bin/activate       # Windows: .venv\Scripts\activate
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

---

## 2. データ構成と除外リスト

```
project/
├── dataset/
│   └── train/
│       ├── 0/  image.jpg ...
│       ├── 1/  ...
│       └── ...
├── irrelevant_images_list.csv   # 任意（image_path 列のみ）
└── results/                     # 初回は空でOK
```

- 画像形式: `.jpg/.jpeg/.png/.bmp`
- `irrelevant_images_list.csv` は既に除外したい画像の相対パスを列挙

---

## 3. 特徴量抽出 & 座標生成

```bash
python preprocess_features.py \
  --data_dir ./dataset \
  --results_dir ./results \
  --exclude_list ./irrelevant_images_list.csv
```

処理内容:

| ステップ | 説明 |
| --- | --- |
| EfficientNet-B0 (timm) | 1280 次元特徴量を抽出 |
| UMAP / t-SNE / PCA | 2 次元座標を生成（`umap_x/y`, `tsne_x/y`, `pca_x/y`） |
| HDBSCAN | クラスタ ID を付与（ノイズは `-1`、その他は連番） |

出力: `results/tsne_coordinates.csv`

主なオプション:

- `--model` timm モデル名（例: `resnet50`, `convnext_tiny`, …）
- `--skip_tsne`, `--skip_pca`, `--skip_hdbscan`
- `--tsne_perplexity`, `--hdbscan_min_cluster_size`, `--random_state`

---

## 4. Dash アプリでノイズ除外

```bash
python interactive_cleansing_app.py \
  --results_dir ./results \
  --exclude_list ./irrelevant_images_list.csv \
  --port 8061
```

ブラウザで `http://<HOST>:8061/` を開き、以下の流れで使用します。

1. 左ペインでラベル／クラスタを絞り込み、UMAP/t-SNE/PCA タブを切り替え
2. 散布図で矩形/ラッソ選択 → 右下に選択中サムネイルが並ぶ（クリックで個別除外）
3. 「選択を保存」を押すと `irrelevant_images_list.csv` に追加され、散布図からも該当点が除去
4. 既に除外済みの画像を選ぶと警告が表示され、保存対象から自動で外れます

---

## 5. 除外リストの再利用

更新された `irrelevant_images_list.csv` を次回の `preprocess_features.py` に `--exclude_list` で渡せば、同じ画像を最初から除外した状態で特徴量抽出をやり直せます。これを繰り返してデータクレンジングを進めてください。

---

## 6. 公開用パッケージ（任意）

余計なデータを含めず公開したい場合は `python prepare_release.py` を実行します。`release_package/` には下記 4 ファイルのみがコピーされます。

- README.md
- requirements.txt
- preprocess_features.py
- interactive_cleansing_app.py

このフォルダを新規リポジトリとして push すれば、最小構成のプロジェクトを共有できます。

---

## 7. トラブルシュート

- **t-SNE が重い** → `--skip_tsne` や `--tsne_perplexity` を調整
- **クラスタが出ない** → `--hdbscan_min_cluster_size` を小さく
- **Dash のポート競合** → 既存プロセスを停止 (`Ctrl+C`) して再実行
- **既存の除外リストだけ選択した** → UI 上で警告が出て保存対象から外れるので、そのまま続行可能

以上で、コマンド 2 回（前処理 & Dash 起動）だけで同じ環境を再現できます。

## 入力ファイル形式

### 1. データセット構造

ツールは以下のディレクトリ構造を期待します：

```
dataset/
  train/
    0/          # クラス0の画像
      image1.jpg
      image2.jpg
      ...
    1/          # クラス1の画像
      image1.jpg
      ...
    2/          # クラス2の画像
      ...
```

**要件**:
- `dataset/train/<class>/` の構造であること
- `<class>` は数値（0, 1, 2...）または文字列
- 対応画像形式: `.jpg`, `.jpeg`, `.png`, `.bmp`
- 画像パスはプロジェクトルートからの相対パスで保存されます

### 2. 除外リストCSV（オプション）

`preprocess_features.py`で使用する除外リストの形式：

```csv
image_path
dataset/train/0/image1.jpg
dataset/train/1/image2.jpg
```

**要件**:
- 必須列: `image_path`
- パスはプロジェクトルートからの相対パス
- `preprocess_features.py`の`--exclude_list`オプションで指定

### 3. 特徴量座標CSV（interactive_cleansing.ipynb用）

`interactive_cleansing.ipynb`が読み込むCSVファイルの形式：

```csv
image_path,label,x,y
dataset/train/0/image1.jpg,0,0.123,-0.456
dataset/train/1/image2.jpg,1,0.789,0.234
```

**要件**:
- 必須列: `image_path`, `label`, `x`, `y`
- `image_path`: プロジェクトルートからの相対パス
- `label`: クラスラベル（数値）
- `x`, `y`: UMAPで削減された2D座標（浮動小数点数）
- `preprocess_features.py`の実行で自動生成されます

## 使い方

### 1. データセットの準備

上記の「入力ファイル形式」に従ってデータセットを準備してください。

### 2. 特徴量抽出と次元削減

```bash
python preprocess_features.py \
  --data_dir ./dataset \
  --results_dir ./results \
  --exclude_list ./irrelevant_images_list.csv
```

**入力**:
- `--data_dir`: データセットディレクトリ（`train/<class>/`構造）
- `--exclude_list`: 除外リストCSVファイルのパス（任意）

**出力**:
- `results/tsne_coordinates.csv`: UMAP / t-SNE / PCA 座標とクラスタ ID を含む CSV

**主なオプション**:
- `--model`: timmモデル名（デフォルト: `efficientnet_b0`）
- `--batch_size`: バッチサイズ（デフォルト: 32）
- `--image_size`: 画像サイズ（デフォルト: 224）
- `--num_workers`: DataLoaderのワーカー数（デフォルト: 4）

**他の特徴量抽出モデルを使用する場合**:

```bash
# ResNet-50を使用
python preprocess_features.py --data_dir ./dataset --results_dir ./results --model resnet50

# Vision Transformer (ViT)を使用
python preprocess_features.py --data_dir ./dataset --results_dir ./results --model vit_base_patch16_224

# ConvNeXtを使用
python preprocess_features.py --data_dir ./dataset --results_dir ./results --model convnext_tiny

# MobileNet-V3を使用（軽量モデル）
python preprocess_features.py --data_dir ./dataset --results_dir ./results --model mobilenetv3_large_100
```
### 3. インタラクティブクレンジング（Dashアプリ）

**前提条件**: `preprocess_features.py`を実行して`results/tsne_coordinates.csv`を生成しておく必要があります。

Dash アプリは Notebook を介さず直接実行できます:

```bash
python interactive_cleansing_app.py \
  --results_dir ./results \
  --exclude_list ./irrelevant_images_list.csv \
  --port 8061
```

ブラウザで `http://<ホスト>:8061/` にアクセスし、以下の操作を行います。

1. 散布図（UMAP/t-SNE/PCAタブ切替）で矩形またはラッソ選択を行うと、右下にサムネイル一覧が表示されます。
2. サムネイルをクリックすると一時的に選択から除外できます。
3. 左ペインまたはプレビュー下部の「選択を保存」ボタンを押すと、`irrelevant_images_list.csv` に記録され、散布図からも該当点が取り除かれます。
4. 既に除外済みの画像を選択した場合は警告メッセージが表示されます。

**出力ファイル**:
- `irrelevant_images_list.csv`: 除外する画像のパスリスト（自動生成・更新）

### 4. 除外リストの使用

除外リストは`irrelevant_images_list.csv`に保存されます。このファイルは以下の形式です：

```csv
image_path
dataset/train/0/image1.jpg
dataset/train/1/image2.jpg
...
```

このファイルを`preprocess_features.py`の`--exclude_list`オプションで指定することで、次回の特徴量抽出時に除外されます。

## ファイル構成

```
cassava_image_cleansing_tool/
├── preprocess_features.py      # 特徴量抽出スクリプト
├── interactive_cleansing.ipynb  # インタラクティブクレンジングツール
├── requirements.txt             # 依存パッケージ
├── README.md                    # このファイル
└── .gitignore                  # Git除外設定
```

## 出力ファイル

- `results/tsne_coordinates.csv`: 画像パス、ラベル、2D座標を含むCSVファイル
- `irrelevant_images_list.csv`: 除外する画像のパスリスト

## 注意事項

- 大量の画像を処理する場合、特徴量抽出に時間がかかります
- GPUを使用すると処理が大幅に高速化されます
- 除外リストは相対パスで保存されます（プロジェクトルート基準）
- **異なるモデルで抽出した特徴量は互換性がありません**。同じモデルを使用してください
- モデルを変更した場合は、`results/tsne_coordinates.csv`を再生成する必要があります
