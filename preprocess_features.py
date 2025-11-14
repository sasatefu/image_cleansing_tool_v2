# preprocess_features.py
"""
特徴量抽出と次元削減スクリプト
timmのEfficientNet-B0を使用して全画像の特徴量を抽出し、UMAPで2次元に削減してCSVに保存する

使い方:
    python preprocess_features.py --data_dir ./dataset --results_dir ./results
"""
import os
import glob
import argparse
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as T
from tqdm import tqdm
import umap
import timm
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import hdbscan


def get_device():
    """デバイスを取得"""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ensure_dir(path: str):
    """ディレクトリが存在しない場合は作成"""
    os.makedirs(path, exist_ok=True)


def gather_image_paths_and_labels(data_dir: str, exclude_list_path: str = None):
    """
    data_dir/train/<class>/*.jpg からパスとラベルを収集する
    除外リスト（irrelevant_images_list.csv）が存在する場合、その画像を除外する
    """
    project_root = os.getcwd()
    exclude_set = set()

    # 除外リストの読み込み
    if exclude_list_path and os.path.exists(exclude_list_path):
        try:
            exclude_df = pd.read_csv(exclude_list_path)
            if 'image_path' in exclude_df.columns:
                exclude_set = set(exclude_df['image_path'].tolist())
                print(f"Loaded {len(exclude_set)} excluded images from {exclude_list_path}")
        except Exception as e:
            print(f"Warning: Failed to load exclude list: {e}")

    train_root = os.path.join(data_dir, "train")
    if not os.path.exists(train_root):
        raise RuntimeError(f"Train directory not found: {train_root}")

    class_dirs = [d for d in os.listdir(train_root) if os.path.isdir(os.path.join(train_root, d))]
    try:
        class_dirs = sorted(class_dirs, key=lambda x: int(x))
    except:
        class_dirs = sorted(class_dirs)

    paths = []
    labels = []
    for cls in class_dirs:
        cls_dir = os.path.join(train_root, cls)
        # 一般的な画像拡張子を拾う
        files = []
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
            files.extend(glob.glob(os.path.join(cls_dir, ext)))

        for f in files:
            # 絶対パスを相対パスに変換して除外リストと比較
            rel_path = os.path.relpath(f, project_root)
            if rel_path not in exclude_set:
                paths.append(f)
                labels.append(int(cls))

    if exclude_set:
        print(f"Filtered out {len(exclude_set)} excluded images. Remaining: {len(paths)} images")

    return paths, labels


class FeatureExtractionDataset(Dataset):
    """特徴量抽出用のDataset"""
    def __init__(self, image_paths, image_size=224):
        self.image_paths = image_paths
        self.transform = T.Compose([
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        img = Image.open(img_path).convert('RGB')
        img = self.transform(img)
        return img, img_path


def extract_features(model, dataloader, device):
    """全画像の特徴量を抽出"""
    model.eval()
    features = []
    paths = []

    with torch.no_grad():
        for imgs, img_paths in tqdm(dataloader, desc="Extracting features"):
            imgs = imgs.to(device)
            feat = model(imgs)
            features.append(feat.cpu().numpy())
            paths.extend(img_paths)

    features = np.vstack(features).astype(np.float32)
    return features, paths


def main():
    parser = argparse.ArgumentParser(description="Extract image features and reduce dimensions")
    parser.add_argument("--data_dir", type=str, default="./dataset", help="Dataset directory (train/<class> structure)")
    parser.add_argument("--results_dir", type=str, default="./results", help="Results directory")
    parser.add_argument("--exclude_list", type=str, default=None, help="Path to exclude list CSV (optional)")
    parser.add_argument("--model", type=str, default="efficientnet_b0", help="timm model name (default: efficientnet_b0)")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--image_size", type=int, default=224, help="Image size")
    parser.add_argument("--num_workers", type=int, default=4, help="Number of workers for DataLoader")
    parser.add_argument("--random_state", type=int, default=42, help="Random seed for dimensionality reductions")
    parser.add_argument("--skip_tsne", action="store_true", help="Skip generating t-SNE coordinates")
    parser.add_argument("--skip_pca", action="store_true", help="Skip generating PCA coordinates")
    parser.add_argument("--skip_hdbscan", action="store_true", help="Skip HDBSCAN clustering")
    parser.add_argument("--tsne_perplexity", type=float, default=30.0, help="Perplexity for t-SNE (auto-adjusted)")
    parser.add_argument("--hdbscan_min_cluster_size", type=int, default=50, help="HDBSCAN min_cluster_size")
    parser.add_argument("--hdbscan_min_samples", type=int, default=None, help="HDBSCAN min_samples (default: same as min_cluster_size)")
    args = parser.parse_args()

    project_root = os.getcwd()
    ensure_dir(args.results_dir)

    # デバイス
    device = get_device()
    print(f"Using device: {device}")

    # 画像パスとラベルの取得
    print("Gathering image paths and labels...")
    paths, labels = gather_image_paths_and_labels(args.data_dir, args.exclude_list)
    print(f"Found {len(paths)} images")

    if len(paths) == 0:
        raise RuntimeError(f"No images found in {args.data_dir}/train")

    # timmモデルのロード（特徴量抽出用）
    print(f"Loading {args.model} model...")
    model = timm.create_model(args.model, pretrained=True, num_classes=0)  # num_classes=0で分類ヘッドを除去
    model = model.to(device)
    model.eval()

    # モデルの出力次元数を確認（デバッグ用）
    with torch.no_grad():
        dummy_input = torch.randn(1, 3, args.image_size, args.image_size).to(device)
        dummy_output = model(dummy_input)
        print(f"Model output dimension: {dummy_output.shape[1]}")

    # DatasetとDataLoaderの作成
    dataset = FeatureExtractionDataset(paths, image_size=args.image_size)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                          num_workers=args.num_workers, pin_memory=True)

    # 特徴量抽出
    print("Extracting features...")
    features, extracted_paths = extract_features(model, dataloader, device)
    print(f"Extracted features shape: {features.shape}")

    # UMAPで次元削減
    print("Reducing dimensions with UMAP...")
    reducer = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=args.random_state)
    umap_coordinates = reducer.fit_transform(features)
    print(f"UMAP coordinates shape: {umap_coordinates.shape}")

    tsne_coordinates = None
    if not args.skip_tsne:
        print("Reducing dimensions with t-SNE (this may take a while)...")
        max_perplexity = max(5.0, min(args.tsne_perplexity, (len(features) - 1) / 3))
        tsne_kwargs = dict(
            n_components=2,
            perplexity=max_perplexity,
            random_state=args.random_state,
            init="pca",
        )
        tsne_signature = TSNE.__init__.__code__.co_varnames
        if "learning_rate" in tsne_signature:
            tsne_kwargs["learning_rate"] = "auto"
        if "n_iter" in tsne_signature:
            tsne_kwargs["n_iter"] = 1000
        if "verbose" in tsne_signature:
            tsne_kwargs["verbose"] = 1
        tsne = TSNE(**tsne_kwargs)
        tsne_coordinates = tsne.fit_transform(features)
        print(f"t-SNE coordinates shape: {tsne_coordinates.shape}")

    pca_coordinates = None
    if not args.skip_pca:
        print("Reducing dimensions with PCA...")
        pca = PCA(n_components=2, random_state=args.random_state)
        pca_coordinates = pca.fit_transform(features)
        print(f"PCA coordinates shape: {pca_coordinates.shape}")

    cluster_labels = None
    if not args.skip_hdbscan:
        print("Clustering with HDBSCAN on UMAP coordinates...")
        min_samples = args.hdbscan_min_samples if args.hdbscan_min_samples is not None else args.hdbscan_min_cluster_size
        clusterer = hdbscan.HDBSCAN(min_cluster_size=args.hdbscan_min_cluster_size, min_samples=min_samples)
        cluster_labels = clusterer.fit_predict(umap_coordinates)
        unique_clusters = np.unique(cluster_labels)
        if unique_clusters.size > 0:
            positive_clusters = sorted([c for c in unique_clusters if c >= 0])
            remap = {c: idx + 1 for idx, c in enumerate(positive_clusters)}
            cluster_labels = np.array([remap.get(c, -1) for c in cluster_labels], dtype=int)
            print(f"HDBSCAN produced {len(positive_clusters)} clusters (+ noise).")
        else:
            print("HDBSCAN produced no clusters.")

    # 相対パスに変換
    relative_paths = [os.path.relpath(path, project_root) for path in extracted_paths]
    path_to_label = {p: lbl for p, lbl in zip(paths, labels)}
    ordered_labels = [path_to_label[p] for p in extracted_paths]

    data = {
        'image_path': relative_paths,
        'label': ordered_labels,
        'umap_x': umap_coordinates[:, 0],
        'umap_y': umap_coordinates[:, 1],
        'x': umap_coordinates[:, 0],  # backward compatibility
        'y': umap_coordinates[:, 1],
    }

    if tsne_coordinates is not None:
        data['tsne_x'] = tsne_coordinates[:, 0]
        data['tsne_y'] = tsne_coordinates[:, 1]

    if pca_coordinates is not None:
        data['pca_x'] = pca_coordinates[:, 0]
        data['pca_y'] = pca_coordinates[:, 1]

    if cluster_labels is not None:
        data['cluster_id'] = cluster_labels

    # CSVに保存
    df = pd.DataFrame(data)

    output_path = os.path.join(args.results_dir, "tsne_coordinates.csv")
    df.to_csv(output_path, index=False)
    print(f"Saved coordinates to {output_path}")
    print(f"Total images: {len(df)}")


if __name__ == "__main__":
    main()
