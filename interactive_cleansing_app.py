#!/usr/bin/env python3
"""
Enhanced Dash application for interactive image cleansing with advanced UI controls.
"""
import argparse
import base64
import io
import os
from typing import Dict, List, Optional, Tuple

from dash import ALL, Dash, Input, Output, State, dcc, html, no_update, ctx
from dash.exceptions import PreventUpdate
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image


def load_dataframe(results_dir: str) -> pd.DataFrame:
    csv_path = os.path.join(results_dir, "tsne_coordinates.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Coordinates file not found: {csv_path}")
    df = pd.read_csv(csv_path)
    if "umap_x" not in df.columns and {"x", "y"}.issubset(df.columns):
        df = df.rename(columns={"x": "umap_x", "y": "umap_y"})
    required_cols = {"image_path", "label", "umap_x", "umap_y"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in CSV: {missing}")
    return df


def prepare_embeddings(df: pd.DataFrame) -> Tuple[Dict[str, Tuple[str, str]], Dict[str, str]]:
    embedding_axes: Dict[str, Tuple[str, str]] = {}
    label_map = {
        "umap": ("umap_x", "umap_y"),
        "tsne": ("tsne_x", "tsne_y"),
        "pca": ("pca_x", "pca_y"),
    }
    for key, cols in label_map.items():
        if set(cols).issubset(df.columns):
            embedding_axes[key] = cols
    if not embedding_axes:
        raise ValueError("No embedding columns detected. Re-run preprocess_features.py.")
    labels = {"umap": "UMAP", "tsne": "t-SNE", "pca": "PCA"}
    return embedding_axes, labels


def read_exclude_list(path: str) -> pd.DataFrame:
    if os.path.exists(path):
        df = pd.read_csv(path)
        if "image_path" not in df.columns:
            raise ValueError(f"{path} must contain an 'image_path' column.")
        if "label" not in df.columns:
            df["label"] = ""
        if "tag" not in df.columns:
            df["tag"] = ""
        return df
    return pd.DataFrame(columns=["image_path", "label", "tag"])


def build_dash_app(df: pd.DataFrame, exclude_list_path: str) -> Dash:
    embedding_axes, embedding_labels = prepare_embeddings(df)
    df = df.copy()
    df["label_str"] = df["label"].astype(str)
    label_options = [{"label": lbl, "value": lbl} for lbl in sorted(df["label_str"].unique())]

    cluster_available = "cluster_id" in df.columns
    if cluster_available:
        df["cluster_str"] = df["cluster_id"].fillna(-1).astype(int).astype(str)
        cluster_values = sorted(df["cluster_str"].unique(), key=lambda v: int(v))
        cluster_options = [{"label": cid, "value": cid} for cid in cluster_values]
    else:
        df["cluster_str"] = "N/A"
        cluster_options = []

    label_lookup = dict(zip(df["image_path"], df["label_str"]))
    exclude_df = read_exclude_list(exclude_list_path)
    excluded_paths = set(exclude_df["image_path"].tolist())

    palette_label = px.colors.qualitative.Set2 + px.colors.qualitative.Set3
    palette_cluster = px.colors.qualitative.Light24 + px.colors.qualitative.Alphabet

    def assign_colors(values: List[str], palette: List[str]) -> Dict[str, str]:
        unique_vals = list(dict.fromkeys(values))
        return {val: palette[i % len(palette)] for i, val in enumerate(unique_vals)}

    def filter_dataframe(
        labels: Optional[List[str]], clusters: Optional[List[str]], exclude_paths: Optional[set] = None
    ) -> pd.DataFrame:
        subset = df
        if labels:
            subset = subset[subset["label_str"].isin(labels)]
        if clusters and cluster_available:
            subset = subset[subset["cluster_str"].isin(clusters)]
        if exclude_paths:
            subset = subset[~subset["image_path"].isin(exclude_paths)]
        return subset

    def build_selection_entries(selected_data, excluded_set):
        entries = []
        seen = set()
        skipped_any = False
        if not selected_data or "points" not in selected_data or not selected_data["points"]:
            return entries, skipped_any
        for point in selected_data["points"]:
            customdata = point.get("customdata")
            if not customdata:
                continue
            image_path = customdata[0]
            if image_path in excluded_set:
                skipped_any = True
                continue
            if image_path in seen:
                continue
            seen.add(image_path)
            label_value = customdata[1] if len(customdata) > 1 else "N/A"
            cluster_value = customdata[2] if len(customdata) > 2 else "N/A"
            entries.append(
                {
                    "image_path": image_path,
                    "label": label_value,
                    "cluster": cluster_value,
                }
            )
        return entries, skipped_any

    def create_scatter_figure(
        embedding_key: str,
        color_mode: str,
        selected_labels: List[str],
        selected_clusters: List[str],
        exclude_paths: Optional[set],
    ) -> go.Figure:
        axes = embedding_axes[embedding_key]
        subset = filter_dataframe(selected_labels, selected_clusters, exclude_paths).dropna(subset=list(axes))
        fig = go.Figure()
        color_field = "label_str"
        palette = palette_label
        if color_mode == "cluster" and cluster_available:
            color_field = "cluster_str"
            palette = palette_cluster
        if not subset.empty:
            color_map = assign_colors(subset[color_field].tolist(), palette)
            for value, color in color_map.items():
                cat_df = subset[subset[color_field] == value]
                customdata = cat_df[["image_path", "label_str", "cluster_str"]].fillna("N/A").to_numpy()
                prefix = "Class" if color_field == "label_str" else "Cluster"
                fig.add_trace(
                    go.Scattergl(
                        x=cat_df[axes[0]],
                        y=cat_df[axes[1]],
                        mode="markers",
                        name=f"{prefix} {value}",
                        marker=dict(color=color, size=6, opacity=0.85),
                        customdata=customdata,
                        hovertemplate="<b>%{customdata[0]}</b><br>Label: %{customdata[1]}"
                        "<br>Cluster: %{customdata[2]}<extra></extra>",
                    )
                )
        full_excluded = set(excluded_paths)
        if exclude_paths:
            full_excluded |= set(exclude_paths)
        if full_excluded:
            excluded_df = df[df["image_path"].isin(full_excluded)].dropna(subset=list(axes))
            if not excluded_df.empty:
                customdata_ex = excluded_df[["image_path", "label_str", "cluster_str"]].fillna("N/A").to_numpy()
                fig.add_trace(
                    go.Scattergl(
                        x=excluded_df[axes[0]],
                        y=excluded_df[axes[1]],
                        mode="markers",
                        name="Already excluded",
                        marker=dict(color="gray", size=4, opacity=0.25),
                        customdata=customdata_ex,
                        hovertemplate="<b>Excluded</b><br>%{customdata[0]}<extra></extra>",
                    )
                )
        if not fig.data:
            fig.add_annotation(
                text="表示できるデータがありません",
                showarrow=False,
                xref="paper",
                yref="paper",
                x=0.5,
                y=0.5,
            )
        fig.update_layout(
            dragmode="select",
            uirevision=f"scatter-{embedding_key}",
            height=800,
            margin=dict(l=10, r=10, t=40, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        fig.update_xaxes(title=embedding_labels.get(embedding_key, embedding_key) + " 1")
        fig.update_yaxes(
            title=embedding_labels.get(embedding_key, embedding_key) + " 2",
            scaleanchor="x",
            scaleratio=1,
        )
        return fig

    def summarize_selection(selected_paths: List[str], embedding_key: str) -> html.Div:
        if not selected_paths:
            return html.Div("現在選択されている点はありません。", style={"color": "#999"})
        subset = df[df["image_path"].isin(selected_paths)]
        count = len(subset)
        label_counts = subset["label_str"].value_counts().sort_index()
        cluster_counts = subset["cluster_str"].value_counts().sort_index() if cluster_available else None
        overlap = subset["image_path"].isin(excluded_paths).sum()
        axes = embedding_axes[embedding_key]
        coord_df = subset[list(axes)].dropna()
        if len(coord_df) > 400:
            coord_df = coord_df.sample(400, random_state=42)
        mean_dist = None
        if len(coord_df) >= 2:
            coords = coord_df.to_numpy()
            diff = coords[:, None, :] - coords[None, :, :]
            dist = np.sqrt(np.sum(diff**2, axis=2))
            triu = dist[np.triu_indices(len(coords), 1)]
            if len(triu) > 0:
                mean_dist = float(triu.mean())
        items: List[html.Div] = [
            html.P(f"選択数: {count}"),
            html.P(f"既除外との重複: {overlap}"),
        ]
        if mean_dist is not None:
            items.append(html.P(f"{embedding_labels.get(embedding_key, embedding_key)} 平均距離: {mean_dist:.3f}"))
        items.append(
            html.Div(
                [
                    html.Strong("ラベル比率"),
                    html.Ul([html.Li(f"{lbl}: {val}") for lbl, val in label_counts.items()]),
                ],
                style={"marginTop": 6, "paddingLeft": 12},
            )
        )
        if cluster_available:
            items.append(
                html.Div(
                    [
                        html.Strong("クラスタ比率"),
                        html.Ul([html.Li(f"{cid}: {val}") for cid, val in cluster_counts.items()]),
                    ],
                    style={"marginTop": 6, "paddingLeft": 12},
                )
            )
        return html.Div(items, style={"fontSize": 12})

    color_mode_options = [{"label": "ラベル", "value": "label"}]
    if cluster_available:
        color_mode_options.append({"label": "クラスタ", "value": "cluster"})

    embedding_tab_defs = [(key, embedding_labels.get(key, key.upper())) for key in embedding_axes.keys()]

    app = Dash(__name__)
    app.title = "Interactive Image Cleansing"

    app.layout = html.Div(
        [
            dcc.Store(id="selection-store", data=[]),
            dcc.Store(id="selection-skipped", data=False),
            dcc.Store(id="exclude-store", data=list(excluded_paths)),
            html.H1("Interactive Image Cleansing"),
            html.Div(
                [
                    html.Div(
                        [
                            html.H3("フィルター"),
                            html.Label("ラベル", style={"fontWeight": "bold"}),
                            dcc.Dropdown(
                                id="label-filter",
                                options=label_options,
                                value=[opt["value"] for opt in label_options],
                                multi=True,
                                placeholder="ラベルを選択",
                                style={"marginBottom": 10},
                            ),
                            html.Label("クラスタ", style={"fontWeight": "bold"}),
                            dcc.Dropdown(
                                id="cluster-filter",
                                options=cluster_options,
                                value=[opt["value"] for opt in cluster_options] if cluster_options else [],
                                multi=True,
                                placeholder="クラスタを選択",
                                disabled=not cluster_available,
                            ),
                            html.Div(
                                [
                                    html.Button(
                                        "選択を保存",
                                        id="save-button-left",
                                        n_clicks=0,
                                        style={"width": "100%", "fontWeight": "bold"},
                                    ),
                                ],
                                style={"marginTop": 12},
                            ),
                            html.Div(id="save-status", style={"marginTop": 8, "fontSize": 12}),
                        ],
                        style={"flex": "0 0 24%", "paddingRight": 10, "borderRight": "1px solid #eee"},
                    ),
                    html.Div(
                        [
                            html.Div(
                                [
                                    html.Div(
                                        id="status-text",
                                        children="選択されていません",
                                        style={"fontWeight": "bold"},
                                    ),
                                    html.Div(
                                        [
                                            html.Span("色分け: "),
                                            dcc.RadioItems(
                                                id="color-mode",
                                                options=color_mode_options,
                                                value=color_mode_options[0]["value"],
                                                inline=True,
                                            ),
                                        ],
                                        style={"marginTop": 6},
                                    ),
                                ],
                                style={"marginBottom": 10},
                            ),
                            dcc.Tabs(
                                id="embedding-tabs",
                                value=embedding_tab_defs[0][0],
                                children=[dcc.Tab(label=label, value=key) for key, label in embedding_tab_defs],
                            ),
                            dcc.Graph(
                                id="scatter-plot",
                                config={"displaylogo": False, "modeBarButtonsToAdd": ["lasso2d", "select2d"]},
                                style={"marginTop": 10, "height": "80vh", "maxHeight": "900px"},
                            ),
                            html.Div(
                                [
                                    html.H4("選択統計"),
                                    html.Div(id="selection-stats", style={"minHeight": 120}),
                                ],
                                style={"marginTop": 12, "border": "1px solid #eee", "padding": 10, "borderRadius": 6},
                            ),
                            html.Div(
                                [
                                    html.H4("選択中の画像"),
                                    html.Div(
                                        id="selection-preview",
                                        style={
                                            "minHeight": 120,
                                            "border": "1px solid #eee",
                                            "padding": 10,
                                            "borderRadius": 6,
                                            "display": "flex",
                                            "flexWrap": "wrap",
                                            "gap": "10px",
                                        },
                                    ),
                                    html.Button(
                                        "選択を保存",
                                        id="save-button-preview",
                                        n_clicks=0,
                                        style={"marginTop": 12, "fontWeight": "bold"},
                                    ),
                                    html.Div(id="save-status-preview", style={"marginTop": 6, "fontSize": 12}),
                                ],
                                style={"marginTop": 12},
                            ),
                        ],
                        style={"flex": "1 1 52%", "padding": "0 10px"},
                    ),
                    html.Div(
                        [
                            html.H3("Image Preview"),
                            html.Div(
                                id="image-preview-container",
                                children=[html.P("ホバーしてプレビュー", style={"color": "#999", "fontStyle": "italic"})],
                                style={
                                    "minHeight": 240,
                                    "display": "flex",
                                    "alignItems": "center",
                                    "justifyContent": "center",
                                    "backgroundColor": "#fafafa",
                                },
                            ),
                            html.Div(id="image-info", style={"padding": 10, "marginTop": 10, "fontSize": 12}),
                        ],
                        style={"flex": "0 0 24%", "paddingLeft": 10, "borderLeft": "1px solid #eee"},
                    ),
                ],
                style={"display": "flex", "gap": "20px", "alignItems": "flex-start"},
            ),
        ]
    )

    @app.callback(
        Output("scatter-plot", "figure"),
        Input("embedding-tabs", "value"),
        Input("color-mode", "value"),
        Input("label-filter", "value"),
        Input("cluster-filter", "value"),
        Input("exclude-store", "data"),
    )
    def update_figures(embedding_key, color_mode, label_values, cluster_values, exclude_data):
        selected_labels = label_values or []
        selected_clusters = cluster_values or []
        exclude_set = set(exclude_data or [])
        scatter_fig = create_scatter_figure(
            embedding_key, color_mode, selected_labels, selected_clusters, exclude_set
        )
        return scatter_fig

    @app.callback(Output("status-text", "children"), Input("selection-store", "data"))
    def update_status_text(selection_data):
        if selection_data:
            return f"選択中: {len(selection_data)} 件"
        return "選択されていません"

    @app.callback(
        Output("selection-store", "data"),
        Output("selection-skipped", "data"),
        Input("scatter-plot", "selectedData"),
        State("exclude-store", "data"),
    )
    def sync_selection_store(selected_data, exclude_data):
        excluded_set = set(exclude_data or [])
        entries, skipped = build_selection_entries(selected_data, excluded_set)
        return entries, skipped

    @app.callback(
        Output("selection-stats", "children"),
        Input("selection-store", "data"),
        Input("selection-skipped", "data"),
        Input("embedding-tabs", "value"),
    )
    def update_selection_stats(selection_data, selection_skipped, embedding_key):
        if not selection_data:
            if selection_skipped:
                return html.Div("選択された画像は既に除外済みです。", style={"color": "#d97706"})
            return html.Div("現在選択されていないため統計はありません。", style={"color": "#999"})
        paths = [row.get("image_path") for row in selection_data if "image_path" in row]
        paths = [p for p in paths if p]
        if not paths:
            return html.Div("現在選択されていないため統計はありません。", style={"color": "#999"})
        return summarize_selection(paths, embedding_key)

    @app.callback(
        Output("selection-preview", "children"),
        Input("selection-store", "data"),
        Input("selection-skipped", "data"),
    )
    def update_selection_preview(selection_data, selection_skipped):
        if not selection_data:
            if selection_skipped:
                return html.Div("選択した画像は既に除外済みです。", style={"color": "#d97706"})
            return html.Div("現在選択されている画像はありません。", style={"color": "#999"})
        cards = []
        for row in selection_data:
            image_path = row.get("image_path")
            if not image_path:
                continue
            abs_path = os.path.join(os.getcwd(), image_path)
            if not os.path.exists(abs_path):
                thumb = html.Div(f"{image_path} が見つかりません", style={"color": "#d9534f", "fontSize": 11})
            else:
                try:
                    with Image.open(abs_path) as img:
                        img = img.convert("RGB")
                        img.thumbnail((300, 300))
                        buffer = io.BytesIO()
                        img.save(buffer, format="JPEG")
                    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
                    thumb = html.Img(src=f"data:image/jpeg;base64,{encoded}", style={"maxWidth": "280px", "maxHeight": "280px", "width": "100%"})
                except Exception as exc:
                    thumb = html.Div(f"プレビュー失敗: {exc}", style={"color": "#d9534f", "fontSize": 11})
            cards.append(
                html.Button(
                    thumb,
                    id={"type": "preview-thumb", "path": image_path},
                    n_clicks=0,
                    style={
                        "flex": "0 0 180px",
                        "display": "flex",
                        "justifyContent": "center",
                        "alignItems": "center",
                        "border": "1px solid #f0f0f0",
                        "padding": 4,
                        "borderRadius": 4,
                        "backgroundColor": "#fff",
                        "cursor": "pointer",
                    },
                )
            )
        if not cards:
            return html.Div("画像パスを取得できませんでした。", style={"color": "#d9534f"})
        return cards

    @app.callback(
        Output("selection-store", "data", allow_duplicate=True),
        Output("selection-skipped", "data", allow_duplicate=True),
        Input({"type": "preview-thumb", "path": ALL}, "n_clicks"),
        State("selection-store", "data"),
        prevent_initial_call=True,
    )
    def remove_from_selection(thumbnail_clicks, selection_data):
        if not selection_data:
            raise PreventUpdate
        trigger = ctx.triggered_id
        if not trigger or trigger.get("type") != "preview-thumb":
            raise PreventUpdate
        path = trigger.get("path")
        if not path:
            raise PreventUpdate
        updated = [row for row in selection_data if row.get("image_path") != path]
        return updated, False

    @app.callback(
        Output("selection-store", "data", allow_duplicate=True),
        Output("selection-skipped", "data", allow_duplicate=True),
        Output("exclude-store", "data", allow_duplicate=True),
        Output("save-status", "children"),
        Output("save-status-preview", "children"),
        Input("save-button-left", "n_clicks"),
        Input("save-button-preview", "n_clicks"),
        State("selection-store", "data"),
        State("selection-skipped", "data"),
        State("exclude-store", "data"),
        State("scatter-plot", "selectedData"),
        prevent_initial_call=True,
    )
    def save_selected_direct(
        n_clicks_left, n_clicks_preview, selection_data, selection_skipped, exclude_data, selected_data_state
    ):
        trigger = ctx.triggered_id
        if not trigger:
            raise PreventUpdate
        message_left = no_update
        message_preview = no_update
        exclude_set = set(exclude_data or [])
        entries = selection_data or []
        skipped_flag = selection_skipped
        if not entries:
            entries, skipped_from_state = build_selection_entries(selected_data_state, exclude_set)
            skipped_flag = skipped_flag or skipped_from_state
        if not entries:
            if skipped_flag:
                warning = html.Div("選択した画像は既に除外済みです。", style={"color": "#d97706"})
            else:
                warning = html.Div("選択されている画像がありません。", style={"color": "#d9534f"})
            if trigger == "save-button-left":
                message_left = warning
            else:
                message_preview = warning
            return no_update, False, no_update, message_left, message_preview
        unique_paths = [row.get("image_path") for row in entries if row.get("image_path")]
        unique_paths = list(dict.fromkeys(unique_paths))
        if not unique_paths:
            warning = html.Div("画像パスを取得できませんでした。", style={"color": "#d9534f"})
            if trigger == "save-button-left":
                message_left = warning
            else:
                message_preview = warning
            return no_update, False, no_update, message_left, message_preview
        try:
            existing_df = read_exclude_list(exclude_list_path)
        except Exception as exc:
            error = html.Div(f"除外リストの読み込みに失敗しました: {exc}", style={"color": "#d9534f"})
            if trigger == "save-button-left":
                message_left = error
            else:
                message_preview = error
            return no_update, no_update, message_left, message_preview
        new_rows = pd.DataFrame(
            {
                "image_path": unique_paths,
                "label": [label_lookup.get(path, "N/A") for path in unique_paths],
                "tag": "exclude",
            }
        )
        combined = pd.concat(
            [
                existing_df[~existing_df["image_path"].isin(new_rows["image_path"])],
                new_rows,
            ],
            ignore_index=True,
        )
        combined = combined.drop_duplicates("image_path", keep="last").sort_values("image_path")
        combined.to_csv(exclude_list_path, index=False)
        excluded_paths.update(combined["image_path"].tolist())
        updated_excludes = sorted(set(exclude_data or []).union(unique_paths))
        success = html.Div(
            f"{len(unique_paths)} 件を保存しました。（合計 {len(combined)} 件）",
            style={"color": "#2c7a7b", "fontWeight": "bold"},
        )
        if trigger == "save-button-left":
            message_left = success
            message_preview = no_update
        else:
            message_preview = success
            message_left = no_update
        return [], False, updated_excludes, message_left, message_preview

    @app.callback(
        Output("image-preview-container", "children"),
        Output("image-info", "children"),
        Input("scatter-plot", "hoverData"),
    )
    def update_image_preview(hover_data):
        placeholder = html.P("ホバーしてプレビュー", style={"color": "#999", "fontStyle": "italic"})
        if not hover_data or "points" not in hover_data or not hover_data["points"]:
            return placeholder, ""
        try:
            point = hover_data["points"][0]
            customdata = point.get("customdata")
            if not customdata:
                return placeholder, ""
            image_path = customdata[0]
            label_value = customdata[1] if len(customdata) > 1 else "N/A"
            cluster_value = customdata[2] if len(customdata) > 2 else "N/A"
            abs_path = os.path.join(os.getcwd(), image_path)
            if not os.path.exists(abs_path):
                return html.P(f"{image_path} が見つかりません。", style={"color": "#d9534f"}), ""
            with open(abs_path, "rb") as f:
                encoded = base64.b64encode(f.read()).decode("utf-8")
            img_src = f"data:image/jpeg;base64,{encoded}"
            is_excluded = image_path in excluded_paths
            status_text = "Already Excluded" if is_excluded else "Active"
            status_color = "#d97706" if is_excluded else "#2f855a"
            preview_html = html.Div(
                [html.Img(src=img_src, style={"maxWidth": "100%", "maxHeight": "420px"})],
                style={"display": "flex", "justifyContent": "center"},
            )
            info_html = html.Div(
                [
                    html.P(f"Path: {image_path}", style={"wordBreak": "break-all", "marginBottom": 4}),
                    html.P(f"Label: {label_value}", style={"marginBottom": 4}),
                    html.P(f"Cluster: {cluster_value}", style={"marginBottom": 4}),
                    html.P(status_text, style={"color": status_color, "fontWeight": "bold"}),
                ]
            )
            return preview_html, info_html
        except Exception as exc:
            return (
                html.P(f"プレビューに失敗しました: {exc}", style={"color": "#d9534f"}),
                html.Pre(str(exc), style={"fontSize": 11, "whiteSpace": "pre-wrap"}),
            )

    return app


def main():
    parser = argparse.ArgumentParser(description="Interactive image cleansing Dash app")
    parser.add_argument("--results_dir", type=str, default="./results", help="Directory containing tsne_coordinates.csv")
    parser.add_argument(
        "--exclude_list",
        type=str,
        default="irrelevant_images_list.csv",
        help="Path to the exclude list CSV",
    )
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Dash host")
    parser.add_argument("--port", type=int, default=8050, help="Dash port")
    args = parser.parse_args()

    df = load_dataframe(args.results_dir)
    app = build_dash_app(df, args.exclude_list)
    app.run(debug=True, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
