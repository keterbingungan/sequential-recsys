import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch

# --- Konfigurasi Path ---
PROJECT_ROOT = Path(__file__).resolve().parent
AUTHOR_REPO = PROJECT_ROOT / "paper_implementation"
MODEL_PATH = PROJECT_ROOT / "models/sasrec_pps_model_bundle"
UI_USERS_PATH = PROJECT_ROOT / "data/sandbox/ui_featured_15.csv"
HISTORY_PATH = PROJECT_ROOT / "data/sandbox/lastfm_150users.parquet"  # Opsional untuk menampilkan riwayat lagu

if str(AUTHOR_REPO) not in sys.path:
    sys.path.insert(0, str(AUTHOR_REPO))

from recommenders.sequential.SASRec.sasrec import SASRec, SASRecConfig

st.set_page_config(
    page_title="SASRec-PPS Interactive Sandbox",
    page_icon="🎵",
    layout="wide",
)


# --- Loader dengan Caching ---
@st.cache_data
def load_ui_users(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required_cols = {"user_id", "interaction_count", "unique_items", "avg_pop_score", "segment"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Kolom berikut tidak ditemukan di {path.name}: {missing}")
    return df


def _load_torch_bundle(path: Path):
    """Load PyTorch checkpoint from either a .pt file or an extracted bundle directory."""
    if path.is_dir():
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
            for file_path in path.rglob("*"):
                if file_path.is_file():
                    arcname = f"{path.name}/{file_path.relative_to(path).as_posix()}"
                    zf.write(file_path, arcname)
        buf.seek(0)
        return torch.load(buf, map_location="cpu", weights_only=True)
    return torch.load(path, map_location="cpu", weights_only=True)


@st.cache_resource
def load_model_checkpoint(path: Path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = _load_torch_bundle(path)
    required_keys = {
        "format_version",
        "state_dict",
        "model_config",
        "item_to_index",
        "index_to_item",
        "user_histories",
    }
    missing = required_keys - checkpoint.keys()
    if missing:
        raise ValueError(f"Checkpoint metadata is incomplete; missing: {sorted(missing)}")
    if checkpoint["format_version"] != 1:
        raise ValueError(f"Unsupported checkpoint format: {checkpoint['format_version']}")

    config = checkpoint["model_config"]
    num_items = int(config["num_items"])
    if int(config["pad_item_id"]) != num_items:
        raise ValueError("Checkpoint padding ID does not match the number of items.")
    if len(checkpoint["item_to_index"]) != num_items or len(checkpoint["index_to_item"]) != num_items:
        raise ValueError("Checkpoint item mappings do not match the model vocabulary size.")

    model_config = SASRecConfig(
        num_items=num_items,
        sequence_length=int(config["sequence_length"]),
        embedding_dim=int(config["embedding_size"]),
        num_heads=int(config["num_heads"]),
        num_blocks=int(config["num_blocks"]),
        dropout_rate=float(config["dropout_rate"]),
    )
    model = SASRec(model_config).to(device)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()

    return {
        "model": model,
        "device": device,
        "config": config,
        "item_to_index": checkpoint["item_to_index"],
        "index_to_item": checkpoint["index_to_item"],
        "user_histories": checkpoint["user_histories"],
    }


@st.cache_data
def load_optional_history(path: Path) -> pd.DataFrame | None:
    if path.exists():
        return pd.read_parquet(path, columns=["user_id", "timestamp", "item_id"])
    return None


def get_recommendations(
    bundle: dict,
    user_id: str,
    top_k: int,
    pps_weight: float,
    history_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    model = bundle["model"]
    config = bundle["config"]
    user_histories = bundle["user_histories"]
    item_to_index = bundle["item_to_index"]
    device = bundle["device"]
    seq = user_histories.get(user_id, [])
    if not seq and history_df is not None:
        user_items = (
            history_df[history_df["user_id"] == user_id]
            .sort_values("timestamp")["item_id"]
            .tolist()
        )
        seq = [item_to_index[iid] for iid in user_items if iid in item_to_index]
    if not seq:
        raise ValueError(f"Riwayat sequence untuk user '{user_id}' tidak ditemukan di checkpoint.")

    sequence_length = int(config["sequence_length"])
    num_items = int(config["num_items"])
    pad_item_id = int(config["pad_item_id"])
    seq = seq[-sequence_length:]
    seq = [pad_item_id] * (sequence_length - len(seq)) + seq
    seq_tensor = torch.tensor([seq], dtype=torch.long, device=device)

    with torch.no_grad():
        hidden, _ = model(seq_tensor)
        sasrec_logits = model.get_logits(hidden)[:, -1, :]

        item_counts = torch.bincount(seq_tensor[0], minlength=num_items + 2).float()
        item_counts += float(config["eps"])
        item_counts[num_items:] = float(config["eps"])
        probabilities = item_counts / item_counts.max()
        normalized_probabilities = probabilities / probabilities[:num_items].sum()
        pps_logits = -(
            torch.log(1.0 - normalized_probabilities)
            - torch.log(normalized_probabilities)
        )
        scores = sasrec_logits[0, :num_items] + pps_weight * pps_logits[:num_items]

    top_scores, top_indices = torch.topk(scores, k=min(top_k, num_items))
    index_to_item = bundle["index_to_item"]
    return pd.DataFrame([
        {
            "Rank": rank,
            "Track": index_to_item.get(int(index), f"Item #{index}"),
            "Score": round(float(score), 4),
            "PPS score": round(float(pps_logits[index]), 4),
        }
        for rank, (index, score) in enumerate(
            zip(top_indices.cpu().tolist(), top_scores.cpu().tolist()),
            start=1,
        )
    ])


# --- UI Utama ---
st.title("🎵 SASRec-PPS Interactive Sandbox")
st.caption("Eksplorasi rekomendasi musik berbasis *Personalized Popularity Sensitivity*.")

# Validasi keberadaan file
if not UI_USERS_PATH.exists():
    st.error(f"File `{UI_USERS_PATH.name}` tidak ditemukan di `{PROJECT_ROOT}`.")
    st.stop()

if not MODEL_PATH.exists():
    st.error(f"File `{MODEL_PATH.name}` tidak ditemukan di `{PROJECT_ROOT}`.")
    st.stop()

users_df = load_ui_users(UI_USERS_PATH)
model_bundle = load_model_checkpoint(MODEL_PATH)
history_df = load_optional_history(HISTORY_PATH)
available_user_ids = set(model_bundle["user_histories"])
if history_df is not None:
    item_to_index = model_bundle["item_to_index"]
    for uid in users_df["user_id"].tolist():
        if uid not in available_user_ids:
            uid_items = history_df.loc[history_df["user_id"] == uid, "item_id"]
            if any(iid in item_to_index for iid in uid_items):
                available_user_ids.add(uid)
supported_users_df = users_df[users_df["user_id"].isin(available_user_ids)]
unsupported_user_count = len(users_df) - len(supported_users_df)
if supported_users_df.empty:
    st.error("None of the users in the profile file have histories in the checkpoint.")
    st.stop()
if unsupported_user_count:
    st.warning(
        f"{unsupported_user_count} profile(s) are unavailable because their histories "
        "were not saved in the checkpoint."
    )

# --- Sidebar: Kontrol Sandbox ---
with st.sidebar:
    st.header("Pengaturan Sandbox")

    segments = ["Semua"] + sorted(users_df["segment"].dropna().unique().tolist())
    selected_segment = st.selectbox("Filter Segmen Pendengar", segments)

    filtered_users = (
        users_df if selected_segment == "Semua"
        else users_df[users_df["segment"] == selected_segment]
    )
    available_users = filtered_users[
        filtered_users["user_id"].isin(available_user_ids)
    ]["user_id"].tolist()
    if not available_users:
        st.info("Tidak ada pengguna pada segmen ini dengan riwayat di checkpoint.")
        st.stop()

    selected_user_id = st.selectbox(
        "Pilih Pengguna",
        options=available_users,
        format_func=lambda uid: (
            f"{uid} ({filtered_users.loc[filtered_users['user_id'] == uid, 'segment'].values[0]})"
        ),
    )
    if selected_user_id is None:
        st.stop()

    st.divider()
    top_k = st.slider("Jumlah Rekomendasi (Top-K)", min_value=5, max_value=20, value=10, step=1)
    pps_weight = st.slider(
        "Sensitivitas Popularitas (PPS Scale)",
        min_value=0.0,
        max_value=2.0,
        value=1.0,
        step=0.1,
        help="1.0 = bawaan model, < 1.0 = lebih niche/long-tail, > 1.0 = lebih mainstream.",
    )

# --- Profil Pengguna Terpilih ---
user_row = users_df[users_df["user_id"] == selected_user_id].iloc[0]

st.subheader(f"Profil Pengguna: `{selected_user_id}`")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Segmen", str(user_row["segment"]))
col2.metric("Mainstreaminess", f"{user_row['avg_pop_score'] * 100:.1f}%")
col3.metric("Total Interaksi", f"{int(user_row['interaction_count']):,}")
col4.metric("Lagu Unik", f"{int(user_row['unique_items']):,}")

st.progress(float(np.clip(user_row["avg_pop_score"], 0.0, 1.0)))

st.divider()

# --- Konten Utama: Rekomendasi & Riwayat ---
left_col, right_col = st.columns([3, 2], gap="large")

with left_col:
    st.subheader(f"Top-{top_k} Rekomendasi (SASRec-PPS)")
    try:
        rec_df = get_recommendations(
            model_bundle, selected_user_id, top_k=top_k, pps_weight=pps_weight, history_df=history_df
        )
        st.dataframe(rec_df, use_container_width=True, hide_index=True)
    except Exception as e:
        st.warning(f"Gagal menghasilkan rekomendasi: {e}")

with right_col:
    st.subheader("Riwayat Terakhir Pengguna")
    if history_df is not None:
        user_hist = (
            history_df[history_df["user_id"] == selected_user_id]
            .sort_values("timestamp", ascending=False)
            .head(10)[["timestamp", "item_id"]]
            .rename(columns={"timestamp": "Waktu", "item_id": "Track"})
        )
        if not user_hist.empty:
            st.dataframe(user_hist, use_container_width=True, hide_index=True)
        else:
            st.info("Riwayat untuk pengguna ini tidak ditemukan di file parquet.")
    else:
        st.info("Tambahkan `data/sandbox/lastfm_150users.parquet` untuk menampilkan riwayat lagu terakhir.")