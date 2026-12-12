import html
import io
import sys
import zipfile
from pathlib import Path

import pandas as pd
import streamlit as st
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
PAPER_REPO = PROJECT_ROOT / "paper_implementation"
if str(PAPER_REPO) not in sys.path:
    sys.path.insert(0, str(PAPER_REPO))

from recommenders.sequential.SASRec.sasrec import SASRec, SASRecConfig

DATA_DIR = PROJECT_ROOT / "data" / "sandbox"
MODEL_PATH = PROJECT_ROOT / "models" / "sasrec_pps_model_bundle"
UI_USERS_PATH = DATA_DIR / "ui_featured_15.csv"
INTERACTIONS_PATH = DATA_DIR / "lastfm_150users.parquet"

SEGMENT_META = {
    "Niche": {
        "accent": "#8B83F9",
        "hero_bg": "linear-gradient(135deg, rgba(139, 131, 249, 0.24) 0%, rgba(28, 28, 28, 0.94) 55%, rgba(18, 18, 20, 0.98) 100%)",
        "desc": "Eksplorasi katalog non-mainstream dengan kecenderungan long-tail.",
    },
    "Balanced": {
        "accent": "#CDEB77",
        "hero_bg": "linear-gradient(135deg, rgba(78, 132, 44, 0.30) 0%, rgba(98, 212, 223, 0.12) 45%, rgba(22, 22, 24, 0.98) 100%)",
        "desc": "Keseimbangan antara rilisan populer dan eksplorasi katalog niche.",
    },
    "Mainstream": {
        "accent": "#62D4DF",
        "hero_bg": "linear-gradient(135deg, rgba(244, 95, 82, 0.24) 0%, rgba(139, 131, 249, 0.16) 45%, rgba(22, 22, 24, 0.98) 100%)",
        "desc": "Preferensi kuat pada lagu-lagu populer lintas komunitas.",
    },
}

CARD_GRADIENTS = [
    "linear-gradient(135deg, #1C1C1C 0%, #4E842C 62%, #CDEB77 100%)",
    "linear-gradient(135deg, #1C1C1C 0%, #8B83F9 62%, #B9E3FB 100%)",
    "linear-gradient(135deg, #1C1C1C 0%, #F45F52 62%, #8B83F9 100%)",
    "linear-gradient(135deg, #1C1C1C 0%, #2C5E6B 55%, #62D4DF 100%)",
]


st.set_page_config(
    page_title="Lastify — SASRec + PPS",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_spotify_css():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        :root {
            --sf-font: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", "Inter", "Segoe UI", system-ui, sans-serif;
        }

        html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stSidebar"],
        [data-testid="stHeader"], .stMarkdown, .stText, p, span, div, label,
        button, input, select, textarea, h1, h2, h3, h4, th, td {
            font-family: var(--sf-font) !important;
            -webkit-font-smoothing: antialiased;
            -moz-osx-font-smoothing: grayscale;
        }

        .stApp {
            background-color: #111113;
            background-image:
                url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='220' height='220'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.85' numOctaves='3' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='220' height='220' filter='url(%23n)' opacity='0.045'/%3E%3C/svg%3E"),
                url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1200 800' fill='none'%3E%3Cg stroke='%23B9E3FB' stroke-opacity='0.055' stroke-width='1.1'%3E%3Cpath d='M-80 140 C 160 60, 290 250, 520 170 S 880 40, 1280 160'/%3E%3Cpath d='M-80 200 C 180 110, 320 310, 560 225 S 900 95, 1280 220'/%3E%3Cpath d='M-80 265 C 200 170, 350 370, 600 280 S 920 155, 1280 285'/%3E%3Cpath d='M-80 540 C 150 470, 310 640, 540 560 S 910 450, 1280 570'/%3E%3Cpath d='M-80 610 C 170 535, 340 705, 580 620 S 930 515, 1280 635'/%3E%3C/g%3E%3C/svg%3E"),
                radial-gradient(ellipse 34% 48% at 0% 14%, rgba(78, 132, 44, 0.24), transparent 72%),
                radial-gradient(ellipse 32% 45% at 0% 84%, rgba(244, 95, 82, 0.16), transparent 72%),
                radial-gradient(ellipse 36% 48% at 100% 18%, rgba(139, 131, 249, 0.24), transparent 72%),
                radial-gradient(ellipse 34% 46% at 100% 82%, rgba(98, 212, 223, 0.18), transparent 72%);
            background-attachment: fixed;
            color: #FFFFFF;
        }

        [data-testid="stSidebar"] {
            background-color: #0D0D0F;
            border-right: 1px solid #242429;
        }

        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3 {
            font-weight: 700 !important;
            letter-spacing: -0.02em;
        }

        .block-container {
            padding-top: 1.75rem;
            padding-bottom: 5.5rem;
            max-width: 1360px;
        }

        /* Tabs styling */
        .stTabs [data-baseweb="tab-list"] {
            gap: 24px;
            border-bottom: 1px solid #242424;
        }
        .stTabs [data-baseweb="tab"] {
            padding: 10px 2px;
            font-size: 14px;
            font-weight: 600;
            color: #A7A7A7;
            letter-spacing: -0.01em;
        }
        .stTabs [aria-selected="true"] {
            color: #FFFFFF !important;
        }

        /* Hero Banner (Spotify Wrapped 2026 Header) */
        .sp-hero {
            position: relative;
            border-radius: 12px;
            padding: 30px 32px 26px 32px;
            margin-bottom: 24px;
            border: 1px solid rgba(185, 227, 251, 0.12);
            overflow: hidden;
        }
        .sp-kicker {
            display: flex;
            align-items: center;
            gap: 10px;
            font-size: 12px;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #B9E3FB;
            margin-bottom: 8px;
        }
        .wrapped-mark {
            font-style: italic;
            font-weight: 800;
            letter-spacing: 0.04em;
            color: #CDEB77;
        }
        .sp-title {
            font-size: 44px;
            font-weight: 800;
            letter-spacing: -0.035em;
            line-height: 1.08;
            margin: 0 0 10px 0;
            color: #FFFFFF;
        }
        .sp-meta {
            font-size: 14px;
            font-weight: 500;
            color: #D4D4D8;
            font-variant-numeric: tabular-nums;
        }
        .sp-meta strong {
            color: #CDEB77;
            font-weight: 700;
        }

        /* Section Titles */
        .sp-section-title {
            font-size: 20px;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #FFFFFF;
            margin: 6px 0 14px 0;
        }
        .sp-section-sub {
            font-size: 13px;
            font-weight: 400;
            color: #A7A7A7;
            margin: -10px 0 14px 0;
        }

        /* Trading-card holographic sheen for Top Artists */
        .holo-card {
            background: linear-gradient(135deg, rgba(28, 28, 32, 0.95) 0%, rgba(139, 131, 249, 0.14) 55%, rgba(98, 212, 223, 0.14) 100%);
            border: 1px solid rgba(185, 227, 251, 0.16);
            border-radius: 10px;
            padding: 13px 14px;
            transition: transform 0.16s ease, border-color 0.16s ease;
        }
        .holo-card:hover {
            transform: translateY(-2px);
            border-color: rgba(205, 235, 119, 0.45);
        }

        /* Top Picks Cards (Spotify Shelf) */
        .sp-card {
            background-color: rgba(24, 24, 28, 0.9);
            border: 1px solid rgba(255, 255, 255, 0.06);
            border-radius: 8px;
            padding: 14px;
            transition: background-color 0.18s ease, border-color 0.18s ease;
            height: 100%;
        }
        .sp-card:hover {
            background-color: #24242A;
            border-color: rgba(185, 227, 251, 0.18);
        }
        .sp-card-art {
            height: 92px;
            border-radius: 6px;
            display: flex;
            align-items: flex-end;
            justify-content: space-between;
            padding: 10px 12px;
            margin-bottom: 12px;
        }
        .sp-card-rank {
            font-size: 22px;
            font-weight: 800;
            letter-spacing: -0.03em;
            color: rgba(255,255,255,0.9);
            font-variant-numeric: tabular-nums;
        }
        .sp-card-title {
            font-size: 15px;
            font-weight: 600;
            letter-spacing: -0.015em;
            color: #FFFFFF;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
            margin-bottom: 3px;
        }
        .sp-card-artist {
            font-size: 13px;
            font-weight: 400;
            color: #A7A7A7;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
            margin-bottom: 8px;
        }
        .sp-card-foot {
            font-size: 11px;
            font-weight: 500;
            color: #A7A7A7;
            font-variant-numeric: tabular-nums;
        }

        /* Spotify Tracklist Table */
        .sp-list-header {
            display: grid;
            grid-template-columns: 36px 1fr 110px 95px 76px;
            gap: 12px;
            padding: 0 12px 8px 12px;
            border-bottom: 1px solid #242424;
            font-size: 11px;
            font-weight: 600;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: #A7A7A7;
            margin-bottom: 4px;
        }
        .sp-row {
            display: grid;
            grid-template-columns: 36px 1fr 110px 95px 76px;
            gap: 12px;
            align-items: center;
            padding: 9px 12px;
            border-radius: 6px;
            transition: background-color 0.14s ease;
        }
        .sp-row:hover {
            background-color: rgba(255, 255, 255, 0.07);
        }
        .sp-row-num {
            font-size: 14px;
            font-weight: 500;
            color: #A7A7A7;
            text-align: right;
            font-variant-numeric: tabular-nums;
        }
        .sp-row-title {
            font-size: 14px;
            font-weight: 600;
            letter-spacing: -0.01em;
            color: #FFFFFF;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .sp-row-artist {
            font-size: 12.5px;
            font-weight: 400;
            color: #A7A7A7;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .sp-row-numval {
            font-size: 13px;
            font-weight: 500;
            color: #A7A7A7;
            text-align: right;
            font-variant-numeric: tabular-nums;
        }
        .tag-disc {
            display: inline-block;
            font-size: 11px;
            font-weight: 600;
            color: #CDEB77;
            background: rgba(78, 132, 44, 0.28);
            padding: 2px 8px;
            border-radius: 999px;
            text-align: center;
        }
        .tag-rel {
            display: inline-block;
            font-size: 11px;
            font-weight: 600;
            color: #B9E3FB;
            background: rgba(139, 131, 249, 0.20);
            padding: 2px 8px;
            border-radius: 999px;
            text-align: center;
        }

        /* Compact right-rail peer list */
        .sp-peer-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 8px 10px;
            border-radius: 6px;
            transition: background-color 0.14s ease;
        }
        .sp-peer-row:hover {
            background-color: rgba(255, 255, 255, 0.06);
        }

        /* Sticky Now Playing Bar */
        .sp-player {
            position: fixed;
            left: 0;
            right: 0;
            bottom: 0;
            height: 64px;
            background-color: #181818;
            border-top: 1px solid #282828;
            padding: 0 28px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            z-index: 999;
        }
        .sp-player-label {
            font-size: 11px;
            font-weight: 600;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: #62D4DF;
        }
        .sp-player-track {
            font-size: 14px;
            font-weight: 600;
            letter-spacing: -0.01em;
            color: #FFFFFF;
        }
        .sp-player-right {
            font-size: 12.5px;
            font-weight: 500;
            color: #A7A7A7;
            font-variant-numeric: tabular-nums;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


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


@st.cache_resource(show_spinner="Memuat model bundle SASRec + PPS...")
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = _load_torch_bundle(MODEL_PATH)
    config = checkpoint["model_config"]
    num_items = int(config["num_items"])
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


@st.cache_data(show_spinner="Memuat dataset Last.fm-1K sandbox...")
def load_data():
    ui_users = pd.read_csv(UI_USERS_PATH)
    df = pd.read_parquet(INTERACTIONS_PATH)
    df = df.sort_values("timestamp").reset_index(drop=True)
    return ui_users, df


def build_global_index(bundle: dict, df: pd.DataFrame):
    """Build user->item_set and global listener counts across all 686+ users in the bundle."""
    index_to_item = bundle["index_to_item"]
    user_items: dict[str, set[str]] = {}
    user_item_counts: dict[str, dict[str, int]] = {}

    for uid, seq in bundle["user_histories"].items():
        counts: dict[str, int] = {}
        for idx in seq:
            iid = index_to_item.get(int(idx))
            if iid is not None:
                counts[iid] = counts.get(iid, 0) + 1
        if counts:
            user_items[uid] = set(counts.keys())
            user_item_counts[uid] = counts

    for uid, grp in df.groupby("user_id"):
        if uid not in user_items:
            counts = grp["item_id"].value_counts().to_dict()
            user_items[uid] = set(counts.keys())
            user_item_counts[uid] = counts

    global_listeners: dict[str, int] = {}
    for items in user_items.values():
        for iid in items:
            global_listeners[iid] = global_listeners.get(iid, 0) + 1

    return user_items, user_item_counts, global_listeners


def split_artist_track(item_id: str) -> tuple[str, str]:
    if " - " in item_id:
        artist, track = item_id.split(" - ", 1)
        return artist.strip() or "Unknown Artist", track.strip()
    return "Unknown Artist", item_id


def recommend_for_user(
    bundle: dict,
    df_user: pd.DataFrame,
    user_id: str,
    limit: int,
    pps_weight: float = 1.0,
    exclude_items: set[str] | None = None,
):
    """Run SASRec + PPS inference from the saved model bundle."""
    model = bundle["model"]
    config = bundle["config"]
    device = bundle["device"]
    item_to_index = bundle["item_to_index"]
    index_to_item = bundle["index_to_item"]
    user_histories = bundle["user_histories"]

    seq = user_histories.get(user_id, [])
    if not seq:
        seq = [
            item_to_index[iid]
            for iid in df_user["item_id"].tolist()
            if iid in item_to_index
        ]
    if not seq:
        return []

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
        if exclude_items:
            exclude_idxs = [
                item_to_index[iid] for iid in exclude_items if iid in item_to_index
            ]
            if exclude_idxs:
                scores = scores.clone()
                scores[exclude_idxs] = float("-inf")

    top_scores, top_indices = torch.topk(scores, k=min(limit, num_items))
    sasrec_vec = sasrec_logits[0, :num_items]
    pps_vec = pps_weight * pps_logits[:num_items]
    return [
        (
            index_to_item.get(int(idx), f"Item #{idx}"),
            float(sc),
            float(sasrec_vec[int(idx)]),
            float(pps_vec[int(idx)]),
        )
        for idx, sc in zip(top_indices.cpu().tolist(), top_scores.cpu().tolist())
    ]


def find_similar_listeners(
    user_items: dict[str, set[str]],
    user_item_counts: dict[str, dict[str, int]],
    ui_users: pd.DataFrame,
    target_user: str,
    top_n_users: int = 5,
):
    """Find users with highest Jaccard item overlap across all users in the bundle."""
    target_set = user_items.get(target_user, set())
    seg_map = ui_users.set_index("user_id")["segment"].to_dict()

    sims = []
    for uid, items in user_items.items():
        if uid == target_user or not target_set or not items:
            continue
        inter_items = target_set & items
        inter = len(inter_items)
        if inter == 0:
            continue
        union = len(target_set | items)
        jaccard = inter / union if union else 0.0
        artist_counts: dict[str, int] = {}
        for iid in inter_items:
            art, _ = split_artist_track(iid)
            artist_counts[art] = artist_counts.get(art, 0) + 1
        top_shared_artists = [
            a for a, _ in sorted(artist_counts.items(), key=lambda x: x[1], reverse=True)[:3]
        ]
        sims.append(
            {
                "user_id": uid,
                "segment": seg_map.get(uid, "Global Pool"),
                "similarity": jaccard,
                "shared_tracks": inter,
                "peer_tracks": len(items),
                "shared_artists": ", ".join(top_shared_artists),
            }
        )
    if not sims:
        return pd.DataFrame(), pd.DataFrame()

    sim_df = pd.DataFrame(sims).sort_values("similarity", ascending=False).head(top_n_users)

    peer_plays: dict[str, int] = {}
    peer_users: dict[str, int] = {}
    for uid in sim_df["user_id"].tolist():
        for iid, cnt in user_item_counts.get(uid, {}).items():
            if iid not in target_set:
                peer_plays[iid] = peer_plays.get(iid, 0) + cnt
                peer_users[iid] = peer_users.get(iid, 0) + 1

    if not peer_plays:
        return sim_df, pd.DataFrame()

    peer_tracks = (
        pd.DataFrame(
            [
                {"item_id": iid, "peer_users": peer_users[iid], "peer_plays": peer_plays[iid]}
                for iid in peer_plays
            ]
        )
        .sort_values(["peer_users", "peer_plays"], ascending=False)
        .head(10)
        .reset_index(drop=True)
    )
    return sim_df, peer_tracks


def main():
    inject_spotify_css()

    if not MODEL_PATH.exists():
        st.error(f"Model belum ditemukan di `{MODEL_PATH}`.")
        st.stop()
    if not UI_USERS_PATH.exists() or not INTERACTIONS_PATH.exists():
        st.error("Dataset sandbox belum ditemukan di `data/sandbox/`.")
        st.stop()

    model = load_model()
    ui_users, df = load_data()
    user_items, user_item_counts, item_global_users = build_global_index(model, df)

    with st.sidebar:
        st.markdown(
            """
            <div style="padding:4px 0 10px 0;">
                <div style="font-size:22px;font-weight:800;letter-spacing:-0.03em;color:#FFFFFF;">Lastify</div>
                <div style="font-size:11px;font-weight:700;letter-spacing:0.08em;text-transform:uppercase;color:#CDEB77;font-style:italic;">
                    Sound Profile &bull; SASRec + PPS
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        seg_filter = st.selectbox(
            "Segmen Pendengar",
            ["All", "Niche", "Balanced", "Mainstream"],
        )
        filtered_users = (
            ui_users if seg_filter == "All" else ui_users[ui_users["segment"] == seg_filter]
        )
        selected_user = st.selectbox("Profil User", filtered_users["user_id"].tolist())

        user_row = ui_users[ui_users["user_id"] == selected_user].iloc[0]
        seg = user_row["segment"]
        seg_accent = SEGMENT_META.get(seg, {}).get("accent", "#CDEB77")
        pop_pct = float(user_row["avg_pop_score"]) * 100.0
        st.markdown(
            f"""
            <div style="background:#16161A;border:1px solid rgba(185,227,251,0.12);border-radius:10px;padding:12px 14px;margin:8px 0 4px 0;">
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
                    <span style="font-size:11px;font-weight:600;color:#A7A7A7;text-transform:uppercase;letter-spacing:0.06em;">Mainstreaminess</span>
                    <span style="font-size:13px;font-weight:700;color:{seg_accent};font-variant-numeric:tabular-nums;">{pop_pct:.1f}%</span>
                </div>
                <div style="height:5px;background:#26262C;border-radius:999px;overflow:hidden;margin-bottom:8px;">
                    <div style="width:{min(max(pop_pct, 4.0), 100.0):.1f}%;height:100%;background:linear-gradient(90deg,#8B83F9,#CDEB77,#62D4DF);border-radius:999px;"></div>
                </div>
                <div style="font-size:12px;color:#B3B3B3;line-height:1.4;">{html.escape(SEGMENT_META.get(seg, {}).get("desc", ""))}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.divider()
        top_k = st.slider("Jumlah Rekomendasi", min_value=6, max_value=30, value=12)
        pps_weight = st.slider(
            "Bobot PPS (Re-listen vs Discovery)",
            min_value=0.0,
            max_value=1.0,
            value=0.10,
            step=0.05,
            help="0.0 = murni pola global SASRec (discovery), 0.10 = seimbang, 1.0 = bawaan model.",
        )
        rec_mode = st.radio(
            "Filter Rekomendasi",
            ["Semua", "Discovery Only", "Re-listen Only"],
        )
        st.divider()
        st.markdown(
            f"""
            <div style="font-size:11.5px;color:#8E8E93;line-height:1.5;font-variant-numeric:tabular-nums;">
                Model: <span style="color:#D4D4D8;font-weight:600;">sasrec_pps_model_bundle</span><br>
                Pool: <span style="color:#D4D4D8;">{len(user_items):,} users</span> &bull; <span style="color:#D4D4D8;">{int(model["config"]["num_items"]):,} items</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    df_user = df[df["user_id"] == selected_user]
    user_seen_items = set(df_user["item_id"].unique())

    exclude_set = user_seen_items if rec_mode == "Discovery Only" else None
    fetch_limit = top_k if exclude_set is not None else max(top_k * 4, 80)
    raw_recs = recommend_for_user(
        model,
        df_user,
        selected_user,
        limit=fetch_limit,
        pps_weight=pps_weight,
        exclude_items=exclude_set,
    )

    recs_enriched = []
    for item_id, score, sasrec_sc, pps_sc in raw_recs:
        is_seen = item_id in user_seen_items
        if rec_mode == "Discovery Only" and is_seen:
            continue
        if rec_mode == "Re-listen Only" and not is_seen:
            continue
        recs_enriched.append(
            {
                "item_id": item_id,
                "score": score,
                "sasrec_score": sasrec_sc,
                "pps_score": pps_sc,
                "is_seen": is_seen,
                "global_listeners": item_global_users.get(item_id, 1),
            }
        )
        if len(recs_enriched) >= top_k:
            break

    sim_df, peer_tracks = find_similar_listeners(
        user_items, user_item_counts, ui_users, selected_user, top_n_users=5
    )
    discovery_count = sum(1 for r in recs_enriched if not r["is_seen"])
    discovery_pct = (discovery_count / len(recs_enriched) * 100) if recs_enriched else 0.0
    top_sim_pct = (sim_df["similarity"].iloc[0] * 100) if not sim_df.empty else 0.0

    # Spotify Wrapped 2026 Profile Hero
    hero_bg = SEGMENT_META.get(seg, {}).get("hero_bg", "#1C1C1C")
    st.markdown(
        f"""
        <div class="sp-hero" style="background:{hero_bg};">
            <div class="sp-kicker">
                <span class="wrapped-mark">SOUND PROFILE</span>
                <span>&bull; {html.escape(seg)} Listener</span>
            </div>
            <div class="sp-title">{html.escape(selected_user)}</div>
            <div class="sp-meta">
                <strong>{int(user_row["interaction_count"]):,}</strong> plays &bull;
                <strong>{int(user_row["unique_items"]):,}</strong> unique tracks &bull;
                <strong>{discovery_pct:.0f}%</strong> discovery in Top-{len(recs_enriched)} &bull;
                <strong>{top_sim_pct:.1f}%</strong> top listener overlap (pool {len(user_items):,} users)
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_home, tab_history, tab_peers = st.tabs(
        ["Made For You", "Recently Played", "Similar Listeners"]
    )

    with tab_home:
        if len(recs_enriched) >= 4:
            st.markdown('<div class="sp-section-title">Top Picks For You</div>', unsafe_allow_html=True)
            cols = st.columns(4, gap="medium")
            for idx, rec in enumerate(recs_enriched[:4]):
                artist, track = split_artist_track(rec["item_id"])
                badge_txt = "Re-listen" if rec["is_seen"] else "Discovery"
                grad = CARD_GRADIENTS[idx % len(CARD_GRADIENTS)]
                with cols[idx]:
                    st.markdown(
                        f"""
                        <div class="sp-card">
                            <div class="sp-card-art" style="background:{grad};">
                                <span class="sp-card-rank">0{idx + 1}</span>
                                <span class="{"tag-rel" if rec["is_seen"] else "tag-disc"}">{badge_txt}</span>
                            </div>
                            <div class="sp-card-title">{html.escape(track)}</div>
                            <div class="sp-card-artist">{html.escape(artist)}</div>
                            <div class="sp-card-foot">{rec["global_listeners"]} listeners &bull; SASRec {rec["sasrec_score"]:.1f} &bull; PPS {rec["pps_score"]:+.1f}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            st.write("")

        col_main, col_side = st.columns([2.3, 1.0], gap="large")
        with col_main:
            st.markdown('<div class="sp-section-title">Recommended Queue</div>', unsafe_allow_html=True)
            if not recs_enriched:
                st.info("Tidak ada track yang sesuai dengan filter saat ini.")
            else:
                st.markdown(
                    """
                    <div class="sp-list-header">
                        <div style="text-align:right;">#</div>
                        <div>Title</div>
                        <div>Type</div>
                        <div style="text-align:right;">Listeners</div>
                        <div style="text-align:right;">Score</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                rows_html = []
                for i, rec in enumerate(recs_enriched, start=1):
                    artist, track = split_artist_track(rec["item_id"])
                    badge = (
                        '<span class="tag-rel">Re-listen</span>'
                        if rec["is_seen"]
                        else '<span class="tag-disc">Discovery</span>'
                    )
                    rows_html.append(
                        f"""
                        <div class="sp-row">
                            <div class="sp-row-num">{i:02d}</div>
                            <div style="min-width:0;">
                                <div class="sp-row-title">{html.escape(track)}</div>
                                <div class="sp-row-artist">{html.escape(artist)}</div>
                            </div>
                            <div>{badge}</div>
                            <div class="sp-row-numval">{rec["global_listeners"]}</div>
                            <div class="sp-row-numval">{rec["score"]:.2f}</div>
                        </div>
                        """
                    )
                st.markdown("".join(rows_html), unsafe_allow_html=True)

        with col_side:
            st.markdown('<div class="sp-section-title">From Similar Listeners</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="sp-section-sub">Lagu populer dari pendengar paling mirip yang belum pernah diputar.</div>',
                unsafe_allow_html=True,
            )
            if peer_tracks.empty:
                st.info("Belum ada kandidat baru dari similar listeners.")
            else:
                peer_html = []
                for _, row in peer_tracks.head(8).iterrows():
                    artist, track = split_artist_track(row["item_id"])
                    peer_html.append(
                        f"""
                        <div class="sp-peer-row">
                            <div style="min-width:0;padding-right:10px;">
                                <div class="sp-row-title">{html.escape(track)}</div>
                                <div class="sp-row-artist">{html.escape(artist)}</div>
                            </div>
                            <div class="sp-row-numval" style="flex-shrink:0;">{int(row["peer_users"])} peers</div>
                        </div>
                        """
                    )
                st.markdown("".join(peer_html), unsafe_allow_html=True)

    with tab_history:
        top_artists = df_user["artist_name"].dropna().value_counts().head(5)
        if not top_artists.empty:
            st.markdown('<div class="sp-section-title">Top Artists</div>', unsafe_allow_html=True)
            a_cols = st.columns(len(top_artists), gap="small")
            for idx, (artist_name, cnt) in enumerate(top_artists.items()):
                with a_cols[idx]:
                    st.markdown(
                        f"""
                        <div class="holo-card">
                            <div class="sp-card-title" style="font-size:14px;">{html.escape(str(artist_name))}</div>
                            <div class="sp-card-foot" style="color:#B9E3FB;">{int(cnt):,} plays</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            st.write("")

        col_recent, col_top = st.columns(2, gap="large")
        with col_recent:
            st.markdown('<div class="sp-section-title">Recently Played</div>', unsafe_allow_html=True)
            recent = df_user.tail(20).iloc[::-1]
            rec_rows = []
            for i, (_, row) in enumerate(recent.iterrows(), start=1):
                artist, track = split_artist_track(row["item_id"])
                ts_str = pd.to_datetime(row["timestamp"]).strftime("%Y-%m-%d")
                rec_rows.append(
                    f"""
                    <div class="sp-peer-row">
                        <div style="display:flex;gap:12px;align-items:center;min-width:0;">
                            <span class="sp-row-num" style="width:24px;">{i:02d}</span>
                            <div style="min-width:0;">
                                <div class="sp-row-title">{html.escape(track)}</div>
                                <div class="sp-row-artist">{html.escape(artist)}</div>
                            </div>
                        </div>
                        <div class="sp-row-numval" style="flex-shrink:0;">{ts_str}</div>
                    </div>
                    """
                )
            st.markdown("".join(rec_rows), unsafe_allow_html=True)

        with col_top:
            st.markdown('<div class="sp-section-title">Most Played (PPS Driver)</div>', unsafe_allow_html=True)
            top_played = df_user["item_id"].value_counts().head(20).reset_index()
            top_played.columns = ["item_id", "plays"]
            top_rows = []
            for i, row in top_played.iterrows():
                artist, track = split_artist_track(row["item_id"])
                top_rows.append(
                    f"""
                    <div class="sp-peer-row">
                        <div style="display:flex;gap:12px;align-items:center;min-width:0;">
                            <span class="sp-row-num" style="width:24px;">{i + 1:02d}</span>
                            <div style="min-width:0;">
                                <div class="sp-row-title">{html.escape(track)}</div>
                                <div class="sp-row-artist">{html.escape(artist)}</div>
                            </div>
                        </div>
                        <div class="sp-row-numval" style="flex-shrink:0;">{int(row["plays"])} plays</div>
                    </div>
                    """
                )
            st.markdown("".join(top_rows), unsafe_allow_html=True)

    with tab_peers:
        st.markdown(
            f'<div class="sp-section-title">Nearest Listeners ({len(user_items):,} Users Pool)</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="sp-section-sub">Pendengar dengan irisan selera tertinggi berdasarkan Jaccard similarity lintas seluruh user di bundle.</div>',
            unsafe_allow_html=True,
        )
        if sim_df.empty:
            st.info("Tidak ada data kemiripan user.")
        else:
            max_sim = max(float(sim_df["similarity"].max()), 1e-6)
            n_cols = min(len(sim_df), 5)
            p_cols = st.columns(n_cols, gap="small")
            for idx, (_, prow) in enumerate(sim_df.head(5).iterrows()):
                sim_pct = float(prow["similarity"]) * 100.0
                bar_w = (float(prow["similarity"]) / max_sim) * 100.0
                seg_label = str(prow["segment"])
                shared_art = str(prow.get("shared_artists") or "—")
                with p_cols[idx]:
                    st.markdown(
                        f"""
                        <div class="holo-card" style="height:100%;">
                            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
                                <span style="font-size:11px;font-weight:700;color:#A7A7A7;font-variant-numeric:tabular-nums;">#{idx + 1:02d}</span>
                                <span class="tag-rel" style="font-size:10px;">{html.escape(seg_label)}</span>
                            </div>
                            <div style="font-size:15px;font-weight:700;color:#FFFFFF;margin-bottom:2px;">{html.escape(str(prow["user_id"]))}</div>
                            <div style="font-size:26px;font-weight:800;color:#CDEB77;letter-spacing:-0.03em;font-variant-numeric:tabular-nums;margin-bottom:6px;">
                                {sim_pct:.1f}%
                            </div>
                            <div style="height:4px;background:#26262C;border-radius:999px;overflow:hidden;margin-bottom:10px;">
                                <div style="width:{bar_w:.1f}%;height:100%;background:linear-gradient(90deg,#8B83F9,#62D4DF);border-radius:999px;"></div>
                            </div>
                            <div style="font-size:12px;color:#D4D4D8;font-variant-numeric:tabular-nums;margin-bottom:4px;">
                                <b>{int(prow["shared_tracks"]):,}</b> shared tracks
                            </div>
                            <div style="font-size:11.5px;color:#A7A7A7;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;" title="{html.escape(shared_art)}">
                                {html.escape(shared_art)}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

        st.write("")
        st.markdown('<div class="sp-section-title">Sandbox Popularity Spectrum</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="sp-section-sub">Posisi user terpilih dibandingkan 15 profil kurasi pada spektrum Niche hingga Mainstream.</div>',
            unsafe_allow_html=True,
        )
        chart_df = ui_users[["user_id", "segment", "avg_pop_score"]].sort_values("avg_pop_score")
        spec_rows = []
        for _, crow in chart_df.iterrows():
            uid_c = str(crow["user_id"])
            seg_c = str(crow["segment"])
            score_c = float(crow["avg_pop_score"]) * 100.0
            is_active = uid_c == selected_user
            bar_color = "#CDEB77" if is_active else SEGMENT_META.get(seg_c, {}).get("accent", "#62D4DF")
            row_bg = "rgba(205, 235, 119, 0.08)" if is_active else "transparent"
            name_color = "#CDEB77" if is_active else "#D4D4D8"
            spec_rows.append(
                f"""
                <div style="display:grid;grid-template-columns:125px 88px 1fr 56px;gap:12px;align-items:center;padding:5px 10px;border-radius:6px;background:{row_bg};">
                    <div style="font-size:12.5px;font-weight:{'700' if is_active else '500'};color:{name_color};font-variant-numeric:tabular-nums;">{html.escape(uid_c)}</div>
                    <div style="font-size:11px;color:#A7A7A7;">{html.escape(seg_c)}</div>
                    <div style="height:6px;background:#222228;border-radius:999px;overflow:hidden;">
                        <div style="width:{score_c:.1f}%;height:100%;background:{bar_color};border-radius:999px;"></div>
                    </div>
                    <div style="font-size:12px;font-weight:600;color:{name_color};text-align:right;font-variant-numeric:tabular-nums;">{score_c:.1f}%</div>
                </div>
                """
            )
        st.markdown("".join(spec_rows), unsafe_allow_html=True)

    if recs_enriched:
        top_artist, top_track = split_artist_track(recs_enriched[0]["item_id"])
        st.markdown(
            f"""
            <div class="sp-player">
                <div>
                    <div class="sp-player-label">Up Next &bull; SASRec + PPS #1</div>
                    <div class="sp-player-track">{html.escape(top_track)} <span style="color:#A7A7A7;font-weight:400;">— {html.escape(top_artist)}</span></div>
                </div>
                <div class="sp-player-right">
                    {html.escape(selected_user)} ({seg}) &bull; Score {recs_enriched[0]["score"]:.2f}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()
