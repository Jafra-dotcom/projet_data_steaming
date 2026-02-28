"""
dashboard/app.py
-----------------
Dashboard Streamlit — CryptoStream Analytics

Visualisations :
  - KPI temps réel (prix, variation, prédiction ML, confiance)
  - Graphique historique des prix avec annotations de tendance
  - Courbe de confiance du modèle
  - Tableau des dernières prédictions
  - Camembert de distribution des classes
  - Volume et volatilité multi-symboles
  - Santé de la pipeline

Lancer avec :  streamlit run app.py
"""

import time
import logging
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from db import (
    get_latest_prices,
    get_price_history,
    get_aggregates,
    get_raw_ticks,
    get_model_stats,
    get_pipeline_health,
)

logging.basicConfig(level=logging.INFO)

# ─── Configuration Streamlit ──────────────────────────────────────────────────
st.set_page_config(
    page_title="CryptoStream Analytics",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Styles CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {
        background: #1e1e2e;
        border-radius: 10px;
        padding: 16px;
        margin-bottom: 8px;
        border: 1px solid #2e2e4e;
    }
    .trend-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: bold;
        font-size: 0.9em;
        margin-top: 6px;
    }
    .section-title {
        font-size: 1.1em;
        font-weight: 600;
        margin-bottom: 12px;
        color: #cdd6f4;
    }
    div[data-testid="stMetricDelta"] { font-size: 0.85em; }
</style>
""", unsafe_allow_html=True)

# ─── Palette ──────────────────────────────────────────────────────────────────
TREND_COLORS = {
    "HAUSSE ↑":        "#2ECC71",
    "STABLE →":        "#F39C12",
    "BAISSE ↓":        "#E74C3C",
    "En apprentissage": "#888888",
}
TREND_EMOJI = {
    "HAUSSE ↑":        "🟢",
    "STABLE →":        "🟡",
    "BAISSE ↓":        "🔴",
    "En apprentissage": "⏳",
}
SYMBOL_COLORS = {
    "BTCUSDT": "#F7931A",
    "ETHUSDT": "#627EEA",
    "BNBUSDT": "#F3BA2F",
    "SOLUSDT": "#9945FF",
    "XRPUSDT": "#00AAE4",
}
SYMBOLS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT"]
REFRESH_INTERVAL = 15  # secondes

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://cryptologos.cc/logos/bitcoin-btc-logo.png", width=50)
    st.title("CryptoStream")
    st.caption("Powered by Kafka + Spark + Random Forest")
    st.divider()

    symbol_selected = st.selectbox("📌 Crypto principale", SYMBOLS)
    history_limit   = st.slider("📅 Fenêtres affichées", 20, 120, 60, step=10)
    agg_hours       = st.slider("🕐 Période agrégats (h)", 1, 6, 2)

    st.divider()
    auto_refresh = st.checkbox("🔄 Rafraîchissement auto", value=True)

    # ── Santé pipeline ─────────────────────────────────────────────────────
    st.subheader("🛠️ Santé pipeline")
    health = get_pipeline_health()
    if health:
        st.metric("Ticks reçus",    health.get("total_ticks", 0))
        st.metric("Agrégats Spark", health.get("total_aggregates", 0))
        last = health.get("last_tick")
        st.caption(f"Dernier tick : {last.strftime('%H:%M:%S') if last else '—'}")
    else:
        st.warning("PostgreSQL non disponible")

# ─── Contenu principal ────────────────────────────────────────────────────────
st.title("📈 CryptoStream Analytics")
st.caption("Classification de tendance en temps réel · Random Forest Classifier")

placeholder = st.empty()


def render():
    with placeholder.container():

        # ══════════════════════════════════════════════════════════════════
        # SECTION 1 — KPI + Prédictions ML par crypto
        # ══════════════════════════════════════════════════════════════════
        latest = get_latest_prices()

        if not latest:
            st.info("⏳ En attente des premières données...")
            return

        cols = st.columns(len(latest))
        for i, row in enumerate(latest):
            trend      = row.get("trend_label") or "En apprentissage"
            conf       = row.get("confidence") or 0.0
            emoji      = TREND_EMOJI.get(trend, "⏳")
            color      = TREND_COLORS.get(trend, "#888888")
            sym_color  = SYMBOL_COLORS.get(row["symbol"], "#ffffff")

            with cols[i]:
                st.metric(
                    label=f"**{row['symbol']}**",
                    value=f"${row['avg_price']:,.2f}",
                    delta=f"{row['avg_change_pct']:+.2f}%",
                )
                st.markdown(
                    f"<div style='background:{color}20; border-left:3px solid {color};"
                    f"padding:5px 10px; border-radius:6px; font-size:0.82em; line-height:1.7'>"
                    f"{emoji} <b>{trend}</b><br>"
                    f"🎯 Confiance : <b>{conf:.0%}</b>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

        st.divider()

        # ══════════════════════════════════════════════════════════════════
        # SECTION 2 — Graphique prix principal + confiance + tableau
        # ══════════════════════════════════════════════════════════════════
        col_chart, col_table = st.columns([2, 1])

        history = get_price_history(symbol_selected, limit=history_limit)

        with col_chart:
            st.subheader(f"📊 {symbol_selected} — Prix & Prédictions de tendance")

            if history:
                df = pd.DataFrame(history)
                df["window_start"] = pd.to_datetime(df["window_start"])

                # ── Graphique principal ──────────────────────────────────
                fig = make_subplots(
                    rows=2, cols=1,
                    shared_xaxes=True,
                    row_heights=[0.7, 0.3],
                    vertical_spacing=0.06,
                    subplot_titles=["Prix (USDT)", "Confiance du modèle (%)"]
                )

                # Bande max/min
                fig.add_trace(go.Scatter(
                    x=pd.concat([df["window_start"], df["window_start"][::-1]]),
                    y=pd.concat([df["max_price"], df["min_price"][::-1]]),
                    fill="toself",
                    fillcolor="rgba(0,180,216,0.08)",
                    line=dict(color="rgba(0,0,0,0)"),
                    name="Range",
                    showlegend=True,
                ), row=1, col=1)

                # Ligne de prix
                fig.add_trace(go.Scatter(
                    x=df["window_start"], y=df["avg_price"],
                    mode="lines",
                    name="Prix moyen",
                    line=dict(color="#00B4D8", width=2.5),
                ), row=1, col=1)

                # Points colorés par tendance prédite
                for trend, color in TREND_COLORS.items():
                    mask = df["trend_label"] == trend
                    if mask.any():
                        fig.add_trace(go.Scatter(
                            x=df.loc[mask, "window_start"],
                            y=df.loc[mask, "avg_price"],
                            mode="markers",
                            name=trend,
                            marker=dict(color=color, size=10, symbol="circle",
                                        line=dict(color="white", width=1)),
                        ), row=1, col=1)

                # Courbe de confiance
                if "confidence" in df.columns:
                    fig.add_trace(go.Scatter(
                        x=df["window_start"],
                        y=df["confidence"],
                        mode="lines+markers",
                        name="Confiance",
                        line=dict(color="#F39C12", width=2),
                        fill="tozeroy",
                        fillcolor="rgba(243,156,18,0.12)",
                        marker=dict(size=5),
                    ), row=2, col=1)
                    fig.add_hline(
                        y=0.6, line_dash="dot",
                        line_color="rgba(255,255,255,0.3)",
                        annotation_text="60%",
                        row=2, col=1,
                    )

                fig.update_layout(
                    template="plotly_dark",
                    height=480,
                    legend=dict(orientation="h", y=-0.12, x=0),
                    margin=dict(t=40, b=20, l=10, r=10),
                    hovermode="x unified",
                )
                fig.update_yaxes(title_text="Prix (USDT)", row=1, col=1)
                fig.update_yaxes(title_text="Confiance",
                                 tickformat=".0%", range=[0, 1], row=2, col=1)
                st.plotly_chart(fig, use_container_width=True)

            else:
                st.info("⏳ En attente de données — le modèle s'entraîne (30 points min)...")

        with col_table:
            st.subheader("📋 Dernières prédictions")
            if history:
                df_disp = pd.DataFrame(history).tail(12)[
                    ["window_start", "avg_price", "trend_label", "confidence"]
                ].copy()
                df_disp.columns = ["Fenêtre", "Prix ($)", "Tendance", "Confiance"]
                df_disp["Fenêtre"]    = pd.to_datetime(df_disp["Fenêtre"]).dt.strftime("%H:%M:%S")
                df_disp["Prix ($)"]   = df_disp["Prix ($)"].map(lambda x: f"{x:,.2f}" if x else "—")
                df_disp["Confiance"]  = df_disp["Confiance"].map(
                    lambda x: f"{x:.0%}" if pd.notna(x) and x else "—"
                )

                def color_trend(val):
                    c = TREND_COLORS.get(val, "#888888")
                    return f"color: {c}; font-weight: bold"

                st.dataframe(
                    df_disp.style.applymap(color_trend, subset=["Tendance"]),
                    use_container_width=True,
                    hide_index=True,
                    height=380,
                )

            # ── Distribution des prédictions (pie) ────────────────────────
            st.subheader("🍩 Distribution des classes")
            stats = get_model_stats()
            if stats:
                df_stats = pd.DataFrame(stats)
                df_sym   = df_stats[df_stats["symbol"] == symbol_selected]
                if not df_sym.empty:
                    fig_pie = px.pie(
                        df_sym,
                        names="trend_label",
                        values="count",
                        color="trend_label",
                        color_discrete_map=TREND_COLORS,
                        template="plotly_dark",
                        hole=0.45,
                    )
                    fig_pie.update_layout(
                        height=260,
                        margin=dict(t=10, b=10, l=10, r=10),
                        legend=dict(orientation="h", y=-0.15),
                        showlegend=True,
                    )
                    st.plotly_chart(fig_pie, use_container_width=True)
                else:
                    st.caption("Données insuffisantes pour ce symbole.")

        st.divider()

        # ══════════════════════════════════════════════════════════════════
        # SECTION 3 — Volume & Volatilité multi-symboles
        # ══════════════════════════════════════════════════════════════════
        col_vol, col_std = st.columns(2)
        agg_data = get_aggregates(hours=agg_hours)

        with col_vol:
            st.subheader(f"📦 Volume cumulé par crypto ({agg_hours}h)")
            if agg_data:
                df_agg = pd.DataFrame(agg_data)
                vol_sum = df_agg.groupby("symbol")["total_volume"].sum().reset_index()
                vol_sum.columns = ["Symbole", "Volume"]
                fig_vol = px.bar(
                    vol_sum, x="Symbole", y="Volume",
                    color="Symbole",
                    color_discrete_map=SYMBOL_COLORS,
                    template="plotly_dark",
                    text_auto=".3s",
                )
                fig_vol.update_layout(
                    height=300, showlegend=False,
                    margin=dict(t=10, b=20),
                )
                st.plotly_chart(fig_vol, use_container_width=True)
            else:
                st.info("Pas encore de données agrégées.")

        with col_std:
            st.subheader(f"📉 Volatilité dans le temps ({agg_hours}h)")
            if agg_data:
                df_agg = pd.DataFrame(agg_data)
                df_agg["window_start"] = pd.to_datetime(df_agg["window_start"])
                fig_std = px.line(
                    df_agg.dropna(subset=["price_stddev"]),
                    x="window_start", y="price_stddev",
                    color="symbol",
                    color_discrete_map=SYMBOL_COLORS,
                    template="plotly_dark",
                    labels={"price_stddev": "Écart-type", "window_start": ""},
                )
                fig_std.update_layout(
                    height=300,
                    margin=dict(t=10, b=20),
                    legend=dict(orientation="h", y=-0.2),
                )
                st.plotly_chart(fig_std, use_container_width=True)

        st.divider()

        # ══════════════════════════════════════════════════════════════════
        # SECTION 4 — Ticks bruts haute fréquence
        # ══════════════════════════════════════════════════════════════════
        st.subheader(f"⚡ Ticks bruts — {symbol_selected} (100 derniers)")
        raw = get_raw_ticks(symbol_selected, limit=100)
        if raw:
            df_raw = pd.DataFrame(raw)
            df_raw["event_time"] = pd.to_datetime(df_raw["event_time"])
            fig_raw = go.Figure(go.Scatter(
                x=df_raw["event_time"], y=df_raw["price"],
                mode="lines+markers",
                line=dict(color=SYMBOL_COLORS.get(symbol_selected, "#00B4D8"), width=1.5),
                marker=dict(size=4),
                name="Prix tick",
            ))
            fig_raw.update_layout(
                template="plotly_dark",
                height=220,
                margin=dict(t=10, b=20, l=10, r=10),
                hovermode="x unified",
            )
            st.plotly_chart(fig_raw, use_container_width=True)
        else:
            st.info("Pas encore de ticks bruts disponibles.")

        # ── Footer ────────────────────────────────────────────────────────
        st.caption(
            f"🔄 Rafraîchissement toutes les {REFRESH_INTERVAL}s · "
            f"Dernière maj : **{pd.Timestamp.now().strftime('%H:%M:%S')}** · "
            f"CryptoStream Analytics — M2 BDIA"
        )


# ─── Boucle de rafraîchissement ───────────────────────────────────────────────
while True:
    render()
    if auto_refresh:
        time.sleep(REFRESH_INTERVAL)
        st.rerun()
    else:
        st.stop()
