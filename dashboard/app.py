"""
dashboard/app.py
-----------------
Dashboard Streamlit — CryptoStream Analytics

Modifications apportées :
  - Nouvelle section "Alertes" pour les variations brusques
  - Nouvelle section "Corrélation" (heatmap inter-symboles)
  - Graphique chandelier (OHLC) en plus de la courbe simple
  - Sidebar enrichie : seuil d'alerte configurable + mode comparaison
  - Affichage du lag moyen de la pipeline dans la santé
  - Refactoring : chaque section dans une fonction dédiée
  - Thème couleur cohérent avec variable CSS centralisée
"""

import time
import logging
import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import plotly.figure_factory as ff
from plotly.subplots import make_subplots

from db import (
    get_latest_prices,
    get_price_history,
    get_aggregates,
    get_raw_ticks,
    get_model_stats,
    get_pipeline_health,
    get_correlation_data,
    get_price_alerts,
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
    :root {
        --card-bg: #1a1a2e;
        --card-border: #2a2a4e;
        --accent: #00b4d8;
    }
    .metric-card {
        background: var(--card-bg);
        border-radius: 12px;
        padding: 18px;
        margin-bottom: 10px;
        border: 1px solid var(--card-border);
        transition: border-color .2s;
    }
    .metric-card:hover { border-color: var(--accent); }
    .trend-badge {
        display: inline-block;
        padding: 4px 14px;
        border-radius: 20px;
        font-weight: bold;
        font-size: 0.88em;
        margin-top: 6px;
        letter-spacing: .4px;
    }
    .alert-row {
        background: rgba(231,76,60,0.08);
        border-left: 3px solid #E74C3C;
        border-radius: 4px;
        padding: 4px 10px;
        margin-bottom: 4px;
        font-size: 0.85em;
    }
    div[data-testid="stMetricDelta"] { font-size: 0.83em; }
    .section-header {
        font-size: 1.05em;
        font-weight: 700;
        color: #cdd6f4;
        letter-spacing: .3px;
    }
</style>
""", unsafe_allow_html=True)

# ─── Constantes ───────────────────────────────────────────────────────────────
TREND_COLORS = {
    "HAUSSE ↑":         "#2ECC71",
    "STABLE →":         "#F39C12",
    "BAISSE ↓":         "#E74C3C",
    "En apprentissage": "#888888",
}
TREND_EMOJI = {
    "HAUSSE ↑":         "🟢",
    "STABLE →":         "🟡",
    "BAISSE ↓":         "🔴",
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
    st.image("https://cryptologos.cc/logos/bitcoin-btc-logo.png", width=48)
    st.title("CryptoStream")
    st.caption("Kafka · Spark · Random Forest")
    st.divider()

    symbol_selected = st.selectbox("📌 Crypto principale", SYMBOLS)
    history_limit   = st.slider("📅 Fenêtres affichées", 20, 120, 60, step=10)
    agg_hours       = st.slider("🕐 Période agrégats (h)", 1, 6, 2)
    alert_threshold = st.slider("🚨 Seuil alerte variation (%)", 0.5, 5.0, 1.5, step=0.25)

    st.divider()
    chart_mode   = st.radio("📊 Mode graphique", ["Courbe", "Chandelier (OHLC)"])
    compare_mode = st.checkbox("🔀 Mode comparaison multi-crypto", value=False)
    auto_refresh = st.checkbox("🔄 Rafraîchissement auto", value=True)

    # ── Santé pipeline ──────────────────────────────────────────────────
    st.divider()
    st.subheader("🛠️ Santé pipeline")
    health = get_pipeline_health()
    if health:
        col1, col2 = st.columns(2)
        col1.metric("Ticks",    health.get("total_ticks", 0))
        col2.metric("Agrégats", health.get("total_aggregates", 0))
        lag = health.get("avg_tick_lag_s")
        last = health.get("last_tick")
        if lag is not None:
            st.caption(f"⏱ Lag moyen : **{lag:.1f}s**")
        st.caption(f"Dernier tick : {last.strftime('%H:%M:%S') if last else '—'}")
    else:
        st.warning("⚠️ PostgreSQL non disponible")


# ─── Helpers ──────────────────────────────────────────────────────────────────
def _make_dark_layout(height: int = 420, margin: dict | None = None) -> dict:
    return dict(
        template="plotly_dark",
        height=height,
        margin=margin or dict(t=35, b=20, l=10, r=10),
        hovermode="x unified",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )


# ─── Section 1 : KPI Cards ────────────────────────────────────────────────────
def render_kpis(latest: list[dict]):
    cols = st.columns(len(latest))
    for i, row in enumerate(latest):
        trend     = row.get("trend_label") or "En apprentissage"
        conf      = row.get("confidence") or 0.0
        emoji     = TREND_EMOJI.get(trend, "⏳")
        color     = TREND_COLORS.get(trend, "#888888")
        tick_cnt  = row.get("tick_count", 0)

        with cols[i]:
            st.metric(
                label=f"**{row['symbol']}**",
                value=f"${row['avg_price']:,.2f}",
                delta=f"{row['avg_change_pct']:+.2f}%",
            )
            st.markdown(
                f"<div style='background:{color}18; border-left:3px solid {color};"
                f"padding:6px 10px; border-radius:6px; font-size:0.81em; line-height:1.8'>"
                f"{emoji} <b>{trend}</b><br>"
                f"🎯 Confiance : <b>{conf:.0%}</b><br>"
                f"📦 Ticks/fenêtre : <b>{tick_cnt}</b>"
                f"</div>",
                unsafe_allow_html=True,
            )


# ─── Section 2 : Graphique principal ─────────────────────────────────────────
def render_price_chart(history: list[dict], symbol: str, mode: str):
    if not history:
        st.info("⏳ En attente des données — le modèle s'entraîne (30 points min)...")
        return

    df = pd.DataFrame(history)
    df["window_start"] = pd.to_datetime(df["window_start"])

    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        row_heights=[0.55, 0.25, 0.20],
        vertical_spacing=0.04,
        subplot_titles=["Prix (USDT)", "Confiance du modèle (%)", "Volume / fenêtre"]
    )

    sym_color = SYMBOL_COLORS.get(symbol, "#00B4D8")

    # ── Bande max/min ──────────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=pd.concat([df["window_start"], df["window_start"][::-1]]),
        y=pd.concat([df["max_price"], df["min_price"][::-1]]),
        fill="toself", fillcolor="rgba(0,180,216,0.07)",
        line=dict(color="rgba(0,0,0,0)"),
        name="Range", showlegend=True,
    ), row=1, col=1)

    if mode == "Chandelier (OHLC)":
        # OHLC : open = avg_price fenêtre précédente, close = avg_price courante
        df["open_price"] = df["avg_price"].shift(1).fillna(df["avg_price"])
        fig.add_trace(go.Candlestick(
            x=df["window_start"],
            open=df["open_price"], high=df["max_price"],
            low=df["min_price"],  close=df["avg_price"],
            name="OHLC",
            increasing_line_color="#2ECC71",
            decreasing_line_color="#E74C3C",
        ), row=1, col=1)
    else:
        fig.add_trace(go.Scatter(
            x=df["window_start"], y=df["avg_price"],
            mode="lines", name="Prix moyen",
            line=dict(color=sym_color, width=2.5),
        ), row=1, col=1)

        # Points colorés par tendance
        for trend, color in TREND_COLORS.items():
            mask = df["trend_label"] == trend
            if mask.any():
                fig.add_trace(go.Scatter(
                    x=df.loc[mask, "window_start"],
                    y=df.loc[mask, "avg_price"],
                    mode="markers", name=trend,
                    marker=dict(color=color, size=9, symbol="circle",
                                line=dict(color="white", width=1)),
                ), row=1, col=1)

    # ── Confiance ──────────────────────────────────────────────────────
    if "confidence" in df.columns:
        fig.add_trace(go.Scatter(
            x=df["window_start"], y=df["confidence"],
            mode="lines+markers", name="Confiance",
            line=dict(color="#F39C12", width=2),
            fill="tozeroy", fillcolor="rgba(243,156,18,0.10)",
            marker=dict(size=4),
        ), row=2, col=1)
        fig.add_hline(y=0.6, line_dash="dot",
                      line_color="rgba(255,255,255,0.25)",
                      annotation_text="60%", row=2, col=1)

    # ── Volume par fenêtre ──────────────────────────────────────────────
    if "total_volume" in df.columns:
        colors_vol = [
            TREND_COLORS.get(t, "#888888")
            for t in df.get("trend_label", ["#888888"] * len(df))
        ]
        fig.add_trace(go.Bar(
            x=df["window_start"], y=df["total_volume"],
            name="Volume", marker_color=colors_vol, opacity=0.75,
        ), row=3, col=1)

    fig.update_layout(
        **_make_dark_layout(height=560),
        legend=dict(orientation="h", y=-0.08, x=0),
        xaxis_rangeslider_visible=False,
    )
    fig.update_yaxes(title_text="Prix (USDT)", row=1, col=1)
    fig.update_yaxes(title_text="Confiance", tickformat=".0%", range=[0, 1], row=2, col=1)
    fig.update_yaxes(title_text="Volume", row=3, col=1)
    st.plotly_chart(fig, use_container_width=True)


# ─── Section 3 : Tableau prédictions + Donut ─────────────────────────────────
def render_predictions_panel(history: list[dict], symbol: str):
    if not history:
        return

    st.subheader("📋 Dernières prédictions")
    df_disp = pd.DataFrame(history).tail(15)[[
        "window_start", "avg_price", "avg_change_pct", "trend_label", "confidence"
    ]].copy()
    df_disp.columns = ["Fenêtre", "Prix ($)", "Δ%", "Tendance", "Confiance"]
    df_disp["Fenêtre"]    = pd.to_datetime(df_disp["Fenêtre"]).dt.strftime("%H:%M:%S")
    df_disp["Prix ($)"]   = df_disp["Prix ($)"].map(lambda x: f"{x:,.2f}" if x else "—")
    df_disp["Δ%"]         = df_disp["Δ%"].map(lambda x: f"{x:+.2f}%" if pd.notna(x) else "—")
    df_disp["Confiance"]  = df_disp["Confiance"].map(
        lambda x: f"{x:.0%}" if pd.notna(x) and x else "—"
    )

    def _color_trend(val):
        return f"color: {TREND_COLORS.get(val, '#888')}; font-weight:bold"

    def _color_delta(val):
        if val.startswith("+"):
            return "color: #2ECC71"
        elif val.startswith("-"):
            return "color: #E74C3C"
        return ""

    st.dataframe(
        df_disp.style
            .applymap(_color_trend, subset=["Tendance"])
            .applymap(_color_delta, subset=["Δ%"]),
        use_container_width=True,
        hide_index=True,
        height=420,
    )

    # Donut distribution
    st.subheader("🍩 Distribution des classes")
    stats = get_model_stats()
    if stats:
        df_stats = pd.DataFrame(stats)
        df_sym   = df_stats[df_stats["symbol"] == symbol]
        if not df_sym.empty:
            fig_pie = px.pie(
                df_sym, names="trend_label", values="count",
                color="trend_label",
                color_discrete_map=TREND_COLORS,
                template="plotly_dark", hole=0.48,
                custom_data=["avg_confidence"],
            )
            fig_pie.update_traces(
                hovertemplate="<b>%{label}</b><br>Count : %{value}<br>"
                              "Conf. moy : %{customdata[0]:.1%}<extra></extra>"
            )
            fig_pie.update_layout(
                height=270,
                margin=dict(t=10, b=10, l=10, r=10),
                legend=dict(orientation="h", y=-0.18),
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_pie, use_container_width=True)


# ─── Section 4 : Alertes de variation ────────────────────────────────────────
def render_alerts(threshold: float):
    st.subheader(f"🚨 Alertes — variations > ±{threshold:.1f}%")
    alerts = get_price_alerts(threshold_pct=threshold, limit=25)
    if not alerts:
        st.success("✅ Aucune variation brusque détectée sur ce seuil.")
        return

    df_alert = pd.DataFrame(alerts)
    df_alert["window_start"] = pd.to_datetime(df_alert["window_start"]).dt.strftime("%H:%M:%S")
    df_alert["avg_change_pct"] = df_alert["avg_change_pct"].map(lambda x: f"{x:+.2f}%")
    df_alert["avg_price"]      = df_alert["avg_price"].map(lambda x: f"${x:,.2f}")
    df_alert.columns = ["Symbole", "Heure", "Prix", "Variation", "Tendance", "Confiance"]
    df_alert["Confiance"] = df_alert["Confiance"].map(
        lambda x: f"{x:.0%}" if pd.notna(x) and x else "—"
    )

    def _alert_color(val):
        if "+" in str(val):
            return "color: #2ECC71; font-weight:bold"
        elif "-" in str(val):
            return "color: #E74C3C; font-weight:bold"
        return ""

    st.dataframe(
        df_alert.style.applymap(_alert_color, subset=["Variation"]),
        use_container_width=True,
        hide_index=True,
    )


# ─── Section 5 : Volume & Volatilité ─────────────────────────────────────────
def render_volume_volatility(agg_hours: int):
    agg_data = get_aggregates(hours=agg_hours)
    col_vol, col_std = st.columns(2)

    with col_vol:
        st.subheader(f"📦 Volume cumulé ({agg_hours}h)")
        if agg_data:
            df_agg  = pd.DataFrame(agg_data)
            vol_sum = df_agg.groupby("symbol")["total_volume"].sum().reset_index()
            vol_sum.columns = ["Symbole", "Volume"]
            vol_sum = vol_sum.sort_values("Volume", ascending=True)
            fig_vol = px.bar(
                vol_sum, x="Volume", y="Symbole",
                orientation="h",
                color="Symbole",
                color_discrete_map=SYMBOL_COLORS,
                template="plotly_dark",
                text_auto=".3s",
            )
            fig_vol.update_layout(
                height=310, showlegend=False,
                margin=dict(t=10, b=20, l=10, r=10),
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_vol, use_container_width=True)
        else:
            st.info("Pas encore de données agrégées.")

    with col_std:
        st.subheader(f"📉 Volatilité ({agg_hours}h)")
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
                height=310,
                margin=dict(t=10, b=20, l=10, r=10),
                legend=dict(orientation="h", y=-0.22),
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_std, use_container_width=True)


# ─── Section 6 : Corrélation inter-symboles ──────────────────────────────────
def render_correlation(agg_hours: int):
    st.subheader(f"🔗 Matrice de corrélation inter-symboles ({agg_hours}h)")
    corr_data = get_correlation_data(hours=agg_hours)
    if not corr_data or len(corr_data) < 2:
        st.info("Données insuffisantes pour calculer les corrélations.")
        return

    # Construire un DataFrame aligné sur les timestamps communs
    series = {}
    for sym, records in corr_data.items():
        series[sym] = {r["ts"]: r["price"] for r in records}

    df_corr = pd.DataFrame(series).dropna()
    if df_corr.shape[0] < 5:
        st.info("Pas assez de fenêtres communes pour la corrélation.")
        return

    corr_matrix = df_corr.corr().round(2)
    labels = list(corr_matrix.columns)

    fig_heat = go.Figure(go.Heatmap(
        z=corr_matrix.values,
        x=labels, y=labels,
        colorscale="RdYlGn",
        zmin=-1, zmax=1,
        text=corr_matrix.values,
        texttemplate="%{text:.2f}",
        showscale=True,
    ))
    fig_heat.update_layout(
        **_make_dark_layout(height=360),
        xaxis_side="bottom",
    )
    st.plotly_chart(fig_heat, use_container_width=True)
    st.caption(
        "Corrélation de Pearson sur les prix moyens des fenêtres temporelles communes. "
        "1 = parfaitement corrélé, -1 = inversement corrélé."
    )


# ─── Section 7 : Ticks bruts ─────────────────────────────────────────────────
def render_raw_ticks(symbol: str):
    st.subheader(f"⚡ Ticks bruts — {symbol} (100 derniers)")
    raw = get_raw_ticks(symbol, limit=100)
    if not raw:
        st.info("Pas encore de ticks bruts disponibles.")
        return

    df_raw = pd.DataFrame(raw)
    df_raw["event_time"] = pd.to_datetime(df_raw["event_time"])

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        row_heights=[0.65, 0.35],
                        vertical_spacing=0.04)

    sym_color = SYMBOL_COLORS.get(symbol, "#00B4D8")
    fig.add_trace(go.Scatter(
        x=df_raw["event_time"], y=df_raw["price"],
        mode="lines+markers",
        line=dict(color=sym_color, width=1.5),
        marker=dict(size=4),
        name="Prix tick",
    ), row=1, col=1)

    # Volume des ticks
    if "volume" in df_raw.columns:
        fig.add_trace(go.Bar(
            x=df_raw["event_time"], y=df_raw["volume"],
            name="Volume tick",
            marker_color=sym_color, opacity=0.5,
        ), row=2, col=1)

    fig.update_layout(
        **_make_dark_layout(height=300),
        legend=dict(orientation="h", y=-0.15),
    )
    st.plotly_chart(fig, use_container_width=True)


# ─── Section 8 : Comparaison multi-crypto ────────────────────────────────────
def render_comparison(agg_hours: int):
    st.subheader(f"🔀 Comparaison des prix normalisés ({agg_hours}h)")
    agg_data = get_aggregates(hours=agg_hours)
    if not agg_data:
        st.info("Pas de données.")
        return

    df = pd.DataFrame(agg_data)
    df["window_start"] = pd.to_datetime(df["window_start"])

    # Normalisation min-max par symbole pour comparaison sur la même échelle
    df_pivot = df.pivot_table(
        index="window_start", columns="symbol", values="avg_price"
    )
    df_norm = (df_pivot - df_pivot.min()) / (df_pivot.max() - df_pivot.min())
    df_norm = df_norm.reset_index().melt(id_vars="window_start",
                                          var_name="symbol", value_name="norm_price")

    fig = px.line(
        df_norm, x="window_start", y="norm_price", color="symbol",
        color_discrete_map=SYMBOL_COLORS,
        template="plotly_dark",
        labels={"norm_price": "Prix normalisé (0–1)", "window_start": ""},
    )
    fig.update_layout(
        **_make_dark_layout(height=350),
        legend=dict(orientation="h", y=-0.18),
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Prix normalisés min-max par crypto — permet de comparer les dynamiques indépendamment des ordres de grandeur.")


# ─── Rendu principal ──────────────────────────────────────────────────────────
st.title("📈 CryptoStream Analytics")
st.caption("Classification de tendance en temps réel · Kafka · Spark · Random Forest")

placeholder = st.empty()


def render():
    with placeholder.container():

        latest = get_latest_prices()
        if not latest:
            st.info("⏳ En attente des premières données Kafka/Spark...")
            return

        # ── KPIs ──────────────────────────────────────────────────────────
        render_kpis(latest)
        st.divider()

        # ── Graphique principal + Prédictions ─────────────────────────────
        col_chart, col_table = st.columns([2, 1])
        history = get_price_history(symbol_selected, limit=history_limit)

        with col_chart:
            st.subheader(f"📊 {symbol_selected} — Prix & Tendances ML")
            render_price_chart(history, symbol_selected, chart_mode)

        with col_table:
            render_predictions_panel(history, symbol_selected)

        st.divider()

        # ── Alertes ───────────────────────────────────────────────────────
        render_alerts(alert_threshold)
        st.divider()

        # ── Volume & Volatilité ───────────────────────────────────────────
        render_volume_volatility(agg_hours)
        st.divider()

        # ── Corrélation ───────────────────────────────────────────────────
        render_correlation(agg_hours)
        st.divider()

        # ── Comparaison multi-crypto (si activé) ──────────────────────────
        if compare_mode:
            render_comparison(agg_hours)
            st.divider()

        # ── Ticks bruts ───────────────────────────────────────────────────
        render_raw_ticks(symbol_selected)

        # ── Footer ────────────────────────────────────────────────────────
        st.caption(
            f"🔄 Refresh toutes les {REFRESH_INTERVAL}s · "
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