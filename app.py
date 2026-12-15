import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Stock AI Analyzer",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
.signal-buy { background: #1e4620; border: 2px solid #2ecc71; padding: 1rem; border-radius: 10px; color: #2ecc71; font-weight: bold; font-size: 1.2rem; }
.signal-sell { background: #461e1e; border: 2px solid #e74c3c; padding: 1rem; border-radius: 10px; color: #e74c3c; font-weight: bold; font-size: 1.2rem; }
.signal-hold { background: #463e1e; border: 2px solid #f39c12; padding: 1rem; border-radius: 10px; color: #f39c12; font-weight: bold; font-size: 1.2rem; }
.metric-card { background: #1e1e2e; padding: 1rem; border-radius: 10px; border: 1px solid #333; }
.stTabs [data-baseweb="tab-list"] { gap: 8px; }
.stTabs [data-baseweb="tab"] { background: #2d2d44; border-radius: 8px; padding: 0.5rem 1rem; }
.stTabs [aria-selected="true"] { background: #3d3d5c !important; }
</style>
""",
    unsafe_allow_html=True,
)


class TechnicalAnalysis:
    @staticmethod
    def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["SMA_20"] = df["Close"].rolling(20).mean()
        df["SMA_50"] = df["Close"].rolling(50).mean()
        df["EMA_12"] = df["Close"].ewm(span=12, adjust=False).mean()
        df["EMA_26"] = df["Close"].ewm(span=26, adjust=False).mean()
        df["MACD"] = df["EMA_12"] - df["EMA_26"]
        df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
        df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]

        delta = df["Close"].diff()
        gain = delta.where(delta > 0, 0).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / loss
        df["RSI"] = 100 - (100 / (1 + rs))

        df["BB_Middle"] = df["Close"].rolling(20).mean()
        bb_std = df["Close"].rolling(20).std()
        df["BB_Upper"] = df["BB_Middle"] + 2 * bb_std
        df["BB_Lower"] = df["BB_Middle"] - 2 * bb_std
        df["BB_Width"] = (df["BB_Upper"] - df["BB_Lower"]) / df["BB_Middle"]
        df["BB_Position"] = (
            (df["Close"] - df["BB_Lower"]) / (df["BB_Upper"] - df["BB_Lower"])
        )

        df["Volume_SMA"] = df["Volume"].rolling(20).mean()
        df["Volume_Ratio"] = df["Volume"] / df["Volume_SMA"]

        high_low = df["High"] - df["Low"]
        high_close = np.abs(df["High"] - df["Close"].shift())
        low_close = np.abs(df["Low"] - df["Close"].shift())
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        df["ATR"] = tr.rolling(14).mean()
        df["ATR_Pct"] = df["ATR"] / df["Close"] * 100

        df["Momentum_10"] = df["Close"] / df["Close"].shift(10) - 1
        df["ROC_10"] = (
            (df["Close"] - df["Close"].shift(10)) / df["Close"].shift(10) * 100
        )

        low_14 = df["Low"].rolling(14).min()
        high_14 = df["High"].rolling(14).max()
        df["Stoch_K"] = 100 * (df["Close"] - low_14) / (high_14 - low_14)
        df["Stoch_D"] = df["Stoch_K"].rolling(3).mean()
        df["Return_1d"] = df["Close"].pct_change()
        df["Return_5d"] = df["Close"].pct_change(5)
        df["Target"] = (df["Close"].shift(-5) > df["Close"]).astype(int)
        return df.dropna()

    @staticmethod
    def get_signal_interpretation(row) -> dict:
        signals = []
        if row["RSI"] < 30:
            signals.append(("RSI", "SOBREVENTA 🟢", "buy"))
        elif row["RSI"] > 70:
            signals.append(("RSI", "SOBRECOMPRA 🔴", "sell"))
        else:
            signals.append(("RSI", f'NEUTRAL ({row["RSI"]:.0f})', "hold"))

        if row["MACD"] > row["MACD_Signal"] and row["MACD_Hist"] > 0:
            signals.append(("MACD", "ALCISTA 🟢", "buy"))
        elif row["MACD"] < row["MACD_Signal"] and row["MACD_Hist"] < 0:
            signals.append(("MACD", "BAJISTA 🔴", "sell"))
        else:
            signals.append(("MACD", "NEUTRAL", "hold"))

        if row["SMA_20"] > row["SMA_50"] and row["Close"] > row["SMA_20"]:
            signals.append(("MM", "TENDENCIA ALCISTA 🟢", "buy"))
        elif row["SMA_20"] < row["SMA_50"] and row["Close"] < row["SMA_20"]:
            signals.append(("MM", "TENDENCIA BAJISTA 🔴", "sell"))
        else:
            signals.append(("MM", "LATERAL 🟡", "hold"))

        if row["BB_Position"] < 0.2:
            signals.append(("BB", "CERCA BANDA INFERIOR 🟢", "buy"))
        elif row["BB_Position"] > 0.8:
            signals.append(("BB", "CERCA BANDA SUPERIOR 🔴", "sell"))
        else:
            signals.append(("BB", "EN RANGO 🟡", "hold"))

        if row["Volume_Ratio"] > 1.5:
            signals.append(("VOL", "VOLUMEN ALTO 🟢", "buy"))
        elif row["Volume_Ratio"] < 0.5:
            signals.append(("VOL", "VOLUMEN BAJO 🔴", "sell"))
        else:
            signals.append(("VOL", "VOLUMEN NORMAL 🟡", "hold"))

        if row["Stoch_K"] < 20 and row["Stoch_D"] < 20:
            signals.append(("STOCH", "SOBREVENTA 🟢", "buy"))
        elif row["Stoch_K"] > 80 and row["Stoch_D"] > 80:
            signals.append(("STOCH", "SOBRECOMPRA 🔴", "sell"))
        else:
            signals.append(("STOCH", "NEUTRAL 🟡", "hold"))

        buy_votes = sum(1 for signal in signals if signal[2] == "buy")
        sell_votes = sum(1 for signal in signals if signal[2] == "sell")
        if buy_votes > sell_votes:
            overall = ("COMPRA 🟢", "buy", buy_votes, sell_votes)
        elif sell_votes > buy_votes:
            overall = ("VENTA 🔴", "sell", buy_votes, sell_votes)
        else:
            overall = ("MANTENER 🟡", "hold", buy_votes, sell_votes)
        return {"signals": signals, "overall": overall}


class StockMLModel:
    def __init__(self):
        self.model = RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )
        self.feature_cols = [
            "RSI",
            "MACD",
            "MACD_Signal",
            "MACD_Hist",
            "BB_Position",
            "BB_Width",
            "Volume_Ratio",
            "ATR_Pct",
            "Momentum_10",
            "ROC_10",
            "Stoch_K",
            "Stoch_D",
            "Return_1d",
            "Return_5d",
        ]
        self.is_trained = False

    def prepare_features(self, df: pd.DataFrame) -> tuple:
        available_cols = [c for c in self.feature_cols if c in df.columns]
        X = df[available_cols].fillna(0)
        y = df["Target"] if "Target" in df.columns else None
        return X, y

    def train(self, df: pd.DataFrame) -> dict:
        X, y = self.prepare_features(df)
        if y is None or len(X) < 100:
            return {"error": "Datos insuficientes para entrenar"}
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, shuffle=False, random_state=42
        )
        self.model.fit(X_train, y_train)
        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        importance = (
            pd.DataFrame(
                {"feature": X.columns, "importance": self.model.feature_importances_}
            )
            .sort_values("importance", ascending=False)
        )
        self.is_trained = True
        return {
            "accuracy": accuracy,
            "importance": importance,
            "train_size": len(X_train),
            "test_size": len(X_test),
        }

    def predict(self, df: pd.DataFrame) -> dict:
        if not self.is_trained:
            return {"error": "Modelo no entrenado"}
        X, _ = self.prepare_features(df)
        if len(X) == 0:
            return {"error": "Sin datos para predecir"}
        last_features = X.iloc[[-1]]
        proba = self.model.predict_proba(last_features)[0]
        prediction = self.model.predict(last_features)[0]
        return {
            "prediction": int(prediction),
            "confidence": float(max(proba)),
            "proba_up": float(proba[1]) if len(proba) > 1 else 0.5,
            "proba_down": float(proba[0]) if len(proba) > 1 else 0.5,
        }


@st.cache_data(ttl=300)
def fetch_data(symbol: str, period: str = "1y", interval: str = "1d") -> pd.DataFrame:
    try:
        ticker = yf.Ticker(symbol)
        df = ticker.history(period=period, interval=interval)
        if df.empty:
            return None
        return df[["Open", "High", "Low", "Close", "Volume"]]
    except Exception as exc:
        st.error(f"Error descargando {symbol}: {exc}")
        return None


@st.cache_data(ttl=3600)
def search_symbols(query: str) -> list:
    popular = {
        "AAPL": "Apple Inc.", "MSFT": "Microsoft", "GOOGL": "Alphabet",
        "AMZN": "Amazon", "NVDA": "NVIDIA", "TSLA": "Tesla",
        "META": "Meta", "NFLX": "Netflix", "AMD": "AMD",
        "INTC": "Intel", "SPY": "S&P 500 ETF", "QQQ": "NASDAQ 100 ETF",
        "BTC-USD": "Bitcoin", "ETH-USD": "Ethereum",
        "SAN.MC": "Banco Santander", "BBVA.MC": "BBVA",
        "IBE.MC": "Iberdrola", "ITX.MC": "Inditex",
        "REP.MC": "Repsol", "TEF.MC": "Telefónica",
    }
    query_upper = query.upper()
    results = []
    for symbol, name in popular.items():
        if query_upper in symbol or query_upper in name.upper():
            results.append(f"{symbol} - {name}")
    return results[:20]


def create_chart(df: pd.DataFrame, symbol: str) -> go.Figure:
    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.5, 0.15, 0.15, 0.2],
        subplot_titles=(f"{symbol} - Precio & Indicadores", "MACD", "RSI", "Volumen"),
    )
    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name="Precio",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(go.Scatter(x=df.index, y=df["SMA_20"], name="SMA 20", line=dict(color="#2ecc71", width=1)), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["SMA_50"], name="SMA 50", line=dict(color="#e74c3c", width=1)), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["BB_Upper"], name="BB Upper", line=dict(color="rgba(100,100,255,0.3)", width=1), showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["BB_Lower"], name="BB Lower", line=dict(color="rgba(100,100,255,0.3)", width=1), fill="tonexty", fillcolor="rgba(100,100,255,0.05)", showlegend=False), row=1, col=1)
    fig.add_trace(go.Bar(x=df.index, y=df["MACD_Hist"], name="Histograma", marker_color=np.where(df["MACD_Hist"] >= 0, "#2ecc71", "#e74c3c")), row=2, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["MACD"], name="MACD", line=dict(color="#3498db", width=1.5)), row=2, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["MACD_Signal"], name="Señal", line=dict(color="#f39c12", width=1.5)), row=2, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["RSI"], name="RSI", line=dict(color="#9b59b6", width=1.5)), row=3, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color="#e74c3c", row=3, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="#2ecc71", row=3, col=1)
    fig.add_hline(y=50, line_dash="dot", line_color="#95a5a6", row=3, col=1)
    colors = np.where(df["Close"] >= df["Open"], "#2ecc71", "#e74c3c")
    fig.add_trace(go.Bar(x=df.index, y=df["Volume"], name="Volumen", marker_color=colors), row=4, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["Volume_SMA"], name="Vol SMA 20", line=dict(color="#f39c12", width=1)), row=4, col=1)
    fig.update_layout(
        template="plotly_dark",
        height=900,
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis_rangeslider_visible=False,
        margin=dict(l=50, r=50, t=80, b=50),
    )
    fig.update_yaxes(title_text="Precio", row=1, col=1)
    fig.update_yaxes(title_text="MACD", row=2, col=1)
    fig.update_yaxes(title_text="RSI", range=[0, 100], row=3, col=1)
    fig.update_yaxes(title_text="Volumen", row=4, col=1)
    return fig


def main():
    st.title("📈 Stock AI Analyzer")
    st.caption("Análisis técnico automatizado + ML para señales de trading | **No es asesoría financiera**")

    with st.sidebar:
        st.header("⚙️ Configuración")
        search_query = st.text_input("🔍 Buscar símbolo", placeholder="Ej: AAPL, TSLA, BTC-USD, SAN.MC...")
        if search_query:
            suggestions = search_symbols(search_query)
            if suggestions:
                selected = st.selectbox("Sugerencias", suggestions)
                symbol = selected.split(" - ")[0]
            else:
                symbol = search_query.upper()
        else:
            symbol = st.text_input("Símbolo directo", value="AAPL").upper()

        col1, col2 = st.columns(2)
        with col1:
            period = st.selectbox("Período", ["1mo", "3mo", "6mo", "1y", "2y", "5y"], index=3)
        with col2:
            interval = st.selectbox("Intervalo", ["1d", "1h", "1wk"], index=0)

        st.divider()
        if st.button("🔄 Analizar", type="primary", use_container_width=True):
            st.session_state["analyze"] = True
            st.session_state["symbol"] = symbol
            st.session_state["period"] = period
            st.session_state["interval"] = interval

        st.divider()
        st.markdown("### 📊 Símbolos rápidos")
        quick_cols = st.columns(2)
        quick_symbols = [
            ("AAPL", "Apple"), ("NVDA", "NVIDIA"), ("TSLA", "Tesla"),
            ("BTC-USD", "Bitcoin"), ("ETH-USD", "Ethereum"),
            ("SPY", "S&P 500"), ("QQQ", "NASDAQ 100"),
            ("SAN.MC", "Santander"), ("BBVA.MC", "BBVA"), ("IBE.MC", "Iberdrola"),
        ]
        for i, (sym, name) in enumerate(quick_symbols):
            with quick_cols[i % 2]:
                if st.button(sym, key=f"quick_{sym}", use_container_width=True):
                    st.session_state["analyze"] = True
                    st.session_state["symbol"] = sym
                    st.session_state["period"] = period
                    st.session_state["interval"] = interval

        st.divider()
        st.markdown(
            """
**⚠️ Disclaimer importante:**
- Esta herramienta es **educativa/experimental**
- Las predicciones **NO garantizan** resultados
- Usa **gestión de riesgo** (stop-loss, position sizing)
- Diversifica y no inviertas lo que no puedas perder
"""
        )

    if not st.session_state.get("analyze", False):
        st.markdown(
            """
## 🚀 Bienvenido a Stock AI Analyzer

- 📊 **Análisis técnico completo**: RSI, MACD, medias móviles, Bollinger Bands, volumen, Stochastic y ATR
- 🤖 **Machine Learning**: Random Forest para clasificar la tendencia a 5 días
- 📈 **Gráficos interactivos** con Plotly
- 🎯 **Señal combinada**: voto técnico + ML

Escribe un símbolo en la barra lateral y pulsa **Analizar**.
"""
        )
        examples = [
            ("AAPL", "MSFT", "NVDA", "TSLA", "GOOGL", "AMZN", "META", "SPY", "QQQ"),
            ("SAN.MC", "BBVA.MC", "IBE.MC", "ITX.MC", "REP.MC", "TEF.MC", "AENA.MC", "FER.MC"),
            ("BTC-USD", "ETH-USD", "SOL-USD", "ADA-USD", "DOT-USD", "AVAX-USD"),
        ]
        for symbols in examples:
            cols = st.columns(len(symbols))
            for i, symbol in enumerate(symbols):
                with cols[i]:
                    if st.button(symbol, key=f"ex_{symbol}", use_container_width=True):
                        st.session_state["analyze"] = True
                        st.session_state["symbol"] = symbol
                        st.session_state["period"] = "1y"
                        st.session_state["interval"] = "1d"
                        st.rerun()
        return

    symbol = st.session_state["symbol"]
    period = st.session_state["period"]
    interval = st.session_state["interval"]
    with st.spinner(f"Descargando y analizando {symbol}..."):
        df = fetch_data(symbol, period, interval)
    if df is None or len(df) < 50:
        st.error(f"❌ No hay datos suficientes para {symbol}. Prueba otro símbolo o período.")
        return

    df_ta = TechnicalAnalysis.add_indicators(df)
    if len(df_ta) < 100:
        st.error(f"❌ No hay datos suficientes después del cálculo de indicadores para {symbol}.")
        return
    last = df_ta.iloc[-1]
    prev = df_ta.iloc[-2]
    tech_signals = TechnicalAnalysis.get_signal_interpretation(last)
    ml_model = StockMLModel()
    train_result = ml_model.train(df_ta)
    ml_pred = ml_model.predict(df_ta)

    st.subheader(f"📊 Análisis: {symbol} | {last.name.strftime('%Y-%m-%d %H:%M')}")
    price_change = last["Close"] - prev["Close"]
    price_change_pct = price_change / prev["Close"] * 100
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("Precio Actual", f"${last['Close']:.2f}", f"{price_change:+.2f} ({price_change_pct:+.2f}%)")
    with col2:
        st.metric("RSI", f"{last['RSI']:.1f}", "Sobreventa" if last["RSI"] < 30 else "Sobrecompra" if last["RSI"] > 70 else "Neutral")
    with col3:
        st.metric("MACD", f"{last['MACD']:.4f}", "Alcista" if last["MACD"] > last["MACD_Signal"] else "Bajista")
    with col4:
        vol_signal = "Alto" if last["Volume_Ratio"] > 1.5 else "Bajo" if last["Volume_Ratio"] < 0.5 else "Normal"
        st.metric("Volumen Ratio", f"{last['Volume_Ratio']:.2f}x", vol_signal)
    with col5:
        volatility = "Alta" if last["ATR_Pct"] > 2 else "Normal" if last["ATR_Pct"] > 1 else "Baja"
        st.metric("ATR %", f"{last['ATR_Pct']:.2f}%", f"Volatilidad {volatility}")

    st.divider()
    signal_col1, signal_col2 = st.columns(2)
    with signal_col1:
        st.markdown("### 🤖 Señal Técnica (Voto ponderado)")
        overall_text, overall_type, buy_v, sell_v = tech_signals["overall"]
        css = "signal-buy" if overall_type == "buy" else "signal-sell" if overall_type == "sell" else "signal-hold"
        icon = "🟢" if overall_type == "buy" else "🔴" if overall_type == "sell" else "🟡"
        st.markdown(
            f'<div class="{css}">{icon} {overall_text} (Compras: {buy_v} | Ventas: {sell_v})</div>',
            unsafe_allow_html=True,
        )
        st.markdown("**Detalle por indicador:**")
        for name, desc, typ in tech_signals["signals"]:
            indicator_icon = "🟢" if typ == "buy" else "🔴" if typ == "sell" else "🟡"
            st.write(f"{indicator_icon} **{name}**: {desc}")

    with signal_col2:
        st.markdown("### 🧠 Predicción ML (Random Forest)")
        if "error" not in ml_pred:
            pred_text = "SUBE 🟢" if ml_pred["prediction"] == 1 else "BAJA 🔴"
            conf = ml_pred["confidence"] * 100
            proba_up = ml_pred["proba_up"] * 100
            css = "signal-buy" if ml_pred["prediction"] == 1 else "signal-sell"
            st.markdown(
                f'<div class="{css}">{pred_text} (Confianza: {conf:.1f}% | Prob. Subida: {proba_up:.1f}%)</div>',
                unsafe_allow_html=True,
            )
            if "accuracy" in train_result:
                st.metric("Precisión modelo (test)", f"{train_result['accuracy'] * 100:.1f}%")
                st.caption(
                    f"Entrenado con {train_result['train_size']} muestras | "
                    f"Test: {train_result['test_size']}"
                )
        else:
            st.warning(f"ML no disponible: {ml_pred['error']}")

    st.divider()
    st.markdown("### 🎯 Señal Combinada (Técnica + ML)")
    tech_score = (
        1 if tech_signals["overall"][1] == "buy"
        else -1 if tech_signals["overall"][1] == "sell"
        else 0
    )
    ml_score = 1 if ml_pred.get("prediction", 0) == 1 else -1
    combined = tech_score + ml_score
    comb_col1, comb_col2, comb_col3 = st.columns(3)
    with comb_col1:
        st.metric("Voto Técnico", "🟢 Compra" if tech_score == 1 else "🔴 Venta" if tech_score == -1 else "🟡 Neutral")
    with comb_col2:
        st.metric("Voto ML", "🟢 Compra" if ml_score == 1 else "🔴 Venta")
    with comb_col3:
        if combined >= 1:
            st.markdown('<div class="signal-buy">🟢 SEÑAL FINAL: COMPRA</div>', unsafe_allow_html=True)
        elif combined <= -1:
            st.markdown('<div class="signal-sell">🔴 SEÑAL FINAL: VENTA</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="signal-hold">🟡 SEÑAL FINAL: MANTENER / ESPERAR</div>', unsafe_allow_html=True)

    st.divider()
    st.plotly_chart(create_chart(df_ta, symbol), use_container_width=True)
    with st.expander("📋 Últimos datos calculados"):
        display_cols = [
            "Close", "RSI", "MACD", "MACD_Signal", "SMA_20", "SMA_50",
            "BB_Position", "Volume_Ratio", "ATR_Pct", "Stoch_K", "Stoch_D",
        ]
        avail = [c for c in display_cols if c in df_ta.columns]
        st.dataframe(df_ta[avail].tail(20).style.format("{:.4f}"), use_container_width=True)

    if "importance" in train_result:
        with st.expander("🔍 Importancia de variables (ML)"):
            imp_df = train_result["importance"].head(10)
            fig_imp = go.Figure(
                go.Bar(
                    x=imp_df["importance"],
                    y=imp_df["feature"],
                    orientation="h",
                    marker_color="#3498db",
                )
            )
            fig_imp.update_layout(template="plotly_dark", height=400, title="Top 10 Features")
            st.plotly_chart(fig_imp, use_container_width=True)


if __name__ == "__main__":
    main()
