"""
Pair Trading - App de analisis (escaner + dimensionamiento + monitor)
Reutiliza la logica validada en Colab. NO ejecuta operaciones: es una herramienta
de analisis. Las ordenes las pones tu a mano en tu broker.
"""

import json
import os
import datetime as dt
from itertools import combinations

import requests
import numpy as np
import pandas as pd
import streamlit as st

try:
    from statsmodels.tsa.stattools import coint
    import statsmodels.api as sm
    HAY_STATSMODELS = True
except Exception:
    HAY_STATSMODELS = False

# ------------------------------------------------------------------
# Configuracion general
# ------------------------------------------------------------------
st.set_page_config(page_title="Pair Trading", page_icon="\U0001F4C8", layout="wide")

ARCHIVO_POSICIONES = "posiciones.json"

# Universo por defecto: activos de Quantfury con par en Coinbase
ACTIVOS_DEFECTO = {
    "AAVE": "AAVE-USD", "ADA": "ADA-USD", "APT": "APT-USD", "ARB": "ARB-USD",
    "ATOM": "ATOM-USD", "AVAX": "AVAX-USD", "BCH": "BCH-USD", "BTC": "BTC-USD",
    "DOGE": "DOGE-USD", "DOT": "DOT-USD", "ETC": "ETC-USD", "ETH": "ETH-USD",
    "FIL": "FIL-USD", "HBAR": "HBAR-USD", "INJ": "INJ-USD", "LINK": "LINK-USD",
    "LTC": "LTC-USD", "MANA": "MANA-USD", "NEAR": "NEAR-USD", "ONDO": "ONDO-USD",
    "OP": "OP-USD", "POL": "POL-USD", "RENDER": "RENDER-USD", "SAND": "SAND-USD",
    "SOL": "SOL-USD", "SUI": "SUI-USD", "TAO": "TAO-USD", "XLM": "XLM-USD",
    "XRP": "XRP-USD", "ZEC": "ZEC-USD",
}

# ------------------------------------------------------------------
# Descarga de datos (Coinbase) con cache
# ------------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def descarga_precios(activos: dict, dias: int) -> pd.DataFrame:
    """Descarga cierres diarios de Coinbase. Filtra activos con datos viejos."""
    end = dt.datetime.now(dt.timezone.utc)
    start = end - dt.timedelta(days=dias)
    hoy = dt.date.today()
    series = {}
    descartados = []
    for ticker, prod in activos.items():
        url = f"https://api.exchange.coinbase.com/products/{prod}/candles"
        try:
            r = requests.get(
                url,
                params={"granularity": 86400, "start": start.isoformat(), "end": end.isoformat()},
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=15,
            )
        except Exception:
            descartados.append(f"{ticker} (error de red)")
            continue
        if r.status_code != 200:
            descartados.append(f"{ticker} (error {r.status_code})")
            continue
        velas = r.json()
        if not isinstance(velas, list) or len(velas) == 0:
            descartados.append(f"{ticker} (sin datos)")
            continue
        s = pd.Series(
            {pd.Timestamp(v[0], unit="s").normalize(): float(v[4]) for v in velas},
            name=ticker,
        ).sort_index()
        if (hoy - s.index.max().date()).days > 3:
            descartados.append(f"{ticker} (datos viejos)")
            continue
        series[ticker] = s
    if not series:
        return pd.DataFrame(), descartados
    df = pd.concat(series.values(), axis=1).dropna()
    return df, descartados


def z_score(serie_ratio: pd.Series, ventana: int = 30) -> pd.Series:
    media = serie_ratio.rolling(ventana).mean()
    desv = serie_ratio.rolling(ventana).std()
    return (serie_ratio - media) / desv


# ------------------------------------------------------------------
# Persistencia de posiciones
# ------------------------------------------------------------------
def carga_posiciones() -> list:
    if os.path.exists(ARCHIVO_POSICIONES):
        try:
            with open(ARCHIVO_POSICIONES, "r") as f:
                return json.load(f)
        except Exception:
            return []
    return []


def guarda_posiciones(posiciones: list):
    try:
        with open(ARCHIVO_POSICIONES, "w") as f:
            json.dump(posiciones, f, indent=2)
    except Exception as e:
        st.warning(f"No se pudieron guardar las posiciones: {e}")


# ------------------------------------------------------------------
# Cabecera
# ------------------------------------------------------------------
st.title("\U0001F4C8 Pair Trading")
st.caption(
    "Herramienta de analisis. No ejecuta operaciones: las ordenes las pones tu en tu broker. "
    "Esto no es asesoramiento de inversion."
)

if not HAY_STATSMODELS:
    st.error("Falta la libreria statsmodels. Revisa requirements.txt.")
    st.stop()

tab_escaner, tab_calc, tab_monitor = st.tabs(["\U0001F50D Escaner", "\U0001F4D0 Dimensionamiento", "\U0001F4CA Monitor"])

# ==================================================================
# PESTANA 1 - ESCANER
# ==================================================================
with tab_escaner:
    st.subheader("Buscar pares atractivos")
    col1, col2, col3 = st.columns(3)
    with col1:
        dias = st.number_input("Dias de historico", min_value=60, max_value=300, value=280, step=10)
    with col2:
        corr_min = st.slider("Correlacion minima", 0.5, 0.95, 0.70, 0.05)
    with col3:
        z_min = st.slider("|z| minimo para 'en zona'", 1.0, 3.0, 2.0, 0.1)

    activos_texto = st.text_input(
        "Activos (separados por coma)",
        value=",".join(ACTIVOS_DEFECTO.keys()),
        help="Usa los simbolos de tu broker. Se buscara cada uno como SIMBOLO-USD en Coinbase.",
    )

    if st.button("Escanear mercado", type="primary"):
        activos = {a.strip().upper(): f"{a.strip().upper()}-USD" for a in activos_texto.split(",") if a.strip()}
        with st.spinner("Descargando precios y analizando pares..."):
            df, descartados = descarga_precios(activos, int(dias))

        if df.empty:
            st.error("No se pudieron descargar datos. Puede ser un bloqueo temporal de la fuente.")
        else:
            if descartados:
                st.info("Descartados: " + ", ".join(descartados))
            ultimo = df.index.max().date()
            reciente = (dt.date.today() - ultimo).days <= 3
            st.write(
                f"**Activos analizados:** {len(df.columns)} | "
                f"**Rango:** {df.index.min().date()} a {ultimo} ({len(df)} dias) "
                + ("\u2705" if reciente else "\u26A0\uFE0F datos no recientes, no operar")
            )

            rend = df.pct_change().dropna()
            filas = []
            for a, b in combinations(df.columns, 2):
                try:
                    _, pval, _ = coint(df[a], df[b])
                except Exception:
                    continue
                corr = rend[a].corr(rend[b])
                ratio = df[a] / df[b]
                zv = z_score(ratio).iloc[-1]
                filas.append({
                    "Par": f"{a}/{b}", "A": a, "B": b,
                    "Correlacion": round(corr, 2), "p_coint": round(pval, 3),
                    "z": round(zv, 2),
                })
            t = pd.DataFrame(filas)
            atractivos = t[(t["p_coint"] < 0.05) & (t["Correlacion"] > corr_min) & (t["z"].abs() >= z_min)]
            atractivos = atractivos.sort_values("p_coint")

            st.markdown("### Pares atractivos (cointegran + correlacion alta + en zona)")
            if atractivos.empty:
                st.warning("Ningun par cumple los tres criterios ahora mismo. Esperar es una decision valida.")
            else:
                st.dataframe(
                    atractivos[["Par", "Correlacion", "p_coint", "z"]].reset_index(drop=True),
                    use_container_width=True,
                )
                # Detector de activos repetidos
                cuenta = pd.concat([atractivos["A"], atractivos["B"]]).value_counts()
                repetidos = cuenta[cuenta > 1]
                if not repetidos.empty:
                    st.warning(
                        "**Activos repetidos** (varios pares comparten activo = la misma apuesta repetida, "
                        "no diversificacion): "
                        + ", ".join(f"{k} ({v}x)" for k, v in repetidos.items())
                    )
                st.caption(
                    "Recuerda: un par 'atractivo' esta estadisticamente estirado, no garantiza reversion. "
                    "Comprueba si hay noticias en cualquiera de las dos patas antes de operar."
                )

            with st.expander("Ver todos los pares analizados"):
                st.dataframe(t.sort_values("p_coint")[["Par", "Correlacion", "p_coint", "z"]].reset_index(drop=True),
                             use_container_width=True)

# ==================================================================
# PESTANA 2 - DIMENSIONAMIENTO
# ==================================================================
with tab_calc:
    st.subheader("Reparto del capital por beta")
    st.caption("Calcula cuanto poner en cada pata para que sea neutral al mercado, no mitad y mitad.")

    col1, col2, col3 = st.columns(3)
    with col1:
        act_a = st.text_input("Activo A (primero del par)", value="HBAR").strip().upper()
    with col2:
        act_b = st.text_input("Activo B (segundo del par)", value="SAND").strip().upper()
    with col3:
        capital = st.number_input("Capital total ($)", min_value=10.0, value=500.0, step=50.0)

    dias_beta = st.number_input("Dias para calcular beta", min_value=60, max_value=300, value=280, step=10, key="dias_beta")

    if st.button("Calcular reparto", type="primary"):
        activos = {act_a: f"{act_a}-USD", act_b: f"{act_b}-USD"}
        with st.spinner("Descargando precios..."):
            df, descartados = descarga_precios(activos, int(dias_beta))

        if df.empty or act_a not in df.columns or act_b not in df.columns:
            st.error(f"No se pudieron descargar ambos activos. Descartados: {', '.join(descartados)}")
        else:
            rend = df.pct_change().dropna()
            pA, pB = df[act_a].iloc[-1], df[act_b].iloc[-1]
            beta = sm.OLS(rend[act_a], sm.add_constant(rend[act_b])).fit().params[act_b]
            ratio = df[act_a] / df[act_b]
            zv = z_score(ratio).iloc[-1]
            dir_a, dir_b = ("CORTO", "LARGO") if zv > 0 else ("LARGO", "CORTO")

            peso_a, peso_b = 1.0, abs(beta)
            not_a = capital * peso_a / (peso_a + peso_b)
            not_b = capital * peso_b / (peso_a + peso_b)

            st.markdown(f"### {act_a}/{act_b}")
            c1, c2, c3 = st.columns(3)
            c1.metric("z-score actual", f"{zv:+.2f}")
            c2.metric(f"Beta ({act_a} vs {act_b})", f"{beta:.2f}")
            c3.metric("Direccion", f"{dir_a} {act_a}")

            st.markdown("#### Reparto")
            reparto = pd.DataFrame([
                {"Pata": f"{dir_a} {act_a}", "Dolares": f"${not_a:.0f}", "Unidades": f"{not_a/pA:.2f}", "Precio": f"{pA:.4f}"},
                {"Pata": f"{dir_b} {act_b}", "Dolares": f"${not_b:.0f}", "Unidades": f"{not_b/pB:.2f}", "Precio": f"{pB:.4f}"},
            ])
            st.dataframe(reparto, use_container_width=True, hide_index=True)
            st.caption(
                f"Volatilidad diaria: {act_a} {rend[act_a].std()*100:.1f}% / {act_b} {rend[act_b].std()*100:.1f}%. "
                "Antes de abrir: comprueba el coste de financiacion del corto y que no haya noticias en ninguna pata."
            )

            if st.button("Guardar como posicion en el Monitor"):
                posiciones = carga_posiciones()
                posiciones.append({
                    "par": f"{act_a}/{act_b}", "A": act_a, "B": act_b,
                    "dir_a": dir_a, "dir_b": dir_b,
                    "entrada_a": round(pA, 6), "entrada_b": round(pB, 6),
                    "notional_a": round(not_a, 2), "notional_b": round(not_b, 2),
                    "z_entrada": round(zv, 2),
                    "fecha": str(dt.date.today()),
                })
                guarda_posiciones(posiciones)
                st.success("Posicion guardada. Mirala en la pestana Monitor.")

# ==================================================================
# PESTANA 3 - MONITOR
# ==================================================================
with tab_monitor:
    st.subheader("Posiciones abiertas")

    z_cierre = st.slider("z de cierre (recoger beneficio)", 0.0, 1.5, 0.5, 0.1)
    z_stop = st.slider("z de stop (cortar perdidas)", 2.5, 5.0, 3.5, 0.1)

    posiciones = carga_posiciones()

    # Anadir posicion manualmente
    with st.expander("Anadir posicion manualmente"):
        m1, m2, m3 = st.columns(3)
        with m1:
            ma = st.text_input("Activo A", key="mon_a").strip().upper()
            ea = st.number_input("Precio entrada A", min_value=0.0, value=0.0, format="%.6f", key="mon_ea")
            na = st.number_input("Dolares en A", min_value=0.0, value=0.0, key="mon_na")
        with m2:
            mb = st.text_input("Activo B", key="mon_b").strip().upper()
            eb = st.number_input("Precio entrada B", min_value=0.0, value=0.0, format="%.6f", key="mon_eb")
            nb = st.number_input("Dolares en B", min_value=0.0, value=0.0, key="mon_nb")
        with m3:
            dira = st.selectbox("Direccion A", ["CORTO", "LARGO"], key="mon_dira")
            dirb = "LARGO" if dira == "CORTO" else "CORTO"
            st.write(f"Direccion B: **{dirb}**")
        if st.button("Guardar posicion"):
            if ma and mb and ea > 0 and eb > 0:
                posiciones.append({
                    "par": f"{ma}/{mb}", "A": ma, "B": mb, "dir_a": dira, "dir_b": dirb,
                    "entrada_a": ea, "entrada_b": eb, "notional_a": na, "notional_b": nb,
                    "z_entrada": None, "fecha": str(dt.date.today()),
                })
                guarda_posiciones(posiciones)
                st.success("Guardada.")
                st.rerun()
            else:
                st.error("Rellena ambos activos y sus precios de entrada.")

    if not posiciones:
        st.info("No hay posiciones guardadas. Anade una arriba o desde la pestana Dimensionamiento.")
    else:
        for i, pos in enumerate(posiciones):
            activos = {pos["A"]: f"{pos['A']}-USD", pos["B"]: f"{pos['B']}-USD"}
            df, _ = descarga_precios(activos, 60)
            st.markdown(f"#### {pos['par']}  ({pos['dir_a']} {pos['A']} / {pos['dir_b']} {pos['B']})")

            if df.empty or pos["A"] not in df.columns or pos["B"] not in df.columns:
                st.warning("No se pudieron traer precios actuales de este par.")
            else:
                pA, pB = df[pos["A"]].iloc[-1], df[pos["B"]].iloc[-1]
                ratio = df[pos["A"]] / df[pos["B"]]
                zv = z_score(ratio).iloc[-1]

                # P&L teorico
                if pos["dir_a"] == "CORTO":
                    pnl_a = pos["notional_a"] * (pos["entrada_a"] - pA) / pos["entrada_a"]
                else:
                    pnl_a = pos["notional_a"] * (pA - pos["entrada_a"]) / pos["entrada_a"]
                if pos["dir_b"] == "CORTO":
                    pnl_b = pos["notional_b"] * (pos["entrada_b"] - pB) / pos["entrada_b"]
                else:
                    pnl_b = pos["notional_b"] * (pB - pos["entrada_b"]) / pos["entrada_b"]
                pnl = pnl_a + pnl_b

                c1, c2, c3 = st.columns(3)
                c1.metric("z actual", f"{zv:+.2f}", help=f"Entrada: {pos.get('z_entrada')}")
                c2.metric("P&L teorico", f"${pnl:+.2f}")
                # Señal
                if abs(zv) <= z_cierre:
                    senal = "CERRAR (revertido)"
                elif zv >= z_stop or zv <= -z_stop:
                    senal = "STOP (cortar)"
                else:
                    senal = "MANTENER"
                c3.metric("Senal", senal)

                if senal.startswith("CERRAR"):
                    st.success("El spread ha revertido. Cierra ambas patas en tu broker.")
                elif senal.startswith("STOP"):
                    st.error("El spread se ha estirado en tu contra. Cierra para cortar perdidas.")

                st.caption(
                    f"P&L teorico sin funding ni comisiones. Cifra real: la de tu broker. "
                    f"Precios ahora: {pos['A']} {pA:.4f} / {pos['B']} {pB:.4f}"
                )

            if st.button(f"Eliminar {pos['par']}", key=f"del_{i}"):
                posiciones.pop(i)
                guarda_posiciones(posiciones)
                st.rerun()
            st.divider()
