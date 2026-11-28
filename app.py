import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.neighbors import BallTree
import folium
from streamlit_folium import st_folium

st.set_page_config(page_title="SENDA - Prevención Vial Corredor Norte",
                   layout="wide", page_icon="🛣️")

st.title("🛣️ SENDA: Sistema Preventivo de Mantenimiento Vial (Corredor 57D)")
st.markdown("Plataforma de inteligencia geoespacial para transición de bacheo "
            "reactivo a **sellado preventivo de grietas**.")


@st.cache_data
def cargar_datos_reales():
    df = pd.read_csv("DEFINITIVO_10_VIALIDADES_2021_2025.csv")
    df_2025 = df[df['anio'] == 2025].copy()

    df_2025['nombre_vialidad'] = (
        df_2025['nombre_vialidad']
        .fillna('Troncal 57D / Sin Nombre')
        .replace({'N/A': 'Troncal 57D'})
    )

    condiciones_resp = [
        df_2025['jurisdiccion'].astype(str).str.upper().str.contains('FEDERAL'),
        df_2025['MUN_KEY'].astype(str).str.upper() == 'AZCAPOTZALCO',
    ]
    df_2025['autoridad_responsable'] = np.select(
        condiciones_resp,
        ['CAPUFE / SICT (Federal)', 'SOBSE / Alcaldía Azcapotzalco (CDMX)'],
        default='Junta de Caminos EdoMéx (JCEM)',
    )
    return df_2025


try:
    df_base = cargar_datos_reales()
except FileNotFoundError:
    st.error("⚠️ No se encontró 'DEFINITIVO_10_VIALIDADES_2021_2025.csv' en la carpeta actual.")
    st.stop()

tab1, tab2, tab3 = st.tabs([
    "1️⃣ Ingesta y Deduplicación (Estructuras de Datos)",
    "2️⃣ Semáforo Preventivo y Mapa de Riesgo",
    "3️⃣ Priorización, Cuadrillas y Simulación de Impacto",
])

# ---------------------------------------------------------------- TAB 1
with tab1:
    st.header("Etapa 1: Fusión y Deduplicación de Reportes Ciudadanos")
    st.info(
        "**Lógica de Estructura de Datos:** Los reportes entran simultáneamente "
        "desde **Waze for Cities**, **Locatel / SUAC (CDMX)** "
        "y **Canales EdoMéx**. Usamos un **Árbol Métrico (BallTree Haversine)** "
        "que agrupa reportes a menos de **50 metros** como un evento único."
    )

    col_sim1, col_sim2 = st.columns([1, 1.5])
    with col_sim1:
        st.subheader("Simulador de Flujo de Entrada")
        n_reportes = st.slider("Cantidad de reportes entrantes en el turno:", 50, 500, 180)
        radio_dup = st.slider("Radio de deduplicación espacial (metros):", 15, 100, 50)

        rng = np.random.default_rng(42)
        muestra_puntos = df_base.sample(n=min(50, len(df_base)), random_state=42)
        indices_base = rng.choice(len(muestra_puntos), size=n_reportes, replace=True)
        lats = muestra_puntos['latitud'].values[indices_base] + rng.normal(0, 0.0003, n_reportes)
        lons = muestra_puntos['longitud'].values[indices_base] + rng.normal(0, 0.0003, n_reportes)
        canales = rng.choice(
            ['Waze for Cities', 'Locatel / SUAC CDMX', 'Atención Ciudadana EdoMéx'],
            size=n_reportes, p=[0.5, 0.25, 0.25],
        )

        df_entrantes = pd.DataFrame({
            'id_ticket': [f"RPT-{1000+i}" for i in range(n_reportes)],
            'canal_origen': canales,
            'latitud': lats,
            'longitud': lons,
        })

        coords_rad = np.radians(df_entrantes[['latitud', 'longitud']].values)
        tree = BallTree(coords_rad, metric='haversine')
        vecinos = tree.query_radius(coords_rad, r=(radio_dup / 6371000.0))

        visitados = set()
        eventos_unicos = []
        for i in range(len(df_entrantes)):
            if i not in visitados:
                grupo = vecinos[i]
                visitados.update(grupo)
                eventos_unicos.append({
                    'id_evento_unico': f"EVT-{len(eventos_unicos)+1:03d}",
                    'latitud': round(df_entrantes.loc[i, 'latitud'], 5),
                    'longitud': round(df_entrantes.loc[i, 'longitud'], 5),
                    'reportes_fusionados': len(grupo),
                    'canales_detectados': ", ".join(sorted(set(df_entrantes.loc[grupo, 'canal_origen']))),
                })
        df_unicos = pd.DataFrame(eventos_unicos)

        st.metric("Reportes Brutos Recibidos", f"{n_reportes}")
        st.metric("Eventos Únicos Consolidados", f"{len(df_unicos)}",
                  delta=f"-{n_reportes - len(df_unicos)} duplicados filtrados")

    with col_sim2:
        st.subheader("Registro Consolidado de Eventos Únicos (Base Estadística)")
        st.dataframe(df_unicos, use_container_width=True, height=350)

# ---------------------------------------------------------------- TAB 2
with tab2:
    st.header("Etapa 2: Detección Preventiva de Grietas y Semáforo de Colapso")
    col_ctrl1, col_ctrl2, col_ctrl3 = st.columns(3)
    with col_ctrl1:
        mun_filtro = st.selectbox(
            "Filtrar por Municipio / Alcaldía:",
            ["TODOS"] + sorted(df_base['MUN_KEY'].unique().tolist()),
        )
    with col_ctrl2:
        escenario_lluvia = st.slider("Factor de Intensidad de Lluvia Pronosticada (H_norm):",
                                     0.1, 1.5, 1.0, 0.1)
    with col_ctrl3:
        solo_con_grieta = st.checkbox("Mostrar solo tramos con historial de falla (bache_previo = 1)",
                                      value=False)

    df_mapa = df_base.copy()
    if mun_filtro != "TODOS":
        df_mapa = df_mapa[df_mapa['MUN_KEY'] == mun_filtro]
    if solo_con_grieta:
        df_mapa = df_mapa[df_mapa['bache_previo'] == 1]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Tramos Evaluados (100 m)", f"{len(df_mapa):,}")
    k2.metric("Tramos Riesgo Crítico", f"{(df_mapa['NIVEL_RIESGO'] == '4_Critico').sum():,}")
    k3.metric("Con Falla Previa (OR = 3.92x)", f"{(df_mapa['bache_previo'] == 1).sum():,}")
    k4.metric("Riesgo Relativo Máximo", f"{df_mapa['riesgo_relativo'].max():.1f}x")

    colores = {'1_Bajo': '#2ecc71', '2_Moderado': '#f1c40f',
               '3_Alto': '#e67e22', '4_Critico': '#e74c3c'}
    st.markdown("🟢 Bajo  🟡 Moderado  🟠 Alto  🔴 Crítico")

    if df_mapa.empty:
        st.warning("No hay tramos con esos filtros.")
    else:
        MAX_PUNTOS = 2000
        if len(df_mapa) > MAX_PUNTOS:
            df_plot = df_mapa.nlargest(MAX_PUNTOS, 'riesgo_relativo')
            st.caption(f"Se muestran los {MAX_PUNTOS:,} tramos de mayor riesgo "
                       f"(de {len(df_mapa):,}) para que el mapa cargue rápido.")
        else:
            df_plot = df_mapa

        mapa = folium.Map(
            location=[df_plot['latitud'].mean(), df_plot['longitud'].mean()],
            zoom_start=11, tiles="CartoDB positron",
        )
        for r in df_plot.itertuples():
            folium.CircleMarker(
                location=[r.latitud, r.longitud], radius=4,
                color=colores.get(r.NIVEL_RIESGO, '#999999'),
                fill=True, fill_opacity=0.8, weight=1,
                tooltip=(f"{r.nombre_vialidad} | {r.id_tramo} | {r.MUN_KEY} | "
                         f"riesgo {r.riesgo_relativo:.2f}"),
            ).add_to(mapa)
        st_folium(mapa, height=550, use_container_width=True, returned_objects=[])

# ---------------------------------------------------------------- TAB 3
with tab3:
    st.header("Etapa 3: Plan de Acción Preventiva y Simulación de Reducción de Riesgo")
    df_prio = df_base.copy()
    df_prio['indice_prioridad'] = df_prio['riesgo_relativo'] * (1 + df_prio['E_norm'])
    df_prio = df_prio.sort_values('indice_prioridad', ascending=False)

    col_p1, col_p2 = st.columns([1, 1.5])
    with col_p1:
        st.subheader("Configuración de Cuadrillas")
        num_cuadrillas = st.slider("Cuadrillas preventivas disponibles (Pre-lluvias):", 1, 15, 5)
        tramos_por_cuadrilla = st.number_input("Tramos de 100 m sellados por cuadrilla/mes:", 10, 100, 40)
        capacidad_total = num_cuadrillas * tramos_por_cuadrilla
        st.success(f"Capacidad operativa: **{capacidad_total:,} tramos** "
                   f"({capacidad_total*0.1:,.1f} km) sellados antes de lluvias.")

        df_sim = df_prio.copy().reset_index(drop=True)
        df_sim['intervenido'] = df_sim.index < capacidad_total
        df_sim['riesgo_post_intervencion'] = np.where(
            df_sim['intervenido'] & (df_sim['bache_previo'] == 1),
            df_sim['riesgo_relativo'] / 3.9186,
            np.where(df_sim['intervenido'], df_sim['riesgo_relativo'] * 0.55,
                     df_sim['riesgo_relativo']),
        )
        reduccion_pct = (1 - df_sim['riesgo_post_intervencion'].mean()
                         / df_sim['riesgo_relativo'].mean()) * 100
        st.metric("Reducción Global de Riesgo en el Corredor", f"-{reduccion_pct:,.1f}%",
                  delta="Estabilidad estructural lograda")

    with col_p2:
        st.subheader("Impacto de la Intervención Temprana (Antes vs. Después)")
        top_50 = df_sim.head(50)
        fig_comp = go.Figure()
        fig_comp.add_trace(go.Bar(x=top_50['id_tramo'], y=top_50['riesgo_relativo'],
                                  name='Sin Intervención (Riesgo Actual)', marker_color='#e74c3c'))
        fig_comp.add_trace(go.Bar(x=top_50['id_tramo'], y=top_50['riesgo_post_intervencion'],
                                  name='Con Sellado Preventivo de Grietas', marker_color='#2ecc71'))
        fig_comp.update_layout(barmode='overlay', xaxis_title="Top 50 Tramos Prioritarios",
                               yaxis_title="Riesgo Relativo", height=340,
                               margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig_comp, use_container_width=True)

    st.subheader("📋 Orden de Trabajo y Despacho por Autoridad Responsable")
    cols_reporte = ['id_tramo', 'nombre_vialidad', 'MUN_KEY', 'autoridad_responsable',
                    'zona_geotecnica', 'bache_previo', 'riesgo_relativo',
                    'NIVEL_RIESGO', 'intervenido']
    st.dataframe(df_sim[cols_reporte].head(capacidad_total), use_container_width=True, height=300)

    csv_orden = df_sim[df_sim['intervenido']][cols_reporte].to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Descargar Plan de Cuadrillas y Oficio Técnico por Autoridad (CSV)",
        data=csv_orden,
        file_name="PLAN_PREVENTIVO_CUADRILLAS_SENDA.csv",
        mime="text/csv",
    )
