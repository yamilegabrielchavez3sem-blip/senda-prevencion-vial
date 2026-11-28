import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.neighbors import BallTree

st.set_page_config(page_title="SENDA - Corredor Conurbado Norte", layout="wide")

st.title("(SENDA) Sistema de Evaluación y Notificación para la Detección Anticipada de grietas")
st.subheader("Corredor Conurbado Norte")
st.markdown("Plataforma preventiva para detectar zonas críticas antes de temporada de lluvias y coordinar cuadrillas entre **CDMX, EdoMéx y Federación**.")

@st.cache_data
def cargar_datos_auditados():
    df = pd.read_csv("BASE_PLATAFORMA_SENDA_2025_AUDITADA.csv")
    df['nombre_vialidad'] = df['nombre_vialidad'].fillna('Troncal 57D / Sin Nombre').replace({'N/A': 'Troncal 57D'})
    
    condiciones_resp = [
        df['jurisdiccion'].astype(str).str.upper().str.contains('FEDERAL'),
        df['MUN_KEY'].astype(str).str.upper() == 'AZCAPOTZALCO'
    ]
    df['autoridad_responsable'] = np.select(
        condiciones_resp,
        ['CAPUFE / SICT (Federal)', 'SOBSE / Alcaldía Azcapotzalco (CDMX)'],
        default='Junta de Caminos EdoMéx (JCEM)'
    )
    return df

try:
    df_base = cargar_datos_auditados()
except FileNotFoundError:
    st.error("No se encontró el archivo 'BASE_PLATAFORMA_SENDA_2025_AUDITADA.csv' en la misma carpeta que este script.")
    st.stop()

tab1, tab2, tab3 = st.tabs([
    "1. Reportes ciudadanos",
    "2. Semáforo preventivo y mapa de riesgo",
    "3. Priorización, cuadrillas y simulación de impacto"
])

with tab1:
    st.header("Reportes ciudadanos")
    st.info(
        "**Lógica de Estructura de Datos:** Los reportes entran simultáneamente desde **Waze for Cities**, "
        "**Locatel / SUAC (CDMX)** y **Canales EdoMéx**."
    )
    
    col_sim1, col_sim2 = st.columns([1, 1.5])
    with col_sim1:
        st.subheader("Simulador de flujo de entrada")
        n_reportes = st.slider("Cantidad de reportes entrantes en el turno:", 50, 500, 180)
        radio_dup = st.slider("Radio de deduplicación espacial (metros):", 15, 100, 50)
        
        rng = np.random.default_rng(42)
        muestra_puntos = df_base.sample(n=min(50, len(df_base)), random_state=42)
        indices_base = rng.choice(len(muestra_puntos), size=n_reportes, replace=True)
        lats = muestra_puntos['latitud'].values[indices_base] + rng.normal(0, 0.0003, n_reportes)
        lons = muestra_puntos['longitud'].values[indices_base] + rng.normal(0, 0.0003, n_reportes)
        canales = rng.choice(['Waze for Cities', 'Locatel / SUAC CDMX', 'Atención Ciudadana EdoMéx'], size=n_reportes, p=[0.5, 0.25, 0.25])
        
        df_entrantes = pd.DataFrame({
            'id_ticket': [f"RPT-{1000+i}" for i in range(n_reportes)],
            'canal_origen': canales,
            'latitud': lats,
            'longitud': lons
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
                    'canales_detectados': ", ".join(sorted(set(df_entrantes.loc[grupo, 'canal_origen'])))
                })
        df_unicos = pd.DataFrame(eventos_unicos)
        
        st.metric("Reportes brutos recibidos", f"{n_reportes}")
        st.metric("Eventos únicos consolidados", f"{len(df_unicos)}", delta=f"-{n_reportes - len(df_unicos)} duplicados filtrados")

    with col_sim2:
        st.subheader("Registro consolidado de eventos únicos (Base estadística)")
        st.dataframe(df_unicos, use_container_width=True, height=350)

with tab2:
    st.header("Detección preventiva de grietas y semáforo de colapso")
    st.markdown("Identificación de tramos de 100 m donde una grieta tiene mayor probabilidad de derivar en bache ante la temporada de lluvias.")
    
    col_ctrl1, col_ctrl2, col_ctrl3 = st.columns(3)
    with col_ctrl1:
        mun_filtro = st.selectbox("Filtrar por Municipio / Alcaldía:", ["TODOS"] + sorted(df_base['MUN_KEY'].unique().tolist()))
    with col_ctrl2:
        escenario_lluvia = st.slider("Factor de intensidad de lluvia pronosticada (72h):", 0.5, 2.0, 1.0, 0.1)
    with col_ctrl3:
        solo_con_grieta = st.checkbox("Mostrar solo tramos con historial de falla (bache_previo = 1)", value=False)
        
    df_mapa = df_base.copy()
    df_mapa['riesgo_escenario'] = df_mapa['riesgo_ponderado_red'] * escenario_lluvia
    
    q50, q80, q92 = np.quantile(df_base['riesgo_ponderado_red'], [0.50, 0.80, 0.92])
    df_mapa['SEMAFORO_ALERTA'] = np.select(
        [
            df_mapa['riesgo_escenario'] >= q92,
            df_mapa['riesgo_escenario'] >= q80,
            df_mapa['riesgo_escenario'] >= q50
        ],
        ['4_Critico', '3_Alto', '2_Moderado'],
        default='1_Bajo'
    )
    
    if mun_filtro != "TODOS":
        df_mapa = df_mapa[df_mapa['MUN_KEY'] == mun_filtro]
    if solo_con_grieta:
        df_mapa = df_mapa[df_mapa['bache_previo'] == 1]
        
    df_mapa = df_mapa.sort_values('riesgo_escenario', ascending=True)
        
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Tramos evaluados (100 m)", f"{len(df_mapa):,}")
    k2.metric("Riesgo Crítico", f"{(df_mapa['SEMAFORO_ALERTA'] == '4_Critico').sum():,}")
    k3.metric("Riesgo Alto", f"{(df_mapa['SEMAFORO_ALERTA'] == '3_Alto').sum():,}")
    k4.metric("Con falla previa (3.9x riesgo)", f"{(df_mapa['bache_previo'] == 1).sum():,}")
    
    fig_mapa = px.scatter_mapbox(
        df_mapa,
        lat="latitud",
        lon="longitud",
        color="SEMAFORO_ALERTA",
        size="longitud_m",
        size_max=11,
        color_discrete_map={
            '1_Bajo': '#2ecc71',
            '2_Moderado': '#f1c40f',
            '3_Alto': '#e67e22',
            '4_Critico': '#e74c3c'
        },
        category_orders={"SEMAFORO_ALERTA": ['4_Critico', '3_Alto', '2_Moderado', '1_Bajo']},
        hover_name="nombre_vialidad",
        hover_data={
            "id_tramo": True,
            "MUN_KEY": True,
            "zona_geotecnica": True,
            "longitud_m": ":.0f",
            "bache_previo": True,
            "riesgo_relativo": ":.2f",
            "latitud": False,
            "longitud": False
        },
        zoom=10.2,
        height=560,
        mapbox_style="carto-positron"
    )
    fig_mapa.update_layout(margin={"r":0,"t":0,"l":0,"b":0})
    st.plotly_chart(fig_mapa, use_container_width=True)

with tab3:
    st.header("Plan de acción preventiva y simulación de reducción de riesgo")
    
    df_prio = df_base.copy()
    df_prio['indice_prioridad'] = df_prio['riesgo_ponderado_red'] * (1 + df_prio['E_norm'])
    df_prio = df_prio.sort_values('indice_prioridad', ascending=False)
    
    col_p1, col_p2 = st.columns([1, 1.5])
    with col_p1:
        st.subheader("Configuración de cuadrillas")
        num_cuadrillas = st.slider("Cuadrillas preventivas disponibles (Pre-lluvias):", 1, 15, 6)
        tramos_por_cuadrilla = st.number_input("Tramos de 100 m sellados por cuadrilla/mes:", 10, 100, 45)
        
        capacidad_total = num_cuadrillas * tramos_por_cuadrilla
        km_atendidos = df_prio.head(capacidad_total)['longitud_m'].sum() / 1000.0
        st.success(f"Capacidad operativa: **{capacidad_total:,} tramos** ({km_atendidos:.1f} km) sellados antes de temporada de lluvias.")
        
        df_sim = df_prio.copy().reset_index(drop=True)
        df_sim['intervenido'] = df_sim.index < capacidad_total
        
        df_sim['riesgo_post_intervencion'] = np.where(
            df_sim['intervenido'] & (df_sim['bache_previo'] == 1),
            df_sim['riesgo_relativo'] / 3.92,
            np.where(df_sim['intervenido'], df_sim['riesgo_relativo'] * 0.45, df_sim['riesgo_relativo'])
        )
        
        criticos_interv = df_sim[df_sim['intervenido']]
        reduccion_pct = (1 - criticos_interv['riesgo_post_intervencion'].mean() / criticos_interv['riesgo_relativo'].mean()) * 100
        st.metric("Reducción de riesgo en zona intervenida", f"-{reduccion_pct:.1f}%", delta="Estabilidad estructural lograda")

    with col_p2:
        st.subheader("Impacto de la intervención temprana (Antes vs. Después)")
        top_25 = df_sim.head(25).iloc[::-1]
        
        fig_comp = go.Figure()
        for _, row in top_25.iterrows():
            fig_comp.add_trace(go.Scatter(
                x=[row['riesgo_post_intervencion'], row['riesgo_relativo']],
                y=[row['id_tramo'], row['id_tramo']],
                mode='lines',
                line=dict(color='#95a5a6', width=2),
                showlegend=False,
                hoverinfo='skip'
            ))
            
        fig_comp.add_trace(go.Scatter(
            x=top_25['riesgo_relativo'],
            y=top_25['id_tramo'],
            mode='markers',
            name='Sin intervención (Riesgo actual)',
            marker=dict(color='#e74c3c', size=10)
        ))
        
        fig_comp.add_trace(go.Scatter(
            x=top_25['riesgo_post_intervencion'],
            y=top_25['id_tramo'],
            mode='markers',
            name='Con sellado preventivo de grietas',
            marker=dict(color='#2ecc71', size=10)
        ))
        
        fig_comp.update_layout(
            xaxis_title="Índice de Riesgo Relativo (veces sobre el promedio del corredor)",
            yaxis_title="Top 25 Tramos Prioritarios",
            height=380,
            margin=dict(l=20, r=20, t=30, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_comp, use_container_width=True)

    st.subheader("Orden de trabajo y despacho por autoridad responsable")
    cols_pantalla = [
        'id_tramo', 'nombre_vialidad', 'MUN_KEY', 'autoridad_responsable',
        'zona_geotecnica', 'longitud_m', 'bache_previo', 'NIVEL_RIESGO'
    ]
    st.dataframe(df_sim[cols_pantalla].head(capacidad_total), use_container_width=True, height=300)
    
    cols_descarga = cols_pantalla + ['riesgo_relativo', 'riesgo_post_intervencion', 'intervenido']
    csv_orden = df_sim[df_sim['intervenido']][cols_descarga].to_csv(index=False).encode('utf-8')
    st.download_button(
        label="Descargar plan de cuadrillas y oficio técnico por autoridad (CSV)",
        data=csv_orden,
        file_name="PLAN_PREVENTIVO_CUADRILLAS_SENDA.csv",
        mime="text/csv"
    )
