import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

# Configuración general de la página
st.set_page_config(
    page_title="Simulador de Geología Planetaria y Riesgo NEO",
    page_icon="🪐",
    layout="wide"
)

# Constantes físicas y astronómicas de referencia
G = 6.6743e-11
AU = 1.495978707e11
M_SOL_REF = 1.9884e30
MU_SOL = G * M_SOL_REF

CUERPOS = {
    "Tierra": {
        "a_au": 1.00000,
        "e": 0.01671,
        "T_yr": 1.0000,
        "densidad_gcm3": 5.52,
        "estructura": "Núcleo interno sólido + núcleo externo líquido (Fe-Ni) + manto convectivo de silicatos + corteza rígida.",
        "dinamo": "Activo y dipolar fuerte (convección térmica/composicional + rotación).",
        "tectonica": "Tectónica de placas activa (subducción, dorsales y disipación eficiente de calor interno).",
        "nota_geologica": "Único cuerpo conocido con tectónica de placas activa y agua líquida superficial estable."
    },
    "Marte": {
        "a_au": 1.52368,
        "e": 0.09340,
        "T_yr": 1.8808,
        "densidad_gcm3": 3.93,
        "estructura": "Núcleo rico en Fe-Ni-S (parcialmente fundido/sólido) + manto grueso + corteza estática.",
        "dinamo": "Inactivo globalmente hoy; anomalías magnéticas remanentes en corteza antigua (etapa Noeica).",
        "tectonica": "Régimen de tapa estancada (stagnant-lid) con vulcanismo estacionario de gran escala (Tharsis / Olympus Mons).",
        "nota_geologica": "Enfriamiento interno más rápido por menor relación superficie/volumen; plumas mantélicas fijas."
    },
    "Mercurio": {
        "a_au": 0.38710,
        "e": 0.20560,
        "T_yr": 0.2408,
        "densidad_gcm3": 5.43,
        "estructura": "Núcleo metálico gigante (~70% del radio, ~85% de la masa) + manto y corteza silicatados delgados.",
        "dinamo": "Débil (~1% del terrestre); núcleo externo parcialmente líquido estabilizado con elementos ligeros (ej. azufre).",
        "tectonica": "Tapa estancada con contracción global histórica (escarpes lobulados).",
        "nota_geologica": "Posible despojo parcial de manto por impactos gigantescos tempranos o acreción selectiva cerca del protosol."
    },
    "Venus": {
        "a_au": 0.72330,
        "e": 0.00680,
        "T_yr": 0.6152,
        "densidad_gcm3": 5.24,
        "estructura": "Núcleo metálico (parcialmente líquido) + manto rocoso denso + corteza basáltica.",
        "dinamo": "Ausente o extremadamente débil (rotación retrógrada muy lenta: ~243 días terrestres).",
        "tectonica": "Tapa estancada con vulcanismo episódico y renovación superficial global.",
        "nota_geologica": "Efecto invernadero desbocado (CO2 denso, ~92 atm en superficie) y baja fuerza de Coriolis por rotación lenta."
    },
    "Cometa Halley (Alta excentricidad)": {
        "a_au": 17.83000,
        "e": 0.97000,
        "T_yr": 75.3000,
        "densidad_gcm3": 0.60,
        "estructura": "Núcleo poroso de hielos volátiles (H2O, CO, CO2, CH4, NH3) y polvo silicatado/orgánico primordial.",
        "dinamo": "No aplica (cuerpo menor sin diferenciación metálica convectiva tipo dínamo).",
        "tectonica": "Sublimación y desgasificación intensa cerca del perihelio (~0.53–0.59 AU) por gradiente térmico solar.",
        "nota_geologica": "Fósil volátil de regiones exteriores; su velocidad en perihelio supera ~65 veces la del afelio."
    }
}

PLANETAS_8 = pd.DataFrame({
    "Planeta": ["Mercurio", "Venus", "Tierra", "Marte", "Júpiter", "Saturno", "Urano", "Neptuno"],
    "a_AU": [0.3871, 0.7233, 1.0000, 1.5237, 5.2044, 9.5826, 19.2010, 30.0470],
    "T_anos": [0.2408, 0.6152, 1.0000, 1.8808, 11.8620, 29.4570, 84.0110, 164.7900]
})
PLANETAS_8["a_m"] = PLANETAS_8["a_AU"] * AU
PLANETAS_8["T_s"] = PLANETAS_8["T_anos"] * 365.25 * 86400.0
PLANETAS_8["a3_m3"] = PLANETAS_8["a_m"] ** 3
PLANETAS_8["T2_s2"] = PLANETAS_8["T_s"] ** 2
PLANETAS_8["K_s2_m3"] = PLANETAS_8["T2_s2"] / PLANETAS_8["a3_m3"]

def calcular_parametros_orbitales(a_au: float, e: float, mu: float = MU_SOL):
    a_m = a_au * AU
    rp_au = a_au * (1.0 - e)
    ra_au = a_au * (1.0 + e)
    rp_m = rp_au * AU
    ra_m = ra_au * AU
    vp_ms = np.sqrt(mu * (2.0 / rp_m - 1.0 / a_m))
    va_ms = np.sqrt(mu * (2.0 / ra_m - 1.0 / a_m))
    hp = rp_m * vp_ms
    ha = ra_m * va_ms
    err_rel_h = abs(hp - ha) / hp * 100.0 if hp != 0 else 0.0
    T_yr = np.sqrt((4 * np.pi**2 / (G * M_SOL_REF)) * (a_m**3)) / (365.25 * 86400.0)
    return {
        "a_m": a_m, "rp_au": rp_au, "ra_au": ra_au,
        "rp_m": rp_m, "ra_m": ra_m,
        "vp_kms": vp_ms / 1000.0, "va_kms": va_ms / 1000.0,
        "hp": hp, "ha": ha, "err_rel_h": err_rel_h,
        "T_yr": T_yr
    }

def graficar_orbita(a_au: float, e: float, nombre: str):
    theta = np.linspace(0, 2 * np.pi, 1000)
    r_au = (a_au * (1 - e**2)) / (1 + e * np.cos(theta))
    x_au = r_au * np.cos(theta)
    y_au = r_au * np.sin(theta)
    rp_au = a_au * (1 - e)
    ra_au = a_au * (1 + e)
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.plot(x_au, y_au, label=f"Órbita: {nombre} (e={e:.4f})", linewidth=2.2)
    ax.scatter([0], [0], color="gold", s=220, edgecolors="orange", zorder=5, label="Sol (Foco)")
    ax.scatter([rp_au], [0], color="crimson", s=60, zorder=6, label=f"Perihelio ({rp_au:.3f} AU)")
    ax.scatter([-ra_au], [0], color="royalblue", s=60, zorder=6, label=f"Afelio ({ra_au:.3f} AU)")
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.6)
    ax.axvline(0, color="gray", linestyle="--", linewidth=0.6)
    ax.set_xlabel("Distancia X [AU]")
    ax.set_ylabel("Distancia Y [AU]")
    ax.set_title(f"Geometría Orbital Kepleriana — {nombre}")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8.5)
    plt.tight_layout()
    return fig

st.title("🪐 Simulador Interactivo: Mecánica Orbital, Geofísica Planetaria y Riesgo NEO")
st.caption("Producto de Etapa 3 — Asignatura: Introducción a Fluidos y Termodinámica | Ingeniería Geológica (UNSA)")

tabs = st.tabs([
    "1. Órbitas y Momento Angular (1.ª y 2.ª Ley)",
    "2. 3.ª Ley de Kepler y Masa Solar",
    "3. Termodinámica y Geofísica Interna",
    "4. Riesgo de Impacto NEO y Cráteres"
])

with tabs[0]:
    st.subheader("Modelamiento Elíptico y Conservación del Momento Angular")
    col_ctrl, col_viz = st.columns([1, 1.4])
    with col_ctrl:
        cuerpo_sel = st.selectbox("Selecciona un cuerpo de referencia:", list(CUERPOS.keys()), index=1)
        datos_c = CUERPOS[cuerpo_sel]
        modo_custom = st.checkbox("Personalizar parámetros (a y e)", value=False)
        if modo_custom:
            a_val = st.number_input("Semieje mayor a [AU]", min_value=0.1, max_value=50.0, value=float(datos_c["a_au"]), step=0.05)
            e_val = st.slider("Excentricidad e", min_value=0.0, max_value=0.98, value=float(min(datos_c["e"], 0.98)), step=0.005)
            etiqueta = f"{cuerpo_sel} (Personalizado)"
        else:
            a_val = float(datos_c["a_au"])
            e_val = float(datos_c["e"])
            etiqueta = cuerpo_sel
        res = calcular_parametros_orbitales(a_val, e_val)
        st.markdown("### Resultados Cuantitativos")
        m1, m2 = st.columns(2)
        m1.metric("Perihelio (Rp)", f"{res["rp_au"]:.4f} AU", f"{res["rp_m"]:.3e} m")
        m2.metric("Afelio (Ra)", f"{res["ra_au"]:.4f} AU", f"{res["ra_m"]:.3e} m")
        m3, m4 = st.columns(2)
        m3.metric("Vel. en Perihelio (vp)", f"{res["vp_kms"]:.2f} km/s")
        m4.metric("Vel. en Afelio (va)", f"{res["va_kms"]:.2f} km/s")
        variacion_vel = ((res["vp_kms"] - res["va_kms"]) / res["vp_kms"] * 100.0) if res["vp_kms"] > 0 else 0.0
        st.info(
            f"**Conservación del momento angular ($h = r \cdot v$):**\n" 
            f"- $h_p = {res["hp"]:.4e}\text{{ m}}^2/\text{{s}}$ | $h_a = {res["ha"]:.4e}\text{{ m}}^2/\text{{s}}$\n" 
            f"- Error relativo numérico: **{res["err_rel_h"]:.4f}%**\n" 
            f"- Reducción de velocidad del perihelio al afelio: **{variacion_vel:.1f}%**"
        )
    with col_viz:
        fig_orb = graficar_orbita(a_val, e_val, etiqueta)
        st.pyplot(fig_orb)

with tabs[1]:
    st.subheader("Comprobación Empírica de la 3.ª Ley y Determinación de la Masa Solar")
    x_reg = PLANETAS_8["a3_m3"].values
    y_reg = PLANETAS_8["T2_s2"].values
    pendiente_K, intercepto = np.polyfit(x_reg, y_reg, 1)
    y_pred = pendiente_K * x_reg + intercepto
    r2 = 1.0 - (np.sum((y_reg - y_pred) ** 2) / np.sum((y_reg - np.mean(y_reg)) ** 2))
    m_sol_exp = (4.0 * np.pi**2) / (G * pendiente_K)
    error_msol = abs(m_sol_exp - M_SOL_REF) / M_SOL_REF * 100.0
    c1, c2, c3 = st.columns(3)
    c1.metric("Constante K ajustada", f"{pendiente_K:.3e} s²/m³", f"R² = {r2:.5f}")
    c2.metric("Masa Solar calculada", f"{m_sol_exp:.3e} kg", f"Error: {error_msol:.2f}%")
    c3.metric("Masa Solar NASA JPL", f"{M_SOL_REF:.4e} kg", "Valor de referencia")
    col_t, col_g = st.columns([1.2, 1])
    with col_t:
        st.dataframe(
            PLANETAS_8[["Planeta", "a_AU", "T_anos", "a3_m3", "T2_s2", "K_s2_m3"]].style.format({
                "a_AU": "{:.4f}",
                "T_anos": "{:.4f}",
                "a3_m3": "{:.3e}",
                "T2_s2": "{:.3e}",
                "K_s2_m3": "{:.3e}"
            }),
            use_container_width=True
        )
    with col_g:
        fig_k, ax_k = plt.subplots(figsize=(6, 4.5))
        ax_k.scatter(x_reg / 1e37, y_reg / 1e19, color="teal", s=70, label="Datos planetarios (NASA JPL)")
        ax_k.plot(x_reg / 1e37, y_pred / 1e19, color="darkorange", linewidth=2, label=f"Ajuste lineal (R²={r2:.5f})")
        ax_k.set_xlabel("Semieje mayor al cubo, a³ [×10³⁷ m³]")
        ax_k.set_ylabel("Periodo al cuadrado, T² [×10¹⁹ s²]")
        ax_k.set_title("Regresión Lineal: T² vs. a³")
        ax_k.grid(True, alpha=0.3)
        ax_k.legend()
        plt.tight_layout()
        st.pyplot(fig_k)

with tabs[2]:
    st.subheader("Estructura Interna, Convección y Dinamos en Cuerpos del Sistema Solar")
    cuerpo_geo = st.selectbox("Selecciona un cuerpo para analizar su geofísica:", list(CUERPOS.keys()), index=0, key="geo_sel")
    d_geo = CUERPOS[cuerpo_geo]
    col_a, col_b = st.columns(2)
    with col_a:
        st.metric("Densidad Media", f"{d_geo["densidad_gcm3"]:.2f} g/cm³")
        st.markdown("**Estructura Interna:**")
        st.write(d_geo["estructura"])
        st.markdown("**Dínamo y Campo Magnético (MHD):**")
        st.write(d_geo["dinamo"])
    with col_b:
        st.markdown("**Régimen Tectónico y Transferencia de Calor:**")
        st.write(d_geo["tectonica"])
        st.markdown("**Implicancia Geológica / Termodinámica:**")
        st.write(d_geo["nota_geologica"])
    st.divider()
    st.markdown("### Comparativa de Densidad Media entre Cuerpos Analizados")
    df_dens = pd.DataFrame({
        "Cuerpo": list(CUERPOS.keys()),
        "Densidad (g/cm³)": [v["densidad_gcm3"] for v in CUERPOS.values()]
    })
    fig_d, ax_d = plt.subplots(figsize=(8, 3.5))
    ax_d.barh(df_dens["Cuerpo"], df_dens["Densidad (g/cm³)"], color=["#2b8cbe", "#d95f0e", "#7570b3", "#e7298a", "#66a61e"])
    ax_d.set_xlabel("Densidad Media [g/cm³]")
    ax_d.invert_yaxis()
    ax_d.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig_d)

with tabs[3]:
    st.subheader("Cinemática de Asteroides NEO (Vis-Viva) y Estimación de Impacto")
    st.write("Evalúa la energía cinética de interceptación en la órbita terrestre ($r = 1.00\text{ AU}$) y la escala aproximada del cráter.")
    col_p1, col_p2 = st.columns(2)
    with col_p1:
        a_neo_au = st.slider("Semieje mayor del asteroide a [AU]", min_value=0.8, max_value=3.5, value=1.50, step=0.05)
        diam_m = st.number_input("Diámetro del asteroide [m]", min_value=5.0, max_value=2000.0, value=120.0, step=10.0)
        rho_imp = st.selectbox("Composición / Densidad del proyectil", [("Condrita rocosa (3000 kg/m³)", 3000.0), ("Núcleo metálico Fe-Ni (7800 kg/m³)", 7800.0)], format_func=lambda x: x[0])[1]
    with col_p2:
        angulo_deg = st.slider("Ángulo de impacto respecto a la horizontal [grados]", min_value=15, max_value=90, value=45, step=5)
        litologia_label, litologia_factor = st.selectbox(
            "Litología objetivo en corteza terrestre",
            [
                ("Roca cristalina / Granito / Basalto competente (1.00)", 1.00),
                ("Secuencia sedimentaria / Tobas / Suelos consolidados (1.15)", 1.15)
            ],
            format_func=lambda x: x[0]
        )
    r_tierra_m = 1.00 * AU
    a_neo_m = a_neo_au * AU
    termino = (2.0 / r_tierra_m) - (1.0 / a_neo_m)
    if termino > 0:
        v_helio_kms = np.sqrt(MU_SOL * termino) / 1000.0
        v_rel_kms = np.sqrt(v_helio_kms**2 + 29.785**2 - 2 * v_helio_kms * 29.785 * np.cos(np.radians(angulo_deg)))
        v_rel_ms = v_rel_kms * 1000.0
        volumen_m3 = (4.0 / 3.0) * np.pi * ((diam_m / 2.0) ** 3)
        masa_kg = rho_imp * volumen_m3
        energia_j = 0.5 * masa_kg * (v_rel_ms ** 2)
        megatones_tnt = energia_j / 4.184e15
        diam_crater_km = 0.07 * ((energia_j / 4.184e15) ** 0.294) * (np.sin(np.radians(angulo_deg)) ** (1/3)) * litologia_factor
        r1, r2_col, r3_col = st.columns(3)
        r1.metric("Vel. Relativa Estimada", f"{v_rel_kms:.2f} km/s", f"v_helio: {v_helio_kms:.2f} km/s")
        r2_col.metric("Energía Cinética", f"{energia_j:.2e} J", f"≈ {megatones_tnt:.2e} MT TNT")
        r3_col.metric("Diámetro Cráter Estimado", f"{diam_crater_km:.2f} km", f"Masa: {masa_kg:.2e} kg")
    else:
        st.warning("Con ese semieje mayor a 1.00 AU, la trayectoria no intercepta el radio orbital terrestre de 1 AU.")
