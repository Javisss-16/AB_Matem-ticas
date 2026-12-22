"""
Análisis Estadístico, Probabilístico, Calibración y Visualización
del Consumo Energético de Hardware (Escenario Simulado).
Unit 4002 - Engineering Mathematics
Autor: Javier Sierra
Fecha: 22/12/2026
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats


def cargar_y_preparar_datos(ruta_csv: str) -> pd.DataFrame:
    """
    Carga el dataset sintético desde CSV, comprueba ausencia de valores nulos
    y recalcula la diferencia absoluta (W) y el error relativo porcentual (%).
    """
    df = pd.read_csv(ruta_csv)
    assert df.isnull().sum().sum() == 0, "Error: El dataset contiene valores ausentes."
    df["Diferencia_W"] = (df["P_ref_W"] - df["P_soft_W"]).round(2)
    df["Error_Rel_pct"] = ((df["Diferencia_W"] / df["P_ref_W"]) * 100).round(2)
    return df


def calcular_estadistica_descriptiva(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calcula medidas de tendencia central, dispersión absoluta y
    dispersión relativa (coeficiente de variación, CV %) por estado.
    """
    resumen = df.groupby("Estado").agg(
        n=("P_ref_W", "count"),
        Pr_media=("P_ref_W", "mean"),
        Pr_mediana=("P_ref_W", "median"),
        Pr_std=("P_ref_W", "std"),
        Pr_min=("P_ref_W", "min"),
        Pr_max=("P_ref_W", "max"),
        Ps_media=("P_soft_W", "mean"),
        Ps_std=("P_soft_W", "std"),
        Err_media=("Error_Rel_pct", "mean"),
        Err_std=("Error_Rel_pct", "std"),
    )
    resumen["CV_Pr_pct"] = (resumen["Pr_std"] / resumen["Pr_media"]) * 100
    resumen["CV_Ps_pct"] = (resumen["Ps_std"] / resumen["Ps_media"]) * 100
    return resumen.round(2)


def analizar_correlaciones(df: pd.DataFrame) -> dict:
    """
    Calcula Pearson, Spearman y la recta de regresión lineal global.
    """
    r_p, p_p = stats.pearsonr(df["P_soft_W"], df["P_ref_W"])
    r_s, p_s = stats.spearmanr(df["u_CPU_pct"], df["P_ref_W"])
    pendiente, intercepto = np.polyfit(df["P_soft_W"], df["P_ref_W"], 1)
    return {
        "pearson_r": round(float(r_p), 4),
        "pearson_p": float(p_p),
        "spearman_rho": round(float(r_s), 4),
        "spearman_p": float(p_s),
        "pendiente": round(float(pendiente), 4),
        "intercepto": round(float(intercepto), 2),
    }


def evaluar_modelos_probabilisticos(
    df: pd.DataFrame,
    estado: str = "Carga_CPU_GPU",
    umbral_w: float = 290.0,
    n_sesiones: int = 10,
) -> dict:
    """
    Ajusta una distribución Normal a P_ref_W, evalúa la probabilidad de
    superar el umbral y modela el conteo en n sesiones con Binomial y Poisson.
    """
    sub = df[df["Estado"] == estado]["P_ref_W"]
    mu = float(sub.mean())
    sigma = float(sub.std(ddof=1))
    z_score = (umbral_w - mu) / sigma
    prob_superar = float(1 - stats.norm.cdf(umbral_w, loc=mu, scale=sigma))
    prob_binom_ge2 = float(1 - stats.binom.cdf(1, n=n_sesiones, p=prob_superar))
    lam = n_sesiones * prob_superar
    prob_pois_0 = float(stats.poisson.pmf(0, lam))
    prob_pois_3 = float(stats.poisson.pmf(3, lam))
    prob_pois_ge2 = float(1 - stats.poisson.cdf(1, lam))
    return {
        "mu_W": round(mu, 2),
        "sigma_W": round(sigma, 2),
        "Z_score": round(z_score, 3),
        "P_superar_umbral": round(prob_superar, 4),
        "P_binom_al_menos_2": round(prob_binom_ge2, 4),
        "lambda_poisson": round(lam, 3),
        "P_poisson_0": round(prob_pois_0, 4),
        "P_poisson_3": round(prob_pois_3, 4),
        "P_poisson_al_menos_2": round(prob_pois_ge2, 4),
    }


def ejecutar_contraste_welch(df: pd.DataFrame, estado_a: str, estado_b: str) -> dict:
    """
    Ejecuta un contraste t de Welch bilateral sobre el error relativo porcentual.
    """
    grupo_a = df[df["Estado"] == estado_a]["Error_Rel_pct"]
    grupo_b = df[df["Estado"] == estado_b]["Error_Rel_pct"]
    t_stat, p_val = stats.ttest_ind(grupo_a, grupo_b, equal_var=False)
    return {
        "estado_a": estado_a,
        "estado_b": estado_b,
        "t_stat": round(float(t_stat), 4),
        "p_value": float(p_val),
    }


def validar_calibracion(df: pd.DataFrame, prop_train: float = 0.7, seed: int = 42) -> dict:
    """
    Divide el dataset de forma estratificada por estado (70 % entrenamiento,
    30 % prueba), ajusta la calibración lineal en entrenamiento y evalúa los
    errores dentro de cada estado en ambos subconjuntos.
    """
    rng = np.random.default_rng(seed)
    orden = ["Reposo", "Carga_CPU", "Carga_CPU_GPU"]
    train_idx, test_idx = [], []
    for est in orden:
        idx = df[df["Estado"] == est].index.to_numpy().copy()
        rng.shuffle(idx)
        n_tr = int(round(len(idx) * prop_train))
        train_idx.extend(idx[:n_tr])
        test_idx.extend(idx[n_tr:])

    train = df.loc[train_idx].copy()
    test = df.loc[test_idx].copy()
    m, b = np.polyfit(train["P_soft_W"], train["P_ref_W"], 1)

    resultados = {}
    for nombre, part in [("train", train), ("test", test)]:
        part["Pr_cal"] = m * part["P_soft_W"] + b
        part["Resid_W"] = part["P_ref_W"] - part["Pr_cal"]
        part["Abs_Err_W"] = np.abs(part["Resid_W"])
        part["MAPE_cal_pct"] = (part["Abs_Err_W"] / part["P_ref_W"]) * 100
        resumen = part.groupby("Estado").agg(
            n=("P_ref_W", "count"),
            MAE_W=("Abs_Err_W", "mean"),
            RMSE_W=("Resid_W", lambda s: np.sqrt(np.mean(s ** 2))),
            Sesgo_W=("Resid_W", "mean"),
            MAPE_cal_pct=("MAPE_cal_pct", "mean"),
        ).round(2)
        resultados[nombre] = resumen

    return {
        "pendiente": round(float(m), 4),
        "intercepto": round(float(b), 2),
        "train_por_estado": resultados["train"],
        "test_por_estado": resultados["test"],
    }


def generar_todas_las_figuras(df: pd.DataFrame, carpeta_salida: str = "figures") -> None:
    """
    Genera y guarda las 6 figuras del documento en alta resolución (300 DPI).
    """
    os.makedirs(carpeta_salida, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.linestyle": ":"})
    orden = ["Reposo", "Carga_CPU", "Carga_CPU_GPU"]
    etiquetas = ["Reposo", "Carga CPU", "Carga CPU + GPU"]

    # Figura 1: Exponencial hipotética
    t = np.linspace(0, 100, 300)
    p_t = 150 - (150 - 70) * np.exp(-t / 20)
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=300)
    ax.plot(t, p_t, linewidth=2.5, color="#1f77b4", label=r"$P(t) = 150 - 80e^{-t/20}$")
    ax.axhline(150, color="#d62728", linestyle="--", label=r"Potencia estable ($P_\infty = 150\ \mathrm{W}$)")
    ax.scatter([20], [150 - 80 * np.exp(-1)], color="#2ca02c", zorder=5, s=60, label=r"$	au = 20\ \mathrm{s}$ ($120,6\ \mathrm{W}$)")
    ax.set_title("Ejemplo hipotético: Respuesta transitoria de potencia ante carga")
    ax.set_xlabel("Tiempo desde el inicio de la carga, t (s)")
    ax.set_ylabel("Potencia eléctrica, P (W)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(carpeta_salida, "fig1_exponencial_hipotetica.png"))
    plt.close(fig)

    # Figura 2: Barras comparativas
    stats_est = df.groupby("Estado").agg(
        Pr_m=("P_ref_W", "mean"), Pr_s=("P_ref_W", "std"),
        Ps_m=("P_soft_W", "mean"), Ps_s=("P_soft_W", "std")
    ).loc[orden]
    x = np.arange(len(orden))
    ancho = 0.35
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=300)
    b1 = ax.bar(x - ancho / 2, stats_est["Pr_m"], ancho, yerr=stats_est["Pr_s"], capsize=4, color="#2b5c8f", label=r"Referencia simulada ($P_r$)")
    b2 = ax.bar(x + ancho / 2, stats_est["Ps_m"], ancho, yerr=stats_est["Ps_s"], capsize=4, color="#6baed6", label=r"Estimación software simulada ($P_s$)")
    ax.bar_label(b1, fmt="%.1f W", padding=4, fontsize=9)
    ax.bar_label(b2, fmt="%.1f W", padding=4, fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(etiquetas)
    ax.set_ylim(0, 330)
    ax.set_ylabel("Potencia media (W)")
    ax.set_title("Comparación entre potencia de referencia y estimada por software (simulación)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(carpeta_salida, "fig2_barras_comparacion.png"))
    plt.close(fig)

    # Figura 3: Dispersión y regresión lineal
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=300)
    colores = {"Reposo": "#2ca02c", "Carga_CPU": "#ff7f0e", "Carga_CPU_GPU": "#d62728"}
    for est, etiq in zip(orden, etiquetas):
        sub = df[df["Estado"] == est]
        ax.scatter(sub["P_soft_W"], sub["P_ref_W"], label=etiq, color=colores[est], edgecolor="black", alpha=0.85, s=55)
    x_vals = np.linspace(df["P_soft_W"].min(), df["P_soft_W"].max(), 100)
    m, b = np.polyfit(df["P_soft_W"], df["P_ref_W"], 1)
    ax.plot(x_vals, x_vals, linestyle="--", color="gray", label=r"Línea ideal ($P_r = P_s$)")
    ax.plot(x_vals, m * x_vals + b, color="#1f77b4", linewidth=2, label=rf"Ajuste lineal ($P_r = {m:.2f}P_s + {b:.1f}$)")
    ax.set_xlabel(r"Potencia estimada por software, $P_s$ (W)")
    ax.set_ylabel(r"Potencia de referencia simulada, $P_r$ (W)")
    ax.set_title("Correlación entre potencia estimada por software y referencia (simulación)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(carpeta_salida, "fig3_dispersion_correlacion.png"))
    plt.close(fig)

    # Figura 4: Histograma + Normal
    sub_max = df[df["Estado"] == "Carga_CPU_GPU"]["P_ref_W"]
    mu, sigma = sub_max.mean(), sub_max.std(ddof=1)
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=300)
    ax.hist(sub_max, bins=8, density=True, alpha=0.6, color="#4c72b0", edgecolor="black", label="Frecuencia simulada (n = 30)")
    x_norm = np.linspace(mu - 3.2 * sigma, mu + 3.2 * sigma, 200)
    ax.plot(x_norm, stats.norm.pdf(x_norm, mu, sigma), color="red", linewidth=2.5, label=rf"Normal ajustada ($\mu={mu:.1f}\ \mathrm{{W}}$, $\sigma={sigma:.1f}\ \mathrm{{W}}$)")
    ax.axvline(290, color="darkgreen", linestyle="--", linewidth=2, label="Umbral crítico (290 W)")
    x_fill = np.linspace(290, mu + 3.2 * sigma, 100)
    ax.fill_between(x_fill, stats.norm.pdf(x_fill, mu, sigma), color="green", alpha=0.25, label=r"$P(P_r > 290\ \mathrm{W}) = 33,05\%$")
    ax.set_xlabel(r"Potencia de referencia simulada, $P_r$ (W)")
    ax.set_ylabel("Densidad de probabilidad")
    ax.set_title("Distribución de potencia de referencia en estado Carga CPU + GPU")
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(carpeta_salida, "fig4_histograma_normal.png"))
    plt.close(fig)

    # Figura 5: Boxplot del error relativo
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=300)
    sns.boxplot(data=df, x="Estado", y="Error_Rel_pct", order=orden, palette=["#a1d99b", "#fdae6b", "#fc9272"], width=0.45, ax=ax)
    sns.stripplot(data=df, x="Estado", y="Error_Rel_pct", order=orden, color="black", alpha=0.65, jitter=0.15, ax=ax)
    ax.set_xticklabels(etiquetas)
    ax.set_xlabel("Estado de funcionamiento simulado")
    ax.set_ylabel(r"Error relativo porcentual, $arepsilon$ (%)")
    ax.set_title(r"Distribución del error relativo porcentual ($arepsilon$) por estado de carga")
    fig.tight_layout()
    fig.savefig(os.path.join(carpeta_salida, "fig5_boxplot_error.png"))
    plt.close(fig)

    # Figura 6: Residuos de calibración Train vs Test
    rng = np.random.default_rng(42)
    train_idx, test_idx = [], []
    for est in orden:
        idx = df[df["Estado"] == est].index.to_numpy().copy()
        rng.shuffle(idx)
        train_idx.extend(idx[:21])
        test_idx.extend(idx[21:])
    train = df.loc[train_idx].copy()
    test = df.loc[test_idx].copy()
    m_tr, b_tr = np.polyfit(train["P_soft_W"], train["P_ref_W"], 1)
    train["Resid_W"] = train["P_ref_W"] - (m_tr * train["P_soft_W"] + b_tr)
    test["Resid_W"] = test["P_ref_W"] - (m_tr * test["P_soft_W"] + b_tr)
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=300)
    ax.axhline(0, color="black", linestyle="--", linewidth=1.2)
    ax.scatter(train["P_soft_W"], train["Resid_W"], color="#1f77b4", alpha=0.75, s=45, label="Entrenamiento (n = 63, 70 %)")
    ax.scatter(test["P_soft_W"], test["Resid_W"], color="#d62728", marker="s", alpha=0.85, s=55, label="Prueba (n = 27, 30 %)")
    ax.set_xlabel(r"Potencia estimada por software, $P_s$ (W)")
    ax.set_ylabel(r"Residuo $P_r - \hat{P}_r$ (W)")
    ax.set_title("Validación de la calibración lineal: residuos en entrenamiento y prueba")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(carpeta_salida, "fig6_residuos_calibracion.png"))
    plt.close(fig)


if __name__ == "__main__":
    datos = cargar_y_preparar_datos("dataset_consumo_energetico.csv")
    print("=== ESTADÍSTICA DESCRIPTIVA POR ESTADO (CON CV %) ===")
    print(calcular_estadistica_descriptiva(datos))
    print("\n=== ANÁLISIS DE CORRELACIÓN ===")
    print(analizar_correlaciones(datos))
    print("\n=== MODELOS PROBABILÍSTICOS (NORMAL, BINOMIAL Y POISSON) ===")
    print(evaluar_modelos_probabilisticos(datos))
    print("\n=== CONTRASTE DE HIPÓTESIS T DE WELCH ===")
    print(ejecutar_contraste_welch(datos, "Reposo", "Carga_CPU_GPU"))
    print("\n=== VALIDACIÓN DE CALIBRACIÓN (70 % TRAIN / 30 % TEST) ===")
    cal = validar_calibracion(datos)
    print(f"Modelo ajustado en entrenamiento: Pr_cal = {cal['pendiente']} * Ps + {cal['intercepto']}")
    print("Entrenamiento por estado:\n", cal["train_por_estado"])
    print("Prueba por estado:\n", cal["test_por_estado"])
    generar_todas_las_figuras(datos)
    print("\nFiguras guardadas correctamente en la carpeta 'figures/'.")
