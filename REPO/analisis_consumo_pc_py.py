"""
Análisis Estadístico, Probabilístico y Visualización del Consumo Energético de Hardware.
Unit 4002 - Engineering Mathematics (Fase II)
Autor: Javier Sierra
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats


def cargar_y_preparar_datos(ruta_csv: str) -> pd.DataFrame:
    """
    Carga el dataset experimental desde CSV, verifica ausencia de valores nulos
    y calcula la diferencia absoluta (W) y el error relativo porcentual (%).
    """
    df = pd.read_csv(ruta_csv)
    assert df.isnull().sum().sum() == 0, "Error: El dataset contiene valores ausentes."
    df["Diferencia_W"] = (df["P_ref_W"] - df["P_soft_W"]).round(2)
    df["Error_Rel_pct"] = ((df["Diferencia_W"] / df["P_ref_W"]) * 100).round(2)
    return df


def calcular_estadistica_descriptiva(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calcula medidas de tendencia central (media, mediana) y dispersión
    (desviación estándar, mínimo, máximo) agrupadas por estado operativo.
    """
    resumen = (
        df.groupby("Estado")
        .agg(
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
        .round(2)
    )
    return resumen


def analizar_correlaciones(df: pd.DataFrame) -> dict:
    """
    Calcula los coeficientes de correlación de Pearson y Spearman, así como
    la recta de regresión lineal por mínimos cuadrados entre Ps y Pr.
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
    Ajusta una distribución Normal a P_ref_W en el estado indicado, calcula la
    probabilidad de superar un umbral crítico y modela el riesgo acumulado
    en n sesiones mediante una distribución Binomial.
    """
    sub = df[df["Estado"] == estado]["P_ref_W"]
    mu = float(sub.mean())
    sigma = float(sub.std(ddof=1))
    z_score = (umbral_w - mu) / sigma
    prob_superar = float(1 - stats.norm.cdf(umbral_w, loc=mu, scale=sigma))
    prob_al_menos_2 = float(1 - stats.binom.cdf(1, n=n_sesiones, p=prob_superar))
    return {
        "mu_W": round(mu, 2),
        "sigma_W": round(sigma, 2),
        "Z_score": round(z_score, 3),
        "P_superar_umbral": round(prob_superar, 4),
        "P_binom_al_menos_2": round(prob_al_menos_2, 4),
    }


def ejecutar_contraste_welch(df: pd.DataFrame, estado_a: str, estado_b: str) -> dict:
    """
    Ejecuta un contraste de hipótesis t de Welch bilateral para muestras
    independientes con varianzas desiguales sobre el error relativo porcentual.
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


def generar_todas_las_figuras(df: pd.DataFrame, carpeta_salida: str = "figures") -> None:
    """
    Genera y guarda las 5 figuras científicas del paper en alta resolución (300 DPI).
    """
    os.makedirs(carpeta_salida, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.linestyle": ":"})

    # Figura 1: Modelo exponencial hipotético (Fase I)
    t = np.linspace(0, 100, 300)
    p_t = 150 - (150 - 70) * np.exp(-t / 20)
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=300)
    ax.plot(t, p_t, linewidth=2.5, color="#1f77b4", label=r"$P(t) = 150 - 80e^{-t/20}$")
    ax.axhline(150, color="#d62728", linestyle="--", label=r"Potencia estable ($P_\infty = 150\ \mathrm{W}$)")
    ax.scatter([20], [150 - 80 * np.exp(-1)], color="#2ca02c", zorder=5, s=60, label=r"$\tau = 20\ \mathrm{s}$ ($120,6\ \mathrm{W}$)")
    ax.set_title("Ejemplo hipotético: Respuesta transitoria de potencia ante carga")
    ax.set_xlabel("Tiempo desde el inicio de la carga, t (s)")
    ax.set_ylabel("Potencia eléctrica, P (W)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(carpeta_salida, "fig1_exponencial_hipotetica.png"))
    plt.close(fig)

    # Figura 2: Gráfico de barras comparativo
    orden = ["Reposo", "Carga_CPU", "Carga_CPU_GPU"]
    etiquetas = ["Reposo", "Carga CPU", "Carga CPU + GPU"]
    stats_est = df.groupby("Estado").agg(
        Pr_m=("P_ref_W", "mean"), Pr_s=("P_ref_W", "std"),
        Ps_m=("P_soft_W", "mean"), Ps_s=("P_soft_W", "std")
    ).loc[orden]

    x = np.arange(len(orden))
    ancho = 0.35
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=300)
    b1 = ax.bar(x - ancho / 2, stats_est["Pr_m"], ancho, yerr=stats_est["Pr_s"], capsize=4, color="#2b5c8f", label=r"Medición en toma (Goobay, $P_r$)")
    b2 = ax.bar(x + ancho / 2, stats_est["Ps_m"], ancho, yerr=stats_est["Ps_s"], capsize=4, color="#6baed6", label=r"Estimación software ($P_s$)")
    ax.bar_label(b1, fmt="%.1f W", padding=4, fontsize=9)
    ax.bar_label(b2, fmt="%.1f W", padding=4, fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(etiquetas)
    ax.set_ylim(0, 330)
    ax.set_ylabel("Potencia media (W)")
    ax.set_title("Comparación entre potencia medida en toma y estimada por software")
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
    ax.set_ylabel(r"Potencia de referencia en toma, $P_r$ (W)")
    ax.set_title("Correlación entre potencia estimada por software y medida en toma")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(carpeta_salida, "fig3_dispersion_correlacion.png"))
    plt.close(fig)

    # Figura 4: Histograma + Distribución Normal
    sub_max = df[df["Estado"] == "Carga_CPU_GPU"]["P_ref_W"]
    mu, sigma = sub_max.mean(), sub_max.std(ddof=1)
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=300)
    ax.hist(sub_max, bins=8, density=True, alpha=0.6, color="#4c72b0", edgecolor="black", label="Frecuencia observada (n = 30)")
    x_norm = np.linspace(mu - 3.2 * sigma, mu + 3.2 * sigma, 200)
    y_norm = stats.norm.pdf(x_norm, mu, sigma)
    ax.plot(x_norm, y_norm, color="red", linewidth=2.5, label=rf"Normal ajustada ($\mu={mu:.1f}\ \mathrm{{W}}$, $\sigma={sigma:.1f}\ \mathrm{{W}}$)")
    ax.axvline(290, color="darkgreen", linestyle="--", linewidth=2, label="Umbral crítico (290 W)")
    x_fill = np.linspace(290, mu + 3.2 * sigma, 100)
    ax.fill_between(x_fill, stats.norm.pdf(x_fill, mu, sigma), color="green", alpha=0.25, label=r"$P(P_r > 290\ \mathrm{W}) = 33,05\%$")
    ax.set_xlabel(r"Potencia de referencia en toma, $P_r$ (W)")
    ax.set_ylabel("Densidad de probabilidad")
    ax.set_title("Distribución de potencia medida en estado Carga CPU + GPU")
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(carpeta_salida, "fig4_histograma_normal.png"))
    plt.close(fig)

    # Figura 5: Boxplot del error relativo
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=300)
    sns.boxplot(data=df, x="Estado", y="Error_Rel_pct", order=orden, palette=["#a1d99b", "#fdae6b", "#fc9272"], width=0.45, ax=ax)
    sns.stripplot(data=df, x="Estado", y="Error_Rel_pct", order=orden, color="black", alpha=0.65, jitter=0.15, ax=ax)
    ax.set_xticklabels(etiquetas)
    ax.set_xlabel("Estado de funcionamiento del sistema")
    ax.set_ylabel(r"Error relativo porcentual, $\varepsilon$ (%)")
    ax.set_title(r"Distribución del error relativo porcentual ($\varepsilon$) por estado de carga")
    fig.tight_layout()
    fig.savefig(os.path.join(carpeta_salida, "fig5_boxplot_error.png"))
    plt.close(fig)


if __name__ == "__main__":
    datos = cargar_y_preparar_datos("dataset_consumo_energetico.csv")
    print("=== ESTADÍSTICA DESCRIPTIVA POR ESTADO ===")
    print(calcular_estadistica_descriptiva(datos))
    print("\n=== ANÁLISIS DE CORRELACIÓN ===")
    print(analizar_correlaciones(datos))
    print("\n=== MODELOS PROBABILÍSTICOS (NORMAL Y BINOMIAL) ===")
    print(evaluar_modelos_probabilisticos(datos))
    print("\n=== CONTRASTE DE HIPÓTESIS T DE WELCH ===")
    print(ejecutar_contraste_welch(datos, "Reposo", "Carga_CPU_GPU"))
    generar_todas_las_figuras(datos)
    print("\nFiguras guardadas correctamente en la carpeta 'figures/'.")