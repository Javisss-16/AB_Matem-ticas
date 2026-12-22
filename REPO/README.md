# Estimación del Consumo Energético de Hardware mediante Telemetría de Software (Simulación)

**Asignatura:** Unit 4002 – Engineering Mathematics (Curso 2026-2027)  
**Institución:** University College of Science (UCS) – Madrid  
**Autor:** Javier Sierra  
**Fecha:** 22/12/2026  

## Descripción del Proyecto

Este repositorio contiene el generador de datos sintéticos, el código de análisis estadístico y probabilístico y las visualizaciones del trabajo sobre la relación entre la estimación del consumo eléctrico por software (`P_soft_W`) y una potencia de referencia en toma (`P_ref_W`) en un escenario simulado basado en un equipo AMD Ryzen 7 3700X, Radeon RX Vega (8 GB VRAM) y 16 GB RAM DDR4.

Los datos del archivo `dataset_consumo_energetico.csv` **no proceden de mediciones experimentales con hardware real**, sino de una simulación reproducible (`dataset_consumo_energetico.py`, semilla `np.random.seed(42)`) con tres estados operativos equilibrados (`Reposo`, `Carga_CPU` y `Carga_CPU_GPU`, n = 30 por estado, N = 90 en total).

## Estructura del Repositorio

```text
├── README.md                          # Documentación principal y guía de ejecución
├── requirements.txt                   # Dependencias de Python
├── dataset_consumo_energetico.py      # Script generador del dataset sintético (seed=42)
├── dataset_consumo_energetico.csv     # Datos simulados (N = 90 observaciones, 8 columnas)
├── analisis_consumo_pc.py             # Script modular de análisis, calibración y gráficas
├── analisis_consumo_pc.ipynb          # Notebook reproducible de Jupyter / Google Colab
└── figures/                           # Gráficas generadas para el documento
    ├── fig1_exponencial_hipotetica.png
    ├── fig2_barras_comparacion.png
    ├── fig3_dispersion_correlacion.png
    ├── fig4_histograma_normal.png
    ├── fig5_boxplot_error.png
    └── fig6_residuos_calibracion.png
```

## Requisitos e Instalación

Se requiere **Python 3.10+**. Para instalar las dependencias:

```bash
pip install -r requirements.txt
```

## Cómo Reproducir los Datos, Resultados y Gráficas

1. **Generar el conjunto de datos sintético (opcional si ya existe el CSV):**
   ```bash
   python dataset_consumo_energetico.py
   ```
   Esto crea `dataset_consumo_energetico.csv` con `np.random.seed(42)`.
2. **Ejecutar el análisis completo y generar las figuras:**
   ```bash
   python analisis_consumo_pc.py
   ```
   Imprime por consola la estadística descriptiva (incluyendo coeficiente de variación), correlaciones de Pearson y Spearman, modelos Normal, Binomial y Poisson, contraste *t* de Welch y validación de la calibración lineal (división estratificada 70 % entrenamiento / 30 % prueba), además de guardar las 6 figuras en `figures/`.
3. **Ejecución interactiva (Jupyter Notebook / Google Colab):**
   Abre `analisis_consumo_pc.ipynb` y ejecuta todas las celdas en orden (*Run All*).
