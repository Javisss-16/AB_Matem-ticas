# Estimación del Consumo Energético de Hardware mediante Telemetría de Software y Validación Experimental

**Asignatura:** Unit 4002 – Engineering Mathematics (Curso 2026-2027)  
**Institución:** University College of Science (UCS) – Madrid  
**Autor:** Javier Sierra  
**Fase:** Fase II – Engineering Data, Probability and AI-Assisted Interpretation  

---

## Descripción del Proyecto

Este repositorio contiene el trabajo computacional, el conjunto de datos experimentales y las visualizaciones asociadas al *paper* científico sobre la fiabilidad de la estimación del consumo eléctrico de un ordenador personal mediante telemetría de software frente a la medición directa en la toma de corriente (vatímetro Goobay).

El sistema evaluado consta de un procesador **AMD Ryzen 7 3700X**, una tarjeta gráfica **Radeon RX Vega (8 GB VRAM)** y **16 GB de RAM DDR4**, analizado bajo tres estados estacionarios (`Reposo`, `Carga_CPU` y `Carga_CPU_GPU`).

---

## Estructura del Repositorio

```text
├── README.md                          # Documentación principal y guía de ejecución
├── requirements.txt                   # Dependencias de Python necesarias
├── dataset_consumo_energetico.csv     # Matriz de datos experimentales (N = 90 observaciones)
├── analisis_consumo_pc.py             # Script modular con funciones reutilizables
├── analisis_consumo_pc.ipynb          # Notebook reproducible de Jupyter / Google Colab
└── figures/                           # Gráficas generadas e incluidas en el paper
    ├── fig1_exponencial_hipotetica.png
    ├── fig2_barras_comparacion.png
    ├── fig3_dispersion_correlacion.png
    ├── fig4_histograma_normal.png
    └── fig5_boxplot_error.png
```

---

## Requisitos e Instalación

El análisis está desarrollado en **Python 3.10+**. Para instalar las librerías necesarias localmente, ejecuta:

```bash
pip install -r requirements.txt
```

---

## Cómo Reproducir los Resultados y Gráficas

1. **Clonar o descargar este repositorio** asegurándose de que `dataset_consumo_energetico.csv` se encuentra en el mismo directorio que los archivos de código.
2. **Ejecución mediante script de Python:**
   ```bash
   python analisis_consumo_pc.py
   ```
   Este comando imprimirá por consola las tablas de estadística descriptiva, los coeficientes de correlación de Pearson y Spearman, las probabilidades de los modelos Normal y Binomial, el resultado del contraste *t* de Welch y guardará automáticamente las 5 figuras en la carpeta `figures/`.
3. **Ejecución interactiva (Jupyter Notebook / Google Colab):**
   Abre el archivo `analisis_consumo_pc.ipynb` y ejecuta todas las celdas secuencialmente (*Run All*).