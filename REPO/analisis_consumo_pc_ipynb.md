{
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Unit 4002 - Engineering Mathematics (Fase II)\n",
    "## Análisis Estadístico, Probabilístico y Visualización del Consumo Energético de Hardware\n",
    "**Autor:** Javier Sierra  \n",
    "**Descripción:** Notebook reproducible que ejecuta la limpieza de datos, estadística descriptiva, análisis de correlaciones, modelización probabilística (Normal y Binomial), contraste de hipótesis *t* de Welch y generación de las 5 figuras científicas del *paper*."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# 1. Importación de librerías y funciones modulares\n",
    "import pandas as pd\n",
    "from analisis_consumo_pc import (\n",
    "    cargar_y_preparar_datos,\n",
    "    calcular_estadistica_descriptiva,\n",
    "    analizar_correlaciones,\n",
    "    evaluar_modelos_probabilisticos,\n",
    "    ejecutar_contraste_welch,\n",
    "    generar_todas_las_figuras,\n",
    ")\n",
    "\n",
    "# 2. Carga e inspección inicial del dataset (Matriz 90x7)\n",
    "df = cargar_y_preparar_datos(\"dataset_consumo_energetico.csv\")\n",
    "print(f\"Dimensiones de la matriz de datos: {df.shape}\")\n",
    "df.head()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# 3. Estadística descriptiva por estado operativo (Tabla 1 del paper)\n",
    "tabla_descriptiva = calcular_estadistica_descriptiva(df)\n",
    "display(tabla_descriptiva)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# 4. Análisis de relaciones entre variables (Correlación de Pearson y Spearman)\n",
    "correlaciones = analizar_correlaciones(df)\n",
    "for clave, valor in correlaciones.items():\n",
    "    print(f\"{clave}: {valor}\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# 5. Modelización probabilística (Distribuciones Normal y Binomial)\n",
    "resultados_prob = evaluar_modelos_probabilisticos(\n",
    "    df, estado=\"Carga_CPU_GPU\", umbral_w=290.0, n_sesiones=10\n",
    ")\n",
    "for clave, valor in resultados_prob.items():\n",
    "    print(f\"{clave}: {valor}\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# 6. Contraste de hipótesis t de Welch (Reposo vs. Carga_CPU_GPU)\n",
    "resultado_welch = ejecutar_contraste_welch(df, \"Reposo\", \"Carga_CPU_GPU\")\n",
    "print(resultado_welch)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# 7. Generación de todas las figuras en alta resolución (carpeta 'figures/')\n",
    "generar_todas_las_figuras(df, carpeta_salida=\"figures\")\n",
    "print(\"Las 5 figuras se han exportado correctamente.\")"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "name": "python",
   "version": "3.10.0"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 4
}