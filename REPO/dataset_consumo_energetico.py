import numpy as np
import pandas as pd

np.random.seed(42)

def generar_datos_estado(estado, n, cpu_mean, cpu_std, gpu_mean, gpu_std, ps_base, ps_cpu_coef, ps_gpu_coef, ps_noise, pr_base, pr_factor, pr_noise):
    u_cpu = np.clip(np.random.normal(cpu_mean, cpu_std, n), 1, 100)
    u_gpu = np.clip(np.random.normal(gpu_mean, gpu_std, n), 0, 100)
    p_soft = ps_base + ps_cpu_coef * u_cpu + ps_gpu_coef * u_gpu + np.random.normal(0, ps_noise, n)
    p_ref = pr_base + pr_factor * p_soft + np.random.normal(0, pr_noise, n)
    return pd.DataFrame({
        'ID_Muestra': range(1, n+1),
        'Estado': estado,
        'u_CPU_pct': np.round(u_cpu, 1),
        'u_GPU_pct': np.round(u_gpu, 1),
        'P_soft_W': np.round(p_soft, 2),
        'P_ref_W': np.round(p_ref, 2)
    })

df_reposo = generar_datos_estado('Reposo', 30, 5.0, 2.0, 2.0, 1.0, 22.0, 0.75, 0.40, 1.5, 18.0, 1.18, 2.0)
df_cpu = generar_datos_estado('Carga_CPU', 30, 88.0, 4.5, 4.0, 1.5, 22.0, 0.85, 0.40, 2.5, 22.0, 1.16, 3.0)
df_mixta = generar_datos_estado('Carga_CPU_GPU', 30, 75.0, 6.0, 92.0, 4.0, 22.0, 0.85, 1.45, 4.0, 28.0, 1.17, 4.5)

df = pd.concat([df_reposo, df_cpu, df_mixta], ignore_index=True)
df['ID_Muestra'] = range(1, len(df)+1)
df['Error_Rel_pct'] = np.round(((df['P_ref_W'] - df['P_soft_W']) / df['P_ref_W']) * 100, 2)
df['Diferencia_W'] = np.round(df['P_ref_W'] - df['P_soft_W'], 2)

df.to_csv('dataset_consumo_energetico.csv', index=False)
print("dataset_consumo_energetico.csv generado con éxito.")