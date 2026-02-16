"""
Genera gráfico de comparación SMA Original vs Modified para F27
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Cargar datos
modified_file = Path("convergence_results/convergence_F27_sinusoidal_jaccard_20260202_103428.xlsx")
original_file = Path("../Slime/convergence_results/convergence_F27_ORIGINAL_20260202_103656.xlsx")

# Leer stats
modified_stats = pd.read_excel(modified_file, sheet_name='Stats_Per_Iteration')
original_stats = pd.read_excel(original_file, sheet_name='Stats_Per_Iteration')

# Configuración del gráfico
plt.style.use('seaborn-v0_8-whitegrid')
fig, ax = plt.subplots(figsize=(10, 6))

iterations = modified_stats['Iteration'].values

# Plot Original
ax.plot(iterations, original_stats['Median'], 'b-', linewidth=2, label='SMA Original', alpha=0.9)
ax.fill_between(iterations, original_stats['Min'], original_stats['Max'],
                alpha=0.2, color='blue', label='_nolegend_')

# Plot Modified
ax.plot(iterations, modified_stats['Median'], 'r-', linewidth=2, label='SMA Modified (jaccard, sinusoidal)', alpha=0.9)
ax.fill_between(iterations, modified_stats['Min'], modified_stats['Max'],
                alpha=0.2, color='red', label='_nolegend_')

# Configuración
ax.set_xlabel('Iteration', fontsize=12)
ax.set_ylabel('Fitness', fontsize=12)
ax.set_title('Convergence Comparison - SMA on CEC2017 F27 (Composition)', fontsize=14)
ax.legend(loc='upper right', fontsize=11)
ax.grid(True, alpha=0.3)

# Añadir anotación con mejora
orig_final = original_stats['Median'].iloc[-1]
mod_final = modified_stats['Median'].iloc[-1]
improvement = ((orig_final - mod_final) / abs(orig_final)) * 100

textstr = f'Final Median:\nOriginal: {orig_final:.2f}\nModified: {mod_final:.2f}\nImprovement: {improvement:.1f}%'
props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=10,
        verticalalignment='top', bbox=props)

plt.tight_layout()

# Guardar
output_dir = Path("convergence_results")
plt.savefig(output_dir / "convergence_F27_comparison.png", dpi=300, bbox_inches='tight')
plt.savefig(output_dir / "convergence_F27_comparison.pdf", bbox_inches='tight')

print("✅ Gráficos guardados:")
print(f"   - {output_dir / 'convergence_F27_comparison.png'}")
print(f"   - {output_dir / 'convergence_F27_comparison.pdf'}")

# Mostrar estadísticas finales
print(f"\n📊 Estadísticas Finales (iteración 1000):")
print(f"   SMA Original - Mediana: {orig_final:.2f}")
print(f"   SMA Modified - Mediana: {mod_final:.2f}")
print(f"   Mejora: {improvement:.1f}%")
