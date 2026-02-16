#!/usr/bin/env python3
"""Script para ejecutar BWO Original F9 para comparación."""

import sys
sys.stdout.reconfigure(line_buffering=True)

import numpy as np
import pandas as pd
import time
from datetime import datetime
from pathlib import Path

# Importar desde la carpeta Black Widow (sin modificar)
from CEC2017 import CEC2017
from metaheuristic import Metaheuristic

def generate_seed(chaotic_map, func_name, run_num, diversity_metric):
    """Misma función de semillas que Modified para comparar."""
    unique_string = f"{chaotic_map}_{func_name}_{run_num}_{diversity_metric}"
    return hash(unique_string) % (2**32)

def run_original_experiment(func_name, num_runs=30, max_iters=1000, pop_size=100):
    """Ejecuta BWO Original y guarda resultados con historial de convergencia."""

    print("=" * 70, flush=True)
    print(f"BWO ORIGINAL - {func_name}", flush=True)
    print("=" * 70, flush=True)
    print(f"Runs: {num_runs}, Iteraciones: {max_iters}, Población: {pop_size}", flush=True)
    print("=" * 70, flush=True)

    results = []
    convergence_data = {}

    for run in range(num_runs):
        # Usar misma semilla que Modified para comparación justa
        seed = generate_seed('chebyshev', func_name, run, 'kulsinski')
        np.random.seed(seed)

        print(f"  Run {run+1}/{num_runs}...", end=" ", flush=True)

        # Crear problema
        problem = CEC2017(func_name)

        # Crear metaheurística Original (sin modificaciones bayesianas)
        metaheuristic = Metaheuristic(problem)

        # Ejecutar
        start_time = time.time()
        best_solution, best_fitness, convergence = metaheuristic.optimize(
            max_iters=max_iters,
            pop_size=pop_size,
            track_convergence=True
        )
        exec_time = time.time() - start_time

        print(f"Fitness: {best_fitness:.2e}", flush=True)

        results.append({
            'run': run + 1,
            'seed': seed,
            'best_fitness': best_fitness,
            'execution_time': exec_time
        })

        convergence_data[f'Run_{run+1}'] = convergence

    # Guardar resultados
    output_dir = Path('convergence_results')
    output_dir.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = output_dir / f"convergence_{func_name}_ORIGINAL_chebyshev_kulsinski_{timestamp}.xlsx"

    # Crear DataFrames
    df_summary = pd.DataFrame(results)
    df_convergence = pd.DataFrame(convergence_data)
    df_convergence.index = range(1, max_iters + 1)
    df_convergence.index.name = 'Iteration'

    # Estadísticas por iteración
    df_stats = pd.DataFrame({
        'Iteration': range(1, max_iters + 1),
        'Mean': df_convergence.mean(axis=1),
        'Std': df_convergence.std(axis=1),
        'Min': df_convergence.min(axis=1),
        'Max': df_convergence.max(axis=1),
        'Median': df_convergence.median(axis=1)
    })

    # Guardar Excel
    with pd.ExcelWriter(filename, engine='openpyxl') as writer:
        df_summary.to_excel(writer, sheet_name='Summary', index=False)
        df_convergence.to_excel(writer, sheet_name='Convergence')
        df_stats.to_excel(writer, sheet_name='Stats_Per_Iteration', index=False)

    # Mostrar resultados
    fitness_values = [r['best_fitness'] for r in results]

    print(f"\n{'=' * 70}", flush=True)
    print("RESULTADOS", flush=True)
    print("=" * 70, flush=True)
    print(f"  Mejor fitness:  {np.min(fitness_values):.6e}", flush=True)
    print(f"  Peor fitness:   {np.max(fitness_values):.6e}", flush=True)
    print(f"  Media:          {np.mean(fitness_values):.6e}", flush=True)
    print(f"  Mediana:        {np.median(fitness_values):.6e}", flush=True)
    print(f"  Std:            {np.std(fitness_values):.6e}", flush=True)
    print(f"\nArchivo guardado: {filename}", flush=True)
    print("=" * 70, flush=True)

    return filename

if __name__ == "__main__":
    print("Iniciando experimento BWO Original F9...", flush=True)
    run_original_experiment('F9', num_runs=30, max_iters=1000)
    print("Experimento completado!", flush=True)
