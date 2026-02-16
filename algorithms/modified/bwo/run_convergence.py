"""
Script para ejecutar experimentos con historial de convergencia.

Este script permite ejecutar el algoritmo Black Widow Modified guardando el fitness
en cada iteración, útil para generar gráficos de convergencia.

Uso:
    # Ejecutar una combinación específica
    python run_convergence.py

    # O importar y usar directamente
    from run_convergence import ConvergenceRunner
    runner = ConvergenceRunner()
    runner.run_single("F26", "tent", "yule")

Autor: Benjamín Serrano Barba
Fecha: Enero 2026
"""

import numpy as np
import pandas as pd
import time
from datetime import datetime
from pathlib import Path
import multiprocessing as mp
from functools import partial

from CEC2017 import CEC2017
from metaheuristic import Metaheuristic
from metric import Metric


class ConvergenceRunner:
    """
    Clase para ejecutar experimentos con historial de convergencia.
    """

    # Configuración por defecto
    DEFAULT_MAX_ITERS = 1000
    DEFAULT_POP_SIZE = 100
    DEFAULT_NUM_RUNS = 30
    DEFAULT_BAYES_THRESHOLD = 0.5
    NUM_CORES = 10  # Ajustar según tu máquina

    # Mapas caóticos disponibles
    CHAOTIC_MAPS = [
        "chebyshev", "circle", "gauss", "intermittency", "iterative",
        "liebovitch", "logistic", "piecewise", "sawtooth", "sine",
        "singer", "sinusoidal", "tent"
    ]

    # Métricas de diversidad disponibles
    DIVERSITY_METRICS = [
        "hamming", "jaccard", "dimensionwise", "dimensionwise_enhanced",
        "dice", "kulsinski", "rogerstanimoto", "russellrao",
        "sokalmichener", "yule", "sokalsneath"
    ]

    def __init__(self, output_dir=None):
        """
        Inicializa el runner.

        Args:
            output_dir: Directorio donde guardar resultados. Si es None, usa el actual.
        """
        self.output_dir = Path(output_dir) if output_dir else Path.cwd()
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def generate_seed(chaotic_map, func_name, run_num, diversity_metric):
        """Genera semilla determinística para reproducibilidad."""
        unique_string = f"{chaotic_map}_{func_name}_{run_num}_{diversity_metric}"
        return hash(unique_string) % (2**32)

    @staticmethod
    def run_single_with_convergence(params):
        """
        Ejecuta un experimento individual con tracking de convergencia.

        Args:
            params: tupla con parámetros del experimento

        Returns:
            dict con resultados incluyendo historial de convergencia
        """
        (func_name, chaotic_map, diversity_metric, run_num, seed,
         bayes_threshold, max_iters, pop_size) = params

        try:
            # Establecer semilla
            np.random.seed(seed)

            # Crear problema y metaheurística
            problem = CEC2017(func_name)
            metric = Metric()
            metaheuristic = Metaheuristic(
                problem, metric, bayes_threshold,
                chaotic_map=chaotic_map,
                diversity_metric=diversity_metric
            )

            # Medir tiempo
            start_time = time.time()

            # Ejecutar con tracking de convergencia
            best_solution, best_fitness, convergence = metaheuristic.optimize(
                max_iters=max_iters,
                pop_size=pop_size,
                track_convergence=True
            )

            execution_time = time.time() - start_time

            return {
                'function': func_name,
                'chaotic_map': chaotic_map,
                'diversity_metric': diversity_metric,
                'run': run_num,
                'seed': seed,
                'best_fitness': best_fitness,
                'convergence': convergence,
                'execution_time': execution_time,
                'status': 'success'
            }

        except Exception as e:
            return {
                'function': func_name,
                'chaotic_map': chaotic_map,
                'diversity_metric': diversity_metric,
                'run': run_num,
                'seed': seed,
                'best_fitness': float('inf'),
                'convergence': [],
                'execution_time': 0.0,
                'status': f'error: {str(e)}'
            }

    def run_single(self, func_name, chaotic_map, diversity_metric,
                   num_runs=None, bayes_threshold=None, max_iters=None,
                   pop_size=None, parallel=True):
        """
        Ejecuta múltiples runs para una combinación específica.

        Args:
            func_name: Nombre de la función (ej: "F2", "F26")
            chaotic_map: Mapa caótico a usar
            diversity_metric: Métrica de diversidad
            num_runs: Número de runs (default: 30)
            bayes_threshold: Umbral bayesiano (default: 0.5)
            max_iters: Máximo de iteraciones (default: 1000)
            pop_size: Tamaño de población (default: 100)
            parallel: Si ejecutar en paralelo

        Returns:
            dict con resultados y archivo Excel guardado
        """
        # Valores por defecto
        num_runs = num_runs or self.DEFAULT_NUM_RUNS
        bayes_threshold = bayes_threshold or self.DEFAULT_BAYES_THRESHOLD
        max_iters = max_iters or self.DEFAULT_MAX_ITERS
        pop_size = pop_size or self.DEFAULT_POP_SIZE

        # Validar parámetros
        if chaotic_map not in self.CHAOTIC_MAPS:
            raise ValueError(f"Mapa caótico '{chaotic_map}' no válido. Opciones: {self.CHAOTIC_MAPS}")
        if diversity_metric not in self.DIVERSITY_METRICS:
            raise ValueError(f"Métrica '{diversity_metric}' no válida. Opciones: {self.DIVERSITY_METRICS}")

        print("=" * 70)
        print(f"CONVERGENCE RUNNER - Black Widow Modified")
        print("=" * 70)
        print(f"\nConfiguración:")
        print(f"  Función: {func_name}")
        print(f"  Mapa caótico: {chaotic_map}")
        print(f"  Métrica diversidad: {diversity_metric}")
        print(f"  Bayes threshold: {bayes_threshold}")
        print(f"  Max iteraciones: {max_iters}")
        print(f"  Población: {pop_size}")
        print(f"  Runs: {num_runs}")
        print(f"  Paralelo: {parallel}")
        print("=" * 70)

        # Generar lista de experimentos
        experiments = []
        for run in range(num_runs):
            seed = self.generate_seed(chaotic_map, func_name, run, diversity_metric)
            experiments.append((
                func_name, chaotic_map, diversity_metric, run, seed,
                bayes_threshold, max_iters, pop_size
            ))

        # Ejecutar
        start_time = time.time()

        if parallel and num_runs > 1:
            print(f"\nEjecutando {num_runs} runs en paralelo...")
            with mp.Pool(processes=min(self.NUM_CORES, num_runs)) as pool:
                results = list(pool.map(self.run_single_with_convergence, experiments))
        else:
            print(f"\nEjecutando {num_runs} runs secuencialmente...")
            results = []
            for i, exp in enumerate(experiments):
                print(f"  Run {i+1}/{num_runs}...", end=" ")
                result = self.run_single_with_convergence(exp)
                results.append(result)
                print(f"Fitness: {result['best_fitness']:.2e}")

        total_time = time.time() - start_time

        # Guardar resultados
        filename = self.save_results(results, func_name, chaotic_map, diversity_metric,
                                     bayes_threshold, max_iters)

        # Estadísticas
        fitness_values = [r['best_fitness'] for r in results if r['status'] == 'success']

        print(f"\n{'=' * 70}")
        print(f"RESULTADOS")
        print(f"{'=' * 70}")
        print(f"  Mejor fitness:  {np.min(fitness_values):.6e}")
        print(f"  Peor fitness:   {np.max(fitness_values):.6e}")
        print(f"  Media:          {np.mean(fitness_values):.6e}")
        print(f"  Mediana:        {np.median(fitness_values):.6e}")
        print(f"  Std:            {np.std(fitness_values):.6e}")
        print(f"  Tiempo total:   {total_time:.2f}s")
        print(f"\nArchivo guardado: {filename}")
        print("=" * 70)

        return {
            'results': results,
            'filename': filename,
            'stats': {
                'min': np.min(fitness_values),
                'max': np.max(fitness_values),
                'mean': np.mean(fitness_values),
                'median': np.median(fitness_values),
                'std': np.std(fitness_values)
            }
        }

    def run_multiple(self, experiments_list, parallel=True):
        """
        Ejecuta múltiples combinaciones de experimentos.

        Args:
            experiments_list: Lista de tuplas (func_name, chaotic_map, diversity_metric)
            parallel: Si ejecutar en paralelo

        Returns:
            dict con resultados por combinación
        """
        all_results = {}

        for i, (func_name, chaotic_map, diversity_metric) in enumerate(experiments_list, 1):
            print(f"\n{'#' * 70}")
            print(f"# EXPERIMENTO {i}/{len(experiments_list)}")
            print(f"# {func_name} + {chaotic_map} + {diversity_metric}")
            print(f"{'#' * 70}")

            result = self.run_single(func_name, chaotic_map, diversity_metric, parallel=parallel)
            all_results[(func_name, chaotic_map, diversity_metric)] = result

        return all_results

    def save_results(self, results, func_name, chaotic_map, diversity_metric,
                     bayes_threshold, max_iters):
        """
        Guarda resultados en Excel con múltiples hojas.

        Hojas:
        - Summary: Resumen de fitness final por run
        - Convergence: Historial de convergencia (iteración × run)
        - Metadata: Información del experimento
        """
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"convergence_{func_name}_{chaotic_map}_{diversity_metric}_{timestamp}.xlsx"
        filepath = self.output_dir / filename

        # Preparar datos
        num_runs = len(results)
        max_iters_actual = max(len(r['convergence']) for r in results if r['convergence'])

        # Sheet 1: Summary
        summary_data = {
            'Run': [r['run'] + 1 for r in results],
            'Seed': [r['seed'] for r in results],
            'Best_Fitness': [r['best_fitness'] for r in results],
            'Execution_Time': [r['execution_time'] for r in results],
            'Status': [r['status'] for r in results]
        }
        df_summary = pd.DataFrame(summary_data)

        # Sheet 2: Convergence (cada columna es un run, cada fila es una iteración)
        convergence_data = {}
        for r in results:
            run_num = r['run'] + 1
            conv = r['convergence'] if r['convergence'] else [float('nan')] * max_iters_actual
            # Pad si es necesario
            if len(conv) < max_iters_actual:
                conv = conv + [conv[-1]] * (max_iters_actual - len(conv))
            convergence_data[f'Run_{run_num}'] = conv

        df_convergence = pd.DataFrame(convergence_data)
        df_convergence.index = range(1, max_iters_actual + 1)
        df_convergence.index.name = 'Iteration'

        # Sheet 3: Metadata
        metadata = {
            'Parameter': ['Function', 'Chaotic_Map', 'Diversity_Metric',
                         'Bayes_Threshold', 'Max_Iterations', 'Population_Size',
                         'Num_Runs', 'Timestamp', 'Algorithm'],
            'Value': [func_name, chaotic_map, diversity_metric,
                     bayes_threshold, max_iters, self.DEFAULT_POP_SIZE,
                     num_runs, timestamp, 'Black Widow Optimization']
        }
        df_metadata = pd.DataFrame(metadata)

        # Sheet 4: Statistics por iteración
        stats_data = {
            'Iteration': range(1, max_iters_actual + 1),
            'Mean': df_convergence.mean(axis=1),
            'Std': df_convergence.std(axis=1),
            'Min': df_convergence.min(axis=1),
            'Max': df_convergence.max(axis=1),
            'Median': df_convergence.median(axis=1)
        }
        df_stats = pd.DataFrame(stats_data)

        # Guardar Excel
        with pd.ExcelWriter(filepath, engine='openpyxl') as writer:
            df_summary.to_excel(writer, sheet_name='Summary', index=False)
            df_convergence.to_excel(writer, sheet_name='Convergence')
            df_stats.to_excel(writer, sheet_name='Stats_Per_Iteration', index=False)
            df_metadata.to_excel(writer, sheet_name='Metadata', index=False)

        print(f"\nArchivo guardado: {filepath}")
        print(f"  - Summary: Fitness final por run")
        print(f"  - Convergence: Historial completo ({max_iters_actual} iteraciones × {num_runs} runs)")
        print(f"  - Stats_Per_Iteration: Media, Std, Min, Max por iteración")
        print(f"  - Metadata: Configuración del experimento")

        return filepath


def main():
    """
    Ejemplo de uso del ConvergenceRunner.
    """
    # Crear runner
    runner = ConvergenceRunner(output_dir="convergence_results")

    # Definir experimentos a ejecutar (basados en análisis estadístico)
    experiments = [
        # BWO mejores casos
        ("F26", "tent", "yule"),           # 142% mejora, p=0.045
        ("F26", "circle", "russellrao"),   # 121% mejora, p=0.036
        ("F26", "tent", "rogerstanimoto"), # 86% mejora, p=0.050
    ]

    # Ejecutar un solo experimento de ejemplo
    print("\n" + "=" * 70)
    print("EJECUTANDO EXPERIMENTO DE EJEMPLO")
    print("=" * 70)

    # Ejecutar solo el primero como demo (puedes cambiar num_runs para pruebas)
    result = runner.run_single(
        func_name="F26",
        chaotic_map="tent",
        diversity_metric="yule",
        num_runs=5,  # Reducido para demo, cambiar a 30 para producción
        max_iters=100,  # Reducido para demo, cambiar a 1000 para producción
    )

    print("\nPara ejecutar todos los experimentos, modifica main() o usa:")
    print("  runner.run_multiple(experiments)")


if __name__ == "__main__":
    # Configurar multiprocessing
    mp.set_start_method('spawn', force=True)
    main()
