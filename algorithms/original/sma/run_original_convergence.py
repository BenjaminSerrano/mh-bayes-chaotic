"""
Script para ejecutar convergencia SMA Original
"""
import numpy as np
import pandas as pd
import time
from datetime import datetime
from pathlib import Path
import multiprocessing as mp

from CEC2017 import CEC2017


class MetaheuristicWithConvergence:
    """SMA Original con tracking de convergencia."""

    def __init__(self, problem):
        self.problem = problem

    def optimize(self, max_iters=1000, pop_size=100, a=2, p=0.03):
        population = self.problem.initialize_population(pop_size)
        best_solution = None
        best_fitness = float('inf')
        convergence = []

        for iteration in range(max_iters):
            fitness_scores = np.array([self.problem.fitness(ind) for ind in population])
            best_idx = np.argmin(fitness_scores)
            if fitness_scores[best_idx] < best_fitness:
                best_fitness = fitness_scores[best_idx]
                best_solution = population[best_idx]

            convergence.append(best_fitness)

            maturity_factor = iteration / max_iters
            a_current = a * (1 - maturity_factor)

            condition_values = np.array([np.tanh(abs(fitness_scores[i] - best_fitness))
                                       for i in range(pop_size)])

            for i in range(pop_size):
                r = np.random.rand()

                if r < p:
                    population[i] = self.random_foraging(population[i], iteration, max_iters)
                elif condition_values[i] < np.random.rand():
                    population[i] = self.move_towards_food(population[i], best_solution,
                                                         a_current, iteration, max_iters)
                else:
                    population[i] = self.slime_oscillation(population[i], population, i,
                                                         iteration, max_iters)

                population[i], _ = self.problem.set_array_in_bounds(population[i], population[i].copy())

        return best_solution, best_fitness, convergence

    def random_foraging(self, position, iteration, max_iters):
        if self.problem.variable_type == "R":
            exploration_factor = 1 - (iteration / max_iters)
            noise = np.random.normal(0, 0.1 * exploration_factor, len(position))
            return position + noise
        elif self.problem.variable_type in ["Z", "B"]:
            new_position = position.copy()
            num_changes = max(1, int(len(position) * 0.1 * (1 - iteration / max_iters)))
            for _ in range(num_changes):
                idx1, idx2 = np.random.choice(len(position), 2, replace=False)
                new_position[idx1], new_position[idx2] = new_position[idx2], new_position[idx1]
            return new_position
        return position

    def move_towards_food(self, position, best_position, a_param, iteration, max_iters):
        if self.problem.variable_type == "R":
            direction = best_position - position
            movement_strength = a_param * (1 - 0.3 * iteration / max_iters)

            if np.random.rand() < 0.5:
                return position + movement_strength * direction + np.random.uniform(-a_param, a_param, len(position))
            else:
                return position - movement_strength * direction + np.random.uniform(-a_param, a_param, len(position))
        elif self.problem.variable_type in ["Z", "B"]:
            new_position = position.copy()
            if np.random.rand() < 0.7:
                for i in range(len(position)):
                    if np.random.rand() < 0.3:
                        new_position[i] = best_position[i]
            return new_position
        return position

    def slime_oscillation(self, position, population, current_idx, iteration, max_iters):
        pop_size = len(population)
        indices = np.random.choice(pop_size, 2, replace=False)
        while current_idx in indices:
            indices = np.random.choice(pop_size, 2, replace=False)

        pos1, pos2 = population[indices[0]], population[indices[1]]

        if self.problem.variable_type == "R":
            oscillation_factor = 1 - (iteration / max_iters)

            if np.random.rand() < 0.5:
                return (pos1 + pos2) / 2 + np.random.uniform(-oscillation_factor, oscillation_factor, len(position))
            else:
                return np.random.uniform(-oscillation_factor, oscillation_factor, len(position)) * (pos1 - pos2) + pos1
        elif self.problem.variable_type in ["Z", "B"]:
            new_position = position.copy()
            for i in range(len(position)):
                if np.random.rand() < 0.5:
                    new_position[i] = pos1[i]
                else:
                    new_position[i] = pos2[i]
            return new_position
        return position


def run_single(params):
    func_name, run_num, seed, max_iters, pop_size = params

    try:
        np.random.seed(seed)
        problem = CEC2017(func_name)
        metaheuristic = MetaheuristicWithConvergence(problem)

        start_time = time.time()
        best_solution, best_fitness, convergence = metaheuristic.optimize(
            max_iters=max_iters, pop_size=pop_size
        )
        execution_time = time.time() - start_time

        return {
            'run': run_num,
            'seed': seed,
            'best_fitness': best_fitness,
            'convergence': convergence,
            'execution_time': execution_time,
            'status': 'success'
        }
    except Exception as e:
        return {
            'run': run_num,
            'seed': seed,
            'best_fitness': float('inf'),
            'convergence': [],
            'execution_time': 0.0,
            'status': f'error: {str(e)}'
        }


def main():
    func_name = "F13"
    num_runs = 30
    max_iters = 1000
    pop_size = 100

    print("=" * 70)
    print("CONVERGENCE RUNNER - Slime Mould Algorithm ORIGINAL")
    print("=" * 70)
    print(f"\nConfiguración:")
    print(f"  Función: {func_name}")
    print(f"  Max iteraciones: {max_iters}")
    print(f"  Población: {pop_size}")
    print(f"  Runs: {num_runs}")
    print("=" * 70)

    experiments = []
    for run in range(num_runs):
        seed = hash(f"original_{func_name}_{run}") % (2**32)
        experiments.append((func_name, run, seed, max_iters, pop_size))

    start_time = time.time()

    print(f"\nEjecutando {num_runs} runs en paralelo...")
    with mp.Pool(processes=10) as pool:
        results = list(pool.map(run_single, experiments))

    total_time = time.time() - start_time

    # Save results
    output_dir = Path("convergence_results")
    output_dir.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = f"convergence_{func_name}_ORIGINAL_{timestamp}.xlsx"
    filepath = output_dir / filename

    # Summary
    summary_data = {
        'Run': [r['run'] + 1 for r in results],
        'Seed': [r['seed'] for r in results],
        'Best_Fitness': [r['best_fitness'] for r in results],
        'Execution_Time': [r['execution_time'] for r in results],
        'Status': [r['status'] for r in results]
    }
    df_summary = pd.DataFrame(summary_data)

    # Convergence
    max_iters_actual = max(len(r['convergence']) for r in results if r['convergence'])
    convergence_data = {}
    for r in results:
        run_num = r['run'] + 1
        conv = r['convergence'] if r['convergence'] else [float('nan')] * max_iters_actual
        if len(conv) < max_iters_actual:
            conv = conv + [conv[-1]] * (max_iters_actual - len(conv))
        convergence_data[f'Run_{run_num}'] = conv

    df_convergence = pd.DataFrame(convergence_data)
    df_convergence.index = range(1, max_iters_actual + 1)
    df_convergence.index.name = 'Iteration'

    # Stats
    stats_data = {
        'Iteration': range(1, max_iters_actual + 1),
        'Mean': df_convergence.mean(axis=1),
        'Std': df_convergence.std(axis=1),
        'Min': df_convergence.min(axis=1),
        'Max': df_convergence.max(axis=1),
        'Median': df_convergence.median(axis=1)
    }
    df_stats = pd.DataFrame(stats_data)

    # Metadata
    metadata = {
        'Parameter': ['Function', 'Max_Iterations', 'Population_Size', 'Num_Runs', 'Timestamp', 'Algorithm'],
        'Value': [func_name, max_iters, pop_size, num_runs, timestamp, 'Slime Mould Algorithm ORIGINAL']
    }
    df_metadata = pd.DataFrame(metadata)

    with pd.ExcelWriter(filepath, engine='openpyxl') as writer:
        df_summary.to_excel(writer, sheet_name='Summary', index=False)
        df_convergence.to_excel(writer, sheet_name='Convergence')
        df_stats.to_excel(writer, sheet_name='Stats_Per_Iteration', index=False)
        df_metadata.to_excel(writer, sheet_name='Metadata', index=False)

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
    print(f"\nArchivo guardado: {filepath}")
    print("=" * 70)
    print("\n✅ SMA Original F27 completado!")


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
