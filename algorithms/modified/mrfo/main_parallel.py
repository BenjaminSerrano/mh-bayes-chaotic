from CEC2017 import CEC2017
from metaheuristic import Metaheuristic
from metric import Metric
import numpy as np
import pandas as pd
import time
from datetime import datetime
import multiprocessing as mp
from functools import partial


class MainParallel:
    """
    Versión paralelizada de Main para ejecutar experimentos Mantaraya Modified
    con semillas determinísticas y exportación completa de resultados.
    """

    # Configuración de paralelización
    NUM_CORES = 12  # Número de cores a utilizar

    @staticmethod
    def run_single_experiment(params):
        """
        Ejecuta un experimento individual (un run de una función con un mapa caótico).

        Args:
            params: tupla con (chaotic_map, function_name, run_number, bayes_threshold, seed, diversity_metric)

        Returns:
            dict con resultados del experimento
        """
        chaotic_map, func_name, run_num, bayes_threshold, seed, diversity_metric = params

        try:
            # Establecer semilla para reproducibilidad
            np.random.seed(seed)

            # Crear instancia del problema CEC2017
            problem = CEC2017(func_name)

            # Crear instancia de la métrica y metaheurística
            metric = Metric()
            metaheuristic = Metaheuristic(problem, metric, bayes_threshold,
                                         chaotic_map=chaotic_map,
                                         diversity_metric=diversity_metric)

            # Medir tiempo de ejecución
            start_time = time.time()

            # Ejecutar optimización
            best_solution, best_fitness = metaheuristic.optimize()

            # Calcular tiempo de ejecución
            execution_time = time.time() - start_time

            return {
                'chaotic_map': chaotic_map,
                'function': func_name,
                'run': run_num,
                'seed': seed,
                'diversity_metric': diversity_metric,
                'fitness': best_fitness,
                'execution_time': execution_time,
                'solution': best_solution,
                'status': 'success'
            }

        except Exception as e:
            # En caso de error, retornar valores por defecto
            return {
                'chaotic_map': chaotic_map,
                'function': func_name,
                'run': run_num,
                'seed': seed,
                'diversity_metric': diversity_metric,
                'fitness': float('inf'),
                'execution_time': 0.0,
                'solution': [],
                'status': f'error: {str(e)}'
            }

    @staticmethod
    def generate_deterministic_seed(chaotic_map, func_name, run_num):
        """
        Genera una semilla determinística basada en los parámetros del experimento.

        Args:
            chaotic_map: nombre del mapa caótico
            func_name: nombre de la función (ej: "F1")
            run_num: número de run (0-29)

        Returns:
            int: semilla determinística
        """
        # Crear string único para este experimento
        unique_string = f"{chaotic_map}_{func_name}_{run_num}"

        # Generar hash y convertir a semilla válida (0 a 2^32-1)
        seed = hash(unique_string) % (2**32)

        return seed

    @staticmethod
    def run():
        """
        Ejecuta todos los experimentos en paralelo utilizando multiprocessing.
        """
        # Configuración
        NUM_RUNS = 30
        functions = [f"F{i}" for i in range(1, 31)]  # F1 a F30

        # Lista de mapas caóticos disponibles
        chaotic_maps = [
            "chebyshev", "circle", "gauss", "intermittency", "iterative",
            "liebovitch", "logistic", "piecewise", "sawtooth", "sine",
            "singer", "sinusoidal", "tent"
        ]

        # Bayes threshold y métrica de diversidad
        bayes_threshold = 0.5
        diversity_metric = "dimensionwise_enhanced"

        print("=" * 80)
        print(f"EJECUCIÓN PARALELA - MANTARAYA MODIFIED")
        print("=" * 80)
        print(f"\nConfiguración:")
        print(f"   Bayes threshold: {bayes_threshold}")
        print(f"   Métrica de diversidad: {diversity_metric}")
        print(f"   Mapas caóticos: {len(chaotic_maps)}")
        print(f"   Funciones por mapa: F1 a F30")
        print(f"   Runs por función: {NUM_RUNS}")
        print(f"   Cores utilizados: {MainParallel.NUM_CORES}")

        total_experiments = len(chaotic_maps) * len(functions) * NUM_RUNS
        print(f"\nTotal de experimentos: {total_experiments:,}")
        print(f"   ({len(chaotic_maps)} mapas x {len(functions)} funciones x {NUM_RUNS} runs)")

        # Generar lista de todos los experimentos con semillas determinísticas
        print(f"\nGenerando lista de experimentos con semillas determinísticas...")
        all_experiments = []

        for chaotic_map in chaotic_maps:
            for func_name in functions:
                for run in range(NUM_RUNS):
                    # Generar semilla determinística
                    seed = MainParallel.generate_deterministic_seed(chaotic_map, func_name, run)

                    # Agregar experimento a la lista
                    all_experiments.append((chaotic_map, func_name, run, bayes_threshold, seed, diversity_metric))

        print(f"{len(all_experiments):,} experimentos generados")

        # Ejecutar experimentos en paralelo
        print(f"\nIniciando ejecución paralela con {MainParallel.NUM_CORES} cores...")
        print(f"\n{'=' * 80}\n")

        start_total = time.time()

        # Crear pool de workers
        with mp.Pool(processes=MainParallel.NUM_CORES) as pool:
            # Ejecutar todos los experimentos en paralelo
            results = []

            for i, result in enumerate(pool.imap_unordered(MainParallel.run_single_experiment,
                                                            all_experiments), 1):
                results.append(result)

                # Mostrar progreso cada 100 experimentos
                if i % 100 == 0 or i == total_experiments:
                    elapsed = time.time() - start_total
                    progress = (i / total_experiments) * 100
                    rate = i / elapsed if elapsed > 0 else 0
                    eta = (total_experiments - i) / rate if rate > 0 else 0

                    print(f"Progreso: {i:,}/{total_experiments:,} ({progress:.1f}%) | "
                          f"Velocidad: {rate:.1f} exp/s | "
                          f"ETA: {eta/3600:.1f}h | "
                          f"Transcurrido: {elapsed/3600:.1f}h")

        total_time = time.time() - start_total

        print(f"\n{'=' * 80}")
        print(f"TODOS LOS EXPERIMENTOS COMPLETADOS")
        print(f"{'=' * 80}")
        print(f"Tiempo total: {total_time/3600:.2f} horas ({total_time/60:.1f} minutos)")
        print(f"Velocidad promedio: {total_experiments/total_time:.2f} experimentos/segundo")

        # Agrupar resultados por mapa caótico
        print(f"\nAgrupando resultados por mapa caótico...")
        results_by_map = {}

        for result in results:
            map_name = result['chaotic_map']
            if map_name not in results_by_map:
                results_by_map[map_name] = []
            results_by_map[map_name].append(result)

        # Exportar resultados para cada mapa caótico
        print(f"\nExportando resultados a archivos Excel...")

        for map_idx, (chaotic_map, map_results) in enumerate(results_by_map.items(), 1):
            print(f"\nExportando mapa {chaotic_map} ({map_idx}/{len(chaotic_maps)})...")
            div_metric = map_results[0]['diversity_metric'] if map_results else diversity_metric
            MainParallel.export_to_excel(map_results, bayes_threshold, chaotic_map, div_metric)

        print(f"\n{'=' * 80}")
        print(f"PROCESO COMPLETADO - TODOS LOS RESULTADOS GUARDADOS")
        print(f"{'=' * 80}")
        print(f"\nArchivos generados: {len(chaotic_maps)} archivos Excel")
        print(f"   (uno por cada mapa caótico en el directorio actual)")

    @staticmethod
    def export_to_excel(map_results, bayes_threshold, chaotic_map, diversity_metric="dimensionwise_enhanced"):
        """
        Exporta resultados de un mapa caótico a un archivo Excel con múltiples sheets.

        Args:
            map_results: lista de resultados para este mapa caótico
            bayes_threshold: valor de bayes threshold utilizado
            chaotic_map: nombre del mapa caótico
            diversity_metric: métrica de diversidad usada
        """
        try:
            # Crear timestamp para el nombre del archivo
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f'mantaraya_modified_bayes_{bayes_threshold}_metric_{diversity_metric}_map_{chaotic_map}_{timestamp}.xlsx'

            # Organizar datos por función
            functions_data = {}

            for result in map_results:
                func_name = result['function']

                if func_name not in functions_data:
                    functions_data[func_name] = {
                        'fitness': [],
                        'seeds': [],
                        'times': [],
                        'runs': []
                    }

                run_num = result['run']
                functions_data[func_name]['runs'].append(run_num)
                functions_data[func_name]['fitness'].append(result['fitness'])
                functions_data[func_name]['seeds'].append(result['seed'])
                functions_data[func_name]['times'].append(result['execution_time'])

            # Ordenar por número de run para cada función
            for func_name in functions_data:
                data = functions_data[func_name]
                # Crear lista de tuplas (run, fitness, seed, time)
                combined = list(zip(data['runs'], data['fitness'], data['seeds'], data['times']))
                # Ordenar por número de run
                combined_sorted = sorted(combined, key=lambda x: x[0])
                # Desempaquetar
                data['runs'], data['fitness'], data['seeds'], data['times'] = zip(*combined_sorted)
                # Convertir de vuelta a listas
                functions_data[func_name]['fitness'] = list(data['fitness'])
                functions_data[func_name]['seeds'] = list(data['seeds'])
                functions_data[func_name]['times'] = list(data['times'])

            # Crear DataFrames para cada sheet
            num_runs = len(list(functions_data.values())[0]['fitness']) if functions_data else 30

            # Sheet 1: Fitness values
            fitness_data = {}
            for func_name in sorted(functions_data.keys(), key=lambda x: int(x[1:])):
                fitness_data[func_name] = functions_data[func_name]['fitness']

            df_fitness = pd.DataFrame(fitness_data).T
            df_fitness.columns = [f'Run_{i+1}' for i in range(num_runs)]

            # Sheet 2: Seeds
            seeds_data = {}
            for func_name in sorted(functions_data.keys(), key=lambda x: int(x[1:])):
                seeds_data[func_name] = functions_data[func_name]['seeds']

            df_seeds = pd.DataFrame(seeds_data).T
            df_seeds.columns = [f'Run_{i+1}' for i in range(num_runs)]

            # Sheet 3: Execution times
            times_data = {}
            for func_name in sorted(functions_data.keys(), key=lambda x: int(x[1:])):
                times_data[func_name] = functions_data[func_name]['times']

            df_times = pd.DataFrame(times_data).T
            df_times.columns = [f'Run_{i+1}' for i in range(num_runs)]

            # Exportar a Excel con múltiples sheets
            with pd.ExcelWriter(filename, engine='openpyxl') as writer:
                df_fitness.to_excel(writer, sheet_name='Fitness', index=True)
                df_seeds.to_excel(writer, sheet_name='Seeds', index=True)
                df_times.to_excel(writer, sheet_name='ExecutionTime', index=True)

            print(f"   Archivo creado: {filename}")
            print(f"      Sheet 'Fitness': Valores de fitness por función y run")
            print(f"      Sheet 'Seeds': Semillas utilizadas (reproducibilidad)")
            print(f"      Sheet 'ExecutionTime': Tiempos de ejecución (segundos)")

            return filename

        except Exception as e:
            print(f"   Error creando Excel para {chaotic_map}: {str(e)}")
            return None


    @staticmethod
    def run_all_metrics(metric_list=None, bayes_threshold=0.5):
        """
        Ejecuta experimentos para TODAS las métricas de diversidad automáticamente.

        Args:
            metric_list: Lista de métricas a probar. Si es None, usa las 11 métricas estándar.
            bayes_threshold: Umbral bayesiano a usar (default: 0.5, debe mantenerse constante)

        Ejemplo:
            MainParallel.run_all_metrics()  # 11 métricas por defecto
            MainParallel.run_all_metrics(["hamming", "jaccard", "yule"])  # 3 métricas
        """
        # Lista de métricas estándar (11 métricas)
        if metric_list is None:
            metric_list = [
                "hamming",
                "jaccard",
                "dimensionwise",
                "dimensionwise_enhanced",
                "dice",
                "kulsinski",
                "rogerstanimoto",
                "russellrao",
                "sokalmichener",
                "yule",
                "sokalsneath"
            ]

        print("=" * 80)
        print(f"EJECUCIÓN MULTI-MÉTRICA - MANTARAYA MODIFIED")
        print("=" * 80)
        print(f"\nConfiguración general:")
        print(f"   Métricas de diversidad a ejecutar: {len(metric_list)}")
        print(f"   Valores: {metric_list}")
        print(f"   Bayes threshold (constante): {bayes_threshold}")
        print(f"   Mapas caóticos por métrica: 13")
        print(f"   Funciones por mapa: 30 (F1-F30)")
        print(f"   Runs por función: 30")
        print(f"   Cores utilizados: {MainParallel.NUM_CORES}")

        total_experiments_per_metric = 13 * 30 * 30  # 11,700
        total_all_metrics = total_experiments_per_metric * len(metric_list)

        print(f"\nTotal de experimentos:")
        print(f"   Por métrica: {total_experiments_per_metric:,}")
        print(f"   TOTAL GENERAL: {total_all_metrics:,}")
        print("=" * 80)

        # Ejecutar cada métrica secuencialmente
        global_start_time = time.time()

        for metric_idx, diversity_metric in enumerate(metric_list, 1):
            print(f"\n{'=' * 80}")
            print(f"MÉTRICA {metric_idx}/{len(metric_list)}: {diversity_metric}")
            print(f"{'=' * 80}")

            metric_start_time = time.time()

            # Configuración para esta métrica
            NUM_RUNS = 30
            functions = [f"F{i}" for i in range(1, 31)]

            chaotic_maps = [
                "chebyshev", "circle", "gauss", "intermittency", "iterative",
                "liebovitch", "logistic", "piecewise", "sawtooth", "sine",
                "singer", "sinusoidal", "tent"
            ]

            # Generar todos los experimentos para esta métrica
            all_experiments = []
            for chaotic_map in chaotic_maps:
                for func_name in functions:
                    for run in range(NUM_RUNS):
                        seed = MainParallel.generate_deterministic_seed(chaotic_map, func_name, run)
                        all_experiments.append((chaotic_map, func_name, run, bayes_threshold, seed, diversity_metric))

            print(f"{len(all_experiments):,} experimentos generados para métrica {diversity_metric}")
            print(f"Ejecutando en paralelo con {MainParallel.NUM_CORES} cores...\n")

            # Ejecutar en paralelo
            with mp.Pool(processes=MainParallel.NUM_CORES) as pool:
                results = []
                for i, result in enumerate(pool.imap_unordered(MainParallel.run_single_experiment,
                                                                all_experiments), 1):
                    results.append(result)

                    # Mostrar progreso cada 100 experimentos
                    if i % 100 == 0 or i == len(all_experiments):
                        elapsed = time.time() - metric_start_time
                        progress = (i / len(all_experiments)) * 100
                        rate = i / elapsed if elapsed > 0 else 0
                        eta = (len(all_experiments) - i) / rate if rate > 0 else 0

                        print(f"Métrica {diversity_metric} | Progreso: {i:,}/{len(all_experiments):,} ({progress:.1f}%) | "
                              f"Velocidad: {rate:.1f} exp/s | ETA: {eta/3600:.1f}h")

            metric_elapsed = time.time() - metric_start_time

            # Agrupar resultados por mapa caótico
            results_by_map = {}
            for result in results:
                map_name = result['chaotic_map']
                if map_name not in results_by_map:
                    results_by_map[map_name] = []
                results_by_map[map_name].append(result)

            # Exportar resultados
            print(f"\nExportando resultados de métrica {diversity_metric}...")
            for chaotic_map, map_results in results_by_map.items():
                div_metric = map_results[0]['diversity_metric'] if map_results else diversity_metric
                MainParallel.export_to_excel(map_results, bayes_threshold, chaotic_map, div_metric)

            print(f"\nMÉTRICA {diversity_metric} COMPLETADA")
            print(f"Tiempo: {metric_elapsed/3600:.2f} horas")
            print(f"Archivos generados: {len(results_by_map)}")

            # Mostrar progreso global
            global_elapsed = time.time() - global_start_time
            remaining_metrics = len(metric_list) - metric_idx
            avg_time_per_metric = global_elapsed / metric_idx
            eta_global = remaining_metrics * avg_time_per_metric

            print(f"\nProgreso global: {metric_idx}/{len(metric_list)} métricas completadas")
            print(f"Tiempo total transcurrido: {global_elapsed/3600:.2f}h")
            print(f"ETA restante: {eta_global/3600:.1f}h")

        total_time = time.time() - global_start_time

        print(f"\n{'=' * 80}")
        print(f"TODAS LAS MÉTRICAS COMPLETADAS")
        print(f"{'=' * 80}")
        print(f"Métricas ejecutadas: {len(metric_list)}")
        print(f"Total archivos Excel generados: {len(metric_list) * 13}")
        print(f"Tiempo total: {total_time/3600:.2f} horas ({total_time/(3600*24):.2f} días)")
        print(f"Velocidad promedio: {total_all_metrics/total_time:.2f} experimentos/segundo")
        print(f"{'=' * 80}")


    @staticmethod
    def run_single(function_name, chaotic_map, diversity_metric, num_runs=30, bayes_threshold=0.5):
        """
        Ejecuta un experimento específico con una función, mapa caótico y métrica de diversidad.

        Args:
            function_name: Nombre de la función CEC2017 (ej: "F1", "F10", "F30")
            chaotic_map: Nombre del mapa caótico. Opciones:
                         chebyshev, circle, gauss, intermittency, iterative,
                         liebovitch, logistic, piecewise, sawtooth, sine,
                         singer, sinusoidal, tent
            diversity_metric: Métrica de diversidad. Opciones:
                              hamming, jaccard, dimensionwise, dimensionwise_enhanced,
                              dice, kulsinski, rogerstanimoto, russellrao,
                              sokalmichener, yule, sokalsneath
            num_runs: Número de ejecuciones independientes (default: 30)
            bayes_threshold: Umbral bayesiano (default: 0.5)

        Returns:
            dict con resultados del experimento

        Ejemplo:
            results = MainParallel.run_single("F1", "logistic", "hamming")
            results = MainParallel.run_single("F5", "tent", "jaccard", num_runs=10)
        """
        # Validar parámetros
        valid_maps = ["chebyshev", "circle", "gauss", "intermittency", "iterative",
                      "liebovitch", "logistic", "piecewise", "sawtooth", "sine",
                      "singer", "sinusoidal", "tent"]

        valid_metrics = ["hamming", "jaccard", "dimensionwise", "dimensionwise_enhanced",
                         "dice", "kulsinski", "rogerstanimoto", "russellrao",
                         "sokalmichener", "yule", "sokalsneath"]

        if chaotic_map not in valid_maps:
            print(f"Mapa caótico '{chaotic_map}' no válido.")
            print(f"   Opciones: {valid_maps}")
            return None

        if diversity_metric not in valid_metrics:
            print(f"Métrica '{diversity_metric}' no válida.")
            print(f"   Opciones: {valid_metrics}")
            return None

        print("=" * 80)
        print(f"EJECUCIÓN ESPECÍFICA - MANTARAYA MODIFIED")
        print("=" * 80)
        print(f"\nConfiguración:")
        print(f"   Función: {function_name}")
        print(f"   Mapa caótico: {chaotic_map}")
        print(f"   Métrica de diversidad: {diversity_metric}")
        print(f"   Bayes threshold: {bayes_threshold}")
        print(f"   Runs: {num_runs}")
        print(f"   Cores: {MainParallel.NUM_CORES}")
        print("=" * 80)

        # Generar experimentos
        all_experiments = []
        for run in range(num_runs):
            seed = MainParallel.generate_deterministic_seed(chaotic_map, function_name, run)
            all_experiments.append((chaotic_map, function_name, run, bayes_threshold, seed, diversity_metric))

        print(f"\nEjecutando {num_runs} runs en paralelo...\n")

        start_time = time.time()

        # Ejecutar en paralelo
        with mp.Pool(processes=min(MainParallel.NUM_CORES, num_runs)) as pool:
            results = list(pool.map(MainParallel.run_single_experiment, all_experiments))

        elapsed = time.time() - start_time

        # Calcular estadísticas
        fitness_values = [r['fitness'] for r in results]
        times = [r['execution_time'] for r in results]

        print(f"\nCOMPLETADO en {elapsed:.2f} segundos")
        print("=" * 80)
        print(f"RESULTADOS - {function_name} | {chaotic_map} | {diversity_metric}")
        print("=" * 80)
        print(f"\nEstadísticas de Fitness:")
        print(f"   Mejor (min):  {np.min(fitness_values):.6e}")
        print(f"   Peor (max):   {np.max(fitness_values):.6e}")
        print(f"   Promedio:     {np.mean(fitness_values):.6e}")
        print(f"   Mediana:      {np.median(fitness_values):.6e}")
        print(f"   Std:          {np.std(fitness_values):.6e}")
        print(f"\nTiempo promedio por run: {np.mean(times):.2f}s")
        print("=" * 80)

        # Retornar resultados completos
        return {
            'function': function_name,
            'chaotic_map': chaotic_map,
            'diversity_metric': diversity_metric,
            'bayes_threshold': bayes_threshold,
            'num_runs': num_runs,
            'fitness_values': fitness_values,
            'execution_times': times,
            'stats': {
                'min': np.min(fitness_values),
                'max': np.max(fitness_values),
                'mean': np.mean(fitness_values),
                'median': np.median(fitness_values),
                'std': np.std(fitness_values)
            },
            'total_time': elapsed,
            'raw_results': results
        }


if __name__ == "__main__":
    # Verificar que multiprocessing funcione correctamente
    mp.set_start_method('spawn', force=True)  # Recomendado para compatibilidad

    # Ejecutar experimentos en paralelo
    MainParallel.run()
