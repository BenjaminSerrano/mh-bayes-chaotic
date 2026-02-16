from CEC2017 import CEC2017
from metaheuristic import Metaheuristic
from metric import Metric
import numpy as np
import pandas as pd
import time
from datetime import datetime

class Main:
    @staticmethod
    def run():
        # Configuración
        NUM_RUNS = 30
        functions = [f"F{i}" for i in range(1, 31)]  # F1 a F30

        # Lista de mapas caóticos disponibles
        chaotic_maps = [
            "chebyshev", "circle", "gauss", "intermittency", "iterative",
            "liebovitch", "logistic", "piecewise", "sawtooth", "sine",
            "singer", "sinusoidal", "tent"
        ]

        # Diversidad (bayes_threshold) - puedes modificar este valor según necesites
        diversity = 0.5

        print(f"Iniciando pruebas automatizadas para todos los mapas caóticos")
        print(f"Diversidad configurada: {diversity}")
        print(f"Mapas caóticos a probar: {len(chaotic_maps)}")
        print(f"Funciones por mapa: F1 a F30 ({NUM_RUNS} ejecuciones cada una)")

        # Iterar sobre cada mapa caótico
        for map_idx, chaotic_map in enumerate(chaotic_maps):
            print(f"\n🔄 Ejecutando con mapa caótico: {chaotic_map} ({map_idx + 1}/{len(chaotic_maps)})")

            # Estructura para almacenar todos los resultados de este mapa
            all_results = []

            # Ejecutar cada función con el mapa caótico actual
            for func_idx, problem_name in enumerate(functions):
                print(f"  Función {problem_name} ({func_idx + 1}/30) - Mapa: {chaotic_map}")

                # Listas para almacenar resultados de esta función
                function_results = {
                    'function': problem_name,
                    'fitness_values': [],
                    'execution_times': [],
                    'solutions': []
                }

                # Ejecutar el algoritmo 30 veces para esta función
                for run in range(NUM_RUNS):

                    try:
                        # Crear instancia del problema CEC2017
                        problem = CEC2017(problem_name)

                        # Crear instancia de la metaheurística con el mapa caótico actual
                        metric = Metric()
                        metaheuristic = Metaheuristic(problem, metric, diversity, chaotic_map=chaotic_map)

                        # Medir tiempo de ejecución
                        start_time = time.time()

                        # Ejecutar optimización
                        best_solution, best_fitness = metaheuristic.optimize()

                        # Calcular tiempo de ejecución
                        end_time = time.time()
                        execution_time = end_time - start_time

                        # Almacenar resultados
                        function_results['fitness_values'].append(best_fitness)
                        function_results['execution_times'].append(execution_time)
                        function_results['solutions'].append(best_solution)


                    except Exception as e:
                        # En caso de error, agregar valores por defecto
                        print(f"    ❌ Error en {problem_name} run {run+1}: {str(e)}")
                        function_results['fitness_values'].append(float('inf'))
                        function_results['execution_times'].append(0.0)
                        function_results['solutions'].append([])

                # Almacenar resultados de esta función
                all_results.append(function_results)


            # Exportar resultados de este mapa caótico a Excel
            Main.export_to_excel(all_results, diversity, chaotic_map)

            print(f"✅ Mapa {chaotic_map} completado. Resultados guardados en Excel.")

        print(f"\n🎉 Todas las pruebas completadas para los {len(chaotic_maps)} mapas caóticos!")


    @staticmethod
    def export_to_excel(all_results, diversity, chaotic_map):
        """Exporta todos los resultados a un archivo Excel con nombre específico"""
        try:
            # Crear un timestamp para el nombre del archivo
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f'pso_modified_diversity_{diversity}_map_{chaotic_map}_{timestamp}.xlsx'

            # Crear matriz con funciones como filas y ejecuciones como columnas
            matrix_organized = {}
            num_runs = len(all_results[0]['fitness_values']) if all_results else 0

            for result in all_results:
                function_name = result['function']
                matrix_organized[function_name] = result['fitness_values']

            df_matrix = pd.DataFrame(matrix_organized).T  # Transponer para tener funciones como filas
            df_matrix.columns = [f'Run_{i+1}' for i in range(num_runs)]
            df_matrix.to_excel(filename, index=True)

            print(f"  📁 Archivo Excel creado: {filename}")
            return filename

        except Exception as e:
            print(f"  ❌ Error creando Excel: {str(e)}")
            return None

    @staticmethod
    def show_statistics(fitness_values, times, problem_name):
        """Muestra estadísticas de las 30 ejecuciones"""
        fitness_array = np.array(fitness_values)
        times_array = np.array(times)

        print(f"\n{'=' * 60}")
        print(f"    ESTADÍSTICAS FINALES - CEC2017 {problem_name}")
        print(f"{'=' * 60}")

        # Estadísticas de fitness
        print(f"\n📊 ESTADÍSTICAS DE FITNESS:")
        print(f"   Mejor fitness:      {np.min(fitness_array):.6f}")
        print(f"   Peor fitness:       {np.max(fitness_array):.6f}")
        print(f"   Fitness promedio:   {np.mean(fitness_array):.6f}")
        print(f"   Mediana:           {np.median(fitness_array):.6f}")
        print(f"   Desviación std:    {np.std(fitness_array):.6f}")
        print(f"   Varianza:          {np.var(fitness_array):.6f}")

        # Estadísticas de tiempo
        print(f"\n⏱️  ESTADÍSTICAS DE TIEMPO:")
        print(f"   Tiempo promedio:   {np.mean(times_array):.2f}s")
        print(f"   Tiempo mínimo:     {np.min(times_array):.2f}s")
        print(f"   Tiempo máximo:     {np.max(times_array):.2f}s")
        print(f"   Tiempo total:      {np.sum(times_array):.2f}s")

        # Percentiles
        print(f"\n📈 PERCENTILES DE FITNESS:")
        print(f"   P25 (Q1):          {np.percentile(fitness_array, 25):.6f}")
        print(f"   P50 (Q2):          {np.percentile(fitness_array, 50):.6f}")
        print(f"   P75 (Q3):          {np.percentile(fitness_array, 75):.6f}")
        print(f"   P90:               {np.percentile(fitness_array, 90):.6f}")
        print(f"   P95:               {np.percentile(fitness_array, 95):.6f}")

        print(f"\n{'=' * 60}")

    @staticmethod
    def show_best_results(fitness_values, solutions):
        """Muestra los mejores resultados obtenidos"""
        fitness_array = np.array(fitness_values)

        # Encontrar los índices de los mejores resultados
        best_idx = np.argmin(fitness_array)
        worst_idx = np.argmax(fitness_array)

        print(f"\n🏆 MEJOR RESULTADO (Ejecución #{best_idx + 1}):")
        print(f"   Fitness: {fitness_values[best_idx]:.6f}")
        print(f"   Solución: {solutions[best_idx][:5]}... (mostrando primeros 5 valores)")

        print(f"\n🔻 PEOR RESULTADO (Ejecución #{worst_idx + 1}):")
        print(f"   Fitness: {fitness_values[worst_idx]:.6f}")
        print(f"   Solución: {solutions[worst_idx][:5]}... (mostrando primeros 5 valores)")

        # Contar cuántas ejecuciones lograron fitness por debajo de ciertos umbrales
        print(f"\n📊 DISTRIBUCIÓN DE RESULTADOS:")
        for threshold in [1000, 500, 100, 50, 10]:
            count = np.sum(fitness_array < threshold)
            percentage = (count / len(fitness_array)) * 100
            print(f"   Fitness < {threshold:4d}: {count:2d}/{len(fitness_array)} ({percentage:5.1f}%)")

if __name__ == "__main__":
    Main.run()
