from CEC2017 import CEC2017
from metaheuristic import Metaheuristic
from metric import Metric
import numpy as np
import time
import pandas as pd
from datetime import datetime

class Main:
    @staticmethod
    def run():
        # Configuración
        NUM_RUNS = 1
        functions = [f"F{i}" for i in range(1, 31)]  # F1 a F30
        
        print(f"Iniciando pruebas automatizadas: F1 a F30 (30 ejecuciones cada una)")
        
        # Estructura para almacenar todos los resultados
        all_results = []
        
        # Ejecutar cada función
        for func_idx, problem_name in enumerate(functions):
            print(f"Ejecutando función {problem_name} ({func_idx + 1}/30)...")
            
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
                    
                    # Crear instancia de la metaheurística
                    metric = Metric()
                    bayes_threshold = 0.5
                    metaheuristic = Metaheuristic(problem, metric, bayes_threshold, chaotic_map="chebyshev")
                    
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
                    function_results['fitness_values'].append(float('inf'))
                    function_results['execution_times'].append(0.0)
                    function_results['solutions'].append([])
            
            # Almacenar resultados de esta función
            all_results.append(function_results)
            
        
        # Exportar todos los resultados a Excel
        Main.export_to_excel(all_results)
        
        print("✅ Todas las pruebas completadas. Resultados guardados en Excel.")
    
    
    @staticmethod
    def export_to_excel(all_results):
        """Exporta todos los resultados a un archivo Excel"""
        try:
            # Crear un timestamp para el nombre del archivo
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f'black_widow_results_{timestamp}.xlsx'
            
            # Crear matriz con funciones como filas y ejecuciones como columnas
            matrix_organized = {}
            num_runs = len(all_results[0]['fitness_values']) if all_results else 0
            
            for result in all_results:
                function_name = result['function']
                matrix_organized[function_name] = result['fitness_values']
            
            df_matrix = pd.DataFrame(matrix_organized).T  # Transponer para tener funciones como filas
            df_matrix.columns = [f'Run_{i+1}' for i in range(num_runs)]
            df_matrix.to_excel(filename, index=True)
            
            print(f"Archivo Excel creado: {filename}")
            return filename
            
        except Exception as e:
            print(f"Error creando Excel: {str(e)}")
            return None

if __name__ == "__main__":
    Main.run()