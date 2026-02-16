from CEC2017 import CEC2017
from metaheuristic import Metaheuristic
from metric import Metric
import numpy as np
import time

class Main:
    @staticmethod
    def run():
        # Configuración
        NUM_RUNS = 30
        problem_name = "F30"
        
        print(f"=== EJECUCIÓN AUTOMATIZADA DE SLIME MOULD ALGORITHM ===")
        print(f"Problema: CEC2017 {problem_name}")
        print(f"Número de ejecuciones: {NUM_RUNS}")
        print(f"=" * 50)
        
        # Listas para almacenar resultados
        all_best_fitness = []
        all_best_solutions = []
        execution_times = []
        
        # Ejecutar el algoritmo 30 veces
        for run in range(NUM_RUNS):
            print(f"\n--- Ejecución {run + 1}/{NUM_RUNS} ---")
            
            # Crear instancia del problema CEC2017
            problem = CEC2017(problem_name)
            
            # Crear instancia de la metaheurística
            metric = Metric()
            bayes_threshold = 0.5  # Valor de umbral bayesiano
            metaheuristic = Metaheuristic(problem, metric, bayes_threshold, chaotic_map="logistic")
            
            # Medir tiempo de ejecución
            start_time = time.time()
            
            # Ejecutar optimización
            best_solution, best_fitness = metaheuristic.optimize()
            
            # Calcular tiempo de ejecución
            end_time = time.time()
            execution_time = end_time - start_time
            
            # Almacenar resultados
            all_best_fitness.append(best_fitness)
            all_best_solutions.append(best_solution)
            execution_times.append(execution_time)
            
            # Mostrar resultado de esta ejecución
            print(f"Mejor fitness: {best_fitness:.6f}")
            print(f"Tiempo: {execution_time:.2f}s")
        
        # Calcular estadísticas
        Main.show_statistics(all_best_fitness, execution_times, problem_name)
        
        # Mostrar mejores resultados
        Main.show_best_results(all_best_fitness, all_best_solutions)
    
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