import numpy as np
import random

class Metaheuristic:
    def __init__(self, problem):
        """
        Inicializa la metaheurística Manta Ray Foraging Optimization.
        """
        self.problem = problem

    def optimize(self, max_iters=1000, pop_size=30, a=2):
        """
        Proceso principal del Manta Ray Foraging Optimization.
        
        Parámetros:
        - max_iters: Número máximo de iteraciones
        - pop_size: Tamaño de la población  
        - a: Parámetro de referencia (no se usa en MRFO pero mantenemos compatibilidad)
        """
        # Inicializar población
        population = self.problem.initialize_population(pop_size)
        fitness_values = np.array([self.problem.fitness(ind) for ind in population])
        
        # Encontrar la mejor solución inicial
        best_idx = np.argmin(fitness_values)
        best_solution = population[best_idx].copy()
        best_fitness = fitness_values[best_idx]
        
        for iteration in range(max_iters):
            # Parámetros del algoritmo MRFO
            beta = 2 * np.exp(random.random() * iteration / max_iters) * np.sin(2 * np.pi * random.random())
            
            for i in range(pop_size):
                # Seleccionar estrategia de forrajeo basada en la iteración
                if iteration % 3 == 0:
                    # Cyclone Foraging
                    for j in range(self.problem.dim):
                        if j == 0:
                            population[i][j] = random.random() * (best_solution[j] - population[i][j]) + best_solution[j]
                        else:
                            population[i][j] = random.random() * (population[i][j-1] - population[i][j]) + best_solution[j]
                        
                        population[i][j] = best_solution[j] + beta * (best_solution[j] - population[i][j])
                
                elif iteration % 3 == 1:
                    # Chain Foraging
                    for j in range(self.problem.dim):
                        if i == 0:
                            if random.random() < 0.4:
                                population[i][j] = random.random() * (best_solution[j] - population[i][j]) + best_solution[j]
                            else:
                                population[i][j] = random.random() * (population[i][j] - best_solution[j]) + best_solution[j]
                        else:
                            if random.random() < 0.4:
                                population[i][j] = random.random() * (population[i-1][j] - population[i][j]) + population[i-1][j]
                            else:
                                population[i][j] = random.random() * (population[i][j] - population[i-1][j]) + population[i-1][j]
                
                else:
                    # Somersault Foraging
                    S = random.random()
                    for j in range(self.problem.dim):
                        population[i][j] = population[i][j] + S * (random.random() * best_solution[j] - random.random() * population[i][j])
                
                # Aplicar restricciones de límites
                population[i], _ = self.problem.set_array_in_bounds(population[i], population[i].copy())
                
                # Evaluar nueva fitness
                new_fitness = self.problem.fitness(population[i])
                
                # Actualizar si es mejor
                if new_fitness < fitness_values[i]:
                    fitness_values[i] = new_fitness
                    
                    # Actualizar mejor solución global
                    if new_fitness < best_fitness:
                        best_fitness = new_fitness
                        best_solution = population[i].copy()
            
            # Mostrar progreso cada 100 iteraciones
            if iteration % 100 == 0:
                print(f"Iteración {iteration}: Mejor fitness = {best_fitness:.6f}")
        
        return best_solution, best_fitness