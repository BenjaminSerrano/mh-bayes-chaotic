import numpy as np

class Metaheuristic:
    def __init__(self, problem):
        """
        Inicializa el Algoritmo Genético.
        """
        self.problem = problem

    def optimize(self, max_iters=1000, pop_size=100, crossover_rate=0.8, mutation_rate=0.1, elitism_rate=0.1):
        """
        Proceso principal del Algoritmo Genético con selección por torneo,
        cruzamiento y mutación.
        
        Parámetros:
        - max_iters: Número máximo de generaciones
        - pop_size: Tamaño de la población
        - crossover_rate: Probabilidad de cruzamiento
        - mutation_rate: Probabilidad de mutación
        - elitism_rate: Porcentaje de élite que pasa a la siguiente generación
        """
        # Inicializar población
        population = self.problem.initialize_population(pop_size)
        best_solution = None
        best_fitness = float('inf')

        for generation in range(max_iters):
            # Evaluar fitness de toda la población
            fitness_scores = np.array([self.problem.fitness(ind) for ind in population])
            
            # Actualizar mejor solución
            best_idx = np.argmin(fitness_scores)
            if fitness_scores[best_idx] < best_fitness:
                best_fitness = fitness_scores[best_idx]
                best_solution = population[best_idx].copy()

            # Elitismo: mantener los mejores individuos
            elite_size = max(1, int(elitism_rate * pop_size))
            elite_indices = np.argsort(fitness_scores)[:elite_size]
            elite = population[elite_indices].copy()

            # Crear nueva población
            new_population = []
            
            # Agregar élite
            for individual in elite:
                new_population.append(individual.copy())

            # Generar el resto de la población mediante selección, cruzamiento y mutación
            while len(new_population) < pop_size:
                # Selección por torneo
                parent1 = self.tournament_selection(population, fitness_scores)
                parent2 = self.tournament_selection(population, fitness_scores)

                # Cruzamiento
                if np.random.rand() < crossover_rate:
                    child1, child2 = self.crossover(parent1, parent2)
                else:
                    child1, child2 = parent1.copy(), parent2.copy()

                # Mutación
                child1 = self.mutate(child1, mutation_rate)
                child2 = self.mutate(child2, mutation_rate)

                # Agregar hijos a la nueva población
                new_population.append(child1)
                if len(new_population) < pop_size:
                    new_population.append(child2)

            # Actualizar población
            population = np.array(new_population[:pop_size])

        return best_solution, best_fitness

    def tournament_selection(self, population, fitness_scores, tournament_size=3):
        """
        Selección por torneo: selecciona el mejor individuo de un subconjunto aleatorio.
        """
        # Seleccionar individuos aleatorios para el torneo
        tournament_indices = np.random.choice(len(population), tournament_size, replace=False)
        tournament_fitness = fitness_scores[tournament_indices]
        
        # Retornar el mejor del torneo
        winner_idx = tournament_indices[np.argmin(tournament_fitness)]
        return population[winner_idx].copy()

    def crossover(self, parent1, parent2):
        """
        Operador de cruzamiento según el tipo de variable del problema.
        """
        if self.problem.variable_type == "R":
            # Cruzamiento aritmético para variables reales
            alpha = np.random.rand()
            child1 = alpha * parent1 + (1 - alpha) * parent2
            child2 = alpha * parent2 + (1 - alpha) * parent1
            
            # Asegurar que estén dentro de los límites
            child1, _ = self.problem.set_array_in_bounds(child1, child1.copy())
            child2, _ = self.problem.set_array_in_bounds(child2, child2.copy())
            
        elif self.problem.variable_type in ["Z", "B"]:
            # Cruzamiento de un punto para variables discretas/binarias
            size = len(parent1)
            crossover_point = np.random.randint(1, size)
            
            child1 = np.concatenate([parent1[:crossover_point], parent2[crossover_point:]])
            child2 = np.concatenate([parent2[:crossover_point], parent1[crossover_point:]])
            
            # Para variables enteras, asegurar que estén en el dominio
            if self.problem.variable_type == "Z":
                child1, _ = self.problem.set_array_in_bounds(child1, child1.copy())
                child2, _ = self.problem.set_array_in_bounds(child2, child2.copy())
        
        return child1, child2

    def mutate(self, individual, mutation_rate):
        """
        Operador de mutación según el tipo de variable del problema.
        """
        mutated = individual.copy()
        
        if self.problem.variable_type == "R":
            # Mutación gaussiana para variables reales
            for i in range(len(mutated)):
                if np.random.rand() < mutation_rate:
                    # Mutación gaussiana con 10% del rango como desviación estándar
                    range_val = self.problem.ub[i] - self.problem.lb[i]
                    noise = np.random.normal(0, 0.1 * range_val)
                    mutated[i] = mutated[i] + noise
            
            # Asegurar que esté dentro de los límites
            mutated, _ = self.problem.set_array_in_bounds(mutated, mutated.copy())
            
        elif self.problem.variable_type == "Z":
            # Mutación uniforme para variables enteras
            for i in range(len(mutated)):
                if np.random.rand() < mutation_rate:
                    mutated[i] = np.random.randint(self.problem.lb[i], self.problem.ub[i] + 1)
                    
        elif self.problem.variable_type == "B":
            # Mutación de bit flip para variables binarias
            for i in range(len(mutated)):
                if np.random.rand() < mutation_rate:
                    mutated[i] = 1 - mutated[i]  # Flip bit
        
        return mutated