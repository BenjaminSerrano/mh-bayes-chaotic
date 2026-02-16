import numpy as np

class Metaheuristic:
    def __init__(self, problem):
        """
        Inicializa la metaheurística.
        """
        self.problem = problem

    def optimize(self, max_iters=1000, pop_size=100, procreate_rate=0.6, cannibalism_rate=0.4, mutation_rate=0.1, track_convergence=False):
        """
        Proceso principal de la metaheurística con elitismo, reproducción, canibalismo y mutación.

        Args:
            track_convergence: Si True, retorna historial de convergencia como tercer valor
        """
        population = self.problem.initialize_population(pop_size)
        best_solution = None
        best_fitness = float('inf')

        # Historial de convergencia
        convergence_history = [] if track_convergence else None

        for iteration in range(max_iters):
            fitness_scores = np.array([self.problem.fitness(ind) for ind in population])
            best_idx = np.argmin(fitness_scores)
            if fitness_scores[best_idx] < best_fitness:
                best_fitness = fitness_scores[best_idx]
                best_solution = population[best_idx]

            # Guardar fitness actual si se está trackeando
            if track_convergence:
                convergence_history.append(best_fitness)

            # Comportamiento adaptativo basado en ciclo de vida de viuda negra
            maturity_factor = iteration / max_iters
            
            # Elitismo adaptativo - viudas maduras son más selectivas
            elite_ratio = 0.1 + (maturity_factor * 0.1)
            elite_size = max(1, int(elite_ratio * pop_size))
            elite_indices = np.argsort(fitness_scores)[:elite_size]
            elite = population[elite_indices]

            # Reproducción adaptativa - menos activa en etapas tardías
            adaptive_procreate_rate = procreate_rate * (1 - 0.3 * maturity_factor)
            num_reproducing = max(2, int(adaptive_procreate_rate * pop_size))
            selected_indices = np.argsort(fitness_scores)[:num_reproducing]
            parents = population[selected_indices]
            offspring = []
            for _ in range(num_reproducing // 2):
                idx1, idx2 = np.random.choice(len(parents), 2, replace=False)
                parent1, parent2 = parents[idx1], parents[idx2]
                child1, child2 = self.procreate(parent1, parent2, iteration, max_iters)
                offspring.extend([child1, child2])

            # Canibalismo adaptativo - más intenso en etapas maduras
            adaptive_cannibalism_rate = cannibalism_rate * (1 + 0.5 * maturity_factor)
            num_survivors = max(2, int(adaptive_cannibalism_rate * len(offspring)))
            offspring_fitness = np.array([self.problem.fitness(ind) for ind in offspring])
            survivors_indices = np.argsort(offspring_fitness)[:num_survivors]
            survivors = np.array(offspring)[survivors_indices]

            # Mutación adaptativa - decrece con la madurez
            adaptive_mutation_rate = mutation_rate * (1 - 0.7 * maturity_factor)
            for i in range(len(survivors)):
                survivors[i] = self.mutate(survivors[i], adaptive_mutation_rate, iteration, max_iters)

            # Actualizar la población
            population = np.vstack((elite, survivors))
            if len(population) < pop_size:
                additional_population = self.problem.initialize_population(pop_size - len(population))
                population = np.vstack((population, additional_population))

        if track_convergence:
            return best_solution, best_fitness, convergence_history
        return best_solution, best_fitness

    def procreate(self, parent1, parent2, iteration, max_iters):
        """Cruza dos padres para generar dos hijos según el tipo de variable con comportamiento adaptativo."""
        maturity_factor = iteration / max_iters
        
        if self.problem.variable_type == "R":
            # Crossover aritmético para variables reales con factor de madurez
            # Arañas jóvenes son más exploratorias, maduras más conservadoras
            alpha_variation = 0.5 * (1 - maturity_factor)
            alpha = 0.5 + np.random.uniform(-alpha_variation, alpha_variation)
            
            child1 = alpha * parent1 + (1 - alpha) * parent2
            child2 = alpha * parent2 + (1 - alpha) * parent1
            
            # Asegurar que estén dentro de los límites
            child1, _ = self.problem.set_array_in_bounds(child1, child1.copy())
            child2, _ = self.problem.set_array_in_bounds(child2, child2.copy())
            
        elif self.problem.variable_type in ["Z", "B"]:
            # Crossover ordenado para variables discretas/binarias
            size = len(parent1)
            child1, child2 = np.empty(size, dtype=int), np.empty(size, dtype=int)
            child1.fill(-1)
            child2.fill(-1)

            # Segmento de crossover más pequeño en etapas maduras (más conservador)
            max_segment = max(2, int(size * (1 - 0.5 * maturity_factor)))
            start = np.random.randint(0, size - max_segment + 1)
            end = min(start + max_segment - 1, size - 1)
            
            child1[start:end + 1] = parent1[start:end + 1]
            child2[start:end + 1] = parent2[start:end + 1]

            self.fill_child(child1, parent2, start, end)
            self.fill_child(child2, parent1, start, end)

        return child1, child2

    def fill_child(self, child, parent, start, end):
        """
        Llena un hijo con genes del padre para completar los valores que faltan,
        evitando el segmento ya copiado [start:end+1].
        """
        size = len(parent)
        current_pos = (end + 1) % size
        
        # Crear lista de genes del padre en orden circular desde end+1
        parent_genes = []
        for i in range(size):
            pos = (end + 1 + i) % size
            parent_genes.append(parent[pos])
        
        # Llenar posiciones vacías evitando el segmento [start:end+1]
        for gene in parent_genes:
            if gene not in child:
                # Saltar el segmento ya copiado
                while start <= current_pos <= end:
                    current_pos = (current_pos + 1) % size
                
                child[current_pos] = gene
                current_pos = (current_pos + 1) % size

    def mutate(self, individual, mutation_rate, iteration, max_iters):
        """Realiza una mutación según el tipo de variable con comportamiento adaptativo."""
        maturity_factor = iteration / max_iters
        
        if np.random.rand() < mutation_rate:
            if self.problem.variable_type == "R":
                # Mutación gaussiana para variables reales con intensidad decreciente
                # Arañas jóvenes mutan más agresivamente, maduras más finamente
                mutation_strength = 0.1 * (1 - 0.8 * maturity_factor)
                noise = np.random.normal(0, mutation_strength, len(individual))
                individual = individual + noise
                # Asegurar que esté dentro de los límites
                individual, _ = self.problem.set_array_in_bounds(individual, individual.copy())
                
            elif self.problem.variable_type == "Z":
                # Mutación por intercambio para enteros con menos agresividad en madurez
                if np.random.rand() < (1 - 0.5 * maturity_factor):
                    idx1, idx2 = np.random.choice(len(individual), 2, replace=False)
                    individual[idx1], individual[idx2] = individual[idx2], individual[idx1]
                
            elif self.problem.variable_type == "B":
                # Mutación de bit flip para binarios con probabilidad adaptativa
                num_flips = max(1, int(len(individual) * 0.1 * (1 - maturity_factor)))
                for _ in range(num_flips):
                    idx = np.random.randint(len(individual))
                    individual[idx] = 1 - individual[idx]
        
        return individual