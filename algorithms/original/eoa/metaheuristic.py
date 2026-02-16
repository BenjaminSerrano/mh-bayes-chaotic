import numpy as np

class Metaheuristic:
    def __init__(self, problem):
        """
        Inicializa la metaheurística Earthworm.
        """
        self.problem = problem

    def optimize(self, max_iters=1000, pop_size=100, alpha=0.9, beta=0.1, gamma=0.5, sigma=0.2):
        """
        Proceso principal de la metaheurística Earthworm con excavación, movimiento y regeneración.
        """
        population = self.problem.initialize_population(pop_size)
        best_solution = None
        best_fitness = float('inf')

        for iteration in range(max_iters):
            fitness_scores = np.array([self.problem.fitness(ind) for ind in population])
            best_idx = np.argmin(fitness_scores)
            if fitness_scores[best_idx] < best_fitness:
                best_fitness = fitness_scores[best_idx]
                best_solution = population[best_idx]

            # Adaptación basada en iteración (comportamiento evolutivo de lombrices)
            adaptation_factor = 1 - (iteration / max_iters)
            current_sigma = sigma * adaptation_factor
            
            # Excavación - selección de las mejores lombrices (varía con gamma)
            elite_size = max(1, int(gamma * 0.3 * pop_size))
            elite_indices = np.argsort(fitness_scores)[:elite_size]
            elite = population[elite_indices]

            # Movimiento - búsqueda local alrededor de las mejores posiciones
            num_moving = max(2, int(alpha * pop_size))
            selected_indices = np.argsort(fitness_scores)[:num_moving]
            movers = population[selected_indices]
            new_positions = []
            
            for mover in movers:
                new_pos = self.move_earthworm(mover, best_solution, current_sigma, iteration, max_iters)
                new_positions.append(new_pos)

            # Regeneración - crear nuevas lombrices
            num_regenerating = max(2, int(beta * pop_size))
            regenerated = []
            # Verificar que hay suficientes elementos en elite para seleccionar padres
            if len(elite) >= 2:
                for _ in range(num_regenerating):
                    parent1, parent2 = np.random.choice(len(elite), 2, replace=False)
                    child = self.regenerate(elite[parent1], elite[parent2], gamma)
                    regenerated.append(child)
            else:
                # Si no hay suficientes elite, generar aleatorios
                for _ in range(num_regenerating):
                    regenerated.append(self.problem.initialize_population(1)[0])
                
            # Fase de exploración adicional (comportamiento de lombrices buscando alimento)
            exploration_interval = max(1, int(gamma * 50))
            if iteration % exploration_interval == 0 and iteration > 0:
                num_exploring = max(1, int(0.1 * pop_size))
                exploring_positions = self.problem.initialize_population(num_exploring)
                new_positions.extend(exploring_positions)

            # Selección de supervivientes
            # Convertir listas a arrays antes de vstack
            new_positions_array = np.array(new_positions) if len(new_positions) > 0 else np.empty((0, self.problem.dim))
            regenerated_array = np.array(regenerated) if len(regenerated) > 0 else np.empty((0, self.problem.dim))

            all_individuals = np.vstack((elite, new_positions_array, regenerated_array))
            if len(all_individuals) > pop_size:
                all_fitness = np.array([self.problem.fitness(ind) for ind in all_individuals])
                survivors_indices = np.argsort(all_fitness)[:pop_size]
                population = all_individuals[survivors_indices]
            else:
                population = all_individuals

            # Completar población si es necesario
            if len(population) < pop_size:
                additional_population = self.problem.initialize_population(pop_size - len(population))
                population = np.vstack((population, additional_population))

        return best_solution, best_fitness

    def move_earthworm(self, earthworm, best_position, sigma, iteration, max_iters):
        """Mueve una lombriz hacia una mejor posición con perturbación adaptativa."""
        if self.problem.variable_type == "R":
            # Movimiento con perturbación gaussiana para variables reales
            direction = best_position - earthworm
            noise = np.random.normal(0, sigma, len(earthworm))
            
            # Intensidad de movimiento decrece con las iteraciones (lombrices se calman)
            movement_intensity = 0.5 * (1 - iteration / max_iters)
            new_position = earthworm + movement_intensity * direction + noise
            # Asegurar que esté dentro de los límites
            new_position, _ = self.problem.set_array_in_bounds(new_position, new_position.copy())
            
        elif self.problem.variable_type in ["Z", "B"]:
            # Movimiento hacia la mejor posición para variables discretas/binarias
            new_position = earthworm.copy()
            move_probability = 0.5 * (1 - iteration / max_iters)

            for i in range(len(new_position)):
                if np.random.rand() < move_probability:
                    # Con alta probabilidad, copiar del mejor
                    if np.random.rand() < 0.7:
                        new_position[i] = best_position[i]
                    else:
                        # Con baja probabilidad, intercambio aleatorio para diversidad
                        if self.problem.variable_type == "B":
                            # Para binario, hacer flip
                            new_position[i] = 1 - new_position[i]
                        else:
                            # Para enteros, valor aleatorio en el rango
                            lb, ub = self.problem.lb[i], self.problem.ub[i]
                            new_position[i] = np.random.randint(lb, ub + 1)

        return new_position

    def regenerate(self, parent1, parent2, gamma):
        """Regenera una nueva lombriz combinando dos padres con factor gamma."""
        if self.problem.variable_type == "R":
            # Regeneración aritmética para variables reales con influencia de gamma
            alpha = np.random.rand() * gamma
            child = alpha * parent1 + (1 - alpha) * parent2
            
            # Mutación adicional basada en gamma (diversidad genética)
            if np.random.rand() < gamma * 0.1:
                mutation_strength = 0.1 * gamma
                noise = np.random.normal(0, mutation_strength, len(child))
                child = child + noise
                
            # Asegurar que esté dentro de los límites
            child, _ = self.problem.set_array_in_bounds(child, child.copy())
            
        elif self.problem.variable_type in ["Z", "B"]:
            # Regeneración por combinación para variables discretas/binarias
            size = len(parent1)
            child = np.empty(size, dtype=int)

            # Probabilidad de herencia influenciada por gamma
            inheritance_prob = 0.5 + (gamma - 0.5) * 0.2

            for i in range(size):
                if np.random.rand() < inheritance_prob:
                    child[i] = parent1[i]
                else:
                    child[i] = parent2[i]

            # Mutación adicional para mantener diversidad
            if np.random.rand() < gamma * 0.15:
                mutation_points = np.random.randint(1, max(2, size))
                for _ in range(mutation_points):
                    idx = np.random.randint(0, size)
                    if self.problem.variable_type == "B":
                        # Para binario, hacer flip
                        child[idx] = 1 - child[idx]
                    else:
                        # Para enteros, valor aleatorio en el rango
                        lb, ub = self.problem.lb[idx], self.problem.ub[idx]
                        child[idx] = np.random.randint(lb, ub + 1)

        return child