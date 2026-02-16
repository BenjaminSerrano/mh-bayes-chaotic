import numpy as np

class Metaheuristic:
    def __init__(self, problem):
        """
        Inicializa la metaheurística Slime Mould Algorithm.
        """
        self.problem = problem

    def optimize(self, max_iters=1000, pop_size=100, a=2, p=0.03):
        """
        Proceso principal del Slime Mould Algorithm con comportamiento bio-inspirado adaptativo.
        
        Parámetros:
        - max_iters: Número máximo de iteraciones
        - pop_size: Tamaño de la población  
        - a: Parámetro de oscilación (decae linealmente de 2 a 0)
        - p: Probabilidad de forrajeo aleatorio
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

            # Comportamiento adaptativo del moho del limo
            maturity_factor = iteration / max_iters
            a_current = a * (1 - maturity_factor)
            
            # Calcular condición para cada individuo
            condition_values = np.array([np.tanh(abs(fitness_scores[i] - best_fitness)) 
                                       for i in range(pop_size)])
            
            # Actualizar posiciones usando comportamiento del moho del limo
            for i in range(pop_size):
                r = np.random.rand()
                
                if r < p:
                    # Forrajeo aleatorio - exploración
                    population[i] = self.random_foraging(population[i], iteration, max_iters)
                    
                elif condition_values[i] < np.random.rand():
                    # Movimiento hacia fuente de alimento (mejor solución)
                    population[i] = self.move_towards_food(population[i], best_solution, 
                                                         a_current, iteration, max_iters)
                else:
                    # Oscilación del moho del limo - comunicación entre células
                    population[i] = self.slime_oscillation(population[i], population, i, 
                                                         iteration, max_iters)
                
                # Asegurar límites
                population[i], _ = self.problem.set_array_in_bounds(population[i], population[i].copy())
        
        return best_solution, best_fitness

    def random_foraging(self, position, iteration, max_iters):
        """Forrajeo aleatorio del moho del limo para exploración."""
        if self.problem.variable_type == "R":
            # Exploración adaptativa para variables reales
            exploration_factor = 1 - (iteration / max_iters)
            noise = np.random.normal(0, 0.1 * exploration_factor, len(position))
            return position + noise
            
        elif self.problem.variable_type in ["Z", "B"]:
            # Exploración por permutación para variables discretas
            new_position = position.copy()
            num_changes = max(1, int(len(position) * 0.1 * (1 - iteration / max_iters)))
            for _ in range(num_changes):
                idx1, idx2 = np.random.choice(len(position), 2, replace=False)
                new_position[idx1], new_position[idx2] = new_position[idx2], new_position[idx1]
            return new_position
        
        return position

    def move_towards_food(self, position, best_position, a_param, iteration, max_iters):
        """Movimiento hacia la fuente de alimento (mejor solución)."""
        if self.problem.variable_type == "R":
            # Movimiento direccional adaptativo
            direction = best_position - position
            movement_strength = a_param * (1 - 0.3 * iteration / max_iters)
            
            if np.random.rand() < 0.5:
                return position + movement_strength * direction + np.random.uniform(-a_param, a_param, len(position))
            else:
                return position - movement_strength * direction + np.random.uniform(-a_param, a_param, len(position))
                
        elif self.problem.variable_type in ["Z", "B"]:
            # Movimiento por intercambio dirigido
            new_position = position.copy()
            if np.random.rand() < 0.7:
                # Intercambiar algunos elementos hacia la mejor posición
                for i in range(len(position)):
                    if np.random.rand() < 0.3:
                        new_position[i] = best_position[i]
            return new_position
        
        return position

    def slime_oscillation(self, position, population, current_idx, iteration, max_iters):
        """Oscilación del moho del limo - comunicación entre células."""
        pop_size = len(population)
        
        # Seleccionar dos posiciones aleatorias diferentes
        indices = np.random.choice(pop_size, 2, replace=False)
        while current_idx in indices:
            indices = np.random.choice(pop_size, 2, replace=False)
        
        pos1, pos2 = population[indices[0]], population[indices[1]]
        
        if self.problem.variable_type == "R":
            # Oscilación para variables reales
            oscillation_factor = 1 - (iteration / max_iters)
            
            if np.random.rand() < 0.5:
                # Convergencia hacia el promedio
                return (pos1 + pos2) / 2 + np.random.uniform(-oscillation_factor, oscillation_factor, len(position))
            else:
                # Divergencia exploratoria
                return np.random.uniform(-oscillation_factor, oscillation_factor, len(position)) * (pos1 - pos2) + pos1
                
        elif self.problem.variable_type in ["Z", "B"]:
            # Oscilación por combinación para variables discretas
            new_position = position.copy()
            for i in range(len(position)):
                if np.random.rand() < 0.5:
                    new_position[i] = pos1[i]
                else:
                    new_position[i] = pos2[i]
            return new_position
        
        return position