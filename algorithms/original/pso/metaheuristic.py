import numpy as np
import math
import random

class Particle:
    def __init__(self, position, velocity, fitness):
        self.position = position.copy()
        self.velocity = velocity.copy()
        self.fitness = fitness
        self.best_position = position.copy()
        self.best_fitness = fitness

class Metaheuristic:
    def __init__(self, problem):
        """
        Inicializa la metaheurística Particle Swarm Optimization.
        """
        self.problem = problem
        
    def optimize(self, max_iters=1000, pop_size=100, w=0.9, c1=2.0, c2=2.0, v_max=0.1):
        """
        Proceso principal del Particle Swarm Optimization.
        
        Parámetros:
        - max_iters: Número máximo de iteraciones
        - pop_size: Tamaño de la población (número de partículas)
        - w: Factor de inercia
        - c1: Coeficiente cognitivo (personal)
        - c2: Coeficiente social (global)
        - v_max: Velocidad máxima
        """
        # Inicializar población de partículas
        particles = []
        
        # Crear partículas iniciales
        for i in range(pop_size):
            # Posición aleatoria inicial
            position = self.problem.initialize_population(1)[0]
            
            # Velocidad aleatoria inicial
            velocity = np.random.uniform(-v_max, v_max, self.problem.dim)
            
            # Evaluar fitness inicial
            fitness = self.problem.fitness(position)
            
            # Crear partícula
            particle = Particle(position, velocity, fitness)
            particles.append(particle)
        
        # Encontrar la mejor partícula global inicial
        global_best_particle = min(particles, key=lambda p: p.fitness)
        global_best_position = global_best_particle.position.copy()
        global_best_fitness = global_best_particle.fitness
        
        # Iteraciones principales
        for iteration in range(max_iters):
            # Factor de inercia decreciente
            w_current = w - (w - 0.4) * (iteration / max_iters)
            
            for particle in particles:
                # Generar números aleatorios
                r1 = np.random.random(self.problem.dim)
                r2 = np.random.random(self.problem.dim)
                
                # Actualizar velocidad
                cognitive_component = c1 * r1 * (particle.best_position - particle.position)
                social_component = c2 * r2 * (global_best_position - particle.position)
                
                particle.velocity = (w_current * particle.velocity + 
                                   cognitive_component + 
                                   social_component)
                
                # Limitar velocidad
                particle.velocity = np.clip(particle.velocity, -v_max, v_max)
                
                # Actualizar posición
                particle.position = particle.position + particle.velocity
                
                # Aplicar restricciones de límites
                particle.position, _ = self.problem.set_array_in_bounds(particle.position, particle.position.copy())
                
                # Evaluar nueva fitness
                new_fitness = self.problem.fitness(particle.position)
                particle.fitness = new_fitness
                
                # Actualizar mejor posición personal
                if new_fitness < particle.best_fitness:
                    particle.best_fitness = new_fitness
                    particle.best_position = particle.position.copy()
                    
                    # Actualizar mejor posición global
                    if new_fitness < global_best_fitness:
                        global_best_fitness = new_fitness
                        global_best_position = particle.position.copy()
                    
        return global_best_position, global_best_fitness