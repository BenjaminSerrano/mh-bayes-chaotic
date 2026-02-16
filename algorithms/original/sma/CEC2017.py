import numpy as np
from OptimizationModel import OptimizationModel
from cec2017_repo.functions import all_functions as functions




# https://la.mathworks.com/matlabcentral/fileexchange/124810-benchmark-problems
class CEC2017(OptimizationModel):

    def __init__(self, funcName):
        # Definición de parámetros: límite inferior, límite superior, dimensiones, tipo de objetivo, type of variable decision ("R":Real, "Z":Integer, "B":Binary)
        # 30 funciones --> son: 
        params = {
            "F1":  [-100, 100, 10, "min", "R"],
            "F2":  [-100, 100, 10, "min", "R"],
            "F3":  [-100, 100, 10, "min", "R"],
            "F4":  [-100, 100, 10, "min", "R"],
            "F5":  [-100, 100, 10, "min", "R"],
            "F6":  [-100, 100, 10, "min", "R"],
            "F7":  [-100, 100, 10, "min", "R"],
            "F8":  [-100, 100, 10, "min", "R"],
            "F9":  [-100, 100, 10, "min", "R"],
            "F10": [-100, 100, 10, "min", "R"],
            "F11": [-100, 100, 10, "min", "R"],
            "F12": [-100, 100, 10, "min", "R"],
            "F13": [-100, 100, 10, "min", "R"],
            "F14": [-100, 100, 10, "min", "R"],
            "F15": [-100, 100, 10, "min", "R"],
            "F16": [-100, 100, 10, "min", "R"],
            "F17": [-100, 100, 10, "min", "R"],
            "F18": [-100, 100, 10, "min", "R"],
            "F19": [-100, 100, 10, "min", "R"],
            "F20": [-100, 100, 10, "min", "R"],
            "F21": [-100, 100, 10, "min", "R"],
            "F22": [-100, 100, 10, "min", "R"],
            "F23": [-100, 100, 10, "min", "R"],
            "F24": [-100, 100, 10, "min", "R"],
            "F25": [-100, 100, 10, "min", "R"],
            "F26": [-100, 100, 10, "min", "R"],
            "F27": [-100, 100, 10, "min", "R"],
            "F28": [-100, 100, 10, "min", "R"],
            "F29": [-100, 100, 10, "min", "R"],
            "F30": [-100, 100, 10, "min", "R"],
        }
        details = params.get(funcName, None)

        if details is None:
            raise ValueError(f"Función '{funcName}' no está definida en el benchmark CEC2017.")

        self.instanceName = "CEC2017#" + funcName
        self.dim = details[2]
        self.lb = np.array([details[0]] * self.dim)
        self.ub = np.array([details[1]] * self.dim)
        self.type_of_objetive = details[3]
        self.variable_type = details[4]
        self.objetive_function = getattr(self, funcName)  # Asigna la función objetivo
        # self.check_constraints = getattr(self, f"check_constraints_{funcName}")  # Asigna función para verificar restricciones

    def check_constraints(self, x):
        return True  # Si es True, las restricciones se cumplen

    def isFirstBetterThanSecond(self, firstFitness, secondFitness):
        if self.type_of_objetive == "min":
            return firstFitness < secondFitness
        else:  # maximización
            return firstFitness > secondFitness


    def initSolution(self): # the array set his values just in float/continuous/real "R"
        """
        Genera una solución inicial según los límites y el tipo de variable.
        :return: Solución inicial y su copia.
        """
        if self.variable_type == "R":  # Números reales
            x = np.random.uniform(self.lb, self.ub, size=self.dim)
        elif self.variable_type == "Z":  # Números enteros
            x = np.random.randint(self.lb[0], self.ub[0] + 1, size=self.dim)
        elif self.variable_type == "B":  # Números binarios
            x = np.random.choice([0, 1], size=self.dim)
        else:
            raise ValueError(f"Tipo de variable '{self.variable_type}' no soportado.")
        return x, x.copy()
    
    def fitness(self, solution):
        return self.objetive_function(solution)
    
    def initialize_population(self, pop_size):
        population = []
        for _ in range(pop_size):
            individual, _ = self.initSolution()
            population.append(individual)
        return np.array(population)

    def set_array_in_bounds(self, x, x_real):
        x = np.clip(x, self.lb, self.ub)
        x_real = x[:]
        return x, x_real
    

    def set_value_in_bounds(self, value_in_dim, lb_dim, ub_dim):
        return np.clip(value_in_dim, lb_dim, ub_dim)

    

    # Son 30 funciones para la CEC2017

    # Métodos de Funciones Objetivo para CEC2017
    def F1(self, x):
        f = functions[0] # this is the f1
        y = f(x)
        return y[0]

    def F2(self, x):
        f = functions[1] 
        y = f(x)
        return y[0]

    def F3(self, x):
        f = functions[2]
        y = f(x)
        return y[0]


    def F4(self, x):
        f = functions[3] 
        y = f(x)
        return y[0]

    
    def F5(self, x):
        f = functions[4] 
        y = f(x)
        return y[0]

    
    def F6(self, x):
        f = functions[5]
        y = f(x)
        return y[0]

    
    def F7(self, x):
        f = functions[6]
        y = f(x)
        return y[0]

    
    def F8(self, x):
        f = functions[7] 
        y = f(x)
        return y[0]
    
    def F9(self, x):
        f = functions[8] 
        y = f(x)
        return y[0]
    

    def F10(self, x):
        f = functions[9] 
        y = f(x)
        return y[0]
    
    def F11(self, x):
        f = functions[10] 
        y = f(x)
        return y[0]
    

    def F12(self, x):
        f = functions[11] 
        y = f(x)
        return y[0]
    

    def F13(self, x):
        f = functions[12] 
        y = f(x)
        return y[0]
    

    def F14(self, x):
        f = functions[13] 
        y = f(x)
        return y[0]

    def F15(self, x):
        f = functions[14] 
        y = f(x)
        return y[0]


    def F16(self, x):
        f = functions[15] 
        y = f(x)
        return y[0]

    def F17(self, x):
        f = functions[16] 
        y = f(x)
        return y[0]


    def F18(self, x):
        f = functions[17] 
        y = f(x)
        return y[0]

    def F19(self, x):
        f = functions[18] 
        y = f(x)
        return y[0]

    def F20(self, x):
        f = functions[19] 
        y = f(x)
        return y[0]

    def F21(self, x):
        f = functions[20] 
        y = f(x)
        return y[0]
    
    
    def F22(self, x):
        f = functions[21] 
        y = f(x)
        return y[0]
    
    
    def F23(self, x):
        f = functions[22] 
        y = f(x)
        return y[0]
    
    
    def F24(self, x):
        f = functions[23] 
        y = f(x)
        return y[0]

        
    def F25(self, x):
        f = functions[24] 
        y = f(x)
        return y[0]

        
    def F26(self, x):
        f = functions[25] 
        y = f(x)
        return y[0]

        
    def F27(self, x):
        f = functions[26] 
        y = f(x)
        return y[0]

        
    def F28(self, x):
        f = functions[27] 
        y = f(x)
        return y[0]

        
    def F29(self, x):
        f = functions[28] 
        y = f(x)
        return y[0]

        
    def F30(self, x):
        f = functions[29] 
        y = f(x)
        return y[0]