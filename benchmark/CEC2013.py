import numpy as np
from .OptimizationModel import OptimizationModel

class CEC2013(OptimizationModel):

    def __init__(self, funcName):
        # lower bound, upper bound, dimensions (number of decision variables), type of objective function, type of variable decision ("R":Real, "Z":Integer, "B":Binary)
        params = {
            "F1": [-100, 100, 30, "min", "R"],
            "F2": [-100, 100, 30, "min", "R"],
            "F3": [-100, 100, 30, "min", "R"],
            "F4": [-100, 100, 30, "min", "R"],
            "F5": [-100, 100, 30, "min", "R"],
            "F6": [-100, 100, 30, "min", "R"],
            "F7": [-100, 100, 30, "min", "R"],
            "F8": [-32, 32, 30, "min", "R"],
            "F9": [-5, 5, 30, "min", "R"],
            "F10": [-5, 5, 30, "min", "R"],
            "F11": [-0.5, 0.5, 30, "min", "R"],
            "F12": [-100, 100, 30, "min", "R"],
            "F13": [-3, 1, 30, "min", "R"],
            "F14": [-100, 100, 30, "min", "R"],
            "F15": [-5, 5, 30, "min", "R"],
        }

        details = params.get(funcName, "nothing")

        self.instanceName = "CEC2013#" + funcName
        self.dim = details[2]
        self.lb = np.array([details[0]] * self.dim)
        self.ub = np.array([details[1]] * self.dim)
        self.type_of_objetive = details[3]
        self.variable_type = details[4]
        self.objetive_function = getattr(self, funcName) # assign the objective function

        # self.check_constraints = getattr(self, ("check_constraints_" + funcName)) # assign function to verify the constraints

    def check_constraints(self, x):
        return True # if true means that constraints are met

    def isFirstBetterThanSecond(self, firstFitness, secondFitness):
        if self.type_of_objetive == "min":
            return (firstFitness < secondFitness)
        else: # maximization
            return (firstFitness > secondFitness)
        

    def initSolution(self):
        x = np.random.random(self.dim)  # Genera valores aleatorios entre 0 y 1
        x = self.lb + (self.ub - self.lb) * x  # Escala los valores a los límites
        x_real = x[:]
        return x, x_real
    
    
    def set_array_in_bounds(self, x, x_real):
        x = np.clip(x, self.lb, self.ub)
        x_real = x[:]
        return x, x_real


    def set_value_in_bounds(self, value_in_dim, lb_dim, ub_dim):
        return np.clip(value_in_dim, lb_dim, ub_dim)


    # Objective Functions for CEC 2013
    def F1(self, x):
        return np.sum(x ** 2)

    def F2(self, x):
        return np.sum(np.abs(x)) + np.prod(np.abs(x))

    def F3(self, x):
        s = 0
        for i in range(len(x)):
            s += (np.sum(x[:i+1])) ** 2
        return s

    def F4(self, x):
        return np.max(np.abs(x))

    def F5(self, x):
        return np.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (x[:-1] - 1) ** 2)

    def F6(self, x):
        return np.sum(np.abs(x + 0.5) ** 2)

    def F7(self, x):
        return np.sum(range(1, len(x) + 1) * (x ** 4)) + np.random.uniform()

    def F8(self, x):
        return np.sum(-x * np.sin(np.sqrt(np.abs(x))))

    def F9(self, x):
        return np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x) + 10)

    def F10(self, x):
        return -20 * np.exp(-0.2 * np.sqrt(np.sum(x ** 2) / len(x))) - np.exp(np.sum(np.cos(2 * np.pi * x)) / len(x)) + 20 + np.exp(1)

    def F11(self, x):
        return np.sum(x ** 2) / 4000 - np.prod(np.cos(x / np.sqrt(range(1, len(x) + 1)))) + 1

    def F12(self, x):
        return (np.pi / len(x)) * (10 * ((np.sin(np.pi * (1 + (x[0] + 1) / 4))) ** 2) +
                                  np.sum((((x[:-1] + 1) / 4) ** 2) * (1 + 10 * ((np.sin(np.pi * (1 + (x[1:] + 1) / 4)))) ** 2)) +
                                  ((x[-1] + 1) / 4) ** 2) + np.sum(self.u(x, 10, 100, 4))

    def F13(self, x):
        return 0.1 * ((np.sin(3 * np.pi * x[0])) ** 2 + np.sum((x[:-1] - 1) ** 2 * (1 + (np.sin(3 * np.pi * x[1:])) ** 2)) +
                      (x[-1] - 1) ** 2 * (1 + (np.sin(2 * np.pi * x[-1])) ** 2)) + np.sum(u(x, 5, 100, 4))

    def F14(self, x):
        a = 1 + (x + 1) / 4
        return (np.sum((a[1:] - 1) ** 2 * (1 + 10 * (np.sin(np.pi * a[1:])) ** 2)) +
                (np.sin(np.pi * a[0])) ** 2 + (a[-1] - 1) ** 2) + np.sum(u(x, 10, 100, 4))

    def F15(self, x):
        return 1/500 + np.sum(1/(np.arange(1, 26) + np.sum((x - np.arange(1, 26)) ** 6)))

    # Function to calculate u(x)
    def u(self, x, a, k, m):
        return k * ((x - a) ** m) * (x > a) + k * ((-x - a) ** m) * (x < -a)

    # Constraint Checks (None required for this benchmark)
    def check_constraints_F1(self, x):
        return True
