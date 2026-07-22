import numpy as np
import re, itertools, pandas as pd

class ModelSolver:
    def __init__(self, wrapper):
        self.wrapper = wrapper 
        self.algebraicNames = self.wrapper.algebraicNames
        self.statesNames = self.wrapper.statesNames
        self.constantsNames = self.wrapper.constantsNames
        self.nAlgebraic = len(self.algebraicNames)
        self.nStates = len(self.statesNames)
        self.nConstants = len(self.constantsNames)

        self.resetStatesAndConstants()

    def resetStatesAndConstants(self):
        #Initialise Values
        self.constants = np.empty(self.nConstants)
        self.states0 =  np.empty(self.nStates)
        self.wrapper.initConsts(self.constants, self.states0)
    
    def solve(self, tFinal = 1, t0 = 0, concatenate = False):
        self.wrapper.solve(self.states0, self.constants, tFinal = tFinal, t0 = t0 if not concatenate else self.t[-1])
        if not concatenate:
            self.t = self.wrapper.t
            self.states = self.wrapper.states
            self.algebraic = self.wrapper.algebraic
        else:
            self.t = np.concatenate([self.t, self.wrapper.t])
            self.states = np.concatenate([self.states, self.wrapper.states])
            self.algebraic = np.concatenate([self.algebraic, self.wrapper.algebraic])


    def setVariablesByDict(self, l):
        for k,v in l.items():
            self.setConstantOrState0(k[0], k[1], v)

    def setConstantOrState0(self, component, name, value):
        if (component, name) in self.statesNames:
            self.states0[self.statesNames[(component, name)]] = value
        elif (component, name) in self.constantsNames:
            self.constants[self.constantsNames[(component, name)]] = value
        else:
            raise ValueError('Name not found')
    
    def getVariable(self, component, name):
        if (component, name) in self.statesNames:
            i = self.statesNames[(component, name)]
            return self.states[:, i]
        if (component, name) in self.algebraicNames:
            i = self.algebraicNames[(component, name)]
            return self.algebraic[:, i]
        else:
            raise ValueError('Name not found')
        
    def getConstant(self, component, name):
        if (component, name) in self.constantsNames:
            return self.constants[self.constantsNames[(component, name)]]
        else:
            raise ValueError('Name not found')


        
    def checkConvergence(self, tCycle):
        N =  np.where(self.t < self.t[-1] - tCycle)[0][-1]
        return np.linalg.norm(self.states[-1] - self.states[N])

    #Getters`
    def getAllNames(self):
        return [v for v in itertools.chain(self.statesNames.keys(), self.constantsNames.keys(), self.algebraicNames.keys())]
    
    def getAllNamesInComponent(self, component):
        """
        Usage: m.getAllNamesInComponent('componentName') or m.getAllNamesInComponent(['componentName1', 'componentName2',...])
        """
        if isinstance(component, str):
            return [v for v in itertools.chain(self.statesNames.keys(), self.constantsNames.keys(), self.algebraicNames.keys()) if v[0] ==component]
        else:
            r = []
            for c in component:
                r+= self.getAllNamesInComponent(c)
            return r
        
    def getAllComponents(self):
        s = {}
        for c, _ in itertools.chain(self.statesNames.keys(), self.constantsNames.keys(), self.algebraicNames.keys()):
            s.add(c)
        return s
    
    def saveResults(self, path):
        names = [0] * (len(self.statesNames) + len(self.algebraicNames))
        for k, v in self.statesNames.items():
            names[v] = k
        for k, v in self.algebraicNames.items():
            names[v + len(self.statesNames) ] = k
        namesConstants = [0] *len(self.constants)
        for k, v in self.constantsNames.items():
            namesConstants[v ] = k

        np.savez(path, voi = self.t,  
                 data = np.concatenate([self.states, self.algebraic],  axis = 1), 
                 constants = self.constants, names = names, namesConstants = namesConstants)
