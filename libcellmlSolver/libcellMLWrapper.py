import invoke, ctypes, uuid, os, shutil, ctypes
from . import createlib

import numpy as np
import re, itertools, pandas as pd, collections


class LibcellMLWrapper:
    def __init__(self, pathLib):
        self.pathLib = pathLib
        self.dll = ctypes.cdll.LoadLibrary(pathLib)
        self.reinitialiseVariables()

    @classmethod
    def createFromCellML(self, path, **kwargs):
        """
        Create the library from either the cellml, or the .c /.cpp exported model 
        (The C must be the new export version, using libcellml, which has the variable names as a C variable, not in the comments)
        """
        pathLib = createlib.createLibraryFromSource(path, **kwargs)
        return LibcellMLWrapper(pathLib)

    
    def initConsts(self, constants, states0):
        self.reinitialiseVariables()
        for i,v in enumerate(self.constants):
            constants[i] = self.constants[i]
        for i,v in enumerate(self.states0):
            states0[i] = self.states0[i]

    def reinitialiseVariables(self):
        Index = collections.namedtuple('Index', 'reduced full') 
        # Since now the constants and vars are in the same variable array in C, keep track of their position in the 
        # wrapped vector (reduced), and in the big one (full)
        name = ctypes.create_string_buffer(50)
        component = ctypes.create_string_buffer(50)
        constants = {}
        states = {}
        algebraic = {}
        r = 0
        i = 0
        while r != -1:
            r = self.dll.get_nextConst(name, component, r)
            if r != -1:
                constants[(component.value.decode("utf-8"), name.value.decode("utf-8"))] = Index(i, r -1)
                i+= 1
            else: 
                break
        r = 0
        i = 0
        while r != -1:
            r = self.dll.get_nextVar(name, component, r)
            if r != -1:
                algebraic[(component.value.decode("utf-8"), name.value.decode("utf-8"))] = Index(i, r -1)
                i += 1
            else: 
                break
            
        for i in range(self.dll.get_nStates()):
            self.dll.get_state(name, component, i)
            states[(component.value.decode("utf-8"), name.value.decode("utf-8"))] = i

        states_vals0 = np.zeros(len(states))
        rates = np.zeros(len(states))
        vars_vals0 = np.zeros(self.dll.get_nVars())
        c_double_p = ctypes.POINTER(ctypes.c_double)

        self.dll.initialiseVariables(states_vals0.ctypes.data_as(c_double_p), rates.ctypes.data_as(c_double_p),  vars_vals0.ctypes.data_as(c_double_p))
        # Internal information
        # To which positions does the constants belong, in the var vector
        # Which positions of the var vector correspond to algebraic variables (so that they can be copied back
        # Computed constants are variables!
        self.constants_idx = constants
        self.algebraic_idx = algebraic

        # External interface, to be consistent with CWrapping, and older versions of cellml export to C
        # Number of variables (states, algebraic, constants)
        # Values (in a vector) of constants and states0
        
        self.statesNames = states
        self.constantsNames = {k:v.reduced for k,v in constants.items()}
        self.algebraicNames = {k:v.reduced for k,v in algebraic.items()}
        self.nStates = len(self.statesNames)
        self.nAlgebraic = len(self.algebraicNames)
        self.nConstants = len(self.constantsNames)

        self.states0 = states_vals0
        self.constants = np.zeros(self.nConstants)             
        for k, v in self.constants_idx.items():
            self.constants[v.reduced] = vars_vals0[v.full]



    def solve(self, states0, constants, t0, tFinal, dt = 0.001):
        """
        Calls the C library
        """
        assert len(states0) == len(self.statesNames), f'Error, states0 has a different size than the expecter number of states ({len(self.statesNames)})'
        self.states0 = states0.copy()

        vars0 = np.zeros(self.nAlgebraic + self.nConstants)
        for i, v in self.constants_idx.items():
            vars0[v.full] = constants[v.reduced]

        algebraicIdxToKeep = np.zeros(self.nAlgebraic, dtype= np.intc)
        for i, val in self.algebraic_idx.items():
            algebraicIdxToKeep[val.reduced] = val.full

        nTSamples = int((tFinal - t0) / dt + 0.5)
        self.t = np.linspace(t0, tFinal, nTSamples)
        self.states = np.empty((nTSamples, self.nStates))
        self.vars = np.empty((nTSamples, self.nAlgebraic))

        c_double_p = ctypes.POINTER(ctypes.c_double)
        c_int_p = ctypes.POINTER(ctypes.c_int)
        self.dll.solve(
             ctypes.c_int(nTSamples),  self.t.ctypes.data_as(c_double_p), 
             self.states0.ctypes.data_as(c_double_p), vars0.ctypes.data_as(c_double_p),
             self.vars.ctypes.data_as(c_double_p), self.states.ctypes.data_as(c_double_p),
             algebraicIdxToKeep.ctypes.data_as(c_int_p), ctypes.c_int(self.nAlgebraic))
        self.algebraic = self.vars # So that model can recover it! TODO: change it to a return
    
