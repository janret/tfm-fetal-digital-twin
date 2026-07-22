import abc,ctypes
import numpy as np
import shutil, pathlib, os, importlib,re 
import uuid, invoke

from assimulo.problem import Explicit_Problem
from assimulo.solvers import CVode #Imports the solver CVode from Assimulo

def createRandomFolder():
    folder = '/tmp/' + str(uuid.uuid4())
    os.mkdir(folder)
    return folder


class CWrapper(metaclass=abc.ABCMeta):
    def parseC(self, c_code_path):       
         #Parse from the C file
        with open(c_code_path) as f:
            self.algebraicNames = {}
            self.statesNames = {}
            self.constantsNames = {}
            for l in f.readlines():
                parsedVar = re.search('(ALGEBRAIC|STATES|CONSTANTS)\[([0-9]+)\] is (.*) in component (.*) \(.*\)',l)
                if parsedVar:
                    if parsedVar.group(1) == 'ALGEBRAIC':
                        d = self.algebraicNames
                    elif parsedVar.group(1) == 'STATES':
                        d = self.statesNames
                    elif parsedVar.group(1) == 'CONSTANTS':
                        d = self.constantsNames
                    else:
                        raise ValueError('Unknown var type')
                    
                    d[(parsedVar.group(4), parsedVar.group(3))] = int(parsedVar.group(2))
                    continue

                numConstants = re.search('There are a total of ([0-9]+) entries in the constant variable array.', l)
                if numConstants:
                    self.nConstants = int(numConstants.group(1))
                    continue

                numAlgebraic = re.search('There are a total of ([0-9]+) entries in the algebraic variable array.', l)
                if numAlgebraic:
                    self.nAlgebraic = int(numAlgebraic.group(1))
                    continue

                numStates = re.search('There are a total of ([0-9]+) entries in each of the rate and state variable arrays.', l)
                if numStates:
                    self.nStates = int(numStates.group(1))
                    continue
        # Check everything was OK
        assert(self.nAlgebraic == len(self.algebraicNames))
        assert(self.nStates == len(self.statesNames))
        assert(self.nConstants == len(self.constantsNames))
    
    def solve(self, states0, constants, tFinal = 1, t0 = 0, dt = 0.001):
        states0 = states0.copy()
        rates =  np.empty(self.nStates, dtype = np.double)
        algebraic =  np.empty(self.nAlgebraic, dtype = np.double)

        def wrapper_f(voi, states, constants = constants, rates = rates, algebraic = algebraic):
            self.computeRates(voi,
                                    constants, 
                                    rates,
                                    states,
                                    algebraic)
            return rates

        model = Explicit_Problem(wrapper_f, states0, t0) #Create an Assimulo problem
        model.name = 'Model'        #Specifies the name of problem (optional)


        sim = CVode(model)
        sim.discr='BDF'
        sim.iter='Newton'
        sim.atol = 1e-7
        sim.rtol = 1e-7

        self.t, self.states = sim.simulate(tFinal) #Use the .simulate method to simulate and provide the final time
        self.algebraic = np.zeros((len(self.t), self.nAlgebraic))
        self.t = np.array(self.t)

        #TODO: this is quite slow, use the loop in C instead for much faster acceleration
        rates = np.empty(self.states.shape)
        self.computeAlgebraicVector(self.t, constants, rates, self.states, self.algebraic)

c_double_p = ctypes.POINTER(ctypes.c_double)
class DLLWrapper(CWrapper):
    # To generate the library
    #gcc -shared -o libModel.so -fPIC FULL_MODEL_Audebert.c (-arch x86_64 -> if osx new)

    def __init__(self, cPath, cLibPath = None, cpu_architecture = None):
        """
        In mac, you might have to use architecture = 'x86_64'
        """
        self.parseC(cPath)
        if cPath is None and cLibPath is None:
            raise ValueError('Either a clib or a Cfile must be provided')
        elif cLibPath:
            self.clib = ctypes.cdll.LoadLibrary(cLibPath)
        else:
            # Generate the .so
            newFolder = createRandomFolder()
            pathExtraCFiles = pathlib.Path(os.path.dirname(__file__)) / 'C_sources'
            architecture = '' if cpu_architecture is None else f'-arch {cpu_architecture}'
            cLibPath = os.path.join(newFolder, 'libModel.so')
            invoke.run(f"gcc {cPath} -I {pathExtraCFiles} -shared -o {str(cLibPath)} {architecture} ")
            self.clib = ctypes.cdll.LoadLibrary(str(cLibPath))

    def initConsts(self, constants, states0):
        rates_dummy =  np.empty(len(states0))
        return self.clib.initConsts(constants.ctypes.data_as(c_double_p), rates_dummy.ctypes.data_as(c_double_p), states0.ctypes.data_as(c_double_p))
    
    def computeRates(self, voi, constants, rates, states, algebraic):
        self.clib.computeRates(ctypes.c_double(voi),
                        constants.ctypes.data_as(c_double_p), 
                        rates.ctypes.data_as(c_double_p), 
                        states.ctypes.data_as(c_double_p), 
                        algebraic.ctypes.data_as(c_double_p))
        
    def computeAlgebraic(self, voi, constants, rates, states, algebraic):
        self.clib.computeVariables(ctypes.c_double(voi), 
                                  constants.ctypes.data_as(c_double_p), 
                                  rates.ctypes.data_as(c_double_p), 
                                  states.ctypes.data_as(c_double_p), 
                                  algebraic.ctypes.data_as(c_double_p))
        
    def computeAlgebraicVector(self, voi, constants, rates,  states, algebraic):
        for i,tt in enumerate(voi):
            self.clib.computeVariables(ctypes.c_double(tt), 
                                    constants.ctypes.data_as(c_double_p), 
                                    rates[i].ctypes.data_as(c_double_p), 
                                    states[i].ctypes.data_as(c_double_p), 
                                    algebraic[i].ctypes.data_as(c_double_p))
            

class CythonWrapper(CWrapper):
    def __init__(self, cPath):
        newFolder = pathlib.Path(createRandomFolder())
        pathFile = pathlib.Path(__file__).parent.resolve()
        # Compile and generate the module

        (newFolder / 'Cython').mkdir()
        shutil.copyfile(cPath, newFolder / 'Cython' / 'model.C')
        shutil.copyfile(pathFile / 'Cython' / 'computeRates.h', newFolder / 'Cython' / 'computeRates.h' )
        shutil.copyfile(pathFile / 'Cython' / 'computeRates.pyx', newFolder / 'Cython' / 'computeRates.pyx' )
        shutil.copyfile(pathFile / 'Cython' / 'setup.py', newFolder / 'Cython' / 'setup.py' )

        currentCwd = os.getcwd()
        os.chdir(newFolder / 'Cython')

        try:
            self.module = importlib.import_module('computeRates', 'Cython')
            needBuild = False

        except:
            needBuild = True

        if needBuild:
            os.system('python setup.py  build_ext --inplace') #TODO: Superugly, think of something better!
            self.module = importlib.import_module('computeRates', 'Cython')
        os.chdir(currentCwd)
        self.parseC(cPath)

    def initConsts(self, constants, states0):
        rates_dummy =  np.empty(len(states0))
        self.module.initConst_Cython(constants, rates_dummy, states0)
        return constants, states0
    
    def computeRates(self, voi, constants, rates, states, algebraic):
        self.module.computeRates_Cython(voi,
                        constants, 
                        rates, 
                        states, 
                        algebraic)
        
    def computeAlgebraic(self, voi, constants, rates,  states, algebraic):
        self.module.computeVariables_Cython(voi, 
                                  constants, 
                                  rates, 
                                  states, 
                                  algebraic)
        return algebraic
        
    def computeAlgebraicVector(self, voi, constants, rates,  states, algebraic ):
        self.module.computeVariables_array_Cython(voi, constants, rates,  states, algebraic)
        return algebraic
