import logging,sys
from libcellmlSolver.model import ModelSolver
from libcellmlSolver.libcellMLWrapper import LibcellMLWrapper

try:
    from libcellmlSolver.cwrapping import CythonWrapper, DLLWrapper
except:
    logging.warning('Assimulo not installed... Cannot use the C wrappers, as they require the solver')