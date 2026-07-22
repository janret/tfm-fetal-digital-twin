import os, uuid, invoke, shutil
from . import cellml2c

def createRandomFolder():
    folder = '/tmp/' + str(uuid.uuid4())
    os.mkdir(folder)
    return folder

def generateLibrary(paths, folder = None, libname = 'solver.so', sundials_include_path = '/usr/local/include', sundials_lib_path = '/usr/local/lib'):
    if folder is None:
        folder = createRandomFolder()
    objects = []
    compileInstructions = []
    currentPath = os.getcwd()
    for p in paths:
        newPath = folder + '/' + os.path.basename(p)
        if not os.path.exists(newPath):
            shutil.copyfile(p, newPath)
        if p.endswith('.cpp') or p.endswith('.c'):
            if p.endswith('.c'):
                compiler = 'gcc -std=c99 -fPIC'
            else:
                compiler = 'g++ -std=c++11 -fPIC'
            oName = os.path.join(folder, os.path.basename(p).split('.')[0] + '.o')
            instruction = (f'{compiler} -c {os.path.basename(p)} -I {sundials_include_path} -o {oName}')
            compileInstructions.append(instruction)
            objects.append(oName)
    try:
        os.chdir(folder)
        for o in compileInstructions:
            invoke.run(o)
        invoke.run(f'g++ -fPIC -shared -o {os.path.join(folder, libname)} {" ".join(objects)}  -L {sundials_lib_path} -lsundials_core -lsundials_cvode -lsundials_kinsol')
    finally:
        os.chdir(currentPath)
    return os.path.join(folder, libname), folder

def createLibraryFromSource(file, **kwargs):
    """
    Creates a shared library. file must be either a cellml file, a c file or a cpp file
    """
    file = str(file)
    path = os.path.dirname(__file__)
    pathToSources = ['c_solver_gb.cpp', 'common.cpp', 'model.h', 'common.h' , 'utils.cpp']
    pathToSources = [os.path.join(path, 'Cpp_sources', p) for p in pathToSources]
    folder = createRandomFolder()
    if file.endswith('.cellml'):
        fileC =  os.path.join(folder, 'model.c')
        cellml2c.buildCFromCellml(file, fileC)
        pathToSources.append(fileC)
    elif file.endswith('.cpp') or file.endswith('.c'):
        pathToSources.append(file)
    else:
        raise ValueError('File type not supported should be either of [cellml, cpp, c]')
    generateLibrary(pathToSources, folder, **kwargs)
    return os.path.join(folder, 'solver.so')

