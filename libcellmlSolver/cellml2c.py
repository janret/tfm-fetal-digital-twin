import libcellml, os, os.path, shutil

def buildCFromCellml(pathFile, outputCFile):
    read_file = open(pathFile, "r")
    parser = libcellml.Parser()
    parser.setStrict(False)
    model = parser.parseModel(read_file.read())
    model.name()

    if(model.hasUnresolvedImports()):

        # Create an Importer instance.
        importer = libcellml.Importer()
        importer.setStrict(False)
        # Submit the model to the import
        # er and the absolute location 
        # against which the import reference paths will be resolved.
        importer.resolveImports(model, os.path.dirname(pathFile))
        print(importer.errorCount())
        for i in range(importer.errorCount()):
            print(importer.error(i).description())
        if (importer.errorCount() == 0):
            #print("No errors occurred during import resolution.")
            

            # Print a list of sources that this model requires. This list will 
            # be empty after the model has been flattened.


            # Retrieve a "flattened" (ie: import-free) model from the importer,
            # and use it to over-write the current model.
            model = importer.flattenModel(model)
        else:
            for i in range(importer.errorCount()):
                print(importer.error(i).description())
            raise RuntimeError("Error(s) encountered during import resolution.")
        
    validator = libcellml.Validator()
    validator.validateModel(model)
    if (validator.issueCount() != 0):
        for i in range(validator.issueCount()):
            print(validator.issue(i).description())
        raise RuntimeError("Validation error(s) encountered.")

    analyser = libcellml.Analyser()
    analyser.analyseModel(model)

    if (analyser.errorCount() != 0):
        for i in range(analyser.errorCount()):
            print(analyser.error(i).description())
        raise RuntimeError("Error(s) encountered during analysis.")

    generator = libcellml.Generator()

    # Pass the generator the analysed model for processing.
    generator.setModel(analyser.model())

    # Retrieve and write the interface code (*.h) and implementation code (*.cpp) to files.
    write_file = open(outputCFile, "w")
    write_file.write(generator.implementationCode())
    write_file.close()

    """
    # This you shouldn't need, since it is always the same
    write_file = open("model.h", "w")
    write_file.write(generator.interfaceCode())
    write_file.close()
    """