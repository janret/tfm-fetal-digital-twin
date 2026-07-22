#include "common.h"

extern "C" {
#include "model.h"
}

#include <cvode/cvode.h>
#include <nvector/nvector_serial.h>
#include <sunlinsol/sunlinsol_dense.h>

#include <fstream>
#include <iostream>

typedef struct {
    void (*computeRates)(double, double *, double *, double *);
    double *variables;
} UserOdeData;

int func(double voi, N_Vector y, N_Vector yDot, void *userData)
{
    UserOdeData *realUserData = (UserOdeData *) userData;
    //  void computeRates(double voi, double *states, double *rates, double *variables);

    realUserData->computeRates(voi,  N_VGetArrayPointer_Serial(y), N_VGetArrayPointer_Serial(yDot), realUserData->variables);
    return 0;
}
extern "C" void solve( 
        int nVois,
        double* vois, double *states0,  double * variables0, 
        double *variables_out, double *states_out,
        int *index_vars_out, int nVarsOut)
        {
            double * states = new double[STATE_COUNT];
            double * rates = new double[STATE_COUNT];
            double * variables = new double[VARIABLE_COUNT];

            for (int i = 0; i < STATE_COUNT; ++i) {
                states[i] = states0[i];
            }


            SUNContext context;
            SUNContext_Create(0, &context);

            // Create our CVODE solver.
            void *solver = CVodeCreate(CV_BDF, context);

            // Initialise our CVODE solver.
            N_Vector y = N_VMake_Serial(STATE_COUNT, states, context);

            CVodeInit(solver, func, vois[0], y);

            UserOdeData userData = { computeRates, variables};
            CVodeSetUserData(solver, &userData);

            // Set our maximum number of steps.

            CVodeSetMaxNumSteps(solver, 99999);

            // Set our linear solver.

            SUNMatrix matrix = SUNDenseMatrix(STATE_COUNT, STATE_COUNT, context);
            SUNLinearSolver linearSolver = SUNLinSol_Dense(y, matrix, context);

            CVodeSetLinearSolver(solver, linearSolver, matrix);

            // Set our relative and absolute tolerances.

            CVodeSStolerances(solver, 1.0e-7, 1.0e-7);


            // Copy the constants (to be double safe, copy all the variables)
            for (int j = 0; j < VARIABLE_COUNT; ++j) 
                    variables[j] = variables0[j];
            // Initialise the computed variables
            computeComputedConstants(variables);
            
            // void computeVariables(double voi, double *states, double *rates, double *variables);
            computeVariables(vois[0], states0, rates, variables); 

            //Copy the variables for the out   
            for (int j = 0; j < nVarsOut; ++j) 
                    variables_out[j] = variables[index_vars_out[j]];
            // Copy the initial values 
            for (int j = 0; j < STATE_COUNT; ++j) 
                    states_out[j] = states0[j];

            // Run our model.
            for (int i = 1; i < nVois; ++i) {
                // Integrate our model.
                double voi;
                CVode(solver, vois[i], y, &voi, CV_NORMAL);

                // Store Compute our variables.
                for (int j = 0; j < STATE_COUNT; ++j) 
                    states_out[i * STATE_COUNT + j] = states[j];
                                
                                        
                computeVariables(voi, states ,rates, variables);               
                for (int j = 0; j < nVarsOut; ++j) 
                    variables_out[i * nVarsOut + j] = variables[index_vars_out[j]]; // Copy only the algebraic variables
            }

            // Clean up after ourselves.

            SUNLinSolFree(linearSolver);
            SUNMatDestroy(matrix);
            N_VDestroy_Serial(y);
            CVodeFree(&solver);
            SUNContext_Free(&context);


            delete[] states;
            delete[] rates;
            delete[] variables;
        }

