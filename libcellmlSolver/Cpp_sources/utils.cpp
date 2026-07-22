#include "model.h"
#include <string.h>

extern "C" int  get_nStates() {
    return STATE_COUNT;
}

extern "C" int  get_nVars() {
    return VARIABLE_COUNT;
}

extern "C" int  get_nextConst(char *name, char *component, int n) {
    while (n < VARIABLE_COUNT and VARIABLE_INFO[n].type != CONSTANT) {
        n++;
    }
    if (n == VARIABLE_COUNT) {
        return -1;
    }
    strcpy(name, VARIABLE_INFO[n].name);
    strcpy(component, VARIABLE_INFO[n].component);
    return n + 1;
}
extern "C" int  get_nextVar(char *name, char *component, int n) { /* Returns both algebraic and computed*/
    while (n < VARIABLE_COUNT and VARIABLE_INFO[n].type == CONSTANT) {
        n++;
    }
    if (n == VARIABLE_COUNT) {
        return -1;
    }
    strcpy(name, VARIABLE_INFO[n].name);
    strcpy(component, VARIABLE_INFO[n].component);
    return n + 1;
}

extern "C" void get_state(char *name, char *component, int n) {
    strcpy(name, STATE_INFO[n].name);
    strcpy(component, STATE_INFO[n].component);
}