// The header must also compile as C++ and link with C names.
#include "qcore.h"

int main() { return qcore_abi_version() == QCORE_ABI_VERSION ? 0 : 1; }
