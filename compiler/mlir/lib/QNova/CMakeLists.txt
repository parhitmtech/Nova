# The qnova dialect and its passes, MLIRQNova: decompose, schedule and stats (docs/QUANTUM.md)
add_mlir_dialect_library(MLIRQNova
    QNovaDialect.cpp
    QNovaOps.cpp
    Decompose.cpp
    Schedule.cpp
    Machine.cpp
    Stats.cpp
    Qubits.cpp
    ParameterShift.cpp

    ADDITIONAL_HEADER_DIRS
    ${PROJECT_SOURCE_DIR}/include/QNova

    DEPENDS
    MLIRQNovaOpsIncGen

    LINK_LIBS PUBLIC
    MLIRIR
    MLIRArithDialect
    MLIRFuncDialect
    MLIRSCFDialect
    MLIRPass
    MLIRSideEffectInterfaces
    MLIRLoopLikeInterface
    MLIRTransforms
    MLIRTransformUtils
)
