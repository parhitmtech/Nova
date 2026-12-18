# Nova's analyses of the nova dialect, NovaAnalysis: --nova-memory-report (docs/MEMORY_BUDGETS.md, M1)
add_mlir_library(NovaAnalysis
    MemoryReport.cpp

    ADDITIONAL_HEADER_DIRS
    ${PROJECT_SOURCE_DIR}/include/Nova 

    DEPENDS
    MLIRNovaOpsIncGen

    LINK_LIBS PUBLIC
    MLIRNova 
    MLIRFuncDialect
    MLIRArithDialect
    MLIRSCFDialect
    MLIRUBDialect
    NovaConversion
    MLIRQNova
    MLIRLoopLikeInterface
    MLIRSideEffectInterfaces
    MLIRPass
    MLIRTransforms
)