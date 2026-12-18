# The tile dialect (GPU kernels on blocks, docs/KERNELS.md) and its translation to Triton IR: --tile-to-ttir
add_mlir_dialect_library(MLIRTile
    TileDialect.cpp
    TritonExport.cpp
    Translations.cpp

    ADDITIONAL_HEADER_DIRS
    ${PROJECT_SOURCE_DIR}/include/Tile

    DEPENDS
    MLIRTileOpsIncGen

    LINK_LIBS PUBLIC
    MLIRIR
    MLIRArithDialect
    MLIRFuncDialect
    MLIRSCFDialect
    MLIRSideEffectInterfaces
    MLIRTranslateLib
)
