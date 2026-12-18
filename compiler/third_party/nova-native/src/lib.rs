//! Nova's native libraries in one static library: NovaDB's C interface (include/novadb.h) and NovaLM's
//! (include/novalm.h). Their `#[no_mangle]` functions come along with the crates; this file only names them so the
//! linker keeps them.

pub use novadb::ffi as novadb_ffi;
pub use novalm::ffi as novalm_ffi;
