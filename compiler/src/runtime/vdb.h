#ifndef NOVA_VDB_H
#define NOVA_VDB_H
// The vdb_* built-ins (vdb.cc): NovaDB indexes as int handles. Each stops the program with R0013 on failure.

#include <string>

int vdb_new(bool hnsw, int dim, const std::string& metric, int line);  // vdb_flat, vdb_hnsw
int vdb_open(const std::string& path, bool load, int line);          // vdb_open (mapped), vdb_load (in memory)
int vdb_add(int db, int tensor, int line);                           // the vector's id
int vdb_search(int db, int tensor, int k, int ef, int line);         // a k x 2 tensor: id, distance
void vdb_save(int db, const std::string& path, int line);
int vdb_len(int db, int line);
void vdb_free(int db, int line);
int vdb_auto(int dim, const std::string& metric, double vectors, double queries, int line);  // NovaDB V4
void vdb_budget(int db, double bytes, int line);
double vdb_bytes(int db, int line);
void vdb_delete(int db, int id, int line);                                                   // NovaDB V5
int vdb_live(int db, int line);
void vdb_set_tag(int db, int id, int tag, int line);
int vdb_search_tagged(int db, int tensor, int k, int tag, int ef, int line);
void vdb_quantize(int db, int line);

#endif
