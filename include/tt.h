#pragma once
#include "types.h" //needs U64 definition
#include <atomic> // Required for thread safety

// TT Enums
enum { hash_exact, hash_alpha, hash_beta };

// TT Struct Definition
typedef struct {
    U64 hash_key;
    int depth;
    int flag;
    int score;
    int best_move;
} tt_entry;

// Extern declarations (so other files can USE these, but they are DEFINED in tt.cpp)
extern const int hash_entries;
//extern tt_entry *hash_table;
extern std::atomic<tt_entry> *hash_table; //need to wrap it in atomic fro thread safety

// Function signatures
void init_hash_table();
void clear_hash_table();
                //pass hash key and ply as well
int read_hash_entry(U64 hash_key, int alpha, int beta, int depth, int ply, int *tt_best_move);
void write_hash_entry(U64 hash_key, int score, int depth, int hash_flag, int best_move, int ply);