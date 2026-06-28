#pragma once
#include "types.h" //needs U64 definition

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
extern tt_entry *hash_table;

// Function signatures
void init_hash_table();
void clear_hash_table();
int read_hash_entry(int alpha, int beta, int depth, int *tt_best_move);
void write_hash_entry(int score, int depth, int hash_flag, int best_move);