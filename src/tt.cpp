//Transposition table logic
//also, implemented some thread related logic   

#include "../include/tt.h"
#include "../include/thread.h" // To access search_stopped
#include <stdlib.h>
#include <string.h>

const int hash_entries = 1048576; 
std::atomic<tt_entry> *hash_table = nullptr;

void init_hash_table() {
    // Allocate memory for the atomic array
    hash_table = new std::atomic<tt_entry>[hash_entries];
    clear_hash_table();
}

void clear_hash_table() {
    tt_entry empty_entry = {0, 0, 0, 0, 0};
    for (int i = 0; i < hash_entries; i++) {
        hash_table[i].store(empty_entry, std::memory_order_relaxed);
    }
}

int read_hash_entry(U64 hash_key, int alpha, int beta, int depth, int ply, int *tt_best_move) {
    // Read the entry safely
    tt_entry entry = hash_table[hash_key & (hash_entries - 1)].load(std::memory_order_relaxed);

    if (entry.hash_key == hash_key) {
        *tt_best_move = entry.best_move;

        if (entry.depth >= depth) {
            int score = entry.score;

            if (score < -48000) score += ply;
            if (score > 48000) score -= ply;

            if (entry.flag == hash_exact) return score;
            if ((entry.flag == hash_alpha) && (score <= alpha)) return alpha; 
            if ((entry.flag == hash_beta) && (score >= beta)) return beta;    
        }
    }
    return 100000; 
}

void write_hash_entry(U64 hash_key, int score, int depth, int hash_flag, int best_move, int ply) {
    if (search_stopped.load(std::memory_order_relaxed)) return;

    if (score < -48000) score -= ply;
    if (score > 48000) score += ply;

    tt_entry new_entry;
    new_entry.hash_key = hash_key;
    new_entry.score = score;
    new_entry.flag = hash_flag;
    new_entry.depth = depth;
    new_entry.best_move = best_move;

    // Write the entry safely
    hash_table[hash_key & (hash_entries - 1)].store(new_entry, std::memory_order_relaxed);
}