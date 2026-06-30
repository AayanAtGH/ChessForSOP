#pragma once
#include "board.h"
// Assuming Accumulator is defined in evaluate.h or nnue.h
#include "evaluate.h" 
#include <atomic>
#include <thread>
#include <vector>

// Global atomic flag to safely abort searches across all CPU cores
extern std::atomic<bool> search_stopped;

struct ThreadState {
    int thread_id;
    Board board; 
    
    // Each thread needs its own NNUE stack to prevent evaluation corruption
    Accumulator acc_stack[MAX_PLY]; 
    
    unsigned long long nodes;
    int ply;
    int best_move;
    
    // Add history heuristics and killer moves here later
};

// Global thread pool and state arrays
extern std::vector<std::thread> search_threads;
extern std::vector<ThreadState> thread_states;