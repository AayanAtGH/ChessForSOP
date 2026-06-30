//Negamax, Quiescence, Time management?
//iterative deepening, search_position

#include "../include/search.h"
#include "../include/thread.h"
#include "../include/evaluate.h"
#include "../include/tt.h"
#include "../include/movegen.h"

#include <iostream>

std::atomic<bool> search_stopped{false};
std::vector<std::thread> search_threads;
std::vector<ThreadState> thread_states;



#ifdef _WIN32
    #include <windows.h>
#else
    #include <sys/time.h>
#endif

// Global time management variables (can also be declared extern in search.h)
int time_set = 0;
long long stop_time = 0;

// Cross-platform time getter
long long get_time_ms() {
#ifdef _WIN32
    return GetTickCount();
#else
    struct timeval time_value;
    gettimeofday(&time_value, NULL);
    return time_value.tv_sec * 1000 + time_value.tv_usec / 1000;
#endif
}


// Helper to check time/GUI input (implement this based on your previous check_up logic)
/*extern*/ void check_up(){
    // If a time limit is active and we have crossed it
    if (time_set == 1 && get_time_ms() >= stop_time) {
        // Safely flip the kill-switch for all threads
        search_stopped.store(true, std::memory_order_relaxed);
    }
}




// MVV LVA [attacker][victim]
static int mvv_lva[12][12] = {
 	105, 205, 305, 405, 505, 605,  105, 205, 305, 405, 505, 605,
	104, 204, 304, 404, 504, 604,  104, 204, 304, 404, 504, 604,
	103, 203, 303, 403, 503, 603,  103, 203, 303, 403, 503, 603,
	102, 202, 302, 402, 502, 602,  102, 202, 302, 402, 502, 602,
	101, 201, 301, 401, 501, 601,  101, 201, 301, 401, 501, 601,
	100, 200, 300, 400, 500, 600,  100, 200, 300, 400, 500, 600,

	105, 205, 305, 405, 505, 605,  105, 205, 305, 405, 505, 605,
	104, 204, 304, 404, 504, 604,  104, 204, 304, 404, 504, 604,
	103, 203, 303, 403, 503, 603,  103, 203, 303, 403, 503, 603,
	102, 202, 302, 402, 502, 602,  102, 202, 302, 402, 502, 602,
	101, 201, 301, 401, 501, 601,  101, 201, 301, 401, 501, 601,
	100, 200, 300, 400, 500, 600,  100, 200, 300, 400, 500, 600
};

// Now requires ThreadState to check local bitboards
static inline int score_move(ThreadState* ts, int move, int tt_best_move) {
    if (move == tt_best_move) return 30000;

    if (get_move_captureflag(move)) {
        int target_piece = P;
        
        // Use the thread's local board to find pieces
        int start_piece = (ts->board.side == white) ? p : P;
        int end_piece = (ts->board.side == white) ? k : K;
        
        for (int bb_piece = start_piece; bb_piece <= end_piece; bb_piece++) {
            if (get_bit(ts->board.bitboards[bb_piece], get_move_target(move))) {
                target_piece = bb_piece;
                break;
            }
        }
        return mvv_lva[get_move_piece(move)][target_piece];
    }
    
    return 0; // Quiet moves
}

// Now passes the ThreadState down to score_move
static inline void sort_moves(ThreadState* ts, moves *move_list, int tt_best_move) {
    int move_scores[256]; 
    
    for (int count = 0; count < move_list->count; count++) {
        move_scores[count] = score_move(ts, move_list->moves[count], tt_best_move);
    }
    
    for (int current_move = 0; current_move < move_list->count; current_move++) {
        for (int next_move = current_move + 1; next_move < move_list->count; next_move++) {
            if (move_scores[current_move] < move_scores[next_move]) {
                int temp_score = move_scores[current_move];
                move_scores[current_move] = move_scores[next_move];
                move_scores[next_move] = temp_score;
                
                int temp_move = move_list->moves[current_move];
                move_list->moves[current_move] = move_list->moves[next_move];
                move_list->moves[next_move] = temp_move;
            }
        }
    }
}







int quiescence(ThreadState* ts, int alpha, int beta) {
    // 1. Thread safety check: Stop immediately if search was aborted globally
    if (search_stopped.load(std::memory_order_relaxed)) return 0;

    // 2. Local Node Counting & Periodic GUI Check
    ts->nodes++;
    if ((ts->nodes & 2047) == 0 /*&& ts->thread_id == 0*/) {
        check_up(); // all threads see clock
    }

    // 3. Prevent array out-of-bounds on the accumulator stack at extreme depths
    if (ts->ply >= MAX_PLY - 1) {
        return evaluate(&ts->board, ts->acc_stack[ts->ply]);
    }

    // 4. Stand-pat evaluation (the baseline score if no captures are made)
    // Passes the local board pointer and the current thread's accumulated NNUE state
    int stand_pat = evaluate(&ts->board, ts->acc_stack[ts->ply]);

    // Fail-hard beta cutoff
    if (stand_pat >= beta) {
        return beta;
    }

    // Update alpha if the static evaluation is better than current alpha
    if (stand_pat > alpha) {
        alpha = stand_pat;
    }

    // 5. Generate all moves and filter for captures
    moves move_list[1];
    move_list[0].count = 0;
    generate_moves(&ts->board, move_list);
    
    // Optional: If you have a dedicated capture sorting routine, call it here
    // sort_captures(move_list); 

    // 6. Loop through generated moves
    for (int count = 0; count < move_list->count; count++) {
        int move = move_list->moves[count];

        // Quiescence search only looks at tactical moves (captures) to quiet the position
        if (!get_move_captureflag(move)) {
            continue;
        }

        // Deep copy the local board state for an unmake/takeback operation
        Board board_copy = ts->board;

        // Perform thread-isolated incremental NNUE update for the target move
        UpdateAccumulatorForMove(ts->acc_stack[ts->ply + 1], ts->acc_stack[ts->ply], move, &ts->board);

        ts->ply++;

        // Execute the move on this thread's unique board configuration
        // Using all_moves or a dedicated only_captures flag depending on your engine parameters
        if (make_move(&ts->board, move, all_moves) == 0) {
            ts->ply--;
            ts->board = board_copy; // RESTORE THE CORRUPTED BOARD
            continue; // The move was illegal (e.g., left the king in check), skip it
        }

        // Recursive evaluation call passing down the isolated thread state
        int score = -quiescence(ts, -beta, -alpha);

        // Take back the move
        ts->ply--;
        ts->board = board_copy;

        // If another thread or the master thread flagged a stop, return immediately
        if (search_stopped.load(std::memory_order_relaxed)) return 0;

        // Beta cutoff check
        if (score >= beta) {
            return beta;
        }

        // Alpha update
        if (score > alpha) {
            alpha = score;
        }
    }

    // Return the best score found within the window
    return alpha;
}




int negamax(ThreadState* ts, int alpha, int beta, int depth) {
    // 1. Thread safety check: Stop immediately if another thread or GUI aborted us
    if (search_stopped.load(std::memory_order_relaxed)) return 0;

    // 2. Local Node Counting & Time Checking
    ts->nodes++;
    if ((ts->nodes & 2047) == 0 /*&& ts->thread_id == 0*/) {
        check_up(); // all threads see clock
    }

    // 3. Board state checks (notice we pass &ts->board)
    int in_check = is_square_attacked(&ts->board, 
        (ts->board.side == white) ? get_ls1b_index(ts->board.bitboards[K]) : get_ls1b_index(ts->board.bitboards[k]), 
        ts->board.side ^ 1);
    
    if (in_check) depth++;

    if (depth == 0) {
        return quiescence(ts, alpha, beta);
    }

    // 4. Mate distance pruning
    int mate_value = 49000 - ts->ply;
    if (alpha < -mate_value) alpha = -mate_value;
    if (beta > mate_value - 1) beta = mate_value - 1;
    if (alpha >= beta) return alpha;

    // 5. Read from the shared Transposition Table safely
    int hash_flag = hash_alpha;
    int tt_best_move = 0;

    //-------------------------------------------------------TESTING-----------------------------------------------------------------------
    int tt_score = read_hash_entry(ts->board.hash_key, alpha, beta, depth, ts->ply, &tt_best_move);
    if (ts->ply > 0 && tt_score != 100000) {
        return tt_score; 
    }
    //-----------------------------------------------------------------------------------------------------------------------------------

    int legal_moves = 0;
    int best_sofar = 0;

    moves move_list[1];
    move_list[0].count = 0;
    generate_moves(&ts->board, move_list);
    sort_moves(ts, move_list, tt_best_move); // Make sure sort_moves is updated to not use globals!

    for (int count = 0; count < move_list->count; count++) {
        int move = move_list->moves[count];
        
        // 6. Deep copy the board for take_back later
        Board board_copy = ts->board;

        // 7. Accumulator Update (Thread isolated!)
        UpdateAccumulatorForMove(ts->acc_stack[ts->ply + 1], ts->acc_stack[ts->ply], move, &ts->board);

        ts->ply++;

        // Make the move on this thread's specific board
        if (make_move(&ts->board, move, all_moves) == 0) {
            ts->ply--;
            ts->board = board_copy; // RESTORE THE CORRUPTED BOARD
            continue; // Illegal move
        }

        legal_moves++;

        // Recursive call passing the thread state
        int score = -negamax(ts, -beta, -alpha, depth - 1); 
        
        ts->ply--;
        ts->board = board_copy; // take_back()

        if (search_stopped.load(std::memory_order_relaxed)) return 0;

        if (score >= beta) {
            // Write to shared TT safely
            write_hash_entry(ts->board.hash_key, beta, depth, hash_beta, move, ts->ply);
            return beta; 
        }

        if (score > alpha) {
            hash_flag = hash_exact;
            alpha = score;
            
            // Only update the actual best move if we are at the root
            if (ts->ply == 0) {
                best_sofar = move;
                ts->best_move = move; 
            }
        }
    }

    if (legal_moves == 0) {
        if (in_check) return -49000 + ts->ply; // Checkmate
        else return 0; // Stalemate
    }

    //-------------------------------------------------------TESTING-----------------------------------------------------------------------
    write_hash_entry(ts->board.hash_key, alpha, depth, hash_flag, best_sofar, ts->ply);
    //-----------------------------------------------------------------------------------------------------------------------------------
    return alpha;
}






void iterative_deepening(ThreadState* ts, int max_depth) {
    int score = 0;
    
    // We loop from depth 1 to the thread's assigned max_depth
    for (int current_depth = 1; current_depth <= max_depth; current_depth++) {
        
        int previous_best_move = ts->best_move;

        // Call the root negamax for this thread
        score = negamax(ts, -50000, 50000, current_depth);
        
        // If the search was aborted mid-depth, discard the corrupted result
        if (search_stopped.load(std::memory_order_relaxed)) {
            if (previous_best_move != 0) ts->best_move = previous_best_move;
            break; 
        }

        // ONLY Thread 0 reports its progress to the UCI GUI. 
        // Helper threads stay completely silent.
        if (ts->thread_id == 0) {
            if (score > 48000) {
                int mate_in_moves = (49000 - score + 1) / 2;
                printf("info score mate %d depth %d nodes %llu\n", mate_in_moves, current_depth, ts->nodes);
            } 
            else if (score < -48000) {
                int mate_in_moves = (49000 + score + 1) / 2;
                printf("info score mate -%d depth %d nodes %llu\n", mate_in_moves, current_depth, ts->nodes);
            } 
            else {
                printf("info score cp %d depth %d nodes %llu\n", score, current_depth, ts->nodes);
            }
        }
    }
    
    // Fallback: if instant abort and no move found, pick the first legal move
    if (ts->best_move == 0) {
        moves move_list[1];
        generate_moves(&ts->board, move_list);
        for (int i = 0; i < move_list->count; i++) {
            Board copy = ts->board; // Copy state
            if (make_move(&ts->board, move_list->moves[i], all_moves)) {
                ts->best_move = move_list->moves[i];
                ts->board = copy; // Take back
                break;
            }
        }
    }
}




void search_position(Board* root_board, int max_depth, int num_threads) {
    // 1. Reset the atomic stop flag
    search_stopped.store(false, std::memory_order_relaxed);
    
    // 2. Clear previous threads and resize state array
    search_threads.clear();
    thread_states.resize(num_threads);

    // 3. Spin up the workers
    for (int i = 0; i < num_threads; i++) {
        // Isolate memory for this specific thread
        thread_states[i].thread_id = i;
        thread_states[i].board = *root_board; // Deep copy the board state
        thread_states[i].nodes = 0;
        thread_states[i].ply = 0;
        thread_states[i].best_move = 0;
        
        // Refresh NNUE accumulator for this thread's root position
        RefreshAccumulator(thread_states[i].acc_stack[0], &thread_states[i].board);

        // Spawn OS thread
        search_threads.push_back(std::thread([i, max_depth]() {
            // Lazy SMP trick: Give helper threads slightly different starting depths
            // so they don't search the exact same nodes synchronously.
            int thread_depth = max_depth + (i % 2); 
            
            iterative_deepening(&thread_states[i], thread_depth);
        }));
    }

    // 4. Wait for all threads to finish their execution
    for (auto& t : search_threads) {
        if (t.joinable()) {
            t.join();
        }
    }

    // 5. Thread 0 is the primary authority. Print its best move for the GUI.
    if (thread_states[0].best_move) {
        printf("bestmove ");
        print_move(thread_states[0].best_move);
        printf("\n");
    }
    else {
        printf("bestmove (none)\n"); // UCI standard for checkmate/stalemate
    }
    fflush(stdout);
    
}