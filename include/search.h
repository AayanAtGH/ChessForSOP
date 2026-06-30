#pragma once
#include "board.h"
#include "thread.h"

// Search Core
void search_position(Board* root_board, int max_depth, int num_threads);
int negamax(ThreadState* ts, int alpha, int beta, int depth);
int quiescence(ThreadState* ts, int alpha, int beta);

// Time Management
extern int time_set;
extern long long stop_time;
long long get_time_ms();
void check_up();