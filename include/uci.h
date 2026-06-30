#pragma once
#include "board.h"

// Master UCI Loop
void uci_loop();

// Helpers
int parse_move(Board *board, const char *move_string);
void parse_position(const char *command);
void parse_go(const char *command);

// Global thread count variable so the GUI can adjust it
extern int engine_thread_count;