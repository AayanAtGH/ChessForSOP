#pragma once
#include "types.h"
#include "board.h"

// Move list structure
typedef struct {
    int moves[256];
    int count;
} moves;

// --- Move Generation Interface ---

// Initialize all pre-calculated attack tables (call this once at startup)
void init_leapers_attacks();
void init_sliders_attacks(int is_bishop);
void init_magic_numbers();

U64 get_random_U64_number();

// Attack checking
int is_square_attacked(const Board *board, int square, int side);

// Move generation
void generate_moves(const Board *board, moves *move_list);

// Move list utilities
void add_move(moves *move_list, int move);
void print_move(int move);
void print_move_list(const moves *move_list);