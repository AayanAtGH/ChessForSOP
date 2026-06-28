//Define the Board struct/class here

#pragma once
#include "types.h" // Gives access to U64, enums, and macros

// Define the struct using typedef so we don't have to type "struct Board" every time
typedef struct {
    U64 bitboards[12];
    U64 occupancies[3];
    int side;
    int enpassant;
    int castle;
    U64 hash_key;
} Board;

// --- Function Prototypes ---
// Notice how every function takes a pointer to the Board state

void parse_fen(Board *board, const char *fen);
void print_board(const Board *board);

// Returns 1 if legal, 0 if illegal
int make_move(Board *board, int move, int move_flag);

// Hash generation
void init_random_keys();
U64 generate_hash_key(const Board *board);

// Extern declarations for global lookup tables that the board needs
extern U64 piece_keys[12][64];
extern U64 enpassant_keys[64];
extern U64 castle_keys[16];
extern U64 side_key;
extern const char *square_to_coordinates[];
extern int char_pieces[128];
extern char ascii_pieces[12];
#ifndef _WIN64
extern const char *unicode_pieces[12];
#endif


extern const int castling_rights[64];