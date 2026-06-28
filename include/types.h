//Typedefs (U64), enums (pieces, squares), macros


#pragma once // Prevents this file from being included twice in the same compile chain

#define U64 unsigned long long
#define MAX_PLY 256 // Increased from 128


#define set_bit(bitboard, square) ((bitboard) |= (1ULL << (square)))
#define get_bit(bitboard, square) ((bitboard) & (1ULL << (square)))
#define pop_bit(bitboard, square) ((get_bit(bitboard, square) ? (bitboard) ^= (1ULL << (square)) : 0))

// count bits within a bitboard (Brian Kernighan's algorithm)
static inline int count_bits(U64 bitboard) {
    int count = 0;
    while(bitboard) {
        count++;
        bitboard &= (bitboard - 1); // reset LS1B
    }
    return count;
}

// get least significant first bit index
static inline int get_ls1b_index(U64 bitboard) {
    if(bitboard) {
        // count trailing bits before LS1B
        return count_bits((bitboard & -bitboard) - 1);
    } else {
        return -1;
    }
}


#define encode_move(source, target, piece, promoted, capture, doublep, enpassant, castling) \
    ((source) | ((target) << 6) | ((piece) << 12) | ((promoted) << 16) | \
    ((capture) << 20) | ((doublep) << 21) | ((enpassant) << 22) | ((castling) << 23))

#define get_move_source(move) ((move) & 0x3f)
#define get_move_target(move) (((move) & 0xfc0) >> 6)
#define get_move_piece(move) (((move) & 0xf000) >> 12)
#define get_move_prom(move) (((move) & 0xf0000) >> 16)
#define get_move_captureflag(move) ((move) & 0x100000)
#define get_move_doublepflag(move) ((move) & 0x200000)
#define get_move_enpassantflag(move) ((move) & 0x400000)
#define get_move_castlingflag(move) ((move) & 0x800000)


// Board Squares
enum {
    a8, b8, c8, d8, e8, f8, g8, h8,
    a7, b7, c7, d7, e7, f7, g7, h7,
    a6, b6, c6, d6, e6, f6, g6, h6,
    a5, b5, c5, d5, e5, f5, g5, h5,
    a4, b4, c4, d4, e4, f4, g4, h4,
    a3, b3, c3, d3, e3, f3, g3, h3,
    a2, b2, c2, d2, e2, f2, g2, h2,
    a1, b1, c1, d1, e1, f1, g1, h1, no_sq
};

// Pieces
enum { P, N, B, R, Q, K, p, n, b, r, q, k };

// Colors
enum { white, black, both };

// Slider Piece Types
enum { rook, bishop };

// Castling Rights
enum { wk=1, wq=2, bk=4, bq=8 };

// Move Types
enum { all_moves, only_captures };