//FEN parsing, print board, state updates

#include <stdio.h>
#include <string.h>
#include "../include/board.h"
#include "../include/movegen.h"



// --- Global Data Definitions ---
U64 piece_keys[12][64];
U64 enpassant_keys[64];
U64 castle_keys[16];
U64 side_key;

// FEN parsing helpers
int char_pieces[128] = {0}; // Ensure this gets populated like your original code, or copy your original array

void init_char_pieces() {   //WILL HAVE TO CALL THIS IN INIT ALL FUNCTION
    char_pieces['P'] = P; char_pieces['N'] = N; char_pieces['B'] = B; 
    char_pieces['R'] = R; char_pieces['Q'] = Q; char_pieces['K'] = K;
    char_pieces['p'] = p; char_pieces['n'] = n; char_pieces['b'] = b; 
    char_pieces['r'] = r; char_pieces['q'] = q; char_pieces['k'] = k;
}


const char *square_to_coordinates[] = {
    "a8", "b8", "c8", "d8", "e8", "f8", "g8", "h8",
    "a7", "b7", "c7", "d7", "e7", "f7", "g7", "h7",
    "a6", "b6", "c6", "d6", "e6", "f6", "g6", "h6",
    "a5", "b5", "c5", "d5", "e5", "f5", "g5", "h5",
    "a4", "b4", "c4", "d4", "e4", "f4", "g4", "h4",
    "a3", "b3", "c3", "d3", "e3", "f3", "g3", "h3",
    "a2", "b2", "c2", "d2", "e2", "f2", "g2", "h2",
    "a1", "b1", "c1", "d1", "e1", "f1", "g1", "h1"
};

// --- Missing Hash Initialization Function ---
extern U64 get_random_U64_number(); // From movegen.cpp

void init_random_keys() {
    for (int piece = P; piece <= k; piece++) {
        for (int square = 0; square < 64; square++) {
            piece_keys[piece][square] = get_random_U64_number();
        }
    }
    for (int square = 0; square < 64; square++) {
        enpassant_keys[square] = get_random_U64_number();
    }
    for (int i = 0; i < 16; i++) {
        castle_keys[i] = get_random_U64_number();
    }
    side_key = get_random_U64_number();
}


U64 generate_hash_key(const Board *board) {
    U64 final_key = 0ULL;
    
    // 1. Hash pieces on the board
    for (int piece = P; piece <= k; piece++) {
        U64 bitboard = board->bitboards[piece];
        while (bitboard) {
            int square = get_ls1b_index(bitboard);
            final_key ^= piece_keys[piece][square];
            bitboard &= bitboard - 1; // Clear LS1B
        }
    }
    
    // 2. Hash en passant square if available
    if (board->enpassant != no_sq) {
        final_key ^= enpassant_keys[board->enpassant];
    }
    
    // 3. Hash castling rights
    final_key ^= castle_keys[board->castle];
    
    // 4. Hash side to move (only if it is black's turn)
    if (board->side == black) {
        final_key ^= side_key;
    }
    
    return final_key;
}



// castling rights update constants
const int castling_rights[64] = {
     7, 15, 15, 15,  3, 15, 15, 11,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
    13, 15, 15, 15, 12, 15, 15, 14
};


// Temporarily declare this until we create movegen.h
extern int is_square_attacked(const Board *board, int square, int side);

void parse_fen(Board *board, const char *fen) {
    // Reset board position using the pointer
    memset(board->bitboards, 0ULL, sizeof(board->bitboards));
    memset(board->occupancies, 0ULL, sizeof(board->occupancies));
    
    board->side = 0;
    board->enpassant = no_sq;
    board->castle = 0;
    
    // ... [Paste the rest of your original parse_fen code here] ...
    // loop over board ranks
    for (int rank = 0; rank < 8; rank++)
    {
        for (int file = 0; file < 8; file++)
        {
            // init current square
            int square = rank * 8 + file;
            
            // match ascii pieces within FEN string
            if ((*fen >= 'a' && *fen <= 'z') || (*fen >= 'A' && *fen <= 'Z'))
            {
                // init piece type
                int piece = char_pieces[*fen];
                
                // set piece on corresponding bitboard
                set_bit(board->bitboards[piece], square);
                
                // increment pointer to FEN string
                fen++;
            }
            
            // match empty square numbers within FEN string
            if (*fen >= '0' && *fen <= '9')
            {
                // init offset (convert char 0 to int 0)
                int offset = *fen - '0';
                
                // define piece variable
                int piece = -1;
                
                // loop over all piece bitboards
                for (int bb_piece = P; bb_piece <= k; bb_piece++)
                {
                    // if there is a piece on current square
                    if (get_bit(board->bitboards[bb_piece], square))
                        // get piece code
                        piece = bb_piece;
                }
                
                // on empty current square
                if (piece == -1)
                    // decrement file
                    file--;
                
                // adjust file counter
                file += offset;
                
                // increment pointer to FEN string
                fen++;
            }
            
            // match rank separator
            if (*fen == '/')
                // increment pointer to FEN string
                fen++;
        }
    }
    
    // got to parsing side to move (increment pointer to FEN string)
    fen++;
    
    // parse side to move
    //(*fen == 'w') ? (side = white) : (side = black);
    board->side = (*fen == 'w') ? white : black;

    // go to parsing castling rights
    fen += 2;
    
    // parse castling rights
    while (*fen != ' ')
    {
        switch (*fen)
        {
            case 'K': board->castle |= wk; break;
            case 'Q': board->castle |= wq; break;
            case 'k': board->castle |= bk; break;
            case 'q': board->castle |= bq; break;
            case '-': break;
        }

        // increment pointer to FEN string
        fen++;
    }
    
    // got to parsing enpassant square (increment pointer to FEN string)
    fen++;
    
    // parse enpassant square
    if (*fen != '-')
    {
        // parse enpassant file & rank
        int file = fen[0] - 'a';
        int rank = 8 - (fen[1] - '0');
        
        // init enpassant square
        board->enpassant = rank * 8 + file;
    }
    
    // no enpassant square
    else
        board->enpassant = no_sq;
    
    // loop over white pieces bitboards
    for (int piece = P; piece <= K; piece++)
        // populate white occupancy bitboard
        board->occupancies[white] |= board->bitboards[piece];
    
    // loop over black pieces bitboards
    for (int piece = p; piece <= k; piece++)
        // populate white occupancy bitboard
        board->occupancies[black] |= board->bitboards[piece];
    
    // init all occupancies
    board->occupancies[both] |= board->occupancies[white];
    board->occupancies[both] |= board->occupancies[black];
    
    // At the end:
    board->hash_key = generate_hash_key(board);

}

void print_board(const Board *board) {
    // ... [Paste your original print_board code here] ...
    
    // Change things like:
    // if(get_bit(bitboards[bb_piece], square))
    // To:
    // if(get_bit(board->bitboards[bb_piece], square))
}

int make_move(Board *board, int move, int move_flag) {
    // quiet moves
    if (move_flag == all_moves) {

        int source_square = get_move_source(move);
        int target_square = get_move_target(move);
        int piece = get_move_piece(move);
        int promoted_piece = get_move_prom(move);

        int capture = get_move_captureflag(move);
        int doublep = get_move_doublepflag(move);
        int enpass = get_move_enpassantflag(move);
        int castling = get_move_castlingflag(move);

        // move piece
        pop_bit(board->bitboards[piece], source_square);
        set_bit(board->bitboards[piece], target_square);
        
        // hash piece
        board->hash_key ^= piece_keys[piece][source_square];
        board->hash_key ^= piece_keys[piece][target_square];

        // ... [Paste the rest, replacing globals with board->...]
         //handle capture moves
        if(capture){

            //pick up bitboard piece index ranges depending on side
            int start_piece, end_piece;

            //white to move
            if(board->side==white){
                start_piece = p;
                end_piece = k;
            }

            //black to move
            else{
                start_piece = P;
                end_piece = K;
            }

            //loop over bitboards opp to current side to move
            for(int bb_piece=start_piece;bb_piece<=end_piece;bb_piece++){

                //if there is a piece on the target square 
                if(get_bit(board->bitboards[bb_piece],target_square)){

                    //remove it from corresponding bitboard
                    pop_bit(board->bitboards[bb_piece],target_square);

                    //remove from hash key
                    board->hash_key ^= piece_keys[bb_piece][target_square];

                    break;
                }
            }

        }

        //handle pawn promotions
        if(promoted_piece){

            //erase pawn from target_square
            pop_bit(board->bitboards[ ((board->side==white) ? P:p) ], target_square);


            // --> HASH FIX: Remove the pawn from the target square in the hash key
            board->hash_key ^= piece_keys[piece][target_square];


            //set up promoted piece on chessboard
            set_bit(board->bitboards[promoted_piece], target_square);

            // --> HASH FIX: Add the new promoted piece to the target square in the hash key
            board->hash_key ^= piece_keys[promoted_piece][target_square];

        }

        //handle enpassant captures
        if(enpass){

            //erase pawn depending on side to move
            //(side==white) ?
            //    pop_bit(bitboards[p], target_square + 8 ) // + 8
            //    :  pop_bit(bitboards[P], target_square - 8 ); // - 8

            //white to move
            if(board->side==white){
                //remove captured pawn
                pop_bit(board->bitboards[p], target_square + 8 );

                //remove pawn from hashkey
                board->hash_key ^= piece_keys[p][target_square + 8];
            }
            //blac to move
            else{
                //remove captured pawn
                pop_bit(board->bitboards[P], target_square - 8 );

                //remove pawn from hashkey
                board->hash_key ^= piece_keys[P][target_square - 8];
            }


        }


         //hash enpassant (rem enpass sq from hashkey)
        if(board->enpassant != no_sq) board->hash_key^=enpassant_keys[board->enpassant];


        //reset enpassant sq to no_sq 
        //(unless double pawn move.  done below) 
        board->enpassant = no_sq; //global var is enpassant. reset this one 




        //handle double pawn push
        if(doublep){

            //set enpassant square depending on side to move
           //(side==white) ? (enpassant = target_square + 8) 
             //                   : (enpassant = target_square - 8);


            //white to move
            if(board->side==white){

                //set enpassatn sq
                board->enpassant = target_square + 8;

                //hash enpassant
                board->hash_key ^= enpassant_keys[target_square + 8];


            }
            //blac to move
            else{

                //set enpasant sq
                board->enpassant = target_square - 8;

                //hash enpassant
                board->hash_key ^= enpassant_keys[target_square - 8];

            }

        

        }

        //handle rook movement while castling
        if(castling){

            switch(target_square){
                //white kingside
                case(g1):
                    pop_bit(board->bitboards[R],h1);
                    set_bit(board->bitboards[R],f1);

                    //hash rook
                    board->hash_key ^= piece_keys[R][h1]; //rem rook from h1 from hash key
                    board->hash_key ^= piece_keys[R][f1]; //put rook on f1
                    //hash king??????????
                    //hash_key ^= piece_keys[K][e1]; //rem
                    //hash_key ^= piece_keys[K][g1]; //put

                    break;

                //white queen side
                case(c1):
                    pop_bit(board->bitboards[R],a1);
                    set_bit(board->bitboards[R],d1);

                    //hash rook
                    board->hash_key ^= piece_keys[R][a1]; //rem rook
                    board->hash_key ^= piece_keys[R][d1]; //put rook

                    break;

                //blaack kingside
                case(g8):
                    pop_bit(board->bitboards[r],h8);
                    set_bit(board->bitboards[r],f8);

                    //hash rook
                    board->hash_key ^= piece_keys[r][h8]; //rem rook
                    board->hash_key ^= piece_keys[r][f8]; //put rook 

                    break;

                //black queen side
                case(c8):
                    pop_bit(board->bitboards[r],a8);
                    set_bit(board->bitboards[r],d8);

                    //hash rook
                    board->hash_key ^= piece_keys[r][a8]; //rem rook
                    board->hash_key ^= piece_keys[r][d8]; //put rook 

                    break;

            }

        }


        //hash castling
        //exclude all rights, then put them 
        //(put them after updation of castling rights a few lines below)
        board->hash_key ^= castle_keys[board->castle];


        //update castling rights (castling moves handled above)
        board->castle &= castling_rights[source_square];
        board->castle &= castling_rights[target_square]; 

        //hash castling (put the rights back in)
        board->hash_key ^= castle_keys[board->castle];


        

        //reset occupancies
        memset(board->occupancies,0ULL,24);

        //loop over white pieces bitboards
        for(int bb_piece=P;bb_piece<=K;bb_piece++){
            //update white occupancies
            board->occupancies[white] |= board->bitboards[bb_piece];
        }
        //loop over black pieces bitboards
        for(int bb_piece=p;bb_piece<=k;bb_piece++){
            //update black occupancies
            board->occupancies[black] |= board->bitboards[bb_piece];
        }
        //upodate both sides occs
        board->occupancies[both] |= board->occupancies[white] | board->occupancies[black];



        //change side
        board->side ^= 1;


        //hash side
        board->hash_key ^= side_key;

        
        // King check verification at the end:
        if (is_square_attacked(board, 
            (board->side == white) ? get_ls1b_index(board->bitboards[k]) : get_ls1b_index(board->bitboards[K]), 
            board->side)) {
            
            // Move is illegal!
            return 0; 
        }
        return 1;
    }
    else {
        if (get_move_captureflag(move)) {
            return make_move(board, move, all_moves);
        } else {
            return 0;
        }
    }
}