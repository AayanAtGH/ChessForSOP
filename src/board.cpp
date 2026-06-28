//FEN parsing, print board, state updates

#include <stdio.h>
#include <string.h>
#include "../include/board.h"
#include "../include/movegen.h"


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