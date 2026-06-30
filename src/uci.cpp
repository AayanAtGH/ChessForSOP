//UCI protocol handling

#include "../include/board.h"
#include "../include/movegen.h"
#include "../include/search.h"
#include "../include/thread.h"
#include "../include/tt.h"
#include "../include/uci.h"

#include <stdio.h>
#include <string.h>
#include <stdlib.h>

// Master board state
Board root_board;
int engine_thread_count = 1; 

// Extern declarations for time management located in search.cpp
extern int time_set;
extern long long stop_time;
extern long long get_time_ms();

// Fully updated parse_move using the local Board state
int parse_move(Board *board, const char *move_string) {
    moves move_list[1];
    generate_moves(board, move_list);
    
    int source_square = (move_string[0] - 'a') + (8 - (move_string[1] - '0')) * 8;
    int target_square = (move_string[2] - 'a') + (8 - (move_string[3] - '0')) * 8;
    
    for (int move_count = 0; move_count < move_list->count; move_count++) {
        int move = move_list->moves[move_count];
        
        if (source_square == get_move_source(move) && target_square == get_move_target(move)) {
            int promoted_piece = get_move_prom(move);
            
            if (promoted_piece) {
                if ((promoted_piece == Q || promoted_piece == q) && move_string[4] == 'q') return move;
                else if ((promoted_piece == R || promoted_piece == r) && move_string[4] == 'r') return move;
                else if ((promoted_piece == B || promoted_piece == b) && move_string[4] == 'b') return move;
                else if ((promoted_piece == N || promoted_piece == n) && move_string[4] == 'n') return move;
                continue;
            }
            return move;
        }
    }
    return 0;
}

// Parse UCI "position" command
void parse_position(const char *command) {
    command += 9;
    const char *current_char = command;
    
    if (strncmp(command, "startpos", 8) == 0) {
        parse_fen(&root_board, "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    } else {
        current_char = strstr(command, "fen");
        if (current_char == NULL) {
            parse_fen(&root_board, "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
        } else {
            current_char += 4;
            parse_fen(&root_board, current_char);
        }
    }
    
    current_char = strstr(command, "moves");
    if (current_char != NULL) {
        current_char += 6;

        // while(*current_char) {
        //     int move = parse_move(&root_board, current_char); 
        //     if (move == 0) break;
            
        //     make_move(&root_board, move, all_moves);
            
        //     while (*current_char && *current_char != ' ') current_char++;
        //     current_char++;

        //     //fix?????
        //     if(*current_char==' ') current_char++;  //only increment if not at end of string
        //     else break;
        // }        
        while(*current_char) {
            int move = parse_move(&root_board, current_char); 
            if (move == 0) break;
        
            make_move(&root_board, move, all_moves);
        
            // 1. Advance to the end of the current move string
            while (*current_char && *current_char != ' ') current_char++;
        
            // 2. Skip over ALL spaces to safely reach the next move
            while (*current_char == ' ') current_char++;
        }
    }
}

// Parse UCI "go" command
void parse_go(const char *command) {
    int depth = -1;
    time_set = 0;
    search_stopped.store(false, std::memory_order_relaxed);
    
    const char *argument = NULL;
    
    if ((argument = strstr(command, "depth"))) {
        depth = atoi(argument + 6);
    }
    
    if ((argument = strstr(command, "movetime"))) {
        int movetime = atoi(argument + 9);
        time_set = 1;
        stop_time = get_time_ms() + movetime;
        depth = 64; 
    }

    int time_remaining = -1;
    if (root_board.side == white && (argument = strstr(command, "wtime"))) {
        time_remaining = atoi(argument + 6);
    } else if (root_board.side == black && (argument = strstr(command, "btime"))) {
        time_remaining = atoi(argument + 6);
    }

    if (time_remaining != -1) {
        time_set = 1;
        int allocated_time = time_remaining / 30; 
        int buffer = (allocated_time > 50) ? 50 : 0;
        stop_time = get_time_ms() + allocated_time - buffer;
        depth = 64;
    }
    
    if (depth == -1) depth = 4; 
    
    search_position(&root_board, depth, engine_thread_count);
}

// Main UCI Loop
void uci_loop() {
    setbuf(stdin, NULL);
    setbuf(stdout, NULL);
    char input[2000];
    
    printf("id name BBC_Multithreaded\n");
    printf("id author YourName\n");
    printf("option name Threads type spin default 1 min 1 max 64\n");
    printf("uciok\n");
    
    while (1) {
        memset(input, 0, sizeof(input));
        fflush(stdout);
        
        if (!fgets(input, 2000, stdin)) continue;
        if (input[0] == '\n') continue;
        
        if (strncmp(input, "isready", 7) == 0) {
            printf("readyok\n");
        } else if (strncmp(input, "position", 8) == 0) {
            parse_position(input);
        } else if (strncmp(input, "ucinewgame", 10) == 0) {
            clear_hash_table();
            parse_position("position startpos");
        } else if (strncmp(input, "go", 2) == 0) {
            parse_go(input);
        } else if (strncmp(input, "stop", 4) == 0) {
            search_stopped.store(true, std::memory_order_relaxed);
        } else if (strncmp(input, "quit", 4) == 0) {
            search_stopped.store(true, std::memory_order_relaxed);
            break;
        } else if (strncmp(input, "setoption name Threads value", 28) == 0) {
            engine_thread_count = atoi(input + 29);
            if (engine_thread_count < 1) engine_thread_count = 1;
            if (engine_thread_count > 64) engine_thread_count = 64;
        }
    }
}