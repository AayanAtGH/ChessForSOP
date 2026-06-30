//Entry point, UCI loop invocation


#include "../include/board.h"
#include "../include/movegen.h"
#include "../include/tt.h"
#include "../include/evaluate.h"

//extern void uci_loop();
#include "../include/uci.h"


extern void init_char_pieces(); //defined in board.cpp

void init_all() {
    init_leapers_attacks();
    init_sliders_attacks(bishop);
    init_sliders_attacks(rook);
    // init_magic_numbers(); // Uncomment if you generate them dynamically
    init_random_keys();
    init_hash_table(); 

    init_char_pieces(); //added later
}

int main() {
    init_all();

    if (!LoadNNUE("nnue.bin")) {
        // Fallback or exit if NNUE fails to load
        return 1;
    }

    uci_loop();

    return 0;
}