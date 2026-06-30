//NNUE integration

#include "../include/evaluate.h"
#include "../include/types.h"

#include <fstream>
#include <iostream>
#include <algorithm>
#include <cmath>


// [Keep your FeatureWeights, Biases, L2, L3 arrays globally declared here just as they were]
// ... (I am omitting the massive float array declarations for brevity, keep them exactly as they were in nnue.cpp) ...
float FeatureWeights[INPUT_SIZE][L1_SIZE];
float FeatureBiases[L1_SIZE];

float L2Weights[L1_SIZE][L2_SIZE];
float L2Biases[L2_SIZE];

float L3Weights[L2_SIZE][L3_SIZE];
float L3Biases[L3_SIZE];

float OutputWeights[L3_SIZE]; // Shape is [32][1], so it's a 1D array
float OutputBias;


//included in the header file. no need to do it here
// inline int GetFeatureIndex(int piece, int square) {
//     return piece * 64 + square;
// }



bool LoadNNUE(const std::string& filepath) {
    std::ifstream file(filepath, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "Failed to load NNUE file: " << filepath << std::endl;
        return false;
    }

    // Read FC1 (768x512 weights + 512 biases)  //now 781 isntead of 768
    file.read(reinterpret_cast<char*>(FeatureWeights), sizeof(FeatureWeights));
    file.read(reinterpret_cast<char*>(FeatureBiases), sizeof(FeatureBiases));

    // Read FC2 (512x32 weights + 32 biases)  //128 isntead of 32
    file.read(reinterpret_cast<char*>(L2Weights), sizeof(L2Weights));
    file.read(reinterpret_cast<char*>(L2Biases), sizeof(L2Biases));

    // Read FC3 (32x32 weights + 32 biases)
    file.read(reinterpret_cast<char*>(L3Weights), sizeof(L3Weights));
    file.read(reinterpret_cast<char*>(L3Biases), sizeof(L3Biases));

    // Read FC4 (32x1 weights + 1 bias)
    file.read(reinterpret_cast<char*>(OutputWeights), sizeof(OutputWeights));
    file.read(reinterpret_cast<char*>(&OutputBias), sizeof(OutputBias));

    file.close();
    std::cout << "Successfully loaded NNUE: " << filepath << std::endl;
    return true;
}




inline float clipped_relu(float x) {
    return std::max(0.0f, std::min(1.0f, x));
}

// We now pass the Board pointer so it doesn't read the global bitboards!
void RefreshAccumulator(Accumulator& acc, const Board* board) {

    //reset to biases
    for (int i = 0; i < L1_SIZE; i++)
        acc.values[i] = FeatureBiases[i];

    //piece features (0 - 767)
    for (int piece_type = 0; piece_type < 12; piece_type++) {
        U64 bb = board->bitboards[piece_type];
        while (bb) {
            int square = get_ls1b_index(bb);
            bb &= bb - 1;
            int feature_index = piece_type * 64 + square;
            for (int i = 0; i < L1_SIZE; i++)
                acc.values[i] += FeatureWeights[feature_index][i];
        }
    }
}


// Passed the Board so we can correctly determine captured pieces based on local state
void UpdateAccumulatorForMove(Accumulator& next_acc, const Accumulator& prev_acc, int move, const Board* board) {
    next_acc.copy_from(prev_acc);
    
    int source = get_move_source(move);
    int target = get_move_target(move);
    int piece = get_move_piece(move);
    int prom = get_move_prom(move);
    int capture = get_move_captureflag(move);
    int enpass = get_move_enpassantflag(move);
    int castling = get_move_castlingflag(move);
    
    int added[3], removed[3];
    int add_count = 0, rem_count = 0;

    removed[rem_count++] = GetFeatureIndex(piece, source);
    if (prom) added[add_count++] = GetFeatureIndex(prom, target);
    else added[add_count++] = GetFeatureIndex(piece, target);

    if (capture && !enpass) {
        int captured_piece = -1;
        
        int start_piece = (board->side == white) ? p : P;
        int end_piece = (board->side == white) ? k : K;
        
        for (int bb_piece = start_piece; bb_piece <= end_piece; bb_piece++) {
            
            if (get_bit(board->bitboards[bb_piece], target)) {
                captured_piece = bb_piece;
                break;
            }
        }
        if (captured_piece != -1) removed[rem_count++] = GetFeatureIndex(captured_piece, target);
    }

    if (enpass) {
        
        int cap_sq = (board->side == white) ? target + 8 : target - 8;
        int captured_pawn = (board->side == white) ? p : P;
        removed[rem_count++] = GetFeatureIndex(captured_pawn, cap_sq);
    }

    if (castling) {
       
        int rook_piece = (board->side == white) ? R : r;
        int rook_source, rook_target;
        
        if (target == g1)      { rook_source = h1; rook_target = f1; } 
        else if (target == c1) { rook_source = a1; rook_target = d1; } 
        else if (target == g8) { rook_source = h8; rook_target = f8; } 
        else if (target == c8) { rook_source = a8; rook_target = d8; } 
        
        removed[rem_count++] = GetFeatureIndex(rook_piece, rook_source);
        added[add_count++] = GetFeatureIndex(rook_piece, rook_target);
    }

    for (int i = 0; i < L1_SIZE; ++i) {
        float delta = 0.0f;
        for (int j = 0; j < rem_count; ++j) delta -= FeatureWeights[removed[j]][i];
        for (int j = 0; j < add_count; ++j) delta += FeatureWeights[added[j]][i];
        next_acc.values[i] += delta;
    }
}





float EvaluateNNUE(const Accumulator& acc, const Board* board) {
    float l1[L1_SIZE];
    
    for (int i = 0; i < L1_SIZE; i++) {
        l1[i] = acc.values[i];

        // Access via board pointer
        if (board->side == 0)  l1[i] += FeatureWeights[768][i];

        if (board->castle & 1) l1[i] += FeatureWeights[769][i];
        if (board->castle & 2) l1[i] += FeatureWeights[770][i];
        if (board->castle & 4) l1[i] += FeatureWeights[771][i];
        if (board->castle & 8) l1[i] += FeatureWeights[772][i];

        if (board->enpassant != no_sq) l1[i] += FeatureWeights[773 + board->enpassant % 8][i];
    }

    // [Keep your L2, L3, and Output matrix math exactly as it was]
    // ...
    // return centipawns;

    // ADD HERE
    static bool printed = false;
   

    float layer2_out[L2_SIZE] = {0};
    float layer3_out[L3_SIZE] = {0};
    
    // Layer 1 (Accumulator) -> Layer 2
    for (int j = 0; j < L2_SIZE; ++j) {
        layer2_out[j] = L2Biases[j];
        for (int i = 0; i < L1_SIZE; ++i) {
            layer2_out[j] += clipped_relu(l1[i]/*acc.values[i]*/) * L2Weights[i][j];     //CLAUDE: rep acc.values[i] by l1[i]
        }
        layer2_out[j] = clipped_relu(layer2_out[j]); 
    }
    
    // Layer 2 -> Layer 3
    for (int j = 0; j < L3_SIZE; ++j) {
        layer3_out[j] = L3Biases[j];
        for (int i = 0; i < L2_SIZE; ++i) {
            layer3_out[j] += layer2_out[i] * L3Weights[i][j];
        }
        layer3_out[j] = clipped_relu(layer3_out[j]); 
    }
    
    // Layer 3 -> Output
    float final_eval = OutputBias;
    for (int i = 0; i < L3_SIZE; ++i) {
        final_eval += layer3_out[i] * OutputWeights[i];
    }
    
    // final_eval is a Win Probability (0.0 to 1.0). 
    // Convert it back to centipawns for the engine's Alpha-Beta bounds.
    if (final_eval <= 0.001f) final_eval = 0.001f;
    if (final_eval >= 0.999f) final_eval = 0.999f;
    
    // Inverse sigmoid function: eval = -400 * ln((1/p) - 1)
    float centipawns = -400.0f * std::log((1.0f / final_eval) - 1.0f);
    
    return centipawns;
}



int evaluate(const Board* board, const Accumulator& acc) {

    int score = static_cast<int>(EvaluateNNUE(acc, board));
    
    return (board->side == white) ? score : -score;
}