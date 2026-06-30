#pragma once
#include "board.h"
#include <string>

constexpr int INPUT_SIZE = 781; 
constexpr int L1_SIZE = 512;
constexpr int L2_SIZE = 128;
constexpr int L3_SIZE = 32;

struct Accumulator {
    float values[L1_SIZE];
    void copy_from(const Accumulator& parent) {
        for (int i = 0; i < L1_SIZE; ++i) {
            values[i] = parent.values[i];
        }
    }
};

// Helper to get the 0-767 index for the neural net
inline int GetFeatureIndex(int piece, int square) {
    return piece * 64 + square;
}

bool LoadNNUE(const std::string& filepath);

void RefreshAccumulator(Accumulator& acc, const Board* board);
void UpdateAccumulatorForMove(Accumulator& next_acc, const Accumulator& prev_acc, int move, const Board* board);

float EvaluateNNUE(const Accumulator& acc, const Board* board);
int evaluate(const Board* board, const Accumulator& acc);