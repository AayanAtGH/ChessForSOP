//Magic bitboard init, move generation, attacks

#include <stdio.h>   //printf
#include <string.h>  //memset memcpy
#include <stdlib.h>
//#include "types.h"
#include "../include/board.h"
#include "../include/movegen.h"


//     not_A_file
//
//  8   0 1 1 1 1 1 1 1
//  7   0 1 1 1 1 1 1 1
//  6   0 1 1 1 1 1 1 1
//  5   0 1 1 1 1 1 1 1
//  4   0 1 1 1 1 1 1 1
//  3   0 1 1 1 1 1 1 1
//  2   0 1 1 1 1 1 1 1
//  1   0 1 1 1 1 1 1 1

//      a b c d e f g h

//not_X_file constants (above similar tables as integer)
const U64 not_A_file = 18374403900871474942ULL; //ULL to make it unsigned long long
const U64 not_B_file = 18302063728033398269ULL;
const U64 not_C_file = 18157383382357244923ULL; //C,D,E,F unused
const U64 not_D_file = 17868022691004938231ULL;
const U64 not_E_file = 17289301308300324847ULL;
const U64 not_F_file = 16131858542891098079ULL;
const U64 not_G_file = 13816973012072644543ULL;
const U64 not_H_file = 9187201950435737471ULL;

const U64 not_AB_file = 18229723555195321596ULL; //for knight
const U64 not_GH_file = 4557430888798830399ULL;

//GENERATED USING THIS HELPER FUNC. CHANGE VALUE OF FILE AS NEEDED
// U64 not_X_file=0ULL;
//     for(int rank=0;rank<8;rank++){
//         for(int file=0;file<8;file++){
//
//             int square = rank*8 + file;
//             if(file!=7) set_bit(not_X_file,square);
//
//         }
//     }
//     print_bitboard(not_X_file);


//relevant occupancy bit count for every square on board
const int bishop_relevant_bits[64] = {
	6, 5, 5, 5, 5, 5, 5, 6,
	5, 5, 5, 5, 5, 5, 5, 5,
	5, 5, 7, 7, 7, 7, 5, 5,
	5, 5, 7, 9, 9, 7, 5, 5,
	5, 5, 7, 9, 9, 7, 5, 5,
	5, 5, 7, 7, 7, 7, 5, 5,
	5, 5, 5, 5, 5, 5, 5, 5,
	6, 5, 5, 5, 5, 5, 5, 6
};

const int rook_relevant_bits[64] = {
	12, 11, 11, 11, 11, 11, 11, 12,
	11, 10, 10, 10, 10, 10, 10, 11,
	11, 10, 10, 10, 10, 10, 10, 11,
	11, 10, 10, 10, 10, 10, 10, 11,
	11, 10, 10, 10, 10, 10, 10, 11,
	11, 10, 10, 10, 10, 10, 10, 11,
	11, 10, 10, 10, 10, 10, 10, 11,
	12, 11, 11, 11, 11, 11, 11, 12
};


//GENERATED USING THIS FORMAT
//  for(int rank=0;rank<8;rank++){
// 		for(int file=0;file<8;file++){

// 			int square = rank*8 + file;

// 			printf( "%d, ", count_bits(mask_bishop_attacks(square)));

// 		}
// 		printf("\n");
 
// 	}



//MAGIC NUMS ARRAYS 
//(values inserted using init_magic_numbers() function)
//NOT ANYMORE. NOW HARDCODED

//rook magic numbers
U64 rook_magic_numbers[64] = { //one for each square
    0x8a80104000800020ULL ,
    0x140002000100040ULL ,
    0x2801880a0017001ULL ,
    0x100081001000420ULL ,
    0x200020010080420ULL ,
    0x3001c0002010008ULL ,
    0x8480008002000100ULL ,
    0x2080088004402900ULL ,
    0x800098204000ULL ,
    0x2024401000200040ULL ,
    0x100802000801000ULL ,
    0x120800800801000ULL ,
    0x208808088000400ULL ,
    0x2802200800400ULL ,
    0x2200800100020080ULL ,
    0x801000060821100ULL ,
    0x80044006422000ULL ,
    0x100808020004000ULL ,
    0x12108a0010204200ULL ,
    0x140848010000802ULL ,
    0x481828014002800ULL ,
    0x8094004002004100ULL ,
    0x4010040010010802ULL ,
    0x20008806104ULL ,
    0x100400080208000ULL ,
    0x2040002120081000ULL ,
    0x21200680100081ULL ,
    0x20100080080080ULL ,
    0x2000a00200410ULL ,
    0x20080800400ULL ,
    0x80088400100102ULL ,
    0x80004600042881ULL ,
    0x4040008040800020ULL ,
    0x440003000200801ULL ,
    0x4200011004500ULL ,
    0x188020010100100ULL ,
    0x14800401802800ULL ,
    0x2080040080800200ULL ,
    0x124080204001001ULL ,
    0x200046502000484ULL ,
    0x480400080088020ULL ,
    0x1000422010034000ULL ,
    0x30200100110040ULL ,
    0x100021010009ULL ,
    0x2002080100110004ULL ,
    0x202008004008002ULL ,
    0x20020004010100ULL ,
    0x2048440040820001ULL ,
    0x101002200408200ULL ,
    0x40802000401080ULL ,
    0x4008142004410100ULL ,
    0x2060820c0120200ULL ,
    0x1001004080100ULL ,
    0x20c020080040080ULL ,
    0x2935610830022400ULL ,
    0x44440041009200ULL ,
    0x280001040802101ULL ,
    0x2100190040002085ULL ,
    0x80c0084100102001ULL ,
    0x4024081001000421ULL ,
    0x20030a0244872ULL ,
    0x12001008414402ULL ,
    0x2006104900a0804ULL ,
    0x1004081002402ULL 
};

//bishop magic numbers
U64 bishop_magic_numbers[64] = {
    0x40040844404084ULL ,
    0x2004208a004208ULL ,
    0x10190041080202ULL ,
    0x108060845042010ULL ,
    0x581104180800210ULL ,
    0x2112080446200010ULL ,
    0x1080820820060210ULL ,
    0x3c0808410220200ULL ,
    0x4050404440404ULL ,
    0x21001420088ULL ,
    0x24d0080801082102ULL ,
    0x1020a0a020400ULL ,
    0x40308200402ULL ,
    0x4011002100800ULL ,
    0x401484104104005ULL ,
    0x801010402020200ULL ,
    0x400210c3880100ULL ,
    0x404022024108200ULL ,
    0x810018200204102ULL ,
    0x4002801a02003ULL ,
    0x85040820080400ULL ,
    0x810102c808880400ULL ,
    0xe900410884800ULL ,
    0x8002020480840102ULL ,
    0x220200865090201ULL ,
    0x2010100a02021202ULL ,
    0x152048408022401ULL ,
    0x20080002081110ULL ,
    0x4001001021004000ULL ,
    0x800040400a011002ULL ,
    0xe4004081011002ULL ,
    0x1c004001012080ULL ,
    0x8004200962a00220ULL ,
    0x8422100208500202ULL ,
    0x2000402200300c08ULL ,
    0x8646020080080080ULL ,
    0x80020a0200100808ULL ,
    0x2010004880111000ULL ,
    0x623000a080011400ULL ,
    0x42008c0340209202ULL ,
    0x209188240001000ULL ,
    0x400408a884001800ULL ,
    0x110400a6080400ULL ,
    0x1840060a44020800ULL ,
    0x90080104000041ULL ,
    0x201011000808101ULL ,
    0x1a2208080504f080ULL ,
    0x8012020600211212ULL ,
    0x500861011240000ULL ,
    0x180806108200800ULL ,
    0x4000020e01040044ULL ,
    0x300000261044000aULL ,
    0x802241102020002ULL ,
    0x20906061210001ULL ,
    0x5a84841004010310ULL ,
    0x4010801011c04ULL ,
    0xa010109502200ULL ,
    0x4a02012000ULL ,
    0x500201010098b028ULL ,
    0x8040002811040900ULL ,
    0x28000010020204ULL ,
    0x6000020202d0240ULL ,
    0x8918844842082200ULL ,
    0x4010011029020020ULL 
};


//pawn attacks table [side][square]
U64 pawn_attacks[2][64];

//knight attacks table [square] 
//since white,black knights both have same movement (unlike pawns)
U64 knight_attacks[64];

//king attacks table [square]
U64 king_attacks[64];



//bishop attacks masks
U64 bishop_masks[64];

//rook attacks masks
U64 rook_masks[64];

//bishop attacks table [square][occupancies]
U64 bishop_attacks[64][512];

//rook attacks table [square][occupancies]
U64 rook_attacks[64][4096];    //CHANGED TO 4096 (EARLIER 512)                //WHY NOT 4096







//generate pawn attacks
U64 mask_pawn_attacks(int side,int square){

    //result attacks bitboard
    U64 attacks = 0ULL;
    
    //piece bitboard
    U64 bitboard = 0ULL;

    //set piece on board
    set_bit(bitboard,square);

    //print_bitboard(bitboard);

    //white pawns
    if(side==0){//white to play
        //rightshift for white

        //IF OUT OF BOUNDS THEN 0
        //DONE BY COMPILER??????????????????????????????

        if( (bitboard >> 7) & not_A_file) //A
            attacks |= (bitboard >> 7);
        if( (bitboard >> 9) & not_H_file) //H
            attacks |= (bitboard >> 9);
        //look at enum definition
        //e4 is 36, f5 is 29
        //hence rightshift for white
    }
    else{//else black to play
        //leftshift for black
        //NOT h file ka hai. think carefully
        //h pe hai then 7 valid means not on h then 9 valid

        //bitwise and of not_H_file and bitboard<<7
        //will be 0 if bitboard<<7 lies on H file
        //and in this case if-condition will not execute
        if( (bitboard << 7) & not_H_file) //H
            attacks |= (bitboard << 7);
        if( (bitboard << 9) & not_A_file) //A
            attacks |= (bitboard << 9);
        
    }

    //return attack map
    return attacks;
}

//generate knight attacks
U64 mask_knight_attacks(int square){

    //result attacks bitboard
    U64 attacks = 0ULL;
    
    //piece bitboard
    U64 bitboard = 0ULL;

    //set piece on board
    set_bit(bitboard,square);

    //print_bitboard(bitboard);

    //IF OUT OF BOUNDS THEN 0
    //DONE BY COMPILER??????????????????????????????

    //just need to handle the wrap-around logic so it doesnt wrap around
    if( (bitboard >> 17) & not_H_file) //if piece on A then attack will go to H
        attacks |= (bitboard >> 17);   //bitwise anding it with not_H removes the bit that was wrongly on H
    if( (bitboard >> 15) & not_A_file)
        attacks |= (bitboard >> 15);
    if( (bitboard >> 10) & not_GH_file)
        attacks |= (bitboard >> 10);
    if( (bitboard >> 6) & not_AB_file)
        attacks |= (bitboard >> 6);

    if( (bitboard << 17) & not_A_file)
        attacks |= (bitboard << 17);
    if( (bitboard << 15) & not_H_file)
        attacks |= (bitboard << 15);
    if( (bitboard << 10) & not_AB_file)
        attacks |= (bitboard << 10);
    if( (bitboard << 6) & not_GH_file)
        attacks |= (bitboard << 6);
    
    
    //return attack map
    return attacks;
}


//generate king attacks
U64 mask_king_attacks(int square){

    //result attacks bitboard
    U64 attacks = 0ULL;
    
    //piece bitboard
    U64 bitboard = 0ULL;

    //set piece on board
    set_bit(bitboard,square);


    //print_bitboard(bitboard);


    //IF OUT OF BOUNDS THEN 0
    //DONE BY COMPILER??????????????????????????????

    //just need to handle the wrap-around logic so it doesnt wrap around
    
    //( - rightshift >>, + leftshift <<  )
    //notice dir of bitshift. going up minus, going down plus (mostly)
    //left minus, right plus (if up/down unchanged)

    // - - -
    // -   +
    // + + +

    if( (bitboard >> 8) ) //up from A
        attacks |= (bitboard >> 8);
    if( (bitboard >> 9) & not_H_file) //diag up left from A
        attacks |= (bitboard >> 9);
    if( (bitboard >> 7) & not_A_file) //diag up right from H
        attacks |= (bitboard >> 7);

    if( (bitboard >> 1) & not_H_file) //left from A (wrongly to H)
        attacks |= (bitboard >> 1);


    if( (bitboard << 1) & not_A_file) //right from H
        attacks |= (bitboard << 1);

    if( (bitboard << 8) ) //down from A
        attacks |= (bitboard << 8);
    if( (bitboard << 7) & not_H_file) //diag down left from A
        attacks |= (bitboard << 7);
    if( (bitboard << 9) & not_A_file)//diag down right from H
        attacks |= (bitboard << 9);
   
    
    //return attack map
    return attacks;
}


//mask bishop attacks
U64 mask_bishop_attacks(int square){

    //result attacks bitboard
    U64 attacks = 0ULL;

    //init ranks and files
    int r,f;

    //init target rank and file
    int tr = square / 8;
    int tf = square % 8;

    //mask relevant bishop occupancy bits

    //right
    for(r=tr+1,f=tf+1  ;  r<=6 && f<=6  ;   r++,f++ ){
        attacks |= (1ULL << (r*8 + f));
    }
    for(r=tr-1,f=tf+1  ;  r>=1 && f<=6  ;   r--,f++ ){
        attacks |= (1ULL << (r*8 + f));
    }
    //left
    for(r=tr+1,f=tf-1  ;  r<=6 && f>=1  ;   r++,f-- ){
        attacks |= (1ULL << (r*8 + f));
    }
    for(r=tr-1,f=tf-1  ;  r>=1 && f>=1  ;   r--,f-- ){
        attacks |= (1ULL << (r*8 + f));
    }
    

    return attacks;
}

//mask rook attacks
U64 mask_rook_attacks(int square){

    //result attacks bitboard
    U64 attacks = 0ULL;

    //init ranks and files
    int r,f;

    //init target rank and file
    int tr = square / 8;
    int tf = square % 8;

    //mask relevant rook occupancy bits

    //rank changes
    for(r=tr+1 ; r<=6 ; r++){
        attacks |= (1ULL << (r*8 + tf)); //tf since only rank changes
    }
    for(r=tr-1 ; r>=1 ; r--){
        attacks |= (1ULL << (r*8 + tf)); //tf since file const
    }

    //file changes
    for(f=tf+1 ; f<=6 ; f++){
        attacks |= (1ULL << (tr*8 + f)); //tr since rank const
    }
    for(f=tf-1 ; f>=1 ; f--){
        attacks |= (1ULL << (tr*8 + f)); //tr since rank const
    }
    

    return attacks;
}



//generate bishop attacks on the fly
U64 bishop_attacks_on_the_fly(int square,U64 block){

    //result attacks bitboard
    U64 attacks = 0ULL;

    //init ranks and files
    int r,f;

    //init target rank and file
    int tr = square / 8;
    int tf = square % 8;

    //generate bishop attacks

    //right               /*6 to 7, 1 to 0*/
    for(r=tr+1,f=tf+1  ;  r<=7 && f<=7  ;  r++,f++ ){
        attacks |= (1ULL << (r*8 + f));
        if( (1ULL << (r*8 + f) & block ) ) break;
    }
    for(r=tr-1,f=tf+1  ;  r>=0 && f<=7  ;  r--,f++ ){
        attacks |= (1ULL << (r*8 + f));
        if( (1ULL << (r*8 + f) & block ) ) break;
    }
    //left
    for(r=tr+1,f=tf-1  ;  r<=7 && f>=0  ;  r++,f-- ){
        attacks |= (1ULL << (r*8 + f));
        if( (1ULL << (r*8 + f) & block ) ) break;
    }
    for(r=tr-1,f=tf-1  ;  r>=0 && f>=0  ;  r--,f-- ){
        attacks |= (1ULL << (r*8 + f));
        if( (1ULL << (r*8 + f) & block ) ) break;
    }
    

    return attacks;
}

//generate rook attacks on the fly
U64 rook_attacks_on_the_fly(int square,U64 block){

    //result attacks bitboard
    U64 attacks = 0ULL;

    //init ranks and files
    int r,f;

    //init target rank and file
    int tr = square / 8;
    int tf = square % 8;

    //mask relevant rook occupancy bits

    //rank changes      /*6 to 7, 1 to 0*/
    for(r=tr+1 ; r<=7 ; r++){
        attacks |= (1ULL << (r*8 + tf)); //tf since only rank changes
        if( (1ULL << (r*8 + tf)) & block ) break;
    }
    for(r=tr-1 ; r>=0 ; r--){
        attacks |= (1ULL << (r*8 + tf)); //tf since file const
        if( (1ULL << (r*8 + tf)) & block ) break;
    }

    //file changes
    for(f=tf+1 ; f<=7 ; f++){
        attacks |= (1ULL << (tr*8 + f)); //tr since rank const
        if( (1ULL << (tr*8 + f)) & block ) break;
    }
    for(f=tf-1 ; f>=0 ; f--){
        attacks |= (1ULL << (tr*8 + f)); //tr since rank const
        if( (1ULL << (tr*8 + f)) & block ) break;
    }
    

    return attacks;
}





//init leaper pieces attacks
void init_leapers_attacks(){

    //loop over 64 squares
    for(int square =0;square<64;square++){

        //init pawn attacks
        pawn_attacks[white][square] = mask_pawn_attacks(white,square);
        pawn_attacks[black][square] = mask_pawn_attacks(black,square);

        //init knight attacks
        knight_attacks[square] = mask_knight_attacks(square);

        //init king attack
        king_attacks[square] = mask_king_attacks(square);

    }


}



//set occupancies (VISIT AGAIN SINCE KINDA UNINTUITIVE AT FIRST)
U64 set_occupancy(int index,int bits_in_mask, U64 attack_mask ){

    //occupancy map
    U64 occupancy = 0ULL;

    //loop over the range of bits within attack mask
    for(int count=0; count<bits_in_mask;count++){

        //get LS1B index of attacks mask
        int square = get_ls1b_index(attack_mask);

        //pop LS1B in attack map
        pop_bit(attack_mask, square);

        //make sure occupancy is on board
        if(index & (1ULL<<count)){ //1ULL to make it 64 bits,else would have been 32 bit by default
            //populate occupancy map
            occupancy |= (1ULL << square);
        }

    }
    //return occupancy map
    return occupancy;
}   






// Pseudo-random number state
unsigned int random_state = 1804289383;

// Generate 32-bit pseudo-random number
unsigned int get_random_U32_number() {
    unsigned int number = random_state;
    number ^= number << 13;
    number ^= number >> 17;
    number ^= number << 5;
    random_state = number;
    return number;
}

// Generate 64-bit pseudo-random number
U64 get_random_U64_number() {
    U64 n1, n2, n3, n4;
    n1 = (U64)(get_random_U32_number()) & 0xFFFF;
    n2 = (U64)(get_random_U32_number()) & 0xFFFF;
    n3 = (U64)(get_random_U32_number()) & 0xFFFF;
    n4 = (U64)(get_random_U32_number()) & 0xFFFF;
    return n1 | (n2 << 16) | (n3 << 32) | (n4 << 48);
}

// Generate magic number candidate
U64 generate_magic_number() {
    return get_random_U64_number() & get_random_U64_number() & get_random_U64_number();
}










//find appropriate magic number
U64 find_magic_number(int square ,int relevant_bits, int bishop){

	//init occupancies
	U64 occupancies[4096];

	//init attack tables
	U64 attacks[4096];

	//init used attacks
	U64 used_attacks[4096];

	//init attack mask for current piece
	U64 attack_mask = bishop ? 
		mask_bishop_attacks(square) : mask_rook_attacks(square);

	//init occupancy indices
	int occupancy_indices = 1 << relevant_bits; //n -> 2^n possible combinations

	//loop over occupancy iindices
	for(int index=0; index<occupancy_indices;index++){

		//init occupancies
		occupancies[index] = set_occupancy(index, relevant_bits, attack_mask);

		//init attacks
		attacks[index] = bishop ? 
			bishop_attacks_on_the_fly(square,occupancies[index]) :
				rook_attacks_on_the_fly(square,occupancies[index]);
				
	}

	//test magic numbers loop      //one mill not enough
                                //so changed to 100 million
	for(int random_count=0;random_count<1000000000;random_count++){

		//generate magic number candidate
		U64 magic_number = generate_magic_number();

		//skip inappropriate magic numbers
		if(count_bits( (attack_mask * magic_number) & 0xFF00000000000000 ) < 6)
			 continue;

		//init used attacks
		memset(used_attacks, 0ULL, sizeof(used_attacks));	//string.h function

		//init index and fail flag
		int index, fail;

		//test magic index loop
		for( index=0,fail=0; !fail && index<occupancy_indices; index++){

			//init magic index
			int magic_index = (int) ((occupancies[index] * magic_number) >> (64 - relevant_bits));

			//if magic index works
			if(used_attacks[magic_index] == 0ULL){
				//init used attacks
				used_attacks[magic_index] = attacks[index];
			}
			//otherwise
			else if(used_attacks[magic_index] != attacks[index]){
				//magic index doesnt work
				fail=1;
			}

		}

		//if magic number works return it
		if( !fail ) return magic_number;

	}

	//if magic number doesnt work
	printf(" magic number fails");
	return 0ULL;

}

//init magic numbers
void init_magic_numbers(){

	//loop over 64 board squares
//    printf("ROOK MAGIC\n");
	for(int square=0; square<64;square++){

		//init rook magic numbers                          //array declared at top
//		printf(" 0x%llxULL\n", find_magic_number(square, rook_relevant_bits[square],rook));
        
        //insert into array
        rook_magic_numbers[square]=find_magic_number(square, rook_relevant_bits[square],rook);
	
        //dont call the function in both print and array inserting func
        //even if doing so for testing
        //as it will mess up the global random_state
    
    }
//    printf("\n");

	//loop over 64 board squares
//    printf("BISHOP MAGIC\n");
	for(int square=0; square<64;square++){

		//init bishop magic numbers                          //array declared at top
//		printf(" 0x%llxULL\n", find_magic_number(square, bishop_relevant_bits[square],bishop));

        //insert into array
        bishop_magic_numbers[square]=find_magic_number(square, bishop_relevant_bits[square],bishop);
	
        //dont call the function in both print and array inserting func
        //even if doing so for testing
        //as it will mess up the global random_state
    }
//    printf("\n");

}


//init slider pieces' attack tables
void init_sliders_attacks(int bishop){

    //loop over 64 board squares
    for(int square =0;square<64;square++){

        //init bishop and rook masks
        bishop_masks[square] = mask_bishop_attacks(square);
        rook_masks[square] = mask_rook_attacks(square);

        //init current mask
        U64 attack_mask = bishop ? 
            bishop_masks[square] : rook_masks[square];

        //init relevant occupancy bit count
        int relevant_bits_count = count_bits (attack_mask);

        //init occupancy indices
        int occupancy_indices = (1 << relevant_bits_count);

        //loop over occupancy indices
        for(int index=0;index<occupancy_indices;index++){

            if(bishop){   //bishop
                //init current occupancy variation
                U64 occupancy = 
                    set_occupancy(index,relevant_bits_count,attack_mask);
            
                //init magic index
                int magic_index = 
                    (occupancy * bishop_magic_numbers[square]) >> (64-bishop_relevant_bits[square]);

                //init bishop attacks
                bishop_attacks[square][magic_index] =
                    bishop_attacks_on_the_fly(square,occupancy);

            }
            else{   //rook
                //init current occupancy variation
                U64 occupancy = 
                    set_occupancy(index,relevant_bits_count,attack_mask);
            
                //init magic index
                int magic_index = 
                    (occupancy * rook_magic_numbers[square]) >> (64-rook_relevant_bits[square]);

                //init rook attacks
                rook_attacks[square][magic_index] =
                    rook_attacks_on_the_fly(square,occupancy);

            }



        }

    }
    


}

//get bishop attacks
static inline U64 get_bishop_attacks(int square,U64 occupancy){

    //get bishop attacks assuming current board occupancy
    occupancy &= bishop_masks[square];
    occupancy *= bishop_magic_numbers[square];
    occupancy >>= 64 - bishop_relevant_bits[square];

    //occupancy is the required hashed index?????????

    return bishop_attacks[square][occupancy];

}

//get bishop attacks
static inline U64 get_rook_attacks(int square,U64 occupancy){

    //get rook attacks assuming current board occupancy
    occupancy &= rook_masks[square];
    occupancy *= rook_magic_numbers[square];
    occupancy >>= 64 - rook_relevant_bits[square];

    return rook_attacks[square][occupancy];

}

//get queen attacks
static inline U64 get_queen_attacks(int square,U64 occupancy){

    //init result attacks bitboard
    U64 queen_attacks = 0ULL;

    //init bishop occupancies
    U64 bishop_occupancy = occupancy;
    //init rook occupancies
    U64 rook_occupancy = occupancy;

    //get bishop attacks assuming current board occupancy
    bishop_occupancy &= bishop_masks[square];
    bishop_occupancy *= bishop_magic_numbers[square];
    bishop_occupancy >>= 64 - bishop_relevant_bits[square];

    //get bishop attacks
    queen_attacks = bishop_attacks[square][bishop_occupancy];

    //get rook attacks assuming current board occupancy
    rook_occupancy &= rook_masks[square];
    rook_occupancy *= rook_magic_numbers[square];
    rook_occupancy >>= 64 - rook_relevant_bits[square];
 
    //get rook attacks
    queen_attacks |= rook_attacks[square][rook_occupancy];
    //(bitwise ORed with previous(bishop) result)

    //return queen attacks
    return queen_attacks;
}






//is current given square attacked BY the current given side?
/*static inline*/ int is_square_attacked(const Board *board, int square,int side){

    //attack by white pawns
    if( (side==white) && 
        (pawn_attacks[black][square] & board->bitboards[P]) )
        return 1;
    //attack by black pawns
    if( (side==black) && 
        (pawn_attacks[white][square] & board->bitboards[p]) )
        return 1;
    
    //attacked by knights
    if(knight_attacks[square] & 
        ((side==white) ? board->bitboards[N]:board->bitboards[n]) )
        return 1;

    //attacked by king
    if(king_attacks[square] & 
        ((side==white) ? board->bitboards[K]:board->bitboards[k]) )
        return 1;

    
    //attacked by bishops
    if(get_bishop_attacks(square,board->occupancies[both])
        & ((side==white) ? board->bitboards[B]:board->bitboards[b]))
        return 1;
    //attacked by rooks
    if(get_rook_attacks(square,board->occupancies[both])
        & ((side==white) ? board->bitboards[R]:board->bitboards[r]))
        return 1;
    //attacked by queen
    if(get_queen_attacks(square,board->occupancies[both])
        & ((side==white) ? board->bitboards[Q]:board->bitboards[q]))
        return 1;



    //by deffault return false
    return 0;
}




extern const char *square_to_coordinates[]; // Grab this from board.cpp

void add_move(moves *move_list, int move) {
    move_list->moves[move_list->count] = move;
    move_list->count++;
}

void print_move(int move) {
    int source_square = get_move_source(move);
    int target_square = get_move_target(move);
    int promoted_piece = get_move_prom(move);

    printf("%s%s", square_to_coordinates[source_square], square_to_coordinates[target_square]);
    
    if (promoted_piece) {
        if (promoted_piece == Q || promoted_piece == q) printf("q");
        else if (promoted_piece == R || promoted_piece == r) printf("r");
        else if (promoted_piece == B || promoted_piece == b) printf("b");
        else if (promoted_piece == N || promoted_piece == n) printf("n");
    }
}





//generate all moves
/*static inline*/ void generate_moves(const Board * board, moves * move_list){

    //init move count
    move_list->count = 0;

    //declare source and target squares
    int source_square;
    int target_square;

    //declare current piece's bitboard copy and its attacks
    U64 bitboard, attacks;
    
    //loop over all the bitboards
    for(int piece=P;piece<=k;piece++){

        //init piece bitboard copy
        bitboard = board->bitboards[piece];

        //generate white pawns and white king castling moves
        if(board->side==white){

            //pickup white pawn bitboards index
            if(piece==P){

                //loop over white pawns within white pawn bitboard
                while(bitboard){

                    //init source square
                    source_square = get_ls1b_index(bitboard);
                    //printf("white pawn: %s\n",square_to_coordinates[source_square]);

                    //init target square
                    target_square = source_square - 8; //white hence  minus 8

                    //generate quite pawn moves
                    if( !(target_square<a8) && !get_bit(board->occupancies[both],target_square)){
                            //if targetsq is within range and is empty (for quiet pawn move)

                            //pawn promotion
                            if((source_square>=a7) && (source_square<=h7)){

                                //add move into a move list

                                // printf("pawn prom: %s%sq\n", square_to_coordinates[source_square], square_to_coordinates[target_square]);
                                // printf("pawn prom: %s%sr\n", square_to_coordinates[source_square], square_to_coordinates[target_square]);
                                // printf("pawn prom: %s%sb\n", square_to_coordinates[source_square], square_to_coordinates[target_square]);
                                // printf("pawn prom: %s%sn\n", square_to_coordinates[source_square], square_to_coordinates[target_square]);

                                add_move(move_list, encode_move(source_square,target_square,piece,Q,0,0,0,0));
                                add_move(move_list, encode_move(source_square,target_square,piece,R,0,0,0,0));
                                add_move(move_list, encode_move(source_square,target_square,piece,B,0,0,0,0));
                                add_move(move_list, encode_move(source_square,target_square,piece,N,0,0,0,0));

                            }
                            else{
                                //one square ahead pawn move

                                //printf("pawn push: %s%s\n", square_to_coordinates[source_square], square_to_coordinates[target_square]);
                                add_move(move_list, encode_move(source_square,target_square,piece,0,0,0,0,0));


                                //double squares aahead pawn move
                                if((source_square>=a2) && (source_square<=h2) 
                                    && !get_bit(board->occupancies[both],target_square-8)){

                                    //printf("double pawn push: %s%s\n", square_to_coordinates[source_square], square_to_coordinates[target_square-8]);
                                                //target_square-8
                                    add_move(move_list, encode_move(source_square, target_square-8, piece,0,0,1,0,0));
                                                                                //targetsq - 8

                                }
                            }

                    }       


                    //init pawn attacks bitboard
                    attacks = pawn_attacks[board->side][source_square] & board->occupancies[black];

                    //generate pawn captures
                    while(attacks){

                        //init target square
                        target_square = get_ls1b_index(attacks);

                        //pawn promotion
                        if((source_square>=a7) && (source_square<=h7)){

                            //add move into a move list

                            // printf("pawn prom capture: %s%sq\n", square_to_coordinates[source_square], square_to_coordinates[target_square]);
                            // printf("pawn prom capture: %s%sr\n", square_to_coordinates[source_square], square_to_coordinates[target_square]);
                            // printf("pawn prom capture: %s%sb\n", square_to_coordinates[source_square], square_to_coordinates[target_square]);
                            // printf("pawn promcapture : %s%sn\n", square_to_coordinates[source_square], square_to_coordinates[target_square]);

                            add_move(move_list, encode_move(source_square,target_square,piece,Q,1,0,0,0));
                            add_move(move_list, encode_move(source_square,target_square,piece,R,1,0,0,0));
                            add_move(move_list, encode_move(source_square,target_square,piece,B,1,0,0,0));
                            add_move(move_list, encode_move(source_square,target_square,piece,N,1,0,0,0));


                        }
                        else{
                            //one square ahead pawn move

                            //printf("pawn capture: %s%s\n", square_to_coordinates[source_square], square_to_coordinates[target_square]);
                            add_move(move_list, encode_move(source_square,target_square,piece,0,1,0,0,0));

                        }

                        //pop ls1b of pawn attacks
                        pop_bit(attacks,target_square);

                    }

                    //generate enpassant captures
                    if(board->enpassant != no_sq){

                        //lookup pawn attacks and bitwise AND with enpassant square bit
                        U64 enpassant_attacks = 
                            pawn_attacks[board->side][source_square] & (1ULL<<board->enpassant);

                        //make sure enpassant capture is available
                        if(enpassant_attacks){

                            //init enpassant capture target square
                            int target_enpassant = get_ls1b_index(enpassant_attacks);
                            //printf("pawn enpassant capture: %s%s\n", square_to_coordinates[source_square], square_to_coordinates[target_enpassant]);
                                                          //[target_enpassant]
                            add_move(move_list, encode_move(source_square,target_enpassant,piece,0,1,0,1,0));

                        }

                    }

                    //pop ls1b from piece bitboard copy
                    pop_bit(bitboard, source_square);
                }
            }

            //castling moves
            if(piece==K){

                //king side castle is available
                if(board->castle & wk){

                    //make sure squares between king and king's rook are empty
                    if( !get_bit(board->occupancies[both],f1) && !get_bit(board->occupancies[both],g1) ){
                        //get_bit==0

                        //make sure king and the f1 square are not under attacks
                        if( !is_square_attacked(board,e1,black) && 
                                !is_square_attacked(board,f1,black) ){
                        //WHY NOT CONSIDER g1 HERE?????????
                            //printf("castle kingside: e1g1\n");
                            add_move(move_list, encode_move(e1,g1,piece,0,0,0,0,1));


                        }

                    }
                }
                //queen side castling is available
                if(board->castle & wq){

                    //make sure squares between king and queen's rook are empty
                    if( !get_bit(board->occupancies[both],d1) && !get_bit(board->occupancies[both],c1) 
                            && !get_bit(board->occupancies[both],b1)){
                        //get_bit==0

                        //make sure king and the d1 square are not under attacks
                        if( !is_square_attacked(board,e1,black) && 
                                !is_square_attacked(board,d1,black) ){
                        //WHY NOT CONSIDER c1 HERE?????????
                            //printf("castle queenside: e1c1\n");
                            add_move(move_list, encode_move(e1,c1,piece,0,0,0,0,1));


                        }

                    }
                }


            }




        }
        //generate black pawns and black king castling moves
        else{

            //pickup black pawn bitboards index
            if(piece==p){

                //loop over white pawns within white pawn bitboard
                while(bitboard){

                    //init source square
                    source_square = get_ls1b_index(bitboard);
                    //printf("black pawn: %s\n",square_to_coordinates[source_square]);

                    //init target square
                    target_square = source_square + 8; //black hence  plus 8

                    //generate quite pawn moves
                    if( !(target_square>h1) && !get_bit(board->occupancies[both],target_square)){
                            //if targetsq is within range and is empty (for quiet pawn move)

                            //pawn promotion
                            if((source_square>=a2) && (source_square<=h2)){

                                //add move into a move list

                                // printf("pawn prom: %s%sq\n", square_to_coordinates[source_square], square_to_coordinates[target_square]);
                                // printf("pawn prom: %s%sr\n", square_to_coordinates[source_square], square_to_coordinates[target_square]);
                                // printf("pawn prom: %s%sb\n", square_to_coordinates[source_square], square_to_coordinates[target_square]);
                                // printf("pawn prom: %s%sn\n", square_to_coordinates[source_square], square_to_coordinates[target_square]);

                                add_move(move_list, encode_move(source_square,target_square,piece,q,1,0,0,0));
                                add_move(move_list, encode_move(source_square,target_square,piece,r,1,0,0,0));
                                add_move(move_list, encode_move(source_square,target_square,piece,b,1,0,0,0));
                                add_move(move_list, encode_move(source_square,target_square,piece,n,1,0,0,0));


                            }
                            else{
                                //one square ahead pawn move
                                //printf("pawn push: %s%s\n", square_to_coordinates[source_square], square_to_coordinates[target_square]);
                                add_move(move_list, encode_move(source_square,target_square,piece,0,0,0,0,0));


                                //double squares aahead pawn move
                                if((source_square>=a7) && (source_square<=h7) 
                                    && !get_bit(board->occupancies[both],target_square+8)){

                                    //printf("double pawn push: %s%s\n", square_to_coordinates[source_square], square_to_coordinates[target_square+8]);
                                                                //target_square+8
                                    add_move(move_list, encode_move(source_square,target_square+8,piece,0,0,1,0,0));

                                }
                            }

                    }       

                    //init pawn attacks bitboard
                    attacks = pawn_attacks[board->side][source_square] & board->occupancies[white];

                    //generate pawn captures
                    while(attacks){

                        //init target square
                        target_square = get_ls1b_index(attacks);

                        //pawn promotion
                        if((source_square>=a2) && (source_square<=h2)){

                            //add move into a move list

                            // printf("pawn prom capture: %s%sq\n", square_to_coordinates[source_square], square_to_coordinates[target_square]);
                            // printf("pawn prom capture: %s%sr\n", square_to_coordinates[source_square], square_to_coordinates[target_square]);
                            // printf("pawn prom capture: %s%sb\n", square_to_coordinates[source_square], square_to_coordinates[target_square]);
                            // printf("pawn promcapture : %s%sn\n", square_to_coordinates[source_square], square_to_coordinates[target_square]);

                            add_move(move_list, encode_move(source_square,target_square,piece,q,1,0,0,0));
                            add_move(move_list, encode_move(source_square,target_square,piece,r,1,0,0,0));
                            add_move(move_list, encode_move(source_square,target_square,piece,b,1,0,0,0));
                            add_move(move_list, encode_move(source_square,target_square,piece,n,1,0,0,0));


                        }
                        else{
                            //one square ahead pawn move
                            //printf("pawn capture: %s%s\n", square_to_coordinates[source_square], square_to_coordinates[target_square]);
                            add_move(move_list, encode_move(source_square,target_square,piece,0,1,0,0,0));

                        }

                        //pop ls1b of pawn attacks
                        pop_bit(attacks,target_square);

                    }

                    //generate enpassant captures
                    if(board->enpassant != no_sq){

                        //lookup pawn attacks and bitwise AND with enpassant square bit
                        U64 enpassant_attacks = 
                            pawn_attacks[board->side][source_square] & (1ULL<<board->enpassant);

                        //make sure enpassant capture is available
                        if(enpassant_attacks){

                            //init enpassant capture target square
                            int target_enpassant = get_ls1b_index(enpassant_attacks);
                            //printf("pawn enpassant capture: %s%s\n", square_to_coordinates[source_square], square_to_coordinates[target_enpassant]);
                                                    //[target_enpassant]
                            add_move(move_list, encode_move(source_square,target_enpassant,piece,0,1,0,1,0));

                        }

                    }

                    //pop ls1b from piece bitboard copy
                    pop_bit(bitboard, source_square);
                }
            }

             //castling moves
            if(piece==k){

                //king side castle is available
                if(board->castle & bk){

                    //make sure squares between king and king's rook are empty
                    if( !get_bit(board->occupancies[both],f8) && !get_bit(board->occupancies[both],g8) ){
                        //get_bit==0

                        //make sure king and the f8 square are not under attacks
                        if( !is_square_attacked(board,e8,white) && 
                                !is_square_attacked(board,f8,white) ){
                        //WHY NOT CONSIDER g8 HERE?????????
                            //printf("castle kingside: e8g8\n");
                            add_move(move_list, encode_move(e8,g8,piece,0,0,0,0,1));


                        }

                    }
                }
                //queen side castling is available
                if(board->castle & bq){

                    //make sure squares between king and queen's's rook are empty
                    if( !get_bit(board->occupancies[both],d8) && !get_bit(board->occupancies[both],c8) 
                            && !get_bit(board->occupancies[both],b8)){
                        //get_bit==0

                        //make sure king and the d8 square are not under attacks
                        if( !is_square_attacked(board,e8,white) && 
                                !is_square_attacked(board,d8,white) ){
                        //WHY NOT CONSIDER c8 HERE?????????
                            //printf("castle queenside: e8c8\n");
                            add_move(move_list, encode_move(e8,c8,piece,0,0,0,0,1));


                        }

                    }
                }


            }


        } 

        //generate knight moves
        if( (board->side==white) ? piece==N : piece==n ){

            //loop over source squares of piece bitboard copy
            while(bitboard){

                //init source square
                source_square = get_ls1b_index(bitboard);

                //init piece attacks in order to get set of target squares
                attacks = knight_attacks[source_square]
                     & (~board->occupancies[board->side]);
                // ! is logical not
                // ~ is bitwise not
                // &= occupancies[!side] is invalid 
                //becausde it only considers opp colour but not empty squares
                //??????????????

                //loop over target squares available from generated attacks
                while(attacks){

                    //init tagrte square
                    target_square = get_ls1b_index(attacks);

                    //quite move    
                    if( !get_bit( ((board->side==white) ? board->occupancies[black] : board->occupancies[white]) , target_square )){

                        //printf("piece quiet : %s%s\n", square_to_coordinates[source_square], square_to_coordinates[target_square]);
                        add_move(move_list, encode_move(source_square,target_square,piece,0,0,0,0,0));

                    }
                    //capture move
                    else{
                        //printf("piece capture : %s%s\n", square_to_coordinates[source_square], square_to_coordinates[target_square]);
                        add_move(move_list, encode_move(source_square,target_square,piece,0,1,0,0,0));

                    }


                    //pop ls1b in current attacks set
                    pop_bit(attacks,target_square);

                }


                //pop ls1b of the current piece bitboard array
                pop_bit(bitboard,source_square);

            }

        }


        //generate bishop moves
        if( (board->side==white) ? piece==B : piece==b ){

            //loop over source squares of piece bitboard copy
            while(bitboard){

                //init source square
                source_square = get_ls1b_index(bitboard);

                //init piece attacks in order to get set of target squares
                attacks = get_bishop_attacks(source_square,board->occupancies[both])
                     & (~board->occupancies[board->side]);
                // ! is logical not
                // ~ is bitwise not
                // &= occupancies[!side] is invalid 
                //becausde it only considers opp colour but not empty squares
                //??????????????

                //loop over target squares available from generated attacks
                while(attacks){

                    //init tagrte square
                    target_square = get_ls1b_index(attacks);

                    //quite move    
                    if( !get_bit( ((board->side==white) ? board->occupancies[black] : board->occupancies[white]) , target_square )){

                        //printf("piece quiet : %s%s\n", square_to_coordinates[source_square], square_to_coordinates[target_square]);
                        add_move(move_list, encode_move(source_square,target_square,piece,0,0,0,0,0));

                    }
                    //capture move
                    else{
                        //printf("piece capture : %s%s\n", square_to_coordinates[source_square], square_to_coordinates[target_square]);
                        add_move(move_list, encode_move(source_square,target_square,piece,0,1,0,0,0));

                    }

                    //pop ls1b in current attacks set
                    pop_bit(attacks,target_square);

                }

                //pop ls1b of the current piece bitboard array
                pop_bit(bitboard,source_square);

            }

        }


        //generate rook moves
        if( (board->side==white) ? piece==R : piece==r ){

            //loop over source squares of piece bitboard copy
            while(bitboard){

                //init source square
                source_square = get_ls1b_index(bitboard);

                //init piece attacks in order to get set of target squares
                attacks = get_rook_attacks(source_square,board->occupancies[both])
                     & (~board->occupancies[board->side]);
                // ! is logical not
                // ~ is bitwise not
                // &= occupancies[!side] is invalid 
                //becausde it only considers opp colour but not empty squares
                //??????????????

                //loop over target squares available from generated attacks
                while(attacks){

                    //init tagrte square
                    target_square = get_ls1b_index(attacks);

                    //quite move    
                    if( !get_bit( ((board->side==white) ? board->occupancies[black] : board->occupancies[white]) , target_square )){

                        //printf("piece quiet : %s%s\n", square_to_coordinates[source_square], square_to_coordinates[target_square]);
                        add_move(move_list, encode_move(source_square,target_square,piece,0,0,0,0,0));

                    }
                    //capture move
                    else{
                        //printf("piece capture : %s%s\n", square_to_coordinates[source_square], square_to_coordinates[target_square]);
                        add_move(move_list, encode_move(source_square,target_square,piece,0,1,0,0,0));

                    }


                    //pop ls1b in current attacks set
                    pop_bit(attacks,target_square);

                }


                //pop ls1b of the current piece bitboard array
                pop_bit(bitboard,source_square);

            }

        }


        //generate queen moves
        if( (board->side==white) ? piece==Q : piece==q ){

            //loop over source squares of piece bitboard copy
            while(bitboard){

                //init source square
                source_square = get_ls1b_index(bitboard);

                //init piece attacks in order to get set of target squares
                attacks = get_queen_attacks(source_square,board->occupancies[both])
                     & (~board->occupancies[board->side]);
                // ! is logical not
                // ~ is bitwise not
                // &= occupancies[!side] is invalid 
                //becausde it only considers opp colour but not empty squares
                //??????????????

                //loop over target squares available from generated attacks
                while(attacks){

                    //init tagrte square
                    target_square = get_ls1b_index(attacks);

                    //quite move    
                    if( !get_bit( ((board->side==white) ? board->occupancies[black] : board->occupancies[white]) , target_square )){

                        //printf("piece quiet : %s%s\n", square_to_coordinates[source_square], square_to_coordinates[target_square]);
                        add_move(move_list, encode_move(source_square,target_square,piece,0,0,0,0,0));

                    }
                    //capture move
                    else{
                        //printf("piece capture : %s%s\n", square_to_coordinates[source_square], square_to_coordinates[target_square]);
                        add_move(move_list, encode_move(source_square,target_square,piece,0,1,0,0,0));

                    }


                    //pop ls1b in current attacks set
                    pop_bit(attacks,target_square);

                }


                //pop ls1b of the current piece bitboard array
                pop_bit(bitboard,source_square);

            }

        }


        //generate king moves
        if( (board->side==white) ? piece==K : piece==k ){

            //loop over source squares of piece bitboard copy
            while(bitboard){

                //init source square
                source_square = get_ls1b_index(bitboard);

                //init piece attacks in order to get set of target squares
                attacks = king_attacks[source_square]
                     & (~board->occupancies[board->side]);
                // ! is logical not
                // ~ is bitwise not
                // &= occupancies[!side] is invalid 
                //becausde it only considers opp colour but not empty squares
                //??????????????

                //loop over target squares available from generated attacks
                while(attacks){

                    //init tagrte square
                    target_square = get_ls1b_index(attacks);

                    //quite move    
                    if( !get_bit( ((board->side==white) ? board->occupancies[black] : board->occupancies[white]) , target_square )){

                        //printf("piece quiet : %s%s\n", square_to_coordinates[source_square], square_to_coordinates[target_square]);
                        add_move(move_list, encode_move(source_square,target_square,piece,0,0,0,0,0));

                    }
                    //capture move
                    else{
                        //printf("piece capture : %s%s\n", square_to_coordinates[source_square], square_to_coordinates[target_square]);
                        add_move(move_list, encode_move(source_square,target_square,piece,0,1,0,0,0));

                    }


                    //pop ls1b in current attacks set
                    pop_bit(attacks,target_square);

                }

                //pop ls1b of the current piece bitboard array
                pop_bit(bitboard,source_square);

            }

        }


    }



}

