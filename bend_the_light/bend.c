/* Bend the Light: the rules of ML-Arena's challenge in C, to search and to train. bend.py is the reference; this is the same game,
   to the last action (test_local.py compares them), about 1,000 times faster.

       cc -O3 -shared -fPIC -o light.so bend.c        from Python, with ctypes
       #include "bend.c"                              from your own search

   Do not name it bend.so: Python would import it in place of bend.py. To submit light.so with an agent, compile it on Linux x86-64
   without -march=native.

   A cell is 13 * row + column. A kind is 1 for '/', 2 for '\'. Player 0 is Amber, the left half; player 1 is Blue.
   To look ahead, copy the Game (`Game next = *g; play(&next, ...)`): it holds no pointer and is about 400 bytes.

   new_game      from the eight mirrors of a start
   random_start  from a seed (its own draw: not the one bend.py makes of the same seed)
   from_state    from what an agent receives: you are then player 0
   legal, play   one action
   moves         every legal action, with what the lamp would pay after it */
#include <stdint.h>
#include <string.h>

#define SIZE 13
#define CELLS (SIZE * SIZE)
#define MIDDLE (SIZE / 2)
#define LAMP (MIDDLE * SIZE + MIDDLE)
#define ACTIONS 59
#define PAIRS 4
#define MAX_MOVES (2 * CELLS)

typedef struct {
    uint16_t row[SIZE], col[SIZE];      /* one bit per cell that is not empty */
    int8_t kind[CELLS];                 /* 0 empty, 1 '/', 2 '\', 3 the lamp */
    int8_t owner[CELLS];                /* 0 nobody, 1 Amber, 2 Blue */
    int16_t player, last, left;         /* who acts, the cell of the previous action or -1, the actions left */
    int32_t score[2];
} Game;

typedef struct { int16_t cell, kind, pay[2]; } Move;    /* pay: Amber's and Blue's points if the lamp flashed right after */

/* Directions: 0 up, 1 right, 2 down, 3 left. */
static const int8_t STEP[4] = {-SIZE, 1, SIZE, -1}, BEND[3][4] = {{0, 1, 2, 3}, {1, 0, 3, 2}, {3, 2, 1, 0}};

int game_size(void) { return sizeof(Game); }

static void put(Game *g, int cell, int kind) {
    g->kind[cell] = kind;
    g->row[cell / SIZE] |= 1 << cell % SIZE;
    g->col[cell % SIZE] |= 1 << cell / SIZE;
}

static void take(Game *g, int cell) {
    g->kind[cell] = 0;
    g->row[cell / SIZE] &= ~(1 << cell % SIZE);
    g->col[cell % SIZE] &= ~(1 << cell / SIZE);
}

static void clear(Game *g, int opener) {
    memset(g, 0, sizeof *g);
    put(g, LAMP, 3);
    g->player = opener;
    g->last = -1;
    g->left = ACTIONS;
}

/* start: row, column, kind of each of the eight mirrors */
void new_game(Game *g, const int32_t start[2 * PAIRS][3], int opener) {
    clear(g, opener);
    for (int i = 0; i < 2 * PAIRS; i++) put(g, start[i][0] * SIZE + start[i][1], start[i][2]);
}

static uint64_t draw(uint64_t *seed) {  /* splitmix64 */
    uint64_t z = (*seed += 0x9E3779B97F4A7C15ULL);
    z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ z >> 27) * 0x94D049BB133111EBULL;
    return z ^ z >> 31;
}

void random_start(Game *g, uint64_t seed, int opener) {
    clear(g, opener);
    for (int n = 0; n < PAIRS;) {
        int r = draw(&seed) % SIZE, c = draw(&seed) % MIDDLE, kind = 1 + draw(&seed) % 2;
        if (g->kind[r * SIZE + c]) continue;
        put(g, r * SIZE + c, kind);
        put(g, r * SIZE + SIZE - 1 - c, 3 - kind);
        n++;
    }
}

/* board: the 169 characters of state["board"]; owner: the 169 numbers of state["owner"]; last: a cell or -1. The score starts at 0. */
void from_state(Game *g, const char *board, const int8_t *owner, int last, int left) {
    clear(g, 0);
    for (int i = 0; i < CELLS; i++) {
        if (board[i] == '/' || board[i] == '\\') put(g, i, board[i] == '/' ? 1 : 2);
        g->owner[i] = owner[i] < 0 ? 2 : owner[i];
    }
    g->last = last;
    g->left = left;
}

/* A beam that leaves (r, c) in direction d after `hits` hits: what it pays, + for Amber, - for Blue. */
static inline int beam(const Game *g, int r, int c, int d, int hits) {
    for (;;) {
        unsigned ahead;
        switch (d) {
        case 0:
            if (!(ahead = g->col[c] & ((1u << r) - 1))) return c < MIDDLE ? hits : c > MIDDLE ? -hits : 0;
            r = 31 - __builtin_clz(ahead);
            break;
        case 1:
            if (!(ahead = (unsigned)g->row[r] >> (c + 1))) return -hits;
            c += 1 + __builtin_ctz(ahead);
            break;
        case 2:
            if (!(ahead = (unsigned)g->col[c] >> (r + 1))) return c < MIDDLE ? hits : c > MIDDLE ? -hits : 0;
            r += 1 + __builtin_ctz(ahead);
            break;
        default:
            if (!(ahead = g->row[r] & ((1u << c) - 1))) return hits;
            c = 31 - __builtin_clz(ahead);
        }
        int kind = g->kind[r * SIZE + c];
        if (kind == 3) return 0;
        d = BEND[kind][d];
        hits++;
    }
}

static inline void share(int up, int down, int16_t pay[2]) {
    pay[0] = (up > 0 ? up : 0) + (down > 0 ? down : 0);
    pay[1] = (up < 0 ? -up : 0) + (down < 0 ? -down : 0);
}

int legal(const Game *g, int cell, int kind) {
    if (!g->left || cell < 0 || cell >= CELLS || cell == LAMP || kind < 1 || kind > 2) return 0;
    return !g->kind[cell] || (g->owner[cell] != 2 - g->player && g->last != cell && g->kind[cell] != kind);
}

/* -1: refused, nothing changed. 0: the turn goes on. 1: the turn is over, `pay` is what the lamp paid Amber and Blue. */
int play(Game *g, int cell, int kind, int16_t pay[2]) {
    if (!legal(g, cell, kind)) return -1;
    if (!g->kind[cell]) g->owner[cell] = g->player + 1;
    put(g, cell, kind);
    g->last = cell;
    if (--g->left % 2) return 0;
    share(beam(g, MIDDLE, MIDDLE, 0, 0), beam(g, MIDDLE, MIDDLE, 2, 0), pay);
    g->score[0] += pay[0];
    g->score[1] += pay[1];
    g->player ^= 1;
    return 1;
}

/* The legal actions on the light, in the order of state["light"], '/' first; with `dark`, then those off the light, which do not change
   what the lamp pays. Returns how many; `out` holds MAX_MOVES. Zero without `dark`: this player cannot touch the light. */
int moves(const Game *now, Move *out, int dark) {
    if (!now->left) return 0;
    Game copy = *now, *g = &copy;
    int16_t lit[CELLS];
    int8_t from[2][CELLS], seen[CELLS] = {0};           /* seen: bit 0 by the beam up, bit 1 by the beam down */
    int16_t hits[2][CELLS];
    int pay[2], cells = 0, n = 0;
    for (int b = 0; b < 2; b++) {
        int cell = LAMP, d = 2 * b, count = 0;          /* a beam reaches a cell first from `from`, after `hits` hits */
        for (;;) {
            if (d == 0 ? cell < SIZE : d == 2 ? cell >= CELLS - SIZE : cell % SIZE == (d == 1 ? SIZE - 1 : 0)) {
                int c = cell % SIZE;
                pay[b] = d == 1 ? -count : d == 3 ? count : c < MIDDLE ? count : c > MIDDLE ? -count : 0;
                break;
            }
            cell += STEP[d];
            if (cell == LAMP) { pay[b] = 0; break; }
            if (!(seen[cell] >> b & 1)) {
                if (!seen[cell]) lit[cells++] = cell;
                seen[cell] |= 1 << b;
                from[b][cell] = d;
                hits[b][cell] = count;
            }
            if (g->kind[cell]) { d = BEND[g->kind[cell]][d]; count++; }
        }
    }
    for (int i = 0; i < cells; i++) {
        int cell = lit[i], old = g->kind[cell];
        for (int kind = 1; kind < 3; kind++) {
            if (!legal(now, cell, kind)) continue;
            int after[2];
            put(g, cell, kind);
            for (int b = 0; b < 2; b++)
                after[b] = seen[cell] >> b & 1 ? beam(g, cell / SIZE, cell % SIZE, BEND[kind][from[b][cell]], hits[b][cell] + 1) : pay[b];
            out[n] = (Move){cell, kind, {0, 0}};
            share(after[0], after[1], out[n++].pay);
        }
        if (old) g->kind[cell] = old;
        else take(g, cell);
    }
    for (int cell = 0; dark && cell < CELLS; cell++)
        for (int kind = 1; kind < 3 && !seen[cell]; kind++)
            if (legal(now, cell, kind)) {
                out[n] = (Move){cell, kind, {0, 0}};
                share(pay[0], pay[1], out[n++].pay);
            }
    return n;
}
