/* Silk Dragons in C: see dragons.c. */
#ifndef DRAGONS_H
#define DRAGONS_H
#include <stdint.h>

/* The constants of dragons.py, under the same names. */
#define SKY_X 15.0
#define SKY_Y 8.6
#define TIME 100
#define HZ 30
#define STEPS 2
#define SPEED 6.0
#define TURN 4.2
#define FULL 14.0
#define FLOOR 4.67
#define GROW 2.33
#define BOOST 0.6
#define BURN 3.0
#define TOUCH 0.35
#define NECK 3.0
#ifndef CUT                     /* these two can be set with -D, to try other rules */
#define CUT 5.0
#endif
#ifndef SAFE
#define SAFE 8
#endif
#define NOTICE 3
#define EVERY 5
#define LIFE 12
#define MANY_LOW 8
#define MANY_HIGH 14
#define WIDE_LOW 1.0
#define WIDE_HIGH 1.7
#define DRIFT 0.4
#define LOOSE 8
#define DT (1.0 / HZ)
#define LAST (TIME * HZ)

#define POINTS 160              /* room for the points of a body: it never has more than 72 */
#define LANTERNS 192
#define SWARMS 8

typedef struct {
    double x[POINTS], y[POINTS], at[POINTS];    /* points tail to n-1, from tail to head; at: distance flown by the head */
    int tail, n;
    double dx, dy, silk, boost;
    int safe_until, scored_at, score;
} Dragon;
typedef struct { double x, y, vx, vy; int lit, out, swarm, id; } Lantern;      /* swarm: its number, -1 for cut silk */
typedef struct { double x, y, vx, vy, radius; int lit, out, n, number; } Swarm;
typedef struct {
    Dragon d[2];
    Lantern lantern[LANTERNS];
    Swarm swarm[SWARMS];
    int lanterns, swarms, step, next_id, next_swarm, quiet;     /* quiet: no new swarm will come */
    uint64_t seeds;
    struct { int cut, ring, empty, silk, head, points; } did[2];        /* what each side did during the last tick */
} Game;

#define HEAD_X(d) ((d)->x[(d)->n - 1])
#define HEAD_Y(d) ((d)->y[(d)->n - 1])

void new_game(Game *g, uint64_t seed);
void tick(Game *g, const double action[2][2]);                  /* [side][turn, boost] */
int over(const Game *g);
int winner(const Game *g);                                      /* 0, 1, or -1 for nobody */
void from_state(Game *g, double time, const int *score, const double *dragons, const double *bodies, const int *points,
                const double *lanterns, int n_lanterns, const double *swarms, int n_swarms);
Game *games_new(int n, uint64_t seed);                          /* many games at once: action[n][2][2] */
void games_free(Game *g);
void games_tick(Game *g, int n, const double *action, int threads);
#endif
