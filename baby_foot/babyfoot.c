/* Baby-foot: the table of ML-Arena's "Baby-Foot" challenge, in C, to train an agent on many tables at once.

   The rules and the physics are those of babyfoot.py, the file that referees the matches: the same operations in the same
   order, more than 100 times faster on one core. Compiled with -ffp-contract=off, it gives the same numbers as babyfoot.py
   to the last bit.

       cc -O3 -march=native -ffp-contract=off -fopenmp -shared -fPIC -o table.so babyfoot.c -lm

   Do not name it babyfoot.so: Python would import it in place of babyfoot.py. Without OpenMP (Apple's clang), leave
   -fopenmp out: the tables are then computed one after the other. To submit table.so with an agent, compile it on Linux
   x86-64 without -march=native and without -fopenmp.

   One table:    new_game, tick (50 ms of play, one decision of each side), observe (what a side sees), serve_at, and
                 from_state, to look ahead from the state an agent receives.
   Many tables:  tables_new, tables_observe, tables_tick, at the end of the file. The starter notebook calls them from Python.

   Centimetres and seconds; angles are in radians inside, in degrees in what goes in and out. Side 0 attacks to the right
   (x > 0), side 1 to the left. */
#include <math.h>
#include <stdint.h>
#include <string.h>

/* The constants of babyfoot.py, under the same names. */
#define LENGTH 120.0
#define WIDTH 68.0
#define GOAL 26.0
#define BALL 1.75
#define LEG 7.6
#define FOOT 0.8
#define HALF 0.5
#define MAX_ANGLE 80.0
#define UP 48.0
#define SLIDE 60.0
#define SLIDE_ACC 1200.0
#define TURN 40.0
#define TURN_ACC 1600.0
#define KICK 0.45
#define SOFT 25.0
#define GRIP 0.35
#define WALL 0.8
#define ROLL 30.0
#define FASTEST 800.0
#define CORNER 45.0
#define SLOPE 120.0
#define TICK 0.05
#define GOALS 10
#define TIME 120.0
#define EXTRA 60.0
#define HOLD 5.0
#define DEAD 8.0
#define NEAR 2.0
static const double ROD_X[4] = {-52.5, -37.5, -7.5, 22.5}, GAP[4] = {0, 24, 12, 19}, TRAVEL[4] = {12, 20, 8, 13};
static const int MEN[4] = {1, 2, 5, 3}, OWNER[8] = {0, 0, 1, 0, 1, 0, 1, 1};
#define DEG (3.141592653589793 / 180.0)
#define TOP (WIDTH / 2 - BALL)          /* how far the middle of the ball can go: to a side wall, to an end wall */
#define END (LENGTH / 2 - BALL)

typedef struct { double slide, angle, slide_speed, turn_speed, slide_to, turn_to; } Rod;
typedef struct {
    Rod rod[2][4];                      /* side, then goalkeeper, defence, midfield, attack */
    double x, y, vx, vy;                /* the ball */
    double time, held, line, along;     /* line, along: the ball stays near this y, since when */
    int score[2], holder;
    uint64_t rng;
} Game;

static double uniform(Game *g) {        /* 0 to 1 (splitmix64) */
    uint64_t z = (g->rng += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return ((z ^ (z >> 31)) >> 11) * (1.0 / 9007199254740992.0);
}
static double clip(double v, double low, double high) { return v < low ? low : v > high ? high : v; }

/* All the rods go back to the centre, the ball rolls in front of the middle man of the side's midfield. */
static void serve(Game *g, int side) {
    double s = side ? -1 : 1;
    memset(g->rod, 0, sizeof g->rod);
    g->x = s * (ROD_X[2] + 5);
    g->y = s * (uniform(g) * 16 - 8);
    g->vx = 0;
    g->vy = s * (uniform(g) * 30 - 15);
    g->holder = side;
    g->held = 0;
    g->line = g->y;
    g->along = 0;
}

/* A new match; `side` has the ball. Every table of game_size() bytes needs one. */
void new_game(Game *g, uint64_t seed, int side) {
    memset(g, 0, sizeof *g);
    g->rng = seed * 7919 + 17;
    serve(g, side);
}
int game_size(void) { return sizeof(Game); }

/* A serve whose y and speed along y you choose, seen from the side that has the ball. */
void serve_at(Game *g, int side, double y, double vy) {
    double s = side ? -1 : 1;
    serve(g, side);
    g->y = g->line = s * y;
    g->vy = s * vy;
}

/* How deep the ball at x, y is in the nearest foot of rod i of side s; nx, ny: the direction that pushes it out. */
static double overlap(const Rod *r, int s, int i, double x, double y, double *nx, double *ny) {
    double d = s ? -1 : 1, reach = BALL + FOOT, dx = x - d * ROD_X[i] - d * LEG * sin(r->angle);
    if (fabs(dx) >= reach) return 0;
    double k = GAP[i] > 0 ? clip(floor((y - r->slide) / GAP[i] + (MEN[i] - 1) * 0.5 + 0.5), 0, MEN[i] - 1) : 0;
    double dy = y - (r->slide + (k - (MEN[i] - 1) * 0.5) * GAP[i]);
    double ey = dy - clip(dy, -HALF, HALF), q = dx * dx + ey * ey;
    if (q >= reach * reach) return 0;
    q = sqrt(q);
    if (q < 1e-9) { *nx = d; *ny = 0; return reach; }
    *nx = dx / q;
    *ny = ey / q;
    return reach - q;
}

/* One millisecond of play. Returns the side that scored, or -1. */
static int millisecond(Game *g) {
    const double dt = 0.001;
    double x0 = g->x, y0 = g->y, v = sqrt(g->vx * g->vx + g->vy * g->vy), nx, ny;
    if (v > FASTEST) { g->vx *= FASTEST / v; g->vy *= FASTEST / v; v = FASTEST; }
    if (fabs(x0) > CORNER && fabs(y0) > GOAL / 2) g->vx -= copysign(SLOPE * dt, x0);
    else if (v > 0) {
        double k = 1 - ROLL * dt / v;
        if (k < 0) k = 0;
        g->vx *= k;
        g->vy *= k;
    }
    double x = x0 + g->vx * dt, y = y0 + g->vy * dt;

    int n = 0, near[8];                 /* the rods that can touch the ball, and where they were */
    double was[8][2];
    for (int k = 0; k < 8; k++) {
        Rod *r = &g->rod[k >> 2][k & 3];
        double d = k < 4 ? 1 : -1, slide = r->slide, angle = r->angle;
        r->slide_speed += clip(clip((r->slide_to - slide) * 40, -SLIDE, SLIDE) - r->slide_speed, -SLIDE_ACC * dt, SLIDE_ACC * dt);
        r->turn_speed += clip(clip((r->turn_to - angle) * 60, -TURN, TURN) - r->turn_speed, -TURN_ACC * dt, TURN_ACC * dt);
        r->slide = slide + r->slide_speed * dt;
        r->angle = angle + r->turn_speed * dt;
        if (fabs(x - d * ROD_X[k & 3]) < 9.5 && fabs(r->angle) < UP * DEG) { near[n] = k; was[n][0] = slide; was[n][1] = angle; n++; }
    }
    int swap = n == 2 && overlap(&g->rod[near[1] >> 2][near[1] & 3], near[1] >> 2, near[1] & 3, x, y, &nx, &ny)
                       > overlap(&g->rod[near[0] >> 2][near[0] & 3], near[0] >> 2, near[0] & 3, x, y, &nx, &ny);
    int touching = 0, who[8];
    for (int j = 0; j < n; j++) {       /* the deeper contact first, whoever's it is: the table is the same for both sides */
        int e = swap ? 1 - j : j, k = near[e];
        Rod *r = &g->rod[k >> 2][k & 3];
        double d = k < 4 ? 1 : -1, deep = overlap(r, k >> 2, k & 3, x, y, &nx, &ny);
        if (deep <= 0) continue;
        if (fabs(was[e][1]) >= UP * DEG) { r->angle = was[e][1]; r->turn_speed = 0; continue; }  /* he would come down on the ball: he stays up */
        double ux = g->vx - d * LEG * cos(r->angle) * r->turn_speed, uy = g->vy - r->slide_speed;   /* the ball seen from the foot */
        double un = ux * nx + uy * ny;
        if (un < 0) {
            double push = -(1 + (un < -SOFT ? KICK : 0)) * un, rub = clip(uy * nx - ux * ny, -GRIP * push, GRIP * push);
            g->vx += push * nx + rub * ny;
            g->vy += push * ny - rub * nx;
        }
        x += nx * deep;
        y += ny * deep;
        who[touching++] = e;
    }

    int wall = 0;
    if (fabs(y) > TOP) {
        y = copysign(TOP, y);
        wall = 1;
        if (g->vy * y > 0) g->vy *= -WALL;
    }
    if (fabs(x) > END) {
        if (fabs(y) < GOAL / 2) {
            if (fabs(x) > LENGTH / 2) { g->x = x; g->y = y; g->time += dt; return x > 0 ? 0 : 1; }
            double px = copysign(LENGTH / 2, x), py = copysign(GOAL / 2, y);        /* the nearest post */
            double dx = x - px, dy = y - py, q = sqrt(dx * dx + dy * dy);
            if (q > 0 && q < BALL) {
                dx /= q;
                dy /= q;
                double un = g->vx * dx + g->vy * dy;
                wall = 1;
                if (un < 0) { g->vx -= (1 + WALL) * un * dx; g->vy -= (1 + WALL) * un * dy; }
                x = px + dx * BALL;
                y = py + dy * BALL;
            }
        } else {
            x = copysign(END, x);
            wall = 1;
            if (g->vx * x > 0) g->vx *= -WALL;
        }
    }
    if (touching && (wall || touching > 1)) {       /* jammed between a foot and a wall, or two feet: nothing moves */
        int jammed = 0;
        for (int j = 0; j < touching; j++) {
            int k = near[who[j]];
            if (overlap(&g->rod[k >> 2][k & 3], k >> 2, k & 3, x, y, &nx, &ny) > 0.02) jammed = 1;
        }
        if (jammed) {
            for (int j = 0; j < touching; j++) {
                Rod *r = &g->rod[near[who[j]] >> 2][near[who[j]] & 3];
                r->slide = was[who[j]][0];
                r->angle = was[who[j]][1];
                r->slide_speed = r->turn_speed = 0;
            }
            x = x0;
            y = y0;
            g->vx = g->vy = 0;
        }
    }
    g->x = x;
    g->y = y;
    g->time += dt;
    return -1;
}

/* One decision of both sides, 50 ms of play. An action is 8 numbers: slide and angle of the goalkeeper, the defence, the
   midfield and the attack. Returns
       0 or 1  that side scored: count the goal and serve, tick does not do it
       2       a side kept the ball for 5 s: the other side has been served
       3       the ball stayed on one line along the table for 8 s: one side, drawn at random, has been served
       -1      nothing of the kind */
int tick(Game *g, const double *action0, const double *action1) {
    for (int k = 0; k < 8; k++) {
        const double *to = (k < 4 ? action0 : action1) + 2 * (k & 3);
        double travel = TRAVEL[k & 3];
        g->rod[k >> 2][k & 3].slide_to = (k < 4 ? 1 : -1) * clip(to[0], -travel, travel);
        g->rod[k >> 2][k & 3].turn_to = clip(to[1], -MAX_ANGLE, MAX_ANGLE) * DEG;
    }
    for (int i = 0; i < 50; i++) {
        int side = millisecond(g);
        if (side >= 0) return side;
    }
    int holder = OWNER[(int)clip(floor((g->x + 60) / 15), 0, 7)];
    g->held = holder == g->holder ? g->held + TICK : 0;
    g->holder = holder;
    if (fabs(g->y - g->line) > NEAR) { g->line = g->y; g->along = 0; }
    else g->along += TICK;
    if (g->held > HOLD - 1e-9) { serve(g, 1 - holder); return 2; }
    if (g->along > DEAD - 1e-9) { serve(g, uniform(g) < 0.5 ? 0 : 1); return 3; }
    return -1;
}

/* What `side` sees, turned so that it attacks to the right, 42 numbers: ball 4, mine 4 x [slide, angle, slide speed, angle
   speed], theirs the same, held, score 2, time, line 2. */
void observe(const Game *g, int side, double *out) {
    double s = side ? -1 : 1;
    out[0] = s * g->x; out[1] = s * g->y; out[2] = s * g->vx; out[3] = s * g->vy;
    for (int j = 0; j < 8; j++) {
        const Rod *r = &g->rod[j < 4 ? side : 1 - side][j & 3];
        double *q = out + 4 + 4 * j;
        q[0] = s * r->slide; q[1] = r->angle / DEG; q[2] = s * r->slide_speed; q[3] = r->turn_speed / DEG;
    }
    out[36] = g->holder == side ? g->held : -g->held;
    out[37] = g->score[side]; out[38] = g->score[1 - side]; out[39] = g->time;
    out[40] = s * g->line; out[41] = g->along;
}

/* The table of a state, to look ahead from it: the 42 numbers of `observe`. The player who sees them is side 0. */
void from_state(Game *g, const double *seen) {
    new_game(g, 0, 0);
    g->x = seen[0]; g->y = seen[1]; g->vx = seen[2]; g->vy = seen[3];
    for (int j = 0; j < 8; j++) {
        const double *q = seen + 4 + 4 * j;
        g->rod[j >> 2][j & 3] = (Rod){q[0], q[1] * DEG, q[2], q[3] * DEG, q[0], q[1] * DEG};
    }
    g->held = fabs(seen[36]);
    g->holder = OWNER[(int)clip(floor((g->x + 60) / 15), 0, 7)];
    g->score[0] = (int)seen[37]; g->score[1] = (int)seen[38]; g->time = seen[39];
    g->line = seen[40]; g->along = seen[41];
}

/* ---- Many tables at once, for training ----
   `tables` is a block of n * game_size() bytes that the caller allocates (a numpy array of bytes will do). The tables are
   shared between the processor's cores when the file is compiled with -fopenmp.

   A training loop:  tables_new, then again and again: tables_observe, choose the actions of both sides, tables_tick. */

/* n new matches. The ball starts on side 0's midfield on even tables, on side 1's on odd ones. */
void tables_new(Game *tables, int n, uint64_t seed) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) new_game(&tables[i], seed + i, i & 1);
}

/* What both sides see on every table: 42 numbers a side, those of `observe` above, in the units and the order of the
   `state` an agent receives. side0 and side1: n x 42 floats. */
void tables_observe(const Game *tables, int n, float *side0, float *side1) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        double seen[42];
        observe(&tables[i], 0, seen);
        for (int j = 0; j < 42; j++) side0[42 * i + j] = (float)seen[j];
        observe(&tables[i], 1, seen);
        for (int j = 0; j < 42; j++) side1[42 * i + j] = (float)seen[j];
    }
}

/* One decision of both sides on every table, 50 ms of play. action0 and action1: n x 4 x [slide, angle], what an agent
   returns. event[i] says what happened on table i:
       -1  nothing
        0  side 0 scored: side 1 now has the ball
        1  side 1 scored: side 0 now has the ball
        2  a side kept the ball for 5 s: the other side now has it
        3  the ball stayed on one line along the table for 8 s: one side, drawn at random, now has it
        4  the match ended on time: one side, drawn at random, now has the first ball of the next one
   After an event the table has already started again: all the rods at 0, the ball in front of a midfield. A finished match
   is followed by a new one, at 0-0. */
void tables_tick(Game *tables, int n, const float *action0, const float *action1, int8_t *event) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        Game *g = &tables[i];
        double a[8], b[8];
        for (int j = 0; j < 8; j++) { a[j] = action0[8 * i + j]; b[j] = action1[8 * i + j]; }
        int e = tick(g, a, b);
        event[i] = (int8_t)e;
        if (e == 0 || e == 1) { g->score[e]++; serve(g, 1 - e); }
        int s0 = g->score[0], s1 = g->score[1];
        if (s0 >= GOALS || s1 >= GOALS || (g->time > TIME - 1e-6 && s0 != s1) || g->time > TIME + EXTRA - 1e-6) {
            g->score[0] = g->score[1] = 0;
            g->time = 0;
            if (e < 0) { serve(g, uniform(g) < 0.5 ? 0 : 1); event[i] = 4; }
        }
    }
}
