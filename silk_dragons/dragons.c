/* Silk Dragons, the game of ML-Arena's challenge, in C: to train on many games at once, or to look ahead in an agent.

   The rules are those of dragons.py, the file that referees the matches: the same operations in the same order, about 100
   times faster on one core. Compiled with -ffp-contract=off it gives the same numbers as dragons.py to the last bit.

       cc -O3 -march=native -fno-math-errno -fno-trapping-math -ffp-contract=off -fopenmp -shared -fPIC -o game.so dragons.c -lm

   Do not name it dragons.so: Python would import it in place of dragons.py. Without OpenMP (Apple's clang), leave -fopenmp
   out. To submit game.so with an agent, compile it on Linux x86-64 without -march=native.

   Side 0 starts on the left, side 1 on the right; all positions are those of side 0's view. */
#include "dragons.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t splitmix(uint64_t *state)
{
    uint64_t z = *state += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static double uniform(uint64_t *state) { return (double)(splitmix(state) >> 11) / 9007199254740992.0; }

static void disc(uint64_t *state, double *x, double *y)
{
    double q;
    do {
        *x = 2 * uniform(state) - 1;
        *y = 2 * uniform(state) - 1;
        q = *x * *x + *y * *y;
    } while (!(0 < q && q <= 1));
}

static double far(double x, double y, double u, double v) { return sqrt((x - u) * (x - u) + (y - v) * (y - v)); }

static void add_lantern(Game *g, double x, double y, double vx, double vy, int lit, int out, int swarm)
{
    if (g->lanterns == LANTERNS) {
        fprintf(stderr, "dragons.c: more than %d lanterns\n", LANTERNS);
        abort();
    }
    g->lantern[g->lanterns++] = (Lantern){x, y, vx, vy, lit, out, swarm, g->next_id++};
}

/* A new swarm, as far from one head as from the other, away from the heads and from the other swarms. */
static void announce(Game *g)
{
    uint64_t seed = splitmix(&g->seeds);
    double x0 = HEAD_X(&g->d[0]), y0 = HEAD_Y(&g->d[0]), x1 = HEAD_X(&g->d[1]), y1 = HEAD_Y(&g->d[1]);
    double apart = far(x0, y0, x1, y1), ux = 1, uy = 0, best = INFINITY, x = 0, y = 0;
    if (apart > 1e-9) {
        ux = (y0 - y1) / apart;
        uy = (x1 - x0) / apart;
    }
    for (int k = 0; k < 32; k++) {
        double shift = 40 * uniform(&seed) - 20;
        double px = (x0 + x1) * 0.5 + shift * ux, py = (y0 + y1) * 0.5 + shift * uy;
        double rim = px * px / (SKY_X * SKY_X) + py * py / (SKY_Y * SKY_Y);
        if (rim > 0.64) {
            px = px * 0.8 / sqrt(rim);
            py = py * 0.8 / sqrt(rim);
        }
        double d0 = far(px, py, x0, y0), d1 = far(px, py, x1, y1);
        int crowd = 0;
        for (int i = 0; i < g->swarms; i++)
            crowd += far(px, py, g->swarm[i].x, g->swarm[i].y) < 5 ? 5 : 0;
        double cost = fabs(d0 - d1) + ((d0 < d1 ? d0 : d1) < 4 ? 5 : 0) + crowd;
        if (cost < best) {
            best = cost;
            x = px;
            y = py;
        }
    }
    int n = MANY_LOW + (int)(uniform(&seed) * (MANY_HIGH - MANY_LOW + 1));
    double radius = WIDE_LOW + (WIDE_HIGH - WIDE_LOW) * uniform(&seed), vx, vy;
    disc(&seed, &vx, &vy);
    double speed = DRIFT / sqrt(vx * vx + vy * vy) * (x * vx + y * vy > 0 ? -1 : 1);
    vx *= speed;
    vy *= speed;
    int lit = g->step + NOTICE * HZ, out = lit + LIFE * HZ, number = g->next_swarm++;
    g->swarm[g->swarms++] = (Swarm){x, y, vx, vy, radius, lit, out, n, number};
    for (int i = 0; i < n; i++) {
        double dx, dy;
        disc(&seed, &dx, &dy);
        add_lantern(g, x + radius * dx, y + radius * dy, vx, vy, lit, out, number);
    }
}

static void drop_tail(Dragon *d)
{
    double flown = d->at[d->n - 1];
    while (flown - d->at[d->tail] > d->silk)
        d->tail++;
}

void new_game(Game *g, uint64_t seed)
{
    memset(g, 0, sizeof *g);
    g->seeds = seed;
    for (int side = 0; side < 2; side++) {
        Dragon *d = &g->d[side];
        d->dy = side ? -1 : 1;
        d->n = (int)(FLOOR / 0.2) + 2;
        d->silk = FLOOR;
        for (int k = 0; k < d->n; k++) {
            d->x[k] = side ? 0.6 * SKY_X : -0.6 * SKY_X;
            d->y[k] = -d->dy * (d->n - 1 - k) * 0.2;
            d->at[k] = k * 0.2;
        }
        drop_tail(d);
    }
    announce(g);
}

static void fly(Dragon *d, double turn, double boost)
{
    turn = turn < -1 ? -1 : turn > 1 ? 1 : turn;
    boost = boost < 0 ? 0 : boost > 1 ? 1 : boost;
    if (d->n == POINTS) {               /* no room left: the body goes back to the start of the arrays */
        int keep = d->n - d->tail;
        memmove(d->x, d->x + d->tail, keep * sizeof(double));
        memmove(d->y, d->y + d->tail, keep * sizeof(double));
        memmove(d->at, d->at + d->tail, keep * sizeof(double));
        d->tail = 0;
        d->n = keep;
    }
    double x = HEAD_X(d), y = HEAD_Y(d);
    if (d->silk - FLOOR < BURN * DT)
        boost = 0;
    if (x * x / (SKY_X * SKY_X) + y * y / (SKY_Y * SKY_Y) > 1)
        turn = d->dy * x - d->dx * y >= 0 ? 1 : -1;
    double t = turn * TURN * DT * 0.5, c = (1 - t * t) / (1 + t * t), s = 2 * t / (1 + t * t);
    double dx = d->dx * c - d->dy * s, dy = d->dy * c + d->dx * s, norm = sqrt(dx * dx + dy * dy);
    d->dx = dx / norm;
    d->dy = dy / norm;
    d->boost = boost;
    double step = SPEED * (1 + BOOST * boost) * DT;
    d->x[d->n] = x + d->dx * step;
    d->y[d->n] = y + d->dy * step;
    d->at[d->n] = d->at[d->n - 1] + step;
    d->n++;
    double silk = d->silk + (GROW * (1 - boost) - BURN * boost) * DT;
    d->silk = silk < FLOOR ? FLOOR : silk > FULL ? FULL : silk;
    drop_tail(d);
}

/* The first point of the body that (x, y) touches, going from the head to the tail, at least `start` behind the head; or -1. */
static int touched(const Dragon *d, double x, double y, double start)
{
    int hit = 0;
    for (int i = d->tail; i < d->n; i++)        /* nearly always no: the compiler does many points at a time */
        hit |= (d->x[i] - x) * (d->x[i] - x) + (d->y[i] - y) * (d->y[i] - y) < TOUCH * TOUCH
             & d->at[d->n - 1] - d->at[i] >= start;
    if (hit)
        for (int i = d->n - 1; i >= d->tail; i--)
            if (d->at[d->n - 1] - d->at[i] >= start
                && (d->x[i] - x) * (d->x[i] - x) + (d->y[i] - y) * (d->y[i] - y) < TOUCH * TOUCH)
                return i;
    return -1;
}

/* Is (x, y) inside the loop that the body makes from point `from` to its head? */
static int inside(const Dragon *d, int from, double x, double y)
{
    int odd = 0;
    double px = HEAD_X(d), py = HEAD_Y(d);
    for (int i = from; i < d->n; i++) {
        double qx = d->x[i], qy = d->y[i];
        if ((qy > y) != (py > y) && x < (px - qx) * (y - qy) / (py - qy) + qx)
            odd = !odd;
        px = qx;
        py = qy;
    }
    return odd;
}

/* Cut a dragon `at` units behind its head. The silk that falls becomes lanterns, but for what is inside the ring. */
static void cut(Game *g, Dragon *d, double at, const Dragon *ring, int from)
{
    at = at > FLOOR ? at : FLOOR;
    double flown = d->at[d->n - 1], following = at + 0.5;
    for (int i = d->n - 1; i >= d->tail; i--)
        if (flown - d->at[i] >= following) {
            following += 1;
            if (!ring || !inside(ring, from, d->x[i], d->y[i]))
                add_lantern(g, d->x[i], d->y[i], 0, 0, g->step, g->step + LOOSE * HZ, -1);
        }
    d->silk = at < d->silk ? at : d->silk;
}

static void physics(Game *g, const double action[2][2])
{
    int now = ++g->step, n = 0;
    fly(&g->d[0], action[0][0], action[0][1]);
    fly(&g->d[1], action[1][0], action[1][1]);
    for (int i = 0; i < g->lanterns; i++) {
        Lantern l = g->lantern[i];
        l.x += l.vx * DT;
        l.y += l.vy * DT;
        if (now < l.out)
            g->lantern[n++] = l;
    }
    g->lanterns = n;
    n = 0;
    for (int i = 0; i < g->swarms; i++) {
        Swarm w = g->swarm[i];
        w.x += w.vx * DT;
        w.y += w.vy * DT;
        if (now < w.out && w.n)
            g->swarm[n++] = w;
    }
    g->swarms = n;
    if (!g->quiet && now % (EVERY * HZ) == 0 && now < LAST - (NOTICE + 4) * HZ)
        announce(g);

    /* Cuts: a head on the rival's silk. Both are found before either is made. */
    double at[2];
    int hit[2], from[2];
    for (int side = 0; side < 2; side++) {
        const Dragon *rival = &g->d[!side];
        hit[side] = touched(rival, HEAD_X(&g->d[side]), HEAD_Y(&g->d[side]), FLOOR);
        at[side] = hit[side] >= 0 ? rival->at[rival->n - 1] - rival->at[hit[side]] : 0;
    }
    for (int side = 0; side < 2; side++) {
        Dragon *rival = &g->d[!side];
        if (hit[side] >= 0 && rival->silk - at[side] > CUT && now >= rival->safe_until) {
            rival->safe_until = now + SAFE * HZ;
            g->did[side].cut++;
            cut(g, rival, at[side], 0, 0);
        }
    }
    drop_tail(&g->d[0]);
    drop_tail(&g->d[1]);

    /* Rings: a head on its own silk. Rings closed at the same moment both take what is inside. */
    for (int side = 0; side < 2; side++)
        from[side] = touched(&g->d[side], HEAD_X(&g->d[side]), HEAD_Y(&g->d[side]), NECK);
    if (from[0] < 0 && from[1] < 0)
        return;
    char taken[LANTERNS] = {0};
    double caught[2] = {-1, -1};
    for (int side = 0; side < 2; side++)
        if (from[side] >= 0) {
            Dragon *d = &g->d[side], *rival = &g->d[!side];
            int silk = 0;
            double following = -0.1;            /* not 0: points lie 0.2 apart, rounding would choose */
            n = 0;
            for (int i = 0; i < g->lanterns; i++)
                if (g->lantern[i].lit <= now && inside(d, from[side], g->lantern[i].x, g->lantern[i].y))
                    n += taken[i] = 1;
            for (int i = rival->n - 1; i >= rival->tail; i--) { /* one unit of the rival's silk counts as one lantern */
                double behind = rival->at[rival->n - 1] - rival->at[i];
                if (behind >= following) {
                    following += 1;
                    if (inside(d, from[side], rival->x[i], rival->y[i])) {
                        silk++;
                        if (caught[side] < 0)
                            caught[side] = behind;
                    }
                }
            }
            n += silk;
            int points = n * (n + 1) / 2;
            if (points) {
                d->score += points;
                d->scored_at = now;
            }
            g->did[side].ring++;
            g->did[side].empty += n == 0;
            g->did[side].silk += silk;
            g->did[side].head += caught[side] == 0;
            g->did[side].points += points;
        }
    n = 0;
    for (int i = 0; i < g->lanterns; i++)
        if (!taken[i])
            g->lantern[n++] = g->lantern[i];
        else
            for (int k = 0; k < g->swarms; k++)
                g->swarm[k].n -= g->swarm[k].number == g->lantern[i].swarm;
    g->lanterns = n;
    for (int side = 0; side < 2; side++)
        if (caught[side] >= 0)
            cut(g, &g->d[!side], caught[side], &g->d[side], from[side]);
    for (int side = 0; side < 2; side++)
        if (from[side] >= 0)
            g->d[side].silk = FLOOR;
    drop_tail(&g->d[0]);
    drop_tail(&g->d[1]);
}

void tick(Game *g, const double action[2][2])
{
    memset(g->did, 0, sizeof g->did);
    for (int k = 0; k < STEPS; k++)
        physics(g, action);
}

int over(const Game *g) { return g->step >= LAST; }

int winner(const Game *g)
{
    const Dragon *a = &g->d[0], *b = &g->d[1];
    if (a->score != b->score)
        return a->score < b->score;
    return a->scored_at == b->scored_at ? -1 : a->scored_at > b->scored_at;
}

/* A game that goes on from what a player sees, who is side 0; no new swarm will come. dragons: [mine, theirs] x [dx, dy, silk,
   safe]; bodies: my points then theirs, from head to tail; points: how many of each; lanterns and swarms as in the state. */
void from_state(Game *g, double time, const int *score, const double *dragons, const double *bodies, const int *points,
                const double *lanterns, int n_lanterns, const double *swarms, int n_swarms)
{
    memset(g, 0, sizeof *g);
    g->quiet = 1;
    g->step = (int)(time * HZ + 0.5);
    for (int side = 0; side < 2; side++) {
        Dragon *d = &g->d[side];
        const double *see = dragons + 4 * side;
        d->dx = see[0];
        d->dy = see[1];
        d->silk = see[2];
        d->safe_until = g->step + (int)(see[3] * HZ + 0.5);
        d->score = score[side];
        d->n = points[side];
        for (int i = 0; i < d->n; i++) {
            const double *p = bodies + 2 * (d->n - 1 - i);
            d->x[i] = p[0];
            d->y[i] = p[1];
            d->at[i] = i ? d->at[i - 1] + far(d->x[i - 1], d->y[i - 1], p[0], p[1]) : 0;
        }
        bodies += 2 * d->n;
    }
    for (int i = 0; i < n_swarms; i++) {
        const double *w = swarms + 8 * i;
        g->swarm[g->swarms++] = (Swarm){w[0], w[1], w[2], w[3], w[4], g->step + (int)(w[6] * HZ + 0.5),
                                        g->step + (int)(w[7] * HZ + 0.5), (int)w[5], g->next_swarm++};
    }
    for (int i = 0; i < n_lanterns; i++) {
        const double *l = lanterns + 6 * i;
        int swarm = -1;
        for (int k = 0; k < g->swarms; k++)     /* the lanterns of a swarm drift exactly as it does */
            if (g->swarm[k].vx == l[2] && g->swarm[k].vy == l[3])
                swarm = g->swarm[k].number;
        add_lantern(g, l[0], l[1], l[2], l[3], g->step + (int)(l[4] * HZ + 0.5), g->step + (int)(l[5] * HZ + 0.5), swarm);
    }
}

/* Many games at once. Game i starts with seed + i; a game that is over starts again on its next tick, with a new seed. */
Game *games_new(int n, uint64_t seed)
{
    Game *g = malloc(n * sizeof *g);
    for (int i = 0; i < n; i++)
        new_game(&g[i], seed + i);
    return g;
}

void games_free(Game *g) { free(g); }

void games_tick(Game *g, int n, const double *action, int threads)
{
    #pragma omp parallel for num_threads(threads)
    for (int i = 0; i < n; i++) {
        if (over(&g[i]))
            new_game(&g[i], splitmix(&g[i].seeds));
        tick(&g[i], (const double(*)[2])(action + 4 * i));
    }
    (void)threads;
}
