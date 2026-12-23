/* Soap Opera: the rules of foam.py in C, equal to the last bit (test_local.py checks it), to search and to train.
   gcc -O3 -march=x86-64-v3 -ffp-contract=off -shared -fPIC -o libfoam.so foam.c */
#include <stdint.h>
#include <string.h>

#define N 48                    /* bubbles at the start */
#define GLASS 48                /* the dish, in the lists of neighbours */
#define TURNS 80
#define GROWTH 4.0
#define FRESH 8

typedef struct {
    double area[N], rate[N];    /* rate: area gained in a turn, 0 once popped */
    int8_t ring[N + 1][N];      /* neighbours in order around, `len` of them */
    int8_t len[N + 1];
    int8_t colour[N];
    int8_t fresh[FRESH][2];     /* the walls made by the last turns, a < b; -1, -1 for none; `oldest` is the next to go */
    int8_t oldest, turn;
} Foam;

typedef struct { int8_t a, b; } Wall;

static int find(const Foam *f, int a, int b) {
    const int8_t *ring = f->ring[a];
    for (int i = 0, n = f->len[a]; i < n; i++) if (ring[i] == b) return i;
    return -1;
}

static void set_rate(Foam *f, int b) {
    double sides = f->len[b];
    if (find(f, b, GLASS) >= 0) sides = sides + 1 + 6.0 / f->len[GLASS];
    f->rate[b] = GROWTH * (sides - 6);
}

static void ends(const Foam *f, int a, int b, int *c, int *d) {
    int i = find(f, a, b), n = f->len[a];
    *c = f->ring[a][i + 1 < n ? i + 1 : 0];
    *d = f->ring[a][i ? i - 1 : n - 1];
}

static int can_turn(const Foam *f, int a, int b) {
    int c, d;
    ends(f, a, b, &c, &d);
    return c != d && find(f, d, c) < 0;
}

static void drop(Foam *f, int a, int b) {
    int i = find(f, a, b), n = --f->len[a];
    int8_t *ring = f->ring[a];
    for (; i < n; i++) ring[i] = ring[i + 1];
}

static void put_between(Foam *f, int here, int a, int b, int new) {
    int i = find(f, here, a), j = find(f, here, b), n = f->len[here]++;
    int8_t *ring = f->ring[here];
    int at = i - j == 1 ? i : j - i == 1 ? j : n;
    for (int k = n; k > at; k--) ring[k] = ring[k - 1];
    ring[at] = new;
}

static void glass_moved(Foam *f) { for (int i = 0; i < f->len[GLASS]; i++) set_rate(f, f->ring[GLASS][i]); }

static Wall turn_wall(Foam *f, int a, int b) {
    int c, d, rim = f->len[GLASS];
    ends(f, a, b, &c, &d);
    drop(f, a, b); drop(f, b, a);
    put_between(f, c, a, b, d); put_between(f, d, a, b, c);
    int four[4] = {a, b, c, d};
    for (int i = 0; i < 4; i++) if (four[i] != GLASS) set_rate(f, four[i]);
    if (f->len[GLASS] != rim) glass_moved(f);
    return c < d ? (Wall){c, d} : (Wall){d, c};
}

static void pop(Foam *f, int b) {
    while (f->len[b] > 3) {
        int weakest = -1;
        for (int i = 0; i < f->len[b]; i++) {
            int c = f->ring[b][i];
            if (!can_turn(f, b, c)) continue;
            if (weakest < 0 || weakest == GLASS || (c != GLASS && (f->area[c] < f->area[weakest] || (f->area[c] == f->area[weakest] && c < weakest)))) weakest = c;
        }
        turn_wall(f, b, weakest);
    }
    int n = f->len[b], rim = 0;
    f->len[b] = 0;
    for (int i = 0; i < n; i++) {
        int c = f->ring[b][i];
        drop(f, c, b);
        if (c == GLASS) rim = 1; else set_rate(f, c);
    }
    f->area[b] = 0; f->rate[b] = 0;
    if (rim) glass_moved(f);
}

static void age(Foam *f, double time) {
    for (;;) {
        double when = time;
        int first = -1;
        for (int b = 0; b < N; b++) if (f->rate[b] < 0) {
            double t = f->area[b] / -f->rate[b];
            if (t < when || (t == when && first < 0)) { when = t; first = b; }
        }
        for (int b = 0; b < N; b++) {
            double x = f->area[b] + f->rate[b] * when;
            f->area[b] = x > 0 ? x : 0;
        }
        if (first < 0) return;
        time -= when;
        pop(f, first);
    }
}

static int is_fresh(const Foam *f, int a, int b) {
    for (int i = 0; i < FRESH; i++) if (f->fresh[i][0] == a && f->fresh[i][1] == b) return 1;
    return 0;
}

/* every wall that can be pinched now, in the order of Foam.walls() */
int walls(const Foam *f, Wall *out) {
    int n = 0;
    for (int a = 0; a < N; a++) for (int i = 0; i < f->len[a]; i++) {
        int b = f->ring[a][i];
        if (a < b && !is_fresh(f, a, b) && can_turn(f, a, b)) out[n++] = (Wall){a, b};
    }
    return n;
}

/* one turn; wall.a < 0: no pinch */
void play(Foam *f, Wall wall) {
    Wall new = {-1, -1};
    if (wall.a >= 0) new = turn_wall(f, wall.a, wall.b);
    f->fresh[f->oldest][0] = new.a; f->fresh[f->oldest][1] = new.b;
    f->oldest = (f->oldest + 1) % FRESH;
    age(f, 1.0);
    f->turn++;
}

double share(const Foam *f, int player) {
    double part = 0, whole = 0;
    for (int b = 0; b < N; b++) { whole += f->area[b]; if (f->colour[b] == player) part += f->area[b]; }
    return part / whole;
}

/* the act is finished: no turn left, or a player without a bubble */
int over(const Foam *f) {
    int left[2] = {0, 0};
    for (int b = 0; b < N; b++) if (f->len[b]) left[f->colour[b]]++;
    return f->turn == TURNS || !left[0] || !left[1];
}

/* the share at the end of the act if nobody pinched anything any more */
double forecast(const Foam *f, int player) {
    Foam future = *f;
    age(&future, TURNS - f->turn);
    return share(&future, player);
}

/* from flat arrays: ring is (N + 1) x N, `len` the lengths; fresh is up to FRESH pairs, oldest first */
void load(Foam *f, const int8_t *ring, const int8_t *len, const double *area, const int8_t *colour, const int8_t *fresh, int n_fresh, int turn) {
    memset(f, 0, sizeof *f);
    memcpy(f->ring, ring, sizeof f->ring);
    memcpy(f->len, len, sizeof f->len);
    memcpy(f->area, area, sizeof f->area);
    memcpy(f->colour, colour, sizeof f->colour);
    memset(f->fresh, -1, sizeof f->fresh);
    for (int i = 0; i < n_fresh; i++) { f->fresh[i][0] = fresh[2 * i]; f->fresh[i][1] = fresh[2 * i + 1]; }
    f->oldest = n_fresh % FRESH;
    f->turn = turn;
    for (int b = 0; b < N; b++) if (f->len[b]) set_rate(f, b);
}

/* one move ahead: the walls that can be pinched, and for each the player's forecast after it. Returns their number, 400 at most. */
int look(const Foam *f, int player, Wall *wall, double *after) {
    int n = walls(f, wall);
    for (int i = 0; i < n; i++) {
        Foam next = *f;
        play(&next, wall[i]);
        after[i] = forecast(&next, player);
    }
    return n;
}

int foam_size(void) { return sizeof(Foam); }
