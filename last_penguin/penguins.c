/* Last Penguin: the ice of ML-Arena's "Last Penguin" challenge, in C, to train an agent on many storms at once or to look ahead.

   The rules are those of penguins.py, the file that referees the matches: the same operations in the same order, much faster.
   Compiled as below, it gives the same numbers as penguins.py to the last bit.

       cc -O3 -march=native -ffp-contract=off -fno-math-errno -fno-trapping-math -fopenmp -shared -fPIC -o storm.so penguins.c -lm

   Do not name it penguins.so: Python would import it in place of penguins.py. Without OpenMP (Apple's clang), leave -fopenmp
   out: the storms are then computed one after the other. To submit storm.so with an agent, compile it on Linux x86-64 without
   -march=native and without -fopenmp. Never add -ffast-math: the numbers would differ from the referee's.

   `storms` is always a block of n * storm_size() bytes that the caller allocates. From Python:

       ice = ctypes.CDLL("./storm.so")
       storms = np.zeros((n, ice.storm_size() // 8))                       # doubles: the block must be aligned on 8 bytes
       ice.storms_new(storms.ctypes.data_as(ctypes.c_void_p), n, ctypes.c_uint64(seed), None)

   A storm begins with x, y, vx, vy, heat, standing: 6 x 16 doubles by seat, not rounded, so storms[:, :96] reads them. A copy of
   the bytes is a copy of the storm: storms[:] = storms[0] gives n times the same one, to try n futures.

   To train:       storms_new, then again and again storms_observe, choose the actions, storms_step; when `over` says that a
                   storm has ended, storms_places, and storms_new with `over` starts new ones in their place.
   To look ahead:  storm_load puts the state an agent receives in a storm; copy it, and storms_step.
   storms_new draws its storms like penguins.py, but not the same ones for the same seed. */
#include <math.h>
#include <stdint.h>
#include <string.h>

/* The constants of penguins.py, under the same names. */
#define PENGUINS 16
#define DT 0.1
#define STEPS 5
#define RING 6.0
#define JITTER 0.1
#define START 45.0
#define HOTTEST 100.0
#define LAST 1000
#define SPEED 1.2
#define SLOWEST 0.4
#define SLEEPY 40.0
#define WEAKEST 0.3
#define PASSES 4
#define PUSH 0.32
#define TURN 100
#define TURN_MIN 80.0
#define TURN_MAX 150.0
#define FORECAST 2
#define SIDE 3.5
#define LENGTH 10.0
#define BEHIND 0.15
#define SHELTER 5.0
#define COLD 2.0
#define COLDER 0.01
#define WARMTH 0.15
#define NEAR 1.35
#define MOST 3
#define EFFORT 0.3
#define WINDS (LAST / TURN + 1 + FORECAST)
#define PI 3.141592653589793

#define SEEN 89     /* numbers of a state: time, wind 2, turns 2 x 3, me 5, others 15 x 5, in the order of the state's table */

typedef struct {
    double x[PENGUINS], y[PENGUINS], vx[PENGUINS], vy[PENGUINS], heat[PENGUINS], standing[PENGUINS];
    double survival[PENGUINS];
    double wind[WINDS][2];
    int32_t steps, left;                            /* the 0.1 s played, the penguins still standing */
    int8_t order[PENGUINS][PENGUINS - 1];           /* what each seat sees as others[0], others[1], ... */
} Storm;

int storm_size(void) { return (int)sizeof(Storm); }

static inline double larger(double a, double b) { return a > b ? a : b; }
static inline double smaller(double a, double b) { return a < b ? a : b; }
static int is_over(const Storm *s) { return s->steps >= LAST || s->left <= 1; }

/* ---- The rules ---- */

/* 0.1 s. The penguins still standing are packed in small arrays first: those that are out change nothing. */
static void physics(Storm *s, const double *action_x, const double *action_y) {
    int seat[PENGUINS], n = 0;
    double x[PENGUINS], y[PENGUINS], ax[PENGUINS], ay[PENGUINS], force[PENGUINS], push[PENGUINS][PENGUINS];
    double bodies[PENGUINS] = {0}, near[PENGUINS] = {0}, loss[PENGUINS];
    for (int i = 0; i < PENGUINS; i++) if (s->standing[i] > 0) seat[n++] = i;
    for (int i = 0; i < n; i++) {
        int k = seat[i];
        ax[i] = action_x[k]; ay[i] = action_y[k];
        force[i] = smaller(1.0, 1.0 - (1.0 - WEAKEST) * (s->heat[k] - SLEEPY) / (HOTTEST - SLEEPY));
        double walk = SPEED * (SLOWEST + (1.0 - SLOWEST) * force[i]) * DT;
        x[i] = s->x[k] + walk * ax[i];
        y[i] = s->y[k] + walk * ay[i];
    }
    for (int j = 0; j < n; j++)
        for (int i = 0; i < n; i++) push[j][i] = PUSH * force[j] / (force[j] + force[i]);
    for (int pass = 0; pass < PASSES; pass++) {
        double mx[PENGUINS] = {0}, my[PENGUINS] = {0};
        for (int j = 0; j < n; j++) {
            double xj = x[j], yj = y[j];
            for (int i = 0; i < n; i++) {
                double dx = x[i] - xj, dy = y[i] - yj;
                double d = sqrt(dx * dx + dy * dy + 1e-6);
                double k = larger(0.0, 1.0 - d) * push[j][i] / d;
                mx[i] += k * dx;
                my[i] += k * dy;
            }
        }
        for (int i = 0; i < n; i++) { x[i] += mx[i]; y[i] += my[i]; }
    }

    const double *wind = s->wind[s->steps / TURN];
    double wx = wind[0], wy = wind[1];
    for (int j = 0; j < n; j++) {
        double xj = x[j], yj = y[j];
        for (int i = 0; i < n; i++) {
            double dx = x[i] - xj, dy = y[i] - yj;
            double along = dx * wx + dy * wy, side = dx * wy - dy * wx;
            double across = larger(0.0, 1.0 - side * side / (SIDE * SIDE));
            bodies[i] += across * across * larger(0.0, 1.0 - along / LENGTH) * (along > BEHIND ? 1.0 : 0.0);
            near[i] += dx * dx + dy * dy < NEAR * NEAR ? 1.0 : 0.0;
        }
    }
    double cold = COLD + COLDER * (s->steps * DT);
    s->steps++;
    double now = s->steps * DT;
    for (int i = 0; i < n; i++) {
        int k = seat[i];
        double shelter = bodies[i] / SHELTER;
        shelter = shelter * shelter;
        loss[i] = cold * (1.0 / (1.0 + shelter * shelter)) - WARMTH * smaller(near[i] - 1.0, MOST) + EFFORT * (ax[i] * ax[i] + ay[i] * ay[i]);
        s->vx[k] = (x[i] - s->x[k]) / DT;
        s->vy[k] = (y[i] - s->y[k]) / DT;
        s->x[k] = x[i];
        s->y[k] = y[i];
        s->heat[k] = smaller(HOTTEST, s->heat[k] - loss[i] * DT);
        s->survival[k] = now;
        if (s->heat[k] <= 0) {
            s->standing[k] = s->heat[k] = s->vx[k] = s->vy[k] = 0.0;
            s->survival[k] = now - loss[i] / 1000;      /* who loses heat the fastest leaves first */
            s->left--;
        }
    }
}

/* One decision, 0.5 s: 16 x [x, y]. A storm that is over does not move. Returns 1 when the storm is over. */
int storm_step(Storm *s, const double *actions) {
    double ax[PENGUINS], ay[PENGUINS];
    for (int i = 0; i < PENGUINS; i++) {
        ax[i] = actions[2 * i]; ay[i] = actions[2 * i + 1];
        double largest = larger(1.0, larger(fabs(ax[i]), fabs(ay[i])));
        ax[i] /= largest; ay[i] /= largest;
        double length = larger(1.0, sqrt(ax[i] * ax[i] + ay[i] * ay[i]));
        ax[i] /= length; ay[i] /= length;
    }
    for (int k = 0; k < STEPS && !is_over(s); k++) physics(s, ax, ay);
    return is_over(s);
}

static double rounded(double v, double unit) { return rint(v * unit) / unit + 0.0; }

static void write_state(const Storm *s, int seat, float *out) {
    int k = s->steps / TURN;
    *out++ = (float)rounded(s->steps * DT, 10);
    for (int turn = 0; turn <= FORECAST; turn++) {
        int n = k + turn < WINDS ? k + turn : WINDS - 1;
        if (turn) *out++ = (float)rounded(((k + turn) * TURN - s->steps) * DT, 10);
        *out++ = (float)rounded(s->wind[n][0], 1e4);
        *out++ = (float)rounded(s->wind[n][1], 1e4);
    }
    for (int line = 0; line < PENGUINS; line++) {
        int i = line ? s->order[seat][line - 1] : seat;
        *out++ = (float)rounded(s->x[i], 100);
        *out++ = (float)rounded(s->y[i], 100);
        *out++ = (float)rounded(s->vx[i], 100);
        *out++ = (float)rounded(s->vy[i], 100);
        *out++ = s->standing[i] > 0 ? (float)rounded(larger(s->heat[i], 0.01), 100) : 0.0f;     /* 0 means out, and nothing else */
    }
}

/* The storm of a state, the 89 numbers of an agent's `state` in the order of its table: whoever sees it is seat 0, line k of
   `others` is seat k + 1. `later`: n_later directions [dx, dy], the wind after the last turn of the state, one every 10 s; past
   them (or with 0 of them) the last wind goes on. */
void storm_load(Storm *s, const double *state, const double *later, int n_later) {
    memset(s, 0, sizeof *s);
    s->steps = (int32_t)rint(state[0] / DT);
    int now = s->steps / TURN;
    for (int k = 0; k < WINDS; k++) {
        int past = k - now - FORECAST - 1;                      /* 0 for the first turn that the state does not give */
        const double *from = k <= now ? state + 1 : past < 0 ? state + 4 + 3 * (k - now - 1) : past < n_later ? later + 2 * past : s->wind[k - 1];
        s->wind[k][0] = from[0]; s->wind[k][1] = from[1];
    }
    for (int i = 0; i < PENGUINS; i++) {
        const double *line = state + 9 + 5 * i;
        s->x[i] = line[0]; s->y[i] = line[1]; s->vx[i] = line[2]; s->vy[i] = line[3]; s->heat[i] = line[4];
        s->standing[i] = line[4] > 0;
        s->left += line[4] > 0;
        s->survival[i] = line[4] > 0 ? s->steps * DT : 0.0;
        for (int k = 0; k < PENGUINS - 1; k++) s->order[i][k] = (int8_t)(k + (k >= i));
    }
}

/* ---- Many storms at once, for training ---- shared between the processor's cores when compiled with -fopenmp. */

static uint64_t draw(uint64_t *r) {
    uint64_t z = (*r += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static double uniform(uint64_t *r) { return (double)(draw(r) >> 11) / 9007199254740992.0; }
static double normal(uint64_t *r) { double u = 1.0 - uniform(r); return sqrt(-2 * log(u)) * cos(2 * PI * uniform(r)); }
static void shuffle(uint64_t *r, int8_t *v, int n) {
    for (int i = n - 1; i > 0; i--) { int j = (int)(draw(r) % (uint64_t)(i + 1)); int8_t t = v[i]; v[i] = v[j]; v[j] = t; }
}

/* New storms, drawn from `seed` and their number in the block. With `over` not NULL, only where over[i] is not 0: give another
   seed each time. */
void storms_new(Storm *storms, int n, uint64_t seed, const int8_t *over) {
    #pragma omp parallel for schedule(static)
    for (int q = 0; q < n; q++) {
        if (over && !over[q]) continue;
        Storm *s = &storms[q];
        uint64_t r = seed ^ ((uint64_t)(q + 1) * 0xD1342543DE82EF95ULL);
        r = draw(&r);
        memset(s, 0, sizeof *s);
        double first = 2 * PI * uniform(&r), angle = first;
        for (int k = 0; k < WINDS; k++) {
            s->wind[k][0] = cos(angle); s->wind[k][1] = sin(angle);
            double turn = (TURN_MIN + (TURN_MAX - TURN_MIN) * uniform(&r)) * PI / 180;
            angle += draw(&r) >> 63 ? turn : -turn;
        }
        int8_t slot[PENGUINS];
        for (int i = 0; i < PENGUINS; i++) slot[i] = (int8_t)i;
        shuffle(&r, slot, PENGUINS);
        s->left = PENGUINS;
        for (int i = 0; i < PENGUINS; i++) {
            double a = first + (slot[i] + 0.5) * 2 * PI / PENGUINS;
            s->x[i] = RING * cos(a) + JITTER * normal(&r);
            s->y[i] = RING * sin(a) + JITTER * normal(&r);
            s->heat[i] = START;
            s->standing[i] = 1;
            for (int k = 0; k < PENGUINS - 1; k++) s->order[i][k] = (int8_t)(k + (k >= i));
            shuffle(&r, s->order[i], PENGUINS - 1);
        }
    }
}

/* What the 16 seats of every storm see: n x 16 x 89 floats, the numbers of the `state` an agent receives, in the same order. */
void storms_observe(const Storm *storms, int n, float *seen) {
    #pragma omp parallel for schedule(static)
    for (int q = 0; q < n; q++)
        for (int seat = 0; seat < PENGUINS; seat++) write_state(&storms[q], seat, seen + (size_t)SEEN * (PENGUINS * (size_t)q + seat));
}

/* One decision in every storm. actions: n x 16 x [x, y], those of the penguins that are out are not used; over[i] = 1 when
   storm i has ended: it does not move any more. */
void storms_step(Storm *storms, int n, const float *actions, int8_t *over) {
    #pragma omp parallel for schedule(dynamic, 16)
    for (int q = 0; q < n; q++) {
        double a[2 * PENGUINS];
        for (int k = 0; k < 2 * PENGUINS; k++) a[k] = actions[2 * PENGUINS * (size_t)q + k];
        over[q] = (int8_t)storm_step(&storms[q], a);
    }
}

/* The places, 1 to 16, and the survival times in seconds, n x 16 of each. Before the end of a storm, as if it stopped now. */
void storms_places(const Storm *storms, int n, int8_t *places, float *survival) {
    for (int q = 0; q < n; q++) {
        const Storm *s = &storms[q];
        double key[PENGUINS];
        for (int i = 0; i < PENGUINS; i++) key[i] = s->standing[i] > 0 ? 1000.0 + s->heat[i] : s->survival[i];
        for (int i = 0; i < PENGUINS; i++) {
            int place = 1;
            for (int j = 0; j < PENGUINS; j++) place += key[j] > key[i];
            places[PENGUINS * q + i] = (int8_t)place;
            survival[PENGUINS * q + i] = (float)s->survival[i];
        }
    }
}
