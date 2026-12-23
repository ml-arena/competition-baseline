/* Icarus, one tick, fast. The same game as icarus.py to the last bit: the same double precision, the same operations in the same order.
   icarus_c.py compiles this file and gives it the constants of icarus.py (FLYERS, LIFT, ...), so there is no number to keep in step here.
   -ffp-contract=off matters: without it an ARM compiler fuses a * b + c into one rounding, and the last bit differs. */
#include <math.h>
#include <stdint.h>

/* One tick of `matches` independent matches. Every array holds FLYERS numbers per match, one match after the other, except
   tick (one per match) and flares (FLARES pairs per match: tick, how many burn). asked: the efforts as answered; paid: as flown.
   worth: what the light counts in this ascent. */
void step(int matches, double *height, double *speed, double *breath, int32_t *falling, double *light, int32_t *burns,
          int32_t *tick, const int32_t *flares, int worth, const double *asked, double *paid)
{
    for (int m = 0; m < matches; m++) {
        for (int i = 0; i < FLYERS; i++) {
            if (falling[i]) {                                   /* a burnt flyer falls, whatever it answers */
                falling[i]--;
                breath[i] = breath[i] + GAIN < FULL ? breath[i] + GAIN : FULL;
                height[i] = height[i] - BURN > 0 ? height[i] - BURN : 0;
                speed[i] = falling[i] ? -BURN : 0;
                paid[i] = 0;
                continue;
            }
            double can = sqrt((breath[i] + GAIN) / COST);       /* the effort the breath can pay */
            double effort = asked[i] > -1 ? asked[i] : -1;
            if (effort > 1) effort = 1;
            if (effort > can) effort = can;
            double beat = effort > 0 ? effort : 0, dive = effort < 0 ? effort : 0;
            double left = breath[i] + GAIN - COST * beat * beat;
            breath[i] = left < 0 ? 0 : left > FULL ? FULL : left;
            double wanted = LIFT * beat * (1 - height[i] / 100) + DIVE * dive - SINK;
            double change = wanted - speed[i];
            speed[i] += change > GRIP ? GRIP : change < -GRIP ? -GRIP : change;
            height[i] += speed[i];
            if (height[i] < 0) height[i] = speed[i] = 0;
            paid[i] = effort;
        }

        int burning = 0;                                        /* how many burn at this tick */
        tick[m]++;
        for (int f = 0; f < FLARES; f++)
            if (flares[2 * f] == tick[m]) burning = flares[2 * f + 1];

        for (int i = 0; i < FLYERS; i++) {
            int higher = 0, equals = 0, shared = 0;
            for (int j = 0; j < FLYERS; j++) {
                higher += height[j] > height[i];
                equals += height[j] == height[i];
            }
            for (int n = 0; n < equals; n++)                    /* equal heights share the light of their places */
                if (LIT - higher - n > 0) shared += LIT - higher - n;
            light[i] += (double)(worth * shared) / equals;
            if (higher < burning && height[i] > 0) {
                falling[i] = FALL;
                burns[i]++;
            }
        }
        height += FLYERS, speed += FLYERS, breath += FLYERS, falling += FLYERS, light += FLYERS, burns += FLYERS;
        flares += 2 * FLARES, asked += FLYERS, paid += FLYERS;
    }
}
