//! The light on the ground: where the sun is, hour by hour, and what the
//! crowns take of it on each square.

use alloc::vec::Vec;

use crate::plot::{Crown, CELLS, DEEP, SIDE, WIDE};
use crate::sky::{Day, ONE};
use crate::year::Year;

/// The sine and cosine of the reference latitude, 52.4 degrees, in Q15.
const LATITUDE: (i64, i64) = (25962, 19993);
/// The sine of the earth's tilt, in Q15.
const TILT: i64 = 13035;
const Q: i64 = 32768;

/// The largest whole number whose square is not over `n`.
pub fn root(n: i64) -> i64 {
    if n <= 0 {
        return 0;
    }
    let mut guess = 1i64 << ((64 - n.leading_zeros()).div_ceil(2));
    loop {
        let next = (guess + n / guess) / 2;
        if next >= guess {
            return guess;
        }
        guess = next;
    }
}

/// Where the sun is: its height's sine, then its way over the ground towards the equator and towards the evening, in Q15.
pub fn sun(place: i64, minute: i64, sine: &[i64]) -> (i64, i64, i64) {
    let wave = |turn: i64| sine[(turn & 1023) as usize];
    let down = TILT * wave((place - 80) * 1024 / 365) / Q;
    let flat = root(Q * Q - down * down);
    let hour = (minute - 720) * 1024 / 1440;
    let (across, along) = (wave(hour), wave(hour + 256));
    let up = (LATITUDE.0 * down + LATITUDE.1 * (flat * along / Q)) / Q;
    let equator = (LATITUDE.0 * (flat * along / Q) - LATITUDE.1 * down) / Q;
    (up, equator, flat * across / Q)
}

/// The share of the sun's own light that reaches each square at one moment, Q16: the shadow of each third of a crown is a
/// disc on the ground, away from the sun.
pub fn through(crowns: &[Crown], year: &Year, place: i64, sun: (i64, i64, i64), evening: i64) -> Vec<i64> {
    let (up, equator, west) = sun;
    if up < Q / 40 {
        return alloc::vec![0; CELLS];
    }
    let mut left = alloc::vec![ONE; CELLS];
    let mut met = alloc::vec![0i64; CELLS];
    let middle = |n: usize| n as i64 * SIDE + SIDE / 2;
    let span = |from: i64, to: i64, most: usize| (from / SIDE).clamp(0, most as i64) as usize..(to / SIDE + 1).clamp(0, most as i64) as usize;
    for crown in crowns {
        let mut touched = (DEEP, 0);
        for third in 0..3 {
            let height = crown.base + (crown.top - crown.base) * (2 * third + 1) / 6;
            let (cx, cy) = (crown.x - evening * west * height / up, crown.y + equator * height / up);
            for y in span(cy - crown.radius, cy + crown.radius, DEEP) {
                for x in span(cx - crown.radius, cx + crown.radius, WIDE) {
                    let (dx, dy) = (middle(x) - cx, middle(y) - cy);
                    if dx * dx + dy * dy < crown.radius * crown.radius {
                        met[y * WIDE + x] += 1;
                        touched = (touched.0.min(y), touched.1.max(y + 1));
                    }
                }
            }
        }
        // A crown in full leaf keeps nearly nine tenths; bare, its wood keeps a quarter.
        let keeps = 16384 + (56000 - 16384) * year.leaf(crown.leaf, place) / 256;
        for cell in touched.0.min(touched.1) * WIDE..touched.1 * WIDE {
            if met[cell] > 0 {
                left[cell] = left[cell] * (ONE - keeps * met[cell] / 3) >> 16;
                met[cell] = 0;
            }
        }
    }
    left
}

/// A day's light on each square against that of open ground under the same sky, Q16, and each hour's share of the day's.
pub fn day(crowns: &[Crown], year: &Year, now: &Day, place: i64, south: bool, sine: &[i64]) -> (Vec<i64>, [i64; 24]) {
    // Facing the equator, the evening lies on the right in one half of the world and on the left in the other.
    let evening = if south { 1 } else { -1 };
    let suns: Vec<(usize, (i64, i64, i64))> =
        (0..24).map(|hour| (hour, sun(place, hour as i64 * 60 + 30, sine))).filter(|(_, sun)| sun.0 > Q / 40).collect();
    let whole: i64 = suns.iter().map(|(_, sun)| sun.0).sum::<i64>().max(1);
    let mut hours = [0; 24];
    for (hour, sun) in &suns {
        hours[*hour] = sun.0 * ONE / whole;
    }
    // By an overcast day the light comes from the whole sky; by a clear one, three quarters of it from the sun.
    let direct = now.sun * 49152 / now.daylight.max(1);
    let zenith = (Q, 0, 0);
    let mut beams = alloc::vec![0i64; CELLS];
    for (_, sun) in &suns {
        for (beam, share) in beams.iter_mut().zip(through(crowns, year, place, *sun, evening)) {
            *beam += sun.0 * share;
        }
    }
    let skies = through(crowns, year, place, zenith, evening);
    let share = beams.iter().zip(skies).map(|(beam, sky)| (direct * (beam / whole) + (ONE - direct) * (sky / 2 + ONE / 2)) >> 16).collect();
    (share, hours)
}
