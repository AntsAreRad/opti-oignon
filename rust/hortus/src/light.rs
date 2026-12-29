//! The light on the ground: where the sun is, hour by hour, and what the
//! crowns take of it on each square.

use alloc::vec::Vec;

use crate::plot::{Plot, CELLS, SIDE, WIDE};
use crate::sky::{Day, ONE};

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

/// The share of the sun's own light that reaches a square at one moment, Q16.
pub fn through(plot: &Plot, cell: usize, place: i64, sun: (i64, i64, i64), evening: i64) -> i64 {
    let (up, equator, west) = sun;
    if up < Q / 40 {
        return 0;
    }
    let (x, y) = ((cell % WIDE) as i64 * SIDE + SIDE / 2, (cell / WIDE) as i64 * SIDE + SIDE / 2);
    let mut left = ONE;
    for crown in &plot.crowns {
        let mut met = 0;
        for third in 0..3 {
            let height = crown.base + (crown.top - crown.base) * (2 * third + 1) / 6;
            let (px, py) = (x + evening * west * height / up, y - equator * height / up);
            let (dx, dy) = (px - crown.x, py - crown.y);
            met += i64::from(dx * dx + dy * dy < crown.radius * crown.radius);
        }
        if met > 0 {
            // A crown in full leaf keeps nearly nine tenths; bare, its wood keeps a quarter.
            let keeps = 16384 + (56000 - 16384) * crown.leaf.out(place) / 256;
            left = left * (ONE - keeps * met / 3) >> 16;
        }
    }
    left
}

/// A day's light on each square against that of open ground under the same sky, Q16, and each hour's share of the day's.
pub fn day(plot: &Plot, now: &Day, place: i64, south: bool, sine: &[i64]) -> (Vec<i64>, [i64; 24]) {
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
    let share = (0..CELLS)
        .map(|cell| {
            let beam: i64 = suns.iter().map(|(_, sun)| sun.0 * through(plot, cell, place, *sun, evening)).sum::<i64>() / whole;
            let sky = through(plot, cell, place, zenith, evening) / 2 + ONE / 2;
            (direct * beam + (ONE - direct) * sky) >> 16
        })
        .collect();
    (share, hours)
}
