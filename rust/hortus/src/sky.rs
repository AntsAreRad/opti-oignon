//! The garden's sky, the twin of `opti_oignon/hortus/sky.py`: the weather of
//! a day and the moon, pure functions of the sky's seed and the date.
//!
//! A day's weather is drawn from noise addressed by the sky, the variable and
//! the day; what one day keeps of the days before is a fixed sum over the last
//! fifteen, and of its month a noise that turns slowly. So any day can be asked
//! alone, in any order. The numbers come from `tables/sky_v1.json`, thirty years
//! of real days turned into integers. Temperatures are tenths of a degree, rain
//! tenths of a millimetre, cloud tenths of an eighth of the sky, wind tenths of a
//! metre a second, shares Q16, one standard deviation 4096.

use alloc::vec::Vec;

use allium::civil;
use allium::laws;
use allium::ocj::{self, Value};
use allium::rng;

pub const DOMAIN: &str = "world.sky";
const SHOWER_DOMAIN: &str = "world.sky.shower";
pub const ONE: i64 = 1 << 16;
const MEMORY: i64 = 15;
const NODES: i64 = 17;
const STEP: i64 = 1638;
const FIRST_NODE: i64 = -13107;
pub const QUARTERS: usize = 96;
pub const SNOW_MEMORY: i64 = 90;
pub const MELT: i64 = 25;
pub const SNOW_SEEN: i64 = 8;
const MONTH: i64 = 32;
/// The local day numbers a sky answers for: 1970 to 2199.
pub const DAYS_END: i64 = 84006;
pub const RAIN: i64 = 0;
pub const SLEET: i64 = 1;
pub const SNOW: i64 = 2;
const WET: usize = 5;
const ODDS: usize = 6;
const SHOWERS: usize = 7;
const SLOW_WET: usize = 8;
const SLOW_TEMP: usize = 9;
const KEYS: usize = 10;

static TABLE: &str = include_str!("../../../opti_oignon/hortus/tables/sky_v1.json");

/// The weather of one local day.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Day {
    pub day: i64,
    pub wet: bool,
    pub rain: i64,
    pub form: i64,
    pub thunder: bool,
    pub hail: bool,
    pub cloud: i64,
    pub mean: i64,
    pub low: i64,
    pub high: i64,
    pub wind: i64,
    pub sun: i64,
    pub daylight: i64,
    pub power: i64,
    pub dew: bool,
    pub rime: bool,
    pub fog: bool,
    pub falling: bool,
}

impl Day {
    /// The day as the reference lists its fields.
    pub fn row(&self) -> [i64; 18] {
        [
            self.day, i64::from(self.wet), self.rain, self.form, i64::from(self.thunder), i64::from(self.hail), self.cloud,
            self.mean, self.low, self.high, self.wind, self.sun, self.daylight, self.power, i64::from(self.dew),
            i64::from(self.rime), i64::from(self.fog), i64::from(self.falling),
        ]
    }
}

/// The table, read out of its file once per sky.
struct Table {
    normal: Vec<i64>,
    memory: [Vec<i64>; 6],
    links: Vec<Vec<Vec<Vec<i64>>>>,
    wet: Vec<i64>,
    climate: Vec<i64>,
    quantiles: [Vec<Vec<Vec<i64>>>; 5],
    slow: [[i64; 2]; 2],
    below_mean: i64,
    sun: Vec<i64>,
    sun_month: Vec<i64>,
    thunder: Vec<Vec<i64>>,
    thunder_month: Vec<i64>,
    hail: i64,
    dew: Vec<Vec<i64>>,
    rime: Vec<Vec<i64>>,
    fog: Vec<Vec<i64>>,
    fog_month: Vec<i64>,
    snow: Vec<i64>,
    count: Vec<Vec<Vec<i64>>>,
    hours: Vec<Vec<Vec<i64>>>,
    start: Vec<Vec<i64>>,
    daylight: Vec<i64>,
    power: Vec<i64>,
    sine: Vec<i64>,
}

fn number(value: Option<&Value>) -> Option<i64> {
    match value {
        Some(Value::Int(n)) => Some(*n),
        _ => None,
    }
}

fn list<T>(value: Option<&Value>, read: impl Fn(Option<&Value>) -> Option<T>) -> Option<Vec<T>> {
    match value {
        Some(Value::Arr(items)) => items.iter().map(|item| read(Some(item))).collect(),
        _ => None,
    }
}

pub(crate) fn row(value: Option<&Value>) -> Option<Vec<i64>> {
    list(value, number)
}

fn grid(value: Option<&Value>) -> Option<Vec<Vec<i64>>> {
    list(value, row)
}

fn block(value: Option<&Value>) -> Option<Vec<Vec<Vec<i64>>>> {
    list(value, grid)
}

/// The frozen sine table every engine reads: 1024 entries of Q15, one turn.
pub fn waves() -> Option<Vec<i64>> {
    let entries: Vec<i64> = laws::sine().ok()?.into_iter().map(|n| n as i64).collect();
    (entries.len() == 1024).then_some(entries)
}

impl Table {
    fn read() -> Option<Table> {
        let file = ocj::parse(TABLE.as_bytes(), true).ok()?;
        let memory = file.get("memory")?;
        let quantiles = file.get("quantiles")?;
        let showers = file.get("showers")?;
        let slow = |name: &str| -> Option<[i64; 2]> {
            let pair = row(file.get("slow")?.get(name))?;
            Some([*pair.first()?, *pair.get(1)?])
        };
        Some(Table {
            normal: row(file.get("normal"))?,
            memory: [
                row(memory.get("cloud"))?, row(memory.get("temp"))?, row(memory.get("swing"))?, row(memory.get("wind"))?,
                row(memory.get("rain"))?, row(memory.get("wet"))?,
            ],
            links: list(file.get("links"), block)?,
            wet: row(file.get("wet"))?,
            climate: row(file.get("climate"))?,
            quantiles: [
                block(quantiles.get("cloud"))?, block(quantiles.get("temp"))?, block(quantiles.get("swing"))?,
                block(quantiles.get("wind"))?, block(quantiles.get("rain"))?,
            ],
            slow: [slow("wet")?, slow("temp")?],
            below_mean: number(file.get("below_mean"))?,
            sun: row(file.get("sun"))?,
            sun_month: row(file.get("sun_month"))?,
            thunder: grid(file.get("thunder"))?,
            thunder_month: row(file.get("thunder_month"))?,
            hail: number(file.get("hail"))?,
            dew: grid(file.get("dew"))?,
            rime: grid(file.get("rime"))?,
            fog: grid(file.get("fog"))?,
            fog_month: row(file.get("fog_month"))?,
            snow: row(file.get("snow"))?,
            count: block(showers.get("count"))?,
            hours: block(showers.get("hours"))?,
            start: grid(showers.get("start"))?,
            daylight: row(file.get("daylight"))?,
            power: row(file.get("power"))?,
            sine: waves()?,
        })
    }
}

fn lerp(a: i64, b: i64, share: i64) -> i64 {
    a + (((b - a) * share) >> 16)
}

fn at_least(value: i64, steps: [i64; 3]) -> usize {
    steps.iter().filter(|step| value >= **step).count()
}

/// One sky: its keys, its half of the world, and its table.
pub struct Sky {
    table: Table,
    pub south: bool,
    keys: [u64; KEYS],
}

struct Date {
    month: usize,
    beside: usize,
    share: i64,
    place: usize,
}

impl Sky {
    /// The sky of a seed and an identity; `None` when the embedded table is not one.
    pub fn new(seed: &[u8; 32], identity: &[u8; 16], south: bool) -> Option<Sky> {
        let word = |bytes: &[u8]| bytes.iter().fold(0u64, |held, byte| (held << 8) | u64::from(*byte));
        let (hi, lo) = (word(&identity[..8]), word(&identity[8..]));
        let mut keys = [0u64; KEYS];
        for (at, key) in keys.iter_mut().enumerate() {
            *key = word(&rng::key(seed, DOMAIN, &[hi, lo, at as u64])[..8]);
        }
        Some(Sky { table: Table::read()?, south, keys })
    }

    fn deviate(&self, channel: usize, day: i64) -> i64 {
        let drawn = (rng::noise(self.keys[channel], (day + MEMORY) as u64) >> 48) as i64;
        let at = (drawn >> 8) as usize;
        lerp(self.table.normal[at], self.table.normal[at + 1], (drawn & 255) << 8)
    }

    fn chance(&self, day: i64, what: i64) -> i64 {
        (rng::noise(self.keys[ODDS], (day * 8 + what) as u64) >> 48) as i64
    }

    fn with_month(&self, deviate: i64, day: i64, slow: [i64; 2], channel: usize) -> i64 {
        let (node, rest) = (day / MONTH, (day % MONTH) * ONE / MONTH);
        let drift = lerp(self.deviate(channel, node), self.deviate(channel, node + 1), rest);
        (deviate * slow[0] + drift * slow[1]) >> 16
    }

    fn date(&self, day: i64) -> Option<Date> {
        let (_, month, dom) = civil::civil_from_days(day + if self.south { 183 } else { 0 })?;
        let away = dom - 16;
        let place = civil::days_from_civil(2000, month, dom)? - 10957;
        let month = month - 1;
        let beside = (month + if away >= 0 { 1 } else { 11 }) % 12;
        Some(Date { month: month as usize, beside: beside as usize, share: away.abs() * ONE / 31, place: place as usize })
    }

    /// The place of `day` in the year, 0 to 365, as the seasons go in the northern half.
    pub fn place(&self, day: i64) -> Option<i64> {
        self.date(day).map(|date| date.place as i64)
    }

    /// Whether any rain or snow falls on `day`.
    pub fn wet(&self, day: i64) -> Option<bool> {
        let date = self.date(day)?;
        let hidden = (0..).zip(&self.table.memory[WET]).map(|(at, weight)| weight * self.deviate(WET, day - at)).sum::<i64>() >> 16;
        let level = lerp(self.table.wet[date.month], self.table.wet[date.beside], date.share);
        Some(self.with_month(hidden, day, self.table.slow[0], SLOW_WET) > level)
    }

    fn hidden(&self, day: i64, wet: bool, variable: usize, season: usize) -> i64 {
        let links = &self.table.links[season][usize::from(wet)][variable];
        let mut total = 0;
        for (at, weight) in (0..).zip(&self.table.memory[variable]) {
            if *weight != 0 {
                let shared: i64 = links.iter().enumerate().filter(|(_, link)| **link != 0)
                    .map(|(other, link)| link * self.deviate(other, day - at)).sum();
                total += weight * (shared >> 16);
            }
        }
        total >> 16
    }

    fn value(&self, variable: usize, date: &Date, kind: usize, deviate: i64) -> i64 {
        let at = (deviate - FIRST_NODE).clamp(0, (NODES - 1) * STEP - 1);
        let (node, rest) = ((at / STEP) as usize, (at % STEP) * ONE / STEP);
        let read = |month: usize| {
            let nodes = &self.table.quantiles[variable][month][kind];
            lerp(nodes[node] * 256, nodes[node + 1] * 256, rest)
        };
        (lerp(read(date.month), read(date.beside), date.share) + 128) >> 8
    }

    /// The weather of local day `day` (days since 1970-01-01); `None` outside 1970 to 2199.
    pub fn day(&self, day: i64) -> Option<Day> {
        if !(0..DAYS_END).contains(&day) {
            return None;
        }
        let table = &self.table;
        let date = self.date(day)?;
        let season = (date.month + 1) / 3 % 4;
        let wet = self.wet(day)?;
        let kind = usize::from(wet);
        let cloud = self.value(0, &date, kind, self.hidden(day, wet, 0, season)).clamp(0, 80);
        let warm = self.with_month(self.hidden(day, wet, 1, season), day, table.slow[1], SLOW_TEMP);
        let mean = table.climate[date.place] + self.value(1, &date, kind, warm);
        let swing = self.value(2, &date, kind, self.hidden(day, wet, 2, season)).max(3);
        let wind = self.value(3, &date, kind, self.hidden(day, wet, 3, season)).max(3);
        let rain = if wet { self.value(4, &date, 0, self.hidden(day, wet, 4, season)).max(1) } else { 0 };
        let low = mean - ((swing * table.below_mean) >> 16);
        let high = low + swing;
        let heat = high.div_euclid(40).clamp(0, 8) as usize;
        let size = at_least(rain, [1, 20, 80]);
        let thunder = self.chance(day, 0) < (table.thunder[heat][size] * table.thunder_month[date.month]) >> 12;
        let hail = thunder && wet && self.chance(day, 1) < table.hail;
        let (veil, air) = (at_least(cloud, [20, 45, 68]), at_least(wind, [25, 40, 55]));
        let dawn = self.chance(day, 2);
        let daylight = table.daylight[date.place];
        let (eighth, part) = ((cloud / 10) as usize, (cloud % 10) * ONE / 10);
        let lit = if eighth == 8 { table.sun[eighth] } else { lerp(table.sun[eighth], table.sun[eighth + 1], part) };
        let lit = ((lit * table.sun_month[date.month]) >> 12).min(ONE);
        let rime = low < 20 && dawn < table.rime[veil][air];
        Some(Day {
            day,
            wet,
            rain,
            form: if wet { self.form(day, mean) } else { RAIN },
            thunder,
            hail,
            cloud,
            mean,
            low,
            high,
            wind,
            sun: (daylight * lit) >> 16,
            daylight,
            power: table.power[date.place],
            dew: low > 0 && !rime && dawn < table.dew[veil][air],
            rime,
            fog: self.chance(day, 3) < (table.fog[veil][air] * table.fog_month[date.month]) >> 12,
            falling: !wet && self.wet(day + 1)?,
        })
    }

    fn form(&self, day: i64, mean: i64) -> i64 {
        let last = self.table.snow.len() as i64 - 1;
        let share = self.table.snow[(mean.div_euclid(10) + 6).clamp(0, last) as usize];
        let drawn = self.chance(day, 4);
        if drawn < (share * share) >> 16 {
            SNOW
        } else if drawn < share {
            SLEET
        } else {
            RAIN
        }
    }

    /// The snow on the ground at the end of `day`, in tenths of a millimetre of water.
    pub fn lying(&self, day: i64) -> Option<i64> {
        let mut depth = 0;
        for one in (day - SNOW_MEMORY).max(0)..=day {
            depth = snow_after(depth, &self.day(one)?);
        }
        Some(depth)
    }

    /// The rain of each quarter of an hour of a day: 96 numbers whose sum is the day's rain.
    pub fn showers(&self, now: &Day) -> [i64; QUARTERS] {
        let mut fallen = [0; QUARTERS];
        if now.rain == 0 {
            return fallen;
        }
        let table = &self.table;
        let kind = usize::from(now.thunder);
        let size = at_least(now.rain, [10, 40, 120]);
        let word = self.keys[SHOWERS].to_be_bytes();
        let mut seed = [0u8; 32];
        for (at, byte) in seed.iter_mut().enumerate() {
            *byte = word[at % 8];
        }
        let mut stream = rng::Stream::new(&rng::key(&seed, SHOWER_DOMAIN, &[now.day as u64]), DOMAIN, 0);
        let pick = |cumulated: &[i64], drawn: u64| cumulated.iter().position(|share| (drawn as i64) < *share).unwrap_or(0) as i64;
        let mut weights = [0i64; QUARTERS];
        for _ in 0..=pick(&table.count[kind][size], stream.unit()) {
            let long = (4 * (1 + pick(&table.hours[kind][size], stream.unit())) - stream.below(4) as i64).max(1);
            let first = 4 * pick(&table.start[kind], stream.unit()) + stream.below(4) as i64;
            for at in first..(first + long).min(QUARTERS as i64) {
                let middle = (at - first).min(first + long - 1 - at) + 1;
                weights[at as usize] += middle * (64 + stream.below(192) as i64);
            }
        }
        split(now.rain, &weights, &mut fallen);
        fallen
    }

    /// The minutes of the sun's rise and set, on a clock whose noon is the sun's.
    pub fn sun_up(now: &Day) -> (i64, i64) {
        let rise = 720 - now.daylight / 2;
        (rise, rise + now.daylight)
    }

    /// The air's temperature at a minute of `now`, between the days around it.
    pub fn warmth(&self, now: &Day, minute: i64, before: &Day, after: &Day) -> i64 {
        let (rise, set) = Sky::sun_up(now);
        let top = 870.min(set - 30);
        let sine = &self.table.sine;
        if (rise..=top).contains(&minute) {
            return now.low + (((now.high - now.low) * sine[((minute - rise) * 256 / (top - rise)) as usize]) >> 15);
        }
        let (start, end, warm, cold) = if minute > top {
            (top, 1440 + Sky::sun_up(after).0, now.high, after.low)
        } else {
            (870.min(Sky::sun_up(before).1 - 30) - 1440, rise, before.high, now.low)
        };
        warm - (((warm - cold) * sine[((minute - start) * 256 / (end - start)) as usize]) >> 15)
    }
}

/// The snow lying after a day, from what lay before it.
pub fn snow_after(depth: i64, now: &Day) -> i64 {
    let fallen = match now.form {
        SNOW => now.rain,
        SLEET => now.rain / 2,
        _ => 0,
    };
    (depth + fallen - now.mean.max(0) * MELT / 10).max(0)
}

/// `total` shared out by `weights`, to the unit: the largest remainders take what is left, the first of equals first.
pub fn split(total: i64, weights: &[i64], out: &mut [i64]) {
    let sum: i64 = weights.iter().sum();
    if sum == 0 {
        return;
    }
    let mut left = total;
    for (share, weight) in out.iter_mut().zip(weights) {
        *share = total * weight / sum;
        left -= *share;
    }
    let mut order: Vec<usize> = (0..weights.len()).filter(|at| weights[*at] != 0).collect();
    order.sort_by_key(|at| (-(total * weights[*at] % sum), *at));
    for at in order.into_iter().take(left as usize) {
        out[at] += 1;
    }
}

const TURN: i64 = 1 << 32;
const ARGUMENTS: [(i64, i64); 3] = [(3553491206, 110319921), (4265488421, 8919168), (1610176038, 118231372)];
const J2000: i64 = 946728000;

fn fine_sine(turn: i64, table: &[i64]) -> i64 {
    let turn = turn.rem_euclid(TURN);
    let (at, rest) = ((turn >> 22) as usize, (turn >> 6) & 0xFFFF);
    (table[at] * ONE + (table[(at + 1) & 1023] - table[at]) * rest) >> 16
}

/// The moon at Unix time `second`: how far round (Q16 of a turn, 0 new, a half full), and its lit part (Q16).
pub fn moon(second: i64, table: &[i64]) -> (i64, i64) {
    let t = second - J2000;
    let [d, m, a] = ARGUMENTS.map(|(start, rate)| (start + ((rate * t) >> 16)).rem_euclid(TURN));
    let terms = [
        (-75030693, a), (25053976, m), (-15199412, 2 * d - a), (-7850246, 2 * d), (-2553119, 2 * a), (-1312351, d),
    ];
    let moved: i64 = terms.iter().map(|(factor, turn)| factor * fine_sine(*turn, table)).sum();
    let angle = TURN / 2 - d + (moved >> 15);
    ((TURN / 2 - angle).rem_euclid(TURN) >> 16, (32768 + fine_sine(angle + TURN / 4, table)) & 0x1FFFF)
}
