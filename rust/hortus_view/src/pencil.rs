//! What everything is drawn with: the colours by name, the addressed noise, and the sheet.

pub const NW: i32 = 208;
pub const NH: i32 = 190;
/// The columns the sketch had: a draw across them stays the one it was.
pub const SKETCH: i32 = 200;
/// The rows above the first, for the crowns: a pixel's height goes from `-TOP` to `NH`, and nothing below moves with it.
pub const TOP: i32 = 28;
/// Every row of the sheet.
pub const HIGH: i32 = TOP + NH;
/// Ten pixels to the metre along each side; `OX, OY` is the plot's front left corner.
pub const K: f64 = 10.0;
pub const OX: i32 = 35;
pub const OY: i32 = 128;
pub const PLOT_X: f64 = 8.0;
pub const PLOT_Y: f64 = 6.0;
pub const BANK: f64 = 1.0;
pub const PATH_Y: (f64, f64) = (0.5, 1.25);
pub const BED: (f64, f64, f64, f64) = (7.2, 8.0, 1.3, 2.15);
/// The front corner's column, and the onion's.
pub const BX: i32 = 115;
pub const ONION_X: i32 = 132;

pub type Key = u8;

macro_rules! keys {
    ($($name:ident $day:literal $night:literal),* $(,)?) => {
        #[allow(non_camel_case_types, clippy::upper_case_acronyms)]
        #[repr(u8)]
        enum Named { $($name),* }
        $(pub const $name: Key = Named::$name as Key;)*
        /// Each colour by day and by night.
        pub const PALETTE: &[(u32, u32)] = &[$(($day, $night)),*];
    };
}

keys! {
    AIR 0xf0e4c4 0x1d3040, K1 0xf0e4c4 0x8b979b, K2 0xddd0a8 0x6a787e, K3 0xc3c196 0x36485a,
    G0 0x2f4a42 0x081012, HZ 0x465e45 0x081012, G1 0x5c704a 0x142626, G2 0x7b8e55 0x2b4642,
    G3 0xa9a862 0x3e5e52, G4 0xd4bd70 0x5b7d6b,
    S0 0x34283a 0x081012, S1 0x553d2f 0x2a1c22, S2 0x6f5641 0x34283a, S3 0xa57a52 0x56443c,
    R0 0x8a7c66 0x36485a, R1 0xb2a386 0x6a787e, R2 0xddd0a8 0x8b979b,
    W1 0xc8a877 0x838a86, W0 0x553d2f 0x54555a,
    FY 0xdcbd58 0x6a787e, FB 0x8ea2cf 0x4a5d8b, FP 0xc490ad 0x7a4f6e, FQ 0xc490ad 0x7a4f6e, FW 0xf0e4c4 0x8b979b,
    RD 0xa8574a 0x7a4f6e, BK 0x3b3340 0x3b3340, BH 0x6d6275 0x6d6275, BO 0x8c6f55 0x6f5641, BS 0x6f5641 0x6f5641,
    RT 0xa57a52 0x6f5641, RB 0xc8a877 0xc8a877, RJ 0xf3e3b8 0xf3e3b8,
    BG 0x1d3040 0x1d3040, ST 0xdfe7de 0xdfe7de, HP 0xe4bf9f 0xe4bf9f, HV 0x6b3a42 0x6b3a42, HU 0xa07274 0xa07274,
    // The onion's own: the night leaves them as they are.
    OK 0x34283a 0x34283a, OL 0x86c95c 0x86c95c, OG 0x4d8f3d 0x4d8f3d, OP 0xa8466e 0xa8466e, OQ 0x7c2c55 0x7c2c55,
    OW 0xfbf8ff 0xfbf8ff, OH 0xd9708f 0xd9708f, OM 0xf3a3a6 0xf3a3a6, OT 0xc8a877 0xc8a877, OD 0x57193d 0x57193d,
    // What its year adds: straw, the stem, the flowers and their hearts.
    OA 0xe6cf92 0xe6cf92, OB 0xc8a45f 0xc8a45f, OC 0x8f6d40 0x8f6d40, OE 0x9fc07a 0x9fc07a, OF 0x5f8f55 0x5f8f55,
    OI 0xf4f0fa 0xf4f0fa, OJ 0xcbb8e2 0xcbb8e2, ON 0x9c86bc 0x9c86bc, OR 0xa9c47c 0xa9c47c,
}

/// A map of colours that changes none.
pub fn same() -> [Key; PALETTE.len()] {
    std::array::from_fn(|key| key as Key)
}

/// The colours, some of them changed; `AIR` for one that is not drawn at all.
pub fn changed(pairs: &[(Key, Key)]) -> [Key; PALETTE.len()] {
    let mut out = same();
    pairs.iter().for_each(|(from, to)| out[*from as usize] = *to);
    out
}

/// A number in [0, 1] that belongs to a place.
pub fn hash(x: i32, y: i32, seed: i64) -> f64 {
    let sum = (x as i64).wrapping_mul(374_761_393).wrapping_add((y as i64).wrapping_mul(668_265_263)).wrapping_add(seed.wrapping_mul(144_269));
    let h = sum as u32;
    let h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    f64::from((h ^ (h >> 16)) & 0xffff) / 65535.0
}

/// Smooth noise in [0, 1] over a lattice of `cell` pixels.
pub fn noise(x: f64, y: f64, cell: f64, seed: i64) -> f64 {
    let (fx, fy) = (x / cell, y / cell);
    let (ix, iy) = (fx.floor(), fy.floor());
    let (tx, ty) = (fx - ix, fy - iy);
    let (tx, ty) = (tx * tx * (3.0 - 2.0 * tx), ty * ty * (3.0 - 2.0 * ty));
    let (ix, iy) = (ix as i32, iy as i32);
    let (a, b) = (hash(ix, iy, seed), hash(ix + 1, iy, seed));
    let (c, d) = (hash(ix, iy + 1, seed), hash(ix + 1, iy + 1, seed));
    (a * (1.0 - tx) + b * tx) * (1.0 - ty) + (c * (1.0 - tx) + d * tx) * ty
}

pub fn grain(x: i32, y: i32, cell: f64, seed: i64) -> f64 {
    noise(f64::from(x), f64::from(y), cell, seed)
}

pub fn round(x: f64) -> i32 {
    x.round_ties_even() as i32
}

pub fn steps(x: i32, seed: i64, period: f64, low: i32, high: i32) -> i32 {
    low + round(f64::from(high - low) * noise(f64::from(x), 0.0, period, seed))
}

/// A stream of draws from a seed.
pub struct Draw(u64);

impl Draw {
    pub fn new(seed: i64) -> Draw {
        Draw(seed as u64)
    }

    pub fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / 9_007_199_254_740_992.0
    }

    pub fn within(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.unit()
    }

    /// From `low` to one below `high`.
    pub fn whole(&mut self, low: i32, high: i32) -> i32 {
        low + (self.unit() * f64::from(high - low)) as i32
    }

    pub fn of<T: Copy>(&mut self, held: &[T]) -> T {
        held[(self.unit() * held.len() as f64) as usize]
    }

    pub fn shuffle<T>(&mut self, held: &mut [T]) {
        for i in (1..held.len()).rev() {
            let j = (self.unit() * (i + 1) as f64) as usize;
            held.swap(i, j);
        }
    }
}

pub fn line(x0: i32, y0: i32, x1: i32, y1: i32) -> Vec<(i32, i32)> {
    let (mut x, mut y, mut out) = (x0, y0, Vec::new());
    let (dx, dy) = ((x1 - x0).abs(), -(y1 - y0).abs());
    let (sx, sy) = (if x0 < x1 { 1 } else { -1 }, if y0 < y1 { 1 } else { -1 });
    let mut err = dx + dy;
    loop {
        out.push((x, y));
        if x == x1 && y == y1 {
            return out;
        }
        let twice = 2 * err;
        if twice >= dy {
            err += dy;
            x += sx;
        }
        if twice <= dx {
            err += dx;
            y += sy;
        }
    }
}

/// An ordered two by two dither.
pub fn dither(x: i32, y: i32, t: f64) -> bool {
    const BAYER: [[f64; 2]; 2] = [[0.0, 2.0], [3.0, 1.0]];
    t > (BAYER[y.rem_euclid(2) as usize][x.rem_euclid(2) as usize] + 0.5) / 4.0
}

pub fn screen(x: f64, y: f64) -> (f64, f64) {
    (f64::from(OX) + K * (x + y), f64::from(OY) + K / 2.0 * (x - y))
}

/// The pixel of a place of the plot, in metres.
pub fn pixel(x: f64, y: f64) -> (i32, i32) {
    let (x, y) = screen(x, y);
    (x.floor() as i32, y.floor() as i32)
}

/// The place of the plot under a pixel.
pub fn place(x: i32, y: i32) -> (f64, f64) {
    let a = (f64::from(x) + 0.5 - f64::from(OX)) / K;
    let b = (f64::from(y) + 0.5 - f64::from(OY)) / (K / 2.0);
    ((a + b) / 2.0, (a - b) / 2.0)
}

pub fn far(a: f64, b: f64) -> f64 {
    a.hypot(b)
}

pub fn inside(x: f64, y: f64, r: (f64, f64, f64, f64)) -> bool {
    r.0 <= x && x < r.1 && r.2 <= y && y < r.3
}

pub fn on_path(x: f64, y: f64) -> bool {
    (0.0..PLOT_X).contains(&x) && (PATH_Y.0..PATH_Y.1).contains(&y)
}

pub fn on_bed(x: f64, y: f64) -> bool {
    inside(x, y, BED)
}

/// Which big thing drew a pixel last: the apple tree is cleared from the wood and the hedge only.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Behind {
    Else,
    Wood,
    Hedge,
}

pub struct Sheet {
    k: Vec<Key>,
    pub behind: Behind,
    owner: Vec<Behind>,
    /// The first and the last row of the ground in each column.
    pub rows: Vec<Option<(i32, i32)>>,
    /// What each colour becomes while something that wilts is drawn.
    pub wilt: Option<[Key; PALETTE.len()]>,
    /// The heads of flowers a bee may come to.
    pub heads: Vec<(i32, i32)>,
    pub bark: Vec<bool>,
    /// The name of what is drawn now, and of what drew each pixel last; 0 is nothing with a name.
    pub name: u8,
    names: Vec<u8>,
    /// Whether the ground lies open: nothing drawn on it but a shadow.
    open: Vec<bool>,
}

/// Where a pixel is held, when it is on the sheet.
pub fn at(x: i32, y: i32) -> Option<usize> {
    ((0..NW).contains(&x) && (-TOP..NH).contains(&y)).then(|| ((y + TOP) * NW + x) as usize)
}

impl Sheet {
    pub fn new(meadow: f64) -> Sheet {
        let all = (NW * HIGH) as usize;
        let rows = (0..NW).map(|x| {
            let on: Vec<i32> = (0..NH).filter(|y| {
                let (east, north) = place(x, *y);
                -meadow <= east && east < PLOT_X && (0.0..PLOT_Y + BANK).contains(&north)
            }).collect();
            Some((*on.first()?, *on.last()?))
        }).collect();
        Sheet {
            k: vec![AIR; all], behind: Behind::Else, owner: vec![Behind::Else; all], rows, wilt: None, heads: Vec::new(),
            bark: vec![false; all], name: 0, names: vec![0; all], open: vec![true; all],
        }
    }

    pub fn put(&mut self, x: i32, y: i32, key: Key) {
        if let Some(n) = at(x, y) {
            let key = self.wilt.as_ref().map_or(key, |wilt| wilt[key as usize]);
            if key == AIR {
                return;
            }
            self.k[n] = key;
            self.owner[n] = self.behind;
            self.names[n] = self.name;
            self.open[n] = false;
        }
    }

    /// Back to the open air.
    pub fn clear(&mut self, x: i32, y: i32) {
        if let Some(n) = at(x, y) {
            (self.k[n], self.owner[n], self.names[n], self.open[n]) = (AIR, self.behind, 0, false);
        }
    }

    pub fn get(&self, x: i32, y: i32) -> Option<Key> {
        at(x, y).map(|n| self.k[n])
    }

    pub fn is(&self, x: i32, y: i32, keys: &[Key]) -> bool {
        self.get(x, y).is_some_and(|key| keys.contains(&key))
    }

    pub fn owner(&self, x: i32, y: i32) -> Behind {
        at(x, y).map_or(Behind::Else, |n| self.owner[n])
    }

    pub fn is_bark(&self, x: i32, y: i32) -> bool {
        at(x, y).is_some_and(|n| self.bark[n])
    }

    pub fn put_wood(&mut self, x: i32, y: i32, key: Key, bark: bool) {
        self.put(x, y, key);
        if let Some(n) = at(x, y) {
            self.bark[n] = bark;
        }
    }

    pub fn stamp(&mut self, x: i32, y: i32, rows: &[&str], map: Map) {
        self.stamp_turned(x, y, rows, map, false);
    }

    pub fn stamp_turned(&mut self, x: i32, y: i32, rows: &[&str], map: Map, turned: bool) {
        let wide = rows.iter().map(|row| row.len()).max().unwrap_or(0) as i32;
        for (down, row) in rows.iter().enumerate() {
            for (along, ink) in row.bytes().enumerate() {
                if let Some((_, key)) = map.iter().find(|(held, _)| *held == ink) {
                    let along = if turned { wide - 1 - along as i32 } else { along as i32 };
                    self.put(x + along, y + down as i32, *key);
                }
            }
        }
    }

    pub fn first(&self, x: i32) -> i32 {
        self.rows.get(x as usize).copied().flatten().map_or(NH, |row| row.0)
    }

    pub fn last(&self, x: i32) -> i32 {
        self.rows.get(x as usize).copied().flatten().map_or(NH, |row| row.1)
    }

    /// Each column with ground: the column, its first row, its last.
    pub fn columns(&self) -> Vec<(i32, i32, i32)> {
        self.rows.iter().enumerate().filter_map(|(x, row)| row.map(|(first, last)| (x as i32, first, last))).collect()
    }

    /// A shadow on open ground.
    pub fn shade(&mut self, x: i32, y: i32) {
        let darker = match self.get(x, y) {
            Some(G4) => G3,
            Some(G3) => G2,
            Some(G2) => G1,
            Some(G1) => HZ,
            Some(HZ) => G0,
            Some(R2) => R1,
            Some(R1) => R0,
            Some(R0) => S1,
            Some(S3) => S2,
            Some(S2) => S1,
            _ => return,
        };
        let (was, named) = at(x, y).map_or((false, 0), |n| (self.open[n], self.names[n]));
        self.put(x, y, darker);
        if let Some(n) = at(x, y) {
            (self.open[n], self.names[n]) = (was, named);
        }
    }

    /// From here on, what is drawn covers the ground.
    pub fn ground_done(&mut self) {
        self.open.fill(true);
    }

    pub fn pixels(&self) -> &[Key] {
        &self.k
    }

    pub fn is_open(&self, n: usize) -> bool {
        self.open[n]
    }

    /// The smallest box that holds what is left to be seen of a name.
    pub fn box_of(&self, name: u8) -> Option<[i32; 4]> {
        let mut held: Option<[i32; 4]> = None;
        for (n, _) in self.names.iter().enumerate().filter(|(_, one)| **one == name) {
            let (x, y) = (n as i32 % NW, n as i32 / NW - TOP);
            let was = held.unwrap_or([x, y, x + 1, y + 1]);
            held = Some([was[0].min(x), was[1].min(y), was[2].max(x + 1), was[3].max(y + 1)]);
        }
        held
    }
}

pub type Map = &'static [(u8, Key)];
