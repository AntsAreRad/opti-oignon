//! The small things, drawn row by row: grasses, flowers, stones, fences and creatures.

use crate::pencil::*;

pub const INK: Map = &[(b'0', G0), (b'1', G1), (b'2', G2), (b'3', G3), (b'4', G4)];
pub const INK_SHADE: Map = &[(b'0', G0), (b'1', HZ), (b'2', G1), (b'3', G2), (b'4', G3)];
/// By night the long grass is a step darker than the lawn, so that a glow-worm reads in it.
pub const INK_NIGHT: Map = &[(b'0', G0), (b'1', G0), (b'2', G1), (b'3', G2), (b'4', G3)];
pub const FLOWER: Map = &[
    (b'W', FW), (b'Y', FY), (b'B', FB), (b'P', FP), (b's', G1), (b'1', G1), (b'2', G2), (b'd', G0), (b'4', G4), (b'r', RD), (b'b', S2), (b'c', S1), (b'e', S3),
];
/// Shut for the night: four pale points in a square would read as a lit window.
pub const FLOWER_NIGHT: Map = &[(b'W', G2), (b'1', G1), (b'2', G2)];

/// Viper's bugloss: three in flower, then three gone to seed.
pub const BUGLOSS: [&[&str]; 6] = [
    &[".P.", ".1P", "B1.", ".1B", "B1.", "B1.", ".1B", ".1.", "21."], &[".P.", "P1.", ".1B", "B1.", ".1B", ".1B", "B1.", ".12"],
    &[".P.", ".1B", "B1.", "B1.", ".1B", ".1.", "21."], &[".b.", ".bc", "eb.", ".bc", "eb.", ".bc", ".b.", ".1.", "21."],
    &[".b.", "eb.", ".bc", "eb.", ".bc", ".b.", ".1.", ".12"], &[".b.", ".bc", "eb.", ".bc", ".b.", ".1.", "21."],
];
pub const DEADNETTLE: &[&str] = &["1.1", "W2W", ".1.", "W2W", "212", ".1."];
pub const CAMPION: &[&str] = &["P.P", ".1.", "P1.", ".1.", ".s."];
pub const KNAPWEED_SEED: &[&str] = &[".4.", "444", "1d1", ".s."];
pub const GARLIC_MUSTARD: &[&str] = &["4.4.", "4.4.", ".44.", "4.1.", ".1.4", ".1..", "221."];
pub const DOCK: &[&str] = &[".3.", "3r.", ".3r", "r3.", ".3.", "3s.", ".s.", "2s2", "212", "1.1"];
pub const DOCK_INK: Map = &[(b'3', S3), (b'r', RD), (b's', S2), (b'2', G2), (b'1', G1)];
pub const TUSSOCKS: [&[&str]; 4] = [
    &["..4..3.", ".3.3.4.", ".2332..", "1232231", "1121211"], &[".4...4", "3.3.3.", ".323.3", "123221", "112111"],
    &["...4.", ".3.3.", "3.23.", "12321", "11211"], &["4..3..4", ".3.3.3.", "..232..", ".12321.", "1121211"],
];
pub const TALL: [&[&str]; 3] = [
    &["4.4..4", ".4.44.", "43.34.", ".3234.", "123231", "112121"], &["..4.4..", ".4.4.4.", "4.343.4", ".32323.", "1232321", "1121211"],
    &[".4...", "4.4.4", ".434.", "3.3.3", ".323.", "12321", "11211"],
];
pub const MEADOW: [&[&str]; 5] = [
    &["4..4.", ".3.3.", "3.23.", ".232.", "12321"], &[".4...", "4.3.4", ".3.3.", "3.232", ".2321", "11211"], &["..4.", ".3.4", "3.3.", ".23.", "1232"],
    &["4.4..", ".3.3.", ".232.", "12321"], &["3...3", ".3.3.", "..2..", ".232.", "12221"],
];
pub const FERN: &[&str] = &["3.......3", ".3.2.2.3.", "..32.23..", "3.21.12.3", ".2.111.2.", "..1.1.1.."];
pub const NETTLE: &[&str] = &["...4...4.", ".4.h..4h.", "..hhh.hhh", ".hh0hhh0h", "hh01hh01h", ".h0hh0h0.", "..1h.1h..", "..1...1.."];
pub const TUFTS: [&[&str]; 4] = [&["..3..", ".3.4.", "3.32.", "23221"], &[".4.3", "3.3.", "2321"], &["3...3", ".3.3.", "32.23", "21321"], &[".3.", "343", "212"]];

/// Rows whose inks change with the season: the fern's and the nettle's.
pub fn stamp_with(g: &mut Sheet, x: i32, y: i32, rows: &[&str], map: &[(u8, Key)]) {
    for (down, row) in rows.iter().enumerate() {
        for (along, ink) in row.bytes().enumerate() {
            if let Some((_, key)) = map.iter().find(|(held, _)| *held == ink) {
                g.put(x + along as i32, y + down as i32, *key);
            }
        }
    }
}

/// Something standing on a pixel, with a point of shadow at its foot by day.
pub fn stand(g: &mut Sheet, x: i32, y: i32, rows: &[&str], map: &[(u8, Key)], night: bool) {
    let wide = rows[0].len() as i32;
    let left = x - wide / 2;
    if !night {
        g.shade(left + wide, y);
    }
    stamp_with(g, left, y - rows.len() as i32 + 1, rows, map);
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Bloom {
    Oxeye,
    Knapweed,
    Clover,
    Rattle,
}

/// Three to four heads on stalks from one leafy foot.
pub fn clump(g: &mut Sheet, x: i32, y: i32, kind: Bloom, n: usize, seed: i64, night: bool, bees: bool) {
    let mut draw = Draw::new(seed);
    let (low, high) = match kind {
        Bloom::Oxeye | Bloom::Knapweed => (4, 7),
        Bloom::Clover => (2, 3),
        Bloom::Rattle => (3, 5),
    };
    let step = if kind == Bloom::Oxeye { 3.0 } else { 2.0 };
    let spread: &[f64] = if n == 4 { &[-1.5, -0.5, 0.5, 1.5] } else { &[-1.0, 0.0, 1.0] };
    if !night {
        g.shade(x + 3, y);
        g.shade(x + 3, y - 1);
    }
    for (i, o) in spread.iter().enumerate() {
        let hx = x + round(o * step);
        let h = low.max(high - round(o.abs() * 1.3) - draw.whole(0, 2));
        let hy = y - h;
        for (a, b) in line(x + round(*o), y - 1, hx, hy + 1) {
            g.put(a, b, if kind == Bloom::Clover { G1 } else { HZ });
        }
        let mut dot = |dx: i32, dy: i32, key: Key| g.put(hx + dx, hy + dy, key);
        match kind {
            Bloom::Oxeye if night => dot(0, 0, G3),
            Bloom::Oxeye => {
                dot(0, 0, FY);
                [(-1, 0), (1, 0), (0, -1)].into_iter().for_each(|(a, b)| dot(a, b, FW));
            }
            Bloom::Knapweed => [(0, 0, FP), (1, 0, FP), (0, 1, G0), (1, 1, G0)].into_iter().for_each(|(a, b, key)| dot(a, b, key)),
            Bloom::Clover => [(0, 0), (1, 0), (0, -1)].into_iter().for_each(|(a, b)| dot(a, b, FP)),
            Bloom::Rattle => {
                dot(0, 0, G4);
                dot(0, 1, S3);
                if i == 0 {
                    dot(0, -1, FY);
                }
            }
        }
        if bees {
            g.heads.push((hx, hy));
        }
    }
    for (a, b, key) in [(-2, 0, G1), (-1, 0, G2), (0, 0, G1), (1, 0, G2), (2, 0, HZ), (-1, -1, G2), (1, -1, G1)] {
        g.put(x + a, y + b, key);
    }
}

const MOUND: &[&str] = &["....330....", "..3332221..", ".333322221.", "33332222211", "g33222221g1"];

pub fn ant_mound(g: &mut Sheet, x: i32, y: i32, night: bool) {
    g.stamp(x - 5, y - 4, MOUND, &[(b'3', S3), (b'2', S2), (b'1', S1), (b'0', S0), (b'g', G1)]);
    for (dx, dy, key) in [(-6, 0, S3), (-7, 1, S2), (6, 1, S2), (7, 0, S3)] {
        g.put(x + dx, y + dy, key);
    }
    for (dx, dy) in [(-4, -1), (3, -1), (-2, -3)] {
        g.put(x + dx, y + dy, if night { G2 } else { G3 });
    }
    if !night {
        g.put(x - 2, y - 2, S0);
        g.put(x + 2, y - 1, S0);
    }
}

pub const MOLEHILL: &[&str] = &["..LLM..", ".LMMMD.", "LMMMDDD", ".D.DD.D"];
pub const MOLEHILL_INK: Map = &[(b'L', S3), (b'M', S2), (b'D', S1)];
pub const STONE: &[&str] = &["..2222..", ".212221.", "21111110", ".000000."];
pub const STONE_INK: Map = &[(b'2', R2), (b'1', R1), (b'0', R0)];
/// Broken snail shells round the thrush's stone.
pub const SHELLS: [(i32, i32, &[Key]); 5] = [(-7, 2, &[FY, S1]), (7, 0, &[W1, S2]), (-4, 3, &[FP, S1]), (8, -1, &[FY]), (-8, 0, &[W1])];
pub const BATH: &[&str] = &["..11111..", ".1000001.", "100kkggk1", "220kkkkk2", ".2222222.", "...1100..", "..111000."];
pub const BATH_DAY: Map = &[(b'2', R2), (b'1', R1), (b'0', R0), (b'k', K3), (b'g', K1)];
pub const BATH_NIGHT: Map = &[(b'2', R1), (b'1', R0), (b'0', G1), (b'k', BG), (b'g', R2)];
pub const FEEDER: &[&str] = &["...w...", "..wWw..", ".wWWww.", "wwwwwww", ".L444s.", ".LsssS.", "...Ls..", "...Ls..", "...Ls..", "...Ls..", "..LLss."];
pub const FEEDER_DAY: Map = &[(b'w', S1), (b'W', S3), (b's', S2), (b'S', S1), (b'L', S3), (b'4', G4)];
pub const FEEDER_NIGHT: Map = &[(b'w', S1), (b'W', S3), (b's', S2), (b'S', S1), (b'L', S3), (b'4', S3)];

pub fn log_pile(g: &mut Sheet, x0: i32, y0: i32) {
    const END: &[&str] = &[".aa.", "aWWa", "aWsa", ".aa."];
    for (x, y, long) in [(x0, y0, 10), (x0 + 5, y0 + 2, 10), (x0 + 3, y0 - 3, 9)] {
        for t in 0..long {
            for (down, key) in [S3, S2, S2, S1].into_iter().enumerate() {
                g.put(x + 2 + t, y - t / 2 + down as i32, key);
            }
        }
        g.stamp(x, y, END, &[(b'a', S1), (b'W', W1), (b's', S3)]);
    }
    for (dx, dy) in [(8, -7), (9, -7), (10, -8), (13, -3), (14, -4), (11, -1)] {
        g.put(x0 + dx, y0 + dy, G2);
    }
}

/// A wood's three tones: its lit face, its edge, its top.
#[derive(Clone, Copy)]
pub struct Plank {
    pub face: Key,
    pub edge: Key,
    pub top: Key,
}

pub fn picket(g: &mut Sheet, x: i32, foot: i32, wood: Plank) {
    for i in 0..6 {
        g.put(x, foot - i, wood.face);
        g.put(x + 1, foot - i, wood.edge);
    }
    g.put(x, foot - 6, wood.top);
}

pub fn post(g: &mut Sheet, x: i32, foot: i32, tall: i32, wood: Plank) {
    for i in 0..tall - 2 {
        g.put(x, foot - i, wood.face);
        g.put(x + 1, foot - i, wood.edge);
    }
    g.put(x, foot - tall + 2, wood.edge);
    g.put(x + 1, foot - tall + 2, wood.edge);
    g.put(x, foot - tall + 1, wood.top);
    g.put(x + 1, foot - tall + 1, wood.face);
}

pub fn flat_post(g: &mut Sheet, x: i32, foot: i32, wood: Plank) {
    for i in 0..8 {
        g.put(x, foot - i, wood.face);
        g.put(x + 1, foot - i, wood.edge);
    }
    g.put(x, foot - 8, wood.face);
    g.put(x + 1, foot - 8, wood.face);
}

pub fn rail(g: &mut Sheet, from: (i32, i32), to: (i32, i32), heights: [i32; 2], key: Key) {
    for x in from.0 + 2..to.0 {
        let t = f64::from(x - from.0) / f64::from(to.0 - from.0);
        let y = round(f64::from(from.1) + f64::from(to.1 - from.1) * t);
        heights.into_iter().for_each(|h| g.put(x, y - h, key));
    }
}

pub fn rustic_post(g: &mut Sheet, x: i32, foot: i32) {
    for i in 0..9 {
        g.put(x, foot - i, R1);
        g.put(x + 1, foot - i, R0);
    }
    g.put(x, foot - 9, R2);
}

pub fn ivy_post(g: &mut Sheet, x: i32, foot: i32, night: bool) {
    for (i, (dx, dy)) in [(0, -1), (1, -2), (-1, -3), (0, -4), (1, -5), (-1, -6), (0, -7), (1, -8)].into_iter().enumerate() {
        g.put(x + dx, foot + dy, if i % 2 == 1 { HZ } else { G0 });
        g.put(x + dx + 1, foot + dy, if i % 3 != 0 { G1 } else { HZ });
    }
    if !night {
        g.put(x - 1, foot - 5, G4);
        g.put(x, foot - 9, G3);
        g.put(x + 1, foot - 9, G4);
    }
}

pub const BEETLE: &[&str] = &["......SSSS....", ".....SkhhkSS..", ".oo..ShkkkSkS.", "ooos.SkkkkSkkS", "ooss.SSSSSSSkS", ".ss...L.L..L.S"];
/// The same with a ball as large as it is, which it pushes before it with its hind legs.
pub const BEETLE_ROLLS: &[&str] = &["......SSSS....", ".ooo.SkhhkSS..", "ooooSShkkkSkS.", "oooosSkkkkSkkS", "ooossSSSSSSSkS", ".sss..L.L..L.S"];
/// It stands on its ball and turns; the earth over its way down.
pub const BEETLE_UP: &[&str] = &["....SSSS....", "...SkhhkSS..", "...ShkkkSkS.", "...SSSSSSSS.", "...LoooLL...", "...ooooos...", "...ooosss...", "...oosss....", "....sss....."];
pub const BURROW: &[&str] = &["....oo......", "...ooSs.....", "..osSSss...."];
pub const BEETLE_DAY: Map = &[(b'k', BK), (b'h', BH), (b'o', BO), (b's', BS), (b'S', S0), (b'L', S0)];
pub const BEETLE_NIGHT: Map = &[(b'k', BK), (b'h', FB), (b'o', S3), (b's', RT), (b'S', G0), (b'L', G0)];
pub const BEE: &[&str] = &[".W.", "YkY"];
pub const BEE_INK: Map = &[(b'W', FW), (b'Y', FY), (b'k', BK)];
pub const HEDGEHOG: &[&str] = &["....vvvC...", "..vvvVVVCC.", ".vvvVVvVVVC", ".CPCvVVVVKC", "CPPPPVVVKKC", ".CPPPPPPPC.", "..D....D..."];
pub const HEDGEHOG_INK: Map = &[(b'C', G0), (b'V', HV), (b'v', HU), (b'P', HP), (b'K', BK), (b'D', RT)];
pub const THRUSH: &[&str] = &["...OOO....", "..OLLBO...", "bLLEBBBO..", ".OCCBBBBO.", ".OCTCBBBBO", "..OcTcTBBO", "...OcccOBO", "....OOOO..", ".....D.D.."];
pub const THRUSH_INK: Map = &[(b'O', S0), (b'L', S3), (b'B', S2), (b'C', K1), (b'c', W1), (b'T', S1), (b'E', S0), (b'b', S0), (b'D', S1)];
pub const ROOTS: &[&str] = &[
    "......xxx...", ".....x.x.x..", "....x..x..x.", "...x..x...x.", "......x.....", "..x..x....x.", ".x...x......", "....x.......", "...x........", "..x.........",
];
