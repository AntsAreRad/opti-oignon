//! What the time of the year does to the drawing: which leaves are out and in which colours, what flowers, what has wilted.

use crate::pencil::*;
use crate::plants::Roles;
use crate::Kind;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Dress {
    /// The full green of its summer, as each plant is drawn.
    Summer,
    /// Branches alone.
    Bare,
    /// Other colours, and the share of its leaves that are there.
    Worn { roles: Roles, kept: f64 },
    /// On its way from some colours to others, tuft by tuft.
    Turning { from: Roles, to: Roles, done: f64, kept: f64 },
}

pub const KINDS: usize = Kind::Ginkgo as usize + 1;
pub type Wilt = [Key; PALETTE.len()];

#[derive(Clone)]
pub struct Look {
    pub night: bool,
    pub dresses: [Dress; KINDS],
    /// The apple tree's leaves: lit, middle, dark, outline; none where it is bare.
    pub apple: Option<[Key; 4]>,
    pub apple_kept: f64,
    /// How open its blossom is, 0 to 1.
    pub apple_blossom: f64,
    /// Brown spots on its last leaves.
    pub apple_spots: bool,
    /// Apples to be seen in the tree, and the colour of them.
    pub apples: usize,
    pub apple_red: Key,
    pub thorn_blossom: f64,
    pub may_blossom: f64,
    pub elder_flower: f64,
    pub umbels: usize,
    /// Nuts, haws, sloes and blackberries.
    pub nuts: bool,
    pub haws: bool,
    pub catkins: bool,
    /// The oak and the ash swell their buds.
    pub buds: bool,
    pub berries: bool,
    pub pale_birch: bool,
    /// What the long grass and its flowers become, and the lawn's.
    pub flora: Option<Wilt>,
    /// What it is turning to, and the share of the plants that have.
    pub flora_next: Option<(Option<Wilt>, f64)>,
    pub lawn: Option<Wilt>,
    pub ferns: [Key; 3],
    pub nettles: [Key; 4],
    /// Dead leaves on the ground: how thick, and whether they are fresh.
    pub litter: f64,
    pub fresh_litter: bool,
    /// The gap of sky the sketch leaves in the wood behind the apple tree.
    pub opening: bool,
    /// The ginkgo's gold on the grass.
    pub gold: f64,
    pub bees: bool,
    /// The creatures of the drawing: the thrush on its stone, the beetle, the hedgehog, the glow-worms.
    pub thrush: bool,
    pub beetle: bool,
    pub hedgehog: bool,
    pub glow: bool,
}

const fn worn(roles: Roles, kept: f64) -> Dress {
    Dress::Worn { roles, kept }
}

pub const SPRING_APPLE: [Key; 4] = [G3, G2, G1, HZ];
pub const AUTUMN_APPLE: [Key; 4] = [G4, G3, G2, S2];

/// The colours of a kind's young leaves.
pub fn young(kind: Kind) -> Roles {
    match kind {
        Kind::Under => [G3, G2, G1, HZ, HZ],
        Kind::Hornbeam | Kind::Hazel | Kind::Oak => [G3, G3, G2, G1, HZ],
        Kind::Beech => [G4, G3, G2, G2, G1],
        Kind::Maple | Kind::Birch | Kind::Aspen | Kind::Ash | Kind::Ginkgo => [G4, G3, G3, G2, G1],
        Kind::Blackthorn => [G3, G2, G1, G1, HZ],
        Kind::Bramble => [G2, G1, HZ, G0, G0],
        _ => [G3, G2, G2, G1, HZ],
    }
}

/// The colours of its last ones.
pub fn turned(kind: Kind) -> Roles {
    match kind {
        Kind::Bramble => [RD, G1, HZ, S1, G0],
        Kind::Under => [G4, S3, S2, S1, S0],
        Kind::Oak => [G4, W1, S3, S2, S1],
        Kind::Hornbeam => [FY, G4, G3, S3, S2],
        Kind::Ash => [G4, G4, G3, G2, G1],
        Kind::Maple => [K2, FY, G4, S3, S2],
        Kind::Beech => [FY, W1, S3, RD, S1],
        Kind::Birch | Kind::Aspen => [K2, FY, G4, G3, S3],
        Kind::Hazel => [FY, G4, G3, G2, S2],
        Kind::Hawthorn => [W1, S3, RD, S2, S1],
        Kind::Blackthorn => [G4, G3, G2, HZ, S1],
        Kind::Ginkgo => [K2, FY, FY, G4, W1],
        _ => [G4, G3, G2, G1, S1],
    }
}

pub const WINTER_BRAMBLE: Dress = worn([G1, HZ, HZ, S1, G0], 1.0);

pub fn winter_flora() -> Wilt {
    changed(&[(FW, G3), (FP, S2), (FB, S2), (FY, G3), (FQ, S2), (G4, K3), (G3, G4), (G2, G3), (G1, S2), (HZ, G1), (RD, S2)])
}

pub fn spring_flora() -> Wilt {
    changed(&[(FP, G2), (FB, G1), (FQ, G2), (G4, G3), (RD, G1), (S3, G2), (S2, G1)])
}

pub fn autumn_flora() -> Wilt {
    changed(&[(FW, G4), (FP, S2), (FB, S2), (FY, S3), (FQ, S2), (G4, K3), (G3, G4)])
}

impl Look {
    /// The end of August, as the plot was first drawn.
    pub fn summer(night: bool) -> Look {
        Look {
            night, dresses: [Dress::Summer; KINDS], apple: Some([G3, G2, G1, G0]), apple_kept: 1.0, apple_blossom: 0.0, apple_spots: false,
            apples: 4, apple_red: RD, thorn_blossom: 0.0, may_blossom: 0.0, elder_flower: 0.0, umbels: 3, nuts: true, haws: false, catkins: false,
            buds: false, berries: false, pale_birch: true, flora: None, flora_next: None, gold: 0.0, opening: true, lawn: None, ferns: [G3, G2, G1], nettles: [G0, HZ, G1, G4], litter: 0.0,
            fresh_litter: false, bees: true, thrush: true, beetle: true, hedgehog: true, glow: true,
        }
    }

    /// The three other drawings of the plot that were approved with it.
    pub fn drawn(season: &str) -> Look {
        let mut look = Look::summer(false);
        let mut wear = |kinds: &[(Kind, f64)], roles: fn(Kind) -> Roles| {
            kinds.iter().for_each(|(kind, kept)| look.dresses[*kind as usize] = worn(roles(*kind), *kept));
        };
        match season {
            "winter" => {
                look.dresses = [Dress::Bare; KINDS];
                look.dresses[Kind::Bramble as usize] = WINTER_BRAMBLE;
                Look {
                    apple: None, apples: 0, umbels: 0, nuts: false, haws: true, catkins: true, berries: true, pale_birch: false,
                    flora: Some(winter_flora()), lawn: Some(changed(&[(FW, G2), (FY, G2), (FP, G2), (FQ, G2)])),
                    ferns: [S3, S2, S1], nettles: [S1, S2, S2, AIR], litter: 0.12, bees: false, ..look
                }
            }
            "spring" => {
                wear(&[(Kind::Bramble, 1.0), (Kind::Under, 0.7), (Kind::Hornbeam, 0.85), (Kind::Maple, 0.75), (Kind::Beech, 0.8), (Kind::Birch, 0.8),
                    (Kind::Aspen, 0.8), (Kind::Hazel, 0.85), (Kind::Hawthorn, 0.95), (Kind::Blackthorn, 0.7), (Kind::Elder, 0.95)], young);
                look.dresses[Kind::Oak as usize] = Dress::Bare;
                look.dresses[Kind::Ash as usize] = Dress::Bare;
                Look {
                    apple: Some(SPRING_APPLE), apple_blossom: 1.0, apple_red: G3, umbels: 0, nuts: false, buds: true, pale_birch: false, thorn_blossom: 1.0,
                    flora: Some(spring_flora()), ferns: [G4, G3, G2], nettles: [HZ, G1, G2, G3], ..look
                }
            }
            "autumn" => {
                wear(&[(Kind::Bramble, 1.0), (Kind::Under, 0.75), (Kind::Hornbeam, 1.0), (Kind::Maple, 0.85), (Kind::Beech, 0.93), (Kind::Birch, 0.72),
                    (Kind::Aspen, 0.72), (Kind::Hazel, 0.85), (Kind::Hawthorn, 1.0), (Kind::Blackthorn, 0.7), (Kind::Elder, 0.6), (Kind::Oak, 0.93),
                    (Kind::Ash, 0.55)], turned);
                Look {
                    apple: Some(AUTUMN_APPLE), apple_spots: true, berries: true, pale_birch: false, flora: Some(autumn_flora()),
                    lawn: Some(changed(&[(FP, G3), (FQ, G3)])), ferns: [W1, S3, S2], nettles: [G0, G1, G2, G4], litter: 0.42, fresh_litter: true, ..look
                }
            }
            _ => look,
        }
    }

    pub fn dress(&self, kind: Kind) -> Dress {
        match self.dresses[kind as usize] {
            // By night a leaf has no colour of its own: what is left of a crown is drawn dark, as in summer.
            Dress::Worn { kept, .. } | Dress::Turning { kept, .. } if self.night => Dress::Worn { roles: crate::plants::NEAR_NIGHT, kept },
            dress => dress,
        }
    }

    /// What a plant at a place of the drawing has become: they turn one by one.
    pub fn flora_at(&self, x: i32, y: i32) -> Option<Wilt> {
        match self.flora_next {
            Some((next, share)) if hash(x, y, 77) < share => next,
            _ => self.flora,
        }
    }

    /// The colours of bare branches: hardly there by night.
    pub fn lit(&self, tones: [Key; 3]) -> [Key; 3] {
        if self.night { [S1, S1, G1] } else { tones }
    }
}
