//! The garden drawn, pixel by pixel, from its plan and its year.
//!
//! The engine (`hortus`) says what stands where and what the year has done to
//! it; this crate draws that, a sheet of 208 by 218 colours named in
//! `pencil::PALETTE`. It draws and decides nothing: no clock, no file, and
//! nothing of the garden's life hangs on a drawing, so it may count with
//! floats where the engine may not.
#![forbid(unsafe_code)]

pub use today::call;

pub mod apple;
pub mod below;
pub mod gnome;
pub mod look;
pub mod low;
pub mod pencil;
pub mod plants;
pub mod scene;
pub mod shapes;
pub mod today;
pub mod wild;
pub mod window;
pub mod wood;

/// What a leaf belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Kind {
    Under,
    Oak,
    Hornbeam,
    Ash,
    Maple,
    Beech,
    Birch,
    Aspen,
    Hazel,
    Hawthorn,
    Blackthorn,
    Elder,
    Bramble,
    Holly,
    Pine,
    Spruce,
    Fir,
    Yew,
    Ginkgo,
}

impl Kind {
    pub const ALL: [Kind; 19] = [
        Kind::Under, Kind::Oak, Kind::Hornbeam, Kind::Ash, Kind::Maple, Kind::Beech, Kind::Birch, Kind::Aspen, Kind::Hazel, Kind::Hawthorn,
        Kind::Blackthorn, Kind::Elder, Kind::Bramble, Kind::Holly, Kind::Pine, Kind::Spruce, Kind::Fir, Kind::Yew, Kind::Ginkgo,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Kind::Under => "undergrowth",
            Kind::Oak => "oak",
            Kind::Hornbeam => "hornbeam",
            Kind::Ash => "ash",
            Kind::Maple => "maple",
            Kind::Beech => "beech",
            Kind::Birch => "birch",
            Kind::Aspen => "aspen",
            Kind::Hazel => "hazel",
            Kind::Hawthorn => "hawthorn",
            Kind::Blackthorn => "blackthorn",
            Kind::Elder => "elder",
            Kind::Bramble => "bramble",
            Kind::Holly => "holly",
            Kind::Pine => "pine",
            Kind::Spruce => "spruce",
            Kind::Fir => "fir",
            Kind::Yew => "yew",
            Kind::Ginkgo => "ginkgo",
        }
    }

    pub fn is_pioneer(self) -> bool {
        matches!(self, Kind::Birch | Kind::Aspen)
    }

    pub fn is_tall(self) -> bool {
        matches!(self, Kind::Oak | Kind::Hornbeam | Kind::Ash | Kind::Maple | Kind::Beech)
    }
}

/// A tree of the wood, in metres; `size` is a share of its kind's own, or for an evergreen how grown it is, 0 to 1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stand {
    pub kind: Kind,
    pub x: f64,
    pub y: f64,
    pub size: f64,
    pub seed: i64,
}

/// One that came by itself; `tall` in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ginkgo {
    pub x: f64,
    pub y: f64,
    pub tall: f64,
    pub seed: i64,
}

/// Where everything stands, in metres, seen from the onion's own corner: it always grows at the right.
#[derive(Clone, Debug, PartialEq)]
pub struct Layout {
    pub seed: i64,
    /// The neighbour's meadow, two metres of it, or none.
    pub meadow: bool,
    /// How far along the pole fence the wood goes.
    pub reach: f64,
    pub trees: Vec<Stand>,
    pub evergreens: Vec<Stand>,
    /// Which of the trees have ivy.
    pub ivy: Vec<usize>,
    pub hedge: Vec<(Kind, f64)>,
    pub apple: (f64, f64),
    pub elder: (f64, f64),
    pub elder_seed: i64,
    /// Where the long grass holds oxeye daisies, and where knapweed.
    pub oxeye: (f64, f64),
    pub knapweed: (f64, f64),
    pub stone: (f64, f64),
    pub feeder: (f64, f64),
    pub bath: (f64, f64),
    pub molehills: Vec<(f64, f64)>,
    /// An ant mound of the drawing's own; the engine's nests are drawn by whoever shows them.
    pub ants: Option<(f64, f64)>,
    pub windfalls: Vec<(f64, f64)>,
    pub bugloss: Vec<(f64, usize)>,
    pub docks: Vec<f64>,
    pub clovers: Vec<(f64, f64)>,
    pub brambles: Vec<(f64, f64, i32, i32, i64)>,
    pub ferns: Vec<(f64, f64)>,
    /// The fence posts ivy climbs.
    pub posts: Vec<f64>,
    pub logs: f64,
    pub ginkgos: Vec<Ginkgo>,
    /// The wild side as it lives; without it the drawing keeps the flowers and the creatures of its sketch.
    pub wild: Option<wild::Wild>,
}
