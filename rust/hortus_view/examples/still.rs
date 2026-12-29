//! The still drawing of a garden: `still SEED ID day|night OUT`, its colours to OUT.rgb and what is where to standard output.
use hortus::garden::{Garden, World};
use hortus_view::{pencil::{AIR, HIGH, NW, PALETTE}, today};
fn main() {
    let arg: Vec<String> = std::env::args().skip(1).collect();
    let hex = |held: &str| -> Vec<u8> { (0..held.len() / 2).map(|n| u8::from_str_radix(&held[2 * n..2 * n + 2], 16).expect("hex")).collect() };
    let world = World::new(&hex(&arg[0]).try_into().expect("a seed"), &hex(&arg[1]).try_into().expect("a name"), false).expect("a world");
    let garden = Garden::opened(&world, 20454).expect("a garden");
    let night = arg[2] == "night";
    let made = today::still(&world, &garden, night);
    let bytes: Vec<u8> = made.pixels.iter().flat_map(|key| {
        let (day, dark) = PALETTE[*key as usize];
        let [_, red, green, blue] = (if night { dark } else { day }).to_be_bytes();
        [red, green, blue, if *key == AIR { 0 } else { 255 }]
    }).collect();
    std::fs::write(&arg[3], bytes).expect("the drawing");
    println!("{NW} {HIGH} {}\n{}", world.plot.plan.turned, made.open);
    made.things.iter().for_each(|(name, held)| println!("{name}\t{held:?}"));
}
