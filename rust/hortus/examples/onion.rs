//! The onion's years, for the one who sets them: `onion SEED YEARS`.
use hortus::garden::{Garden, World};

fn main() {
    let arg: Vec<i64> = std::env::args().skip(1).map(|one| one.parse().expect("a number")).collect();
    let world = World::new(&[arg[0] as u8; 32], &[0; 16], false).expect("a world");
    let mut garden = Garden::opened(&world, 20454).expect("a garden");
    for _ in 0..arg[1] * 365 {
        let place = world.sky.place(garden.day).expect("a place");
        for event in garden.live(&world).expect("a day").events.iter().filter(|one| one.who == hortus::onion::ONION) {
            println!("{:4} {place:3} {:?} {:?}", garden.day - 20455, event.deed, garden.onion);
        }
    }
}
