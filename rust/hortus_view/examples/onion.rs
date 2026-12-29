//! The plot, the section and the window on some days of a garden: `onion SEED OUT DAY:QUARTER...`, raw sheets.
use hortus::garden::{Garden, World};
use hortus_view::pencil::{HIGH, NW, PALETTE};
use hortus_view::{below, today, window};

fn main() {
    let arg: Vec<String> = std::env::args().skip(1).collect();
    let seed = arg[0].parse::<u8>().expect("a seed");
    let world = World::new(&[seed; 32], &[0; 16], false).expect("a world");
    let mut garden = Garden::opened(&world, 20454).expect("a garden");
    for asked in &arg[2..] {
        let (day, quarter) = asked.split_once(':').expect("a day and a quarter");
        let (day, quarter) = (20454 + day.parse::<i64>().expect("a day"), quarter.parse::<usize>().expect("a quarter"));
        while garden.day < day { garden.live(&world).expect("a day"); }
        let kept = garden.numbers();
        garden.until(&world, quarter + 1).expect("a part");
        let (year, place) = (garden.in_year(&world).expect("a year"), world.sky.place(garden.day).expect("a place"));
        garden.year = Some(year.clone());
        let night = hortus::guests::night(&world.sky.day(garden.day).expect("a day"), quarter as i64 * 15);
        let look = today::look(&world, &garden, &year, place, false, night);
        let made = today::picture(&world, &garden, &look, quarter as i64);
        let name = asked.replace(':', "_");
        let ground = |ink: Option<u32>| ink.unwrap_or(if night { 0x2d2c2a } else { 0x3d3b38 }).to_be_bytes()[1..].to_vec();
        let plot: Vec<u8> = made.pixels.iter().flat_map(|key| ground(Some(PALETTE[*key as usize]).filter(|_| *key > 0).map(|(day, dark)| if night { dark } else { day }))).collect();
        std::fs::write(format!("{}p_{name}.rgb", arg[1]), plot).expect("the plot");
        let (dots, things) = below::drawn(&below::cut(&world, &garden, &year, place, quarter as i64, night));
        std::fs::write(format!("{}b_{name}.rgb", arg[1]), dots.into_iter().flat_map(ground).collect::<Vec<u8>>()).expect("the section");
        let (dots, _) = window::drawn(&world, &garden, &year, place, quarter, night).expect("a glass");
        std::fs::write(format!("{}w_{name}.rgb", arg[1]), dots.into_iter().flat_map(ground).collect::<Vec<u8>>()).expect("the glass");
        let told = |name: &str| made.things.iter().chain(&things).filter(|one| one.0.starts_with(name)).map(|one| format!("{one:?}")).collect::<Vec<_>>().join(" ");
        println!("{asked} {}x{} {:?}\n   {} {}", NW, HIGH, garden.onion, told("Beetle"), told("onion"));
        garden = Garden::from_numbers(&kept).expect("its numbers");
    }
}
