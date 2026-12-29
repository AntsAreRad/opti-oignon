//! One garden through a year: `year SEED YEARS OUT DAY...`, a raw sheet a day.
use hortus::garden::{Garden, World};
use hortus_view::{pencil::PALETTE, today};
fn main() {
    let arg: Vec<String> = std::env::args().skip(1).collect();
    let n = |k: usize| arg[k].parse::<i64>().expect("a number");
    let world = World::new(&[n(0) as u8; 32], &[n(0) as u8; 16], false).expect("a world");
    let mut garden = Garden::opened(&world, 20454).expect("a garden");
    (0..n(1) * 365).for_each(|_| { garden.live(&world).expect("a day"); });
    let mut days: Vec<i64> = arg[3..].iter().map(|day| day.parse().expect("a day")).collect();
    days.sort_unstable();
    let first = garden.day;
    for day in days {
        while garden.day < first + day.abs() % 1000 { garden.live(&world).expect("a day"); }
        let night = day >= 1000;
        let kept = garden.numbers();
        let quarter = if night { 92 } else { 48 };
        garden.until(&world, quarter + 1).expect("a part");
        let (year, place) = (garden.in_year(&world).expect("a year"), world.sky.place(garden.day).expect("a place"));
        garden.year = Some(year.clone());
        let start = std::time::Instant::now();
        let made = today::picture(&world, &garden, &today::look(&world, &garden, &year, place, false, night), quarter as i64);
        eprintln!("day {day} drawn in {:?}, {} apples {:?}", start.elapsed(), garden.fruit.apples, made.things.len());
        let bytes: Vec<u8> = made.pixels.iter().flat_map(|key| { let two = PALETTE[*key as usize]; (if night { two.1 } else { two.0 }).to_be_bytes()[1..].to_vec() }).collect();
        std::fs::write(format!("{}_{day}.rgb", arg[2]), bytes).expect("the sheet");
        garden = Garden::from_numbers(&kept).expect("its numbers");
    }
}
