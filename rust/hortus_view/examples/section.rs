//! One garden's section, window and apple tree through a year: `section SEED YEARS OUT DAY...`, three raw sheets a day; a day
//! over 1000 is a night.
use hortus::garden::{Garden, World};
use hortus_view::{below, window};

fn main() {
    let arg: Vec<String> = std::env::args().skip(1).collect();
    let n = |k: usize| arg[k].parse::<i64>().expect("a number");
    let world = World::new(&[n(0) as u8; 32], &[n(0) as u8; 16], false).expect("a world");
    let mut garden = Garden::opened(&world, 20454).expect("a garden");
    (0..n(1) * 365).for_each(|_| { garden.live(&world).expect("a day"); });
    let first = garden.day;
    let mut days: Vec<i64> = arg[3..].iter().map(|day| day.parse().expect("a day")).collect();
    days.sort_by_key(|day| day % 1000);
    for day in days {
        while garden.day < first + day % 1000 { garden.live(&world).expect("a day"); }
        let (night, kept) = (day >= 1000, garden.numbers());
        let quarter = if night { 92 } else { 40 };
        garden.until(&world, quarter + 1).expect("a part");
        let (year, place) = (garden.in_year(&world).expect("a year"), world.sky.place(garden.day).expect("a place"));
        let held = below::cut(&world, &garden, &year, place, quarter as i64, night);
        let start = std::time::Instant::now();
        let (dots, things) = below::drawn(&held);
        eprintln!("day {day} in {:?}: {held:?}\n   {:?}", start.elapsed(), things.iter().map(|one| one.0).collect::<Vec<_>>());
        let bytes: Vec<u8> = dots.iter().flat_map(|dot| dot.unwrap_or(if night { 0x2d2c2a } else { 0x3d3b38 }).to_be_bytes()[1..].to_vec()).collect();
        std::fs::write(format!("{}_{day}.rgb", arg[2]), bytes).expect("the sheet");
        let (dots, things) = window::drawn(&world, &garden, &year, place, quarter, night).expect("a glass");
        eprintln!("   {:?}", things.iter().map(|one| one.0).collect::<Vec<_>>());
        let bytes: Vec<u8> = dots.iter().flat_map(|dot| dot.unwrap_or(0).to_be_bytes()[1..].to_vec()).collect();
        std::fs::write(format!("{}w_{day}.rgb", arg[2]), bytes).expect("the glass");
        let bytes: Vec<u8> = below::tree(&held).iter().flat_map(|dot| dot.unwrap_or(if night { 0x2d2c2a } else { 0x3d3b38 }).to_be_bytes()[1..].to_vec()).collect();
        std::fs::write(format!("{}t_{day}.rgb", arg[2]), bytes).expect("the tree");
        garden = Garden::from_numbers(&kept).expect("its numbers");
    }
}
