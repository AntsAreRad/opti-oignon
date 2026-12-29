//! What the wild side of some gardens does over the years, in a table: `cargo run --release --example wild [gardens] [years]`.

use hortus::flora::{kind_of, EACH, FLOWERS, PATCHES};
use hortus::garden::{Garden, World};
use hortus::life::Deed;

fn main() {
    let mut args = std::env::args().skip(1).filter_map(|n| n.parse::<i64>().ok());
    let (gardens, years) = (args.next().unwrap_or(4), args.next().unwrap_or(8));
    for own in 0..gardens {
        let world = World::new(&[own as u8 + 1; 32], &[7; 16], false).expect("tables");
        let mut garden = Garden::opened(&world, 20454).expect("day");
        for year in 0..years {
            let (mut visits, mut troops, mut nights, mut young, mut snails, mut grown, mut most) = ([0i64; 4], 0, 0, 0, 0, 0, 0);
            let (mut nested, mut slept, mut woke, mut open_days, mut worms) = (0, 0, 0, 0, 0);
            for _ in 0..365 {
                let day = garden.day;
                let told = garden.live(&world).expect("a day");
                let of = |deed, who: usize| told.events.iter().filter(|e| e.deed == deed && e.who == who).count() as i64;
                troops += of(Deed::Fruited, 44);
                nights += i64::from(of(Deed::Came, 45) > 0);
                young += i64::from(of(Deed::Came, 46) > 0);
                worms += of(Deed::Took, 45) + of(Deed::Took, 46);
                snails += of(Deed::Smashed, 47);
                grown += of(Deed::Arrived, 49);
                if of(Deed::Nested, 41) > 0 { nested = day % 365 }
                if of(Deed::Slept, 45) > 0 { slept = world.sky.place(day).unwrap_or(0) }
                if of(Deed::Woke, 45) > 0 { woke = world.sky.place(day).unwrap_or(0) }
                most = most.max(garden.pollen.workers);
                let held = garden.in_year(&world).expect("year");
                let place = world.sky.place(garden.day).expect("place");
                open_days += i64::from((0..PATCHES).any(|slot| garden.flora.open(slot, &held, place, garden.day) > 20));
                let mut noon = garden_copy(&garden);
                if noon.until(&world, 53).is_some() {
                    for one in &noon.pollen.now { (0..4).for_each(|who| visits[who] += one[who]) }
                }
            }
            let held: Vec<String> = FLOWERS.iter().enumerate().map(|(n, flower)| {
                let all: Vec<_> = garden.flora.patches[n * EACH..(n + 1) * EACH].iter().filter(|one| one.place > 0).collect();
                format!("{:.4}:{}/{}/{}", format!("{:?}", kind_of(n * EACH)), all.len(), all.iter().map(|one| one.size / 2560).sum::<i64>(), garden.flora.bank(*flower))
            }).collect();
            println!("g{own} y{year} noon{visits:?} nest{most}@{nested} q{} mine{} troops{troops} hog{nights}+{young} worms{worms} sleep{slept}-{woke} smashed{snails} snails{} sapl{grown}/{} open{open_days} aph{} worms{}",
                garden.pollen.queens, garden.pollen.females, garden.guests.snails, garden.saplings.iter().filter(|one| one.place > 0).count(), garden.insects.most, garden.life.turf.iter().map(|one| one.worms).sum::<i64>());
            println!("    {}", held.join(" "));
        }
    }
}

fn garden_copy(held: &Garden) -> Garden {
    Garden::from_numbers(&held.numbers()).expect("a garden reads back what it wrote")
}
