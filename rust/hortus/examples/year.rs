use hortus::{garden::{Garden, World}, ground::{self, Ledger}, life::*, plot::{Kind, CELLS}};
fn main() {
    let arg = |k: usize, d: i64| std::env::args().nth(k).map_or(d, |n| n.parse().unwrap());
    let world = World::new(&[arg(1, 1) as u8; 32], &[0; 16], false).unwrap(); let years = arg(2, 3);
    let mut g = Garden::opened(&world, 20454).unwrap(); let start = std::time::Instant::now();
    let mut m = (0, Ledger::default(), [0i64; 23], [0i64; 2]);
    let lawn: Vec<usize> = (0..CELLS).filter(|c| world.plot.kind[*c] == Kind::Lawn).collect();
    let uncut: Vec<usize> = (0..CELLS).filter(|c| world.plot.kind[*c] == Kind::Uncut).collect();
    println!("lawn {} uncut {}", lawn.len(), uncut.len());
    for _ in 0..years * 365 {
        let before = g.ground.holds(); let day = g.day; let p = g.live(&world).unwrap(); let l = p.ledger;
        assert_eq!(before + l.fell, g.ground.holds() + l.to_air + l.drunk + l.down + l.over);
        assert_eq!(Garden::from_numbers(&g.numbers()).unwrap().numbers(), g.numbers());
        m.0 += 1; m.1.add(&l); for e in &p.events { m.2[e.deed as usize] += 1; if e.deed == Deed::Took { m.3[e.who / 2] += 1; } }
        if m.0 == 30 {
            let mean = |c: &[usize], f: &dyn Fn(usize) -> i64| c.iter().map(|k| f(*k)).sum::<i64>() / c.len() as i64;
            let t = &g.life.turf; let all: i64 = t.iter().map(|t| t.worms).sum(); let young: i64 = t.iter().map(|t| t.young).sum();
            println!("{} rain {:3} | lawn {:3} mm green {:3}% moss {:2}% water {:3}% | long {:3} mm | litter {:3} | worms {} + {} | came {} took {:?} shel {} fled {} died {} heir {} mown {} | fed {:?} knows {:?}", (day - 20454) % 365 / 30 + 1, m.1.fell / 768000,
                mean(&lawn, &|c| t[c].height()), mean(&lawn, &|c| t[c].green * 100 / 65536), mean(&lawn, &|c| t[c].moss * 100 / 65536), mean(&lawn, &|c| ground::moisture(Kind::Lawn, &g.ground.cells[c], 1) * 100 / 65536),
                mean(&uncut, &|c| t[c].height()), mean(&lawn, &|c| t[c].litter / 16), all, young, m.2[0], m.3, m.2[2], m.2[3], m.2[5], m.2[6], m.2[7], g.life.birds.map(|b| b.fed), g.life.birds.map(|b| b.knows));
            m = (0, Ledger::default(), [0; 23], [0; 2]);
        }
    }
    println!("{:?} for {years} years", start.elapsed());
}
