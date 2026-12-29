use hortus::garden::{Garden, World};
fn main() {
    let arg = |k: usize, d: i64| std::env::args().nth(k).map_or(d, |n| n.parse().unwrap());
    let world = World::new(&[arg(1, 1) as u8; 32], &[0; 16], false).unwrap(); let years = arg(2, 3);
    let mut g = Garden::opened(&world, 20454).unwrap(); let mut m = [0i64; 17]; let mut peak = 0; let mut top = (0, 0); let start = std::time::Instant::now();
    for n in 0..years * 365 {
        let p = g.live(&world).unwrap(); let day = n % 365;
        for e in &p.events { m[e.deed as usize] += 1; }
        assert_eq!(Garden::from_numbers(&g.numbers()).unwrap().numbers(), g.numbers());
        let i = &g.insects; peak = peak.max(i.aphids); if arg(3, 0) == 2 { if day == 0 { top = (0, 0); } if (90..=190).contains(&day) && i.aphids > top.0 { top = (i.aphids, day); } if day == 191 { print!("{}@{} ", top.0, top.1); } }
        if day % 30 == 29 && (arg(3, 0) == 1 || arg(3, 0) == 0 && day == 209) {
            let c: Vec<String> = i.colonies.iter().filter(|c| c.place > 0).map(|c| format!("{}w{}b{}t{}f", c.workers, c.brood.iter().sum::<i64>(), c.trail >> 8, c.food)).collect();
            println!("y{} m{} aphids {} (peak {}) under {} eggs {} | ladybirds {} larvae {:?} | flew {} landed {} bird {} ants {} gaveup {} sealed {} ended {} fell {} | {}", n / 365 + 1, day / 30 + 1, i.aphids, peak, i.under, i.eggs, i.ladybirds, i.larvae, m[8], m[9], m[10], m[11], m[12], m[13], m[14], m[15], c.join(" "));
            m = [0; 17]; peak = 0;
        }
    }
    println!("{:?}", start.elapsed());
}
