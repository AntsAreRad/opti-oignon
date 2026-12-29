//! The first seeds whose plot lies as the page's drawing: the onion at the east end, the apple tree half way.
fn main() {
    let found = (0u16..4000).filter(|n| {
        let mut seed = [0; 32];
        seed[30..].copy_from_slice(&n.to_be_bytes());
        let plot = hortus::plot::Plot::drawn(&seed);
        plot.onion == 3 && plot.beds[3] % hortus::plot::WIDE == 27 && plot.crowns[0].x == 400 && plot.crowns[0].y == 525
    });
    println!("{:?}", found.take(5).collect::<Vec<_>>());
}
