//! Draws a layout read from a file and writes the sheet's colours: `parity LAYOUT SEASON OUT`.
use hortus_view::{look::Look, pencil::PALETTE, scene::compose, Kind, Layout, Stand};
fn main() {
    let arg: Vec<String> = std::env::args().skip(1).collect();
    let text = std::fs::read_to_string(&arg[0]).expect("the layout");
    let row = |name: &str| -> Vec<Vec<String>> {
        text.lines().filter_map(|line| line.strip_prefix(name)?.strip_prefix(' ').map(|rest| rest.split(' ').map(String::from).collect())).collect()
    };
    let num = |s: &String| s.parse::<f64>().expect("a number");
    let whole = |s: &String| s.parse::<i64>().expect("a whole number");
    let kind = |s: &String| if s == "hollybush" { Kind::Holly } else { *Kind::ALL.iter().find(|kind| kind.name() == s).expect("a kind") };
    let two = |name: &str| row(name).iter().map(|r| (num(&r[0]), num(&r[1]))).collect::<Vec<_>>();
    let ones = |name: &str| row(name).iter().map(|r| num(&r[0])).collect::<Vec<_>>();
    let stands = |name: &str| row(name).iter().map(|r| Stand { kind: kind(&r[0]), x: num(&r[1]), y: num(&r[2]), size: num(&r[3]), seed: whole(&r[4]) }).collect::<Vec<_>>();
    let plot = Layout {
        seed: whole(&row("seed")[0][0]), meadow: ones("meadow")[0] > 0.0, reach: ones("reach")[0], trees: stands("tree"), evergreens: stands("green"),
        ivy: ones("ivy").iter().map(|n| *n as usize).collect(), hedge: row("hedge").iter().map(|r| (kind(&r[0]), num(&r[1]))).collect(),
        apple: two("apple")[0], elder: two("elder")[0], elder_seed: whole(&row("elder_seed")[0][0]), oxeye: two("band")[0], knapweed: two("knap")[0],
        stone: two("stone")[0], feeder: two("feeder")[0], bath: two("bath")[0], molehills: two("hill"), ants: two("ants").first().copied(),
        windfalls: if arg[1] == "winter" || arg[1] == "spring" { vec![] } else { two("fall") },
        bugloss: two("path").iter().map(|(x, n)| (*x, *n as usize)).collect(), docks: ones("dock"), clovers: two("clover"),
        brambles: row("bramble").iter().map(|r| (num(&r[0]), num(&r[1]), whole(&r[2]) as i32, whole(&r[3]) as i32, whole(&r[4]))).collect(),
        ferns: two("fern"), posts: ones("post"), logs: ones("logs")[0], ginkgos: vec![],
        wild: None,
    };
    let start = std::time::Instant::now();
    match compose(&plot, &Look::drawn(&arg[1])) {
        Err(why) => println!("crowded: {why:?}"),
        Ok(sheet) => {
            let bytes: Vec<u8> = sheet.pixels().iter().flat_map(|key| PALETTE[*key as usize].0.to_be_bytes()[1..].to_vec()).collect();
            std::fs::write(&arg[2], bytes).expect("the sheet");
            println!("drawn in {:?}", start.elapsed());
        }
    }
}
