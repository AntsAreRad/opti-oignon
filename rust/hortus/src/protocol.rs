//! The garden's byte protocol: canonical JSON in, canonical JSON out, never a panic by design.
//!
//! * `engine` -- the engine's name and version, and its operations.
//! * `sky` -- the weather of up to 400 days in a row of one sky, each as the
//!   reference lists its fields, with the snow lying at the end of the first
//!   and, when asked, the rain of each quarter of an hour.
//! * `moon` -- the moon at up to 1024 Unix times.
//! * `plot` -- what each square of a garden is made of, its height, its beds.
//! * `open` -- a new garden at the midnight of a day, as one string of hex.
//! * `live` -- that garden some whole days later, with the last day's events.
//! * `look` -- that garden part of the way through its next day: what a visitor
//!   would see, square by square, and who has been there since midnight.

use alloc::string::String;
use alloc::vec::Vec;

use allium::ocj::{self, obj, refused, s, Refused, Value};

use crate::garden::{Garden, World, NUMBERS};
use crate::ground;
use crate::insects;
use crate::life::{Deed, Event, Where};
use crate::plot::{self, CELLS};
use crate::sky::{self, Sky, ONE};

const OPS: [&str; 7] = ["engine", "live", "look", "moon", "open", "plot", "sky"];
const MAX_BYTES: usize = 1 << 20;
const MAX_DAYS: i64 = 400;
const MAX_TIMES: usize = 1024;

type Answer = Result<Value, Refused>;

fn bad(detail: &str) -> Refused {
    refused("bad_request", String::from(detail))
}

fn int(request: &Value, name: &str) -> Result<i64, Refused> {
    match request.get(name) {
        Some(Value::Int(n)) => Ok(*n),
        _ => Err(bad(name)),
    }
}

fn flag(request: &Value, name: &str) -> Result<bool, Refused> {
    match request.get(name) {
        Some(Value::Bool(on)) => Ok(*on),
        None => Ok(false),
        _ => Err(bad(name)),
    }
}

fn bytes<const N: usize>(request: &Value, name: &str) -> Result<[u8; N], Refused> {
    let held = match request.get(name) {
        Some(Value::Str(text)) if ocj::is_hex(text, 2 * N) => ocj::from_hex(text),
        _ => None,
    };
    held.and_then(|held| held.try_into().ok()).ok_or_else(|| bad(name))
}

fn ints(values: &[i64]) -> Value {
    Value::Arr(values.iter().map(|value| Value::Int(*value)).collect())
}

fn op_engine() -> Answer {
    Ok(obj(alloc::vec![
        (String::from("name"), s("hortus")),
        (String::from("ops"), Value::Arr(OPS.iter().map(|op| s(op)).collect())),
        (String::from("version"), s(crate::VERSION)),
    ]))
}

fn op_sky(request: &Value) -> Answer {
    let held = Sky::new(&bytes(request, "seed")?, &bytes(request, "id")?, flag(request, "south")?);
    let held = held.ok_or_else(|| refused("engine_panic", String::from("sky table")))?;
    let (first, days) = (int(request, "from")?, int(request, "days")?);
    if !(1..=MAX_DAYS).contains(&days) || !(0..sky::DAYS_END).contains(&first) || first > sky::DAYS_END - days {
        return Err(bad("days"));
    }
    let quarters = flag(request, "quarters")?;
    let (mut rows, mut showers) = (Vec::new(), Vec::new());
    for day in first..first + days {
        let now = held.day(day).ok_or_else(|| bad("days"))?;
        rows.push(ints(&now.row()));
        if quarters {
            showers.push(ints(&held.showers(&now)));
        }
    }
    let lying = held.lying(first).ok_or_else(|| bad("days"))?;
    let mut out = alloc::vec![(String::from("days"), Value::Arr(rows)), (String::from("lying"), Value::Int(lying))];
    if quarters {
        out.push((String::from("quarters"), Value::Arr(showers)));
    }
    Ok(obj(out))
}

fn op_moon(request: &Value) -> Answer {
    let table = sky::waves().ok_or_else(|| refused("engine_panic", String::from("sine")))?;
    let times = match request.get("at") {
        Some(Value::Arr(items)) if items.len() <= MAX_TIMES => items,
        _ => return Err(bad("at")),
    };
    let mut out = Vec::new();
    for item in times {
        match item {
            // 1900 to 2200: far inside what the arguments hold.
            Value::Int(second) if (-2_208_988_800..=7_258_118_400).contains(second) => {
                let (turn, lit) = sky::moon(*second, &table);
                out.push(ints(&[turn, lit]));
            }
            _ => return Err(bad("at")),
        }
    }
    Ok(obj(alloc::vec![(String::from("moon"), Value::Arr(out))]))
}

fn world(request: &Value) -> Result<World, Refused> {
    let held = World::new(&bytes(request, "seed")?, &bytes(request, "id")?, flag(request, "south")?);
    held.ok_or_else(|| refused("engine_panic", String::from("tables")))
}

/// A garden as text: each of its numbers in four bytes, the lowest first.
fn written(garden: &Garden) -> Result<Value, Refused> {
    let mut held = Vec::with_capacity(4 * NUMBERS);
    for number in garden.numbers() {
        let small = i32::try_from(number).map_err(|_| refused("engine_panic", String::from("state")))?;
        held.extend(small.to_le_bytes());
    }
    Ok(Value::Str(ocj::hex(&held)))
}

fn read(request: &Value) -> Result<Garden, Refused> {
    let held = match request.get("state") {
        Some(Value::Str(text)) if ocj::is_hex(text, 8 * NUMBERS) => ocj::from_hex(text),
        _ => None,
    };
    let numbers: Option<Vec<i64>> = held.map(|held| {
        held.chunks_exact(4).map(|four| i64::from(i32::from_le_bytes([four[0], four[1], four[2], four[3]]))).collect()
    });
    numbers.and_then(|numbers| Garden::from_numbers(&numbers)).ok_or_else(|| bad("state"))
}

fn events(held: &[Event]) -> Value {
    Value::Arr(held.iter().map(|event| {
        let deed = match event.deed {
            Deed::Came => 0,
            Deed::Took => 1,
            Deed::Sheltered => 2,
            Deed::Fled => 3,
            Deed::Left => 4,
            Deed::Died => 5,
            Deed::Heir => 6,
            Deed::Mown => 7,
            Deed::Flew => 8,
            Deed::Landed => 9,
            Deed::TookQueen => 10,
            Deed::KilledQueen => 11,
            Deed::GaveUp => 12,
            Deed::Sealed => 13,
            Deed::Ended => 14,
            Deed::Fell => 15,
            Deed::Scythed => 16,
        };
        ints(&[event.minute, event.who as i64, deed, event.cell as i64])
    }).collect())
}

fn op_plot(request: &Value) -> Answer {
    let held = plot::Plot::drawn(&bytes(request, "seed")?);
    let kinds: Vec<i64> = held.kind.iter().map(|kind| *kind as i64).collect();
    let beds: Vec<i64> = held.beds.iter().map(|bed| *bed as i64).collect();
    Ok(obj(alloc::vec![
        (String::from("beds"), ints(&beds)),
        (String::from("height"), ints(&held.height)),
        (String::from("kind"), ints(&kinds)),
        (String::from("onion"), Value::Int(held.onion as i64)),
        (String::from("wide"), Value::Int(plot::WIDE as i64)),
    ]))
}

fn op_open(request: &Value) -> Answer {
    let garden = Garden::opened(&world(request)?, int(request, "day")?).ok_or_else(|| bad("day"))?;
    Ok(obj(alloc::vec![(String::from("state"), written(&garden)?)]))
}

fn op_live(request: &Value) -> Answer {
    let (world, mut garden, days) = (world(request)?, read(request)?, int(request, "days")?);
    if !(1..=MAX_DAYS).contains(&days) || garden.day > sky::DAYS_END - days {
        return Err(bad("days"));
    }
    let mut last = Vec::new();
    for _ in 0..days {
        last = garden.live(&world).ok_or_else(|| bad("days"))?.events;
    }
    Ok(obj(alloc::vec![
        (String::from("day"), Value::Int(garden.day)),
        (String::from("events"), events(&last)),
        (String::from("state"), written(&garden)?),
    ]))
}

fn op_look(request: &Value) -> Answer {
    let (world, mut garden, quarter) = (world(request)?, read(request)?, int(request, "quarter")?);
    if !(0..96).contains(&quarter) {
        return Err(bad("quarter"));
    }
    // The quarter under way is counted, but never the midnight that closes the day.
    let passed = garden.until(&world, (quarter as usize + 1).min(95)).ok_or_else(|| bad("day"))?;
    let of = |number: &dyn Fn(usize) -> i64| ints(&(0..CELLS).map(number).collect::<Vec<i64>>());
    let (cells, turf, kinds) = (&garden.ground.cells, &garden.life.turf, &world.plot.kind);
    let birds = garden.life.birds.iter().map(|bird| {
        let place = match bird.place {
            Where::Away => -2,
            Where::Hedge => -1,
            Where::Ground(cell) => cell as i64,
        };
        ints(&[bird.number, place, bird.fed, bird.knows, i64::from(bird.gone > 0)])
    }).collect();
    // Only nests that show: a queen alone is under the ground, and nobody sees her.
    let small = &garden.insects;
    let nests = small.colonies.iter().zip(&small.above).filter(|(nest, _)| nest.place > 0 && nest.workers > 0).map(|(nest, above)| {
        ints(&[nest.cell() as i64, nest.workers, *above, nest.trail >> 8])
    }).collect();
    let queens = small.queens.iter().map(|queen| queen.cell as i64).collect::<Vec<i64>>();
    Ok(obj(alloc::vec![
        (String::from("ants"), Value::Arr(nests)),
        (String::from("aphids"), Value::Int(small.aphids)),
        (String::from("birds"), Value::Arr(birds)),
        (String::from("day"), Value::Int(garden.day)),
        (String::from("elder"), Value::Int(insects::elder(&world.plot) as i64)),
        (String::from("events"), events(&passed.events)),
        (String::from("green"), of(&|k| turf[k].green * 100 / ONE)),
        (String::from("height"), of(&|k| turf[k].height())),
        (String::from("ladybirds"), Value::Int(small.ladybirds)),
        (String::from("moss"), of(&|k| turf[k].moss * 100 / ONE)),
        (String::from("pond"), of(&|k| cells[k].pond / 100)),
        (String::from("queens"), ints(&queens)),
        (String::from("snow"), of(&|k| cells[k].snow / 100)),
        // The bare face of the earth: 0 bone dry, 100 when it has drained, more when it shines.
        (String::from("wet"), of(&|k| ground::moisture(kinds[k], &cells[k], 0) * 100 / ONE)),
        (String::from("worms"), of(&|k| turf[k].worms)),
    ]))
}

fn answer(data: &[u8]) -> Answer {
    if data.len() > MAX_BYTES {
        return Err(bad("size"));
    }
    let request = ocj::parse(data, false)?;
    match request.get("op") {
        Some(Value::Str(op)) => match op.as_str() {
            "engine" => op_engine(),
            "live" => op_live(&request),
            "look" => op_look(&request),
            "moon" => op_moon(&request),
            "open" => op_open(&request),
            "plot" => op_plot(&request),
            "sky" => op_sky(&request),
            _ => Err(refused("unknown_op", String::from("op"))),
        },
        _ => Err(bad("op")),
    }
}

/// Answer one request.
pub fn call(data: &[u8]) -> Vec<u8> {
    let answered = answer(data).and_then(|value| ocj::emit(&value));
    answered.unwrap_or_else(|refusal| {
        let said = obj(alloc::vec![
            (String::from("detail"), Value::Str(refusal.detail)),
            (String::from("refused"), s(refusal.code)),
        ]);
        ocj::emit(&said).unwrap_or_default()
    })
}
