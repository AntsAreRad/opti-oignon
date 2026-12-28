//! Pictures as they are given to a model: unfolded by readers that hold no unsafe code of ours, within bounds that are
//! asked before a point is unfolded, then brought to the size it wants.
use std::hash::{BuildHasher, RandomState};
use std::io::Cursor;
use std::sync::OnceLock;

use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader, Limits};

use crate::parts::{unfit, Unfit};

/// The most points of a picture, and of one of its sides.
pub const POINTS: u64 = 1 << 26;
pub const SIDE: u32 = 1 << 15;

/// Three bytes a point, row after row from the top.
#[derive(Clone, PartialEq, Eq)]
pub struct Picture {
    pub wide: u32,
    pub high: u32,
    pub points: Vec<u8>,
}

impl Picture {
    /// A PNG, a JPEG, a GIF (its first picture), a BMP or a WebP, the way up it was taken; what lets light through is put on
    /// white, as a page would show it. Unfolding it takes no more than `most` bytes of memory.
    pub fn read(bytes: &[u8], most: u64) -> Result<Picture, Unfit> {
        let kinds = [ImageFormat::Png, ImageFormat::Jpeg, ImageFormat::Gif, ImageFormat::Bmp, ImageFormat::WebP];
        let Some(kind) = image::guess_format(bytes).ok().filter(|kind| kinds.contains(kind)) else {
            return unfit("a picture is a PNG, a JPEG, a GIF, a BMP or a WebP");
        };
        let no = |why: image::ImageError| Unfit(format!("this picture cannot be read: {why}"));
        let mut decoder = ImageReader::with_format(Cursor::new(bytes), kind).into_decoder().map_err(no)?;
        let (wide, high) = decoder.dimensions();
        if wide == 0 || high == 0 || wide > SIDE || high > SIDE || u64::from(wide) * u64::from(high) > POINTS {
            return unfit(format!("a picture of {wide} by {high} points"));
        }
        // It is held as it unfolds, then beside it as three bytes a point, or four and three where it lets light through,
        // or turned; the reader keeps no more than what is left.
        let points = u64::from(wide) * u64::from(high);
        let takes = decoder.total_bytes().saturating_mul(2).max(decoder.total_bytes().saturating_add(7 * points));
        let Some(left) = most.checked_sub(takes) else {
            return unfit(format!("a picture of {wide} by {high} points takes {takes} bytes, where {most} may be taken"));
        };
        let mut limits = Limits::default();
        limits.max_alloc = Some(decoder.total_bytes().saturating_add(left).min(16 * POINTS));
        decoder.set_limits(limits).map_err(no)?;
        let turned = decoder.orientation().map_err(no)?;
        let mut whole = DynamicImage::from_decoder(decoder).map_err(no)?;
        whole.apply_orientation(turned);
        let points = if whole.color().has_alpha() {
            let seen = whole.into_rgba8();
            let (wide, high) = seen.dimensions();
            let points = seen.pixels().flat_map(|point| {
                let [red, green, blue, seen] = point.0.map(u32::from);
                [red, green, blue].map(|one| ((one * seen + 255 * (255 - seen) + 127) / 255) as u8)
            }).collect();
            return Ok(Picture { wide, high, points });
        } else {
            whole.into_rgb8()
        };
        let (wide, high) = points.dimensions();
        Ok(Picture { wide, high, points: points.into_raw() })
    }

    /// The same for the same picture, in this process alone: no file can be made to have another's.
    pub fn mark(&self) -> String {
        static KEYS: OnceLock<[RandomState; 2]> = OnceLock::new();
        let keys = KEYS.get_or_init(|| [RandomState::new(), RandomState::new()]);
        keys.iter().map(|key| format!("{:016x}", key.hash_one((self.wide, self.high, &self.points)))).collect()
    }

    /// The picture in another size, by the bicubic filter of Pillow, to the last bit: it is what these models learned from.
    pub fn sized(&self, wide: u32, high: u32) -> Picture {
        if (wide, high) == (self.wide, self.high) || wide == 0 || high == 0 || self.points.is_empty() {
            return self.clone();
        }
        let (from, row) = (self.wide as usize * 3, wide as usize * 3);
        let across = weights(self.wide, wide);
        let mut flat = vec![0u8; row * self.high as usize];
        for (points, out) in self.points.chunks_exact(from).zip(flat.chunks_exact_mut(row)) {
            for ((first, by), out) in across.iter().zip(out.chunks_exact_mut(3)) {
                let mut sums = [HALF; 3];
                for (point, by) in points[3 * first..].chunks_exact(3).zip(by) {
                    for (sum, one) in sums.iter_mut().zip(point) {
                        *sum = sum.wrapping_add(i32::from(*one).wrapping_mul(*by));
                    }
                }
                out.iter_mut().zip(sums).for_each(|(out, sum)| *out = shown(sum));
            }
        }
        let mut points = vec![0u8; row * high as usize];
        let mut sums = vec![0i32; row];
        for ((first, by), out) in weights(self.high, high).iter().zip(points.chunks_exact_mut(row)) {
            sums.fill(HALF);
            for (line, by) in flat[first * row..].chunks_exact(row).zip(by) {
                sums.iter_mut().zip(line).for_each(|(sum, one)| *sum = sum.wrapping_add(i32::from(*one).wrapping_mul(*by)));
            }
            out.iter_mut().zip(&sums).for_each(|(out, sum)| *out = shown(*sum));
        }
        Picture { wide, high, points }
    }
}

/// Weights are whole numbers of so many bits after the point: with eight for a colour and two to add them up, they fill a word.
const BITS: u32 = 22;
const HALF: i32 = 1 << (BITS - 1);

fn shown(sum: i32) -> u8 {
    (sum >> BITS).clamp(0, 255) as u8
}

/// For each point of a new line, the first of the old one it is made of, and how much of each from there on.
fn weights(from: u32, to: u32) -> Vec<(usize, Vec<i32>)> {
    let scale = f64::from(from) / f64::from(to);
    // Made smaller, a line is seen through a wider filter, so that nothing of it is skipped.
    let wider = scale.max(1.0);
    let reach = 2.0 * wider;
    let bicubic = |far: f64| {
        let far = far.abs();
        match () {
            () if far < 1.0 => (1.5 * far - 2.5) * far * far + 1.0,
            () if far < 2.0 => (((far - 5.0) * far + 8.0) * far - 4.0) * -0.5,
            () => 0.0,
        }
    };
    (0..to).map(|at| {
        let middle = (f64::from(at) + 0.5) * scale;
        let first = (middle - reach + 0.5).max(0.0) as u32;
        let last = ((middle + reach + 0.5) as u32).min(from);
        let by: Vec<f64> = (first..last).map(|one| bicubic((f64::from(one) - middle + 0.5) * (1.0 / wider))).collect();
        let all: f64 = by.iter().sum();
        let whole = |one: f64| {
            let one = if all != 0.0 { one / all } else { one } * f64::from(1 << BITS);
            (one + if one < 0.0 { -0.5 } else { 0.5 }) as i32
        };
        (first as usize, by.into_iter().map(whole).collect())
    }).collect()
}
