//! Small models of each family, for the suites that play one against the other.
#![allow(dead_code)]
use std::path::PathBuf;

use crate::made::{array, chances, text, Made, Tensors};

/// Every byte, and a control word.
pub const WORDS: usize = 257;
pub const WIDTH: usize = 24;

/// A small model of this family. Its first 39 words are a letter each, from 0 to V, the next a control word, `<0>`; the
/// others are the bytes that are left, which it awaits the same whatever it read.
pub fn small(family: &str) -> (Made, Tensors) {
    let letters: Vec<String> = (0..39u8).map(|at| char::from(b'0' + at).into()).collect();
    of_words(family, &letters, &["<0>"])
}

/// The same with these words, as the file of a vocabulary writes them, then these control words, then all other bytes.
pub fn of_words(family: &str, plain: &[String], control: &[&str]) -> (Made, Tensors) {
    // As the files write them: a byte that shows is itself, the others are given letters from 256 on.
    let mut next = 0x100u32;
    let bytes: Vec<String> = (0..=255u32).map(|byte| {
        let shows = matches!(byte, 0x21..=0x7e | 0xa1..=0xac | 0xae..=0xff);
        let point = if shows { byte } else { next += 1; next - 1 };
        char::from_u32(point).unwrap().to_string()
    }).filter(|byte| !plain.contains(byte)).collect();
    let known = plain.len() + control.len();
    let words = known + bytes.len();
    // A head of qwen2 is always its share of the width.
    let (heads, shared, head, inner) = if family == "qwen2" { (3usize, 1usize, 8usize, 20usize) } else { (4, 2, 8, 20) };
    let (gemma, muse) = (family == "gemma3", family == "muse-glimmer");
    let mut chance = chances();
    let mut tensors: Tensors = Vec::new();
    let mut put = |name: String, width: usize, rows: usize| {
        // What a state loses at each word is below none.
        let fades = name.ends_with("ssm_a");
        tensors.push((name, width, (0..width * rows).map(|_| if fades { -0.5 - chance().abs() } else { chance() }).collect()));
    };
    put("token_embd.weight".into(), WIDTH, words);
    put("output_norm.weight".into(), WIDTH, 1);
    if muse {
        put("output.weight".into(), WIDTH, words);
    }
    // Its first three layers sum up, the fourth looks: `whole` is how its newer files hold their matrices, two in one.
    let (sums, whole) = (family.starts_with("qwen35"), family.ends_with("whole"));
    // A summary of a width no card knows.
    let summed = if family.ends_with("narrow") { 4 } else { 2 };
    let mixes = family.contains("moe");
    let family = if sums && mixes { "qwen35moe" } else if sums { "qwen35" } else { family };
    let layers = if sums { 6 } else if gemma || muse { 5 } else { 2 };
    let mut wholes = vec![("block_count", layers), ("context_length", 4096), ("embedding_length", WIDTH)];
    for at in 0..layers {
        let mut layer = vec![("attn_norm.weight", WIDTH, 1)];
        if family == "mamba" {
            layer.extend([
                ("ssm_in.weight", WIDTH, 4 * WIDTH), ("ssm_conv1d.weight", 4, 2 * WIDTH), ("ssm_conv1d.bias", 2 * WIDTH, 1), ("ssm_x.weight", 2 * WIDTH, 2 + 2 * 16),
                ("ssm_dt.weight", 2, 2 * WIDTH), ("ssm_dt.bias", 2 * WIDTH, 1), ("ssm_a", 16, 2 * WIDTH), ("ssm_d", 2 * WIDTH, 1), ("ssm_out.weight", 2 * WIDTH, WIDTH),
            ]);
        } else if sums && (at + 1) % 4 != 0 {
            // Two heads of sixteen on one, or four of eight on two: 64 numbers go through the window, 32 are the gate's.
            if whole {
                layer.extend([("attn_qkv_gate.weight", WIDTH, 96), ("ssm_beta_alpha.weight", WIDTH, 2 * summed)]);
            } else {
                layer.extend([("attn_qkv.weight", WIDTH, 64), ("attn_gate.weight", WIDTH, 32), ("ssm_beta.weight", WIDTH, summed), ("ssm_alpha.weight", WIDTH, summed)]);
            }
            layer.extend([("ssm_conv1d.weight", 4, 64), ("ssm_dt.bias", summed, 1), ("ssm_a", summed, 1), ("ssm_norm.weight", 32 / summed, 1), ("ssm_out.weight", 32, WIDTH)]);
        } else {
            layer.extend([
                ("attn_q.weight", WIDTH, if sums { 2 } else { 1 } * head * heads), ("attn_k.weight", WIDTH, head * shared), ("attn_v.weight", WIDTH, head * shared), ("attn_output.weight", head * heads, WIDTH),
            ]);
        }
        if family != "mamba" {
            layer.extend([(if sums { "post_attention_norm.weight" } else { "ffn_norm.weight" }, WIDTH, 1), ("ffn_gate_inp.weight", WIDTH, 6)].into_iter().take(if mixes { 2 } else { 1 }));
            // Six inner layers of ten numbers in each tensor, and one that all words share.
            layer.extend(match (mixes, whole) {
                (false, _) => vec![("ffn_gate.weight", WIDTH, inner), ("ffn_up.weight", WIDTH, inner), ("ffn_down.weight", inner, WIDTH)],
                (true, true) => vec![("ffn_gate_up_exps.weight", WIDTH, 20 * 6), ("ffn_down_exps.weight", 10, WIDTH * 6)],
                (true, false) => vec![("ffn_gate_exps.weight", WIDTH, 10 * 6), ("ffn_up_exps.weight", WIDTH, 10 * 6), ("ffn_down_exps.weight", 10, WIDTH * 6)],
            });
            if mixes && sums {
                layer.extend([("ffn_gate_shexp.weight", WIDTH, 12), ("ffn_up_shexp.weight", WIDTH, 12), ("ffn_down_shexp.weight", 12, WIDTH), ("ffn_gate_inp_shexp.weight", WIDTH, 1)]);
            }
        }
        if family == "qwen2" {
            layer.extend([("attn_q.bias", head * heads, 1), ("attn_k.bias", head * shared, 1), ("attn_v.bias", head * shared, 1)]);
        }
        if gemma || muse {
            layer.extend([("post_attention_norm.weight", WIDTH, 1), ("post_ffw_norm.weight", WIDTH, 1)]);
        }
        if muse {
            layer.push(("attn_gate.weight", WIDTH, head * heads));
        }
        if family == "qwen3" || family == "qwen3moe" || gemma || muse || sums && (at + 1) % 4 == 0 {
            layer.extend([("attn_q_norm.weight", head, 1), ("attn_k_norm.weight", head, 1)]);
        }
        layer.into_iter().for_each(|(part, width, rows)| put(format!("blk.{at}.{part}"), width, rows));
    }
    let mut made = Made::new().with("general.architecture", 8, &text(family.as_bytes()));
    if family == "mamba" {
        wholes.extend([("ssm.conv_kernel", 4), ("ssm.inner_size", 2 * WIDTH), ("ssm.state_size", 16), ("ssm.time_step_rank", 2)]);
    } else {
        wholes.extend([("feed_forward_length", inner), ("attention.head_count", heads), ("attention.head_count_kv", shared), ("attention.key_length", head), ("attention.value_length", head)]);
        made = made.with(&format!("{family}.rope.freq_base"), 6, &10_000f32.to_le_bytes());
    }
    if mixes {
        wholes.extend([("expert_count", 6), ("expert_used_count", 3), ("expert_feed_forward_length", 10)]);
    }
    if mixes && sums {
        wholes.push(("expert_shared_feed_forward_length", 12));
    }
    if sums {
        // Six of the eight numbers of a head turn, two for each of the places what is seen has: when, how far down, how far across.
        wholes.extend([("ssm.conv_kernel", 4), ("ssm.inner_size", 32), ("ssm.state_size", 32 / summed), ("ssm.time_step_rank", summed), ("ssm.group_count", summed / 2), ("full_attention_interval", 4), ("rope.dimension_count", 6)]);
        let parts: Vec<u8> = [1i32, 1, 1, 0].into_iter().flat_map(i32::to_le_bytes).collect();
        made = made.with(&format!("{family}.rope.dimension_sections"), 9, &array(5, 4, &parts));
    }
    if gemma || muse {
        wholes.push(("attention.sliding_window", 9));
        made = made.with(&format!("{family}.rope.freq_base_swa"), 6, &500f32.to_le_bytes());
    }
    if gemma {
        // Every third layer looks at all; places are four times closer.
        wholes.push(("attention.sliding_window_pattern", 3));
        made = made.with("gemma3.rope.scaling.type", 8, &text(b"linear")).with("gemma3.rope.scaling.factor", 6, &4f32.to_le_bytes());
    }
    if muse {
        made = made.with("muse-glimmer.logit_scale", 6, &0.7f32.to_le_bytes()).with("muse-glimmer.final_logit_softcapping", 6, &3f32.to_le_bytes());
    }
    for (key, whole) in wholes {
        made = made.with(&format!("{family}.{key}"), 4, &(whole as u32).to_le_bytes());
    }
    made = made.with(&format!("{family}.attention.layer_norm_rms_epsilon"), 6, &1e-6f32.to_le_bytes());
    let tokens: Vec<u8> = plain.iter().map(String::as_str).chain(control.iter().copied()).chain(bytes.iter().map(String::as_str)).flat_map(|word| text(word.as_bytes())).collect();
    let kinds: Vec<u8> = plain.iter().map(|_| 1i32).chain(control.iter().map(|_| 3)).chain(bytes.iter().map(|_| 1)).flat_map(i32::to_le_bytes).collect();
    made = made.with("tokenizer.ggml.model", 8, &text(b"gpt2")).with("tokenizer.ggml.pre", 8, &text(b"qwen2"));
    made = made.with("tokenizer.ggml.tokens", 9, &array(8, words as u64, &tokens)).with("tokenizer.ggml.token_type", 9, &array(5, words as u64, &kinds));
    made = made.with("tokenizer.ggml.merges", 9, &array(8, 0, &[])).with("tokenizer.ggml.eos_token_id", 4, &3u32.to_le_bytes());
    for (name, width, numbers) in &mut tensors {
        if ["token_embd.weight", "output.weight"].contains(&name.as_str()) {
            numbers[known * *width..].fill(0.0);
        }
    }
    (made, tensors)
}

pub fn file(family: &str) -> PathBuf {
    let (made, tensors) = small(family);
    made.model(&tensors, |_| 0)
}

/// The file that sees for a small model: two ways to turn a picture into words of its width.
pub fn eyes(kind: &str, width: usize) -> PathBuf {
    let (made, tensors) = eyes_of(kind, width);
    made.model(&tensors, |_| 0)
}

pub fn eyes_of(kind: &str, width: usize) -> (Made, Tensors) {
    let gemma = kind == "gemma3";
    let (wide, patch, inner) = (16usize, if gemma { 8usize } else { 16 }, 32usize);
    let mut chance = chances();
    let mut tensors: Tensors = Vec::new();
    let mut put = |name: &str, width: usize, rows: usize| tensors.push((name.into(), width, (0..width * rows).map(|_| chance()).collect()));
    put("v.patch_embd.weight", patch, patch * 3 * wide);
    if !gemma {
        put("v.patch_embd.weight.1", patch, patch * 3 * wide);
    }
    put("v.patch_embd.bias", wide, 1);
    put("v.position_embd.weight", wide, (64 / patch) * (64 / patch));
    for part in ["ln1", "ln2"] {
        put(&format!("v.blk.0.{part}.weight"), wide, 1);
        put(&format!("v.blk.0.{part}.bias"), wide, 1);
    }
    let looks = if gemma { vec![("attn_q", wide, wide), ("attn_k", wide, wide), ("attn_v", wide, wide)] } else { vec![("attn_qkv", wide, 3 * wide)] };
    for (part, from, to) in looks.into_iter().chain([("attn_out", wide, wide), ("ffn_up", wide, inner), ("ffn_down", inner, wide)]) {
        put(&format!("v.blk.0.{part}.weight"), from, to);
        put(&format!("v.blk.0.{part}.bias"), to, 1);
    }
    put("v.post_ln.weight", wide, 1);
    put("v.post_ln.bias", wide, 1);
    if gemma {
        put("mm.input_projection.weight", width, wide);
        put("mm.soft_emb_norm.weight", wide, 1);
    } else {
        for (part, from, to) in [("mm.0", 4 * wide, 4 * wide), ("mm.2", 4 * wide, width)] {
            put(&format!("{part}.weight"), from, to);
            put(&format!("{part}.bias"), to, 1);
        }
    }
    // Colours that come out as whole parts of a power of two: some eyes keep them in half precision, others do not.
    let three = |of: [f32; 3]| of.into_iter().flat_map(|one| (one / 255.0).to_le_bytes()).collect::<Vec<u8>>();
    let (mean, spread) = (three([64.0, 32.0, 0.0]), three([128.0, 64.0, 256.0]));
    let mut made = Made::new().with("general.architecture", 8, &text(b"clip")).with("clip.has_vision_encoder", 7, &[1]).with("clip.use_gelu", 7, &[1]);
    made = made.with("clip.projector_type", 8, &text(kind.as_bytes())).with("clip.vision.attention.layer_norm_epsilon", 6, &1e-6f32.to_le_bytes());
    made = made.with("clip.vision.image_mean", 9, &array(6, 3, &mean)).with("clip.vision.image_std", 9, &array(6, 3, &spread));
    for (key, whole) in [("projection_dim", width), ("image_size", 64), ("patch_size", patch), ("embedding_length", wide), ("feed_forward_length", inner), ("block_count", 1), ("attention.head_count", 2), ("spatial_merge_size", 2)] {
        made = made.with(&format!("clip.vision.{key}"), 4, &(whole as u32).to_le_bytes());
    }
    (made, tensors)
}

/// A picture in one colour, as a BMP: 24 bits a point, no other thing in it.
pub fn picture(wide: u32, high: u32, colour: [u8; 3]) -> Vec<u8> {
    let row = (wide as usize * 3).next_multiple_of(4);
    let size = row * high as usize;
    let mut out = b"BM".to_vec();
    out.extend((54 + size as u32).to_le_bytes());
    out.extend([0; 4]);
    out.extend([54, 40].into_iter().flat_map(u32::to_le_bytes));
    out.extend([wide, high].into_iter().flat_map(u32::to_le_bytes));
    out.extend([1u16, 24].into_iter().flat_map(u16::to_le_bytes));
    out.extend([0, size as u32, 2835, 2835, 0, 0].into_iter().flat_map(u32::to_le_bytes));
    for _ in 0..high {
        let from = out.len();
        (0..wide).for_each(|_| out.extend(colour));
        out.resize(from + row, 0);
    }
    out
}

/// A small model in as many files, each with some of its tensors, as the tools that cut large ones make them.
pub fn cut(family: &str, count: usize) -> Vec<PathBuf> {
    let (made, tensors) = small(family);
    let each = tensors.len().div_ceil(count);
    let said = |made: Made, at: usize| {
        made.with("split.no", 2, &(at as u16).to_le_bytes()).with("split.count", 2, &(count as u16).to_le_bytes()).with("split.tensors.count", 5, &(tensors.len() as i32).to_le_bytes())
    };
    tensors.chunks(each).enumerate().map(|(at, some)| said(if at == 0 { made.clone() } else { Made::new() }, at).model(&some.to_vec(), |_| 0)).collect()
}
