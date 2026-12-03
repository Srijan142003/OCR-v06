use std::{
    env,
    fs::{self, File},
    io::Read,
    path::{Path, PathBuf},
};

use burn::{
    module::Module,
    nn::loss::CrossEntropyLossConfig,
    optim::{AdamWConfig, GradientsParams},
    store::{BurnpackStore, ModuleSnapshot},
    tensor::{Device, Int, Tensor, TensorData},
};
use ocr_core::{IMG_SIZE, NUM_CLASSES, OcrNet, char_to_idx, normalize_patch};
use rayon::prelude::*;

#[derive(Clone)]
struct Sample {
    pixels: Vec<f32>, // 32x32 normalized
    label: usize,
}

/// Fast deterministic PRNG (Xorshift64) for thread-safe Rayon augmentation
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
    fn range(&mut self, low: f32, high: f32) -> f32 {
        low + self.next_f32() * (high - low)
    }
    fn jitter(&mut self) -> f32 {
        self.range(-1.5, 1.5)
    }
}

/// Draws a soft anti-aliased line segment onto a 32x32 canvas
fn draw_line(canvas: &mut [f32], x0: f32, y0: f32, x1: f32, y1: f32, radius: f32) {
    let steps = ((x1 - x0).hypot(y1 - y0) * 3.0).ceil().max(1.0) as usize;
    for s in 0..=steps {
        let t = s as f32 / steps as f32;
        let cx = x0 + (x1 - x0) * t;
        let cy = y0 + (y1 - y0) * t;
        for y in 0..IMG_SIZE {
            for x in 0..IMG_SIZE {
                let d = (x as f32 - cx).hypot(y as f32 - cy);
                if d <= radius + 1.0 {
                    let intensity = (1.0 - (d - radius + 0.5).max(0.0)).clamp(0.0, 1.0);
                    let idx = y * IMG_SIZE + x;
                    canvas[idx] = canvas[idx].max(intensity);
                }
            }
        }
    }
}

/// Draws a soft dot/circle onto a 32x32 canvas
fn draw_dot(canvas: &mut [f32], cx: f32, cy: f32, radius: f32) {
    draw_line(canvas, cx, cy, cx, cy, radius);
}

/// Generates synthetic handwriting-style samples for the 14 punctuation & math symbols in CHARSET
fn generate_symbol_samples(per_symbol: usize) -> Vec<Sample> {
    let symbols: &[u8] = b"+-*/=()[]{}.,:;!?";
    symbols
        .par_iter()
        .flat_map(|&sym| {
            let label = char_to_idx(sym).unwrap();
            (0..per_symbol)
                .map(|i| {
                    let mut rng = Rng::new((sym as u64) * 1_000_003 + i as u64 + 7);
                    let mut canvas = vec![0.0f32; IMG_SIZE * IMG_SIZE];
                    let r = rng.range(1.1, 2.0);

                    match sym {
                        b'+' => {
                            let (x0, y0, x1, y1) = (16.0 + rng.jitter(), 7.0 + rng.jitter(), 16.0 + rng.jitter(), 25.0 + rng.jitter());
                            draw_line(&mut canvas, x0, y0, x1, y1, r);
                            let (x0, y0, x1, y1) = (7.0 + rng.jitter(), 16.0 + rng.jitter(), 25.0 + rng.jitter(), 16.0 + rng.jitter());
                            draw_line(&mut canvas, x0, y0, x1, y1, r);
                        }
                        b'-' => {
                            let (x0, y0, x1, y1) = (7.0 + rng.jitter(), 16.0 + rng.jitter(), 25.0 + rng.jitter(), 16.0 + rng.jitter());
                            draw_line(&mut canvas, x0, y0, x1, y1, r);
                        }
                        b'*' => {
                            let (x0, y0, x1, y1) = (16.0 + rng.jitter(), 7.0 + rng.jitter(), 16.0 + rng.jitter(), 25.0 + rng.jitter());
                            draw_line(&mut canvas, x0, y0, x1, y1, r * 0.9);
                            let (x0, y0, x1, y1) = (8.0 + rng.jitter(), 11.0 + rng.jitter(), 24.0 + rng.jitter(), 21.0 + rng.jitter());
                            draw_line(&mut canvas, x0, y0, x1, y1, r * 0.9);
                            let (x0, y0, x1, y1) = (24.0 + rng.jitter(), 11.0 + rng.jitter(), 8.0 + rng.jitter(), 21.0 + rng.jitter());
                            draw_line(&mut canvas, x0, y0, x1, y1, r * 0.9);
                        }
                        b'/' => {
                            let (x0, y0, x1, y1) = (23.0 + rng.jitter(), 6.0 + rng.jitter(), 9.0 + rng.jitter(), 26.0 + rng.jitter());
                            draw_line(&mut canvas, x0, y0, x1, y1, r);
                        }
                        b'=' => {
                            let (x0, y0, x1, y1) = (7.0 + rng.jitter(), 12.0 + rng.jitter(), 25.0 + rng.jitter(), 12.0 + rng.jitter());
                            draw_line(&mut canvas, x0, y0, x1, y1, r);
                            let (x0, y0, x1, y1) = (7.0 + rng.jitter(), 20.0 + rng.jitter(), 25.0 + rng.jitter(), 20.0 + rng.jitter());
                            draw_line(&mut canvas, x0, y0, x1, y1, r);
                        }
                        b'(' => {
                            let (x0, y0, x1, y1) = (20.0 + rng.jitter(), 6.0 + rng.jitter(), 13.0 + rng.jitter(), 16.0 + rng.jitter());
                            draw_line(&mut canvas, x0, y0, x1, y1, r);
                            let (x0, y0, x1, y1) = (13.0 + rng.jitter(), 16.0 + rng.jitter(), 20.0 + rng.jitter(), 26.0 + rng.jitter());
                            draw_line(&mut canvas, x0, y0, x1, y1, r);
                        }
                        b')' => {
                            let (x0, y0, x1, y1) = (12.0 + rng.jitter(), 6.0 + rng.jitter(), 19.0 + rng.jitter(), 16.0 + rng.jitter());
                            draw_line(&mut canvas, x0, y0, x1, y1, r);
                            let (x0, y0, x1, y1) = (19.0 + rng.jitter(), 16.0 + rng.jitter(), 12.0 + rng.jitter(), 26.0 + rng.jitter());
                            draw_line(&mut canvas, x0, y0, x1, y1, r);
                        }
                        b'[' => {
                            let (x0, y0, x1, y1) = (19.0 + rng.jitter(), 6.0 + rng.jitter(), 13.0 + rng.jitter(), 6.0 + rng.jitter());
                            draw_line(&mut canvas, x0, y0, x1, y1, r);
                            let (x0, y0, x1, y1) = (13.0 + rng.jitter(), 6.0 + rng.jitter(), 13.0 + rng.jitter(), 26.0 + rng.jitter());
                            draw_line(&mut canvas, x0, y0, x1, y1, r);
                            let (x0, y0, x1, y1) = (13.0 + rng.jitter(), 26.0 + rng.jitter(), 19.0 + rng.jitter(), 26.0 + rng.jitter());
                            draw_line(&mut canvas, x0, y0, x1, y1, r);
                        }
                        b']' => {
                            let (x0, y0, x1, y1) = (13.0 + rng.jitter(), 6.0 + rng.jitter(), 19.0 + rng.jitter(), 6.0 + rng.jitter());
                            draw_line(&mut canvas, x0, y0, x1, y1, r);
                            let (x0, y0, x1, y1) = (19.0 + rng.jitter(), 6.0 + rng.jitter(), 19.0 + rng.jitter(), 26.0 + rng.jitter());
                            draw_line(&mut canvas, x0, y0, x1, y1, r);
                            let (x0, y0, x1, y1) = (19.0 + rng.jitter(), 26.0 + rng.jitter(), 13.0 + rng.jitter(), 26.0 + rng.jitter());
                            draw_line(&mut canvas, x0, y0, x1, y1, r);
                        }
                        b'{' => {
                            let (x0, y0, x1, y1) = (20.0 + rng.jitter(), 6.0 + rng.jitter(), 15.0 + rng.jitter(), 11.0 + rng.jitter());
                            draw_line(&mut canvas, x0, y0, x1, y1, r);
                            let (x0, y0, x1, y1) = (15.0 + rng.jitter(), 11.0 + rng.jitter(), 12.0 + rng.jitter(), 16.0 + rng.jitter());
                            draw_line(&mut canvas, x0, y0, x1, y1, r);
                            let (x0, y0, x1, y1) = (12.0 + rng.jitter(), 16.0 + rng.jitter(), 15.0 + rng.jitter(), 21.0 + rng.jitter());
                            draw_line(&mut canvas, x0, y0, x1, y1, r);
                            let (x0, y0, x1, y1) = (15.0 + rng.jitter(), 21.0 + rng.jitter(), 20.0 + rng.jitter(), 26.0 + rng.jitter());
                            draw_line(&mut canvas, x0, y0, x1, y1, r);
                        }
                        b'}' => {
                            let (x0, y0, x1, y1) = (12.0 + rng.jitter(), 6.0 + rng.jitter(), 17.0 + rng.jitter(), 11.0 + rng.jitter());
                            draw_line(&mut canvas, x0, y0, x1, y1, r);
                            let (x0, y0, x1, y1) = (17.0 + rng.jitter(), 11.0 + rng.jitter(), 20.0 + rng.jitter(), 16.0 + rng.jitter());
                            draw_line(&mut canvas, x0, y0, x1, y1, r);
                            let (x0, y0, x1, y1) = (20.0 + rng.jitter(), 16.0 + rng.jitter(), 17.0 + rng.jitter(), 21.0 + rng.jitter());
                            draw_line(&mut canvas, x0, y0, x1, y1, r);
                            let (x0, y0, x1, y1) = (17.0 + rng.jitter(), 21.0 + rng.jitter(), 12.0 + rng.jitter(), 26.0 + rng.jitter());
                            draw_line(&mut canvas, x0, y0, x1, y1, r);
                        }
                        b'.' => {
                            let (cx, cy) = (16.0 + rng.jitter(), 23.0 + rng.jitter());
                            draw_dot(&mut canvas, cx, cy, r + 0.6);
                        }
                        b',' => {
                            let (cx, cy) = (16.0 + rng.jitter(), 21.0 + rng.jitter());
                            draw_dot(&mut canvas, cx, cy, r + 0.4);
                            let (x0, y0, x1, y1) = (16.0 + rng.jitter(), 21.0 + rng.jitter(), 13.0 + rng.jitter(), 27.0 + rng.jitter());
                            draw_line(&mut canvas, x0, y0, x1, y1, r * 0.85);
                        }
                        b':' => {
                            let (cx, cy) = (16.0 + rng.jitter(), 11.0 + rng.jitter());
                            draw_dot(&mut canvas, cx, cy, r + 0.4);
                            let (cx, cy) = (16.0 + rng.jitter(), 22.0 + rng.jitter());
                            draw_dot(&mut canvas, cx, cy, r + 0.4);
                        }
                        b';' => {
                            let (cx, cy) = (16.0 + rng.jitter(), 11.0 + rng.jitter());
                            draw_dot(&mut canvas, cx, cy, r + 0.4);
                            let (cx, cy) = (16.0 + rng.jitter(), 21.0 + rng.jitter());
                            draw_dot(&mut canvas, cx, cy, r + 0.4);
                            let (x0, y0, x1, y1) = (16.0 + rng.jitter(), 21.0 + rng.jitter(), 13.0 + rng.jitter(), 27.0 + rng.jitter());
                            draw_line(&mut canvas, x0, y0, x1, y1, r * 0.85);
                        }
                        b'!' => {
                            let (x0, y0, x1, y1) = (16.0 + rng.jitter(), 6.0 + rng.jitter(), 16.0 + rng.jitter(), 19.0 + rng.jitter());
                            draw_line(&mut canvas, x0, y0, x1, y1, r);
                            let (cx, cy) = (16.0 + rng.jitter(), 25.0 + rng.jitter());
                            draw_dot(&mut canvas, cx, cy, r + 0.4);
                        }
                        b'?' => {
                            let (x0, y0, x1, y1) = (11.0 + rng.jitter(), 9.0 + rng.jitter(), 16.0 + rng.jitter(), 6.0 + rng.jitter());
                            draw_line(&mut canvas, x0, y0, x1, y1, r);
                            let (x0, y0, x1, y1) = (16.0 + rng.jitter(), 6.0 + rng.jitter(), 21.0 + rng.jitter(), 10.0 + rng.jitter());
                            draw_line(&mut canvas, x0, y0, x1, y1, r);
                            let (x0, y0, x1, y1) = (21.0 + rng.jitter(), 10.0 + rng.jitter(), 16.0 + rng.jitter(), 16.0 + rng.jitter());
                            draw_line(&mut canvas, x0, y0, x1, y1, r);
                            let (x0, y0, x1, y1) = (16.0 + rng.jitter(), 16.0 + rng.jitter(), 16.0 + rng.jitter(), 19.0 + rng.jitter());
                            draw_line(&mut canvas, x0, y0, x1, y1, r);
                            let (cx, cy) = (16.0 + rng.jitter(), 25.0 + rng.jitter());
                            draw_dot(&mut canvas, cx, cy, r + 0.4);
                        }
                        _ => {}
                    }

                    Sample {
                        pixels: canvas,
                        label,
                    }
                })
                .collect::<Vec<_>>()
        })
        .collect()
}

/// Applies random rotation, shear, scale, morphological stroke thickness jitter, and pixel noise.
fn augment_patch(src: &[f32], seed: u64) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    let angle = rng.range(-0.26, 0.26); // +-15 deg
    let shear = rng.range(-0.25, 0.25); // slant jitter
    let scale = rng.range(0.82, 1.15);
    let shift_x = rng.range(-2.5, 2.5);
    let shift_y = rng.range(-2.5, 2.5);

    let (sin_a, cos_a) = angle.sin_cos();
    let half = (IMG_SIZE as f32) * 0.5;
    let mut warped = vec![0.0f32; IMG_SIZE * IMG_SIZE];

    for y in 0..IMG_SIZE {
        for x in 0..IMG_SIZE {
            let dx = (x as f32 - half - shift_x) / scale;
            let dy = (y as f32 - half - shift_y) / scale;
            let sx = cos_a * dx + sin_a * dy - shear * dy + half;
            let sy = -sin_a * dx + cos_a * dy + half;

            if sx >= 0.0 && sx < (IMG_SIZE - 1) as f32 && sy >= 0.0 && sy < (IMG_SIZE - 1) as f32 {
                let x0 = sx.floor() as usize;
                let y0 = sy.floor() as usize;
                let wx = sx - x0 as f32;
                let wy = sy - y0 as f32;

                let v00 = src[y0 * IMG_SIZE + x0];
                let v01 = src[y0 * IMG_SIZE + x0 + 1];
                let v10 = src[(y0 + 1) * IMG_SIZE + x0];
                let v11 = src[(y0 + 1) * IMG_SIZE + x0 + 1];

                warped[y * IMG_SIZE + x] = (1.0 - wy) * ((1.0 - wx) * v00 + wx * v01)
                    + wy * ((1.0 - wx) * v10 + wx * v11);
            }
        }
    }

    // Random morphological dilation (thick pen) or erosion (thin pen)
    let morph_mode = rng.next_u64() % 4;
    let mut out = warped.clone();
    if morph_mode == 1 || morph_mode == 2 {
        for y in 1..(IMG_SIZE - 1) {
            for x in 1..(IMG_SIZE - 1) {
                let mut acc = warped[y * IMG_SIZE + x];
                for dy in -1isize..=1 {
                    for dx in -1isize..=1 {
                        let v = warped[(y as isize + dy) as usize * IMG_SIZE + (x as isize + dx) as usize];
                        acc = if morph_mode == 1 { acc.max(v * 0.85) } else { acc.min(v) };
                    }
                }
                out[y * IMG_SIZE + x] = acc;
            }
        }
    }

    // Mild Gaussian-like speckle + cutout robustness
    for px in &mut out {
        if rng.next_f32() < 0.03 {
            *px = (*px + rng.range(-0.15, 0.25)).clamp(0.0, 1.0);
        }
    }
    out
}

/// Loads uncompressed EMNIST IDX3 images + IDX1 labels (with EMNIST transpose fix)
fn load_emnist_idx(images_path: &Path, labels_path: &Path, ascii_map: &[u8]) -> Vec<Sample> {
    let mut img_buf = Vec::new();
    let mut lbl_buf = Vec::new();
    File::open(images_path)
        .expect("Failed to open IDX images file")
        .read_to_end(&mut img_buf)
        .unwrap();
    File::open(labels_path)
        .expect("Failed to open IDX labels file")
        .read_to_end(&mut lbl_buf)
        .unwrap();

    let count = u32::from_be_bytes(img_buf[4..8].try_into().unwrap()) as usize;
    let rows = u32::from_be_bytes(img_buf[8..12].try_into().unwrap()) as usize;
    let cols = u32::from_be_bytes(img_buf[12..16].try_into().unwrap()) as usize;
    let plane = rows * cols;

    (0..count)
        .into_par_iter()
        .filter_map(|i| {
            let raw_lbl = lbl_buf[8 + i] as usize;
            let ascii = *ascii_map.get(raw_lbl)?;
            let mapped_idx = char_to_idx(ascii)?;

            let offset = 16 + i * plane;
            let mut transposed = vec![0.0f32; plane];
            for r in 0..rows {
                for c in 0..cols {
                    transposed[c * rows + r] = img_buf[offset + r * cols + c] as f32 / 255.0;
                }
            }
            Some(Sample {
                pixels: normalize_patch(&transposed, rows, cols),
                label: mapped_idx,
            })
        })
        .collect()
}

fn emnist_byclass_map() -> Vec<u8> {
    let mut map = Vec::with_capacity(62);
    map.extend(b'0'..=b'9');
    map.extend(b'A'..=b'Z');
    map.extend(b'a'..=b'z');
    map
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let data_dir = args
        .windows(2)
        .find(|w| w[0] == "--data-dir")
        .map(|w| PathBuf::from(&w[1]))
        .unwrap_or_else(|| PathBuf::from("data"));
    let output_dir = args
        .windows(2)
        .find(|w| w[0] == "--output-dir")
        .map(|w| PathBuf::from(&w[1]))
        .unwrap_or_else(|| PathBuf::from("weights"));
    let epochs: usize = args
        .windows(2)
        .find(|w| w[0] == "--epochs")
        .and_then(|w| w[1].parse().ok())
        .unwrap_or(35);
    let batch_size: usize = 256;

    fs::create_dir_all(&output_dir).unwrap();

    #[cfg(feature = "train-cuda")]
    let device = Device::cuda(0).autodiff();
    #[cfg(not(feature = "train-cuda"))]
    let device = Device::flex().autodiff();

    println!("Initializing OCR-v06 training on device: {:?}", device);
    let map = emnist_byclass_map();

    let mut train_samples = load_emnist_idx(
        &data_dir.join("emnist-byclass-train-images-idx3-ubyte"),
        &data_dir.join("emnist-byclass-train-labels-idx1-ubyte"),
        &map,
    );
    let mut val_samples = load_emnist_idx(
        &data_dir.join("emnist-byclass-test-images-idx3-ubyte"),
        &data_dir.join("emnist-byclass-test-labels-idx1-ubyte"),
        &map,
    );

    let sym_train = generate_symbol_samples(3000);
    let sym_val = generate_symbol_samples(400);
    train_samples.extend(sym_train);
    val_samples.extend(sym_val);

    println!(
        "Loaded {} train samples and {} validation samples across {} classes.",
        train_samples.len(),
        val_samples.len(),
        NUM_CLASSES
    );

    let mut model = OcrNet::new(&device);
    let mut optim = AdamWConfig::new()
        .with_weight_decay(1e-2)
        .init();
    let criterion = CrossEntropyLossConfig::new()
        .with_smoothing(Some(0.05))
        .init(&device);

    let mut best_val_acc = 0.0f32;
    let mut indices: Vec<usize> = (0..train_samples.len()).collect();

    for epoch in 1..=epochs {
        let progress = (epoch - 1) as f64 / epochs as f64;
        let lr = 1e-5 + 0.5 * (1.5e-3 - 1e-5) * (1.0 + (std::f64::consts::PI * progress).cos());

        let mut rng = Rng::new(0x9E3779B97F4A7C15u64.wrapping_mul(epoch as u64 + 1));
        for i in (1..indices.len()).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            indices.swap(i, j);
        }

        let mut train_loss_sum = 0.0f32;
        let mut steps = 0usize;

        for chunk in indices.chunks(batch_size) {
            let b = chunk.len();
            let batch_imgs: Vec<f32> = chunk
                .par_iter()
                .enumerate()
                .flat_map(|(bi, &idx)| {
                    let seed = (epoch as u64) << 32 | (steps as u64) << 12 | (bi as u64);
                    augment_patch(&train_samples[idx].pixels, seed)
                })
                .collect();
            let batch_lbls: Vec<i64> = chunk
                .iter()
                .map(|&idx| train_samples[idx].label as i64)
                .collect();

            let x = Tensor::<4>::from_data(
                TensorData::new(batch_imgs, [b, 1, IMG_SIZE, IMG_SIZE]),
                &device,
            );
            let y = Tensor::<1, Int>::from_data(TensorData::new(batch_lbls, [b]), &device);

            let logits = model.forward(x);
            let loss = criterion.forward(logits, y);
            let loss_val: f32 = loss.clone().into_scalar();

            let grads = loss.backward();
            let grads_params = GradientsParams::from_grads(grads, &model);
            model = optim.step(lr, model, grads_params);

            train_loss_sum += loss_val;
            steps += 1;
        }

        let mut correct = 0usize;
        for chunk in val_samples.chunks(512) {
            let b = chunk.len();
            let batch_imgs: Vec<f32> = chunk.iter().flat_map(|s| s.pixels.clone()).collect();
            let x = Tensor::<4>::from_data(
                TensorData::new(batch_imgs, [b, 1, IMG_SIZE, IMG_SIZE]),
                &device,
            );
            let logits = model.valid().forward(x);
            let preds: Vec<i32> = logits.argmax(1).into_data().try_to_vec().unwrap();
            for (pred, sample) in preds.iter().zip(chunk.iter()) {
                if *pred as usize == sample.label {
                    correct += 1;
                }
            }
        }

        let val_acc = (correct as f32 / val_samples.len() as f32) * 100.0;
        println!(
            "Epoch {:02}/{:02} | LR: {:.6} | Train Loss: {:.4} | Val Acc: {:.2}%",
            epoch,
            epochs,
            lr,
            train_loss_sum / steps as f32,
            val_acc
        );

        if val_acc > best_val_acc {
            best_val_acc = val_acc;
            let save_path = output_dir.join("ocr_v06_best.bpk");
            let _ = fs::remove_file(&save_path); let mut store = BurnpackStore::from_file(&save_path);
            model
                .save_into(&mut store)
                .expect("Failed to save Burnpack checkpoint");
            println!("  -> Saved new best checkpoint ({:.2}%) to {:?}", val_acc, save_path);
        }
    }
}
