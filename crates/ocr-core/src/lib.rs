use burn::{
    module::Module,
    nn::{
        Dropout, DropoutConfig, Linear, LinearConfig, PaddingConfig2d, Relu,
        conv::{Conv2d, Conv2dConfig},
        norm::{BatchNorm, BatchNormConfig},
        pool::{AdaptiveAvgPool2d, AdaptiveAvgPool2dConfig, MaxPool2d, MaxPool2dConfig},
    },
    tensor::{Device, Tensor, TensorData},
};

/// 0-9 (10) + A-Z (26) + a-z (26) + core math/punctuation symbols (17) = 79 classes
pub const CHARSET: &[u8] =
    b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz+-*/=()[]{}.,:;!?";
pub const NUM_CLASSES: usize = CHARSET.len();
pub const IMG_SIZE: usize = 32;

pub fn char_to_idx(c: u8) -> Option<usize> {
    CHARSET.iter().position(|&b| b == c)
}

pub fn idx_to_char(idx: usize) -> char {
    CHARSET.get(idx).map(|&b| b as char).unwrap_or('?')
}

/// EMNIST-matched normalization: aspect-preserving resize into 22x22,
/// 3x3 Gaussian anti-aliasing, and Center-of-Mass alignment inside 32x32.
pub fn normalize_patch(src: &[f32], src_w: usize, src_h: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; IMG_SIZE * IMG_SIZE];
    if src_w == 0 || src_h == 0 {
        return out;
    }

    let inner = 22.0f32;
    let max_dim = src_w.max(src_h) as f32;
    let scale = inner / max_dim;
    let dst_w = ((src_w as f32 * scale).round() as usize).clamp(1, 24);
    let dst_h = ((src_h as f32 * scale).round() as usize).clamp(1, 24);

    let step_x = (src_w as f32 / dst_w as f32).max(1.0);
    let step_y = (src_h as f32 / dst_h as f32).max(1.0);

    let mut scaled = vec![0.0f32; dst_w * dst_h];
    for y in 0..dst_h {
        let sy0 = ((y as f32 * step_y).floor() as usize).min(src_h - 1);
        let sy1 = (((y + 1) as f32 * step_y).ceil() as usize).clamp(sy0 + 1, src_h);
        for x in 0..dst_w {
            let sx0 = ((x as f32 * step_x).floor() as usize).min(src_w - 1);
            let sx1 = (((x + 1) as f32 * step_x).ceil() as usize).clamp(sx0 + 1, src_w);

            let mut max_v = 0.0f32;
            let mut sum_v = 0.0f32;
            let mut cnt = 0.0f32;
            for sy in sy0..sy1 {
                for sx in sx0..sx1 {
                    let v = src[sy * src_w + sx];
                    max_v = max_v.max(v);
                    sum_v += v;
                    cnt += 1.0;
                }
            }
            let val = if max_dim > 36.0 {
                0.65 * max_v + 0.35 * (sum_v / cnt)
            } else {
                sum_v / cnt
            };
            scaled[y * dst_w + x] = val.clamp(0.0, 1.0);
        }
    }

    // Place initially centered in 32x32
    let mut canvas = vec![0.0f32; IMG_SIZE * IMG_SIZE];
    let off_x = (IMG_SIZE - dst_w) / 2;
    let off_y = (IMG_SIZE - dst_h) / 2;
    for y in 0..dst_h {
        for x in 0..dst_w {
            canvas[(off_y + y) * IMG_SIZE + (off_x + x)] = scaled[y * dst_w + x];
        }
    }

    // Apply 3x3 Gaussian blur ([1,2,1; 2,4,2; 1,2,1] / 16) to match EMNIST stroke softness
    let mut blurred = vec![0.0f32; IMG_SIZE * IMG_SIZE];
    let k = [1.0f32, 2.0, 1.0, 2.0, 4.0, 2.0, 1.0, 2.0, 1.0];
    for y in 1..(IMG_SIZE - 1) {
        for x in 1..(IMG_SIZE - 1) {
            let mut acc = 0.0f32;
            let mut ki = 0;
            for dy in -1isize..=1 {
                for dx in -1isize..=1 {
                    let v = canvas[(y as isize + dy) as usize * IMG_SIZE + (x as isize + dx) as usize];
                    acc += v * k[ki];
                    ki += 1;
                }
            }
            blurred[y * IMG_SIZE + x] = (acc / 16.0).min(1.0);
        }
    }

    // Re-normalize peak intensity to [0, 1] and shift by Center of Mass (like MNIST/EMNIST)
    let peak = blurred.iter().cloned().fold(0.0f32, f32::max);
    if peak > 1e-4 {
        for v in &mut blurred {
            *v /= peak;
        }
    }

    let mut mass = 0.0f32;
    let mut cx = 0.0f32;
    let mut cy = 0.0f32;
    for y in 0..IMG_SIZE {
        for x in 0..IMG_SIZE {
            let w = blurred[y * IMG_SIZE + x];
            mass += w;
            cx += x as f32 * w;
            cy += y as f32 * w;
        }
    }

    if mass > 1e-4 {
        let shift_x = ((IMG_SIZE as f32 * 0.5) - (cx / mass)).round() as isize;
        let shift_y = ((IMG_SIZE as f32 * 0.5) - (cy / mass)).round() as isize;
        let shift_x = shift_x.clamp(-4, 4);
        let shift_y = shift_y.clamp(-4, 4);

        for y in 0..IMG_SIZE {
            for x in 0..IMG_SIZE {
                let sy = y as isize - shift_y;
                let sx = x as isize - shift_x;
                if sx >= 0 && sx < IMG_SIZE as isize && sy >= 0 && sy < IMG_SIZE as isize {
                    out[y * IMG_SIZE + x] = blurred[sy as usize * IMG_SIZE + sx as usize];
                }
            }
        }
        out
    } else {
        blurred
    }
}

#[derive(Clone, Debug)]
pub struct CharBox {
    pub x: usize,
    pub y: usize,
    pub w: usize,
    pub h: usize,
    pub patch: Vec<f32>,
    pub space_before: bool,
}

/// Adaptive integral-image thresholding + connected-component bounding-box segmentation.
pub fn segment_characters(gray: &[f32], w: usize, h: usize) -> Vec<CharBox> {
    if w == 0 || h == 0 || gray.len() != w * h {
        return Vec::new();
    }

    let stride = w + 1;
    let mut integral = vec![0.0f64; (h + 1) * stride];
    for y in 0..h {
        let mut row_sum = 0.0f64;
        for x in 0..w {
            row_sum += gray[y * w + x] as f64;
            integral[(y + 1) * stride + (x + 1)] = integral[y * stride + (x + 1)] + row_sum;
        }
    }

    let radius = (w.min(h) / 16).max(8);
    let mut binary = vec![0u8; w * h];
    for y in 0..h {
        let y0 = y.saturating_sub(radius);
        let y1 = (y + radius + 1).min(h);
        for x in 0..w {
            let x0 = x.saturating_sub(radius);
            let x1 = (x + radius + 1).min(w);
            let area = ((x1 - x0) * (y1 - y0)) as f64;
            let sum = integral[y1 * stride + x1]
                - integral[y0 * stride + x1]
                - integral[y1 * stride + x0]
                + integral[y0 * stride + x0];
            let local_mean = (sum / area) as f32;
            if gray[y * w + x] < (local_mean - 0.12).max(0.05) {
                binary[y * w + x] = 1;
            }
        }
    }

    let mut visited = vec![false; w * h];
    let mut raw_boxes: Vec<(usize, usize, usize, usize)> = Vec::new();
    let mut queue = Vec::new();

    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if binary[idx] == 1 && !visited[idx] {
                visited[idx] = true;
                queue.clear();
                queue.push((x, y));
                let (mut min_x, mut max_x, mut min_y, mut max_y) = (x, x, y, y);

                let mut head = 0;
                while head < queue.len() {
                    let (cx, cy) = queue[head];
                    head += 1;
                    min_x = min_x.min(cx);
                    max_x = max_x.max(cx);
                    min_y = min_y.min(cy);
                    max_y = max_y.max(cy);

                    for dy in -1isize..=1 {
                        for dx in -1isize..=1 {
                            let nx = cx as isize + dx;
                            let ny = cy as isize + dy;
                            if nx >= 0 && nx < w as isize && ny >= 0 && ny < h as isize {
                                let nidx = ny as usize * w + nx as usize;
                                if binary[nidx] == 1 && !visited[nidx] {
                                    visited[nidx] = true;
                                    queue.push((nx as usize, ny as usize));
                                }
                            }
                        }
                    }
                }

                let bw = max_x - min_x + 1;
                let bh = max_y - min_y + 1;
                if bw >= 3 && bh >= 4 && bw * bh >= 16 {
                    raw_boxes.push((min_x, min_y, bw, bh));
                }
            }
        }
    }

    // Merge vertically aligned multi-part characters (?, !, i, j, :, ;)
    let mut merged = true;
    while merged {
        merged = false;
        'outer: for i in 0..raw_boxes.len() {
            for j in (i + 1)..raw_boxes.len() {
                let (x1, y1, w1, h1) = raw_boxes[i];
                let (x2, y2, w2, h2) = raw_boxes[j];

                let cx1 = x1 as f32 + w1 as f32 * 0.5;
                let cx2 = x2 as f32 + w2 as f32 * 0.5;
                let max_w = w1.max(w2) as f32;

                let horiz_aligned = (cx1 - cx2).abs() <= max_w * 0.65;
                let top = y1.min(y2);
                let bottom = (y1 + h1).max(y2 + h2);
                let vertical_gap = if y1 + h1 < y2 {
                    y2 - (y1 + h1)
                } else if y2 + h2 < y1 {
                    y1 - (y2 + h2)
                } else {
                    0
                };
                let one_is_small = (w1 <= 24 && h1 <= 24) || (w2 <= 24 && h2 <= 24);

                if horiz_aligned && one_is_small && vertical_gap <= h1.max(h2) {
                    let left = x1.min(x2);
                    let right = (x1 + w1).max(x2 + w2);
                    raw_boxes[i] = (left, top, right - left, bottom - top);
                    raw_boxes.remove(j);
                    merged = true;
                    break 'outer;
                }
            }
        }
    }

    if raw_boxes.is_empty() {
        return Vec::new();
    }

    // Group into horizontal text lines by vertical center, then sort each line left-to-right
    raw_boxes.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

    let mut lines: Vec<Vec<(usize, usize, usize, usize)>> = Vec::new();
    for b in raw_boxes {
        let b_cy = b.1 as f32 + b.3 as f32 * 0.5;
        if let Some(last_line) = lines.last_mut() {
            let line_cy = last_line
                .iter()
                .map(|c| c.1 as f32 + c.3 as f32 * 0.5)
                .sum::<f32>()
                / last_line.len() as f32;
            let line_h = last_line.iter().map(|c| c.3).max().unwrap_or(1) as f32;
            if (b_cy - line_cy).abs() <= line_h * 0.65 {
                last_line.push(b);
                continue;
            }
        }
        lines.push(vec![b]);
    }

    let mut out = Vec::new();
    for (line_idx, line) in lines.iter_mut().enumerate() {
        line.sort_by_key(|b| b.0);

        let mut widths: Vec<f32> = line.iter().map(|b| b.2 as f32).collect();
        widths.sort_by(|a, b| a.total_cmp(b));
        let med_w = widths[widths.len() / 2];

        let mut gaps: Vec<f32> = line
            .windows(2)
            .filter_map(|pair| {
                let right_prev = pair[0].0 + pair[0].2;
                let g = pair[1].0 as f32 - right_prev as f32;
                (g > 0.0).then_some(g)
            })
            .collect();
        gaps.sort_by(|a, b| a.total_cmp(b));
        let med_gap = if gaps.is_empty() {
            med_w * 0.18
        } else {
            gaps[gaps.len() / 2]
        };

        let space_threshold = (med_w * 0.45).max(med_gap * 2.2);

        for (i, &(bx, by, bw, bh)) in line.iter().enumerate() {
            let space_before = if i == 0 {
                line_idx > 0
            } else {
                let prev_right = line[i - 1].0 + line[i - 1].2;
                let gap = bx as f32 - prev_right as f32;
                gap > space_threshold
            };

            let mut crop = vec![0.0f32; bw * bh];
            for yy in 0..bh {
                for xx in 0..bw {
                    let px = gray[(by + yy) * w + (bx + xx)];
                    crop[yy * bw + xx] = (1.0 - px).clamp(0.0, 1.0);
                }
            }
            out.push(CharBox {
                x: bx,
                y: by,
                w: bw,
                h: bh,
                patch: normalize_patch(&crop, bw, bh),
                space_before,
            });
        }
    }

    out
}

#[derive(Module, Debug)]
pub struct OcrNet {
    conv1: Conv2d,
    bn1: BatchNorm,
    conv2: Conv2d,
    bn2: BatchNorm,
    conv3: Conv2d,
    bn3: BatchNorm,
    pool: MaxPool2d,
    avg_pool: AdaptiveAvgPool2d,
    drop1: Dropout,
    fc1: Linear,
    drop2: Dropout,
    fc2: Linear,
    relu: Relu,
}

impl OcrNet {
    pub fn new(device: &Device) -> Self {
        Self {
            conv1: Conv2dConfig::new([1, 32], [3, 3])
                .with_padding(PaddingConfig2d::Same)
                .init(device),
            bn1: BatchNormConfig::new(32).init(device),
            conv2: Conv2dConfig::new([32, 64], [3, 3])
                .with_padding(PaddingConfig2d::Same)
                .init(device),
            bn2: BatchNormConfig::new(64).init(device),
            conv3: Conv2dConfig::new([64, 128], [3, 3])
                .with_padding(PaddingConfig2d::Same)
                .init(device),
            bn3: BatchNormConfig::new(128).init(device),
            pool: MaxPool2dConfig::new([2, 2]).with_strides([2, 2]).init(),
            avg_pool: AdaptiveAvgPool2dConfig::new([2, 2]).init(),
            drop1: DropoutConfig::new(0.25).init(),
            fc1: LinearConfig::new(128 * 2 * 2, 256).init(device),
            drop2: DropoutConfig::new(0.40).init(),
            fc2: LinearConfig::new(256, NUM_CLASSES).init(device),
            relu: Relu::new(),
        }
    }

    pub fn forward(&self, x: Tensor<4>) -> Tensor<2> {
        let x = self
            .pool
            .forward(self.relu.forward(self.bn1.forward(self.conv1.forward(x))));
        let x = self
            .pool
            .forward(self.relu.forward(self.bn2.forward(self.conv2.forward(x))));
        let x = self
            .avg_pool
            .forward(self.relu.forward(self.bn3.forward(self.conv3.forward(x))));
        let [b, c, h, w] = x.dims();
        let x = self.drop1.forward(x.reshape([b, c * h * w]));
        let x = self.drop2.forward(self.relu.forward(self.fc1.forward(x)));
        self.fc2.forward(x)
    }

    pub fn predict_patch(&self, patch: &[f32], device: &Device) -> (char, f32) {
        let data = TensorData::new(patch.to_vec(), [1, 1, IMG_SIZE, IMG_SIZE]);
        let input = Tensor::<4>::from_data(data, device);
        let logits = self.valid().forward(input);
        let probs = burn::tensor::activation::softmax(logits, 1);
        let values: Vec<f32> = probs.into_data().try_to_vec().unwrap();

        let (best_idx, &best_prob) = values
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap();
        (idx_to_char(best_idx), best_prob)
    }
}
