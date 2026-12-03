use std::{
    env,
    fs::File,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::Path,
};

use burn::{
    store::{BurnpackStore, ModuleSnapshot},
    tensor::Device,
};
use ocr_core::{OcrNet, segment_characters};

/// Reads binary (P5) or ASCII (P2) PGM images into normalized [0.0, 1.0] grayscale pixels.
fn load_pgm(path: &Path) -> Result<(Vec<f32>, usize, usize), String> {
    let file = File::open(path).map_err(|e| e.to_string())?;
    let mut reader = BufReader::new(file);

    let mut tokens = Vec::new();
    let mut line = String::new();
    while tokens.len() < 4 {
        line.clear();
        if reader.read_line(&mut line).map_err(|e| e.to_string())? == 0 {
            return Err("Unexpected EOF in PGM header".into());
        }
        let trimmed = line.split('#').next().unwrap_or("").trim();
        if !trimmed.is_empty() {
            tokens.extend(trimmed.split_whitespace().map(String::from));
        }
    }

    let magic = &tokens[0];
    let w: usize = tokens[1].parse().map_err(|_| "Invalid width")?;
    let h: usize = tokens[2].parse().map_err(|_| "Invalid height")?;
    let max_val: f32 = tokens[3].parse().map_err(|_| "Invalid maxval")?;

    let mut pixels = vec![0.0f32; w * h];
    match magic.as_str() {
        "P5" => {
            let mut raw = vec![0u8; w * h];
            reader.read_exact(&mut raw).map_err(|e| e.to_string())?;
            for (i, &b) in raw.iter().enumerate() {
                pixels[i] = b as f32 / max_val;
            }
        }
        "P2" => {
            let mut body = String::new();
            reader.read_to_string(&mut body).map_err(|e| e.to_string())?;
            for (i, tok) in body.split_whitespace().take(w * h).enumerate() {
                let v: f32 = tok.parse().map_err(|_| "Invalid P2 pixel")?;
                pixels[i] = v / max_val;
            }
        }
        _ => return Err(format!("Unsupported PGM format: {}", magic)),
    }
    Ok((pixels, w, h))
}

const INDEX_HTML: &str = r#"<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>OCR-v06 Pure Rust Scanner</title>
  <style>
    body { font-family: system-ui, sans-serif; background: #111; color: #eee; max-width: 680px; margin: 2rem auto; padding: 0 1rem; }
    canvas { background: #fff; border-radius: 8px; touch-action: none; width: 100%; height: 220px; cursor: crosshair; }
    .row { display: flex; gap: 0.75rem; margin: 1rem 0; }
    button { padding: 0.6rem 1.2rem; font-size: 1rem; border: none; border-radius: 6px; cursor: pointer; font-weight: 600; }
    #scan { background: #3b82f6; color: #fff; }
    #clear { background: #333; color: #eee; }
    #out { background: #1e1e1e; padding: 1rem; border-radius: 8px; font-family: monospace; font-size: 1.25rem; min-height: 2rem; }
  </style>
</head>
<body>
  <h2>OCR-v06 Pure-Rust Handwriting &amp; Symbol Scanner</h2>
  <canvas id="pad" width="640" height="220"></canvas>
  <div class="row">
    <button id="scan">Recognize</button>
    <button id="clear">Clear</button>
  </div>
  <div id="out">Draw characters or symbols above...</div>
  <script>
    const c = document.getElementById('pad'), ctx = c.getContext('2d');
    ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, c.width, c.height);
    ctx.strokeStyle = '#000'; ctx.lineWidth = 10; ctx.lineCap = 'round';
    let drawing = false;
    const pos = e => {
      const r = c.getBoundingClientRect(), t = e.touches ? e.touches[0] : e;
      return [(t.clientX - r.left) * (c.width / r.width), (t.clientY - r.top) * (c.height / r.height)];
    };
    c.onpointerdown = e => { drawing = true; ctx.beginPath(); ctx.moveTo(...pos(e)); };
    c.onpointermove = e => { if (drawing) { ctx.lineTo(...pos(e)); ctx.stroke(); } };
    window.onpointerup = () => drawing = false;
    document.getElementById('clear').onclick = () => {
      ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, c.width, c.height);
      document.getElementById('out').textContent = '';
    };
    document.getElementById('scan').onclick = async () => {
      const img = ctx.getImageData(0, 0, c.width, c.height).data;
      const gray = new Uint8Array(c.width * c.height);
      for (let i = 0; i < gray.length; i++) gray[i] = img[i * 4];
      const res = await fetch(`/ocr?w=${c.width}&h=${c.height}`, { method: 'POST', body: gray });
      document.getElementById('out').textContent = await res.text();
    };
  </script>
</body>
</html>"#;

fn handle_client(mut stream: TcpStream, model: &OcrNet, device: &Device) {
    let mut buf = vec![0u8; 1024 * 1024];
    let n = match stream.read(&mut buf) {
        Ok(n) if n > 0 => n,
        _ => return,
    };
    let req = String::from_utf8_lossy(&buf[..n]);
    let first_line = req.lines().next().unwrap_or("");

    if first_line.starts_with("GET / ") {
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\n\r\n{}",
            INDEX_HTML.len(),
            INDEX_HTML
        );
        let _ = stream.write_all(resp.as_bytes());
    } else if first_line.starts_with("POST /ocr") {
        let header_end = buf[..n].windows(4).position(|w| w == b"\r\n\r\n").unwrap_or(0) + 4;
        let query = first_line.split_whitespace().nth(1).unwrap_or("");
        let mut w = 640usize;
        let mut h = 220usize;
        if let Some(qs) = query.split('?').nth(1) {
            for kv in qs.split('&') {
                if let Some((k, v)) = kv.split_once('=') {
                    if k == "w" { w = v.parse().unwrap_or(640); }
                    if k == "h" { h = v.parse().unwrap_or(220); }
                }
            }
        }
        let body = &buf[header_end..n];
        let text = if body.len() >= w * h {
            let gray: Vec<f32> = body[..w * h].iter().map(|&b| b as f32 / 255.0).collect();
            let boxes = segment_characters(&gray, w, h);
            let recognized: String = boxes
                .iter()
                .map(|b| model.predict_patch(&b.patch, device).0)
                .collect();
            if recognized.is_empty() { "(no characters detected)".into() } else { recognized }
        } else {
            format!("Incomplete buffer: got {} bytes, expected {}", body.len(), w * h)
        };
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/plain; charset=utf-8\r\nContent-Length: {}\r\n\r\n{}",
            text.len(),
            text
        );
        let _ = stream.write_all(resp.as_bytes());
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let weights_path = args
        .windows(2)
        .find(|w| w[0] == "--weights")
        .map(|w| w[1].clone())
        .unwrap_or_else(|| "weights/ocr_v06_best.bpk".into());

    let device = Device::flex();
    let mut model = OcrNet::new(&device);
    if Path::new(&weights_path).exists() {
        let mut store = BurnpackStore::from_file(&weights_path);
        model.load_from(&mut store).expect("Failed to load Burnpack weights");
        println!("Loaded weights from {}", weights_path);
    } else {
        println!("Warning: {} not found — running with untrained weights.", weights_path);
    }

    if args.iter().any(|a| a == "--serve") {
        let port = env::var("PORT").unwrap_or_else(|_| "8000".into());
        let addr = format!("0.0.0.0:{}", port);
        let listener = TcpListener::bind(&addr).expect("Failed to bind TCP port");
        println!("OCR-v06 web scanner listening on http://{}", addr);
        for stream in listener.incoming().flatten() {
            handle_client(stream, &model, &device);
        }
    } else if let Some(img_path) = args.get(1) {
        let (gray, w, h) = load_pgm(Path::new(img_path)).expect("Failed to read PGM");
        let boxes = segment_characters(&gray, w, h);
        for (i, b) in boxes.iter().enumerate() {
            let (ch, conf) = model.predict_patch(&b.patch, &device);
            println!("Char {}: '{}' ({:.1}% confidence) at [{}, {}, {}x{}]", i, ch, conf * 100.0, b.x, b.y, b.w, b.h);
        }
    } else {
        println!("Usage:\n  cargo run --release -p ocr-app -- --serve\n  cargo run --release -p ocr-app -- sample.pgm");
    }
}
