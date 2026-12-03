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

fn json_escape_char(c: char) -> String {
    match c {
        '"' => "\\\"".into(),
        '\\' => "\\\\".into(),
        _ => c.to_string(),
    }
}

const INDEX_HTML: &str = r#"<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>OCR-v06 Pure Rust Scanner</title>
  <style>
    * { box-sizing: border-box; }
    body { font-family: system-ui, -apple-system, sans-serif; background: #0f1115; color: #e6edf3; max-width: 760px; margin: 1.5rem auto; padding: 0 1rem; }
    h2 { margin-bottom: 0.4rem; }
    .sub { color: #8b949e; font-size: 0.92rem; margin-bottom: 1rem; }
    .tabs { display: flex; gap: 0.5rem; margin-bottom: 0.75rem; }
    .tab { background: #1c2128; color: #adbac7; border: 1px solid #30363d; padding: 0.5rem 1rem; border-radius: 6px; cursor: pointer; font-weight: 600; }
    .tab.active { background: #2563eb; color: #fff; border-color: #2563eb; }
    .panel { display: none; }
    .panel.active { display: block; }
    canvas { background: #fff; border-radius: 8px; touch-action: none; width: 100%; height: auto; display: block; border: 1px solid #30363d; }
    #pad { cursor: crosshair; }
    .upload-box { border: 2px dashed #30363d; border-radius: 8px; padding: 1.25rem; text-align: center; background: #161b22; margin-bottom: 0.75rem; }
    .upload-box input[type=file] { display: none; }
    .upload-label { display: inline-block; background: #1f6feb; color: #fff; padding: 0.6rem 1.1rem; border-radius: 6px; cursor: pointer; font-weight: 600; }
    .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 0.75rem; margin: 0.85rem 0; }
    button.action { padding: 0.6rem 1.2rem; font-size: 0.95rem; border: none; border-radius: 6px; cursor: pointer; font-weight: 600; }
    #scan { background: #238636; color: #fff; }
    #clear { background: #21262d; color: #c9d1d9; border: 1px solid #30363d; }
    .slider-wrap { display: flex; align-items: center; gap: 0.4rem; font-size: 0.85rem; color: #8b949e; margin-left: auto; }
    #result-box { background: #161b22; border: 1px solid #30363d; padding: 1rem; border-radius: 8px; margin-top: 0.75rem; }
    #text-out { font-family: ui-monospace, monospace; font-size: 1.5rem; font-weight: 700; letter-spacing: 0.06em; word-break: break-all; margin-bottom: 0.75rem; color: #58a6ff; }
    #chips { display: flex; flex-wrap: wrap; gap: 0.45rem; }
    .chip { display: flex; flex-direction: column; align-items: center; padding: 0.35rem 0.55rem; border-radius: 6px; background: #0d1117; border: 1px solid #30363d; min-width: 44px; }
    .chip .ch { font-family: ui-monospace, monospace; font-size: 1.15rem; font-weight: 700; }
    .chip .cf { font-size: 0.72rem; margin-top: 2px; }
    .hi { border-color: #238636; color: #3fb950; }
    .md { border-color: #9e6a03; color: #d29922; }
    .lo { border-color: #da3633; color: #f85149; }
  </style>
</head>
<body>
  <h2>OCR-v06 Pure-Rust Handwriting & Symbol Scanner</h2>
  <div class="sub">Draw directly or capture/upload a photo of handwritten characters, equations, or symbols.</div>

  <div class="tabs">
    <button class="tab active" data-tab="draw">Draw Canvas</button>
    <button class="tab" data-tab="photo">Camera / Photo Upload</button>
  </div>

  <div id="tab-draw" class="panel active">
    <canvas id="pad" width="640" height="220"></canvas>
  </div>

  <div id="tab-photo" class="panel">
    <div class="upload-box">
      <label class="upload-label" for="file-input">Take Photo or Choose Image</label>
      <input id="file-input" type="file" accept="image/*" capture="environment" />
      <div style="margin-top:0.5rem;font-size:0.82rem;color:#8b949e;">Supports JPG, PNG, WebP — dark ink on light paper works best</div>
    </div>
    <canvas id="photo-canvas" width="640" height="240"></canvas>
  </div>

  <div class="controls">
    <button id="scan" class="action">Recognize</button>
    <button id="clear" class="action">Clear</button>
    <label class="slider-wrap">Brush: <input id="brush" type="range" min="4" max="20" value="10" /></label>
  </div>

  <div id="result-box">
    <div id="text-out">Ready to scan...</div>
    <div id="chips"></div>
  </div>

  <script>
    let mode = 'draw';
    const pad = document.getElementById('pad'), pctx = pad.getContext('2d');
    const photoCanvas = document.getElementById('photo-canvas'), phctx = photoCanvas.getContext('2d');
    let rawPhotoImage = null;

    function resetPad() {
      pctx.fillStyle = '#fff';
      pctx.fillRect(0, 0, pad.width, pad.height);
    }
    resetPad();

    function resetPhoto() {
      phctx.fillStyle = '#fff';
      phctx.fillRect(0, 0, photoCanvas.width, photoCanvas.height);
      rawPhotoImage = null;
    }
    resetPhoto();

    document.querySelectorAll('.tab').forEach(btn => {
      btn.onclick = () => {
        document.querySelectorAll('.tab').forEach(b => b.classList.remove('active'));
        document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
        btn.classList.add('active');
        mode = btn.dataset.tab;
        document.getElementById('tab-' + mode).classList.add('active');
      };
    });

    let drawing = false;
    const pos = e => {
      const r = pad.getBoundingClientRect(), t = e.touches ? e.touches[0] : e;
      return [(t.clientX - r.left) * (pad.width / r.width), (t.clientY - r.top) * (pad.height / r.height)];
    };
    pad.onpointerdown = e => {
      drawing = true;
      pctx.strokeStyle = '#000';
      pctx.lineWidth = Number(document.getElementById('brush').value);
      pctx.lineCap = 'round';
      pctx.lineJoin = 'round';
      pctx.beginPath();
      pctx.moveTo(...pos(e));
    };
    pad.onpointermove = e => { if (drawing) { pctx.lineTo(...pos(e)); pctx.stroke(); } };
    window.onpointerup = () => drawing = false;

    document.getElementById('file-input').onchange = e => {
      const file = e.target.files[0];
      if (!file) return;
      const img = new Image();
      img.onload = () => {
        const maxW = 640;
        const scale = Math.min(1, maxW / img.width);
        photoCanvas.width = Math.round(img.width * scale);
        photoCanvas.height = Math.round(img.height * scale);
        phctx.drawImage(img, 0, 0, photoCanvas.width, photoCanvas.height);
        rawPhotoImage = phctx.getImageData(0, 0, photoCanvas.width, photoCanvas.height);
        runOcr();
      };
      img.src = URL.createObjectURL(file);
    };

    document.getElementById('clear').onclick = () => {
      if (mode === 'draw') resetPad();
      else { resetPhoto(); document.getElementById('file-input').value = ''; }
      document.getElementById('text-out').textContent = 'Ready to scan...';
      document.getElementById('chips').innerHTML = '';
    };

    async function runOcr() {
      const target = mode === 'draw' ? pad : photoCanvas;
      const tctx = mode === 'draw' ? pctx : phctx;
      if (mode === 'photo' && rawPhotoImage) {
        tctx.putImageData(rawPhotoImage, 0, 0);
      }
      const imgData = tctx.getImageData(0, 0, target.width, target.height).data;
      const gray = new Uint8Array(target.width * target.height);
      for (let i = 0; i < gray.length; i++) {
        const r = imgData[i * 4], g = imgData[i * 4 + 1], b = imgData[i * 4 + 2];
        gray[i] = Math.round(0.299 * r + 0.587 * g + 0.114 * b);
      }

      const res = await fetch(`/ocr?w=${target.width}&h=${target.height}`, { method: 'POST', body: gray });
      const data = await res.json();

      document.getElementById('text-out').textContent = data.text || '(no characters detected)';
      const chips = document.getElementById('chips');
      chips.innerHTML = '';

      if (Array.isArray(data.chars)) {
        data.chars.forEach(item => {
          const pct = (item.conf * 100).toFixed(1);
          const tier = item.conf >= 0.85 ? 'hi' : (item.conf >= 0.60 ? 'md' : 'lo');
          const el = document.createElement('div');
          el.className = `chip ${tier}`;
          el.innerHTML = `<span class="ch">${item.ch === ' ' ? '␣' : item.ch}</span><span class="cf">${pct}%</span>`;
          chips.appendChild(el);

          if (mode === 'photo') {
            tctx.strokeStyle = item.conf >= 0.85 ? '#22c55e' : (item.conf >= 0.60 ? '#eab308' : '#ef4444');
            tctx.lineWidth = 2;
            tctx.strokeRect(item.x, item.y, item.w, item.h);
          }
        });
      }
    }

    document.getElementById('scan').onclick = runOcr;
  </script>
</body>
</html>"#;

/// Reads HTTP headers until `\r\n\r\n` and then reads the exact `Content-Length` body bytes.
fn read_http_request(stream: &mut TcpStream) -> Option<(String, Vec<u8>)> {
    let mut raw = Vec::with_capacity(4096);
    let mut chunk = [0u8; 4096];
    let header_end;

    loop {
        let n = stream.read(&mut chunk).ok()?;
        if n == 0 {
            return None;
        }
        raw.extend_from_slice(&chunk[..n]);
        if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
            header_end = pos + 4;
            break;
        }
        if raw.len() > 65536 {
            return None;
        }
    }

    let header_str = String::from_utf8_lossy(&raw[..header_end]).to_string();
    let content_length: usize = header_str
        .lines()
        .find_map(|line| {
            let (k, v) = line.split_once(':')?;
            if k.trim().eq_ignore_ascii_case("content-length") {
                v.trim().parse().ok()
            } else {
                None
            }
        })
        .unwrap_or(0);

    // Cap upload buffer at 8 MB
    if content_length > 8 * 1024 * 1024 {
        return None;
    }

    let mut body = raw[header_end..].to_vec();
    while body.len() < content_length {
        let remaining = content_length - body.len();
        let to_read = remaining.min(chunk.len());
        let n = stream.read(&mut chunk[..to_read]).ok()?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&chunk[..n]);
    }

    Some((header_str, body))
}

fn handle_client(mut stream: TcpStream, model: &OcrNet, device: &Device) {
    let Some((headers, body)) = read_http_request(&mut stream) else {
        return;
    };
    let first_line = headers.lines().next().unwrap_or("");

    if first_line.starts_with("GET / ") {
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            INDEX_HTML.len(),
            INDEX_HTML
        );
        let _ = stream.write_all(resp.as_bytes());
    } else if first_line.starts_with("POST /ocr") {
        let query = first_line.split_whitespace().nth(1).unwrap_or("");
        let mut w = 640usize;
        let mut h = 220usize;
        if let Some(qs) = query.split('?').nth(1) {
            for kv in qs.split('&') {
                if let Some((k, v)) = kv.split_once('=') {
                    if k == "w" {
                        w = v.parse().unwrap_or(640);
                    }
                    if k == "h" {
                        h = v.parse().unwrap_or(220);
                    }
                }
            }
        }

        let json_body = if body.len() >= w * h && w > 0 && h > 0 {
            let gray: Vec<f32> = body[..w * h].iter().map(|&b| b as f32 / 255.0).collect();
            let boxes = segment_characters(&gray, w, h);

            let mut full_text = String::with_capacity(boxes.len());
            let mut char_items = Vec::with_capacity(boxes.len());

            for b in &boxes {
                if b.space_before {
                    full_text.push(' ');
                }
                let (ch, conf) = model.predict_patch(&b.patch, device);
                full_text.push(ch);
                char_items.push(format!(
                    r#"{{"ch":"{}","conf":{:.4},"x":{},"y":{},"w":{},"h":{}}}"#,
                    json_escape_char(ch),
                    conf,
                    b.x,
                    b.y,
                    b.w,
                    b.h
                ));
            }

            let escaped_text: String = full_text.chars().map(json_escape_char).collect();
            format!(
                r#"{{"text":"{}","chars":[{}]}}"#,
                escaped_text,
                char_items.join(",")
            )
        } else {
            format!(
                r#"{{"text":"Incomplete buffer: got {} bytes, expected {}","chars":[]}}"#,
                body.len(),
                w * h
            )
        };

        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            json_body.len(),
            json_body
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
        model
            .load_from(&mut store)
            .expect("Failed to load Burnpack weights");
        println!("Loaded weights from {}", weights_path);
    } else {
        println!(
            "Warning: {} not found — running with untrained weights.",
            weights_path
        );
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
            println!(
                "Char {}: '{}' ({:.1}% confidence) at [{}, {}, {}x{}]",
                i,
                ch,
                conf * 100.0,
                b.x,
                b.y,
                b.w,
                b.h
            );
        }
    } else {
        println!(
            "Usage:\n  cargo run --release -p ocr-app -- --serve\n  cargo run --release -p ocr-app -- sample.pgm"
        );
    }
}
