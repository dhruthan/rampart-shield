#!/bin/bash
set -e

echo ""
echo "╔═══════════════════════════════════════════════╗"
echo "║       Rampart Shield — Extension Builder      ║"
echo "╚═══════════════════════════════════════════════╝"
echo ""

# ── 1. Install ──
echo "[1/5] Installing npm dependencies..."
npm install
npm install --save-dev esbuild 2>/dev/null || npm install esbuild

# ── 2. Bundle JS with esbuild ──
echo "[2/5] Bundling app with esbuild..."
mkdir -p extension/dist
npx esbuild src/app.js \
  --bundle \
  --format=esm \
  --platform=browser \
  --target=esnext \
  --outfile=extension/dist/app.js

echo "  ✓ extension/dist/app.js ($(du -sh extension/dist/app.js | cut -f1))"

# Copy ONNX Runtime WASM files
echo "  Copying ONNX WASM files..."
ONNX_DIR="node_modules/onnxruntime-web/dist"
if [ -d "$ONNX_DIR" ]; then
  cp "$ONNX_DIR"/*.wasm extension/dist/ 2>/dev/null && echo "  ✓ ONNX WASM binaries copied" || true
fi

# ── 3. Download Rampart model ──
echo "[3/5] Downloading Rampart model (≈15 MB)..."
MODEL_DIR="extension/models/nationaldesignstudio/rampart"
ONNX_MODEL_DIR="$MODEL_DIR/onnx"
mkdir -p "$ONNX_MODEL_DIR"

HF="https://huggingface.co/nationaldesignstudio/rampart/resolve/main"

for f in config.json tokenizer.json tokenizer_config.json; do
  [ -f "$MODEL_DIR/$f" ] && echo "  ✓ $f (cached)" && continue
  echo "  ↓ $f" && curl -sL "$HF/$f" -o "$MODEL_DIR/$f"
done

ONNX_FOUND=false
for f in model_q4.onnx model_q4f16.onnx model_quantized.onnx model.onnx; do
  [ -f "$ONNX_MODEL_DIR/$f" ] && echo "  ✓ onnx/$f (cached)" && ONNX_FOUND=true && break
  CODE=$(curl -sL -o "$ONNX_MODEL_DIR/$f" -w "%{http_code}" "$HF/onnx/$f")
  if [ "$CODE" = "200" ] && [ -s "$ONNX_MODEL_DIR/$f" ]; then
    echo "  ↓ onnx/$f ($(du -sh "$ONNX_MODEL_DIR/$f" | cut -f1))"
    ONNX_FOUND=true; break
  fi
  rm -f "$ONNX_MODEL_DIR/$f"
done

[ "$ONNX_FOUND" = false ] && echo "  ⚠ Download ONNX manually from: https://huggingface.co/nationaldesignstudio/rampart/tree/main/onnx"

# ── 4. Tesseract.js ──
echo "[4/5] Setting up Tesseract.js..."
TESS_DIR="extension/tesseract"
mkdir -p "$TESS_DIR"

[ -f "node_modules/tesseract.js/dist/worker.min.js" ] && cp "node_modules/tesseract.js/dist/worker.min.js" "$TESS_DIR/" && echo "  ✓ worker.min.js"

for f in tesseract-core-simd.wasm.js tesseract-core.wasm.js; do
  [ -f "node_modules/tesseract.js-core/$f" ] && cp "node_modules/tesseract.js-core/$f" "$TESS_DIR/" && echo "  ✓ $f" && break
done
for f in tesseract-core-simd.wasm tesseract-core.wasm; do
  [ -f "node_modules/tesseract.js-core/$f" ] && cp "node_modules/tesseract.js-core/$f" "$TESS_DIR/" && echo "  ✓ $f" && break
done

if [ ! -f "$TESS_DIR/eng.traineddata" ] && [ ! -f "$TESS_DIR/eng.traineddata.gz" ]; then
  echo "  ↓ eng.traineddata (~15 MB)..."
  curl -sL "https://tessdata.projectnaptha.com/4.0.0/eng.traineddata.gz" -o "$TESS_DIR/eng.traineddata.gz" 2>/dev/null || echo "  ⚠ Download failed — Tesseract will fetch on first use"
else
  echo "  ✓ eng.traineddata (cached)"
fi

# ── 5. Icons ──
echo "[5/5] Icons..."
mkdir -p extension/icons
for size in 16 48 128; do
  [ -f "extension/icons/icon${size}.png" ] && continue
  python3 -c "
import struct,zlib
def p(w,h,c):
    r=b'';
    for _ in range(h): r+=b'\x00'+bytes(c)*w
    def k(t,d): v=t+d;return struct.pack('>I',len(d))+v+struct.pack('>I',zlib.crc32(v)&0xffffffff)
    return b'\x89PNG\r\n\x1a\n'+k(b'IHDR',struct.pack('>IIBBBBB',w,h,8,6,0,0,0))+k(b'IDAT',zlib.compress(r))+k(b'IEND',b'')
open('extension/icons/icon${size}.png','wb').write(p($size,$size,[0,228,184,255]))" 2>/dev/null
done
echo "  ✓ Icons ready"

echo ""
echo "═══════════════════════════════════════════════"
echo " ✅ Extension built!"
echo ""
echo " Load in Chrome:"
echo "  1. chrome://extensions → Developer mode ON"
echo "  2. Load unpacked → $(pwd)/extension/"
echo "  3. Click ◆ icon in toolbar"
echo "═══════════════════════════════════════════════"
