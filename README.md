# Rampart Shield

A browser extension that detects and redacts personal information from text and images - entirely on your device. Nothing you type or upload ever leaves your browser.

We're typing more personal details into AI chatbots than we realize. A quick "help me draft this email" might include a colleague's full name, a support ticket might have a customer's phone number, and a "check my tax form" prompt could carry an SSN. Most of this happens without thinking you're focused on the task, not on what you're leaking.
 
Rampart Shield sits between you and the chatbot. Before your text or screenshot reaches any server, it detects and neutralizes personal information right in your browser replacing real names, numbers, and addresses with harmless placeholders that preserve the meaning of your request without exposing anyone's data.
Built on top of [Rampart](https://huggingface.co/nationaldesignstudio/rampart), a 14.7 MB machine learning model designed to catch the kind of sensitive data people accidentally paste into chatbots, forms, and search bars.

---

## Screenshots

<p align="center">
  <img src="output/sample1.png" alt="Text mode - PII detected and replaced with placeholders" width="100%">
</p>
<p align="center"><em>Text mode - names, SSN, email, phone, and address replaced with stable placeholders</em></p>

<br>

<p align="center">
  <img src="output/sample2.png" alt="Image mode - OCR detects text, Rampart finds PII, regions pixelated" width="100%">
</p>
<p align="center"><em>Image mode - OCR extracts text from screenshot, Rampart detects PII, sensitive regions pixelated</em></p>

<br>

<p align="center">
  <img src="output/sample3.png" alt="Placeholder overlay mode on image" width="100%">
</p>
<p align="center"><em>Placeholder overlay mode - detected entities labeled directly on the image</em></p>

---

## What it does

**Text mode** - Paste any text and Rampart replaces sensitive details with stable placeholders:

```
Input:  Hi, my name is Alex Rivera. My SSN is 472-81-0094 and email is alex@gmail.com.
Output: Hi, my name is [GIVEN_NAME_1] [SURNAME_1]. My SSN is [SSN_1] and email is [EMAIL_1].
```

You get clean text you can safely paste into a chatbot. The AI still understands your request, but your real data never reaches the server.

**Image mode** - Upload a screenshot or photo. The extension runs OCR (Tesseract.js) to find text, then Rampart scans it for PII. Detected regions get pixelated, blacked out, or overlaid with placeholders. You can also click and drag to manually redact anything the model misses.

## What it catches

Rampart uses two detection layers that work together:

**ML model** - Trained to recognize names, phone numbers, street addresses, tax IDs, bank accounts, routing numbers, government IDs, passports, and driver's licenses across 7 languages.

**Deterministic layer** - Pattern matching with validation for SSNs (area code rules), credit cards (Luhn checksum), emails, URLs, and IP addresses (IPv4/IPv6/MAC).

**Extended heuristics** - On top of Rampart's native detection, this project adds patterns for Aadhaar numbers, PAN, GSTIN, IFSC codes, dates of birth, medical record numbers, vehicle plates, crypto wallet addresses, and more.

The model intentionally keeps city, state, and ZIP code - coarse geography that's rarely identifying on its own.

## Install

### As a Chrome extension

```bash
git clone https://github.com/YOUR_USERNAME/rampart-shield.git
cd rampart-shield
bash setup.sh
```

The setup script installs dependencies, bundles the app, downloads the Rampart model (~15 MB), and sets up Tesseract.js for OCR. Everything is cached after the first run.

Then:

1. Open `chrome://extensions`
2. Turn on **Developer mode** (top right)
3. Click **Load unpacked**
4. Select the `extension/` folder

### For local development

```bash
npm install
npm run dev
```

Opens at `http://localhost:5173` with hot reload.

## How it works

```
Text input ──> Rampart guard.protect() ──> [PLACEHOLDER] text ──> copy to clipboard
                    │
                    ├── Deterministic layer (SSN, card, email, URL, IP)
                    └── ML model (names, phones, addresses, IDs...)

Image input ──> Tesseract.js OCR ──> extracted text ──> Rampart detect() ──> bounding boxes ──> canvas redaction
```

The entire pipeline runs in your browser. The ML model (14.7 MB, ONNX quantized to Q4) loads once and is cached. No API calls, no server, no telemetry.

## Project structure

```
rampart-shield/
├── src/
│   └── app.js              # Main application logic
├── index.html               # Dev server entry point
├── extension/
│   ├── manifest.json        # Chrome extension manifest (V3)
│   ├── background.js        # Opens app tab on icon click
│   └── dist/                # Built app + runtime files
│       ├── index.html
│       ├── app.js           # Bundled with esbuild
│       ├── worker.min.js    # Tesseract worker (re-bundled as IIFE)
│       └── ort-wasm-*.wasm  # ONNX Runtime binaries
├── setup.sh                 # One-command build script
├── vite.config.js           # Dev server config
└── package.json
```

## Credits & attribution

This project uses the **Rampart** model and runtime, created by [National Design Studio](https://github.com/nationaldesignstudio/rampart).

- **Model**: [nationaldesignstudio/rampart](https://huggingface.co/nationaldesignstudio/rampart) - Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- **Runtime**: [@nationaldesignstudio/rampart](https://www.npmjs.com/package/@nationaldesignstudio/rampart) - CC BY 4.0
- **Training data**: [ai4privacy/pii-masking-openpii-1.5m](https://huggingface.co/datasets/ai4privacy/pii-masking-openpii-1.5m) - CC BY 4.0

OCR is powered by [Tesseract.js](https://github.com/naptha/tesseract.js) (Apache 2.0). ML inference runs via [Transformers.js](https://github.com/huggingface/transformers.js) and [ONNX Runtime Web](https://github.com/microsoft/onnxruntime) (MIT).
