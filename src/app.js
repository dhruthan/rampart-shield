import { createGuard } from '@nationaldesignstudio/rampart';
import { env } from '@huggingface/transformers';
import Tesseract from 'tesseract.js';

/* ═══════════════════════════════════════════════
   EXTENSION DETECTION — use local model files
   when running as Chrome extension
   ═══════════════════════════════════════════════ */
const IS_EXT = !!(typeof chrome !== 'undefined' && chrome.runtime && chrome.runtime.id);

if (IS_EXT) {
  // Point transformers.js to bundled model files
  env.localModelPath = chrome.runtime.getURL('models/');
  env.allowRemoteModels = false;
  env.allowLocalModels = true;
  // ONNX WASM files are in dist/ alongside the JS bundle
  env.backends.onnx = {
    wasm: {
      wasmPaths: chrome.runtime.getURL('dist/'),
      numThreads: 1,
    },
  };
}

// Tesseract options — use bundled files in extension
const TESS_OPTS = IS_EXT ? {
  workerPath: chrome.runtime.getURL('tesseract/worker.min.js'),
  corePath: chrome.runtime.getURL('tesseract/tesseract-core-simd.wasm.js'),
  langPath: chrome.runtime.getURL('tesseract/'),
} : {};

/* ═══════════════════════════════════════════════
   RAMPART GUARD — official runtime
   Handles: deterministic layer (SSN, cards, email,
   URL, IP with validators) + ML model (names,
   phones, addresses, tax IDs, passports, licenses,
   bank accounts, routing numbers, gov IDs)
   ═══════════════════════════════════════════════ */
const LABELS = {
  GIVEN_NAME:'Given Name', SURNAME:'Surname', PHONE:'Phone',
  TAX_ID:'Tax ID', BANK_ACCOUNT:'Bank Account', ROUTING_NUMBER:'Routing No.',
  GOVERNMENT_ID:'Gov ID', PASSPORT:'Passport', DRIVERS_LICENSE:'License',
  BUILDING_NUMBER:'Building No.', STREET_NAME:'Street', SECONDARY_ADDRESS:'Address Line 2',
  SSN:'SSN', CREDIT_CARD:'Credit Card', EMAIL:'Email', URL:'URL', IP_ADDRESS:'IP Address',
  CITY:'City', STATE:'State', ZIP_CODE:'ZIP'
};

let guard = null;

/* ═══════════════════════════════════════════════
   CUSTOM HEURISTICS — extend Rampart's 20 types
   These get injected into guard.detect() so they
   flow through the same SessionEntityTable and
   get proper [LABEL_N] placeholders automatically.
   ═══════════════════════════════════════════════ */
const CUSTOM_PATTERNS = [
  // ── Indian IDs ──
  { label:'GOVERNMENT_ID', re:/\b\d{4}\s?\d{4}\s?\d{4}\b/g,                            // Aadhaar
    ok: v => { const d=v.replace(/\s/g,''); return d.length===12 && !/^0{12}$/.test(d) } },
  { label:'TAX_ID',        re:/\b[A-Z]{5}\d{4}[A-Z]\b/g },                              // PAN
  { label:'TAX_ID',        re:/\b\d{2}[A-Z]{5}\d{4}[A-Z]\d[A-Z\d][A-Z]\b/g },          // GSTIN
  { label:'ROUTING_NUMBER',re:/\b[A-Z]{4}0[A-Z0-9]{6}\b/g },                            // IFSC
  { label:'GOVERNMENT_ID', re:/\b[A-Z]{2}\d{2}\s?\d{4}\s?\d{7}\b/g },                   // Indian DL

  // ── Date of birth ──
  { label:'GOVERNMENT_ID', re:/\b(?:DOB|date\s*of\s*birth|born|birthday|birthdate|d\.o\.b)[:\s]*\d{1,2}[\/-]\d{1,2}[\/-]\d{2,4}\b/gi },
  { label:'GOVERNMENT_ID', re:/\b(?:DOB|date\s*of\s*birth|born|d\.o\.b)[:\s]*(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s*\d{4}\b/gi },

  // ── Age (contextual — "age: 34", "aged 67") ──
  { label:'GOVERNMENT_ID', re:/\b(?:age|aged)[:\s]+\d{1,3}\b/gi },

  // ── Medical / insurance ──
  { label:'GOVERNMENT_ID', re:/\b(?:MRN|medical\s*record|patient\s*id|member\s*id|policy\s*no|claim\s*no|insurance\s*id)[:\s#]*[A-Z0-9\-]{5,20}\b/gi },
  { label:'GOVERNMENT_ID', re:/\b(?:medicare|medicaid)[:\s#]*\d[\dA-Z\-]{8,14}\b/gi },

  // ── Vehicle plates (Indian + generic) ──
  { label:'GOVERNMENT_ID', re:/\b[A-Z]{2}\s?\d{1,2}\s?[A-Z]{1,3}\s?\d{4}\b/g },        // Indian plate

  // ── Username / handle patterns ──
  { label:'GOVERNMENT_ID', re:/\b(?:username|user\s*id|login|handle)[:\s]*[@]?[A-Za-z0-9._\-]{3,30}\b/gi },

  // ── Password (keyword-anchored — never match bare strings) ──
  { label:'GOVERNMENT_ID', re:/\b(?:password|passwd|pwd|pin|passcode|secret)[:\s]+\S{3,40}\b/gi },

  // ── International IDs ──
  { label:'GOVERNMENT_ID', re:/\b(?:DNI|NIE|NIF|TFN|SIN|NI\s*number|NINO)[:\s#]*[A-Z0-9\-\s]{5,15}\b/gi },
  { label:'PASSPORT',      re:/\b(?:passport)[:\s#]*[A-Z]{1,2}\d{6,9}\b/gi },

  // ── IBAN (broader than Rampart's) ──
  { label:'BANK_ACCOUNT',  re:/\b[A-Z]{2}\d{2}\s?[A-Z0-9]{4}[\s]?[\dA-Z\s]{10,30}\b/g },

  // ── Crypto wallets ──
  { label:'BANK_ACCOUNT',  re:/\b(?:0x[a-fA-F0-9]{40})\b/g },                           // ETH
  { label:'BANK_ACCOUNT',  re:/\b(?:[13][a-km-zA-HJ-NP-Z1-9]{25,34})\b/g },            // BTC
];

function detectCustom(text) {
  const spans = [];
  for (const p of CUSTOM_PATTERNS) {
    p.re.lastIndex = 0;
    let m;
    while ((m = p.re.exec(text)) !== null) {
      if (p.ok && !p.ok(m[0])) continue;
      spans.push({
        start: m.index,
        end: m.index + m[0].length,
        label: p.label,
        score: 1,
        source: 'heuristic',
        text: m[0],
      });
    }
  }
  return spans;
}

async function loadGuard(sFn) {
  if (guard) return guard;
  sFn('Loading Rampart guard (14.7 MB model, cached after first load)...', true);
  guard = await createGuard();

  // Monkey-patch detect() to include our custom heuristics
  // This feeds them into the same pipeline: guard.protect() calls
  // guard.detect() → SessionEntityTable.scrub() → placeholders
  const originalDetect = guard.detect.bind(guard);
  guard.detect = async (text) => {
    const rampartSpans = await originalDetect(text);
    const customSpans = detectCustom(text);
    return [...rampartSpans, ...customSpans];
  };

  sFn('Rampart guard ready — all entity types active (20 native + extended heuristics).', false);
  return guard;
}

/* ═══════════════════════════════════════════════
   DETECT + PLACEHOLDER — uses guard.protect()
   Returns { redacted, entries }
   ═══════════════════════════════════════════════ */
async function shieldText(text) {
  const result = await guard.protect(text);
  // result.text = "My name is [GIVEN_NAME_1] [SURNAME_1]..."
  // result.placeholders = ["[GIVEN_NAME_1]", "[SURNAME_1]", ...]
  const entries = [];
  const phRegex = /\[([A-Z_]+)_(\d+)\]/g;
  let m;
  while ((m = phRegex.exec(result.text)) !== null) {
    entries.push({
      type: m[1],
      ph: m[0],
      index: parseInt(m[2]),
      start: m.index,
      end: m.index + m[0].length,
      // Reveal the original value for display (masked)
      orig: guard.reveal(m[0]),
    });
  }

  return { redacted: result.text, entries };
}

/* ═══════════════════════════════════════════════
   DETECT WITH POSITIONS — for image bounding boxes
   Uses guard.detect() for raw spans, then
   guard.protect() for the redacted text
   ═══════════════════════════════════════════════ */
async function detectWithPositions(text) {
  // guard.detect() returns raw spans: [{start, end, label, score, source, text}]
  const rawSpans = await guard.detect(text);

  // guard.protect() gives the placeholder text
  const { text: redacted } = await guard.protect(text);

  // Filter to only redactable spans (exclude CITY, STATE, ZIP_CODE)
  const KEEP = new Set(['CITY','STATE','ZIP_CODE']);
  const spans = rawSpans
    .filter(s => !KEEP.has(s.label))
    .sort((a, b) => a.start - b.start);

  // Assign placeholder names matching what protect() generated
  const ctr = {};
  for (const s of spans) {
    ctr[s.label] = (ctr[s.label] || 0) + 1;
    s.ph = `[${s.label}_${ctr[s.label]}]`;
  }

  return { redacted, spans };
}

/* ═══════════════════════════════════════════════
   UI HELPERS
   ═══════════════════════════════════════════════ */
const $ = s => document.querySelector(s);
const esc = s => s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
const mask = t => t.length <= 4 ? '••••' : t.slice(0,2) + '•'.repeat(Math.min(t.length-4,10)) + t.slice(-2);
function toast(m) { const e=document.createElement('div');e.className='toast';e.textContent=m;document.body.appendChild(e);setTimeout(()=>e.remove(),2200) }
function sts(el, msg, loading) {
  el.innerHTML = msg ? `${loading?'<div class="spin"></div>':''}${msg}` : '';
}

/* ═══════════════════════════════════════════════
   TABS
   ═══════════════════════════════════════════════ */
document.querySelectorAll('.tab').forEach(t => t.addEventListener('click', () => {
  document.querySelectorAll('.tab').forEach(x => x.classList.remove('active'));
  document.querySelectorAll('.tab-body').forEach(x => x.classList.remove('active'));
  t.classList.add('active');
  $(`#tab-${t.dataset.t}`).classList.add('active');
}));

/* ═══════════════════════════════════════════════
   TEXT MODE
   ═══════════════════════════════════════════════ */
const tin = $('#tin'), tout = $('#tout'), tsEl = $('#ts');
const tsh = $('#tsh'), tcp = $('#tcp'), tcl = $('#tcl');
const tep = $('#tep'), telEl = $('#tel'), tec = $('#tec');
let tRedacted = '';

tsh.addEventListener('click', async () => {
  const text = tin.value.trim();
  if (!text) { sts(tsEl, 'Enter some text first.'); return; }
  tsh.disabled = true;
  try {
    await loadGuard((...a) => sts(tsEl, ...a));
    sts(tsEl, 'Running Rampart...', true);
    const { redacted, entries } = await shieldText(text);
    tRedacted = redacted;

    let html = esc(redacted);
    for (const e of entries) {
      html = html.replace(esc(e.ph), `<span class="ph">${esc(e.ph)}</span>`);
    }
    tout.innerHTML = html || '<span class="oe">No PII detected.</span>';
    tcp.disabled = !redacted;

    if (entries.length) {
      tep.style.display = 'block'; tec.textContent = entries.length;
      telEl.innerHTML = '';
      for (const e of entries) {
        const d = document.createElement('div'); d.className = 'en';
        d.innerHTML = `<span class="et">${LABELS[e.type]||e.type}</span><span class="ev">${esc(mask(e.orig||'••••'))}</span><span class="ep">${esc(e.ph)}</span>`;
        telEl.appendChild(d);
      }
      sts(tsEl, `Shielded: ${entries.length} PII item${entries.length>1?'s':''} replaced.`);
    } else {
      tep.style.display = 'none';
      sts(tsEl, 'No PII detected by Rampart.');
    }
  } catch (e) { console.error(e); sts(tsEl, 'Error: ' + e.message); }
  tsh.disabled = false;
});

tcp.addEventListener('click', () => {
  if (!tRedacted) return;
  navigator.clipboard.writeText(tRedacted).then(() => toast('Shielded text copied'));
});

tcl.addEventListener('click', () => {
  tin.value = ''; tout.innerHTML = '<span class="oe">Shielded text appears here — PII replaced with [GIVEN_NAME_1] style placeholders</span>';
  tRedacted = ''; tcp.disabled = true; tep.style.display = 'none'; sts(tsEl, '');
});

/* ═══════════════════════════════════════════════
   IMAGE MODE
   ═══════════════════════════════════════════════ */
const dz = $('#dz'), fi = $('#fi'), ws = $('#ws');
const cv = $('#cv'), cx = cv.getContext('2d'), sbl = $('#sbl');
const isEl = $('#is'), iif = $('#iif');
const isc = $('#isc'), ist = $('#ist'), ira = $('#ira');
const iex = $('#iex'), ict = $('#ict'), irs = $('#irs');
const iep = $('#iep'), ielEl = $('#iel'), iec = $('#iec');

let origImg = null, ocrWords = [], imgDets = [], manRegs = [];
let drawing = false, dSt = null, dCu = null, imgRedTxt = '';

// Upload
dz.addEventListener('click', () => fi.click());
fi.addEventListener('change', e => { if (e.target.files[0]) loadImg(e.target.files[0]); });
dz.addEventListener('dragover', e => { e.preventDefault(); dz.classList.add('ov'); });
dz.addEventListener('dragleave', () => dz.classList.remove('ov'));
dz.addEventListener('drop', e => { e.preventDefault(); dz.classList.remove('ov'); const f=e.dataTransfer.files[0]; if(f?.type.startsWith('image/'))loadImg(f); });
document.addEventListener('paste', e => { for(const i of (e.clipboardData?.items||[])){if(i.type.startsWith('image/')){loadImg(i.getAsFile());break;}} });

function loadImg(file) {
  const r = new FileReader();
  r.onload = ev => {
    const i = new Image();
    i.onload = () => {
      origImg = i; cv.width = i.width; cv.height = i.height; render();
      dz.style.display = 'none'; ws.style.display = 'block';
      ocrWords = []; imgDets = []; manRegs = []; imgRedTxt = '';
      iep.style.display = 'none'; ira.disabled = true; iex.disabled = true; ict.disabled = true;
      iif.innerHTML = `<span class="ic">Size: <b>${i.width}×${i.height}</b></span><span class="ic">File: <b>${(file.size/1024).toFixed(0)} KB</b></span>`;
      sts(isEl, '');
    };
    i.src = ev.target.result;
  };
  r.readAsDataURL(file);
}

// Canvas render
function render() {
  if (!origImg) return;
  cx.drawImage(origImg, 0, 0);
  const style = ist.value;
  for (const d of imgDets) { if (d.redacted) applyRed(d.bbox, style, d.ph); }
  for (const r of manRegs) applyRed(r, style, '[MANUAL]');
  if (drawing && dSt && dCu) {
    const x=Math.min(dSt.x,dCu.x),y=Math.min(dSt.y,dCu.y);
    cx.strokeStyle='#00e4b8';cx.lineWidth=2;cx.setLineDash([6,4]);
    cx.strokeRect(x,y,Math.abs(dCu.x-dSt.x),Math.abs(dCu.y-dSt.y));cx.setLineDash([]);
  }
}

function applyRed(bb, style, phText) {
  const {x,y,w,h} = bb; if(w<1||h<1)return;
  if (style==='blackout') { cx.fillStyle='#111'; cx.fillRect(x,y,w,h); }
  else if (style==='placeholder') {
    cx.fillStyle='#182440'; cx.fillRect(x,y,w,h);
    cx.strokeStyle='#00e4b8'; cx.lineWidth=1; cx.strokeRect(x,y,w,h);
    const fs=Math.max(9,Math.min(h*.55,w/(phText.length*.52)));
    cx.font=`bold ${fs}px monospace`;cx.fillStyle='#00e4b8';cx.textAlign='center';cx.textBaseline='middle';
    cx.fillText(phText,x+w/2,y+h/2,w-4);
  }
  else pixelate(x,y,w,h);
}

function pixelate(rx,ry,rw,rh) {
  const px=Math.max(0,Math.round(rx)),py=Math.max(0,Math.round(ry));
  const pw=Math.min(Math.round(rw),cv.width-px),ph=Math.min(Math.round(rh),cv.height-py);
  if(pw<1||ph<1)return;
  const sz=Math.max(6,Math.round(Math.min(pw,ph)/4));
  const id=cx.getImageData(px,py,pw,ph),d=id.data;
  for(let by=0;by<ph;by+=sz){for(let bx=0;bx<pw;bx+=sz){
    let r=0,g=0,b=0,c=0;
    for(let dy=0;dy<sz&&by+dy<ph;dy++){for(let dx=0;dx<sz&&bx+dx<pw;dx++){const i=((by+dy)*pw+bx+dx)*4;r+=d[i];g+=d[i+1];b+=d[i+2];c++;}}
    r=Math.floor(r/c);g=Math.floor(g/c);b=Math.floor(b/c);
    for(let dy=0;dy<sz&&by+dy<ph;dy++){for(let dx=0;dx<sz&&bx+dx<pw;dx++){const i=((by+dy)*pw+bx+dx)*4;d[i]=r;d[i+1]=g;d[i+2]=b;}}
  }}
  cx.putImageData(id,px,py);
}

// Manual draw
function cc(e){const r=cv.getBoundingClientRect();return{x:(e.clientX-r.left)*(cv.width/r.width),y:(e.clientY-r.top)*(cv.height/r.height)}}
cv.addEventListener('mousedown',e=>{drawing=true;dSt=cc(e);dCu=dSt});
cv.addEventListener('mousemove',e=>{if(!drawing)return;dCu=cc(e);render()});
cv.addEventListener('mouseup',e=>{if(!drawing)return;drawing=false;const end=cc(e);
  const x=Math.min(dSt.x,end.x),y=Math.min(dSt.y,end.y),w=Math.abs(end.x-dSt.x),h=Math.abs(end.y-dSt.y);
  if(w>5&&h>5){manRegs.push({x,y,w,h});iex.disabled=false;}dSt=dCu=null;render();
});
['touchstart','touchmove','touchend'].forEach(ev=>{
  cv.addEventListener(ev,e=>{e.preventDefault();const t=(e.touches||e.changedTouches)[0];
    const me=ev==='touchstart'?'mousedown':ev==='touchmove'?'mousemove':'mouseup';
    cv.dispatchEvent(new MouseEvent(me,{clientX:t.clientX,clientY:t.clientY}));
  },{passive:false});
});

// Image scan — OCR → Rampart
isc.addEventListener('click', async () => {
  if (!origImg) return;
  isc.disabled = true;

  try {
    // Load Rampart guard
    await loadGuard((...a) => sts(isEl, ...a));

    // OCR
    sbl.classList.add('on');
    sts(isEl, 'Running OCR — extracting text from image...', true);
    const worker = await Tesseract.createWorker('eng', 1, {
      ...TESS_OPTS,
      logger: m => {
        if (m.status === 'recognizing text')
          sts(isEl, `OCR: ${Math.round((m.progress||0)*100)}%`, true);
      }
    });
    const res = await worker.recognize(cv.toDataURL());
    ocrWords = (res.data.words||[]).map(w => ({
      text: w.text,
      bbox: {x:w.bbox.x0, y:w.bbox.y0, w:w.bbox.x1-w.bbox.x0, h:w.bbox.y1-w.bbox.y0},
    }));
    await worker.terminate();

    // Build text + word map
    let fullText = ''; const wMap = [];
    ocrWords.forEach((w,i) => {
      const s = fullText.length;
      fullText += w.text;
      wMap.push({idx:i, start:s, end:fullText.length});
      fullText += ' ';
    });

    // Rampart detection
    sts(isEl, 'Running Rampart PII detection...', true);
    const { redacted, spans } = await detectWithPositions(fullText);
    imgRedTxt = redacted;

    // Map spans to bounding boxes
    imgDets = [];
    for (const s of spans) {
      const hits = wMap.filter(wm => wm.start < s.end && wm.end > s.start);
      if (!hits.length) continue;
      const bbs = hits.map(h => ocrWords[h.idx].bbox);
      const pad = 4;
      const bx = Math.min(...bbs.map(b=>b.x))-pad;
      const by = Math.min(...bbs.map(b=>b.y))-pad;
      const bx2 = Math.max(...bbs.map(b=>b.x+b.w))+pad;
      const by2 = Math.max(...bbs.map(b=>b.y+b.h))+pad;
      imgDets.push({
        type: s.label, label: LABELS[s.label]||s.label,
        text: s.text, ph: s.ph,
        bbox: {x:bx, y:by, w:bx2-bx, h:by2-by},
        redacted: true,
      });
    }

    sbl.classList.remove('on');
    renderImgEnts();
    render();

    if (imgDets.length) {
      sts(isEl, `Rampart found ${imgDets.length} PII item${imgDets.length>1?'s':''}.`);
      ira.disabled = false; iex.disabled = false; ict.disabled = false;
    } else {
      sts(isEl, 'Rampart detected no PII. Use manual selection if needed.');
      ict.disabled = false;
    }
  } catch (e) {
    console.error(e); sts(isEl, 'Error: ' + e.message); sbl.classList.remove('on');
  }
  isc.disabled = false;
});

function renderImgEnts() {
  iep.style.display = 'block'; iec.textContent = imgDets.length;
  if (!imgDets.length) { ielEl.innerHTML = '<p style="color:var(--mt);font-style:italic;font-size:.82rem">No PII detected.</p>'; return; }
  ielEl.innerHTML = '';
  imgDets.forEach((d,i) => {
    const el = document.createElement('div'); el.className = 'en';
    el.innerHTML = `<input type="checkbox" ${d.redacted?'checked':''} data-i="${i}"><span class="et">${d.label}</span><span class="ev">${esc(mask(d.text))}</span><span class="ep">${esc(d.ph)}</span>`;
    el.querySelector('input').addEventListener('change', e => { imgDets[i].redacted = e.target.checked; render(); });
    ielEl.appendChild(el);
  });
}

// Controls
ira.addEventListener('click', () => { imgDets.forEach(d=>d.redacted=true); render(); renderImgEnts(); iex.disabled=false; sts(isEl,'All PII redacted.'); });
ist.addEventListener('change', () => render());
iex.addEventListener('click', () => { render(); const a=document.createElement('a');a.download='shielded-image.png';a.href=cv.toDataURL('image/png');a.click();sts(isEl,'Shielded image downloaded.'); });
ict.addEventListener('click', () => { if(!imgRedTxt)return; navigator.clipboard.writeText(imgRedTxt).then(()=>toast('Shielded OCR text copied')); });
irs.addEventListener('click', () => { origImg=null;ocrWords=[];imgDets=[];manRegs=[];imgRedTxt='';ws.style.display='none';dz.style.display='';fi.value='';iep.style.display='none';ira.disabled=true;iex.disabled=true;ict.disabled=true;sts(isEl,''); });
