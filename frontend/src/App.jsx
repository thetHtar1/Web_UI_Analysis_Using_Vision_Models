import { useEffect, useRef, useState } from 'react'

const DOMAINS = ['Banks', 'Fashion', 'Homeware', 'Universities']
const MIN_SCAN_MS = 4200

const SCAN_STEPS = [
  'Reading uploaded screenshot',
  'Extracting ResNet-50 visual features (2048-d)',
  'Extracting ViT embedding (768-d)',
  'AE · Aesthetics — MLP',
  'TRU · Trust — Random Forest',
  'US · Usability — Random Forest',
  'PROTO · Prototypicality — XGBoost',
]

export default function App() {
  const [screen, setScreen] = useState('upload') // upload | scanning | result
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState(null)
  const [domain, setDomain] = useState('')
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)

  useEffect(() => () => preview && URL.revokeObjectURL(preview), [preview])

  function pickFile(f) {
    if (!f) return
    if (!f.type.startsWith('image/')) {
      setError('Please choose an image file (PNG, JPG, WEBP).')
      return
    }
    setError(null)
    setFile(f)
    setPreview(URL.createObjectURL(f))
  }

  async function startAnalysis() {
    setError(null)
    setScreen('scanning')
    const body = new FormData()
    body.append('file', file)
    body.append('domain', domain)
    try {
      const [res] = await Promise.all([
        fetch('/api/analyze', { method: 'POST', body }).then(async (r) => {
          const data = await r.json().catch(() => ({}))
          if (!r.ok) throw new Error(data.detail || `Server error ${r.status}`)
          return data
        }),
        new Promise((r) => setTimeout(r, MIN_SCAN_MS)),
      ])
      setResult(res)
      setScreen('result')
    } catch (e) {
      setError(
        e.message === 'Failed to fetch'
          ? 'Cannot reach the analysis server. Is the backend running on port 8000?'
          : e.message,
      )
      setScreen('upload')
    }
  }

  function reset() {
    setFile(null)
    setPreview(null)
    setResult(null)
    setError(null)
    setScreen('upload')
  }

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <span className="logo">◎</span>
          <div>
            <h1>Web UI Psychometric Analyzer</h1>
            <p>Vision-model test simulation · AE · TRU · US · PROTO</p>
          </div>
        </div>
        <Stepper screen={screen} />
      </header>

      <main>
        {screen === 'upload' && (
          <UploadScreen
            file={file}
            preview={preview}
            domain={domain}
            setDomain={setDomain}
            pickFile={pickFile}
            error={error}
            onStart={startAnalysis}
            onClear={reset}
          />
        )}
        {screen === 'scanning' && <ScanningScreen preview={preview} />}
        {screen === 'result' && (
          <ResultScreen result={result} preview={preview} file={file} onReset={reset} />
        )}
      </main>
    </div>
  )
}

function Stepper({ screen }) {
  const order = ['upload', 'scanning', 'result']
  const labels = ['Upload', 'Scan', 'Result']
  const idx = order.indexOf(screen)
  return (
    <ol className="stepper">
      {labels.map((l, i) => (
        <li key={l} className={i < idx ? 'done' : i === idx ? 'active' : ''}>
          <span>{i < idx ? '✓' : i + 1}</span>
          {l}
        </li>
      ))}
    </ol>
  )
}

/* ---------------- 1. Upload ---------------- */

function UploadScreen({ file, preview, domain, setDomain, pickFile, error, onStart, onClear }) {
  const inputRef = useRef(null)
  const [drag, setDrag] = useState(false)

  return (
    <section className="card upload">
      <h2>Upload a website screenshot</h2>
      <p className="muted">
        The image is analysed by four trained models, each judging one psychometric dimension as
        Good or Bad.
      </p>

      <div
        className={`dropzone ${drag ? 'drag' : ''} ${preview ? 'has-file' : ''}`}
        onClick={() => inputRef.current?.click()}
        onDragOver={(e) => {
          e.preventDefault()
          setDrag(true)
        }}
        onDragLeave={() => setDrag(false)}
        onDrop={(e) => {
          e.preventDefault()
          setDrag(false)
          pickFile(e.dataTransfer.files[0])
        }}
      >
        <input
          ref={inputRef}
          type="file"
          accept="image/*"
          hidden
          onChange={(e) => pickFile(e.target.files[0])}
        />
        {preview ? (
          <img src={preview} alt="Uploaded website" />
        ) : (
          <div className="dz-empty">
            <div className="dz-icon">⇪</div>
            <strong>Drop an image here or click to browse</strong>
            <span className="muted">PNG, JPG or WEBP · full-page or above-the-fold screenshot</span>
          </div>
        )}
      </div>

      {file && (
        <div className="file-row">
          <span>
            {file.name} · {(file.size / 1024).toFixed(0)} KB
          </span>
          <button className="link" onClick={onClear}>
            Remove
          </button>
        </div>
      )}

      <div className="field">
        <label>Website domain</label>
        <p className="muted small">The models were trained with the site's domain as an input feature.</p>
        <div className="chips">
          {DOMAINS.map((d) => (
            <button
              key={d}
              className={`chip ${domain === d ? 'on' : ''}`}
              onClick={() => setDomain(d)}
            >
              {d}
            </button>
          ))}
        </div>
      </div>

      {error && <div className="error">{error}</div>}

      <button className="primary" disabled={!file || !domain} onClick={onStart}>
        Start scanning →
      </button>
    </section>
  )
}

/* ---------------- 2. Scanning ---------------- */

function ScanningScreen({ preview }) {
  const [step, setStep] = useState(0)
  const [pct, setPct] = useState(0)

  useEffect(() => {
    const per = MIN_SCAN_MS / SCAN_STEPS.length
    const t = setInterval(() => setStep((s) => Math.min(s + 1, SCAN_STEPS.length - 1)), per)
    const start = performance.now()
    let raf
    const tick = () => {
      // ease toward 95 %; the last 5 % completes when the server answers
      const p = Math.min(95, ((performance.now() - start) / MIN_SCAN_MS) * 95)
      setPct(p)
      raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => {
      clearInterval(t)
      cancelAnimationFrame(raf)
    }
  }, [])

  return (
    <section className="card scanning">
      <div className="scan-frame">
        <img src={preview} alt="Scanning" />
        <div className="scan-grid" />
        <div className="scan-line" />
        <span className="corner tl" />
        <span className="corner tr" />
        <span className="corner bl" />
        <span className="corner br" />
      </div>

      <div className="scan-side">
        <h2>Scanning interface…</h2>
        <p className="muted">Running the vision backbones and the four trained classifiers.</p>

        <div className="progress">
          <div style={{ width: `${pct}%` }} />
        </div>
        <div className="pct">{Math.round(pct)}%</div>

        <ul className="steps">
          {SCAN_STEPS.map((s, i) => (
            <li key={s} className={i < step ? 'done' : i === step ? 'active' : ''}>
              <span className="dot">{i < step ? '✓' : ''}</span>
              {s}
            </li>
          ))}
        </ul>
      </div>
    </section>
  )
}

/* ---------------- 3. Result ---------------- */

function ResultScreen({ result, preview, file, onReset }) {
  const good = result.results.filter((r) => r.label === 'Good').length
  return (
    <section className="result">
      <div className="card summary">
        <img src={preview} alt="Analysed website" />
        <div>
          <span className="eyebrow">Analysis complete</span>
          <h2>
            {good} of {result.results.length} dimensions rated <em className="good-text">Good</em>
          </h2>
          <p className="muted">
            {file?.name} · {result.image.width}×{result.image.height}px · domain{' '}
            <b>{result.domain}</b> · {(result.timing_ms.total / 1000).toFixed(2)}s inference
          </p>
          <button className="primary" onClick={onReset}>
            Analyse another website
          </button>
        </div>
      </div>

      <div className="grid">
        {result.results.map((r) => (
          <ResultCard key={r.key} r={r} />
        ))}
      </div>

      <p className="muted small note">
        Probability = model's predicted chance of class 1 (Good). Threshold 0.5. Features: ResNet-50
        global-average-pool (TRU, US, PROTO) and ViT CLS token (AE), plus one-hot domain.
      </p>
    </section>
  )
}

function ResultCard({ r }) {
  const isGood = r.label === 'Good'
  const pct = Math.round(r.prob_good * 100)
  const conf = Math.round((isGood ? r.prob_good : 1 - r.prob_good) * 100)
  return (
    <div className={`card rcard ${isGood ? 'good' : 'bad'}`}>
      <div className="rhead">
        <div>
          <span className="rkey">{r.key}</span>
          <h3>{r.name}</h3>
        </div>
        <span className={`badge ${isGood ? 'good' : 'bad'}`}>{isGood ? '✓ Good' : '✕ Bad'}</span>
      </div>
      <div className="meter">
        <div className="fill" style={{ width: `${pct}%` }} />
        <div className="threshold" />
      </div>
      <div className="mrow">
        <span>Bad</span>
        <span>
          P(Good) <b>{pct}%</b>
        </span>
        <span>Good</span>
      </div>
      <div className="rfoot">
        <span>{r.algo}</span>
        <span>{conf}% confidence</span>
      </div>
    </div>
  )
}
