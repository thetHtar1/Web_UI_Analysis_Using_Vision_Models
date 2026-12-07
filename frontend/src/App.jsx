import { useEffect, useMemo, useRef, useState } from 'react'

const MIN_SCAN_MS = 4200

const BACKBONE_STEPS = {
  resnet: 'Extracting ResNet-50 visual features (2048-d)',
  efficientnet: 'Extracting EfficientNet-B0 features (1280-d)',
  vit: 'Extracting ViT embedding (768-d)',
}

const DOMAIN_ICONS = {
  Banks: '🏦',
  Ecommerce: '🛒',
  Fashion: '👗',
  Homeware: '🛋️',
  Univeristies: '🎓',
  Universities: '🎓',
  General: '🌐',
}

export default function App() {
  const [screen, setScreen] = useState('upload') // upload | scanning | result
  const [catalog, setCatalog] = useState(null)
  const [catalogError, setCatalogError] = useState(null)
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState(null)
  const [domain, setDomain] = useState('')
  const [hint, setHint] = useState('')
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)

  useEffect(() => {
    fetch('/api/domains')
      .then((r) => {
        if (!r.ok) throw new Error()
        return r.json()
      })
      .then(setCatalog)
      .catch(() =>
        setCatalogError('Cannot reach the analysis server. Is the backend running on port 8000?'),
      )
  }, [])

  useEffect(() => () => preview && URL.revokeObjectURL(preview), [preview])

  const selected = catalog?.find((d) => d.key === domain) || null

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

  function pickDomain(key) {
    setDomain(key)
    setHint('')
  }

  async function startAnalysis() {
    setError(null)
    setScreen('scanning')
    const body = new FormData()
    body.append('file', file)
    body.append('domain', domain)
    if (hint) body.append('domain_hint', hint)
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
            <p>Industry-specific vision models · AE · TRU · US · PROTO</p>
          </div>
        </div>
        <Stepper screen={screen} />
      </header>

      <main>
        {screen === 'upload' && (
          <UploadScreen
            catalog={catalog}
            catalogError={catalogError}
            file={file}
            preview={preview}
            domain={domain}
            selected={selected}
            hint={hint}
            setHint={setHint}
            pickDomain={pickDomain}
            pickFile={pickFile}
            error={error}
            onStart={startAnalysis}
            onClear={reset}
          />
        )}
        {screen === 'scanning' && <ScanningScreen preview={preview} selected={selected} />}
        {screen === 'result' && (
          <ResultScreen result={result} selected={selected} preview={preview} file={file} onReset={reset} />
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

function UploadScreen({
  catalog, catalogError, file, preview, domain, selected, hint, setHint,
  pickDomain, pickFile, error, onStart, onClear,
}) {
  const inputRef = useRef(null)
  const [drag, setDrag] = useState(false)
  const industries = catalog?.filter((d) => !d.general) || []
  const general = catalog?.find((d) => d.general)

  return (
    <section className="card upload">
      <h2>Upload a website screenshot</h2>
      <p className="muted">
        Choose the website's industry. The screenshot is classified with that industry's own trained
        models — one per psychometric dimension.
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
        <input ref={inputRef} type="file" accept="image/*" hidden onChange={(e) => pickFile(e.target.files[0])} />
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
        <label>Website industry</label>
        {catalogError && <div className="error">{catalogError}</div>}
        {!catalog && !catalogError && <p className="muted small">Loading available models…</p>}

        {catalog && (
          <>
            <div className="domains">
              {industries.map((d) => (
                <button
                  key={d.key}
                  className={`domain ${domain === d.key ? 'on' : ''}`}
                  onClick={() => pickDomain(d.key)}
                >
                  <span className="dicon">{DOMAIN_ICONS[d.key] || '▣'}</span>
                  {d.label}
                </button>
              ))}
            </div>
            {general && (
              <button
                className={`domain general ${domain === general.key ? 'on' : ''}`}
                onClick={() => pickDomain(general.key)}
              >
                <span className="dicon">{DOMAIN_ICONS.General}</span>
                <span>
                  General <span className="muted small">· cross-industry models</span>
                </span>
              </button>
            )}
          </>
        )}
      </div>

      {selected?.general && selected.domain_hints.length > 0 && (
        <div className="field sub">
          <label>Closest industry (optional)</label>
          <p className="muted small">The general models also take the industry as an input.</p>
          <div className="chips">
            <button className={`chip ${hint === '' ? 'on' : ''}`} onClick={() => setHint('')}>
              Other / not listed
            </button>
            {selected.domain_hints.map((h) => (
              <button key={h.key} className={`chip ${hint === h.key ? 'on' : ''}`} onClick={() => setHint(h.key)}>
                {h.label}
              </button>
            ))}
          </div>
        </div>
      )}

      {selected && (
        <div className="model-list">
          <span className="eyebrow">{selected.label} models</span>
          <ul>
            {selected.models.map((m) => (
              <li key={m.file}>
                <b>{m.key}</b>
                <span>{m.name}</span>
                <span className="muted">
                  {m.algo} · {m.backbone_name}
                </span>
              </li>
            ))}
          </ul>
        </div>
      )}

      {error && <div className="error">{error}</div>}

      <button className="primary" disabled={!file || !domain} onClick={onStart}>
        Start scanning →
      </button>
    </section>
  )
}

/* ---------------- 2. Scanning ---------------- */

function ScanningScreen({ preview, selected }) {
  const steps = useMemo(
    () => [
      'Reading uploaded screenshot',
      ...selected.backbones.map((b) => BACKBONE_STEPS[b] || `Extracting ${b} features`),
      ...selected.models.map((m) => `${m.key} · ${m.name} — ${m.algo}`),
    ],
    [selected],
  )
  const [step, setStep] = useState(0)
  const [pct, setPct] = useState(0)

  useEffect(() => {
    const per = MIN_SCAN_MS / steps.length
    const t = setInterval(() => setStep((s) => Math.min(s + 1, steps.length - 1)), per)
    const start = performance.now()
    let raf
    const tick = () => {
      // ease toward 95 %; the last 5 % completes when the server answers
      setPct(Math.min(95, ((performance.now() - start) / MIN_SCAN_MS) * 95))
      raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => {
      clearInterval(t)
      cancelAnimationFrame(raf)
    }
  }, [steps])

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
        <span className="eyebrow">
          {DOMAIN_ICONS[selected.key]} {selected.label} models
        </span>
        <h2>Scanning interface…</h2>
        <p className="muted">Running the vision backbones and the {selected.models.length} trained classifiers.</p>

        <div className="progress">
          <div style={{ width: `${pct}%` }} />
        </div>
        <div className="pct">{Math.round(pct)}%</div>

        <ul className="steps">
          {steps.map((s, i) => (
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

function ResultScreen({ result, selected, preview, file, onReset }) {
  const good = result.results.filter((r) => r.label === 'Good').length
  const hintLabel = selected?.domain_hints.find((h) => h.key === result.domain_hint)?.label
  return (
    <section className="result">
      <div className="card summary">
        <img src={preview} alt="Analysed website" />
        <div>
          <span className="eyebrow">
            Analysis complete · {DOMAIN_ICONS[result.domain]} {result.domain_label} models
          </span>
          <h2>
            {good} of {result.results.length} dimensions rated <em className="good-text">Good</em>
          </h2>
          <p className="muted">
            {file?.name} · {result.image.width}×{result.image.height}px
            {result.general && <> · industry input: <b>{hintLabel || 'Other'}</b></>} ·{' '}
            {(result.timing_ms.total / 1000).toFixed(2)}s inference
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
        Probability = the model's predicted chance of class 1 (Good). Threshold 0.5. Each card shows
        the classifier and the vision backbone its features come from.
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
        <span>
          {r.algo} · {r.backbone}
        </span>
        <span>{conf}% confidence</span>
      </div>
    </div>
  )
}
