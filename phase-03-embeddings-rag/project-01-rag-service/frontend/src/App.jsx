import { useCallback, useEffect, useMemo, useRef, useState } from 'react'

const EXAMPLES = [
  'How does HNSW trade recall for speed?',
  'How is a document chunked and embedded?',
  'How do retries and circuit breakers work together?',
  'What makes a RAG answer grounded?',
  'How should query logs protect privacy?',
]

const REASON_LABELS = {
  no_relevant_evidence: 'No passage in the corpus scored high enough to be evidence.',
  insufficient_evidence: 'The evidence retrieved did not actually answer the question.',
  ungrounded_answer: 'The draft answer failed citation coverage validation.',
  invalid_model_output: 'The model returned an invalid structured response.',
  index_not_ready: 'The vector index is not ready yet.',
}

async function api(path, options) {
  const response = await fetch(path, options)
  const text = await response.text()
  let data = null
  try {
    data = text ? JSON.parse(text) : null
  } catch {
    data = null
  }
  if (!response.ok) {
    const message = data?.error?.message || `Request failed with HTTP ${response.status}`
    throw new Error(message)
  }
  return data
}

function formatNumber(value) {
  if (typeof value !== 'number') return '-'
  return value.toLocaleString()
}

function shortDocId(docId) {
  if (!docId) return ''
  const parts = docId.split('/')
  if (parts.length <= 2) return docId
  return `.../${parts.slice(-2).join('/')}`
}

function formatBytes(value) {
  if (typeof value !== 'number') return '-'
  if (value < 1024) return `${value} B`
  if (value < 1024 * 1024) return `${(value / 1024).toFixed(1)} KB`
  return `${(value / (1024 * 1024)).toFixed(1)} MB`
}

function encodeDocPath(docId) {
  return String(docId)
    .split('/')
    .map((part) => encodeURIComponent(part))
    .join('/')
}

function ProviderBadge({ stats }) {
  const mode = stats?.providers?.mode
  const label =
    mode === 'local'
      ? 'Local demo providers'
      : mode === 'fake'
        ? 'Test providers'
        : mode === 'openai-compatible'
          ? 'OpenAI-compatible'
          : 'Provider unknown'
  return (
    <span className={`badge badge-${mode || 'unknown'}`} title="The provider mode reported by /v1/stats">
      <span className="badge-dot" />
      {label}
    </span>
  )
}

function AnswerText({ text }) {
  const parts = String(text || '').split(/(\[\d{1,2}\])/g)
  return (
    <p className="answer-text">
      {parts.map((part, index) =>
        /^\[\d{1,2}\]$/.test(part) ? (
          <span className="citation-marker" key={index}>
            {part}
          </span>
        ) : (
          <span key={index}>{part}</span>
        ),
      )}
    </p>
  )
}

function CitationCard({ citation }) {
  return (
    <li className="citation-card">
      <div className="citation-head">
        <span className="citation-number">[{citation.marker ?? '?'}]</span>
        <div className="citation-title">
          <strong>{citation.title}</strong>
          <span className="citation-path">{citation.doc_id}</span>
        </div>
        {typeof citation.score === 'number' && (
          <span className="score-pill">{citation.score.toFixed(3)}</span>
        )}
      </div>
      <div className="citation-meta">
        {citation.heading} &middot; lines {citation.lines?.[0]}-{citation.lines?.[1]}
      </div>
      <p className="citation-excerpt">{citation.excerpt}</p>
      {citation.url && (
        <a className="citation-link" href={citation.url} target="_blank" rel="noreferrer">
          Open source lines
        </a>
      )}
    </li>
  )
}

function AbstentionCard({ result }) {
  const reason = result.abstention_reason || 'no_relevant_evidence'
  return (
    <div className="abstention">
      <div className="abstention-icon" aria-hidden="true">
        !
      </div>
      <div>
        <h3>The service refused to guess</h3>
        <p>{REASON_LABELS[reason] || reason}</p>
        <code className="reason-code">{reason}</code>
        {result.closest_sources?.length > 0 && (
          <div className="closest-sources">
            <span>Closest material (not evidence):</span>
            <ul>
              {result.closest_sources.map((source, index) => (
                <li key={`${source.doc_id}-${index}`}>
                  <span>{source.heading || source.doc_id}</span>
                  <span className="closest-path">{shortDocId(source.doc_id)}</span>
                  <span className="score-pill">{Number(source.score).toFixed(3)}</span>
                </li>
              ))}
            </ul>
          </div>
        )}
      </div>
    </div>
  )
}

function DebugPanel({ result }) {
  return (
    <details className="debug-panel">
      <summary>Debug payload</summary>
      <div className="debug-grid">
        <div>
          <h4>Timings (ms)</h4>
          <pre>{JSON.stringify(result.timings_ms, null, 2)}</pre>
        </div>
        <div>
          <h4>Usage</h4>
          <pre>{JSON.stringify(result.usage, null, 2)}</pre>
        </div>
        <div>
          <h4>Retrieval</h4>
          <pre>
            {JSON.stringify(
              {
                returned: result.debug?.retrieved?.length ?? 0,
                deduplicated: result.debug?.deduplicated?.length ?? 0,
                dropped: result.debug?.dropped ?? [],
                used_tokens: result.debug?.used_tokens,
                budget_tokens: result.debug?.budget_tokens,
              },
              null,
              2,
            )}
          </pre>
        </div>
      </div>
    </details>
  )
}

function DocumentsPanel() {
  const [documents, setDocuments] = useState([])
  const [query, setQuery] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [selected, setSelected] = useState(null)
  const [detail, setDetail] = useState(null)

  useEffect(() => {
    let cancelled = false
    setLoading(true)
    api('/v1/documents?limit=200')
      .then((data) => {
        if (!cancelled) setDocuments(data?.documents || [])
      })
      .catch((err) => {
        if (!cancelled) setError(err.message)
      })
      .finally(() => {
        if (!cancelled) setLoading(false)
      })
    return () => {
      cancelled = true
    }
  }, [])

  const filtered = useMemo(() => {
    const needle = query.trim().toLowerCase()
    if (!needle) return documents
    return documents.filter(
      (doc) =>
        doc.doc_id.toLowerCase().includes(needle) ||
        doc.title.toLowerCase().includes(needle),
    )
  }, [documents, query])

  async function openDocument(docId) {
    setSelected(docId)
    setDetail(null)
    try {
      const data = await api(`/v1/documents/${docId}`)
      setDetail(data)
    } catch (err) {
      setError(err.message)
    }
  }

  return (
    <div className="documents-layout">
      <section className="documents-list">
        <div className="panel-heading">
          <h2>Corpus documents</h2>
          <span className="count-pill">{documents.length}</span>
        </div>
        <input
          className="text-input"
          placeholder="Filter by path or title"
          value={query}
          onChange={(event) => setQuery(event.target.value)}
        />
        {loading && <p className="muted">Loading documents...</p>}
        {error && <p className="error-text">{error}</p>}
        <ul className="document-list">
          {filtered.map((doc) => (
            <li key={doc.doc_id}>
              <button
                type="button"
                className={`document-row ${selected === doc.doc_id ? 'active' : ''}`}
                onClick={() => openDocument(doc.doc_id)}
              >
                <span className="document-title">{doc.title}</span>
                <span className="document-path">{doc.doc_id}</span>
                <span className="document-meta">
                  {doc.chunk_count} chunks
                  {doc.phase ? ` · phase ${doc.phase}` : ''}
                  {doc.topic ? ` · topic ${doc.topic}` : ''}
                </span>
              </button>
            </li>
          ))}
        </ul>
      </section>

      <section className="document-detail">
        {!selected && <p className="muted">Select a document to inspect its chunks.</p>}
        {selected && !detail && <p className="muted">Loading chunks...</p>}
        {detail && (
          <>
            <div className="panel-heading">
              <h2>{detail.title}</h2>
              <span className="count-pill">{detail.chunks.length}</span>
            </div>
            <p className="document-path large">{detail.doc_id}</p>
            <ul className="chunk-list">
              {detail.chunks.map((chunk) => (
                <li key={chunk.chunk_id}>
                  <div className="chunk-head">
                    <span className="chunk-ordinal">#{chunk.ordinal}</span>
                    <span>{chunk.heading_path || '(no heading)'}</span>
                  </div>
                  <div className="chunk-meta">
                    lines {chunk.start_line}-{chunk.end_line} &middot; {chunk.chunk_id}
                  </div>
                </li>
              ))}
            </ul>
          </>
        )}
      </section>
    </div>
  )
}

function UploadsPanel({
  uploads,
  loading,
  loadError,
  onRefresh,
  onUploaded,
  onAskDocument,
  adminToken,
  setAdminToken,
}) {
  const [file, setFile] = useState(null)
  const [title, setTitle] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const formRef = useRef(null)

  async function submit(event) {
    event.preventDefault()
    if (!file) {
      setError('Choose a PDF first.')
      return
    }
    const form = new FormData()
    form.append('file', file)
    if (title.trim()) form.append('title', title.trim())
    setBusy(true)
    setError('')
    setNotice('')
    try {
      const headers = adminToken ? { Authorization: `Bearer ${adminToken}` } : undefined
      const data = await api('/v1/uploads', { method: 'POST', body: form, headers })
      const doc = data?.document
      const chunks = data?.ingest?.chunks_inserted ?? 0
      setNotice(
        `Indexed ${doc?.title || 'the PDF'} (${doc?.pages ?? '?'} pages, ${chunks} new chunks).`,
      )
      setFile(null)
      setTitle('')
      formRef.current?.reset()
      await onUploaded?.(doc)
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  async function remove(doc) {
    if (!window.confirm(`Delete "${doc.title}" and its chunks?`)) return
    setError('')
    setNotice('')
    try {
      const headers = adminToken ? { Authorization: `Bearer ${adminToken}` } : undefined
      await api(`/v1/uploads/${encodeDocPath(doc.doc_id)}`, { method: 'DELETE', headers })
      setNotice(`Deleted ${doc.filename || doc.doc_id}.`)
      await onUploaded?.(null, doc.doc_id)
    } catch (err) {
      setError(err.message)
    }
  }

  return (
    <div className="uploads-layout">
      <section className="uploads-form-card">
        <div className="panel-heading">
          <h2>Upload a PDF</h2>
          <span className="count-pill">PDF</span>
        </div>
        <p className="muted">
          Text is extracted, chunked, and embedded into the same index as the corpus. The PDF
          itself is never stored. Up to 15&nbsp;MB and 150 pages, selectable text only.
        </p>
        <form className="upload-form" ref={formRef} onSubmit={submit}>
          <label className="dropzone">
            <input
              type="file"
              accept="application/pdf,.pdf"
              onChange={(event) => setFile(event.target.files?.[0] || null)}
            />
            <span className="dropzone-title">{file ? file.name : 'Choose a PDF file'}</span>
            <span className="dropzone-meta">
              {file ? formatBytes(file.size) : 'or drop it onto the picker'}
            </span>
          </label>
          <label className="field">
            <span>Title override (optional)</span>
            <input
              type="text"
              maxLength={200}
              placeholder="Defaults to the PDF metadata or filename"
              value={title}
              onChange={(event) => setTitle(event.target.value)}
            />
          </label>
          <label className="field">
            <span>Admin token (hosted only)</span>
            <input
              type="password"
              placeholder="Not needed for the local demo"
              value={adminToken}
              onChange={(event) => setAdminToken(event.target.value)}
            />
          </label>
          <button type="submit" className="primary-button" disabled={busy}>
            {busy ? 'Extracting and indexing...' : 'Upload and index'}
          </button>
        </form>
        {error && <div className="banner banner-error">{error}</div>}
        {notice && <div className="banner banner-success">{notice}</div>}
      </section>

      <section className="uploads-list-card">
        <div className="panel-heading">
          <h2>Uploaded documents</h2>
          <span className="count-pill">{uploads.length}</span>
          <button type="button" className="link-button" onClick={onRefresh}>
            Refresh
          </button>
        </div>
        {loading && <p className="muted">Loading uploads...</p>}
        {loadError && <p className="error-text">{loadError}</p>}
        {!loading && !uploads.length && (
          <p className="muted">
            No uploads yet. Any PDF you add here can be asked about on its own or together with
            the corpus.
          </p>
        )}
        <ul className="upload-list">
          {uploads.map((doc) => (
            <li key={doc.doc_id} className="upload-row">
              <div className="upload-info">
                <strong>{doc.title}</strong>
                <span className="document-path">{doc.doc_id}</span>
                <span className="document-meta">
                  {doc.filename || 'upload.pdf'} &middot; {doc.pages ?? '?'} pages &middot;{' '}
                  {doc.chunk_count} chunks &middot; {formatBytes(doc.byte_size)}
                </span>
              </div>
              <div className="upload-actions">
                <button
                  type="button"
                  className="secondary-button"
                  onClick={() => onAskDocument(doc.doc_id)}
                >
                  Ask this PDF
                </button>
                <button type="button" className="danger-button" onClick={() => remove(doc)}>
                  Delete
                </button>
              </div>
            </li>
          ))}
        </ul>
      </section>
    </div>
  )
}

export default function App() {
  const [tab, setTab] = useState('ask')
  const [question, setQuestion] = useState(EXAMPLES[0])
  const [phase, setPhase] = useState('')
  const [topic, setTopic] = useState('')
  const [docType, setDocType] = useState('')
  const [scope, setScope] = useState('')
  const [uploads, setUploads] = useState([])
  const [uploadsLoading, setUploadsLoading] = useState(false)
  const [uploadsError, setUploadsError] = useState('')
  const [adminToken, setAdminTokenState] = useState(
    () => window.sessionStorage?.getItem('sourceline-admin-token') || '',
  )
  const [debugOn, setDebugOn] = useState(false)
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [stats, setStats] = useState(null)
  const [statsError, setStatsError] = useState('')
  const inputRef = useRef(null)

  const loadStats = useCallback(() => {
    api('/v1/stats')
      .then((data) => {
        setStats(data)
        setStatsError('')
      })
      .catch((err) => setStatsError(err.message))
  }, [])

  const loadUploads = useCallback(() => {
    setUploadsLoading(true)
    return api('/v1/uploads')
      .then((data) => {
        setUploads(data?.uploads || [])
        setUploadsError('')
      })
      .catch((err) => setUploadsError(err.message))
      .finally(() => setUploadsLoading(false))
  }, [])

  const setAdminToken = useCallback((value) => {
    setAdminTokenState(value)
    try {
      if (value) window.sessionStorage?.setItem('sourceline-admin-token', value)
      else window.sessionStorage?.removeItem('sourceline-admin-token')
    } catch {
      // sessionStorage can be unavailable; the in-memory token still works.
    }
  }, [])

  useEffect(() => {
    loadStats()
    loadUploads()
  }, [loadStats, loadUploads])

  useEffect(() => {
    inputRef.current?.focus()
  }, [tab])

  const scopedUpload = useMemo(
    () => uploads.find((doc) => doc.doc_id === scope) || null,
    [uploads, scope],
  )

  async function ask(event) {
    event?.preventDefault()
    const trimmed = question.trim()
    if (trimmed.length < 3) {
      setError('Ask a question with at least three characters.')
      return
    }
    setLoading(true)
    setError('')
    try {
      const filters = {}
      if (scope) {
        // A scope always wins over the phase/topic/type filters: uploaded PDFs have no
        // phase, so combining them would silently return nothing.
        filters.path_prefix = scope
      } else {
        if (phase) filters.phase = Number(phase)
        if (topic) filters.topic = Number(topic)
        if (docType) filters.doc_type = docType
      }
      const payload = { question: trimmed, debug: debugOn }
      if (Object.keys(filters).length) payload.filters = filters
      const data = await api('/v1/query', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      })
      setResult(data)
    } catch (err) {
      setError(err.message)
      setResult(null)
    } finally {
      setLoading(false)
    }
  }

  async function handleUploadChanged(doc, deletedId) {
    await loadUploads()
    loadStats()
    if (doc?.doc_id) {
      setScope(doc.doc_id)
      setTab('ask')
      setResult(null)
    } else if (deletedId && scope === deletedId) {
      setScope('')
    }
  }

  function resetFilters() {
    setPhase('')
    setTopic('')
    setDocType('')
    setScope('')
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark">S</div>
          <div>
            <h1>Sourceline</h1>
            <p>Grounded answers with verifiable citations</p>
          </div>
        </div>
        <div className="topbar-right">
          <ProviderBadge stats={stats} />
          <span className={`status-pill ${stats?.index?.status || 'unknown'}`}>
            index {stats?.index?.status || 'unknown'}
          </span>
        </div>
      </header>

      <nav className="tabs">
        <button
          type="button"
          className={tab === 'ask' ? 'active' : ''}
          onClick={() => setTab('ask')}
        >
          Ask
        </button>
        <button
          type="button"
          className={tab === 'documents' ? 'active' : ''}
          onClick={() => setTab('documents')}
        >
          Documents
        </button>
        <button
          type="button"
          className={tab === 'uploads' ? 'active' : ''}
          onClick={() => setTab('uploads')}
        >
          Upload PDF
        </button>
        <button
          type="button"
          className={tab === 'about' ? 'active' : ''}
          onClick={() => setTab('about')}
        >
          How it works
        </button>
      </nav>

      <main>
        {statsError && (
          <div className="banner banner-error">
            Could not load service stats: {statsError}. Is the API running on port 8000?
            <button type="button" className="link-button" onClick={loadStats}>
              Retry
            </button>
          </div>
        )}

        {tab === 'ask' && (
          <div className="ask-layout">
            <section className="ask-main">
              <form className="ask-form" onSubmit={ask}>
                <label htmlFor="question">
                  {scopedUpload
                    ? `Ask "${scopedUpload.title}"`
                    : scope
                      ? 'Ask across your uploads'
                      : 'Ask the corpus'}
                </label>
                <div className="ask-row">
                  <textarea
                    id="question"
                    ref={inputRef}
                    rows={2}
                    value={question}
                    onChange={(event) => setQuestion(event.target.value)}
                    onKeyDown={(event) => {
                      if (event.key === 'Enter' && (event.metaKey || event.ctrlKey)) {
                        ask(event)
                      }
                    }}
                    placeholder={
                      scope
                        ? 'What does this document say about...? Ctrl+Enter to ask.'
                        : 'What do you want to know? Ctrl+Enter to ask.'
                    }
                  />
                  <button type="submit" className="primary-button" disabled={loading}>
                    {loading ? 'Retrieving...' : 'Ask'}
                  </button>
                </div>
              </form>

              <div className="example-row">
                {EXAMPLES.map((example) => (
                  <button
                    type="button"
                    key={example}
                    className="example-chip"
                    onClick={() => {
                      setQuestion(example)
                      inputRef.current?.focus()
                    }}
                  >
                    {example}
                  </button>
                ))}
              </div>

              {scope && (
                <div className="scope-hint">
                  <span>
                    Scope: <strong>{scopedUpload ? scopedUpload.title : 'all uploaded PDFs'}</strong>
                  </span>
                  <button type="button" className="link-button" onClick={() => setScope('')}>
                    Search the whole corpus instead
                  </button>
                </div>
              )}

              {error && <div className="banner banner-error">{error}</div>}

              {loading && (
                <div className="loading-card">
                  <span className="spinner" />
                  Validating, embedding, retrieving, and grounding the answer...
                </div>
              )}

              {result && !loading && (
                <article className={`result-card ${result.abstained ? 'abstained' : ''}`}>
                  <div className="result-head">
                    <span className={`answer-state ${result.abstained ? 'refused' : 'grounded'}`}>
                      {result.abstained ? 'Abstained' : 'Grounded answer'}
                    </span>
                    <span className="request-id">{result.request_id}</span>
                  </div>

                  {result.abstained ? (
                    <AbstentionCard result={result} />
                  ) : (
                    <>
                      <AnswerText text={result.answer} />
                      {result.degraded && (
                        <p className="degraded-note">
                          Degraded mode: {result.degraded.mode} ({result.degraded.reason})
                        </p>
                      )}
                      <h3 className="section-title">
                        Citations <span className="count-pill">{result.citations.length}</span>
                      </h3>
                      <ul className="citation-list">
                        {result.citations.map((citation) => (
                          <CitationCard key={`${citation.marker}-${citation.chunk_id}`} citation={citation} />
                        ))}
                      </ul>
                    </>
                  )}

                  <div className="result-footer">
                    <span>
                      {result.index?.document_count} documents &middot;{' '}
                      {result.index?.chunk_count} chunks
                    </span>
                    <span>
                      {result.timings_ms?.total ?? 0} ms &middot; {result.usage?.total_tokens ?? 0}{' '}
                      tokens
                    </span>
                    <span>
                      {result.model?.embedding} + {result.model?.chat}
                    </span>
                  </div>

                  {debugOn && result.debug && <DebugPanel result={result} />}
                </article>
              )}

              {!result && !loading && !error && (
                <div className="empty-state">
                  <h2>Answers with receipts</h2>
                  <p>
                    Every factual sentence must cite a retrieved passage. If the corpus does not
                    contain enough evidence, Sourceline abstains instead of guessing.
                  </p>
                </div>
              )}
            </section>

            <aside className="ask-sidebar">
              <section className="side-card">
                <div className="panel-heading">
                  <h3>Question scope</h3>
                  {scope && (
                    <button type="button" className="link-button" onClick={() => setScope('')}>
                      Clear
                    </button>
                  )}
                </div>
                <label className="field">
                  <span>Search in</span>
                  <select value={scope} onChange={(event) => setScope(event.target.value)}>
                    <option value="">Entire corpus</option>
                    <option value="uploads/">All uploaded PDFs</option>
                    {uploads.map((doc) => (
                      <option key={doc.doc_id} value={doc.doc_id}>
                        {doc.title}
                      </option>
                    ))}
                  </select>
                </label>
                <p className="scope-note">
                  {scope
                    ? 'Answers are limited to the selected upload. Corpus filters are ignored while a PDF scope is active.'
                    : uploads.length
                      ? 'Upload a PDF on the Upload tab, then ask about it here.'
                      : 'Scope an answer to a specific uploaded PDF by adding one first.'}
                </p>
              </section>

              <section className="side-card">
                <h3>Service</h3>
                <dl className="stats-grid">
                  <div>
                    <dt>Documents</dt>
                    <dd>{formatNumber(stats?.document_count)}</dd>
                  </div>
                  <div>
                    <dt>Chunks</dt>
                    <dd>{formatNumber(stats?.chunk_count)}</dd>
                  </div>
                  <div>
                    <dt>Index</dt>
                    <dd>{stats?.index?.status || '-'}</dd>
                  </div>
                  <div>
                    <dt>Mode</dt>
                    <dd>{stats?.providers?.mode || '-'}</dd>
                  </div>
                </dl>
                <p className="profile-key" title={stats?.index?.profile}>
                  {stats?.index?.profile || 'No profile loaded'}
                </p>
              </section>

              <section className="side-card">
                <div className="panel-heading">
                  <h3>Filters</h3>
                  <button type="button" className="link-button" onClick={resetFilters}>
                    Clear
                  </button>
                </div>
                <label className="field">
                  <span>Phase</span>
                  <select
                    value={phase}
                    disabled={Boolean(scope)}
                    onChange={(event) => setPhase(event.target.value)}
                  >
                    <option value="">Any</option>
                    <option value="1">1 - LLM fundamentals</option>
                    <option value="2">2 - LLM APIs</option>
                    <option value="3">3 - Embeddings and RAG</option>
                    <option value="4">4 - Production</option>
                  </select>
                </label>
                <label className="field">
                  <span>Topic</span>
                  <input
                    type="number"
                    min="1"
                    max="64"
                    placeholder="Any"
                    value={topic}
                    disabled={Boolean(scope)}
                    onChange={(event) => setTopic(event.target.value)}
                  />
                </label>
                <label className="field">
                  <span>Document type</span>
                  <select
                    value={docType}
                    disabled={Boolean(scope)}
                    onChange={(event) => setDocType(event.target.value)}
                  >
                    <option value="">Any</option>
                    <option value="notes">Notes</option>
                    <option value="readme">README</option>
                    <option value="meta">Meta</option>
                    <option value="other">Other</option>
                  </select>
                </label>
                {scope && <p className="scope-note">Filters are ignored while a PDF scope is active.</p>}
                <label className="checkbox">
                  <input
                    type="checkbox"
                    checked={debugOn}
                    onChange={(event) => setDebugOn(event.target.checked)}
                  />
                  Return debug payload
                </label>
              </section>
            </aside>
          </div>
        )}

        {tab === 'documents' && <DocumentsPanel />}

        {tab === 'uploads' && (
          <UploadsPanel
            uploads={uploads}
            loading={uploadsLoading}
            loadError={uploadsError}
            onRefresh={loadUploads}
            onUploaded={handleUploadChanged}
            onAskDocument={(docId) => {
              setScope(docId)
              setTab('ask')
              setResult(null)
            }}
            adminToken={adminToken}
            setAdminToken={setAdminToken}
          />
        )}

        {tab === 'about' && (
          <section className="about">
            <h2>How Sourceline answers</h2>
            <ol className="pipeline">
              <li>
                <strong>Validate.</strong> The question is normalised and bounded; filters are
                checked against a fixed allow-list.
              </li>
              <li>
                <strong>Embed.</strong> The question becomes a 1536-dimensional vector. In this
                demo the embedder is a deterministic signed hashing model running locally.
              </li>
              <li>
                <strong>Retrieve.</strong> pgvector returns candidates from the active embedding
                profile; a lexical fallback covers embedder outages.
              </li>
              <li>
                <strong>Assemble.</strong> Duplicate text is dropped, a score floor removes weak
                candidates, and evidence is packed into a measured token budget.
              </li>
              <li>
                <strong>Generate.</strong> The model must answer only from the numbered evidence
                and cite every factual sentence.
              </li>
              <li>
                <strong>Validate or abstain.</strong> Citation markers and sentence coverage are
                checked. A failed answer becomes a deliberate abstention.
              </li>
            </ol>
            <div className="about-grid">
              <div className="side-card">
                <h3>Hand-written core</h3>
                <p>
                  SQL, chunking, budgeting, citation validation, retries, and the circuit breaker
                  are written directly in this repository. No ORM and no RAG framework.
                </p>
              </div>
              <div className="side-card">
                <h3>Offline by default</h3>
                <p>
                  The one-command demo uses deterministic local providers, so it runs without an
                  API key. Set <code>SOURCELINE_PROVIDER_MODE=openai</code> and a key to use a real
                  model.
                </p>
              </div>
              <div className="side-card">
                <h3>Refusal is a feature</h3>
                <p>
                  If retrieval finds nothing above the score floor, or citations do not cover the
                  answer, the response is a typed abstention with a reason.
                </p>
              </div>
              <div className="side-card">
                <h3>Bring your own PDF</h3>
                <p>
                  Upload a text-based PDF on the Upload tab. Its text is chunked and embedded into
                  the same index, then questions can be scoped to that document. The raw file is
                  never stored.
                </p>
              </div>
            </div>
          </section>
        )}
      </main>

      <footer className="footer">
        <span>Sourceline v1</span>
        <span>
          API: <a href="/docs">/docs</a> &middot; Ready: <a href="/v1/ready">/v1/ready</a>
        </span>
      </footer>
    </div>
  )
}
