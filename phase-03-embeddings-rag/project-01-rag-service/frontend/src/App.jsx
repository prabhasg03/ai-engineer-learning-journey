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

export default function App() {
  const [tab, setTab] = useState('ask')
  const [question, setQuestion] = useState(EXAMPLES[0])
  const [phase, setPhase] = useState('')
  const [topic, setTopic] = useState('')
  const [docType, setDocType] = useState('')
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

  useEffect(() => {
    loadStats()
  }, [loadStats])

  useEffect(() => {
    inputRef.current?.focus()
  }, [tab])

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
      if (phase) filters.phase = Number(phase)
      if (topic) filters.topic = Number(topic)
      if (docType) filters.doc_type = docType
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

  function resetFilters() {
    setPhase('')
    setTopic('')
    setDocType('')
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
                <label htmlFor="question">Ask the corpus</label>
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
                    placeholder="What do you want to know? Ctrl+Enter to ask."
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
                  <select value={phase} onChange={(event) => setPhase(event.target.value)}>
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
                    onChange={(event) => setTopic(event.target.value)}
                  />
                </label>
                <label className="field">
                  <span>Document type</span>
                  <select value={docType} onChange={(event) => setDocType(event.target.value)}>
                    <option value="">Any</option>
                    <option value="notes">Notes</option>
                    <option value="readme">README</option>
                    <option value="meta">Meta</option>
                    <option value="other">Other</option>
                  </select>
                </label>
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
