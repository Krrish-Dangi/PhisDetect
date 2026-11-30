import React, { useState, useEffect } from 'react'
import {
  ShieldAlert,
  ShieldCheck,
  Search,
  Globe,
  Mail,
  Cpu,
  Layers,
  CheckCircle2,
  AlertTriangle,
  Info,
  ExternalLink,
  Sparkles,
  Zap
} from 'lucide-react'

// Backend API URL (default to proxy or localhost:8000)
const API_BASE = '/api'

export default function App() {
  const [activeTab, setActiveTab] = useState('url')
  const [apiStatus, setApiStatus] = useState('checking')

  // URL Inspector State
  const [urlInput, setUrlInput] = useState('')
  const [urlLoading, setUrlLoading] = useState(false)
  const [urlResult, setUrlResult] = useState(null)
  const [urlExplain, setUrlExplain] = useState(null)
  const [urlError, setUrlError] = useState(null)

  // Text Scanner State
  const [textInput, setTextInput] = useState('')
  const [textLoading, setTextLoading] = useState(false)
  const [textResult, setTextResult] = useState(null)
  const [textExplain, setTextExplain] = useState(null)
  const [textError, setTextError] = useState(null)

  // Check backend health on mount
  useEffect(() => {
    fetch(`${API_BASE}/health`)
      .then((res) => res.json())
      .then((data) => {
        if (data.status === 'healthy') {
          setApiStatus('online')
        } else {
          setApiStatus('starting')
        }
      })
      .catch(() => setApiStatus('offline'))
  }, [])

  // Handle URL Scan & Explain
  const handleUrlScan = async (targetUrl = urlInput) => {
    const urlToTest = targetUrl || urlInput
    if (!urlToTest.trim()) return

    setUrlLoading(true)
    setUrlError(null)

    try {
      // Run prediction
      const predRes = await fetch(`${API_BASE}/predict/url`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ url: urlToTest.trim() })
      })
      if (!predRes.ok) throw new Error(`Prediction error (${predRes.status})`)
      const predData = await predRes.json()
      setUrlResult(predData)

      // Run SHAP explanation
      const expRes = await fetch(`${API_BASE}/explain/url`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ url: urlToTest.trim(), top_k: 6 })
      })
      if (expRes.ok) {
        const expData = await expRes.json()
        setUrlExplain(expData)
      }
    } catch (err) {
      setUrlError(err.message || 'Failed to analyze URL')
    } finally {
      setUrlLoading(false)
    }
  }

  // Handle Text Scan & Explain
  const handleTextScan = async (targetText = textInput) => {
    const textToTest = targetText || textInput
    if (!textToTest.trim()) return

    setTextLoading(true)
    setTextError(null)

    try {
      // Run prediction
      const predRes = await fetch(`${API_BASE}/predict/text`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: textToTest.trim() })
      })
      if (!predRes.ok) throw new Error(`Prediction error (${predRes.status})`)
      const predData = await predRes.json()
      setTextResult(predData)

      // Run LIME explanation
      const expRes = await fetch(`${API_BASE}/explain/text`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: textToTest.trim(), num_features: 8 })
      })
      if (expRes.ok) {
        const expData = await expRes.json()
        setTextExplain(expData)
      }
    } catch (err) {
      setTextError(err.message || 'Failed to analyze message')
    } finally {
      setTextLoading(false)
    }
  }

  // Presets
  const urlPresets = [
    { label: 'Google Root (Legit)', url: 'https://www.google.com' },
    { label: 'Google Search (Legit)', url: 'https://www.google.com/search?q=cybersecurity' },
    { label: 'GitHub Repo (Legit)', url: 'https://github.com/user/repo/blob/main/README.md' },
    { label: 'PayPal Spoof (Phish)', url: 'http://paypal-secure-verify.com/login.php' },
    { label: 'IP Host Login (Phish)', url: 'http://192.168.1.1/admin/login' },
    { label: 'Brand Subdomain (Phish)', url: 'https://login.paypal.com.evil-portal.xyz/verify' }
  ]

  const textPresets = [
    {
      label: 'Homework Plea (Legit Urgent)',
      text: 'URGENT!! I need help with my homework'
    },
    {
      label: 'Corporate Meeting (Legit)',
      text: 'Hi Sarah, please find the attached project proposal for review before tomorrow morning’s team sync. Thanks!'
    },
    {
      label: 'Account Locked Lure (Phish)',
      text: 'URGENT: Your bank account has been suspended due to suspicious activity. Please click here to verify your identity immediately: http://bank-secure-auth.xyz'
    },
    {
      label: 'Lottery Prize Scam (Spam)',
      text: 'Congratulations! You won a $1,000 Walmart gift card! Call 1-800-555-0199 to claim your reward.'
    },
    {
      label: 'Crypto Wallet Scam (Phish)',
      text: 'Security Alert: Unauthorized login attempt detected from IP 192.168.4.1. Connect your wallet now to unlock your funds.'
    }
  ]

  return (
    <div className="app-container">
      {/* Header */}
      <header className="app-header">
        <div className="brand-section">
          <div className="brand-icon">
            <ShieldAlert size={26} />
          </div>
          <div>
            <div className="brand-title">PhisDetect</div>
            <div className="brand-subtitle">AI-Powered Fraud & Phishing Detection System</div>
          </div>
        </div>

        <div className={`status-badge ${apiStatus === 'online' ? 'online' : 'offline'}`}>
          <div className="status-dot"></div>
          <span>{apiStatus === 'online' ? 'FastAPI Backend Online' : apiStatus === 'checking' ? 'Connecting...' : 'API Offline'}</span>
        </div>
      </header>

      {/* Tabs */}
      <nav className="tabs-nav">
        <button
          className={`tab-btn ${activeTab === 'url' ? 'active' : ''}`}
          onClick={() => setActiveTab('url')}
        >
          <Globe size={18} />
          <span>URL Threat Inspector (SHAP)</span>
        </button>
        <button
          className={`tab-btn ${activeTab === 'text' ? 'active' : ''}`}
          onClick={() => setActiveTab('text')}
        >
          <Mail size={18} />
          <span>SMS & Email Scanner (LIME)</span>
        </button>
        <button
          className={`tab-btn ${activeTab === 'specs' ? 'active' : ''}`}
          onClick={() => setActiveTab('specs')}
        >
          <Cpu size={18} />
          <span>Architecture & Models</span>
        </button>
      </nav>

      {/* TAB 1: URL INSPECTOR */}
      {activeTab === 'url' && (
        <section>
          <div className="card">
            <h2 className="card-title">
              <Globe size={20} className="text-cyan" />
              <span>Real-Time URL Threat Analysis</span>
            </h2>
            <p className="card-desc">
              Inspect suspicious links using lexical structural feature extraction and TreeExplainer SHAP attribution.
            </p>

            <form
              onSubmit={(e) => {
                e.preventDefault()
                handleUrlScan()
              }}
            >
              <div className="input-row">
                <input
                  type="text"
                  className="input-field"
                  placeholder="Enter or paste a URL (e.g. http://paypal-secure-verify.com/login.php)..."
                  value={urlInput}
                  onChange={(e) => setUrlInput(e.target.value)}
                />
                <button
                  type="submit"
                  className="btn-primary"
                  disabled={urlLoading || !urlInput.trim()}
                >
                  {urlLoading ? (
                    <>
                      <Zap size={16} className="animate-spin" />
                      <span>Analyzing...</span>
                    </>
                  ) : (
                    <>
                      <Search size={16} />
                      <span>Inspect URL</span>
                    </>
                  )}
                </button>
              </div>
            </form>

            {/* Presets */}
            <div className="presets-container">
              <span className="preset-label">Test Samples:</span>
              {urlPresets.map((p, idx) => (
                <button
                  key={idx}
                  type="button"
                  className="preset-chip"
                  onClick={() => {
                    setUrlInput(p.url)
                    handleUrlScan(p.url)
                  }}
                >
                  {p.label}
                </button>
              ))}
            </div>

            {urlError && (
              <div style={{ color: '#ef4444', marginTop: '12px', fontSize: '13px' }}>
                [Error] {urlError}
              </div>
            )}
          </div>

          {/* Results Card */}
          {urlResult && (
            <div className="card">
              {/* Verdict Banner */}
              <div className={`verdict-banner ${urlResult.is_phishing ? 'phishing' : 'legitimate'}`}>
                <div className="verdict-left">
                  <div className="verdict-icon">
                    {urlResult.is_phishing ? <ShieldAlert size={28} /> : <ShieldCheck size={28} />}
                  </div>
                  <div>
                    <div className="verdict-tag">{urlResult.prediction}</div>
                    <div className="verdict-sub">Target: {urlResult.url}</div>
                  </div>
                </div>

                <div className="confidence-box">
                  <div className="confidence-val">{urlResult.confidence}%</div>
                  <div className="confidence-label">Model Confidence</div>
                </div>
              </div>

              {/* Probability Meter */}
              <div className="prob-bar-container">
                <div className="prob-labels">
                  <span>P(Phishing): {urlResult.probabilities.phishing}%</span>
                  <span>P(Legitimate): {urlResult.probabilities.legitimate}%</span>
                </div>
                <div className="prob-bar">
                  <div
                    className="prob-bar-fill-phish"
                    style={{ width: `${urlResult.probabilities.phishing}%` }}
                  ></div>
                  <div
                    className="prob-bar-fill-legit"
                    style={{ width: `${urlResult.probabilities.legitimate}%` }}
                  ></div>
                </div>
              </div>

              {/* Extracted Key Features Grid */}
              <h3 style={{ fontSize: '14px', marginBottom: '10px', color: '#9ca3af' }}>
                Extracted Structural Signatures
              </h3>
              <div className="features-grid">
                <div className="feature-box">
                  <div className="feature-box-name">Brand Mimicry</div>
                  <div className="feature-box-val" style={{ color: urlResult.key_features.brand_impersonation ? '#ef4444' : '#10b981' }}>
                    {urlResult.key_features.brand_impersonation ? 'YES (Detected)' : 'No'}
                  </div>
                </div>

                <div className="feature-box">
                  <div className="feature-box-name">Domain Entropy</div>
                  <div className="feature-box-val">
                    {urlResult.key_features.domain_entropy?.toFixed(3) || '0.000'}
                  </div>
                </div>

                <div className="feature-box">
                  <div className="feature-box-name">Suspicious TLD</div>
                  <div className="feature-box-val" style={{ color: urlResult.key_features.tld_suspicious ? '#ef4444' : '#10b981' }}>
                    {urlResult.key_features.tld_suspicious ? 'YES (.xyz/.tk/etc)' : 'No'}
                  </div>
                </div>

                <div className="feature-box">
                  <div className="feature-box-name">Trigger Words</div>
                  <div className="feature-box-val" style={{ color: urlResult.key_features.has_suspicious_word ? '#ef4444' : '#10b981' }}>
                    {urlResult.key_features.has_suspicious_word ? 'Found (login/verify)' : 'None'}
                  </div>
                </div>

                <div className="feature-box">
                  <div className="feature-box-name">Raw IP Host</div>
                  <div className="feature-box-val" style={{ color: urlResult.key_features.has_ip ? '#ef4444' : '#10b981' }}>
                    {urlResult.key_features.has_ip ? 'YES (Bypasses DNS)' : 'No'}
                  </div>
                </div>

                <div className="feature-box">
                  <div className="feature-box-name">URL Length</div>
                  <div className="feature-box-val">
                    {urlResult.key_features.url_length} chars
                  </div>
                </div>
              </div>

              {/* SHAP Explanation Section */}
              {urlExplain && urlExplain.top_features && (
                <div className="xai-section">
                  <div className="xai-header">
                    <Sparkles size={18} />
                    <span>Explainable AI (SHAP TreeExplainer Factor Attributions)</span>
                  </div>

                  <div className="shap-list">
                    {urlExplain.top_features.map((feat, idx) => {
                      const isPhish = feat.shap_value > 0
                      return (
                        <div key={idx} className="shap-item">
                          <div className="shap-item-top">
                            <span className="shap-feature-name">
                              {feat.feature} = {String(feat.value)}
                            </span>
                            <span className={`shap-badge ${isPhish ? 'phishing' : 'legitimate'}`}>
                              {isPhish ? '+' : ''}{feat.shap_value.toFixed(4)} ({feat.direction})
                            </span>
                          </div>
                          <div className="shap-desc">{feat.description}</div>
                        </div>
                      )
                    })}
                  </div>
                </div>
              )}
            </div>
          )}
        </section>
      )}

      {/* TAB 2: SMS & EMAIL SCANNER */}
      {activeTab === 'text' && (
        <section>
          <div className="card">
            <h2 className="card-title">
              <Mail size={20} className="text-cyan" />
              <span>SMS & Email Fraud Detection</span>
            </h2>
            <p className="card-desc">
              Scan emails and SMS messages for credential harvesting lures, phishing links, and spam with LIME word attributions.
            </p>

            <form
              onSubmit={(e) => {
                e.preventDefault()
                handleTextScan()
              }}
            >
              <textarea
                className="input-field"
                placeholder="Paste the message or email body text here..."
                value={textInput}
                onChange={(e) => setTextInput(e.target.value)}
              />

              <div style={{ marginTop: '12px', display: 'flex', justifyContent: 'flex-end' }}>
                <button
                  type="submit"
                  className="btn-primary"
                  disabled={textLoading || !textInput.trim()}
                >
                  {textLoading ? (
                    <>
                      <Zap size={16} className="animate-spin" />
                      <span>Scanning...</span>
                    </>
                  ) : (
                    <>
                      <Search size={16} />
                      <span>Scan Message</span>
                    </>
                  )}
                </button>
              </div>
            </form>

            {/* Presets */}
            <div className="presets-container">
              <span className="preset-label">Test Samples:</span>
              {textPresets.map((p, idx) => (
                <button
                  key={idx}
                  type="button"
                  className="preset-chip"
                  onClick={() => {
                    setTextInput(p.text)
                    handleTextScan(p.text)
                  }}
                >
                  {p.label}
                </button>
              ))}
            </div>

            {textError && (
              <div style={{ color: '#ef4444', marginTop: '12px', fontSize: '13px' }}>
                [Error] {textError}
              </div>
            )}
          </div>

          {/* Results Card */}
          {textResult && (
            <div className="card">
              {/* Verdict Banner */}
              <div className={`verdict-banner ${textResult.is_phishing ? 'phishing' : 'legitimate'}`}>
                <div className="verdict-left">
                  <div className="verdict-icon">
                    {textResult.is_phishing ? <ShieldAlert size={28} /> : <ShieldCheck size={28} />}
                  </div>
                  <div>
                    <div className="verdict-tag">{textResult.prediction}</div>
                    <div className="verdict-sub">Snippet: "{textResult.text_snippet}"</div>
                  </div>
                </div>

                <div className="confidence-box">
                  <div className="confidence-val">{textResult.confidence}%</div>
                  <div className="confidence-label">Confidence Score</div>
                </div>
              </div>

              {/* Probability Meter */}
              <div className="prob-bar-container">
                <div className="prob-labels">
                  <span>P(Phishing / Spam): {textResult.probabilities.phishing}%</span>
                  <span>P(Legitimate): {textResult.probabilities.legitimate}%</span>
                </div>
                <div className="prob-bar">
                  <div
                    className="prob-bar-fill-phish"
                    style={{ width: `${textResult.probabilities.phishing}%` }}
                  ></div>
                  <div
                    className="prob-bar-fill-legit"
                    style={{ width: `${textResult.probabilities.legitimate}%` }}
                  ></div>
                </div>
              </div>

              {/* Cleaned Text Preview */}
              <div style={{ marginBottom: '18px' }}>
                <span style={{ fontSize: '12px', color: '#9ca3af' }}>Normalized NLP Tokens: </span>
                <code style={{ fontSize: '12px' }}>{textResult.cleaned_text}</code>
              </div>

              {/* LIME Word Attributions Section */}
              {textExplain && textExplain.lime_factors && (
                <div className="xai-section">
                  <div className="xai-header">
                    <Sparkles size={18} />
                    <span>Explainable AI (LIME Word Attribution Weights)</span>
                  </div>
                  <p style={{ fontSize: '12px', color: '#9ca3af', marginBottom: '8px' }}>
                    Words with positive impact push the verdict towards Phishing/Spam (red), while negative words indicate legitimate conversational context (green).
                  </p>

                  <div className="lime-tokens-wrap">
                    {textExplain.lime_factors.map((item, idx) => {
                      const isPhish = item.weight > 0
                      return (
                        <div key={idx} className={`lime-chip ${isPhish ? 'phishing' : 'legitimate'}`}>
                          <span>"{item.word}"</span>
                          <span className="lime-chip-weight">
                            {isPhish ? '+' : ''}{item.weight.toFixed(4)}
                          </span>
                        </div>
                      )
                    })}
                  </div>
                </div>
              )}
            </div>
          )}
        </section>
      )}

      {/* TAB 3: ARCHITECTURE & SPECS */}
      {activeTab === 'specs' && (
        <section>
          <div className="card">
            <h2 className="card-title">
              <Layers size={20} className="text-cyan" />
              <span>PhisDetect System Architecture & Model Benchmarks</span>
            </h2>
            <p className="card-desc">
              Comprehensive overview of trained classifiers, feature engineering pipelines, datasets, and XAI engines.
            </p>

            <table className="specs-table">
              <thead>
                <tr>
                  <th>Model Component</th>
                  <th>Algorithm</th>
                  <th>Input Features</th>
                  <th>Training Data Size</th>
                  <th>F1 Score</th>
                  <th>Explainability (XAI)</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td><strong>URL Phishing Detector</strong></td>
                  <td>Random Forest (100 Trees, Depth 20)</td>
                  <td>27 Lexical & Structural Features</td>
                  <td>248,472 URLs (PhiUSIIL + Augmented)</td>
                  <td><strong>91.26%</strong> (96.72% ROC-AUC)</td>
                  <td>SHAP TreeExplainer (Exact Shapley Values)</td>
                </tr>
                <tr>
                  <td><strong>SMS & Email Classifier</strong></td>
                  <td>Logistic Regression (Balanced LBFGS)</td>
                  <td>10,000 TF-IDF Unigrams + Bigrams</td>
                  <td>88,043 Documents (SMS + Emails)</td>
                  <td><strong>97.53%</strong> (99.71% ROC-AUC)</td>
                  <td>LIME TextExplainer + Linear Attribution</td>
                </tr>
              </tbody>
            </table>
          </div>

          <div className="card">
            <h2 className="card-title">
              <Cpu size={20} className="text-cyan" />
              <span>Pipeline & Debiasing Journey</span>
            </h2>
            <div style={{ fontSize: '13px', color: '#9ca3af', lineHeight: '1.7' }}>
              <p style={{ marginBottom: '10px' }}>
                <strong style={{ color: '#fff' }}>Dataset Debiasing:</strong> The initial URL baseline scored 99.59% on the test set but failed on 100% of real-world phishing URLs due to severe collection bias (<code style={{ color: '#f87171' }}>is_https</code> and <code style={{ color: '#f87171' }}>path_depth</code> artifacts).
              </p>
              <p style={{ marginBottom: '10px' }}>
                <strong style={{ color: '#fff' }}>3-Step Solution:</strong> (1) Dropped 4 biased collection artifacts, (2) Added 10 brand-mimicry, entropy, and TLD signals, (3) Augmented training with 16,000 diverse attack patterns.
              </p>
              <p>
                <strong style={{ color: '#10b981' }}>Outcome:</strong> Real-world phishing detection soared from <strong style={{ color: '#ef4444' }}>0%</strong> to <strong style={{ color: '#10b981' }}>87.5%</strong> while maintaining <strong style={{ color: '#10b981' }}>100%</strong> legitimate preservation accuracy.
              </p>
            </div>
          </div>
        </section>
      )}
    </div>
  )
}
