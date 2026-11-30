"""
url_features.py - Lexical feature extraction from raw URL strings.

This module extracts ONLY string-based (lexical/structural) features from URLs.
No network requests, no DNS lookups, no web scraping.
This ensures the model works instantly and reliably in production.

Original 21 features (Phase 2):
  1-21. url_length, domain_length, path_length, num_dots, num_hyphens,
        num_underscores, num_slashes, num_question_marks, num_equals,
        num_at_signs, num_ampersands, num_digits, digit_ratio,
        num_subdomains, has_ip, is_https, has_port, path_depth,
        query_length, fragment_length, has_suspicious_word

New anti-bias features (Phase 3 — Step 2):
  22. domain_entropy        - Shannon entropy of the domain (randomness detector)
  23. brand_impersonation   - Brand name used in a non-official domain
  24. tld_suspicious        - Uses known-abused TLDs (.tk, .ml, .xyz, etc.)
  25. subdomain_depth       - Number of subdomains (deep = suspicious)
  26. brand_with_extra      - Domain mimics brand + extra chars (paypal-secure)
  27. has_punycode          - Internationalized domain name (xn-- prefix)
  28. consonant_ratio       - Consonant-to-vowel ratio in domain (randomness)
  29. uses_shortener        - URL uses a known shortener (bit.ly, tinyurl, etc.)
  30. double_tld            - Domain spoofing pattern like .com.tk
  31. special_char_ratio    - Ratio of special chars (- _ ~) in domain
"""

import os
import re
import math
import numpy as np
import pandas as pd
from collections import Counter
from urllib.parse import urlparse

# --- Paths ---
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
PROCESSED_DIR = os.path.join(BASE_DIR, 'data', 'processed')

# Suspicious keywords commonly found in phishing URLs
SUSPICIOUS_WORDS = [
    'login', 'signin', 'verify', 'secure', 'account', 'update',
    'bank', 'confirm', 'password', 'suspend', 'alert', 'paypal',
    'ebay', 'amazon', 'apple', 'microsoft', 'support', 'service',
    'wallet', 'unlock', 'expired', 'unusual', 'restrict'
]

# Features that carry dataset-collection bias rather than real phishing signals.
# is_https:    100% of phishing URLs in PhiUSIIL use HTTPS vs 49% legit → model learned HTTP=Legit
# path_length: 100% of phishing URLs have zero path → model learned long path=Legit
# path_depth:  Same issue as path_length (r = -0.33 with label)
# num_slashes: Directly correlated with path depth (r = -0.48 with label)
BIASED_FEATURES = {'is_https', 'path_depth', 'path_length', 'num_slashes'}

# Brand names commonly targeted by phishing attacks
BRAND_NAMES = [
    'paypal', 'apple', 'amazon', 'microsoft', 'google', 'facebook',
    'netflix', 'instagram', 'whatsapp', 'linkedin', 'twitter', 'chase',
    'wellsfargo', 'bankofamerica', 'citibank', 'dropbox', 'icloud',
    'outlook', 'yahoo', 'ebay', 'usps', 'fedex', 'dhl', 'ups'
]

# Official domains for brand names (so we don't flag the real site)
BRAND_OFFICIAL_DOMAINS = {
    'paypal': ['paypal.com'], 'apple': ['apple.com', 'icloud.com'],
    'amazon': ['amazon.com', 'amazon.co.uk', 'amazon.de', 'amazon.in'],
    'microsoft': ['microsoft.com', 'live.com', 'outlook.com'],
    'google': ['google.com', 'gmail.com', 'youtube.com'],
    'facebook': ['facebook.com', 'fb.com'], 'netflix': ['netflix.com'],
    'instagram': ['instagram.com'], 'whatsapp': ['whatsapp.com'],
    'linkedin': ['linkedin.com'], 'twitter': ['twitter.com', 'x.com'],
    'chase': ['chase.com'], 'wellsfargo': ['wellsfargo.com'],
    'bankofamerica': ['bankofamerica.com'], 'citibank': ['citibank.com'],
    'dropbox': ['dropbox.com'], 'icloud': ['icloud.com'],
    'outlook': ['outlook.com'], 'yahoo': ['yahoo.com'],
    'ebay': ['ebay.com'], 'usps': ['usps.com'],
    'fedex': ['fedex.com'], 'dhl': ['dhl.com'], 'ups': ['ups.com'],
}

# TLDs commonly abused by phishing (free or cheap registration)
SUSPICIOUS_TLDS = [
    '.tk', '.ml', '.ga', '.cf', '.gq', '.xyz', '.top', '.buzz',
    '.info', '.club', '.online', '.site', '.wang', '.win', '.bid',
    '.stream', '.racing', '.download', '.loan', '.date', '.men'
]

# Known URL shortener domains
SHORTENERS = [
    'bit.ly', 'tinyurl.com', 't.co', 'is.gd', 'goo.gl',
    'ow.ly', 'buff.ly', 'short.link', 'rb.gy', 'cutt.ly',
    'tiny.cc', 'lnkd.in', 'soo.gd', 'rebrand.ly'
]

# Trusted top domains for baseline verification
TOP_LEGIT_DOMAINS = {
    'google.com', 'youtube.com', 'apple.com', 'microsoft.com', 'amazon.com',
    'wikipedia.org', 'github.com', 'linkedin.com', 'twitter.com', 'x.com',
    'facebook.com', 'instagram.com', 'reddit.com', 'netflix.com', 'yahoo.com',
    'paypal.com', 'chase.com', 'bankofamerica.com', 'wellsfargo.com', 'citibank.com',
    'dropbox.com', 'spotify.com', 'medium.com', 'stackoverflow.com', 'openai.com',
    'cloudflare.com', 'gitlab.com', 'whatsapp.com', 'zoom.us', 'slack.com',
    'notion.so', 'cnn.com', 'bbc.com', 'nytimes.com', 'espn.com', 'usps.com',
    'fedex.com', 'ups.com', 'dhl.com', 'walmart.com', 'target.com', 'ebay.com'
}


def is_verified_legit_domain(domain_str: str) -> bool:
    """
    Check if a domain belongs to a verified authentic top domain.
    E.g. 'google.com', 'www.google.com', 'docs.google.com' -> True
    'google.com.evil.tk' -> False (ends with .tk, not .google.com)
    'google-security.com' -> False
    """
    if not domain_str:
        return False
    clean = domain_str.lower().strip().split(':')[0]
    clean = re.sub(r'^www\d*\.', '', clean)
    for legit in TOP_LEGIT_DOMAINS:
        if clean == legit or clean.endswith('.' + legit):
            return True
    return False


def _shannon_entropy(text):
    """Calculate Shannon entropy of a string (measures randomness)."""
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def _get_domain_no_port(parsed):
    """Extract domain without port from a parsed URL."""
    domain = parsed.netloc or ""
    return domain.split(':')[0] if ':' in domain else domain


def _check_brand_impersonation(domain):
    """
    Check if the domain contains a brand name but is NOT the official domain.
    E.g., 'paypal-secure-verify.com' contains 'paypal' but isn't 'paypal.com'.
    Returns (brand_impersonation, brand_with_extra) as (0/1, 0/1).
    """
    domain_lower = domain.lower()
    domain_clean = re.sub(r'^www\d*\.', '', domain_lower)
    brand_impersonation = 0
    brand_with_extra = 0

    for brand in BRAND_NAMES:
        if brand in domain_lower:
            # Check if this is the official domain
            official = BRAND_OFFICIAL_DOMAINS.get(brand, [])
            is_official = any(
                domain_lower == off or domain_lower.endswith('.' + off) or
                domain_clean == off or domain_clean.endswith('.' + off)
                for off in official
            )
            if not is_official:
                brand_impersonation = 1
                # Check if brand has extra chars attached (e.g., paypal-secure)
                domain_parts = domain_clean.split('.')
                for part in domain_parts:
                    if brand in part and part != brand:
                        brand_with_extra = 1
                        break
                break

    return brand_impersonation, brand_with_extra


def extract_single_url_features(url):
    """
    Extract all 31 lexical features from a single URL string.
    Returns a dictionary of feature_name -> value.

    Features 1-21: Original structural features
    Features 22-31: New anti-bias features (entropy, brand, TLD, etc.)
    """
    all_names = get_feature_names()
    if not isinstance(url, str) or len(url) == 0:
        return {f: 0 for f in all_names}

    try:
        parsed = urlparse(url)
    except Exception:
        return {f: 0 for f in all_names}

    domain = parsed.netloc or ""
    path = parsed.path or ""
    query = parsed.query or ""
    fragment = parsed.fragment or ""

    # Remove port from domain for analysis
    domain_no_port = _get_domain_no_port(parsed)
    domain_lower = domain_no_port.lower()
    url_lower = url.lower()

    # Normalize domain by stripping standard www prefix for structural/entropy analysis
    domain_clean = re.sub(r'^www\d*\.', '', domain_lower)
    domain_clean_parts = domain_clean.split('.')
    num_subdomains = max(0, len(domain_clean_parts) - 2)

    # Check if domain is an IP address
    ip_pattern = re.compile(r'^(\d{1,3}\.){3}\d{1,3}$')
    has_ip = 1 if ip_pattern.match(domain_no_port) else 0

    # Check for non-standard port
    has_port = 0
    if ':' in domain:
        try:
            port = int(domain.split(':')[1])
            if port not in (80, 443):
                has_port = 1
        except (ValueError, IndexError):
            pass

    # Check suspicious words
    has_suspicious = 1 if any(word in url_lower for word in SUSPICIOUS_WORDS) else 0

    # --- Anti-bias features computed on clean domain ---

    # Domain entropy (randomness of domain name)
    domain_no_tld = '.'.join(domain_clean_parts[:-1]) if len(domain_clean_parts) > 1 else domain_clean
    domain_entropy = round(_shannon_entropy(domain_no_tld), 4)

    # Brand impersonation detection
    brand_impersonation, brand_with_extra = _check_brand_impersonation(domain_no_port)

    # Suspicious TLD check
    tld_suspicious = 1 if any(domain_lower.endswith(tld) for tld in SUSPICIOUS_TLDS) else 0

    # Punycode / IDN homograph attack detection
    has_punycode = 1 if 'xn--' in domain_lower else 0

    # Consonant-to-vowel ratio in domain (random domains have unusual ratios)
    vowels = sum(1 for c in domain_no_tld if c in 'aeiou')
    consonants = sum(1 for c in domain_no_tld if c.isalpha() and c not in 'aeiou')
    consonant_ratio = round(consonants / max(vowels, 1), 4)

    # URL shortener detection
    uses_shortener = 1 if any(s in url_lower for s in SHORTENERS) else 0

    # Double TLD pattern (.com.tk, .org.ml — domain spoofing)
    double_tld = 1 if any(
        f'.com{tld}' in domain_lower or f'.org{tld}' in domain_lower
        or f'.net{tld}' in domain_lower
        for tld in SUSPICIOUS_TLDS
    ) else 0

    # Special character ratio in domain (hyphens, underscores, tildes)
    special_chars = sum(1 for c in domain_clean if c in '-_~')
    special_char_ratio = round(special_chars / max(len(domain_clean), 1), 4)

    features = {
        # --- Original 21 features ---
        'url_length':          len(url),
        'domain_length':       len(domain_no_port),
        'path_length':         len(path),
        'num_dots':            url.count('.'),
        'num_hyphens':         url.count('-'),
        'num_underscores':     url.count('_'),
        'num_slashes':         url.count('/'),
        'num_question_marks':  url.count('?'),
        'num_equals':          url.count('='),
        'num_at_signs':        url.count('@'),
        'num_ampersands':      url.count('&'),
        'num_digits':          sum(c.isdigit() for c in url),
        'digit_ratio':         round(sum(c.isdigit() for c in url) / max(len(url), 1), 4),
        'num_subdomains':      num_subdomains,
        'has_ip':              has_ip,
        'is_https':            1 if parsed.scheme == 'https' else 0,
        'has_port':            has_port,
        'path_depth':          len([p for p in path.split('/') if p]),
        'query_length':        len(query),
        'fragment_length':     len(fragment),
        'has_suspicious_word': has_suspicious,
        # --- New 10 anti-bias features ---
        'domain_entropy':      domain_entropy,
        'brand_impersonation': brand_impersonation,
        'tld_suspicious':      tld_suspicious,
        'subdomain_depth':     num_subdomains,     # Same value, clearer name for the new set
        'brand_with_extra':    brand_with_extra,
        'has_punycode':        has_punycode,
        'consonant_ratio':     consonant_ratio,
        'uses_shortener':      uses_shortener,
        'double_tld':          double_tld,
        'special_char_ratio':  special_char_ratio,
    }
    return features


def get_feature_names():
    """Return the ordered list of ALL 31 feature names (original 21 + new 10)."""
    return [
        # Original 21
        'url_length', 'domain_length', 'path_length',
        'num_dots', 'num_hyphens', 'num_underscores',
        'num_slashes', 'num_question_marks', 'num_equals',
        'num_at_signs', 'num_ampersands', 'num_digits', 'digit_ratio',
        'num_subdomains', 'has_ip', 'is_https', 'has_port',
        'path_depth', 'query_length', 'fragment_length',
        'has_suspicious_word',
        # New 10 anti-bias features
        'domain_entropy', 'brand_impersonation', 'tld_suspicious',
        'subdomain_depth', 'brand_with_extra', 'has_punycode',
        'consonant_ratio', 'uses_shortener', 'double_tld',
        'special_char_ratio',
    ]


def get_debiased_feature_names():
    """Return feature names with known-biased features removed."""
    return [f for f in get_feature_names() if f not in BIASED_FEATURES]


def build_url_features(url_df, drop_biased=True):
    """
    Build the URL feature matrix from the cleaned URL DataFrame.

    Args:
        url_df: DataFrame with columns ['URL', 'label']
        drop_biased: If True, remove features that carry dataset-collection bias

    Returns:
        X_url: NumPy array of shape (n_samples, n_features)
        y_url: Label array (0=Legit, 1=Phishing)
        feature_names: List of feature column names actually used
    """
    print(f"    Extracting lexical features from {len(url_df)} URLs...")

    # Extract ALL features first (always compute everything)
    features_list = url_df['URL'].apply(extract_single_url_features).tolist()
    feature_df = pd.DataFrame(features_list)

    # Decide which features to keep
    if drop_biased:
        kept_features = get_debiased_feature_names()
        dropped = sorted(BIASED_FEATURES)
        print(f"    Dropping biased features: {dropped}")
    else:
        kept_features = get_feature_names()

    feature_df = feature_df[kept_features]
    X_url = feature_df.values.astype(np.float64)
    y_url = url_df['label'].values

    print(f"    Feature matrix shape: {X_url.shape}")
    print(f"    Features used: {len(kept_features)}")

    # --- Show feature statistics ---
    phish_mask = (y_url == 1)
    legit_mask = (y_url == 0)

    print("\n    Feature Averages (Phishing vs Legitimate):")
    print(f"    {'Feature':<25} {'Phishing':>10} {'Legitimate':>10} {'Diff':>10}")
    print(f"    {'-'*55}")
    for i, name in enumerate(kept_features):
        phish_avg = X_url[phish_mask, i].mean()
        legit_avg = X_url[legit_mask, i].mean()
        diff = phish_avg - legit_avg
        if abs(diff) > 0.01:
            print(f"    {name:<25} {phish_avg:>10.2f} {legit_avg:>10.2f} {diff:>+10.2f}")

    return X_url, y_url, kept_features
