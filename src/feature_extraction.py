"""URL validation, lexical feature extraction, and local suspicious-pattern analysis.

All analysis is performed strictly offline on the URL string itself without
making any network requests or visiting the submitted URL.
"""

from __future__ import annotations

import ipaddress
import math
import re
from collections import Counter
from typing import Dict, List, Tuple
from urllib.parse import urlparse

import pandas as pd

# Ordered list of model input features (includes all 15 required features + 7 lexical features)
FEATURE_COLUMNS: List[str] = [
    "url_length",
    "domain_length",
    "num_dots",
    "num_hyphens",
    "num_special_chars",
    "num_digits",
    "has_ip_address",
    "has_https",
    "suspicious_keyword_count",
    "num_subdomains",
    "has_url_shortener",
    "has_at_symbol",
    "has_suspicious_port",
    "num_slashes",
    "has_encoded_chars",
    "path_length",
    "query_length",
    "num_query_params",
    "has_suspicious_tld",
    "url_entropy",
    "digit_ratio",
    "domain_digits",
]

FEATURE_LABELS: Dict[str, str] = {
    "url_length": "URL Length",
    "domain_length": "Domain Length",
    "num_dots": "Number of Dots (.)",
    "num_hyphens": "Number of Hyphens (-)",
    "num_special_chars": "Number of Special Characters",
    "num_digits": "Number of Digits",
    "has_ip_address": "Presence of IP Address",
    "has_https": "Presence of HTTPS",
    "suspicious_keyword_count": "Suspicious Keywords Count",
    "num_subdomains": "Number of Subdomains",
    "has_url_shortener": "URL Shortening Service",
    "has_at_symbol": "Presence of @ Symbol",
    "has_suspicious_port": "Suspicious Port",
    "num_slashes": "Number of Slashes (/)",
    "has_encoded_chars": "Encoded Characters (%xx)",
    "path_length": "Path Length",
    "query_length": "Query String Length",
    "num_query_params": "Number of Query Parameters",
    "has_suspicious_tld": "Suspicious TLD",
    "url_entropy": "URL Shannon Entropy",
    "digit_ratio": "Digit-to-Length Ratio",
    "domain_digits": "Digits in Domain",
}

SUSPICIOUS_KEYWORDS: Tuple[str, ...] = (
    "login",
    "signin",
    "sign-in",
    "verify",
    "verification",
    "secure",
    "security",
    "account",
    "update",
    "banking",
    "paypal",
    "confirm",
    "password",
    "credential",
    "ebay",
    "webscr",
    "cmd",
    "admin",
    "free",
    "bonus",
    "click",
    "wallet",
    "suspend",
    "urgent",
    "recover",
    "invoice",
    "support",
    "exe",
    "download",
)

URL_SHORTENERS = frozenset(
    {
        "bit.ly",
        "goo.gl",
        "tinyurl.com",
        "ow.ly",
        "t.co",
        "is.gd",
        "buff.ly",
        "adf.ly",
        "tiny.cc",
        "rb.gy",
        "cutt.ly",
        "bit.do",
        "shorte.st",
        "tr.im",
        "rebrand.ly",
        "shorturl.at",
        "v.gd",
        "clck.ru",
    }
)

SUSPICIOUS_TLDS = frozenset(
    {
        "tk",
        "ml",
        "ga",
        "cf",
        "gq",
        "xyz",
        "top",
        "work",
        "click",
        "link",
        "pw",
        "cc",
        "buzz",
        "club",
        "ru",
        "su",
        "cn",
        "info",
    }
)

_SCHEME_PREFIX_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")
_PERCENT_ENCODED_RE = re.compile(r"%[0-9a-fA-F]{2}")
_IPV4_RE = re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}$")
_HEX_IP_RE = re.compile(r"^0x[0-9a-fA-F]+$")
_VALID_HOST_RE = re.compile(r"^[a-zA-Z0-9.\-:\[\]]+$")


def _shannon_entropy(text: str) -> float:
    """Compute Shannon entropy (bits per character) of a string."""
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    return round(
        -sum((count / length) * math.log2(count / length) for count in counts.values()),
        4,
    )


def _safe_parse_url(url: str) -> Tuple[str, str, str, str]:
    """Safely parse URL into (scheme, netloc, path, query) without crashing on malformed IPv6."""
    has_scheme = bool(_SCHEME_PREFIX_RE.match(url))
    to_parse = url if has_scheme else f"http://{url}"
    try:
        parsed = urlparse(to_parse)
        scheme = parsed.scheme.lower() if has_scheme else ""
        netloc = parsed.netloc.lower()
        path = parsed.path or ""
        query = parsed.query or ""
        return scheme, netloc, path, query
    except ValueError:
        # Fallback when urlparse rejects malformed brackets (e.g., invalid IPv6 literals)
        stripped = _SCHEME_PREFIX_RE.sub("", url)
        scheme = url.split("://", 1)[0].lower() if has_scheme else ""
        host_and_rest = stripped.split("/", 1)
        netloc = host_and_rest[0].lower()
        rest = host_and_rest[1] if len(host_and_rest) > 1 else ""
        if "?" in rest:
            path, query = rest.split("?", 1)
        else:
            path, query = rest, ""
        return scheme, netloc, path, query


def _extract_host_and_port(netloc: str) -> Tuple[str, int | None]:
    """Split netloc into hostname (without userinfo/port) and integer port if valid."""
    host_part = netloc.split("@")[-1].strip()
    port: int | None = None

    if host_part.startswith("["):
        # IPv6 literal like [::1]:8080
        end_bracket = host_part.find("]")
        if end_bracket != -1:
            after = host_part[end_bracket + 1 :]
            host_only = host_part[: end_bracket + 1]
            if after.startswith(":") and after[1:].isdigit():
                port = int(after[1:])
            return host_only, port
    elif ":" in host_part:
        candidate_host, candidate_port = host_part.rsplit(":", 1)
        if candidate_port.isdigit():
            return candidate_host, int(candidate_port)

    return host_part, port


def _is_ip_address(host: str) -> bool:
    """Return True if host is an IPv4, IPv6, or hex-encoded IP address."""
    clean_host = host.strip("[]")
    if not clean_host:
        return False
    if _HEX_IP_RE.match(clean_host):
        return True
    if _IPV4_RE.match(clean_host):
        try:
            ipaddress.ip_address(clean_host)
            return True
        except ValueError:
            return False
    try:
        ipaddress.ip_address(clean_host)
        return True
    except ValueError:
        return False


def validate_url(url: str) -> Tuple[bool, str]:
    """Validate user-submitted URL input before running prediction."""
    if not isinstance(url, str):
        return False, "URL must be a text string."

    cleaned = url.strip()
    if not cleaned:
        return False, "Please enter a URL to analyze."

    if any(ch.isspace() for ch in cleaned):
        return False, "Invalid URL: URLs cannot contain spaces or newline characters."

    if len(cleaned) < 4:
        return False, "Invalid URL: Input is too short to be a valid web address."

    _, netloc, _, _ = _safe_parse_url(cleaned)
    host, _ = _extract_host_and_port(netloc)

    if not host:
        return False, "Invalid URL: Could not extract a valid domain or IP host."

    if not _is_ip_address(host) and "." not in host:
        return False, "Invalid URL: Domain must contain a top-level domain (e.g., example.com)."

    if not _VALID_HOST_RE.match(host):
        return False, "Invalid URL: Hostname contains unsupported characters."

    return True, ""


def extract_url_features(url: str) -> Dict[str, float]:
    """Extract lexical, structural, and security-indicator features from a URL string."""
    raw = str(url).strip()
    lower_raw = raw.lower()

    scheme, netloc, path, query = _safe_parse_url(raw)
    host, port = _extract_host_and_port(netloc)

    url_length = len(raw)
    domain_length = len(host)
    num_dots = raw.count(".")
    num_hyphens = raw.count("-")
    num_special_chars = sum(1 for ch in raw if not ch.isalnum())
    num_digits = sum(1 for ch in raw if ch.isdigit())
    has_ip = int(_is_ip_address(host))
    has_https = int(scheme == "https" or lower_raw.startswith("https://"))

    suspicious_kw_count = sum(1 for kw in SUSPICIOUS_KEYWORDS if kw in lower_raw)

    if has_ip:
        num_subdomains = 0
    else:
        host_for_sub = host[4:] if host.startswith("www.") else host
        dot_count_host = host_for_sub.count(".")
        num_subdomains = max(0, dot_count_host - 1)

    canonical_host = host[4:] if host.startswith("www.") else host
    has_shortener = int(host in URL_SHORTENERS or canonical_host in URL_SHORTENERS)
    has_at = int("@" in raw)
    has_suspicious_port = int(port is not None and port not in (80, 443))
    num_slashes = raw.count("/")
    has_encoded = int(bool(_PERCENT_ENCODED_RE.search(raw)))

    path_length = len(path)
    query_length = len(query)
    num_query_params = len([p for p in query.split("&") if p]) if query else 0
    tld = host.rsplit(".", 1)[-1] if ("." in host and not has_ip) else ""
    has_suspicious_tld = int(tld in SUSPICIOUS_TLDS)
    url_entropy = _shannon_entropy(raw)
    digit_ratio = round(num_digits / max(1, url_length), 4)
    domain_digits = sum(1 for ch in host if ch.isdigit())

    return {
        "url_length": url_length,
        "domain_length": domain_length,
        "num_dots": num_dots,
        "num_hyphens": num_hyphens,
        "num_special_chars": num_special_chars,
        "num_digits": num_digits,
        "has_ip_address": has_ip,
        "has_https": has_https,
        "suspicious_keyword_count": suspicious_kw_count,
        "num_subdomains": num_subdomains,
        "has_url_shortener": has_shortener,
        "has_at_symbol": has_at,
        "has_suspicious_port": has_suspicious_port,
        "num_slashes": num_slashes,
        "has_encoded_chars": has_encoded,
        "path_length": path_length,
        "query_length": query_length,
        "num_query_params": num_query_params,
        "has_suspicious_tld": has_suspicious_tld,
        "url_entropy": url_entropy,
        "digit_ratio": digit_ratio,
        "domain_digits": domain_digits,
    }


def extract_features_batch(urls: pd.Series | List[str]) -> pd.DataFrame:
    """Extract feature matrix DataFrame for an iterable/Series of URLs."""
    records = [extract_url_features(u) for u in urls]
    return pd.DataFrame.from_records(records, columns=FEATURE_COLUMNS)


def analyze_url_patterns(url: str, features: Dict[str, float] | None = None) -> Dict[str, object]:
    """Identify human-readable suspicious patterns and explanations from extracted features."""
    raw = str(url).strip()
    lower_raw = raw.lower()
    feats = features if features is not None else extract_url_features(raw)

    _, netloc, _, _ = _safe_parse_url(raw)
    host, port = _extract_host_and_port(netloc)
    matched_keywords = [kw for kw in SUSPICIOUS_KEYWORDS if kw in lower_raw]

    risk_factors: List[str] = []
    protective_factors: List[str] = []

    if feats["has_ip_address"]:
        risk_factors.append(f"Uses a raw IP address (`{host}`) instead of a registered domain name.")
    if feats["has_at_symbol"]:
        risk_factors.append("Contains an `@` symbol, which can obscure the actual destination host.")
    if feats["has_suspicious_port"]:
        risk_factors.append(f"Specifies a non-standard network port (`:{port}` instead of 80/443).")
    if feats["has_url_shortener"]:
        risk_factors.append(f"Uses a URL shortening service (`{host}`) that hides the final destination.")
    if feats["has_suspicious_tld"]:
        tld = host.rsplit(".", 1)[-1] if "." in host else ""
        risk_factors.append(f"Uses a high-risk or frequently abused TLD (`.{tld}`).")
    if matched_keywords:
        risk_factors.append(
            f"Contains {len(matched_keywords)} suspicious keyword(s): {', '.join(matched_keywords[:6])}."
        )
    if feats["num_subdomains"] >= 3:
        risk_factors.append(f"Excessive subdomain nesting ({int(feats['num_subdomains'])} subdomains).")
    if feats["url_length"] > 75:
        risk_factors.append(f"Unusually long URL ({int(feats['url_length'])} characters).")
    if feats["num_hyphens"] >= 4:
        risk_factors.append(f"High hyphen count ({int(feats['num_hyphens'])}), common in spoofed domains.")
    if feats["has_encoded_chars"]:
        risk_factors.append("Contains percent-encoded characters (`%xx`), which can obfuscate payloads or paths.")
    if feats["domain_digits"] >= 4:
        risk_factors.append(f"Domain contains {int(feats['domain_digits'])} digits, resembling auto-generated hosts.")
    if feats["url_entropy"] >= 4.3:
        risk_factors.append(f"High lexical entropy ({feats['url_entropy']:.2f} bits), suggesting randomized strings.")
    if not feats["has_https"] and lower_raw.startswith("http://"):
        risk_factors.append("Uses unencrypted HTTP (`http://`) without TLS.")

    if feats["has_https"]:
        protective_factors.append("Uses HTTPS (`https://`), though attackers can also obtain TLS certificates.")
    if feats["url_length"] <= 50 and feats["num_subdomains"] <= 1 and not matched_keywords:
        protective_factors.append("Short, clean URL structure with low subdomain depth and no phishing keywords.")
    if not feats["has_ip_address"] and not feats["has_at_symbol"] and not feats["has_suspicious_port"]:
        protective_factors.append("No IP-literal masking, `@` redirection tricks, or unusual ports detected.")

    return {
        "host": host,
        "port": port,
        "matched_keywords": matched_keywords,
        "risk_factors": risk_factors,
        "protective_factors": protective_factors,
    }
