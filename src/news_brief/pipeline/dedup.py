"""URL normalization, exact deduplication, and multi-outlet story clustering."""

from __future__ import annotations

import re
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from news_brief.models import RawArticle, StoryCluster

_TRACKING_PARAMS = {
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_term",
    "utm_content",
    "fbclid",
    "gclid",
    "ref",
    "source",
    "mod",
    "ocid",
}

_STOPWORDS = {
    "a", "an", "the", "in", "on", "of", "to", "for", "with", "at", "by", "from",
    "as", "is", "are", "was", "were", "be", "been", "and", "or", "but", "after",
    "amid", "over", "into", "new", "says", "said", "report", "news", "here", "what",
    "how", "why", "that", "this", "its", "their", "his", "her", "more", "than",
    "will", "also", "about", "across", "among", "against", "between", "through",
    "under", "while", "could", "would", "should", "have", "has", "had", "not",
    "per", "two", "three", "major", "global", "market", "industry", "company",
    "companies", "enterprise", "according", "confirmed", "confirm", "announced",
    "show", "shows", "citing", "following", "expected", "targeting", "next", "year",
}

_RAW_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*")


def normalize_url(url: str) -> str:
    """Strip tracking query parameters, fragments, and trailing slashes."""
    parsed = urlparse(url.strip())
    filtered_query = [
        (k, v) for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if k.lower() not in _TRACKING_PARAMS
    ]
    cleaned = parsed._replace(
        scheme=parsed.scheme.lower() or "https",
        netloc=parsed.netloc.lower().removeprefix("www."),
        path=parsed.path.rstrip("/") or "/",
        query=urlencode(sorted(filtered_query)),
        fragment="",
    )
    return urlunparse(cleaned)


def _weighted_tokens(text: str) -> dict[str, float]:
    """Extract content tokens with higher weight on high-signal anchors (numbers, CVEs, acronyms)."""
    weights: dict[str, float] = {}
    for raw in _RAW_TOKEN_RE.findall(text):
        lower = raw.lower()
        if len(lower) < 2 or lower in _STOPWORDS:
            continue
        has_digit = any(ch.isdigit() for ch in raw)
        is_acronym = raw.isupper() and len(raw) >= 2
        if has_digit:
            # Numbers, dollar amounts, CVE IDs, percentages, capacities (e.g. 84b, 34, cve-2026-48120)
            weight = 3.0 if "-" in raw else 2.2
        elif is_acronym:
            weight = 2.0
        elif len(lower) >= 6:
            weight = 1.2
        else:
            weight = 1.0
        weights[lower] = max(weights.get(lower, 0.0), weight)
    return weights


def _story_similarity(a: RawArticle, b: RawArticle) -> float:
    """Compute anchor-weighted lexical overlap across title, description, and lead snippet."""
    snippet_a = f"{a.title} {a.description} {a.content[:400]}"
    snippet_b = f"{b.title} {b.description} {b.content[:400]}"

    wa = _weighted_tokens(snippet_a)
    wb = _weighted_tokens(snippet_b)
    if not wa or not wb:
        return 0.0

    shared_keys = wa.keys() & wb.keys()
    if not shared_keys:
        return 0.0

    shared_weight = sum(min(wa[k], wb[k]) for k in shared_keys)
    min_total = min(sum(wa.values()), sum(wb.values()))
    union_total = sum(wa.values()) + sum(wb.values()) - shared_weight

    containment = shared_weight / min_total if min_total else 0.0
    jaccard = shared_weight / union_total if union_total else 0.0

    return 0.6 * containment + 0.4 * jaccard


def cluster_articles(
    articles: list[RawArticle],
    *,
    similarity_threshold: float = 0.20,
) -> list[StoryCluster]:
    """Deduplicate identical URLs and group corroborating coverage of the same event within each domain."""
    # Step 1: exact URL deduplication (keep richest content)
    by_url: dict[str, RawArticle] = {}
    for article in articles:
        norm = normalize_url(article.url)
        existing = by_url.get(norm)
        if existing is None or len(article.combined_text) > len(existing.combined_text):
            by_url[norm] = article

    # Step 2: group by domain and cluster overlapping events
    by_domain: dict[str, list[RawArticle]] = {}
    for article in by_url.values():
        by_domain.setdefault(article.domain_id, []).append(article)

    clusters: list[StoryCluster] = []
    for domain_id, domain_articles in by_domain.items():
        domain_clusters: list[list[RawArticle]] = []

        for article in domain_articles:
            placed = False
            for group in domain_clusters:
                if any(
                    _story_similarity(article, member) >= similarity_threshold
                    for member in group
                ):
                    group.append(article)
                    placed = True
                    break
            if not placed:
                domain_clusters.append([article])

        # Prefer corroborated (multi-source) clusters first, then richer text
        domain_clusters.sort(
            key=lambda grp: (
                len({a.source_name for a in grp}),
                sum(len(a.combined_text) for a in grp),
            ),
            reverse=True,
        )

        for idx, group in enumerate(domain_clusters, start=1):
            # Choose the cleanest/most descriptive headline as canonical
            canonical = min(group, key=lambda a: (a.title.count("!"), len(a.title)))
            clusters.append(
                StoryCluster(
                    cluster_id=f"{domain_id}_{idx:02d}",
                    domain_id=domain_id,
                    domain_name=canonical.domain_name,
                    canonical_title=canonical.title,
                    articles=group,
                )
            )

    return clusters
