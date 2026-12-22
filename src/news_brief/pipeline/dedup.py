"""URL normalization, exact deduplication, and multi-outlet story clustering."""

from __future__ import annotations

import re
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from news_brief.models import RawArticle, StoryCluster, canonical_outlet_name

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
    "amid", "over", "into", "new", "says", "said", "report", "news", "story", "here", "what",
    "how", "why", "that", "this", "its", "their", "his", "her", "more", "than",
    "will", "also", "about", "across", "among", "against", "between", "through",
    "under", "while", "could", "would", "should", "have", "has", "had", "not",
    "per", "two", "three", "major", "global", "market", "industry", "company",
    "companies", "enterprise", "according", "confirmed", "confirm", "announced",
    "show", "shows", "citing", "following", "expected", "targeting", "next", "year",
}

_RAW_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*")
_YEAR_TOKEN_RE = re.compile(r"^20\d{2}$")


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
        if len(lower) < 2 or lower in _STOPWORDS or _YEAR_TOKEN_RE.match(lower):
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


def story_text_similarity(text_a: str, text_b: str) -> float:
    """Compute anchor-weighted lexical overlap between two story text signatures."""
    wa = _weighted_tokens(text_a)
    wb = _weighted_tokens(text_b)
    if not wa or not wb:
        return 0.0

    shared_keys = wa.keys() & wb.keys()
    if len(shared_keys) < 3:
        return 0.0

    shared_weight = sum(min(wa[k], wb[k]) for k in shared_keys)
    min_total = min(sum(wa.values()), sum(wb.values()))
    union_total = sum(wa.values()) + sum(wb.values()) - shared_weight

    containment = shared_weight / min_total if min_total else 0.0
    jaccard = shared_weight / union_total if union_total else 0.0

    return 0.6 * containment + 0.4 * jaccard


def _story_similarity(a: RawArticle, b: RawArticle) -> float:
    """Compute anchor-weighted lexical overlap across title, description, and lead snippet."""
    snippet_a = f"{a.title} {a.description} {a.content[:400]}"
    snippet_b = f"{b.title} {b.description} {b.content[:400]}"
    return story_text_similarity(snippet_a, snippet_b)


def cluster_articles(
    articles: list[RawArticle],
    *,
    similarity_threshold: float = 0.20,
    isolated_domain_ids: set[str] | frozenset[str] = frozenset(),
    preferred_domain_ids: set[str] | frozenset[str] = frozenset(),
) -> list[StoryCluster]:
    """Deduplicate identical URLs and group corroborating coverage across ingested feeds."""
    primary_articles = [a for a in articles if a.provider != "broadcast_corroboration"]
    corroboration_articles = [a for a in articles if a.provider == "broadcast_corroboration"]

    # Step 1: exact URL deduplication (keep richest content per bucket so isolated sections stay self-contained)
    by_bucket_url: dict[tuple[str, str], RawArticle] = {}
    for article in primary_articles:
        bucket = article.domain_id if article.domain_id in isolated_domain_ids else "__shared__"
        key = (bucket, normalize_url(article.url))
        existing = by_bucket_url.get(key)
        if existing is None or len(article.combined_text) > len(existing.combined_text):
            by_bucket_url[key] = article

    # Step 2: cluster overlapping events within each bucket against each group's seed article
    groups_by_bucket: dict[str, list[list[RawArticle]]] = {}
    for (bucket, _), article in by_bucket_url.items():
        bucket_groups = groups_by_bucket.setdefault(bucket, [])
        placed = False
        for group in bucket_groups:
            if _story_similarity(article, group[0]) >= similarity_threshold:
                group.append(article)
                placed = True
                break
        if not placed:
            bucket_groups.append([article])

    groups: list[list[RawArticle]] = [
        group for bucket_groups in groups_by_bucket.values() for group in bucket_groups
    ]

    # Step 3: assign each group's domain (preferred dedicated topics claim matching stories first)
    groups_by_domain: dict[str, tuple[str, list[list[RawArticle]]]] = {}
    for group in groups:
        counts: dict[str, int] = {}
        preferred_counts: dict[str, int] = {}
        names: dict[str, str] = {}
        for art in group:
            counts[art.domain_id] = counts.get(art.domain_id, 0) + 1
            if art.domain_id in preferred_domain_ids:
                preferred_counts[art.domain_id] = preferred_counts.get(art.domain_id, 0) + 1
            names.setdefault(art.domain_id, art.domain_name)

        if preferred_counts:
            chosen_domain_id = max(preferred_counts, key=lambda did: preferred_counts[did])
        else:
            chosen_domain_id = max(counts, key=lambda did: counts[did])
        chosen_domain_name = names[chosen_domain_id]

        if chosen_domain_id not in groups_by_domain:
            groups_by_domain[chosen_domain_id] = (chosen_domain_name, [])
        groups_by_domain[chosen_domain_id][1].append(group)

    # Step 4: attach broadcast corroboration items to best matching non-isolated group (never standalone)
    if corroboration_articles:
        candidate_groups: list[list[RawArticle]] = [
            grp
            for dom_id, (_, dom_groups) in groups_by_domain.items()
            if dom_id not in isolated_domain_ids
            for grp in dom_groups
        ]
        for corrob_art in corroboration_articles:
            corrob_outlet = canonical_outlet_name(corrob_art.source_name)
            best_group: list[RawArticle] | None = None
            best_score = 0.0
            for grp in candidate_groups:
                score = max(_story_similarity(corrob_art, a) for a in grp)
                if score >= similarity_threshold and score > best_score:
                    best_score = score
                    best_group = grp
            if best_group is None:
                continue
            existing_outlets = {canonical_outlet_name(a.source_name) for a in best_group}
            if corrob_outlet in existing_outlets:
                continue
            best_group.append(corrob_art)

    clusters: list[StoryCluster] = []
    for domain_id, (domain_name, domain_groups) in groups_by_domain.items():
        # Prefer corroborated (independent-outlet) clusters first, then distinct feeds, then richer text
        domain_groups.sort(
            key=lambda grp: (
                len({canonical_outlet_name(a.source_name) for a in grp}),
                len({a.source_name for a in grp}),
                sum(len(a.combined_text) for a in grp),
            ),
            reverse=True,
        )

        for idx, group in enumerate(domain_groups, start=1):
            canonical = min(group, key=lambda a: (a.title.count("!"), len(a.title)))
            clusters.append(
                StoryCluster(
                    cluster_id=f"{domain_id}_{idx:02d}",
                    domain_id=domain_id,
                    domain_name=domain_name,
                    canonical_title=canonical.title,
                    articles=group,
                )
            )

    return clusters
