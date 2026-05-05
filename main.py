"""
Scraper for https://newsletter.theindianotes.com
Uses Substack's public JSON API — no auth, no proxy needed.

Usage:
    pip install requests beautifulsoup4
    python scrape_theindianotes.py

Output: ./articles/<date>_<slug>.txt
"""

import requests
import json
import os
import re
import time
from bs4 import BeautifulSoup
from datetime import datetime

BASE_URL = "https://newsletter.theindianotes.com"
OUT_DIR = "articles"
DELAY = 0.75  # seconds between requests — be polite


def fetch_all_post_slugs():
    """Paginate through /api/v1/posts until exhausted."""
    slugs = []
    offset = 0
    limit = 50
    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0 (research/personal use)"})

    while True:
        url = f"{BASE_URL}/api/v1/posts?limit={limit}&offset={offset}&sort=new"
        resp = session.get(url, timeout=15)
        resp.raise_for_status()
        posts = resp.json()

        if not posts:
            break

        for p in posts:
            slugs.append({
                "slug": p.get("slug"),
                "title": p.get("title", ""),
                "subtitle": p.get("subtitle", ""),
                "author": p.get("publishedBylines", [{}])[0].get("name", "Unknown")
                          if p.get("publishedBylines") else "Unknown",
                "date": p.get("post_date", "")[:10],
                "url": p.get("canonical_url", f"{BASE_URL}/p/{p.get('slug')}"),
                "type": p.get("type", "newsletter"),
                "word_count": p.get("wordcount", 0),
                "reactions": p.get("reactions", {}),
                "comment_count": p.get("comment_count", 0),
                "paywalled": p.get("audience", "everyone") != "everyone",
            })

        print(f"  Fetched metadata for posts {offset+1}–{offset+len(posts)}")
        if len(posts) < limit:
            break
        offset += limit
        time.sleep(DELAY)

    return slugs


def fetch_post_body(slug):
    """Fetch full HTML body of a post via /api/v1/posts/<slug>."""
    url = f"{BASE_URL}/api/v1/posts/{slug}"
    resp = requests.get(url, timeout=15,
                        headers={"User-Agent": "Mozilla/5.0"})
    resp.raise_for_status()
    data = resp.json()
    body_html = data.get("body_html", "")
    return body_html


def html_to_text(html):
    """Convert HTML body to clean plain text."""
    soup = BeautifulSoup(html, "html.parser")

    # Remove image captions, subscribe buttons, share widgets
    for tag in soup.select(".image-caption, .button-wrapper, .subscription-widget"):
        tag.decompose()

    # Preserve headers and paragraphs with newlines
    for tag in soup.find_all(["h1", "h2", "h3", "h4"]):
        tag.insert_before("\n\n")
        tag.insert_after("\n")
    for tag in soup.find_all(["p", "li", "blockquote"]):
        tag.insert_after("\n")

    text = soup.get_text(separator=" ")
    # Collapse excessive whitespace/newlines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def save_article(meta, body_text):
    """Write metadata + body to a .txt file."""
    safe_slug = re.sub(r"[^\w\-]", "_", meta["slug"])[:80]
    filename = f"{meta['date']}_{safe_slug}.txt"
    filepath = os.path.join(OUT_DIR, filename)

    with open(filepath, "w", encoding="utf-8") as f:
        f.write(f"Title:        {meta['title']}\n")
        f.write(f"Subtitle:     {meta['subtitle']}\n")
        f.write(f"Author:       {meta['author']}\n")
        f.write(f"Date:         {meta['date']}\n")
        f.write(f"URL:          {meta['url']}\n")
        f.write(f"Type:         {meta['type']}\n")
        f.write(f"Word Count:   {meta['word_count']}\n")
        f.write(f"Comments:     {meta['comment_count']}\n")
        f.write(f"Reactions:    {json.dumps(meta['reactions'])}\n")
        f.write(f"Paywalled:    {meta['paywalled']}\n")
        f.write("=" * 60 + "\n\n")
        f.write(body_text)

    return filepath


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print("Step 1: Fetching post list from API...")
    posts = fetch_all_post_slugs()
    print(f"  Total posts found: {len(posts)}\n")

    success, skipped, errors = 0, 0, 0

    for i, meta in enumerate(posts):
        slug = meta["slug"]
        print(f"[{i+1}/{len(posts)}] {meta['date']} — {meta['title'][:60]}")

        if meta["paywalled"]:
            print("  → Paywalled, skipping body (metadata only)")
            save_article(meta, "[PAYWALLED — body unavailable without subscription]")
            skipped += 1
            continue

        try:
            body_html = fetch_post_body(slug)
            body_text = html_to_text(body_html) if body_html else "[No content returned]"
            path = save_article(meta, body_text)
            print(f"  → Saved: {path}")
            success += 1
        except Exception as e:
            print(f"  → ERROR: {e}")
            errors += 1

        time.sleep(DELAY)

    print(f"\nDone. {success} saved | {skipped} paywalled | {errors} errors")
    print(f"Files in ./{OUT_DIR}/")


if __name__ == "__main__":
    main()