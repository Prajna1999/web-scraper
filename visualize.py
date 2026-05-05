"""
Process 84 scraped articles from The India Notes into a topic universe graph.
Generates topic_universe.json for the D3.js visualization.
"""

import glob
import json
import os
import re

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ARTICLES_DIR = "articles"
OUTPUT_FILE = "topic_universe.json"
N_CLUSTERS = 12
SIMILARITY_THRESHOLD = 0.42
TOP_KEYWORDS_PER_CLUSTER = 3


def parse_article(filepath):
    """Parse a .txt article file into metadata dict + body text."""
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()

    # Split header from body at the === separator
    parts = content.split("=" * 60, 1)
    header = parts[0]
    body = parts[1].strip() if len(parts) > 1 else ""

    meta = {}
    for line in header.strip().split("\n"):
        if ":" in line:
            key, val = line.split(":", 1)
            meta[key.strip().lower()] = val.strip()

    # Extract hearts from reactions JSON
    hearts = 0
    try:
        reactions = json.loads(meta.get("reactions", "{}"))
        hearts = reactions.get("\u2764", 0)
    except (json.JSONDecodeError, TypeError):
        pass

    return {
        "title": meta.get("title", os.path.basename(filepath)),
        "date": meta.get("date", ""),
        "url": meta.get("url", ""),
        "word_count": int(meta.get("word count", 0)),
        "hearts": hearts,
        "body": body,
    }


def extract_cluster_labels(articles, labels):
    """Use TF-IDF to find representative keywords for each cluster."""
    cluster_docs = {}
    for article, label in zip(articles, labels):
        cluster_docs.setdefault(label, [])
        cluster_docs[label].append(article["title"] + " " + article["body"][:1000])

    # Build TF-IDF across all clusters
    all_cluster_texts = []
    cluster_ids = sorted(cluster_docs.keys())
    for cid in cluster_ids:
        all_cluster_texts.append(" ".join(cluster_docs[cid]))

    # Filter out terms that appear across all clusters (too generic)
    custom_stop = [
        "india", "indian", "indians", "people", "users", "app", "apps",
        "like", "just", "one", "also", "use", "way", "new", "don",
        "make", "time", "know", "think", "want", "get", "says", "said",
        "design", "newsletter", "notes", "dharmesh", "subscribe",
        "share", "read", "click", "post", "week", "weekly",
    ]
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    stop_words = list(ENGLISH_STOP_WORDS) + custom_stop

    vectorizer = TfidfVectorizer(
        max_features=500,
        stop_words=stop_words,
        min_df=1,
        ngram_range=(1, 2),
    )
    tfidf_matrix = vectorizer.fit_transform(all_cluster_texts)
    feature_names = vectorizer.get_feature_names_out()

    cluster_labels = {}
    for i, cid in enumerate(cluster_ids):
        scores = tfidf_matrix[i].toarray().flatten()
        top_indices = scores.argsort()[-TOP_KEYWORDS_PER_CLUSTER:][::-1]
        keywords = [feature_names[idx] for idx in top_indices]
        # Title-case the label
        label = " / ".join(w.title() for w in keywords)
        cluster_labels[cid] = label

    return cluster_labels


def main():
    # 1. Parse all articles
    print("Parsing articles...")
    filepaths = sorted(glob.glob(os.path.join(ARTICLES_DIR, "*.txt")))
    articles = [parse_article(fp) for fp in filepaths]
    print(f"  Parsed {len(articles)} articles")

    # 2. Generate embeddings
    print("Generating embeddings (this may download the model on first run)...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    # Use title + first 500 words for embedding
    texts = []
    for a in articles:
        words = a["body"].split()[:500]
        texts.append(a["title"] + ". " + " ".join(words))

    embeddings = model.encode(texts, show_progress_bar=True)
    print(f"  Generated {len(embeddings)} embeddings of dim {embeddings.shape[1]}")

    # 3. Compute similarity matrix
    print("Computing similarity matrix...")
    sim_matrix = cosine_similarity(embeddings)

    # 4. Cluster
    print(f"Clustering into {N_CLUSTERS} groups...")
    # Ward linkage needs euclidean metric — normalize embeddings first
    from sklearn.preprocessing import normalize
    embeddings_norm = normalize(embeddings)
    clustering = AgglomerativeClustering(
        n_clusters=N_CLUSTERS,
        linkage="ward",
    )
    labels = clustering.fit_predict(embeddings_norm)

    # 5. Generate cluster labels
    print("Generating cluster labels...")
    cluster_labels = extract_cluster_labels(articles, labels)
    for cid, label in sorted(cluster_labels.items()):
        count = sum(1 for l in labels if l == cid)
        print(f"  Cluster {cid} ({count} articles): {label}")

    # 6. Build graph JSON
    print("Building graph...")
    nodes = []
    for i, article in enumerate(articles):
        nodes.append({
            "id": i,
            "title": article["title"],
            "date": article["date"],
            "url": article["url"],
            "word_count": article["word_count"],
            "hearts": article["hearts"],
            "cluster_id": int(labels[i]),
            "cluster_label": cluster_labels[int(labels[i])],
        })

    edges = []
    for i in range(len(articles)):
        for j in range(i + 1, len(articles)):
            sim = float(sim_matrix[i][j])
            if sim >= SIMILARITY_THRESHOLD:
                edges.append({
                    "source": i,
                    "target": j,
                    "similarity": round(sim, 3),
                })

    graph = {"nodes": nodes, "edges": edges}

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(graph, f, indent=2, ensure_ascii=False)

    print(f"\nDone! {len(nodes)} nodes, {len(edges)} edges")
    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
