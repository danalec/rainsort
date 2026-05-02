# Rainsort

**Intelligent bookmark organization system for [raindrop.io](https://raindrop.io)**

Automatically categorizes and tags bookmarks using NLP techniques including sentence embeddings, clustering, and semantic similarity classification.

---

## Features

| Feature | Description |
|---------|-------------|
| **Semantic Classification** | Uses sentence embeddings to understand bookmark content, not just keyword matching |
| **Fast Processing** | Polars CSV loading (10-100x faster than pandas), batch embedding generation |
| **Smart Clustering** | K-means clustering groups similar bookmarks before classification |
| **Collection Taxonomy** | Curated collections covering programming, AI/ML, trading, music, etc. |
| **Tag Generation** | Extracts meaningful tags from content, filters auto-generated noise |
| **Broken URL Detection** | Identifies dead links, marks them but never deletes |
| **Incremental Processing** | SQLite cache enables resume from interruptions |
| **Dry Run Mode** | Preview all changes before syncing to API |
| **Rate-Limited API Client** | Respects raindrop.io's 120 req/min limit |

---

## Installation

### Requirements

- Python 3.10+
- Windows/Linux/macOS
- Optional: CUDA-capable GPU for faster embedding generation

### Install Steps

```bash
# Navigate to project directory
cd rainsort

# Create virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
.venv\Scripts\activate     # Windows

# Install the package
pip install -e .
```

### Verify Installation

```bash
rainsort --help
```

---

## Quick Start

### Step 1: Export from Raindrop.io

1. Open [Raindrop.io Settings](https://app.raindrop.io/settings)
2. Click **Export** → **CSV (with folders)**
3. Download and save the file

### Step 2: Preview Organization (Dry Run)

```bash
# Test with a small sample
rainsort run bookmarks.csv --sample 100 --dry-run --skip-analysis

# Full dataset
rainsort run bookmarks.csv --dry-run --skip-analysis
```

Output files are saved to `output/`:
- `preview_report.html` - Full classification preview
- `progress_report.json` - Processing statistics

### Step 3: Apply Changes

```bash
# Set API token (from https://app.raindrop.io/settings/integrations)
export BOOKMARK_ORG_RAINDROP_API_TOKEN="your-token-here"

# Apply changes to raindrop.io
rainsort run bookmarks.csv --apply --token YOUR_TOKEN
```

---

## CLI Commands

### `run` - Full Pipeline

```bash
rainsort run <csv_file> [options]
```

**Options:**

| Option | Description | Default |
|--------|-------------|---------|
| `--dry-run/--apply` | Preview mode vs live sync | `--dry-run` |
| `--sample N` | Process only N bookmarks (testing) | 0 (all) |
| `--skip-analysis` | Skip URL metadata extraction | False |
| `--batch-size N` | Processing batch size | 1000 |
| `--config PATH` | Custom config file | `config.yaml` |
| `--output PATH` | Output directory | `output/` |
| `--token TOKEN` | Raindrop.io API token | From config/env |

### `ingest` - Load and Analyze CSV

```bash
rainsort ingest <csv_file>
```

Displays bookmark count, folder distribution, and tag statistics.

### `classify` - Test Classification

```bash
rainsort classify <csv_file> --sample N
```

### `analyze` - URL Analysis

```bash
rainsort analyze <csv_file> --sample N
```

Extracts content from URLs using Trafilatura.

### `sync` - API Sync Only

```bash
rainsort sync <csv_file> --token YOUR_TOKEN
```

### `broken` - List Broken URLs

```bash
rainsort broken <csv_file>
```

### `clear-cache` - Reset Cache

```bash
rainsort clear-cache --confirm
```

---

## Architecture

### Project Structure

```
rainsort/
├── src/rainsort/
│   ├── models/
│   │   ├── bookmark.py      # Bookmark Pydantic model with embedding storage
│   │   └── collection.py    # Collection model, taxonomy definitions
│   │
│   ├── ingestion/
│   │   ├── csv_loader.py    # Polars-based CSV loading, domain extraction
│   │   └── url_analyzer.py  # Async Trafilatura content extraction
│   │
│   ├── embedding/
│   │   ├── encoder.py       # SentenceTransformer wrapper, batch encoding
│   │   └── classifier.py    # Clustering + embedding similarity classification
│   │
│   ├── tagging/
│   │   └── generator.py     # Tag extraction, deduplication, blacklist filtering
│   │
│   ├── sync/
│   │   ├── raindrop_api.py  # Rate-limited async API client
│   │   └── sync_manager.py  # Orchestration, dry-run preview, reports
│   │
│   ├── utils/
│   │   ├── config.py        # Pydantic-settings configuration
│   │   ├── cache.py         # SQLite cache manager
│   │   └── progress.py      # Rich progress tracking
│   │
│   └── main.py              # CLI entry point (Typer)
│
├── pyproject.toml           # Package metadata, dependencies
├── data/cache/              # SQLite processing cache
└── output/                  # Generated reports
```

### Data Flow

```
CSV Export → CSV Loading (Polars) → URL Analysis (Optional) → Embedding Generation → Classification → Tag Generation → Sync (Optional) → Output Reports
```

---

## How It Works

### Classification Algorithm

**Two-stage approach:**

1. **Clustering**: K-means groups similar bookmarks using embeddings
2. **Collection Assignment**: Compare cluster centroids to collection embeddings, assign by cosine similarity

### Collection Taxonomy

Curated collections with keyword definitions:

| Collection | Keywords |
|------------|----------|
| programming | github, code, python, javascript, api, library |
| ai-ml | machine learning, ai, llm, neural, gpt, transformer |
| security | security, hacking, vulnerability, privacy, encryption |
| trading | trading, stock, crypto, forex, investment, market |
| music | music, soundcloud, spotify, podcast, audio |
| videos | youtube, video, streaming, media, movie |
| tools | tool, utility, app, service, platform |
| hardware | hardware, device, electronics, raspberry, arduino |
| mathematics | math, algebra, geometry, calculus, statistics |
| science | science, research, paper, physics, biology |
| reference | reference, documentation, wiki, guide, cheatsheet |
| articles | article, blog, news, medium, substack |
| social-media | twitter, reddit, facebook, instagram |
| courses | course, tutorial, learn, education, training |
| documentation | docs, readme, specification, api-docs |
| business | business, startup, company, marketing |

### Tag Generation

Tags extracted from:
- Bookmark title keywords
- Excerpt/domain keywords
- Collection-specific keywords

Filtered: blacklisted tags (`ifttt`, `feedly`, etc.), deduplicated, limited to max_tags.

---

## Configuration

Create `config.yaml`:

```yaml
raindrop_api_token: null
raindrop_rate_limit: 120

batch_size: 1000
embedding_model: "all-MiniLM-L6-v2"
embedding_device: "cpu"
num_clusters: 50
min_confidence: 0.3
max_tags: 5

cache_dir: "data/cache"
output_dir: "output"
```

### Environment Variables

Override with `BOOKMARK_ORG_` prefix:

```bash
export BOOKMARK_ORG_RAINDROP_API_TOKEN="your-token"
export BOOKMARK_ORG_EMBEDDING_DEVICE="cuda"
```

---

## License

Dual-licensed under **MIT** and **Apache 2.0**.