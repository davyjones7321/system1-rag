"""Prepare a sampled multi-hop FRAMES corpus and query set from HuggingFace + Wikipedia API."""

from __future__ import annotations

import ast
import json
import random
import time
from pathlib import Path
from urllib.parse import unquote

import requests
from datasets import load_dataset


def _title_from_url(url: str) -> str | None:
    if "/wiki/" not in url:
        return None
    raw = url.split("/wiki/", 1)[1].split("#", 1)[0]
    return unquote(raw).replace("_", " ")


def _fetch_wikipedia_extracts(titles: list[str]) -> dict[str, str]:
    session = requests.Session()
    session.headers.update({"User-Agent": "RAG-jev-benchmark/1.0 (local research eval)"})
    extracts: dict[str, str] = {}
    for title in titles:
        for attempt in range(3):
            try:
                resp = session.get(
                    "https://en.wikipedia.org/w/api.php",
                    params={
                        "action": "query",
                        "prop": "extracts",
                        "explaintext": "1",
                        "exsectionformat": "plain",
                        "redirects": "1",
                        "titles": title,
                        "format": "json",
                    },
                    timeout=15,
                )
                if resp.status_code == 429:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                resp.raise_for_status()
                pages = resp.json().get("query", {}).get("pages", {})
                for page in pages.values():
                    text = (page.get("extract") or "").strip()
                    if text:
                        extracts[title] = text
                        break
                break
            except Exception:
                time.sleep(0.5)
        time.sleep(0.05)
    return extracts


def main(num_queries: int = 20, seed: int = 42) -> None:
    ds = load_dataset("google/frames-benchmark", split="test")
    rows = random.Random(seed).sample(list(ds), num_queries)

    all_titles: list[str] = []
    parsed_rows: list[tuple[dict, list[str]]] = []
    for row in rows:
        links = ast.literal_eval(row["wiki_links"]) if isinstance(row["wiki_links"], str) else list(row["wiki_links"])
        titles = [t for u in links if (t := _title_from_url(u))]
        parsed_rows.append((row, titles))
        all_titles.extend(titles)

    unique_titles = list(dict.fromkeys(all_titles))
    extracts = _fetch_wikipedia_extracts(unique_titles)

    out_dir = Path("data/frames_eval")
    corpus_dir = out_dir / "corpus"
    corpus_dir.mkdir(parents=True, exist_ok=True)

    corpus_lines: list[str] = []
    title_to_doc_id: dict[str, str] = {}
    for idx, title in enumerate(unique_titles):
        text = extracts.get(title, "")
        if not text:
            continue
        doc_id = f"wiki_{idx}"
        title_to_doc_id[title] = doc_id
        corpus_lines.append(
            json.dumps({"_id": doc_id, "title": title, "text": text, "source": f"wikipedia:{title}"}, ensure_ascii=False)
        )

    query_lines: list[str] = []
    for row, titles in parsed_rows:
        unique_row_titles = list(dict.fromkeys(titles))
        gold_doc_ids = [title_to_doc_id[t] for t in unique_row_titles if t in title_to_doc_id]
        if not unique_row_titles or len(gold_doc_ids) != len(unique_row_titles):
            continue
        query_lines.append(
            json.dumps(
                {
                    "qid": str(row["Unnamed: 0"]),
                    "query": row["Prompt"],
                    "gold_answers": [row["Answer"]],
                    "gold_doc_ids": gold_doc_ids,
                    "answerable": True,
                },
                ensure_ascii=False,
            )
        )

    (corpus_dir / "corpus.jsonl").write_text("\n".join(corpus_lines) + "\n", encoding="utf-8")
    (out_dir / "queries.jsonl").write_text("\n".join(query_lines) + "\n", encoding="utf-8")
    print(f"Prepared {len(corpus_lines)} Wikipedia docs and {len(query_lines)} FRAMES multi-hop queries.")


if __name__ == "__main__":
    main()
