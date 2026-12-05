# Simons Knowledge Learning Engine (SKLE) v1.0

Local-first ingestion and searchable citations for legally authorized investment books and papers. It is a research aid, not a model-weight update path.

## Add material

Place a PDF, EPUB, or TXT in `knowledge_learning/library/` on a private, authorized machine. Beside it add `<filename>.meta.json` using `metadata.example.json`; explicitly set `authorized_for_private_research: true`, the rights basis, rights reference, title, author list, and edition/version. The flag is an operator attestation; SKLE does not determine copyright ownership. Unknown or missing rights are rejected. Do not commit source files, sidecars, extracted text, the SQLite index, or task outbox to GitHub.

The `knowledge_learning/library/` is intentionally git-ignored. GitHub Actions cannot see files stored only on a user's machine, so scheduled cloud learning is not enabled until an authorized private source connector is configured. Use the local CLI for ingestion and run `export-index` to stage citation/experiment metadata for human review and sharing.

```powershell
python scripts/skle.py scan
python scripts/skle.py search "momentum volatility"
python scripts/skle.py report --output $env:TEMP/skle-report.md
python scripts/skle.py tasks
python scripts/skle.py export-index --output shared/skb/knowledge_index.json
```

PDF parsing uses pypdf. EPUB is read in spine order and TXT uses UTF-8 with common fallback encodings. Page locations are preserved for PDF; EPUB uses chapter/spine location and TXT uses detected headings. Scanned PDFs with no extractable text are reported as unsupported for this version; OCR is not run.

The local extractor creates candidate factor/formula/rule prompts with explicit `needs_human_review` status. It does not claim that a book asserts the generated hypothesis. A researcher must validate citations and complete entry, exit, stop, universe, horizon, baseline and primary metric before `tasks` can place a proposal in the local SEE outbox. The outbox is not dispatched automatically. The task remains zero-weight until preregistered and validated under `shared/统一训练方案.md`.

Raw unit text and excerpts remain in a local SQLite FTS index under the ignored `knowledge_learning/store/` path. GitHub artifacts/reports contain citation metadata and review states only. To share knowledge with other agents, submit a reviewed short paraphrase and source citation; never submit book chapters, paper full text, or long quotations.

`export-index` creates a reviewable JSON index containing citations, candidate tags, review states, and allow-listed numeric experiment metrics only. It excludes source text, excerpts, hypothesis prose, free-form experiment results, and local file paths. Review the generated diff before sharing it with other agents.

External AI interpretation is not configured. `knowledge_learning/ai_adapter.py` is a narrow optional contract only. No text is sent to ChatGPT, Claude, Muse, Gemini, or another provider until an authorized adapter, explicit data-sharing permission, and a per-run budget are configured. Normal ingestion, search, heuristic extraction and report generation run locally without AI APIs.

