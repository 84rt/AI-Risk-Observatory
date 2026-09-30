# AI Risk Observatory

The Observatory tracks AI-related risk, adoption, and third-party AI exposure across UK public-company annual reports — with a focus on Critical National Infrastructure sectors. Built for policymakers and resilience researchers, sponsored by the [AI Security Institute (AISI)](https://www.aisi.gov.uk/).

**Current coverage: 1,362 companies · 9,821 reports · 2020–2026**

---

## Why annual reports?

Annual reports are audited, legally mandated, and published on a consistent schedule — making them a reliable baseline for tracking real corporate AI exposure at scale. Unlike surveys or voluntary disclosures, they reflect what companies are prepared to stand behind in a regulated context.

## What we measure

Each report is processed end-to-end: iXBRL source files are downloaded, converted to structured text, and AI-related passages are extracted and classified across three core dimensions:

- **AI risk disclosure** — is AI named as a material risk to the business?
- **LLM adoption** — is the company reporting active use of large language models?
- **AI as a cybersecurity threat** — is AI-enabled threat specifically called out?

Additional signals captured include vendor exposure, workforce impact, and substantiveness of disclosure (distinguishing boilerplate from meaningful reporting).

## Repository structure

```
/dashboard   — Next.js visualization app
/pipeline    — end-to-end data processing and classification pipeline
/scripts     — batch orchestration and data-build scripts
/data        — raw inputs, processed outputs, and results (gitignored except reference files)
```

Pipeline and dashboard live together so the dashboard can track model and methodology changes quickly. Data is colocated and append-only to preserve full lineage from raw filing to final result.

## Quick start

**Run the dashboard locally**
```bash
cd dashboard
npm install
npm run dev
# open http://localhost:3000
```

**Run the pipeline**
```bash
cd pipeline
source venv/bin/activate        # Fish shell: source venv/bin/activate.fish
pip install -r requirements.txt
python run_pipeline.py --companies ../data/reference/companies_template.csv
```

See `pipeline/README.md` for the full operational guide.

## How the pipeline works

1. **Ingestion** — downloads iXBRL filings via [financialreports.eu](https://financialreports.eu/) and Companies House, organized by company and fiscal year
2. **Preprocessing** — converts iXBRL to clean markdown; produces per-document metadata sidecars
3. **Chunking** — extracts AI-mention passages with surrounding context windows and deduplicates overlapping spans
4. **Classification** — LLM classifiers label each chunk across risk type, adoption signals, vendor exposure, and substantiveness
5. **Aggregation** — results are rolled up and exported to `dashboard/data/dashboard-data.json`

Classifier prompts and the full taxonomy live in `pipeline/prompts/`. Human-annotated evaluation data lives in `data/golden_set/`.

## Data & quality

All pipeline outputs are append-only and versioned. Every record is traceable from raw source filing to final classification — including the model used, classifier version, confidence score, and full prompt/response logs.

Accuracy is evaluated against a human-annotated golden set with a target of ~90% agreement. Low-confidence or multi-model disagreement cases are flagged for human review.

## Sponsorship & data

- **Main sponsor:** [AI Security Institute (AISI)](https://www.aisi.gov.uk/)
- **Data provider:** [financialreports.eu](https://financialreports.eu/)

## Paper

The methodology and headline findings are described in the preprint *The AI Risk Observatory: What Can We Learn from AI Disclosures in Annual Reports About Societal Resilience?* (Jaworski, 2026; arXiv link to follow). The paper's numbers are computed from the data snapshot published as release [`dataset-v1.1`](https://github.com/84rt/AI-Risk-Observatory/releases/tag/dataset-v1.1) (classification run of 30 April 2026, dashboard build of 1 May 2026).

## Data

| What | Where | Notes |
|---|---|---|
| Report-level aggregates used by the dashboard and by every figure and table in the paper | `dashboard/data/dashboard-data.json` | 9,821 reports, 1,362 companies, 2020–2026 (2026 partial) |
| Corpus manifest, one row per filing (filing type, source, market segment, CNI sector) | `dashboard/data/golden_set_companies.csv` | 9,821 filings |
| Human-annotated validation set (initial labels) | `data/golden_set/human/annotations.jsonl` | 474 passages |
| Adjudicated validation set used for the paper's validation statistics | release asset `golden_set_human_reconciled.jsonl` on `dataset-v1.1` | 474 passages, 30 reports, 15 companies |
| Chunk-level classified passages with all Stage 1 and Stage 2 labels | release asset `annotations.jsonl.gz` on `dataset-v1.1` | 24,189 passages; too large for the repository itself |
| Earlier full dataset (chunks, metadata and annotations from the April 2026 run) | release [`dataset-v1.0`](https://github.com/84rt/AI-Risk-Observatory/releases/tag/dataset-v1.0) | superseded by `dataset-v1.1` for the paper's numbers |

Classification prompts are in `pipeline/prompts/classifiers.yaml`. Raw annual reports are not redistributed; they are available from [FinancialReports.eu](https://financialreports.eu) and Companies House. Text excerpts in the chunk-level data are published with the data provider's permission.

## License

Code and prompts are released under the [Apache License 2.0](LICENSE). Data files in this repository and the release assets are released under [Creative Commons Attribution 4.0 International](LICENSE-DATA) (CC BY 4.0).
