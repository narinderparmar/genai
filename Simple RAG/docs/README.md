# RAG/AI Test Pack — ExamplePDF

Files and expected chunking behavior:

| File | Structure | Expected chunk behavior |
|------|-----------|------------------------|
| paper-style.pdf | Two-column, abstract, numbered sections, footnotes, references | Chunks should respect the column break and isolate the reference list; headings should attach to following text |
| slides-style.pdf | 15 sparse pages, large titles, short bullets | Each slide yields one or two short chunks; titles extract cleanly |
| report-style.pdf | TOC, nested headings, table, chart-as-image | TOC lines should not be treated as body; table extracted as a unit; image page yields no spurious text |
| contract-style.pdf | Numbered clauses, dense justified text, signature block | Chunk boundaries at clause numbers; signature block isolated |
| headers-footers-variant.pdf | Repeating running header + page numbers | Header/footer lines should be removed before chunking (known gotcha: naive splitters keep them) |

All text content is placeholder (lorem-ipsum-style). Structure, not content, is under test.
