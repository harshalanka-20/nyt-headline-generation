# Aggregate result provenance

- `six_model_reported.csv`: transcribed from Table 2 (page 4) of the final Team 7 report, consistent with its README and saved consolidated-notebook outputs. Not a fresh calculation.
- `four_model_original_summary.csv`: original four-system pre-PEGASUS summary, with rounded ROUGE values.
- `t5_temporal_original_summary.csv`: original standard/metadata T5 temporal summary only; not the full six-system comparison.
- `five_challenges_summary.csv`: original 2018 pilot results. The final saved training notebook reports `Lexical_Strong` for the frozen reranker; the ROUGE-L improvement is small and its paired confidence interval includes zero.

Article-level data, full prediction caches, individual reviewer ratings and private model-label keys are excluded. Additional aggregate CSVs must be inspected before inclusion. Full benchmark reproduction requires authorized local data and prediction caches or model generation.

Additional report-derived summaries (not new calculations):

- `report_human_evaluation.csv`: Table 4, page 7; percentages are individual ratings, not unique headlines.
- `report_paired_bootstrap.csv`: Table 3, page 6; unadjusted 95% percentile intervals.
- `report_temporal_selected.csv`: selected numerical results on pages 5–6, not a complete temporal table.

- `checkpoint_audit_reported.csv` and `checkpoint_audit_yearly_reported.csv`: original saved checkpoint-audit summaries, transcribed from the local terminal output. Standard and Metadata T5 each matched all 48 sampled predictions (16 per year, 2019–2021). This is not a PEGASUS audit or a full-test reproduction.
