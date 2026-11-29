# What would have to change for clinical use

This project is a **methods demonstration for research use**. It is not a medical device and
nothing in it supports a clinical claim. This page lists what is missing, so nobody mistakes
the structure (declared requirements, ledger, traceability) for a validated product.

| Area | This project today | What clinical use would need |
|---|---|---|
| Model weights | TotalSegmentator `tissue_types`, licensed for **non-commercial use only** | Commercially licensed weights, or an in-house model with its own training records |
| Reference standard | One public reference (SAROS), sparse slices, single standard | Multi-rater reference (e.g. three radiologists), with inter-rater agreement reported |
| Data | Public, retrospective, mixed-thickness scans; 5 mm sparse reference; height almost never available | Thin-slice, full-volume data; recorded height and sex for SMI; **prospective, multi-site** validation |
| Quality system | Pre-declared thresholds, hash-chained ledger, traceability matrix (modelled on IEC 62304 / ISO 14971 style, **not compliant**) | A quality management system; IEC 62304 software life cycle; ISO 14971 risk management file; cybersecurity; PHI handling |
| Change control | Declare → evaluate → approve → release / roll back, per run | A Predetermined Change Control Plan (PCCP) for model updates, agreed with the regulator |
| After release | Input QC flags per run | Post-deployment drift monitoring on real inputs (the QC flags are a starting point) |
| Sarcopenia labels | Shown under several published cutoffs to expose cutoff dependence | A clinically justified cutoff for the intended population, and evidence for the intended use |
