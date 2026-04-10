# Experiment Log

This document is the **single source of truth** for all experiments conducted
in this project.

If an experiment is not logged here, it does not exist.

This document prevents `we forgot how we got this number` and protects you during reviewer questions.

---

## Experiment Index

| ID | Date | Description | Status | Related Code |
|----|------|-------------|--------|--------------|
| exp_01 | YYYY-MM-DD | Baseline LLM (no retrieval) | completed | exp_01_baseline.py |
| exp_02 | YYYY-MM-DD | RAG with FAISS | running | exp_02_rag_faiss.py |

---

## Experiment Template

### Experiment ID
`exp_XX`

### Date
YYYY-MM-DD

### Objective
What is being tested?  
What hypothesis does this experiment address?

---

### Configuration
- Model:  
- Prompt strategy:  
- Retriever (if any):  
- Dataset / Scenario:  
- Random seed:  

Config file used:
```
configs/experiment.yaml
```

---

### Method
Brief, technical description of:
- Pipeline
- Changes from previous experiments
- What makes this experiment different

No prose. Be precise.

---

### Metrics Used
- Accuracy:
- Consistency:
- Latency:
- Other (specify):

Reference metric definitions from `ai-dss-core`.

---

### Results
Summary of quantitative results.

| Metric | Value |
|------|-------|
| Accuracy | |
| Consistency | |
| Latency (ms) | |

Raw outputs saved in:
```

results/tables/

```

---

### Observations
Key observations:
- Expected behavior?
- Surprises?
- Failure modes?

---

### Decision
What do we do next?
- Keep
- Modify
- Discard
- Use for paper

---

### Relation to Paper
- [ ] Included in paper
- [ ] Used for ablation
- [ ] Background only
