### Delete this Section after reading:
This file is a template. All repo is a template.. Change the content with your own information. You can delete this explanation, for instance.
You must:
- Commit weekly
- Fill weekly reports
- Use issues for communication


No final submission without:
- Regular commits
- Updated documentation

use **docs/** folder to keep your files. You will find explanation how to use it in the folder.

## Project Milestones

| Milestone | Deliverable | Suggested Deadline |
|----------|------------|-------------------|
| M1 | Proposal | Week 2 |
| M2 | Requirements | Week 4 |
| M3 | Design | Week 7 |
| M4 | Prototype | Week 10 |
| M5 | Final Report | Week 14 |

for each milestone, you will have issues to complete. I will open issues, you should make required updates to your project. 
You should:
- Comment when done
- Attach files / links
- You give feedback directly in our meeting



Here you go... Fill your information as needed.

Delete until here

---

# Project Title
Student: Your name here


Short description of the research problem and contribution.

---

## Research Objective

Clearly state:
- The research question
- The hypothesis
- The expected contribution

---

## Project Plan
### Timeline
|Date|Task|Output(s)|
|:------ |:----- |:---------|
|April 13-17|Problem Statement, Methodology, Timeline|Proposal.docx|
|April 20-24|...| -- |

---

Sample table formatting
| Left-Aligned | Center-Aligned | Right-Aligned |
| :----------- |:--------------:| -------------:|
| This         | is             | an            |
| aligned      | text           | example       |
| example      | table          | right         |

## Experiments

Each experiment must be:
- Reproducible
- Config-driven
- Logged in `docs/experiment_log.md`

Example:
- exp_01: starting point (baseline)
- exp_02: RAG variant

---

## Running the Code
Explain how to install required packages to run your code.


```bash
pip install -r requirements.txt
python src/experiments/exp_01_baseline.py
````

Or via Docker.

---

## Results

Results are stored in:

* `results/tables`
* `results/figures`

Only final results appear in the paper.

---

## Status

* [ ] Baseline completed
* [ ] Experiments completed
* [ ] Paper draft started

## Repository Framework
Keep this repository in good shape. You can use the framework format below.

```
graduation-project/
│
├── README.md
├── LICENSE
├── .gitignore
│
├── docs/
│   ├── proposal.md
│   ├── requirements.md
│   ├── design.md
│   ├── weekly-reports/
│   │   ├── week01.md
│   │   ├── week02.md
│   │   └── ...
│   └── final-report.md
│
├── src/
│   └── (project source code here)
│
├── tests/
│   └── (unit/integration tests)
│
├── data/ (optional)
│   └── (datasets if needed)
│
├── presentation/
│   └── final-presentation.pptx
│
└── .github/
    ├── ISSUE_TEMPLATE/
    │   ├── weekly-report.md
    │   └── bug-report.md
    └── workflows/
        └── ci.yml
```
