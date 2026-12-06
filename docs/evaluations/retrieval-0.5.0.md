# Carrel 0.5.0 retrieval and code question answering

English | [中文](retrieval-0.5.0.zh-CN.md)

On December 6, 2026, we replayed 398 historical questions against five rebuilt knowledge bases. Compared with 0.4.1, the original 99-question suite gained three top-five passage hits and returned every required file for all ten cross-document questions. On the larger text suite, two fewer questions had a top-five passage hit. Haiku answered 13 of 24 code questions completely from the first response in both versions. With Skill follow-up it answered 20 completely, compared with 23 previously.

## The 99 original retrieval questions

Each question ran at a cutoff of 12 under its original library scope and again with automatic routing. Of the 78 questions with passage annotations, one referred to a manual that had since been replaced. The passage metrics below use the same 77 questions for all three versions. The cross-document and out-of-library tests retain their original denominators.

| Library scope | Version | Evidence Hit@5 | MRR@12 | All required files returned | Out-of-library queries rejected |
|---|---|---:|---:|---:|---:|
| Original | 0.3.0 | 69/77 | 0.7423 | 6/10 | 7/8 |
| Original | 0.4.1 | 72/77 | 0.8723 | 9/10 | 7/8 |
| Original | 0.5.0 | 75/77 | 0.8846 | 10/10 | 7/8 |
| Automatic | 0.3.0 | 69/77 | 0.7358 | 6/10 | 7/8 |
| Automatic | 0.4.1 | 72/77 | 0.8723 | 9/10 | 7/8 |
| Automatic | 0.5.0 | 75/77 | 0.8846 | 10/10 | 7/8 |

Both routing modes found a relevant passage within the first 12 results on all 77 comparable questions in 0.5.0, up from 75 in 0.4.1.

## The 275 text retrieval questions

Four library IDs had changed since 0.4.1. We matched libraries by identity and verified that all 93 source files had the same hashes. We mapped the original evidence to current chunks using the source text and its location. Of 454 evidence groups, 446 could be located in the rebuilt text index. All 454 contribute to coverage.

A top-five hit means that one of the first five direct results contains a relevant passage. MRR measures how early the first relevant passage appears. Full-response coverage also counts original passages returned alongside a hit or read back through the graph. A group earns credit when the response contains one complete accepted combination of passages. Percentages for group coverage are averaged over questions.

| Metric | 0.4.0 as published | 0.4.1 rescored | 0.5.0 rescored |
|---|---:|---:|---:|
| Evidence Hit@5 | 92.36% | 93.45% | 92.73% |
| Evidence MRR@10 | 0.7979 | 0.8141 | 0.7988 |
| Target-document Hit@5 | 98.91% | 98.18% | 97.82% |
| Evidence-group coverage in the first ten direct hits | 90.01% | 89.84% | 88.06% |
| Questions with all evidence groups in the first ten direct hits | 85.09% | 85.82% | 83.27% |
| Evidence-group coverage in the full response | 92.13% | 94.70% | 92.82% |
| Full-response coverage on the 38 cross-document questions | 68.73% | 76.75% | 75.66% |

**Scoring correction.** We rescored the 550 saved responses from 0.4.1 and 0.5.0. The scorer now credits a complete passage joined to a returned chunk after verifying its text, document and version. Its direct rank still comes from the outer hit. We also restored three spreadsheet rows already accepted by the original answer key. Full-response coverage rose from 94.33% to **94.70%** for 0.4.1 and from 91.97% to **92.82%** for 0.5.0. Across the entire suite, the two versions returned **419/454** and **410/454** groups. They returned every required passage on **23/38** and **20/38** cross-document questions, respectively.

**Where evidence went missing.** The initial comparison flagged 15 groups that were still indexed. Reviewing the actual responses showed that five already had enough source text to answer the question, including two with equivalent passages elsewhere in the same document. Four supplied the answer in a graph field but omitted the required source passage. Six groups across five questions lacked a required value, condition or definition. The corrected scores above use the frozen evidence criteria. Separately, three groups depended on details omitted from two regenerated image descriptions. Both images were retrieved.

In two cases the relevant passage ranked fifth before the service distributed results across documents. Holding candidates and scores fixed and removing the per-document quota restored the passage to fifth place in both. In seven groups the graph did identify the passage, but it ranked between 36th and 70th among candidates for source readback, outside the first 24 checked. These observations explain specific misses in the saved runs.

## The 24 code questions

The 18 reference files and 141 marked lines matched the historical sources. For each question, Claude Haiku 5.5 ran in two independent Codex SDK sessions. The first could page through the initial response. The second could also search for files or text and read more source through the Skill. A complete answer had to cover every required point without a critical error. The earlier run used OpenRouter and this run used Anthropic Messages with prompt caching.

| Metric | 0.4.1 | 0.5.0 |
|---|---:|---:|
| Target file in the first five hits | 18/24 | 18/24 |
| A marked line in the first five hits | 17/24 | 17/24 |
| All marked lines in the first ten direct hits | 11/24 | 11/24 |
| All marked lines in the full first response | 13/24 | 12/24 |
| Complete answer from the first response alone | 13/24 | 13/24 |
| Complete answer with Skill follow-up allowed | 23/24 | 20/24 |
| Questions on which the Skill issued another request | 16/24 | 19/24 |

Tool logs and source lines explain the three fewer complete answers. On one question, both initial searches missed the target script. The 0.5.0 agent narrowed its follow-up to another implementation. Replaying the earlier literal search on 0.5.0 still found the target file and all three required lines were readable. On a second question the agent gave both terminal states but omitted the returned status object. On the third it cited all filter conditions and then concluded that one threshold alone determined the outcome. The first-response-only sessions answered the latter two questions completely. Each result reflects one run per condition.

The 497 initial service requests succeeded. All 48 scored SDK sessions reproduced the direct-hit order from the independent first-search replay. Mean time per code answer was 64.4 seconds from the first response alone and 64.2 seconds with follow-up allowed. Mean token use, including cached input, was 96.5k and 138.3k respectively.

The separately scored page-image and document-answer suites are covered in the earlier report. [0.4.1 retrieval and code evaluation](retrieval-0.4.1.md) · [Full 0.4.0 capability evaluation](capability-evaluations-0.4.0.md) · [0.5.0 release notes](../releases/0.5.0.md)
