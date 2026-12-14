# DocuSense testing and results

This report covers what worked, what did not, and what the test results can actually show. The detailed records are in the [results folder](results/).

## 1. App tests

The project passed **95 automated tests**. One warning came from a library used by the tests; the dependency check found no broken packages. The [test summary](results/test-summary.txt) records the result.

These tests cover signing in, admin and user permissions, uploading and removing documents, private chats, source links, opening the original source, answers, and the admin Insights page. They used stand-ins for the outside AI services. This shows that the app's main features work under test conditions, but it does not prove that a live AI answer will always be correct.

## 2. Scripted questions

The app was also checked with [31 prepared questions](results/scripted-chat-31.json). The documents contained answers to 24 questions; the other 7 should have received a “not enough information” response. In both versions tested, the app found the expected text among its first four search results for all 24 answerable questions. All 24 scored answers had working source links, and the answer-or-no-answer decision was right in all 31 cases. There were no app errors. Each version still produced one answer that covered only part of the question.

This check used simple local search and prepared answer drafts instead of live AI calls. It is useful for catching changes that break the app, but its perfect scores should not be presented as live AI accuracy.

## 3. Live questions

The older live runs used Google to prepare text for search, Pinecone to find relevant passages, and Groq to write answers. The app considered up to four passages for each question. The optional second sorting step was off. Each run kept its test documents separate and cleaned them up afterward.

| Result | [12 demo questions](results/end-to-end-12.json) | [8 development questions](results/end-to-end-8.json) | [16 new questions](results/holdout-16.json) |
| --- | ---: | ---: | ---: |
| Questions with / without an answer in the documents | 11 / 1 | 6 / 2 | 14 / 2 |
| Expected text found in the first four search results | 11/11 | 6/6 | 14/14 |
| Ranking score (1 means the expected text was always first) | 0.955 | 1.000 | 1.000 |
| Working source links, among answers that included links | 11/11 | 7/7 | 7/7 |
| Source passages that opened correctly | 11/11 | 6/6 | 14/14 |
| Correct decision to answer or say there was not enough information | 12/12 | 7/8 | 7/8 scored cases |
| Requests that failed | 0 | 0 | 8 |
| Questions flagged by the automatic checks | 1 | 3 | 10 |
| Average response time | 14.9 s | 17.4 s | 7.5 s for 8 completed requests |

Finding the expected passage was usually not the problem in these question sets. Some answers were incomplete, and some requests failed after the search had already worked:

- In the **12-question run**, one answer about an older handbook left out half of the expected points, despite having a working source link. The other ten answerable questions covered their expected points. The question with no answer in the documents was handled correctly.
- In the **8-question run**, two answers about older policies missed details. The app also answered one question that should have received a “not enough information” response. Another answer was marked incomplete even though it contained the expected keywords. This is a reminder that matching a few words does not tell the whole story.
- In the **16-question run**, eight requests stopped with an error while the app was trying to produce an answer. Of the eight that finished, one answer was incomplete and another had no usable source link. The 7/7 figure for source links only counts answers that included links; it is not a score for all 16 questions.

A working source link means the linked document can be opened. It does **not** prove that every statement in the answer is supported by that document. The response times are also not a fair speed comparison: the question sets differed, and the last run had eight failed requests.

These three runs used an **older version of the answer instructions**. The submitted app uses a newer version, so their scores should not be treated as a full test of the submitted version.

### Live check of the submitted app

A smaller [live check](results/submission-v7-smoke.json) **passed** with the submitted answer instructions, Gemini 3.1 Flash Lite, and Pinecone. It used a fictional sample PDF in a separate temporary test area that was removed afterward. Admin and user sign-in, PDF upload, search, a saved chat answer, the source link, and admin Insights worked. The app answered the annual-leave question with a source and said there was not enough information to give an unknown personal phone number. Insights showed two answer requests and no server errors.

The short text shown with the source link ended before the leave rule, so the check opened the linked passage to confirm it. The UI page loaded, but this automated check did not click through the browser visually. **Two successful questions show that this setup works; they do not establish how reliable it is across many questions.**

## 4. Vector search and optional reranking

The app can optionally take a larger set of search results and sort them again before choosing which passages to use. This extra step is called **reranking** and is off by default.

In a [10-question comparison](results/vector-baseline.json), nine questions had answers in the documents. Both [ordinary search](results/vector-baseline.json) and [search with reranking](results/rerank-20.json) found the expected passage among the first four results for all nine. The ranking score rose from **0.944 to 1.000** because one expected passage moved from second place to first; the other eight were already first. The reranking run did not need to fall back to the original order.

If the reranking service fails, the app uses the original search order; the app tests cover that case. This small comparison checked the **order of search results**, not whether the final answers improved. It also did not compare the time or cost of answering with and without reranking.

## What the tests showed

The main app features work in the automated tests, and search found the expected passages in these small prepared sets. The live results show why finding a passage is only one part of the job: an answer can still miss details, answer a question it should leave unanswered, or fail when an outside AI service is unavailable.

The current submitted version passed a small live check. A larger live question set and a person checking each answer against its source would give a much stronger picture of answer quality. The saved results do not justify a single percentage for overall factual accuracy.
