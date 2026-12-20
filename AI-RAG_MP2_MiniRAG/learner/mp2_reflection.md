# MP2 Reflection

**Corpus:** the 5 Sherlock Holmes summaries shipped with MP2 (no custom corpus).
**Stack:** OpenAI `text-embedding-3-small` + `gpt-4o-mini` (via the course's Vocareum
proxy), Qdrant Cloud with qdrant-client 1.10.0, no frameworks.
**Final result:** source-match 5/5; facts matched 11/20 (up from 6/20 at baseline on increasing chunk size from 500 to 1000).

## What worked
**Measuring which facts were in the retrieved chunks, not only in the answer.** My first
validation run passed source-match 5/5 but matched only 6/20 expected facts, and I assumed
the model was paraphrasing. I checked whether each missing fact appeared in the 3 chunks
sent to the model. For q3 I had read the section name "The Hat and the Goose" as proof the
facts were there, but that section was split into two chunks, and the one containing
"commissionaire" and "Tottenham Court Road" ranked #4.

I then compared chunking options in memory by counting expected facts in the top-3 chunks:

| Option | Facts in top-3 chunks (of 20) |
|---|---|
| 500-char chunks (original) | 7 |
| 500-char chunks, max one chunk per section | 7 |
| 1000-char chunks | 16 |

My **chunk_document** is a from-scratch version of Week 8's Docling HybridChunker: split on detected section headings, pack paragraphs up to a size limit, keep the heading as metadata, and prepend it before embedding (like contextualize()). I have not used docling as its not mentioned in requirements list and more over our corpus is plain text files.

Switching `TARGET_CHUNK_SIZE` from 500 to 1000 (82 → 44 chunks) raised validation from
6/20 to 11/20 facts. q2 (Speckled Band) went from 0/6 to 4/6, and q3 from 1/3 to 2/3.
At 500 characters each section was split into 2–3 chunks with similar scores, and the
piece holding the answer often fell just outside the top 3. At 1000, most sections fit
in one chunk.

## What didn't work
**Fixing the system prompt first.** I rewrote the system prompt to answer every part of
the question, include exact names and places, and keep the excerpts' wording. Facts matched
stayed exactly 6/20, question by question, because the missing facts weren't in the context.
For q2 ("What killed Julia Stoner…?") all 3 retrieved chunks came from "The Death of Julia
Stoner", the section whose words best match the question. The answer is in "The
Explanation" (ranked #4–#5) and "The Vigil" (outside the top 10), so the model only saw the
mystery, not the solution.

The prompt change did make one behaviour better: on q5 the model now says what the excerpts
don't cover instead of guessing. I kept it for that reason.

**q5 still fails (0/3) at both chunk sizes.** "Charing Cross" and "Godfrey Norton" are in
chunks that don't share wording with the question ("fire trick", "why did he fail"). It
needs two separate parts of the story, which dense retrieval with k=3 doesn't reliably find.

## What I'd change
Try the Week 9 hybrid + cross-encoder rerank on q5 and q2's "swamp adder": retrieve ~20
candidates, then let a cross-encoder score the question against each chunk. The reranker
reads both texts together, so it may rank "Irene Adler Wins" (Charing Cross) and "The
Vigil" higher. I would also make overlap reliable: mine only carries the previous chunk's
last sentence if it's ≤ 80 characters, and most narrative sentences are longer, so most
chunks get no overlap.

## One surprise
**How much of the remaining gap is the grader, not the pipeline.** The fact check is an
exact substring match. q1's answer says John Clay is "one of the most cunning thieves in
London", but the fact "thief" isn't a substring of "thieves". q2 says the snake "had been
trained by" Roylott, which misses "trained the snake". "wanted for murder, theft, smashing
and forgery" was in the retrieved chunk, but no natural answer repeats it word for word.
I didn't change the predefined facts; with an LLM judge (Week 6-3) or RAGAS (Week 7-5)
these answers would score much closer to correct.

A second, smaller surprise: limiting results to one chunk per section fixed q2's retrieval
but broke q4 (3 → 1 facts), because q4's answer is spread over two chunks of the same
section. A fix for one question can hurt another, which is why I measured all five each time.

## Validation runs
| Run | Change | Source-match | Facts matched |
|---|---|---|---|
| 1 | Baseline (500 chars) | 5/5 | 6/20 |
| 2 | New system prompt | 5/5 | 6/20 |
| 3 | 1000-char chunks | 5/5 | 11/20 |
| 4 | Hybrid rerank 1000-char chunks | 5/5 | 11/20 |

The baseline is in `mp2_validation_baseline.txt`.
The full output of the final run after changing chunk size from 50 to 100 is in `mp2_validation.txt`. 
Hybrid rerank run output is in `mp2_validation_hybrid.txt`.

Its quiet surprising that hybrid rerank didnt change the validations overall.
Dense top-20 + BM25 top-20 → RRF → cross-encoder (ms-marco-MiniLM-L-6-v2) scored the same 11/20 facts as dense-only (5/5 source-match), and was slower (~3–5 s vs ~3 s per question)

One surprising note on hybrid rerenak execution results, q1 under hybrid scored 1/5 or 2/5 on identical retrieved chunks even at temperature 0 on consecutive runs (LLM behaves differently per execution)

## QnA Output Samples from Mini RAG

Mini-RAG over the Sherlock Holmes corpus.
Type your question. Empty line or Ctrl-C to exit.

? What did Wilson say about his pawnshop assistant?

Wilson described his pawnshop assistant, Vincent Spaulding, as small, quick, and clever. He mentioned that Spaulding was willing to work for half wages because he wished to learn the trade. Additionally, Wilson noted that Spaulding had a fondness for photography and spent much time in the cellar developing pictures. (Source: The Red-Headed League — Holmes Investigates)

  Sources:
    - The Red-Headed League — Holmes Investigates
    - The Red-Headed League — The Strange Work
    - The Red-Headed League — Introduction
  Latency: 4271ms

? What did Holmes and Watson did in Stoke Moran?

In Stoke Moran, Holmes and Watson examined the three bedrooms in the inhabited wing: Helen's old room, Julia's old room, and Doctor Roylott's room. In Julia's room (now Helen's), Holmes noted several oddities, including a bell-rope that connects to nothing, which is a dummy attached to a ventilator that opens into Doctor Roylott's bedroom rather than the outside air. He also observed that the bed is bolted to the floor and cannot be moved, and that the lamp burns near the bed with the dummy bell-pull hanging above the pillow. (Source: The Adventure of the Speckled Band — Holmes Investigates)

  Sources:
    - The Adventure of the Speckled Band — Holmes Investigates
    - A Scandal in Bohemia — Holmes Disguises Himself
    - The Adventure of the Engineer's Thumb — Holmes's Investigation
  Latency: 4681ms

? What happened in Summer of 1889 to Doctor Watson?

In the summer of 1889, Doctor Watson was called early one morning to attend a patient at Paddington Station. A guard had brought in a young, pale, well-dressed gentleman whose right hand was wrapped in a bloody handkerchief, and his thumb was severed cleanly at the base. (Source: The Adventure of the Engineer's Thumb — Introduction)

  Sources:
    - A Scandal in Bohemia — Introduction
    - The Adventure of the Engineer's Thumb — Introduction
    - The Adventure of the Speckled Band — Holmes Investigates
  Latency: 3759ms

## Note on tools
Used Chat Assistant for python syntax help.