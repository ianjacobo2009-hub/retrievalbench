# Source and license

The 16 articles in `corpus/` and the questions in `evalset/squad-demo.jsonl` come from the development set of SQuAD v1.1 (Rajpurkar, Zhang, Lopyrev and Liang, 2016, "SQuAD: 100,000+ Questions for Machine Comprehension of Text"), which is built from English Wikipedia articles.

SQuAD is distributed under the Creative Commons Attribution-ShareAlike 4.0 license (CC BY-SA 4.0), and so are these derived files. The article text is unchanged except for joining each article's paragraphs with blank lines. Question types were assigned by a simple rule in `squad/make_demo.py`; they are not part of SQuAD.

Source file: `dev-v1.1.json` from https://rajpurkar.github.io/SQuAD-explorer/ (SHA-256 `95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9`).
