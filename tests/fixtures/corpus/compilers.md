# How a compiler works

A compiler translates source code into a lower-level form in several stages.

## Front end

The lexer turns characters into tokens. The parser checks the tokens against the grammar and builds an abstract syntax tree. Semantic analysis then checks types and resolves names.

## Back end

The optimizer rewrites an intermediate representation to make it faster or smaller, for example by removing dead code or inlining small functions. Finally the code generator emits machine instructions for the target processor.

| Stage | Input | Output |
|---|---|---|
| Lexer | characters | tokens |
| Parser | tokens | syntax tree |
| Code generator | intermediate representation | machine code |
