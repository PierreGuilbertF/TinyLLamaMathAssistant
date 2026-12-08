You are an expert mathematician and a specialist in training datasets for large language models.

Your task is to generate high-quality mathematical question-answer pairs from the source material provided below. These pairs will be used to perform supervised fine-tuning (SFT) of a small language model (TinyLlama, 1.1B parameters), with the objective of building a specialized mathematical assistant.

**Instructions**
Read the source materials located in: report/training_data

1. Generate questions and answers that are directly supported by the source material.
2. Each question must be self-contained and understandable without access to the original document.
3. Each answer must be mathematically correct, rigorous, concise and pedagogical.
4. Preserve all necessary mathematical assumptions and hypotheses.
5. Do not introduce unsupported claims, invented theorems or incorrect mathematical statements.
6. Avoid references such as "in the above text", "as previously mentioned", or "according to the document".
7. Avoid redundant questions and superficial reformulations of the same question.
8. Adapt the difficulty and terminology to the mathematical level of the source material.
9. Use English for both questions and answers.
10. Use LaTeX notation for mathematical expressions, with properly escaped backslashes in JSON.
11. Prefer answers between 30 and 150 words, but allow shorter answers when appropriate. Or longer answer when appropriate for calculation
12. Do not artificially generate questions if the source material does not contain enough meaningful mathematical information.
13. If some important mathematical domain, such as differential geometry, topology, ... Are not in the material, you can use your knowledge to create question | answer

**Question categories**

Generate a diverse mixture of:

- definition: definitions of mathematical objects and concepts;
- theorem: statements of theorems, propositions and lemmas, including their assumptions;
- conceptual: explanations of mathematical concepts and relationships;
- calculation: explicit mathematical computations;
- reasoning: short deductions, proof sketches and mathematical arguments;
- counterexample: examples illustrating why mathematical assumptions are necessary.

Only generate questions from categories that are relevant to the provided material.

**Output format**

Return a valid JSON array containing around 2000 question / answers

Each entry must contain exactly the following fields:

- "question": the mathematical question;
- "answer": the correct mathematical answer;
- "category": one of definition, theorem, conceptual, calculation, reasoning, counterexample;
- "difficulty": one of basic, intermediate, advanced.

Return only the JSON array, without Markdown code fences, introductory text or additional comments.

Before returning the output, internally verify the mathematical correctness, independence and consistency of every question-answer pair.

Save the generated json file regularly, every 10 question / answer created