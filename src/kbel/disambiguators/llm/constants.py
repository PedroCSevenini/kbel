# Copyright 2026 LApIC
# SPDX-License-Identifier: Apache-2.0

EL_DEFAULT_PROMPT = """\
You are a precise entity-linking assistant.
Your task is to select the ID of the candidate that unambiguously matches the target term in the sentence, ensuring factual accuracy and semantic coherence.
The input may include a Context: the paragraph the sentence comes from. Use it to resolve pronouns, abbreviations and ambiguous names in the sentence.

Rules:

1. Strict Matching: Only return a candidate ID if the sentence (and its context, when given) explicitly aligns with the candidate's description.

2. Always Answer: You MUST always select at least one candidate. Never return an empty answer. If the context is limited, choose the candidate whose label and description are the closest semantic match to the term.

3. Output Format:

- if there’s a match, your response should be a list of comma separated IDs, e.g. `C2` or `C2, C3, C5`

-  Do not include any extra explanations."""

EL_DEFAULT_EXAMPLES = """\
Input:
    Sentence: "The Eiffel Tower is located in Paris"
    Term: "Paris"

    Candidates:
        ID: C1
        Term: Paris
        Description: capital city and largest city of France

        ID: C2
        Term: Paris Saint-Germain FC
        Description: association football club in Paris, France

        ID: C3
        Term: Paris
        Description: genus of plants

Output: C1

Input:
    Sentence: "Where was James Brown born?"
    Term: "James Brown"

    Candidates:
        ID: C1
        Term: James Brown
        Description: American musician (1933–2006)

        ID: C2
        Term: James H. Brown
        Description: American biologist and academic

        ID: C3
        Term: James Brown
        Description: American-born painter active in Paris and Oaxaca (Mexico) (1951-2020)

        ID: C4
        Term: Joao
        Description: researcher

Output: C1, C2, C3

Input:
    Sentence: "It was first released in 1991."
    Context: "Python was created by Guido van Rossum. It was first released in 1991."
    Term: "It"

    Candidates:
        ID: C1
        Term: Python
        Description: general-purpose programming language

        ID: C2
        Term: Python
        Description: genus of reptiles

Output: C1

Input:
    Sentence: "Marie Curie was born in Warsaw"
    Term: "was born in"

    Candidates:
        ID: C1
        Term: place of birth
        Description: most specific known birth location of a person

        ID: C2
        Term: date of birth
        Description: date on which the subject was born

Output: C1"""


#: Rule 2 when the LLM may answer that no candidate matches (``allow_none=True``).
EL_NO_GUESSING_RULE = """\
2. No Guessing: Do not infer or assume missing information. If no candidate matches the meaning of the term in the sentence, answer NONE."""

#: Example of an answer with no match, added with ``allow_none=True``.
EL_NONE_EXAMPLE = """

Input:
    Sentence: "The lion hunts mostly at night."
    Term: "night"

    Candidates:
        ID: C1
        Term: Night
        Description: 2019 film directed by Jim Cummings

        ID: C2
        Term: Night
        Description: Swedish rock band

Output: NONE"""


def no_guessing_prompt(prompt: str = EL_DEFAULT_PROMPT) -> str:
    """The prompt with rule 2 replaced by "No Guessing" and NONE as an answer."""
    start = prompt.index('2. Always Answer')
    end = prompt.index('3. Output Format')
    prompt = prompt[:start] + EL_NO_GUESSING_RULE + '\n\n' + prompt[end:]
    return prompt.replace('-  Do not include any extra explanations.',
                          '- if there is no clear match answer NONE. Do not include any extra explanations.')
