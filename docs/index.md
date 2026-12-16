# KBEL

A framework for **knowledge graph construction from text**: coreference resolution, triple
extraction, entity linking and disambiguation, together as a pipeline or each on its own.

![KBEL turns text into KIF statements](assets/kbel.svg)

```python
from kbel import KBEL

kbel = KBEL('wikidata', disambiguator='sim', extractor='mrebel')
for statement in kbel.construct('Alan Turing was born on 23 June 1912 in London.'):
    print(statement)
```

## Guides

- [Overview](guides/overview.md)
- [Pipeline](guides/pipeline.md)
- [Complete solutions](guides/constructors.md)
- [Knowledge bases](guides/knowledge_bases.md)
- [Disambiguators](guides/disambiguators.md)
- [Coreference resolution](guides/coreference.md)
- [Triple extraction](guides/extractors.md)
- [Using LLMs](guides/llms.md)
- [Data model](guides/data_model.md)
- [Extending KBEL](guides/extending.md)
- [Evaluation](guides/evaluation.md)
- [Development](guides/development.md)

## API Reference

- [KBEL](api/kbel.md)
- [Data model](api/data_model.md)
- [Constructors](api/constructors.md)
- [Triple extractors](api/extractors.md)
- [Disambiguators](api/disambiguators.md)
- [Coreference resolvers](api/coreference.md)
