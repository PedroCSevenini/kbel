# Using LLMs

The `llm` disambiguator, extractor and constructors take any LangChain chat model:

```python
from langchain_openai import ChatOpenAI

model = ChatOpenAI(model='gpt-4o-mini', temperature=0)
kbel = KBEL('wikidata-vdb',
            disambiguator=Disambiguator('llm', model=model),
            extractor=TripleExtractor('llm', model=model))
```

Or build one from settings (`model_provider`: `openai`, `ollama` or `ibm`):

```python
import os

Disambiguator('llm', model_name='openai/gpt-4o-mini', model_provider='openai',
              model_endpoint='https://openrouter.ai/api/v1',
              model_apikey=os.environ['OPENROUTER_API_KEY'])

TripleExtractor('llm', model_name='llama3.1', model_provider='ollama',
                model_endpoint='http://localhost:11434')
```
