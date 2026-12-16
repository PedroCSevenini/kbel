# Coreference resolution

A resolver turns a text into the same text with its coreferences made
explicit. They are plugins like the rest, so researchers can try different
approaches.

| Name | Approach | Extra |
|------|----------|-------|
| `fastcoref` | [F-COREF](https://github.com/shon-otmazgin/fastcoref) (*F-COREF: Fast, Accurate and Easy to Use Coreference Resolution*, AACL 2022); `model_name='lingmess'` selects the more accurate LingMess | `coreference` |
| `spacy` | [spaCy](https://spacy.io/api/coref)'s experimental coreference component (`spacy-experimental`) with the pretrained transformer pipeline `en_coreference_web_trf`; English | none: it runs in its own environment, created on first use |
| `maverick` | [Maverick](https://github.com/SapienzaNLP/maverick-coref) (ACL 2024), a compact neural model; English; CC BY-NC 4.0 (non-commercial) | none: it runs in its own environment, created on first use |

```python
from kbel import CoreferenceResolver

resolver = CoreferenceResolver('fastcoref', replace='pronouns', representative='first')
resolver.resolve(text)                    # str → str
resolver.clusters(text)                   # the clusters, as character spans
list(resolver.iter_resolve(texts))        # many texts, lazily
await resolver.aresolve(text)
kbel.coreference = resolver
```

**`spacy`.** spaCy has no coreference in its core: the component
(`CoreferenceResolver` plus `SpanResolver`) lives in the `spacy-experimental`
package, and its English model `en_coreference_web_trf` is not on PyPI (it
is a wheel in the `spacy-experimental` releases). Both need spaCy 3.7 or
older, which does not install on recent Pythons, so, like ReLiK, the
resolver runs in its own Python 3.10 / 3.11 interpreter: `~/.kbel/spacy-coref-venv`,
created on first use (about 1 GB; needs a Python 3.10 or 3.11 on the system),
or the one given by `python=` or `KBEL_SPACY_COREF_PYTHON`.

```python
CoreferenceResolver('spacy')                              # first use creates the environment
CoreferenceResolver('spacy', python='/path/to/python')    # an interpreter that has the model
```

Options: `model`, `python`, `prefix` (key prefix of the cluster span groups in
`doc.spans`), `gpu`, `auto_install`, `request_timeout`, `worker` (a shared
`SpacyCorefWorker`) and the substitution options below.

**`maverick`.** [Maverick](https://github.com/SapienzaNLP/maverick-coref)
(*Maverick: Efficient and Accurate Coreference Resolution Defying Recent
Trends*, ACL 2024) is a compact neural model. `maverick-coref` pins old
versions of protobuf, nltk and sentencepiece, so it also runs in its own
Python 3.10 / 3.11 interpreter: `~/.kbel/maverick-venv`, created on first use
(about 2 GB, plus the checkpoint from the Hugging Face Hub), or the one given
by `python=` or `KBEL_MAVERICK_PYTHON`. Its code and checkpoints are CC BY-NC
4.0 (non-commercial).

```python
CoreferenceResolver('maverick')                                   # OntoNotes model (news)
CoreferenceResolver('maverick', model='sapienzanlp/maverick-mes-preco')      # general text
CoreferenceResolver('maverick', model='sapienzanlp/maverick-mes-litbank')    # literary text
```

Options: `model` (a Hugging Face id or a checkpoint path), `python`, `device`
(`auto`: CUDA if available, else CPU), `auto_install`, `request_timeout`,
`worker` (a shared `MaverickWorker`) and the substitution options below. The
checkpoints are pickles of OmegaConf objects, which recent torch refuses to
load by default; the worker allows exactly those classes, nothing more. On a
CPU the model is cast to float32 (it is shipped partly in half precision).

The substitution is shared by all resolvers that return clusters:

| Option | Default | |
|--------|---------|---|
| `replace` | `'pronouns'` | `'pronouns'` replaces third-person pronouns (*She* → *Marie Curie*, *her* → *Marie Curie's*); `'all'` also replaces nominal mentions (*the physicist* → *Marie Curie*). |
| `representative` | `'first'` | The mention that names a cluster: its first or its `'longest'` nominal mention. |
| `max_words` | `8` | Longer mentions, and mentions with a relative clause (*the company that employed him*), never name a cluster. |
| `batch_size` | `8` | Texts per call of `iter_resolve`. |

`fastcoref` adds `model_name` (`'fcoref'` or `'lingmess'`), `model_path`,
`device`, `max_tokens_in_batch` and `language`. It runs in the main
interpreter; KBEL adapts it to transformers 5.

Pronouns before the name of their cluster, and first and second person
pronouns, are left alone. The model sometimes leaves out the first mention
of an entity (a name at the very start of a text), in which case its
pronouns stay unresolved.

A new approach only has to return the clusters:

```python
class MyCoref(CoreferenceResolver, strategy_name='my-coref'):
    def __init__(self, strategy_name, **kwargs):
        super().__init__(**kwargs)

    def _clusters(self, texts):                 # one list of clusters per text
        return [[[(0, 11), (32, 35)]] for _ in texts]    # spans of the mentions of one entity
```

or override `_resolve_batch(texts)` to return the rewritten texts directly
(for instance, ask an LLM to rewrite them).
