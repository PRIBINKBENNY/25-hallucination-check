from halucheck.data import Example, sentence_labels, sentences
from halucheck.detectors import Lexical, content_words


def test_sentences_and_labels():
    a = "Paris is in France. It has 2.1 million people.\nThe Eiffel Tower is 500 m tall."
    sp = sentences(a)
    assert [a[s:e] for s, e in sp] == ["Paris is in France.", "It has 2.1 million people.", "The Eiffel Tower is 500 m tall."]
    ex = Example("1", "QA", "m", "ctx", "q", a, spans=[(a.index("500"), a.index("500") + 5)])
    assert sentence_labels(ex) == [0, 0, 1] and ex.hallucinated


def test_lexical_flags_unsupported_numbers():
    ex = Example("1", "QA", "m", "The tower is 330 metres tall and opened in 1889.", "How tall?", "The tower is 500 metres tall.")
    whole, sents = Lexical().score(ex)
    assert content_words("The tower is 500 metres") == ["tower", "500", "metres"]
    assert 0 < whole < 1 and sents[0] == whole
    ok = Example("2", "QA", "m", ex.context, "How tall?", "It is 330 metres tall.")
    assert Lexical().score(ok)[0] == 0.0


def test_sentence_nli_scores_are_json_serialisable():
    import json

    import numpy as np

    from halucheck.detectors import NLISentence

    class FakeNLI:
        def chunks(self, ctx):
            return [ctx[:10], ctx[10:]]

        def entail_prob(self, prem, hyp):
            return np.linspace(0, 1, len(prem), dtype=np.float32)

    ex = Example("1", "QA", "m", "Paris is the capital of France.", "q", "Paris is in France. It is big.")
    s, ss = NLISentence(FakeNLI()).score(ex)
    json.dumps({"s": s, "ss": ss})
    assert len(ss) == 2 and s == max(ss)
