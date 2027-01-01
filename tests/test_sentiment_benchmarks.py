import re
from types import SimpleNamespace

import pytest

torch = pytest.importorskip('torch')
datasets = pytest.importorskip('datasets')
pytest.importorskip('seqeval')

from fingpt.FinGPT_Benchmark import utils
from fingpt.FinGPT_Benchmark.benchmarks import fiqa, fpb, nwgi, tfns


class Tokenizer:
    eos_token_id = 0

    def __init__(self, replies):
        self.replies, self.contexts = replies, []

    def __call__(self, contexts, **kwargs):
        start = len(self.contexts)
        self.contexts += contexts
        return {'input_ids': torch.arange(start, len(self.contexts)).unsqueeze(1)}

    def decode(self, ids, **kwargs):
        context = self.contexts[ids.item()]
        text = context.split('Input: ')[1].split('\n')[0]
        return context + self.replies[text]


@pytest.fixture
def run(monkeypatch, tmp_path):
    def run(test, dataset, replies):
        monkeypatch.setitem(test.__globals__, 'load_from_disk', lambda path: datasets.DatasetDict(dataset))
        monkeypatch.setattr(torch.Tensor, 'cuda', lambda self: self)
        monkeypatch.chdir(tmp_path)
        model = SimpleNamespace(device='cpu', generate=lambda input_ids, **kwargs: input_ids)
        args = SimpleNamespace(batch_size=4, max_length=16)
        return test(args, model, Tokenizer(replies))
    return run


@pytest.mark.parametrize('reply, label', [
    (' Positive', 'positive'), ('NEGATIVE', 'negative'), ('The sentiment is neutral.', 'neutral'),
    ('', 'no answer'), ('1', 'no answer'), ('I cannot tell', 'no answer'),
])
def test_label_of_a_reply(reply, label):
    assert utils.change_target(reply) == label


def rows(column, label, **extra):
    return datasets.Dataset.from_dict(
        {column: [f'text {i}' for i in range(20)], **{k: [v] * 20 for k, v in {**label, **extra}.items()}})


@pytest.mark.parametrize('test, dataset', [
    (tfns.test_tfns, {'validation': rows('text', {'label': 2})}),
    (nwgi.test_nwgi, {'test': rows('news', {'label': 'neutral'})}),
    (fpb.test_fpb, {'train': rows('sentence', {'label': 1})}),
    (fiqa.test_fiqa, {k: rows('sentence', {'sentiment_score': 0.0}, format='post')
                      for k in ('train', 'validation', 'test')}),
])
def test_blank_replies_to_neutral_rows_are_wrong(run, capsys, test, dataset):
    result = run(test, dataset, {f'text {i}': '' for i in range(20)})
    out = capsys.readouterr().out
    assert set(result['new_out']) == {'no answer'}
    assert 'Acc: 0.0. F1 macro: 0.0. F1 micro: 0.0. F1 weighted (BloombergGPT): 0.0. ' in out
    assert f'{len(result)} of {len(result)} replies named no sentiment' in out


def scores(out):
    line = next(line for line in out.splitlines() if line.startswith('Acc: '))
    return [float(x) for x in re.findall(r': ([\d.]+)\. ', line)]


def test_scores_of_mixed_replies(run, capsys):
    dataset = {'validation': datasets.Dataset.from_dict({'text': list('abcd'), 'label': [1, 0, 2, 2]})}
    run(tfns.test_tfns, dataset, {'a': ' positive', 'b': ' negative', 'c': 'Neutral', 'd': ''})
    out = capsys.readouterr().out
    assert scores(out) == pytest.approx([3/4, 8/9, 6/7, 5/6])  # accuracy, then macro, micro and weighted F1
    assert '1 of 4 replies named no sentiment' in out

    run(tfns.test_tfns, dataset, {'a': ' positive', 'b': ' negative', 'c': 'Neutral', 'd': ' positive'})
    out = capsys.readouterr().out
    assert scores(out) == pytest.approx([3/4, 7/9, 3/4, 3/4])
    assert 'named no sentiment' not in out


@pytest.mark.parametrize('test, dataset', [
    (fpb.test_fpb_mlt, {'train': rows('sentence', {'label': 2})}),
    (fiqa.test_fiqa_mlt, {k: rows('sentence', {'sentiment_score': 0.5}, format='post')
                          for k in ('train', 'validation', 'test')}),
])
@pytest.mark.parametrize('reply, vote, acc', [('', 'no answer', '0.0'), (' positive', 'positive', '1.0'),
                                              (' neutral', 'neutral', '0.0')])
def test_vote_over_prompts(run, capsys, test, dataset, reply, vote, acc):
    result = run(test, dataset, {f'text {i}': reply for i in range(20)})
    assert set(result['new_out']) == {vote}
    assert capsys.readouterr().out.count(f'Acc: {acc}.') == len(fpb.templates) + 1
