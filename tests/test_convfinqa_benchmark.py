from types import SimpleNamespace
from unittest.mock import Mock

import pytest


def test_convfinqa_scores_a_single_batch(monkeypatch, tmp_path, capsys):
    torch = pytest.importorskip('torch')
    datasets = pytest.importorskip('datasets')
    pytest.importorskip('seqeval')
    from fingpt.FinGPT_Benchmark.benchmarks import convfinqa

    split = datasets.Dataset.from_dict({
        'instruction': ['Calculate'] * 4,
        'input': ['Answer: 100'] * 4,
        'output': ['-4.0', '3.0', '0.0', '25.14'],
    })
    monkeypatch.setattr(convfinqa, 'load_from_disk', lambda path: {'test': split})
    monkeypatch.chdir(tmp_path)
    tokenizer = Mock(eos_token_id=0)
    tokenizer.return_value = {'input_ids': torch.tensor([[10, 11]] * 4)}
    answers = ['4.0', '3', '', '25.14']
    tokenizer.decode.side_effect = lambda tokens, **kwargs: answers[tokens.item()]
    model = Mock(device='cpu')
    model.generate.return_value = torch.tensor([[10, 11, index] for index in range(4)])
    args = SimpleNamespace(instruct_template='default', max_length=16, batch_size=4)

    results = convfinqa.test_convfinqa(args, model, tokenizer)

    assert results['out_text'].tolist() == answers
    assert results['label'].iloc[0] == -4.0
    assert results['pred'].isna().tolist() == [False, False, True, False]
    assert 'Accuracy: 0.5' in capsys.readouterr().out
