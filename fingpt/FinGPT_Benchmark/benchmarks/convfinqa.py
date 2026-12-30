import re
from functools import partial
from pathlib import Path

import torch
from datasets import load_from_disk
from torch.utils.data import DataLoader
from tqdm import tqdm

from fingpt.FinGPT_Benchmark.utils import test_mapping


def cvt_text_to_pred(text):
    match = re.search(r'[+-]?(?:\d+(?:,\d{3})*(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?', text or '')
    return float(match.group().replace(',', '')) if match else float('nan')


def map_output(feature):

    label = cvt_text_to_pred(feature['output'])
    pred = cvt_text_to_pred(feature['out_text'])

    return {'label': label, 'pred': pred}


def test_convfinqa(args, model, tokenizer):
    dataset = load_from_disk(Path(__file__).parent.parent / 'data/fingpt-convfinqa')['test']
    dataset = dataset.map(partial(test_mapping, args), load_from_cache_file=False)
    
    def collate_fn(batch):
        inputs = tokenizer(
            [f["prompt"] for f in batch], return_tensors='pt',
            padding=True, max_length=args.max_length,
            return_token_type_ids=False
        )
        return inputs
    
    dataloader = DataLoader(dataset, batch_size=args.batch_size, collate_fn=collate_fn, shuffle=False)
    
    out_text_list = []
    log_interval = max(1, len(dataloader) // 5)

    for idx, inputs in enumerate(tqdm(dataloader)):
        inputs = {key: value.to(model.device) for key, value in inputs.items()}
        res = model.generate(**inputs, max_length=args.max_length, eos_token_id=tokenizer.eos_token_id)
        prompt_length = inputs['input_ids'].shape[1]
        res_sentences = [tokenizer.decode(row[prompt_length:], skip_special_tokens=True) for row in res]
        if (idx + 1) % log_interval == 0:
            tqdm.write(f'{idx}: {res_sentences[0]}')
        out_text_list.extend(res_sentences)
        torch.cuda.empty_cache()
    
    dataset = dataset.add_column("out_text", out_text_list)
    dataset = dataset.map(map_output, load_from_cache_file=False)
    dataset = dataset.to_pandas()
    
    print(dataset)
    dataset.to_csv('tmp.csv')
    
    print('Accuracy:', (dataset['label'] == dataset['pred']).mean())

    return dataset