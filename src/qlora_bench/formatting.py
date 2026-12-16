from pathlib import Path

TEMPLATE = Path(__file__).resolve().parents[2] / 'configs' / 'prompt_template.txt'

def format_example(example, template=None):
    instruction = str(example.get('instruction') or '').strip()
    response = str(example.get('response') or '').strip()
    context = str(example.get('context') or '').strip()
    if not instruction or not response:
        raise ValueError('Dolly example must contain non-empty instruction and response')
    template = template or TEMPLATE.read_text()
    context_section = f'\n### Context:\n{context}\n\n' if context else '\n'
    prompt = template.format(instruction=instruction, context_section=context_section)
    return prompt, response

def tokenize_example(example, tokenizer, max_length=512):
    prompt, response = format_example(example)
    p = tokenizer(prompt, add_special_tokens=True, truncation=False)['input_ids']
    r = tokenizer(response + tokenizer.eos_token, add_special_tokens=False, truncation=False)['input_ids']
    # Preserve the response boundary even when an instruction is unusually long.
    p = p[:max(0, max_length - 1)]
    r = r[:max(0, max_length - len(p))]
    input_ids = p + r
    labels = [-100] * len(p) + r
    if len(labels) < len(input_ids):
        labels.extend([-100] * (len(input_ids) - len(labels)))
    return {'input_ids': input_ids, 'attention_mask': [1] * len(input_ids), 'labels': labels,
            'truncated': len(p) + len(r) > max_length, 'response_tokens_retained': sum(v != -100 for v in labels)}
