"""Bounded-memory schema constraints on the final JSON channel only."""
import importlib.metadata,json,os,time,copy


PROSE_LIMIT=4096

def bounded_schema(schema):
    schema=copy.deepcopy(schema)
    def visit(value):
        if isinstance(value,dict):
            if value.get('type')=='string' and 'enum' not in value and 'const' not in value:
                value['maxLength']=min(value.get('maxLength',PROSE_LIMIT),PROSE_LIMIT)
            if value.get('type')=='array' and value.get('uniqueItems') and isinstance(value.get('items'),dict) and 'enum' in value['items']:
                count=len(value['items']['enum']);value['maxItems']=min(value.get('maxItems',count),count)
            for child in list(value.values()):visit(child)
        elif isinstance(value,list):
            for child in value:visit(child)
    visit(schema)
    return schema

def prepare_prompt(prompt):
    from prose_quality import prepare_concise_prompt
    return prepare_concise_prompt(prompt,bounded_schema)


def build_processor(client,messages,input_length,target):
    import torch,transformers
    from unittest.mock import patch
    import transformers.tokenization_utils as tokenization_utils
    with patch.object(tokenization_utils,'PreTrainedTokenizerBase',transformers.PreTrainedTokenizerBase,create=True):
        from lmformatenforcer.integrations.transformers import build_token_enforcer_tokenizer_data
    from lmformatenforcer import JsonSchemaParser
    from lmformatenforcer.tokenenforcer import TokenEnforcer
    from qwen_client import write_json
    os.environ['LMFE_MAX_JSON_ARRAY_LENGTH']='8192'
    os.environ['LMFE_STRICT_JSON_FIELD_ORDER']='false'
    os.environ['LMFE_MAX_CONSECUTIVE_WHITESPACES']='32'
    prompt=messages[1]['content'][0]['text']
    if '\nRequired response schema:\n' not in prompt:raise ValueError('Missing explicit response schema')
    schema=json.JSONDecoder().raw_decode(prompt.split('\nRequired response schema:\n',1)[1])[0]
    if not hasattr(client,'_format_tokenizer_data'):
        client._format_tokenizer_data=build_token_enforcer_tokenizer_data(client.processor.tokenizer,use_bitmask=True)
    data=client._format_tokenizer_data
    enforce=TokenEnforcer(data,JsonSchemaParser(schema))
    ending=client.processor.tokenizer.encode('</think>',add_special_tokens=False) if client.thinking else []
    if client.thinking and len(ending)!=1:raise ValueError('Expected one thinking terminator token')
    write_json(target/'format_schema.json',schema)
    settings=dict(library='lm-format-enforcer',version=importlib.metadata.version('lm-format-enforcer'),required_field_order=False,max_array_length_without_schema_limit=8192,max_consecutive_whitespace=32,thinking_channel_constrained=False,final_json_constrained=True,semantic_validators_unchanged=True,max_prose_characters=PROSE_LIMIT,bitmask=True,max_allowed_set_cache=256,live_prefix_states=1,batch_size=1,num_beams=1)
    write_json(target/'format_settings.json',settings)
    started=time.monotonic();last_progress=-64
    shifts=torch.arange(32,dtype=torch.int32)
    class SchemaProcessor(transformers.LogitsProcessor):
        def __call__(self,input_ids,scores):
            nonlocal last_progress
            if input_ids.shape[0]!=1:raise RuntimeError('Single-case decoder requires one beam')
            generated=input_ids[0,input_length:];ids=generated.tolist()
            if client.thinking:
                if ending[0] not in ids:return scores
                end=len(ids)-1-ids[::-1].index(ending[0]);generated=generated[end+1:];ids=ids[end+1:]
            token_list=enforce.get_allowed_tokens(ids)
            bits=token_list.allowed_tokens
            allowed=((bits[:,None]>>shifts)&1).reshape(-1)[:data.vocab_size].bool()
            mask=torch.zeros(scores.shape[-1],dtype=torch.bool,device=scores.device)
            mask[:allowed.numel()]=allowed.to(scores.device)
            if not mask.any():raise RuntimeError('Empty JSON grammar token set')
            scores[0].masked_fill_(~mask,float('-inf'))
            # There is one sampled sequence and no beam search. Old branches are
            # unreachable; pruning changes no allowed token at the live prefix.
            current=tuple(ids)
            enforce.prefix_states={current:enforce.prefix_states[current]}
            if len(enforce.allowed_token_cache)>256:enforce.allowed_token_cache.clear()
            if len(ids)-last_progress>=64:
                # This contains explicit final JSON only, never hidden reasoning.
                preview=client.processor.tokenizer.decode(ids,skip_special_tokens=True)[-1500:]
                write_json(target/'generation_progress.json',dict(final_json_tokens=len(ids),seconds=time.monotonic()-started,explicit_final_json_tail=preview))
                last_progress=len(ids)
            return scores
    return transformers.LogitsProcessorList([SchemaProcessor()])
