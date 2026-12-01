"""Model adapters: same v2 request/validator protocol, native image processors."""
import copy,json,os,time,re
from pathlib import Path
from PIL import Image
from qwen_client import QwenClient,write_json
from session_state import file_sha256

def normalize_final(text):
    """Remove only an enclosing Markdown fence; never repair JSON content."""
    match=re.fullmatch(r"\s*```(?:json)?[ \t]*\n(.*?)\n```\s*",text,re.DOTALL)
    return (match.group(1).strip(),True) if match else (text,False)

class ObservationLoopError(RuntimeError):
    pass

class ComparisonClient(QwenClient):
    def __init__(self,spec,device="cuda:0"):
        import torch,transformers
        from unittest.mock import patch
        import transformers.modeling_utils as modeling
        self.spec=spec;self.family=spec['family'];path=Path(spec['path'])
        self.config=transformers.AutoConfig.from_pretrained(path,local_files_only=True)
        self.processor=transformers.AutoProcessor.from_pretrained(path,local_files_only=True)
        architecture=self.config.architectures[0]
        self.thinking=spec['name'] in ['qwen38','qwen32_thinking']
        self.template_options=dict(enable_thinking=True,reasoning_effort='medium',preserve_thinking=False) if spec['name']=='qwen38' else {}
        from reproducibility import GREEDY_SETTINGS, configure_determinism
        deterministic_settings=configure_determinism()
        self.generation_settings=dict(GREEDY_SETTINGS)
        self.max_new_tokens=16384
        original=modeling.safe_open
        def pread(*a,**k):return original(*a,**(k|dict(backend='pread')))
        os.environ['HF_DEACTIVATE_ASYNC_LOAD']='1'
        print('Loading',spec['name'],architecture,flush=True)
        with patch.object(modeling,'safe_open',side_effect=pread):
            self.model=getattr(transformers,architecture).from_pretrained(path,dtype=torch.bfloat16,device_map={'':device},attn_implementation='sdpa',local_files_only=True).eval()
        self.device=self.model.device
        self.provenance=dict(model=spec['repo'],revision=spec['revision'],architecture=architecture,seed=42,max_new_tokens=self.max_new_tokens,
            generation_settings=self.generation_settings,template_options=self.template_options,
            physical_gpu=os.environ['CUDA_VISIBLE_DEVICES'],logical_device=device,torch=torch.__version__,transformers=transformers.__version__,
            reproducibility=deterministic_settings,config_sha256=file_sha256(path/'config.json'),native_processor=True,schema_constrained_final_json=True,quantization=getattr(self.config,'quantization_config',None))

    def ask(self,prompt,image_paths,folder,validator,max_new_tokens=None):
        if not getattr(self,'messages',None):raise RuntimeError('Conversation not initialized')
        from json_constraints import prepare_prompt
        from prose_quality import audit_response_text
        from canonical_context import canonical_prompt, public_image_references
        original_prompt=prompt
        prompt=prepare_prompt(canonical_prompt(prompt,image_paths))
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
        write_json(folder/'model.json',self.provenance);(folder/'prompt_original_audit.txt').write_text(original_prompt)
        content=[dict(type='text',text=prompt)];refs=[]
        factor=(self.processor.image_processor.patch_size*self.processor.image_processor.merge_size) if self.family=='qwen' else 1
        for i,path in enumerate(image_paths):
            path=Path(path).resolve()
            with Image.open(path) as src:im=src.convert('RGB')
            w,h=im.size;padded=Image.new('RGB',(w+(-w)%factor,h+(-h)%factor),'#10151c');padded.paste(im,(0,0))
            dest=folder/f'image_{i+1:02d}.png';padded.save(dest)
            assert padded.crop((0,0,w,h)).tobytes()==im.tobytes()
            refs.append(dict(source_path=str(path),source_sha256=file_sha256(path),transmitted_path=str(dest),transmitted_sha256=file_sha256(dest),source_size=[w,h],transmitted_size=list(padded.size),original_pixels_preserved=True))
            content.extend([dict(type='text',text=f'Image: image_{i+1:02d}'),dict(type='image',image=str(dest))])
        write_json(folder/'image_manifest.json',refs)
        content[0]['text']+='\nCurrent image references:\n'+json.dumps(public_image_references(refs),sort_keys=True,separators=(',',':'))
        (folder/'prompt.txt').write_text(content[0]['text'])
        messages=[copy.deepcopy(self.messages[0]),dict(role='user',content=content)]
        for attempt in range(2):
            target=folder/f'attempt_{attempt:02d}';target.mkdir();write_json(target/'messages.json',messages)
            final=''
            try:
                final=self._generate(messages,target,max_new_tokens or self.max_new_tokens)
                if not final:raise ValueError('Incomplete final response')
                final,fence_removed=normalize_final(final)
                write_json(target/'normalization.json',dict(enclosing_markdown_fence_removed=fence_removed,json_content_repaired=False))
                write_json(target/'prose_audit.json',audit_response_text(final))
                result=validator(final)
            except ValueError as exc:
                write_json(target/'validation.json',dict(valid=False,error=str(exc)))
                if attempt==1:raise RuntimeError(f'Model response failed validation: {target}') from exc
                messages.extend([dict(role='assistant',content=final),dict(role='user',content=f'Validation error: {exc}. Return a complete corrected JSON instance only. Keep the same task, images, target and baseline; do not invent evidence.')]);continue
            write_json(target/'validation.json',dict(valid=True));write_json(folder/'response.json',result)
            if 'seed_preparation' in folder.parts and result.get('next_action',{}).get('name') in ['view','view_bulk']:
                action=result['next_action'];parts=folder.parts;idx=parts.index('seed_preparation');phase=parts[idx+1]
                key=json.dumps(dict(phase=phase,name=action['name'],arguments=action['arguments']),sort_keys=True)
                counts=getattr(self,'_seed_observation_counts',{});counts[key]=counts.get(key,0)+1;self._seed_observation_counts=counts
                if counts[key]>=3:raise ObservationLoopError('Third identical raw-CT observation request within the same stage; use original NN fallback')
            self.messages=messages+[dict(role='assistant',content=final)];self.history.extend(copy.deepcopy(self.messages[1:]));write_json(folder/'conversation.json',self.messages)
            return result

    def _generate(self,messages,target,max_new_tokens):
        if self.family=='qwen':
            # Original v2 Qwen transport and image-token audit, without changing pixels.
            original=self.generation_settings
            self.generation_settings=dict(original)
            try:
                from unittest.mock import patch
                from json_constraints import build_processor
                generate=self.model.generate
                def constrained_generate(*args,**kwargs):
                    prefix=build_processor(self,messages,kwargs['input_ids'].shape[-1],target)
                    return generate(*args,**kwargs,logits_processor=prefix)
                with patch.object(self.model,'generate',new=constrained_generate):
                    return super()._generate(messages,target,max_new_tokens)
            finally:self.generation_settings=original
        import torch
        images=[]
        for m in messages:
            if isinstance(m['content'],list):
                for block in m['content']:
                    if block['type']=='image':
                        with Image.open(block['image']) as s:images.append(s.convert('RGB'))
        text=self.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,**self.template_options)
        kwargs=dict(images_kwargs={'do_pan_and_scan':False}) if self.family=='medgemma' else {}
        inputs=self.processor(text=[text],images=images,return_tensors='pt',**kwargs)
        length=inputs['input_ids'].shape[-1]
        limit=getattr(self.config.text_config,'max_position_embeddings',None)
        if limit and length+max_new_tokens>limit:raise RuntimeError('Context limit; no images were dropped')
        audit=dict(image_count=len(images),source_sizes=[list(i.size) for i in images],input_tokens=length,native_processor=True,
            tensor_shapes={k:list(v.shape) for k,v in inputs.items() if hasattr(v,'shape')},max_new_tokens=max_new_tokens)
        token=getattr(self.config,'image_token_index',getattr(self.config,'image_token_id',None))
        if token is not None:
            audit['image_tokens']=int((inputs['input_ids']==token).sum())
            if not audit['image_tokens']:raise RuntimeError('No image tokens encoded')
        write_json(target/'input_audit.json',audit)
        from reproducibility import input_fingerprint
        write_json(target/'repro_input_audit.json',input_fingerprint(text,inputs,messages))
        inputs=inputs.to(self.device,dtype=torch.bfloat16);torch.manual_seed(42)
        start=time.monotonic()
        from json_constraints import build_processor
        prefix=build_processor(self,messages,length,target)
        with torch.inference_mode():out=self.model.generate(**inputs,max_new_tokens=max_new_tokens,use_cache=True,logits_processor=prefix,**self.generation_settings)
        ids=out[0,length:].cpu().tolist()
        # Only explicit final responses are used in analysis; hidden reasoning is not extracted.
        final=self.processor.decode(ids,skip_special_tokens=True).strip()
        if '<unused95>' in final:final=final.split('<unused95>',1)[1].strip()
        if '<unused94>' in final:raise ValueError('Incomplete final channel')
        if '</think>' in final:final=final.split('</think>',1)[1].strip()
        elif '<think>' in final:raise ValueError('Incomplete final channel')
        (target/'response.raw.txt').write_text(final);write_json(target/'generation.json',dict(seconds=time.monotonic()-start,output_tokens=len(ids)))
        if len(ids)>=max_new_tokens:raise ValueError('Output token limit reached')
        return final
