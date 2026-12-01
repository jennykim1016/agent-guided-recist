"""Separate model-visible context from run-specific filesystem/audit metadata."""
import json
import re
from pathlib import Path

SCHEMA_MARKER = '\nRequired response schema:\n'
CONTEXT_MARKER = 'Image context and metadata:\n'
OPERATIONAL = {'created_at','updated_at','started_at','finished_at','applied_at','accepted_at',
               'timestamp','seconds','wall_seconds','queue_seconds','elapsed_seconds',
               'pid','process_id','physical_gpu','logical_device','run_id','experiment_id'}
PATH_KEYS = {'path','folder','file','filename','ct','qwen_model','nninteractive_model'}
ABSOLUTE = re.compile(r'/(?:workspace|home|Users|private|tmp|var|opt|mnt)/[^\s\"\'<>\[\]{},;:)]+')


def image_aliases(paths):
    aliases = {}
    for index, path in enumerate(paths, 1):
        aliases[str(path)] = f'image_{index:02d}'
        aliases[str(Path(path).resolve())] = f'image_{index:02d}'
    return aliases


def clean_text(text, aliases):
    for actual, label in sorted(aliases.items(), key=lambda x: -len(x[0])):
        text = text.replace(actual, label)
    return ABSOLUTE.sub('<asset>', text)


def canonical_context(value, aliases):
    if isinstance(value, dict):
        result = {}
        for key in sorted(value):
            item = value[key]
            lower = key.lower()
            if lower in OPERATIONAL or 'sha256' in lower or lower.endswith('_hash'):
                continue
            is_path = lower in PATH_KEYS or lower.endswith(('_path','_dir','_directory'))
            if is_path:
                if isinstance(item, str) and item in aliases:
                    result[key] = aliases[item]
                continue
            result[key] = canonical_context(item, aliases)
        return result
    if isinstance(value, (list, tuple)):
        return [canonical_context(x, aliases) for x in value]
    if isinstance(value, str):
        if value in aliases:
            return aliases[value]
        if value.startswith('/'):
            return '<asset>'
        return clean_text(value, aliases)
    return value


def canonical_prompt(prompt, paths):
    aliases = image_aliases(paths)
    head, tail = prompt.split(SCHEMA_MARKER, 1)
    schema, schema_end = json.JSONDecoder().raw_decode(tail)
    if CONTEXT_MARKER in head:
        lead, context_tail = head.split(CONTEXT_MARKER, 1)
        context, context_end = json.JSONDecoder().raw_decode(context_tail)
        head = (clean_text(lead, aliases) + CONTEXT_MARKER +
                json.dumps(canonical_context(context, aliases), sort_keys=True, separators=(',', ':')) +
                clean_text(context_tail[context_end:], aliases))
    else:
        head = clean_text(head, aliases)
    suffix = tail[schema_end:].split('\nCurrent image references:\n', 1)[0]
    return head + SCHEMA_MARKER + json.dumps(schema, sort_keys=True, separators=(',', ':')) + clean_text(suffix, aliases)


def public_image_references(refs):
    return [dict(image_id=f'image_{i:02d}', source_size=r['source_size'],
                 transmitted_size=r['transmitted_size']) for i, r in enumerate(refs, 1)]
