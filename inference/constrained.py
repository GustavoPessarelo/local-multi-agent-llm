"""Request-local JSON grammar over cached tokenizer data; no tool execution."""
from functools import lru_cache

from lmformatenforcer import JsonSchemaParser, TokenEnforcer
from lmformatenforcer.characterlevelparser import CharacterLevelParserConfig
from lmformatenforcer.integrations.transformers import build_token_enforcer_tokenizer_data


@lru_cache(maxsize=8)
def tokenizer_data(tokenizer):
    return build_token_enforcer_tokenizer_data(tokenizer)


class SchemaConstraint:
    def __init__(self, tokenizer, schema):
        parser = JsonSchemaParser(schema, config=CharacterLevelParserConfig(
            max_consecutive_whitespaces=1, force_json_field_order=True))
        self.enforcer = TokenEnforcer(tokenizer_data(tokenizer), parser)
        self.enforcer.root_parser.config.max_consecutive_whitespaces = 1
        self.enforcer.root_parser.config.force_json_field_order = True
        # The enforcer treats its first sequence as the already-consumed prompt.
        # Keep a fixed sentinel separate from generation/KV prompt token counts.
        self.sentinel = tokenizer.bos_token_id or tokenizer.eos_token_id

    def allowed(self, generated):
        tokens = self.enforcer.get_allowed_tokens([self.sentinel, *generated]).allowed_tokens
        if not tokens:
            raise ValueError('Structured decoding has no valid continuation.')
        return tokens
