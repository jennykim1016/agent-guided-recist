"""Process-local compatibility for boolean const in lm-format-enforcer 0.11.3."""


def install_boolean_const_compat():
    import lmformatenforcer.jsonschemaparser as parser
    if getattr(parser.get_parser, '_boolean_const_compat', False):
        return
    original = parser.get_parser

    def get_parser(parsing_state, value_schema):
        extras = getattr(value_schema, 'extras', None)
        if (extras and 'const' in extras and type(extras['const']) is bool
                and not value_schema.anyOf and not value_schema.allOf):
            return parser.StringParsingState(
                parsing_state, ['true' if extras['const'] else 'false'],
                require_opening_quote=False, require_closing_quote=False)
        return original(parsing_state, value_schema)

    get_parser._boolean_const_compat = True
    parser.get_parser = get_parser
