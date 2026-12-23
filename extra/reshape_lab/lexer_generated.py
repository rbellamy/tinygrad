"""Generated from rules.ebnf by grammar.py. Each row gives the token, pattern and skip flag."""
from grammar import Lexer

lex = Lexer((
    ("NAME", "[A-Za-z_][A-Za-z0-9_]*", False),
    ("NAT", "[0-9]+", False),
    ("WHITESPACE", "[\\s]+", True),
    ("COMMENT", "(?:\\#)[^\\r\\n]*", True),
    ("literal", "movement_cleanup|single_consumer|left_to_right|operation|preserves|requires|derives|orient|empty|valid|when|and|law|\\->|<=|==|if|in|\\(|\\)|,|\\.|:|=|\\{|\\}", False),
))
