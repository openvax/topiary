"""String parser for the DSL.

Grammar (lowest precedence first)::

    top      := or_expr
    or_expr  := and_expr ('|' and_expr)*
    and_expr := cmp_expr ('&' cmp_expr)*
    cmp_expr := arith (CMP arith)?
    arith    := term (('+'|'-') term)*
    term     := power (('*'|'/') power)*
    power    := unary ('**' power)?
    unary    := ('-' | '~') unary | postfix
    postfix  := atom ('.' IDENT call? | '[' BRACKET_ARG (',' BRACKET_ARG)? ']')*
    BRACKET_ARG := STRING | IDENT | raw version token run
    atom     := NUMBER | '(' top ')' | abs(expr) | agg(expr,...)
              | count(STR) | column(IDENT | STRING) | len
              | IDENT ('[' BRACKET_ARG ']')? (':' | '.') kind_ref
              | IDENT '-' numeric_version ':' kind_ref
              | CONTEXT '.' scoped_atom | kind_ref | IDENT
"""

from __future__ import annotations

import ast
import operator
import re
from difflib import get_close_matches

import numpy as np

from .nodes import (
    AlleleMetadata,
    BinOp,
    BoolOp,
    Column,
    Comparison,
    Const,
    Count,
    DSLNode,
    KindAccessor,
    Len,
    PeptideProperty,
    mhc_class,
    mhc_gene,
    mhc_species,
    peptide_view,
    _CONTEXT_KEYWORDS,
    _FIELD_ALIASES,
    KIND_ALIASES,
    _combine_bool,
    resolve_kind,
    resolve_qualified_kind,
    geomean,
    inv_rank,
    inv_rank_geomean,
    inv_rank_mean,
    maximum,
    mean,
    median,
    minimum,
    odds,
    where,
)
from ..properties import resolve_property
from .population import ordinal_rank

_AGGREGATION_FUNCS = {
    "mean": mean,
    "geomean": geomean,
    "minimum": minimum,
    "maximum": maximum,
    "median": median,
    "ordinal_rank": ordinal_rank,
}

_ALLELE_METADATA_KEYWORDS = {
    "mhc_gene": mhc_gene,
    "mhc_species": mhc_species,
    "mhc_class": mhc_class,
}

_TRANSFORM_NAMES = {
    "ascending_cdf", "descending_cdf", "norm", "logistic", "logistic_normalized",
    "clip", "hinge", "log", "log2", "log10", "log1p", "exp", "sqrt",
    "odds", "inv_rank",
    "population_max", "zscore", "population_quantile", "dense_rank", "fillna",
}

# Derived from KIND_ALIASES so every mhctools.Kind (including future additions)
# automatically works as a DSL accessor (e.g. immunogenicity.best_score,
# tcr_binding.score, peptide_half_life >= 60).
_KIND_ACCESSOR_ALIASES = {
    alias: KindAccessor(kind) for alias, kind in KIND_ALIASES.items()
}

# DSL field-access names that resolve to the BestAlleleField aggregators on
# KindAccessor. Maps the DSL spelling → KindAccessor attribute name.
_BEST_ALLELE_ACCESSOR_ALIASES = {
    "best_value": "best_value",
    "best_score": "best_score",
    "best_rank": "best_rank",
    "best_percentile": "best_rank",
    "best_value_allele": "best_value_allele",
    "best_score_allele": "best_score_allele",
    "best_rank_allele": "best_rank_allele",
    "best_percentile_allele": "best_rank_allele",
}


_SINGLE_CHAR_TOKENS: dict[str, str] = {
    "+": "OP",
    "-": "OP",
    "*": "OP",
    "/": "OP",
    "<": "CMP",
    ">": "CMP",
    "|": "BOOLOP",
    "&": "BOOLOP",
    "~": "TILDE",
    "(": "LPAREN",
    ")": "RPAREN",
    "[": "LBRACKET",
    "]": "RBRACKET",
    ".": "DOT",
    ":": "COLON",
    ",": "COMMA",
    "=": "EQUALS",
}


class _Tokenizer:
    """Tokenizer for the DSL."""

    def __init__(self, text):
        self.text = text
        self.pos = 0
        self.tokens = []
        self._tokenize()
        self._idx = 0

    def _tokenize(self):
        i = 0
        text = self.text
        while i < len(text):
            if text[i].isspace():
                i += 1
                continue
            m = re.match(r'(\d+\.?\d*([eE][+-]?\d+)?)', text[i:])
            if m:
                self.tokens.append(("NUMBER", m.group()))
                i += m.end()
                continue
            if text[i] in ('"', "'"):
                quote = text[i]
                j = i + 1
                while j < len(text) and text[j] != quote:
                    j += 2 if text[j] == "\\" else 1
                if j >= len(text):
                    raise ValueError(f"Unterminated string at position {i}")
                try:
                    value = ast.literal_eval(text[i:j + 1])
                except (SyntaxError, ValueError) as error:
                    raise ValueError(f"Invalid string literal at position {i}") from error
                self.tokens.append(("STRING", value))
                i = j + 1
                continue
            if text[i].isalpha() or text[i] == '_':
                j = i
                while j < len(text) and (text[j].isalnum() or text[j] == '_'):
                    j += 1
                self.tokens.append(("IDENT", text[i:j]))
                i = j
                continue
            if i + 1 < len(text):
                two = text[i:i + 2]
                if two == '**':
                    self.tokens.append(("OP", "**"))
                    i += 2
                    continue
                if two in ('<=', '>=', '==', '!='):
                    self.tokens.append(("CMP", two))
                    i += 2
                    continue
            c = text[i]
            token_type = _SINGLE_CHAR_TOKENS.get(c)
            if token_type is None:
                raise ValueError(
                    f"Unexpected character {c!r} at position {i} in {self.text!r}"
                )
            self.tokens.append((token_type, c))
            i += 1
        self.tokens.append(("EOF", None))

    def peek(self):
        return self.tokens[self._idx]

    def peek_at(self, offset):
        idx = self._idx + offset
        if idx >= len(self.tokens):
            return ("EOF", None)
        return self.tokens[idx]

    def mark(self):
        return self._idx

    def restore(self, idx):
        self._idx = idx

    def advance(self):
        tok = self.tokens[self._idx]
        self._idx += 1
        return tok

    def expect(self, ttype, value=None):
        tok = self.advance()
        if tok[0] != ttype:
            raise ValueError(
                f"Expected {ttype} but got {tok[0]} ({tok[1]!r}) in {self.text!r}"
            )
        if value is not None and tok[1] != value:
            raise ValueError(
                f"Expected {value!r} but got {tok[1]!r} in {self.text!r}"
            )
        return tok

    def expect_bracket_arg(self, allow_raw=False):
        """Read one bracket argument.

        Method names stay conservative (STRING or IDENT). Version slots
        may use raw token runs so common versions like ``4.1b`` and
        ``2.2.1+release-2.2.0`` do not need quotes.
        """
        tok = self.peek()
        if tok[0] == "STRING":
            return self.advance()[1]
        if tok[0] == "IDENT" and not allow_raw:
            return self.advance()[1]
        if not allow_raw:
            raise ValueError(
                f"Expected STRING or IDENT but got {tok[0]} ({tok[1]!r}) "
                f"in {self.text!r}"
            )
        return self.collect_raw_until({"COMMA", "RBRACKET", "EOF"})

    def collect_raw_until(self, stop_types):
        """Join token text until one of ``stop_types`` is reached."""
        parts = []
        while self.peek()[0] not in stop_types:
            parts.append(str(self.advance()[1]))
        if not parts:
            raise ValueError(f"Expected raw token run in {self.text!r}")
        return "".join(parts)


def _parser_as_node(x):
    """Coerce a parser result to a DSLNode."""
    if isinstance(x, DSLNode):
        return x
    if isinstance(x, KindAccessor):
        return x.value
    if isinstance(x, (int, float, bool)):
        return Const(float(x))
    raise TypeError(f"Cannot convert {type(x).__name__} to DSLNode")


def _const_literal_value(node) -> float | None:
    """Return the numeric value when *node* is a positive or negated scalar literal."""
    if isinstance(node, Const):
        return node.val
    if (
        isinstance(node, BinOp)
        and node.op is operator.mul
        and isinstance(node.left, Const)
        and node.left.val == -1.0
        and isinstance(node.right, Const)
    ):
        return -node.right.val
    return None


def _as_bool_node(node):
    """Coerce a parser node to a DSLNode suitable for BoolOp children."""
    if isinstance(node, KindAccessor):
        node = node.value
    if not isinstance(node, DSLNode):
        raise ValueError(
            f"Boolean operator applied to non-expression {type(node).__name__}"
        )
    return node


class _Parser:
    """Recursive-descent parser for the full DSL (arithmetic + booleans)."""

    def __init__(self, text, criteria=None):
        self.tokenizer = _Tokenizer(text)
        self.text = text
        self.criteria = criteria

    def parse(self) -> DSLNode:
        node = self._or()
        tok = self.tokenizer.peek()
        if tok[0] != "EOF":
            raise ValueError(
                f"Unexpected token {tok[1]!r} after expression in {self.text!r}"
            )
        if isinstance(node, KindAccessor):
            return node.value
        return node

    def _or(self):
        left = self._and()
        while self.tokenizer.peek() == ("BOOLOP", "|"):
            self.tokenizer.advance()
            right = self._and()
            left = _combine_bool(operator.or_, _as_bool_node(left), _as_bool_node(right))
        return left

    def _and(self):
        left = self._cmp()
        while self.tokenizer.peek() == ("BOOLOP", "&"):
            self.tokenizer.advance()
            right = self._cmp()
            left = _combine_bool(operator.and_, _as_bool_node(left), _as_bool_node(right))
        return left

    def _cmp(self):
        left = self._arith()
        tok = self.tokenizer.peek()
        if tok[0] != "CMP":
            return left
        op_str = tok[1]
        self.tokenizer.advance()
        # String literal on the RHS (only legal with == / !=): build an
        # IsIn so the column is read raw (no float cast).  Avoids needing
        # a string-aware Comparison while still letting users write
        # ``mhc_class == "I"`` in the DSL grammar.
        next_tok = self.tokenizer.peek()
        if next_tok[0] == "STRING":
            if op_str not in ("==", "!="):
                raise ValueError(
                    f"String literals only support == / != in {self.text!r}; "
                    f"got {op_str!r}."
                )
            if not isinstance(left, (Column, AlleleMetadata)):
                raise ValueError(
                    f"String equality requires a column reference on the "
                    f"LHS (or mhc_gene/mhc_species/mhc_class) in {self.text!r}; "
                    f"got {type(left).__name__}."
                )
            self.tokenizer.advance()
            return left.ne(next_tok[1]) if op_str == "!=" else left.eq(next_tok[1])
        right = self._arith()
        op_map = {
            "<=": operator.le, ">=": operator.ge,
            "<": operator.lt, ">": operator.gt,
            "==": operator.eq, "!=": operator.ne,
        }
        op = op_map[op_str]
        return Comparison(_parser_as_node(left), op, _parser_as_node(right))

    def _arith(self):
        left = self._term()
        while self.tokenizer.peek() in (("OP", "+"), ("OP", "-")):
            op_tok = self.tokenizer.advance()
            right = self._term()
            left_node = _parser_as_node(left)
            right_node = _parser_as_node(right)
            if op_tok[1] == "+":
                left = BinOp(left_node, right_node, operator.add)
            else:
                left = BinOp(left_node, right_node, operator.sub)
        return left

    def _term(self):
        left = self._power()
        while self.tokenizer.peek() in (("OP", "*"), ("OP", "/")):
            op_tok = self.tokenizer.advance()
            right = self._power()
            left_node = _parser_as_node(left)
            right_node = _parser_as_node(right)
            if op_tok[1] == "*":
                left = BinOp(left_node, right_node, operator.mul)
            else:
                left = BinOp(left_node, right_node, operator.truediv)
        return left

    def _power(self):
        base = self._unary()
        if self.tokenizer.peek() == ("OP", "**"):
            self.tokenizer.advance()
            exp = self._power()
            base = BinOp(_parser_as_node(base), _parser_as_node(exp), operator.pow)
        return base

    def _unary(self):
        tok = self.tokenizer.peek()
        if tok == ("OP", "-"):
            self.tokenizer.advance()
            inner = self._unary()
            return BinOp(Const(-1), _parser_as_node(inner), operator.mul)
        if tok[0] == "TILDE":
            self.tokenizer.advance()
            inner = self._unary()
            return BoolOp(operator.invert, [_as_bool_node(inner)])
        return self._postfix()

    def _postfix(self):
        node = self._atom()
        while True:
            tok = self.tokenizer.peek()
            if tok[0] == "DOT":
                self.tokenizer.advance()
                name_tok = self.tokenizer.expect("IDENT")
                name = name_tok[1]
                if name.lower() == "includes":
                    node = self._apply_includes(node)
                elif name.lower() in {"eq", "ne", "isin"}:
                    node = self._apply_categorical(node, name.lower())
                elif self.tokenizer.peek()[0] == "LPAREN":
                    args = self._transform_args(name)
                    node = self._apply_transform(node, name, args)
                else:
                    node = self._apply_field_access(node, name)
            elif tok[0] == "LBRACKET":
                self.tokenizer.advance()
                args = [
                    self.tokenizer.expect_bracket_arg(
                        allow_raw=isinstance(node, KindAccessor)
                        and node.method is not None
                    )
                ]
                if self.tokenizer.peek()[0] == "COMMA":
                    self.tokenizer.advance()
                    args.append(self.tokenizer.expect_bracket_arg(allow_raw=True))
                self.tokenizer.expect("RBRACKET")
                node = self._apply_bracket(node, args)
            else:
                break
        return node

    def _atom(self):
        tok = self.tokenizer.peek()
        if tok[0] == "NUMBER":
            self.tokenizer.advance()
            return Const(float(tok[1]))
        if tok[0] == "LPAREN":
            self.tokenizer.advance()
            expr = self._or()
            self.tokenizer.expect("RPAREN")
            return expr
        if tok[0] == "IDENT":
            name = tok[1].lower()
            if name == "abs":
                self.tokenizer.advance()
                self.tokenizer.expect("LPAREN")
                inner = self._or()
                self.tokenizer.expect("RPAREN")
                return abs(_parser_as_node(inner))
            if name in _AGGREGATION_FUNCS:
                self.tokenizer.advance()
                if name in ("mean", "geomean"):
                    args, kwargs = self._call_args_with_kwargs(
                        allowed_kwargs={"weights": "number_list"},
                    )
                    return _AGGREGATION_FUNCS[name](*args, **kwargs)
                args = self._call_args()
                return _AGGREGATION_FUNCS[name](*args)
            if name == "where" and self.tokenizer.peek_at(1)[0] == "LPAREN":
                self.tokenizer.advance()
                args = self._call_args()
                if len(args) != 3:
                    raise ValueError(
                        f"where() requires exactly 3 arguments (cond, true_expr, false_expr), "
                        f"got {len(args)} in {self.text!r}"
                    )
                return where(args[0], args[1], args[2])
            if name == "inv_rank" and self.tokenizer.peek_at(1)[0] == "LPAREN":
                return self._parse_unary_param_call("inv_rank", inv_rank, "floor")
            if name == "odds" and self.tokenizer.peek_at(1)[0] == "LPAREN":
                return self._parse_unary_param_call("odds", odds, "max_p")
            if name in ("inv_rank_geomean", "inv_rank_mean") and self.tokenizer.peek_at(1)[0] == "LPAREN":
                self.tokenizer.advance()
                args, kwargs = self._call_args_with_kwargs(
                    allowed_kwargs={"floor": "number", "weights": "number_list"},
                )
                fn = inv_rank_geomean if name == "inv_rank_geomean" else inv_rank_mean
                return fn(*args, **kwargs)
            if name == "criterion" and self.tokenizer.peek_at(1)[0] == "LPAREN":
                self.tokenizer.advance()
                self.tokenizer.expect("LPAREN")
                identifier = self.tokenizer.expect("STRING")[1]
                self.tokenizer.expect("RPAREN")
                if self.criteria is None:
                    raise ValueError(f"Unresolved criterion {identifier!r}; supply named criteria")
                try:
                    return _parser_as_node(self.criteria[identifier])
                except KeyError:
                    raise ValueError(f"Unresolved criterion {identifier!r}") from None
            if name == "peptide_view":
                self.tokenizer.advance()
                self.tokenizer.expect("LPAREN")
                inner = self._or()
                self.tokenizer.expect("RPAREN")
                return peptide_view(inner)
            if name == "len":
                self.tokenizer.advance()
                return Len()
            if name == "count":
                self.tokenizer.advance()
                self.tokenizer.expect("LPAREN")
                chars_tok = self.tokenizer.expect("STRING")
                self.tokenizer.expect("RPAREN")
                return Count(chars_tok[1])
            if name in _CONTEXT_KEYWORDS:
                self.tokenizer.advance()
                if self.tokenizer.peek()[0] == "DOT":
                    self.tokenizer.advance()
                    scope = name + "_"
                    return self._scoped_atom(scope)
                raise ValueError(
                    f"{name!r} is a reserved context keyword. "
                    f"Use '{name}.kind.field' syntax, e.g. '{name}.affinity.score'"
                )
            versioned_model_accessor = self._try_versioned_model_kind_accessor()
            if versioned_model_accessor is not None:
                return versioned_model_accessor
            dash_version_accessor = self._try_dash_version_kind_accessor()
            if dash_version_accessor is not None:
                return dash_version_accessor
            colon_accessor = self._try_colon_kind_accessor()
            if colon_accessor is not None:
                return colon_accessor
            method_dot_accessor = self._try_method_dot_kind_accessor()
            if method_dot_accessor is not None:
                return method_dot_accessor
            if name == "column":
                self.tokenizer.advance()
                self.tokenizer.expect("LPAREN")
                col_tok = self.tokenizer.peek()
                if col_tok[0] not in {"IDENT", "STRING"}:
                    raise ValueError("column() expects a column name or quoted string")
                self.tokenizer.advance()
                self.tokenizer.expect("RPAREN")
                return Column(col_tok[1])
            if name == "nan":
                self.tokenizer.advance()
                return Const(float("nan"))
            if name == "inf":
                self.tokenizer.advance()
                return Const(float("inf"))
            if name in _ALLELE_METADATA_KEYWORDS:
                self.tokenizer.advance()
                return _ALLELE_METADATA_KEYWORDS[name]
            if name == "foreignness":
                # Published policies already use this bare column for an
                # IEDB similarity feature. The new category prediction has
                # no default physical value: require a model or metric to
                # select it, preserving existing column expressions.
                next_token = self.tokenizer.peek_at(1)
                metric = self.tokenizer.peek_at(2)
                fields = {"score", "value", "rank", "percentile", *_BEST_ALLELE_ACCESSOR_ALIASES}
                explicit_kind = (next_token[0] == "LBRACKET" or
                                 (next_token[0] == "DOT" and metric[0] == "IDENT"
                                  and metric[1].lower() in fields))
                if not explicit_kind:
                    self.tokenizer.advance()
                    return Column(tok[1])
            if self._is_kind_name(name):
                return self._kind_accessor()
            resolved_prop = resolve_property(name)
            if resolved_prop is not None:
                self.tokenizer.advance()
                prop_name, compute_fn = resolved_prop
                return PeptideProperty(prop_name, compute_fn)
            if self.tokenizer.peek_at(1)[0] == "LBRACKET":
                # A bracket after a bare identifier is either a kind
                # qualifier (Kind[method] / Kind[method, version]) or a
                # mistaken attempt to subscript an ordinary column -- a
                # plain Column has no bracket operation, so either
                # reading ends in an error, and parse() alone can't
                # tell which one the identifier was meant to be (it
                # has no DataFrame to check the name against).
                # _is_kind_name already said this name is not a
                # registered kind; ask resolve_kind for the same
                # available/close-match diagnostic parse() gives a
                # top-level unknown kind, and name the column reading
                # too, rather than a message that reads as if
                # registering a kind is the only possible fix -- e.g.
                # ``n_flank['x']`` is far more likely a stray bracket
                # on a real column than an attempted kind (#300).
                try:
                    resolve_kind(name)
                except ValueError as exc:
                    # resolve_kind's message ends in "." on one branch
                    # and "?" on the other; neither is guaranteed, so
                    # terminate it explicitly rather than risk running
                    # the two sentences together.
                    detail = str(exc)
                    if not detail.endswith((".", "?", "!")):
                        detail += "."
                    raise ValueError(
                        f"{detail} If {name!r} is meant to be an "
                        f"ordinary column instead, note that bracket "
                        f"indexing is not supported on a column."
                    ) from None
            self.tokenizer.advance()
            return Column(tok[1])
        raise ValueError(f"Unexpected token {tok!r} in expression {self.text!r}")

    def _scoped_atom(self, scope):
        tok = self.tokenizer.peek()
        if tok[0] != "IDENT":
            raise ValueError(
                f"Expected identifier after scope prefix in {self.text!r}"
            )
        name = tok[1].lower()
        if name in _CONTEXT_KEYWORDS:
            raise ValueError(
                f"{name!r} is a reserved context keyword and cannot be "
                f"used as a kind name in {self.text!r}"
            )
        versioned_model_accessor = self._try_versioned_model_kind_accessor(scope=scope)
        if versioned_model_accessor is not None:
            return versioned_model_accessor
        dash_version_accessor = self._try_dash_version_kind_accessor(
            scope=scope,
        )
        if dash_version_accessor is not None:
            return dash_version_accessor
        colon_accessor = self._try_colon_kind_accessor(scope=scope)
        if colon_accessor is not None:
            return colon_accessor
        method_dot_accessor = self._try_method_dot_kind_accessor(scope=scope)
        if method_dot_accessor is not None:
            return method_dot_accessor
        if name == "len":
            self.tokenizer.advance()
            return Len(scope=scope)
        if name == "count":
            self.tokenizer.advance()
            self.tokenizer.expect("LPAREN")
            chars_tok = self.tokenizer.expect("STRING")
            self.tokenizer.expect("RPAREN")
            return Count(chars_tok[1], scope=scope)
        resolved_prop = resolve_property(name)
        if resolved_prop is not None:
            self.tokenizer.advance()
            prop_name, compute_fn = resolved_prop
            return PeptideProperty(prop_name, compute_fn, scope=scope)
        return self._kind_accessor(scope=scope)

    def _kind_accessor(self, scope=""):
        name_tok = self.tokenizer.expect("IDENT")
        name = name_tok[1].lower()
        if name in _CONTEXT_KEYWORDS:
            raise ValueError(
                f"{name!r} is a reserved context keyword and cannot be "
                f"used as a kind name in {self.text!r}"
            )
        if name not in _KIND_ACCESSOR_ALIASES:
            kind, method = resolve_qualified_kind(name)
            accessor = KindAccessor(kind, method=method, scope=scope)
        else:
            accessor = KindAccessor(
                _KIND_ACCESSOR_ALIASES[name].kind, scope=scope,
            )
        if self.tokenizer.peek()[0] == "LBRACKET":
            self.tokenizer.advance()
            args = [self.tokenizer.expect_bracket_arg()]
            if self.tokenizer.peek()[0] == "COMMA":
                self.tokenizer.advance()
                args.append(self.tokenizer.expect_bracket_arg(allow_raw=True))
            self.tokenizer.expect("RBRACKET")
            accessor = self._apply_bracket(accessor, args)
        return accessor

    def _try_versioned_model_kind_accessor(self, scope=""):
        if (
            self.tokenizer.peek_at(0)[0] != "IDENT"
            or self.tokenizer.peek_at(1)[0] != "LBRACKET"
        ):
            return None
        saved_idx = self.tokenizer.mark()
        method = self.tokenizer.advance()[1]
        self.tokenizer.expect("LBRACKET")
        version = self.tokenizer.expect_bracket_arg(allow_raw=True)
        if self.tokenizer.peek()[0] != "RBRACKET":
            self.tokenizer.restore(saved_idx)
            return None
        self.tokenizer.advance()
        separator = self.tokenizer.peek()
        if separator[0] not in ("COLON", "DOT"):
            self.tokenizer.restore(saved_idx)
            return None
        kind_tok = self.tokenizer.peek_at(1)
        if kind_tok[0] != "IDENT":
            self.tokenizer.restore(saved_idx)
            return None
        kind = self._prediction_kind_for_name(kind_tok[1])
        if kind is None:
            self.tokenizer.restore(saved_idx)
            return None
        self.tokenizer.advance()
        self.tokenizer.advance()
        return KindAccessor(
            kind, method=method, version=version, scope=scope,
        )

    def _try_dash_version_kind_accessor(self, scope=""):
        if (
            self.tokenizer.peek_at(0)[0] != "IDENT"
            or self.tokenizer.peek_at(1) != ("OP", "-")
            or self.tokenizer.peek_at(2)[0] != "NUMBER"
        ):
            return None
        saved_idx = self.tokenizer.mark()
        method = self.tokenizer.advance()[1]
        self.tokenizer.advance()
        try:
            version = self.tokenizer.collect_raw_until({"COLON", "EOF"})
        except ValueError:
            self.tokenizer.restore(saved_idx)
            return None
        if self.tokenizer.peek()[0] != "COLON":
            self.tokenizer.restore(saved_idx)
            return None
        kind_tok = self.tokenizer.peek_at(1)
        if kind_tok[0] != "IDENT":
            self.tokenizer.restore(saved_idx)
            return None
        kind = self._prediction_kind_for_name(kind_tok[1])
        if kind is None:
            self.tokenizer.restore(saved_idx)
            return None
        self.tokenizer.advance()
        self.tokenizer.advance()
        return KindAccessor(
            kind, method=method, version=version, scope=scope,
        )

    def _try_colon_kind_accessor(self, scope=""):
        if (
            self.tokenizer.peek_at(0)[0] != "IDENT"
            or self.tokenizer.peek_at(1)[0] != "COLON"
            or self.tokenizer.peek_at(2)[0] != "IDENT"
        ):
            return None
        left = self.tokenizer.peek_at(0)[1]
        right = self.tokenizer.peek_at(2)[1]
        left_kind = self._prediction_kind_for_name(left)
        right_kind = self._prediction_kind_for_name(right)
        if left_kind is None and right_kind is None:
            raise ValueError(
                f"Expected one side of {left}:{right} to be a prediction "
                f"kind in {self.text!r}"
            )
        # Prefer the explicit model:kind reading when both sides happen
        # to be kind-shaped names. The reversed kind:model form remains
        # accepted for downstream experiments.
        if right_kind is not None:
            method, kind = left, right_kind
        else:
            method, kind = right, left_kind
        self.tokenizer.advance()
        self.tokenizer.advance()
        self.tokenizer.advance()
        return KindAccessor(kind, method=method, scope=scope)

    def _try_method_dot_kind_accessor(self, scope=""):
        if (
            self.tokenizer.peek_at(0)[0] != "IDENT"
            or self.tokenizer.peek_at(1)[0] != "DOT"
            or self.tokenizer.peek_at(2)[0] != "IDENT"
        ):
            return None
        method = self.tokenizer.peek_at(0)[1]
        kind_name = self.tokenizer.peek_at(2)[1]
        kind = self._prediction_kind_for_name(kind_name)
        if kind is None:
            return None
        # Preserve normal kind.field / kind.transform handling.
        if self._is_kind_name(method):
            return None
        self.tokenizer.advance()
        self.tokenizer.advance()
        self.tokenizer.advance()
        return KindAccessor(kind, method=method, scope=scope)

    def _parse_signed_number(self) -> float:
        """Read a signed numeric literal (int or float)."""
        token = self.tokenizer.peek()
        sign = 1.0
        if token in (("OP", "-"), ("OP", "+")):
            sign = -1.0 if self.tokenizer.advance()[1] == "-" else 1.0
            token = self.tokenizer.peek()
        if token[0] != "NUMBER":
            raise ValueError(
                f"Expected numeric literal, got {token[0]} ({token[1]!r}) in {self.text!r}"
            )
        return sign * float(self.tokenizer.advance()[1])

    def _parse_numeric_list(self) -> list[float]:
        """Read a bracketed list of numeric literals such as ``[0.4, 0.4, 0.2]``."""
        self.tokenizer.expect("LBRACKET")
        values: list[float] = []
        if self.tokenizer.peek()[0] != "RBRACKET":
            values.append(self._parse_signed_number())
            while self.tokenizer.peek()[0] == "COMMA":
                self.tokenizer.advance()
                if self.tokenizer.peek()[0] == "RBRACKET":
                    break
                values.append(self._parse_signed_number())
        self.tokenizer.expect("RBRACKET")
        return values

    def _parse_unary_param_call(self, fn_name: str, fn, param_name: str):
        """Parse ``fn(expr)``, ``fn(expr, param)``, or ``fn(expr, param=val)``."""
        self.tokenizer.advance()
        args, kwargs = self._call_args_with_kwargs(
            allowed_kwargs={param_name: "number"},
        )
        if len(args) == 1:
            return fn(args[0], **kwargs)
        if len(args) == 2 and param_name not in kwargs:
            param_val = _const_literal_value(args[1])
            if param_val is not None:
                return fn(args[0], **{param_name: param_val})
        raise ValueError(
            f"{fn_name}() expects (expr) or (expr, {param_name}) in {self.text!r}"
        )

    def _call_args_with_kwargs(self, *, allowed_kwargs: dict[str, str]):
        """Parse positional expression arguments plus validated keyword literals."""
        self.tokenizer.expect("LPAREN")
        args: list[object] = []
        kwargs: dict[str, object] = {}
        seen_kwarg = False
        if self.tokenizer.peek()[0] != "RPAREN":
            while True:
                if (
                    self.tokenizer.peek()[0] == "IDENT"
                    and self.tokenizer.peek_at(1)[0] == "EQUALS"
                ):
                    seen_kwarg = True
                    kw_name = self.tokenizer.advance()[1].lower()
                    self.tokenizer.expect("EQUALS")
                    if kw_name not in allowed_kwargs:
                        raise ValueError(
                            f"Unknown keyword argument {kw_name!r}; allowed: "
                            f"{sorted(allowed_kwargs)} in {self.text!r}"
                        )
                    if kw_name in kwargs:
                        raise ValueError(
                            f"Duplicate keyword argument {kw_name!r} in {self.text!r}"
                        )
                    kind = allowed_kwargs[kw_name]
                    if kind == "number":
                        kwargs[kw_name] = self._parse_signed_number()
                    elif kind == "number_list":
                        kwargs[kw_name] = self._parse_numeric_list()
                    else:
                        raise ValueError(f"Unsupported kwarg type {kind!r}")
                else:
                    if seen_kwarg:
                        raise ValueError(
                            f"Positional argument cannot follow keyword argument in {self.text!r}"
                        )
                    args.append(self._or())
                if self.tokenizer.peek()[0] != "COMMA":
                    break
                self.tokenizer.advance()
                if self.tokenizer.peek()[0] == "RPAREN":
                    break
        self.tokenizer.expect("RPAREN")
        return args, kwargs

    def _call_args(self):
        self.tokenizer.expect("LPAREN")
        args = []
        if self.tokenizer.peek()[0] != "RPAREN":
            args.append(self._or())
            while self.tokenizer.peek()[0] == "COMMA":
                self.tokenizer.advance()
                args.append(self._or())
        self.tokenizer.expect("RPAREN")
        return args

    def _apply_includes(self, node):
        """``column(x).includes('member')`` — set membership, one quoted name.

        Taken literally rather than through ``_call_args`` because the
        member is a quoted string (allele names carry ``*`` and ``:``),
        and the argument grammar otherwise only accepts expressions.
        """
        if not isinstance(node, Column):
            raise ValueError(
                f".includes() reads a delimited-set column, so it applies "
                f"to column(...), not {type(node).__name__}. Write "
                f"column(allele_set).includes('HLA-A*02:01')."
            )
        self.tokenizer.expect("LPAREN")
        value_tok = self.tokenizer.peek()
        if value_tok[0] == "STRING":
            self.tokenizer.advance()
            value = value_tok[1]
        else:
            value = self.tokenizer.expect("IDENT")[1]
        self.tokenizer.expect("RPAREN")
        return node.includes(value)

    def _categorical_literal(self):
        """Read a scalar category without coercing integers or evaluating code."""
        token = self.tokenizer.peek()
        if token[0] == "STRING":
            return self.tokenizer.advance()[1]
        if token[0] == "IDENT" and token[1].lower() in {"none", "true", "false"}:
            return {"none": None, "true": True, "false": False}[self.tokenizer.advance()[1].lower()]
        sign = 1
        if token in (("OP", "-"), ("OP", "+")):
            sign = -1 if self.tokenizer.advance()[1] == "-" else 1
            token = self.tokenizer.peek()
        if token[0] == "NUMBER":
            text = self.tokenizer.advance()[1]
            return sign * (int(text) if text.isdigit() else float(text))
        if token[0] == "IDENT" and token[1].lower() in {"nan", "inf"}:
            return sign * float(self.tokenizer.advance()[1])
        raise ValueError(
            "Categorical arguments must be scalar literals: quoted strings, "
            "numbers, True, False, None, nan or inf"
        )

    def _apply_categorical(self, node, name):
        """Route literal-only categorical syntax through Column or AlleleMetadata."""
        if not isinstance(node, (Column, AlleleMetadata)):
            raise ValueError(
                f".{name}() requires a column or allele metadata accessor, "
                f"got {type(node).__name__}"
            )
        self.tokenizer.expect("LPAREN")
        if name == "isin":
            self.tokenizer.expect("LBRACKET")
            values = []
            while self.tokenizer.peek()[0] != "RBRACKET":
                values.append(self._categorical_literal())
                if self.tokenizer.peek()[0] != "COMMA":
                    break
                self.tokenizer.advance()
            self.tokenizer.expect("RBRACKET")
            value = values
        else:
            value = self._categorical_literal()
        self.tokenizer.expect("RPAREN")
        return getattr(node, name)(value)

    def _transform_args(self, name):
        """Allow expression arguments only for grouping and subset selection."""
        if name.lower() == "zscore":
            return self._call_args()
        if name.lower() == "population_quantile":
            self.tokenizer.expect("LPAREN")
            q = float(self.tokenizer.expect("NUMBER")[1])
            where = None
            if self.tokenizer.peek()[0] == "COMMA":
                self.tokenizer.advance()
                where = self._or()
            self.tokenizer.expect("RPAREN")
            return [q, where]
        if name.lower() in ("inv_rank", "odds"):
            expected_kw = "floor" if name.lower() == "inv_rank" else "max_p"
            self.tokenizer.expect("LPAREN")
            single_arg: list[float] = []
            if self.tokenizer.peek()[0] != "RPAREN":
                if (
                    self.tokenizer.peek()[0] == "IDENT"
                    and self.tokenizer.peek_at(1)[0] == "EQUALS"
                ):
                    kw = self.tokenizer.advance()[1].lower()
                    self.tokenizer.expect("EQUALS")
                    if kw != expected_kw:
                        raise ValueError(
                            f".{name.lower()}() only accepts keyword {expected_kw!r}, got {kw!r}"
                        )
                    single_arg.append(self._parse_signed_number())
                else:
                    single_arg.append(self._parse_signed_number())
            self.tokenizer.expect("RPAREN")
            return single_arg
        self.tokenizer.expect("LPAREN")
        args: list[float | bool | None] = []
        while self.tokenizer.peek()[0] != "RPAREN":
            token = self.tokenizer.peek()
            sign = 1
            if token in (("OP", "-"), ("OP", "+")):
                sign = -1 if self.tokenizer.advance()[1] == "-" else 1
                token = self.tokenizer.peek()
                if token[0] != "NUMBER":
                    raise ValueError(f".{name}() arguments must be numeric literals")
            if token[0] == "NUMBER":
                args.append(sign * float(self.tokenizer.advance()[1]))
            elif token[0] == "IDENT" and token[1].lower() == "none" and name.lower() == "clip":
                self.tokenizer.advance()
                args.append(None)
            elif token[0] == "IDENT" and token[1].lower() in ("true", "false"):
                args.append(self.tokenizer.advance()[1].lower() == "true")
            else:
                raise ValueError(
                    f".{name}() arguments must be numeric literals "
                    "(or None for an unbounded clip limit)"
                )
            if self.tokenizer.peek()[0] != "COMMA":
                break
            self.tokenizer.advance()
        self.tokenizer.expect("RPAREN")
        return args

    def _apply_transform(self, node, name, args):
        name_lower = name.lower()
        if name_lower not in _TRANSFORM_NAMES:
            available = sorted(_TRANSFORM_NAMES)
            close = get_close_matches(name_lower, available, n=3, cutoff=0.6)
            msg = f"Unknown transform {name!r}."
            if close:
                msg += f" Did you mean: {close}?"
            else:
                msg += f" Available: {available}"
            raise ValueError(msg)
        if isinstance(node, KindAccessor):
            node = node.value
        if not isinstance(node, DSLNode):
            raise ValueError(
                f"Cannot apply .{name}() to {type(node).__name__}"
            )
        method = getattr(node, name_lower, None)
        if method is None:
            raise ValueError(f"DSLNode has no method {name!r}")
        return method(*args)

    def _apply_field_access(self, node, name):
        name_lower = name.lower()
        if name_lower in _TRANSFORM_NAMES:
            return self._apply_transform(node, name, [])
        if isinstance(node, KindAccessor):
            field_name = _FIELD_ALIASES.get(name_lower)
            if field_name is not None:
                if field_name == "value":
                    return node.value
                if field_name == "percentile_rank":
                    return node.rank
                if field_name == "score":
                    return node.score
            best_attr = _BEST_ALLELE_ACCESSOR_ALIASES.get(name_lower)
            if best_attr is not None:
                return getattr(node, best_attr)
            available = (
                "value, rank, score, "
                "best_value, best_score, best_rank, "
                "best_value_allele, best_score_allele, best_rank_allele"
            )
            raise ValueError(
                f"Unknown field {name!r}. Available: {available}"
            )
        raise ValueError(f"Cannot access .{name} on {type(node).__name__}")

    def _apply_bracket(self, node, args):
        if isinstance(node, KindAccessor):
            if len(args) == 1:
                if node.method is not None:
                    return KindAccessor(
                        node.kind, method=node.method, version=args[0],
                        scope=node.scope,
                    )
                return node[args[0]]
            if len(args) == 2:
                return node[args[0], args[1]]
            raise ValueError(
                f"Kind qualifier accepts one or two bracket arguments "
                f"in {self.text!r}"
            )
        raise ValueError(f"Cannot use ['...'] on {type(node).__name__}")

    def _is_kind_name(self, name):
        if name in _KIND_ACCESSOR_ALIASES:
            return True
        try:
            resolve_qualified_kind(name)
            return True
        except ValueError:
            return False

    def _prediction_kind_for_name(self, name):
        return KIND_ALIASES.get(name.strip().lower())


def parse(text: str, *, criteria=None) -> DSLNode:
    """Parse a DSL string into a :class:`DSLNode`.

    Supports the full grammar: arithmetic, comparisons, boolean
    combinators, transforms, aggregations, scoped fields. Categorical
    ``column(name).eq(value)``, ``.ne(value)`` and ``.isin([values])`` use
    scalar literals and read the raw column without numeric coercion. Quoted
    strings use Python string-literal escapes; column names may also be quoted.
    ``criteria`` optionally maps stable names to already-resolved DSL nodes
    for explicit ``criterion("name")`` references. Bare identifiers continue
    to name input columns. Unknown references raise ValueError. No registry is
    consulted and no Python expression is evaluated.
    """
    return _Parser(text, criteria=criteria).parse()


def as_dsl_node(expression) -> DSLNode:
    """Return the DSL node a filter or score expression argument denotes.

    Every entry point that takes one expression -- ``apply_filter``,
    ``evaluate_scores``, ``rank_candidates``, :meth:`TopiaryResult.filter`,
    ``TopiaryPredictor(filter_by=...)`` -- routes through here, so they all
    accept and refuse the same things.

    Parameters
    ----------
    expression : str, DSLNode or KindAccessor
        A DSL string is parsed with :func:`parse`. A kind accessor such as
        ``Affinity`` stands for its ``.value``. A node is returned unchanged.
        ``None`` is not an expression; each entry point decides what an
        absent one means.

    Returns
    -------
    DSLNode

    Raises
    ------
    TypeError
        For anything else. A ``bool`` gets a pointed message because it is
        almost always the result of ``Column("x") == "y"``: ``DSLNode``
        deliberately keeps Python equality, so that comparison never builds
        a node. Accepting the bool would filter or sort on a constant.
    """
    if isinstance(expression, str):
        return parse(expression)
    if isinstance(expression, KindAccessor):
        return expression.value
    if isinstance(expression, DSLNode):
        return expression
    if isinstance(expression, (bool, np.bool_)):
        raise TypeError(
            f"Expected a DSL expression, got the bool {expression!r}. "
            "Column(...) == value is Python equality, not a DSL comparison; "
            "use Column(...).eq(value), .ne(value) or .isin(values), "
            "or the string form 'column == \"value\"'."
        )
    raise TypeError(
        f"Expected a DSL expression string or node, got {type(expression).__name__}"
    )


def as_dsl_nodes(expressions) -> list:
    """Return the sort keys an expression, or a sequence of them, denotes.

    Used by ``apply_sort``, :meth:`TopiaryResult.sort` and
    ``TopiaryPredictor(sort_by=...)``.

    Parameters
    ----------
    expressions : None, expression, or list/tuple of expressions
        Each expression is anything :func:`as_dsl_node` accepts. ``None``
        and an empty sequence mean no sort keys.

    Returns
    -------
    list of DSLNode
        In the given order; the first is the primary key.
    """
    if expressions is None:
        return []
    if isinstance(expressions, (list, tuple)):
        return [as_dsl_node(expression) for expression in expressions]
    return [as_dsl_node(expressions)]
