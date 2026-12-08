"""Recipe files for convert.py.

Each line is `REGEX ACTION [KEY=VALUE ...]`; `#` starts a comment when it
begins a word. The regex must match a whole tensor name and the first matching
line wins. Every tensor must match a line, and every line must be the first
match of some tensor. ACTION is `copy`, `drop` or a format name; the keys a
line accepts are `from` (except for `drop`) and its action's options. Path
options are relative to the recipe file.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path


class RecipeError(ValueError):
    pass


@dataclass
class Rule:
    line: int
    pattern: re.Pattern
    action: str
    options: dict = field(default_factory=dict)  # parsed values, `from` excluded
    source: str | None = None  # the `from` input, None for the primary input
    text: str = ""


def parse(text: str, actions: dict, inputs, base: Path, where: str = "recipe") -> list[Rule]:
    """Rules of a recipe. `actions` maps action names to their `Action`;
    `inputs` holds the --input names `from` may give."""
    rules = []
    for number, raw in enumerate(text.splitlines(), 1):
        words = []
        for word in raw.split():
            if word.startswith("#"):
                break
            words.append(word)
        if not words:
            continue
        at = f"{where}:{number}"
        if len(words) < 2:
            raise RecipeError(f"{at}: expected REGEX ACTION [KEY=VALUE ...]")
        try:
            pattern = re.compile(words[0])
        except re.error as e:
            raise RecipeError(f"{at}: bad regex {words[0]!r}: {e}") from None
        name = words[1]
        action = actions.get(name)
        if action is None:
            raise RecipeError(f"{at}: unknown action {name!r} (known: {', '.join(sorted(actions))})")
        rule = Rule(number, pattern, name, text=raw.strip())
        seen = set()
        for word in words[2:]:
            key, eq, value = word.partition("=")
            if not eq or not key:
                raise RecipeError(f"{at}: expected KEY=VALUE, got {word!r}")
            if key in seen:
                raise RecipeError(f"{at}: {key} given twice")
            seen.add(key)
            if key == "from" and name != "drop":
                if value not in inputs:
                    raise RecipeError(f"{at}: from={value} names no --input (inputs: {', '.join(inputs)})")
                rule.source = value
                continue
            option = action.options.get(key)
            if option is None:
                known = sorted(action.options) + ([] if name == "drop" else ["from"])
                raise RecipeError(f"{at}: {name} has no option {key!r} (options: {', '.join(known) or 'none'})")
            try:
                rule.options[key] = option.parse(value, base)
            except ValueError as e:
                raise RecipeError(f"{at}: {key}={value}: {e}") from None
        try:
            action.check_options(rule.options)
        except ValueError as e:
            raise RecipeError(f"{at}: {e}") from None
        rules.append(rule)
    if not rules:
        raise RecipeError(f"{where}: no rules")
    return rules


def resolve(rules: list[Rule], names, where: str = "recipe") -> dict:
    """The first matching rule of every name; refuses unmatched names and
    rules that are the first match of no name."""
    chosen, unmatched, used = {}, [], set()
    for name in names:
        rule = next((r for r in rules if r.pattern.fullmatch(name)), None)
        if rule is None:
            unmatched.append(name)
        else:
            chosen[name] = rule
            used.add(rule.line)
    problems = []
    if unmatched:
        shown = ", ".join(unmatched[:10]) + (f" and {len(unmatched) - 10} more" if len(unmatched) > 10 else "")
        problems.append(f"{len(unmatched)} tensors match no rule: {shown}")
    for r in rules:
        if r.line not in used:
            problems.append(f"{where}:{r.line}: rule matches no tensor (or only tensors an earlier rule took): {r.text}")
    if problems:
        raise RecipeError("\n".join(problems))
    return chosen
