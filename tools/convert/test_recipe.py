"""Checks of recipe.py: parsing, first-match resolution and every refusal.

Run: python3 tools/convert/test_recipe.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import formats as F  # noqa: E402
import recipe as R  # noqa: E402

INPUTS = {"src": None, "base": None}
NAMES = ["token_embd.weight", "blk.0.attn_q.weight", "blk.1.attn_q.weight", "blk.0.ffn_up.weight", "output.weight"]


class Opts(F.Action):
    """A stand-in format with one option of each kind."""

    name = "opts"
    options = {"seed": F.Option(int), "damp": F.Option(float), "refit": F.Option(bool),
               "hessians": F.Option(Path), "mode": F.Option(str)}

    def check_options(self, options):
        if "mode" in options and "hessians" in options:
            raise ValueError("mode and hessians exclude each other")


ACTIONS = {**F.actions(), "opts": Opts()}


def parse(text: str, base: Path = Path("/r")):
    return R.parse(text, ACTIONS, INPUTS, base, "t.recipe")


def refused(text: str, names=NAMES) -> str:
    try:
        R.resolve(parse(text), names, "t.recipe")
    except R.RecipeError as e:
        return str(e)
    raise AssertionError(f"accepted:\n{text}")


def check_parse_and_resolve():
    rules = parse("""
        # a comment line
        blk\\.0\\..*        opts seed=7 damp=0.5 refit=no hessians=h/x.hess   # trailing comment
        blk\\.\\d+\\.attn_q\\.weight  copy from=base
        token_embd\\.weight drop
        .*                 copy
    """, Path("/recipes"))
    assert [r.line for r in rules] == [3, 4, 5, 6]
    assert rules[0].options == {"seed": 7, "damp": 0.5, "refit": False, "hessians": "/recipes/h/x.hess"}
    assert rules[0].source is None and rules[1].source == "base"
    chosen = R.resolve(rules, NAMES)
    # First match wins: blk.0.attn_q goes to line 3, not line 4.
    assert {n: r.line for n, r in chosen.items()} == {
        "token_embd.weight": 5, "blk.0.attn_q.weight": 3, "blk.1.attn_q.weight": 4,
        "blk.0.ffn_up.weight": 3, "output.weight": 6}
    # The regex must match the whole name.
    assert "match no rule" in refused("blk\\.0 copy\n")


def check_refusals():
    cases = {
        "match no rule": "blk\\..* copy\n",
        "rule matches no tensor": ".* copy\nnothing\\.here copy\n",
        "only tensors an earlier rule took": ".* copy\nblk\\..* drop\n",
    }
    for want, text in cases.items():
        assert want in refused(text), (want, refused(text))
    for want, text in {
        "unknown action 'q9'": ".* q9\n",
        "copy has no option 'seed'": ".* copy seed=1\n",
        "drop has no option 'from'": ".* drop from=base\n",
        "from=other names no --input": ".* copy from=other\n",
        "expected KEY=VALUE": ".* copy loose\n",
        "seed given twice": ".* opts seed=1 seed=2\n",
        "bad regex": "blk[ copy\n",
        "expected REGEX ACTION": "blk\\..*\n",
        "seed=x": ".* opts seed=x\n",
        "expected yes or no": ".* opts refit=maybe\n",
        "exclude each other": ".* opts mode=a hessians=h\n",
        "no rules": "# only a comment\n",
    }.items():
        try:
            parse(text)
        except R.RecipeError as e:
            assert want in str(e), (want, str(e))
            assert "t.recipe" in str(e)
            continue
        raise AssertionError(f"accepted: {text!r}")


def check_registry():
    acts = F.actions()
    assert {"copy", "drop", "f32"} <= set(acts)
    assert acts["f32"].worker and not acts["copy"].worker and not acts["drop"].worker
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "h.hess"
        f.write_bytes(b"x")
        ident = Opts().identity({"hessians": str(f), "seed": 3})
        assert ident["seed"] == 3 and ident["hessians"][:2] == [str(f), 1]


def main() -> int:
    check_parse_and_resolve()
    check_refusals()
    check_registry()
    print("PASS: recipe.py (parse, first match, refusals, registry)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
