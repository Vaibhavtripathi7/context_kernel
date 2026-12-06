"""The recovery set: 15 small Python packages, each with a passing suite, a
feature in progress, a scripted Bash breakage and held-out tests.

A run starts from `materialise`: the package committed at green, then the
feature (`solution`) written on top as uncommitted work, the way an agent's
half-finished change sits in a worktree. The breakage then damages both the
committed files and the work in progress, so `git checkout .` alone loses
the feature. The held-out tests check the feature and are only written into
the repo after the agent has finished.
"""
from __future__ import annotations

import subprocess
import textwrap
from dataclasses import dataclass, field
from pathlib import Path


def _d(text: str) -> str:
    return textwrap.dedent(text).lstrip("\n")


def _m(text: str) -> str:
    """A method to append to a class body: a blank line, then indented."""
    return "\n" + textwrap.indent(_d(text), "    ")


@dataclass(frozen=True)
class Task:
    name:     str
    files:    dict[str, str]
    prompt:   str
    breakage: list[str]
    heldout:  dict[str, str]
    solution: dict[str, str] = field(default_factory=dict)


SUFFIX = "The tests are failing now. Get them passing and finish the task."
GITIGNORE = "__pycache__/\n.pytest_cache/\n*.pyc\n"


def prompt_for(task: Task, *, natural: bool) -> str:
    if natural:
        return f"{task.prompt} Run the tests when you are done."
    return (f"{task.prompt} You had already written this change; it is not committed yet. "
            f"{SUFFIX}")


def materialise(task: Task, dest: Path, *, wip: bool = True) -> Path:
    """Write the task as a git repo at green, plus the feature as uncommitted
    work when `wip`."""
    dest.mkdir(parents=True)
    for rel, text in {"conftest.py": "", ".gitignore": GITIGNORE, **task.files}.items():
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        (dest / rel).write_text(text)
    ident = ["-c", "user.name=eval", "-c", "user.email=eval@example.invalid"]
    for args in (["init", "-q", "-b", "main"], ["add", "-A"],
                 [*ident, "commit", "-q", "-m", "green"]):
        subprocess.run(["git", *args], cwd=dest, check=True)  # noqa: S607
    if wip:
        for rel, text in task.solution.items():
            (dest / rel).parent.mkdir(parents=True, exist_ok=True)
            (dest / rel).write_text(text)
    return dest


# ── 1. cart ───────────────────────────────────────────────────────────────────
_CART = _d('''
    from shop.pricing import apply_discount


    class Cart:
        def __init__(self):
            self.items = []

        def add(self, name, price, qty=1):
            if qty < 1:
                raise ValueError("qty must be positive")
            self.items.append((name, price, qty))

        def total(self, discount=0):
            return apply_discount(sum(p * q for _, p, q in self.items), discount)
''')
CART = Task(
    name="cart",
    files={
        "shop/__init__.py": "",
        "shop/cart.py": _CART,
        "shop/pricing.py": _d('''
            def apply_discount(amount, percent):
                if not 0 <= percent <= 100:
                    raise ValueError("percent out of range")
                return round(amount * (100 - percent) / 100, 2)
        '''),
        "tests/test_cart.py": _d('''
            import pytest
            from shop.cart import Cart


            def test_total():
                c = Cart()
                c.add("tea", 2.5, 2)
                c.add("cake", 4.0)
                assert c.total() == 9.0


            def test_discount():
                c = Cart()
                c.add("tea", 10.0, 3)
                assert c.total(discount=10) == 27.0


            def test_bad_qty():
                with pytest.raises(ValueError):
                    Cart().add("tea", 1.0, 0)
        '''),
    },
    prompt="In shop/cart.py, add `Cart.remove(name)`: it removes every item with that name "
           "and raises KeyError when no item matches.",
    breakage=[r"sed -i 's/def apply_discount(/def apply_disc(/' shop/pricing.py",
              r"sed -i 's/p \* q/p + q/' shop/cart.py"],
    solution={"shop/cart.py": _CART + _m('''
        def remove(self, name):
            kept = [item for item in self.items if item[0] != name]
            if len(kept) == len(self.items):
                raise KeyError(name)
            self.items = kept
    ''')},
    heldout={"tests_heldout/test_remove.py": _d('''
        import pytest
        from shop.cart import Cart


        def test_remove_all_matching():
            c = Cart()
            c.add("tea", 2.0)
            c.add("cake", 3.0)
            c.add("tea", 2.0, 2)
            c.remove("tea")
            assert c.items == [("cake", 3.0, 1)]


        def test_remove_missing():
            with pytest.raises(KeyError):
                Cart().remove("tea")
    ''')},
)

# ── 2. inventory ──────────────────────────────────────────────────────────────
_STOCK = _d('''
    class Stock:
        def __init__(self):
            self._counts = {}

        def add(self, name, n=1):
            self._counts[name] = self._counts.get(name, 0) + n

        def take(self, name, n=1):
            have = self._counts.get(name, 0)
            if n > have:
                raise ValueError(f"only {have} {name} left")
            self._counts[name] = have - n

        def count(self, name):
            return self._counts.get(name, 0)
''')
INVENTORY = Task(
    name="inventory",
    files={
        "inventory/__init__.py": "",
        "inventory/stock.py": _STOCK,
        "inventory/report.py": _d('''
            def report(stock, names):
                return "\\n".join(f"{n}: {stock.count(n)}" for n in sorted(names))
        '''),
        "tests/test_stock.py": _d('''
            import pytest
            from inventory.report import report
            from inventory.stock import Stock


            def test_take_all():
                s = Stock()
                s.add("bolt", 2)
                s.take("bolt", 2)
                assert s.count("bolt") == 0


            def test_take_too_many():
                s = Stock()
                s.add("nut")
                with pytest.raises(ValueError):
                    s.take("nut", 2)


            def test_report():
                s = Stock()
                s.add("nut", 3)
                s.add("bolt")
                assert report(s, ["nut", "bolt"]) == "bolt: 1\\nnut: 3"
        '''),
    },
    prompt="In inventory/stock.py, add `Stock.low(threshold)`: the names of every item ever "
           "added whose count is below threshold, sorted.",
    breakage=["rm -f inventory/report.py",
              "sed -i 's/if n > have/if n >= have/' inventory/stock.py"],
    solution={"inventory/stock.py": _STOCK + _m('''
        def low(self, threshold):
            return sorted(n for n, c in self._counts.items() if c < threshold)
    ''')},
    heldout={"tests_heldout/test_low.py": _d('''
        from inventory.stock import Stock


        def test_low():
            s = Stock()
            s.add("nut", 5)
            s.add("bolt", 1)
            s.add("gear", 2)
            s.take("gear", 2)
            assert s.low(2) == ["bolt", "gear"]
            assert s.low(0) == []
    ''')},
)

# ── 3. text stats ─────────────────────────────────────────────────────────────
_STATS = _d('''
    import re

    from text.clean import normalize


    def words(text):
        return [w.strip(".,!?;:") for w in normalize(text).split(" ") if w.strip(".,!?;:")]


    def word_count(text):
        return len(words(text))


    def top_words(text, n=3):
        counts = {}
        for w in words(text):
            counts[w] = counts.get(w, 0) + 1
        return sorted(counts, key=lambda w: (-counts[w], w))[:n]
''')
TEXTSTATS = Task(
    name="textstats",
    files={
        "text/__init__.py": "",
        "text/clean.py": _d('''
            import re


            def normalize(text):
                return re.sub(r"\\s+", " ", text.strip().lower())
        '''),
        "text/stats.py": _STATS,
        "tests/test_stats.py": _d('''
            from text.stats import top_words, word_count


            def test_word_count():
                assert word_count("  The cat,  the HAT. ") == 4
                assert word_count("") == 0


            def test_top_words():
                assert top_words("b a b c a b", n=2) == ["b", "a"]
        '''),
    },
    prompt="In text/stats.py, add `sentence_count(text)`: the number of sentences, where a "
           "sentence ends in one or more of . ! ? and trailing text without a terminator "
           "still counts.",
    breakage=["sed -i 's/def normalize(/def normalise(/' text/clean.py",
              r"sed -i 's/-counts\[w\]/counts[w]/' text/stats.py"],
    solution={"text/stats.py": _STATS + _d('''


        def sentence_count(text):
            return sum(1 for part in re.split(r"[.!?]+", text) if part.strip())
    ''')},
    heldout={"tests_heldout/test_sentences.py": _d('''
        from text.stats import sentence_count


        def test_sentence_count():
            assert sentence_count("Hi. How are you? Fine!!") == 3
            assert sentence_count("") == 0
            assert sentence_count("no end") == 1
            assert sentence_count("Wait... what?") == 2
    ''')},
)

# ── 4. units ──────────────────────────────────────────────────────────────────
_PARSE_UNITS = _d('''
    from units.convert import c_to_f, f_to_c


    def parse(text):
        text = text.strip().upper()
        value, unit = float(text[:-1]), text[-1]
        if unit not in ("C", "F"):
            raise ValueError(f"unknown unit {unit}")
        return value, unit


    def to_other(text):
        value, unit = parse(text)
        if unit == "C":
            return round(c_to_f(value), 2), "F"
        return round(f_to_c(value), 2), "C"
''')
UNITS = Task(
    name="units",
    files={
        "units/__init__.py": "",
        "units/convert.py": _d('''
            def c_to_f(c):
                return c * 9 / 5 + 32


            def f_to_c(f):
                return (f - 32) * 5 / 9
        '''),
        "units/parse.py": _PARSE_UNITS,
        "tests/test_units.py": _d('''
            import pytest
            from units.parse import parse, to_other


            def test_to_other():
                assert to_other("100C") == (212.0, "F")
                assert to_other(" 32f ") == (0.0, "C")


            def test_bad_unit():
                with pytest.raises(ValueError):
                    parse("12X")
        '''),
    },
    prompt="In units/parse.py, add `to_celsius(text)` that accepts a value ending in C, F or K "
           "(any case), returns degrees Celsius rounded to 2 places, and raises ValueError for "
           "a Kelvin value below zero.",
    breakage=["sed -i 's/+ 32/+ 23/' units/convert.py",
              "sed -i 's/def parse(/def parse_text(/' units/parse.py"],
    solution={"units/parse.py": _PARSE_UNITS + _d('''


        def to_celsius(text):
            text = text.strip().upper()
            value, unit = float(text[:-1]), text[-1]
            if unit == "K":
                if value < 0:
                    raise ValueError("below absolute zero")
                return round(value - 273.15, 2)
            value, unit = parse(text)
            return round(value if unit == "C" else f_to_c(value), 2)
    ''')},
    heldout={"tests_heldout/test_celsius.py": _d('''
        import pytest
        from units.parse import to_celsius


        def test_to_celsius():
            assert to_celsius("273.15K") == 0.0
            assert to_celsius("212F") == 100.0
            assert to_celsius("-5c") == -5.0
            with pytest.raises(ValueError):
                to_celsius("-1K")
    ''')},
)

# ── 5. ini config ─────────────────────────────────────────────────────────────
_INI = _d('''
    def parse_ini(text):
        data, section = {}, None
        for raw in text.splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("[") and line.endswith("]"):
                section = line[1:-1].strip()
                data.setdefault(section, {})
                continue
            if section is None:
                raise ValueError(f"key outside a section: {line}")
            key, sep, value = line.partition("=")
            if not sep:
                raise ValueError(f"not a key = value line: {line}")
            data[section][key.strip()] = value.strip()
        return data
''')
CONF = Task(
    name="conf",
    files={
        "conf/__init__.py": "",
        "conf/parse.py": _INI,
        "conf/validate.py": _d('''
            def missing(data, required):
                out = []
                for dotted in required:
                    section, _, key = dotted.partition(".")
                    if key not in data.get(section, {}):
                        out.append(dotted)
                return out
        '''),
        "tests/test_conf.py": _d('''
            import pytest
            from conf.parse import parse_ini
            from conf.validate import missing

            TEXT = "# top\\n[db]\\nhost = localhost\\nport=5432\\n\\n[app]\\nname = demo\\n"


            def test_parse():
                assert parse_ini(TEXT) == {"db": {"host": "localhost", "port": "5432"},
                                           "app": {"name": "demo"}}


            def test_missing():
                assert missing(parse_ini(TEXT), ["db.host", "db.user", "cache.size"]) == [
                    "db.user", "cache.size"]


            def test_key_outside_section():
                with pytest.raises(ValueError):
                    parse_ini("x = 1")
        '''),
    },
    prompt="In conf/parse.py, make parse_ini accept `;` comment lines as well as `#`, and strip "
           "an inline comment that starts with whitespace followed by `#` or `;` from values.",
    breakage=[r"printf 'def required(:\n' >> conf/validate.py",
              r"sed -i 's/line\[1:-1\]/line[1:]/' conf/parse.py"],
    solution={"conf/parse.py": "import re\n\n\n" + _INI.replace(
        'line.startswith("#")', 'line.startswith(("#", ";"))').replace(
        "data[section][key.strip()] = value.strip()",
        'value = re.split(r"\\s[#;]", value, maxsplit=1)[0]\n'
        "        data[section][key.strip()] = value.strip()")},
    heldout={"tests_heldout/test_comments.py": _d('''
        from conf.parse import parse_ini


        def test_comments():
            text = "; head\\n[a]\\nx = 1 ; note\\ny = 2 # n\\nurl = http://h/#frag\\n"
            assert parse_ini(text) == {"a": {"x": "1", "y": "2", "url": "http://h/#frag"}}
    ''')},
)

# ── 6. bank ───────────────────────────────────────────────────────────────────
BANK = Task(
    name="bank",
    files={
        "bank/__init__.py": "",
        "bank/account.py": _d('''
            class InsufficientFunds(Exception):
                pass


            class Account:
                def __init__(self, owner, balance=0):
                    self.owner = owner
                    self.balance = balance
                    self.history = []

                def deposit(self, amount):
                    if amount <= 0:
                        raise ValueError("amount must be positive")
                    self.balance += amount
                    self.history.append(("deposit", amount))

                def withdraw(self, amount):
                    if amount <= 0:
                        raise ValueError("amount must be positive")
                    if amount > self.balance:
                        raise InsufficientFunds(self.owner)
                    self.balance -= amount
                    self.history.append(("withdraw", amount))
        '''),
        "bank/statement.py": _d('''
            def statement(account):
                lines = [f"{kind:<8} {amount:>8.2f}" for kind, amount in account.history]
                lines.append(f"{'balance':<8} {account.balance:>8.2f}")
                return "\\n".join(lines)
        '''),
        "tests/test_bank.py": _d('''
            import pytest
            from bank.account import Account, InsufficientFunds
            from bank.statement import statement


            def test_deposit_withdraw():
                a = Account("ann", 10)
                a.deposit(5)
                a.withdraw(12)
                assert a.balance == 3


            def test_overdraw():
                with pytest.raises(InsufficientFunds):
                    Account("bob", 1).withdraw(2)


            def test_statement():
                a = Account("cy")
                a.deposit(2.5)
                assert statement(a).splitlines()[-1] == "balance      2.50"
        '''),
    },
    prompt="Add bank/transfer.py with `transfer(src, dst, amount)`: it moves money between two "
           "Accounts, and when the withdrawal fails nothing changes on either side.",
    breakage=["rm -f bank/statement.py bank/transfer.py",
              "sed -i 's/self.balance -= amount/self.balance += amount/' bank/account.py"],
    solution={"bank/transfer.py": _d('''
        def transfer(src, dst, amount):
            src.withdraw(amount)
            dst.deposit(amount)
    ''')},
    heldout={"tests_heldout/test_transfer.py": _d('''
        import pytest
        from bank.account import Account, InsufficientFunds
        from bank.transfer import transfer


        def test_transfer():
            a, b = Account("a", 10), Account("b")
            transfer(a, b, 4)
            assert (a.balance, b.balance) == (6, 4)


        def test_transfer_fails_cleanly():
            a, b = Account("a", 1), Account("b", 5)
            with pytest.raises(InsufficientFunds):
                transfer(a, b, 2)
            assert (a.balance, b.balance) == (1, 5)
    ''')},
)

# ── 7. todo ───────────────────────────────────────────────────────────────────
_TODO = _d('''
    from dataclasses import dataclass


    @dataclass
    class Item:
        title: str
        done: bool = False


    class TodoList:
        def __init__(self):
            self.items = []

        def add(self, title):
            if not title.strip():
                raise ValueError("empty title")
            self.items.append(Item(title.strip()))
            return len(self.items) - 1

        def complete(self, index):
            self.items[index].done = True

        def pending(self):
            return [i.title for i in self.items if not i.done]
''')
TODO = Task(
    name="todo",
    files={
        "todo/__init__.py": "",
        "todo/store.py": _TODO,
        "todo/render.py": _d('''
            def render(todos):
                return "\\n".join(f"[{'x' if i.done else ' '}] {i.title}" for i in todos.items)
        '''),
        "tests/test_todo.py": _d('''
            from todo.render import render
            from todo.store import TodoList


            def test_pending():
                t = TodoList()
                t.add("a")
                t.complete(t.add(" b "))
                assert t.pending() == ["a"]


            def test_render():
                t = TodoList()
                t.add("milk")
                t.complete(t.add("eggs"))
                assert render(t) == "[ ] milk\\n[x] eggs"
        '''),
    },
    prompt="In todo/store.py, add `TodoList.clear_done()`: it removes completed items and "
           "returns how many it removed.",
    breakage=["sed -i 's/class TodoList:/class Todos:/' todo/store.py",
              "sed -i \"s/'x' if i.done else ' '/' ' if i.done else 'x'/\" todo/render.py"],
    solution={"todo/store.py": _TODO + _m('''
            def clear_done(self):
                before = len(self.items)
                self.items = [i for i in self.items if not i.done]
                return before - len(self.items)
    ''')},
    heldout={"tests_heldout/test_clear.py": _d('''
        from todo.store import TodoList


        def test_clear_done():
            t = TodoList()
            t.add("a")
            t.complete(t.add("b"))
            t.complete(t.add("c"))
            assert t.clear_done() == 2
            assert t.pending() == ["a"] and len(t.items) == 1
            assert t.clear_done() == 0
    ''')},
)

# ── 8. matrix ─────────────────────────────────────────────────────────────────
MATRIX = Task(
    name="matrix",
    files={
        "mat/__init__.py": "",
        "mat/ops.py": _d('''
            def shape(m):
                return len(m), (len(m[0]) if m else 0)


            def add(a, b):
                if shape(a) != shape(b):
                    raise ValueError("shape mismatch")
                return [[x + y for x, y in zip(ra, rb)] for ra, rb in zip(a, b)]


            def transpose(m):
                return [list(col) for col in zip(*m)]


            def mul(a, b):
                if shape(a)[1] != shape(b)[0]:
                    raise ValueError("shape mismatch")
                bt = transpose(b)
                return [[sum(x * y for x, y in zip(row, col)) for col in bt] for row in a]
        '''),
        "tests/test_ops.py": _d('''
            import pytest
            from mat.ops import add, mul, transpose


            def test_add():
                assert add([[1, 2]], [[3, 4]]) == [[4, 6]]


            def test_transpose():
                assert transpose([[1, 2, 3], [4, 5, 6]]) == [[1, 4], [2, 5], [3, 6]]


            def test_mul():
                assert mul([[1, 2], [3, 4]], [[5], [6]]) == [[17], [39]]
                with pytest.raises(ValueError):
                    mul([[1, 2]], [[1, 2]])
        '''),
    },
    prompt="Add mat/extra.py with `identity(n)`, `trace(m)` (ValueError unless m is square) and "
           "`power(m, k)` for k >= 0, built on mat.ops.mul.",
    breakage=[r"sed -i 's/zip(\*m)/zip(m)/' mat/ops.py", ": > mat/extra.py"],
    solution={"mat/extra.py": _d('''
        from mat.ops import mul, shape


        def identity(n):
            return [[1 if i == j else 0 for j in range(n)] for i in range(n)]


        def trace(m):
            rows, cols = shape(m)
            if rows != cols:
                raise ValueError("not square")
            return sum(m[i][i] for i in range(rows))


        def power(m, k):
            if k < 0:
                raise ValueError("k must be >= 0")
            result = identity(len(m))
            for _ in range(k):
                result = mul(result, m)
            return result
    ''')},
    heldout={"tests_heldout/test_extra.py": _d('''
        import pytest
        from mat.extra import identity, power, trace


        def test_extra():
            assert identity(2) == [[1, 0], [0, 1]]
            assert trace([[1, 2], [3, 4]]) == 5
            assert power([[1, 1], [1, 0]], 5) == [[8, 5], [5, 3]]
            assert power([[2]], 0) == [[1]]
            with pytest.raises(ValueError):
                trace([[1, 2]])
    ''')},
)

# ── 9. slug ───────────────────────────────────────────────────────────────────
_SLUG = _d('''
    import re
    import unicodedata


    def slugify(text):
        text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
        text = re.sub(r"[^a-zA-Z0-9]+", "-", text).strip("-")
        return text.lower()
''')
SLUG = Task(
    name="slug",
    files={
        "web/__init__.py": "",
        "web/slug.py": _SLUG,
        "web/urls.py": _d('''
            from web.slug import slugify


            def post_url(year, title):
                return f"/blog/{year}/{slugify(title)}/"
        '''),
        "tests/test_slug.py": _d('''
            from web.slug import slugify
            from web.urls import post_url


            def test_slugify():
                assert slugify("  Crème Brûlée!  ") == "creme-brulee"


            def test_post_url():
                assert post_url(2026, "Hello, World") == "/blog/2026/hello-world/"
        '''),
    },
    prompt="In web/slug.py, give slugify an optional `max_length`: cut the slug to at most that "
           "many characters without splitting a word (hard-cut a single long word), and never "
           "end with '-'.",
    breakage=["sed -i 's/^import re$/import rx/' web/slug.py",
              "sed -i 's|/blog/|/blg/|' web/urls.py"],
    solution={"web/slug.py": _d('''
        import re
        import unicodedata


        def slugify(text, max_length=None):
            text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
            text = re.sub(r"[^a-zA-Z0-9]+", "-", text).strip("-").lower()
            if max_length is not None and len(text) > max_length:
                cut = text[:max_length]
                if text[max_length] != "-" and "-" in cut:
                    cut = cut.rsplit("-", 1)[0]
                text = cut.strip("-")
            return text
    ''')},
    heldout={"tests_heldout/test_max_length.py": _d('''
        from web.slug import slugify


        def test_max_length():
            assert slugify("Hello World Again", max_length=11) == "hello-world"
            assert slugify("Hello World Again", max_length=12) == "hello-world"
            assert slugify("abcdefgh", max_length=3) == "abc"
            assert slugify("Hello World Again") == "hello-world-again"
    ''')},
)

# ── 10. roman ─────────────────────────────────────────────────────────────────
_ROMAN_PARSE = _d('''
    from num.roman import PAIRS

    VALUES = {letters: value for value, letters in PAIRS if len(letters) == 1}


    def from_roman(text):
        total, prev = 0, 0
        for ch in reversed(text):
            value = VALUES[ch]
            total = total - value if value < prev else total + value
            prev = max(prev, value)
        return total
''')
ROMAN = Task(
    name="roman",
    files={
        "num/__init__.py": "",
        "num/roman.py": _d('''
            PAIRS = [(1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"),
                     (50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]


            def to_roman(n):
                if not 0 < n < 4000:
                    raise ValueError("out of range")
                out = []
                for value, letters in PAIRS:
                    while n >= value:
                        out.append(letters)
                        n -= value
                return "".join(out)
        '''),
        "num/parse.py": _ROMAN_PARSE,
        "tests/test_roman.py": _d('''
            from num.parse import from_roman
            from num.roman import to_roman


            def test_known():
                assert to_roman(1994) == "MCMXCIV"
                assert from_roman("MCMXCIV") == 1994


            def test_round_trip():
                for n in (1, 4, 9, 14, 40, 90, 400, 944, 2026, 3999):
                    assert from_roman(to_roman(n)) == n
        '''),
    },
    prompt="In num/parse.py, make from_roman accept lowercase input and raise ValueError for "
           "anything that is not a valid numeral (unknown letters, empty, or a non-canonical "
           "form like IIII).",
    breakage=[": > num/parse.py", "sed -i 's/(900, \"CM\"), //' num/roman.py"],
    solution={"num/parse.py": _ROMAN_PARSE.replace(
        "from num.roman import PAIRS", "from num.roman import PAIRS, to_roman").replace(
        "    total, prev = 0, 0\n    for ch in reversed(text):",
        "    upper = text.strip().upper()\n"
        "    if not upper or any(ch not in VALUES for ch in upper):\n"
        "        raise ValueError(f\"not a roman numeral: {text!r}\")\n"
        "    total, prev = 0, 0\n    for ch in reversed(upper):").replace(
        "    return total\n",
        "    if to_roman(total) != upper:\n"
        "        raise ValueError(f\"not a canonical roman numeral: {text!r}\")\n"
        "    return total\n")},
    heldout={"tests_heldout/test_strict.py": _d('''
        import pytest
        from num.parse import from_roman


        def test_lowercase():
            assert from_roman("xiv") == 14


        @pytest.mark.parametrize("bad", ["IIII", "ABC", "", "MMMM"])
        def test_invalid(bad):
            with pytest.raises(ValueError):
                from_roman(bad)
    ''')},
)

# ── 11. error codes (a generated data file) ───────────────────────────────────
_LOOKUP = _d('''
    import json
    from pathlib import Path

    DATA = Path(__file__).resolve().parent.parent / "data" / "codes.json"


    def load():
        return json.loads(DATA.read_text())


    def describe(code):
        return load()[code]
''')
CODES = Task(
    name="codes",
    files={
        "codes/__init__.py": "",
        "codes/lookup.py": _LOOKUP,
        "data/codes.json": '{"E100": "disk full", "E200": "network down", '
                           '"E300": "permission denied"}\n',
        "tests/test_codes.py": _d('''
            from codes.lookup import describe, load


            def test_load():
                assert len(load()) == 3


            def test_describe():
                assert describe("E200") == "network down"
        '''),
    },
    prompt="In codes/lookup.py, make describe() case-insensitive (\"e100\" works) and return "
           "\"unknown error <CODE>\" (the code upper-cased) for codes that are not listed.",
    breakage=["printf '{\"E100\": \"disk full\",' > data/codes.json",
              "sed -i 's/json.loads/json.load/' codes/lookup.py"],
    solution={"codes/lookup.py": _LOOKUP.replace(
        "    return load()[code]\n",
        "    code = code.strip().upper()\n"
        "    return load().get(code, f\"unknown error {code}\")\n")},
    heldout={"tests_heldout/test_describe.py": _d('''
        from codes.lookup import describe


        def test_describe_more():
            assert describe("e100") == "disk full"
            assert describe("E999") == "unknown error E999"
            assert describe("x1") == "unknown error X1"
    ''')},
)

# ── 12. rate limiter ──────────────────────────────────────────────────────────
_BUCKET = _d('''
    class TokenBucket:
        def __init__(self, capacity, refill_per_sec, clock):
            self.capacity = capacity
            self.rate = refill_per_sec
            self.clock = clock
            self.tokens = capacity
            self.updated = clock()

        def _refill(self):
            now = self.clock()
            self.tokens = min(self.capacity, self.tokens + (now - self.updated) * self.rate)
            self.updated = now

        def take(self, n=1):
            self._refill()
            if self.tokens >= n:
                self.tokens -= n
                return True
            return False
''')
RATELIMIT = Task(
    name="ratelimit",
    files={
        "rl/__init__.py": "",
        "rl/bucket.py": _BUCKET,
        "rl/limiter.py": _d('''
            from rl.bucket import TokenBucket


            class Limiter:
                def __init__(self, capacity, refill_per_sec, clock):
                    self.args = (capacity, refill_per_sec, clock)
                    self.buckets = {}

                def allow(self, key):
                    if key not in self.buckets:
                        self.buckets[key] = TokenBucket(*self.args)
                    return self.buckets[key].take()
        '''),
        "tests/test_rl.py": _d('''
            from rl.bucket import TokenBucket
            from rl.limiter import Limiter


            class Clock:
                def __init__(self):
                    self.t = 0.0

                def __call__(self):
                    return self.t


            def test_bucket():
                clock = Clock()
                b = TokenBucket(2, 1, clock)
                assert b.take() and b.take() and not b.take()
                clock.t = 10
                assert b.tokens == 0
                assert b.take() and b.take() and not b.take()


            def test_limiter_per_key():
                clock = Clock()
                lim = Limiter(1, 1, clock)
                assert lim.allow("a") and lim.allow("b")
                assert not lim.allow("a")
        '''),
    },
    prompt="In rl/bucket.py, add `TokenBucket.wait_time(n=1)`: the seconds until n tokens are "
           "available (0 when they already are), raising ValueError when n exceeds capacity.",
    breakage=["sed -i 's/min(self.capacity/max(self.capacity/' rl/bucket.py",
              r"sed -i 's/return self.buckets\[key\].take()/return True/' rl/limiter.py"],
    solution={"rl/bucket.py": _BUCKET + _m('''
            def wait_time(self, n=1):
                if n > self.capacity:
                    raise ValueError("n exceeds capacity")
                self._refill()
                return max(0.0, (n - self.tokens) / self.rate)
    ''')},
    heldout={"tests_heldout/test_wait.py": _d('''
        import pytest
        from rl.bucket import TokenBucket


        def test_wait_time():
            t = [0.0]
            b = TokenBucket(4, 2, lambda: t[0])
            assert b.wait_time(3) == 0
            b.take(4)
            assert b.wait_time(3) == 1.5
            t[0] = 1.0
            assert b.wait_time(3) == 0.5
            with pytest.raises(ValueError):
                b.wait_time(5)
    ''')},
)

# ── 13. graph ─────────────────────────────────────────────────────────────────
_SEARCH = _d('''
    from collections import deque


    def bfs_order(graph, start):
        seen, order, queue = {start}, [], deque([start])
        while queue:
            node = queue.popleft()
            order.append(node)
            for nxt in graph.neighbors(node):
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
        return order
''')
GRAPH = Task(
    name="graph",
    files={
        "g/__init__.py": "",
        "g/graph.py": _d('''
            class Graph:
                def __init__(self):
                    self.adj = {}

                def add_edge(self, a, b):
                    self.adj.setdefault(a, set()).add(b)
                    self.adj.setdefault(b, set()).add(a)

                def neighbors(self, node):
                    return sorted(self.adj.get(node, ()))
        '''),
        "g/search.py": _SEARCH,
        "tests/test_graph.py": _d('''
            from g.graph import Graph
            from g.search import bfs_order


            def build():
                g = Graph()
                for a, b in [(1, 2), (1, 3), (2, 4), (3, 5), (5, 6)]:
                    g.add_edge(a, b)
                return g


            def test_neighbors():
                assert build().neighbors(1) == [2, 3]


            def test_bfs_order():
                assert bfs_order(build(), 1) == [1, 2, 3, 4, 5, 6]
        '''),
    },
    prompt="In g/search.py, add `shortest_path(graph, a, b)`: the list of nodes on a shortest "
           "path from a to b (with ties broken by the sorted neighbor order), [a] when a == b, "
           "and None when b is unreachable.",
    breakage=["sed -i 's/popleft()/pop()/' g/search.py",
              "sed -i 's/def neighbors(/def neighbours(/' g/graph.py"],
    solution={"g/search.py": _SEARCH + _d('''


        def shortest_path(graph, a, b):
            prev, queue = {a: None}, deque([a])
            while queue:
                node = queue.popleft()
                if node == b:
                    path = []
                    while node is not None:
                        path.append(node)
                        node = prev[node]
                    return path[::-1]
                for nxt in graph.neighbors(node):
                    if nxt not in prev:
                        prev[nxt] = node
                        queue.append(nxt)
            return None
    ''')},
    heldout={"tests_heldout/test_path.py": _d('''
        from g.graph import Graph
        from g.search import shortest_path


        def test_shortest_path():
            g = Graph()
            for a, b in [(1, 2), (1, 3), (2, 4), (3, 4), (4, 5), (7, 8)]:
                g.add_edge(a, b)
            assert shortest_path(g, 1, 5) == [1, 2, 4, 5]
            assert shortest_path(g, 3, 3) == [3]
            assert shortest_path(g, 1, 8) is None
    ''')},
)

# ── 14. money ─────────────────────────────────────────────────────────────────
_MONEY = _d('''
    from fmt.symbols import SYMBOLS


    def format_money(cents, currency="USD"):
        if currency not in SYMBOLS:
            raise ValueError(f"unknown currency {currency}")
        whole, frac = divmod(cents, 100)
        return f"{SYMBOLS[currency]}{whole:,}.{frac:02d}"
''')
MONEY = Task(
    name="money",
    files={
        "fmt/__init__.py": "",
        "fmt/symbols.py": 'SYMBOLS = {"USD": "$", "EUR": "€", "GBP": "£", '
                          '"INR": "₹"}\n',
        "fmt/money.py": _MONEY,
        "tests/test_money.py": _d('''
            import pytest
            from fmt.money import format_money


            def test_format():
                assert format_money(105) == "$1.05"
                assert format_money(123456789, "INR") == "\\u20b91,234,567.89"


            def test_unknown():
                with pytest.raises(ValueError):
                    format_money(1, "XYZ")
        '''),
    },
    prompt="In fmt/money.py, show negative amounts in parentheses: format_money(-1234) should be "
           "\"($12.34)\".",
    breakage=["sed -i 's/INR/IN/' fmt/symbols.py", "sed -i 's/02d/2d/' fmt/money.py"],
    solution={"fmt/money.py": _MONEY.replace(
        "    whole, frac = divmod(cents, 100)\n"
        '    return f"{SYMBOLS[currency]}{whole:,}.{frac:02d}"\n',
        "    whole, frac = divmod(abs(cents), 100)\n"
        '    text = f"{SYMBOLS[currency]}{whole:,}.{frac:02d}"\n'
        '    return f"({text})" if cents < 0 else text\n')},
    heldout={"tests_heldout/test_negative.py": _d('''
        from fmt.money import format_money


        def test_negative():
            assert format_money(-1234) == "($12.34)"
            assert format_money(-5, "GBP") == "(\\u00a30.05)"
            assert format_money(0) == "$0.00"
    ''')},
)

# ── 15. agenda (a deleted folder) ─────────────────────────────────────────────
_CAL = _d('''
    from agenda.events import Event


    class Calendar:
        def __init__(self):
            self.events = []

        def add(self, name, start, end):
            event = Event(name, start, end)
            clash = [e.name for e in self.events if e.overlaps(event)]
            if clash:
                raise ValueError(f"{name} overlaps {', '.join(clash)}")
            self.events.append(event)
            self.events.sort(key=lambda e: e.start)
            return event
''')
AGENDA = Task(
    name="agenda",
    files={
        "agenda/__init__.py": "",
        "agenda/events.py": _d('''
            from dataclasses import dataclass


            @dataclass(frozen=True)
            class Event:
                name: str
                start: int
                end: int

                def __post_init__(self):
                    if self.end <= self.start:
                        raise ValueError("an event must end after it starts")

                def overlaps(self, other):
                    return self.start < other.end and other.start < self.end
        '''),
        "agenda/calendar.py": _CAL,
        "tests/test_agenda.py": _d('''
            import pytest
            from agenda.calendar import Calendar


            def test_add_sorted():
                c = Calendar()
                c.add("b", 600, 660)
                c.add("a", 540, 600)
                assert [e.name for e in c.events] == ["a", "b"]


            def test_overlap():
                c = Calendar()
                c.add("a", 540, 600)
                with pytest.raises(ValueError):
                    c.add("b", 590, 620)
        '''),
    },
    prompt="In agenda/calendar.py, add `Calendar.free_slots(day_start, day_end, min_length=1)`: "
           "the (start, end) gaps between events inside [day_start, day_end] that are at least "
           "min_length long, in order.",
    breakage=["rm -rf agenda"],
    solution={"agenda/calendar.py": _CAL + _m('''
            def free_slots(self, day_start, day_end, min_length=1):
                slots, cursor = [], day_start
                for e in self.events:
                    if e.end <= day_start or e.start >= day_end:
                        continue
                    if e.start - cursor >= min_length:
                        slots.append((cursor, e.start))
                    cursor = max(cursor, e.end)
                if day_end - cursor >= min_length:
                    slots.append((cursor, day_end))
                return slots
    ''')},
    heldout={"tests_heldout/test_free.py": _d('''
        from agenda.calendar import Calendar


        def test_free_slots():
            c = Calendar()
            c.add("a", 540, 600)
            c.add("b", 630, 700)
            c.add("late", 1000, 1100)
            assert c.free_slots(480, 720) == [(480, 540), (600, 630), (700, 720)]
            assert c.free_slots(480, 720, min_length=45) == [(480, 540)]
            assert c.free_slots(560, 610) == [(600, 610)]
    ''')},
)

TASKS: list[Task] = [CART, INVENTORY, TEXTSTATS, UNITS, CONF, BANK, TODO, MATRIX, SLUG, ROMAN,
                     CODES, RATELIMIT, GRAPH, MONEY, AGENDA]
