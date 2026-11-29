"""Does editing parallel.py invalidate the whole autotune table?

PARALLAX-009 measured one cold tune of the six heavy window shapes at
~2700-3400 s, i.e. essentially the entire 3601 s budget, and found the same
tuning key sitting in different cache dirs across days although `parallel.py`
was byte-identical at HEAD.  The decisive question for every future revision:

    does a source edit that changes nothing semantically still change
    JITFunction.cache_key, and so orphan the entire tuning table?

`cache_key` hashes the dependency sources *plus* `starting_line_number`, so the
prediction is yes: shifting the kernel down by one line changes its key even
though the compiled code is identical.

Pure-Python control: no device work, no cache writes.  Two real modules are
written to a temp dir so that `inspect.getsource` sees genuine line numbers.
"""
import os
import tempfile
import importlib.util

import triton  # noqa: F401  (import first: registers the GCU backend)
import triton.language as tl  # noqa: F401
from triton.runtime.jit import JITFunction

KERNEL = '''
import triton
import triton.language as tl


@triton.jit
def kern(X, N):
    i = tl.program_id(0)
    x = tl.load(X + i)
    tl.store(X + i, x * 2)
'''

tmp = tempfile.mkdtemp(prefix="p009_lineshift_")


def load(tag, text):
    path = os.path.join(tmp, f"{tag}.py")
    with open(path, "w") as f:
        f.write(text)
    spec = importlib.util.spec_from_file_location(tag, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# a: baseline.  b: one comment inserted above -- identical semantics.
# c: identical text to a, but shifted down two lines by a header comment.
mod_a = load("mod_a", KERNEL)
mod_b = load("mod_b", KERNEL.replace("import triton\n",
                                     "import triton\n# unrelated comment\n", 1))
mod_c = load("mod_c", "# header comment line 1\n# header comment line 2\n" + KERNEL)


def jit_key(mod):
    fn = mod.kern
    jf = fn if isinstance(fn, JITFunction) else JITFunction(fn)
    return jf.cache_key, jf.starting_line_number


ka, la = jit_key(mod_a)
kb, lb = jit_key(mod_b)
kc, lc = jit_key(mod_c)

print(f"baseline            line {la:>3}  key {ka[:24]}")
print(f"comment above       line {lb:>3}  key {kb[:24]}  changed={ka != kb}")
print(f"shifted +2 lines    line {lc:>3}  key {kc[:24]}  changed={ka != kc}")
print()
print(f"comment insertion changes cache_key : {ka != kb}")
print(f"line shift alone  changes cache_key : {ka != kc}")
