"""Names the dead-code scan cannot see used (roadmap T7).

``vulture`` reads this file with the package and the tests (``[tool.vulture]`` in
``pyproject.toml``). Each name below is used, but by a framework, through its name:

- ``custom.py`` keeps the compiled step's state in ``self.__dict__`` and reads it with ``.get``.
- ``copy.deepcopy`` passes ``memo`` to ``__deepcopy__``.
- SymPy's printer calls ``_print_<Class>`` for each node of an expression, and SymPy calls
  ``fdiff`` to differentiate a function of its own (``_Power`` in ``native/specialize.py``).
- ``torch.nn.Module.__repr__`` calls ``extra_repr``.
- pytest reads a module's ``pytestmark``.
- ``compile_expression`` accepts ``known_parameters`` and ignores it, so that calls passing it
  (a test, experiment K09, code written against v0.9) keep working.

Dash callbacks are left out by ``ignore_decorators``. A name goes here only with its reason.
"""

_._step_calls
_._step_lib
memo
_._print_sign
_._print__PowerLog
_.fdiff
_.extra_repr
pytestmark
known_parameters
