"""One request in, one response out, both JSON text."""

import json

from pg_engine import custom, published, result
from pg_engine.prices import installed
from pg_engine.request import Custom, Invalid, parse


def answer(request, store):
    macro, notes = request.macro, []
    if isinstance(macro, Custom):
        notes.append("model_only")
        numbers = dict(macro.numbers, accumulator=macro.accumulator)
        found = custom.evaluate(macro.numbers, macro.accumulator, request.workload, request.system, request.add_pj, store)
    else:
        stored = store.size(f"{macro.name}__{request.workload}__{macro.size}")
        numbers = dict(stored["numbers"], accumulator=stored["switches"]["accumulator"])
        found = published.evaluate(macro.name, request.workload, macro.size, request.system, request.add_pj, store)
    if request.system.prices is not None:
        notes.append("visitor_prices")
    return dict(found, numbers=numbers, notes=notes)


def evaluate(request_json, store):
    """Never raises: the page gets either a result, or a reason, or an error text."""
    try:
        try:
            request = parse(json.loads(request_json))
            with installed(request.system.prices):
                found = answer(request, store)
        except Invalid as problem:
            found = dict(result.infeasible("invalid_number", str(problem)), numbers=None, notes=[])
        return json.dumps(dict(ok=True, **found), allow_nan=False)
    except Exception as error:
        return json.dumps(dict(ok=False, error=f"{type(error).__name__}: {error}"))
