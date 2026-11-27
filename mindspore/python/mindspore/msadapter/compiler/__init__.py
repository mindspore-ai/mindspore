from functools import wraps
import msadapter


def disable(fn=None, recursive=True):
    if fn is not None:
        fn = fn
        return fn
    def decorator(f):
        @wraps(f)
        def wrapper(*args, **kwargs):
            return f(*args, **kwargs)
        return wrapper
    return decorator


def allow_in_graph(fn):
    if isinstance(fn, (list, tuple)):
        return type(fn)(allow_in_graph(f) for f in fn)
    if fn is None:
        return fn
    return fn


def substitute_in_graph(original_fn, *, can_constant_fold_through=False, skip_signature_check=False):
    def wrapper(traceable_fn):
        @wraps(traceable_fn)
        def wrapped(*args, **kwargs):
            return original_fn(*args, **kwargs)
        return wrapped
    return wrapper


def assume_constant_result(fn):
    fn._dynamo_marked_constant = True
    return fn


_is_compiling_flag: bool = False


def is_compiling() -> bool:
    if msadapter.jit.is_scripting():
        return False
    return _is_compiling_flag


def is_dynamo_compiling() -> bool:
    return False


def list_backends(*, only_available=True) -> list:
    return []


def reset():
    pass


def cudagraph_mark_step_begin():
    pass
